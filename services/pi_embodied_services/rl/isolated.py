"""The training job for a reward program someone else wrote (``infra/reward_loop``): trained in the sandbox, scored outside it.

    python -m pi_embodied_services.rl.isolated --env CartPole-v1 --reward reward.py --out <dir>
        [--steps 50000] [--seed 0] [--eval-episodes 20] [--import <module>] [--timeout 1800]
        [--<hyperparameter> <value>] [--init <policy.npz>] [--checker check.py [--horizon <n>]]
        [--kwargs <json object>]
    python -m pi_embodied_services.rl.isolated --check --checker check.py

``rl.train`` runs a reward program in its own process, with that process's rights: it is for a
program the operator handed over. A program a model wrote runs here instead, in two processes:

- The training child is code mode's sandbox (``utils/code_exec.py``): a fresh interpreter in its own
  session with a scrubbed environment (no secret-looking variables, one BLAS thread), stdin on
  /dev/null, a temporary directory as its working directory and HOME. It imports what training
  needs, sets its rlimits (address space, CPU, file size), and on a root Linux server drops to the
  sandbox uid for good before the program is even parsed; then no new process or thread may start.
  It trains and writes the policy's arrays and the curve into its directory; its stderr goes to a file
  the file-size limit caps. At the end, or at the wall-clock timeout, its session, its descendants and
  every process of the sandbox uid are killed. Like code mode's programs it can still open sockets: a
  host that must keep it off the network runs the job in a container.
  Where no uid of its own can be given (not root, or not Linux), the job is refused unless the
  operator opted out of isolation for a host isolated another way (``PI_EMBODIED_CODE_ALLOW_UNISOLATED``,
  the same switch as code mode's); ``train.json`` records which it was.
- This process never loads the program. It reads the policy back as plain arrays (no pickles; the
  names and shapes the trainer makes for this environment, finite values, the action bounds the
  environment's own), and evaluates it under the environment's own reward. So the evaluation, the
  number a reward is judged by, is not the program's to report: whatever the program did inside the
  training process, that process's account of its own score is not read. The curve is, and is
  marked as the sandbox's: it is feedback, not a score.

``--init`` starts training from an earlier policy for the same environment and width (a curriculum's
previous stage, ``infra/curriculum``), read and checked here like any policy read back. ``--checker``
is a stage's or a task's ``check(observations, actions, infos)`` (``rl.gen_task``): it judges the
evaluation's episodes of the trained policy, replayed here, in a sandboxed child of its own, and
``train.json`` gets its verdicts and rate under ``checker``. The checker is not the reward
program's author's: a fault of it (its size, its imports, its signature, a crash or a timeout while
it judges) ends the job with exit 4, so a caller can tell it from a refusal of the program. ``--check``
makes the checks of the checker a job makes before anything runs, and nothing else: a caller that
hands every job the same checker asks once, before its first job.

The trainer is ``ppo-numpy`` (``rl/ppo.py``): another ``--trainer`` is refused, since torch starts threads
and imports modules as it goes, and the sandbox allows neither.

``--kwargs`` are the environment's keyword arguments (``rl/env_kwargs.py``). A file among them is
digested here once, and every environment of the job is held to that digest: this process's, and
the child's, which is made, and its file checked, before the child enters the sandbox, since the
sandbox uid may not be able to read the file.
The child makes its environment in this process's working directory, so
a relative path that is no file kwarg (a directory) names the same thing there, and the job fails
when the child's first observation from ``--seed`` is not this process's: the environment's reset
must be a function of its seed.

``<dir>`` gets what ``rl.train`` writes (``train.json``, ``policy.npz``, ``reward.py``, read by the
same reader) with ``isolation`` added. The last line printed is the path of ``train.json``. Exit 3 when the
host cannot isolate the program (nothing of the program ran), 4 when the checker is at fault (nothing
is written), 1 on any other refusal or failure.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import io
import json
import math
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np

from pi_embodied_services.rl import gen_task, ppo, sandbox
from pi_embodied_services.rl.env_kwargs import EnvKwargs, child_setup, make_as_parent
from pi_embodied_services.rl.reward import (
    MAX_TERMS,
    TERM_NAME,
    RewardError,
    check_function,
    check_reward,
    reward_sha256,
)
from pi_embodied_services.rl.sandbox import (  # noqa: F401 (the names this job's callers and tests use)
    EXIT_NOT_ISOLATED,
    FSIZE_BYTES,
    PROGRAM_BYTES,
    STDERR_TAIL,
    IsolationError,
    SandboxError,
    isolation,
)

#: Wall-clock limit of one training child, in seconds (--timeout).
DEFAULT_TIMEOUT_S = 1800.0
#: What is read back of the child's policy and curve.
POLICY_BYTES = FSIZE_BYTES
CURVE_BYTES = 4 << 20
#: The exit status of a job whose ``--checker`` was at fault, and of ``--check`` when it refuses one.
EXIT_CHECKER = 4


class CheckerFault(Exception):
    """The ``--checker`` cannot judge: it is refused as a program, or its child gave no verdicts."""


def read_checker(path: str | Path) -> str:
    """A checker file's text, checked as every job checks it before anything runs (its size, UTF-8, that
    it parses, its imports, one ``check`` with the checker's signature); CheckerFault otherwise."""
    try:
        checker = sandbox.program(path, "checker")
        check_function(checker, "check", gen_task.CHECK, "checker")
    except (ValueError, OSError) as e:
        raise CheckerFault(str(e)) from None
    return checker


# ---------------------------------------------------------------------------
# The child


def _child() -> None:
    """Entry of the training child (``sandbox.run_child``)."""
    setup = sandbox.setup_of()
    # Everything training needs is imported while the interpreter is still readable (a root
    # server's under /root may not be once the uid is dropped).
    for name in setup["imports"]:
        importlib.import_module(name)
    from pi_embodied_services.rl.reward import RewardEnv, load_reward

    # Made before the sandbox too: a file among the kwargs is read, and checked against the digest
    # the parent recorded, while this process can still read it. Made as the parent made its own,
    # so the policy trains on the environment that is evaluated and recorded.
    env = make_as_parent(setup)
    config = ppo.Config(**setup["config"])
    init = None
    if setup.get("init"):
        # Written by the parent from a policy it checked; read before the sandbox, like the imports.
        with np.load("init.npz", allow_pickle=False) as npz:
            init = {k: np.asarray(npz[k]) for k in npz.files}
    sandbox.enter(setup)
    fn = load_reward(Path("reward.py").read_text(encoding="utf-8"))
    wrapped = RewardEnv(env, fn)
    try:
        policy, curve = ppo.train(wrapped, config, setup["seed"], init=init)
    finally:
        with contextlib.suppress(Exception):
            wrapped.close()
    np.savez("policy.npz", **policy)
    Path("curve.json").write_text(json.dumps(curve), encoding="utf-8")


# ---------------------------------------------------------------------------
# Reading the child's files back


def _expected_shapes(sp: dict, hidden: int) -> dict[str, tuple[int, ...]]:
    n, k = sp["obs_dim"], sp["act_dim"]
    out: dict[str, tuple[int, ...]] = {"obs_mean": (n,), "obs_var": (n,)}
    for prefix, last in (("pi_", k), ("vf_", 1)):
        sizes = (n, hidden, hidden, last)
        for i, (m, q) in enumerate(zip(sizes[:-1], sizes[1:]), start=1):
            out[f"{prefix}W{i}"] = (m, q)
            out[f"{prefix}b{i}"] = (q,)
    if sp["kind"] == "box":
        out.update({"log_std": (k,), "low": (k,), "high": (k,)})
    return out


def read_policy(path: Path, sp: dict, hidden: int) -> dict:
    """The policy the child wrote, as plain float arrays with exactly the names and shapes the trainer
    makes for these spaces; the action bounds are the environment's own. SandboxError otherwise."""
    data = sandbox.read_file(path, POLICY_BYTES, "policy")
    want = _expected_shapes(sp, hidden)
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as npz:
            got = {k: np.asarray(npz[k]) for k in npz.files}
    except Exception as e:  # noqa: BLE001 (any unreadable file is the same refusal)
        raise SandboxError(
            f"the policy file is not readable as arrays: {type(e).__name__}"
        ) from None
    if sorted(got) != sorted(want):
        raise SandboxError(f"the policy has arrays {sorted(got)}, not {sorted(want)}")
    for k, shape in want.items():
        a = got[k]
        if a.dtype.kind not in "fi" or a.shape != shape:
            raise SandboxError(
                f"the policy's {k} is {a.dtype}{list(a.shape)}, not float{list(shape)}"
            )
        if not np.all(np.isfinite(a)):
            raise SandboxError(f"the policy's {k} is not finite")
        got[k] = a.astype(np.float64)
    if np.any(got["obs_var"] < 0):
        raise SandboxError("the policy's obs_var is negative")
    if sp["kind"] == "box":
        got["low"], got["high"] = sp["low"], sp["high"]
    return got


def _terms(given) -> dict[str, float]:
    if not isinstance(given, dict) or not 1 <= len(given) <= MAX_TERMS:
        raise SandboxError(f"a curve point's terms are not 1 to {MAX_TERMS} numbers")
    for name, v in given.items():
        if not TERM_NAME.fullmatch(name):
            raise SandboxError("a curve point names a term by no identifier")
        if (
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(v)
        ):
            raise SandboxError(f"a curve point's term {name} is not a number")
    return {name: float(v) for name, v in given.items()}


def read_curve(path: Path) -> list[dict]:
    """The child's curve: a list of ``{steps, episodes, mean_return, mean_task_return}``, with ``terms``
    (names and numbers, ``rl/reward.py``) where the program returned them; SandboxError otherwise."""
    data = sandbox.read_file(path, CURVE_BYTES, "curve")
    try:
        curve = json.loads(data.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        raise SandboxError("the curve file is not JSON") from None
    out = []
    if not isinstance(curve, list):
        raise SandboxError("the curve is not a list")
    for p in curve:
        if not isinstance(p, dict):
            raise SandboxError("a curve point is not an object")
        point = {}
        for key in ("steps", "episodes"):
            v = p.get(key)
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise SandboxError(f"a curve point's {key} is not a count")
            point[key] = v
        for key in ("mean_return", "mean_task_return"):
            v = p.get(key)
            if v is not None and (
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
            ):
                raise SandboxError(f"a curve point's {key} is not a number")
            point[key] = None if v is None else float(v)
        if "terms" in p:
            point["terms"] = _terms(p["terms"])
        out.append(point)
    return out


# ---------------------------------------------------------------------------
# The job


def run(args) -> dict:
    out = Path(args.out)
    if (out / "train.json").exists():
        raise ValueError(
            f"{out / 'train.json'} already exists: a training job never overwrites another's"
        )
    if args.eval_episodes < 1:
        raise ValueError(f"--eval-episodes must be >= 1, not {args.eval_episodes}")
    if not args.timeout > 0:
        raise ValueError(f"--timeout must be > 0, not {args.timeout}")
    source = sandbox.program(args.reward, "reward program")
    check_reward(source)
    checker = None if args.checker is None else read_checker(args.checker)
    if args.horizon is not None and args.horizon < 1:
        raise ValueError(f"--horizon must be >= 1, not {args.horizon}")
    config = ppo.Config(**{f.name: getattr(args, f.name) for f in fields(ppo.Config)})
    config.check(0 if args.init is not None else 1)
    where = sandbox.isolation()
    kwargs = EnvKwargs.read(args.kwargs)
    for module in args.imports:
        importlib.import_module(module)
    import gymnasium

    probe = kwargs.make(args.env)
    try:
        sp = ppo.spaces_of(probe)
        made = child_setup(kwargs, args.env, probe, args.seed)
    finally:
        probe.close()
    files: dict = {"reward.py": source}
    init = None
    if args.init is not None:
        # The policy to start from is checked here as any policy read back is: these spaces, this width.
        init = read_policy(Path(args.init), sp, config.hidden)
        init_sha256 = hashlib.sha256(Path(args.init).read_bytes()).hexdigest()
        buf = io.BytesIO()
        np.savez(buf, **init)
        files["init.npz"] = buf.getvalue()
    setup = {
        **made,
        "imports": list(args.imports),
        "config": ppo.config_dict(config),
        "seed": args.seed,
        "init": init is not None,
    }
    with sandbox.run_child(
        "pi_embodied_services.rl.isolated:_child",
        setup,
        files,
        where,
        args.timeout,
        "training",
    ) as (work, seconds):
        policy = read_policy(work / "policy.npz", sp, config.hidden)
        curve = read_curve(work / "curve.json")
    env = kwargs.make(args.env)
    try:
        evaluation = ppo.evaluate(
            env, policy, args.eval_episodes, args.seed + 1_000_000
        )
        judged = None
        if checker is not None:
            # The evaluation's episodes again, with what the checker sees kept; it judges them in its
            # own sandboxed child, as an admission's checker does.
            limit = getattr(env.spec, "max_episode_steps", None)
            horizon = args.horizon if args.horizon is not None else (limit or 500)
            episodes = [
                gen_task.rollout(
                    env, args.seed + 1_000_000 + e, None, horizon, gen_task._spaces(env),
                    policy=lambda o: ppo.act(policy, o),
                )
                for e in range(args.eval_episodes)
            ]  # fmt: skip
    finally:
        env.close()
    if checker is not None:
        try:
            verdicts = gen_task.judge(checker, episodes, where, args.timeout)
        except SandboxError as e:
            raise CheckerFault(str(e)) from None
        judged = {
            "sha256": hashlib.sha256(checker.encode("utf-8")).hexdigest(),
            "horizon": horizon,
            "verdicts": verdicts,
            "checker_rate": sum(verdicts) / len(verdicts),
        }
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "policy.npz", **policy)
    (out / "reward.py").write_text(source, encoding="utf-8")
    if checker is not None:
        (out / "checker.py").write_text(checker, encoding="utf-8")
    body = {
        "env": args.env,
        **kwargs.record(),
        "imports": list(args.imports),
        "gymnasium": gymnasium.__version__,
        "spaces": {k: v for k, v in sp.items() if k in ("obs_dim", "kind", "act_dim")},
        "reward_sha256": reward_sha256(source),
        "trainer": "ppo-numpy",
        "config": ppo.config_dict(config),
        "seed": args.seed,
        "curve": curve,
        "evaluation": evaluation,
        "checker": judged,
        "init": None
        if init is None
        else {"file": str(Path(args.init).resolve()), "sha256": init_sha256},
        "policy": {
            "file": "policy.npz",
            "sha256": hashlib.sha256((out / "policy.npz").read_bytes()).hexdigest(),
        },
        "isolation": {
            **where,
            "curve": "sandbox",
            "evaluation": "outside the sandbox",
            "seconds": round(seconds, 1),
        },
    }
    (out / "train.json").write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    return body


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--env")
    ap.add_argument("--out")
    ap.add_argument("--reward")
    ap.add_argument(
        "--check",
        action="store_true",
        help="check --checker as a job would before anything runs, and do nothing else",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-episodes", type=int, default=20)
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    ap.add_argument("--import", dest="imports", action="append", default=[])
    ap.add_argument(
        "--kwargs", help="a JSON object of the environment's keyword arguments"
    )
    ap.add_argument(
        "--init", help="a policy.npz to start from (a curriculum's previous stage)"
    )
    ap.add_argument(
        "--checker",
        help="check(observations, actions, infos) judging the evaluation's episodes",
    )
    ap.add_argument(
        "--horizon",
        type=int,
        help="steps per judged episode (default: the env's limit)",
    )
    ap.add_argument("--trainer", default="ppo-numpy", help="ppo-numpy only")
    for f in fields(ppo.Config):
        ap.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    # Asked first: another trainer's hyperparameters are not this job's.
    trainer = ap.parse_known_args(argv)[0].trainer
    if trainer != "ppo-numpy":
        print(
            f"rl.isolated: --trainer {trainer} does not run in the sandbox (it needs torch, whose threads and "
            "late imports the sandbox refuses): a program a model wrote is trained with ppo-numpy only",
            file=sys.stderr,
        )
        return 1
    args = ap.parse_args(argv)
    if args.check:
        if args.checker is None:
            ap.error("--check needs --checker")
        try:
            read_checker(args.checker)
        except CheckerFault as e:
            print(f"rl.isolated: {e}", file=sys.stderr)
            return EXIT_CHECKER
        return 0
    missing = [f"--{n}" for n in ("env", "out", "reward") if getattr(args, n) is None]
    if missing:
        ap.error(f"the following arguments are required: {', '.join(missing)}")
    try:
        run(args)
    except CheckerFault as e:
        print(f"rl.isolated: {e}", file=sys.stderr)
        return EXIT_CHECKER
    except IsolationError as e:
        print(f"rl.isolated: {e}", file=sys.stderr)
        return sandbox.EXIT_NOT_ISOLATED
    except (RewardError, ValueError, OSError, ImportError, SandboxError) as e:
        print(f"rl.isolated: {e}", file=sys.stderr)
        return 1
    print(Path(args.out) / "train.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
