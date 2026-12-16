"""The training job for a reward program someone else wrote (``infra/reward_loop``): trained in the sandbox, scored outside it.

    python -m pi_embodied_services.rl.isolated --env CartPole-v1 --reward reward.py --out <dir>
        [--steps 50000] [--seed 0] [--eval-episodes 20] [--import <module>] [--timeout 1800]
        [--<hyperparameter> <value>]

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

``<dir>`` gets what ``rl.train`` writes (``train.json``, ``policy.npz``, ``reward.py``, read by the
same reader) with ``isolation`` added. The last line printed is the path of ``train.json``. Exit 3 when the
host cannot isolate the program (nothing of the program ran), 1 on any other refusal or failure.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import fields
from pathlib import Path

import numpy as np

from pi_embodied_services.rl import ppo
from pi_embodied_services.rl.reward import RewardError, check_reward, reward_sha256
from pi_embodied_services.utils import code_exec

#: Wall-clock limit of one training child, in seconds (--timeout).
DEFAULT_TIMEOUT_S = 1800.0
#: The child's address-space allowance above what it had mapped when it set its limits.
AS_BYTES = 4 << 30
#: Files the child writes are cut here (RLIMIT_FSIZE): the policy of a small network is far less.
FSIZE_BYTES = 64 << 20
#: What is read back of the child's curve, and of its stderr for a refusal's reason.
CURVE_BYTES = 4 << 20
STDERR_TAIL = 4000
#: The exit status when the host cannot isolate the program and isolation was not waived (1: any other refusal).
EXIT_NOT_ISOLATED = 3
#: The longest reward program taken.
PROGRAM_BYTES = 64 << 10


class IsolationError(RuntimeError):
    """The job cannot run the program isolated, and isolation was not waived."""


class SandboxError(RuntimeError):
    """The training child failed, timed out, or left files that are not a policy for this environment."""


def isolation() -> dict:
    """``{"uid": n, "waiver": None}`` with a sandbox uid, ``{"uid": None, "waiver": "NAME=value"}`` when
    isolation was waived; IsolationError otherwise (code mode's refusal, which says what to do)."""
    error = code_exec.code_isolation_error()
    if error is not None:
        raise IsolationError(
            error.replace(
                "run_code refused", "a reward program from a model is refused", 1
            )
        )
    uid = code_exec.sandbox_uid()
    return {
        "uid": uid,
        "waiver": None if uid is not None else code_exec.unisolated_allowed(),
    }


def _make(env_id: str):
    import gymnasium

    return gymnasium.make(env_id)


# ---------------------------------------------------------------------------
# The child


def _child() -> None:
    """Entry of the training child: its setup is the JSON file named by argv[1], in its directory."""
    import resource

    setup = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    work = setup["work"]
    with contextlib.suppress(OSError):
        null = os.open(os.devnull, os.O_RDONLY)
        os.dup2(null, 0)
        os.close(null)
    # Everything training needs is imported while the interpreter is still readable (a root
    # server's under /root may not be once the uid is dropped).
    for name in setup["imports"]:
        importlib.import_module(name)
    from pi_embodied_services.rl.reward import RewardEnv, load_reward

    env = _make(setup["env"])
    source = Path(work, "reward.py").read_text(encoding="utf-8")
    config = ppo.Config(**setup["config"])
    cap = code_exec._mapped_bytes() + setup["as_bytes"]
    code_exec._set_limit(resource.RLIMIT_AS, cap, cap)
    used = resource.getrusage(resource.RUSAGE_SELF)
    cpu = int(math.ceil(used.ru_utime + used.ru_stime)) + setup["cpu_s"]
    code_exec._set_limit(resource.RLIMIT_CPU, cpu, cpu + 5)
    code_exec._set_limit(
        resource.RLIMIT_FSIZE, setup["fsize_bytes"], setup["fsize_bytes"]
    )
    if setup["uid"] is not None:
        code_exec._drop_privileges(setup["uid"])
    code_exec._set_limit(resource.RLIMIT_NPROC, 1, 1)
    os.chdir(work)
    fn = load_reward(source)
    wrapped = RewardEnv(env, fn)
    try:
        policy, curve = ppo.train(wrapped, config, setup["seed"])
    finally:
        with contextlib.suppress(Exception):
            wrapped.close()
    np.savez(Path(work, "policy.npz"), **policy)
    Path(work, "curve.json").write_text(json.dumps(curve), encoding="utf-8")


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
    if path.is_symlink() or not path.is_file():
        raise SandboxError(
            "the training child wrote no policy (or a link in its place)"
        )
    if path.stat().st_size > FSIZE_BYTES:
        raise SandboxError(
            "the policy file is larger than a policy of this size can be"
        )
    want = _expected_shapes(sp, hidden)
    try:
        with np.load(path, allow_pickle=False) as npz:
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


def read_curve(path: Path) -> list[dict]:
    """The child's curve: a list of ``{steps, episodes, mean_return, mean_task_return}``; SandboxError otherwise."""
    if path.is_symlink() or not path.is_file():
        raise SandboxError("the training child wrote no curve (or a link in its place)")
    if path.stat().st_size > CURVE_BYTES:
        raise SandboxError("the curve file is too large")
    try:
        curve = json.loads(path.read_text(encoding="utf-8"))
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
        out.append(point)
    return out


# ---------------------------------------------------------------------------
# The job


def _reason(text: str) -> str:
    """What a failed child says last: its exception's own line (a traceback ends with it), capped."""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    last = lines[-1] if lines else ""
    return last if len(last) <= STDERR_TAIL else last[:STDERR_TAIL] + "..."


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
    raw = Path(args.reward).read_bytes()
    if len(raw) > PROGRAM_BYTES:
        raise RewardError(
            f"the reward program is {len(raw)} bytes; at most {PROGRAM_BYTES} are taken"
        )
    source = raw.decode("utf-8")
    check_reward(source)
    config = ppo.Config(**{f.name: getattr(args, f.name) for f in fields(ppo.Config)})
    config.check()
    where = isolation()
    for module in args.imports:
        importlib.import_module(module)
    import gymnasium

    probe = _make(args.env)
    try:
        sp = ppo.spaces_of(probe)
    finally:
        probe.close()
    work = Path(tempfile.mkdtemp(prefix="pi-reward-"))
    try:
        (work / "reward.py").write_text(source, encoding="utf-8")
        setup = {
            "work": str(work),
            "env": args.env,
            "imports": list(args.imports),
            "config": ppo.config_dict(config),
            "seed": args.seed,
            "uid": where["uid"],
            "as_bytes": AS_BYTES,
            # CPU time cannot pass the wall clock in a one-thread child: the wall-clock timeout ends it first.
            "cpu_s": int(math.ceil(args.timeout)) + 10,
            "fsize_bytes": FSIZE_BYTES,
        }
        (work / "setup.json").write_text(json.dumps(setup), encoding="utf-8")
        if where["uid"] is not None:
            for p in (work, work / "reward.py", work / "setup.json"):
                os.chown(p, where["uid"], where["uid"])
            os.chmod(work, 0o700)
        stderr = tempfile.TemporaryFile()
        child = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "from pi_embodied_services.rl.isolated import _child; _child()",
                str(work / "setup.json"),
            ],  # fmt: skip
            cwd=work,
            env=code_exec.child_env(os.environ, str(work)),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=stderr,
            start_new_session=True,
        )
        started = time.monotonic()
        try:
            child.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            code_exec.kill_tree(child.pid, where["uid"])
            child.wait()
            raise SandboxError(
                f"training did not finish within {args.timeout:g} s"
            ) from None
        finally:
            code_exec.kill_tree(child.pid, where["uid"])
        if child.returncode != 0:
            stderr.seek(max(0, os.fstat(stderr.fileno()).st_size - 4 * STDERR_TAIL))
            reason = _reason(stderr.read().decode("utf-8", "replace"))
            raise SandboxError(
                f"training exited {child.returncode}"
                + (f": {reason}" if reason else "")
            )
        policy = read_policy(work / "policy.npz", sp, config.hidden)
        curve = read_curve(work / "curve.json")
        seconds = time.monotonic() - started
    finally:
        shutil.rmtree(work, ignore_errors=True)
    env = _make(args.env)
    try:
        evaluation = ppo.evaluate(
            env, policy, args.eval_episodes, args.seed + 1_000_000
        )
    finally:
        env.close()
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "policy.npz", **policy)
    (out / "reward.py").write_text(source, encoding="utf-8")
    body = {
        "env": args.env,
        "imports": list(args.imports),
        "gymnasium": gymnasium.__version__,
        "spaces": {k: v for k, v in sp.items() if k in ("obs_dim", "kind", "act_dim")},
        "reward_sha256": reward_sha256(source),
        "trainer": "ppo-numpy",
        "config": ppo.config_dict(config),
        "seed": args.seed,
        "curve": curve,
        "evaluation": evaluation,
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
    ap.add_argument("--env", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reward", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-episodes", type=int, default=20)
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    ap.add_argument("--import", dest="imports", action="append", default=[])
    for f in fields(ppo.Config):
        ap.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    args = ap.parse_args(argv)
    try:
        run(args)
    except IsolationError as e:
        print(f"rl.isolated: {e}", file=sys.stderr)
        return EXIT_NOT_ISOLATED
    except (RewardError, ValueError, OSError, ImportError, SandboxError) as e:
        print(f"rl.isolated: {e}", file=sys.stderr)
        return 1
    print(Path(args.out) / "train.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
