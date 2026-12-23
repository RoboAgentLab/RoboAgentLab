"""Admitting a generated task (``infra/gen_task``, ``infra/gen_checker``, ``infra/gen_expert``) on a gymnasium environment.

    python -m pi_embodied_services.rl.gen_task --env CartPole-v1 --checker check.py --expert expert.py --out <dir>
        [--episodes 10] [--horizon <n>] [--seed 0] [--min-expert 0.8] [--max-random 0.2]
        [--timeout 600] [--import <module>] [--kwargs <json object>]

A generated task is a sentence, a checker and an expert, all three usually a model's:

- the checker is Python text defining ``check(observations, actions, infos)``: one episode's
  observations (an array of T+1 rows), actions (T rows) and per-step infos (T dicts of the numbers
  the environment reported), returning whether the task was done;
- the expert is Python text defining ``act(obs, step)``: the action for an observation at step
  ``step`` of the episode.

Both import math and numpy only. A task is admitted when its checker and its expert agree (GenSim's
and RoboGen's filter): the checker passes at least ``--min-expert`` of the expert's episodes, and at
most ``--max-random`` of a random policy's, so a checker that passes anything is not a task.

Each program runs in its own sandboxed child (``rl/sandbox.py``), never in this process, and never
in the same process as the other: the expert's child returns only its actions; this process replays
them in an environment of its own from the same seeds, records what happened, and runs the random
policy; the checker's child then sees those trajectories and returns one verdict per episode. So the
expert cannot tell the checker what it did, and neither program writes the account. The expert's
actions are replayed open-loop, so a non-deterministic environment shows as a lower expert rate.

``--kwargs`` are the environment's keyword arguments (``rl/env_kwargs.py``). A file among them is
digested once, and both environments are held to that digest: this process's, and the expert
child's, which is made, and its file checked, before the child enters the sandbox. The child makes
it in this process's working directory, so a relative path that is no file kwarg (a directory)
names the same thing there, and the admission fails when the child's first observation from
``--seed`` is not this process's.

``<dir>`` gets ``task.json`` (the admission: rates, verdicts, task returns, reasons; the programs'
SHA-256; the environment's ``kwargs`` and ``assets``), ``checker.py``, ``expert.py`` and
``expert_actions.npz`` (the replayed actions, per episode). A task that was not admitted also gets
``traces`` there: an episode of the expert's that the checker failed, one of the random policy's that
it passed, or both, as a few of its steps (observation, action, the environment's own reward), so
that whoever wrote the programs can see what they did.
``<dir>`` must not already hold a ``task.json``. The last line printed is its path. Exit 0 also for a
task that was not admitted (``admitted`` says so); 3 when the host cannot isolate the programs; 1 on
any other refusal or failure.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import io
import json
import math
import sys
from pathlib import Path

import numpy as np

from pi_embodied_services.rl import sandbox
from pi_embodied_services.rl.env_kwargs import EnvKwargs, child_setup, make_as_parent
from pi_embodied_services.rl.reward import RewardError, check_function
from pi_embodied_services.rl.sandbox import IsolationError, SandboxError

CHECK = ("observations", "actions", "infos")
ACT = ("obs", "step")
#: What is read back of the children's files.
ACTIONS_BYTES = 32 << 20
VERDICTS_BYTES = 1 << 20
#: The longest info array kept per key (longer ones are dropped from the checker's infos).
INFO_ARRAY = 64
#: A trace's size: its steps, evenly spaced with the first and the last, and the numbers kept of each observation or action.
TRACE_STEPS = 12
TRACE_NUMBERS = 32


def _load(source: str, name: str, signature: tuple[str, ...], what: str):
    check_function(source, name, signature, what)
    scope: dict = {"__name__": what.replace(" ", "_")}
    exec(compile(source, f"<{what}>", "exec"), scope)  # noqa: S102 (in the sandboxed child only)
    return scope[name]


def info_numbers(info: dict) -> dict:
    """The part of a step's info a checker sees: finite numbers, booleans and short numeric arrays, by key."""
    out = {}
    for k, v in info.items():
        if not isinstance(k, str):
            continue
        if isinstance(v, (bool, np.bool_)):
            out[k] = bool(v)
        elif isinstance(v, (int, float, np.integer, np.floating)) and math.isfinite(
            float(v)
        ):
            out[k] = float(v) if isinstance(v, (float, np.floating)) else int(v)
        elif (
            isinstance(v, np.ndarray)
            and v.dtype.kind in "biuf"
            and 0 < v.size <= INFO_ARRAY
        ):
            a = v.astype(np.float64).reshape(-1)
            if np.all(np.isfinite(a)):
                out[k] = a.tolist()
    return out


def as_action(a, sp: dict):
    """An expert's return value as an action for the environment; RewardError when it is not one."""
    if sp["kind"] == "discrete":
        if (
            isinstance(a, (bool, np.bool_))
            or not isinstance(a, (int, np.integer))
            and not (
                isinstance(a, np.ndarray) and a.shape == () and a.dtype.kind in "iu"
            )
        ):
            raise RewardError(f"`act` returned {type(a).__name__}, not an action index")
        i = int(a)
        if not 0 <= i < sp["act_dim"]:
            raise RewardError(
                f"`act` returned {i}, not an action in [0, {sp['act_dim']})"
            )
        return i
    try:
        x = np.asarray(a, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        raise RewardError(
            f"`act` returned {type(a).__name__}, not {sp['act_dim']} numbers"
        ) from None
    if x.shape != (sp["act_dim"],) or not np.all(np.isfinite(x)):
        raise RewardError(
            f"`act` returned {list(x.shape)} values, not {sp['act_dim']} finite numbers"
        )
    return np.clip(x, sp["low"], sp["high"]).astype(np.float32)


def _spaces(env) -> dict:
    from pi_embodied_services.rl import ppo

    return ppo.spaces_of(env)


# ---------------------------------------------------------------------------
# The children


def _expert_child() -> None:
    setup = sandbox.setup_of()
    for name in setup["imports"]:
        importlib.import_module(name)
    # Made before the sandbox: a file among the kwargs is read, and checked against the digest the
    # parent recorded, while this process can still read it. Made as the parent made its own, so
    # the actions replayed there were chosen on the same environment.
    env = make_as_parent(setup)
    sp = _spaces(env)
    sandbox.enter(setup)
    act = _load(Path("expert.py").read_text(encoding="utf-8"), "act", ACT, "expert")
    episodes = {}
    for e in range(setup["episodes"]):
        obs, _ = env.reset(seed=setup["seed"] + e)
        actions = []
        for t in range(setup["horizon"]):
            a = as_action(act(obs, t), sp)
            actions.append(a)
            obs, _, terminated, truncated, _ = env.step(a)
            if terminated or truncated:
                break
        dtype = np.int64 if sp["kind"] == "discrete" else np.float32
        shape = (0,) if sp["kind"] == "discrete" else (0, sp["act_dim"])
        episodes[f"e{e}"] = (
            np.asarray(actions, dtype=dtype)
            if actions
            else np.zeros(shape, dtype=dtype)
        )
    np.savez("actions.npz", **episodes)


def _checker_child() -> None:
    setup = sandbox.setup_of()
    sandbox.enter(setup)
    check = _load(
        Path("checker.py").read_text(encoding="utf-8"), "check", CHECK, "checker"
    )
    infos = json.loads(Path("infos.json").read_text(encoding="utf-8"))
    verdicts = []
    with np.load("trajectories.npz", allow_pickle=False) as npz:
        for i in range(len(infos)):
            v = check(npz[f"obs{i}"], npz[f"act{i}"], infos[i])
            if not isinstance(v, (bool, np.bool_)):
                raise RewardError(
                    f"`check` returned {type(v).__name__}, not True or False"
                )
            verdicts.append(bool(v))
    Path("verdicts.json").write_text(json.dumps(verdicts), encoding="utf-8")


# ---------------------------------------------------------------------------
# This process: reading back, replaying, admitting


def read_actions(
    data: bytes, episodes: int, horizon: int, sp: dict
) -> list[np.ndarray]:
    """The expert child's actions: one array per episode, at most ``horizon`` valid actions each; SandboxError otherwise."""
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as npz:
            got = {k: np.asarray(npz[k]) for k in npz.files}
    except Exception as e:  # noqa: BLE001 (any unreadable file is the same refusal)
        raise SandboxError(
            f"the expert's actions are not readable as arrays: {type(e).__name__}"
        ) from None
    want = [f"e{e}" for e in range(episodes)]
    if sorted(got) != sorted(want):
        raise SandboxError(
            f"the expert's actions are for episodes {sorted(got)}, not {want}"
        )
    out = []
    for k in want:
        a = got[k]
        if len(a) > horizon:
            raise SandboxError(
                f"the expert's {k} has {len(a)} actions, more than the horizon {horizon}"
            )
        if sp["kind"] == "discrete":
            if a.ndim != 1 or (
                a.size
                and (
                    a.dtype.kind not in "iu" or a.min() < 0 or a.max() >= sp["act_dim"]
                )
            ):
                raise SandboxError(f"the expert's {k} is not a list of action indices")
            out.append(a.astype(np.int64))
        else:
            if (
                a.ndim != 2
                or a.shape[1] != sp["act_dim"]
                or a.dtype.kind != "f"
                or not np.all(np.isfinite(a))
            ):
                raise SandboxError(
                    f"the expert's {k} is not a list of {sp['act_dim']}-number actions"
                )
            out.append(
                np.clip(a.astype(np.float64), sp["low"], sp["high"]).astype(np.float32)
            )
    return out


def rollout(
    env, seed: int, actions=None, horizon: int = 0, sp: dict | None = None, policy=None
) -> dict:
    """One episode from ``seed``: the given actions replayed, or (``actions`` None) ``policy(obs)`` (a
    trusted function, such as a trained policy) or else a random policy for ``horizon`` steps. Its
    observations, actions, the checker's infos, the task return and the environment's own success flag
    (None when it reports none)."""
    obs, _ = env.reset(seed=seed)
    observations = [np.asarray(obs, dtype=np.float64).reshape(-1)]
    taken, infos, rewards, flag = [], [], [], None
    if actions is None and policy is None:
        env.action_space.seed(seed)
    steps = len(actions) if actions is not None else horizon
    for t in range(steps):
        if actions is not None:
            a = actions[t]
        elif policy is not None:
            a = policy(obs)
        else:
            a = env.action_space.sample()
        obs, r, terminated, truncated, info = env.step(a)
        observations.append(np.asarray(obs, dtype=np.float64).reshape(-1))
        taken.append(a)
        infos.append(info_numbers(info))
        rewards.append(float(r))
        flag = next(
            (bool(info[k]) for k in ("is_success", "success") if k in info), flag
        )
        if terminated or truncated:
            break
    if sp is not None and sp["kind"] == "discrete":
        acts = np.asarray(taken, dtype=np.int64).reshape(-1)
    else:
        width = sp["act_dim"] if sp is not None else (len(taken[0]) if taken else 0)
        acts = np.asarray(taken, dtype=np.float64).reshape(len(taken), width)
    return {
        "obs": np.stack(observations),
        "act": acts,
        "infos": infos,
        "rewards": rewards,
        "return": sum(rewards, 0.0),
        "success": flag,
    }


def judge(
    checker: str, episodes: list[dict], where: dict, timeout: float
) -> list[bool]:
    """The checker's verdict on each episode (``rollout``'s), from its own sandboxed child, which sees
    the episodes' observations, actions and info numbers only; SandboxError when it gives none."""
    arrays = {}
    for i, e in enumerate(episodes):
        arrays[f"obs{i}"], arrays[f"act{i}"] = e["obs"], e["act"]
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    files = {
        "checker.py": checker,
        "trajectories.npz": buf.getvalue(),
        "infos.json": json.dumps([e["infos"] for e in episodes]),
    }
    with sandbox.run_child(
        "pi_embodied_services.rl.gen_task:_checker_child",
        {},
        files,
        where,
        timeout,
        "the checker",
    ) as (work, _):
        raw = sandbox.read_file(work / "verdicts.json", VERDICTS_BYTES, "verdicts")
    try:
        verdicts = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        raise SandboxError("the checker's verdicts are not JSON") from None
    if not (
        isinstance(verdicts, list)
        and len(verdicts) == len(episodes)
        and all(isinstance(v, bool) for v in verdicts)
    ):
        raise SandboxError(f"the checker's verdicts are not {len(episodes)} booleans")
    return verdicts


def _summary(episodes: list[dict], verdicts: list[bool]) -> dict:
    flags = [e["success"] for e in episodes]
    return {
        "verdicts": verdicts,
        "checker_rate": sum(verdicts) / len(verdicts),
        "mean_task_return": float(np.mean([e["return"] for e in episodes])),
        "env_success_rate": None
        if any(f is None for f in flags)
        else sum(flags) / len(flags),
        "lengths": [len(e["act"]) for e in episodes],
    }


def _numbers(values) -> list:
    """The first numbers of an observation or an action to four significant digits; null for one that is not finite."""
    flat = np.asarray(values, dtype=np.float64).reshape(-1)[:TRACE_NUMBERS]
    return [float(f"{v:.4g}") if math.isfinite(v) else None for v in flat]


def trace(who: str, index: int, episode: dict) -> dict:
    """Some steps of one episode: what was seen, what was done there and what the environment paid for it.
    The last one is the observation the episode ended on, with no action."""
    n = len(episode["act"])
    at = sorted({round(i * n / (TRACE_STEPS - 1)) for i in range(TRACE_STEPS)})
    return {
        "who": who,
        "episode": index,
        "steps": [
            {
                "step": t,
                "observation": _numbers(episode["obs"][t]),
                "action": _numbers(episode["act"][t]) if t < n else None,
                "reward": _numbers(episode["rewards"][t])[0] if t < n else None,
            }
            for t in at
        ],
    }


def run(args) -> dict:
    out = Path(args.out)
    if (out / "task.json").exists():
        raise ValueError(
            f"{out / 'task.json'} already exists: an admission never overwrites another's"
        )
    if args.episodes < 1:
        raise ValueError(f"--episodes must be >= 1, not {args.episodes}")
    for name in ("min_expert", "max_random"):
        if not 0 <= getattr(args, name) <= 1:
            raise ValueError(
                f"--{name.replace('_', '-')} must be in [0, 1], not {getattr(args, name)}"
            )
    checker = sandbox.program(args.checker, "checker")
    expert = sandbox.program(args.expert, "expert")
    check_function(checker, "check", CHECK, "checker")
    check_function(expert, "act", ACT, "expert")
    where = sandbox.isolation()
    kwargs = EnvKwargs.read(args.kwargs)
    for module in args.imports:
        importlib.import_module(module)
    import gymnasium

    env = kwargs.make(args.env)
    try:
        sp = _spaces(env)
        limit = getattr(env.spec, "max_episode_steps", None)
        horizon = args.horizon if args.horizon is not None else (limit or 500)
        if horizon < 1:
            raise ValueError(f"--horizon must be >= 1, not {horizon}")
        setup = {**child_setup(kwargs, args.env, env, args.seed), "imports": list(args.imports),
                 "episodes": args.episodes, "seed": args.seed, "horizon": horizon}  # fmt: skip
        with sandbox.run_child(
            "pi_embodied_services.rl.gen_task:_expert_child", setup, {"expert.py": expert}, where, args.timeout,
            "the expert",
        ) as (work, _):  # fmt: skip
            actions = read_actions(sandbox.read_file(work / "actions.npz", ACTIONS_BYTES, "actions"),
                                   args.episodes, horizon, sp)  # fmt: skip
        seeds = [args.seed + e for e in range(args.episodes)]
        replayed = [rollout(env, s, a, sp=sp) for s, a in zip(seeds, actions)]
        randoms = [rollout(env, s, None, horizon, sp) for s in seeds]
    finally:
        env.close()
    both = replayed + randoms
    verdicts = judge(checker, both, where, args.timeout)
    ex, rnd = (
        _summary(replayed, verdicts[: args.episodes]),
        _summary(randoms, verdicts[args.episodes :]),
    )
    reasons, traces = [], []
    if ex["checker_rate"] < args.min_expert:
        i = ex["verdicts"].index(False)
        traces.append(trace("expert", i, replayed[i]))
        reasons.append(
            f"the checker passes {ex['checker_rate']:.0%} of the expert's episodes, below {args.min_expert:.0%}"
        )
    if rnd["checker_rate"] > args.max_random:
        i = rnd["verdicts"].index(True)
        traces.append(trace("random", i, randoms[i]))
        reasons.append(
            f"the checker passes {rnd['checker_rate']:.0%} of a random policy's episodes, above {args.max_random:.0%}"
        )
    out.mkdir(parents=True, exist_ok=True)
    (out / "checker.py").write_text(checker, encoding="utf-8")
    (out / "expert.py").write_text(expert, encoding="utf-8")
    np.savez(out / "expert_actions.npz", **{f"e{e}": a for e, a in enumerate(actions)})
    sha = lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest()  # noqa: E731
    body = {
        "env": args.env,
        **kwargs.record(),
        "imports": list(args.imports),
        "gymnasium": gymnasium.__version__,
        "horizon": horizon,
        "seed": args.seed,
        "episodes": args.episodes,
        "checker_sha256": sha(checker),
        "expert_sha256": sha(expert),
        "actions": {
            "file": "expert_actions.npz",
            "sha256": hashlib.sha256(
                (out / "expert_actions.npz").read_bytes()
            ).hexdigest(),
        },
        "thresholds": {"min_expert": args.min_expert, "max_random": args.max_random},
        "expert": ex,
        "random": rnd,
        "admitted": not reasons,
        "reasons": reasons,
        **({"traces": traces} if traces else {}),
        "isolation": where,
    }
    (out / "task.json").write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    return body


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--env", required=True)
    ap.add_argument("--checker", required=True)
    ap.add_argument("--expert", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--horizon", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-expert", type=float, default=0.8)
    ap.add_argument("--max-random", type=float, default=0.2)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--import", dest="imports", action="append", default=[])
    ap.add_argument(
        "--kwargs", help="a JSON object of the environment's keyword arguments"
    )
    args = ap.parse_args(argv)
    try:
        run(args)
    except IsolationError as e:
        print(f"rl.gen_task: {e}", file=sys.stderr)
        return sandbox.EXIT_NOT_ISOLATED
    except (RewardError, ValueError, OSError, ImportError, SandboxError) as e:
        print(f"rl.gen_task: {e}", file=sys.stderr)
        return 1
    print(Path(args.out) / "task.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
