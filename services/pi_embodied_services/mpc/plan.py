"""The planning job (``exec/mpc``): MPPI or CEM on in-process copies of a gymnasium environment.

    python -m pi_embodied_services.mpc.plan --env Pendulum-v1 --out <dir> [--planner mppi|cem]
        [--horizon 20] [--samples 64] [--iterations 2] [--noise 0.5] [--temperature 0.5 | --elites 8]
        [--episodes 2] [--max-steps <n>] [--seed 0] [--reward reward.py] [--import <module>]
        [--kwargs <json object>]

The model is the true environment: at every step the real environment's state is copied into a
second copy (``envs.py``), the planner's samples are rolled forward there, and the first action of
the plan is executed on the real one. No language model takes part, and nothing is learned.
``--kwargs`` are the keyword arguments both copies are made with (``rl/env_kwargs.py``); a file
among them is recorded by the SHA-256 of its bytes, and both copies are held to that digest.

The planner maximises the environment's own reward, or an operator's reward program (``--reward``,
``rl/reward.py``'s form, loaded in this process as ``rl.train`` loads it). A program a model wrote
is refused: it would run here with this process's rights. Either way an episode is scored by the
environment's own reward.

Writes ``<dir>/actions.npz`` (the actions executed, ``episode_<i>``), ``<dir>/reward.py`` (the
reward program, when there was one) and ``<dir>/mpc.json``: the environment and the keyword
arguments it was made with (``kwargs``, and ``assets`` for the files among them), the planner and its
settings, the evaluation per episode in seed order (shaped like ``rl.train``'s) and where its
success flags came from, the same episodes under uniformly random actions, the time it took, and
the composition that ran (``composition``: the environment, its arguments and files, the planner and the registry modules),
whether or not the environment judged the episodes. ``<dir>`` must not already hold an
``mpc.json``. The last line printed is the path of ``mpc.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from pi_embodied_services.mpc import envs, planners
from pi_embodied_services.rl import sandbox
from pi_embodied_services.rl.env_kwargs import EnvKwargs
from pi_embodied_services.rl.reward import RewardError, load_reward, reward_sha256

#: The files a reward loop (``infra/reward_loop``) and a curriculum (``infra/curriculum``) keep at
#: the top of their job directories: every program below one was written by their proposer.
LOOP_ACCOUNTS = ("loop.json", "curriculum.json")
#: The largest seed a reader of ``mpc.json`` keeps exactly: JSON numbers are doubles there.
MAX_SEED = 2**53 - 1
WHY_NOT = (
    "model-written code must not load in the planning process, where it would run with the job's "
    "rights, and running it through rl/sandbox.py is a later step; --reward takes a program the operator wrote"
)


def model_written(path: Path) -> str | None:
    """Why the reward program at ``path`` counts as a model's, or None.

    A ``reward`` record does not say who wrote its program, so the marks are the ones the jobs
    that run a model's program leave beside it: the reward loop's or the curriculum's account in a
    directory above, or a ``train.json`` of the isolated job (``rl.isolated``, which trains only
    programs someone else wrote) next to it."""
    path = path.resolve()
    beside = path.parent / "train.json"
    if beside.is_file():
        try:
            isolated = "isolation" in json.loads(beside.read_text(encoding="utf-8"))
        except (ValueError, OSError, TypeError):
            isolated = False
        if isolated:
            return f"{beside} says it was trained in the sandbox, as a program from a model is"
    for above in path.parents:
        for name in LOOP_ACCOUNTS:
            if (above / name).is_file():
                return f"it lies in the job directory of {above / name}, whose programs a proposer wrote"
    return None


def operator_reward(path: str) -> str:
    """The text of an operator's reward program; ValueError for a record or a model's program."""
    source = sandbox.program(path, "reward program")
    try:
        record = json.loads(source)
    except ValueError:
        record = None
    if isinstance(record, dict):
        raise ValueError(
            f"{path} is a record, not a reward program. A reward record does not say whether an operator "
            f"or a model wrote its program, so none is taken: {WHY_NOT}"
        )
    why = model_written(Path(path))
    if why is not None:
        raise ValueError(f"{path} was written by a model ({why}): {WHY_NOT}")
    return source


def composition(body: dict) -> dict:
    """What ran, from an account's own fields, in the terms an ``eval_report``'s composition uses.

    It is part of every account, judged or not, so the record of a job whose environment names no
    success still says which planner and modules it was. The reward program is left out (two
    programs planned alike have one composition); ``act/reward`` says whether one steered the plan.
    ``judge`` is null when no episode was judged. The environment's keyword arguments are among the
    params, without the ones that named a file: those are ``assets``, by the SHA-256 of the file,
    so a path is never compared. Each is there only when there are some, so the composition of a
    job given no kwargs is the one a job wrote before the job took any."""
    judge = {"info": "env", "terminated": "env:terminated", None: None}
    return {
        "robot": f"gym:{body['env']}",
        "planner": "mpc",
        "params": {
            "planner": body["planner"],
            "settings": body["settings"],
            "model": body["model"],
            "seed": body["seed"],
            "imports": body["imports"],
            "gymnasium": body["gymnasium"],
            "eval_episodes": body["evaluation"]["episodes"],
            "judge": judge[body["success_from"]],
            **({"kwargs": body["kwargs"]} if body["kwargs"] else {}),
        },
        "modules": sorted(
            [f"exec/mpc:{body['planner']}"]
            + (["act/reward"] if body["reward_sha256"] is not None else [])
        ),
        **(
            {"assets": {name: a["sha256"] for name, a in body["assets"].items()}}
            if body["assets"]
            else {}
        ),
    }


def _episode(env, act, seed: int, max_steps: int | None):
    """One episode under ``act(obs) -> action``: the actions, the return, and how it ended."""
    obs, info = env.reset(seed=seed)
    actions, total, terminated, truncated = [], 0.0, False, False
    while not (terminated or truncated):
        action = act(obs)
        obs, r, terminated, truncated, info = env.step(action)
        actions.append(action)
        total += float(r)
        if max_steps is not None and len(actions) >= max_steps:
            break
    return actions, total, bool(terminated), info


def run(args) -> dict:
    out = Path(args.out)
    if (out / "mpc.json").exists():
        raise ValueError(
            f"{out / 'mpc.json'} already exists: a planning job never overwrites another's"
        )
    s = planners.settings(
        args.planner,
        args.horizon,
        args.samples,
        args.iterations,
        args.noise,
        args.temperature,
        args.elites,
    )
    if args.episodes < 1:
        raise ValueError(f"--episodes must be >= 1, not {args.episodes}")
    if args.seed < 0:
        raise ValueError(f"--seed must be >= 0, not {args.seed}")
    if args.seed > MAX_SEED:
        raise ValueError(
            f"--seed must be at most {MAX_SEED}, not {args.seed}: a reader of the record keeps no "
            "larger number exactly"
        )
    if args.max_steps is not None and args.max_steps < 1:
        raise ValueError(f"--max-steps must be >= 1, not {args.max_steps}")
    source = operator_reward(args.reward) if args.reward else None
    fn = load_reward(source) if source is not None else None
    kwargs = EnvKwargs.read(args.kwargs)
    import gymnasium

    for module in args.imports:
        importlib.import_module(module)
    try:
        env = kwargs.make(args.env)
    except gymnasium.error.Error as e:
        # An unknown id is the operator's to read, like any other refusal, not a traceback.
        raise ValueError(str(e)) from None
    try:
        low, high = envs.bounds_of(env)
        adapter = envs.adapter_of(args.env)
        model = envs.Model(kwargs.make(args.env), adapter, fn)
        dtype = env.action_space.dtype
        returns, lengths, flags, seconds, taken, random_returns = [], [], [], [], {}, []
        by_termination = False
        started = time.perf_counter()
        try:
            for e in range(args.episodes):
                # One generator per episode, so an episode's plan does not depend on how many came before.
                planner = planners.Planner(
                    s, low, high, np.random.default_rng([args.seed, e])
                )

                def act(obs, planner=planner):
                    snap = envs.snapshot(env, adapter)
                    plan = planner.plan(lambda c: model.returns(snap, obs, c))
                    return plan.astype(dtype)

                t0 = time.perf_counter()
                actions, total, terminated, info = _episode(
                    env, act, args.seed + e, args.max_steps
                )
                seconds.append(round(time.perf_counter() - t0, 3))
                returns.append(total)
                lengths.append(len(actions))
                taken[f"episode_{e}"] = np.asarray(actions, dtype=dtype)
                flag = next(
                    (info[k] for k in ("is_success", "success") if k in info), None
                )
                if flag is None and adapter.success is not None:
                    flag = adapter.success(terminated)
                    by_termination = True
                flags.append(None if flag is None else bool(flag))
                print(
                    json.dumps(
                        {"episode": e, "task_return": total, "length": len(actions)}
                    ),
                    file=sys.stderr,
                )
            planning_seconds = time.perf_counter() - started
            # The same episodes under uniformly random actions: what the planner's return is read against.
            for e in range(args.episodes):
                rng = np.random.default_rng([args.seed, e, 1])
                _, total, _, _ = _episode(
                    env,
                    lambda _obs, rng=rng: rng.uniform(low, high).astype(dtype),
                    args.seed + e,
                    args.max_steps,
                )
                random_returns.append(total)
        finally:
            model.env.close()
    finally:
        env.close()
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "actions.npz", **taken)
    if source is not None:
        (out / "reward.py").write_text(source, encoding="utf-8")
    judged = [f for f in flags if f is not None]
    body = {
        "env": args.env,
        **kwargs.record(),
        "imports": list(args.imports),
        "gymnasium": gymnasium.__version__,
        "spaces": {
            # The space's own description: a Dict or Tuple space has no shape to count.
            "observation": str(env.observation_space),
            "act_dim": int(np.prod(low.shape)),
            "low": low.reshape(-1).tolist(),
            "high": high.reshape(-1).tolist(),
        },
        "model": "true_env",
        "reward_sha256": reward_sha256(source) if source is not None else None,
        "planner": s.planner,
        "settings": {**s.as_dict(), "max_steps": args.max_steps},
        "seed": args.seed,
        "evaluation": {
            "episodes": args.episodes,
            "mean_task_return": float(np.mean(returns)),
            "min_task_return": float(np.min(returns)),
            "mean_length": float(np.mean(lengths)),
            "success_rate": sum(judged) / len(judged)
            if len(judged) == args.episodes
            else None,
            "task_returns": [float(r) for r in returns],
            "lengths": lengths,
            "successes": flags,
        },
        # Who said an episode succeeded: the environment's ``info``, or its termination read by the adapter.
        "success_from": None
        if not judged
        else "terminated"
        if by_termination
        else "info",
        "baseline": {
            "policy": "random",
            "mean_task_return": float(np.mean(random_returns)),
            "task_returns": [float(r) for r in random_returns],
        },
        "timing": {
            "seconds": round(planning_seconds, 3),
            "episode_seconds": seconds,
            "model_steps": model.steps,
        },
        "actions": {
            "file": "actions.npz",
            "sha256": hashlib.sha256((out / "actions.npz").read_bytes()).hexdigest(),
        },
    }
    body["composition"] = composition(body)
    (out / "mpc.json").write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    return body


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--env", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--planner", default="mppi")
    ap.add_argument("--horizon", type=int, default=20)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--iterations", type=int, default=2)
    ap.add_argument("--noise", type=float, default=0.5)
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--elites", type=int)
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reward")
    ap.add_argument("--import", dest="imports", action="append", default=[])
    ap.add_argument(
        "--kwargs", help="a JSON object of the environment's keyword arguments"
    )
    args = ap.parse_args(argv)
    try:
        run(args)
    except (RewardError, ValueError, OSError, ImportError) as e:
        print(f"mpc.plan: {e}", file=sys.stderr)
        return 1
    print(Path(args.out) / "mpc.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
