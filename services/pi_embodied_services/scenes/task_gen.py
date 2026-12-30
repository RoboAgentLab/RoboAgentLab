"""Admitting a task that stands on a scene (``infra/gen_task``).

    python -m pi_embodied_services.scenes.task_gen --task task.json --out <dir> [--store <dir>] [--scene spec.json]
        [--expert expert.py] [--episodes 5] [--seed 0] [--settle 2.0] [--min-expert 0.8] [--max-random 0.0]
        [--timeout 600] [--judge]
    python -m pi_embodied_services.scenes.task_gen --describe --scene spec.json [--store <dir>] [--agent gripper|robot]

``--task`` is a task file (``task.py``) and ``--scene`` a scene spec or template to put into one that has none.
``--store`` is the asset store with what either names by SHA-256; it is only read.

A task is admitted when it passes every gate, each on ``--episodes`` seeds from ``--seed`` on:

- ``scene``: every scene loads, nothing in it is in something else at the start, and after ``--settle`` seconds nothing
  has left the world (``audit.py``);
- ``reset``: two resets with one seed begin the same episode;
- ``start``: the goal does not hold when an episode begins;
- ``idle``: nobody doing anything neither reaches the goal, nor breaks a rule of ``never``, nor loses a thing;
- ``random``: a random policy reaches the goal in at most ``--max-random`` of its episodes;
- ``expert``, when there is one: a program ``act(obs, step)`` reaches it in at least ``--min-expert`` of its own;
- ``reward``, when the task's program has one and there is an expert: it pays the expert more than the random policy.

A gate that fails has its reasons in words, and those after it that would say nothing more are not tried. A task without
an expert that passes the others is admitted and not ``proven``: nobody has shown yet that it can be done. ``--judge``
tries an expert on a task that was admitted before, by that one gate.

The expert runs in a sandboxed child, as in ``rl/gen_task.py``, and returns only its actions. They are run again here,
and it is this process's goal that says what they reached, so no program ever writes the account. The functions of the
task's own program run in another (``functions.py``). ``--timeout`` is for the whole job, which ends itself after it.

``<dir>`` gets ``task.json`` (the task, its scene by digest), ``files`` (an asset store with the scene and what it is
made of: all ``PiTask-v0`` needs beside the task), ``admission.json`` (the account), and with an expert
``expert.py`` and ``expert_actions.npz``. The last line printed is the account's path. Exit 0 when it was written,
whatever it says; 4 when the task was refused, with the reason on stderr; 3 when this host cannot isolate a program;
1 on anything else.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from pi_embodied_services.rl import gen_task as programs
from pi_embodied_services.rl import sandbox
from pi_embodied_services.rl.env_kwargs import EnvKwargs, child_setup
from pi_embodied_services.rl.reward import RewardError, check_function
from pi_embodied_services.rl.sandbox import IsolationError, SandboxError
from pi_embodied_services.scenes import audit as auditing
from pi_embodied_services.scenes import layout, task
from pi_embodied_services.scenes import spec as base
from pi_embodied_services.scenes.asset_store import AssetStore
from pi_embodied_services.scenes.compile import to_mjcf
from pi_embodied_services.scenes.functions import FunctionError
from pi_embodied_services.scenes.gen import EXIT_REFUSED, ending_after
from pi_embodied_services.scenes.spec import SPEC_BYTES, SpecError

FORMAT = 1
MAX_EPISODES = 200
#: How many steps of an episode are shown of one that went wrong.
SHOWN = 8
#: Seconds of the job's time that an expert does not get.
SPARE_S = 5.0


def _read(path: str, limit: int, what: str) -> bytes:
    with open(path, "rb") as f:
        raw = f.read(limit + 1)
    if len(raw) > limit:
        raise SpecError(f"the {what} is over the {limit} bytes that are taken")
    return raw


def _episode(env, seed: int, choose) -> dict:
    """One episode, ``choose(step)`` saying what is done or None when it has no more to say. What was reached, and at
    some of its steps what was seen, done and found of the goal."""
    inner = env.unwrapped
    obs, info = env.reset(seed=seed)
    rows = [(obs, None, 0.0, inner.said())]
    total, over = 0.0, False
    while not over:
        action = choose(len(rows) - 1)
        if action is None:
            break
        obs, reward, ended, late, info = env.step(action)
        total += reward
        over = ended or late
        rows.append((obs, action, reward, inner.said()))
    n = len(rows) - 1
    at = sorted({round(i * n / (SHOWN - 1)) for i in range(SHOWN)})
    numbers = programs._numbers
    return {
        "seed": seed,
        "steps": n,
        "success": bool(info["is_success"]),
        "broke": bool(info["broke"]),
        "left": bool(info["left"]),
        "return": float(total),
        "shown": [
            {
                "step": t,
                "observation": numbers(rows[t][0]),
                "action": None if rows[t][1] is None else numbers(rows[t][1]),
                "reward": float(rows[t][2]),
                "goal": rows[t][3],
            }
            for t in at
        ],
    }


def _summary(episodes: list[dict]) -> dict:
    return {
        "rate": sum(e["success"] for e in episodes) / len(episodes),
        "mean_return": float(np.mean([e["return"] for e in episodes])),
        "episodes": [{k: v for k, v in e.items() if k != "shown"} for e in episodes],
    }


def _expert(source: str, env, kwargs: EnvKwargs, args, where: dict) -> list:
    """The expert's actions on every seed, from its own sandboxed child."""
    from pi_embodied_services.scenes.task_env import ENV_ID

    horizon = env.unwrapped.task.spec["horizon"]
    setup = {
        **child_setup(kwargs, ENV_ID, env, args.seed),
        "imports": ["pi_embodied_services.scenes.task_env"],
        "episodes": args.episodes,
        "seed": args.seed,
        "horizon": horizon,
    }
    entry = "pi_embodied_services.rl.gen_task:_expert_child"
    # Ended before this process ends itself, which would leave the child to its own limits.
    left = max(1.0, args.until - time.monotonic() - SPARE_S)
    with sandbox.run_child(entry, setup, {"expert.py": source}, where, left, "the expert") as (work, _):  # fmt: skip
        raw = sandbox.read_file(work / "actions.npz", programs.ACTIONS_BYTES, "actions")
    return programs.read_actions(raw, args.episodes, horizon, programs._spaces(env))


class _Admission:
    """The gates of one task, in their order; what each found goes into the account."""

    def __init__(self, args, body: dict):
        self.args, self.body = args, body
        self.gates: dict[str, bool] = body["gates"]
        self.reasons: list[str] = body["reasons"]

    def gate(self, name: str, *reasons: str) -> bool:
        self.gates[name] = not reasons
        self.reasons += reasons
        return not reasons

    def show(self, who: str, episode: dict) -> None:
        shown = {k: episode[k] for k in ("seed", "shown", "broke", "left")}
        self.body["traces"].append({"who": who, **shown})

    def scene(self, scene, which: str) -> list[str]:
        report = auditing.audit(to_mjcf(scene), self.args.settle)
        if (report.get("start") or {}).get("count"):
            self.body["fixes"] += [f["text"] for f in layout.fixes(scene, auditing.PENETRATION)]  # fmt: skip
        return [f"{which}{r}" for r in report["reasons"]]

    def scenes(self, env) -> bool:
        """Of a template, the scene of every seed's episode."""
        out = []
        for seed in self.seeds:
            env.reset(seed=seed)
            out += self.scene(env.unwrapped.world.scene, f"the scene of seed {seed}: ")
        return self.gate("scene", *out)

    @property
    def seeds(self) -> range:
        return range(self.args.seed, self.args.seed + self.args.episodes)

    def begins(self, env) -> bool:
        ok = True
        solved, uneven = [], []
        for seed in self.seeds:
            first, info = env.reset(seed=seed)
            again, _ = env.reset(seed=seed)
            if not np.array_equal(first, again):
                uneven.append(seed)
            if info["is_success"]:
                solved.append(seed)
        said = env.unwrapped.said()
        ok &= self.gate("reset", *([f"two resets with one seed do not begin the same episode (seeds {uneven})"] if uneven else []))  # fmt: skip
        found = f"; of the last one: {'; '.join(said)}" if said else ""
        ok &= self.gate("start", *([f"the goal holds before anybody acts, on seeds {solved}{found}"] if solved else []))  # fmt: skip
        return ok

    def idle(self, env) -> bool:
        still = np.zeros(env.action_space.shape, np.float32)
        ran = [_episode(env, seed, lambda _: still) for seed in self.seeds]
        self.body["idle"] = _summary(ran)
        out = []
        for key, what in (
            ("success", "reaches the goal"),
            ("broke", "breaks a rule of never"),
            ("left", "ends with a thing outside the world, or the simulation broken"),
        ):
            bad = [e for e in ran if e[key]]
            if bad:
                out.append(f"doing nothing {what}, on {len(bad)} of {len(ran)} seeds")
                self.show("idle", bad[0])
        return self.gate("idle", *out)

    def random(self, env) -> bool:
        ran = []
        for seed in self.seeds:
            env.action_space.seed(seed)
            ran.append(_episode(env, seed, lambda _: env.action_space.sample()))
        self.body["random"] = of = _summary(ran)
        if of["rate"] <= self.args.max_random:
            return self.gate("random")
        self.show("random", next(e for e in ran if e["success"]))
        return self.gate("random", f"a random policy reaches the goal in {of['rate']:.0%} of its episodes, above {self.args.max_random:.0%}")  # fmt: skip

    def expert(self, env, kwargs: EnvKwargs, source: str, where: dict, out: Path) -> bool:  # fmt: skip
        try:
            actions = _expert(source, env, kwargs, self.args, where)
        except SandboxError as e:
            return self.gate("expert", str(e))
        np.savez(out / "expert_actions.npz", **{f"e{k}": a for k, a in enumerate(actions)})  # fmt: skip
        ran = []
        for seed, a in zip(self.seeds, actions):
            ran.append(_episode(env, seed, lambda k, a=a: a[k] if k < len(a) else None))
        self.body["expert"] = of = _summary(ran)
        if of["rate"] >= self.args.min_expert:
            return self.gate("expert")
        bad = next(e for e in ran if not e["success"])
        self.show("expert", bad)
        why = "; ".join(bad["shown"][-1]["goal"])
        return self.gate("expert", f"the expert reaches the goal in {of['rate']:.0%} of its episodes, below {self.args.min_expert:.0%}" + (f" (seed {bad['seed']} ended with: {why})" if why else ""))  # fmt: skip


def describe(env) -> dict:
    """What whoever writes a goal or an expert for this scene has to know."""
    inner = env.unwrapped
    obs, _ = env.reset(seed=0)
    state = inner._state()
    things = {
        name: {
            "free": of["free"],
            "links": sorted(of["links"]),
            "pos": [round(v, 4) for v in state["things"][name]["pos"]],
            "box": [[round(v, 4) for v in end] for end in state["things"][name]["box"]],
        }
        for name, of in inner.world.has["things"].items()
    }
    joints = {n: {**of, "at": round(state["joints"][n]["pos"], 4)} for n, of in inner.world.has["joints"].items()}  # fmt: skip
    return {
        "agent": inner.world.kind,
        "world": inner.world.size.tolist(),
        "things": things,
        "joints": joints,
        "actions": list(inner.actions),
        "observation": list(inner.labels),
        "first": [round(float(v), 4) for v in obs],
        "template": inner.task.template,
    }


def _describe(args) -> dict:
    import tempfile

    from pi_embodied_services.scenes.task_env import TaskEnv

    if not args.scene:
        raise ValueError("--describe needs --scene")
    scene = base.parse(_read(args.scene, SPEC_BYTES, "scene"), SPEC_BYTES)
    # Any goal will do: it is not asked.
    empty = {"version": 1, "name": "none", "instruction": "none", "scene": scene, "horizon": 1,
             "goal": {"near": ["agent", [0, 0, 0]], "within": 1}}  # fmt: skip
    if args.agent:
        empty["agent"] = {"type": args.agent}
    with tempfile.TemporaryDirectory() as made:
        file = Path(made) / "task.json"
        file.write_bytes(task.text_of(empty))
        return describe(TaskEnv(str(file), args.store))


def _options(args) -> None:
    auditing.check_options(args.settle, auditing.PENETRATION)
    if not 1 <= args.episodes <= MAX_EPISODES:
        raise ValueError(f"--episodes must be from 1 to {MAX_EPISODES}, not {args.episodes}")  # fmt: skip
    if args.seed < 0:
        raise ValueError(f"--seed must be 0 or more, not {args.seed}")
    for name in ("min_expert", "max_random"):
        if not 0 <= getattr(args, name) <= 1:
            raise ValueError(f"--{name.replace('_', '-')} must be in [0, 1], not {getattr(args, name)}")  # fmt: skip
    if args.store and not Path(args.store).is_dir():
        raise ValueError("--store must be the asset store's directory")
    if args.judge and not args.expert:
        raise ValueError("--judge needs --expert")


def run(args) -> dict:
    _options(args)
    out = Path(args.out)
    if (out / "admission.json").exists():
        raise ValueError(f"{out / 'admission.json'} already exists: an admission never overwrites another's")  # fmt: skip
    store = AssetStore(args.store) if args.store else None
    raw = _read(args.task, task.TASK_BYTES, "task")
    if args.scene:
        value = base.parse(raw, task.TASK_BYTES)
        if not isinstance(value, dict) or "scene" in value:
            raise SpecError("the task has a scene of its own, and --scene names another")  # fmt: skip
        value["scene"] = base.parse(_read(args.scene, SPEC_BYTES, "scene"), SPEC_BYTES)
        raw = task.text_of(value)
    one = task.load(raw, store)
    where = {"uid": None, "waiver": None}
    source = None
    if args.expert:
        source = sandbox.program(args.expert, "expert")
        check_function(source, "act", programs.ACT, "expert")
        where = sandbox.isolation()
    # A scene is checked before anything is written, but for a template, whose scenes are only drawn later.
    scene = None if one.template else base.validate(one.scene, store)
    out.mkdir(parents=True, exist_ok=True)
    text = task.pack(one, store, AssetStore(out / task.FILES))
    (out / "task.json").write_bytes(text)
    body = {
        "format": FORMAT,
        "name": one.spec["name"],
        "instruction": one.spec["instruction"],
        "task": {"file": "task.json", "sha256": task.sha256(text)},
        "scene_sha256": json.loads(text)["scene"],
        "template": one.template,
        "functions": list(one.functions),
        "horizon": one.spec["horizon"],
        "seed": args.seed,
        "episodes": args.episodes,
        "thresholds": {"min_expert": args.min_expert, "max_random": args.max_random},
        "judge": bool(args.judge),
        "expert_sha256": task.sha256(source.encode("utf-8")) if source else None,
        "admitted": False,
        "proven": False,
        "gates": {},
        "reasons": [],
        "fixes": [],
        "traces": [],
        "idle": None,
        "random": None,
        "expert": None,
        "isolation": where,
    }
    if source:
        (out / "expert.py").write_text(source, encoding="utf-8")
    gates = _Admission(args, body)
    if scene is None or args.judge or gates.gate("scene", *gates.scene(scene, "")):
        _try(args, gates, out, source, where)
    body["admitted"] = not body["reasons"]
    body["proven"] = body["admitted"] and bool(body["gates"].get("expert"))
    (out / "admission.json").write_text(json.dumps(body, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")  # fmt: skip
    return body


def _try(args, gates: _Admission, out: Path, source, where) -> None:
    import mujoco

    from pi_embodied_services.scenes.task_env import ENV_ID

    kwargs = EnvKwargs.read(json.dumps({"task": str((out / "task.json").resolve())}))
    env = kwargs.make(ENV_ID)
    try:
        inner = env.unwrapped
        gates.body |= {
            "mujoco": mujoco.__version__,
            "agent": inner.world.kind,
            "actions": list(inner.actions),
            "observation": list(inner.labels),
            "goal": list(inner.goal.said) if inner.goal else [],
        }
        if not args.judge:
            if inner.task.template and not gates.scenes(env):
                return
            if not (gates.begins(env) and gates.idle(env)):
                return
            gates.random(env)
        if source and gates.expert(env, kwargs, source, where, out):
            body = gates.body
            if "reward" in inner.task.functions and body["random"]:
                paid = [body[who]["mean_return"] for who in ("expert", "random")]
                bad = f"the reward pays the expert {paid[0]:.4g} an episode, and a random policy {paid[1]:.4g}"  # fmt: skip
                gates.gate("reward", *([] if paid[0] > paid[1] else [bad]))
    finally:
        env.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--task")
    ap.add_argument("--scene")
    ap.add_argument("--store")
    ap.add_argument("--out")
    ap.add_argument("--expert")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--settle", type=float, default=auditing.SETTLE_S)
    ap.add_argument("--min-expert", type=float, default=0.8)
    ap.add_argument("--max-random", type=float, default=0.0)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--describe", action="store_true")
    ap.add_argument("--agent", choices=task.AGENTS)
    args = ap.parse_args(argv)
    try:
        if args.describe:
            with ending_after(args.timeout):
                print(json.dumps(_describe(args)))
            return 0
        if not args.task or not args.out:
            raise ValueError("--task and --out are needed")
        args.until = time.monotonic() + args.timeout
        with ending_after(args.timeout):
            run(args)
    except IsolationError as e:
        print(f"scenes.task_gen: {e}", file=sys.stderr)
        return sandbox.EXIT_NOT_ISOLATED
    except (SpecError, FunctionError, RewardError) as e:
        print(f"scenes.task_gen: {e}", file=sys.stderr)
        return EXIT_REFUSED
    except (ValueError, OSError, ImportError, SandboxError) as e:
        print(f"scenes.task_gen: {e}", file=sys.stderr)
        return 1
    print(Path(args.out) / "admission.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
