"""Bilevel task and motion planning over the built-in PDDL planner (``exec/tamp:bilevel``).

    python -m pi_embodied_services.symbolic.tamp --world <name | dir> --describe [--trust-refiners <dir>]
    python -m pi_embodied_services.symbolic.tamp --world <name | dir> [--goal <file>] --out <dir>
        [--seed 0] [--samples 16] [--max-samples 2000] [--skeletons 16] [--timeout 60]
        [--search bfs] [--max-nodes 200000] [--trust-refiners <dir>]

A world for this job is a symbolic world (``plan.py``: ``domain.pddl``, ``world.pddl``, ``task.md``) with
two more files: ``state.json``, the continuous state its facts are read from, and ``refiners.py``, the
geometry. ``obstruction`` ships here.

The task level asks the planner (``pddl.search``) for a skeleton: a plan for the goal (``--goal``, a
``(:goal ...)`` form over the world's objects; the world's own goal without it) from the world's facts.
The motion level then refines the skeleton step by step. A step's refiner (``REFINERS[<action>]`` in
refiners.py) is called with the continuous state, the step's arguments and the run's random generator;
it draws the step's continuous parameters and answers ``{"ok": True, "params": {...}, "state": <the
state after the step>}`` or ``{"ok": False, "reason": <a short sentence>}``. The facts of the state it
returned (``facts(state)``, over ``PREDICATES``) must be the ones the action's effects give, or the
sample is refused. A step gets ``--samples`` draws; when none works the search goes back to the step
before it and draws that one again (a refiner that has nothing to draw says ``"deterministic": True``
and is not drawn again; one whose failure no other draw can change says ``"final": True``).

When the refinement of a skeleton gives up, the step it never got past, in the symbolic state it was
tried from, is forbidden to the planner (``forbidden`` of ``pddl.search``), and the task level is asked
again, up to ``--skeletons`` times. Forbidding is as strong as the sampling was: the step is dropped
after a bounded number of draws, which is no proof that it cannot be done, and it is dropped for every
continuous state with those facts, though the draws saw only the ones the earlier steps' samples led
to. So ``infeasible`` (the planner has no skeleton left) means "not found within these budgets".

``--max-samples`` bounds the draws of one skeleton and ``--timeout`` the whole job in seconds. A
refinement that one of the two ended did not give up on a step, so nothing is forbidden for it and the
planner would only give the same skeleton again: the job ends there with ``limit``. A run is the same
for the same world, goal, seed and budgets unless the time ran out.

refiners.py is Python that runs in this process, so it is the operator's: a world shipped here, or a
folder the operator names once more with ``--trust-refiners <dir>``. A folder that holds a run's files
(or lies inside one) is refused, a link is not followed, and nothing a model wrote is loaded.

``--describe`` prints what ``plan --describe`` does, once the world's state and refiners have been
checked as a run checks them, so a launcher learns of a world it cannot use before it writes anything.

``<dir>`` gets ``refined.json`` and ``problem.pddl`` (the problem planned). ``status`` is ``solved``,
``unsolvable`` (the planner has no plan at all), ``infeasible``, ``limit`` (skeletons, a skeleton's
samples, time or the planner's own bounds) or ``invalid`` (the goal cannot be read), with the error;
``skeletons`` lists every skeleton tried with the draws each step took, why draws failed, the step it
stuck at and ``stopped`` (what ended its refinement early: the sample cap or ``time``; else null). A
stopped refinement names a step only when that step ran out of draws and no sample of it worked; ``plan``
the refined steps with their parameters; ``goal_met`` the world's goal on the facts of the state the
plan left and ``violations`` what the world's ``check`` finds wrong with that state; then the budgets,
the seed and the SHA-256 of every world file read. Exit 0 whenever refined.json was written; 1 when the
world or its refiners cannot be used or <dir> is taken.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
import time
import types
from pathlib import Path

from . import pddl
from .plan import WORLDS, describe, goal_problem, load

FILES = ("domain.pddl", "world.pddl", "state.json", "refiners.py")
# What a run of plan.py, of this job or of the launcher leaves in a folder, and what a model's attempt holds.
RUN_FILES = (
    "plan.json",
    "refined.json",
    "symbolic.json",
    "tamp.json",
    "reply.md",
    "given.pddl",
)
MAX_REFINERS = 256 * 1024


class TampError(pddl.PddlError):
    """A world whose state or refiners cannot be used; the message says what to change."""


def _inside(p: Path, root: Path) -> bool:
    return p == root or root in p.parents


def trusted(d: Path, trust: str | None) -> Path:
    """The world's refiners.py, when it is the operator's to run in this process."""
    real = d.resolve()
    for name in ("state.json", "refiners.py"):
        f = d / name
        if not f.is_file():
            raise TampError(
                f"{d.name} has no {name}: it is a symbolic world only (plan.py runs it)"
            )
        if f.is_symlink() or f.resolve().parent != real:
            raise TampError(f"{f} is a link: a world's {name} is a file of its own")
    if not _inside(real, WORLDS.resolve()):
        if trust is None:
            raise TampError(
                f"{d} is not a world shipped with the services: its refiners.py runs in this process, "
                f"so name the folder again with --trust-refiners {d} if it is yours"
            )
        if Path(trust).resolve() != real:
            raise TampError(f"--trust-refiners names {trust}, but the world is {d}")
        for up in (real, *real.parents):
            held = [n for n in RUN_FILES if (up / n).exists()]
            if held:
                raise TampError(
                    f"{d} is in a run's folder ({up} holds {held[0]}): refiners are operator files, "
                    "kept apart from what a run or a model wrote"
                )
    if (d / "refiners.py").stat().st_size > MAX_REFINERS:
        raise TampError(f"{d / 'refiners.py'} is longer than {MAX_REFINERS} bytes")
    return d / "refiners.py"


def load_refiners(file: Path, domain: pddl.Domain):
    # Compiled from the text and not imported: nothing is cached beside the operator's file.
    mod = types.ModuleType(f"tamp_refiners_{file.parent.name}")
    mod.__file__ = str(file)
    try:
        exec(compile(file.read_text(), str(file), "exec"), mod.__dict__)  # noqa: S102
    except Exception as e:  # noqa: BLE001 - whatever the operator's file raises is reported as its own
        raise TampError(f"{file} cannot be loaded: {type(e).__name__}: {e}") from e
    refiners = getattr(mod, "REFINERS", None)
    if not isinstance(refiners, dict) or not all(
        callable(f) for f in refiners.values()
    ):
        raise TampError(f"{file} needs REFINERS: a refiner per action name")
    missing = sorted(set(domain.actions) - set(refiners))
    if missing:
        raise TampError(f"{file} has no refiner for {', '.join(missing)}")
    predicates = getattr(mod, "PREDICATES", None)
    if (
        not isinstance(predicates, tuple | list)
        or not predicates
        or not callable(getattr(mod, "facts", None))
    ):
        raise TampError(
            f"{file} needs PREDICATES and facts(state): the facts a state makes true"
        )
    unknown = sorted(set(predicates) - set(domain.predicates))
    if unknown:
        raise TampError(
            f"{file} names predicates the domain lacks: {', '.join(unknown)}"
        )
    return mod


def _abstract(mod, state) -> frozenset:
    try:
        return frozenset(pddl.parse_step(f) for f in mod.facts(state))
    except Exception as e:  # noqa: BLE001
        raise TampError(f"facts(state) failed: {type(e).__name__}: {e}") from e


def _symbolic(mod, state: frozenset) -> frozenset:
    return frozenset(a for a in state if a[0] in mod.PREDICATES)


def _show(atoms) -> str:
    return " ".join(sorted(pddl.show_atom(a) for a in atoms)) or "nothing"


def _violations(mod, state) -> list[str]:
    if not callable(getattr(mod, "check", None)):
        return []
    try:
        return [str(v) for v in mod.check(state)]
    except Exception as e:  # noqa: BLE001
        raise TampError(f"check(state) failed: {type(e).__name__}: {e}") from e


def refine(
    mod,
    skeleton: list[pddl.Ground],
    states: list[frozenset],
    state0,
    rng,
    samples: int,
    max_samples: int,
    deadline: float,
) -> dict:
    """Depth-first over the samples of each step. ``states[k]`` is the symbolic state step ``k`` starts from."""
    n = len(skeleton)
    frames = [{"state": state0, "tries": 0, "closed": False}]
    params: list[dict] = []
    drawn = [0] * n
    why: list[dict[str, int]] = [{} for _ in range(n)]
    # Per step: the visits that ran out of draws, and the samples that worked.
    spent = [0] * n
    passed = [0] * n
    total = backtracks = deepest = 0
    stopped = None
    while len(frames) <= n:
        k = len(frames) - 1
        f = frames[k]
        if f["closed"] or f["tries"] >= samples:
            spent[k] += 1
            frames.pop()
            if not frames:
                break
            params.pop()
            backtracks += 1
            continue
        if total >= max_samples:
            stopped = (
                f"the skeleton's {max_samples} samples (--max-samples) were used up"
            )
            break
        if time.monotonic() > deadline:
            stopped = "time"
            break
        g = skeleton[k]
        f["tries"] += 1
        total += 1
        drawn[k] += 1
        deepest = max(deepest, k)
        try:
            out = mod.REFINERS[g.name](copy.deepcopy(f["state"]), g.args, rng)
        except Exception as e:  # noqa: BLE001
            raise TampError(
                f"the refiner of {g.name} failed on {g.show()}: {type(e).__name__}: {e}"
            ) from e
        if not isinstance(out, dict) or not isinstance(out.get("ok"), bool):
            raise TampError(f"the refiner of {g.name} must answer a dict with ok")
        reason = None
        if not out["ok"]:
            reason = out.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                raise TampError(
                    f"the refiner of {g.name} gave no reason with ok: False"
                )
            f["closed"] = out.get("final") is True
        else:
            if not isinstance(out.get("params"), dict) or "state" not in out:
                raise TampError(
                    f"the refiner of {g.name} must answer params and state with ok: True"
                )
            # Only once a sample of a step with nothing to draw has been taken is the step closed.
            f["closed"] = out.get("deterministic") is True
            got, want = _abstract(mod, out["state"]), _symbolic(mod, states[k + 1])
            if got != want:
                reason = f"the state after it has {_show(got - want)} and lacks {_show(want - got)}, unlike the action's effects"
        if reason is not None:
            why[k][reason] = why[k].get(reason, 0) + 1
            continue
        passed[k] += 1
        params.append(out["params"])
        frames.append({"state": out["state"], "tries": 0, "closed": False})
    steps = [
        {
            "index": k,
            "step": g.show(),
            "samples": drawn[k],
            "failures": dict(sorted(why[k].items())),
        }
        for k, g in enumerate(skeleton)
    ]
    done = len(frames) == n + 1
    res = {
        "refined": done,
        "samples": total,
        "backtracks": backtracks,
        "steps": steps,
        "stuck_at": None,
        "step": None,
        "reason": None,
        "stopped": stopped,
    }
    if done:
        res["plan"] = [
            {"step": g.show(), "params": p}
            for g, p in zip(skeleton, params, strict=True)
        ]
        res["state"] = frames[-1]["state"]
        return res
    # The step no sample ever got past: every draw at the deepest step reached failed, or the next
    # step would have been reached. A refinement the cap or the clock ended is different: the deepest
    # step may have been left in the middle of its draws, or its last sample may have worked, so it is
    # named only when a visit of it ran out of draws and no sample of it worked.
    if stopped is not None and not (spent[deepest] and not passed[deepest]):
        return res
    g = skeleton[deepest]
    top = sorted(why[deepest].items(), key=lambda kv: (-kv[1], kv[0]))
    res["stuck_at"] = deepest
    res["reason"] = (
        f"none of {drawn[deepest]} samples worked ("
        + "; ".join(f"{r}: {c}" for r, c in top[:4])
        + ")"
    )
    res["step"] = g.show()
    return res


def load_world(name: str, trust: str | None):
    """The world with its refiners and continuous state, checked: the state's facts are the world's."""
    d, _, domain, world, _ = load(name)
    mod = load_refiners(trusted(d, trust), domain)
    try:
        state0 = json.loads((d / "state.json").read_text())
    except ValueError as e:
        raise TampError(f"{d / 'state.json'} is not JSON: {e}") from e
    got, want = _abstract(mod, state0), _symbolic(mod, world.init)
    if got != want:
        raise TampError(
            f"state.json and world.pddl disagree: the state has {_show(got - want)} and lacks {_show(want - got)}"
        )
    bad = _violations(mod, state0)
    if bad:
        raise TampError(f"state.json is not a state of the world: {'; '.join(bad)}")
    return d, domain, world, mod, state0


def run(args, loaded) -> dict:
    start = time.monotonic()
    deadline = start + args.timeout
    d, domain, world, mod, state0 = loaded
    given = Path(args.goal).read_text() if args.goal else None
    out: dict = {
        "world": d.name,
        "goal": "given" if args.goal else "world",
        "seed": args.seed,
        "budgets": {
            "samples": args.samples,
            "max_samples": args.max_samples,
            "skeletons": args.skeletons,
            "timeout": args.timeout,
            "search": args.search,
            "max_nodes": args.max_nodes,
        },
        "status": "invalid",
        "error": None,
        "skeletons": [],
        "plan": [],
        "samples": 0,
        "expanded": 0,
        "goal_met": None,
        "violations": None,
        "final_facts": None,
        "final_state": None,
        "seconds": 0.0,
        "sha256": {
            **{n: hashlib.sha256((d / n).read_bytes()).hexdigest() for n in FILES},
            "given": hashlib.sha256(given.encode()).hexdigest() if given else None,
            "problem": None,
        },
    }
    try:
        ptext = (
            goal_problem(given, domain, world)
            if given is not None
            else (d / "world.pddl").read_text()
        )
        out["sha256"]["problem"] = hashlib.sha256(ptext.encode()).hexdigest()
        (Path(args.out) / "problem.pddl").write_text(ptext)
        problem = pddl.parse_problem(ptext, domain)
        actions = pddl.ground(domain, problem)
    except pddl.PddlError as e:
        out["error"] = str(e)
        return out
    rng = random.Random(args.seed)
    forbidden: set = set()
    last = None
    status, error = (
        "limit",
        f"none of the first {args.skeletons} skeletons could be refined",
    )
    for i in range(args.skeletons):
        left = deadline - time.monotonic()
        if left <= 0:
            error = f"no refined plan within {args.timeout} s"
            break
        res = pddl.search(
            problem, actions, args.search, args.max_nodes, left, frozenset(forbidden)
        )
        out["expanded"] += res.expanded
        if res.status == "unsolvable":
            status, error = (
                (
                    "infeasible",
                    f"none of the {i} skeletons the planner has could be refined",
                )
                if i
                else ("unsolvable", "no plan reaches this goal from this initial state")
            )
            break
        if res.status == "limit":
            error = f"the planner found no skeleton within {args.max_nodes} expanded states or the {args.timeout} s"
            break
        states = [problem.init]
        for g in res.plan:
            states.append(pddl.apply(states[-1], g))
        r = refine(
            mod,
            res.plan,
            states,
            state0,
            rng,
            args.samples,
            args.max_samples,
            deadline,
        )
        out["samples"] += r["samples"]
        entry = {
            "index": i,
            "plan": [g.show() for g in res.plan],
            "expanded": res.expanded,
            "status": "refined" if r["refined"] else "failed",
            "samples": r["samples"],
            "backtracks": r["backtracks"],
            "steps": r["steps"],
            "stuck_at": r["stuck_at"],
            "step": r["step"],
            "reason": r["reason"],
            "stopped": r["stopped"],
            "forbidden": None,
        }
        out["skeletons"].append(entry)
        if r["refined"]:
            final = r["state"]
            facts = _abstract(mod, final)
            # The facts refiners.py does not read off the state stay as the plan's effects left them.
            sym = frozenset(a for a in states[-1] if a[0] not in mod.PREDICATES) | facts
            out.update(
                status="solved",
                plan=r["plan"],
                goal_met=pddl.goal_met(sym, world.goal),
                violations=_violations(mod, final),
                final_facts=sorted(pddl.show_atom(a) for a in sym),
                final_state=final,
            )
            status, error = "solved", None
            break
        last = entry
        # The cap or the clock ended this refinement, the search did not give a step up: nothing is
        # forbidden on its account, and the planner would answer with this skeleton again.
        if r["stopped"] is not None:
            error = (
                f"no refined plan within {args.timeout} s"
                if r["stopped"] == "time"
                else f"{r['stopped']} before {' '.join(entry['plan'])} was refined or given up"
            )
            break
        k = r["stuck_at"]
        forbidden.add((states[k], res.plan[k]))
        entry["forbidden"] = {
            "step": res.plan[k].show(),
            "facts": sorted(pddl.show_atom(a) for a in states[k]),
        }
    if status != "solved" and last is not None and last["stuck_at"] is not None:
        error += (
            f"; at step {last['stuck_at'] + 1}, {last['step']}, {last['reason']}"
            if last["stopped"] is not None
            else f"; the last, {' '.join(last['plan'])}, stuck at step {last['stuck_at'] + 1}, {last['step']}: {last['reason']}"
        )
    out.update(status=status, error=error, seconds=round(time.monotonic() - start, 3))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pi_embodied_services.symbolic.tamp")
    ap.add_argument("--world", required=True)
    ap.add_argument("--goal")
    ap.add_argument("--out")
    ap.add_argument("--describe", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--max-samples", type=int, default=2000)
    ap.add_argument("--skeletons", type=int, default=16)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--search", choices=["gbfs", "bfs"], default="bfs")
    ap.add_argument("--max-nodes", type=int, default=200_000)
    ap.add_argument("--trust-refiners")
    args = ap.parse_args(argv)
    if (
        min(args.samples, args.max_samples, args.skeletons, args.max_nodes) < 1
        or not args.timeout > 0
    ):
        ap.error(
            "--samples, --max-samples, --skeletons and --max-nodes must be >= 1 and --timeout > 0"
        )
    if args.describe == bool(args.out) or (args.describe and args.goal):
        ap.error("give --out, or --describe alone")
    try:
        if args.describe:
            load_world(args.world, args.trust_refiners)
            print(json.dumps(describe(args.world), indent=2))
            return 0
        out = Path(args.out)
        if (out / "refined.json").exists():
            raise TampError(
                f"{out / 'refined.json'} already exists: a run never overwrites another's"
            )
        # The world is checked before the folder is made, so a refused world leaves nothing behind.
        loaded = load_world(args.world, args.trust_refiners)
        out.mkdir(parents=True, exist_ok=True)
        result = run(args, loaded)
    except (pddl.PddlError, OSError) as e:
        print(f"symbolic.tamp: {e}", file=sys.stderr)
        return 1
    (out / "refined.json").write_text(json.dumps(result, indent=2) + "\n")
    print(out / "refined.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
