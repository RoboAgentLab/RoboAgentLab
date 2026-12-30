"""Plan for a symbolic world and run the plan on it (``env/mock``, ``act/symbolic``, ``exec/pddl``).

    python -m pi_embodied_services.symbolic.plan --world <name | dir> --describe
    python -m pi_embodied_services.symbolic.plan --world <name | dir> (--goal <file> | --problem <file>) --out <dir>
        [--search gbfs] [--max-nodes 200000] [--timeout 60] [--fast-downward <fast-downward.py>]

A world is a directory with ``domain.pddl`` (the actions), ``world.pddl`` (a problem whose objects and
initial state are the world's true state, and whose goal is the operator's: it judges the outcome and
is never shown to the planner) and, optionally, ``task.md`` (the instruction in words). A bare name is
one of the worlds shipped here (``worlds/``): ``blocks``, ``kitchen`` and ``obstruction`` (whose geometry
only ``tamp.py`` reads: here its plans are symbolic).

``--describe`` prints what a planner is shown, as JSON: the domain text, the objects with their types,
the true facts and the instruction.

Otherwise the symbolic action (``act/symbolic``, usually a model's) is either a goal (``--goal``: a
``(:goal ...)`` form or a bare formula over the world's objects, planned from the world's true state)
or a whole problem (``--problem``: objects, initial state and goal, all the writer's). The built-in
planner (``pddl.search``) looks for a plan; the plan then runs on the world, every precondition checked
against the true state, so a problem whose initial state was not the world's shows the step that failed
and why; and the world's own goal judges the state the plan left.

``--fast-downward`` names an installed Fast Downward to plan with instead (``fast_downward.py``); ``--search`` is then
one of its searches, ``lama-first`` unless named, and ``plan.json`` says so under ``planner``.

``<dir>`` gets ``plan.json`` (``status``: ``solved``, ``unsolvable``, ``limit`` or ``invalid``, with the
error; the plan; expanded states; the run on the world: steps executed, the failing step and its unmet
preconditions, and ``goal_met`` by the world's goal; the SHA-256 of the domain and of the problem
planned), ``problem.pddl`` (the problem planned, the world's facts with the goal in goal mode) and
``plan.txt``. ``<dir>`` must not already hold a ``plan.json``. Exit 0 whenever plan.json was written;
1 when the world itself cannot be read, <dir> is taken or an outside planner breaks down.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from . import fast_downward, pddl

WORLDS = Path(__file__).parent / "worlds"
#: The built-in planner's searches, the default first.
BUILT_IN = ("gbfs", "bfs")


def world_dir(name: str) -> Path:
    d = Path(name)
    if "/" not in name and not d.exists():
        d = WORLDS / name
    if not (d / "domain.pddl").is_file() or not (d / "world.pddl").is_file():
        shipped = ", ".join(sorted(p.name for p in WORLDS.iterdir() if p.is_dir()))
        raise pddl.PddlError(
            f"{name} is not a world: it needs domain.pddl and world.pddl (shipped: {shipped})"
        )
    return d


def load(name: str):
    d = world_dir(name)
    dtext = (d / "domain.pddl").read_text()
    domain = pddl.parse_domain(dtext)
    world = pddl.parse_problem((d / "world.pddl").read_text(), domain)
    task = (d / "task.md").read_text().strip() if (d / "task.md").is_file() else None
    return d, dtext, domain, world, task


def describe(name: str) -> dict:
    d, dtext, domain, world, task = load(name)
    return {
        "world": d.name,
        "dir": str(d.resolve()),
        "domain_name": domain.name,
        "domain": dtext,
        "objects": {**domain.constants, **world.objects},
        "facts": sorted(pddl.show_atom(a) for a in world.init),
        "task": task,
    }


def goal_problem(text: str, domain: pddl.Domain, world: pddl.Problem) -> str:
    form = pddl._sexp(text, "goal")
    if isinstance(form, list) and form[:1] == [":goal"]:
        if len(form) != 2:
            raise pddl.PddlError("(:goal ...) holds exactly one formula")
        form = form[1]
    objs = " ".join(f"{o} - {t}" for o, t in world.objects.items())
    init = " ".join(pddl.show_atom(a) for a in sorted(world.init))
    return f"(define (problem goal) (:domain {domain.name})\n  (:objects {objs})\n  (:init {init})\n  (:goal {pddl._show(form)}))\n"


def run(args) -> dict:
    d, dtext, domain, world, _ = load(args.world)
    given = Path(args.goal or args.problem).read_text()
    out: dict = {
        "world": d.name,
        "mode": "goal" if args.goal else "problem",
        "search": args.search,
        "status": "invalid",
        "error": None,
        "plan": [],
        "expanded": 0,
        "seconds": 0.0,
        "domain_sha256": hashlib.sha256(dtext.encode()).hexdigest(),
        "given_sha256": hashlib.sha256(given.encode()).hexdigest(),
        "problem_sha256": None,
        "world_run": None,
    }
    try:
        ptext = goal_problem(given, domain, world) if args.goal else given
        out["problem_sha256"] = hashlib.sha256(ptext.encode()).hexdigest()
        (Path(args.out) / "problem.pddl").write_text(ptext)
        problem = pddl.parse_problem(ptext, domain)
        limits = f"{args.max_nodes} expanded states or {args.timeout} s"
        if args.fast_downward is None:
            actions = pddl.ground(domain, problem)
            res = pddl.search(
                problem, actions, args.search, args.max_nodes, args.timeout
            )
            steps = [g.show() for g in res.plan]
        else:
            res = fast_downward.search(
                args.fast_downward,
                dtext,
                ptext,
                domain,
                problem,
                args.search,
                args.timeout,
            )
            steps = [pddl.show_atom(s) for s in res.plan]
            limits = f"{args.timeout} s ({res.reason})"
    except pddl.PddlError as e:
        out["error"] = str(e)
        return out
    out.update(
        status=res.status,
        plan=steps,
        expanded=res.expanded,
        seconds=round(res.seconds, 3),
    )
    if res.status != "solved":
        out["error"] = {
            "unsolvable": "no plan reaches this goal from this initial state",
            "limit": f"no plan found within {limits}",
        }[res.status]
        return out
    ran = pddl.execute(
        domain, world.objects, world.init, [pddl.parse_step(s) for s in out["plan"]]
    )
    state = ran.pop("state")
    ran["goal_met"] = (
        pddl.goal_met(state, world.goal) if ran["failed_at"] is None else False
    )
    ran["final_facts"] = sorted(pddl.show_atom(a) for a in state)
    out["world_run"] = ran
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pi_embodied_services.symbolic.plan")
    ap.add_argument("--world", required=True)
    ap.add_argument("--describe", action="store_true")
    ap.add_argument("--goal")
    ap.add_argument("--problem")
    ap.add_argument("--out")
    ap.add_argument("--search", choices=[*BUILT_IN, *fast_downward.SEARCHES])
    ap.add_argument("--max-nodes", type=int, default=200_000)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--fast-downward", metavar="PROGRAM")
    args = ap.parse_args(argv)
    try:
        if args.describe:
            print(json.dumps(describe(args.world), indent=2))
            return 0
        if (args.goal is None) == (args.problem is None) or not args.out:
            ap.error("give --out and exactly one of --goal, --problem (or --describe)")
        if args.max_nodes < 1 or not 0 < args.timeout < float("inf"):
            ap.error("--max-nodes must be >= 1 and --timeout > 0")
        own = args.fast_downward is None
        names = BUILT_IN if own else tuple(fast_downward.SEARCHES)
        args.search = args.search or names[0]
        if args.search not in names:
            other = "Fast Downward's: it needs --fast-downward" if own else "the built-in planner's"  # fmt: skip
            ap.error(f"--search {args.search} is {other}")
        planner = {"name": "built-in"}
        if not own:
            # Asked before anything is written: a program that is not there is the operator's to mend, not the writer's.
            said = fast_downward.version(args.fast_downward)
            planner = {"name": "fast-downward", "version": said}
        out = Path(args.out)
        if (out / "plan.json").exists():
            raise pddl.PddlError(
                f"{out / 'plan.json'} already exists: a run never overwrites another's"
            )
        out.mkdir(parents=True, exist_ok=True)
        result = {**run(args), "planner": planner}
    except (pddl.PddlError, fast_downward.FastDownwardError, OSError) as e:
        print(f"symbolic.plan: {e}", file=sys.stderr)
        return 1
    (out / "plan.txt").write_text("".join(f"{s}\n" for s in result["plan"]))
    (out / "plan.json").write_text(json.dumps(result, indent=2) + "\n")
    print(out / "plan.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
