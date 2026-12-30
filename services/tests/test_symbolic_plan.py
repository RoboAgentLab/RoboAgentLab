"""The PDDL planner and symbolic worlds (``pi_embodied_services.symbolic``)."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import pytest

from pi_embodied_services.symbolic import fast_downward, pddl, plan

WORLDS = Path(plan.__file__).parent / "worlds"


def world_goal(name: str) -> str:
    text = (WORLDS / name / "world.pddl").read_text()
    return text[text.index("(:goal") : text.rindex(")")]


def run(
    tmp_path: Path,
    world: str,
    *,
    goal: str | None = None,
    problem: str | None = None,
    extra=(),
) -> dict:
    tmp_path.mkdir(parents=True, exist_ok=True)
    src = tmp_path / ("goal.pddl" if goal is not None else "problem.pddl")
    src.write_text(goal if goal is not None else problem)
    out = tmp_path / "out"
    mode = "--goal" if goal is not None else "--problem"
    assert plan.main(["--world", world, mode, str(src), "--out", str(out), *extra]) == 0
    return json.loads((out / "plan.json").read_text())


@pytest.mark.parametrize("world,length", [("blocks", 12), ("kitchen", 8)])
def test_the_operators_goal_is_planned_and_met_on_each_shipped_world(
    tmp_path, world, length
):
    for search in ("gbfs", "bfs"):
        r = run(
            tmp_path / search, world, goal=world_goal(world), extra=["--search", search]
        )
        assert r["status"] == "solved", r
        assert (
            r["world_run"]["failed_at"] is None and r["world_run"]["goal_met"] is True
        )
        if search == "bfs":
            assert len(r["plan"]) == length  # breadth-first: a shortest plan
        assert (tmp_path / search / "out" / "plan.txt").read_text().splitlines() == r[
            "plan"
        ]


def test_describe_shows_the_facts_and_the_task_but_never_the_goal(capsys):
    assert plan.main(["--world", "kitchen", "--describe"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["objects"]["cup"] == "item" and d["objects"]["drawer"] == "drawer"
    assert "(at spoon drawer)" in d["facts"] and "(fragile cup)" in d["facts"]
    assert d["task"].startswith("Tidy up")
    assert "(at cup shelf)" not in json.dumps(d) and "(:goal" not in json.dumps(d)


def test_a_goal_the_instruction_did_not_ask_for_is_planned_but_judged_unmet(tmp_path):
    # the writer forgot the cup: a plan exists, it runs, and the world's goal says the task is not done
    r = run(
        tmp_path,
        "kitchen",
        goal="(and (at apple drawer) (at knife drawer) (not (open drawer)))",
    )
    assert r["status"] == "solved" and r["world_run"]["failed_at"] is None
    assert r["world_run"]["goal_met"] is False
    assert "(at cup counter)" in r["world_run"]["final_facts"]


def test_an_impossible_goal_is_proved_unsolvable_by_both_searches(tmp_path):
    # the cup is fragile: no action puts it in the drawer
    for search in ("gbfs", "bfs"):
        r = run(
            tmp_path / search,
            "kitchen",
            goal="(:goal (at cup drawer))",
            extra=["--search", search],
        )
        assert (
            r["status"] == "unsolvable" and r["plan"] == [] and r["world_run"] is None
        )
        assert r["error"] == "no plan reaches this goal from this initial state"


def test_a_search_over_its_limit_says_so(tmp_path):
    r = run(
        tmp_path,
        "blocks",
        goal=world_goal("blocks"),
        extra=["--search", "bfs", "--max-nodes", "5"],
    )
    assert r["status"] == "limit" and "5 expanded states" in r["error"]


def test_a_problem_whose_initial_state_is_not_the_worlds_fails_at_the_step_that_needed_it(
    tmp_path,
):
    # the writer believed the knife was on the counter; it is in the sink
    problem = """(define (problem mine) (:domain kitchen)
      (:objects apple knife cup spoon - item counter shelf sink - surface drawer - drawer)
      (:init (at apple counter) (at knife counter) (at cup counter) (at spoon drawer) (fragile cup) (handempty))
      (:goal (and (at knife drawer) (not (open drawer)))))"""
    r = run(tmp_path, "kitchen", problem=problem)
    assert r["status"] == "solved"
    w = r["world_run"]
    assert w["step"] == "(pick knife counter)" and w["executed"] == w["failed_at"] == r[
        "plan"
    ].index("(pick knife counter)")
    assert w["reason"] == "these preconditions did not hold: (at knife counter)"
    assert w["goal_met"] is False


def test_an_untyped_object_is_told_the_type_to_give_it(tmp_path):
    problem = """(define (problem mine) (:domain kitchen) (:objects apple knife cup spoon drawer counter shelf sink)
      (:init (at apple counter) (handempty)) (:goal (at apple shelf)))"""
    r = run(tmp_path, "kitchen", problem=problem)
    assert r["status"] == "invalid"
    assert (
        r["error"]
        == "problem :init: apple has no type in :objects (write apple - item); at wants an item"
    )


def test_a_plan_naming_an_object_the_world_lacks_fails_on_the_world(tmp_path):
    problem = """(define (problem mine) (:domain blocks) (:objects red green blue yellow white black - block)
      (:init (ontable black) (clear black) (handempty)) (:goal (holding black)))"""
    r = run(tmp_path, "blocks", problem=problem)
    assert r["plan"] == ["(pick-up black)"]
    assert (
        r["world_run"]["reason"] == "the world has no object black"
        and r["world_run"]["executed"] == 0
    )


@pytest.mark.parametrize(
    "goal,error",
    [
        ("(and (at apple drawer)", "the goal has 1 '(' that are never closed"),
        (
            "(at apple fridge)",
            "problem :goal: fridge in (at apple fridge) is not an object or constant",
        ),
        ("(at apple)", "problem :goal: (at apple) has 1 arguments, at takes 2"),
        (
            "(inside apple drawer)",
            "problem :goal: predicate inside is not declared in the domain's :predicates",
        ),
        (
            "(or (at apple drawer) (at apple shelf))",
            "problem :goal: (or ...) is not supported",
        ),
        (
            "(forall (?i - item) (at ?i drawer))",
            "problem :goal: (forall ...) is not supported",
        ),
        ("(at drawer shelf)", "problem :goal: drawer is a drawer, at wants an item"),
    ],
)
def test_a_goal_the_planner_cannot_read_is_invalid_with_a_sentence_to_fix_it(
    tmp_path, goal, error
):
    r = run(tmp_path, "kitchen", goal=goal)
    assert r["status"] == "invalid" and r["world_run"] is None
    assert r["error"].startswith(error), r["error"]


def test_domains_outside_the_subset_are_refused_by_name():
    base = "(define (domain d) {} (:predicates (p)) (:action a :parameters () :precondition (p) :effect (not (p))))"
    assert pddl.parse_domain(base.format("(:requirements :strips)")).name == "d"
    with pytest.raises(
        pddl.PddlError, match="requirement :conditional-effects is not supported"
    ):
        pddl.parse_domain(base.format("(:requirements :strips :conditional-effects)"))
    with pytest.raises(pddl.PddlError, match=r"\(when ...\) is not supported"):
        pddl.parse_domain(
            "(define (domain d) (:predicates (p) (q)) (:action a :parameters () :precondition (p) :effect (when (p) (q))))"
        )
    with pytest.raises(pddl.PddlError, match="section :functions is not supported"):
        pddl.parse_domain(
            "(define (domain d) (:functions (f)) (:action a :parameters () :effect (and)))"
        )
    with pytest.raises(pddl.PddlError, match="longer than"):
        pddl.parse_domain("(define (domain d) " + "(:predicates (p))" * 5000 + ")")


def test_equality_and_negative_preconditions_are_honoured():
    d = pddl.parse_domain("""(define (domain swap) (:requirements :strips :typing :negative-preconditions :equality)
      (:types spot) (:predicates (here ?s - spot) (locked ?s - spot))
      (:action go :parameters (?a - spot ?b - spot)
        :precondition (and (here ?a) (not (= ?a ?b)) (not (locked ?b))) :effect (and (not (here ?a)) (here ?b))))""")
    p = pddl.parse_problem(
        """(define (problem p) (:domain swap) (:objects s1 s2 s3 - spot)
      (:init (here s1) (locked s2)) (:goal (here s2)))""",
        d,
    )
    acts = pddl.ground(d, p)
    # locked is static: no action into s2 survives grounding, and no action goes nowhere
    assert sorted(g.show() for g in acts) == [
        "(go s1 s3)",
        "(go s2 s1)",
        "(go s2 s3)",
        "(go s3 s1)",
    ]
    assert pddl.search(p, acts).status == "unsolvable"


def test_the_world_checks_static_preconditions_too():
    d = pddl.parse_domain((WORLDS / "kitchen" / "domain.pddl").read_text())
    w = pddl.parse_problem((WORLDS / "kitchen" / "world.pddl").read_text(), d)
    steps = [
        pddl.parse_step(s)
        for s in ["(open-drawer drawer)", "(pick cup counter)", "(put-in cup drawer)"]
    ]
    ran = pddl.execute(d, w.objects, w.init, steps)
    assert (
        ran["failed_at"] == 2
        and ran["reason"] == "these preconditions did not hold: (not (fragile cup))"
    )


def test_a_taken_out_dir_and_a_missing_world_are_refused(tmp_path, capsys):
    g = tmp_path / "g.pddl"
    g.write_text(world_goal("blocks"))
    assert (
        plan.main(["--world", "blocks", "--goal", str(g), "--out", str(tmp_path / "o")])
        == 0
    )
    assert (
        plan.main(["--world", "blocks", "--goal", str(g), "--out", str(tmp_path / "o")])
        == 1
    )
    assert "already exists" in capsys.readouterr().err
    assert plan.main(["--world", "nowhere", "--describe"]) == 1
    assert re.search(
        r"nowhere is not a world: .*\(shipped: blocks, kitchen, obstruction\)",
        capsys.readouterr().err,
    )


# ---- an outside planner: Fast Downward's command line, played by fake_fast_downward.py ------------


@pytest.fixture
def downward(tmp_path, monkeypatch):
    """The stand-in in a folder of its own; ``downward(mode)`` says how it behaves and gives its path."""
    home = tmp_path / "home"
    home.mkdir()
    (home / "services").symlink_to(Path(plan.__file__).parents[2])
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not for it")
    here = tmp_path / "fd"
    here.mkdir()
    program = here / "fast-downward.py"
    program.write_text((Path(__file__).parent / "fake_fast_downward.py").read_text())

    def named(mode: str = "") -> str:
        (here / "mode").write_text(mode)
        return str(program)

    return named


def test_an_outside_planner_plans_and_the_world_judges(tmp_path, downward):
    program = downward()
    out = run(
        tmp_path / "a",
        "blocks",
        goal=world_goal("blocks"),
        extra=["--fast-downward", program, "--timeout", "7"],
    )
    assert out["status"] == "solved" and out["world_run"]["goal_met"]
    assert out["planner"] == {"name": "fast-downward", "version": "24.06.1"}
    assert out["search"] == "lama-first" and out["expanded"] == 5
    built_in = run(
        tmp_path / "b", "blocks", goal=world_goal("blocks"), extra=["--search", "bfs"]
    )
    assert out["plan"] == built_in["plan"]
    assert built_in["planner"] == {"name": "built-in"}
    here = Path(program).parent
    asked = (here / "argv").read_text().splitlines()
    assert asked == [
        "--version",
        "--overall-time-limit 7s --plan-file plan --sas-file output.sas --alias lama-first domain.pddl problem.pddl",
    ]
    assert "ANTHROPIC_API_KEY" not in (here / "env").read_text().split()
    assert sorted(p.name for p in (tmp_path / "a" / "out").iterdir()) == ["plan.json", "plan.txt", "problem.pddl"]  # fmt: skip


@pytest.mark.parametrize(
    "search, asked",
    [
        ("lama", "--alias seq-sat-lama-2011 domain.pddl problem.pddl"),
        ("seq-opt-lmcut", "--alias seq-opt-lmcut domain.pddl problem.pddl"),
        ("astar-lmcut", "output.sas domain.pddl problem.pddl --search astar(lmcut())"),
        ("astar-blind", "output.sas domain.pddl problem.pddl --search astar(blind())"),
    ],
)
def test_the_searches_an_outside_planner_is_asked_for(
    tmp_path, downward, search, asked
):
    program = downward()
    extra = ["--fast-downward", program, "--search", search]
    out = run(tmp_path / "a", "kitchen", goal=world_goal("kitchen"), extra=extra)
    assert out["status"] == "solved" and out["search"] == search
    assert (Path(program).parent / "argv").read_text().strip().endswith(asked)


@pytest.mark.parametrize("mode", ["numbered", "late"])
def test_the_last_of_numbered_plans_is_taken_even_when_the_time_ran_out(
    tmp_path, downward, mode
):
    extra = ["--fast-downward", downward(mode), "--search", "lama"]
    out = run(tmp_path / "a", "kitchen", goal=world_goal("kitchen"), extra=extra)
    assert out["status"] == "solved" and out["world_run"]["goal_met"]


@pytest.mark.parametrize(
    "mode, status, error",
    [
        ("exit 10", "unsolvable", "no plan reaches this goal"),
        ("exit 11", "unsolvable", "no plan reaches this goal"),
        ("exit 12", "limit", "without proving anything"),
        ("exit 22", "limit", "(out of memory)"),
        (
            "exit 23",
            "limit",
            "no plan found within 60.0 s (out of time)",
        ),
        ("exit 31", "invalid", "Fast Downward failed (exit 31): Traceback: boom"),
    ],
)
def test_an_outside_planner_without_a_plan(tmp_path, downward, mode, status, error):
    extra = ["--fast-downward", downward(mode)]
    out = run(tmp_path / "a", "blocks", goal=world_goal("blocks"), extra=extra)
    assert out["status"] == status and error in out["error"]
    assert out["plan"] == [] and out["world_run"] is None


@pytest.mark.parametrize(
    "mode, error",
    [
        ("exit 32", "Fast Downward failed (exit 32): Traceback: boom"),
        ("exit 0", "Fast Downward failed (exit 0)"),
        ("short", "does not reach the problem's goal"),
        ("wrong", "does not hold on the problem: step 1, "),
    ],
)
def test_an_outside_planner_that_breaks_down_ends_the_job(
    tmp_path, downward, capsys, mode, error
):
    goal = tmp_path / "goal.pddl"
    goal.write_text(world_goal("blocks"))
    out = tmp_path / "out"
    args = ["--world", "blocks", "--goal", str(goal), "--out", str(out)]
    assert plan.main([*args, "--fast-downward", downward(mode)]) == 1
    assert error in capsys.readouterr().err
    assert not (out / "plan.json").exists()


def test_an_outside_planner_over_its_time_is_stopped_with_what_it_started(
    tmp_path, downward, monkeypatch
):
    monkeypatch.setattr(fast_downward, "GRACE_S", 0.2)
    program = downward("sleep")
    extra = ["--fast-downward", program, "--timeout", "1"]
    out = run(tmp_path / "a", "blocks", goal=world_goal("blocks"), extra=extra)
    assert out["status"] == "limit" and "(out of time)" in out["error"]
    assert out["seconds"] < 3
    time.sleep(2.5)
    assert not (Path(program).parent / "outlived").exists()


def test_a_program_that_is_not_there_and_searches_of_the_other_planner(
    tmp_path, downward, capsys
):
    goal = tmp_path / "goal.pddl"
    goal.write_text(world_goal("blocks"))
    args = ["--world", "blocks", "--goal", str(goal), "--out", str(tmp_path / "out")]
    assert plan.main([*args, "--fast-downward", str(tmp_path / "none.py")]) == 1
    assert "name its fast-downward.py" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
    for extra, error in (
        (["--search", "lama"], "is Fast Downward's: it needs --fast-downward"),
        (
            ["--search", "bfs", "--fast-downward", downward()],
            "is the built-in planner's",
        ),
        (["--timeout", "inf"], "--timeout > 0"),
    ):
        with pytest.raises(SystemExit):
            plan.main([*args, *extra])
        assert error in capsys.readouterr().err


def test_a_program_that_does_not_say_its_version(downward):
    assert fast_downward.version(downward("mute")) is None
