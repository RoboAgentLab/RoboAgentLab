"""The PDDL planner and symbolic worlds (``pi_embodied_services.symbolic``)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from pi_embodied_services.symbolic import pddl, plan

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
