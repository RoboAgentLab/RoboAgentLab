"""Bilevel task and motion planning on the obstruction world (``pi_embodied_services.symbolic.tamp``)."""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import pytest

from pi_embodied_services.symbolic import pddl, plan, tamp

SHIPPED = Path(plan.__file__).parent / "worlds" / "obstruction"


def make_world(tmp_path: Path, *, state=None, pddl_text=None, name="mine") -> Path:
    """A copy of the shipped world in a folder of the test's own, with another state or problem."""
    d = tmp_path / name
    shutil.copytree(SHIPPED, d)
    if state is not None:
        s = json.loads((d / "state.json").read_text())
        state(s)
        (d / "state.json").write_text(json.dumps(s))
    if pddl_text is not None:
        (d / "world.pddl").write_text(pddl_text)
    return d


def run(tmp_path: Path, world, *extra, code=0, trust=True) -> dict:
    out = tmp_path / "out"
    argv = ["--world", str(world), "--out", str(out), *extra]
    if trust and world != "obstruction":
        argv += ["--trust-refiners", str(world)]
    assert tamp.main(argv) == code
    return json.loads((out / "refined.json").read_text()) if code == 0 else {}


def rect(b):
    return (b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"])


def overlap(p, q):
    return p[0] < q[2] and q[0] < p[2] and p[1] < q[3] and q[1] < p[3]


def replay(world: Path, steps: list[dict]) -> dict:
    """The plan carried out by this test's own geometry: every pick and place checked, the end state returned."""
    s = json.loads((world / "state.json").read_text())
    held = None
    for st in steps:
        name, b, region = pddl.parse_step(st["step"])
        if name == "pick":
            assert held is None and "x" in s["blocks"][b]
            where = "target" if overlap(rect(s["blocks"][b]), s["target"]) else "side"
            assert where == region
            held = b
            del s["blocks"][b]["x"], s["blocks"][b]["y"]
        else:
            assert held == b and set(st["params"]) == {"x", "y"}
            s["blocks"][b].update(st["params"])
            r = rect(s["blocks"][b])
            t = s["table"]
            assert t[0] <= r[0] and t[1] <= r[1] and r[2] <= t[2] and r[3] <= t[3]
            for o, ob in s["blocks"].items():
                assert o == b or not overlap(r, rect(ob)), (st, o)
            if region == "target":
                g = s["target"]
                assert g[0] <= r[0] and g[1] <= r[1] and r[2] <= g[2] and r[3] <= g[3]
            else:
                assert not overlap(r, s["target"])
            held = None
    assert held is None
    return s


def test_the_obstruction_world_is_solved_by_moving_both_obstacles_away_first(tmp_path):
    r = run(tmp_path, "obstruction")
    assert r["status"] == "solved" and r["error"] is None, r
    steps = [s["step"] for s in r["plan"]]
    last = steps.index("(place a target)")
    assert last == len(steps) - 1
    for o in ("o1", "o2"):
        assert steps.index(f"(place {o} side)") < steps.index("(pick a side)")
    end = replay(SHIPPED, r["plan"])
    assert end["blocks"] == r["final_state"]["blocks"]
    a, t = rect(end["blocks"]["a"]), end["target"]
    assert t[0] <= a[0] and t[1] <= a[1] and a[2] <= t[2] and a[3] <= t[3]
    assert r["goal_met"] is True and r["violations"] == []
    assert r["final_facts"] == [
        "(handempty)",
        "(on a target)",
        "(on o1 side)",
        "(on o2 side)",
    ]
    assert set(r["sha256"]) == {
        "domain.pddl",
        "world.pddl",
        "state.json",
        "refiners.py",
        "given",
        "problem",
    }
    assert r["budgets"] == {
        "samples": 16,
        "max_samples": 2000,
        "skeletons": 16,
        "timeout": 60.0,
        "search": "bfs",
        "max_nodes": 200000,
    }


def test_a_step_that_cannot_be_refined_is_forbidden_and_the_planner_gives_another_skeleton(
    tmp_path,
):
    r = run(tmp_path, "obstruction")
    first = r["skeletons"][0]
    assert first["plan"] == ["(pick a side)", "(place a target)"]
    assert first["status"] == "failed" and first["stuck_at"] == 1
    assert first["steps"][1]["failures"] == {"a would overlap o1": 16}
    assert first["reason"] == "none of 16 samples worked (a would overlap o1: 16)"
    assert first["forbidden"] == {
        "step": "(place a target)",
        "facts": ["(holding a)", "(on o1 target)", "(on o2 target)"],
    }
    assert [s["status"] for s in r["skeletons"]] == ["failed"] * 3 + ["refined"]
    # The forbidden step comes back, from a state with other facts.
    assert all(s["plan"][-1] == "(place a target)" for s in r["skeletons"])
    assert len({tuple(s["plan"]) for s in r["skeletons"]}) == 4
    assert r["samples"] == sum(s["samples"] for s in r["skeletons"])
    assert all(
        s["samples"] == sum(st["samples"] for st in s["steps"]) for s in r["skeletons"]
    )


TWO = """(define (problem two) (:domain obstruction)
  (:objects a b - block target side - region)
  (:init (on a side) (on b side) (handempty))
  (:goal (and (on a target) (on b target) (handempty))))"""


def two_blocks(s):
    # The target is 2.2 wide and each block 1: the second fits only when the first went to an end.
    s["target"] = [4.0, 2.0, 6.2, 3.0]
    s["blocks"] = {
        "a": {"x": 1.0, "y": 1.0, "w": 1.0, "h": 1.0},
        "b": {"x": 8.0, "y": 1.0, "w": 1.0, "h": 1.0},
    }


def test_a_sample_that_leaves_no_room_for_a_later_step_is_drawn_again(tmp_path):
    w = make_world(tmp_path, state=two_blocks, pddl_text=TWO)
    r = run(tmp_path, w, "--seed", "1")
    assert r["status"] == "solved" and len(r["skeletons"]) == 1, r
    s = r["skeletons"][0]
    assert s["backtracks"] >= 2 and s["steps"][1]["samples"] >= 2
    # The last step stuck first: every one of its 16 draws overlapped the block put down before it.
    assert sum(s["steps"][3]["failures"].values()) >= 16
    assert set(s["steps"][3]["failures"]) == {
        f"{s['plan'][3].split()[1]} would overlap {s['plan'][1].split()[1]}"
    }
    # A pick has nothing to draw: it is taken once per visit, never 16 times.
    assert s["steps"][2]["samples"] == s["steps"][1]["samples"] - sum(
        s["steps"][1]["failures"].values()
    )
    end = replay(w, r["plan"])
    assert sorted(round(end["blocks"][n]["x"] - 4.0, 4) < 0.21 for n in ("a", "b")) == [
        False,
        True,
    ]
    assert r["goal_met"] is True and r["violations"] == []


def test_a_world_no_skeleton_can_be_refined_in_ends_infeasible_with_the_reasons(
    tmp_path,
):
    def big(s):
        s["blocks"]["a"].update(w=2.5, h=1.0)

    w = make_world(tmp_path, state=big)
    r = run(tmp_path, w)
    assert r["status"] == "infeasible" and r["plan"] == [] and r["goal_met"] is None
    assert len(r["skeletons"]) == 4 and r["samples"] < 4 * r["budgets"]["max_samples"]
    for s in r["skeletons"]:
        assert s["status"] == "failed" and s["step"] == "(place a target)"
        # No draw can make the block smaller: the step is tried once per visit, not 16 times.
        n = s["steps"][s["stuck_at"]]["samples"]
        assert s["reason"] == (
            f"none of {n} samples worked (a (2.5 by 1.0) is larger than the target: {n})"
        )
    assert r["skeletons"][0]["samples"] == 2
    assert r["error"].startswith(
        "none of the 4 skeletons the planner has could be refined; the last, (pick o1 target)"
    )
    assert "stuck at step 6, (place a target): none of" in r["error"]


def test_the_budgets_end_a_run_and_are_recorded(tmp_path):
    r = run(tmp_path / "s", "obstruction", "--skeletons", "2")
    assert r["status"] == "limit" and len(r["skeletons"]) == 2
    assert r["error"].startswith(
        "none of the first 2 skeletons could be refined; the last, "
    )
    assert r["budgets"]["skeletons"] == 2
    # Going back over one obstacle's placement takes some 20 draws at 4 a step: the cap of 10 ends it first.
    r = run(tmp_path / "m", "obstruction", "--max-samples", "10", "--samples", "4")
    assert [s["samples"] for s in r["skeletons"][:2]] == [5, 10]
    assert r["budgets"]["max_samples"] == 10 and r["budgets"]["samples"] == 4
    assert max(st["samples"] for st in r["skeletons"][0]["steps"]) == 4
    free = run(tmp_path / "f", "obstruction", "--samples", "4")
    assert free["skeletons"][1]["samples"] > 10


class Fixed:
    """A generator that always draws the same number."""

    def __init__(self, x):
        self.x = x

    def random(self):
        return self.x


def test_the_obstruction_refiners_say_why_a_placement_does_not_work():
    _, _, _, mod, state = tamp.load_world("obstruction", None)
    held = mod.pick(state, ("o1", "target"), None)["state"]
    place = lambda x: mod.place(json.loads(json.dumps(held)), ("o1", "side"), Fixed(x))  # noqa: E731
    # Half way along the table and half way up it is on the target.
    assert place(0.5) == {"ok": False, "reason": "o1 would cover part of the target"}
    assert place(0.2) == {"ok": False, "reason": "o1 would overlap a"}
    ok = place(0.0)
    assert ok["ok"] and ok["params"] == {"x": 0.0, "y": 0.0}
    assert ok["state"]["holding"] is None and "(on o1 side)" in mod.facts(ok["state"])
    held["reach"]["radius"] = 1.0
    assert place(0.0)["reason"] == "o1 would be out of reach"


def test_a_run_out_of_time_ends_with_limit_and_forbids_nothing_more(tmp_path):
    r = run(tmp_path, "obstruction", "--timeout", "0.0000001")
    assert r["status"] == "limit" and r["plan"] == []
    assert r["error"].startswith("no refined plan within 1e-07 s")
    assert r["skeletons"] == []
    # Inside a refinement the clock stops the draws, and says so: the caller forbids nothing on it.
    d, domain, world, mod, state0 = tamp.load_world("obstruction", None)
    skeleton = pddl.search(world, pddl.ground(domain, world), "bfs").plan
    states = [world.init, pddl.apply(world.init, skeleton[0])]
    states.append(pddl.apply(states[1], skeleton[1]))
    out = tamp.refine(mod, skeleton, states, state0, random.Random(0), 16, 2000, 0.0)
    assert (out["refined"], out["stopped"], out["samples"]) == (False, "time", 0)
    assert (out["stuck_at"], out["step"], out["reason"]) == (None, None, None)


CAP = "the skeleton's {} samples (--max-samples) were used up"


@pytest.mark.parametrize(
    "cap,extra", [(6, ()), (5, ()), (3, ("--skeletons", "40")), (1, ())]
)
def test_a_skeleton_the_sample_cap_ended_names_no_step_forbids_nothing_and_is_a_limit(
    tmp_path, cap, extra
):
    # The world is solvable (the first test solves it): the cap ends the first skeleton in the middle
    # of the placement's 16 draws, or, at 1, right after the pick worked.
    r = run(tmp_path, "obstruction", "--max-samples", str(cap), *extra)
    assert r["status"] == "limit" and r["plan"] == [] and r["samples"] == cap
    (s,) = r["skeletons"]
    assert s["plan"] == ["(pick a side)", "(place a target)"] and s["samples"] == cap
    assert s["status"] == "failed" and s["stopped"] == CAP.format(cap)
    assert (s["stuck_at"], s["step"], s["reason"], s["forbidden"]) == (None,) * 4
    assert r["error"] == (
        CAP.format(cap)
        + " before (pick a side) (place a target) was refined or given up"
    )


def test_a_step_that_ran_out_of_draws_before_the_cap_is_named_but_not_forbidden(
    tmp_path,
):
    r = run(tmp_path, "obstruction", "--max-samples", "10", "--samples", "4")
    assert r["status"] == "limit"
    first, second = r["skeletons"]
    # The first skeleton gave up by itself: its step is forbidden, and nothing stopped it.
    assert first["stopped"] is None and first["stuck_at"] == 1
    assert first["forbidden"]["step"] == "(place a target)"
    assert second["plan"][-1] == "(place a target)" and second["stopped"] == CAP.format(
        10
    )
    assert (second["stuck_at"], second["step"]) == (3, "(place a target)")
    assert second["reason"].startswith("none of 4 samples worked (a would overlap o")
    assert second["forbidden"] is None
    assert r["error"] == (
        f"{CAP.format(10)} before {' '.join(second['plan'])} was refined or given up"
        f"; at step 4, (place a target), {second['reason']}"
    )


class Scripted:
    """A world of three steps whose middle step answers from a script, one entry a draw."""

    PREDICATES = ()

    def __init__(self, script):
        self.script = list(script)
        self.REFINERS = {"a": self.ok, "b": self.b, "c": self.ok}

    def facts(self, state):
        return []

    def ok(self, state, args, rng):
        return {"ok": True, "params": {}, "state": state}

    def b(self, state, args, rng):
        if self.script.pop(0):
            return self.ok(state, args, rng)
        return {"ok": False, "reason": "no"}


def test_a_stopped_refinement_names_a_step_only_when_no_sample_of_it_ever_worked():
    none = frozenset()
    skeleton = [pddl.Ground(n, (), none, none, none, none) for n in "abc"]
    states = [frozenset()] * 4

    def refine(script, cap):
        mod = Scripted(script)
        return tamp.refine(mod, skeleton, states, {}, None, 2, cap, float("inf"))

    # a, b, b (out of draws), a, then the cap before b is drawn again: b never worked.
    out = refine([False, False], 4)
    assert (out["stuck_at"], out["step"], out["samples"]) == (1, "(b)", 4)
    assert out["reason"] == "none of 2 samples worked (no: 2)"
    assert out["stopped"] == CAP.format(4)
    # One draw more and b works, then the cap before c: b ran out of draws once, but is not stuck.
    out = refine([False, False, True], 5)
    assert (out["refined"], out["samples"], out["stopped"]) == (False, 5, CAP.format(5))
    assert (out["stuck_at"], out["step"], out["reason"]) == (None, None, None)
    assert out["steps"][1] == {
        "index": 1,
        "step": "(b)",
        "samples": 3,
        "failures": {"no": 2},
    }
    # Without the cap the same draws refine the skeleton, and nothing stopped it.
    out = refine([False, False, True], 2000)
    assert (out["refined"], out["stopped"], out["stuck_at"]) == (True, None, None)
    # And a search that gave up by itself names its step with nothing having stopped it.
    out = refine([False] * 4, 2000)
    assert (out["stuck_at"], out["stopped"]) == (1, None)
    assert out["reason"] == "none of 4 samples worked (no: 4)"


def test_a_refiners_file_too_long_to_be_one_is_refused(tmp_path, capsys):
    w = make_world(tmp_path)
    with (w / "refiners.py").open("a") as f:
        f.write("#" * tamp.MAX_REFINERS)
    run(tmp_path, w, code=1)
    assert "is longer than 262144 bytes" in capsys.readouterr().err


def test_a_goal_file_is_planned_from_the_worlds_state_and_an_unreadable_one_is_invalid(
    tmp_path,
):
    g = tmp_path / "goal.pddl"
    g.write_text("(:goal (and (on o1 side) (handempty)))")
    r = run(tmp_path / "g", "obstruction", "--goal", str(g))
    assert r["status"] == "solved" and r["goal"] == "given"
    assert [s["step"] for s in r["plan"]] == ["(pick o1 target)", "(place o1 side)"]
    # The world's own goal still judges the state the plan left.
    assert r["goal_met"] is False and r["sha256"]["given"]
    g.write_text("(:goal (on a nowhere))")
    r = run(tmp_path / "i", "obstruction", "--goal", str(g))
    assert r["status"] == "invalid" and "nowhere" in r["error"] and not r["skeletons"]
    g.write_text("(:goal (and (on a target) (on a side)))")
    r = run(tmp_path / "u", "obstruction", "--goal", str(g))
    assert r["status"] == "unsolvable" and not r["skeletons"]


def test_a_run_is_the_same_under_a_seed_and_differs_under_another(tmp_path):
    def strip(r):
        return {k: v for k, v in r.items() if k != "seconds"}

    a = strip(run(tmp_path / "a", "obstruction", "--seed", "7"))
    b = strip(run(tmp_path / "b", "obstruction", "--seed", "7"))
    c = strip(run(tmp_path / "c", "obstruction", "--seed", "8"))
    assert a == b and a["seed"] == 7
    assert a["plan"] != c["plan"] and c["status"] == "solved"


def test_refiners_are_loaded_only_from_a_shipped_world_or_a_folder_the_operator_names(
    tmp_path, capsys
):
    w = make_world(tmp_path)

    def refused(world, *extra, trust=False):
        run(tmp_path, world, *extra, code=1, trust=trust)
        assert not (tmp_path / "out").exists()
        return capsys.readouterr().err

    assert "name the folder again with --trust-refiners" in refused(w)
    assert "but the world is" in refused(w, "--trust-refiners", str(tmp_path))
    # A world inside a run's folder, or beside a model's reply, is not the operator's.
    for mark in ("symbolic.json", "reply.md", "refined.json", "given.pddl"):
        (tmp_path / mark).write_text("")
        assert f"holds {mark}" in refused(w, trust=True)
        (tmp_path / mark).unlink()
    real = tmp_path / "elsewhere.py"
    (w / "refiners.py").rename(real)
    (w / "refiners.py").symlink_to(real)
    assert "is a link" in refused(w, trust=True)
    (w / "refiners.py").unlink()
    assert "has no refiners.py" in refused(w, trust=True)
    assert "has no state.json" in refused("blocks")
    real.rename(w / "refiners.py")
    assert run(tmp_path, w)["status"] == "solved"
    run(tmp_path, w, code=1)
    assert "already exists" in capsys.readouterr().err


@pytest.mark.parametrize(
    "edit,message",
    [
        ("REFINERS = {'pick': pick}", "has no refiner for place"),
        ("PREDICATES = ('on', 'above')", "names predicates the domain lacks: above"),
        ("raise RuntimeError('boom')", "cannot be loaded: RuntimeError: boom"),
        (
            "REFINERS = {'pick': pick, 'place': lambda s, a, r: 1}",
            "must answer a dict with ok",
        ),
        (
            "REFINERS = {'pick': pick, 'place': lambda s, a, r: {'ok': False}}",
            "gave no reason with ok: False",
        ),
        (
            "REFINERS = {'pick': pick, 'place': lambda s, a, r: {'ok': True}}",
            "must answer params and state with ok: True",
        ),
        (
            "REFINERS = {'pick': pick, 'place': lambda s, a, r: 1 / 0}",
            "the refiner of place failed on (place a target): ZeroDivisionError",
        ),
    ],
)
def test_refiners_that_break_the_contract_end_the_job_with_what_to_change(
    tmp_path, capsys, edit, message
):
    w = make_world(tmp_path)
    with (w / "refiners.py").open("a") as f:
        f.write(f"\n{edit}\n")
    run(tmp_path, w, code=1)
    assert message in capsys.readouterr().err
    # Only a refiner that fails in the search does so after the job's folder exists.
    assert (tmp_path / "out").exists() == ("lambda" in edit)


def test_describe_checks_the_world_as_a_run_does_and_prints_what_a_writer_is_shown(
    tmp_path, capsys
):
    assert tamp.main(["--world", "obstruction", "--describe"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["world"] == "obstruction" and "(on o1 target)" in d["facts"]
    assert "goal" not in d and d["task"] == "Put block a on the target."
    w = make_world(tmp_path)
    assert tamp.main(["--world", str(w), "--describe"]) == 1
    assert "--trust-refiners" in capsys.readouterr().err
    assert tamp.main(["--world", "kitchen", "--describe"]) == 1
    assert "kitchen has no state.json" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        tamp.main(
            ["--world", "obstruction", "--describe", "--out", str(tmp_path / "o")]
        )
    with pytest.raises(SystemExit):
        tamp.main(["--world", "obstruction"])
    with pytest.raises(SystemExit):
        tamp.main(
            ["--world", "obstruction", "--out", str(tmp_path / "o"), "--samples", "0"]
        )
    assert not (tmp_path / "o").exists()


def test_a_state_that_is_not_the_worlds_facts_or_not_a_state_is_refused(
    tmp_path, capsys
):
    def moved(s):
        s["blocks"]["o1"]["x"] = 0.5

    run(tmp_path / "a", make_world(tmp_path / "a", state=moved), code=1)
    assert (
        "state.json and world.pddl disagree: the state has (on o1 side) and lacks (on o1 target)"
        in capsys.readouterr().err
    )

    def stacked(s):
        s["blocks"]["o2"]["x"] = 3.6

    run(tmp_path / "b", make_world(tmp_path / "b", state=stacked), code=1)
    assert "is not a state of the world: o1 and o2 overlap" in capsys.readouterr().err


def test_a_sample_whose_state_does_not_have_the_actions_effects_is_refused(tmp_path):
    w = make_world(tmp_path)
    with (w / "refiners.py").open("a") as f:
        # A place that leaves the block in the hand.
        f.write(
            "\ndef lazy(state, args, rng):\n    return {'ok': True, 'params': {}, 'state': state}\n"
            "REFINERS = {'pick': pick, 'place': lazy}\n"
        )
    r = run(tmp_path, w, "--skeletons", "1")
    assert r["status"] == "limit"
    (why,) = r["skeletons"][0]["steps"][1]["failures"]
    assert why == (
        "the state after it has (holding a) and lacks (handempty) (on a target), unlike the action's effects"
    )


def test_a_pick_out_of_reach_fails_once_and_the_reason_names_it(tmp_path):
    def far(s):
        s["reach"]["radius"] = 3.0

    r = run(tmp_path, make_world(tmp_path, state=far))
    assert r["status"] == "infeasible"
    first = r["skeletons"][0]
    assert first["stuck_at"] == 0 and first["steps"][0] == {
        "index": 0,
        "step": "(pick a side)",
        "samples": 1,
        "failures": {"a is out of reach": 1},
    }


def test_the_planner_leaves_a_forbidden_step_out_of_its_state_graph():
    d, _, domain, world, _ = plan.load("obstruction")
    actions = pddl.ground(domain, world)
    free = pddl.search(world, actions, "bfs")
    assert [g.show() for g in free.plan] == ["(pick a side)", "(place a target)"]
    s1 = pddl.apply(world.init, free.plan[0])
    for how in ("bfs", "gbfs"):
        res = pddl.search(
            world, actions, how, forbidden=frozenset({(s1, free.plan[1])})
        )
        assert res.status == "solved" and len(res.plan) == 4
        # Forbidden from that state only: the same step ends the plan from another.
        assert res.plan[-1] == free.plan[1]
    first = frozenset({(world.init, g) for g in actions})
    assert pddl.search(world, actions, "bfs", forbidden=first).status == "unsolvable"
