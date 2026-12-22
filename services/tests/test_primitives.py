# Copyright 2026 The pi-embodied Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""utils/primitives.py: the scripted push and pull (exec/primitive) as legs, and the runner
they share with the planned grasp chain, on a fake robot."""

from __future__ import annotations

import math
import textwrap

import numpy as np
import pytest

from pi_embodied_services.components.manifest import load_manifest
from pi_embodied_services.utils import primitives as P


def names(legs):
    return [leg.name for leg in legs]


def at(legs, name):
    return np.asarray(next(leg.to for leg in legs if leg.name == name))


def test_a_push_closes_rises_crosses_comes_down_behind_the_contact_pushes_through_and_lifts():
    legs = P.push_legs(
        [0, 0, 0.05], [0.3, 0, 0.02], [2, 0], 0.1, standoff=0.05, hover=0.1
    )
    assert names(legs) == ["close", "rise", "above", "pre", "end", "lift"]
    assert legs[0].to is None and legs[0].gripper == "close"
    assert all(leg.gripper == "close" for leg in legs)
    assert at(legs, "rise") == pytest.approx([0, 0, 0.12])
    assert at(legs, "above") == pytest.approx([0.25, 0, 0.12])
    assert at(legs, "pre") == pytest.approx([0.25, 0, 0.02])
    assert at(legs, "end") == pytest.approx([0.4, 0, 0.02])
    assert at(legs, "lift") == pytest.approx([0.4, 0, 0.12])
    # From above the travel height there is no rise; a 3-vector direction is unit-scaled.
    legs = P.push_legs([0, 0, 0.3], [0.3, 0, 0.02], [0, 3, 4], 0.1)
    assert names(legs) == ["close", "above", "pre", "end", "lift"]
    assert at(legs, "end") == pytest.approx([0.3, 0.06, 0.1])
    assert at(legs, "pre") == pytest.approx([0.3, -0.03, -0.02])


def test_a_robot_without_a_gripper_pushes_as_it_is():
    legs = P.push_legs([0, 0, 0.3], [0.3, 0, 0.02], [1, 0], 0.1, gripper=None)
    assert names(legs) == ["above", "pre", "end", "lift"]
    assert {leg.gripper for leg in legs} == {None}


def test_a_drawer_pull_opens_comes_down_onto_the_handle_closes_pulls_releases_and_lifts():
    legs = P.pull_legs(
        [0, 0, 0.3], [0.5, 0.2, 0.1], [-1, 0], 0.15, standoff=0.06, hover=0.1
    )
    assert names(legs) == [
        "open",
        "above",
        "pre",
        "handle",
        "close",
        "end",
        "release",
        "lift",
    ]
    grips = {leg.name: leg.gripper for leg in legs}
    assert grips == {
        "open": "open",
        "above": "open",
        "pre": "open",
        "handle": "open",
        "close": "close",
        "end": "close",
        "release": "open",
        "lift": "open",
    }
    assert at(legs, "pre") == pytest.approx([0.5, 0.2, 0.16])
    assert at(legs, "above") == pytest.approx([0.5, 0.2, 0.26])
    assert at(legs, "end") == pytest.approx([0.35, 0.2, 0.1])
    assert at(legs, "lift") == pytest.approx([0.35, 0.2, 0.2])


def test_from_the_front_the_hand_comes_along_the_pull_and_backs_off_along_it_then_up():
    legs = P.pull_legs([0, 0, 0.3], [0.5, 0.2, 0.1], [-1, 0], 0.15, approach="front")
    assert names(legs)[-3:] == ["release", "back", "lift"]
    assert at(legs, "pre") == pytest.approx([0.44, 0.2, 0.1])
    assert at(legs, "back") == pytest.approx([0.29, 0.2, 0.1])
    assert at(legs, "lift") == pytest.approx([0.29, 0.2, 0.2])


def test_a_hook_pull_never_closes_and_a_robot_without_a_gripper_can_only_hook():
    legs = P.pull_legs([0, 0, 0.3], [0.5, 0.2, 0.1], [-1, 0], 0.15, grip=False)
    assert "close" not in names(legs) and "release" not in names(legs)
    assert {leg.gripper for leg in legs} == {"open"}
    legs = P.pull_legs(
        [0, 0, 0.3], [0.5, 0.2, 0.1], [-1, 0], 0.15, grip=False, gripper=False
    )
    assert names(legs) == ["above", "pre", "handle", "end", "lift"]
    assert {leg.gripper for leg in legs} == {None}
    with pytest.raises(ValueError, match="no gripper"):
        P.pull_legs([0, 0, 0.3], [0.5, 0.2, 0.1], [-1, 0], 0.15, gripper=False)


def test_a_door_swings_round_its_hinge_in_short_chords_at_the_handle_height():
    hinge = np.array([0.7, 0.2])
    legs = P.pull_legs([0, 0, 0.3], [0.5, 0.2, 0.1], [0, -1], 0.2, hinge=hinge)
    swing = [leg for leg in legs if leg.name.startswith("swing") or leg.name == "end"]
    # 0.2 m of arc at 0.2 m from the hinge: 1 rad, in six chords of under 10 degrees.
    assert [leg.name for leg in swing] == [
        "swing1",
        "swing2",
        "swing3",
        "swing4",
        "swing5",
        "end",
    ]
    angles = []
    for leg in swing:
        q = np.asarray(leg.to)
        assert q[2] == pytest.approx(0.1)
        assert np.linalg.norm(q[:2] - hinge) == pytest.approx(0.2)
        angles.append(math.atan2(q[1] - hinge[1], q[0] - hinge[0]))
    start = math.atan2(0.0, -0.2)
    turned = [((a - start + math.pi) % (2 * math.pi)) - math.pi for a in angles]
    assert turned == pytest.approx([k / 6 for k in range(1, 7)])
    assert all(leg.gripper == "close" for leg in swing)
    # The handle starts along `direction` (-y here): the first chord goes that way.
    assert np.asarray(swing[0].to)[1] < 0.2
    # The other way round with the opposite direction.
    other = P.pull_legs([0, 0, 0.3], [0.5, 0.2, 0.1], [0, 1], 0.2, hinge=hinge)
    assert at(other, "end")[1] > 0.2
    # From the front the hand backs off along the handle's last direction of travel.
    front = P.pull_legs(
        [0, 0, 0.3], [0.5, 0.2, 0.1], [0, -1], 0.2, hinge=hinge, approach="front"
    )
    end, back = at(front, "end"), at(front, "back")
    radial = end[:2] - hinge
    assert abs(float(np.dot(back[:2] - end[:2], radial))) < 1e-9
    assert np.linalg.norm(back - end) == pytest.approx(P.PULL_STANDOFF_M)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"direction": [0, 0]}, "not be zero"),
        ({"direction": [1, 0, 0, 0]}, "direction must be"),
        ({"direction": "left"}, "direction must be"),
        ({"point": [0.1, float("nan"), 0.0]}, "point must be"),
        ({"point": [0.1, 0.0]}, "point must be"),
        ({"distance": 0}, "distance must be more than 0"),
        ({"distance": 0.31}, "at most 0.3"),
        ({"distance": "far"}, "distance must be a number"),
        ({"standoff": -0.01}, "standoff must be at least 0"),
        ({"standoff": 0.2}, "at most 0.15"),
        ({"hover": 0.25}, "at most 0.2"),
    ],
)
def test_push_and_pull_refuse_what_they_cannot_run(kwargs, message):
    args = {"point": [0.3, 0, 0.02], "direction": [1, 0], "distance": 0.1, **kwargs}
    with pytest.raises(ValueError, match=message):
        P.push_legs([0, 0, 0.3], **args)
    with pytest.raises(ValueError, match=message):
        P.pull_legs([0, 0, 0.3], **args)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"approach": "below"}, "approach must be above or front"),
        ({"hinge": [0.5, 0.21]}, "at least 0.05 m"),
        ({"hinge": [0.7]}, "hinge must be"),
        (
            {"hinge": [0.7, 0.2], "direction": [1, 0]},
            "not toward or away from the hinge",
        ),
        # 0.3 m of arc at 0.12 m from the hinge: 143 degrees.
        ({"hinge": [0.62, 0.2], "direction": [0, -1], "distance": 0.3}, "at most 120"),
    ],
)
def test_a_pull_refuses_an_approach_or_a_door_it_cannot_run(kwargs, message):
    args = {"point": [0.5, 0.2, 0.1], "direction": [-1, 0], "distance": 0.1, **kwargs}
    with pytest.raises(ValueError, match=message):
        P.pull_legs([0, 0, 0.3], **args)


class Robot:
    """A hand that moves exactly as told, unless told otherwise."""

    def __init__(self, start=(0.0, 0.0, 0.3), gripper=True):
        self.pos = np.asarray(start, dtype=np.float64)
        self.calls: list = []
        self.block_below: float | None = None
        self.fail_on: str | None = None
        self.raise_on: str | None = None
        self.cancel_at: int | None = None
        self.stop_at: int | None = None
        self.solve_at: int | None = None
        self.has_gripper = gripper
        self.reach = 1.0  # the share of each move the hand covers

    def moves(self) -> int:
        return sum(1 for c in self.calls if c[0] == "move")

    def move(self, delta, g):
        self.calls.append(("move", np.asarray(delta).copy(), g))
        if self.cancel_at is not None and self.moves() >= self.cancel_at:
            return {"cancelled": True, "control_steps": 1}
        target = self.pos + np.asarray(delta) * self.reach
        if self.block_below is not None:
            target[2] = max(target[2], self.block_below)
        self.pos = target
        return {"control_steps": 2, "frames": [len(self.calls)]}

    def gripper(self, g):
        self.calls.append(("gripper", g))
        if self.raise_on == g:
            raise ValueError("the fingers jammed")
        if self.fail_on == g:
            return {"error": "no object between the fingers"}
        return {"control_steps": 5}

    def mover(self, **kw) -> P.Mover:
        return P.Mover(
            current=lambda: self.pos.copy(),
            move=self.move,
            gripper=self.gripper if self.has_gripper else None,
            stop=lambda: self.stop_at is not None and self.moves() >= self.stop_at,
            solved=lambda: self.solve_at is not None and self.moves() >= self.solve_at,
            max_step=kw.get("max_step", 0.05),
        )


def push_path(robot):
    return P.push_legs(robot.pos, [0.3, 0, 0.02], [1, 0], 0.1)


def test_every_leg_runs_in_bounded_steps_holding_its_gripper():
    robot = Robot()
    legs = push_path(robot)
    out = P.run("push", legs, robot.mover())
    assert out["status"] == "done" and "stalled" not in out and "error" not in out
    moves = [c for c in robot.calls if c[0] == "move"]
    assert all(np.linalg.norm(d) <= 0.05 + 1e-12 for _m, d, _g in moves)
    assert {g for _m, _d, g in moves} == {"close"}
    assert robot.calls[0] == ("gripper", "close")
    assert [leg.get("to", leg["gripper"]) for leg in out["legs"]] == [
        "close",
        "above",
        "pre",
        "end",
        "lift",
    ]
    assert all(leg["final_dist_m"] == 0 for leg in out["legs"][1:])
    assert robot.pos == pytest.approx([0.4, 0, 0.12])
    assert out["control_steps"] == 2 * len(moves) + 5
    assert out["frames"] == [i for i, c in enumerate(robot.calls, 1) if c[0] == "move"]
    assert out["waypoints"]["end"] == [0.4, 0.0, 0.02]


def test_a_leg_that_ends_short_stalls_the_run_where_it_is():
    robot = Robot()
    robot.block_below = 0.08  # something under the hand
    out = P.run("push", push_path(robot), robot.mover())
    assert out["status"] == "stalled" and out["stalled"] and out["error"] == P.SHORT
    assert out["legs"][-1]["to"] == "pre"
    assert out["legs"][-1]["final_dist_m"] == pytest.approx(0.06)
    assert robot.pos[2] == pytest.approx(0.08)


def one_leg(reach):
    """A 0.12 m leg in moves of at most 0.05 m (three planned) by a hand covering ``reach`` of each."""
    robot = Robot()
    robot.reach = reach
    out = P.run_legs(
        "move", [P.Leg("to", (0.12, 0.0, 0.3), "open")], robot.mover(max_step=0.05)
    )
    return out, [d for c, d, _g in (c for c in robot.calls if c[0] == "move")]


def test_a_hand_that_moves_as_told_makes_the_planned_moves_and_no_more():
    out, deltas = one_leg(1.0)
    assert out["status"] == "done" and out["legs"][0]["final_dist_m"] == 0
    assert np.concatenate(deltas).tolist() == pytest.approx([0.04, 0, 0] * 3)


def test_each_move_aims_from_where_the_hand_is_and_a_leg_left_short_gets_corrections():
    # A real arm can cut a move short (its step budget, slow tracking near the workspace's
    # edge): the next move aims at the leg's point from where the hand is, and past the
    # planned moves up to CORRECTIONS more close the gap.
    out, deltas = one_leg(0.7)
    assert out["status"] == "done" and "stalled" not in out
    assert len(deltas) == 3 + P.CORRECTIONS == 5
    assert deltas[1].tolist() == pytest.approx([(0.12 - 0.028) / 2, 0, 0])
    assert out["legs"][0]["final_dist_m"] == pytest.approx(0.0035, abs=1e-4)
    # A hand that overshoots into the tolerance gets no correction.
    out, deltas = one_leg(1.1)
    assert out["status"] == "done" and len(deltas) == 3
    assert out["legs"][0]["final_dist_m"] == pytest.approx(0.0034, abs=1e-4)


@pytest.mark.parametrize(
    "reach, status, moves",
    # 0.12 m at 0.4 of each move: the usual five moves leave it short, a few more do not. A hand that no
    # longer gains gets the usual corrections and no more.
    [(0.4, "done", None), (0.0, "stalled", 5), (0.05, "stalled", 5)],
)
def test_a_robot_may_ask_for_more_corrections_while_each_gains(reach, status, moves):
    robot = Robot()
    robot.reach = reach
    mover = robot.mover(max_step=0.05)
    mover.corrections = 8
    out = P.run_legs("move", [P.Leg("to", (0.12, 0.0, 0.3), "open")], mover)
    assert out["status"] == status, out
    if moves is None:
        assert P.CORRECTIONS + 3 < robot.moves() < 3 + 8
        assert out["legs"][0]["final_dist_m"] <= P.TOL_M
        assert one_leg(reach)[0]["status"] == "stalled"
    else:
        assert robot.moves() == moves


def test_a_hand_that_does_not_move_stalls_after_the_planned_moves_and_the_corrections():
    out, deltas = one_leg(0.0)
    assert out["status"] == "stalled" and out["error"] == P.SHORT
    assert len(deltas) == 3 + P.CORRECTIONS
    assert out["legs"][0]["final_dist_m"] == pytest.approx(0.12)


def test_a_refused_move_a_failed_gripper_and_a_cancel_end_the_run():
    robot = Robot()
    calls = []

    def refused(delta, g):
        calls.append(delta)
        raise ValueError("unreachable")

    mover = robot.mover()
    mover.move = refused
    out = P.run("push", push_path(robot), mover)
    assert out["status"] == "stalled" and out["legs"][-1]["error"] == "unreachable"
    assert len(calls) == 1

    robot = Robot()
    robot.fail_on = "close"
    out = P.run("push", push_path(robot), robot.mover())
    assert out["status"] == "stalled" and out["legs"] == [
        {"gripper": "close", "error": "no object between the fingers"}
    ]
    assert robot.moves() == 0

    robot = Robot()
    robot.raise_on = "close"
    out = P.run("push", push_path(robot), robot.mover())
    assert out["legs"] == [{"gripper": "close", "error": "the fingers jammed"}]

    robot = Robot()
    robot.cancel_at = 3
    out = P.run("push", push_path(robot), robot.mover())
    assert out["status"] == "stopped" and out["stalled"]
    assert out["legs"][-1]["error"] == "stopped" and robot.moves() == 3


def test_a_stop_between_legs_ends_the_run_before_the_next_one():
    robot = Robot()
    robot.stop_at = 1
    out = P.run("push", push_path(robot), robot.mover())
    assert out["status"] == "stopped" and out["stalled"]
    assert out["legs"][-1] == {"gripper": "close", "error": "stopped"}


def test_the_task_s_success_ends_the_run_and_a_solved_task_runs_nothing():
    robot = Robot()
    robot.solve_at = 4
    out = P.run("push", push_path(robot), robot.mover())
    assert out["status"] == "solved" and "stalled" not in out and "error" not in out
    assert robot.moves() == 4

    robot = Robot()
    robot.solve_at = 0
    out = P.run("push", push_path(robot), robot.mover())
    assert out["status"] == "solved" and out["legs"] == [] and robot.calls == []


def test_a_gripper_command_needs_a_gripper_and_after_gripper_hears_only_what_ran():
    robot = Robot(gripper=False)
    with pytest.raises(ValueError, match="no gripper"):
        P.run_legs("pull", [P.Leg("open", None, "open")], robot.mover())
    robot = Robot()
    heard = []
    legs = P.pull_legs(robot.pos, [0.3, 0, 0.1], [-1, 0], 0.1)
    out = P.run_legs("pull", legs, robot.mover(), after_gripper=heard.append)
    assert out["status"] == "done" and heard == ["open", "close", "open"]
    robot = Robot()
    robot.fail_on = "close"
    heard = []
    P.run_legs("pull", legs, robot.mover(), after_gripper=heard.append)
    assert heard == ["open"]


def test_the_path_length_and_the_legs_a_call_runs():
    start = [0.0, 0.0, 0.05]
    legs = P.legs_for(
        "env.push",
        start,
        {"point": [0.3, 0, 0.02], "direction": [1, 0], "distance": 0.1},
    )
    assert legs == P.push_legs(start, [0.3, 0, 0.02], [1, 0], 0.1)
    # rise 0.07, across 0.25, down 0.10, push 0.15, lift 0.10
    assert P.path_length(start, legs) == pytest.approx(0.67)
    pull = P.legs_for(
        "env.pull",
        start,
        {"point": [0.3, 0, 0.1], "direction": [-1, 0], "distance": 0.1, "grip": False},
        gripper=False,
    )
    assert pull == P.pull_legs(
        start, [0.3, 0, 0.1], [-1, 0], 0.1, grip=False, gripper=False
    )
    with pytest.raises(ValueError, match="not a scripted primitive"):
        P.legs_for("env.move_delta", start, {})


def test_a_pick_opens_comes_down_closes_and_lifts_and_a_place_lets_go_where_told():
    legs = P.pick_legs([0.0, 0.0, 0.05], [0.2, 0.1, 0.03], hover=0.08)
    assert names(legs) == ["open", "rise", "above", "grasp", "close", "lift"]
    assert [leg.gripper for leg in legs] == ["open"] * 4 + ["close"] * 2
    assert at(legs, "rise") == pytest.approx((0.0, 0.0, 0.11))
    assert at(legs, "grasp") == pytest.approx((0.2, 0.1, 0.03))
    assert at(legs, "above") == pytest.approx((0.2, 0.1, 0.11))
    assert at(legs, "lift") == pytest.approx((0.2, 0.1, 0.11))
    legs = P.place_legs([0.0, 0.0, 0.3], [0.2, 0.1, 0.05])
    # The gripper stays as it is until the hand is at the point.
    assert names(legs) == ["above", "release", "open", "lift"]
    assert [leg.gripper for leg in legs] == [None, None, "open", "open"]
    assert at(legs, "release") == pytest.approx((0.2, 0.1, 0.05))
    assert at(legs, "lift") == pytest.approx((0.2, 0.1, 0.15))


@pytest.mark.parametrize("method", ["env.pick", "env.place"])
def test_a_pick_and_a_place_refuse_what_they_cannot_run(method):
    start, point = [0.0, 0.0, 0.3], [0.2, 0.1, 0.05]
    build = {"env.pick": P.pick_legs, "env.place": P.place_legs}[method]
    assert P.legs_for(method, start, {"point": point}) == build(start, point)
    assert P.legs_for(method, start, {"point": point, "hover": 0.2}) == build(
        start, point, hover=0.2
    )
    for hover in (0.0, 0.019, 0.21, float("nan"), "high"):
        with pytest.raises(ValueError, match="hover must be"):
            P.legs_for(method, start, {"point": point, "hover": hover})
    for bad in (None, [0.1, 0.2], [0.1, 0.2, float("inf")]):
        with pytest.raises(ValueError, match="point must be"):
            P.legs_for(method, start, {"point": bad})
    with pytest.raises(ValueError, match="no gripper to p"):
        P.legs_for(method, start, {"point": point}, gripper=False)


@pytest.mark.parametrize("robot", ["libero", "maniskill", "metaworld"])
def test_the_manifest_examples_are_paths_the_servers_accept(robot):
    calls = []

    def primitive(method):
        def run(point, direction=None, distance=None, **kw):
            args = {"point": point, "direction": direction, "distance": distance, **kw}
            legs = P.legs_for(method, [0.0, 0.0, 0.3], args)
            calls.append(method)
            return {"status": "done", "legs": legs, "waypoints": P.waypoints(legs)}

        return run

    scope = {m[4:]: primitive(m) for m in P.SCRIPTED_METHODS}
    scope["print"] = lambda *a: None
    for e in load_manifest(robot)["primitives"]:
        if e.get("method") in P.SCRIPTED_METHODS:
            exec(textwrap.dedent(e["doc"]["code"].split("Example:\n", 1)[1]), scope)
    assert calls == ["env.push", "env.pull", "env.pull", "env.pick", "env.place"]
