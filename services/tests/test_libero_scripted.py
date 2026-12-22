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

"""LIBERO's env.push and env.pull (--scripted): utils/primitives.py's legs as the facade's own
move_delta, on tests/test_libero_code.py's arm (solved once it is above z = 0.5 closed)."""

from __future__ import annotations

import numpy as np
import pytest

from pi_embodied_services.robots.libero.env_server import LiberoEnvFacade
from pi_embodied_services.utils import primitives
from tests.test_libero_code import ArmSim, JointArmSim, available, facade
from tests.test_libero_code import ShortArm as LowReach

LOW_PUSH = {
    "point": [0.1, 0.0, 0.05],
    "direction": [1, 0],
    "distance": 0.05,
    "standoff": 0.02,
    "hover": 0.04,
}


class LimitedArm(ArmSim):
    """ArmSim whose episode is truncated at its LIMIT-th step."""

    LIMIT = 6

    def step(self, action):
        obs, rew, term, _, info = super().step(action)
        return obs, rew, term, np.full(1, self.steps >= self.LIMIT), info


def scripted(arm: type[ArmSim] = ArmSim) -> LiberoEnvFacade:
    f = LiberoEnvFacade(arm(), meta={}, scripted=True)
    f.reset()
    return f


def test_off_by_default_and_served_with_the_flag_in_tools_and_programs():
    f = facade()
    assert not f._has("scripted") and "env.push" not in f._rpc
    assert "push" not in available(f, "low")
    g = scripted()
    assert g._has("scripted") and {"env.push", "env.pull"} <= set(g._rpc)
    assert {"push", "pull"} <= set(available(g, "low"))


def test_a_push_runs_as_move_delta_steps_and_answers_as_a_motion():
    f = scripted()
    before = f._env.steps
    out = f.push(**LOW_PUSH)
    assert out["name"] == "push" and out["status"] == "done", out
    assert [leg.get("to", leg["gripper"]) for leg in out["legs"]] == [
        "close",
        "above",
        "pre",
        "end",
        "lift",
    ]
    assert f._eef() == pytest.approx([0.15, 0.0, 0.09], abs=0.006)
    assert out["steps_used"] == f._env.steps - before > 0
    assert out["waypoints"]["pre"] == [0.08, 0.0, 0.05]
    assert out["terminated"] is False and "frames" not in out
    assert "control_steps" not in out


def test_the_tool_call_carries_every_env_step_and_a_refusal_is_a_result():
    f = scripted()
    # From the start (x = 0) the crossing to x = 0.35 is 0.35 m in xy: refused unmoved.
    far = {**LOW_PUSH, "point": [0.4, 0.0, 0.05], "standoff": 0.05}
    out = f._rpc["env.push"](**far, tool_call=True)
    assert "push's approach" in out["refused"] and out["steps_used"] == 0
    assert f._eef() == pytest.approx([0.0, 0.0, 0.2])
    with pytest.raises(ValueError, match="push's approach"):
        f.push(**far)
    out = f._rpc["env.push"](**LOW_PUSH, tool_call=True)
    assert out["status"] == "done" and len(out["transitions"]) == out["steps_used"]


def test_the_task_s_success_ends_a_pull_before_it_lets_go():
    f = scripted()
    # Close on a handle at 0.42 m and pull it up 0.12 m: the arm is above 0.5 m closed.
    out = f.pull([0.0, 0.0, 0.42], [0, 0, 1], 0.12, standoff=0.02, hover=0.02)
    assert out["status"] == "solved" and out["terminated"] is True, out
    assert "open" not in [leg.get("to", leg["gripper"]) for leg in out["legs"][1:]]


def test_with_ik_a_path_through_an_unreachable_point_is_refused_unmoved():
    ik = LowReach()
    f = LiberoEnvFacade(JointArmSim(), meta={}, ik_reach=ik, scripted=True)
    f.reset()
    # Its travel height, 0.15 m over the push's start at z = 0.3, is out of reach (z > 0.4):
    # the first leg, the rise to it, is refused before anything moves.
    high = {**LOW_PUSH, "point": [0.1, 0.0, 0.3], "hover": 0.15}
    with pytest.raises(ValueError, match="env.push refused"):
        f.push(**high)
    assert f._env.steps == 0 and f._eef() == pytest.approx([0.0, 0.0, 0.2])
    assert ik.asked == [pytest.approx([0.0, 0.0, 0.45])]
    # Below the reach limit the same push runs.
    assert f.push(**{**high, "hover": 0.05})["status"] == "done"
    assert max(p[2] for p in ik.asked[1:]) == pytest.approx(0.35)


def test_a_pick_and_a_place_run_and_the_place_carries_with_the_hand_closed():
    f = scripted()
    out = f.pick([0.1, 0.0, 0.05], hover=0.05)
    assert out["name"] == "pick" and out["status"] == "done", out
    assert f._eef() == pytest.approx([0.1, 0.0, 0.10], abs=0.006)
    assert f._gripper_width() < 0.05
    closed = []
    real = f.move_delta

    def spy(dxyz, gripper=None, **kw):
        closed.append((gripper, f._gripper_width() < 0.05))
        return real(dxyz, gripper, **kw)

    f.move_delta = spy
    out = f.place([0.0, 0.0, 0.05], hover=0.05)
    assert out["name"] == "place" and out["status"] == "done", out
    # Closed on the way (no gripper command), open on the lift.
    assert closed[0] == (None, True) and closed[-1] == (-1, False), closed
    assert {g for g, shut in closed if shut} == {None}
    assert f._gripper_width() > 0.05
    far = f._rpc["env.pick"]([0.4, 0.0, 0.05], tool_call=True)
    assert "pick's approach" in far["refused"] and far["steps_used"] == 0


def test_the_step_limit_ends_a_push_unsolved_and_nothing_moves_past_it():
    f = scripted(LimitedArm)
    out = f.push(**LOW_PUSH)
    assert out["status"] == "stalled" and out["error"] == primitives.SHORT, out
    assert out["truncated"] is True and out["terminated"] is False
    assert out["legs"][-1]["error"] == primitives.STEP_LIMIT
    assert f._env.steps == LimitedArm.LIMIT == out["steps_used"]
    # A path asked for after the episode ended moves nothing and is not solved either.
    again = f.push(**LOW_PUSH)
    assert again["status"] == "stalled" and again["steps_used"] == 0, again
    assert again["legs"] == [{"gripper": "close", "error": primitives.STEP_LIMIT}]


def test_the_mover_closes_and_opens_the_hand_in_place():
    f = scripted()
    mover = f._mover()
    for command, closed in (("close", True), ("open", False)):
        leg = primitives.Leg(command, None, command)
        assert primitives.run_legs("grip", [leg], mover)["status"] == "done"
        assert (f._gripper_width() < 0.05) is closed


def test_a_program_pushes_and_the_run_counts_the_whole_path():
    f = scripted()
    legs = primitives.push_legs(f._eef(), **LOW_PUSH)
    kw = {
        k: LOW_PUSH[k] for k in ("point", "direction", "distance", "standoff", "hover")
    }
    assert f._code_move_m("env.push", kw) == pytest.approx(
        primitives.path_length(f._eef(), legs)
    )
    out = f._rpc["code.run"](
        "RESULT = push([0.1, 0.0, 0.05], [1, 0], 0.05, standoff=0.02, hover=0.04)\n",
        timeout_s=30,
        tier="low",
    )
    assert out["status"] == "ran", out
    assert out["result"]["status"] == "done"
