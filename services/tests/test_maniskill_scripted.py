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

"""ManiSkill's env.push and env.pull (--scripted): utils/primitives.py's legs as the server's
own move_delta calls, without a simulator (tests/test_maniskill_code.py's fake env, whose task
is solved once the TCP is above z = 0.2)."""

from __future__ import annotations

import numpy as np
import pytest

from pi_embodied_services.robots.maniskill import env_server as ms
from pi_embodied_services.utils import primitives
from pi_embodied_services.utils.detections import MOTION_METHODS
from tests.test_maniskill_code import facade

#: A push that stays below the fake task's success height.
LOW_PUSH = {
    "point": [0.1, 0.0, 0.05],
    "direction": [1, 0],
    "distance": 0.05,
    "standoff": 0.02,
    "hover": 0.04,
}


def scripted():
    f = facade()
    f.enable_scripted()
    return f


def test_off_by_default_and_on_with_the_flag():
    f = facade()
    assert not f._has("scripted") and "env.push" not in f._rpc
    f.enable_scripted()
    assert f._has("scripted")
    assert f._rpc["env.push"] == f.push and f._rpc["env.pull"] == f.pull
    # A motion: perception and grasp ids expire after it.
    assert {"env.push", "env.pull"} <= set(MOTION_METHODS)


def test_a_push_runs_its_legs_as_move_delta_calls_and_answers_as_move_delta():
    f = scripted()
    calls = []
    real = f.move_delta

    def spy(delta_xyz, gripper=None, **kw):
        calls.append((list(delta_xyz), gripper))
        return real(delta_xyz, gripper=gripper, **kw)

    f.move_delta = spy
    out = f.push(**LOW_PUSH)
    r = out["result"]
    assert r["status"] == "done", r
    assert [leg.get("to", leg["gripper"]) for leg in r["legs"]] == [
        "close",
        "above",
        "pre",
        "end",
        "lift",
    ]
    assert all(leg["final_dist_m"] <= primitives.TOL_M for leg in r["legs"][1:])
    assert r["waypoints"]["end"] == [0.15, 0.0, 0.05]
    assert np.asarray(f._env.tcp) == pytest.approx([0.15, 0.0, 0.09], abs=0.005)
    # The gripper closes in place first, then every move holds it closed.
    assert calls[0] == ([0.0, 0.0, 0.0], "close")
    assert {g for _d, g in calls} == {"close"}
    assert all(np.linalg.norm(d) <= ms.MAX_MOVE_M + 1e-9 for d, _g in calls)
    assert r["gripper"] == "close" and r["env_steps"] == f._steps
    assert len(out["frames"]) == f._steps and out["obs"] is out["frames"][-1]


def test_the_success_ends_the_push_and_a_solved_task_runs_nothing():
    f = scripted()
    # The hover takes the hand above z = 0.2: the fake task is solved on the way up.
    out = f.push([0.1, 0.0, 0.05], [1, 0], 0.05, hover=0.2)
    r = out["result"]
    assert r["status"] == "solved" and "stalled" not in r
    assert f._success_once
    steps = f._steps
    again = f.push(**LOW_PUSH)
    assert again["result"] == {"error": "the task is already solved; call finish"}
    assert again["frames"] == [] and f._steps == steps


def test_a_pull_closes_on_the_handle_pulls_and_releases():
    f = scripted()
    out = f.pull([0.05, 0.0, 0.05], [-1, 0], 0.05, standoff=0.02, hover=0.04)
    r = out["result"]
    assert r["status"] == "done", r
    # The approach starts 0.11 m up, above the hand at 0.10: it rises first.
    assert [leg.get("to", leg["gripper"]) for leg in r["legs"]] == [
        "open",
        "rise",
        "above",
        "pre",
        "handle",
        "close",
        "end",
        "open",
        "lift",
    ]
    assert r["gripper"] == "open"
    assert np.asarray(f._env.tcp) == pytest.approx([0.0, 0.0, 0.09], abs=0.005)


def test_a_pick_closes_at_the_point_and_a_place_opens_at_its_own():
    f = scripted()
    r = f.pick([0.05, 0.0, 0.05], hover=0.04)["result"]
    assert r["status"] == "done" and r["gripper"] == "close", r
    assert np.asarray(f._env.tcp) == pytest.approx([0.05, 0.0, 0.09], abs=0.005)
    r = f.place([0.0, 0.0, 0.05], hover=0.04)["result"]
    assert r["status"] == "done" and r["gripper"] == "open", r
    assert [leg.get("to", leg["gripper"]) for leg in r["legs"]] == [
        "above",
        "release",
        "open",
        "lift",
    ]
    f._robot = ms.ROBOTS["panda_stick"]
    with pytest.raises(ValueError, match="no gripper to pick"):
        f.pick([0.05, 0.0, 0.05])


def test_refused_calls_move_nothing():
    f = scripted()
    with pytest.raises(ValueError, match="distance must be more than 0"):
        f.push([0.1, 0.0, 0.05], [1, 0], 0)
    with pytest.raises(ValueError, match="toward or away from the hinge"):
        f.pull([0.1, 0.0, 0.05], [1, 0], 0.05, hinge=[0.3, 0.0])
    assert f._steps == 0
    pair = scripted()
    pair._robot = ms.ROBOTS["panda_pair"]
    with pytest.raises(ValueError, match="two arms; the scripted primitives move one"):
        pair.push(**LOW_PUSH)


def test_a_stick_pushes_as_it_is_and_can_only_hook_a_handle():
    f = scripted()
    f._robot = ms.ROBOTS["panda_stick"]
    calls = []
    real = f.move_delta

    def spy(delta_xyz, gripper=None, **kw):
        calls.append(gripper)
        return real(delta_xyz, gripper=gripper, **kw)

    f.move_delta = spy
    r = f.push(**LOW_PUSH)["result"]
    assert r["status"] == "done" and "close" not in [
        leg.get("to", leg["gripper"]) for leg in r["legs"]
    ]
    assert set(calls) == {None}
    with pytest.raises(ValueError, match="no gripper"):
        f.pull([0.05, 0.0, 0.05], [-1, 0], 0.05)
    assert (
        f.pull([0.05, 0.0, 0.05], [-1, 0], 0.05, hover=0.04, grip=False)["result"][
            "status"
        ]
        == "done"
    )


def test_a_program_pushes_within_the_run_s_travel_cap():
    f = scripted()
    out = f._rpc["code.run"](
        "RESULT = push([0.1, 0.0, 0.05], [1, 0], 0.05, standoff=0.02, hover=0.04)\n",
        timeout_s=30,
        tier="low",
    )
    assert out["status"] == "ran", out
    r = out["result"]
    assert r["status"] == "done" and {"info", "state", "legs", "waypoints"} <= set(r)
    assert "frames" not in r and len(out["frames"]) == r["env_steps"]
    legs = primitives.push_legs([0.0, 0.0, 0.1], **LOW_PUSH)
    assert out["calls"][0]["move_m"] == pytest.approx(
        primitives.path_length([0.0, 0.0, 0.1], legs), abs=1e-5
    )
    # Not in the program API without the flag.
    assert "push" not in facade()._rpc["code.api"]("low")["available"]
    assert {"push", "pull"} <= set(f._rpc["code.api"]("low")["available"])


def test_move_delta_s_step_limit_ends_a_push_with_its_message():
    f = scripted()
    real, calls = f.move_delta, []

    def limited(delta_xyz, gripper=None, **kw):
        out = real(delta_xyz, gripper=gripper, **kw)
        calls.append(delta_xyz)
        if len(calls) == 2:
            out["result"]["step_limit"] = primitives.STEP_LIMIT
        return out

    f.move_delta = limited
    r = f.push(**LOW_PUSH)["result"]
    assert r["status"] == "stalled" and len(calls) == 2, r
    assert r["legs"][-1]["error"] == primitives.STEP_LIMIT
