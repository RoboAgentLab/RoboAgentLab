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

"""Metaworld's push, pull, pick and place (--scripted): utils/primitives.py's legs as the server's
own move_delta calls, on tests/test_metaworld_env.py's hand (1 cm per control step)."""

from __future__ import annotations

import numpy as np
import pytest

from pi_embodied_services.robots.metaworld import env_server as mw
from pi_embodied_services.utils import primitives
from tests.test_metaworld_env import _facade

FAR = (1.0, 1.0, 1.0)


def scripted(goal=FAR) -> mw.MetaworldEnvFacade:
    f = _facade(goal)
    f.enable_scripted()
    f.reset()
    return f


def spy(f) -> list:
    """Every move_delta the facade is asked for: its delta and gripper command."""
    calls = []
    real = f.move_delta

    def move_delta(delta_xyz, gripper=None, **kw):
        calls.append((np.asarray(delta_xyz, dtype=np.float64), gripper))
        return real(delta_xyz, gripper, **kw)

    f.move_delta = move_delta
    return calls


def ran(out) -> list:
    return [leg.get("to", leg["gripper"]) for leg in out["legs"]]


def test_off_by_default_and_served_with_the_flag():
    f = _facade()
    assert not f._has("scripted") and "env.pick" not in f._rpc
    f.enable_scripted()
    assert f._has("scripted") and set(primitives.SCRIPTED_METHODS) <= set(f._rpc)
    # Grasp and detection ids expire after them.
    assert set(primitives.SCRIPTED_METHODS) <= set(mw.MOTIONS)


def test_a_pick_then_a_place_wait_for_the_fingers_only_when_the_command_changes():
    f = scripted()
    calls = spy(f)
    out = f.pick([0.1, 0.65, 0.05], hover=0.1)
    assert out["status"] == "done", out
    assert ran(out) == ["open", "above", "grasp", "close", "lift"]
    assert f._tcp() == pytest.approx([0.1, 0.65, 0.15], abs=0.006)
    assert out["gripper"] == "close" and out["gripper_width"] == pytest.approx(0.0)
    assert out["steps_used"] == len(out["frames"]) == f._steps
    assert "control_steps" not in out
    # The two gripper commands in place; the moves hold what is commanded.
    assert [g for d, g in calls if g] == ["open", "close"]
    assert all(np.linalg.norm(d) <= mw.MAX_MOVE_M + 1e-9 for d, _g in calls)
    calls.clear()
    out = f.place([-0.1, 0.65, 0.05])
    assert out["status"] == "done" and out["gripper"] == "open", out
    assert ran(out) == ["above", "release", "open", "lift"]
    assert [g for d, g in calls if g] == ["open"]
    let_go = next(i for i, x in enumerate(out["frames"]) if x["action"][3] < 0)
    assert out["frames"][let_go]["tcp_pos"] == pytest.approx([-0.1, 0.65, 0.05])


def test_push_and_pull_run_their_legs():
    f = scripted()
    out = f.push([0.05, 0.6, 0.05], [1, 0], 0.05)
    assert out["status"] == "done" and out["gripper"] == "close", out
    assert out["waypoints"]["end"] == [0.1, 0.6, 0.05]
    out = f.pull([0.1, 0.7, 0.06], [0, -1], 0.1)
    assert out["status"] == "done" and out["gripper"] == "open", out
    assert out["waypoints"]["end"] == [0.1, 0.6, 0.06]


def test_a_path_that_leaves_the_workspace_box_is_refused_unmoved():
    f = scripted()
    # The box reaches x = 0.2: the contact is inside, the end of the push is not.
    with pytest.raises(ValueError, match="push's end point .* outside the workspace"):
        f.push([0.15, 0.6, 0.05], [1, 0], 0.1)
    with pytest.raises(ValueError, match="pick's rise point .* nothing commanded"):
        f.pick([0.1, 0.6, 0.2], hover=0.1)
    with pytest.raises(ValueError, match="hover must be"):
        f.pick([0.1, 0.6, 0.05], hover=0.0)
    assert f._steps == 0


def test_a_hand_that_trails_its_target_still_reaches_every_point():
    f = scripted()
    real = f.move_delta
    f.move_delta = lambda d, g=None, **kw: real(0.5 * np.asarray(d), g, **kw)
    out = f.pick([0.1, 0.65, 0.05])
    # Half of each move: the two usual corrections leave the 0.15 m crossing 2 cm short.
    assert out["status"] == "done", out
    assert out["legs"][1]["final_dist_m"] <= primitives.TOL_M


def test_the_success_ends_the_path_and_a_solved_task_runs_nothing():
    f = scripted(goal=(0.1, 0.65, 0.05))
    out = f.pick([0.1, 0.65, 0.05])
    assert out["status"] == "solved" and out["info"]["success"] is True
    assert ran(out)[-1] == "grasp" and "error" not in out
    steps = f._steps
    again = f.place([0.0, 0.6, 0.05])
    assert again["status"] == "solved" and again["legs"] == [] and f._steps == steps
    assert again["steps_used"] == 0 and len(again["frames"]) == 1


def test_a_stop_ends_the_path():
    f = scripted()
    f.stop_requested = lambda: f._steps >= 25
    out = f.pick([0.1, 0.65, 0.05])
    assert out["status"] == "stopped" and out["stalled"] is True
    assert f._steps == 25 and out["error"] == primitives.SHORT


def test_a_program_picks_and_its_whole_path_counts():
    f = scripted()
    kw = {"point": [0.1, 0.65, 0.05], "hover": 0.1}
    legs = primitives.pick_legs(f._tcp(), **kw)
    assert f._code_move_m("env.pick", kw) == pytest.approx(
        primitives.path_length(f._tcp(), legs)
    )
    out = f._rpc["code.run"](
        "RESULT = pick([0.1, 0.65, 0.05])\n", timeout_s=30, tier="low"
    )
    assert out["status"] == "ran", out
    assert out["result"]["status"] == "done" and "frames" not in out["result"]
    assert "obj_to_target" not in out["result"]["info"]
    assert out["steps"] == out["result"]["steps_used"] == f._steps
    assert out["gripper"] == "close"
