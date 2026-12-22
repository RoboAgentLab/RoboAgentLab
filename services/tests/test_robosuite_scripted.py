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

"""robosuite's push, pull, pick and place (--scripted): utils/primitives.py's legs as the server's
own move_delta and set_gripper calls, on a hand that goes where OSC_POSE sends it (no simulator)."""

from __future__ import annotations

import numpy as np
import pytest

from pi_embodied_services.robots.robosuite import env_server as rs
from pi_embodied_services.robots.robosuite import tasks
from pi_embodied_services.utils import primitives
from pi_embodied_services.utils.rpc import RpcFacade

TABLE_Z = 0.8


class Hand:
    """One arm whose TCP moves by the commanded offset; the fingers follow the command."""

    table_offset = np.array([0.0, 0.0, TABLE_Z])
    table_full_size = np.array([0.8, 0.8, 0.05])
    action_dim = 7

    def __init__(self, solved_at=None):
        self.pos = np.array([-0.1, 0.0, 1.0])
        self.width = 0.08
        self.solved_at = solved_at
        self.sent = []

    def step(self, action):
        self.sent.append(np.asarray(action))
        self.pos = self.pos + np.asarray(action[:3]) * tasks.OSC_POS_MAX_M
        self.width = float(np.clip(self.width - 0.02 * action[6], 0.0, 0.08))

    def _check_success(self):
        return self.solved_at is not None and self.solved_at(self)


def facade(solved_at=None, scripted=True, max_move=0.3) -> rs.RobosuiteEnvFacade:
    f = object.__new__(rs.RobosuiteEnvFacade)
    RpcFacade.__init__(f)
    f._task_name, f._task = "Lift", tasks.TASKS["Lift"]
    f._env = Hand(solved_at)
    f._grip = {"robot0": rs.OPEN}
    f._steps, f._success_step, f._grasp, f._reach = 0, None, None, None
    f._home = {"robot0": f._env.pos.copy()}
    f._max_move, f._video_every = max_move, 4
    f._motion_frames, f._record = [], None
    f._run_start, f._run_frames = 0, []
    f._cameras = {"agentview": "robot0_robotview", "wrist": rs.WRIST_CAMERA}
    f._eef = lambda i: (f._env.pos.copy(), np.array([0.0, 0.0, 0.0, 1.0]))
    f._base = lambda i: (0, np.eye(3))
    f._render = lambda camera, size, depth=False: np.zeros((2, 2, 3), np.uint8)
    f._robot_state = lambda: {
        "robot0_gripper_width": f._env.width,
        "robot0_gripper_command": "close" if f._grip["robot0"] == rs.CLOSE else "open",
        "success": f._success_step is not None,
    }
    f._pack = lambda: {"env_steps": f._steps, "success": f._success_step is not None}
    f._scripted_on = scripted
    f._register_rpc()
    return f


def spy(f) -> list:
    """Every move_delta the facade is asked for: how far, and its gripper command."""
    calls = []
    real = f.move_delta

    def move_delta(delta_xyz, **kw):
        calls.append((float(np.linalg.norm(delta_xyz)), kw["gripper"]))
        return real(delta_xyz, **kw)

    f.move_delta = move_delta
    return calls


def ran(info) -> list:
    return [leg.get("to", leg["gripper"]) for leg in info["legs"]]


def test_served_with_the_flag_only():
    off = facade(scripted=False)
    assert not off._has("scripted") and "env.pick" not in off._rpc
    assert "pick" not in off._rpc["code.api"]("low")["available"]
    on = facade()
    assert on._has("scripted") and set(primitives.SCRIPTED_METHODS) <= set(on._rpc)
    assert {"push", "pull", "pick", "place"} <= set(
        on._rpc["code.api"]("low")["available"]
    )


@pytest.mark.parametrize("task", ["Wipe", "TwoArmLift", "TwoArmHandover"])
def test_two_arms_and_the_sponge_are_refused_before_the_scene_is_built(
    task, monkeypatch
):
    import sys
    import types

    controllers = types.ModuleType("robosuite.controllers")
    controllers.load_composite_controller_config = lambda **kw: pytest.fail("built")
    monkeypatch.setitem(sys.modules, "robosuite", types.ModuleType("robosuite"))
    monkeypatch.setitem(sys.modules, "robosuite.controllers", controllers)
    with pytest.raises(ValueError, match="one-arm task with a gripper"):
        rs.RobosuiteEnvFacade(task=task, seed=0, scripted=True)


def test_a_pick_then_a_place_answer_as_move_to_does():
    f = facade()
    calls = spy(f)
    out = f._rpc["env.pick"]([0.1, 0.05, 0.83], hover=0.1)
    info = out["info"]
    assert info["status"] == "done" and info["name"] == "pick", info
    assert ran(info) == ["open", "above", "grasp", "close", "lift"]
    assert info["final_eef_pos"] == pytest.approx([0.1, 0.05, 0.93], abs=0.006)
    assert info["gripper"] == "close" and info["gripper_width"] == 0.0
    assert info["steps_used"] == f._steps == out["obs"]["env_steps"]
    assert info["arm"] == "robot0" and info["cancelled"] is False
    assert info["success"] is False and "steps" not in info
    assert "control_steps" not in info
    # The video keeps every fourth control step, over all the legs.
    assert len(info["frames"]) == f._steps // 4 > 3
    calls.clear()
    info = f._rpc["env.place"]([-0.1, -0.1, 0.83])["info"]
    assert info["status"] == "done" and info["gripper"] == "open", info
    assert ran(info) == ["above", "release", "open", "lift"]
    # The hand holds on until it is down.
    assert [g for _d, g in calls] == [None] * (len(calls) - 1) + ["open"]


def test_a_leg_longer_than_the_cap_is_split():
    f = facade(max_move=0.1)
    calls = spy(f)
    info = f.push([0.1, 0.0, 0.85], [1, 0], 0.1)["info"]
    assert info["status"] == "done" and info["gripper"] == "close", info
    assert info["waypoints"]["end"] == [0.2, 0.0, 0.85]
    assert max(d for d, _g in calls) <= 0.1 and len(calls) > len(info["legs"])
    # Exactly the cap: equal moves of it must not round over it.
    f = facade(max_move=0.1)
    f._env.pos = np.array([-0.2, 0.0, 0.93])
    assert f.pick([0.1, 0.0, 0.83], hover=0.1)["info"]["status"] == "done"


def test_a_pull_lets_go_at_the_end():
    info = facade().pull([0.1, 0.1, 0.85], [0, -1], 0.1)["info"]
    assert info["status"] == "done" and info["gripper"] == "open", info
    assert info["waypoints"]["end"] == [0.1, 0.0, 0.85]


def test_a_path_out_of_the_workspace_or_reach_is_refused_unmoved():
    f = facade()
    # The box reaches x = 0.5: the contact is inside, the end of the push is not.
    with pytest.raises(ValueError, match="push's end point: .* outside the workspace"):
        f.push([0.45, 0.0, 0.85], [1, 0], 0.1)
    with pytest.raises(ValueError, match="pick's grasp point: .* below the floor"):
        f.pick([0.1, 0.0, 0.79])
    with pytest.raises(ValueError, match="above the ceiling .* nothing commanded"):
        f.pick([0.1, 0.0, 1.35])
    f._reach = object()
    f.preview_reach = lambda xyz, *a, **kw: {
        "status": "unreachable" if xyz[2] < 0.85 else "reachable",
        "reachable": xyz[2] >= 0.85,
        "reason": "no solution",
    }
    with pytest.raises(ValueError, match="pick's grasp point"):
        f.pick([0.1, 0.0, 0.83])
    assert f._steps == 0 and f._env.sent == []


def test_the_success_ends_the_path_and_a_solved_task_runs_nothing():
    f = facade(solved_at=lambda h: h.width == 0.0 and h.pos[2] > 0.9)
    out = f.pick([0.1, 0.0, 0.83])
    assert out["info"]["status"] == "solved" and out["info"]["success"] is True
    assert ran(out["info"])[-1] == "lift" and "error" not in out["info"]
    steps = f._steps
    again = f.place([0.0, 0.0, 0.83])
    assert again["info"]["status"] == "solved" and again["info"]["legs"] == []
    assert again["info"]["steps_used"] == 0 and f._steps == steps
    assert again["obs"]["env_steps"] == steps and again["info"]["frames"] == []


def test_a_stop_ends_the_path():
    f = facade()
    f.stop_requested = lambda: f._steps >= 12
    info = f.pick([0.1, 0.05, 0.83])["info"]
    assert info["status"] == "stopped" and info["cancelled"] is True
    assert info["stalled"] is True and f._steps == 12


def test_a_blocked_hand_stalls():
    f = facade()
    step = f._env.step

    def blocked(action):
        step(action)
        f._env.pos[2] = max(f._env.pos[2], 0.88)

    f._env.step = blocked
    info = f.pick([0.1, 0.05, 0.83])["info"]
    assert info["status"] == "stalled" and info["cancelled"] is False
    assert ran(info)[-1] == "grasp" and info["error"] == primitives.SHORT
    assert info["gripper"] == "open"


def test_a_recorded_path_returns_every_control_step():
    f = facade()
    info = f._rpc["env.pick"]([0.1, 0.05, 0.83], record=True)["info"]
    assert len(info["steps"]) == info["steps_used"] == f._steps
    sent = np.array([s["action"] for s in info["steps"]])
    assert np.allclose(sent, np.array(f._env.sent, dtype=np.float32))
    assert "steps" not in f._rpc["env.place"]([0.0, 0.0, 0.83])["info"]


def test_a_program_picks_its_whole_path_counts_and_record_is_not_its():
    f = facade()
    kw = {"point": [0.1, 0.05, 0.83], "hover": 0.1}
    legs = primitives.pick_legs(f._env.pos, **kw)
    assert f._code_move_m("env.pick", kw) == pytest.approx(
        primitives.path_length(f._env.pos, legs)
    )
    out = f._rpc["code.run"](
        "RESULT = pick([0.1, 0.05, 0.83])\n", timeout_s=30, tier="low"
    )
    assert out["status"] == "ran", out
    assert out["result"]["status"] == "done" and "frames" not in out["result"]
    assert out["steps"] == out["result"]["steps_used"] == f._steps
    assert len(out["frames"]) == f._steps // 4
    out = f._rpc["code.run"](
        "pick([0.1, 0.05, 0.83], record=True)\n", timeout_s=30, tier="low"
    )
    assert out["status"] == "error" and "record" in str(out["error"]), out


def test_grasp_ids_expire_after_a_scripted_path():
    f = facade(scripted=False)
    seen = {}

    class Planner:
        def install(self, facade, mutating):
            seen.update({m: m in facade._rpc for m in mutating})

        def capabilities(self):
            return {}

    f._grasp, f._scripted_on = Planner(), True
    f._register_rpc()
    # Served before the planner wraps what expires its ids.
    assert all(seen[m] for m in primitives.SCRIPTED_METHODS), seen
