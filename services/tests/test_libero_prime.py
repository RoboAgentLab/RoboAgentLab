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
"""A PRIME model on LIBERO: the texts it reads, its depth sensor, the path planning, the robot functions, the worker."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import sys
import zlib

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("PIL")

from scipy.spatial.transform import Rotation  # noqa: E402

from pi_embodied_services.robots.libero.prime import (  # noqa: E402
    bridge,
    host,
    measurement,
    sandbox,
    sim,
    texts,
    worker,
)

DT = 0.05
DOWN = Rotation.from_euler("xyz", [180.0, 0.0, 0.0], degrees=True)
HOME = np.array([0.4, 0.0, 0.3])


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


# ---- the texts --------------------------------------------------------------------------------------------------


def test_the_texts_are_the_ones_of_primes_files():
    # sha256 of PRIME's own files and constants at 3fe253a9 (first 16 hex digits).
    assert digest(texts.SYSTEM_PROMPT) == "043f4a59d2a9b837"
    assert digest(texts.INTERFACE) == "ea044fd1a76dd9f9"
    assert digest(texts.PYTHON_DESCRIPTION) == "df805d6d9c35b966"
    assert digest(texts.FINISH_DESCRIPTION) == "db952815c0ecc8da"
    assert digest(texts.FINISH_REASON_DESCRIPTION) == "896d77e4b8bf3f16"
    assert digest(texts.GRIPPER_FEEDBACK) == "ff7cc80cedbdf649"
    assert digest(texts.WORKFLOW) == "43ec6ee3fab1b204"
    assert digest(texts._CAMERA_OBSERVATION_FIELDS) == "97697760a5715503"
    assert digest(texts._CAMERA_CLOUD) == "9c2b2c4249db4176"
    assert digest(texts._REACHABILITY) == "bd704fe5b9fb67bb"
    assert digest(texts.TRUNCATION_RULE) == "2856209bdfad3fbf"


def prompt(**changes):
    given = dict(
        task="put the bowl on the plate",
        hand_to_tcp=[0.0, -0.00001, 0.097049],
        surface_kind="tabletop",
        surface_z=0.91234,
        control_dt=DT,
    )
    return texts.system_prompt(**{**given, **changes})


def test_the_system_prompt_is_the_rules_then_one_object_with_every_briefing():
    text = prompt()
    rules, truncation, tail = text.split("\n\n{", 1)[0], texts.TRUNCATION_RULE, None
    assert rules == texts.display_text(texts.SYSTEM_PROMPT + "\n\n" + truncation)
    assert rules.startswith("Complete the task through the provided tools")
    assert rules.endswith("Truncation does not end the episode.")
    tail = json.loads(text[len(rules) + 2 :])
    assert list(tail) == [
        "task",
        "task_notes",
        "embodiment",
        "interface",
        "toolset",
        "observation_mode",
        "observation_cameras",
        "observation_image_dimensions",
        "robot_description",
        "robot_briefing",
        "environment_briefing",
        "tool_briefings",
        "control_dt_seconds",
        "max_control_steps",
        "max_tool_control_steps",
    ]
    assert tail["task"] == "put the bowl on the plate"
    assert tail["task_notes"] == [
        "Decide how to grasp an object from its geometry; do not assume that the object's centre is the place to "
        "grasp it."
    ]
    assert (
        tail["embodiment"],
        tail["interface"],
        tail["toolset"],
        tail["observation_mode"],
    ) == (
        "libero_panda",
        "tcp_pose",
        "code",
        "rgb",
    )
    assert tail["observation_cameras"] == ["agentview", "wrist"]
    assert tail["observation_image_dimensions"] == {
        "agentview": {"width": 512, "height": 512},
        "wrist": {"width": 512, "height": 512},
    }
    assert tail["robot_description"].startswith(
        "Franka Panda: seven arm joints in radians;"
    )
    assert (
        tail["control_dt_seconds"],
        tail["max_control_steps"],
        tail["max_tool_control_steps"],
    ) == (0.05, 3000, 300)
    assert list(tail["robot_briefing"]) == [
        "tcp",
        "coordinates",
        "tcp_axes",
        "gripper",
        "finger_geometry",
        "wrist_observation",
    ]
    # The offset is rounded to four places, then shown as every number the model reads is.
    assert (
        "Its hand-frame offset is [0, 0, 0.097] m with the hand orientation"
        in tail["robot_briefing"]["tcp"]
    )
    assert "the fingers open along local +/-y" in tail["robot_briefing"]["tcp_axes"]
    assert list(tail["environment_briefing"]) == [
        "coordinate_frame",
        "table_surface",
        "depth_sensor",
    ]
    assert tail["environment_briefing"]["table_surface"] == (
        "For this task the tabletop the objects rest on is the horizontal plane z=0.912 in robot-base coordinates."
    )
    assert "Intel RealSense D455" in tail["environment_briefing"]["depth_sensor"]
    assert list(tail["tool_briefings"]) == ["common", "per_tool", "workflow"]
    assert tail["tool_briefings"]["common"] == {
        "gripper_feedback": texts.display_text(texts.GRIPPER_FEEDBACK)
    }
    assert tail["tool_briefings"]["workflow"] == texts.display_text(texts.WORKFLOW)
    assert list(tail["tool_briefings"]["per_tool"]) == ["python_exec"]


def test_the_interface_briefing_has_liberos_options_filled_in():
    briefing = json.loads("{" + prompt().split("\n\n{", 1)[1])["tool_briefings"][
        "per_tool"
    ]["python_exec"]["briefing"]
    assert briefing == texts.display_text(
        texts.interface_briefing(texts.observation_briefing())
    )
    assert (
        "{{" not in briefing
        and "}}" not in briefing
        and "{camera}" not in briefing
        and "{limit}" not in briefing
    )
    assert "speed_m_s" not in briefing and "arm=" not in briefing
    assert "- check_reachable(poses): whether move_tcp" in briefing
    assert "for a list of at most 64 poses given as move_tcp takes them" in briefing
    assert "get_cloud(observation_id=None, camera=None)" in briefing
    assert 'one of the obs["rgb"] keys (default "agentview")' in briefing
    assert "Surfaces closer than 0.34 m to a camera have no depth" in briefing
    assert (
        "The host removes robot pixels using simulator robot-only segmentation."
        in briefing
    )
    assert "depth pixels at depth discontinuities" in briefing
    # Every placeholder of interface.md, filled as PRIME's interface_briefing fills it for LIBERO.
    expected = texts.INTERFACE
    for placeholder, value in (
        ("{{MOVE_TCP_SPEED}}", ""),
        ("{{REACHABILITY}}", texts._REACHABILITY.format(limit=64, arm="", arms="")),
        ("{{ARMS}}", ""),
        ("{{OBSERVATION_FIELDS}}", texts._CAMERA_OBSERVATION_FIELDS),
        ("{{CLOUD}}", texts._CAMERA_CLOUD.replace("{camera}", "agentview")),
        ("{{BACKEND_OBSERVATION_BRIEFING}}", "SENSOR"),
        ("{{TIMEOUT}}", "60"),
        ("{{STDOUT_LIMIT}}", "8000"),
    ):
        assert expected.count(placeholder) == 1, placeholder
        expected = expected.replace(placeholder, value)
    assert texts.interface_briefing("SENSOR") == expected


def test_the_floor_is_named_where_there_is_no_table_and_a_task_is_required():
    assert (
        "For this task the floor the objects rest on is the horizontal plane z=0 in"
        in prompt(surface_kind="floor", surface_z=0.0004)
    )
    with pytest.raises(ValueError, match="nonempty task"):
        prompt(task="  ")


def test_numbers_are_shown_with_three_decimals_at_most():
    assert (
        texts.display_text("x=1.23456, 3.0 and -0.0004; 2.5e-1")
        == "x=1.235, 3 and 0; 0.25"
    )
    # IDs, versions, paths and data URLs keep their digits.
    for kept in (
        "obs_000012",
        "v1.2.3",
        "call_0001/plot_0.png",
        "a/1.5000",
        "data:image/png;base64,1.23456",
    ):
        assert texts.display_text(kept) == kept
    assert texts.display_value(
        {"a": [1.23456, -0.0001, 7, True, None, "w=0.12345"]}
    ) == {"a": [1.235, 0.0, 7, True, None, "w=0.123"]}
    assert (
        texts.display_dumps({"p": np.array([0.5, 0.123456]), "t": ("é", 2)})
        == '{"p": [0.5, 0.123], "t": ["é", 2]}'
    )
    with pytest.raises(ValueError, match="finite"):
        texts.display_dumps({"x": float("nan")})
    with pytest.raises(TypeError):
        texts.display_dumps({"x": object()})


def test_the_two_tools_and_the_request_settings_are_primes():
    python_exec, finish = texts.tool_schemas()
    assert python_exec == {
        "type": "function",
        "function": {
            "name": "python_exec",
            "description": texts.PYTHON_DESCRIPTION,
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
                "additionalProperties": False,
            },
        },
    }
    assert finish["function"]["name"] == "finish" and finish["function"][
        "parameters"
    ] == {
        "type": "object",
        "properties": {
            "reason": {"type": "string", "description": texts.FINISH_REASON_DESCRIPTION}
        },
        "required": ["reason"],
        "additionalProperties": False,
    }
    config = texts.model_config()
    assert config == {
        "max_turns": 60,
        "max_tokens": 8192,
        "temperature": 0.2,
        "thinking_token_budget": 4096,
        "extra_body": {
            "chat_template_kwargs": {
                "enable_thinking": True,
                "preserve_thinking": True,
                "reasoning_effort": "low",
            }
        },
        "image_history_limit": 3,
        "history_window_tokens": 224000,
        "max_total_tokens": 30000000,
    }
    config["extra_body"]["chat_template_kwargs"]["enable_thinking"] = False
    assert (
        texts.model_config()["extra_body"]["chat_template_kwargs"]["enable_thinking"]
        is True
    )
    assert (
        texts.CONFIG["python_timeout_seconds"],
        texts.CONFIG["stdout_limit_chars"],
    ) == (60, 8000)
    assert (texts.CONFIG["max_wall_time_seconds"], texts.MAX_CODE_CHARS) == (
        43200,
        100000,
    )


def test_the_observation_and_the_budget_read_as_primes_runner_writes_them():
    robot = {
        "tcp_pose": [0.41234, -0.00004, 0.3, 179.99996, 0.5, -90.12345],
        "tcp_pose_format": "xyz_rpy_deg",
        "joint_position": {"joint1": 0.1, "gripper_width": 0.07996},
    }
    assert texts.observation_text(robot) == (
        "Current permitted observation:\n"
        '{"data": {"robot": {"tcp_pose": {"position": [0.412, 0.0, 0.3], "rpy_deg": [180.0, 0.5, -90.123]}, '
        '"gripper_width": 0.08}}}'
    )
    with pytest.raises(ValueError, match="xyz_rpy_deg"):
        texts.observation_text({"tcp_pose": [0, 0, 0, 1, 0, 0, 0]})
    assert texts.target_rpy_deg(robot, None) == [179.99996, 0.5, -90.12345]
    assert texts.target_rpy_deg(robot, [1, 2, 3]) == [1, 2, 3]
    remaining = {
        "wall_time_seconds": 43100.25049,
        "model_turns": 57,
        "control_steps": 2880,
        "total_tokens": None,
        "token_usage_complete": False,
    }
    assert texts.budget_text(3, remaining) == (
        "Budget snapshot for model turn 3. Historical snapshots describe past budgets; only the latest snapshot is "
        "current.\nCurrent remaining_budget:\n"
        '{"wall_time_seconds": 43100.25, "model_turns": 57, "control_steps": 2880, "total_tokens": null, '
        '"token_usage_complete": false}'
    )


def test_a_python_result_shows_the_outcome_and_no_counters():
    done = texts.python_feedback(
        True,
        "completed",
        {
            "stdout": "x 1.23456\n",
            "stderr": "",
            "stdout_truncated": True,
            "stderr_truncated": False,
            "elapsed_seconds": 2.0,
            "observation_id": "obs_000004",
            "persistent_runtime": True,
            "actions": [
                {
                    "action": "wait",
                    "ok": True,
                    "reason": "completed",
                    "waited_seconds": 1.0,
                    "control_steps": 20,
                }
            ],
            "stopped_by": "look",
            "analysis_images": ["a"],
            "reward": 1.0,
        },
    )
    assert done == {
        "ok": True,
        "reason": "completed",
        "details": {
            "stdout": "x 1.23456\n",
            "stdout_truncated": True,
            "actions": [
                {
                    "action": "wait",
                    "ok": True,
                    "reason": "completed",
                    "waited_seconds": 1.0,
                }
            ],
            "stopped_by": "look",
            "analysis_images": ["a"],
        },
    }
    failed = texts.python_feedback(
        False, "python_error", {"stderr": "warn\n", "error": "code.py:2: KeyError: 'a'"}
    )
    assert failed["details"] == {
        "stderr": "warn\n",
        "error": "code.py:2: KeyError: 'a'",
    }
    assert texts.python_feedback(False, "python_error", {})["details"] == {
        "error": "Python execution failed."
    }
    # After a timeout or a dead worker stderr is the host's log, not the code's output.
    timeout = texts.python_feedback(
        False, "python_timeout", {"stderr": "host log", "stdout": "", "timeout": True}
    )
    assert timeout["details"] == {
        "error": "Python execution exceeded its time limit and was stopped. Python was restarted: variables, "
        "imports and functions from earlier calls are gone; files persist."
    }
    assert texts.python_feedback(False, "python_worker_error", {"stderr": "x"})[
        "details"
    ] == {"error": "The Python worker stopped before returning a result."}
    assert texts.python_feedback(False, "invalid_tool_call", {"error": "code must be"})[
        "details"
    ] == {"error": "code must be"}
    assert texts.python_feedback(False, "task_terminated", {})["details"] == {
        "error": "Python execution did not complete."
    }
    assert texts.python_feedback(True, "task_success", {}) == {
        "ok": True,
        "reason": "task_success",
        "details": {},
    }


def test_a_gripper_action_says_what_the_fingers_did():
    def said(action, width, **details):
        return texts.gripper_feedback(True, "completed", details, action, width)[
            "details"
        ]

    closing = dict(gripper_control_mode="force_close", closed_gripper_width_m=0.0)
    assert said("close_gripper", 0.001, **closing) == {
        "measured_gripper_width_m": 0.001,
        "gripper_control_mode": "force_close",
        "closure_state": "empty_closed",
    }
    assert (
        said("close_gripper", 0.0011, **closing)["closure_state"] == "not_fully_closed"
    )
    assert said("release_gripper", 0.076, target_gripper_width_m=0.08) == {
        "measured_gripper_width_m": 0.076,
        "release_state": "fully_released",
    }
    assert (
        said("release_gripper", 0.0759, target_gripper_width_m=0.08)["release_state"]
        == "not_fully_released"
    )
    assert (
        said("set_gripper", 0.044, target_gripper_width_m=0.04)["set_state"]
        == "fully_set"
    )
    assert (
        said("set_gripper", 0.0359, target_gripper_width_m=0.04)["set_state"]
        == "not_fully_set"
    )
    assert said("set_gripper", float("nan"), target_gripper_width_m=0.04) == {
        "measured_gripper_width_m": None
    }
    stopped = texts.gripper_feedback(
        False, "task_terminated", closing, "close_gripper", 0.02
    )
    assert stopped == {
        "ok": False,
        "reason": "task_terminated",
        "details": {
            "measured_gripper_width_m": 0.02,
            "gripper_control_mode": "force_close",
        },
    }


def test_a_wait_says_how_long_it_waited():
    done = texts.wait_feedback(
        True, "completed", {"parameters": {"seconds": 1.0}, "waited_seconds": 1.0}, {}
    )
    assert done == {
        "ok": True,
        "reason": "completed",
        "details": {"parameters": {"seconds": 1.0}, "waited_seconds": 1.0},
    }
    cut = texts.wait_feedback(
        False, "task_terminated", {"waited_seconds": 0.2}, {"seconds": 2}
    )
    assert cut["details"] == {
        "parameters": {"seconds": 2},
        "waited_seconds": 0.2,
        "error": "The environment terminated before waiting completed.",
    }
    budget = texts.wait_feedback(
        False, "control_step_budget", {"waited_seconds": 0.0}, {}
    )
    assert (
        budget["details"]["error"]
        == "Waiting ended because the environment execution budget was exhausted."
    )


# ---- the depth sensor -------------------------------------------------------------------------------------------

K = np.array([[60.0, 0.0, 31.5], [0.0, 60.0, 23.5], [0.0, 0.0, 1.0]])


def frame(depth, step=0, camera="agentview", to_base=None):
    return measurement.DepthFrame(
        np.asarray(depth, dtype=np.float32),
        K,
        np.eye(4) if to_base is None else to_base,
        step,
        0.01,
        50.0,
        camera,
    )


def test_the_depth_noise_is_the_same_for_every_reader_of_one_observation():
    plane = np.full((48, 64), 0.8)
    model = measurement.libero_model("libero_object/0/7")
    first, again = model(frame(plane)).depth_m, model(frame(plane)).depth_m
    assert np.array_equal(first, again, equal_nan=True)
    assert not np.array_equal(first, plane) and first.shape == plane.shape
    valid = np.isfinite(first) & (first > 0)
    assert valid.mean() > 0.5 and abs(float(np.median(first[valid])) - 0.8) < 0.02
    for other in (
        model(frame(plane, step=1)).depth_m,
        model(frame(plane, camera="wrist")).depth_m,
        measurement.libero_model("libero_object/0/8")(frame(plane)).depth_m,
    ):
        assert not np.array_equal(first, other, equal_nan=True)
    assert (
        model.depth_noise.seed == zlib.crc32(b"libero_object/0/7") == 2092146262
        and model.depth_noise.baseline_m == 0.095
    )
    assert (
        model.depth_edge_filter.window_px,
        model.depth_edge_filter.relative_jump,
    ) == (3, 0.02)
    with pytest.raises(ValueError, match="camera name"):
        model(frame(plane, camera=""))


def test_a_surface_nearer_than_the_stereo_range_has_no_depth():
    model = measurement.libero_model("k")
    near = model(frame(np.full((48, 64), 0.2))).depth_m
    seen = np.isfinite(near) & (near > 0.01) & (near < 50.0)
    assert not seen.any()
    edge = measurement.MeasurementModel(None, model.depth_edge_filter)
    assert np.array_equal(
        edge(frame(np.full((48, 64), 0.2))).depth_m,
        np.full((48, 64), 0.2, dtype=np.float32),
    )


def test_the_edge_filter_takes_the_pixels_at_a_depth_step():
    step = np.full((20, 20), 1.0)
    step[:, 10:] = 1.2
    out = measurement.depth_edge_filter(step, measurement.DepthEdgeFilter(3, 0.02))
    gone = ~(np.isfinite(out) & (out > 0))
    assert gone[:, 9:11].all() and not gone[:, :8].any() and not gone[:, 12:].any()
    smooth = np.tile(np.linspace(1.0, 1.05, 20), (20, 1))
    kept = measurement.depth_edge_filter(smooth, measurement.DepthEdgeFilter(3, 0.02))
    assert np.array_equal(kept, smooth)


def test_a_depth_pixel_is_a_point_in_the_robot_base():
    depth = np.full((48, 64), 2.0)
    depth[0, 0] = 60.0  # beyond the far plane
    depth[1, 1] = np.nan
    to_base = np.eye(4)
    to_base[:3, :3] = Rotation.from_euler("x", 180, degrees=True).as_matrix()
    to_base[:3, 3] = [0.5, 0.0, 1.0]
    rgb = np.zeros((48, 64, 3), dtype=np.uint8)
    rgb[10, 40] = [9, 8, 7]
    keep = np.ones((48, 64), dtype=bool)
    keep[5, 5] = False
    xyz, color, uv = measurement.unproject_image(
        frame(depth, to_base=to_base), rgb, keep
    )
    assert len(xyz) == 48 * 64 - 3
    at = int(np.flatnonzero((uv == [40, 10]).all(axis=1))[0])
    camera = np.array([(40 - 31.5) / 60 * 2.0, (10 - 23.5) / 60 * 2.0, 2.0])
    assert np.allclose(xyz[at], [0.5 + camera[0], -camera[1], 1.0 - 2.0]) and color[
        at
    ].tolist() == [9, 8, 7]
    assert not (uv == [5, 5]).all(axis=1).any() and not (uv == [0, 0]).all(axis=1).any()


def test_the_robot_mask_grows_and_a_millimetre_holds_one_point():
    mask = np.zeros((9, 9), dtype=bool)
    mask[4, 4] = True
    grown = measurement.dilate_robot_mask(mask, 2)
    assert (
        grown.sum() == 13
        and grown[4, 2]
        and grown[2, 4]
        and grown[3, 3]
        and not grown[2, 2]
    )
    assert np.array_equal(measurement.dilate_robot_mask(mask, 0), mask)
    assert not measurement.dilate_robot_mask(np.zeros((3, 3), dtype=bool), 2).any()
    xyz = np.array(
        [[0.0102, 0.0, 0.0], [0.0104, 0.0, 0.0], [0.0112, 0.0, 0.0], [0.0101, 0.0, 0.0]]
    )
    assert sorted(measurement.voxel_representatives(xyz).tolist()) == [0, 2]


# ---- the path to a TCP pose (sim.py's planning over a stand-in arm) -----------------------------------------------


class Arm:
    """Seven joints: three slide the TCP along the base axes, three turn it (xyz Euler), one does nothing."""

    def __init__(self, low=-2.0, high=2.0, touching=None):
        self.limits = (np.full(7, low), np.full(7, high))
        self.touching = touching or (lambda q: set())

    def fk(self, q):
        q = np.asarray(q, dtype=float)
        return HOME + q[:3], (DOWN * Rotation.from_euler("xyz", q[3:6])).as_matrix()

    def jacobian(self, q):
        q = np.asarray(q, dtype=float)
        at, turned = self.fk(q)
        columns = []
        for joint in range(7):
            moved = q.copy()
            moved[joint] += 1e-6
            there, turned_there = self.fk(moved)
            turn = Rotation.from_matrix(turned_there @ turned.T).as_rotvec()
            columns.append(np.r_[there - at, turn] / 1e-6)
        return np.array(columns).T

    def contacts(self, q):
        return set(self.touching(np.asarray(q, dtype=float)))


LIMITS = {"translation_m_s": 0.5, "rotation_rad_s": math.pi, "joint_rad_s": math.pi}


def plan(arm, position, rot=DOWN, start=None, budget=3000, limits=LIMITS):
    start = np.zeros(7) if start is None else start
    return sim.plan_path(
        arm, start, np.asarray(position, dtype=float), sim.wxyz(rot), DT, limits, budget
    )


def test_a_path_is_a_straight_line_timed_by_a_smoothstep_within_the_speed_limit():
    arm = Arm()
    out = plan(arm, HOME + [0.1, 0.0, 0.0])
    # 0.1 m at a peak of 0.5 m/s: the mean speed is a third less, so six steps of 0.05 s.
    assert len(out["joints"]) == 6 and out["complete"] is True
    xs = [arm.fk(q)[0][0] - HOME[0] for q in out["joints"]]
    assert np.allclose(
        xs, [0.1 * v for v in (2 / 27, 7 / 27, 0.5, 20 / 27, 25 / 27, 1.0)], atol=6e-4
    )
    assert max(np.diff([0.0, *xs])) <= 0.5 * DT + 1e-3
    for q in out["joints"]:
        at, turned = arm.fk(q)
        assert np.allclose(at[1:], HOME[1:], atol=6e-4)
        assert Rotation.from_matrix(turned @ DOWN.as_matrix().T).magnitude() < 6e-3
    assert (
        out["details"]["tcp_path"] == "straight line"
        and abs(out["details"]["path_distance_m"] - 0.1) < 1e-9
    )
    assert len(plan(arm, HOME + [0.0, 0.0, 0.1001])["joints"]) == 7
    assert len(plan(arm, HOME)["joints"]) == 1


def test_the_orientation_turns_in_step_and_sets_the_time_when_it_is_the_slower_part():
    arm = Arm()
    goal = DOWN * Rotation.from_euler("z", 90, degrees=True)
    out = plan(
        arm, HOME + [0.01, 0.0, 0.0], goal, limits={**LIMITS, "joint_rad_s": 100.0}
    )
    # A quarter turn at a peak of pi rad/s: 1.5 * (pi / 2) / (pi * 0.05) = 15 steps.
    assert (
        len(out["joints"]) == 15
        and abs(out["details"]["path_rotation_rad"] - math.pi / 2) < 1e-9
    )
    turns = [
        Rotation.from_matrix(arm.fk(q)[1] @ DOWN.as_matrix().T).magnitude()
        for q in out["joints"]
    ]
    assert np.allclose(
        turns,
        [math.pi / 2 * (k / 15) ** 2 * (3 - 2 * k / 15) for k in range(1, 16)],
        atol=6e-3,
    )
    at, turned = arm.fk(out["joints"][-1])
    assert np.allclose(at, HOME + [0.01, 0.0, 0.0], atol=6e-4)
    assert Rotation.from_matrix(turned @ goal.as_matrix().T).magnitude() < 6e-3


def test_a_path_is_slowed_to_the_joint_speed_limit_and_cut_at_the_step_budget():
    arm = Arm()
    slow = plan(arm, HOME + [0.1, 0.0, 0.0], limits={**LIMITS, "joint_rad_s": 0.2})
    steps = np.abs(np.diff(np.vstack([np.zeros(7), *slow["joints"]]), axis=0)).max()
    assert (
        steps <= 0.2 * DT + 1e-9
        and len(slow["joints"]) > 6
        and slow["complete"] is True
    )
    cut = plan(arm, HOME + [0.1, 0.0, 0.0], budget=4)
    assert len(cut["joints"]) == 4 and cut["complete"] is False
    assert np.allclose(cut["joints"], plan(arm, HOME + [0.1, 0.0, 0.0])["joints"][:4])
    assert plan(arm, HOME + [0.1, 0.0, 0.0], budget=6)["complete"] is True
    assert plan(arm, HOME + [0.1, 0.0, 0.0], budget=0) == {
        "failed": {
            "reason": "control_step_budget",
            "error": "No control steps remain",
            "details": {},
        }
    }


def test_no_path_past_a_joint_limit_or_through_the_arm_itself():
    out = plan(Arm(high=0.05), HOME + [0.1, 0.0, 0.0])["failed"]
    assert out["reason"] == "tcp_path_unavailable" and out["details"] == {}
    assert out["error"].startswith(
        "No path to the TCP pose: no joint solution within the joint limits "
    )
    assert out["error"].endswith(
        "of the way along the straight line. No motion was executed."
    )
    touching = Arm(touching=lambda q: {(3, 9)} if q[0] > 0.06 else set())
    out = plan(touching, HOME + [0.1, 0.0, 0.0])["failed"]
    assert (
        out["reason"] == "tcp_path_unavailable"
        and "the arm would touch itself" in out["error"]
    )
    assert "joints" in plan(touching, HOME + [0.05, 0.0, 0.0])
    # A pair that already touches where the arm starts does not count.
    resting = Arm(touching=lambda q: {(3, 9)})
    assert plan(resting, HOME + [0.1, 0.0, 0.0])["complete"] is True
    more = Arm(touching=lambda q: {(3, 9), (4, 9)} if q[0] > 0.06 else {(3, 9)})
    assert "failed" in plan(more, HOME + [0.1, 0.0, 0.0])


def test_reachable_is_the_same_question_without_a_path():
    position, q = HOME + [0.1, 0.0, 0.0], sim.wxyz(DOWN)
    assert sim.reachable(Arm(), np.zeros(7), position, q) is True
    assert sim.reachable(Arm(high=0.05), np.zeros(7), position, q) is False
    assert (
        sim.reachable(
            Arm(touching=lambda q: {(1, 2)} if q[0] > 0.06 else set()),
            np.zeros(7),
            position,
            q,
        )
        is False
    )
    assert sim.reachable(
        Arm(),
        np.full(7, 0.01),
        HOME + [0.3, -0.2, 0.1],
        sim.wxyz(DOWN * Rotation.from_euler("y", 40, degrees=True)),
    )
    assert sim.solve_ik(Arm(high=0.05), np.zeros(7), position, DOWN) is None
    solved = sim.solve_ik(Arm(), np.zeros(7), position, DOWN)
    assert np.allclose(solved[:3], [0.1, 0.0, 0.0], atol=sim.IK_POSITION)


def test_the_gripper_action_goes_toward_the_opening_and_holds_there():
    def grip(opening, current, force=False):
        return sim.grip_command(opening, 0.02, 0.02, current, 0.02, force)

    assert (
        grip(0.04, -1.0) == -1.0
    )  # opening further: finger 1's command rises with a negative action
    assert grip(0.0, 1.0) == 1.0
    assert grip(0.02, 0.0) == 0.0 and grip(0.02, 0.009) == 0.0
    assert grip(0.02, 0.5) == 1.0 and grip(0.02, -0.5) == -1.0
    assert (
        grip(0.02, 0.015) == 1.0 and grip(0.02, -0.015) == -1.0
    )  # half a step's change is the dead band
    assert (
        grip(0.2, 1.0) == 0.0
    )  # past the travel: the command is clipped to fully open
    assert grip(0.04, 1.0, force=True) == 1.0


def test_the_calibration_is_the_rendering_cameras():
    class Camera:
        orthographic = 0
        frustum_near, frustum_far = 0.01, 50.0
        frustum_top, frustum_bottom, frustum_center = 0.004, -0.004, 0.001
        pos = np.array([1.0, 2.0, 3.0])
        forward = np.array([0.0, 0.0, -2.0])
        up = np.array([0.0, 1.0, -0.5])

    k, to_world, near, far = sim.camera_calibration(Camera, 512, 512)
    assert (near, far) == (0.01, 50.0) and k[0, 0] == k[1, 1] == pytest.approx(640.0)
    assert k[0, 2] == pytest.approx(255.5 - 64.0) and k[1, 2] == pytest.approx(255.5)
    # OpenCV axes: x right, y down, z forward.
    assert np.allclose(
        to_world[:3, :3], np.column_stack(([1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]))
    )
    assert np.allclose(to_world[:3, 3], [1.0, 2.0, 3.0]) and np.allclose(
        to_world[3], [0, 0, 0, 1]
    )
    Camera.orthographic = 1
    with pytest.raises(ValueError, match="perspective"):
        sim.camera_calibration(Camera, 512, 512)


def test_a_hull_is_wound_outward():
    points, faces = sim.hull(sim.BOX * [0.01, 0.02, 0.03])
    assert len(points) == 8 and len(faces) == 12
    a, b, c = (points[faces[:, i]] for i in range(3))
    assert (np.einsum("ij,ij->i", np.cross(b - a, c - a), a) > 0).all()


# ---- the robot functions over a stand-in simulator ---------------------------------------------------------------


class Scene:
    """host.Sim: the Arm above, driven as LIBERO's would be, with two small cameras."""

    control_dt = DT

    def __init__(
        self,
        gain=1.0,
        offset=0.0,
        jitter=0.0,
        holds=0.0,
        success_at=None,
        truncated_at=None,
        **arm,
    ):
        self.arm = Arm(**arm)
        self.q, self.velocity = np.zeros(7), np.zeros(7)
        self.width, self.gain, self.offset, self.jitter, self.holds = (
            0.08,
            gain,
            offset,
            jitter,
            holds,
        )
        self.success_at, self.truncated_at = success_at, truncated_at
        self.commands, self.stop, self.planned, self.captures = [], False, [], 0

    def static(self):
        return {
            "limits": {f"joint{i}": [-2.0, 2.0] for i in range(1, 8)},
            "hand_to_tcp": [0.0, 0.0, 0.0970],
            "surface": ["floor", 0.0123],
            "eef": {
                "components": [
                    {
                        "body": "left_finger",
                        "finger": "left",
                        "opening_axis_tcp": [0.0, 1.0, 0.0],
                        "geom_id": 41,
                        "vertices": (sim.BOX * 0.01).tolist(),
                        "faces": [[0, 1, 2]],
                    }
                ]
            },
            "control_dt": DT,
        }

    def state(self):
        at, turned = self.arm.fk(self.q)
        names = [f"joint{i}" for i in range(1, 8)]
        return {
            "joint_position": {
                **dict(zip(names, self.q.tolist())),
                "gripper_width": self.width,
            },
            "joint_velocity": {
                **dict(zip(names, self.velocity.tolist())),
                "gripper_width": 0.0,
            },
            "tcp_pose": [*at.tolist(), *sim.wxyz(Rotation.from_matrix(turned))],
            "tcp_pose_frame": "robot_base",
            "tcp_axes_base": {
                axis: turned[:, i].tolist() for i, axis in enumerate("xyz")
            },
            "finger_position": {"left": self.width / 2, "right": -self.width / 2},
        }

    def capture(self):
        self.captures += 1
        out = {}
        for index, name in enumerate(("agentview", "wrist")):
            rgb = np.full((48, 64, 3), 40 + 100 * index, dtype=np.uint8)
            rgb[0, 0] = [len(self.commands) % 256, 0, 0]
            robot = np.zeros((48, 64), dtype=bool)
            robot[20:28, 30:34] = True
            to_base = np.eye(4)
            to_base[:3, :3] = Rotation.from_euler("x", 180, degrees=True).as_matrix()
            to_base[:3, 3] = [0.5, 0.0, 0.8]
            out[name] = {
                "rgb": rgb,
                "depth": np.full((48, 64), 0.8, dtype=np.float32),
                "intrinsics": K,
                "camera_to_base": to_base,
                "near": 0.01,
                "far": 50.0,
                "robot": robot,
            }
        return out

    def plan(self, position, quaternion, budget):
        self.planned.append((position, quaternion, budget))
        return sim.plan_path(
            self.arm,
            self.q.copy(),
            np.asarray(position),
            quaternion,
            DT,
            host.SPEED_LIMITS,
            budget,
        )

    def reachable(self, positions, quaternions):
        return [
            sim.reachable(self.arm, self.q.copy(), np.asarray(p), q)
            for p, q in zip(positions, quaternions)
        ]

    def step(self, joints, width, force_close):
        assert self.ended() is None and not self.stop
        self.commands.append(
            ([float(v) for v in joints], float(width), bool(force_close))
        )
        target = np.asarray(joints, dtype=float) + self.offset
        new = self.q + self.gain * (target - self.q)
        self.velocity = (new - self.q) / DT + self.jitter
        self.q = new
        goal = max(self.holds, 0.0) if force_close else max(width, 0.0)
        self.width += float(np.clip(goal - self.width, -0.004, 0.004))

    def ended(self):
        if self.success_at is not None and len(self.commands) >= self.success_at:
            return "task_success"
        if self.truncated_at is not None and len(self.commands) >= self.truncated_at:
            return "control_step_budget"
        return None

    def stopped(self):
        return self.stop


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def episode(tmp_path):
    made = []

    def make(clock=None, **scene):
        s = Scene(**scene)
        h = host.Host(
            s,
            "libero_object/0/7",
            tmp_path / f"episode{len(made)}",
            "pick up the bowl",
            **({"clock": clock} if clock else {}),
        )
        made.append(h)
        return h, s

    yield make
    for h in made:
        h.close()


def ask(h, action, **arguments):
    return h.handle({"action": action, "arguments": arguments})


def test_move_tcp_follows_the_path_then_holds_until_the_arm_is_still(episode):
    h, s = episode()
    target = (HOME + [0.1, 0.0, 0.0]).tolist()
    result = h.move_tcp(target)
    assert (result.ok, result.reason) == (True, "completed")
    d = result.details
    assert (d["path_steps"], d["executed_path_steps"], d["settling_steps"]) == (6, 6, 2)
    assert (
        d["target_reached"] is True
        and d["scene_collision_checked"] is False
        and d["frame"] == "robot_base"
    )
    assert d["requested_position"] == target and np.allclose(
        d["requested_rpy_deg"], [180.0, 0.0, 0.0]
    )
    assert (
        np.linalg.norm(d["tcp_position_error"]) < 1e-3
        and d["tcp_rotation_error_radians"] < 6e-3
    )
    assert "cuRobo" in d["planner"] and "not cuRobo" in d["planner"]
    assert len(s.commands) == 8 and h.control_steps == 8
    # The commanded targets persist: the gripper stays where it was told, the last arm target is held.
    assert all(c[1] == 0.08 and c[2] is False for c in s.commands)
    assert (
        s.commands[-1][0]
        == s.commands[5][0]
        == [h.targets[f"joint{i}"] for i in range(1, 8)]
    )
    assert result.observation["observation_id"] == "obs_000008"
    assert s.planned[0][2] == 3000


def test_move_tcp_takes_either_orientation_and_keeps_the_measured_one_without(episode):
    h, s = episode()
    quarter = DOWN * Rotation.from_euler("z", 90, degrees=True)
    first = ask(
        h, "move_tcp", position=HOME.tolist(), quaternion_wxyz=sim.wxyz(quarter)
    )
    assert first["result"] == {
        "action": "move_tcp",
        "ok": True,
        "reason": "completed",
        "target_reached": True,
    }
    assert (
        first["observation_id"] == f"obs_{len(s.commands):06d}"
        and "episode_ended" not in first
    )
    assert (
        Rotation.from_matrix(s.arm.fk(s.q)[1] @ quarter.as_matrix().T).magnitude()
        < 0.03
    )
    ask(h, "move_tcp", position=(HOME + [0.0, 0.05, 0.0]).tolist())
    assert (
        Rotation.from_matrix(s.arm.fk(s.q)[1] @ quarter.as_matrix().T).magnitude()
        < 0.03
    )
    back = ask(h, "move_tcp", position=HOME.tolist(), rpy_deg=[180, 0, 0])
    assert back["result"]["target_reached"] is True
    assert (
        Rotation.from_matrix(s.arm.fk(s.q)[1] @ DOWN.as_matrix().T).magnitude() < 0.03
    )
    assert [r["action"] for r in h.records] == ["move_tcp"] * 3


@pytest.mark.parametrize(
    ("arguments", "said"),
    [
        (
            dict(position=[0.4, 0.0], rpy_deg=[180, 0, 0]),
            "position and rpy_deg must each contain three finite values",
        ),
        (
            dict(position=[0.4, 0.0, float("inf")]),
            "position and rpy_deg must each contain three finite values",
        ),
        (
            dict(position={"x": 1}),
            "position and rpy_deg must each be a list of three numbers",
        ),
        (
            dict(position=[0.4, 0, 0.3], rpy_deg=["a", 0, 0]),
            "position and rpy_deg must each be a list of three numbers",
        ),
        (
            dict(
                position=[0.4, 0, 0.3],
                rpy_deg=[180, 0, 0],
                quaternion_wxyz=[1, 0, 0, 0],
            ),
            "give rpy_deg or quaternion_wxyz, not both",
        ),
        (
            dict(position=[0.4, 0, 0.3], quaternion_wxyz=[0, 0, 0, 0]),
            "quaternion_wxyz must contain four finite values, not all zero",
        ),
        (
            dict(position=[0.4, 0, 0.3], quaternion_wxyz=[1, 0, 0]),
            "quaternion_wxyz must contain four finite values",
        ),
        (
            dict(position=[0.4, 0, 0.3], speed_m_s=0.1),
            "got an unexpected keyword argument 'speed_m_s'",
        ),
        (
            dict(position=[0.4, 0, 0.3], arm="left"),
            "got an unexpected keyword argument 'arm'",
        ),
        (dict(), "missing a required argument: 'position'"),
    ],
)
def test_a_move_that_is_not_one_is_rejected_and_takes_no_step(episode, arguments, said):
    h, s = episode()
    out = ask(h, "move_tcp", **arguments)
    assert (
        list(out) == ["rejected"]
        and out["rejected"].startswith("move_tcp: ")
        and said in out["rejected"]
    )
    assert not s.commands and not h.records and not s.planned


def test_a_move_without_a_path_executes_nothing_and_says_why(episode):
    h, s = episode(high=0.05)
    out = ask(h, "move_tcp", position=(HOME + [0.1, 0.0, 0.0]).tolist())
    record = out["result"]
    assert (record["ok"], record["reason"], record["target_reached"]) == (
        False,
        "tcp_path_unavailable",
        False,
    )
    assert (
        record["error"].endswith("No motion was executed.")
        and "joint limits" in record["error"]
    )
    assert (
        np.allclose(record["tcp_position_error"], [0.1, 0.0, 0.0])
        and record["tcp_rotation_error_radians"] < 1e-6
    )
    assert list(record) == [
        "action",
        "ok",
        "reason",
        "target_reached",
        "tcp_position_error",
        "tcp_rotation_error_radians",
        "error",
    ]
    assert not s.commands and out["observation_id"] == "obs_000000"


def test_a_move_that_stops_short_or_keeps_moving_is_not_reached(episode):
    h, s = episode(offset=0.004)
    short = h.move_tcp((HOME + [0.1, 0.0, 0.0]).tolist())
    assert (short.ok, short.reason, short.details["target_reached"]) == (
        False,
        "target_not_reached",
        False,
    )
    assert short.details["settling_steps"] == 40 and len(s.commands) == 46
    record = h.action_record("move_tcp", {}, short)
    assert (
        abs(np.linalg.norm(record["tcp_position_error"]) - 0.004 * math.sqrt(3)) < 1e-3
        and "error" not in record
    )
    # The error is the requested pose less the measured one.
    assert record["tcp_position_error"][0] < 0
    h, s = episode(jitter=0.05)
    moving = h.move_tcp((HOME + [0.1, 0.0, 0.0]).tolist())
    assert (moving.ok, moving.reason, moving.details["target_reached"]) == (
        False,
        "target_not_settled",
        False,
    )
    assert moving.details["settling_steps"] == 40
    h, s = episode(jitter=0.019)
    assert h.move_tcp((HOME + [0.1, 0.0, 0.0]).tolist()).reason == "completed"
    # 2 mm and 0.03 rad are the arrival tolerances.
    h, s = episode(offset=0.0011)
    assert h.move_tcp((HOME + [0.1, 0.0, 0.0]).tolist()).reason == "completed"
    h, s = episode(offset=0.0013)
    assert h.move_tcp((HOME + [0.1, 0.0, 0.0]).tolist()).reason == "target_not_reached"


def test_a_slow_arm_is_given_two_seconds_to_arrive(episode):
    h, s = episode(gain=0.3)
    result = h.move_tcp((HOME + [0.1, 0.0, 0.0]).tolist())
    assert result.reason == "completed" and 3 < result.details["settling_steps"] < 40
    assert (host.POSITION_TOLERANCE, host.ROTATION_TOLERANCE) == (0.002, 0.03)
    assert host.SPEED_LIMITS == {
        "translation_m_s": 0.5,
        "rotation_rad_s": math.pi,
        "joint_rad_s": math.pi,
    }


def test_the_gripper_closes_with_force_and_opens_to_a_width(episode):
    h, s = episode()
    closed = ask(h, "close_gripper")["result"]
    assert closed == {
        "action": "close_gripper",
        "ok": True,
        "reason": "completed",
        "measured_gripper_width_m": pytest.approx(0.0, abs=1e-9),
        "gripper_control_mode": "force_close",
        "closure_state": "empty_closed",
    }
    assert len(s.commands) == 40 and all(
        c[2] is True and c[1] == 0.0 for c in s.commands
    )
    waited = ask(h, "wait", seconds=0.1)["result"]
    assert waited == {
        "action": "wait",
        "ok": True,
        "reason": "completed",
        "waited_seconds": pytest.approx(0.1),
    }
    assert all(c[2] is True for c in s.commands[40:])  # closing persists through a wait
    released = ask(h, "release_gripper")["result"]
    assert released == {
        "action": "release_gripper",
        "ok": True,
        "reason": "completed",
        "measured_gripper_width_m": pytest.approx(0.08),
        "release_state": "fully_released",
    }
    assert len(s.commands) == 82 and all(c[2] is False for c in s.commands[42:])
    # The width command is interpolated over the two seconds.
    assert s.commands[42][1] == pytest.approx(0.002) and s.commands[61][
        1
    ] == pytest.approx(0.04)
    half = ask(h, "set_gripper", width=0.04)["result"]
    assert (half["set_state"], half["measured_gripper_width_m"]) == (
        "fully_set",
        pytest.approx(0.04),
    )
    assert "gripper_control_mode" not in half and len(s.commands) == 122
    assert ask(h, "set_gripper", width=0.081) == {
        "rejected": "set_gripper: gripper_width must be in [0.0, 0.08]"
    }
    assert ask(h, "set_gripper", width="wide") == {
        "rejected": "set_gripper: gripper_width target must be a finite number"
    }
    assert ask(h, "set_gripper", width=True)["rejected"].endswith(
        "must be a finite number"
    )
    assert len(s.commands) == 122 and len(h.records) == 4


def test_a_grasp_reads_as_not_fully_closed(episode):
    h, s = episode(holds=0.031)
    held = ask(h, "close_gripper")["result"]
    assert (held["closure_state"], held["measured_gripper_width_m"]) == (
        "not_fully_closed",
        pytest.approx(0.031),
    )
    h, s = episode(holds=0.0009)
    assert ask(h, "close_gripper")["result"]["closure_state"] == "empty_closed"
    h, s = episode()
    s.width = 0.02
    stuck = ask(h, "set_gripper", width=0.0)["result"]
    assert stuck["set_state"] == "fully_set"
    h, s = episode()
    ask(h, "close_gripper")
    s.holds = 0.05
    ask(h, "set_gripper", width=0.02)
    assert s.commands[-1] == (s.commands[0][0], 0.02, False)


def test_a_wait_is_at_most_three_hundred_steps(episode):
    h, s = episode()
    assert (
        ask(h, "wait")["result"]["waited_seconds"] == pytest.approx(1.0)
        and len(s.commands) == 20
    )
    assert ask(h, "wait", seconds=0.07)["result"]["waited_seconds"] == pytest.approx(
        0.1
    )
    assert (
        ask(h, "wait", seconds=15)["result"]["waited_seconds"] == pytest.approx(15.0)
        and len(s.commands) == 322
    )
    for bad in (0, -1, 15.01, True, "1", None, float("nan")):
        assert ask(h, "wait", seconds=bad) == {
            "rejected": "wait: seconds must be in (0,15.0]"
        }
    assert len(s.commands) == 322


def test_check_reachable_answers_for_each_pose_and_moves_nothing(episode):
    h, s = episode(high=0.2)
    near, far = (HOME + [0.1, 0.0, 0.0]).tolist(), (HOME + [0.3, 0.0, 0.0]).tolist()
    out = ask(
        h,
        "check_reachable",
        poses=[
            {"position": near, "rpy_deg": [180, 0, 0]},
            [far, [180, 0, 0]],
            {"position": near},
            {
                "position": near,
                "quaternion_wxyz": sim.wxyz(
                    DOWN * Rotation.from_euler("z", 10, degrees=True)
                ),
            },
            {"position": near, "rpy_deg": [180, 0, -60]},
        ],
    )
    assert out == {
        "result": [{"reachable": v} for v in (True, False, True, True, False)]
    }
    assert not s.commands and not h.records and h.control_steps == 0

    def refused(poses):
        return ask(h, "check_reachable", poses=poses)["rejected"]

    assert (
        refused([])
        == refused("x")
        == "check_reachable: poses must be a nonempty list of poses"
    )
    assert (
        refused([[near, [180, 0, 0]]] * 65)
        == "check_reachable: at most 64 poses per call, got 65; split the list"
    )
    assert (
        len(ask(h, "check_reachable", poses=[[near, [180, 0, 0]]] * 64)["result"]) == 64
    )
    assert refused([{"rpy_deg": [0, 0, 0]}]) == (
        "check_reachable: poses[0]: a dict with position and optionally rpy_deg or quaternion_wxyz, got keys "
        "['rpy_deg']"
    )
    assert "got keys ['position', 'speed']" in refused([{"position": near, "speed": 1}])
    assert refused([[near, [180, 0, 0]], near]) == (
        "check_reachable: poses[1]: give {'position': [x,y,z], 'rpy_deg': [r,p,y]} or [position, rpy_deg]"
    )
    assert refused(
        [{"position": near, "rpy_deg": [0, 0, 0], "quaternion_wxyz": [1, 0, 0, 0]}]
    ) == ("check_reachable: poses[0]: give rpy_deg or quaternion_wxyz, not both")
    assert refused(
        [{"position": near}, {"position": near, "quaternion_wxyz": [0, 0, 0, 0]}]
    ) == (
        "check_reachable: poses[1]: quaternion_wxyz must contain four finite values, not all zero"
    )
    assert (
        refused([{"position": [0.1, "a", 0]}])
        == refused([{"position": [0.1, 0.2]}])
        == (
            "check_reachable: poses[0]: position and rpy_deg must each contain three finite values"
        )
    )


def test_an_action_the_robot_does_not_have_is_rejected(episode):
    h, s = episode()
    assert ask(h, "home") == {"rejected": "Unknown robot action 'home'"}
    assert ask(h, "close_gripper", width=0.01) == {
        "rejected": "close_gripper: got an unexpected keyword argument 'width'"
    }
    assert h.handle({"action": "wait"})["result"]["waited_seconds"] == pytest.approx(
        1.0
    )


def test_an_action_ends_with_the_episode_and_none_starts_after_it(episode):
    h, s = episode(success_at=25)
    first = ask(h, "wait", seconds=1.0)
    assert "episode_ended" not in first
    cut = ask(h, "wait", seconds=1.0)
    assert cut["episode_ended"] == "task_success" and cut["result"][
        "waited_seconds"
    ] == pytest.approx(0.25)
    # PRIME: success is no failure of the action that was running.
    assert (cut["result"]["ok"], cut["result"]["reason"]) == (True, "task_success")
    assert (
        ask(h, "wait")
        == {"episode_ended": "task_success"}
        == ask(h, "check_reachable", poses=[])
    )
    assert len(s.commands) == 25 and (h.status, h.reason) == ("success", "task_success")
    h, s = episode(truncated_at=3)
    cut = ask(h, "move_tcp", position=(HOME + [0.1, 0.0, 0.0]).tolist())
    assert cut["episode_ended"] == "control_step_budget" and len(s.commands) == 3
    assert (
        cut["result"]["ok"],
        cut["result"]["reason"],
        cut["result"]["target_reached"],
    ) == (
        False,
        "control_step_budget",
        False,
    )
    assert (h.status, h.reason) == ("budget_exhausted", "control_step_budget")


def test_the_episodes_own_step_budget_ends_it(episode, monkeypatch):
    monkeypatch.setitem(texts.CONFIG, "max_control_steps", 30)
    h, s = episode()
    assert ask(h, "wait")["result"]["ok"] is True
    cut = ask(h, "wait")
    assert cut["episode_ended"] == "control_step_budget" and len(s.commands) == 30
    assert (
        cut["result"]["error"]
        == "Waiting ended because the environment execution budget was exhausted."
    )
    h, s = episode()
    ask(h, "wait", seconds=1.3)
    assert (
        s.planned == []
        and ask(h, "move_tcp", position=(HOME + [0.1, 0.0, 0.0]).tolist())["result"][
            "ok"
        ]
        is False
    )
    assert s.planned[0][2] == 4 and len(s.commands) == 30


def test_an_operators_stop_ends_the_call_and_not_the_episode(episode):
    h, s = episode()
    s.stop = True
    assert ask(h, "wait") == {"episode_ended": "cancelled"}
    s.stop = False
    assert ask(h, "wait")["result"]["ok"] is True and h.status == "running"

    class Stopping(Scene):
        def step(self, *args):
            super().step(*args)
            self.stop = len(self.commands) >= 5

    h, _ = episode()
    h.sim = s = Stopping()
    out = ask(h, "wait")
    assert (
        out["episode_ended"] == "cancelled"
        and len(s.commands) == 5
        and h.status == "running"
    )


def test_the_wall_time_is_a_budget_too(episode):
    clock = Clock()
    h, s = episode(clock=clock)
    clock.now += 100.5
    assert h.remaining_budget(3, None) == {
        "wall_time_seconds": 43099.5,
        "model_turns": 57,
        "control_steps": 3000,
        "total_tokens": None,
        "token_usage_complete": False,
    }
    ask(h, "wait")
    left = h.remaining_budget(61, 30000001)
    assert (
        left["model_turns"],
        left["control_steps"],
        left["total_tokens"],
        left["token_usage_complete"],
    ) == (
        0,
        2980,
        0,
        True,
    )
    assert h.remaining_budget(1, 1000)["total_tokens"] == 29999000
    clock.now += 43200
    assert (
        ask(h, "wait") == {"episode_ended": "wall_time_budget"}
        and h.status == "budget_exhausted"
    )
    assert h.remaining_budget(4, None)["wall_time_seconds"] == 0.0
    late = Clock()
    s2 = Scene()
    h2 = host.Host(
        s2,
        "k",
        h.folder.parent / "late",
        "task",
        clock=late,
        started=late.now - 43000,
    )
    assert h2.remaining_budget(1, None)["wall_time_seconds"] == 200.0


def test_a_turn_reads_the_state_two_pictures_and_the_budget(episode):
    clock = Clock()
    h, s = episode(clock=clock)
    out = h.turn(1, None)
    assert list(out) == ["observation", "frames", "budget"]
    assert out["observation"] == (
        "Current permitted observation:\n"
        '{"data": {"robot": {"tcp_pose": {"position": [0.4, 0.0, 0.3], "rpy_deg": [180.0, 0.0, 0.0]}, '
        '"gripper_width": 0.08}}}'
    )
    assert list(out["frames"]) == ["agentview", "wrist"]
    from PIL import Image

    pictures = {
        n: np.asarray(Image.open(io.BytesIO(base64.b64decode(p))))
        for n, p in out["frames"].items()
    }
    assert pictures["agentview"].shape == (48, 64, 3) and pictures["agentview"][
        5, 5
    ].tolist() == [40, 40, 40]
    assert pictures["wrist"][5, 5].tolist() == [140, 140, 140]
    assert out["budget"].startswith(
        "Budget snapshot for model turn 1. Historical snapshots"
    )
    assert json.loads(out["budget"].split("Current remaining_budget:\n")[1]) == {
        "wall_time_seconds": 43200.0,
        "model_turns": 59,
        "control_steps": 3000,
        "total_tokens": None,
        "token_usage_complete": False,
    }
    assert (
        json.loads(h.turn(2, 5000)["budget"].split("\n")[-1])["total_tokens"]
        == 29995000
    )
    # Nothing moved, and one snapshot serves every reader of a control step.
    assert not s.commands and s.captures == 1
    for bad in (
        dict(turn=-1, total_tokens=None),
        dict(turn=1.5, total_tokens=None),
        dict(turn=1, total_tokens=-5),
    ):
        with pytest.raises(ValueError, match="whole number"):
            h.turn(**bad)
    with pytest.raises(ValueError, match="turn must be"):
        h.turn(None, None)
    with pytest.raises(ValueError, match="turn must be"):
        h.turn(True, None)


def test_the_brief_is_the_prompt_the_tools_and_the_settings(episode):
    h, s = episode()
    brief = h.brief()
    assert list(brief) == ["system", "tools", "config"]
    assert brief["system"] == texts.system_prompt(
        "pick up the bowl", [0.0, 0.0, 0.097], "floor", 0.0123, DT
    )
    assert (
        '"task": "pick up the bowl"' in brief["system"]
        and "the floor the objects rest on" in brief["system"]
    )
    assert (
        brief["tools"] == texts.tool_schemas()
        and brief["config"] == texts.model_config()
    )
    assert not s.commands and s.captures == 0


def test_a_snapshot_keeps_what_the_code_may_read(episode):
    h, s = episode()
    h.observe()
    ask(h, "wait", seconds=0.05)
    folder = h.exports
    assert sorted(p.name for p in folder.iterdir()) == [
        "eef.json",
        "eef.npz",
        "obs_000000",
        "obs_000001",
    ]
    saved = json.loads((folder / "obs_000001" / "observation.json").read_text())
    assert saved["observation_id"] == "obs_000001" and saved["control_step"] == 1
    assert (
        saved["robot"]["tcp_pose_format"] == "xyz_rpy_deg"
        and len(saved["robot"]["tcp_pose"]) == 6
    )
    assert np.allclose(saved["robot"]["tcp_pose"], [0.4, 0.0, 0.3, 180.0, 0.0, 0.0])
    assert saved["robot"]["finger_position"] == {"left": 0.04, "right": -0.04}
    assert np.allclose(saved["robot"]["tcp_rotation_base"], DOWN.as_matrix())
    assert saved["robot"]["observation_images"] == {
        "agentview": {"width": 64, "height": 48},
        "wrist": {"width": 64, "height": 48},
    }
    assert set(saved["robot"]["commanded_joint_position"]) == {
        *(f"joint{i}" for i in range(1, 8)),
        "gripper_width",
    }
    assert saved["robot"]["joint_position_error"]["gripper_width"] == 0.0
    assert (
        saved["frame"],
        saved["units"],
        saved["robot_filter"],
        saved["sampling_spacing_m"],
        saved["labels"],
    ) == (
        "robot_base",
        "metres",
        "simulator_robot_only_segmentation",
        0.001,
        {},
    )
    assert saved["rgb"] == {"agentview": "agentview.npy", "wrist": "wrist.npy"}
    assert saved["camera_clouds"] == {
        "agentview": "agentview_cloud.npz",
        "wrist": "wrist_cloud.npz",
    }
    assert np.allclose(saved["cameras"]["wrist"]["intrinsics"], K)
    assert np.allclose(
        saved["cameras"]["agentview"]["camera_to_base"][2], [0, 0, -1, 0.8]
    )
    assert np.load(folder / "obs_000001" / "wrist.npy")[5, 5].tolist() == [
        140,
        140,
        140,
    ]
    with np.load(folder / "obs_000001" / "agentview_cloud.npz") as cloud:
        xyz, rgb, uv = cloud["xyz"], cloud["rgb"], cloud["pixel_uv"]
    assert xyz.dtype == np.float32 and uv.dtype == np.int16 and rgb.dtype == np.uint8
    assert len(xyz) == len(rgb) == len(uv) and 500 < len(xyz) < 48 * 64

    # The robot's pixels and two more around them hold no point; the points lie near the plane 0.8 m below.
    def points_in(u0, u1, v0, v1):
        return int(
            (
                (uv[:, 0] >= u0) & (uv[:, 0] < u1) & (uv[:, 1] >= v0) & (uv[:, 1] < v1)
            ).sum()
        )

    assert points_in(28, 36, 20, 28) == 0 and points_in(30, 34, 18, 30) == 0
    assert (
        points_in(26, 28, 20, 28) > 0
        and points_in(36, 38, 20, 28) > 0
        and points_in(30, 34, 15, 18) > 0
    )
    assert (
        abs(float(np.median(xyz[:, 2]))) < 0.03
        and (uv[:, 0] < 64).all()
        and (uv[:, 1] < 48).all()
    )
    cells = np.floor(xyz.astype(np.float64) / 0.001).astype(np.int64)
    assert len(np.unique(cells, axis=0)) >= len(xyz) - 5
    eef = json.loads((folder / "eef.json").read_text())
    assert (eef["frame"], eef["units"], eef["source"]) == (
        "tcp",
        "metres",
        "compiled robot collision geometry",
    )
    assert eef["components"] == [
        {
            "name": "component_0",
            "body": "left_finger",
            "finger": "left",
            "opening_axis_tcp": [0.0, 1.0, 0.0],
            "source": "existing compiled robot collision geometry",
            "geom_id": 41,
        }
    ]
    with np.load(folder / "eef.npz") as arrays:
        assert arrays["component_0_vertices"].shape == (8, 3) and arrays[
            "component_0_faces"
        ].tolist() == [[0, 1, 2]]


def test_a_cloud_holds_one_point_a_millimetre_in_pixel_order(episode):
    class Close(Scene):
        def capture(self):
            out = super().capture()
            for shot in out.values():  # pixels 0.13 mm apart on the plane
                shot["intrinsics"] = np.array(
                    [[6000.0, 0, 31.5], [0, 6000.0, 23.5], [0, 0, 1.0]]
                )
            return out

    h, _ = episode()
    h.sim, h.measurement = Close(), measurement.MeasurementModel(None, None)
    h.observe()
    with np.load(h.exports / "obs_000000" / "agentview_cloud.npz") as cloud:
        xyz, uv = cloud["xyz"], cloud["pixel_uv"]
    assert 40 < len(xyz) < 130
    # 3,040 pixels see the plane (the robot's left out): one stays for each millimetre cell.
    order = uv[:, 1].astype(int) * 64 + uv[:, 0]
    assert (np.diff(order) > 0).all() and order[0] == 0


# ---- python_exec: the worker process -----------------------------------------------------------------------------


def run(h, code):
    payload, images = h.execute(code)
    assert (
        list(payload) == ["ok", "reason", "details"]
        and "analysis_images" not in payload["details"]
    )
    return payload, images


def test_code_runs_in_one_namespace_that_lasts_the_episode(episode):
    h, s = episode()
    first, images = run(
        h, "x = np.arange(4).sum()\nprint('x', x, robot['gripper_width'])"
    )
    assert (
        first
        == {"ok": True, "reason": "completed", "details": {"stdout": "x 6 0.08\n"}}
        and images == []
    )
    second, _ = run(
        h,
        "import sys\nprint(x + 1, __name__, Path('a').name)\nprint('warn', file=sys.stderr)",
    )
    assert second["details"] == {"stdout": "7 __main__ a\n", "stderr": "warn\n"}
    silent, _ = run(h, "y = 2")
    assert silent == {"ok": True, "reason": "completed", "details": {}}
    assert h.calls == 3 and h.process.poll() is None and not s.commands
    pid = h.process.pid
    run(h, "pass")
    assert h.process.pid == pid


def test_an_error_names_the_line_of_the_code(episode):
    h, s = episode()
    out, _ = run(h, "print('before')\nvalue = {}\nvalue['a']\nprint('after')")
    assert out == {
        "ok": False,
        "reason": "python_error",
        "details": {"stdout": "before\n", "error": "code.py:3: KeyError: 'a'"},
    }
    syntax, _ = run(h, "x = (1,\nprint(2")
    assert syntax["reason"] == "python_error" and syntax["details"]["error"].startswith(
        "code.py:"
    )
    assert "SyntaxError" in syntax["details"]["error"]
    inner, _ = run(h, "def f():\n    return np.zeros(2)[5]\n\nf()")
    assert inner["details"]["error"].startswith("code.py:2: IndexError: ")
    blocked, _ = run(h, "import open3d")
    assert blocked["details"]["error"] == (
        "code.py:1: ModuleNotFoundError: open3d is not available; use NumPy, SciPy or trimesh."
    )
    # The namespace outlives an error.
    assert run(h, "print(value)")[0]["details"] == {"stdout": "{}\n"}


def test_stdout_is_cut_at_the_limit(episode):
    h, s = episode()
    out, _ = run(h, "print('a' * 7999)")
    assert out["details"] == {"stdout": "a" * 7999 + "\n"}
    out, _ = run(h, "print('ab' * 5000)")
    assert out["details"] == {"stdout": ("ab" * 5000)[:8000], "stdout_truncated": True}
    out, _ = run(h, "import sys\nsys.stderr.write('e' * 13000)\nprint('o' * 30000)")
    assert out["details"] == {
        "stdout": "o" * 8000,
        "stdout_truncated": True,
        "stderr": "e" * 12000,
        "stderr_truncated": True,
    }


def test_the_robot_functions_answer_with_primes_records_and_refresh_the_snapshot(
    episode,
):
    h, s = episode()
    code = f"""
before = obs['observation_id']
r = move_tcp({(HOME + [0.1, 0.0, 0.0]).tolist()})
print(r)
print(before, obs['observation_id'], robot['tcp_pose']['position'], robot['tcp_pose']['rpy_deg'])
print(close_gripper()['closure_state'], round(robot['gripper_width'], 3))
print(release_gripper()['release_state'], set_gripper(0.05)['set_state'], wait(0.1)['waited_seconds'])
print(check_reachable([{{'position': [0.45, 0.0, 0.3]}}, [[9.0, 0.0, 0.3], [180, 0, 0]]]))
try:
    set_gripper(0.5)
except ValueError as e:
    print('refused:', e)
print(sorted(get_observation()['robot']), sorted(obs))
"""
    out, _ = run(h, code)
    assert out["ok"] is True, out
    lines = out["details"]["stdout"].splitlines()
    assert (
        lines[0]
        == "{'action': 'move_tcp', 'ok': True, 'reason': 'completed', 'target_reached': True}"
    )
    words = lines[1].split(" ", 2)
    assert words[:2] == ["obs_000000", "obs_000008"]
    position, rpy = json.loads("[" + words[2].replace("] [", "], [") + "]")
    assert np.allclose(position, HOME + [0.1, 0.0, 0.0], atol=1e-3) and np.allclose(
        rpy, [180, 0, 0], atol=0.5
    )
    assert lines[2] == "empty_closed 0.0"
    assert lines[3] == "fully_released fully_set 0.1"
    assert lines[4] == "[{'reachable': True}, {'reachable': False}]"
    assert lines[5] == "refused: set_gripper: gripper_width must be in [0.0, 0.08]"
    # The robot a snapshot shows: the pose as position and angles, no aliases, the opening once.
    fields = json.loads(lines[6].split("] [")[0].replace("'", '"') + "]")
    assert (
        "tcp_rpy_deg" not in fields
        and "tcp_pose_format" not in fields
        and "gripper_width" in fields
    )
    assert {
        "tcp_pose",
        "joint_position",
        "joint_velocity",
        "tcp_axes_base",
        "finger_position",
    } <= set(fields)
    assert (
        "'labels'" not in lines[6] and "'rgb'" in lines[6] and "'cameras'" in lines[6]
    )
    actions = out["details"]["actions"]
    assert [a["action"] for a in actions] == [
        "move_tcp",
        "close_gripper",
        "release_gripper",
        "set_gripper",
        "wait",
    ]
    assert actions[1] == {
        "action": "close_gripper",
        "ok": True,
        "reason": "completed",
        "measured_gripper_width_m": actions[1]["measured_gripper_width_m"],
        "gripper_control_mode": "force_close",
        "closure_state": "empty_closed",
    }
    assert len(s.commands) == 8 + 40 + 40 + 40 + 2
    # The next call starts from the newest snapshot, and its record lists only its own actions.
    again, _ = run(h, "print(obs['observation_id'], wait(0.05)['ok'])")
    assert (
        again["details"]["stdout"] == "obs_000130 True\n"
        and len(again["details"]["actions"]) == 1
    )


def test_the_code_reads_pictures_points_and_the_grippers_shape(episode):
    h, s = episode()
    code = """
print(obs['rgb']['agentview'].shape, obs['rgb']['wrist'].dtype, list(obs['rgb']))
k = obs['cameras']['agentview']['intrinsics']; print(k[0, 0], obs['cameras']['wrist']['camera_to_base'].shape)
c = get_cloud()
print(sorted(c), c['camera'], c['observation_id'], c['xyz'].shape[1], c['rgb'].shape[1], c['pixel_uv'].shape[1])
print(len(c['xyz']) == len(c['rgb']) == len(c['pixel_uv']), get_cloud(camera='wrist')['camera'])
g = get_eef_geometry()
print(g['frame'], g['units'], g['source'], len(g['components']))
part = g['components'][0]
print(part['name'], part['finger'], part['vertices_tcp_closed'].shape, part['faces'].tolist(), part['opening_axis_tcp'])
wait(0.05)
print(get_cloud('obs_000000')['observation_id'], get_observation('obs_000000')['observation_id'], obs['observation_id'])
for bad in (lambda: get_cloud(camera='side'), lambda: get_observation('obs_000099'), lambda: get_cloud('../x')):
    try:
        bad()
    except ValueError as e:
        print(e)
"""
    out, _ = run(h, code)
    assert out["ok"] is True, out
    assert out["details"]["stdout"].splitlines() == [
        "(48, 64, 3) uint8 ['agentview', 'wrist']",
        "60.0 (4, 4)",
        "['camera', 'observation_id', 'pixel_uv', 'rgb', 'xyz'] agentview obs_000000 3 3 2",
        "True wrist",
        "tcp metres compiled robot collision geometry 1",
        "component_0 left (8, 3) [[0, 1, 2]] [0. 1. 0.]",
        "obs_000000 obs_000000 obs_000001",
        "camera must be one of ['agentview', 'wrist'], got 'side'",
        "Unknown observation ID 'obs_000099'. Available IDs (up to 12): obs_000000, obs_000001. Omit the ID for "
        "the current snapshot.",
        "observation_id must be a snapshot ID string, or omitted for the current snapshot",
    ]


def test_look_ends_the_call_for_new_pictures(episode):
    h, s = episode()
    out, _ = run(h, "print('a')\nwait(0.1)\nlook()\nprint('b')\nwait(1)")
    assert out == {
        "ok": True,
        "reason": "completed",
        "details": {
            "stdout": "a\n",
            "actions": [
                {
                    "action": "wait",
                    "ok": True,
                    "reason": "completed",
                    "waited_seconds": 0.1,
                }
            ],
            "stopped_by": "look",
        },
    }
    assert len(s.commands) == 2
    assert run(h, "print('still here')")[0]["details"] == {"stdout": "still here\n"}


def test_a_call_ends_when_the_episode_does(episode):
    h, s = episode(success_at=25)
    out, _ = run(
        h, "kept = 1\nfor i in range(5):\n    print(i, wait(1.0)['ok'])\nprint('never')"
    )
    assert out["ok"] is True and out["reason"] == "completed"
    assert (
        out["details"]["stdout"] == "0 True\n"
        and out["details"]["stopped_by"] == "episode_ended"
    )
    assert [a["waited_seconds"] for a in out["details"]["actions"]] == [1.0, 0.25]
    assert (
        out["details"]["actions"][1]["reason"] == "task_success"
        and len(s.commands) == 25
    )
    # PRIME's session result after the end: nothing runs any more.
    assert run(h, "print('x')") == (
        {"ok": True, "reason": "task_success", "details": {}},
        [],
    )
    h, s = episode(truncated_at=5)
    out, _ = run(h, "wait(1.0)")
    assert (
        out["details"]["stopped_by"] == "episode_ended"
        and out["details"]["actions"][0]["ok"] is False
    )
    after, _ = run(h, "print('x')")
    assert after == {
        "ok": False,
        "reason": "control_step_budget",
        "details": {"error": "Python execution did not complete."},
    }


def test_an_operators_stop_ends_the_running_call(episode):
    h, s = episode()
    s.stop = True
    out, _ = run(h, "print('a')\nwait(1)\nprint('b')")
    assert (
        out["details"] == {"stdout": "a\n", "stopped_by": "episode_ended"}
        and not s.commands
    )
    s.stop = False
    assert run(h, "print(wait(0.05)['ok'])")[0]["details"]["stdout"] == "True\n"


def test_a_timeout_restarts_python_and_only_python_time_counts(episode, monkeypatch):
    monkeypatch.setitem(texts.CONFIG, "python_timeout_seconds", 1.5)
    h, s = episode()
    run(h, "kept = 5\nPath('note.txt').write_text('still here')")
    pid = h.process.pid
    out, images = run(h, "print('x')\nwhile True:\n    pass")
    assert out == {
        "ok": False,
        "reason": "python_timeout",
        "details": {
            "error": "Python execution exceeded its time limit and was stopped. Python was restarted: variables, "
            "imports and functions from earlier calls are gone; files persist."
        },
    }
    assert images == [] and h.process is None and h.status == "running"
    after, _ = run(h, "print(Path('note.txt').read_text())\nprint(kept)")
    assert after["details"] == {
        "stdout": "still here\n",
        "error": "code.py:2: NameError: name 'kept' is not defined",
    }
    assert h.process.pid != pid and h.calls == 3
    # The time the robot takes is not Python's: forty steps of a slow simulator pass.
    slow = s.step

    def step(*args):
        import time

        time.sleep(0.06)
        slow(*args)

    s.step = step
    long, _ = run(h, "print(close_gripper()['ok'], release_gripper()['ok'])")
    assert long["details"]["stdout"] == "True True\n" and long["ok"] is True


def test_a_worker_that_dies_ends_the_episode_as_an_error(episode):
    h, s = episode()
    out, _ = run(h, "import os\nprint('x', flush=True)\nos._exit(3)")
    assert out == {
        "ok": False,
        "reason": "python_worker_error",
        "details": {"error": "The Python worker stopped before returning a result."},
    }
    assert (h.status, h.reason) == ("error", "python_worker_error")
    assert run(h, "print(1)")[0] == {
        "ok": False,
        "reason": "python_worker_error",
        "details": {"error": "The Python worker stopped before returning a result."},
    }
    assert ask(h, "wait") == {"episode_ended": "python_worker_error"}


def test_show_returns_four_pictures_at_most(episode):
    h, s = episode()
    code = """
from PIL import Image
show(np.full((10, 2000, 3), 200, dtype=np.uint8))
show(Image.new('RGBA', (30, 20), (255, 0, 0, 128)))
Image.new('L', (8, 8), 77).save('mine.png')
show('mine.png')
show_image(Path('mine.png'))
for i in range(3):
    show(np.zeros((4, 4), dtype=np.uint8))
print('done')
"""
    out, images = run(h, code)
    assert out["details"] == {
        "stdout": "done\n",
        "stderr": "show(): 3 more images were not returned (limit 4 per call)\n",
    }
    from PIL import Image

    opened = [Image.open(io.BytesIO(base64.b64decode(p))) for p in images]
    assert [(i.format, i.mode, i.size) for i in opened] == [
        ("PNG", "RGB", (1024, 5)),
        ("PNG", "RGB", (30, 20)),
        ("PNG", "RGB", (8, 8)),
        ("PNG", "RGB", (8, 8)),
    ]
    assert opened[0].getpixel((3, 3)) == (200, 200, 200) and opened[2].getpixel(
        (1, 1)
    ) == (77, 77, 77)
    one, images = run(
        h, "for i in range(5):\n    show(np.zeros((4, 4), dtype=np.uint8))"
    )
    assert one["details"] == {
        "stderr": "show(): 1 more image was not returned (limit 4 per call)\n"
    }
    assert len(images) == 4
    outside, images = run(h, "show('/etc/hosts')")
    assert outside["details"]["error"] == (
        "code.py:1: ValueError: Image must be beneath the episode analysis directory"
    )
    assert images == [] and run(h, "print(1)")[1] == []
    # The host returns only pictures beneath the episode's own folder, whatever the worker names.
    assert h._shown_images(["/etc/hosts", str(h.root / "missing.png")]) == []
    gone, images = run(
        h,
        "show(np.zeros((4, 4), dtype=np.uint8))\nimport os\nos.remove('call_%04d/plot_0.png' % 5)",
    )
    assert gone["ok"] is True and images == []


def test_code_that_is_no_code_is_an_invalid_call(episode):
    h, s = episode()
    for bad in (None, 5, ["print(1)"], "x" * 100001):
        assert run(h, bad) == (
            {
                "ok": False,
                "reason": "invalid_tool_call",
                "details": {
                    "error": "code must be a Python string of at most 100000 characters"
                },
            },
            [],
        )
    assert h.calls == 0 and h.process is None
    assert run(h, "#" + "x" * 99999)[0]["ok"] is True


def test_the_worker_gets_a_bare_environment_and_ends_with_the_episode(
    episode, monkeypatch
):
    monkeypatch.setenv("SOME_API_KEY", "secret-value")
    h, s = episode()
    out, _ = run(
        h,
        "import os\nprint(sorted(os.environ))\nprint(os.getcwd() == os.environ['HOME'], sys.flags.isolated if 'sys' in dir() else __import__('sys').flags.isolated)",
    )
    names, facts = out["details"]["stdout"].splitlines()
    assert (
        "SOME_API_KEY" not in names
        and "PRIME_UID" not in names
        and "PYTHONHASHSEED" in names
    )
    assert facts == "True 1"
    process, folder = h.process, h.folder
    h.discard()
    assert process.poll() is not None and h.process is None and not folder.exists()


# ---- the worker's isolation ---------------------------------------------------------------------------------------


def test_the_worker_says_which_layers_confine_it_and_runs_without_landlock(episode):
    h, s = episode()
    code = "try:\n    open('/etc/passwd').read()\n    print('read')\nexcept OSError as e:\n    print(type(e).__name__)"
    out, _ = run(h, code)
    log = h.log_path.read_text().splitlines()
    assert (
        log[0]
        == "isolation: no uid of its own (the operator allowed an unisolated worker)"
    )
    assert log[1].startswith("isolation: Landlock (file access) is ")
    assert log[2].startswith("isolation: seccomp (no network, no new processes) is ")
    # A kernel without Landlock (every one off Linux, Linux before 5.13) leaves the layer out and still runs.
    if log[1].endswith("is on"):
        assert out["details"] == {"stdout": "PermissionError\n"}
    else:
        assert "is not available here and is left out (" in log[1]
        assert out["details"] == {"stdout": "read\n"}
    if not sys.platform.startswith("linux"):
        assert (
            log[1].endswith("left out (not Linux)")
            and "left out (seccomp filter is for Linux on x86_64)" in log[2]
        )
    # The log is the host's own file, outside the folder the worker owns.
    assert (
        h.log_path.parent == h.folder
        and h.root != h.folder
        and not (h.root / "worker.log").exists()
    )


class Ids:
    """The process's ids as os reports them, for sandbox.drop."""

    def __init__(self, monkeypatch, takes=True, comes_back=False):
        self.calls, self.uid, self.gid, self.takes, self.comes_back = (
            [],
            0,
            0,
            takes,
            comes_back,
        )
        for name in (
            "setgroups",
            "setresgid",
            "setresuid",
            "getresuid",
            "getresgid",
            "setuid",
        ):
            monkeypatch.setattr(sandbox.os, name, getattr(self, name), raising=False)

    def setgroups(self, groups):
        self.calls.append(("setgroups", groups))

    def setresgid(self, *ids):
        self.calls.append(("setresgid", ids))
        if self.takes:
            self.gid = ids[0]

    def setresuid(self, *ids):
        self.calls.append(("setresuid", ids))
        if self.takes:
            self.uid = ids[0]

    def getresuid(self):
        return (self.uid,) * 3

    def getresgid(self):
        return (self.gid,) * 3

    def setuid(self, uid):
        self.calls.append(("setuid", uid))
        if not self.comes_back:
            raise PermissionError(1, "Operation not permitted")


def test_the_worker_takes_its_uid_for_good(monkeypatch):
    ids = Ids(monkeypatch)
    sandbox.drop(61007)
    # The groups go first and the uid last: after the uid nothing else could be given up.
    assert ids.calls == [
        ("setgroups", []),
        ("setresgid", (61007, 61007, 61007)),
        ("setresuid", (61007, 61007, 61007)),
        ("setuid", 0),
    ]
    with pytest.raises(SystemExit, match="could not drop privileges"):
        sandbox.drop(61008) if Ids(monkeypatch, takes=False) else None
    with pytest.raises(SystemExit, match="privileges came back"):
        sandbox.drop(61009) if Ids(monkeypatch, comes_back=True) else None


def test_the_layers_go_on_after_the_uid_and_a_missing_one_is_left_out(monkeypatch):
    order = []
    monkeypatch.setattr(sandbox, "drop", lambda uid: order.append(("drop", uid)))
    monkeypatch.setattr(
        sandbox, "landlock", lambda read, write: order.append(("landlock", read, write))
    )
    monkeypatch.setattr(sandbox, "seccomp", lambda: order.append(("seccomp",)))
    monkeypatch.setattr(
        sandbox, "limits", lambda processes=False: order.append(("limits", processes))
    )
    assert sandbox.confine(61007, ["/usr"], "/work") == [
        "isolation: running as uid 61007",
        "isolation: Landlock (file access) is on",
        "isolation: seccomp (no network, no new processes) is on",
    ]
    assert order == [
        ("drop", 61007),
        ("landlock", ["/usr"], "/work"),
        ("seccomp",),
        ("limits", True),
    ]

    def none(*args):
        raise RuntimeError("the kernel has no Landlock")

    def broken():
        raise OSError(22, "seccomp")

    order.clear()
    monkeypatch.setattr(sandbox, "landlock", none)
    assert sandbox.confine(61007, [], "/work") == [
        "isolation: running as uid 61007",
        "isolation: Landlock (file access) is not available here and is left out (the kernel has no Landlock)",
        "isolation: seccomp (no network, no new processes) is on",
    ]
    assert order == [("drop", 61007), ("seccomp",), ("limits", True)]
    order.clear()
    monkeypatch.setattr(sandbox, "seccomp", broken)
    lines = sandbox.confine(None, [], "/work")
    assert (
        lines[0]
        == "isolation: no uid of its own (the operator allowed an unisolated worker)"
    )
    assert lines[2] == (
        "isolation: seccomp (no network, no new processes) is not available here and is left out "
        "([Errno 22] seccomp)"
    )
    assert order == [("limits", False)]

    # A uid that cannot be taken ends the worker: no layer is tried in its place.
    def refuse(uid):
        raise SystemExit("python_exec: could not drop privileges")

    order.clear()
    monkeypatch.setattr(sandbox, "drop", refuse)
    with pytest.raises(SystemExit):
        sandbox.confine(61007, [], "/work")
    assert order == []


def test_the_limits_cap_the_uids_processes_only_when_it_is_the_workers_own(monkeypatch):
    import resource

    seen = []
    monkeypatch.setattr(
        resource, "setrlimit", lambda which, pair: seen.append((which, pair))
    )
    sandbox.limits()
    assert (resource.RLIMIT_NPROC, (64, 64)) not in seen
    assert {
        (resource.RLIMIT_FSIZE, (32 * 1024**2,) * 2),
        (resource.RLIMIT_NOFILE, (128, 128)),
    } <= set(seen)
    assert (resource.RLIMIT_AS, (4 * 1024**3,) * 2) in seen and (
        resource.RLIMIT_CORE,
        (0, 0),
    ) in seen
    sandbox.limits(processes=True)
    assert seen[-1] == (resource.RLIMIT_NPROC, (64, 64))

    def refused(which, pair):
        raise ValueError("not here")

    monkeypatch.setattr(resource, "setrlimit", refused)
    sandbox.limits(processes=True)


def test_the_worker_imports_what_code_needs_before_it_gives_up_root(monkeypatch):
    from pi_embodied_services.utils import code_exec

    assert set(code_exec.PRELOAD) <= set(worker.PRELOAD)
    assert set(code_exec.PRELOAD_OPTIONAL) <= set(worker.PRELOAD_OPTIONAL)
    assert {
        "scipy.ndimage",
        "PIL.Image",
        "matplotlib.backends.backend_agg",
        "trimesh",
    } <= set(worker.PRELOAD_OPTIONAL)
    asked = []

    def load(name):
        asked.append(name)
        if name in ("trimesh", "json"):
            raise ImportError(name)

    monkeypatch.setattr(worker.importlib, "import_module", load, raising=False)
    worker.preload()
    assert asked == [*worker.PRELOAD, *worker.PRELOAD_OPTIONAL]


def test_the_worker_preloads_only_for_a_uid_and_passes_it_on(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(worker, "preload", lambda: seen.append("preload"))
    monkeypatch.setattr(worker, "sandbox_read_paths", lambda exports: ["read", exports])
    monkeypatch.setattr(
        worker,
        "confine",
        lambda uid, read, write: seen.append((uid, read, write)) or ["line"],
    )
    assert worker.isolate({"PRIME_UID": "61007"}, "exports", tmp_path) == ["line"]
    assert seen == ["preload", (61007, ["read", "exports"], str(tmp_path))]
    seen.clear()
    for environ in ({}, {"PRIME_UID": ""}):
        worker.isolate(environ, "exports", tmp_path)
    assert seen == [(None, ["read", "exports"], str(tmp_path))] * 2


def test_a_kernel_without_landlock_is_an_error_the_worker_survives(monkeypatch):
    class Libc:
        def syscall(self, number, *args):
            assert (number, args) == (444, (0, 0, 1))
            return -1

    monkeypatch.setattr(sandbox.sys, "platform", "linux")
    monkeypatch.setattr(sandbox.ctypes, "CDLL", lambda name, use_errno: Libc())
    with pytest.raises(RuntimeError, match="the kernel has no Landlock"):
        sandbox.landlock(["/usr"], "/work")
    monkeypatch.setattr(sandbox, "drop", lambda uid: None)
    monkeypatch.setattr(sandbox, "seccomp", lambda: None)
    monkeypatch.setattr(sandbox, "limits", lambda processes=False: None)
    assert sandbox.confine(61007, ["/usr"], "/work")[1] == (
        "isolation: Landlock (file access) is not available here and is left out (the kernel has no Landlock)"
    )


def test_the_host_uses_only_the_call_folder_it_made(episode, monkeypatch):
    h, s = episode()
    assert mode(h.root) == 0o700 and mode(h.folder) == 0o711
    monkeypatch.setattr(host.os, "geteuid", lambda: 4242)
    out, _ = run(h, "print(1)")
    assert (
        out["reason"] == "python_worker_error"
        and h.process is None
        and h.status == "error"
    )
    assert (
        "the call folder could not be made: call_0001: not the folder the host made"
        in h.worker_log
    )
    assert not (h.root / "call_0001" / "code.py").exists()
    # A folder already in the place of the next call's is refused as well.
    h2, _ = episode()
    (h2.root / "call_0001").mkdir()
    out, _ = run(h2, "print(1)")
    assert (
        out["reason"] == "python_worker_error"
        and "the call folder could not be made" in h2.worker_log
    )


class Owners:
    """os.chown and os.fchown, recorded: who the host hands which folder to."""

    def __init__(self, monkeypatch):
        self.seen = []
        monkeypatch.setattr(
            host.os,
            "chown",
            lambda path, uid, gid: self.seen.append((str(path), uid, gid)),
        )
        monkeypatch.setattr(host.os, "fchown", self.fchown)

    def fchown(self, fd, uid, gid):
        import os

        self.seen.append((os.fstat(fd).st_ino, sorted(os.listdir(fd)), uid, gid))


def mode(path):
    return path.stat().st_mode & 0o777


def test_the_host_hands_the_worker_its_folder_and_keeps_the_rest(tmp_path, monkeypatch):
    import os

    from pi_embodied_services.utils import code_exec

    owners = Owners(monkeypatch)
    killed = []
    kill_tree = code_exec.kill_tree
    monkeypatch.setattr(
        code_exec,
        "kill_tree",
        lambda pid, uid: (killed.append(uid), kill_tree(pid, None)),
    )
    dumpable = []
    monkeypatch.setattr(code_exec, "_prctl_dumpable_off", lambda: dumpable.append(True))
    started = []
    popen = host.subprocess.Popen

    def start(args, **kwargs):
        started.append((args, kwargs))
        return popen(args, **kwargs)

    monkeypatch.setattr(host.subprocess, "Popen", start)
    old = os.umask(0o077)
    try:
        h = host.Host(Scene(), "k", tmp_path / "episode", "task", uid=61007)
        h.observe()
    finally:
        os.umask(old)
    try:
        # The worker passes through the episode folder, owns its analysis folder, reads the exported data.
        assert owners.seen == [(str(h.root), 61007, 61007)]
        assert (mode(h.folder), mode(h.root), mode(h.exports)) == (0o711, 0o700, 0o755)
        assert (
            mode(h.exports / "eef.json")
            == mode(h.exports / "obs_000000" / "agentview.npy")
            == 0o644
        )
        assert (
            mode(h.exports / "obs_000000") == 0o755
            and mode(h.exports / "obs_000000" / "observation.json") == 0o644
        )
        out, _ = h.execute("print(1)")
        (args, kwargs), call = started[0], h.root / "call_0001"
        assert (
            kwargs["env"]["PRIME_UID"] == "61007"
            and "PRIME_SANDBOX" not in kwargs["env"]
        )
        assert (
            args[1] == "-I"
            and kwargs["start_new_session"] is True
            and dumpable == [True]
        )
        assert kwargs["stdout"].name == str(h.folder / "worker.log")
        assert (
            kwargs["env"]["MPLCONFIGDIR"] == str(h.folder / "mpl")
            and mode(h.folder / "mpl") == 0o755
        )
        assert kwargs["env"]["HOME"] == kwargs["env"]["TMPDIR"] == str(h.root)
        # The call's folder went to the worker with the code in it, before the request that starts it appeared.
        assert owners.seen[1] == (
            call.stat().st_ino,
            ["code.py", "request.tmp"],
            61007,
            61007,
        )
        assert (call / "code.py").read_text() == "print(1)" and (
            call / "request.json"
        ).exists()
        # This test's own uid cannot become another: the worker ends there, and nothing ran in its place.
        assert out == {
            "ok": False,
            "reason": "python_worker_error",
            "details": {
                "error": "The Python worker stopped before returning a result."
            },
        }
        assert (
            h.status == "error"
            and killed == [61007]
            and not (call / "result.json").exists()
        )
        assert (
            "isolation:" not in h.worker_log or "running as uid 61007" in h.worker_log
        )
    finally:
        h.close()


def attack(h, code):
    """A worker that plants ``code``'s files in its own folder and waits for the host to act on them."""
    return run(h, "import os, time\n" + code + "\ntime.sleep(20)")


def test_the_host_follows_no_link_the_worker_plants(episode, tmp_path):
    target = tmp_path / "secret.json"
    target.write_text('{"ok": true, "stdout": "the secret"}')
    target.chmod(0o600)
    spare = tmp_path / "elsewhere"
    spare.mkdir()
    refused = {
        "ok": False,
        "reason": "python_worker_error",
        "details": {"error": "The Python worker stopped before returning a result."},
    }
    for code, said in (
        (f"os.symlink({str(target)!r}, 'call_0001/result.json')", "result.json: "),
        (f"os.symlink({str(spare)!r}, 'call_0001/rpc')", "rpc: "),
        (
            "os.mkdir('call_0001/rpc')\nos.mkfifo('call_0001/rpc/00001.req')",
            "00001.req: not a regular file",
        ),
        (
            "os.mkdir('call_0001/rpc')\nopen('call_0001/rpc/00001.req', 'w').write('[1]')",
            "00001.req: not a JSON object",
        ),
        (
            "os.mkdir('call_0001/rpc')\n"
            f"os.symlink({str(spare / 'made')!r}, 'call_0001/rpc/00001.resp_tmp')\n"
            'open(\'call_0001/rpc/00001.tmp\', \'w\').write(\'{"action": "wait", "arguments": {"seconds": 0.05}}\')\n'
            "os.rename('call_0001/rpc/00001.tmp', 'call_0001/rpc/00001.req')",
            "00001.resp_tmp: ",
        ),
        (
            "open('call_0001/result.json', 'w').write('{\"stdout\": \"x\"}')",
            "result.json: no ok",
        ),
        (
            "open('call_0001/r.tmp', 'w').write('x' * (4 * 1024**2 + 1))\nos.rename('call_0001/r.tmp', 'call_0001/result.json')",
            "result.json: over 4194304 bytes",
        ),
    ):
        h, s = episode()
        began = __import__("time").monotonic()
        out, images = attack(h, code)
        # The one request the host answered before it met the planted link stays on the record.
        moved = out["details"].pop("actions", [])
        assert (out, images) == (refused, []) and len(moved) == ("resp_tmp" in code), (
            code
        )
        assert __import__("time").monotonic() - began < 15, code
        assert "the worker's files are not the protocol's: " + said in h.worker_log, (
            code,
            h.worker_log,
        )
        assert (
            h.status == "error"
            and h.process is None
            and "the secret" not in h.worker_log
        )
        assert not list(spare.iterdir())
    assert target.read_text() == '{"ok": true, "stdout": "the secret"}'


def test_the_host_returns_no_picture_through_a_link_and_takes_no_request_that_is_not_one(
    episode, tmp_path
):
    from PIL import Image

    h, s = episode()
    outside = tmp_path / "outside.png"
    Image.new("RGB", (4, 4)).save(outside)
    Image.new("RGB", (4, 4)).save(h.root / "inside.png")
    (h.root / "link.png").symlink_to(outside)
    (h.root / "notes.png").write_text("no picture")
    names = [
        str(h.root / n) for n in ("inside.png", "link.png", "notes.png", "missing.png")
    ]
    assert len(h._shown_images([*names, str(outside), 5, None])) == 1
    assert h._shown_images("inside.png") == [] and h._shown_images(None) == []
    for bad in ({"action": 5}, {"action": "wait", "arguments": [1]}, {"arguments": {}}):
        assert h.handle(bad) == {
            "rejected": "A robot request names an action and its arguments"
        }
    assert not s.commands


# ---- the env server ----------------------------------------------------------------------------------------------


class Server:
    """RLinf's LiberoEnv with a worker that answers as sim.on_worker's does (the Scene above)."""

    task_descriptions = ["pick up the bowl"]

    def __init__(self, **scene):
        self.scene, self.kwargs, self.actions, self.goal = (
            Scene(**scene),
            scene,
            [],
            None,
        )
        self.workers = [self]

    @property
    def env(self):
        return self

    @property
    def current_raw_obs(self):
        return [
            {
                "robot0_eef_pos": np.asarray(self.scene.arm.fk(self.scene.q)[0]),
                "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
                "robot0_gripper_qpos": np.array(
                    [self.scene.width / 2, -self.scene.width / 2]
                ),
            }
        ]

    def env_call(self, name, args=(), kwargs=None, target="self"):
        s = self.scene
        if name == "prime_static":
            return s.static()
        if name == "prime_state":
            return s.state()
        if name == "prime_capture":
            return s.capture()
        if name == "prime_plan":
            position, quaternion, dt, limits, budget = args
            assert dt == DT and limits == host.SPEED_LIMITS
            return s.plan(position, quaternion, budget)
        if name == "prime_reachable":
            return {"reachable": s.reachable(*args)}
        assert name == "prime_command", name
        self.goal = args
        return {
            "grip": 1.0 if args[2] else (0.0 if abs(args[1] - s.width) < 1e-9 else -1.0)
        }

    def _out(self):
        image = np.zeros((1, 4, 4, 3), dtype=np.uint8)
        done = self.scene.ended() is not None
        obs = {
            "main_images": image,
            "wrist_images": image,
            "states": np.zeros((1, 8), dtype=np.float32),
        }
        return obs, {"episode": {"success_once": np.array([done])}}

    def reset(self):
        self.scene, self.goal = Scene(**self.kwargs), None
        return self._out()

    def step(self, action):
        self.actions.append(np.asarray(action, dtype=np.float64).reshape(7).tolist())
        assert self.goal is not None, "a step without its command"
        self.scene.step(*self.goal)
        self.goal = None
        obs, info = self._out()
        no = np.zeros(1, dtype=bool)
        return obs, np.zeros(1), no, no, info

    def render_camera(self, camera_name, height, width, depth):
        return np.full((height, width, 3), 90, dtype=np.uint8)

    def close(self):
        self.closed = True


@pytest.fixture
def facade(monkeypatch):
    from pi_embodied_services.robots.libero.env_server import LiberoEnvFacade
    from pi_embodied_services.utils import code_exec

    monkeypatch.setenv(code_exec.ALLOW_UNISOLATED_ENV, "1")
    made = []

    def make(**scene):
        f = LiberoEnvFacade(
            Server(**scene),
            meta={"suite": "libero_object", "task": 0, "seed": 7},
            prime_tools=True,
        )
        f.reset()
        made.append(f)
        return f

    yield make
    for f in made:
        f._prime.close()


def test_the_env_server_serves_them_only_with_the_flag():
    import inspect

    from pi_embodied_services.robots.libero import env_server
    from pi_embodied_services.robots.libero.env_server import LiberoEnvFacade

    f = LiberoEnvFacade(Server(), meta={})
    assert (
        not [m for m in f._rpc if "prime" in m] and f.get_env_meta()["prime"] is False
    )
    assert f._has("prime") is False
    f = LiberoEnvFacade(Server(), meta={}, prime_tools=True)
    # serve() runs this before the first request: a served method the manifest does not name stops the server.
    f._manifest_ready()
    assert {"env.prime_brief", "env.prime_observe", "env.prime_exec"} <= set(f._rpc)
    assert (
        f.get_env_meta()["prime"] is True
        and f._has("prime") is True
        and f._has("eta0") is False
    )
    assert not [m for m in f._rpc if "eta0" in m]
    main = inspect.getsource(env_server.main)
    assert (
        '"--prime",\n        action="store_true"' in main
        and "prime_tools=args.prime" in main
    )


def test_the_brief_and_the_observation_move_nothing(facade):
    f = facade()
    brief = f._rpc["env.prime_brief"]()
    assert (
        list(brief) == ["system", "tools", "config"]
        and '"task": "pick up the bowl"' in brief["system"]
    )
    assert [t["function"]["name"] for t in brief["tools"]] == ["python_exec", "finish"]
    assert brief["config"]["max_turns"] == 60
    seen = f._rpc["env.prime_observe"](1, None)
    assert list(seen) == ["observation", "frames", "budget", "terminated", "truncated"]
    assert seen["observation"].startswith(
        'Current permitted observation:\n{"data": {"robot": {"tcp_pose": '
    )
    assert list(seen["frames"]) == ["agentview", "wrist"] and (
        seen["terminated"],
        seen["truncated"],
    ) == (False, False)
    assert (
        "Budget snapshot for model turn 1." in seen["budget"]
        and '"token_usage_complete": false' in seen["budget"]
    )
    assert (
        '"total_tokens": 29999000'
        in f._rpc["env.prime_observe"](turn=2, total_tokens=1000)["budget"]
    )
    assert not f._env.actions
    # The wall time counts from the reset, not from the first call.
    assert f._prime.host.started == f._prime.started < f._prime.host.deadline
    # The sensor's noise is seeded by the suite, the task and the seed.
    assert f._prime.host.measurement.depth_noise.seed == 2092146262


def test_python_exec_steps_the_env_and_gives_the_text_the_model_reads(facade):
    f = facade()
    code = f"r = move_tcp({(HOME + [0.1, 0.0, 0.0]).tolist()})\nprint(r['target_reached'], 1.23456)\nclose_gripper()\nshow(np.zeros((4, 4), dtype=np.uint8))"
    out = f._rpc["env.prime_exec"](code, tool_call=True)
    assert (
        out["name"] == "prime_exec"
        and out["steps_used"] == 48
        and "cancelled" not in out
    )
    assert len(out["transitions"]) == 48 and len(f._env.actions) == 48
    assert (out["terminated"], out["truncated"]) == (False, False)
    # The arm's part of each action is nothing (the worker sets the controller's goal); the gripper's is its command.
    assert all(a[:6] == [0.0] * 6 for a in f._env.actions)
    assert [a[6] for a in f._env.actions] == [0.0] * 8 + [1.0] * 40 and f._grip == 1.0
    result = json.loads(out["result"])
    assert list(result) == ["ok", "reason", "details"] and result["ok"] is True
    assert (
        result["details"]["stdout"] == "True 1.235\n"
    )  # shown as every number the model reads
    assert [a["action"] for a in result["details"]["actions"]] == [
        "move_tcp",
        "close_gripper",
    ]
    assert "analysis_images" not in result["details"] and len(out["images"]) == 1
    assert out["result"] == texts.display_dumps(result)
    plain = f._rpc["env.prime_exec"]("print(release_gripper()['release_state'])")
    assert (
        "transitions" not in plain
        and json.loads(plain["result"])["details"]["stdout"] == "fully_released\n"
    )
    assert f._grip == -1.0
    seen = f._rpc["env.prime_observe"](2, None)
    assert '"control_steps": 2912' in seen["budget"]


def test_python_exec_ends_with_the_episode_and_a_reset_starts_over(facade):
    f = facade(success_at=25)
    f._rpc["env.prime_exec"]("kept = 1")
    first = f._prime.host
    out = f._rpc["env.prime_exec"]("for i in range(5):\n    wait(1.0)", tool_call=True)
    result = json.loads(out["result"])
    assert (
        out["steps_used"] == 25
        and out["terminated"] is True
        and result["details"]["stopped_by"] == "episode_ended"
    )
    assert (
        out["transitions"][-1]["terminated"]
        and not out["transitions"][-2]["terminated"]
    )
    after = f._rpc["env.prime_exec"]("print(1)", tool_call=True)
    assert json.loads(after["result"]) == {
        "ok": True,
        "reason": "task_success",
        "details": {},
    }
    assert after["steps_used"] == 0 and after["transitions"] == []
    assert f._rpc["env.prime_observe"](3, None)["terminated"] is True
    folder = first.folder
    f.reset()
    assert f._prime.host is None and first.process is None and not folder.exists()
    again = json.loads(
        f._rpc["env.prime_exec"]("print('kept' in dir(), obs['observation_id'])")[
            "result"
        ]
    )
    assert (
        again["details"]["stdout"] == "False obs_000000\n"
        and f._prime.host is not first
    )
    assert '"control_steps": 3000' in f._rpc["env.prime_observe"](1, None)["budget"]


def test_the_env_s_step_horizon_ends_the_episode_and_close_ends_the_worker(facade):
    f = facade()
    f._rpc["env.prime_exec"]("kept = 1")
    f._truncated = True
    out = f._rpc["env.prime_exec"]("print(1)", tool_call=True)
    assert json.loads(out["result"]) == {
        "ok": False,
        "reason": "control_step_budget",
        "details": {"error": "Python execution did not complete."},
    }
    assert (
        out["steps_used"] == 0
        and out["truncated"] is True
        and f._prime.sim.ended() == "control_step_budget"
    )
    process, folder = f._prime.host.process, f._prime.host.folder
    assert process.poll() is None
    f.close()
    assert (
        f._env.closed is True
        and process.poll() is not None
        and not folder.exists()
        and f._prime.host is None
    )


def test_a_failure_in_the_env_worker_is_an_error_of_the_call(facade):
    f = facade()
    f._env.env_call = lambda name, **kwargs: {
        "error": "ValueError: no JOINT named robot0_joint1"
    }
    with pytest.raises(
        RuntimeError,
        match="prime_static failed in the env worker: ValueError: no JOINT",
    ):
        f._rpc["env.prime_brief"]()


def test_python_exec_needs_a_uid_of_its_own_or_the_operators_word(facade, monkeypatch):
    from pi_embodied_services.utils import code_exec

    f = facade()
    monkeypatch.delenv(code_exec.ALLOW_UNISOLATED_ENV)
    monkeypatch.setattr(code_exec, "sandbox_uid", lambda: None)
    sentence = code_exec.code_isolation_error()
    assert (
        sentence.startswith("run_code refused: ")
        and bridge.isolation_error() == sentence
    )
    with pytest.raises(RuntimeError) as refused:
        f._rpc["env.prime_exec"]("print(1)")
    assert str(refused.value) == sentence
    # Nothing was started, and what moves nothing is still served.
    assert f._prime.host is None or f._prime.host.process is None
    assert f._rpc["env.prime_observe"](1, None)["terminated"] is False
    assert f._prime.host.process is None and f._prime.host.calls == 0
    for name, value in (
        (code_exec.ALLOW_UNISOLATED_ENV, "1"),
        (code_exec.SANDBOX_UID_ENV, "none"),
    ):
        monkeypatch.setenv(name, value)
        assert bridge.isolation_error() is None
        monkeypatch.delenv(name)
    assert bridge.isolation_error() == sentence
    monkeypatch.setattr(code_exec, "sandbox_uid", lambda: 61007)
    assert bridge.isolation_error() is None


def test_the_worker_runs_under_the_servers_sandbox_uid(monkeypatch):
    from pi_embodied_services.robots.libero.env_server import LiberoEnvFacade
    from pi_embodied_services.utils import code_exec

    owners = Owners(monkeypatch)
    monkeypatch.setattr(code_exec, "sandbox_uid", lambda: 61007)
    f = LiberoEnvFacade(
        Server(),
        meta={"suite": "libero_object", "task": 0, "seed": 7},
        prime_tools=True,
    )
    f.reset()
    try:
        f._rpc["env.prime_brief"]()
        h = f._prime.host
        assert h.uid == 61007 and owners.seen == [(str(h.root), 61007, 61007)]
    finally:
        f._prime.close()
    monkeypatch.setattr(code_exec, "sandbox_uid", lambda: None)
    f.reset()
    try:
        f._rpc["env.prime_brief"]()
        assert f._prime.host.uid is None and len(owners.seen) == 1
    finally:
        f._prime.close()
