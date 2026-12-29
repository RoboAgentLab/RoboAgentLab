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
"""RUA-R1's harness on LIBERO: the texts and schemas, the servo, the batch and its receipts, perception, the worker."""

from __future__ import annotations

import base64
import hashlib
import io
import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("PIL")

from scipy.spatial.transform import Rotation  # noqa: E402

from pi_embodied_services.robots.libero.ruar1 import (  # noqa: E402
    bridge,
    geometry,
    harness,
    sim,
    texts,
)

SIZE = 64
BASE = np.array([-0.5, 0.0, 0.9])
HOME = np.array([0.0, 0.0, 1.2])
CAMERA = np.array([0.0, 0.0, 1.9])
# The grip site's axes in the world: its y axis is the jaws' slide axis, its z axis points from the wrist to the pads.
SITE = Rotation.from_euler("xyz", [180.0, 0.0, 90.0], degrees=True).as_matrix()
OBJECT = (slice(20, 30), slice(24, 44))


class Scene:
    """A kinematic arm under the native delta OSC_POSE action, a parallel gripper, and a camera looking straight down
    at a table with one box on it."""

    def __init__(
        self,
        floor=None,
        holds=None,
        solved_at=None,
        limit=None,
        stop_at=None,
        found=True,
        sam3_fails=False,
    ):
        self.xyz, self.rotation, self.q = HOME.copy(), SITE.copy(), 0.04
        self.floor, self.holds = floor, holds
        self.solved_at, self.limit, self.stop_at = solved_at, limit, stop_at
        self.found, self.sam3_fails = found, sam3_fails
        self.steps, self.actions, self.asked, self.fresh = 0, [], [], 0

    # harness.Sim
    def control(self, fresh=False):
        self.fresh += bool(fresh)
        high = np.array([0.05] * 3 + [0.5] * 3)
        return {
            "coordinate_calibration": {
                "base_xyz": BASE.copy(),
                "base_rotation": np.eye(3),
                "tcp": "grip_site",
                "table_top_xyz": np.array([0.0, 0.0, 0.9]),
            },
            "jaw_slide_axes_site": np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]),
            "xyz": self.xyz.copy(),
            "rotation": self.rotation.copy(),
            "wrist_to_site_in_site": np.array([0.0, 0.0, 0.1]),
            "control_to_world_rotation": np.eye(3),
            "input_min": -np.ones(6),
            "input_max": np.ones(6),
            "output_min": -high,
            "output_max": high,
            "gripper_qpos": [self.q, -self.q],
        }

    def capture(self, camera):
        depth = np.full((SIZE, SIZE), 1.0, dtype=np.float32)
        depth[OBJECT] = 0.95
        depth[0, :] = np.nan
        rgb = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
        rgb[OBJECT] = 200 if camera == "agentview" else 100
        return {
            "rgb": rgb,
            "depth": depth,
            "intrinsic_K": np.array(
                [[SIZE, 0, SIZE / 2], [0, SIZE, SIZE / 2], [0, 0, 1.0]]
            ),
            "extrinsic_cam2world": np.block(
                [
                    [np.diag([1.0, -1.0, -1.0]), CAMERA.reshape(3, 1)],
                    [np.zeros((1, 3)), np.ones((1, 1))],
                ]
            ),
            "depth_near": 0.01,
            "depth_far": 50.0,
        }

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        self.actions.append(action.copy())
        delta = action[:6] * np.array([0.05] * 3 + [0.5] * 3)
        self.xyz = self.xyz + delta[:3]
        if self.floor is not None:
            self.xyz[2] = max(self.xyz[2], self.floor)
        self.rotation = Rotation.from_rotvec(delta[3:]).as_matrix() @ self.rotation
        low = 0.0 if self.holds is None else self.holds / 2
        self.q = float(np.clip(self.q - 0.002 * action[6], low, 0.04))
        self.steps += 1

    def ended(self):
        if self.solved_at is not None and self.steps >= self.solved_at:
            return "terminated"
        return (
            "truncated" if self.limit is not None and self.steps >= self.limit else None
        )

    def stopped(self):
        return self.stop_at is not None and self.steps >= self.stop_at

    def segment(self, rgb, *, text_prompt, point, min_score):
        self.asked.append((text_prompt, point, min_score, int(rgb.max())))
        if self.sam3_fails:
            raise RuntimeError("the SAM3 server is away")
        if not self.found:
            return {"found": False, "reason": "no mask"}
        mask = np.zeros((SIZE, SIZE), dtype=bool)
        mask[OBJECT] = True
        return {
            "found": True,
            "score": 0.9,
            "box": [24.2, 20.0, 43.5, 30.0],
            "mask": mask,
        }


def episode(opened=True, **scene):
    """An episode after its opening was read (the coordinates block goes with the first text the model reads)."""
    s = Scene(**scene)
    e = harness.Episode(s, "pick up the bowl")
    if opened:
        e.brief()
    return e, s


def read(out):
    return json.loads(out["text"])


def world(row, col, depth):
    """Where the Scene's camera sees a pixel, in the base frame (metres)."""
    return (
        CAMERA
        + [(col - SIZE / 2) * depth / SIZE, -(row - SIZE / 2) * depth / SIZE, -depth]
        - BASE
    )


def cm(values):
    return [round(float(v) * 100, 2) for v in values]


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


# ---- the texts and the schemas ----------------------------------------------------------------------------------


def test_the_prompt_files_are_rpents_and_the_system_prompt_is_built_as_its_builder_does():
    # sha256 of RPent's robots/rl/prompts files at b732f22 (first 16 hex digits).
    files = {
        "episode.md": "d220433f9d13d218",
        "general.md": "b40e237951769217",
        "libero_general.md": "7c9387e8fc1eaafc",
        "orientation_cheatsheet.md": "f595289590bf3034",
    }
    for name, want in files.items():
        assert digest((texts._PROMPTS / name).read_text(encoding="utf-8")) == want, name
    prompt = texts.system_prompt()
    assert "0.4 cm" in prompt and "0.004 metres" not in prompt
    assert texts.system_prompt(include_jaw_mm=False) != prompt
    assert texts.system_prompt(reasoning=False) != prompt
    assert texts.system_prompt(max_actions_per_call=2) != prompt
    assert texts.USER_MESSAGE == "The task and the measured initial state follow."


def test_the_four_tools_are_published_in_centimetres_with_closed_schemas():
    tools = texts.tools()
    assert [t["function"]["name"] for t in tools] == [
        "view_env",
        "segment",
        "back_project",
        "execute_actions",
    ]
    by = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    assert all(t["type"] == "function" and t["function"]["description"] for t in tools)
    assert by["view_env"]["properties"]["camera"]["enum"] == [
        "agentview",
        "wrist",
        "all",
    ]
    assert by["view_env"]["additionalProperties"] is False
    assert "z_range_cm" in json.dumps(
        by["back_project"]
    ) and "z_range_m" not in json.dumps(by["back_project"])
    actions = by["execute_actions"]["properties"]["actions"]
    assert (actions["minItems"], actions["maxItems"]) == (1, 4)
    assert (
        texts.tools(2)[3]["function"]["parameters"]["properties"]["actions"]["maxItems"]
        == 2
    )
    published = json.dumps(tools)
    assert "centimetres" in published and "metres" not in published.replace(
        "centimetres", ""
    )


@pytest.mark.parametrize(
    "name, arguments, kind, starts",
    [
        ("wave", {}, "tool_name", "Unknown tool name: wave. No tool executed."),
        ("", {}, "tool_name", "Unknown tool name: . No tool executed."),
        (
            "view_env",
            [],
            "tool_arguments",
            "Invalid tool arguments: tool arguments must be a JSON object.",
        ),
        (
            "view_env",
            {"camera": "top"},
            "tool_arguments",
            "Invalid tool arguments: camera: 'top' is not one of ['agentview', 'wrist', 'all'].",
        ),
        (
            "view_env",
            {"x": 1},
            "tool_arguments",
            "Invalid tool arguments: view_env: Additional properties are not allowed ('x' was unexpected).",
        ),
        (
            "execute_actions",
            {},
            "tool_arguments",
            "Invalid tool arguments: execute_actions: 'actions' is a required property.",
        ),
        (
            "execute_actions",
            {"actions": []},
            "tool_arguments",
            "Invalid tool arguments: actions: [] should be non-empty.",
        ),
        (
            "segment",
            {"step": float("nan"), "prompt": "bowl"},
            "tool_arguments",
            "Invalid tool arguments: Out of range float values are not JSON compliant",
        ),
    ],
)
def test_a_call_its_schema_refuses_is_named_in_rpents_words(
    name, arguments, kind, starts
):
    found = texts.call_error(name, arguments, texts.tools())
    assert found is not None and found[0] == kind and found[1].startswith(starts), found
    assert found[1].endswith("No tool executed.")


def test_valid_calls_pass_the_schema():
    tools = texts.tools()
    for name, arguments in [
        ("view_env", {}),
        ("view_env", {"camera": "wrist"}),
        ("segment", {"prompt": "bowl"}),
        ("segment", {"point": [3, 4], "step": 0, "camera": "wrist"}),
        ("back_project", {"pixel": [3, 4], "step": 0}),
        ("back_project", {"mask_id": "m_0_agentview_1", "z_range_cm": [0, 10]}),
        ("execute_actions", {"actions": [{"action": "move_to", "xyz": [50, 0, 30]}]}),
        (
            "execute_actions",
            {
                "actions": [
                    {"action": "set_gripper", "opening": 0},
                    {"action": "move_to", "orientation_rpy": [3.14, 0, 0]},
                ],
                "observe": "all",
            },
        ),
    ]:
        assert texts.call_error(name, arguments, tools) is None, (name, arguments)


def test_lengths_cross_the_boundary_as_centimetres_and_pixels_do_not():
    native = texts.CENTIMETERS.payload(
        {
            "actions": [{"action": "move_to", "xyz": [50, 0.5, 30]}],
            "z_range_cm": [1, 2],
            "pixel": [3, 4],
        },
        to_model=False,
    )
    assert native == {
        "actions": [{"action": "move_to", "xyz": [0.5, 0.005, 0.3]}],
        "z_range_m": [0.01, 0.02],
        "pixel": [3, 4],
    }
    shown = texts.CENTIMETERS.payload(
        {
            "world_xyz": [0.5297, 0.1039, 0.05],
            "top_z_m": 0.05,
            "position_error_m": 0.0012,
            "opening": 0.5,
        }
    )
    assert shown == {
        "world_xyz": [52.97, 10.39, 5.0],
        "top_z_cm": 5.0,
        "position_error_cm": 0.12,
        "opening": 0.5,
    }


# ---- the opening ------------------------------------------------------------------------------------------------


def test_the_brief_is_the_prompt_the_tools_the_settings_and_the_measured_opening():
    e, s = episode(opened=False)
    brief = e.brief()
    assert list(brief) == [
        "system",
        "user",
        "tools",
        "config",
        "initial_observation",
        "image_cameras",
        "images",
        "done",
        "success",
        "truncated",
    ]
    assert brief["system"] == texts.system_prompt() and brief["tools"] == texts.tools()
    config = brief["config"]
    assert (
        config["max_turns"],
        config["max_tokens"],
        config["context_window"],
        config["temperature"],
        config["top_p"],
        config["top_k"],
        config["max_output_retries"],
        config["max_episode_steps"],
    ) == (100, 8192, 131072, 0.6, 0.9, 20, 1, 25000)
    assert config["compaction"] == {
        "strategy": "dynamic",
        "max_tokens": 115000,
        "keep_messages": 10,
        "keep_recent_images": 4,
        "keep_recent_thinking": 4,
        "preserve_opening_images": True,
    }
    opening = json.loads(brief["initial_observation"])
    assert list(opening) == ["task", "state", "images", "coordinates", "position_unit"]
    assert opening["task"] == "pick up the bowl" and opening["position_unit"] == "cm"
    # The grip site in the base frame, in centimetres, with the tool's axes (+x closes, +z approaches) as RPY.
    state = opening["state"]
    assert list(state) == [
        "step",
        "pose",
        "opening",
        "env_steps",
        "terminated",
        "truncated",
        "jaw_mm",
    ]
    assert state["pose"]["xyz"] == [50.0, 0.0, 30.0]
    assert np.allclose(
        geometry.matrix_from_rpy(state["pose"]["orientation_rpy"]) @ [0, 0, 1],
        [0, 0, -1],
        atol=2e-3,
    )
    assert (state["step"], state["opening"], state["env_steps"], state["jaw_mm"]) == (
        0,
        1.0,
        0,
        80.0,
    )
    assert opening["images"] == [
        {"camera": "agentview", "size": [SIZE, SIZE]},
        {"camera": "wrist", "size": [SIZE, SIZE]},
    ]
    coordinates = opening["coordinates"]
    assert coordinates["tcp"] == "grip_site" and coordinates["axes"] == {
        "x": "forward",
        "y": "robot_left",
        "z": "up",
    }
    assert coordinates["units"]["position"] == "centimetres"
    assert coordinates["table_height_above_base_cm"] == 0.0
    assert brief["image_cameras"] == ["agentview", "wrist"]
    assert [i[:4] for i in brief["images"]] == [b"\x89PNG"] * 2
    assert (brief["done"], brief["success"], brief["truncated"]) == (
        False,
        False,
        False,
    )
    # It moved nothing, measured the calibration once, and the coordinates block is not sent again.
    assert s.steps == 0 and s.fresh == 1
    assert "coordinates" not in read(e.call("view_env", {}))


# ---- execute_actions --------------------------------------------------------------------------------------------


def move(*xyz, **more):
    return {"action": "move_to", "xyz": list(xyz), **more}


def grip(opening):
    return {"action": "set_gripper", "opening": opening}


def test_a_move_is_servoed_in_bounded_steps_until_it_is_there_and_at_rest():
    e, s = episode()
    out = e.call("execute_actions", {"actions": [move(50, 10, 30)]})
    data = read(out)
    # 10 cm at 3 cm a step: four steps to arrive, one more to be seen at rest.
    assert data["status"] == "completed" and data["stop_reason"] is None
    assert data["results"] == [
        {
            "index": 0,
            "action": "move_to",
            "status": "reached",
            "env_steps": 5,
            "position_error_cm": 0.0,
            "rotation_error_rad": 0.0,
            "step": 1,
        }
    ]
    assert (data["executed_count"], data["stopped_at"]) == (1, 0)
    final = data["final_state"]
    assert final["step"] == 1 and final["pose"]["xyz"] == [50.0, 10.0, 30.0]
    assert final["env_steps"] == 5 and s.steps == 5
    assert np.allclose(s.xyz, HOME + [0, 0.1, 0])
    # The native action: the bounded step over the controller's output range, the gripper channel left alone.
    assert np.allclose(s.actions[0], [0, 0.6, 0, 0, 0, 0, 0])
    assert max(np.linalg.norm(a[:3]) for a in s.actions) <= 0.6 + 1e-9
    assert (out["done"], out["success"], out["truncated"], out["images"]) == (
        False,
        False,
        False,
        [],
    )
    assert (
        "observation" not in data
        and "coordinates" not in data
        and "position_unit" not in data
    )


def test_an_orientation_is_the_tools_fixed_axis_rpy_in_the_base_frame():
    e, s = episode()
    start = read(e.call("view_env", {}))
    data = read(
        e.call(
            "execute_actions",
            {"actions": [{"action": "move_to", "orientation_rpy": [3.142, 0, 0.5]}]},
        )
    )
    assert data["results"][0]["status"] == "reached" and start["step"] == 0
    rpy = data["final_state"]["pose"]["orientation_rpy"]
    assert np.allclose(
        geometry.matrix_from_rpy(rpy),
        geometry.matrix_from_rpy([3.142, 0, 0.5]),
        atol=2e-2,
    )
    # The position was held.
    assert np.allclose(s.xyz, HOME, atol=1e-9)


def test_a_move_that_is_held_up_stops_the_list_and_says_how_far_it_is():
    e, s = episode(floor=1.0)
    data = read(
        e.call("execute_actions", {"actions": [move(50, 0, 5), move(50, 10, 30)]})
    )
    assert data["status"] == "stopped" and data["stop_reason"] == "stalled"
    assert (data["executed_count"], data["stopped_at"]) == (1, 0)
    [item] = data["results"]
    assert (item["status"], item["reason"], item["position_error_cm"]) == (
        "partial",
        "stalled",
        5.0,
    )
    assert data["final_state"]["pose"]["xyz"] == [50.0, 0.0, 10.0]
    # Seven steps down to the floor, then fifteen without progress.
    assert item["env_steps"] == s.steps and 15 < s.steps < 30


def test_a_gripper_stopped_by_what_it_holds_does_not_stop_the_list():
    e, s = episode(holds=0.03)
    data = read(e.call("execute_actions", {"actions": [grip(0), move(50, 0, 40)]}))
    assert data["status"] == "completed" and data["executed_count"] == 2
    closed, lifted = data["results"]
    assert (closed["status"], closed["reason"]) == ("partial", "blocked")
    assert closed["opening_error"] == -0.375 and closed["opening"] == 0.375
    assert (lifted["status"], lifted["step"]) == ("reached", 2)
    assert (
        data["final_state"]["jaw_mm"] == 30.0
        and data["final_state"]["opening"] == 0.375
    )
    # Full closing effort at the endpoint, and the pose was held meanwhile.
    assert all(
        a[6] == 1.0 and np.allclose(a[:6], 0) for a in s.actions[: closed["env_steps"]]
    )


def test_the_gripper_opens_and_closes_to_a_normalized_opening():
    e, s = episode()
    data = read(e.call("execute_actions", {"actions": [grip(0)]}))
    assert data["results"][0]["status"] == "reached"
    assert data["final_state"]["opening"] == 0.0 and {a[6] for a in s.actions} == {1.0}
    closed = len(s.actions)
    data = read(e.call("execute_actions", {"actions": [grip(0.5)]}))
    [item] = data["results"]
    assert item["status"] == "reached" and abs(item["opening_error"]) <= 0.08
    # Open until inside the tolerance, then no command until it is seen at rest.
    assert [float(a[6]) for a in s.actions[closed:]] == [-1.0] * 9 + [0.0] * 3
    # A receipt's env_steps is the episode's count, as in the state.
    assert item["env_steps"] == data["final_state"]["env_steps"] == len(s.actions)
    data = read(e.call("execute_actions", {"actions": [grip(1)]}))
    assert (
        data["final_state"]["opening"] == 1.0 and data["final_state"]["jaw_mm"] == 80.0
    )
    without, _ = episode()
    without.include_jaw_mm = False
    state = without._robot_state()
    assert state["finger_gap_m"] == 0.08 and "jaw_mm" not in state


def test_observe_adds_the_pictures_of_the_new_step():
    e, _ = episode()
    out = e.call("execute_actions", {"actions": [move(50, 3, 30)], "observe": "all"})
    data = read(out)
    assert data["observation"] == {
        "step": 1,
        "camera": "all",
        "images": [
            {"camera": "agentview", "size": [SIZE, SIZE]},
            {"camera": "wrist", "size": [SIZE, SIZE]},
        ],
    }
    assert len(out["images"]) == 2
    one = e.call("execute_actions", {"actions": [move(50, 0, 30)], "observe": "wrist"})
    assert read(one)["observation"]["images"] == [
        {"camera": "wrist", "size": [SIZE, SIZE]}
    ]
    assert len(one["images"]) == 1


def test_the_task_done_ends_the_list_and_later_calls_take_no_step():
    e, s = episode(solved_at=3)
    out = e.call(
        "execute_actions", {"actions": [move(50, 20, 30), grip(0)], "observe": "all"}
    )
    data = read(out)
    assert (out["done"], out["success"], out["truncated"]) == (True, True, False)
    assert data["status"] == "stopped" and data["stop_reason"] == "terminated"
    assert data["results"][0]["reason"] == "terminated" and data["executed_count"] == 1
    assert data["final_state"]["terminated"] is True and "observation" not in data
    assert s.steps == 3 and out["images"] == []
    again = read(e.call("execute_actions", {"actions": [grip(0)]}))
    assert again["stop_reason"] == "terminated" and again["executed_count"] == 0
    assert again["stopped_at"] is None and s.steps == 3


def test_the_step_limit_ends_the_episode_as_truncated():
    e, s = episode(limit=2)
    out = e.call("execute_actions", {"actions": [move(50, 20, 30)]})
    data = read(out)
    assert (out["done"], out["success"], out["truncated"]) == (True, False, True)
    assert (
        data["stop_reason"] == "truncated" and data["final_state"]["truncated"] is True
    )
    assert s.steps == 2


def test_an_operators_stop_ends_the_call():
    e, s = episode(stop_at=2)
    with pytest.raises(harness.Stopped):
        e.call("execute_actions", {"actions": [move(50, 20, 30)]})
    assert s.steps == 2


def test_a_call_the_schema_refuses_takes_no_step():
    e, s = episode()
    out = e.call("execute_actions", {"actions": [move(50, 0, 30)] * 5})
    assert out["invalid"] == "tool_arguments" and s.steps == 0
    assert (
        out["text"].startswith("Invalid tool arguments: actions: ")
        and "is too long" in out["text"]
    )
    assert e.call("fly", {})["invalid"] == "tool_name"
    # A move with neither a position nor an orientation passes no schema branch.
    assert (
        e.call("execute_actions", {"actions": [{"action": "move_to"}]})["invalid"]
        == "tool_arguments"
    )
    assert e.latest_step == 0


# ---- perception -------------------------------------------------------------------------------------------------


def test_view_env_shows_the_latest_step():
    e, s = episode()
    out = e.call("view_env", {})
    data = read(out)
    assert data == {
        "camera": "all",
        "step": 0,
        "observation_step": 0,
        "capture_frame_version": 0,
        "coordinate_step": 0,
        "frame_version": 0,
        "historical_geometry": False,
        "images": [
            {"camera": "agentview", "size": [SIZE, SIZE]},
            {"camera": "wrist", "size": [SIZE, SIZE]},
        ],
    }
    assert len(out["images"]) == 2 and s.steps == 0
    from PIL import Image

    seen = np.asarray(Image.open(io.BytesIO(out["images"][1])))
    assert seen.shape == (SIZE, SIZE, 3) and seen[25, 30, 0] == 100
    assert read(e.call("view_env", {"camera": "wrist"}))["images"] == [
        {"camera": "wrist", "size": [SIZE, SIZE]}
    ]


def test_segment_names_a_mask_and_measures_its_surface():
    e, s = episode()
    data = read(e.call("segment", {"prompt": "the box"}))
    assert s.asked == [("the box", None, 0.2, 200)]
    assert data["mask_id"] == "m_0_agentview_1" and data["camera"] == "agentview"
    # SAM3's x0, y0, x1, y1 as an exclusive row/col box.
    assert data["box"] == [20, 24, 30, 44]
    rows, cols = np.mgrid[OBJECT]
    points = np.array([world(r, c, 0.95) for r, c in zip(rows.ravel(), cols.ravel())])
    assert data["world_xyz"] == cm(np.median(points, axis=0))
    assert data["top_z_cm"] == 5.0
    low, high = np.percentile(points, [5, 95], axis=0)
    assert data["size_xyz_cm"] == cm(high - low)
    # Longer along x (20 columns) than along y (10 rows).
    assert data["axis_yaw"] == 0.0
    assert "top_z_m" not in data and "position_unit" not in data
    by_point = read(
        e.call("segment", {"point": [25, 30], "step": 0, "camera": "wrist"})
    )
    assert by_point["mask_id"] == "m_0_wrist_2" and s.asked[-1] == (
        None,
        [25, 30],
        0.2,
        100,
    )


def test_segment_says_what_is_wrong_in_the_harnesss_words():
    # The harness's own checks, which stand behind the schema's.
    e, s = episode(found=False)
    assert (
        e.segment(prompt="x", point=[1, 2])
        .data["error"]
        .startswith(
            "Provide exactly one non-empty prompt or one point [row,col], not both."
        )
    )
    assert (
        e.segment(prompt="  ")
        .data["error"]
        .startswith("Provide a non-empty object description")
    )
    assert e.segment(point=[1, 2]).data["error"] == "point requires step"
    assert e.segment(prompt="x", camera="top").data["error"] == (
        "available cameras: ('agentview', 'wrist')"
    )
    out = read(e.call("segment", {"point": [1, 99], "step": 0}))
    assert out["error"] == "point outside the image" and out["camera"] == "agentview"
    assert (
        read(e.call("segment", {"prompt": "x", "step": 4}))["error"] == "unknown step 4"
    )
    assert s.asked == []
    missing = read(e.call("segment", {"prompt": "a cup"}))
    assert missing["code"] == "not_found" and missing["message"].startswith(
        "Try a clearer"
    )
    assert "error" not in missing
    e, s = episode(sam3_fails=True)
    failed = read(e.call("segment", {"prompt": "a cup"}))
    assert failed["error"] == "segmentation_failed: the SAM3 server is away"
    assert e.sam3_service_errors[0]["error"]["type"] == "RuntimeError"


def test_back_project_gives_base_frame_centimetres_of_a_pixel_a_box_and_a_mask():
    e, _ = episode()
    pixel = read(e.call("back_project", {"pixel": [25, 34], "step": 0}))
    assert pixel["world_xyz"] == cm(world(25, 34, 0.95))
    assert pixel["world_xyz"][2] == 5.0 and pixel["camera"] == "agentview"
    table = read(
        e.call("back_project", {"pixel": [50, 10], "step": 0, "camera": "wrist"})
    )
    assert table["world_xyz"] == cm(world(50, 10, 1.0)) and table["world_xyz"][2] == 0.0
    box = read(e.call("back_project", {"box": [20, 24, 30, 44], "step": 0}))
    rows, cols = np.mgrid[OBJECT]
    points = np.array([world(r, c, 0.95) for r, c in zip(rows.ravel(), cols.ravel())])
    assert box["world_xyz"] == cm(np.median(points, axis=0))
    mask_id = read(e.call("segment", {"prompt": "the box"}))["mask_id"]
    assert (
        read(e.call("back_project", {"mask_id": mask_id}))["world_xyz"]
        == box["world_xyz"]
    )
    # A height band in centimetres keeps only the points inside it.
    assert (
        read(e.call("back_project", {"mask_id": mask_id, "z_range_cm": [4, 6]}))[
            "world_xyz"
        ]
        == box["world_xyz"]
    )
    assert (
        read(e.call("back_project", {"mask_id": mask_id, "z_range_cm": [10, 20]}))[
            "error"
        ]
        == "insufficient depth: 0 valid points"
    )


def test_back_project_says_what_is_wrong_in_the_harnesss_words():
    e, _ = episode()
    said = lambda **a: read(e.call("back_project", a)).get("error")  # noqa: E731
    assert said(mask_id="m_0_agentview_9") == "unknown mask_id m_0_agentview_9"
    assert said(pixel=[1, 99], step=0) == "pixel outside the image"
    assert said(box=[5, 5, 70, 9], step=0) == "box outside the image or empty"
    assert said(pixel=[0, 3], step=0) == "insufficient depth: 0 valid points"
    mask_id = read(e.call("segment", {"prompt": "the box"}))["mask_id"]
    assert said(mask_id=mask_id, camera="wrist") == (
        f"mask_id {mask_id} belongs to camera 'agentview', got 'wrist'"
    )
    assert (
        said(mask_id=mask_id, step=3) == f"mask_id {mask_id} belongs to step 0, got 3"
    )
    # The harness's own checks, which stand behind the schema's.
    assert (
        e.back_project().data["error"]
        == "provide exactly one of pixel, box, or mask_id"
    )
    assert e.back_project(pixel=[1, 2], box=[1, 2, 3, 4], step=0).data["error"] == (
        "provide exactly one of pixel, box, or mask_id"
    )
    assert e.back_project(pixel=[1, 2]).data["error"] == "pixel and box require step"
    assert e.back_project(pixel=[3, 3], step=0, z_range_m=[0, 0.05]).data["error"] == (
        "z_range_m applies to box and mask"
    )
    # What the schema refuses is not run.
    assert e.call("back_project", {"pixel": [1, 2]})["invalid"] == "tool_arguments"


def test_only_the_latest_step_is_captured_and_an_earlier_view_keeps_its_geometry():
    e, _ = episode()
    e.call("execute_actions", {"actions": [move(50, 5, 30)]})
    e.call("view_env", {"camera": "agentview"})
    e.call("execute_actions", {"actions": [move(50, 0, 30)]})
    # Step 1's agentview was captured; its wrist view was not and cannot be any more.
    old = read(e.call("back_project", {"pixel": [25, 34], "step": 1}))
    assert old["historical_geometry"] is True and old["coordinate_step"] == 2
    assert old["world_xyz"] == cm(world(25, 34, 0.95))
    late = read(
        e.call("back_project", {"pixel": [25, 34], "step": 1, "camera": "wrist"})
    )
    assert (
        late["error"] == "No RGB-D capture at step 1. Use view_env on the current step."
    )
    assert read(e.call("view_env", {}))["step"] == 2
    assert (
        read(e.call("segment", {"prompt": "the box"}))["mask_id"] == "m_2_agentview_1"
    )


# ---- the worker -------------------------------------------------------------------------------------------------


def test_depth_at_the_clipping_planes_is_no_measurement():
    metric = np.array(
        [[0.0100005, 0.5, 49.9999, 50.0], [np.inf, np.nan, 0.02, 49.0]],
        dtype=np.float32,
    )
    out = sim.valid_depth(metric[..., None], 0.01, 50.0)
    assert out.dtype == np.float32 and out.shape == (2, 4)
    assert np.isnan(out).tolist() == [
        [True, False, True, True],
        [True, True, False, False],
    ]


class Model:
    """The compiled MuJoCo model's fields the worker reads, for a table arena with a Panda on a mount."""

    nbody, ngeom = 6, 4
    body_parentid = np.array([0, 0, 1, 0, 3, 4])
    geom_bodyid = np.array([1, 2, 2, 0])
    geom_contype = np.array([1, 1, 0, 1])
    geom_conaffinity = np.array([1, 0, 0, 1])
    geom_type = np.array([6, 6, 6, 0])
    geom_size = np.array(
        [[0.4, 0.4, 0.02], [0.1, 0.1, 0.05], [9.0, 9.0, 9.0], [5.0, 5.0, 0.1]]
    )
    jnt_bodyid = np.array([5, 5])
    jnt_axis = np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]])
    _names = {
        "table": 1,
        "leg": 2,
        "robot0_base": 3,
        "robot0_right_hand": 4,
        "finger": 5,
    }

    def body_name2id(self, name):
        return self._names[name]

    def joint_name2id(self, name):
        return {"finger_joint1": 0, "finger_joint2": 1}[name]

    def get_joint_qpos_addr(self, name):
        return self.joint_name2id(name)


def native(
    controller="OSC_POSE", input_type="delta", frame="world", arena="table_body"
):
    data = SimpleNamespace(
        geom_xmat=np.tile(np.eye(3).ravel(), (4, 1)),
        geom_xpos=np.array(
            [[0.0, 0.0, 0.88], [0.2, 0.0, 0.5], [0.0, 0.0, 3.0], [0.0, 0.0, 0.0]]
        ),
        body_xpos=np.array(
            [
                [0.0] * 3,
                [0, 0, 0.88],
                [0.2, 0, 0.5],
                [-0.66, 0, 0.912],
                [0.1, 0, 1.3],
                [0.1, 0, 1.2],
            ]
        ),
        body_xmat=np.tile(np.eye(3).ravel(), (6, 1)),
        site_xmat=np.array([SITE.ravel()]),
        site_xpos=np.array([[0.1, 0.0, 1.2]]),
        qpos=np.array([0.04, -0.04]),
    )
    part = SimpleNamespace(
        name=controller,
        input_type=input_type,
        input_ref_frame=frame,
        origin_ori=Rotation.from_euler("z", 90, degrees=True).as_matrix(),
        input_min=-np.ones(6),
        input_max=np.ones(6),
        output_min=-np.array([0.05] * 3 + [0.5] * 3),
        output_max=np.array([0.05] * 3 + [0.5] * 3),
    )
    robot = SimpleNamespace(
        arms=["right"],
        composite_controller=SimpleNamespace(part_controllers={"right": part}),
        eef_site_id={"right": 0},
        gripper={"right": SimpleNamespace(joints=["finger_joint1", "finger_joint2"])},
        robot_model=SimpleNamespace(
            root_body="robot0_base", eef_name={"right": "robot0_right_hand"}
        ),
    )
    body = SimpleNamespace(
        get=lambda key: {"table_body": "table", "floor_body": "leg"}[arena]
    )
    return SimpleNamespace(
        sim=SimpleNamespace(model=Model(), data=data),
        robots=[robot],
        model=SimpleNamespace(mujoco_arena=SimpleNamespace(**{arena: body})),
    )


def test_the_worker_measures_the_base_the_table_top_and_the_controller():
    scene = native()
    # The table's own collision box: its top, not the taller visual-only geom of its leg body.
    kind, top = sim.support_surface(scene)
    assert kind == "table" and np.allclose(top, [0.0, 0.0, 0.9])
    calibration = sim.calibration(scene)
    assert calibration["tcp"] == "grip_site" and np.allclose(
        calibration["base_xyz"], [-0.66, 0, 0.912]
    )
    assert np.allclose(calibration["table_top_xyz"], [0, 0, 0.9])
    control = sim.control_state(scene, calibration)
    assert np.allclose(control["xyz"], [0.1, 0, 1.2]) and np.allclose(
        control["rotation"], SITE
    )
    assert np.allclose(control["control_to_world_rotation"], np.eye(3))
    assert np.allclose(control["wrist_to_site_in_site"], [0, 0, 0.1])
    assert np.allclose(
        control["jaw_slide_axes_site"], np.array([[0, 1.0, 0], [0, -1.0, 0]]) @ SITE
    )
    assert control["gripper_qpos"] == [0.04, -0.04]
    # The harness accepts it: the mounting frame, the table at the base's height less its mount, the tool's axes.
    coordinates = geometry.Coordinates.from_control(control)
    assert np.isclose(coordinates.table_height_m, -0.012)
    axes = geometry.grasp_axes(
        control["jaw_slide_axes_site"][0], control["wrist_to_site_in_site"]
    )
    assert np.allclose(axes[:, 2], [0, 0, 1])
    # A controller frame that is not the world's is the controller's own origin.
    based = sim.control_state(native(frame="base"), calibration)
    assert np.allclose(based["control_to_world_rotation"] @ [1, 0, 0], [0, 1, 0])


def test_the_worker_refuses_another_controller_and_an_arena_without_a_support():
    with pytest.raises(ValueError, match="native delta OSC_POSE controller"):
        sim.control_state(native(controller="JOINT_POSITION"), {})
    with pytest.raises(ValueError, match="native delta OSC_POSE controller"):
        sim.control_state(native(input_type="absolute"), {})
    scene = native()
    scene.model.mujoco_arena = SimpleNamespace()
    with pytest.raises(ValueError, match="supported LIBERO support body"):
        sim.support_surface(scene)


def test_the_workers_calls_never_raise():
    env = sim.on_worker(lambda: SimpleNamespace(env=SimpleNamespace()))()
    assert "AttributeError" in env.ruar1_control()["error"]
    assert isinstance(env.ruar1_capture("agentview")["error"], str)
    scene = native()
    scene.sim.model._model = object()
    env = sim.on_worker(lambda: SimpleNamespace(env=scene))()
    first = env.ruar1_control(True)
    assert np.allclose(first["coordinate_calibration"]["table_top_xyz"], [0, 0, 0.9])
    # The calibration is measured at a reset, not at every step.
    scene.sim.data.geom_xpos[0, 2] = 5.0
    assert np.allclose(
        env.ruar1_control()["coordinate_calibration"]["table_top_xyz"], [0, 0, 0.9]
    )
    assert np.allclose(
        env.ruar1_control(True)["coordinate_calibration"]["table_top_xyz"], [0, 0, 5.02]
    )


# ---- behind the env server --------------------------------------------------------------------------------------


class Server:
    """RLinf's LiberoEnv with a worker that answers as sim.on_worker's does (the Scene above)."""

    task_descriptions = ["pick up the bowl"]

    def __init__(self, **scene):
        self.kwargs, self.scene = scene, Scene(**scene)
        self.workers = [self]

    @property
    def env(self):
        return self

    @property
    def current_raw_obs(self):
        return [
            {
                "robot0_eef_pos": self.scene.xyz.copy(),
                "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
                "robot0_gripper_qpos": np.array([self.scene.q, -self.scene.q]),
            }
        ]

    def env_call(self, name, args=(), kwargs=None, target="self"):
        if name == "ruar1_control":
            return self.scene.control(*args)
        assert name == "ruar1_capture", name
        seen = self.scene.capture(*args)
        big = lambda a: np.kron(a, np.ones((8, 8) + (1,) * (a.ndim - 2), dtype=a.dtype))  # noqa: E731
        return {**seen, "rgb": big(seen["rgb"]), "depth": big(seen["depth"])}

    def _out(self):
        image = np.zeros((1, 4, 4, 3), dtype=np.uint8)
        done = self.scene.ended() == "terminated"
        obs = {
            "main_images": image,
            "wrist_images": image,
            "states": np.zeros((1, 8), dtype=np.float32),
        }
        return obs, {"episode": {"success_once": np.array([done])}}

    def reset(self):
        self.scene = Scene(**self.kwargs)
        return self._out()

    def step(self, action):
        self.scene.step(np.asarray(action, dtype=np.float64).reshape(7))
        obs, info = self._out()
        no = np.zeros(1, dtype=bool)
        return obs, np.zeros(1), no, no, info

    def render_camera(self, camera_name, height, width, depth):
        return np.full((height, width, 3), 90, dtype=np.uint8)

    def close(self):
        self.closed = True


class Sam3:
    """The platform's SAM3 service: sam3.segment answers a PNG mask of the picture's bright pixels."""

    def __init__(self):
        self.calls = []

    def call(self, method, kwargs, timeout_s):
        from PIL import Image

        assert method == "sam3.segment"
        rgb = np.asarray(
            Image.open(io.BytesIO(base64.b64decode(kwargs["image_base64"])))
        )
        self.calls.append(
            {k: v for k, v in kwargs.items() if k != "image_base64"}
            | {"shape": rgb.shape}
        )
        if kwargs.get("text_prompt") == "a cup":
            return {"found": False, "reason": "below min_score"}
        buf = io.BytesIO()
        Image.fromarray(((rgb[..., 0] > 0) * 255).astype(np.uint8)).save(
            buf, format="PNG"
        )
        return {
            "found": True,
            "score": 0.91,
            "box": [192, 160, 352, 240],
            "mask_png_base64": base64.b64encode(buf.getvalue()).decode("ascii"),
        }


@pytest.fixture
def facade():
    from pi_embodied_services.robots.libero.env_server import LiberoEnvFacade

    def make(sam3=True, **scene):
        f = LiberoEnvFacade(
            Server(**scene),
            meta={"suite": "libero_object", "task": 0, "seed": 7},
            ruar1_tools=True,
            **({"sam3": "http://sam3.invalid"} if sam3 else {}),
        )
        f._sam3 = Sam3() if sam3 else None
        f.reset()
        return f

    return make


def test_the_env_server_serves_them_only_with_the_flag():
    import inspect

    from pi_embodied_services.robots.libero import env_server
    from pi_embodied_services.robots.libero.env_server import LiberoEnvFacade

    f = LiberoEnvFacade(Server(), meta={})
    assert (
        not [m for m in f._rpc if "ruar1" in m] and f.get_env_meta()["ruar1"] is False
    )
    assert f._has("ruar1") is False
    f = LiberoEnvFacade(Server(), meta={}, ruar1_tools=True)
    # serve() runs this before the first request: a served method the manifest does not name stops the server.
    f._manifest_ready()
    assert {"env.ruar1_brief", "env.ruar1_call"} <= set(f._rpc)
    assert (
        f.get_env_meta()["ruar1"] is True
        and f._has("ruar1") is True
        and f._has("prime") is False
    )
    assert not [m for m in f._rpc if "prime" in m or "eta0" in m]
    main = inspect.getsource(env_server.main)
    assert (
        '"--ruar1",\n        action="store_true"' in main
        and "ruar1_tools=args.ruar1" in main
    )
    assert "ruar1_sim.on_worker(" in inspect.getsource(env_server)


def test_the_brief_moves_nothing_and_is_the_same_however_often_it_is_asked(facade):
    f = facade()
    brief = f._rpc["env.ruar1_brief"]()
    assert (
        brief["system"] == texts.system_prompt() and brief["user"] == texts.USER_MESSAGE
    )
    assert '"task": "pick up the bowl"' in brief["initial_observation"]
    assert '"coordinates"' in brief["initial_observation"]
    assert brief["image_cameras"] == ["agentview", "wrist"]
    assert [base64.b64decode(i)[:4] for i in brief["images"]] == [b"\x89PNG"] * 2
    assert (brief["terminated"], brief["truncated"]) == (False, False)
    assert f._rpc["env.ruar1_brief"]() == brief
    assert f._env.scene.steps == 0
    json.dumps(brief)


def test_a_call_steps_the_env_and_returns_what_pi_records(facade):
    f = facade()
    out = f._rpc["env.ruar1_call"](
        name="execute_actions",
        arguments={"actions": [move(50, 10, 30), grip(0)]},
        tool_call=True,
    )
    data = json.loads(out["text"])
    assert data["status"] == "completed" and [r["status"] for r in data["results"]] == [
        "reached",
        "reached",
    ]
    assert out["steps_used"] == f._env.scene.steps == len(out["transitions"]) > 5
    assert (out["name"], out["done"], out["terminated"], out["truncated"]) == (
        "ruar1_call",
        False,
        False,
        False,
    )
    assert out["transitions"][0]["action"].shape == (7,) and out["images"] == []
    # The gripper command the server's other tools go on from is the last one given.
    assert f._grip == 1.0
    look = f._rpc["env.ruar1_call"](name="view_env", arguments={"camera": "wrist"})
    assert look["steps_used"] == 0 and len(look["images"]) == 1
    assert base64.b64decode(look["images"][0])[:4] == b"\x89PNG"
    bad = f._rpc["env.ruar1_call"](
        name="view_env", arguments={"camera": "top"}, tool_call=True
    )
    assert bad["invalid"] == "tool_arguments" and bad["transitions"] == []
    json.dumps({k: v for k, v in out.items() if k != "transitions"})


def test_the_task_done_is_the_servers_latch_and_a_reset_starts_a_new_episode(facade):
    f = facade(solved_at=3)
    out = f._rpc["env.ruar1_call"](
        name="execute_actions", arguments={"actions": [move(50, 20, 30)]}
    )
    assert (out["done"], out["success"], out["terminated"]) == (True, True, True)
    assert json.loads(out["text"])["stop_reason"] == "terminated"
    assert f._rpc["env.ruar1_brief"]()["terminated"] is True
    first = f._ruar1.harness
    f.reset()
    assert f._ruar1.harness is None
    brief = f._rpc["env.ruar1_brief"]()
    assert f._ruar1.harness is not first and brief["terminated"] is False
    assert (
        '"coordinates"' in brief["initial_observation"]
        and '"step": 0' in brief["initial_observation"]
    )


def test_segment_asks_the_platforms_sam3_service(facade):
    f = facade()
    out = f._rpc["env.ruar1_call"](name="segment", arguments={"prompt": "the box"})
    data = json.loads(out["text"])
    assert f._sam3.calls == [
        {"text_prompt": "the box", "min_score": 0.2, "shape": (512, 512, 3)}
    ]
    assert data["mask_id"] == "m_0_agentview_1" and data["box"] == [160, 192, 240, 352]
    assert data["top_z_cm"] == 5.0
    by_point = f._rpc["env.ruar1_call"](
        name="segment", arguments={"point": [200, 250], "step": 0}
    )
    assert f._sam3.calls[-1] == {
        "point": [200, 250],
        "min_score": 0.2,
        "shape": (512, 512, 3),
    }
    assert json.loads(by_point["text"])["mask_id"] == "m_0_agentview_2"
    assert (
        json.loads(
            f._rpc["env.ruar1_call"](name="segment", arguments={"prompt": "a cup"})[
                "text"
            ]
        )["code"]
        == "not_found"
    )
    there = json.loads(
        f._rpc["env.ruar1_call"](
            name="back_project", arguments={"mask_id": "m_0_agentview_1"}
        )["text"]
    )
    assert there["world_xyz"][2] == 5.0


def test_without_a_sam3_service_segment_says_so_and_the_other_tools_work(facade):
    f = facade(sam3=False)
    out = json.loads(
        f._rpc["env.ruar1_call"](name="segment", arguments={"prompt": "the box"})[
            "text"
        ]
    )
    assert out["error"].startswith("segmentation_failed: segment needs a SAM3 server")
    assert "world_xyz" in json.loads(
        f._rpc["env.ruar1_call"](
            name="back_project", arguments={"pixel": [200, 250], "step": 0}
        )["text"]
    )


def test_a_worker_that_cannot_measure_is_the_calls_error(facade):
    f = facade()
    f._env.env_call = lambda name, args=(), kwargs=None, target="self": {
        "error": "ValueError: no arena"
    }
    with pytest.raises(
        RuntimeError,
        match="ruar1_control failed in the env worker: ValueError: no arena",
    ):
        f._rpc["env.ruar1_brief"]()
    assert bridge.FacadeSim(f).ended() is None
