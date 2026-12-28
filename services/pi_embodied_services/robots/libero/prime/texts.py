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

"""Every text a PRIME model reads on LIBERO, written as PRIME's own runtime writes it.

Ported from github.com/UMass-Embodied-AGI/PRIME @3fe253a9 (Copyright the PRIME authors, Apache License, Version 2.0):
agent_runtime/system_prompt.md, tools/interface.md, tools/prompts.py, history.py, prompt.py, protocol.py (the display
rounding), feedback.py, model_state.py, session.py (the sensor sentences), embodiments.py and benchmark_envs/libero.py
(the robot's description and briefing), and configs/eval/libero.json (:data:`CONFIG`). Modified by pi-embodied: one
module, for the one configuration PRIME evaluates LIBERO with (one arm, depth on, check_reachable on, no move_tcp
speed argument), so the options' other branches (several arms, no depth, speed) are left out.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Mapping

# configs/eval/libero.json, the fields that reach a text or a limit.
CONFIG: dict[str, Any] = {
    "embodiment": "libero_panda",
    "observation_cameras": ["agentview", "wrist"],
    "image_size": [512, 512],
    "environment_briefing": {
        "coordinate_frame": "Robot-base coordinates, right-handed and in metres. In this fixed-base setup +z is "
        "upward, +x points from the base toward the table, and +y is the other horizontal base axis."
    },
    "image_history_limit": 3,
    "history_window_tokens": 224000,
    "python_timeout_seconds": 60,
    "stdout_limit_chars": 8000,
    "max_control_steps": 3000,
    "max_tool_control_steps": 300,
    "max_turns": 60,
    "max_total_tokens": 30000000,
    "max_wall_time_seconds": 43200,
    "model": {
        "temperature": 0.2,
        "max_tokens": 8192,
        "extra_body": {
            "chat_template_kwargs": {
                "enable_thinking": True,
                "preserve_thinking": True,
                "reasoning_effort": "low",
            }
        },
        "thinking_token_budget": 4096,
    },
    "depth_noise": {
        "baseline_m": 0.095,
        "disparity_step_px": 0.03125,
        "filter_size": 3,
        "inlier_threshold_range": [0.01, 0.05],
        "match_prob_range": [0.4, 0.6],
        "min_depth_m": 0.34,
        "max_depth_m": 10.0,
        "working_downsample": 4,
    },
    "sensor_briefing": "The depth cameras are Intel RealSense D455 stereo depth cameras: the depth images, and the "
    "point clouds built from them, are noisy real-sensor measurements, not ground truth.",
    "depth_edge_filter": {"window_px": 3, "relative_jump": 0.02},
    "task_notes": [
        "Decide how to grasp an object from its geometry; do not assume that the object's centre is the place to "
        "grasp it."
    ],
    "robot_mask_dilation_px": 2,
}
MAX_REACHABILITY_POSES = 64
MAX_CODE_CHARS = 100000

SYSTEM_PROMPT = "Complete the task through the provided tools using current observations and tool results; do not assume hidden object poses or contacts.\nOne model generation, including thinking, is one turn. Tools execute synchronously after a complete call is parsed and validated. Issue at most one robot-control call per turn and use its result before adapting the plan.\nEach turn supplies current robot state, camera RGB, and any tool analysis images in a separate user message. Tool results do not embed another observation. Use the robot briefing for state conventions.\nremaining_budget counts the current generation as an allocated turn. Wall time includes generation, analysis, and execution; simulation time counts physics only. total_tokens counts cumulative reported input and output; null means its remainder is unknown because usage is incomplete. Execution may stop when the episode ends or a budget is exhausted.\nTool completion does not certify task success. Use the task requirements, current evidence, and an evaluator result when available.\nPast thinking is omitted; visible responses and tool results are retained subject to the history policy.\nDisplayed numbers use at most three decimal places, so a displayed zero may be a small nonzero value. Calculations and control retain full precision. Report prose numbers to at most three decimals; use stored values for calculations and execution.\n"

INTERFACE = 'python_exec runs Python in one persistent namespace for the whole episode. It is the only way to act: robot functions called in your code execute immediately in the simulator, in order, while the code runs. The simulator is paused while you generate.\n\nRobot functions (robot-base metres, xyz Euler degrees):\n- move_tcp(position, rpy_deg=None, quaternion_wxyz=None): move the TCP to an absolute pose. Omit both orientations to keep the measured orientation at call start; [0,0,0] is an explicit orientation, not a keep-current placeholder. The motion follows a straight position reference without scene obstacle avoidance.{{MOVE_TCP_SPEED}}\n- close_gripper(): close and keep closing through later moves. release_gripper(): open fully. set_gripper(width): set a total opening in metres.\n- wait(seconds=1.0): hold the current commands while time advances.\n- look(): end this call immediately. The next turn shows the current camera images.{{REACHABILITY}}{{ARMS}}\nEach robot function returns a dict: action, ok, reason, and action-specific fields (move_tcp: target_reached, plus tcp_position_error and tcp_rotation_error_radians when not reached; grippers: measured_gripper_width_m and a gripper state; wait: waited_seconds). Check these values in code before continuing; ok=true does not certify a grasp, placement or task success.\ntcp_position_error is the requested minus the measured TCP position in robot-base metres; tcp_rotation_error_radians is the angle between the requested and measured orientation. The measured pose is where the arm actually stopped (its start pose if no motion executed); the errors say nothing about reachability and are not a nearest reachable pose.\nGripper states compare the measured opening when the action ended with its target. close_gripper: closure_state is empty_closed (at most 1 mm above the configured closed width) or not_fully_closed (a larger opening: an object, another obstruction, or still closing). release_gripper: release_state, and set_gripper: set_state, are fully_released / fully_set when within 1 mm of the full opening / requested width, otherwise not_fully_released / not_fully_set (still moving or blocked). No gripper state is evidence of contact or of a grasp. To confirm a grasp, close_gripper, lift a little, then check robot["gripper_width"] stays above empty closure and the object\'s points moved up with the TCP. Invalid arguments raise ValueError and execute nothing. If the episode ends during an action (task success, failure or an exhausted budget), the call stops there.\nThe tool result lists every robot action of the call under actions, and stopped_by when the call ended early (look or episode_ended).\n\nData access. All records are dicts: use ["field"], not attribute access. obs and robot=obs["robot"] are the current snapshot and refresh after every robot action. get_observation() returns the current snapshot; get_observation(id) a specified one. {{OBSERVATION_FIELDS}} robot["tcp_pose"] is {"position":[x,y,z],"rpy_deg":[roll,pitch,yaw]} or None; robot["gripper_width"] is the measured total opening in metres, or None.\n{{CLOUD}} {{BACKEND_OBSERVATION_BRIEFING}}\nVariables holding old data do not refresh; read obs, robot or get_cloud() again after acting. Explicit historical IDs keep their recorded data.\nBackend-dependent robot fields can include tcp_axes_base, finger_position, finger_collision_geometry and finger_collision_z_range_base; inspect which are available. robot["tcp_axes_base"] is a dict of TCP-local x/y/z unit vectors in base axes, e.g. robot["tcp_axes_base"]["z"].\nget_eef_geometry() returns a dict with TCP-local collision components. The zero-displacement representation contains: name, vertices_tcp_closed (Nx3), faces (Mx3), finger (left/right/None), opening_axis_tcp (3), and source. When measured robot["finger_position"] is available, translate each finger\'s zero-displacement vertices along opening_axis_tcp by that displacement. No extra collision margin is included.\nshow(figure_or_image_or_path) returns an image with the next observation (at most four per call); print values for textual results. NumPy, SciPy, Matplotlib (headless) and trimesh are available; np is preimported. Open3D is not available.\nEach call may spend {{TIMEOUT}} seconds on Python computation (time spent executing robot actions is not counted), capped by the episode wall time, with a 4 GiB address-space limit. No network, credentials or backend-private state; file access is sandboxed. Variables and files persist for the episode. A call that exceeds the limit is stopped and Python is restarted: variables, imports and functions from earlier calls are lost, files are kept, and the episode continues.\nFeedback retains nonempty stdout/stderr (stdout up to {{STDOUT_LIMIT}} characters) and true truncation flags. Exceptions include the user-code line, type and message.\n'

PYTHON_DESCRIPTION = (
    "Run Python in the persistent episode namespace. Robot functions called in the code "
    "execute in the simulator while it runs."
)
FINISH_DESCRIPTION = "End the episode with an explanation."
FINISH_REASON_DESCRIPTION = (
    "Why you are stopping. Environment evaluation determines actual task success."
)

GRIPPER_FEEDBACK = (
    "Gripper calls always return measured_gripper_width_m, including errors; null means "
    "unavailable. Failed calls have no action state. An action state only compares the "
    "measured opening when the call ended with its target; a not_fully_* state means it "
    "missed (still moving or blocked) and is not evidence of contact. Width feedback alone "
    "does not certify contact, pickup, support, or release."
)

WORKFLOW = (
    "Use the latest observation and tool results; replace contradicted beliefs and mark "
    "unknowns. Claim completion only "
    "when action history and current observations support every task requirement. Placement "
    "requires evidence of release, support at the required destination, and robot separation;"
    " proximity or an intended action is insufficient."
    " Act through python_exec: inspect data, compute, and call robot functions in code, checking each "
    "returned result before relying on it. Camera images arrive only between turns; call look() to end a "
    "call early when you need to see the scene."
    " When the task is complete, call finish."
)

_CAMERA_OBSERVATION_FIELDS = (
    'Fields include robot, rgb (camera -> uint8 HxWx3), cameras (camera -> {"intrinsics": '
    '3x3 float numpy array in pixels, "camera_to_base": 4x4 float numpy array}), observation_id and control_step.'
)
_CAMERA_CLOUD = (
    "get_cloud(observation_id=None, camera=None) returns the points one camera measured in a snapshot: "
    'get_cloud() the current snapshot, get_cloud(id) a specified one, and get_cloud(camera="...") '
    'chooses the camera, one of the obs["rgb"] keys (default "{camera}"). The dict has xyz (Nx3, '
    "robot-base metres), rgb (Nx3 uint8), pixel_uv (Nx2 int: the column u and row v of the pixel each "
    'point comes from in obs["rgb"][camera]), camera (the camera\'s name) and observation_id. Points are '
    "the visible surfaces that camera measured, about 1 mm apart; pixels with no valid depth or showing "
    "the robot have no point. To find the 3D points of something seen in an image, select its pixels in "
    "that camera's image and keep the points whose pixel_uv falls on them."
)


# code.reachability_api only: check_reachable(), after look() in the robot function list.
_REACHABILITY = (
    "\n- check_reachable(poses{arm}): whether move_tcp would find a motion to each pose from the current "
    "robot state{arms}, for a list of at most {limit} poses given as move_tcp takes them "
    '({{"position": [x,y,z], "rpy_deg": [roll,pitch,yaw]}} dicts, the form of robot["tcp_pose"], or '
    "[position, rpy_deg] pairs). It runs move_tcp's own planner (inverse kinematics, joint limits, "
    'self-collision and the path to the pose) and returns one {{"reachable": true}} or '
    '{{"reachable": false}} per pose, in order. true means move_tcp called now with that pose finds a path '
    "to it; the motion can still be stopped by contact with objects, which the planner does not model, or "
    "by the episode running out of control steps. It does not move the robot or use control steps: use it "
    "to choose feasible grasp and approach poses before moving. One call checks all its poses together: "
    "pass every candidate in one list rather than calling it once per pose, which is much slower."
)


def interface_briefing(observation_briefing: str) -> str:
    """interface.md with LIBERO's options filled in: a cloud of the first camera, check_reachable, one arm."""
    reachability = _REACHABILITY.format(limit=MAX_REACHABILITY_POSES, arm="", arms="")
    cloud = _CAMERA_CLOUD.replace("{camera}", CONFIG["observation_cameras"][0])
    return (
        INTERFACE.replace("{{MOVE_TCP_SPEED}}", "")
        .replace("{{REACHABILITY}}", reachability)
        .replace("{{ARMS}}", "")
        .replace("{{OBSERVATION_FIELDS}}", _CAMERA_OBSERVATION_FIELDS)
        .replace("{{CLOUD}}", cloud)
        .replace("{{BACKEND_OBSERVATION_BRIEFING}}", observation_briefing)
        .replace("{{TIMEOUT}}", f"{CONFIG['python_timeout_seconds']:g}")
        .replace("{{STDOUT_LIMIT}}", str(CONFIG["stdout_limit_chars"]))
    )


# history.py: appended to the system prompt, and what the runner tells the model about its own replies.
TRUNCATION_RULE = (
    "When a response reaches its per-turn generation-token limit, the returned "
    "visible text is retained in conversation history; thinking is omitted. A host user message identifies "
    "the truncated turn; no tool calls from that turn are executed. Continue "
    "using the retained visible text and tool results, and finish a complete next output within the "
    "new turn budget. Truncation does not end the episode."
)

# session.py: what the point cloud's briefing says about the simulated sensor error.
OBSERVATION_BRIEFING = "The host removes robot pixels using simulator robot-only segmentation. Unknown space is not certified free."
DEPTH_NOISE_BRIEFING = (
    " Depth and point clouds are noisy, as from a real RGB-D camera: expect per-point "
    "depth error, missing points and dropouts along object edges."
)
STEREO_MIN_DEPTH_BRIEFING = (
    " Surfaces closer than {min_depth_m:.2f} m to a camera have no depth: they are missing "
    "from its point cloud, including the gripper fingers in the wrist camera."
)
DEPTH_EDGE_FILTER_BRIEFING = (
    " Before the point cloud is built, depth pixels at depth discontinuities (object edges, where a stereo sensor "
    "gives points floating between an object and the background) are removed: object outlines in the cloud are "
    "slightly eroded, and thin or small parts can be missing."
)


def observation_briefing() -> str:
    return (
        OBSERVATION_BRIEFING
        + DEPTH_NOISE_BRIEFING
        + STEREO_MIN_DEPTH_BRIEFING.format(
            min_depth_m=CONFIG["depth_noise"]["min_depth_m"]
        )
        + DEPTH_EDGE_FILTER_BRIEFING
    )


# embodiments.py FrankaAdapter and benchmark_envs/libero.py LiberoFrankaAdapter._briefing.
ROBOT_DESCRIPTION = "Franka Panda: seven arm joints in radians; gripper_width is total parallel-finger opening in metres (0 to 0.08)."
_ROBOT_BRIEFING = {
    "tcp": (
        "TCP poses refer to the gripper's grip site between the fingertip pads, not the flange. Its hand-frame "
        "offset is {offset} m with the hand orientation; the host already includes this "
        "offset in poses and IK. Do not apply it again."
    ),
    "coordinates": (
        "Public positions are absolute robot-base XYZ in metres. The base frame is fixed "
        "to link0. Observation tcp_pose contains position=[x,y,z] and "
        "rpy_deg=[roll,pitch,yaw], using xyz Euler angles in degrees; Python snapshot "
        'robot["tcp_pose"] uses the same dict format and convention. Arm joint angles '
        "are radians."
    ),
    "tcp_axes": (
        "TCP-local +z points toward the fingertips; the fingers open along local +/-y. "
        "Base-frame directions depend on the current pose."
    ),
    "gripper": (
        "gripper_width is measured total opening: 0 m closed, 0.08 m fully open. It is "
        "the sum of the finger displacements, not an exact collision-surface gap. Normal "
        "closure maintains bounded closing force with velocity feedback; explicit width "
        "commands restore position control. Gripper commands persist through arm moves "
        "and waits."
    ),
    "finger_geometry": (
        "The TCP is near the pads, not the lowest finger collision point. Finger geometry"
        " alone does not certify whole-arm clearance."
    ),
    "wrist_observation": (
        "The wrist camera moves with the hand. Image center is a visual reference, not "
        "the TCP projection or an alignment target. Judge alignment using the actual "
        "fingers/contact region in both views. Image directions are not base-axis "
        "directions, and their relationship changes with hand pose."
    ),
}


def robot_briefing(hand_to_tcp: list[float]) -> dict[str, str]:
    """``hand_to_tcp``: the TCP's offset in the hand's frame, metres (rounded to 4 places as PRIME's text has it)."""
    offset = [round(float(v), 4) for v in hand_to_tcp]
    return {**_ROBOT_BRIEFING, "tcp": _ROBOT_BRIEFING["tcp"].format(offset=offset)}


def environment_briefing(surface_kind: str, surface_z: float) -> dict[str, str]:
    """benchmark_envs/factory.py create_libero: the frame, where the objects rest, and the depth sensor."""
    return {
        **CONFIG["environment_briefing"],
        "table_surface": f"For this task the {surface_kind} the objects rest on is the horizontal plane "
        f"z={surface_z:.3f} in robot-base coordinates.",
        "depth_sensor": CONFIG["sensor_briefing"],
    }


# protocol.py: what the model reads shows floats with at most three decimals.
_DISPLAY_NUMBER = re.compile(
    r"(?<![\w./])[-+]?(?:\d+\.\d+(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+)(?![\w./])"
)


def jsonable(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return jsonable(value.tolist())
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Protocol numbers must be finite")
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")


def display_text(text: str) -> str:
    """Shorten standalone floating-point literals in ``text``, leaving IDs, paths and data URLs intact."""
    if text.startswith(("data:", "http://", "https://")):
        return text

    def replace(match):
        number = float(match.group())
        if not math.isfinite(number):
            return match.group()
        value = f"{number:.3f}".rstrip("0").rstrip(".")
        return "0" if value in ("-0", "+0") else value

    return _DISPLAY_NUMBER.sub(replace, text)


def display_value(value: Any) -> Any:
    value = jsonable(value)
    if isinstance(value, dict):
        return {key: display_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [display_value(item) for item in value]
    if isinstance(value, float):
        rounded = round(value, 3)
        return 0.0 if rounded == 0 else rounded
    if isinstance(value, str):
        return display_text(value)
    return value


def display_dumps(value: Any) -> str:
    return json.dumps(display_value(value), ensure_ascii=False, allow_nan=False)


def system_prompt(
    task: str,
    hand_to_tcp: list[float],
    surface_kind: str,
    surface_z: float,
    control_dt: float,
) -> str:
    """prompt.py build_prompt: the rules, then one JSON object with the task and every briefing."""
    if not isinstance(task, str) or not task.strip():
        raise ValueError("A nonempty task instruction is required")
    cameras = CONFIG["observation_cameras"]
    height, width = CONFIG["image_size"]
    prompt = (
        SYSTEM_PROMPT
        + "\n\n"
        + TRUNCATION_RULE
        + "\n\n"
        + display_dumps(
            {
                "task": task,
                "task_notes": list(CONFIG["task_notes"]),
                "embodiment": CONFIG["embodiment"],
                "interface": "tcp_pose",
                "toolset": "code",
                "observation_mode": "rgb",
                "observation_cameras": cameras,
                "observation_image_dimensions": {
                    name: {"width": width, "height": height} for name in cameras
                },
                "robot_description": ROBOT_DESCRIPTION,
                "robot_briefing": robot_briefing(hand_to_tcp),
                "environment_briefing": environment_briefing(surface_kind, surface_z),
                "tool_briefings": {
                    "common": {"gripper_feedback": GRIPPER_FEEDBACK},
                    "per_tool": {
                        "python_exec": {
                            "briefing": interface_briefing(observation_briefing())
                        }
                    },
                    "workflow": WORKFLOW,
                },
                "control_dt_seconds": control_dt,
                "max_control_steps": CONFIG["max_control_steps"],
                "max_tool_control_steps": CONFIG["max_tool_control_steps"],
            }
        )
    )
    return display_text(prompt)


def tool_schemas() -> list[dict]:
    """tools/python_exec.py PythonExecTool.schemas."""

    def schema(properties, required):
        return {
            "type": "object",
            "properties": properties,
            "required": list(required),
            "additionalProperties": False,
        }

    return [
        {
            "type": "function",
            "function": {
                "name": "python_exec",
                "description": PYTHON_DESCRIPTION,
                "parameters": schema({"code": {"type": "string"}}, ("code",)),
            },
        },
        {
            "type": "function",
            "function": {
                "name": "finish",
                "description": FINISH_DESCRIPTION,
                "parameters": schema(
                    {
                        "reason": {
                            "type": "string",
                            "description": FINISH_REASON_DESCRIPTION,
                        }
                    },
                    ("reason",),
                ),
            },
        },
    ]


def model_config() -> dict:
    """What the planner needs of the config: the request's settings, the turn budget and the history policy."""
    model = CONFIG["model"]
    return {
        "max_turns": CONFIG["max_turns"],
        "max_tokens": model["max_tokens"],
        "temperature": model["temperature"],
        "thinking_token_budget": model["thinking_token_budget"],
        "extra_body": json.loads(json.dumps(model["extra_body"])),
        "image_history_limit": CONFIG["image_history_limit"],
        "history_window_tokens": CONFIG["history_window_tokens"],
        "max_total_tokens": CONFIG["max_total_tokens"],
    }


# model_state.py
def minimal_robot_state(robot: Mapping[str, Any]) -> dict:
    """The robot state a turn's observation shows: the TCP pose as position and xyz Euler degrees, the opening."""
    pose = robot.get("tcp_pose")
    tcp = None
    if pose is not None:
        if isinstance(pose, dict):
            tcp = {"position": list(pose["position"]), "rpy_deg": list(pose["rpy_deg"])}
        else:
            if robot.get("tcp_rpy_deg") is not None:
                angles = list(robot["tcp_rpy_deg"])
            elif len(pose) == 6 and robot.get("tcp_pose_format") == "xyz_rpy_deg":
                angles = list(pose[3:])
            else:
                raise ValueError(
                    "TCP pose must carry tcp_rpy_deg or be labelled xyz_rpy_deg"
                )
            tcp = {"position": list(pose[:3]), "rpy_deg": angles}
    width = robot.get(
        "gripper_width", robot.get("joint_position", {}).get("gripper_width")
    )
    return {"tcp_pose": tcp, "gripper_width": width}


def target_rpy_deg(robot: Mapping[str, Any], requested):
    """An omitted target orientation is the measured one, never zeros."""
    if requested is not None:
        return requested
    pose = minimal_robot_state(robot)["tcp_pose"]
    if pose is None:
        raise ValueError(
            "Current TCP orientation is unavailable; provide rpy_deg explicitly"
        )
    return pose["rpy_deg"]


def observation_text(robot: Mapping[str, Any]) -> str:
    """runner.py observation_message's text for one arm (protocol.py Observation.text)."""
    return "Current permitted observation:\n" + display_dumps(
        {"data": {"robot": minimal_robot_state(robot)}}
    )


def budget_text(turn: int, remaining: Mapping[str, Any]) -> str:
    """runner.py budget_message's content."""
    return (
        f"Budget snapshot for model turn {turn}. Historical snapshots describe past budgets; "
        "only the latest snapshot is current.\n"
        "Current remaining_budget:\n" + display_dumps(remaining)
    )


# protocol.py: execution counters stay in the logs; the model sees outcomes, not step counts or rewards.
_HIDDEN_KEYS = {
    "reward",
    "reward_total",
    "path_steps",
    "executed_path_steps",
    "settling_steps",
}


def without_execution_counters(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: without_execution_counters(item)
            for key, item in value.items()
            if key not in _HIDDEN_KEYS and "control_step" not in key
        }
    if isinstance(value, list):
        return [without_execution_counters(item) for item in value]
    return value


# feedback.py
def python_feedback(ok: bool, reason: str, details: Mapping[str, Any]) -> dict:
    """What the model reads of a python_exec call (analysis_images still in it: the caller takes them out)."""
    details = without_execution_counters(jsonable(details))
    shown: dict[str, Any] = {}
    # After a worker or host failure stderr holds internal logs, not the model code's output.
    if reason in ("completed", "python_error"):
        for stream in ("stdout", "stderr"):
            if details.get(stream):
                shown[stream] = details[stream]
            flag = stream + "_truncated"
            if details.get(flag):
                shown[flag] = True
    if not ok:
        messages = {
            "python_timeout": (
                "Python execution exceeded its time limit and was stopped. Python was restarted: "
                "variables, imports and functions from earlier calls are gone; files persist."
            ),
            "python_worker_error": "The Python worker stopped before returning a result.",
            "tool_runtime_error": "An internal error interrupted Python execution.",
        }
        if reason in ("python_error", "invalid_tool_call"):
            shown["error"] = details.get(
                "error",
                "Python execution failed."
                if reason == "python_error"
                else "Invalid Python execution parameters.",
            )
        else:
            shown["error"] = messages.get(reason, "Python execution did not complete.")
    for key in ("actions", "stopped_by"):
        if details.get(key):
            shown[key] = details[key]
    if details.get("analysis_images"):
        shown["analysis_images"] = details["analysis_images"]
    return {"ok": ok, "reason": reason, "details": shown}


def wait_feedback(
    ok: bool, reason: str, details: Mapping[str, Any], arguments: Mapping[str, Any]
) -> dict:
    details = without_execution_counters(jsonable(details))
    seconds = details.get("parameters", {}).get("seconds", arguments.get("seconds"))
    shown: dict[str, Any] = {
        "parameters": {"seconds": seconds} if seconds is not None else {},
        "waited_seconds": details.get(
            "waited_seconds", 0 if reason == "invalid_tool_call" else None
        ),
    }
    if not ok:
        messages = {
            "wall_time_budget": "Waiting ended because the episode wall-time budget was exhausted.",
            "control_step_budget": "Waiting ended because the environment execution budget was exhausted.",
            "task_terminated": "The environment terminated before waiting completed.",
            "tool_runtime_error": "An internal error interrupted waiting.",
        }
        shown["error"] = (
            details.get("error", "Invalid wait parameters.")
            if reason == "invalid_tool_call"
            else messages.get(reason, "Waiting did not complete.")
        )
    return {"ok": ok, "reason": reason, "details": shown}


#: How far from its target an opening may end and still count as set or released (metres).
OPENING_TOLERANCE = 0.004


def gripper_feedback(
    ok: bool, reason: str, details: Mapping[str, Any], action: str, width
) -> dict:
    """``width``: the opening measured when the action ended."""
    valid = (
        not isinstance(width, bool)
        and isinstance(width, (int, float))
        and math.isfinite(width)
        and width >= 0
    )
    shown: dict[str, Any] = {"measured_gripper_width_m": width if valid else None}
    if "gripper_control_mode" in details:
        shown["gripper_control_mode"] = details["gripper_control_mode"]
    if "error" in details:
        shown["error"] = details["error"]
    if ok and valid:
        if action == "close_gripper":
            closed = details.get("closed_gripper_width_m", 0.0)
            shown.update(
                closure_state="empty_closed"
                if width <= closed + 0.001
                else "not_fully_closed",
                measured_gripper_width_m=width,
            )
        else:
            target = details.get("target_gripper_width_m")
            if (
                isinstance(target, (int, float))
                and not isinstance(target, bool)
                and math.isfinite(target)
            ):
                # PRIME allows 1 mm. LIBERO's fingers rest about 1.5 mm each short of the commanded opening (measured
                # on robosuite 1.5.2: 0.077 m for 0.08 m, 0.037 m for 0.04 m), so the boundary here is 4 mm; the
                # epsilon keeps binary roundoff from moving it.
                reached = abs(width - target) <= OPENING_TOLERANCE + 1e-12
                key, state = (
                    ("release_state", "fully_released")
                    if action == "release_gripper"
                    else ("set_state", "fully_set")
                )
                shown[key] = state if reached else "not_" + state
    return {"ok": ok, "reason": reason, "details": shown}
