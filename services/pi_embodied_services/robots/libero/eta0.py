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
"""What an ETA0 model (arXiv 2612.40976) reads and commands on LIBERO (``--eta0``).

ETA0 reads the agentview picture, the wrist picture with the measured tool point and the robot base's axes drawn on
it (eta0_overlay.py), and the measured state as JSON: the tool pose, the gripper's opening, what the last segment
did, and both cameras' calibration. It answers with one segment of at most 60 control steps at 20 Hz: ``move_to`` (a
change from the measured pose, along the base's axes) or ``motion_traj`` (absolute knots), in millimetres and
axis-angle degrees, with the gripper open, closed or held over the whole segment. Every step's interpolated pose is
given to the arm's controller as its goal itself, not as a clipped change towards it, and a segment stops where the
arm is more than 180 mm behind.

This file holds the checks, the interpolation and the texts (numpy and scipy only), the loop of one segment over
callbacks, and what the env's worker answers, since the simulator lives only there.

Ported from github.com/OpenMOSS/OpenETA @0dfc5fe6: eta0/rollout_libero_minimal.py, eta0_sim/control.py,
eta0_sim/geometry.py, eta0_sim/observation.py and eta0/tcp_overlay_adapter.py (Copyright contributors to the OpenETA
project, Apache License, Version 2.0). Modified by pi-embodied: one module over this env server's worker and its
recorded steps, for robosuite 1.5 (whose controller takes no goal with ``set_goal``: the goal is written after it);
without the depth pictures and the visual queries, the workspace check that is off in ETA0's LIBERO runs, the
optional settle steps, the video and the per-step log; the gripper is not re-aligned after the reset, which here is
the env's own; and a segment ends when the episode does. The names and the words the model reads are unchanged.
"""

from __future__ import annotations

import base64
import copy
import io
import json
import math
from collections.abc import Callable
from typing import Any

import numpy as np

#: The model's name of each picture, and the simulator's camera.
CAMERAS = {"external": "agentview", "wrist": "robot0_eye_in_hand"}
#: The pictures' side in pixels: the model was trained on these.
SIDE = 512
FRAME = "robot0_base"
#: The measured point's name in what the model reads (robosuite 1.5 calls the site gripper0_right_grip_site).
ORIGIN = "gripper0_grip_site"
SITES = ("gripper0_right_grip_site", "gripper0_grip_site")
VERSION = "interactive-keynodes-preview-v2"
PUBLIC_VERSION = "interactive-keynodes-mm-rotvec-v1"
MAX_TICKS = 60
HZ = 20
TRACKING_LIMIT_M = 0.18
GRIPPER = {"open": -1.0, "hold": 0.0, "close": 1.0}
MOVE_TO = {
    "stage",
    "observation_id",
    "delta_position_mm",
    "delta_rotation_vector_deg",
    "gripper_command",
    "horizon_ticks",
}
TRAJECTORY = {
    "stage",
    "schema_version",
    "observation_id",
    "coordinate_frame",
    "control_hz",
    "horizon_ticks",
    "gripper_command",
    "knots",
}


def _rotation():
    from scipy.spatial.transform import Rotation

    return Rotation


def quaternion_to_matrix(quat_wxyz) -> np.ndarray:
    w, x, y, z = (float(v) for v in quat_wxyz)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_to_quaternion_wxyz(m) -> list[float]:
    trace = m[0][0] + m[1][1] + m[2][2]
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        return [
            0.25 * s,
            (m[2][1] - m[1][2]) / s,
            (m[0][2] - m[2][0]) / s,
            (m[1][0] - m[0][1]) / s,
        ]
    if m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2
        return [
            (m[2][1] - m[1][2]) / s,
            0.25 * s,
            (m[0][1] + m[1][0]) / s,
            (m[0][2] + m[2][0]) / s,
        ]
    if m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2
        return [
            (m[0][2] - m[2][0]) / s,
            (m[0][1] + m[1][0]) / s,
            0.25 * s,
            (m[1][2] + m[2][1]) / s,
        ]
    s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2
    return [
        (m[1][0] - m[0][1]) / s,
        (m[0][2] + m[2][0]) / s,
        (m[1][2] + m[2][1]) / s,
        0.25 * s,
    ]


def slerp(a, b, t):
    a = np.asarray(a, float)
    a = a / np.linalg.norm(a)
    b = np.asarray(b, float)
    b = b / np.linalg.norm(b)
    dot = float(a @ b)
    if dot < 0:
        b = -b
        dot = -dot
    dot = min(1.0, dot)
    if dot > 0.9995:
        c = a + t * (b - a)
        return c / np.linalg.norm(c)
    theta = np.arccos(dot)
    return (np.sin((1 - t) * theta) * a + np.sin(t * theta) * b) / np.sin(theta)


def vector(value) -> np.ndarray:
    if (
        not isinstance(value, list)
        or len(value) != 3
        or any(type(x) not in (int, float) or not math.isfinite(x) for x in value)
    ):
        raise ValueError("expected a finite numeric three-vector")
    return np.asarray(value, dtype=float)


def quaternion(rotvec) -> list[float]:
    """A rotation vector in degrees as a scalar-first quaternion."""
    v = vector(rotvec)
    if np.linalg.norm(v) > 180.2:
        raise ValueError("rotation vector must use the principal degree branch")
    q = _rotation().from_rotvec(v, degrees=True).as_quat()
    return q[[3, 0, 1, 2]].tolist()


def validate(action: dict, observation_id: str) -> dict:
    """The controller's trajectory, checked: a copy with unit quaternions. ValueError names what is wrong."""
    if not isinstance(action, dict) or set(action) != TRAJECTORY:
        raise ValueError("motion_traj_fields")
    if action["stage"] != "motion_traj" or action["schema_version"] != VERSION:
        raise ValueError("motion_traj_schema")
    if action["observation_id"] != observation_id:
        raise ValueError("stale_observation")
    if action["coordinate_frame"] != FRAME:
        raise ValueError("motion_traj_coordinate_frame")
    if type(action["control_hz"]) is not int or action["control_hz"] != HZ:
        raise ValueError("control_hz_must_be_20")
    n = action["horizon_ticks"]
    if type(n) is not int or not 1 <= n <= MAX_TICKS:
        raise ValueError("horizon_ticks_must_be_1_to_60")
    if action["gripper_command"] not in GRIPPER:
        raise ValueError("gripper_command")
    knots = action["knots"]
    if not isinstance(knots, list) or not 1 <= len(knots) <= n:
        raise ValueError("knots_length")
    result = copy.deepcopy(action)
    previous = -1
    for k in result["knots"]:
        if not isinstance(k, dict) or set(k) != {
            "tick",
            "position_base_m",
            "quaternion_wxyz",
        }:
            raise ValueError("knot_fields")
        t = k["tick"]
        if type(t) is not int or not previous < t < n:
            raise ValueError("knot_ticks_strictly_increasing")
        previous = t
        for key, size in [("position_base_m", 3), ("quaternion_wxyz", 4)]:
            v = k[key]
            if (
                not isinstance(v, list)
                or len(v) != size
                or any(type(x) not in (int, float) or not math.isfinite(x) for x in v)
            ):
                raise ValueError("invalid_" + key)
        q = np.asarray(k["quaternion_wxyz"], float)
        length = np.linalg.norm(q)
        if abs(length - 1) > 0.01:
            raise ValueError("quaternion_must_be_unit_wxyz")
        # JSON rounding is the only accepted quaternion normalization error.
        k["quaternion_wxyz"] = (q / length).tolist()
    if knots[0]["tick"] != 0 or knots[-1]["tick"] != n - 1:
        raise ValueError("knots_must_cover_zero_to_horizon_minus_one")
    return result


def to_controller(action: dict, observation_id: str, pose: dict) -> dict:
    """The model's ``move_to`` or ``motion_traj`` (mm, degrees) as the controller's trajectory (m, quaternions), from
    the pose measured at the observation it names. ValueError, in the words the model is told, when it is not one."""
    a = copy.deepcopy(action)
    n = a.get("horizon_ticks")
    if type(n) is not int or not 1 <= n <= MAX_TICKS:
        raise ValueError("horizon_ticks must be an integer from 1 to 60")
    if a.get("stage") == "move_to":
        if set(a) != MOVE_TO:
            raise ValueError("move_to requires the six documented fields")
        rotation = _rotation()
        current = rotation.from_quat(np.asarray(pose["quaternion_wxyz"])[[1, 2, 3, 0]])
        # Left multiplication: increment axes are robot-base axes.
        delta = rotation.from_quat(
            np.asarray(quaternion(a["delta_rotation_vector_deg"]))[[1, 2, 3, 0]]
        )
        q = (delta * current).as_quat()[[3, 0, 1, 2]].tolist()
        target = (
            np.asarray(pose["position_m"]) + vector(a["delta_position_mm"]) / 1000
        ).tolist()
        knots = [dict(tick=n - 1, position_base_m=target, quaternion_wxyz=q)]
        if n > 1:
            knots.insert(
                0,
                dict(
                    tick=0,
                    position_base_m=pose["position_m"],
                    quaternion_wxyz=pose["quaternion_wxyz"],
                ),
            )
        a = dict(
            stage="motion_traj",
            schema_version=VERSION,
            observation_id=a["observation_id"],
            coordinate_frame=FRAME,
            control_hz=HZ,
            horizon_ticks=n,
            gripper_command=a["gripper_command"],
            knots=knots,
        )
    elif a.get("stage") == "motion_traj":
        if a.get("schema_version") != PUBLIC_VERSION:
            raise ValueError("unsupported millimetre/degree trajectory schema")
        a["schema_version"] = VERSION
        for knot in a.get("knots", []):
            if set(knot) != {"tick", "position_base_mm", "rotation_vector_deg"}:
                raise ValueError(
                    "trajectory knot fields do not match the documented schema"
                )
            knot["position_base_m"] = (
                vector(knot.pop("position_base_mm")) / 1000
            ).tolist()
            knot["quaternion_wxyz"] = quaternion(knot.pop("rotation_vector_deg"))
    else:
        raise ValueError("available actions are move_to, motion_traj and finish")
    a = validate(a, observation_id)
    if any(np.max(np.abs(k["position_base_m"])) > 2 for k in a["knots"]):
        raise ValueError("goal is outside the declared +/-2000 mm workspace bounds")
    return a


def expand(trajectory: dict) -> list[dict]:
    """A checked trajectory's goal at every step: positions between knots on a line, orientations by slerp."""
    ks = trajectory["knots"]
    j = 0
    poses = []
    for t in range(trajectory["horizon_ticks"]):
        while j + 1 < len(ks) and ks[j + 1]["tick"] <= t:
            j += 1
        lo, hi = ks[j], ks[min(j + 1, len(ks) - 1)]
        f = (
            (t - lo["tick"]) / (hi["tick"] - lo["tick"])
            if hi["tick"] != lo["tick"]
            else 0.0
        )
        pos = (1 - f) * np.asarray(lo["position_base_m"]) + f * np.asarray(
            hi["position_base_m"]
        )
        poses.append(
            dict(
                position_m=pos.tolist(),
                quaternion_wxyz=slerp(
                    lo["quaternion_wxyz"], hi["quaternion_wxyz"], f
                ).tolist(),
                gripper_command=trajectory["gripper_command"],
            )
        )
    return poses


def pose_error(actual: dict, goal: dict) -> dict:
    p = float(np.linalg.norm(np.asarray(actual["position_m"]) - goal["position_m"]))
    a = np.asarray(actual["quaternion_wxyz"])
    a = a / np.linalg.norm(a)
    b = np.asarray(goal["quaternion_wxyz"])
    b = b / np.linalg.norm(b)
    return dict(
        position_error_m=p,
        rotation_error_deg=float(
            np.degrees(2 * np.arccos(np.clip(abs(a @ b), 0.0, 1.0)))
        ),
    )


def run_segment(
    trajectory: dict,
    measure: Callable[[], dict],
    step: Callable[[dict], dict],
    live: Callable[[], bool] = lambda: True,
) -> dict:
    """One checked trajectory on the arm. ``measure()`` is the tool pose now, ``step(pose)`` takes one control step
    towards ``pose`` and returns the goal the controller held, ``live()`` is whether the episode goes on. Returns
    what the model is told of it (in metres: :func:`public_mm` writes it for the model)."""
    poses = expand(trajectory)
    before = copy.deepcopy(measure())
    actual = before
    reason = "path_complete"
    next_tick = len(poses)
    applied = None
    ticks = 0
    for tick, pose in enumerate(poses):
        if not live():
            reason, next_tick = "episode_ended", tick
            break
        if pose_error(actual, pose)["position_error_m"] > TRACKING_LIMIT_M:
            reason, next_tick = "tracking_lag_reobserve", tick
            break
        applied = step(pose)
        actual = copy.deepcopy(measure())
        if not np.isfinite(actual["position_m"] + actual["quaternion_wxyz"]).all():
            raise RuntimeError("nonfinite_measured_pose")
        ticks += 1
    final_error = pose_error(actual, poses[-1])
    return dict(
        termination=reason,
        requested_ticks=len(poses),
        executed_ticks=ticks,
        ticks=ticks,
        elapsed_sim_seconds=ticks / float(HZ),
        timing_mode="nominal_20Hz_no_extra_settle",
        extra_ticks=0,
        path_ticks=ticks,
        time_scaled=False,
        before_eef_pose_base=before,
        actual_eef_pose_base=actual,
        requested_final_pose=poses[-1],
        last_applied_goal_pose=applied,
        final_goal_error=final_error,
        final_pose_within_tolerance=final_error["position_error_m"] <= 0.002
        and final_error["rotation_error_deg"] <= 2,
        settle_pose_within_tolerance=final_error["position_error_m"] <= 0.005
        and final_error["rotation_error_deg"] <= 3,
        last_executed_tick=ticks - 1 if ticks else None,
        next_tick=next_tick,
        completed_knot_count=sum(k["tick"] < ticks for k in trajectory["knots"]),
        remaining_knots=[
            copy.deepcopy(k) for k in trajectory["knots"] if k["tick"] >= ticks
        ],
        automatic_continuation=False,
        grasp_verified=False,
        instruction=(
            "Path completion is not measured arrival, successful grasp or task success. Re-"
            "observe and plan from actual_eef_pose_base."
        ),
    )


def public_mm(value):
    """``value`` as the model reads it: every ``..._m`` field in millimetres, renamed ``..._mm``."""
    if isinstance(value, dict):
        result = {}
        for k, v in value.items():
            if k.endswith("_m"):
                result[k[:-2] + "_mm"] = (np.asarray(v) * 1000).round(3).tolist()
            else:
                result[k] = public_mm(v)
        return result
    if isinstance(value, list):
        return [public_mm(x) for x in value]
    return value


def camera_contract(position, rotation, fovy_deg: float, side: int = SIDE) -> dict:
    """K and the pose of a MuJoCo camera (position and rotation in the base frame, OpenGL axes) for its picture
    turned by 180 degrees, sampled at pixel centres: the focal length along u is negative, since that picture is the
    mirror of the optical one."""
    focal = 0.5 * side / math.tan(math.radians(float(fovy_deg)) / 2.0)
    center = side / 2.0
    transform = np.eye(4)
    transform[:3, :3] = np.asarray(rotation, float).reshape(3, 3) @ np.diag(
        [1.0, -1.0, -1.0]
    )
    transform[:3, 3] = np.asarray(position, float)
    return dict(
        K_image_px=[
            [-focal, 0, side - center - 0.5],
            [0, focal, center - 0.5],
            [0, 0, 1.0],
        ],
        T_robot_base_from_camera_optical=transform.tolist(),
        image_size_wh=[side, side],
    )


def state(measured: dict, previous: dict | None) -> dict:
    """The measured state the model reads, from the worker's :func:`on_worker` ``eta0_measure`` answer."""
    cameras = {}
    for name, c in measured["cameras"].items():
        transform = np.array(c["T_robot_base_from_camera_optical"])
        transform[:3, 3] *= 1000
        cameras[name] = dict(
            K_image_px=c["K_image_px"],
            image_size_wh=c["image_size_wh"],
            T_robot_base_from_camera_optical_mm=transform.tolist(),
        )
    q = np.asarray(measured["pose"]["quaternion_wxyz"])
    return dict(
        eef_pose_base=public_mm(measured["pose"]),
        rotation_vector_deg=_rotation()
        .from_quat(q[[1, 2, 3, 0]])
        .as_rotvec(degrees=True)
        .round(3)
        .tolist(),
        gripper_open_width_mm=round(measured["gripper_open_width_m"] * 1000, 3),
        previous_execution=public_mm(previous),
        cameras=cameras,
    )


def png(image) -> str:
    out = io.BytesIO()
    image.save(out, format="PNG", optimize=True)
    return base64.b64encode(out.getvalue()).decode("ascii")


def pictures(
    rendered: dict[str, np.ndarray], measured: dict, observation_id: str
) -> tuple[dict[str, str], str]:
    """The two pictures the model reads as base64 PNGs (``external``, ``wrist_overlay``) and the overlay's notice,
    from the cameras' rendered frames, which are turned by 180 degrees first."""
    from PIL import Image

    from pi_embodied_services.robots.libero.eta0_overlay import (
        CameraCalibration,
        RobotGeometry,
        render_tcp_overlay,
    )

    turned = {
        name: Image.fromarray(
            np.ascontiguousarray(np.asarray(frame, dtype=np.uint8)[::-1, ::-1])
        )
        for name, frame in rendered.items()
    }
    c = measured["cameras"]["wrist"]
    camera = CameraCalibration(
        c["K_image_px"],
        c["T_robot_base_from_camera_optical"],
        c["image_size_wh"],
        FRAME,
        observation_id,
        "wrist",
    )
    robot = RobotGeometry(
        measured["tcp_base_m"], FRAME, observation_id, ORIGIN, measured["pads_base_m"]
    )
    overlay, metadata = render_tcp_overlay(turned["wrist"], camera, robot)
    return {
        "external": png(turned["external"]),
        "wrist_overlay": png(overlay),
    }, metadata["notice"]


def context(task: str, observation_id: str, measured_state: dict, notice: str) -> str:
    """The text that follows the two pictures, as ETA0's harness writes it."""
    return json.dumps(
        dict(
            task=task,
            observation_id=observation_id,
            reference_frame=FRAME,
            measured_state=measured_state,
            overlay_notice=notice,
        )
    )


def execution(result: dict) -> str:
    """The text that follows a segment, as ETA0's harness writes it: what :func:`run_segment` returned, in mm."""
    return json.dumps({"execution": public_mm(result)})


def on_worker(env_fn):
    """Wrap a LIBERO worker ``env_fn`` so the env answers ``eta0_measure`` (the tool pose, the gripper's opening, the
    cameras and the finger pads, in the base frame) and ``eta0_goal`` (the next control step's goal is this pose
    itself). Neither raises, since an exception would end the worker with the env: a failure is ``{"error": ...}``."""

    def fn():
        env = env_fn()
        held: dict[str, Any] = {}

        def scene():
            rob = env
            while hasattr(rob, "env"):
                rob = rob.env
            return rob

        def safe(f):
            def call(*args, **kwargs):
                try:
                    return f(*args, **kwargs)
                except Exception as e:  # noqa: BLE001
                    return {"error": f"{type(e).__name__}: {e}"}

            return call

        def base(rob):
            data = rob.sim.data._data
            body = rob.sim.model.body_name2id(FRAME)
            return np.array(data.xmat[body], dtype=np.float64).reshape(3, 3), np.array(
                data.xpos[body], dtype=np.float64
            )

        def to_base(rob, position, rotation=None):
            world, origin = base(rob)
            p = world.T @ (np.asarray(position, dtype=np.float64) - origin)
            return (
                p
                if rotation is None
                else (p, world.T @ np.asarray(rotation, dtype=np.float64).reshape(3, 3))
            )

        def site(rob) -> int:
            names = rob.sim.model.site_names
            for name in SITES:
                if name in names:
                    return rob.sim.model.site_name2id(name)
            raise ValueError(f"the model has no {' or '.join(SITES)} site")

        def pose(rob) -> dict:
            data = rob.sim.data._data
            s = site(rob)
            position, rotation = to_base(rob, data.site_xpos[s], data.site_xmat[s])
            return {
                "position_m": [round(float(v), 6) for v in position],
                "quaternion_wxyz": [
                    round(float(v), 6) for v in matrix_to_quaternion_wxyz(rotation)
                ],
            }

        def measure(full=True):
            rob = scene()
            now = {"pose": pose(rob), "applied": held.pop("applied", None)}
            if not full:
                return now
            model, data = rob.sim.model._model, rob.sim.data._data
            cameras = {}
            for name, camera in CAMERAS.items():
                cam = rob.sim.model.camera_name2id(camera)
                position, rotation = to_base(
                    rob, data.cam_xpos[cam], data.cam_xmat[cam]
                )
                cameras[name] = camera_contract(
                    position, rotation, float(model.cam_fovy[cam])
                )
            width = [
                abs(float(data.qpos[int(model.jnt_qposadr[j])]))
                for j, name in enumerate(rob.sim.model.joint_names)
                if name and "finger" in name and "joint" in name
            ]
            gripper = rob.robots[0].gripper
            groups = (
                gripper["right"] if isinstance(gripper, dict) else gripper
            ).important_geoms
            pads: list | None = []
            for side in ("left", "right"):
                names = groups.get(side + "_fingerpad")
                if not names:
                    pads = None
                    break
                ids = [
                    rob.sim.model.geom_name2id(n)
                    for n in ([names] if isinstance(names, str) else names)
                ]
                pads.append(to_base(rob, np.mean(data.geom_xpos[ids], axis=0)).tolist())
            return {
                **now,
                "tcp_base_m": to_base(rob, data.site_xpos[site(rob)]).tolist(),
                "gripper_open_width_m": float(sum(width)) if width else float("nan"),
                "cameras": cameras,
                "pads_base_m": pads,
            }

        def goal(target):
            rob = scene()
            robot = rob.robots[0]
            ctrl = (
                robot.part_controllers["right"]
                if hasattr(robot, "part_controllers")
                else robot.controller
            )
            if ctrl.impedance_mode != "fixed" or not ctrl.use_ori:
                raise ValueError("requires_fixed_impedance_OSC_POSE")
            if ctrl.interpolator_pos is not None or ctrl.interpolator_ori is not None:
                raise ValueError("requires_an_OSC_without_interpolators")
            world, origin = base(rob)
            position = (
                world @ np.asarray(target["position_m"], dtype=np.float64) + origin
            )
            rotation = world @ quaternion_to_matrix(target["quaternion_wxyz"])
            ctrl.__dict__.pop("set_goal", None)
            original = ctrl.set_goal
            # robosuite 1.5 keeps the goal in the controller's own origin frame when its input frame is the base.
            framed = getattr(ctrl, "input_ref_frame", "world") == "base"

            def absolute(action, *args, **kwargs):
                # One step only: the controller's own method is back before anything can fail.
                ctrl.__dict__.pop("set_goal", None)
                original(action, *args, **kwargs)
                if framed:
                    origin = np.asarray(ctrl.origin_ori, dtype=np.float64).reshape(3, 3)
                    at = np.asarray(ctrl.origin_pos, dtype=np.float64)
                    ctrl.goal_pos = origin.T @ (position - at)
                    ctrl.goal_ori = origin.T @ rotation
                    held_position, held_rotation = (
                        origin @ ctrl.goal_pos + at,
                        origin @ ctrl.goal_ori,
                    )
                else:
                    ctrl.goal_pos = position.copy()
                    ctrl.goal_ori = rotation.copy()
                    held_position, held_rotation = ctrl.goal_pos, ctrl.goal_ori
                xyz, rot = to_base(rob, held_position, held_rotation)
                held["applied"] = dict(
                    position_m=xyz.tolist(),
                    quaternion_wxyz=matrix_to_quaternion_wxyz(rot),
                )

            ctrl.set_goal = absolute
            return {}

        env.eta0_measure = safe(measure)
        env.eta0_goal = safe(goal)
        return env

    return fn
