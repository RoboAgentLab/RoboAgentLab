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
#
# Ported from github.com/RLinf/RPent @b732f22 (Copyright 2026 The RPent Authors, Apache License, Version 2.0):
# robots/rl/toolkit.py (RLToolkit and ActionBatch: the ordered batch, the per-action receipts, the model feedback),
# robots/rl/perception.py (RecordedPerception: the observation steps and view_env, segment, back_project),
# robots/rl/envs/servo.py (the Cartesian and gripper servo loops) and robots/rl/envs/libero.py (LiberoRLPrimitives).
# Modified by pi-embodied: one class over a small simulator interface (``Sim``) instead of RPent's toolkit, tool and
# session classes; no artifacts, dashboard, sim-to-real perturbation or parallel read batches; the displayed image is
# the rendered one (RPent's LIBERO default, 512 px), so no pixel is rescaled; a failure inside a native action is an
# error of the call instead of a latched infrastructure error.

"""RUA-R1's harness for one LIBERO episode: the recorded observation steps and the four tools."""

from __future__ import annotations

import io
import itertools
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from pi_embodied_services.robots.libero.ruar1 import geometry, texts
from pi_embodied_services.robots.libero.ruar1.geometry import Coordinates

MIN_REGION_POINTS = 8
_GRIPPER_NON_BLOCKING_PARTIAL_REASONS = frozenset(
    {"blocked", "opening_differs", "binary_gripper"}
)
_RECEIPT_KEYS = (
    "reason",
    "error",
    "state_stale",
    "env_steps",
    "position_error_m",
    "rotation_error_rad",
    "opening_error",
    "step",
)


@dataclass(frozen=True)
class ControlConfig:
    """Backend servo limits; planners never set these."""

    position_step_m: float = 0.03
    rotation_step_rad: float = 0.12
    position_tolerance_m: float = 0.004
    rotation_tolerance_rad: float = 0.02
    settle_speed_m: float = 0.001
    settle_speed_rad: float = 0.005
    max_motion_steps: int = 300
    stall_steps: int = 15
    stall_progress_m: float = 0.002
    stall_progress_rad: float = 0.01
    opening_tolerance: float = 0.08
    max_gripper_steps: int = 40
    settle_steps: int = 3
    settle_opening: float = 0.01
    segment_min_score: float = 0.2


class Sim(Protocol):
    """What the harness needs of a simulator (bridge.FacadeSim over the env server; a stub in the tests)."""

    def control(self, fresh: bool = False) -> dict:
        """sim.control_state's dict."""

    def capture(self, camera: str) -> dict:
        """sim.Renderer.capture's dict: rgb, metric depth with NaN, the calibration."""

    def step(self, action: np.ndarray) -> None:
        """One control step of the native delta OSC_POSE action."""

    def ended(self) -> str | None:
        """ "terminated" once the task's success was met, "truncated" at the step limit, else None."""

    def stopped(self) -> bool:
        """Whether the operator asked the running call to stop."""

    def segment(self, rgb: np.ndarray, *, text_prompt, point, min_score: float) -> dict:
        """SAM3's top mask: {found, box (x0, y0, x1, y1 or None), mask (bool array)} or {found: False}."""


class Stopped(Exception):
    """The operator stopped the running call (RPent's ToolCancelled)."""


@dataclass(frozen=True)
class Measurement:
    """Measured end-effector pose and normalized gripper opening."""

    xyz: np.ndarray
    rotation: np.ndarray
    opening: float

    def state(self) -> dict[str, Any]:
        return {
            "pose": {
                "xyz": [round(float(value), 4) for value in self.xyz],
                "orientation_rpy": geometry.rpy_of(self.rotation),
            },
            "opening": round(self.opening, 3),
        }


@dataclass
class Capture:
    """One camera's RGB-D of one observation step."""

    rgb: np.ndarray
    depth_m: np.ndarray
    calibration: dict[str, Any]
    _png: bytes | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.rgb.shape[0]), int(self.rgb.shape[1])

    def png(self) -> bytes:
        if self._png is None:
            self._png = encode_png(self.rgb)
        return self._png

    def sample_pixel(self, row: int, col: int) -> np.ndarray:
        return geometry.back_project_pixels(
            self.depth_m, [row], [col], self.calibration
        )[0]

    def sample_box(self, r0: int, c0: int, r1: int, c1: int) -> np.ndarray:
        sub = self.depth_m[r0:r1, c0:c1]
        rr, cc = np.nonzero(np.isfinite(sub) & (sub > 0.0))
        if rr.size == 0:
            return np.empty((0, 3), dtype=np.float64)
        return geometry.back_project_pixels(
            self.depth_m, rr + r0, cc + c0, self.calibration
        )

    def sample_mask(self, mask: np.ndarray) -> np.ndarray:
        rr, cc = np.nonzero(mask)
        if rr.size == 0:
            return np.empty((0, 3), dtype=np.float64)
        return geometry.back_project_pixels(self.depth_m, rr, cc, self.calibration)


@dataclass
class StepSnapshot:
    """One observation step: the flags and any captured camera views."""

    step_idx: int
    terminated: bool
    truncated: bool
    frame_version: int
    cameras: dict[str, Capture] = field(default_factory=dict)


@dataclass
class Result:
    """A tool's payload in metres and its PNG images, before the model feedback."""

    data: dict[str, Any]
    images: list[bytes] = field(default_factory=list)
    model_text: str | None = None


def encode_png(image: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(
        buf, format="PNG", compress_level=1
    )
    return buf.getvalue()


def _error(message: str, **metadata: Any) -> Result:
    return Result(data={**metadata, "error": message})


def _inside(pixel, shape) -> bool:
    return 0 <= pixel[0] < shape[0] and 0 <= pixel[1] < shape[1]


def _clip_norm(vector: np.ndarray, limit: float) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector if norm <= limit else vector * (limit / norm)


def _stalled(errors, config: ControlConfig) -> bool:
    if len(errors) <= config.stall_steps:
        return False
    old_d, old_a = errors[-1 - config.stall_steps]
    d, a = errors[-1]
    return old_d - d < config.stall_progress_m and old_a - a < config.stall_progress_rad


def _whole(value: Any) -> Any:
    """Whole-valued floats as the ints the JSON Schema accepted them as (a step, a pixel, a box)."""
    if isinstance(value, list):
        return [_whole(item) for item in value]
    return int(value) if isinstance(value, float) and value.is_integer() else value


class Episode:
    """One LIBERO episode of RUA-R1's harness."""

    cameras = texts.CAMERAS

    def __init__(
        self,
        sim: Sim,
        task: str,
        *,
        config: ControlConfig = ControlConfig(),
        max_actions_per_call: int = texts.CONFIG["max_actions_per_call"],
        include_jaw_mm: bool = texts.CONFIG["include_jaw_mm"],
        reasoning: bool = texts.CONFIG["thinking"],
    ) -> None:
        self.sim, self.task, self.config = sim, task, config
        self.max_actions_per_call = int(max_actions_per_call)
        self.include_jaw_mm, self.reasoning = bool(include_jaw_mm), bool(reasoning)
        self.tools = texts.tools(self.max_actions_per_call, self.cameras)
        self._control = sim.control(True)
        self.coordinates = Coordinates.from_control(self._control)
        self.tool_rotation = geometry.grasp_axes(
            np.asarray(self._control["jaw_slide_axes_site"])[0],
            self._control["wrist_to_site_in_site"],
        )
        self._open_gap = max(self._finger_gap(), 1e-6)
        self.env_steps = 0
        self._recorded_env_steps = 0
        self._steps: list[StepSnapshot] = []
        self._masks: dict[str, tuple[int, str, np.ndarray]] = {}
        self._mask_ids = itertools.count(1)
        self._last_sent_frame_version: int | None = None
        self.sam3_service_errors: list[dict[str, Any]] = []
        self.record_observation()

    # ---- the measured state ------------------------------------------------------------------------------------

    @property
    def ended(self) -> bool:
        return self.sim.ended() is not None

    def solved(self) -> bool:
        return self.sim.ended() == "terminated"

    @property
    def truncated(self) -> bool:
        return bool(self._steps[-1].truncated)

    @property
    def latest_step(self) -> int:
        return len(self._steps) - 1

    def _finger_gap(self) -> float:
        q = np.asarray(self._control["gripper_qpos"], dtype=np.float64).reshape(-1)
        return float(abs(q[0]) + abs(q[1]))

    def _measure_native(self) -> Measurement:
        control = self._control
        return Measurement(
            xyz=np.asarray(control["xyz"], dtype=np.float64),
            rotation=np.asarray(control["rotation"], dtype=np.float64),
            opening=min(1.0, self._finger_gap() / self._open_gap),
        )

    def measure(self) -> Measurement:
        native = self._measure_native()
        return Measurement(
            self.coordinates.points(native.xyz),
            self.coordinates.orientation(native.rotation @ self.tool_rotation),
            native.opening,
        )

    def _terminal_flags(self) -> dict[str, bool]:
        ended = self.sim.ended()
        return {"terminated": ended == "terminated", "truncated": ended == "truncated"}

    def _robot_state(self) -> dict[str, Any]:
        """What the model reads of the robot: pose, opening, env_steps (the episode's count), the flags and the jaw
        clearance in millimetres (the finger gap in metres without include_jaw_mm)."""
        gap = self._finger_gap()
        state = {
            **self.measure().state(),
            "finger_gap_m": round(gap, 5),
            "env_steps": self.env_steps,
            **self._terminal_flags(),
        }
        if self.include_jaw_mm:
            state["jaw_mm"] = round(max(0.0, gap) * 1000.0, 1)
            state.pop("finger_gap_m", None)
        return state

    def record_observation(self) -> None:
        """A new observation step; its RGB-D is captured when first asked for."""
        self._steps.append(
            StepSnapshot(
                step_idx=len(self._steps),
                frame_version=self.coordinates.version,
                **self._terminal_flags(),
            )
        )

    # ---- the servo (robots/rl/envs/servo.py and envs/libero.py) -------------------------------------------------

    def _step(self, action: np.ndarray) -> None:
        if self.sim.stopped():
            raise Stopped("tool cancelled")
        self.sim.step(action)
        self.env_steps += 1
        self._control = self.sim.control()

    def _pose_action(
        self, current: Measurement, xyz: np.ndarray, rotation: np.ndarray
    ) -> tuple[np.ndarray, float, float]:
        position_error = xyz - current.xyz
        rotation_error = geometry.rotation_vector(rotation @ current.rotation.T)
        action = np.zeros(7)
        control = self._control
        frame = np.asarray(control["control_to_world_rotation"], dtype=np.float64)
        delta = np.concatenate(
            [
                frame.T @ _clip_norm(position_error, self.config.position_step_m),
                frame.T @ _clip_norm(rotation_error, self.config.rotation_step_rad),
            ]
        )
        low, high = np.asarray(control["output_min"]), np.asarray(control["output_max"])
        input_low, input_high = (
            np.asarray(control["input_min"]),
            np.asarray(control["input_max"]),
        )
        if np.any(high <= low):
            raise ValueError("native OSC controller has invalid output bounds")
        action[:6] = (delta - (high + low) / 2) * (input_high - input_low) / (
            high - low
        ) + (input_high + input_low) / 2
        if np.any(action[:6] < input_low - 1e-8) or np.any(
            action[:6] > input_high + 1e-8
        ):
            raise ValueError("servo step exceeds the native controller bounds")
        return (
            action,
            float(np.linalg.norm(position_error)),
            float(np.linalg.norm(rotation_error)),
        )

    def move_to(self, xyz=None, orientation_rpy=None) -> dict[str, Any]:
        """Servo the grip site toward an absolute pose of the general frame, without collision avoidance."""
        if self.ended:
            return {"error": "episode_ended"}
        if xyz is None and orientation_rpy is None:
            return {"error": "Supply xyz, orientation_rpy, or both."}
        start = self.measure()
        target = self.coordinates.world_position(
            start.xyz if xyz is None else np.asarray(xyz, dtype=np.float64)
        )
        goal = (
            self.coordinates.world_orientation(start.rotation)
            if orientation_rpy is None
            else self.coordinates.world_orientation(
                geometry.matrix_from_rpy(orientation_rpy)
            )
        ) @ self.tool_rotation.T
        config = self.config
        errors: deque[tuple[float, float]] = deque(maxlen=config.stall_steps + 1)
        reason: str | None = None
        previous = self._measure_native()
        distance = angle = 0.0
        steps = 0
        for steps in itertools.count():
            current = self._measure_native()
            action, distance, angle = self._pose_action(current, target, goal)
            errors.append((distance, angle))
            settled = (
                np.linalg.norm(current.xyz - previous.xyz) < config.settle_speed_m
                and float(
                    np.linalg.norm(
                        geometry.rotation_vector(current.rotation @ previous.rotation.T)
                    )
                )
                < config.settle_speed_rad
            )
            previous = current
            within = (
                distance < config.position_tolerance_m
                and angle < config.rotation_tolerance_rad
            )
            stalled = _stalled(errors, config)
            if within and (settled or stalled or steps >= config.max_motion_steps):
                break
            if self.ended:
                reason = self.sim.ended()
            elif steps >= config.max_motion_steps:
                reason = "max_steps"
            elif stalled:
                reason = "stalled"
            if reason is not None:
                break
            self._step(action)
        return {
            "status": "reached" if reason is None else "partial",
            **({} if reason is None else {"reason": reason}),
            "env_steps": steps,
            "position_error_m": round(distance, 4),
            "rotation_error_rad": round(angle, 3),
        }

    def set_gripper(self, opening: float) -> dict[str, Any]:
        """Drive the gripper to a normalized opening while holding the end-effector pose."""
        if self.ended:
            return {"error": "episode_ended"}
        config = self.config
        hold = self._measure_native()
        hold_xyz = hold.xyz.copy()
        previous = float(hold.opening)
        still = 0
        reason: str | None = None
        error = 0.0
        steps = 0
        for steps in itertools.count():
            current = self._measure_native()
            cur_open = float(current.opening)
            error = opening - cur_open
            if steps > 0:
                still = (
                    still + 1 if abs(cur_open - previous) < config.settle_opening else 0
                )
            previous = cur_open
            settled = still >= config.settle_steps
            within = abs(error) <= config.opening_tolerance
            if within and settled:
                break
            if self.ended:
                reason = self.sim.ended()
            elif steps >= config.max_gripper_steps:
                reason = "max_steps"
            elif settled and error < 0:
                reason = "blocked"
            if reason is not None:
                break
            action, _, _ = self._pose_action(current, hold_xyz, hold.rotation)
            # Full closing and opening effort at the endpoints, so a thin object is clamped instead of held at
            # partial force.
            if opening <= 0.01:
                action[6] = 1.0
            elif opening >= 0.99:
                action[6] = -1.0
            else:
                action[6] = 0.0 if within else float(-np.sign(error))
            self._step(action)
        return {
            "status": "reached" if reason is None else "partial",
            **({} if reason is None else {"reason": reason}),
            "env_steps": steps,
            "opening_error": round(error, 3),
        }

    # ---- execute_actions (robots/rl/toolkit.py) -----------------------------------------------------------------

    def _env_state(self, result: dict[str, Any]) -> dict[str, Any]:
        """One action's measured outcome; a new observation step when the simulator advanced."""
        advanced = self.env_steps > self._recorded_env_steps
        step = self.latest_step + 1 if advanced else self.latest_step
        if "error" in result:
            data: dict[str, Any] = {"status": "error", "error": result["error"]}
        else:
            data = {"status": result["status"]}
            if "reason" in result:
                data["reason"] = result["reason"]
        for key in (
            "position_error_m",
            "rotation_error_rad",
            "opening_error",
            "env_steps",
        ):
            if key in result:
                data[key] = result[key]
        data["step"] = step
        if advanced or data["status"] != "error":
            data.update(self._robot_state())
        data["start_frame_version"] = self.coordinates.version
        data["frame_version"] = self.coordinates.version
        if advanced:
            self.record_observation()
            self._recorded_env_steps = self.env_steps
        return data

    @staticmethod
    def _receipt(index: int, action: str, full: dict[str, Any]) -> dict[str, Any]:
        """Only the per-action outcome and errors, without the robot state."""
        item: dict[str, Any] = {
            "index": index,
            "action": action,
            "status": full.get("status", "error"),
        }
        for key in _RECEIPT_KEYS:
            value = full.get(key)
            if value is not None:
                item[key] = value
        if action == "set_gripper" and full.get("opening") is not None:
            item["opening"] = full["opening"]
        return item

    def execute_actions(self, actions: list[dict], observe: str = "none") -> Result:
        results, reason, stopped_at = [], None, None
        for index, item in enumerate(actions):
            if self.sim.stopped():
                raise Stopped("tool cancelled")
            if self.ended:
                reason = "terminated" if self.solved() else "truncated"
                break
            command = {k: v for k, v in item.items() if v is not None}
            name = command.pop("action")
            native = (
                self.move_to(**command)
                if name == "move_to"
                else self.set_gripper(**command)
            )
            data = self._env_state(native)
            results.append(self._receipt(index, name, data))
            stopped_at = index
            if data.get("terminated") or data.get("truncated"):
                reason = "terminated" if data.get("terminated") else "truncated"
            elif data.get("status") == "error":
                reason = data.get("error") or data.get("reason") or "error"
            elif data.get("status") == "partial":
                partial_reason = data.get("reason")
                if not (
                    name == "set_gripper"
                    and partial_reason in _GRIPPER_NON_BLOCKING_PARTIAL_REASONS
                ):
                    reason = partial_reason or data.get("error") or "partial"
            if reason is not None:
                break
        final_state = {"step": self.latest_step, **self._robot_state()}
        data = {
            "status": "completed" if reason is None else "stopped",
            "results": results,
            "executed_count": len(results),
            "stopped_at": stopped_at,
            "stop_reason": reason,
            "final_state": final_state,
        }
        images: list[bytes] = []
        if (
            observe != "none"
            and not self.ended
            and not final_state.get("terminated")
            and not final_state.get("truncated")
        ):
            step = self.latest_step
            images, summaries = self._collect_views(observe, step)
            data["observation"] = {"step": step, "camera": observe, "images": summaries}
        return Result(data=data, images=images)

    # ---- perception (robots/rl/perception.py) -------------------------------------------------------------------

    def _capture(self, camera: str) -> Capture:
        seen = self.sim.capture(camera)
        calibration = {
            key: seen[key]
            for key in ("intrinsic_K", "extrinsic_cam2world", "depth_near", "depth_far")
        }
        return Capture(
            rgb=np.asarray(seen["rgb"], dtype=np.uint8),
            depth_m=np.asarray(seen["depth"], dtype=np.float32),
            calibration=calibration,
        )

    def _frame_metadata(self, step: int, camera: str) -> dict[str, Any]:
        return {
            "camera": camera,
            "step": step,
            "observation_step": step,
            "position_unit": "m",
            "capture_frame_version": self._steps[step].frame_version,
            "coordinate_step": self.latest_step,
            "frame_version": self.coordinates.version,
            "historical_geometry": step != self.latest_step,
        }

    def _query_view(
        self, camera: str | None, step: int | None
    ) -> tuple[int, str, Capture, tuple[int, int], dict[str, Any]]:
        camera = self.cameras[0] if camera is None else camera
        if camera not in self.cameras:
            raise ValueError(f"available cameras: {self.cameras}")
        idx = self.latest_step if step is None else step
        if not 0 <= idx < len(self._steps):
            raise ValueError(f"unknown step {step}")
        snapshot = self._steps[idx]
        if camera not in snapshot.cameras:
            if idx != self.latest_step:
                raise ValueError(
                    f"No RGB-D capture at step {idx}. Use view_env on the current step."
                )
            snapshot.cameras[camera] = self._capture(camera)
        cap = snapshot.cameras[camera]
        metadata = self._frame_metadata(idx, camera)
        metadata["size"] = list(cap.shape)
        return idx, camera, cap, cap.shape, metadata

    def _collect_views(self, camera: str, step: int) -> tuple[list[bytes], list[dict]]:
        names = self.cameras if camera == "all" else (camera,)
        images, summaries = [], []
        for name in names:
            _, _, cap, _, metadata = self._query_view(name, step)
            images.append(cap.png())
            summaries.append({"camera": name, "size": metadata["size"]})
        return images, summaries

    def view_env(self, camera: str = "all") -> Result:
        step = self.latest_step
        try:
            images, summaries = self._collect_views(camera, step)
        except ValueError as exc:
            return _error(str(exc))
        return Result(
            data={**self._frame_metadata(step, camera), "images": summaries},
            images=images,
        )

    def _surface_sample(self, samples, z_range_m=None):
        points = self.coordinates.points(geometry.valid_points(samples))
        if z_range_m is not None:
            low, high = z_range_m
            points = points[(low <= points[:, 2]) & (points[:, 2] <= high)]
        center = np.median(points, axis=0) if len(points) else None
        return points, center

    def segment(self, prompt=None, point=None, camera=None, step=None) -> Result:
        if (prompt is None) == (point is None):
            return _error(
                "Provide exactly one non-empty prompt or one point [row,col], not both. Correct the query and try again."
            )
        if prompt is not None and not prompt.strip():
            return _error(
                "Provide a non-empty object description in prompt, or a point [row,col]."
            )
        if point is not None and step is None:
            return _error("point requires step")
        try:
            index, camera, cap, shape, metadata = self._query_view(camera, step)
        except ValueError as exc:
            return _error(str(exc))
        if point is not None and not _inside(point, shape):
            return _error("point outside the image", **metadata)
        try:
            found = self.sim.segment(
                cap.rgb,
                text_prompt=prompt,
                point=point,
                min_score=self.config.segment_min_score,
            )
        except Exception as exc:  # noqa: BLE001
            self.sam3_service_errors.append(
                {
                    "step": index,
                    "camera": camera,
                    "error": {"type": type(exc).__name__, "message": str(exc)},
                }
            )
            return _error(f"segmentation_failed: {exc}", **metadata)
        if not found.get("found"):
            return Result(
                data={
                    **metadata,
                    "code": "not_found",
                    "message": "Try a clearer object description, a point on the object, or another camera.",
                }
            )
        mask = found.get("mask")
        mask = None if mask is None else np.asarray(mask, dtype=bool)
        if mask is None or mask.shape != shape or not mask.any():
            return _error(
                "SAM3 mask dimensions differ from the selected image", **metadata
            )
        mask_id = f"m_{index}_{camera}_{next(self._mask_ids)}"
        self._masks[mask_id] = (index, camera, mask)
        data = dict(metadata)
        data["mask_id"] = mask_id
        data["box"] = (
            geometry.box_from_xyxy(found["box"], mask.shape)
            if found.get("box") is not None
            else geometry.box_from_mask(mask)
        )
        points, center = self._surface_sample(cap.sample_mask(mask))
        surface = geometry.surface_geometry(points, center=center)
        if surface is None:
            data.update(
                dict.fromkeys(("world_xyz", "top_z_m", "size_xyz_m", "axis_yaw")),
                geometry_unavailable="insufficient depth points",
            )
        else:
            data.update(surface)
        return Result(data=data)

    def back_project(
        self, pixel=None, box=None, mask_id=None, camera=None, step=None, z_range_m=None
    ) -> Result:
        if sum(value is not None for value in (pixel, box, mask_id)) != 1:
            return _error("provide exactly one of pixel, box, or mask_id")
        mask = None
        if mask_id is not None:
            entry = self._masks.get(mask_id)
            if entry is None:
                return _error(f"unknown mask_id {mask_id}")
            bound_step, bound_camera, mask = entry
            if camera is not None and camera != bound_camera:
                return _error(
                    f"mask_id {mask_id} belongs to camera {bound_camera!r}, got {camera!r}"
                )
            if step is not None and step != bound_step:
                return _error(
                    f"mask_id {mask_id} belongs to step {bound_step}, got {step}"
                )
            step, camera = bound_step, bound_camera
        elif step is None:
            return _error("pixel and box require step")
        try:
            step, camera, cap, shape, metadata = self._query_view(camera, step)
        except ValueError as exc:
            return _error(str(exc))
        if pixel is not None:
            if z_range_m is not None:
                return _error("z_range_m applies to box and mask")
            if not _inside(pixel, shape):
                return _error("pixel outside the image", **metadata)
            samples = cap.sample_pixel(*pixel)
        elif box is not None:
            if not (
                0 <= box[0] < box[2] <= shape[0] and 0 <= box[1] < box[3] <= shape[1]
            ):
                return _error("box outside the image or empty", **metadata)
            samples = cap.sample_box(*box)
        else:
            samples = cap.sample_mask(mask)
        points, center = self._surface_sample(samples, z_range_m)
        needed = 1 if pixel is not None else MIN_REGION_POINTS
        if center is None or len(points) < needed:
            return _error(f"insufficient depth: {len(points)} valid points", **metadata)
        return Result(
            data={**metadata, "world_xyz": [round(float(v), 4) for v in center]}
        )

    # ---- what the model reads -----------------------------------------------------------------------------------

    def _model_feedback(self, result: Result) -> Result:
        """Centimetres; the coordinates block when the frame's version was not sent yet."""
        result.data = texts.CENTIMETERS.payload(result.data)
        result.data.pop("position_unit", None)
        if self._last_sent_frame_version != self.coordinates.version:
            result.data["coordinates"] = texts.CENTIMETERS.payload(
                self.coordinates.description()
            )
            result.data["position_unit"] = "cm"
            self._last_sent_frame_version = self.coordinates.version
        return result

    def _answer(self, result: Result) -> dict[str, Any]:
        return {
            "text": result.model_text
            if result.model_text is not None
            else texts.to_text(result.data),
            "images": result.images,
            "done": self.ended,
            "success": self.solved(),
            "truncated": self.truncated,
        }

    def brief(self) -> dict[str, Any]:
        """What the rollout is opened with: the prompt, the tools, the settings, and the task with the measured
        initial state and the step-0 views of every camera."""
        step = self.latest_step
        images, summaries = self._collect_views("all", step)
        opening = self._model_feedback(
            Result(
                data={
                    "task": self.task,
                    "state": {"step": step, **self._robot_state()},
                    "images": summaries,
                },
                images=images,
            )
        )
        return {
            "system": texts.system_prompt(
                reasoning=self.reasoning,
                max_actions_per_call=self.max_actions_per_call,
                include_jaw_mm=self.include_jaw_mm,
            ),
            "user": texts.USER_MESSAGE,
            "tools": self.tools,
            "config": dict(texts.CONFIG),
            "initial_observation": texts.to_text(opening.data),
            "image_cameras": [str(item["camera"]) for item in summaries],
            **{k: v for k, v in self._answer(opening).items() if k != "text"},
        }

    def call(self, name: str, arguments: Any) -> dict[str, Any]:
        """One tool call of the model, with its arguments in centimetres. A call the schema refuses is not run:
        ``invalid`` is the kind and ``text`` the feedback RPent's rollout sends instead of a tool result."""
        problem = texts.call_error(name, arguments, self.tools)
        if problem is not None:
            return {
                **self._answer(Result({}, model_text=problem[1])),
                "invalid": problem[0],
            }
        try:
            native = texts.CENTIMETERS.payload(arguments, to_model=False)
        except ValueError as exc:
            return self._answer(
                Result(
                    {"error": str(exc)}, model_text=texts.toolkit_error(name, str(exc))
                )
            )
        for key in ("step", "point", "pixel", "box"):
            if key in native:
                native[key] = _whole(native[key])
        if name == "view_env":
            result = self.view_env(**native)
        elif name == "segment":
            result = self.segment(**native)
        elif name == "back_project":
            result = self.back_project(**native)
        else:
            result = self.execute_actions(
                native["actions"], observe=native.get("observe", "none")
            )
        return self._answer(self._model_feedback(result))
