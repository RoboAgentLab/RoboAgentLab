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
# Ported from github.com/RLinf/RPent @b732f22, robots/rl/geometry.py (Copyright 2026 The RPent Authors, Apache License,
# Version 2.0). Modified by pi-embodied: only what the LIBERO harness uses is kept (one fixed-base arm with a table or
# a floor, compact metric depth); the calibration comes from the env's worker (sim.py) as plain lists.

"""The robot's base frame, the tool axes and the RGB-D surface measurements of RUA-R1's harness."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np

#: Minimum number of valid points for surface statistics.
MIN_SURFACE_POINTS = 10
#: Major/minor xy variance ratio required to report a surface direction.
_AXIS_RATIO = 2.0


def grasp_axes(closing, approach) -> np.ndarray:
    """Canonical tool axes from the measured jaw and wrist-to-finger directions: +x closes the jaws, +z approaches."""
    x, z = (np.asarray(value, dtype=np.float64).copy() for value in (closing, approach))
    if any(
        value.shape != (3,)
        or not np.isfinite(value).all()
        or np.linalg.norm(value) < 1e-6
        for value in (x, z)
    ):
        raise ValueError("general requires measurable jaw and approach axes")
    x /= np.linalg.norm(x)
    if x[np.argmax(np.abs(x))] < 0:
        x *= -1
    z /= np.linalg.norm(z)
    if abs(x @ z) > 0.1:
        raise ValueError("measured jaw and approach axes are not perpendicular")
    z -= x * (x @ z)
    z /= np.linalg.norm(z)
    return np.column_stack((x, np.cross(z, x), z))


@dataclass(frozen=True)
class Coordinates:
    """Simulator-world positions and rotations in the measured robot mounting frame (the "general frame")."""

    origin: np.ndarray
    rotation: np.ndarray
    table_height_m: float | None = None
    floor_height_m: float | None = None
    version: int = 0
    tcp: str = "native_grasp_tcp"

    @classmethod
    def from_control(cls, control: dict[str, Any]) -> Coordinates:
        """Validate the native calibration once, before any general-frame action."""
        try:
            calibration = control["coordinate_calibration"]
            origin = np.asarray(calibration["base_xyz"], dtype=np.float64)
            base_rotation = np.asarray(calibration["base_rotation"], dtype=np.float64)
            kind = "floor" if "floor_top_xyz" in calibration else "table"
            surface = np.asarray(calibration[f"{kind}_top_xyz"], dtype=np.float64)
        except KeyError as exc:
            raise ValueError(
                "general requires native mounting-base and support-surface calibration"
            ) from exc
        if any(v.shape != (3,) or not np.isfinite(v).all() for v in (origin, surface)):
            raise ValueError("general calibration positions must be finite xyz vectors")
        if (
            base_rotation.shape != (3, 3)
            or not np.isfinite(base_rotation).all()
            or not np.allclose(base_rotation.T @ base_rotation, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(base_rotation), 1, atol=1e-6)
        ):
            raise ValueError("general calibration needs a proper base rotation")
        forward = base_rotation[:, 0].copy()
        forward[2] = 0
        if np.linalg.norm(forward) < 1e-6:
            raise ValueError(
                "robot base forward axis must have a horizontal projection"
            )
        forward /= np.linalg.norm(forward)
        up = np.array([0.0, 0.0, 1.0])
        rotation = np.column_stack((forward, np.cross(up, forward), up))
        return cls(
            origin.copy(),
            rotation,
            **{f"{kind}_height_m": float(surface[2] - origin[2])},
            tcp=str(calibration.get("tcp", "native_grasp_tcp")),
        )

    def points(self, world) -> np.ndarray:
        return (np.asarray(world, dtype=np.float64) - self.origin) @ self.rotation

    def world_position(self, position) -> np.ndarray:
        return self.origin + self.rotation @ np.asarray(position, dtype=np.float64)

    def orientation(self, world_rotation: np.ndarray) -> np.ndarray:
        return self.rotation.T @ world_rotation

    def world_orientation(self, rotation: np.ndarray) -> np.ndarray:
        return self.rotation @ rotation

    def description(self) -> dict[str, Any]:
        """What the model is told about the frame (in metres; texts.CENTIMETERS publishes it)."""
        return {
            "tcp": self.tcp,
            "units": {"position": "metres", "orientation": "radians"},
            "axes": {"x": "forward", "y": "robot_left", "z": "up"},
            "contract_version": "episode_coordinates_v2",
            "frame_version": self.version,
            "orientation": "fixed-axis XYZ RPY radians; tool +x closes the jaws, +z approaches",
            "table_height_above_base_m": None
            if self.table_height_m is None
            else round(self.table_height_m, 6),
            **(
                {
                    "support_surface": "floor",
                    "floor_height_above_base_m": round(self.floor_height_m, 6),
                }
                if self.floor_height_m is not None
                else {}
            ),
        }


def matrix_from_rpy(rpy) -> np.ndarray:
    """Fixed-axis XYZ roll, pitch, yaw: Rz @ Ry @ Rx (scipy's ``from_euler("xyz", ...)``)."""
    from scipy.spatial.transform import Rotation

    return Rotation.from_euler("xyz", [float(v) for v in rpy]).as_matrix()


def rpy_of(rotation: np.ndarray) -> list[float]:
    """Canonical fixed-axis XYZ angles."""
    from scipy.spatial.transform import Rotation

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Gimbal lock detected")
        angles = Rotation.from_matrix(rotation).as_euler("xyz")
    return [round(float(value), 3) for value in angles]


def rotation_vector(rotation: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(rotation).as_rotvec()


def back_project_pixels(depth_m, rows, cols, camera_meta: dict[str, Any]) -> np.ndarray:
    """World xyz of the queried ``(rows, cols)`` pixels of a metric depth image (OpenCV intrinsics, camera to world)."""
    rows_i = np.asarray(rows, dtype=np.intp).reshape(-1)
    cols_i = np.asarray(cols, dtype=np.intp).reshape(-1)
    if rows_i.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    z = np.asarray(depth_m[rows_i, cols_i], dtype=np.float64)
    intrinsic = np.asarray(camera_meta["intrinsic_K"], dtype=np.float64)
    extrinsic = np.asarray(camera_meta["extrinsic_cam2world"], dtype=np.float64)
    fx, fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
    cx, cy = float(intrinsic[0, 2]), float(intrinsic[1, 2])
    x = (cols_i - cx) * z / fx
    y = (rows_i - cy) * z / fy
    cam = np.column_stack((x, y, z))
    out = cam @ extrinsic[:3, :3].T + extrinsic[:3, 3]
    invalid = ~np.isfinite(z) | (z <= 0.0)
    if invalid.any():
        out[invalid] = np.nan
    return out


def valid_points(points) -> np.ndarray:
    """The finite points."""
    flat = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return flat[np.isfinite(flat).all(axis=1)]


def surface_geometry(points: np.ndarray, *, center=None) -> dict[str, Any] | None:
    """Summarize visible surface points, or None when too few exist."""
    if len(points) < MIN_SURFACE_POINTS:
        return None
    low, high = np.percentile(points, [5, 95], axis=0)
    xy = points[:, :2] - points[:, :2].mean(axis=0)
    variances, axes = np.linalg.eigh(xy.T @ xy / len(xy))
    axis_yaw = None
    if variances[1] > _AXIS_RATIO * variances[0]:
        heading = math.atan2(axes[1, 1], axes[0, 1])
        axis_yaw = round((heading + math.pi / 2) % math.pi - math.pi / 2, 3)
    return {
        "world_xyz": _rounded(np.median(points, axis=0) if center is None else center),
        "top_z_m": round(float(high[2]), 4),
        "size_xyz_m": _rounded(high - low),
        "axis_yaw": axis_yaw,
    }


def box_from_xyxy(box, shape) -> list[int]:
    """A SAM3 [x0, y0, x1, y1] box as an exclusive row/col box."""
    height, width = shape[:2]
    x0, y0, x1, y1 = box
    return [
        min(max(math.floor(y0), 0), height),
        min(max(math.floor(x0), 0), width),
        min(max(math.ceil(y1), 0), height),
        min(max(math.ceil(x1), 0), width),
    ]


def box_from_mask(mask: np.ndarray) -> list[int]:
    """The exclusive row/col bounds of a nonempty mask."""
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    return [int(rows[0]), int(cols[0]), int(rows[-1]) + 1, int(cols[-1]) + 1]


def _rounded(values) -> list[float]:
    return [round(float(value), 4) for value in values]
