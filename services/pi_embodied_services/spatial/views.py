# Copyright 2026 RoboAgentLab contributors
# SPDX-License-Identifier: Apache-2.0
"""One posed depth view, checked: what every part of ``spatial`` reads."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

#: Depth under this is a sensor's blind zone or a hole (``utils/object_pose.mask_points`` has the same).
NEAREST_M = 0.015


@dataclass(frozen=True)
class DepthView:
    """``depth`` [H, W] in metres along the optical axis (0 where there is none), the pinhole ``K`` and the
    camera's pose ``T`` in the world (OpenCV axes: x right, y down, z ahead); ``rgb`` [H, W, 3] uint8 or None."""

    depth: np.ndarray
    K: np.ndarray
    T: np.ndarray
    rgb: np.ndarray | None = None
    camera: str = ""

    @classmethod
    def of(cls, view: dict[str, Any], camera: str = "") -> DepthView:
        """The view of ``{"depth", "intrinsic_K", "extrinsic_cam2world", "rgb"?}``; a ValueError says what is
        missing or cannot be right."""
        where = f"camera {camera!r}" if camera else "the view"
        for key, what in (
            ("depth", "depth"),
            ("intrinsic_K", "intrinsics"),
            ("extrinsic_cam2world", "pose"),
        ):
            if view.get(key) is None:
                raise ValueError(f"{where} has no {what}")
        depth = np.array(view["depth"], dtype=np.float32)
        if depth.ndim != 2 or not depth.size:
            raise ValueError(f"{where}: depth must be [H, W], not {depth.shape}")
        depth[~(np.isfinite(depth) & (depth > NEAREST_M))] = 0.0
        K = np.asarray(view["intrinsic_K"], dtype=np.float64)
        if (
            K.shape != (3, 3)
            or not np.isfinite(K).all()
            or min(K[0, 0], K[1, 1]) <= 0
            or np.abs(K[[0, 1, 2, 2], [1, 0, 0, 1]]).max() > 1e-6
        ):
            raise ValueError(f"{where}: the intrinsics are not a pinhole camera's")
        T = np.asarray(view["extrinsic_cam2world"], dtype=np.float64)
        if (
            T.shape != (4, 4)
            or not np.isfinite(T).all()
            or np.abs(T[:3, :3] @ T[:3, :3].T - np.eye(3)).max() > 1e-3
            or np.linalg.det(T[:3, :3]) < 0
        ):
            raise ValueError(f"{where}: the camera pose is not a rigid transform")
        rgb = view.get("rgb")
        if rgb is not None:
            rgb = np.asarray(rgb)
            if rgb.shape != (*depth.shape, 3) or rgb.dtype != np.uint8:
                rgb = None
        return cls(depth, K, T, rgb, camera)

    @property
    def shape(self) -> tuple[int, int]:
        return self.depth.shape

    def lift(self, rows: np.ndarray, cols: np.ndarray, z: np.ndarray) -> np.ndarray:
        """World points of pixels at depths."""
        cam = np.stack(
            [
                (cols - self.K[0, 2]) * z / self.K[0, 0],
                (rows - self.K[1, 2]) * z / self.K[1, 1],
                z,
            ],
            axis=-1,
        )
        return cam @ self.T[:3, :3].T + self.T[:3, 3]

    def points(
        self, mask: np.ndarray | None = None, farthest: float = np.inf
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The world points of the pixels with depth (in ``mask``, up to ``farthest`` metres), their rows and
        their columns."""
        ok = (self.depth > 0) & (self.depth <= farthest)
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            if mask.shape != self.shape:
                raise ValueError(f"a mask of {mask.shape} on a view of {self.shape}")
            ok &= mask
        rows, cols = np.nonzero(ok)
        return (
            self.lift(rows, cols, self.depth[rows, cols].astype(np.float64)),
            rows,
            cols,
        )

    def project(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Row, column (nearest pixel; -1 outside the image or behind the camera) and depth of world points."""
        cam = (np.asarray(pts, dtype=np.float64) - self.T[:3, 3]) @ self.T[:3, :3]
        z = cam[:, 2]
        ahead = z > NEAREST_M
        safe = np.where(ahead, z, 1.0)
        col = np.rint(cam[:, 0] / safe * self.K[0, 0] + self.K[0, 2])
        row = np.rint(cam[:, 1] / safe * self.K[1, 1] + self.K[1, 2])
        h, w = self.shape
        inside = ahead & (row >= 0) & (row < h) & (col >= 0) & (col < w)
        return (
            np.where(inside, row, -1).astype(np.int64),
            np.where(inside, col, -1).astype(np.int64),
            z,
        )


def around(a: np.ndarray, pick: np.ufunc) -> np.ndarray:
    """``pick`` (np.minimum, np.maximum) over each pixel's 3 x 3 neighbourhood, the edge repeated."""
    padded = np.pad(a, 1, mode="edge")
    h, w = a.shape
    out = a
    for r in range(3):
        for c in range(3):
            out = pick(out, padded[r : r + h, c : c + w])
    return out


def seen_by_all(depth: np.ndarray) -> np.ndarray:
    """The nearest depth of each pixel's 3 x 3 neighbourhood; 0 where any of the nine has none. What a ray's
    neighbours do not all see past is not called free."""
    near = around(np.where(depth > 0, depth, -np.inf), np.minimum)
    return np.where(np.isfinite(near), near, 0.0).astype(np.float32)


def seen_by_any(depth: np.ndarray) -> np.ndarray:
    """The nearest depth of each pixel's 3 x 3 neighbourhood that has any; 0 where none of the nine has."""
    near = around(np.where(depth > 0, depth, np.inf), np.minimum)
    return np.where(np.isfinite(near), near, 0.0).astype(np.float32)
