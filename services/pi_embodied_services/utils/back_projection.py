"""``env.back_project``'s answer from a rendered depth image: the world xyz of a pixel, of a window
of pixels, or of a list of them. A robot's env server renders its view and names the camera; the
depth's validity, the region rule and the error texts are here once (Metaworld, ManiSkill)."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

#: Fewest valid pixels a region is answered from.
MIN_REGION_PIXELS = 8


def world_map(depth: Any, K: Any, cam2world: Any) -> np.ndarray:
    """World xyz ``[h, w, 3]`` of every pixel of a metric ``depth`` image through the 3x3
    intrinsics ``K`` and the OpenCV camera-to-world extrinsic; NaN where the depth is missing (0, not
    finite)."""
    z = np.asarray(depth, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    T = np.asarray(cam2world, dtype=np.float64)
    rows, cols = np.mgrid[0 : z.shape[0], 0 : z.shape[1]]
    # The whole inverse: a view turned by 90 degrees has its focal lengths off the diagonal.
    rays = np.stack([cols, rows, np.ones_like(cols)], axis=-1) @ np.linalg.inv(K).T
    with np.errstate(invalid="ignore"):  # a depth that is not finite: NaN below
        xyz = (rays * z[..., None]) @ T[:3, :3].T + T[:3, 3]
    valid = np.isfinite(xyz).all(-1) & (np.abs(xyz).sum(-1) > 1e-6) & (z > 0)
    xyz[~valid] = np.nan
    return xyz


def answer(
    xyz: np.ndarray,
    base: dict,
    *,
    row: Optional[int] = None,
    col: Optional[int] = None,
    row_range=None,
    col_range=None,
    z_min: Optional[float] = None,
    z_max: Optional[float] = None,
    pixels=None,
) -> Any:
    """What ``env.back_project`` returns, on the ``world_map`` of a view. ``pixels``
    [[row, col], ...]: a list, None where the depth is missing or the pixel is outside the
    image. ``row_range`` + ``col_range``: ``base`` with ``center_xyz``, the midpoint of world x
    and y over the window and the median z, of the pixels within ``z_min`` .. ``z_max``. Else
    ``base`` with the ``world_xyz`` of ``row``, ``col``. A question without an answer comes back
    as ``error``."""
    h, w = xyz.shape[:2]

    def at(r: int, c: int):
        if not (0 <= r < h and 0 <= c < w):
            return None
        p = xyz[r, c]
        return None if np.isnan(p).any() else [round(float(v), 4) for v in p]

    if pixels is not None:
        return [at(int(r), int(c)) for r, c in pixels]

    def span(v):
        return v if v is not None and max(v) > min(v) else None

    rows, cols = span(row_range), span(col_range)
    if rows or cols:
        if not (rows and cols):
            return {"error": "region mode needs both row_range and col_range"}
        r0, r1 = (int(np.clip(v, 0, h)) for v in (min(rows), max(rows)))
        c0, c1 = (int(np.clip(v, 0, w)) for v in (min(cols), max(cols)))
        pts = xyz[r0:r1, c0:c1].reshape(-1, 3)
        pts = pts[~np.isnan(pts).any(1)]
        if z_min is not None:
            pts = pts[pts[:, 2] >= z_min]
        if z_max is not None:
            pts = pts[pts[:, 2] <= z_max]
        if len(pts) < MIN_REGION_PIXELS:
            return {
                "error": f"too few valid pixels in region ({len(pts)}); widen the window or the z band"
            }
        lo, hi = pts.min(0), pts.max(0)
        return {
            **base,
            "mode": "region",
            "center_xyz": [
                round(float((lo[0] + hi[0]) / 2), 4),
                round(float((lo[1] + hi[1]) / 2), 4),
                round(float(np.median(pts[:, 2])), 4),
            ],
            "median_xyz": [round(float(v), 4) for v in np.median(pts, 0)],
            "n_valid": int(len(pts)),
        }
    if row is None or col is None:
        return {"error": "give row and col, or row_range and col_range"}
    if not (0 <= row < h and 0 <= col < w):
        return {"error": f"pixel ({row},{col}) out of bounds for {h}x{w}"}
    p = at(int(row), int(col))
    if p is None:
        return {"error": f"invalid world xyz at ({row},{col}); pick another pixel"}
    return {**base, "pixel": [int(row), int(col)], "world_xyz": p}


def with_offset(out: Any, tcp: Any) -> Any:
    """``out`` of ``answer`` with ``from_tcp``, its point minus the ``tcp`` position, along the same
    world axes: a model that reads ``world_xyz`` as a move goes to the wrong place."""
    point = isinstance(out, dict) and (out.get("world_xyz") or out.get("center_xyz"))
    if not point:
        return out
    return {
        **out,
        "from_tcp": [round(float(a) - float(b), 4) for a, b in zip(point, tcp)],
    }
