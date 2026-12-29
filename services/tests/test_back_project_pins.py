"""The answers ``env.back_project`` gave on LIBERO, robosuite, BEHAVIOR, Genesis and RoboDojo before
their copies moved onto ``utils/back_projection.py``, kept here as they were written in each server
(``was_*``) and compared, value for value and text for text, with what the servers answer now on
random cameras and depth images with holes."""

from __future__ import annotations

import numpy as np
import pytest

from pi_embodied_services.robots.behavior import env_server as behavior
from pi_embodied_services.robots.genesis import env_server as genesis
from pi_embodied_services.robots.libero import env_server as libero
from pi_embodied_services.robots.robodojo import sim as robodojo
from pi_embodied_services.robots.robosuite import env_server as robosuite

RES = 512


# ---- the servers' code as it was ----


def was_world_xyz(view, row, col):
    z = float(view["depth"][row, col])
    if not (z > 0) or not np.isfinite(z):
        return None
    K = view["intrinsic_K"]
    p = np.array([(col - K[0, 2]) * z / K[0, 0], (row - K[1, 2]) * z / K[1, 1], z, 1.0])
    return (view["extrinsic_cam2world"] @ p)[:3]


def was_libero(
    view,
    row=None,
    col=None,
    camera="agentview",
    row_range=None,
    col_range=None,
    z_min=None,
    z_max=None,
):
    span = lambda r: r if r is not None and max(r) > min(r) else None  # noqa: E731
    rows, cols = span(row_range), span(col_range)
    if rows is not None or cols is not None:
        if rows is None or cols is None:
            raise ValueError("region mode needs both row_range and col_range")
        r0, r1 = (int(np.clip(v, 0, RES)) for v in (min(rows), max(rows)))
        c0, c1 = (int(np.clip(v, 0, RES)) for v in (min(cols), max(cols)))
        pts = [
            p
            for p in (
                was_world_xyz(view, r, c) for r in range(r0, r1) for c in range(c0, c1)
            )
            if p is not None
        ]
        if z_min is not None:
            pts = [p for p in pts if p[2] >= float(z_min)]
        if z_max is not None:
            pts = [p for p in pts if p[2] <= float(z_max)]
        if len(pts) < 8:
            raise ValueError(
                f"too few valid pixels in region ({len(pts)}); widen the window or the z band"
            )
        arr = np.asarray(pts)
        lo, hi = arr.min(axis=0), arr.max(axis=0)
        return {
            "camera": camera,
            "mode": "region",
            "center_xyz": [
                round(float((lo[0] + hi[0]) / 2), 4),
                round(float((lo[1] + hi[1]) / 2), 4),
                round(float(np.median(arr[:, 2])), 4),
            ],
            "median_xyz": [round(float(v), 4) for v in np.median(arr, axis=0)],
            "n_valid": len(pts),
        }
    if row is None or col is None:
        raise ValueError("give row and col, or row_range and col_range")
    row, col = int(row), int(col)
    if not (0 <= row < RES and 0 <= col < RES):
        raise ValueError(f"pixel ({row}, {col}) out of bounds for {RES}x{RES}")
    p = was_world_xyz(view, row, col)
    if p is None:
        raise ValueError(f"no depth at pixel ({row}, {col}); pick another pixel")
    return {
        "camera": camera,
        "pixel": [row, col],
        "world_xyz": [round(float(v), 4) for v in p],
    }


def was_robosuite(
    view,
    row=None,
    col=None,
    camera="agentview",
    row_range=None,
    col_range=None,
    z_min=None,
    z_max=None,
):
    def span(r):
        return r if r is not None and len(r) == 2 and max(r) > min(r) else None

    rows, cols = span(row_range), span(col_range)
    if rows is not None or cols is not None:
        if rows is None or cols is None:
            raise ValueError("region mode needs both row_range and col_range")
        r0, r1 = (int(np.clip(v, 0, RES)) for v in (min(rows), max(rows)))
        c0, c1 = (int(np.clip(v, 0, RES)) for v in (min(cols), max(cols)))
        pts = [
            p
            for p in (
                was_world_xyz(view, r, c) for r in range(r0, r1) for c in range(c0, c1)
            )
            if p is not None
            and (z_min is None or p[2] >= z_min)
            and (z_max is None or p[2] <= z_max)
        ]
        if len(pts) < 8:
            raise ValueError(
                f"too few valid pixels in the region ({len(pts)}); widen the window or the z band"
            )
        a = np.asarray(pts)
        return {
            "camera": camera,
            "mode": "region",
            "center_xyz": [
                round(float((a[:, 0].min() + a[:, 0].max()) / 2), 4),
                round(float((a[:, 1].min() + a[:, 1].max()) / 2), 4),
                round(float(np.median(a[:, 2])), 4),
            ],
            "median_xyz": [round(float(v), 4) for v in np.median(a, axis=0)],
            "n_valid": len(pts),
        }
    if row is None or col is None:
        raise ValueError("give row and col, or row_range and col_range")
    row, col = int(row), int(col)
    if not (0 <= row < RES and 0 <= col < RES):
        raise ValueError(f"pixel ({row}, {col}) out of bounds for {RES}x{RES}")
    p = was_world_xyz(view, row, col)
    if p is None:
        raise ValueError(f"no depth at pixel ({row}, {col}); pick another pixel")
    return {
        "camera": camera,
        "pixel": [row, col],
        "world_xyz": [round(float(v), 4) for v in p],
    }


def was_median_xyz(pts):
    return [round(float(v), 4) for v in np.median(pts, axis=0)]


def was_around(xyz, row, col, k):
    h, w = xyz.shape[:2]
    win = xyz[
        max(0, row - k) : min(h, row + k + 1), max(0, col - k) : min(w, col + k + 1)
    ]
    pts = win.reshape(-1, 3)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    return None if len(pts) < 3 else was_median_xyz(pts)


def was_behavior(
    xyz, row=None, col=None, camera="head", row_range=None, col_range=None
):
    h, w = xyz.shape[:2]

    def span(r):
        return r if r is not None and len(r) == 2 and max(r) > min(r) else None

    rows, cols = span(row_range), span(col_range)
    if rows is not None or cols is not None:
        if rows is None or cols is None:
            raise ValueError("region mode needs both row_range and col_range")
        r0, r1 = (int(np.clip(v, 0, h)) for v in (min(rows), max(rows)))
        c0, c1 = (int(np.clip(v, 0, w)) for v in (min(cols), max(cols)))
        pts = xyz[r0:r1, c0:c1].reshape(-1, 3)
        pts = pts[np.all(np.isfinite(pts), axis=1)]
        if len(pts) < 8:
            raise ValueError(
                f"too few valid pixels in the region ({len(pts)}); widen the window"
            )
        return {
            "camera": camera,
            "mode": "region",
            "center_xyz": [
                round(float((pts[:, 0].min() + pts[:, 0].max()) / 2), 4),
                round(float((pts[:, 1].min() + pts[:, 1].max()) / 2), 4),
                round(float(np.median(pts[:, 2])), 4),
            ],
            "median_xyz": was_median_xyz(pts),
            "n_valid": len(pts),
        }
    if row is None or col is None:
        raise ValueError("give row and col, or row_range and col_range")
    row, col = int(row), int(col)
    if not (0 <= row < h and 0 <= col < w):
        raise ValueError(f"pixel ({row}, {col}) out of bounds for {w}x{h}")
    p = was_around(xyz, row, col, 1)
    if p is None:
        raise ValueError(f"no depth at ({row}, {col}); pick another pixel")
    return {"camera": camera, "pixel": [row, col], "world_xyz": p}


def was_genesis(depth, K, cam2world, pixels):
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    out: list = []
    h, w = depth.shape[:2]
    for row, col in pixels:
        r, c = int(row), int(col)
        if not (0 <= r < h and 0 <= c < w):
            out.append(None)
            continue
        z = float(depth[r, c])
        if not np.isfinite(z) or z <= 0:
            out.append(None)
            continue
        p = cam2world @ np.array([(c - cx) * z / fx, (r - cy) * z / fy, z, 1.0])
        out.append([round(float(v), 5) for v in p[:3]])
    return out


def was_robodojo(depth, K, cam2world_cv, pixels, radius=1):
    depth = np.asarray(depth, dtype=np.float64)
    if depth.ndim == 3:
        depth = depth[..., 0]
    h, w = depth.shape
    K = np.asarray(K, dtype=float)
    out: list = []
    for col, row in pixels:
        c, r = int(round(col)), int(round(row))
        if not (0 <= c < w and 0 <= r < h):
            out.append(None)
            continue
        patch = depth[
            max(0, r - radius) : r + radius + 1, max(0, c - radius) : c + radius + 1
        ]
        valid = patch[np.isfinite(patch) & (patch > 0) & (patch < 1e4)]
        if valid.size == 0:
            out.append(None)
            continue
        z = float(np.median(valid))
        p = np.array(
            [(col - K[0, 2]) * z / K[0, 0], (row - K[1, 2]) * z / K[1, 1], z, 1.0]
        )
        out.append([round(float(v), 5) for v in (np.asarray(cam2world_cv) @ p)[:3]])
    return out


# ---- random views ----


def rigid(rng) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    T = np.eye(4)
    T[:3, :3] = q
    T[:3, 3] = rng.uniform(-1.5, 1.5, 3)
    return T


def camera(rng, h, w, dtype=np.float64):
    K = np.array(
        [
            [rng.uniform(0.6, 1.4) * w, 0.0, w / 2 + rng.uniform(-9, 9)],
            [0.0, rng.uniform(0.6, 1.4) * h, h / 2 + rng.uniform(-9, 9)],
            [0.0, 0.0, 1.0],
        ],
        dtype=dtype,
    )
    return K, rigid(rng)


def holed(rng, h, w, dtype=np.float32):
    """A depth image of 0.3 to 3 m with about a fifth of its pixels missing in every way a render
    reports a miss: 0, a negative, NaN, infinity and a far-plane value."""
    d = rng.uniform(0.3, 3.0, (h, w))
    miss = rng.random((h, w))
    for lo, value in (
        (0.80, 0.0),
        (0.84, -1.0),
        (0.88, np.nan),
        (0.92, np.inf),
        (0.96, 2.0e4),
    ):
        d[miss > lo] = value
    return d.astype(dtype)


def outcome(f, *args, **kwargs):
    """What a call gave: its value, or the error's type and text."""
    try:
        return f(*args, **kwargs)
    except Exception as e:  # noqa: BLE001 - the text is what is compared
        return (type(e).__name__, str(e))


def asks(rng, h, w, bands=True, n=160):
    """Questions of every kind: pixels in and out of the image, windows (some empty, clipped or
    reversed, some with a z band), one range alone, and nothing at all."""
    out: list[dict] = [{}, {"row": 3}, {"row_range": [2, 9]}, {"col_range": [2, 9]}]
    out += [
        {"row_range": [4, 4], "col_range": [1, 9]},
        {"row_range": [4, 4], "col_range": [7, 7]},
    ]
    out += [
        {"row": -1, "col": 0},
        {"row": 0, "col": w},
        {"row": h, "col": 0},
        {"row": 2.7, "col": 3.2},
    ]
    for _ in range(n):
        kind = rng.integers(0, 3)
        if kind == 0:
            out.append(
                {
                    "row": int(rng.integers(-2, h + 2)),
                    "col": int(rng.integers(-2, w + 2)),
                }
            )
            continue
        r = sorted(int(v) for v in rng.integers(-3, h + 3, 2))
        r[1] = min(r[1], r[0] + int(rng.integers(1, 9)))
        c = sorted(int(v) for v in rng.integers(-3, w + 3, 2))
        c[1] = min(c[1], c[0] + int(rng.integers(1, 9)))
        q: dict = {"row_range": r[:: (-1 if rng.random() < 0.2 else 1)], "col_range": c}
        if bands and kind == 2:
            lo, hi = sorted(rng.uniform(-2.5, 2.5, 2))
            q |= rng.choice([{"z_min": lo}, {"z_max": hi}, {"z_min": lo, "z_max": hi}])
        out.append(q)
    return out


class OnView:
    """What ``back_project`` of the LIBERO and robosuite facades reads of ``self``: one view."""

    def __init__(self, cls, view):
        self._view = lambda camera: view
        self._camera = lambda camera: None
        # The per-pixel reader the facade's method may still call (LIBERO's is a method).
        reader = cls.__dict__.get("_world_xyz")
        if isinstance(reader, staticmethod):
            self._world_xyz = cls._world_xyz
        elif reader is not None:
            self._world_xyz = lambda *a: reader(self, *a)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize(
    "server, was",
    [
        (libero.LiberoEnvFacade, was_libero),
        (robosuite.RobosuiteEnvFacade, was_robosuite),
    ],
)
def test_libero_and_robosuite_answer_as_they_did(server, was, seed):
    rng = np.random.default_rng(seed)
    K, T = camera(rng, RES, RES, np.float32 if seed == 2 else np.float64)
    view = {"depth": holed(rng, RES, RES), "intrinsic_K": K, "extrinsic_cam2world": T}
    stub = OnView(server, view)
    for q in asks(rng, RES, RES) + [{"row_range": [0, 3, 9], "col_range": [1, 5]}]:
        now = outcome(server.back_project, stub, camera="wrist", **q)
        assert now == outcome(was, view, camera="wrist", **q), q
    # A band that ends exactly at a pixel's height keeps that pixel.
    r, c = next(
        (r, c)
        for r in range(40, 60)
        for c in range(40, 60)
        if view["depth"][r, c] == view["depth"][r, c] > 0 and view["depth"][r, c] < 10
    )
    z = float(was_world_xyz(view, r, c)[2])
    for q in ({"z_min": z}, {"z_max": z}, {"z_min": z, "z_max": z}):
        q = {"row_range": [r - 4, r + 5], "col_range": [c - 4, c + 5], **q}
        now = outcome(server.back_project, stub, camera="wrist", **q)
        assert now == outcome(was, view, camera="wrist", **q), q
    assert "(1)" in now[1], "only that pixel is within a band of no width"


class OnMap:
    """What ``back_project`` of the BEHAVIOR facade reads of ``self``: the world map of a view."""

    def __init__(self, xyz):
        self._world_map = lambda camera: (None, xyz)
        self._around = lambda *a: behavior.BehaviorEnvFacade._around(self, *a)


@pytest.mark.parametrize("seed", range(3))
def test_behavior_answers_as_it_did(seed):
    rng = np.random.default_rng(seed)
    h, w = 40, 56
    K, T = camera(rng, h, w)
    xyz = behavior.project(
        holed(rng, h, w), {"intrinsic_K": K, "extrinsic_cam2world": T}
    )
    stub = OnMap(xyz)
    for q in asks(rng, h, w, bands=False) + [
        {"row_range": [0, 3, 9], "col_range": [1, 5]}
    ]:
        now = outcome(
            behavior.BehaviorEnvFacade.back_project, stub, camera="left_wrist", **q
        )
        assert now == outcome(was_behavior, xyz, camera="left_wrist", **q), q
    for k in (1, 3):
        for r, c in rng.integers(0, [h, w], (200, 2)):
            assert stub._around(xyz, int(r), int(c), k) == was_around(
                xyz, int(r), int(c), k
            )


def pixels_of(rng, h, w, n=400):
    """Pixels in and around the image, whole and between pixels."""
    whole = rng.integers(-3, [h + 3, w + 3], (n, 2)).tolist()
    between = (rng.uniform(-3, [h + 3, w + 3], (n, 2))).tolist()
    return whole + between + [[0, 0], [h - 1, w - 1], [h, w], [0.5, 1.5], [-0.4, -0.5]]


@pytest.mark.parametrize("seed", range(3))
def test_genesis_and_robodojo_answer_as_they_did(seed):
    rng = np.random.default_rng(seed)
    h, w = 48, 64
    K, T = camera(rng, h, w, np.float32 if seed == 2 else np.float64)
    depth = holed(rng, h, w)
    px = pixels_of(rng, h, w)
    assert genesis.back_project(depth, K, T, px) == was_genesis(depth, K, T, px)
    for radius in (0, 1, 2):
        now = robodojo.back_project(depth, K, T, px, radius=radius)
        assert now == was_robodojo(depth, K, T, px, radius=radius)
    stacked = depth[..., None]  # the annotator's [h, w, 1]
    assert robodojo.back_project(stacked, K.tolist(), T.tolist(), px) == was_robodojo(
        stacked, K.tolist(), T.tolist(), px
    )
