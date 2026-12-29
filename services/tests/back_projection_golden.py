"""Cases the Python geometry (utils/back_projection.py) and MotorMind's TypeScript geometry
(packages/embodied/src/modes/motormind/geometry.ts) must answer alike: a pixel's ray, a point's
pixel, a ray on a plane and two rays' closest point.

    uv run --no-project --with numpy python tests/back_projection_golden.py

rewrites packages/embodied/test/fixtures/back-projection-golden.json; test_back_projection.py checks
that the committed file is what this module computes and back-projection-golden.test.ts that the
TypeScript functions give the same numbers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pi_embodied_services.utils import back_projection as bp

FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "packages/embodied/test/fixtures/back-projection-golden.json"
)
#: Decimals kept: both sides compute in doubles and agree far below this.
DIGITS = 9


def _camera(rng, eye, at) -> dict:
    """A camera at ``eye`` looking at ``at`` (OpenCV axes), with a little roll."""
    eye, at = np.asarray(eye, float), np.asarray(at, float)
    z = (at - eye) / np.linalg.norm(at - eye)
    up = np.array([0.0, 0.0, 1.0]) + rng.normal(0, 0.05, 3)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, np.cross(z, x), z], axis=1)
    T[:3, 3] = eye
    w, h = 640, 480
    f = float(rng.uniform(380, 620))
    K = [
        [f, 0.0, w / 2 + float(rng.uniform(-6, 6))],
        [0.0, f * 1.02, h / 2],
        [0.0, 0.0, 1.0],
    ]
    return {"intrinsic": K, "cam2base": T.tolist(), "width": w, "height": h}


def _plain(value):
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_plain(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), DIGITS) + 0.0
    return value


def cases() -> dict:
    rng = np.random.default_rng(20261230)
    cams = [
        _camera(rng, [0.9, 0.1, 0.8], [0.0, 0.0, 0.05]),
        _camera(rng, [0.1, -1.0, 0.6], [0.0, 0.1, 0.1]),
        _camera(rng, [-0.4, 0.5, 1.3], [0.1, 0.0, 0.0]),
        # Level with the table: its centre ray never meets a horizontal plane.
        _camera(rng, [1.0, 0.0, 0.3], [0.0, 0.0, 0.3]),
        # Looking away from the table and from every other camera.
        _camera(rng, [-1.0, 0.0, 0.5], [-2.0, 0.3, 0.5]),
    ]
    # The cameras as the file keeps them: both sides compute from the same numbers.
    cams = _plain(cams)
    points = rng.uniform([-0.3, -0.3, 0.0], [0.3, 0.3, 0.4], (6, 3)).tolist()
    points = _plain(points)
    points.append([3.0, 0.4, 0.2])  # behind the first camera
    out: dict = {"cameras": cams, "project": [], "ray": [], "plane": [], "views": []}
    pixels = [[320.0, 240.0], [12.5, 400.25], [600.0, 30.0], [-40.0, 500.0]]
    for ci, cam in enumerate(cams):
        K, T = cam["intrinsic"], cam["cam2base"]
        for p in points:
            got = bp.project_point(K, T, p)
            uv = None if got is None else [got["pixel"][1], got["pixel"][0]]
            out["project"].append({"camera": ci, "point": p, "uv": uv})
        for u, v in [*pixels, [K[0][2], K[1][2]]]:
            origin, direction = bp.pixel_to_ray(K, T, v, u)
            out["ray"].append(
                {"camera": ci, "uv": [u, v], "origin": origin, "dir": direction}
            )
            for z in (0.0, 0.25, 2.0):
                hit = bp.on_plane(K, T, v, u, z, digits=DIGITS + 3)
                out["plane"].append(
                    {
                        "camera": ci,
                        "uv": [u, v],
                        "z": z,
                        "point": hit.get("world_xyz"),
                        "error": hit.get("error"),
                    }
                )
    for a in range(4):
        for b in range(4):
            if a == b:
                continue
            for p in points[:4]:
                ua = bp.project_point(cams[a]["intrinsic"], cams[a]["cam2base"], p)[
                    "pixel"
                ]
                ub = bp.project_point(cams[b]["intrinsic"], cams[b]["cam2base"], p)[
                    "pixel"
                ]
                # The second view's pixel is off by a few pixels: the rays no longer meet.
                off = rng.uniform(-4, 4, 2)
                pa, pb = [ua[1], ua[0]], [ub[1] + off[0], ub[0] + off[1]]
                out["views"].append(_views(cams, a, pa, b, pb))
    # The same pixel of one camera twice (parallel) and two rays that part (behind).
    out["views"].append(_views(cams, 0, [320.0, 240.0], 0, [320.0, 240.0]))
    for other in range(4):
        out["views"].append(_views(cams, other, [320.0, 240.0], 4, [320.0, 240.0]))
        out["views"].append(_views(cams, 4, [100.0, 400.0], other, [500.0, 100.0]))
    return _plain(out)


def _views(cams, a, pa, b, pb) -> dict:
    got = bp.from_views(
        [
            (cams[a]["intrinsic"], cams[a]["cam2base"], pa[1], pa[0]),
            (cams[b]["intrinsic"], cams[b]["cam2base"], pb[1], pb[0]),
        ],
        digits=DIGITS + 3,
    )
    return {
        "a": a,
        "pa": list(pa),
        "b": b,
        "pb": list(pb),
        "point": got.get("world_xyz"),
        "skew_m": got.get("skew_m"),
        "error": got.get("error"),
    }


if __name__ == "__main__":
    FIXTURE.write_text(json.dumps(cases(), indent=1) + "\n")
    print(f"wrote {FIXTURE}")
