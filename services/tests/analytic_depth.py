# Copyright 2026 RoboAgentLab contributors
# SPDX-License-Identifier: Apache-2.0
"""Posed depth views of boxes, spheres and meshes, computed by ray casting: exact geometry with known poses for the
tests of ``spatial`` (no simulator, nothing rendered)."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from pi_embodied_services.spatial.views import DepthView


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """The pose (camera to world, OpenCV axes) of a camera at ``eye`` that looks at ``target``."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = (target - eye) / np.linalg.norm(target - eye)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(z, (0.0, 1.0, 0.0))
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, np.cross(z, x), z, eye
    return T


def pose(xyz=(0, 0, 0), euler_deg=(0, 0, 0)) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", euler_deg, degrees=True).as_matrix()
    T[:3, 3] = xyz
    return T


def box_mesh(size, at=(0, 0, 0)) -> tuple[np.ndarray, np.ndarray]:
    s = np.asarray(size, float) / 2
    v = (
        np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * s
        + at
    )
    f = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]  # fmt: skip
    return v, np.array(f)


def cylinder_mesh(radius, height, sides=48) -> tuple[np.ndarray, np.ndarray]:
    a = np.arange(sides) * 2 * np.pi / sides
    ring = np.stack([radius * np.cos(a), radius * np.sin(a)], 1)
    v = np.vstack([np.c_[ring, np.full(sides, -height / 2)], np.c_[ring, np.full(sides, height / 2)], [[0, 0, -height / 2], [0, 0, height / 2]]])  # fmt: skip
    f = []
    for i in range(sides):
        j = (i + 1) % sides
        f += [[i, j, sides + j], [i, sides + j, sides + i], [2 * sides, j, i], [2 * sides + 1, sides + i, sides + j]]  # fmt: skip
    return v, np.array(f)


def join(*meshes) -> tuple[np.ndarray, np.ndarray]:
    vs, fs, n = [], [], 0
    for v, f in meshes:
        vs.append(v)
        fs.append(f + n)
        n += len(v)
    return np.vstack(vs), np.vstack(fs)


def bracket() -> tuple[np.ndarray, np.ndarray]:
    """A shape without any symmetry: a plate, a wall at one end and a peg off its middle."""
    return join(box_mesh((0.12, 0.07, 0.02)), box_mesh((0.02, 0.07, 0.06), (-0.05, 0, 0.04)), box_mesh((0.02, 0.02, 0.03), (0.03, 0.02, 0.025)))  # fmt: skip


def scene_view(things, eye, target, *, size=(120, 160), focal=150.0, noise=0.0, seed=0, farthest=10.0):  # fmt: skip
    """The view of ``things`` ``[(name, mesh, pose, rgb)]`` and each thing's mask."""
    h, w = size
    K = np.array([[focal, 0, (w - 1) / 2], [0, focal, (h - 1) / 2], [0, 0, 1.0]])
    T = look_at(eye, target)
    c, r = np.meshgrid(np.arange(w), np.arange(h))
    rays = np.stack([(c - K[0, 2]) / focal, (r - K[1, 2]) / focal, np.ones_like(c, float)], -1).reshape(-1, 3)  # fmt: skip
    rays = (
        rays @ T[:3, :3].T
    )  # their length along the optical axis is 1, so the hit parameter is the depth
    depth, who = np.full(len(rays), np.inf), np.full(len(rays), -1)
    for k, (_, (v, f), P, _) in enumerate(things):
        v = np.asarray(v) @ P[:3, :3].T + P[:3, 3]
        for a, b, d in v[f]:
            n = np.cross(b - a, d - a)
            den = rays @ n
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (a - T[:3, 3]) @ n / den
                p = T[:3, 3] + rays * t[:, None]
                ok = (
                    (np.abs(den) > 1e-15)
                    & (t > 0.01)
                    & (t < np.minimum(depth, farthest))
                )
                for s, e in ((a, b), (b, d), (d, a)):
                    ok &= np.cross(e - s, p - s) @ n >= -1e-15
            depth[ok], who[ok] = t[ok], k
    seen = who >= 0
    depth = np.where(seen, depth, 0.0)
    if noise:
        depth = np.where(seen, depth + np.random.default_rng(seed).normal(0, noise, len(depth)), 0)  # fmt: skip
    rgb = np.zeros((h * w, 3), np.uint8)
    for k, thing in enumerate(things):
        rgb[who == k] = thing[3]
    masks = {t[0]: (who == k).reshape(h, w) for k, t in enumerate(things)}
    return DepthView(depth.reshape(h, w).astype(np.float32), K, T, rgb.reshape(h, w, 3), "test"), masks  # fmt: skip


def table(top=0.0, size=(1.0, 1.0), thick=0.04):
    return (
        "table",
        box_mesh((*size, thick)),
        pose((0, 0, top - thick / 2)),
        (120, 90, 60),
    )
