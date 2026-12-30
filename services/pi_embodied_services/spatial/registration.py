# Copyright 2026 RoboAgentLab contributors
# SPDX-License-Identifier: Apache-2.0
"""The 6-D pose of a known shape in one depth view (``obs/pose6d``), without a learned model.

The works that need an object's pose from its mesh run FoundationPose (GALATEA, Agentic_Real2Sim, SIMPACT,
OpenArm_Handoffs) or BundleSDF (ENPIRE), on weights this package does not have. What is here is the part that
needs none: a mesh or a reference cloud is laid on the masked depth from many starting turns, each refined by
small_gicp's point-to-plane ICP (MIT; the ``spatial`` extra), and judged by what the view says:

- ``fit``: the share of the object's seen points that lie on the shape, on a side of it that faces the camera (a cup's
  wall is thin: its inside is no place for what was seen of its outside);
- ``clash``: the share of the shape's facing surface that would stand in front of what the camera saw (or, with
  ``above``, below the height the object stands on).

The answer is refused when the best pose is poor, and when another pose explains the view as well (a side without
features, a symmetric shape). Poses that a symmetric shape cannot tell apart are named ``symmetric``: the shape
lies the same way in all of them, and ``any_of_symmetric`` accepts the first.

One view shows one side: a shape that agrees with that side fits, whatever the rest of it is. So an answer does not
say that the object *is* the shape; ``shown`` is the share of the shape's surface the view confirmed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from pi_embodied_services.spatial.views import DepthView, around, seen_by_any

#: The least fit, and the most clash, of an answer.
MIN_FIT = 0.8
MAX_CLASH = 0.15
#: Another pose is as good when its score is within this of the best.
RIVAL = 0.03
#: Two poses are one when they differ by less than this (degrees; and a tenth of the shape's size).
SAME_DEG = 12.0
#: Seen points used (the rest are thinned out) and the shape's surface points.
SEEN_POINTS = 600
SHAPE_POINTS = 4000
#: A shape with much surface for its size (a woven basket) takes more points, or a seen point would lie further from the
#: nearest of them than a fit allows; this many at most.
MOST_POINTS = 60_000
MIN_POINTS = 50
#: The share of a mesh's edges that must be closed for its normals to count.
CLOSED = 0.98
#: A shape larger than this is in millimetres, not metres.
LARGEST_M = 5.0


def _near(size: float) -> float:
    """How far a point may lie from the surface of a shape of this size."""
    return float(np.clip(0.015 * size, 0.003, 0.010))


@dataclass(frozen=True)
class Shape:
    """Surface points of a known object in its own frame (metres), and their normals: outward for a closed mesh, None
    for an open one and for a cloud, whose facing side is then not known."""

    points: np.ndarray
    normals: np.ndarray | None = None

    @property
    def size(self) -> float:
        return float(np.linalg.norm(np.ptp(self.points, axis=0)))

    @classmethod
    def of_mesh(cls, vertices: Any, faces: Any) -> Shape:
        """Points spread evenly over a mesh's surface (the same ones every time)."""
        v = np.asarray(vertices, dtype=np.float64)
        f = np.asarray(faces, dtype=np.int64)
        if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3 or not len(f):  # fmt: skip
            raise ValueError("a mesh is its vertices (N, 3) and triangles (M, 3)")
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        cross = np.cross(b - a, c - a)
        area = np.linalg.norm(cross, axis=1) / 2
        if not np.isfinite(area).all() or area.sum() <= 0:
            raise ValueError("the mesh has no surface")
        # Outward: a closed mesh whose triangles turn inward has a negative volume.
        sign = -1.0 if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() < 0 else 1.0
        apart = 0.6 * _near(float(np.linalg.norm(np.ptp(v[f].reshape(-1, 3), axis=0))))
        n = int(np.clip(area.sum() / apart**2, SHAPE_POINTS, MOST_POINTS))
        rng = np.random.default_rng(0)
        k = np.searchsorted(np.cumsum(area) / area.sum(), (np.arange(n) + rng.random(n)) / n)  # fmt: skip
        k = np.minimum(k, len(f) - 1)
        r1, r2 = np.sqrt(rng.random(n)), rng.random(n)
        pts = (1 - r1)[:, None] * a[k] + (r1 * (1 - r2))[:, None] * b[k] + (r1 * r2)[:, None] * c[k]  # fmt: skip
        turned = sign * cross[k] / (2 * area[k])[:, None]
        out = cls(pts, turned if _closed(v, f[area > 0]) else None)
        out._check()
        return out

    @classmethod
    def of_cloud(cls, points: Any) -> Shape:
        p = np.asarray(points, dtype=np.float64)
        if p.ndim != 2 or p.shape[1] != 3 or len(p) < MIN_POINTS or not np.isfinite(p).all():  # fmt: skip
            raise ValueError(f"a reference cloud is at least {MIN_POINTS} points (N, 3)")  # fmt: skip
        if len(p) > MOST_POINTS:
            p = p[np.linspace(0, len(p) - 1, MOST_POINTS).astype(int)]
        out = cls(p)
        out._check()
        return out

    def _check(self) -> None:
        if self.size > LARGEST_M:
            raise ValueError(
                f"the shape is {self.size:.0f} m across: its file must be in metres"
            )
        if self.size < 0.005:
            raise ValueError("the shape is under 5 mm across")


def _closed(v: np.ndarray, f: np.ndarray) -> bool:
    """Whether nearly every edge has a triangle on either side, wound alike: only then is there an outside. Vertices
    at one place (a texture's seam) count as one."""
    size = float(np.linalg.norm(np.ptp(v[f].reshape(-1, 3), axis=0)))
    _, one = np.unique(np.rint(v / (1e-5 * size)).astype(np.int64), axis=0, return_inverse=True)  # fmt: skip
    f = one.reshape(-1)[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]).astype(np.int64)
    there = edges[:, 0] * len(v) + edges[:, 1]
    back = edges[:, 1] * len(v) + edges[:, 0]
    return len(edges) > 0 and bool(np.isin(back, there).mean() >= CLOSED)


def _starts() -> np.ndarray:
    """72 turns spread over all of them: 12 directions of an icosahedron up, by 6 turns about each."""
    g = (1 + math.sqrt(5)) / 2
    up = np.array([[0, s, t * g] for s in (1, -1) for t in (1, -1)], dtype=float)
    up = np.vstack([up, up[:, [2, 0, 1]], up[:, [1, 2, 0]]])
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    out = []
    for u in up:
        lean, _ = Rotation.align_vectors(u[None], [[0.0, 0.0, 1.0]])
        for k in range(6):
            out.append((lean * Rotation.from_rotvec([0, 0, k * math.pi / 3])).as_matrix())  # fmt: skip
    return np.array(out)


def _library() -> Any:
    try:
        import small_gicp
    except ImportError as exc:
        raise RuntimeError(
            "a pose from a known shape needs small_gicp: pip install 'pi-embodied-services[spatial]'"
        ) from exc
    return small_gicp


def _apply(T: np.ndarray, p: np.ndarray) -> np.ndarray:
    return p @ T[:3, :3].T + T[:3, 3]


class _Judge:
    """What a view says of a pose (object to world) of a shape."""

    def __init__(self, shape: Shape, view: DepthView, mask: np.ndarray, seen: np.ndarray, near: float, above: float | None = None):  # fmt: skip
        self.above = above
        self.shape, self.view, self.seen, self.near = shape, view, seen, near
        # A point on the outline may round to the pixel next to it: the nearest depth around a pixel is what counts.
        self.depth = seen_by_any(view.depth)
        self.mask = around(np.asarray(mask, dtype=bool), np.maximum)
        self.tree = cKDTree(shape.points)
        # What the view would see of the shape needs fewer points than the distance to its surface.
        some = slice(None, None, max(1, len(shape.points) // SHAPE_POINTS))
        self.points = shape.points[some]
        self.normals = None if shape.normals is None else shape.normals[some]

    def __call__(self, T: np.ndarray) -> tuple[float, float, float]:
        """fit, clash, rms (m) of the fitting points."""
        d = self._off((self.seen - T[:3, 3]) @ T[:3, :3], T)
        on = d <= self.near
        rms = float(np.sqrt((d[on] ** 2).mean())) if on.any() else float("inf")
        pts = _apply(T, self.points)
        if self.normals is not None:
            ray = pts - self.view.T[:3, 3]
            pts = pts[np.einsum("ij,ij->i", ray, self.normals @ T[:3, :3].T) < 0]
        row, col, z = self.view.project(pts)
        depth = np.where(row >= 0, self.depth[row, col], 0.0)
        known = depth > 0
        if not known.any():
            return float(on.mean()), 1.0, rms
        # Off the mask the camera saw another thing there: less room for error.
        room = np.where(self.mask[row, col], 2 * self.near, self.near)
        wrong = known & (z < depth - room)
        if self.above is not None:
            wrong |= pts[:, 2] < self.above - 2 * self.near
            known |= wrong
        return float(on.mean()), float(wrong.sum() / known.sum()), rms

    def _off(self, p: np.ndarray, T: np.ndarray) -> np.ndarray:
        """How far each point (in the shape's frame) is from the shape's surface that faces the camera."""
        if self.shape.normals is None:
            return self.tree.query(p)[0]
        d, i = self.tree.query(p, k=16, distance_upper_bound=self.near)
        ray = p - (self.view.T[:3, 3] - T[:3, 3]) @ T[:3, :3]
        known = i < len(self.shape.points)
        normals = self.shape.normals[np.where(known, i, 0)]
        faces = known & (np.einsum("ij,ikj->ik", ray, normals) < 0)
        return np.where(faces, d, np.inf).min(axis=1)

    def shown(self, T: np.ndarray) -> float:
        """The share of the shape's surface that the view saw where the pose puts it."""
        row, col, z = self.view.project(_apply(T, self.points))
        depth = np.where(row >= 0, self.view.depth[row, col], 0.0)
        at = (depth > 0) & self.mask[row, col] & (np.abs(z - depth) <= 2 * self.near)
        return float(at.mean())


def _apart(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    turn = Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude()
    return math.degrees(turn), float(np.linalg.norm(a[:3, 3] - b[:3, 3]))


def _same_shape(shape: Shape, tree: cKDTree, a: np.ndarray, b: np.ndarray, near: float) -> bool:  # fmt: skip
    """Whether the shape lies the same way at both poses: each point of one on the surface of the other (ADD-S)."""
    p = shape.points[:: max(1, len(shape.points) // 1000)]
    d, _ = tree.query((_apply(b, p) - a[:3, 3]) @ a[:3, :3])
    return bool(np.percentile(d, 95) <= near)


def register(
    shape: Shape,
    view: DepthView,
    mask: Any,
    *,
    min_fit: float = MIN_FIT,
    max_clash: float = MAX_CLASH,
    any_of_symmetric: bool = False,
    near: float | None = None,
    above: float | None = None,
) -> dict[str, Any]:
    """The pose of ``shape`` in the masked depth. ``found`` with ``position``, ``quat_xyzw``, ``matrix`` (object to
    world), ``fit``, ``clash`` and ``rms_m``; or ``found: False`` with ``reason``: ``few_points``, ``poor_fit``,
    ``symmetric`` or ``ambiguous``, the best pose's numbers, and ``candidates`` for the last two. ``near`` is how far
    a point may lie from the surface (default 1.5 % of the shape's size, 3 to 10 mm); ``above`` the height (world z)
    of what the object stands on, which no part of it reaches below."""
    lib = _library()
    mask = np.asarray(mask, dtype=bool)
    seen, _, _ = view.points(mask)
    if len(seen) < MIN_POINTS:
        return {"found": False, "reason": "few_points", "points": int(len(seen))}
    if near is None:
        near = _near(shape.size)
    if len(seen) > SEEN_POINTS:
        seen = seen[np.linspace(0, len(seen) - 1, SEEN_POINTS).astype(int)]
    middle = np.median(seen, axis=0)
    inner = (shape.points.min(axis=0) + shape.points.max(axis=0)) / 2
    # The seen side's middle lies between the shape's middle and the camera.
    ray = middle - view.T[:3, 3]
    ray /= np.linalg.norm(ray)
    judge = _Judge(shape, view, mask, seen, near, above)
    # small_gicp moves a source onto a target whose normals it knows: the seen points onto the shape.
    grain = max(0.001, shape.size / 80)
    target, tree = lib.preprocess_points(shape.points - inner, downsampling_resolution=grain, num_neighbors=12)  # fmt: skip
    source, _ = lib.preprocess_points(seen - middle, downsampling_resolution=0.001, num_neighbors=10)  # fmt: skip
    back = np.eye(4)
    back[:3, 3] = -inner

    def refine(R: np.ndarray, t: np.ndarray) -> np.ndarray:
        """From an object-to-world turn and the place of the shape's middle."""
        start = np.eye(4)
        start[:3, :3] = R.T
        start[:3, 3] = R.T @ (middle - t)
        onto = (target, tree)
        for reach, turns in ((0.25 * shape.size, 20), (4 * near, 15)):
            if turns == 15 and judge.normals is not None:
                # Then onto the sides that face the camera alone.
                eye = _apply(start, view.T[:3, 3] - middle) + inner
                front = np.einsum("ij,ij->i", judge.points - eye, judge.normals) < 0
                if front.sum() >= MIN_POINTS:
                    onto = lib.preprocess_points(judge.points[front] - inner, downsampling_resolution=grain, num_neighbors=12)  # fmt: skip
            r = lib.align(
                onto[0],
                source,
                onto[1],
                init_T_target_source=start,
                registration_type="PLANE_ICP",
                max_correspondence_distance=reach,
                max_iterations=turns,
            )
            T = np.asarray(r.T_target_source)
            if not np.isfinite(T).all():
                break
            start = T
        to_shape = start.copy()
        shift = np.eye(4)
        shift[:3, 3] = -middle
        return np.linalg.inv(np.linalg.inv(back) @ to_shape @ shift)

    tried = []
    for R in _starts():
        deep = 0.5 * float(np.ptp((shape.points - inner) @ (R.T @ ray)))
        T = refine(R, middle + ray * deep * 0.7)
        fit, clash, rms = judge(T)
        tried.append((fit - clash - 0.1 * min(rms / near, 1.0), fit, clash, rms, T))
    tried.sort(key=lambda t: -t[0])
    score, fit, clash, rms, best = tried[0]
    numbers = {"fit": round(fit, 3), "clash": round(clash, 3), "rms_m": round(rms, 5), "shown": round(judge.shown(best), 3), "points": int(len(seen)), "near_m": round(near, 4)}  # fmt: skip
    if fit < min_fit or clash > max_clash:
        return {"found": False, "reason": "poor_fit", **numbers}
    rivals, alike = [best], []
    for other in tried[1:]:
        if other[0] < score - 5 * RIVAL:
            break
        apart = [_apart(k, other[4]) for k in rivals]
        if any(deg <= SAME_DEG and far <= 0.1 * shape.size for deg, far in apart):
            continue
        # A turn that leaves the shape as it was is a rival even where noise scored it a little lower.
        same = _same_shape(shape, judge.tree, best, other[4], 1.5 * near)
        if same or other[0] >= score - RIVAL:
            rivals.append(other[4])
            alike.append(same)
    if len(rivals) > 1 and not (all(alike) and any_of_symmetric):
        return {
            "found": False,
            "reason": "symmetric" if all(alike) else "ambiguous",
            **numbers,
            "candidates": [_pose(T) for T in rivals[:6]],
        }
    return {
        "found": True,
        **_pose(best),
        "matrix": best.tolist(),
        **numbers,
        **({"symmetric": len(rivals)} if len(rivals) > 1 else {}),
    }


def _pose(T: np.ndarray) -> dict[str, Any]:
    return {
        "position": [round(float(v), 5) for v in T[:3, 3]],
        "quat_xyzw": [
            round(float(v), 5) for v in Rotation.from_matrix(T[:3, :3]).as_quat()
        ],  # fmt: skip
    }


__all__ = ["Shape", "register"]
