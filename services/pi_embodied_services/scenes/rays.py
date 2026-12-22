"""Where rays first meet primitive solids, for many of both at once (numpy only).

A camera's pixel is a ray ``eye + t * way``. With ``way`` the pixel's direction of unit depth
(:func:`ways`), ``t`` is metres along the optical axis, so what :func:`first` gives for a solid is
the depth image that solid alone would make. The solids are ``overlap.Shapes`` (MuJoCo's half
sizes); the ground is the plane z = 0.
"""

from __future__ import annotations

import numpy as np

from pi_embodied_services.scenes import spec as base
from pi_embodied_services.scenes.overlap import (
    BOX,
    CAPSULE,
    CYLINDER,
    KINDS,
    SPHERE,
    Shapes,
)

#: A direction's component this small counts as this much, so that nothing is divided by zero.
_TINY = 1e-12


def ways(K: np.ndarray, rotation: np.ndarray, rows, cols) -> np.ndarray:
    """The directions (N, 3) of the pixels, each one unit long along the optical axis; ``rotation`` takes
    the camera's axes (x right, y down, z forward) to the frame they are wanted in."""
    x = (np.asarray(cols) - K[0, 2]) / K[0, 0]
    y = (np.asarray(rows) - K[1, 2]) / K[1, 1]
    return np.stack([x, y, np.ones(len(x))], axis=1) @ rotation.T


def _ball(x, y, z, u, v, w, r) -> np.ndarray:
    a = u * u + v * v + w * w
    b = u * x + v * y + w * z
    q = b * b - a * (x * x + y * y + z * z - r * r)
    root = np.sqrt(np.maximum(q, 0.0))
    return np.where((q >= 0) & (root > b), np.maximum((-b - root) / a, 0.0), np.inf)


def first(s: Shapes, eyes: np.ndarray, at: np.ndarray, way: np.ndarray) -> np.ndarray:
    """(M, N): the ``t`` at which ray j, from ``eyes[at[j]]`` along ``way[j]``, enters solid i; inf where it
    misses it or has it behind, 0 where it begins inside. The M solids are of one kind."""
    # In each solid's own axes, one array per axis: a fit spends nearly all of its time here, and a sum or a
    # maximum over a last axis of three is several times as slow.
    back = np.swapaxes(s.mat, 1, 2)
    from_ = np.matmul(back, np.swapaxes(eyes[None] - s.pos[:, None], 1, 2))
    x, y, z = (from_[:, k][:, at] for k in range(3))
    along = np.matmul(back, way.T[None])
    u, v, w = (np.where(np.abs(d) < _TINY, _TINY, d) for d in np.swapaxes(along, 0, 1))
    if s.kind[0] == BOX:
        enter, leave = -np.inf, np.inf
        for o, d, half in zip((x, y, z), (u, v, w), s.size.T[:, :, None]):
            a, b = (-half - o) / d, (half - o) / d
            enter = np.maximum(enter, np.minimum(a, b))
            leave = np.minimum(leave, np.maximum(a, b))
        return np.where((enter <= leave) & (leave > 0), np.maximum(enter, 0.0), np.inf)
    r, half = s.size[:, 0, None], s.size[:, 1, None]
    if s.kind[0] == SPHERE:
        return _ball(x, y, z, u, v, w, r)
    # The endless tube around the solid's own z.
    a = u * u + v * v
    b = u * x + v * y
    q = b * b - a * (x * x + y * y - r * r)
    root = np.sqrt(np.maximum(q, 0.0))
    enter, leave = (-b - root) / a, (-b + root) / a
    if s.kind[0] == CYLINDER:
        low, high = (-half - z) / w, (half - z) / w
        enter = np.maximum(enter, np.minimum(low, high))
        leave = np.minimum(leave, np.maximum(low, high))
        hit = (q >= 0) & (enter <= leave) & (leave > 0)
        return np.where(hit, np.maximum(enter, 0.0), np.inf)
    assert s.kind[0] == CAPSULE, "rays meet solids: a plane is ground()"
    start = np.maximum(enter, 0.0)
    on = np.abs(z + start * w) <= half
    side = np.where((q >= 0) & (leave > 0) & on, start, np.inf)
    ends = (_ball(x, y, z + end, u, v, w, r) for end in (-half, half))
    return np.minimum(side, np.minimum(*ends))


def ground(eyes: np.ndarray, at: np.ndarray, way: np.ndarray) -> np.ndarray:
    """(N,): the ``t`` at which each ray meets the plane z = 0 from above, inf where it does not."""
    height, down = eyes[at, 2], -way[:, 2]
    meets = (height > 0) & (down > _TINY)
    return np.where(meets, height / np.where(meets, down, 1.0), np.inf)


def nearest(
    s: Shapes, eyes: np.ndarray, at: np.ndarray, way: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(N,), (N,): where each ray meets the first of all the solids (of any kinds) and which that is; inf and
    -1 where it meets none."""
    best, which = np.full(len(way), np.inf), np.full(len(way), -1)
    length = np.linalg.norm(way, axis=1)
    bound = s.bound()
    for i in range(len(s)):
        # Only the rays that pass through the solid's bounding sphere are asked.
        to = s.pos[i] - eyes[at]
        along = (to * way).sum(1) / length
        off = (to * to).sum(1) - along * along
        near = np.flatnonzero(off <= (bound[i] + 1e-6) ** 2)
        if len(near):
            t = first(s.take([i]), eyes, at[near], way[near])[0]
            closer = t < best[near]
            best[near[closer]], which[near[closer]] = t[closer], i
    return best, which


def inside(s: Shapes, points: np.ndarray) -> np.ndarray:
    """(M, N): whether point j is in solid i (of any kinds)."""
    out = np.empty((len(s), len(points)), dtype=bool)
    for i in range(len(s)):
        p = np.abs((points - s.pos[i]) @ s.mat[i])
        a, b, c = s.size[i]
        if s.kind[i] == BOX:
            out[i] = (p <= s.size[i]).all(1)
        elif s.kind[i] == SPHERE:
            out[i] = (p * p).sum(1) <= a * a
        elif s.kind[i] == CYLINDER:
            out[i] = (np.hypot(p[:, 0], p[:, 1]) <= a) & (p[:, 2] <= b)
        else:
            over = np.maximum(p[:, 2] - b, 0.0)
            out[i] = p[:, 0] ** 2 + p[:, 1] ** 2 + over**2 <= a * a
    return out


def of_geoms(geoms: list[dict], pos=(0.0, 0.0, 0.0), quat=base.IDENTITY) -> Shapes:
    """A spec's geoms (whole sizes, in their body's frame) as solids in the frame the body is posed in."""
    turn, at = np.array(base._matrix(quat)), np.asarray(pos, dtype=np.float64)
    size = []
    for g in geoms:
        if g["type"] == "box":
            size.append([e / 2 for e in g["size"]])
        else:
            size.append([g["radius"], g.get("length", 0.0) / 2, 0.0])
    return Shapes(
        kind=np.array([KINDS[g["type"]] for g in geoms]),
        size=np.array(size, dtype=np.float64),
        pos=np.stack([at + turn @ np.asarray(g["pos"], dtype=np.float64) for g in geoms]),
        mat=np.stack([turn @ np.array(base._matrix(g["quat"])) for g in geoms]),
    )  # fmt: skip


def together(parts: list[Shapes]) -> Shapes:
    """Several sets of solids as one."""
    return Shapes(
        *(
            np.concatenate([getattr(p, k) for p in parts])
            for k in ("kind", "size", "pos", "mat")
        )
    )
