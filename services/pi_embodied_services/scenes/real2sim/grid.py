"""Surfaces on a grid (``infra/real2sim``): where a field is 0, and depth pictures fused into one field.

numpy only. The surface comes by naive surface nets: one vertex in every cube the surface passes, in the middle of where
it crosses the cube's edges, which keeps a flat surface flat and makes no slivers. :class:`Fusion` is the usual truncated
signed distance, on blocks of nodes that exist only near a surface.
"""

from __future__ import annotations

import numpy as np

_CORNERS = np.stack(np.meshgrid(*[(0, 1)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
#: Nodes along a side of a block.
_SIDE = 16
_LOCAL = np.stack(np.meshgrid(*[np.arange(_SIDE)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)  # fmt: skip
_BITS = 21


def _key(at: np.ndarray) -> np.ndarray:
    """One number for whole coordinates (..., 3) within a million of 0."""
    a = at.astype(np.int64) + (1 << (_BITS - 1))
    return (a[..., 0] << 2 * _BITS) | (a[..., 1] << _BITS) | a[..., 2]


def _find(keys: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """Where each wanted number is among rising ones; -1 where it is not."""
    if not len(keys):
        return np.full(wanted.shape, -1)
    at = np.minimum(np.searchsorted(keys, wanted), len(keys) - 1)
    return np.where(keys[at] == wanted, at, -1)


def _crossed(field: np.ndarray, known: np.ndarray | None, low: np.ndarray):
    """Of fields on boxes of nodes (B, X, Y, Z) that begin at ``low`` (B, 3): the cubes the surface passes, the vertex in each, and
    the faces, each as the four cubes around an edge."""
    inside = field < 0
    cubes = np.array(field.shape[1:]) - 1

    def at(a: np.ndarray, corner) -> np.ndarray:
        return a[(slice(None), *(slice(k, k + n) for k, n in zip(corner, cubes)))]

    count = sum(at(inside, c).astype(np.int8) for c in _CORNERS)
    passed = (count > 0) & (count < 8)
    if known is not None:
        for c in _CORNERS:
            passed &= at(known, c)
    which, *own = np.nonzero(passed)
    own = np.stack(own, axis=1)
    total, crossings = np.zeros((len(own), 3)), np.zeros(len(own))
    faces = []
    for axis in range(3):
        step = np.eye(3, dtype=int)[axis]
        for c in _CORNERS[_CORNERS[:, axis] == 0]:
            a = field[(which, *(own + c).T)].astype(np.float64)
            b = field[(which, *(own + c + step).T)].astype(np.float64)
            cross = (a < 0) != (b < 0)
            share = a[cross] / (a[cross] - b[cross])
            total[cross] += own[cross] + c + share[:, None] * step
            crossings[cross] += 1
        # Every edge along this axis that the surface crosses has four cubes around it: their vertices are a face.
        head, tail = at(inside, (0, 0, 0)), at(inside, step)
        box, *edge = np.nonzero(head != tail)
        edge = np.stack(edge, axis=1)
        first, second = np.eye(3, dtype=int)[[(axis + 1) % 3, (axis + 2) % 3]]
        ring = (edge + low[box])[:, None] - np.stack([0 * step, first, first + second, second])  # fmt: skip
        outward = head[(box, *edge.T)]
        ring[~outward] = ring[~outward][:, ::-1]
        faces.append(ring)
    vertices = total / np.maximum(crossings, 1)[:, None] + low[which]
    return own + low[which], vertices, np.concatenate(faces)


def _joined(cubes: np.ndarray, vertices: np.ndarray, faces: np.ndarray):
    """Vertices, and triangles that name them, of faces told by their cubes. A face whose cubes are not all there is none."""
    key = _key(cubes)
    order = np.argsort(key)
    ring = _find(key[order], _key(faces))
    ring = ring[(ring >= 0).all(axis=1)]
    return vertices[order], np.concatenate([ring[:, [0, 1, 2]], ring[:, [0, 2, 3]]])


def surface(field: np.ndarray, known: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """The surface where a field on a grid's nodes is 0, negative inside: vertices, in nodes, and triangles turned
    outwards. With ``known``, only where all nodes around are."""
    boxed = None if known is None else known[None]
    return _joined(*_crossed(field[None], boxed, np.zeros((1, 3), dtype=int)))


class Fusion:
    """Depth pictures fused into the distance from the surface they show, positive on their side of it."""

    def __init__(self, cell: float = 0.004, reach: float = 0.02):
        self.cell, self.reach = cell, reach
        self.blocks: dict[int, int] = {}
        self.at = np.zeros((0, 3), dtype=int)
        self.distance = np.zeros((0, _SIDE**3), np.float32)
        self.weight = np.zeros((0, _SIDE**3), np.float32)
        self.colour = np.zeros((0, _SIDE**3, 3), np.float32)

    def _rows(self, at: np.ndarray) -> np.ndarray:
        """The rows of blocks, made where they are new."""
        keys = _key(at)
        new = np.array([k not in self.blocks for k in keys.tolist()], dtype=bool)
        first = len(self.blocks)
        for n, k in enumerate(keys[new].tolist()):
            self.blocks[k] = first + n
        if len(self.blocks) > len(self.at):
            more = max(len(self.blocks), 2 * len(self.at)) - len(self.at)
            for name in ("at", "distance", "weight", "colour"):
                a = getattr(self, name)
                setattr(self, name, np.concatenate([a, np.zeros((more, *a.shape[1:]), a.dtype)]))  # fmt: skip
        self.at[first : len(self.blocks)] = at[new]
        return np.array([self.blocks[k] for k in keys.tolist()], dtype=int)

    def add(self, depth: np.ndarray, K: np.ndarray, cam2world: np.ndarray, weight: np.ndarray, rgb: np.ndarray) -> None:  # fmt: skip
        """One picture; a depth of 0 says nothing. ``weight`` is how much each pixel counts."""
        rows, cols = np.nonzero(depth[::3, ::3] > 0)
        rows, cols = 3 * rows, 3 * cols
        if not len(rows):
            return
        z = depth[rows, cols].astype(np.float64)
        ray = np.stack([(cols - K[0, 2]) / K[0, 0], (rows - K[1, 2]) / K[1, 1], np.ones(len(rows))], axis=1)  # fmt: skip
        turn, eye = cam2world[:3, :3], cam2world[:3, 3]
        side = _SIDE * self.cell
        near = [np.floor(((ray * (z + s)[:, None]) @ turn.T + eye) / side).astype(int) for s in (-self.reach, 0, self.reach)]  # fmt: skip
        touched = np.unique(np.concatenate(near), axis=0)
        mine = self._rows(touched)
        h, w = depth.shape
        for part in np.array_split(np.arange(len(mine)), len(mine) // 400 + 1):
            nodes = (touched[part][:, None] * _SIDE + _LOCAL).reshape(-1, 3) * self.cell
            c = (nodes - eye) @ turn
            safe = np.maximum(c[:, 2], 1e-3)
            u = np.rint(np.clip(K[0, 0] * c[:, 0] / safe + K[0, 2], -1, w)).astype(int)
            v = np.rint(np.clip(K[1, 1] * c[:, 1] / safe + K[1, 2], -1, h)).astype(int)
            on = np.flatnonzero((c[:, 2] > 0.05) & (u >= 0) & (v >= 0) & (u < w) & (v < h))  # fmt: skip
            read = depth[v[on], u[on]]
            off = read - c[on, 2]
            ok = (read > 0) & (off > -self.reach)
            on, off = on[ok], np.minimum(off[ok] / self.reach, 1.0)
            count = weight[v[on], u[on]]
            on, off, count = on[count > 0], off[count > 0], count[count > 0]
            at = (mine[part][on // _SIDE**3], on % _SIDE**3)
            before = self.weight[at]
            after = before + count
            self.distance[at] = (self.distance[at] * before + off * count) / after
            self.colour[at] = (self.colour[at] * before[:, None] + rgb[v[on], u[on]] * count[:, None]) / after[:, None]  # fmt: skip
            self.weight[at] = after

    def surface(self, least: float = 0.25) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
        """Vertices (m), triangles that face the side they were seen from, and the vertices' colours, where the
        pictures' weights come to ``least``."""
        n = len(self.blocks)
        if not n:
            return np.zeros((0, 3)), np.zeros((0, 3), dtype=int), np.zeros((0, 3), np.uint8)  # fmt: skip
        order = np.argsort(_key(self.at[:n]))
        keys = _key(self.at[:n])[order]
        found = []
        for part in np.array_split(np.arange(n), n // 1500 + 1):
            # Each block with the first nodes of those after it, so that no cube between two of them is missed.
            shape = (len(part), _SIDE + 1, _SIDE + 1, _SIDE + 1)
            field, known = np.ones(shape, np.float32), np.zeros(shape, bool)
            for c in _CORNERS:
                row = _find(keys, _key(self.at[part] + c))
                has = np.flatnonzero(row >= 0)
                there = (has, *(slice(_SIDE, None) if s else slice(0, _SIDE) for s in c))  # fmt: skip
                first = (slice(None), *(slice(0, 1) if s else slice(None) for s in c))
                mine = order[row[has]]
                field[there] = self.distance[mine].reshape(-1, _SIDE, _SIDE, _SIDE)[first]  # fmt: skip
                known[there] = self.weight[mine].reshape(-1, _SIDE, _SIDE, _SIDE)[first] >= least  # fmt: skip
            found.append(_crossed(field, known, self.at[part] * _SIDE))
        vertices, faces = _joined(*(np.concatenate(x) for x in zip(*found)))
        nearest = np.rint(vertices).astype(int)
        block = np.floor_divide(nearest, _SIDE)
        row, local = _find(keys, _key(block)), nearest - block * _SIDE
        colour = self.colour[order[row], local @ (_SIDE**2, _SIDE, 1)]
        used = np.unique(faces)
        index = np.full(len(vertices), -1)
        index[used] = np.arange(len(used))
        return vertices[used] * self.cell, index[faces], np.rint(np.clip(colour[used], 0, 255)).astype(np.uint8)  # fmt: skip


def without_flying(depth: np.ndarray, focal: float) -> np.ndarray:
    """A depth without the pixels between a near and a far surface, which belong to neither (RoboSkills' rule). A slanted
    surface goes away from pixel to pixel too, by more the shorter the focal length: that much is no jump."""
    from scipy import ndimage

    near = ndimage.minimum_filter(np.where(depth > 0, depth, 99.0), 5)
    far = ndimage.maximum_filter(depth, 5)
    room, slant = np.maximum(depth, 0.5), 6 * depth / focal
    behind, before = np.maximum(0.02 * room, slant), np.maximum(0.01 * room, slant)
    return np.where((depth > near + behind) & (far > depth + before), 0, depth).astype(
        np.float32
    )
