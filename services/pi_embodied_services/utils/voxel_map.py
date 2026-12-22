"""``obs/voxel_map``: a value map over a voxel grid, and a path through it (VoxPoser-style).

A program of code mode builds one from what it perceived, as VoxPoser's generated programs
compose an affordance map and an avoidance map and hand them to a planner:

    vm = value_map(lo, hi, cell=0.02)   # the workspace box, in metres
    vm.attract(goal_xyz)                # where the end effector should go
    vm.avoid(points, radius=0.04)       # what it should keep away from, e.g. back-projected depth
    path = vm.plan(start_xyz)           # waypoints, world frame, start to target

It is computation only (numpy and ``heapq``): it reads no sensor and moves nothing. What goes
into the map is the caller's word, so a map is as right as the points it was given.

The map holds two fields over the same grid. ``target`` marks the cells to reach. ``cost``
is what a path pays, per metre, for passing a cell on top of the metre itself (0 where
nothing was avoided), and a cell within the hard radius of an avoided point is blocked.
``plan`` is Dijkstra over the 26 neighbours of a cell: the cheapest path from the start's
cell to any target cell, where a step costs its length times ``1 + cost`` of the cell it
enters. VoxPoser's own planner descends the summed map greedily and smooths the result; a
shortest path is used here because it cannot stop in a local minimum behind an obstacle.

Limits, stated because a caller could ask for more than a program's process should hold: a
grid has at most ``MAX_CELLS`` cells, and a path at most ``MAX_PATH`` waypoints.
"""

from __future__ import annotations

import heapq
import math
from typing import Any

import numpy as np

#: The most cells of one grid (a 64-cell cube): ``plan`` visits each once, in Python, and a
#: program has seconds, not minutes.
MAX_CELLS = 64**3
#: The most waypoints ``plan`` returns.
MAX_PATH = 4096


def _xyz(value: Any, what: str) -> np.ndarray:
    try:
        out = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be [x, y, z] in metres") from None
    if out.shape != (3,) or not np.all(np.isfinite(out)):
        raise ValueError(f"{what} must be [x, y, z] in metres, finite")
    return out


def _points(value: Any, what: str) -> np.ndarray:
    try:
        out = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be points [N, 3] in metres") from None
    if out.size == 0:
        return np.empty((0, 3))
    if out.ndim == 1 and out.shape[0] == 3:
        out = out[None, :]
    if out.shape[-1] != 3:
        raise ValueError(
            f"{what} must be points [N, 3] in metres, not shape {out.shape}"
        )
    out = out.reshape(-1, 3)
    # A depth image's invalid pixels back-project to non-finite points: they are no obstacle.
    return out[np.all(np.isfinite(out), axis=1)]


def _positive(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{what} must be a positive number")
    out = float(value)
    if not math.isfinite(out) or out <= 0:
        raise ValueError(f"{what} must be a positive number, not {value}")
    return out


class ValueMap:
    """A voxel grid over the box ``lo``..``hi`` with cubic cells of ``cell`` metres.

    ``shape`` is the number of cells along x, y and z; ``target`` (bool) and ``cost`` (float)
    are arrays of that shape, and ``blocked`` (bool) marks the cells no path enters."""

    def __init__(self, lo, hi, cell: float = 0.02):
        self.lo = _xyz(lo, "lo")
        self.hi = _xyz(hi, "hi")
        self.cell = _positive(cell, "cell")
        if not np.all(self.hi > self.lo):
            raise ValueError(
                f"hi must be above lo on every axis: lo {self.lo.tolist()}, hi {self.hi.tolist()}"
            )
        counts = np.ceil((self.hi - self.lo) / self.cell - 1e-9)
        if float(np.prod(counts)) > MAX_CELLS:
            raise ValueError(
                f"a grid of {'x'.join(str(int(c)) for c in counts)} cells is over {MAX_CELLS}: "
                "use a larger cell or a smaller box"
            )
        self.shape = tuple(int(max(c, 1)) for c in counts)
        self.target = np.zeros(self.shape, dtype=bool)
        self.cost = np.zeros(self.shape, dtype=np.float64)
        self.blocked = np.zeros(self.shape, dtype=bool)

    # ---- cells and metres ----

    def index(self, xyz) -> tuple[int, int, int]:
        """The cell that holds a world point; a point outside the box gives the nearest cell."""
        p = _xyz(xyz, "xyz")
        i = self._cells(p)
        i = np.clip(i, 0, np.array(self.shape) - 1)
        return int(i[0]), int(i[1]), int(i[2])

    def _cells(self, points: np.ndarray) -> np.ndarray:
        """The cell indices of world points, unclipped. A point on the face between two cells
        belongs to the upper one, whatever the rounding of its division says."""
        return np.floor((points - self.lo) / self.cell + 1e-9).astype(int)

    def center(self, index) -> list[float]:
        """The world point at the middle of a cell."""
        i = np.asarray(index, dtype=np.float64).reshape(-1)
        if i.shape != (3,):
            raise ValueError("index must be (i, j, k)")
        return (self.lo + (i + 0.5) * self.cell).tolist()

    def inside(self, xyz) -> bool:
        """Whether a world point is in the box."""
        p = _xyz(xyz, "xyz")
        return bool(np.all(p >= self.lo) and np.all(p <= self.hi))

    def _centers(self) -> np.ndarray:
        axes = [
            self.lo[a] + (np.arange(self.shape[a]) + 0.5) * self.cell for a in range(3)
        ]
        return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)

    def _near(self, points: np.ndarray, radius: float) -> np.ndarray:
        """For every cell, the distance from its centre to the nearest of ``points``, where that
        is under ``radius``; ``inf`` elsewhere. Each point touches only the cells around it."""
        out = np.full(self.shape, np.inf)
        reach = int(math.ceil(radius / self.cell)) + 1
        shape = np.array(self.shape)
        # One point per cell is enough at this resolution: thin a dense cloud to its cells.
        cells = self._cells(points)
        keep = np.all((cells >= -reach) & (cells < shape + reach), axis=1)
        points, cells = points[keep], cells[keep]
        if len(points):
            _, first = np.unique(cells, axis=0, return_index=True)
            points, cells = points[first], cells[first]
        for p, c in zip(points, cells):
            a = np.maximum(c - reach, 0)
            b = np.minimum(c + reach + 1, shape)
            if np.any(a >= b):
                continue
            axes = [
                self.lo[k] + (np.arange(a[k], b[k]) + 0.5) * self.cell for k in range(3)
            ]
            gx, gy, gz = np.meshgrid(*axes, indexing="ij")
            d = np.sqrt((gx - p[0]) ** 2 + (gy - p[1]) ** 2 + (gz - p[2]) ** 2)
            d[d > radius] = np.inf
            view = out[a[0] : b[0], a[1] : b[1], a[2] : b[2]]
            np.minimum(view, d, out=view)
        return out

    # ---- what goes into the map ----

    def attract(self, xyz, radius: float = 0.0) -> "ValueMap":
        """Mark where to go: the cell of ``xyz``, and with ``radius`` every cell whose centre is
        within it. A target outside the box is refused: its nearest cell would be another place."""
        p = _xyz(xyz, "xyz")
        if not self.inside(p):
            raise ValueError(
                f"the target {p.round(4).tolist()} is outside the box {self.lo.tolist()}..{self.hi.tolist()}"
            )
        self.target[self.index(p)] = True
        if radius:
            self.target |= np.isfinite(
                self._near(p[None, :], _positive(radius, "radius"))
            )
        return self

    def avoid(
        self,
        points,
        radius: float = 0.05,
        weight: float = 10.0,
        hard: float | None = None,
    ) -> "ValueMap":
        """Keep away from ``points`` ([N, 3], or one point). A cell within ``hard`` metres of one
        is blocked (default: half a cell, so the cells that hold the points). A cell within
        ``radius`` costs up to ``weight`` more per metre, falling to nothing at ``radius``."""
        pts = _points(points, "points")
        radius = _positive(radius, "radius")
        weight = _positive(weight, "weight")
        hard = self.cell / 2 if hard is None else _positive(hard, "hard")
        if hard > radius:
            raise ValueError(
                f"hard ({hard}) is the blocked part of radius ({radius}) and cannot be larger"
            )
        if not len(pts):
            return self
        d = self._near(pts, radius)
        near = np.isfinite(d)
        self.cost[near] = np.maximum(self.cost[near], weight * (1.0 - d[near] / radius))
        self.blocked |= d <= hard
        # The cells that hold a point are blocked whatever their centres' distances.
        cells = self._cells(pts)
        ok = np.all((cells >= 0) & (cells < np.array(self.shape)), axis=1)
        self.blocked[tuple(cells[ok].T)] = True
        return self

    # ---- the path ----

    def plan(self, start, max_cost: float | None = None) -> list[list[float]]:
        """The cheapest path from ``start`` to a target cell: waypoints [x, y, z] in the world
        frame, the first ``start`` itself, then the centres of the cells it passes (the corners
        of the path only: cells on a straight run are left out).

        A ValueError says why there is none: no target, a start outside the box or in a
        blocked cell, every target blocked, or no way through (or none under ``max_cost``)."""
        p = _xyz(start, "start")
        if not self.target.any():
            raise ValueError("the map has no target: call attract first")
        if not self.inside(p):
            raise ValueError(
                f"the start {p.round(4).tolist()} is outside the box {self.lo.tolist()}..{self.hi.tolist()}"
            )
        s = self.index(p)
        if self.blocked[s]:
            raise ValueError(
                "the start is in a blocked cell: nothing can be planned from inside an obstacle"
            )
        goals = self.target & ~self.blocked
        if not goals.any():
            raise ValueError("every target cell is blocked")
        limit = math.inf if max_cost is None else _positive(max_cost, "max_cost")
        nx, ny, nz = self.shape
        steps = [
            (dx, dy, dz, self.cell * math.sqrt(dx * dx + dy * dy + dz * dz))
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
            if (dx, dy, dz) != (0, 0, 0)
        ]
        best = np.full(self.shape, np.inf)
        prev: dict[tuple[int, int, int], tuple[int, int, int]] = {}
        best[s] = 0.0
        heap = [(0.0, s)]
        end = None
        while heap:
            d, at = heapq.heappop(heap)
            if d > best[at]:
                continue
            if goals[at]:
                end = at
                break
            x, y, z = at
            for dx, dy, dz, length in steps:
                to = (x + dx, y + dy, z + dz)
                if not (0 <= to[0] < nx and 0 <= to[1] < ny and 0 <= to[2] < nz):
                    continue
                if self.blocked[to]:
                    continue
                nd = d + length * (1.0 + self.cost[to])
                if nd < best[to] and nd <= limit:
                    best[to] = nd
                    prev[to] = at
                    heapq.heappush(heap, (nd, to))
        if end is None:
            under = "" if max_cost is None else f" under max_cost {limit:g}"
            raise ValueError(
                f"no path from the start to a target{under}: the way is blocked"
            )
        cells = [end]
        while cells[-1] != s:
            cells.append(prev[cells[-1]])
        cells.reverse()
        # Corners only: a cell between two others on one line adds nothing.
        kept = [cells[0]]
        for i in range(1, len(cells) - 1):
            a, b, c = cells[i - 1], cells[i], cells[i + 1]
            if (b[0] - a[0], b[1] - a[1], b[2] - a[2]) != (
                c[0] - b[0],
                c[1] - b[1],
                c[2] - b[2],
            ):
                kept.append(b)
        if len(cells) > 1:
            kept.append(cells[-1])
        path = [p.tolist()] + [self.center(c) for c in kept[1:]]
        if len(path) > MAX_PATH:
            raise ValueError(
                f"the path has {len(path)} waypoints, over {MAX_PATH}: use a larger cell"
            )
        self.last_cost = float(best[end])
        return path

    def summary(self) -> dict:
        """What the map holds, as plain numbers: for a print or a RESULT."""
        return {
            "lo": self.lo.tolist(),
            "hi": self.hi.tolist(),
            "cell": self.cell,
            "shape": list(self.shape),
            "targets": int(self.target.sum()),
            "blocked": int(self.blocked.sum()),
            "costly": int((self.cost > 0).sum()),
        }


def value_map(lo, hi, cell: float = 0.02):
    """A value map over the box lo..hi (world frame, metres) with cubic cells of `cell` metres.

    vm.attract(xyz, radius=0.0): mark where the end effector should go.
    vm.avoid(points, radius=0.05, weight=10.0, hard=None): keep away from points [N, 3]; cells
        within `hard` (default half a cell) are blocked, cells within `radius` cost more.
    vm.plan(start, max_cost=None): waypoints [[x, y, z], ...] from start to the nearest target
        by the cheapest path; raises ValueError when there is none.
    vm.index(xyz), vm.center((i, j, k)), vm.inside(xyz), vm.summary(); arrays vm.target,
        vm.cost, vm.blocked of shape vm.shape.
    It computes only: it reads no sensor and moves nothing.

    Example:
        vm = value_map([-0.3, 0.3, 0.0], [0.3, 0.9, 0.5], cell=0.02)
        vm.attract(goal).avoid(obstacle_points, radius=0.06)
        for p in vm.plan(tcp)[1:]:
            ...  # move toward p with the robot's own primitive
    """
    return ValueMap(lo, hi, cell)
