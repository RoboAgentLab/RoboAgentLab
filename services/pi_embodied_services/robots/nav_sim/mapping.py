# Copyright 2026 RoboAgentLab contributors
# SPDX-License-Identifier: Apache-2.0
"""A floor map built from what the camera saw (``obs/map``, kept for the episode as ``mem/map``), and the path
planning over it that ``env.go_to`` runs (``exec/nav``).

Nothing here is the simulator's knowledge: the map is the depth frames of the episode so far, back-projected with
the camera's intrinsics and its pose in the episode's frame (x right of the start heading, y ahead of it, z up),
plus the places the agent stood and the moves that were blocked.

A cell is ``cell`` metres square and is one of unknown, free (floor was seen there, or the agent stood there) or
occupied (something between ``min_height`` and ``max_height`` above the floor was seen there, or a move into it was
blocked). Occupied wins over free. A frontier is a group of free cells that touch unknown ones: where looking next
can enlarge the map. A cell the agent stood in is never one.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Iterable, Sequence

import numpy as np

UNKNOWN, FREE, OCCUPIED = 0, 1, 2
#: Points a cell needs before a depth frame decides it (one stray pixel decides nothing).
MIN_POINTS = 3
NEIGHBOURS = ((1, 0), (-1, 0), (0, 1), (0, -1))
AROUND = NEIGHBOURS + ((1, 1), (1, -1), (-1, 1), (-1, -1))
#: Metres above the floor of what is in the robot's way, both ends included: lower is the floor itself, higher is
#: what the robot passes under. The map's occupied cells and the range scan's returns (scan.py) both use it.
BAND = (0.15, 1.5)

Cell = tuple[int, int]


def points(
    depth: np.ndarray,
    intrinsic: np.ndarray,
    pose: np.ndarray,
    *,
    floor_z: float = 0.0,
    max_range: float = math.inf,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """A depth frame (metres along the view axis, ``[H, W]``) taken with ``intrinsic`` (3x3) from ``pose`` (4x4,
    OpenCV camera to the episode's frame) as points of the episode's frame: ``(world, height)``, the points
    ``[3, N]`` and each one's height above the floor at ``floor_z``. Every ``stride``-th pixel each way is read; a
    depth that is not finite, not positive or beyond ``max_range`` is no point."""
    d = np.asarray(depth, np.float64)
    if d.ndim != 2:
        raise ValueError("a depth frame is [H, W]")
    if stride < 1:
        raise ValueError("stride is 1 or more")
    k = np.asarray(intrinsic, np.float64)
    t = np.asarray(pose, np.float64)
    v, u = np.mgrid[0 : d.shape[0] : stride, 0 : d.shape[1] : stride]
    z = d[v, u]
    ok = np.isfinite(z) & (z > 0) & (z <= max_range)
    z, u, v = z[ok], u[ok], v[ok]
    cam = np.stack([(u - k[0, 2]) / k[0, 0] * z, (v - k[1, 2]) / k[1, 1] * z, z])
    world = t[:3, :3] @ cam + t[:3, 3:4]
    return world, world[2] - float(floor_z)


def in_band(height: np.ndarray, band: Sequence[float] = BAND) -> np.ndarray:
    """Which of the points at ``height`` above the floor are in the way: from ``band[0]`` to ``band[1]`` metres,
    both included."""
    return (height >= band[0]) & (height <= band[1])


class FloorMap:
    """The episode's floor map; see the module doc. Cells are indexed ``(i, j)`` = (right, ahead) / ``cell``."""

    def __init__(
        self,
        *,
        cell: float = 0.25,
        floor_z: float = 0.0,
        floor_tolerance: float = 0.1,
        min_height: float = BAND[0],
        max_height: float = BAND[1],
        max_range: float = 5.0,
        stride: int = 4,
    ):
        if cell <= 0 or max_range <= 0 or stride < 1:
            raise ValueError("cell and max_range must be positive, stride 1 or more")
        self.cell, self.floor_z = float(cell), float(floor_z)
        self.floor_tolerance = float(floor_tolerance)
        self.min_height, self.max_height = float(min_height), float(max_height)
        self.max_range, self.stride = float(max_range), int(stride)
        self._free: dict[Cell, int] = {}
        self._occupied: dict[Cell, int] = {}
        self._stood: set[Cell] = set()
        self._blocked: set[Cell] = set()
        self.trail: list[Cell] = []
        self.frames = 0

    # ---- what was seen ----

    def index(self, right: float, ahead: float) -> Cell:
        """The cell of a point of the episode's frame."""
        return (round(float(right) / self.cell), round(float(ahead) / self.cell))

    def centre(self, c: Cell) -> tuple[float, float]:
        return (c[0] * self.cell, c[1] * self.cell)

    def integrate(
        self, depth: np.ndarray, intrinsic: np.ndarray, pose: np.ndarray
    ) -> None:
        """Add one depth frame (metres along the view axis, ``[H, W]``) taken with ``intrinsic`` (3x3) from
        ``pose`` (4x4, OpenCV camera to the episode's frame)."""
        world, height = points(
            depth,
            intrinsic,
            pose,
            floor_z=self.floor_z,
            max_range=self.max_range,
            stride=self.stride,
        )
        cells = np.stack(
            [np.rint(world[0] / self.cell), np.rint(world[1] / self.cell)], axis=1
        ).astype(np.int64)
        floor = np.abs(height) <= self.floor_tolerance
        thing = in_band(height, (self.min_height, self.max_height))
        for mask, into in ((floor, self._free), (thing, self._occupied)):
            if not mask.any():
                continue
            found, counts = np.unique(cells[mask], axis=0, return_counts=True)
            for (i, j), n in zip(found.tolist(), counts.tolist(), strict=True):
                into[(i, j)] = into.get((i, j), 0) + int(n)
        self.frames += 1

    def stand(self, right: float, ahead: float) -> None:
        """The agent is here: the cell is free whatever a frame said."""
        c = self.index(right, ahead)
        self._stood.add(c)
        if not self.trail or self.trail[-1] != c:
            self.trail.append(c)

    def block(
        self, right: float, ahead: float, heading_deg: float, step: float
    ) -> Cell:
        """A move of ``step`` metres from here along ``heading_deg`` (degrees right of the start heading) was
        blocked: the cell it would have reached is occupied, unless the agent has stood in it. Returns that cell."""
        t = math.radians(heading_deg)
        c = self.index(right + step * math.sin(t), ahead + step * math.cos(t))
        self._blocked.add(c)
        return c

    def state(self, c: Cell) -> int:
        if c in self._stood:
            return FREE
        if c in self._blocked or self._occupied.get(c, 0) >= MIN_POINTS:
            return OCCUPIED
        return FREE if self._free.get(c, 0) >= MIN_POINTS else UNKNOWN

    def known(self) -> dict[Cell, int]:
        """Every cell that is not unknown, with its state."""
        cells = set(self._free) | set(self._occupied) | self._stood | self._blocked
        out = {c: self.state(c) for c in cells}
        return {c: s for c, s in out.items() if s != UNKNOWN}

    # ---- where to look next ----

    def frontiers(self, min_cells: int = 2) -> list[dict]:
        """Groups of free cells that touch unknown ones, largest first (a cell the agent stood in is none: it has
        been there, and the floor at its feet is what the camera cannot see): ``{"right", "ahead"}`` (the member
        nearest the group's middle, in metres) and ``"cells"``."""
        known = self.known()
        edge = {
            c
            for c, s in known.items()
            if s == FREE
            and c not in self._stood
            and any((c[0] + di, c[1] + dj) not in known for di, dj in NEIGHBOURS)
        }
        groups: list[list[Cell]] = []
        while edge:
            seed = edge.pop()
            group, todo = [seed], [seed]
            while todo:
                c = todo.pop()
                for di, dj in AROUND:
                    n = (c[0] + di, c[1] + dj)
                    if n in edge:
                        edge.remove(n)
                        group.append(n)
                        todo.append(n)
            groups.append(group)
        out = []
        for group in groups:
            if len(group) < min_cells:
                continue
            mi = sum(c[0] for c in group) / len(group)
            mj = sum(c[1] for c in group) / len(group)
            near = min(group, key=lambda c: ((c[0] - mi) ** 2 + (c[1] - mj) ** 2, c))
            right, ahead = self.centre(near)
            out.append({"right": right, "ahead": ahead, "cells": len(group)})
        return sorted(out, key=lambda f: (-f["cells"], f["right"], f["ahead"]))

    # ---- paths ----

    def nearest_free(self, goal: Cell, within: float) -> Cell | None:
        """The free cell nearest ``goal``, at most ``within`` metres from it."""
        reach = int(math.ceil(within / self.cell))
        best: tuple[float, Cell] | None = None
        for di in range(-reach, reach + 1):
            for dj in range(-reach, reach + 1):
                c = (goal[0] + di, goal[1] + dj)
                d = math.hypot(di, dj) * self.cell
                if d <= within + 1e-9 and self.state(c) == FREE:
                    if best is None or (d, c) < best:
                        best = (d, c)
        return None if best is None else best[1]

    def path(
        self, start: Cell, goal: Cell, *, through_unknown: bool = False
    ) -> list[Cell] | None:
        """The shortest 4-connected path of free cells from ``start`` to ``goal`` (both included), with the fewest
        turns among the shortest; None when the known map has none. ``through_unknown`` lets it cross cells no
        frame has decided, at three times a free cell's cost."""

        def cost(c: Cell) -> float | None:
            s = FREE if c == start else self.state(c)
            if s == FREE:
                return 1.0
            return 3.0 if s == UNKNOWN and through_unknown else None

        if cost(goal) is None:
            return None
        # A search state is a cell and the direction it was entered by: a turn costs a little, so that among
        # equally short paths the straighter one wins (each turn is three actions of the agent).
        first = (start, -1)
        best: dict[tuple[Cell, int], float] = {first: 0.0}
        came: dict[tuple[Cell, int], tuple[Cell, int]] = {}
        heap: list[tuple[float, float, tuple[Cell, int]]] = [(0.0, 0.0, first)]
        limit = 20000
        while heap and limit:
            limit -= 1
            _, g, node = heapq.heappop(heap)
            if g > best.get(node, math.inf):
                continue
            c, came_by = node
            if c == goal:
                out = [c]
                while node in came:
                    node = came[node]
                    out.append(node[0])
                return out[::-1]
            for by, (di, dj) in enumerate(NEIGHBOURS):
                n = (c[0] + di, c[1] + dj)
                step = cost(n)
                if step is None:
                    continue
                g2 = g + step + (0.01 if came_by not in (-1, by) else 0.0)
                key = (n, by)
                if g2 < best.get(key, math.inf):
                    best[key] = g2
                    came[key] = node
                    h = abs(n[0] - goal[0]) + abs(n[1] - goal[1])
                    heapq.heappush(heap, (g2 + h, g2, key))
        return None

    # ---- the picture ----

    def bounds(self, extra: Iterable[Cell] = ()) -> tuple[int, int, int, int]:
        cells = list(self.known()) + list(extra)
        if not cells:
            return (0, 0, 0, 0)
        return (
            min(c[0] for c in cells),
            max(c[0] for c in cells),
            min(c[1] for c in cells),
            max(c[1] for c in cells),
        )

    def render(
        self,
        agent: Sequence[float],
        *,
        pixels: int = 8,
        margin: int = 2,
        marks: Sequence[Sequence[float]] = (),
    ) -> np.ndarray:
        """The map from above as an RGB image, the start heading up: unknown grey, free white, occupied black,
        the agent's trail blue, frontiers green, ``marks`` (points in metres) orange, the agent red with a short
        line along its heading. A darker line every metre; the start has a ring."""
        right, ahead, heading = float(agent[0]), float(agent[1]), float(agent[2])
        here = self.index(right, ahead)
        mark_cells = [self.index(m[0], m[1]) for m in marks]
        i0, i1, j0, j1 = self.bounds([here, (0, 0), *mark_cells])
        i0, i1, j0, j1 = i0 - margin, i1 + margin, j0 - margin, j1 + margin
        w, h = (i1 - i0 + 1) * pixels, (j1 - j0 + 1) * pixels
        img = np.full((h, w, 3), 150, np.uint8)

        def box(c: Cell) -> tuple[slice, slice]:
            x, y = (c[0] - i0) * pixels, (j1 - c[1]) * pixels
            return slice(y, y + pixels), slice(x, x + pixels)

        def dot(c: Cell, colour: Sequence[int], inset: int) -> None:
            ys, xs = box(c)
            img[
                ys.start + inset : ys.stop - inset, xs.start + inset : xs.stop - inset
            ] = colour

        for c, s in self.known().items():
            img[box(c)] = 255 if s == FREE else 0
        per_metre = max(1, round(1.0 / self.cell))
        for i in range(i0, i1 + 1):
            if i % per_metre == 0:
                x = (i - i0) * pixels + pixels // 2
                img[:, x] = (img[:, x] * 0.8).astype(np.uint8)
        for j in range(j0, j1 + 1):
            if j % per_metre == 0:
                y = (j1 - j) * pixels + pixels // 2
                img[y, :] = (img[y, :] * 0.8).astype(np.uint8)
        inset = max(1, pixels // 4)
        for c in self.trail:
            dot(c, (60, 110, 230), inset)
        for f in self.frontiers():
            dot(self.index(f["right"], f["ahead"]), (40, 170, 70), max(1, pixels // 8))
        for c in mark_cells:
            dot(c, (240, 150, 30), max(1, pixels // 8))
        ys, xs = box((0, 0))
        ring = img[ys, xs].copy()
        img[ys, xs] = (200, 60, 200)
        img[ys.start + 1 : ys.stop - 1, xs.start + 1 : xs.stop - 1] = ring[1:-1, 1:-1]
        dot(here, (220, 30, 30), max(1, pixels // 8))
        cx = (here[0] - i0) * pixels + pixels // 2
        cy = (j1 - here[1]) * pixels + pixels // 2
        t = math.radians(heading)
        for r in range(pixels + pixels // 2):
            x, y = round(cx + r * math.sin(t)), round(cy - r * math.cos(t))
            if 0 <= x < w and 0 <= y < h:
                img[y, x] = (220, 30, 30)
        return img

    def summary(self, agent: Sequence[float]) -> dict:
        """The map in numbers: counts, extent in metres, the agent's cell centre, the frontiers."""
        known = self.known()
        i0, i1, j0, j1 = self.bounds()
        here = self.index(agent[0], agent[1])
        return {
            "cell_m": self.cell,
            "free_cells": sum(1 for s in known.values() if s == FREE),
            "occupied_cells": sum(1 for s in known.values() if s == OCCUPIED),
            "extent": {
                "right": [i0 * self.cell, i1 * self.cell],
                "ahead": [j0 * self.cell, j1 * self.cell],
            },
            "agent": {
                "right": here[0] * self.cell,
                "ahead": here[1] * self.cell,
                "heading": float(agent[2]),
            },
            "frontiers": self.frontiers(),
            "frames": self.frames,
        }


def headings(path: Sequence[Cell]) -> list[float]:
    """The heading (degrees right of the start heading) of each move of a 4-connected path."""
    out = []
    for a, b in zip(path, path[1:], strict=False):
        step = (b[0] - a[0], b[1] - a[1])
        if step not in NEIGHBOURS:
            raise ValueError(f"a path moves one cell along an axis, not {step}")
        out.append(math.degrees(math.atan2(step[0], step[1])) % 360)
    return out
