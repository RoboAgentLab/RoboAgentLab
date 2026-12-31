"""What a simulator touches of a reconstructed mesh (``infra/real2sim``): convex pieces that keep its hollows open, and
a measure of how well they stand for it.

MuJoCo collides with the convex hull of a mesh, and the hull of a mug is a mug with a lid. So a mesh is cut (CoACD, as
SceneRig, SimFoundry, LiteReality-Agent, EnRealWorld and EmbodiedSWE do), and since a cut can close what was open, every
one is measured before it is taken (the gates of RoboShadow, LiteReality-Agent, InSpatio-R2S2R, DexAgent):

- ``hollow_kept``: the share of the room inside the hull and well off the mesh that no piece fills;
- ``sticks_out_mm``: how far the pieces are outside of the mesh (the 98th percentile of what is outside);
- ``missed_share``: the share of the solid no piece covers.

A mesh made from pictures is no solid. Its surface can be open, doubled or broken, and it may have walls inside that
nobody sees. :func:`solid` makes one of it on a fine grid: what can be seen from outside from any of many directions is
empty, and everything else is full, but a surface with nothing behind it, which gets the least thickness a collider may
have. The grid also gives the volume, the centre and the inertia.

Needs numpy and scipy; a mesh that is no single hull needs ``coacd`` and ``fast-simplification`` as well
(``services/setup.sh real2sim``), which run in a process of their own with a time limit.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError, cKDTree

from pi_embodied_services.scenes import mesh
from pi_embodied_services.scenes import spec as base
from pi_embodied_services.scenes.mesh import Mesh
from pi_embodied_services.scenes.real2sim import grid, render
from pi_embodied_services.scenes.real2sim.things import Board
from pi_embodied_services.scenes.spec import SpecError

#: Cells along the longest side, and the least and the largest cell (m).
CELLS = 170
CELL = (0.0006, 0.0035)
#: Directions a cell may be seen from.
DIRECTIONS = 192
#: The least thickness of a wall: a tenth over what a colliding shape may have.
WALL = 1.1 * base.DIMENSION[0]
#: Points taken on a mesh's surface.
MOST_SAMPLES = 2e6
#: Parts of the solid smaller than this share of it are crumbs.
CRUMB = 0.01
#: Corners of a piece: under the most the platform takes, since rounding can add some.
CORNERS = 56
#: How far a corner may be from its side's plane: metres, and a share of the length, the smaller. A side is a share of the
#: surface at least, and what belongs to it leans less than this (a cosine); so many are looked for, from so many seeds.
FLAT = (0.001, 0.012)
SIDE, LEANS = 0.015, 0.985
SIDES, SEEDS = 24, 12
#: One hull is enough when the solid fills this share of it, and it sticks out no more than the gate below allows one.
FULL = 0.9
ONE_HULL_OUT = (0.003, 0.02)
#: The gates: the hollows kept, how far out (m, or a share of the length, the larger), the share missed.
HOLLOW_KEPT = 0.85
OUT = (0.004, 0.03)
MISSED = 0.08
#: CoACD from coarse to fine: threshold, most pieces, triangles it is given, its preprocessing's resolution, its search's
#: iterations, and the seconds it has on two cores.
LADDER = (
    (0.05, 32, 6000, 60, 60, 60),
    (0.025, 48, 8000, 70, 60, 75),
    (0.012, 64, 12000, 90, 80, 90),
)
#: What takes too long takes longer yet when it is finer: after a cut that was not done these are tried instead, with less to cut.
QUICK = (0.05, 32, 2500, 40, 30, 60), (0.10, 24, 2500, 40, 30, 60)
#: A finer cut goes on being tried while it betters the score by this.
BETTER = 0.02
#: Said before a cut: it has so much of the processors' time, whatever else they do, so that a busy machine cuts a mesh as an idle one does.
#: The clock ends it only after so many times as long.
_LIMITED = """
import resource, sys
resource.setrlimit(resource.RLIMIT_CPU, (int(sys.argv[4]), int(sys.argv[4]) + 2))
"""
LONGER = 4
_CUT = """
import json, sys
import coacd, fast_simplification, numpy as np
given, out, options = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
with np.load(given, allow_pickle=False) as z:
    v, f = z["v"], z["f"]
most = options.pop("triangles")
if len(f) > most:
    v, f = fast_simplification.simplify(v.astype(np.float32), f.astype(np.int32), target_reduction=1 - most / len(f))
coacd.set_log_level("error")
parts = [np.asarray(p) for p, _ in coacd.run_coacd(coacd.Mesh(v.astype(np.float64), f), seed=0, max_ch_vertex=64, mcts_nodes=16, **options)]
np.savez(out, points=np.concatenate(parts), sizes=[len(p) for p in parts])
"""  # fmt: skip


@dataclass(frozen=True)
class Solid:
    """A mesh as a full body on a grid of cubes. ``distance`` is how far each node is from its surface, negative inside."""

    low: np.ndarray
    cell: float
    distance: np.ndarray
    #: The closed surface of it, triangles turned outwards.
    vertices: np.ndarray
    faces: np.ndarray
    #: The share of the surface that had nothing behind it and was given a thickness.
    sheet_share: float

    @property
    def inside(self) -> np.ndarray:
        return self.distance < 0

    def weigh(self) -> tuple[float, np.ndarray, np.ndarray]:
        """Volume, centre, and the inertia about it of one kilogram of the solid: summed over the tetrahedra between
        its middle and the triangles of its surface."""
        middle = self.vertices.mean(axis=0)
        corners = self.vertices[self.faces] - middle
        volumes = np.einsum("nk,nk->n", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])) / 6  # fmt: skip
        volume = float(volumes.sum())
        total = corners.sum(axis=1)
        centre = volumes @ total / (4 * volume)
        spread = np.einsum("n,ni,nj->ij", volumes, total, total)
        spread += np.einsum("n,nki,nkj->ij", volumes, corners, corners)
        spread = spread / (20 * volume) - np.outer(centre, centre)
        return volume, centre + middle, np.eye(3) * np.trace(spread) - spread


@dataclass(frozen=True)
class Collider:
    pieces: list[Mesh]
    volume: float
    centre: np.ndarray
    #: Of one kilogram, about the centre, along the mesh's axes.
    inertia: np.ndarray
    #: How it was made and what its gates say (the account's numbers).
    account: dict = field(default_factory=dict)


def _directions(n: int) -> np.ndarray:
    """``n`` directions spread evenly over the sphere (a Fibonacci lattice)."""
    i = np.arange(n) + 0.5
    up, turn = np.arccos(1 - 2 * i / n), np.pi * (1 + 5**0.5) * i
    return np.stack([np.cos(turn) * np.sin(up), np.sin(turn) * np.sin(up), np.cos(up)], axis=1)  # fmt: skip


def _seen_from_outside(v: np.ndarray, f: np.ndarray, low, cell: float, shape, directions: int) -> np.ndarray:  # fmt: skip
    """The nodes of the grid that a straight line from outside reaches along one of the directions."""
    middle = (v.min(axis=0) + v.max(axis=0)) / 2
    reach = np.linalg.norm(v - middle, axis=1).max() + 6 * cell
    side = int(np.ceil(3 * reach / cell))
    scale = side / (2 * reach)
    seen = np.zeros(int(np.prod(shape)), bool)
    left = np.arange(len(seen))
    # Millions of them are turned for every direction: single precision is a hundredth of a cell and half the time.
    nodes = np.stack(np.unravel_index(left, shape), axis=1) * cell + low - middle
    nodes = nodes.astype(np.float32)
    for d in _directions(directions):
        a = np.cross(d, [0, 0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0, 0])
        a /= np.linalg.norm(a)
        turn = np.stack([a, np.cross(d, a), d])
        p = (v - middle) @ turn.T
        p[:, :2] = (p[:, :2] + reach) * scale
        nearest, _ = render.draw(p, f, (side, side), parallel=True)
        # Before what any of the four pixels around it shows, or a node just inside of an outline would be seen past it.
        nearest[:-1] = np.minimum(nearest[:-1], nearest[1:])
        nearest[:, :-1] = np.minimum(nearest[:, :-1], nearest[:, 1:])
        across, down, far = (nodes @ way for way in turn.astype(np.float32))
        column, row = (
            np.clip((x + np.float32(reach)) * np.float32(scale), 0, side - 1).astype(np.int32)
            for x in (across, down)
        )  # fmt: skip
        free = far < (nearest.astype(np.float32) - np.float32(0.02 * cell)).ravel()[row * side + column]  # fmt: skip
        seen[left[free]] = True
        left, nodes = left[~free], nodes[~free]
    return seen.reshape(shape)


def _samples(corners: np.ndarray, apart: float) -> tuple[np.ndarray, np.ndarray]:
    """Points on the triangles, about ``apart`` from each other, and the triangle of each."""
    sides = np.roll(corners, -1, axis=1) - corners
    longest = np.linalg.norm(sides, axis=2).argmax(axis=1)
    rows = np.arange(len(corners))
    # Rows of points along each triangle's longest side, up to the corner opposite.
    base, start = sides[rows, longest], corners[rows, longest]
    tip = corners[rows, (longest + 2) % 3] - start
    length = np.linalg.norm(base, axis=1)
    high = np.linalg.norm(np.cross(base, tip), axis=1) / np.maximum(length, 1e-30)
    while (0.5 * (length / apart + 2) * (high / apart + 2)).sum() > MOST_SAMPLES:
        apart *= 1.25
    n = np.stack([np.ceil(length / apart), np.ceil(high / apart)], axis=1).astype(int)
    points, which = [], []
    for along, up in np.unique(np.maximum(n, 1), axis=0):
        mine = np.flatnonzero((np.maximum(n, 1) == (along, up)).all(axis=1))
        for k in range(up + 1):
            steps = max(int(np.ceil(along * (1 - k / up))), 1)
            share = np.linspace(0, 1 - k / up, steps + 1)
            points.append(
                (
                    start[mine][:, None]
                    + share[:, None] * base[mine][:, None]
                    + k / up * tip[mine][:, None]
                ).reshape(-1, 3)
            )
            which.append(np.repeat(mine, steps + 1))
    return np.concatenate(points), np.concatenate(which)


def _off_triangle(p: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """The distance of each point to its triangle."""
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    normal = np.cross(b - a, c - a)
    length = np.linalg.norm(normal, axis=1)
    flat = length > 0
    normal[flat] /= length[flat, None]
    over = np.einsum("nk,nk->n", p - a, normal)
    foot = p - over[:, None] * normal
    within = flat.copy()
    edge = np.full(len(p), np.inf)
    for s, e in ((a, b), (b, c), (c, a)):
        along = e - s
        within &= np.einsum("nk,nk->n", np.cross(along, foot - s), normal) >= 0
        share = np.einsum("nk,nk->n", p - s, along) / np.maximum(np.einsum("nk,nk->n", along, along), 1e-30)  # fmt: skip
        nearest = s + np.clip(share, 0, 1)[:, None] * along
        edge = np.minimum(edge, np.linalg.norm(p - nearest, axis=1))
    return np.where(within, np.abs(over), edge)


def solid(vertices: np.ndarray, faces: np.ndarray, cells: int = CELLS, directions: int = DIRECTIONS) -> Solid:  # fmt: skip
    """The full body a surface stands for, whatever state the surface is in."""
    v = np.asarray(vertices, dtype=np.float64)
    if not len(faces):
        raise SpecError("a mesh without a triangle is no body")
    cell = float(np.clip(np.ptp(v, axis=0).max() / cells, *CELL))
    low = v.min(axis=0) - 4 * cell
    shape = tuple(np.ceil((v.max(axis=0) + 4 * cell - low) / cell).astype(int) + 1)
    if np.prod(shape, dtype=np.float64) > 5e7:
        raise SpecError(f"a mesh of {np.ptp(v, axis=0).max():.3g} m is too large to be one thing")  # fmt: skip
    empty = _seen_from_outside(v, faces, low, cell, shape, directions)
    points, which = _samples(v[faces], 0.7 * cell)
    shell = np.zeros(shape, bool)
    shell[tuple(np.rint((points - low) / cell).astype(int).T)] = True
    near = np.argwhere(ndimage.binary_dilation(shell, iterations=4))
    at = near * cell + low
    _, first = cKDTree(points).query(at)
    off = np.full(shape, 9.0)
    off[tuple(near.T)] = _off_triangle(at, v[faces][which[first]])
    distance = np.where(empty, off, -off)
    # A surface with nothing thick behind it is a sheet: it gets the least thickness. At a thick body's corner what is
    # behind it starts farther off, by the root of three.
    wall = max(WALL, 1.3 * cell)
    core = distance < -0.55 * wall
    behind = 3**0.5 * (0.55 * wall + 1.5 * cell)
    backed = (
        ndimage.distance_transform_edt(~core) * cell < behind if core.any() else core
    )
    sheet = shell & ~backed
    if sheet.any():
        to_sheet = ndimage.distance_transform_edt(~sheet) * cell
        thick = np.minimum(off, to_sheet) - wall / 2
        distance = np.where(to_sheet < 3 * cell, np.minimum(distance, thick), distance)
    distance = np.clip(distance, -4 * cell, 4 * cell)
    parts, n = ndimage.label(distance < 0)
    if not n:
        raise SpecError("a mesh with no surface to speak of is no body")
    sizes = np.bincount(parts.ravel())
    crumbs = np.isin(parts, np.flatnonzero(sizes <= CRUMB * sizes[1:].sum()))
    distance = np.where(crumbs & (parts > 0), cell, distance)
    corners, triangles = grid.surface(distance)
    return Solid(low, cell, distance, corners * cell + low, triangles, float(sheet.sum() / shell.sum()))  # fmt: skip


def _fill(corners: np.ndarray, body: Solid) -> np.ndarray:
    """The nodes a convex shape covers: of every upright line of nodes, those between the planes below and above."""
    planes = ConvexHull(corners).equations
    x, y, z = (
        low + np.arange(n) * body.cell for low, n in zip(body.low, body.distance.shape)
    )
    out = np.zeros(body.distance.shape, bool)
    low, high = corners.min(axis=0) - 1e-9, corners.max(axis=0) + 1e-9
    i, j = (
        np.flatnonzero((x >= low[0]) & (x <= high[0])),
        np.flatnonzero((y >= low[1]) & (y <= high[1])),
    )
    if not len(i) or not len(j):
        return out
    side = (
        x[i, None, None] * planes[:, 0] + y[j, None] * planes[:, 1] + planes[:, 3]
    ).reshape(-1, len(planes))
    up, down = planes[:, 2] > 1e-9, planes[:, 2] < -1e-9
    top = (-side[:, up] / planes[up, 2]).min(axis=1) + 1e-9
    bottom = (-side[:, down] / planes[down, 2]).max(axis=1) - 1e-9
    top[(side[:, ~up & ~down] > 1e-9).any(axis=1)] = -np.inf
    out[np.ix_(i, j)] = ((z >= bottom[:, None]) & (z <= top[:, None])).reshape(
        len(i), len(j), -1
    )
    return out


def measure(pieces: list[Mesh], body: Solid) -> dict:
    """What the gates say of pieces that stand for a solid."""
    covered = np.zeros(body.distance.shape, bool)
    for p in pieces:
        covered |= _fill(p.vertices.astype(np.float64), body)
    around = _fill(
        mesh.few(body.vertices, 200, "the mesh")[0].vertices.astype(np.float64), body
    )
    away = ndimage.distance_transform_edt(~body.inside) * body.cell
    hollow = around & (away > max(0.003, 1.5 * body.cell))
    outside = away[covered & ~body.inside]
    return {
        "pieces": len(pieces),
        "hollow_share": round(float(hollow.sum() / max(around.sum(), 1)), 3),
        "hollow_kept": round(1 - float((hollow & covered).sum() / hollow.sum()), 3) if hollow.sum() > 50 else 1.0,
        "sticks_out_mm": round(float(np.percentile(outside, 98)) * 1000, 1) if len(outside) > 20 else 0.0,
        "missed_share": round(float((body.inside & ~covered).sum() / body.inside.sum()), 3),
    }  # fmt: skip


def good(gates: dict, length: float) -> bool:
    """Whether pieces stand for a mesh of this length (m) well enough."""
    return (
        gates["hollow_kept"] >= HOLLOW_KEPT
        and gates["sticks_out_mm"] <= 1000 * max(OUT[0], OUT[1] * length)
        and gates["missed_share"] < MISSED
    )


def _score(gates: dict) -> float:
    out = max(gates["sticks_out_mm"] - 2, 0)
    return gates["hollow_kept"] - 0.03 * out - 2 * gates["missed_share"] - 0.002 * gates["pieces"]  # fmt: skip


def flattened(points: np.ndarray, off: float) -> np.ndarray:
    """The corners of a convex shape with those of its nearly flat sides put on one plane, each by ``off`` at most.

    A surface from pictures, or from a grid, has no flat side. A thing that stands on corners a hair off one plane is touched
    at others of them in every step, and turns and creeps where it should rest."""
    points = points[ConvexHull(points).vertices]
    hull = ConvexHull(points)
    facets, normals = hull.simplices, hull.equations[:, :3]
    corners = points[facets]
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) / 2  # fmt: skip
    middle = corners.mean(axis=1)
    left, sides = np.ones(len(area), bool), []
    while len(sides) < SIDES:
        best = None
        for seed in np.flatnonzero(left)[np.argsort(-area[left])[:SEEDS]]:
            on = np.arange(len(area)) == seed
            for _ in range(5):
                normal = area[on] @ normals[on]
                normal /= np.linalg.norm(normal)
                height = float(area[on] @ (middle[on] @ normal) / area[on].sum())
                over = points @ normal - height
                now = left & (normals @ normal > LEANS) & (np.abs(over[facets]) <= off).all(axis=1)  # fmt: skip
                if not now.any() or (now == on).all():
                    break
                on = now
            if over.max() <= off and (best is None or area[on].sum() > best[0]):
                best = area[on].sum(), normal, height, on
        if best is None or best[0] < SIDE * area.sum():
            break
        sides.append(best[1:3])
        left &= ~best[3]
    if not sides:
        return points
    ways, heights = np.array([n for n, _ in sides]), np.array([h for _, h in sides])
    near = np.abs(points @ ways.T - heights) <= off
    out = points.copy()
    for i in np.flatnonzero(near.any(axis=1)):
        # On its largest sides, up to three that do not nearly run along each other.
        mine, across = [], np.zeros((0, 3))
        for k in np.flatnonzero(near[i]):
            rest = ways[k] - across.T @ (across @ ways[k])
            if len(mine) < 3 and np.linalg.norm(rest) > 0.25:
                mine.append(k)
                across = np.vstack([across, rest / np.linalg.norm(rest)])
        out[i] += np.linalg.pinv(ways[mine]) @ (heights[mine] - ways[mine] @ points[i])
    return out


def _across(points: np.ndarray) -> np.ndarray:
    """The ways in which a convex shape can be at its thinnest: square to one of its sides, or to two of its edges."""
    hull = ConvexHull(points, qhull_options="QJ")
    ends = np.unique(np.sort(hull.simplices[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)  # fmt: skip
    along = points[ends[:, 1]] - points[ends[:, 0]]
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    one, other = np.triu_indices(len(along), 1)
    square = np.cross(along[one], along[other])
    size = np.linalg.norm(square, axis=1)
    return np.concatenate([hull.equations[:, :3], square[size > 1e-3] / size[size > 1e-3, None]])  # fmt: skip


def thick_enough(points: np.ndarray, least: float = WALL) -> np.ndarray:
    """A convex shape's corners, moved apart across its thinnest way until that is ``least``: once for a plate, twice for a needle."""
    for _ in range(6):
        ways = _across(points)
        widths = np.ptp(points @ ways.T, axis=0)
        thin = int(widths.argmin())
        if widths[thin] >= least:
            break
        over = points @ ways[thin]
        away = np.where(over > (over.max() + over.min()) / 2, 0.5, -0.5)[:, None]
        points = points + away * ways[thin] * (1.001 * least - widths[thin])
    return points


def piece(points: np.ndarray, what: str = "a piece", most: int = CORNERS) -> Mesh:
    """The convex piece of some points as a simulator can use it: flat where it is nearly flat, with corners few enough, and
    thick enough."""
    off = min(FLAT[0], FLAT[1] * float(np.ptp(points, axis=0).max()))
    try:
        points = flattened(np.asarray(points, dtype=np.float64), off)
    except QhullError:
        pass  # points of one plane, which the next line says better
    kept, _ = mesh.few(points, most, what)
    return mesh.hull(thick_enough(kept.vertices.astype(np.float64)), what)


def in_parts(corners: np.ndarray, least: float = WALL) -> list[np.ndarray]:
    """A convex body cut through its middle across each of its own axes: the corners of up to eight parts, which together are the same
    body. What a cut would leave thinner than ``least`` stays whole.

    A simulator says how deep two convex shapes are in each other by one number, wherever they touch. So nothing rights what stands on
    one flat side when it leans, and it rocks and creeps; in parts, each has a number of its own."""
    _, _, ways = np.linalg.svd(corners - corners.mean(axis=0), full_matrices=False)
    out = [corners]
    for way in ways:
        along = corners @ way
        middle = (along.min() + along.max()) / 2
        halved = []
        for part in out:
            two = [_half(part, side * way, side * middle, least) for side in (1, -1)]
            halved += [part] if any(p is None for p in two) else two
        out = halved
    return out


def _half(corners: np.ndarray, way: np.ndarray, height: float, least: float) -> np.ndarray | None:  # fmt: skip
    """The corners of the part of a convex body on the near side of a plane; None when it is thinner than ``least`` anywhere across."""
    points = clipped(corners, way, height)
    try:
        points = points[ConvexHull(points).vertices] if len(points) >= 4 else points
        thin = len(points) < 4 or np.ptp(points @ _across(points).T, axis=0).min() < least  # fmt: skip
    except QhullError:
        return None
    return None if thin else points


def cut(vertices: np.ndarray, faces: np.ndarray, *, threshold: float, most: int, triangles: int, resolution: int, search: int, seconds: float) -> list[np.ndarray]:  # fmt: skip
    """The corners of CoACD's convex pieces, from a process of its own. RuntimeError, with what it said, when it does not
    end in time or ends badly."""
    options = {
        "threshold": threshold,
        "max_convex_hull": most,
        "triangles": triangles,
        "preprocess_resolution": resolution,
        "mcts_iterations": search,
    }
    with tempfile.TemporaryDirectory() as folder:
        given, out = os.path.join(folder, "given.npz"), os.path.join(folder, "out.npz")
        np.savez(given, v=vertices, f=faces)
        try:
            ran = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    _LIMITED + _CUT,
                    given,
                    out,
                    json.dumps(options),
                    str(max(round(2 * seconds), 1)),
                ],  # fmt: skip
                capture_output=True,
                text=True,
                timeout=LONGER * seconds,
                env={"OMP_NUM_THREADS": "2", **os.environ},
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"not done in {seconds:g} s") from None
        if ran.returncode == -signal.SIGXCPU:
            raise RuntimeError(f"not done in {seconds:g} s")
        if "No module named" in ran.stderr:
            raise ImportError(
                "cutting a mesh into convex pieces needs coacd and fast-simplification (services/setup.sh real2sim)"
            )
        if ran.returncode or not os.path.exists(out):
            raise RuntimeError(ran.stderr.strip()[-200:] or f"ended with {ran.returncode}")  # fmt: skip
        with np.load(out, allow_pickle=False) as z:
            return np.split(z["points"], np.cumsum(z["sizes"])[:-1])


def _solid_pieces(parts: list[np.ndarray]) -> list[Mesh]:
    """The pieces of a cut that have a volume to speak of."""
    kept = [p for p in parts if len(p) >= 4 and np.linalg.matrix_rank(p - p.mean(axis=0), tol=1e-5) == 3]  # fmt: skip
    volume = np.array([ConvexHull(p).volume for p in kept])
    return [piece(p) for p, w in zip(kept, volume) if w > 1e-4 * volume.sum()]


def collider(vertices: np.ndarray, faces: np.ndarray, *, cells: int = CELLS, patience: float = 1.0) -> Collider:  # fmt: skip
    """The convex pieces of a mesh: one hull, in parts, where that is as good as the mesh, else the first cut that passes the
    gates, or the best of them. ``patience`` stretches the seconds each cut has."""
    body = solid(vertices, faces, cells)
    length = float(np.ptp(body.vertices, axis=0).max())
    volume, centre, inertia = body.weigh()
    fills = min(volume / ConvexHull(body.vertices).volume, 1.0)
    best = [piece(body.vertices, "the mesh")]
    gates = {"how": "one hull", **measure(best, body)}
    tried = [gates]
    simple = fills > FULL and gates["sticks_out_mm"] <= 1000 * max(ONE_HULL_OUT[0], ONE_HULL_OUT[1] * length)  # fmt: skip
    last, rungs, quick = None, () if simple else LADDER, QUICK
    while rungs:
        (threshold, most, triangles, resolution, search, seconds), *rungs = rungs
        how = f"CoACD {threshold:g}" + ("" if quick else ", coarse")
        try:
            parts = _solid_pieces(
                cut(
                    body.vertices,
                    body.faces,
                    threshold=threshold,
                    most=most,
                    triangles=triangles,
                    resolution=resolution,
                    search=search,
                    seconds=seconds * patience,
                )
            )
        except RuntimeError as e:
            tried.append({"how": how, "failed": str(e)})
            rungs, quick = quick or rungs, ()
            continue
        now = {"how": how, **measure(parts, body)}
        tried.append(now)
        if _score(now) > _score(gates):
            best, gates = parts, now
        stuck = last is not None and _score(now) < _score(last) + BETTER and gates["hollow_kept"] >= HOLLOW_KEPT  # fmt: skip
        if good(now, length) or stuck:
            break
        last = now
    if len(best) == 1:
        best = [mesh.few(p, CORNERS, "a part")[0] for p in in_parts(best[0].vertices.astype(np.float64))]  # fmt: skip
    account = {
        **gates,
        "pieces": len(best),
        "good": good(gates, length),
        "fills_its_hull": round(fills, 3),
        "sheet_share": round(body.sheet_share, 2),
        "volume_cm3": round(volume * 1e6, 1),
        "cell_mm": round(body.cell * 1000, 2),
        "tried": tried,
    }
    return Collider(best, volume, centre, inertia, account)


def of_boards(boards: tuple[Board, ...]) -> Collider:
    """A door's or a drawer's collider: its boards are convex already."""
    pieces = [piece(b.corners(), "a board") for b in boards]
    volumes = np.array([float(np.prod(b.size)) for b in boards])
    centres = np.array([b.centre for b in boards])
    centre = volumes @ centres / volumes.sum()
    inertia = np.zeros((3, 3))
    for b, volume in zip(boards, volumes):
        turn, off = b.pose[:3, :3], b.centre - centre
        spread = turn @ np.diag(b.size**2 / 12) @ turn.T + np.outer(off, off)
        inertia += volume * (np.eye(3) * np.trace(spread) - spread)
    account = {
        "how": "its boards",
        "pieces": len(pieces),
        "hollow_share": 0.0,
        "hollow_kept": 1.0,
        "sticks_out_mm": 0.0,
        "missed_share": 0.0,
        "good": True,
        "volume_cm3": round(float(volumes.sum()) * 1e6, 1),
    }
    return Collider(pieces, float(volumes.sum()), centre, inertia / volumes.sum(), account)  # fmt: skip


def clipped(corners: np.ndarray, normal: np.ndarray, height: float) -> np.ndarray:
    """Points whose hull is the part of a convex body on the near side of a plane, ``x . normal <= height``."""
    over = corners @ normal - height
    a, b = corners[over <= 0], corners[over > 0]
    if not len(b) or not len(a):
        return a
    sa, sb = over[over <= 0], over[over > 0]
    share = (-sa[:, None] / (sb - sa[:, None]))[..., None]
    return np.concatenate([a, (a[:, None] + share * (b - a[:, None])).reshape(-1, 3)])


def _least_overlap(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
    """The way from one convex body to another in which they overlap least, and by how much: 0 or less when they do not."""
    ways = np.concatenate([ConvexHull(a).equations[:, :3], -ConvexHull(b).equations[:, :3]])  # fmt: skip
    over = (a @ ways.T).max(axis=0) - (b @ ways.T).min(axis=0)
    least = int(over.argmin())
    return ways[least], float(over[least])


def cut_back(corners: np.ndarray, others: list[np.ndarray], gap: float = 0.001) -> np.ndarray | None:  # fmt: skip
    """A convex body cut back where it runs into others, which keep their places with ``gap`` (m) around them; None when
    nothing of it is left."""
    for other in others:
        if (other.min(axis=0) > corners.max(axis=0)).any() or (other.max(axis=0) < corners.min(axis=0)).any():  # fmt: skip
            continue
        try:
            way, over = _least_overlap(corners, other)
        except QhullError:
            continue
        if over <= gap:
            continue
        corners = clipped(corners, way, float((other @ way).min()) - gap)
        if len(corners) < 4 or np.linalg.matrix_rank(corners - corners.mean(axis=0), tol=1e-4) < 3:  # fmt: skip
            return None
        corners = corners[ConvexHull(corners).vertices]
    return corners


def slices(vertices: np.ndarray, faces: np.ndarray, along, thick: float = 0.007) -> list[Mesh]:  # fmt: skip
    """The mesh cut across ``along`` into slices ``thick`` long, each slice's hull a piece. For a gripper's finger: the hull
    of the whole finger fills the opening behind its pad, and what is held there would be pushed out."""
    v = np.asarray(vertices, dtype=np.float64)
    along = np.asarray(along, dtype=np.float64) / np.linalg.norm(along)
    height = v @ along
    n = max(round(float(np.ptp(height)) / thick), 1)
    levels = np.linspace(height.min(), height.max(), n + 1)
    a = v[faces][:, [0, 1, 2]].reshape(-1, 3)
    b = v[faces][:, [1, 2, 0]].reshape(-1, 3)
    ha, hb = a @ along, b @ along
    out = []
    for low, high in zip(levels, levels[1:]):
        inside = v[(height >= low) & (height <= high)]
        cuts = []
        for level in (low, high):
            cross = (ha < level) != (hb < level)
            share = (level - ha[cross]) / (hb[cross] - ha[cross])
            cuts.append(a[cross] + share[:, None] * (b[cross] - a[cross]))
        points = np.concatenate([inside, *cuts])
        if len(points) >= 4 and np.linalg.matrix_rank(points - points.mean(axis=0), tol=1e-5) >= 2:  # fmt: skip
            out.append(piece(points, "a slice"))
    return out
