"""The flat parts of a surface, as slabs (``infra/real2sim``).

Planes are found one after another in the points and normals of the fused surface. Each is cut to the outline the surface
really has there. Every place between its seen parts is put to all the pictures: it stays open only where they look through it,
and what a hand, a thing, a shadow or a bare dark top hides is filled. The outline is then cut into convex parts, and each of
them is a slab whose free side is the plane. (Planes for what is flat and pieces for the rest: EmbodiedSWE, StageCraft and
LiteReality-Agent take fused depth apart in this way. HomeBody gives the flat parts of a room it has as a mesh thin boxes, and the
others their hulls.)

An outline is a raster here: rows and columns of small square cells along two directions of its plane.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, cKDTree

from pi_embodied_services.scenes.real2sim.collide import clipped, cut_back
from pi_embodied_services.scenes.real2sim.votes import Votes

#: The side of an outline's cell (m).
CELL = 0.006
#: The most planes, and when to stop: patches left, and square metres left within REACH (m) of the work.
PLANES, LEAST_PATCHES, LEAST_AREA, REACH = 30, 200, 0.004, 0.6
#: Hypotheses for a plane, the points they are judged on, how near these are (m) and how alike the normals.
TRIED, JUDGED, NEAR, ALIKE = 3000, 24_000, 0.006, 0.94
#: A plane that leans less than this (degrees) is made level, and one this near to 0 (m) is the board.
LEVEL, BOARD = 3.0, 0.007
#: Slabs are this thick below their free side, the board's more (m).
THICK, BOARD_THICK = 0.020, 0.030
#: A part of an outline that counts (m2), the least that counts farther than BESIDE from the work, and how far that may be (m).
PART, FAR_PART, BESIDE, FARTHEST = 0.004, 0.02, 0.15, 0.9
#: An opening stays one when it is this large (m2) and this share of it is looked through or, in a level plane, shows something
#: DEEPER (m) down.
OPENING, OPEN_SHARE, DEEPER = 0.0015, 0.6, 0.030
#: An outline is convex enough when no notch is this deep (cells) or its hull has no more than this over it (m2).
NOTCH, OVER = 1.5, 2e-4
#: Cuts of a cut of a cut.
DEEPEST = 9
#: The room a slab leaves around a thing that stands through it (m).
ROOM = 0.003
#: A wall takes what the depth makes stand out of it by this much (m), one this large does (m2).
BEFORE_WALL, WALL = 0.030, 0.12

_SQUARE = np.ones((3, 3), bool)


@dataclass(frozen=True)
class Patches:
    """A surface as points: the middle, the normal and the area of what lies in each small cube."""

    at: np.ndarray
    normal: np.ndarray
    area: np.ndarray
    #: How far each is from where the grippers and the things go (m).
    near: np.ndarray

    def __len__(self) -> int:
        return len(self.at)


@dataclass
class Flat:
    normal: np.ndarray
    #: How far along the normal the plane is from the origin (m).
    height: float
    level: bool
    lean_deg: float
    area: float
    off_rms: float
    nearest: float
    #: The corners of its slabs.
    slabs: list[np.ndarray] = field(default_factory=list)

    def account(self) -> dict:
        return {
            "normal": np.round(self.normal, 4).tolist(),
            "at_m": round(self.height, 4),
            "lean_deg": round(self.lean_deg, 2),
            "level": self.level,
            "area_m2": round(self.area, 3),
            "flat_to_mm": round(self.off_rms * 1000, 1),
            "nearest_m": round(self.nearest, 3),
            "pieces": len(self.slabs),
        }


def across(normal: np.ndarray) -> np.ndarray:
    """Two unit directions in a plane (2, 3); x and y for a level one."""
    first = np.cross([0, 1.0, 0] if abs(normal[1]) < 0.9 else [1.0, 0, 0], normal)
    first /= np.linalg.norm(first)
    return np.stack([first, np.cross(normal, first)])


class Raster:
    """Cells of a plane, which begin at ``low``."""

    def __init__(self, low: np.ndarray, high: np.ndarray, cell: float = CELL):
        self.low, self.cell = low - 10 * cell, cell
        self.shape = tuple(np.ceil((high - low) / cell).astype(int) + 21)

    def cells(self, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The cells of places (N, 2), and which of these are on the raster."""
        ij = np.floor((at - self.low) / self.cell).astype(int)
        return ij, ((ij >= 0) & (ij < self.shape)).all(axis=1)

    def marked(self, at: np.ndarray) -> np.ndarray:
        out = np.zeros(self.shape, bool)
        ij, on = self.cells(at)
        out[tuple(ij[on].T)] = True
        return out

    def of(self, values: np.ndarray, at: np.ndarray) -> np.ndarray:
        """The values of the cells some places are in; 0 off the raster."""
        ij, on = self.cells(at)
        out = np.zeros(len(at), values.dtype)
        out[on] = values[tuple(ij[on].T)]
        return out

    def middles(self, mask: np.ndarray) -> np.ndarray:
        return (np.argwhere(mask) + 0.5) * self.cell + self.low

    def filled(self, at: np.ndarray, room: float = 0.0) -> np.ndarray:
        """The cells whose middles lie in the hull of some places, or within ``room`` of it."""
        out = np.zeros(self.shape, bool)
        if len(at) < 3 or np.linalg.matrix_rank(at - at.mean(axis=0), tol=1e-6) < 2:
            return self.marked(at)
        edges = ConvexHull(at).equations
        a, b = (self.cells(x[None])[0][0] for x in (at.min(axis=0) - room, at.max(axis=0) + room))  # fmt: skip
        a, b = np.maximum(a, 0), np.minimum(b + 1, self.shape)
        if (b <= a).any():
            return out
        x, y = ((np.arange(i, j) + 0.5) * self.cell + o for i, j, o in zip(a, b, self.low))  # fmt: skip
        off = x[:, None, None] * edges[:, 0] + y[None, :, None] * edges[:, 1] + edges[:, 2]  # fmt: skip
        out[a[0] : b[0], a[1] : b[1]] = off.max(axis=2) <= room
        return out

    def area(self, mask: np.ndarray) -> float:
        return float(mask.sum()) * self.cell**2


# ---------------------------------------------------------------------------
# An outline cut into convex parts


def _edge(mask: np.ndarray) -> tuple[np.ndarray, ConvexHull]:
    """The corners of cells that lie at a mask's edge, and the hull of them."""
    full = np.pad(mask, 1).astype(np.int8)
    around = full[1:, 1:] + full[:-1, 1:] + full[1:, :-1] + full[:-1, :-1]
    at = np.argwhere((around > 0) & (around < 4))
    return at, ConvexHull(at)


def _trimmed(mask: np.ndarray, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A mask without the empty rows and columns around it, and where it begins now."""
    (rows,), (cols,) = np.nonzero(mask.any(axis=1)), np.nonzero(mask.any(axis=0))
    return mask[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1], at + [rows[0], cols[0]]


def convex_parts(mask: np.ndarray, cell: float) -> list[np.ndarray]:
    """The corners (K, 2; in cells, in order) of convex shapes that stand for a mask: cut at its deepest notch along the line
    that leaves the least outside, and each part again."""
    out = []
    parts, n = ndimage.label(mask)
    left = [(*_trimmed(parts == i, np.zeros(2, int)), 0) for i in range(1, n + 1)]
    while left:
        part, at, depth = left.pop()
        if part.sum() * cell**2 < OVER:
            continue
        edge, hull = _edge(part)
        deep = -(edge @ hull.equations[:, :2].T + hull.equations[:, 2]).max(axis=1)
        whole = (ndimage.binary_fill_holes(part) == part).all()
        enough = deep.max() < NOTCH or (hull.volume - part.sum()) * cell**2 < OVER
        if (whole and enough) or depth > DEEPEST:
            out.append(hull.points[hull.vertices] + at)
            continue
        cut = _best_cut(part, edge[int(deep.argmax())], cell)
        if cut is None:
            out.append(hull.points[hull.vertices] + at)
            continue
        left += [(*_trimmed(p, at), depth + 1) for p in cut]
    return out


def _best_cut(part: np.ndarray, at: np.ndarray, cell: float) -> list[np.ndarray] | None:
    """The parts a line through a corner of cells leaves, by the best of twelve lines."""
    rows, cols = np.indices(part.shape) + 0.5
    best, least = None, math.inf
    for angle in np.radians(np.arange(0, 180, 15)):
        side = (rows - at[0]) * math.cos(angle) + (cols - at[1]) * math.sin(angle) >= -1e-9  # fmt: skip
        found, cost = [], 0.0
        for half in (part & side, part & ~side):
            parts, n = ndimage.label(half)
            for i in range(1, n + 1):
                p = parts == i
                holes = ndimage.label(~np.pad(p, 1), _SQUARE)[1] - 1
                cost += (_edge(p)[1].volume - p.sum()) * cell**2 + 1e-4 + 0.02 * holes
                found.append(p)
        if len(found) > 1 and cost < least:
            best, least = found, cost
    return best


# ---------------------------------------------------------------------------
# Planes


def _largest(p: Patches, weight: np.ndarray, seed: int):
    """The plane with the most surface: hypotheses from single points with their normals, then the points near the best
    one. Its normal, a point of it, and which patches are on it."""
    rng = np.random.default_rng(seed)
    n = len(p)
    tried = rng.choice(n, min(TRIED, n), replace=False, p=weight / weight.sum())
    some = rng.choice(n, min(JUDGED, n), replace=False)
    at, normal, w = p.at[some], p.normal[some], weight[some]
    votes = []
    for part in np.array_split(tried, len(tried) // 500 + 1):
        off = at @ p.normal[part].T - np.einsum("nk,nk->n", p.at[part], p.normal[part])
        on = (np.abs(off) < NEAR) & (normal @ p.normal[part].T > ALIKE)
        votes.append(w @ on)
    first = tried[int(np.concatenate(votes).argmax())]
    normal, middle = p.normal[first], p.at[first]
    for near in (0.012, 0.008, NEAR, NEAR):
        on = (np.abs((p.at - middle) @ normal) < near) & (p.normal @ normal > 0.9)
        if on.sum() < 30:
            return None
        w = weight[on]
        middle = w @ p.at[on] / w.sum()
        spread = (p.at[on] - middle) * np.sqrt(w)[:, None]
        new = np.linalg.eigh(spread.T @ spread)[1][:, 0]
        normal = new if new @ normal > 0 else -new
    return normal, middle, on


def _outline(raster: Raster, on: np.ndarray, soles: list[np.ndarray], board: np.ndarray) -> np.ndarray:  # fmt: skip
    """The cells where the surface was seen, those under what stands there, and those the board's outlines say."""
    mask = raster.marked(on)
    if len(board):
        mask |= ndimage.binary_closing(raster.marked(board), np.ones((5, 5)))
    for sole in soles:
        mask |= raster.filled(sole)
    return ndimage.binary_closing(ndimage.binary_dilation(mask, _SQUARE), np.ones((7, 7)))  # fmt: skip


def _filled_between(raster: Raster, mask: np.ndarray, votes: Votes, plane: Flat, together: bool):  # fmt: skip
    """An outline with what lies between its seen parts, where no picture looks through; and the cells they do look through.
    ``together`` when all its parts are of one board."""
    parts, n = ndimage.label(mask)
    large = [i for i in range(1, n + 1) if raster.area(parts == i) > PART]
    if not large:
        return mask, np.zeros_like(mask)
    hull = np.zeros_like(mask)
    for some in [np.isin(parts, large)] if together else [parts == i for i in large]:
        hull |= raster.filled(raster.middles(some))
    wanted = hull & ~mask
    places = raster.middles(wanted) @ across(plane.normal) + plane.normal * plane.height
    say = votes.ask(places)
    opened = np.zeros_like(mask)
    opened[wanted] = (say.through >= 2) & (say.through > 1.5 * say.there)
    opened = ndimage.binary_dilation(ndimage.binary_opening(opened, _SQUARE), _SQUARE)
    return ndimage.binary_opening(mask | wanted & ~opened, _SQUARE), opened


def _without_hidden_holes(raster: Raster, part: np.ndarray, opened: np.ndarray, deep: np.ndarray) -> np.ndarray:  # fmt: skip
    """An outline without its holes, but for those that are looked through or have something deeper in them."""
    holes, n = ndimage.label(ndimage.binary_fill_holes(part) & ~part)
    out = part.copy()
    for i in range(1, n + 1):
        hole = holes == i
        if raster.area(hole) <= OPENING or (opened | deep)[hole].mean() <= OPEN_SHARE:
            out |= hole
    return out


def through(plane: Flat, thick: float, solids: list[np.ndarray]) -> list[np.ndarray]:
    """What of the things' convex pieces is in a slab. What only rests on a level one, or has sunk a little into it, is not:
    a thing on a shelf stays there, and one a plane runs through gets a hole."""
    out = []
    for piece in solids:
        over = piece @ plane.normal - plane.height
        if over.min() > -0.001 or over.max() < -thick or (plane.level and over.min() > -0.015):  # fmt: skip
            continue
        cut = clipped(clipped(piece, plane.normal, plane.height), -plane.normal, thick - plane.height)  # fmt: skip
        if len(cut) >= 3:
            out.append(cut)
    return out


def slabs(p: Patches, votes: Votes, *, standing: list[tuple[float, np.ndarray]] = (), board: np.ndarray | None = None, solids: list[np.ndarray] = ()) -> tuple[list[Flat], np.ndarray]:  # fmt: skip
    """The planes of a surface with their slabs, and which patches none of them has. ``standing`` is what stands somewhere:
    the height of its foot and the foot's points (N, 2); ``board`` the places of z = 0 that the pictures say are the board;
    ``solids`` the convex pieces of the things."""
    board = np.zeros((0, 2)) if board is None else board
    # What no slab stands for, and of that what was not tried yet: a plane too small for a slab is left to the pieces.
    left, untried = np.ones(len(p), bool), np.ones(len(p), bool)
    out = []
    for turn in range(PLANES):
        rows = np.flatnonzero(untried)
        if len(rows) < LEAST_PATCHES or p.area[untried & (p.near < REACH)].sum() < LEAST_AREA:  # fmt: skip
            break
        rest = Patches(p.at[rows], p.normal[rows], p.area[rows], p.near[rows])
        got = _largest(rest, rest.area * (1 + 3 * (rest.near < 0.25)), turn)
        if got is None:
            break
        normal, middle, first = got
        untried[rows[first]] = False
        lean = math.degrees(math.acos(min(abs(normal[2]), 1.0)))
        level = bool(lean < LEVEL and normal[2] > 0)
        if level:
            normal = np.array([0, 0, 1.0])
        on = (np.abs((rest.at - middle) @ normal) < 0.009) & (rest.normal @ normal > 0.85)  # fmt: skip
        if on.sum() < 40:
            continue
        height = float(np.median(rest.at[on] @ normal))
        if level and abs(height) < BOARD:
            height = 0.0
        off = rest.at[on] @ normal - height
        plane = Flat(normal, height, level, lean, float(rest.area[on].sum()), float(np.sqrt(np.average(off**2, weights=rest.area[on]))), float(rest.near[on].min()))  # fmt: skip
        raster, mask = _cut_out(plane, rest, on, votes, standing, board, solids)
        if not plane.slabs:
            continue
        out.append(plane)
        off = np.abs(rest.at @ normal - height)
        used = first | ((off < 0.012) & (rest.normal @ normal > 0.75))
        if not level and plane.area > WALL:
            within = raster.of(ndimage.binary_dilation(mask, np.ones((5, 5))), rest.at @ across(normal).T)  # fmt: skip
            used |= within & (off < BEFORE_WALL) & (rest.normal @ normal > 0.5)
        left[rows[used]] = untried[rows[used]] = False
    return _without_doubles(out), left


def _cut_out(plane: Flat, p: Patches, on: np.ndarray, votes: Votes, standing, board, solids) -> tuple[Raster, np.ndarray]:  # fmt: skip
    """Gives a plane its slabs, and says where its outline is."""
    axes = across(plane.normal)
    flat = p.at[on] @ axes.T
    is_board = plane.level and plane.height == 0.0
    near = cKDTree(flat)
    soles = [xy @ axes[:, :2].T for low, xy in standing if plane.level and abs(low - plane.height) < (0.03 if is_board else 0.02)]  # fmt: skip
    soles = [s for s in soles if len(s) > 3 and near.query(s)[0].min() < 0.10]
    marks = board @ axes[:, :2].T if is_board else np.zeros((0, 2))
    every = np.concatenate([flat, *soles, marks])
    raster = Raster(every.min(axis=0), every.max(axis=0))
    mask = _outline(raster, flat, soles, marks)
    mask, opened = _filled_between(raster, mask, votes, plane, is_board)
    deep = np.zeros_like(mask)
    if plane.level:
        beneath = p.at[p.at[:, 2] < plane.height - DEEPER] @ axes.T
        deep = ndimage.binary_closing(raster.marked(beneath), np.ones((5, 5)))
    thick = BOARD_THICK if is_board else THICK
    inside = [] if is_board else through(plane, thick, solids)
    parts, n = ndimage.label(mask)
    whose = raster.of(parts, flat)
    for i in range(1, n + 1):
        area = raster.area(parts == i)
        nearest = p.near[on][whose == i].min() if (whose == i).any() else math.inf
        if area < PART or (area < FAR_PART and nearest > BESIDE) or nearest > FARTHEST:
            continue
        part = _without_hidden_holes(raster, parts == i, opened, deep)
        part = ndimage.binary_erosion(part, _SQUARE)
        for piece in inside:
            # A cell reaches past its middle by half its diagonal.
            part &= ~raster.filled(piece @ axes.T, ROOM + 0.71 * raster.cell)
        for corners in convex_parts(part, raster.cell):
            top = (corners * raster.cell + raster.low) @ axes + plane.normal * plane.height  # fmt: skip
            slab = cut_back(np.concatenate([top, top - plane.normal * thick]), inside)
            if slab is not None:
                plane.slabs.append(slab)
    return raster, mask


def _without_doubles(planes: list[Flat]) -> list[Flat]:
    """A small steep patch a little before or behind a large one that is nearly parallel to it is that one, badly
    measured."""

    def doubles(a: Flat, b: Flat) -> bool:
        if a is b or a.level or b.level or a.area > min(0.12, 0.2 * b.area) or a.normal @ b.normal < 0.95:  # fmt: skip
            return False
        apart = abs(np.median(np.concatenate(a.slabs) @ b.normal - b.height))
        return apart < (0.10 if a.area < 0.05 else 0.04)

    return [a for a in planes if not any(doubles(a, b) for b in planes)]
