"""The shapes a thing may have (``infra/real2sim``): whole meshes, made from its cut-outs by SAM 3D Objects.

A picture shows one side of a thing, and the model that adds the rest draws another shape at every try. So several lots are
drawn from every cut-out, at first as coarse shapes only, which takes seconds. Each comes with a place in the world, for
the model was given the depth, and is held against all the pictures that show the thing and against what the depth
measured of it, not against the picture it was made from alone: that one nearly every lot fits. The best are worked out as
meshes. Which of those it is, and where exactly, is for the stage that puts them in their place (``place.py``).

Two kinds of shapes are not made like this. The boards of a door or a drawer were measured, and they are its shape. And
of what is too flat for a depth to show, a cable or a slip of paper, the outline is laid on what it lies on: a cord as thick as
it is wide, anything else as thin as a sheet.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, cKDTree

from pi_embodied_services.scenes.real2sim import grid, render, rigid
from pi_embodied_services.scenes.real2sim.capture import Recording
from pi_embodied_services.scenes.real2sim.cutouts import CutOut
from pi_embodied_services.scenes.real2sim.guess import WIDE, Guess
from pi_embodied_services.scenes.real2sim.labels import Labels
from pi_embodied_services.scenes.real2sim.outlines import LEAST, as_seen_by, phase
from pi_embodied_services.scenes.real2sim.placed import Shape, fewer
from pi_embodied_services.scenes.real2sim.things import Thing
from pi_embodied_services.scenes.real2sim.track import Way
from pi_embodied_services.utils.rpc.http_rpc import HttpRpcClient
from pi_embodied_services.utils.rpc.rpc_client import RpcError

#: Lots drawn from each cut-out, the shapes that are worked out, and the score past which no more lots are drawn.
SEEDS, KEEP, ENOUGH = 2, 2, 0.78
#: A lot loses this much for every hundredth of its size that the measured points lie off it, up to so many.
OFF, OFF_AT_MOST = 1.5, 0.2
#: What is taken for the distance of the measured points where there are none.
UNMEASURED = 0.1
#: So many pictures are enough to judge a shape: those of the thing where it stood at first, then those of its first hold, and so on.
ENOUGH_LOOKS = 8
#: Measured points of a picture that lots are held against, and that a cut-out without a depth gets its own from.
MEASURED, LAID = 800, 6000
#: The pixels of an outline that need a depth, and the share of a cut-out that has one if the camera measures any.
WITH_DEPTH, OWN_DEPTH = 50, 0.2
#: Triangles of a shape, and the share of a mesh's surface below which a part of it is a crumb.
TRIANGLES, CRUMB = 200_000, 0.01
#: What is laid down: how wide a cord is at most, how thick one is, and how thick anything else (m).
CORD, CORD_THICK, SHEET_THICK = 0.014, (0.002, 0.010), 0.0016
#: A thing is not laid down from a picture that looks along the board, nor when it would be larger than this (m).
FROM_ABOVE, LARGEST = 0.12, 1.2
#: The colour of measured boards that no picture shows.
GREY = 160


@dataclass(frozen=True)
class Candidate:
    """A shape a thing may have, and where the picture it was made from has it."""

    shape: Shape
    #: The recording's world from the shape's frame, as the thing stood at first.
    pose: np.ndarray
    #: ``sam-3d-objects``, ``boards`` or ``outline``.
    how: str
    #: What the pictures say of it, 1 at best.
    score: float = 0.0
    account: dict = field(default_factory=dict)


class Modeller:
    """SAM 3D Objects, asked of the service ``components/sam3d_server.py``."""

    def __init__(self, url: str):
        self._client = HttpRpcClient(url)

    @property
    def name(self) -> str:
        return self._client.call("shape.info")["model"]

    def _ask(self, method: str, cut: CutOut, depth: np.ndarray, seed: int) -> dict:
        asked = {"rgb": cut.rgb, "mask": cut.mask, "depth": depth, "K": cut.K, "seed": seed}  # fmt: skip
        return self._client.call(method, kwargs=asked, timeout_s=600)

    def sample(self, cut: CutOut, depth: np.ndarray, seed: int) -> tuple[np.ndarray, float]:  # fmt: skip
        """A coarse shape: the middles of its cells, in the cut-out's camera, and how large a cell is."""
        got = self._ask("shape.sample", cut, depth, seed)
        return got["points"].astype(np.float64), float(got["cell"].max())

    def mesh(self, cut: CutOut, depth: np.ndarray, seed: int) -> tuple[Shape, np.ndarray]:  # fmt: skip
        """The same shape as a mesh in its own frame, and the cut-out's camera from that."""
        got = self._ask("shape.mesh", cut, depth, seed)
        return Shape(got["vertices"].astype(np.float64), got["faces"].astype(np.int64), got["colours"]), got["pose"]  # fmt: skip


# ---------------------------------------------------------------------------
# What the pictures say of a shape


@dataclass(frozen=True)
class _Look:
    """A picture that shows the thing, made smaller."""

    #: The camera from the world, as the thing sees it.
    eye: np.ndarray
    K: np.ndarray
    #: The thing's pixels, and those that say nothing of it, for something else is before it.
    mask: np.ndarray
    other: np.ndarray
    #: What its depth measured of the thing, in the world.
    points: np.ndarray


class Evidence:
    """All the pictures that show one thing, and what they say of a shape it might have."""

    #: The width pictures are looked at in.
    LOOKED = WIDE // 2

    def __init__(self, recording: Recording, labels: Labels, thing: Thing, way: Way):
        looks: dict[int, list[_Look]] = {}
        for p in recording.pictures:
            if p.index not in labels.of:
                continue
            at = phase(way, thing, p.time_s)
            w, h = p.camera.size
            mask = labels.shows(p.index, thing.name)
            if at is None or mask.sum() < max(LEAST * (w / WIDE) ** 2, 4):
                continue
            q = as_seen_by(way, recording, p)
            depth = recording.depth(p)
            points = np.zeros((0, 3)) if depth is None else self._measured(mask, depth, p.camera.K, q.cam2world)  # fmt: skip
            step = max(round(w / self.LOOKED), 1)
            K = p.camera.K / [[step], [step], [1]]
            other = (labels.of[p.index] > 0) & ~mask
            look = _Look(rigid.inverse(q.cam2world), K, mask[::step, ::step], other[::step, ::step], points)  # fmt: skip
            looks.setdefault(at, []).append(look)
        # A hold is counted on from the one before it: whatever a thing did in between, the later ones have it somewhere else.
        self.looks: list[_Look] = []
        for at in sorted(looks):
            self.looks += looks[at] if len(self.looks) < ENOUGH_LOOKS else []
        rng = np.random.default_rng(0)
        self.points = [x.points[rng.permutation(len(x.points))[:MEASURED]] for x in self.looks]  # fmt: skip

    @staticmethod
    def _measured(mask: np.ndarray, depth: np.ndarray, K: np.ndarray, cam2world: np.ndarray) -> np.ndarray:  # fmt: skip
        """What a depth has under a mask, without its rim."""
        inside = ndimage.binary_erosion(mask, np.ones((5, 5))) & (depth > 0)
        rows, cols = np.nonzero(inside)
        kept = np.random.default_rng(0).permutation(len(rows))[:LAID]
        rows, cols = rows[kept], cols[kept]
        z = depth[rows, cols].astype(np.float64)
        return rigid.put(cam2world, np.column_stack([(cols - K[0, 2]) / K[0, 0] * z, (rows - K[1, 2]) / K[1, 1] * z, z]))  # fmt: skip

    @property
    def measured(self) -> np.ndarray:
        """All of the thing that any depth measured."""
        return np.concatenate([x.points for x in self.looks]) if self.looks else np.zeros((0, 3))  # fmt: skip

    def judge(self, points: np.ndarray, apart: float) -> tuple[float, float]:
        """How well a shape, as points of its surface no further than ``apart`` from each other, agrees with the outlines, 0 to 1
        (without the worst fifth of the pictures), and how far the measured points are off it as a share of its size."""
        overlap = [self._overlap(look, points, apart) for look in self.looks]
        near, size = cKDTree(points), max(float(np.ptp(points, axis=0).max()), 1e-3)
        off = [float(np.median(near.query(x)[0])) / size for x in self.points if len(x) >= WITH_DEPTH]  # fmt: skip
        agree = float(np.mean(sorted(overlap)[len(overlap) // 5 :])) if overlap else 0.0
        return agree, float(np.median(off)) if off else UNMEASURED

    @staticmethod
    def _overlap(look: _Look, points: np.ndarray, apart: float) -> float:
        at = render.in_pixels(rigid.put(look.eye, points), look.K)
        at = at[at[:, 2] > 0.03]
        h, w = look.mask.shape
        drawn = np.zeros((h, w), bool)
        if len(at):
            col, row = np.rint(at[:, :2]).astype(int).T
            on = (col >= 0) & (row >= 0) & (col < w) & (row < h)
            drawn[row[on], col[on]] = True
            # The pixels between the points are the shape's as well.
            gap = look.K[0, 0] * apart / float(np.median(at[:, 2]))
            by = int(np.clip(math.ceil(gap / 2) + 1, 1, 12))
            drawn = ndimage.binary_closing(np.pad(drawn, by + 1), np.ones((3, 3)), by)[by + 1 : -by - 1, by + 1 : -by - 1]  # fmt: skip
        counted = (drawn | look.mask) & ~look.other
        return float((drawn & look.mask).sum() / max(counted.sum(), 1))


def _score(overlap: float, off: float) -> float:
    return overlap - OFF * min(off, OFF_AT_MOST)


# ---------------------------------------------------------------------------
# Lots


def depth_for(cut: CutOut, measured: np.ndarray) -> np.ndarray:
    """The depth of a cut-out for the model: its own; or, of a camera that measures none, what the other pictures measured of
    the thing, else the distance that is thought to be at. A cut-out of a hold brings that of the pads."""
    if cut.hold or (cut.depth > 0).mean() >= OWN_DEPTH:
        return cut.depth
    side = len(cut.mask)
    coarse = max(side // 256, 1)
    n = side // coarse
    at = render.in_pixels(rigid.put(rigid.inverse(cut.camera), measured), cut.K)
    at = at[at[:, 2] > 0.05]
    col, row = np.floor((at[:, :2] + 0.5) / coarse).astype(int).T
    on = (col >= 0) & (row >= 0) & (col < n) & (row < n)
    far = np.full((n, n), np.inf)
    np.minimum.at(far, (row[on], col[on]), at[on, 2])
    # What lies behind the nearest around it is of the other side; and between the points there is a surface.
    far[far > 1.02 * ndimage.minimum_filter(far, 5)] = np.inf
    near = ndimage.minimum_filter(far, 7)
    laid = np.where(np.isfinite(far), far, near).repeat(coarse, axis=0).repeat(coarse, axis=1)  # fmt: skip
    laid = np.pad(laid, (0, side - n * coarse), mode="edge")
    known = cut.mask & np.isfinite(laid)
    fill = float(np.median(laid[known])) if known.sum() >= WITH_DEPTH else cut.far
    return np.where(cut.mask, np.where(known, laid, fill), 0.0).astype(np.float32)


@dataclass(frozen=True)
class _Lot:
    cut: int
    seed: int
    overlap: float
    off: float
    size: float

    @property
    def score(self) -> float:
        return _score(self.overlap, self.off)


def _drawn(modeller: Modeller, cuts: list[CutOut], depths: list[np.ndarray], evidence: Evidence, seeds: int) -> list[_Lot]:  # fmt: skip
    """The coarse shapes, the best first. When all the pictures agree with one, no more are drawn."""
    lots, failed = [], None
    for seed in range(seeds):
        if lots and max(x.score for x in lots) > ENOUGH:
            break
        for n, (cut, depth) in enumerate(zip(cuts, depths)):
            if (depth[cut.mask] > 0).sum() < WITH_DEPTH:
                continue
            try:
                points, apart = modeller.sample(cut, depth, seed)
            except RpcError as e:
                # An answer that says no: another lot may do. No answer at all is something else.
                if e.server_traceback is None:
                    raise
                failed = e
                continue
            world = rigid.put(cut.camera, points)
            lots.append(_Lot(n, seed, *evidence.judge(world, apart), float(np.ptp(world, axis=0).max())))  # fmt: skip
    if failed is not None and not lots:
        raise failed
    return sorted(lots, key=lambda x: (-x.score, x.seed, x.cut))


def tidied(vertices: np.ndarray, faces: np.ndarray, colours: np.ndarray) -> Shape:
    """A mesh without corners that are one, triangles that are none and crumbs beside it, turned outwards."""
    _, first, same = np.unique(np.round(vertices, 6), axis=0, return_index=True, return_inverse=True)  # fmt: skip
    v, rgb, f = vertices[first], colours[first], same.reshape(-1)[faces]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    f = f[np.unique(np.sort(f, axis=1), axis=0, return_index=True)[1]]
    if not len(f):
        return Shape(v[:0], f, rgb[:0])
    edges = np.concatenate([f[:, :2], f[:, 1:]])
    part = connected_components(coo_array((np.ones(len(edges)), edges.T), (len(v),) * 2), directed=False)[1][f[:, 0]]  # fmt: skip
    corners = v[f]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    area = np.bincount(part, np.linalg.norm(normal, axis=1))
    f = f[area[part] >= CRUMB * area.sum()]
    used, f = np.unique(f, return_inverse=True)
    v, rgb, f = v[used], rgb[used], f.reshape(-1, 3)
    if np.einsum("ni,ni->", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])) < 0:
        f = f[:, ::-1]
    return Shape(v, f, rgb)


def _worked_out(modeller: Modeller, cut: CutOut, depth: np.ndarray, lot: _Lot, name: str) -> Candidate:  # fmt: skip
    raw, camera_from = modeller.mesh(cut, depth, lot.seed)
    shape = tidied(raw.vertices, raw.faces, raw.colours)
    v, f, nearest = fewer(shape.vertices, shape.faces, TRIANGLES)
    account = {
        "picture": name,
        "seed": lot.seed,
        "overlap": round(lot.overlap, 3),
        "off_share": round(lot.off, 3),
        "size_m": round(lot.size, 4),
    }
    return Candidate(Shape(v, f, shape.colours[nearest]), cut.camera @ camera_from, "sam-3d-objects", lot.score, account)  # fmt: skip


# ---------------------------------------------------------------------------
# Shapes that are not drawn


def of_boards(thing: Thing) -> Candidate:
    """A door or a drawer: the boards it was measured to be, where they are."""
    v, f, n = [], [], 0
    for board in thing.boards:
        corners = board.corners()
        hull = ConvexHull(corners)
        out = np.einsum("ni,ni->n", np.cross(corners[hull.simplices[:, 1]] - corners[hull.simplices[:, 0]], corners[hull.simplices[:, 2]] - corners[hull.simplices[:, 0]]), hull.equations[:, :3]) > 0  # fmt: skip
        v.append(corners)
        f.append(np.where(out[:, None], hull.simplices, hull.simplices[:, ::-1]) + n)
        n += len(corners)
    shape = Shape(np.concatenate(v), np.concatenate(f), np.full((n, 3), GREY, np.uint8))
    return Candidate(shape, np.eye(4), "boards", 1.0, {"boards": len(thing.boards)})


def _height_around(cut: CutOut) -> float | None:
    """The height of what a thing lies on: where most of what the depth has around its outline is."""
    by = max(int(0.03 * len(cut.mask)), 5)
    ring = ndimage.distance_transform_edt(~cut.mask) <= by
    rows, cols = np.nonzero(ring & ~cut.mask & ~cut.other & (cut.depth > 0))
    if len(rows) < 30:
        return None
    z, K = cut.depth[rows, cols].astype(np.float64), cut.K
    seen = np.column_stack([(cols - K[0, 2]) / K[0, 0] * z, (rows - K[1, 2]) / K[1, 1] * z, z])  # fmt: skip
    height = rigid.put(cut.camera, seen)[:, 2]
    count, edges = np.histogram(height, bins=np.arange(height.min() - 0.002, height.max() + 0.006, 0.004))  # fmt: skip
    most = edges[count.argmax()] + 0.002
    return float(np.median(height[np.abs(height - most) < 0.004]))


def laid(cut: CutOut) -> tuple[Shape, dict] | None:
    """The outline of a cut-out laid on what is around it, in the recording's world; None when the depth does not say how high
    that is, or the picture looks along it."""
    height, K, eye = _height_around(cut), cut.K, rigid.inverse(cut.camera)
    rows, cols = np.nonzero(cut.mask)
    if height is None or not len(rows):
        return None
    ray = np.column_stack([(cols - K[0, 2]) / K[0, 0], (rows - K[1, 2]) / K[1, 1], np.ones(len(rows))]) @ cut.camera[:3, :3].T  # fmt: skip
    if (ray[:, 2] > -FROM_ABOVE * np.linalg.norm(ray, axis=1)).any():
        return None
    on_it = cut.camera[:3, 3] + ray * ((height - cut.camera[2, 3]) / ray[:, 2])[:, None]
    low, high = on_it.min(axis=0)[:2] - 0.012, on_it.max(axis=0)[:2] + 0.012
    wide = float((high - low).max())
    if wide > LARGEST:
        return None
    cell = 0.0015 if wide < 0.5 else 0.003
    x, y = np.meshgrid(*(np.arange(a, b, cell) for a, b in zip(low, high)), indexing="ij")  # fmt: skip

    def covered(z: float) -> np.ndarray:
        """The cells at a height that the outline covers."""
        at = render.in_pixels(rigid.put(eye, np.stack([x, y, np.full(x.shape, z)], axis=-1)), K)  # fmt: skip
        col, row = np.rint(at[..., 0]).astype(int), np.rint(at[..., 1]).astype(int)
        on = (at[..., 2] > 0) & (col >= 0) & (row >= 0) & (col < cut.mask.shape[1]) & (row < cut.mask.shape[0])  # fmt: skip
        out = np.zeros(x.shape, bool)
        out[on] = cut.mask[row[on], col[on]]
        return out

    # The ridge of the distance to the rim, which is that to the first cell without, is half the thing's width.
    rim = ndimage.distance_transform_edt(covered(height)) * cell
    ridge = rim[(rim > 0) & (rim >= ndimage.maximum_filter(rim, 3) - 1e-9)]
    across = 2 * float(np.median(ridge)) - cell if len(ridge) else 0.0
    thick = float(np.clip(across, *CORD_THICK)) if across < CORD else SHEET_THICK
    flat = covered(height + thick / 2)
    if flat.sum() < 12:
        return None
    step, margin = min(cell, thick / 4), 4
    layers = max(round(thick / step), 1)
    body = np.zeros((*(n + 4 for n in flat.shape), layers + 2 * margin))
    body[2:-2, 2:-2, margin : margin + layers] = flat[..., None]
    v, f = grid.surface(0.45 - ndimage.gaussian_filter(body, (0.6, 0.6, 0.3)))
    # Layer n is from n to n + 1 steps up, and its node in the middle of that.
    v = v * [cell, cell, step] + [low[0] - 2 * cell, low[1] - 2 * cell, height + (0.5 - margin) * step]  # fmt: skip
    at = render.in_pixels(rigid.put(eye, v), K)
    row, col = (np.clip(np.rint(at[:, k]).astype(int), 0, len(cut.mask) - 1) for k in (1, 0))  # fmt: skip
    # Its rim falls beside the outline, where the picture has the colour of what it lies on.
    nearest = ndimage.distance_transform_edt(~cut.mask, return_distances=False, return_indices=True)  # fmt: skip
    row, col = nearest[:, row, col]
    shape = tidied(v, f, cut.rgb[row, col])
    return shape, {"thick_mm": round(1e3 * thick, 1), "wide_mm": round(1e3 * across, 1)}


def _lying(cuts: list[CutOut], evidence: Evidence, names: Mapping[int, str]) -> list[Candidate]:  # fmt: skip
    """The outline that is the largest of those that can be laid down."""
    out = []
    for cut in cuts:
        got = None if cut.hold else laid(cut)
        if got is None or not len(got[0].faces):
            continue
        shape, said = got
        overlap, off = evidence.judge(shape.vertices, 0.003)
        account = {"picture": names[cut.picture], **said, "overlap": round(overlap, 3), "off_share": round(off, 3)}  # fmt: skip
        area = float(cut.mask.sum()) * (cut.far / cut.K[0, 0]) ** 2
        out.append((area, Candidate(shape, np.eye(4), "outline", _score(overlap, off), account)))  # fmt: skip
    return [max(out, key=lambda x: x[0])[1]] if out else []


# ---------------------------------------------------------------------------


def of(modeller: Modeller, recording: Recording, labels: Labels, guess: Guess, way: Way, cuts: list[CutOut], *, seeds: int = SEEDS, keep: int = KEEP) -> list[Candidate]:  # fmt: skip
    """The shapes one thing may have, the best first; none when nothing shows what it is like."""
    thing = guess.thing
    if thing.boards:
        return [of_boards(thing)]
    evidence = Evidence(recording, labels, thing, way)
    if not cuts or not evidence.looks:
        return []
    measured, names = evidence.measured, {p.index: p.name for p in recording.pictures}
    depths = [depth_for(c, measured) for c in cuts]
    kept: list[_Lot] = []
    for lot in _drawn(modeller, cuts, depths, evidence, seeds):
        # Two of one picture are much the same mistake.
        if len(kept) < keep and sum(k.cut == lot.cut for k in kept) < 2:
            kept.append(lot)
    out = [_worked_out(modeller, cuts[x.cut], depths[x.cut], x, names[cuts[x.cut].picture]) for x in kept]  # fmt: skip
    out = [c for c in out if len(c.shape.faces)]
    if not out or thing.kind == "sheet":
        out += _lying(cuts, evidence, names)
    return sorted(out, key=lambda c: -c.score)
