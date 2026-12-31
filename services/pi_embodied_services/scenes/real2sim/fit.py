"""A mesh moved, turned and stretched until all the pictures of a thing agree with it (``infra/real2sim``).

Looked for are the place of the thing as it stood at first, its turn, and how much its shape is stretched along each of its
axes; and for every further time a gripper had it a small move of its own, for the grippers' ways are good to half a
centimetre and things slip. All are solved for at once, by least squares: taken in turns, a wrong size and wrong moves excuse
each other. What should vanish is

- the drawn outline less the picture's, both blurred, much at first and little in the end. What a small shift of the whole
  picture explains does not count, so that size and turn are read from every picture by itself and the place from all;
- the drawn distance less the measured one;
- the gaps between the thing and the two pads that hold it: it is as thick there as the jaw is open, which no picture of a
  thing right before the camera tells;
- and a little of what is unlikely: another shape than the model's, large moves, a foot that is not on what it stands on.

The slopes are those of a surface that moves. An outline goes with the rim it belongs to, and a distance changes by what
the surface moves along the ray, so one drawing of the mesh in every picture gives them all.

Outlines over all views with the occluders left out, a free scale and the gripper as a ruler are RoboSkills' (``edit.py``);
views that agree badly count less as in GALATEA; render-and-compare after a coarse start is SceneRig's and SimFoundry's.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Container, Mapping
from dataclasses import dataclass, field, replace

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

from pi_embodied_services.scenes.real2sim import holds, render, rigid
from pi_embodied_services.scenes.real2sim.capture import Picture, Recording
from pi_embodied_services.scenes.real2sim.guess import WIDE
from pi_embodied_services.scenes.real2sim.labels import Labels
from pi_embodied_services.scenes.real2sim.outlines import as_seen_by, phase
from pi_embodied_services.scenes.real2sim.things import Thing
from pi_embodied_services.scenes.real2sim.track import Way
from pi_embodied_services.scenes.real2sim.votes import HAND

#: A cut-out's side in pixels, how much wider it is than the thing, and the least of a picture it takes.
SIDE, WIDER, SMALLEST = 128, 1.3, 28
#: The pixels of a thing a picture has to show (in one of the usual width), and the pictures that are used at most.
SHOWN, MOST = 60, 36
#: Triangles of the mesh that is fitted.
FACES = 9000
#: The cameras: on no gripper, on the one that has the thing, on another.
FREE, OWN, OTHER = 0, 1, 2
#: By how much (m) a picture may stand beside the others: of a thing at rest, and of one in a gripper, whose way is good to half a
#: centimetre, though its own camera rides along with what it holds.
SLACK_AT_REST = {FREE: 0.0015, OWN: 0.004, OTHER: 0.004}
SLACK_IN_HOLD = {FREE: 0.006, OWN: 0.0008, OTHER: 0.008}
#: A hold is a ruler when its jaw is open by this much and stays so (m), and the pads are loaded in this share of it.
OPEN, STEADY, FELT = 0.0025, 0.010, 0.3
#: The gel gives by this much under a load, and a gap is known to this (m).
GIVES, GAP = 0.0004, 0.0015
#: How thick a finger is behind its pad's face, and how much nearer than it a thing has to be to be before it (m).
FINGER, BEFORE = 0.012, 0.008
#: The likely size of a hold's own move (rad, m), and the largest (degrees, m) one is taken to be; and the least overlap in it.
OFF, FARTHEST, AGREES = (0.12, 0.015), (30.0, 0.05), 0.35
#: How far the stretch along one axis is likely to be from the others': a shape seen from outside, and one seen in a hand, whose
#: length away from the camera the model guessed.
LIKELY, LIKELY_IN_HAND = 0.05, 0.20
#: No thing is taken to be more than so many times as large or as small as its model had it, which had the depth to go by; and less where only the
#: grippers' own cameras show it. How steep it is beyond that, by the logarithm of the size.
TIMES, TIMES_IN_HAND, STEEP = 2.8, 2.1, 0.004

#: The stages of a fit: the blur (pixels), the sizes that are free (none, one, three) and the rounds.
WHOLE = ((7.0, 1, 6), (3.0, 1, 6), (1.2, 1, 6), (1.2, 3, 8))


# ---------------------------------------------------------------------------
# The pictures


@dataclass(frozen=True)
class Views:
    """The pictures of a thing, each cut out around it."""

    #: The camera from the world as the thing stood at first, as the recording has it, and the cut-out's pinhole.
    eye: np.ndarray
    K: np.ndarray
    #: How much of each pixel the thing covers (V, H, W), and whether the picture says so: what stands before it hides it.
    shown: np.ndarray
    counts: np.ndarray
    #: The measured distance (0 where there is none), and how much of it was measured.
    depth: np.ndarray
    sure: np.ndarray
    #: The distance of the fingers that hold it, infinity where none is.
    finger: np.ndarray
    #: 0 for a thing at rest, n in its n-th hold; and what carries the camera.
    hold: np.ndarray
    kind: np.ndarray
    #: The outline's length in pixels, how surely it is known (pixels), and how large a pixel is at the thing (m).
    rim: np.ndarray
    unsure: np.ndarray
    metres: np.ndarray
    #: The two pads of each hold that is a ruler: each pad's frame from the world as the thing stood at first; and their size.
    pads: Mapping[int, np.ndarray] = field(default_factory=dict)
    pad_size: Mapping[int, tuple[float, float]] = field(default_factory=dict)
    #: The pictures (their indices in the recording).
    of: np.ndarray = field(default_factory=lambda: np.zeros(0, int))

    def __len__(self) -> int:
        return len(self.eye)

    @property
    def first(self) -> int:
        """The hold whose place is the thing's place: none if anything shows it at rest or nothing shows it at all, else the
        earliest."""
        return int(self.hold.min()) if len(self) else 0

    @property
    def further(self) -> list[int]:
        """The holds that may each have the thing a little off."""
        return sorted(set(self.hold.tolist()) - {self.first})

    @property
    def slack(self) -> np.ndarray:
        return np.array([(SLACK_IN_HOLD if h else SLACK_AT_REST)[k] for h, k in zip(self.hold, self.kind)])  # fmt: skip

    @property
    def even(self) -> np.ndarray:
        """What each picture counts: of a thing in a hand the hand's own camera has the most and the largest ones, all
        from one side, and the others count as much together."""
        if not self.hold.any():
            return np.ones(len(self))
        n = np.bincount(self.kind, minlength=3)
        return np.clip(np.sqrt(len(self) / ((n > 0).sum() * n[self.kind])), 0.6, 2.0)

    def only(self, which: np.ndarray) -> Views:
        """The same with some of the pictures."""
        rows = {k: getattr(self, k)[which] for k in _BY_PICTURE}
        left = set(rows["hold"].tolist())
        return replace(self, **rows, pads={h: p for h, p in self.pads.items() if h in left})  # fmt: skip

    def coarser(self, by: int) -> Views:
        """The same with pixels ``by`` times as wide."""
        if by == 1:
            return self
        n, half = self.shown.shape[1] // by, by // 2

        def mean(a: np.ndarray) -> np.ndarray:
            return a.reshape(len(a), n, by, n, by).mean(axis=(2, 4))

        def one(a: np.ndarray) -> np.ndarray:
            return a[:, half::by, half::by]

        K = self.K.copy()
        K[:, :2] /= by
        K[:, :2, 2] += 0.5 / by - 0.5
        return replace(self, K=K, shown=mean(self.shown), counts=mean(self.counts), depth=one(self.depth), sure=one(self.sure), finger=one(self.finger), rim=self.rim / by, unsure=self.unsure / by, metres=self.metres * by)  # fmt: skip


_BY_PICTURE = ("eye", "K", "shown", "counts", "depth", "sure", "finger", "hold", "kind", "rim", "unsure", "metres", "of")  # fmt: skip


def _shares(n: int) -> np.ndarray:
    """How much of each of ``n`` pixels in a row is in each of :data:`SIDE` (SIDE, n)."""
    edges, k = np.linspace(0, n, SIDE + 1), np.arange(n)
    inside = np.minimum(edges[1:, None], k + 1) - np.maximum(edges[:-1, None], k)
    return (np.maximum(inside, 0) * SIDE / n).astype(np.float32)


@dataclass(frozen=True)
class _Shown:
    """A picture that shows a thing."""

    picture: Picture
    #: The camera from the world as the thing stood at first.
    eye: np.ndarray
    label: np.ndarray
    #: The corners of the outline's box, in pixels.
    low: np.ndarray
    high: np.ndarray
    #: The depth and what is sure of it, within the outline and not at its rim.
    depth: np.ndarray | None
    sure: np.ndarray | None
    hold: int
    kind: int
    area: int


class Pictures:
    """The pictures of one thing, to be cut out around wherever it is thought to be."""

    def __init__(self, recording: Recording, labels: Labels, thing: Thing, way: Way, drawer, among: Container[int] | None = None):  # fmt: skip
        """``among`` are the indices of the pictures to go by, all that have outlines when left out."""
        self.number, self.clear, self.drawer = labels.number(thing.name), thing.clear, drawer  # fmt: skip
        among = labels.of if among is None else among
        rows = []
        for p in recording.pictures:
            hold = phase(way, thing, p.time_s) if p.index in among else None
            if hold is None:
                continue
            mask = labels.of[p.index] == self.number
            area = int(mask.sum())
            if area < max(SHOWN * (p.camera.size[0] / WIDE) ** 2, 6):
                continue
            on = p.camera.on
            kind = FREE if on is None else OWN if hold and on == way.grasps[hold - 1].gripper else OTHER  # fmt: skip
            rows.append((p, labels.of[p.index], hold, kind, area))
        self.rows = [self._read(recording, way, *rows[i]) for i in self._picked(rows)]
        self.pads, self.pad_size, self.fingers = {}, {}, {}
        for n, g in enumerate(way.grasps, 1):
            self._measure(recording, thing, n, g)

    @staticmethod
    def _picked(rows: list[tuple]) -> list[int]:
        """The largest ones, and as many spread evenly; all of them from before the first touch when those are few."""
        if len(rows) <= MOST:
            return list(range(len(rows)))
        order = sorted(range(len(rows)), key=lambda i: -rows[i][4])
        at_rest = [i for i, r in enumerate(rows) if not r[2]]
        kept = set(order[: MOST // 2]) | set(np.linspace(0, len(rows) - 1, MOST - MOST // 2).astype(int).tolist())  # fmt: skip
        if len(at_rest) < len(rows) and len(at_rest) <= MOST // 2:
            kept |= set(at_rest)
        return sorted(kept)

    def _read(self, recording: Recording, way: Way, p: Picture, label: np.ndarray, hold: int, kind: int, area: int) -> _Shown:  # fmt: skip
        mask = label == self.number
        rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
        low = np.array([cols[0], rows[0]])
        high = np.array([cols[-1], rows[-1]]) + 1
        depth, sure = recording.depth(p), None
        if depth is not None:
            box = (slice(low[1], high[1]), slice(low[0], high[0]))
            inside = ndimage.binary_erosion(mask, np.ones((5, 5)))[box]
            depth = np.where(inside, depth[box], np.float32(0))
            sure = recording.sure(p)[box]
        eye = rigid.inverse(as_seen_by(way, recording, p).cam2world)
        return _Shown(p, eye, label, low, high, depth, sure, hold, kind, area)

    def _measure(self, recording: Recording, thing: Thing, n: int, grasp) -> None:
        """What a hold says of the thing's thickness. What gives way between the fingers is no thicker there than they are
        apart, but thicker elsewhere: a cloth is not measured by them."""
        gripper = recording.grippers[grasp.gripper]
        a, b = grasp.from_s, grasp.to_s
        early = np.linspace(a + min(0.2, (b - a) / 4), max(min(b - 0.1, a + 1.5), (a + b) / 2), 15)  # fmt: skip
        width = gripper.width_at(early)
        low, median, high = np.percentile(width, (10, 50, 90))
        if thing.material == "cloth" or median < OPEN or high - low > STEADY:
            return
        faces = grasp.base @ gripper.pads.faces(float(median))
        self.fingers[n] = _slabs(faces, gripper.pads.size)
        felt = gripper.force is None or holds.touched(gripper, grasp) >= FELT
        if felt:
            self.pads[n], self.pad_size[n] = rigid.inverse(faces), gripper.pads.size

    def moved(self, frame: np.ndarray) -> Pictures:
        """The same in another world, which ``frame`` is from this one."""
        out, back = copy.copy(self), rigid.inverse(frame)
        out.rows = [replace(r, eye=r.eye @ back) for r in self.rows]
        out.pads = {h: p @ back for h, p in self.pads.items()}
        out.fingers = {h: (rigid.put(frame, v), f) for h, (v, f) in self.fingers.items()}  # fmt: skip
        return out

    def around(self, points: np.ndarray) -> Views:
        """The cut-outs with room for the thing where ``points`` have it, as long as that is not wildly off."""
        n = len(self.rows)
        eye, K = np.zeros((n, 4, 4)), np.zeros((n, 3, 3))
        shown, counts, depth, finger = (np.zeros((n, SIDE, SIDE), np.float32) for _ in range(4))  # fmt: skip
        sure, finger = np.ones_like(depth), finger + np.inf
        unsure, metres = np.zeros(n), np.zeros(n)
        for i, r in enumerate(self.rows):
            low, high = r.low.astype(float), r.high.astype(float)
            seen = rigid.put(r.eye, points)
            if (seen[:, 2] > 0.05).all():
                at, ext = render.in_pixels(seen, r.picture.camera.K)[:, :2], (high - low).max()  # fmt: skip
                low, high = np.maximum(np.minimum(low, at.min(0)), low - ext / 2), np.minimum(np.maximum(high, at.max(0)), high + ext / 2)  # fmt: skip
            side = max(math.ceil(WIDER * (high - low).max()), SMALLEST)
            corner = np.floor((low + high) / 2 - side / 2).astype(int)
            to = SIDE / side
            eye[i], K[i] = r.eye, r.picture.camera.K
            K[i, :2, 2] += 0.5 - corner
            K[i, :2] *= to
            K[i, :2, 2] -= 0.5
            shares = _shares(side)
            label = _window(r.label, corner, side, 254)
            hand = (shares @ (label == HAND) @ shares.T) > 0.99
            shown[i] = shares @ (label == self.number) @ shares.T
            counts[i] = (shares @ ((label == self.number) | (label == 0)) @ shares.T) > 0.99  # fmt: skip
            if r.depth is not None:
                which = np.minimum((np.arange(SIDE) + 0.5) / to, side - 1).astype(int)
                depth[i] = _window(r.depth, corner - r.low, side, 0)[np.ix_(which, which)]  # fmt: skip
                sure[i] = _window(r.sure, corner - r.low, side, 0)[np.ix_(which, which)]
            unsure[i] = math.hypot(to, 0.8)
            z = max(float(rigid.put(r.eye, points.mean(axis=0))[2]), 0.05)
            metres[i] = z / K[i, 0, 0]
            # A thing one sees through is before a finger that the picture shows.
            if r.kind == OWN and r.hold in self.fingers and not self.clear:
                before = self._before(self.fingers[r.hold], r.eye, K[i])
                there = ndimage.binary_erosion(np.isfinite(before), np.ones((5, 5))) & hand  # fmt: skip
                finger[i][there], counts[i][there] = before[there], 1.0
        # The pixels on both sides of the outline.
        rim = [max((ndimage.binary_dilation(m) & ~ndimage.binary_erosion(m)).sum() / 2, 6) for m in shown > 0.5]  # fmt: skip
        return Views(eye, K, shown, counts, depth, sure, finger, np.array([r.hold for r in self.rows], int), np.array([r.kind for r in self.rows], int), np.array(rim, float), unsure, metres, self.pads, self.pad_size, np.array([r.picture.index for r in self.rows], int))  # fmt: skip

    def _before(self, slabs: tuple[np.ndarray, np.ndarray], eye: np.ndarray, K: np.ndarray) -> np.ndarray:  # fmt: skip
        """The distance of the fingers in a cut-out, infinity where they are not. Where a picture shows a finger, the thing is
        not before it."""
        got = self.drawer.depths(rigid.put(eye, slabs[0])[None], slabs[1], K[None], (SIDE, SIDE))[0]  # fmt: skip
        return np.where(got > 0, got, np.inf)


def _slabs(faces: np.ndarray, size: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """The ends of two fingers: a slab behind each pad's face."""
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 0)])
    corners = signs * (size[0] / 2, size[1] / 2, FINGER)
    sides = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])  # fmt: skip
    return np.concatenate([rigid.put(f, corners) for f in faces]), np.concatenate([sides, sides + 8])  # fmt: skip


def _window(a: np.ndarray, corner: np.ndarray, side: int, beyond: float) -> np.ndarray:
    """A square of an array, whose corner is at column and row ``corner``; ``beyond`` where that is outside of it."""
    out = np.full((side, side), beyond, a.dtype)
    (x, y), (h, w) = corner, a.shape
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + side, w), min(y + side, h)
    if x1 > x0 and y1 > y0:
        out[y0 - y : y1 - y, x0 - x : x1 - x] = a[y0:y1, x0:x1]
    return out


# ---------------------------------------------------------------------------
# What is looked for


@dataclass(frozen=True)
class Stand:
    """Where a shape is, and how large: its axes in the world as the thing stood at first, its middle there, the logarithm of its stretch
    along each axis, and the move of its own (a motion of that world) in each further hold."""

    turn: np.ndarray
    at: np.ndarray
    size: np.ndarray = field(default_factory=lambda: np.zeros(3))
    moves: Mapping[int, np.ndarray] = field(default_factory=dict)

    @property
    def pose(self) -> np.ndarray:
        """The world from the stretched shape."""
        return rigid.motion(self.turn, self.at)

    def points(self, own: np.ndarray) -> np.ndarray:
        return (own * np.exp(self.size)) @ self.turn.T + self.at

    def move(self, hold: int) -> np.ndarray:
        return self.moves.get(hold, _STILL)

    def off(self, hold: int) -> tuple[float, float]:
        """How large a hold's own move is: metres, and degrees."""
        m = self.move(hold)
        return float(np.linalg.norm(rigid.put(m, self.at) - self.at)), math.degrees(rigid.angle(m))  # fmt: skip

    def moved(self, frame: np.ndarray) -> Stand:
        """The same in another world, which ``frame`` is from this one."""
        back = rigid.inverse(frame)
        return replace(self, turn=frame[:3, :3] @ self.turn, at=rigid.put(frame, self.at), moves={h: frame @ m @ back for h, m in self.moves.items()})  # fmt: skip

    def corrected(self, by: np.ndarray) -> Stand:
        """The thing elsewhere at first by a motion, and in its further holds where it was."""
        back = rigid.inverse(by)
        return replace(self, turn=by[:3, :3] @ self.turn, at=rigid.put(by, self.at), moves={h: m @ back for h, m in self.moves.items()})  # fmt: skip

    def stepped(self, step: np.ndarray, further: list[int]) -> Stand:
        """After a small turn about its middle, a shift, a stretch, and a turn and a shift for each further hold."""
        moves = dict(self.moves)
        for n, h in enumerate(further):
            d = step[9 + 6 * n : 15 + 6 * n]
            if d.any():
                m = self.move(h)
                moves[h] = rigid.about(rigid.put(m, self.at), d[:3], d[3:]) @ m
        turn = Rotation.from_rotvec(step[:3]).as_matrix() @ self.turn
        return Stand(turn, self.at + step[3:6], self.size + step[6:9], moves)


_STILL = np.eye(4)


@dataclass(frozen=True)
class Wish:
    """What is thought of a stand before the pictures are asked."""

    #: How far one axis' stretch is likely to be from the others'.
    likely: float = LIKELY
    #: The height of what it stands on, and how well that is known (m).
    foot: tuple[float, float] | None = None
    #: A stand it is likely to be near, by so much (rad, m).
    near: tuple[Stand, float, float] | None = None


@dataclass(frozen=True)
class _Sum:
    """The sum of all squares at a stand, and with its slopes half of its second and first derivatives."""

    cost: float
    #: What each measured distance counts by how far off it was.
    trust: np.ndarray
    H: np.ndarray | None = None
    g: np.ndarray | None = None


def _blurred(a: np.ndarray, by: float) -> np.ndarray:
    for axis in (1, 2):
        a = ndimage.gaussian_filter1d(a, by, axis=axis, mode="constant", truncate=2.5)
    return a


def _in_order(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> np.ndarray:
    return np.cross(q - p, r - p)


class Shaped:
    """A shape before the pictures of a thing."""

    def __init__(self, own: np.ndarray, faces: np.ndarray, views: Views, drawer, wish: Wish = Wish()):  # fmt: skip
        self.own, self.faces, self.views, self.drawer, self.wish = own, faces, views, drawer, wish  # fmt: skip
        self.further = views.further
        self._levels: dict[int, Views] = {1: views}
        self._goals: dict[tuple[int, float], np.ndarray] = {}

    def level(self, by: int) -> Views:
        if by not in self._levels:
            self._levels[by] = self.views.coarser(by)
        return self._levels[by]

    # -- one look ------------------------------------------------------------------

    def drawn(self, v: Views, s: Stand) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
        """How much of each pixel the shape covers, how much of that is to be seen, its distance there, and the triangle. Every
        pixel is looked at in four places."""
        n = v.shown.shape[1]
        points, fine = s.points(self.own), v.K.copy()
        fine[:, :2] *= 2
        fine[:, :2, 2] += 0.5
        seen = np.stack([rigid.put(e @ s.move(h), points) for e, h in zip(v.eye, v.hold.tolist())])  # fmt: skip
        depth, face = self.drawer.views(seen, self.faces, fine, (2 * n, 2 * n))
        four = depth.reshape(len(v), n, 2, n, 2)
        there = (four > 0).sum(axis=(2, 4))
        z = four.sum(axis=(2, 4)) / np.maximum(there, 1)
        # Behind a finger a thing is not seen.
        before = np.clip((v.finger - z - BEFORE) / 0.003, -40, 40)
        return there.astype(np.float32) / 4, 1 / (1 + np.exp(-before)), z, face[:, ::2, ::2]  # fmt: skip

    def gaps(self, s: Stand, hold: int) -> list[tuple[np.ndarray, np.ndarray]]:
        """What each pad of a hold has nearest before it: places in the pad's frame (its z is the gap) and the normals
        there; none when nothing is before it."""
        points = s.points(self.own)
        out, n = [], 24
        for frame in self.views.pads[hold]:
            to = np.array([n / x for x in self.views.pad_size[hold]])
            # Seen from 35 mm behind the face, what is more than 25 mm behind it is left out.
            c = rigid.put(frame @ s.move(hold), points) + [0, 0, 0.035]
            c, faces, _ = render.ahead(c, self.faces)
            seen = np.column_stack([c[:, :2] * to + n / 2 - 0.5, c[:, 2]])
            gap, face = render.draw(seen, faces, (n, n), parallel=True)
            order = np.argsort(gap, axis=None)[:24]
            order = order[np.isfinite(gap.flat[order])]
            if len(order) < 6:
                out.append((np.zeros((0, 3)), np.zeros((0, 3))))
                continue
            row, col = np.unravel_index(order, gap.shape)
            at = np.column_stack([(col + 0.5 - n / 2) / to[0], (row + 0.5 - n / 2) / to[1], gap[row, col] - 0.035])  # fmt: skip
            out.append((at, _in_order(*(c[faces[face[row, col], k]] for k in range(3)))))  # fmt: skip
        return out

    def standoff(self, s: Stand, holds_: list[int] | None = None) -> np.ndarray:
        """How far the thing is from each pad that holds it (m; below 0 inside of it, NaN when it is not before it)."""
        which = self.views.pads if holds_ is None else holds_
        return np.array([at[:, 2].mean() if len(at) else np.nan for h in which for at, _ in self.gaps(s, h)])  # fmt: skip

    # -- the sum of squares ----------------------------------------------------------

    def changes(self, s: Stand, hold: int, sensor: np.ndarray, seen: np.ndarray, d: np.ndarray) -> np.ndarray:  # fmt: skip
        """How numbers change that change by ``d`` (n, 3) for every metre the surface moves in a sensor's frame at ``seen``
        (n, 3) there, with everything that is looked for. ``sensor`` is its frame from the world."""
        out = np.zeros((len(d), 9 + 6 * len(self.further)))
        move = s.move(hold)
        there = rigid.put(rigid.inverse(sensor), seen)
        d = d @ sensor[:3, :3]
        if hold in self.further:
            k = 9 + 6 * self.further.index(hold)
            out[:, k : k + 3] = np.cross(there - rigid.put(move, s.at), d)
            out[:, k + 3 : k + 6] = d
        first, d = rigid.put(rigid.inverse(move), there) - s.at, d @ move[:3, :3]
        out[:, :3], out[:, 3:6] = np.cross(first, d), d
        out[:, 6:9] = (d @ s.turn) * (first @ s.turn)
        return out

    def sum(self, s: Stand, blur: float, worth: np.ndarray, trust: np.ndarray | None = None, slopes: bool = False) -> _Sum:  # fmt: skip
        """All that should vanish. ``blur`` is in pixels of the cut-outs, ``worth`` what each picture counts, ``trust`` what each
        measured distance counts, worked out here when it is not given."""
        by = 4 if blur >= 5 else 2 if blur >= 2.5 else 1
        v, blur = self.level(by), blur / by
        m, clear, z, face = self.drawn(v, s)
        if (by, blur) not in self._goals:
            self._goals[by, blur] = _blurred(v.shown * v.counts, blur)
        # A shift of the outline by as much as it is unsure makes these squares come to 4.
        a = np.sqrt(4 * 3.54 * blur / v.rim) / v.unsure * v.even
        weight = a[:, None, None] * v.counts * clear
        r = a[:, None, None] * (_blurred(m * clear * v.counts, blur) - self._goals[by, blur])  # fmt: skip
        gy, gx = (g * weight for g in np.gradient(_blurred(m, blur), axis=(1, 2)))
        slack = (v.metres / v.slack) ** 2
        size = 9 + 6 * len(self.further)
        H, g, cost = np.zeros((size, size)), np.zeros(size), 0.0
        said = 0.004 + 0.004 * v.depth
        here = (v.depth > 0) & (z > 0) & (m > 0.99)
        e = np.where(here, (z - v.depth) / (said * max(1.0, blur * by / 1.2)), 0.0)
        if trust is None:
            trust = 1 / np.sqrt(1 + (e / 2.5) ** 2)
        measured = np.maximum((v.depth > 0).sum(axis=(1, 2)), 1)
        k = np.sqrt(4 * (0.2 + 0.8 * v.sure) / measured[:, None, None]) * trust
        cost += float(((e * k) ** 2).sum())
        normal = None
        if slopes:
            p = s.points(self.own)
            normal = _in_order(*(p[self.faces[:, i]] for i in range(3)))
        for i, hold in enumerate(v.hold.tolist()):
            # The shift of this picture that explains most of what is left of it is solved for on the way.
            G = np.stack([gx[i].ravel(), gy[i].ravel()])
            GG, Gr = G @ G.T + slack[i] * np.eye(2), G @ r[i].ravel()
            u = np.linalg.solve(GG, Gr)
            w = worth[i] ** 2
            cost += w * float((r[i].ravel() ** 2).sum() - Gr @ u)
            if not slopes:
                continue
            on = np.flatnonzero((np.abs(G) > 1e-3 * a[i]).any(axis=0))
            rim = self._rim(m[i], z[i])
            if len(on) and len(rim[0]):
                sensor = v.eye[i]
                back = _rays(rim, v.K[i], z[i])
                near = _nearest(rim, m.shape[1:])[on]
                c, (fx, fy) = back[near], (v.K[i, 0, 0], v.K[i, 1, 1])
                ax, ay = -G[0, on] * fx / c[:, 2], -G[1, on] * fy / c[:, 2]
                d = np.column_stack([ax, ay, -(ax * c[:, 0] + ay * c[:, 1]) / c[:, 2]])
                J = self.changes(s, hold, sensor, c, d)
                GJ = G[:, on] @ J
                H += w * (J.T @ J - GJ.T @ np.linalg.solve(GG, GJ))
                g += w * (J.T @ r[i].ravel()[on] - GJ.T @ u)
            if here[i].any():
                at = np.nonzero(here[i])
                c = _rays(at, v.K[i], z[i])
                n = normal[face[i][at]] @ (v.eye[i] @ s.move(hold))[:3, :3].T
                n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
                ray = c / c[:, 2:]
                along = np.einsum("nk,nk->n", n, ray)
                # Where the surface is seen almost along itself its distance says nothing.
                faces_it = np.abs(along) > 0.15
                d = np.where(faces_it[:, None], n / np.where(faces_it, along, 1.0)[:, None], 0.0)  # fmt: skip
                q = (k[i] / (said[i] * max(1.0, blur * by / 1.2)))[at]
                J = self.changes(s, hold, v.eye[i], c, d * q[:, None])
                H += J.T @ J
                g += J.T @ (e[i] * k[i])[at]
        for rows, r in self._wishes(s):
            cost += float(r @ r)
            H += rows.T @ rows
            g += rows.T @ r
        return _Sum(cost, trust, H, g)

    @staticmethod
    def _rim(m: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        inside = (m >= 0.5) & (z > 0)
        return np.nonzero(inside & ~ndimage.binary_erosion(inside, border_value=1))

    def _wishes(self, s: Stand) -> list[tuple[np.ndarray, np.ndarray]]:
        """What does not come from the outlines and the distances: rows of slopes, and what is left."""
        size = 9 + 6 * len(self.further)
        out = []
        rows = np.zeros((4, size))
        rows[:3, 6:9] = (np.eye(3) - 1 / 3) / self.wish.likely
        rows[3, 6:9] = 1 / 3 / 0.5
        out.append((rows, rows[:, 6:9] @ s.size))
        mean = float(s.size.mean())
        most = math.log(TIMES if (self.views.kind == FREE).any() else TIMES_IN_HAND)
        if abs(mean) > most:
            rows = np.zeros((1, size))
            rows[0, 6:9] = math.copysign(1 / 3, mean) / STEEP
            out.append((rows, np.array([(abs(mean) - most) / STEEP])))
        for n, h in enumerate(self.further):
            rows = np.zeros((6, size))
            sd = np.repeat(OFF, 3)
            rows[:, 9 + 6 * n : 15 + 6 * n] = np.diag(1 / sd)
            m = s.move(h)
            off = np.r_[Rotation.from_matrix(m[:3, :3]).as_rotvec(), rigid.put(m, s.at) - s.at]  # fmt: skip
            out.append((rows, off / sd))
        if self.wish.near is not None:
            ref, turn, shift = self.wish.near
            rows, sd = np.zeros((6, size)), np.repeat([turn, shift], 3)
            rows[:, :6] = np.diag(1 / sd)
            off = np.r_[Rotation.from_matrix(s.turn @ ref.turn.T).as_rotvec(), s.at - ref.at]  # fmt: skip
            out.append((rows, off / sd))
        if self.wish.foot is not None:
            height, sd = self.wish.foot
            at = lowest(s.points(self.own))
            up = np.tile([0, 0, 1 / sd], (len(at), 1))
            rows = self.changes(s, self.views.first, _STILL, at, up).mean(axis=0)
            out.append((rows[None], np.array([(at[:, 2].mean() - height) / sd])))
        for h in self.views.pads:
            for frame, (at, normal) in zip(self.views.pads[h], self.gaps(s, h)):
                out.append(self._pad(s, h, frame, at, normal))
        return out

    def _pad(self, s: Stand, hold: int, frame: np.ndarray, at: np.ndarray, normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        """A pad touches the thing it holds: the gap before it is none."""
        if len(at):
            e = (at[:, 2].mean() + GIVES) / GAP
            steep = 5.5 * (1 + (e / 3) ** 2) ** -1.5 / GAP
            n = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)  # fmt: skip
            faces_it = np.abs(n[:, 2]) > 0.15
            d = np.where(faces_it[:, None], n / np.where(faces_it, n[:, 2], 1.0)[:, None], [0, 0, 1.0])  # fmt: skip
            row = self.changes(s, hold, frame, at, d * steep).mean(axis=0)
            return row[None], np.array([5.5 * e / math.sqrt(1 + (e / 3) ** 2)])
        # Nothing there at all: the nearest corner is drawn to the room before the face.
        c = rigid.put(frame @ s.move(hold), s.points(self.own))
        room = np.array([*(x / 4 for x in self.views.pad_size[hold]), 0.020])
        over = np.sign(c) * np.maximum(np.abs(c) - room, 0)
        away = np.linalg.norm(over, axis=1)
        k = int(away.argmin())
        d = over[k] / max(away[k], 1e-9) / 0.004
        return self.changes(s, hold, frame, c[k : k + 1], d[None]), np.array([16.5 + away[k] / 0.004])  # fmt: skip

    # -- how well it agrees -----------------------------------------------------------

    def agreement(self, s: Stand, by: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """How much of what is drawn and shown of the thing is both, in each picture (0 to 1): as they lie, and once each picture was
        shifted by as little as it may be."""
        v = self.level(by)
        m, clear, _, _ = self.drawn(v, s)
        gy, gx = (g * v.counts * clear for g in np.gradient(_blurred(m, 1.2), axis=(1, 2)))  # fmt: skip
        m = m * clear
        off = _blurred(m * v.counts, 1.2) - _blurred(v.shown * v.counts, 1.2)
        slack = (v.metres / v.slack / 0.35) ** 2
        fair = np.zeros(len(v))
        for i in range(len(v)):
            G = np.stack([gx[i].ravel(), gy[i].ravel()])
            u = np.linalg.solve(G @ G.T + slack[i] * np.eye(2), G @ off[i].ravel())
            there = ndimage.shift(m[i], u[::-1], order=1)
            fair[i] = _overlap(there, v.shown[i], v.counts[i])
        return np.array([_overlap(*x) for x in zip(m, v.shown, v.counts)]), fair

    def worth(self, s: Stand, by: int) -> np.ndarray:
        """What each picture counts: less when it agrees much worse than the others of its kind."""
        off = 1 - self.agreement(s, by)[1]
        kind = self.views.kind if self.views.hold.any() else np.zeros(len(off), int)
        usual = np.array([max(0.12, 1.3 * float(np.median(off[kind == k]))) for k in kind])  # fmt: skip
        return 1 / np.sqrt(1 + (off / usual) ** 2)

    # -- the solution -------------------------------------------------------------------

    def solve(self, s: Stand, stages=WHOLE, *, moves: bool = False, still: bool = False) -> Stand:  # fmt: skip
        """The stand near ``s`` with the least squares (Levenberg-Marquardt). With ``moves`` every further hold gets a move of its own;
        when the thing is ``still``, nothing else."""
        size = 9 + 6 * len(self.further)
        for blur, sizes, rounds in stages:
            free = np.eye(size)
            stretch = free[6:9] if sizes == 3 else free[6:9].sum(axis=0, keepdims=True) if sizes else free[:0]  # fmt: skip
            parts = [] if still else [free[:6], stretch]
            free = np.concatenate([*parts, free[9:] if moves else free[:0]])
            if not len(free):
                return s
            damp, worth = 1e-3, None
            for n in range(rounds):
                if n % 2 == 0:
                    worth = self.worth(s, 4 if blur >= 5 else 2 if blur >= 2.5 else 1)
                now = self.sum(s, blur, worth, slopes=True)
                H, g = free @ now.H @ free.T, free @ now.g
                for _ in range(5):
                    step = -np.linalg.solve(H + np.diag(damp * np.diag(H) + 1e-9), g)
                    new = s.stepped(step @ free, self.further)
                    cost = self.sum(new, blur, worth, now.trust).cost
                    if cost < now.cost:
                        break
                    damp = max(damp, 1e-3) * 8
                else:
                    break
                s, damp = new, 0.3 * damp
                if now.cost - cost < 1e-3 * now.cost:
                    break
        return s

    def brought(self, s: Stand) -> Stand:
        """A shape that is not where its outlines are at all, put where the lines of sight through their middles pass closest."""
        if np.median(self.agreement(s, 4)[0]) > 0.05:
            return s
        v = self.views
        w = v.shown * v.counts
        total = np.maximum(w.sum(axis=(1, 2)), 1)
        k = np.arange(w.shape[1])
        col, row = (w.sum(axis=1) @ k) / total, (w.sum(axis=2) @ k) / total
        ray = np.column_stack([(col - v.K[:, 0, 2]) / v.K[:, 0, 0], (row - v.K[:, 1, 2]) / v.K[:, 1, 1], np.ones(len(v))])  # fmt: skip
        world = rigid.inverse(np.stack([e @ s.move(h) for e, h in zip(v.eye, v.hold.tolist())]))  # fmt: skip
        ray = np.einsum("vij,vj->vi", world[:, :3, :3], ray)
        ray /= np.linalg.norm(ray, axis=1, keepdims=True)
        beside = np.eye(3) - ray[:, :, None] * ray[:, None]
        a = beside.sum(axis=0) + 0.02 * len(v) * np.eye(3)
        b = np.einsum("vij,vj->i", beside, world[:, :3, 3]) + 0.02 * len(v) * s.at
        return replace(s, at=np.linalg.solve(a, b))


def _rays(at: tuple[np.ndarray, np.ndarray], K: np.ndarray, z: np.ndarray) -> np.ndarray:  # fmt: skip
    """The places some pixels (rows, columns) show, in the camera's frame."""
    row, col = at
    d = z[row, col]
    return np.column_stack([(col - K[0, 2]) / K[0, 0] * d, (row - K[1, 2]) / K[1, 1] * d, d])  # fmt: skip


def _nearest(rim: tuple[np.ndarray, np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    """For every pixel, by rows, which of the rim's is nearest."""
    index = np.full(shape, -1)
    index[rim] = np.arange(len(rim[0]))
    row, col = ndimage.distance_transform_edt(index < 0, return_distances=False, return_indices=True)  # fmt: skip
    return index[row, col].ravel()


def _overlap(drawn: np.ndarray, shown: np.ndarray, counts: np.ndarray) -> float:
    a, b = (drawn > 0.5) & (counts > 0), (shown > 0.5) & (counts > 0)
    return float((a & b).sum() / max((a | b).sum(), 1))


def lowest(points: np.ndarray) -> np.ndarray:
    """The lowest corners of a thing: its foot."""
    n = max(int(0.004 * len(points)), 3)
    return points[np.argpartition(points[:, 2], n - 1)[:n]]
