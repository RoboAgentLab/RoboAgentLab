"""Every thing put where the pictures show it, to its true size, and set down (``infra/real2sim``).

The shapes of ``shapes.py`` come with a size and a place that one picture's depth gave them. Here

1. each candidate is fitted to all pictures of its thing (``fit.py``), at rest and in every hold, and the one they agree with best
   is kept. What only hands show is tried in several sizes and turns, for the cameras tell little of its depth and the pads
   much. Where the shape as it stood does not explain the pictures in the hands, those are asked alone: something beside it
   may have been taken for it. What swung between the pads, about the line from one to the other, is looked for there;
2. the feet of all that stand say where the board under them is (``ground.py``), and the recording is levelled by that;
3. each is set down on the board, on the floor of the drawer it lies in, on the thing it lies over or on the surface around
   it, and fitted once more with that;
4. a thing goes to where the gripper that takes it first really finds it, by that gripper's own camera, which no error of its
   way through the room reaches: it is some millimetres, and the difference between a grasp and a push.

Grasp-driven placement behind a picture gate is RoboSkills' and DexAgent's; setting down with a clamp SceneMosaic's; a
first scale and several turns that are tried Agentic Real2Sim's, SIMPACT's and SimFoundry's.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from pi_embodied_services.scenes.real2sim import fit, ground, rigid, surroundings
from pi_embodied_services.scenes.real2sim.capture import Recording
from pi_embodied_services.scenes.real2sim.crew import each
from pi_embodied_services.scenes.real2sim.fit import (
    OWN,
    Pictures,
    Shaped,
    Stand,
    Views,
    Wish,
)
from pi_embodied_services.scenes.real2sim.labels import Labels
from pi_embodied_services.scenes.real2sim.outlines import (
    AT_FIRST,
    Outlines,
    first_moment,
    phase,
)
from pi_embodied_services.scenes.real2sim.placed import Placed, Shape, fewer
from pi_embodied_services.scenes.real2sim.shapes import Candidate
from pi_embodied_services.scenes.real2sim.things import Thing
from pi_embodied_services.scenes.real2sim.track import Way

logger = logging.getLogger(__name__)

#: What a pad that misses the thing by 1.5 mm costs, and a hold that had to be left out, against the share of the outlines.
MISSED_PAD, LOST_HOLD = 0.04, 0.06
#: Sizes that are tried for what only hands show, and turns (degrees) about the line the fingers close on.
SIZES = (0.55, 0.68, 0.83, 1.0, 1.2, 1.45, 1.75)
TURNS = (-60, -40, -22, 22, 40, 60, 90, 180)
#: Starts within this of the best that go on through all the pictures, and how many.
CLOSE, STARTS = 0.12, 4
#: A shape that explains the pictures in the hands less well than this is fitted to them alone; that has to be better by so much, and
#: as good as this, for else they say nothing of it; and as good as that where the thing stood at first.
EXPLAINS, BETTER, SAYS, THERE_TOO = 0.85, 0.03, 0.65, 0.80
#: The turns about the line between two pads (degrees) that are tried for a hold whose pictures the gripper's way does not explain, how much
#: of the outlines one has to explain, and how much worse everything may fit with it.
SWINGS, SWUNG, SWUNG_COSTS = range(-90, 91, 15), 0.5, 0.05
#: What a gripper's own camera says of the first seconds (s) of a hold is taken when its overlap is this, up to so far (m, degrees); and
#: farther when it is sure: this overlap, by so much better than before, in so many pictures.
EARLY, BY_GRASP, GRASP_FAR = 2.0, 0.5, (0.030, 20.0)
SURE, SURE_BETTER, SURE_VIEWS, SURE_FAR = 0.7, 0.15, 5, (0.090, 60.0)
#: The pictures the untouched room is measured in.
MEASURED = 48
#: How well the height of the board, of a floor and of the surface around a thing is known (m).
ON_BOARD, ON_FLOOR, ON_SURFACE = 0.0003, 0.002, 0.004
#: The thickness a sheet of paper is brought to (m): a mesh from pictures has it some millimetres thick, for its edge is hardly
#: to be seen. And how thick (m) and how flat a thing still is one.
SHEET, SHEET_AT_MOST, FLAT = 0.0016, 0.012, 4.0


@dataclass(frozen=True)
class Surface:
    """What was measured of the room before anything was touched: triangles by their middles, normals and areas (m^2)."""

    middle: np.ndarray
    normal: np.ndarray
    area: np.ndarray

    def moved(self, frame: np.ndarray) -> Surface:
        return Surface(rigid.put(frame, self.middle), self.normal @ frame[:3, :3].T, self.area)  # fmt: skip

    @property
    def up(self) -> np.ndarray:
        return self.normal[:, 2] > 0.85


@dataclass(frozen=True)
class Placing:
    #: The scene, whose board is z = 0, from the recording's world.
    level: np.ndarray
    things: list[Placed]
    #: Why the board is where it is.
    ground: dict
    #: The things there is no shape or no picture of.
    left_out: list[dict] = field(default_factory=list)


@dataclass(frozen=True)
class Found:
    """A thing fitted to its pictures, by itself."""

    thing: Thing
    candidate: Candidate
    #: The candidate's middle, from which its corners are counted, and the mesh that was fitted.
    middle: np.ndarray
    own: np.ndarray
    faces: np.ndarray
    stand: Stand
    #: The pictures it was kept with, and the holds that had to be left out.
    pictures: Pictures
    views: Views
    lost: int
    score: float
    account: dict
    #: Its way, where that is not the one the grippers' tracks give: it swung between the pads.
    way: Way | None = None

    @property
    def points(self) -> np.ndarray:
        return self.stand.points(self.own)

    def moved(self, frame: np.ndarray) -> Found:
        """The same in another world; its cut-outs stay as they were."""
        way = self.way and self.way.moved(frame)
        return replace(self, stand=self.stand.moved(frame), pictures=self.pictures.moved(frame), way=way)  # fmt: skip


# ---------------------------------------------------------------------------
# One shape


def _together(p: Shaped, s: Stand, stages, again: bool = True) -> tuple[Shaped, Stand, int]:  # fmt: skip
    """Size, shape, place and every further hold's own move at once. Holds that would have to be moved too far are left out, and
    the rest solved for once more; returns how many those are."""
    start = s
    moves = {h: m for h, m in s.moves.items() if h in p.further}
    for h in p.further:
        if h in p.views.pads and np.isnan(p.standoff(s, [h])).any():
            moves[h] = _reached(p, s, h)
    s = p.solve(replace(s, moves=moves), stages, moves=True)
    lost = _too_far(p, s)
    if not lost:
        return p, s, 0
    left = Shaped(p.own, p.faces, p.views.only(~np.isin(p.views.hold, lost)), p.drawer, p.wish)  # fmt: skip
    if again:
        s = _together(left, replace(start, moves={}), stages, again=False)[1]
    return left, s, len(lost)


def _too_far(p: Shaped, s: Stand) -> list[int]:
    """The holds in which the thing is not where the gripper's way has it."""
    if not p.further:
        return []
    agrees = p.agreement(s)[0]
    out = []
    for h in p.further:
        far, turned = s.off(h)
        if far > fit.FARTHEST[1] or turned > fit.FARTHEST[0] or np.median(agrees[p.views.hold == h]) < fit.AGREES:  # fmt: skip
            out.append(h)
    return out


def _reached(p: Shaped, s: Stand, hold: int) -> np.ndarray:
    """The smallest shift that puts a thing between the pads of a hold when the gripper's way alone does not, and agrees with the
    pictures there."""
    views = p.views.only(p.views.hold == hold)
    q = Shaped(p.own, p.faces, views, p.drawer)
    across, along, out = p.views.pads[hold][0][:3, :3]
    grid = [a * along + b * across for a in np.arange(-0.050, 0.051, 0.005) for b in np.arange(-0.020, 0.021, 0.005)]  # fmt: skip
    tried = []
    for shift in grid:
        a, b = q.standoff(_shifted(s, hold, shift), [hold])
        if np.isfinite(a + b):
            shift = shift - (a - b) / 2 * out
            off = np.nan_to_num(np.abs(q.standoff(_shifted(s, hold, shift), [hold])), nan=0.02)  # fmt: skip
            off = float(np.minimum(off, 0.02).mean())
            tried.append((MISSED_PAD * min(off / fit.GAP, 4) + 0.02 * float(np.linalg.norm(shift)) / 0.030, shift))  # fmt: skip
    best = -np.inf, np.zeros(3)
    for cost, shift in sorted(tried, key=lambda x: x[0])[:48]:
        worth = float(np.median(q.agreement(_shifted(s, hold, shift), 2)[1])) - cost
        if worth > best[0]:
            best = worth, shift
    return rigid.motion(shift=best[1])


def _shifted(s: Stand, hold: int, shift: np.ndarray) -> Stand:
    return replace(s, moves={**s.moves, hold: rigid.motion(shift=shift)})


def _pads_missed(p: Shaped, s: Stand) -> float:
    """How badly the thing misses the pads that hold it, 0 to 3, in units of what a gap is known to."""
    off = p.standoff(s)
    return float(np.minimum(np.nan_to_num(np.abs(off + fit.GIVES) / fit.GAP, nan=3.0), 3).mean()) if len(off) else 0.0  # fmt: skip


def _without_the_worst(x: np.ndarray) -> float:
    return float(np.sort(x)[len(x) // 5 :].mean())


def _overlap(p: Shaped, s: Stand) -> float:
    """How well the outlines agree: each kind of camera by itself, and all of them without the worst fifth."""
    fair, kind = p.agreement(s)[1], p.views.kind
    kinds = [float(np.median(fair[kind == k])) for k in np.unique(kind)]
    return 0.5 * float(np.mean(kinds)) + 0.5 * _without_the_worst(fair)


def _worth(p: Shaped, s: Stand, lost: int) -> float:
    """How well a shape explains the pictures: the outlines, the pads that touch it, and the holds that had to be left out."""
    return _overlap(p, s) - MISSED_PAD * _pads_missed(p, s) - LOST_HOLD * lost


def _said(p: Shaped, s: Stand) -> dict:
    """What the pictures say of a shape where it is, for the account."""
    v = p.views
    if not len(v):
        return {"overlap": 0.0, "overlap_fair": 0.0, "outline_off_mm": None, "depth_off_mm": None, "pictures": 0}  # fmt: skip
    plain, _ = p.agreement(s)
    m, clear, z, _ = p.drawn(v, s)
    drawn, shown = (m * clear > 0.5) & (v.counts > 0), (v.shown > 0.5) & (v.counts > 0)
    apart = (drawn ^ shown).sum(axis=(1, 2)) / (2 * v.rim) * v.metres
    here = (v.depth > 0) & (z > 0) & (m > 0.99)
    off = []
    # What was filled in between counts only where nothing was measured.
    for least in (0.5, -1.0):
        off = off or [float(np.median((z - v.depth)[i][on])) for i in range(len(v)) if (on := here[i] & (v.sure[i] > least)).sum() > 30]  # fmt: skip
    return {
        "overlap": round(_without_the_worst(plain), 3),
        "overlap_fair": round(_overlap(p, s), 3),
        "outline_off_mm": round(1e3 * float(np.median(apart)), 1),
        "depth_off_mm": round(1e3 * float(np.median(off)), 1) if off else None,
        "pictures": len(v),
    }


def _through(own, faces, pictures: Pictures, s: Stand, drawer, among=None) -> tuple[float, Shaped, Stand, int]:  # fmt: skip
    """From a start through all the pictures and all the holds, or those of ``among``."""
    views = pictures.around(s.points(own))
    views = views if among is None else views.only(among(views))
    sizes, wish = (3, Wish(fit.LIKELY_IN_HAND)) if _ruled(pictures, views) else (1, Wish())  # fmt: skip
    p, s, lost = _together(Shaped(own, faces, views, drawer, wish), s, ((3.0, sizes, 6), (1.2, sizes, 9)))  # fmt: skip
    return _worth(p, s, lost), p, s, lost


def _ruled(pictures: Pictures, views: Views) -> bool:
    """Whether the opening of a jaw says something of the size."""
    return bool(set(views.hold.tolist()) & set(pictures.fingers))


def _sized(p: Shaped, s: Stand) -> list[Stand]:
    """What is only seen in a hand may as well be smaller and nearer to that hand's own camera, which looks at it from close by; and end
    on, that camera hardly tells which way it lies there. The best few of what was tried that are not the same."""
    v = p.views
    own = (v.kind == OWN) & (v.hold == v.first)
    if not own.any():
        return [s]
    eye = rigid.inverse(v.eye[own])[:, :3, 3].mean(axis=0)
    pads = v.pads.get(v.first)
    first = Shaped(p.own, p.faces, v.only(v.hold == v.first), p.drawer, p.wish)
    tried = []

    def attempt(t: Stand) -> None:
        q, t, lost = _together(p, t, ((5.0, 1, 4), (3.0, 3, 5)), again=False)
        tried.append((_worth(q, t, lost), t))

    for k in SIZES:
        t = Stand(s.turn, eye + k * (s.at - eye), s.size + math.log(k))
        attempt(t)
        if pads is None:
            continue
        # Once more with its thickness between the pads made what the jaw is open.
        gap = float(first.standoff(t).sum())
        across = t.turn.T @ rigid.inverse(pads[1])[:3, 2]
        axis = int(np.abs(across).argmax())
        wide = float(np.ptp(p.own[:, axis])) * math.exp(t.size[axis])
        if np.isfinite(gap) and abs(across[axis]) > 0.7 and wide + gap > 0.25 * wide:
            size = t.size.copy()
            size[axis] += math.log(min((wide + gap) / wide, 3.0))
            attempt(replace(t, size=size))
    if pads is not None and not own.all():
        best, pad = max(tried, key=lambda x: x[0])[1], rigid.inverse(pads[1])
        for degrees in TURNS:
            by = rigid.about(pad[:3, 3], pad[:3, 2] * math.radians(degrees))
            attempt(Stand(by[:3, :3] @ best.turn, rigid.put(by, best.at), best.size))
    tried.sort(key=lambda x: -x[0])
    out: list[Stand] = []
    size = float(np.ptp(s.points(p.own), axis=0).max())
    for worth, t in tried:
        apart = [np.linalg.norm(t.points(p.own) - u.points(p.own), axis=1).mean() for u in out]  # fmt: skip
        if worth > tried[0][0] - CLOSE and all(a > 0.04 * size for a in apart):
            out.append(t)
    return out[:STARTS]


def _start(c: Candidate, thing: Thing) -> tuple[np.ndarray, np.ndarray, np.ndarray, Stand]:  # fmt: skip
    """A candidate about its middle, thinned, and where its own picture has it, or what is known better has it."""
    v, f, _ = fewer(c.shape.vertices, c.shape.faces, fit.FACES)
    middle = (c.shape.vertices.min(axis=0) + c.shape.vertices.max(axis=0)) / 2
    s = Stand(c.pose[:3, :3], rigid.put(c.pose, middle))
    if thing.first is not None:
        s = s.moved(rigid.about(s.at, *thing.first))
    return middle, v - middle, f, s


def fitted(candidate: Candidate, thing: Thing, pictures: Pictures, drawer) -> Found | None:  # fmt: skip
    """A shape where its pictures agree with it best; None when none shows it."""
    middle, own, faces, s = _start(candidate, thing)
    views = pictures.around(s.points(own))
    if not len(views):
        return None
    several = len(set(views.hold.tolist())) > 1
    at_first = views.hold == views.first
    p = Shaped(own, faces, views.only(at_first) if several and at_first.sum() >= 4 else views, drawer)  # fmt: skip
    s = p.solve(p.brought(s), ((7.0, 1, 8), (3.0, 1, 6)))
    starts = [s]
    if views.first:
        wish = Wish(fit.LIKELY_IN_HAND) if _ruled(pictures, views) else Wish()
        starts = _sized(Shaped(own, faces, pictures.around(s.points(own)), drawer, wish), s)  # fmt: skip
    _, p, s, lost = max((_through(own, faces, pictures, t, drawer) for t in starts), key=lambda x: x[0])  # fmt: skip
    note = {}
    if not views.first and pictures.fingers and (views.kind == OWN).sum() >= 3:
        got = _by_the_hands(own, faces, pictures, p, s, drawer)
        if got is not None:
            p, s, lost, note = got
    said = _said(p, s)
    score = said["overlap_fair"] - 0.01 * min(abs(said["depth_off_mm"] or 0), 15) - MISSED_PAD * _pads_missed(p, s)  # fmt: skip
    return Found(thing, candidate, middle, own, faces, s, pictures, p.views, lost, score, {**said, **note})  # fmt: skip


def _by_the_hands(own, faces, pictures: Pictures, p: Shaped, s: Stand, drawer) -> tuple[Shaped, Stand, int, dict] | None:  # fmt: skip
    """Whether the pictures from before the first touch show the thing at all, or something beside it that was taken for it. What the
    hands' pictures alone make of it has to explain them clearly better; then it is laid on the ones from before."""

    def in_hands(v: Views) -> np.ndarray:
        return v.hold > 0

    views = pictures.around(s.points(own))
    held = Shaped(own, faces, views, drawer)
    each = held.solve(replace(s, moves={}), ((3.0, 0, 6), (1.2, 0, 6)), moves=True, still=True)  # fmt: skip
    lost = _too_far(held, each)
    left = views.only((views.hold > 0) & ~np.isin(views.hold, lost))
    before = _worth(Shaped(own, faces, left, drawer), each, len(lost)) if len(left) else 0.0  # fmt: skip
    if before >= EXPLAINS:
        return None
    alone = pictures.around(s.points(own))
    alone = Shaped(own, faces, alone.only(in_hands(alone)), drawer, Wish(fit.LIKELY_IN_HAND))  # fmt: skip
    starts = _sized(alone, replace(s, moves={}))
    after, q, t, lost = max((_through(own, faces, pictures, x, drawer, in_hands) for x in starts), key=lambda x: x[0])  # fmt: skip
    if after <= before + BETTER or after < SAYS:
        return None
    rest = pictures.around(t.points(own))
    rest = Shaped(own, faces, rest.only(rest.hold == 0), drawer)
    down = rest.solve(replace(t, moves={}), ((7.0, 0, 8), (3.0, 0, 6), (1.2, 0, 6)))
    there = float(np.median(rest.agreement(down)[1]))
    said = {"explains": [round(before, 3), round(after, 3)], "there": round(there, 3)}
    if there >= THERE_TOO:
        _, q, t, lost = _through(own, faces, pictures, down, drawer)
        return q, t, lost, {"shape_by_the_hands": said}
    return q, t, lost, {"not_at_rest_there": said}


# ---------------------------------------------------------------------------
# What stands on what


def _swung(recording: Recording, f: Found, way: Way) -> tuple[Way, dict[int, int]]:
    """The way with the holds that had to be left out turned about the line between the pads, where that explains their pictures, and by how
    many degrees. A thing swings there, and in no other way, when one gripper takes it from another or its own lets go a little."""
    views, before, moves, by = f.pictures.around(f.points), np.eye(4), {}, {}
    for h in views.further:
        if h in f.views.hold:
            before = f.stand.move(h)
            continue
        grasp = way.grasps[h - 1]
        gripper = recording.grippers[grasp.gripper]
        width = np.median(gripper.width_at(np.linspace(grasp.from_s, grasp.to_s, 15)))
        faces = grasp.base @ gripper.pads.faces(float(width))
        middle, line = faces[:, :3, 3].mean(axis=0), faces[0, :3, 2] - faces[1, :3, 2]
        line /= np.linalg.norm(line)
        there = Shaped(f.own, f.faces, views.only(views.hold == h), f.pictures.drawer)
        tried = []
        # It came into this hold as it was in the last one.
        for start in (np.eye(4), before):
            for turn in SWINGS:
                move = rigid.about(middle, math.radians(turn) * line) @ start
                fair = there.agreement(replace(f.stand, moves={h: move}), 2)[1]
                tried.append((float(np.median(fair)), turn, move))
        best = max(tried, key=lambda x: x[0])
        if best[0] >= SWUNG:
            by[h], moves[h] = best[1:]
            before = moves[h]
    return way.off_by(moves), by


def _hull(points: np.ndarray) -> ConvexHull | None:
    try:
        return ConvexHull(points[:, :2])
    except QhullError:
        return None


def _outside(hull: ConvexHull, at: np.ndarray) -> np.ndarray:
    """How far places are outside of an outline from above (m); below 0 inside."""
    return (at[:, :2] @ hull.equations[:, :2].T + hull.equations[:, 2]).max(axis=1)


def foot_part(points: np.ndarray) -> np.ndarray:
    """The corners about a thing's foot."""
    z = points[:, 2]
    return points[z < z.min() + 0.25 * np.ptp(z) + 0.004]


def foot_of(f: Found) -> ground.Foot:
    """The lowest place of a thing and how surely the pictures of its first place know its height."""
    first = f.views.only(f.views.hold == f.views.first)
    p = Shaped(f.own, f.faces, first, f.pictures.drawer)
    stand = replace(f.stand, moves={})
    now = p.sum(stand, 1.2, np.ones(len(first)), slopes=True)
    points = f.points
    low = fit.lowest(points)
    up = np.tile([0, 0, 1.0], (len(low), 1))
    slope = p.changes(stand, first.first, np.eye(4), low, up).mean(axis=0)
    # Of the sizes only the common one is asked: this is the free place of the shape as it is.
    free = np.eye(9)[:7]
    free[6, 6:9] = 1
    H, slope = free @ now.H[:9, :9] @ free.T, free @ slope[:9]
    var = float(slope @ np.linalg.solve(H + np.diag(1e-6 * np.diag(H) + 1e-9), slope))
    height, tall = float(low[:, 2].mean()), float(np.diff(np.percentile(points[:, 2], (1, 99)))[0])  # fmt: skip
    if tall < 0.015 and np.ptp(points[:, :2], axis=0).min() > 4 * tall:
        # A sheet comes out of the pictures too thick: its middle is what they know.
        height = float(np.median(points[:, 2])) - SHEET / 2
    # A shape whose outlines are off has its foot no better.
    sd = math.hypot(math.sqrt(max(var, 0.0)), 2e-3 * (f.account["outline_off_mm"] or 0))
    sole = np.median(foot_part(points)[:, :2], axis=0)
    return ground.Foot(f.thing.name, np.array([*sole, height]), sd, f.account["overlap"])  # fmt: skip


def _stands(f: Found) -> bool:
    """Whether a thing stood somewhere by itself at first."""
    return f.thing.movable and not f.thing.inside and not f.views.first


def _over(f: Found, foot: ground.Foot, others: Iterable[tuple[Found, ground.Foot]]) -> str | None:  # fmt: skip
    """What a thing lies over: the smallest other one, larger than it, whose outline from above holds the middle of its foot and that
    does not stand higher. What seems to lie beneath a larger thing lies in it: its distance is wrong."""
    mine = _hull(f.points)
    best = None
    for g, other in others:
        hull = None if g is f or g.thing.boards else _hull(g.points)
        if hull is None or mine is None or hull.volume <= 1.5 * mine.volume:
            continue
        below = 0.12 if _stands(g) else 0.02
        inside = _outside(hull, foot.at[None])[0] < -0.003
        if inside and other.at[2] - below < foot.at[2] < g.points[:, 2].max() + 0.03 and (best is None or hull.volume < best[0]):  # fmt: skip
            best = hull.volume, g.thing.name
    return best and best[1]


def heights_under(vertices: np.ndarray, faces: np.ndarray, at: np.ndarray, top: float) -> np.ndarray:  # fmt: skip
    """The height of the first surface below ``top`` at some places (N, 2); NaN where there is none."""
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])  # fmt: skip
    ok = np.abs(area) > 1e-14
    a, b, c, area = a[ok], b[ok], c[ok], area[ok]
    out = np.full(len(at), np.nan)
    for n, (x, y) in enumerate(at):
        u = ((x - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (y - a[:, 1])) / area  # fmt: skip
        w = ((b[:, 0] - a[:, 0]) * (y - a[:, 1]) - (x - a[:, 0]) * (b[:, 1] - a[:, 1])) / area  # fmt: skip
        on = (u >= 0) & (w >= 0) & (u + w <= 1)
        z = (a[:, 2] + u * (b[:, 2] - a[:, 2]) + w * (c[:, 2] - a[:, 2]))[on]
        z = z[z < top]
        out[n] = z.max() if len(z) else np.nan
    return out


def _floor(points: np.ndarray, vertices: np.ndarray, faces: np.ndarray) -> float | None:
    """The height of another thing's surface under the foot of this one: looking down from a little above that."""
    low, sole = float(fit.lowest(points)[:, 2].mean()), foot_part(points)
    sole = sole[np.random.default_rng(0).permutation(len(sole))[:60], :2]
    found = []
    for up in (0.02, 0.05):
        z = heights_under(vertices, faces, sole, max(low, float(vertices[:, 2].min())) + up)  # fmt: skip
        z = z[np.isfinite(z)]
        if len(z) > 0.5 * len(sole):
            found.append(float(np.percentile(z, 70)))
    found = [z for z in found if -0.05 < z - low < 0.13]
    return min(found, key=lambda z: abs(z - low)) if found else None


def _around(points: np.ndarray, surface: Surface) -> float | None:
    """The height of what lies around the foot of a thing."""
    low, sole = points[:, 2].min(), foot_part(points)
    hull = _hull(sole)
    at = surface.middle
    near = surface.up & (np.abs(at[:, 2] - low) < 0.03)
    near[near] = (np.abs(at[near, :2] - sole[:, :2].mean(axis=0)) < np.ptp(sole[:, :2], axis=0) / 2 + 0.05).all(axis=1)  # fmt: skip
    if hull is None or not near.any():
        return None
    off = _outside(hull, at[near])
    ring = np.flatnonzero(near)[(off > 0.006) & (off < 0.035)]
    z, area = at[ring, 2], surface.area[ring]
    if area.sum() < 8e-4:
        return None
    held, edges = np.histogram(z, bins=np.arange(z.min() - 0.002, z.max() + 0.004, 0.002), weights=area)  # fmt: skip
    most = edges[np.convolve(held, np.ones(3), "same").argmax()] + 0.001
    return float(np.median(z[np.abs(z - most) < 0.003]))


def _board_there(at: np.ndarray, surface: Surface) -> bool:
    """Whether the board is to be seen about a thing's foot: then nothing stands lower there."""
    on = surface.up & (np.abs(surface.middle[:, 2]) < 0.012)
    return surface.area[on][np.linalg.norm(surface.middle[on, :2] - at[:2], axis=1) < 0.12].sum() > 5e-3  # fmt: skip


def support(f: Found, foot: ground.Foot, under: Placed | None, surface: Surface) -> tuple[str, float, float] | None:  # fmt: skip
    """What a thing of a levelled scene stands on: its name, its height and how well that is known; None when nothing is near its foot."""
    if f.views.first or f.thing.boards:
        return None
    floor = None if under is None else _floor(f.points, under.vertices, under.shape.faces)  # fmt: skip
    if floor is not None:
        return under.thing.name, floor, ON_FLOOR
    if f.thing.inside:
        return None
    low, there = float(foot.at[2]), _board_there(foot.at, surface)
    ring = _around(f.points, surface)
    if ring is not None and there and ring < -0.008:
        ring = None
    # The surface about its foot may be another one than the board.
    other = ring is not None and abs(ring) > 0.02 and abs(ring - low) < 0.010
    close = min(max(0.012, 2.5 * foot.sd), 0.045)
    # Nothing free hangs under the board; and where the pictures hardly know the height, the board does.
    if f.thing.movable and not other and (under is None or low < 0) and (abs(low) < close or -0.045 < low < 0 or (foot.sd > 0.010 and abs(low) < 0.1)):  # fmt: skip
        return "board", 0.0, ON_BOARD
    if ring is not None and abs(low - ring) < 0.03:
        return "the surface around it", ring, ON_SURFACE
    if f.thing.movable and there and -0.15 < low < 0:
        return "board", 0.0, ON_BOARD
    return None


# ---------------------------------------------------------------------------
# Set down


def _final(f: Found, wish: Wish, drawer) -> tuple[Shaped, Stand]:
    """The place of a thing with what it stands on."""
    views = f.pictures.around(f.points)
    views = views.only(np.isin(views.hold, f.views.hold))
    likely = Wish(fit.LIKELY_IN_HAND) if _ruled(f.pictures, views) else Wish()
    p = Shaped(f.own, f.faces, views, drawer, likely)
    if not p.further:
        stages = ((3.0, 1, 5), (1.2, 1, 6), (1.2, 3, 8)) if wish.foot else ((1.2, 3, 8),)  # fmt: skip
        p.wish = replace(likely, foot=wish.foot)
        return p, p.solve(f.stand, stages)
    # Its shape by all the pictures, its place by those from before it was touched, and then where each hold has it.
    p, s, _ = _together(p, f.stand, ((1.2, 3, 8),))
    first = p.views.only(p.views.hold == p.views.first)
    alone = Shaped(f.own, f.faces, first, drawer, replace(wish, likely=likely.likely, near=(s, 0.2, 0.03)))  # fmt: skip
    s = replace(alone.solve(s, ((3.0, 0, 5), (1.2, 0, 8))), moves=s.moves)
    return p, p.solve(s, ((3.0, 0, 6), (1.2, 0, 6)), moves=True, still=True)


def by_the_grasp(recording: Recording, labels: Labels, f: Found, way: Way, s: Stand, on_board: bool, drawer) -> tuple[np.ndarray, dict]:  # fmt: skip
    """The motion that brings a thing to where the gripper that takes it first has it, by that one's own camera alone and the first
    seconds of the hold: later it may have slipped. What stands on the board moves along it only, and turns about the
    upright."""
    if not way.grasps:
        return np.eye(4), {}
    g = way.grasps[0]
    own = [p for p in recording.pictures if p.index in labels.of and p.camera.on == g.gripper and phase(way, f.thing, p.time_s) == 1]  # fmt: skip
    early = [p for p in own if p.time_s - own[0].time_s < EARLY]
    use = early if len(early) >= 3 else own[:3]
    views = Pictures(recording, labels, f.thing, way, drawer, {p.index for p in use}).around(s.points(f.own))  # fmt: skip
    if len(views) < 2:
        return np.eye(4), {}
    start = replace(s, moves={})
    p = Shaped(f.own, f.faces, views, drawer, Wish(near=(start, 0.10, 0.012)))
    got = p.solve(start, ((5.0, 0, 6), (2.0, 0, 6), (1.2, 0, 6)))
    before, after = (float(np.median(p.agreement(x)[0])) for x in (start, got))
    turn, shift = got.turn @ s.turn.T, got.at - s.at
    far, turned = float(np.linalg.norm(shift)), math.degrees(rigid.angle(rigid.motion(turn)))  # fmt: skip
    sure = after >= SURE and after >= before + SURE_BETTER and len(views) >= SURE_VIEWS
    most = SURE_FAR if sure else GRASP_FAR
    used = after >= BY_GRASP and after >= before - 0.02 and far < most[0] and turned < most[1]  # fmt: skip
    said = {"gripper": g.gripper, "pictures": len(views), "shift_mm": np.round(1e3 * shift, 1).tolist(), "turn_deg": round(turned, 1), "overlap": [round(before, 2), round(after, 2)], "used": used}  # fmt: skip
    if not used:
        return np.eye(4), {"by_the_grasp": said}
    if on_board:
        about_up = Rotation.from_matrix(turn).as_rotvec() * (0, 0, 1)
        turn, shift = Rotation.from_rotvec(about_up).as_matrix(), shift * (1, 1, 0)
    return rigid.about(s.at, Rotation.from_matrix(turn).as_rotvec(), shift), {"by_the_grasp": said}  # fmt: skip


def _flat(size: np.ndarray) -> bool:
    """Whether something of a size along its own axes may be a sheet."""
    return bool(min(size) <= SHEET_AT_MOST and np.sort(size)[1] >= FLAT * min(size))


def _made(f: Found, s: Stand) -> tuple[Shape, np.ndarray, dict]:
    """The shape in its true size about its middle, and the scene from that."""
    v = (f.candidate.shape.vertices - f.middle) * np.exp(s.size)
    middle = (v.min(axis=0) + v.max(axis=0)) / 2
    v, pose = v - middle, s.pose @ rigid.motion(shift=middle)
    size = np.ptp(v, axis=0)
    axis, said = int(size.argmin()), {}
    if f.thing.kind == "sheet" and SHEET < size[axis] and _flat(size):
        # It keeps its under side.
        up = 1 if pose[2, axis] > 0 else -1
        pose[:3, 3] -= pose[:3, axis] * up * (size[axis] - SHEET) / 2
        v[:, axis] *= SHEET / size[axis]
        said = {"sheet_was_mm": round(1e3 * float(size[axis]), 1)}
    return Shape(v, f.candidate.shape.faces, f.candidate.shape.colours), pose, said


# ---------------------------------------------------------------------------
# All of them


def _best(recording: Recording, labels: Labels, thing: Thing, way: Way, candidates: list[Candidate], drawer) -> Found | None:  # fmt: skip
    """The shape the pictures of a thing agree with best, where they do; None when no picture shows the thing at a time that says
    where it is. The boards of a door or a drawer were measured and stay where they are."""
    pictures = Pictures(recording, labels, thing, way, drawer)
    if thing.boards:
        middle, own, faces, s = _start(candidates[0], thing)
        p = Shaped(own, faces, pictures.around(s.points(own)), drawer)
        said = _said(p, s)
        return Found(thing, candidates[0], middle, own, faces, s, pictures, p.views, 0, said["overlap_fair"], said)  # fmt: skip
    got = [f for c in candidates if (f := fitted(c, thing, pictures, drawer)) is not None]  # fmt: skip
    if thing.kind == "sheet":
        # A slab fits the outlines of a paper that bends up a little better than any sheet does.
        got = [f for f in got if _flat(np.ptp(f.own, axis=0) * np.exp(f.stand.size))] or got  # fmt: skip
    best = max(got, key=lambda f: f.score, default=None)
    if best is None or not best.lost:
        return best
    way, by = _swung(recording, best, way)
    again = fitted(best.candidate, thing, Pictures(recording, labels, thing, way, drawer), drawer) if by else None  # fmt: skip
    if again is None or again.lost >= best.lost or again.score < best.score - SWUNG_COSTS:  # fmt: skip
        return best
    return replace(again, way=way, account={**again.account, "swung_deg": by})


def _set_down(recording: Recording, labels: Labels, f: Found, foot: ground.Foot | None, under: Placed | None, surface: Surface, way: Way, drawer) -> Placed:  # fmt: skip
    """A thing of a levelled recording where it stands."""
    way = f.way or way
    said = {"shape_by": f.candidate.how, **f.account}
    if f.thing.first is not None:
        turn, shift = f.thing.first
        said["moved_first"] = {"deg": np.degrees(turn).round(1).tolist(), "mm": (1e3 * np.asarray(shift)).round(1).tolist()}  # fmt: skip
    if f.thing.boards:
        pose = f.stand.pose @ rigid.motion(shift=-f.middle)
        return Placed(f.thing, f.candidate.shape, pose, f.account["overlap"], way, account=said)  # fmt: skip
    on = support(f, foot, under, surface)
    p, s = _final(f, Wish(foot=on and on[1:]), drawer)
    by, grasp = by_the_grasp(recording, labels, f, way, s, on is not None and on[0] == "board", drawer)  # fmt: skip
    said |= _said(p, s) | grasp
    if len(gaps := p.standoff(s)):
        said["off_the_pads_mm"] = [None if np.isnan(g) else round(1e3 * float(g), 1) for g in gaps]  # fmt: skip
    s = s.corrected(by)
    shape, pose, sheet = _made(f, s)
    said |= sheet | {
        "stretched": np.exp(s.size).round(3).tolist(),
        "stands_on": on and on[0],
        "foot_was_mm": round(1e3 * float(foot.at[2]), 1),
        "foot_sure_mm": round(1e3 * foot.sd, 1),
        "own_moves": {n: [round(1e3 * far, 1), round(turn, 1)] for n in p.further for far, turn in [s.off(n)]},
        "holds_left_out": f.lost,
    }  # fmt: skip
    in_hand = None
    if way.grasps and way.grasps[0].from_s < first_moment(recording) + AT_FIRST:
        in_hand = way.grasps[0].gripper
    return Placed(f.thing, shape, pose, said["overlap"], way.off_by(s.moves), in_hand, said)  # fmt: skip


def untouched(recording: Recording, until: float) -> Surface:
    """The room before anything was touched, with the things in it."""
    pictures = surroundings.rooms(recording)
    early = [p for p in pictures if p.time_s < until]
    early = early if len(early) >= 8 else pictures[:8]
    some = np.unique(np.linspace(0, len(early) - 1, MEASURED).round().astype(int)) if early else []  # fmt: skip
    v, f, _ = surroundings.fused(recording, [early[i] for i in some], recording.hidden)
    return Surface(*surroundings.faces_of(v, f))


def of(recording: Recording, outlines: Outlines, shapes: Mapping[str, list[Candidate]], drawer, *, workers: int = 1) -> Placing:  # fmt: skip
    """The scene of a recording, by the shapes its things may have. With more than one of ``workers`` the ``drawer`` has to be
    one that can be sent to another process, which the one on a GPU cannot."""
    labels, left_out, jobs = outlines.labels, [], []
    for thing in outlines.things:
        if shapes.get(thing.name):
            jobs.append((recording, labels, thing, outlines.ways[thing.name], shapes[thing.name], drawer))  # fmt: skip
        else:
            left_out.append({"name": thing.name, "why": "no picture shows what it is like"})  # fmt: skip
    found = {}
    for job, f in zip(jobs, each(_best, jobs, workers)):
        if f is None:
            left_out.append({"name": job[2].name, "why": "no picture shows it at rest or in a hold"})  # fmt: skip
        else:
            found[f.thing.name] = f
            logger.info("%s: overlap %s", f.thing.name, f.account["overlap"])

    feet = {n: foot_of(f) for n, f in found.items() if not f.thing.boards}
    # What lies in a drawer has that under it, whatever it seems to lie over.
    under = {n: f.thing.inside or _over(f, feet[n], [(found[k], foot) for k, foot in feet.items()]) for n, f in found.items() if n in feet}  # fmt: skip
    alone = [feet[n] for n, f in found.items() if _stands(f) and not under[n] and (f.views.hold == 0).sum() >= 3]  # fmt: skip
    surface = untouched(recording, min((h.from_s for h in outlines.holds), default=math.inf))  # fmt: skip
    level, why = ground.level(surface.middle, surface.normal, alone, guessed=recording.up == "guessed")  # fmt: skip

    recording, surface = recording.moved(level), surface.moved(level)
    feet = {n: replace(f, at=rigid.put(level, f.at)) for n, f in feet.items()}
    done: dict[str, Placed] = {}
    waiting = {n: f.moved(level) for n, f in found.items()}
    while waiting:
        # What holds another is set down before it.
        now = [n for n in waiting if under.get(n) not in waiting]
        jobs = [(recording, labels, waiting[n], feet.get(n), done.get(under.get(n)), surface, outlines.ways[n].moved(level), drawer) for n in now]  # fmt: skip
        done |= zip(now, each(_set_down, jobs, workers))
        waiting = {n: f for n, f in waiting.items() if n not in done}
    return Placing(level, [done[n] for n in found], why, left_out)
