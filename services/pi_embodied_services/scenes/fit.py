"""One solid for one thing the views show (``infra/real2sim``, numpy only).

A solid is judged by the depth it would give in every view against the depth that was read there
(:func:`misfit`). At a pixel of the thing the difference counts, up to :data:`TRUNCATE`, and so does
missing the solid altogether. At any other pixel only a solid in front of what was read counts: what
stands behind it is hidden, and hidden is not contradicted.

The solids tried are a sphere, a standing and a lying cylinder and capsule, and a box turned about the
vertical, each with its underside at a given height: things stand on something. That leaves three to
six numbers, which are found by trying: every number a step up and down, every side of the solid
moved by itself, a step where that helps, and half the step where nothing does. No derivative is
taken, since the misfit has none where a ray slips past an edge. The simplest solid that is about as
good as the best one is the answer (:func:`choose`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from pi_embodied_services.scenes import rays
from pi_embodied_services.scenes.overlap import (
    BOX,
    CAPSULE,
    CYLINDER,
    SPHERE,
    Shapes,
    depths,
)
from pi_embodied_services.scenes.sight import ABOVE, LOW, Group, Sight

#: Metres past which a pixel counts as wrong and no longer by how much.
TRUNCATE = 0.02
#: Metres a solid may stand in front of what a pixel read before that counts against it.
FRONT = 0.004
#: What a metre of size costs, in metres of misfit: of two solids the views cannot tell apart the smaller one.
SIZE_COST = 1e-3
#: The search's first and last step (metres), and the radians a step turns a solid by per metre.
STEPS = (0.02, 1e-4)
TURN = math.radians(10) / STEPS[0]
#: The step below which the search looks at the finer set of pixels, and the thing's pixels in either set.
_FINE_STEP = 0.003
_COARSE, _FINE = 300, 2500
#: A form is searched for on the finer pixels too unless the coarse ones put it past this share of the best
#: form's cost and this much more (metres).
_HOPELESS = (2.0, 2e-3)
#: A solid is as good as the best one when its misfit is no more than this much (metres) and this share above it.
MARGIN = (3e-4, 0.08)
#: How many depths are worked out at once. In one piece they take twice the time on Linux, where an array of
#: hundreds of kilobytes is fetched from the system anew each time.
_BLOCK = 16_384
#: Metres of room around the thing's points in which a solid's sides are looked at.
_ROOM = 0.04
#: The smallest size of a solid (metres).
SMALLEST = 0.004
#: A side is open when no view denies it this many metres further out. A view denies it by enough pixels (that
#: many, and that share of the thing's) at which the solid would then stand more than so many metres in front.
OPEN = 0.01
OPEN_PIXELS = (4, 0.01)
OPEN_FRONT = 0.005
#: A size is one no view shows when the least size explains them as well, up to this misfit (metres); and what is
#: assumed for it goes no further than this into another body (metres).
UNSEEN = 2e-4
CLEAR = 1e-4


@dataclass(frozen=True)
class Form:
    """A kind of solid. Its numbers are always the seven of :data:`NUMBERS`; ``free`` says which it has."""

    type: str
    lying: bool
    free: tuple[str, ...]

    @property
    def label(self) -> str:
        if self.type in ("box", "sphere"):
            return self.type
        return f"{'lying' if self.lying else 'standing'} {self.type}"


#: The place of the solid's middle, its turn about the vertical, its sizes, and the height of its underside.
#: ``a``, ``b`` and ``c`` are a box's edges; ``a`` is the radius of any other solid, ``b`` the whole length
#: of a lying one and ``c`` the whole height of a standing one.
NUMBERS = ("x", "y", "yaw", "a", "b", "c", "base")
X, Y, YAW, A, B, C, BASE = range(7)
#: From the simplest: the fewest numbers first, and a cylinder before a capsule.
FORMS = (
    Form("sphere", False, ("x", "y", "a")),
    Form("cylinder", False, ("x", "y", "a", "c")),
    Form("capsule", False, ("x", "y", "a", "c")),
    Form("cylinder", True, ("x", "y", "yaw", "a", "b")),
    Form("capsule", True, ("x", "y", "yaw", "a", "b")),
    Form("box", False, ("x", "y", "yaw", "a", "b", "c")),
)


def solids(form: Form, p: np.ndarray) -> Shapes:
    """The solids of M rows of numbers."""
    m = len(p)
    cos, sin, zero, one = np.cos(p[:, YAW]), np.sin(p[:, YAW]), np.zeros(m), np.ones(m)
    if form.type == "box":
        kind, size, middle = BOX, p[:, (A, B, C)] / 2, p[:, C] / 2
    elif form.type == "sphere":
        kind, size, middle = SPHERE, np.stack([p[:, A], zero, zero], 1), p[:, A]
    else:
        whole = p[:, B if form.lying else C]
        kind = CYLINDER if form.type == "cylinder" else CAPSULE
        # A capsule's length is its straight part.
        half = np.maximum(whole / 2 - (p[:, A] if kind == CAPSULE else 0.0), 0.0)
        size = np.stack([p[:, A], half, zero], 1)
        middle = p[:, A] if form.lying else whole / 2
    if form.lying:
        # The solid's own z along the direction its yaw names.
        rows = [[zero, -sin, cos], [zero, cos, sin], [-one, zero, zero]]
    else:
        rows = [[cos, -sin, zero], [sin, cos, zero], [zero, zero, one]]
    mat = np.moveaxis(np.array(rows), 2, 0)
    pos = np.stack([p[:, X], p[:, Y], p[:, BASE] + middle], axis=1)
    return Shapes(np.full(m, kind), size, pos, mat)


def plain(form: Form, p: np.ndarray) -> np.ndarray:
    """The same solid by the least turn that says it: a box is itself again after a quarter turn with its edges
    exchanged, a lying solid after half a turn."""
    out, whole = p.copy(), math.pi if form.lying else math.pi / 2
    if "yaw" in form.free:
        n = round(p[YAW] / whole)
        out[YAW] -= n * whole
        if form.type == "box" and n % 2:
            out[[A, B]] = p[[B, A]]
    return out


def sides(form: Form, p: np.ndarray) -> dict[str, np.ndarray]:
    """What moving each side of the solid outwards by one metre does to its numbers. A box's sides are named
    by its own axes (its underside is on what holds it), a round solid's by its radius and its ends."""
    u = np.array([math.cos(p[YAW]), math.sin(p[YAW])]) / 2
    w = np.array([-u[1], u[0]])
    ends = {"+x": (u, B), "-x": (-u, B)}
    if form.type == "box":
        ends = {"+x": (u, A), "-x": (-u, A), "+y": (w, B), "-y": (-w, B)}
    out = {}
    if form.type != "box":
        out["radius"] = np.eye(7)[A]
    if form.type == "box" or form.lying:
        for name, (way, size) in ends.items():
            out[name] = np.eye(7)[size]
            out[name][:2] = way
    if "c" in form.free:
        out["+z"] = np.eye(7)[C]
    return out


# ---------------------------------------------------------------------------
# What a solid is held to


@dataclass(frozen=True)
class Evidence:
    """The pixels that bear on one thing: the thing's own, and the others whose rays pass near it."""

    eyes: np.ndarray
    view: np.ndarray
    way: np.ndarray
    seen: np.ndarray
    own: np.ndarray


def evidence(s: Sight, group: Group, most: int, room: float = _ROOM) -> Evidence:
    """About ``most`` pixels of the thing, and the same share of the others with a reading whose rays pass
    within ``room`` of the ball around it."""
    low, high = group.cloud.min(0), group.cloud.max(0)
    centre, reach = (low + high) / 2, float(np.linalg.norm(high - low)) / 2 + room
    to = centre - s.eyes[s.view]
    length = np.linalg.norm(s.way, axis=1)
    along = (to * s.way).sum(1) / length
    off = (to * to).sum(1) - along * along
    # A reading nearer than the ball says nothing of what is in it.
    near = (s.seen > 0) & (off <= reach * reach) & (s.seen * length >= along - reach)
    own = np.zeros(len(s.seen), dtype=bool)
    own[group.pixels] = True
    if group.name is None:
        # Its foot, too low to be told from what it stands on.
        near &= (s.point[:, 2] <= LOW) | (s.point[:, 2] > ABOVE)
    near |= own
    share = math.ceil(len(group.pixels) / most)
    if share > 1:
        # A slanted lattice, so that no row or column of the images is left out.
        start, wide = (np.array(v)[s.view] for v in (s.starts, [g[1] for g in s.grids]))
        row, column = np.divmod(np.arange(len(s.seen)) - start, wide)
        near &= (column + round(share * 0.382) * row) % share == 0
    index = np.flatnonzero(near)
    return Evidence(s.eyes, s.view[index], s.way[index], s.seen[index], own[index])


def misfit(solid: Shapes, e: Evidence) -> np.ndarray:
    """(M,): how far the depth each solid would give is from what was read, in metres, on the mean over the
    thing's pixels; the other pixels' part is in the same sum."""
    total, n = np.zeros(len(solid)), max(1, _BLOCK // len(solid))
    for i in range(0, len(e.seen), n):
        some = slice(i, i + n)
        seen = e.seen[some]
        t = rays.first(solid, e.eyes, e.view[some], e.way[some])
        off = np.minimum(np.abs(t - seen), TRUNCATE)
        front = seen - t
        other = np.where(front > FRONT, np.minimum(front, TRUNCATE), 0.0)
        total += np.where(e.own[some], off, other).sum(1)
    return total / max(1, int(e.own.sum()))


# ---------------------------------------------------------------------------
# The search


@dataclass(frozen=True)
class Fit:
    form: Form
    p: np.ndarray
    misfit: float


def _moves(form: Form, p: np.ndarray, away: np.ndarray, lift: bool) -> np.ndarray:
    """Every way (K, 7) a solid's numbers are tried along, per metre of step."""
    unit = np.eye(7)
    cos, sin = math.cos(p[YAW]), math.sin(p[YAW])
    along, across = np.zeros(7), np.zeros(7)
    along[:2], across[:2] = (cos, sin), (-sin, cos)
    out = [along, across, *sides(form, p).values()]
    if "yaw" in form.free:
        out.append(unit[YAW] * TURN)
        for name, way in sides(form, p).items():
            if name[1:] in ("x", "y"):
                # A turn about the middle of that side, which stays where it was seen.
                turned, arm = unit[YAW] * TURN, 2 * way[:2] * p[B if way[B] else A]
                turned[:2] = np.array([arm[1], -arm[0]]) / 2 * TURN
                out.append(turned)
    if form.type != "box":
        # The radius with the side towards a camera held where it is: what one view alone sees least.
        across_only = [across[:2], -across[:2]] if form.lying else away
        for way in across_only:
            grown = unit[A].copy()
            grown[:2] = way
            out.append(grown)
    if lift:
        out.append(unit[BASE])
        if "c" in form.free:
            # The underside by itself.
            out.append(unit[C] - unit[BASE])
    return np.array(out)


def _bounded(form: Form, p: np.ndarray, largest: float) -> np.ndarray:
    out = p.copy()
    low, high = (SMALLEST, largest) if form.type == "box" else (SMALLEST / 2, largest / 2)  # fmt: skip
    out[:, A] = np.clip(out[:, A], low, high)
    out[:, B] = np.clip(out[:, B], SMALLEST, largest)
    out[:, C] = np.clip(out[:, C], SMALLEST, largest)
    if form.type == "capsule":
        whole = B if form.lying else C
        out[:, whole] = np.maximum(out[:, whole], 2 * out[:, A])
    return out


def _cost(form: Form, p: np.ndarray, e: Evidence) -> np.ndarray:
    size = p[:, A] * (1 if form.type == "box" else 2)
    size = size + sum(p[:, k] for k, n in ((B, "b"), (C, "c")) if n in form.free)
    return misfit(solids(form, p), e) + SIZE_COST * size


def _search(
    form: Form,
    p: np.ndarray,
    e: Evidence,
    away: np.ndarray,
    steps: tuple[float, float],
    largest: float,
    lift: bool,
) -> tuple[np.ndarray, float]:
    """The numbers near ``p`` of the least cost, down to the last of ``steps``."""
    p = _bounded(form, p[None], largest)[0]
    best = float(_cost(form, p[None], e)[0])
    step, before = steps[0], p
    while step >= steps[1]:
        moves = _moves(form, p, away, lift) * step
        tried = _bounded(form, p + np.concatenate([moves, -moves]), largest)
        cost = _cost(form, tried, e)
        k = int(cost.argmin())
        helped = np.flatnonzero(cost < best)
        if len(helped) > 1:
            # All that helped at once, and the way it has been going.
            more = np.stack([p + (tried[helped] - p).sum(0), tried[k] + (p - before)])
            more = _bounded(form, more, largest)
            tried, cost = np.concatenate([tried, more]), np.concatenate([cost, _cost(form, more, e)])  # fmt: skip
            k = int(cost.argmin())
        if cost[k] < best - 1e-9:
            before, p, best = p, tried[k], float(cost[k])
        else:
            step, before = step / 2, p
    return p, best


def _starts(form: Form, cloud: np.ndarray, base: float) -> np.ndarray:
    """Where the search may begin: the rectangle around the points' spot at each of a few turns, as a solid."""
    top = max(float(np.quantile(cloud[:, 2], 0.98)) - base, SMALLEST)
    out = []
    for yaw in np.radians(np.arange(0, 90, 7.5)):
        turn = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])  # fmt: skip
        low, high = np.quantile(cloud[:, :2] @ turn, (0.02, 0.98), axis=0)
        size = np.maximum(high - low, SMALLEST)
        at = turn @ ((low + high) / 2)
        if form.type == "box":
            out.append([*at, yaw, *size, top, base])
        elif form.lying:
            out.append([*at, yaw, top / 2, size[0], 0, base])
            out.append([*at, yaw + math.pi / 2, top / 2, size[1], 0, base])
        elif form.type == "sphere":
            out.append([*at, 0, top / 2, 0, 0, base])
        else:
            out.append([*at, 0, size.max() / 2, 0, top, base])
            out.append([*at, 0, size.min() / 2, 0, top, base])
    return np.array(out)


def _apart(form: Form, p: np.ndarray, others: list[np.ndarray]) -> bool:
    """Whether a start is another one than those: turned by a fifth of what makes the solid itself again, since a
    search finds its way over a part of a turn only."""
    if not others or "yaw" not in form.free:
        return not others
    turn = math.pi if form.lying else math.pi / 2
    return all(abs((p[YAW] - o[YAW] + turn / 2) % turn - turn / 2) > turn / 5 for o in others)  # fmt: skip


def fit(s: Sight, group: Group, base: float, largest: float, lift: bool = False) -> list[Fit]:  # fmt: skip
    """The best solid of every form for the thing, with its underside at ``base`` (with ``lift``, that is where
    the underside starts, and it is searched for too); the least misfit first."""
    coarse, fine = evidence(s, group, _COARSE), evidence(s, group, _FINE)
    # The directions from the cameras that see the thing to it, on the support.
    eyes = s.eyes[list(group.views)][:4, :2]
    away = group.cloud[:, :2].mean(0) - eyes
    away /= np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-9)
    rough = []
    for form in FORMS:
        starts = _bounded(form, _starts(form, group.cloud, base), largest)
        order, begun = np.argsort(_cost(form, starts, coarse), kind="stable"), []
        for k in order:
            if len(begun) < 3 and _apart(form, starts[k], begun):
                begun.append(starts[k])
        ends = [_search(form, p, coarse, away, (STEPS[0], _FINE_STEP), largest, lift) for p in begun]  # fmt: skip
        rough.append((form, min(ends, key=lambda end: end[1])))
    least = min(cost for _, (_, cost) in rough)
    out = []
    for form, (p, cost) in rough:
        if cost <= _HOPELESS[0] * least + _HOPELESS[1]:
            p, _ = _search(form, p, fine, away, (2 * _FINE_STEP, STEPS[1]), largest, lift)  # fmt: skip
        out.append(Fit(form, plain(form, p), float(misfit(solids(form, p[None]), fine)[0])))  # fmt: skip
    return sorted(out, key=lambda f: f.misfit)


def choose(fits: list[Fit]) -> tuple[Fit, Fit]:
    """The simplest form about as good as the best (:data:`MARGIN`), and the runner-up: the best of the others."""
    limit = fits[0].misfit * (1 + MARGIN[1]) + MARGIN[0]
    good = [f for f in fits if f.misfit <= limit]
    chosen = min(good, key=lambda f: FORMS.index(f.form))
    return chosen, next(f for f in fits if f is not chosen)


# ---------------------------------------------------------------------------
# What the views do not say


def _contradicted(form: Form, p: np.ndarray, e: Evidence) -> np.ndarray:
    """(M, N): the pixels each solid stands in front of what was read at."""
    t = rays.first(solids(form, p), e.eyes, e.view, e.way)
    return e.seen - t > OPEN_FRONT


def _denied(form: Form, p: np.ndarray, grown: np.ndarray, e: Evidence) -> np.ndarray:
    """(M,): whether the views deny each of the solids ``grown`` from ``p``: enough pixels that ``p`` is
    right about, or at least not in front of, are ones the grown solid stands in front of."""
    new = _contradicted(form, grown, e) & ~_contradicted(form, p[None], e)
    return new.sum(1) >= max(OPEN_PIXELS[0], OPEN_PIXELS[1] * int(e.own.sum()))


def open_sides(f: Fit, e: Evidence) -> list[str]:
    """The sides that could be :data:`OPEN` metres further out and no view would show it."""
    moved = sides(f.form, f.p)
    grown = f.p + OPEN * np.array(list(moved.values()))
    return [n for n, no in zip(moved, _denied(f.form, f.p, grown, e)) if not no]


def complete(
    f: Fit, e: Evidence, largest: float, others: Shapes | None = None
) -> tuple[Fit, dict[str, str]]:
    """The fit with a size no view shows made up for, and which sizes those are.

    A box of which one upright face is seen says nothing of its depth: any depth explains the views as well
    as the next, and the search ends with the least. The depth is then taken to be the width (a lying
    cylinder seen from its end is taken to be as long as it is thick), or, where a view or one of the
    ``others`` standing there leaves less room than that, as much as there is."""
    assumed: dict[str, str] = {}
    is_open, moved = open_sides(f, e), sides(f.form, f.p)
    for low, high, size in (("-x", "+x", A if f.form.type == "box" else B), ("-y", "+y", B)):  # fmt: skip
        hidden = [s for s in (low, high) if s in is_open]
        if not hidden or low not in moved:
            continue
        way = moved[hidden[0]]
        thin = f.p + (SMALLEST - f.p[size]) * way
        if misfit(solids(f.form, thin[None]), e)[0] > f.misfit + UNSEEN:
            continue
        other = f.p[B if size == A else A] if f.form.type == "box" else 2 * f.p[A]
        room = np.linspace(0, min(other, largest) - SMALLEST, 65)
        tried = thin + room[:, None] * way
        no = _denied(f.form, thin, tried, e)
        if others is not None:
            m, n = len(tried), len(others)
            deep, _ = depths(solids(f.form, np.repeat(tried, n, 0)), others.take(np.tile(np.arange(n), m)))  # fmt: skip
            deep = np.maximum(deep, 0).reshape(m, n)
            no |= (deep - deep[0] > CLEAR).any(1)
        # The furthest the side goes before the first depth that is not possible; the least one always is.
        last = int(np.argmax(no)) - 1 if no.any() else len(room) - 1
        p = tried[last]
        f = replace(f, p=p, misfit=float(misfit(solids(f.form, p[None]), e)[0]))
        assumed["xy"[size == B and f.form.type == "box"]] = "as wide" if last == len(room) - 1 else "as deep as there is room for"  # fmt: skip
    return f, assumed
