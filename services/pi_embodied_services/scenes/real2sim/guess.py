"""Where each thing is about (``infra/real2sim``), before anything of it was measured: some points on it as it stands at the
first moment, in the recording's world.

The list of things may say so (``rough``), but what is read off a picture is centimetres off, enough to give a small thing
its neighbour's outline. So SAM 3 is asked for the things by their names in pictures from before they were touched, and
the depth under its outlines says where such things are. :func:`located` moves the whole list by the one shift most of its
things agree on, and then each thing by what is left when it is found again and again in one place. :func:`named` gives
those the list has no place for the places their name is found at. A depth can be wrong by a hand's breadth all over a shiny thing, and
in most of the pictures: of the places it says, the one counts that the outlines of all the cameras agree on. SAM 3 finds the
red can for "orange can" too, if less surely: :func:`settled` leaves an outline to the name that fits it best. :func:`felt` looks for what
no name finds, by single pixels around the place it is expected at.

Without a depth none of this can be done: then the list is taken at its word, and every thing needs its ``rough``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull, QhullError

from pi_embodied_services.scenes.real2sim import render, rigid
from pi_embodied_services.scenes.real2sim.capture import Picture, Recording
from pi_embodied_services.scenes.real2sim.segment import ALIKE, Segmenter
from pi_embodied_services.scenes.real2sim.things import Thing

#: Pixels below are those of a picture this wide; in another they go with its width.
WIDE = 800
#: How far a depth is believed (m).
NEAR, FAR = 0.1, 3.0
#: The least score of an outline by a name, and by a pixel.
BY_NAME, BY_PIXEL = 0.30, 0.35
#: How far the places of one thing lie apart from picture to picture (m).
APART = 0.014
#: The farthest the whole list is moved, and the farthest one thing after that (m).
ALL_FAR, ONE_FAR = 0.17, 0.05
#: Two things are not in one place: the least distance of their middles (m).
BESIDE = 0.012
#: An outline shows a thing that is taken to be somewhere when they have this much in common; and it shows nothing else beside it
#: from there on.
SHOWS, ITS_OWN = 0.25, 0.4
#: What is measured this much nearer than a thing's near side stands before it (m).
BEFORE = 0.02
#: What the depths of so many of the pictures say of a place, against what the outlines of all of them say.
BY_DEPTH = 0.2
#: The most places that are looked into for one thing, the pixels at which a picture has one in view, and the score of an outline that is
#: as good as any.
PLACES, IN_VIEW, SURE = 6, 40, 0.7
#: How well what a pixel is part of has to do for a thing, by its size and by how near it is to where the thing is expected: on average over
#: the pictures, and where one picture alone has it in view.
DOES, ALONE = 0.18, 0.7


@dataclass(frozen=True)
class Guess:
    thing: Thing
    #: Points on it at the first moment, in the recording's world.
    points: np.ndarray
    #: What says so.
    by: str
    #: Whether the pictures have shown it there, or somebody who knows.
    sure: bool = False
    #: The pictures that did.
    found: int = 0

    @property
    def middle(self) -> np.ndarray:
        return (self.points.min(axis=0) + self.points.max(axis=0)) / 2

    @property
    def length(self) -> float:
        """Its longest way across (m)."""
        return float(np.linalg.norm(np.ptp(self.points, axis=0)))

    def by_a_shift(self, shift: np.ndarray, **more) -> Guess:
        return replace(self, points=self.points + shift, **more)


@dataclass(frozen=True)
class Sight:
    """What a picture shows of a thing, were it alone in the world and as round as its points' hull."""

    #: The middle of the side that is seen, in the world.
    place: np.ndarray
    #: The side of a square as large as the outline, at the thing (m).
    size: float
    #: Whether all of it is inside of the picture.
    whole: bool


#: A thing's hull is drawn in a picture this much smaller.
COARSE = 4


def sight(points: np.ndarray, p: Picture) -> Sight | None:
    """The sight of some points; None when they are not in front of the camera."""
    (w, h), K = p.camera.size, p.camera.K
    seen = rigid.put(rigid.inverse(p.cam2world), points)
    if (seen[:, 2] < 0.05).any():
        return None
    at = render.in_pixels(seen, K)
    edge = 4 * w / WIDE
    low, high = at[:, :2].min(axis=0), at[:, :2].max(axis=0)
    whole = bool(low.min() > edge and high[0] < w - 1 - edge and high[1] < h - 1 - edge)
    if (high < 0).any() or low[0] > w or low[1] > h:
        return None
    try:
        hull = ConvexHull(points, qhull_options="QJ").simplices
        area = ConvexHull(at[:, :2]).volume
    except QhullError:
        return None
    depth, _ = render.draw(at / (COARSE, COARSE, 1), hull, (w // COARSE + 1, h // COARSE + 1))  # fmt: skip
    rows, cols = np.nonzero(np.isfinite(depth))
    if len(rows):
        z = depth[rows, cols]
        front = np.column_stack([(cols * COARSE - K[0, 2]) / K[0, 0] * z, (rows * COARSE - K[1, 2]) / K[1, 1] * z, z])  # fmt: skip
        place = rigid.put(p.cam2world, np.median(front, axis=0))
    else:
        place = np.median(points, axis=0)
    return Sight(place, math.sqrt(area) * float(np.median(at[:, 2])) / K[0, 0], whole)


@dataclass(frozen=True)
class Sighting:
    """Something SAM 3 found, and what the depth under its outline says."""

    picture: Picture
    words: str
    score: float
    #: Its outline: the window of the mask that holds all of it, and the row and the column that begins at.
    window: np.ndarray
    corner: tuple[int, int]
    #: The middle of what is seen of it, in the world, and its size as a :class:`Sight` has it. None where the picture has no
    #: depth.
    place: np.ndarray | None = None
    size: float = 0.0
    #: Some of what is seen of it.
    points: np.ndarray | None = None
    #: Whether the picture's edge leaves all of it in.
    whole: bool = True

    def overlap(self, mask: np.ndarray) -> float:
        """How much of its outline and a mask of the same picture is in both."""
        (row, col), (h, w) = self.corner, self.window.shape
        both = int((mask[row : row + h, col : col + w] & self.window).sum())
        return both / max(int(mask.sum()) + int(self.window.sum()) - both, 1)

    @property
    def mask(self) -> np.ndarray:
        (row, col), (h, w) = self.corner, self.window.shape
        out = np.zeros(self.picture.camera.size[::-1], bool)
        out[row : row + h, col : col + w] = self.window
        return out


def _under(mask: np.ndarray, p: Picture, depth: np.ndarray, hide: np.ndarray, least: int) -> tuple[np.ndarray, float, np.ndarray, bool] | None:  # fmt: skip
    """The place, the size and some points of what a mask shows, and whether the picture's edge leaves all of it in; None when it is too
    small, or behind a hand."""
    (w, h), K = p.camera.size, p.camera.K
    count, edge = int(mask.sum()), 4 * w / WIDE
    if not count or (mask & hide).sum() > 0.3 * count:
        return None
    inside = ndimage.binary_erosion(mask, np.ones((3, 3))) & ~hide
    rows, cols = np.nonzero(inside & (depth > NEAR) & (depth < FAR))
    if len(rows) < least * (w / WIDE) ** 2 or len(rows) < 4:
        return None
    whole = bool(min(rows.min(), cols.min()) >= edge and cols.max() <= w - 1 - edge and rows.max() <= h - 1 - edge)  # fmt: skip
    z = depth[rows, cols].astype(np.float64)
    at = np.column_stack([(cols - K[0, 2]) / K[0, 0] * z, (rows - K[1, 2]) / K[1, 1] * z, z])  # fmt: skip
    middle = np.median(at, axis=0)
    size = math.sqrt(count) * middle[2] / K[0, 0]
    return rigid.put(p.cam2world, middle), size, rigid.put(p.cam2world, at[:: max(len(at) // 300, 1)]), whole  # fmt: skip


def sightings(recording: Recording, segmenter: Segmenter, words: Iterable[str], pictures: list[Picture]) -> list[Sighting]:  # fmt: skip
    """What each of the names finds in the pictures."""
    out, words = [], sorted(set(words))
    for p in pictures:
        rgb, depth, hide = recording.image(p), recording.depth(p), recording.hidden(p)
        for name in words:
            for mask, score in segmenter.named(rgb, name, BY_NAME):
                count = int(mask.sum())
                if count < 40 * (p.camera.size[0] / WIDE) ** 2 or mask.mean() > 0.3 or (mask & hide).sum() > 0.3 * count:  # fmt: skip
                    continue
                rows, cols = (np.flatnonzero(mask.any(axis=k)) for k in (1, 0))
                window = mask[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1].copy()
                got = None if depth is None else _under(mask, p, depth, hide, 40)
                out.append(Sighting(p, name, score, window, (int(rows[0]), int(cols[0])), *(got or ())))  # fmt: skip
    return out


def settled(seen: list[Sighting], things: Iterable[Thing]) -> list[Sighting]:
    """The sightings without those whose outline another name of the list fits better. In each picture every thing gets one outline at
    most, all of them so that their scores add up to the most; what is left over goes to the surest name."""
    slots = [t.prompt for t in things]
    pictures: dict[int, list[Sighting]] = {}
    for s in seen:
        pictures.setdefault(s.picture.index, []).append(s)
    out = []
    for rows in pictures.values():
        groups: list[list[Sighting]] = []
        for s in rows:
            mask = s.mask
            mine = next((g for g in groups if g[0].overlap(mask) >= ALIKE), None)
            if mine is None:
                groups.append([s])
            else:
                mine.append(s)
        score = np.zeros((len(slots), len(groups)))
        for k, group in enumerate(groups):
            for s in group:
                for i, words in enumerate(slots):
                    if words == s.words:
                        score[i, k] = max(score[i, k], s.score)
        of = {k: slots[i] for i, k in zip(*linear_sum_assignment(score, maximize=True)) if score[i, k] > 0}  # fmt: skip
        for k, group in enumerate(groups):
            words = of.get(k) or max(group, key=lambda s: s.score).words
            out += [s for s in group if s.words == words]
    return out


# ---------------------------------------------------------------------------
# Things the list has a place for


def located(guesses: list[Guess], seen: list[Sighting], until: Mapping[str, float]) -> list[Guess]:  # fmt: skip
    """The guesses where the pictures have them. ``until`` says when a thing was first touched: what a picture shows from then
    on says nothing of where it stood."""
    of, index, number, off, weight = [], [], [], [], []
    sights: dict[tuple[int, int], Sight | None] = {}
    for i, s in enumerate(seen):
        for j, g in enumerate(guesses):
            if g.sure or s.place is None or not s.whole or g.thing.prompt != s.words or s.picture.time_s >= until.get(g.thing.name, math.inf):  # fmt: skip
                continue
            key = j, s.picture.index
            if key not in sights:
                sights[key] = sight(g.points, s.picture)
            v = sights[key]
            if v is not None and v.whole and v.size < 0.5 and 0.45 < s.size / max(v.size, 1e-6) < 2.2:  # fmt: skip
                of.append(i)
                index.append(s.picture.index)
                number.append(j)
                off.append(s.place - v.place)
                weight.append(min(s.score / 0.5, 1.0))
    if not off:
        return guesses
    of, index, number, off, weight = (np.array(x) for x in (of, index, number, off, weight))  # fmt: skip
    together = _agreed(index, number, off, weight)
    alone: dict[int, list[np.ndarray]] = {}
    for k in np.unique(index):
        mine = np.flatnonzero(index == k)
        things, places = np.unique(number[mine]), np.unique(of[mine])
        # One sighting is of one thing: each gets at most one, all of them as near as can be.
        far = np.full((len(things), len(places)), 1.2 * ONE_FAR)
        rest = np.zeros((*far.shape, 3))
        at = np.searchsorted(things, number[mine]), np.searchsorted(places, of[mine])
        rest[at] = off[mine] - together
        far[at] = np.minimum(np.linalg.norm(rest[at], axis=1), 1.2 * ONE_FAR)
        for a, b in zip(*linear_sum_assignment(far)):
            if far[a, b] < ONE_FAR:
                alone.setdefault(int(things[a]), []).append(rest[a, b])
    out, looked = [], np.unique(index)
    times = {s.picture.index: s.picture.time_s for s in seen}
    for j, g in enumerate(guesses):
        if g.sure:
            out.append(g)
            continue
        got = np.array(alone.get(j, np.zeros((0, 3))))
        chances = sum(times[k] < until.get(g.thing.name, math.inf) for k in looked.tolist())  # fmt: skip
        middle = np.median(got, axis=0) if len(got) else np.zeros(3)
        often = len(got) >= max(min(2, chances), 0.25 * chances, 1)
        one_place = often and np.median(np.linalg.norm(got - middle, axis=1)) < BESIDE
        out.append(g.by_a_shift(together + middle * one_place, sure=bool(one_place), found=len(got)))  # fmt: skip
    return out


def _agreed(index: np.ndarray, number: np.ndarray, off: np.ndarray, weight: np.ndarray) -> np.ndarray:  # fmt: skip
    """The one shift most of the things agree on, or none: ``off`` is how far each sighting is from a thing it could be of."""
    pictures = len(np.unique(index))
    pair = np.unique(np.column_stack([index, number]), axis=0, return_inverse=True)[1].reshape(-1)  # fmt: skip

    def worth(shift: np.ndarray) -> float:
        """The things found in a picture, less one for every 25 cm of it."""
        near = np.exp(-((off - shift) ** 2).sum(axis=1) / (2 * APART**2)) * weight
        best = np.zeros(pair.max() + 1)
        np.maximum.at(best, pair, near)
        return float(best.sum()) / pictures - 4 * float(np.linalg.norm(shift))

    none = np.zeros(3)
    best = max([none, *off[np.linalg.norm(off, axis=1) < 0.16]], key=worth)
    for _ in range(5):
        near = np.exp(-((off - best) ** 2).sum(axis=1) / (2 * (1.15 * APART) ** 2))
        if near.sum() > 1:
            best = near @ off / near.sum()
    agree = np.linalg.norm(off - best, axis=1) < 0.02
    # One thing in a few pictures is no evidence for a shift of them all.
    enough = worth(best) >= worth(none) + 0.3 and worth(best) * pictures >= 3 and len(np.unique(number[agree])) >= 2  # fmt: skip
    return best if enough and np.linalg.norm(best) <= ALL_FAR else none


# ---------------------------------------------------------------------------
# Things it has no place for


def named(things: list[Thing], taken: list[Guess], seen: list[Sighting], until: Mapping[str, float]) -> list[Guess]:  # fmt: skip
    """A guess for each of the things that is found by its name. Of like things the surest place goes to the first of the list.
    What a guess of ``taken`` explains is not taken for another thing."""
    out, chosen = [], list(taken)
    least = max(min(2, len({s.picture.index for s in seen})), 1)
    for thing in things:
        rows = [s for s in seen if s.words == thing.prompt and s.picture.time_s < until.get(thing.name, math.inf)]  # fmt: skip
        got = _best_place([s for s in rows if not any(_same(s, g) for g in chosen)])
        if got is not None and got[1] >= least:
            guess = Guess(thing, got[0], "its name", True, got[1])
            out.append(guess)
            chosen.append(guess)
    return out


def _best_place(rows: list[Sighting]) -> tuple[np.ndarray, int] | None:
    """Points on the thing the sightings are of, where most of them have it, and how many pictures do."""
    pictures = {s.picture.index: s.picture for s in rows}
    left, best = [s for s in rows if s.place is not None], None
    # Of a thing that no picture has whole, the parts that they show.
    left = [s for s in left if s.whole] or left
    deep = len({s.picture.index for s in left})
    for _ in range(PLACES):
        mine = _one_place(left)
        if not mine:
            break
        left = [s for s in left if not any(s is m for m in mine)]
        points = np.concatenate([s.points for s in mine])
        # The depth runs over at an outline's edge.
        low, high = np.percentile(points, [3, 97], axis=0)
        inside = ((points >= low) & (points <= high)).all(axis=1)
        points = points[inside] if inside.sum() >= 8 else points
        points = points[:: max(len(points) // 1500, 1)]
        there = {i: silhouette(points, p) for i, p in pictures.items()}
        shown = {i: (0.0, 0.0) for i, p in pictures.items() if there[i].sum() >= IN_VIEW * (p.camera.size[0] / WIDE) ** 2}  # fmt: skip
        for s in rows:
            if (i := s.picture.index) in shown:
                over = s.overlap(there[i])
                shown[i] = max(shown[i], (over * min(s.score / SURE, 1.0), over))
        if not shown:
            continue
        # A picture that looks elsewhere says nothing against a place.
        worth = float(np.mean([x for x, _ in shown.values()])) + BY_DEPTH * len(mine) / deep  # fmt: skip
        if best is None or worth > best[0]:
            best = worth, points, sum(over > SHOWS for _, over in shown.values())
    return best and best[1:]


def _one_place(rows: list[Sighting]) -> list[Sighting]:
    """The sightings that are of one thing, the one that most of the pictures show: at most one of each."""
    if not rows:
        return []
    pictures = np.unique([s.picture.index for s in rows], return_inverse=True)[1]
    place, size = np.array([s.place for s in rows]), np.array([s.size for s in rows])
    worth = np.array([min(s.score / 0.5, 1.0) for s in rows])
    ray = place - np.array([s.picture.cam2world[:3, 3] for s in rows])
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    # An outline over two things that stand close is larger than either.
    larger = np.log(size[:, None] / size[None]) / 0.25
    best = None
    # The middle of a round thing lies behind what is seen of it, that of a flat one does not.
    for behind in (0.0, 0.2):
        at = place + behind * size[:, None] * ray
        far = np.linalg.norm(at[:, None] - at[None], axis=2) / np.maximum(APART, 0.2 * size)[:, None]  # fmt: skip
        near = np.exp(-(far**2 + larger**2) / 2) * worth
        shown = np.zeros((len(rows), pictures.max() + 1))
        for k in range(shown.shape[1]):
            shown[:, k] = near[:, pictures == k].max(axis=1)
        i = int(shown.sum(axis=1).argmax())
        if best is None or shown[i].sum() > best[0]:
            best = shown[i].sum(), near[i]
    near = best[1]
    first = [np.flatnonzero(pictures == k)[near[pictures == k].argmax()] for k in range(pictures.max() + 1)]  # fmt: skip
    first = [i for i in first if near[i] > 0.2]
    usual = float(np.median(size[first]))
    return [rows[i] for i in first if 0.75 < size[i] / usual < 1.25]


def _same(s: Sighting, g: Guess) -> bool:
    """Whether a sighting is of a thing that has its place already."""
    reach = max(BESIDE, 0.35 * min(s.size, g.length))
    if s.place is not None and np.linalg.norm(g.points - s.place, axis=1).min() < reach:
        return True
    return s.overlap(silhouette(g.points, s.picture)) > ITS_OWN


def shows(p: Picture, g: Guess, seen: Iterable[Sighting], depth: np.ndarray, hide: np.ndarray) -> bool | None:  # fmt: skip
    """Whether a picture has a thing in its place, by the sightings of its name; None when it does not say, for the place is out
    of view or something stands before it."""
    mine = (s for s in seen if s.picture.index == p.index and s.words == g.thing.prompt)
    if any(_same(s, g) for s in mine):
        return True
    there = silhouette(g.points, p)
    near = rigid.put(rigid.inverse(p.cam2world), g.points)[:, 2].min()
    clear = int((there & ~hide & (depth > near - BEFORE)).sum())
    least = IN_VIEW * (p.camera.size[0] / WIDE) ** 2
    return False if clear >= max(least, 0.7 * there.sum()) else None


# ---------------------------------------------------------------------------
# Things no name finds


def felt(guesses: list[Guess], recording: Recording, segmenter: Segmenter, pictures: list[Picture], until: Mapping[str, float], skip: Iterable[str] = ()) -> list[Guess]:  # fmt: skip
    """The guesses, those that are not sure looked for by pixels: a grid of them about the place each is expected at, in up to six
    pictures. What comes out has to have its size, and to be in one place in all of them; where one picture alone could show it, to be
    nearly where it is expected: what stands beside that place may be another of its kind."""
    known = [g for g in guesses if g.sure]
    lost = [j for j, g in enumerate(guesses) if not g.sure and g.thing.movable and g.thing.name not in skip]  # fmt: skip
    if not lost:
        return guesses
    out = list(guesses)
    asked = dict.fromkeys(lost, 0)
    found: dict[int, list[tuple[int, np.ndarray, float]]] = {j: [] for j in lost}
    for p in pictures:
        wanted = []
        for j in lost:
            v = sight(out[j].points, p) if asked[j] < 6 and p.time_s < until.get(out[j].thing.name, math.inf) else None  # fmt: skip
            if v is not None and v.whole and v.size <= 0.35:
                wanted.append((j, v))
        depth = recording.depth(p) if wanted else None
        if depth is None:
            continue
        rgb, hide = recording.image(p), recording.hidden(p)
        others = [silhouette(g.points, p) for g in known]
        for j, v in wanted:
            mine = silhouette(out[j].points, p)
            if hide[mine].mean() > 0.3:
                continue
            asked[j] += 1
            for shift, worth in _by_pixels(segmenter, p, rgb, depth, hide, others, v):
                found[j].append((p.index, shift, worth))
    put: list[np.ndarray] = [g.middle for g in known]
    left = set(lost)
    while left:
        best = None
        for j in left:
            rows = [r for r in found[j] if all(np.linalg.norm(out[j].middle + r[1] - q) > BESIDE for q in put)]  # fmt: skip
            for _, at, _ in sorted(rows, key=lambda r: -r[2])[:60]:
                by: dict[int, float] = {}
                for k, shift, worth in rows:
                    near = worth * math.exp(-float(((shift - at) ** 2).sum()) / (2 * 0.010**2))  # fmt: skip
                    by[k] = max(by.get(k, 0.0), near)
                share, seen = sum(by.values()) / max(asked[j], 1), sum(x > 0.05 for x in by.values())  # fmt: skip
                enough = share >= (DOES if asked[j] > 1 else ALONE)
                if enough and seen >= min(2, asked[j]) and (best is None or share > best[0]):  # fmt: skip
                    best = share, j, at, seen
        if best is None:
            break
        _, j, at, seen = best
        near = [s for _, s, _ in found[j] if np.linalg.norm(s - at) < BESIDE]
        out[j] = out[j].by_a_shift(np.median(near, axis=0), by="a pixel", sure=True, found=seen)  # fmt: skip
        put.append(out[j].middle)
        left.discard(j)
    return out


def _by_pixels(segmenter: Segmenter, p: Picture, rgb: np.ndarray, depth: np.ndarray, hide: np.ndarray, others: list[np.ndarray], v: Sight) -> list[tuple[np.ndarray, float]]:  # fmt: skip
    """What the pixels around a thing's place are part of: how far it is from there, and how well it would do."""
    (w, h), out, done = p.camera.size, [], set()
    grid = np.array([(a, b, 0.0) for a in (-0.045, -0.022, 0.0, 0.022, 0.045) for b in (-0.045, -0.022, 0.0, 0.022, 0.045)])  # fmt: skip
    at = render.in_pixels(rigid.put(rigid.inverse(p.cam2world), v.place + grid), p.camera.K)  # fmt: skip
    for col, row, z in at:
        if z < 0.05 or not (3 < col < w - 4 and 3 < row < h - 4) or hide[int(row), int(col)]:  # fmt: skip
            continue
        for mask, score in segmenter.at(rgb, int(row), int(col), BY_PIXEL):
            count = int(mask.sum())
            key = count, int(mask.any(axis=1).argmax())
            if key in done or mask.mean() > 0.2:
                continue
            done.add(key)
            got = _under(mask, p, depth, hide, 20)
            if got is None or not got[3] or any((mask & o).sum() > max(0.5 * count, 0.4 * o.sum()) for o in others):  # fmt: skip
                continue
            shift, larger = got[0] - v.place, math.log(got[1] / max(v.size, 1e-6))
            aside = float(np.hypot(*shift[:2]))
            if abs(larger) > 0.8 or aside > 0.09 or abs(shift[2]) > 0.06:
                continue
            out.append((shift, min(score / 0.8, 1.0) * math.exp(-0.5 * ((aside / 0.045) ** 2 + (larger / 0.35) ** 2))))  # fmt: skip
    return out


def along_with(guesses: list[Guess], before: Mapping[str, np.ndarray]) -> list[Guess]:
    """The guesses that are not sure, shifted as their sure neighbours were: ``before`` has the middles from before, of all that had one."""
    sure = [g for g in guesses if g.sure and g.thing.name in before]
    if not sure:
        return guesses
    where = np.array([before[g.thing.name] for g in sure])
    moved = np.array([g.middle - before[g.thing.name] for g in sure])
    # One that went elsewhere than most says nothing of the others.
    like = np.linalg.norm(moved - np.median(moved, axis=0), axis=1) < 0.03
    out = []
    for g in guesses:
        if g.sure:
            out.append(g)
            continue
        weight = like / (((where - before[g.thing.name]) ** 2).sum(axis=1) + 0.06**2)
        shift = weight @ moved / weight.sum() if weight.sum() > 0 else np.median(moved, axis=0)  # fmt: skip
        out.append(g.by_a_shift(before[g.thing.name] + shift - g.middle))
    return out


# ---------------------------------------------------------------------------
# A thing's points as an outline


def silhouette(points: np.ndarray, p: Picture) -> np.ndarray:
    """The pixels inside of the points' outline (H, W; bool)."""
    from PIL import Image, ImageDraw

    out = Image.new("1", p.camera.size)
    at = render.in_pixels(rigid.put(rigid.inverse(p.cam2world), points), p.camera.K)
    at = np.clip(at[at[:, 2] > 0.04, :2], -2e4, 2e4)
    if len(at) >= 3:
        try:
            rim = at[ConvexHull(at).vertices]
        except QhullError:
            return np.asarray(out)
        ImageDraw.Draw(out).polygon([tuple(x) for x in rim.tolist()], fill=1, outline=1)
    return np.asarray(out)
