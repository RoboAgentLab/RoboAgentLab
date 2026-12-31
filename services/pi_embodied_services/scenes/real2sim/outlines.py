"""The outlines (``infra/real2sim``): which pixels of which picture show which thing, by SAM 3.

1. ``guess.py`` says where each thing is about, and by that ``track.assigned`` which of them each hold is of. A hold near none of
   them is of a thing the list has missed: it gets a name of its own, for a gripper that carries nothing is no replay.
2. Some pictures are picked: sharp ones all over the recording, more of them within the holds, where a thing is near and
   nothing hides it, and while a drawer stands open.
3. In each, every thing that is known to be somewhere, at rest before it is first touched or in a gripper, gets the outline
   that fits its place best: one its name finds, else one a pixel is part of. An outline of the empty room between the fingers
   (``fingers.py``) is none.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, field, replace
from itertools import count

import numpy as np
from scipy import ndimage

from pi_embodied_services.scenes.real2sim import guess, holds, render, rigid
from pi_embodied_services.scenes.real2sim import track as tracks
from pi_embodied_services.scenes.real2sim.capture import (
    Gripper,
    Hold,
    Picture,
    Recording,
)
from pi_embodied_services.scenes.real2sim.fingers import Fingers
from pi_embodied_services.scenes.real2sim.guess import WIDE, Guess
from pi_embodied_services.scenes.real2sim.labels import Labels
from pi_embodied_services.scenes.real2sim.segment import Segmenter
from pi_embodied_services.scenes.real2sim.things import MAX_THINGS, Spot, Thing
from pi_embodied_services.scenes.real2sim.track import Segment, Way
from pi_embodied_services.scenes.real2sim.votes import HAND, grown
from pi_embodied_services.scenes.spec import SpecError

#: What takes the pictures belongs to no place, nor does what works in them.
HANDS = ("person", "hand", "arm", "robot gripper", "handheld device")
#: What SAM 3's score for what a pixel is part of counts for beside how well that fits the place.
SURE = 0.5
#: Pictures asked where the things are about, those of each camera on a gripper beside them, and pictures asked pixel by pixel for what
#: no name finds.
ASKED, ASKED_BESIDE, ASKED_AGAIN = 18, 6, 40
#: Pictures that get outlines: of the cameras no gripper carries, and of each that one carries. Half as many again after
#: the first touch.
FREE_PICTURES, OWN_PICTURES = 28, 14
#: And in the holds of each thing, by cameras: those no gripper carries, the holding gripper's own, the other ones'. The
#: first for its longest hold, the second for the next three.
IN_HOLDS = ((8, 10, 4), (4, 5, 2))
#: While a drawer stands open by this much (m): what is in it shows only then.
OPEN, WHILE_OPEN = 0.05, (12, 8)
#: A hold that begins this soon (s) had its thing from the first moment on.
AT_FIRST = 1.0
#: Before a hold a thing is let be for so long (s); in one it is looked at from so long after its beginning to so long
#: before its end.
UNTOUCHED, SETTLED = 0.2, (0.06, 0.1)
#: A hold of nothing known has to last this long to be a thing of its own (s), and this is how large that is taken to be (m).
MISSED, MISSED_RADIUS = 1.0, 0.022
#: Pictures that are asked what a gripper has at the first moment: from before it lets go, and from after. While its fingers are this near
#: to a place (m), what shows there may be what they have, and what they let go of there lies no farther from them.
ASKED_FIRST, AT_FINGERS = 8, 0.1
#: The least pixels of an outline, in a picture of the usual width.
LEAST = 40


@dataclass(frozen=True)
class Outlines:
    labels: Labels
    #: The things of the list, and those it had missed.
    things: list[Thing]
    #: Points on each, and how they were found.
    guesses: dict[str, Guess]
    #: What each hold is of, and how the things go by that.
    holds: list[Hold]
    ways: dict[str, Way]
    #: Things no picture shows: nothing can be made of them.
    lost: list[str] = field(default_factory=list)
    missed: list[str] = field(default_factory=list)
    #: The words of the list SAM 3 finds nothing by in any of these pictures: what they are of was found by pixels, if at all, and does better
    #: under another name.
    unknown: list[str] = field(default_factory=list)
    #: What a gripper has and nothing is made of, with the reason.
    left_out: list[dict] = field(default_factory=list)


def phase(way: Way, thing: Thing, time_s: float) -> int | None:
    """0 while a thing stands as it did at first, n in its n-th hold; None when nothing says where it is: while it is
    taken, and once it was let go."""
    if not way.grasps or time_s < way.grasps[0].from_s - UNTOUCHED:
        return 0
    if not thing.movable or thing.material == "cloth":
        return None
    early, late = SETTLED
    return next((n for n, g in enumerate(way.grasps, 1) if g.from_s + early <= time_s <= g.to_s - late), None)  # fmt: skip


def as_seen_by(way: Way, recording: Recording, p: Picture) -> Picture:
    """The picture with its camera where the thing sees it: moved back along with the thing to where that was at first."""
    return replace(p, cam2world=rigid.inverse(way.gone(recording.grippers, p.time_s)) @ p.cam2world)  # fmt: skip


# ---------------------------------------------------------------------------
# What stands where, and who took it


def _ball(at: np.ndarray, radius: float, n: int = 400) -> np.ndarray:
    rng = np.random.default_rng(0)
    out = rng.normal(size=(n, 3))
    return at + radius * out / np.linalg.norm(out, axis=1, keepdims=True) * np.cbrt(rng.random((n, 1)))  # fmt: skip


def _spot(recording: Recording, spot: Spot) -> np.ndarray:
    """Where a spot of the recording is in its world."""
    if spot.gripper is not None:
        if spot.gripper not in recording.grippers:
            raise SpecError(f"a rough place names {spot.gripper}, which is no gripper of the recording")  # fmt: skip
        return np.mean(recording.grippers[spot.gripper].pinch(spot.at_s), axis=0)
    p = next((p for p in recording.pictures if p.index == spot.picture), None)
    if p is None:
        raise SpecError(f"a rough place names picture {spot.picture}, which the recording does not have")  # fmt: skip
    depth, (row, col) = recording.depth(p), spot.pixel
    near = np.zeros(0) if depth is None else depth[max(row - 3, 0) : row + 4, max(col - 3, 0) : col + 4]  # fmt: skip
    if not (near > 0).any():
        raise SpecError(f"a rough place names row {row}, column {col} of picture {spot.picture}, where no depth was measured")  # fmt: skip
    far = float(np.median(near[near > 0]))
    return rigid.put(p.cam2world, far * (np.linalg.inv(p.camera.K) @ [col, row, 1.0]))


def _first_guess(recording: Recording, thing: Thing, known: Mapping[str, np.ndarray]) -> Guess | None:  # fmt: skip
    if thing.name in known:
        return Guess(thing, known[thing.name], "an earlier round", sure=True)
    if thing.boards:
        return Guess(thing, np.concatenate([_filled(b) for b in thing.boards]), "the list")  # fmt: skip
    if isinstance(thing.rough, Spot):
        ball = _ball(_spot(recording, thing.rough), 0.36 * thing.rough.size)
        return Guess(thing, ball, "a spot of the recording", sure=True)
    return None if thing.rough is None else Guess(thing, _filled(thing.rough), "the list")  # fmt: skip


def _filled(board) -> np.ndarray:
    """Points all over a board and in it."""
    u = np.linspace(-0.5, 0.5, 7)
    grid = np.stack(np.meshgrid(u, u, u, indexing="ij"), axis=-1).reshape(-1, 3)
    return rigid.put(board.pose, grid * board.size)


def _spread(pictures: list[Picture], n: int) -> list[Picture]:
    return [pictures[i] for i in np.unique(np.linspace(0, len(pictures) - 1, n).round().astype(int))] if pictures else []  # fmt: skip


def _from_before(pictures: list[Picture], first: float, last: float, n: int) -> list[Picture]:  # fmt: skip
    """Up to ``n`` pictures from before the first of the things is touched, and where they are fewer some from before the last of those that
    are looked for is: what is touched late, or never, stands where it was all that time."""
    out = _spread([p for p in pictures if p.time_s < first], n)
    out += _spread([p for p in pictures if first <= p.time_s < last], n - len(out))
    return out or _spread(pictures, n)


def first_moment(recording: Recording) -> float:
    """When the recording begins."""
    return min([p.time_s for p in recording.pictures[:1]] + [float(g.time_s[0]) for g in recording.grippers.values()], default=0.0)  # fmt: skip


def guessed(recording: Recording, segmenter: Segmenter, things: list[Thing], given: list[Hold], known: Mapping[str, np.ndarray]) -> dict[str, Guess]:  # fmt: skip
    """Where the things are about, by what the list says and what SAM 3 finds; without those that are nowhere."""
    first = first_moment(recording)
    until: dict[str, float] = {}
    for h in given:
        # A hold nobody named may be of any of them, but for one from the first moment on: what that has is on no table.
        names = [h.thing] if h.thing else [t.name for t in things if h.from_s >= first + AT_FIRST]  # fmt: skip
        for name in names:
            until[name] = min(until.get(name, math.inf), h.from_s - 0.3)
    guesses = [g for t in things if (g := _first_guess(recording, t, known)) is not None]  # fmt: skip
    # A spot is where it is, and says nothing of how far off the places of the list are.
    spots = {t.name for t in things if isinstance(t.rough, Spot) and t.name not in known}  # fmt: skip
    before = {g.thing.name: g.middle for g in guesses if g.thing.name not in spots}
    pictures = [p for p in recording.pictures if p.camera.on is None and p.depth is not None]  # fmt: skip
    if pictures:
        if any(g.sure for g in guesses):
            guesses = guess.along_with(guesses, before)
        unplaced = [t for t in things if t.name not in before and t.name not in spots]
        words = {t.prompt for t in unplaced} | {g.thing.prompt for g in guesses if not g.sure}  # fmt: skip
        wanted = {t.name for t in unplaced} | {g.thing.name for g in guesses if not g.sure}  # fmt: skip
        ends = min(until.values(), default=math.inf), max((until.get(n, math.inf) for n in wanted), default=math.inf)  # fmt: skip
        seen = guess.sightings(recording, segmenter, words, _from_before(pictures, *ends, ASKED))  # fmt: skip
        # What the list has no place for the cameras on the grippers see from other sides.
        for name in [c.name for c in recording.cameras.values() if c.on and unplaced]:
            beside = [p for p in recording.pictures if p.camera.name == name]
            seen += guess.sightings(recording, segmenter, {t.prompt for t in unplaced}, _from_before(beside, *ends, ASKED_BESIDE))  # fmt: skip
        seen = guess.settled(seen, things)
        guesses = guess.located(guesses, seen, until)
        guesses += guess.named(unplaced, guesses, seen, until)
        # What a gripper has at the first moment is not looked for on the table.
        soon = {h.thing for h in given if h.from_s < first + AT_FIRST}
        guesses = guess.along_with(guesses, {**before, **{g.thing.name: g.middle for g in guesses if g.thing.name not in before and g.thing.name not in spots}})  # fmt: skip
        guesses = guess.felt(guesses, recording, segmenter, _from_before(pictures, *ends, ASKED_AGAIN), until, soon)  # fmt: skip
    return {g.thing.name: g for g in guesses}


def holds_of(recording: Recording, held: Mapping[str, list[Segment]]) -> list[Hold]:
    """The holds of a recording, with those that are settled as they are."""
    start = first_moment(recording)
    # What a gripper holds soon after the first moment it held then, whatever moment its pads speak.
    given = [replace(h, from_s=start) if h.from_s < start + AT_FIRST else h for h in holds.of(recording)]  # fmt: skip
    return tracks.settled(given, held)


def _at_fingers(gripper: Gripper, g: Guess, time_s: float) -> bool:
    """Whether a thing's place is where the fingers are at a moment."""
    middle = np.mean(gripper.pinch(time_s), axis=0)
    return np.linalg.norm(g.points - middle, axis=1).min() < AT_FINGERS


def first_held(recording: Recording, segmenter: Segmenter, things: list[Thing], guesses: dict[str, Guess], given: list[Hold], held: Mapping[str, list[Segment]] | None = None, dropped: Collection[str] = ()) -> tuple[dict[str, Guess], list[Hold], list[dict]]:  # fmt: skip
    """The guesses and the holds, with a name for what a gripper has at the first moment. That stands nowhere then, but the pictures
    may have found it where it was set down: it is the thing they show in its place after the hold and not before. The guess
    goes, for it is of a later time. Where they do not tell, nothing is made of the hold, or a thing might be there twice; the last value says
    so."""
    start, held = first_moment(recording), held or {}
    guesses, given, left_out = dict(guesses), list(given), []
    near = {n: (g.thing, g.points) for n, g in guesses.items()}
    named = tracks.assigned(recording.grippers, near, given, held=held)[1]
    pictures = [p for p in recording.pictures if p.camera.on is None and p.depth is not None]  # fmt: skip
    for h in named:
        name, gripper = f"held_{h.gripper}_1", recording.grippers[h.gripper]
        if h.thing is not None or h.from_s > start or h.to_s - h.from_s <= MISSED or name in dropped:  # fmt: skip
            continue
        # It is none that another gripper took from its place meanwhile, none that lies in a drawer and none that is known better.
        taken = {*held, *(k.thing for k in named if k.from_s < h.to_s)}
        free = [n for n, g in guesses.items() if g.thing.movable and g.thing.inside is None and n not in taken]  # fmt: skip
        asked = [p for over in (False, True) for p in _spread([p for p in pictures if (p.time_s >= h.to_s) == over], ASKED_FIRST)]  # fmt: skip
        seen = guess.settled(guess.sightings(recording, segmenter, {guesses[n].thing.prompt for n in free}, asked), things)  # fmt: skip
        said = {n: ([], []) for n in free}
        for p in asked:
            depth, hide, over = recording.depth(p), recording.hidden(p), p.time_s >= h.to_s  # fmt: skip
            for n in free:
                if over or not _at_fingers(gripper, guesses[n], p.time_s):
                    said[n][over].append(guess.shows(p, guesses[n], seen, depth, hide))
        rest = [n for n, (before, _) in said.items() if True not in before]
        came = [n for n in rest if False in said[n][0] and True in said[n][1]]
        if len(came) > 1:
            came = [n for n in came if _at_fingers(gripper, guesses[n], h.to_s)] or came  # fmt: skip
        nowhere = [t for t in things if t.name not in guesses and t.movable]
        maybe = came or [n for n in rest if _at_fingers(gripper, guesses[n], h.to_s) and len(nowhere) != 1]  # fmt: skip
        if len(came) == 1:
            given = [replace(k, thing=came[0]) if (k.gripper, k.from_s) == (h.gripper, h.from_s) else k for k in given]  # fmt: skip
            del guesses[came[0]]
        elif maybe:
            left_out.append({"name": name, "why": f"{h.gripper} has it from the first moment on, and the pictures do not tell whether it is {' or '.join(maybe)}"})  # fmt: skip
    return guesses, given, left_out


def handled(recording: Recording, things: list[Thing], guesses: dict[str, Guess], given: list[Hold], held: Mapping[str, list[Segment]] | None = None, dropped: Collection[str] = ()) -> tuple[list[Thing], dict[str, Guess], list[Hold], dict[str, Way], list[str]]:  # fmt: skip
    """What each hold is of. Also the things and the guesses with those that only a gripper has shown, and their names. Of those
    the ``dropped`` are not made: their holds are of nothing."""
    start = first_moment(recording)
    things, guesses, missed = list(things), dict(guesses), []
    numbers, nothing = {n: count(1) for n in recording.grippers}, set()
    for _ in range(len(given) + 1):
        near = {n: (g.thing, g.points) for n, g in guesses.items()}
        ways, named = tracks.assigned(recording.grippers, near, given, held=held)
        alone = next((h for h in named if h.thing not in guesses and h.to_s - h.from_s > MISSED and (h.gripper, h.from_s) not in nothing), None)  # fmt: skip
        if alone is None or len(things) >= MAX_THINGS:
            break
        # Of the list's own things only one that was found nowhere can be what this is.
        nowhere = [t for t in things if t.name not in guesses and t.movable and alone.thing in (None, t.name)]  # fmt: skip
        if len(nowhere) == 1:
            thing = nowhere[0]
        else:
            # Some may be there from an earlier round.
            have = {t.name for t in things}
            names = (f"held_{alone.gripper}_{n}" for n in numbers[alone.gripper])
            thing = Thing(next(n for n in names if n not in have), "object")
            if thing.name in dropped:
                nothing.add((alone.gripper, alone.from_s))
                continue
            things.append(thing)
            missed.append(thing.name)
        middle = np.mean(recording.grippers[alone.gripper].pinch(alone.from_s), axis=0)
        guesses[thing.name] = Guess(thing, _ball(middle, MISSED_RADIUS), "a gripper")
        given = [replace(h, thing=thing.name) if (h.gripper, h.from_s) == (alone.gripper, alone.from_s) else h for h in given]  # fmt: skip
    for name, way in ways.items():
        # The fingers have it: there it is.
        if way.grasps and way.grasps[0].from_s <= start and guesses[name].thing.movable:  # fmt: skip
            ends = recording.grippers[way.grasps[0].gripper].pinch(start)
            guesses[name] = _between_the_fingers(guesses[name], *ends)
    return things, guesses, named, ways, missed


def _between_the_fingers(g: Guess, a: np.ndarray, b: np.ndarray) -> Guess:
    """The guess, brought to the line the fingers close on when it is more than 6 mm off it."""
    line = a + np.linspace(0, 1, 9)[:, None] * (b - a)
    off = np.linalg.norm(line[:, None] - g.points[None], axis=2)
    i, j = np.unravel_index(off.argmin(), off.shape)
    if off[i, j] <= 0.006:
        return g
    return g.by_a_shift((line[i] - g.points[j]) * (1 + 0.004 / off[i, j]))


# ---------------------------------------------------------------------------
# The pictures


def sharpness(rgb: np.ndarray) -> float:
    """How sharp a picture is about its middle."""
    h, w = rgb.shape[:2]
    grey = rgb[h // 6 : h - h // 6, 3 * w // 16 : w - 3 * w // 16] @ (0.299, 0.587, 0.114)  # fmt: skip
    return float(ndimage.laplace(grey).var())


class Sharp:
    """The sharpness of a recording's pictures, each read once."""

    def __init__(self, recording: Recording):
        self.recording, self.of = recording, {}

    def __call__(self, p: Picture) -> float:
        if p.index not in self.of:
            self.of[p.index] = sharpness(self.recording.image(p))
        return self.of[p.index]

    def best(self, pictures: list[Picture], n: int) -> list[Picture]:
        """The sharpest of each of ``n`` stretches."""
        if len(pictures) <= n:
            return pictures
        ends = np.linspace(0, len(pictures), n + 1).round().astype(int)
        return [max(pictures[a:b], key=self) for a, b in zip(ends, ends[1:]) if b > a]


def picked(recording: Recording, sharp: Sharp, things: list[Thing], ways: Mapping[str, Way]) -> list[Picture]:  # fmt: skip
    """The pictures that are to get outlines, by time."""
    first = min((g.from_s for w in ways.values() for g in w.grasps), default=math.inf)
    groups = {None: [], **{c.name: [] for c in recording.cameras.values() if c.on}}
    for p in recording.pictures:
        groups[p.camera.name if p.camera.on else None].append(p)
    out = []
    for camera, rows in groups.items():
        n = FREE_PICTURES if camera is None else OWN_PICTURES
        out += sharp.best([p for p in rows if p.time_s < first], n)
        out += sharp.best([p for p in rows if p.time_s >= first], n // 2)
    for thing in things:
        way = ways.get(thing.name, Way())
        if thing.movable:
            longest = sorted(way.grasps, key=lambda g: g.from_s - g.to_s)[:4]
            for g, (free, own, other) in zip(longest, (IN_HOLDS[0], *[IN_HOLDS[1]] * 3)):  # fmt: skip
                for camera, rows in groups.items():
                    on = None if camera is None else recording.cameras[camera].on
                    inside = [p for p in rows if g.from_s + SETTLED[0] <= p.time_s <= g.to_s - SETTLED[1]]  # fmt: skip
                    out += sharp.best(inside, free if on is None else own if on == g.gripper else other)  # fmt: skip
        elif thing.kind == "slide" and any(t.inside == thing.name for t in things):
            for camera, rows in groups.items():
                inside = [p for p in rows if np.linalg.norm(way.gone(recording.grippers, p.time_s)[:3, 3]) > OPEN]  # fmt: skip
                out += sharp.best(inside, WHILE_OPEN[camera is not None])
    return sorted({p.index: p for p in out}.values(), key=lambda p: (p.time_s, p.index))


# ---------------------------------------------------------------------------
# Whose each pixel is


class Outliner:
    """Gives the pixels of a picture to the things."""

    def __init__(self, recording: Recording, segmenter: Segmenter, things: list[Thing], guesses: Mapping[str, Guess], ways: Mapping[str, Way], missed: Iterable[str] = ()):  # fmt: skip
        self.recording, self.segmenter = recording, segmenter
        self.things = {t.name: t for t in things if t.name in guesses}
        self.points = {n: guesses[n].points for n in self.things}
        self.ways, self.missed = ways, set(missed)
        self.number = {t.name: n for n, t in enumerate(things, 1)}
        #: The words that have found something.
        self.known: set[str] = set()

    def phase(self, name: str, p: Picture) -> int | None:
        return phase(self.ways[name], self.things[name], p.time_s)

    def seen_by(self, name: str, p: Picture) -> Picture:
        return as_seen_by(self.ways[name], self.recording, p)

    def label(self, p: Picture) -> np.ndarray:
        """The number of the thing each pixel shows, 0 for none and ``votes.HAND`` for a person or a gripper."""
        rgb, depth = self.recording.image(p), self.recording.depth(p)
        least = max(LEAST * (p.camera.size[0] / WIDE) ** 2, 4)
        eyes = {n: self.seen_by(n, p) for n in self.things if self.phase(n, p) is not None}  # fmt: skip
        held = {n for n in eyes if self.phase(n, p)}
        rough = {n: guess.silhouette(self.points[n], q) for n, q in eyes.items()}
        far = {n: float(np.median(rigid.put(rigid.inverse(q.cam2world), self.points[n])[:, 2])) for n, q in eyes.items()}  # fmt: skip
        found = {w: self.segmenter.named(rgb, w, 0.35) for w in sorted({self.things[n].prompt for n in eyes})}  # fmt: skip
        self.known |= {words for words, got in found.items() if got}
        gripper = self.recording.hidden(p)
        hide = gripper | self._hands(rgb)
        fingers = Fingers(self.recording, p, gripper if gripper.any() else hide)

        out = np.zeros(p.camera.size[::-1], np.uint8)
        given: set[str] = set()

        def nothing(name: str, mask: np.ndarray) -> bool:
            return not self.things[name].clear and fingers.empty(mask)

        def give(name: str, mask: np.ndarray) -> None:
            out[mask & (out == 0)] = self.number[name]
            given.add(name)

        # What the list had missed is in front of all the rest, and has no name to ask for.
        for name in [n for n in eyes if n in held and n in self.missed]:
            mask = self._between_the_pads(p, rgb, gripper, name, least, nothing)
            if mask is not None:
                give(name, mask)
        named = [n for n in eyes if n not in self.missed and rough[n].sum() >= least]
        offers = []
        for name in named:
            for mask, score in found[self.things[name].prompt]:
                worth = _worth(mask, score, rough[name], bool(self.things[name].boards), depth, far[name], least)  # fmt: skip
                if worth is not None and not nothing(name, mask):
                    offers.append((worth, name, mask))
        # Two like things side by side come back as one outline: where the best one fits badly a pixel is asked as well.
        for name in named:
            best = max((w for w, n, _ in offers if n == name), default=0.0)
            if 0 < best < 0.75:
                offers += [(worth, name, mask) for worth, mask in self._at_the_middle(rgb, rough[name], hide, name in held, 0.5) if not nothing(name, mask)]  # fmt: skip
        for _, name, mask in sorted(offers, key=lambda x: -x[0]):
            if name in given:
                continue
            free = mask & (out == 0)
            if free.sum() < 0.3 * mask.sum():
                continue
            # An outline over two things, one of them known already: the rest of it, if that is where this thing should be.
            on = (free & rough[name]).sum()
            if free.sum() < 0.75 * mask.sum() and (on < 0.5 * free.sum() or on < 0.35 * rough[name].sum()):  # fmt: skip
                continue
            give(name, mask)
        for name in named:
            if name in held and name not in given:
                mask = self._between_the_pads(p, rgb, gripper, name, least, nothing)
                mask = None if mask is None else mask & (out == 0)
                if mask is not None and least <= mask.sum() and 0.15 < mask.sum() / rough[name].sum() < 5:  # fmt: skip
                    give(name, mask)
        for name in named:
            if name in given:
                continue
            got = [(worth, mask) for worth, mask in self._at_the_middle(rgb, rough[name], hide, name in held, 0.45) if not nothing(name, mask)]  # fmt: skip
            if got:
                mask = max(got, key=lambda x: x[0])[1]
                if (mask & (out > 0)).sum() < 0.3 * mask.sum():
                    give(name, mask)
        out[hide & (out == 0)] = HAND
        return out

    def _hands(self, rgb: np.ndarray) -> np.ndarray:
        out = np.zeros(rgb.shape[:2], bool)
        for words in HANDS:
            for mask, _ in self.segmenter.named(rgb, words, 0.4):
                if mask.mean() < 0.6:
                    out |= mask
        return out

    def _at_the_middle(self, rgb: np.ndarray, rough: np.ndarray, hide: np.ndarray, held: bool, least: float) -> list[tuple[float, np.ndarray]]:  # fmt: skip
        """What the pixel in the middle of where a thing should be is part of, and how well each fits there."""
        rows, cols = np.nonzero(rough)
        row, col = int(np.median(rows)), int(np.median(cols))
        if not held and (hide[row, col] or (hide & rough).sum() > 0.5 * rough.sum()):
            return []
        out = []
        for mask, score in self.segmenter.at(rgb, row, col, 0.30):
            over = (mask & rough).sum() / max((mask | rough).sum(), 1)
            if over > least:
                # The answers are the thing and the group it lies in, and its place is known too roughly to tell them apart by that alone.
                # SAM 3 is surer of the one that is a thing.
                out.append((float(over) + SURE * (score - 0.8), mask))
        return out

    def _between_the_pads(self, p: Picture, rgb: np.ndarray, gripper: np.ndarray, name: str, least: float, nothing: Callable[[str, np.ndarray], bool]) -> np.ndarray | None:  # fmt: skip
        """The outline of what is between the fingers of the gripper that has a thing, and not that gripper's own."""
        grasp = self.ways[name].grasps[self.phase(name, p) - 1]
        a, b = self.recording.grippers[grasp.gripper].pinch(p.time_s)
        line = a + np.array([0.5, 0.25, 0.75])[:, None] * (b - a)
        at = render.in_pixels(rigid.put(rigid.inverse(p.cam2world), line), p.camera.K)
        (w, h), best = p.camera.size, None
        if (at[:, 2] < 0.04).any():
            return None
        metres = float(np.median(at[:, 2])) / p.camera.K[0, 0]
        for col, row, _ in at:
            if not (4 < col < w - 4 and 4 < row < h - 4):
                continue
            for mask, score in self.segmenter.at(rgb, int(row), int(col), 0.4):
                rows, cols = np.nonzero(mask)
                own = (mask & gripper).sum() / max(len(rows), 1)
                wide = max(np.ptp(rows), np.ptp(cols)) * metres if len(rows) else 0.0
                if len(rows) < least or len(rows) * metres**2 < 6e-5 or wide > 0.35 or own > 0.45 or mask.mean() > 0.3 or nothing(name, mask):  # fmt: skip
                    continue
                if best is None or score * (1 - own) > best[0]:
                    best = score * (1 - own), mask & ~gripper
        return best and best[1]


def _worth(mask: np.ndarray, score: float, rough: np.ndarray, boards: bool, depth: np.ndarray | None, far: float, least: float) -> float | None:  # fmt: skip
    """How well an outline fits where a thing should be; None when it does not."""
    count = int(mask.sum())
    if count < least or mask.mean() > 0.45:
        return None
    near = grown(rough, 4)
    both = int((near & mask).sum())
    over = both / max(int((near | mask).sum()), 1)
    if over < 0.12 and not (both > 0.7 * count and count > 0.15 * rough.sum()):
        return None
    # The front of a drawer, not the whole desk.
    if boards and over < 0.4:
        return None
    off = 0.0
    if depth is not None:
        z = depth[mask & (depth > guess.NEAR)]
        off = abs(float(np.median(z)) / far - 1) if len(z) > least / 2 else 0.05
    return None if off > 0.25 else over + 0.15 * score - off


def found(recording: Recording, segmenter: Segmenter, things: list[Thing], known: Mapping[str, np.ndarray] | None = None, held: Mapping[str, list[Segment]] | None = None, dropped: Collection[str] = ()) -> Outlines:  # fmt: skip
    """The outlines of the things of a list. ``known`` are points on those an earlier round has made and placed, in the recording's
    world: their own shape tells them from their like beside them better than a rough one. ``held`` is what is known of who has a thing when,
    and ``dropped`` names what is not to be made of a gripper's holds."""
    given = holds_of(recording, held or {})
    guesses = guessed(recording, segmenter, things, given, known or {})
    guesses, given, left_out = first_held(recording, segmenter, things, guesses, given, held, dropped)  # fmt: skip
    dropped = {*dropped, *(x["name"] for x in left_out)}
    things, guesses, named, ways, missed = handled(recording, things, guesses, given, held, dropped)  # fmt: skip
    outliner = Outliner(recording, segmenter, things, guesses, ways, missed)
    sharp = Sharp(recording)
    labels = Labels(tuple(t.name for t in things))
    for p in picked(recording, sharp, things, ways):
        labels.of[p.index] = outliner.label(p)
    shown = {n for n in guesses if any((of == labels.number(n)).any() for of in labels.of.values())}  # fmt: skip
    lost = [t.name for t in things if t.name not in shown and not t.boards]
    unknown = sorted({t.prompt for t in things if t.name in guesses and t.name not in missed} - outliner.known)  # fmt: skip
    return Outlines(labels, things, guesses, named, ways, lost, missed, unknown, left_out)  # fmt: skip
