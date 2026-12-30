"""What every thing did in the recording (``infra/real2sim``): where it was in each picture, and in whose hand.

``track.json`` says it in words,

    {"things": {"mug": {"segments": [{"mode": "rest", "from_s": 0.0, "to_s": 2.1, "agreement": null},
                                     {"mode": "right", "from_s": 2.1, "to_s": 5.4, "agreement": null}]}},
     "holds": {"right": [{"from_s": 2.1, "to_s": 5.4, "object": "mug", "role": "carries"}]},
     "t0_s": 0.0, "end_s": 6.0}

where a ``mode`` is ``rest`` or the gripper a thing goes with (``rides`` names the thing that takes it along there: the drawer it lies in),
``turned`` is the time ``[from, to]`` in which a thing was tipped over where it lay to come to rest as the segment has it, and a ``role`` is what a
gripper does with what is in it: it ``carries`` it, has it ``with the other``, ``holds it still``, or has
``something else`` than the things. ``track.npz`` has the numbers: ``names``, ``pictures`` and their times ``t``, and for each
thing and picture its ``mode`` (0 for rest, else the gripper by its place among ``holds``), the rigid motion since the
first moment in the recording's world (``moves``), and how well its outline there agrees with the picture's (``agreement``, NaN where nobody looked).

:func:`by_holds` goes by the grippers alone: a thing rests unless a hold says that a gripper has it, and then it goes with that.
Following a thing by its outlines as well would tell when a hold was of something else and what a thing did after it was let
go. It has the same outcome and can take the place of this.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, replace

import numpy as np

from pi_embodied_services.scenes.real2sim import rigid
from pi_embodied_services.scenes.real2sim.capture import Gripper, Hold, Recording
from pi_embodied_services.scenes.real2sim.holds import SHORTEST
from pi_embodied_services.scenes.real2sim.things import Joint, Thing

#: How near a thing has to come to the line the fingers close on to be what they hold, by its kind (m); and how long after
#: they have closed that is looked at (s).
REACH = {"free": 0.045, "sheet": 0.045, "hinge": 0.075, "slide": 0.075, "fixed": 0.045}
LOOK_AFTER = 0.2
#: A cloth changes its shape as it goes.
CLOTH_REACH = 0.14
REST = "rest"
CARRIES, WITH_THE_OTHER, HOLDS_STILL, SOMETHING_ELSE = "carries", "with the other", "holds it still", "something else"  # fmt: skip


@dataclass(frozen=True)
class Grasp:
    """A time in which a thing went with a gripper."""

    gripper: str
    from_s: float
    to_s: float
    #: The gripper's base when it took the thing, as seen from the thing: the scene moved back so that the thing is where it
    #: was at first.
    base: np.ndarray


@dataclass(frozen=True)
class Way:
    """How a thing goes by the grippers: with the one that has it, as far as its joint lets it, and nowhere else."""

    #: By the time they begin; no two at once.
    grasps: tuple[Grasp, ...] = ()
    #: The joint it moves on, in the scene.
    joint: Joint | None = None
    #: The way of the door or the drawer that takes it along until it is first taken itself.
    within: Way | None = None

    def gone(self, grippers: Mapping[str, Gripper], time_s: float) -> np.ndarray:
        """The rigid motion since the first moment."""
        last = next((g for g in reversed(self.grasps) if g.from_s <= time_s), None)
        if last is None:
            return np.eye(4) if self.within is None else self.within.gone(grippers, time_s)  # fmt: skip
        gripper, at = grippers[last.gripper], min(time_s, last.to_s)
        if self.joint is None:
            return gripper.at(at) @ rigid.inverse(last.base)
        pinch = gripper.pads.faces(float(gripper.width_at(at)))[:, :3, 3].mean(axis=0)
        return opened(self.joint, rigid.put(last.base, pinch), rigid.put(gripper.at(at), pinch))  # fmt: skip

    def taken(self, gripper: Gripper, from_s: float, to_s: float, grippers: Mapping[str, Gripper]) -> Way:  # fmt: skip
        """The way with one more grasp after the others."""
        base = rigid.inverse(self.gone(grippers, from_s)) @ gripper.at(from_s)
        grasp = Grasp(gripper.name, from_s, to_s, base)
        return Way((*self.grasps, grasp), self.joint, self.within)

    def moved(self, frame: np.ndarray) -> Way:
        """The same way in another world."""
        grasps = tuple(replace(g, base=frame @ g.base) for g in self.grasps)
        joint = self.joint and self.joint.moved(frame)
        return Way(grasps, joint, self.within and self.within.moved(frame))

    def off_by(self, moves: Mapping[int, np.ndarray]) -> Way:
        """The way of a thing that sat a little otherwise in some of its grasps, counted from 1: there by a motion of the thing
        where it was at first."""
        grasps = tuple(replace(g, base=rigid.inverse(moves[n]) @ g.base) if n in moves else g for n, g in enumerate(self.grasps, 1))  # fmt: skip
        return replace(self, grasps=grasps)


def opened(joint: Joint, first: np.ndarray, now: np.ndarray) -> np.ndarray:
    """The motion on a joint, from where it is at first, that brings a point nearest to where it is now."""
    if joint.kind == "slide":
        by = float((now - first) @ joint.axis)
        return rigid.motion(shift=joint.axis * np.clip(by, *joint.range))
    a, b = (x - joint.origin - joint.axis * ((x - joint.origin) @ joint.axis) for x in (first, now))  # fmt: skip
    by = math.atan2(float(np.cross(a, b) @ joint.axis), float(a @ b))
    return rigid.about(joint.origin, joint.axis * np.clip(by, *joint.range))


@dataclass(frozen=True)
class Segment:
    #: :data:`REST`, or the gripper it goes with.
    mode: str
    from_s: float
    to_s: float
    #: How well its outline agrees with the pictures' in this time; None where nobody looked.
    agreement: float | None = None
    #: The thing that takes it along.
    rides: str | None = None
    #: From when to when it was tipped over, or turned round, to rest like this, without being carried off.
    turned: tuple[float, float] | None = None


@dataclass(frozen=True)
class Held:
    """What a gripper had in it for a time."""

    from_s: float
    to_s: float
    object: str | None
    role: str


@dataclass(frozen=True)
class Track:
    things: dict[str, list[Segment]]
    holds: dict[str, list[Held]]
    #: The first and the last moment of the recording.
    span: tuple[float, float]
    #: The pictures by their index in the recording, and their times.
    pictures: np.ndarray
    time_s: np.ndarray
    #: For each thing, in their order, and each picture.
    moves: np.ndarray
    agreement: np.ndarray

    def gone(self, name: str) -> dict[int, np.ndarray]:
        """How far a thing has gone since the first moment, by the pictures' indices."""
        return dict(zip(self.pictures.tolist(), self.moves[list(self.things).index(name)]))  # fmt: skip

    def moved(self, frame: np.ndarray) -> Track:
        """The same motions as another world has them, which ``frame`` is from this one."""
        return replace(self, moves=frame @ self.moves @ rigid.inverse(frame))

    def carried(self, name: str, time_s: float) -> bool:
        """Whether a gripper has the thing at a time."""
        return any(s.mode != REST and s.from_s <= time_s <= s.to_s for s in self.things[name])  # fmt: skip

    def text(self) -> dict:
        """What ``track.json`` holds."""

        def plain(rows) -> list[dict]:
            return [{k: v for k, v in asdict(r).items() if v is not None or k in ("agreement", "object")} for r in rows]  # fmt: skip

        return {
            "things": {n: {"segments": plain(rows)} for n, rows in self.things.items()},
            "holds": {n: plain(rows) for n, rows in self.holds.items()},
            "t0_s": self.span[0],
            "end_s": self.span[1],
        }

    def arrays(self) -> dict[str, np.ndarray]:
        """What ``track.npz`` holds."""
        mode = np.zeros(self.agreement.shape, np.int64)
        for i, rows in enumerate(self.things.values()):
            for s in rows:
                if s.mode != REST:
                    inside = (self.time_s >= s.from_s) & (self.time_s <= s.to_s)
                    mode[i, inside] = 1 + list(self.holds).index(s.mode)
        return {
            "names": np.array(list(self.things), dtype=np.str_),
            "pictures": self.pictures,
            "t": self.time_s,
            "mode": mode,
            "moves": self.moves,
            "agreement": self.agreement,
        }

    @classmethod
    def read(cls, text: dict, arrays: Mapping[str, np.ndarray]) -> Track:
        """One of what :meth:`text` and :meth:`arrays` gave."""

        def segment(s: dict) -> Segment:
            return Segment(**{**s, "turned": tuple(s["turned"]) if s.get("turned") else None})  # fmt: skip

        things = {n: [segment(s) for s in t["segments"]] for n, t in text["things"].items()}  # fmt: skip
        if list(things) != arrays["names"].tolist():
            raise ValueError("track.json and track.npz are not of one run")
        holds = {n: [Held(**h) for h in rows] for n, rows in text["holds"].items()}
        return cls(things, holds, (text["t0_s"], text["end_s"]), arrays["pictures"], arrays["t"], arrays["moves"], arrays["agreement"])  # fmt: skip


def _off_line(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """How near the points come to the line between two others."""
    along = b - a
    share = np.clip((points - a) @ along / max(float(along @ along), 1e-12), 0, 1)
    return float(np.linalg.norm(points - a - share[:, None] * along, axis=1).min())


def _apart(
    from_s: float, to_s: float, rows: Iterable[Segment]
) -> list[tuple[float, float]]:
    """What is left of a time outside of some others, without what is too short to be a hold."""
    out, at = [], from_s
    for s in sorted(rows, key=lambda s: s.from_s):
        if s.to_s > at and s.from_s < to_s:
            out.append((at, s.from_s))
            at = s.to_s
    return [(a, b) for a, b in [*out, (at, to_s)] if b - a >= SHORTEST]


def settled(holds: Iterable[Hold], held: Mapping[str, list[Segment]]) -> list[Hold]:
    """The holds with those that ``held`` says of a thing in place of what was found of the same gripper at those times."""
    said = [(name, s) for name, rows in held.items() for s in rows if s.mode != REST]
    out = [Hold(s.mode, s.from_s, s.to_s, name) for name, s in said]
    for h in holds:
        mine = [s for _, s in said if s.mode == h.gripper]
        out += [replace(h, from_s=a, to_s=b) for a, b in _apart(h.from_s, h.to_s, mine)] if mine else [h]  # fmt: skip
    return sorted(out, key=lambda h: (h.from_s, h.gripper))


def assigned(grippers: Mapping[str, Gripper], things: Mapping[str, tuple[Thing, np.ndarray]], holds: Iterable[Hold], joints: Mapping[str, Joint] | None = None, held: Mapping[str, list[Segment]] | None = None) -> tuple[dict[str, Way], list[Hold]]:  # fmt: skip
    """What each hold is of, and how the things go by that. ``things`` are points on each where it is at first, ``joints``
    those of doors and drawers in the same scene (their own, when left out). A hold that names nothing is of what is nearest to the line its fingers close
    on, where that is near enough. A thing two grippers have goes with the first of them until that lets go. ``held`` is what is known of who
    has a thing when; at those times it goes by that alone."""
    held = held or {}
    joints = {n: t.joint for n, (t, _) in things.items()} if joints is None else joints
    ways = {n: Way(joint=joints.get(n)) for n in things}

    def way_of(name: str) -> Way:
        inside = things[name][0].inside
        return replace(ways[name], within=ways[inside]) if inside in ways else ways[name]  # fmt: skip

    named, order = [], lambda x: (x[0].from_s, x[0].gripper)
    waiting = sorted(((h, True) for h in holds), key=order)
    while waiting:
        h, whole = waiting.pop(0)
        gripper = grippers[h.gripper]
        if h.thing is None:
            at = min(h.from_s + LOOK_AFTER, (h.from_s + h.to_s) / 2)
            ends = gripper.pinch(at)
            best = None
            for name, (thing, points) in things.items():
                if any(s.mode == REST and s.from_s <= at <= s.to_s for s in held.get(name, ())):  # fmt: skip
                    continue
                off = _off_line(rigid.put(way_of(name).gone(grippers, at), points), *ends)  # fmt: skip
                reach = CLOTH_REACH if thing.material == "cloth" else REACH[thing.kind]
                if off < reach and (best is None or off < best[0]):
                    best = off, name
            h = replace(h, thing=best and best[1])
        if whole:
            named.append(h)
        told = held.get(h.thing, ())
        if whole and told and Segment(h.gripper, h.from_s, h.to_s) not in told:
            # What is left of it beside the times that are settled, each in its turn.
            left = [(replace(h, from_s=a, to_s=b), False) for a, b in _apart(h.from_s, h.to_s, told)]  # fmt: skip
            waiting = sorted([*waiting, *left], key=order)
        elif h.thing in things:
            way = way_of(h.thing)
            start = max([h.from_s, *(g.to_s for g in way.grasps)])
            if start < h.to_s:
                ways[h.thing] = way.taken(gripper, start, h.to_s, grippers)
    return {n: way_of(n) for n in things}, named


def _segments(way: Way, inside: str | None, first: float, last: float) -> list[Segment]:
    """The times of a thing that rests unless a gripper has it, or has the door or the drawer it is ``inside`` of."""
    taken = way.grasps[0].from_s if way.grasps else last
    had = [Segment(g.gripper, g.from_s, min(g.to_s, taken), rides=inside) for g in (way.within.grasps if way.within else ()) if g.from_s < taken]  # fmt: skip
    had += [Segment(g.gripper, g.from_s, g.to_s) for g in way.grasps]
    rows, at = [], first
    for s in had:
        if s.from_s > at:
            rows.append(Segment(REST, at, s.from_s))
        rows.append(s)
        at = s.to_s
    if at < last or not rows:
        rows.append(Segment(REST, at, last))
    return rows


def by_holds(recording: Recording, ways: Mapping[str, Way], holds: Iterable[Hold], inside: Mapping[str, str | None] | None = None) -> Track:  # fmt: skip
    """The track of things that rest unless a gripper has them. ``holds`` name what was held where that is known, and ``inside``
    the door or the drawer a thing is in at first."""
    times = np.array([p.time_s for p in recording.pictures])
    clock = np.concatenate([times, *(g.time_s for g in recording.grippers.values())])
    first, last = float(clock.min()), float(clock.max())
    things = {n: _segments(way, (inside or {}).get(n), first, last) for n, way in ways.items()}  # fmt: skip
    had: dict[str, list[Held]] = {name: [] for name in recording.grippers}
    for h in sorted(holds, key=lambda h: h.from_s):
        rows, at = had[h.gripper], h.from_s
        way = ways.get(h.thing)

        def beside(a: float, b: float) -> Held:
            """What the gripper does in a time in which the thing does not go with it."""
            other = way and any(g.gripper != h.gripper and g.from_s < b and g.to_s > a for g in way.grasps)  # fmt: skip
            return Held(a, b, h.thing, WITH_THE_OTHER) if other else Held(a, b, None, SOMETHING_ELSE)  # fmt: skip

        for g in way.grasps if way else ():
            a, b = max(g.from_s, h.from_s), min(g.to_s, h.to_s)
            if g.gripper != h.gripper or b <= a:
                continue
            if a > at:
                rows.append(beside(at, a))
            rows.append(Held(a, b, h.thing, CARRIES))
            at = b
        if at < h.to_s:
            rows.append(beside(at, h.to_s))
    index = np.array([p.index for p in recording.pictures])
    moves = np.array([[w.gone(recording.grippers, t) for t in times] for w in ways.values()])  # fmt: skip
    moves = moves.reshape(len(ways), len(times), 4, 4)
    return Track(things, had, (first, last), index, times, moves, np.full(moves.shape[:2], np.nan))  # fmt: skip
