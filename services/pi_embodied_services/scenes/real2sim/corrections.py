"""What somebody who has looked at the recording knows better than the list of things and the stages (``infra/real2sim``): said once,
beside the list, and held to by every run.

    {
      "format": 1,
      "drop": ["receipt"],
      "add": [{"name": "stick", "prompt": "glue stick", "rough": {"gripper": "right", "at_s": 3.2, "size": 0.09}}],
      "names": {"mug": "mug|white cup"},
      "held": {"mug": [{"mode": "right", "from_s": 2.1, "to_s": 5.4}, {"mode": "rest", "from_s": 5.4, "to_s": 7.0}]},
      "first": {"mug": {"turn": [90, 0, 0], "shift": [0, 0, 0.01]}},
      "lids": [{"cap": "cap", "on": "bottle", "by": "right", "off_s": 4.2}]
    }

Everything but the format may be left out.

- ``drop`` names things that are not to be made, of the list or of those that only a gripper showed (``held_left_1``), and ``add`` has more of
  them, as the list would have them.
- ``names`` are the words SAM 3 is asked for in place of the list's.
- ``held`` says who has a thing when, by the recording's clock: a gripper, or none of them (``rest``). At those times nothing else
  is asked; at all others it goes by the holds as they were found.
- ``first`` turns a thing about its own middle (degrees, a rotation vector) and shifts it (m) before it is fitted, where its shape came
  the wrong way round or was seen only after it had been tipped over.
- ``lids`` are the screw caps that come off: the ``cap`` is a part of what it is ``on`` until the gripper it is turned ``by`` has it off, or
  to the end when ``off_s`` is null. They are read and nothing makes them yet: a run that is given one is refused.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from pi_embodied_services.scenes import spec as base
from pi_embodied_services.scenes.real2sim import things as listed
from pi_embodied_services.scenes.real2sim.capture import SECONDS, Recording, within
from pi_embodied_services.scenes.real2sim.things import MAX_THINGS, Thing
from pi_embodied_services.scenes.real2sim.track import REST, Segment
from pi_embodied_services.scenes.spec import SpecError

FORMAT = 1
#: What ``outlines.py`` calls the n-th thing that only a gripper showed.
BY_A_GRIPPER = re.compile(r"held_.+_[1-9][0-9]*")
CORRECTIONS_BYTES = 1 << 18
MAX_ROWS = 200


@dataclass(frozen=True)
class Lid:
    """A cap on a thing."""

    cap: str
    on: str
    #: The gripper that turns it, and when it is off; None when it stays on.
    by: str
    off_s: float | None


@dataclass(frozen=True)
class Corrections:
    drop: tuple[str, ...] = ()
    add: tuple[Thing, ...] = ()
    names: Mapping[str, str] = field(default_factory=dict)
    held: Mapping[str, list[Segment]] = field(default_factory=dict)
    first: Mapping[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    lids: tuple[Lid, ...] = ()

    @property
    def dropped(self) -> frozenset[str]:
        """The names of ``drop`` that a gripper's holds would get."""
        return frozenset(n for n in self.drop if BY_A_GRIPPER.fullmatch(n))

    def during(self, span: tuple[float, float]) -> Corrections:
        """The same with the times of ``held`` cut to those of the recording."""
        held = {}
        for name, rows in self.held.items():
            times = [within(span, s.from_s, s.to_s, f"corrections.held.{name}[{i}]") for i, s in enumerate(rows)]  # fmt: skip
            held[name] = [replace(s, from_s=a, to_s=b) for s, (a, b) in zip(rows, times)]  # fmt: skip
        return replace(self, held=held)

    def of(self, things: list[Thing], recording: Recording) -> list[Thing]:
        """The things of a list with what is known better of them; SpecError where the corrections are not of this list or recording."""
        _known("drop", self.drop, {t.name for t in things} | self.dropped)
        out = [t for t in things if t.name not in self.drop] + list(self.add)
        have = {t.name for t in out}
        for key, said in (("names", self.names), ("held", self.held), ("first", self.first)):  # fmt: skip
            _known(key, said, have)
        for name, rows in self.held.items():
            for s in rows:
                if s.mode != REST and s.mode not in recording.grippers:
                    raise SpecError(f"corrections.held.{name}: {s.mode} is none of the recording's grippers")  # fmt: skip
        if self.lids:
            raise SpecError("corrections.lids: a cap is not taken off its bottle yet; leave them out")  # fmt: skip
        return listed.checked([replace(t, prompt=self.names.get(t.name, t.prompt), first=self.first.get(t.name)) for t in out])  # fmt: skip


def _known(key: str, names, have: set[str]) -> None:
    for name in names:
        if name not in have:
            raise SpecError(f"corrections.{key} has {name}, which is none of the things")  # fmt: skip


def _rows(value, at: str) -> list:
    if not isinstance(value, list) or len(value) > MAX_ROWS:
        raise SpecError(f"{at} must be a list of at most {MAX_ROWS}")
    return value


def _by_name(value, at: str) -> dict:
    if not isinstance(value, dict) or len(value) > MAX_THINGS:
        raise SpecError(f"{at} must be an object of at most {MAX_THINGS} things")
    return {base._name(k, f"a name in {at}"): v for k, v in value.items()}


def _seconds(value, at: str) -> float:
    return base._number(value, at, -SECONDS, SECONDS)


def _segments(value, at: str) -> list[Segment]:
    out = []
    for i, row in enumerate(_rows(value, at)):
        here = f"{at}[{i}]"
        base._object(row, here, ("mode", "from_s", "to_s"), ())
        a, b = (_seconds(row[k], f"{here}.{k}") for k in ("from_s", "to_s"))
        if b <= a:
            raise SpecError(f"{here} ends before it begins")
        out.append(Segment(base._name(row["mode"], f"{here}.mode"), a, b))
    out.sort(key=lambda s: s.from_s)
    if any(b.from_s < a.to_s for a, b in zip(out, out[1:])):
        raise SpecError(f"{at} has the thing in two places at once")
    return out


def _stood(value, at: str) -> tuple[np.ndarray, np.ndarray]:
    base._object(value, at, (), ("turn", "shift"))
    turn = base._vector(value.get("turn", [0, 0, 0]), f"{at}.turn", 3, -360, 360)
    shift = base._vector(value.get("shift", [0, 0, 0]), f"{at}.shift", 3, -10, 10)
    return np.array(turn) * math.pi / 180, np.array(shift)


def _lid(value, at: str) -> Lid:
    base._object(value, at, ("cap", "on", "by", "off_s"), ())
    cap, on, by = (base._name(value[k], f"{at}.{k}") for k in ("cap", "on", "by"))
    off = value["off_s"]
    return Lid(cap, on, by, None if off is None else _seconds(off, f"{at}.off_s"))


def parse(raw: str | bytes) -> Corrections:
    """The corrections of a file's text; SpecError when it is refused."""
    keys = ("drop", "add", "names", "held", "first", "lids")
    value = base._object(base.parse(raw, CORRECTIONS_BYTES), "the corrections", ("format",), keys)  # fmt: skip
    if type(value["format"]) is not int or value["format"] != FORMAT:
        raise SpecError(f"format must be {FORMAT}")
    many = {k: _rows(value.get(k, []), f"corrections.{k}") for k in ("drop", "add", "lids")}  # fmt: skip
    each = {k: _by_name(value.get(k, {}), f"corrections.{k}") for k in ("names", "held", "first")}  # fmt: skip
    return Corrections(
        tuple(base._name(n, f"corrections.drop[{i}]") for i, n in enumerate(many["drop"])),
        tuple(listed.thing(t, f"corrections.add[{i}]") for i, t in enumerate(many["add"])),
        {n: listed.prompt(v, f"corrections.names.{n}") for n, v in each["names"].items()},
        {n: _segments(v, f"corrections.held.{n}") for n, v in each["held"].items()},
        {n: _stood(v, f"corrections.first.{n}") for n, v in each["first"].items()},
        tuple(_lid(v, f"corrections.lids[{i}]") for i, v in enumerate(many["lids"])),
    )  # fmt: skip


def read(path: str | Path) -> bytes:
    """The text of a file of them, no longer than it may be."""
    with open(path, "rb") as f:
        return f.read(CORRECTIONS_BYTES + 1)
