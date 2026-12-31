"""The things a recording is asked for (``infra/real2sim``): what each is called, and what is known of it beforehand.

    {
      "format": 1,
      "things": [
        {"name": "mug", "prompt": "white mug", "material": "ceramic"},
        {"name": "slip", "prompt": "paper slip", "kind": "sheet"},
        {"name": "drawer", "prompt": "drawer front", "kind": "slide",
         "joint": {"origin": [0.4, 0.1, -0.2], "axis": [-1, 0, 0], "range": [0, 0.35]},
         "boards": [{"centre": [0.4, 0.1, -0.2], "size": [0.018, 0.4, 0.15], "yaw": 0}]},
        {"name": "fork", "prompt": "fork", "in": "drawer",
         "rough": {"centre": [0.5, 0.1, -0.24], "size": [0.19, 0.03, 0.02], "yaw": 1.2}}
      ]
    }

A person writes it, or a model that looked at the pictures. ``name`` is the body's in the scene, ``prompt`` the words
SAM 3 is asked for (the name's, when left out). ``kind`` is

- ``free`` (the default): a rigid thing that can be taken up;
- ``sheet``: a paper, a card, a slip, which has two sides and no thickness a picture shows;
- ``hinge`` or ``slide``: a door, a lid, a drawer. Its ``joint`` is in the recording's world with the thing as it is at first, and its
  ``boards`` are measured: a door is seen from one side, and its shape is boards and not a guess at the back of it;
- ``fixed``: a thing that is not moved but wanted for itself. What is not listed is part of the surroundings.

A ``prompt`` may have several names with a ``|`` between them. ``rough`` is where a thing is about and how large. It tells like things
apart and is not needed otherwise. In place of a board it may be a spot of the recording and a size (m): ``{"gripper": "right", "at_s": 3.2,
"size": 0.09}`` for what that gripper closes on as it takes the thing, ``{"picture": 12, "pixel": [310, 220], "size": 0.09}`` for what a picture shows
in that row and column. ``in`` names the drawer or the door a thing goes with. ``material`` is one of :data:`MATERIALS`; left out, it is told by the words of the
name and the prompt. A ``mass`` (kg) that was weighed goes before the volume times the density.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from pi_embodied_services.scenes import spec as base
from pi_embodied_services.scenes.real2sim import rigid
from pi_embodied_services.scenes.real2sim.capture import SECONDS
from pi_embodied_services.scenes.spec import SpecError

FORMAT = 1
THINGS_BYTES = 1 << 20
MAX_THINGS = 250
MAX_BOARDS = 32
#: The name the surroundings have in the scene.
ROOM = "room"
KINDS = ("free", "sheet", "hinge", "slide", "fixed")
#: What a thing may be made of: density (kg/m^3) and friction against a gripper's pad, and the words that say so. The
#: numbers are the middle of what SimFoundry, DexAgent and Agentic Real2Sim have for the same words. A hollow thing's
#: density is that of what it is filled with and its wall together, and a ``tin`` is a closed can.
MATERIALS = {
    "tin": (1000, 0.5, "can tin"),
    "metal": (7800, 0.5, "metal steel iron screw bolt fitting scissors tongs spoon fork knife plier pliers wrench tool"),
    "glass": (2500, 0.45, "glass flask beaker vial"),
    "ceramic": (2300, 0.5, "ceramic porcelain mug cup bowl plate dish saucer teapot"),
    "wood": (700, 0.5, "wood wooden block board tray"),
    "paper": (300, 0.5, "paper book notebook card carton cardboard box slip label envelope"),
    "cloth": (120, 0.8, "cloth towel garment shirt trousers sock blanket pillow fabric rag wipe tissue"),
    "rubber": (1100, 0.9, "rubber silicone"),
    "foam": (60, 0.8, "foam sponge"),
    "plastic": (600, 0.45, "plastic bottle jar tube container"),
    "other": (500, 0.5, ""),
}  # fmt: skip
#: Words for what may be seen through, beside all that is glass.
CLEAR = frozenset("clear transparent translucent tube tubes".split())


@dataclass(frozen=True)
class Board:
    """An upright or a lying board: its size along its own axes, turned by ``yaw`` about the vertical."""

    centre: np.ndarray
    size: np.ndarray
    yaw: float = 0.0

    @property
    def pose(self) -> np.ndarray:
        return rigid.motion([0.0, 0.0, self.yaw], self.centre)

    def corners(self) -> np.ndarray:
        """Its eight corners in the world."""
        signs = np.stack(np.meshgrid(*[(-0.5, 0.5)] * 3, indexing="ij"), -1)
        return rigid.put(self.pose, signs.reshape(-1, 3) * self.size)


@dataclass(frozen=True)
class Spot:
    """A place the recording knows: between the fingers of a ``gripper`` at a time, or else at a pixel of a picture."""

    #: How large the thing there is (m).
    size: float
    gripper: str | None = None
    at_s: float = 0.0
    picture: int = 0
    #: Its row and column.
    pixel: tuple[int, int] = (0, 0)


@dataclass(frozen=True)
class Joint:
    #: ``hinge`` or ``slide``.
    kind: str
    origin: np.ndarray
    #: Of unit length; a hinge opens about it, a slide along it.
    axis: np.ndarray
    range: tuple[float, float]

    def moved(self, frame: np.ndarray) -> Joint:
        """The same joint in another world."""
        return replace(self, origin=rigid.put(frame, self.origin), axis=frame[:3, :3] @ self.axis)  # fmt: skip


@dataclass(frozen=True)
class Thing:
    name: str
    prompt: str
    kind: str = "free"
    material: str = "other"
    rough: Board | Spot | None = None
    joint: Joint | None = None
    boards: tuple[Board, ...] = ()
    #: The door or drawer it goes with.
    inside: str | None = None
    mass: float | None = None
    #: How it stood at first against where the picture its shape is from has it, when that is known to be wrong: a turn about its own
    #: middle (a rotation vector), and a shift (m).
    first: tuple[np.ndarray, np.ndarray] | None = None

    @property
    def density(self) -> float:
        return MATERIALS[self.material][0]

    @property
    def friction(self) -> float:
        return MATERIALS[self.material][1]

    @property
    def movable(self) -> bool:
        """Whether a gripper can carry it about in one piece."""
        return self.kind in ("free", "sheet")

    @property
    def clear(self) -> bool:
        """Whether what is behind it may show through it, as the finger on its far side does."""
        return self.material == "glass" or bool(CLEAR & _words(f"{self.prompt} {self.name}"))  # fmt: skip


def _words(said: str) -> set[str]:
    return set(said.lower().replace("_", " ").replace("|", " ").split())


def material_of(words: str) -> str:
    """The material the words of a name say, ``other`` when they say none. The first of the table that is named counts:
    a glass bottle is glass."""
    said = _words(words)
    return next((m for m, (_, _, w) in MATERIALS.items() if said & set(w.split())), "other")  # fmt: skip


def _board(value, at: str) -> Board:
    base._object(value, at, ("centre", "size"), ("yaw",))
    return Board(
        np.array(base._vector(value["centre"], f"{at}.centre", 3, -100, 100)),
        np.array(base._vector(value["size"], f"{at}.size", 3, *base.DIMENSION)),
        base._number(value.get("yaw", 0.0), f"{at}.yaw", -2 * math.pi, 2 * math.pi),
    )


def _rough(value, at: str) -> Board | Spot:
    if not isinstance(value, dict) or not {"gripper", "picture"} & set(value):
        return _board(value, at)
    if "gripper" in value:
        base._object(value, at, ("gripper", "at_s", "size"), ())
        where = {"gripper": base._name(value["gripper"], f"{at}.gripper"), "at_s": base._number(value["at_s"], f"{at}.at_s", -SECONDS, SECONDS)}  # fmt: skip
    else:
        base._object(value, at, ("picture", "pixel", "size"), ())
        pixel = value["pixel"]
        whole = [value["picture"], *(pixel if isinstance(pixel, list) and len(pixel) == 2 else [None])]  # fmt: skip
        if not all(type(n) is int and 0 <= n < 100_000 for n in whole):
            raise SpecError(f"{at} must name a picture by its number and a pixel by its row and column")  # fmt: skip
        where = {"picture": whole[0], "pixel": (whole[1], whole[2])}
    return Spot(base._number(value["size"], f"{at}.size", *base.DIMENSION), **where)


def _joint(value, kind: str, at: str) -> Joint:
    base._object(value, at, ("origin", "axis", "range"), ())
    axis = np.array(base._vector(value["axis"], f"{at}.axis", 3, -1, 1))
    if abs(np.linalg.norm(axis) - 1) > base.QUAT_TOL:
        raise SpecError(f"{at}.axis must be of unit length")
    low, high = base._vector(value["range"], f"{at}.range", 2, -10, 10)
    if not low <= 0 <= high or low == high:
        raise SpecError(f"{at}.range must hold 0, where the thing is at first, and more")  # fmt: skip
    origin = np.array(base._vector(value["origin"], f"{at}.origin", 3, -100, 100))
    return Joint(kind, origin, axis / np.linalg.norm(axis), (low, high))


def prompt(value, at: str) -> str:
    """Words for a model that finds things by their names, in any language, or several of them with a | between."""
    if not isinstance(value, str) or len(value) > 200 or not value.isprintable() or not all(w.strip() for w in value.split("|")):  # fmt: skip
        raise SpecError(f"{at} must be 1 to 200 printable characters")
    return value.strip()


def thing(value, at: str) -> Thing:
    """One of a list."""
    base._object(value, at, ("name",), ("prompt", "kind", "material", "rough", "joint", "boards", "in", "mass"))  # fmt: skip
    name = base._name(value["name"], f"{at}.name")
    if name == ROOM:
        raise SpecError(f"{at}.name is {ROOM}, which is what stands around the things")
    words = prompt(value.get("prompt", name.replace("_", " ")), f"{at}.prompt")
    kind = value.get("kind", "free")
    if kind not in KINDS:
        raise SpecError(f"{at}.kind must be one of {', '.join(KINDS)}")
    jointed = kind in ("hinge", "slide")
    if jointed != ("joint" in value) or jointed != ("boards" in value):
        raise SpecError(f"{at}: a hinge or a slide has a joint and boards, and nothing else has")  # fmt: skip
    material = value.get("material", material_of(f"{words} {name}"))
    if material not in MATERIALS:
        raise SpecError(f"{at}.material must be one of {', '.join(MATERIALS)}")
    boards = value.get("boards", [])
    if not isinstance(boards, list) or not int(jointed) <= len(boards) <= MAX_BOARDS:
        raise SpecError(f"{at}.boards must be a list of 1 to {MAX_BOARDS} boards")
    return Thing(
        name,
        words,
        kind,
        material,
        _rough(value["rough"], f"{at}.rough") if "rough" in value else None,
        _joint(value["joint"], kind, f"{at}.joint") if jointed else None,
        tuple(_board(b, f"{at}.boards[{i}]") for i, b in enumerate(boards)),
        None if value.get("in") is None else base._name(value["in"], f"{at}.in"),
        base._number(value["mass"], f"{at}.mass", *base.MASS) if "mass" in value else None,
    )  # fmt: skip


def parse(raw: str | bytes) -> list[Thing]:
    """The things of a list's text; SpecError when it is refused."""
    value = base._object(base.parse(raw, THINGS_BYTES), "the list of things", ("format", "things"), ())  # fmt: skip
    if type(value["format"]) is not int or value["format"] != FORMAT:
        raise SpecError(f"format must be {FORMAT}")
    if not isinstance(value["things"], list) or not 1 <= len(value["things"]) <= MAX_THINGS:  # fmt: skip
        raise SpecError(f"things must be a list of 1 to {MAX_THINGS} things")
    return checked([thing(v, f"things[{i}]") for i, v in enumerate(value["things"])])


def checked(things: list[Thing]) -> list[Thing]:
    """The things, when they can be a list together; else SpecError."""
    by_name = {t.name: t for t in things}
    if len(by_name) != len(things):
        raise SpecError("things has a name twice")
    if not 1 <= len(things) <= MAX_THINGS:
        raise SpecError(f"there must be 1 to {MAX_THINGS} things")
    for i, t in enumerate(things):
        if t.inside is not None and (t.inside not in by_name or by_name[t.inside].joint is None):  # fmt: skip
            raise SpecError(f"things[{i}].in must name a hinge or a slide of the list")
    return things


def load(path: str | Path) -> list[Thing]:
    with open(path, "rb") as f:
        return parse(f.read(THINGS_BYTES + 1))
