"""The rooms of a scene (``infra/gen_scene``): a floor plan of version 2's spec, made into walls.

    "floor_plan": {
      "height": 2.5, "thickness": 0.05,
      "walls": {"rgba": [0.9, 0.9, 0.85, 1]},
      "rooms": [
        {"name": "kitchen", "center": [-1.5, 0], "size": [3, 4], "floor": {"material": {"texture": "<SHA-256>", "tile": 0.5}}},
        {"name": "hall", "center": [1, 0], "size": [2, 4], "walls": {"rgba": [0.8, 0.9, 1, 1]}}
      ],
      "openings": [
        {"name": "way_in", "type": "door", "room": "hall", "wall": "south", "at": 0.5},
        {"name": "between", "type": "door", "room": "kitchen", "wall": "east", "at": 1.0, "width": 1.0, "height": 2.1},
        {"name": "light", "type": "window", "room": "kitchen", "wall": "north", "at": 0.8, "width": 1.2, "height": 1.2, "sill": 0.9}
      ]
    }

A room is a rectangle on the ground with its sides along the world's axes; ``size`` is along x and y and has its walls
in it. Rooms may touch and may not be in each other. Each has four walls of its own, ``thickness`` thick and as high as
``height`` says, ``north`` at the most y, ``south`` at the least, ``east`` at the most x and ``west`` at the least, so that two
rooms that touch have two walls between them. ``walls`` and ``floor`` are what they look like (``rgba``, ``material``), the
walls' for all rooms or for one.

An opening is a hole in a wall that begins ``at`` so many metres from the wall's west or south end. A ``door`` begins
at the floor and an ``open`` one has no wall from the floor to the top; both also go through the wall of the room behind,
which must be there behind the whole of it, or behind none. A ``window`` has a ``sill`` and is only in a wall with no room
behind. No opening is within :data:`MARGIN` of the wall's inner ends or its top (an ``open`` one may be), or in
another. There is no leaf in a door and no glass in a window.

The walls of a room are one fixed body of boxes, ``pi_room_<name>``, which is in the way of everything as any other is:
of the audit, and of ``layout.scatter``. The room's floor, where the plan says how it looks, is seen and not stood on:
that is the ground's.

:func:`look` says what no simulation finds: what is in a wall and is held there, what stands in front of a door or a
window, and the rooms no door leads to. Before a door :data:`BEFORE_DOOR` metres are kept free in each room it is of,
and :data:`BEFORE_WINDOW` before a window, from its sill up.

The plan of rectangles with walls of their own, the openings and their usual sizes, the margins and the ways kept free are
SceneSmith's (MIT, 67cc408f), and that every room can be reached is Holodeck's (Apache-2.0, 362b8ed9); written anew here.
"""

from __future__ import annotations

from pi_embodied_services.scenes import spec as base
from pi_embodied_services.scenes.spec import Scene, SpecError

MAX_ROOMS = 16
MAX_OPENINGS = 64
HEIGHT = (0.1, 10.0)
THICKNESS = (0.02, 0.5)
DEFAULT_HEIGHT = 2.5
DEFAULT_THICKNESS = 0.05
#: A room's name is shorter than others: its walls' body and their geoms are named after it.
NAME_LENGTH = 20
PREFIX = "pi_room_"
FLOOR = "floor"
SIDES = ("north", "south", "east", "west")
_BEHIND = {"north": "south", "south": "north", "east": "west", "west": "east"}
#: Width, height and sill of an opening that does not say its own.
OPENINGS = {
    "door": {"width": 0.9, "height": 2.1},
    "window": {"width": 1.2, "height": 1.2, "sill": 0.9},
    "open": {"width": 0.9},
}
#: Metres of wall an opening leaves at the ends and above, and the narrowest there is.
MARGIN = 0.1
NARROW = 0.1
#: Metres in front of a door and of a window that are kept free, and the height of what may lie before a door.
BEFORE_DOOR = 0.8
BEFORE_WINDOW = 0.5
LYING = 0.05
#: Metres two rooms may be off each other, or in each other, and count as touching.
TOUCH = 1e-6
#: How far above the ground a room's floor is shown, so that the ground is not seen through it.
LIFT = 5e-4
WALL_RGBA = (0.9, 0.9, 0.88, 1.0)


def _looks(value, where: str, paint, rgba) -> dict:
    base._object(value, where, (), ("rgba", "material"))
    out = {"rgba": base._vector(value.get("rgba", list(rgba)), f"{where}.rgba", 4, 0.0, 1.0)}  # fmt: skip
    if "material" in value:
        out["material"] = paint(value["material"], f"{where}.material")
        if "rgba" not in value and out["material"]["texture"]:
            out["rgba"] = [1.0] * 4
    return out


def _room(value, where: str, paint, walls: dict, thick: float) -> dict:
    base._object(value, where, ("name", "center", "size"), ("walls", "floor"))
    name = base._name(value["name"], f"{where}.name")
    if len(name) > NAME_LENGTH:
        raise SpecError(f"{where}.name must be at most {NAME_LENGTH} long")
    x, y = base._vector(value["center"], f"{where}.center", 2, -1e3, 1e3)
    w, d = base._vector(value["size"], f"{where}.size", 2, *base.WORLD_SIZE)
    if min(w, d) <= 2 * thick + base.DIMENSION[0]:
        raise SpecError(f"{where}.size leaves no room between walls of {thick:g} m")
    return {
        "name": name,
        "low": [x - w / 2, y - d / 2],
        "high": [x + w / 2, y + d / 2],
        "walls": _looks(value["walls"], f"{where}.walls", paint, walls["rgba"]) if "walls" in value else walls,
        "floor": _looks(value["floor"], f"{where}.floor", paint, base.DEFAULT_GROUND_RGBA) if "floor" in value else None,
        "holes": {side: [] for side in SIDES},
    }  # fmt: skip


def _axis(side: str) -> int:
    """The axis a wall runs along."""
    return 0 if side in ("north", "south") else 1


def _across(room: dict, side: str) -> float:
    """Where the outer face of a wall is, on the axis across it."""
    return room["high" if side in ("north", "east") else "low"][1 - _axis(side)]


def _opening(value, where: str, rooms: dict[str, dict], height: float, thick: float) -> dict:  # fmt: skip
    kind = value.get("type") if isinstance(value, dict) else None
    if not isinstance(kind, str) or kind not in OPENINGS:
        raise SpecError(f"{where}.type must be one of {', '.join(OPENINGS)}")
    usual = OPENINGS[kind]
    base._object(value, where, ("name", "type", "room", "wall", "at"), tuple(usual))
    room = rooms.get(value["room"]) if isinstance(value["room"], str) else None
    if room is None:
        raise SpecError(f"{where}.room is no room of the plan")
    side = value["wall"]
    if not isinstance(side, str) or side not in SIDES:
        raise SpecError(f"{where}.wall must be one of {', '.join(SIDES)}")
    along = _axis(side)
    long = room["high"][along] - room["low"][along]
    width = base._number(value.get("width", usual["width"]), f"{where}.width", NARROW, long)  # fmt: skip
    at = base._number(value["at"], f"{where}.at", 0.0, long)
    margin = 0.0 if kind == "open" else MARGIN
    if at < thick + margin - TOUCH or at + width > long - thick - margin + TOUCH:
        raise SpecError(
            f"{where} spans [{at:g}, {at + width:g}] of a wall that has room for one in "
            f"[{thick + margin:g}, {long - thick - margin:g}]"
        )
    sill = base._number(value.get("sill", usual["sill"]), f"{where}.sill", 0.0, height) if kind == "window" else 0.0  # fmt: skip
    top = height
    if kind != "open":
        top = sill + base._number(value.get("height", usual["height"]), f"{where}.height", NARROW, height)  # fmt: skip
        if top > height - MARGIN + TOUCH:
            raise SpecError(f"{where} goes up to {top:g} m, and a wall of {height:g} m has room for one up to {height - MARGIN:g}")  # fmt: skip
    low = room["low"][along] + at
    return {
        "name": base._name(value["name"], f"{where}.name"),
        "type": kind,
        "rooms": [room["name"]],
        "wall": side,
        "span": [low, low + width],
        "bottom": sill,
        "top": top,
    }


def _behind(hole: dict, where: str, rooms: list[dict], thick: float) -> None:
    """The room on the other side of an opening is added to its rooms."""
    side, along = hole["wall"], _axis(hole["wall"])
    here = next(r for r in rooms if r["name"] == hole["rooms"][0])
    a, b = hole["span"]
    for room in rooms:
        if room is here or abs(_across(room, _BEHIND[side]) - _across(here, side)) > TOUCH:  # fmt: skip
            continue
        low, high = room["low"][along], room["high"][along]
        if b <= low + TOUCH or a >= high - TOUCH:
            continue
        if hole["type"] == "window":
            raise SpecError(f"{where} is a window to the room {room['name']}: windows are to the outside")  # fmt: skip
        margin = thick + (0.0 if hole["type"] == "open" else MARGIN)
        if a < low + margin - TOUCH or b > high - margin + TOUCH:
            raise SpecError(f"{where} is partly behind an end of a wall of the room {room['name']}")  # fmt: skip
        hole["rooms"].append(room["name"])


def _cut(hole: dict, where: str, rooms: dict[str, dict]) -> None:
    for name, side in zip(hole["rooms"], (hole["wall"], _BEHIND[hole["wall"]])):
        holes = rooms[name]["holes"][side]
        for other in holes:
            if hole["span"][0] < other["span"][1] - TOUCH and other["span"][0] < hole["span"][1] - TOUCH:  # fmt: skip
                raise SpecError(f"{where} is in the opening {other['name']}")
        holes.append(hole)


def _wall(room: dict, side: str, height: float, thick: float) -> list[dict]:
    """The boxes of a wall around its openings, from its west or south end."""
    along = _axis(side)
    face = _across(room, side)
    middle = face + (thick / 2 if side in ("south", "west") else -thick / 2)
    # The corners are the north and the south walls'.
    inset = thick if along else 0.0
    low, high = room["low"][along] + inset, room["high"][along] - inset
    spans, at = [], low
    for hole in sorted(room["holes"][side], key=lambda h: h["span"][0]):
        a, b = hole["span"]
        spans += [(at, a, 0.0, height), (a, b, 0.0, hole["bottom"]), (a, b, hole["top"], height)]  # fmt: skip
        at = b
    spans.append((at, high, 0.0, height))
    out = []
    for a, b, bottom, top in spans:
        # What is thinner than anything may be is a rounding, or the sliver beside an open one.
        if b - a < base.DIMENSION[0] or top - bottom < base.DIMENSION[0]:
            continue
        size, pos = [thick, thick, top - bottom], [middle, middle, (bottom + top) / 2]
        size[along], pos[along] = b - a, (a + b) / 2
        out.append({"type": "box", "size": size, "pos": pos, "quat": list(base.IDENTITY), "density": base.DEFAULT_DENSITY, "friction": base.DEFAULT_FRICTION, **room["walls"]})  # fmt: skip
    return out


def read(value, paint) -> dict:
    """A floor plan in normal form. ``paint`` reads a material. SpecError when it is refused."""
    where = "floor_plan"
    base._object(value, where, ("rooms",), ("height", "thickness", "walls", "openings"))
    height = base._number(value.get("height", DEFAULT_HEIGHT), f"{where}.height", *HEIGHT)  # fmt: skip
    thick = base._number(value.get("thickness", DEFAULT_THICKNESS), f"{where}.thickness", *THICKNESS)  # fmt: skip
    walls = _looks(value.get("walls", {}), f"{where}.walls", paint, WALL_RGBA)
    given, holes = value["rooms"], value.get("openings", [])
    if not isinstance(given, list) or not 1 <= len(given) <= MAX_ROOMS:
        raise SpecError(f"{where}.rooms must be a list of 1 to {MAX_ROOMS} rooms")
    if not isinstance(holes, list) or len(holes) > MAX_OPENINGS:
        raise SpecError(f"{where}.openings must be a list of at most {MAX_OPENINGS} openings")  # fmt: skip
    rooms = [_room(r, f"{where}.rooms[{i}]", paint, walls, thick) for i, r in enumerate(given)]  # fmt: skip
    for i, a in enumerate(rooms):
        for b in rooms[:i]:
            if a["name"] == b["name"]:
                raise SpecError(f"{where}.rooms[{i}].name {a['name']} is used twice")
            if all(a["low"][k] < b["high"][k] - TOUCH and b["low"][k] < a["high"][k] - TOUCH for k in (0, 1)):  # fmt: skip
                raise SpecError(f"{where}.rooms[{i}] {a['name']} is in the room {b['name']}")  # fmt: skip
    named = {r["name"]: r for r in rooms}
    openings: list[dict] = []
    for i, v in enumerate(holes):
        at = f"{where}.openings[{i}]"
        hole = _opening(v, at, named, height, thick)
        if hole["name"] in {o["name"] for o in openings}:
            raise SpecError(f"{at}.name {hole['name']} is used twice")
        _behind(hole, at, rooms, thick)
        _cut(hole, at, named)
        openings.append(hole)
    return {
        "height": height,
        "thickness": thick,
        "openings": openings,
        "rooms": [_solid(r, height, thick) for r in rooms],
    }


def _solid(room: dict, height: float, thick: float) -> dict:
    return {
        "name": room["name"],
        "low": room["low"],
        "high": room["high"],
        "floor": room["floor"],
        # A fixed body in normal form, for whoever asks what is where.
        "body": {
            "name": PREFIX + room["name"],
            "pos": [0.0, 0.0, 0.0],
            "quat": list(base.IDENTITY),
            "place": None,
            "fixed": True,
            "geoms": [g for side in SIDES for g in _wall(room, side, height, thick)],
        },
    }


def inner(plan: dict, name: str) -> tuple[list[float], list[float]] | None:
    """The corners of a room's floor between its walls; None when the plan has no such room."""
    for room in plan["rooms"]:
        if room["name"] == name:
            t = plan["thickness"]
            return [v + t for v in room["low"]], [v - t for v in room["high"]]
    return None


def kept_free(plan: dict) -> list[tuple[str, list[float], list[float]]]:
    """The boxes in front of the doors and the windows, each with the opening's name and its two corners."""
    out = []
    for hole in plan["openings"]:
        if hole["type"] == "open":
            continue
        far = BEFORE_DOOR if hole["type"] == "door" else BEFORE_WINDOW
        for name, side in zip(hole["rooms"], (hole["wall"], _BEHIND[hole["wall"]])):
            low, high = inner(plan, name)
            along = _axis(side)
            a, b = [0.0, 0.0, max(hole["bottom"], LYING)], [0.0, 0.0, hole["top"]]
            a[along], b[along] = hole["span"]
            if side in ("south", "west"):
                face = low[1 - along]
                a[1 - along], b[1 - along] = face, face + far
            else:
                face = high[1 - along]
                a[1 - along], b[1 - along] = face - far, face
            out.append((hole["name"], a, b))
    return out


def _apart(plan: dict) -> list[str]:
    """The rooms that cannot be got to: from the outside, or from the first when no way leads out."""
    names = [r["name"] for r in plan["rooms"]]
    ways = [set(h["rooms"]) | (set() if len(h["rooms"]) > 1 else {None}) for h in plan["openings"] if h["type"] != "window"]  # fmt: skip
    reached = {None} if any(None in w for w in ways) else {names[0]}
    while more := [w for w in ways if w & reached and not w <= reached]:
        reached = reached.union(*more)
    return [n for n in names if n not in reached]


def look(scene: Scene) -> dict | None:
    """What there is to say of the rooms of a validated scene: ``holds``, the things of each by where their middle is;
    ``doors``, the rooms on the two sides of each door and open way (None is the outside); and ``findings``, a sentence
    for each thing that is wrong. None for a scene without rooms."""
    from pi_embodied_services.scenes import layout

    plan = scene.plan
    if plan is None:
        return None
    things = [t for _, t in layout.things_of(scene) if not t["name"].startswith(PREFIX)]
    solids = [layout.solid(t) for t in things]
    holds = {r["name"]: [] for r in plan["rooms"]}
    for thing in things:
        low, high = base._bounds(base.boxes_of(thing))
        x, y = ((a + b) / 2 for a, b in zip(low[:2], high[:2]))
        for r in plan["rooms"]:
            if r["low"][0] <= x < r["high"][0] and r["low"][1] <= y < r["high"][1]:
                holds[r["name"]].append(thing["name"])
    findings = []
    walls = [layout.solid(r["body"]) for r in plan["rooms"] if r["body"]["geoms"]]
    for one in solids:
        # What moves is in the audit's hands: it is asked about against every wall there.
        if not one.held or not len(one.shapes):
            continue
        for wall in walls:
            deep = float(layout._deepest(one.shapes, wall.shapes).max())
            if deep > layout.UNDER:
                findings.append(f"{one.name} is held {deep:.3g} m in a wall of the room {wall.name.removeprefix(PREFIX)}")  # fmt: skip
    seen = set()
    for name, low, high in kept_free(plan):
        zone = layout.box_between(low, high)
        for one in solids:
            if (one.name, name) in seen or not len(one.shapes):
                continue
            if float(layout._deepest(one.shapes, zone).max()) > layout.UNDER:
                seen.add((one.name, name))
                findings.append(f"{one.name} stands in front of {name}")
    findings += [f"no door leads to the room {n}" for n in _apart(plan)]
    doors = {
        h["name"]: (h["rooms"] + [None])[:2]
        for h in plan["openings"]
        if h["type"] != "window"
    }
    return {"holds": holds, "doors": doors, "findings": findings}
