"""Where the things of a scene are, from their shapes and poses alone (numpy, no simulator).

Three questions, asked of a validated scene (``spec.Scene``) or of its things in normal form:

- :func:`overlapping`: which shapes are in each other at the start. The answer is the audit's (``audit.py``):
  the same pairs are asked about, and the depths are ``overlap.py``'s;
- :func:`fixes`: for each two things that are, how one of them would have to be moved for it to be clear of
  everything: the shortest way of those looked at, sideways or up, after which it is still supported if it was
  before and nothing that stood on it is left behind. A suggestion, as numbers and as a sentence: nothing
  here changes a scene;
- :func:`scatter`: a pose for each of some things, drawn in a region, on a support or in one, until it is clear
  of what is there already, inside the world and with all it stands on under it. In a room it may stand with its
  back to a wall, or hang there, and nothing is put in front of a door or a window.

A thing stands on what is just under its lowest corners, every one of them: a cup half over the edge of a table is
not on it. (A cylinder's rim has sixteen.) What is held by the world, a fixed body or a mounted asset, needs nothing
under it. The walls of a scene's rooms (``rooms.py``) are such, and are never what is moved.
"""

from __future__ import annotations

import collections
import copy
import math
from dataclasses import dataclass, replace

import numpy as np

from pi_embodied_services.scenes import asset_spec, overlap
from pi_embodied_services.scenes import spec as base
from pi_embodied_services.scenes.overlap import Shapes
from pi_embodied_services.scenes.spec import Scene, SpecError

#: Metres two shapes may be in each other and count as touching: what a cylinder's depth is overstated by, twice,
#: and a rounding. It is less than an audit allows (``audit.PENETRATION``).
TOUCH = 2.5e-4
#: How far below a corner its support is looked for, and how much higher than the lowest another corner may be.
UNDER = 1e-3
#: The corners a cylinder's rim is taken to have there.
RIM = 16
#: Metres a thing that is moved sideways ends clear of what it was in, the farthest it is moved, and the steps in
#: which a direction must lead out.
GAP = 1e-3
FAR = 0.5
STEPS = 400
#: The field of a scene's rooms: what is there stays where it is.
ROOMS = "floor_plan.rooms"
#: The overlaps a fix is looked for, the deepest first.
LISTED = 20
#: The poses drawn for one thing before it is said not to fit.
PLACES = 100


@dataclass(frozen=True)
class Solid:
    """One thing of a scene as the shapes of it that collide, where it is."""

    thing: dict
    #: Its field in the spec: ``bodies[0]``, ``robot``.
    where: str
    shapes: Shapes
    #: Each shape's name in the compiled model, and its link (None for a body's).
    labels: list[str]
    links: list[str | None]
    #: What moves as one: a number for each shape, 0 for what the world holds.
    parts: np.ndarray

    @property
    def name(self) -> str:
        return self.thing["name"]

    @property
    def held(self) -> bool:
        return is_held(self.thing)


def is_held(thing: dict) -> bool:
    return thing["fixed"] if "geoms" in thing else thing["spec"]["mount"] == "mounted"


def solid(thing: dict, where: str = "") -> Solid:
    """A thing in normal form, with its pose, as its shapes."""
    if "geoms" in thing:
        geoms = [(None, thing, g, f"{thing['name']}_{i}") for i, g in enumerate(thing["geoms"])]  # fmt: skip
        part = {None: 0 if thing["fixed"] else 1}
    else:
        s, geoms = thing["spec"], []
        at = asset_spec.frames(s, thing["pos"], thing["quat"])
        links = {link["name"]: link for link in s["links"]}
        carried = {j["child"]: j for j in s["joints"]}
        part = {}
        for k, name in enumerate(at):
            joint = carried.get(name)
            if joint is None:
                part[name] = 0 if s["mount"] == "mounted" else 1
            else:
                part[name] = part[joint["parent"]] if joint["type"] == "fixed" else k + 1  # fmt: skip
            geoms += [(name, at[name], g, f"{thing['name']}/{name}_{i}") for i, g in enumerate(links[name]["geoms"])]  # fmt: skip
    n = len(geoms)
    kind, size, which = np.zeros(n, int), np.zeros((n, 3)), np.zeros(n, int)
    pos, mat, meshes = np.zeros((n, 3)), np.zeros((n, 3, 3)), []
    for i, (_, frame, geom, _) in enumerate(geoms):
        rows = np.array(base._matrix(frame["quat"]))
        mat[i] = base._matrix(base._mul(frame["quat"], geom["quat"]))
        pos[i] = np.array(frame["pos"]) + rows @ geom["pos"]
        if geom["type"] == "mesh":
            points = np.array(geom["points"], float)
            middle = (points.min(axis=0) + points.max(axis=0)) / 2
            pos[i] += mat[i] @ middle
            kind[i], which[i] = overlap.MESH, len(meshes)
            meshes.append(points - middle)
            continue
        kind[i] = overlap.KINDS[geom["type"]]
        if geom["type"] == "box":
            size[i] = np.array(geom["size"]) / 2
        else:
            size[i, :2] = geom["radius"], geom.get("length", 0.0) / 2
    shapes = Shapes(kind, size, pos, mat, which if meshes else None, tuple(meshes))
    links = [g[0] for g in geoms]
    return Solid(thing, where, shapes, [g[3] for g in geoms], links, np.array([part[k] for k in links], int))  # fmt: skip


def box_between(low, high) -> Shapes:
    """One box by its corners, as shapes."""
    a, b = np.array([low], float), np.array([high], float)
    return Shapes(np.full(1, overlap.BOX), (b - a) / 2, (a + b) / 2, np.eye(3)[None])


def together(shapes: list[Shapes]) -> Shapes:
    """Several lists of shapes as one."""
    meshes, which = (), []
    for s in shapes:
        which.append(np.zeros(len(s), int) if s.mesh is None else s.mesh + len(meshes))
        meshes += s.meshes
    column = lambda key: np.concatenate([getattr(s, key) for s in shapes])  # noqa: E731
    return Shapes(*map(column, ("kind", "size", "pos", "mat")), np.concatenate(which) if meshes else None, meshes)  # fmt: skip


def things_of(scene: Scene) -> list[tuple[str, dict]]:
    """The bodies, the assets, the robot and the rooms' walls, each with its field's name."""
    out = [(f"bodies[{i}]", b) for i, b in enumerate(scene.bodies)]
    out += [(f"assets[{i}]", a) for i, a in enumerate(scene.assets)]
    out += [("robot", scene.robot)] if scene.robot else []
    return out + walls_of(scene.plan)


def walls_of(plan: dict | None) -> list[tuple[str, dict]]:
    rooms = plan["rooms"] if plan else []
    return [(f"{ROOMS}[{i}]", r["body"]) for i, r in enumerate(rooms) if r["body"]["geoms"]]  # fmt: skip


@dataclass(frozen=True)
class Overlap:
    """Two shapes that are in each other: which of ``solids`` each is of, its number there, and how deep."""

    a: int
    i: int
    b: int
    j: int
    depth: float


def overlapping(solids: list[Solid], over: float = 0.0) -> list[Overlap]:
    """The pairs of shapes that are in each other by more than ``over``, the deepest first. Not asked about, as in the
    audit: two shapes that move as one, two that the world holds, and links that never touch."""
    if not solids:
        return []
    whose = np.concatenate([np.full(len(s.shapes), k) for k, s in enumerate(solids)])
    number = np.concatenate([np.arange(len(s.shapes)) for s in solids])
    parts, seen, link, count = [], 0, [], 0
    free = set()
    for s in solids:
        parts.append(np.where(s.parts > 0, s.parts + seen, 0))
        seen += int(s.parts.max(initial=0))
        ids = {name: count + k for k, name in enumerate(dict.fromkeys(s.links))}
        link += [ids[name] for name in s.links]
        count += len(ids)
        for a, b in () if "geoms" in s.thing else s.thing["spec"].get("contact_free", ()):  # fmt: skip
            if a in ids and b in ids:
                free |= {(ids[a], ids[b]), (ids[b], ids[a])}
    apart = np.zeros((count, count), bool)
    for pair in free:
        apart[pair] = True
    link = np.array(link)
    shapes = together([s.shapes for s in solids])
    found = zip(*overlap.overlapping(shapes, np.concatenate(parts), lambda a, b: apart[link[a], link[b]]))  # fmt: skip
    out = [Overlap(int(whose[a]), int(number[a]), int(whose[b]), int(number[b]), float(d)) for a, b, d in found if d > over]  # fmt: skip
    return sorted(out, key=lambda o: -o.depth)


# ---------------------------------------------------------------------------
# What a thing stands on


def _feet(shapes: Shapes) -> np.ndarray:
    """The corners the shapes together stand on: the lowest, and those within :data:`UNDER` of it."""
    points = []
    for i in range(len(shapes)):
        kind, size = int(shapes.kind[i]), shapes.size[i]
        if kind == overlap.CYLINDER:
            a = 2 * np.pi * np.arange(RIM) / RIM
            rim = np.stack([size[0] * np.cos(a), size[0] * np.sin(a)], 1)
            core = np.concatenate([np.insert(rim, 2, z, axis=1) for z in (-size[1], size[1])]) @ shapes.mat[i].T  # fmt: skip
        else:
            core = overlap._core(shapes, i)
        low = size[0] if kind in (overlap.SPHERE, overlap.CAPSULE) else 0.0
        points.append(core + shapes.pos[i] - [0, 0, low])
    points = np.concatenate(points)
    return points[points[:, 2] <= points[:, 2].min() + UNDER]


def _under(feet: np.ndarray, floor: Shapes | None) -> np.ndarray:
    """Which of the feet have a shape of ``floor`` just under them."""
    n = len(feet)
    if floor is None or not len(floor):
        return np.zeros(n, bool)
    probe = Shapes(np.full(n, overlap.SPHERE), np.tile([UNDER / 10, 0, 0], (n, 1)), feet - [0, 0, UNDER], np.tile(np.eye(3), (n, 1, 1)))  # fmt: skip
    i, j = (k.ravel() for k in np.meshgrid(np.arange(n), np.arange(len(floor)), indexing="ij"))  # fmt: skip
    deep, _ = overlap.depths(probe.take(i), floor.take(j))
    return (deep.reshape(n, len(floor)) > 0).any(axis=1)


def supported(feet: np.ndarray, floor: Shapes | None) -> bool:
    """Whether every foot has the ground or a shape of ``floor`` under it."""
    return bool((_under(feet, floor) | (feet[:, 2] <= UNDER)).all())


def _deepest(a: Shapes, b: Shapes, near: float = overlap.APART) -> np.ndarray:
    """How deep each shape of ``b`` is in the shape of ``a`` it is deepest in."""
    i, j = (k.ravel() for k in np.meshgrid(np.arange(len(a)), np.arange(len(b)), indexing="ij"))  # fmt: skip
    deep, _ = overlap.depths(a.take(i), b.take(j), within=near)
    return deep.reshape(len(a), len(b)).max(axis=0)


# ---------------------------------------------------------------------------
# A way out of an overlap


def _riders(name: str, things: list[dict], but=()) -> set[str]:
    """The thing and all that has its place on or in it, on what is on it, and so on; ``but`` those named."""
    group = {name}
    while True:
        more = {
            t["name"]
            for t in things
            if (t.get("place") or {}).get("parent") in group and t["name"] not in but
        } - group
        if not more:
            return group
        group |= more


def _way_out(moved: Shapes, rest: Shapes, way: np.ndarray) -> float | None:
    """The least distance along ``way`` after which the shapes are clear of the rest. A step is never longer than the
    deepest overlap, which is the shortest way out there is: so no place that is clear is stepped over."""
    aside = way[2] == 0
    far, gone = 0.0, False
    for _ in range(STEPS):
        deep = float(_deepest(replace(moved, pos=moved.pos + far * way), rest).max())
        if deep <= TOUCH:
            if gone or not aside:
                # Written with a tenth of a millimetre: rounded up, and asked again.
                up = math.ceil(far * 1e4 - 1e-6) / 1e4
                if up == far:
                    return far
                far = up
            else:
                far, gone = far + GAP, True
        else:
            far, gone = far + max(deep, 1e-4), False
        if far > FAR:
            return None
    return None


def _ways(a: Solid, b: Solid) -> list[np.ndarray]:
    """The directions ``a`` is tried to be moved in to get out of ``b``: up, eight around, and straight away from it."""
    turns = np.arange(8) * math.pi / 4
    ways = [np.array([0.0, 0.0, 1.0])]
    ways += [np.round([math.cos(t), math.sin(t), 0.0], 12) for t in turns]
    off = a.shapes.pos.mean(axis=0) - b.shapes.pos.mean(axis=0)
    off[2] = 0
    if np.linalg.norm(off) > 1e-6:
        ways.append(off / np.linalg.norm(off))
    return ways


def _numbers(values) -> list[float]:
    return [round(float(v), 6) + 0.0 for v in values]


def _said(values) -> str:
    return "[" + ", ".join(f"{v:.4g}" for v in values) + "]"


def _move(scene: Scene, solids: list[Solid], a: int, b: int) -> dict | None:
    """The shortest way found to move the thing ``a``, which is in ``b``, so that it is clear of everything."""
    mine = solids[a]
    group = _riders(mine.name, [s.thing for s in solids])
    moved = [s for s in solids if s.name in group]
    others = [s for s in solids if s.name not in group]
    if solids[b].name in group:
        return None
    rest, whole = together([s.shapes for s in others]), together([s.shapes for s in moved])  # fmt: skip
    # What stands on it, though no place says so, would be left in the air.
    for s in others:
        if not s.held and s is not solids[b]:
            feet = _feet(s.shapes)
            if _under(feet, whole).any():
                return None
    feet = _feet(mine.shapes)
    stood = mine.held or supported(feet, rest)
    x, y, z = scene.world
    low, high = np.array([-x / 2, -y / 2, 0.0]), np.array([x / 2, y / 2, z])
    boxes = [box for s in moved for box in base.boxes_of(s.thing)]
    lo, hi = (np.array(v) for v in base._bounds(boxes))
    best = None
    for way in _ways(mine, solids[b]):
        far = _way_out(whole, rest, way)
        if far is None or (best and far >= best[0]):
            continue
        by = far * way
        if (lo + by < low - base.INSIDE_TOL).any() or (hi + by > high + base.INSIDE_TOL).any():  # fmt: skip
            continue
        if stood and not mine.held and not supported(feet + by, rest):
            continue
        best = far, by
    if best is None:
        return None
    by = _numbers(best[1])
    out = {"move": mine.name, "by": by, "pos": _numbers(np.add(mine.thing["pos"], by))}
    place = mine.thing.get("place")
    parent = next((s.thing for s in solids if place and s.name == place["parent"]), None)  # fmt: skip
    said = f"to pos {_said(out['pos'])}"
    rows = np.eye(3) if parent is None else np.array(base._matrix(parent["quat"]))
    # A support on its side has no way along the ground for one of the two numbers of an at.
    if place and not by[2] and abs(np.linalg.det(rows[:2, :2])) > 0.01:
        # Its place is kept: the way along the parent's own x and y.
        shift = np.linalg.solve(rows[:2, :2], by[:2])
        origin = np.zeros(3) if parent is None else np.array(parent["pos"])
        # From where it is and not from its at: a place beside a pos has none.
        here = np.linalg.solve(rows[:2, :2], (np.array(mine.thing["pos"]) - origin)[:2])  # fmt: skip
        out["at"] = _numbers(np.add(here, shift))
        said = f"to at {_said(out['at'])} of its place, with no pos"
    elif place:
        said += " and without its place"
    with_it = sorted(group - {mine.name})
    out["with"] = with_it
    out["text"] = (
        f"move {mine.name} by {_said(by)} m, {said}"
        + (f"; {', '.join(with_it)} {'goes' if len(with_it) == 1 else 'go'} with it" if with_it else "")
    )  # fmt: skip
    return out


def _between(one: Solid, o: Overlap) -> dict:
    """What there is to say of two links of one asset."""
    a, b = one.links[o.i], one.links[o.j]
    said = f"{a} and {b} are links of {one.name}: moving it does not part them. Change its shapes or where its joints are"  # fmt: skip
    if one.thing["spec"]["version"] != asset_spec.FORMAT:
        said += f", or, when the two never touch in the real thing, say so in its contact_free (--free {a}:{b} of scenes.asset_import)"  # fmt: skip
    return {"links": [a, b], "text": said}


def fixes(scene: Scene, over: float) -> list[dict]:
    """For every two things of the scene that are in each other by more than ``over`` at the start, by their deepest
    pair of shapes and the deepest first, at most :data:`LISTED`: ``a`` and ``b``, the two shapes; ``depth``; and what
    would part them. That is ``move`` with ``by``, the new ``pos`` (or ``at``, for a thing with a place) and what goes
    ``with`` it; or ``links``, for two of one asset; or neither, when no way was found. ``text`` says it in a sentence.
    Each move is of the scene as it is: after one, the others are to be asked for again."""
    solids = [solid(thing, where) for where, thing in things_of(scene)]
    out, seen = [], set()
    for o in overlapping(solids, over):
        a, b = solids[o.a], solids[o.b]
        key = (o.a, o.b) if o.a != o.b else (o.a, a.links[o.i], a.links[o.j])
        if key in seen or len(out) == LISTED:
            continue
        seen.add(key)
        if o.a == o.b:
            fix = _between(a, o)
        else:
            tried = [(s.held or s.where == "robot", _move(scene, solids, k, j)) for s, k, j in ((a, o.a, o.b), (b, o.b, o.a)) if not s.where.startswith(ROOMS)]  # fmt: skip
            # What stands by itself is moved rather than what somebody fixed there, and then the shorter way is taken.
            found = [(last, float(np.linalg.norm(m["by"])), n, m) for n, (last, m) in enumerate(tried) if m]  # fmt: skip
            fix = min(found)[-1] if found else {
                "text": f"no way of up to {FAR:g} m sideways or up leaves {a.name} or {b.name} clear of everything, "
                "in the world and supported: make one of them smaller, or place it anew"
            }  # fmt: skip
        fix["text"] = f"{a.labels[o.i]} and {b.labels[o.j]} overlap by {o.depth:.4g} m: {fix['text']}"  # fmt: skip
        out.append({"a": a.labels[o.i], "b": b.labels[o.j], "depth": o.depth, **fix})
    return out


# ---------------------------------------------------------------------------
# Free poses


@dataclass(frozen=True)
class Want:
    """A thing whose pose is drawn: ``how`` is on, in, box, room or wall. ``region`` is two corners, along the parent's
    own x and y (None for all of it) or, for a box, in the world. ``yaw`` is a range (rad); None is any rotation there is.
    In a room, and with its back to one of its walls, ``parent`` is the room and the region is about its middle."""

    name: str
    how: str
    parent: str | None
    part: str | None
    region: list[list[float]] | None
    yaw: list[float] | None
    clearance: float
    #: For what hangs at a wall: how high its lowest point is, as a range.
    height: list[float] | None = None


def _between_two(low: float, high: float, share: float) -> float:
    return min(high, low + (high - low) * share)


def _any_turn(draw) -> list[float]:
    """A rotation drawn evenly from all there are (Shoemake's way)."""
    u, a, b = draw(), 2 * math.pi * draw(), 2 * math.pi * draw()
    r, s = math.sqrt(1 - u), math.sqrt(u)
    return [s * math.cos(b), r * math.sin(a), r * math.cos(a), s * math.sin(b)]


def _in_room(want: Want, thing: dict, room, draw) -> tuple[dict, dict]:
    """A pose on the floor of a room, whose corners between its walls are ``room``. With its back to a wall a thing's own
    +y points into the room, which is a front as SceneSmith has it (MIT, 67cc408f), and it is as far from the wall as its
    clearance."""
    low, high = room
    if want.how == "room":
        yaw = _between_two(*want.yaw, draw())
        middle = [(a + b) / 2 for a, b in zip(low, high)]
        region = want.region or [[a - m for a, m in zip(ends, middle)] for ends in room]
        at = [m + _between_two(a, b, draw()) for m, a, b in zip(middle, *region)]
    else:
        # The longer a wall, the more often it is taken.
        long = [high[0] - low[0], high[1] - low[1]]
        way = draw() * 2 * sum(long)
        side = next((k for k in range(3) if way < sum(long[i % 2] for i in range(k + 1))), 3)  # fmt: skip
        # South, west, north, east: the wall is at the low end of y, of x, and at the high ends.
        yaw = (0.0, -math.pi / 2, math.pi, math.pi / 2)[side]
        along = side % 2
        turn = base._mul((math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)), thing["quat"])  # fmt: skip
        lo, hi = base._bounds(base.boxes_of(thing, {"pos": [0.0] * 3, "quat": turn}))
        gap = max(want.clearance, GAP) + TOUCH
        at = [0.0, 0.0]
        at[along] = _between_two(low[along] - lo[along], high[along] - hi[along], draw())  # fmt: skip
        at[1 - along] = low[1 - along] + gap - lo[1 - along] if side < 2 else high[1 - along] - gap - hi[1 - along]  # fmt: skip
        if want.height is not None:
            given = {"pos": [*at, _between_two(*want.height, draw()) - lo[2]], "quat": [c + 0.0 for c in turn]}  # fmt: skip
            return given, {**thing, **given, "place": None}
    place = {"on": "world", "at": at, "yaw": yaw}
    return {"place": place}, {**thing, "pos": None, "place": base._place(place, "")}


def _draw(want: Want, thing: dict, parent: dict | None, world, draw, room=None) -> tuple[dict, dict]:  # fmt: skip
    """A pose for the thing: what is written into its spec, and the thing with it (still without a height, on a
    support)."""
    if want.how in ("room", "wall"):
        return _in_room(want, thing, room, draw)
    if want.how == "box":
        pos = [_between_two(a, b, draw()) for a, b in zip(*want.region)]
        if want.yaw is None:
            turn = _any_turn(draw)
        else:
            yaw = _between_two(*want.yaw, draw())
            turn = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        quat = [c + 0.0 for c in base._mul(turn, thing["quat"])]
        given = {"pos": pos, "quat": quat}
        return given, {**thing, **given, "place": None}
    region = want.region
    if region is None and parent is None:
        region = [[-world[0] / 2, -world[1] / 2], [world[0] / 2, world[1] / 2]]
    elif region is None:
        boxes = base.boxes_of(parent, {"pos": [0.0] * 3, "quat": list(base.IDENTITY)})
        low, high = base._bounds([b for b in boxes if want.part in (None, b[0])])
        region = [low[:2], high[:2]]
    at = [_between_two(a, b, draw()) for a, b in zip(*region)]
    place = {want.how: want.parent, "at": at, "yaw": _between_two(*want.yaw, draw())}
    if want.part is not None:
        place["part"] = want.part
    return {"place": place}, {**thing, "pos": None, "place": base._place(place, "")}


def _try(
    want: Want, there: dict, group: list, given: dict, thing: dict, world, free=()
):
    """Why this pose is none for the thing, or the solids of it and its riders there."""
    # A room is no thing, though one may have its name.
    stands_on = want.parent if want.how in ("on", "in") else None
    parent = there.get(stands_on)
    by_name = {want.name: thing}
    try:
        if thing["place"]:
            base._seat(thing, parent and parent.thing, want.name)
    except SpecError:
        return f"beside {want.parent}" if want.how == "on" else f"not inside {want.parent}"  # fmt: skip
    for rider in group:
        # A copy, since seating writes the pose. Its parent goes before it, and its place was looked at already.
        by_name[rider["name"]] = one = {**rider}
        base._seat(one, by_name[rider["place"]["parent"]], rider["name"])
    low, high = base._bounds([b for t in by_name.values() for b in base.boxes_of(t)])
    ends = [-world[0] / 2, -world[1] / 2, 0.0], [world[0] / 2, world[1] / 2, world[2]]
    if any(low[k] < ends[0][k] - base.INSIDE_TOL or high[k] > ends[1][k] + base.INSIDE_TOL for k in range(3)):  # fmt: skip
        return "outside the world"
    made = [solid(t) for t in by_name.values()]
    for name, zone in free:
        if any(len(m.shapes) and _deepest(m.shapes, zone).max() > TOUCH for m in made):
            return f"in front of {name}"
    if want.how in ("on", "in"):
        floor = None
        if parent is not None:
            on = [k for k, link in enumerate(parent.links) if want.part in (None, link)]
            floor = parent.shapes.take(np.array(on))
        if parent is not None and not _under(_feet(made[0].shapes), floor).all():
            return f"partly off {want.parent}"
    if there:
        names = [s.name for s in there.values() for _ in range(len(s.shapes))]
        room = np.array([TOUCH if n == stands_on else -want.clearance for n in names])
        near = max(overlap.APART, want.clearance)
        deep = _deepest(together([m.shapes for m in made]), together([s.shapes for s in there.values()]), near)  # fmt: skip
        if (deep > room).any():
            return f"in or too near to {names[int((deep - room).argmax())]}"
    return made


def scatter(things: list[tuple[str, dict]], wants: list[Want], world, stream, plan: dict | None = None) -> dict[str, dict]:  # fmt: skip
    """A pose for every thing of ``wants``, in their order but what they stand on first. ``things`` are all of the
    scene's in normal form, those of ``wants`` without a pose. ``stream(name)`` gives the function a thing's numbers in
    [0, 1) are drawn with. What comes back is, by name, what to write into the spec: a ``place``, or ``pos`` and
    ``quat``. ``plan`` is the floor plan with the rooms they are wanted in, whose walls are among the things: nothing is
    put in front of its doors and windows. SpecError names the thing that fits nowhere in :data:`PLACES` tries, and what was in the way."""
    from pi_embodied_services.scenes import rooms

    free = [(n, box_between(a, b)) for n, a, b in (rooms.kept_free(plan) if plan else [])]  # fmt: skip
    alone = [copy.copy(t) for _, t in things]
    where = {t["name"]: w for w, t in things}
    by_name = {t["name"]: t for t in alone}
    late = {w.name for w in wants}
    riders = {w.name: _riders(w.name, alone, late) - {w.name} for w in wants}
    waiting = late.union(*riders.values())
    still = [t for t in alone if t["name"] not in waiting]
    base._settle([(where[t["name"]], t) for t in still])
    there = {t["name"]: solid(t, where[t["name"]]) for t in still}
    out, left = {}, list(wants)
    while left:
        want = next((w for w in left if w.how in ("room", "wall") or w.parent in (None, "world") or w.parent in there), None)  # fmt: skip
        if want is None:
            raise SpecError(f"variants.scatter goes in a circle: {', '.join(w.name for w in left)} stand on each other")  # fmt: skip
        left.remove(want)
        # Those on it in the order they are stood there.
        group, names = [], {want.name}
        while more := [by_name[n] for n in riders[want.name] if n not in names and by_name[n]["place"]["parent"] in names]:  # fmt: skip
            group += sorted(more, key=lambda t: t["name"])
            names |= {t["name"] for t in more}
        parent, room = None, None
        if want.how in ("room", "wall"):
            room = rooms.inner(plan, want.parent) if plan else None
            if room is None:
                raise SpecError(f"variants.scatter puts {want.name} in {want.parent}, which is no room of the scene")  # fmt: skip
            if want.height is not None and not is_held(by_name[want.name]):
                raise SpecError(f"variants.scatter hangs {want.name} at a wall, where only what is fixed stays")  # fmt: skip
        elif want.parent in there:
            parent = there[want.parent].thing
        draw, why = stream(want.name), collections.Counter()
        for _ in range(PLACES):
            given, thing = _draw(want, by_name[want.name], parent, world, draw, room)
            got = _try(want, there, group, given, thing, world, free)
            if isinstance(got, list):
                there |= {s.name: s for s in got}
                out[want.name] = given
                break
            why[got] += 1
        else:
            said = {"box": "in its box", "room": f"in the room {want.parent}", "wall": f"at a wall of the room {want.parent}"}  # fmt: skip
            place = said.get(want.how, f"{want.how} {want.parent}")
            found = ", ".join(f"{n} {reason}" for reason, n in why.most_common(3))
            raise SpecError(f"{want.name} fits nowhere {place} in {PLACES} tries: {found}")  # fmt: skip
    return out
