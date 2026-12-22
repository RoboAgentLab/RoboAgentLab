"""The scene spec (``infra/gen_scene``): one JSON object a model or an operator writes, and its validation.

    {
      "version": 1,
      "name": "two_blocks",
      "description": "A block and a ball on the ground.",
      "world": {"size": [2.0, 2.0, 1.0], "gravity": [0, 0, -9.81]},
      "ground": {"friction": 1.0, "rgba": [0.8, 0.8, 0.8, 1]},
      "bodies": [
        {"name": "block", "pos": [0.3, 0.0, 0.05], "fixed": false,
         "geoms": [{"type": "box", "size": [0.1, 0.1, 0.1], "mass": 0.2, "friction": 0.8,
                    "rgba": [0.8, 0.2, 0.2, 1]}]},
        {"name": "ball", "pos": [-0.3, 0.0, 0.05],
         "geoms": [{"type": "sphere", "radius": 0.05, "density": 500}]}
      ],
      "assets": []
    }

Lengths are metres and whole dimensions, not MuJoCo's half sizes (the compiler converts): a box's
``size`` is its three edge lengths, a sphere has a ``radius``, a cylinder and a capsule a ``radius``
and a ``length`` (a capsule's is its straight part: it is ``length + 2 * radius`` from tip to tip).
A ``quat`` is ``[w, x, y, z]``, MuJoCo's order. The world is the box ``size`` names, centred on the
origin in x and y and standing on the ground plane z = 0; every geom must lie inside it. A body is
free (a free joint) unless ``fixed``; a geom's pose is in its body's frame; a geom has a ``mass`` (kg)
or a ``density`` (kg/m^3), not both, and water's density when it names neither.

Validation is strict, because the spec is the only thing of a model's that reaches the simulator:
an unknown key is refused at every level, as are a name that is not ``[a-z][a-z0-9_]{0,31}`` (or is
the environment's: ``world``, anything starting ``pi_``), a duplicate name or JSON key, a number
that is not finite or is outside its bounds, more than :data:`MAX_BODIES` bodies or
:data:`MAX_GEOMS` geoms in one, and a geom that reaches outside the world. ``version`` is
:data:`FORMAT`.

``assets`` (it may be left out) places articulated objects (``infra/gen_asset``), at most
:data:`MAX_ASSETS`, each as

    {"name": "cupboard", "pos": [0.5, 0.0, 0.0], "quat": [1, 0, 0, 0], "spec": {<an asset spec>}}

``spec`` is the whole asset (``asset_spec.py`` states its format and validates it), so a scene stays
a function of its own text: a reference to a file or a record is the launcher's to resolve before
the spec gets here. ``pos`` and ``quat`` are the pose of the asset's root link; a ``standing`` asset is
free, a ``mounted`` one fixed there. A name is unique among the bodies and the assets, and every
link must lie inside the world with the asset's joints at rest. Meshes and textures are not part of
the format.

:func:`load` reads a spec's text and :func:`validate` a parsed object; both return a
:class:`Scene`, the normal form the compiler takes (every default filled in, every number a float,
every quaternion of unit length), or raise :class:`SpecError` naming the field.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

#: The spec format this module reads (the spec's ``version``).
FORMAT = 1
#: The longest spec text taken.
SPEC_BYTES = 256 << 10
MAX_BODIES = 64
MAX_GEOMS = 8
#: Articulated assets in one scene.
MAX_ASSETS = 8
#: A body's or a scene's name.
NAME = re.compile(r"[a-z][a-z0-9_]{0,31}\Z")
#: Names the compiler and the environment give their own elements.
RESERVED_PREFIX = "pi_"
RESERVED = ("world",)
#: The one free-text field: plain words and punctuation, nothing a markup or a path is written with.
TEXT = re.compile(r"[A-Za-z0-9 .,;:()+=%_-]{0,400}\Z")
#: Each geom type's dimensions.
GEOMS = {
    "box": ("size",),
    "sphere": ("radius",),
    "cylinder": ("radius", "length"),
    "capsule": ("radius", "length"),
}
#: Bounds (inclusive) of the numbers a spec gives.
WORLD_SIZE = (0.1, 20.0)
GRAVITY = 20.0
DIMENSION = (0.002, 10.0)
MASS = (1e-4, 1e4)
DENSITY = (1.0, 3e4)
FRICTION = (0.0, 10.0)
#: How far a quaternion's length may be from 1 (it is normalised); a rounded one is taken, a wrong one is not.
QUAT_TOL = 1e-3
#: Slack of the inside-the-world test: a box standing on the ground touches z = 0 up to rounding.
INSIDE_TOL = 1e-9
DEFAULT_GRAVITY = (0.0, 0.0, -9.81)
DEFAULT_DENSITY = 1000.0
DEFAULT_FRICTION = 1.0
DEFAULT_GROUND_RGBA = (0.8, 0.8, 0.8, 1.0)
DEFAULT_RGBA = (0.5, 0.5, 0.5, 1.0)
IDENTITY = (1.0, 0.0, 0.0, 0.0)


class SpecError(ValueError):
    """The spec is refused; the message names the field and what is wrong with it."""


@dataclass(frozen=True)
class Scene:
    """A validated spec in normal form: what :func:`validate` returns and the compiler takes."""

    spec: dict

    @property
    def name(self) -> str:
        return self.spec["name"]

    @property
    def world(self) -> tuple[float, float, float]:
        return tuple(self.spec["world"]["size"])

    @property
    def bodies(self) -> list[dict]:
        return self.spec["bodies"]

    @property
    def assets(self) -> list[dict]:
        return self.spec["assets"]


def _object(value, where: str, required: tuple[str, ...], optional: tuple[str, ...]):
    if not isinstance(value, dict):
        raise SpecError(f"{where} must be an object")
    for key in value:
        if key not in required and key not in optional:
            raise SpecError(
                f"{where} has the unknown key {str(key)[:40]!r}; its keys are "
                f"{', '.join((*required, *optional))}"
            )
    for key in required:
        if key not in value:
            raise SpecError(f"{where} needs {key}")
    return value


def _number(value, where: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SpecError(f"{where} must be a number")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number):
        raise SpecError(f"{where} must be a finite number")
    if not low <= number <= high:
        raise SpecError(f"{where} must be in [{low:g}, {high:g}], not {number:g}")
    # A negative zero is the same number and would be other bytes in the compiled scene.
    return number + 0.0


def _vector(value, where: str, n: int, low: float, high: float) -> list[float]:
    if not isinstance(value, list) or len(value) != n:
        raise SpecError(f"{where} must be a list of {n} numbers")
    return [_number(v, f"{where}[{i}]", low, high) for i, v in enumerate(value)]


def _quat(value, where: str) -> list[float]:
    q = _vector(value, where, 4, -1.0 - QUAT_TOL, 1.0 + QUAT_TOL)
    norm = math.sqrt(sum(c * c for c in q))
    if abs(norm - 1.0) > QUAT_TOL:
        raise SpecError(
            f"{where} must be a unit quaternion [w, x, y, z]; its length is {norm:g}"
        )
    return [c / norm for c in q]


def _name(value, where: str) -> str:
    if not isinstance(value, str) or not NAME.match(value):
        raise SpecError(
            f"{where} must be a name of lower-case letters, digits and underscores that starts "
            "with a letter, at most 32 long"
        )
    if value in RESERVED or value.startswith(RESERVED_PREFIX):
        raise SpecError(
            f"{where} is {value}: world and names starting {RESERVED_PREFIX} are the environment's own"
        )
    return value


def _text(value, where: str) -> str:
    if not isinstance(value, str) or not TEXT.match(value):
        raise SpecError(
            f"{where} must be at most 400 characters of letters, digits, spaces and . , ; : ( ) + = % _ -"
        )
    return value


def _mul(a, b):
    """The quaternion product ``a * b`` (``[w, x, y, z]``)."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def _matrix(q):
    """The rotation matrix of a unit quaternion, as three rows."""
    w, x, y, z = q
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
        (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
        (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
    )


def half_extents(geom: dict, rows) -> tuple[float, float, float]:
    """Half the size of a geom's axis-aligned box in a frame where its rotation is ``rows``."""
    if geom["type"] == "sphere":
        return (geom["radius"],) * 3
    if geom["type"] == "box":
        return tuple(
            sum(abs(row[j]) * geom["size"][j] / 2 for j in range(3)) for row in rows
        )
    # A cylinder and a capsule lie along their own z axis: the frame's share of it is each row's third entry.
    half, r = geom["length"] / 2, geom["radius"]
    if geom["type"] == "capsule":
        return tuple(abs(row[2]) * half + r for row in rows)
    return tuple(
        abs(row[2]) * half + r * math.sqrt(max(0.0, 1 - row[2] ** 2)) for row in rows
    )


def world_box(body: dict, geom: dict):
    """A geom's axis-aligned box in the world, as ``(low, high)``, at the pose the spec gives its body."""
    rows = _matrix(body["quat"])
    centre = [
        body["pos"][i] + sum(rows[i][j] * geom["pos"][j] for j in range(3))
        for i in range(3)
    ]
    half = half_extents(geom, _matrix(_mul(body["quat"], geom["quat"])))
    return (
        [c - h for c, h in zip(centre, half)],
        [c + h for c, h in zip(centre, half)],
    )


def _geom(value, where: str) -> dict:
    kind = value.get("type") if isinstance(value, dict) else None
    if not isinstance(kind, str) or kind not in GEOMS:
        raise SpecError(f"{where}.type must be one of {', '.join(GEOMS)}")
    _object(
        value,
        where,
        ("type", *GEOMS[kind]),
        ("pos", "quat", "mass", "density", "friction", "rgba"),
    )
    out: dict = {"type": kind}
    for key in GEOMS[kind]:
        out[key] = (
            _vector(value[key], f"{where}.{key}", 3, *DIMENSION)
            if key == "size"
            else _number(value[key], f"{where}.{key}", *DIMENSION)
        )
    out["pos"] = _vector(value.get("pos", [0, 0, 0]), f"{where}.pos", 3, -1e3, 1e3)
    out["quat"] = _quat(value.get("quat", list(IDENTITY)), f"{where}.quat")
    if "mass" in value and "density" in value:
        raise SpecError(f"{where} gives a mass and a density: one of them")
    if "mass" in value:
        out["mass"] = _number(value["mass"], f"{where}.mass", *MASS)
    else:
        out["density"] = _number(
            value.get("density", DEFAULT_DENSITY), f"{where}.density", *DENSITY
        )
    out["friction"] = _number(
        value.get("friction", DEFAULT_FRICTION), f"{where}.friction", *FRICTION
    )
    out["rgba"] = _vector(
        value.get("rgba", list(DEFAULT_RGBA)), f"{where}.rgba", 4, 0.0, 1.0
    )
    return out


def _body(value, where: str) -> dict:
    _object(value, where, ("name", "pos", "geoms"), ("quat", "fixed"))
    fixed = value.get("fixed", False)
    if not isinstance(fixed, bool):
        raise SpecError(f"{where}.fixed must be true or false")
    geoms = value["geoms"]
    if not isinstance(geoms, list) or not 1 <= len(geoms) <= MAX_GEOMS:
        raise SpecError(f"{where}.geoms must be a list of 1 to {MAX_GEOMS} geoms")
    return {
        "name": _name(value["name"], f"{where}.name"),
        "pos": _vector(value["pos"], f"{where}.pos", 3, -1e3, 1e3),
        "quat": _quat(value.get("quat", list(IDENTITY)), f"{where}.quat"),
        "fixed": fixed,
        "geoms": [_geom(g, f"{where}.geoms[{i}]") for i, g in enumerate(geoms)],
    }


def _asset(value, where: str) -> dict:
    # The asset spec is written with this module's own checks, so it can only be imported from inside one.
    from pi_embodied_services.scenes import asset_spec

    _object(value, where, ("name", "pos", "spec"), ("quat",))
    return {
        "name": _name(value["name"], f"{where}.name"),
        "pos": _vector(value["pos"], f"{where}.pos", 3, -1e3, 1e3),
        "quat": _quat(value.get("quat", list(IDENTITY)), f"{where}.quat"),
        "spec": asset_spec.validate(value["spec"], f"{where}.spec.").spec,
    }


def validate(value) -> Scene:
    """The spec ``value`` (a parsed JSON object) in normal form; SpecError when it is refused."""
    from pi_embodied_services.scenes import asset_spec

    _object(
        value,
        "the spec",
        ("version", "name", "world", "bodies"),
        ("description", "ground", "assets"),
    )
    version = value["version"]
    if isinstance(version, bool) or version != FORMAT or not isinstance(version, int):
        raise SpecError(f"version must be {FORMAT}: the one format this reader takes")
    description = _text(value.get("description", ""), "description")
    assets = value.get("assets", [])
    if not isinstance(assets, list) or len(assets) > MAX_ASSETS:
        raise SpecError(f"assets must be a list of at most {MAX_ASSETS} assets")
    world = _object(value["world"], "world", ("size",), ("gravity",))
    size = _vector(world["size"], "world.size", 3, *WORLD_SIZE)
    gravity = _vector(
        world.get("gravity", list(DEFAULT_GRAVITY)),
        "world.gravity",
        3,
        -GRAVITY,
        GRAVITY,
    )
    ground = _object(value.get("ground", {}), "ground", (), ("friction", "rgba"))
    bodies = value["bodies"]
    if not isinstance(bodies, list) or not 1 <= len(bodies) <= MAX_BODIES:
        raise SpecError(f"bodies must be a list of 1 to {MAX_BODIES} bodies")
    out = {
        "version": FORMAT,
        "name": _name(value["name"], "name"),
        "description": description,
        "world": {"size": size, "gravity": gravity},
        "ground": {
            "friction": _number(
                ground.get("friction", DEFAULT_FRICTION), "ground.friction", *FRICTION
            ),
            "rgba": _vector(
                ground.get("rgba", list(DEFAULT_GROUND_RGBA)), "ground.rgba", 4, 0, 1
            ),
        },
        "bodies": [_body(b, f"bodies[{i}]") for i, b in enumerate(bodies)],
        "assets": [_asset(a, f"assets[{i}]") for i, a in enumerate(assets)],
    }
    seen: set[str] = set()
    low = (-size[0] / 2, -size[1] / 2, 0.0)
    high = (size[0] / 2, size[1] / 2, size[2])
    for i, body in enumerate(out["bodies"]):
        if body["name"] in seen:
            raise SpecError(f"bodies[{i}].name {body['name']} is used twice")
        seen.add(body["name"])
        for j, geom in enumerate(body["geoms"]):
            _inside(world_box(body, geom), low, high, f"bodies[{i}].geoms[{j}]")
    for i, asset in enumerate(out["assets"]):
        if asset["name"] in seen:
            raise SpecError(f"assets[{i}].name {asset['name']} is used twice")
        seen.add(asset["name"])
        for link, j, lo, hi in asset_spec.rest_boxes(asset["spec"], asset["pos"], asset["quat"]):  # fmt: skip
            _inside((lo, hi), low, high, f"assets[{i}]'s link {link}, geoms[{j}],")
    return Scene(out)


def _inside(box, low, high, what: str) -> None:
    lo, hi = box
    for axis in range(3):
        if lo[axis] < low[axis] - INSIDE_TOL or hi[axis] > high[axis] + INSIDE_TOL:
            raise SpecError(
                f"{what} reaches outside the world along {'xyz'[axis]}: it spans "
                f"[{lo[axis]:g}, {hi[axis]:g}] and the world [{low[axis]:g}, {high[axis]:g}]"
            )


def _constant(name: str):
    raise SpecError(f"the spec is not JSON: {name} is no JSON number")


def _pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise SpecError(f"the spec gives the key {key[:40]!r} twice in one object")
        out[key] = value
    return out


def parse(text: str | bytes, limit: int):
    """A spec's text (UTF-8 JSON, at most ``limit`` bytes) as a value nobody has checked yet; SpecError
    when it is no JSON, holds a number JSON has not, or gives a key twice."""
    raw = text.encode("utf-8") if isinstance(text, str) else text
    if len(raw) > limit:
        raise SpecError(f"the spec is {len(raw)} bytes; at most {limit} are taken")
    try:
        return json.loads(
            raw.decode("utf-8"), parse_constant=_constant, object_pairs_hook=_pairs
        )
    except UnicodeDecodeError:
        raise SpecError("the spec is not UTF-8 text") from None
    except RecursionError:
        raise SpecError("the spec is nested too deeply") from None
    except ValueError as e:
        if isinstance(e, SpecError):
            raise
        raise SpecError(f"the spec is not JSON: {e}") from None


def load(text: str | bytes) -> Scene:
    """A spec's text (UTF-8 JSON, at most :data:`SPEC_BYTES`) as a :class:`Scene`; SpecError otherwise."""
    return validate(parse(text, SPEC_BYTES))
