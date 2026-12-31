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
:data:`MAX_ASSETS` (in a spec of version 2 :data:`MAX_WIDE_ASSETS`), each as

    {"name": "cupboard", "pos": [0.5, 0.0, 0.0], "quat": [1, 0, 0, 0], "spec": {<an asset spec>}}

``spec`` is the whole asset (``asset_spec.py`` states its format and validates it), so a scene stays
a function of its own text: a reference to a file or a record is the launcher's to resolve before
the spec gets here. ``pos`` and ``quat`` are the pose of the asset's root link; a ``standing`` asset is
free, a ``mounted`` one fixed there. A name is unique among the bodies and the assets, and every
link must lie inside the world with the asset's joints at rest. Meshes and textures are not part of
this version.

A spec whose ``version`` is 2 (:data:`WIDE`) may say more, each of it left out at will. One of version 1 is
read as it always was, and refuses these keys:

- an asset is given by ``"asset": "<SHA-256>"`` instead of ``spec``: a record of the asset store
  (``asset_store.py``), whose shapes may be mesh files of that store (``asset_record.py``). ``joints`` puts its
  joints somewhere else than at their rest, by name;
- ``robot`` is an asset too, written as one, and one of a scene's at most. It brings no controller: nothing
  drives its joints;
- ``cameras`` are at most :data:`MAX_CAMERAS`, each

      {"name": "front", "pos": [1, 0, 0.8], "look_at": [0, 0, 0.3], "fovy": 45, "size": [640, 480]}

  in the world, or with ``"on": "<asset or robot>/<link>"`` in that link's frame. ``quat`` takes the place of
  ``look_at``, which is the world's. A camera looks along its own -z with +y up, as MuJoCo's do;
- ``lights`` are at most :data:`MAX_LIGHTS`, each

      {"name": "lamp", "pos": [0, 0, 2], "look_at": [0, 0, 0], "rgb": [0.7, 0.7, 0.7], "parallel": false, "shadow": true}

  beside the light a renderer has at its camera anyway. ``parallel`` rays come from everywhere, as the sun's do;
- a body, an asset or the robot may say what it stands on or in, instead of a pose:

      {"name": "cup", "place": {"on": "table", "at": [0.1, 0], "yaw": 0.5}, "geoms": [...]}

  ``on`` or ``in`` names a body, an asset, the robot, or the ``world`` (its ground). The thing is turned by its
  ``quat``, then by ``yaw`` about the vertical, its frame's origin is put ``at`` that far from the parent's origin
  along the parent's own x and y, and it is let down from above to the highest shape of the parent under it, by
  the boxes around their shapes (:func:`_seat`); ``part`` names the one link of an asset that counts. With ``in``
  it must end inside the parent's box and with ``on`` its lowest point above the parent's middle. With a ``pos``
  as well the pose is kept, and refused when it is not such a one;
- a geom of a body and the ``ground`` may have a ``material``, one or more of

      {"texture": "<SHA-256>", "tile": 0.5, "roughness": 0.8, "metallic": 0}

  ``texture`` is a picture of the asset store (``picture.py``). It is repeated every ``tile`` metres, or covers each
  face once when that is left out (``skin.py``), and multiplied by ``rgba``, which is then white by default. What
  collides stays the geom itself. ``roughness`` and ``metallic`` are 0 to 1, and for a renderer that knows them;
- ``floor_plan`` are rooms with walls, doors and windows (``rooms.py``).

A spec with ``variants`` is a template of many scenes and none itself (``variants.py``).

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
#: The format that also has mesh assets, a robot, cameras, lights, places, materials and rooms.
WIDE = 2
#: The longest spec text taken.
SPEC_BYTES = 256 << 10
MAX_BODIES = 64
MAX_GEOMS = 8
#: Articulated assets in one scene.
MAX_ASSETS = 8
#: The same in one of version 2, where everything a place holds may be an asset.
MAX_WIDE_ASSETS = 64
MAX_CAMERAS = 16
MAX_LIGHTS = 8
#: The shapes that collide in a scene of version 2, all together.
MAX_SHAPES = 1024
#: Degrees a camera sees upright, and the pixels of its picture along an edge.
FOVY = (1.0, 170.0)
PIXELS = (16, 4096)
#: Metres a pose that is given may be off the place it is said to have.
PLACE_TOL = 5e-3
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
#: Metres after which a texture is there again.
TILE = (1e-3, 100.0)
IDENTITY = (1.0, 0.0, 0.0, 0.0)


class SpecError(ValueError):
    """The spec is refused; the message names the field and what is wrong with it."""


@dataclass(frozen=True)
class Scene:
    """A validated spec in normal form: what :func:`validate` returns and the compiler takes."""

    spec: dict
    #: The digests of the asset store's files it is made of; none for a spec of version 1.
    files: tuple[str, ...] = ()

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

    @property
    def robot(self) -> dict | None:
        return self.spec.get("robot")

    @property
    def cameras(self) -> list[dict]:
        return self.spec.get("cameras", [])

    @property
    def lights(self) -> list[dict]:
        return self.spec.get("lights", [])

    @property
    def plan(self) -> dict | None:
        """The floor plan in normal form (``rooms.read``)."""
        return self.spec.get("floor_plan")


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
    if geom["type"] == "mesh":
        # A piece is not centred on its frame: the box is the vertices' own.
        turn, turned = _matrix(body["quat"]), _matrix(_mul(body["quat"], geom["quat"]))
        low, high = [], []
        for i in range(3):
            centre = body["pos"][i] + sum(turn[i][j] * geom["pos"][j] for j in range(3))
            a, b, c = turned[i]
            along = [a * x + b * y + c * z for x, y, z in geom["points"]]
            low.append(centre + min(along))
            high.append(centre + max(along))
        return low, high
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


def _material(value, where: str, store, files: set[str]) -> dict:
    """What a surface looks like; the texture is read and checked, and its digest added to ``files``."""
    from pi_embodied_services.scenes import picture

    _object(value, where, (), ("texture", "tile", "roughness", "metallic"))
    if not {"texture", "roughness", "metallic"} & set(value):
        raise SpecError(f"{where} says nothing: it needs a texture, a roughness or a metallic")  # fmt: skip
    if "tile" in value and "texture" not in value:
        raise SpecError(f"{where}.tile is a texture's, and there is none")
    if "texture" in value:
        if store is None:
            raise SpecError(f"{where}.texture is a file of the asset store, and no store was named")  # fmt: skip
        digest = value["texture"]
        # The things of one scene that are painted with the same picture have it read once.
        if not isinstance(digest, str) or digest not in store.pictures:
            raw = store.get(digest, picture.PICTURE_BYTES, f"{where}.texture")
            picture.check(raw, f"{where}.texture {digest}")
            store.pictures.add(digest)
        files.add(digest)
    share = lambda key: _number(value[key], f"{where}.{key}", 0.0, 1.0) if key in value else None  # noqa: E731  # fmt: skip
    return {
        "texture": value.get("texture"),
        "tile": _number(value["tile"], f"{where}.tile", *TILE) if "tile" in value else None,
        "roughness": share("roughness"),
        "metallic": share("metallic"),
    }  # fmt: skip


def painter(store, files: set[str]):
    """What reads the materials of a spec whose files are in ``store``, and notes them in ``files``."""
    return lambda value, where: _material(value, where, store, files)


def _geom(value, where: str, paint=None) -> dict:
    kind = value.get("type") if isinstance(value, dict) else None
    if not isinstance(kind, str) or kind not in GEOMS:
        raise SpecError(f"{where}.type must be one of {', '.join(GEOMS)}")
    _object(
        value,
        where,
        ("type", *GEOMS[kind]),
        ("pos", "quat", "mass", "density", "friction", "rgba", *(("material",) if paint else ())),
    )  # fmt: skip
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
    plain = DEFAULT_RGBA
    if "material" in value:
        out["material"] = paint(value["material"], f"{where}.material")
        # A picture is shown in its own colours unless another is asked for.
        plain = (1.0,) * 4 if out["material"]["texture"] else plain
    out["rgba"] = _vector(value.get("rgba", list(plain)), f"{where}.rgba", 4, 0.0, 1.0)
    return out


def _place(value, where: str) -> dict:
    _object(value, where, (), ("on", "in", "at", "yaw", "part"))
    if ("on" in value) == ("in" in value):
        raise SpecError(f"{where} needs on or in, one of them")
    how = "on" if "on" in value else "in"
    parent = value[how]
    if parent != "world":
        parent = _name(parent, f"{where}.{how}")
    elif how == "in" or "part" in value:
        raise SpecError(f"{where}: on the world is on its ground, which has no inside and no part")  # fmt: skip
    return {
        "how": how,
        "parent": parent,
        "at": _vector(value.get("at", [0, 0]), f"{where}.at", 2, -1e3, 1e3),
        "yaw": _number(value.get("yaw", 0.0), f"{where}.yaw", -2 * math.pi, 2 * math.pi),
        "part": _name(value["part"], f"{where}.part") if "part" in value else None,
    }  # fmt: skip


def _pose(value: dict, where: str) -> dict:
    """The pose of a thing of a version 2 spec: ``pos`` is None until :func:`_settle` has found its place."""
    place = _place(value["place"], f"{where}.place") if "place" in value else None
    if "pos" not in value and place is None:
        raise SpecError(f"{where} needs pos, or a place")
    pos = value.get("pos")
    return {
        "pos": None
        if "pos" not in value
        else _vector(pos, f"{where}.pos", 3, -1e3, 1e3),  # fmt: skip
        "quat": _quat(value.get("quat", list(IDENTITY)), f"{where}.quat"),
        "place": place,
    }


def _body(value, where: str, wide: bool = False, paint=None) -> dict:
    _object(
        value,
        where,
        ("name", "geoms") if wide else ("name", "pos", "geoms"),
        ("pos", "quat", "fixed", "place") if wide else ("quat", "fixed"),
    )
    fixed = value.get("fixed", False)
    if not isinstance(fixed, bool):
        raise SpecError(f"{where}.fixed must be true or false")
    geoms = value["geoms"]
    if not isinstance(geoms, list) or not 1 <= len(geoms) <= MAX_GEOMS:
        raise SpecError(f"{where}.geoms must be a list of 1 to {MAX_GEOMS} geoms")
    return {
        "name": _name(value["name"], f"{where}.name"),
        **(
            _pose(value, where)
            if wide
            else {
                "pos": _vector(value["pos"], f"{where}.pos", 3, -1e3, 1e3),
                "quat": _quat(value.get("quat", list(IDENTITY)), f"{where}.quat"),
            }
        ),
        "fixed": fixed,
        "geoms": [_geom(g, f"{where}.geoms[{i}]", paint) for i, g in enumerate(geoms)],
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


def _placed(value, where: str, store, files: set[str]) -> dict:
    """An asset or the robot of a version 2 spec: ``spec``'s normal form with its joints where the scene has them."""
    from pi_embodied_services.scenes import asset_spec

    _object(
        value, where, ("name",), ("spec", "asset", "pos", "quat", "place", "joints")
    )
    if ("spec" in value) == ("asset" in value):
        raise SpecError(f"{where} needs spec or asset, one of them")
    if "spec" in value:
        asset = asset_spec.validate(value["spec"], f"{where}.spec.", store)
    else:
        asset = asset_spec.fetch(value["asset"], f"{where}.asset", store)
    files.update(asset.files)
    joints = value.get("joints", {})
    if not isinstance(joints, dict):
        raise SpecError(f"{where}.joints must be an object of a number to a joint")
    known = {j["name"]: j for j in asset.spec["joints"] if j["type"] != "fixed"}
    at = {}
    for name, given in joints.items():
        if name not in known:
            raise SpecError(
                f"{where}.joints has {str(name)[:40]!r}, which is no joint of it that moves"
            )
        span = known[name]["range"] or (-4 * math.pi, 4 * math.pi)
        at[name] = _number(given, f"{where}.joints.{name}", *span)
    moved = [
        {**j, "rest": at[j["name"]]} if j["name"] in at else j
        for j in asset.spec["joints"]
    ]
    return {
        "name": _name(value["name"], f"{where}.name"),
        **_pose(value, where),
        "spec": {**asset.spec, "joints": moved},
    }


def _camera(value, where: str) -> dict:
    _object(value, where, ("name", "pos"), ("quat", "look_at", "fovy", "size", "on"))
    if ("quat" in value) == ("look_at" in value):
        raise SpecError(f"{where} needs quat or look_at, one of them")
    pos = _vector(value["pos"], f"{where}.pos", 3, -1e3, 1e3)
    on = value.get("on")
    if on is not None:
        if not isinstance(on, str) or on.count("/") != 1:
            raise SpecError(f"{where}.on must be <asset or robot>/<link>")
        if "look_at" in value:
            raise SpecError(f"{where} moves with a link: it needs quat, in the link's frame, and no look_at")  # fmt: skip
        on = [_name(part, f"{where}.on") for part in on.split("/")]
    size = value.get("size", [640, 480])
    if (
        not isinstance(size, list)
        or len(size) != 2
        or any(type(n) is not int or not PIXELS[0] <= n <= PIXELS[1] for n in size)
    ):
        raise SpecError(f"{where}.size must be two whole numbers of pixels in [{PIXELS[0]}, {PIXELS[1]}]")  # fmt: skip
    if "quat" in value:
        quat = _quat(value["quat"], f"{where}.quat")
    else:
        quat = _looking(pos, _vector(value["look_at"], f"{where}.look_at", 3, -1e3, 1e3), where)  # fmt: skip
    return {
        "name": _name(value["name"], f"{where}.name"),
        "pos": pos,
        "quat": quat,
        "fovy": _number(value.get("fovy", 45.0), f"{where}.fovy", *FOVY),
        "size": list(size),
        "on": on,
    }


def _light(value, where: str) -> dict:
    _object(value, where, ("name", "pos", "look_at"), ("rgb", "parallel", "shadow"))
    pos = _vector(value["pos"], f"{where}.pos", 3, -1e3, 1e3)
    at = _vector(value["look_at"], f"{where}.look_at", 3, -1e3, 1e3)
    way = [a - p for a, p in zip(at, pos)]
    far = math.sqrt(sum(c * c for c in way))
    if far < 1e-6:
        raise SpecError(f"{where}.look_at is where the light is")
    for key in ("parallel", "shadow"):
        if not isinstance(value.get(key, False), bool):
            raise SpecError(f"{where}.{key} must be true or false")
    return {
        "name": _name(value["name"], f"{where}.name"),
        "pos": pos,
        "dir": [c / far + 0.0 for c in way],
        "rgb": _vector(value.get("rgb", [0.7, 0.7, 0.7]), f"{where}.rgb", 3, 0.0, 1.0),
        "parallel": value.get("parallel", False),
        "shadow": value.get("shadow", True),
    }


def _looking(eye, at, where: str) -> list[float]:
    """The rotation of a camera at ``eye`` that looks at ``at`` with the world's z up in its picture."""
    away = [e - a for e, a in zip(eye, at)]
    far = math.sqrt(sum(c * c for c in away))
    if far < 1e-6:
        raise SpecError(f"{where}.look_at is where the camera is")
    z = [c / far for c in away]
    flat = math.hypot(z[0], z[1])
    # Straight up or down there is no upright: the picture's up is then the world's y.
    x = [-z[1] / flat, z[0] / flat, 0.0] if flat > 1e-9 else [1.0, 0.0, 0.0]
    # From x to its place about the vertical, then up or down about the picture's own x.
    turn = math.atan2(x[1], x[0]) / 2
    tilt = math.atan2(flat, z[2]) / 2 if flat > 1e-9 else (0.0 if z[2] > 0 else math.pi / 2)  # fmt: skip
    q = _mul((math.cos(turn), 0.0, 0.0, math.sin(turn)), (math.cos(tilt), math.sin(tilt), 0.0, 0.0))  # fmt: skip
    return [c + 0.0 for c in q]


def boxes_of(thing: dict, pose: dict | None = None):
    """The boxes of a body's or an asset's shapes at its pose, or at ``pose``, each as ``(link or None, low, high)``."""
    from pi_embodied_services.scenes import asset_spec

    pose = pose or thing
    if "geoms" in thing:
        return [(None, *world_box(pose, g)) for g in thing["geoms"]]
    found = asset_spec.rest_boxes(thing["spec"], pose["pos"], pose["quat"])
    return [(link, low, high) for link, _, low, high in found]


def _bounds(boxes):
    return (
        [min(b[1][k] for b in boxes) for k in range(3)],
        [max(b[2][k] for b in boxes) for k in range(3)],
    )


def _seat(thing: dict, parent: dict | None, where: str) -> None:
    """Give a thing with a ``place`` its pose, or hold the one it has to it. By the boxes around the shapes: a
    support that is tilted or round is taken for its box, so what stands on it starts a little above it."""
    place = thing["place"]
    given = thing["pos"]
    turn = (math.cos(place["yaw"] / 2), 0.0, 0.0, math.sin(place["yaw"] / 2))
    quat = [c + 0.0 for c in _mul(turn, thing["quat"])] if place["yaw"] else thing["quat"]  # fmt: skip
    if given is None:
        x, y = place["at"]
        if parent is not None:
            rows = _matrix(parent["quat"])
            x, y = (parent["pos"][i] + rows[i][0] * x + rows[i][1] * y for i in range(2))  # fmt: skip
        given = [x + 0.0, y + 0.0, 0.0]
    elif place["yaw"] or place["at"] != [0.0, 0.0]:
        raise SpecError(f"{where} gives a pos, and a place with at or yaw: the pose is one of them")  # fmt: skip
    pose = {"pos": given, "quat": quat}
    own = boxes_of(thing, pose)
    floor, name = [(None, [-math.inf, -math.inf, 0.0], [math.inf, math.inf, 0.0])], "the ground"  # fmt: skip
    if parent is not None:
        name = parent["name"]
        floor = boxes_of(parent)
        if place["part"] is not None:
            if place["part"] not in {link for link, *_ in floor}:
                raise SpecError(f"{where}.place.part {place['part']} is no link of {name} with a shape")  # fmt: skip
            floor = [b for b in floor if b[0] == place["part"]]
    # How far the thing goes up for each of its shapes to clear each one under it.
    ups = [
        high[2] - lo[2]
        for _, lo, hi in own
        for _, low, high in floor
        if all(lo[k] < high[k] and low[k] < hi[k] for k in (0, 1))
    ]
    if not ups:
        raise SpecError(f"{where} is over no shape of {name}: it would stand on nothing there")  # fmt: skip
    up = max(ups)
    if thing["pos"] is not None:
        if abs(up) > PLACE_TOL:
            raise SpecError(
                f"{where} is said to be {place['how']} {name}, and its pos is {abs(up):.3g} m too "
                f"{'low' if up > 0 else 'high'} for that: leave pos out to have it put there"
            )
        up = 0.0
    thing["pos"] = [given[0], given[1], given[2] + up]
    thing["quat"] = quat
    if parent is None:
        return
    lo, hi = _bounds(boxes_of(thing))
    low, high = _bounds(floor)
    if place["how"] == "in":
        out = [k for k in (0, 1) if lo[k] < low[k] - INSIDE_TOL or hi[k] > high[k] + INSIDE_TOL]  # fmt: skip
        if out or lo[2] >= high[2] - INSIDE_TOL:
            raise SpecError(f"{where} is not in {name}: it stands on top of it, or sticks out at its side")  # fmt: skip
    elif lo[2] < (low[2] + high[2]) / 2:
        raise SpecError(f"{where} is not on {name} but in it: its lowest point is under the middle")  # fmt: skip


def _settle(things: list[tuple[str, dict]]) -> None:
    """Seat every thing that has a place, parents first; ``things`` are the spec's own with their field's name."""
    by_name = {thing["name"]: thing for _, thing in things}
    waiting = [(where, thing) for where, thing in things if thing["place"]]
    for where, thing in waiting:
        parent = thing["place"]["parent"]
        if parent != "world" and parent not in by_name:
            raise SpecError(f"{where}.place names {parent}, which is not in the scene")
    left = {thing["name"] for _, thing in waiting}
    while waiting:
        ready = [(w, t) for w, t in waiting if t["place"]["parent"] not in left]
        if not ready:
            raise SpecError(f"places go in a circle: {', '.join(sorted(left))} stand on each other")  # fmt: skip
        for where, thing in ready:
            _seat(thing, by_name.get(thing["place"]["parent"]), where)
            left.discard(thing["name"])
        waiting = [(w, t) for w, t in waiting if t["name"] in left]


def validate(value, store=None) -> Scene:
    """The spec ``value`` (a parsed JSON object) in normal form; SpecError when it is refused. ``store`` is the
    ``asset_store.AssetStore`` with the files a version 2 spec names."""
    from pi_embodied_services.scenes import asset_spec, rooms

    wide = isinstance(value, dict) and type(value.get("version")) is int and value["version"] == WIDE  # fmt: skip
    if wide and "variants" in value:
        raise SpecError("the spec has variants: draw them first (scenes.variants), each is a spec of its own")  # fmt: skip
    # The things of one scene share what is read of the store.
    store = store.for_one_scene() if wide and store is not None else store
    _object(
        value,
        "the spec",
        ("version", "name", "world", "bodies"),
        (
            "description",
            "ground",
            "assets",
            *(("robot", "cameras", "lights", "floor_plan") if wide else ()),
        ),
    )
    version = value["version"]
    if not wide and (
        isinstance(version, bool) or version != FORMAT or not isinstance(version, int)
    ):
        raise SpecError(f"version must be {FORMAT}, or {WIDE} for the wider format")
    description = _text(value.get("description", ""), "description")
    assets = value.get("assets", [])
    most = MAX_WIDE_ASSETS if wide else MAX_ASSETS
    if not isinstance(assets, list) or len(assets) > most:
        raise SpecError(f"assets must be a list of at most {most} assets")
    world = _object(value["world"], "world", ("size",), ("gravity",))
    size = _vector(world["size"], "world.size", 3, *WORLD_SIZE)
    gravity = _vector(
        world.get("gravity", list(DEFAULT_GRAVITY)),
        "world.gravity",
        3,
        -GRAVITY,
        GRAVITY,
    )
    ground = _object(value.get("ground", {}), "ground", (), ("friction", "rgba", *(("material",) if wide else ())))  # fmt: skip
    bodies = value["bodies"]
    # A scene of assets alone is one too, where assets may be anything.
    least = 0 if wide and (assets or "robot" in value) else 1
    if not isinstance(bodies, list) or not least <= len(bodies) <= MAX_BODIES:
        raise SpecError(f"bodies must be a list of {least} to {MAX_BODIES} bodies")
    files: set[str] = set()
    paint = painter(store, files) if wide else None
    out = {
        "version": version,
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
        "bodies": [_body(b, f"bodies[{i}]", wide, paint) for i, b in enumerate(bodies)],
        "assets": [
            _placed(a, f"assets[{i}]", store, files)
            if wide
            else _asset(a, f"assets[{i}]")
            for i, a in enumerate(assets)
        ],
    }
    if wide:
        out["robot"] = _placed(value["robot"], "robot", store, files) if "robot" in value else None  # fmt: skip
        # Said only of a scene that has them, so that the normal form of any other is what it was.
        if "material" in ground:
            look = out["ground"]["material"] = paint(ground["material"], "ground.material")  # fmt: skip
            if look["texture"] and "rgba" not in ground:
                out["ground"]["rgba"] = [1.0] * 4
        if "floor_plan" in value:
            out["floor_plan"] = rooms.read(value["floor_plan"], paint)
        _widened(out, value.get("cameras", []), value.get("lights", []))
    seen: set[str] = set()
    low = (-size[0] / 2, -size[1] / 2, 0.0)
    high = (size[0] / 2, size[1] / 2, size[2])
    for i, body in enumerate(out["bodies"]):
        if body["name"] in seen:
            raise SpecError(f"bodies[{i}].name {body['name']} is used twice")
        seen.add(body["name"])
        for j, geom in enumerate(body["geoms"]):
            _inside(world_box(body, geom), low, high, f"bodies[{i}].geoms[{j}]")
    for i, room in enumerate(out["floor_plan"]["rooms"] if "floor_plan" in out else ()):
        body, corners = room["body"], ([*room["low"], 0.0], [*room["high"], 0.0])
        for box in [corners, *(world_box(body, g) for g in body["geoms"])]:
            _inside(box, low, high, f"floor_plan.rooms[{i}] {room['name']}")
    placed = [(f"assets[{i}]", asset) for i, asset in enumerate(out["assets"])]
    if out.get("robot"):
        placed.append(("robot", out["robot"]))
    for where, asset in placed:
        if asset["name"] in seen:
            raise SpecError(f"{where}.name {asset['name']} is used twice")
        seen.add(asset["name"])
        for link, j, lo, hi in asset_spec.rest_boxes(asset["spec"], asset["pos"], asset["quat"]):  # fmt: skip
            _inside((lo, hi), low, high, f"{where}'s link {link}, geoms[{j}],")
    return Scene(out, tuple(sorted(files)))


def _widened(out: dict, cameras, lights) -> None:
    """What only a version 2 spec has: the lights, the cameras, and the poses of what has a place."""
    if not isinstance(lights, list) or len(lights) > MAX_LIGHTS:
        raise SpecError(f"lights must be a list of at most {MAX_LIGHTS} lights")
    out["lights"] = [_light(v, f"lights[{i}]") for i, v in enumerate(lights)]
    if len({v["name"] for v in out["lights"]}) != len(lights):
        raise SpecError("lights has a name twice")
    if not isinstance(cameras, list) or len(cameras) > MAX_CAMERAS:
        raise SpecError(f"cameras must be a list of at most {MAX_CAMERAS} cameras")
    out["cameras"] = [_camera(c, f"cameras[{i}]") for i, c in enumerate(cameras)]
    robot = [("robot", out["robot"])] if out["robot"] else []
    assets = [(f"assets[{i}]", a) for i, a in enumerate(out["assets"])]
    names: set[str] = set()
    for i, camera in enumerate(out["cameras"]):
        if camera["name"] in names:
            raise SpecError(f"cameras[{i}].name {camera['name']} is used twice")
        names.add(camera["name"])
        if camera["on"] is not None:
            thing, link = camera["on"]
            held = next((a for _, a in assets + robot if a["name"] == thing), None)
            if held is None or link not in {part["name"] for part in held["spec"]["links"]}:  # fmt: skip
                raise SpecError(f"cameras[{i}].on names {thing}/{link}, which is no link of an asset or the robot")  # fmt: skip
    shapes = [len(b["geoms"]) for b in out["bodies"]]
    shapes += [len(k["geoms"]) for _, a in assets + robot for k in a["spec"]["links"]]
    shapes += [len(r["body"]["geoms"]) for r in out.get("floor_plan", {"rooms": []})["rooms"]]  # fmt: skip
    if sum(shapes) > MAX_SHAPES:
        raise SpecError(f"the scene has {sum(shapes)} shapes that collide; at most {MAX_SHAPES} are taken")  # fmt: skip
    _settle([*((f"bodies[{i}]", b) for i, b in enumerate(out["bodies"])), *assets, *robot])  # fmt: skip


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


def load(text: str | bytes, store=None) -> Scene:
    """A spec's text (UTF-8 JSON, at most :data:`SPEC_BYTES`) as a :class:`Scene`; SpecError otherwise. ``store`` as
    for :func:`validate`."""
    return validate(parse(text, SPEC_BYTES), store)
