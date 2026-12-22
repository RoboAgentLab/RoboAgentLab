"""A scene spec or an asset spec compiled to MJCF (``infra/gen_scene``, ``infra/gen_asset``), and the
reader of a compiled scene.

:func:`to_mjcf` writes the MuJoCo model of a validated spec (``spec.Scene``). It writes every element
and attribute itself, from the spec's numbers and names: no text of the spec is passed through, and
the model it writes has no ``include``, no mesh or texture, no plugin, no actuator, sensor or
keyframe. What it writes is the ground plane, one body per spec body (a free joint unless the body
is fixed) with its primitive geoms, the gravity, a fixed timestep, and two ``custom`` numbers that
say what the file is: the format and the world's size. The same spec gives the same bytes: numbers
are written as Python's shortest text that reads back as the same double, in the spec's order.

An articulated asset (``asset_spec.py``) is written by the same functions, alone (:func:`asset_mjcf`)
or placed in a scene: its root is a body (with a free joint when it stands, none when it is
mounted), each other link a body inside its parent's with one limited ``hinge`` or ``slide``. A link
is made where its joint's ``rest`` puts it and the joint's ``ref`` is that position, so the model's
own reference pose is the asset at rest and a joint reads in the spec's numbers. An asset's names go
into a scene behind the name it is placed under and a slash (``cupboard/door``), which no name of a
spec holds. A model with an asset in it turns MuJoCo's parent-child contact filter off: with the
filter a door would pass through the case of a standing cabinet and not through a mounted one's,
since MuJoCo lifts it for a parent that is fixed to the world. A scene without assets has no such
line, and compiles to the bytes it always did.

The spec's validation is what keeps a model's text out of the simulator; the writer escapes every
attribute as well, so a name that got past validation would still be an attribute's value and not
markup.

:func:`read_scene` is the other direction, for whoever is handed a ``scene.xml`` (the audit, the
environment): it takes only a file made of the elements and attributes this compiler writes, in the
shape it writes them, and refuses anything else, so a hand-edited scene cannot bring in a file, a
mesh or a plugin either.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from xml.sax.saxutils import quoteattr

from pi_embodied_services.scenes import asset_spec
from pi_embodied_services.scenes.asset_spec import Asset
from pi_embodied_services.scenes.spec import (
    DEFAULT_FRICTION,
    DEFAULT_GRAVITY,
    DEFAULT_GROUND_RGBA,
    FORMAT,
    IDENTITY,
    MAX_ASSETS,
    MAX_BODIES,
    MAX_GEOMS,
    Scene,
)

#: The simulation step of every compiled scene, in seconds.
TIMESTEP = 0.002
#: The ground plane's geom, and the custom numbers that mark a compiled scene.
GROUND = "pi_ground"
FORMAT_KEY = "pi_scene_format"
WORLD_KEY = "pi_scene_world"
#: The version of the asset compiler: it changes whenever the same asset spec would give other bytes.
ASSET_COMPILER = 1
ASSET_KEY = "pi_asset_format"
#: The free joint of a standing asset's root; no joint of a spec can be called this.
ASSET_ROOT = "pi_root"
#: How firmly an asset's joints hold their limits and their dry friction (``solimplimit`` and
#: ``solimpfriction``). With MuJoCo's defaults (0.9 to 0.95) both give: a lid its friction should hold
#: open sinks by 0.09 rad/s, and a light part is pushed far past the end of its range.
_FIRM_LIMIT = (0.99, 0.999, 0.001)
_FIRM_FRICTION = (0.999, 0.999, 0.001)
#: What stands between the name an asset is placed under and its own elements' names.
SEPARATOR = "/"
#: Torsional and rolling friction of every geom (MuJoCo's defaults): the spec gives the sliding one.
_OTHER_FRICTION = (0.005, 0.0001)
#: The longest scene file read back.
SCENE_BYTES = 4 << 20


#: What MuJoCo may take for the contacts of an asset that is held (``asset_mjcf``). The checks turn its ``noslip`` solver
#: on, whose matrix has a number for every two rows of them: by its own choice of 14 MB there is room for some 330
#: contacts, and with more it goes on without any, and without the joints' stops. What is not used costs nothing.
HELD_MEMORY = "256M"


class SceneError(ValueError):
    """A scene file is not one this compiler wrote."""


def _num(x: float) -> str:
    return repr(float(x))


def _nums(xs) -> str:
    return " ".join(_num(x) for x in xs)


def _tag(name: str, attrs: dict[str, str], close: bool = True) -> str:
    inner = "".join(f" {key}={quoteattr(value)}" for key, value in attrs.items())
    return f"<{name}{inner}{'/' if close else ''}>"


def _size(geom: dict) -> list[float]:
    """MuJoCo's ``size`` of a geom: half sizes, from the spec's whole dimensions."""
    if geom["type"] == "box":
        return [s / 2 for s in geom["size"]]
    if geom["type"] == "sphere":
        return [geom["radius"]]
    if geom["type"] in ("cylinder", "capsule"):
        return [geom["radius"], geom["length"] / 2]
    raise ValueError(f"no such geom type: {str(geom['type'])[:40]!r}")


def _geom_tag(name: str, geom: dict) -> str:
    weight = "mass" if "mass" in geom else "density"
    return _tag(
        "geom",
        {
            "name": name,
            "type": geom["type"],
            "size": _nums(_size(geom)),
            "pos": _nums(geom["pos"]),
            "quat": _nums(geom["quat"]),
            weight: _num(geom[weight]),
            "friction": _nums((geom["friction"], *_OTHER_FRICTION)),
            "rgba": _nums(geom["rgba"]),
        },
    )


def _ground_tag(size, ground: dict) -> str:
    return _tag(
        "geom",
        {
            "name": GROUND,
            "type": "plane",
            # A plane's third size is its rendered grid's spacing; it collides everywhere.
            "size": _nums((size[0] / 2, size[1] / 2, 0.05)),
            "friction": _nums((ground["friction"], *_OTHER_FRICTION)),
            "rgba": _nums(ground["rgba"]),
        },
    )


def _option_lines(gravity, assets: bool) -> list[str]:
    attrs = {"timestep": _num(TIMESTEP), "gravity": _nums(gravity)}
    if not assets:
        return ["\t" + _tag("option", attrs)]
    return [
        "\t" + _tag("option", attrs, close=False),
        "\t\t" + _tag("flag", {"filterparent": "disable"}),
        "\t</option>",
    ]


def _asset_lines(asset: dict, prefix: str, pos, quat, free: bool) -> list[str]:
    """The bodies of a normal-form asset with its root at ``pos`` and ``quat``, names behind ``prefix``."""
    lines, open_at = [], []
    for link, joint, depth in asset_spec.walk(asset):
        while len(open_at) > depth:
            lines.append("\t" * (1 + len(open_at)) + "</body>")
            open_at.pop()
        pad = "\t" * (2 + depth)
        at = (pos, quat) if joint is None else asset_spec.joint_pose(joint)
        lines.append(
            pad
            + _tag(
                "body",
                {
                    "name": prefix + link["name"],
                    "pos": _nums(at[0]),
                    "quat": _nums(at[1]),
                },
                close=False,
            )
        )
        open_at.append(link["name"])
        if joint is not None:
            lines.append(
                pad
                + "\t"
                + _tag(
                    "joint",
                    {
                        "name": prefix + joint["name"],
                        "type": joint["type"],
                        "axis": _nums(joint["axis"]),
                        "limited": "true",
                        "range": _nums(joint["range"]),
                        "ref": _num(joint["rest"]),
                        "damping": _num(joint["damping"]),
                        "frictionloss": _num(joint["friction_loss"]),
                        "solimplimit": _nums(_FIRM_LIMIT),
                        "solimpfriction": _nums(_FIRM_FRICTION),
                    },
                )
            )
        elif free:
            lines.append(pad + "\t" + _tag("freejoint", {"name": prefix + ASSET_ROOT}))
        for i, geom in enumerate(link["geoms"]):
            lines.append(pad + "\t" + _geom_tag(f"{prefix}{link['name']}_{i}", geom))
    while open_at:
        lines.append("\t" * (1 + len(open_at)) + "</body>")
        open_at.pop()
    return lines


def asset_mjcf(asset: Asset, hold: bool = False) -> str:
    """The MJCF text of a validated asset by itself, at rest. A standing asset is free on a ground plane
    with its lowest point on the ground; a mounted one is fixed with its root at the origin, and there
    is no ground. With ``hold`` a standing one is fixed where it stands, for a check that pushes its
    joints and not the whole, and MuJoCo gets :data:`HELD_MEMORY`. TypeError for anything that is not ``asset_spec.validate``'s result."""
    if not isinstance(asset, Asset):
        raise TypeError(
            "asset_mjcf takes a validated asset (asset_spec.validate or asset_spec.load)"
        )
    s = asset.spec
    pos = (0.0, 0.0, 0.0)
    ground = []
    if asset.standing:
        low, high = asset_spec.extent(s)
        pos = (0.0, 0.0, -low[2] + 0.0)
        side = 2.0 + 4 * max(abs(c) for c in (*low[:2], *high[:2]))
        plain = {"friction": DEFAULT_FRICTION, "rgba": DEFAULT_GROUND_RGBA}
        ground = ["\t\t" + _ground_tag((side, side), plain)]
    lines = [
        _tag("mujoco", {"model": s["name"]}, close=False),
        "\t" + _tag("compiler", {"angle": "radian"}),
        *(["\t" + _tag("size", {"memory": HELD_MEMORY})] if hold else []),
        *_option_lines(DEFAULT_GRAVITY, True),
        "\t<custom>",
        "\t\t" + _tag("numeric", {"name": ASSET_KEY, "data": _num(asset_spec.FORMAT)}),
        "\t</custom>",
        "\t<worldbody>",
        *ground,
        *_asset_lines(s, "", pos, IDENTITY, asset.standing and not hold),
        "\t</worldbody>",
        "</mujoco>",
        "",
    ]
    return "\n".join(lines)


def check_asset_file(raw: bytes, asset: Asset) -> None:
    """SceneError unless ``raw`` is, byte for byte, what this compiler writes for ``asset``."""
    if raw != asset_mjcf(asset).encode("utf-8"):
        raise SceneError(
            f"the file is not the compiler's model of the asset {asset.name}: the spec compiles to other bytes"
        )


def to_mjcf(scene: Scene) -> str:
    """The MJCF text of a validated spec. TypeError for anything that is not ``spec.validate``'s result."""
    if not isinstance(scene, Scene):
        raise TypeError("to_mjcf takes a validated spec (spec.validate or spec.load)")
    s = scene.spec
    x, y, z = s["world"]["size"]
    lines = [
        _tag("mujoco", {"model": s["name"]}, close=False),
        "\t" + _tag("compiler", {"angle": "radian"}),
        *_option_lines(s["world"]["gravity"], bool(s["assets"])),
        "\t<custom>",
        "\t\t" + _tag("numeric", {"name": FORMAT_KEY, "data": _num(FORMAT)}),
        "\t\t" + _tag("numeric", {"name": WORLD_KEY, "data": _nums((x, y, z))}),
        "\t</custom>",
        "\t<worldbody>",
        "\t\t" + _ground_tag((x, y), s["ground"]),
    ]
    for body in s["bodies"]:
        lines.append(
            "\t\t"
            + _tag(
                "body",
                {
                    "name": body["name"],
                    "pos": _nums(body["pos"]),
                    "quat": _nums(body["quat"]),
                },
                close=False,
            )
        )
        if not body["fixed"]:
            lines.append("\t\t\t" + _tag("freejoint", {"name": body["name"]}))
        for i, geom in enumerate(body["geoms"]):
            lines.append("\t\t\t" + _geom_tag(f"{body['name']}_{i}", geom))
        lines.append("\t\t</body>")
    for asset in s["assets"]:
        lines += _asset_lines(
            asset["spec"],
            asset["name"] + SEPARATOR,
            asset["pos"],
            asset["quat"],
            asset["spec"]["mount"] == "standing",
        )
    lines += ["\t</worldbody>", "</mujoco>", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Reading a compiled scene back

_NAME = re.compile(r"[a-z][a-z0-9_]{0,40}\Z")
#: An asset's element: the name it is placed under, the separator, the element's own.
_ASSET_NAME = re.compile(r"([a-z][a-z0-9_]{0,31})/([a-z][a-z0-9_]{0,40})\Z")
_FLOAT = re.compile(r"-?(\d+\.\d+|\d+)(e[+-]?\d+)?\Z")
_GEOM = ("name", "type", "size", "pos", "quat", "friction", "rgba")


def _floats(text: str, n: int | tuple[int, ...], what: str) -> list[float]:
    parts = text.split(" ")
    counts = (n,) if isinstance(n, int) else n
    if len(parts) not in counts or not all(_FLOAT.match(p) for p in parts):
        raise SceneError(f"{what} is not {' or '.join(map(str, counts))} numbers")
    out = [float(p) for p in parts]
    if not all(math.isfinite(v) for v in out):
        raise SceneError(f"{what} is not finite")
    return out


def _element(el, tag: str, attrs: tuple[str, ...], optional: tuple[str, ...] = ()):
    if el.tag != tag:
        raise SceneError(
            f"the scene has a <{str(el.tag)[:40]}> where the compiler writes <{tag}>"
        )
    extra = [k for k in el.attrib if k not in attrs and k not in optional]
    missing = [k for k in attrs if k not in el.attrib]
    if extra or missing:
        raise SceneError(
            f"<{tag}> has attributes the compiler does not write, or lacks some: "
            f"{', '.join(str(k)[:40] for k in (*extra, *missing))}"
        )
    if (el.text or "").strip() or (el.tail or "").strip():
        raise SceneError(f"<{tag}> carries text")
    return el


def _children(el, n: int | None = None) -> list:
    kids = list(el)
    if n is not None and len(kids) != n:
        raise SceneError(
            f"<{el.tag}> has {len(kids)} elements where the compiler writes {n}"
        )
    return kids


def _geom_of(el, plane: bool, names: re.Pattern = _NAME) -> None:
    _element(el, "geom", _GEOM if not plane else ("name", "type", "size", "friction", "rgba"),
             () if plane else ("mass", "density"))  # fmt: skip
    if not names.match(el.attrib["name"]):
        raise SceneError("a geom's name is not one the compiler writes")
    kinds = {"plane": 3} if plane else {"box": 3, "sphere": 1, "cylinder": 2, "capsule": 2}  # fmt: skip
    if el.attrib["type"] not in kinds:
        raise SceneError("a geom's type is not one the compiler writes")
    _floats(el.attrib["size"], kinds[el.attrib["type"]], "a geom's size")
    _floats(el.attrib["friction"], 3, "a geom's friction")
    _floats(el.attrib["rgba"], 4, "a geom's rgba")
    if not plane:
        _floats(el.attrib["pos"], 3, "a geom's pos")
        _floats(el.attrib["quat"], 4, "a geom's quat")
        if ("mass" in el.attrib) == ("density" in el.attrib):
            raise SceneError("a geom has not exactly one of mass and density")
        for key in ("mass", "density"):
            if key in el.attrib:
                _floats(el.attrib[key], 1, f"a geom's {key}")


def _asset_of(root, seen: set) -> dict:
    """What an asset's root body says of it: ``{name, root, links, joints, free}``, with every link and
    joint by its name in the model. ``seen`` are the names placed so far."""
    m = _ASSET_NAME.match(root.attrib.get("name", ""))
    if not m or m[1] in seen:
        raise SceneError("an asset's name is not one the compiler writes, or is there twice")  # fmt: skip
    name = m[1]
    seen.add(name)
    links: list[str] = []
    joints: list[str] = []
    free = False
    front = [root]
    while front:
        body = front.pop(0)
        _element(body, "body", ("name", "pos", "quat"))
        own = _ASSET_NAME.match(body.attrib["name"])
        if not own or own[1] != name or own[0] in links:
            raise SceneError(f"a link of the asset {name} is not named after it, or is there twice")  # fmt: skip
        links.append(own[0])
        if len(links) > asset_spec.MAX_LINKS:
            raise SceneError(f"the asset {name} has more than {asset_spec.MAX_LINKS} links")  # fmt: skip
        _floats(body.attrib["pos"], 3, "a link's pos")
        _floats(body.attrib["quat"], 4, "a link's quat")
        kids = _children(body)
        if body is root:
            free = bool(kids) and kids[0].tag == "freejoint"
            if free:
                joint = _element(kids.pop(0), "freejoint", ("name",))
                _children(joint, 0)
                if joint.attrib["name"] != f"{name}{SEPARATOR}{ASSET_ROOT}":
                    raise SceneError(f"the free joint of the asset {name} is not its root's")  # fmt: skip
        else:
            if not kids:
                raise SceneError(f"the link {own[0]} has no joint")
            joint = _element(
                kids.pop(0),
                "joint",
                ("name", "type", "axis", "limited", "range", "ref", "damping", "frictionloss", "solimplimit", "solimpfriction"),
            )  # fmt: skip
            _children(joint, 0)
            named = _ASSET_NAME.match(joint.attrib["name"])
            if not named or named[1] != name or named[0] in joints:
                raise SceneError(f"a joint of the asset {name} is not named after it, or is there twice")  # fmt: skip
            if joint.attrib["type"] not in asset_spec.JOINTS or joint.attrib["limited"] != "true":  # fmt: skip
                raise SceneError(f"the joint {named[0]} is not a limited hinge or slide")  # fmt: skip
            for key, n in (("axis", 3), ("range", 2), ("ref", 1), ("damping", 1), ("frictionloss", 1), ("solimplimit", 3), ("solimpfriction", 3)):  # fmt: skip
                _floats(joint.attrib[key], n, f"a joint's {key}")
            joints.append(named[0])
        geoms = [k for k in kids if k.tag == "geom"]
        if kids[: len(geoms)] != geoms or not 1 <= len(geoms) <= MAX_GEOMS:
            raise SceneError(f"the link {own[0]} has not 1 to {MAX_GEOMS} geoms before its links")  # fmt: skip
        for i, geom in enumerate(geoms):
            _geom_of(geom, plane=False, names=_ASSET_NAME)
            _children(geom, 0)
            if geom.attrib["name"] != f"{own[0]}_{i}":
                raise SceneError("a geom is not named after its link")
        front += kids[len(geoms) :]
    if not joints:
        raise SceneError(f"the asset {name} has no joint")
    return {"name": name, "root": links[0], "links": links, "joints": joints, "free": free}  # fmt: skip


def read_scene(text: str | bytes) -> tuple[ET.Element, dict]:
    """A compiled scene's root element, and what it says of itself: ``{name, world, gravity, bodies, assets}``
    with ``world`` the three sizes, ``bodies`` each body's name and whether it is free, in order, and
    ``assets`` each articulated asset's name, root, links and joints (their names in the model).
    SceneError when the text is not a scene this compiler wrote."""
    raw = text.encode("utf-8") if isinstance(text, str) else text
    if len(raw) > SCENE_BYTES:
        raise SceneError(
            f"the scene is {len(raw)} bytes; at most {SCENE_BYTES} are read"
        )
    # The compiler writes no declaration, doctype, comment or processing instruction: without them a
    # parser is handed no entity to expand and no file to fetch.
    if b"<!" in raw or b"<?" in raw:
        raise SceneError("the scene holds a declaration, a doctype or a comment")
    try:
        root = ET.fromstring(raw.decode("utf-8"))
    except (ET.ParseError, UnicodeDecodeError, ValueError):
        raise SceneError("the scene is not well-formed XML") from None
    _element(root, "mujoco", ("model",))
    if not _NAME.match(root.attrib["model"]):
        raise SceneError("the scene's name is not one the compiler writes")
    compiler, option, custom, worldbody = _children(root, 4)
    if _element(compiler, "compiler", ("angle",)).attrib["angle"] != "radian":
        raise SceneError("the scene's angles are not radians")
    _children(compiler, 0)
    _element(option, "option", ("timestep", "gravity"))
    if _floats(option.attrib["timestep"], 1, "the timestep") != [TIMESTEP]:
        raise SceneError(f"the scene's timestep is not the compiler's {TIMESTEP}")
    gravity = _floats(option.attrib["gravity"], 3, "the gravity")
    _element(custom, "custom", ())
    form, world = _children(custom, 2)
    for el, key in ((form, FORMAT_KEY), (world, WORLD_KEY)):
        _children(_element(el, "numeric", ("name", "data")), 0)
        if el.attrib["name"] != key:
            raise SceneError(f"the scene's custom numbers are not {FORMAT_KEY} and {WORLD_KEY}")  # fmt: skip
    if _floats(form.attrib["data"], 1, FORMAT_KEY) != [float(FORMAT)]:
        raise SceneError(f"the scene is not of format {FORMAT}")
    size = _floats(world.attrib["data"], 3, WORLD_KEY)
    _element(worldbody, "worldbody", ())
    ground, *rest = _children(worldbody) or [None]
    if ground is None:
        raise SceneError("the scene has no ground")
    _geom_of(ground, plane=True)
    _children(ground, 0)
    if ground.attrib["name"] != GROUND:
        raise SceneError("the scene's first geom is not the ground")
    # The spec's bodies come first, then the assets, whose names alone hold a separator.
    first = next((i for i, b in enumerate(rest) if SEPARATOR in b.attrib.get("name", "")), len(rest))  # fmt: skip
    rest, placed = rest[:first], rest[first:]
    if len(placed) > MAX_ASSETS:
        raise SceneError(f"the scene has {len(placed)} assets, not at most {MAX_ASSETS}")  # fmt: skip
    # The contact flag goes with assets: a scene with none has no such element.
    for flag in _children(option, 1 if placed else 0):
        _children(_element(flag, "flag", ("filterparent",)), 0)
        if flag.attrib["filterparent"] != "disable":
            raise SceneError("the scene's contact flag is not the compiler's")
    if not 1 <= len(rest) <= MAX_BODIES:
        raise SceneError(f"the scene has {len(rest)} bodies, not 1 to {MAX_BODIES}")
    bodies, seen = [], set()
    for body in rest:
        _element(body, "body", ("name", "pos", "quat"))
        name = body.attrib["name"]
        if not _NAME.match(name) or name in seen:
            raise SceneError("a body's name is not one the compiler writes, or is there twice")  # fmt: skip
        seen.add(name)
        _floats(body.attrib["pos"], 3, "a body's pos")
        _floats(body.attrib["quat"], 4, "a body's quat")
        kids = _children(body)
        free = bool(kids) and kids[0].tag == "freejoint"
        if free:
            joint = _element(kids.pop(0), "freejoint", ("name",))
            _children(joint, 0)
            if joint.attrib["name"] != name:
                raise SceneError("a free joint is not named after its body")
        if not 1 <= len(kids) <= MAX_GEOMS:
            raise SceneError(f"the body {name} has {len(kids)} geoms, not 1 to {MAX_GEOMS}")  # fmt: skip
        for i, geom in enumerate(kids):
            _geom_of(geom, plane=False)
            _children(geom, 0)
            if geom.attrib["name"] != f"{name}_{i}":
                raise SceneError("a geom is not named after its body")
        bodies.append({"name": name, "free": free})
    assets = [_asset_of(el, seen) for el in placed]
    return root, {
        "name": root.attrib["model"],
        "world": size,
        "gravity": gravity,
        "bodies": bodies,
        "assets": assets,
    }
