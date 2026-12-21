"""A scene spec compiled to MJCF (``infra/gen_scene``), and the reader of what was compiled.

:func:`to_mjcf` writes the MuJoCo model of a validated spec (``spec.Scene``). It writes every element
and attribute itself, from the spec's numbers and names: no text of the spec is passed through, and
the model it writes has no ``include``, no mesh or texture, no plugin, no actuator, sensor or
keyframe. What it writes is the ground plane, one body per spec body (a free joint unless the body
is fixed) with its primitive geoms, the gravity, a fixed timestep, and two ``custom`` numbers that
say what the file is: the format and the world's size. The same spec gives the same bytes: numbers
are written as Python's shortest text that reads back as the same double, in the spec's order.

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

from pi_embodied_services.scenes.spec import FORMAT, MAX_BODIES, MAX_GEOMS, Scene

#: The simulation step of every compiled scene, in seconds.
TIMESTEP = 0.002
#: The ground plane's geom, and the custom numbers that mark a compiled scene.
GROUND = "pi_ground"
FORMAT_KEY = "pi_scene_format"
WORLD_KEY = "pi_scene_world"
#: Torsional and rolling friction of every geom (MuJoCo's defaults): the spec gives the sliding one.
_OTHER_FRICTION = (0.005, 0.0001)
#: The longest scene file read back.
SCENE_BYTES = 4 << 20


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


def to_mjcf(scene: Scene) -> str:
    """The MJCF text of a validated spec. TypeError for anything that is not ``spec.validate``'s result."""
    if not isinstance(scene, Scene):
        raise TypeError("to_mjcf takes a validated spec (spec.validate or spec.load)")
    s = scene.spec
    x, y, z = s["world"]["size"]
    lines = [
        _tag("mujoco", {"model": s["name"]}, close=False),
        "\t" + _tag("compiler", {"angle": "radian"}),
        "\t"
        + _tag(
            "option",
            {"timestep": _num(TIMESTEP), "gravity": _nums(s["world"]["gravity"])},
        ),
        "\t<custom>",
        "\t\t" + _tag("numeric", {"name": FORMAT_KEY, "data": _num(FORMAT)}),
        "\t\t" + _tag("numeric", {"name": WORLD_KEY, "data": _nums((x, y, z))}),
        "\t</custom>",
        "\t<worldbody>",
        "\t\t"
        + _tag(
            "geom",
            {
                "name": GROUND,
                "type": "plane",
                # A plane's third size is its rendered grid's spacing; it collides everywhere.
                "size": _nums((x / 2, y / 2, 0.05)),
                "friction": _nums((s["ground"]["friction"], *_OTHER_FRICTION)),
                "rgba": _nums(s["ground"]["rgba"]),
            },
        ),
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
            weight = "mass" if "mass" in geom else "density"
            lines.append(
                "\t\t\t"
                + _tag(
                    "geom",
                    {
                        "name": f"{body['name']}_{i}",
                        "type": geom["type"],
                        "size": _nums(_size(geom)),
                        "pos": _nums(geom["pos"]),
                        "quat": _nums(geom["quat"]),
                        weight: _num(geom[weight]),
                        "friction": _nums((geom["friction"], *_OTHER_FRICTION)),
                        "rgba": _nums(geom["rgba"]),
                    },
                )
            )
        lines.append("\t\t</body>")
    lines += ["\t</worldbody>", "</mujoco>", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Reading a compiled scene back

_NAME = re.compile(r"[a-z][a-z0-9_]{0,40}\Z")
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


def _geom_of(el, plane: bool) -> None:
    _element(el, "geom", _GEOM if not plane else ("name", "type", "size", "friction", "rgba"),
             () if plane else ("mass", "density"))  # fmt: skip
    if not _NAME.match(el.attrib["name"]):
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


def read_scene(text: str | bytes) -> tuple[ET.Element, dict]:
    """A compiled scene's root element, and what it says of itself: ``{name, world, gravity, bodies}``
    with ``world`` the three sizes and ``bodies`` each body's name and whether it is free, in order.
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
    _children(option, 0)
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
    return root, {
        "name": root.attrib["model"],
        "world": size,
        "gravity": gravity,
        "bodies": bodies,
    }
