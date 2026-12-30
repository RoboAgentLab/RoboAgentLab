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

A version 2 scene (``spec.WIDE``) says so in its format number, and may have more: meshes, visuals, a link's
own inertia, links held fixed, joints without an end, cameras, lights, and pairs of links that do not touch. A mesh
is written as numbers, read from the asset store by its digest and checked before (``asset_record.py``): a
piece that collides as its vertices, whose hull MuJoCo makes itself, and one that is only seen with its
triangles too. So the model still names no file, and is whole without the store: but for its textures.

A texture is the one thing MuJoCo takes from a file only. The model names each ``<SHA-256>.png``, which the scene job
puts beside it; :func:`textures_of` says which they are, and :func:`unpainted` gives the same model without them, for
whoever simulates and draws nothing. A material goes on a geom as it is, but where it has a texture, a primitive gets a
skin (``skin.py``): a visual of its own shape, ``<body>/skin_<n>``, while the geom itself is hidden. The walls of a
room are a fixed body ``pi_room_<name>``, with a visual ``pi_room_<name>/floor`` where its floor has a look of its own.

The spec's validation is what keeps a model's text out of the simulator; the writer escapes every
attribute as well, so a name that got past validation would still be an attribute's value and not
markup.

:func:`read_scene` is the other direction, for whoever is handed a ``scene.xml`` (the audit, the
environment): it takes only a file made of the elements and attributes this compiler writes, in the
shape it writes them, and refuses anything else, so a hand-edited scene cannot bring in a file or a
plugin either, a mesh only as numbers in a scene of version 2, and a texture only as a file beside it that is named by
its SHA-256.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from xml.sax.saxutils import quoteattr

from pi_embodied_services.scenes import asset_record, asset_spec, rooms
from pi_embodied_services.scenes.asset_spec import Asset
from pi_embodied_services.scenes.skin import skin
from pi_embodied_services.scenes.spec import (
    DEFAULT_FRICTION,
    DEFAULT_GRAVITY,
    DEFAULT_GROUND_RGBA,
    FORMAT,
    IDENTITY,
    MAX_ASSETS,
    MAX_BODIES,
    MAX_CAMERAS,
    MAX_GEOMS,
    MAX_LIGHTS,
    MAX_WIDE_ASSETS,
    WIDE,
    Scene,
    SpecError,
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
#: The longest scene file read back; the compiler writes none that is longer.
SCENE_BYTES = 32 << 20
#: The custom text that names the robot among a scene's assets.
ROBOT_KEY = "pi_scene_robot"
#: The geom groups of a link that has visuals: MuJoCo's viewer shows the first and hides the second.
SEEN, HIDDEN = "2", "3"
#: What the skins of a body's geoms are called after its name, and the materials and skins of a model.
SKIN = "skin_"
MATERIAL = "pi_material_"
SKINS = "pi_skin"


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


class _Meshes:
    """The meshes of one model, each written once: by its digest, its scale and whether it is seen. And its materials and
    their textures."""

    def __init__(self):
        self.names: dict[tuple, str] = {}
        self.lines: list[str] = []
        self.materials: dict[tuple, str] = {}
        self.textures: dict[str, None] = {}

    def material(self, look: dict, rgba) -> dict[str, str]:
        """The attribute that gives a geom this look. MuJoCo takes a geom's colour for unsaid when it is its default, a
        grey, so the material has it as well."""
        key = (look["texture"], look["tile"] if look.get("plane") else None, look["roughness"], look["metallic"], tuple(rgba))  # fmt: skip
        if look["texture"]:
            self.textures[look["texture"]] = None
        return {"material": self.materials.setdefault(key, f"{MATERIAL}{len(self.materials)}")}  # fmt: skip

    def _painted(self) -> list[str]:
        lines = ["\t\t" + _tag("texture", {"name": d, "type": "2d", "file": f"{d}.png"}) for d in self.textures]  # fmt: skip
        for (texture, tile, roughness, metallic, rgba), name in self.materials.items():
            attrs = {"name": name, "rgba": _nums(rgba)}
            if texture:
                attrs["texture"] = texture
            if tile:
                attrs |= {"texuniform": "true", "texrepeat": _nums((1 / tile, 1 / tile))}  # fmt: skip
            for key, value in (("roughness", roughness), ("metallic", metallic)):
                if value is not None:
                    attrs[key] = _num(value)
            lines.append("\t\t" + _tag("material", attrs))
        return lines

    def name(self, shape: dict) -> str:
        key = (shape["mesh"], tuple(shape["scale"]), "faces" in shape)
        if "uv" in shape:
            # Two skins are one when they are the same to the last number.
            key = (*key, shape["points"], shape["uv"])
        if key not in self.names:
            self.names[key] = f"{shape['mesh']}_{len(self.names)}"
            attrs = {
                "name": self.names[key],
                # A visual need not be closed: MuJoCo is not asked for the volume of one, which it would refuse.
                "inertia": "shell" if "faces" in shape else "convex",
                "vertex": _nums(c for p in shape["points"] for c in p),
            }
            if "uv" in shape:
                attrs["texcoord"] = _nums(c for t in shape["uv"] for c in t)
            if "faces" in shape:
                attrs["face"] = " ".join(str(i) for f in shape["faces"] for i in f)
            self.lines.append("\t\t" + _tag("mesh", attrs))
        return self.names[key]

    def block(self) -> list[str]:
        lines = self._painted() + self.lines
        return ["\t<asset>", *lines, "\t</asset>"] if lines else []


def _apart_lines(pairs) -> list[str]:
    """What keeps pairs of bodies from touching, by their names."""
    tags = ["\t\t" + _tag("exclude", {"body1": a, "body2": b}) for a, b in pairs]
    return ["\t<contact>", *tags, "\t</contact>"] if tags else []


def _visual_tag(name: str, shape: dict, meshes: _Meshes) -> str:
    return _tag(
        "geom",
        {
            "name": name,
            "type": "mesh",
            "mesh": meshes.name(shape),
            "pos": _nums(shape["pos"]),
            "quat": _nums(shape["quat"]),
            "mass": _num(0),
            "contype": "0",
            "conaffinity": "0",
            "group": SEEN,
            "rgba": _nums(shape["rgba"]),
            **(meshes.material(shape["material"], shape["rgba"]) if "material" in shape else {}),
        },
    )  # fmt: skip


def _has_skin(geom: dict) -> bool:
    return "material" in geom and geom["material"]["texture"] is not None


def _skins(geoms: list[dict]) -> list[tuple[int, dict]]:
    """The visuals the textures of these geoms are drawn on, each with its geom's number."""
    return [
        (i, {
            "mesh": SKINS, "scale": (1.0, 1.0, 1.0), **skin(g, g["material"]["tile"], g["pos"]),
            "pos": g["pos"], "quat": g["quat"], "rgba": g["rgba"], "material": g["material"],
        })
        for i, g in enumerate(geoms)
        if _has_skin(g)
    ]  # fmt: skip


def _camera_tag(camera: dict) -> str:
    return _tag(
        "camera",
        {
            "name": camera["name"],
            "pos": _nums(camera["pos"]),
            "quat": _nums(camera["quat"]),
            # Degrees, whatever the compiler's angles are.
            "fovy": _num(camera["fovy"]),
            "resolution": " ".join(map(str, camera["size"])),
        },
    )


def _light_tag(light: dict) -> str:
    return _tag(
        "light",
        {
            "name": light["name"],
            "pos": _nums(light["pos"]),
            "dir": _nums(light["dir"]),
            "directional": "true" if light["parallel"] else "false",
            "castshadow": "true" if light["shadow"] else "false",
            "diffuse": _nums(light["rgb"]),
        },
    )


def _geom_tag(
    name: str, geom: dict, meshes: _Meshes | None = None, hidden: bool = False
) -> str:
    weight = "mass" if "mass" in geom else "density"
    shape = (
        {"mesh": meshes.name(geom)}
        if meshes is not None and "mesh" in geom
        else {"size": _nums(_size(geom))}
    )
    return _tag(
        "geom",
        {
            "name": name,
            "type": geom["type"],
            **shape,
            **({"group": HIDDEN} if hidden else {}),
            "pos": _nums(geom["pos"]),
            "quat": _nums(geom["quat"]),
            weight: _num(geom[weight]),
            "friction": _nums((geom["friction"], *_OTHER_FRICTION)),
            "rgba": _nums(geom["rgba"]),
            **(
                meshes.material(geom["material"], geom["rgba"])
                if "material" in geom and not _has_skin(geom)
                else {}
            ),
        },
    )


def _ground_tag(size, ground: dict, meshes: _Meshes | None = None) -> str:
    return _tag(
        "geom",
        {
            "name": GROUND,
            "type": "plane",
            # A plane's third size is its rendered grid's spacing; it collides everywhere.
            "size": _nums((size[0] / 2, size[1] / 2, 0.05)),
            "friction": _nums((ground["friction"], *_OTHER_FRICTION)),
            "rgba": _nums(ground["rgba"]),
            **(
                meshes.material({**ground["material"], "plane": True}, ground["rgba"])
                if "material" in ground
                else {}
            ),
        },
    )


def _floor(room: dict) -> dict | None:
    """The visual of a room's floor, where it has a look of its own."""
    look = room["floor"]
    if look is None:
        return None
    (x0, y0), (x1, y1) = room["low"], room["high"]
    tile = (look.get("material") or {}).get("tile")
    # Seen from above with the world's y up, and counted from the world's middle: rooms that touch go on from each other.
    points = ((x0, y0, 0.0), (x1, y0, 0.0), (x1, y1, 0.0), (x0, y1, 0.0))
    uv = tuple((x / tile + 0.0, -y / tile + 0.0) for x, y, _ in points) if tile else ((0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0))  # fmt: skip
    return {"mesh": SKINS, "scale": (1.0, 1.0, 1.0), "points": points, "faces": ((0, 1, 2), (0, 2, 3)), "uv": uv,
            "pos": [0.0, 0.0, rooms.LIFT], "quat": IDENTITY, **look}  # fmt: skip


def _meets_as_mesh(asset: dict) -> bool:
    return any(g["type"] == "mesh" for link in asset["links"] for g in link["geoms"])


def _option_lines(gravity, assets: bool, meshes: bool = False) -> list[str]:
    """``meshes``: something collides as a mesh. MuJoCo gives such a pair one contact point unless it is told
    otherwise, and a tray that stands on one point sinks into its table."""
    attrs = {"timestep": _num(TIMESTEP), "gravity": _nums(gravity)}
    if not assets:
        return ["\t" + _tag("option", attrs)]
    flag = {"filterparent": "disable", **({"multiccd": "enable"} if meshes else {})}
    return [
        "\t" + _tag("option", attrs, close=False),
        "\t\t" + _tag("flag", flag),
        "\t</option>",
    ]


def _asset_lines(
    asset: dict,
    prefix: str,
    pos,
    quat,
    free: bool,
    meshes: _Meshes | None = None,
    cameras: list[dict] | tuple = (),
) -> list[str]:
    """The bodies of a normal-form asset with its root at ``pos`` and ``quat``, names behind ``prefix``. ``cameras``
    are those on its links."""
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
        if joint is not None and joint["type"] != "fixed":
            span = joint["range"]
            lines.append(
                pad
                + "\t"
                + _tag(
                    "joint",
                    {
                        "name": prefix + joint["name"],
                        "type": joint["type"],
                        "axis": _nums(joint["axis"]),
                        "limited": "true" if span else "false",
                        "range": _nums(span or (0, 0)),
                        "ref": _num(joint["rest"]),
                        "damping": _num(joint["damping"]),
                        "frictionloss": _num(joint["friction_loss"]),
                        "solimplimit": _nums(_FIRM_LIMIT),
                        "solimpfriction": _nums(_FIRM_FRICTION),
                    },
                )
            )
        elif joint is None and free:
            lines.append(pad + "\t" + _tag("freejoint", {"name": prefix + ASSET_ROOT}))
        if inertial := link.get("inertial"):
            of = {
                "pos": _nums(inertial["pos"]),
                "mass": _num(inertial["mass"]),
                "fullinertia": _nums(inertial["inertia"]),
            }
            lines.append(pad + "\t" + _tag("inertial", of))
        seen = link.get("visuals", [])
        for i, geom in enumerate(link["geoms"]):
            name = f"{prefix}{link['name']}_{i}"
            hidden = bool(seen) or _has_skin(geom)
            lines.append(pad + "\t" + _geom_tag(name, geom, meshes, hidden))
        for i, shape in enumerate(seen):
            name = f"{prefix}{link['name']}{SEPARATOR}{i}"
            lines.append(pad + "\t" + _visual_tag(name, shape, meshes))
        for i, shape in _skins(link["geoms"]):
            name = f"{prefix}{link['name']}{SEPARATOR}{SKIN}{i}"
            lines.append(pad + "\t" + _visual_tag(name, shape, meshes))
        lines += [pad + "\t" + _camera_tag(c) for c in cameras if c["on"][1] == link["name"]]  # fmt: skip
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
    meshes = _Meshes()
    pos = (0.0, 0.0, 0.0)
    ground = []
    if asset.standing:
        low, high = asset_spec.extent(s)
        pos = (0.0, 0.0, -low[2] + 0.0)
        side = 2.0 + 4 * max(abs(c) for c in (*low[:2], *high[:2]))
        plain = {"friction": DEFAULT_FRICTION, "rgba": DEFAULT_GROUND_RGBA}
        ground = ["\t\t" + _ground_tag((side, side), plain)]
    links = _asset_lines(s, "", pos, IDENTITY, asset.standing and not hold, meshes)
    lines = [
        _tag("mujoco", {"model": s["name"]}, close=False),
        "\t" + _tag("compiler", {"angle": "radian"}),
        *(["\t" + _tag("size", {"memory": HELD_MEMORY})] if hold else []),
        *_option_lines(DEFAULT_GRAVITY, True, _meets_as_mesh(s)),
        "\t<custom>",
        "\t\t" + _tag("numeric", {"name": ASSET_KEY, "data": _num(s["version"])}),
        "\t</custom>",
        *meshes.block(),
        "\t<worldbody>",
        *ground,
        *links,
        "\t</worldbody>",
        *_apart_lines(s.get("contact_free", [])),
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
    """The MJCF text of a validated spec. TypeError for anything that is not ``spec.validate``'s result, SpecError
    when a scene with meshes comes out longer than a compiled scene is read."""
    if not isinstance(scene, Scene):
        raise TypeError("to_mjcf takes a validated spec (spec.validate or spec.load)")
    s = scene.spec
    x, y, z = s["world"]["size"]
    wide, robot = s["version"] == WIDE, scene.robot
    placed = [*s["assets"], *([robot] if robot else [])]
    meshes = _Meshes()
    lines = [
        _tag("mujoco", {"model": s["name"]}, close=False),
        "\t" + _tag("compiler", {"angle": "radian"}),
        *_option_lines(
            s["world"]["gravity"],
            bool(placed),
            any(_meets_as_mesh(a["spec"]) for a in placed),
        ),
        "\t<custom>",
        "\t\t" + _tag("numeric", {"name": FORMAT_KEY, "data": _num(s["version"])}),
        "\t\t" + _tag("numeric", {"name": WORLD_KEY, "data": _nums((x, y, z))}),
        *(
            ["\t\t" + _tag("text", {"name": ROBOT_KEY, "data": robot["name"]})]
            if robot
            else []
        ),
        "\t</custom>",
        "\t<worldbody>",
        "\t\t" + _ground_tag((x, y), s["ground"], meshes),
        *("\t\t" + _light_tag(v) for v in scene.lights),
        *("\t\t" + _camera_tag(c) for c in scene.cameras if c["on"] is None),
    ]
    at = lines.index("\t<worldbody>")
    walls = [{**r["body"], "floor": _floor(r)} for r in scene.plan["rooms"]] if scene.plan else []  # fmt: skip
    for body in [*walls, *s["bodies"]]:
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
            lines.append("\t\t\t" + _geom_tag(f"{body['name']}_{i}", geom, meshes, _has_skin(geom)))  # fmt: skip
        shown = [(f"{SKIN}{i}", shape) for i, shape in _skins(body["geoms"])]
        if body.get("floor"):
            shown.append((rooms.FLOOR, body["floor"]))
        for name, shape in shown:
            lines.append("\t\t\t" + _visual_tag(f"{body['name']}{SEPARATOR}{name}", shape, meshes))  # fmt: skip
        lines.append("\t\t</body>")
    for asset in placed:
        lines += _asset_lines(
            asset["spec"],
            asset["name"] + SEPARATOR,
            asset["pos"],
            asset["quat"],
            asset["spec"]["mount"] == "standing",
            meshes,
            [c for c in scene.cameras if c["on"] and c["on"][0] == asset["name"]],
        )
    lines.append("\t</worldbody>")
    apart = [
        [asset["name"] + SEPARATOR + link for link in pair]
        for asset in placed
        for pair in asset["spec"].get("contact_free", [])
    ]
    lines += _apart_lines(apart)
    lines[at:at] = meshes.block()
    lines += ["</mujoco>", ""]
    text = "\n".join(lines)
    if wide and len(text) > SCENE_BYTES:
        raise SpecError(
            f"the compiled scene is {len(text)} bytes, over {SCENE_BYTES}: its meshes have too many triangles together"
        )
    return text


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


#: A mesh's name in a model: its file's digest, and its place among the model's.
_MESH_NAME = re.compile(r"(?:[0-9a-f]{64}|pi_skin)_(0|[1-9]\d{0,4})\Z")
_MATERIAL_NAME = re.compile(MATERIAL + r"(0|[1-9]\d{0,4})\Z")
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_WHOLE = re.compile(r"\d{1,6}\Z")
#: An asset's visual: its link's name in the model, the separator, its number.
_VISUAL = ("name", "type", "mesh", "pos", "quat", "mass", "contype", "conaffinity", "group", "rgba")  # fmt: skip


class _Assets(dict):
    """The meshes of a version 2 scene: each one's name, and whether it is one that is only seen. And its materials and
    textures."""

    def __init__(self):
        super().__init__()
        self.materials: set[str] = set()
        self.textures: list[str] = []


def _painted_of(kids: list, out: _Assets) -> None:
    while kids and kids[0].tag == "texture":
        a = _element(kids.pop(0), "texture", ("name", "type", "file")).attrib
        if not _DIGEST.match(a["name"]) or a["type"] != "2d" or a["file"] != f"{a['name']}.png" or a["name"] in out.textures:  # fmt: skip
            raise SceneError("a texture is not a file named by its SHA-256, or is there twice")  # fmt: skip
        out.textures.append(a["name"])
    while kids and kids[0].tag == "material":
        a = _element(kids.pop(0), "material", ("name", "rgba"), ("texture", "texuniform", "texrepeat", "roughness", "metallic")).attrib  # fmt: skip
        m = _MATERIAL_NAME.match(a["name"])
        if not m or int(m[1]) != len(out.materials):
            raise SceneError("a material's name is not one the compiler writes")
        if a.get("texture", "") not in ("", *out.textures) or a.get("texture") == "":
            raise SceneError("a material has a texture the scene does not have")
        if ("texuniform" in a) != ("texrepeat" in a) or a.get("texuniform", "true") != "true":  # fmt: skip
            raise SceneError("a material's texture is not laid as the compiler does")
        for key, n in (("rgba", 4), ("texrepeat", 2), ("roughness", 1), ("metallic", 1)):  # fmt: skip
            if key in a:
                _floats(a[key], n, f"a material's {key}")
        out.materials.add(a["name"])


def _meshes_of(el) -> _Assets:
    from pi_embodied_services.scenes import mesh

    _element(el, "asset", ())
    out = _Assets()
    kids = _children(el)
    if not kids:
        raise SceneError("the scene has an <asset> with nothing in it")
    for one in kids:
        _children(one, 0)
    _painted_of(kids, out)
    for k, one in enumerate(kids):
        _element(one, "mesh", ("name", "inertia", "vertex"), ("face", "texcoord"))
        name, seen = one.attrib["name"], "face" in one.attrib
        m = _MESH_NAME.match(name)
        if not m or int(m[1]) != k:
            raise SceneError("a mesh's name is not one the compiler writes")
        if one.attrib["inertia"] != ("shell" if seen else "convex"):
            raise SceneError("a mesh's inertia is not the compiler's")
        if "texcoord" in one.attrib:
            two = one.attrib["vertex"].count(" ") + 1
            if not seen or two % 3:
                raise SceneError("a mesh that collides has texture coordinates")
            _floats(one.attrib["texcoord"], two // 3 * 2, "a mesh's texture coordinates")  # fmt: skip
        most = 3 * mesh.MAX_TRIANGLES if seen else mesh.PIECE_VERTICES
        n = one.attrib["vertex"].count(" ") + 1
        if n % 3 or not 4 * 3 <= n + (3 if seen else 0) <= most * 3:
            raise SceneError(f"a mesh has {n} coordinates, not three for each of its vertices")  # fmt: skip
        _floats(one.attrib["vertex"], n, "a mesh's vertices")
        if seen:
            corners = one.attrib["face"].split(" ")
            whole = all(_WHOLE.match(c) and int(c) < n // 3 for c in corners)
            if not whole or len(corners) % 3 or len(corners) > 3 * mesh.MAX_TRIANGLES:
                raise SceneError("a mesh's triangles are not three of its vertices each")  # fmt: skip
        out[name] = seen
    return out


def _look_of(el, meshes: _Assets | None) -> None:
    if meshes is None or el.attrib["material"] not in meshes.materials:
        raise SceneError("a geom has a material the scene does not have")


def _camera_of(el) -> str:
    _children(_element(el, "camera", ("name", "pos", "quat", "fovy", "resolution")), 0)
    if not _NAME.match(el.attrib["name"]):
        raise SceneError("a camera's name is not one the compiler writes")
    for key, n in (("pos", 3), ("quat", 4), ("fovy", 1)):
        _floats(el.attrib[key], n, f"a camera's {key}")
    size = el.attrib["resolution"].split(" ")
    if len(size) != 2 or not all(_WHOLE.match(s) for s in size):
        raise SceneError("a camera's resolution is not two whole numbers")
    return el.attrib["name"]


def _light_of(el) -> str:
    _children(_element(el, "light", ("name", "pos", "dir", "directional", "castshadow", "diffuse")), 0)  # fmt: skip
    if not _NAME.match(el.attrib["name"]):
        raise SceneError("a light's name is not one the compiler writes")
    for key in ("pos", "dir", "diffuse"):
        _floats(el.attrib[key], 3, f"a light's {key}")
    if any(el.attrib[k] not in ("true", "false") for k in ("directional", "castshadow")):  # fmt: skip
        raise SceneError("a light is neither parallel nor not, or casts neither a shadow nor none")  # fmt: skip
    return el.attrib["name"]


def _visual_of(el, name: str, meshes: dict[str, bool]) -> None:
    _children(_element(el, "geom", _VISUAL, ("material",)), 0)
    a = el.attrib
    if "material" in a:
        _look_of(el, meshes)
    if a["name"] != name or a["type"] != "mesh" or not meshes.get(a["mesh"]):
        raise SceneError("a visual is not named after its link, or shows no mesh of the scene")  # fmt: skip
    if (a["mass"], a["contype"], a["conaffinity"], a["group"]) != ("0.0", "0", "0", SEEN):  # fmt: skip
        raise SceneError("a visual has a weight or touches something")
    for key, n in (("pos", 3), ("quat", 4), ("rgba", 4)):
        _floats(a[key], n, f"a visual's {key}")


def _mesh_geom_of(el, meshes: dict[str, bool]) -> None:
    """The geom of a link of a version 2 scene that collides, when it is a mesh."""
    _element(el, "geom", ("name", "type", "mesh", "pos", "quat", "friction", "rgba"), ("mass", "density", "group"))  # fmt: skip
    if meshes.get(el.attrib["mesh"], True):
        raise SceneError("a geom collides as a mesh the scene does not have, or one that is only seen")  # fmt: skip
    for key, n in (("pos", 3), ("quat", 4), ("friction", 3), ("rgba", 4)):
        _floats(el.attrib[key], n, f"a geom's {key}")
    if ("mass" in el.attrib) == ("density" in el.attrib):
        raise SceneError("a geom has not exactly one of mass and density")
    for key in ("mass", "density"):
        if key in el.attrib:
            _floats(el.attrib[key], 1, f"a geom's {key}")


def _skins_of(
    own: str, hard: list, shown: list, meshes: _Assets
) -> tuple[set[int], list]:
    """Which of the geoms of a body or a link have a skin among its visuals, checked, and the other visuals."""
    skins, rest = set(), []
    for el in shown:
        name = el.attrib.get("name", "")
        number = name.removeprefix(f"{own}{SEPARATOR}{SKIN}")
        if number == name:
            rest.append(el)
            continue
        if not _WHOLE.match(number) or not max(skins, default=-1) < int(number) < len(hard):  # fmt: skip
            raise SceneError("a skin is not named after a geom")
        skins.add(int(number))
        _visual_of(el, f"{own}{SEPARATOR}{SKIN}{int(number)}", meshes)
    return skins, rest


def _painted_geom_of(el, own: str, i: int, meshes: _Assets, hidden: bool, names: re.Pattern) -> None:  # fmt: skip
    """A geom that collides, of a scene of version 2: it may be hidden behind a visual, and have a material."""
    if el.attrib.get("group", HIDDEN) != HIDDEN or ("group" in el.attrib) != hidden:
        raise SceneError("a geom's group is not the compiler's")
    if el.attrib.get("type") == "mesh":
        _mesh_geom_of(el, meshes)
    else:
        if "material" in el.attrib:
            _look_of(el, meshes)
        plain = {k: v for k, v in el.attrib.items() if k not in ("group", "material")}
        _geom_of(ET.Element("geom", plain), plane=False, names=names)
    _children(el, 0)
    if el.attrib["name"] != f"{own}_{i}":
        raise SceneError("a geom is not named after its link or its body")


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


def _wide_link_of(own: str, kids: list, meshes: dict[str, bool], cameras: list) -> list:
    """Check what a link of a version 2 scene holds after its joint; what is left are its links."""
    if kids and kids[0].tag == "inertial":
        el = kids.pop(0)
        _children(_element(el, "inertial", ("pos", "mass", "fullinertia")), 0)
        for key, n in (("pos", 3), ("mass", 1), ("fullinertia", 6)):
            _floats(el.attrib[key], n, f"a link's {key}")
    geoms = []
    while kids and kids[0].tag == "geom":
        geoms.append(kids.pop(0))
    shown = [g for g in geoms if "contype" in g.attrib]
    hard = geoms[: len(geoms) - len(shown)]
    skins, shown = _skins_of(own, hard, shown, meshes)
    if len(hard) > asset_record.MAX_GEOMS or len(shown) > asset_record.MAX_VISUALS:
        raise SceneError(f"the link {own} has more shapes than the compiler writes")
    for i, geom in enumerate(hard):
        hidden = bool(shown) or i in skins
        _painted_geom_of(geom, own, i, meshes, hidden, _ASSET_NAME)
    for i, geom in enumerate(shown):
        _visual_of(geom, f"{own}{SEPARATOR}{i}", meshes)
    while kids and kids[0].tag == "camera":
        cameras.append(_camera_of(kids.pop(0)))
    return kids


def _asset_of(root, seen: set, meshes: dict[str, bool] | None = None, cameras: list | None = None) -> dict:  # fmt: skip
    """What an asset's root body says of it: ``{name, root, links, joints, free}``, with every link and
    joint by its name in the model. ``seen`` are the names placed so far. ``meshes`` are the scene's, None for a
    scene of version 1, and ``cameras`` gets the names of the asset's."""
    wide = meshes is not None
    most = asset_record.MAX_LINKS if wide else asset_spec.MAX_LINKS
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
        if len(links) > most:
            raise SceneError(f"the asset {name} has more than {most} links")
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
        elif not wide or (kids and kids[0].tag == "joint"):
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
            if joint.attrib["type"] not in asset_spec.JOINTS or joint.attrib["limited"] not in (("true", "false") if wide else ("true",)):  # fmt: skip
                raise SceneError(f"the joint {named[0]} is not a limited hinge or slide")  # fmt: skip
            for key, n in (("axis", 3), ("range", 2), ("ref", 1), ("damping", 1), ("frictionloss", 1), ("solimplimit", 3), ("solimpfriction", 3)):  # fmt: skip
                _floats(joint.attrib[key], n, f"a joint's {key}")
            joints.append(named[0])
        if wide:
            front += _wide_link_of(own[0], kids, meshes, cameras)
            continue
        geoms = [k for k in kids if k.tag == "geom"]
        if kids[: len(geoms)] != geoms or not 1 <= len(geoms) <= MAX_GEOMS:
            raise SceneError(f"the link {own[0]} has not 1 to {MAX_GEOMS} geoms before its links")  # fmt: skip
        for i, geom in enumerate(geoms):
            _geom_of(geom, plane=False, names=_ASSET_NAME)
            _children(geom, 0)
            if geom.attrib["name"] != f"{own[0]}_{i}":
                raise SceneError("a geom is not named after its link")
        front += kids[len(geoms) :]
    if not joints and not wide:
        raise SceneError(f"the asset {name} has no joint")
    return {"name": name, "root": links[0], "links": links, "joints": joints, "free": free}  # fmt: skip


def _apart_of(el, assets: list[dict]) -> list[list[str]]:
    """The pairs of links of one asset that never touch, by their names in the model."""
    _element(el, "contact", ())
    out = []
    for one in _children(el):
        _children(_element(one, "exclude", ("body1", "body2")), 0)
        pair = [one.attrib["body1"], one.attrib["body2"]]
        if pair[0] == pair[1] or not any(set(pair) <= set(a["links"]) for a in assets):
            raise SceneError("a pair that does not touch is not two links of one asset")
        out.append(pair)
    if not out:
        raise SceneError("the scene has a <contact> with no pair")
    return out


def read_scene(text: str | bytes) -> tuple[ET.Element, dict]:
    """A compiled scene's root element, and what it says of itself: ``{name, world, gravity, bodies, assets}``
    with ``world`` the three sizes, ``bodies`` each body's name and whether it is free, in order, and
    ``assets`` each articulated asset's name, root, links and joints (their names in the model). Of a scene of
    version 2 also ``robot``, the name of the asset that is it or None, ``cameras``, their names, and ``apart``,
    the pairs of links that never touch; and where there are some, ``textures``, the SHA-256 of the files it needs beside
    it, and ``rooms``, their names.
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
    # Before anything else, the scene says its format: only one of version 2 has more than these four.
    version = root.find(f"custom/numeric[@name='{FORMAT_KEY}']")
    wide = version is not None and version.attrib.get("data") == _num(WIDE)
    kids = _children(root, None if wide else 4)
    held = kids.pop(3) if wide and len(kids) > 4 and kids[3].tag == "asset" else None
    apart = kids.pop() if wide and len(kids) == 5 else None
    if len(kids) != 4:
        raise SceneError("<mujoco> has other elements than the compiler writes")
    compiler, option, custom, worldbody = kids
    meshes = None if not wide else _Assets() if held is None else _meshes_of(held)
    if _element(compiler, "compiler", ("angle",)).attrib["angle"] != "radian":
        raise SceneError("the scene's angles are not radians")
    _children(compiler, 0)
    _element(option, "option", ("timestep", "gravity"))
    if _floats(option.attrib["timestep"], 1, "the timestep") != [TIMESTEP]:
        raise SceneError(f"the scene's timestep is not the compiler's {TIMESTEP}")
    gravity = _floats(option.attrib["gravity"], 3, "the gravity")
    _element(custom, "custom", ())
    said, robot = _children(custom, None if wide else 2), None
    if wide and len(said) == 3:
        el = _element(said.pop(), "text", ("name", "data"))
        _children(el, 0)
        if el.attrib["name"] != ROBOT_KEY:
            raise SceneError(f"the scene's custom text is not {ROBOT_KEY}")
        robot = el.attrib["data"]
    if len(said) != 2:
        raise SceneError("<custom> has other elements than the compiler writes")
    form, world = said
    for el, key in ((form, FORMAT_KEY), (world, WORLD_KEY)):
        _children(_element(el, "numeric", ("name", "data")), 0)
        if el.attrib["name"] != key:
            raise SceneError(f"the scene's custom numbers are not {FORMAT_KEY} and {WORLD_KEY}")  # fmt: skip
    if _floats(form.attrib["data"], 1, FORMAT_KEY) != [float(WIDE if wide else FORMAT)]:
        raise SceneError(f"the scene is not of format {FORMAT}")
    size = _floats(world.attrib["data"], 3, WORLD_KEY)
    _element(worldbody, "worldbody", ())
    ground, *rest = _children(worldbody) or [None]
    if ground is None:
        raise SceneError("the scene has no ground")
    if wide and "material" in ground.attrib:
        _look_of(ground, meshes)
        ground = ET.Element("geom", {k: v for k, v in ground.attrib.items() if k != "material"})  # fmt: skip
    _geom_of(ground, plane=True)
    _children(ground, 0)
    if ground.attrib["name"] != GROUND:
        raise SceneError("the scene's first geom is not the ground")
    lights, cameras = [], []
    while wide and rest and rest[0].tag == "light":
        lights.append(_light_of(rest.pop(0)))
    if len(lights) > MAX_LIGHTS or len(set(lights)) != len(lights):
        raise SceneError("the scene has too many lights, or two of one name")
    while wide and rest and rest[0].tag == "camera":
        cameras.append(_camera_of(rest.pop(0)))
    # The spec's bodies come first, then the assets, whose names alone hold a separator.
    first = next((i for i, b in enumerate(rest) if SEPARATOR in b.attrib.get("name", "")), len(rest))  # fmt: skip
    rest, placed = rest[:first], rest[first:]
    most = MAX_WIDE_ASSETS if wide else MAX_ASSETS
    if len(placed) > most + (robot is not None):
        raise SceneError(f"the scene has {len(placed)} assets, not at most {most}")
    # The contact flag goes with assets: a scene with none has no such element.
    for flag in _children(option, 1 if placed else 0):
        more = {"multiccd": "enable"} if False in (meshes or {}).values() else {}
        _children(_element(flag, "flag", ("filterparent", *more)), 0)
        if flag.attrib != {"filterparent": "disable", **more}:
            raise SceneError("the scene's contact flag is not the compiler's")
    walls = next((i for i, b in enumerate(rest) if not b.attrib.get("name", "").startswith(rooms.PREFIX)), len(rest))  # fmt: skip
    if not wide and walls or walls > rooms.MAX_ROOMS:
        raise SceneError("the scene has rooms, which one of version 1 has not, or too many")  # fmt: skip
    if not (0 if wide and placed else 1) <= len(rest) - walls <= MAX_BODIES:
        raise SceneError(f"the scene has {len(rest) - walls} bodies, not 1 to {MAX_BODIES}")  # fmt: skip
    bodies, seen = [], set()
    for k, body in enumerate(rest):
        _element(body, "body", ("name", "pos", "quat"))
        name = body.attrib["name"]
        if not _NAME.match(name) or name in seen or (k >= walls and name.startswith(rooms.PREFIX)):  # fmt: skip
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
        if wide:
            hard = [el for el in kids if "contype" not in el.attrib]
            if kids[: len(hard)] != hard:
                raise SceneError(f"the body {name} has a visual before a geom")
            skins, shown = _skins_of(name, hard, kids[len(hard) :], meshes)
            if k < walls and shown:
                _visual_of(shown.pop(), f"{name}{SEPARATOR}{rooms.FLOOR}", meshes)
            most = 3 * rooms.MAX_OPENINGS + 4 * (rooms.MAX_OPENINGS + 1) if k < walls else MAX_GEOMS  # fmt: skip
            if shown or not (k >= walls) <= len(hard) <= most or (k < walls and free):
                raise SceneError(f"the body {name} has shapes the compiler does not write")  # fmt: skip
            for i, geom in enumerate(hard):
                _painted_geom_of(geom, name, i, meshes, i in skins, _NAME)
                if geom.attrib["type"] == "mesh":
                    raise SceneError("a body collides as a mesh")
            if k >= walls:
                bodies.append({"name": name, "free": free})
            continue
        if not 1 <= len(kids) <= MAX_GEOMS:
            raise SceneError(f"the body {name} has {len(kids)} geoms, not 1 to {MAX_GEOMS}")  # fmt: skip
        for i, geom in enumerate(kids):
            _geom_of(geom, plane=False)
            _children(geom, 0)
            if geom.attrib["name"] != f"{name}_{i}":
                raise SceneError("a geom is not named after its body")
        bodies.append({"name": name, "free": free})
    assets = [_asset_of(el, seen, meshes, cameras) for el in placed]
    facts = {}
    if wide:
        # The compiler writes the robot last.
        if robot is not None and robot not in [a["name"] for a in assets[-1:]]:
            raise SceneError("the scene's robot is not the last of its assets")
        if len(cameras) > MAX_CAMERAS or len(set(cameras)) != len(cameras):
            raise SceneError("the scene has too many cameras, or two of one name")
        pairs = [] if apart is None else _apart_of(apart, assets)
        facts = {"robot": robot, "cameras": cameras, "apart": pairs}
        # Said of a scene that has them.
        if meshes.textures:
            facts["textures"] = meshes.textures
        if walls:
            facts["rooms"] = [b.attrib["name"].removeprefix(rooms.PREFIX) for b in rest[:walls]]  # fmt: skip
    return root, {
        "name": root.attrib["model"],
        "world": size,
        "gravity": gravity,
        "bodies": bodies,
        "assets": assets,
        **facts,
    }


# ---------------------------------------------------------------------------
# Textures

_FILE = re.compile(r'<texture name="([0-9a-f]{64})" type="2d" file="\1\.png"/>')


def textures_of(xml: str) -> list[str]:
    """The SHA-256 of each texture a model this compiler wrote needs, as ``<SHA-256>.png``."""
    return _FILE.findall(xml)


def unpainted(xml: str) -> str:
    """The same model for a simulation that draws nothing: without its textures, so that it needs no file."""
    if "<texture " not in xml:
        return xml
    root = ET.fromstring(xml)
    assets = root.find("asset")
    for el in list(assets):
        if el.tag == "texture":
            assets.remove(el)
        elif el.tag == "material":
            for key in ("texture", "texuniform", "texrepeat"):
                el.attrib.pop(key, None)
    return ET.tostring(root, encoding="unicode")
