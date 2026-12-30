"""An existing URDF or MJCF object made into a record of the asset store (``infra/gen_asset``).

    python -m pi_embodied_services.scenes.asset_import --file robot.urdf --store <dir> [--root <dir>]
        [--free <link>:<link>] [--mount standing|mounted] [--name <name>] [--colliders hull|coacd] [--scale 1.0] [--looks]

Prints one JSON object: ``asset``, the SHA-256 a scene names the record by, and what became of the file:
``renamed`` (names the format does not take), ``left_out`` (what the format has no place for, each with how often)
``colliders`` (for each mesh that collides, its convex pieces and how far the farthest corner of it is
outside of them, in metres) and ``overlaps`` (the pairs of links that are in each other at rest by over a
millimetre, the deepest first, each with the ``free`` that would name them as never touching: whether they
do not is for whoever knows the object to say, so none is taken as such here). Exit 0, 4 when the file is refused, 1 on anything else.

The XML may have no document type, so no entity, and nothing in it is included. A mesh it names is looked for
under ``--root`` (the file's own folder when left out) and nowhere else: a name that leads out of it is refused, and
so is a symbolic link on the way. ``package://<package>/<path>`` is ``<path>`` under a folder ``<package>`` of
the root, or under the root itself. STL and OBJ are read (``mesh.py``). A visual in another format is left out,
and a collider in one is a refusal: the object would be missing a part.

With ``--looks`` the visuals of a URDF are read with what they are painted with: the colours and pictures of an OBJ's
material library, found as the mesh is and made textures of the store (``mesh_import.py``). Those of a link that look the
same are then one visual, so that a link of many small meshes, as PartNet-Mobility's are, fits the format. Without it a record
is what it always was: meshes without pictures.

What is taken of each: links with their shapes, inertia and visuals (meshes only), and joints with their axis, range,
damping and friction. Of an MJCF one body of the world with all that is in it, its default classes applied. Links
next to each other (or held to such ones) are named as never touching, which is what the two formats mean;
the pairs an MJCF excludes are too, and so is each ``--free <link>:<link>``, by the file's own names: a hull may
be in a link it never meets otherwise. Scale, mass and friction are of ``unstated`` origin, as neither format says it.

Refused, as the format has nothing to put them in: joints that are floating, planar or balls, two joints between the same
two bodies, planes, height fields and ellipsoids that collide, and what builds bodies (``replicate``, ``composite``,
``attach`` and the like).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import posixpath
import re
import stat
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from pi_embodied_services.scenes import asset_record, asset_spec, glb, layout, mesh
from pi_embodied_services.scenes import spec as base
from pi_embodied_services.scenes.asset_store import AssetStore
from pi_embodied_services.scenes.spec import SpecError

#: The longest XML file, and how deep its bodies may be in each other.
XML_BYTES = 8 << 20
DEPTH = asset_record.MAX_LINKS
#: Metres two links may be in each other at rest and not be reported: what an audit allows.
OVERLAP = 1e-3
FORMATS = (".stl", ".obj")
IDENTITY = [1.0, 0.0, 0.0, 0.0]


def parse_xml(raw: bytes) -> ET.Element:
    """The root element of a plain XML text: UTF-8, no document type, no processing instruction."""
    if len(raw) > XML_BYTES:
        raise SpecError(f"the file is {len(raw)} bytes; at most {XML_BYTES} are taken")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise SpecError("the file is not UTF-8 text") from None
    text = re.sub(r"\A\s*<\?xml\s[^<>]*\?>", "", text)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    if "<!" in text or "<?" in text:
        raise SpecError("the file has a document type or an instruction (<! or <?): plain elements are taken")  # fmt: skip
    try:
        return ET.fromstring(text)
    except (ET.ParseError, RecursionError) as e:
        raise SpecError(f"the file is no XML: {e}") from None


def open_below(root: Path, name: str) -> int:
    """The open regular file ``name`` says, a path below ``root``. No component of it may be a symbolic link."""
    path = posixpath.normpath(name)
    parts = path.split("/")
    if not name or "\0" in name or "\\" in name or path.startswith("/") or parts[0] in ("..", "."):  # fmt: skip
        raise SpecError(f"{name[:200]!r} is no file below the folder that was given")
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for k, part in enumerate(parts):
            last = os.O_NONBLOCK if k == len(parts) - 1 else os.O_DIRECTORY
            below = os.open(part, os.O_RDONLY | os.O_NOFOLLOW | last, dir_fd=fd)
            os.close(fd)
            fd = below
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise SpecError(f"{name[:200]!r} is no regular file")
    except OSError as e:
        os.close(fd)
        raise SpecError(f"{name[:200]!r} cannot be read below the folder that was given: {os.strerror(e.errno)}") from None  # fmt: skip
    except SpecError:
        os.close(fd)
        raise
    return fd


def read_below(root: Path, name: str, limit: int) -> bytes:
    """The bytes of the file :func:`open_below` opens, at most ``limit``."""
    with os.fdopen(open_below(root, name), "rb") as f:
        raw = f.read(limit + 1)
    if len(raw) > limit:
        raise SpecError(f"{name[:200]!r} is over the {limit} bytes that are taken")
    return raw


def _numbers(text: str | None, n: int | None, what: str, default=None) -> list[float]:
    if text is None:
        if default is None:
            raise SpecError(f"{what} is missing")
        return list(default)
    try:
        out = [float(w) for w in text.split()]
    except ValueError:
        out = [math.nan]
    if (n is not None and len(out) != n) or not all(map(math.isfinite, out)):
        raise SpecError(f"{what} is not {n if n else 'a list of'} numbers: {text[:60]!r}")  # fmt: skip
    return out


def _rotate(q, v) -> list[float]:
    m = base._matrix(q)
    return [sum(m[i][k] * v[k] for k in range(3)) for i in range(3)]


def _about(axis: int, angle: float) -> list[float]:
    q = [math.cos(angle / 2), 0.0, 0.0, 0.0]
    q[1 + axis] = math.sin(angle / 2)
    return q


def _unit(q, what: str) -> list[float]:
    n = math.sqrt(sum(c * c for c in q))
    if n < 1e-9:
        raise SpecError(f"{what} is no rotation")
    return [c / n for c in q]


def _of_axes(x, y, what: str) -> list[float]:
    """The rotation whose columns are x, y made square to it, and their product."""
    import numpy as np

    x, y = np.array(x), np.array(y)
    if np.linalg.norm(np.cross(x, y)) < 1e-9:
        raise SpecError(f"{what} is no rotation")
    x = x / np.linalg.norm(x)
    y = y - (y @ x) * x
    y = y / np.linalg.norm(y)
    m = np.stack([x, y, np.cross(x, y)], axis=1)
    # The largest of the four is taken from the trace, so that nothing is divided by a small one.
    t = [1 + m[0, 0] + m[1, 1] + m[2, 2], 1 + m[0, 0] - m[1, 1] - m[2, 2], 1 - m[0, 0] + m[1, 1] - m[2, 2], 1 - m[0, 0] - m[1, 1] + m[2, 2]]  # fmt: skip
    a, b, c = m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]
    d, e, f = m[0, 1] + m[1, 0], m[0, 2] + m[2, 0], m[1, 2] + m[2, 1]
    rows = [[t[0], a, b, c], [a, t[1], d, e], [b, d, t[2], f], [c, e, f, t[3]]]
    return _unit([float(v) for v in rows[int(np.argmax(t))]], what)


def _along(z, what: str) -> list[float]:
    """The shortest turn of the z axis to ``z``."""
    n = math.sqrt(sum(c * c for c in z))
    if n < 1e-9:
        raise SpecError(f"{what} has no direction")
    x, y, z = (c / n for c in z)
    if z < -1 + 1e-9:
        return [0.0, 1.0, 0.0, 0.0]
    return _unit([1 + z, -y, x, 0.0], what)


class _Import:
    """One file on its way into a record."""

    def __init__(self, store: AssetStore, root: Path, colliders: str, scale: float, looks: bool = False):  # fmt: skip
        if not (math.isfinite(scale) and 1e-3 <= scale <= 1e3):
            raise SpecError("the scale must be in [0.001, 1000]")
        self.store, self.root, self.how, self.scale = store, root, colliders, scale
        self.looks = looks
        self.left_out: collections.Counter = collections.Counter()
        self.renamed: dict[str, str] = {}
        self.colliders: dict[str, dict] = {}
        self.names: dict[str, dict[str, str]] = {"link": {}, "joint": {}}
        self._cut: dict[str, list[str]] = {}
        self._off: dict[str, float] = {}
        self.links: list[dict] = []
        self.joints: list[dict] = []
        self.free: list[list[str]] = []

    def drop(self, what: str) -> None:
        self.left_out[what] += 1

    def attributes(self, el, known, where: str) -> None:
        """Note every attribute of an element that is not read."""
        for key in el.attrib:
            if key not in known:
                self.drop(f"{where} {key}")

    def name(self, given: str | None, kind: str) -> str:
        """The name a link or a joint has in the record: the file's own when the format takes it."""
        taken = self.names[kind]
        if not given:
            given = f"{kind}{len(taken)}"
        if given in taken:
            raise SpecError(f"two {kind}s are named {given[:60]!r}")
        plain = re.sub(r"[^a-z0-9_]+", "_", given.lower()).strip("_") or kind
        plain = (plain if plain[0].isalpha() else f"{kind}_{plain}")[:32]
        out, k = plain, 2
        while out in taken.values():
            out, k = f"{plain[: 31 - len(str(k))]}_{k}", k + 1
        taken[given] = out
        if out != given:
            self.renamed[f"{kind} {given[:200]}"] = out
        return out

    def bytes_of(self, name: str, limit: int = mesh.MESH_BYTES) -> bytes:
        """A file by its name in the XML."""
        ways = [name]
        if name.startswith("package://"):
            rest = name.removeprefix("package://")
            ways = [rest, rest.partition("/")[2]]
        elif "://" in name:
            raise SpecError(f"{name[:200]!r} is no file below the folder that was given")  # fmt: skip
        for k, way in enumerate(ways):
            try:
                return read_below(self.root, way, limit)
            except SpecError:
                if k == len(ways) - 1:
                    raise

    def read(self, name: str) -> tuple[str, mesh.Mesh]:
        """A mesh file by its name in the XML: its digest in the store, and the mesh."""
        raw = self.bytes_of(name)
        got = mesh.parse(raw, name[:200])
        return self.store.put(raw), got

    def parts(self, name: str, scale: list[float], pose: dict, colour) -> list:
        """The parts of a visual with their looks, in the frame of its link."""
        import numpy as np

        from pi_embodied_services.scenes import mesh_import

        beside = name.rpartition("/")[0]
        read = lambda n, limit: self.bytes_of(posixpath.join(beside, n), limit)  # noqa: E731  # fmt: skip
        found, left_out = mesh_import.parts_of(self.bytes_of(name), Path(name).suffix.lower(), read)  # fmt: skip
        self.left_out.update(left_out)
        turn, out = np.array(base._matrix(pose["quat"])), []
        for p in found:
            corners = p.corners * scale @ turn.T + pose["pos"]
            flip = slice(None, None, -1 if math.prod(scale) < 0 else 1)
            plain = colour if colour and p.picture is None and p.rgba == glb.Part.rgba else p.rgba  # fmt: skip
            out.append(glb.Part(corners[:, flip], None if p.uv is None else p.uv[:, flip], tuple(plain), p.picture))  # fmt: skip
        return out

    def pieces(self, key: str, got: mesh.Mesh, scale: list[float]) -> list[str]:
        """The digests of the convex pieces of a mesh, once for each mesh."""
        if key not in self._cut:
            made, off = mesh.pieces(got, self.how, key)
            self._cut[key] = [self.store.put(mesh.to_stl(m)) for m in made]
            self._off[key] = off
            self.colliders[key] = {"pieces": len(made), "off": 0.0}
        # In metres, of the largest it is used at.
        said, off = self.colliders[key], self._off[key] * max(map(abs, scale))
        said["off"] = max(said["off"], round(off, 6))
        return self._cut[key]

    def volume(self, geom: dict) -> float:
        """The volume of a geom of the record."""
        if geom["type"] == "mesh":
            raw = self.store.get(geom["mesh"], mesh.MESH_BYTES, "a piece")
            return mesh.parse(raw).volume * abs(math.prod(geom["scale"]))
        if geom["type"] == "box":
            return math.prod(geom["size"])
        r = geom["radius"]
        ball = 0 if geom["type"] == "cylinder" else 4 / 3 * math.pi * r**3
        return ball + math.pi * r**2 * geom.get("length", 0)

    def pose(self, pos, quat) -> dict:
        return {"pos": [c * self.scale for c in pos], "quat": list(quat)}

    def inertial(self, mass: float, pos, quat, six) -> dict:
        """A mass and an inertia in the axes ``quat``, in those of the link."""
        import numpy as np

        xx, yy, zz, xy, xz, yz = six
        turn = np.array(base._matrix(quat))
        m = turn @ np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]) @ turn.T
        # A larger body of the same density: its mass goes by the cube, its inertia by the fifth power.
        m = m * self.scale**5
        return {
            "mass": mass * self.scale**3,
            "pos": [c * self.scale for c in pos],
            "inertia": [float(m[i]) for i in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))],
        }  # fmt: skip

    def neighbours(self) -> None:
        """Every two links with shapes that a joint is between, or that are held to such ones: never touching."""
        held = {j["child"]: j["parent"] for j in self.joints if j["type"] == "fixed"}

        def top(name):
            while name in held:
                name = held[name]
            return name

        shaped = [link["name"] for link in self.links if link["geoms"]]
        next_to = {frozenset((top(j["parent"]), top(j["child"]))) for j in self.joints}
        for i, a in enumerate(shaped):
            for b in shaped[i + 1 :]:
                pair = [a, b]
                if frozenset((top(a), top(b))) in next_to and pair not in self.free and pair[::-1] not in self.free:  # fmt: skip
                    self.free.append(pair)

    def record(self, name: str, kind: str, sha: str, mount: str) -> dict:
        self.neighbours()
        plain = re.sub(r"[^a-z0-9_]+", "_", name.lower()).strip("_")[:32]
        return {
            "version": asset_record.FORMAT,
            "name": plain if base.NAME.match(plain) else "asset",
            "mount": mount,
            "origin": dict.fromkeys(asset_record.OF, "unstated"),
            "source": {"format": kind, "sha256": sha},
            "links": self.links,
            "joints": self.joints,
            "contact_free": self.free,
        }


def _size(value: float) -> float:
    if not value > 0:
        raise SpecError("a shape has a size that is not over 0")
    return value


# ---- URDF


def _urdf(job: _Import, robot: ET.Element) -> None:
    colours = {}
    for material in robot.findall("material"):
        if (colour := material.find("color")) is not None:
            colours[material.get("name")] = _numbers(colour.get("rgba"), 4, "a colour")
    links, joints = robot.findall("link"), robot.findall("joint")
    for el in robot:
        if el.tag not in ("link", "joint", "material"):
            job.drop(el.tag)
    if len(links) > asset_record.MAX_LINKS:
        raise SpecError(f"the robot has {len(links)} links; at most {asset_record.MAX_LINKS} are taken")  # fmt: skip
    for link in links:
        job.links.append(_urdf_link(job, link, colours))
    for joint in joints:
        job.joints.append(_urdf_joint(job, joint))


def _urdf_origin(el, what: str) -> tuple[list[float], list[float]]:
    origin = el.find("origin")
    if origin is None:
        return [0.0, 0.0, 0.0], list(IDENTITY)
    zero = (0.0, 0.0, 0.0)
    roll, pitch, yaw = _numbers(origin.get("rpy"), 3, f"{what}'s rpy", zero)
    # About the fixed x, then y, then z.
    quat = base._mul(_about(2, yaw), base._mul(_about(1, pitch), _about(0, roll)))
    return _numbers(origin.get("xyz"), 3, f"{what}'s xyz", zero), _unit(quat, what)


def _urdf_link(job: _Import, el, colours: dict) -> dict:
    out = {"name": job.name(el.get("name"), "link"), "geoms": [], "visuals": []}
    what = f"link {out['name']}"
    for kid in el:
        if kid.tag not in ("inertial", "visual", "collision"):
            job.drop(f"link {kid.tag}")
    for part in el.findall("collision"):
        out["geoms"] += _urdf_shape(job, part, what)
    painted = []
    for part in el.findall("visual"):
        shape = part.find("geometry/mesh")
        name = shape.get("filename", "") if shape is not None else ""
        if not name.lower().endswith(FORMATS):
            job.drop(f"visual {Path(name).suffix.lower() or 'primitive'}")
            continue
        pos, quat = _urdf_origin(part, f"{what}'s visual")
        pose = job.pose(pos, quat)
        seen = {} if job.looks else {"mesh": job.read(name)[0], "scale": _urdf_scale(job, shape), **pose}  # fmt: skip
        material = part.find("material")
        if material is not None:
            own = material.find("color")
            rgba = _numbers(own.get("rgba"), 4, "a colour") if own is not None else colours.get(material.get("name"))  # fmt: skip
            if rgba:
                seen["rgba"] = rgba
        if job.looks:
            painted += job.parts(name, _urdf_scale(job, shape), pose, seen.get("rgba"))
        else:
            out["visuals"].append(seen)
    if painted:
        from pi_embodied_services.scenes import mesh_import

        out["visuals"] = mesh_import.visuals_of(painted, job.store, job.left_out)
    inertial = el.find("inertial")
    if inertial is not None and inertial.find("mass") is not None:
        mass = _numbers(inertial.find("mass").get("value"), 1, f"{what}'s mass")[0]
        given = inertial.find("inertia")
        six = [0.0] * 6
        if given is not None:
            six = [
                _numbers(given.get(k), 1, f"{what}'s {k}", (0.0,))[0]
                for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")
            ]
        if mass * job.scale**3 < base.MASS[0]:
            job.drop("inertial of no mass")
        elif any(six):
            pos, quat = _urdf_origin(inertial, f"{what}'s inertial")
            out["inertial"] = job.inertial(mass, pos, quat, six)
        else:
            # The mass is meant; what it is spread over is the link's shapes, evenly.
            job.drop("inertia of zeros")
            volumes = [job.volume(g) for g in out["geoms"]]
            for geom, v in zip(out["geoms"], volumes):
                geom["mass"] = mass * job.scale**3 * v / sum(volumes)
    return out


def _urdf_scale(job: _Import, shape) -> list[float]:
    given = _numbers(shape.get("scale"), None, "a mesh's scale", (1.0, 1.0, 1.0))
    if len(given) not in (1, 3):
        raise SpecError("a mesh's scale is not 3 numbers")
    return [s * job.scale for s in (given * 3 if len(given) == 1 else given)]


def _urdf_shape(job: _Import, part, what: str) -> list[dict]:
    pos, quat = _urdf_origin(part, f"{what}'s collision")
    pose, k = job.pose(pos, quat), job.scale
    shape = next(iter(part.find("geometry") if part.find("geometry") is not None else ()), None)  # fmt: skip
    if shape is None:
        raise SpecError(f"{what} has a collision with no geometry")
    number = lambda key: _size(_numbers(shape.get(key), 1, f"{what}'s {key}")[0]) * k  # noqa: E731
    if shape.tag == "box":
        size = [_size(s) * k for s in _numbers(shape.get("size"), 3, f"{what}'s size")]
        return [{"type": "box", "size": size, **pose}]
    if shape.tag == "sphere":
        return [{"type": "sphere", "radius": number("radius"), **pose}]
    if shape.tag in ("cylinder", "capsule"):
        return [{"type": shape.tag, "radius": number("radius"), "length": number("length"), **pose}]  # fmt: skip
    if shape.tag != "mesh":
        raise SpecError(f"{what} collides as a <{shape.tag[:40]}>, which is not taken")
    name = shape.get("filename", "")
    if not name.lower().endswith(FORMATS):
        raise SpecError(f"{what} collides as {name[:200]!r}: STL and OBJ are read")
    _, got = job.read(name)
    scale = _urdf_scale(job, shape)
    return [{"type": "mesh", "mesh": d, "scale": scale, **pose} for d in job.pieces(name[:200], got, scale)]  # fmt: skip


def _urdf_joint(job: _Import, el) -> dict:
    kind = el.get("type")
    name = job.name(el.get("name"), "joint")
    ends = {}
    for end in ("parent", "child"):
        found = el.find(end)
        given = found.get("link") if found is not None else None
        if given not in job.names["link"]:
            raise SpecError(f"joint {name} has no {end} among the links")
        ends[end] = job.names["link"][given]
    pos, quat = _urdf_origin(el, f"joint {name}")
    out = {"name": name, **ends, "origin": [c * job.scale for c in pos], "quat": quat}
    for kid in el:
        if kid.tag not in ("origin", "parent", "child", "axis", "limit", "dynamics"):
            job.drop(f"joint {kid.tag}")
    if kind == "fixed":
        return {**out, "type": "fixed"}
    if kind not in ("revolute", "continuous", "prismatic"):
        raise SpecError(f"joint {name} is of the type {str(kind)[:40]!r}: revolute, continuous, prismatic and fixed are taken")  # fmt: skip
    axis = el.find("axis")
    out["axis"] = _unit(_numbers(axis.get("xyz") if axis is not None else None, 3, f"joint {name}'s axis", (1.0, 0.0, 0.0)), f"joint {name}'s axis")  # fmt: skip
    limit, span = el.find("limit"), None
    if limit is not None:
        job.attributes(limit, ("lower", "upper"), "joint limit")
    if kind != "continuous":
        if limit is None:
            raise SpecError(f"joint {name} has no limit")
        way = job.scale if kind == "prismatic" else 1.0
        span = [_numbers(limit.get(k), 1, f"joint {name}'s {k}", (0.0,))[0] * way for k in ("lower", "upper")]  # fmt: skip
    dynamics = el.find("dynamics")
    read = lambda key: _numbers(dynamics.get(key) if dynamics is not None else None, 1, f"joint {name}'s {key}", (0.0,))[0]  # noqa: E731  # fmt: skip
    return {**out, **_joint(kind != "prismatic", span, read("damping"), read("friction"))}  # fmt: skip


def _joint(hinge: bool, span, damping: float, friction: float) -> dict:
    return {
        "type": "hinge" if hinge else "slide",
        "range": span,
        # Neither format says where a joint is at rest but by its zero.
        "rest": 0.0 if span is None else min(max(0.0, span[0]), span[1]),
        "damping": damping,
        "friction_loss": friction,
    }


# ---- MJCF

#: The elements of a body that are read, and those that are left out.
_IN_BODY = ("inertial", "joint", "freejoint", "geom", "body")
_ASIDE = ("site", "camera", "light")
_TURNS = ("quat", "euler", "axisangle", "xyaxes", "zaxis")


class _Mjcf:
    def __init__(self, job: _Import, root: ET.Element, body: str | None):
        self.job, self.radian, self.order, self.meshdir = job, False, "xyz", ""
        self.classes: dict[str, dict[str, dict]] = {"main": {}}
        self.autolimits, self.by_geoms = True, "auto"
        self.meshes: dict[str, tuple[ET.Element, dict]] = {}
        for el in root.iter():
            if el.tag in ("include", "attach", "replicate", "composite", "flexcomp", "frame", "model"):  # fmt: skip
                raise SpecError(f"the model has a <{el.tag}>, which is not taken: save it with its parts written out")  # fmt: skip
        for el in root.findall("compiler"):
            self._compiler(el)
        for el in root.findall("default"):
            self._default(el, "main", {}, 0)
        for el in root.findall("asset/mesh"):
            own = self.of(el, None)
            name = own.get("name") or Path(own.get("file", "").replace("\\", "/")).stem
            self.meshes[name] = own
        bodies = [b for w in root.findall("worldbody") for b in w.findall("body")]
        found = [b for b in bodies if body is None or b.get("name") == body]
        if len(found) != 1:
            has = ", ".join(str(b.get("name"))[:40] for b in bodies[:10]) or "none"
            raise SpecError(f"one body of the world is taken, by its name (--body) when there are more; it has {has}")  # fmt: skip
        for el in root:
            if el.tag not in ("compiler", "default", "asset", "worldbody", "contact", "custom"):  # fmt: skip
                for kid in el:
                    job.drop(f"{el.tag} {kid.tag}")
        self.standing = False
        self._body(found[0], None, None, [0.0, 0.0, 0.0], 0)
        for el in root.findall("contact/*"):
            names = [job.names["link"].get(el.get(k, "")) for k in ("body1", "body2")]
            if el.tag != "exclude":
                job.drop(f"contact {el.tag}")
            elif None not in names and names[0] != names[1] and names not in job.free and names[::-1] not in job.free:  # fmt: skip
                job.free.append(names)

    def _compiler(self, el) -> None:
        if el.get("coordinate", "local") != "local":
            raise SpecError("the model's coordinates are not local")
        self.radian = el.get("angle", "radian" if self.radian else "degree") == "radian"
        self.order = el.get("eulerseq", self.order)
        if len(self.order) != 3 or set(self.order.lower()) - set("xyz"):
            raise SpecError("the model's eulerseq is not three of x, y and z")
        self.meshdir = el.get("meshdir", el.get("assetdir", self.meshdir))
        self.autolimits = el.get("autolimits", "true") == "true"
        self.by_geoms = el.get("inertiafromgeom", self.by_geoms)
        self.job.attributes(el, ("coordinate", "angle", "eulerseq", "meshdir", "assetdir", "texturedir", "autolimits", "inertiafromgeom"), "compiler")  # fmt: skip

    def _default(self, el, name: str, above: dict, depth: int) -> None:
        if depth > DEPTH:
            raise SpecError("the model's default classes are too deep in each other")
        name = el.get("class", name)
        own = {tag: dict(attrs) for tag, attrs in above.items()}
        for kid in el:
            if kid.tag != "default":
                own.setdefault(kid.tag, {}).update(kid.attrib)
        self.classes[name] = own
        for kid in el.findall("default"):
            if not kid.get("class"):
                raise SpecError("a default in another has no class")
            self._default(kid, name, own, depth + 1)

    def of(self, el, around: str | None) -> dict:
        """An element's attributes over those of its class."""
        name = el.get("class", around or "main")
        if name not in self.classes:
            raise SpecError(f"the model has no default class {name[:60]!r}")
        given = dict(self.classes[name].get(el.tag, {}))
        # A rotation is written one way or another: the element's own takes the place of the class's.
        for keys in (_TURNS, ("diaginertia", "fullinertia")):
            if any(k in el.attrib for k in keys):
                given = {k: v for k, v in given.items() if k not in keys}
        return {**given, **el.attrib}

    def angle(self, value: float) -> float:
        return value if self.radian else math.radians(value)

    def turn(self, a: dict, what: str) -> list[float]:
        given = [k for k in _TURNS if k in a]
        if not given:
            return list(IDENTITY)
        if len(given) > 1:
            raise SpecError(f"{what} is turned in two ways, {' and '.join(given)}")
        key, name = given[0], f"{what}'s {given[0]}"
        v = _numbers(a[key], {"quat": 4, "euler": 3, "axisangle": 4, "xyaxes": 6, "zaxis": 3}[key], name)  # fmt: skip
        if key == "quat":
            return _unit(v, name)
        if key == "zaxis":
            return _along(v, name)
        if key == "xyaxes":
            return _of_axes(v[:3], v[3:], name)
        if key == "axisangle":
            axis, half = _unit(v[:3], name), self.angle(v[3]) / 2
            return [math.cos(half), *(c * math.sin(half) for c in axis)]
        q = list(IDENTITY)
        for letter, value in zip(self.order, v):
            one = _about("xyz".index(letter.lower()), self.angle(value))
            # A small letter turns about the axes as they are by then, a capital about the first ones.
            q = base._mul(q, one) if letter.islower() else base._mul(one, q)
        return _unit(q, name)

    def _body(self, el, parent: str | None, around: str | None, shift, depth: int) -> None:  # fmt: skip
        """A body and all in it. ``shift`` is where the parent's frame in the record is in the model's frame of it."""
        job = self.job
        if depth > DEPTH or len(job.links) >= asset_record.MAX_LINKS:
            raise SpecError(f"the body has over {asset_record.MAX_LINKS} links")
        name = job.name(el.get("name"), "link")
        around = el.get("childclass", around)
        job.attributes(el, ("name", "childclass", "pos", *_TURNS), "body")
        kids = collections.defaultdict(list)
        for kid in el:
            if kid.tag in _ASIDE:
                job.drop(kid.tag)
            elif kid.tag not in _IN_BODY:
                raise SpecError(f"body {name} has a <{str(kid.tag)[:40]}>, which is not taken")  # fmt: skip
            else:
                kids[kid.tag].append(kid)
        moves = [self.of(j, around) for j in kids["joint"]]
        free = kids["freejoint"] + [j for j in moves if j.get("type") == "free"]
        if free and (parent is not None or len(moves) + len(kids["freejoint"]) > 1):
            raise SpecError(f"body {name} has a free joint and another, or is in a body")  # fmt: skip
        own = [0.0, 0.0, 0.0]
        if parent is None:
            self.standing = bool(free)
            if moves and not free:
                raise SpecError(f"body {name} has a joint to the world: the root is free or fixed there")  # fmt: skip
        else:
            if len(moves) > 1:
                raise SpecError(f"body {name} has {len(moves)} joints; one is taken between two bodies")  # fmt: skip
            pos = _numbers(el.get("pos"), 3, f"body {name}'s pos", (0.0,) * 3)
            quat = self.turn(el.attrib, f"body {name}")
            joint = {"name": None, "type": "fixed"}
            if moves:
                joint, own = self._joint(moves[0], name)
            # A joint's anchor may be off its body's origin; the record's child has its origin there.
            at = [p + r - s for p, r, s in zip(pos, _rotate(quat, own), shift)]
            given = joint.pop("name")
            job.joints.append({"name": job.name(given or f"{name}_joint", "joint"), "parent": parent, "child": name, "origin": [c * job.scale for c in at], "quat": quat, **joint})  # fmt: skip
        link: dict = {"name": name, "geoms": [], "visuals": []}
        job.links.append(link)
        for geom in kids["geom"]:
            self._geom(self.of(geom, around), link, own)
        if kids["inertial"] and self.by_geoms != "true":
            self._inertial(kids["inertial"][0], link, own)
            # The body's own mass takes the place of its shapes'.
            for made in link["geoms"]:
                made.pop("mass", None)
                made.pop("density", None)
        for kid in kids["body"]:
            self._body(kid, name, around, own, depth + 1)

    def _joint(self, a: dict, body: str) -> tuple[dict, list[float]]:
        kind, what = a.get("type", "hinge"), f"the joint of body {body}"
        if kind not in ("hinge", "slide"):
            raise SpecError(f"{what} is of the type {kind[:40]!r}: hinge and slide are taken")  # fmt: skip
        if _numbers(a.get("ref"), 1, f"{what}'s ref", (0.0,))[0] != 0:
            raise SpecError(
                f"{what} has a ref: its zero is not where the body is drawn"
            )
        self.job.attributes(_Of(a), ("name", "class", "type", "pos", "axis", "range", "limited", "ref", "damping", "frictionloss"), "joint")  # fmt: skip
        limited = a.get("limited", "auto")
        span = None
        if limited == "true" or (
            limited == "auto" and "range" in a and self.autolimits
        ):
            span = _numbers(a.get("range"), 2, f"{what}'s range")
            span = [self.angle(v) if kind == "hinge" else v * self.job.scale for v in span]  # fmt: skip
        axis = _unit(_numbers(a.get("axis"), 3, f"{what}'s axis", (0.0, 0.0, 1.0)), f"{what}'s axis")  # fmt: skip
        if kind == "slide" and span is None:
            raise SpecError(f"{what} slides without an end")
        read = lambda key: _numbers(a.get(key), 1, f"{what}'s {key}", (0.0,))[0]  # noqa: E731
        out = {"name": a.get("name"), "axis": axis, **_joint(kind == "hinge", span, read("damping"), read("frictionloss"))}  # fmt: skip
        return out, _numbers(a.get("pos"), 3, f"{what}'s pos", (0.0,) * 3)

    def _inertial(self, el, link: dict, own) -> None:
        a, what = el.attrib, f"body {link['name']}'s inertial"
        self.job.attributes(el, ("pos", "mass", "diaginertia", "fullinertia", *_TURNS), "inertial")  # fmt: skip
        six = _numbers(a["fullinertia"], 6, what) if "fullinertia" in a else [*_numbers(a.get("diaginertia"), 3, f"{what}'s diaginertia"), 0.0, 0.0, 0.0]  # fmt: skip
        mass = _numbers(a.get("mass"), 1, f"{what}'s mass")[0]
        pos = _numbers(a.get("pos"), 3, f"{what}'s pos")
        link["inertial"] = self.job.inertial(mass, [p - o for p, o in zip(pos, own)], self.turn(a, what), six)  # fmt: skip

    def _geom(self, a: dict, link: dict, own) -> None:
        job, k = self.job, self.job.scale
        what = f"a geom of body {link['name']}"
        kind = a.get("type", "mesh" if "mesh" in a else "sphere")
        seen = a.get("contype", "1") == "0" and a.get("conaffinity", "1") == "0"
        job.attributes(_Of(a), ("name", "class", "type", "mesh", "size", "fromto", "pos", *_TURNS, "contype", "conaffinity", "group", "rgba", "mass", "density", "friction"), "geom")  # fmt: skip
        pos = _numbers(a.get("pos"), 3, f"{what}'s pos", (0.0,) * 3)
        quat = self.turn(a, what)
        size = _numbers(a.get("size"), None, f"{what}'s size", ())
        if "fromto" in a and kind != "mesh":
            v = _numbers(a["fromto"], 6, f"{what}'s fromto")
            way = [q - p for p, q in zip(v[:3], v[3:])]
            pos = [(p + q) / 2 for p, q in zip(v[:3], v[3:])]
            quat = _along([-c for c in way], f"{what}'s fromto")
            half = math.sqrt(sum(c * c for c in way)) / 2
            size = [*size[:1], half] if kind != "box" else [*(size * 2)[:2], half]
        out = job.pose([p - o for p, o in zip(pos, own)], quat)
        if "rgba" in a:
            out["rgba"] = _numbers(a["rgba"], 4, f"{what}'s rgba")
        weight = {key: _numbers(a[key], 1, f"{what}'s {key}")[0] for key in ("mass", "density") if key in a}  # fmt: skip
        if seen and kind != "mesh":
            job.drop(f"visual {kind}")
            return
        shapes = [self._mesh(a.get("mesh", ""), what, seen)] if kind == "mesh" else None
        if seen:
            if shapes[0] is None:
                job.drop("visual of another format")
                return
            if any(weight.values()) or not weight:
                job.drop("weight of a visual")
            digests, scale, _ = shapes[0]
            link["visuals"].append({"mesh": digests[0], "scale": scale, **out})
            return
        # MuJoCo's own default, and only the first of the three: the other two are the compiler's.
        out["friction"] = _numbers(a.get("friction"), None, f"{what}'s friction", (1.0,))[0]  # fmt: skip
        weight = weight or {"density": 1000.0}
        if "mass" in weight:
            weight = {"mass": weight["mass"] * k**3}
        need = {"box": 3, "sphere": 1, "cylinder": 2, "capsule": 2}
        if kind == "mesh":
            digests, scale, volumes = shapes[0]
            made = [{"type": "mesh", "mesh": d, "scale": scale} for d in digests]
            if "mass" in weight:
                # A mass is the whole mesh's: each piece has its share by its volume.
                shares = [{"mass": weight["mass"] * v / sum(volumes)} for v in volumes]
            else:
                shares = [weight] * len(made)
        elif kind not in need:
            raise SpecError(f"{what} collides as a {kind[:40]}, which is not taken")
        else:
            if len(size) < need[kind]:
                raise SpecError(f"{what} has no size")
            size = [_size(s) * k for s in size[: need[kind]]]
            made = [{"type": kind, **({"size": [2 * s for s in size]} if kind == "box" else {"radius": size[0]} if kind == "sphere" else {"radius": size[0], "length": 2 * size[1]})}]  # fmt: skip
            shares = [weight]
        link["geoms"] += [{**m, **out, **share} for m, share in zip(made, shares)]

    def _mesh(self, name: str, what: str, seen: bool):
        """A mesh asset: the digests of its pieces (or its own, when it is only seen), its scale and their volumes."""
        if name not in self.meshes:
            raise SpecError(f"{what} is the mesh {name[:60]!r}, which the model does not have")  # fmt: skip
        a, job = self.meshes[name], self.job
        for key, plain in (("refpos", [0.0] * 3), ("refquat", IDENTITY)):
            if key in a and _numbers(a[key], len(plain), f"mesh {name[:60]}'s {key}") != plain:  # fmt: skip
                raise SpecError(f"the mesh {name[:60]!r} has a {key}, which is not taken")  # fmt: skip
        scale = [s * job.scale for s in _numbers(a.get("scale"), 3, "a mesh's scale", (1.0,) * 3)]  # fmt: skip
        if "file" not in a:
            digest, got = self._inline(a, name)
        else:
            file = a["file"]
            if not file.lower().endswith(FORMATS):
                if seen:
                    return None
                raise SpecError(f"{what} collides as {file[:200]!r}: STL and OBJ are read")  # fmt: skip
            digest, got = job.read(posixpath.join(self.meshdir, file))
        if seen:
            return [digest], scale, None
        digests = job.pieces(name[:200], got, scale)
        volumes = [
            job.volume({"type": "mesh", "mesh": d, "scale": scale}) for d in digests
        ]
        return digests, scale, volumes

    def _inline(self, a: dict, name: str):
        import numpy as np

        points = _numbers(a.get("vertex"), None, f"mesh {name[:60]}'s vertex")
        if len(points) % 3 or len(points) < 12:
            raise SpecError(f"the mesh {name[:60]!r} has not three numbers to a vertex")
        points = np.array(points).reshape(-1, 3)
        if "face" in a:
            index = np.array(_numbers(a["face"], None, "a mesh's face"))
            if len(index) % 3 or index.min() < 0 or index.max() >= len(points) or (index % 1).any():  # fmt: skip
                raise SpecError(f"the mesh {name[:60]!r} has not three of its vertices to a triangle")  # fmt: skip
            got = mesh._made(points[index.astype(int).reshape(-1, 3)], name[:60])
        else:
            got = mesh.hull(points, name[:60])
        return self.job.store.put(mesh.to_stl(got)), got


class _Of:
    """A dict of attributes, for :meth:`_Import.attributes`."""

    def __init__(self, attrib: dict):
        self.attrib = attrib


# ---- both


def load_file(
    file: str | Path,
    store: AssetStore,
    root: str | Path | None = None,
    mount: str | None = None,
    name: str | None = None,
    colliders: str = "hull",
    scale: float = 1.0,
    body: str | None = None,
    free: list[str] | tuple[str, ...] = (),
    looks: bool = False,
    source: dict | None = None,
    raw: bytes | None = None,
) -> tuple[str, dict]:
    """The digest of the record made of a URDF or an MJCF file, and the report the module doc describes. The record
    is validated before it is stored. ``source`` is what its own says beside the format and the digest, and ``raw`` the
    file's bytes, for who has read them already. SpecError when the file is refused."""
    if colliders not in mesh.HOW:
        raise SpecError(f"colliders are made by one of {', '.join(mesh.HOW)}, not {colliders}")  # fmt: skip
    file = Path(file)
    root = Path(root) if root is not None else file.parent
    if raw is None:
        with open(file, "rb") as f:
            raw = f.read(XML_BYTES + 1)
    tree = parse_xml(raw)
    # What the file names is beside it: where that is below the root.
    try:
        beside = file.parent.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        raise SpecError("the file is not below the folder that was given") from None
    job = _Import(store, root.resolve(), colliders, scale, looks)
    whole, prefix = job.bytes_of, "" if beside == "." else beside + "/"
    job.bytes_of = lambda n, *limit: whole(n if "://" in n or n.startswith("/") else prefix + n, *limit)  # fmt: skip
    if tree.tag == "robot":
        kind = "urdf"
        if body is not None:
            raise SpecError("--body is for an MJCF model")
        _urdf(job, tree)
    elif tree.tag == "mujoco":
        kind = "mjcf"
        if looks:
            raise SpecError("--looks is for a URDF")
        found = _Mjcf(job, tree, body)
        mount = mount or ("standing" if found.standing else "mounted")
    else:
        raise SpecError(f"the file is a <{str(tree.tag)[:40]}>, neither a URDF's <robot> nor an MJCF's <mujoco>")  # fmt: skip
    for pair in free:
        ends = [job.names["link"].get(n) for n in pair.split(":")]
        if len(ends) != 2 or None in ends or ends[0] == ends[1]:
            raise SpecError(f"--free {pair[:100]!r} is not two links of the file, <link>:<link>")  # fmt: skip
        if ends not in job.free and ends[::-1] not in job.free:
            job.free.append(ends)
    given = name or tree.get("name") or tree.get("model") or file.stem
    sha = hashlib.sha256(raw).hexdigest()
    record = job.record(given, kind, sha, mount or "mounted")
    record["source"] |= source or {}
    text = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    asset = asset_spec.load(text, store)
    digest = store.put(text.encode("utf-8"))
    report = {
        "asset": digest,
        "name": asset.name,
        "mount": record["mount"],
        "links": len(record["links"]),
        "joints": len(record["joints"]),
        "renamed": job.renamed,
        "left_out": dict(sorted(job.left_out.items())),
        "colliders": job.colliders,
        "overlaps": overlaps(
            asset, {ours: own for own, ours in job.names["link"].items()}
        ),
    }
    return digest, report


def overlaps(asset: asset_spec.Asset, names: dict[str, str]) -> list[dict]:
    """The pairs of links of the asset that are in each other at rest, by ``names``, the file's own for each."""
    thing = {"name": asset.name, "spec": asset.spec, "pos": [0.0] * 3, "quat": IDENTITY}
    one = layout.solid(thing)
    found: dict[tuple[str, str], float] = {}
    for o in layout.overlapping([one], OVERLAP):
        found.setdefault(tuple(sorted((names[one.links[o.i]], names[one.links[o.j]]))), o.depth)  # fmt: skip
    return [{"links": list(pair), "depth": depth, "free": ":".join(pair)} for pair, depth in found.items()]  # fmt: skip


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--file", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--root")
    ap.add_argument("--mount", choices=asset_spec.MOUNTS)
    ap.add_argument("--name")
    ap.add_argument("--body")
    ap.add_argument("--free", action="append", default=[])
    ap.add_argument("--colliders", choices=mesh.HOW, default="hull")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--looks", action="store_true")
    a = ap.parse_args(argv)
    try:
        _, report = load_file(a.file, AssetStore(a.store), a.root, a.mount, a.name, a.colliders, a.scale, a.body, a.free, a.looks)  # fmt: skip
    except SpecError as e:
        print(f"scenes.asset_import: {e}", file=sys.stderr)
        return 4
    except (ValueError, OSError, ImportError) as e:
        print(f"scenes.asset_import: {e}", file=sys.stderr)
        return 1
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
