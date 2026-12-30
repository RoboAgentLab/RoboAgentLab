"""A compiled scene or an asset written as USD or as SDF (``infra/gen_scene``), for a simulator that is not MuJoCo.

    python -m pi_embodied_services.scenes.export --to usd|sdf --out <dir> --store <dir> (--scene scene.xml | --asset <SHA-256>)

What is written is made from the compiler's own MJCF, which :func:`compile.read_scene` reads back first, so that there is
one reading of a scene and nothing foreign gets in. ``usd`` gives ``scene.usda`` (text, UsdGeom, UsdPhysics and
UsdPreviewSurface) and ``sdf`` gives ``scene.sdf`` (SDFormat 1.8, the first with capsules) with ``meshes/*.obj``; both have their pictures
in ``textures/``. Prints one JSON object: ``file``, its ``sha256``, and ``lost``, what the format has no place for or what would mean
something else in it. There is no import from either.

Kept in both: every body in its place, shapes that collide and shapes that are only seen, each link's mass, centre and inertia
(worked out here from the shapes where a spec gives densities), sliding friction, joints with their limits and damping, colours,
roughness, metal and pictures, cameras and lights, and the gravity.

What differs is said in ``lost``, always when it applies:

- contacts: neither format has MuJoCo's solver, its softness, or its rule that the larger friction counts. Twisting and
  rolling friction are left out of USD;
- a joint's dry friction and the softness of its limits (USD); a joint of an SDF is zero where the asset is at rest, so its
  limits are counted from there;
- pairs of links that must not touch (SDF: a simulator that reads it leaves out the pairs a joint joins, and no others);
- a camera's picture size (USD), and that a light casts no shadow (USD).

Neither file was loaded into Isaac Sim, Drake or Gazebo by this platform; the tests read the USD with OpenUSD's own library and
compare masses, frames and joints with MuJoCo's model.

Needs numpy, and scipy when a mesh collides.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

import numpy as np

from pi_embodied_services.scenes import asset_spec, mesh, picture
from pi_embodied_services.scenes.asset_store import DIGEST, AssetStore
from pi_embodied_services.scenes.compile import GROUND, asset_mjcf, read_scene
from pi_embodied_services.scenes.spec import SpecError, _matrix

TO = ("usd", "sdf")


def _floats(el, key: str, plain=None) -> list[float]:
    text = el.get(key)
    return list(plain) if text is None else [float(w) for w in text.split()]


def linear(c: float) -> float:
    """A share of a screen's colour as the share of light: the other way of ``glb.srgb``."""
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _pose(pos, quat) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = _matrix(quat), pos
    return out


def _of(el) -> np.ndarray:
    return _pose(_floats(el, "pos", (0, 0, 0)), _floats(el, "quat", (1, 0, 0, 0)))


def quaternion(m: np.ndarray) -> list[float]:
    """The unit quaternion (w, x, y, z) of a rotation."""
    k = np.array([
        [m[0, 0] - m[1, 1] - m[2, 2], 0, 0, 0],
        [m[0, 1] + m[1, 0], m[1, 1] - m[0, 0] - m[2, 2], 0, 0],
        [m[0, 2] + m[2, 0], m[1, 2] + m[2, 1], m[2, 2] - m[0, 0] - m[1, 1], 0],
        [m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], np.trace(m)],
    ])  # fmt: skip
    x, y, z, w = np.linalg.eigh(k)[1][:, -1]
    q = np.array([w, x, y, z])
    return (q if w >= 0 else -q).tolist()


def _toward(axis) -> np.ndarray:
    """A rotation that turns x to ``axis``."""
    a = np.array(axis, float) / np.linalg.norm(axis)
    side = np.cross(a, np.eye(3)[np.argmin(np.abs(a))])
    side /= np.linalg.norm(side)
    return np.stack([a, side, np.cross(a, side)], axis=1)


def _solid(points: np.ndarray, faces: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:  # fmt: skip
    """The volume of a closed mesh, its centre, and its second moments about that, for a density of one."""
    a, b, c = (points[faces[:, i]] for i in range(3))
    v = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6
    volume = v.sum()
    centre = (v[:, None] * (a + b + c)).sum(axis=0) / 4 / volume
    a, b, c = a - centre, b - centre, c - centre
    s = a + b + c
    moments = sum(np.einsum("i,ij,ik->jk", v, p, p) for p in (a, b, c, s)) / 20
    return volume, centre, moments


def _filled(kind: str, size: list[float]) -> tuple[float, np.ndarray]:
    """The volume of a primitive about its middle, and its second moments."""
    if kind == "box":
        volume = 8 * size[0] * size[1] * size[2]
        d = [volume * s * s / 3 for s in size]
    elif kind == "sphere":
        volume = 4 / 3 * math.pi * size[0] ** 3
        d = [volume * size[0] ** 2 / 5] * 3
    else:
        r, h = size
        volume = 2 * math.pi * r * r * h
        across, along = volume * r * r / 4, volume * h * h / 3
        if kind == "capsule":
            # A ball cut in two, its halves past the ends.
            ball = 4 / 3 * math.pi * r**3
            across += ball * r * r / 5
            along += ball * (r * r / 5 + h * h + 3 / 4 * h * r)
            volume += ball
        d = [across, across, along]
    return volume, np.diag(d)


class _Model:
    """What both writers need of the compiled model: its links flat, each with the frame it has in the world at rest."""

    def __init__(self, root):
        self.name = root.get("model")
        self.root = root
        option = root.find("option")
        self.gravity = _floats(option, "gravity")
        flag = option.find("flag")
        self.neighbours_touch = flag is not None and flag.get("filterparent") == "disable"  # fmt: skip
        self.meshes, self.materials = {}, {}
        for el in root.findall("asset/mesh"):
            points = np.array(_floats(el, "vertex")).reshape(-1, 3)
            uv = None if el.get("texcoord") is None else np.array(_floats(el, "texcoord")).reshape(-1, 2)  # fmt: skip
            if el.get("face") is None:
                made = mesh.hull(points, "a piece")
                points, faces = made.vertices.astype(float), made.faces
            else:
                faces = np.array([int(w) for w in el.get("face").split()]).reshape(-1, 3)  # fmt: skip
            self.meshes[el.get("name")] = (points, faces, uv)
        for el in root.findall("asset/material"):
            self.materials[el.get("name")] = el
        self.textures = [el.get("name") for el in root.findall("asset/texture")]
        self.links: list[dict] = []
        self.world = root.find("worldbody")
        self.ground = next((g for g in self.world.findall("geom")), None)
        for body in self.world.findall("body"):
            self._link(body, np.eye(4), None)
        self.apart = [(el.get("body1"), el.get("body2")) for el in root.findall("contact/exclude")]  # fmt: skip

    def _link(self, body, at: np.ndarray, parent: int | None) -> None:
        at = at @ _of(body)
        joint = body.find("joint")
        link = {
            "name": body.get("name"), "at": at, "parent": parent, "body": body, "joint": joint,
            "free": body.find("freejoint") is not None,
        }  # fmt: skip
        geoms = body.findall("geom")
        link["solid"] = [g for g in geoms if g.get("contype") != "0"]
        link["seen"] = [g for g in geoms if g.get("contype") == "0"]
        link["mass"] = self._mass(body, link["solid"])
        self.links.append(link)
        me = len(self.links) - 1
        link["group"] = me if parent is None else self.links[parent]["group"]
        for below in body.findall("body"):
            self._link(below, at, me)

    def _mass(self, body, geoms) -> tuple[float, np.ndarray, np.ndarray]:
        """A link's mass, its centre, and its inertia about that, in its own axes."""
        own = body.find("inertial")
        if own is not None:
            xx, yy, zz, xy, xz, yz = _floats(own, "fullinertia")
            return float(own.get("mass")), np.array(_floats(own, "pos")), np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])  # fmt: skip
        parts = []
        for g in geoms:
            if g.get("mesh"):
                points, faces, _ = self.meshes[g.get("mesh")]
                volume, centre, moments = _solid(points, faces)
            else:
                volume, moments = _filled(g.get("type"), _floats(g, "size"))
                centre = np.zeros(3)
            density = float(g.get("mass")) / volume if g.get("mass") else float(g.get("density"))  # fmt: skip
            turn = _of(g)
            parts.append((density * volume, turn[:3, :3] @ centre + turn[:3, 3], density * turn[:3, :3] @ moments @ turn[:3, :3].T))  # fmt: skip
        mass = sum(m for m, _, _ in parts)
        if not mass > 0:
            return 0.0, np.zeros(3), np.zeros((3, 3))
        centre = sum(m * c for m, c, _ in parts) / mass
        moments = sum(s + m * np.outer(c - centre, c - centre) for m, c, s in parts)
        return mass, centre, np.trace(moments) * np.eye(3) - moments

    def look(self, g) -> dict:
        m = self.materials.get(g.get("material"))
        out = {"rgba": _floats(g, "rgba"), "texture": None, "roughness": None, "metallic": None, "tile": None}  # fmt: skip
        if m is not None:
            out["texture"] = m.get("texture")
            for key in ("roughness", "metallic"):
                out[key] = None if m.get(key) is None else float(m.get(key))
            if m.get("texrepeat"):
                out["tile"] = 1 / _floats(m, "texrepeat")[0]
        return out

    def floor(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The ground as two triangles with a picture's coordinates."""
        x, y, _ = _floats(self.ground, "size")
        points = np.array([[-x, -y, 0], [x, -y, 0], [x, y, 0], [-x, y, 0]], float)
        tile = self.look(self.ground)["tile"]
        uv = points[:, :2] * [1, -1] / tile if tile else np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float)  # fmt: skip
        return points, np.array([[0, 1, 2], [0, 2, 3]]), uv


# ---------------------------------------------------------------------------
# USD


def _n(x: float) -> str:
    return f"{float(x) + 0.0:.9g}"


def _t(xs) -> str:
    return "(" + ", ".join(_n(x) for x in xs) + ")"


def _list(rows) -> str:
    return "[" + ", ".join(rows) + "]"


class _Usd:
    def __init__(self, model: _Model):
        self.m, self.out, self.depth = model, [], 0
        self.lost: dict[str, None] = {}
        self.looks: dict[tuple, str] = {}
        self.rubs: dict[float, str] = {}

    def line(self, text: str = "") -> None:
        self.out.append("    " * self.depth + text if text else "")

    def prim(self, kind: str, name: str, apis=(), body=(), below=None) -> None:
        # The names are the compiler's: small letters, digits and underscores. What this module adds has a capital, or "pi_".
        meta = f' (\n{"    " * (self.depth + 1)}prepend apiSchemas = [{", ".join(json.dumps(a) for a in apis)}]\n{"    " * self.depth})' if apis else ""  # fmt: skip
        self.line(f'def {kind + " " if kind else ""}"{name}"{meta}')
        self.line("{")
        self.depth += 1
        for text in body:
            self.line(text)
        if below:
            below()
        self.depth -= 1
        self.line("}")

    @staticmethod
    def place(at: np.ndarray, scale=None) -> list[str]:
        order = ["xformOp:translate", "xformOp:orient"] + (["xformOp:scale"] if scale is not None else [])  # fmt: skip
        return [
            f"double3 xformOp:translate = {_t(at[:3, 3])}",
            f"quatd xformOp:orient = {_t(quaternion(at[:3, :3]))}",
            *([f"double3 xformOp:scale = {_t(scale)}"] if scale is not None else []),
            f"uniform token[] xformOpOrder = {json.dumps(order)}",
        ]

    def look(self, g) -> str:
        look = self.m.look(g)
        key = (tuple(look["rgba"]), look["texture"], look["roughness"], look["metallic"])  # fmt: skip
        return self.looks.setdefault(key, f"look_{len(self.looks)}")

    def rub(self, g) -> str:
        mu = _floats(g, "friction")[0]
        return self.rubs.setdefault(mu, f"friction_{len(self.rubs)}")

    def shape(self, name: str, g, solid: bool, floor=None) -> None:
        look, at = self.m.look(g), _of(g)
        apis, body, kind = ["MaterialBindingAPI"], [], g.get("type")
        body.append(f"rel material:binding = </World/Looks/{self.look(g)}>")
        body.append(f"color3f[] primvars:displayColor = [{_t(linear(c) for c in look['rgba'][:3])}]")  # fmt: skip
        body.append(f"float[] primvars:displayOpacity = [{_n(look['rgba'][3])}]")
        if solid:
            apis += ["PhysicsCollisionAPI"]
            body.append(f"rel material:binding:physics = </World/Looks/{self.rub(g)}>")
            if g.get("group") == "3":
                body.append('uniform token purpose = "guide"')
        scale = None
        if floor is not None or g.get("mesh"):
            kind = "Mesh"
            points, faces, uv = floor or self.m.meshes[g.get("mesh")]
            low, high = points.min(axis=0), points.max(axis=0)
            body += [
                f"int[] faceVertexCounts = {_list(['3'] * len(faces))}",
                f"int[] faceVertexIndices = {_list(str(i) for i in faces.reshape(-1))}",
                f"point3f[] points = {_list(_t(p) for p in points)}",
                f"float3[] extent = [{_t(low)}, {_t(high)}]",
                'uniform token subdivisionScheme = "none"',
            ]
            if uv is not None:
                # In USD a picture's second coordinate counts from its bottom.
                body.append(f'texCoord2f[] primvars:st = {_list(_t((u, 1 - v)) for u, v in uv)} (\n{"    " * (self.depth + 2)}interpolation = "vertex"\n{"    " * (self.depth + 1)})')  # fmt: skip
            if solid:
                apis.append("PhysicsMeshCollisionAPI")
                body.append('uniform token physics:approximation = "convexHull"')
        elif kind == "plane":
            kind = "Plane"
            x, y, _ = _floats(g, "size")
            body += ['uniform token axis = "Z"', f"double width = {_n(2 * x)}", f"double length = {_n(2 * y)}"]  # fmt: skip
        else:
            size = _floats(g, "size")
            if kind == "box":
                kind, scale = "Cube", size
                body.append("double size = 2")
            else:
                kind = {"sphere": "Sphere", "cylinder": "Cylinder", "capsule": "Capsule"}[kind]  # fmt: skip
                body.append(f"double radius = {_n(size[0])}")
                if kind != "Sphere":
                    body += ['uniform token axis = "Z"', f"double height = {_n(2 * size[1])}"]  # fmt: skip
        self.prim(kind, name, apis, body + self.place(at, scale))

    def camera(self, el, at: np.ndarray) -> None:
        w, h = (int(x) for x in el.get("resolution").split())
        tall = 24.0
        focal = tall / 2 / math.tan(math.radians(float(el.get("fovy"))) / 2)
        self.lost["the size in pixels of a camera's picture: only its shape is kept"] = None  # fmt: skip
        self.prim("Camera", "Camera_" + self.own(el.get("name")), (), [
            f"float focalLength = {_n(focal)}", f"float verticalAperture = {_n(tall)}",
            f"float horizontalAperture = {_n(tall * w / h)}", "float2 clippingRange = (0.01, 1000)", *self.place(at),
        ])  # fmt: skip

    @staticmethod
    def own(name: str) -> str:
        return name.rpartition("/")[2]

    def path(self, link: dict) -> str:
        whose, _, own = link["name"].rpartition("/")
        # A room's name has no slash: it is a body like another.
        return f"/World/{whose}/{own}" if whose else f"/World/{own}"

    def link(self, i: int, link: dict) -> None:
        moves = link["free"] or link["parent"] is not None
        apis, body = [], self.place(link["at"])
        if moves:
            mass, centre, inertia = link["mass"]
            about, axes = np.linalg.eigh(inertia)
            if np.linalg.det(axes) < 0:
                axes[:, 0] = -axes[:, 0]
            apis = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
            body += [
                f"float physics:mass = {_n(mass)}",
                f"point3f physics:centerOfMass = {_t(centre)}",
                f"float3 physics:diagonalInertia = {_t(about)}",
                f"quatf physics:principalAxes = {_t(quaternion(axes))}",
            ]
        apart = [b if a == link["name"] else a for a, b in self.m.apart if link["name"] == a]  # fmt: skip
        if apart:
            apis.append("PhysicsFilteredPairsAPI")
            where = {x["name"]: self.path(x) for x in self.m.links}
            body.append(f"rel physics:filteredPairs = {_list(f'<{where[b]}>' for b in apart)}")  # fmt: skip

        def below():
            for k, g in enumerate(link["solid"]):
                self.shape(f"solid_{k}", g, True)
            for k, g in enumerate(link["seen"]):
                self.shape(f"seen_{k}", g, False)
            for el in link["body"].findall("camera"):
                self.camera(el, _of(el))

        self.prim("Xform", self.own(link["name"]), apis, body, below)

    def joint(self, link: dict) -> None:
        up, joint = self.m.links[link["parent"]], link["joint"]
        here = np.linalg.inv(up["at"]) @ link["at"]
        body = [f"rel physics:body0 = <{self.path(up)}>", f"rel physics:body1 = <{self.path(link)}>"]  # fmt: skip
        if self.m.neighbours_touch:
            body.append("bool physics:collisionEnabled = 1")
        apis, kind, own = [], "PhysicsFixedJoint", np.eye(4)
        if joint is not None:
            hinge = joint.get("type") == "hinge"
            kind = "PhysicsRevoluteJoint" if hinge else "PhysicsPrismaticJoint"
            own[:3, :3] = _toward(_floats(joint, "axis"))
            # Where the asset rests the joint is at ``ref``: the parent's frame is where it would be at zero.
            rest, back = float(joint.get("ref")), np.eye(4)
            if hinge:
                c, s = math.cos(-rest), math.sin(-rest)
                back[1:3, 1:3] = [[c, -s], [s, c]]
            else:
                back[0, 3] = -rest
            here = here @ own @ back
            unit = 180 / math.pi if hinge else 1.0
            body.append('uniform token physics:axis = "X"')
            if joint.get("limited") == "true":
                low, high = _floats(joint, "range")
                body += [f"float physics:lowerLimit = {_n(low * unit)}", f"float physics:upperLimit = {_n(high * unit)}"]  # fmt: skip
                self.lost["the softness of a joint's limits"] = None
            if float(joint.get("damping")) > 0:
                kindred = "angular" if hinge else "linear"
                apis.append(f"PhysicsDriveAPI:{kindred}")
                # A drive that wants to stand still is the damping, for each degree a second.
                body += [
                    f'uniform token drive:{kindred}:physics:type = "force"',
                    f"float drive:{kindred}:physics:stiffness = 0",
                    f"float drive:{kindred}:physics:damping = {_n(float(joint.get('damping')) / unit)}",
                ]
            if float(joint.get("frictionloss")) > 0:
                self.lost["a joint's dry friction"] = None
        for k, at in enumerate((here, own)):
            body += [f"point3f physics:localPos{k} = {_t(at[:3, 3])}", f"quatf physics:localRot{k} = {_t(quaternion(at[:3, :3]))}"]  # fmt: skip
        self.prim(kind, f"Joint_{self.own(link['name'])}", apis, body)

    def light(self, el) -> None:
        way = np.array(_floats(el, "dir"))
        turn = _toward(-way)
        # A light shines along its own -z.
        at = np.eye(4)
        at[:3, :3] = np.stack([turn[:, 1], turn[:, 2], turn[:, 0]], axis=1)
        at[:3, 3] = _floats(el, "pos")
        body = [f"color3f inputs:color = {_t(linear(c) for c in _floats(el, 'diffuse'))}"]  # fmt: skip
        self.lost["how bright a light is, which USD counts in another unit"] = None
        if el.get("castshadow") == "false":
            self.lost["that a light casts no shadow"] = None
        if el.get("directional") == "true":
            self.prim("DistantLight", "Light_" + el.get("name"), (), [*body, "float inputs:intensity = 1000", *self.place(at)])  # fmt: skip
        else:
            self.prim("SphereLight", "Light_" + el.get("name"), ["ShapingAPI"], [
                *body, "float inputs:intensity = 10000", "float inputs:radius = 0.05",
                "float inputs:shaping:cone:angle = 45", *self.place(at),
            ])  # fmt: skip

    def materials(self) -> None:
        for (rgba, texture, rough, metal), name in self.looks.items():
            here = f"/World/Looks/{name}"
            shade = [
                'uniform token info:id = "UsdPreviewSurface"',
                f"float inputs:opacity = {_n(rgba[3])}",
                f"float inputs:roughness = {_n(0.5 if rough is None else rough)}",
                f"float inputs:metallic = {_n(metal or 0)}",
                f"color3f inputs:diffuseColor.connect = <{here}/picture.outputs:rgb>" if texture else f"color3f inputs:diffuseColor = {_t(linear(c) for c in rgba[:3])}",
                "token outputs:surface",
            ]  # fmt: skip

            def below():
                self.prim("Shader", "surface", (), shade)
                if texture:
                    self.prim(
                        "Shader",
                        "coordinates",
                        (),
                        [
                            'uniform token info:id = "UsdPrimvarReader_float2"',
                            'string inputs:varname = "st"',
                            "float2 outputs:result",
                        ],
                    )
                    self.prim("Shader", "picture", (), [
                        'uniform token info:id = "UsdUVTexture"', f"asset inputs:file = @./textures/{texture}.png@",
                        f"float2 inputs:st.connect = <{here}/coordinates.outputs:result>",
                        f"float4 inputs:scale = {_t((*(linear(c) for c in rgba[:3]), 1))}",
                        'token inputs:wrapS = "repeat"', 'token inputs:wrapT = "repeat"', 'token inputs:sourceColorSpace = "sRGB"',
                        "float3 outputs:rgb",
                    ])  # fmt: skip

            self.prim("Material", name, (), [f"token outputs:surface.connect = <{here}/surface.outputs:surface>"], below)  # fmt: skip
        for mu, name in self.rubs.items():
            self.prim("Material", name, ["PhysicsMaterialAPI"], [
                f"float physics:staticFriction = {_n(mu)}", f"float physics:dynamicFriction = {_n(mu)}", "float physics:restitution = 0",
            ])  # fmt: skip

    def write(self) -> str:
        m = self.m
        self.lost["MuJoCo's soft contacts, and its rule that of two frictions the larger counts"] = None  # fmt: skip
        self.lost["twisting and rolling friction"] = None
        self.out = ["#usda 1.0", "(", '    defaultPrim = "World"', "    kilogramsPerUnit = 1", "    metersPerUnit = 1", '    upAxis = "Z"', ")", ""]  # fmt: skip
        strength = float(np.linalg.norm(m.gravity))
        down = [g / strength for g in m.gravity] if strength else [0, 0, -1]

        def world():
            self.prim("PhysicsScene", "pi_physics", (), [f"vector3f physics:gravityDirection = {_t(down)}", f"float physics:gravityMagnitude = {_n(strength)}"])  # fmt: skip
            if m.ground is not None:
                self.shape(GROUND, m.ground, True)
                if m.look(m.ground)["texture"]:
                    # A plane has no coordinates for a picture.
                    self.shape("pi_ground_picture", m.ground, False, m.floor())
            for el in m.world.findall("light"):
                self.light(el)
            for el in m.world.findall("camera"):
                self.camera(el, _of(el))
            groups: dict[int, list[int]] = {}
            for i, link in enumerate(m.links):
                groups.setdefault(link["group"], []).append(i)
            for some in groups.values():
                whose = m.links[some[0]]["name"].rpartition("/")[0]

                def all_of(some=some):
                    for i in some:
                        self.link(i, m.links[i])
                    for i in some:
                        if m.links[i]["parent"] is not None:
                            self.joint(m.links[i])

                if whose:
                    self.prim("Xform", whose, ["PhysicsArticulationRootAPI"] if len(some) > 1 else [], (), all_of)  # fmt: skip
                else:
                    all_of()
            self.prim("Scope", "Looks", (), (), self.materials)

        self.prim("Xform", "World", (), (), world)
        return "\n".join(self.out) + "\n"


# ---------------------------------------------------------------------------
# SDF


def rpy(m: np.ndarray) -> list[float]:
    """The angles about the fixed x, y and z axes, in that order, that make a rotation."""
    pitch = math.asin(min(max(-m[2, 0], -1.0), 1.0))
    if abs(m[2, 0]) > 1 - 1e-12:
        # Straight up or down one of the other two is free.
        return [math.atan2(-m[1, 2], m[1, 1]), pitch, 0.0]
    return [math.atan2(m[2, 1], m[2, 2]), pitch, math.atan2(m[1, 0], m[0, 0])]


#: MuJoCo's camera looks along its -z with y up; an SDF's along x with z up.
_CAMERA = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])


class _Sdf:
    def __init__(self, model: _Model):
        self.m, self.out = model, []
        self.lost: dict[str, None] = {}
        self.files: dict[str, bytes] = {}

    def tag(self, depth: int, tag: str, text=None, /, close: bool = False, **attrs) -> None:  # fmt: skip
        said = "".join(f" {k}={quoteattr(v)}" for k, v in attrs.items())
        end = "" if text is None and not close else f"{escape(str(text or ''))}</{tag}>"
        self.out.append("  " * depth + f"<{tag}{said}>{end}")

    def end(self, depth: int, name: str) -> None:
        self.out.append("  " * depth + f"</{name}>")

    def pose(self, depth: int, at: np.ndarray) -> None:
        self.tag(depth, "pose", " ".join(_n(x) for x in (*at[:3, 3], *rpy(at[:3, :3]))))

    def mesh(self, name: str, floor=None) -> str:
        file = f"meshes/{name}.obj"
        if file not in self.files:
            points, faces, uv = floor or self.m.meshes[name]
            rows = [f"v {_t(p)[1:-1].replace(',', '')}" for p in points]
            if uv is not None:
                rows += [f"vt {_n(u)} {_n(1 - v)}" for u, v in uv]
            both = "{0}/{0}" if uv is not None else "{0}"
            rows += ["f " + " ".join(both.format(i + 1) for i in f) for f in faces]
            self.files[file] = ("\n".join(rows) + "\n").encode("ascii")
        return file

    def geometry(self, d: int, g, floor=None) -> None:
        self.tag(d, "geometry")
        kind = g.get("type")
        if floor is not None or g.get("mesh"):
            self.tag(d + 1, "mesh")
            self.tag(d + 2, "uri", self.mesh(g.get("mesh") or GROUND, floor))
            self.end(d + 1, "mesh")
        elif kind == "plane":
            x, y, _ = _floats(g, "size")
            self.tag(d + 1, "plane")
            self.tag(d + 2, "normal", "0 0 1")
            self.tag(d + 2, "size", f"{_n(2 * x)} {_n(2 * y)}")
            self.end(d + 1, "plane")
        else:
            size = _floats(g, "size")
            self.tag(d + 1, kind)
            if kind == "box":
                self.tag(d + 2, "size", " ".join(_n(2 * s) for s in size))
            else:
                self.tag(d + 2, "radius", _n(size[0]))
                if kind != "sphere":
                    self.tag(d + 2, "length", _n(2 * size[1]))
            self.end(d + 1, kind)
        self.end(d, "geometry")

    def shape(self, d: int, name: str, g, solid: bool, seen: bool, floor=None) -> None:
        if solid:
            self.tag(d, "collision", name=name)
            self.pose(d + 1, _of(g))
            self.geometry(d + 1, g)
            self.tag(d + 1, "surface")
            self.tag(d + 2, "friction")
            self.tag(d + 3, "ode")
            mu = _n(_floats(g, "friction")[0])
            self.tag(d + 4, "mu", mu)
            self.tag(d + 4, "mu2", mu)
            self.end(d + 3, "ode")
            self.end(d + 2, "friction")
            self.end(d + 1, "surface")
            self.end(d, "collision")
        if not seen:
            return
        look = self.m.look(g)
        self.tag(d, "visual", name=f"{name}_seen")
        self.pose(d + 1, _of(g))
        self.geometry(d + 1, g, floor)
        if look["rgba"][3] < 1:
            self.tag(d + 1, "transparency", _n(1 - look["rgba"][3]))
        self.tag(d + 1, "material")
        for key in ("ambient", "diffuse"):
            self.tag(d + 2, key, " ".join(_n(c) for c in (*look["rgba"][:3], 1)))
        if any(look[k] is not None for k in ("texture", "roughness", "metallic")):
            self.tag(d + 2, "pbr")
            self.tag(d + 3, "metal")
            if look["texture"]:
                self.tag(d + 4, "albedo_map", f"textures/{look['texture']}.png")
            for key, name_ in (("roughness", "roughness"), ("metallic", "metalness")):
                if look[key] is not None:
                    self.tag(d + 4, name_, _n(look[key]))
            self.end(d + 3, "metal")
            self.end(d + 2, "pbr")
        self.end(d + 1, "material")
        self.end(d, "visual")

    def camera(self, d: int, el) -> None:
        at = _of(el)
        at[:3, :3] = at[:3, :3] @ _CAMERA
        w, h = (int(x) for x in el.get("resolution").split())
        wide = 2 * math.atan(math.tan(math.radians(float(el.get("fovy"))) / 2) * w / h)
        self.tag(d, "sensor", name=el.get("name").rpartition("/")[2], type="camera")
        self.pose(d + 1, at)
        self.tag(d + 1, "camera")
        self.tag(d + 2, "horizontal_fov", _n(wide))
        self.tag(d + 2, "image")
        self.tag(d + 3, "width", w)
        self.tag(d + 3, "height", h)
        self.end(d + 2, "image")
        self.tag(d + 2, "clip")
        self.tag(d + 3, "near", "0.01")
        self.tag(d + 3, "far", "1000")
        self.end(d + 2, "clip")
        self.end(d + 1, "camera")
        self.end(d, "sensor")

    def model(self, some: list[dict]) -> None:
        first = some[0]
        whose, _, own = first["name"].rpartition("/")
        self.tag(2, "model", name=whose or own)
        self.pose(3, first["at"])
        still = not first["free"]
        self.tag(3, "static", "true" if still and len(some) == 1 else "false")
        if len(some) > 1:
            self.tag(3, "self_collide", "true")
        back = np.linalg.inv(first["at"])
        for link in some:
            self.tag(3, "link", name=link["name"].rpartition("/")[2])
            self.pose(4, back @ link["at"])
            mass, centre, inertia = link["mass"]
            if mass > 0:
                self.tag(4, "inertial")
                self.tag(5, "pose", " ".join(_n(x) for x in (*centre, 0, 0, 0)))
                self.tag(5, "mass", _n(mass))
                self.tag(5, "inertia")
                for key, (i, j) in {"ixx": (0, 0), "ixy": (0, 1), "ixz": (0, 2), "iyy": (1, 1), "iyz": (1, 2), "izz": (2, 2)}.items():  # fmt: skip
                    self.tag(6, key, _n(inertia[i, j]))
                self.end(5, "inertia")
                self.end(4, "inertial")
            for k, g in enumerate(link["solid"]):
                self.shape(4, f"solid_{k}", g, True, g.get("group") != "3")
            for k, g in enumerate(link["seen"]):
                self.shape(4, f"picture_{k}", g, False, True)
            for el in link["body"].findall("camera"):
                self.camera(4, el)
            self.end(3, "link")
        if still and len(some) > 1:
            self.joint("pi_world_joint", "world", own)
        for link in some[1:]:
            up = self.m.links[link["parent"]]
            self.joint("Joint_" + link["name"].rpartition("/")[2], up["name"].rpartition("/")[2], link["name"].rpartition("/")[2], link["joint"])  # fmt: skip
        self.end(2, "model")

    def joint(self, name: str, parent: str, child: str, el=None) -> None:
        kind = "fixed" if el is None else "prismatic" if el.get("type") == "slide" else "revolute"  # fmt: skip
        self.tag(3, "joint", name=name, type=kind)
        self.tag(4, "parent", parent)
        self.tag(4, "child", child)
        if el is not None:
            self.tag(4, "axis")
            self.tag(5, "xyz", " ".join(_n(x) for x in _floats(el, "axis")))
            self.tag(5, "limit")
            if el.get("limited") == "true":
                rest = float(el.get("ref"))
                low, high = _floats(el, "range")
                self.tag(6, "lower", _n(low - rest))
                self.tag(6, "upper", _n(high - rest))
                self.lost["the softness of a joint's limits"] = None
                if rest:
                    self.lost["a joint's own zero: it is where the asset rests"] = None
            else:
                self.tag(6, "lower", "-1e16")
                self.tag(6, "upper", "1e16")
            self.end(5, "limit")
            self.tag(5, "dynamics")
            self.tag(6, "damping", _n(float(el.get("damping"))))
            self.tag(6, "friction", _n(float(el.get("frictionloss"))))
            self.end(5, "dynamics")
            self.end(4, "axis")
        self.end(3, "joint")

    def light(self, el) -> None:
        self.tag(2, "light", name=el.get("name"), type="directional" if el.get("directional") == "true" else "spot")  # fmt: skip
        at = np.eye(4)
        at[:3, 3] = _floats(el, "pos")
        self.pose(3, at)
        self.tag(3, "cast_shadows", el.get("castshadow"))
        self.tag(3, "diffuse", " ".join(_n(c) for c in (*_floats(el, "diffuse"), 1)))
        self.tag(3, "direction", " ".join(_n(c) for c in _floats(el, "dir")))
        if el.get("directional") != "true":
            self.tag(3, "spot")
            for key, value in (("inner_angle", 0.6), ("outer_angle", math.pi / 4), ("falloff", 1)):  # fmt: skip
                self.tag(4, key, _n(value))
            self.end(3, "spot")
        self.end(2, "light")

    def still(self, name: str, what) -> None:
        self.tag(2, "model", name=name)
        self.tag(3, "static", "true")
        self.tag(3, "link", name="link")
        what()
        self.end(3, "link")
        self.end(2, "model")

    def write(self) -> str:
        m = self.m
        self.lost["MuJoCo's soft contacts, and its rule that of two frictions the larger counts"] = None  # fmt: skip
        self.lost["twisting and rolling friction"] = None
        if m.apart:
            self.lost["the pairs of links that must not touch"] = None
        if m.neighbours_touch and any(x["parent"] is not None for x in m.links):
            self.lost["that two links a joint joins touch each other"] = None
        self.out = ['<?xml version="1.0"?>', '<sdf version="1.8">']
        self.tag(1, "world", name=m.name)
        self.tag(2, "gravity", " ".join(_n(g) for g in m.gravity))
        for el in m.world.findall("light"):
            self.light(el)
        if m.ground is not None:
            floor = m.floor() if m.look(m.ground)["texture"] else None
            self.still(GROUND, lambda: self.shape(4, "ground", m.ground, True, True, floor))  # fmt: skip
        views = m.world.findall("camera")
        if views:
            self.still("pi_cameras", lambda: [self.camera(4, el) for el in views])
        groups: dict[int, list[dict]] = {}
        for link in m.links:
            groups.setdefault(link["group"], []).append(link)
        for some in groups.values():
            self.model(some)
        self.end(1, "world")
        self.out += ["</sdf>", ""]
        return "\n".join(self.out)


def write(root, to: str) -> tuple[str, dict[str, bytes], list[str], list[str]]:
    """Of a compiled model's root element: the file's text, the files it needs beside it but for its pictures, the digests
    of those, and what was lost."""
    if to not in TO:
        raise SpecError(f"a scene is written as one of {', '.join(TO)}")
    model = _Model(root)
    job = (_Usd if to == "usd" else _Sdf)(model)
    text = job.write()
    return text, getattr(job, "files", {}), model.textures, sorted(job.lost)


def export(to: str, out: str | Path, store: AssetStore, scene: str | Path | None = None, asset: str | None = None) -> dict:  # fmt: skip
    """The report the module doc describes. SpecError when what is named is refused."""
    if (scene is None) == (asset is None):
        raise ValueError("name one: a scene or an asset")
    if scene is not None:
        root, _ = read_scene(Path(scene).read_bytes())
    else:
        import xml.etree.ElementTree as ET

        if not DIGEST.match(asset):
            raise SpecError("the asset must be a SHA-256")
        root = ET.fromstring(asset_mjcf(asset_spec.fetch(asset, "the asset", store)))
    text, files, textures, lost = write(root, to)
    for d in textures:
        files[f"textures/{d}.png"] = store.get(d, picture.PICTURE_BYTES, "a texture of the scene")  # fmt: skip
    out, name = Path(out), "scene.usda" if to == "usd" else "scene.sdf"
    if (out / name).exists():
        raise ValueError(f"{out / name} already exists: it is never overwritten")
    for file, raw in files.items():
        (out / file).parent.mkdir(parents=True, exist_ok=True)
        (out / file).write_bytes(raw)
    out.mkdir(parents=True, exist_ok=True)
    raw = text.encode("utf-8")
    waiting = out / f".{name}.part"
    waiting.write_bytes(raw)
    os.replace(waiting, out / name)
    return {"file": name, "sha256": hashlib.sha256(raw).hexdigest(), "files": sorted(files), "lost": lost}  # fmt: skip


def main(argv=None) -> int:
    from pi_embodied_services.scenes.compile import SceneError
    from pi_embodied_services.scenes.gen import EXIT_REFUSED

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--to", choices=TO, required=True)
    for key in ("out", "store"):
        ap.add_argument(f"--{key}", required=True)
    ap.add_argument("--scene")
    ap.add_argument("--asset")
    a = ap.parse_args(argv)
    try:
        said = export(a.to, a.out, AssetStore(a.store), a.scene, a.asset)
    except (SpecError, SceneError) as e:
        print(f"scenes.export: {e}", file=sys.stderr)
        return EXIT_REFUSED
    except (ValueError, OSError, ImportError) as e:
        print(f"scenes.export: {e}", file=sys.stderr)
        return 1
    print(json.dumps(said))
    return 0


if __name__ == "__main__":
    sys.exit(main())
