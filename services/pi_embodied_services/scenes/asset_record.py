"""The asset spec's second format (``infra/gen_asset``): an object whose shapes may be mesh files.

    {
      "version": 2,
      "name": "drawer_unit",
      "mount": "standing",
      "origin": {"scale": "measured", "mass": "estimated", "friction": "prior"},
      "source": {"format": "urdf", "sha256": "<of the file it was made from>"},
      "links": [
        {"name": "body",
         "geoms": [{"type": "mesh", "mesh": "<SHA-256>", "scale": [1, 1, 1], "friction": 0.8}, {"type": "box", ...}],
         "visuals": [{"mesh": "<SHA-256>", "rgba": [0.7, 0.6, 0.5, 1]}],
         "inertial": {"mass": 6.5, "pos": [0, 0, 0.2], "inertia": [0.1, 0.1, 0.08, 0, 0, 0]}}
      ],
      "joints": [],
      "contact_free": [["body", "drawer"]]
    }

It is the first format (``asset_spec.py``) with these additions; an asset of that one stays what it was:

- a geom may be a ``mesh``: one convex piece that collides, a file of the asset store by its SHA-256
  (``asset_store.py``), with a ``scale`` along its axes. A shape that is not convex is several pieces;
- ``visuals`` are meshes that are seen and touch nothing, convex or not;
- ``inertial`` is a link's mass (kg), centre of mass and inertia about it in the link's axes (``[xx, yy, zz,
  xy, xz, yz]``, kg m^2). Its geoms then give no weight. Without it a link weighs what its geoms do;
- a link alone is an asset too, and ``joints`` may be empty. A joint may turn its child's frame against its
  parent's (``quat``), be ``fixed`` (it has no range), or be a hinge without an end (``"range": null``);
- a visual and a primitive geom may have a ``material``, as a scene's geom does (``spec.py``). A visual's texture is laid
  on it by the texture coordinates of its file, an OBJ, or, where it has none or ``tile`` is given, every so many metres
  along the axes;
- ``contact_free`` names pairs of links that never touch each other, as a robot's neighbours do not;
- ``origin`` says for the asset's scale, mass and friction where the numbers come from: ``measured`` on the
  object, ``estimated`` from pictures or by a model, a ``prior`` for its kind, or ``unstated`` by its source.
- ``source`` may also say the ``library`` it is of, its ``id`` there and its ``licence``, null where nobody knows it
  (``library.py``), and what ``made`` it: the ``provider``, its ``model`` and the SHA-256 of its ``inputs``
  (``generated.py``).

:func:`validate` needs the store the files are in, since it reads each one: that its bytes are the digest's,
that it is a mesh, and that a piece that collides is convex.
"""

from __future__ import annotations

import math

from pi_embodied_services.scenes import spec as base
from pi_embodied_services.scenes.asset_store import DIGEST, AssetStore
from pi_embodied_services.scenes.spec import SpecError

FORMAT = 2
#: The longest record.
RECORD_BYTES = 1 << 20
MAX_LINKS = 64
#: The shapes of a link that collide, and the meshes of it that are only seen.
MAX_GEOMS = 64
MAX_VISUALS = 16
#: Triangles of an asset's visual meshes, all together.
MAX_TRIANGLES = 200_000
#: Triangles of the visual meshes of one scene, one that is there twice counted once. The compiled scene has a limit
#: of bytes as well (``compile.SCENE_BYTES``), which so many come to: here it is told before they are held.
SCENE_TRIANGLES = 800_000
ORIGINS = ("measured", "estimated", "prior", "unstated")
OF = ("scale", "mass", "friction")
SOURCES = ("urdf", "mjcf", "mesh", "views", "written")
SCALE = (1e-6, 1e3)
#: Bounds of a joint's numbers, by its type: a wrist may turn more than once.
JOINTS = {"hinge": (-4 * math.pi, 4 * math.pi), "slide": (-10.0, 10.0)}
#: No edge of a mesh's box is longer (m), and no moment of inertia larger (kg m^2).
EXTENT = 20.0
INERTIA = 1e6
#: How far a moment may be over the sum of the other two: a rounding of a flat thing's.
TRIANGLE = 1e-3


def is_one(value) -> bool:
    """Whether a parsed spec says it is of this format."""
    if not isinstance(value, dict):
        return False
    version = value.get("version")
    return type(version) is int and version == FORMAT


def _digest(value, where: str) -> str:
    if not isinstance(value, str) or not DIGEST.match(value):
        raise SpecError(f"{where} must be a SHA-256: 64 digits 0-9 a-f, the name of a file in the asset store")  # fmt: skip
    return value


class _Files:
    """The meshes of one asset, each read once."""

    def __init__(self, store: AssetStore | None):
        self.store = store
        self.meshes: dict[str, object] = {}
        self.wrapped: dict[tuple, object] = {}
        self.textures: set[str] = set()
        self.sound: set[str] = set()
        self.triangles = 0

    def mesh(self, digest: str, where: str, collides: bool):
        from pi_embodied_services.scenes import mesh

        if self.store is None:
            raise SpecError(f"{where} is a file of the asset store, and no store was named")  # fmt: skip
        if digest not in self.meshes:
            raw = self.store.get(digest, mesh.MESH_BYTES, where)
            self.meshes[digest] = mesh.parse(raw, where)
        got = self.meshes[digest]
        if collides and digest not in self.sound:
            mesh.convex(got, where)
            self.sound.add(digest)
        return got

    def painted(self, digest: str, tile: float | None, where: str):
        """The mesh with the texture coordinates of its file, or those of a picture that repeats every ``tile``."""
        from pi_embodied_services.scenes import mesh

        if (digest, tile) not in self.wrapped:
            self.mesh(digest, where, False)
            got = mesh.parse_seen(self.store.get(digest, mesh.MESH_BYTES, where), where)
            if tile is not None:
                got = mesh.wrapped(got, tile)
            elif got.uv is None:
                raise SpecError(f"{where} has no texture coordinates for its material: give that a tile")  # fmt: skip
            self.wrapped[digest, tile] = got
        return self.wrapped[digest, tile]


def _shape(value: dict, where: str, files: _Files, collides: bool, look: dict | None = None) -> dict:  # fmt: skip
    """The mesh of a geom or a visual: its digest and scale, and its scaled vertices (and triangles, of a visual). One
    whose ``look`` has a texture also has ``uv``, a texture coordinate for each vertex."""
    import numpy as np

    digest = _digest(value["mesh"], f"{where}.mesh")
    given = value.get("scale", [1.0, 1.0, 1.0])
    scale = base._vector(given, f"{where}.scale", 3, -SCALE[1], SCALE[1])
    if any(abs(s) < SCALE[0] for s in scale):
        raise SpecError(f"{where}.scale has a number under {SCALE[0]:g} in size")
    got = files.mesh(digest, f"{where}.mesh", collides)
    textured = look is not None and look["texture"] is not None
    if textured:
        # The picture repeats by the metre of the thing, not of the file.
        size = abs(math.prod(scale)) ** (1 / 3)
        got = files.painted(digest, look["tile"] and look["tile"] / size, f"{where}.mesh")  # fmt: skip
    points = (got.vertices.astype(np.float64) * scale).astype(np.float32) + np.float32(0)  # fmt: skip
    size = points.max(axis=0).astype(float) - points.min(axis=0).astype(float)
    if not size.max() <= EXTENT:
        raise SpecError(f"{where} is {size.max():.4g} m long; at most {EXTENT:g} is taken (is its scale right?)")  # fmt: skip
    if collides and size.min() < base.DIMENSION[0]:
        raise SpecError(f"{where} is {size.min():.4g} m thin; nothing that collides is under {base.DIMENSION[0]:g}")  # fmt: skip
    if not collides:
        files.triangles += len(got.faces)
        if files.triangles > MAX_TRIANGLES:
            raise SpecError(f"the asset's visuals have over {MAX_TRIANGLES} triangles together")  # fmt: skip
    # The things of one scene that show the same shape hold it once.
    store, key = files.store, (digest, tuple(scale), collides)
    if textured:
        key = (*key, look["tile"])
    store.hulls += collides
    if store.shapes is not None and store.hulls > base.MAX_SHAPES:
        raise SpecError(f"the scene has over {base.MAX_SHAPES} shapes that collide")
    shared = store.shapes if store.shapes is not None else {}
    if key not in shared:
        if not collides and store.shapes is not None:
            store.triangles += len(got.faces)
            if store.triangles > SCENE_TRIANGLES:
                raise SpecError(f"the scene's visuals have over {SCENE_TRIANGLES} triangles together")  # fmt: skip
        shared[key] = {"points": tuple(map(tuple, points.tolist()))}
        if not collides:
            # A mirrored mesh would show its inside: its triangles are turned.
            faces = got.faces if math.prod(scale) > 0 else got.faces[:, ::-1]
            shared[key]["faces"] = tuple(map(tuple, faces.tolist()))
        if textured:
            shared[key]["uv"] = tuple(map(tuple, got.uv.tolist()))
    return {"mesh": digest, "scale": scale, **shared[key]}


def _pose(value: dict, where: str) -> dict:
    return {
        "pos": base._vector(value.get("pos", [0, 0, 0]), f"{where}.pos", 3, -1e3, 1e3),
        "quat": base._quat(value.get("quat", list(base.IDENTITY)), f"{where}.quat"),
    }


def _geom(value, where: str, files: _Files, weighed: bool) -> dict:
    if isinstance(value, dict) and weighed and ("mass" in value or "density" in value):
        raise SpecError(f"{where} gives a mass or a density, and its link an inertial: one of them")  # fmt: skip
    if isinstance(value, dict) and value.get("type") == "mesh":
        base._object(
            value, where, ("type", "mesh"), ("scale", "pos", "quat", "mass", "density", "friction", "rgba")
        )  # fmt: skip
        shape = _shape(value, where, files, True)
        # A sphere stands in for the mesh, so that everything else of a geom is read in the one place there is.
        plain = {k: v for k, v in value.items() if k not in ("type", "mesh", "scale")}
        rest = base._geom({**plain, "type": "sphere", "radius": 1.0}, where)
        del rest["radius"]
        out = {**rest, "type": "mesh", **shape}
    else:
        out = base._geom(value, where, base.painter(files.store, files.textures))
    if weighed:
        del out["density"]
        out["mass"] = 0.0
    return out


def _visual(value, where: str, files: _Files) -> dict:
    base._object(value, where, ("mesh",), ("scale", "pos", "quat", "rgba", "material"))
    look, more = None, {}
    if "material" in value:
        look = base._material(value["material"], f"{where}.material", files.store, files.textures)  # fmt: skip
        more = {"material": look}
    plain = (1.0,) * 4 if look and look["texture"] else base.DEFAULT_RGBA
    return {
        **_shape(value, where, files, False, look),
        **_pose(value, where),
        "rgba": base._vector(value.get("rgba", list(plain)), f"{where}.rgba", 4, 0.0, 1.0),
        **more,
    }  # fmt: skip


def _inertial(value, where: str) -> dict:
    import numpy as np

    base._object(value, where, ("mass", "inertia"), ("pos",))
    out = {
        "mass": base._number(value["mass"], f"{where}.mass", *base.MASS),
        "pos": base._vector(value.get("pos", [0, 0, 0]), f"{where}.pos", 3, -10.0, 10.0),
        "inertia": base._vector(value["inertia"], f"{where}.inertia", 6, -INERTIA, INERTIA),
    }  # fmt: skip
    xx, yy, zz, xy, xz, yz = out["inertia"]
    a, b, c = np.linalg.eigvalsh([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    if not a > 0 or c > (a + b) * (1 + TRIANGLE):
        raise SpecError(
            f"{where}.inertia is no body's: its principal moments {a:.3g}, {b:.3g} and {c:.3g} must be over 0, "
            "and none over the sum of the other two"
        )
    return out


def _link(value, where: str, files: _Files) -> dict:
    base._object(value, where, ("name", "geoms"), ("visuals", "inertial"))
    geoms, visuals = value["geoms"], value.get("visuals", [])
    if not isinstance(geoms, list) or len(geoms) > MAX_GEOMS:
        raise SpecError(f"{where}.geoms must be a list of at most {MAX_GEOMS} geoms")
    if not isinstance(visuals, list) or len(visuals) > MAX_VISUALS:
        raise SpecError(f"{where}.visuals must be a list of at most {MAX_VISUALS} meshes")  # fmt: skip
    weighed = "inertial" in value
    return {
        "name": base._name(value["name"], f"{where}.name"),
        "geoms": [_geom(g, f"{where}.geoms[{i}]", files, weighed) for i, g in enumerate(geoms)],
        "visuals": [_visual(v, f"{where}.visuals[{i}]", files) for i, v in enumerate(visuals)],
        "inertial": _inertial(value["inertial"], f"{where}.inertial") if weighed else None,
    }  # fmt: skip


def _joint(value, where: str) -> dict:
    from pi_embodied_services.scenes import asset_spec

    quat = base.IDENTITY
    if isinstance(value, dict) and "quat" in value:
        value = dict(value)
        quat = base._quat(value.pop("quat"), f"{where}.quat")
    kind = value.get("type") if isinstance(value, dict) else None
    if kind == "fixed":
        base._object(value, where, ("name", "parent", "child", "type", "origin"), ())
        # Read as a slide that has nowhere to go, for the checks of its names and its origin.
        plain = {**value, "type": "slide", "axis": [0, 0, 1], "range": [0, 1]}
        out = {
            **asset_spec._joint(plain, where, JOINTS),
            "type": "fixed",
            "range": None,
        }
    elif kind == "hinge" and value.get("range", 0) is None:
        out = {**asset_spec._joint({**value, "range": list(JOINTS["hinge"])}, where, JOINTS), "range": None}  # fmt: skip
    else:
        out = asset_spec._joint(value, where, JOINTS)
    return {**out, "quat": list(quat)}


def _origin(value, where: str) -> dict:
    base._object(value, where, OF, ())
    for key in OF:
        if not isinstance(value[key], str) or value[key] not in ORIGINS:
            raise SpecError(f"{where}.{key} must be one of {', '.join(ORIGINS)}")
    return {key: value[key] for key in OF}


def _source(value, where: str) -> dict:
    base._object(
        value, where, ("format",), ("sha256", "library", "id", "licence", "made")
    )
    if not isinstance(value["format"], str) or value["format"] not in SOURCES:
        raise SpecError(f"{where}.format must be one of {', '.join(SOURCES)}")
    out = {"format": value["format"]}
    if "sha256" in value:
        out["sha256"] = _digest(value["sha256"], f"{where}.sha256")
    if "library" in value:
        if "licence" not in value:
            raise SpecError(f"{where} is of a library: it needs its licence, null when that is not known")  # fmt: skip
        out["library"] = base._text(value["library"], f"{where}.library")
    if "id" in value:
        out["id"] = base._text(value["id"], f"{where}.id")
    if "licence" in value:
        given = value["licence"]
        out["licence"] = None if given is None else base._text(given, f"{where}.licence")  # fmt: skip
    if "made" in value:
        made, at = value["made"], f"{where}.made"
        base._object(made, at, ("provider", "model", "inputs"), ())
        if not isinstance(made["inputs"], dict) or not 1 <= len(made["inputs"]) <= 8:
            raise SpecError(f"{at}.inputs must be an object of 1 to 8 SHA-256 by what they are of")  # fmt: skip
        out["made"] = {
            "provider": base._text(made["provider"], f"{at}.provider"),
            "model": None if made["model"] is None else base._text(made["model"], f"{at}.model"),
            "inputs": {base._name(k, f"{at}.inputs"): _digest(v, f"{at}.inputs.{k}") for k, v in made["inputs"].items()},
        }  # fmt: skip
    return out


def _free(value, where: str, known: set[str]) -> list[list[str]]:
    if not isinstance(value, list) or len(value) > MAX_LINKS * (MAX_LINKS - 1) // 2:
        raise SpecError(f"{where} must be a list of pairs of links")
    out = []
    for i, pair in enumerate(value):
        ok = isinstance(pair, list) and len(pair) == 2 and all(isinstance(p, str) for p in pair)  # fmt: skip
        if not ok or not set(pair) <= known or pair[0] == pair[1]:
            raise SpecError(f"{where}[{i}] must be the names of two different links")
        if pair in out or pair[::-1] in out:
            raise SpecError(f"{where}[{i}] is there twice")
        out.append(list(pair))
    return out


def validate(value, at: str, store: AssetStore | None) -> tuple[dict, list[str]]:
    """The normal form of a spec of this format, and the digests of the files it names. SpecError when it is
    refused. (Called by ``asset_spec.validate``, which tells the formats apart.)"""
    from pi_embodied_services.scenes import asset_spec

    base._object(
        value,
        at.rstrip(".") or "the spec",
        ("version", "name", "mount", "origin", "links", "joints"),
        ("description", "source", "contact_free", "prior"),
    )
    mount, links, joints = value["mount"], value["links"], value["joints"]
    if not isinstance(mount, str) or mount not in asset_spec.MOUNTS:
        raise SpecError(f"{at}mount must be one of {', '.join(asset_spec.MOUNTS)}")
    if not isinstance(links, list) or not 1 <= len(links) <= MAX_LINKS:
        raise SpecError(f"{at}links must be a list of 1 to {MAX_LINKS} links")
    if not isinstance(joints, list) or len(joints) >= MAX_LINKS:
        raise SpecError(f"{at}joints must be a list of at most {MAX_LINKS - 1} joints")
    files = _Files(store)
    out = {
        "version": FORMAT,
        "name": base._name(value["name"], f"{at}name"),
        "description": base._text(value.get("description", ""), f"{at}description"),
        "mount": mount,
        "origin": _origin(value["origin"], f"{at}origin"),
        "source": _source(value.get("source", {"format": "written"}), f"{at}source"),
        "links": [_link(v, f"{at}links[{i}]", files) for i, v in enumerate(links)],
        "joints": [_joint(v, f"{at}joints[{i}]") for i, v in enumerate(joints)],
        "prior": asset_spec._prior(value.get("prior", {}), f"{at}prior"),
    }
    known = asset_spec._names(out["links"], f"{at}links")
    asset_spec._names(out["joints"], f"{at}joints")
    asset_spec._tree(out["links"], out["joints"], at)
    out["contact_free"] = _free(value.get("contact_free", []), f"{at}contact_free", set(known))  # fmt: skip
    if not any(link["geoms"] for link in out["links"]):
        raise SpecError(f"{at}links have no geom: nothing of the asset would collide")
    _weights(out, at)
    return out, sorted({*files.meshes, *files.textures})


def _weights(asset: dict, at: str) -> None:
    """SpecError when a joint, or the free root, would move something of no mass: what hangs on it by fixed joints
    counts, since the simulator moves the two as one."""
    from pi_embodied_services.scenes import asset_spec

    root = asset_spec.root_of(asset)
    held = {j["child"]: j["parent"] for j in asset["joints"] if j["type"] == "fixed"}
    heavy = set()
    for link in asset["links"]:
        if link["geoms"] or link["inertial"]:
            top = link["name"]
            while top in held:
                top = held[top]
            heavy.add(top)
    for i, link in enumerate(asset["links"]):
        name = link["name"]
        still = name in held or (name == root and asset["mount"] == "mounted")
        if not still and name not in heavy:
            raise SpecError(f"{at}links[{i}] {name} moves and has no mass: it needs a geom or an inertial")  # fmt: skip
