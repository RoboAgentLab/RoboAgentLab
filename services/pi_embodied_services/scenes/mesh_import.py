"""One mesh file made into a record of the asset store (``infra/gen_asset``): an object of one link.

    python -m pi_embodied_services.scenes.mesh_import --file mug.glb --store <dir> [--name mug]
        [--scale 1.0 | --longest 0.12 | --fit 0.1 0.1 0.12] [--up y|z] [--turn 0] [--mass 0.3 | --density 400] [--friction 0.8]
        [--colliders hull|coacd] [--mount standing|mounted] [--licence <text>]

GLB (``glb.py``), OBJ with its material library, and STL are read. Prints one JSON object: ``asset``, the SHA-256 a scene
names the record by, and what became of the file: its ``size`` in metres, its ``triangles``, the ``colliders`` (convex pieces
and how far the farthest corner is outside of them), its ``textures``, and what was ``left_out``. Exit 0, 4 when the file
is refused, 1 on anything else.

What is seen is the mesh itself, one visual for each look it has, with its colour, its base colour picture (made into the
store's one kind, ``picture.py``) and its texture coordinates. What collides are convex pieces of it all: the hull, or
CoACD's. The object's frame is turned so that z is up (a GLB has y up, by its standard; an OBJ or an STL says
nothing, and is taken as z up unless ``--up`` says y) and is under the middle of it, at its lowest point. A thing's front is its +y (``variants.py``), where the standard has a GLB's
z; many files do not keep to that, and ``--turn`` turns one by so many degrees about z.

A mesh from a library or a model often has no true size: ``--scale`` multiplies the file's, ``--longest`` makes its longest
edge so many metres, and ``--fit`` makes it as large as goes into a box of these edges. It has no weight at all: that
is a density's, water's when nobody says. ``origin`` in the record says ``unstated`` of what nobody said and ``estimated``
of what the caller did, who may say more in :func:`load`.

An OBJ's material library and pictures are looked for beside it and below, never through a symbolic link.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import posixpath
import re
import sys
from pathlib import Path

import numpy as np

from pi_embodied_services.scenes import asset_record, asset_spec, glb, mesh, picture
from pi_embodied_services.scenes import spec as base
from pi_embodied_services.scenes.asset_store import AssetStore
from pi_embodied_services.scenes.glb import Part
from pi_embodied_services.scenes.spec import SpecError

FORMATS = (".glb", ".obj", ".stl")
MTL_BYTES = 1 << 20
#: The least edge of the box a mesh has before it is made another size: a flat one is no object.
FLAT = 1e-9


def _materials(raw: bytes) -> dict[bytes, dict]:
    """Of a material library, each material's colour and the name of its picture."""
    out: dict[bytes, dict] = {}
    now: dict = {}
    for line in raw.splitlines():
        key, _, rest = line.strip().partition(b" ")
        rest = rest.strip()
        if key == b"newmtl":
            now = out.setdefault(rest, {})
        elif key == b"Kd":
            try:
                rgb = [float(w) for w in rest.split()]
            except ValueError:
                rgb = []
            if len(rgb) == 3 and all(0 <= c <= 1 for c in rgb):
                now["rgba"] = (*rgb, 1.0)
        elif key == b"map_Kd":
            # Options come before the name, each with a word or some of its own: then the name is the last word.
            now["file"] = rest.split()[-1] if rest.startswith(b"-") else rest
    return out


def _obj(raw: bytes, read, left_out: collections.Counter) -> list[Part]:
    """The parts of an OBJ, one for each material it uses. ``read`` gives the bytes of a file beside it."""
    whole = mesh.parse(raw, "the OBJ")
    points, uv, corners, libraries = [], [], collections.defaultdict(list), []
    now = b""
    for line in raw.splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == b"v":
            points.append([float(x) for x in words[1:4]])
        elif words[0] == b"vt":
            try:
                uv.append([float(words[1]), 1.0 - float(words[2])])
            except (ValueError, IndexError):
                raise SpecError("the OBJ has a texture coordinate that is not two numbers") from None  # fmt: skip
        elif words[0] == b"usemtl":
            now = line.strip().partition(b" ")[2].strip()
        elif words[0] == b"mtllib":
            libraries.append(line.strip().partition(b" ")[2].strip())
        elif words[0] == b"f":
            at = []
            for w in words[1:]:
                a = w.split(b"/")
                try:
                    v, t = int(a[0]), int(a[1]) if len(a) > 1 and a[1] else None
                except ValueError:
                    raise SpecError("the OBJ has a corner that is no vertex") from None
                t = None if t is None else t - 1 if t > 0 else len(uv) + t
                at.append((v - 1 if v > 0 else len(points) + v, t))
            corners[now] += [(at[0], at[k], at[k + 1]) for k in range(1, len(at) - 1)]
    looks: dict[bytes, dict] = {}
    for name in libraries[:8]:
        try:
            looks |= _materials(read(name.decode("utf-8", "replace"), MTL_BYTES))
        except SpecError:
            left_out["material library that is not there"] += 1
    if not looks or not any(name in looks for name in corners):
        return [Part(whole.vertices.astype(np.float64)[whole.faces])]
    points, uv = np.array(points), np.array(uv).reshape(-1, 2)
    out = []
    for name, faces in corners.items():
        look = looks.get(name, {})
        index = np.array([[v for v, _ in f] for f in faces])
        part = {"rgba": look.get("rgba", Part.rgba)}
        turned = [t for f in faces for _, t in f]
        if "file" in look:
            if None in turned or min(turned) < 0 or max(turned) >= len(uv):
                left_out["picture without texture coordinates"] += 1
            else:
                try:
                    part["picture"] = read(look["file"].decode("utf-8", "replace"), picture.PICTURE_BYTES)  # fmt: skip
                    part["uv"] = uv[np.array(turned)].reshape(-1, 3, 2)
                    # The colour beside a picture is for whoever cannot show it.
                    part["rgba"] = (1.0,) * 4
                except SpecError:
                    left_out["picture that is not there"] += 1
        out.append(Part(points[index], **part))
    return out


def parts_of(raw: bytes, suffix: str, read=None) -> tuple[list[Part], collections.Counter]:  # fmt: skip
    """The parts of a file of :data:`FORMATS`, in its own axes and unit, and what was left out of it."""

    def nothing(name: str, limit: int) -> bytes:
        raise SpecError(f"{name[:200]!r} is another file, and none was given")

    left_out: collections.Counter = collections.Counter()
    if suffix == ".glb":
        found, said = glb.parts(raw)
        left_out.update(said)
    elif suffix == ".obj":
        found = _obj(raw, read or nothing, left_out)
    elif suffix == ".stl":
        got = mesh._stl(raw, "the file")
        if got is None:
            raise SpecError("the file is no STL")
        found = [Part(got.vertices.astype(np.float64)[got.faces])]
    else:
        raise SpecError(f"a file {suffix[:20]!r} is not read: {', '.join(FORMATS)} are")
    return found, left_out


def _same(p: Part) -> tuple:
    return (p.rgba, p.picture, p.roughness, p.metallic, p.uv is None)


def _together(found: list[Part], most: int, left_out: collections.Counter) -> list[Part]:  # fmt: skip
    """The parts of one look as one, and, where they are still more than ``most``, the smallest as one of their mean colour."""
    groups: dict[tuple, list[Part]] = {}
    for p in found:
        groups.setdefault(_same(p), []).append(p)
    out = []
    for (rgba, seen, rough, metal, bare), some in groups.items():
        uv = None if bare else np.concatenate([p.uv for p in some])
        out.append(Part(np.concatenate([p.corners for p in some]), uv, rgba, seen, rough, metal))  # fmt: skip
    if len(out) <= most:
        return out
    order = sorted(range(len(out)), key=lambda i: (-len(out[i].corners), i))
    kept, rest = sorted(order[: most - 1]), sorted(order[most - 1 :])
    left_out["look of a small part"] += len(rest)
    n = np.array([len(out[i].corners) for i in rest], float)
    mean = tuple(float(c) for c in (np.array([out[i].rgba for i in rest]) * n[:, None]).sum(axis=0) / n.sum())  # fmt: skip
    return [*(out[i] for i in kept), Part(np.concatenate([out[i].corners for i in rest]), rgba=mean)]  # fmt: skip


def visuals_of(found: list[Part], store: AssetStore, left_out: collections.Counter, most: int = asset_record.MAX_VISUALS) -> list[dict]:  # fmt: skip
    """The parts as a record's visuals, their meshes and textures put into the store."""
    out = []
    for p in _together(found, most, left_out):
        one: dict = {"rgba": [round(c, 6) for c in p.rgba]}
        look = {k: v for k, v in (("roughness", p.roughness), ("metallic", p.metallic)) if v is not None}  # fmt: skip
        try:
            if p.picture is not None and p.uv is not None:
                texture = picture.make(p.picture, "a picture of the mesh")
                got = mesh._made(p.corners, "a part of the mesh", p.uv)
                one["mesh"] = store.put(mesh.to_obj(got))
                look["texture"] = store.put(texture)
            else:
                one["mesh"] = store.put(mesh.to_stl(mesh._made(p.corners, "a part of the mesh")))  # fmt: skip
        except SpecError as e:
            if "no triangle" not in str(e):
                raise
            left_out["part without a triangle"] += 1
            continue
        out.append({**one, **({"material": look} if look else {})})
    return out


def plain_name(text: str, other: str = "object") -> str:
    """A name the format takes, of any text."""
    out = re.sub(r"[^a-z0-9_]+", "_", text.lower()).strip("_")
    out = re.sub(r"\A[^a-z]+", "", out)[:32].strip("_")
    bad = not base.NAME.match(out) or out in base.RESERVED or out.startswith(base.RESERVED_PREFIX)  # fmt: skip
    return other if bad else out


def plain_text(text: str, most: int = 200) -> str:
    """The text with every character the format's free text has not left out."""
    return re.sub(r"\s+", " ", re.sub(r"[^A-Za-z0-9 .,;:()+=%_-]", " ", text)).strip()[:most]  # fmt: skip


def turned_up(corners: np.ndarray, up: str, turn: float = 0.0) -> np.ndarray:
    """Corners with z up. Where ``up`` is y, z was the front, as in a GLB, and that is then y; and ``turn`` degrees more
    about z."""
    if up == "y":
        corners = np.stack([-corners[..., 0], corners[..., 2], corners[..., 1]], axis=-1)  # fmt: skip
    elif up != "z":
        raise SpecError("up must be y or z")
    if not turn:
        return corners
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    if turn % 90 == 0:
        c, s = round(c), round(s)
    x, y, z = (corners[..., k] for k in range(3))
    return np.stack([c * x - s * y, s * x + c * y, z], axis=-1)


def _factor(size: np.ndarray, scale, longest, fit) -> float:
    if sum(v is not None for v in (scale, longest, fit)) > 1:
        raise SpecError("the size is said by one of scale, longest and fit")
    if longest is not None:
        return base._number(longest, "longest", *base.DIMENSION) / float(size.max())
    if fit is not None:
        box = base._vector(list(fit), "fit", 3, *base.DIMENSION)
        return min(b / float(s) for b, s in zip(box, size) if s > FLAT)
    return 1.0 if scale is None else base._number(scale, "scale", 1e-6, 1e6)


def load(
    raw: bytes,
    suffix: str,
    store: AssetStore,
    name: str = "object",
    *,
    read=None,
    up: str | None = None,
    turn: float | None = None,
    scale: float | None = None,
    longest: float | None = None,
    fit=None,
    mass: float | None = None,
    density: float | None = None,
    friction: float | None = None,
    colliders: str = "hull",
    mount: str = "standing",
    description: str = "",
    origin: dict | None = None,
    source: dict | None = None,
) -> tuple[str, dict]:
    """The digest of the record made of a mesh file's bytes, and the report the module doc describes. ``read(name, limit)``
    gives the bytes of a file an OBJ names; ``source`` is what the record's says beside its format and digest. The record is
    validated before it is stored. SpecError when the file is refused."""
    if colliders not in mesh.HOW:
        raise SpecError(f"colliders are made by one of {', '.join(mesh.HOW)}, not {colliders}")  # fmt: skip
    if mass is not None and density is not None:
        raise SpecError("a mass and a density are given: one of them")
    found, left_out = parts_of(raw, suffix, read)
    up = up or ("y" if suffix == ".glb" else "z")
    turn = base._number(turn or 0.0, "turn", -360.0, 360.0)
    corners = np.concatenate([turned_up(p.corners, up, turn) for p in found])
    if not np.isfinite(corners).all() or np.abs(corners).max() > mesh.COORDINATE:
        raise SpecError("the file has a coordinate that is no number or far off")
    low, high = corners.min(axis=(0, 1)), corners.max(axis=(0, 1))
    if not (high - low).max() > FLAT:
        raise SpecError("the file's mesh is one point")
    k = _factor(high - low, scale, longest, fit)
    under = np.array([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]])
    put = lambda c: (turned_up(c, up, turn) - under) * k  # noqa: E731
    size = [round(float(s), 6) for s in (high - low) * k]
    if max(size) > asset_record.EXTENT:
        raise SpecError(f"the object is {max(size):g} m long; at most {asset_record.EXTENT:g} is taken: say its scale or its longest edge")  # fmt: skip
    found = [Part(put(p.corners), p.uv, p.rgba, p.picture, p.roughness, p.metallic) for p in found]  # fmt: skip
    solid = mesh._made(np.concatenate([p.corners for p in found]), "the mesh")
    made, off = mesh.pieces(solid, colliders, "the mesh")
    volumes = [m.volume for m in made]
    if mass is not None:
        total = base._number(mass, "mass", *base.MASS)
        weights = [{"mass": total * v / sum(volumes)} for v in volumes]
    else:
        weights = [{"density": base._number(base.DEFAULT_DENSITY if density is None else density, "density", *base.DENSITY)}] * len(made)  # fmt: skip
    rubs = {} if friction is None else {"friction": base._number(friction, "friction", *base.FRICTION)}  # fmt: skip
    said = lambda *of: "unstated" if all(v is None for v in of) else "estimated"  # noqa: E731  # fmt: skip
    record = {
        "version": asset_record.FORMAT,
        "name": plain_name(name),
        **({"description": plain_text(description, 400)} if description else {}),
        "mount": mount,
        "origin": {"scale": said(scale, longest, fit), "mass": said(mass, density), "friction": said(friction), **(origin or {})},
        "source": {"format": "mesh", "sha256": hashlib.sha256(raw).hexdigest(), **(source or {})},
        "links": [{
            "name": "body",
            "geoms": [{"type": "mesh", "mesh": store.put(mesh.to_stl(m)), **rubs, **w} for m, w in zip(made, weights)],
            "visuals": visuals_of(found, store, left_out),
        }],
        "joints": [],
    }  # fmt: skip
    text = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    asset = asset_spec.load(text, store)
    digest = store.put(text.encode("utf-8"))
    seen = record["links"][0]["visuals"]
    return digest, {
        "asset": digest,
        "name": asset.name,
        "size": size,
        "scale": k,
        "triangles": len(solid.faces),
        "mass": round(float(mass if mass is not None else sum(volumes) * weights[0]["density"]), 6),
        "colliders": {"how": colliders, "pieces": len(made), "off": round(off, 6)},
        "textures": sorted({v["material"]["texture"] for v in seen if "texture" in v.get("material", {})}),
        "left_out": dict(sorted(left_out.items())),
    }  # fmt: skip


def reader(root: Path, beside: str):
    """What :func:`load` reads another file of the mesh with: one below ``root``, named from the folder ``beside``."""
    from pi_embodied_services.scenes.asset_import import read_below

    return lambda name, limit: read_below(root, posixpath.join(beside, name) if beside else name, limit)  # fmt: skip


def main(argv=None) -> int:
    from pi_embodied_services.scenes.asset_import import read_below
    from pi_embodied_services.scenes.gen import EXIT_REFUSED

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--file", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--name")
    ap.add_argument("--up", choices=("y", "z"))
    for key in ("scale", "longest", "mass", "density", "friction", "turn"):
        ap.add_argument(f"--{key}", type=float)
    ap.add_argument("--fit", type=float, nargs=3)
    ap.add_argument("--colliders", choices=mesh.HOW, default="hull")
    ap.add_argument("--mount", choices=asset_spec.MOUNTS, default="standing")
    ap.add_argument("--licence")
    a = ap.parse_args(argv)
    for key in ("scale", "longest", "mass", "density", "friction", "turn"):
        value = getattr(a, key)
        if value is not None and not math.isfinite(value):
            ap.error(f"--{key} is not finite")
    file = Path(a.file)
    source = {} if a.licence is None else {"licence": plain_text(a.licence)}
    try:
        root = file.parent.resolve()
        raw = read_below(root, file.name, glb.GLB_BYTES)
        _, report = load(
            raw, file.suffix.lower(), AssetStore(a.store), a.name or file.stem, read=reader(root, ""), up=a.up, turn=a.turn,
            scale=a.scale, longest=a.longest, fit=a.fit, mass=a.mass, density=a.density, friction=a.friction,
            colliders=a.colliders, mount=a.mount, source=source,
        )  # fmt: skip
    except SpecError as e:
        print(f"scenes.mesh_import: {e}", file=sys.stderr)
        return EXIT_REFUSED
    except (ValueError, OSError, ImportError) as e:
        print(f"scenes.mesh_import: {e}", file=sys.stderr)
        return 1
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
