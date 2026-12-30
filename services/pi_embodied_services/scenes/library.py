"""An index over a folder of assets the operator has, and one of them taken into the asset store (``infra/gen_asset``).

    python -m pi_embodied_services.scenes.library index --root <dir> --out index.json [--layout auto] [--name <text>]
        [--licence <text>]
    python -m pi_embodied_services.scenes.library take --index index.json --id <id> --store <dir> [--root <dir>]
        [--scale 1 | --longest 0.3] [--mass 0.3 | --density 400] [--friction 0.8] [--colliders hull|coacd]
        [--mount standing|mounted] [--turn 0]

Nothing is downloaded, and nothing of a library is run: its descriptions are read as JSON, CSV, YAML (safe tags only) or
plain text, each up to a size, no pickle is opened, and no file is reached through a symbolic link or out of ``--root``.
Searching the index, by words or by embeddings, is the launcher's (``asset-library.mjs``).

``index`` writes one JSON object: ``library`` (its name), ``layout``, ``root``, ``items`` and ``skipped``, how many assets
were left out for what reason. An item has an ``id``, ``name``, ``category``, ``description``, ``tags``, ``size`` (metres
along x, y and z, or null), ``placement`` (of floor, wall, ceiling and object), ``file`` below the root, its ``format``
(glb, obj, stl, urdf, mjcf, record or picture), ``source``, what the library says of where it is from, and ``licence``. A licence is what
the asset's own description says, or ``--licence`` for all of a library that says none; otherwise it is null, which means
nobody knows, and is never filled in from the name of the library.

``--layout`` is how the folder is laid out; ``auto`` takes the first whose mark is there:

=============  ====================================================  =====================================================
``manifest``   ``library.jsonl``, an item in each line               this platform's own, for anything else
``records``    ``<2 digits>/<SHA-256>``                              an asset store of this platform
``objathor``   ``annotations.json[.gz]``, ``assets/<uid>/<uid>.glb``  as Holodeck reads Objaverse (Apache-2.0, 362b8ed9)
``objaverse``  ``metadata_index.json``, ``assets/<uid>/<uid>.glb``    as SceneSmith prepares it (MIT, 67cc408f)
``hssd``       ``hssd_wnsynsetkey_index.json``, ``objects/<c>/<id>.glb``  as SceneSmith reads HSSD (the same)
``csv``        ``dataset_index.csv`` with a ``urdf_path``              EmbodiedGen's (Apache-2.0, f0124197)
``partnet``    ``<id>/mobility.urdf``, ``meta.json``                  PartNet-Mobility, as in GenSim2 (MIT, 4c3a5da3)
``ycb``        ``<id>/google_16k/textured.obj``                      YCB, as RoboCodeX reads it (BSD-3-Clause, d5b3f198)
``gso``        ``<name>/meshes/model.obj``, ``metadata.pbtxt``        Google Scanned Objects (the same)
``materials``  ``<id>/*_Color.jpg`` or ``.png``                      ambientCG's surfaces, as SceneSmith keeps them (the same)
``files``      every GLB, URDF, OBJ and STL below                    named by where it is
=============  ====================================================  =====================================================

An asset whose mesh is only there in a form that is not read (Holodeck's own are pickles) is skipped and counted.

``take`` makes the asset a record of the store and prints one JSON object with its digest, ``asset``. A mesh goes through
``mesh_import.py``, a URDF or an MJCF through ``asset_import.py`` with its looks, and a record is copied with its files. The
record's ``source`` names the library, the id and the licence, null when it is not known. A ``picture`` becomes a texture
of the store, ``texture`` in what is printed, with its library, id and licence beside it, since a picture has no record. An objathor asset is made the size
its annotation gives; any other is as large as its file says unless the call says otherwise.

Exit 0, 4 when the library or the asset is refused, 1 on anything else.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import csv
import gzip
import io
import json
import math
import os
import re
import sys
from pathlib import Path

from pi_embodied_services.scenes import (
    asset_import,
    asset_spec,
    glb,
    mesh,
    picture,
)
from pi_embodied_services.scenes import spec as base
from pi_embodied_services.scenes.asset_import import open_below, read_below
from pi_embodied_services.scenes.asset_store import DIGEST, AssetStore
from pi_embodied_services.scenes.mesh_import import plain_name, plain_text
from pi_embodied_services.scenes.spec import SpecError

FORMAT = 1
#: The longest description of a library (unpacked, where it is packed), and of one asset.
BIG = 512 << 20
SMALL = 1 << 20
MAX_ITEMS = 200_000
#: How deep below the root assets are looked for.
DEPTH = 8
PLACEMENTS = ("floor", "wall", "ceiling", "object")
FORMATS = {".glb": "glb", ".obj": "obj", ".stl": "stl", ".urdf": "urdf"}
KINDS = (*FORMATS.values(), "mjcf", "record", "picture")
_KEYS = ("id", "name", "category", "description", "tags", "size", "placement", "file", "format", "source", "licence")  # fmt: skip


def _parsed(raw: bytes, what: str):
    try:
        return json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, RecursionError, ValueError):
        raise SpecError(f"{what} is no JSON") from None


def _json(root: Path, name: str, limit: int):
    raw = read_below(root, name, limit)
    if name.endswith(".gz"):
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as f:
                raw = f.read(limit + 1)
        except (OSError, EOFError) as e:
            raise SpecError(f"{name} cannot be unpacked: {type(e).__name__}") from None
        if len(raw) > limit:
            raise SpecError(f"{name} is over {limit} bytes when it is unpacked")
    return _parsed(raw, name)


def _there(root: Path, name: str) -> bool:
    try:
        os.close(open_below(root, name))
    except SpecError:
        return False
    return True


def _folders(root: Path, below: str = "") -> list[str]:
    """The names of the folders in one, no link among them, in order."""
    try:
        with os.scandir(root / below) as found:
            return sorted(e.name for e in found if e.is_dir(follow_symlinks=False) and not e.name.startswith("."))  # fmt: skip
    except OSError:
        return []


def _text(value, most: int = 400) -> str:
    return plain_text(value, most) if isinstance(value, str) else ""


def _three(value) -> list[float] | None:
    """Three edge lengths in metres, however a library writes them; None when it is none."""
    if isinstance(value, dict):
        if isinstance(value.get("size"), dict):
            value = value["size"]
        if isinstance(value.get("min"), (dict, list)) and isinstance(value.get("max"), (dict, list)):  # fmt: skip
            low, high = (_corner(value[k]) for k in ("min", "max"))
            value = None if low is None or high is None else [b - a for a, b in zip(low, high)]  # fmt: skip
        else:
            value = _corner(value)
    else:
        value = _corner(value)
    if value is None or not all(0 < v <= 1e4 for v in value):
        return None
    return [round(v, 6) for v in value]


def _corner(value) -> list[float] | None:
    if isinstance(value, dict):
        value = [value.get(k) for k in "xyz"]
    if not isinstance(value, list) or len(value) != 3:
        return None
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in value):
        return None
    return [float(v) for v in value]


def _said(name: str) -> str:
    """Words of a file's or a folder's name."""
    words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name)
    return " ".join(plain_text(re.sub(r"[_\-./]+", " ", words)).split())


def _item(id: str, file: str, kind: str, **more) -> dict:
    return {
        "id": id,
        "name": _said(id),
        "category": "",
        "description": "",
        "tags": [],
        "size": None,
        "placement": [],
        "file": file,
        "format": kind,
        "source": "",
        "licence": None,
        **more,
    }


class _Skipped(Exception):
    """An asset that is left out, and why."""


# ---------------------------------------------------------------------------
# The layouts: each gives its items, or raises _Skipped in their place through ``_each``


def _each(things, make, skipped: collections.Counter):
    for thing in things:
        try:
            yield make(thing)
        except _Skipped as e:
            skipped[str(e)] += 1


def _manifest(root: Path, skipped):
    def one(line: bytes):
        given = _parsed(line, "a line of library.jsonl")
        if not isinstance(given, dict) or set(given) - set(_KEYS):
            raise SpecError(f"a line of library.jsonl is no object of {', '.join(_KEYS)}")  # fmt: skip
        file = given.get("file")
        kind = given.get("format") or FORMATS.get(Path(str(file)).suffix.lower())
        if not isinstance(file, str) or kind not in KINDS:
            raise SpecError(f"library.jsonl names {str(file)[:200]!r}, which is no file of {', '.join(KINDS)}")  # fmt: skip
        if not _there(root, file):
            raise _Skipped("no file")
        tags = given.get("tags", [])
        placed = given.get("placement", [])
        return _item(
            str(given.get("id") or Path(file).with_suffix("").as_posix()),
            file,
            kind,
            name=_text(given.get("name")) or _said(Path(file).stem),
            category=_text(given.get("category")),
            description=_text(given.get("description")),
            tags=[_text(t) for t in tags if _text(t)] if isinstance(tags, list) else [],
            size=_three(given.get("size")),
            placement=[p for p in PLACEMENTS if p in placed] if isinstance(placed, list) else [],
            source=_text(given.get("source")),
            licence=_text(given.get("licence")) or None,
        )  # fmt: skip

    lines = [li for li in read_below(root, "library.jsonl", BIG).splitlines() if li.strip()]  # fmt: skip
    return _each(lines, one, skipped)


def _records(root: Path, skipped):
    store = AssetStore(root)

    def one(digest: str):
        name = f"{digest[:2]}/{digest}"
        with os.fdopen(open_below(root, name), "rb") as f:
            if f.read(1) != b"{":
                raise _Skipped("a mesh or a texture of a record")
        try:
            asset = asset_spec.fetch(digest, "the record", store)
        except SpecError:
            raise _Skipped("no record that is whole") from None
        s, low_high = asset.spec, asset_spec.extent(asset.spec)
        source = s.get("source", {})
        return _item(
            digest,
            name,
            "record",
            name=_said(s["name"]),
            description=s["description"],
            size=[round(b - a, 6) for a, b in zip(*low_high)],
            source=" ".join(str(source[k]) for k in ("library", "id", "format") if source.get(k)),
            licence=source.get("licence"),
        )  # fmt: skip

    found = [
        n
        for two in _folders(root)
        if len(two) == 2
        for n in sorted(os.listdir(root / two))
        if DIGEST.match(n) and n[:2] == two and not (root / two / n).is_symlink()
    ]
    return _each(found, one, skipped)


def _objathor(root: Path, skipped):
    name = next(n for n in ("annotations.json.gz", "annotations.json") if _there(root, n))  # fmt: skip
    known = _json(root, name, BIG)
    if not isinstance(known, dict):
        raise SpecError(f"{name} is no object of annotations by their id")

    def one(uid: str):
        entry = known[uid]
        if not isinstance(entry, dict):
            raise _Skipped("no annotation")
        said = entry.get("annotations")
        said = said if isinstance(said, dict) else entry
        file = f"assets/{uid}/{uid}.glb"
        if not _there(root, file):
            raise _Skipped("no GLB")
        metadata = entry.get("assetMetadata")
        if not isinstance(metadata, dict):
            metadata = entry.get("thor_metadata")
            metadata = metadata.get("assetMetadata") if isinstance(metadata, dict) else None  # fmt: skip
        size = _three(metadata.get("boundingBox")) if isinstance(metadata, dict) else None  # fmt: skip
        info = said.get("license_info")
        licence = said.get("license") or (info.get("license") if isinstance(info, dict) else None)  # fmt: skip
        on = {"floor": "onFloor", "wall": "onWall", "ceiling": "onCeiling", "object": "onObject"}  # fmt: skip
        return _item(
            uid,
            file,
            "glb",
            name=_said(_text(said.get("category")) or uid),
            category=_text(said.get("category")),
            description=_text(said.get("description")),
            # Its y is up.
            size=size and [size[0], size[2], size[1]],
            placement=[p for p in PLACEMENTS if said.get(on[p]) is True],
            source=f"Objaverse {uid}",
            licence=_text(licence) or None,
        )

    return _each(sorted(known), one, skipped)


def _objaverse(root: Path, skipped):
    known = _json(root, "metadata_index.json", BIG)
    if not isinstance(known, dict):
        raise SpecError("metadata_index.json is no object of assets by their id")

    def one(uid: str):
        entry = known[uid]
        file = f"assets/{uid}/{uid}.glb"
        if not isinstance(entry, dict):
            raise _Skipped("no annotation")
        if not _there(root, file):
            raise _Skipped("no GLB")
        return _item(
            uid,
            file,
            "glb",
            name=_text(entry.get("name")) or _text(entry.get("description")) or uid,
            category=_text(entry.get("category")),
            description=_text(entry.get("description")),
            size=_three(entry.get("bounding_box")),
            source=f"Objaverse {uid}",
            licence=_text(entry.get("license")) or None,
        )

    return _each(sorted(known), one, skipped)


def _hssd(root: Path, skipped):
    known = _json(root, "hssd_wnsynsetkey_index.json", BIG)
    if not isinstance(known, dict):
        raise SpecError("hssd_wnsynsetkey_index.json is no object of lists")
    all_of: dict[str, tuple[str, str]] = {}
    for key in sorted(known):
        for entry in known[key] if isinstance(known[key], list) else ():
            if isinstance(entry, dict) and isinstance(entry.get("id"), str) and re.fullmatch(r"\w[\w-]*", entry["id"]):  # fmt: skip
                all_of.setdefault(entry["id"], (key, _text(entry.get("name"))))

    def one(id: str):
        key, name = all_of[id]
        file = f"objects/{id[0]}/{id}.glb"
        if not _there(root, file):
            raise _Skipped("no GLB")
        # A key of WordNet: the word, its part of speech and its sense.
        word = _said(re.sub(r"\.[nvars]\.\d+\Z|%.*\Z", "", key))
        return _item(id, file, "glb", name=name or word, category=word, source=f"HSSD {id}")  # fmt: skip

    return _each(sorted(all_of), one, skipped)


def _csv(root: Path, skipped):
    raw = read_below(root, "dataset_index.csv", BIG)
    try:
        rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")))
    except (UnicodeDecodeError, csv.Error):
        raise SpecError("dataset_index.csv is no CSV") from None

    def one(row: dict):
        file = row.get("urdf_path")
        if not isinstance(file, str) or not file.endswith(".urdf") or not _there(root, file):  # fmt: skip
            raise _Skipped("no URDF")
        kinds = [_text(row.get(k)) for k in ("primary_category", "secondary_category")]
        return _item(
            row.get("uuid") or file,
            file,
            "urdf",
            name=_text(row.get("category")) or _said(Path(file).stem),
            category=_text(row.get("category")),
            description=_text(row.get("description")),
            tags=[k for k in kinds if k],
            source=f"EmbodiedGen {_text(row.get('uuid'))}".strip(),
        )

    return _each(rows, one, skipped)


def _partnet(root: Path, skipped):
    def one(id: str):
        if not _there(root, f"{id}/mobility.urdf"):
            raise _Skipped("no mobility.urdf")
        meta, box, parts = {}, None, []
        with contextlib.suppress(SpecError):
            meta = _json(root, f"{id}/meta.json", SMALL)
        with contextlib.suppress(SpecError):
            box = _json(root, f"{id}/bounding_box.json", SMALL)
        with contextlib.suppress(SpecError):
            # A line for each link: its name, how it moves, what it is.
            lines = read_below(root, f"{id}/semantics.txt", SMALL).decode("utf-8", "replace").splitlines()  # fmt: skip
            parts = [_said(li.split()[-1]) for li in lines if len(li.split()) == 3]
        kind = _text(meta.get("model_cat")) if isinstance(meta, dict) else ""
        size = _three(box) if isinstance(box, dict) else None
        return _item(
            id,
            f"{id}/mobility.urdf",
            "urdf",
            name=_said(kind) or id,
            category=_said(kind),
            tags=["articulated", *dict.fromkeys(p for p in parts if p)],
            size=size and [size[0], size[2], size[1]],
            source=f"PartNet-Mobility {id}",
        )

    return _each(_folders(root), one, skipped)


def _ycb(root: Path, skipped):
    def one(id: str):
        file = f"{id}/google_16k/textured.obj"
        if not _there(root, file):
            raise _Skipped("no google_16k/textured.obj")
        word = _said(re.sub(r"\A\d{3}(-[a-z])?_", "", id))
        return _item(id, file, "obj", name=word, category=word, source=f"YCB {id}")

    return _each(_folders(root), one, skipped)


_PBTXT = re.compile(r'^\s*(\w+)\s*:\s*"((?:[^"\\]|\\.)*)"', re.MULTILINE)


def _gso(root: Path, skipped):
    def one(id: str):
        file = f"{id}/meshes/model.obj"
        if not _there(root, file):
            raise _Skipped("no meshes/model.obj")
        said: dict[str, str] = {}
        with contextlib.suppress(SpecError):
            text = read_below(root, f"{id}/metadata.pbtxt", SMALL).decode("utf-8", "replace")  # fmt: skip
            for key, value in _PBTXT.findall(text):
                # An author has a name too, after the model's own.
                said.setdefault(key, _text(value))
        kinds = [_said(said.get(k, "")) for k in ("first", "second")]
        return _item(
            id,
            file,
            "obj",
            name=_said(said.get("name", "")) or _said(id),
            category=kinds[0],
            description=said.get("description", ""),
            tags=[k for k in kinds[1:] if k],
            source=f"Google Scanned Objects {id}",
            licence=said.get("license") or None,
        )

    return _each(_folders(root), one, skipped)


def _colour(root: Path, id: str) -> str | None:
    """The base colour's picture of a folder of a surface's pictures."""
    found = sorted(n for n in os.listdir(root / id) if n.lower().endswith(("_color.jpg", "_color.png")))  # fmt: skip
    return next((f"{id}/{n}" for n in found if _there(root, f"{id}/{n}")), None)


def _materials(root: Path, skipped):
    def one(id: str):
        file = _colour(root, id)
        if file is None:
            raise _Skipped("no picture of its colour")
        return _item(id, file, "picture", name=_said(re.sub(r"\d+\w?\Z", "", id)) or id, category="material")  # fmt: skip

    return _each(_folders(root), one, skipped)


def _files(root: Path, skipped):
    found, front = [], [("", 0)]
    while front:
        below, depth = front.pop(0)
        try:
            with os.scandir(root / below) as entries:
                here = sorted(entries, key=lambda e: e.name)
        except OSError:
            skipped["a folder that cannot be read"] += 1
            continue
        for e in here:
            name = f"{below}/{e.name}" if below else e.name
            if e.name.startswith(".") or e.is_symlink():
                continue
            if e.is_dir(follow_symlinks=False):
                if depth < DEPTH:
                    front.append((name, depth + 1))
                else:
                    skipped["a folder too deep"] += 1
            elif Path(e.name).suffix.lower() in FORMATS:
                found.append(name)
    # What stands beside a URDF or below it is a part of that.
    robots = {n.rpartition("/")[0] for n in found if n.lower().endswith(".urdf")}
    inside = lambda n: any(n.startswith(f"{r}/") or not r for r in robots)  # noqa: E731

    def one(name: str):
        kind = FORMATS[Path(name).suffix.lower()]
        if kind != "urdf" and inside(name):
            raise _Skipped("a part of a URDF")
        return _item(name, name, kind, name=_said(Path(name).stem), description=_said(Path(name).parent.as_posix()))  # fmt: skip

    return _each(sorted(found), one, skipped)


def _any(root: Path, *names: str) -> bool:
    return any(_there(root, n) for n in names)


def _first(root: Path, below: str) -> bool:
    return any(_there(root, f"{f}/{below}") for f in _folders(root)[:200])


#: Each layout's reader and what tells it.
LAYOUTS = {
    "manifest": (_manifest, lambda r: _any(r, "library.jsonl")),
    "objathor": (_objathor, lambda r: _any(r, "annotations.json.gz", "annotations.json")),
    "objaverse": (_objaverse, lambda r: _any(r, "metadata_index.json")),
    "hssd": (_hssd, lambda r: _any(r, "hssd_wnsynsetkey_index.json")),
    "csv": (_csv, lambda r: _any(r, "dataset_index.csv")),
    "partnet": (_partnet, lambda r: _first(r, "mobility.urdf")),
    "ycb": (_ycb, lambda r: _first(r, "google_16k/textured.obj")),
    "gso": (_gso, lambda r: _first(r, "meshes/model.obj")),
    "records": (_records, lambda r: any(DIGEST.match(n) for f in _folders(r)[:256] if len(f) == 2 for n in os.listdir(r / f)[:20])),
    "materials": (_materials, lambda r: any(_colour(r, f) for f in _folders(r)[:200])),
    "files": (_files, lambda r: True),
}  # fmt: skip


def index(root: str | Path, layout: str = "auto", name: str | None = None, licence: str | None = None) -> dict:  # fmt: skip
    """The index the module doc describes. SpecError when the folder is not of the layout."""
    # The root itself may be reached through a link: it is the operator's word.
    root = Path(root).resolve(strict=True)
    if layout == "auto":
        layout = next(k for k, (_, there) in LAYOUTS.items() if there(root))
    elif layout not in LAYOUTS:
        raise SpecError(f"the layout must be auto or one of {', '.join(LAYOUTS)}")
    elif not LAYOUTS[layout][1](root):
        raise SpecError(f"the folder is not laid out as {layout}")
    skipped: collections.Counter = collections.Counter()
    items, seen = [], set()
    for item in LAYOUTS[layout][0](root, skipped):
        if len(items) == MAX_ITEMS:
            raise SpecError(f"the library has over {MAX_ITEMS} assets: index a part of it")  # fmt: skip
        if item["id"] in seen:
            skipped["an id that was there before"] += 1
            continue
        seen.add(item["id"])
        if item["licence"] is None and licence is not None:
            item["licence"] = plain_text(licence) or None
        items.append(item)
    return {
        "format": FORMAT,
        "library": plain_text(name or root.name) or layout,
        "layout": layout,
        "root": str(root),
        "items": items,
        "skipped": dict(sorted(skipped.items())),
    }


# ---------------------------------------------------------------------------
# Taking one


def _copied(root: Path, item: dict, store: AssetStore) -> tuple[str, dict]:
    kept = AssetStore(root)
    asset = asset_spec.fetch(item["id"], "the record", kept)
    for digest in asset.files:
        store.put(kept.get(digest, mesh.MESH_BYTES * 2, "a file of the record"))
    low, high = asset_spec.extent(asset.spec)
    return item["id"], {"asset": item["id"], "name": asset.name, "size": [round(b - a, 6) for a, b in zip(low, high)]}  # fmt: skip


def take(
    listed: dict,
    id: str,
    store: AssetStore,
    root: str | Path | None = None,
    *,
    scale: float | None = None,
    longest: float | None = None,
    mass: float | None = None,
    density: float | None = None,
    friction: float | None = None,
    colliders: str = "hull",
    mount: str | None = None,
    turn: float | None = None,
) -> tuple[str, dict]:
    """The digest of the record made of the asset ``id`` of an index, and what became of it."""
    from pi_embodied_services.scenes import mesh_import

    if not isinstance(listed, dict) or listed.get("format") != FORMAT or not isinstance(listed.get("items"), list):  # fmt: skip
        raise SpecError("the index is none of this module's")
    item = next((i for i in listed["items"] if isinstance(i, dict) and i.get("id") == id), None)  # fmt: skip
    if item is None:
        raise SpecError(f"the index has no asset {id[:200]!r}")
    if any(not isinstance(item.get(k), str) for k in ("file", "format", "name")) or item["format"] not in KINDS:  # fmt: skip
        raise SpecError(f"the index says nothing of use of {id[:200]!r}")
    root = Path(root or listed["root"]).resolve(strict=True)
    file, licence = item["file"], item.get("licence")
    source = {
        "library": plain_text(str(listed.get("library", "")), 200),
        "id": plain_text(id, 200),
        "licence": plain_text(licence, 200) if isinstance(licence, str) else None,
    }
    if scale is not None and longest is not None:
        raise SpecError("the size is said by one of scale and longest")
    if item["format"] in ("record", "picture"):
        if any(
            v is not None
            for v in (scale, longest, mass, density, friction, mount, turn)
        ):
            raise SpecError("a record or a picture is taken as it is: size, weight and friction are not asked for")  # fmt: skip
        if item["format"] == "record":
            return _copied(root, item, store)
        made = picture.make(read_below(root, file, picture.PICTURE_BYTES), "the picture")  # fmt: skip
        digest = store.put(made)
        return digest, {
            "texture": digest,
            "size": picture.check(made),
            "source": source,
        }
    name = plain_name(item["name"] or Path(file).stem)
    if item["format"] in ("urdf", "mjcf"):
        if any(v is not None for v in (mass, density, friction, turn)):
            raise SpecError("a URDF or an MJCF says its own weight, friction and axes")
        raw = read_below(root, file, asset_import.XML_BYTES)

        def made(k: float):
            return asset_import.load_file(
                root / file, store, root / Path(file).parent, mount, name, colliders, k,
                looks=item["format"] == "urdf", source=source, raw=raw,
            )  # fmt: skip

        digest, report = made(1.0 if scale is None else scale)
        low, high = asset_spec.extent(asset_spec.fetch(digest, "the asset", store).spec)
        size = [b - a for a, b in zip(low, high)]
        if longest is not None:
            k = longest / max(size)
            digest, report = made(k)
            size = [s * k for s in size]
        return digest, {**report, "size": [round(s, 6) for s in size]}
    if scale is None and longest is None and listed.get("layout") == "objathor" and item.get("size"):  # fmt: skip
        longest = max(_three(item["size"]) or [base.DIMENSION[1]])
    raw = read_below(root, file, glb.GLB_BYTES)
    folder = Path(file).parent.as_posix()
    beside = mesh_import.reader(root, "" if folder == "." else folder)

    def read(other: str, limit: int) -> bytes:
        try:
            return beside(other, limit)
        except SpecError:
            if listed.get("layout") != "gso" or "/" in other:
                raise
            # Google Scanned Objects have their pictures in another folder than their materials say.
            return beside(f"../materials/textures/{other}", limit)

    return mesh_import.load(
        raw, f".{item['format']}", store, name, read=read, turn=turn, scale=scale, longest=longest, mass=mass, density=density,
        friction=friction, colliders=colliders, mount=mount or "standing", description=str(item.get("description") or ""),
        source=source,
    )  # fmt: skip


def main(argv=None) -> int:
    from pi_embodied_services.scenes.gen import EXIT_REFUSED, ending_after

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    jobs = ap.add_subparsers(dest="job", required=True)
    one = jobs.add_parser("index")
    one.add_argument("--root", required=True)
    one.add_argument("--out", required=True)
    one.add_argument("--layout", default="auto")
    one.add_argument("--name")
    one.add_argument("--licence")
    two = jobs.add_parser("take")
    for key in ("index", "id", "store"):
        two.add_argument(f"--{key}", required=True)
    two.add_argument("--root")
    for key in ("scale", "longest", "mass", "density", "friction", "turn"):
        two.add_argument(f"--{key}", type=float)
    two.add_argument("--colliders", choices=mesh.HOW, default="hull")
    two.add_argument("--mount", choices=asset_spec.MOUNTS)
    for job in (one, two):
        job.add_argument("--timeout", type=float)
    a = ap.parse_args(argv)
    try:
        with ending_after(a.timeout):
            if a.job == "index":
                made = index(a.root, a.layout, a.name, a.licence)
                text = (
                    json.dumps(made, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
                Path(a.out).write_text(text, encoding="utf-8")
                said = {k: made[k] for k in ("library", "layout", "root", "skipped")}
                said["items"] = len(made["items"])
                said["without_licence"] = sum(i["licence"] is None for i in made["items"])  # fmt: skip
            else:
                with open(a.index, "rb") as f:
                    raw = f.read(BIG + 1)
                if len(raw) > BIG:
                    raise SpecError("the index is too long")
                _, said = take(
                    _parsed(raw, "the index"), a.id, AssetStore(a.store), a.root, scale=a.scale, longest=a.longest,
                    mass=a.mass, density=a.density, friction=a.friction, colliders=a.colliders, mount=a.mount, turn=a.turn,
                )  # fmt: skip
    except SpecError as e:
        print(f"scenes.library: {e}", file=sys.stderr)
        return EXIT_REFUSED
    except (ValueError, OSError, ImportError) as e:
        print(f"scenes.library: {e}", file=sys.stderr)
        return 1
    print(json.dumps(said))
    return 0


if __name__ == "__main__":
    sys.exit(main())
