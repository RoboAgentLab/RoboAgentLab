"""The views file (``infra/real2sim``): posed depth images of one scene, and its strict reading.

It is an ``.npz`` of plain arrays (nothing in it is unpickled). For C cameras and N objects:

    format         1
    cameras        (C,) names
    depth_<i>      (H, W) floating point, metres along camera i's optical axis; 0, NaN and inf are no reading
    K_<i>          (3, 3) the pinhole [[fx, 0, cx], [0, fy, cy], [0, 0, 1]] in pixels, (0, 0) the first pixel's centre
    cam2world_<i>  (4, 4) the camera's pose: x right, y down, z forward
    rgb_<i>        (H, W, 3) uint8, optional
    ids_<i>        (H, W) integers: k > 0 is objects[k - 1], 0 is nothing asked about; for every camera or for none
    objects        (N,) names, empty when there are no ids
    fixed          (N,) bool, optional: the objects that are held where they are
    up             (3,) the direction away from the ground, optional (+z)
    depth_from     "simulator", "sensor" or "estimated"
    ids_from       "simulator", "model", "hand" or "none"
    source         JSON text, optional: what was captured, with digests
    truth          JSON text, optional: the objects' true solids, {"objects": {<name>: {"geoms": [...],
                   "approximate": false}}}, each geom as a scene spec writes one and posed in the world

The file may come from anywhere, so nothing is unpacked on its word. Every array's shape and type are
read from its header first and held to the limits below, the bytes that follow must be the ones the
header speaks of, and an array this format does not have is refused. A refusal (:class:`ViewsError`)
names the array. A file of depth in millimetres is refused by its type and not by its size: whole
numbers are what such an image is stored as.

:func:`save` writes one, the same bytes for the same arrays. The module is also the way a recorded
capture gets in, from plain files per camera:

    python -m pi_embodied_services.scenes.views --out views.npz --depth-from sensor \\
      --camera front depth=front.npy K=front_K.txt cam2world=front_pose.txt rgb=front.png ids=front_ids.png \\
      --camera side depth=side.npy K=side_K.txt cam2world=side_pose.txt rgb=side.png ids=side_ids.png \\
      --objects carton,can --ids-from hand

``K`` and ``cam2world`` are text matrices (numbers parted by blanks, commas or lines), ``ids`` an
``.npy`` or a one-channel ``.png``. ``source`` then names each file with its SHA-256. Exit 4 when the
files make no views file (the reason is the last line of stderr), 1 on anything else.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pi_embodied_services.scenes import spec as base

#: The format this module reads and writes (the file's ``format``).
FORMAT = 1
MAX_CAMERAS = 16
#: Pixels along either side of an image.
MAX_SIDE = 2048
MAX_OBJECTS = 64
#: Bytes of a views file, and of all its arrays unpacked.
MAX_BYTES = 256 << 20
#: Characters of a name, and of ``source`` or ``truth``.
NAME_CHARS = 64
JSON_CHARS = 1 << 18
#: How far a camera's rotation may be from one: matrices are often written with four decimals. What is
#: taken is the nearest rotation.
ROTATION_TOL = 1e-3
#: Bounds of a focal length (pixels) and of a camera's place (metres).
FOCAL = (1.0, 1e6)
FAR = 1e3
DEPTH_FROM = ("simulator", "sensor", "estimated")
IDS_FROM = ("simulator", "model", "hand", "none")
#: The arrays of each camera, and the ones of the file; the ones that must be there first.
PER_CAMERA = ("depth", "K", "cam2world", "rgb", "ids")
WHOLE = ("format", "cameras", "objects", "depth_from", "ids_from", "fixed", "up", "source", "truth")  # fmt: skip
_REQUIRED = (PER_CAMERA[:3], WHOLE[:5])
#: The exit status of refused files, as the scene job's (``scenes.gen``).
EXIT_REFUSED = 4
#: How much of an array is read for its header, and the longest text a matrix is read from.
_HEADER_BYTES = 4096
_MATRIX_BYTES = 4096


class ViewsError(ValueError):
    """The views are refused; the message names the array and what is wrong with it."""


@dataclass(frozen=True)
class View:
    name: str
    #: Metres along the optical axis; 0 where there is no reading.
    depth: np.ndarray
    K: np.ndarray
    cam2world: np.ndarray
    rgb: np.ndarray | None
    ids: np.ndarray | None


@dataclass(frozen=True)
class Views:
    """A views file as read: every array checked, every pose a rotation."""

    views: tuple[View, ...]
    objects: tuple[str, ...]
    fixed: tuple[bool, ...]
    up: np.ndarray
    depth_from: str
    ids_from: str
    source: dict | None
    truth: dict | None
    #: Of the file's bytes.
    sha256: str


# ---------------------------------------------------------------------------
# Headers before arrays


@dataclass(frozen=True)
class _Head:
    """An array as its header describes it, before any of it is unpacked."""

    shape: tuple[int, ...]
    dtype: np.dtype
    fortran: bool
    #: Where its bytes begin, and how many of them there have to be.
    at: int

    @property
    def bytes(self) -> int:
        return math.prod(self.shape) * self.dtype.itemsize


def _head(begin: bytes, size: int, what: str) -> _Head:
    """The header of an ``.npy`` of ``size`` bytes, from its first :data:`_HEADER_BYTES`: a header says itself
    how long it is, and numpy would read that much before it judged it."""
    stream = io.BytesIO(begin)
    try:
        version = np.lib.format.read_magic(stream)
        read = {
            (1, 0): np.lib.format.read_array_header_1_0,
            (2, 0): np.lib.format.read_array_header_2_0,
        }[version]
        shape, fortran, dtype = read(stream)
        at = stream.tell()
    except Exception:  # numpy's own parser of a header anybody wrote: what it raises is not a fixed list
        raise ViewsError(f"{what} is not an .npy array this reader takes") from None
    if dtype.hasobject:
        raise ViewsError(f"{what} holds pickled objects, which are never read")
    head = _Head(shape, dtype, fortran, at)
    if any(n < 0 for n in shape) or head.bytes != size - at:
        raise ViewsError(
            f"{what} has {max(0, size - at)} bytes where its header, of the shape {shape} and the "
            f"type {dtype}, needs {head.bytes}"
        )
    return head


def _expect(head: _Head, what: str, kinds: str, shape: tuple, saying: str) -> None:
    """Refuse an array by its header: ``kinds`` are numpy's letters, a None in ``shape`` is any length."""
    fits = len(head.shape) == len(shape) and all(
        want is None or n == want for n, want in zip(head.shape, shape)
    )
    if head.dtype.kind not in kinds or not fits:
        raise ViewsError(
            f"{what} must be {saying}, not {head.dtype} of the shape {head.shape}"
        )


def _expect_depth(head: _Head, what: str) -> None:
    if head.dtype.kind in "iu":
        raise ViewsError(
            f"{what} must be floating point metres, not {head.dtype}: a depth image of whole numbers "
            "is in some other unit (millimetres, as a rule), which has to be undone first"
        )
    _expect(head, what, "f", (None, None), "an (H, W) array of floating point metres")
    if not all(1 <= n <= MAX_SIDE for n in head.shape):
        raise ViewsError(
            f"{what} is {head.shape[0]} by {head.shape[1]} pixels: a side has 1 to {MAX_SIDE}"
        )


def _expect_names(head: _Head, what: str, low: int, high: int) -> None:
    _expect(head, what, "U", (None,), "a list of names")
    if not low <= head.shape[0] <= high:
        raise ViewsError(f"{what} holds {head.shape[0]} names: {low} to {high} are taken")  # fmt: skip
    if head.dtype.itemsize > 4 * NAME_CHARS:
        raise ViewsError(f"{what} has a name of more than {NAME_CHARS} characters")


# ---------------------------------------------------------------------------
# What an array may say


def _names(values, what: str) -> tuple[str, ...]:
    names = tuple(str(v) for v in values)
    for i, name in enumerate(names):
        if not name.strip() or not name.isprintable():
            raise ViewsError(f"{what}[{i}] is no name: it is empty or not printable")
        if name in names[:i]:
            raise ViewsError(f"{what}[{i}] {name!r} is there twice")
    return names


def _pinhole(value: np.ndarray, what: str) -> np.ndarray:
    k = np.asarray(value, dtype=np.float64)
    if not np.isfinite(k).all():
        raise ViewsError(f"{what} is not finite")
    if k[0, 1] or k[1, 0] or tuple(k[2]) != (0.0, 0.0, 1.0):
        raise ViewsError(
            f"{what} is not a pinhole's [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]"
        )
    if not all(FOCAL[0] <= f <= FOCAL[1] for f in (k[0, 0], k[1, 1])):
        raise ViewsError(
            f"{what} has the focal lengths {k[0, 0]:g} and {k[1, 1]:g}: pixels, {FOCAL[0]:g} to {FOCAL[1]:g}"
        )
    return k


def _pose(value: np.ndarray, what: str) -> np.ndarray:
    t = np.array(value, dtype=np.float64)
    if not np.isfinite(t).all():
        raise ViewsError(f"{what} is not finite")
    if np.abs(t[3] - (0, 0, 0, 1)).max() > ROTATION_TOL:
        raise ViewsError(f"{what} is not a pose: its last row must be 0 0 0 1")
    r = t[:3, :3]
    if np.abs(r.T @ r - np.eye(3)).max() > 2 * ROTATION_TOL or np.linalg.det(r) < 0:
        raise ViewsError(
            f"{what} is not a pose: its first three rows and columns are not a rotation"
        )
    if np.abs(t[:3, 3]).max() > FAR:
        raise ViewsError(f"{what} puts the camera more than {FAR:g} m away")
    u, _, v = np.linalg.svd(r)
    t[:3, :3], t[3] = u @ v, (0, 0, 0, 1)
    return t


def _depth(value: np.ndarray, what: str) -> np.ndarray:
    d = np.asarray(value, dtype=np.float64)
    d = np.where(np.isfinite(d), d, 0.0)
    if (d < 0).any():
        raise ViewsError(
            f"{what} has a negative depth: metres in front of the camera are positive"
        )
    return d


def _json(text: str, what: str) -> dict:
    try:
        value = base.parse(text, 4 * JSON_CHARS)
    except base.SpecError:
        raise ViewsError(f"{what} is not JSON") from None
    if not isinstance(value, dict):
        raise ViewsError(f"{what} is not a JSON object")
    return value


def _truth(value: dict, objects: tuple[str, ...]) -> dict:
    """``truth`` with every geom in the scene spec's normal form."""
    try:
        base._object(value, "truth", ("objects",), ())
        entries = value["objects"]
        if not isinstance(entries, dict) or len(entries) > MAX_OBJECTS:
            raise ViewsError(
                f"truth.objects must be an object of at most {MAX_OBJECTS} names"
            )
        out = {}
        for name, entry in entries.items():
            at = f"truth.objects[{name[:NAME_CHARS]!r}]"
            if objects and name not in objects:
                raise ViewsError(f"{at} is not one of the objects")
            base._object(entry, at, ("geoms",), ("approximate",))
            geoms, approximate = entry["geoms"], entry.get("approximate", False)
            if not isinstance(geoms, list) or not geoms:
                raise ViewsError(f"{at}.geoms must be a list of geoms")
            if not isinstance(approximate, bool):
                raise ViewsError(f"{at}.approximate must be true or false")
            out[name] = {
                "geoms": [
                    base._geom(g, f"{at}.geoms[{i}]") for i, g in enumerate(geoms)
                ],
                "approximate": approximate,
            }
    except base.SpecError as e:
        raise ViewsError(str(e)) from None
    return {"objects": out}


# ---------------------------------------------------------------------------
# Reading


def _open(raw: bytes) -> tuple[zipfile.ZipFile, dict[str, zipfile.ZipInfo]]:
    if len(raw) > MAX_BYTES:
        raise ViewsError(
            f"the views file is {len(raw)} bytes; at most {MAX_BYTES} are taken"
        )
    try:
        archive = zipfile.ZipFile(io.BytesIO(raw))
        members = archive.infolist()
    except Exception:  # as for a header: the archive's index is anybody's bytes
        raise ViewsError("the views file is not an .npz") from None
    known = {f"{key}_{i}" for key in PER_CAMERA for i in range(MAX_CAMERAS)} | {*WHOLE}
    found: dict[str, zipfile.ZipInfo] = {}
    for info in members:
        key = info.filename.removesuffix(".npy")
        if key == info.filename or key not in known:
            raise ViewsError(
                f"the views file holds {info.filename[:NAME_CHARS]!r}, which this format does not have"
            )
        if key in found:
            raise ViewsError(f"the views file holds {key} twice")
        found[key] = info
    return archive, found


def _heads(archive, found: dict) -> dict[str, _Head]:
    out = {}
    for key, info in found.items():
        try:
            with archive.open(info) as stream:
                begin = stream.read(_HEADER_BYTES)
        except Exception:  # an encrypted member, a compression zipfile does not have, a member that is not there
            raise ViewsError(f"{key} cannot be unpacked") from None
        out[key] = _head(begin, info.file_size, key)
    total = sum(h.bytes for h in out.values())
    if total > MAX_BYTES:
        raise ViewsError(f"the views are {total} bytes unpacked; at most {MAX_BYTES} are taken")  # fmt: skip
    return out


def _check_heads(heads: dict[str, _Head]) -> int:
    """Every array's shape and type against the format; the number of cameras."""
    for key in _REQUIRED[1]:
        if key not in heads:
            raise ViewsError(f"the views file has no {key}")
    _expect(heads["format"], "format", "iu", (), "a whole number")
    _expect_names(heads["cameras"], "cameras", 1, MAX_CAMERAS)
    # numpy gives an empty list of names the type of an empty list of numbers.
    if heads["objects"].shape != (0,):
        _expect_names(heads["objects"], "objects", 1, MAX_OBJECTS)
    for key in ("depth_from", "ids_from", "source", "truth"):
        if key in heads:
            _expect(heads[key], key, "U", (), "one text")
            if heads[key].dtype.itemsize > 4 * JSON_CHARS:
                raise ViewsError(f"{key} is longer than {JSON_CHARS} characters")
    if "fixed" in heads:
        n = heads["objects"].shape[0]
        _expect(heads["fixed"], "fixed", "b", (n,), f"{n} booleans, one per object")
    if "up" in heads:
        _expect(heads["up"], "up", "fiu", (3,), "3 numbers")
    cameras = heads["cameras"].shape[0]
    for i in range(MAX_CAMERAS):
        for key in PER_CAMERA:
            name = f"{key}_{i}"
            if name in heads and i >= cameras:
                raise ViewsError(f"{name} is of no camera: there are {cameras}")
            if name not in heads and i < cameras and key in _REQUIRED[0]:
                raise ViewsError(f"the views file has no {name}")
    for i in range(cameras):
        _expect_depth(heads[f"depth_{i}"], f"depth_{i}")
        shape = heads[f"depth_{i}"].shape
        _expect(heads[f"K_{i}"], f"K_{i}", "fiu", (3, 3), "a 3x3 matrix")
        _expect(heads[f"cam2world_{i}"], f"cam2world_{i}", "fiu", (4, 4), "a 4x4 matrix")  # fmt: skip
        if f"rgb_{i}" in heads:
            head = heads[f"rgb_{i}"]
            _expect(head, f"rgb_{i}", "u", (*shape, 3), f"uint8 of the depth's size, {(*shape, 3)}")  # fmt: skip
            if head.dtype.itemsize != 1:
                raise ViewsError(f"rgb_{i} must be uint8, not {head.dtype}")
        if f"ids_{i}" in heads:
            _expect(heads[f"ids_{i}"], f"ids_{i}", "iu", shape, f"whole numbers of the depth's size, {shape}")  # fmt: skip
    return cameras


def _array(archive, info, head: _Head, key: str) -> np.ndarray:
    try:
        with archive.open(info) as stream:
            stream.seek(head.at)
            data = stream.read()
    except Exception:  # a damaged stream, or one whose checksum is not its bytes'
        raise ViewsError(f"{key} cannot be unpacked") from None
    if len(data) != head.bytes:
        raise ViewsError(f"{key} ends after {len(data)} of its {head.bytes} bytes")
    order = "F" if head.fortran else "C"
    return np.frombuffer(data, head.dtype).reshape(head.shape, order=order)


def _choice(value: str, what: str, among: tuple[str, ...]) -> str:
    if value not in among:
        raise ViewsError(f"{what} must be one of {', '.join(among)}")
    return value


def parse(raw: bytes) -> Views:
    """The views in a file's bytes; ViewsError when they are refused."""
    archive, found = _open(raw)
    heads = _heads(archive, found)
    cameras = _check_heads(heads)

    def get(key):
        return _array(archive, found[key], heads[key], key) if key in heads else None

    version = int(get("format"))
    if version != FORMAT:
        raise ViewsError(f"format must be {FORMAT}, not {version}")
    names = _names(get("cameras"), "cameras")
    objects = _names(get("objects"), "objects") if heads["objects"].shape[0] else ()
    ids_from = _choice(str(get("ids_from")), "ids_from", IDS_FROM)
    labelled = [f"ids_{i}" in heads for i in range(cameras)]
    if any(labelled) and not all(labelled):
        raise ViewsError(
            f"ids_{labelled.index(False)} is missing: every camera has ids or none has"
        )
    if labelled[0] != bool(objects):
        raise ViewsError(
            "objects names nothing, and there are ids"
            if labelled[0]
            else "objects names some, and no camera has ids"
        )
    if labelled[0] != (ids_from != "none"):
        raise ViewsError(
            f"ids_from is {ids_from}, and there are {'ids' if labelled[0] else 'none'}"
        )
    views = []
    for i, name in enumerate(names):
        ids = get(f"ids_{i}")
        if ids is not None:
            if ids.min() < 0 or ids.max() > len(objects):
                wrong = ids.min() if ids.min() < 0 else ids.max()
                raise ViewsError(
                    f"ids_{i} has the value {wrong}: the objects are numbered 1 to {len(objects)}"
                )
            ids = ids.astype(np.int64)
        views.append(
            View(
                name=name,
                depth=_depth(get(f"depth_{i}"), f"depth_{i}"),
                K=_pinhole(get(f"K_{i}"), f"K_{i}"),
                cam2world=_pose(get(f"cam2world_{i}"), f"cam2world_{i}"),
                rgb=get(f"rgb_{i}"),
                ids=ids,
            )
        )
    up = np.asarray(get("up") if "up" in heads else (0, 0, 1), dtype=np.float64)
    length = float(np.linalg.norm(up))
    if not math.isfinite(length) or length < 1e-6:
        raise ViewsError("up has no direction")
    fixed = get("fixed")
    texts = {k: _json(str(get(k)), k) for k in ("source", "truth") if k in heads}
    return Views(
        views=tuple(views),
        objects=objects,
        fixed=tuple(bool(f) for f in fixed) if fixed is not None else (False,) * len(objects),
        up=up / length,
        depth_from=_choice(str(get("depth_from")), "depth_from", DEPTH_FROM),
        ids_from=ids_from,
        source=texts.get("source"),
        truth=_truth(texts["truth"], objects) if "truth" in texts else None,
        sha256=hashlib.sha256(raw).hexdigest(),
    )  # fmt: skip


def _bytes_of(path: Path, limit: int, what: str) -> bytes:
    with open(path, "rb") as f:
        raw = f.read(limit + 1)
    if len(raw) > limit:
        raise ViewsError(f"{what} is more than {limit} bytes long")
    return raw


def load(path: str | Path) -> Views:
    """The views in a file."""
    return parse(_bytes_of(Path(path), MAX_BYTES, "the views file"))


# ---------------------------------------------------------------------------
# Writing


def _pack(arrays: dict[str, np.ndarray]) -> bytes:
    """An ``.npz`` that depends on the arrays only: ``np.savez`` writes the time of day into it."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        for key, value in arrays.items():
            member = io.BytesIO()
            np.lib.format.write_array(member, np.asarray(value), allow_pickle=False)
            info = zipfile.ZipInfo(f"{key}.npy", (1980, 1, 1, 0, 0, 0))
            info.compress_type, info.create_system = zipfile.ZIP_DEFLATED, 3
            info.external_attr = 0o644 << 16
            archive.writestr(info, member.getvalue(), compresslevel=6)
    return out.getvalue()


def pack(
    cameras: list[dict],
    *,
    depth_from: str,
    ids_from: str = "none",
    objects=(),
    fixed=None,
    up=None,
    source: dict | None = None,
    truth: dict | None = None,
) -> bytes:
    """The bytes of a views file. Each camera is ``{"name", "depth", "K", "cam2world"}`` with ``rgb`` and
    ``ids`` where there are some. What :func:`parse` would refuse is refused here, so no file is written that
    the next step cannot read."""
    arrays: dict[str, np.ndarray] = {
        "format": np.asarray(FORMAT),
        "cameras": np.asarray([c["name"] for c in cameras], dtype=np.str_),
        "objects": np.asarray(list(objects), dtype=np.str_),
        "depth_from": np.asarray(depth_from),
        "ids_from": np.asarray(ids_from),
    }
    if fixed is not None:
        arrays["fixed"] = np.asarray(fixed, dtype=bool)
    if up is not None:
        arrays["up"] = np.asarray(up, dtype=np.float64)
    for key, value in (("source", source), ("truth", truth)):
        if value is not None:
            arrays[key] = np.asarray(json.dumps(value, sort_keys=True))
    for i, camera in enumerate(cameras):
        for key in PER_CAMERA:
            if camera.get(key) is not None:
                arrays[f"{key}_{i}"] = np.asarray(camera[key])
    raw = _pack(arrays)
    parse(raw)
    return raw


def save(path: str | Path, cameras: list[dict], **more) -> Views:
    """:func:`pack` into a file that is not there yet."""
    raw = pack(cameras, **more)
    with open(path, "xb") as f:
        f.write(raw)
    return parse(raw)


# ---------------------------------------------------------------------------
# The importer


def _npy(path: Path, what: str, check) -> np.ndarray:
    raw = _bytes_of(path, MAX_BYTES, what)
    head = _head(raw[:_HEADER_BYTES], len(raw), what)
    check(head, what)
    order = "F" if head.fortran else "C"
    return np.frombuffer(raw[head.at :], head.dtype).reshape(head.shape, order=order)


def _matrix(path: Path, what: str, n: int) -> np.ndarray:
    text = _bytes_of(path, _MATRIX_BYTES, what).decode("utf-8", "replace")
    try:
        values = [float(v) for v in re.split(r"[\s,;]+", text.strip())]
    except ValueError:
        values = []
    if len(values) != n * n:
        raise ViewsError(f"{what} is not a text of {n} by {n} numbers")
    return np.array(values).reshape(n, n)


def _png(path: Path, what: str, modes: tuple[str, ...]) -> np.ndarray:
    try:
        from PIL import Image
    except ImportError:
        raise ImportError(
            f"{what} is an image, and reading one needs Pillow (pip install pillow)"
        ) from None
    raw = _bytes_of(path, MAX_BYTES, what)
    try:
        image = Image.open(io.BytesIO(raw))
        size, mode = image.size, image.mode
        # An image names its size before it is unpacked, as an array does.
        fits = max(size) <= MAX_SIDE and mode in modes
        value = np.asarray(image) if fits else None
    except (
        Exception
    ):  # Pillow's readers raise what they like on bytes that are no image
        raise ViewsError(f"{what} is not an image that can be read") from None
    if value is None:
        raise ViewsError(
            f"{what} is a {mode} image of {size[0]} by {size[1]}: {' or '.join(modes)} of at most "
            f"{MAX_SIDE} pixels a side is taken"
        )
    return value


def _camera(words: list[str], files: dict) -> dict:
    """One ``--camera <name> depth=<file> K=<file> ...``; ``files`` gets the digests."""
    name, given = words[0], {}
    for word in words[1:]:
        key, sep, path = word.partition("=")
        if not sep or key not in PER_CAMERA or key in given or not path:
            raise ValueError(
                f"--camera {name}: {word!r} is not one of {', '.join(f'{k}=<file>' for k in PER_CAMERA)}, each once"
            )
        given[key] = Path(path)
    for key in _REQUIRED[0]:
        if key not in given:
            raise ValueError(f"--camera {name} needs {key}=<file>")
    out: dict = {"name": name}
    for key, path in given.items():
        what = f"{name}'s {key}"
        if key == "depth":
            out[key] = _npy(path, what, _expect_depth)
        elif key in ("K", "cam2world"):
            out[key] = _matrix(path, what, 3 if key == "K" else 4)
        elif key == "rgb":
            out[key] = _png(path, what, ("RGB", "RGBA"))[:, :, :3]
        elif path.suffix.lower() == ".npy":
            out[key] = _npy(path, what, lambda h, w: _expect(h, w, "iu", (None, None), "an (H, W) array of whole numbers"))  # fmt: skip
        else:
            out[key] = _png(path, what, ("L", "P", "I;16", "I"))
        digest = hashlib.sha256(_bytes_of(path, MAX_BYTES, what)).hexdigest()
        files[f"{name}.{key}"] = {"name": path.name, "sha256": digest}
    return out


def _words(text: str | None) -> list[str]:
    return [w.strip() for w in text.split(",")] if text else []


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--camera", action="append", nargs="+", required=True, metavar="NAME key=FILE")  # fmt: skip
    ap.add_argument("--depth-from", required=True, choices=DEPTH_FROM)
    ap.add_argument("--ids-from", default="none", choices=IDS_FROM)
    ap.add_argument("--objects", help="the names of ids 1, 2, ..., parted by commas")
    ap.add_argument("--fixed", help="the objects that are held where they are")
    ap.add_argument("--up", type=float, nargs=3, metavar=("X", "Y", "Z"))
    args = ap.parse_args(argv)
    try:
        files: dict = {}
        cameras = [_camera(words, files) for words in args.camera]
        objects, fixed = _words(args.objects), _words(args.fixed)
        for name in fixed:
            if name not in objects:
                raise ValueError(f"--fixed: {name} is not one of the objects")
        save(
            args.out,
            cameras,
            depth_from=args.depth_from,
            ids_from=args.ids_from,
            objects=objects,
            fixed=[name in fixed for name in objects] if fixed else None,
            up=args.up,
            source={"files": files},
        )
    except ViewsError as e:
        print(f"scenes.views: {e}", file=sys.stderr)
        return EXIT_REFUSED
    except (ValueError, OSError, ImportError) as e:
        print(f"scenes.views: {e}", file=sys.stderr)
        return 1
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
