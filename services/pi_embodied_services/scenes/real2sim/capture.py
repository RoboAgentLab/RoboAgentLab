"""A recording (``infra/real2sim``): posed pictures of a place and, where grippers worked in it, their tracks.

It is a folder with ``recording.json`` and the files that names, all of them below it:

    {
      "format": 1,
      "name": "tea_table",
      "depth_from": "sensor",
      "cameras": {
        "head": {"K": [[610, 0, 320], [0, 610, 240], [0, 0, 1]], "size": [640, 480]},
        "wrist": {"K": [[...]], "size": [640, 480], "on": "right"}
      },
      "pictures": [
        {"camera": "head", "time_s": 0.0, "cam2world": [[...], [...], [...], [0, 0, 0, 1]],
         "image": "head/0000.jpg", "depth": "head/0000.npy", "sure": "head/0000_sure.png", "hide": "head/0000_hide.png"}
      ],
      "grippers": {
        "right": {"track": "right.npz",
                  "pads": {"closing": [0, 1, 0], "along": [0, 0, 1], "size": [0.02, 0.03], "centre": [0, 0, 0.16]}}
      },
      "holds": [{"gripper": "right", "from_s": 2.1, "to_s": 5.4, "thing": "mug"}]
    }

Lengths are metres, times seconds of one clock. The world is a right-handed frame whose z is up and whose 0 is about the
board the things stand on: ``ground.py`` finds that board, up to 5 degrees and 6 cm off, and takes the rest out. A recording
that only guesses which way is up, or how high the board is, says ``"up": "guessed"``, and the board is looked for up to 9
degrees and 25 cm off.

- A **camera** is a pinhole (pictures come undistorted). ``on`` names the gripper that carries it.
- A **picture** has its camera's pose, x right, y down, z ahead. ``depth`` is an ``.npy`` of metres along the optical
  axis, or a 16-bit PNG of millimetres; 0, NaN and infinity are no reading. ``sure`` is an 8-bit PNG that says how much
  of a depth was measured (255) and how much filled in by a model (0). ``hide`` marks what belongs to no place: a
  person, the gripper itself.
- A **gripper**'s track is an ``.npz`` with ``time_s`` (N), ``base`` (N, 4, 4; the world from the gripper's base),
  ``width`` (N; the opening between its pads) and, where the pads feel, ``force`` (N; newtons). ``pads`` says where the
  two faces are in the base's frame: the axis they close along, the axis toward the finger tips, a face's size
  (across, along), and the middle between them. A ``centre`` that moves as the jaw shuts is a list of
  ``[width, x, y, z]`` or ``[width, x, y, z, lean]``, where ``lean`` is how far (rad) the faces lean to each other.
  ``force_from`` is ``"sensor"``, or ``"pictures"`` where the force was read from pictures of the pads' faces, which can go on
  looking pressed after a thing was let go (``holds.py`` knows of that).
- **holds** are the times a gripper had something in it, where somebody noted them, as far as they are in the recording. Left
  out, they are read from the pads and the jaw (``holds.py``).

Everything but the images is optional. Without depth the things are placed by their outlines alone, each has to be listed with
a ``rough`` place (``things.py``), and the scene has no room; without a gripper by the cameras alone. The folder may come from anywhere: a file is looked for below it and never through a symbolic
link, an array's header is held to its bytes, and nothing is unpickled. What is refused raises ``SpecError``, which
names the field.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from pi_embodied_services.scenes import spec as base
from pi_embodied_services.scenes.asset_import import read_below
from pi_embodied_services.scenes.real2sim import rigid
from pi_embodied_services.scenes.spec import SpecError
from pi_embodied_services.spatial.views import DepthView

FORMAT = 1
NAME = "recording.json"
RECORDING_BYTES = 32 << 20
FILE_BYTES = 64 << 20
TRACK_BYTES = 256 << 20
MAX_PICTURES = 4096
MAX_CAMERAS = 16
MAX_GRIPPERS = 4
MAX_HOLDS = 1024
#: A scene has the recording's cameras, with their pixels.
MAX_SIDE = base.PIXELS[1]
#: Bounds of a focal length (pixels), of a place (m) and of a time (s).
FOCAL = (1.0, 1e6)
FAR = 1e3
SECONDS = 1e6
#: How far a rotation may be from one: matrices are often written with four decimals. The nearest one is taken.
ROTATION_TOL = 1e-3
#: Where a depth can come from. What a ``model`` made of single pictures is measured nowhere.
DEPTH_FROM = ("sensor", "stereo", "simulator", "model", "none")
#: What the recording's z and its 0 are worth.
UP = ("measured", "guessed")
FORCE_FROM = ("sensor", "pictures")
#: The widest opening of a gripper, in metres.
WIDEST = 0.5


# ---------------------------------------------------------------------------
# Arrays of files anybody wrote


def array(raw: bytes, what: str) -> np.ndarray:
    """The array of an ``.npy``'s bytes. Its header is read first and held to the bytes behind it, so nothing is
    unpickled and nothing is made larger than what was read."""
    stream = io.BytesIO(raw)
    try:
        read = {
            (1, 0): np.lib.format.read_array_header_1_0,
            (2, 0): np.lib.format.read_array_header_2_0,
        }[np.lib.format.read_magic(stream)]
        shape, fortran, dtype = read(stream)
        at = stream.tell()
    except (
        Exception
    ):  # numpy's parser of a header anybody wrote: what it raises is no fixed list
        raise SpecError(f"{what} is no .npy array this reader takes") from None
    if dtype.hasobject or math.prod(shape) * dtype.itemsize != len(raw) - at:
        raise SpecError(f"{what} is no plain array: its bytes are not those its header speaks of")  # fmt: skip
    return np.frombuffer(raw, dtype, offset=at).reshape(shape, order="F" if fortran else "C")  # fmt: skip


def arrays(raw: bytes, what: str, wanted: tuple[str, ...], also: tuple[str, ...] = ()) -> dict[str, np.ndarray]:  # fmt: skip
    """The arrays of an ``.npz``'s bytes: all of ``wanted``, some of ``also``, and no other."""
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            found = {i.filename.removesuffix(".npy"): i for i in archive.infolist()}
            if sum(i.file_size for i in found.values()) > TRACK_BYTES:
                raise SpecError(f"{what} is over {TRACK_BYTES} bytes unpacked")
            for key in found:
                if key not in (*wanted, *also):
                    raise SpecError(f"{what} holds {key[:40]!r}; its arrays are {', '.join((*wanted, *also))}")  # fmt: skip
            for key in wanted:
                if key not in found:
                    raise SpecError(f"{what} has no {key}")
            return {k: array(archive.read(i), f"{what}: {k}") for k, i in found.items()}
    except SpecError:
        raise
    except (
        Exception
    ):  # as for a header: a damaged or encrypted archive raises many kinds
        raise SpecError(f"{what} is no .npz that can be read") from None


def _reals(value: np.ndarray, shape: tuple, what: str) -> np.ndarray:
    if value.dtype.kind not in "fiu" or value.shape != shape:
        raise SpecError(f"{what} must be numbers of the shape {shape}, not {value.dtype} of {value.shape}")  # fmt: skip
    return np.array(value, dtype=np.float64)


# ---------------------------------------------------------------------------
# What a recording is made of


@dataclass(frozen=True)
class Camera:
    name: str
    K: np.ndarray
    #: Pixels across and down.
    size: tuple[int, int]
    #: The gripper that carries it; None for one that is worn, or stands.
    on: str | None = None


@dataclass(frozen=True)
class Picture:
    index: int
    camera: Camera
    time_s: float
    cam2world: np.ndarray
    image: str
    depth: str | None = None
    sure: str | None = None
    hide: str | None = None

    @property
    def name(self) -> str:
        return f"{self.index:04d}_{self.camera.name}"


@dataclass(frozen=True)
class Hold:
    """A time in which a gripper had something in it, and what, where that is known."""

    gripper: str
    from_s: float
    to_s: float
    thing: str | None = None


@dataclass(frozen=True)
class Pads:
    """The two faces of a parallel gripper, in the frame of its base."""

    #: The axis they close along and the one toward the finger tips, both of unit length and square to each other.
    closing: np.ndarray
    along: np.ndarray
    #: A face's size across the finger and along it.
    size: tuple[float, float]
    #: Rows of ``[width, x, y, z, lean]`` by rising width: the middle between the faces, and how far they lean.
    places: np.ndarray

    def faces(self, width) -> np.ndarray:
        """At this opening, the base from each of the two pads (2, 4, 4): x across the finger, y along it, z out of the
        face, toward the other one."""
        *middle, lean = (np.interp(width, self.places[:, 0], self.places[:, k]) for k in range(1, 5))  # fmt: skip
        out = np.zeros((2, 4, 4))
        for face, side in zip(out, (1.0, -1.0)):
            off = side * self.closing
            along = math.cos(lean) * self.along + math.sin(lean) * off
            normal = math.cos(lean) * off - math.sin(lean) * self.along
            face[:3, :3] = np.stack([np.cross(along, normal), along, normal], axis=1)
            face[:3, 3] = np.array(middle) - off * width / 2
            face[3, 3] = 1.0
        return out


@dataclass(frozen=True)
class Gripper:
    name: str
    time_s: np.ndarray
    #: The world from the gripper's base, at each time.
    base: np.ndarray
    #: The opening between the pads.
    width: np.ndarray
    #: Newtons on the pads; None where they feel nothing.
    force: np.ndarray | None
    pads: Pads
    #: Where the force is from: one of :data:`FORCE_FROM`.
    force_from: str = "sensor"

    def at(self, time_s) -> np.ndarray:
        return rigid.between(self.time_s, self.base, time_s)

    def width_at(self, time_s) -> np.ndarray:
        return np.interp(time_s, self.time_s, self.width)

    def force_at(self, time_s) -> np.ndarray:
        if self.force is None:
            return np.zeros(np.shape(time_s))
        return np.interp(time_s, self.time_s, self.force)

    def pinch(self, time_s: float) -> tuple[np.ndarray, np.ndarray]:
        """The ends of the line the fingers close on, in the world: the middles of the two pads."""
        faces = self.at(time_s) @ self.pads.faces(float(self.width_at(time_s)))
        return faces[0, :3, 3], faces[1, :3, 3]


def span(recording: Recording) -> tuple[float, float]:
    """The first and the last moment of a recording, by its pictures and its grippers."""
    times = [np.array([p.time_s for p in recording.pictures])]
    times = np.concatenate([*times, *(g.time_s for g in recording.grippers.values())])
    return float(times.min()), float(times.max())


def within(span: tuple[float, float], from_s: float, to_s: float, what: str) -> tuple[float, float]:  # fmt: skip
    """As much of a time that somebody noted as is in a recording's; SpecError when nothing is."""
    a, b = max(from_s, span[0]), min(to_s, span[1])
    if b <= a:
        raise SpecError(f"{what} is from {from_s:g} to {to_s:g} s, and the recording from {span[0]:g} to {span[1]:g} s")  # fmt: skip
    return a, b


class Recording:
    """A recording as read: every pose a rigid motion, every file named below its folder. Images, depths and masks are
    read when they are asked for."""

    def __init__(self, root: Path, body: dict, sha256: str):
        self.root, self.sha256 = root, sha256
        base._object(body, "the recording", ("format", "name", "depth_from", "cameras", "pictures"), ("up", "grippers", "holds"))  # fmt: skip
        if type(body["format"]) is not int or body["format"] != FORMAT:
            raise SpecError(f"format must be {FORMAT}")
        self.name = base._name(body["name"], "name")
        self.depth_from = body["depth_from"]
        if self.depth_from not in DEPTH_FROM:
            raise SpecError(f"depth_from must be one of {', '.join(DEPTH_FROM)}")
        self.up = body.get("up", "measured")
        if self.up not in UP:
            raise SpecError(f"up must be one of {', '.join(UP)}")
        grippers = _dict(body.get("grippers", {}), "grippers", MAX_GRIPPERS)
        self.grippers = {n: self._gripper(n, v) for n, v in grippers.items()}
        cameras = _dict(body["cameras"], "cameras", MAX_CAMERAS)
        self.cameras = {n: self._camera(n, v) for n, v in cameras.items()}
        given = _list(body["pictures"], "pictures", MAX_PICTURES)
        if not given:
            raise SpecError("pictures must hold at least one")
        made = [self._picture(i, v) for i, v in enumerate(given)]
        self.pictures = sorted(made, key=lambda p: (p.time_s, p.index))
        #: The files the recording names, each once.
        self.named = [*dict.fromkeys([g["track"] for g in grippers.values()] + [f for p in made for f in (p.image, p.depth, p.sure, p.hide) if f])]  # fmt: skip
        holds = body.get("holds")
        #: The holds somebody noted; None when nobody did.
        self.noted = None if holds is None else [self._hold(i, v) for i, v in enumerate(_list(holds, "holds", MAX_HOLDS))]  # fmt: skip

    @classmethod
    def load(cls, folder: str | Path) -> Recording:
        root = Path(folder)
        raw = read_below(root, NAME, RECORDING_BYTES)
        return cls(root, base.parse(raw, RECORDING_BYTES), hashlib.sha256(raw).hexdigest())  # fmt: skip

    def files(self) -> str:
        """The digest of what all the files hold that the recording names."""
        said = hashlib.sha256()
        for name in self.named:
            said.update(
                hashlib.sha256(read_below(self.root, name, TRACK_BYTES)).digest()
            )
        return said.hexdigest()

    def moved(self, frame: np.ndarray) -> Recording:
        """The same recording in another world: ``frame`` is that one from its own."""
        out = copy.copy(self)
        out.pictures = [replace(p, cam2world=frame @ p.cam2world) for p in self.pictures]  # fmt: skip
        out.grippers = {n: replace(g, base=frame @ g.base) for n, g in self.grippers.items()}  # fmt: skip
        return out

    # -- the parts ---------------------------------------------------------------

    def _camera(self, name: str, value) -> Camera:
        at = f"cameras.{name}"
        base._object(value, at, ("K", "size"), ("on",))
        size = base._vector(value["size"], f"{at}.size", 2, 16, MAX_SIDE)
        if any(s != int(s) for s in size):
            raise SpecError(f"{at}.size must be two whole numbers of pixels")
        on = value.get("on")
        if on is not None and on not in self.grippers:
            raise SpecError(f"{at}.on names {str(on)[:40]!r}, which is no gripper of the recording")  # fmt: skip
        K = _matrix(value["K"], f"{at}.K", 3)
        if K[0, 1] or K[1, 0] or tuple(K[2]) != (0.0, 0.0, 1.0):
            raise SpecError(f"{at}.K is no pinhole's [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]")  # fmt: skip
        if not all(FOCAL[0] <= K[k, k] <= FOCAL[1] for k in (0, 1)):
            raise SpecError(f"{at}.K has focal lengths out of {FOCAL[0]:g} to {FOCAL[1]:g} pixels")  # fmt: skip
        return Camera(name, K, (int(size[0]), int(size[1])), on)

    def _picture(self, i: int, value) -> Picture:
        at = f"pictures[{i}]"
        base._object(value, at, ("camera", "time_s", "cam2world", "image"), ("depth", "sure", "hide"))  # fmt: skip
        if not isinstance(value["camera"], str) or value["camera"] not in self.cameras:
            raise SpecError(f"{at}.camera is none of the recording's")
        if "depth" in value and self.depth_from == "none":
            raise SpecError(f"{at} has a depth, and depth_from is none")
        for key in ("image", "depth", "sure", "hide"):
            if key in value and not isinstance(value[key], str):
                raise SpecError(f"{at}.{key} must be the name of a file")
        return Picture(
            i,
            self.cameras[value["camera"]],
            base._number(value["time_s"], f"{at}.time_s", -SECONDS, SECONDS),
            _pose(_matrix(value["cam2world"], f"{at}.cam2world", 4), f"{at}.cam2world"),
            value["image"],
            *(value.get(key) for key in ("depth", "sure", "hide")),
        )

    def _gripper(self, name: str, value) -> Gripper:
        at = f"grippers.{name}"
        base._object(value, at, ("track", "pads"), ("force_from",))
        source = value.get("force_from", FORCE_FROM[0])
        if source not in FORCE_FROM:
            raise SpecError(f"{at}.force_from must be one of {', '.join(FORCE_FROM)}")
        if not isinstance(value["track"], str):
            raise SpecError(f"{at}.track must be the name of a file")
        got = arrays(read_below(self.root, value["track"], TRACK_BYTES), f"{at}.track", ("time_s", "base", "width"), ("force",))  # fmt: skip
        n = got["time_s"].shape[0] if got["time_s"].ndim == 1 else 0
        if not n:
            raise SpecError(f"{at}.track's time_s must be a list of times")
        time_s = _reals(got["time_s"], (n,), f"{at}.track's time_s")
        width = _reals(got["width"], (n,), f"{at}.track's width")
        poses = _reals(got["base"], (n, 4, 4), f"{at}.track's base")
        if not np.isfinite(time_s).all() or (np.diff(time_s) <= 0).any():
            raise SpecError(
                f"{at}.track's time_s must rise from one reading to the next"
            )
        if not ((width >= -1e-3) & (width <= WIDEST)).all():
            raise SpecError(f"{at}.track's width must be metres from 0 to {WIDEST:g}")
        force = None
        if "force" in got:
            force = np.abs(np.nan_to_num(_reals(got["force"], (n,), f"{at}.track's force"), posinf=0.0, neginf=0.0))  # fmt: skip
        return Gripper(name, time_s, _pose(poses, f"{at}.track's base"), np.maximum(width, 0.0), force, _pads(value["pads"], f"{at}.pads"), source)  # fmt: skip

    def _hold(self, i: int, value) -> Hold:
        at = f"holds[{i}]"
        base._object(value, at, ("gripper", "from_s", "to_s"), ("thing",))
        if not isinstance(value["gripper"], str) or value["gripper"] not in self.grippers:  # fmt: skip
            raise SpecError(f"{at}.gripper is none of the recording's")
        a, b = (base._number(value[k], f"{at}.{k}", -SECONDS, SECONDS) for k in ("from_s", "to_s"))  # fmt: skip
        if b <= a:
            raise SpecError(f"{at} ends before it begins")
        a, b = within(span(self), a, b, at)
        thing = value.get("thing")
        return Hold(value["gripper"], a, b, None if thing is None else base._name(thing, f"{at}.thing"))  # fmt: skip

    # -- what a picture shows ------------------------------------------------------

    def _open(self, p: Picture, name: str, key: str):
        """The image of a file, its header held to the camera's size before it is unpacked."""
        from PIL import Image

        what = f"pictures[{p.index}].{key}"
        raw = read_below(self.root, name, FILE_BYTES)
        try:
            image = Image.open(io.BytesIO(raw), formats=("PNG", "JPEG"))
            size = image.size
        except Exception:  # Pillow raises many kinds for a file that is none
            raise SpecError(f"{what} is no PNG or JPEG that can be read") from None
        if size != p.camera.size:
            raise SpecError(f"{what} is {size[0]} x {size[1]} pixels, and its camera's {p.camera.size[0]} x {p.camera.size[1]}")  # fmt: skip
        return image

    def _pixels(self, p: Picture, name: str, key: str, mode: str | None) -> np.ndarray:
        try:
            image = self._open(p, name, key)
            return np.asarray(image if mode is None else image.convert(mode))
        except SpecError:
            raise
        except Exception:
            raise SpecError(f"pictures[{p.index}].{key} is damaged") from None

    def image(self, p: Picture) -> np.ndarray:
        """The picture, (H, W, 3) uint8."""
        return self._pixels(p, p.image, "image", "RGB")

    def depth(self, p: Picture) -> np.ndarray | None:
        """Metres along the optical axis (H, W; float32), 0 where there is no reading; None without a depth."""
        if p.depth is None:
            return None
        what = f"pictures[{p.index}].depth"
        if p.depth.endswith(".npy"):
            got = array(read_below(self.root, p.depth, FILE_BYTES), what)
            if got.dtype.kind != "f" or got.shape != p.camera.size[::-1]:
                raise SpecError(f"{what} must be floating point metres of its picture's size, not {got.dtype} of {got.shape}")  # fmt: skip
            got = got.astype(np.float32)
        else:
            got = self._pixels(p, p.depth, "depth", None)
            if got.dtype.kind not in "iu" or got.ndim != 2:
                raise SpecError(f"{what} is no 16-bit PNG of millimetres")
            got = got.astype(np.float32) / 1000
        return np.where(np.isfinite(got) & (got > 0), got, np.float32(0))

    def sure(self, p: Picture) -> np.ndarray | None:
        """How much of each depth was measured, 0 to 1 (H, W; float32); None without a depth."""
        if p.depth is None:
            return None
        if p.sure is None:
            return np.full(p.camera.size[::-1], float(self.depth_from != "model"), np.float32)  # fmt: skip
        return self._pixels(p, p.sure, "sure", "L").astype(np.float32) / 255

    def hidden(self, p: Picture) -> np.ndarray:
        """The pixels of a person or a gripper (H, W; bool)."""
        if p.hide is None:
            return np.zeros(p.camera.size[::-1], bool)
        return self._pixels(p, p.hide, "hide", "L") > 0

    def view(self, p: Picture) -> DepthView | None:
        """The depth with its camera, as ``spatial`` takes it; None without a depth."""
        depth = self.depth(p)
        return None if depth is None else DepthView(depth, p.camera.K, p.cam2world, None, p.camera.name)  # fmt: skip


def _dict(value, what: str, most: int) -> dict:
    if not isinstance(value, dict) or len(value) > most:
        raise SpecError(f"{what} must be an object of at most {most} by their names")
    return {base._name(k, f"a name of {what}"): v for k, v in value.items()}


def _list(value, what: str, most: int) -> list:
    if not isinstance(value, list) or len(value) > most:
        raise SpecError(f"{what} must be a list of at most {most}")
    return value


def _matrix(value, what: str, n: int) -> np.ndarray:
    rows = _list(value, what, n)
    if len(rows) != n:
        raise SpecError(f"{what} must be {n} rows of {n} numbers")
    return np.array([base._vector(r, f"{what}[{i}]", n, -1e6, 1e6) for i, r in enumerate(rows)])  # fmt: skip


def _pose(value: np.ndarray, what: str) -> np.ndarray:
    """The nearest rigid motions to one or many (..., 4, 4); SpecError when they are none."""
    if not np.isfinite(value).all() or np.abs(value[..., 3, :] - (0, 0, 0, 1)).max() > ROTATION_TOL:  # fmt: skip
        raise SpecError(f"{what} is no pose: its last row must be 0 0 0 1")
    turn = value[..., :3, :3]
    off = np.abs(np.swapaxes(turn, -1, -2) @ turn - np.eye(3)).max()
    if off > 2 * ROTATION_TOL or (np.linalg.det(turn) < 0).any():
        raise SpecError(f"{what} is no pose: its first three rows and columns are no rotation")  # fmt: skip
    if np.abs(value[..., :3, 3]).max() > FAR:
        raise SpecError(f"{what} is over {FAR:g} m away")
    u, _, v = np.linalg.svd(turn)
    out = value.copy()
    out[..., :3, :3], out[..., 3, :] = u @ v, (0, 0, 0, 1)
    return out


def _pads(value, at: str) -> Pads:
    base._object(value, at, ("closing", "along", "size", "centre"), ())
    closing, along = (np.array(base._vector(value[k], f"{at}.{k}", 3, -1, 1)) for k in ("closing", "along"))  # fmt: skip
    if any(abs(np.linalg.norm(a) - 1) > ROTATION_TOL for a in (closing, along)) or abs(closing @ along) > ROTATION_TOL:  # fmt: skip
        raise SpecError(f"{at}.closing and {at}.along must be unit axes square to each other")  # fmt: skip
    rows = _list(value["centre"], f"{at}.centre", 256)
    if rows and not isinstance(rows[0], list):
        rows = [[0.0, *base._vector(rows, f"{at}.centre", 3, -1, 1)]]
    out = []
    for i, row in enumerate(rows):
        n = 5 if isinstance(row, list) and len(row) == 5 else 4
        out.append([*base._vector(row, f"{at}.centre[{i}]", n, -2, 2), 0.0][:5])
    places = np.array(out).reshape(-1, 5)
    if not len(places) or (np.diff(places[:, 0]) <= 0).any():
        raise SpecError(f"{at}.centre must be a place, or rows of [width, x, y, z] by rising width")  # fmt: skip
    size = base._vector(value["size"], f"{at}.size", 2, 1e-3, 0.5)
    return Pads(closing / np.linalg.norm(closing), along / np.linalg.norm(along), (size[0], size[1]), places)  # fmt: skip


# ---------------------------------------------------------------------------
# Writing one


def write(
    folder: str | Path,
    name: str,
    cameras: dict[str, dict],
    pictures: list[dict],
    *,
    depth_from: str = "sensor",
    up: str = "measured",
    grippers: dict[str, dict] | None = None,
    holds: list[dict] | None = None,
) -> Recording:
    """Write a recording from arrays, for whoever turns another format into this one, and read it back. ``cameras``,
    ``grippers`` and ``holds`` are the format's own, with a gripper's ``track`` a dictionary of arrays; a picture has
    arrays in place of its files: ``image`` (H, W, 3), ``depth`` in metres, ``sure`` 0 to 1 and ``hide`` true or false.
    """
    from PIL import Image

    root = Path(folder)
    (root / "pictures").mkdir(parents=True, exist_ok=True)
    listed = []
    for i, p in enumerate(pictures):
        stem = f"pictures/{i:04d}_{p['camera']}"
        out = {
            "camera": p["camera"],
            "time_s": float(p["time_s"]),
            "cam2world": np.asarray(p["cam2world"], float).tolist(),
            "image": f"{stem}.png",
        }
        Image.fromarray(np.asarray(p["image"], np.uint8)).save(root / out["image"])
        if p.get("depth") is not None:
            out["depth"] = f"{stem}_depth.npy"
            np.save(root / out["depth"], np.asarray(p["depth"], np.float32))
        for key, scale in (("sure", 255), ("hide", 255)):
            if p.get(key) is not None:
                out[key] = f"{stem}_{key}.png"
                grey = np.round(np.asarray(p[key], np.float32) * scale).astype(np.uint8)
                Image.fromarray(grey).save(root / out[key])
        listed.append(out)
    hands = {}
    for hand, g in (grippers or {}).items():
        np.savez_compressed(root / f"{hand}.npz", **g["track"])
        hands[hand] = {**g, "track": f"{hand}.npz"}
    body = {
        "format": FORMAT,
        "name": name,
        "depth_from": depth_from,
        "up": up,
        "cameras": {
            n: {**c, "K": np.asarray(c["K"], float).tolist()}
            for n, c in cameras.items()
        },  # fmt: skip
        "pictures": listed,
        "grippers": hands,
        **({} if holds is None else {"holds": holds}),
    }
    (root / NAME).write_text(json.dumps(body, indent=1) + "\n", encoding="utf-8")
    return Recording.load(root)
