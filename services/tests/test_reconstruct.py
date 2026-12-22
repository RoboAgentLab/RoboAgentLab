"""Scenes from posed depth views (``infra/real2sim``): the views file, the rays, the fit and the job.

No simulator takes part. The depth images come from a second way to the same numbers that is written
here, sphere tracing of signed distances, and shares nothing with ``scenes/rays.py``.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import struct
import zipfile
from dataclasses import replace

import numpy as np
import pytest

from pi_embodied_services.scenes import (
    fit,
    overlap,
    rays,
    reconstruct,
    sight,
    spec,
    views,
)
from pi_embodied_services.scenes.reconstruct import Options
from pi_embodied_services.scenes.views import Views, ViewsError

# ---------------------------------------------------------------------------
# An independent way to a depth image


def turned(yaw: float) -> list[float]:
    """The quaternion of a turn about the vertical, in degrees."""
    return [math.cos(math.radians(yaw) / 2), 0.0, 0.0, math.sin(math.radians(yaw) / 2)]


def lying(yaw: float) -> list[float]:
    """The quaternion that lays a solid's own z along the direction of that yaw."""
    a, h = math.radians(yaw) / 2, math.sqrt(0.5)
    return [h * math.cos(a), -h * math.sin(a), h * math.cos(a), h * math.sin(a)]


def matrix(quat) -> np.ndarray:
    w, x, y, z = np.asarray(quat, float) / np.linalg.norm(quat)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def box(size, pos, yaw: float = 0.0, **more) -> dict:
    return {"type": "box", "size": list(size), "pos": list(pos), "quat": turned(yaw), **more}  # fmt: skip


def round_(kind: str, radius: float, length: float, pos, quat=(1.0, 0.0, 0.0, 0.0)) -> dict:  # fmt: skip
    return {"type": kind, "radius": radius, "length": length, "pos": list(pos), "quat": list(quat)}  # fmt: skip


def ball(radius: float, pos) -> dict:
    return {"type": "sphere", "radius": radius, "pos": list(pos), "quat": [1.0, 0.0, 0.0, 0.0]}  # fmt: skip


FLOOR = {"type": "plane", "pos": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0]}


def distance(solid: dict, points: np.ndarray) -> np.ndarray:
    """The signed distance of the points to a solid's surface, negative inside."""
    if solid["type"] == "plane":
        return (points - solid["pos"]) @ np.array(solid["normal"])
    q = (points - solid["pos"]) @ matrix(solid["quat"])
    if solid["type"] == "sphere":
        return np.linalg.norm(q, axis=1) - solid["radius"]
    if solid["type"] == "box":
        e = np.abs(q) - np.array(solid["size"]) / 2
        return np.linalg.norm(np.maximum(e, 0), axis=1) + np.minimum(e.max(1), 0)
    half = solid["length"] / 2
    if solid["type"] == "capsule":
        q[:, 2] -= np.clip(q[:, 2], -half, half)
        return np.linalg.norm(q, axis=1) - solid["radius"]
    a = np.hypot(q[:, 0], q[:, 1]) - solid["radius"]
    b = np.abs(q[:, 2]) - half
    return np.minimum(np.maximum(a, b), 0) + np.hypot(np.maximum(a, 0), np.maximum(b, 0))  # fmt: skip


def looking(eye, at) -> np.ndarray:
    """The pose of a camera (x right, y down, z forward) at ``eye`` that looks at ``at``, z up."""
    eye, at = np.asarray(eye, float), np.asarray(at, float)
    z = (at - eye) / np.linalg.norm(at - eye)
    x = np.cross(z, (0, 0, 1))
    x /= np.linalg.norm(x)
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = np.stack([x, np.cross(z, x), z], 1), eye
    return out


def ring(n: int = 3, far=0.8, elevation=35.0, at=(0, 0, 0.05), first=30.0) -> list[np.ndarray]:  # fmt: skip
    out = []
    for i in range(n):
        a, e = math.radians(first + 360 * i / n), math.radians(elevation)
        way = np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)])  # fmt: skip
        out.append(looking(np.array(at) + far * way, at))
    return out


def pinhole(size=(160, 120), fovy=45.0) -> np.ndarray:
    f = size[1] / 2 / math.tan(math.radians(fovy) / 2)
    return np.array([[f, 0, (size[0] - 1) / 2], [0, f, (size[1] - 1) / 2], [0, 0, 1]])


def traced(solids: list[dict], pose, K, size) -> tuple[np.ndarray, np.ndarray]:
    """The depth image (0: nothing within 20 m) and the solid each pixel shows (-1: none)."""
    c, r = np.meshgrid(np.arange(size[0]), np.arange(size[1]))
    way = np.stack([(c - K[0, 2]) / K[0, 0], (r - K[1, 2]) / K[1, 1], np.ones(c.shape)], -1)  # fmt: skip
    way = way.reshape(-1, 3) @ pose[:3, :3].T
    long = np.linalg.norm(way, axis=1)
    way /= long[:, None]
    gone, left, hit = np.zeros(len(way)), np.arange(len(way)), np.full(len(way), -1)
    for _ in range(400):
        near = np.stack([distance(s, pose[:3, 3] + gone[left, None] * way[left]) for s in solids])  # fmt: skip
        gone[left] += near.min(0)
        met = near.min(0) < 1e-7
        hit[left[met]] = near.argmin(0)[met]
        left = left[~met & (gone[left] < 20)]
        if not len(left):
            break
    depth = np.where(hit >= 0, gone / long, 0.0)
    return depth.reshape(c.shape), hit.reshape(c.shape)


def views_of(
    things: dict[str, dict],
    cameras: list[np.ndarray],
    *,
    size=(160, 120),
    fovy=45.0,
    background=(FLOOR,),
    masks=True,
    noise=0.0,
    missing=0.0,
    seed=0,
    alter=None,
    **more,
) -> Views:
    """The things on the background as a views file, written and read. ``noise`` grows with the square of the
    depth, ``missing`` is the share of pixels without a reading, and ``alter`` may change a camera's arrays."""
    draw, K = np.random.default_rng(seed), pinhole(size, fovy)
    out = []
    for i, pose in enumerate(cameras):
        depth, hit = traced([*background, *things.values()], pose, K, size)
        depth = np.where(depth > 0, depth + draw.normal(size=depth.shape) * noise * depth**2, 0)  # fmt: skip
        depth = np.where(draw.random(depth.shape) < missing, 0, depth)
        camera = {"name": f"cam{i}", "depth": depth.astype(np.float32), "K": K, "cam2world": pose}  # fmt: skip
        if masks:
            camera["ids"] = np.maximum(hit - len(background) + 1, 0).astype(np.uint8)
        out.append(alter(camera) if alter else camera)
    who = {"depth_from": "simulator", "ids_from": "simulator" if masks else "none"}
    return views.parse(views.pack(out, objects=list(things) if masks else (), **{**who, **more}))  # fmt: skip


def made(things, cameras, options=Options(), **more) -> tuple[dict, dict]:
    """The spec and the account of a reconstruction; every spec is one the scene job takes."""
    text, account = reconstruct.reconstruct(views_of(things, cameras, **more), options)
    scene = spec.load(text)
    assert account["spec"]["sha256"] == hashlib.sha256(text).hexdigest()
    return scene.spec, account


def off(o: dict, true: dict, account: dict) -> tuple[float, float, float]:
    """How far an object of an account is from the true solid: its middle (mm), its yaw (degrees, up to the
    shape's symmetry) and its worst size (mm)."""
    frame = np.array(account["scene_from_source"])
    at = frame[:3, :3] @ np.array(true["pos"]) + frame[:3, 3]
    far = 1e3 * float(np.linalg.norm(at - o["pos"]))
    if true["type"] == "sphere":
        return far, 0.0, 1e3 * abs(o["sizes"]["radius"] - true["radius"])
    way = frame[:3, :3] @ matrix(true["quat"])[:, 0 if true["type"] == "box" else 2]
    yaw = o["yaw_deg"] - math.degrees(math.atan2(way[1], way[0]))
    if true["type"] == "box":
        x, y, z = true["size"]
        ways = [((yaw + 90 * k + 90) % 180 - 90, (y, x, z) if k else (x, y, z)) for k in (0, 1)]  # fmt: skip
        turn, size = min(ways, key=lambda w: abs(w[0]))
        return far, abs(turn), 1e3 * float(np.abs(np.array(o["sizes"]["size"]) - size).max())  # fmt: skip
    size = 1e3 * max(abs(o["sizes"][k] - true[k]) for k in ("radius", "length"))
    return far, 0.0 if abs(way[2]) > 0.9 else abs((yaw + 90) % 180 - 90), size


def named(account: dict) -> dict[str, dict]:
    return {o["object"] or o["name"]: o for o in account["objects"]}


#: Six things: two boxes, a can that stands, a can that lies, a ball, and a box on the first.
SIX = {
    "Red box": box((0.1, 0.06, 0.08), (-0.15, -0.1, 0.04), 20),
    "tall box": box((0.05, 0.05, 0.15), (0.12, -0.12, 0.075), -10),
    "can": round_("cylinder", 0.033, 0.12, (0, 0.12, 0.06)),
    "can, lying": round_("cylinder", 0.03, 0.11, (0.16, 0.08, 0.03), lying(65)),
    "ball": ball(0.04, (-0.02, -0.02, 0.04)),
    "on top": box((0.05, 0.04, 0.03), (-0.15, -0.1, 0.095), 50),
}
FORMS = {
    "Red box": "box",
    "tall box": "box",
    "can": "standing cylinder",
    "can, lying": "lying cylinder",
    "ball": "sphere",
    "on top": "box",
}


def truth_of(things: dict[str, dict]) -> dict:
    return {"objects": {name: {"geoms": [thing]} for name, thing in things.items()}}


@pytest.fixture(scope="module")
def six_views() -> Views:
    return views_of(SIX, ring(3, 1.0), truth=truth_of(SIX))


@pytest.fixture(scope="module")
def six(six_views) -> tuple[bytes, dict]:
    return reconstruct.reconstruct(six_views, Options())


# ---------------------------------------------------------------------------
# The views file


def arrays(**changes) -> dict:
    """The arrays of a small good file of two cameras and two objects; None takes one away."""
    pose = looking((0.5, 0, 0.4), (0, 0, 0))
    out = {
        "format": np.asarray(1),
        "cameras": np.array(["left", "right"]),
        "objects": np.array(["cup", "box"]),
        "fixed": np.array([False, True]),
        "up": np.array([0.0, 0.0, 2.0]),
        "depth_from": np.asarray("sensor"),
        "ids_from": np.asarray("hand"),
        "source": np.asarray('{"taken": "by hand"}'),
        "truth": np.asarray(json.dumps({"objects": {"cup": {"geoms": [ball(0.05, (0, 0, 0.05))]}}})),
    }  # fmt: skip
    for i in range(2):
        out |= {
            f"depth_{i}": np.full((6, 8), 0.5, np.float32),
            f"K_{i}": pinhole((8, 6)),
            f"cam2world_{i}": pose,
            f"rgb_{i}": np.zeros((6, 8, 3), np.uint8),
            f"ids_{i}": np.ones((6, 8), np.int32),
        }
    out |= {k: v for k, v in changes.items() if v is not None}
    return {k: v for k, v in out.items() if changes.get(k, v) is not None}


def zipped(value: dict) -> bytes:
    """As numpy itself writes them: a file need not come from this package's writer."""
    out = io.BytesIO()
    np.savez(out, **value)
    return out.getvalue()


def member(raw: bytes, name: str, data: bytes) -> bytes:
    """The archive with one more member, or with that one's bytes replaced."""
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(raw)) as old, zipfile.ZipFile(out, "w") as new:
        for info in old.infolist():
            if info.filename != name:
                new.writestr(info, old.read(info))
        new.writestr(name, data)
    return out.getvalue()


def header(shape: str, descr: str = "<f8", long: int | None = None) -> bytes:
    """An ``.npy`` header that says what it is told to, and nothing after it."""
    text = (
        f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}".encode()
    )
    text += b" " * (-(len(text) + 11) % 64) + b"\n"
    if long is not None:
        return b"\x93NUMPY\x02\x00" + struct.pack("<I", long) + text
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(text)) + text


def test_a_views_file_is_read_with_every_pose_a_rotation_and_every_missing_reading_a_zero():
    depth = np.full((6, 8), 0.5, np.float16)
    depth[0, :3] = (np.nan, np.inf, 0)
    rough = np.round(arrays()["cam2world_0"], 4)
    raw = zipped(arrays(depth_0=depth, cam2world_0=rough, depth_1=np.asfortranarray(np.arange(48.0).reshape(6, 8))))  # fmt: skip
    v = views.parse(raw)
    assert [x.name for x in v.views] == ["left", "right"]
    assert v.objects == ("cup", "box") and v.fixed == (False, True)
    assert v.views[0].depth[0].tolist() == [0, 0, 0] + [0.5] * 5
    assert v.views[1].depth.tolist() == np.arange(48.0).reshape(6, 8).tolist()
    turn = v.views[0].cam2world[:3, :3]
    assert np.abs(turn @ turn.T - np.eye(3)).max() < 1e-12
    assert np.abs(turn - rough[:3, :3]).max() < 1e-4
    assert v.up.tolist() == [0, 0, 1]
    assert (v.depth_from, v.ids_from) == ("sensor", "hand")
    assert v.source == {"taken": "by hand"}
    assert v.truth["objects"]["cup"]["approximate"] is False
    assert v.truth["objects"]["cup"]["geoms"][0]["radius"] == 0.05
    assert v.sha256 == hashlib.sha256(raw).hexdigest()


def test_what_may_be_left_out_of_a_views_file_has_a_default():
    less = dict.fromkeys(("fixed", "up", "source", "truth", "rgb_0", "rgb_1"))
    v = views.parse(zipped(arrays(**less)))
    assert v.fixed == (False, False) and v.up.tolist() == [0, 0, 1]
    assert v.source is None and v.truth is None and v.views[0].rgb is None
    bare = {**less, "ids_0": None, "ids_1": None, "objects": np.array([]), "ids_from": np.asarray("none")}  # fmt: skip
    v = views.parse(zipped(arrays(**bare)))
    assert v.objects == () and v.fixed == () and v.views[0].ids is None


GOOD_POSE = arrays()["cam2world_0"]


def pose_with(at, value) -> np.ndarray:
    out = GOOD_POSE.copy()
    out[at] = value
    return out


def truth_with(entry) -> np.ndarray:
    return np.asarray(json.dumps({"objects": {"cup": entry}}))


#: What is refused: the change to a good file's arrays, and what the refusal says.
REFUSED = {
    "no format": ({"format": None}, "the views file has no format"),
    "no cameras": ({"cameras": None}, "has no cameras"),
    "no objects": ({"objects": None}, "has no objects"),
    "no word on the depth": ({"depth_from": None}, "has no depth_from"),
    "no word on the ids": ({"ids_from": None}, "has no ids_from"),
    "a camera without a depth": ({"depth_1": None}, "has no depth_1"),
    "a camera without a K": ({"K_0": None}, "has no K_0"),
    "a camera without a pose": ({"cam2world_1": None}, "has no cam2world_1"),
    "another format": ({"format": np.asarray(2)}, "format must be 1, not 2"),
    "a format in words": ({"format": np.asarray("one")}, "format must be a whole number"),
    "an array nobody knows": ({"normals_0": np.zeros(3)}, r"holds 'normals_0\.npy', which this format does not have"),
    "an array of no camera": ({"depth_2": np.zeros((6, 8))}, "depth_2 is of no camera: there are 2"),
    "no camera at all": ({"cameras": np.array([], dtype="U1")}, "cameras holds 0 names: 1 to 16"),
    "too many cameras": ({"cameras": np.array([f"c{i}" for i in range(17)])}, "cameras holds 17 names"),
    "a camera without a name": ({"cameras": np.array(["left", " "])}, r"cameras\[1\] is no name"),
    "two cameras of one name": ({"cameras": np.array(["left", "left"])}, r"cameras\[1\] 'left' is there twice"),
    "a name without an end": ({"cameras": np.array(["left", "x" * 65])}, "cameras has a name of more than 64"),
    "names that are numbers": ({"cameras": np.array([1, 2])}, "cameras must be a list of names"),
    "a pickled object": ({"cameras": np.array([{}, {}], dtype=object)}, "cameras holds pickled objects, which are never read"),
    "too many objects": ({"objects": np.array([f"o{i}" for i in range(65)]), "fixed": None}, "objects holds 65 names"),
    "two objects of one name": ({"objects": np.array(["cup", "cup"])}, "'cup' is there twice"),
    "fixed of another length": ({"fixed": np.array([True])}, "fixed must be 2 booleans"),
    "fixed in numbers": ({"fixed": np.array([0, 1])}, "fixed must be 2 booleans"),
    "depth in millimetres": ({"depth_0": np.full((6, 8), 500, np.uint16)}, "depth_0 must be floating point metres.*millimetres"),
    "a depth of three axes": ({"depth_0": np.zeros((6, 8, 1))}, r"depth_0 must be an \(H, W\) array"),
    "a depth too wide": ({"depth_0": np.zeros((1, 2049))}, "depth_0 is 1 by 2049 pixels: a side has 1 to 2048"),
    "a depth of nothing": ({"depth_0": np.zeros((0, 8))}, "depth_0 is 0 by 8 pixels"),
    "a depth behind the camera": ({"depth_1": np.full((6, 8), -0.5)}, "depth_1 has a negative depth"),
    "a K of another shape": ({"K_0": np.eye(4)}, "K_0 must be a 3x3 matrix"),
    "a K with a skew": ({"K_0": np.array([[9, 1, 4], [0, 9, 3], [0, 0, 1.0]])}, "K_0 is not a pinhole's"),
    "a K that is no pinhole": ({"K_0": np.array([[9, 0, 4], [0, 9, 3], [0, 0, 2.0]])}, "K_0 is not a pinhole's"),
    "a K without a focal length": ({"K_1": np.diag([0, 9, 1.0])}, "K_1 has the focal lengths 0 and 9"),
    "a K that is not finite": ({"K_1": np.diag([np.nan, 9, 1.0])}, "K_1 is not finite"),
    "a pose of another shape": ({"cam2world_0": np.eye(4)[:3]}, "cam2world_0 must be a 4x4 matrix"),
    "a pose that is not finite": ({"cam2world_0": pose_with((0, 3), np.inf)}, "cam2world_0 is not finite"),
    "a pose with another last row": ({"cam2world_0": pose_with((3, 0), 0.1)}, "cam2world_0 is not a pose: its last row"),
    "a pose that is scaled": ({"cam2world_0": GOOD_POSE * [1.01, 1.01, 1.01, 1]}, "cam2world_0 is not a pose: .* not a rotation"),
    "a pose that is a mirror": ({"cam2world_1": GOOD_POSE * [-1, 1, 1, 1]}, "cam2world_1 is not a pose: .* not a rotation"),
    "a camera on the moon": ({"cam2world_1": pose_with((2, 3), 4e8)}, "cam2world_1 puts the camera more than 1000 m away"),
    "colours of another size": ({"rgb_0": np.zeros((8, 6, 3), np.uint8)}, r"rgb_0 must be uint8 of the depth's size"),
    "colours in fractions": ({"rgb_0": np.zeros((6, 8, 3))}, "rgb_0 must be uint8"),
    "colours of two bytes": ({"rgb_1": np.zeros((6, 8, 3), np.uint16)}, "rgb_1 must be uint8, not uint16"),
    "ids of another size": ({"ids_0": np.ones((6, 6), int)}, "ids_0 must be whole numbers of the depth's size"),
    "ids in fractions": ({"ids_1": np.ones((6, 8))}, "ids_1 must be whole numbers"),
    "an id below zero": ({"ids_0": np.full((6, 8), -1)}, "ids_0 has the value -1: the objects are numbered 1 to 2"),
    "an id of no object": ({"ids_1": np.full((6, 8), 3)}, "ids_1 has the value 3: the objects are numbered 1 to 2"),
    "ids for one camera": ({"ids_1": None}, "ids_1 is missing: every camera has ids or none has"),
    "ids and no objects": ({"objects": np.array([]), "fixed": None}, "objects names nothing, and there are ids"),
    "objects and no ids": ({"ids_0": None, "ids_1": None}, "objects names some, and no camera has ids"),
    "ids from nowhere": ({"ids_from": np.asarray("none")}, "ids_from is none, and there are ids"),
    "ids from somebody else": ({"ids_from": np.asarray("a friend")}, "ids_from must be one of simulator, model, hand, none"),
    "a depth from somebody else": ({"depth_from": np.asarray("a friend")}, "depth_from must be one of simulator, sensor, estimated"),
    "up without a direction": ({"up": np.zeros(3)}, "up has no direction"),
    "up that is no number": ({"up": np.array([0, 0, np.nan])}, "up has no direction"),
    "up in the plane": ({"up": np.ones(2)}, "up must be 3 numbers"),
    "a source that is not JSON": ({"source": np.asarray("{")}, "source is not JSON"),
    "a source that is a list": ({"source": np.asarray("[]")}, "source is not a JSON object"),
    "a source without an end": ({"source": np.asarray(" " * (1 << 18) + "{}")}, "source is longer than 262144 characters"),
    "a truth of no object": ({"truth": np.asarray('{"objects": {"hat": {"geoms": []}}}')}, r"truth.objects\['hat'\] is not one of the objects"),
    "a truth without solids": ({"truth": truth_with({"geoms": []})}, "geoms must be a list of geoms"),
    "a truth that is no solid": ({"truth": truth_with({"geoms": [{"type": "mesh"}]})}, r"truth.objects\['cup'\].geoms\[0\]"),
    "a truth that is a maybe": ({"truth": truth_with({"geoms": [ball(0.05, (0, 0, 0))], "approximate": "a bit"})}, "approximate must be true or false"),
    "a truth of another form": ({"truth": np.asarray('{"objects": []}')}, "truth.objects must be an object"),
}  # fmt: skip


@pytest.mark.parametrize("case", REFUSED)
def test_a_views_file_that_breaks_a_rule_is_refused_and_the_refusal_names_the_array(case):  # fmt: skip
    changes, says = REFUSED[case]
    with pytest.raises(ViewsError, match=says):
        views.parse(zipped(arrays(**changes)))


def test_the_good_file_the_refusals_start_from_is_taken():
    assert views.parse(zipped(arrays())).objects == ("cup", "box")


def test_a_header_that_lies_is_refused_before_anything_is_unpacked(monkeypatch):
    good = zipped(arrays())
    unpacked = []
    monkeypatch.setattr(views, "_array", lambda *args: unpacked.append(args))
    # An array of 128 TB in 128 bytes; a header that says it is two gigabytes long itself; one cut off.
    for data, says in (
        (header("(4000000, 4000000)"), "depth_0 has 0 bytes where its header, of the shape .* needs 128000000000000"),
        (header("(-6, -8)"), "depth_0 has 0 bytes where its header"),
        (header("(6, 8)", long=2**31 - 1), "depth_0 is not an .npy array"),
        (header("(6, 8)")[:40], "depth_0 is not an .npy array"),
        (b"", "depth_0 is not an .npy array"),
        (header("(6, 8)") + bytes(6 * 8 * 8 + 1), "depth_0 has 385 bytes where its header"),
    ):  # fmt: skip
        with pytest.raises(ViewsError, match=says):
            views.parse(member(good, "depth_0.npy", data))
    assert unpacked == []


def test_an_archive_that_is_none_or_is_damaged_is_refused(monkeypatch):
    good = zipped(arrays())
    for raw, says in (
        (b"depth", "is not an .npz"),
        (good[: len(good) // 2], "is not an .npz"),
        (member(good, "notes.txt", b"hello"), "holds 'notes.txt'"),
    ):
        with pytest.raises(ViewsError, match=says):
            views.parse(raw)
    with pytest.warns(UserWarning, match="Duplicate"):
        out = io.BytesIO(good)
        with zipfile.ZipFile(out, "a") as archive:
            archive.writestr("up.npy", header("(3,)") + bytes(24))
    with pytest.raises(ViewsError, match="holds up twice"):
        views.parse(out.getvalue())
    # A changed byte of the depth: the archive's checksum is not the array's any more.
    data = arrays()["depth_1"].tobytes()
    at = good.rindex(data) + 5
    with pytest.raises(ViewsError, match="depth_1 cannot be unpacked"):
        views.parse(good[:at] + b"\xff" + good[at + 1 :])
    monkeypatch.setattr(views, "MAX_BYTES", len(good) - 1)
    with pytest.raises(ViewsError, match="bytes; at most"):
        views.parse(good)


def test_what_unpacks_to_more_than_the_limit_is_refused_by_its_headers(monkeypatch):
    camera = {"name": "a", "depth": np.zeros((400, 400)), "K": pinhole(), "cam2world": np.eye(4)}  # fmt: skip
    raw = views.pack([camera], depth_from="sensor")
    monkeypatch.setattr(views, "MAX_BYTES", 400 * 400 * 8)
    assert len(raw) < views.MAX_BYTES
    monkeypatch.setattr(views, "_array", lambda *args: pytest.fail("unpacked"))
    with pytest.raises(ViewsError, match="bytes unpacked; at most 1280000"):
        views.parse(raw)


def test_a_views_file_is_written_once_and_the_same_arrays_give_the_same_bytes(tmp_path):
    camera = {"name": "a", "depth": np.ones((6, 8)), "K": pinhole((8, 6)), "cam2world": GOOD_POSE}  # fmt: skip
    camera["ids"] = np.eye(6, 8, dtype=int)
    more = {"depth_from": "sensor", "ids_from": "hand", "objects": ["cup"], "source": {"b": 1, "a": 2}}  # fmt: skip
    first = views.save(tmp_path / "a.npz", [camera], **more)
    assert (tmp_path / "a.npz").read_bytes() == views.pack([camera], **more)
    assert views.load(tmp_path / "a.npz").sha256 == first.sha256
    # Any reader of .npz files opens it, and nothing in it is pickled.
    with np.load(tmp_path / "a.npz", allow_pickle=False) as file:
        assert file["ids_0"].tolist() == np.eye(6, 8, dtype=int).tolist()
    with pytest.raises(FileExistsError):
        views.save(tmp_path / "a.npz", [camera], **more)
    # What the reader would refuse is not written.
    camera["ids"] = 2 * camera["ids"]
    with pytest.raises(
        ViewsError, match="ids_0 has the value 2: the objects are numbered 1 to 1"
    ):
        views.save(tmp_path / "b.npz", [camera], **more)
    assert not (tmp_path / "b.npz").exists()


@pytest.fixture
def files(tmp_path) -> dict[str, str]:
    """The plain files of one recorded camera, as ``--camera``'s words."""
    from PIL import Image

    np.save(tmp_path / "d.npy", np.full((6, 8), 0.5, np.float32))
    (tmp_path / "K.txt").write_text("9 0 3.5\n0 9 2.5\n0 0 1\n")
    pose = "\n".join(", ".join(f"{v:.6f}" for v in row) for row in GOOD_POSE)
    (tmp_path / "pose.txt").write_text(pose)
    Image.fromarray(np.full((6, 8, 3), 7, np.uint8)).save(tmp_path / "rgb.png")
    ids = np.eye(6, 8, dtype=np.uint8)
    Image.fromarray(ids).save(tmp_path / "ids.png")
    np.save(tmp_path / "ids.npy", ids)
    names = {"depth": "d.npy", "K": "K.txt", "cam2world": "pose.txt", "rgb": "rgb.png", "ids": "ids.png"}  # fmt: skip
    return {key: f"{key}={tmp_path / name}" for key, name in names.items()}


def test_plain_files_of_a_recorded_camera_become_a_views_file(tmp_path, files, capsys):
    out = tmp_path / "v.npz"
    line = ["--out", str(out), "--depth-from", "sensor", "--camera", "front", *files.values()]  # fmt: skip
    line += ["--ids-from", "hand", "--objects", "cup", "--fixed", "cup", "--up", "0", "0", "3"]  # fmt: skip
    assert views.main(line) == 0
    assert capsys.readouterr().out.strip() == str(out)
    v = views.load(out)
    assert v.objects == ("cup",) and v.fixed == (True,) and v.depth_from == "sensor"
    front = v.views[0]
    assert front.name == "front" and front.depth.tolist() == np.full((6, 8), 0.5).tolist()  # fmt: skip
    assert front.K.tolist() == [[9, 0, 3.5], [0, 9, 2.5], [0, 0, 1]]
    assert np.abs(front.cam2world - GOOD_POSE).max() < 1e-5
    assert front.ids.tolist() == np.eye(6, 8, dtype=int).tolist()
    assert (front.rgb == 7).all()
    # The files are said by name and content, not by where they were.
    digest = hashlib.sha256((tmp_path / "d.npy").read_bytes()).hexdigest()
    assert v.source["files"]["front.depth"] == {"name": "d.npy", "sha256": digest}
    assert str(tmp_path) not in json.dumps(v.source)
    before = out.read_bytes()
    assert views.main(line) == 1
    assert out.read_bytes() == before


def test_the_importer_says_what_is_wrong_with_a_file_or_a_word(tmp_path, files, capsys):
    (tmp_path / "words.txt").write_text("nine zero four")
    np.save(tmp_path / "mm.npy", np.full((6, 8), 500, np.uint16))
    np.save(tmp_path / "half.npy", np.zeros((6, 8)))
    cases = (
        (4, {"depth": f"depth={tmp_path / 'mm.npy'}"}, "front's depth must be floating point metres"),
        (4, {"K": f"K={tmp_path / 'words.txt'}"}, "front's K is not a text of 3 by 3 numbers"),
        (4, {"cam2world": files["K"].replace("K=", "cam2world=")}, "front's cam2world is not a text of 4 by 4"),
        (4, {"rgb": files["ids"].replace("ids=", "rgb=")}, "front's rgb is a L image of 8 by 6: RGB or RGBA"),
        (4, {"rgb": files["K"].replace("K=", "rgb=")}, "front's rgb is not an image that can be read"),
        (4, {"ids": files["rgb"].replace("rgb=", "ids=")}, "front's ids is a RGB image"),
        (4, {"ids": f"ids={tmp_path / 'half.npy'}"}, "front's ids must be an"),
        (1, {"depth": None}, "--camera front needs depth=<file>"),
        (1, {"depth": f"depth={tmp_path / 'none.npy'}"}, "none.npy"),
        (1, {"rgb": "colour=x.png"}, "'colour=x.png' is not one of depth=<file>"),
        (1, {"rgb": files["depth"]}, "is not one of depth=<file>, .*each once"),
    )  # fmt: skip
    for status, change, says in cases:
        words = [w for w in {**files, **change}.values() if w]
        line = ["--out", str(tmp_path / "v.npz"), "--depth-from", "sensor", "--camera", "front", *words]  # fmt: skip
        assert views.main([*line, "--ids-from", "hand", "--objects", "cup"]) == status
        err = capsys.readouterr().err
        assert re.search(says, err), (says, err)
        assert not (tmp_path / "v.npz").exists()
    line = ["--out", str(tmp_path / "v.npz"), "--depth-from", "sensor", "--camera", "front", *files.values()]  # fmt: skip
    assert views.main([*line, "--ids-from", "hand", "--objects", "cup", "--fixed", "hat"]) == 1  # fmt: skip
    assert "--fixed: hat is not one of the objects" in capsys.readouterr().err
    # The ids say a cup, and nobody said that the first object is one.
    assert views.main([*line, "--ids-from", "hand"]) == 4
    assert "objects names nothing" in capsys.readouterr().err


def test_ids_may_come_as_an_array_too(tmp_path, files):
    files["ids"] = f"ids={tmp_path / 'ids.npy'}"
    line = ["--out", str(tmp_path / "v.npz"), "--depth-from", "sensor", "--camera", "front", *files.values()]  # fmt: skip
    assert views.main([*line, "--ids-from", "model", "--objects", "cup"]) == 0
    v = views.load(tmp_path / "v.npz")
    assert v.views[0].ids.sum() == 6 and v.ids_from == "model"


# ---------------------------------------------------------------------------
# Rays


def somewhere(draw) -> np.ndarray:
    q = draw.normal(size=4)
    return q / np.linalg.norm(q)


@pytest.mark.parametrize("kind", ["box", "sphere", "cylinder", "capsule"])
def test_the_depth_of_a_solid_is_the_one_sphere_tracing_gives(kind):
    draw, size = np.random.default_rng(3), (64, 48)
    K = pinhole(size)
    r, c = (g.ravel() for g in np.indices((size[1], size[0])))
    asked = 0
    for _ in range(25):
        solid = {
            "type": kind,
            "pos": draw.uniform(-0.1, 0.1, 3).tolist(),
            "quat": somewhere(draw).tolist(),
            **({"size": draw.uniform(0.03, 0.25, 3).tolist()} if kind == "box" else {"radius": draw.uniform(0.02, 0.1)}),
            **({"length": draw.uniform(0.02, 0.2)} if kind in ("cylinder", "capsule") else {}),
        }  # fmt: skip
        eye = draw.normal(size=3)
        pose = looking(eye / np.linalg.norm(eye) * draw.uniform(0.4, 0.9), draw.uniform(-0.05, 0.05, 3))  # fmt: skip
        depth, hit = traced([solid], pose, K, size)
        way = rays.ways(K, pose[:3, :3], r, c)
        t = rays.first(rays.of_geoms([solid]), pose[None, :3, 3], np.zeros(len(r), int), way)[0]  # fmt: skip
        t, both = t.reshape(depth.shape), np.isfinite(t.reshape(depth.shape)) & (hit >= 0)  # fmt: skip
        # A ray that only grazes the solid may be a hit to one and a miss to the other.
        assert (np.isfinite(t) != (hit >= 0)).sum() <= 3
        assert np.abs(t[both] - depth[both]).max() < 1e-4
        asked += int(both.sum())
    assert asked > 2000


def test_a_ray_that_starts_inside_or_leaves_the_solid_behind():
    solids = [box((0.2, 0.2, 0.2), (0, 0, 0)), ball(0.1, (0, 0, 0)), round_("cylinder", 0.1, 0.2, (0, 0, 0)), round_("capsule", 0.1, 0.1, (0, 0, 0))]  # fmt: skip
    eyes = np.array([[0, 0, 0.0], [0.5, 0, 0], [0.05, 0, 0.08]])
    way = np.array([[1.0, 0, 0], [-1, 0, 0], [1, 0, 0], [0, 0, 1], [2.0, 0, 0]])
    at = np.array([0, 1, 1, 2, 0])
    for solid in solids:
        t = rays.first(rays.of_geoms([solid]), eyes, at, way)[0]
        assert t[0] == 0 and t[3] == 0 and t[4] == 0
        assert t[1] == pytest.approx(0.4) and math.isinf(t[2])


def test_the_nearest_of_several_solids_and_the_ground():
    solids = [box((0.1, 0.1, 0.1), (0, 0, 0.05)), ball(0.05, (0, 0, 0.3)), round_("cylinder", 0.02, 0.1, (1, 0, 0.05))]  # fmt: skip
    eyes, way = np.array([[0, 0, 1.0], [1, 0, 1], [0.5, 0, 1]]), np.tile([0, 0, -1.0], (3, 1))  # fmt: skip
    at = np.arange(3)
    t, which = rays.nearest(rays.of_geoms(solids), eyes, at, way)
    assert t[:2] == pytest.approx([0.65, 0.9]) and math.isinf(t[2])
    assert which.tolist() == [1, 2, -1]
    # From above the ground only, and not where the ray rises or runs along it.
    way = np.array([[0, 0, -2.0], [0, 0, 1], [1, 0, 0]])
    assert rays.ground(eyes, at, way).tolist() == [0.5, math.inf, math.inf]
    assert math.isinf(rays.ground(np.array([[0, 0, -1.0]]), np.zeros(1, int), way[1:2])[0])  # fmt: skip


@pytest.mark.parametrize("kind", ["box", "sphere", "cylinder", "capsule"])
def test_what_is_inside_a_solid_has_a_negative_distance(kind):
    draw = np.random.default_rng(5)
    solid = {"type": kind, "size": [0.1, 0.2, 0.3], "radius": 0.1, "length": 0.2, "pos": [0.02, 0, 0], "quat": somewhere(draw).tolist()}  # fmt: skip
    points = draw.uniform(-0.25, 0.25, (4000, 3))
    inside = rays.inside(rays.of_geoms([solid]), points)[0]
    assert inside.tolist() == (distance(solid, points) <= 0).tolist()
    assert 100 < inside.sum() < 3900


# ---------------------------------------------------------------------------
# The support


def on(things: dict[str, dict], height: float, lean: float) -> tuple[dict, dict]:
    """The things and a table under them, both turned about x by ``lean`` degrees and raised."""
    a = math.radians(lean) / 2
    tip = (math.cos(a), math.sin(a), 0.0, 0.0)
    turn = matrix(tip)

    def put(b):
        at = turn @ np.array(b["pos"]) + (0, 0, height)
        return {**b, "pos": at.tolist(), "quat": list(spec._mul(tip, b["quat"]))}

    return {name: put(b) for name, b in things.items()}, put(box((1.0, 1.0, 0.04), (0, 0, -0.02)))  # fmt: skip


def test_things_on_a_table_that_is_high_and_leans_are_reconstructed_on_the_ground():
    things, table = on({k: SIX[k] for k in ("Red box", "can", "on top")}, 0.9, 3.0)
    _, a = made(things, ring(3, 1.0, at=(0, 0, 0.95)), background=(FLOOR, table))
    assert a["support"]["tilt_deg"] == pytest.approx(3.0, abs=0.05)
    frame = np.array(a["scene_from_source"])
    # A point of the table's top is on the ground of the scene, and one above it is above it.
    up = matrix(on({}, 0.9, 3.0)[1]["quat"])[:, 2]
    assert (frame @ [0, 0, 0.9, 1])[2] == pytest.approx(0, abs=2e-4)
    assert (frame @ [*(np.array([0, 0, 0.9]) + 0.1 * up), 1])[2] == pytest.approx(0.1, abs=2e-4)  # fmt: skip
    for name, o in named(a).items():
        assert o["form"] == FORMS[name] and o["verdict"] == "good"
        far, yaw, size = off(o, things[name], a)
        assert far < 1 and yaw < 0.5 and size < 1
    assert named(a)["on top"]["on"] == "red_box"


def test_up_may_be_any_direction_of_the_views():
    """The same views posed in a frame whose y points up."""
    turn = np.eye(4)
    turn[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
    thing = {"box": box((0.1, 0.06, 0.08), (0.02, 0.01, 0.04), 20)}
    side = lambda camera: {**camera, "cam2world": turn @ camera["cam2world"]}  # noqa: E731
    plain, a = made(thing, ring(3))
    tipped, b = made(thing, ring(3), alter=side, up=(0, 2.0, 0))
    for one, other in zip(a["objects"][0]["sizes"]["size"], b["objects"][0]["sizes"]["size"]):  # fmt: skip
        assert one == pytest.approx(other, abs=3e-4)
    assert b["support"]["tilt_deg"] < 0.01
    with pytest.raises(ViewsError, match="the views show no support"):
        made(thing, ring(3), alter=side)


def test_the_support_is_the_plane_near_the_objects_and_not_the_larger_floor_behind_it():
    table = box((0.5, 0.5, 0.04), (0, 0, 0.68))
    things = {"box": box((0.08, 0.06, 0.1), (0.05, 0.02, 0.75), 20)}
    _, a = made(things, ring(3, 1.6, at=(0, 0, 0.75)), background=(FLOOR, table), size=(240, 180))  # fmt: skip
    assert a["scene_from_source"][2][3] == pytest.approx(-0.7, abs=2e-3)
    assert a["objects"][0]["on"] == "ground"
    # An object on a stand too small to be found still has the plane that is there.
    stand = box((0.02, 0.02, 0.7), (0.05, 0.02, 0.35))
    _, a = made(things, ring(3, 1.6, at=(0, 0, 0.75)), background=(FLOOR, stand), size=(240, 180))  # fmt: skip
    assert a["scene_from_source"][2][3] == pytest.approx(0, abs=2e-3)
    assert a["objects"][0]["hovers"]


def test_views_without_a_support_are_refused():
    wall = {"type": "plane", "pos": [0, 0.3, 0], "normal": [0, -1, 0]}
    slope = {"type": "plane", "pos": [0, 0, 0], "normal": [0, -math.sin(0.3), math.cos(0.3)]}  # fmt: skip
    thing = {"box": box((0.1, 0.1, 0.1), (0, 0, 0.05))}
    front = [looking((0, -0.8, 0.3), (0, 0, 0.1))]
    for background in ((wall,), (slope,)):
        with pytest.raises(ViewsError, match="the views show no support: the most level plane"):  # fmt: skip
            made(thing, front, background=background)
    # Nothing outside the object is read at all.
    with pytest.raises(ViewsError, match="outside the objects nothing is read"):
        made(thing, front, background=({"type": "plane", "pos": [0, 0, -50], "normal": [0, 0, 1.0]},))  # fmt: skip
    # A ledge is level, and too narrow to be what things stand on.
    ledge = box((2.0, 0.03, 0.004), (0, 0.3, 0.2))
    above = [looking((0, 0.1, 1.0), (0, 0.2, 0.1))]
    with pytest.raises(ViewsError, match=r"holds 100.0% .* spread by 0.00\d.*leans \d\.\d degrees"):  # fmt: skip
        made(thing, above, background=(ledge,))


# ---------------------------------------------------------------------------
# One solid


ONE = {
    "box": box((0.1, 0.06, 0.08), (0.02, -0.01, 0.04), 33),
    "sphere": ball(0.04, (-0.01, 0.02, 0.04)),
    "standing cylinder": round_("cylinder", 0.035, 0.12, (0.01, 0.0, 0.06)),
    "lying cylinder": round_("cylinder", 0.03, 0.11, (0.0, 0.01, 0.03), lying(65)),
    "standing capsule": round_("capsule", 0.03, 0.06, (0.0, -0.02, 0.06)),
    "lying capsule": round_("capsule", 0.025, 0.08, (0.01, 0.01, 0.025), lying(-20)),
}


@pytest.mark.parametrize("form", ONE)
def test_each_shape_is_found_from_three_views(form):
    _, a = made({"thing": ONE[form]}, ring(3))
    (o,) = a["objects"]
    assert o["form"] == form and o["verdict"] == "good"
    far, yaw, size = off(o, ONE[form], a)
    assert far < 1 and yaw < 0.5 and size < 1
    assert o["open"] == [] and o["on"] == "ground" and not o["fixed"]
    assert o["runner_up"]["form"] != form
    assert o["misfit"] < 5e-4 and a["check"]["agree"] > 0.99
    assert a["overlaps"] == [] and a["left_out"] == []


@pytest.mark.parametrize("form", ONE)
def test_each_shape_is_found_from_one_view_that_sees_its_top(form):
    _, a = made({"thing": ONE[form]}, ring(1, elevation=40, first=10))
    (o,) = a["objects"]
    assert o["form"] == form and o["verdict"] == "good"
    far, yaw, size = off(o, ONE[form], a)
    assert far < 5 and yaw < 1 and size < 5


def test_a_can_that_lies_is_found_when_most_turns_look_wrong_at_first():
    """The three turns that look best are all across this one's axis: the search has to begin with others too."""
    can = round_("cylinder", 0.0473, 0.1018, (0.034, -0.135, 0.0473), lying(77.3))
    camera = [looking((0.82, -0.2, 0.75), (0, 0, 0.04))]
    _, a = made({"can": can}, camera, size=(240, 180), noise=0.002, masks=False)
    (o,) = a["objects"]
    assert o["form"] == "lying cylinder" and o["verdict"] == "good"
    assert off(o, can, a)[2] < 5


@pytest.mark.parametrize("form", ONE)
def test_noise_and_missing_readings_leave_every_shape_what_it_is(form):
    _, a = made({"thing": ONE[form]}, ring(3), noise=0.003, missing=0.3)
    (o,) = a["objects"]
    assert o["form"] == form and o["verdict"] == "good"
    far, yaw, size = off(o, ONE[form], a)
    assert far < 3 and yaw < 1 and size < 3


def test_a_view_of_one_face_says_nothing_of_the_depth_and_the_account_says_so():
    """The camera stands low before the box: its front fills the view, its top and its sides do not show."""
    thing = {"box": box((0.05, 0.09, 0.08), (0, 0, 0.04))}
    wall = {"type": "plane", "pos": [-0.6, 0, 0], "normal": [1.0, 0, 0]}
    front = looking((0.7, 0, 0.03), (0, 0, 0.03))
    spec_, a = made(thing, [front], background=(FLOOR, wall))
    (o,) = a["objects"]
    x, y, z = o["sizes"]["size"]
    # As deep as it is wide, and its back is a side nothing denies.
    assert o["assumed"]["size_x"] == "as wide" and x == pytest.approx(y, abs=1e-4)
    assert y == pytest.approx(0.09, abs=3e-3) and z == pytest.approx(0.08, abs=3e-3)
    assert o["open"] == ["-x"]
    # The face that is seen stays where it is.
    frame = np.array(a["scene_from_source"])
    assert o["pos"][0] + x / 2 == pytest.approx((frame @ [0.025, 0, 0.04, 1])[0], abs=1e-3)  # fmt: skip
    assert o["verdict"] == "good"
    _, a = made(thing, [front, *ring(2)], background=(FLOOR, wall))
    (o,) = a["objects"]
    assert o["open"] == [] and set(o["assumed"]) == {"density", "friction"}
    assert off(o, thing["box"], a)[2] < 1


def test_an_assumed_depth_goes_no_further_than_the_views_allow():
    """A second camera looks past the box from the side, and nobody marked the box in its image: what it reads
    there leaves no room for as much depth as width."""
    thing = {"box": box((0.03, 0.12, 0.05), (0, 0, 0.025))}
    wall = {"type": "plane", "pos": [0, -0.6, 0], "normal": [0, 1.0, 0]}
    front, side = looking((0.7, 0, 0.02), (0, 0, 0.02)), looking((0, 0.7, 0.03), (-0.03, 0, 0.03))  # fmt: skip
    _, a = made(thing, [front])
    assert a["objects"][0]["assumed"]["size_x"] == "as wide"

    def unmarked(camera):
        return {**camera, "ids": 0 * camera["ids"]} if camera["name"] == "cam1" else camera  # fmt: skip

    _, a = made(thing, [front, side], alter=unmarked, background=(FLOOR, wall))
    (o,) = a["objects"]
    assert o["assumed"]["size_x"] == "as deep as there is room for" and o["open"] == []
    assert 0.029 < o["sizes"]["size"][0] < 0.045


def test_an_assumed_depth_stops_at_the_thing_that_stands_behind():
    """From the front alone, a low box before a wide one: the wide one shows beside it that it is on the ground,
    and the low one is not made so deep that it stands in it."""
    things = {"low": box((0.03, 0.12, 0.05), (0, 0, 0.025)), "wide": box((0.05, 0.3, 0.2), (-0.09, 0, 0.1))}  # fmt: skip
    _, a = made(things, [looking((0.7, 0, 0.02), (0, 0, 0.02))])
    low, wide = named(a)["low"], named(a)["wide"]
    assert low["on"] == wide["on"] == "ground" and wide["verdict"] == "good"
    assert low["assumed"]["size_x"] == "as deep as there is room for"
    assert 0.06 < low["sizes"]["size"][0] < 0.09
    assert wide["assumed"]["size_x"] == "as wide" and a["overlaps"] == []


def test_what_is_hidden_behind_another_thing_is_open_and_not_denied():
    things = {
        "front": box((0.05, 0.06, 0.06), (0.1, -0.03, 0.03)),
        "back": box((0.06, 0.12, 0.12), (0, 0, 0.06), 10),
    }
    _, a = made(things, [looking((0.7, 0, 0.15), (0, 0, 0.05))], size=(240, 180))
    back = named(a)["back"]
    assert back["verdict"] == "good" and back["yaw_deg"] == pytest.approx(10, abs=0.5)
    # What it hides of itself is open, and its depth there no more than it is; across, all of it shows.
    x, y, z = back["sizes"]["size"]
    assert back["open"] == ["-x"] and 0.02 < x < 0.061
    assert (y, z) == pytest.approx((0.12, 0.12), abs=3e-3)
    # Hide its left half behind a tall one: it could go on there.
    things["front"] = box((0.05, 0.1, 0.2), (0.1, 0.05, 0.1))
    _, a = made(things, [looking((0.7, 0, 0.15), (0, 0, 0.05))], size=(240, 180))
    back = named(a)["back"]
    assert "+y" in back["open"] or "-y" in back["open"]
    assert back["sizes"]["size"][1] < 0.12


def test_a_thing_that_hovers_stays_where_it_was_seen_and_is_fixed():
    thing = {"box": box((0.08, 0.06, 0.05), (0, 0, 0.1), 30)}
    scene, a = made(thing, ring(3, elevation=20))
    (o,) = a["objects"]
    assert o["hovers"] and o["fixed"] and o["on"] is None and o["verdict"] == "good"
    far, yaw, size = off(o, thing["box"], a)
    assert far < 3 and yaw < 1 and size < 3
    assert scene["bodies"][0]["fixed"] is True
    # One that stands is free, and one a few millimetres up stands: a mask often misses its foot.
    low = {"box": box((0.08, 0.06, 0.05), (0, 0, 0.031), 30)}
    scene, a = made(low, ring(3, elevation=20))
    assert not a["objects"][0]["hovers"] and scene["bodies"][0]["fixed"] is False
    assert scene["bodies"][0]["pos"][2] == a["objects"][0]["sizes"]["size"][2] / 2


@pytest.mark.parametrize("lean", [12, 25, 40])
def test_a_box_that_leans_is_kept_and_reported_poor(lean):
    a = math.radians(lean)
    height = (0.1 * math.sin(a) + 0.08 * math.cos(a)) / 2
    thing = {**box((0.1, 0.06, 0.08), (0, 0, height)), "quat": [math.cos(a / 2), 0, math.sin(a / 2), 0]}  # fmt: skip
    _, account = made({"box": thing}, ring(3))
    (o,) = account["objects"]
    assert o["verdict"] == "poor" and o["misfit"] > 1e-3


# ---------------------------------------------------------------------------
# Several


def test_six_things_are_reconstructed_with_what_stands_on_what(six):
    text, a = six
    assert [o["object"] for o in a["objects"]] == list(SIX)
    for name, o in named(a).items():
        far, yaw, size = off(o, SIX[name], a)
        assert o["form"] == FORMS[name] and o["verdict"] == "good"
        assert far < 1 and yaw < 1 and size < 1
        assert o["on"] == ("red_box" if name == "on top" else "ground")
    assert a["check"]["agree"] > 0.99 and a["overlaps"] == []
    bodies = {b["name"]: b for b in json.loads(text)["bodies"]}
    # The box on top starts exactly where the one under it ends, whatever was rounded.
    under, top = bodies["red_box"], bodies["on_top"]
    height = [b["geoms"][0]["size"][2] for b in (under, top)]
    assert top["pos"][2] == pytest.approx(height[0] + height[1] / 2, abs=1e-9)


def test_the_scene_has_its_middle_at_the_origin_and_room_around_it(six):
    text, a = six
    scene = json.loads(text)
    solids = rays.together([rays.of_geoms(b["geoms"], b["pos"], b["quat"]) for b in scene["bodies"]])  # fmt: skip
    reach = solids.bound()[:, None]
    middle = ((solids.pos - reach).min(0) + (solids.pos + reach).max(0)) / 2
    assert np.abs(middle[:2]).max() < 1e-3
    assert np.array(a["scene_from_source"])[:3, :3] == pytest.approx(np.eye(3), abs=1e-3)  # fmt: skip
    assert scene["world"]["size"] == [2.0, 2.0, 1.0]
    wide = {"far": box((0.1, 0.1, 0.1), (0.9, 0, 0.05)), "near": box((0.1, 0.1, 0.1), (-0.9, 0, 0.05))}  # fmt: skip
    scene, _ = made(wide, ring(3, 2.8), size=(240, 180))
    assert scene["world"]["size"][0] >= 2.9


def test_two_boxes_that_touch_are_two_bodies_that_do_not_overlap():
    things = {
        "a": box((0.08, 0.08, 0.08), (-0.04, 0, 0.04)),
        "b": box((0.08, 0.06, 0.1), (0.04, 0, 0.05)),
    }
    for noise in (0.0, 0.003):
        scene, a = made(things, ring(3), noise=noise)
        assert a["overlaps"] == []
        for name, o in named(a).items():
            far, yaw, size = off(o, things[name], a)
            assert o["form"] == "box" and far < 2 and yaw < 1 and size < 2
            assert np.linalg.norm(o["moved_apart"]) < 2e-3
        solids = rays.together([rays.of_geoms(b["geoms"], b["pos"], b["quat"]) for b in scene["bodies"]])  # fmt: skip
        deep, _ = overlap.depths(solids.take([0]), solids.take([1]))
        assert deep[0] <= 1e-6


def body(name: str, form: str, at, size, hovers=False, **more) -> reconstruct.Body:
    """A body as the fit leaves one, without any views."""
    kind = next(f for f in fit.FORMS if f.label == form)
    p = np.array([*at[:2], math.radians(more.pop("yaw", 0)), *size, at[2]], dtype=float)
    group = sight.Group(name, np.zeros(0, int), (), (), np.zeros((0, 3)))
    found = fit.Fit(kind, p, 0.0)
    return reconstruct.Body(name, group, found, found, found, hovers=hovers, **more)


def test_bodies_that_overlap_are_parted_by_the_shortest_way_and_no_further_than_allowed():  # fmt: skip
    cube = (0.1, 0.1, 0.1)
    a, b = body("a", "box", (0, 0, 0), cube), body("b", "box", (0.096, 0.02, 0), cube)
    assert reconstruct._part([a, b]) == []
    # Half each, along x.
    assert a.apart == pytest.approx([-0.002, 0], abs=1e-4)
    assert b.apart == pytest.approx([0.002, 0], abs=1e-4)
    assert a.fit.p[:2] == pytest.approx(a.apart) and b.fit.p[:2] - a.fit.p[:2] == pytest.approx([0.1, 0.02], abs=2e-4)  # fmt: skip
    # Three centimetres are more than either may be moved: the overlap stays, and is said.
    a, b = body("a", "box", (0, 0, 0), cube), body("b", "box", (0.07, 0, 0), cube)
    assert reconstruct._part([a, b]) == [{"bodies": ["a", "b"], "depth": pytest.approx(0.03, abs=1e-4)}]  # fmt: skip
    assert a.apart.tolist() == b.apart.tolist() == [0, 0]
    # What hovers was seen where it is, and the other one makes all of the way.
    a, b = body("a", "box", (0, 0, 0), cube, hovers=True), body("b", "box", (0.096, 0, 0), cube)  # fmt: skip
    assert reconstruct._part([a, b]) == []
    assert a.apart.tolist() == [0, 0] and b.apart[0] == pytest.approx(0.004, abs=1e-4)
    # One on the other overlaps nothing.
    a, b = body("a", "box", (0, 0, 0), cube), body("b", "box", (0, 0, 0.1), cube)
    assert reconstruct._part([a, b]) == [] and a.apart.tolist() == [0, 0]


def test_every_tidied_body_is_one_the_spec_takes():
    """A lying solid's lowest line is on the ground, and a rounded turn must not take its end under it."""
    draw = np.random.default_rng(1)
    material = {"density": 1000.0, "friction": 1.0}
    for i in range(300):
        form = fit.FORMS[i % len(fit.FORMS)]
        a, b, c = draw.uniform(0.004, 0.2, 3)
        if form.type == "capsule":
            b, c = 2 * a + b, 2 * a + c
        one = body("a", form.label, (*draw.uniform(-0.2, 0.2, 2), 0), (a, b, c), yaw=draw.uniform(-90, 90))  # fmt: skip
        reconstruct._tidy(one)
        written = reconstruct._spec_body(one, None, material)
        scene = {"version": 1, "name": "a", "world": {"size": [3.0, 3.0, 3.0]}, "bodies": [written]}  # fmt: skip
        assert spec.validate(scene).bodies[0]["name"] == "a"


def test_the_same_solid_is_always_described_by_the_same_numbers():
    draw = np.random.default_rng(2)
    points = draw.uniform(-0.2, 0.2, (3000, 3))
    for form in fit.FORMS:
        for _ in range(20):
            p = np.array([0.01, 0.02, draw.uniform(-7, 7), *draw.uniform(0.02, 0.15, 3), 0.0])  # fmt: skip
            q = fit.plain(form, p)
            one, other = (rays.inside(fit.solids(form, v[None]), points)[0] for v in (p, q))  # fmt: skip
            assert one.tolist() == other.tolist() and one.any()
            if "yaw" in form.free:
                assert abs(math.degrees(q[fit.YAW])) <= (90 if form.lying else 45) + 1e-9  # fmt: skip


def test_a_thing_on_another_is_put_on_its_top_after_that_one_was_rounded():
    under = body("a", "box", (0, 0, 0), (0.1, 0.1, 0.08004))
    top = body("b", "box", (0, 0, 0.08004), (0.05, 0.05, 0.03), under=under)
    for b in (under, top):
        reconstruct._tidy(b)
    assert under.top == 0.08 and top.fit.p[fit.BASE] == 0.08
    assert top.on == "a" and under.on == "ground"


# ---------------------------------------------------------------------------
# Which pixels are one thing


#: Two cameras that look the same way from one side, so that what stands at the edge is cut in both.
SIDE_BY_SIDE = [looking((x, -0.9, 0.6), (x, 0, 0.0)) for x in (-0.05, 0.05)]


def test_without_ids_three_objects_are_found_and_the_room_is_left_out_with_reasons():
    things = {name: SIX[name] for name in ("Red box", "tall box", "can")}
    wall = box((3.0, 0.05, 0.8), (0, 0.55, 0.4))
    board = box((0.7, 0.04, 0.06), (0, 0.32, 0.03))
    cut = box((0.16, 0.1, 0.1), (0.535, -0.1, 0.05))
    for noise in (0.0, 0.002):
        _, a = made(things, SIDE_BY_SIDE, background=(FLOOR, wall, board, cut), masks=False, size=(240, 180), noise=noise, truth=truth_of(things))  # fmt: skip
        assert sorted(o["name"] for o in a["objects"]) == ["object_1", "object_2", "object_3"]  # fmt: skip
        assert all(o["object"] is None and o["verdict"] == "good" for o in a["objects"])
        assert all(o["views"] == ["cam0", "cam1"] for o in a["objects"])
        assert a["fidelity"]["matched_by"] == "place"
        assert a["fidelity"]["missed"] == [] == a["fidelity"]["unmatched"]
        for f in a["fidelity"]["objects"]:
            assert f["type_right"] and f["centre_error"] < 0.005
        reasons = sorted((g["reason"], g["name"]) for g in a["left_out"])
        assert reasons == [("cut", None), ("cut", None), ("large", None)]
        large = next(g for g in a["left_out"] if g["reason"] == "large")
        assert re.search("it is 0.7. m long; at most 0.5 m is taken", large["why"])
        assert large["size"][0] == pytest.approx(0.7, abs=0.02) and large["views"] == ["cam0", "cam1"]  # fmt: skip
        assert a["specks"]["groups"] >= 0


def test_a_gripper_over_an_object_is_another_thing_and_is_held():
    things = {"box": box((0.08, 0.08, 0.06), (0, 0, 0.03))}
    hand = box((0.1, 0.04, 0.05), (0, 0, 0.2))
    _, a = made(things, ring(3, elevation=20, at=(0, 0, 0.1)), background=(FLOOR, hand), masks=False, size=(240, 180))  # fmt: skip
    (o,), (left,) = a["objects"], a["left_out"]
    assert o["form"] == "box" and off(o, things["box"], a)[2] < 3
    assert left["views"] == o["views"] == ["cam0", "cam1", "cam2"]
    assert left["reason"] == "held" and "its underside is seen 17" in left["why"]
    # Asked about by name it is kept, where it is.
    _, a = made({**things, "hand": hand}, ring(3, elevation=20, at=(0, 0, 0.1)))
    assert named(a)["hand"]["hovers"] and a["left_out"] == []


def groups_of(things, cameras, **more) -> list[sight.Group]:
    return sight.found(sight.sight(views_of(things, cameras, masks=False, **more)))[0]


def test_one_thing_over_another_is_not_the_same_thing_though_their_spots_are():
    """A plate over a plate: in no view do they hang together, and each view shows both."""
    plates = {"a": box((0.1, 0.1, 0.02), (0, 0, 0.01)), "b": box((0.1, 0.1, 0.02), (0, 0, 0.12))}  # fmt: skip
    groups = groups_of(plates, ring(3, elevation=20), size=(240, 180))
    assert len(groups) == 2 and all(g.views == (0, 1, 2) for g in groups)
    assert sorted(round(float(np.median(g.cloud[:, 2])), 2) for g in groups) == [0.02, 0.13]  # fmt: skip
    # Two views of which each shows one of them only: nothing but their heights tells them apart.
    views_ = views_of(plates, ring(2, elevation=20), masks=False, size=(240, 180))
    s = sight.sight(views_)
    low = np.where((s.view == 0) == (s.point[:, 2] < 0.06), s.seen, 0)
    assert len(sight.found(replace(s, seen=low))[0]) == 2


def test_a_view_of_one_face_belongs_to_the_views_that_see_the_top():
    """The low camera sees a strip one cell wide of the spot the others see."""
    thing = {"box": box((0.1, 0.06, 0.08), (0, 0, 0.04))}
    cameras = [looking((0, -0.8, 0.03), (0, 0, 0.03)), *ring(2, elevation=50)]
    (group,) = groups_of(thing, cameras)
    assert group.views == (0, 1, 2)


def test_a_surface_seen_at_a_slant_hangs_together_in_a_coarse_image():
    thing = {"book": box((0.25, 0.25, 0.03), (0, 0, 0.015))}
    camera = [looking((-0.9, 0.0, 0.3), (0, 0, 0.0))]
    (group,) = groups_of(thing, camera, size=(80, 60))
    rows = np.unique(group.pixels // 80)
    # From one row to the next the top goes on by more than a jump.
    step = np.ptp(group.cloud[:, 0]) / (len(rows) - 1)
    assert step > sight.JUMP and np.ptp(group.cloud[:, 0]) > 0.2


def test_two_halves_of_one_thing_are_one_body_and_two_things_stay_two():
    can = {"can": SIX["can"]}
    across = [looking((x, 0.12, 0.06), (0, 0.12, 0.06)) for x in (-0.8, 0.8)]
    # From two sides, at its own height: no spot is seen by both.
    assert len(groups_of(can, across)) == 2
    _, a = made(can, across, masks=False)
    (o,) = a["objects"]
    assert o["form"] == "standing cylinder" and o["views"] == ["cam0", "cam1"]
    # Its top does not show, and a pixel is 5 mm there.
    assert off(o, can["can"], a)[2] < 4
    # A box in two pieces past a post before it, and whole in the other view.
    post = box((0.02, 0.02, 0.3), (0.3, 0, 0.15))
    thing = {"box": box((0.1, 0.2, 0.08), (0, 0, 0.04))}
    front, side = looking((0.9, 0, 0.35), (0, 0, 0.04)), looking((0.1, -0.9, 0.5), (0, 0, 0.04))  # fmt: skip
    assert len(groups_of(thing, [front], background=(FLOOR, post))) == 3
    groups = groups_of(thing, [front, side], background=(FLOOR, post))
    assert len(groups) == 2 and all(g.views == (0, 1) for g in groups)
    # Two cans as near each other as two halves of one are, each seen from its own side.
    cans = {"one": SIX["can"], "two": {**SIX["can"], "pos": [0.07, 0.12, 0.06]}}
    _, a = made(cans, across, masks=False)
    assert len(a["objects"]) == 2 and a["overlaps"] == []


def test_the_foot_of_a_thing_without_an_id_speaks_neither_for_nor_against_it():
    """Between 5 and 12 mm above the support a pixel may be either's."""
    s = sight.sight(views_of({"can": SIX["can"]}, ring(3), masks=False))
    (group,) = sight.found(s)[0]
    e = fit.evidence(s, group, 10_000)
    z = (s.eyes[e.view] + e.seen[:, None] * e.way)[:, 2]
    assert z[e.own].min() > sight.ABOVE
    assert z[~e.own].max() <= sight.LOW and (~e.own).sum() > 500
    marked = fit.evidence(s, replace(group, name="can"), 10_000)
    assert len(marked.own) > len(e.own)


def test_a_group_of_a_few_pixels_is_left_out_or_counted_as_a_speck():
    tiny = {"box": SIX["Red box"], "crumb": box((0.02, 0.02, 0.02), (0.1, 0.1, 0.01))}
    _, a = made(tiny, ring(3, 1.6))
    assert [g["name"] for g in a["left_out"]] == ["crumb"]
    assert a["left_out"][0]["reason"] == "few" and "40 are needed" in a["left_out"][0]["why"]  # fmt: skip
    # A name no pixel shows is not dropped either.
    _, a = made({"box": SIX["Red box"], "gone": box((0.02, 0.02, 0.02), (0.1, 0.1, -1))}, ring(3))  # fmt: skip
    assert [(g["name"], g["pixels"], g["views"]) for g in a["left_out"]] == [("gone", 0, [])]  # fmt: skip
    crumbs = (FLOOR, *(box((0.02, 0.02, 0.02), (0.1 * i, -0.15, 0.01)) for i in (-1, 0, 1)))  # fmt: skip
    _, a = made({"box": SIX["Red box"]}, ring(3, 4.0, first=0), background=crumbs, masks=False, size=(200, 150), fovy=20)  # fmt: skip
    assert a["specks"]["groups"] + len(a["left_out"]) >= 3 and len(a["objects"]) == 1


def grown(ids: np.ndarray, by: int) -> np.ndarray:
    """Masks that end so many pixels too far out, or (negative) too far in."""
    for _ in range(abs(by)):
        beside = [np.roll(ids, step, axis) for axis in (0, 1) for step in (1, -1)]
        if by > 0:
            ids = np.where(ids == 0, np.max(beside, axis=0), ids)
        else:
            ids = np.where(np.all([b == ids for b in beside], axis=0), ids, 0)
    return ids


@pytest.mark.parametrize("by", [-2, -1, 1, 3])
def test_masks_that_a_model_drew_a_few_pixels_off_give_the_same_scene(by):
    things = {k: SIX[k] for k in ("Red box", "tall box", "on top")}
    edge = lambda camera: {**camera, "ids": grown(camera["ids"], by)}  # noqa: E731
    _, a = made(things, ring(3, 0.9), size=(240, 180), alter=edge, ids_from="model")
    for name, o in named(a).items():
        far, yaw, size = off(o, things[name], a)
        assert o["form"] == "box" and o["verdict"] == "good"
        assert far < 3 and yaw < 1 and size < 3
    assert named(a)["on top"]["on"] == "red_box"


def test_a_piece_of_a_mask_that_hangs_apart_from_the_rest_is_not_the_objects():
    def spill(camera):
        ids = camera["ids"].copy()
        # A few pixels of the wall behind, taken for the box.
        ids[2:6, 70:76] = 1
        return {**camera, "ids": ids}

    wall = box((3.0, 0.05, 1.2), (0, 0.6, 0.6))
    thing = {"box": SIX["Red box"]}
    more = {"background": (FLOOR, wall), "alter": spill}
    _, a = made(thing, SIDE_BY_SIDE, ids_from="hand", **more)
    far, yaw, size = off(a["objects"][0], thing["box"], a)
    assert far < 3 and yaw < 1 and size < 3
    # The ids of a simulator are what they say, spill and all.
    with pytest.raises(ViewsError, match="box .*it is 0.[67]. m long; at most 0.5 m"):
        made(thing, SIDE_BY_SIDE, ids_from="simulator", **more)


def test_of_large_views_every_nth_pixel_is_taken(monkeypatch, six_views):
    monkeypatch.setattr(sight, "MAX_PIXELS", 3 * 160 * 120 // 3)
    _, a = reconstruct.reconstruct(six_views, Options())
    assert a["every_nth_pixel"] == 2
    assert {o["object"]: o["form"] for o in a["objects"]} == FORMS


# ---------------------------------------------------------------------------
# What the account says


def test_the_same_views_give_the_same_bytes(tmp_path, six_views, six):
    raw = views.pack([{"name": v.name, "depth": v.depth, "K": v.K, "cam2world": v.cam2world, "ids": v.ids} for v in six_views.views], depth_from="simulator", ids_from="simulator", objects=six_views.objects)  # fmt: skip
    (tmp_path / "v.npz").write_bytes(raw)
    for name in ("a", "b"):
        assert reconstruct.main(["--views", str(tmp_path / "v.npz"), "--out", str(tmp_path / name)]) == 0  # fmt: skip
    one, other = (tmp_path / name for name in ("a", "b"))
    for file in ("spec.json", "reconstruction.json"):
        assert (one / file).read_bytes() == (other / file).read_bytes()
    assert (one / "spec.json").read_bytes() == six[0]


def test_names_are_made_legal_and_the_map_is_kept():
    taken: set[str] = set()
    names = {}
    for name in ("Red Box!", "red-box", "RED BOX", "42", "world", "pi_floor", "カップ", "x" * 40, "x" * 41):  # fmt: skip
        names[name] = reconstruct._legal(name, taken)
        taken.add(names[name])
    assert names == {
        "Red Box!": "red_box",
        "red-box": "red_box_2",
        "RED BOX": "red_box_3",
        "42": "object_42",
        "world": "object_world",
        "pi_floor": "object_pi_floor",
        "カップ": "object",
        "x" * 40: "x" * 32,
        "x" * 41: "x" * 30 + "_2",
    }
    for name in names.values():
        assert spec._name(name, "name") == name


def test_options_say_what_the_views_cannot():
    things = {"Red box": SIX["Red box"], "can": SIX["can"]}
    scene, a = made(things, ring(3, 1.0), Options(name="shelf", fixed=("can",), density=300.0, friction=0.4, mass={"Red box": 0.25}))  # fmt: skip
    red, can = scene["bodies"]
    assert scene["name"] == "shelf"
    assert red["geoms"][0]["mass"] == 0.25 and "density" not in red["geoms"][0]
    assert can["geoms"][0]["density"] == 300 and red["geoms"][0]["friction"] == 0.4
    assert (red["fixed"], can["fixed"]) == (False, True)
    # None of it was seen, and the account says so for every body.
    assert named(a)["Red box"]["assumed"] == {"mass": 0.25, "friction": 0.4}
    assert named(a)["can"]["assumed"] == {"density": 300, "friction": 0.4}
    # The views may say themselves what is held, and a body may be asked for by its own name.
    scene, a = made(things, ring(3, 1.0), Options(mass={"red_box": 0.5}), fixed=[False, True])  # fmt: skip
    assert [b["fixed"] for b in scene["bodies"]] == [False, True]
    assert scene["bodies"][0]["geoms"][0]["mass"] == 0.5
    assert named(a)["can"]["assumed"] == {"density": 1000, "friction": 1}
    for wrong in (Options(fixed=("cup",)), Options(mass={"cup": 1.0})):
        with pytest.raises(ValueError, match="cup is not one of the objects: Red box, can, red_box"):  # fmt: skip
            made(things, ring(3, 1.0), wrong)


def test_bodies_take_the_colour_of_their_pixels():
    def paint(camera):
        rgb = np.full((*camera["ids"].shape, 3), 200, np.uint8)
        rgb[camera["ids"] == 1] = (255, 51, 0)
        # Less than half of it is in another light.
        rgb[:60][camera["ids"][:60] == 1] = (90, 20, 0)
        return {**camera, "rgb": rgb if camera["name"] != "cam1" else None}

    things = {"Red box": SIX["Red box"], "can": SIX["can"]}
    scene, _ = made(things, ring(3, 1.0), alter=paint)
    assert scene["bodies"][0]["geoms"][0]["rgba"] in ([1.0, 0.2, 0.0, 1.0], [0.353, 0.078, 0.0, 1.0])  # fmt: skip
    assert scene["bodies"][1]["geoms"][0]["rgba"] == [0.784, 0.784, 0.784, 1.0]
    scene, _ = made(things, ring(3, 1.0))
    assert scene["bodies"][0]["geoms"][0]["rgba"] == spec.validate({"version": 1, "name": "a", "world": {"size": [1, 1, 1]}, "bodies": [{"name": "a", "pos": [0, 0, 0.1], "geoms": [ball(0.1, (0, 0, 0))]}]}).bodies[0]["geoms"][0]["rgba"]  # fmt: skip


def test_views_with_nothing_to_reconstruct_are_refused_and_every_reason_is_given():
    big = {"cupboard": box((0.8, 0.6, 0.5), (0, 0, 0.25)), "crumb": box((0.01, 0.01, 0.01), (0.6, 0, 0.005))}  # fmt: skip
    with pytest.raises(ViewsError, match=r"nothing to reconstruct: cupboard \(\d+ pixels\): it is (0\.9|1\.0)\d m long.*; crumb"):  # fmt: skip
        made(big, ring(3, 2.4))
    assert made(big, ring(3, 2.4), Options(largest=1.0))[1]["objects"][0]["form"] == "box"  # fmt: skip
    with pytest.raises(ViewsError, match="nothing to reconstruct: no pixel stands above the support"):  # fmt: skip
        made({}, ring(3), masks=False)


def test_a_scene_holds_no_more_bodies_than_the_spec(monkeypatch):
    monkeypatch.setattr(spec, "MAX_BODIES", 2)
    _, a = made({k: SIX[k] for k in ("Red box", "tall box", "can")}, ring(3, 1.0))
    assert [o["object"] for o in a["objects"]] == ["Red box", "tall box"]
    assert [(g["name"], g["reason"]) for g in a["left_out"]] == [("can", "many")]


# ---------------------------------------------------------------------------
# Against the truth


def test_the_overlap_of_two_solids_is_known_where_it_can_be_worked_out():
    def iou(a, b) -> float:
        return reconstruct._iou(rays.of_geoms([a]), rays.of_geoms([b]))

    cube = box((0.1, 0.1, 0.1), (0, 0, 0))
    assert iou(cube, cube) == 1
    assert iou(cube, box((0.1, 0.1, 0.1), (0.05, 0, 0))) == pytest.approx(1 / 3, abs=0.01)  # fmt: skip
    assert iou(cube, box((0.1, 0.1, 0.1), (0.2, 0, 0))) == 0
    assert iou(cube, box((0.1, 0.1, 0.05), (0, 0, 0))) == pytest.approx(0.5, abs=0.01)
    assert iou(cube, ball(0.05, (0, 0, 0))) == pytest.approx(math.pi / 6, abs=0.01)
    assert iou(ball(0.05, (0, 0, 0)), ball(0.04, (0, 0, 0))) == pytest.approx(0.512, abs=0.01)  # fmt: skip
    assert iou(cube, box((0.1, 0.1, 0.1), (0, 0, 0), 45)) == pytest.approx(2 * (math.sqrt(2) - 1) / (4 - 2 * math.sqrt(2)), abs=0.01)  # fmt: skip
    # A can in a tin twice as wide, far from the origin and thin against the box around both.
    tall = round_("cylinder", 0.01, 0.4, (3, 2, 0.2))
    assert iou(tall, round_("cylinder", 0.02, 0.4, (3, 2, 0.2))) == pytest.approx(0.25, abs=0.01)  # fmt: skip


def test_the_fidelity_is_the_distance_from_the_truth(six):
    _, a = six
    f = a["fidelity"]
    assert f["matched_by"] == "name" and f["missed"] == [] == f["unmatched"]
    assert sorted(o["object"] for o in f["objects"]) == sorted(SIX)
    for o in f["objects"]:
        mine = named(a)[o["object"]]
        assert o["body"] == mine["name"] and o["approximate"] is False
        assert o["type_right"] and o["true_type"] == FORMS[o["object"]]
        far, yaw, size = off(mine, SIX[o["object"]], a)
        assert o["centre_error"] == pytest.approx(far / 1e3, abs=2e-5)
        assert max(map(abs, o["size_errors"].values())) == pytest.approx(size / 1e3, abs=2e-5)  # fmt: skip
        assert o["iou"] > 0.95
        round_one = o["true_type"] in ("sphere", "standing cylinder")
        assert o.get("yaw_error_deg") == (None if round_one else pytest.approx(yaw, abs=0.01))  # fmt: skip


def test_the_fidelity_of_a_wrong_scene_says_how_it_is_wrong():
    def one(geom) -> dict:
        return {"name": "a", "pos": [0.0, 0.0, 0.0], "quat": [1.0, 0, 0, 0], "geoms": [geom]}  # fmt: skip

    def against(mine: dict, *true: dict) -> dict:
        entry = {"geoms": list(true), "approximate": len(true) > 1}
        (out,) = reconstruct.fidelity([one(mine)], {"it": "a"}, {"objects": {"it": entry}}, np.eye(4))["objects"]  # fmt: skip
        return out

    cube = box((0.1, 0.06, 0.08), (0, 0, 0.04), 80)
    # The same box by other numbers: a quarter turn with its sizes exchanged, lying on another side.
    same = against(cube, box((0.06, 0.1, 0.08), (0, 0, 0.04), -10))
    assert same["yaw_error_deg"] == 0 and same["size_errors"] == {"x": 0, "y": 0, "z": 0}  # fmt: skip
    tipped = {**box((0.08, 0.06, 0.1), (0, 0, 0.04)), "quat": list(spec._mul(tuple(turned(80)), (math.sqrt(0.5), 0, math.sqrt(0.5), 0)))}  # fmt: skip
    on_side = against(cube, tipped)
    assert on_side["type_right"] and on_side["iou"] == 1
    assert on_side["yaw_error_deg"] == pytest.approx(0, abs=1e-6)
    assert on_side["size_errors"] == {"x": 0, "y": 0, "z": 0}
    off_ = against(cube, box((0.12, 0.06, 0.08), (0.03, 0.04, 0.04), 85))
    assert off_["centre_error"] == 0.05 and off_["yaw_error_deg"] == 5
    assert off_["size_errors"] == {"x": -0.02, "y": 0, "z": 0} and off_["iou"] < 0.5
    other = against(cube, round_("cylinder", 0.04, 0.08, (0, 0, 0.04)))
    assert (other["type"], other["true_type"], other["type_right"]) == ("box", "standing cylinder", False)  # fmt: skip
    assert "size_errors" not in other and 0 < other["iou"] < 1
    lean = {**cube, "quat": [math.cos(0.2), math.sin(0.2), 0, 0]}
    assert against(cube, lean)["true_type"] == "tilted box"
    several = against(cube, cube, box((0.02, 0.02, 0.02), (0, 0, 0.09)))
    assert several["true_type"] == "several solids" and several["approximate"]
    assert several["centre_error"] == 0.025


def test_things_without_a_name_are_matched_with_the_truth_by_where_they_stand():
    def thing(name, x) -> dict:
        return {"name": name, "pos": [x, 0.0, 0.05], "quat": [1.0, 0, 0, 0], "geoms": [box((0.1, 0.1, 0.1), (0, 0, 0))]}  # fmt: skip

    truth = {"objects": {n: {"geoms": [box((0.1, 0.1, 0.1), (x, 0, 0.05))], "approximate": False} for n, x in (("near", 0.05), ("far", 0.14), ("lost", 0.9))}}  # fmt: skip
    f = reconstruct.fidelity([thing("a", 0.12), thing("b", 0.0), thing("c", -0.6)], {}, truth, np.eye(4))  # fmt: skip
    # Each body once, the nearest pair first, and nothing further apart than ten centimetres.
    assert {o["object"]: o["body"] for o in f["objects"]} == {"far": "a", "near": "b"}
    assert f["missed"] == ["lost"] and f["unmatched"] == ["c"]
    assert f["matched_by"] == "place"


# ---------------------------------------------------------------------------
# A scene somebody else wrote


@pytest.fixture(scope="module")
def six_files(tmp_path_factory, six_views, six) -> dict[str, str]:
    """The views, the scene and the account of the six things, as files."""
    root = tmp_path_factory.mktemp("six")
    cameras = [{"name": v.name, "depth": v.depth, "K": v.K, "cam2world": v.cam2world, "ids": v.ids} for v in six_views.views]  # fmt: skip
    who = {"depth_from": "simulator", "ids_from": "simulator", "objects": six_views.objects}  # fmt: skip
    views.save(root / "v.npz", cameras, **who)
    views.save(root / "bare.npz", [{k: v for k, v in c.items() if k != "ids"} for c in cameras], depth_from="sensor")  # fmt: skip
    (root / "spec.json").write_bytes(six[0])
    (root / "account.json").write_text(json.dumps(six[1]))
    return {name: str(root / file) for name, file in (("views", "v.npz"), ("bare", "bare.npz"), ("spec", "spec.json"), ("frame", "account.json"))}  # fmt: skip


def scored(tmp_path, *line) -> dict:
    out = tmp_path / f"s{len(list(tmp_path.iterdir()))}"
    assert reconstruct.main(["--out", str(out), *line]) == 0
    assert [p.name for p in out.iterdir() if p.name != "reconstruction.json"] == []
    return json.loads((out / "reconstruction.json").read_text())


def test_a_right_scene_scores_well_and_a_wrong_one_says_where_it_is_wrong(tmp_path, six_files, six):  # fmt: skip
    line = ["--views", six_files["views"], "--frame", six_files["frame"]]
    good = scored(tmp_path, *line, "--spec", six_files["spec"])
    assert good["fitted"] is False
    assert {o["object"]: (o["name"], o["verdict"]) for o in good["objects"]} == {
        name: (o["name"], "good") for name, o in named(six[1]).items()
    }
    # The same numbers the reconstruction's own check has.
    for o in good["objects"]:
        mine = named(six[1])[o["object"]]
        assert {k: o[k] for k in ("explained", "overreach", "median_error")} == {k: mine[k] for k in ("explained", "overreach", "median_error")}  # fmt: skip
    assert good["check"] == six[1]["check"] and good["bodies_of_no_object"] == []
    assert good["spec"] == {"file": "spec.json", "sha256": six[1]["spec"]["sha256"]}
    # Move the can, forget the ball, and add a post nobody saw.
    wrong = json.loads(six[0])
    bodies = {b["name"]: b for b in wrong["bodies"]}
    bodies["can"]["pos"][0] += 0.03
    del bodies["ball"]
    post = {"name": "post", "pos": [0.0, 0.3, 0.1], "geoms": [{"type": "box", "size": [0.05, 0.05, 0.2]}]}  # fmt: skip
    wrong["bodies"] = [*bodies.values(), post]
    (tmp_path / "wrong.json").write_text(json.dumps(wrong))
    bad = scored(tmp_path, *line, "--spec", str(tmp_path / "wrong.json"))
    verdicts = {o["object"]: o["verdict"] for o in bad["objects"]}
    assert verdicts == {n: "poor" if n in ("can", "ball") else "good" for n in SIX}
    by = {o["object"]: o for o in bad["objects"]}
    assert by["ball"]["name"] is None and by["ball"]["explained"] < 0.2
    assert by["can"]["explained"] < 0.8 and by["can"]["overreach"] > 0.05
    (extra,) = bad["bodies_of_no_object"]
    assert extra["name"] == "post" and extra["overreach"] > 0.9 and extra["pixels"] > 20
    assert bad["check"]["agree"] < good["check"]["agree"] - 0.02
    assert bad["check"]["scene_in_front"] > 0.01 < bad["check"]["scene_behind"]


def test_a_scene_is_scored_without_ids_and_in_the_views_own_frame(tmp_path, six_files, six):  # fmt: skip
    line = ["--views", six_files["bare"], "--spec", six_files["spec"]]
    found = scored(tmp_path, *line, "--frame", six_files["frame"])
    # Each group is the body most of its pixels meet; the box on top hangs together with the one under it.
    assert {o["name"] for o in found["objects"]} >= {"tall_box", "can", "can_lying", "ball"}  # fmt: skip
    assert all(o["object"] is None for o in found["objects"])
    # Without a frame the scene is where its numbers say, some millimetres beside what was seen.
    plain = scored(tmp_path, *line)
    assert plain["scene_from_source"] == np.eye(4).tolist()
    shift = np.array(six[1]["scene_from_source"])[:2, 3]
    assert np.abs(shift).max() > 0.005
    assert plain["check"]["agree"] < found["check"]["agree"]


def test_an_articulated_asset_is_scored_with_its_joints_at_rest(tmp_path):
    from tests.test_asset_check import drawer

    asset = {"name": "chest", "pos": [0.0, 0.0, 0.0], "spec": drawer()}
    scene = {"version": 1, "name": "a", "world": {"size": [2, 2, 1]}, "bodies": [{"name": "ball", "pos": [0, 0.8, 0.05], "geoms": [{"type": "sphere", "radius": 0.05}]}], "assets": [asset]}  # fmt: skip
    parsed = spec.validate(scene)
    solids, owner, names = reconstruct._solids_of(parsed)
    assert names == ["ball", "chest"] and set(owner.tolist()) == {0, 1}
    assert len(solids) == 1 + sum(len(link["geoms"]) for link in parsed.assets[0]["spec"]["links"])  # fmt: skip
    # Its solids as the views show them, through the test's own way to a depth image.
    turn = [reconstruct.wxyz_of_matrix(m).tolist() for m in solids.mat]
    seen = [box(2 * s, p) | {"quat": q} for s, p, q in zip(solids.size, solids.pos, turn)]  # fmt: skip
    v = views_of({"ball": ball(0.05, (0, 0.8, 0.05))}, ring(3, 1.2, at=(0, 0, 0.1)), background=(FLOOR, *seen[1:]))  # fmt: skip
    out = reconstruct.score(v, parsed, np.eye(4), 0.5)
    (other,) = out["bodies_of_no_object"]
    assert other["name"] == "chest" and other["overreach"] == 0 and other["pixels"] > 500  # fmt: skip
    assert out["check"]["agree"] > 0.97


# ---------------------------------------------------------------------------
# The command


def test_the_job_writes_the_scene_and_its_account_and_never_overwrites_one(tmp_path, six_files, six, capsys):  # fmt: skip
    out = tmp_path / "out"
    line = ["--views", six_files["views"], "--out", str(out)]
    assert reconstruct.main([*line, "--name", "table", "--mass", "can=0.3", "--mass", "ball=0.1", "--fixed", "can"]) == 0  # fmt: skip
    assert capsys.readouterr().out.splitlines()[-1] == str(out / "reconstruction.json")
    a = json.loads((out / "reconstruction.json").read_text())
    text = (out / "spec.json").read_bytes()
    assert a["spec"] == {"file": "spec.json", "sha256": hashlib.sha256(text).hexdigest()}  # fmt: skip
    assert json.loads(text)["name"] == "table"
    assert a["options"] == {"name": "table", "fixed": ["can"], "density": None, "friction": None, "mass": {"can": 0.3, "ball": 0.1}, "largest": 0.5}  # fmt: skip
    assert a["constants"]["good"] == {"explained": 0.9, "overreach": 0.05, "median_error": 0.005}  # fmt: skip
    assert a["views"]["sha256"] == views.load(six_files["views"]).sha256
    assert a["views"]["cameras"] == ["cam0", "cam1", "cam2"]
    assert reconstruct.main(line) == 1
    assert "already exists" in capsys.readouterr().err
    assert (out / "spec.json").read_bytes() == text


@pytest.mark.parametrize(
    ("words", "status", "says"),
    [
        (["--mass", "can"], 1, "--mass 'can' is not <name>=<kg>"),
        (["--mass", "can=heavy"], 1, "--mass"),
        (["--mass", "can=-1"], 1, "--mass can"),
        (["--density", "0"], 1, "--density"),
        (["--friction", "nan"], 1, "--friction"),
        (["--largest", "9"], 1, "--largest"),
        (["--name", "My scene"], 1, "--name"),
        (["--fixed", "cup"], 1, "cup is not one of the objects"),
        (["--frame", "{frame}"], 1, "--frame is for a scene that is scored"),
        (["--spec", "{spec}", "--mass", "can=1"], 1, "--mass is for a reconstruction"),
        (["--spec", "{spec}", "--fixed", "can"], 1, "--fixed is for a reconstruction"),
        (["--spec", "{spec}", "--name", "a"], 1, "--name is for a reconstruction"),
        (["--spec", "{spec}", "--frame", "{spec}"], 1, "is not a reconstruction's account"),
        (["--spec", "{views}"], 4, "scenes.reconstruct"),
        (["--spec", "{nowhere}"], 1, "nowhere"),
        (["--views", "{spec}"], 4, "the views file is not an .npz"),
        (["--views", "{nowhere}"], 1, "nowhere"),
    ],
)  # fmt: skip
def test_the_job_says_what_it_does_not_take_and_writes_nothing(tmp_path, six_files, capsys, words, status, says):  # fmt: skip
    where = {**six_files, "nowhere": str(tmp_path / "nowhere")}
    line = ["--views", six_files["views"], "--out", str(tmp_path / "out"), *(w.format(**where) for w in words)]  # fmt: skip
    assert reconstruct.main(line) == status
    out = capsys.readouterr()
    assert says in out.err.splitlines()[-1] and out.out == ""
    assert not (tmp_path / "out").exists()
