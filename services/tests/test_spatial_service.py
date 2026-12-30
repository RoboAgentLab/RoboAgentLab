# Copyright 2026 RoboAgentLab contributors
# SPDX-License-Identifier: Apache-2.0
"""``--spatial`` on a simulator-shaped env server whose pictures are ray-cast: the primitives, the pose of a known
shape and the followed points against the geometry's own numbers."""

from __future__ import annotations

import argparse
import builtins
import hashlib
import math

import numpy as np
import pytest
from analytic_depth import (
    box_mesh,
    bracket,
    cylinder_mesh,
    join,
    pose,
    scene_view,
    table,
)
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from test_detections import _mask_png

from pi_embodied_services.scenes.mesh import Mesh, to_stl
from pi_embodied_services.spatial import registration
from pi_embodied_services.spatial.points import PointTracks
from pi_embodied_services.spatial.registration import Shape, register
from pi_embodied_services.spatial.service import read_shape
from pi_embodied_services.spatial.views import DepthView
from pi_embodied_services.utils.perception import (
    add_perception_arguments,
    install_perception,
    render_view,
)
from pi_embodied_services.utils.rpc import RpcFacade

EYES = {"agentview": (0.6, 0.0, 0.7), "wrist": (-0.4, 0.3, 0.6), "blind": (0, 0, 1)}
AT = (0, 0, 0.05)


class Server(RpcFacade):
    """Two calibrated cameras over a table with a bracket, and one without a calibration."""

    SERVICE_NAME = "ray-cast-env"

    def __init__(self) -> None:
        super().__init__()
        self.at = pose((0, 0, 0.01), (0, 0, 33))
        self.renders = 0
        self._rpc.update(
            {
                "env.get_env_meta": lambda: {"capabilities": {"x": 1}},
                "env.render_camera": self.render,
                "env.get_camera_meta": self.meta,
                "env.move_delta": self.move,
                "env.reset": lambda: {"ok": True},
            }
        )

    def seen(self, camera):
        things = [table(), ("bracket", bracket(), self.at, (250, 250, 250))]
        return scene_view(things, EYES[camera], AT)

    def render(self, camera_name, depth=False, **_):
        self.renders += 1
        v, self.masks = self.seen(camera_name)
        return [v.rgb, v.depth]

    def meta(self, camera_name, **_):
        if camera_name == "blind":
            raise ValueError("no calibration")
        v, _ = self.seen(camera_name)
        return {"intrinsic_K": v.K, "extrinsic_cam2world": v.T}

    def move(self, dy):
        self.at[1, 3] += dy
        return {"ok": True}


class Sam3:
    """Cuts the bracket out of the last picture."""

    def __init__(self, server) -> None:
        self.server = server

    def call(self, method, args=(), kwargs=None, *, timeout_s=None):
        png = _mask_png(self.server.masks["bracket"])
        return {"found": True, "score": 0.9, "box": [0, 0, 1, 1], "mask_png_base64": png}  # fmt: skip


def args(**more):
    parser = argparse.ArgumentParser()
    add_perception_arguments(parser, sam3=True)
    return parser.parse_args([x for k, v in more.items() for x in (f"--{k.replace('_', '-')}", str(v))])  # fmt: skip


def served(sam3=True, **more):
    server = Server()
    if sam3:
        more = {"sam3": "http://127.0.0.1:9", **more}
    p = install_perception(server, args(**more), cameras=list(EYES), view=render_view(server))  # fmt: skip
    if p is not None and sam3:
        p._sam3 = Sam3(server)
    return server, server._rpc, p


def said(rpc):
    return rpc["env.get_env_meta"]()["capabilities"]["perception"]["spatial"]


@pytest.fixture
def models(tmp_path):
    folder = tmp_path / "models"
    folder.mkdir()
    v, f = bracket()
    (folder / "bracket.stl").write_bytes(to_stl(Mesh(v.astype(np.float32), f)))
    (folder / "notes.txt").write_text("not a shape")
    np.save(folder / "cloud.npy", Shape.of_mesh(v, f).points)
    return folder


# -- the env server ----------------------------------------------------------


def test_without_the_flag_nothing_is_there():
    server, rpc, p = served(sam3=False)
    assert p is None and rpc["env.get_env_meta"]() == {"capabilities": {"x": 1}}
    assert not [m for m in rpc if "spatial" in m or "map" in m or "pose" in m]
    server, rpc, p = served()
    assert "spatial" not in rpc["env.get_env_meta"]()["capabilities"]["perception"]


def test_each_part_brings_its_primitives(models):
    every = {
        "map": {"env.update_spatial", "env.query_map", "env.map_obstacles"},
        "graph": {"env.update_spatial", "env.view_objects"},
        "pose": {"env.estimate_pose"},
        "points": {"env.update_spatial", "env.track_points"},
    }
    plain = set(Server()._rpc)
    for part, names in every.items():
        more = {"object_models": models} if part == "pose" else {}
        server, rpc, p = served(sam3=False, spatial=part, **more)
        assert set(rpc) - plain == names, part
        assert names <= server._readonly_methods
        caps = rpc["env.get_env_meta"]()["capabilities"]
        assert caps["x"] == 1 and caps["perception"]["spatial"]["parts"] == [part]
        assert not caps["perception"]["segment"]
    assert caps["perception"]["spatial"] == {"parts": ["points"], "cameras": list(EYES)}  # fmt: skip


@pytest.mark.parametrize(
    "more, what",
    [
        ({"spatial": "slam"}, "unknown part"),
        ({"spatial": ","}, "names no part"),
        ({"spatial": "graph", "map_save": "x.npz"}, "go with --spatial map"),
        ({"spatial": "pose"}, "needs --object-models"),
        ({"spatial": "map", "map_bounds": "1,2"}, "bounds are"),
        ({"spatial": "map", "map_voxel": 0}, "cell"),
    ],
)
def test_a_start_that_cannot_work_is_refused(more, what):
    with pytest.raises(ValueError, match=what):
        served(**more)


def test_a_folder_of_shapes_must_be_clear(tmp_path):
    with pytest.raises(ValueError, match="no .stl, .obj, .npy file"):
        served(spatial="pose", object_models=tmp_path)
    for n in ("a.stl", "a.obj"):
        (tmp_path / n).write_bytes(b"")
    with pytest.raises(ValueError, match="two files are named a"):
        served(spatial="pose", object_models=tmp_path)


def test_an_update_takes_in_the_detections_of_its_observation():
    server, rpc, _ = served(spatial="map,graph")
    d = rpc["env.detect"]("agentview", prompt="red bracket")["ids"][0]
    renders = server.renders
    got = rpc["env.update_spatial"]()
    assert server.renders == renders  # the frame the mask was cut from
    (view,) = got["views"]
    assert view["objects"] == {d: "red_bracket_1"} and got["map"]["views"] == 1
    assert got["map"]["labels"]["red bracket"] > 10
    where = rpc["env.query_map"]("where", label="red bracket")
    assert where["found"] and np.linalg.norm(np.array(where["places"][0]["position"])[:2]) < 0.05  # fmt: skip
    assert where["source"] == "camera"
    graph = rpc["env.view_objects"]()
    assert graph["source"] == "perceived" and graph["objects"][0]["views"] == 1
    # The robot moves: the ids die, the map and the graph stay.
    rpc["env.move_delta"](0.2)
    after = rpc["env.update_spatial"](["agentview"])
    assert after["views"][0]["events"] == [{"event": "gone", "name": "red_bracket_1"}]
    assert rpc["env.view_objects"](name="red_bracket_1")["state"] == "gone"
    with pytest.raises(ValueError, match="stale"):
        rpc["env.update_spatial"](ids=[d])
    rpc["env.reset"]()
    assert rpc["env.view_objects"]()["objects"] == []
    assert "empty" in rpc["env.query_map"]()["error"]


def test_which_detections_and_whose_pixels():
    server, rpc, p = served(spatial="map,graph")
    a = rpc["env.detect"]("agentview", prompt="bracket")["ids"][0]
    point = rpc["env.detect"]("agentview", point=[60, 80])["ids"][0]
    box = p.book.add({"camera": "agentview", "phrase": "x", "region": "box"})
    got = rpc["env.update_spatial"]()["views"][0]
    assert got["objects"] == {a: "bracket_1"} and got["unnamed_or_boxes"] == [point, box]  # fmt: skip
    # The hand's own pixels: no object, nothing in the map.
    rpc["env.reset"]()
    a = rpc["env.detect"]("agentview", prompt="hand")["ids"][0]
    said = rpc["env.update_spatial"](ignore_ids=[a])
    assert said["views"][0]["objects"] == {} and said["map"]["labels"] == {}
    assert "without_depth" not in said["views"][0]
    assert rpc["env.query_map"]("at", point=[0, 0, 0.015])["state"] != "occupied"
    # A rejected one is not taken unless it is named.
    b = rpc["env.detect"]("agentview", prompt="cup")["ids"][0]
    rpc["env.reject_detection"](b)
    assert b not in rpc["env.update_spatial"]()["views"][0]["objects"]
    assert rpc["env.update_spatial"](ids=[b])["views"][0]["objects"] == {b: "cup_1"}
    box = p.book.add({"camera": "agentview", "phrase": "x", "region": "box"})
    with pytest.raises(ValueError, match="without a mask"):
        rpc["env.update_spatial"](ids=[box])
    with pytest.raises(ValueError, match="of camera agentview"):
        rpc["env.update_spatial"](["wrist"], ids=[b])


def test_a_mask_without_depth_is_named_and_a_camera_without_a_pose_refused():
    server, rpc, p = served(spatial="map,graph")
    a = rpc["env.detect"]("agentview", prompt="bracket")["ids"][0]
    p._frames["agentview"][1][server.masks["bracket"]] = 0
    assert rpc["env.update_spatial"]()["views"][0]["without_depth"] == [a]
    before = rpc["env.query_map"]()["views"]
    with pytest.raises(ValueError, match="camera 'blind' has no intrinsics"):
        rpc["env.update_spatial"](["agentview", "blind"])
    assert rpc["env.query_map"]()["views"] == before  # nothing was taken in
    with pytest.raises(ValueError, match="unknown camera"):
        rpc["env.update_spatial"](["nowhere"])


def test_two_cameras_make_one_object_and_the_questions_pass_through():
    _, rpc, _ = served(spatial="map,graph")
    a = rpc["env.detect"]("agentview", prompt="bracket")["ids"][0]
    rpc["env.update_spatial"](["agentview"])
    b = rpc["env.detect"]("wrist", prompt="bracket")["ids"][0]
    got = rpc["env.update_spatial"](["agentview", "wrist", "agentview"])
    assert [v["camera"] for v in got["views"]] == ["agentview", "wrist"]
    assert [v["objects"] for v in got["views"]] == [{a: "bracket_1"}, {b: "bracket_1"}]
    assert rpc["env.view_objects"]()["step"] == 2  # one look, however many cameras
    q = rpc["env.query_map"]
    assert q()["occupied"] > 100 and q("unseen")["frontiers"]
    free = q("nearest_free", point=[0, 0, 0.05], size=[0.05, 0.05, 0.05])
    assert free["found"] and 0.02 < free["distance"] < 0.2
    assert not q("nearest_free", point=[0, 0, 0], size=[3, 3, 3])["found"]
    none = q("where", label="cup")
    assert not none["found"] and none["labels"] == ["bracket"]
    for bad, what in (
        ({"ask": "why"}, "ask is one of"),
        ({"ask": "at"}, "needs a point"),
        ({"ask": "where", "label": " "}, "needs a label"),
    ):
        with pytest.raises(ValueError, match=what):
            q(**bad)
    boxes = rpc["env.map_obstacles"](most=30)["obstacles"]
    assert 0 < len(boxes) <= 30 and boxes[0]["type"] == "box"


def test_a_saved_map_starts_the_next_episode(tmp_path):
    file = tmp_path / "deep" / "map.npz"
    _, rpc, _ = served(spatial="map,graph", map_save=file)
    rpc["env.detect"]("agentview", prompt="bracket")
    rpc["env.update_spatial"]()
    assert [p.name for p in file.parent.iterdir()] == ["map.npz"]
    was = rpc["env.query_map"]()
    raw = file.read_bytes()
    _, rpc, _ = served(spatial="map,graph", map_load=file, map_voxel=0.05)
    assert said(rpc)["loaded"] == hashlib.sha256(raw).hexdigest()
    assert rpc["env.query_map"]() == was and was["voxel"] == 0.02
    assert rpc["env.view_objects"]()["objects"][0]["name"] == "bracket_1"
    rpc["env.update_spatial"]()
    rpc["env.reset"]()
    assert rpc["env.query_map"]() == was and file.read_bytes() == raw
    file.write_bytes(b"x")
    with pytest.raises(ValueError, match="not a voxel map"):
        served(spatial="map", map_load=file)


# -- the pose of a known shape -----------------------------------------------


def apart(got, truth):
    turn = Rotation.from_quat(got["quat_xyzw"]).inv() * Rotation.from_matrix(truth[:3, :3])  # fmt: skip
    return np.degrees(turn.magnitude()), np.linalg.norm(got["position"] - truth[:3, 3])


@pytest.fixture
def gicp():
    return pytest.importorskip("small_gicp")


@pytest.mark.parametrize("model", ["bracket", "cloud"])
def test_the_pose_of_a_mesh_and_of_a_cloud(gicp, models, model):
    server, rpc, p = served(spatial="pose", object_models=models)
    caps = said(rpc)
    stl = hashlib.sha256((models / "bracket.stl").read_bytes()).hexdigest()
    assert (
        sorted(caps["models"]) == ["bracket", "cloud"]
        and caps["models"]["bracket"] == stl
    )
    assert caps["pose"] == "registration"
    d = rpc["env.detect"]("agentview", prompt="bracket")["ids"][0]
    got = rpc["env.estimate_pose"](d, model)
    assert got["found"] and got["source"] == "camera" and got["provider"] == "registration"  # fmt: skip
    deg, m = apart(got, server.at)
    assert deg < 2 and m < 0.003
    assert got["fit"] > 0.85 and got["clash"] < 0.05 and 0.1 < got["shown"] < 0.8
    assert np.allclose(np.array(got["matrix"])[:3, 3], got["position"], atol=1e-4)
    with pytest.raises(ValueError, match="no shape 'cup'"):
        rpc["env.estimate_pose"](d, "cup")
    box = p.book.add({"camera": "agentview", "phrase": "x", "region": "box"})
    with pytest.raises(ValueError, match="without a mask"):
        rpc["env.estimate_pose"](box, model)
    rpc["env.move_delta"](0.1)
    with pytest.raises(ValueError, match="stale"):
        rpc["env.estimate_pose"](d, model)


def seen(mesh, P, eye=(0.35, 0.35, 0.45), **more):
    v, masks = scene_view([table(), ("it", mesh, P, (9, 9, 9))], eye, (0, 0, 0), size=(240, 320), focal=300, **more)  # fmt: skip
    return v, masks["it"]


def test_poses_all_around_with_noise(gicp):
    shape = Shape.of_mesh(*bracket())
    rng = np.random.default_rng(3)
    for k in range(6):
        P = pose((*rng.uniform(-0.1, 0.1, 2), 0), (rng.choice([0, 90, 180]), 0, rng.uniform(0, 360)))  # fmt: skip
        P[2, 3] = -(bracket()[0] @ P[:3, :3].T)[:, 2].min()
        got = register(shape, *seen(bracket(), P, noise=0.001, seed=k))
        deg, m = apart(got, P)
        assert got["found"] and deg < 2 and m < 0.003, (k, got)


def test_a_symmetric_shape_is_refused_or_taken_as_one_of_several(gicp):
    for mesh, height in ((box_mesh((0.12, 0.07, 0.04)), 0.02), (cylinder_mesh(0.035, 0.11), 0.055)):  # fmt: skip
        shape, (v, mask) = Shape.of_mesh(*mesh), seen(mesh, pose((0, 0, height), (0, 0, 20)))  # fmt: skip
        no = register(shape, v, mask)
        assert not no["found"] and no["reason"] == "symmetric" and len(no["candidates"]) > 1  # fmt: skip
        yes = register(shape, v, mask, any_of_symmetric=True)
        assert yes["found"] and yes["symmetric"] > 1
        assert np.linalg.norm(np.array(yes["position"]) - [0, 0, height]) < 0.002


def mug():
    """A cup with a handle, and walls of two sides."""
    ring = [math.radians(a) for a in range(0, 360, 15)]
    wall = [
        ((0.004, 0.0107, 0.1), (0.04 * math.cos(a), 0.04 * math.sin(a), 0.05), math.degrees(a)) for a in ring
    ]  # fmt: skip
    parts = [box_mesh((0.06, 0.06, 0.004), (0, 0, 0.002))]
    for size, at, turn in wall:
        v, f = box_mesh(size)
        P = pose(at, (0, 0, turn))
        parts.append((v @ P[:3, :3].T + P[:3, 3], f))
    grip = [((0.03, 0.01, 0.01), (0.055, 0, z)) for z in (0.025, 0.075)]
    parts += [
        box_mesh(s, at) for s, at in [*grip, ((0.01, 0.01, 0.06), (0.07, 0, 0.05))]
    ]
    return join(*parts)


def test_a_mug_is_found_by_its_handle_and_refused_without_it(gicp):
    shape = Shape.of_mesh(*mug())
    found = 0
    for turn in range(0, 360, 45):
        P = pose((0, 0, 0), (0, 0, turn))
        v, mask = seen(mug(), P, noise=0.001, seed=turn)
        got = register(shape, v, mask, above=0.0)
        if got["found"]:
            found += 1
            deg, m = apart(got, P)
            assert deg < 6 and m < 0.004, (turn, deg, m, got)
        else:
            assert got["reason"] in ("ambiguous", "symmetric"), (turn, got)
    assert 3 <= found < 8


def test_a_side_that_does_not_tell_is_ambiguous(gicp):
    # From right below, only the plate's flat face shows: which way round it is cannot be seen.
    v, masks = scene_view([("it", bracket(), pose((0, 0, 0.5)), (9, 9, 9))], (0, 0, 0), (0, 0, 0.5), size=(240, 320), focal=300)  # fmt: skip
    for either in (False, True):
        got = register(Shape.of_mesh(*bracket()), v, masks["it"], any_of_symmetric=either)  # fmt: skip
        assert not got["found"] and got["reason"] == "ambiguous"


def test_another_thing_is_a_poor_fit(gicp):
    shape = Shape.of_mesh(*bracket())
    v, mask = seen(cylinder_mesh(0.035, 0.11), pose((0, 0, 0.055)))
    got = register(shape, v, mask)
    assert not got["found"] and got["reason"] == "poor_fit" and got["fit"] < 0.8
    assert register(shape, v, mask, min_fit=0.3, max_clash=1.0).get("reason") != "poor_fit"  # fmt: skip
    # A thin plate: the bracket fits only with its wall sunk into the table, which only the height tells.
    v, mask = seen(box_mesh((0.12, 0.07, 0.02)), pose((0, 0, 0.01), (0, 0, 33)))
    assert register(shape, v, mask, above=0.0)["reason"] == "poor_fit"
    # A mask that spilled onto the table far off: nothing clashes, but too much of what is seen is not the shape.
    v, mask = seen(bracket(), pose((0, 0, 0.01), (0, 0, 33)))
    other = np.flatnonzero((v.depth > 0) & ~mask)[: int(0.4 * mask.sum())]
    mask.reshape(-1)[other] = True
    got = register(shape, v, mask)
    assert got["reason"] == "poor_fit" and got["fit"] < 0.8 and got["clash"] <= 0.15, got  # fmt: skip
    few = np.zeros_like(mask)
    few[:2, :5] = True
    assert register(shape, v, few)["reason"] == "few_points"


def test_what_was_seen_lies_on_a_side_that_faces_the_camera():
    # A plate 6 mm thick seen from above: a pose that puts its underside where the top was seen explains nothing.
    mesh = box_mesh((0.2, 0.2, 0.006))
    v, mask = seen(mesh, pose((0, 0, 0.003)))
    pts = v.points(mask)[0]
    judge = registration._Judge(Shape.of_mesh(*mesh), v, mask, pts, 0.004)
    assert judge(pose((0, 0, 0.003)))[0] > 0.98 and judge(pose((0, 0, 0.009)))[0] < 0.1  # fmt: skip


def test_a_partly_hidden_object(gicp):
    P = pose((0, 0, 0.01), (0, 0, 33))
    wall = ("wall", box_mesh((0.03, 0.02, 0.2)), pose((0.05, 0.05, 0.1), (0, 0, -45)), (1, 1, 1))  # fmt: skip
    v, masks = scene_view([table(), ("it", bracket(), P, (9, 9, 9)), wall], (0.35, 0.35, 0.4), (0, 0, 0), size=(240, 320), focal=300)  # fmt: skip
    full = seen(bracket(), P, eye=(0.35, 0.35, 0.4))[1].sum()
    assert masks["it"].sum() < 0.6 * full
    got = register(Shape.of_mesh(*bracket()), v, masks["it"])
    deg, m = apart(got, P)
    assert deg < 2 and m < 0.003


def test_shapes(tmp_path, monkeypatch):
    v, f = bracket()
    out = Shape.of_mesh(v, f)
    bv, bf = box_mesh((0.1, 0.1, 0.1))
    for faces in (bf, bf[:, ::-1]):  # and a file whose triangles all face inward
        box = Shape.of_mesh(bv, faces)
        assert (np.einsum("ij,ij->i", box.points, box.normals) > 0).all()
    # An open mesh, and one whose triangles are not wound alike, have no outside to go by.
    assert Shape.of_mesh(bv, bf[:-1]).normals is None
    mixed = bf.copy()
    mixed[::2] = mixed[::2, ::-1]
    assert Shape.of_mesh(bv, mixed).normals is None
    apiece = Shape.of_mesh(bv[bf].reshape(-1, 3), np.arange(3 * len(bf)).reshape(-1, 3))
    assert apiece.normals is not None  # every triangle with vertices of its own
    # Much surface in a small shape, a stack of thin plates: still no place of it is far from the points.
    stack = join(*(box_mesh((0.2, 0.2, 0.002), (0, 0, 0.02 * k)) for k in range(8)))
    many = Shape.of_mesh(*stack)
    assert registration.SHAPE_POINTS <= len(out.points) < len(many.points)
    spots = np.random.default_rng(3).uniform((-0.1, -0.1, 0.081), (0.1, 0.1, 0.081), (500, 3))  # fmt: skip
    far = cKDTree(many.points).query(spots)[0]
    assert np.mean(far <= registration._near(many.size)) > 0.98
    for make, what in (
        (lambda: Shape.of_mesh(v * 1000, f), "must be in metres"),
        (lambda: Shape.of_mesh(v / 1000, f), "under 5 mm"),
        (lambda: Shape.of_mesh(v, f[:0]), "a mesh is"),
        (lambda: Shape.of_mesh(v * 0, f), "no surface"),
        (lambda: Shape.of_cloud(v[:10]), "at least"),
        (lambda: Shape.of_cloud(np.full((99, 3), np.nan)), "at least"),
    ):
        with pytest.raises(ValueError, match=what):
            make()
    assert len(Shape.of_cloud(np.random.default_rng(0).random((90000, 3))).points) == 60000  # fmt: skip
    big = tmp_path / "big.stl"
    big.write_bytes(b"0" * 100)
    monkeypatch.setattr("pi_embodied_services.spatial.service.SHAPE_BYTES", 10)
    with pytest.raises(ValueError, match="big.stl is over"):
        read_shape(big)


def test_without_the_libraries_the_error_says_what_to_install(monkeypatch):
    real = builtins.__import__

    def missing(name, *a, **k):
        if name in ("small_gicp", "cv2"):
            raise ImportError(name)
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", missing)
    with pytest.raises(RuntimeError, match=r"small_gicp.*\[spatial\]"):
        registration._library()
    with pytest.raises(RuntimeError, match=r"OpenCV.*\[spatial\]"):
        PointTracks()


# -- followed points ---------------------------------------------------------


@pytest.fixture
def cv():
    return pytest.importorskip("cv2")


def poster(eye, at, patch_at=(0.0, 0.0), hide=False, size=(240, 320), focal=300.0):
    """A wall z = 0 with a noise texture and a textured patch before it at ``patch_at``."""
    v, _ = scene_view([("wall", box_mesh((3, 3, 0.02)), pose((0, 0, -0.01)), (0, 0, 0))], eye, at, size=size, focal=focal)  # fmt: skip
    rng = np.random.default_rng(5)
    from scipy.ndimage import gaussian_filter, map_coordinates

    def texture(seed):
        t = gaussian_filter(np.random.default_rng(seed).random((400, 400)), 2.0)
        return (t - t.min()) / np.ptp(t) * 255

    pts, rows, cols = v.points()
    grey = 128 + 0 * rng.random(len(pts))
    u, w = pts[:, 0] * 200 + 200, pts[:, 1] * 200 + 200
    grey = 0.35 * map_coordinates(texture(1), [u, w], order=1, mode="wrap") + 80
    if not hide:
        x, y = pts[:, 0] - patch_at[0], pts[:, 1] - patch_at[1]
        on = (np.abs(x) < 0.1) & (np.abs(y) < 0.1)
        grey[on] = map_coordinates(texture(2), [x[on] * 400 + 200, y[on] * 400 + 200], order=1)  # fmt: skip
    rgb = np.zeros((*v.shape, 3), np.uint8)
    rgb[rows, cols] = np.clip(grey, 0, 255).astype(np.uint8)[:, None]
    return DepthView(v.depth, v.K, v.T, rgb, "test")


def test_points_follow_a_moving_camera_and_a_moving_thing(cv):
    a = poster((0.05, 0, 1.2), (0, 0, 0))
    t = PointTracks()
    world = np.array([[0.03, 0.02, 0], [-0.3, 0.2, 0]])
    r, c, _ = a.project(world)
    got = t.start(a, np.stack([r, c], 1))
    assert [p["name"] for p in got] == ["p1", "p2"] and len(t) == 2
    assert np.allclose([p["position"] for p in got], world, atol=0.004)
    # The camera moves by 15 cm, the patch by 4 cm.
    b = poster((0.2, 0, 1.15), (0.05, 0, 0), patch_at=(0.04, 0))
    assert t.update(b) == {"lost": [], "found_again": []}
    now = np.array([p["position"] for p in t.view()["points"]])
    assert np.linalg.norm(now[0] - [0.07, 0.02, 0]) < 0.006
    assert np.linalg.norm(now[1] - world[1]) < 0.006
    assert len(t.track("p1")) == 2 and t.view()["source"] == "camera"


def test_a_lost_point_is_said_to_be_lost_and_found_again(cv):
    eye, at = (0.05, 0, 1.2), (0, 0, 0)
    a = poster(eye, at)
    t = PointTracks()
    r, c, _ = a.project(np.array([[0.02, 0.01, 0]]))
    t.start(a, np.stack([r, c], 1))
    assert t.update(poster(eye, at, hide=True))["lost"] == ["p1"]
    p = t.view()["points"][0]
    assert p["state"] == "lost" and p["last_seen"] == 0 and np.allclose(p["position"], [0.02, 0.01, 0], atol=0.004)  # fmt: skip
    assert t.update(poster(eye, at, hide=True)) == {"lost": [], "found_again": []}
    back = t.update(poster(eye, at, patch_at=(0.3, -0.2)))
    assert back["found_again"] == ["p1"]
    p = t.view()["points"][0]
    assert p["state"] == "tracked" and np.allclose(p["position"], [0.32, -0.19, 0], atol=0.006)  # fmt: skip


def test_points_that_cannot_be_followed(cv):
    a = poster((0.05, 0, 1.2), (0, 0, 0))
    t = PointTracks()
    for px, what in (
        ([[2, 2]], "edge"),
        ([], "row, col"),
        ([[1, 2, 3]], "row, col"),
        ([[float("nan"), 3]], "row, col"),
        ([[100, 100]] * 65, "64 points at most"),
    ):
        with pytest.raises(ValueError, match=what):
            t.start(a, px)
    flat = DepthView(a.depth, a.K, a.T, np.full_like(a.rgb, 90))
    with pytest.raises(ValueError, match="nothing around it"):
        t.start(flat, [[100, 100]])
    with pytest.raises(ValueError, match="colour picture"):
        t.start(DepthView(a.depth, a.K, a.T), [[100, 100]])
    assert len(t) == 0
    t.start(a, [[100, 100]])
    with pytest.raises(ValueError, match="size changed"):
        t.update(poster((0.05, 0, 1.2), (0, 0, 0), size=(120, 160)))
    with pytest.raises(ValueError, match="no point 'p9'"):
        t.track("p9")


def test_points_of_the_env_server(cv):
    _, rpc, _ = served(spatial="points")
    with pytest.raises(ValueError, match="give points"):
        rpc["env.track_points"]()
    server, _ = Server(), None
    v, masks = server.seen("agentview")
    # A corner of the bracket: its outline against the table is texture enough.
    r, c = np.argwhere(masks["bracket"])[0]
    got = rpc["env.track_points"]([[int(r), int(c)]])
    assert got["camera"] == "agentview" and got["started"][0]["name"] == "p1"
    rpc["env.move_delta"](0.01)
    said = rpc["env.update_spatial"]()["views"][0]["points"]
    assert set(said) == {"lost", "found_again"}
    assert rpc["env.track_points"]()["step"] == 1
    assert rpc["env.track_points"](name="p1")["track"][0]["step"] == 0
    rpc["env.reset"]()
    with pytest.raises(ValueError, match="give points"):
        rpc["env.track_points"]()
