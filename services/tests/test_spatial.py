# Copyright 2026 RoboAgentLab contributors
# SPDX-License-Identifier: Apache-2.0
"""The voxel map and the object graph on views computed by ray casting, with known geometry."""

from __future__ import annotations

import json

import numpy as np
import pytest
from analytic_depth import box_mesh, join, pose, scene_view, table

from pi_embodied_services.spatial import voxels
from pi_embodied_services.spatial.objects import ObjectGraph, lift
from pi_embodied_services.spatial.options import bounds_of, parts_of
from pi_embodied_services.spatial.views import DepthView, seen_by_all, seen_by_any
from pi_embodied_services.spatial.voxels import FREE, OCCUPIED, UNKNOWN, VoxelMap
from pi_embodied_services.utils import collision

EYE, AT = (0.6, 0.0, 0.7), (0, 0, 0.05)
CUBE = box_mesh((0.1, 0.1, 0.1))
RED, BLUE = (200, 30, 30), (30, 30, 200)


def cube(name="cube", xyz=(0, 0, 0.05), rgb=RED, mesh=CUBE):
    return (name, mesh, pose(xyz), rgb)


def state(m, *p):
    return m.at(p)["state"]


# -- views -------------------------------------------------------------------


def test_a_view_is_refused_for_what_it_lacks():
    v, _ = scene_view([table()], EYE, AT)
    good = {"depth": v.depth, "intrinsic_K": v.K, "extrinsic_cam2world": v.T, "rgb": v.rgb}  # fmt: skip
    assert DepthView.of(good, "wrist").camera == "wrist"
    for key, what in (("depth", "no depth"), ("intrinsic_K", "no intrinsics"), ("extrinsic_cam2world", "no pose")):  # fmt: skip
        with pytest.raises(ValueError, match=f"camera 'wrist' has {what}"):
            DepthView.of({**good, key: None}, "wrist")
    flipped = v.T.copy()
    flipped[:3, 0] *= -1
    skew = v.K.copy()
    skew[0, 1] = 3
    for bad, what in (
        ({"depth": v.depth[None]}, "H, W"),
        ({"intrinsic_K": -v.K}, "pinhole"),
        ({"intrinsic_K": skew}, "pinhole"),
        ({"extrinsic_cam2world": flipped}, "rigid"),
        ({"extrinsic_cam2world": v.T * 2}, "rigid"),
    ):
        with pytest.raises(ValueError, match=what):
            DepthView.of({**good, **bad})
    assert DepthView.of({**good, "rgb": v.rgb[:5]}).rgb is None


def test_holes_are_no_depth_and_projection_undoes_lifting():
    v, _ = scene_view([table()], EYE, AT)
    d = v.depth.copy()
    d[0, 0], d[0, 1], d[0, 2] = np.nan, np.inf, -1
    w = DepthView.of({"depth": d, "intrinsic_K": v.K, "extrinsic_cam2world": v.T})
    assert (w.depth[0, :3] == 0).all() and np.isnan(d[0, 0])
    pts, rows, cols = v.points()
    r, c, z = v.project(pts)
    assert (r == rows).all() and (c == cols).all()
    assert np.allclose(z, v.depth[rows, cols], atol=1e-5)
    r, c, _ = v.project(np.array([[2.0, 0, 1.0], [0, 50.0, 0]]))  # behind, beside
    assert (r == -1).all() and (c == -1).all()
    with pytest.raises(ValueError, match="a mask of"):
        v.points(np.ones((2, 2), bool))


def test_the_neighbourhoods():
    d = np.full((5, 5), 2.0, np.float32)
    d[2, 2], d[0, 0] = 1.0, 0.0
    a, b = seen_by_all(d), seen_by_any(d)
    assert a[1, 1] == 0 and b[1, 1] == 1 and a[3, 3] == 1 and a[4, 0] == 2
    assert b[0, 0] == 2 and seen_by_any(np.zeros((3, 3), np.float32)).max() == 0


# -- voxels ------------------------------------------------------------------


def test_free_occupied_and_unknown():
    v, masks = scene_view([table(), cube()], EYE, AT)
    m = VoxelMap(0.02)
    said = m.integrate(v, labels=[("red cube", masks["cube"])])
    assert said["points"] == (v.depth > 0).sum() and said["outside_bounds"] == 0
    assert state(m, 0, 0, 0.095) == "occupied"  # the cube's top
    assert state(m, 0.2, 0, 0.2) == "free"  # between it and the camera
    assert state(m, 0, 0, 0.05) == "unknown"  # inside it
    assert state(m, -0.12, 0, 0.03) == "unknown"  # its shadow
    assert m.at((9, 9, 9)) == {"point": [9, 9, 9], "state": "unknown", "inside": False}
    top = m.at((0, 0, 0.095))
    assert top["label"] == "red cube" and np.abs(np.array(top["rgb"]) - RED).max() <= 2
    assert "label" not in m.at((0.25, 0.2, -0.005))
    # Every occupied voxel holds a point of a true surface: within half a diagonal of the table's top or the cube.
    c, rgb = m.cloud()
    obs = [
        {"type": "box", "position": [0, 0, -0.02], "extent": [1, 1, 0.04]},
        {"type": "box", "position": [0, 0, 0.05], "extent": [0.1, 0.1, 0.1]},
    ]
    d = np.min([np.abs(collision.point_distance(collision.parse_obstacle(o), c)) for o in obs], axis=0)  # fmt: skip
    assert d.max() <= 0.02 * np.sqrt(3) / 2 + 1e-6 and len(rgb) == len(c)
    # And no free voxel's middle lies in a body.
    free = m.centre(np.argwhere(m.states() == FREE))
    inside = np.min([collision.point_distance(collision.parse_obstacle(o), free) for o in obs], axis=0)  # fmt: skip
    assert (inside < -0.005).mean() == 0


def test_a_thing_that_leaves_is_cleared_and_one_that_comes_is_filled():
    # Its top is inside a layer of voxels, not at the border of two.
    low = table(top=-0.01)
    with_cube, masks = scene_view([low, cube()], EYE, AT)
    bare, _ = scene_view([low], EYE, AT)
    m = VoxelMap(0.02)
    for _ in range(5):
        m.integrate(with_cube, labels=[("cube", masks["cube"])])
    top = (0, 0, 0.095)
    first = m.integrate(bare)
    assert state(m, *top) == "occupied" and first["cleared"] == 0
    assert m.integrate(bare)["cleared"] > 10
    assert state(m, *top) == "free" and m.where("cube") == []
    assert "label" not in m.at(top) and "rgb" not in m.at(top)
    for _ in range(5):
        m.integrate(bare)
    assert m.integrate(with_cube)["filled"] > 10
    assert state(m, *top) == "occupied"
    # Hit once, one view through it is enough.
    n = VoxelMap(0.02)
    n.integrate(with_cube)
    n.integrate(bare)
    assert state(n, *top) == "free"


def test_a_lone_point_and_a_far_view_clear_nothing():
    bounds = ([-0.5, -0.5, 0], [0.5, 0.5, 3])
    K = np.array([[150, 0, 79.5], [0, 150, 59.5], [0, 0, 1.0]])
    wall = np.full((120, 160), 2.5, np.float32)

    def view(depth):
        return DepthView.of({"depth": depth, "intrinsic_K": K, "extrinsic_cam2world": np.eye(4)}, "a")  # fmt: skip

    m = VoxelMap(0.1, bounds, farthest=1.0)
    m.integrate(view(wall))
    # The camera sees through to a wall beyond what is trusted: free up to there, and nothing said after.
    assert state(m, 0.05, 0.05, 0.55) == "free"
    assert state(m, 0.05, 0.05, 1.55) == state(m, 0.05, 0.05, 2.5) == "unknown"
    m = VoxelMap(0.1, bounds, farthest=2.0)
    near = wall.copy()
    near[:, :] = 1.9
    # A wire at the edge of a voxel whose middle the camera sees past.
    near[59 + 5, 79 + 5] = 0.55
    m.integrate(view(near))
    assert state(m, 0.02, 0.02, 0.55) == "unknown" and state(m, 0.05, 0.05, 0.75) == "free"  # fmt: skip


def test_ignored_pixels_neither_fill_nor_clear():
    v, masks = scene_view([table(), cube()], EYE, AT)
    m = VoxelMap(0.02, ((-0.5, -0.5, -0.1), (0.5, 0.5, 0.6)))
    m.integrate(v, ignore=masks["cube"])
    assert state(m, 0, 0, 0.095) == "unknown"
    # The rays that end on the cube cleared nothing on their way.
    n = VoxelMap(0.02, ((-0.5, -0.5, -0.1), (0.5, 0.5, 0.6)))
    n.integrate(v)
    assert (m.states() == FREE).sum() < (n.states() == FREE).sum()
    with pytest.raises(ValueError, match="a mask of"):
        m.integrate(v, ignore=np.ones((3, 3), bool))
    with pytest.raises(ValueError, match="a mask of"):
        m.integrate(v, labels=[("x", np.ones((3, 3), bool))])


def test_bounds_are_kept_and_an_open_map_grows():
    v, _ = scene_view([table(), cube()], EYE, AT)
    m = VoxelMap(0.05, ((-0.2, -0.2, 0), (0.2, 0.2, 0.2)))
    assert m.shape == (8, 8, 4)
    assert m.integrate(v)["outside_bounds"] > 0 and m.shape == (8, 8, 4)
    n = VoxelMap(0.05)
    n.integrate(v)
    lo, hi = n.bounds
    was = n.states()
    at = n.origin.copy()
    far, _ = scene_view([table(size=(3, 3)), cube()], (-0.9, 0.9, 0.9), (-1, 1, 0))
    n.integrate(far)
    lo2, hi2 = n.bounds
    assert (lo2 <= lo).all() and (hi2 >= hi).all() and (lo2 < lo).any()
    o = at - n.origin
    now = n.states()[tuple(slice(a, a + s) for a, s in zip(o, was.shape))]
    assert (now[was == OCCUPIED] == OCCUPIED).mean() > 0.95


@pytest.mark.parametrize(
    "make, what",
    [
        (lambda: VoxelMap(0), "cell"),
        (lambda: VoxelMap(float("nan")), "cell"),
        (lambda: VoxelMap(0.02, farthest=0), "farthest"),
        (lambda: VoxelMap(0.02, ((0, 0, 0), (1, 1, 0))), "low corner first"),
        (lambda: VoxelMap(0.02, ((0, 0), (1, 1))), "three numbers"),
        (lambda: VoxelMap(0.002, ((0, 0, 0), (9, 9, 9))), "over the limit"),
    ],
)
def test_a_map_that_cannot_be(make, what):
    with pytest.raises(ValueError, match=what):
        make()


def test_a_view_too_large_for_the_limit_changes_nothing():
    v, _ = scene_view([table()], EYE, AT)
    m = VoxelMap(0.02, max_voxels=1000)
    with pytest.raises(ValueError, match="use a larger voxel"):
        m.integrate(v)
    assert m.views == 0 and m.shape == (0, 0, 0)


def test_a_view_without_depth_teaches_nothing():
    v, _ = scene_view([table()], EYE, AT)
    blind = DepthView(np.zeros_like(v.depth), v.K, v.T, v.rgb)
    for m in (VoxelMap(0.05), VoxelMap(0.05, ((0, 0, 0), (1, 1, 1)))):
        assert m.integrate(blind)["points"] == 0
        assert (m.states() == UNKNOWN).all()
        assert m.unseen()["share"] == 1.0
        assert m.nearest_free((0, 0, 0)) is None and m.where("x") == []
        assert m.obstacles()["obstacles"] == []


def test_labels_are_voted_and_the_first_mask_wins():
    v, masks = scene_view([table(), cube()], EYE, AT)
    m = VoxelMap(0.02)
    m.integrate(v, labels=[("  red   cube", masks["cube"]), ("thing", v.depth > 0)])
    m.integrate(v, labels=[("box", masks["cube"])])
    assert m.at((0, 0, 0.095))["label"] == "box"  # one vote each: the newer
    m.integrate(v, labels=[("box", masks["cube"])])
    m.integrate(v, labels=[("red cube", masks["cube"])])
    assert m.at((0, 0, 0.095))["label"] == "box"
    got = m.where("BOX ")
    assert len(got) == 1 and got[0]["label"] == "box"
    # The seen sides: the top and the face to the camera.
    assert np.allclose(got[0]["high"], [0.05, 0.05, 0.1], atol=0.021)
    assert m.labels == ["red cube", "thing", "box"] and "box" in m.summary()["labels"]
    with pytest.raises(ValueError, match="a label is a name"):
        m.integrate(v, labels=[(" ", masks["cube"])])


def test_two_places_of_one_label_the_larger_first():
    big = cube("big", (0, 0.2, 0.05))
    small = cube("small", (0, -0.2, 0.025), mesh=box_mesh((0.05, 0.05, 0.05)))
    v, masks = scene_view([table(), big, small], EYE, AT)
    m = VoxelMap(0.02)
    m.integrate(v, labels=[("cube", masks["small"]), ("cube", masks["big"])])
    got = m.where("cube")
    assert [round(g["position"][1], 1) for g in got] == [0.2, -0.2]
    assert len(m.where("cube", most=1)) == 1


def test_what_is_unseen():
    v, _ = scene_view([table(), cube()], EYE, AT)
    m = VoxelMap(0.02, ((-0.4, -0.4, 0.0), (0.4, 0.4, 0.4)))
    m.integrate(v)
    whole = m.unseen()
    assert whole["voxels"] == 40 * 40 * 20 and 0 < whole["share"] < 1
    assert whole["unseen"] == m.summary()["unknown"]
    behind = m.unseen(((-0.12, -0.04, 0.0), (-0.06, 0.04, 0.04)))
    front = m.unseen(((0.1, -0.05, 0.1), (0.3, 0.05, 0.2)))
    assert behind["share"] > 0.9 and front["share"] == 0 and front["frontiers"] == []
    # The largest frontier's middle is an unseen place beside a free one.
    p = whole["frontiers"][0]["look_at"]
    assert state(m, *p) == "unknown"
    sides = [np.array(p) + d for d in 0.02 * np.vstack([np.eye(3), -np.eye(3)])]
    assert "free" in [state(m, *q) for q in sides]
    sizes = [f["border_voxels"] for f in whole["frontiers"]]
    assert sizes == sorted(sizes, reverse=True)
    # A region that leaves the map is unseen where it leaves it.
    half = m.unseen(((0.1, -0.05, 0.1), (0.3, 0.05, 0.7)))
    assert half["voxels"] == 10 * 6 * 30 and half["unseen"] >= 10 * 6 * 15
    for bad in (((0, 0, 0),), ((0, 0, 0), (1, 1, 0)), ((0, 0), (1, 1))):
        with pytest.raises(ValueError):
            m.unseen(bad)


def test_the_nearest_free_place():
    v, _ = scene_view([table(), cube()], EYE, AT)
    m = VoxelMap(0.02)
    m.integrate(v)
    in_cube = (0, 0, 0.09)
    small = m.nearest_free(in_cube)
    big = m.nearest_free(in_cube, (0.1, 0.1, 0.06))
    assert state(m, *small["position"]) == "free" and small["distance"] < big["distance"]  # fmt: skip
    # The box there covers only free voxels.
    lo = np.array(big["position"]) - np.array((0.1, 0.1, 0.06)) / 2 + 1e-6
    hi = lo + np.array((0.1, 0.1, 0.06)) - 2e-6
    a, _ = m.index(lo)
    b, _ = m.index(hi)
    cut = m.states()[tuple(slice(i, j + 1) for i, j in zip(a, b))]
    assert (cut == FREE).all()
    # On the table: its bottom within two voxels of the top.
    placed = m.nearest_free((0.2, 0.2, 0.3), (0.06, 0.06, 0.06), supported=True)
    assert -0.001 <= placed["position"][2] - 0.03 <= 0.041
    assert m.nearest_free((0.2, 0.2, 0.3), (0.06, 0.06, 0.06))["position"][2] > 0.25
    # A region limits the place's middle; nothing fits a room; sizes are positive.
    part = ((0.1, 0.1, 0.0), (0.3, 0.3, 0.3))
    q = np.array(m.nearest_free(in_cube, region=part)["position"])
    assert (q >= part[0]).all() and (q <= part[1]).all()
    assert m.nearest_free(in_cube, (5, 5, 5)) is None
    with pytest.raises(ValueError, match="positive"):
        m.nearest_free(in_cube, (0, 1, 1))


def test_obstacles_cover_the_occupied_voxels_and_nothing_free():
    v, _ = scene_view([table(), cube()], EYE, AT)
    m = VoxelMap(0.02)
    m.integrate(v)
    got = m.obstacles(most=100_000)
    assert got["voxel"] == 0.02 and got["source"] == "camera" and got["frame"] == "world"  # fmt: skip
    boxes = [collision.parse_obstacle(o) for o in got["obstacles"]]
    assert all(b["fixed"] for b in boxes)
    c = m.centre(np.argwhere(np.ones(m.shape, bool)))
    inside = np.sum([collision.point_distance(b, c) < 0 for b in boxes], axis=0)
    assert (inside == (m.states() == OCCUPIED).reshape(-1)).all()  # each once
    few = m.obstacles(most=20)
    assert len(few["obstacles"]) <= 20 and few["voxel"] > 0.02
    coarse = [collision.parse_obstacle(o) for o in few["obstacles"]]
    full = m.cloud()[0]
    assert (np.min([collision.point_distance(b, full) for b in coarse], axis=0) < 0).all()  # fmt: skip
    # The thing to be grasped, a region, and unknown space as an obstacle.
    out = m.obstacles(leave_out=[((-0.06, -0.06, 0.02), (0.06, 0.06, 0.12))], most=100_000)  # fmt: skip
    left = [collision.parse_obstacle(o) for o in out["obstacles"]]
    assert min(collision.point_distance(b, [(0, 0, 0.09)])[0] for b in left) > 0
    near = m.obstacles(region=((-0.1, -0.1, 0.02), (0.1, 0.1, 0.2)), most=100_000)
    assert 0 < len(near["obstacles"]) < len(got["obstacles"])
    with pytest.raises(ValueError, match="one or more"):
        m.obstacles(most=0)
    wary = m.obstacles(unknown=True, most=100_000)
    every = [collision.parse_obstacle(o) for o in wary["obstacles"]]
    assert min(collision.point_distance(b, [(0, 0, 0.05)])[0] for b in every) < 0
    assert wary["unknown_included"] and json.dumps(wary)


def test_boxes_join_a_block_and_keep_a_gap():
    a = np.zeros((6, 5, 4), bool)
    a[1:5, 1:4, 0:3] = True
    assert voxels._boxes(a) == [((1, 1, 0), (5, 4, 3))]
    a[2, 2, 1] = False
    boxes = voxels._boxes(a)
    back = np.zeros(a.shape, int)
    for lo, hi in boxes:
        back[tuple(slice(p, q) for p, q in zip(lo, hi))] += 1
    assert (back == a).all()
    rng = np.random.default_rng(0)
    b = rng.random((7, 8, 9)) < 0.5
    back = np.zeros(b.shape, int)
    for lo, hi in voxels._boxes(b):
        back[tuple(slice(p, q) for p, q in zip(lo, hi))] += 1
    assert (back == b).all() and voxels._boxes(np.zeros((2, 2, 2), bool)) == []


def test_the_record_comes_back_the_same_and_goes_on():
    v, masks = scene_view([table(), cube()], EYE, AT)
    m = VoxelMap(0.02)
    m.integrate(v, labels=[("cube", masks["cube"])])
    raw = m.to_bytes({"note": 1})
    n, more = VoxelMap.from_bytes(raw)
    assert more == {"note": 1} and n.summary() == m.summary()
    for f in VoxelMap._FIELDS:
        assert (getattr(n, f) == getattr(m, f)).all()
    a, b = m.integrate(v), n.integrate(v)
    assert a == b and m.at((0, 0, 0.095)) == n.at((0, 0, 0.095))


def test_a_file_that_is_no_map_is_refused(tmp_path):
    import io

    v, _ = scene_view([table()], EYE, AT)
    m = VoxelMap(0.05)
    m.integrate(v)
    raw = m.to_bytes()

    def changed(**new):
        with np.load(io.BytesIO(raw)) as z:
            d = {k: z[k] for k in z.files}
        head = {**json.loads(d["head"].tobytes()), **new.pop("head", {})}
        d.update(new, head=np.frombuffer(json.dumps(head).encode(), np.uint8))
        out = io.BytesIO()
        np.savez(out, **d)
        return out.getvalue()

    VoxelMap.from_bytes(changed())
    bad = [
        b"nothing",
        raw[: len(raw) // 2],
        changed(head={"format": "other"}),
        changed(odds=np.zeros((2, 2, 2), np.float32)),
        changed(odds=m.odds.astype(np.float64)),
        changed(label=np.full(m.shape, 5, np.int16)),
        changed(seen=np.array([None, {}], dtype=object)),
    ]
    for b in bad:
        with pytest.raises(ValueError, match="not a voxel map"):
            VoxelMap.from_bytes(b)
    with pytest.raises(ValueError, match="over the limit"):
        VoxelMap.from_bytes(raw, max_voxels=10)


# -- the object graph --------------------------------------------------------


def look(graph, things, names, eye=EYE, **more):
    v, masks = scene_view([table(), *things], eye, AT, **more)
    seen = [lift(v, label, 0.8, masks[k]) for k, label in names.items()]
    return graph.observe(v, seen)


def test_an_object_seen_again_is_the_same_one():
    g = ObjectGraph()
    a = look(g, [cube()], {"cube": "red cube"})
    assert a["names"] == ["red_cube_1"] and a["events"] == [{"event": "new", "name": "red_cube_1"}]  # fmt: skip
    one = g.view()["objects"][0]
    b = look(g, [cube()], {"cube": "red cube"}, eye=(-0.1, 0.6, 0.7))
    assert b == {"step": 2, "names": ["red_cube_1"], "events": []}
    o = g.view()["objects"][0]
    # Two sides more: the box is the cube's now.
    assert np.allclose(o["position"], [0, 0, 0.05], atol=0.01)
    assert np.allclose(o["size"], 0.1, atol=0.02) and min(o["size"]) >= min(one["size"])
    assert o["views"] == 2 and o["first_seen"] == 1 and o["last_seen"] == 2 and o["in_view"]  # fmt: skip
    assert o["confidence"] == 0.8 and o["state"] == "seen"
    assert g.view()["source"] == "perceived"


def test_two_of_a_kind_keep_their_names():
    pair = [cube("a", (0, 0.2, 0.05)), cube("b", (0, -0.2, 0.05))]
    g = ObjectGraph()
    assert look(g, pair, {"a": "cube", "b": "cube"})["names"] == ["cube_1", "cube_2"]
    assert look(g, pair, {"b": "cube", "a": "cube"})["names"] == ["cube_2", "cube_1"]
    # Another label at the same place is another thing.
    assert look(g, pair, {"a": "mug"})["names"] == ["mug_1"]
    assert g.view()["types"] == {"cube": 2, "mug": 1}
    assert [o["name"] for o in g.view(["CUBE"])["objects"]] == ["cube_1", "cube_2"]
    for bad in ("cube", [1]):
        with pytest.raises(ValueError, match="list of object type names"):
            g.view(bad)


def test_moved_gone_and_found_again():
    g = ObjectGraph()
    look(g, [cube()], {"cube": "cube"})
    moved = look(g, [cube(xyz=(0, 0.25, 0.05))], {"cube": "cube"})
    assert moved["names"] == ["cube_1"]
    assert [e["event"] for e in moved["events"]] == ["moved"]
    assert moved["events"][0]["by"] == pytest.approx(0.25, abs=0.02)
    assert np.allclose(g.view()["objects"][0]["position"][1], 0.25, atol=0.02)
    gone = look(g, [], {})
    assert gone["events"] == [{"event": "gone", "name": "cube_1"}]
    assert look(g, [], {})["events"] == []  # said once
    assert g.view()["types"] == {} and g.track("cube_1")["lost"]
    back = look(g, [cube(xyz=(0, 0.25, 0.05))], {"cube": "cube"})
    assert back["names"] == ["cube_1"]
    assert back["events"] == [{"event": "found_again", "name": "cube_1"}]
    t = g.track("cube_1")
    assert t["state"] == "seen" and not t["lost"] and [p["step"] for p in t["track"]] == [1, 2, 5]  # fmt: skip
    # Gone, and then found somewhere else.
    look(g, [], {})
    other = look(g, [cube(xyz=(0, -0.2, 0.05))], {"cube": "cube"})
    assert other["names"] == ["cube_1"] and {e["event"] for e in other["events"]} == {"moved", "found_again"}  # fmt: skip


def test_no_guess_which_went_where():
    g = ObjectGraph()
    look(g, [cube("a", (0, 0.1, 0.05)), cube("b", (0, -0.1, 0.05))], {"a": "cube", "b": "cube"})  # fmt: skip
    new = look(g, [cube("c", (0, 0.3, 0.05))], {"c": "cube"})
    assert new["names"] == ["cube_3"]
    assert [e["event"] for e in new["events"]] == ["new", "gone", "gone"]
    # A thing of quite another size is not the one that left.
    h = ObjectGraph()
    look(h, [cube()], {"cube": "cube"})
    big = cube(xyz=(0, 0.25, 0.1), mesh=box_mesh((0.2, 0.2, 0.2)))
    assert look(h, [big], {"cube": "cube"})["names"] == ["cube_2"]


def test_hidden_unnamed_and_out_of_the_picture():
    g = ObjectGraph()
    look(g, [cube()], {"cube": "cube"})
    assert look(g, [cube()], {})["events"] == [] and g.track("cube_1")["state"] == "unnamed"  # fmt: skip
    assert not g.track("cube_1")["lost"]
    wall = ("wall", box_mesh((0.02, 0.4, 0.4)), pose((0.2, 0, 0.2)), BLUE)
    assert look(g, [cube(), wall], {})["events"] == []
    assert g.track("cube_1")["state"] == "hidden" and g.track("cube_1")["lost"]
    h = ObjectGraph()
    look(h, [cube()], {"cube": "cube"})
    v, _ = scene_view([table(), cube()], EYE, (0.6, 0.6, 0))
    h.observe(v, [])
    assert h.track("cube_1")["state"] == "unseen" and not h.view()["objects"][0]["in_view"]  # fmt: skip
    assert h.track("cube_1")["lost"]
    with pytest.raises(ValueError, match="no object 'mug_1'"):
        h.track("mug_1")


def test_two_cameras_at_one_moment():
    g = ObjectGraph()
    v, masks = scene_view([table(), cube()], EYE, AT)
    g.observe(v, [lift(v, "cube", None, masks["cube"])])
    w, _ = scene_view([table()], (-0.5, 0, 0.7), AT)
    said = g.observe(w, [], again=True)
    assert said == {"step": 1, "names": [], "events": []}
    o = g.view()["objects"][0]
    assert o["in_view"] and o["state"] == "seen" and o["confidence"] is None


def test_on_in_and_near():
    bowl = join(
        box_mesh((0.3, 0.3, 0.02), (0, 0, 0.01)),
        *(box_mesh((0.02, 0.3, 0.12), (s * 0.14, 0, 0.06)) for s in (1, -1)),
        *(box_mesh((0.3, 0.02, 0.12), (0, s * 0.14, 0.06)) for s in (1, -1)),
    )
    things = [
        ("tray", bowl, pose((0, 0.18, 0)), BLUE),
        cube("ball", (0, 0.18, 0.06), mesh=box_mesh((0.08, 0.08, 0.08))),
        cube("base", (0, -0.1, 0.05)),
        cube("top", (0, -0.1, 0.13), mesh=box_mesh((0.06, 0.06, 0.06))),
        cube("alone", (-0.4, -0.3, 0.05)),
    ]
    g = ObjectGraph()
    names = {"table": "table", "tray": "tray", "ball": "ball", "base": "base", "top": "top", "alone": "alone"}  # fmt: skip
    for eye in ((0.5, 0, 0.9), (-0.5, 0.1, 0.9)):
        v, masks = scene_view([table(), *things], eye, AT, size=(240, 320), focal=250)
        g.observe(v, [lift(v, n, 1, masks[k]) for k, n in names.items()])
    rel = g.view()["relations"]
    assert ["ball_1", "in", "tray_1"] in rel and ["top_1", "on", "base_1"] in rel
    assert ["base_1", "on", "table_1"] in rel and ["alone_1", "on", "table_1"] in rel
    assert ["ball_1", "on", "table_1"] not in rel  # the nearest support alone
    near = [set((a, b)) for a, k, b in rel if k == "near"]
    assert {"base_1", "tray_1"} in near and not any("alone_1" in p and "table_1" not in p for p in near)  # fmt: skip
    # One entry a pair, and none for a pair that rests on one another.
    assert len({frozenset((a, b)) for a, _, b in rel}) == len(rel)
    # Within reach of two supports, a plate and the thin tray under it: the upper one.
    pile = [
        cube("tray", (0, 0, 0.005), mesh=box_mesh((0.4, 0.4, 0.01))),
        cube("plate", (0, 0, 0.0175), mesh=box_mesh((0.25, 0.25, 0.015))),
        cube("cup", (0, 0, 0.065), mesh=box_mesh((0.08, 0.08, 0.08))),
    ]
    h = ObjectGraph()
    for order in (["tray", "plate", "cup"], ["cup", "plate", "tray"]):
        v, masks = scene_view([table(), *pile], (0.5, 0, 0.9), AT, size=(240, 320), focal=250)  # fmt: skip
        h = ObjectGraph()
        h.observe(v, [lift(v, n, 1, masks[n]) for n in order])
        held = [r for r in h.view()["relations"] if r[1] != "near"]
        assert held == [["cup_1", "on", "plate_1"], ["plate_1", "on", "tray_1"]]
    # What is gone stands on nothing any more.
    v, masks = scene_view([table(), *pile[:2]], (0.5, 0, 0.9), AT, size=(240, 320), focal=250)  # fmt: skip
    h.observe(v, [lift(v, n, 1, masks[n]) for n in ("tray", "plate")])
    assert h.track("cup_1")["state"] == "gone"
    assert h.view()["relations"] == [["plate_1", "on", "tray_1"]]
    only = g.view(["ball"])
    assert {r[0] for r in only["relations"]} == {"ball_1"}


def test_a_mask_with_too_little_depth_and_one_that_spills():
    v, masks = scene_view([table(), cube()], EYE, AT)
    few = np.zeros(v.shape, bool)
    few[60, 70:80] = True
    assert lift(v, "x", 1, few) is None
    with pytest.raises(ValueError, match="label"):
        lift(v, " ", 1, masks["cube"])
    spill = masks["cube"].copy()
    spill[5:8, 60:100] = True  # a strip far behind it
    s = lift(v, "cube", 1, spill)
    assert np.abs(s.high - [0.05, 0.05, 0.1]).max() < 0.01


def test_the_graph_record():
    g = ObjectGraph()
    look(g, [cube()], {"cube": "cube"})
    look(g, [], {})
    h = ObjectGraph.from_json(json.loads(json.dumps(g.to_json())))
    assert h.view() == g.view() and h.track("cube_1") == g.track("cube_1")
    assert look(h, [cube()], {"cube": "cube"})["names"] == ["cube_1"] and len(h) == 1
    assert look(h, [cube("b", (0, 0.3, 0.05)), cube()], {"b": "cube"})["names"] == ["cube_2"]  # fmt: skip


def test_the_arguments():
    assert parts_of(" points,map ") == ("map", "points") and parts_of("") == ()
    with pytest.raises(ValueError, match="unknown part 'slam'"):
        parts_of("map,slam")
    assert bounds_of("") is None and bounds_of("0,0,0,1,1,1") == ([0, 0, 0], [1, 1, 1])
    for bad in ("1,2", "a,b,c,d,e,f"):
        with pytest.raises(ValueError, match="bounds are"):
            bounds_of(bad)
