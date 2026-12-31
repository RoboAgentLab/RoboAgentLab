"""``infra/real2sim``: from placed things and a room to records, pictures and a scene spec."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
import real2sim_recording as made
from analytic_depth import box_mesh, pose

from pi_embodied_services.scenes import asset_spec, compile, picture, spec
from pi_embodied_services.scenes.asset_store import AssetStore
from pi_embodied_services.scenes.real2sim import (  # fmt: skip
    collide,
    record,
    render,
    rigid,
    scene,
    skin,
    stand,
    surroundings,
    track,
)
from pi_embodied_services.scenes.real2sim.capture import Gripper, Hold, Pads
from pi_embodied_services.scenes.real2sim.labels import Taken
from pi_embodied_services.scenes.real2sim.placed import Placed, Shape
from pi_embodied_services.scenes.real2sim.things import Board, Joint, Thing


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    return made.stages(tmp_path_factory.mktemp("bench"))


@pytest.fixture(scope="module")
def room(bench):
    return made.room(*bench)


@pytest.fixture
def at_once(monkeypatch):
    """No simulator: the things stand as they were put."""
    monkeypatch.setattr(stand, "settled", lambda scene, held: stand.Standing({}, {}, (0.0, 0.0)))  # fmt: skip


def texture_of(store, visual):
    from io import BytesIO

    from PIL import Image

    raw = store.get(visual["material"]["texture"], picture.PICTURE_BYTES, "a texture")
    return np.asarray(Image.open(BytesIO(raw)))


def test_a_track_says_who_had_what(bench):
    rec, _, placed, _, got = bench
    text, arrays = json.loads(json.dumps(got.text())), got.arrays()
    can = text["things"][made.TAKEN]["segments"]
    assert [s["mode"] for s in can] == ["rest", "right", "rest"]
    assert can[1]["from_s"] == pytest.approx(made.FROM_S, abs=0.03) and can[1]["to_s"] == pytest.approx(made.TO_S, abs=0.03)  # fmt: skip
    assert text["holds"]["right"] == [{"from_s": can[1]["from_s"], "to_s": can[1]["to_s"], "object": made.TAKEN, "role": "carries"}]  # fmt: skip
    assert [s["mode"] for s in text["things"][made.STAYS]["segments"]] == ["rest"]
    # The motion since the first moment brings the can where it is.
    gone = got.gone(made.TAKEN)
    for p in rec.pictures:
        assert np.allclose(gone[p.index] @ made.CAN_AT, made.can_at(p.time_s), atol=2e-3)  # fmt: skip
        assert np.allclose(got.gone(made.STAYS)[p.index], np.eye(4))
    again = track.Track.read(text, arrays)
    assert again.things == got.things and again.holds == got.holds
    assert np.array_equal(again.moves, got.moves) and set(np.unique(arrays["mode"])) == {0}  # fmt: skip


def test_a_thing_two_hands_have_goes_with_the_first():
    t = np.arange(0, 5.01, 0.1)
    places = np.array([[0.0, 0, 0, 0.12, 0]])
    pads = Pads(np.array([0, 1.0, 0]), np.array([0, 0, 1.0]), (0.02, 0.03), places)
    base = np.tile(np.eye(4), (len(t), 1, 1))
    base[:, 0, 3] = 0.1 * t
    left = Gripper("left", t, base, np.full(len(t), 0.05), None, pads)
    right = Gripper("right", t, -base + 2 * np.eye(4), np.full(len(t), 0.05), None, pads)  # fmt: skip
    hands = {"left": left, "right": right}
    way = track.Way().taken(left, 1.0, 3.0, hands).taken(right, 3.0, 4.0, hands)
    assert np.allclose(way.gone(hands, 0.5), np.eye(4))
    assert np.allclose(way.gone(hands, 3.0)[:3, 3], [0.2, 0, 0])
    assert np.allclose(way.gone(hands, 9.0)[:3, 3], [0.1, 0, 0])

    class Rec:
        pictures = []
        grippers = hands

    got = track.by_holds(Rec, {"box": way}, [Hold("left", 1.0, 3.0, "box"), Hold("right", 2.0, 4.0, "box"), Hold("right", 4.5, 4.8)])  # fmt: skip
    assert [(h.from_s, h.to_s, h.object, h.role) for h in got.holds["right"]] == [
        (2.0, 3.0, "box", track.WITH_THE_OTHER),
        (3.0, 4.0, "box", track.CARRIES),
        (4.5, 4.8, None, track.SOMETHING_ELSE),
    ]
    assert [h.role for h in got.holds["left"]] == [track.CARRIES]


def test_what_lies_in_a_drawer_goes_with_it_until_it_is_taken():
    clock, there = np.array([0.0, 9.0]), np.tile(np.eye(4), (2, 1, 1))
    hands = {n: Gripper(n, clock, there, np.full(2, 0.05), None, None) for n in ("left", "right")}  # fmt: skip
    pulled = track.Way(
        joint=Joint("slide", np.zeros(3), np.array([1.0, 0, 0]), (0.0, 0.3))
    )
    pulled = replace(pulled, grasps=(track.Grasp("left", 1.0, 4.0, np.eye(4)),))
    fork = track.Way(grasps=(track.Grasp("right", 3.0, 5.0, np.eye(4)),), within=pulled)

    class Rec:
        pictures = []
        grippers = hands

    got = track.by_holds(Rec, {"drawer": pulled, "fork": fork}, [], {"drawer": None, "fork": "drawer"})  # fmt: skip
    rows = [(s.mode, s.from_s, s.to_s, s.rides) for s in got.things["fork"]]
    assert rows == [("rest", 0, 1, None), ("left", 1, 3, "drawer"), ("right", 3, 5, None), ("rest", 5, 9, None)]  # fmt: skip
    assert got.text()["things"]["fork"]["segments"][1]["rides"] == "drawer"


def test_what_a_joint_lets_a_thing_do():
    door = Joint("hinge", np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), (-1.0, 0.0))
    first = np.array([2.0, 0, 0.3])
    half = rigid.about(door.origin, [0, 0, -0.5])
    got = track.opened(door, first, rigid.put(half, first) + [0, 0, 0.05])
    assert np.allclose(got, half)
    # No farther than its stop.
    assert rigid.angle(track.opened(door, first, np.array([1.0, -1.0, 0]))) == pytest.approx(1.0)  # fmt: skip
    drawer = Joint("slide", np.zeros(3), np.array([-1.0, 0, 0]), (0.0, 0.3))
    assert np.allclose(track.opened(drawer, first, first + [-0.2, 0.05, 0])[:3, 3], [-0.2, 0, 0])  # fmt: skip


def test_a_recording_becomes_a_scene_of_meshes(bench, room, at_once, tmp_path):
    rec, labels, placed, colliders, followed = bench
    store = AssetStore(tmp_path)
    got = scene.build(rec, labels, placed, colliders, followed, room, store, drawer=render.Cpu(), model="hub/sam-3d")  # fmt: skip
    json.dumps([got.spec, got.things, got.room, got.left_out])
    whole = spec.load(json.dumps(got.spec), store)
    assert [a["name"] for a in whole.assets] == ["room", made.TAKEN, made.STAYS]
    text = compile.to_mjcf(whole)
    _, facts = compile.read_scene(text)
    assert len(facts["assets"]) == 3
    # Nothing in it is a primitive but the ground.
    assert 'type="box"' not in text and 'type="cylinder"' not in text
    can = whole.assets[1]
    assert can["spec"]["mount"] == "standing" and can["spec"]["source"]["made"]["model"] == "hub sam-3d"  # fmt: skip
    body = can["spec"]["links"][0]
    # Its frame is upright under it, and its mass that of its volume of metal.
    corners = np.concatenate([g["points"] for g in body["geoms"]])
    assert np.allclose([corners.min(axis=0), corners.max(axis=0)], [[-0.03, -0.03, 0], [0.03, 0.03, 0.09]], atol=2e-3)  # fmt: skip
    assert body["inertial"]["mass"] == pytest.approx(np.pi * 0.03**2 * 0.09 * 7800, rel=0.05)  # fmt: skip
    assert np.allclose(np.array(can["pos"]) - got.shift[:3, 3], [0.05, 0.02, 0], atol=1e-3)  # fmt: skip
    # The board's top is where the things stand, and its underside is the ground.
    assert got.shift[2, 3] == pytest.approx(0.03, abs=1e-6)
    assert got.room["painted"].keys() >= {"board"} and got.room["painted"]["board"]["seen"] > 0.5  # fmt: skip
    # The recording's own camera is there, and sees the can where the recording did.
    camera = whole.cameras[0]
    first = rec.pictures[0]
    at = render.in_pixels(rigid.put(rigid.inverse(first.cam2world), made.CAN_AT[None, :3, 3]), first.camera.K)  # fmt: skip
    eye = rigid.motion(np.array(spec._matrix(camera["quat"])), camera["pos"]) @ np.diag([1, -1, -1, 1.0])  # fmt: skip
    focal = camera["size"][1] / 2 / np.tan(np.radians(camera["fovy"]) / 2)
    K = np.array([[focal, 0, 79.5], [0, focal, 59.5], [0, 0, 1]])
    assert np.allclose(render.in_pixels(rigid.put(rigid.inverse(eye), np.array([can["pos"]]) + [0, 0, 0.045]), K), at, atol=1e-2)  # fmt: skip


def test_the_things_and_the_board_have_the_colours_of_the_pictures(bench, room):
    rec, labels, placed, _, followed = bench
    can = skin.of_thing(rec, labels, placed[0], followed, render.Cpu())
    assert can.seen > 0.5
    assert np.abs(np.median(can.rgb.reshape(-1, 3), axis=0) - [200, 40, 40]).max() < 12
    taken = Taken(rec, labels, placed, followed, render.Cpu())
    pictures = surroundings.chosen(rec, labels.of)
    board = skin.of_board(rec, labels, pictures, taken, room.tops)
    # What was under the can and the carton at first is the table's colour, not theirs.
    assert (np.abs(board.rgb.reshape(-1, 3).astype(int) - [150, 120, 90]).max(axis=1) < 25).mean() > 0.9  # fmt: skip


def test_what_nothing_measured_is_in_the_way_of_is_painted_behind(tmp_path):
    # A window far behind the table: no depth there, but every picture shows its colour.
    wall = ("wall", box_mesh((3.0, 0.02, 3.0)), pose((0, 1.6, 0.5)), (30, 200, 90))
    board = ("board", box_mesh((1.0, 0.8, 0.04)), pose((0, 0, -0.02)), (150, 120, 90))
    eyes = made.ring(5, 0.6, 0.25, np.pi * 0.5, np.pi * 1.25)
    rec, masks = made.of(tmp_path, [board, wall], eyes, (0, 0.5, 0.2))
    none = lambda p: np.zeros((120, 160), bool)  # noqa: E731
    got = skin.behind(rec, none, render.Cpu(), [(rigid.put(board[2], board[1][0]), board[1][1])])  # fmt: skip
    v, uv = got.mesh.vertices.astype(float), got.mesh.uv
    row, col = np.floor(uv[:, ::-1] * got.rgb.shape[0]).astype(int).T
    middle = np.median([p.cam2world[:3, 3] for p in rec.pictures], axis=0)
    way = (v - middle) / np.linalg.norm(v - middle, axis=1)[:, None]
    ahead = (np.abs(way[:, 0]) < 0.2) & (way[:, 1] > 0.9) & (np.abs(way[:, 2]) < 0.15)
    assert ahead.sum() > 5 and 0.05 < got.seen < 0.9
    assert np.abs(got.rgb[row[ahead], col[ahead]].astype(int) - [30, 200, 90]).max() < 25  # fmt: skip
    # The ball is seen from inside.
    a, b, c = (v[got.mesh.faces[:, k]] for k in range(3))
    assert (np.einsum("nk,nk->n", np.cross(b - a, c - a), a - middle) < 0).all()


def test_a_drawer_is_a_link_of_the_room(bench, room, tmp_path):
    rec, _, _, _, _ = bench
    joint = Joint("slide", np.array([0.2, 0, 0.1]), np.array([-1.0, 0, 0]), (0.0, 0.25))
    front = Board(np.array([0.2, 0, 0.1]), np.array([0.018, 0.3, 0.12]))
    thing = Thing("drawer", "drawer front", "slide", "wood", joint=joint, boards=(front,))  # fmt: skip
    v, f = box_mesh((0.018, 0.3, 0.12), (0.2, 0, 0.1))
    p = Placed(thing, Shape(v, f, np.zeros((8, 3), np.uint8)), np.eye(4), 0.9, track.Way(joint=joint))  # fmt: skip
    c = collide.of_boards(thing.boards)
    plain = skin._skin(v, f, 64, [], p.shape.colours)
    store = AssetStore(tmp_path)
    digest = record.of_room(room.pieces * 20, [], [(p, c, plain)], record.Maker(rec, store))  # fmt: skip
    got = asset_spec.fetch(digest, "the room", store).spec
    n = -(-20 * len(room.pieces) // 64)
    fixed = ["room", *(f"room_{k}" for k in range(2, n + 1))]
    assert [link["name"] for link in got["links"]] == [*fixed, "drawer"]
    assert sum(len(link["geoms"]) for link in got["links"]) == 20 * len(room.pieces) + 1
    drawer = got["joints"][-1]
    assert drawer["type"] == "slide" and drawer["range"] == [0.0, 0.25] and drawer["origin"] == [0.2, 0.0, 0.1]  # fmt: skip
    assert got["contact_free"] == [["drawer", link] for link in fixed]
    points = np.array(got["links"][-1]["geoms"][0]["points"])
    assert np.allclose(points.max(axis=0), [0.009, 0.15, 0.06])
    assert got["links"][-1]["inertial"]["mass"] == pytest.approx(0.018 * 0.3 * 0.12 * 700)  # fmt: skip


def test_a_room_of_many_pieces_is_not_drawn_as_those(bench, room, tmp_path):
    rec, _, _, _, _ = bench
    store, colour = AssetStore(tmp_path), lambda v: np.full((len(v), 3), 90, np.uint8)
    # A surface that was thinned has its triangles in no order.
    mixed = np.random.default_rng(0).permutation(room.faces[:3000])
    small, large = box_mesh((0.1, 0.1, 0.1)), (room.vertices, mixed)
    skins = [skin._skin(v, f, 64, [], colour(v)) for v, f in (large, small)]
    pieces = (room.pieces * 130)[:130]
    digest = record.of_room(pieces, skins, [], record.Maker(rec, store))
    got = asset_spec.fetch(digest, "the room", store).spec
    assert len(got["links"]) == 3 and all(link["visuals"] for link in got["links"])
    seen = [v for link in got["links"] for v in link["visuals"]]
    # The two skins are there whole, the larger one in parts that share its picture.
    assert len(seen) == len(got["links"]) + 1
    assert len({v["material"]["texture"] for v in seen}) == 2
    xml = compile.asset_mjcf(asset_spec.fetch(digest, "the room", store))
    touching = [line for line in xml.splitlines() if "<geom " in line and 'contype="0"' not in line]  # fmt: skip
    assert len(touching) == len(pieces)
    assert all('group="3"' in line for line in touching)
    parts, whole = [p.mesh for p in skins[0].cut(3)], skins[0].mesh
    rows = lambda m: np.concatenate([m.vertices, m.uv], axis=1)[m.faces].reshape(-1, 15)  # fmt: skip  # noqa: E731
    in_order = lambda r: r[np.lexsort(r.T)]  # noqa: E731
    assert np.array_equal(in_order(np.concatenate([rows(p) for p in parts])), in_order(rows(whole)))  # fmt: skip
    # Side by side they have few corners twice.
    assert sum(len(p.vertices) for p in parts) < 1.2 * len(whole.vertices)


def test_a_surface_with_too_many_corners_is_thinned():
    pytest.importorskip("fast_simplification")
    # Little steps: each triangle that faces another way than its neighbour begins a chart, with corners of its own.
    n = 60
    x, y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    v = np.stack([0.01 * x, 0.01 * y, 0.02 * ((x + y) % 2)], axis=-1).reshape(-1, 3)
    a = (n * x + y)[:-1, :-1].ravel()
    f = np.concatenate([np.stack(t, axis=1) for t in ((a, a + n, a + 1), (a + n, a + n + 1, a + 1))])  # fmt: skip
    sheet, _ = skin._thinned(v, f, len(f), 512, 10 * len(f))
    assert len(sheet.faces) == len(f) and len(sheet.vertices) > len(f)
    fewer, of = skin._thinned(v, f, len(f), 512, len(f))
    assert len(fewer.vertices) <= len(f) and len(fewer.faces) > len(f) / 4
    assert fewer.of.max() < len(of) and of.max() < len(v)


def test_a_thin_thing_has_an_inertia_that_can_be(tmp_path):
    v, f = box_mesh((0.2, 0.15, 0.0016))
    p = Placed(Thing("slip", "paper slip", "sheet", "paper"), Shape(v, f, np.zeros((8, 3), np.uint8)), np.eye(4), 0.9)  # fmt: skip
    c = collide.collider(v, f, cells=60)
    got = record.inertial(p, c, np.eye(4))
    a, b, big = np.linalg.eigvalsh(record_matrix(got["inertia"]))
    assert got["mass"] >= 0.001 and big <= a + b - 5e-8 * 1.9


def record_matrix(six):
    xx, yy, zz, xy, xz, yz = six
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def test_a_scene_holds_only_so_much(bench, room, at_once, tmp_path, monkeypatch):
    rec, labels, placed, colliders, followed = bench
    build = lambda room: scene.build(rec, labels, placed, colliders, followed, room, AssetStore(tmp_path), drawer=render.Cpu())  # fmt: skip  # noqa: E731
    slabs, (can, carton) = room.account["slabs"], [len(colliders[n].pieces) for n in (made.TAKEN, made.STAYS)]  # fmt: skip
    room = replace(room, pieces=room.pieces * 3)
    with monkeypatch.context() as m:
        m.setattr(spec, "MAX_WIDE_ASSETS", 2)
        got = build(room)
        assert [a["name"] for a in got.spec["assets"]] == ["room", made.TAKEN]
        assert got.left_out == [{"name": made.STAYS, "why": "a scene holds 2 assets"}]
        assert got.room["pieces"] == len(room.pieces)
    # What the things stand on has its places first, then they, and what is left goes to the rest of the room.
    with monkeypatch.context() as m:
        m.setattr(spec, "MAX_SHAPES", slabs + can + carton)
        got = build(room)
        assert got.left_out == [] and got.room["pieces"] == slabs
        assert got.room["pieces_left_out"] == len(room.pieces) - slabs
        m.setattr(spec, "MAX_SHAPES", slabs + can + carton - 1)
        got = build(room)
        assert got.left_out == [{"name": made.STAYS, "why": f"a scene holds {slabs + can + carton - 1} pieces"}]  # fmt: skip
        assert got.room["pieces"] == min(slabs + carton - 1, len(room.pieces))
    # A depth that shows nothing near the work makes no room.
    got = build(replace(room, pieces=[], tops=[], account={**room.account, "slabs": 0}))
    assert [a["name"] for a in got.spec["assets"]] == [made.TAKEN, made.STAYS]
    assert got.room is None and got.left_out == []


def lowest(value, store) -> dict[str, float]:
    """The height of each asset's lowest point in a scene that the platform takes."""
    whole = spec.load(json.dumps(value), store)
    boxes = lambda a: asset_spec.rest_boxes(a["spec"], a["pos"], a["quat"])  # noqa: E731
    return {a["name"]: min(low[2] for _, _, low, _ in boxes(a)) for a in whole.assets}


def test_without_any_depth_the_things_stand_on_the_ground(bench, tmp_path):
    pytest.importorskip("mujoco")
    rec, labels, placed, colliders, followed = bench
    store = AssetStore(tmp_path)
    got = scene.build(rec, labels, placed, colliders, followed, None, store, drawer=render.Cpu())  # fmt: skip
    assert [a["name"] for a in got.spec["assets"]] == [made.TAKEN, made.STAYS]
    assert got.room is None and got.shift[2, 3] == pytest.approx(0, abs=1e-3)
    assert all(t["stands"] for t in got.things.values())
    assert all(-1e-9 <= z < 1e-4 for z in lowest(got.spec, store).values())


def test_what_sank_into_the_ground_is_lifted_out_of_it(bench, at_once, tmp_path):
    rec, labels, placed, colliders, followed = bench
    store = AssetStore(tmp_path)
    got = scene.build(rec, labels, placed, colliders, followed, None, store, drawer=render.Cpu())  # fmt: skip
    whole = spec.load(json.dumps(got.spec), store)
    # The can leans a little and is a millimetre in the ground, the carton as much over it.
    can, carton = (rigid.motion(shift=a["pos"]) for a in whole.assets)
    leans = can @ rigid.motion([0.0, 0.02, 0.0], [0, 0, 0.03 * np.sin(0.02) - 0.001])
    after = scene._at_rest(got.spec, whole, {made.TAKEN: leans, made.STAYS: rigid.motion(shift=[0, 0, 0.001]) @ carton})  # fmt: skip
    low, first = lowest(after, store), lowest(got.spec, store)
    assert low[made.TAKEN] == pytest.approx(0, abs=1e-9)
    assert low[made.STAYS] == pytest.approx(first[made.STAYS] + 0.001, abs=1e-9)
