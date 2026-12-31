"""``infra/real2sim``: what stands around the things, from depth pictures to slabs and pieces."""

from __future__ import annotations

import json
import tracemalloc

import numpy as np
import pytest
import real2sim_recording as made
from analytic_depth import box_mesh, bracket, join, pose
from scipy.spatial import ConvexHull

from pi_embodied_services.scenes.real2sim import collide, flats, rigid, surroundings
from pi_embodied_services.scenes.real2sim.surroundings import Standing
from pi_embodied_services.scenes.real2sim.votes import HAND, Look, Votes

BOARD = ("board", box_mesh((1.0, 0.8, 0.04)), pose((0, 0, -0.02)), (150, 120, 90))
WALL = ("wall", box_mesh((1.0, 0.04, 0.5)), pose((0, 0.32, 0.25)), (200, 200, 190))
LAMP = ("lamp", bracket(), pose((0.16, -0.05, 0.01)), (90, 90, 90))
CARTON = ("carton", box_mesh((0.12, 0.08, 0.06)), pose((-0.12, 0.02, 0.03)), (40, 80, 200))  # fmt: skip


def placed(thing, **more) -> Standing:
    """A thing of the scene as the room has to do with it."""
    name, (v, f), at, _ = thing
    v = rigid.put(at, v)
    return Standing(name, v, f, [v], **{"movable": True, **more})


def looks(rec, masks, things=("carton",), hands=()):
    """The pictures with their outlines, as the outlines' stage gives them."""
    out = []
    for p, shown in zip(rec.pictures, masks):
        label = np.zeros(shown["board"].shape, np.uint8)
        for n, name in enumerate(things, 1):
            label[shown[name]] = n
        hide = np.zeros(label.shape, bool)
        for name in hands:
            hide |= shown[name]
        label[hide] = HAND
        out.append(Look(p.camera.K, p.cam2world, rec.depth(p), rec.sure(p), hide, label, shown["board"]))  # fmt: skip
    return out


def room(rec, masks, things, seen=None, **more):
    seen = looks(rec, masks) if seen is None else seen
    by = {p.index: look.label > 0 for p, look in zip(rec.pictures, seen)}
    v, f, c = surroundings.fused(rec, rec.pictures, lambda p: by[p.index])
    return surroundings.of(v, f, c, Votes(seen), things, np.zeros((0, 3)), **more)


def depth_in(piece, places):
    """How deep places are in a piece; negative outside."""
    e = ConvexHull(piece.vertices.astype(float)).equations
    return -(places @ e[:, :3].T + e[:, 3]).max(axis=1)


@pytest.fixture
def in_blocks(monkeypatch):
    """No CoACD: every lump is cut in blocks."""

    def refuse(*_, **__):
        raise RuntimeError("not done in 0 s")

    monkeypatch.setattr(collide, "cut", refuse)


def test_a_room_becomes_slabs_and_pieces(tmp_path, in_blocks):
    things = [BOARD, WALL, LAMP, CARTON]
    eyes = [e for h in (0.35, 0.6) for e in made.ring(7, 0.5, h, np.pi * 1.1, np.pi * 0.95)]  # fmt: skip
    rec, masks = made.of(tmp_path, things, eyes, (0, 0.05, 0.03), noise=0.001)
    got = room(rec, masks, [placed(CARTON)])
    board, wall = got.account["planes"][:2]
    assert (
        board["level"]
        and board["at_m"] == 0
        and got.account["board"]["made_flat"]
        and got.account["board"]["bent_by_mm"] < 2
    )
    assert np.allclose(wall["normal"], [0, -1, 0], atol=0.02) and wall["at_m"] == pytest.approx(-0.30, abs=0.003)  # fmt: skip
    # The board goes on under what stands on it, and its slab's free side is z = 0.
    under = np.array([[-0.12, 0.02, -0.01], [0.16, -0.05, -0.01], [0.0, 0.1, -0.01]])
    assert (np.max([depth_in(p, under) for p in got.pieces], axis=0) > 0.005).all()
    slab = got.pieces[0].vertices
    assert slab[:, 2].max() == pytest.approx(0, abs=1e-6) and slab[:, 2].min() == pytest.approx(-0.03, abs=1e-6)  # fmt: skip
    json.dumps(got.account)
    # The lamp is there, and nothing in the air over its plate, where its three parts leave room.
    lamp = rigid.put(LAMP[2], np.array([[-0.05, 0, 0.05], [0.03, 0.02, 0.02], [0.0, 0, 0.055]]))  # fmt: skip
    deep = np.max([depth_in(p, lamp) for p in got.pieces], axis=0)
    assert (deep[:2] > 0).all() and deep[2] < 0
    # The carton has its place to itself.
    inside = rigid.put(CARTON[2], np.random.default_rng(0).uniform(-0.5, 0.5, (400, 3)) * [0.11, 0.07, 0.05])  # fmt: skip
    assert np.max([depth_in(p, inside) for p in got.pieces]) < 0
    assert got.account["within_10_mm"] > 0.95 and got.account["in_blocks"] == 1
    # What is drawn of the board is flat, and what is the carton's is not drawn.
    assert (got.vertices[got.board][:, 2] == 0).all() and got.board.sum() > 5000
    assert got.colours[got.faces[~got.foreign]].reshape(-1, 3)[:, 2].max() < 215


def test_what_an_arm_a_shadow_or_a_cable_left_is_taken_off(tmp_path, in_blocks):
    things = [BOARD, WALL, CARTON]
    eyes = [e for h in (0.35, 0.6) for e in made.ring(7, 0.5, h, np.pi * 1.1, np.pi * 0.95)]  # fmt: skip
    rec, masks = made.of(tmp_path, things, eyes, (0, 0.05, 0.03))
    seen = looks(rec, masks)
    ball = ("arm", box_mesh((0.07, 0.07, 0.05)), pose((0.14, -0.02, 0.10)), (0, 0, 0))
    crust = ("crust", box_mesh((0.10, 0.10, 0.012)), pose((0.1, -0.12, 0.006)), (0, 0, 0))  # fmt: skip
    again = [made.shoot("head", 0, eye, (0, 0.05, 0.03), things=[*things, ball, crust]) for eye in eyes[:3]]  # fmt: skip
    # Three pictures have something in the air and a crust on the board that the others look through and see bare.
    wrong = {p.index: shot["depth"] for p, (shot, _) in zip(rec.pictures, again)}
    first = [Look(k.K, k.camera, wrong.get(i, k.depth), k.sure, k.hide, k.label, k.board) for i, k in enumerate(seen)]  # fmt: skip
    clean = room(rec, masks, [placed(CARTON)], seen)
    rec.depth = lambda p, real=rec.depth: wrong.get(p.index, real(p))
    got = room(rec, masks, [placed(CARTON)], first)
    off = got.account["taken_off"]
    assert off["looked through"] > 100 and off["left on the board"] > 100
    assert got.account["other_pieces"] == clean.account["other_pieces"] == 0
    left = got.vertices[got.faces[~got.foreign]].mean(axis=1)
    over = left[(np.abs(left[:, :2] - [0.12, -0.08]).max(axis=1) < 0.1)]
    assert over[:, 2].max() < 0.004


def test_a_shelf_stays_open_only_where_it_is_looked_through(tmp_path, in_blocks):
    # A level shelf 12 cm over the board with an opening, a carton on it and a pole through it.
    sides = [((0.4, 0.1), (0, 0.1)), ((0.4, 0.1), (0, -0.1)), ((0.12, 0.1), (-0.14, 0)), ((0.16, 0.1), (0.12, 0))]  # fmt: skip
    shelf = join(*[box_mesh((*size, 0.01), (*at, 0.115)) for size, at in sides])
    pole = ("pole", box_mesh((0.03, 0.03, 0.24)), pose((0.12, 0.09, 0.12)), (0, 0, 250))
    on_it = ("carton", box_mesh((0.06, 0.06, 0.05)), pose((-0.14, -0.08, 0.145)), (40, 80, 200))  # fmt: skip
    things = [BOARD, ("shelf", shelf, np.eye(4), (120, 90, 30)), on_it, pole]
    eyes = [e for far, h in ((0.45, 0.5), (0.2, 0.75)) for e in made.ring(8, far, h)]
    rec, masks = made.of(tmp_path, things, eyes, (0, 0, 0.08))
    seen = looks(rec, masks, ("carton", "pole"))
    got = room(rec, masks, [placed(on_it), placed(pole)], seen)
    shelf = next(p for p in got.account["planes"] if p["level"] and p["at_m"] > 0.05)
    assert shelf["at_m"] == pytest.approx(0.12, abs=0.002)
    places = np.array([[-0.05, 0, 0.112], [0.12, 0.09, 0.112], [-0.14, -0.08, 0.112], [0.1, -0.1, 0.112]])  # fmt: skip
    deep = np.max([depth_in(p, places) for p in got.pieces], axis=0)
    # Open in the opening and where the pole stands through it; there under the carton and elsewhere.
    assert (deep[:2] < 0).all() and (deep[2:] > 0).all()


def test_a_recording_with_no_depth_near_the_work_has_a_room_of_nothing(tmp_path):
    rec, masks = made.of(tmp_path, [BOARD], made.ring(3), (0, 0, 0))
    v, f, c = surroundings.fused(rec, [], lambda p: rec.hidden(p))
    assert not len(v) and not len(f)
    got = surroundings.of(v, f, c, Votes(looks(rec, masks, ())), [placed(CARTON)], np.zeros((0, 3)))  # fmt: skip
    assert got.pieces == [] and got.account["within_10_mm"] is None


# -- the parts -------------------------------------------------------------------------


def test_votes_count_who_shows_a_place_and_who_looks_through_it(tmp_path):
    rec, masks = made.of(tmp_path, [BOARD, CARTON], made.ring(6), (0, 0, 0.02))
    votes = Votes(looks(rec, masks))
    say = votes.ask(np.array([[0.1, 0, 0], [0.1, 0, 0.08], [-0.12, 0.02, 0.06], [-0.12, 0.02, 0.0], [0, 0, 5.0]]))  # fmt: skip
    assert say.there.tolist()[:3] == [6, 0, 6] and say.through.tolist() == [0, 6, 0, 0, 0]  # fmt: skip
    assert say.owned[2] == say.shown[2] == 6 and say.owned[0] == 0
    # The board shows bare where nothing is, and in no picture under the carton.
    assert say.boarded[0] == say.bare[0] == say.open[0] == 6 and say.open[3] == 0
    assert say.open[4] == 0


def test_an_outline_is_cut_into_convex_parts():
    def back(parts, shape):
        out = np.zeros(shape, int)
        rows, cols = np.indices(shape) + 0.5
        for p in parts:
            e = ConvexHull(p).equations
            out += (rows[..., None] * e[:, 0] + cols[..., None] * e[:, 1] + e[:, 2]).max(axis=-1) <= 1e-9  # fmt: skip
        return out

    rows, cols = np.indices((60, 80))
    whole = np.ones((60, 80), bool)
    assert len(flats.convex_parts(whole, 0.006)) == 1
    disc = (rows - 30) ** 2 + (cols - 40) ** 2 < 25**2
    assert len(flats.convex_parts(disc, 0.006)) == 1
    a = np.radians(20)
    turned = (np.abs((rows - 30) * np.cos(a) + (cols - 40) * np.sin(a)) < 12) & (np.abs((cols - 40) * np.cos(a) - (rows - 30) * np.sin(a)) < 30)  # fmt: skip
    assert len(flats.convex_parts(turned, 0.006)) == 1
    corner = whole & ~((rows > 20) & (cols > 30))
    parts = flats.convex_parts(corner, 0.006)
    assert len(parts) == 2 and (back(parts, corner.shape) == corner).all()
    frame = whole & ~((rows > 15) & (rows < 45) & (cols > 20) & (cols < 50))
    parts = flats.convex_parts(frame, 0.006)
    assert 4 <= len(parts) <= 6 and ((back(parts, frame.shape) > 0) == frame).all()
    # Two outlines apart are two, and a crumb is none.
    two = np.zeros((40, 40), bool)
    two[2:12, 2:12] = two[20:35, 20:35] = two[38, 38] = True
    assert len(flats.convex_parts(two, 0.006)) == 2


def test_a_large_room_is_not_held_against_a_round_thing_all_at_once():
    rng = np.random.default_rng(0)
    ball = rng.normal(size=(2000, 3))
    ball *= 0.05 / np.linalg.norm(ball, axis=1, keepdims=True)
    at = rng.uniform(-1, 1, (300_000, 3))
    at[:20_000] *= 0.07
    tracemalloc.start()
    got = surroundings._within(at, ball, 0.008)
    most = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    far = np.linalg.norm(at, axis=1)
    assert got[far < 0.057].all() and not got[far > 0.0585].any() and got.sum() > 1000
    # All the places against all the planes are 9 GB, and those about the ball alone 0.6 GB.
    assert most < 4e8


def test_a_piece_makes_room_for_a_thing():
    box = rigid.put(pose((0.05, 0, 0)), box_mesh((0.1, 0.1, 0.1))[0])
    thing = box_mesh((0.04, 0.3, 0.3))[0]
    left = collide.cut_back(box, [thing, thing + [0, 0, 5.0]])
    assert left[:, 0].min() == pytest.approx(0.021) and left[:, 0].max() == pytest.approx(0.10)  # fmt: skip
    assert collide.cut_back(box, [box_mesh((0.5, 0.5, 0.5))[0]]) is None
    assert collide.cut_back(box, [box + [0.1, 0, 0]]) is box
