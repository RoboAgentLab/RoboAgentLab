"""``infra/real2sim``: a mesh fitted to all pictures of a thing, and set down. The truth of a made-up recording is known, and the shapes
start out wrong on purpose."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import real2sim_recording as made
from analytic_depth import box_mesh, cylinder_mesh, pose
from scipy.spatial import cKDTree

from pi_embodied_services.scenes.real2sim import (
    cutouts,
    fit,
    ground,
    outlines,
    place,
    render,
    rigid,
    shapes,
)
from pi_embodied_services.scenes.real2sim.labels import Labels
from pi_embodied_services.scenes.real2sim.placed import Placed, Shape
from pi_embodied_services.scenes.real2sim.things import Board, Joint, Thing
from pi_embodied_services.scenes.real2sim.votes import HAND

DRAWER = render.Cpu()


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    """The made-up recording and what the outlines' stage has of it."""
    rec, _ = made.make(tmp_path_factory.mktemp("bench"), before=6, after=0, held=3, times=2)  # fmt: skip
    things = [Thing("can", "can", material="metal"), Thing("carton", "carton")]
    return rec, outlines.found(rec, made.Colours(), things)


def truth(name: str):
    return made.Lots().truth[name]


def pictures_of(bench, name: str, **changed) -> fit.Pictures:
    rec, got = bench
    labels, way = changed.get("labels", got.labels), changed.get("way", got.ways[name])
    return fit.Pictures(rec, labels, got.guesses[name].thing, way, DRAWER)


def wrong(name: str, stretch=(1, 1, 1), turn=(0, 0, 0), shift=(0, 0, 0)):
    """A thing's shape stretched, and its stand turned and moved: corners, triangles, stand."""
    (v, f), at = truth(name)
    turned = rigid.motion(turn)[:3, :3] @ at[:3, :3]
    return v * stretch, f, fit.Stand(turned, at[:3, 3] + shift)


def candidate(name: str, stretch=(1, 1, 1), turn=(0, 0, 0), shift=(0, 0, 0)):
    v, f, s = wrong(name, stretch, turn, shift)
    colours = np.zeros((len(v), 3), np.uint8)
    return shapes.Candidate(Shape(v, f, colours), s.pose, "sam-3d-objects", 0.5, {})


def off_mm(name: str, points: np.ndarray) -> float:
    """How far corners are from where they belong."""
    (v, _), at = truth(name)
    return 1e3 * np.linalg.norm(points - rigid.put(at, v), axis=1).max()


@pytest.mark.parametrize("blur", [3.0, 1.2])
def test_the_slopes_are_those_of_the_sum(bench, blur, monkeypatch):
    # Without the pictures' own shifts, whose best is only nearly the best one a step further.
    never = dict.fromkeys(range(3), 1e-6)
    monkeypatch.setattr(fit, "SLACK_AT_REST", never)
    monkeypatch.setattr(fit, "SLACK_IN_HOLD", never)
    own, f, s = wrong("can", (0.98, 1.01, 0.99), (0.02, -0.01, 0.0), (0.002, -0.002, 0.001))  # fmt: skip
    views = pictures_of(bench, "can").around(s.points(own))
    height = float(fit.lowest(s.points(own))[:, 2].mean()) + 0.001
    p = fit.Shaped(own, f, views, DRAWER, fit.Wish(foot=(height, 0.002), near=(s, 0.1, 0.02)))  # fmt: skip
    assert p.further == [1] and set(views.pads) == {1}
    all_ = np.ones(len(views))
    s = s.stepped(np.r_[0.01, 0.0, 0.0, 0.001, 0, 0, 0.01, 0, 0, 0.01, 0, 0, 0, 0.001, 0], [1])  # fmt: skip
    got = p.sum(s, blur, all_, slopes=True)
    # Turns and stretches, and then shifts, are of one size each.
    units = np.r_[np.full(3, 2e-3), np.full(3, 3e-4), np.full(3, 2e-3), np.full(3, 2e-3), np.full(3, 3e-4)]  # fmt: skip
    slope = []
    for k, step in enumerate(units):
        there = [p.sum(s.stepped(side * step * np.eye(15)[k], [1]), blur, all_, got.trust).cost for side in (1, -1)]  # fmt: skip
        slope.append((there[0] - there[1]) / 4)
    assert np.abs(got.g * units - slope).max() < 0.1 * np.abs(slope).max()


def test_a_wrong_size_a_wrong_turn_and_a_wrong_place_are_found(bench):
    stretch = np.array([0.90, 1.06, 0.94])
    own, f, s = wrong("carton", stretch, (0.05, -0.04, 0.25), (0.012, -0.010, 0.006))
    pictures = pictures_of(bench, "carton")
    p = fit.Shaped(own, f, pictures.around(s.points(own)), DRAWER)
    assert np.median(p.agreement(s)[0]) < 0.85
    s = p.solve(s)
    assert np.abs(np.exp(s.size) * stretch - 1).max() < 0.02
    assert off_mm("carton", s.points(own)) < 1.8
    plain, fair = p.agreement(s)
    assert np.median(plain) > 0.97 and (fair > plain - 0.01).all()


def test_one_camera_that_is_a_little_off_does_not_take_a_thing_along(bench):
    own, f, s = wrong("carton")
    views = pictures_of(bench, "carton").around(s.points(own))
    eye = views.eye.copy()
    eye[0, :2, 3] += 0.004
    p = fit.Shaped(own, f, replace(views, eye=eye), DRAWER)
    plain, fair = p.agreement(s)
    assert plain[0] < 0.94 and fair[0] > plain[0]
    s = p.solve(s, ((3.0, 1, 6), (1.2, 1, 6)))
    assert off_mm("carton", s.points(own)) < 1.5


def test_a_shape_that_is_nowhere_near_is_brought_to_its_outlines(bench):
    own, f, s = wrong("carton", shift=(0.25, 0.1, 0.05))
    p = fit.Shaped(own, f, pictures_of(bench, "carton").around(s.points(own)), DRAWER)
    assert np.median(p.agreement(s)[0]) == 0
    s = p.brought(s)
    assert np.linalg.norm(s.at - made.CARTON_AT[:3, 3]) < 0.012
    assert p.brought(s) is s


@pytest.mark.parametrize("hands", [False, True])
def test_a_size_does_not_run_away(bench, hands):
    # The model made it a fifth of what the outlines are of: they are another thing's. Nearer to its own size it gets that.
    name = "can" if hands else "carton"
    views = pictures_of(bench, name).around(rigid.put(truth(name)[1], truth(name)[0][0]))  # fmt: skip
    if hands:
        views = replace(views.only(views.kind == fit.OWN), pads={})
    most = fit.TIMES_IN_HAND if hands else fit.TIMES
    for wants in (5.0, 0.8 * most):
        own, f, s = wrong(name, (1 / wants,) * 3)
        s = fit.Shaped(own, f, views, DRAWER).solve(s)
        assert np.exp(s.size.mean()) == pytest.approx(min(wants, most), rel=0.05)


def test_the_pads_say_how_large_a_thing_in_a_hand_is(bench):
    # To the camera beside the gripper a larger can farther away is the same.
    pictures = pictures_of(bench, "can")
    views = pictures.around(rigid.put(made.CAN_AT, cylinder_mesh(*made.CAN, sides=48)[0]))  # fmt: skip
    views = views.only(views.kind == fit.OWN)
    assert len(views) == 3 and views.first == 1
    views = replace(views, depth=np.zeros_like(views.depth))
    eye = rigid.inverse(views.eye)[:, :3, 3].mean(axis=0)
    own, f, s = wrong("can", (1.3, 1.3, 1.3))
    s = replace(s, at=eye + 1.3 * (s.at - eye))

    def wide(pads: bool) -> float:
        given = views if pads else replace(views, pads={})
        p = fit.Shaped(own, f, given, DRAWER, fit.Wish(fit.LIKELY_IN_HAND))
        best = place._sized(p, s)[0]
        got = p.solve(best, ((3.0, 3, 6), (1.2, 3, 9)))
        return float(np.ptp(got.points(own) @ (rigid.inverse(views.pads[1][0])[:3, 2])))  # fmt: skip

    assert abs(wide(pads=True) - 2 * made.CAN[0]) < 0.003
    assert wide(pads=False) > 2 * made.CAN[0] + 0.006


def test_a_hold_may_have_the_thing_a_little_off_and_a_wrong_one_is_left_out(bench):
    rec, got = bench
    own, f, s = wrong("can", (0.95, 1.0, 1.03), shift=(0.004, 0.003, -0.002))
    for shift, lost in (((0.0, 0.003, 0.009), 0), ((0.02, 0.10, 0.05), 1)):
        way = got.ways["can"].off_by({1: rigid.motion(shift=np.negative(shift))})
        pictures = pictures_of(bench, "can", way=way)
        _, p, found, left_out = place._through(own, f, pictures, s, DRAWER)
        assert left_out == lost
        # Where it stands is what the pictures from before the hold say, whatever the hold does.
        assert off_mm("can", found.points(own)) < 3.0
        if not lost:
            moved = rigid.put(found.move(1), found.at) - found.at
            assert np.abs(moved - shift).max() < 0.002
        assert set(p.views.hold) == ({0} if lost else {0, 1})


def test_what_is_seen_through_does_not_hide_the_finger_behind_it(bench):
    rec, got = bench
    points = rigid.put(made.CAN_AT, cylinder_mesh(*made.CAN, sides=48)[0])
    # All around the things the pictures show the gripper.
    labels = replace(got.labels, of={k: np.where(x == 0, np.uint8(HAND), x) for k, x in got.labels.of.items()})  # fmt: skip
    for material, hides in (("metal", True), ("glass", False)):
        thing = replace(got.guesses["can"].thing, material=material)
        pictures = fit.Pictures(rec, labels, thing, got.ways["can"], DRAWER)
        views = pictures.around(points)
        # The pads still say how thick it is.
        assert set(views.pads) == {1} and set(pictures.fingers) == {1}
        own = views.finger[views.kind == fit.OWN]
        assert np.isfinite(own).any() == hides


def test_a_shape_that_stood_otherwise_at_first_starts_from_there(bench):
    # The carton's shape comes lying on its long side, which is as good an outline from most sides.
    _, got = bench
    pictures = pictures_of(bench, "carton")
    lying = rigid.motion(shift=made.CARTON_AT[:3, 3]) @ rigid.motion([np.pi / 2, 0, 0]) @ rigid.motion(made.CARTON_AT[:3, :3])  # fmt: skip
    (v, f), _ = truth("carton")
    c = shapes.Candidate(Shape(v, f, np.zeros((len(v), 3), np.uint8)), lying, "sam-3d-objects", 0.5, {})  # fmt: skip
    thing = got.guesses["carton"].thing
    wrong_way = place.fitted(c, thing, pictures, DRAWER)
    known = replace(thing, first=(np.array([-np.pi / 2, 0, 0]), np.array([0.0, 0, 0.002])))  # fmt: skip
    right_way = place.fitted(c, known, pictures, DRAWER)
    assert right_way.score > wrong_way.score + 0.05
    assert off_mm("carton", right_way.points) < 3


@pytest.mark.timeout(300)
def test_something_beside_a_thing_was_taken_for_it(bench):
    rec, got = bench
    n, other = got.labels.number("can"), got.labels.number("carton")
    # In every picture from before the hold the carton is taken for the can.
    of = {}
    for p in rec.pictures:
        if p.index in got.labels.of:
            label = got.labels.of[p.index]
            of[p.index] = np.uint8(n) * (label == other) if p.time_s < made.FROM_S else label  # fmt: skip
    pictures = pictures_of(bench, "can", labels=Labels(got.labels.names, of))
    found = place.fitted(candidate("can"), got.guesses["can"].thing, pictures, DRAWER)
    explains, better = found.account["not_at_rest_there"]["explains"]
    assert better > 0.9 and better > explains + 0.1
    assert set(found.views.hold) == {1}
    # A can may as well stand on its head.
    box = found.points.min(axis=0), found.points.max(axis=0)
    assert np.linalg.norm((box[0] + box[1]) / 2 - made.CAN_AT[:3, 3]) < 0.002
    assert np.abs(box[1] - box[0] - (0.06, 0.06, 0.09)).max() < 0.003


def test_hands_whose_pictures_agree_with_nothing_change_no_shape(bench):
    rec, got = bench
    n = got.labels.number("can")
    # The outlines of the hold are now to one side of the can and now to the other.
    of = dict(got.labels.of)
    held = [p.index for p in rec.pictures if p.index in of and made.FROM_S < p.time_s < made.TO_S]  # fmt: skip
    for k, i in enumerate(held):
        wide = np.ptp(np.nonzero(of[i] == n)[1])
        of[i] = np.uint8(n) * np.roll(of[i] == n, (0.8 * wide * (-1) ** k).astype(int), axis=1)  # fmt: skip
    pictures = pictures_of(bench, "can", labels=Labels(got.labels.names, of))
    found = place.fitted(candidate("can", (1.1, 1.1, 0.95)), got.guesses["can"].thing, pictures, DRAWER)  # fmt: skip
    assert not {"shape_by_the_hands", "not_at_rest_there"} & set(found.account)
    assert off_mm("can", found.points) < 3


@pytest.mark.timeout(300)
def test_what_swung_between_the_pads_is_found_there(bench):
    """By the gripper's track the can is upright between the pads; in the pictures it is turned by 50 degrees about the line from one to the
    other."""
    rec, got = bench
    (grasp,) = got.ways["can"].grasps
    faces = grasp.base @ rec.grippers["right"].pads.faces(2 * made.CAN[0])
    swing = rigid.about(faces[:, :3, 3].mean(axis=0), np.radians(50) * faces[0, :3, 2])
    way = got.ways["can"].off_by({1: rigid.inverse(swing)})
    thing = got.guesses["can"].thing
    found = place._best(rec, got.labels, thing, way, [candidate("can")], DRAWER)
    assert found.lost == 0 and abs(found.account["swung_deg"][1]) in (45, 60)
    base = found.way.off_by(found.stand.moves).grasps[0].base
    (v, _), at = truth("can")
    held = rigid.put(rigid.inverse(grasp.base) @ at, v)
    off, _ = cKDTree(held).query(rigid.put(rigid.inverse(base), found.points))
    assert off.max() < 0.005
    # Where it stood is what the pictures from before say.
    off, _ = cKDTree(rigid.put(at, v)).query(found.points)
    assert off.max() < 0.005


@pytest.fixture(scope="module")
def placing(bench):
    """All of it, from a recording whose world is neither level nor at the board's height."""
    rec, got = bench
    tilt = rigid.motion([0.012, -0.008, 0.0], [0, 0, -0.014])
    rec = rec.moved(tilt)
    got = outlines.found(rec, made.Colours(), got.things)
    cuts = cutouts.all_of(rec, made.Colours(), got.labels, got.guesses, got.ways, side=128)  # fmt: skip
    lots = made.Lots(tries=(((1.06, 0.93, 1.04), (0.008, -0.006, 0.004)),))
    given = {
        n: shapes.of(lots, rec, got.labels, got.guesses[n], got.ways[n], c, seeds=1, keep=1)
        for n, c in cuts.items()
    }  # fmt: skip
    given["ghost"] = []
    got.things.append(Thing("ghost", "ghost"))
    return rec, place.of(rec, got, given, DRAWER)


def test_every_thing_is_where_it_stood_and_on_the_board(placing):
    rec, got = placing
    assert [p.thing.name for p in got.things] == ["can", "carton"]
    assert [x["name"] for x in got.left_out] == ["ghost"]
    level = got.level @ rigid.motion([0.012, -0.008, 0.0], [0, 0, -0.014])
    assert np.degrees(rigid.angle(level)) < 0.3 and abs(level[2, 3]) < 0.001
    for p in got.things:
        (v, _), at = truth(p.thing.name)
        true = rigid.put(at, v)
        assert np.abs(np.ptp(p.vertices, axis=0) - np.ptp(true, axis=0)).max() < 0.003
        middles = [(x.max(axis=0) + x.min(axis=0)) / 2 for x in (p.vertices, true)]
        assert np.linalg.norm(middles[0] - middles[1]) < 0.002
        assert p.account["stands_on"] == "board" and p.overlap > 0.95
        assert abs(p.vertices[:, 2].min()) < 0.001
        assert p.in_hand is None


def test_a_drawer_that_no_picture_shows_stays_where_it_was_measured(bench):
    rec, got = bench
    front = Board(np.array([0.0, 1.5, 0.3]), np.array([0.4, 0.018, 0.15]))
    joint = Joint("slide", front.centre, np.array([0.0, 1, 0]), (0.0, 0.3))
    drawer = Thing("drawer", "drawer", "slide", joint=joint, boards=(front,))
    got = outlines.found(rec, made.Colours(), [*got.things, drawer])
    given = shapes.of(made.Lots(), rec, got.labels, got.guesses["drawer"], got.ways["drawer"], [])  # fmt: skip
    placed = place.of(rec, got, {"drawer": given}, DRAWER)
    (p,) = placed.things
    assert p.thing.name == "drawer" and p.overlap == 0 and p.account["pictures"] == 0
    v = rigid.put(rigid.inverse(placed.level), p.vertices)
    assert np.allclose([v.min(axis=0), v.max(axis=0)], [front.centre - front.size / 2, front.centre + front.size / 2])  # fmt: skip


def test_the_gripper_finds_the_thing_where_it_has_it(placing):
    rec, got = placing
    can = got.things[0]
    said = can.account["by_the_grasp"]
    assert said["used"] and said["gripper"] == "right" and said["overlap"][1] > 0.95
    assert np.abs(can.account["off_the_pads_mm"]).max() < 1
    # Its way in the levelled scene is the one the can went, held a little otherwise by as much as it was found off.
    hands = rec.moved(got.level).grippers
    level = got.level @ rigid.motion([0.012, -0.008, 0.0], [0, 0, -0.014])
    for t in (1.5, 2.2, 3.4):
        want = rigid.put(level @ made.can_at(t), np.zeros(3))
        there = rigid.put(can.way.gone(hands, t) @ can.pose, np.zeros(3))
        assert np.linalg.norm(there - want) < 0.003


def test_a_sheet_gets_the_thickness_of_one_and_keeps_its_under_side():
    v, f = box_mesh((0.10, 0.004, 0.06))
    # On its back, so that its second axis points down.
    at = pose((0.1, 0, 0.002), (90, 0, 0))
    c = shapes.Candidate(Shape(v, f, np.zeros((len(v), 3), np.uint8)), at, "outline", 1, {})  # fmt: skip
    s = fit.Stand(at[:3, :3], at[:3, 3])
    for kind, thick in (("sheet", place.SHEET), ("free", 0.004)):
        found = place.Found(Thing("slip", "slip", kind=kind), c, np.zeros(3), v, f, s, None, None, 0, 1, {})  # fmt: skip
        shape, where, said = place._made(found, s)
        got = rigid.put(where, shape.vertices)
        assert np.ptp(got[:, 2]) == pytest.approx(thick)
        assert got[:, 2].min() == pytest.approx(0, abs=1e-9)
        assert bool(said) == (kind == "sheet")
        assert np.ptp(got[:, :2], axis=0) == pytest.approx([0.10, 0.06])


def _found(name, mesh, at, first=0, **thing) -> place.Found:
    v, f = mesh
    s = fit.Stand(at[:3, :3], at[:3, 3])
    views = type("Views", (), {"first": first})()
    return place.Found(Thing(name, name, **thing), None, np.zeros(3), v, f, s, None, views, 0, 1, {})  # fmt: skip


def _foot(f: place.Found, sd: float = 0.002) -> ground.Foot:
    points = f.points
    return ground.Foot(f.thing.name, np.r_[points[:, :2].mean(axis=0), points[:, 2].min()], sd, 0.95)  # fmt: skip


def test_a_slab_is_no_sheet_however_well_it_fits(bench, monkeypatch):
    rec, got = bench
    way, sheet, slab = got.ways["carton"], (0.15, 0.14, 0.0016), (0.15, 0.14, 0.010)
    tall = np.log([1.1, 1.1, 1.6])

    def fitted(candidate, thing, pictures, drawer):
        size, stretch, score = candidate
        f = _found(thing.name, box_mesh(size), np.eye(4), kind=thing.kind)
        return replace(f, stand=replace(f.stand, size=stretch), score=score)

    monkeypatch.setattr(place, "fitted", fitted)
    both = [(slab, tall, 0.96), (sheet, np.zeros(3), 0.90)]
    for kind, tries, best in (("sheet", both, 0.90), ("free", both, 0.96), ("sheet", both[:1], 0.96)):  # fmt: skip
        f = place._best(rec, got.labels, Thing("carton", "slip", kind=kind), way, tries, DRAWER)  # fmt: skip
        assert f.score == best


def test_what_a_thing_lies_over():
    box = _found("box", box_mesh((0.3, 0.2, 0.05)), pose((0, 0, 0.025)))
    cup = _found("cup", cylinder_mesh(0.03, 0.08, sides=24), pose((0.05, 0, 0.095)))
    lamp = _found("lamp", cylinder_mesh(0.03, 0.08, sides=24), pose((0.3, 0, 0.04)))
    all_ = [(x, _foot(x)) for x in (box, cup, lamp)]
    assert [place._over(x, foot, all_) for x, foot in all_] == [None, "box", None]


def test_the_support_under_a_foot():
    v, f = box_mesh((0.3, 0.2, 0.05))
    under = Placed(Thing("box", "box"), Shape(v, f, np.zeros((len(v), 3), np.uint8)), pose((0, 0, 0.025)), 0.95)  # fmt: skip
    # Eight centimetres of board about the place, and a shelf 60 mm high at x = 1.
    x, y = np.meshgrid(np.arange(-0.6, 0.6, 0.005), np.arange(-0.4, 0.4, 0.005))
    flat = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    middle = np.concatenate([flat, flat + [1.5, 0, 0.060]])
    room = place.Surface(middle, np.tile([0, 0, 1.0], (len(middle), 1)), np.full(len(middle), 2.5e-5))  # fmt: skip

    def on(z, x=0.05, over=None, sd=0.002, **thing):
        cup = _found("cup", cylinder_mesh(0.03, 0.08, sides=24), pose((x, 0, z + 0.04)), **thing)  # fmt: skip
        got = place.support(cup, _foot(cup, sd), over, room)
        return got and (got[0], round(1e3 * got[1], 1))

    # The box under it, though its foot seems to be 8 mm inside of that.
    assert on(0.042, over=under) == ("box", 50.0)
    assert on(0.007) == ("board", 0.0)
    # Nothing free hangs under the board; well above it something else may be under a thing that no picture shows.
    assert on(-0.03) == ("board", 0.0)
    assert on(0.09) is None
    # Where the height is hardly known the board is.
    assert on(0.05, sd=0.015) == ("board", 0.0)
    assert on(0.064, x=1.5) == ("the surface around it", 60.0)
    assert on(0.0, first=1) is None


def test_the_first_surface_below_some_places():
    v, f = box_mesh((0.2, 0.2, 0.1))
    at = np.array([[0.0, 0.0], [0.05, 0.05], [0.3, 0.0]])
    for top, height in ((1.0, 0.05), (0.0, -0.05)):
        got = place.heights_under(v, f, at, top)
        assert got[:2] == pytest.approx([height, height]) and np.isnan(got[2])
