"""``infra/real2sim``: where the things are about, whose each pixel is, and the pictures their meshes are made from. A thing's
colour stands for what SAM 3 knows of it."""

from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np
import pytest
import real2sim_recording as made
from analytic_depth import box_mesh, cylinder_mesh, pose
from scipy import ndimage

from pi_embodied_services.scenes.real2sim import (
    capture,
    cutouts,
    guess,
    outlines,
    render,
    rigid,
    track,
)
from pi_embodied_services.scenes.real2sim.capture import Hold
from pi_embodied_services.scenes.real2sim.fingers import Fingers
from pi_embodied_services.scenes.real2sim.things import Board, Thing
from pi_embodied_services.scenes.real2sim.votes import HAND

CAN, CARTON = Thing("can", "can"), Thing("carton", "carton")


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    """The made-up recording, and the masks of its pictures by their indices."""
    rec, masks = made.make(tmp_path_factory.mktemp("bench"), before=5, after=1, held=3, times=2)  # fmt: skip
    return rec, dict(enumerate(masks))


def about(thing: Thing, at: np.ndarray, size, off) -> Thing:
    """A thing the list has a place for, that much off."""
    turn = np.arctan2(at[1, 0], at[0, 0])
    return replace(thing, rough=Board(at[:3, 3] + off, np.array(size), turn))


def test_things_are_found_by_their_names(bench):
    rec, masks = bench
    got = outlines.found(rec, made.Colours(), [CAN, CARTON])
    assert got.lost == got.missed == got.unknown == []
    for name, at in ((made.TAKEN, made.CAN_AT), (made.STAYS, made.CARTON_AT)):
        g = got.guesses[name]
        assert g.sure and g.by == "its name" and g.found >= 2
        assert np.linalg.norm(g.middle - at[:3, 3]) < 0.012
    (hold,) = got.holds
    assert hold.thing == made.TAKEN and len(got.ways[made.TAKEN].grasps) == 1
    # Every picture says of a thing what it shows, but where nothing says that this is still that thing's place.
    shown = 0
    for p in rec.pictures:
        for n, name in enumerate(got.labels.names, 1):
            mask = got.labels.of[p.index] == n
            if name == made.TAKEN and p.time_s > made.TO_S:
                assert not mask.any()
            else:
                assert np.array_equal(mask, masks[p.index][name])
                shown += mask.any()
    assert shown >= 14


def test_a_list_that_is_off_is_put_right(bench):
    rec, _ = bench
    # All of it lies three centimetres to the side, and the carton another one and a half.
    things = [
        about(CAN, made.CAN_AT, (0.06, 0.06, 0.09), (0.03, 0.01, 0.0)),
        about(CARTON, made.CARTON_AT, made.CARTON, (0.03, 0.025, 0.0)),
    ]
    got = outlines.found(rec, made.Colours(), things).guesses
    for name, at in ((made.TAKEN, made.CAN_AT), (made.STAYS, made.CARTON_AT)):
        assert got[name].sure and got[name].by == "the list"
        assert np.linalg.norm(got[name].middle - at[:3, 3]) < 0.006


def test_what_no_name_finds_is_felt_for(bench):
    rec, masks = bench
    things = [CARTON, about(CAN, made.CAN_AT, (0.06, 0.06, 0.09), (0.03, -0.02, 0.0))]
    seg = made.Colours(blind=[made.TAKEN])
    got = outlines.found(rec, seg, things)
    g = got.guesses[made.TAKEN]
    assert g.sure and g.by == "a pixel"
    assert np.linalg.norm(g.middle - made.CAN_AT[:3, 3]) < 0.02
    assert got.unknown == [made.TAKEN]
    # And its outline comes by a pixel too.
    first = rec.pictures[0]
    assert np.array_equal(got.labels.shows(first.index, made.TAKEN), masks[first.index][made.TAKEN])  # fmt: skip


@pytest.mark.parametrize("pictures", [1, 2])
def test_one_picture_alone_does_not_take_a_thing_far(tmp_path, pictures):
    """Six centimetres from where a thing is expected, a pixel is part of something as large. Two pictures have it there both, and it
    may be the thing; one says no more than that another one stands there."""
    rec, _ = made.make(tmp_path, before=pictures, after=0, times=2)
    off = np.array([0.045, -0.038, 0.0])
    box = about(Thing("box", "box"), made.CARTON_AT, made.CARTON, off)
    g = outlines.found(rec, made.Colours(), [box]).guesses["box"]
    if pictures == 2:
        assert g.sure and np.linalg.norm(g.middle - made.CARTON_AT[:3, 3]) < 0.02
    else:
        assert not g.sure and np.allclose(g.middle, made.CARTON_AT[:3, 3] + off)


def test_like_things_each_get_their_own_place(tmp_path):
    mesh, at = cylinder_mesh(0.02, 0.05, sides=16), [pose((x, y, 0.025)) for x, y in ((-0.06, 0), (0.05, 0.03), (0.05, -0.06))]  # fmt: skip
    colour = (30, 160, 60)
    things = [("table", box_mesh((1.2, 1.2, 0.04)), pose((0, 0, -0.02)), (150, 120, 90))]  # fmt: skip
    things += [(f"cup_{k}", mesh, p, colour) for k, p in enumerate(at)]
    rec, masks = made.of(tmp_path, things, made.ring(5))
    seg = made.Colours({"table": (150, 120, 90), "green cup": colour}, many=["green cup"])  # fmt: skip
    wanted = [Thing(f"cup_{k}", "green cup") for k in range(3)]
    got = outlines.found(rec, seg, wanted)
    places = np.array([got.guesses[t.name].middle[:2] for t in wanted])
    off = np.linalg.norm(places[:, None] - np.array([p[:2, 3] for p in at])[None], axis=2)  # fmt: skip
    assert sorted(off.argmin(axis=1)) == [0, 1, 2] and off.min(axis=1).max() < 0.012
    # Told about where, each is the one that is there, also when all of the list is off.
    wanted = [replace(t, rough=Board(p[:3, 3] + [0.02, 0.02, 0], np.array([0.04, 0.04, 0.05]))) for t, p in zip(wanted, at)]  # fmt: skip
    got = outlines.found(rec, seg, wanted)
    for k, p in enumerate(at):
        off = got.guesses[f"cup_{k}"].middle - p[:3, 3]
        assert np.linalg.norm(off[:2]) < 0.006 and abs(off[2]) < 0.012
        # Where one stands before another they have one outline here; apart from that each has its own.
        apart = [i for i, m in enumerate(masks) if ndimage.label(sum(m[f"cup_{n}"] for n in range(3)))[1] == 3]  # fmt: skip
        assert len(apart) >= 2
        for i in apart:
            assert np.array_equal(got.labels.shows(i, f"cup_{k}"), masks[i][f"cup_{k}"])


class Loose(made.Colours):
    """By either of two names it finds both of the things, the wrong one less surely."""

    def _ask(self, rgb, least, *, text_prompt=None, point=None):
        both, ask = (made.TAKEN, made.STAYS), super()._ask
        if text_prompt not in both:
            return ask(rgb, least, text_prompt=text_prompt, point=point)
        return [(mask, 0.9 if name == text_prompt else 0.4) for name in both for mask, _ in ask(rgb, least, text_prompt=name)]  # fmt: skip


def one_apart(folder):
    """Three pictures that show both of the things, and two that show the carton alone."""
    views = [(eye, (0, 0, 0.02)) for eye in made.ring(3)]
    views += [((-0.12, 0.32, 0.25), (-0.18, 0.08, 0.02)), ((-0.05, 0.35, 0.25), (-0.20, 0.08, 0.02))]  # fmt: skip
    shots = [made.shoot("head", 0.1 * k, *v, times=2) for k, v in enumerate(views)]
    head = {"K": made.lens(2), "size": [2 * n for n in made.SIZE]}
    rec = capture.write(folder, "bench", {"head": head}, [s for s, _ in shots])
    assert [bool(m[made.TAKEN].any()) for _, m in shots] == [True] * 3 + [False] * 2
    return rec


def test_a_name_that_finds_the_neighbour_too_is_not_given_to_it(tmp_path):
    rec = one_apart(tmp_path)
    for things in ([CAN, CARTON], [CARTON, CAN]):
        got = outlines.found(rec, Loose(), things)
        for name, at in ((made.TAKEN, made.CAN_AT), (made.STAYS, made.CARTON_AT)):
            assert np.linalg.norm(got.guesses[name].middle - at[:3, 3]) < 0.015


def test_of_two_places_a_name_goes_to_the_one_it_fits_better(tmp_path):
    # The name of the can finds the carton as well, in two pictures more: those in which the can is not to be seen.
    rec = one_apart(tmp_path)
    got = outlines.found(rec, Loose(), [CAN]).guesses[made.TAKEN]
    assert got.sure and np.linalg.norm(got.middle - made.CAN_AT[:3, 3]) < 0.015


def test_a_thing_no_picture_has_whole_is_found_all_the_same(tmp_path):
    # The carton runs out of all three pictures.
    views = [((0.40, 0.02 * k, 0.35), (0.05, -0.16, 0.0)) for k in range(3)]
    shots = [made.shoot("head", 0.1 * k, *v, times=2) for k, v in enumerate(views)]
    for _, masks in shots:
        rim = np.concatenate([masks[made.STAYS][:, 0], masks[made.STAYS][:, -1], masks[made.STAYS][0], masks[made.STAYS][-1]])  # fmt: skip
        assert masks[made.STAYS].sum() > 200 and rim.any()
    lens = {"K": made.lens(2), "size": [2 * n for n in made.SIZE]}
    rec = capture.write(tmp_path, "bench", {"head": lens}, [s for s, _ in shots])
    got = outlines.found(rec, made.Colours(), [CARTON])
    g = got.guesses[made.STAYS]
    assert g.sure and g.found == 3 and got.labels.shows(0, made.STAYS).any()
    off = np.abs(rigid.put(rigid.inverse(made.CARTON_AT), g.points))
    assert (off < np.array(made.CARTON) / 2 + 0.01).all()


def test_what_is_never_touched_is_looked_for_in_later_pictures_too(tmp_path):
    # Until the can is taken the head sees nothing but that.
    views = [(0.1 * k, (0.0, -0.17 - 0.02 * k, 0.20), (0.15, -0.01, 0.03)) for k in range(2)]  # fmt: skip
    views += [(1.0 + k, eye, (0, 0, 0.02)) for k, eye in enumerate(made.ring(3))]
    shots = [made.shoot("head", when, eye, aim) for when, eye, aim in views]
    assert [bool(m[made.STAYS].any()) for _, m in shots] == [False] * 2 + [True] * 3
    lens = {"K": made.K, "size": list(made.SIZE)}
    grippers = {"right": {"track": made.track(), "pads": made.PADS}}
    rec = capture.write(tmp_path, "bench", {"head": lens}, [s for s, _ in shots], grippers=grippers)  # fmt: skip
    hold = Hold("right", 0.6, 5.0, made.TAKEN)
    got = outlines.guessed(rec, made.Colours(), [CAN, CARTON], [hold], {})
    for name, at in ((made.TAKEN, made.CAN_AT), (made.STAYS, made.CARTON_AT)):
        assert got[name].sure and np.linalg.norm(got[name].middle - at[:3, 3]) < 0.015
    # What is touched as well is not looked for from then on.
    got = outlines.guessed(rec, made.Colours(), [CAN, CARTON], [hold, Hold("right", 0.9, 2.0, made.STAYS)], {})  # fmt: skip
    assert made.STAYS not in got


def in_hand(folder, thing=(), when=0.5):
    """A picture by a camera on the gripper that sees its two fingers and what is between them; and the pixels of the room there."""
    got = made.track()
    base, wide = made.rigid.between(got["time_s"], got["base"], when), 0.05
    got["width"] = np.full_like(got["width"], wide)
    grey, table = (30, 30, 35), made.meshes(0)[0]
    parts = [("palm", box_mesh((0.03, 0.10, 0.03)), pose((0, 0, 0.03)), grey)]
    parts += [(f"finger_{k}", box_mesh((0.02, 0.012, 0.09)), pose((0, s * (wide / 2 + 0.006), 0.09)), grey) for k, s in enumerate((-1, 1))]  # fmt: skip
    parts += [(n, m, pose(at), colour) for n, m, at, colour in thing]
    eye, aim = rigid.put(base, np.array([[0.07, 0.0, -0.03], [0.0, 0.0, 0.11]]))
    things = [table, *((n, m, base @ at, colour) for n, m, at, colour in parts)]
    shot, masks = made.shoot("wrist", when, eye, aim, things=things, times=2)
    hide = masks["palm"] | masks["finger_0"] | masks["finger_1"]
    lens = {"K": made.lens(2), "size": [2 * n for n in made.SIZE], "on": "right"}
    rec = capture.write(folder, "bench", {"wrist": lens}, [{**shot, "hide": hide}], grippers={"right": {"track": got, "pads": made.PADS}})  # fmt: skip
    return rec, masks, Fingers(rec, rec.pictures[0], hide)


def test_the_empty_room_between_the_fingers_is_no_thing(tmp_path):
    rec, masks, empty = in_hand(tmp_path / "empty")
    room = empty.room
    # It is between the fingers and holds none of them.
    assert room.sum() > 1500 and not (room & rec.hidden(rec.pictures[0])).any()
    assert masks["table"][room].all()
    assert empty.empty(room) and empty.empty(ndimage.binary_erosion(room, iterations=2))
    # The whole table is not only there, and a small part at the fingers' ends does not fill it.
    assert not empty.empty(masks["table"])
    # What fills the room and is no table is a thing.
    bottle = ("bottle", box_mesh((0.03, 0.048, 0.10)), (0, 0, 0.095), (20, 60, 160))
    _, seen, full = in_hand(tmp_path / "full", [bottle])
    assert (seen["bottle"] & full.room).sum() > 0.5 * full.room.sum()
    assert not full.empty(full.room)
    # A shadow of the fingers' own lies over a part of it.
    shade = ("shade", box_mesh((0.05, 0.05, 0.002)), (0, 0, 0.150), (70, 55, 40))
    _, _, dark = in_hand(tmp_path / "dark", [shade])
    assert 0.5 < dark._like_beside(dark.room) < 0.62 and dark.empty(dark.room)
    fitting = ("fitting", box_mesh((0.012, 0.048, 0.01)), (0, 0, 0.128), (40, 40, 45))
    _, seen, held = in_hand(tmp_path / "held", [fitting])
    assert seen["fitting"].sum() > 200 and not held.empty(seen["fitting"])


class Blurred(made.Colours):
    """To every question about a pixel it first answers with the room between the fingers."""

    def _ask(self, rgb, least, *, text_prompt=None, point=None):
        return [] if point is None else [(self.room, 0.9), *([(self.thing, 0.6)] if self.thing.any() else [])]  # fmt: skip


@pytest.mark.parametrize("material", ["metal", "glass"])
def test_a_thing_in_the_hand_is_not_the_room_around_it(tmp_path, material):
    fitting = ("fitting", box_mesh((0.012, 0.048, 0.01)), (0, 0, 0.128), (40, 40, 45))
    for name, things in (("empty", []), ("held", [fitting])):
        rec, masks, fingers = in_hand(tmp_path / name, things)
        seg = Blurred()
        seg.room, seg.thing = fingers.room, masks.get("fitting", np.zeros_like(fingers.room))  # fmt: skip
        thing = Thing("fitting", "pipe fitting", material=material)
        guesses = {"fitting": guess.Guess(thing, outlines._ball(np.mean(rec.grippers["right"].pinch(0.5), axis=0), 0.03), "a gripper")}  # fmt: skip
        ways = {"fitting": outlines.Way((track.Grasp("right", 0.0, 4.0, np.eye(4)),))}
        got = outlines.Outliner(rec, seg, [thing], guesses, ways).label(rec.pictures[0]) == 1  # fmt: skip
        # Through glass one sees the table: there the room may be the thing.
        wanted = seg.room if material == "glass" else seg.thing
        assert np.array_equal(got, wanted)


class Grouped(made.Colours):
    """Asked about a pixel of the elbow it answers with that and the clip beside it, and more surely with the elbow alone."""

    def _ask(self, rgb, least, *, text_prompt=None, point=None):
        return [] if point is None else [(self.elbow | self.clip, 0.7), (self.elbow, 0.94)]  # fmt: skip


def test_a_thing_is_not_taken_with_what_lies_beside_it(tmp_path):
    lying = [
        ("elbow", box_mesh((0.05, 0.03, 0.03)), pose((0, 0, 0.015)), (230, 230, 230)),
        ("clip", box_mesh((0.025, 0.02, 0.01)), pose((0.0375, 0, 0.005)), (200, 170, 20)),
    ]  # fmt: skip
    rec, (masks,) = made.of(tmp_path, [made.meshes(0)[0], *lying], made.ring(1))
    seg = Grouped()
    seg.elbow, seg.clip = masks["elbow"], masks["clip"]
    # The list has the size of a box around it, a little off to the side of the clip.
    where = [np.linspace(a - s / 2, a + s / 2, 9) for a, s in zip((0.006, 0, 0.017), (0.062, 0.036, 0.034))]  # fmt: skip
    thing = Thing("elbow", "white elbow")
    around = guess.Guess(thing, np.stack(np.meshgrid(*where), axis=-1).reshape(-1, 3), "the list")  # fmt: skip
    rough = guess.silhouette(around.points, rec.pictures[0])
    over = lambda m: (m & rough).sum() / (m | rough).sum()  # noqa: E731
    assert over(seg.elbow | seg.clip) > over(seg.elbow) > 0.45
    line = outlines.Outliner(rec, seg, [thing], {"elbow": around}, {"elbow": outlines.Way(())})  # fmt: skip
    assert np.array_equal(line.label(rec.pictures[0]) == 1, seg.elbow)


def test_what_the_depth_has_wrong_the_other_cameras_put_right(tmp_path):
    # The head hardly moves, and in three of its five pictures the can is 12 cm behind itself.
    shots = []
    for k in range(5):
        shot, masks = made.shoot("head", 0.1 * k, (0.45, 0.02 * k, 0.40), (0, 0, 0.02), times=2)  # fmt: skip
        if k > 1:
            shot["depth"] = shot["depth"] + 0.12 * masks[made.TAKEN]
        shots.append(shot)
    for k, eye in enumerate([(0.0, 0.5, 0.3), (-0.1, 0.5, 0.35), (-0.45, 0.1, 0.4)]):
        shot, _ = made.shoot("wrist", 0.05 + 0.1 * k, eye, (0, 0, 0.02), times=2)
        shots.append({k: v for k, v in shot.items() if k != "depth"})
    lens = {"K": made.lens(2), "size": [2 * n for n in made.SIZE]}
    cameras = {"head": lens, "wrist": {**lens, "on": "right"}}
    grippers = {"right": {"track": made.track(), "pads": made.PADS}}
    rec = capture.write(tmp_path, "bench", cameras, shots, grippers=grippers)
    got = outlines.found(rec, made.Colours(), [CAN, CARTON]).guesses[made.TAKEN]
    assert np.linalg.norm(got.middle - made.CAN_AT[:3, 3]) < 0.02
    assert got.sure and got.found >= 7


def test_a_hold_near_nothing_is_of_a_thing_the_list_missed(bench):
    rec, masks = bench
    got = outlines.found(rec, made.Colours(), [CARTON])
    assert got.missed == ["held_right_1"]
    assert [h.thing for h in got.holds] == ["held_right_1"]
    assert got.labels.names == (made.STAYS, "held_right_1")
    held = [p for p in rec.pictures if p.camera.name == "wrist"]
    for p in held:
        assert np.array_equal(got.labels.shows(p.index, "held_right_1"), masks[p.index][made.TAKEN])  # fmt: skip
    # Of the one thing of the list that was found nowhere it is that one.
    got = outlines.found(rec, made.Colours(blind=[made.TAKEN]), [CARTON, CAN])
    assert got.missed == [] and [h.thing for h in got.holds] == [made.TAKEN]
    assert got.guesses[made.TAKEN].by == "a gripper"


@pytest.fixture(scope="module")
def begun(tmp_path_factory):
    """A recording that begins while the gripper has the can."""
    rec, _ = made.make(tmp_path_factory.mktemp("begun"), before=1, after=4, held=6)
    return during(rec, made.FROM_S + 0.2, 60)


def during(rec, from_s: float, to_s: float):
    out, hand = copy.copy(rec), rec.grippers["right"]
    here = (hand.time_s >= from_s) & (hand.time_s <= to_s)
    out.pictures = [p for p in rec.pictures if from_s <= p.time_s <= to_s]
    out.grippers = {"right": replace(hand, **{k: getattr(hand, k)[here] for k in ("time_s", "base", "width", "force")})}  # fmt: skip
    return out


def test_what_a_gripper_has_at_first_is_the_thing_that_is_found_where_it_let_go(begun):
    got = outlines.found(begun, made.Colours(), [CAN, CARTON])
    assert [h.thing for h in got.holds] == [made.TAKEN]
    assert [t.name for t in got.things] == [made.TAKEN, made.STAYS]
    assert got.missed == got.left_out == got.lost == []
    # Its guess is where it was at the first moment, not where the pictures found it.
    middle = np.mean(begun.grippers["right"].pinch(made.FROM_S + 0.2), axis=0)
    assert np.linalg.norm(got.guesses[made.TAKEN].middle - middle) < 0.03
    # One that it has from the first moment to the last is found on its way.
    never = during(begun, 0, 2.5)
    way = outlines.guessed(never, made.Colours(), [CAN, CARTON], outlines.holds_of(never, {}), {})  # fmt: skip
    assert way[made.TAKEN].by == "its name"
    got = outlines.found(never, made.Colours(), [CAN, CARTON])
    assert [h.thing for h in got.holds] == [made.TAKEN]
    assert got.missed == got.left_out == [] and got.guesses[made.TAKEN].by == "a gripper"  # fmt: skip
    # What the list does not have is a thing of its own, for all of the list's stand where they did.
    got = outlines.found(begun, made.Colours(), [CARTON])
    assert got.missed == ["held_right_1"] and got.left_out == []


def test_what_a_gripper_has_at_first_is_not_made_where_it_may_be_of_the_list(begun):
    # Before it lets go no picture shows the place where the can is found.
    rec = copy.copy(begun)
    rec.pictures = [p for p in begun.pictures if p.camera.on or p.time_s > made.TO_S]
    got = outlines.found(rec, made.Colours(), [CAN, CARTON])
    (left,) = got.left_out
    assert left["name"] == "held_right_1" and left["why"].endswith("whether it is can")
    assert [h.thing for h in got.holds] == [None] and got.missed == []
    assert np.linalg.norm(got.guesses[made.TAKEN].middle - made.CAN_LATER[:3, 3]) < 0.02
    # Whoever knows says so in the recording, and that holds.
    rec.noted = [Hold("right", made.FROM_S + 0.2, made.TO_S, made.TAKEN)]
    got = outlines.found(rec, made.Colours(), [CAN, CARTON])
    assert got.left_out == [] and [h.thing for h in got.holds] == [made.TAKEN]


def test_a_hand_is_no_thing(bench):
    rec, _ = bench

    class WithHand(made.Colours):
        def named(self, rgb, words, least):
            out = super().named(rgb, words, least)
            if words == "hand":
                mask = np.zeros(rgb.shape[:2], bool)
                mask[:20, :30] = True
                out = [(mask, 0.8)]
            return out

    got = outlines.found(rec, WithHand(), [CARTON])
    label = got.labels.of[rec.pictures[0].index]
    assert (label[:20, :30] == HAND).all() and (label == HAND).sum() == 600


@pytest.mark.parametrize("dropped", [(), ("held_right_2",)])
def test_what_a_gripper_showed_keeps_its_name_in_the_next_round(dropped):
    # The gripper has something here and later something there, neither of which the list knows.
    hand = made_gripper()
    base = np.where((hand.time_s > 2.0)[:, None, None], rigid.motion(shift=[0.5, 0, 0]), np.eye(4))  # fmt: skip
    hand = replace(hand, base=base)
    given = [Hold("right", 0.5, 1.8), Hold("right", 2.2, 3.8)]

    class Rec:
        pictures, grippers = [], {"right": hand}

    things, guesses, named, ways, missed = outlines.handled(Rec, [], {}, given, dropped=dropped)  # fmt: skip
    names = [h.thing for h in named]
    assert names == ["held_right_1", None if dropped else "held_right_2"]
    # The first came out well, and is a thing like any other from there on.
    first = {"held_right_1": replace(guesses["held_right_1"], by="an earlier round", sure=True)}  # fmt: skip
    again, guesses, named, _, missed = outlines.handled(Rec, things[:1], first, given, dropped=dropped)  # fmt: skip
    assert [h.thing for h in named] == names
    assert [t.name for t in again] == [n for n in names if n] and missed == [n for n in names[1:] if n]  # fmt: skip
    assert guesses["held_right_1"].points is first["held_right_1"].points


def test_when_a_picture_says_where_a_thing_is():
    grippers = {"right": made_gripper()}
    way = outlines.Way().taken(grippers["right"], 1.0, 3.0, grippers)
    assert outlines.phase(way, CAN, 0.5) == 0 and outlines.phase(way, CAN, 0.9) is None
    assert outlines.phase(way, CAN, 2.0) == 1 and outlines.phase(way, CAN, 3.5) is None
    # A door's boards are looked at while it is shut, a cloth while it lies.
    assert outlines.phase(way, replace(CAN, kind="hinge"), 2.0) is None
    assert outlines.phase(way, replace(CAN, material="cloth"), 2.0) is None


def made_gripper():
    got = made.track()
    return capture.Gripper("right", got["time_s"], got["base"], got["width"], got["force"], capture._pads(made.PADS, "pads"))  # fmt: skip


def test_the_list_is_taken_at_its_word_without_a_depth(tmp_path):
    shots = [made.shoot("head", 0.1 * k, eye, (0, 0, 0.02))[0] for k, eye in enumerate(made.ring(3))]  # fmt: skip
    for s in shots:
        del s["depth"]
    rec = capture.write(tmp_path, "bench", {"head": {"K": made.K, "size": list(made.SIZE)}}, shots)  # fmt: skip
    things = [about(CAN, made.CAN_AT, (0.06, 0.06, 0.09), (0.004, 0, 0)), CARTON]
    got = outlines.found(rec, made.Colours(), things)
    assert not got.guesses[made.TAKEN].sure and got.lost == [made.STAYS]
    assert got.labels.shows(0, made.TAKEN).sum() > 200


def test_the_cut_outs_look_at_the_thing_from_different_sides(bench):
    rec, _ = bench
    seg = made.Colours()
    got = outlines.found(rec, seg, [CAN, CARTON])
    cuts = cutouts.all_of(rec, seg, got.labels, got.guesses, got.ways, side=200)
    assert len(cuts[made.TAKEN]) == 4 and any(c.hold == 1 for c in cuts[made.TAKEN])
    scores = [c.score for c in cuts[made.TAKEN]]
    assert scores == sorted(scores, reverse=True)
    for name, (v, f), at in (
        (made.TAKEN, cylinder_mesh(*made.CAN, sides=24), made.CAN_AT),
        (made.STAYS, box_mesh(made.CARTON), made.CARTON_AT),
    ):
        looks = []
        for c in cuts[name]:
            # The thing as it stood at first is where the camera has it, though it has long gone with the gripper.
            seen = rigid.put(rigid.inverse(c.camera) @ at, v)
            depth = render.Cpu().depths(seen[None], f, c.K[None], (200, 200))[0]
            true = depth > 0
            other = c.other & true
            assert (true & c.mask).sum() / (true | c.mask | other).sum() > 0.9
            both = true & c.mask & (c.depth > 0)
            assert both.sum() > 500 and np.median(np.abs(depth - c.depth)[both]) < 2e-3  # fmt: skip
            assert abs(c.far / np.median(depth[true]) - 1) < 0.25
            looks.append((at[:3, 3] - c.camera[:3, 3]) / np.linalg.norm(at[:3, 3] - c.camera[:3, 3]))  # fmt: skip
        for i in range(len(looks)):
            for j in range(i):
                assert np.degrees(np.arccos(looks[i] @ looks[j])) > 10


def test_a_cut_out_is_known_again(bench):
    rec, _ = bench
    seg = made.Colours()
    got = outlines.found(rec, seg, [CAN, CARTON])
    way, sharp = got.ways[made.STAYS], outlines.Sharp(rec)
    g = got.guesses[made.STAYS]
    a = cutouts.of(rec, seg, got.labels, g, way, sharp, side=200)[0]
    label = got.labels.of[a.picture].copy()
    # A little less of it is outlined: the camera turns with that, and it is still the same.
    rows = np.flatnonzero((label == got.labels.number(made.STAYS)).any(axis=1))
    label[rows[0] : rows[0] + 1] = 0

    class Deaf(made.Colours):
        def named(self, rgb, words, least):
            return []

        def at(self, rgb, row, col, least):
            return []

    labels = replace(got.labels, of={**got.labels.of, a.picture: label})
    b = cutouts._cut(rec, Deaf(), labels, g, way, 1.0, *[rec.pictures[[p.index for p in rec.pictures].index(a.picture)]] * 2, 200)  # fmt: skip
    assert not np.allclose(a.camera, b.camera)
    assert 0.9 < cutouts.same(a, b) < 1 and cutouts.same(a, replace(b, picture=99)) == 0
    assert cutouts.same(a, replace(b, hold=1)) == 0


def test_a_sight_is_of_the_side_that_is_seen(bench):
    rec, _ = bench
    p = rec.pictures[0]
    v, _ = box_mesh((0.1, 0.1, 0.1))
    got = guess.sight(rigid.put(pose((0, 0, 0.05)), v), p)
    assert got.whole and 0.09 < got.size < 0.16
    # The camera is at +x and above: the middle of what it sees lies there.
    assert got.place[0] > 0.02 and got.place[2] > 0.05
    assert guess.sight(v + p.cam2world[:3, 3], p) is None
    assert guess.sight(v + [0, 2.0, 0], p) is None


def test_holds_of_one_thing_by_a_name_of_the_recording(bench):
    rec, _ = bench
    seen = outlines.guessed(rec, made.Colours(), [CAN, CARTON], [], {})
    # The recording says the hold is of the carton: it is taken at its word.
    _, _, named, ways, missed = outlines.handled(rec, [CAN, CARTON], seen, [Hold("right", 1.0, 3.0, made.STAYS)])  # fmt: skip
    assert named[0].thing == made.STAYS and ways[made.STAYS].grasps and not missed


def test_what_a_gripper_has_at_first_is_where_its_fingers_are(bench):
    rec, _ = bench
    seen = outlines.guessed(rec, made.Colours(), [CAN, CARTON], [], {})
    late = copy.copy(rec)
    late.noted = [Hold("right", 0.3, 0.9, made.TAKEN)]
    _, guesses, _, ways, _ = outlines.handled(rec, [CAN, CARTON], seen, outlines.holds_of(late, {}))  # fmt: skip
    # The pads spoke late: it was there from the first moment on.
    assert ways[made.TAKEN].grasps[0].from_s == 0.0
    a, b = rec.grippers["right"].pinch(0.0)
    points = guesses[made.TAKEN].points
    assert np.linalg.norm(points - (a + b) / 2, axis=1).min() < 0.05
    assert np.linalg.norm(seen[made.TAKEN].points - (a + b) / 2, axis=1).min() > 0.15
    assert np.allclose(guesses[made.STAYS].points, seen[made.STAYS].points)
