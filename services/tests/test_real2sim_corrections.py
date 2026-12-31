"""``infra/real2sim``: what is known better than the list of things and the stages, and that it is held to."""

from __future__ import annotations

import json

import numpy as np
import pytest
import real2sim_recording as made

from pi_embodied_services.scenes.real2sim import (
    corrections,
    kept,
    outlines,
    rigid,
    segment,
    things,
    track,
)
from pi_embodied_services.scenes.real2sim.capture import Gripper, Hold, Pads
from pi_embodied_services.scenes.real2sim.things import Spot, Thing
from pi_embodied_services.scenes.real2sim.track import REST, Segment
from pi_embodied_services.scenes.spec import SpecError
from pi_embodied_services.utils.sam3_segment import png_base64

LIST = [Thing("mug", "mug"), Thing("receipt", "receipt"), Thing("bottle", "bottle")]


class Rec:
    """A recording as far as the corrections look at it."""

    grippers = {"left": None, "right": None}


def said(**changes) -> corrections.Corrections:
    return corrections.parse(json.dumps({"format": 1, **changes}))


def test_the_list_as_it_is_known_better():
    known = said(
        drop=["receipt"],
        add=[{"name": "stick", "prompt": "glue stick", "rough": {"gripper": "right", "at_s": 3.2, "size": 0.09}}],
        names={"mug": "mug | white cup"},
        first={"bottle": {"turn": [90, 0, 0]}},
        held={"mug": [{"mode": "rest", "from_s": 5, "to_s": 7}, {"mode": "right", "from_s": 2.1, "to_s": 5}]},
    )  # fmt: skip
    mug, bottle, stick = known.of(LIST, Rec())
    assert mug.prompt == "mug | white cup" and mug.first is None
    assert np.allclose(bottle.first, [[np.pi / 2, 0, 0], [0, 0, 0]])
    assert stick.rough == Spot(0.09, "right", 3.2)
    assert known.held == {"mug": [Segment("right", 2.1, 5.0), Segment(REST, 5.0, 7.0)]}
    assert corrections.Corrections().of(LIST, Rec()) == LIST


def test_what_is_said_of_a_hold_goes_no_further_than_the_recording():
    known = said(held={"mug": [{"mode": "right", "from_s": -1, "to_s": 5}, {"mode": "rest", "from_s": 5, "to_s": 60}]})  # fmt: skip
    assert known.during((0.0, 9.5)).held == {"mug": [Segment("right", 0.0, 5.0), Segment(REST, 5.0, 9.5)]}  # fmt: skip
    with pytest.raises(SpecError, match=r"held.mug\[1\] is from 5 to 60 s, and the recording from 0 to 4 s"):  # fmt: skip
        known.during((0.0, 4.0))


@pytest.mark.parametrize(
    ("changes", "says"),
    [
        ({"drop": ["cup"]}, "drop has cup"),
        ({"names": {"cup": "cup"}}, "names has cup"),
        ({"names": {"mug": "mug||cup"}}, "printable"),
        ({"add": [{"name": "mug"}]}, "a name twice"),
        ({"drop": ["mug", "receipt", "bottle"]}, "1 to 250 things"),
        ({"held": {"mug": [{"mode": "both", "from_s": 1, "to_s": 2}]}}, "none of the recording's grippers"),
        ({"held": {"mug": [{"mode": "left", "from_s": 2, "to_s": 1}]}}, "ends before"),
        ({"held": {"mug": [{"mode": "left", "from_s": 1, "to_s": 3}, {"mode": "rest", "from_s": 2, "to_s": 4}]}}, "two places at once"),
        ({"first": {"mug": {"turned": [0, 0, 0]}}}, "turned"),
        ({"add": [{"name": "x", "rough": {"picture": 3, "pixel": [4], "size": 0.1}}]}, "row and column"),
        ({"lids": [{"cap": "cap", "on": "bottle", "by": "right", "off_s": None}]}, "not taken off its bottle yet"),
        ({"caps": []}, "caps"),
        ({"format": 2}, "format must be 1"),
    ],
)  # fmt: skip
def test_corrections_that_are_none_are_refused_by_name(changes, says):
    with pytest.raises(SpecError, match=says):
        said(**changes).of(LIST, Rec())


def test_what_a_gripper_holds_that_nobody_wants(tmp_path):
    rec, _ = made.make(tmp_path, before=4, after=0)
    known = said(drop=["held_right_1"])
    listed = known.of([Thing("carton", "carton")], rec)
    seen = outlines.guessed(rec, made.Colours(), listed, [], {})
    # Two holds of something that is not in the list, away from what is.
    given = [Hold("right", 0.0, 1.2), Hold("right", 1.4, 2.8)]
    _, _, named, _, missed = outlines.handled(rec, listed, seen, given)
    assert missed[0] == "held_right_1" and named[0].thing == "held_right_1"
    made_of, _, named, ways, missed = outlines.handled(rec, listed, seen, given, dropped=known.dropped)  # fmt: skip
    assert "held_right_1" not in {t.name for t in made_of} | set(ways) | set(missed)
    assert named[0].thing is None and named[1].thing == "held_right_2"


def test_a_lid_is_read():
    (lid,) = said(lids=[{"cap": "cap", "on": "bottle", "by": "right", "off_s": 4.2}]).lids  # fmt: skip
    assert lid == corrections.Lid("cap", "bottle", "right", 4.2)


# ---------------------------------------------------------------------------
# Who has a thing when


def grippers():
    """Two that stand 20 cm to either side of the middle, closed on 4 cm."""
    pads = Pads(np.array([0.0, 1, 0]), np.array([0.0, 0, 1]), (0.02, 0.03), np.zeros((1, 5)))  # fmt: skip
    t = np.array([0.0, 10.0])
    at = lambda x: np.tile(rigid.motion(shift=[x, 0, 0]), (2, 1, 1))  # noqa: E731
    return {n: Gripper(n, t, at(x), np.full(2, 0.04), None, pads) for n, x in (("left", -0.2), ("right", 0.2))}  # fmt: skip


def followed(holds, held):
    """The track of a mug at the left gripper and a cup at the right one."""
    hands = grippers()
    where = {"mug": np.array([[-0.2, 0, 0.0]]), "cup": np.array([[0.2, 0, 0.0]])}
    near = {n: (Thing(n, n), x) for n, x in where.items()}
    given = track.settled(holds, held)
    ways, named = track.assigned(hands, near, given, held=held)

    class Rec:
        pictures = []
        grippers = hands

    return track.by_holds(Rec, ways, named)


def segments(got, name):
    return [(s.mode, s.from_s, s.to_s) for s in got.things[name]]


def test_what_is_settled_goes_before_what_was_found():
    # The left gripper was found to have the mug from 1 to 9 s; the right one took it from 3 to 5 s, and from 6 to 7 s it lay.
    held = {"mug": [Segment("right", 3.0, 5.0), Segment(REST, 6.0, 7.0)]}
    got = followed([Hold("left", 1.0, 9.0), Hold("right", 4.0, 8.0)], held)
    assert segments(got, "mug") == [("rest", 0, 1), ("left", 1, 3), ("right", 3, 5), ("left", 5, 6), ("rest", 6, 7), ("left", 7, 9), ("rest", 9, 10)]  # fmt: skip
    # What the right one had after that is of what is nearest to it.
    assert segments(got, "cup") == [("rest", 0, 5), ("right", 5, 8), ("rest", 8, 10)]
    assert [(h.from_s, h.to_s, h.object, h.role) for h in got.holds["left"]] == [
        (1, 3, "mug", track.CARRIES),
        (3, 5, "mug", track.WITH_THE_OTHER),
        (5, 6, "mug", track.CARRIES),
        (6, 7, None, track.SOMETHING_ELSE),
        (7, 9, "mug", track.CARRIES),
    ]


def test_a_hold_is_of_nothing_that_lies():
    holds = [Hold("left", 1.0, 3.0)]
    assert segments(followed(holds, {}), "mug")[1] == ("left", 1, 3)
    got = followed(holds, {"mug": [Segment(REST, 0.0, 10.0)]})
    assert segments(got, "mug") == [("rest", 0, 10)]
    assert got.holds["left"][0].role == track.SOMETHING_ELSE


# ---------------------------------------------------------------------------
# Spots and names


def test_a_spot_of_the_recording_is_where_a_thing_is(tmp_path):
    rec, masks = made.make(tmp_path, before=4, after=0)
    p, shown = rec.pictures[0], masks[0][made.STAYS]
    row, col = (int(np.median(x)) for x in np.nonzero(shown))
    # What a picture shows at a pixel, and the can, which has no spot, by its name.
    mouse = {"name": "mouse", "rough": {"picture": p.index, "pixel": [row, col], "size": 0.08}}  # fmt: skip
    listed = said(add=[mouse]).of([Thing("can", "can")], rec)
    got = outlines.guessed(rec, made.Colours(), listed, [], {})
    assert got["mouse"].sure and got["mouse"].by == "a spot of the recording"
    at = rigid.put(rigid.inverse(made.CARTON_AT), got["mouse"].middle)
    assert (np.abs(at) < np.array(made.CARTON) / 2 + 0.006).all()
    assert got["can"].sure and np.linalg.norm(got["can"].middle - made.CAN_AT[:3, 3]) < 0.02  # fmt: skip
    # It is kept between two runs like any other thing.
    kept.save(tmp_path / "x.npz", listed)
    assert kept.load(tmp_path / "x.npz")[1].rough == listed[1].rough
    # What a gripper closes on, by the moment it does.
    tin = {"name": "tin", "rough": {"gripper": "right", "at_s": made.FROM_S, "size": 0.06}}  # fmt: skip
    got = outlines.guessed(rec, made.Colours(), said(add=[tin]).of([], rec), [], {})
    assert np.linalg.norm(got["tin"].middle - made.CAN_AT[:3, 3]) < 0.03
    sky = {"name": "sky", "rough": {"picture": 99, "pixel": [0, 0], "size": 0.1}}
    with pytest.raises(SpecError, match="picture 99"):
        outlines.guessed(rec, made.Colours(), said(add=[sky]).of([], rec), [], {})


def test_several_names_of_one_thing():
    left, right = np.zeros((8, 8), bool), np.zeros((8, 8), bool)
    left[:, :3], right[:, 5:] = True, True
    nearly = left.copy()
    nearly[0, 0] = False
    asked = []

    class Sam3:
        def segment(self, rgb, body):
            asked.append(body["text_prompt"])
            found = {"mug": [(left, 0.5)], "white cup": [(right, 0.6), (nearly, 0.7)]}
            return {"detections": [{"mask_png_base64": png_base64(np.uint8(m)[..., None].repeat(3, 2) * 255), "score": s} for m, s in found[body["text_prompt"]]]}  # fmt: skip

    got = segment.Segmenter(Sam3()).named(np.zeros((8, 8, 3), np.uint8), "mug|white cup", 0.3)  # fmt: skip
    assert asked == ["mug", "white cup"]
    # The mug's outline is the white cup's again, less sure.
    assert [s for _, s in got] == [0.7, 0.6]
    assert things.material_of("jar|can") == "tin"


def test_a_thing_seen_by_another_name(tmp_path):
    rec, _ = made.make(tmp_path, before=4, after=0)
    listed = said(names={"can": "can"}).of([Thing("can", "tin of beans")], rec)
    assert "can" in outlines.guessed(rec, made.Colours(), listed, [], {})
    assert not outlines.guessed(rec, made.Colours(), [Thing("can", "tin of beans")], [], {})  # fmt: skip
