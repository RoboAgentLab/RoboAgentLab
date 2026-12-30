"""``infra/real2sim``: where the recording has a thing at any moment, and how a replay is held against that."""

from __future__ import annotations

import json

import numpy as np
import pytest
from analytic_depth import pose

from pi_embodied_services.scenes.real2sim import guide, rigid, verify
from pi_embodied_services.scenes.real2sim.capture import Gripper
from pi_embodied_services.scenes.real2sim.track import (  # fmt: skip
    CARRIES,
    REST,
    Held,
    Segment,
    Track,
)

AT = np.array([0.3, 0.1, 0.05])


def carrying(pictures, *, slide=0.0, noise=0.0, agreement=None):
    """A gripper that takes a mug at 1 s, goes along a bow while it turns, and puts it down at 3 s; the pictures at some
    times show the mug sliding in it."""
    clock = np.linspace(0, 4, 401)
    share = np.clip((clock - 1) / 2, 0, 1)
    ways = [rigid.motion([0, 0, 1.2 * u], AT + [0.3 * u, 0, 0.1 * np.sin(np.pi * u)]) for u in share]  # fmt: skip
    hand = Gripper("right", clock, np.array(ways), np.full(401, 0.05), None, None)
    t = np.array(pictures, dtype=float)
    held = np.clip((t - 1) / 2, 0, 1)
    base = hand.at(np.clip(t, 1, 3))
    slid = np.array([rigid.motion(shift=[0, 0, slide * u]) for u in held]).reshape(-1, 4, 4)  # fmt: skip
    moves = base @ slid @ rigid.inverse(hand.at(1.0))
    rng = np.random.default_rng(1)
    moves[:, :3, 3] += noise * rng.normal(size=(len(t), 3))
    segments = [Segment(REST, 0, 1), Segment("right", 1, 3), Segment(REST, 3, 4)]
    seen = np.full((1, len(t)), np.nan) if agreement is None else np.array([agreement])
    track = Track({"mug": segments}, {"right": [Held(1, 3, "mug", CARRIES)]}, (0, 4), np.arange(len(t)), t, moves[None], seen)  # fmt: skip
    return track, hand


def test_between_two_pictures_it_goes_with_the_gripper():
    # Two pictures of the hold, a second apart: the bow between them is the gripper's.
    track, hand = carrying([0, 0.9, 1.5, 2.5, 3.2, 4])
    ways = guide.Guide(track, {"right": hand}, {"mug": AT})
    at = np.linspace(0, 4, 81)
    got = ways.gone("mug", at)
    want = hand.at(np.clip(at, 1, 3)) @ rigid.inverse(hand.at(1.0))
    assert np.abs(got - want).max() < 1e-6
    # It was where it was at the first moment, whatever the first picture says.
    assert np.allclose(got[0], np.eye(4))


def test_what_the_pictures_show_of_a_slide_is_followed_and_their_noise_is_not():
    shown = np.linspace(0, 4, 121)
    track, hand = carrying(shown, slide=0.02, noise=0.002)
    ways = guide.Guide(track, {"right": hand}, {"mug": AT})
    at = np.linspace(1.3, 2.7, 71)
    seen = rigid.inverse(hand.at(at)) @ ways.gone("mug", at) @ ways.stretches["mug"][0].seen[0] @ hand.at(1.0)  # fmt: skip
    off = seen[:, 2, 3] - 0.02 * (at - 1) / 2
    assert np.abs(off).max() < 0.0025 and np.abs(np.diff(off)).max() < 0.0004


def test_a_picture_that_does_not_agree_does_not_count():
    shown = np.linspace(0, 4, 41)
    agreement = np.full(41, 0.9)
    track, hand = carrying(shown, agreement=agreement)
    k = 20
    track.moves[0, k, 0, 3] += 0.3
    track.agreement[0, k] = 0.1
    ways = guide.Guide(track, {"right": hand}, {"mug": AT})
    want = hand.at(2.0) @ rigid.inverse(hand.at(1.0))
    assert np.allclose(ways.gone("mug", np.array([2.0]))[0], want, atol=1e-6)


def test_a_hold_that_no_picture_shows_still_takes_the_thing_along():
    track, hand = carrying([0, 0.5])
    ways = guide.Guide(track, {"right": hand}, {"mug": AT})
    at = np.array([0.5, 2.0, 3.0, 3.9])
    want = hand.at(np.clip(at, 1, 3)) @ rigid.inverse(hand.at(1.0))
    assert np.allclose(ways.gone("mug", at), want, atol=1e-9)


def test_what_is_tipped_over_where_it_lies_goes_from_the_one_place_to_the_other():
    t = np.linspace(0, 4, 41)
    over = rigid.about(AT, [np.pi / 2, 0, 0], [0.02, 0, 0])
    moves = np.where((t < 2)[:, None, None], np.eye(4), over)
    rows = [Segment(REST, 0, 2), Segment(REST, 2, 4, turned=(1.5, 2.5))]
    track = Track({"mug": rows}, {}, (0, 4), np.arange(41), t, moves[None], np.full((1, 41), np.nan))  # fmt: skip
    # The text of the track holds it.
    track = Track.read(json.loads(json.dumps(track.text())), track.arrays())
    got = guide.Guide(track, {}, {"mug": AT}).gone("mug", np.array([1.4, 1.75, 2.0, 2.6]))  # fmt: skip
    assert np.allclose(got[0], np.eye(4), atol=1e-6) and np.allclose(got[-1], over, atol=1e-6)  # fmt: skip
    assert np.degrees(rigid.angle(got)) == pytest.approx(
        [0, 90 * 0.15625, 45, 90], abs=1e-3
    )
    assert np.allclose(rigid.put(got[2], AT), AT + [0.01, 0, 0], atol=1e-6)


def test_halfway_between_two_places_is_halfway():
    a, b = pose((0, 0, 0)), pose((0.2, 0, 0), (0, 0, 90))
    middle = np.array([0.05, 0, 0])
    (got,) = guide.between(a, b[None], np.array([0.5]), middle)
    ends = rigid.put(a, middle), rigid.put(b, middle)
    assert np.allclose(rigid.put(got, middle), np.mean(ends, axis=0))
    assert np.degrees(rigid.angle(got)) == pytest.approx(45)


def test_the_seconds_on_the_recorded_way_and_those_in_the_gripper():
    track, hand = carrying(np.linspace(0, 4, 41), slide=-0.04)
    ways = guide.Guide(track, {"right": hand}, {"mug": AT})
    clock = np.arange(0, 4, verify.EVERY)
    first = rigid.motion(shift=AT)
    way = ways.gone("mug", clock) @ first
    grip = hand.at(clock)
    event = {"gripper": "right", "from_s": 1.0, "to_s": 3.0, "thing": "mug", "role": CARRIES, "near_mm": 0.0}  # fmt: skip
    # One that stays fast in the gripper is off its way when the slide has come to 3 cm.
    stiff = hand.at(np.clip(clock, 1, 3)) @ rigid.inverse(hand.at(1.0)) @ first
    for things, carried, on_way in ((way, 1.2, 2.0), (stiff, 2.0, 1.5)):
        run = verify.Run(True, clock, {"mug": things}, {"right": grip}, {"mug": way}, [event])  # fmt: skip
        got = verify.report(run, track)
        assert got["carried_s"] == pytest.approx(carried, abs=0.05)
        assert got["on_its_way_s"] == pytest.approx(on_way, abs=0.05)
        assert got["held_s"] == 2.0
    (mug,) = got["places"]
    assert mug["moved"] and mug["by"] == "the grippers' ways"
    assert mug["end_mm"] == pytest.approx(40, abs=0.5) and 0.5 < mug["on_its_way"] < 0.8
