# Copyright 2026 The pi-embodied Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""A setpoint motion on a clock (robots/libero/timed.py) over the kinematic arm of test_libero_setpoint.py: what is
waited, the provisional motion and its brake, the switch before a waypoint, and what one motion leaves to the next."""

from __future__ import annotations

import numpy as np
import pytest
from test_libero_setpoint import ZERO, facade, transform_utils  # noqa: F401

from pi_embodied_services.robots.libero import timed

ARM = {k: v for k, v in ZERO.items() if k != "width"}


def play(f, budget=200, idle_ms=0.0, update_ms=0.0, provisional=None, blend=None, **by):
    timing = {"budget": budget, "idle_ms": idle_ms, "update_ms": update_ms}
    if provisional:
        steps, braking, arm = provisional
        timing["provisional"] = {
            "arm": {**ARM, **arm},
            "steps": steps,
            "braking": braking,
        }
    if blend:
        ready_ms, first, then = blend
        at = f.setpoint_state()["state"]["arm"]
        target = {k: at[k] + {**ARM, **first}[k] for k in ARM}
        timing["blend"] = {
            "target": target,
            "arm": {**ARM, **then},
            "ready_ms": ready_ms,
        }
    n = len(f._env.actions)
    r = f._rpc["env.setpoint_delta"](**{**ZERO, **by}, timing=timing)
    return r, np.array(f._env.actions[n:]).reshape(-1, 7)


def test_without_waiting_it_is_the_motion_without_a_clock():
    plain, f = facade(), facade()
    r = plain._rpc["env.setpoint_delta"](**{**ZERO, "x": 4.0, "width": -1.0})
    t, actions = play(f, x=4.0, width=-1.0)
    np.testing.assert_array_equal(actions, np.array(plain._env.actions))
    assert (t["outcome"], t["steps_used"]) == (r["outcome"], r["steps_used"])
    assert t["observation"] == r["observation"] and "clock" not in r
    assert t["clock"] == {
        "execution_steps": r["steps_used"],
        "idle_steps": 0,
        "provisional_steps": 0,
        "braking_steps": 0,
        "idle_before_ms": 0.0,
        "idle_after_ms": 0.0,
    }


def test_a_wait_is_played_as_steps_that_hold_the_arm_and_the_fingers():
    f = facade()
    r, actions = play(f, idle_ms=170.0, update_ms=170.0, x=3.0, width=-1.0)
    clock = r["clock"]
    assert clock["idle_steps"] == 3 and clock["idle_before_ms"] == 170.0
    np.testing.assert_allclose(actions[:3], 0.0, atol=1e-6)
    assert np.abs(actions[3, :3]).max() > 0.1 and actions[3, 6] == 1.0
    assert r["steps_used"] == clock["idle_steps"] + clock["execution_steps"]
    # 20 ms were not waited: with 10 more the next wait is a whole step.
    assert play(f, idle_ms=10.0, update_ms=10.0)[0]["clock"]["idle_steps"] == 1
    assert play(f, idle_ms=10.0, update_ms=10.0)[0]["clock"]["idle_steps"] == 0


def test_the_arm_starts_on_the_forecast_and_the_fingers_wait_for_the_answer():
    f = facade()
    r, actions = play(
        f, update_ms=150.0, provisional=(3, 0, {"y": 4.0}), x=4.0, width=-1.0
    )
    # The base is turned by 90 degrees: its +y is the world's -x, its +x the world's +y.
    assert actions[0, 0] < -0.5 and abs(actions[0, 1]) < 1e-6
    assert not actions[:3, 6].any() and actions[3, 6] == 1.0
    assert r["clock"]["provisional_steps"] == 3 and r["clock"]["idle_steps"] == 0
    # The answer's target counts from where the arm was seen, not from where the forecast took it.
    np.testing.assert_allclose(f._env.scene.pos, [0.0, 0.04, 0.3], atol=0.003)


def test_a_brake_holds_the_arm_until_the_answer_is_there():
    f = facade(follow=0.1)
    r, _ = play(f, update_ms=600.0, provisional=(2, 10, {"y": 8.0}))
    clock = r["clock"]
    assert clock["provisional_steps"] == 2 and 0 < clock["braking_steps"] < 10
    moved = clock["provisional_steps"] + clock["braking_steps"]
    assert clock["idle_after_ms"] == 600.0 - 50.0 * moved
    assert clock["idle_steps"] == 12 - moved


def test_a_nearly_straight_waypoint_is_passed_without_stopping():
    f = facade(follow=0.2)
    start = f._env.scene.pos.copy()
    r, _ = play(f, blend=(0.0, {"x": 6.0}, {"x": 6.0, "y": 1.0}), x=6.0)
    assert r["outcome"] == "early_transition"
    arm = f._env.scene
    assert np.linalg.norm(arm.vel) > 0.1, "it is still moving"
    assert 0.04 < arm.pos[1] - start[1] < 0.06, "short of the waypoint"
    # The next motion's wait goes on to the target after the waypoint.
    play(f, budget=40, idle_ms=2000.0, update_ms=2000.0)
    np.testing.assert_allclose(arm.pos - start, [-0.01, 0.12, 0.0], atol=0.004)
    # A forecast that is not there in time changes nothing.
    late, _ = play(facade(), blend=(1e6, {"x": 6.0}, {"x": 6.0}), x=6.0)
    assert late["outcome"] == "reached"


def test_a_corner_is_cut_later_than_a_straight_line():
    short = {}
    for name, then in (("straight", {"x": 6.0}), ("corner", {"x": 3.0, "y": 5.0})):
        f = facade(follow=0.2)
        start = f._env.scene.pos.copy()
        play(f, blend=(0.0, {"x": 6.0}, then), x=6.0)
        short[name] = np.abs(f._env.scene.pos - start)[0]
    assert short["straight"] < 1e-6 and short["corner"] < 0.0075


def test_the_provisional_motion_counts_from_where_the_arm_was_seen():
    f = facade(follow=0.2)
    play(f, blend=(0.0, {"x": 6.0}, {"x": 6.0}), x=6.0)
    seen = f._env.scene.pos.copy()
    r, _ = play(
        f, budget=44, idle_ms=200.0, update_ms=2000.0, provisional=(40, 0, {"x": 3.0})
    )
    assert r["clock"]["provisional_steps"] == 40
    np.testing.assert_allclose(f._env.scene.pos - seen, [0.0, 0.03, 0.0], atol=0.004)


def test_an_arm_that_something_else_moved_is_held_where_it_is():
    f = facade(follow=0.2)
    play(f, blend=(0.0, {"x": 6.0}, {"x": 6.0}), x=6.0)
    f._env.scene.pos = f._env.scene.pos + [0.0, 0.0, 0.1]
    f._env.scene.vel = np.zeros(3)
    _, actions = play(f, idle_ms=100.0, update_ms=100.0)
    np.testing.assert_allclose(actions[:2], 0.0, atol=1e-6)


@pytest.mark.parametrize(
    "timing, clock",
    [
        ({"idle_ms": 500.0}, {"idle_steps": 4, "idle_before_ms": 200.0}),
        (
            {"update_ms": 500.0, "provisional": (10, 0, {"x": 9.0})},
            {"provisional_steps": 4},
        ),
        ({"x": 20.0}, {"execution_steps": 4}),
    ],
    ids=["waiting", "provisional", "moving"],
)
def test_the_episodes_budget_ends_a_motion_anywhere(timing, clock):
    r, actions = play(facade(), budget=4, **timing)
    assert (r["outcome"], len(actions)) == ("budget", 4)
    assert {k: r["clock"][k] for k in clock} == clock


def test_the_task_done_while_waiting_says_how_long_it_was_waited():
    f = facade()
    f._env.ends_at = 2
    r, _ = play(f, idle_ms=500.0, update_ms=500.0, x=5.0)
    assert r["outcome"] == "ended" and r["terminated"]
    assert r["clock"]["idle_before_ms"] == 100.0
    # 20 ms of the step before were already waited.
    f = facade()
    play(f, idle_ms=30.0, update_ms=30.0)
    f._env.ends_at = len(f._env.actions) + 2
    r, _ = play(f, idle_ms=500.0, update_ms=500.0)
    assert r["clock"]["idle_before_ms"] == 120.0
    assert "clock" not in play(f, x=1.0)[0], "nothing is played after the end"


def test_a_long_wait_may_take_more_than_a_motions_hundred_steps():
    r, actions = play(facade(), idle_ms=6000.0, update_ms=6000.0, x=2.0)
    assert r["clock"]["idle_steps"] == 120 and r["outcome"] == "reached"


def test_the_budgets_are_asyncruas():
    for suite, steps in (
        ("libero_10", 780),
        ("libero_spatial", 330),
        ("libero_object_lan", 420),
        ("other", 450),
    ):
        assert facade(suite).setpoint_state()["timed_step_budget"] == steps


GOOD = {"budget": 9, "idle_ms": 0, "update_ms": 5.5}


@pytest.mark.parametrize(
    "timing, why",
    [
        ([], "timing must have exactly budget, idle_ms, update_ms"),
        ({**GOOD, "more": 1}, "timing must have exactly"),
        ({**GOOD, "budget": 0}, "timing.budget must be at least 1"),
        ({**GOOD, "idle_ms": -1}, "timing.idle_ms must be at least 0"),
        ({**GOOD, "update_ms": float("nan")}, "timing.update_ms must be a finite"),
        ({**GOOD, "update_ms": True}, "timing.update_ms must be a finite"),
        ({**GOOD, "provisional": {"arm": ARM}}, "provisional must have exactly"),
        (
            {**GOOD, "provisional": {"arm": {"x": 1}, "steps": 1, "braking": 0}},
            "provisional.arm must have exactly x, y, z",
        ),
        (
            {**GOOD, "blend": {"target": ARM, "arm": {**ARM, "z": "1"}, "ready_ms": 0}},
            "blend.arm.z must be a finite",
        ),
    ],
)
def test_a_timing_that_is_none_moves_nothing(timing, why):
    f = facade()
    with pytest.raises(ValueError, match=why):
        f._rpc["env.setpoint_delta"](**ZERO, timing=timing)
    assert not f._env.actions


def test_a_timing_keeps_displacements_below_zero():
    arm = {**ARM, "x": -3}
    out = timed.checked_timing(
        {**GOOD, "provisional": {"arm": arm, "steps": 1, "braking": 2}}
    )
    assert out["provisional"]["arm"]["x"] == -3.0 and out["budget"] == 9
