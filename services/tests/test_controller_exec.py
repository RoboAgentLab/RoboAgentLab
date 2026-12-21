"""A controller program ridden at control rate (utils/controller_exec.py): the tick loop, its deadline, the
limits on every action, and the job that rides in the sandbox and replays outside it."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import signal
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pytest

gymnasium = pytest.importorskip("gymnasium")

from pi_embodied_services.components.limits import Limits  # noqa: E402
from pi_embodied_services.robots.gym_bridge import env_server as gb  # noqa: E402
from pi_embodied_services.utils import code_exec  # noqa: E402
from pi_embodied_services.utils import controller_exec as ce  # noqa: E402

#: Pole angle and rate, with a little of the cart's position and speed so it stays on the track.
PD = (
    "def step(obs):\n"
    "    x, v, th, w = obs\n"
    "    return 1 if th + 0.5 * w + 0.01 * x + 0.05 * v > 0 else 0\n"
)
#: Pump energy towards the upright's below it, hold with a PD law near it.
SWING = (
    "import math\n\n"
    "def step(obs):\n"
    "    c, s, w = float(obs[0]), float(obs[1]), float(obs[2])\n"
    "    if c > 0.85:\n"
    "        u = -(16.0 * math.atan2(s, c) + 4.0 * w)\n"
    "    else:\n"
    "        e = w * w / 6.0 + 5.0 * (c - 1.0)\n"
    "        u = 2.0 if (w if w != 0.0 else 1.0) * -e > 0 else -2.0\n"
    "    return [max(-2.0, min(2.0, u))]\n"
)
FULL = "def step(obs):\n    return [2.0]\n"


class Clock:
    """A clock a stand-in program advances itself: a ride is late without anybody sleeping."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class Counter:
    """Steps forever; the observation is the tick, the reward the action run."""

    def __init__(self, low=-10.0, high=10.0):
        self.action_space = gymnasium.spaces.Box(low, high, (1,), np.float64)
        self.spec = None

    def reset(self, seed=None, options=None):
        self.t = 0
        return np.array([0.0]), {}

    def step(self, action):
        self.t += 1
        return np.array([float(self.t)]), float(action[0]), False, False, {}

    def close(self):
        pass


def make_counter(low=-10.0, high=10.0):
    return Counter(low, high)


def _ride(env, program, **kw):
    kw = {"seed": 0, "period": 0.02, "max_steps": 500, **kw}
    return ce.ride(env, gb.space_info(env.action_space), program, **kw)


def _random(env, seed):
    rng = np.random.default_rng(seed)
    space = env.action_space
    if type(space).__name__ == "Discrete":
        return ce.Program(lambda obs: int(rng.integers(space.n)))
    return ce.Program(lambda obs: rng.uniform(space.low, space.high))


def test_a_pd_controller_balances_cartpole_for_the_whole_episode_and_beats_random():
    env = gymnasium.make("CartPole-v1")
    for seed in range(3):
        ep, timing = _ride(env, ce.load_program(PD), seed=seed)
        rnd, _ = _ride(env, _random(env, seed), seed=seed)
        assert (ep.ticks, ep.total, ep.ended) == (500, 500.0, "truncated")
        assert rnd.ended == "terminated" and rnd.total < 100
        assert ep.sources == [ce.FRESH] * 500 and timing.overruns == 0
        assert timing.calls == 500 and ep.success() is None
    env.close()


def test_a_swing_up_controller_improves_on_random_torques_on_pendulum():
    env = gymnasium.make("Pendulum-v1")
    for seed in range(3):
        ep, _ = _ride(env, ce.load_program(SWING), seed=seed, period=0.05)
        rnd, _ = _ride(env, _random(env, seed), seed=seed, period=0.05)
        assert ep.ticks == rnd.ticks == 200
        assert ep.total > -400 and rnd.total < -800
        # Upright and still at the end.
        assert ep.obs[0] > 0.99 and abs(ep.obs[2]) < 0.1
    env.close()


def test_a_ride_is_the_same_ride_under_the_same_seed_and_replays_from_its_actions():
    env = gymnasium.make("Pendulum-v1")
    space = gb.space_info(env.action_space)
    a, _ = _ride(env, ce.load_program(SWING), seed=7, period=0.05)
    b, _ = _ride(env, ce.load_program(SWING), seed=7, period=0.05)
    other, _ = _ride(env, ce.load_program(SWING), seed=8, period=0.05)
    assert a.digest == b.digest != other.digest and a.total == b.total
    again = ce.replay(
        env, space, np.array(a.commanded), a.sources, seed=7, max_steps=500
    )
    assert (again.digest, again.total, again.ended) == (a.digest, a.total, a.ended)
    ce.check_replay(
        0, {"commanded": a.commanded, "ended": a.ended, "digest": a.digest}, again
    )
    # Another seed's ride is not this one: the replay says so.
    wrong = ce.replay(
        env, space, np.array(a.commanded), a.sources, seed=8, max_steps=500
    )
    with pytest.raises(ce.SandboxError, match="episode 0 did not replay .*differ"):
        ce.check_replay(
            0, {"commanded": a.commanded, "ended": a.ended, "digest": a.digest}, wrong
        )
    # Nor is a ride the child says went on when the environment had ended it.
    with pytest.raises(ce.SandboxError, match="are the same"):
        ce.check_replay(
            0, {"commanded": a.commanded, "ended": "error", "digest": a.digest}, again
        )
    with pytest.raises(ce.SandboxError, match="rode 199 ticks"):
        ce.check_replay(
            0,
            {"commanded": a.commanded[:-1], "ended": a.ended, "digest": a.digest},
            again,
        )
    env.close()


@pytest.mark.parametrize(
    "elapsed, missed",
    [
        (0.0, 0),
        (0.0199, 0),
        # Exactly the period is in time; the next float up is not.
        (0.02, 0),
        (0.0201, 1),
        (0.04, 1),
        (0.0401, 2),
        (0.1, 4),
        (1.0, 49),
    ],
)
def test_an_answer_misses_one_deadline_per_whole_period_it_ran_over(elapsed, missed):
    assert ce.deadlines_missed(elapsed, 0.02) == missed


def _slow(clock, takes):
    """A program whose answer to tick ``n`` of its calls is ``n + 1`` and takes ``takes[n]`` seconds."""
    calls = []

    def step(obs):
        clock.now += takes[len(calls)] if len(calls) < len(takes) else 0.0
        calls.append(float(obs[0]))
        return [float(len(calls))]

    return ce.Program(step), calls


def test_a_late_answer_is_held_for_then_applied_on_the_next_tick():
    clock = Clock()
    # The second call takes 1.5 periods, the fourth 2.5.
    program, calls = _slow(clock, [0.0, 0.03, 0.0, 0.05])
    ep, timing = _ride(Counter(), program, max_steps=9, clock=clock)
    assert [a[0] for a in ep.actions] == [1, 1, 2, 3, 3, 3, 4, 5, 6]
    F, H, L = ce.FRESH, ce.HELD, ce.LATE
    assert ep.sources == [F, H, L, F, H, H, L, F, F]
    # The program is next called with the observation after the tick its late answer ran on.
    assert calls == [0, 1, 3, 4, 7, 8]
    assert (timing.overruns, timing.dropped, timing.calls) == (2, 0, 6)
    assert timing.max_step_seconds == pytest.approx(0.05)
    assert ep.ended == "max_steps" and ep.total == sum(a[0] for a in ep.actions)


def test_with_late_drop_the_late_answer_never_runs():
    clock = Clock()
    program, calls = _slow(clock, [0.0, 0.03, 0.0, 0.05])
    ep, timing = _ride(Counter(), program, max_steps=7, late="drop", clock=clock)
    # Answers 2 and 4 were late: the previous action stands in, and they are gone.
    assert [a[0] for a in ep.actions] == [1, 1, 3, 3, 3, 5, 6]
    F, H = ce.FRESH, ce.HELD
    assert ep.sources == [F, H, F, H, H, F, F]
    assert calls == [0, 1, 2, 3, 5, 6]
    assert (timing.overruns, timing.dropped) == (2, 2)


def test_a_late_first_answer_has_nothing_to_hold_unless_reset_named_an_action():
    clock = Clock()
    program, _ = _slow(clock, [0.05])
    ep, timing = _ride(Counter(), program, max_steps=3, clock=clock)
    assert [a[0] for a in ep.actions] == [1, 2, 3]
    assert ep.sources == [ce.LATE, ce.FRESH, ce.FRESH] and timing.overruns == 1
    for late, actions in (("apply", [-1, -1, 1]), ("drop", [-1, -1, 2])):
        clock = Clock()
        program, _ = _slow(clock, [0.05])
        seen = []
        program = ce.Program(program.step, lambda obs: seen.append(obs[0]) or [-1.0])
        ep, _ = _ride(Counter(), program, max_steps=3, late=late, clock=clock)
        assert [a[0] for a in ep.actions] == actions and seen == [0.0]
        assert ep.sources[:2] == [ce.HELD, ce.HELD]


def test_what_is_held_is_the_action_that_last_ran_not_the_one_reset_named():
    clock = Clock()
    program, _ = _slow(clock, [0.0, 0.03])
    program = ce.Program(program.step, lambda obs: [-1.0])
    ep, _ = _ride(Counter(), program, max_steps=3, clock=clock)
    assert [a[0] for a in ep.actions] == [1, 1, 2]
    assert ep.sources == [ce.FRESH, ce.HELD, ce.LATE]


def test_holding_stops_when_the_episode_ends_under_it():
    clock = Clock()
    program, calls = _slow(clock, [0.0, 10.0])
    ep, timing = _ride(Counter(), program, max_steps=4, clock=clock)
    assert [a[0] for a in ep.actions] == [1, 1, 1, 1] and ep.ended == "max_steps"
    assert ep.sources == [ce.FRESH, ce.HELD, ce.HELD, ce.HELD] and len(calls) == 2
    assert timing.dropped == 0


def test_an_exception_in_the_program_ends_the_ride_with_its_reason():
    program = ce.load_program(
        "n = 0\n\ndef step(obs):\n    global n\n    n += 1\n    return [1.0 / (4 - n)]\n"
    )
    ep, _ = _ride(Counter(), program)
    assert (ep.ticks, ep.ended) == (3, "error")
    # The message is the interpreter's own, and its wording differs between Python versions.
    assert ep.reason in (
        "ZeroDivisionError: float division by zero",
        "ZeroDivisionError: division by zero",
    )
    assert ep.total == pytest.approx(1 / 3 + 1 / 2 + 1)
    # The same from reset, before anything stepped, and from a program that tries to leave.
    program = ce.load_program(
        "def reset(obs):\n    return obs[5]\n\ndef step(obs):\n    return [0.0]\n"
    )
    ep, _ = _ride(Counter(), program)
    assert (ep.ticks, ep.ended) == (0, "error")
    assert (
        ep.reason
        == "reset: IndexError: index 5 is out of bounds for axis 0 with size 1"
    )
    ep, _ = _ride(
        Counter(), ce.load_program("def step(obs):\n    raise SystemExit(3)\n")
    )
    assert (ep.ticks, ep.ended, ep.reason) == (0, "error", "SystemExit: 3")
    ep, _ = _ride(Counter(), ce.Program(lambda obs: 1 / 0 if obs[0] else [0.0]))
    assert (ep.ticks, ep.ended) == (1, "error")
    long = ce.Program(lambda obs: (_ for _ in ()).throw(ValueError("x" * 2000)))
    ep, _ = _ride(Counter(), long)
    assert len(ep.reason) == ce.REASON_CHARS + 3 and ep.reason.endswith("x...")


class Own(BaseException):
    """A class of the program's own that is no Exception."""


def _rides_on(env, program, **kw):
    """A ride whose program may raise anything: what gets out of ``ride`` fails the test, not the session."""
    try:
        return _ride(env, program, **kw)
    except BaseException as e:  # noqa: BLE001
        pytest.fail(f"the program's {type(e).__name__} left the ride")


RAISED = [
    (KeyboardInterrupt, (), "KeyboardInterrupt"),
    (GeneratorExit, (), "GeneratorExit"),
    (SystemExit, (3,), "SystemExit: 3"),
    (Own, ("mine",), "Own: mine"),
    (ValueError, (), "ValueError"),
]


@pytest.mark.parametrize("kind, args, reason", RAISED)
def test_whatever_step_raises_ends_that_ride_and_the_next_one_still_rides(
    kind, args, reason
):
    calls = []

    def step(obs):
        calls.append(float(obs[0]))
        if len(calls) == 3:
            raise kind(*args)
        return [1.0]

    program = ce.Program(step)
    ep, timing = _rides_on(Counter(), program, max_steps=5)
    assert (ep.ticks, ep.ended, ep.reason) == (2, "error", reason)
    assert (timing.calls, ep.total) == (2, 2.0)
    # The same program, the next episode: it rides to the end.
    ep, timing = _rides_on(Counter(), program, max_steps=5)
    assert (ep.ticks, ep.ended, ep.reason, timing.calls) == (5, "max_steps", None, 5)


@pytest.mark.parametrize("kind, args, reason", RAISED)
def test_whatever_reset_raises_ends_that_ride_and_the_next_one_still_rides(
    kind, args, reason
):
    resets, calls = [], []

    def reset(obs):
        resets.append(float(obs[0]))
        if len(resets) == 1:
            raise kind(*args)

    program = ce.Program(lambda obs: calls.append(1) or [1.0], reset)
    ep, timing = _rides_on(Counter(), program, max_steps=5)
    assert (ep.ticks, ep.ended, ep.reason) == (0, "error", f"reset: {reason}")
    assert (timing.calls, calls) == (0, [])
    ep, _ = _rides_on(Counter(), program, max_steps=5)
    assert (ep.ticks, ep.ended, resets) == (5, "max_steps", [0.0, 0.0])


def test_an_answer_that_raises_anything_as_it_is_read_is_no_action_and_a_replay_reads_no_such_answer():
    class Bomb:
        def __array__(self, *a, **k):
            raise KeyboardInterrupt

    ep, _ = _rides_on(Counter(), ce.Program(lambda obs: Bomb()))
    assert (ep.ticks, ep.ended) == (0, "action")
    assert ep.reason == (
        "the answer could not be read as an action (KeyboardInterrupt)"
    )
    # The action reset names is the program's object too, read when it is first held.
    clock = Clock()
    program, _ = _slow(clock, [0.05])
    ep, _ = _rides_on(
        Counter(), ce.Program(program.step, lambda obs: Bomb()), clock=clock
    )
    assert (ep.ticks, ep.ended) == (0, "action")

    class Mute(BaseException):
        def __str__(self):
            raise KeyboardInterrupt

    def step(obs):
        raise Mute

    ep, _ = _rides_on(Counter(), ce.Program(step))
    assert (ep.ended, ep.reason) == ("error", "Mute")
    # Outside a ride nothing is a program's: there an interrupt is the operator's, and is not taken for an answer.
    env = Counter()
    replayed = ce.Episode(env, gb.space_info(env.action_space), None, 0, 5)
    with pytest.raises(KeyboardInterrupt):
        replayed.apply(Bomb(), ce.FRESH)
    assert replayed.ended is None


def test_reset_gets_a_copy_of_the_first_observation():
    seen = []

    def reset(obs):
        obs[0] = 99.0

    env = Counter()
    program = ce.Program(lambda obs: seen.append(float(obs[0])) or [0.0], reset)
    plain, _ = _ride(Counter(), ce.Program(lambda obs: [0.0]), max_steps=2)
    ep, _ = _ride(env, program, max_steps=2)
    # What step is first called with, and what the ride says it observed, are the environment's own.
    assert seen == [0.0, 1.0] and ep.digest == plain.digest


@pytest.mark.parametrize(
    "info, flag",
    [
        ({}, None),
        ({"success": True}, True),
        ({"success": 0}, False),
        ({"is_success": np.bool_(True)}, True),
        # gymnasium's own name first, where an environment gives both.
        ({"is_success": False, "success": True}, False),
        ({"succeeded": True}, None),
    ],
)
def test_the_success_flag_is_the_environments_own_under_either_name(info, flag):
    env = Counter()
    real = env.step
    env.step = lambda action: (*real(action)[:4], info)
    ep, _ = _ride(env, ce.Program(lambda obs: [0.0]), max_steps=2)
    assert ep.success() is flag


def test_the_program_gets_a_copy_of_the_observation():
    def step(obs):
        obs[0] = 99.0
        return [0.0]

    env = Counter()
    kept = []
    real = env.step

    def stepping(action):
        out = real(action)
        kept.append(out[0])
        return out

    env.step = stepping
    ep, _ = _ride(env, ce.Program(step), max_steps=2)
    assert [float(o[0]) for o in kept] == [1.0, 2.0] and ep.ended == "max_steps"


@pytest.mark.parametrize(
    "answer, why",
    [
        ([1.0, 2.0], "the action has 2 numbers; this environment's takes"),
        ([], "the action has 0 numbers"),
        (None, "the action holds a number that is not finite"),
        ("left", "an action is a flat list of numbers"),
        ([float("nan")], "the action holds a number that is not finite"),
        ([11.0], r"action\[0\] = 11 is outside \[-10, 10\]"),
        ({"a": 1}, "an action is a flat list of numbers"),
    ],
)
def test_an_answer_that_is_no_action_of_the_space_ends_the_ride(answer, why):
    answers = iter([[1.0], answer])
    ep, _ = _ride(Counter(), ce.Program(lambda obs: next(answers)))
    assert (ep.ticks, ep.ended) == (1, "action")
    assert ep.reason is not None and re.search(why, ep.reason), ep.reason


def test_an_answer_that_fails_as_it_is_read_ends_the_ride_and_so_does_a_message_that_fails():
    class Bomb:
        def __array__(self, *a, **k):
            raise RuntimeError("no array here")

    ep, _ = _ride(Counter(), ce.Program(lambda obs: Bomb()))
    assert (ep.ticks, ep.ended) == (0, "action")
    assert ep.reason == (
        "the answer could not be read as an action (RuntimeError: no array here)"
    )

    class Mute(Exception):
        def __str__(self):
            raise RuntimeError("no message either")

    def step(obs):
        raise Mute

    ep, _ = _ride(Counter(), ce.Program(step))
    assert (ep.ended, ep.reason) == ("error", "Mute")


def test_a_discrete_action_is_one_integer_of_the_space():
    env = gymnasium.make("CartPole-v1")
    for answer, ended in (
        (1, "terminated"),
        ([0], "terminated"),
        (2, "action"),
        (0.5, "action"),
    ):
        ep, _ = _ride(env, ce.Program(lambda obs, a=answer: a))
        assert ep.ended == ended, answer
    env.close()


def test_in_clamp_mode_the_limits_clip_every_action_and_each_is_counted():
    env = gymnasium.make("Pendulum-v1")
    limits = Limits({"action_low": -0.5, "action_high": 1.0}, mode="clamp")
    answers = iter([[2.0], [1.0], [-2.0], [0.25], [1.5]])
    ep, _ = _ride(
        env, ce.Program(lambda obs: next(answers)), max_steps=5, limits=limits
    )
    assert [a[0] for a in ep.actions] == [1.0, 1.0, -0.5, 0.25, 1.0]
    # What the program asked for is kept beside what ran.
    assert [a[0] for a in ep.commanded] == [2.0, 1.0, -2.0, 0.25, 1.5]
    assert (ep.clamped, ep.refused, ep.ended) == (3, 0, "max_steps")
    free, _ = _ride(env, ce.load_program(FULL), max_steps=5)
    assert (free.clamped, [a[0] for a in free.actions]) == (0, [2.0] * 5)
    env.close()


def test_in_refuse_mode_an_action_outside_the_limits_ends_the_ride_before_it_steps():
    env = gymnasium.make("Pendulum-v1")
    limits = Limits({"action_high": 1.0})
    answers = iter([[1.0], [0.5], [1.5], [0.0]])
    ep, _ = _ride(env, ce.Program(lambda obs: next(answers)), limits=limits)
    assert (ep.ticks, ep.ended, ep.clamped, ep.refused) == (2, "limits", 0, 1)
    assert ep.reason == "action[0] = 1.5 is outside the limits' [-inf, 1]"
    env.close()


def test_the_change_cap_is_measured_from_the_action_that_ran_and_a_held_action_passes_it():
    clock = Clock()
    limits = Limits({"action_max_delta": 1.0}, mode="clamp")
    takes = iter([0.0, 0.03, 0.0])
    answers = iter([[4.0], [6.0], [6.0]])

    def step(obs):
        clock.now += next(takes)
        return next(answers)

    ep, _ = _ride(Counter(), ce.Program(step), max_steps=4, limits=limits, clock=clock)
    # 4 (the first has nothing to be measured from), 4 held, then 6 one step at a time from what ran.
    assert [a[0] for a in ep.actions] == [4.0, 4.0, 5.0, 6.0]
    assert ep.sources == [ce.FRESH, ce.HELD, ce.LATE, ce.FRESH] and ep.clamped == 1


def test_the_action_reset_names_passes_the_limits_when_it_is_held():
    """The one held action that was never checked on a tick of its own: a slow first step holds it."""

    def late_first(mode):
        clock = Clock()
        program, calls = _slow(clock, [0.05])
        program = ce.Program(program.step, lambda obs: [5.0])
        limits = Limits({"action_high": 2.0}, mode=mode)
        ep, timing = _ride(Counter(), program, max_steps=4, limits=limits, clock=clock)
        return ep, timing, calls

    ep, timing, _ = late_first("clamp")
    # Clipped on the first held tick and counted there; the second holds what ran, which is inside.
    assert [a[0] for a in ep.actions] == [2.0, 2.0, 1.0, 2.0]
    assert [a[0] for a in ep.commanded] == [5.0, 2.0, 1.0, 2.0]
    assert ep.sources == [ce.HELD, ce.HELD, ce.LATE, ce.FRESH]
    assert (ep.clamped, ep.refused, ep.ended) == (1, 0, "max_steps")
    ep, timing, calls = late_first("refuse")
    assert (ep.ticks, ep.ended, ep.clamped, ep.refused) == (0, "limits", 0, 1)
    assert ep.reason == "action[0] = 5 is outside the limits' [-inf, 2]"
    # The late answer it was held for never ran, and was not dropped by the late rule either.
    assert (timing.overruns, timing.dropped, len(calls)) == (1, 0, 1)


def test_what_is_no_controller_program_is_refused_before_anything_runs():
    for source, why in [
        (
            "def control(state):\n    return 0\n",
            "defines `step` 0 times at its top level",
        ),
        ("def step(obs, t):\n    return 0\n", r"`step` must take exactly \(obs\)"),
        ("def step(obs=None):\n    return 0\n", r"`step` must take exactly \(obs\)"),
        (
            "def step(obs):\n  return 0\ndef step(obs):\n  return 1\n",
            "defines `step` 2 times",
        ),
        ("import os\n\ndef step(obs):\n    return 0\n", "imports 'os'"),
        ("def step(obs):\n    import socket\n    return 0\n", "imports 'socket'"),
        ("def step(obs:\n", "does not parse: line 1"),
        (
            "def step(obs):\n    return 0\n\ndef reset():\n    pass\n",
            r"`reset` must take exactly \(obs\)",
        ),
        (
            "def step(obs):\n  return 0\ndef reset(obs):\n  pass\ndef reset(obs):\n  pass\n",
            "defines `reset` 2 times",
        ),
    ]:
        with pytest.raises(ce.ControllerError, match=why):
            ce.check_program(source)
        with pytest.raises(
            ce.ControllerError, match="the controller program|must take"
        ):
            ce.load_program(source)
    assert ce.check_program(PD) is False
    assert ce.check_program(PD + "\ndef reset(obs):\n    return None\n") is True
    program = ce.load_program(
        "import math\nimport numpy as np\n\ndef step(obs):\n    return np.pi\n"
    )
    assert program.reset is None and program.step(None) == np.pi


def test_ride_refuses_settings_that_are_no_ride():
    env = Counter()
    for kw, why in [
        ({"late": "skip"}, "late must be one of apply, drop, not 'skip'"),
        ({"period": 0.0}, "the control period must be > 0 s"),
        ({"period": float("inf")}, "the control period must be > 0 s"),
        ({"max_steps": 0}, "max_steps must be >= 1"),
    ]:
        with pytest.raises(ValueError, match=why):
            _ride(env, ce.Program(lambda obs: [0.0]), **kw)


# ---------------------------------------------------------------------------
# The job


def job(tmp_path, program, *extra, env="CartPole-v1", hz="50"):
    (tmp_path / "c.py").write_text(program, encoding="utf-8")
    out = tmp_path / "out"
    args = ["--env", env, "--controller", str(tmp_path / "c.py"), "--hz", hz]
    return out, ce.main([*args, "--out", str(out), *extra])


@pytest.fixture
def waived(monkeypatch):
    """This host cannot give the program a uid of its own (not root): ride with isolation waived."""
    monkeypatch.setenv(code_exec.ALLOW_UNISOLATED_ENV, "1")
    monkeypatch.setattr(code_exec, "sandbox_uid", lambda: None)


def test_without_a_uid_of_its_own_or_a_waiver_the_job_is_refused_and_nothing_runs(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.delenv(code_exec.ALLOW_UNISOLATED_ENV, raising=False)
    monkeypatch.setattr(
        code_exec,
        "code_isolation_error",
        lambda: "run_code refused: no sandbox uid here",
    )

    def no_child(*a, **k):
        raise AssertionError("a child was started")

    monkeypatch.setattr(subprocess, "Popen", no_child)
    out, status = job(tmp_path, PD)
    assert status == ce.sandbox.EXIT_NOT_ISOLATED == 3 and not out.exists()
    assert (
        capsys.readouterr().err
        == "controller_exec: a program from a model is refused: no sandbox uid here\n"
    )


def test_the_job_rides_in_the_child_and_its_account_is_the_replay_outside_it(
    tmp_path, waived, capsys
):
    out, status = job(tmp_path, PD, "--episodes", "2", "--seed", "3")
    assert status == 0, capsys.readouterr().err
    assert capsys.readouterr().out.splitlines()[-1] == str(out / "controller.json")
    body = json.loads((out / "controller.json").read_text())
    assert sorted(p.name for p in out.iterdir()) == [
        "actions.npz",
        "controller.json",
        "controller.py",
    ]
    assert (out / "controller.py").read_text() == PD
    assert body["controller"] == {
        "file": "controller.py",
        "sha256": hashlib.sha256(PD.encode()).hexdigest(),
        "reset": False,
    }
    assert (body["env"], body["kwargs"], body["imports"]) == ("CartPole-v1", {}, [])
    assert body["gym"] == f"gymnasium {gymnasium.__version__}"
    assert body["spaces"]["action"] == {
        "type": "discrete",
        "n": 2,
        "start": 0,
        "size": 1,
    }
    assert body["spaces"]["observation"].startswith("Box(")
    assert body["control"] == {"hz": 50.0, "period_s": 0.02, "late": "apply"}
    assert (body["limits"], body["seed"], body["max_steps"]) == (None, 3, 500)
    assert body["evaluation"] == {
        "episodes": 2,
        "mean_task_return": 500.0,
        "min_task_return": 500.0,
        "mean_length": 500.0,
        "success_rate": None,
        "task_returns": [500.0, 500.0],
        "lengths": [500, 500],
        "successes": [None, None],
    }
    assert body["success_from"] is None
    rides = body["rides"]
    assert rides["ended"] == ["truncated"] * 2 and rides["reasons"] == [None, None]
    assert rides["clamped"] == rides["refused"] == rides["dropped"] == [0, 0]
    # Whether a tick was late is the host's to say; every late tick is in the sources.
    assert body["totals"]["ticks"] == 1000
    assert body["totals"]["clamped"] == body["totals"]["refused"] == 0
    with np.load(out / "actions.npz") as npz:
        assert sorted(npz.files) == ["episode_0", "episode_1", "source_0", "source_1"]
        assert npz["episode_0"].shape == (500, 1) and npz["source_1"].shape == (500,)
        late = [int(np.sum(npz[f"source_{e}"] != ce.FRESH)) for e in range(2)]
        held = [int(np.sum(npz[f"source_{e}"] == ce.HELD)) for e in range(2)]
        actions = npz["episode_1"]
    assert (rides["late_ticks"], rides["held_ticks"]) == (late, held)
    assert body["totals"]["late_ticks"] == sum(late)
    assert body["actions"] == {
        "file": "actions.npz",
        "sha256": hashlib.sha256((out / "actions.npz").read_bytes()).hexdigest(),
    }
    iso = body["isolation"]
    assert (iso["uid"], iso["waiver"]) == (None, f"{code_exec.ALLOW_UNISOLATED_ENV}=1")
    assert (iso["network"], iso["ride"], iso["evaluation"], iso["timing"]) == (
        "open",
        "sandbox",
        "replayed outside the sandbox",
        "sandbox",
    )
    timing = body["timing"]
    assert timing["seconds"] == iso["seconds"] > 0 and timing["replay_seconds"] >= 0
    assert timing["step_calls"] >= 1000 - body["totals"]["late_ticks"] - 2
    assert 0 < timing["mean_step_seconds"] <= timing["max_step_seconds"]
    assert (
        body["composition"]
        == ce.composition(body)
        == {
            "robot": "gym:CartPole-v1",
            "planner": "controller",
            "params": {
                "hz": 50.0,
                "late": "apply",
                "max_steps": 500,
                "seed": 3,
                "kwargs": {},
                "imports": [],
                "gym": body["gym"],
                "eval_episodes": 2,
                "judge": None,
                "limits": None,
                "limits_mode": None,
            },
            "modules": ["act/controller"],
        }
    )
    # The recorded actions are the ride: episode 1 again, by hand, under seed 4.
    env = gymnasium.make("CartPole-v1")
    env.reset(seed=4)
    total = sum(env.step(int(a[0]))[1] for a in actions)
    env.close()
    assert total == 500.0
    # A second job never overwrites the first.
    out2, status = job(tmp_path, PD)
    assert status == 1 and "already exists" in capsys.readouterr().err


def test_the_job_holds_the_ride_to_a_limits_file_and_says_so(
    tmp_path, waived, capsys, monkeypatch
):
    limits = tmp_path / "lim.json"
    limits.write_text('{"action_low": -1, "action_high": 1}')
    real, read_under = ce.read_ride, []
    monkeypatch.setattr(
        ce, "read_ride", lambda *a: read_under.append(a[4:]) or real(*a)
    )
    out, status = job(
        tmp_path, FULL, "--limits", str(limits), "--limits-mode", "clamp", "--max-steps", "20",
        "--kwargs", '{"g": 9.81}', "--late", "drop", env="Pendulum-v1", hz="20",
    )  # fmt: skip
    assert status == 0, capsys.readouterr().err
    body = json.loads((out / "controller.json").read_text())
    assert body["limits"] == {
        "file": "limits.json",
        "sha256": hashlib.sha256(limits.read_bytes()).hexdigest(),
        "mode": "clamp",
        "bounds": {"action_low": -1.0, "action_high": 1.0},
    }
    assert (out / "limits.json").read_bytes() == limits.read_bytes()
    assert body["rides"]["clamped"] == [20] and body["totals"]["clamped"] == 20
    assert body["rides"]["ended"] == ["max_steps"] and body["max_steps"] == 20
    assert (body["kwargs"], body["control"]["late"]) == ({"g": 9.81}, "drop")
    with np.load(out / "actions.npz") as npz:
        assert npz["episode_0"].tolist() == [[1.0]] * 20
    c = body["composition"]
    assert c["modules"] == ["act/controller", "exec/safety"]
    assert (
        c["params"]["limits"],
        c["params"]["limits_mode"],
        c["params"]["kwargs"],
    ) == (
        body["limits"]["sha256"],
        "clamp",
        {"g": 9.81},
    )
    # In refuse mode the first action ends the ride, and the account says why; the job itself succeeds.
    out.rename(tmp_path / "clamped")
    out, status = job(
        tmp_path, FULL, "--limits", str(limits), env="Pendulum-v1", hz="20"
    )
    assert status == 0, capsys.readouterr().err
    body = json.loads((out / "controller.json").read_text())
    assert body["rides"]["ended"] == ["limits"] and body["rides"]["refused"] == [1]
    assert body["rides"]["reasons"] == ["action[0] = 2 is outside the limits' [-1, 1]"]
    assert body["evaluation"]["lengths"] == [0] and body["limits"]["mode"] == "refuse"
    # What each child left was read under its job's own late rule and limits: a refusal is one only of the second.
    assert read_under == [("drop", "clamp"), ("apply", "refuse")]


def test_a_program_that_raises_mid_ride_ends_its_ride_and_the_job_still_accounts_for_it(
    tmp_path, waived, capsys
):
    program = (
        "n = 0\n\ndef step(obs):\n    global n\n    n += 1\n"
        "    if n == 5:\n        raise RuntimeError('lost the pole')\n    return n % 2\n"
    )
    out, status = job(tmp_path, program, "--episodes", "2")
    assert status == 0, capsys.readouterr().err
    body = json.loads((out / "controller.json").read_text())
    # The module is loaded once: the count goes on into the second episode.
    assert body["rides"]["ended"][0] == "error"
    assert body["rides"]["reasons"][0] == "RuntimeError: lost the pole"
    assert (
        body["evaluation"]["lengths"][0] == 4
        and body["evaluation"]["task_returns"][0] == 4.0
    )
    assert (
        body["rides"]["ended"][1] == "terminated"
        and body["evaluation"]["lengths"][1] > 4
    )
    # Two unequal rides: the mean and the worst of them are those, not the best.
    ev = body["evaluation"]
    assert ev["task_returns"][0] == 4.0 < ev["task_returns"][1]
    assert ev["min_task_return"] == 4.0
    assert ev["mean_task_return"] == (4.0 + ev["task_returns"][1]) / 2
    assert ev["mean_length"] == (4 + ev["lengths"][1]) / 2
    # A wrong action shape likewise.
    out.rename(tmp_path / "raised")
    out, status = job(tmp_path, "def step(obs):\n    return [0, 1]\n")
    assert status == 0, capsys.readouterr().err
    body = json.loads((out / "controller.json").read_text())
    assert body["rides"]["ended"] == ["action"] and body["evaluation"]["lengths"] == [0]
    assert body["rides"]["reasons"][0].startswith("the action has 2 numbers")


#: Some ten periods of a 100 kHz ride: late on a host several times faster than this one, and on one several
#: times slower still short of the 200 ticks of a ride, so an answer is dropped before the episode ends.
BUSY = "def step(obs):\n    for _ in range(15000):\n        pass\n    return [0.5]\n"


@pytest.mark.parametrize("late", ce.LATE_MODES)
def test_a_job_that_rides_late_counts_its_held_ticks_overruns_and_dropped_answers(
    tmp_path, waived, capsys, late
):
    out, status = job(
        tmp_path, BUSY, "--episodes", "2", "--late", late, env="Pendulum-v1", hz="100000"
    )  # fmt: skip
    assert status == 0, capsys.readouterr().err
    body = json.loads((out / "controller.json").read_text())
    rides = body["rides"]
    assert body["control"] == {"hz": 100000.0, "period_s": 1e-5, "late": late}
    assert body["evaluation"]["lengths"] == [200, 200]
    with np.load(out / "actions.npz") as npz:
        sources = [npz[f"source_{e}"] for e in range(2)]
    fresh = 0
    for e, s in enumerate(sources):
        # How long each call took is the host's; what the counts are of what ran is not.
        assert s[0] == ce.LATE, "a first answer has nothing to hold: it runs late"
        under_hold = int(s[-1] == ce.HELD)
        assert rides["held_ticks"][e] == int(np.sum(s == ce.HELD)) > 0
        assert rides["late_ticks"][e] == int(np.sum(s != ce.FRESH))
        if late == "apply":
            # Every call that overran ran its answer late, but one the episode ended under.
            assert rides["overruns"][e] == int(np.sum(s == ce.LATE)) + under_hold
            assert rides["dropped"][e] == 0
        else:
            # Only a first answer runs late; every other overrun was dropped, but one the episode ended under.
            assert int(np.sum(s == ce.LATE)) == 1
            assert rides["dropped"][e] == rides["overruns"][e] - 1 - under_hold
        fresh += int(np.sum(s == ce.FRESH))
    assert body["timing"]["step_calls"] == fresh + sum(rides["overruns"])
    assert body["totals"]["held_ticks"] == sum(rides["held_ticks"]) > 0
    assert body["totals"]["late_ticks"] == sum(rides["late_ticks"])
    assert (sum(rides["dropped"]) > 0) == (late == "drop")


def test_whatever_the_program_raises_ends_that_ride_and_the_job_rides_the_next(
    tmp_path, waived, capsys
):
    program = (
        "n = r = 0\n\n"
        "def reset(obs):\n    global r\n    r += 1\n"
        "    if r == 2:\n        raise GeneratorExit\n\n"
        "def step(obs):\n    global n\n    n += 1\n"
        "    if n == 3:\n        raise KeyboardInterrupt\n    return n % 2\n"
    )
    out, status = job(tmp_path, program, "--episodes", "3")
    assert status == 0, capsys.readouterr().err
    body = json.loads((out / "controller.json").read_text())
    assert body["rides"]["ended"] == ["error", "error", "terminated"]
    assert body["rides"]["reasons"] == [
        "KeyboardInterrupt",
        "reset: GeneratorExit",
        None,
    ]
    assert body["evaluation"]["lengths"][:2] == [2, 0]
    assert body["evaluation"]["lengths"][2] > 0
    # The account says the program defines reset.
    assert body["controller"]["reset"] is True


def test_a_signal_to_the_riding_child_ends_it_and_is_not_taken_for_the_programs_own(
    tmp_path, waived, capsys, monkeypatch
):
    """A program's KeyboardInterrupt ends a ride; a real SIGINT ends the child, and the job leaves no account."""
    program = (
        "import numpy as np\n\n"
        "def step(obs):\n    np.save('riding.npy', np.zeros(1))\n"
        "    while True:\n        pass\n"
    )
    real = subprocess.Popen
    sent = []

    def started(*a, **k):
        child = real(*a, **k)

        def interrupt():
            # Once the program is inside step, which it says by the file it leaves.
            marker = Path(k["cwd"]) / "riding.npy"
            while child.poll() is None and not marker.exists():
                time.sleep(0.01)
            if child.poll() is None:
                os.kill(child.pid, signal.SIGINT)
                sent.append(child.pid)

        threading.Thread(target=interrupt, daemon=True).start()
        return child

    monkeypatch.setattr(subprocess, "Popen", started)
    out, status = job(tmp_path, program, "--timeout", "60")
    err = capsys.readouterr().err
    assert len(sent) == 1, err
    assert status == 1 and not out.exists(), err
    assert f"the ride exited {-signal.SIGINT}" in err, err


def test_a_job_whose_program_never_answers_has_no_step_time_to_average(
    tmp_path, waived, capsys
):
    out, status = job(
        tmp_path, "def step(obs):\n    raise ValueError('no')\n", "--episodes", "2"
    )
    assert status == 0, capsys.readouterr().err
    body = json.loads((out / "controller.json").read_text())
    assert body["rides"]["ended"] == ["error", "error"]
    assert body["timing"]["step_calls"] == 0
    assert body["timing"]["mean_step_seconds"] is None
    assert body["timing"]["max_step_seconds"] == 0.0
    assert body["evaluation"]["lengths"] == [0, 0]


def test_the_step_times_of_the_account_are_the_mean_and_the_longest_over_the_episodes(
    tmp_path, waived, capsys, monkeypatch
):
    real = ce.read_ride

    def timed(*a):
        # Without a limits file the child's rides are read as ones no limits can have ended.
        assert a[4:] == ("apply", None)
        told = real(*a)
        told[0].update(step_seconds=2.0, max_step_seconds=0.5)
        told[1].update(step_seconds=4.0, max_step_seconds=0.25)
        return told

    monkeypatch.setattr(ce, "read_ride", timed)
    out, status = job(tmp_path, PD, "--episodes", "2", "--max-steps", "5")
    assert status == 0, capsys.readouterr().err
    timing = json.loads((out / "controller.json").read_text())["timing"]
    assert timing["step_calls"] == 10
    assert timing["mean_step_seconds"] == pytest.approx(0.6)
    assert timing["max_step_seconds"] == 0.5


REGISTERS = """
import gymnasium
import numpy as np


class Judged(gymnasium.Env):
    observation_space = gymnasium.spaces.Box(-1.0, 1.0, (1,), np.float64)
    action_space = gymnasium.spaces.Box(-1.0, 1.0, (1,), np.float64)

    def reset(self, seed=None, options=None):
        self.t = 0
        return np.zeros(1), {}

    def step(self, action):
        self.t += 1
        return np.full(1, self.t / 10), 1.0, self.t == 3, False, {"success": bool(action[0] > 0)}


gymnasium.register(id="ControllerJudged-v0", entry_point=Judged, max_episode_steps=5)
"""


def test_the_job_rides_an_environment_a_module_given_with_import_registers_and_reads_its_verdicts(
    tmp_path, waived, capsys, monkeypatch
):
    # The module is on the path of this process and of the child: both make the environment by its id.
    (tmp_path / "mods").mkdir()
    (tmp_path / "mods" / "controller_judged_env.py").write_text(REGISTERS)
    monkeypatch.syspath_prepend(str(tmp_path / "mods"))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "mods"))
    program = "n = 0\n\ndef step(obs):\n    global n\n    n += 1\n    return [0.5 if n <= 3 else -0.5]\n"
    out, status = job(
        tmp_path, program, "--import", "controller_judged_env", "--episodes", "2",
        env="ControllerJudged-v0",
    )  # fmt: skip
    assert status == 0, capsys.readouterr().err
    body = json.loads((out / "controller.json").read_text())
    assert body["imports"] == ["controller_judged_env"]
    assert body["composition"]["params"]["imports"] == ["controller_judged_env"]
    assert body["rides"]["ended"] == ["terminated", "terminated"]
    # The environment's own flag, under the name `success`, read from the replay's last info.
    assert body["evaluation"]["successes"] == [True, False]
    assert body["evaluation"]["success_rate"] == 0.5
    assert body["success_from"] == "info"
    assert body["composition"]["params"]["judge"] == "env"


def _ends_cases():
    """packages/embodied/test/fixtures/controller-ends.json: the cases controller.ts decides too."""
    root = Path(__file__).resolve().parents[2]
    return json.loads(
        (root / "packages/embodied/test/fixtures/controller-ends.json").read_text(
            encoding="utf-8"
        )
    )["cases"]


def test_how_a_ride_ended_is_held_to_the_rules_the_reader_holds_it_to_case_by_case(
    tmp_path,
):
    cases = _ends_cases()
    assert any(c["wrong"] is None for c in cases)
    assert any(c["wrong"] is not None for c in cases)
    arrays = {"commanded_0": np.zeros((3, 1)), "source_0": np.zeros(3, np.int8)}
    one = {
        "digest": "ab", "overruns": 0, "dropped": 0, "calls": 3, "step_seconds": 0.5, "max_step_seconds": 0.4,
    }  # fmt: skip
    np.savez(tmp_path / "ride.npz", **arrays)
    for c in cases:
        ended, reason, mode = c["ended"], c["reason"], c["limits_mode"]
        assert ce.end_error(ended, reason, mode) == c["wrong"], c
        # The same case as what a child left: read only when nothing is wrong with it.
        (tmp_path / "ride.json").write_text(
            json.dumps([{**one, "ended": ended, "reason": reason}])
        )
        if c["wrong"] is None:
            (told,) = ce.read_ride(tmp_path, 1, 1, 4, "apply", mode)
            assert (told["ended"], told["reason"]) == (ended, reason)
            continue
        with pytest.raises(ce.SandboxError) as refused:
            ce.read_ride(tmp_path, 1, 1, 4, "apply", mode)
        if re.match("the reason does not go|the end is limits", c["wrong"]):
            assert str(refused.value) == f"episode 0: {c['wrong']}"


@pytest.mark.parametrize(
    "told, why",
    [
        ({"reason": None}, "episode 0: the reason does not go with the end error"),
        ({"reason": ""}, "episode 0: the reason is neither null nor text"),
        (
            {"ended": "limits"},
            "episode 0: the end is limits without limits that refuse",
        ),
    ],
)
def test_the_job_writes_no_account_its_own_reader_would_refuse(
    tmp_path, waived, capsys, monkeypatch, told, why
):
    """Whatever got past the reading of the child's files: the account is held to the same rules as it is
    written, so the job cannot exit 0 on one ``readRun`` rejects."""
    real = ce.read_ride

    def tampered(*a):
        rides = real(*a)
        rides[0].update(told)
        return rides

    monkeypatch.setattr(ce, "read_ride", tampered)
    out, status = job(tmp_path, "def step(obs):\n    raise ValueError('no')\n")
    err = capsys.readouterr().err
    assert status == 1 and not out.exists(), err
    assert err == f"controller_exec: {why}\n"


def test_what_the_child_can_leave_is_within_what_the_job_bounds_before_it_rides(
    tmp_path,
):
    # The arrays as the child names them, full and empty, with their headers.
    for episodes, ticks, size in [(1, 0, 1), (3, 0, 7), (120, 1, 1), (2, 500, 6)]:
        arrays = {}
        for e in range(episodes):
            arrays[f"commanded_{e}"] = np.zeros((ticks, size))
            arrays[f"source_{e}"] = np.zeros(ticks, np.int8)
        file = io.BytesIO()
        np.savez(file, **arrays)
        left = len(file.getvalue())
        assert left <= ce.ride_bytes(episodes, ticks, size), (episodes, ticks, size)
        # Not by much: the bound is the numbers and at most 512 bytes an array.
        assert ce.ride_bytes(episodes, ticks, size) - left < episodes * 2 * 512
    # The longest entry an episode can leave: a full reason of characters JSON writes as two escapes each.
    ep, timing = _ride(
        Counter(),
        ce.Program(lambda obs: (_ for _ in ()).throw(ValueError("\U0001f600" * 2000))),
    )
    assert len(ep.reason) == ce.REASON_CHARS + 3
    entry = {
        "ended": "max_steps", "reason": ep.reason, "digest": ep.digest, "overruns": 10**8, "dropped": 10**8,
        "calls": 10**8, "step_seconds": 1.2345678901234567e-05, "max_step_seconds": 1.2345678901234567e-05,
    }  # fmt: skip
    for episodes in (1, 2, 50):
        assert len(json.dumps([entry] * episodes)) <= ce.summary_bytes(episodes)
    assert ce.EPISODE_SUMMARY_BYTES - len(json.dumps(entry)) < 400
    # A job of the most episodes the summary allows is within it, and one more is not.
    most = (ce.SUMMARY_BYTES - 2) // ce.EPISODE_SUMMARY_BYTES
    assert ce.summary_bytes(most) <= ce.SUMMARY_BYTES < ce.summary_bytes(most + 1)
    assert most >= 1000


def test_the_job_refuses_what_it_cannot_ride(tmp_path, waived, capsys, monkeypatch):
    def refused(why, program=PD, *extra, **kw):
        out, status = job(tmp_path, program, *extra, **kw)
        err = capsys.readouterr().err
        assert status == 1 and not out.exists(), err
        assert why in err, err
        assert err.startswith("controller_exec: ")

    def no_child(*a, **k):
        raise AssertionError("a child was started")

    with monkeypatch.context() as m:
        m.setattr(subprocess, "Popen", no_child)
        refused("defines `step` 0 times", "def control(obs):\n    return 0\n")
        refused("imports 'subprocess'", "import subprocess\n" + PD)
        refused("--hz must be > 0", PD, hz="0")
        refused("--hz must be > 0", PD, hz="nan")
        refused("--late must be one of apply, drop", PD, "--late", "skip")
        refused("--episodes must be >= 1", PD, "--episodes", "0")
        refused("--seed must be from 0 to", PD, "--seed", "-1")
        refused("--seed must be from 0 to", PD, "--seed", str(2**53))
        refused("--max-steps must be >= 1", PD, "--max-steps", "0")
        refused("--timeout must be > 0", PD, "--timeout", "0")
        refused("--kwargs must be a JSON object", PD, "--kwargs", "[1]")
        refused("--kwargs is not JSON", PD, "--kwargs", "{g: 1}")
        refused("--limits-mode needs --limits FILE", PD, "--limits-mode", "clamp")
        refused("NoSuchEnv", PD, env="NoSuchEnv-v0")
        limits = tmp_path / "lim.json"
        limits.write_text('{"action_high": 1}')
        refused("--limits holds Box actions", PD, "--limits", str(limits))
        limits.write_text('{"max_linear_mps": 1}')
        refused(
            "--limits sets max_linear_mps",
            FULL,
            "--limits",
            str(limits),
            env="Pendulum-v1",
        )
        refused(
            "No such file",
            FULL,
            "--limits",
            str(tmp_path / "none.json"),
            env="Pendulum-v1",
        )
        # The copy kept beside the account is the file the bounds were read from, or the job stops.
        limits.write_text('{"action_high": 1}')
        with m.context() as changed:
            real = ce.load_limits

            def loaded_then_edited(path, **kw):
                out = real(path, **kw)
                limits.write_text('{"action_high": 2}')
                return out

            changed.setattr(ce, "load_limits", loaded_then_edited)
            refused(
                "lim.json changed while it was read",
                FULL,
                "--limits",
                str(limits),
                env="Pendulum-v1",
            )
        counter = f"{__name__}:make_counter"
        refused("names no step limit of its own: give --max-steps", FULL, env=counter)
        refused("more than a job reads back", PD, "--episodes", "100000")
        # The actions alone would fit; with the headers of the 2000 arrays they do not.
        assert 1000 * 3728 * 9 <= ce.RIDE_BYTES < ce.ride_bytes(1000, 3728, 1)
        refused(
            "1000 episodes of up to 3728 ticks are more than a job reads back",
            PD,
            "--episodes",
            "1000",
            "--max-steps",
            "3728",
        )
        # Short rides whose actions are small: their summary is what does not fit, and is refused as early.
        assert ce.ride_bytes(6000, 10, 1) < ce.RIDE_BYTES
        refused(
            "the summary of 6000 episodes can be more than a job reads back",
            PD,
            "--episodes",
            "6000",
            "--max-steps",
            "10",
        )
        (tmp_path / "big.py").write_text(PD + "#" * ce.sandbox.PROGRAM_BYTES)
        status = ce.main(
            ["--env", "CartPole-v1", "--controller", str(tmp_path / "big.py"), "--hz", "50", "--out", str(tmp_path / "out")]
        )  # fmt: skip
        assert status == 1 and "at most 65536 are taken" in capsys.readouterr().err
    # A program that never answers is ended with its child at the timeout, and leaves no account.
    refused(
        "the ride did not finish within 1.5 s",
        "def step(obs):\n    while True:\n        pass\n",
        "--timeout",
        "1.5",
    )
    # A program that fails as it loads never rides: the child's reason is the job's.
    refused(
        "the ride exited 1: ZeroDivisionError: division by zero", "x = 1 / 0\n" + PD
    )


def test_a_ride_that_does_not_replay_is_refused_and_leaves_nothing(
    tmp_path, waived, capsys, monkeypatch
):
    real = ce.read_ride

    def tampered(*a):
        told = real(*a)
        told[0]["commanded"][3] = 1 - told[0]["commanded"][3]
        return told

    monkeypatch.setattr(ce, "read_ride", tampered)
    out, status = job(tmp_path, PD)
    err = capsys.readouterr().err
    assert status == 1 and not out.exists()
    assert "episode 0 did not replay outside the sandbox" in err
    assert "not deterministic under its seed, or the program reached into it" in err


def _left(tmp_path, arrays, summary):
    np.savez(tmp_path / "ride.npz", **arrays)
    (tmp_path / "ride.json").write_text(json.dumps(summary))
    return ce.read_ride(tmp_path, 1, 1, 4)


def test_what_the_child_left_is_read_as_data_and_checked(tmp_path):
    good = {"commanded_0": np.zeros((3, 1)), "source_0": np.array([0, 1, 2], np.int8)}
    one = {
        "ended": "truncated", "reason": None, "digest": "ab", "overruns": 1, "dropped": 0, "calls": 2,
        "step_seconds": 0.5, "max_step_seconds": 0.4,
    }  # fmt: skip
    (told,) = _left(tmp_path, good, [one])
    assert told["commanded"].shape == (3, 1) and told["sources"].tolist() == [0, 1, 2]
    assert {k: told[k] for k in one} == one
    for arrays, summary, why in [
        (good, [], "not a list of 1 episodes"),
        (good, [one, one], "not a list of 1 episodes"),
        ({"commanded_0": good["commanded_0"]}, [one], "the ride has arrays"),
        ({**good, "extra": np.zeros(1)}, [one], "the ride has arrays"),
        ({**good, "commanded_0": np.zeros((3, 2))}, [one], "episode 0's actions are"),
        ({**good, "commanded_0": np.zeros((5, 1)), "source_0": np.zeros(5, np.int8)}, [one], "episode 0's actions"),
        ({**good, "commanded_0": np.full((3, 1), np.nan)}, [one], "episode 0's actions are"),
        ({**good, "commanded_0": np.zeros((3, 1), np.int64)}, [one], "episode 0's actions are"),
        ({**good, "source_0": np.array([0, 1, 3], np.int8)}, [one], "sources are not one of 0, 1, 2"),
        ({**good, "source_0": np.array([0, 1], np.int8)}, [one], "sources are not one of 0, 1, 2"),
        ({**good, "source_0": np.zeros(3)}, [one], "sources are not one of 0, 1, 2"),
        (good, [{**one, "ended": "bored"}], "does not say how it ended"),
        (good, [{**one, "reason": 3}], "reason is not text"),
        (good, [{**one, "digest": None}], "no digest"),
        (good, [{**one, "overruns": -1}], "overruns is not a count"),
        (good, [{**one, "calls": True}], "calls is not a count"),
        (good, [{**one, "step_seconds": "fast"}], "step_seconds is not a time"),
        (good, [{**one, "max_step_seconds": -1.0}], "max_step_seconds is not a time"),
    ]:  # fmt: skip
        with pytest.raises(ce.SandboxError, match=why):
            _left(tmp_path, arrays, summary)
    # The child's counts agree with its ticks, under the late rule it rode by.
    fresh = {**good, "source_0": np.zeros(3, np.int8)}
    for arrays, over, late, ok in [
        (good, {"overruns": 0}, "apply", False),
        (fresh, {"overruns": 0}, "apply", True),
        (good, {"overruns": 3, "calls": 2}, "apply", False),
        (good, {"dropped": 1}, "apply", False),
        (
            {**good, "source_0": np.array([0, 1, 1], np.int8)},
            {"dropped": 2, "overruns": 1},
            "drop",
            False,
        ),
        (good, {"dropped": 1}, "drop", False),
        (
            {**good, "source_0": np.array([2, 1, 0], np.int8)},
            {"dropped": 1},
            "drop",
            True,
        ),
        (
            {**good, "source_0": np.array([0, 1, 1], np.int8)},
            {"dropped": 1},
            "drop",
            True,
        ),
    ]:
        np.savez(tmp_path / "ride.npz", **arrays)
        (tmp_path / "ride.json").write_text(json.dumps([{**one, **over}]))
        if ok:
            ce.read_ride(tmp_path, 1, 1, 4, late)
        else:
            with pytest.raises(ce.SandboxError, match="counts do not agree"):
                ce.read_ride(tmp_path, 1, 1, 4, late)
    (tmp_path / "ride.json").write_text("{")
    with pytest.raises(ce.SandboxError, match="the ride summary is not JSON"):
        ce.read_ride(tmp_path, 1, 1, 4)
    (tmp_path / "ride.json").write_text(json.dumps([one]))
    (tmp_path / "ride.npz").write_bytes(b"not a zip")
    with pytest.raises(ce.SandboxError, match="not readable as arrays"):
        ce.read_ride(tmp_path, 1, 1, 4)
    (tmp_path / "ride.npz").unlink()
    with pytest.raises(ce.SandboxError, match="the child wrote no ride"):
        ce.read_ride(tmp_path, 1, 1, 4)
