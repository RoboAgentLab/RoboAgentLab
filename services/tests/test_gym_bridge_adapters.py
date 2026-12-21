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

"""The gym bridge's adapters (robots/gym_bridge/adapters): an external environment class behind the Gymnasium
calls, served by the bridge and ridden by a controller program, over a stand-in ride; and the drone adapter
(adapters/jev_drone.py) over stand-in world, guidance and pilot layers."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from pi_embodied_services.components.limits import Limits
from pi_embodied_services.robots.gym_bridge import env_server as gb
from pi_embodied_services.robots.gym_bridge.adapters import (
    Box,
    EnvAdapter,
    flatten,
    named,
)
from pi_embodied_services.robots.gym_bridge.adapters import jev_drone as jd
from pi_embodied_services.utils import code_exec
from pi_embodied_services.utils import controller_exec as ce

JOINTS = ("hip", "knee")


class Ride:
    """A stand-in for a repository's own environment class, with none of the Gymnasium calls: a rider leans by
    the sum of its joint targets and rolls at the throttle; it falls past a lean of 1 and finishes at 2 m."""

    def __init__(self, wind: float = 0.0):
        self.wind = wind
        self.commands: list = []
        self.closed = False

    def start(self, seed):
        self.t, self.x = 0.0, 0.0
        self.lean = 0.0 if seed is None else 0.01 * (seed % 5)
        return self.observe()

    def observe(self):
        return {
            "time": self.t,
            "lean": self.lean,
            "joints": {"hip": [self.lean, 0.0], "knee": [0.5, 0.0]},
            "outcome": "riding",
        }

    def step(self, targets: dict, throttle: float):
        self.commands.append((dict(targets), throttle))
        self.t += 0.05
        self.x += 0.05 * throttle
        self.lean += self.wind + 0.1 * sum(targets.values())
        return self.observe()

    def shutdown(self):
        self.closed = True


class RideAdapter(EnvAdapter):
    """The stand-in ride as the bridge takes it: the action is the joint targets then the throttle."""

    KEYS = ("time", "lean", "joints.hip", "joints.knee")

    def __init__(
        self, wind: float = 0.0, max_steps: int | None = 100, shy: bool = False
    ):
        super().__init__(max_steps)
        self.ride = Ride(wind)
        self.action_space = Box([-1.0, -1.0, 0.0], [1.0, 1.0, 6.0], 3)
        #: A shy ride says nothing of success on an odd seed.
        self.shy, self.quiet = shy, False

    def begin(self, seed):
        self.quiet = self.shy and bool((seed or 0) % 2)
        return self.ride.start(seed), {"is_success": False}

    def advance(self, action):
        raw = self.ride.step(named(action[:2], JOINTS), float(action[2]))
        fell, done = abs(raw["lean"]) > 1.0, self.ride.x >= 2.0
        info = {} if self.quiet else {"is_success": done and not fell}
        return raw, -abs(raw["lean"]), fell or done, info

    def observe(self, raw):
        return flatten(raw, self.KEYS)

    def shut(self):
        self.ride.shutdown()


def make_ride(wind: float = 0.0, max_steps: int | None = 100, shy: bool = False):
    return RideAdapter(wind, max_steps, shy)


#: Lean back against the lean, at full throttle.
BALANCE = "def step(obs):\n    return [-4.0 * obs[1], 0.0, 6.0]\n"


def test_an_adapter_turns_the_external_observation_and_command_into_the_gymnasium_calls():
    env = make_ride(wind=0.01)
    obs, info = env.reset(seed=7)
    assert obs.tolist() == [0.0, 0.02, 0.02, 0.0, 0.5, 0.0] and info == {
        "is_success": False
    }
    obs, reward, terminated, truncated, info = env.step([0.5, -0.25, 3.0])
    # The flat action reached the ride as its own command: targets by joint name, and the throttle.
    assert env.ride.commands == [({"hip": 0.5, "knee": -0.25}, 3.0)]
    assert obs == pytest.approx([0.05, 0.055, 0.055, 0.0, 0.5, 0.0])
    assert (reward, terminated, truncated) == (pytest.approx(-0.055), False, False)
    assert info == {"is_success": False} and isinstance(reward, float)
    assert env.unwrapped is env and env.spec.max_episode_steps == 100
    env.close()
    assert env.ride.closed


def test_an_adapter_refuses_a_step_that_is_no_step_of_the_episode():
    env = make_ride(max_steps=2)
    with pytest.raises(RuntimeError, match=r"step\(\) before reset\(\)"):
        env.step([0, 0, 0])
    env.reset(seed=0)
    for action, why in [
        ([0, 0], "the action has 2 numbers, not 3"),
        ([0, 0, float("nan")], "not finite"),
        ([0, 0, 0, 0], "the action has 4 numbers, not 3"),
    ]:
        with pytest.raises(ValueError, match=why):
            env.step(action)
    assert env.ride.commands == []
    assert env.step([0, 0, 0])[2:4] == (False, False)
    # The step cap truncates an episode the ride does not end itself.
    assert env.step([0, 0, 0])[2:4] == (False, True)
    with pytest.raises(RuntimeError, match="after the episode ended"):
        env.step([0, 0, 0])
    # A fall terminates it, and is no truncation even when it comes on the cap's own step (the 7th here).
    env = make_ride(max_steps=7)
    env.reset(seed=0)
    ends = [env.step([1, 0.5, 0])[2:4] for _ in range(7)]
    assert ends[-1] == (True, False) and ends[:-1] == [(False, False)] * 6
    with pytest.raises(RuntimeError, match="after the episode ended"):
        env.step([0, 0, 0])
    # A reset starts the count again.
    env.reset(seed=0)
    assert env.step([0, 0, 0])[2:4] == (False, False)
    with pytest.raises(ValueError, match="max_steps must be >= 1"):
        make_ride(max_steps=0)
    # Without a cap the episode is the ride's to end, and the bridge is told there is no limit.
    env = make_ride(max_steps=None)
    env.reset()
    assert env.spec.max_episode_steps is None
    assert [env.step([0, 0, 0])[3] for _ in range(150)] == [False] * 150


def test_the_shared_pieces_flatten_name_and_bound():
    obs = {"a": 1, "b": {"c": [2, 3], "d": np.array([[4.0], [5.0]])}}
    assert flatten(obs, ["b.d", "a", "b.c"]).tolist() == [4, 5, 1, 2, 3]
    assert flatten(obs, []).tolist() == []
    for key in ("z", "b.z", "a.c"):
        with pytest.raises(KeyError, match=f"the observation has no '{key}'"):
            flatten(obs, [key])
    assert named(np.array([1, 2]), JOINTS) == {"hip": 1.0, "knee": 2.0}
    with pytest.raises(ValueError, match="the action has 3 numbers for 2 names"):
        named([1, 2, 3], JOINTS)
    box = Box(-1.0, [1.0, 2.0], 2)
    assert (box.low.tolist(), box.high.tolist(), box.shape) == ([-1, -1], [1, 2], (2,))
    # The bridge reads the space as a Box of its own.
    assert gb.space_info(box) == {
        "type": "box", "shape": [2], "size": 2, "dtype": "float32", "low": [-1.0, -1.0], "high": [1.0, 2.0],
    }  # fmt: skip
    with pytest.raises(ValueError, match="low is above its high"):
        Box(1.0, 0.0, 1)
    with pytest.raises(ValueError, match="at least one element"):
        Box(0.0, 1.0, 0)
    assert repr(box) == "Box([-1.0, -1.0], [1.0, 2.0], (2,), float32)"
    base = EnvAdapter()
    with pytest.raises(NotImplementedError):
        base.reset()
    assert base.observe({"x": 1}) == {"x": 1}


def test_the_bridge_serves_an_adapter_named_as_module_callable():
    facade = gb.GymBridgeFacade(
        env=f"{__name__}:make_ride", kwargs={"wind": 0.0}, render=False
    )
    meta = facade.get_env_meta()
    assert meta["env"] == f"{__name__}:make_ride"
    assert facade.state()["state"]["obs"] == pytest.approx([0, 0, 0, 0, 0.5, 0])
    out, reward, terminated, truncated, _ = facade.step([0.5, 0.0, 6.0])
    assert out["state"]["obs"] == pytest.approx([0.05, 0.05, 0.05, 0, 0.5, 0])
    assert reward == pytest.approx(-0.05) and out["success"] is False
    with pytest.raises(ValueError, match=r"action\[2\] = 7 is outside \[0, 6\]"):
        facade.step([0.0, 0.0, 7.0])
    # The ride's own flag is the verdict: 2 m at 0.3 m a step.
    for _ in range(6):
        out, _, terminated, _, _ = facade.step([-0.1, 0.0, 6.0])
    assert out["success"] is True and terminated is True
    assert facade.verdict()["rule"] == "info:is_success"
    facade.close()


def test_a_controller_program_rides_an_adapter(tmp_path, monkeypatch):
    env = make_ride(wind=0.05)
    space = gb.space_info(env.action_space)
    ep, _ = ce.ride(
        env, space, ce.load_program(BALANCE), seed=3, period=0.05, max_steps=100
    )
    assert (ep.ended, ep.success(), ep.ticks) == ("terminated", True, 7)
    still, _ = ce.ride(
        env,
        space,
        ce.Program(lambda obs: [0.0, 0.0, 0.0]),
        seed=3,
        period=0.05,
        max_steps=100,
    )
    assert (still.ended, still.success()) == ("terminated", False)

    # The job end to end: the child imports this module as the bridge would, by its name.
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).parent))
    monkeypatch.setenv(code_exec.ALLOW_UNISOLATED_ENV, "1")
    monkeypatch.setattr(code_exec, "sandbox_uid", lambda: None)
    (tmp_path / "c.py").write_text(BALANCE)
    out = tmp_path / "out"
    status = ce.main(
        ["--env", f"{__name__}:make_ride", "--kwargs", '{"wind": 0.05}', "--controller", str(tmp_path / "c.py"),
         "--hz", "20", "--out", str(out), "--episodes", "2", "--seed", "3"]
    )  # fmt: skip
    assert status == 0
    body = json.loads((out / "controller.json").read_text())
    assert body["evaluation"]["successes"] == [True, True]
    assert (body["evaluation"]["success_rate"], body["success_from"]) == (1.0, "info")
    assert body["evaluation"]["lengths"] == [7, 7] and body["max_steps"] == 100
    assert body["rides"]["ended"] == ["terminated", "terminated"]
    assert body["composition"]["robot"] == f"gym:{__name__}:make_ride"
    assert body["composition"]["params"]["judge"] == "env"
    assert body["spaces"]["action"]["high"] == [1.0, 1.0, 6.0]

    # A ride the environment did not judge leaves the job without a rate, and its verdict as none.
    status = ce.main(
        ["--env", f"{__name__}:make_ride", "--kwargs", '{"wind": 0.05, "shy": true}', "--controller",
         str(tmp_path / "c.py"), "--hz", "20", "--out", str(tmp_path / "shy"), "--episodes", "2", "--seed", "3"]
    )  # fmt: skip
    assert status == 0
    body = json.loads((tmp_path / "shy" / "controller.json").read_text())
    assert body["evaluation"]["successes"] == [None, True]
    assert (body["evaluation"]["success_rate"], body["success_from"]) == (None, "info")
    assert body["kwargs"] == {"wind": 0.05, "shy": True}


# ---- the drone adapter over stand-in layers ----

#: The stand-in course: a beam at 3 m that only a drone at 2 m or higher passes, the goal just short of 6 m (the
#: third window at 5 m/s passes it on its last tick).
BEAM, CLEAR, GOAL = 3.0, 2.0, 5.95


class StubWorld:
    """A stand-in world at 500 Hz: the motors are a velocity (forward, sideways, up) the drone takes at once. A
    drone below the beam's top stops at the beam, which counts one collision. ``diverge_at`` steps into an episode
    its state stops being finite."""

    dt = 0.002

    def __init__(self, diverge_at: int | None = None):
        self.diverge_at = diverge_at
        self.resets: list = []
        self.closed = False
        self.steps = 0

    def reset(self, seed):
        self.resets.append(seed)
        self.pos = np.array([0.0, 0.1 * ((seed or 0) % 3), 1.5])
        self.vel = np.zeros(3)
        self.steps, self.hits = 0, 0

    def step(self, motors):
        self.steps += 1
        self.vel = np.array(motors, dtype=float)
        new = self.pos + self.dt * self.vel
        if self.pos[0] < BEAM <= new[0] and new[2] < CLEAR:
            self.hits += 1
        if new[2] < CLEAR and self.pos[0] <= BEAM:
            new[0] = min(new[0], BEAM)
        self.pos = new
        if self.diverge_at is not None and self.steps >= self.diverge_at:
            self.pos = np.array([math.nan, 0.0, 0.0])

    def state(self):
        return {
            "position": self.pos,
            "velocity": self.vel,
            "yaw": 0.0,
            "beam_ahead_m": BEAM - self.pos[0],
        }

    def progress(self):
        return float(self.pos[0])

    def collisions(self):
        return self.hits

    def frame(self):
        return np.full((8, 12, 3), 7, dtype=np.uint8)

    def close(self):
        self.closed = True


class StubGuidance:
    """A stand-in guidance at 50 Hz: 5 m/s ahead under hold_course, the same while climbing at 2.5 m/s, nothing
    under brake, and straight at the point under go_to (when it takes waypoints)."""

    period = 0.02

    def __init__(self, waypoints: bool = False):
        self.commands = (*jd.MANEUVERS, jd.GO_TO) if waypoints else jd.MANEUVERS
        self.given: list = []
        self.asked: list = []
        self.reset()

    def reset(self):
        self.held, self.point = "brake", None

    def command(self, name, waypoint):
        self.given.append((name, waypoint))
        self.held, self.point = name, waypoint

    def setpoint(self, state):
        self.asked.append(self.held)
        if self.held == "hold_course":
            return (5.0, 0.0, 0.0)
        if self.held == "climb":
            return (5.0, 0.0, 2.5)
        if self.held == jd.GO_TO:
            to = np.array(self.point) - state["position"]
            far = float(np.linalg.norm(to))
            return (
                tuple(to / far * min(5.0, far / self.period))
                if far > 1e-9
                else (0.0, 0.0, 0.0)
            )
        return (0.0, 0.0, 0.0)


class StubPilot:
    """A stand-in pilot: the setpoint is the motor command."""

    def __init__(self):
        self.calls = 0

    def reset(self):
        self.calls = 0

    def motors(self, state, setpoint):
        self.calls += 1
        return list(setpoint)


def drone(waypoints: bool = False, diverge_at: int | None = None, **options):
    rig = jd.Rig(StubWorld(diverge_at), StubGuidance(waypoints), StubPilot())
    return jd.JevDroneEnv(rig, **{"goal_m": GOAL, "episode_s": 2.0, **options}), rig


HOLD, CLIMB, BRAKE = (
    float(jd.MANEUVERS.index(n)) for n in ("hold_course", "climb", "brake")
)


def test_a_drone_step_is_one_guidance_command_held_for_one_window():
    env, rig = drone()
    obs, info = env.reset(seed=4)
    assert rig.world.resets == [4]
    assert sorted(obs) == [
        "beam_ahead_m", "collisions", "command", "position", "progress_m", "time_s", "velocity", "yaw",
    ]  # fmt: skip
    assert obs["position"].tolist() == pytest.approx([0.0, 0.1, 1.5])
    assert (obs["command"].tolist(), obs["time_s"].tolist()) == ([-1], [0.0])
    assert info["is_success"] is False and info["guidance_ticks"] == 0
    # The space is the command alone when the guidance takes no waypoint: six maneuvers, by position.
    assert gb.space_info(env.action_space) == {
        "type": "box", "shape": [1], "size": 1, "dtype": "float32", "low": [0.0], "high": [5.0],
    }  # fmt: skip
    obs, reward, terminated, truncated, info = env.step([HOLD])
    # One window: 0.4 s, 20 guidance ticks, 10 world steps each; 5 m/s ahead makes 2 m.
    assert rig.guidance.given == [("hold_course", None)]
    assert rig.guidance.asked == ["hold_course"] * 20
    assert (rig.world.steps, rig.pilot.calls) == (200, 200)
    assert obs["position"].tolist() == pytest.approx([2.0, 0.1, 1.5])
    assert obs["progress_m"].tolist() == pytest.approx([2.0])
    assert (obs["time_s"].tolist(), obs["command"].tolist()) == (
        pytest.approx([0.4]),
        [0],
    )
    assert reward == pytest.approx(2.0) and (terminated, truncated) == (False, False)
    assert info["command"] == "hold_course" and info["guidance_ticks"] == 20
    assert info["time_s"] == pytest.approx(0.4) and info["goal_m"] == GOAL
    # The next command replaces it for the next window, and is again held through all of it.
    env.step([BRAKE])
    assert rig.guidance.given[1:] == [("brake", None)]
    assert rig.guidance.asked[20:] == ["brake"] * 20
    assert env.timing == {
        "window_s": pytest.approx(0.4),
        "guidance_hz": pytest.approx(50.0),
        "control_hz": pytest.approx(500.0),
        "guidance_ticks_per_window": 20,
        "episode_s": pytest.approx(2.0),
        "episode_s_asked": 2.0,
        "windows_per_episode": 5,
        "clock": "simulated",
        "between_calls": "paused",
        "within_window": "command held",
    }
    assert env.action_doc.startswith(
        "element 0 is a guidance command, a whole number: 0 hold_course, 1 gap_left, 2 gap_right, 3 climb, "
        "4 brake, 5 reacquire; one action holds its command for 0.4 s of simulated flight (20 guidance ticks)"
    )
    assert "paused between actions" in env.action_doc and "go_to" not in env.action_doc
    assert env.declared_modules == ("exec/drone",)
    assert (
        env.instruction
        == "Fly the quadrotor along the obstacle course until it has passed 5.95 m."
    )
    env.close()
    assert rig.world.closed


def test_a_drone_flies_to_a_waypoint_when_its_guidance_takes_one():
    env, rig = drone(waypoints=True)
    env.reset(seed=0)
    info = gb.space_info(env.action_space)
    assert info["low"] == pytest.approx([0.0, -5.0, -8.0, 0.3]) and info["high"] == [
        6.0,
        90.0,
        8.0,
        4.0,
    ]
    assert (
        "6 go_to; elements 1 to 3 are a point x, y, z in metres, read by go_to only"
        in env.action_doc
    )
    obs, *_ = env.step([6, 1.0, 0.5, 2.5])
    assert rig.guidance.given == [("go_to", (1.0, 0.5, 2.5))]
    assert rig.guidance.asked == ["go_to"] * 20
    assert obs["position"].tolist() == pytest.approx([1.0, 0.5, 2.5])
    # A maneuver reads no point, whatever the action's other elements say.
    env.step([HOLD, 9.0, 9.0, 9.0])
    assert rig.guidance.given[-1] == ("hold_course", None)
    # Flying back loses none of the ground made: progress is the furthest point, and the way back earns nothing.
    obs, reward, *_ = env.step([6, 1.5, 0.5, 2.5])
    assert obs["position"][0] == pytest.approx(1.5)
    assert obs["progress_m"].tolist() == pytest.approx([3.0]) and reward == 0.0
    # A command between two commands is none: refused before the guidance hears of it.
    for bad in (0.5, 7.0, -1.0):
        with pytest.raises(ValueError, match="whole number from 0 to 6"):
            env.step([bad, 0.0, 0.0, 1.0])
    assert len(rig.guidance.given) == 3
    # Another box for the points.
    env, _ = drone(waypoints=True, waypoint_low=[0, -1, 1], waypoint_high=[10, 1, 3])
    assert gb.space_info(env.action_space)["high"] == [6.0, 10.0, 1.0, 3.0]


def test_a_drone_episode_ends_at_the_goal_at_its_time_or_when_the_state_is_lost():
    # hold_course alone stops at the beam: the episode runs out its 2 s (5 windows), not solved.
    env, rig = drone()
    env.reset(seed=0)
    ends = [env.step([HOLD]) for _ in range(5)]
    assert [(e[2], e[3]) for e in ends] == [(False, False)] * 4 + [(False, True)]
    assert ends[-1][4]["is_success"] is False and ends[-1][4]["collisions"] == 1
    assert ends[-1][0]["progress_m"].tolist() == pytest.approx([BEAM])
    assert ends[-1][0]["collisions"].tolist() == [1]
    assert env.spec.max_episode_steps == 5
    with pytest.raises(RuntimeError, match="after the episode ended"):
        env.step([HOLD])
    # Over the beam and on: the course's own success, on the tick the drone passed the goal, not at the window's end.
    env, rig = drone()
    env.reset(seed=0)
    env.step([CLIMB])
    assert env.step([HOLD])[2:4] == (False, False)
    obs, reward, terminated, truncated, info = env.step([HOLD])
    assert (terminated, truncated, info["is_success"]) == (True, False, True)
    assert info["guidance_ticks"] == 20 and obs["progress_m"][0] == pytest.approx(6.0)
    assert info["collisions"] == 0
    env, rig = drone(goal_m=4.95)
    env.reset(seed=0)
    env.step([CLIMB])
    env.step([HOLD])
    *_, info = env.step([HOLD])
    assert info["is_success"] is True and info["guidance_ticks"] == 10
    assert len(rig.guidance.asked) == 50, "nothing flew after the goal"
    # The furthest point counts: braking after it loses none of it, and earns nothing.
    env, rig = drone()
    env.reset(seed=0)
    env.step([HOLD])
    assert env.step([BRAKE])[1] == 0.0
    # A simulation that diverged ends the episode unsolved, on the last state that was finite.
    env, rig = drone(diverge_at=250)
    env.reset(seed=0)
    env.step([HOLD])
    obs, _, terminated, truncated, info = env.step([HOLD])
    assert (terminated, truncated, info["is_success"]) == (True, False, False)
    assert (
        info["lost"] == "the simulation's state is no longer finite"
        and info["guidance_ticks"] == 5
    )
    assert np.all(np.isfinite(obs["position"])) and obs["progress_m"][
        0
    ] == pytest.approx(2.4)
    with pytest.raises(RuntimeError, match="after the episode ended"):
        env.step([HOLD])


def test_a_drone_refuses_a_window_its_layers_cannot_keep():
    for options, why in [
        (
            {"window_s": 0.05},
            "window_s = 0.05 is not a whole number of guidance periods of 0.02 s",
        ),
        ({"window_s": 0.01}, "not a whole number of guidance periods"),
        ({"window_s": 1e-9}, "not a whole number of guidance periods"),
        ({"window_s": 0}, "window_s must be above 0"),
        ({"window_s": "0.4"}, "window_s must be a number"),
        ({"episode_s": True}, "episode_s must be a number"),
        ({"goal_m": float("inf")}, "goal_m must be above 0"),
        ({"episode_s": 0.2}, "episode_s = 0.2 is shorter than one window of 0.4 s"),
        ({"render_mode": "human"}, "render_mode is rgb_array or none"),
    ]:
        with pytest.raises(ValueError, match=why):
            drone(**options)
    rig = jd.Rig(StubWorld(), StubGuidance(), StubPilot())
    rig.world.dt = 0.003
    with pytest.raises(
        ValueError,
        match="the guidance period 0.02 s is not a whole number of world steps",
    ):
        jd.JevDroneEnv(rig)
    rig = jd.Rig(StubWorld(), StubGuidance(), StubPilot())
    rig.guidance.commands = ("hold_course", "land")
    with pytest.raises(ValueError, match="this one names hold_course, land"):
        jd.JevDroneEnv(rig)
    # The window and the episode in other numbers: 0.1 s windows over 1 s.
    env, rig = drone(window_s=0.1, episode_s=1.0)
    assert (env.timing["guidance_ticks_per_window"], env.spec.max_episode_steps) == (
        5,
        10,
    )
    # A world whose state lacks what every drone has is refused at the reset.
    rig = jd.Rig(StubWorld(), StubGuidance(), StubPilot())
    rig.world.state = lambda: {"position": [0, 0, 1], "yaw": 0.0}
    with pytest.raises(
        ValueError, match="the world's state has no 'velocity' of 3 numbers"
    ):
        jd.JevDroneEnv(rig).reset()
    # The camera is the render frame, only when asked for.
    env, _ = drone(render_mode="rgb_array")
    assert env.render().shape == (8, 12, 3) and drone()[0].render() is None


def test_an_episode_is_whole_windows_and_its_timing_says_the_time_that_can_be_flown():
    # 1 s asked in 0.4 s windows is 2.5 windows: the third is flown whole, 1.2 s, and the timing says both.
    for asked, windows in ((1.0, 3), (0.9, 3), (1.2, 3), (1.21, 4)):
        env, _ = drone(episode_s=asked)
        assert env.spec.max_episode_steps == windows
        assert env.timing["windows_per_episode"] == windows
        assert env.timing["episode_s"] == pytest.approx(0.4 * windows)
        assert env.timing["episode_s_asked"] == asked
    env, _ = drone(episode_s=1.0, goal_m=50.0)
    env.reset(seed=0)
    ends = [env.step([BRAKE]) for _ in range(3)]
    assert [e[3] for e in ends] == [False, False, True]
    # The time flown at the truncation is the time the timing states, not the time asked for.
    assert ends[-1][4]["time_s"] == pytest.approx(env.timing["episode_s"])
    assert ends[-1][4]["time_s"] == pytest.approx(1.2)
    # The bridge serves the same numbers.
    facade = gb.GymBridgeFacade(
        env="drone", make=lambda *_: drone(episode_s=1.0)[0], render=False
    )
    meta = facade.get_env_meta()
    assert meta["env_max_steps"] == 3
    assert meta["timing"]["episode_s"] == pytest.approx(1.2)
    assert meta["timing"]["episode_s_asked"] == 1.0


class RampGuidance(StubGuidance):
    """A guidance with a state of its own: under hold_course it speeds up by 0.25 m/s a tick since its reset."""

    def reset(self):
        super().reset()
        self.ticks = 0

    def setpoint(self, state):
        self.ticks += 1
        speed = min(5.0, 0.25 * self.ticks) if self.held == "hold_course" else 0.0
        return (speed, 0.0, 0.0)


class LagPilot(StubPilot):
    """A pilot with a state of its own: the motors follow the setpoint with a lag, from rest at its reset. It
    records where the drone was at each call."""

    def reset(self):
        super().reset()
        self.last = np.zeros(3)
        self.seen: list = []

    def motors(self, state, setpoint):
        self.seen.append(float(state["position"][0]))
        self.last = 0.99 * self.last + 0.01 * np.array(setpoint)
        return super().motors(state, self.last)


@pytest.mark.parametrize(
    "guidance, pilot", [(RampGuidance, StubPilot), (StubGuidance, LagPilot)]
)
def test_a_reset_starts_the_guidance_and_the_pilot_afresh(guidance, pilot):
    rig = jd.Rig(StubWorld(), guidance(), pilot())
    env = jd.JevDroneEnv(rig, goal_m=50.0, episode_s=2.0)
    flights = []
    for _ in range(2):
        env.reset(seed=0)
        flights.append([env.step([HOLD])[0]["position"].tolist() for _ in range(2)])
    # The first flight got somewhere, and the second, from the same start, flew the same.
    assert 0.5 < flights[0][0][0] < flights[0][1][0]
    assert np.array(flights[1]) == pytest.approx(np.array(flights[0]))


def test_the_pilot_flies_on_the_worlds_state_at_each_of_its_steps():
    rig = jd.Rig(StubWorld(), StubGuidance(), LagPilot())
    env = jd.JevDroneEnv(rig, goal_m=50.0, episode_s=2.0)
    env.reset(seed=0)
    obs, *_ = env.step([HOLD])
    seen = rig.pilot.seen
    assert len(seen) == 200 and seen[0] == 0.0
    # Every call saw the world one step on: the state is read again at each of the 10 steps of a guidance tick.
    assert all(b > a for a, b in zip(seen[1:], seen[2:], strict=False))
    assert seen[-1] < obs["position"][0]


#: The package whose docs, registry and declaration state the drone's numbers.
EMBODIED = Path(__file__).resolve().parents[2] / "packages" / "embodied"


def test_the_drones_defaults_are_the_numbers_the_docs_and_the_declaration_state():
    defaults = {
        name: p.default
        for name, p in inspect.signature(jd.JevDroneEnv.__init__).parameters.items()
        if isinstance(p.default, float)
    }
    assert defaults == {"window_s": 0.4, "episode_s": 65.0, "goal_m": 77.5}
    assert (jd.GUIDANCE_PERIOD, jd.EYE_EVERY) == (0.02, 3)
    # The environment with nothing asked for, over layers at the rates the repository gives (50 Hz, 500 Hz).
    world, guidance = StubWorld(), StubGuidance()
    guidance.period = jd.GUIDANCE_PERIOD
    env = jd.JevDroneEnv(jd.Rig(world, guidance, StubPilot()))
    t = env.timing
    window, asked, flown = t["window_s"], t["episode_s_asked"], t["episode_s"]
    ticks, windows = t["guidance_ticks_per_window"], t["windows_per_episode"]
    assert (window, asked, ticks, windows) == (pytest.approx(0.4), 65.0, 20, 163)
    assert flown == pytest.approx(65.2) and env.spec.max_episode_steps == 163
    hz, control = t["guidance_hz"], t["control_hz"]
    assert (hz, control) == (pytest.approx(50.0), pytest.approx(500.0))
    goal = defaults["goal_m"]
    assert env.instruction.endswith(f"until it has passed {goal:g} m.")

    def text(path: str) -> str:
        return " ".join((EMBODIED / path).read_text().split())

    docs = text("docs/modules-and-papers.md")
    for said in (
        f"a geometric controller at {control:g} Hz (`flight.Pilot`)",
        f"guidance with a safety reflex at {hz:g} Hz (`run.Guidance`)",
        f"passed `goal_m` along it ({goal:g} m by default",
        f"after `episode_s` of flight ({asked:g} s by default) is truncated unsolved",
        f"{asked:g} s in {window:g} s windows is {windows} windows, {flown:g} s of flight",
        f"`window_s` of simulated time ({window:g} s by default, {ticks} guidance ticks)",
    ):
        assert said in docs, said
    # The eye's rate is the guidance's over a whole number of ticks: about the 15 Hz the docs give it.
    assert "a camera summary at 15 Hz (`flight.Eye`)" in docs
    assert abs(hz / jd.EYE_EVERY - 15.0) < 2.0
    # The adapter's own doc states the same episode.
    assert (
        f"{asked:g} s asked in {window:g} s windows is {windows} windows, {flown:g} s"
        in " ".join(jd.JevDroneEnv.__doc__.split())
    )
    # The declaration quotes the README's run, which the defaults are taken from; the registry's title claims the
    # window without a number, and says what is not confirmed.
    paper = json.loads(
        (EMBODIED / "src/infra/modules/papers/jev-drone.json").read_text()
    )
    also = " ".join(paper["taxonomy"]["also"])
    assert (
        f"one {asked:g} s run of the course with the model engaged ({goal:g} m" in also
    )
    assert (
        f"a {hz:g} Hz guidance layer with a safety reflex and a {control:g} Hz geometric controller"
        in also
    )
    assert paper["paper"]["sha"] == jd.COMMIT and jd.REPO.endswith(
        paper["paper"]["repo"]
    )
    registry = json.loads((EMBODIED / "src/infra/modules/registry.json").read_text())
    entries = registry["modules"] if isinstance(registry, dict) else registry
    (title,) = [m["title"] for m in entries if m["id"] == jd.MODULES[0]]
    assert "one guidance command held for a commit window of simulated time" in title
    assert "the binding to the clone's own classes not yet confirmed on a host" in title
    assert not re.search(r"\d", title.replace("PX4", ""))


def clone_at(root: Path, head: str, **files: str) -> Path:
    """A stand-in clone under ``root`` whose .git/HEAD reads ``head``, with these files beside it."""
    clone = root / jd.CLONE
    (clone / ".git").mkdir(parents=True)
    (clone / ".git" / "HEAD").write_text(head + "\n")
    for name, text in files.items():
        (clone / name.replace("__", "/")).parent.mkdir(parents=True, exist_ok=True)
        (clone / name.replace("__", "/")).write_text(text)
    return clone


PINNED = jd.COMMIT + "0" * 32
OTHER = "1" * 40


def test_the_drone_clone_is_found_under_the_weights_directory_at_the_pinned_commit(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("PI_EMBODIED_WEIGHTS", raising=False)
    assert jd.weights_dir() == tmp_path / "home" / ".cache" / "pi-embodied"
    monkeypatch.setenv("PI_EMBODIED_WEIGHTS", str(tmp_path / "w"))
    assert jd.weights_dir() == tmp_path / "w"
    where = tmp_path / "w" / "jev-drone"
    # Absent: where it goes, at which commit, and how the commit is checked.
    with pytest.raises(RuntimeError) as e:
        jd.locate()
    said = str(e.value)
    assert said.startswith(
        f"Jev_Drone's clone is not at {where}: git clone {jd.REPO} {where} && "
    )
    assert f"git -C {where} checkout 974b4737" in said and "setup.sh" in said
    assert f"reads the checked-out commit from {where / '.git'}" in said
    assert "takes only one that starts with 974b4737" in said
    # A detached checkout of the pinned commit.
    assert (
        jd.COMMIT == "974b4737"
        and clone_at(tmp_path / "w", PINNED) == where == jd.locate()
    )
    assert jd.head_commit(where) == PINNED
    # Another commit, detached or on a branch (a loose ref, a packed one).
    (where / ".git" / "HEAD").write_text(OTHER + "\n")
    with pytest.raises(
        RuntimeError,
        match=f"is at commit 111111111111, not 974b4737: git -C {where} checkout",
    ):
        jd.locate()
    (where / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    with pytest.raises(RuntimeError, match="has no commit to read"):
        jd.locate()
    (where / ".git" / "packed-refs").write_text(
        f"# pack-refs\n{OTHER} refs/heads/dev\n{PINNED} refs/heads/main\n"
    )
    assert jd.head_commit(where) == PINNED and jd.locate() == where
    (where / ".git" / "refs" / "heads").mkdir(parents=True)
    (where / ".git" / "refs" / "heads" / "main").write_text(OTHER + "\n")
    with pytest.raises(RuntimeError, match="is at commit 111111111111"):
        jd.locate()
    # A commit that only holds the pin somewhere inside is another commit.
    (where / ".git" / "HEAD").write_text("1" + jd.COMMIT + "0" * 31 + "\n")
    with pytest.raises(RuntimeError, match="is at commit 1974b4737000"):
        jd.locate()
    # A HEAD that holds the pin but no whole commit names none.
    (where / ".git" / "HEAD").write_text(jd.COMMIT + "\n")
    with pytest.raises(RuntimeError, match="has no commit to read"):
        jd.locate()
    # A folder that is no clone (an archive unpacked there) has no commit to check.
    bare = tmp_path / "bare"
    bare.mkdir()
    with pytest.raises(RuntimeError, match="has no commit to read"):
        jd.locate(bare)
    # A directory named from the home folder.
    clone_at(tmp_path / "home" / "drones", PINNED)
    assert jd.locate("~/drones/jev-drone") == tmp_path / "home" / "drones" / "jev-drone"
    # Another directory by name; a worktree's .git file names where its HEAD is.
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / ".git").write_text(f"gitdir: {where / '.git'}\n")
    (where / ".git" / "HEAD").write_text(PINNED + "\n")
    assert jd.locate(str(tree)) == tree


#: Stand-in modules with the argument lists the seam assumes of the clone's own.
FLIGHT = """
class Pilot:
    def __init__(self, model, data): ...
    def step(self, velocity, yaw): ...
class Eye:
    def __init__(self, model, data): ...
    def look(self): ...
"""
RUN = """
class Guidance:
    def __call__(self, scene, maneuver): ...
"""


@pytest.fixture
def clone_modules(monkeypatch):
    """The clone's module names are bare (flight, run): each test imports its own, and leaves none behind."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    for name in ("flight", "run"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    yield
    for name in ("flight", "run"):
        sys.modules.pop(name, None)


@pytest.mark.parametrize(
    "flight, run, why",
    [
        # The seam's assumptions hold: the next thing missing is the course itself.
        (FLIGHT, RUN, "Jev_Drone's course is not at .*world.xml"),
        (
            FLIGHT.replace("class Eye", "class Camera"),
            RUN,
            "assumes a class flight.Eye; the clone at 974b4737 has none",
        ),
        (FLIGHT, "Guidance = None", "assumes a class run.Guidance"),
        (
            FLIGHT.replace("def step(self, velocity, yaw)", "def step(self, command)"),
            RUN,
            r"assumes flight.Pilot.step\(self, velocity, yaw\), 3 arguments; at 974b4737 the signature is "
            r"\(self, command\): correct bind\(\)",
        ),
        (
            FLIGHT,
            RUN.replace(
                "(self, scene, maneuver)", "(self, scene, maneuver, risk, lost)"
            ),
            r"assumes run.Guidance.__call__\(self, scene, maneuver\), 3 arguments",
        ),
        (
            FLIGHT,
            "class Guidance:\n    def __init__(self, model): ...\n    def __call__(self, a, b): ...",
            "assumes run.Guidance\\(\\), 0 arguments",
        ),
        (
            FLIGHT.replace(
                "class Pilot:\n    def __init__(self, model, data)",
                "class Pilot:\n    def __init__(self, model)",
            ),
            RUN,
            r"assumes flight.Pilot\(model, data\), 2 arguments; at 974b4737 the signature is \(model\)",
        ),
        (
            FLIGHT.replace(
                "class Eye:\n    def __init__(self, model, data)",
                "class Eye:\n    def __init__(self, model, data, camera)",
            ),
            RUN,
            r"assumes flight.Eye\(model, data\), 2 arguments; at 974b4737 the signature is "
            r"\(model, data, camera\)",
        ),
        (
            FLIGHT.replace("def look(self)", "def look(self, frame)"),
            RUN,
            r"assumes flight.Eye.look\(self\), 1 argument; at 974b4737 the signature is \(self, frame\)",
        ),
        # A method the class does not define: a class is callable itself (it constructs), which is not the
        # guidance's own call, and a missing step or look is refused in the seam's words too.
        (
            FLIGHT,
            "class Guidance:\n    def steer(self, scene, maneuver): ...",
            r"assumes run.Guidance.__call__\(self, scene, maneuver\); the class at 974b4737 defines no "
            r"__call__: correct bind\(\)",
        ),
        (
            FLIGHT.replace(
                "def step(self, velocity, yaw)", "def fly(self, velocity, yaw)"
            ),
            RUN,
            r"assumes flight.Pilot.step\(self, velocity, yaw\); the class at 974b4737 defines no step",
        ),
        (
            FLIGHT.replace("def look(self)", "def see(self)"),
            RUN,
            r"assumes flight.Eye.look\(self\); the class at 974b4737 defines no look",
        ),
        # A method a base class of the clone defines is the class's own.
        (
            FLIGHT,
            "class Base:\n    def __call__(self, scene, maneuver): ...\nclass Guidance(Base): ...",
            "Jev_Drone's course is not at .*world.xml",
        ),
    ],
)
def test_the_seam_refuses_a_clone_whose_classes_are_not_the_ones_it_assumes(
    tmp_path, clone_modules, flight, run, why
):
    clone = clone_at(tmp_path, PINNED, **{"flight.py": flight, "run.py": run})
    with pytest.raises(jd.Refusal, match=why):
        jd.bind(clone, False)


def test_a_module_of_the_clones_name_from_elsewhere_is_refused(tmp_path, clone_modules):
    clone = clone_at(tmp_path / "a", PINNED, **{"flight.py": FLIGHT})
    other = clone_at(tmp_path / "b", PINNED, **{"flight.py": FLIGHT})
    assert Path(jd.clone_module(clone, "flight").__file__).parent == clone.resolve()
    assert sys.path[0] == str(clone.resolve())
    with pytest.raises(
        RuntimeError,
        match="the module 'flight' was imported from .*, not from Jev_Drone's clone at",
    ):
        jd.clone_module(other, "flight")


@pytest.fixture
def stub_rig(tmp_path, monkeypatch):
    """The pinned stand-in clone under a temporary weights directory, bound to the stand-in layers: what the
    bridge serves under the adapter's own name. Yields the rigs it built."""
    monkeypatch.setenv("PI_EMBODIED_WEIGHTS", str(tmp_path / "w"))
    clone = clone_at(tmp_path / "w", PINNED)
    rigs: list = []

    def bind(path, render):
        assert path == clone
        rigs.append((jd.Rig(StubWorld(), StubGuidance(), StubPilot()), render))
        return rigs[-1][0]

    monkeypatch.setattr(jd, "bind", bind)
    return rigs


def test_the_bridge_serves_the_drone_with_its_modules_its_timing_and_the_limits(
    stub_rig,
):
    kwargs = {"goal_m": GOAL, "episode_s": 2.0, "render_mode": "rgb_array"}
    facade = gb.GymBridgeFacade(env=jd.ENV, kwargs=kwargs, embodiment="drone")
    meta = facade.get_env_meta()
    assert (
        meta["env"] == "pi_embodied_services.robots.gym_bridge.adapters.jev_drone:make"
    )
    # What the environment declares reaches the meta: the module an episode runs, and the timing rule.
    assert meta["modules"] == ["exec/drone"]
    assert (
        meta["timing"]["window_s"] == pytest.approx(0.4)
        and meta["timing"]["between_calls"] == "paused"
    )
    assert meta["timing"] == json.loads(json.dumps(meta["timing"]))
    assert meta["env_max_steps"] == 5 and meta["embodiment"] == "drone"
    assert (
        meta["instruction"]
        == "Fly the quadrotor along the obstacle course until it has passed 5.95 m."
    )
    assert meta["action_doc"].startswith(
        "1 numbers (Box [1], float32), each in [0, 5]; element 0 is a guidance command"
    )
    # The camera frame is the bridge's render camera; the state is the drone's numbers by name.
    assert meta["cameras"] == ["render"] and stub_rig[0][1] is True
    assert facade.render_camera("render").shape == (8, 12, 3)
    assert meta["state_keys"] == [
        "position", "velocity", "yaw", "beam_ahead_m", "progress_m", "time_s", "collisions", "command",
    ]  # fmt: skip
    out, reward, terminated, truncated, info = facade.step([HOLD])
    assert out["state"]["position"] == pytest.approx(
        [2.0, 0.0, 1.5]
    ) and reward == pytest.approx(2.0)
    assert (
        out["success"] is False
        and out["success_known"] is True
        and info["command"] == "hold_course"
    )
    with pytest.raises(ValueError, match=r"action\[0\] = 6 is outside \[0, 5\]"):
        facade.step([6.0])
    facade.step([CLIMB])
    out, _, terminated, _, _ = facade.step([HOLD])
    assert (out["success"], terminated, facade.verdict()["rule"]) == (
        True,
        True,
        "info:is_success",
    )
    facade.close()

    # Without rendering asked for, no camera; and the limits hold the command as they hold any action.
    only_hold = Limits({"action_low": 0, "action_high": 0})
    facade = gb.GymBridgeFacade(env=jd.ENV, kwargs={"goal_m": GOAL}, limits=only_hold)
    rig = stub_rig[-1][0]
    assert facade.get_env_meta()["cameras"] == [] and stub_rig[-1][1] is False
    with pytest.raises(
        ValueError,
        match=r"action\[0\] = 3 is outside the limits' \[0, 0\] \(--limits\)",
    ):
        facade.step([CLIMB])
    assert rig.guidance.given == [] and rig.world.steps == 0, (
        "a refused command flew nothing"
    )
    out, *_ = facade.step([HOLD])
    assert out["limits"] == {"mode": "refuse", "clamped": 0, "refused": 1}
    clamped = gb.GymBridgeFacade(
        env=jd.ENV,
        kwargs={"goal_m": GOAL},
        limits=Limits({"action_high": 0}, mode="clamp"),
    )
    out, *_ = clamped.step([CLIMB])
    assert stub_rig[-1][0].guidance.given == [("hold_course", None)]
    assert out["limits_applied"][0]["action"] == [0.0]


def test_the_bridge_refuses_the_drone_without_its_clone_or_at_another_commit(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("PI_EMBODIED_WEIGHTS", str(tmp_path / "w"))
    monkeypatch.setattr(
        jd, "bind", lambda path, render: pytest.fail("bound a clone that was refused")
    )
    with pytest.raises(
        RuntimeError, match="Jev_Drone's clone is not at .*jev-drone: git clone"
    ):
        gb.GymBridgeFacade(env=jd.ENV)
    clone_at(tmp_path / "w", OTHER)
    with pytest.raises(RuntimeError, match="is at commit 111111111111, not 974b4737"):
        gb.GymBridgeFacade(env=jd.ENV)
    with pytest.raises(RuntimeError, match="is not at .*elsewhere"):
        gb.GymBridgeFacade(env=jd.ENV, kwargs={"clone": str(tmp_path / "elsewhere")})


def test_what_an_environment_declares_of_itself_is_checked_before_it_is_passed_on():
    def bridge(**declared):
        env = make_ride()
        for name, value in declared.items():
            setattr(env, name, value)
        return gb.GymBridgeFacade(env="ride", make=lambda *_: env, render=False)

    meta = bridge().get_env_meta()
    assert meta["modules"] == [] and meta["timing"] is None
    meta = bridge(
        declared_modules=["obs/lidar:depth_scan", "exec/drone", "exec/drone"]
    ).get_env_meta()
    assert meta["modules"] == ["obs/lidar:depth_scan", "exec/drone"]
    assert bridge(declared_modules=()).get_env_meta()["modules"] == []
    assert bridge(timing={"window_s": 0.5}).get_env_meta()["timing"] == {
        "window_s": 0.5
    }
    assert bridge(timing="fast").get_env_meta()["timing"] is None
    for bad, why in [
        ("exec/drone", "declared_modules is a list of module ids, not 'exec/drone'"),
        (5, "declared_modules is a list of module ids, not 5"),
        (
            ["Exec/Drone"],
            "declares the module 'Exec/Drone', which is not <class>/<name>",
        ),
        (["drone"], "declares the module 'drone'"),
        (["exec/drone:"], "declares the module 'exec/drone:'"),
        ([None], "declares the module None"),
    ]:
        with pytest.raises(ValueError, match=why):
            bridge(declared_modules=bad)


def test_the_hold_course_ablation_runs_through_the_bridge_without_a_model(
    stub_rig, tmp_path
):
    out = tmp_path / "hold.json"
    kwargs = json.dumps({"goal_m": GOAL, "episode_s": 2.0})
    assert jd.main(["--out", str(out), "--kwargs", kwargs, "--seed", "1"]) == 0
    account = json.loads(out.read_text())
    rig = stub_rig[-1][0]
    # Every window was hold_course, given through the bridge's own step, to the episode's end at the beam.
    assert (
        rig.guidance.given == [("hold_course", None)] * 5 and rig.world.resets[-1] == 1
    )
    assert rig.world.closed
    timing = account.pop("timing")
    assert timing["window_s"] == pytest.approx(0.4) and timing["clock"] == "simulated"
    info = account.pop("info")
    assert (
        info["progress_m"] == pytest.approx(BEAM)
        and info["collisions"] == 1
        and info["is_success"] is False
    )
    assert account.pop("return") == pytest.approx(BEAM)
    assert account == {
        "env": jd.ENV,
        "kwargs": {"goal_m": GOAL, "episode_s": 2.0},
        "seed": 1,
        "planner": "scripted",
        "command": "hold_course",
        "windows": 5,
        "ended": "truncated",
        "success": False,
        "success_rule": "info:is_success",
        "limits": None,
        "modules": ["exec/drone"],
    }
    # With a limits file the account names it and the filter it ran under.
    limits = tmp_path / "limits.json"
    limits.write_text('{"action_low": 0, "action_high": 3}')
    assert (
        jd.main(["--out", str(out), "--kwargs", kwargs, "--limits", str(limits)]) == 0
    )
    account = json.loads(out.read_text())
    assert account["modules"] == ["exec/drone", "exec/safety"]
    assert account["limits"]["mode"] == "refuse"
    assert (
        account["limits"]["sha256"] == hashlib.sha256(limits.read_bytes()).hexdigest()
    )
    assert (account["limits"]["clamped"], account["limits"]["refused"]) == (0, 0)
    # A guidance that takes waypoints: hold_course with the point's lower corner, which it does not read.
    facade = gb.GymBridgeFacade(
        env="drone", make=lambda *_: drone(waypoints=True)[0], render=False
    )
    account = jd.hold_course(facade)
    assert (account["windows"], account["ended"], account["success"]) == (
        5,
        "truncated",
        False,
    )
    assert facade._env.rig.guidance.given == [("hold_course", None)] * 5


def test_the_ablation_refuses_limits_that_flew_another_command(
    stub_rig, tmp_path, capsys
):
    out = tmp_path / "hold.json"
    kwargs = json.dumps({"goal_m": GOAL, "episode_s": 2.0})
    limits = tmp_path / "limits.json"
    # Limits that clamp, and leave hold_course as it is: the account says hold_course, and that nothing was clamped.
    limits.write_text('{"action_low": 0, "action_high": 3}')
    held = ["--out", str(out), "--kwargs", kwargs, "--limits", str(limits), "--limits-mode", "clamp"]  # fmt: skip
    assert jd.main(held) == 0
    account = json.loads(out.read_text())
    assert (account["command"], account["windows"]) == ("hold_course", 5)
    assert (account["limits"]["mode"], account["limits"]["clamped"]) == ("clamp", 0)
    assert stub_rig[-1][0].guidance.given == [("hold_course", None)] * 5
    out.unlink()
    capsys.readouterr()
    # Limits whose floor is above hold_course: the filter rewrites every command to climb, which is what flew.
    limits.write_text('{"action_low": 3, "action_high": 3}')
    assert jd.main(held) == 1
    rig = stub_rig[-1][0]
    assert rig.guidance.given == [("climb", None)], "it stopped at the first window"
    assert rig.world.closed and not out.exists()
    said = capsys.readouterr()
    assert said.out == ""
    assert said.err.startswith("jev_drone: window 1 flew climb, not hold_course (")
    assert "no account is written" in said.err and said.err.count("\n") == 1
    # The same on a facade of one's own.
    facade = gb.GymBridgeFacade(
        env="drone",
        make=lambda *_: drone()[0],
        render=False,
        limits=Limits({"action_low": 4, "action_high": 4}, mode="clamp"),
    )
    with pytest.raises(jd.Refusal, match="window 1 flew brake, not hold_course"):
        jd.hold_course(facade)


def test_the_ablation_prints_the_adapters_refusal_alone_and_exits_1(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("PI_EMBODIED_WEIGHTS", str(tmp_path / "w"))
    out = tmp_path / "hold.json"
    # No clone: the one message, no traceback, no account.
    assert jd.main(["--out", str(out)]) == 1
    said = capsys.readouterr()
    where = tmp_path / "w" / "jev-drone"
    assert said.err.startswith(
        f"jev_drone: Jev_Drone's clone is not at {where}: git clone"
    )
    assert said.err.count("\n") == 1 and "Traceback" not in said.err and said.out == ""
    assert not out.exists()
    # Any other failure is not the adapter's refusal and keeps its traceback: a RuntimeError of another kind too.
    clone_at(tmp_path / "w", PINNED)
    rig = jd.Rig(StubWorld(), StubGuidance(), StubPilot())
    monkeypatch.setattr(jd, "bind", lambda path, render: rig)
    for error in (RuntimeError("the simulator stopped"), ValueError("not a number")):

        def fail(facade, error=error):
            raise error

        monkeypatch.setattr(jd, "hold_course", fail)
        with pytest.raises(type(error)) as e:
            jd.main(["--out", str(out)])
        assert e.value is error and not isinstance(e.value, jd.Refusal)
    assert capsys.readouterr().err == "" and not out.exists()


def test_the_ablations_command_line_prints_a_refusal_alone(tmp_path):
    """As ``python -m``, the file is ``__main__`` and the bridge imports it a second time: the
    refusal of a missing clone must still be caught, with no traceback."""
    import os
    import subprocess
    import sys

    env = dict(
        os.environ, PI_EMBODIED_WEIGHTS=str(tmp_path / "weights"), HOME=str(tmp_path)
    )
    out = tmp_path / "o.json"
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "pi_embodied_services.robots.gym_bridge.adapters.jev_drone",
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(Path(__file__).parent.parent),
        timeout=120,
    )
    assert done.returncode == 1 and not out.exists()
    lines = done.stderr.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("jev_drone: ")
    assert "Traceback" not in done.stderr and done.stdout == ""
