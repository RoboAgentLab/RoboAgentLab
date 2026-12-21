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
calls, served by the bridge and ridden by a controller program, over a stand-in ride."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pi_embodied_services.robots.gym_bridge import env_server as gb
from pi_embodied_services.robots.gym_bridge.adapters import (
    Box,
    EnvAdapter,
    flatten,
    named,
)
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
