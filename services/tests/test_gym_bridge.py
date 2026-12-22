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

"""The gym bridge (robots/gym_bridge/env_server.py) over stand-in environments of both gym APIs,
and over real Gymnasium environments where gymnasium is installed."""

from __future__ import annotations

import hashlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from pi_embodied_services.components import manifest as manifests
from pi_embodied_services.robots.gym_bridge import env_server as gb

# ---- stand-in spaces (the bridge reads a space by its class name) ----


class Box:
    def __init__(self, low, high, shape, dtype=np.float32):
        self.shape = tuple(shape)
        self.low = np.broadcast_to(np.asarray(low, dtype), self.shape)
        self.high = np.broadcast_to(np.asarray(high, dtype), self.shape)
        self.dtype = np.dtype(dtype)


class Discrete:
    def __init__(self, n, start=0):
        self.n, self.start = n, start


class MultiDiscrete:
    def __init__(self, nvec, start=0):
        self.nvec, self.start = np.asarray(nvec), start


class MultiBinary:
    def __init__(self, n):
        self.n, self.shape = n, (n,)


class Dict:
    pass


# ---- stand-in environments ----


class Reacher:
    """The Gymnasium API: a point moves by half the action toward a goal; ``success`` in the info
    within 5 cm; a dict observation with an image; renders its own frame."""

    render_mode = "rgb_array"
    instruction = "move the point to the goal"

    def __init__(self, goal=(0.5, 0.0)):
        self.action_space = Box(-1.0, 1.0, (2,))
        self.spec = SimpleNamespace(reward_threshold=None, max_episode_steps=50)
        self.goal = np.asarray(goal, dtype=np.float64)
        self.calls: list = []

    def reset(self, seed=None, options=None):
        rng = np.random.default_rng(seed)
        self.pos = rng.uniform(-0.01, 0.01, 2)
        self.calls.append(("reset", seed))
        return self._obs(), {"success": False}

    def _obs(self):
        return {
            "pos": self.pos.astype(np.float32),
            "wrist": np.full((16, 16, 3), 7, np.uint8),
            "big": np.arange(100, dtype=np.float32),
        }

    def step(self, action):
        self.calls.append(("step", np.asarray(action).tolist()))
        self.pos = self.pos + 0.5 * np.asarray(action, dtype=np.float64)
        d = float(np.linalg.norm(self.pos - self.goal))
        return (
            self._obs(),
            -d,
            False,
            False,
            {"success": d < 0.05, "distance": d, "_mask": True},
        )

    def render(self):
        return np.full((12, 20, 4), 3, np.uint8)

    def close(self):
        self.closed = True


class Classic:
    """The classic gym API: ``seed()``, ``reset()`` returning the observation, a four-tuple step
    with ``TimeLimit.truncated``, ``render(mode=...)``."""

    def __init__(self, limit=3):
        self.action_space = Discrete(3, start=-1)
        self.limit = limit
        self.seeded = None

    def seed(self, seed):
        self.seeded = seed

    def reset(self):
        self.t = 0
        return np.array([0.0])

    def step(self, action):
        assert isinstance(action, int)
        self.t += 1
        done = self.t >= self.limit
        return np.array([float(self.t)]), 1.0, done, {"TimeLimit.truncated": done}

    def render(self, mode="human"):
        assert mode == "rgb_array", "the bridge never opens a window"
        return np.zeros((10, 10, 3), np.uint8)


def make_reacher(goal=(0.5, 0.0)):
    return Reacher(goal)


class Factories:
    """A callable reached through an attribute path (``module:Factories.reacher``)."""

    reacher = staticmethod(make_reacher)


def bridge(env=None, **kw) -> gb.GymBridgeFacade:
    env = env if env is not None else Reacher()
    return gb.GymBridgeFacade(env="stand-in", make=lambda *_a: env, **kw)


# ---- actions ----


def test_box_actions_are_checked_never_clipped_beyond_float_noise():
    info = gb.space_info(Box([-1, -2], [1, 2], (2,)))
    assert info["size"] == 2 and info["low"] == [-1, -2] and info["dtype"] == "float32"
    out = gb.check_action(info, [0.5, 2 + 1e-9])
    assert out.dtype == np.float32 and out.tolist() == [0.5, 2.0]
    with pytest.raises(ValueError, match=r"action\[1\] = 2.5 is outside \[-2, 2\]"):
        gb.check_action(info, [0, 2.5])
    with pytest.raises(
        ValueError, match="has 3 numbers; this environment's takes 2 numbers"
    ):
        gb.check_action(info, [0, 0, 0])
    with pytest.raises(ValueError, match="not finite"):
        gb.check_action(info, [float("nan"), 0])
    with pytest.raises(ValueError, match="flat list of numbers"):
        gb.check_action(info, [[0, 1], [2]])
    # An unbounded Box: no bound to check, and JSON carries None for the infinities.
    free = gb.space_info(Box(-np.inf, np.inf, (1,)))
    assert free["low"] == [None] and gb.check_action(free, [1e9]).tolist() == [1e9]
    assert "-inf/inf" in gb.describe_space(free)


def test_integer_spaces_take_integers_in_range():
    d = gb.space_info(Discrete(3, start=-1))
    assert gb.check_action(d, [1]) == 1 and gb.check_action(d, 0) == 0
    with pytest.raises(ValueError, match="outside -1..1"):
        gb.check_action(d, [2])
    with pytest.raises(ValueError, match="integers"):
        gb.check_action(d, [0.5])
    md = gb.space_info(MultiDiscrete([2, 4], start=[0, 1]))
    assert gb.check_action(md, [1, 4]).tolist() == [1, 4]
    with pytest.raises(ValueError, match=r"action\[1\] = 0 is outside 1..4"):
        gb.check_action(md, [1, 0])
    with pytest.raises(ValueError, match=r"action\[0\] = 2 is outside 0..1"):
        gb.check_action(md, [2, 1])
    mb = gb.space_info(MultiBinary(3))
    assert gb.check_action(mb, [1, 0, 1]).tolist() == [1, 0, 1]
    with pytest.raises(ValueError, match="only 0 and 1"):
        gb.check_action(mb, [1, 2, 0])
    with pytest.raises(ValueError, match="not Dict"):
        gb.space_info(Dict())


# ---- success ----


def test_success_rules_parse_and_judge():
    assert gb.parse_success(" auto ") == ("auto", None)
    assert gb.parse_success("info:is_success") == ("info", "is_success")
    assert gb.parse_success("return>=475") == ("return", 475.0)
    for bad in ("info:", "reward>=x", "return>=inf", "always", ""):
        with pytest.raises(ValueError, match="--success must be"):
            gb.parse_success(bad)
    auto = ("auto", None)
    assert gb.judge(auto, {"is_success": 1.0}, 0, 0, False, 10) == (
        True,
        "info:is_success",
    )
    assert gb.judge(auto, {"success": np.array([False])}, 0, 0, False, None) == (
        False,
        "info:success",
    )
    # A return is an episode's total: judged when the episode ends, never on the running sum.
    assert gb.judge(auto, {}, 1, 10, False, 10) == (None, "return>=10")
    assert gb.judge(auto, {}, 1, 10, False, 10, True) == (True, "return>=10")
    assert gb.judge(auto, {}, -0.2, -0.2, False, -3.75) == (None, "return>=-3.75")
    assert gb.judge(("return", 2.0), {}, 1, 3, False, None) == (None, "return>=2")
    assert gb.judge(("return", 2.0), {}, 1, 1, False, None, True) == (
        False,
        "return>=2",
    )
    assert gb.judge(auto, {}, 1, 9, False, None) == (None, "none")
    assert gb.judge(("info", "done"), {}, 1, 1, False, None) == (None, "info:done")
    assert gb.judge(("reward", 1.0), {}, None, 5, False, None) == (False, "reward>=1")
    assert gb.judge(("terminated", None), {}, 0, 0, True, None) == (True, "terminated")
    assert gb.judge(("none", None), {"success": True}, 9, 9, True, 0) == (False, "none")


def test_the_success_rule_in_words():
    auto = ("auto", None)
    assert (
        gb.success_doc(auto, None, "is_success")
        == "the environment's info flag `is_success`"
    )
    assert gb.success_doc(auto, None, None).endswith("`is_success`, if it reports one")
    assert gb.success_doc(auto, 475.0, None).endswith(
        "else the episode's return (its total reward) reaching 475 when the episode ends: keep acting until it ends"
    )
    assert gb.success_doc(("return", -3.75), None, None).startswith(
        "the episode's return (its total reward) reaching -3.75 when"
    )
    assert gb.success_doc(("reward", 1.0), None, None) == "one step's reward reaching 1"
    assert (
        gb.success_doc(("info", "goal"), None, None)
        == "the environment's info flag `goal`"
    )
    assert "truncation is not success" in gb.success_doc(
        ("terminated", None), None, None
    )
    assert gb.success_doc(("none", None), 1.0, "success").startswith("none (")


# ---- the facade ----


def test_reset_names_cameras_and_state_keys_and_is_deterministic():
    env = Reacher()
    f = bridge(env, seed=4)
    meta = f.get_env_meta()
    assert meta["cameras"] == ["render", "wrist"] and meta["state_keys"] == [
        "pos",
        "big",
    ]
    assert (
        meta["instruction"] == "move the point to the goal"
        and meta["env_max_steps"] == 50
    )
    assert meta["action_doc"].startswith(
        "2 numbers (Box [2], float32), each in [-1, 1]"
    )
    # The stand-in reports `success` at reset: auto judges by it, and says so.
    assert meta["success_doc"] == "the environment's info flag `success`"
    packet, info = f.reset()
    assert info["seed"] == 4 and env.calls[-1] == ("reset", 4)
    assert packet["images"]["render"].shape == (12, 20, 3), (
        "the alpha channel is dropped"
    )
    assert packet["images"]["wrist"].shape == (16, 16, 3)
    assert (
        packet["state"]["big"]["shape"] == [100] and packet["state"]["big"]["max"] == 99
    )
    assert packet["success_known"] is True and packet["env_steps"] == 0
    first = packet["state"]["pos"]
    assert f.reset()[0]["state"]["pos"] == first, "the same seed gives the same start"


def test_steps_latch_success_and_report_the_reward_and_return():
    f = bridge()
    with pytest.raises(ValueError, match="outside"):
        f.step([2.0, 0.0])
    assert f.state()["env_steps"] == 0, "a refused action steps nothing"
    packet, reward, terminated, truncated, info = f.step([0.6, 0.0])
    assert packet["env_steps"] == 1 and reward < 0 and not terminated and not truncated
    assert info["distance"] > 0 and "_mask" not in info
    assert packet["success"] is False and packet["return"] == pytest.approx(reward)
    packet = f.step([0.4, 0.0])[0]
    assert packet["success"] is True and f.verdict()["rule"] == "info:success"
    # Away from the goal again: success stays latched for the episode.
    assert f.step([-1.0, 0.0])[0]["success"] is True
    assert f.verdict() == {
        "success": True,
        "source": "simulator",
        "rule": "info:success",
        "known": True,
        "return": pytest.approx(packet["return"] + f._reward),
    }
    assert "images" not in f.state()


def test_the_whole_observation_for_a_policy():
    f = bridge(Reacher())
    whole = f.observation()
    # Unsummarised and unsplit: the 100-number array whole, the image as the environment made it.
    assert sorted(whole) == ["big", "pos", "wrist"]
    assert whole["big"].shape == (100,) and whole["big"][-1] == 99
    assert whole["wrist"].dtype == np.uint8 and whole["wrist"].shape == (16, 16, 3)
    assert f.state()["state"]["big"]["shape"] == [100], (
        "the planner's state stays summarised"
    )
    f.step([0.4, 0.0])
    assert f.observation()["pos"][0] == pytest.approx(f.state()["state"]["pos"][0])
    # Any other observation is `obs`; nested dicts stay dicts, a tuple's parts go by index.
    assert gb.raw_observation(np.array([1.0, 2.0]))["obs"].tolist() == [1.0, 2.0]
    nested = gb.raw_observation({"a": {"b": [1, 2]}, "t": (np.zeros(2), 3)})
    assert nested["a"]["b"].tolist() == [1, 2] and nested["t"]["0"].shape == (2,)
    assert nested["t"]["1"].shape == ()
    assert bridge(Classic())._rpc["env.observation"]()["obs"].tolist() == [0.0]


def test_the_policy_task_is_what_lerobot_eval_reads():
    # The stand-in's `instruction` is the planner's; lerobot-eval reads `task_description`, then `task`:
    # none here, so the policy gets none.
    meta = bridge(Reacher()).get_env_meta()
    assert meta["instruction"] == "move the point to the goal"
    assert meta["policy_task"] == ""
    # Without even that, the planner gets a sentence naming the environment; the policy still none.
    nameless = Reacher()
    nameless.instruction = None
    meta = bridge(nameless).get_env_meta()
    assert meta["instruction"].startswith("Reach the success condition")
    assert meta["policy_task"] == ""
    assert (
        bridge(Reacher(), instruction="reach the goal").get_env_meta()["policy_task"]
        == "reach the goal"
    )

    class Described(Reacher):
        task = "put the block in the bin"

        def task_description(self):
            return "stack the blocks"

    assert bridge(Described()).get_env_meta()["policy_task"] == "stack the blocks"

    class Tasked(Reacher):
        task = "put the block in the bin"

    assert bridge(Tasked()).get_env_meta()["policy_task"] == "put the block in the bin"


def test_a_chunk_checks_every_action_first_and_stops_at_success():
    env = Reacher()
    f = bridge(env)
    with pytest.raises(
        ValueError, match=r"actions\[2\]: action\[0\] = 3 is outside .*nothing stepped"
    ):
        f.chunk_step([[0.1, 0], [0.1, 0], [3, 0]])
    assert [c for c in env.calls if c[0] == "step"] == []
    with pytest.raises(ValueError, match="at most 200"):
        f.chunk_step([[0, 0]] * 201)
    with pytest.raises(ValueError, match="non-empty list"):
        f.chunk_step([])
    packet, rewards, _t, _tr, out = f.chunk_step([[0.5, 0.0]] * 5)
    assert out["executed"] == 2 and out["stopped"] == "success" and len(rewards) == 2
    assert packet["success"] is True and "images" in packet
    frames = f.chunk_step([[0.0, 0.0]] * 2, return_all_frames=True)[0]
    assert len(frames) == 1, "a solved episode stops after its first action"


def test_the_classic_api_and_the_episode_end():
    env = Classic(limit=3)
    f = bridge(env, success="return>=2")
    assert env.seeded == 0, "classic gym is seeded through seed()"
    assert f.get_env_meta()["cameras"] == ["render"]
    assert f.step([1])[0]["env_steps"] == 1
    packet, rewards, terminated, truncated, out = f.chunk_step([[0], [-1], [1]])
    # The return passes 2 at the second step, but it is judged when the episode ends: the third
    # step, a truncation, with a return of 3.
    assert out["executed"] == 2 and out["stopped"] == "truncated"
    assert packet["success"] is True and packet["success_known"] is True
    assert (terminated, truncated, packet["ended"]) == (False, True, "truncated")
    with pytest.raises(
        ValueError, match=r"the episode is over \(truncated\): call finish"
    ):
        f.step([0])
    with pytest.raises(ValueError, match="episode is over"):
        f.chunk_step([[0]])
    f.reset()
    assert f.state()["ended"] is None and f.state()["success"] is False


def test_max_steps_truncates_and_no_signal_is_reported_as_unknown():
    f = bridge(Classic(limit=99), max_steps=2, success="auto")
    f.step([0])
    packet = f.step([0])[0]
    assert packet["truncated"] is True and packet["ended"] == "--max-steps 2"
    assert packet["success_known"] is False and f.verdict()["rule"] == "auto"


def test_construction_refuses_bad_options():
    with pytest.raises(ValueError, match="--success must be"):
        bridge(success="sometimes")
    with pytest.raises(ValueError, match="--embodiment must be"):
        bridge(embodiment="boat")
    with pytest.raises(ValueError, match="--max-steps"):
        bridge(max_steps=-1)
    with pytest.raises(ValueError, match="not Dict"):
        bridge(SimpleNamespace(action_space=Dict()))


def test_without_render_there_is_no_render_camera_and_unknown_cameras_are_refused():
    f = bridge(render=False)
    assert f.get_env_meta()["cameras"] == ["wrist"]
    assert f.render_camera("wrist").shape == (16, 16, 3)
    assert f.get_camera_meta("wrist") == {
        "camera": "wrist",
        "width": 16,
        "height": 16,
        "intrinsics": None,
        "extrinsics": None,
        "depth": False,
    }
    with pytest.raises(ValueError, match=r"no camera 'render' \(have: wrist\)"):
        f.render_camera()
    with pytest.raises(ValueError, match="no depth"):
        f.render_camera("wrist", depth=True)


def test_make_env_takes_a_callable_or_an_id_after_its_module():
    env = gb.make_env(f"{__name__}:make_reacher", {"goal": [1, 1]}, [], True)
    assert isinstance(env, Reacher) and env.goal.tolist() == [1.0, 1.0]
    nested = gb.make_env(f"{__name__}:Factories.reacher", {"goal": [0, 1]}, [], False)
    assert nested.goal.tolist() == [0.0, 1.0]
    with pytest.raises(ValueError, match="module:callable"):
        gb.make_env(":x", {}, [], False)
    with pytest.raises(ValueError, match="is not callable"):
        gb.make_env(f"{__name__}:STATE", {}, [], False)
    # The facade makes it with the options its meta reports (pi compares them with its flags).
    f = gb.GymBridgeFacade(
        env=f"{__name__}:make_reacher", kwargs={"goal": [0.2, 0.1]}, imports=["json"]
    )
    meta = f.get_env_meta()
    assert meta["kwargs"] == {"goal": [0.2, 0.1]} and meta["imports"] == ["json"]
    assert meta["task"] == meta["env"] == f"{__name__}:make_reacher"
    assert f._env.goal.tolist() == [0.2, 0.1]


STATE = 3


# ---- --limits (components/limits.py) ----

REACH = {"action_low": -0.5, "action_high": 0.5, "action_max_delta": 0.3}


def steps(env) -> list:
    return [call[1] for call in env.calls if call[0] == "step"]


def test_limits_refuse_an_action_outside_them_and_nothing_steps():
    env = Reacher()
    f = bridge(env, limits=gb.Limits(REACH))
    assert f.state()["limits"] == {"mode": "refuse", "clamped": 0, "refused": 0}
    assert f.get_env_meta()["action_doc"] == (
        "2 numbers (Box [2], float32), each in [-1, 1]; this run's limits hold each element to [-0.5, 0.5] and each "
        "element's change from the previous action to at most 0.3; an action outside them is refused and nothing steps"
    )
    # Inside the space ([-1, 1]), outside the limits.
    with pytest.raises(
        ValueError,
        match=r"action\[0\] = 0.9 is outside the limits' \[-0.5, 0.5\] \(--limits\)",
    ):
        f.step([0.9, 0.0])
    assert steps(env) == [] and f.state()["env_steps"] == 0
    assert f.step([0.25, 0.0])[0]["env_steps"] == 1
    # The change from the previous action: 0.25 to -0.25 is 0.5, above 0.3.
    with pytest.raises(ValueError, match="changes by -0.5 from the previous action"):
        f.step([-0.25, 0.0])
    # Within a chunk each action's change is from the one before it: the first passes, the second is refused,
    # and nothing of the chunk steps.
    with pytest.raises(
        ValueError,
        match=r"actions\[1\]: action\[1\] changes by -0.4 .*; nothing stepped",
    ):
        f.chunk_step([[0.25, 0.2], [0.25, -0.2]])
    assert steps(env) == [[0.25, 0.0]]
    # The space's own check runs first: an action outside the space is the space's refusal, not the limits'.
    with pytest.raises(ValueError, match=r"outside \[-1, 1\]$"):
        f.step([1.5, 0.0])
    assert f.state()["limits"] == {"mode": "refuse", "clamped": 0, "refused": 3}
    # A new episode starts the counts and has no previous action.
    f.reset()
    assert f.state()["limits"]["refused"] == 0
    assert f.step([-0.5, 0.0])[0]["limits"] == {
        "mode": "refuse",
        "clamped": 0,
        "refused": 0,
    }


def test_limits_clamp_an_action_and_it_steps_clamped():
    env = Reacher()
    f = bridge(env, limits=gb.Limits(REACH, mode="clamp"))
    packet = f.step([0.9, -0.9])[0]
    # The first action of the episode: clamped to the box only.
    assert steps(env) == [[0.5, -0.5]]
    assert packet["limits"] == {"mode": "clamp", "clamped": 1, "refused": 0}
    # Then at most 0.3 from the previous action: 0.5 - 0.3.
    f.step([-0.5, -0.5])
    assert steps(env)[-1] == pytest.approx([0.2, -0.5])
    out = f.chunk_step([[0.9, 0.0], [0.5, 0.0]])
    assert out[4]["executed"] == 2
    assert steps(env)[-2] == pytest.approx([0.5, -0.2]) and steps(env)[-1] == [0.5, 0.0]
    # The second of the chunk was inside the limits once measured from the clamped first: three clamped in all.
    assert out[0]["limits"] == {"mode": "clamp", "clamped": 3, "refused": 0}
    # An action inside the limits steps as given and is not counted.
    f.step([0.4, 0.1])
    assert steps(env)[-1] == pytest.approx([0.4, 0.1])
    assert f.state()["limits"]["clamped"] == 3


def test_limits_count_the_clamped_actions_that_stepped():
    env = Reacher()
    f = bridge(env, limits=gb.Limits({"action_high": 0.5}, mode="clamp"))
    # The second action reaches the goal and the chunk stops: the third, clamped too, never steps nor counts.
    out = f.chunk_step([[0.9, 0.0]] * 3)
    assert (out[4]["executed"], out[4]["stopped"]) == (2, "success")
    assert steps(env) == [[0.5, 0.0], [0.5, 0.0]]
    assert out[0]["limits"] == {"mode": "clamp", "clamped": 2, "refused": 0}
    # Only the two that stepped are named as they ran.
    assert [(a["index"], a["action"]) for a in out[0]["limits_applied"]] == [
        (0, [0.5, 0.0]),
        (1, [0.5, 0.0]),
    ]


def test_limits_clamp_names_what_stepped_and_why():
    env = Reacher()
    f = bridge(env, limits=gb.Limits(REACH, mode="clamp"))
    # Inside the limits: the reply names nothing.
    assert "limits_applied" not in f.step([0.1, 0.0])[0]
    out = f.chunk_step([[0.9, 0.0], [0.2, -0.9]])
    applied = out[0]["limits_applied"]
    assert [a["index"] for a in applied] == [0, 1]
    # The first to the box, then to 0.3 from 0.1; the second's y to the box, then to 0.3 from the first's 0.
    assert applied[0]["action"] == pytest.approx([0.4, 0.0])
    assert applied[0]["reason"] == (
        "clamped: action[0] = 0.9 to 0.4 (the limits' [-0.5, 0.5], at most 0.3 from the previous action)"
    )
    assert applied[1]["action"] == pytest.approx([0.2, -0.3])
    assert applied[1]["reason"] == (
        "clamped: action[1] = -0.9 to -0.3 (the limits' [-0.5, 0.5], at most 0.3 from the previous action)"
    )
    assert np.asarray(steps(env)[-2:]) == pytest.approx(
        np.array([[0.4, 0.0], [0.2, -0.3]])
    )
    # One stepped clamped: named at index 0, on env.step's observation; never on env.state's.
    packet = f.step([0.9, -0.3])[0]
    assert packet["limits_applied"] == [
        {
            "index": 0,
            "action": pytest.approx([0.5, -0.3]),
            "reason": "clamped: action[0] = 0.9 to 0.5 (the limits' [-0.5, 0.5])",
        }
    ]
    assert "limits_applied" not in f.state()
    # One observation per action: the call's last carries them.
    frames = f.chunk_step([[0.5, 0.0], [-0.5, 0.0]], return_all_frames=True)[0]
    assert "limits_applied" not in frames[0]
    assert [(a["index"], a["action"]) for a in frames[-1]["limits_applied"]] == [
        (1, pytest.approx([0.2, 0.0]))
    ]
    # Without --limits no reply names anything.
    plain = bridge()
    assert "limits_applied" not in plain.step([0.9, 0.0])[0]


class Doubler(Reacher):
    """An environment that changes the action it is given in place before it steps."""

    def step(self, action):
        action *= 2
        return super().step(action)


def test_limits_measure_the_change_from_the_action_sent():
    # The delta base is what the filter passed, not what the environment made of the array.
    for mode in ("refuse", "clamp"):
        f = bridge(Doubler(), limits=gb.Limits({"action_max_delta": 0.15}, mode=mode))
        f.step([0.2, 0.0])
        packet = f.step([0.2, 0.0])[0]
        assert packet["env_steps"] == 2
        assert packet["limits"] == {"mode": mode, "clamped": 0, "refused": 0}
        assert "limits_applied" not in packet


def test_limits_measure_the_change_of_large_float32_actions_with_their_noise():
    for mode in ("refuse", "clamp"):
        env = Reacher()
        env.action_space = Box(0, 2000, (2,))
        f = bridge(env, limits=gb.Limits({"action_max_delta": 0.3}, mode=mode))
        f.step([1000.1, 1000.0])
        # Exactly the cap, as float32 reads it: 0.30005.
        f.step([1000.4, 1000.0])
        assert f.state()["limits"] == {"mode": mode, "clamped": 0, "refused": 0}
        # The cap and 0.01 more is past it.
        if mode == "refuse":
            with pytest.raises(ValueError, match=r"action\[0\] changes by 0.309998"):
                f.step([1000.71, 1000.0])
            assert f.state()["limits"]["refused"] == 1
        else:
            f.step([1000.71, 1000.0])
            assert steps(env)[-1][0] == pytest.approx(1000.7, abs=1e-3)
            assert f.state()["limits"]["clamped"] == 1


def test_limits_the_bridge_cannot_hold_stop_the_start():
    for limits, error in [
        (
            gb.Limits({"geofence_m": 1.0}),
            "--limits sets geofence_m: the gym bridge holds the environment's actions to action_low, action_high, action_max_delta only",
        ),
        (
            gb.Limits({"action_low": [0, 0, 0]}),
            "--limits action_low has 3 numbers; this environment's action has 2",
        ),
        (
            gb.Limits({"action_low": [2, -1], "action_high": 3}),
            r"--limits holds action\[0\] to \[2, 3\], outside the space's \[-1, 1\]: no action could step",
        ),
    ]:
        with pytest.raises(ValueError, match=error):
            bridge(limits=limits)
    with pytest.raises(
        ValueError,
        match="--limits holds Box actions; this environment's action is one integer",
    ):
        bridge(Classic(), limits=gb.Limits({"action_high": 1}))
    whole = Reacher()
    whole.action_space = Box(-3, 3, (2,), dtype=np.int64)
    with pytest.raises(
        ValueError, match="--limits-mode clamp needs a Box of floats, not int64"
    ):
        bridge(whole, limits=gb.Limits({"action_high": 1}, mode="clamp"))
    # Refusing needs no clamped value: an integer action inside the limits steps as given.
    assert (
        bridge(whole, limits=gb.Limits({"action_high": 1})).step([1, -3])[0][
            "env_steps"
        ]
        == 1
    )


def test_limits_are_served_by_describe_the_meta_and_the_action_doc(tmp_path):
    path = tmp_path / "limits.json"
    path.write_text(
        '{"action_low": [-0.5, -0.4], "action_high": 0.5, "action_max_delta": 0.3}'
    )
    f = bridge(limits=gb.limits_option(str(path), "clamp"))
    f._manifest_ready()
    assert f._rpc["env.describe"]()["limits"] == {
        "mode": "clamp",
        "action_low": [-0.5, -0.4],
        "action_high": 0.5,
        "action_max_delta": 0.3,
    }
    meta = f.get_env_meta()
    assert meta["limits"] == {
        "mode": "clamp",
        "file": str(path.resolve()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    assert meta["action_doc"].endswith(
        "; this run's limits hold element i to low[i]..high[i] (low [-0.5, -0.4], high [0.5, 0.5]) and each element's "
        "change from the previous action to at most 0.3; an action outside them steps clamped to them"
    )
    assert f.state()["limits"] == {"mode": "clamp", "clamped": 0, "refused": 0}
    # Without --limits: nothing served, nothing counted.
    plain = bridge()
    plain._manifest_ready()
    assert "limits" not in plain._rpc["env.describe"]()
    assert plain.get_env_meta()["limits"] is None and "limits" not in plain.state()
    assert "limits" not in plain.get_env_meta()["action_doc"]


def test_the_limits_options(tmp_path):
    assert gb.limits_option("", None) is None
    with pytest.raises(SystemExit, match="--limits-mode needs --limits FILE"):
        gb.limits_option("", "clamp")
    with pytest.raises(SystemExit, match=r"--limits: .*missing\.yaml: No such file"):
        gb.limits_option(str(tmp_path / "missing.yaml"), None)
    (tmp_path / "wide.json").write_text('{"workspace_min": [0, 0, 0]}')
    with pytest.raises(
        SystemExit, match="--limits: .*workspace_min and workspace_max go together"
    ):
        gb.limits_option(str(tmp_path / "wide.json"), "clamp")


def test_summaries_are_json_safe():
    assert gb.summarize(np.array([1.0, np.inf, np.nan])) == [1.0, None, None]
    assert gb.summarize(np.float32(2.5)) == 2.5 and gb.summarize(np.int64(3)) == 3
    assert gb.summarize({"a": {"b": {"c": {"d": 1}}}}) == {
        "a": {"b": {"c": "<nested>"}}
    }
    assert gb.summarize(np.ones((2, 2), bool)) == [[True, True], [True, True]]
    assert gb.summarize([1, [2, 3]]).startswith("[1, [2, 3]]")
    assert gb.as_float(np.array([1.0, 2.0])) is None, "a vector reward is no reward"
    with pytest.raises(ValueError, match="one flag"):
        gb.as_bool(np.array([True, False]))


# ---- the manifest and code mode ----


def test_the_server_matches_its_manifest_and_describes_its_embodiment():
    f = bridge(embodiment="quadruped")
    f._manifest_ready()
    d = f._rpc["env.describe"]()
    assert (
        d["robot"] == "gym_bridge"
        and d["kind"] == "quadruped"
        and d["base"] == "legged"
    )
    assert d["contract"]["missing"] == []
    api = f._rpc["code.api"]("low")["available"]
    assert {"step", "chunk_step", "state", "render_camera", "get_task_language"} <= set(
        api
    )
    m = manifests.load_manifest("gym_bridge")
    manifests.self_check(f, m, lambda _c: False)


def test_a_manifest_server_serves_code_tools_once_its_primitives_are_known():
    """`code.tools` refuses a tool named like a primitive, so it waits for the manifest; and a server
    that serves it still passes its own start check (it is a framework method, never a primitive)."""
    import hashlib

    def tool(name):
        source = f'def {name}(o):\n    """Left or right."""\n    return 1\n'
        digest = hashlib.sha256(source.encode()).hexdigest()
        return {"name": name, "source": source, "sha256": digest}

    f = bridge()
    assert "code.tools" in f._rpc and "code.tools" not in f._readonly_methods
    # The first call builds the whitelist, as code.preflight does.
    out = f._rpc["code.tools"](tools=[tool("pole_action")])
    assert f._manifest_done and "code.tools" in f._readonly_methods
    assert out == [
        {
            "name": "pole_action",
            "signature": "pole_action(o)",
            "doc": "Left or right.",
            "sha256": tool("pole_action")["sha256"],
            "kind": "tool",
        }
    ]
    for taken in ("step", "chunk_step", "state"):
        with pytest.raises(ValueError, match=f"tool `{taken}`: the name is taken"):
            f._rpc["code.tools"](tools=[tool(taken)])
    manifests.self_check(f, manifests.load_manifest("gym_bridge"), lambda _c: False)
    assert "code.tools" in manifests.FRAMEWORK_RPC
    assert "code.tools" in manifests.NEVER_PRIMITIVES
    run = f._rpc["code.run"](
        "RESULT = pole_action(state())\n", tier="low", tools=[tool("pole_action")]
    )
    assert run["status"] == "ran", run["error"]
    assert run["result"] == 1 and run["tools"] == {"pole_action": 1}


def test_a_program_steps_through_the_tools_methods_and_its_frames_go_to_the_video():
    f = bridge()
    f._manifest_ready()
    out = f._rpc["code.run"](
        "a = step([0.2, 0.0])\n"
        "c = chunk_step([[0.2, 0.0]] * 4)\n"
        "s = state()\n"
        "RESULT = [sorted(a), c['executed'], c['stopped'], s['success'], list(render_camera('wrist').shape), len(c['rewards'])]\n",
        timeout_s=30,
        tier="low",
    )
    assert out["status"] == "ran", out
    keys, executed, stopped, success, shape, rewards = out["result"]
    assert "images" not in keys and {"state", "reward", "success"} <= set(keys)
    # Each action moves 0.1 toward the goal at 0.5: the fourth of the chunk reaches it.
    assert (executed, stopped, success, shape, rewards) == (
        4,
        "success",
        True,
        [16, 16, 3],
        4,
    )
    assert out["success"] is True and out["steps"] == 5
    assert out["obs"]["images"]["render"].shape == (12, 20, 3)
    # One video frame per stepping call: the first image of each observation.
    assert len(out["frames"]) == 2


def test_parse_kwargs_takes_a_json_object():
    assert gb.parse_kwargs('{"a": 1}') == {"a": 1}
    for bad in ("[1]", "{"):
        with pytest.raises(SystemExit):
            gb.parse_kwargs(bad)


# ---- real Gymnasium environments ----


def test_real_gymnasium_discrete_and_box_environments():
    gym = pytest.importorskip("gymnasium")
    f = gb.GymBridgeFacade(env="CartPole-v1", seed=1)
    meta = f.get_env_meta()
    assert meta["action_space"] == {"type": "discrete", "n": 2, "start": 0, "size": 1}
    assert meta["reward_threshold"] == 475.0 and meta["gym"].startswith("gymnasium ")
    assert meta["state_keys"] == ["obs"] and len(f.state()["state"]["obs"]) == 4
    packet = f.step([1])[0]
    assert packet["env_steps"] == 1 and packet["reward"] == 1.0
    # CartPole reports no success key: auto judges by the registered reward threshold.
    assert f.verdict()["known"] is False, "the return is judged when the episode ends"
    assert "reaching 475 when the episode ends" in meta["success_doc"]
    while not f.state()["ended"]:
        f.step([0])
    assert f.verdict()["rule"] == "return>=475" and f.verdict()["success"] is False
    assert f.verdict()["known"] is True, "a pole pushed one way falls long before 475"
    start = f.reset()[0]["state"]["obs"]
    assert (
        gb.GymBridgeFacade(env="CartPole-v1", seed=1).state()["state"]["obs"] == start
    )
    p = gb.GymBridgeFacade(env="Pendulum-v1", seed=0, render=False)
    assert p.get_env_meta()["action_space"]["low"] == [-2.0]
    with pytest.raises(ValueError, match="outside"):
        p.step([2.5])
    assert p.step([1.5])[0]["env_steps"] == 1
    assert p.verdict()["known"] is False, "Pendulum has no success signal"
    assert sys.modules["gymnasium"] is gym


def test_limits_on_a_real_pendulum(tmp_path):
    pytest.importorskip("gymnasium")
    path = tmp_path / "limits.yaml"
    path.write_text("action_low: -1.0\naction_high: 1.0\n")

    def pendulum(mode, actions=()):
        f = gb.GymBridgeFacade(
            env="Pendulum-v1",
            seed=0,
            render=False,
            limits=gb.limits_option(str(path), mode),
        )
        for a in actions:
            f.step(a)
        return f

    def obs(f):
        return f.state()["state"]["obs"]

    # A torque of 1.5 fits the space ([-2, 2]) but not the limits: refused, and the pendulum does not move.
    p = pendulum(None)
    start = obs(p)
    with pytest.raises(ValueError, match=r"outside the limits' \[-1, 1\] \(--limits\)"):
        p.step([1.5])
    assert obs(p) == start and p.state()["env_steps"] == 0
    # The step after it starts from where the episode began, as on a pendulum that never saw the refusal.
    p.step([0.5])
    assert obs(p) == obs(pendulum("refuse", [[0.5]]))
    assert p.state()["limits"] == {"mode": "refuse", "clamped": 0, "refused": 1}
    # Clamped, the same torque steps as 1.0 does, not as 1.5 would.
    c = pendulum("clamp", [[1.5]])
    assert obs(c) == obs(pendulum("clamp", [[1.0]]))
    free = gb.GymBridgeFacade(env="Pendulum-v1", seed=0, render=False)
    free.step([1.5])
    assert obs(c) != obs(free)
    assert c.state()["limits"] == {"mode": "clamp", "clamped": 1, "refused": 0}
    assert (
        c.get_env_meta()["limits"]["sha256"]
        == hashlib.sha256(path.read_bytes()).hexdigest()
    )
