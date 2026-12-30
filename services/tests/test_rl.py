"""Reward programs (rl/reward.py), the numpy PPO (rl/ppo.py), the environment's keyword arguments
(rl/env_kwargs.py) and the training job (rl/train.py)."""

import hashlib
import json
import math
import re
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np
import pytest

from pi_embodied_services.rl import env_kwargs, ppo
from pi_embodied_services.rl.env_kwargs import EnvKwargs
from pi_embodied_services.rl.reward import (
    RewardEnv,
    RewardError,
    as_reward,
    check_reward,
    load_reward,
    reward_sha256,
    split_reward,
)

GOOD = "import math\nimport numpy as np\n\ndef reward(obs, action, next_obs, info):\n    return math.cos(float(np.sum(next_obs)))\n"


def test_a_reward_program_defines_reward_with_its_four_parameters_and_imports_math_and_numpy_only():
    check_reward(GOOD)
    check_reward(
        "from numpy.linalg import norm\nimport numpy.linalg\ndef reward(obs, action, next_obs, info):\n    return 0\n"
    )
    assert load_reward(GOOD)(None, None, [0.0, 0.0], {}) == 1.0
    assert reward_sha256(GOOD) == hashlib.sha256(GOOD.encode()).hexdigest()

    def refused(source, why):
        with pytest.raises(RewardError, match=why):
            check_reward(source)
        with pytest.raises(RewardError, match=why):
            load_reward(source)

    refused(
        "def reward(obs, action, next_obs, info):\n    return (\n",
        r"does not parse: line \d+",
    )
    body = "\ndef reward(obs, action, next_obs, info):\n    return 0\n"
    refused(
        "import os" + body,
        r"imports 'os' \(line 1\): it may import math and numpy only",
    )
    refused("import math, subprocess" + body, "imports 'subprocess'")
    refused("from os.path import join" + body, "imports 'os'")
    refused("import numpy_extra" + body, "imports 'numpy_extra'")
    refused("from . import x" + body, "imports 'a relative module'")
    refused("from .numpy import x" + body, "imports 'a relative module'")
    refused(
        "def reward(obs, action, next_obs, info):\n    import sys\n    return 0\n",
        "imports 'sys'",
    )
    refused("x = 1\n", "defines `reward` 0 times")
    refused(
        "def other():\n    def reward(obs, action, next_obs, info):\n        return 0\n",
        "defines `reward` 0 times",
    )
    refused(body + body, "defines `reward` 2 times")
    refused(
        "async def reward(obs, action, next_obs, info):\n    return 0\n",
        "defines `reward` 0 times",
    )
    for params in (
        "obs, action, next_obs",
        "obs, action, next_obs, info, extra",
        "action, obs, next_obs, info",
        "obs, action, next_obs, info=None",
        "obs, action, next_obs, info, *rest",
        "obs, action, next_obs, info, **rest",
        "obs, action, next_obs, *, info",
        "obs, action, /, next_obs, info",
    ):
        refused(
            f"def reward({params}):\n    return 0\n",
            r"must take exactly \(obs, action, next_obs, info\)",
        )


def test_a_reward_is_one_finite_number():
    assert as_reward(2) == 2.0 and isinstance(as_reward(2), float)
    assert as_reward(np.float32(0.5)) == 0.5
    assert as_reward(np.int64(-3)) == -3.0
    assert as_reward(np.array(1.5)) == 1.5
    for bad, why in (
        (True, "returned bool"),
        (None, "returned NoneType"),
        ("1", "returned str"),
        ([1.0], "returned list"),
        (np.array([1.0]), "returned ndarray"),
        (np.array("a"), "returned ndarray"),
        (np.bool_(True), "returned bool"),
        (float("nan"), "returned nan"),
        (float("inf"), "returned inf"),
        (np.float64("-inf"), "returned -inf"),
    ):
        with pytest.raises(RewardError, match=why):
            as_reward(bad)


class Count:
    """Observation ``[t]``; own reward 10 + t; ends after ``length`` steps, by termination or by a time limit."""

    class _Box:
        shape = (1,)

    _Box.__name__ = "Box"

    def __init__(self, length=3, truncate=False, info=None):
        self.length, self.truncate, self.extra = length, truncate, info or {}
        self.observation_space = self._Box()
        self.action_space = "actions"
        self.t, self.seeds, self.closed, self.actions = 0, [], False, []

    def reset(self, seed=None):
        self.t = 0
        self.seeds.append(seed)
        return np.array([0.0]), {"reset": True}

    def step(self, action):
        self.actions.append(action)
        self.t += 1
        over = self.t >= self.length
        return (
            np.array([float(self.t)]),
            10.0 + self.t,
            over and not self.truncate,
            over and self.truncate,
            {"t": self.t, **self.extra},
        )

    def close(self):
        self.closed = True


def test_a_reward_env_gives_the_program_both_observations_and_keeps_the_environments_reward_in_info():
    seen = []

    def fn(obs, action, next_obs, info):
        seen.append((float(obs[0]), action, float(next_obs[0]), dict(info)))
        return np.float32(next_obs[0] - obs[0]) * 0.5

    inner = Count()
    env = RewardEnv(inner, fn)
    assert (
        env.observation_space is inner.observation_space
        and env.action_space == "actions"
    )
    obs, info = env.reset(seed=7)
    assert obs[0] == 0.0 and info == {"reset": True} and inner.seeds == [7]
    out = env.step("a")
    assert (out[1], out[2], out[3], out[4]) == (
        0.5,
        False,
        False,
        {"t": 1, "task_reward": 11.0},
    )
    assert isinstance(out[1], float) and out[0][0] == 1.0
    env.step("b")
    assert seen == [
        (0.0, "a", 1.0, {"t": 1, "task_reward": 11.0}),
        (1.0, "b", 2.0, {"t": 2, "task_reward": 12.0}),
    ]
    env.reset()
    env.step("c")
    assert (
        seen[-1][0] == 0.0
    )  # the observation the new episode began with, not the last episode's
    env.close()
    assert inner.closed

    broken = RewardEnv(Count(), lambda *a: None)
    broken.reset()
    with pytest.raises(RewardError, match="returned NoneType"):
        broken.step("a")


def test_the_trainer_states_what_it_can_drive_and_which_hyperparameters_it_takes():
    gym = pytest.importorskip("gymnasium")
    sp = ppo.spaces_of(gym.make("CartPole-v1"))
    assert sp == {
        "obs_dim": 4,
        "kind": "discrete",
        "act_dim": 2,
        "low": None,
        "high": None,
    }
    sp = ppo.spaces_of(gym.make("Pendulum-v1"))
    assert (
        sp["obs_dim"],
        sp["kind"],
        sp["act_dim"],
        sp["low"].tolist(),
        sp["high"].tolist(),
    ) == (3, "box", 1, [-2.0], [2.0])

    class Env:
        observation_space = gym.spaces.Box(-1, 1, (2, 3))
        action_space = gym.spaces.Box(-1, 1, (2, 2))

    with pytest.raises(
        ValueError,
        match=r"actions are a Box\(2, 2\): this trainer takes a Discrete or a 1-D Box",
    ):
        ppo.spaces_of(Env)
    Env.action_space = gym.spaces.MultiDiscrete([2, 2])
    with pytest.raises(ValueError, match="actions are a MultiDiscrete"):
        ppo.spaces_of(Env)
    Env.action_space = gym.spaces.Discrete(3)
    assert ppo.spaces_of(Env)["obs_dim"] == 6
    Env.observation_space = gym.spaces.Discrete(3)
    with pytest.raises(
        ValueError, match="observations are a Discrete: this trainer takes a Box"
    ):
        ppo.spaces_of(Env)

    ppo.Config().check()
    ppo.Config(
        steps=1, rollout=1, epochs=1, minibatch=1, hidden=1, gamma=0, lam=1, entropy=0
    ).check()
    for bad, why in (
        (dict(steps=0), "steps must be a whole number >= 1, not 0"),
        (dict(rollout=0), "rollout must be"),
        (dict(epochs=0), "epochs must be"),
        (dict(minibatch=0), "minibatch must be"),
        (dict(hidden=0), "hidden must be"),
        (dict(steps=1.5), "steps must be"),
        (dict(lr=0.0), "lr must be > 0"),
        (dict(gamma=1.01), r"gamma must be in \[0, 1\]"),
        (dict(gamma=-0.1), "gamma must be"),
        (dict(lam=1.5), "lam must be"),
        (dict(lam=-0.5), "lam must be"),
        (dict(clip=0.0), "clip must be > 0"),
        (dict(entropy=-0.1), "entropy must be >= 0"),
    ):
        with pytest.raises(ValueError, match=why):
            ppo.Config(**bad).check()
    with pytest.raises(ValueError, match="steps must be"):
        ppo.train(None, ppo.Config(steps=0), 0)


def test_ppo_learns_cartpole_and_a_wrong_reward_shows_in_the_environments_own_return():
    gym = pytest.importorskip("gymnasium")
    points = []
    policy, curve = ppo.train(
        gym.make("CartPole-v1"), ppo.Config(steps=30_000), 0, on_update=points.append
    )
    assert (
        points == curve
        and [p["steps"] for p in curve][:2] == [1024, 2048]
        and curve[-1]["steps"] == 30_000
    )
    assert curve[0]["mean_return"] < 40 and curve[-1]["mean_return"] > 200
    assert all(p["mean_return"] == p["mean_task_return"] for p in curve)
    assert curve[-1]["episodes"] > curve[0]["episodes"] > 0
    scored = ppo.evaluate(gym.make("CartPole-v1"), policy, 5, 100)
    assert (
        scored["mean_task_return"] > 300
        and scored["success_rate"] is None
        and scored["episodes"] == 5
    )
    assert (
        scored["mean_length"] == scored["mean_task_return"] >= scored["min_task_return"]
    )
    assert sorted(policy) == sorted(
        [f"{n}_{k}{i}" for n in ("pi", "vf") for k in "Wb" for i in (1, 2, 3)]
        + ["obs_mean", "obs_var"]
    )
    assert (
        policy["pi_W1"].shape == (4, 64)
        and policy["pi_W3"].shape == (64, 2)
        and policy["vf_W3"].shape == (64, 1)
    )
    assert ppo.act(policy, np.zeros(4)) in (0, 1) and isinstance(
        ppo.act(policy, np.zeros(4)), int
    )

    again, _ = ppo.train(gym.make("CartPole-v1"), ppo.Config(steps=3000), 0)
    same, _ = ppo.train(gym.make("CartPole-v1"), ppo.Config(steps=3000), 0)
    other, _ = ppo.train(gym.make("CartPole-v1"), ppo.Config(steps=3000), 1)
    assert all(np.array_equal(again[k], same[k]) for k in again)
    assert not np.array_equal(again["pi_W1"], other["pi_W1"])

    # Rewarding a tilted pole trains a policy that drops it: the curve's two columns part, and the evaluation says so.
    fall = RewardEnv(
        gym.make("CartPole-v1"),
        load_reward(
            "def reward(obs, action, next_obs, info):\n    return abs(next_obs[2])\n"
        ),
    )
    wrong, curve = ppo.train(fall, ppo.Config(steps=30_000), 0)
    assert curve[-1]["mean_return"] < curve[-1]["mean_task_return"] < 200
    assert ppo.evaluate(fall, wrong, 5, 100)["mean_task_return"] < 200


def test_ppo_learns_a_continuous_task_within_its_action_bounds():
    gym = pytest.importorskip("gymnasium")
    env = gym.make("Pendulum-v1")
    policy, curve = ppo.train(env, ppo.Config(steps=60_000, gamma=0.9, lr=1e-3), 0)
    assert curve[0]["mean_return"] < -1000 and curve[-1]["mean_return"] > -700
    assert {"log_std", "low", "high"} <= set(policy) and policy["log_std"].shape == (1,)
    action = ppo.act(policy, np.array([1.0, 0.0, 0.0]))
    assert (
        action.shape == (1,) and action.dtype == np.float32 and -2.0 <= action[0] <= 2.0
    )
    wide = {**policy, "pi_b3": np.array([50.0])}
    assert ppo.act(wide, np.zeros(3)).tolist() == [2.0]
    assert ppo.act({**policy, "pi_b3": np.array([-50.0])}, np.zeros(3)).tolist() == [
        -2.0
    ]


def test_advantages_cut_off_rewards_and_running_statistics_are_the_textbook_ones():
    # Two episodes in one rollout: the first ends at step 1, the second is still running at the end.
    adv = ppo.gae(
        np.array([1.0, 2.0, 3.0]),
        np.array([0.5, 0.25, 1.0]),
        np.array([0.0, 1.0, 0.0]),
        4.0,
        0.5,
        0.5,
    )
    d2 = 3.0 + 0.5 * 4.0 - 1.0
    d1 = 2.0 - 0.25
    d0 = 1.0 + 0.5 * 0.25 - 0.5
    assert adv.tolist() == [d0 + 0.25 * d1, d1, d2]
    assert ppo.gae(
        np.array([1.0, 1.0]), np.zeros(2), np.zeros(2), 0.0, 1.0, 1.0
    ).tolist() == [2.0, 1.0]
    assert ppo.gae(
        np.array([1.0, 1.0]), np.zeros(2), np.zeros(2), 0.0, 1.0, 0.0
    ).tolist() == [1.0, 1.0]

    assert ppo.cut_off_reward(1, False, True, 10.0, 0.5) == 6.0
    assert ppo.cut_off_reward(1, True, False, 10.0, 0.5) == 1.0
    assert ppo.cut_off_reward(1, True, True, 10.0, 0.5) == 1.0
    assert ppo.cut_off_reward(1, False, False, 10.0, 0.5) == 1.0
    assert isinstance(ppo.cut_off_reward(np.float32(1), False, False, 0.0, 0.5), float)

    rng = np.random.default_rng(0)
    a, b = rng.normal(3, 2, (7, 2)), rng.normal(-1, 5, (4, 2))
    mean, var, count = ppo.fold(a.mean(0), a.var(0), 7, b)
    both = np.concatenate([a, b])
    assert (
        count == 11
        and np.allclose(mean, both.mean(0))
        and np.allclose(var, both.var(0))
    )


@pytest.mark.parametrize("kind", ["discrete", "box"])
def test_the_policy_and_value_gradients_are_the_derivatives_of_their_losses(kind):
    rng = np.random.default_rng(1)
    m, n, k = 6, 3, 2
    pi = ppo._net(rng, (n, 4, 4, k), 1.0)
    for key in pi:
        pi[key] = pi[key] + 0.3 * rng.standard_normal(pi[key].shape)
    if kind == "box":
        pi["log_std"] = rng.normal(0, 0.3, k)
        actions = rng.standard_normal((m, k))
    else:
        actions = rng.integers(0, k, m)
    X, A = rng.standard_normal((m, n)), rng.standard_normal(m)
    # Old log-probabilities far enough from the new ones that some ratios are clipped and some are not.
    old = rng.normal(-1.5 if kind == "discrete" else -3.0, 0.6, m)

    def loss(params):
        return ppo.policy_loss(params, kind, X, actions, old, A, 0.2, 0.05)[0]

    value, grads = ppo.policy_loss(pi, kind, X, actions, old, A, 0.2, 0.05)
    assert sorted(grads) == sorted(pi)
    clipped = 0
    for key, g in grads.items():
        for index in np.ndindex(pi[key].shape):
            up, down = {**pi, key: pi[key].copy()}, {**pi, key: pi[key].copy()}
            up[key][index] += 1e-6
            down[key][index] -= 1e-6
            numeric = (loss(up) - loss(down)) / 2e-6
            assert abs(numeric - g[index]) < 1e-5, (key, index, numeric, g[index])
    out, _ = ppo._forward(pi, X)
    if kind == "discrete":
        new = ppo._log_softmax(out)[np.arange(m), actions]
    else:
        z = (actions - out) / np.exp(pi["log_std"])
        new = np.sum(-0.5 * z**2 - pi["log_std"] - 0.5 * np.log(2 * np.pi), axis=1)
    ratio = np.exp(new - old)
    clipped = int(np.sum((ratio * A) > (np.clip(ratio, 0.8, 1.2) * A)))
    assert 0 < clipped < m, "the case must hold clipped and unclipped samples"
    assert np.sum(ratio > 1.2) > 0 and np.sum(ratio < 0.8) > 0, (
        "both clip bounds must be met"
    )
    bounded = np.minimum(ratio * A, np.clip(ratio, 0.8, 1.2) * A)
    assert np.isclose(
        ppo.policy_loss(pi, kind, X, actions, old, A, 0.2, 0.0)[0], -np.mean(bounded)
    )
    # Without clipping or entropy the loss is the plain surrogate.
    assert np.isclose(
        ppo.policy_loss(pi, kind, X, actions, old, A, 1e9, 0.0)[0], -np.mean(ratio * A)
    )
    assert ppo.policy_loss(pi, kind, X, actions, old, A, 0.2, 0.5)[0] != value

    vf = ppo._net(rng, (n, 4, 4, 1), 1.0)
    targets = rng.standard_normal(m)
    value, grads = ppo.value_loss(vf, X, targets)
    assert np.isclose(
        value, 0.5 * np.mean((ppo._forward(vf, X)[0][:, 0] - targets) ** 2)
    )
    for key, g in grads.items():
        for index in np.ndindex(vf[key].shape):
            up, down = {**vf, key: vf[key].copy()}, {**vf, key: vf[key].copy()}
            up[key][index] += 1e-6
            down[key][index] -= 1e-6
            numeric = (
                ppo.value_loss(up, X, targets)[0] - ppo.value_loss(down, X, targets)[0]
            ) / 2e-6
            assert abs(numeric - g[index]) < 1e-5, (key, index)


class Flat:
    """A gymnasium-shaped environment that ignores its seed: constant observation, two bounded actions, 5 steps."""

    def __init__(self, gym):
        self.observation_space = gym.spaces.Box(-10, 10, (2,))
        self.action_space = gym.spaces.Box(-0.1, 0.1, (2,))
        self.sent, self.t = [], 0

    def reset(self, seed=None):
        self.t = 0
        return np.array([5.0, -3.0]), {}

    def step(self, action):
        self.sent.append(action)
        self.t += 1
        return np.array([5.0, -3.0]), -float(np.sum(action**2)), False, self.t >= 5, {}


def test_training_sends_actions_within_the_bounds_keeps_the_observation_statistics_and_draws_from_its_seed():
    gym = pytest.importorskip("gymnasium")
    env = Flat(gym)
    policy, curve = ppo.train(
        env, ppo.Config(steps=64, rollout=32, epochs=1, minibatch=16, hidden=4), 0
    )
    sent = np.array(env.sent)
    assert sent.shape == (64, 2) and sent.dtype == np.float32
    # A unit-deviation Gaussian leaves [-0.1, 0.1] most of the time; what the environment got never did.
    assert (
        np.abs(sent).max() <= np.float32(0.1)
        and np.mean(np.abs(sent) == np.float32(0.1)) > 0.5
    )
    assert policy["log_std"].shape == (2,) and np.allclose(policy["low"], -0.1)
    assert np.allclose(policy["obs_mean"], [5.0, -3.0], atol=1e-3) and np.all(
        policy["obs_var"] < 1e-3
    )
    assert [p["episodes"] for p in curve] == [6, 12]
    other, _ = ppo.train(
        Flat(gym), ppo.Config(steps=64, rollout=32, epochs=1, minibatch=16, hidden=4), 1
    )
    assert not np.array_equal(policy["pi_W1"], other["pi_W1"])


def test_the_job_trains_from_its_seed_and_evaluates_from_seeds_a_million_on(
    tmp_path, monkeypatch
):
    pytest.importorskip("gymnasium")
    from argparse import Namespace

    from pi_embodied_services.rl import train as job

    seen = {}

    def fake_train(env, config, seed, on_update=None):
        seen["train"] = (seed, config.steps)
        return {"w": np.zeros(1)}, []

    def fake_evaluate(env, policy, episodes, seed):
        seen["evaluate"] = (episodes, seed)
        return {"episodes": episodes}

    monkeypatch.setattr(job.ppo, "train", fake_train)
    monkeypatch.setattr(job.ppo, "evaluate", fake_evaluate)
    args = Namespace(env="CartPole-v1", out=str(tmp_path / "o"), reward=None, seed=7, eval_episodes=3, imports=[], kwargs=None,
                     **{**ppo.config_dict(ppo.Config()), "steps": 11})  # fmt: skip
    body = job.run(args)
    assert seen == {"train": (7, 11), "evaluate": (3, 1_000_007)}
    assert body["seed"] == 7 and body["evaluation"] == {"episodes": 3}


def _constant_policy(action_bias):
    z = np.zeros
    return {
        "pi_W1": z((1, 2)), "pi_b1": z(2), "pi_W2": z((2, 2)), "pi_b2": z(2), "pi_W3": z((2, 2)),
        "pi_b3": np.array(action_bias, dtype=float), "obs_mean": z(1), "obs_var": np.ones(1),
    }  # fmt: skip


def test_evaluation_scores_by_the_environments_own_reward_from_its_own_seeds_and_reports_success_only_when_every_episode_does():
    env = Count(length=3)
    out = ppo.evaluate(env, _constant_policy([0.0, 1.0]), 2, 40)
    assert out == {
        "episodes": 2,
        "mean_task_return": 36.0,
        "min_task_return": 36.0,
        "mean_length": 3.0,
        "success_rate": None,
        "task_returns": [36.0, 36.0],
        "lengths": [3, 3],
        "successes": [None, None],
    }
    assert env.seeds == [40, 41] and env.actions == [1] * 6
    assert (
        ppo.evaluate(Count(truncate=True), _constant_policy([1.0, 0.0]), 1, 0)[
            "mean_length"
        ]
        == 3.0
    )

    replaced = RewardEnv(Count(length=2), lambda *a: 1000.0)
    assert (
        ppo.evaluate(replaced, _constant_policy([0.0, 0.0]), 1, 0)["mean_task_return"]
        == 23.0
    )

    assert (
        ppo.evaluate(Count(info={"is_success": True}), _constant_policy([0, 0]), 2, 0)[
            "success_rate"
        ]
        == 1.0
    )
    assert (
        ppo.evaluate(Count(info={"success": False}), _constant_policy([0, 0]), 2, 0)[
            "success_rate"
        ]
        == 0.0
    )
    assert (
        ppo.evaluate(
            Count(info={"is_success": False, "success": True}),
            _constant_policy([0, 0]),
            1,
            0,
        )["success_rate"]
        == 0.0
    )

    class Half(Count):
        def step(self, action):
            out = super().step(action)
            if len(self.seeds) == 1:
                out[4]["is_success"] = True
            return out

    half = ppo.evaluate(Half(), _constant_policy([0, 0]), 2, 0)
    assert half["success_rate"] is None and half["successes"] == [True, None]

    class Uneven(Count):
        def reset(self, seed=None):
            out = super().reset(seed=seed)
            self.length = 1 if len(self.seeds) == 1 else 3
            return out

    out = ppo.evaluate(Uneven(), _constant_policy([0, 0]), 2, 0)
    assert (out["mean_task_return"], out["min_task_return"], out["mean_length"]) == (
        23.5,
        11.0,
        2.0,
    )
    with pytest.raises(ValueError, match="episodes must be >= 1, not 0"):
        ppo.evaluate(env, _constant_policy([0, 0]), 0, 0)


def _job(tmp_path, *args):
    return subprocess.run(
        [sys.executable, "-m", "pi_embodied_services.rl.train", *args],
        capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1],
    )  # fmt: skip


def test_the_training_job_writes_the_policy_the_reward_program_and_its_account_and_never_overwrites(
    tmp_path,
):
    pytest.importorskip("gymnasium")
    program = tmp_path / "r.py"
    program.write_text(GOOD)
    out = tmp_path / "run" / "a"
    ran = _job(tmp_path, "--env", "CartPole-v1", "--out", str(out), "--reward", str(program), "--steps", "600",
               "--seed", "3", "--eval-episodes", "2", "--rollout", "256", "--lr", "0.001", "--import", "json")  # fmt: skip
    assert ran.returncode == 0, ran.stderr
    assert ran.stdout.splitlines()[-1] == str(out / "train.json")
    assert [json.loads(line)["steps"] for line in ran.stderr.splitlines()] == [
        256,
        512,
        600,
    ]
    body = json.loads((out / "train.json").read_text())
    assert sorted(p.name for p in out.iterdir()) == [
        "policy.npz",
        "reward.py",
        "train.json",
    ]
    assert (out / "reward.py").read_text() == GOOD
    assert body["reward_sha256"] == reward_sha256(GOOD)
    assert body["policy"] == {
        "file": "policy.npz",
        "sha256": hashlib.sha256((out / "policy.npz").read_bytes()).hexdigest(),
    }
    assert (body["env"], body["imports"], body["trainer"], body["seed"]) == (
        "CartPole-v1",
        ["json"],
        "ppo-numpy",
        3,
    )
    assert body["spaces"] == {"obs_dim": 4, "kind": "discrete", "act_dim": 2}
    assert body["config"] == {
        **ppo.config_dict(ppo.Config()),
        "steps": 600,
        "rollout": 256,
        "lr": 0.001,
    }
    assert body["evaluation"]["episodes"] == 2 and [
        p["steps"] for p in body["curve"]
    ] == [256, 512, 600]
    assert body["gymnasium"] == __import__("gymnasium").__version__
    # The curve's two columns differ under a program, and the evaluation is of the environment's own reward.
    assert body["curve"][-1]["mean_return"] != body["curve"][-1]["mean_task_return"]
    assert body["evaluation"]["mean_task_return"] == body["evaluation"]["mean_length"]
    policy = dict(np.load(out / "policy.npz"))
    assert ppo.act(policy, np.zeros(4)) in (0, 1)

    again = _job(tmp_path, "--env", "CartPole-v1", "--out", str(out), "--steps", "300")
    assert (
        again.returncode == 1
        and "already exists: a training job never overwrites another's" in again.stderr
    )
    assert json.loads((out / "train.json").read_text()) == body

    own = tmp_path / "own"
    ran = _job(
        tmp_path,
        "--env",
        "CartPole-v1",
        "--out",
        str(own),
        "--steps",
        "300",
        "--eval-episodes",
        "1",
    )
    assert ran.returncode == 0, ran.stderr
    body = json.loads((own / "train.json").read_text())
    assert (
        body["reward_sha256"] is None
        and not (own / "reward.py").exists()
        and body["seed"] == 0
    )
    assert body["curve"][-1]["mean_return"] == body["curve"][-1]["mean_task_return"]

    def refused(why, *args):
        target = tmp_path / "refused"
        ran = _job(
            tmp_path,
            "--env",
            "CartPole-v1",
            "--out",
            str(target),
            "--steps",
            "300",
            *args,
        )
        assert ran.returncode == 1 and ran.stdout == "" and why in ran.stderr, (
            ran.stderr
        )
        assert ran.stderr.startswith("rl.train: ") and not target.exists()

    bad = tmp_path / "bad.py"
    bad.write_text(
        "import os\ndef reward(obs, action, next_obs, info):\n    return 0\n"
    )
    refused("imports 'os'", "--reward", str(bad))
    bad.write_text("def reward(obs, action, next_obs, info):\n    return None\n")
    refused("`reward` returned NoneType", "--reward", str(bad))
    refused("No such file", "--reward", str(tmp_path / "missing.py"))
    refused("gamma must be in [0, 1]", "--gamma", "2")
    refused("--eval-episodes must be >= 1, not 0", "--eval-episodes", "0")
    refused("No module named 'no_such_module_here'", "--import", "no_such_module_here")


def test_kwargs_are_one_json_object_of_keyword_names_with_numbers_a_record_keeps():
    assert env_kwargs.parse(None) == {} and env_kwargs.parse("{}") == {}
    text = '{"g": 9.81, "mode": "rgb", "n": -9007199254740991, "big": 1e300, "flag": true, "none": null, "nest": {"a b": [1, "x"]}}'
    assert env_kwargs.parse(text) == {
        "g": 9.81,
        "mode": "rgb",
        "n": -(2**53 - 1),
        "big": 1e300,
        "flag": True,
        "none": None,
        "nest": {"a b": [1, "x"]},
    }
    for bad, why in (
        ("{g: 1}", "--kwargs is not JSON: "),
        ("", "--kwargs is not JSON: "),
        ("[1]", r"--kwargs must be a JSON object of keyword arguments, not \[1\]"),
        ('"g=1"', "--kwargs must be a JSON object of keyword arguments"),
        ("3", "--kwargs must be a JSON object of keyword arguments"),
        ("null", "--kwargs must be a JSON object of keyword arguments"),
        ('{"a b": 1}', "--kwargs: 'a b' is not a keyword argument's name"),
        ('{"1a": 1}', "--kwargs: '1a' is not a keyword argument's name"),
        ('{"": 1}', "--kwargs: '' is not a keyword argument's name"),
        ('{"a\\n": 1}', "is not a keyword argument's name"),
        ('{"id": "X-v0"}', "--kwargs: id is gymnasium.make's own argument"),
        ('{"n": 9007199254740992}', "--kwargs: n is 9007199254740992, a whole number past 9007199254740991"),
        ('{"n": -9007199254740992}', "--kwargs: n is -9007199254740992, a whole number past"),
        ('{"a": [0, {"b": 9007199254740993}]}', r"--kwargs: a\[1\]\.b is 9007199254740993"),
        ('{"x": 1e999}', "--kwargs: x is not a finite number"),
        ('{"a": {"x": [-1e999]}}', r"--kwargs: a\.x\[0\] is not a finite number"),
        ('{"x": NaN}', "--kwargs: NaN is not JSON"),
        ('{"x": -Infinity}', "--kwargs: -Infinity is not JSON"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=why):
            env_kwargs.parse(bad)


def test_a_kwarg_is_a_file_when_its_string_has_a_slash_and_names_an_existing_regular_file(
    tmp_path,
):
    scene = tmp_path / "scene.txt"
    scene.write_text("2.0\n")
    (tmp_path / "dir").mkdir()
    (tmp_path / "link.txt").symlink_to(scene)
    sha = hashlib.sha256(b"2.0\n").hexdigest()
    text = json.dumps(
        {
            "rel": "./scene.txt",
            "abs": str(scene),
            "link": "./link.txt",
            "bare": "scene.txt",
            "folder": "./dir",
            "missing": "./nothing.txt",
            "nested": ["./scene.txt", {"p": "./scene.txt"}],
            "g": 1.5,
            "nul": "./scene.txt\x00",
        }
    )
    kw = EnvKwargs.read(text, tmp_path)
    here = str(scene.resolve())
    assert kw.assets == {
        "rel": {"file": here, "sha256": sha},
        "abs": {"file": here, "sha256": sha},
        "link": {"file": here, "sha256": sha},
    }
    # Everything else is passed and recorded as it was given, a bare name that is a file's too.
    assert kw.given == {
        "bare": "scene.txt",
        "folder": "./dir",
        "missing": "./nothing.txt",
        "nested": ["./scene.txt", {"p": "./scene.txt"}],
        "g": 1.5,
        "nul": "./scene.txt\x00",
    }
    assert kw.record() == {"kwargs": kw.given, "assets": kw.assets}
    assert kw.digests() == {"rel": sha, "abs": sha, "link": sha}
    # The working directory they were read in is kept for a sandboxed child, whatever the base.
    assert kw.cwd == __import__("os").getcwd() and EnvKwargs().cwd == kw.cwd
    assert EnvKwargs.read(None).record() == {"kwargs": {}, "assets": {}}
    # The digest is of the file's bytes: another content is another digest, at the same path.
    scene.write_text("3.0\n")
    again = EnvKwargs.read('{"rel": "./scene.txt"}', tmp_path)
    assert again.assets["rel"] == {
        "file": here,
        "sha256": hashlib.sha256(b"3.0\n").hexdigest(),
    }
    # A relative path is read against the working directory when no base is given.
    assert EnvKwargs.read('{"rel": "./scene.txt"}').assets == {}
    if hasattr(scene, "chmod") and __import__("os").geteuid() != 0:
        scene.chmod(0)
        with pytest.raises(
            ValueError, match="--kwargs: rel names the file .*cannot be read"
        ):
            EnvKwargs.read('{"rel": "./scene.txt"}', tmp_path)
        scene.chmod(0o644)


def test_the_environment_is_made_with_the_kwargs_and_its_file_must_stay_the_one_digested(
    tmp_path,
):
    pytest.importorskip("gymnasium")
    import kwargs_env  # noqa: F401 (registers KwFile-v0)

    # Pendulum without gravity: with no torque the angular velocity never changes.
    def spin(kwargs):
        env = EnvKwargs.read(kwargs).make("Pendulum-v1")
        first, _ = env.reset(seed=0)
        for _ in range(5):
            obs, *_ = env.step(np.zeros(1, dtype=np.float32))
        g = env.unwrapped.g
        env.close()
        return g, float(first[2]), float(obs[2])

    g, before, after = spin('{"g": 0.0}')
    assert g == 0.0 and after == before
    g, before, after = spin(None)
    assert g == 10.0 and abs(after - before) > 0.1
    with pytest.raises(
        ValueError,
        match="--kwargs: Pendulum-v1 does not take them: .*unexpected keyword argument 'nope'",
    ):
        EnvKwargs.read('{"nope": 1}').make("Pendulum-v1")
    # Only a keyword the constructor lacks is reported so. A TypeError raised in the constructor's
    # body is a fault of the environment's, and comes through as itself, with its traceback.
    with pytest.raises(TypeError, match=r"float\(\) argument must be") as raised:
        EnvKwargs.read('{"offset": null}').make("KwRoot-v0")
    assert "does not take them" not in str(raised.value)
    # (gymnasium re-raises a creator's TypeError with the id added; the constructor's is its context.)
    assert "__init__" in [
        f.name for f in traceback.extract_tb(raised.value.__context__.__traceback__)
    ]
    # So does the constructor's own call with a keyword that is none of the kwargs.
    with pytest.raises(TypeError, match="unexpected keyword argument 'nope'") as raised:
        EnvKwargs.read('{"broken": true}').make("KwRoot-v0")
    assert "does not take them" not in str(raised.value)
    with pytest.raises(
        ValueError,
        match="--kwargs: KwRoot-v0 does not take them: .*unexpected keyword argument 'scene'",
    ):
        EnvKwargs.read('{"offset": null, "scene": "x"}').make("KwRoot-v0")

    scene = tmp_path / "scene.txt"
    scene.write_text("2.0\n")
    kw = EnvKwargs.read('{"scene": "./scene.txt", "scale": 0.5}', tmp_path)
    env = kw.make("KwFile-v0")
    # The environment is given the absolute path, whatever directory it reads from.
    assert env.unwrapped.scene == str(scene.resolve()) and env.unwrapped.gain == 1.0
    env.close()
    # A file edited after it was digested is refused before an environment is made from it...
    scene.write_text("5.0\n")
    made = []
    kwargs_env.FileEnv.__init__, real = (
        lambda self, *a, **k: (made.append(1), real(self, *a, **k))[1],
        kwargs_env.FileEnv.__init__,
    )
    try:
        with pytest.raises(
            ValueError,
            match=r"--kwargs: scene's file .*scene\.txt changed while the job ran",
        ):
            kw.make("KwFile-v0")
        assert made == []
        # ... and one that changes while the environment is made, after it.
        kw = EnvKwargs.read('{"scene": "./scene.txt", "rewrite": "always"}', tmp_path)
        with pytest.raises(ValueError, match="changed while the job ran"):
            kw.make("KwFile-v0")
        assert made == [1]
        scene.unlink()
        with pytest.raises(ValueError, match="scene's file .* can no longer be read"):
            kw.make("KwFile-v0")
        assert made == [1]
    finally:
        kwargs_env.FileEnv.__init__ = real


def test_the_training_job_makes_its_environments_with_the_kwargs_and_records_them_and_the_files_digests(
    tmp_path, monkeypatch, capsys
):
    pytest.importorskip("gymnasium")
    from pi_embodied_services.rl import describe, train

    tiny = ["--steps", "512", "--rollout", "256", "--epochs", "1", "--hidden", "8", "--eval-episodes", "1"]  # fmt: skip

    def job(name, env, *args):
        out = tmp_path / name
        code = train.main(["--env", env, "--out", str(out), *tiny, *args])
        err = capsys.readouterr().err
        body = (
            json.loads((out / "train.json").read_text())
            if (out / "train.json").exists()
            else None
        )
        return code, body, err

    code, plain, err = job("plain", "Pendulum-v1")
    assert code == 0, err
    assert (plain["kwargs"], plain["assets"]) == ({}, {})
    code, body, err = job("g", "Pendulum-v1", "--kwargs", '{"g": 0.0}')
    assert code == 0, err
    assert (body["kwargs"], body["assets"]) == ({"g": 0.0}, {})
    # Training and evaluation both ran without gravity: the same seeds, other returns.
    assert (
        body["curve"][-1]["mean_task_return"] != plain["curve"][-1]["mean_task_return"]
    )
    assert (
        body["evaluation"]["mean_task_return"]
        != plain["evaluation"]["mean_task_return"]
    )

    monkeypatch.chdir(tmp_path)
    scene = tmp_path / "scene.txt"
    scene.write_text("2.0\n")
    kwargs = ["--import", "kwargs_env", "--kwargs", '{"scene": "./scene.txt", "scale": 1.0}']  # fmt: skip
    code, two, err = job("two", "KwFile-v0", *kwargs)
    assert code == 0, err
    assert two["kwargs"] == {"scale": 1.0}
    assert two["assets"] == {
        "scene": {
            "file": str(scene.resolve()),
            "sha256": hashlib.sha256(b"2.0\n").hexdigest(),
        }
    }
    scene.write_text("4.0\n")
    code, four, err = job("four", "KwFile-v0", *kwargs)
    assert code == 0, err
    assert four["assets"]["scene"]["sha256"] == hashlib.sha256(b"4.0\n").hexdigest()
    assert four["kwargs"] == two["kwargs"]
    # The file's content is the gain: the same seeds, another environment, other returns.
    assert (
        four["evaluation"]["mean_task_return"] != two["evaluation"]["mean_task_return"]
    )

    for bad, why in (
        ("{g: 1}", "rl.train: --kwargs is not JSON: "),
        ("[]", "rl.train: --kwargs must be a JSON object of keyword arguments, not []"),
        ('{"n": 9007199254740993}', "rl.train: --kwargs: n is 9007199254740993"),
        ('{"nope": 1}', "rl.train: --kwargs: Pendulum-v1 does not take them: "),
    ):
        code, body, err = job("refused", "Pendulum-v1", "--kwargs", bad)
        assert code == 1 and body is None and err.startswith(why), err
        assert not (tmp_path / "refused").exists()
    code, body, err = job("edited", "KwFile-v0", "--import", "kwargs_env", "--kwargs",
                          '{"scene": "./scene.txt", "rewrite": "always"}')  # fmt: skip
    assert code == 1 and body is None and "changed while the job ran" in err

    # The description is of the environment the kwargs make.
    scene.write_text("4.0\n")
    assert (
        describe.describe("KwFile-v0", ["kwargs_env"], '{"scene": "./scene.txt"}')[
            "env"
        ]
        == "KwFile-v0"
    )
    assert describe.main(["--env", "KwFile-v0", "--import", "kwargs_env"]) == 1
    assert "missing 1 required positional argument: 'scene'" in capsys.readouterr().err
    assert describe.main(["--env", "Pendulum-v1", "--kwargs", "[1]"]) == 1
    assert (
        capsys.readouterr().err
        == "rl.describe: --kwargs must be a JSON object of keyword arguments, not [1]\n"
    )


#: How many evaluation episodes the environments ``paid`` made have started, by what they pay.
JUDGED: dict[str, int] = {}


def paid(pay: str = "fine", bounded: bool = True):
    """An environment of four-step episodes that pays what ``pay`` says: 1 (``fine``), a NaN from
    the first step (``nan``), 1 for an observation that is none (``blind``), or a NaN only in the
    episodes an evaluation runs (``late``: those are reset with seeds from a million on)."""
    import gymnasium

    class Paid(gymnasium.Env):
        def __init__(self):
            self.observation_space = gymnasium.spaces.Box(-1, 1, (2,), np.float32)
            edge = 1.0 if bounded else np.inf
            self.action_space = gymnasium.spaces.Box(-edge, edge, (1,), np.float32)
            self.t, self.judged = 0, False
            self.rng = np.random.default_rng(0)

        def reset(self, *, seed=None, options=None):
            self.t = 0
            self.judged = seed is not None and seed >= 1_000_000
            JUDGED[pay] = JUDGED.get(pay, 0) + self.judged
            return self.rng.uniform(-1, 1, 2).astype(np.float32), {}

        def step(self, action):
            self.t += 1
            reward = float("nan") if pay == "nan" or (pay == "late" and self.judged) else 1.0  # fmt: skip
            obs = self.rng.uniform(-1, 1, 2).astype(np.float32)
            if pay == "blind":
                obs[1] = np.nan
            return obs, reward, False, self.t == 4, {}

    return Paid()


def test_a_training_that_is_not_finite_fails_with_what_was_not_and_writes_nothing(
    tmp_path, capsys
):
    gymnasium = pytest.importorskip("gymnasium")
    from pi_embodied_services.rl import train

    if "Paid-v0" not in gymnasium.registry:
        # The checker gymnasium wraps a new environment in warns of a NaN reward; the job must see it.
        gymnasium.register(id="Paid-v0", entry_point=paid, disable_env_checker=True)
    tiny = ["--steps", "64", "--rollout", "32", "--epochs", "2", "--minibatch", "16", "--hidden", "4", "--eval-episodes", "2"]  # fmt: skip

    def job(name, *args):
        out = tmp_path / name
        code = train.main(["--env", "Paid-v0", "--out", str(out), *tiny, *args])
        return code, out, capsys.readouterr()

    def failed(name, why, *args):
        code, out, said = job(name, *args)
        assert code == 1 and said.out == "" and not out.exists(), name
        last = said.err.splitlines()[-1]
        assert last == f"rl.train: the training is not finite ({why} holds a NaN or an infinity): no policy is written", name  # fmt: skip
        # What was printed on the way is strict JSON too: no line of progress holds a NaN.
        for line in said.err.splitlines()[:-1]:
            json.loads(line, parse_constant=lambda c: pytest.fail(f"{name}: {line}"))
        return said.err.splitlines()[:-1]

    # A reward that is no number shows in the curve at the first update, and the job stops there.
    assert failed("nan", "the curve's mean_return after 32 steps", "--kwargs", '{"pay": "nan"}') == []  # fmt: skip
    # An observation that is none leaves the curve finite and the networks NaN: found at the end.
    assert len(failed("blind", "the policy's pi_W1", "--kwargs", '{"pay": "blind"}')) == 2  # fmt: skip
    # Such a policy is not evaluated: the job ends on what the training left, not on what an
    # environment makes of commands that are no numbers.
    assert JUDGED["blind"] == 0
    # A policy that is sound, and an evaluation that is not.
    assert len(failed("late", "the evaluation's mean_task_return", "--kwargs", '{"pay": "late"}')) == 2  # fmt: skip
    assert JUDGED["late"] == 2
    # A hyperparameter the account could not state as JSON is refused before anything runs.
    code, out, said = job("rate", "--lr", "inf")
    assert code == 1 and not out.exists()
    assert said.err == "rl.train: --lr must be a finite number, not inf\n"

    # A training whose numbers are all finite is what it always was: exit 0, the path as the last
    # line, a line of progress per update, and an account written as json.dumps writes it.
    for name, args in (("fine", []), ("free", ["--kwargs", '{"bounded": false}'])):
        code, out, said = job(name, *args)
        assert code == 0, said.err
        assert said.out == f"{out / 'train.json'}\n"
        text = (out / "train.json").read_text()
        body = json.loads(text, parse_constant=lambda c: pytest.fail(c))
        assert text == json.dumps(body, indent=2) + "\n"
        assert list(body) == ["env", "kwargs", "assets", "imports", "gymnasium", "spaces", "reward_sha256", "trainer", "config", "seed", "curve", "evaluation", "policy"]  # fmt: skip
        assert said.err.splitlines() == [json.dumps(p) for p in body["curve"]]
        assert [p["steps"] for p in body["curve"]] == [32, 64]
        assert body["evaluation"]["task_returns"] == [4.0, 4.0]
        assert sorted(p.name for p in out.iterdir()) == ["policy.npz", "train.json"]
    # The bounds of an action space without any are the environment's, not a result that failed.
    free = np.load(tmp_path / "free" / "policy.npz")
    assert np.all(np.isinf(free["low"])) and np.all(np.isinf(free["high"]))


def test_not_finite_names_the_first_number_of_a_training_that_is_none():
    policy = {"pi_W1": np.zeros((2, 2)), "obs_var": np.ones(2), "low": np.array([-np.inf]), "high": np.array([np.inf])}  # fmt: skip
    curve = [{"steps": 8, "episodes": 0, "mean_return": None, "mean_task_return": None}, {"steps": 16, "episodes": 2, "mean_return": 1.0, "mean_task_return": 1.0}]  # fmt: skip
    evaluation = {"episodes": 2, "mean_task_return": 1.0, "success_rate": None, "task_returns": [1.0, 1.0], "lengths": [4, 4], "successes": [None, True]}  # fmt: skip
    assert ppo.not_finite(policy, curve, evaluation) is None
    assert ppo.not_finite({}, [], {}) is None
    for bad in (np.nan, np.inf, -np.inf):
        assert ppo.not_finite({**policy, "obs_var": np.array([1.0, bad])}, curve, evaluation) == "the policy's obs_var"  # fmt: skip
        assert ppo.not_finite(policy, [curve[0], {**curve[1], "mean_task_return": float(bad)}], evaluation) == "the curve's mean_task_return after 16 steps"  # fmt: skip
        assert ppo.not_finite(policy, curve, {**evaluation, "task_returns": [1.0, float(bad)]}) == "the evaluation's task_returns"  # fmt: skip
        assert ppo.not_finite(policy, curve, {**evaluation, "mean_task_return": float(bad)}) == "the evaluation's mean_task_return"  # fmt: skip
    # The policy first, then the curve, then the evaluation.
    nan = float("nan")
    assert ppo.not_finite({"vf_b1": np.array([nan])}, [{"steps": 1, "mean_return": nan}], {"mean_length": nan}) == "the policy's vf_b1"  # fmt: skip
    assert ppo.not_finite({}, [{"steps": 1, "mean_return": nan}], {"mean_length": nan}) == "the curve's mean_return after 1 steps"  # fmt: skip


def test_the_documentation_is_the_environments_own_without_its_reward():
    from pi_embodied_services.rl import describe

    said = describe.describe("Pendulum-v1", [])["documentation"]
    assert "cos(theta)" in said and "sin(theta)" in said
    assert "reward" not in said.lower() and "16.27" not in said
    assert len(said) <= describe.MAX_DOCUMENTATION

    class Plain:
        pass

    class Child(Plain):
        """A box.

        ## Observation
        Two numbers.

        ## Rewards
        Minus the distance.

        Squared, it is 0.1 * d**2.

        ## Episode End
        After 5 steps.

        The return is high when it is near.
        """

    class Grandchild(Child):
        pass

    got = describe.documentation(Child)
    assert got == (
        "A box.\n\n## Observation\nTwo numbers.\n\n## Episode End\nAfter 5 steps."
    )
    # A class says nothing for the one it comes from: its numbers may mean another thing.
    assert describe.documentation(Plain) is None
    assert describe.documentation(Grandchild) is None
    long = type("Long", (), {"__doc__": "\n\n".join(["a" * 999] * 10)})
    assert describe.documentation(long) == "\n\n".join(["a" * 999] * 5)


def test_a_reward_may_name_its_terms_and_a_plain_number_stays_one():
    assert split_reward(2) == (2.0, None)
    assert split_reward((1.5, {"near": np.float32(1.0), "slow": 0.5})) == (
        1.5,
        {"near": 1.0, "slow": 0.5},
    )
    assert split_reward((1.0, {})) == (1.0, {})
    for bad, why in (
        ((1.0,), "a tuple that is not"),
        ((1.0, 2.0), "a tuple that is not"),
        ((1.0, {}, {}), "a tuple that is not"),
        (("x", {}), "returned str"),
        ((math.nan, {}), "returned nan"),
        ((1.0, {"near": math.inf}), "term near: `reward` returned inf"),
        ((1.0, {"near": None}), "term near"),
        ((1.0, {"two words": 1.0}), "not an identifier"),
        ((1.0, {"a" * 49: 1.0}), "not an identifier"),
        ((1.0, {1: 1.0}), "not an identifier"),
        ((1.0, {f"t{i}": 0.0 for i in range(17)}), "17 terms: at most 16 are taken"),
        ([1.0, {}], "returned list"),
    ):
        with pytest.raises(RewardError, match=why):
            split_reward(bad)


def test_the_curve_has_each_terms_mean_sum_over_an_episode_and_none_without_terms():
    import gymnasium

    def env(length, fn):
        made = Count(length=length)
        made.action_space = gymnasium.spaces.Discrete(2)
        return RewardEnv(made, fn)

    def paid(obs, action, next_obs, info):
        left = {"early": 1.0} if next_obs[0] < 2 else {}
        return 3.0, {"base": 2.0, **left}

    config = ppo.Config(steps=30, rollout=15, epochs=1)
    _, curve = ppo.train(env(5, paid), config, 0)
    assert curve[-1]["mean_return"] == 15.0
    first = curve[-1]["terms"]
    assert first["base"] == 10.0 and 0 < first["early"] < 5.0, (
        "a step without the term adds 0"
    )
    _, plain = ppo.train(env(5, lambda *a: 3.0), config, 0)
    assert all("terms" not in p for p in plain)
    assert [p["mean_return"] for p in plain] == [p["mean_return"] for p in curve]
    # Nothing finished yet: no mean to give.
    _, early = ppo.train(env(50, paid), config, 0)
    assert early[0]["mean_return"] is None and "terms" not in early[0]
    where = ppo.not_finite({}, [{"steps": 5, "terms": {"base": math.inf}}], {})
    assert where == "the curve's term base after 5 steps"


def test_the_source_shown_holds_nothing_of_the_reward():
    import gymnasium

    from pi_embodied_services.rl.describe import describe, source

    d = describe("Pendulum-v1", [], with_source=True)
    assert "newthdot" in d["source"] and "costs" not in d["source"]
    assert "source" not in describe("Pendulum-v1", [])
    for name in ("CartPole-v1", "MountainCarContinuous-v0", "Acrobot-v1"):
        env = gymnasium.make(name)
        text = source(type(env.unwrapped))
        assert "reward" not in text.lower() and "def step" in text, name

    class Paid:
        """Pays for r."""

        def __init__(self, reward_weight=3.0, length=5):
            self.w = reward_weight
            self.length = length

        def _bonus(self):
            return 7.0

        def _reward_scale(self):
            return 41.0

        def step(self, action):
            # pays 7 for nothing
            far = abs(self.x - action)
            r = -far * 31.0
            if far < 0.25:
                r += self._bonus()
            for weight in self.reward_terms:
                far += 1
            return self.obs, r, far < 0.5, False, {"r": r, "far": far}

    text = source(Paid)
    assert "far = abs(self.x - action)" in text and "self.length = length" in text
    for leaked in (
        "31.0",
        "41.0",
        "reward",
        "pays",
        "Pays",
        "3.0",
        '"r"',
        "'r'",
    ):
        assert leaked not in text, leaked
    assert not re.search(r"\br\b", text), "the reward's own name"

    assert "return (self.obs, ..., far < 0.5, False" in text, "the step is shown whole"

    class Direct:
        def step(self, action):
            self.x = self.x + action
            self._last = -53.0 * self.x
            return (
                self._obs(),
                2.0 * self._last - 59.0 * abs(self.x),
                False,
                False,
                {"last": self._last},
            )

        def _obs(self):
            return [self.x]

    text = source(Direct)
    # The state the reward reads stays, what only the reward reads goes.
    assert "self.x = self.x + action" in text and "return [self.x]" in text
    assert (
        "53.0" not in text
        and "59.0" not in text
        and "_last" not in text.split("return")[0]
    )

    class Calls(Paid):
        def step(self, action):
            return super().step(action)

    with pytest.raises(ValueError, match="does not return the five values"):
        source(Calls)


def test_a_training_starts_from_a_policy_of_its_own_kind_and_says_so(tmp_path, capsys):
    pytest.importorskip("gymnasium")
    from pi_embodied_services.rl import train

    def job(name, *args):
        small = (
            "--hidden",
            "8",
            "--rollout",
            "64",
            "--epochs",
            "1",
            "--eval-episodes",
            "1",
        )
        code = train.main(
            ["--env", "CartPole-v1", "--out", str(tmp_path / name), *small, *args]
        )
        return code, capsys.readouterr().err

    assert job("a", "--steps", "64")[0] == 0
    first = json.loads((tmp_path / "a" / "train.json").read_text())
    assert "init" not in first
    start = str(tmp_path / "a" / "policy.npz")
    assert job("b", "--steps", "64", "--init", start)[0] == 0
    said = json.loads((tmp_path / "b" / "train.json").read_text())
    assert said["init"] == {
        "file": str(Path(start).resolve()),
        "sha256": first["policy"]["sha256"],
    }
    code, err = job("c", "--steps", "64", "--init", start, "--hidden", "16")
    assert code == 1 and "--init" in err and "not float" in err
    code, err = job(
        "d", "--steps", "64", "--init", start, "--trainer", "sb3-ppo", "--rollout", "64"
    )
    assert code == 1 and "starts from scratch" in err
