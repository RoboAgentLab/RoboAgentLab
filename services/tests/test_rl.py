"""Reward programs (rl/reward.py), the numpy PPO (rl/ppo.py) and the training job (rl/train.py)."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pi_embodied_services.rl import ppo
from pi_embodied_services.rl.reward import (
    RewardEnv,
    RewardError,
    as_reward,
    check_reward,
    load_reward,
    reward_sha256,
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
    args = Namespace(env="CartPole-v1", out=str(tmp_path / "o"), reward=None, seed=7, eval_episodes=3, imports=[],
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
