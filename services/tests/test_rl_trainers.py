"""The trainers behind rl.train (rl/sb3.py, rl/rsl.py over rl/vec.py) on toy environments: they really train,
and what they export is what is evaluated and written. Skipped where the library is not installed."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from pi_embodied_services.rl import policy, ppo, rsl, sb3, train, vec
from pi_embodied_services.rl.env_kwargs import EnvKwargs

sys.path.insert(0, str(Path(__file__).parent))
import rl_toys  # noqa: E402, F401

TERMS = (
    "def reward(obs, action, next_obs, info):\n"
    "    far = -abs(float(next_obs[0]) - float(next_obs[1]))\n"
    "    effort = -0.01 * float(action[0]) ** 2\n"
    "    return far + effort, {'far': far, 'effort': effort}\n"
)


def job(tmp_path, capsys, *args, env="ToyPoint-v0"):
    out = tmp_path / "job"
    code = train.main(
        [
            "--env",
            env,
            "--out",
            str(out),
            "--import",
            "rl_toys",
            "--eval-episodes",
            "5",
            *args,
        ]
    )
    err = capsys.readouterr().err
    return (
        code,
        (json.loads((out / "train.json").read_text()) if code == 0 else err),
        out,
    )


def test_an_untrained_choice_of_trainer_is_told_apart_before_anything_runs(
    tmp_path, capsys
):
    code, err, _ = job(tmp_path, capsys, env="vec:rl_toys:VecPoint")
    assert code == 1 and "it needs --trainer rsl-rl-ppo" in err
    reward = tmp_path / "r.py"
    reward.write_text(TERMS)
    code, err, _ = job(
        tmp_path,
        capsys,
        "--trainer",
        "rsl-rl-ppo",
        "--reward",
        str(reward),
        env="vec:rl_toys:VecPoint",
    )
    assert code == 1 and "takes no --reward" in err
    # A hyperparameter belongs to its trainer.
    with pytest.raises(SystemExit):
        job(tmp_path, capsys, "--tau", "0.1")
    with pytest.raises(SystemExit):
        job(tmp_path, capsys, "--trainer", "sb3-sac", "--rollout", "8")
    assert not (tmp_path / "job").exists()


@pytest.mark.parametrize(
    ("algorithm", "steps"), [("ppo", 12_000), ("sac", 2000), ("td3", 2000)]
)
def test_stable_baselines3_trains_through_the_job(tmp_path, capsys, algorithm, steps):
    pytest.importorskip("stable_baselines3")
    reward = tmp_path / "r.py"
    reward.write_text(TERMS)
    code, t, out = job(
        tmp_path, capsys, "--trainer", f"sb3-{algorithm}", "--steps", str(steps), "--hidden", "32", "--reward", str(reward)
    )  # fmt: skip
    assert code == 0, t
    assert (
        t["trainer"] == f"sb3-{algorithm}"
        and "stable-baselines3" in t["trainer_versions"]
    )
    # Standing still pays about -13 an episode.
    assert t["evaluation"]["mean_task_return"] > -6.0
    assert set(t["curve"][-1]["terms"]) == {"far", "effort"}
    assert all(isinstance(v, (int, float)) for v in t["config"].values())
    loaded = policy.load(out)
    assert (
        loaded.info["sha256"] == t["policy"]["sha256"]
        and loaded.info["format"] == "pi-mlp/1"
    )
    env = EnvKwargs().make("ToyPoint-v0")
    again = ppo.evaluate(env, {}, 5, 1_000_000, loaded.act)
    assert again == t["evaluation"]


def test_her_needs_goals_a_long_enough_start_and_the_environments_own_reward(
    tmp_path, capsys
):
    pytest.importorskip("stable_baselines3")
    sac = ("--trainer", "sb3-sac", "--her", "4", "--hidden", "32")
    code, err, _ = job(tmp_path, capsys, *sac)
    assert code == 1 and "her needs an environment with goals" in err
    code, err, _ = job(tmp_path, capsys, *sac, "--starts", "10", env="ToyGoal-v0")
    assert code == 1 and "starts must be at least the episode's step limit (20)" in err
    reward = tmp_path / "r.py"
    reward.write_text("def reward(obs, action, next_obs, info):\n    return 0.0\n")
    code, err, _ = job(
        tmp_path, capsys, *sac, "--reward", str(reward), env="ToyGoal-v0"
    )
    assert code == 1 and "it takes no --reward" in err
    code, t, out = job(tmp_path, capsys, *sac, "--steps", "2500", env="ToyGoal-v0")
    assert code == 0, t
    assert t["evaluation"]["mean_task_return"] > t["curve"][0]["mean_task_return"]
    assert policy.load(out).info["obs"] == {
        "achieved_goal": 1,
        "desired_goal": 1,
        "observation": 1,
    }


def test_an_off_policy_trainer_needs_bounded_numbers_as_actions(tmp_path, capsys):
    pytest.importorskip("stable_baselines3")
    code, err, _ = job(tmp_path, capsys, "--trainer", "sb3-td3", env="CartPole-v1")
    assert code == 1 and "takes actions within finite bounds" in err


@pytest.mark.parametrize(
    "env", ["ToyPoint-v0", "vec:rl_toys:VecPoint", "vec:rl_toys:rsl_env"]
)
def test_rsl_rl_trains_on_copies_a_vectorised_simulator_and_an_rsl_rl_environment(
    tmp_path, capsys, env
):
    pytest.importorskip("rsl_rl")
    code, t, out = job(
        tmp_path, capsys, "--trainer", "rsl-rl-ppo", "--steps", "15000", "--hidden", "32", "--kwargs", '{"start": 0.5}', env=env
    )  # fmt: skip
    assert code == 0, t
    assert t["trainer"] == "rsl-rl-ppo" and t["spaces"] == {
        "obs_dim": 2,
        "kind": "box",
        "act_dim": 1,
    }
    # Rounded up to whole rollouts of all copies.
    assert t["curve"][-1]["steps"] == 15_360 and t["kwargs"] == {"start": 0.5}
    assert (
        t["evaluation"]["mean_task_return"] > -5.0 > t["curve"][0]["mean_task_return"]
    )
    # rsl_rl's own interface says nothing of success, nor of the action's bounds.
    assert (t["evaluation"]["success_rate"] is None) == (env == "vec:rl_toys:rsl_env")
    assert policy.load(out).info["act_dim"] == 1


def test_a_policy_that_does_not_act_as_the_trained_one_is_not_written():
    layers = [(np.array([[1.0], [0.0]]), np.zeros(1))]
    arrays = policy.mlp_arrays(
        layers, kind="box", activation="tanh", low=[-1], high=[1]
    )
    seen = [np.array([0.3, 0.0]), np.array([5.0, 0.0])]
    sb3.same(arrays, lambda o: np.clip(o[:1], -1, 1), seen)
    with pytest.raises(ValueError, match="does not act as the trained one"):
        sb3.same(arrays, lambda o: np.clip(o[:1] + 0.01, -1, 1), seen)


def test_the_vectorised_contract_names_what_is_missing_and_an_episode_that_never_ends(
    monkeypatch,
):
    kwargs = EnvKwargs()
    with pytest.raises(ValueError, match="expected vec:<module>:<callable>"):
        vec.make_vec("vec:rl_toys:Nothing", 2, kwargs)
    monkeypatch.setattr(rl_toys, "Bare", lambda num_envs: object(), raising=False)
    with pytest.raises(ValueError, match="has no num_envs, act_dim"):
        vec.make_vec("vec:rl_toys:Bare", 2, kwargs)
    monkeypatch.setattr(
        rl_toys, "Other", lambda num_envs: rl_toys.VecPoint(3), raising=False
    )
    with pytest.raises(ValueError, match="made 3 copies, not 2"):
        vec.make_vec("vec:rl_toys:Other", 2, kwargs)
    still = policy.MlpPolicy(policy.mlp_arrays([(np.zeros((2, 1)), np.zeros(1))], kind="box", activation="tanh", low=[-1], high=[1]))  # fmt: skip
    with pytest.raises(ValueError, match="4 of 4 evaluation episodes did not end"):
        vec.evaluate_vec(rl_toys.VecPoint(4, ends=False), still, 4, 0)
    done = vec.evaluate_vec(rl_toys.VecPoint(4), still, 4, 0)
    assert done["lengths"] == [20] * 4 and len(done["task_returns"]) == 4
    with pytest.raises(ValueError, match="actions are a Discrete"):
        vec.make_vec("CartPole-v1", 2, kwargs)


def test_a_vectorised_curve_counts_each_copys_episodes_as_the_single_one_does():
    log = vec.VecLog(2)
    one = [ppo.EpisodeLog(), ppo.EpisodeLog()]
    rng = np.random.default_rng(0)
    for t in range(30):
        r, over = rng.normal(size=2), np.array([t % 5 == 4, t % 7 == 6])
        terms = {"a": r / 2}
        log.step(r, {"task_reward": 2 * r, "reward_terms": terms}, over)
        for i in range(2):
            one[i].step(
                r[i],
                {"task_reward": 2 * r[i], "reward_terms": {"a": r[i] / 2}},
                bool(over[i]),
            )
    p, singles = log.point(60), [o.point(30) for o in one]
    assert p["episodes"] == sum(s["episodes"] for s in singles) == 10
    want = sum(s["mean_return"] * s["episodes"] for s in singles) / 10
    assert p["mean_return"] == pytest.approx(want)
    assert p["mean_task_return"] == pytest.approx(2 * want) and p["terms"][
        "a"
    ] == pytest.approx(want / 2)


def test_hyperparameters_are_checked():
    for config, why in (
        (sb3.PpoConfig(steps=0), "steps must be a whole number >= 1"),
        (sb3.SacConfig(lr=0.0), "lr must be > 0"),
        (sb3.SacConfig(her=-1), "her must be a whole number >= 0"),
    ):
        with pytest.raises(ValueError, match=why):
            sb3.check(config)
    with pytest.raises(ValueError, match="does not split into 4 minibatches"):
        rsl.check(rsl.RslConfig(num_envs=1, rollout=2))
    rsl.check(rsl.RslConfig(desired_kl=0.0, normalize=0))
