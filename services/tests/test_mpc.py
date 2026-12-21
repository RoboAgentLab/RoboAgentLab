"""The planners (mpc/planners.py), the state adapters (mpc/envs.py) and the planning job (mpc/plan.py)."""

import hashlib
import json
import sys

import numpy as np
import pytest

from pi_embodied_services.mpc import envs, plan, planners
from pi_embodied_services.rl.reward import load_reward

ENERGY = (
    "import math\n\ndef reward(obs, action, next_obs, info):\n"
    "    x, v = float(next_obs[0]), float(next_obs[1])\n"
    '    return 1000.0 * (0.5 * v * v + 0.0025 / 3.0 * math.sin(3.0 * x)) + info["task_reward"]\n'
)


def _integrator(x, v, actions, dt=0.1):
    """A double integrator from (x, v) under ``actions`` ([..., steps]): the end state and the return.
    The return is minus the squared distance from the origin, the speed and the effort, summed."""
    x, v = (
        np.broadcast_to(x, actions.shape[:-1]).copy(),
        np.broadcast_to(v, actions.shape[:-1]).copy(),
    )
    total = np.zeros(actions.shape[:-1])
    for t in range(actions.shape[-1]):
        a = actions[..., t]
        v = v + dt * a
        x = x + dt * v
        total -= x * x + 0.1 * v * v + 0.001 * a * a
    return x, v, total


def _drive(act, steps=80):
    """The integrator from x = 1 at rest, one action per step from ``act(x, v)``."""
    x, v, total = 1.0, 0.0, 0.0
    for _ in range(steps):
        x, v, r = _integrator(x, v, np.array([act(x, v)]))
        x, v, total = float(x), float(v), total + float(r)
    return x, v, total


@pytest.mark.parametrize("name", planners.PLANNERS)
def test_a_planner_brings_a_double_integrator_to_its_goal_and_beats_random_actions(
    name,
):
    s = planners.settings(name, horizon=15, samples=48, iterations=2)
    p = planners.Planner(s, [-1.0], [1.0], np.random.default_rng(0))
    x, v, planned = _drive(
        lambda x, v: float(p.plan(lambda c: _integrator(x, v, c[..., 0])[2])[0])
    )
    assert abs(x) < 0.05 and abs(v) < 0.1, (x, v)
    rng = np.random.default_rng(0)
    _, _, random = _drive(lambda x, v: rng.uniform(-1.0, 1.0))
    assert planned > random + 20.0, (planned, random)
    # The same generator state gives the same plan; the action stays inside the bounds.
    a = planners.Planner(s, [-1.0], [1.0], np.random.default_rng(5))
    b = planners.Planner(s, [-1.0], [1.0], np.random.default_rng(5))
    far = lambda c: _integrator(50.0, 0.0, c[..., 0])[2]  # noqa: E731
    first = a.plan(far)
    assert np.array_equal(first, b.plan(far)) and -1.0 <= first[0] <= -0.5
    # The plan is carried over, one step up: the mean a planner starts its next plan from is not the middle.
    assert a.mean.shape == (15, 1) and np.all(a.mean[:3] < -0.3)
    a.reset()
    assert np.all(a.mean == 0.0)


def test_settings_are_checked_and_an_option_of_the_other_planner_is_refused():
    assert planners.settings("mppi").as_dict() == {
        "horizon": 20,
        "samples": 64,
        "iterations": 2,
        "noise": 0.5,
        "temperature": 0.5,
        "elites": None,
    }
    assert planners.settings("cem", samples=40).elites == 5
    assert planners.settings("cem", samples=4).elites == 2
    assert planners.settings("cem", samples=10, elites=10).elites == 10
    assert planners.settings("mppi", temperature=2).temperature == 2.0
    for kwargs, why in (
        ({"planner": "ilqr"}, "--planner must be one of mppi, cem, not 'ilqr'"),
        ({"planner": "mppi", "horizon": 0}, "--horizon must be a whole number >= 1"),
        ({"planner": "mppi", "horizon": 2.5}, "--horizon must be a whole number >= 1"),
        ({"planner": "mppi", "samples": 1}, "--samples must be a whole number >= 2"),
        (
            {"planner": "cem", "iterations": 0},
            "--iterations must be a whole number >= 1",
        ),
        ({"planner": "mppi", "noise": 0}, "--noise must be a number above 0"),
        (
            {"planner": "mppi", "noise": float("inf")},
            "--noise must be a number above 0",
        ),
        (
            {"planner": "mppi", "temperature": 0},
            "--temperature must be a number above 0",
        ),
        ({"planner": "mppi", "elites": 4}, "--elites is CEM's"),
        ({"planner": "cem", "temperature": 1.0}, "--temperature is MPPI's"),
        (
            {"planner": "cem", "elites": 1},
            r"--elites must be a whole number from 2 to --samples \(64\)",
        ),
        (
            {"planner": "cem", "samples": 8, "elites": 9},
            r"from 2 to --samples \(8\), not 9",
        ),
    ):
        with pytest.raises(ValueError, match=why):
            planners.settings(**kwargs)
    s = planners.settings("mppi")
    with pytest.raises(ValueError, match="action bounds are not finite"):
        planners.Planner(s, [-np.inf], [1.0], np.random.default_rng(0))
    p = planners.Planner(s, [-1.0], [1.0], np.random.default_rng(0))
    with pytest.raises(ValueError, match="one finite return per sample"):
        p.plan(lambda c: np.full(len(c), np.nan))
    with pytest.raises(ValueError, match="one finite return per sample"):
        p.plan(lambda c: np.zeros(3))


@pytest.mark.parametrize("env_id", ["Pendulum-v1", "MountainCarContinuous-v0"])
def test_a_classic_control_state_goes_round_a_snapshot_and_into_a_second_copy(env_id):
    gym = pytest.importorskip("gymnasium")
    adapter = envs.adapter_of(env_id)
    env, copy = gym.make(env_id), gym.make(env_id)
    env.reset(seed=3)
    copy.reset(seed=99)
    rng = np.random.default_rng(0)
    low, high = envs.bounds_of(env)
    acts = [rng.uniform(low, high).astype(np.float32) for _ in range(12)]
    for a in acts[:4]:
        env.step(a)
    snap = envs.snapshot(env, adapter)
    assert snap.elapsed == 4
    first = [env.step(a) for a in acts[4:]]
    # A snapshot is a value of its own: the steps after it did not change it.
    assert not np.array_equal(snap.state, env.unwrapped.state)
    envs.restore(env, adapter, snap)
    envs.restore(copy, adapter, snap)
    for a, expected in zip(acts[4:], first, strict=True):
        for e in (env, copy):
            obs, r, terminated, truncated, _ = e.step(a)
            assert np.array_equal(obs, expected[0])
            assert (r, terminated, truncated) == expected[1:4]
    # The step counter travels with the state: a restored copy is cut where the real episode is.
    limit = env.spec.max_episode_steps
    envs.restore(copy, adapter, envs.Snapshot(snap.state, limit - 2))
    assert copy.step(acts[0])[3] is False
    assert copy.step(acts[0])[3] is True
    env.close()
    copy.close()


def _job(tmp_path, name, *args):
    out = tmp_path / name
    code = plan.main(["--out", str(out), *args])
    return code, out


def _body(out):
    return json.loads((out / "mpc.json").read_text())


SMALL = ["--horizon", "12", "--samples", "24", "--max-steps", "60"]


def test_the_job_plans_pendulum_better_than_random_and_the_same_way_under_the_same_seed(
    tmp_path, capsys
):
    gym = pytest.importorskip("gymnasium")
    args = ["--env", "Pendulum-v1", "--episodes", "2", "--seed", "4", *SMALL]
    code, out = _job(tmp_path, "a", *args)
    assert code == 0
    assert capsys.readouterr().out.strip().splitlines()[-1] == str(out / "mpc.json")
    body = _body(out)
    e = body["evaluation"]
    assert e["episodes"] == 2 and e["lengths"] == [60, 60]
    assert e["successes"] == [None, None] and e["success_rate"] is None
    assert body["success_from"] is None
    assert e["mean_task_return"] == pytest.approx(np.mean(e["task_returns"]))
    assert e["min_task_return"] == min(e["task_returns"])
    # 60 steps of Pendulum cost a random policy several hundred; the margin is far from noise.
    random = body["baseline"]
    assert random["policy"] == "random" and len(random["task_returns"]) == 2
    assert e["mean_task_return"] > random["mean_task_return"] + 100.0
    assert {
        k: body[k]
        for k in ("env", "imports", "model", "reward_sha256", "planner", "seed")
    } == {
        "env": "Pendulum-v1",
        "imports": [],
        "model": "true_env",
        "reward_sha256": None,
        "planner": "mppi",
        "seed": 4,
    }
    assert body["gymnasium"] == gym.__version__
    assert body["spaces"] == {
        "observation": str(gym.make("Pendulum-v1").observation_space),
        "act_dim": 1,
        "low": [-2.0],
        "high": [2.0],
    }
    assert body["spaces"]["observation"].startswith("Box(")
    assert body["settings"] == {
        "horizon": 12,
        "samples": 24,
        "iterations": 2,
        "noise": 0.5,
        "temperature": 0.5,
        "elites": None,
        "max_steps": 60,
    }
    t = body["timing"]
    # Every sample of every plan was rolled out on the model, each to the horizon.
    assert t["model_steps"] == 2 * 60 * 24 * 2 * 12
    assert (
        len(t["episode_seconds"]) == 2
        and t["seconds"] >= sum(t["episode_seconds"]) - 0.01
    )
    assert body["actions"] == {
        "file": "actions.npz",
        "sha256": hashlib.sha256((out / "actions.npz").read_bytes()).hexdigest(),
    }
    assert not (out / "reward.py").exists()
    # Pendulum names no success, so there will be no report: the account itself says what ran.
    assert body["composition"] == {
        "robot": "gym:Pendulum-v1",
        "planner": "mpc",
        "params": {
            "planner": "mppi",
            "settings": body["settings"],
            "model": "true_env",
            "seed": 4,
            "imports": [],
            "gymnasium": gym.__version__,
            "eval_episodes": 2,
            "judge": None,
        },
        "modules": ["exec/mpc:mppi"],
    }
    assert (body["kwargs"], body["assets"]) == ({}, {})
    assert list(body)[-1] == "composition"

    # The actions the job kept are the episode: replayed from the same reset, they give the recorded return.
    with np.load(out / "actions.npz") as taken:
        assert sorted(taken.files) == ["episode_0", "episode_1"]
        env = gym.make("Pendulum-v1")
        for i in range(2):
            env.reset(seed=4 + i)
            total = sum(float(env.step(a)[1]) for a in taken[f"episode_{i}"])
            assert total == pytest.approx(e["task_returns"][i])
        env.close()

    # The same seed plans the same episodes; another seed, or the other planner, does not.
    code, again = _job(tmp_path, "b", *args)
    same = _body(again)
    assert code == 0
    assert same["evaluation"] == e and same["actions"] == body["actions"]
    assert same["baseline"] == random
    _, other = _job(tmp_path, "c", *args[:4], "--seed", "5", *SMALL)
    assert _body(other)["evaluation"]["task_returns"] != e["task_returns"]
    _, cem = _job(tmp_path, "d", *args, "--planner", "cem")
    assert _body(cem)["composition"]["modules"] == ["exec/mpc:cem"]
    assert _body(cem)["composition"]["params"]["planner"] == "cem"
    assert (
        _body(cem)["settings"]["elites"] == 3
        and _body(cem)["settings"]["temperature"] is None
    )
    assert _body(cem)["evaluation"]["task_returns"] != e["task_returns"]
    assert (
        _body(cem)["evaluation"]["mean_task_return"]
        > random["mean_task_return"] + 100.0
    )
    # The first episode of a job does not depend on how many follow it.
    _, one = _job(tmp_path, "e", *args[:2], "--episodes", "1", "--seed", "4", *SMALL)
    assert _body(one)["evaluation"]["task_returns"] == e["task_returns"][:1]

    # A job never overwrites another's.
    code, _ = _job(tmp_path, "a", *args)
    assert code == 1
    assert "mpc.json already exists" in capsys.readouterr().err
    assert _body(out) == body


def test_an_operator_reward_program_steers_the_plan_and_the_environment_scores_it(
    tmp_path, capsys
):
    pytest.importorskip("gymnasium")
    args = ["--env", "MountainCarContinuous-v0", "--episodes", "1"]
    # Under its own reward the car is paid only at the goal, which no short plan reaches: it stays put.
    code, own = _job(tmp_path, "own", *args, "--max-steps", "150")
    assert code == 0
    e = _body(own)["evaluation"]
    assert (
        e["successes"] == [False] and e["success_rate"] == 0.0 and e["lengths"] == [150]
    )
    program = tmp_path / "energy.py"
    program.write_text(ENERGY)
    code, out = _job(
        tmp_path, "shaped", *args, "--reward", str(program), "--planner", "cem"
    )
    assert code == 0
    body = _body(out)
    e = body["evaluation"]
    assert (
        e["successes"] == [True] and e["success_rate"] == 1.0 and e["lengths"][0] < 300
    )
    # The score is the environment's own reward (100 at the goal less the effort), not the program's.
    assert 80.0 < e["task_returns"][0] < 100.0
    assert body["reward_sha256"] == hashlib.sha256(ENERGY.encode()).hexdigest()
    assert body["success_from"] == "terminated"
    assert (out / "reward.py").read_text() == ENERGY
    # The composition names the reward module only where a program steered the plan, and who judged.
    assert body["composition"]["modules"] == ["act/reward", "exec/mpc:cem"]
    assert body["composition"]["params"]["judge"] == "env:terminated"
    assert body["composition"]["robot"] == "gym:MountainCarContinuous-v0"
    assert _body(own)["composition"]["modules"] == ["exec/mpc:mppi"]
    assert hashlib.sha256(ENERGY.encode()).hexdigest() not in json.dumps(
        body["composition"]
    )

    capsys.readouterr()

    def refused(name, source, why):
        bad = tmp_path / f"{name}.py"
        bad.write_text(source)
        code, out = _job(tmp_path, name, *args, "--reward", str(bad))
        assert code == 1 and not out.exists()
        err = capsys.readouterr().err
        assert err.startswith("mpc.plan: ") and why in err, err

    # The check the training job makes of an operator's reward (rl/reward.py) is made here too.
    refused(
        "os",
        "import os\ndef reward(obs, action, next_obs, info):\n    return 0.0\n",
        "the reward program imports 'os' (line 1): it may import math and numpy only",
    )
    refused(
        "args",
        "def reward(obs, action):\n    return 0.0\n",
        "`reward` must take exactly",
    )
    refused("none", "x = 1\n", "defines `reward` 0 times")
    refused(
        "nan",
        "def reward(obs, action, next_obs, info):\n    return float('nan')\n",
        "`reward` returned nan",
    )


def test_a_reward_program_a_model_wrote_is_refused_before_it_is_loaded(
    tmp_path, capsys
):
    pytest.importorskip("gymnasium")
    marker = tmp_path / "ran"
    # A program that would leave a file if anything executed it; it also passes the operator's check.
    source = (
        "import numpy\nnumpy.save(%r, numpy.zeros(1))\n"
        "def reward(obs, action, next_obs, info):\n    return 0.0\n" % str(marker)
    )
    why_not = "model-written code must not load in the planning process"
    later = "running it through rl/sandbox.py is a later step"

    def refused(name, file, why):
        code, out = _job(
            tmp_path, name, "--env", "Pendulum-v1", "--reward", str(file), *SMALL
        )
        err = capsys.readouterr().err
        assert code == 1 and not out.exists()
        assert why in err and why_not in err and later in err, err
        assert not marker.with_suffix(".npy").exists()

    # The reward loop's layout: <dir>/loop.json, <dir>/round-<r>/<k>/reward.py.
    loop = tmp_path / "loop"
    (loop / "round-0" / "1").mkdir(parents=True)
    (loop / "loop.json").write_text("{}")
    (loop / "round-0" / "1" / "reward.py").write_text(source)
    refused(
        "loop-out",
        loop / "round-0" / "1" / "reward.py",
        f"was written by a model (it lies in the job directory of {(loop / 'loop.json').resolve()}",
    )
    # A curriculum's stages are a proposer's too.
    stages = tmp_path / "stages"
    (stages / "stage-0").mkdir(parents=True)
    (stages / "curriculum.json").write_text("{}")
    (stages / "stage-0" / "reward.py").write_text(source)
    refused("stage-out", stages / "stage-0" / "reward.py", "curriculum.json")
    # The isolated job's directory, wherever it is: its train.json says the program ran in the sandbox.
    job = tmp_path / "isolated"
    job.mkdir()
    (job / "reward.py").write_text(source)
    (job / "train.json").write_text(json.dumps({"isolation": {"uid": None}}))
    refused("iso-out", job / "reward.py", "says it was trained in the sandbox")
    # A reward record carries the program but not who wrote it.
    record = tmp_path / "reward-0123456789abcdef.json"
    record.write_text(json.dumps({"kind": "reward", "body": {"source": source}}))
    refused("rec-out", record, "is a record, not a reward program")

    # The operator's own training job leaves a train.json without that mark: its program is taken.
    mine = tmp_path / "mine"
    mine.mkdir()
    (mine / "reward.py").write_text(
        "def reward(obs, action, next_obs, info):\n    return 0.0\n"
    )
    (mine / "train.json").write_text(json.dumps({"env": "Pendulum-v1"}))
    assert plan.model_written(mine / "reward.py") is None
    (mine / "train.json").write_text("{not json")
    assert plan.model_written(mine / "reward.py") is None
    assert plan.operator_reward(str(mine / "reward.py")).startswith("def reward")


def _line(gym):
    class Line(gym.Env):
        """A point on a line: a Box action moves it, the reward is minus its distance from 1."""

        observation_space = gym.spaces.Box(-10.0, 10.0, (1,), np.float64)
        action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float64)

        def reset(self, seed=None, options=None):
            self.x = 0.0
            return np.array([self.x]), {}

        def step(self, action):
            self.x += 0.1 * float(action[0])
            far = abs(self.x - 1.0)
            return np.array([self.x]), -far, False, False, {"is_success": far < 0.05}

    return Line


def test_an_environment_the_planners_cannot_drive_or_copy_is_refused(tmp_path, capsys):
    gym = pytest.importorskip("gymnasium")

    def refused(name, env_id, why, *more):
        code, out = _job(tmp_path, name, "--env", env_id, *SMALL, *more)
        assert code == 1 and not out.exists()
        assert why in capsys.readouterr().err

    refused(
        "discrete",
        "CartPole-v1",
        "mpc.plan: actions are a Discrete: the planners sample continuous actions, a Box only",
    )
    gym.register("MpcLine-v0", entry_point=_line(gym), max_episode_steps=30)
    try:
        refused(
            "line",
            "MpcLine-v0",
            "MpcLine-v0 has no state adapter (pi_embodied_services/mpc/envs.py), so its state cannot be "
            "copied into a model: the environments with one are MountainCarContinuous-v0, Pendulum-v1",
        )
        refused("nowhere", "MpcNowhere-v0", "MpcNowhere")
        refused("flags", "MpcLine-v0", "--elites is CEM's", "--elites", "4")
        refused("zero", "MpcLine-v0", "--episodes must be >= 1", "--episodes", "0")
        refused("steps", "MpcLine-v0", "--max-steps must be >= 1", "--max-steps", "0")
        refused("seed", "MpcLine-v0", "--seed must be >= 0, not -1", "--seed", "-1")
        # A seed past 2^53 - 1 would be rounded by a reader of the record (the launcher refuses the same).
        refused(
            "big",
            "MpcLine-v0",
            f"--seed must be at most {2**53 - 1}, not {2**53}",
            "--seed",
            str(2**53),
        )
        # With an adapter (a module given with --import adds one the same way) the environment is planned,
        # and its own success flag is the verdict.
        envs.ADAPTERS["MpcLine-v0"] = envs.Adapter(
            snapshot=lambda env: env.unwrapped.x,
            restore=lambda env, x: setattr(env.unwrapped, "x", x),
        )
        code, out = _job(
            tmp_path,
            "planned",
            "--env",
            "MpcLine-v0",
            "--horizon",
            "5",
            "--samples",
            "16",
        )
        assert code == 0
        assert _body(out)["success_from"] == "info"
        assert _body(out)["composition"]["params"]["judge"] == "env"
        # A rollout ends where the episode would: the last four steps' plans are cut by the time limit.
        assert _body(out)["timing"]["model_steps"] == 2 * 2 * 16 * (
            26 * 5 + 4 + 3 + 2 + 1
        )
        e = _body(out)["evaluation"]
        assert (
            e["lengths"] == [30, 30]
            and e["successes"] == [True, True]
            and e["success_rate"] == 1.0
        )
    finally:
        envs.ADAPTERS.pop("MpcLine-v0", None)
        gym.registry.pop("MpcLine-v0", None)
    low = gym.spaces.Box(-np.inf, np.inf, (1,))

    class Unbounded:
        action_space = low

    with pytest.raises(ValueError, match="the action Box is unbounded"):
        envs.bounds_of(Unbounded())


def test_an_environment_with_dict_observations_is_planned_and_its_space_described(
    tmp_path,
):
    gym = pytest.importorskip("gymnasium")
    space = gym.spaces.Dict(
        {
            "x": gym.spaces.Box(-10.0, 10.0, (1,), np.float64),
            "goal": gym.spaces.Discrete(2),
        }
    )

    class Keyed(_line(gym)):
        """The line, observed as a dictionary: such a space has no shape."""

        observation_space = space

        def reset(self, seed=None, options=None):
            obs, info = super().reset(seed=seed, options=options)
            return {"x": obs, "goal": 1}, info

        def step(self, action):
            obs, *rest = super().step(action)
            return ({"x": obs, "goal": 1}, *rest)

    assert space.shape is None
    gym.register("MpcKeyed-v0", entry_point=Keyed, max_episode_steps=30)
    envs.ADAPTERS["MpcKeyed-v0"] = envs.Adapter(
        snapshot=lambda env: env.unwrapped.x,
        restore=lambda env, x: setattr(env.unwrapped, "x", x),
    )
    try:
        code, out = _job(
            tmp_path,
            "keyed",
            "--env",
            "MpcKeyed-v0",
            "--horizon",
            "5",
            "--samples",
            "16",
        )
    finally:
        envs.ADAPTERS.pop("MpcKeyed-v0", None)
        gym.registry.pop("MpcKeyed-v0", None)
    assert code == 0
    body = _body(out)
    assert body["spaces"] == {
        "observation": str(space),
        "act_dim": 1,
        "low": [-1.0],
        "high": [1.0],
    }
    assert body["spaces"]["observation"].startswith("Dict(") and "'goal'" in str(space)
    e = body["evaluation"]
    assert e["successes"] == [True, True] and body["success_from"] == "info"


MODULE = """
import gymnasium as gym
import numpy as np

from pi_embodied_services.mpc import envs


class Slide(gym.Env):
    observation_space = gym.spaces.Box(-10.0, 10.0, (1,), np.float64)
    action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float64)

    def reset(self, seed=None, options=None):
        self.x = 0.0
        return np.array([self.x]), {}

    def step(self, action):
        self.x += 0.1 * float(action[0])
        far = abs(self.x - 1.0)
        return np.array([self.x]), -far, False, False, {"is_success": far < 0.05}


gym.register("MpcSlide-v0", entry_point=Slide, max_episode_steps=30)
envs.ADAPTERS["MpcSlide-v0"] = envs.Adapter(
    snapshot=lambda env: env.unwrapped.x,
    restore=lambda env, x: setattr(env.unwrapped, "x", x),
)
"""


def test_a_module_given_with_import_registers_its_environment_and_adapter(
    tmp_path, capsys, monkeypatch
):
    gym = pytest.importorskip("gymnasium")
    (tmp_path / "mpc_slide_env.py").write_text(MODULE)
    monkeypatch.syspath_prepend(str(tmp_path))
    args = ["--env", "MpcSlide-v0", "--horizon", "5", "--samples", "16"]
    try:
        # Nothing but the job's own import knows the environment.
        code, out = _job(tmp_path, "without", *args)
        assert code == 1 and not out.exists()
        assert "MpcSlide" in capsys.readouterr().err
        assert "mpc_slide_env" not in sys.modules
        code, out = _job(tmp_path, "with", *args, "--import", "mpc_slide_env")
        assert code == 0, capsys.readouterr().err
        body = _body(out)
        assert body["imports"] == ["mpc_slide_env"]
        assert body["composition"]["params"]["imports"] == ["mpc_slide_env"]
        assert body["evaluation"]["successes"] == [True, True]
        assert body["success_from"] == "info"
        capsys.readouterr()
        # A module that is not on the path is the operator's to read, and nothing is planned.
        code, out = _job(
            tmp_path, "missing", "--env", "Pendulum-v1", "--import", "mpc_no_such_env"
        )
        assert code == 1 and not out.exists()
        assert (
            capsys.readouterr().err.strip()
            == "mpc.plan: No module named 'mpc_no_such_env'"
        )
    finally:
        sys.modules.pop("mpc_slide_env", None)
        envs.ADAPTERS.pop("MpcSlide-v0", None)
        gym.registry.pop("MpcSlide-v0", None)


def _seen(planner, returns_of):
    """Plan once; the candidates each iteration handed to the model, and the action."""
    seen = []

    def model(c):
        seen.append(c.copy())
        return returns_of(c)

    return seen, planner.plan(model)


def test_the_noise_setting_is_the_width_the_samples_are_drawn_with():
    # A range off the origin, wide enough that no sample is clipped: middle 2, half-range 4.
    low, high, shape = [-2.0], [6.0], (40, 3, 1)
    flat = lambda c: np.zeros(len(c))  # noqa: E731
    for name in planners.PLANNERS:
        for noise in (0.05, 0.2):
            s = planners.settings(
                name, horizon=3, samples=40, iterations=1, noise=noise
            )
            p = planners.Planner(s, low, high, np.random.default_rng(11))
            (candidates,), _ = _seen(p, flat)
            draws = np.random.default_rng(11).standard_normal(shape)
            expected = 2.0 + draws * noise * 4.0
            assert np.all(np.abs(expected) < 6.0) and expected.min() > -2.0
            assert np.allclose(candidates[1:], expected[1:], rtol=0, atol=1e-12)
            assert candidates[1:].std() == pytest.approx(noise * 4.0, rel=0.25)


def test_cem_refits_the_mean_and_the_width_to_its_elites_and_no_other_samples():
    first_action = lambda c: c[:, 0, 0]  # noqa: E731
    actions = {}
    for elites in (2, 5, 12):
        s = planners.settings(
            "cem", horizon=3, samples=12, iterations=2, noise=0.1, elites=elites
        )
        p = planners.Planner(s, [-10.0], [10.0], np.random.default_rng(3))
        (one, two), action = _seen(p, first_action)
        # The elites, picked here by a full sort of the returns.
        order = sorted(range(12), key=lambda i: -one[i, 0, 0])
        kept = one[order[:elites]]
        rng = np.random.default_rng(3)
        rng.standard_normal((12, 3, 1))
        expected = kept.mean(axis=0) + rng.standard_normal((12, 3, 1)) * kept.std(
            axis=0
        )
        # The second round is drawn around the elites' mean with the elites' width; its first is that mean.
        assert np.allclose(two[1:], expected[1:], rtol=0, atol=1e-12)
        assert np.allclose(two[0], kept.mean(axis=0), rtol=0, atol=1e-12)
        best = two[np.argsort(-two[:, 0, 0], kind="stable")[:elites]]
        assert action == pytest.approx(best.mean(axis=0)[0])
        actions[elites] = float(action[0])
    # Fewer elites follow the best samples further.
    assert actions[2] > actions[5] > actions[12]


def test_the_plan_is_carried_over_one_step_up_with_its_last_step_repeated():
    flat = lambda c: np.zeros(len(c))  # noqa: E731
    for name in planners.PLANNERS:
        s = planners.settings(name, horizon=4, samples=8, iterations=1, noise=0.01)
        p = planners.Planner(s, [-10.0], [10.0], np.random.default_rng(0))
        if name == "cem":
            # CEM refits even to equal returns: take the plan it ends with from its elites.
            seen, action = _seen(p, flat)
            plan_ = seen[0][:2].mean(axis=0)
        else:
            # Equal returns leave MPPI's plan as it was.
            plan_ = np.array([[1.0], [2.0], [3.0], [4.0]])
            p.mean = plan_.copy()
            action = p.plan(flat)
        assert np.array_equal(action, plan_[0])
        assert np.array_equal(p.mean, [plan_[1], plan_[2], plan_[3], plan_[3]])
        assert not np.array_equal(p.mean[0], plan_[0])


def test_the_mean_is_a_candidate_so_a_good_plan_survives_a_round_of_worse_samples():
    good = np.array([[1.0], [2.0], [3.0]])
    # Every sampled sequence is some way off the plan, and so worse than it.
    worse = lambda c: -np.sum((c - good) ** 2, axis=(1, 2))  # noqa: E731
    # MPPI with a temperature that leaves the best candidate all the weight; CEM would average its elites.
    s = planners.settings(
        "mppi", horizon=3, samples=16, iterations=2, noise=0.05, temperature=1e-6
    )
    p = planners.Planner(s, [-10.0], [10.0], np.random.default_rng(2))
    p.mean = good.copy()
    seen, action = _seen(p, worse)
    for candidates in seen:
        assert np.array_equal(candidates[0], good)
        assert np.all(worse(candidates)[1:] < 0.0)
    assert np.array_equal(action, good[0])
    assert np.array_equal(p.mean, [good[1], good[2], good[2]])
    for name in planners.PLANNERS:
        s = planners.settings(name, horizon=3, samples=16, iterations=1)
        p = planners.Planner(s, [-10.0], [10.0], np.random.default_rng(2))
        p.mean = good.copy()
        (candidates,), _ = _seen(p, worse)
        assert np.array_equal(candidates[0], good)


@pytest.mark.parametrize("name", planners.PLANNERS)
def test_samples_are_clipped_to_the_action_bounds(name):
    flat = lambda c: np.zeros(len(c))  # noqa: E731
    # A mean driven past the upper bound: every sample around it lies outside, and is brought to the bound.
    s = planners.settings(name, horizon=3, samples=16, iterations=1, noise=0.1)
    p = planners.Planner(s, [-1.0, -2.0], [1.0, 2.0], np.random.default_rng(0))
    p.mean = np.full((3, 2), 5.0)
    (candidates,), _ = _seen(p, flat)
    assert np.array_equal(candidates[1:], np.broadcast_to([1.0, 2.0], (15, 3, 2)))
    p.mean = np.full((3, 2), -5.0)
    (candidates,), _ = _seen(p, flat)
    assert np.array_equal(candidates[1:], np.broadcast_to([-1.0, -2.0], (15, 3, 2)))
    # Noise far wider than the range, from the middle: samples land on both bounds and none outside.
    s = planners.settings(name, horizon=3, samples=64, iterations=1, noise=20.0)
    p = planners.Planner(s, [-1.0, -2.0], [1.0, 2.0], np.random.default_rng(0))
    (candidates,), action = _seen(p, flat)
    assert candidates.min(axis=(0, 1)).tolist() == [-1.0, -2.0]
    assert candidates.max(axis=(0, 1)).tolist() == [1.0, 2.0]
    assert np.all(np.abs(action) <= [1.0, 2.0])


MIXED = (
    "def reward(obs, action, next_obs, info):\n"
    "    return (100.0 * float(obs[0]) + 10.0 * float(next_obs[0]) + 3.0 * float(action[0])\n"
    '            + 0.5 * info["task_reward"] + (7.0 if info["is_success"] else 0.0))\n'
)


def test_a_reward_program_is_given_each_step_of_a_rollout_as_the_environment_took_it():
    gym = pytest.importorskip("gymnasium")
    adapter = envs.Adapter(
        snapshot=lambda env: env.unwrapped.x,
        restore=lambda env, x: setattr(env.unwrapped, "x", x),
    )
    candidates = np.array(
        [[[1.0], [1.0], [1.0], [-1.0]], [[-1.0], [-0.5], [0.25], [0.0]]]
    )
    # The line from x = 0.7, by hand: x moves by a tenth of the action, the reward is minus the distance from 1.
    start, programmed, own, bonuses = 0.7, [], [], 0
    for actions in candidates[:, :, 0]:
        x, total, task_total = start, 0.0, 0.0
        for a in actions:
            before, x = x, x + 0.1 * a
            task = -abs(x - 1.0)
            total += 100.0 * before + 10.0 * x + 3.0 * a + 0.5 * task
            if abs(x - 1.0) < 0.05:
                total += 7.0
                bonuses += 1
            task_total += task
        programmed.append(total)
        own.append(task_total)
    snap = envs.Snapshot(start, None)
    model = envs.Model(_line(gym)(), adapter, load_reward(MIXED))
    # The observation the plan starts from is the caller's, not one the model's own reset left.
    got = model.returns(snap, np.array([start]), candidates)
    assert got == pytest.approx(programmed, abs=1e-9)
    assert model.steps == 8
    # One step reached the goal, so the program read the environment's own info there too.
    assert bonuses == 1
    # Without a program the return is the environment's own reward.
    plain = envs.Model(_line(gym)(), adapter)
    assert plain.returns(snap, np.array([start]), candidates) == pytest.approx(own)
    assert programmed != pytest.approx(own)


def test_the_composition_is_read_from_the_account_field_by_field():
    body = {
        "env": "MpcLine-v0",
        "planner": "cem",
        "settings": {"horizon": 3},
        "model": "true_env",
        "seed": 7,
        "imports": ["my_envs"],
        "gymnasium": "9.9.9",
        "evaluation": {"episodes": 5},
        "success_from": "terminated",
        "reward_sha256": None,
        "kwargs": {"g": 2.0},
        "assets": {"scene": {"file": "/somewhere/scene.xml", "sha256": "ab" * 32}},
    }
    assert plan.composition(body) == {
        "robot": "gym:MpcLine-v0",
        "planner": "mpc",
        "params": {
            "planner": "cem",
            "settings": {"horizon": 3},
            "model": "true_env",
            "seed": 7,
            "imports": ["my_envs"],
            "gymnasium": "9.9.9",
            "eval_episodes": 5,
            "judge": "env:terminated",
            "kwargs": {"g": 2.0},
        },
        "modules": ["exec/mpc:cem"],
        # The file by its digest alone: its path is not compared.
        "assets": {"scene": "ab" * 32},
    }
    # A job given none names neither: its composition is the one a job wrote before the job took kwargs.
    none = plan.composition({**body, "kwargs": {}, "assets": {}})
    assert "kwargs" not in none["params"] and "assets" not in none
    only = plan.composition({**body, "assets": {}})
    assert only["params"]["kwargs"] == {"g": 2.0} and "assets" not in only


def test_both_copies_of_the_environment_are_made_with_the_kwargs_and_the_account_names_them(
    tmp_path, capsys, monkeypatch
):
    pytest.importorskip("gymnasium")
    import kwargs_env  # noqa: F401 (registers KwFile-v0)

    envs.ADAPTERS["KwFile-v0"] = envs.Adapter(
        snapshot=lambda env: env.unwrapped.x,
        restore=lambda env, x: setattr(env.unwrapped, "x", x),
    )
    try:
        monkeypatch.chdir(tmp_path)
        small = ["--horizon", "4", "--samples", "8", "--episodes", "1"]
        code, out = _job(tmp_path, "g", "--env", "Pendulum-v1", *small, "--max-steps", "20",
                         "--kwargs", '{"g": 0.0}')  # fmt: skip
        assert code == 0, capsys.readouterr().err
        g = _body(out)
        code, out = _job(tmp_path, "plain", "--env", "Pendulum-v1", *small, "--max-steps", "20")  # fmt: skip
        assert code == 0, capsys.readouterr().err
        plain = _body(out)
        assert (g["kwargs"], g["assets"]) == ({"g": 0.0}, {})
        assert g["composition"]["params"]["kwargs"] == {"g": 0.0}
        assert (plain["kwargs"], plain["assets"]) == ({}, {})
        assert "kwargs" not in plain["composition"]["params"]
        assert "assets" not in plain["composition"]
        assert "assets" not in g["composition"]
        # The same seeds under random actions: only the environment differs.
        assert g["baseline"]["task_returns"] != plain["baseline"]["task_returns"]

        scene = tmp_path / "scene.txt"
        scene.write_text("2.0\n")
        sha = hashlib.sha256(b"2.0\n").hexdigest()
        env = ["--env", "KwFile-v0", "--import", "kwargs_env", *small, "--kwargs"]
        # The model is made with the file too (KwFile-v0 cannot be made without it), so the plan knows
        # the gain's sign: pushing forward is what pays.
        code, out = _job(
            tmp_path, "file", *env, '{"scene": "./scene.txt", "scale": -1.0}'
        )
        assert code == 0, capsys.readouterr().err
        body = _body(out)
        assert body["kwargs"] == {"scale": -1.0}
        assert body["assets"] == {
            "scene": {"file": str(scene.resolve()), "sha256": sha}
        }
        assert body["composition"]["params"]["kwargs"] == {"scale": -1.0}
        assert body["composition"]["assets"] == {"scene": sha}
        assert str(tmp_path) not in json.dumps(body["composition"])
        assert body["evaluation"]["task_returns"][0] > 0 > body["baseline"]["mean_task_return"] - 100  # fmt: skip
        with np.load(out / "actions.npz") as npz:
            assert float(npz["episode_0"].mean()) < 0
        code, out = _job(tmp_path, "edited", *env, '{"scene": "./scene.txt", "rewrite": "always"}')  # fmt: skip
        assert code == 1 and not out.exists()
        assert "changed while the job ran" in capsys.readouterr().err
        for bad, why in (
            ("[1]", "mpc.plan: --kwargs must be a JSON object of keyword arguments, not [1]\n"),
            ('{"g": 9007199254740993}', None),
        ):  # fmt: skip
            code, out = _job(tmp_path, "refused", "--env", "Pendulum-v1", *small, "--kwargs", bad)  # fmt: skip
            err = capsys.readouterr().err
            assert code == 1 and not out.exists()
            assert err == why if why else "a whole number past 9007199254740991" in err
    finally:
        envs.ADAPTERS.pop("KwFile-v0", None)
