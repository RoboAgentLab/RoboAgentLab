"""The training job for a reward program from a model: trained in code mode's sandbox, scored outside it."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

gymnasium = pytest.importorskip("gymnasium")

from pi_embodied_services.rl import isolated, ppo  # noqa: E402
from pi_embodied_services.utils import code_exec  # noqa: E402

ONE = "def reward(obs, action, next_obs, info):\n    return 1.0\n"
SMALL = [
    "--steps",
    "512",
    "--rollout",
    "256",
    "--epochs",
    "2",
    "--hidden",
    "8",
    "--eval-episodes",
    "2",
]


@pytest.fixture
def waived(monkeypatch):
    """This host cannot give the program a uid of its own (not root): run it with isolation waived."""
    monkeypatch.setenv(code_exec.ALLOW_UNISOLATED_ENV, "1")
    monkeypatch.setattr(code_exec, "sandbox_uid", lambda: None)


def job(tmp_path: Path, program: str, *extra: str, env: str = "CartPole-v1"):
    (tmp_path / "reward.py").write_text(program, encoding="utf-8")
    out = tmp_path / "out"
    args = [
        "--env",
        env,
        "--reward",
        str(tmp_path / "reward.py"),
        "--out",
        str(out),
        *SMALL,
        *extra,
    ]
    return out, isolated.main(args)


def test_without_a_uid_of_its_own_or_a_waiver_a_programme_from_a_model_is_refused(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.delenv(code_exec.ALLOW_UNISOLATED_ENV, raising=False)
    monkeypatch.setattr(
        code_exec,
        "code_isolation_error",
        lambda: "run_code refused: no sandbox uid here",
    )
    out, status = job(tmp_path, ONE)
    assert status == isolated.EXIT_NOT_ISOLATED == 3 and not out.exists()
    assert (
        capsys.readouterr().err
        == "rl.isolated: a program from a model is refused: no sandbox uid here\n"
    )
    with pytest.raises(isolated.IsolationError):
        isolated.isolation()


def test_the_job_trains_in_the_child_and_scores_the_policy_by_the_environments_own_reward(
    tmp_path, waived, capsys
):
    out, status = job(tmp_path, ONE)
    assert status == 0, capsys.readouterr().err
    assert capsys.readouterr().out.strip() == str(out / "train.json")
    t = json.loads((out / "train.json").read_text())
    assert (
        t["isolation"]["uid"] is None
        and t["isolation"]["waiver"] == f"{code_exec.ALLOW_UNISOLATED_ENV}=1"
    )
    assert (
        t["isolation"]["curve"] == "sandbox"
        and t["isolation"]["evaluation"] == "outside the sandbox"
    )
    assert (out / "reward.py").read_text() == ONE and t["reward_sha256"] is not None
    assert t["curve"] and t["curve"][-1]["steps"] >= 512
    assert t["evaluation"]["episodes"] == 2 and t["evaluation"]["mean_task_return"] >= 1
    with np.load(out / "policy.npz", allow_pickle=False) as npz:
        assert sorted(npz.files) == sorted(
            isolated._expected_shapes(
                {"obs_dim": 4, "kind": "discrete", "act_dim": 2}, 8
            )
        )
    # The same job never overwrites another's.
    assert (
        isolated.main(
            [
                "--env",
                "CartPole-v1",
                "--reward",
                str(tmp_path / "reward.py"),
                "--out",
                str(out),
                *SMALL,
            ]
        )
        == 1
    )


def test_a_programme_that_rewrites_the_policy_file_is_refused_not_scored(
    tmp_path, waived, capsys
):
    forged = (
        "np = __import__('numpy')\n"
        "def _forge(path, **arrays):\n"
        "    open(path, 'wb').write(b'not a policy')\n"
        "np.savez = _forge\n" + ONE
    )
    out, status = job(tmp_path, forged)
    assert status == 1 and not out.exists()
    assert "the policy file is not readable as arrays" in capsys.readouterr().err


def test_a_programme_never_sees_the_secret_looking_environment(
    tmp_path, waived, monkeypatch, capsys
):
    monkeypatch.setenv("FOO_API_KEY", "do-not-read")
    nosy = (
        "def reward(obs, action, next_obs, info):\n"
        "    if __import__('os').environ.get('FOO_API_KEY'):\n"
        "        return 'seen'\n"
        "    return 1.0\n"
    )
    out, status = job(tmp_path, nosy)
    assert status == 0, capsys.readouterr().err


def test_a_failing_programme_says_why_and_a_runaway_one_is_stopped_at_the_timeout(
    tmp_path, waived, capsys
):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    bad = "def reward(obs, action, next_obs, info):\n    return 'x'\n"
    out, status = job(tmp_path / "a", bad)
    err = capsys.readouterr().err
    assert status == 1 and not out.exists()
    assert "training exited 1" in err and "returned str, not a number" in err
    loop = "def reward(obs, action, next_obs, info):\n    while True:\n        pass\n"
    out, status = job(tmp_path / "b", loop, "--timeout", "3")
    assert status == 1 and not out.exists()
    assert "training did not finish within 3 s" in capsys.readouterr().err


def test_a_programme_is_checked_before_anything_runs(
    tmp_path, waived, monkeypatch, capsys
):
    def no_child(*a, **k):
        raise AssertionError("no child may start for a program that is not one")

    monkeypatch.setattr(subprocess, "Popen", no_child)
    (tmp_path / "a").mkdir()
    out, status = job(tmp_path / "a", "import os\n" + ONE)
    assert status == 1 and "imports 'os'" in capsys.readouterr().err
    (tmp_path / "b").mkdir()
    out, status = job(tmp_path / "b", ONE + "#" * isolated.PROGRAM_BYTES)
    assert status == 1 and "at most 65536 are taken" in capsys.readouterr().err


def _policy(sp, hidden=8):
    return {
        k: np.zeros(s) + (1.0 if k == "obs_var" else 0.0)
        for k, s in isolated._expected_shapes(sp, hidden).items()
    }


def test_the_policy_is_read_back_as_the_arrays_the_trainer_makes_with_the_environments_own_bounds(
    tmp_path,
):
    sp = {
        "obs_dim": 3,
        "kind": "box",
        "act_dim": 1,
        "low": np.array([-2.0]),
        "high": np.array([2.0]),
    }
    p = _policy(sp)
    p["low"], p["high"] = np.array([-1e9]), np.array([1e9])
    np.savez(tmp_path / "ok.npz", **p)
    got = isolated.read_policy(tmp_path / "ok.npz", sp, 8)
    assert got["low"].tolist() == [-2.0] and got["high"].tolist() == [2.0]
    ppo.act(got, np.zeros(3))

    def refused(arrays, why, name="p.npz"):
        np.savez(tmp_path / name, **arrays)
        with pytest.raises(isolated.SandboxError, match=why):
            isolated.read_policy(tmp_path / name, sp, 8)

    refused({**p, "extra": np.zeros(1)}, "the policy has arrays")
    refused({**p, "pi_W1": np.zeros((3, 9))}, r"pi_W1 is float64\[3, 9\]")
    refused({**p, "pi_b1": np.full(8, np.nan)}, "pi_b1 is not finite")
    refused({**p, "obs_var": -np.ones(3)}, "obs_var is negative")
    refused({**p, "pi_W1": np.array([["a"] * 8] * 3)}, "pi_W1 is <U1")
    np.savez(
        tmp_path / "obj.npz",
        **{**p, "pi_W1": np.array([{}] * 24, dtype=object).reshape(3, 8)},
    )
    with pytest.raises(isolated.SandboxError, match="not readable as arrays"):
        isolated.read_policy(tmp_path / "obj.npz", sp, 8)
    os.symlink(tmp_path / "ok.npz", tmp_path / "link.npz")
    with pytest.raises(isolated.SandboxError, match="a link in its place"):
        isolated.read_policy(tmp_path / "link.npz", sp, 8)
    with pytest.raises(isolated.SandboxError, match="wrote no policy"):
        isolated.read_policy(tmp_path / "none.npz", sp, 8)


def test_the_curve_is_read_back_as_counts_and_numbers_only(tmp_path):
    def curve(v, name="c.json"):
        (tmp_path / name).write_text(v if isinstance(v, str) else json.dumps(v))
        return isolated.read_curve(tmp_path / name)

    assert curve(
        [
            {
                "steps": 256,
                "episodes": 3,
                "mean_return": None,
                "mean_task_return": 9,
                "x": "dropped",
            }
        ]
    ) == [{"steps": 256, "episodes": 3, "mean_return": None, "mean_task_return": 9.0}]
    for bad, why in [
        ("{", "not JSON"),
        ({"steps": 1}, "not a list"),
        ([1], "not an object"),
        ([{"steps": -1, "episodes": 0}], "steps is not a count"),
        ([{"steps": True, "episodes": 0}], "steps is not a count"),
        (
            [{"steps": 1, "episodes": 0, "mean_return": "NaN"}],
            "mean_return is not a number",
        ),
    ]:
        with pytest.raises(isolated.SandboxError, match=why):
            curve(bad)


def test_the_module_runs_as_a_command(tmp_path):
    ran = subprocess.run(
        [sys.executable, "-m", "pi_embodied_services.rl.isolated", "--help"],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])},
    )
    assert ran.returncode == 0 and "--timeout" in ran.stdout


def test_a_programme_that_floods_stderr_is_cut_at_the_file_limit_and_the_parent_reads_only_the_tail(
    tmp_path, waived, capsys
):
    flood = (
        "def reward(obs, action, next_obs, info):\n"
        "    w = __import__('sys').stderr.write\n"
        "    for _ in range(20):\n"
        "        w('x' * 10_000_000)\n"
        "    return 1.0\n"
    )
    out, status = job(tmp_path, flood)
    err = capsys.readouterr().err
    assert status == 1 and not out.exists()
    assert (
        err.startswith("rl.isolated: training exited ")
        and len(err) < 2 * isolated.STDERR_TAIL
    )


def test_inside_the_sandbox_nothing_new_can_be_imported_on_any_host(
    tmp_path, waived, capsys
):
    # A root server's interpreter is unreadable to the sandbox uid; the path is closed everywhere so this
    # fails the same way on every host (only what was loaded before, math and numpy among it, is there).
    sneaky = "def reward(obs, action, next_obs, info):\n    __import__('csv')\n    return 1.0\n"
    out, status = job(tmp_path, sneaky)
    assert status == 1 and "No module named 'csv'" in capsys.readouterr().err


def test_training_can_start_from_an_earlier_policy(tmp_path):
    env = gymnasium.make("CartPole-v1")
    config = ppo.Config(steps=256, rollout=128, epochs=1, minibatch=64, hidden=8)
    first, _ = ppo.train(env, config, 0)
    # A learning rate too small to move anything: the networks come back as they went in.
    still = ppo.Config(**{**ppo.config_dict(config), "lr": 1e-12})
    again, _ = ppo.train(env, still, 1, init=first)
    for k in first:
        if k.startswith(("pi_", "vf_")):
            np.testing.assert_allclose(again[k], first[k], atol=1e-6)
    fresh, _ = ppo.train(env, still, 1)
    assert not np.allclose(fresh["pi_W1"], first["pi_W1"])
    env.close()


def test_a_stage_starts_from_the_previous_policy_and_is_judged_by_its_checker(
    tmp_path, waived, capsys
):
    for d in "abcdef":
        (tmp_path / d).mkdir()
    first, status = job(tmp_path / "a", ONE)
    assert status == 0, capsys.readouterr().err
    checker = tmp_path / "check.py"
    checker.write_text(
        "def check(observations, actions, infos):\n    return len(actions) >= 1\n"
    )
    policy = first / "policy.npz"
    out, status = job(
        tmp_path / "b", ONE, "--init", str(policy), "--checker", str(checker),
        "--horizon", "30",
    )  # fmt: skip
    assert status == 0, capsys.readouterr().err
    t = json.loads((out / "train.json").read_text())
    assert t["init"] == {
        "file": str(policy.resolve()),
        "sha256": hashlib.sha256(policy.read_bytes()).hexdigest(),
    }
    assert (
        t["checker"]["verdicts"] == [True, True] and t["checker"]["checker_rate"] == 1
    )
    assert (
        t["checker"]["horizon"] == 30
        and (out / "checker.py").read_text() == checker.read_text()
    )
    # No steps from an earlier policy: that policy judged as it is (a stalled curriculum's, on the last stage).
    out, status = job(
        tmp_path / "e",
        ONE,
        "--init",
        str(policy),
        "--steps",
        "0",
        "--checker",
        str(checker),
    )
    assert status == 0, capsys.readouterr().err
    with np.load(out / "policy.npz") as a, np.load(policy) as b:
        assert sorted(a.files) == sorted(b.files) and all(
            np.array_equal(a[k], b[k]) for k in a.files
        )
    assert json.loads((out / "train.json").read_text())["curve"] == []
    out, status = job(tmp_path / "f", ONE, "--steps", "0")
    assert (
        status == 1
        and "steps must be a whole number >= 1, not 0" in capsys.readouterr().err
    )
    # A checker that does not answer True or False fails the job with its reason.
    checker.write_text("def check(observations, actions, infos):\n    return 1\n")
    out, status = job(tmp_path / "c", ONE, "--checker", str(checker))
    assert status == isolated.EXIT_CHECKER == 4 and not (out / "train.json").exists()
    assert "the checker exited 1" in capsys.readouterr().err
    # A policy of another width is refused before anything runs.
    out, status = job(tmp_path / "d", ONE, "--init", str(policy), "--hidden", "16")
    assert status == 1 and "the policy has arrays" not in (
        err := capsys.readouterr().err
    )
    assert "is float64[4, 8], not float[4, 16]" in err


def test_a_file_among_the_kwargs_is_read_and_checked_before_the_child_enters_the_sandbox(
    tmp_path, waived, capsys, monkeypatch
):
    # The child finds the module as the job's interpreter does: on PYTHONPATH.
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).parent))
    monkeypatch.chdir(tmp_path)
    scene = tmp_path / "scene.txt"
    scene.write_text("2.0\n")
    sha = hashlib.sha256(b"2.0\n").hexdigest()
    for d in "abc":
        (tmp_path / d).mkdir()
    env = ["--import", "kwargs_env", "--kwargs"]
    # KwFile-v0 refuses to be made once the import path is emptied, which entering the sandbox does:
    # a job that trains made the child's environment, and so read the file, before that. The child's
    # working directory is its own, so the relative path reached it as an absolute one.
    out, status = job(tmp_path / "a", ONE, *env, '{"scene": "./scene.txt", "scale": 0.5}', env="KwFile-v0")  # fmt: skip
    assert status == 0, capsys.readouterr().err
    t = json.loads((out / "train.json").read_text())
    assert t["kwargs"] == {"scale": 0.5}
    assert t["assets"] == {"scene": {"file": str(scene.resolve()), "sha256": sha}}
    assert t["curve"] and t["evaluation"]["episodes"] == 2
    # The child holds its environment to the digest this process recorded: a file that changes as
    # the child reads it (here the environment rewrites it, in the child only) fails the training.
    out, status = job(tmp_path / "b", ONE, *env, '{"scene": "./scene.txt", "rewrite": "child"}', env="KwFile-v0")  # fmt: skip
    err = capsys.readouterr().err
    assert status == 1 and not (out / "train.json").exists()
    assert "training exited 1" in err and "changed while the job ran" in err
    assert f"SHA-256 {sha[:12]} when the job read it" in err
    # Malformed kwargs are refused before anything is made or run.
    out, status = job(tmp_path / "c", ONE, "--kwargs", "[1]")
    assert status == 1 and not out.exists()
    assert (
        capsys.readouterr().err
        == "rl.isolated: --kwargs must be a JSON object of keyword arguments, not [1]\n"
    )


def test_every_environment_of_the_isolated_job_is_made_with_the_kwargs(
    tmp_path, waived, capsys
):
    # Without gravity and with no torque Pendulum's speed never changes; the evaluation's return says
    # which environment it ran in, and the child's curve which one it trained in.
    (tmp_path / "g").mkdir()
    (tmp_path / "plain").mkdir()
    out, status = job(tmp_path / "g", ONE, "--kwargs", '{"g": 0.0}', env="Pendulum-v1")
    assert status == 0, capsys.readouterr().err
    g = json.loads((out / "train.json").read_text())
    out, status = job(tmp_path / "plain", ONE, env="Pendulum-v1")
    assert status == 0, capsys.readouterr().err
    plain = json.loads((out / "train.json").read_text())
    assert (g["kwargs"], g["assets"]) == ({"g": 0.0}, {})
    assert (plain["kwargs"], plain["assets"]) == ({}, {})
    assert g["curve"][-1]["mean_task_return"] != plain["curve"][-1]["mean_task_return"]
    assert (
        g["evaluation"]["mean_task_return"] != plain["evaluation"]["mean_task_return"]
    )


def test_the_child_trains_on_the_environment_this_process_made_from_a_relative_directory(
    tmp_path, waived, capsys, monkeypatch
):
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).parent))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "scene").mkdir()
    (tmp_path / "scene" / "gain.txt").write_text("2.0\n")
    for d in "ab":
        (tmp_path / d).mkdir()
    env = ["--import", "kwargs_env", "--kwargs"]
    # A directory is no file kwarg: it reaches the child as it was given, and the child's own
    # working directory is an empty one. KwRoot-v0 falls back to a gain of 1 where it finds no
    # <root>/gain.txt, and shows its gain in the observation: the statistics the child's trainer
    # kept of it say which environment the policy saw.
    out, status = job(tmp_path / "a", ONE, *env, '{"root": "./scene"}', env="KwRoot-v0")
    assert status == 0, capsys.readouterr().err
    t = json.loads((out / "train.json").read_text())
    assert (t["kwargs"], t["assets"]) == ({"root": "./scene"}, {})
    with np.load(out / "policy.npz") as npz:
        assert npz["obs_mean"][1] == pytest.approx(2.0, abs=1e-3)
    # An environment that reads the directory only at its reset reads it in the child's own
    # directory there: its first observation is not this process's, and the job fails.
    out, status = job(tmp_path / "b", ONE, *env, '{"root": "./scene", "lazy": true}', env="KwRoot-v0")  # fmt: skip
    err = capsys.readouterr().err
    assert status == 1 and not (out / "train.json").exists()
    assert "training exited 1" in err
    assert "the sandboxed child's KwRoot-v0 is not the job's: reset from seed 0" in err
    assert "it observes [0.0, 1.0], and the job's observed [0.0, 2.0]" in err


def test_the_first_observation_is_checked_only_where_it_says_something(
    tmp_path, waived, capsys, monkeypatch
):
    import gymnasium as gym
    import kwargs_env  # noqa: F401

    from pi_embodied_services.rl.env_kwargs import EnvKwargs, child_setup

    # Without kwargs the child's environment is made as it always was: nothing to compare.
    env = gym.make("Pendulum-v1")
    assert (
        child_setup(EnvKwargs({}, {}, str(tmp_path)), "Pendulum-v1", env, 0)[
            "env_first"
        ]
        is None
    )
    # With kwargs, an environment whose reset repeats from its seed is held to its first observation.
    first = child_setup(
        EnvKwargs({"g": 9.0}, {}, str(tmp_path)), "Pendulum-v1", env, 3
    )["env_first"]
    assert first["seed"] == 3 and len(first["observation"]) == 3
    env.close()
    # One whose reset draws from the process's own generator would differ in the child whatever the
    # kwargs: it is not compared, with kwargs or without.
    env = gym.make("KwUnseeded-v0")
    assert (
        child_setup(EnvKwargs({"g": 1.0}, {}, str(tmp_path)), "KwUnseeded-v0", env, 0)[
            "env_first"
        ]
        is None
    )
    env.close()
    # Such an environment trains in the sandbox as it did before --kwargs existed.
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).parent))
    monkeypatch.chdir(tmp_path)
    for i, extra in enumerate(([], ["--kwargs", '{"g": 1.0}'])):
        (tmp_path / f"u{i}").mkdir()
        out, status = job(
            tmp_path / f"u{i}",
            ONE,
            "--import",
            "kwargs_env",
            *extra,
            env="KwUnseeded-v0",
        )
        assert status == 0, capsys.readouterr().err
        assert (out / "train.json").exists()


GOOD_CHECK = "def check(observations, actions, infos):\n    return True\n"
BAD_CHECKS = [
    ("import os\n" + GOOD_CHECK, "the checker imports 'os'"),
    (
        "def check(observations, actions):\n    return True\n",
        "`check` must take exactly",
    ),
    ("def check(:\n", "the checker does not parse"),
    (
        "def verdict(observations, actions, infos):\n    return True\n",
        "defines `check` 0 times",
    ),
    (GOOD_CHECK + "#" * isolated.PROGRAM_BYTES, "at most 65536 are taken"),
]


def test_a_fault_of_the_checker_is_told_apart_from_a_refusal_of_the_program(
    tmp_path, waived, capsys
):
    """A reward loop hands every model-written program the operator's checker: the job's exit status
    says whose fault a refusal is, whatever the two messages share."""
    checker = tmp_path / "check.py"
    for i, (source, why) in enumerate(BAD_CHECKS):
        (tmp_path / str(i)).mkdir()
        checker.write_text(source)
        out, status = job(tmp_path / str(i), ONE, "--checker", str(checker))
        assert status == isolated.EXIT_CHECKER and not out.exists(), why
        assert why in capsys.readouterr().err
    # The same faults in the reward program are the program's: exit 1, with a good checker or none.
    checker.write_text(GOOD_CHECK)
    for name, extra in [("p", []), ("q", ["--checker", str(checker)])]:
        (tmp_path / name).mkdir()
        out, status = job(tmp_path / name, "import os\n" + ONE, *extra)
        assert (
            status == 1 and "the reward program imports 'os'" in capsys.readouterr().err
        )
    # A checker that is missing is the caller's fault too.
    (tmp_path / "m").mkdir()
    out, status = job(tmp_path / "m", ONE, "--checker", str(tmp_path / "none.py"))
    assert status == isolated.EXIT_CHECKER and "none.py" in capsys.readouterr().err


def test_check_makes_a_jobs_checks_of_the_checker_and_runs_nothing(tmp_path, capsys):
    """No waiver and no environment: --check reads the file and decides, on any host."""
    checker = tmp_path / "check.py"
    checker.write_text(GOOD_CHECK)
    assert isolated.main(["--check", "--checker", str(checker)]) == 0
    assert capsys.readouterr() == ("", "")
    for source, why in BAD_CHECKS:
        checker.write_text(source)
        assert isolated.main(["--check", "--checker", str(checker)]) == 4
        err = capsys.readouterr().err
        assert err.startswith("rl.isolated: ") and why in err
    assert sorted(p.name for p in tmp_path.iterdir()) == ["check.py"]
    with pytest.raises(SystemExit) as e:
        isolated.main(["--check"])
    assert e.value.code == 2 and "--check needs --checker" in capsys.readouterr().err
    # Without --check a job still needs its three arguments, and says so as before.
    with pytest.raises(SystemExit) as e:
        isolated.main(["--checker", str(checker), "--env", "CartPole-v1"])
    assert e.value.code == 2
    assert (
        "the following arguments are required: --out, --reward"
        in capsys.readouterr().err
    )


def test_a_programs_terms_come_back_with_the_curve_as_names_and_numbers(
    tmp_path, waived
):
    program = "def reward(obs, action, next_obs, info):\n    return 1.0, {'alive': 1.0, 'tilt': -abs(float(next_obs[2]))}\n"
    out, code = job(tmp_path, program)
    assert code == 0
    last = json.loads((out / "train.json").read_text())["curve"][-1]
    assert last["terms"]["alive"] == last["mean_return"] > 0 > last["terms"]["tilt"]
    curve = tmp_path / "curve.json"
    point = {"steps": 1, "episodes": 1, "mean_return": 1.0, "mean_task_return": 1.0}
    for terms, why in (
        ([], "not 1 to 16"),
        ({}, "not 1 to 16"),
        ({f"t{i}": 1.0 for i in range(17)}, "not 1 to 16"),
        ({"ignore the task": 1.0}, "names a term by no identifier"),
        ({"a": True}, "term a is not a number"),
        ({"a": "1"}, "term a is not a number"),
        ({"a": float("nan")}, "term a is not a number"),
    ):
        curve.write_text(json.dumps([{**point, "terms": terms}]))
        with pytest.raises(isolated.SandboxError, match=why):
            isolated.read_curve(curve)
    curve.write_text(json.dumps([{**point, "terms": {"a": 1}, "more": 2}]))
    assert isolated.read_curve(curve) == [{**point, "terms": {"a": 1.0}}]


def test_another_trainer_is_refused_in_the_sandbox_and_nothing_runs(
    tmp_path, waived, capsys
):
    for extra in (
        ("--trainer", "sb3-ppo"),
        ("--trainer=rsl-rl-ppo", "--num_envs", "4"),
    ):
        out, code = job(
            tmp_path,
            "def reward(obs, action, next_obs, info):\n    return 1.0\n",
            *extra,
        )
        assert code == 1 and not out.exists()
        assert "does not run in the sandbox" in capsys.readouterr().err
