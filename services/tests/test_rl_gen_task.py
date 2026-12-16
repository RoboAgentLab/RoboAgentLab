"""Admitting a generated task: the checker passes the expert and fails a random policy, each program in its own sandbox."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from pi_embodied_services.rl import gen_task  # noqa: E402
from pi_embodied_services.rl.reward import RewardError  # noqa: E402
from pi_embodied_services.rl.sandbox import SandboxError  # noqa: E402
from pi_embodied_services.utils import code_exec  # noqa: E402

BALANCED = (
    "def check(observations, actions, infos):\n"
    "    return len(actions) >= 100 and bool((abs(observations[:, 0]) < 1.0).all())\n"
)
EXPERT = "def act(obs, step):\n    x, v, angle, w = obs\n    return 1 if angle + 0.5 * w + 0.05 * x + 0.1 * v > 0 else 0\n"
ANYTHING = "def check(observations, actions, infos):\n    return True\n"


@pytest.fixture
def waived(monkeypatch):
    monkeypatch.setenv(code_exec.ALLOW_UNISOLATED_ENV, "1")
    monkeypatch.setattr(code_exec, "sandbox_uid", lambda: None)


def admit(
    tmp_path: Path, checker: str, expert: str, *extra: str, env: str = "CartPole-v1"
):
    (tmp_path / "check.py").write_text(checker)
    (tmp_path / "expert.py").write_text(expert)
    out = tmp_path / "out"
    args = ["--env", env, "--checker", str(tmp_path / "check.py"), "--expert", str(tmp_path / "expert.py"),
            "--out", str(out), "--episodes", "4", "--horizon", "100", *extra]  # fmt: skip
    status = gen_task.main(args)
    return (
        out,
        status,
        (
            json.loads((out / "task.json").read_text())
            if (out / "task.json").exists()
            else None
        ),
    )


def test_a_task_whose_checker_passes_the_expert_and_fails_a_random_policy_is_admitted(
    tmp_path, waived
):
    out, status, t = admit(tmp_path, BALANCED, EXPERT)
    assert status == 0 and t["admitted"] is True and t["reasons"] == []
    assert t["expert"]["verdicts"] == [True] * 4 and t["expert"]["lengths"] == [100] * 4
    assert t["random"]["checker_rate"] == 0.0 and max(t["random"]["lengths"]) < 100
    assert (
        t["expert"]["mean_task_return"] == 100.0
        and t["expert"]["env_success_rate"] is None
    )
    assert (out / "checker.py").read_text() == BALANCED and (
        out / "expert.py"
    ).read_text() == EXPERT
    with np.load(out / "expert_actions.npz", allow_pickle=False) as npz:
        assert sorted(npz.files) == ["e0", "e1", "e2", "e3"] and npz["e0"].shape == (
            100,
        )
    assert t["isolation"] == {
        "uid": None,
        "waiver": f"{code_exec.ALLOW_UNISOLATED_ENV}=1",
    }
    assert gen_task.main(["--env", "CartPole-v1", "--checker", str(tmp_path / "check.py"), "--expert",
                          str(tmp_path / "expert.py"), "--out", str(out)]) == 1  # fmt: skip


def test_a_checker_that_passes_anything_or_an_expert_that_fails_is_not_admitted_and_says_why(
    tmp_path, waived
):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _, status, t = admit(tmp_path / "a", ANYTHING, EXPERT)
    assert status == 0 and t["admitted"] is False
    assert t["reasons"] == [
        "the checker passes 100% of a random policy's episodes, above 20%"
    ]
    lazy = "def act(obs, step):\n    return 0\n"
    _, status, t = admit(tmp_path / "b", BALANCED, lazy)
    assert status == 0 and t["admitted"] is False
    assert t["reasons"] == ["the checker passes 0% of the expert's episodes, below 80%"]


def test_the_expert_cannot_tell_the_checker_what_it_did(tmp_path, waived):
    # The expert writes a note into its directory; the checker only passes an episode if it finds it.
    leaky = "def act(obs, step):\n    open('note', 'w').write('done')\n    x, v, angle, w = obs\n    return 1 if angle + 0.5 * w > 0 else 0\n"
    reads = "def check(observations, actions, infos):\n    try:\n        open('note').read()\n        return True\n    except OSError:\n        return False\n"
    _, status, t = admit(tmp_path, reads, leaky)
    assert status == 0 and t["expert"]["checker_rate"] == 0.0


def test_a_box_environment_gets_the_expert_actions_clipped_to_its_bounds(
    tmp_path, waived
):
    pump = "def act(obs, step):\n    return [5.0]\n"
    swung = "def check(observations, actions, infos):\n    return bool((abs(actions) <= 2.0).all()) and len(actions) == 50\n"
    _, status, t = admit(
        tmp_path, swung, pump, "--horizon", "50", "--max-random", "1", env="Pendulum-v1"
    )
    assert status == 0 and t["expert"]["checker_rate"] == 1.0 and t["admitted"] is True
    assert t["expert"]["lengths"] == [50] * 4


def test_programs_that_are_not_ones_or_fail_are_refused_with_their_reason(
    tmp_path, waived, capsys
):
    cases = [
        ("import os\n" + BALANCED, EXPERT, "the checker imports 'os'"),
        (BALANCED, "def act(obs):\n    return 0\n", "`act` must take exactly (obs, step)"),
        (BALANCED, "def act(obs, step):\n    return 'left'\n", "the expert exited 1: pi_embodied_services.rl.reward.RewardError: `act` returned str, not an action index"),
        (BALANCED, "def act(obs, step):\n    return 7\n", "`act` returned 7, not an action in [0, 2)"),
        ("def check(observations, actions, infos):\n    return 1\n", EXPERT, "the checker exited 1: pi_embodied_services.rl.reward.RewardError: `check` returned int, not True or False"),
        (BALANCED, "def act(obs, step):\n    while True:\n        pass\n", "the expert did not finish within 3 s"),
    ]  # fmt: skip
    for i, (checker, expert, why) in enumerate(cases):
        (tmp_path / str(i)).mkdir()
        out, status, t = admit(tmp_path / str(i), checker, expert, "--timeout", "3")
        err = capsys.readouterr().err
        assert status == 1 and t is None and not out.exists(), why
        assert why in err, err


def test_without_isolation_nothing_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv(code_exec.ALLOW_UNISOLATED_ENV, raising=False)
    monkeypatch.setattr(
        code_exec,
        "code_isolation_error",
        lambda: "run_code refused: no sandbox uid here",
    )
    out, status, _ = admit(tmp_path, BALANCED, EXPERT)
    assert status == 3 and not out.exists()
    assert (
        capsys.readouterr().err
        == "rl.gen_task: a program from a model is refused: no sandbox uid here\n"
    )


def _space(kind="discrete"):
    if kind == "discrete":
        return {"kind": "discrete", "act_dim": 2, "low": None, "high": None}
    return {
        "kind": "box",
        "act_dim": 2,
        "low": np.array([-1.0, -1.0]),
        "high": np.array([1.0, 1.0]),
    }


def test_the_experts_actions_are_read_back_as_valid_actions_for_each_episode_only():
    def npz(**arrays):
        import io

        b = io.BytesIO()
        np.savez(b, **arrays)
        return b.getvalue()

    got = gen_task.read_actions(
        npz(e0=np.array([0, 1, 1]), e1=np.array([], dtype=np.int64)), 2, 5, _space()
    )
    assert [a.tolist() for a in got] == [[0, 1, 1], []]
    box = gen_task.read_actions(npz(e0=np.array([[3.0, -0.5]])), 1, 5, _space("box"))
    assert box[0].tolist() == [[1.0, -0.5]]
    for data, why in [
        (b"junk", "not readable as arrays"),
        (npz(e0=np.array([0]), e9=np.array([0])), "for episodes"),
        (npz(e0=np.array([0, 2])), "not a list of action indices"),
        (npz(e0=np.array([0.5])), "not a list of action indices"),
        (npz(e0=np.zeros(9, dtype=np.int64)), "more than the horizon 5"),
    ]:
        with pytest.raises(SandboxError, match=why):
            gen_task.read_actions(data, 1, 5, _space())
    with pytest.raises(SandboxError, match="not a list of 2-number actions"):
        gen_task.read_actions(npz(e0=np.array([[np.nan, 0.0]])), 1, 5, _space("box"))


def test_an_expert_return_value_is_an_action_or_refused():
    assert gen_task.as_action(np.int64(1), _space()) == 1
    assert gen_task.as_action([2.0, -3.0], _space("box")).tolist() == [1.0, -1.0]
    for bad, sp in [
        (True, _space()),
        (1.0, _space()),
        ("x", _space("box")),
        ([1.0], _space("box")),
        ([np.inf, 0], _space("box")),
    ]:
        with pytest.raises(RewardError):
            gen_task.as_action(bad, sp)


def test_the_checker_sees_the_numbers_of_each_steps_info_only():
    info = {"x": 1.5, "n": np.int64(3), "ok": np.bool_(True), "v": np.array([1, 2]), "big": np.zeros(100),
            "s": "text", "nan": float("nan"), 7: 1}  # fmt: skip
    assert gen_task.info_numbers(info) == {
        "x": 1.5,
        "n": 3,
        "ok": True,
        "v": [1.0, 2.0],
    }
