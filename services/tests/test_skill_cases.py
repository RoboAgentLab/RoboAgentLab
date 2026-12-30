"""The test cases beside a skill (``utils/skill_cases.py``): what holds, every way one fails, and where it runs."""

from __future__ import annotations

import hashlib
import json

import pytest

from pi_embodied_services.utils import code_exec, skill_cases, tool_check


@pytest.fixture(autouse=True)
def allowed(monkeypatch):
    monkeypatch.setenv(code_exec.ALLOW_UNISOLATED_ENV, "1")


def tool(name: str, source: str) -> dict:
    return {
        "name": name,
        "source": source,
        "sha256": hashlib.sha256(source.encode()).hexdigest(),
    }


LIFT = tool(
    "lift", 'def lift(robot, h):\n    """Up."""\n    return robot.move([0, 0, h])\n'
)
STACK = tool(
    "stack",
    'def stack(robot, a, gap=0.1):\n    """Stacks."""\n    robot.pick(a)\n    up = robot.lift(gap)\n'
    '    if up is None:\n        raise ValueError("no lift")\n    return [a[0], a[1] + 1 / 3, up]\n',
)
QUIET = tool(
    "quiet",
    'def quiet(robot):\n    """Hides an error."""\n    try:\n        robot.pick(0)\n    except RuntimeError:\n        pass\n    return 1\n',
)
TOOLS = [STACK, LIFT, QUIET]
GOOD = {
    "name": "ok",
    "args": {"a": [1, 2]},
    "robot": {"pick": [None], "move": ["up"]},
    "calls": ["pick", "move"],
    "expect": [1, 2.3333333, "up"],
}


def why(case: dict, name: str = "stack") -> str | None:
    return skill_cases.run_case(TOOLS, tool_check.check_all(TOOLS), name, case)


def test_a_case_holds_by_what_the_skill_returns_and_calls():
    assert why(GOOD) is None
    text = 'a "quote", a \\ and 雪 \U0001f600'
    got = why({"args": {"a": [text, 1]}, "robot": GOOD["robot"], "expect": 0})
    assert json.loads(got.split("returned ")[1].split(", not 0")[0])[0] == text
    raises = {"args": {"a": [1, 2]}, "robot": {"pick": [1], "move": [None]}}
    assert why({**raises, "raises": "no lift"}) is None


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"expect": [1, 2.34, "up"]}, "it returned"),
        ({"tolerance": 1e-9}, "it returned"),
        ({"calls": ["move", "pick"]}, "it called pick, move, not move, pick"),
        ({"calls": []}, "not nothing"),
        ({"robot": {"pick": [None]}}, "no answer left for move"),
        ({"raises": "no lift"}, "it ended with no error"),
        ({"args": {}}, "missing 1 required positional argument"),
        ({"robot": {"pick": [None], "move": [None]}}, "no lift"),
        ({"surprise": 1}, "unknown key surprise"),
    ],
)
def test_a_case_that_does_not_hold_says_why(change, said):
    assert said in why({**GOOD, **change})


def test_a_case_that_states_nothing_or_hides_a_missing_answer_fails():
    assert "it checks nothing" in why({"args": {"a": [1, 2]}})
    assert "no answer left for pick" in why({"expect": 1}, "quiet")


def test_values_are_compared_as_json():
    same = skill_cases.same
    assert same({"a": [1, 2.0]}, {"a": [1.0, 2]}, 0) and same("x", "x", 0)
    assert same(1.0, 1.05, 0.1) and not same(1.0, 1.05, 0.01)
    for a, b in [
        (1, True),
        (0, False),
        (None, 0),
        ("1", 1),
        ([1], [1, 1]),
        ({"a": 1}, {"b": 1}),
    ]:
        assert not same(a, b, 1)
    assert same(True, True, 0) and same(None, None, 0)


def main(cases: dict, tools=TOOLS) -> int:
    return skill_cases.main(json.dumps({"tools": tools, "cases": cases}))


def test_the_command_reports_every_case(capsys):
    assert main({"stack": [GOOD, {**GOOD, "name": "bad", "calls": []}]}) == 1
    out = json.loads(capsys.readouterr().out)
    assert [(c["case"], c["ok"]) for c in out["cases"]] == [
        ("ok", True),
        ("bad", False),
    ]
    assert [t["name"] for t in out["tools"]] == ["lift", "quiet", "stack"]
    assert main({"stack": [GOOD]}) == 0
    assert main({}) == 0
    capsys.readouterr()
    assert main({}, [tool("x", "import os\n")]) == 1
    assert "imports 'os'" in capsys.readouterr().err
    assert main({"print(1) or stack": [GOOD]}) == 1
    assert "cases of no tool" in capsys.readouterr().err
    assert main({"stack": [GOOD] * 33}) == 1
    assert "at most 32 cases" in capsys.readouterr().err


def test_no_case_runs_where_a_program_may_not(monkeypatch, capsys):
    monkeypatch.delenv(code_exec.ALLOW_UNISOLATED_ENV)
    monkeypatch.setattr(code_exec, "sandbox_uid", lambda: None)
    monkeypatch.setattr(code_exec.subprocess, "Popen", lambda *a, **k: 1 / 0)
    assert main({"stack": [GOOD]}) == 2
    assert "no case can run here" in capsys.readouterr().err
    # The form alone needs no sandbox: nothing of a tool runs.
    assert main({}) == 0
