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

"""The admit step: the rules of each stage, the decisions it writes, and that it keeps what the exporters keep."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from test_flywheel import record
from test_planner_export import write_session
from test_real2sim import GOOD, fake_rollout

from pi_embodied_services.admit import pipeline, rules
from pi_embodied_services.admit.__main__ import main
from pi_embodied_services.components.limits import Limits
from pi_embodied_services.finetuned import check_dataset
from pi_embodied_services.flywheel.export import _successful_episodes, planned_by
from pi_embodied_services.flywheel.planner_export import export_planner
from pi_embodied_services.flywheel.specs import select, spec

# -- quality -----------------------------------------------------------------------------------


def ramp(steps: int = 20, joints: int = 3, step: float = 0.01) -> np.ndarray:
    return np.cumsum(np.full((steps, joints), step), axis=0)


def test_a_joint_jump_above_the_limit_excludes_and_one_at_it_does_not():
    assert rules.joint_motion(ramp()) is None
    q = ramp()
    q[10:, 1] += (
        math.radians(30) - 0.01
    )  # the step itself is 0.01: exactly 30 deg at step 9
    assert rules.joint_motion(q) is None
    q[10:, 1] += 1e-6
    reason, detail = rules.joint_motion(q)
    assert reason == "joint_jump" and "joint 1" in detail and "step 9" in detail
    assert rules.joint_motion(q, max_jump_deg=45) is None
    assert rules.joint_motion(q, max_jump_deg=None) is None


def test_direction_reversals_are_off_by_default_and_counted_per_joint():
    q = ramp()
    q[:, 2] = 0.01 * (-1.0) ** np.arange(20)
    assert rules.joint_motion(q) is None
    reason, detail = rules.joint_motion(q, max_reversal_frac=0.5)
    assert reason == "direction_reversals" and "joint 2" in detail
    # A move below the deadband is no move: jitter that small reverses nothing.
    assert rules.joint_motion(q * 0.01, max_reversal_frac=0.5) is None
    # One turn-around in a long motion is under the limit.
    there_and_back = np.concatenate([ramp(10, 1), ramp(10, 1)[::-1]])
    assert rules.joint_motion(there_and_back, max_reversal_frac=0.2) is None
    assert (
        rules.joint_motion(there_and_back, max_reversal_frac=0.0)[0]
        == "direction_reversals"
    )


def test_joints_that_cannot_be_read_are_excluded():
    assert rules.joint_motion(np.zeros(5))[0] == "joints_unreadable"
    assert rules.joint_motion([[0.0, math.nan]])[0] == "joints_unreadable"
    assert rules.joint_motion(np.zeros((1, 4))) is None


def test_the_limits_file_decides_over_actions_and_joints():
    limits = Limits({"action_low": -1, "action_high": 1, "max_joint_step_rad": 0.05})
    ok = np.zeros((4, 2))
    assert rules.within_limits(limits, actions=ok, joints=ramp(5, 2)) is None
    out = ok.copy()
    out[2, 1] = 1.5
    reason, detail = rules.within_limits(limits, actions=out)
    assert reason == "limits" and detail.startswith("action 2:")
    reason, detail = rules.within_limits(limits, joints=ramp(5, 2, step=0.06))
    assert reason == "limits" and detail.startswith("joints at step 1:")
    # A speed cap needs the step's seconds; with them it holds.
    speed = Limits({"max_joint_radps": 1.0})
    assert rules.within_limits(speed, joints=ramp(5, 2), dt=0.05) is None
    assert (
        rules.within_limits(speed, joints=ramp(5, 2, step=0.06), dt=0.05)[0] == "limits"
    )
    assert rules.within_limits(speed, joints=ramp(5, 2))[0] == "limits"


# -- hygiene, selection, dedup -------------------------------------------------------------------


def test_overlap_matches_every_field_an_instance_names():
    task = {"robot": "libero", "suite": "libero_10", "task": "3", "seed": "0"}
    assert rules.overlap(task, [{"suite": "libero_10", "task": 3}])[0] == "eval_overlap"
    assert rules.overlap(task, [{"suite": "libero_10", "task": 3, "seed": 1}]) is None
    assert rules.overlap(task, [{"suite": "libero_90"}, {"scene": "kitchen"}]) is None
    assert rules.overlap(task, [{"suite": "libero_10"}])[1].startswith("instance 0")
    # An instance that names nothing holds nothing; a missing field is no match.
    assert rules.overlap(task, [{}]) is None
    assert rules.overlap({"suite": None}, [{"suite": None}]) is not None
    assert rules.overlap({"suite": None}, [{"suite": "None"}]) is None


def test_threshold_top_share_and_duplicates():
    assert rules.below(0.5, 0.5) is None
    assert rules.below(0.49, 0.5)[0] == "below_threshold"
    assert rules.below(None, 0.5)[0] == rules.below(math.nan, 0.5)[0] == "no_score"
    scores = {"a": 1.0, "b": 3.0, "c": 3.0, "d": 0.0}
    assert rules.top_share(scores, 0.5) == {"b", "c"}
    assert rules.top_share(scores, 0.7) == {"a", "b", "c"}  # ceil(2.8)
    assert rules.top_share(scores, 0.25) == {"b"}  # the id breaks a tie
    assert rules.top_share(scores, 1) == set(scores)
    for bad in (0, 1.01, -1):
        with pytest.raises(ValueError):
            rules.top_share(scores, bad)
    assert rules.duplicates(
        [("a", "x"), ("b", "y"), ("c", "x"), ("d", None), ("e", None)]
    ) == {"c": "a"}


# -- the decisions -------------------------------------------------------------------------------


def stage(name, provider, each=None, across=None):
    s = {"stage": name, "provider": provider, "params": {}}
    s["each" if each else "across"] = each or across
    return s


def test_decide_runs_the_stages_in_order_and_a_later_stage_sees_only_what_is_kept():
    items = [
        {"id": i, "digest": d}
        for i, d in (("a", "1"), ("b", "1"), ("c", "2"), ("d", "3"))
    ]
    seen = []

    def second(it):
        seen.append(it["id"])
        return ("low", "too low") if it["id"] == "c" else None

    body = pipeline.decide(
        "sessions",
        items,
        [
            stage(
                "validity",
                "first",
                each=lambda it: ("bad", None) if it["id"] == "a" else None,
            ),
            stage("quality", "second", each=second),
            pipeline.dedup_stage(),
        ],
    )
    assert seen == ["b", "c", "d"]
    assert [
        (e["id"], e["decision"], e["stage"], e["provider"], e["reason"])
        for e in body["episodes"]
    ] == [
        ("a", "excluded", "validity", "first", "bad"),
        (
            "b",
            "kept",
            None,
            None,
            None,
        ),  # its duplicate was excluded before: it is the first one left
        ("c", "excluded", "quality", "second", "low"),
        ("d", "kept", None, None, None),
    ]
    assert body["totals"] == {
        "episodes": 4,
        "kept": 2,
        "excluded": {"quality/low": 1, "validity/bad": 1},
    }
    assert [s["provider"] for s in body["stages"]] == [
        "first",
        "second",
        "content_digest",
    ]
    assert pipeline.kept(body) == ["b", "d"]
    json.dumps(body)


def test_decide_refuses_stages_out_of_order_and_shared_ids():
    one = [{"id": "a", "digest": None}]
    with pytest.raises(ValueError, match="out of order"):
        pipeline.decide(
            "units",
            one,
            [
                stage("quality", "q", each=lambda it: None),
                stage("validity", "v", each=lambda it: None),
            ],
        )
    with pytest.raises(ValueError, match="out of order"):
        pipeline.decide("units", one, [stage("judge", "j", each=lambda it: None)])
    with pytest.raises(ValueError, match="share an id"):
        pipeline.decide("units", one * 2, [])
    with pytest.raises(ValueError, match="source"):
        pipeline.decide("videos", one, [])


def test_duplicates_keep_the_first_of_each_content():
    items = [{"id": i, "digest": d} for i, d in (("a", "1"), ("b", "1"), ("c", "1"))]
    body = pipeline.decide("units", items, [pipeline.dedup_stage()])
    assert [(e["decision"], e["detail"]) for e in body["episodes"]] == [
        ("kept", None),
        ("excluded", "of a"),
        ("excluded", "of a"),
    ]


# -- sessions: what the planner export keeps -----------------------------------------------------


def runs_of_every_kind(runs):
    write_session(
        runs / "ok", outcome={"success": True}, result_json={"status": "success"}
    )
    write_session(
        runs / "fail", outcome={"success": False}, result_json={"status": "failure"}
    )
    write_session(
        runs / "planner_error", outcome={"success": True, "planner_error": "503"}
    )
    write_session(runs / "raw_ok", outcome={"terminated": True})
    write_session(runs / "raw_env", outcome={"success": True, "env_error": True})
    write_session(runs / "unfinished", outcome=None)
    write_session(
        runs / "leaked", outcome={"success": True, "planner_unparsed_call": True}
    )
    write_session(runs / "privileged", outcome={"success": True, "privileged": True})
    write_session(
        runs / "truth", outcome={"success": True, "modules": ["obs/gt_poses:sim"]}
    )
    write_session(
        runs / "operator", outcome={"success": True, "operator_verdict": "success"}
    )
    write_session(runs / "human", outcome={"success": True, "planner": "human"})


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"include_failures": True},
        {"include": ["privileged"]},
        {"include": ["operator"], "include_failures": True},
        {"planners": [*rules.MODEL_PLANNERS, "human"]},
    ],
)
def test_the_admit_step_keeps_the_sessions_the_planner_export_keeps(tmp_path, options):
    runs = tmp_path / "runs"
    runs_of_every_kind(runs)
    summary = export_planner([runs], tmp_path / "out", **options)
    items, _ = pipeline.sessions([runs])
    body = pipeline.decide(
        "sessions",
        items,
        [
            pipeline.session_stage(
                any_outcome=options.get("include_failures", False),
                include=options.get("include", ()),
                planners=options.get("planners", rules.MODEL_PLANNERS),
            )
        ],
    )
    assert len(pipeline.kept(body)) == summary["episodes"] > 0
    # The reasons are the export's own skip reasons, each under its stage.
    reasons: dict[str, int] = {}
    for e in body["episodes"]:
        if e["decision"] == "excluded":
            assert e["stage"] == rules.stage_of(e["reason"])
            reasons[e["reason"]] = reasons.get(e["reason"], 0) + 1
    assert reasons == summary["skipped"]


def test_session_decisions_name_stage_and_reason(tmp_path, capsys):
    runs = tmp_path / "runs"
    runs_of_every_kind(runs)
    assert main(["sessions", str(runs)]) == 0
    out = capsys.readouterr()
    body = json.loads(out.out)
    got = {
        e["id"].split("/")[0]: (e["decision"], e["stage"], e["reason"])
        for e in body["episodes"]
    }
    assert got == {
        "ok": ("kept", None, None),
        "raw_ok": ("kept", None, None),
        "fail": ("excluded", "outcome", "failure"),
        "planner_error": ("excluded", "validity", "planner_error"),
        "raw_env": ("excluded", "validity", "env_error"),
        "unfinished": ("excluded", "validity", "missing"),
        "leaked": ("excluded", "validity", "planner_unparsed_call"),
        "privileged": ("excluded", "hygiene", "privileged"),
        "truth": ("excluded", "hygiene", "ground_truth"),
        "operator": ("excluded", "outcome", "operator"),
        "human": ("excluded", "outcome", "planner_human"),
    }
    assert body["stages"][0] == {
        "stage": "validity",
        "provider": "planner_session",
        "params": {
            "any_outcome": False,
            "include": [],
            "planners": sorted(rules.MODEL_PLANNERS),
        },
    }
    assert body["stages"][-1]["provider"] == "content_digest"
    assert "kept 2 of 11 episodes" in out.err


def test_sessions_of_an_evaluation_s_instances_are_left_out(tmp_path, capsys):
    runs = tmp_path / "runs"
    write_session(runs / "a", outcome={"success": True, "note": "a"})
    write_session(runs / "b", outcome={"success": True, "note": "b"})
    held = tmp_path / "held.json"
    held.write_text(json.dumps([{"suite": "s", "task": 1, "seed": 7}]))
    assert main(["sessions", str(runs), "--against", str(held)]) == 0
    body = json.loads(capsys.readouterr().out)
    assert {(e["stage"], e["reason"]) for e in body["episodes"]} == {
        ("hygiene", "eval_overlap")
    }
    assert body["stages"][1]["params"]["instances"] == 1
    # Another seed is another instance; an eval dir's sessions name their own.
    held.write_text(json.dumps([{"suite": "s", "task": 1, "seed": 8}]))
    assert main(["sessions", str(runs), "--against", str(held)]) == 0
    assert json.loads(capsys.readouterr().out)["totals"]["kept"] == 2
    assert main(["sessions", str(runs / "a"), "--against", str(runs / "b")]) == 0
    assert json.loads(capsys.readouterr().out)["totals"] == {
        "episodes": 1,
        "kept": 0,
        "excluded": {"hygiene/eval_overlap": 1},
    }
    held.write_text("{}")
    assert main(["sessions", str(runs), "--against", str(held)]) == 1
    assert "a list of task instances" in capsys.readouterr().err


def test_with_tasks_lists_the_kept_sessions_instances_and_nothing_else_changes(
    tmp_path, capsys
):
    runs = tmp_path / "runs"
    runs_of_every_kind(runs)
    assert main(["sessions", str(runs)]) == 0
    plain = json.loads(capsys.readouterr().out)
    assert main(["sessions", str(runs), "--with-tasks"]) == 0
    named = json.loads(capsys.readouterr().out)
    assert not any("task" in e for e in plain["episodes"])
    kept = [e for e in named["episodes"] if e["decision"] == "kept"]
    assert kept and all({"suite", "task", "seed"} <= set(e["task"]) for e in kept)
    for e in named["episodes"]:
        assert ("task" in e) == (e["decision"] == "kept")
        e.pop("task", None)
    assert named == plain
    assert main(["units", str(runs), "--with-tasks"]) == 1
    assert "with-tasks" in capsys.readouterr().err


def test_a_session_score_selects_by_threshold_and_share(tmp_path, capsys):
    runs = tmp_path / "runs"
    for name, reward in (("a", 0.2), ("b", 0.6), ("c", 0.9), ("d", None)):
        write_session(
            runs / name, outcome={"success": True, "note": name, "reward": reward}
        )
    assert main(["sessions", str(runs), "--score", "reward", "--min-score", "0.5"]) == 0
    body = json.loads(capsys.readouterr().out)
    assert {e["id"].split("/")[0]: e["reason"] for e in body["episodes"]} == {
        "a": "below_threshold",
        "b": None,
        "c": None,
        "d": "no_score",
    }
    assert (
        main(
            [
                "sessions",
                str(runs),
                "--score",
                "reward",
                "--min-score",
                "0.5",
                "--top-share",
                "0.5",
            ]
        )
        == 0
    )
    body = json.loads(capsys.readouterr().out)
    assert pipeline.kept(body) == ["c/2026-09-26T00-00-00-000Z_0000abcd.jsonl"]
    assert [s["provider"] for s in body["stages"]] == [
        "planner_session",
        "score_threshold",
        "top_share",
        "content_digest",
    ]
    assert main(["sessions", str(runs), "--min-score", "0.5"]) == 1
    assert "need --score" in capsys.readouterr().err


# -- trajectories: what the LeRobot export keeps -------------------------------------------------


def libero(root, n, solved, steps=6):
    return record(
        root,
        "libero",
        ["libero_10", "task_03", f"seed_{n:03d}"],
        {"suite": "libero_10", "task_id": 3, "instruction": "x", "seed": n},
        steps,
        solved,
    )


def test_the_admit_step_keeps_the_trajectories_the_export_keeps(tmp_path, capsys):
    libero(tmp_path, 0, True)
    libero(tmp_path, 1, False)
    libero(tmp_path, 2, True, steps=8)
    rules_ = spec("libero")
    paths = select(tmp_path, "libero", "libero_10")
    exported = [
        p
        for p, _ in _successful_episodes(
            paths, spec=rules_, group=tuple(rules_["group"])
        )
    ]
    assert main(["trajectories", "--robot", "libero", str(tmp_path / "raw")]) == 0
    body = json.loads(capsys.readouterr().out)
    assert pipeline.kept(body) == [p.name for p in exported]
    assert [e["decision"] for e in body["episodes"]] == ["kept", "excluded", "kept"]
    assert (
        body["episodes"][1]["stage"] == "outcome"
        and body["episodes"][1]["reason"] == "failure"
    )
    assert all(len(e["digest"]) == 64 for e in body["episodes"])
    assert (
        main(
            [
                "trajectories",
                "--robot",
                "libero",
                "--include-failures",
                str(tmp_path / "raw"),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["totals"]["kept"] == 3


def test_an_episode_that_does_not_hold_the_spec_is_excluded_with_what_refused_it(
    tmp_path, capsys
):
    libero(tmp_path, 0, True)
    bad = libero(tmp_path, 1, True)
    meta = json.loads((bad / "episode.json").read_text())
    meta["schema_version"] = "0"
    (bad / "episode.json").write_text(json.dumps(meta))
    assert main(["trajectories", "--robot", "libero", str(tmp_path / "raw")]) == 0
    body = json.loads(capsys.readouterr().out)
    e = body["episodes"][1]
    assert (e["decision"], e["stage"], e["reason"]) == (
        "excluded",
        "validity",
        "invalid_episode",
    )
    assert "unsupported episode schema" in e["detail"] and e["digest"] is None
    # The export stops on the same episode: it does not go on without it.
    rules_ = spec("libero")
    with pytest.raises(ValueError, match="unsupported episode schema"):
        _successful_episodes(
            select(tmp_path, "libero", "libero_10"),
            spec=rules_,
            group=("suite", "task_id"),
        )


def test_trajectory_motion_limits_overlap_and_return(tmp_path, capsys):
    libero(tmp_path, 0, True)
    raw = str(tmp_path / "raw")
    # The recorded state counts up by 1 per step in every column: a jump of 1 rad (57 deg) per step.
    assert main(["trajectories", "--robot", "libero", raw, "--joints", "states"]) == 0
    e = json.loads(capsys.readouterr().out)["episodes"][0]
    assert (e["stage"], e["provider"], e["reason"]) == (
        "quality",
        "joint_motion",
        "joint_jump",
    )
    assert (
        main(
            [
                "trajectories",
                "--robot",
                "libero",
                raw,
                "--joints",
                "states",
                "--joint-unit",
                "deg",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["totals"]["kept"] == 1
    assert (
        main(
            [
                "trajectories",
                "--robot",
                "libero",
                raw,
                "--joints",
                "states",
                "--max-joint-jump-deg",
                "60",
            ]
        )
        == 0
    )
    body = json.loads(capsys.readouterr().out)
    assert (
        body["totals"]["kept"] == 1
        and body["stages"][2]["params"]["max_jump_deg"] == 60
    )
    assert main(["trajectories", "--robot", "libero", raw, "--joints", "nothing"]) == 0
    assert (
        json.loads(capsys.readouterr().out)["episodes"][0]["reason"]
        == "joints_unreadable"
    )
    assert (
        main(
            [
                "trajectories",
                "--robot",
                "libero",
                raw,
                "--joints",
                "states",
                "--joint-columns",
                "0-9",
            ]
        )
        == 0
    )
    assert (
        json.loads(capsys.readouterr().out)["episodes"][0]["reason"]
        == "joints_unreadable"
    )

    # The recorded actions are 0, 1, 2, ...: a limits file with a bound of 3 refuses the fifth.
    limits = tmp_path / "limits.json"
    limits.write_text(json.dumps({"action_high": 3}))
    assert (
        main(["trajectories", "--robot", "libero", raw, "--limits", str(limits)]) == 0
    )
    body = json.loads(capsys.readouterr().out)
    e = body["episodes"][0]
    assert (e["provider"], e["reason"]) == ("robot_limits", "limits") and e[
        "detail"
    ].startswith("action 4:")
    assert len(body["stages"][2]["params"]["limits_sha256"]) == 64
    limits.write_text(json.dumps({"action_high": 5}))
    assert (
        main(["trajectories", "--robot", "libero", raw, "--limits", str(limits)]) == 0
    )
    assert json.loads(capsys.readouterr().out)["totals"]["kept"] == 1

    held = tmp_path / "held.json"
    held.write_text(
        json.dumps([{"robot": "libero", "suite": "libero_10", "task_id": 3}])
    )
    assert main(["trajectories", "--robot", "libero", raw, "--against", str(held)]) == 0
    assert (
        json.loads(capsys.readouterr().out)["episodes"][0]["reason"] == "eval_overlap"
    )
    held.write_text(json.dumps([{"suite": "libero_10", "task_id": 4}]))
    assert main(["trajectories", "--robot", "libero", raw, "--against", str(held)]) == 0
    assert json.loads(capsys.readouterr().out)["totals"]["kept"] == 1

    assert (
        main(
            [
                "trajectories",
                "--robot",
                "libero",
                raw,
                "--score",
                "return",
                "--min-score",
                "0.5",
            ]
        )
        == 0
    )
    assert (
        json.loads(capsys.readouterr().out)["episodes"][0]["reason"]
        == "below_threshold"
    )
    assert (
        main(
            [
                "trajectories",
                "--robot",
                "libero",
                raw,
                "--score",
                "reward",
                "--min-score",
                "0",
            ]
        )
        == 1
    )
    assert main(["trajectories", raw]) == 1
    assert main(["trajectories", "--robot", "libero", str(tmp_path / "nothing")]) == 1
    capsys.readouterr()


# -- unit-token rollouts: Show-Harness's contract ------------------------------------------------


def test_the_admit_step_keeps_the_rollouts_the_dataset_check_passes(tmp_path, capsys):
    fake_rollout(tmp_path / "ok/rollout_000", GOOD)
    fake_rollout(tmp_path / "ok/rollout_001", GOOD, task="another")
    fake_rollout(tmp_path / "bad/rollout_000", GOOD[:-2])
    fake_rollout(tmp_path / "bad/rollout_001", GOOD, success=False)
    (tmp_path / "bad/rollout_002").mkdir()
    (tmp_path / "bad/rollout_002/actions.jsonl").write_text('{"token": "MV_UP"}\n')
    assert main(["units", str(tmp_path)]) == 0
    body = json.loads(capsys.readouterr().out)
    got = {e["id"]: (e["decision"], e["reason"]) for e in body["episodes"]}
    assert got == {
        "ok/rollout_000": ("kept", None),
        "ok/rollout_001": ("kept", None),
        "bad/rollout_000": ("excluded", "unit_contract"),
        "bad/rollout_001": ("excluded", "unit_contract"),
        "bad/rollout_002": ("excluded", "still_generating"),
    }
    for e in body["episodes"]:
        problems = check_dataset.check_episode(tmp_path / e["id"])
        assert (e["decision"] == "kept") == (problems == [])
        if problems:
            assert all(p.split(": ", 1)[1] in e["detail"] for p in problems)
    assert (
        body["stages"][0]["stage"] == "quality"
        and body["stages"][0]["provider"] == "unit_tokens"
    )
    assert main(["units", str(tmp_path / "ok"), str(tmp_path / "bad")]) == 1
    assert (
        main(["units", str(tmp_path / "ok"), "--against", str(tmp_path / "x.json")])
        == 1
    )
    capsys.readouterr()


def test_out_writes_the_decisions_to_a_file(tmp_path, capsys):
    fake_rollout(tmp_path / "ok/rollout_000", GOOD)
    out = tmp_path / "decisions.json"
    assert main(["units", str(tmp_path / "ok"), "--out", str(out)]) == 0
    assert capsys.readouterr().out == ""
    assert json.loads(out.read_text())["totals"] == {
        "episodes": 1,
        "kept": 1,
        "excluded": {},
    }


def test_an_episode_no_instance_can_be_compared_with_stops_the_step(tmp_path):
    held = tmp_path / "held.json"
    held.write_text(json.dumps([{"suite": "s", "layout": 3}, {"suite": "t"}]))

    def each(task):
        return pipeline.overlap_stage(held, lambda it: task)["each"]({"id": "a"})

    # One comparable instance is enough: the other names a field the episode does not record.
    assert each({"suite": "s"}) is None
    assert each({"suite": "t"})[0] == "eval_overlap"
    for task in ({"robot": "toy"}, {"suite": None}, {}):
        with pytest.raises(ValueError, match="can be compared with it"):
            each(task)


@pytest.mark.parametrize(
    "argv, message",
    [
        (["sessions", ".", "--limits", "l.json"], "sessions takes no --limits"),
        (["sessions", ".", "--joints", "states"], "sessions takes no --joints"),
        (
            ["trajectories", ".", "--robot", "libero", "--include-operator"],
            "trajectories takes no --include-operator",
        ),
        (["units", ".", "--include-failures"], "units takes no --include-failures"),
        (
            ["trajectories", ".", "--robot", "libero", "--max-reversal-frac", "0.5"],
            "--max-reversal-frac needs --joints",
        ),
        (["sessions", ".", "--score", "reward"], "--score needs"),
        (
            ["sessions", ".", "--score", "reward", "--min-score", "nan"],
            "--min-score is a finite number",
        ),
    ],
)
def test_an_option_that_would_do_nothing_is_refused(argv, message, capsys):
    assert main(argv) == 1
    assert message in capsys.readouterr().err


def test_a_verifiers_verdict_admits_and_excludes_nothing_and_simulator_checks_are_ground_truth():
    checked = {
        "finish_verified": True,
        "verifier_complete": False,
        "verifier_refusals": 2,
        "verifier_subgoals": {"checked": 3, "complete": 0, "refused": 3},
        "modules": ["loop/verifier", "mem/progress"],
    }
    assert rules.excluded(checked, {}, set()) is None
    # --verify-checks on the simulator's state needs --privileged, which marks the result.
    assert rules.excluded({**checked, "privileged": True}, {}, set()) == "privileged"
    verdict = {**checked, "modules": ["loop/verifier", "obs/success_query"]}
    assert rules.excluded(verdict, {}, set()) == "ground_truth"


def test_a_privileged_expert_s_episodes_need_a_word_and_others_change_nothing(
    tmp_path, capsys
):
    def expert(n, **mark):
        return record(
            tmp_path,
            "libero",
            ["libero_10", "task_03", f"seed_{n:03d}"],
            {"suite": "libero_10", "task_id": 3, "seed": n, **mark},
            6,
            True,
        )

    raw = str(tmp_path / "raw")
    argv = ["trajectories", "--robot", "libero", raw]
    expert(0)
    expert(1, planner="expert", expert="expert-0123456789abcdef", privileged=False)
    assert main(argv) == 0
    before = json.loads(capsys.readouterr().out)
    assert before["totals"]["kept"] == 2
    assert "expert_privileged" not in [s["provider"] for s in before["stages"]]
    expert(2, planner="expert", expert=None, privileged=True)
    assert main(argv) == 0
    body = json.loads(capsys.readouterr().out)
    assert [e["decision"] for e in body["episodes"]] == ["kept", "kept", "excluded"]
    assert body["totals"]["excluded"] == {"hygiene/privileged": 1}
    assert main([*argv, "--include-privileged"]) == 0
    body = json.loads(capsys.readouterr().out)
    assert body["totals"]["kept"] == 3
    # The record says that it was asked for.
    assert {
        "stage": "hygiene",
        "provider": "expert_privileged",
        "params": {"include": ["privileged"]},
    } in body["stages"]


def test_the_lerobot_export_says_who_planned_marked_episodes():
    assert planned_by([{"seed": 1}, {"planner": None}]) == {}
    marked = [
        {"planner": "expert", "expert": "expert-b", "privileged": True},
        {"planner": "expert", "expert": "expert-a", "privileged": False},
        {"planner": "expert", "expert": None, "privileged": False},
        {"seed": 4},
    ]
    assert planned_by(iter(marked)) == {
        "planners": {"expert": 3},
        "experts": ["expert-a", "expert-b"],
        "privileged_episodes": 1,
    }
