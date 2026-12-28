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
"""The RUA Leaderboard export of recorded LIBERO episodes."""

from __future__ import annotations

import json

import numpy as np
import pytest

from pi_embodied_services.oxs import leaderboard


def cell(
    records,
    name,
    steps,
    solved_at=None,
    turns=((0, None),),
    episodes=1,
    text="pick the bowl",
):
    """A recorded cell: ``steps`` control steps, the task's check true from ``solved_at`` on, calls by first step."""
    folder = records / name
    folder.mkdir(parents=True)
    (folder / "server.json").write_text(json.dumps({"language": text}))
    for e in range(episodes):
        ep = folder / f"episode_{e:06d}"
        ep.mkdir()
        state = np.arange(steps + 1, dtype=np.float64)[:, None] * [0.05, 1.0, 2.0] + e
        np.savez(
            ep / "steps.npz",
            state=state,
            success=[
                solved_at is not None and t + 1 >= solved_at for t in range(steps)
            ],
            actions=np.zeros((steps, 7)),
        )
        np.savez(
            ep / "init.npz",
            **{"model.body_pos": np.ones((4, 3))},
            **{"model.body_quat": np.tile([1.0, 0, 0, 0], (4, 1))},
        )
        ends = [s for s, _ in turns][1:] + [steps]
        called = [
            {
                "name": "env.move_to",
                "arguments": json.dumps(a or {"xyz": [i, 0, 0]}),
                "start": s,
                "end": end,
            }
            for i, ((s, a), end) in enumerate(zip(turns, ends))
        ]
        meta = {
            "steps": steps,
            "turns": called,
            "versions": {"mujoco": "3.2.3", "robosuite": "1.4.0"},
        }
        (ep / "meta.json").write_text(json.dumps(meta))
    return folder


def read(out):
    rows = [
        json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()
    ]
    return {r["sample"]: r for r in rows}


def test_a_cell_is_the_sample_of_its_suite_task_and_init_state():
    assert leaderboard.sample_of("libero_spatial_t0_s7") == (
        "spatial-00-07",
        "libero_spatial",
    )
    assert leaderboard.sample_of("libero_10_t9_s57") == ("long-09-07", "libero_10")
    for other in (
        "libero_90_t0_s0",
        "libero_goal_t10_s0",
        "libero_goal_swap_t0_s0",
        "metaworld_t0_s0",
    ):
        assert leaderboard.sample_of(other) is None
    assert (
        len(leaderboard.samples()) == 2000 and len(set(leaderboard.samples())) == 2000
    )


def test_the_files_say_what_the_record_says(tmp_path):
    records, out = tmp_path / "records", tmp_path / "out"
    cell(
        records,
        "libero_goal_t5_s31",
        steps=6,
        solved_at=5,
        turns=((0, None), (2, None)),
    )
    cell(records, "libero_spatial_t0_s7", steps=4)
    answer = leaderboard.export(records, out)
    assert (
        answer["samples"] == 2
        and answer["successes"] == 1
        and answer["missing"] == 1998
    )
    rows = read(out)
    assert list(rows) == ["spatial-00-07", "goal-05-31"]  # in the leaderboard's order
    assert rows["goal-05-31"] == {
        "sample": "goal-05-31",
        "success": True,
        "steps": 6,
        "turns": 2,
        "end_reason": "success",
    }
    assert (
        rows["spatial-00-07"]["success"] is False
        and rows["spatial-00-07"]["end_reason"] == "ended"
    )
    with np.load(out / "states" / "goal-05-31.npz") as f:
        assert f["states"].shape == (7, 3) and f["states"].dtype == np.float64
        assert (np.diff(f["states"][:, 0]) > 0).all()
        assert f["body_pos"].shape == (4, 3) and f["body_quat"].shape == (4, 4)
    made = json.loads((out / "traces" / "goal-05-31.json").read_text())
    assert made["sample"] == "goal-05-31" and made["instruction"] == "pick the bowl"
    assert [t["calls"][0]["steps"] for t in made["turns"]] == [[0, 2], [2, 6]]
    assert made["turns"][0]["calls"][0]["name"] == "move_to"
    assert all(t["input"] == [] and t["output"] == "" for t in made["turns"])
    assert answer["without_session"] == 2


def test_a_rollout_is_cut_at_its_suites_step_limit(tmp_path):
    records, out = tmp_path / "records", tmp_path / "out"
    # libero_spatial allows 220 steps: one solved at 221 has failed, one solved at 220 has not.
    cell(
        records,
        "libero_spatial_t1_s0",
        steps=230,
        solved_at=221,
        turns=((0, None), (219, None), (225, None)),
    )
    cell(records, "libero_spatial_t1_s1", steps=230, solved_at=220)
    cell(
        records, "libero_spatial_t1_s2", steps=220
    )  # ran its 220 steps unsolved: the limit ended it
    leaderboard.export(records, out)
    rows = read(out)
    assert rows["spatial-01-00"] == {
        "sample": "spatial-01-00",
        "success": False,
        "steps": 220,
        "turns": 2,
        "end_reason": "step_limit",
    }
    assert (
        rows["spatial-01-01"]["success"] is True
        and rows["spatial-01-01"]["steps"] == 220
    )
    assert (
        rows["spatial-01-02"]["end_reason"] == "step_limit"
        and rows["spatial-01-02"]["steps"] == 220
    )
    with np.load(out / "states" / "spatial-01-00.npz") as f:
        assert len(f["states"]) == 221
    made = json.loads((out / "traces" / "spatial-01-00.json").read_text())
    assert [t["calls"][0]["steps"] for t in made["turns"]] == [[0, 219], [219, 220]]


def test_one_rollout_counts_per_sample(tmp_path):
    records, out = tmp_path / "records", tmp_path / "out"
    cell(records, "libero_object_t0_s7", steps=3, solved_at=None, episodes=2)
    cell(
        records, "libero_object_t0_s7_2", steps=3, solved_at=1
    )  # run again, solved: not taken
    cell(records, "libero_90_t0_s0", steps=3)
    (records / "libero_object_t0_s8").mkdir()  # never started
    answer = leaderboard.export(records, out)
    assert read(out)["object-00-07"]["success"] is False and answer["samples"] == 1
    with np.load(out / "states" / "object-00-07.npz") as f:
        assert f["states"][0, 1] == 0  # the first episode's, whose states start at 0
    assert answer["skipped"] == [
        "libero_90_t0_s0: not a cell of the leaderboard's four suites",
        "libero_object_t0_s7: only its first episode counts",
        "libero_object_t0_s7_2: the cell was run again, and only its first run counts",
        "libero_object_t0_s8: no recorded episode",
    ]
    # Seeds 7 and 57 start from the same init state.
    cell(records, "libero_object_t0_s57", steps=3)
    with pytest.raises(
        ValueError,
        match="libero_object_t0_s7 and libero_object_t0_s57 are both object-00-07",
    ):
        leaderboard.export(records, tmp_path / "again")


def test_a_record_that_was_cut_off_or_runs_backwards_is_refused(tmp_path):
    records = tmp_path / "records"
    folder = cell(records, "libero_goal_t0_s0", steps=4)
    meta = json.loads((folder / "episode_000000" / "meta.json").read_text())
    (folder / "episode_000000" / "meta.json").write_text(
        json.dumps({**meta, "steps": 3})
    )
    with pytest.raises(ValueError, match="cut off"):
        leaderboard.export(records, tmp_path / "out")
    (folder / "episode_000000" / "meta.json").write_text(json.dumps(meta))
    with np.load(folder / "episode_000000" / "steps.npz") as f:
        arrays = {k: f[k] for k in f.files}
    arrays["state"][2, 0] = arrays["state"][1, 0]
    np.savez(folder / "episode_000000" / "steps.npz", **arrays)
    with pytest.raises(ValueError, match="time does not increase"):
        leaderboard.export(records, tmp_path / "out")


def message(role, *parts, usage=None):
    body = {"role": role, "content": list(parts)}
    return {
        "type": "message",
        "message": {**body, **({"usage": usage} if usage else {})},
    }


def test_a_session_gives_the_trace_what_the_model_read_and_wrote(tmp_path):
    records, out = tmp_path / "records", tmp_path / "out"
    folder = cell(
        records,
        "libero_goal_t5_s31",
        steps=6,
        turns=((0, {"xyz": [1, 2, 3], "tol": 0.01}), (2, {})),
    )
    text = lambda t: {"type": "text", "text": t}  # noqa: E731
    call = lambda name, **a: {"type": "toolCall", "name": name, "arguments": a}  # noqa: E731
    events = [
        {"type": "session", "id": "s"},
        message("user", text("Solve the task."), {"type": "image", "data": "..."}),
        message(
            "assistant",
            {"type": "thinking", "thinking": "the bowl first"},
            text("I move."),
            call("move_to", xyz=[9, 9, 9]),  # refused: took no step
            call("move_to", xyz=[1, 2, 3]),
            usage={"output": 40},
        ),
        message("toolResult", text("reached")),
        message("assistant", text("Done."), call("move_to"), usage={"output": 2}),
    ]
    (folder / "session.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    answer = leaderboard.export(records, out)
    assert answer["without_session"] == 0
    assert (
        read(out)["goal-05-31"]["turns"] == 2
        and read(out)["goal-05-31"]["output_tokens"] == 42
    )
    first, second = json.loads((out / "traces" / "goal-05-31.json").read_text())[
        "turns"
    ]
    assert first["input"] == [
        {
            "type": "text",
            "text": "Solve the task.",
            "role": "user",
            "images_left_out": 1,
        }
    ]
    assert first["output"] == "I move." and first["reasoning"] == "the bowl first"
    assert first["calls"] == [
        {"name": "move_to", "args": {"xyz": [9, 9, 9]}},
        {"name": "move_to", "args": {"xyz": [1, 2, 3]}, "steps": [0, 2]},
    ]
    assert second["input"] == [
        {"type": "text", "text": "reached", "role": "toolResult"}
    ]
    assert (
        second["calls"] == [{"name": "move_to", "args": {}, "steps": [2, 6]}]
        and "reasoning" not in second
    )


def test_the_submission_holds_what_was_given_and_names_what_is_lacking(tmp_path):
    records = tmp_path / "records"
    cell(records, "libero_goal_t0_s0", steps=2)
    answer = leaderboard.export(records, tmp_path / "bare")
    assert answer["submission_lacks"] == [
        "agent.name",
        "agent.params",
        "agent.interface",
        "protocol.sampling",
        "protocol.trained_on_eval_init_states",
        "software.libero",
    ]
    given = {
        "agent": {"name": "A", "params": "4B", "interface": "mcp"},
        "protocol": {
            "sampling": {"temperature": 0},
            "trained_on_eval_init_states": False,
        },
        "software": {"libero": "0.1.0", "mujoco": "0"},
        "evaluation": {"hours": 2},
    }
    answer = leaderboard.export(records, tmp_path / "full", given)
    assert answer["submission_lacks"] == []
    made = json.loads((tmp_path / "full" / "submission.json").read_text())
    assert (
        made["benchmark"] == "libero"
        and made["agent"] == given["agent"]
        and made["evaluation"] == {"hours": 2}
    )
    # The default limits and the versions recorded are written, whatever versions were given.
    assert made["protocol"]["max_steps"] == {
        "spatial": 220,
        "object": 280,
        "goal": 300,
        "long": 520,
    }
    assert made["software"] == {
        "libero": "0.1.0",
        "mujoco": "3.2.3",
        "robosuite": "1.4.0",
    }
    cell(records, "libero_goal_t0_s1", steps=2)
    meta = records / "libero_goal_t0_s1" / "episode_000000" / "meta.json"
    meta.write_text(
        json.dumps(
            {
                **json.loads(meta.read_text()),
                "versions": {"mujoco": "3.3", "robosuite": "1.4.0"},
            }
        )
    )
    with pytest.raises(ValueError, match="more than one mujoco: 3.2.3, 3.3"):
        leaderboard.export(records, tmp_path / "mixed")


def test_the_submissions_own_step_limits_are_the_ones_applied(tmp_path):
    records = tmp_path / "records"
    cell(records, "libero_object_t0_s7", steps=285, solved_at=285)
    assert (
        leaderboard.export(records, tmp_path / "default")["successes"] == 0
    )  # 280 by default
    limits = {"spatial": 220, "object": 300, "goal": 300, "long": 520}
    answer = leaderboard.export(
        records, tmp_path / "longer", {"protocol": {"max_steps": limits}}
    )
    assert (
        answer["successes"] == 1
        and read(tmp_path / "longer")["object-00-07"]["steps"] == 285
    )
    made = json.loads((tmp_path / "longer" / "submission.json").read_text())
    assert made["protocol"]["max_steps"] == limits
    for bad in (
        {"object": 300},
        {**limits, "long": 0},
        {**limits, "long": 5.5},
        {**limits, "extra": 1},
    ):
        with pytest.raises(ValueError, match="protocol.max_steps needs a whole number"):
            leaderboard.export(
                records, tmp_path / "bad", {"protocol": {"max_steps": bad}}
            )
