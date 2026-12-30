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

"""Raw episodes cut into subtasks by rules, and an annotations record as a LeRobot export's task language. The export
itself runs where lerobot is installed; here a stand-in keeps the frames it is given."""

from __future__ import annotations

import json
import sys
import types

import numpy as np
import pytest

from pi_embodied_services.annotate import __main__ as cli
from pi_embodied_services.annotate import segments as rules
from pi_embodied_services.annotate.labels import Labels
from pi_embodied_services.flywheel import cli as flywheel
from pi_embodied_services.flywheel import export
from pi_embodied_services.flywheel.episode import EpisodeWriter
from pi_embodied_services.flywheel.specs import ROBOTS, spec

GENESIS = spec(
    "genesis"
)  # state: tcp_x..tcp_qw.., gripper_width; action: dx, dy, dz, gripper


def arrays(command, width=None, speed=None, ids=None):
    """States and actions of a genesis-like episode: the gripper's command, the fingers after each step, and how far the
    tool moves in each."""
    n = len(command)
    speed = [1.0] * n if speed is None else speed
    states = np.zeros((n + 1, 8), np.float32)
    states[1:, 0] = np.cumsum(speed)
    if width is not None:
        states[:, 7] = [width[0], *width]
    actions = np.zeros((n, 4), np.float32)
    actions[:, 3] = command
    return {
        "states": states,
        "actions": actions,
        "primitive_id": np.asarray([-1] * n if ids is None else ids),
    }


def cut(data, names=(), s=GENESIS, min_length=1, pause=1000):
    return [
        (x["start"], x["end"], x["ended_by"], x["label"])
        for x in rules.segments(
            data, list(names), s, min_length=min_length, pause=pause
        )
    ]


def test_a_grasp_ends_once_the_fingers_settled_whatever_the_commands_sign():
    width = [0.08] * 10 + [0.06, 0.04, 0.04, 0.04] + [0.04] * 6 + [0.08] * 10
    for closed, opened in ((1, -1), (-1, 1), (0, 1)):
        command = [opened] * 10 + [closed] * 10 + [opened] * 10
        assert cut(arrays(command, width)) == [
            (0, 11, "gripper_closed", None),
            (12, 20, "gripper_opened", None),
            (21, 29, "end", None),
        ]


def test_without_fingers_in_the_state_the_side_is_not_known():
    s = {**GENESIS, "state_names": [*GENESIS["state_names"][:7], "wrist_load"]}
    data = arrays([1] * 10 + [-1] * 10)
    assert cut(data, s=s) == [
        (0, 10, "gripper_changed", None),
        (11, 19, "end", None),
    ]
    # Fingers that never move say as little.
    assert cut(arrays([1] * 10 + [-1] * 10, [0.05] * 20))[0][2] == "gripper_changed"


def test_a_flicker_of_the_command_is_no_grasp():
    assert cut(arrays([1] * 10 + [-1, -1] + [1] * 8, [0.08] * 20)) == [
        (0, 19, "end", None)
    ]
    assert len(cut(arrays([1] * 10 + [-1, -1, -1] + [1] * 7, [0.08] * 20))) == 3
    assert cut(arrays([1] * 20, [0.08] * 20)) == [(0, 19, "end", None)]


def test_a_command_that_only_rounds_otherwise_is_no_grasp():
    command = [0.0] * 10 + [1e-8] * 10 + [0.0] * 10
    assert cut(arrays(command, [0.04] * 30)) == [(0, 29, "end", None)]


def test_fingers_that_settle_late_are_followed_for_a_second_at_most():
    width = [0.08] * 10 + [0.08 - 0.0005 * i for i in range(1, 160)]
    data = arrays([1] * 10 + [-1] * 159, width)
    slow = {**GENESIS, "fps": 20}
    # Each step is under SETTLED of the range: settled at once.
    assert cut(data, s=slow)[0][1] == 10
    width = [1.0] * 10 + [1.0 - 0.03 * i for i in range(1, 34)]
    data = arrays([1] * 10 + [-1] * 33, width)
    assert cut(data, s=slow)[0][1] == 30


def test_primitives_and_pauses_cut_too_and_name_a_segment_that_ran_one():
    ids = [-1] * 5 + [0] * 10 + [1] * 15
    speed = [1.0] * 20 + [0.0] * 5 + [1.0] * 5
    data = arrays([1] * 30, [0.08] * 30, speed, ids)
    assert cut(data, ["reach", "lift"], pause=5) == [
        (0, 4, "call", None),
        (5, 14, "call", "reach"),
        (15, 22, "pause", "lift"),
        (23, 29, "end", "lift"),
    ]
    assert len(cut(data, ["reach", "lift"], pause=6)) == 3
    # An id without a name is no label; an episode that stands still at an end is not cut there.
    assert cut(data, [], pause=5)[1][3] is None
    rest = arrays([1] * 20, [0.08] * 20, [0.0] * 6 + [1.0] * 8 + [0.0] * 6)
    assert cut(rest, pause=3) == [(0, 19, "end", None)]
    assert cut(arrays([1] * 9, [0.08] * 9, [0.0] * 9), pause=2) == [(0, 8, "end", None)]


def test_close_ends_are_one_and_the_grippers_stays():
    ids = [0] * 9 + [1] * 21
    width = [0.08] * 10 + [0.04] * 20
    data = arrays([1] * 10 + [-1] * 20, width, ids=ids)
    assert [x[1] for x in cut(data, ["a", "b"])] == [8, 10, 29]
    assert cut(data, ["a", "b"], min_length=5) == [
        (0, 10, "gripper_closed", None),
        (11, 29, "end", "b"),
    ]
    assert rules.merge([(3, "call"), (26, "call"), (15, "pause")], 30, 5) == [
        (15, "pause")
    ]
    assert rules.merge([(4, "call"), (24, "call")], 30, 5) == [
        (4, "call"),
        (24, "call"),
    ]


def test_every_segmentation_covers_the_episode():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(1, 60))
        data = arrays(
            rng.choice([-1, 1], n),
            rng.random(n),
            rng.choice([0.0, 1.0], n),
            np.sort(rng.integers(0, 4, n)),
        )
        least = int(rng.integers(1, 8))
        got = cut(data, ["a", "b", "c", "d"], min_length=least, pause=2)
        assert [s for a, b, *_ in got for s in range(a, b + 1)] == list(range(n))
        assert len(got) == 1 or min(b - a + 1 for a, b, *_ in got) >= least
    assert (
        rules.segments(
            arrays([]) | {"states": np.zeros((1, 8)), "actions": np.zeros((0, 4))},
            [],
            GENESIS,
            min_length=1,
            pause=1,
        )
        == []
    )


def test_every_robots_grippers_are_found_with_their_fingers():
    found = {r: [(a, len(f)) for a, _, f in rules.grippers(spec(r))] for r in ROBOTS}
    assert found == {
        "libero": [("", 2)],
        "robocasa": [("", 2)],
        "robotwin": [("left_", 1), ("right_", 1)],
        "metaworld": [("", 1)],
        "genesis": [("", 1)],
        "robosuite": [("robot0_", 2)],
        "maniskill": [("", 1)],
        # Its motors' names do not say which one is the gripper.
        "robodojo": [],
    }
    assert len(rules.grippers(spec("robosuite", "two_arm"))) == 2
    names = spec("robocasa")["state_names"]
    assert [names[j] for j in rules.position_columns(spec("robocasa"))] == [
        "eef_rel_x",
        "eef_rel_y",
        "eef_rel_z",
    ]
    assert len(rules.position_columns(spec("robodojo"))) == 14


def test_the_steps_shown_are_the_keyframes_then_evenly_spaced():
    assert rules.picture_steps([0, 9], 10, 5) == [0, 2, 5, 7, 9]
    assert rules.picture_steps([0, 3, 9], 10, 3) == [0, 3, 9]
    assert rules.picture_steps([0, 2, 4, 6, 8], 10, 3) == [0, 4, 8]
    assert rules.picture_steps([0, 1], 2, 9) == [0, 1]
    assert rules.spaced(5, 1) == [4]
    assert rules.keyframes([]) == []
    assert rules.keyframes([{"end": 0, "ended_by": "end"}]) == [{"at": 0, "why": "end"}]


def write(root, steps=40, solved=True, name="genesis"):
    """A genesis episode of ``steps`` steps that closes its gripper half way; images filled with their step."""
    s = spec(name)

    def obs(i):
        state = np.zeros(8, np.float32)
        state[0], state[7] = i, 0.08 if i <= steps // 2 else 0.04
        return {
            "agentview_images": np.full((6, 8, 3), i, np.uint8),
            "wrist_images": np.full((6, 8, 3), 100 + i, np.uint8),
            "states": state,
        }

    writer = EpisodeWriter(
        root / "raw" / name / "cube_pick",
        metadata={"task": "cube_pick", "task_language": "pick the cube", "robot": name},
        spec=s,
        initial_observation=obs(0),
    )
    for i in range(steps):
        action = np.array([1, 0, 0, 1 if i < steps // 2 else -1], np.float32)
        writer.add_transition(action, obs(i + 1), 0.0, solved and i == steps - 1, False)
    return writer.finalize()


def run(capsys, *args):
    code = cli.main([*map(str, args), "--robot", "genesis"])
    got = capsys.readouterr()
    return code, json.loads(got.out) if code == 0 else got.err


def test_the_command_reads_episodes_and_writes_nothing_into_them(tmp_path, capsys):
    good, bad, empty = (
        write(tmp_path),
        write(tmp_path, solved=False),
        write(tmp_path, steps=0, solved=False),
    )
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    code, out = run(capsys, tmp_path / "raw", good, "--min-length", 2)
    assert code == 0
    assert [e["id"] for e in out["episodes"]] == [good.name]
    assert {s["id"]: s["why"] for s in out["skipped"]} == {
        bad.name: "not successful",
        empty.name: "not successful",
    }
    e = out["episodes"][0]
    assert (e["unit"], e["first"], e["last"], e["instruction"], e["success"]) == (
        "step",
        0,
        39,
        "pick the cube",
        True,
    )
    assert [(s["start"], s["end"], s["ended_by"]) for s in e["segments"]] == [
        (0, 20, "gripper_closed"),
        (21, 39, "end"),
    ]
    assert [k["at"] for k in e["keyframes"]] == [0, 20, 39]
    assert "frames" not in e
    assert out["params"] == {
        "robot": "genesis",
        "space": None,
        "min_length": 2,
        "pause": 25,
        "include_failures": False,
    }
    code, out = run(capsys, tmp_path, "--include-failures")
    assert {x["why"] for x in out["skipped"]} == {"no step"}
    assert sorted(x["success"] for x in out["episodes"]) == [False, True]
    assert out["params"]["min_length"] == 50
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


def test_the_pictures_are_the_views_after_each_step(tmp_path, capsys):
    image = pytest.importorskip("PIL.Image")
    ep = write(tmp_path)
    frames = tmp_path / "frames"
    code, out = run(
        capsys, ep, "--frames", frames, "--max-frames", 6, "--min-length", 2
    )
    assert code == 0
    shown = out["episodes"][0]["frames"]
    assert [(f["at"], f["camera"]) for f in shown] == [
        (s, c) for s in (0, 20, 39) for c in ("front", "wrist")
    ]
    assert np.asarray(image.open(shown[2]["file"]))[0, 0, 0] == 21
    trace = out["episodes"][0]["trace"]
    assert len(trace) == 40
    assert (
        trace[20]["text"]
        == "tcp_x 21.000, tcp_y 0.000, tcp_z 0.000, gripper_width 0.040"
    )
    code, err = run(capsys, ep, "--frames", ep / "frames")
    assert code == 1 and "must not lie inside an episode" in err


def test_what_is_no_episode_is_refused(tmp_path, capsys):
    ep = write(tmp_path)
    assert run(capsys, tmp_path / "none")[0] == 1
    meta = json.loads((ep / "episode.json").read_text())
    for name in ("../../x", ".", "", 3):
        (ep / "episode.json").write_text(json.dumps({**meta, "episode_id": name}))
        code, err = run(capsys, ep)
        assert code == 1 and "is no episode id" in err
    (ep / "episode.json").write_text(json.dumps(meta))
    copy = tmp_path / "again" / ep.name
    copy.mkdir(parents=True)
    for f in ep.iterdir():
        (copy / f.name).write_bytes(f.read_bytes())
    code, err = run(capsys, ep, copy)
    assert code == 1 and "a second episode" in err
    with pytest.raises(SystemExit):
        cli.main([str(ep), "--robot", "genesis", "--min-length", "0"])
    capsys.readouterr()


@pytest.fixture
def lerobot(monkeypatch):
    """What export_lerobot needs of lerobot, keeping the frames."""
    kept = []

    class Dataset:
        def __init__(self, repo_id, root):
            pass

        def __len__(self):
            return len(kept)

        @classmethod
        def create(cls, root, **_):
            (root / "meta").mkdir(parents=True)
            return cls("", root)

        def add_frame(self, frame):
            kept.append(frame)

        def save_episode(self):
            pass

        def finalize(self):
            pass

    module = types.ModuleType("lerobot.datasets.lerobot_dataset")
    module.CODEBASE_VERSION, module.LeRobotDataset = "v3.0", Dataset
    for name in ("lerobot", "lerobot.datasets"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "lerobot.datasets.lerobot_dataset", module)
    return kept


def record(tmp_path, episodes, **over):
    file = tmp_path / "annotations.json"
    body = {
        "kind": "annotations",
        "id": "annotations-1",
        "body": {"episodes": episodes},
    }
    file.write_text(json.dumps({**body, **over}))
    return file


def annotated(tmp_path, capsys):
    e = run(capsys, tmp_path / "raw", "--min-length", 2)[1]["episodes"][0]
    e["segments"][0]["label"] = "grasp the cube"
    return {**e, "instructions": ["get the cube", "take the cube"]}


def exported(tmp_path, capsys, *args):
    code = flywheel.main(
        [
            *("export-lerobot", "--robot", "genesis", "--select", "cube_pick"),
            *("--data-root", str(tmp_path), *map(str, args)),
        ]
    )
    assert code == 0
    return json.loads(capsys.readouterr().out)


def test_an_exports_frames_take_the_label_of_their_subtask(tmp_path, capsys, lerobot):
    write(tmp_path)
    file = record(tmp_path, [annotated(tmp_path, capsys)])
    out = exported(tmp_path, capsys, "--annotations", file, "--dataset-id", "a")
    tasks = [f["task"] for f in lerobot]
    # A segment without a label keeps the episode's instruction.
    assert tasks == ["grasp the cube"] * 21 + ["pick the cube"] * 19
    assert out["tasks"] == ["grasp the cube", "pick the cube"]
    assert out["annotations"]["id"] == "annotations-1"
    assert out["annotations"]["use"] == "subtask"
    lerobot.clear()
    out = exported(tmp_path, capsys, "--dataset-id", "b")
    assert {f["task"] for f in lerobot} == {"pick the cube"}
    assert "annotations" not in out


def test_an_exports_episodes_take_the_wordings_in_turn(tmp_path, capsys, lerobot):
    paths = [write(tmp_path), write(tmp_path), write(tmp_path)]
    one = annotated(tmp_path, capsys)
    every = [
        {
            **one,
            "id": p.name,
            "source": {"sha256": cli.digest(p / "transitions.npz")},
        }
        for p in paths
    ]
    file = record(tmp_path, every)
    exported(tmp_path, capsys, "--annotations", file, "--annotation-use", "rewrite")
    assert [lerobot[i]["task"] for i in (0, 39, 40, 80)] == [
        "get the cube",
        "get the cube",
        "take the cube",
        "get the cube",
    ]
    with pytest.raises(SystemExit):
        exported(tmp_path, capsys, "--annotation-use", "rewrite")


def test_an_annotation_that_does_not_fit_stops_the_export_before_it_writes(
    tmp_path, capsys, lerobot
):
    ep = write(tmp_path)
    good = annotated(tmp_path, capsys)
    segments = good["segments"]

    def refused(why, episodes, use="subtask", **over):
        file = record(tmp_path, episodes, **over)
        with pytest.raises(ValueError, match=why):
            export.export_lerobot(
                [ep],
                spec=GENESIS,
                repo_id_prefix="x",
                output_root=tmp_path / "out",
                labels=Labels(file, use),
            )

    refused("holds no annotation", [])
    refused("holds no annotation", [{**good, "unit": "call"}])
    refused("other transitions", [{**good, "source": {"sha256": "0"}}])
    refused("cover 21 of 40", [{**good, "segments": segments[:1]}])
    refused("gap or overlap at step 0", [{**good, "segments": segments[1:]}])
    overlap = [segments[0], {**segments[1], "start": 20}]
    refused("gap or overlap at step 21", [{**good, "segments": overlap}])
    back = [{**segments[0], "end": -1}, segments[1]]
    refused("gap or overlap at step 0", [{**good, "segments": back}])
    refused("no rewritten instruction", [{**good, "instructions": []}], "rewrite")
    refused("is no annotations record", [good], kind="diagnosis")
    refused("used as subtask or rewrite", [good], "caption")
    assert not (tmp_path / "out").exists()
