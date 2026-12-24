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

"""LIBERO's demonstrations as a demos file (robots/libero/demo_file.py), over a stand-in demonstration: the test
machines have neither LIBERO nor h5py."""

from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from scipy.spatial.transform import Rotation

from pi_embodied_services.robots.libero import demo_file as df

DOWN = Rotation.from_euler("x", np.pi)


def path(*corners, step=0.01):
    """A hand's path through the corners, one centimetre a step."""
    out = [np.array(corners[0], dtype=float)]
    for a, b in zip(corners, corners[1:]):
        a, b = np.array(a, dtype=float), np.array(b, dtype=float)
        n = max(1, round(float(np.linalg.norm(b - a)) / step))
        out += [a + (b - a) * i / n for i in range(1, n + 1)]
    return np.array(out)


def still(n):
    return np.repeat(DOWN.as_matrix()[None], n, axis=0)


#: Down to an object in two legs, up and across to the place, down on it, and off: 20, 20, 15 and 10 cm, 5 cm.
CORNERS = [
    (0, 0, 1.2),
    (0.2, 0, 1.2),
    (0.2, 0, 1.0),
    (0.2, 0.15, 1.0),
    (0.2, 0.15, 0.9),
]


def demonstration():
    """Closing begins 5 cm above the object and the hand is down 5 steps later; opening is in place."""
    hand = path(*CORNERS)
    hand = np.concatenate(
        [
            hand[:41],
            np.repeat(hand[40:41], 6, 0),
            hand[41:],
            np.repeat(hand[-1:], 12, 0),
        ]
    )
    grip = np.full(len(hand), -1.0)
    grip[36:-12] = 1.0
    n = len(hand)
    rows = np.arange(4, dtype=np.uint8)[None, :, None, None]
    return {
        "actions": np.concatenate([np.zeros((n, 6)), grip[:, None]], 1),
        "dones": np.array([0] * (n - 1) + [1]),
        "obs/ee_pos": hand,
        "obs/ee_ori": np.repeat(DOWN.as_rotvec()[None], n, 0),
        "obs/agentview_rgb": np.broadcast_to(rows, (n, 4, 5, 3)).copy(),
        "obs/eye_in_hand_rgb": np.broadcast_to(rows + 100, (n, 4, 5, 3)).copy(),
    }


def test_a_path_is_written_as_the_robots_calls_and_the_fingers_close_where_the_hand_ends_up():
    d = demonstration()
    calls = df.calls_of(d["obs/ee_pos"], still(len(d["dones"])), d["actions"][:, 6])
    assert [(name, args) for name, args, _ in calls] == [
        ("move_to", {"xyz": [0.2, 0.0, 1.2], "gripper": -1}),
        # Closing began at 1.04 m; the hand was at 1.0 m when the fingers had closed.
        ("move_to", {"xyz": [0.2, 0.0, 1.0], "gripper": -1}),
        ("set_gripper", {"gripper": 1, "steps": 10}),
        ("move_to", {"xyz": [0.2, 0.15, 1.0], "gripper": 1}),
        ("move_to", {"xyz": [0.2, 0.15, 0.9], "gripper": 1}),
        ("release", {}),
    ]
    # The step each is done at: what the pictures are taken at.
    assert [step for *_, step in calls] == [20, 45, 45, 61, 71, 81]


def test_what_the_hand_does_while_the_fingers_close_is_written_once():
    hand = path(
        (0, 0, 1), (0.1, 0, 1), (0.1, 0.05, 1), (0.1, 0.01, 1), (0.1, 0.01, 1.2)
    )
    grip = -np.ones(len(hand))
    grip[10:] = 1
    calls = df.calls_of(hand, still(len(hand)), grip)
    assert [args.get("xyz", name) for name, args, _ in calls] == [
        [0.1, 0.0, 1.0],
        [0.1, 0.05, 1.0],
        [0.1, 0.01, 1.0],
        "set_gripper",
        [0.1, 0.01, 1.2],
    ]


def test_a_path_keeps_the_corners_a_line_would_cut_and_drops_the_rest():
    bent = path((0, 0, 1), (0.1, 0, 1), (0.1, 0.1, 1))
    assert df._corners(bent, df.CORNER) == [0, 10, 20]
    wobble = path((0, 0, 1), (0.2, 0, 1))
    wobble[:, 1] += 0.005 * np.sin(np.arange(len(wobble)))
    assert df._corners(wobble, df.CORNER) == [0, 20]
    assert df._corners(bent[:1], df.CORNER) == [0]
    # A hand that did not move makes no call, nor does one that comes back to where it was told to be.
    assert df.calls_of(np.zeros((5, 3)), still(5), -np.ones(5)) == []


def test_a_leg_longer_than_move_to_takes_is_split_and_turns_and_tilts_are_written():
    hand = path((0, 0, 1.2), (0.6, 0, 1.2))
    calls = df.calls_of(hand, still(len(hand)), -np.ones(len(hand)))
    assert [a["xyz"] for _, a, _ in calls] == [
        [0.2, 0, 1.2],
        [0.4, 0, 1.2],
        [0.6, 0, 1.2],
    ]
    n = len(hand)
    turned = (
        Rotation.from_euler("z", np.linspace(0, 1.0, n)[:, None]) * DOWN
    ).as_matrix()
    calls = df.calls_of(hand, turned, -np.ones(n))
    assert [(c, a.get("target_yaw")) for c, a, _ in calls] == [
        ("move_to", None),
        ("move_to", None),
        ("move_to", 1.0),
    ]
    tilted = (
        Rotation.from_euler("x", np.linspace(0, 0.5, n)[:, None]) * DOWN
    ).as_matrix()
    name, args, _ = df.calls_of(hand, tilted, -np.ones(n))[-1]
    assert name == "move_pose" and args["target_pitch"] == pytest.approx(0.5, abs=0.01)
    # The drift of a hand held by a person is neither.
    drift = (Rotation.from_euler("zx", [[0.2, 0.2]] * n) * DOWN).as_matrix()
    drift[0] = DOWN.as_matrix()
    assert {c for c, *_ in df.calls_of(hand, drift, -np.ones(n))} == {"move_to"}


def test_a_slip_of_the_gripper_is_no_grasp():
    closed = np.array([0] * 5 + [1] * 2 + [0] * 5 + [1] * 6, dtype=bool)
    assert df._grips(closed) == [(0, 11, False), (12, 17, True)]


class File(dict):
    def __init__(self, demos, language):
        super().__init__(demos)
        info = {"language_instruction": f'"{language}"'}
        self.attrs = {"problem_info": json.dumps(info)}


@pytest.fixture
def libero(tmp_path, monkeypatch):
    """A stand-in LIBERO of one suite with two tasks, and the file of its second."""
    demos = {
        "demo_0": demonstration(),
        "demo_1": demonstration(),
        "demo_2": demonstration(),
    }
    demos["demo_2"]["dones"][:] = 0

    class H5:
        def __init__(self, path, mode):
            assert mode == "r"

        def __enter__(self):
            return {"data": File(demos, "put it there")}

        def __exit__(self, *_):
            pass

    suite = lambda: SimpleNamespace(  # noqa: E731
        tasks=[SimpleNamespace(name="open_it"), SimpleNamespace(name="put_it_there")]
    )
    inner = ModuleType("libero.libero")
    inner.benchmark = SimpleNamespace(get_benchmark_dict=lambda: {"libero_goal": suite})
    monkeypatch.setitem(sys.modules, "h5py", SimpleNamespace(File=H5))
    monkeypatch.setitem(sys.modules, "libero", ModuleType("libero"))
    monkeypatch.setitem(sys.modules, "libero.libero", inner)
    file = tmp_path / "put_it_there_demo.hdf5"
    file.write_bytes(b"stand-in")
    return file


def test_a_demos_file_names_its_source_its_task_and_its_pictures(
    libero, tmp_path, capsys
):
    out = tmp_path / "new" / "demos.json"
    args = ["--suite", "libero_goal", "--out", str(out), str(libero)]
    assert df.main(["--demos", "1,0,1", "--frames", "3", *args]) == 0
    assert capsys.readouterr().out == f"{out}: 2 examples, 12 pictures\n"
    made = json.loads(out.read_text())
    digest = hashlib.sha256(b"stand-in").hexdigest()
    assert made["source"].endswith(f": put_it_there_demo.hdf5 (sha256 {digest})")
    first, second = made["examples"]
    assert [first["id"], second["id"]] == [
        "libero_goal-1-demo_1",
        "libero_goal-1-demo_0",
    ]
    assert first["task"] == {"suite": "libero_goal", "task": "1"}
    lines = first["text"].split("\n")
    assert lines[0].startswith(
        '"put it there", done by a person who drove this arm by hand in 84 small'
    )
    assert "they made none" in lines[0]
    assert (
        lines[1] == '1. move_to {"xyz":[0.2,0.0,1.2],"gripper":-1}'
        and lines[-1] == "6. release {}"
    )
    # Both views after the first, a middle and the last call, upright, each by its digest.
    captions = [f["caption"] for f in first["frames"]]
    assert captions[::2] == [
        "after call 1 (move_to), agentview",
        "after call 3 (set_gripper), agentview",
        "after call 6 (release), agentview",
    ]
    assert captions[1] == "after call 1 (move_to), wrist"
    for f in first["frames"]:
        png = (out.parent / f["file"]).read_bytes()
        assert hashlib.sha256(png).hexdigest() == f["sha256"]
        top = np.asarray(Image.open(io.BytesIO(png)))[0, 0, 0]
        assert top == (103 if f["caption"].endswith("wrist") else 3)
    assert len({f["file"] for e in made["examples"] for f in e["frames"]}) == 12
    # A file runs name by its digest is not written over, nor is its folder.
    assert df.main(args) == 1 and "demos.json exists" in capsys.readouterr().err
    out.unlink()
    assert df.main(["--frames", "1", *args]) == 1
    assert "demos-frames exists" in capsys.readouterr().err
    # Without pictures an example has no frames field.
    assert df.main(args) == 0
    assert "frames" not in json.loads(out.read_text())["examples"][0]


@pytest.mark.parametrize(
    "args, why",
    [
        (
            ["--suite", "libero_goal", "--demos", "2"],
            "libero_goal-1-demo_2 was not solved",
        ),
        (["--suite", "libero_goal", "--demos", "9"], "has no demo_9; it holds 3"),
        (
            ["--suite", "libero_moon"],
            "LIBERO has no suite libero_moon; it has libero_goal",
        ),
        (
            ["--suite", "libero_goal", "--frames", "21"],
            "42 pictures an example; a prompt shows at most 40",
        ),
    ],
)
def test_what_is_no_example_is_refused_and_nothing_is_written(
    libero, tmp_path, capsys, args, why
):
    out = tmp_path / "demos.json"
    assert df.main([*args, "--out", str(out), str(libero)]) == 1
    assert why in capsys.readouterr().err
    assert not out.exists() and not (tmp_path / "demos-frames").exists()


def test_a_file_of_another_suites_task_is_refused(libero):
    with pytest.raises(ValueError, match="libero_goal has no task pour_it"):
        df.task_number("libero_goal", Path("pour_it_demo.hdf5"))


@pytest.mark.parametrize(
    "args", [["--demos", "a"], ["--demos", "1,"], ["--frames", "-1"]]
)
def test_numbers_that_are_none_are_refused(args):
    with pytest.raises(SystemExit):
        df.main([*args, "--suite", "s", "--out", "o", "f"])
