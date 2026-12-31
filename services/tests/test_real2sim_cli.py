"""The command that runs the stages of ``infra/real2sim``, as far as it goes without a simulator (``test_real2sim_run.py`` has the rest).
Stand-ins that go by colour take the place of SAM 3 and SAM 3D Objects."""

from __future__ import annotations

import json

import numpy as np
import pytest
import real2sim_recording as made

from pi_embodied_services.scenes import gen
from pi_embodied_services.scenes.real2sim import cli, kept, render, rigid

#: Every stage is run for what it is, and a slow machine takes minutes over them.
pytestmark = pytest.mark.timeout(900)

LIST = {
    "format": 1,
    "things": [
        {"name": "can", "prompt": "can", "material": "metal"},
        {"name": "carton", "prompt": "carton"},
    ],
}


def run(folder, *more, things=LIST, lots=None, known=None):
    """The job's exit status, and who made the shapes."""
    if not (folder / "rec").exists():
        made.make(folder / "rec", before=8, after=2, held=3, times=2)
    (folder / "things.json").write_text(json.dumps(things))
    lots = lots or made.Lots(tries=(((1.06, 0.93, 1.04), (0.008, -0.006, 0.004)),))
    words = ["--recording", folder / "rec", "--things", folder / "things.json", "--store", folder / "store", "--out", folder / "out"]  # fmt: skip
    if known is not None:
        (folder / "known.json").write_text(json.dumps({"format": 1, **known}))
        words += ["--corrections", folder / "known.json"]
    words = [*map(str, words), "--seeds", "1", "--keep", "1", "--workers", "1", *more]
    return cli.main(words, segmenter=made.Colours(), modeller=lots), lots


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """A run as far as it goes without a simulator."""
    folder = tmp_path_factory.mktemp("run")
    status, lots = run(folder, "--until", "room")
    assert status == 0 and lots.asked
    return folder


def test_a_stage_that_is_done_is_not_made_again(folder, capsys):
    stages = folder / "out" / "stages"
    when = {p.name: p.stat().st_mtime_ns for p in stages.iterdir()}
    status, lots = run(folder, "--until", "room")
    assert status == 0 and not lots.asked
    assert capsys.readouterr().out.strip() == str(stages)
    again = {p.name: p.stat().st_mtime_ns for p in stages.iterdir()}
    assert {n for n in when if when[n] != again[n]} == {"run.json"}
    # What was made of the stages before goes with them.
    (folder / "out" / "replay.json").write_text("{}")
    assert run(folder, "--until", "room", "--again", "track")[0] == 0
    assert not (folder / "out" / "replay.json").exists()
    last = {p.name: p.stat().st_mtime_ns for p in stages.iterdir()}
    assert {n for n in when if last[n] != again[n]} == {"run.json", "track.json", "track.npz", "colliders.npz", "room.npz"}  # fmt: skip


def test_only_what_draws_is_kept_to_one_process_by_a_graphics_card(folder, monkeypatch):  # fmt: skip
    seen, place, room = {}, cli.place.of, cli.surroundings.found
    monkeypatch.setattr(cli.render, "drawer", lambda device: render.Cpu())
    monkeypatch.setattr(cli.place, "of", lambda *a, workers: seen.update(place=workers) or place(*a))  # fmt: skip
    monkeypatch.setattr(cli, "each", lambda f, jobs, workers: seen.update(colliders=workers) or [f(*j) for j in jobs])  # fmt: skip
    monkeypatch.setattr(cli.surroundings, "found", lambda *a, workers, **k: seen.update(room=workers) or room(*a, **k))  # fmt: skip
    more = "--device", "cuda", "--workers", "3", "--until", "room", "--again", "place"
    assert run(folder, *more)[0] == 0
    assert seen == {"place": 1, "colliders": 3, "room": 3}


def test_a_folder_of_another_run_is_refused(folder, capsys):
    other = {**LIST, "things": LIST["things"][:1]}
    assert run(folder, "--until", "outlines", things=other)[0] == gen.EXIT_REFUSED
    said = capsys.readouterr().err.strip().splitlines()[-1]
    assert said.startswith("scenes.real2sim: ") and "differs in its things" in said
    before = sorted((folder / "out" / "stages").iterdir())
    assert run(folder, "--until", "room", "--again", "track", "--patience", "2")[0] == gen.EXIT_REFUSED  # fmt: skip
    assert sorted((folder / "out" / "stages").iterdir()) == before
    assert run(folder, "--until", "nowhere")[0] == 1
    # What is known better makes it another run, and has to be of the things of the list.
    assert run(folder, "--until", "room", known={"names": {"can": "can"}})[0] == gen.EXIT_REFUSED  # fmt: skip
    assert "differs in its corrections" in capsys.readouterr().err
    assert run(folder, "--until", "room", known={"drop": ["cup"]})[0] == gen.EXIT_REFUSED  # fmt: skip
    assert "corrections.drop has cup" in capsys.readouterr().err
    # So do other files under the names that the recording has.
    depth = next((folder / "rec").glob("**/*.npy"))
    raw = depth.read_bytes()
    depth.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    assert run(folder, "--until", "room")[0] == gen.EXIT_REFUSED
    assert "differs in its files" in capsys.readouterr().err
    depth.write_bytes(raw)
    assert run(folder, "--until", "room")[0] == 0


GRIPPER = """<mujoco><worldbody><body name="palm">
  <body name="a"><joint name="a" type="slide" axis="0 1 0"/><geom type="mesh" mesh="finger"/></body>
  <body name="b"><joint name="b" type="slide" axis="0 1 0"/><geom type="mesh" mesh="finger"/></body>
</body></worldbody><asset><mesh name="finger" file="finger.obj"/></asset></mujoco>
"""


def test_the_replay_of_another_gripper_is_made_anew(folder, monkeypatch):
    pytest.importorskip("mujoco")
    out, hand = folder / "out", folder / "hand"
    hand.mkdir()
    corners = "v 0 0 0\nv {} 0 0\nv 0 0.01 0\nv 0 0 0.05\n"
    sides = "f 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n"
    jaws = [{"joint": j, "at": [[0.0, 0.0], [0.1, s]]} for j, s in (("a", 0.05), ("b", -0.05))]  # fmt: skip
    body = {"model": "gripper.xml", "base": "palm", "jaws": jaws}
    (hand / "finger.obj").write_text(corners.format(0.01) + sides)
    (hand / "gripper.xml").write_text(GRIPPER)
    (hand / "gripper.json").write_text(json.dumps(body))

    # The scene and what goes on in it are another test's: here a stand-in is made of either, and it is counted.
    def scene(self, *_):
        room = {"version": 1, "name": "bench", "world": {"size": [2, 2, 1]}, "bodies": []}  # fmt: skip
        (out / "spec.json").write_text(json.dumps(room))
        (out / "stages" / "scene.json").write_text(json.dumps({"shift": np.eye(4).tolist()}))  # fmt: skip

    drove = []
    monkeypatch.setattr(cli.Job, "scene", scene)
    monkeypatch.setattr(cli.base, "load", lambda raw, store: None)
    monkeypatch.setattr(cli.verify, "replay", lambda *_, hands, tied: drove.append(set(hands)))  # fmt: skip
    seconds = {"carried_s": 1.0, "held_s": 1.0, "on_its_way_s": 1.0}
    monkeypatch.setattr(cli.verify, "report", lambda run, track: seconds)

    def drives(*more) -> list[set]:
        drove.clear()
        assert run(folder, *more)[0] == 0
        return drove[:]

    own = "--gripper", f"right={hand / 'gripper.json'}"
    assert drives() == [set(), set()]
    assert drives() == []
    assert drives(*own) == [{"right"}] * 2
    assert drives(*own) == []
    # Another file, and another mesh in the model that it names.
    (hand / "gripper.json").write_text(json.dumps({**body, "pad_friction": [1.3, 0.007, 0.0002]}))  # fmt: skip
    assert drives(*own) == [{"right"}] * 2
    (hand / "finger.obj").write_text(corners.format(0.02) + sides)
    assert drives(*own) == [{"right"}] * 2
    assert drives(*own) == []
    assert drives() == [set(), set()]
    # A name that the recording does not have is said before anything is made.
    assert run(folder, "--gripper", "left=gripper.json", "--again", "outlines")[0] == 1
    assert (out / "stages" / "outlines.npz").exists()


def test_the_track_is_in_the_recordings_own_world(folder):
    text = json.loads((folder / "out" / "stages" / "track.json").read_text())
    assert [s["mode"] for s in text["things"]["can"]["segments"]] == [
        "rest",
        "right",
        "rest",
    ]
    (hold,) = text["holds"]["right"]
    assert hold["object"] == "can" and hold["role"] == "carries"
    with np.load(folder / "out" / "stages" / "track.npz") as numbers:
        names, moves, t = (numbers[k] for k in ("names", "moves", "t"))
    i = names.tolist().index("can")
    for k in np.flatnonzero(t > made.TO_S):
        there = rigid.put(moves[i, k], made.CAN_AT[:3, 3])
        assert np.linalg.norm(there - made.CAN_LATER[:3, 3]) < 0.004


def test_what_is_known_better_is_held_to(tmp_path):
    # The list calls the can what no picture shows, has a thing too many, and the gripper is said to have let go earlier than it did.
    things = {**LIST, "things": [{"name": "can", "prompt": "tin of beans"}, LIST["things"][1], {"name": "receipt"}]}  # fmt: skip
    half = (made.FROM_S + made.TO_S) / 2
    known = {
        "drop": ["receipt"],
        "names": {"can": "tin of beans|can"},
        "held": {"can": [{"mode": "right", "from_s": made.FROM_S, "to_s": half}, {"mode": "rest", "from_s": half, "to_s": 60}]},
    }  # fmt: skip
    assert run(tmp_path, "--until", "track", things=things, known=known)[0] == 0
    text = json.loads((tmp_path / "out" / "stages" / "track.json").read_text())
    assert set(text["things"]) == {"can", "carton"}
    rows = [(s["mode"], round(s["to_s"], 2)) for s in text["things"]["can"]["segments"]]  # fmt: skip
    assert rows[:2] == [("rest", round(made.FROM_S, 2)), ("right", round(half, 2))] and len(rows) == 3  # fmt: skip
    assert [h["role"] for h in text["holds"]["right"]] == ["carries", "something else"]


def test_what_a_stage_leaves_is_read_without_running_it(tmp_path):
    value = {"a": (1, 2.5, None), 3: [np.arange(4), {"kind": "Thing"}], "b": np.float32(0.5)}  # fmt: skip
    kept.save(tmp_path / "x.npz", value)
    got = kept.load(tmp_path / "x.npz")
    assert got["a"] == (1, 2.5, None) and got["b"] == 0.5 and got[3][1] == {"kind": "Thing"}  # fmt: skip
    assert got[3][0].tolist() == [0, 1, 2, 3]
    with pytest.raises(TypeError):
        kept.save(tmp_path / "y.npz", {"a": object()})
    assert not (tmp_path / "y.npz").exists()


def test_a_second_round_keeps_the_shapes_of_what_looks_the_same(folder):
    status, lots = run(folder, "--rounds", "2", "--until", "shapes-2", "--again", "outlines")  # fmt: skip
    assert status == 0
    # The can and the carton were asked for once each in the first round, and the can, whose cut-outs are of a hold as well, once more.
    carton = [a for a in lots.asked if a[0] == "carton"]
    stages = folder / "out" / "stages"
    first, second = (kept.load(stages / s / "carton.npz") for s in ("shapes", "shapes-2"))  # fmt: skip
    assert carton and len({a[1] for a in carton}) <= len(first["cuts"])
    assert second["candidates"][0].account == first["candidates"][0].account
