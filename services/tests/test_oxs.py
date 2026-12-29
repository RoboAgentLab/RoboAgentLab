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

"""oxs/: an episode's record keeps every env step and drops a rehearsal's, and the dataset written from it says the same."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pi_embodied_services.oxs import record as oxs_record
from pi_embodied_services.oxs import replay as oxs_replay
from pi_embodied_services.oxs import write as oxs_write

H, W = 16, 32


class Env:
    """A stand-in whose picture and state are its step count."""

    def __init__(self):
        self.t = 0

    def _obs(self):
        image = np.full((H, W, 3), self.t, np.uint8)
        image[0] = 200  # robosuite's rows run upwards: this one is the picture's last
        return {"agentview_image": image, "robot0_eye_in_hand_image": image}

    def set_init_state(self, state):
        self.t = 0
        return self._obs()

    def step(self, action):
        self.t += 1
        return self._obs(), 1.0, False, {}

    def check_success(self):
        return self.t >= 6

    def close(self):
        return "closed"


META = {
    "resolution": [H, W],
    "control_hz": 20.0,
    "physics_dt": 0.002,
    "versions": {"mujoco": "3", "robosuite": "1"},
    "objects": ["bowl"],
    "cameras": {
        k: {
            "link": "env",
            "pose": np.eye(4).tolist(),
            "intrinsics": np.eye(3).tolist(),
        }
        for k in oxs_record.CAMERAS
    },
    "links": {"base": "base", "hand": "hand", "tcp": "tcp"},
    "joints": [f"j{i}" for i in range(7)],
    "fingers": ["f0", "f1"],
    "controller": {
        "name": "OSC",
        "input_type": "delta",
        "input_ref_frame": "base",
        "goal_update_mode": "achieved",
        "kp": [1.0] * 6,
        "kd": [1.0] * 6,
        "input_range": [-1.0, 1.0],
        "output_max": [0.05] * 3 + [0.5] * 3,
        "output_min": [-0.05] * 3 + [-0.5] * 3,
    },
}


@pytest.fixture
def recorded(monkeypatch, tmp_path):
    """The stand-in, recording, with the simulator's readings replaced."""

    def row(self, rob):
        sizes = {
            "joint_pos": 7,
            "finger": 2,
            "ee": 7,
            "tcp": 7,
            "object_pose": (1, 7),
            "object_vel": (1, 6),
            "state": 3,
        }
        for k, n in sizes.items():
            self.rows[k].append(np.full(n, float(rob.t)))
        self.contacts.append([["bowl", "table", float(rob.t)]])

    monkeypatch.setattr(oxs_record, "initial", lambda rob: {"state": np.zeros(3)})
    monkeypatch.setattr(
        oxs_record.Recorder, "_describe", lambda self, rob: json.loads(json.dumps(META))
    )
    monkeypatch.setattr(oxs_record.Recorder, "_row", row)
    out = tmp_path / "record"
    env = oxs_record.recording(Env, str(out))()
    (out / "server.json").write_text(json.dumps({"language": "pick", "seed": 3}))
    return env, out


def action(v):
    return [v, 0, 0, 0, 0, 0, -1]


def episode(env):
    """Two warm-up steps, two steps, a rehearsal of two, four steps in one call."""
    env.set_init_state(None)
    for _ in range(2):
        env.step(action(0))
    assert env.record_begin() == {}
    env.step(action(0.1))
    env.step(action(0.2))
    env.record_turn("env.move_to", json.dumps({"xyz": [1, 2, 3], "tol": 0.01}), 0)
    env.record_hold()
    t = env.t
    env.step(action(0.9))
    env.step(action(0.9))
    env.record_turn("code.run", "{}", 2)
    env.t = t
    env.record_back()
    for v in (0.3, 0.4, 0.5, 0.6):
        env.step(action(v))
    env.record_turn("env.release", "{}", 2)
    env.record_turn("env.get_state", "{}", 6)  # took no step: not a turn


def test_record_keeps_the_steps_taken_and_drops_the_rehearsed(recorded):
    env, out = recorded
    episode(env)
    assert env.close() == "closed"
    (e,) = oxs_write.load(out)
    assert e["steps"]["actions"][:, 0].tolist() == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    assert e["steps"]["state"][:, 0].tolist() == [2, 3, 4, 5, 6, 7, 8]
    # A step's frame is the one its action was chosen on, upright.
    assert e["frames"]["agentview"][:, 0, 0, 0].tolist() == [2, 3, 4, 5, 6, 7]
    assert (e["frames"]["wrist"][:, -1] == 200).all()
    assert [(t["name"], t["start"], t["end"]) for t in e["meta"]["turns"]] == [
        ("env.move_to", 0, 2),
        ("env.release", 2, 6),
    ]
    assert len(np.load(e["folder"] / "init.npz")["warmup_actions"]) == 2


def test_a_reset_starts_the_next_episode(recorded):
    env, out = recorded
    episode(env)
    env.set_init_state(None)
    assert env.record_begin() == {}
    env.step(action(0.7))
    env.close()
    assert [len(e["steps"]["actions"]) for e in oxs_write.load(out)] == [6, 1]


def test_begin_without_an_initial_state_is_an_error(recorded):
    env, _ = recorded
    assert "no initial state" in env.record_begin()["error"]


def test_an_env_placed_before_it_records_starts_from_where_it_is(recorded, tmp_path):
    # An MSP service's worker places the initial state, then loads the recorder (libero/msp_hooks.py).
    out = tmp_path / "placed"
    env = oxs_record.recording(Env, str(out), placed=True)()
    (out / "server.json").write_text(json.dumps({"language": "pick", "seed": 3}))
    assert "no observation" in env.record_begin()["error"]
    for _ in range(2):
        env.step(action(0))
    assert env.record_begin() == {}
    env.step(action(0.1))
    env.close()
    (e,) = oxs_write.load(out)
    assert e["steps"]["actions"][:, 0].tolist() == [0.1]
    assert e["frames"]["agentview"][:, 0, 0, 0].tolist() == [2]
    assert len(np.load(e["folder"] / "init.npz")["warmup_actions"]) == 2


def test_a_record_cut_off_is_refused(recorded):
    env, out = recorded
    episode(env)
    env.close()
    with open(next(out.glob("*/agentview.rgb")), "r+b") as f:
        f.truncate(H * W * 3 * 5)
    with pytest.raises(ValueError, match="cut off"):
        oxs_write.load(out)


def test_an_env_killed_while_it_stepped_keeps_its_finished_calls(recorded):
    env, out = recorded
    episode(env)
    env.step(action(0.7))
    for f in out.glob("*/*.rgb"):  # what a kill leaves: whole frames and a half one
        with open(f, "ab") as g:
            g.write(bytes(H * W * 3 + 5))
    (e,) = oxs_write.load(out)
    assert e["steps"]["actions"][:, 0].tolist() == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    assert e["frames"]["agentview"][:, 0, 0, 0].tolist() == [2, 3, 4, 5, 6, 7]


@pytest.mark.parametrize("closed", [False, True])
def test_an_env_ended_in_a_rehearsal_leaves_none_of_it(recorded, closed):
    env, out = recorded
    episode(env)
    env.record_hold()
    env.step(action(0.9))
    env.record_turn("code.run", "{}", 6)
    if closed:
        env.close()
    (e,) = oxs_write.load(out)
    assert e["steps"]["actions"][:, 0].tolist() == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    assert [t["name"] for t in e["meta"]["turns"]] == ["env.move_to", "env.release"]


def test_restore_puts_the_solver_start_back(monkeypatch):
    data = SimpleNamespace(qacc_warmstart=np.zeros(3))
    sim = SimpleNamespace(
        model=SimpleNamespace(_model=None), data=SimpleNamespace(_data=data)
    )
    gripper = SimpleNamespace(current_action=np.zeros(1))
    controller = SimpleNamespace(goal_pos=None, goal_ori=None)
    monkeypatch.setattr(oxs_record, "inner", lambda env: SimpleNamespace(sim=sim))
    monkeypatch.setattr(oxs_record, "_arm", lambda rob: (controller, gripper))
    monkeypatch.setattr(oxs_record, "_model_arrays", lambda model: {})
    monkeypatch.setattr(oxs_record, "sim_state", lambda sim: np.zeros(3))
    data.qacc_warmstart[:] = 7
    saved = oxs_record.initial(SimpleNamespace(sim=sim))
    data.qacc_warmstart[:] = 1
    env = SimpleNamespace(set_init_state=lambda state: "obs")
    assert oxs_record.restore(env, saved) == "obs"
    assert data.qacc_warmstart.tolist() == [7, 7, 7]


@pytest.mark.parametrize(("drift", "ok"), [(0.0, True), (0.01, False)])
def test_a_replay_that_drifts_is_not_verified(monkeypatch, drift, ok):
    """Every step of a failed episode fails again whatever moves, so the success alone shows nothing."""
    at = {"t": 0}
    image = np.zeros((H, W, 3), np.uint8)

    def step(action):
        at["t"] += 1
        return {"agentview_image": image}, 0.0, False, {}

    env = SimpleNamespace(
        reset=lambda: None, step=step, check_success=lambda: False, sim=None
    )
    monkeypatch.setattr(oxs_replay, "inner", lambda env: env)
    monkeypatch.setattr(
        oxs_replay, "restore", lambda env, saved: {"agentview_image": image}
    )
    monkeypatch.setattr(oxs_replay, "initial", lambda rob: {"model.a": np.zeros(1)})
    monkeypatch.setattr(
        oxs_replay, "sim_state", lambda sim: np.full(3, at["t"] * (1 + drift))
    )
    found = oxs_replay.replay(
        env,
        {"warmup_actions": [], "model.a": np.zeros(1)},
        {
            "picture": image,
            "actions": np.zeros((3, 7)),
            "state": np.arange(4)[:, None] * np.ones(3),
            "success": np.zeros(3, bool),
        },
    )
    assert found["same_success"] and found["verified"] is ok


def test_only_delta_actions_are_written():
    meta = json.loads(json.dumps(META))
    meta["controller"]["input_type"] = "absolute"
    with pytest.raises(ValueError, match="delta"):
        oxs_write.mapping(meta)


CARD = {
    "dataset_id": "x/y",
    "display_name": "y",
    "affiliation": "x",
    "authors": [{"name": "x"}],
    "license": "CC-BY-4.0",
    "contact_url": "https://example.org",
    "source": {"repo": "https://example.org/r", "commit": "0" * 40},
    "assets": [{"asset_id": "r", "revision": "0" * 40, "sha256": None}],
}


def test_the_dataset_says_what_the_record_says(recorded, tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    pytest.importorskip("av")
    env, out = recorded
    episode(env)
    env.close()
    calls = [
        ("a", "move_to", {"xyz": [9, 9, 9]}),  # refused: took no step
        ("b", "move_to", {"xyz": [1, 2, 3]}),
        ("c", "release", {}),
    ]
    events = [
        {"type": "session", "id": "s"},
        {"type": "model_change", "provider": "p", "modelId": "m"},
    ] + [
        {
            "type": "message",
            "id": i,
            "message": {
                "role": "assistant",
                "content": [{"type": "toolCall", "name": n, "arguments": a}],
            },
        }
        for i, n, a in calls
    ]
    (out / "session.jsonl").write_text("\n".join(map(json.dumps, events)))
    root = tmp_path / "dataset"
    (tmp_path / "lock.txt").write_text("mujoco==3")
    lock = {"lock_file": str(tmp_path / "lock.txt")}
    card = oxs_write.write([out], CARD | lock, root)
    assert (root / "meta/assets/lock.txt").read_text() == "mujoco==3"
    data = pd.read_parquet(root / "data")
    assert np.allclose(np.stack(data["action"])[:, 0], np.arange(1, 7) * 0.005)
    assert (np.stack(data["action"])[:, 6] == 1).all()  # -1 opens, and 1 is open
    assert np.stack(data["native_action"])[:, 0].tolist() == [
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
    ]
    assert data["next.success"].tolist() == [False] * 3 + [True] * 3
    assert data["next.terminated"].tolist() == [False] * 5 + [True]
    turns = pd.read_parquet(root / "meta/annotations/agent_turns.parquet")
    assert turns["session_event_id"].tolist() == ["b", "c"]
    row = pd.read_parquet(root / "meta/episodes").iloc[0]
    assert (row["agent.session_id"], row["agent.model"]) == ("s", "p/m")
    assert row["sim_repro.status"] == "complete"
    assert "replay_verified" not in card["capabilities"]
    inputs = tmp_path / "inputs"
    oxs_write.replay_inputs(root, inputs)
    with np.load(inputs / "000000.npz") as f:
        assert len(f["state"]) == len(f["actions"]) + 1 == 7
    found = [{"episode": 0, "verified": True, "state_error": 0.0}]
    oxs_write.verified(root, found, "MuJoCo 3")
    listed = (root / "meta/checksums.sha256").read_text().splitlines()
    assert all(
        oxs_write.sha256(root / p) == h for h, p in (v.split("  ") for v in listed)
    )
    with pytest.raises(ValueError, match="not every episode"):
        oxs_write.verified(root, [], "MuJoCo 3")


def test_without_a_stack_the_episode_is_not_called_reproducible(recorded, tmp_path):
    for name in ("pandas", "pyarrow", "av"):
        pytest.importorskip(name)
    env, out = recorded
    episode(env)
    env.close()
    done = oxs_write.write([Path(out)], CARD, tmp_path / "d")
    assert "reproducible" not in done["capabilities"]
