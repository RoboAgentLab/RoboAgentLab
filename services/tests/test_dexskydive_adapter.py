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

"""DexSkydive behind the gym bridge (adapters/dexskydive.py): the environment over a stand-in host, the pipe to the
host over small programs, and the Node.js host itself over a stand-in clone, where Node.js is installed. The real clone
is no part of the tests."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys

import numpy as np
import pytest

from pi_embodied_services.robots.gym_bridge import env_server as gb
from pi_embodied_services.robots.gym_bridge.adapters import dexskydive as dex

WAIT, HOLD, SPIN, FASTER = (
    list(dex.COMMANDS).index(name) for name in ("wait", "hold", "spin_pen", "faster")
)


class StubHost:
    """The host's replies without a process: the pen turns 2 degrees a tick once spun, backwards with ``sign`` -1."""

    def __init__(self, drop_at=None, diverge_at=None, sign=1):
        self.hello = {"control_dt": 0.02}
        self.drop_at, self.diverge_at, self.sign = drop_at, diverge_at, sign
        self.calls: list = []
        self.closed = False

    def call(self, op, **fields):
        self.calls.append((op, fields))
        if op == "reset":
            self.k, self.spin, self.on, ran = 0, 0.0, False, 0
        else:
            press = fields["press"]
            self.on = {"Hold it still": False, None: self.on}.get(press, True)
            ran = 0
            while ran < fields["ticks"] and abs(self.spin) < fields["until_deg"]:
                self.spin += 2.0 * self.sign * self.on
                self.k += 1
                ran += 1
                if self.k == self.drop_at:
                    break
        lost = self.drop_at is not None and self.k >= self.drop_at
        gone = self.diverge_at is not None and self.k >= self.diverge_at
        return {
            "ticks": ran,
            "time_s": self.k * 0.02,
            "joint_angle": [0.1] * 20,
            "joint_target": [0.2] * 20,
            "pen": [0.01, 0.08, None if gone else -0.09, 1, 0, 0, 0],
            "spin_deg": self.spin,
            "stopped": not self.on,
            "stopping": False,
            "speed": 1.0,
            "posture": [0, 0, 0],
            "rescues": 1,
            "lost": lost,
            "clip": "a",
            "qpos": [0.0, 1.0],
        }

    def close(self):
        self.closed = True


def test_an_action_presses_one_button_and_runs_one_window():
    host = StubHost()
    env = dex.DexSkydiveEnv(host, goal_deg=250)
    obs, info = env.reset(seed=4)
    assert host.calls == [("reset", {"seed": 4})]
    assert info["is_success"] is False and info["goal_deg"] == 250
    assert obs["stopped"].tolist() == [1.0] and obs["joint_target"].shape == (20,)
    assert obs["pen_position"].tolist() == [0.01, 0.08, -0.09]
    obs, reward, terminated, truncated, info = env.step([SPIN])
    assert host.calls[-1] == (
        "window",
        {"press": "Spin the pen around one axis", "ticks": 50, "until_deg": 250.0},
    )
    assert (reward, terminated, truncated) == (100.0, False, False)
    assert obs["spin_deg"][0] == 100 and obs["spin_rate_deg_s"][0] == pytest.approx(100)
    assert obs["command"][0] == SPIN and info["command"] == "spin_pen"
    # wait presses nothing: the hand goes on.
    obs, reward, *_ = env.step([WAIT])
    assert host.calls[-1][1]["press"] is None and reward == 100
    # The pen has turned far enough in the middle of the window, which ends there, solved.
    obs, reward, terminated, truncated, info = env.step([WAIT])
    assert (reward, terminated, truncated) == (50.0, True, False)
    assert info["is_success"] is True and info["turned_deg"] == 250
    assert obs["time_s"][0] == pytest.approx(2.5)
    assert obs["spin_rate_deg_s"][0] == pytest.approx(100)
    env.close()
    assert host.closed


def test_a_pen_turned_the_other_way_counts_and_a_held_one_earns_nothing():
    env = dex.DexSkydiveEnv(StubHost(sign=-1), goal_deg=150)
    env.reset()
    assert env.host.calls[0] == ("reset", {"seed": 0})
    assert env.step([HOLD])[1] == 0
    obs, reward, *_ = env.step([SPIN])
    assert (obs["spin_deg"][0], reward) == (-100, 100)
    assert env.step([WAIT])[4]["is_success"] is True


def test_a_dropped_pen_ends_the_episode_unsolved_even_past_the_goal():
    env = dex.DexSkydiveEnv(StubHost(drop_at=60), goal_deg=120)
    env.reset()
    env.step([SPIN])
    obs, reward, terminated, truncated, info = env.step([WAIT])
    # 60 ticks: the drop and the goal fall on the same tick.
    assert obs["spin_deg"][0] == 120 and terminated and not truncated
    assert info["lost"] == "the pen dropped" and info["is_success"] is False
    assert reward == 0
    with pytest.raises(RuntimeError, match="after the episode ended"):
        env.step([WAIT])


def test_a_simulation_that_diverged_keeps_the_last_finite_state():
    env = dex.DexSkydiveEnv(StubHost(diverge_at=60))
    env.reset()
    env.step([SPIN])
    obs, reward, terminated, _, info = env.step([WAIT])
    assert terminated and reward == 0 and info["is_success"] is False
    assert info["lost"] == "the simulation's state is no longer finite"
    assert obs["spin_deg"][0] == 100 and np.all(np.isfinite(obs["pen_position"]))


def test_the_environment_refuses_what_it_cannot_run():
    env = dex.DexSkydiveEnv(StubHost())
    env.reset()
    for action in ([0.5], [-1], [len(dex.COMMANDS)]):
        with pytest.raises(ValueError, match="a whole number from 0 to 13"):
            env.step(action)
    # Nothing ran for a refused action.
    assert [op for op, _ in env.host.calls] == ["reset"]
    for options, why in (
        ({"window_s": 0.03}, "whole number of control ticks"),
        ({"window_s": 0.001}, "whole number of control ticks"),
        ({"goal_deg": 0}, "above 0"),
        ({"episode_s": float("nan")}, "above 0"),
        ({"episode_s": float("inf")}, "above 0"),
        ({"window_s": True}, "must be a number"),
    ):
        with pytest.raises(ValueError, match=why):
            dex.DexSkydiveEnv(StubHost(), **options)


def test_the_bridge_serves_its_task_its_timing_and_its_module():
    host = StubHost()
    facade = gb.GymBridgeFacade(
        env="pen",
        make=lambda *_: dex.DexSkydiveEnv(host, window_s=0.6, episode_s=2.0),
        render=False,
    )
    meta = facade.get_env_meta()
    assert meta["modules"] == ["exec/policy"]
    assert meta["env_max_steps"] == 4
    assert meta["timing"]["episode_s"] == pytest.approx(2.4)
    assert meta["timing"]["episode_s_asked"] == 2.0
    assert meta["timing"]["window_s"] == pytest.approx(0.6)
    assert "0 wait, 1 hold, 2 resume, 3 spin_pen" in meta["action_doc"]
    assert "runs 0.6 s of simulated time" in meta["action_doc"]
    assert meta["instruction"].startswith("Turn the pen by 360 degrees")
    ends = [facade.step([float(FASTER)])[0]["truncated"] for _ in range(4)]
    assert ends == [False, False, False, True]


def test_a_picture_is_drawn_from_the_reported_state():
    class Drawn:
        closed = False

        def frame(self, qpos):
            return np.full((2, 2, 3), qpos[1])

        def close(self):
            self.closed = True

    picture = Drawn()
    env = dex.DexSkydiveEnv(StubHost(), picture)
    env.reset()
    assert env.render_mode == "rgb_array" and env.render()[0, 0, 0] == 1
    env.close()
    assert picture.closed
    env = dex.DexSkydiveEnv(StubHost())
    env.reset()
    assert env.render_mode is None and env.render() is None
    with pytest.raises(ValueError, match="render_mode is rgb_array or none"):
        dex.make(render_mode="human")


# ---- the pipe ----


def program(tmp_path, body):
    file = tmp_path / "host.py"
    file.write_text("import json, sys, os, time\nsay = lambda o: print(json.dumps(o), flush=True)\n" + body)  # fmt: skip
    return [sys.executable, str(file)]


def test_the_host_answers_each_call_and_runs_without_the_clones_switches(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("FIELD_MODE", "table")
    monkeypatch.setenv("TRIGRAM", "1")
    host = dex.Host(
        program(
            tmp_path,
            "say({'set': [k for k in ('FIELD_MODE', 'TRIGRAM') if k in os.environ]})\n"
            "for line in sys.stdin:\n"
            "    m = json.loads(line)\n"
            "    say({'error': 'no such'} if m['op'] == 'bad' else {'got': m})\n",
        )
    )
    assert host.hello == {"set": []}
    assert host.call("window", ticks=3) == {"got": {"op": "window", "ticks": 3}}
    with pytest.raises(RuntimeError, match="host failed: no such"):
        host.call("bad")
    # A call that failed leaves the host in service.
    assert host.call("reset")["got"]["op"] == "reset"
    host.close()
    host.close()
    assert host._process.returncode is not None
    with pytest.raises(RuntimeError, match="is closed"):
        host.call("reset")


def test_a_host_that_dies_or_hangs_is_told_with_what_it_said(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="host ended: no models here"):
        dex.Host(program(tmp_path, "sys.exit('no models here')"))
    host = dex.Host(
        program(tmp_path, "say({})\nsys.stdin.readline()\nsys.exit('out of memory')")
    )
    with pytest.raises(RuntimeError, match="host ended: out of memory"):
        host.call("reset")
    monkeypatch.setattr(dex, "REPLY_S", 0.2)
    host = dex.Host(program(tmp_path, "say({})\ntime.sleep(60)"))
    with pytest.raises(RuntimeError, match="gave no answer in 0.2 s and was stopped"):
        host.call("reset")
    assert host._process.returncode is not None


def test_node_is_found_and_old_enough_versions_are_refused(tmp_path, monkeypatch):
    def fake(said):
        file = tmp_path / "node"
        file.write_text(f"#!/bin/sh\necho {said}\n")
        file.chmod(0o755)
        monkeypatch.setenv("PI_EMBODIED_NODE", str(file))
        return str(file)

    for said in ("v22.0.0", "v101.2.3"):
        node = fake(said)
        assert dex.node_command() == node
    for said in ("v20.11.1", "hello"):
        fake(said)
        with pytest.raises(dex.Refusal, match=f"is {said}: name another one"):
            dex.node_command()
    monkeypatch.setenv("PI_EMBODIED_NODE", str(tmp_path / "absent"))
    with pytest.raises(dex.Refusal, match="is not a program here"):
        dex.node_command()


def test_the_clone_is_taken_at_the_pinned_commit_only(tmp_path, monkeypatch):
    monkeypatch.setenv("PI_EMBODIED_WEIGHTS", str(tmp_path))
    with pytest.raises(dex.Refusal) as e:
        dex.make()
    at = tmp_path / "dexskydive"
    assert (
        f"DexSkydive's clone is not at {at}: git clone {dex.REPO} {at} && git -C {at} "
        "checkout 23471082; the adapter reads"
    ) in str(e.value)
    (at / ".git").mkdir(parents=True)
    (at / ".git" / "HEAD").write_text("1" * 40 + "\n")
    with pytest.raises(dex.Refusal, match="is at commit 111111111111, not 23471082"):
        dex.make()
    (at / ".git" / "HEAD").write_text("23471082" + "0" * 32 + "\n")
    assert dex.locate() == at
    shutil.copytree(at / ".git", tmp_path / "mine" / ".git")
    assert dex.locate(str(tmp_path / "mine")) == tmp_path / "mine"


# ---- the Node.js host over a stand-in clone ----

#: The clone's modules with the names and calls the host uses. The pen turns 2 degrees a tick times the speed.
CLONE = {
    "sim.mjs": "export const createSim = async () => { console.log('a line of the clone'); const s = {k: 0, "
    "hand: () => [s.k, 0], penLocal: () => [1, 2, 3, 1, 0, 0, 0], d: {qpos: [7, 8]}}; return s; };",
    "sim_core.mjs": "export const CONTROL_DT = 0.02;",
    "field_lib.mjs": "export const loadFieldLibrary = () => ({'02_continuous_single_axis': [{id: 'a'}, {id: 'b'}]});",
    "controller.mjs": "export const createController = (sim) => ({sim, state: {spin: 0}});",
    "nn.mjs": "export const load = (o) => o;",
    "textmodel.mjs": """
export const predict = (model, text, prev) => ({params: {...prev, hold: text === 'hold', once: text === 'once',
	turns: text === 'two' ? 2 : null, speed: prev.speed + (text === 'faster' ? 0.25 : 0), posture: {...prev.posture}}});
""",
    "executor_core.mjs": """
export const createExecutorCore = ({sim, ctl}) => ({ createSession: ({startClip}) => {
	const state = {hold: true, speed: 1, posture: [0, 0, 0], ref: {id: startClip}};
	ctl.state.spin = 0;
	sim.k = 0;
	const S = {gen: {state}, ctl, rescues: [], lostAt: null, order: [],
		deliver(plan, label, t) { S.plan = plan; S.order.push(['deliver', JSON.stringify(plan), label, t]); S.due = plan[0].hold && !state.hold ? 2 : 0; if (!S.due) state.hold = !!plan[0].hold; state.speed = plan[0].speed ?? 1; },
		pre(t) { S.pred = t; },
		post(k, t) {
			if (S.pred !== t || k !== sim.k) throw new Error('out of order');
			if (S.due && --S.due === 0) state.hold = true;
			sim.k++; ctl.state.spin += state.hold ? 0 : 2 * state.speed;
			if (sim.k === 5) S.rescues.push({action: 'none'}, {action: 'hold_now'});
			if (sim.k === 60) S.lostAt = t;
			globalThis.S = S;
			return {q: [k, JSON.stringify(S.order)]};
		}};
	return S;
}});
""",
}


@pytest.fixture
def host(tmp_path):
    try:
        node = dex.node_command()
    except dex.Refusal as e:
        pytest.skip(str(e))
    for name, text in CLONE.items():
        (tmp_path / name).write_text(text)
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "text_params.json").write_text("{}")
    script = dex.Path(dex.__file__).with_name("dexskydive_host.mjs")
    h = dex.Host([node, "--no-warnings", str(script), str(tmp_path)])
    yield h
    h.close()


def test_the_node_host_runs_the_clones_loop_tick_by_tick(host):
    assert host.hello == {"ready": True, "control_dt": 0.02, "clips": ["a", "b"]}
    with pytest.raises(RuntimeError, match="window before reset"):
        host.call("window", press=None, ticks=1, until_deg=360)
    assert host.call("reset", seed=0)["clip"] == "a"
    first = host.call("reset", seed=3)
    assert first["clip"] == "b" and first["qpos"] == [7, 8]
    assert (first["stopped"], first["ticks"], first["time_s"]) == (True, 0, 0)
    # A press comes before the window's first tick, at that tick's time; the parameters carry over to the next press.
    s = host.call("window", press="faster", ticks=10, until_deg=1000)
    assert (s["ticks"], s["spin_deg"], s["speed"], s["stopped"]) == (10, 25, 1.25, False)  # fmt: skip
    assert s["time_s"] == pytest.approx(0.2) and s["rescues"] == 1
    s = host.call("window", press="faster", ticks=1, until_deg=1000)
    assert s["speed"] == 1.5
    motion = {"motion": "02_continuous_single_axis"}
    still = {"grip": 0, "thumb": 0, "index": 0}
    order = json.loads(s["joint_target"][1])
    assert [(json.loads(p), label, t) for _, p, label, t in order] == [
        ([{"hold": True}], None, 0),
        ([{**motion, "speed": 1.25, "once": False, "posture": still}], "faster", 0),
        ([{**motion, "speed": 1.5, "once": False, "posture": still}], "faster", 0.2),
    ]
    # A hold is a plan of its own; so is what follows a counted turn.
    s = host.call("window", press="hold", ticks=1, until_deg=1000)
    # The stand-in hand stops one tick later, as the real one waits for a safe grip.
    assert (s["stopped"], s["stopping"], s["spin_deg"]) == (False, True, 31)
    s = host.call("window", press=None, ticks=1, until_deg=1000)
    assert (s["stopped"], s["stopping"], s["spin_deg"]) == (True, False, 31)
    plan = json.loads(json.loads(s["joint_target"][1])[-1][1])
    assert plan == [{"hold": True, **motion, "speed": 1.5, "posture": still}]
    s = host.call("window", press="two", ticks=1, until_deg=1000)
    plan = json.loads(json.loads(s["joint_target"][1])[-1][1])
    assert plan[0]["turns"] == 2 and plan[1] == {"hold": True, "speed": 1.5}
    # The window ends at the goal, and at the tick the pen drops.
    s = host.call("window", press=None, ticks=50, until_deg=43)
    assert (s["ticks"], s["spin_deg"], s["lost"]) == (3, 43, False)
    s = host.call("window", press=None, ticks=500, until_deg=1000)
    assert s["lost"] is True and s["time_s"] == pytest.approx(1.2)
    # A new session starts from nothing: the last one's speed is not carried over.
    s = host.call("reset", seed=0)
    assert (s["spin_deg"], s["lost"], s["time_s"]) == (0, False, 0)
    assert host.call("window", press="go", ticks=1, until_deg=9)["speed"] == 1


def test_the_node_host_names_what_the_clone_lacks(tmp_path):
    if shutil.which("node") is None:
        pytest.skip("no node")
    (tmp_path / "sim.mjs").write_text("export const other = 1;")
    script = dex.Path(dex.__file__).with_name("dexskydive_host.mjs")
    ran = subprocess.run(
        ["node", str(script), str(tmp_path)], capture_output=True, text=True, timeout=50
    )
    assert ran.returncode != 0 and ran.stdout == ""
    assert "the clone's sim.mjs exports no function createSim" in ran.stderr
