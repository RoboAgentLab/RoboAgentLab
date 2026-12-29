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

"""LIBERO from an MSP service under the env server's facade (robots/libero/msp_env.py), over a stand-in
service: the run per episode, RLinf's shapes, the cameras as LIBERO hands them over, and what is refused."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pi_embodied_services.robots.gym_bridge.adapters.clone import Refusal
from pi_embodied_services.robots.libero import env_server, msp_env
from pi_embodied_services.robots.libero.env_server import LiberoEnvFacade
from pi_embodied_services.utils import collision
from pi_embodied_services.utils.geometry import mujoco_grip_state
from pi_embodied_services.utils.touch import mujoco_touch_state

NEAR, FAR = 0.01, 50.0
TASK = "pick up the cube"
#: A table, a cube on it squeezed one millimetre by two fixed finger pads, and the wrist's sensors, under the
#: names robosuite gives a Panda's.
SCENE = """
<mujoco>
  <asset>
    <texture name="wood" type="2d" builtin="checker" width="8" height="8"/>
    <material name="wood" texture="wood"/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1"/>
    <body name="table" pos="0.3 0 0.2">
      <geom name="table_top" type="box" size="0.3 0.3 0.2" material="wood"/>
    </body>
    <body name="cube_1" pos="0.3 0 0.43">
      <freejoint/>
      <geom name="cube_g" type="box" size="0.02 0.02 0.02"/>
    </body>
    <body name="robot0_base" pos="-0.3 0 0.4">
      <geom name="robot0_link" type="box" size="0.05 0.05 0.05" pos="0 0 0.5"/>
      <body name="gripper0_hand" pos="0.6 0 0.05">
        <site name="gripper0_grip_site"/>
        <geom name="gripper0_finger1_pad_collision" type="box" size="0.005 0.01 0.01" pos="-0.024 0 0"/>
        <geom name="gripper0_finger2_pad_collision" type="box" size="0.005 0.01 0.01" pos="0.024 0 0"/>
      </body>
    </body>
  </worldbody>
  <sensor>
    <force name="gripper0_force_ee" site="gripper0_grip_site"/>
    <torque name="gripper0_torque_ee" site="gripper0_grip_site"/>
  </sensor>
</mujoco>
"""


class Service:
    """A stand-in MSP service with one LIBERO-like task: an arm that moves 0.05 m per unit of action, a camera
    0.7 m above a table looking straight down (depth 0.7 m everywhere, a marker in the top-left pixel), success
    once the arm is above z = 0.5. It keeps the protocol's refusals and a log of every call."""

    def __init__(
        self, horizon=10000, shape=(7,), scene=None, drift=0.0, extensions=None
    ):
        self.horizon, self.shape = horizon, shape
        # What the launcher's extensions added in the worker: name -> function of the run and the arguments.
        self.extensions = extensions
        # How far apart two runs of the task start (a service whose runs do not repeat).
        self.drift = drift
        # (model, data) of a MuJoCo scene the service also serves, as Open X-Simulation's mujoco_io.py does.
        self.scene = scene
        self.calls: list = []
        self.runs: dict = {}
        self.closed = False

    def call(self, tool, **a):
        self.calls.append((tool, a))
        return getattr(self, tool)(**a)

    def close(self):
        self.closed = True

    def start_run(self, task_id, controller, seed):
        assert controller == "agent"
        run_id = f"run-{len(self.runs)}"
        self.runs[run_id] = {
            "task": task_id,
            "seed": seed,
            "step": 0,
            "pos": np.array([self.drift * len(self.runs), 0.0, 0.2]),
            "grip": 0.04,
            "once": False,
            "open": True,
            "actions": [],
        }
        return {"run_id": run_id, "state": "running"}

    def _live(self, run_id):
        run = self.runs[run_id]
        if not run["open"]:
            raise Refusal("MSP: run is closed")
        return run

    def _state(self, run):
        success = bool(run["pos"][2] > 0.5)
        run["once"] = run["once"] or success
        return {
            "step_index": run["step"],
            "ended": run["step"] >= self.horizon,
            "reward": float(success),
            "success": success,
            "success_once": run["once"],
            "action_spec": {"shape": list(self.shape), "dtype": "float64"},
            "native_state": {"instruction": TASK},
        }

    def observe(self, run_id):
        return self._state(self._live(run_id))

    def step(self, run_id, expected_step, action):
        run = self._live(run_id)
        if expected_step != run["step"]:
            raise Refusal("MSP step: stale_step")
        a = np.asarray(action, dtype=np.float64)
        if (np.abs(a) > 1).any():
            raise Refusal("MSP step: invalid_action")
        run["actions"].append(a)
        run["pos"] = run["pos"] + a[:3] * 0.05
        run["grip"] = 0.04 if a[6] < 0 else 0.01
        run["step"] += 1
        return self._state(run)

    def call_extension(self, run_id, method, expected_step, args, kwargs):
        run = self._live(run_id)
        if self.extensions is None:
            raise AttributeError("call_extension")  # an older service has no such tool
        if expected_step != run["step"]:
            raise Refusal("MSP call_extension: stale_step")
        if method not in self.extensions:
            raise Refusal("MSP call_extension: unknown_extension_call")
        result = self.extensions[method](
            run, *msp_env.unwire(args), **msp_env.unwire(kwargs)
        )
        return {"result": msp_env.wire(result), "step_index": run["step"]}

    def close_run(self, run_id):
        self._live(run_id)["open"] = False
        return {"run_id": run_id, "state": "closed"}

    def _values(self, run):
        out = {
            "eef_pos": run["pos"],
            "eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
            "gripper_qpos": np.array([run["grip"], -run["grip"]]),
            "joint_pos": np.zeros(7),
            "camera/depth_range": np.array([NEAR, FAR]),
            "truth/pose/cube_1": np.array([0.1, 0.0, 0.02, 1.0, 0.0, 0.0, 0.0]),
            "truth/pose/robot0_base": np.array([-0.6, 0.0, 0.9, 1.0, 0.0, 0.0, 0.0]),
        }
        for cam in ("agentview", "wrist"):
            out[f"camera/{cam}/pose"] = np.array(
                [[1.0, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0.7], [0, 0, 0, 1]]
            )
            for size, tail in ((256, cam), (512, f"{cam}/512"), (1024, f"{cam}/1024")):
                rgb = np.zeros((size, size, 3), dtype=np.uint8)
                rgb[0, 0] = 255  # upright: the top-left pixel
                rgb[..., 1] = run["step"] % 256
                out["rgb/" + tail] = rgb
                out["depth/" + tail] = np.full((size, size), 0.7, dtype=np.float32)
                out[f"camera/{tail}/intrinsics"] = np.array(
                    [[size / 2, 0, size / 2], [0, size / 2, size / 2], [0, 0, 1.0]]
                )
        if self.scene is not None:
            mujoco = msp_env.load_mujoco()
            m, d = self.scene
            out["mujoco/xml"] = np.frombuffer(SCENE.encode(), dtype=np.uint8)
            for name in ("xpos", "geom_xpos", "geom_xmat", "site_xpos", "site_xmat"):
                out["mujoco/" + name] = np.array(getattr(d, name))
            out["mujoco/sensordata"] = np.array(d.sensordata)
            rows = np.zeros((16, 22))
            rows[:, :3] = -1
            force = np.zeros(6)
            for i in range(d.ncon):
                c = d.contact[i]
                mujoco.mj_contactForce(m, d, i, force)
                rows[i] = [*c.geom, c.efc_address, c.dist, *c.pos, *c.frame, *force]
            out["mujoco/contacts"] = rows
        return out

    def describe_sensors(self, run_id):
        values = self._values(self._live(run_id))
        return {"channels": {k: {"shape": list(v.shape)} for k, v in values.items()}}

    def read_sensors(self, run_id, channels, expected_step):
        run = self._live(run_id)
        if expected_step != run["step"]:
            raise Refusal("MSP read_sensors: stale_step")
        values = self._values(run)
        samples = {}
        for name in channels:
            v = values[name]
            image = v.dtype != np.float64
            samples[name] = {
                "shape": list(v.shape),
                "dtype": str(v.dtype),
                "encoding": "base64" if image else "json",
                "data": base64.b64encode(v.tobytes()).decode() if image else v.tolist(),
            }
        return {"step_index": run["step"], "samples": samples}


@pytest.fixture
def mujoco():
    try:
        return msp_env.load_mujoco()
    except Refusal:
        pytest.skip("no mujoco package here")


def env(service=None, **kw):
    service = service or Service()
    return service, msp_env.MspLiberoEnv(
        service, suite="libero_spatial", task=3, seed=5, poll_s=0, **kw
    )


def test_a_suite_and_a_task_number_name_the_services_task():
    assert msp_env.task_id("libero_spatial", 0) == "libero-spatial-00"
    assert msp_env.task_id("libero_90", 89) == "libero-90-89"
    # LIBERO-PRO's published suites; its others are not registered.
    assert msp_env.task_id("libero_goal_swap", 3) == "libero-goal-swap-03"
    assert msp_env.task_id("libero_10_lan", 9) == "libero-10-lan-09"
    assert len(msp_env.SUITES) == 5 + 16
    with pytest.raises(Refusal, match="libero_goal_temp"):
        msp_env.task_id("libero_goal_temp", 0)
    with pytest.raises(Refusal, match="libero_90_swap"):
        msp_env.task_id("libero_90_swap", 0)


def test_libero_plus_has_its_own_tasks_under_liberos_suite_names():
    assert msp_env.task_id("libero_spatial", 0, plus=True) == "libero-spatial-plus-0000"
    assert msp_env.task_id("libero_10", 2518, plus=True) == "libero-10-plus-2518"
    for suite in ("libero_90", "libero_goal_swap"):
        with pytest.raises(Refusal, match="LIBERO-plus"):
            msp_env.task_id(suite, 0, plus=True)
    service, e = env(plus=True)
    e.reset()
    assert service.runs["run-0"]["task"] == "libero-spatial-plus-0003"


def test_a_reset_is_a_new_run_with_the_seed_and_rlinfs_fifteen_idle_steps():
    service, e = env()
    obs, info = e.reset()
    run = service.runs["run-0"]
    assert (run["task"], run["seed"], run["step"]) == ("libero-spatial-03", 5, 15)
    assert all(np.array_equal(a, [0, 0, 0, 0, 0, 0, -1]) for a in run["actions"])
    assert info == {}
    assert obs["main_images"].shape == (1, 256, 256, 3)
    assert obs["states"].shape == (1, 8) and obs["states"].dtype == np.float32
    assert e.task_descriptions == [TASK]
    e.reset()
    assert not run["open"] and service.runs["run-1"]["open"]
    e.env.close()
    assert not service.runs["run-1"]["open"] and service.closed


class Resetting(Service):
    """A service whose worker begins a new episode of a run in place (Open X-Simulation's ``reset_run``)."""

    def reset_run(self, run_id, seed=None):
        run = self._live(run_id)
        if seed is not None:
            run["seed"] = seed
        run.update(step=0, pos=np.array([0.0, 0.0, 0.2]), grip=0.04, once=False)
        run["actions"] = []
        return self._state(run)


def test_a_reset_reuses_the_run_of_a_service_that_resets_in_place():
    service, e = env(Resetting())
    e.reset()
    e.step(np.array([0, 0, 1.0, 0, 0, 0, -1]))
    obs, info = e.reset(seed=7)
    # The same run and worker, at the new seed, after the fifteen idle steps of any reset.
    assert list(service.runs) == ["run-0"] and service.runs["run-0"]["open"]
    run = service.runs["run-0"]
    assert (run["seed"], run["step"], len(run["actions"])) == (7, 15, 15)
    assert info == {} and obs["states"].shape == (1, 8)
    _, _, _, truncated, info = e.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
    assert info["episode"]["episode_len"][0] == 1 and not truncated[0]
    # A run that was closed starts anew.
    e.env.close()
    assert not run["open"]


def test_a_step_clips_the_action_latches_success_and_truncates_at_the_limit():
    service, e = env(max_episode_steps=8)
    e.reset()
    up = np.array([[0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 2.0]])
    seen = [e.step(up) for _ in range(7)]
    assert np.array_equal(service.runs["run-0"]["actions"][-1], [0, 0, 1, 0, 0, 0, 1])
    firsts = [bool(i["episode"]["success_once"][0]) for *_, i in seen]
    assert firsts == [False] * 6 + [
        True
    ]  # z = 0.2 + 7 * 0.05 passes 0.5 at the seventh step
    assert [float(r[0]) for _, r, *_ in seen] == [0.0] * 6 + [1.0]
    assert not any(bool(t[0]) for _, _, _, t, _ in seen)
    down = np.array([[0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0]])
    _, reward, term, trunc, info = e.step(down)
    assert bool(trunc[0]) and not bool(term[0]) and float(reward[0]) == 0.0
    assert bool(info["episode"]["success_once"][0])  # latched
    assert int(info["episode"]["episode_len"][0]) == 8


def test_a_run_that_ends_truncates_and_a_chunk_reports_it_at_its_end():
    service, e = env(Service(horizon=18))
    e.reset()
    obs, rewards, terms, truncs, infos = e.chunk_step(np.zeros((1, 3, 7)))
    assert len(obs) == len(infos) == 3 and rewards.shape == (1, 3)
    assert truncs.tolist() == [[False, False, True]] and not terms.any()


def test_the_frames_are_as_libero_hands_them_over():
    _, e = env()
    obs, _ = e.reset()
    raw = e.current_raw_obs[0]
    assert raw["agentview_image"][-1, 0, 0] == 255  # the bottom row first
    assert obs["main_images"][0, 0, -1, 0] == 255  # RLinf's half turn of the raw frame
    assert raw["robot0_eef_pos"].tolist() == [0.0, 0.0, 0.2]
    rgb, depth = e.render_camera("agentview", 512, 512, depth=True)
    assert rgb[-1, 0, 0] == 255 and depth.shape == (512, 512, 1)
    meta = e.get_camera_meta("agentview", 512, 512)
    z = meta["depth_near"] / (1 - depth * (1 - meta["depth_near"] / meta["depth_far"]))
    assert np.allclose(z, 0.7, atol=2e-3)
    assert meta["intrinsic_K"][0][0] == 256
    with pytest.raises(Refusal, match="300x300"):
        e.render_camera("agentview", 300, 300)
    with pytest.raises(Refusal, match="frontview"):
        e.get_camera_meta("frontview", 256, 256)


def test_the_facades_tools_run_on_the_service():
    service, e = env()
    f = LiberoEnvFacade(e, meta={})
    f.reset()
    assert f.get_task_language() == TASK
    view = f._view("agentview")
    assert view["rgb"][0, 0, 0] == 255 and view["rgb"].shape == (512, 512, 3)
    assert np.allclose(view["depth"], 0.7, atol=2e-3)
    before = f._eef().copy()
    out = f.move_delta([0.1, 0.0, 0.0])
    assert np.allclose(f._eef() - before, [0.1, 0.0, 0.0], atol=0.02)
    assert service.runs["run-0"]["step"] == 15 + out["steps_used"]
    poses = f.ground_truth_poses()
    assert poses["poses"] == {
        "cube_1": {"pos": [0.1, 0.0, 0.02], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]}
    }
    assert f._robot_base()["pos"] == [-0.6, 0.0, 0.9]
    with pytest.raises(
        RuntimeError, match="setpoint_clock is not among the calls the MSP service"
    ):
        f._worker_call("setpoint_clock")
    f.close()
    assert service.closed


def test_a_task_with_another_action_or_without_the_channels_is_refused():
    _, e = env(Service(shape=(6,)))
    with pytest.raises(Refusal, match="seven"):
        e.reset()
    service, e = env()
    service.describe_sensors = lambda run_id: {"channels": {"rgb/agentview": {}}}
    with pytest.raises(Refusal, match="rgb/wrist"):
        e.reset()


def test_the_planning_world_the_grip_and_touch_come_from_the_services_simulator(
    mujoco,
):
    m = mujoco.MjModel.from_xml_string(SCENE)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    assert d.ncon >= 2
    service, e = env(Service(scene=(m, d)))
    f = LiberoEnvFacade(e, meta={})
    f.reset()
    # What the same helpers say of the simulator itself, read where the simulator runs.
    there = SimpleNamespace(model=msp_env._Model(m), data=d)
    base = d.xpos[m.body("robot0_base").id]
    world = f._scene()
    assert world == collision.mujoco_collision_world(there, base)
    cube = next(b for b in world if b["name"] == "cube_1")
    assert np.allclose(cube["position"], [0.3, 0.0, 0.43])
    assert not any(b["name"].startswith(("robot0_", "gripper0_")) for b in world)
    grip = f._grip_mech()
    assert grip == mujoco_grip_state(there)
    assert np.allclose(grip["site_xyz"], [0.3, 0.0, 0.45])
    assert {c["other_geom"] for c in grip["contacts"]} == {"cube_g"}
    touch = f._worker_call("touch_state", objects=True)
    assert touch == mujoco_touch_state(there, objects=True)
    assert [p["touching"] for p in touch["pads"]] == [["cube_g"], ["cube_g"]]
    assert all(p["in_contact"] and p["normal_N"] > 0 for p in touch["pads"])
    assert len(touch["wrist"]["force_N"]) == 3
    # The model's text is read once; a second episode reads only what the simulator holds.
    f.reset()
    f._scene()
    read = [a["channels"] for tool, a in service.calls if tool == "read_sensors"]
    assert sum("mujoco/xml" in channels for channels in read) == 1


def test_a_simulator_of_another_size_than_its_model_text_is_refused(mujoco):
    m = mujoco.MjModel.from_xml_string(
        SCENE.replace('<geom name="floor" type="plane" size="2 2 0.1"/>', "")
    )
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    _, e = env(Service(scene=(m, d)))
    f = LiberoEnvFacade(e, meta={})
    f.reset()
    with pytest.raises(RuntimeError, match="rows of geom_xpos"):
        f._scene()


def test_a_rehearsal_runs_in_a_second_run_and_leaves_the_episode_where_it_was():
    service, e = env()
    f = LiberoEnvFacade(e, meta={})
    f.reset()
    f.move_delta([0.05, 0.0, 0.0])
    before, steps = f._eef().copy(), service.runs["run-0"]["step"]
    saved = f._snapshot()
    # The second run: the same seed, the episode's actions, and from here the calls.
    twin = service.runs["run-1"]
    assert e._run == "run-1" and twin["seed"] == 5 and twin["step"] == steps
    assert np.array_equal(twin["actions"], service.runs["run-0"]["actions"])
    f.move_delta([0.0, 0.1, 0.0])
    assert twin["step"] > steps and service.runs["run-0"]["step"] == steps
    assert not np.allclose(f._eef(), before)
    f._restore(saved)
    assert e._run == "run-0" and not twin["open"]
    assert np.allclose(f._eef(), before)
    out = f.move_delta([0.0, 0.0, 0.05])
    assert service.runs["run-0"]["step"] == steps + out["steps_used"]
    with pytest.raises(RuntimeError, match="no rehearsal is open"):
        f._worker_call("rehearse_put")
    # A reset inside a rehearsal closes both runs.
    f._snapshot()
    f.reset()
    assert [r["open"] for r in service.runs.values()] == [False, False, False, True]
    f.close()


def test_a_second_run_that_is_not_where_the_episode_is_refuses_the_rehearsal():
    service, e = env(Service(drift=1e-6))
    f = LiberoEnvFacade(e, meta={})
    f.reset()
    with pytest.raises(RuntimeError, match="not where the episode is"):
        f._snapshot()
    assert e._run == "run-0" and not service.runs["run-1"]["open"]
    f.move_delta([0.0, 0.0, 0.05])
    f.close()


def test_any_other_worker_call_goes_to_the_services_extensions():
    def scaled(run, values, by=1.0):
        return {"at": run["step"], "values": np.asarray(values) * by, "pos": run["pos"]}

    service, e = env(Service(extensions={"scaled": scaled}))
    f = LiberoEnvFacade(e, meta={})
    f.reset()
    out = f._worker_call("scaled", np.array([1.0, 2.0]), by=3)
    assert out["at"] == 15 and isinstance(out["values"], np.ndarray)
    assert out["values"].tolist() == [3.0, 6.0] and np.allclose(out["pos"], f._eef())
    tool, sent = service.calls[-1]
    assert tool == "call_extension" and sent["expected_step"] == 15
    assert sent["args"][0]["shape"] == [2] and sent["kwargs"] == {"by": 3}
    with pytest.raises(RuntimeError, match="unknown_extension_call"):
        f._worker_call("mm_static")
    f.close()


def test_the_launcher_is_told_which_hooks_its_worker_loads(monkeypatch):
    seen = {}

    class Link(Service):
        def __init__(self, command, timeout_s=600.0, env=None):
            super().__init__()
            seen.update(command=command, env=dict(env))

    monkeypatch.setattr(msp_env.msp, "StdioLink", Link)
    e = msp_env.make("libero_goal", 2, 0, launcher=[sys.executable, "server.py"])
    assert e.task == "libero-goal-02" and "PI_EMBODIED_RECORD_DIR" not in seen["env"]
    msp_env.make(
        "libero_goal", 2, 0, launcher=[sys.executable, "server.py"], record_dir="rec"
    )
    assert seen["env"]["PI_EMBODIED_RECORD_DIR"] == str(Path("rec").resolve())
    assert (
        seen["env"]["OXS_WORKER_EXTENSIONS"]
        == "pi_embodied_services.robots.libero.msp_hooks:attach"
    )
    first = seen["env"]["PYTHONPATH"].split(":")[0]
    assert (Path(first) / "pi_embodied_services" / "robots" / "libero").is_dir()


@pytest.mark.parametrize("kind, plus", [("plus", True), ("pro", False), (None, False)])
def test_the_server_asks_for_libero_plus_tasks_when_that_is_the_libero_it_runs(
    monkeypatch, kind, plus
):
    seen = {}

    def make(suite, task, seed, **kw):
        seen.update(kw, suite=suite, task=task)
        raise SystemExit(0)

    monkeypatch.setattr(
        sys, "argv", ["env_server", "--msp", "/nowhere/oxs", "--task", "7"]
    )
    monkeypatch.delenv("LIBERO_TYPE", raising=False)
    if kind:
        monkeypatch.setenv("LIBERO_TYPE", kind)
    monkeypatch.setattr(env_server, "pin_egl", lambda device: None)
    monkeypatch.setattr(msp_env, "make", make)
    with pytest.raises(SystemExit):
        env_server.main()
    assert (seen["plus"], seen["task"]) == (plus, 7)


def test_the_hooks_add_motorminds_scene_calls_without_loading_the_env_server():
    # The service's worker imports the hooks after MuJoCo; the env server refuses to load then.
    code = (
        "import sys, json\n"
        "from types import SimpleNamespace\n"
        "from pi_embodied_services.robots.libero import msp_hooks\n"
        "env = SimpleNamespace()\n"
        "msp_hooks.attach(env)\n"
        "assert 'pi_embodied_services.robots.libero.env_server' not in sys.modules\n"
        "print(json.dumps({'names': sorted(n for n in vars(env) if n.startswith('mm_')),"
        " 'static': env.mm_static()}))\n"
    )
    root = Path(msp_env.__file__).resolve().parents[3]
    out = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": str(root)},
        capture_output=True,
        text=True,
        check=True,
    )
    seen = json.loads(out.stdout)
    assert seen["names"] == [
        "mm_frames",
        "mm_mount_side",
        "mm_project",
        "mm_rays",
        "mm_scene",
        "mm_set_body",
        "mm_static",
        "mm_truth",
    ]
    # Nothing raises in the worker: a scene without a simulator answers with the error.
    assert set(seen["static"]) == {"error"}


def test_the_hooks_add_ruar1s_worker_calls():
    # --ruar1 with --msp: RUA-R1's harness reads the control state and captures a camera where the simulator is.
    code = (
        "import json\n"
        "from types import SimpleNamespace\n"
        "from pi_embodied_services.robots.libero import msp_hooks\n"
        "env = SimpleNamespace()\n"
        "msp_hooks.attach(env)\n"
        "print(json.dumps({'names': sorted(n for n in vars(env) if n.startswith('ruar1_')),"
        " 'control': env.ruar1_control()}))\n"
    )
    root = Path(msp_env.__file__).resolve().parents[3]
    out = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": str(root)},
        capture_output=True,
        text=True,
        check=True,
    )
    seen = json.loads(out.stdout)
    assert seen["names"] == ["ruar1_capture", "ruar1_control"]
    # As the other modes' calls: a failure is an answer, never an exception that would end the worker.
    assert set(seen["control"]) == {"error"}
