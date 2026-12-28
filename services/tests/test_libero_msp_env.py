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
import sys

import numpy as np
import pytest

from pi_embodied_services.robots.gym_bridge.adapters.clone import Refusal
from pi_embodied_services.robots.libero import env_server, msp_env
from pi_embodied_services.robots.libero.env_server import LiberoEnvFacade

NEAR, FAR = 0.01, 50.0
TASK = "pick up the cube"


class Service:
    """A stand-in MSP service with one LIBERO-like task: an arm that moves 0.05 m per unit of action, a camera
    0.7 m above a table looking straight down (depth 0.7 m everywhere, a marker in the top-left pixel), success
    once the arm is above z = 0.5. It keeps the protocol's refusals and a log of every call."""

    def __init__(self, horizon=10000, shape=(7,)):
        self.horizon, self.shape = horizon, shape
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
            "pos": np.array([0.0, 0.0, 0.2]),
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


def env(service=None, **kw):
    service = service or Service()
    return service, msp_env.MspLiberoEnv(
        service, suite="libero_spatial", task=3, seed=5, poll_s=0, **kw
    )


def test_a_suite_and_a_task_number_name_the_services_task():
    assert msp_env.task_id("libero_spatial", 0) == "libero-spatial-00"
    assert msp_env.task_id("libero_90", 89) == "libero-90-89"
    with pytest.raises(Refusal, match="libero_goal_swap"):
        msp_env.task_id("libero_goal_swap", 0)


def test_a_reset_is_a_new_run_with_the_seed_and_rlinfs_fifteen_idle_steps():
    service, e = env()
    obs, info = e.reset()
    run = service.runs["run-0"]
    assert (run["task"], run["seed"], run["step"]) == ("libero-spatial-03", 5, 15)
    assert all(np.array_equal(a, [0, 0, 0, 0, 0, 0, -1]) for a in run["actions"])
    assert info == {}
    assert obs["main_images"].shape == (1, 256, 256, 3)
    assert obs["states"].shape == (1, 8)
    assert e.task_descriptions == [TASK]
    e.reset()
    assert not run["open"] and service.runs["run-1"]["open"]
    e.env.close()
    assert not service.runs["run-1"]["open"] and service.closed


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
        RuntimeError, match="touch_state needs the simulator's own process"
    ):
        f._worker_call("touch_state", objects=False)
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


@pytest.mark.parametrize(
    "flags, named",
    [
        (["--touch"], "--touch"),
        (["--record-dir", "x", "--geometry"], "--record-dir, --geometry"),
        (["--setpoints", "--side-camera"], "--setpoints, --side-camera"),
        (["--ik", "http://127.0.0.1:1"], "--ik"),
    ],
)
def test_the_server_refuses_what_the_service_does_not_serve(
    flags, named, monkeypatch, capsys
):
    monkeypatch.setattr(sys, "argv", ["env_server", "--msp", "/nowhere/oxs", *flags])
    monkeypatch.delenv("LIBERO_TYPE", raising=False)
    monkeypatch.setattr(env_server, "pin_egl", lambda device: None)
    with pytest.raises(SystemExit):
        env_server.main()
    assert f"--msp does not serve {named}" in capsys.readouterr().err
