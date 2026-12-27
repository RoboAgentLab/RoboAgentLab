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

"""LIBERO's setpoints (`--setpoints`, robots/libero/setpoint.py) over a kinematic arm, no simulator: how a motion
ends, that it steps through the facade, and the state, pictures and words SPAR reads."""

from __future__ import annotations

import base64
import io
import sys
import types

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pi_embodied_services.components.manifest import load_manifest, self_check
from pi_embodied_services.robots.libero import setpoint
from pi_embodied_services.robots.libero.env_server import LiberoEnvFacade

ZERO = dict.fromkeys(("x", "y", "z", "roll", "pitch", "yaw", "width"), 0.0)
#: The robot's base: beside the world's origin and turned by 90 degrees, so that the frames differ.
BASE = np.array([-0.5, 0.1, 0.9])
BASE_ROT = Rotation.from_euler("z", 90, degrees=True).as_matrix()


@pytest.fixture(autouse=True)
def transform_utils(monkeypatch):
    """robosuite's quaternion helpers (xyzw), which CI does not install."""
    T = types.ModuleType("robosuite.utils.transform_utils")
    T.mat2quat = lambda m: Rotation.from_matrix(m).as_quat()
    T.quat2mat = lambda q: Rotation.from_quat(q).as_matrix()
    T.quat_multiply = lambda a, b: (
        Rotation.from_quat(a) * Rotation.from_quat(b)
    ).as_quat()
    T.quat_inverse = lambda q: Rotation.from_quat(q).inv().as_quat()
    T.quat2axisangle = lambda q: Rotation.from_quat(q).as_rotvec()
    for name in ("robosuite", "robosuite.utils"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "robosuite.utils.transform_utils", T)
    sys.modules["robosuite.utils"].transform_utils = T
    control = types.ModuleType("robosuite.utils.control_utils")
    control.opspace_matrices = lambda *_: pytest.fail("the arm's controller is coupled")
    monkeypatch.setitem(sys.modules, "robosuite.utils.control_utils", control)


class Scene:
    """The worker's simulator: a step moves the arm by the native action's 0.05 m and 0.5 rad, times ``follow``;
    below ``floor`` nothing moves down."""

    def __init__(self, floor=-1.0, follow=0.2, robosuite="1.4"):
        self.pos, self.rot = (
            np.array([0.0, 0.0, 0.3]),
            Rotation.from_euler("x", 180, degrees=True),
        )
        self.vel, self.ang = np.zeros(3), np.zeros(3)
        self.width, self.opening = 0.08, 1.0
        self.floor, self.follow = floor, follow
        self.updates = []
        joints = np.zeros(7)
        self.sim = types.SimpleNamespace(
            model=types.SimpleNamespace(
                body_name2id=lambda name: {"robot0_base": 0}[name],
                jnt_range=np.array([[-2.0, 2.0]] * 7),
            ),
            data=types.SimpleNamespace(
                body_xpos=[BASE],
                body_xmat=[BASE_ROT.reshape(-1)],
                qpos=joints,
                get_site_xvelp=lambda _: self.vel,
                get_site_xvelr=lambda _: self.ang,
            ),
        )
        owner = self

        class Gripper:
            @property
            def current_action(self):
                return [owner.opening]

        self.sim.data.get_site_xvelp = lambda site: {"tool": self.vel}[site]
        if robosuite == "1.4":
            named = {
                "gripper": Gripper(),
                "controller": types.SimpleNamespace(eef_name="tool", uncoupling=False),
            }
        else:
            arm = types.SimpleNamespace(ref_name="tool", uncoupling=False)
            named = {
                "gripper": {"right": Gripper()},
                "composite_controller": types.SimpleNamespace(
                    part_controllers={"right_gripper": object(), "right": arm}
                ),
            }
        self.robots = [
            types.SimpleNamespace(
                **named,
                _ref_joint_pos_indexes=list(range(7)),
                _ref_joint_indexes=list(range(7)),
            )
        ]

    def _get_observations(self, force_update=False):
        self.updates.append(force_update)
        return {
            "robot0_eef_pos": self.pos.copy(),
            "robot0_eef_quat": self.rot.as_quat(),
            "robot0_gripper_qpos": np.array([self.width / 2, -self.width / 2]),
        }

    def act(self, a):
        before = self.pos.copy()
        self.pos = before + a[:3] * 0.05 * self.follow
        self.pos[2] = max(self.pos[2], self.floor)
        self.vel = (self.pos - before) * 20
        turn = Rotation.from_rotvec(a[3:6] * 0.5 * self.follow)
        self.rot, self.ang = turn * self.rot, turn.as_rotvec() * 20
        self.opening = float(np.clip(self.opening - 0.25 * np.sign(a[6]), -1, 1))
        self.width = 0.04 * (self.opening + 1)


class Sim:
    """RLinf's LiberoEnv over one :class:`Scene`, its worker wrapped as main() wraps LIBERO's."""

    task_descriptions = ["put the left bowl on the right plate, left of the leftover"]

    def __init__(self, **scene):
        self.scene = Scene(**scene)
        self.worker = setpoint.on_worker(
            lambda: types.SimpleNamespace(env=self.scene)
        )()
        self.actions, self.ends_at = [], None
        self.workers = [self]

    @property
    def env(self):
        return self

    @property
    def current_raw_obs(self):
        return [self.scene._get_observations()]

    def env_call(self, name, args=(), kwargs=None, target="self"):
        return getattr(self.worker, name)(*args, **(kwargs or {}))

    def _out(self):
        image = np.zeros((1, 4, 4, 3), dtype=np.uint8)
        done = self.ends_at is not None and len(self.actions) >= self.ends_at
        obs = {
            "main_images": image,
            "wrist_images": image,
            "states": np.zeros((1, 8), dtype=np.float32),
        }
        return obs, {"episode": {"success_once": np.array([done])}}

    def reset(self):
        return self._out()

    def step(self, action):
        a = np.asarray(action, dtype=np.float64).reshape(7)
        self.actions.append(a)
        self.scene.act(a)
        obs, info = self._out()
        no = np.zeros(1, dtype=bool)
        return obs, np.zeros(1), no, no, info

    def render_camera(self, camera_name, height, width, depth):
        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        # Bright where the simulator's first row and column meet, a colour per camera.
        rgb[: height // 2, : width // 2, 0 if camera_name == "agentview" else 2] = 255
        return rgb


def facade(suite="libero_spatial", **scene):
    f = LiberoEnvFacade(Sim(**scene), meta={"suite": suite}, setpoints=True)
    f.reset()
    return f


def move(f, max_steps=100, **changes):
    return f._rpc["env.setpoint_delta"](**{**ZERO, **changes}, max_steps=max_steps)


def test_the_methods_are_served_only_with_the_flag():
    f = LiberoEnvFacade(Sim(), meta={})
    assert not [m for m in f._rpc if "setpoint" in m]
    assert f.get_env_meta()["setpoints"] is False
    assert facade().get_env_meta()["setpoints"] is True


def test_the_server_starts_with_the_flag():
    """The start's check of every served method against the manifest."""
    self_check(facade(), load_manifest("libero"), lambda _c: False)


def test_a_change_is_carried_out_in_the_base_frame_until_the_arm_is_at_rest():
    f = facade()
    arm = f._env.scene
    before = f.setpoint_state()["state"]
    r = move(f, x=4.0, y=-2.0, z=3.0, yaw=0.3)
    assert r["outcome"] == "reached"
    # The base is turned by 90 degrees: its +x is the world's +y, its +y the world's -x.
    np.testing.assert_allclose(arm.pos, [0.02, 0.04, 0.33], atol=0.003)
    after = r["observation"]["state"]
    for name, change in (("x", 4.0), ("y", -2.0), ("z", 3.0)):
        assert after["arm"][name] - before["arm"][name] == pytest.approx(
            change, abs=0.35
        )
    assert after["arm"]["yaw"] - before["arm"]["yaw"] == pytest.approx(0.3, abs=0.03)
    assert r["steps_used"] == len(f._env.actions) > 1
    # The arm follows on its own steps only: the last of them left it at rest.
    assert np.linalg.norm(arm.vel) < 0.03


@pytest.mark.parametrize("robosuite", ["1.4", "1.5"])
def test_both_robosuite_versions_name_the_arm_and_the_gripper(robosuite):
    r = move(facade(robosuite=robosuite), x=2.0, width=-1.0)
    assert r["outcome"] == "reached"
    assert r["observation"]["state"]["gripper"]["width"] == 0.0


def test_no_change_still_takes_one_step():
    f = facade()
    assert (move(f)["outcome"], len(f._env.actions)) == ("reached", 1)
    np.testing.assert_allclose(f._env.actions[0], np.zeros(7), atol=1e-6)


def test_something_in_the_way_stops_the_motion_where_the_arm_is():
    f = facade(floor=0.28)
    r = move(f, z=-10.0)
    assert r["outcome"] == "stopped" and r["steps_used"] < 40
    assert f._env.scene.pos[2] == pytest.approx(0.28)


def test_the_gripper_opens_and_closes_fully_by_the_sign():
    f = facade()
    r = move(f, width=-0.1)
    assert (
        r["outcome"] == "reached"
        and r["observation"]["state"]["gripper"]["width"] == 0.0
    )
    assert {a[6] for a in f._env.actions} <= {1.0, 0.0} and f._grip == 1.0
    n = len(f._env.actions)
    move(f, x=1.0)
    assert {a[6] for a in f._env.actions[n:]} == {0.0} and f._grip == 1.0, (
        "0 leaves it closed"
    )
    r = move(f, width=0.1)
    assert r["observation"]["state"]["gripper"]["width"] == 8.0 and f._grip == -1.0
    move(f, x=1.0)
    assert f._grip == -1.0, "and open"


def test_the_step_limit_and_a_stop_end_a_motion():
    f = facade()
    r = move(f, max_steps=3, x=20.0)
    assert (r["outcome"], r["steps_used"]) == ("timeout", 3)
    f.stop_requested = lambda: len(f._env.actions) >= 5
    r = move(f, x=20.0)
    assert (r["outcome"], r["steps_used"], r["cancelled"]) == ("cancelled", 2, True)


def test_a_motion_that_arrives_on_its_last_step_is_reached():
    f = facade()
    n = move(f, x=2.0)["steps_used"]
    assert move(facade(), max_steps=n, x=2.0)["outcome"] == "reached"
    assert move(facade(), max_steps=n - 1, x=2.0)["outcome"] == "timeout"


def test_the_task_done_ends_the_motion_and_the_observations():
    f = facade()
    f._env.ends_at = 2
    r = f._rpc["env.setpoint_delta"](**{**ZERO, "x": 5.0}, tool_call=True)
    assert r["terminated"] and r["outcome"] == "ended" and "observation" not in r
    assert len(r["transitions"]) == r["steps_used"] == 2
    assert move(f, x=5.0)["steps_used"] == 0 and len(f._env.actions) == 2


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "1", None, True])
def test_a_change_that_is_no_finite_number_moves_nothing(bad):
    f = facade()
    with pytest.raises(ValueError, match="arm.y must be a finite number"):
        move(f, y=bad)
    assert not f._env.actions


def test_the_state_is_rounded_and_measured_again_after_a_motion():
    f = facade()
    updates = f._env.scene.updates
    updates.clear()
    s = f.setpoint_state()["state"]
    # World (0, 0, 0.3) from a base at (-0.5, 0.1, 0.9) turned by 90 degrees.
    assert s["arm"]["x"] == -10.0 and s["arm"]["y"] == -50.0 and s["arm"]["z"] == -60.0
    assert s["gripper"] == {"width": 8.0}
    assert list(s) == ["arm", "gripper"]
    assert list(s["arm"]) == ["x", "y", "z", "roll", "pitch", "yaw"]
    assert abs(s["arm"]["roll"]) == 3.14 and s["arm"]["yaw"] == -1.57
    assert updates == [False]
    move(f)
    assert True in updates


def test_the_pictures_are_turned_and_the_words_with_them():
    from PIL import Image

    r = facade().setpoint_state()
    assert list(r["frames"]) == ["agentview", "wrist"]
    for name, channel in (("agentview", 0), ("wrist", 2)):
        img = Image.open(io.BytesIO(base64.b64decode(r["frames"][name])))
        assert (img.format, img.size) == ("JPEG", (512, 512))
        px = np.asarray(img)
        assert px[500, 500, channel] > 200 and px[10, 10].max() < 40
        assert px[10, 500].max() < 40 and px[500, 10].max() < 40
    assert (
        r["instruction"]
        == "put the right bowl on the left plate, right of the leftover"
    )
    assert r["environment"] == setpoint.ENVIRONMENT


@pytest.mark.parametrize(
    "suite, budget",
    [
        ("libero_spatial", 220),
        ("libero_10", 520),
        ("other", 300),
        # LIBERO-Pro's perturbations: the base suite's.
        ("libero_spatial_swap", 220),
        ("libero_10_task", 520),
        ("libero_100", 300),
    ],
)
def test_the_step_budget_is_the_suites(suite, budget):
    assert facade(suite).setpoint_state()["step_budget"] == budget


def test_a_failure_in_the_worker_is_an_error_and_not_a_dead_worker():
    f = facade()
    f._env.scene.robots = []
    with pytest.raises(RuntimeError, match="setpoint_begin failed in the env worker"):
        move(f, x=1.0)


def test_a_task_without_init_states_says_so(monkeypatch):
    """Four of RLinf/LIBERO-PRO's init-state files are empty."""
    import types

    from pi_embodied_services.robots.libero import env_server

    suite = types.SimpleNamespace(
        get_task_init_states=lambda t: [[0.0]] * (0 if t else 2)
    )
    mods = {
        "rlinf": {},
        "rlinf.envs": {},
        "rlinf.envs.libero": {},
        "rlinf.envs.libero.libero_env": {"LiberoEnv": object},
        "rlinf.envs.libero.utils": {
            "benchmark": types.SimpleNamespace(get_benchmark=lambda name: lambda: suite)
        },
    }
    for name, attrs in mods.items():
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(__import__("sys").modules, name, m)
    with pytest.raises(RuntimeError, match="libero_10_task task 1: .*--libero-config"):
        env_server.make_env(1, 0, "libero_10_task")
