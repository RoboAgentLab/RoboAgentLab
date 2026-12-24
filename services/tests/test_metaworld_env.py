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

"""Metaworld env server helpers with a mock simulator: the task table, success handling,
the workspace refusal and the ground-truth names."""

from __future__ import annotations

import math
import re
from types import SimpleNamespace

import numpy as np
import pytest

from pi_embodied_services.robots.metaworld import env_server as mw


def test_task_table_is_mt50_with_the_ml45_split():
    assert len(mw.TASKS) == 50
    assert len(set(mw.TASKS)) == 50
    assert all(t.endswith("-v3") for t in mw.TASKS)
    assert len(mw.ML45_TEST) == 5 and len(mw.ML45_TRAIN) == 45
    assert set(mw.ML45_TRAIN) | set(mw.ML45_TEST) == set(mw.TASKS)
    assert mw.instruction("reach-v3").startswith("Move the gripper")
    with pytest.raises(ValueError, match="unknown Metaworld task 'reach-v9'"):
        mw.instruction("reach-v9")


def test_the_vla_prompts_cover_mt50_and_vla_obs_is_rlinfs_policy_input():
    # RLinf's training prompts, one per task, kept apart from the planner's instructions.
    assert list(mw.VLA_INSTRUCTIONS) != [] and set(mw.VLA_INSTRUCTIONS) == set(mw.TASKS)
    assert mw.VLA_INSTRUCTIONS["reach-v3"] != mw.instruction("reach-v3")
    f = _facade()
    f.reset()
    sizes = []
    frame = np.zeros((mw.VLA_IMAGE, mw.VLA_IMAGE, 3), dtype=np.uint8)
    f._render = lambda camera, h, w, depth=False: sizes.append((camera, h, w)) or frame
    o = f.vla_obs()
    assert sizes == [("agentview", 480, 480)]
    assert o["image"].shape == (480, 480, 3) and o["image"].dtype == np.uint8
    # The first four observation values: the hand's xyz and the gripper opening.
    assert o["state"].dtype == np.float32
    assert o["state"].tolist() == pytest.approx([0.0, 0.6, 0.2, 1.0])
    assert o["instruction"] == mw.VLA_INSTRUCTIONS["reach-v3"]
    assert "env.vla_obs" in f._readonly_methods


def test_the_vla_image_is_the_camera_rlinf_renders():
    # RLinf (and LeRobot's metaworld_mt50) render Metaworld's camera 2 moved to
    # [0.75, 0.075, 0.7] and turn the image 180 degrees: that is corner4, the agentview.
    env_dict = pytest.importorskip("metaworld.env_dict")
    mujoco = pytest.importorskip("mujoco")
    m = env_dict.ALL_V3_ENVIRONMENTS["reach-v3"](render_mode=None).model
    cam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, mw.CAMERAS["agentview"])
    assert m.cam_pos[cam].tolist() == pytest.approx([0.75, 0.075, 0.7])
    assert m.cam_quat[cam].tolist() == pytest.approx(m.cam_quat[2].tolist())
    assert m.cam_fovy[cam] == m.cam_fovy[2]
    assert "agentview" in mw.ROTATED_VIEWS


def test_task_table_matches_the_installed_metaworld():
    env_dict = pytest.importorskip("metaworld.env_dict")
    assert list(env_dict.ALL_V3_ENVIRONMENTS) == mw.TASKS
    assert list(env_dict.ML45_V3["test"]) == mw.ML45_TEST


def test_target_colours_in_the_instructions_are_the_goal_sites_colours():
    # The planner finds the target by the colour the instruction names: it must be the colour
    # the goal site renders in.
    env_dict = pytest.importorskip("metaworld.env_dict")
    mujoco = pytest.importorskip("mujoco")
    checked = 0
    for task, text in mw.INSTRUCTIONS.items():
        said = re.search(r"\b(red|green|blue) target\b", text)
        if said is None:
            continue
        model = env_dict.ALL_V3_ENVIRONMENTS[task]().model
        site = next(
            i
            for n in ("mug_goal", "goal")
            if (i := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, n)) >= 0
        )
        shown = ("red", "green", "blue")[int(np.argmax(model.site_rgba[site][:3]))]
        assert said.group(1) == shown, (
            f"{task}: says {said.group(1)} target, the goal site is {shown}"
        )
        checked += 1
    assert checked == 18


class _Env:
    """A Metaworld-like env: the hand follows the action at 1 cm per unit, the gripper pads
    close over 5 steps, success when the TCP is within 2 cm of ``goal``."""

    def __init__(self, goal, low=(-0.2, 0.5, 0.05), high=(0.2, 0.75, 0.3)):
        self.goal = np.asarray(goal, dtype=np.float64)
        self.mocap_low = np.asarray(low, dtype=np.float64)
        self.mocap_high = np.asarray(high, dtype=np.float64)
        self.hand = np.array([0.0, 0.6, 0.2])
        self.width = 1.0
        self.data = SimpleNamespace(mocap_pos=np.array([self.hand + [0, 0, 0.045]]))
        self.model = None
        self._target_pos = self.goal
        self.seeds: list[int] = []
        self.resets = 0

    @property
    def tcp_center(self):
        return self.hand.copy()

    def get_body_com(self, name):
        side = -1 if name == "leftpad" else 1
        return self.hand + [side * self.width * 0.047, 0, 0]

    def seed(self, s):
        self.seeds.append(s)

    def reset(self):
        self.resets += 1
        self.hand = np.array([0.0, 0.6, 0.2])
        self.width = 1.0
        return self._obs(), {}

    def _obs(self):
        obs = np.zeros(39)
        obs[:3] = self.hand
        obs[3] = self.width
        return obs

    def step(self, a):
        a = np.clip(np.asarray(a, dtype=np.float64), -1, 1)
        self.hand = np.clip(self.hand + a[:3] * 0.01, self.mocap_low, self.mocap_high)
        self.data.mocap_pos = np.array([self.hand + [0, 0, 0.045]])
        self.width = float(np.clip(self.width - 0.2 * a[3], 0.0, 1.0))
        d = float(np.linalg.norm(self.hand - self.goal))
        info = {"success": float(d < 0.015), "obj_to_target": d, "grasp_success": 0.0}
        return self._obs(), 1.0 - d, False, False, info

    def close(self):
        pass


def _facade(goal=(0.1, 0.7, 0.2)):
    f = object.__new__(mw.MetaworldEnvFacade)
    mw.BaseEnvFacade.__init__(f)
    f._env = _Env(goal)
    f._seed = 7
    f._view_size = 4
    f._renderers = {}
    f._obs = np.zeros(39)
    f._info = {}
    f._success_once = False
    f._gripper_effort = mw.OPEN
    f._closed = False
    f._box = None
    f._meta = {"task": "reach-v3", "seed": 7}
    f._mm_setup()
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    f._render = lambda camera, h, w, depth=False: frame
    return f


def test_reset_seeds_the_env_and_the_global_rngs_and_opens_the_gripper():
    f = _facade()
    obs, info = f.reset()
    assert f._env.seeds == [7]
    a = np.random.random()
    f.reset(seed=7)
    assert np.random.random() == a, "the global numpy RNG is restored by the seed"
    assert f._env.seeds == [7, 7]
    assert obs["tcp_pos"].tolist() == pytest.approx([0.0, 0.6, 0.2])
    assert obs["gripper_width"] == pytest.approx(0.094)
    assert f._gripper_effort == mw.OPEN
    assert f.get_env_meta()["workspace"]["max"] == pytest.approx([0.2, 0.75, 0.255])


def test_success_is_the_envs_flag_and_latches_as_success_once():
    f = _facade(goal=(0.0, 0.6, 0.15))
    f.reset()
    r = f.move_delta([0, 0, -0.04])
    assert r["ok"] is True
    assert r["info"]["success"] is True and r["info"]["success_once"] is True
    assert r["steps_used"] == 4, "the servo stops at success"
    assert f.state()["success"] is True
    # The env's flag follows the state; the latch stays.
    f._env.goal = np.array([1.0, 1.0, 1.0])
    f.move_delta([0, 0, 0.05])
    assert f.state()["success"] is False and f.state()["success_once"] is True
    # step / chunk_step report success as terminated; chunk_step stops there.
    f.reset()
    f._env.goal = np.array([0.0, 0.6, 0.15])
    _obs, _rew, term, _trunc, info = f.step([0, 0, -1, -1])
    assert term is False and info["success"] is False
    frames, rews, terms, _truncs, info = f.chunk_step(
        [[0, 0, -1, -1]] * 10, return_all_frames=True
    )
    assert terms.tolist() == [False, False, True]
    assert len(frames) == 3 and len(rews) == 3
    assert info["success"] is True


def test_move_delta_refuses_long_moves_and_targets_outside_the_workspace_box():
    f = _facade()
    f.reset()
    with pytest.raises(ValueError, match="limit is 0.2 m per call"):
        f.move_delta([0.3, 0, 0])
    with pytest.raises(ValueError, match="outside the workspace box"):
        f.move_delta([0, 0.19, 0])
    assert f._env.tcp_center.tolist() == pytest.approx([0.0, 0.6, 0.2]), (
        "nothing commanded"
    )
    with pytest.raises(ValueError, match="gripper must be"):
        f.move_delta([0, 0, 0], "shut")
    # 0.8 - 0.6 is a little more than 0.2: a move exactly at the limit is taken.
    assert f.move_delta([0.8 - 0.6, 0, 0])["final_error_m"] < 0.01
    f.move_delta([-0.2, 0, 0])
    # The fingers settle first (GRIPPER_STEPS), then 5 steps of 1 cm, then one settle step
    # (the mock hand tracks the mocap exactly).
    r = f.move_delta([0.05, 0, 0], "close")
    assert r["gripper"] == "close" and r["steps_used"] == mw.GRIPPER_STEPS + 5 + 1
    assert r["final_tcp_pos"] == pytest.approx([0.05, 0.6, 0.2])
    assert r["gripper_width"] == pytest.approx(0.0)
    assert len(r["frames"]) == r["steps_used"]
    # The gripper command persists across moves; set_gripper changes it in place.
    r = f.move_delta([0, 0.02, 0])
    assert r["gripper"] == "close" and math.isclose(r["final_error_m"], 0, abs_tol=1e-6)
    r = f.set_gripper(close=False)
    assert r["gripper"] == "open"
    assert r["steps_used"] == mw.GRIPPER_STEPS, "no settle: the arm never moved"
    assert r["moved_m"] == pytest.approx([0, 0, 0])


def test_every_motion_frame_carries_the_env_action_it_applied_and_its_success():
    """The Flywheel recorder's per-step row: the ``[dx, dy, dz, gripper]`` of each control
    step, clipped to [-1, 1], and the env's success after it."""
    f = _facade(goal=(0.0, 0.6, 0.15))
    f.reset()
    r = f.move_delta([0, 0, -0.04], "close")
    actions = np.stack([fr["action"] for fr in r["frames"]])
    assert actions.dtype == np.float32 and actions.shape == (r["steps_used"], 4)
    assert (np.abs(actions) <= 1).all() and (actions[:, 3] == mw.CLOSE).all()
    assert (actions[: mw.GRIPPER_STEPS, :3] == 0).all(), (
        "the arm holds while the fingers close"
    )
    assert actions[mw.GRIPPER_STEPS, 2] == pytest.approx(-1.0)
    assert [fr["success"] for fr in r["frames"]][-1] is True
    assert not any(fr["success"] for fr in r["frames"][:-1])


def test_a_retreat_lifts_through_the_success_and_any_other_move_ends_at_it():
    """The units verifier's lift before its check: the env's success holds while the hand
    is at the goal, and a move ends at a step that reports it."""
    f = _facade(goal=(0.0, 0.6, 0.15))
    f.reset()
    f.move_delta([0, 0, -0.05])
    f.move_delta([0, 0, -0.01])
    assert f.state()["success"] is True
    assert f._env.tcp_center[2] == pytest.approx(0.15)
    # A lift from the goal ends at its first control step: 1 cm of the 6.
    r = f.move_delta([0, 0, 0.06])
    assert r["steps_used"] == 1 and r["frames"][0]["success"] is True
    assert r["moved_m"] == pytest.approx([0, 0, 0.01])
    f.move_delta([0, 0, -0.01])
    # The retreat runs every step: 6 of 1 cm, then one settle step.
    r = f.move_delta([0, 0, 0.06], retreat=True)
    assert r["steps_used"] == 6 + 1
    assert r["moved_m"] == pytest.approx([0, 0, 0.06]) and r["gripper"] == "open"
    assert f._env.tcp_center[2] == pytest.approx(0.21)
    assert [fr["success"] for fr in r["frames"]][:2] == [True, False]
    assert all(fr["action"][3] == mw.OPEN for fr in r["frames"])
    assert r["info"]["success"] is False and r["info"]["success_once"] is True
    assert r["ok"] is True, "the place it reached, not the success it left"

    # A lift that enters the success on its way runs on too (a plain move ends there),
    # as the served method.
    def below():
        f._env.hand = np.array([0.0, 0.6, 0.11])
        f._env.data.mocap_pos = np.array([f._env.hand + [0, 0, 0.045]])

    below()
    assert f.move_delta([0, 0, 0.06])["steps_used"] == 3
    below()
    r = f._rpc["env.move_delta"]([0, 0, 0.06], retreat=True)
    assert [fr["success"] for fr in r["frames"]][:6] == [False, False] + [True] * 3 + [
        False
    ]
    assert r["moved_m"] == pytest.approx([0, 0, 0.06])
    # Straight up and without a gripper command, or nothing is commanded.
    f.move_delta([0, 0, -0.06])
    start = f._env.tcp_center[2]
    for bad in ([0.01, 0, 0.02], [0, -0.01, 0.02], [0, 0, 0], [0, 0, -0.02]):
        with pytest.raises(ValueError, match="a retreat lifts straight up"):
            f.move_delta(bad, retreat=True)
    for grip in ("open", "close"):
        with pytest.raises(ValueError, match="a retreat lifts straight up"):
            f.move_delta([0, 0, 0.02], grip, retreat=True)
    assert f._env.tcp_center[2] == pytest.approx(start)
    # The limits hold for it, and a stop ends it.
    with pytest.raises(ValueError, match="limit is 0.2 m per call"):
        f.move_delta([0, 0, 0.3], retreat=True)
    with pytest.raises(ValueError, match="outside the workspace box"):
        f.move_delta([0, 0, 0.15], retreat=True)
    f._active_generation = f._stop_generation
    f.request_stop()
    r = f.move_delta([0, 0, 0.06], retreat=True)
    assert r["cancelled"] is True and f._env.tcp_center[2] == pytest.approx(start)


def test_stop_cancels_a_move_between_control_steps():
    f = _facade()
    f.reset()
    # As in a served call: the stop arrives after the call was received.
    f._active_generation = f._stop_generation
    f.request_stop()
    r = f.move_delta([0.05, 0, 0])
    assert r["cancelled"] is True and r["steps_used"] == 1
    assert f._env.tcp_center.tolist() == pytest.approx([0.0, 0.6, 0.2])


class _Body:
    def __init__(self, i, name):
        self.id, self.name = i, name


def test_ground_truth_names_are_the_non_robot_bodies_plus_the_goal():
    names = [
        "world",
        "right_arm_base_link",
        "right_l0",
        "hand",
        "rightpad",
        "mocap",
        "obj",
        "peg",
        "tableTop",
    ]
    parent = [0, 0, 1, 2, 3, 0, 0, 0, 0]

    def body(key):
        if isinstance(key, int):
            return _Body(key, names[key])
        return _Body(names.index(key), key)

    model = SimpleNamespace(nbody=len(names), body=body, body_parentid=parent)
    assert mw.object_bodies(model) == ["obj", "peg", "tableTop"]


def test_code_api_is_the_manifest_over_the_facades_rpc_methods():
    """`code.api` comes from manifests/metaworld.json: the low tier is the closed-loop set and
    perception, raw the steps, `privileged` the simulator's ground truth; every primitive's
    method is a registered RPC of the facade."""
    f = _facade()
    f._manifest_ready()
    names = lambda tier: [p["name"] for p in f.code_api.describe(tier)["primitives"]]  # noqa: E731
    assert names("low") == [
        "get_task_language",
        "state",
        "get_camera_meta",
        "back_project",
        "move_delta",
        "set_gripper",
        "render_camera",
    ]
    assert names("raw") == ["step", "chunk_step"]
    assert names("privileged")[-1] == "ground_truth_poses"
    for p in f.code_api.describe(None)["primitives"]:
        assert p["method"] in f._rpc
    assert f.code_api.resolve("move_delta", {"delta_xyz": [0, 0, 0.01]}, "low") == (
        "env.move_delta",
        {"delta_xyz": [0, 0, 0.01]},
    )
    # A program cannot make its move the verifier's lift: the manifest does not declare it.
    with pytest.raises(ValueError, match="retreat"):
        f.code_api.resolve(
            "move_delta", {"delta_xyz": [0, 0, 0.01], "retreat": True}, "low"
        )
    with pytest.raises(ValueError, match="not a primitive"):
        f.code_api.resolve("teleport", {}, "low")


def test_camera_meta_is_opencv_from_mujocos_fovy_and_frame():
    model = SimpleNamespace(
        camera=lambda name: _Body(0, name), cam_fovy=np.array([90.0])
    )
    data = SimpleNamespace(
        cam_xmat=np.array([np.eye(3).reshape(-1)]), cam_xpos=np.array([[1.0, 2.0, 3.0]])
    )
    m = mw.camera_meta(model, data, "corner4", 256, 256)
    assert m["intrinsic_K"][0][0] == pytest.approx(128.0)
    assert m["intrinsic_K"][0][2] == 128 and m["intrinsic_K"][1][2] == 128
    r = np.asarray(m["extrinsic_cam2world"])
    assert r[:3, 3].tolist() == [1.0, 2.0, 3.0]
    # MuJoCo looks along -z with y up; OpenCV along +z with y down.
    assert r[:3, :3].tolist() == np.diag([1.0, -1.0, -1.0]).tolist()
    # A view turned 180 degrees is the camera rolled half a turn about its optical axis.
    m = mw.camera_meta(model, data, "corner4", 256, 256, rotated=True)
    assert (
        np.asarray(m["extrinsic_cam2world"])[:3, :3].tolist()
        == np.diag([-1.0, 1.0, -1.0]).tolist()
    )


@pytest.mark.parametrize("task", ["push-v3", "hammer-v3", "drawer-open-v3"])
def test_the_real_simulator_repeats_itself_after_a_restore(task):
    """What ``rehearse`` rests on: after a snapshot is put back, the same actions give the same
    observations, rewards, metrics and MuJoCo state, bit for bit, whatever ran in between."""
    pytest.importorskip("metaworld.env_dict")
    f = mw.MetaworldEnvFacade(task=task, seed=3)
    f._render = lambda camera, h, w, depth=False: np.zeros((4, 4, 3), np.uint8)
    f.reset()
    actions = np.random.default_rng(1).uniform(-1, 1, (90, 4))
    actions[:, 2] -= 0.4  # down, to where things are touched

    def roll(rows) -> list:
        out = []
        for a in rows:
            rew, term, _, info = f._step(a)
            data = f._env.data
            out.append(
                (rew, term, dict(info), f._steps)
                + tuple(x.tobytes() for x in (f._obs, data.qpos, data.qvel, data.xpos))
            )
        return out

    roll(actions[:30])
    saved = f._snapshot()
    pack = {k: v.copy() for k, v in f._pack().items() if hasattr(v, "copy")}
    first = roll(actions[30:])
    f._restore(saved)
    now = f._pack()
    assert all(np.array_equal(now[k], v) for k, v in pack.items())
    roll(-actions[30:60])  # another branch
    f._restore(saved)
    assert roll(actions[30:]) == first


@pytest.mark.parametrize("task", ["drawer-open-v3", "window-open-v3", "faucet-open-v3"])
def test_the_real_reset_shows_the_scene_where_the_episode_has_it(task):
    """The poses the first views and the ground truth are made from are those of the first step,
    and recomputing them leaves the episode as Metaworld's reset alone starts it."""
    pytest.importorskip("metaworld.env_dict")

    def start(settle: bool):
        f = mw.MetaworldEnvFacade(task=task, seed=1)
        f._render = lambda camera, h, w, depth=False: np.zeros((4, 4, 3), np.uint8)
        if not settle:
            f._settle_poses = lambda: None
        f.reset()
        poses = f.ground_truth_poses()["poses"]
        seen = []
        for a in np.random.default_rng(1).uniform(-1, 1, (40, 4)):
            f._step(a)
            seen.append(f._env.data.qpos.tobytes() + f._obs.tobytes())
            if len(seen) == 1:
                after = f.ground_truth_poses()["poses"]
        moved = max(
            np.linalg.norm(np.subtract(poses[k]["pos"], after[k]["pos"])) for k in poses
        )
        return moved, seen

    moved, seen = start(True)
    assert moved < 0.005
    stale, alone = start(False)
    assert stale > 0.03, (
        "Metaworld refreshes the poses itself now: _settle_poses can go"
    )
    assert seen == alone
