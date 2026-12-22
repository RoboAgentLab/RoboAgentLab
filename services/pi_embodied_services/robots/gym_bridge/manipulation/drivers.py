"""Adapters own native action units. Coordinates in the GUI are world metres and gripper openness is 0..1."""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from pi_embodied_services.robots.gym_bridge.env_server import (
    GymBridgeFacade,
    gym_module,
    make_env,
)

from .feedback import FingerImpact


@dataclass
class Target:
    xyz: np.ndarray
    opening: float
    angles: np.ndarray | None = None
    rotate: np.ndarray | None = None


class Driver:
    engine = "MuJoCo"
    sides = ("arm",)
    grips = True
    rotates = False
    joints = False
    view = (125.0, -34.0)
    distance = 1.12
    contact_bodies = ()
    impact = None
    steps = 0
    after_step = None
    budget = 6
    tolerance = 0.0008
    waypoint_spacing = 0.06
    reward = None
    ended = False
    success = None
    # Whether any step of this episode reported success. Tasks that do not end on success can lose it again.
    succeeded = False
    native_limit = None
    within_budget = None

    def __init__(self, profile, seed):
        self.succeeded = False
        self.profile = profile
        self.seed = seed
        self.task = profile["task"]
        self.reset(seed)

    def reset(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        self._open(seed)
        self.openings = {
            side: float(np.clip(self.gap(side), 0.0, 1.0)) for side in self.sides
        }

    def gym_environment(self, env):
        """Only replace Gym's outer clock. Keep all inner termination conditions."""
        gym = gym_module()
        if gym is None or type(env) is not gym.wrappers.TimeLimit:
            return env
        spec = env.spec
        if spec is None or not spec.max_episode_steps:
            return env
        self.native_limit = int(spec.max_episode_steps)
        # A native step may be one of several servo ticks in one key press.
        # Practice renews the budget without ever stepping a truncated env.
        return env.env if self.profile.get("interactive") else env

    def time_budget(self):
        size = self.native_limit
        if not size:
            return None
        adaptive = bool(self.profile.get("interactive"))
        extra = max(0, self.steps - size)
        # At the boundary reserve the next window only for a live episode.
        used = max(0, self.steps - int(self.ended))
        window = max(500, size) if adaptive else size
        return {
            "adaptive": adaptive,
            "native": size,
            "limit": window * (1 + used // window) if adaptive else size,
            "extra": extra,
            "successWithinLimit": self.within_budget,
        }

    def state(self, side):
        orientation = self.orientation(side)
        return {
            "xyz": self.position(side).tolist(),
            "basis": orientation.tolist() if orientation is not None else None,
            "opening": float(np.clip(self.gap(side), 0.0, 1.0)),
            "targetOpening": self.openings[side],
            "q": self.q(side).tolist(),
            "ranges": self.ranges(side).tolist() if self.joints else [],
        }

    def targets(self):
        return {
            s: Target(self.position(s).copy(), self.openings[s]) for s in self.sides
        }

    def stop_requested(self):
        return False

    def move(self, targets):
        if self.ended:
            raise ValueError("Episode over. Reset first.")
        changed = {s for s in targets if self.openings[s] != targets[s].opening}
        # Only explicit joint goals use a joint tolerance. For a Cartesian
        # command, an IK solution is intermediate. Check the measured tip.
        joints = {side for side, t in targets.items() if t.angles is not None}
        self.prepare(targets)
        previous = self.openings.copy()
        for s, t in targets.items():
            self.openings[s] = t.opening
        for i in range(self.budget):
            if self.stop_requested():
                if i == 0:
                    self.openings.update(previous)
                raise ValueError("Motion cancelled. Observe the current pose.")
            self.tick(targets, i)
            self.steps += 1
            if self.success:
                self.succeeded = True
            if self.native_limit and self.steps <= self.native_limit:
                if self.within_budget is not True:
                    self.within_budget = self.success
            if self.after_step is not None:
                self.after_step()
            if self.ended:
                break
            if i >= 1 and all(
                (
                    np.linalg.norm(self.q(s) - t.angles) < 0.01
                    if s in joints
                    else np.linalg.norm(self.position(s) - t.xyz) < self.tolerance
                )
                and (s not in changed or abs(self.gap(s) - t.opening) < 0.04)
                and t.rotate is None
                for s, t in targets.items()
            ):
                break
        for s in self.sides:
            if not np.all(np.isfinite(np.r_[self.position(s), self.q(s), self.gap(s)])):
                raise RuntimeError("Non-finite state from native control")

    def prepare(self, targets):
        """Position-controlled arms solve IK once for a complete gesture."""

    def images(self):
        return {}

    def orientation(self, side):
        return None

    def objects(self):
        return {}

    def ranges(self, side):
        return self.model.jnt_range[: len(self.q(side))]

    def close(self):
        self.env.close()


class GymDriver(Driver):
    extra = {}
    rule = "auto"

    def _open(self, seed):
        def capture(*args):
            self.native = self.gym_environment(make_env(*args))
            self.arm = self.native.unwrapped
            return self.native

        self.env = GymBridgeFacade(
            env=self.task,
            imports=[self.registration],
            seed=seed,
            kwargs=self.extra,
            render=False,
            success=self.rule,
            make=capture,
        )
        self.model, self.data = self.arm.model, self.arm.data

    def send(self, control):
        _, self.reward, done, timeout, _ = self.env.step(
            np.clip(
                control, self.native.action_space.low, self.native.action_space.high
            ).tolist()
        )
        self.ended = done or timeout
        verdict = self.env.verdict()
        self.success = verdict["success"] if verdict["known"] else None

    def position(self, side):
        return self.data.site(self.site).xpos

    def orientation(self, side):
        return self.data.site(self.site).xmat.reshape(3, 3)

    def q(self, side):
        return self.data.qpos[:7]


class Franka(GymDriver):
    registration = "panda_mujoco_gym"
    site = "ee_center_site"
    focus = (0.52, 0.0, 0.12)
    table = 0.0
    contact_bodies = (("left_finger",), ("right_finger",))
    distance = 0.99
    budget = 4

    def _open(self, seed):
        super()._open(seed)
        # We render RGB-D ourselves. Run the native Panda hook once per reset
        # so the visible sphere follows the same sampled goal used for scoring.
        self.arm._render_callback()
        if not np.allclose(self.data.site("target").xpos, self.arm.goal, atol=1e-6):
            raise RuntimeError("Panda goal marker does not match the sampled goal")
        self.grips = not self.arm.block_gripper
        if not self.grips:
            self.impact = FingerImpact(
                self.arm._mujoco, self.model, self.contact_bodies
            )
            self.arm._mujoco = self.impact

    def gap(self, side):
        return float(np.asarray(self.arm.get_fingers_width()).item()) / 0.08

    def tick(self, targets, i):
        t = targets["arm"]
        err = t.xyz - self.position("arm")
        # A fresh integral for each jog offsets load-dependent weld error. Keep
        # it small near contact and discard it at the next operator command.
        self.trim = (
            np.clip(self.trim + 0.8 * err, -0.0025, 0.0025) if i else np.zeros(3)
        )
        xyz = (err + self.trim) / 0.05
        self.send(
            np.r_[xyz, 0.4 * (t.opening - self.gap("arm"))] if self.grips else xyz
        )

    def objects(self):
        return {
            "object": self.data.body("obj").xpos.tolist(),
            "goal": self.arm.goal.tolist(),
        }


class Xarm(GymDriver):
    registration = "gym_xarm"
    extra = {"obs_type": "state"}
    site = "grasp"
    focus = (1.41, 0.25, 0.75)
    table = 0.545
    contact_bodies = (("left_finger", "right_hand"), ("right_finger", "left_hand"))
    budget = 18

    def gap(self, side):
        return 1 - self.data.joint("drive_joint").qpos[0] / 0.85

    def tick(self, targets, i):
        t = targets["arm"]
        # The native weld advances only a fraction of its target per tick.
        xyz = 3.0 * (t.xyz - self.position("arm")) * self.arm.n_substeps
        self.send(np.r_[xyz, np.clip((self.gap("arm") - t.opening) * 3.0, -1.0, 1.0)])

    def objects(self):
        return {"object": self.data.body("object").xpos.tolist()}


class Hil(GymDriver):
    registration = "gym_hil"
    site = "pinch"
    focus = (0.34, 0, 0.22)
    table = 0.0
    contact_bodies = (
        ("left_pad", "left_silicone_pad"),
        ("right_pad", "right_silicone_pad"),
    )
    budget = 8
    # This native 100-step task clips every delta to 35 mm per tick.
    waypoint_spacing = 0.13
    rule = "info:succeed"
    distance = 1.1

    def gap(self, side):
        return 1 - self.data.joint("right_driver_joint").qpos[0] / 0.8

    def tick(self, targets, i):
        t = targets["arm"]
        # The base env consumes metres. Its rotation slots are ignored upstream.
        xyz = np.clip(t.xyz - self.data.mocap_pos[0], -0.035, 0.035)
        ctrl = float(self.data.ctrl[self.arm._gripper_ctrl_id])
        self.send(np.r_[xyz, 0.0, 0.0, 0.0, 1.0 - t.opening - ctrl / 255.0])

    def objects(self):
        if "PickCube" in self.task:
            return {"object": self.data.sensor("block_pos").data.tolist()}
        # The Gym observation exposes only block 1. The native evaluation uses
        # all five block / target pairs. Keep the same pairs for replay checks.
        tracked = {}
        for i in range(1, self.arm.no_blocks + 1):
            tracked[f"block{i}"] = self.data.sensor(f"block{i}_pos").data.tolist()
            tracked[f"goal:block{i}"] = self.data.sensor(f"target{i}_pos").data.tolist()
        return tracked


class Suite(Driver):
    focus = (0.0, 0.0, 0.98)
    table = 0.8
    rotates = True
    distance = 1.14
    budget = 10

    def _open(self, seed):
        import robosuite as suite

        # Keep one GL context per process. Render the original eye-in-hand camera
        # with the same renderer as the perspective used for depth unprojection.
        self.env = suite.make(
            self.task,
            robots="Panda",
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            seed=seed,
        )
        self.obs = self.env.reset()
        self._bind()

    def _bind(self):
        self.model = self.env.sim.model._model
        self.data = self.env.sim.data._data
        self.contact_bodies = tuple(
            tuple(
                self.model.body(j).name
                for j in range(self.model.nbody)
                if "gripper" in self.model.body(j).name
                and any(tag in self.model.body(j).name for tag in tags)
            )
            for tags in (
                ("leftfinger", "finger_joint1_tip"),
                ("rightfinger", "finger_joint2_tip"),
            )
        )

    def position(self, side):
        return self.obs["robot0_eef_pos"]

    def q(self, side):
        return self.obs["robot0_joint_pos"]

    def orientation(self, side):
        site = self.env.robots[0].eef_site_id
        # A scalar in robosuite 1.4 (LIBERO), per-arm IDs in 1.5.
        if isinstance(site, dict):
            site = site["right"]
        return self.data.site(site).xmat.reshape(3, 3)

    def gap(self, side):
        a, b = self.obs["robot0_gripper_qpos"]
        return (a - b) / 0.08

    def tick(self, targets, i):
        t = targets["arm"]
        xyz = (t.xyz - self.position("arm")) / 0.05
        rot = t.rotate / 0.5 if i == 0 and t.rotate is not None else np.zeros(3)
        control = np.clip(np.r_[xyz, rot, (self.gap("arm") - t.opening) * 5], -1.0, 1.0)
        self.obs, self.reward, self.ended, _ = self.env.step(control)
        # LIBERO and the task zoo return success as `done`. robosuite keeps its own flag for the
        # horizon, and the next step would raise.
        inner = getattr(self.env, "env", self.env)
        if getattr(inner, "done", False):
            self.ended = True
        self.success = self._succeeded()

    def _succeeded(self):
        return bool(self.env._check_success())

    def objects(self):
        return {
            name.replace("_pos", ""): self.obs[name].tolist()
            for name in (
                "cube_pos",
                "cubeA_pos",
                "cubeB_pos",
                "handle_pos",
                "SquareNut_pos",
            )
            if name in self.obs
        }


class PandaBullet(Driver):
    engine = "PyBullet"
    focus = (0.55, 0, 0.17)
    table = 0.0
    budget = 100

    def _open(self, seed):
        import pybullet as pb
        from gym_panda.envs.panda_env import PandaEnv

        # This upstream constructor unconditionally connects to GUI. Use a private
        # DIRECT client for this worker and keep the native reset, IK and action.
        connect = pb.connect
        try:
            pb.connect = lambda mode: connect(pb.DIRECT)
            self.env = PandaEnv()
        finally:
            pb.connect = connect
        self.env.reset()
        self.pb = pb
        self.uid = self.env.pandaUid
        self.finger_bounds = {}
        for link in (9, 10):
            mesh = pb.getMeshData(self.uid, link, flags=pb.MESH_DATA_SIMULATION_MESH)
            vertices = np.asarray(mesh[1])
            low, high = vertices.min(0), vertices.max(0)
            self.finger_bounds[link] = low, np.maximum(1e-6, high - low)

    def position(self, side):
        return np.array(self.pb.getLinkState(self.uid, 11)[0])

    def q(self, side):
        return np.array([s[0] for s in self.pb.getJointStates(self.uid, range(7))])

    def orientation(self, side):
        return np.array(
            self.pb.getMatrixFromQuaternion(self.pb.getLinkState(self.uid, 11)[1])
        ).reshape(3, 3)

    def gap(self, side):
        return sum(s[0] for s in self.pb.getJointStates(self.uid, [9, 10])) / 0.08

    def tick(self, targets, i):
        t = targets["arm"]
        vec = np.clip((t.xyz - self.position("arm")) / 0.005, -1.0, 1.0)
        _, self.reward, self.ended, _ = self.env.step(np.r_[vec, t.opening * 0.04])
        self.success = bool(self.reward)

    def objects(self):
        return {
            "object": list(self.pb.getBasePositionAndOrientation(self.env.objectUid)[0])
        }
