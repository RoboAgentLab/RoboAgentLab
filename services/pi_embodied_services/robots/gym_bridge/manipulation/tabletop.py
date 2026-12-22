"""Table-top projects with their published action spaces and native object names."""

from __future__ import annotations

import numpy as np

from .drivers import Driver, Suite


class TaskZoo(Suite):
    table = 0.9
    focus = (-0.10, 0.0, 1.03)
    distance = 1.05

    def _open(self, seed):
        import robosuite as suite
        import robosuite_task_zoo.environments.manipulation  # noqa: F401

        self.env = suite.make(
            self.task,
            robots="Panda",
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            controller_configs=suite.load_controller_config(
                default_controller="OSC_POSE"
            ),
            control_freq=20,
        )
        np.random.seed(seed)
        self.obs = self.env.reset()
        self._bind()

    def objects(self):
        return {
            key.removesuffix("_pos"): value.tolist()
            for key, value in self.obs.items()
            if key.endswith("_pos") and "robot" not in key and np.shape(value) == (3,)
        }


class OGBench(Driver):
    table = 0.0
    focus = (0.43, 0.0, 0.15)
    distance = 0.99
    contact_bodies = tuple(
        (f"ur5e/robotiq/{side}_pad", f"ur5e/robotiq/{side}_silicone_pad")
        for side in ("left", "right")
    )
    budget = 13

    def _open(self, seed):
        import gymnasium as gym
        import ogbench  # noqa: F401

        self.env = gym.make(self.task)
        _, self.info = self.env.reset(seed=seed)
        self.arm = self.env.unwrapped
        self.model, self.data = self.arm._model, self.arm._data
        self.assignment = self.public_assignment(self.task, self.arm.cur_task_info)

    @staticmethod
    def public_assignment(task, spec):
        """Describe the sampled goal without exposing poses, actions or live state."""
        name = spec["task_name"]
        if task == "puzzle-3x3-v0":
            return {
                "kind": "puzzle",
                "pattern": spec["goal_button_states"].reshape(3, 3).tolist(),
            }
        if task == "scene-v0":
            goal = spec["goal"]
            return {
                "kind": "scene",
                "inDrawer": name in {"task4_put_in_drawer", "task5_rearrange_hard"},
                "drawerOpen": bool(goal["drawer_pos"]),
                "windowOpen": bool(goal["window_pos"]),
                "unlocked": goal["button_states"].astype(bool).tolist(),
            }
        return {
            "kind": "cube",
            "stack": name == "task5_stack",
            "swap": name == "task4_swap",
        }

    def position(self, side):
        return self.info["proprio/effector_pos"].copy()

    def q(self, side):
        return self.info["proprio/joint_pos"]

    def gap(self, side):
        # The Robotiq drive angle increases as the pads come together.
        return 1.0 - self.info["proprio/gripper_opening"][0]

    def tick(self, targets, i):
        t = targets["arm"]
        # Correct for steady-state sag of the UR5e under the gripper load.
        err = t.xyz - self.position("arm")
        self.trim = (
            np.clip(self.trim + 0.6 * err, -0.0075, 0.0075) if i else np.zeros(3)
        )
        delta = np.r_[2.0 * err + self.trim, 0.0, self.gap("arm") - t.opening]
        action = self.arm.normalize_action(delta)
        _, self.reward, done, timeout, self.info = self.env.step(action)
        self.success = bool(self.info["success"])
        self.ended = bool(done or timeout)

    def objects(self):
        # Goal markers are mocap bodies and have no free joint.
        return {
            self.model.body(i).name: self.data.xpos[i].tolist()
            for i in range(self.model.nbody)
            if self.model.body(i).name.startswith(("object_", "button_"))
        }


class RoboDesk(Driver):
    table = 0.75
    focus = (0.0, 0.66, 0.93)
    view = (98.0, -35.0)
    distance = 1.35
    contact_bodies = (("panda0_leftfinger",), ("panda0_rightfinger",))
    budget = 24

    def _open(self, seed):
        import robodesk

        self.env = robodesk.RoboDesk(
            task=self.task, reward="success", action_repeat=1, image_size=64
        )
        self.obs = self.env.reset()
        self.model = self.env.physics.model.ptr
        self.data = self.env.physics.data.ptr

    def q(self, side):
        return self.obs["qpos_robot"][:7]

    def position(self, side):
        return self.obs["end_effector"].copy()

    def gap(self, side):
        lo, hi = self.env.joint_bounds[7]
        return (np.mean(self.obs["qpos_robot"][7:9]) - lo) / (hi - lo)

    def tick(self, targets, i):
        t = targets["arm"]
        delta = (t.xyz - self.position("arm")) / self.env.end_effector_scale
        control = np.clip(np.r_[delta, 0.0, 2.0 * t.opening - 1.0], -1.0, 1.0)
        self.obs, self.reward, self.ended, _ = self.env.step(control)
        self.success = bool(self.env.success)

    def objects(self):
        return {
            body: self.data.body(body).xpos.tolist()
            for body in (
                "flat_block",
                "upright_block",
                "ball",
                "red_button",
                "green_button",
                "blue_button",
            )
        }


class RoboPal(Driver):
    table = 0.42
    focus = (0.43, 0.0, 0.56)
    distance = 1.02
    contact_bodies = (("0_left_finger",), ("0_right_finger",))
    budget = 6

    def _open(self, seed):
        import robopal
        import robopal.envs
        import robopal.robots

        self.env = robopal.make(self.task, render_mode=None)
        self.env.reset(seed=seed)
        self.model, self.data = self.env.mj_model, self.env.mj_data
        # The controller takes goals relative to the base. World-space input
        # refers to the corresponding grip site, offset from its base frame.
        self.offset = self.position("arm") - self.env.desired_position
        # The native reset pose is above its own action box. Settle inside the
        # free workspace before accepting input. Count these toward the deadline.
        self.warmup = 12
        for _ in range(self.warmup):
            move = (
                np.array([0.445, 0, 0.235]) - self.env.desired_position
            ) / self.env.action_scale
            _, _, done, timeout, info = self.env.step(np.r_[np.clip(move, -1, 1), 1.0])
            if done or timeout or info["is_success"]:
                raise RuntimeError("RoboPal terminated during initialization")
        self.native_limit = self.env.max_episode_steps - self.warmup

    def position(self, side):
        return self.env.get_site_pos("0_grip_site").copy()

    def q(self, side):
        return self.env.robot.get_arm_qpos().copy()

    def gap(self, side):
        return self.env.robot.end["agent0"].get_finger_observations()[0] / 0.04

    def tick(self, targets, i):
        import mujoco as mj

        t = targets["arm"]
        measured = self.position("arm")
        # At 20 Hz there can still be significant velocity from the last
        # increment. Predict the grip site half a control period ahead to
        # damp reversals. RoboPal still integrates every bounded action.
        jac = np.empty((3, self.model.nv))
        mj.mj_jacSite(
            self.model, self.data, jac, None, self.model.site("0_grip_site").id
        )
        velocity = jac @ self.data.qvel
        error = t.xyz - measured - 0.5 * self.env.control_timestep * velocity
        goal = measured + np.clip(5.0 * error, -0.1, 0.1)
        delta = (goal - self.offset - self.env.desired_position) / self.env.action_scale
        action = np.clip(np.r_[delta, 2 * t.opening - 1], -1, 1)
        # RoboPal uses a public counter instead of Gymnasium TimeLimit.
        # Reserve the next practice window before the step that would expire it.
        if self.profile.get("interactive"):
            window = max(500, self.native_limit)
            self.env.max_episode_steps = self.warmup + window * (
                1 + (self.steps + 1) // window
            )
        _, self.reward, done, timeout, info = self.env.step(action)
        self.ended = bool(done or timeout)
        self.success = bool(info["is_success"])

    def objects(self):
        return {
            "green_block": self.env.get_body_pos("green_block").tolist(),
            "goal_site": self.env.get_site_pos("goal_site").tolist(),
        }

    def close(self):
        # BaseEnv.close calls os._exit(0); pi owns the worker's lifetime.
        if self.env.renderer is not None:
            self.env.renderer.close()
