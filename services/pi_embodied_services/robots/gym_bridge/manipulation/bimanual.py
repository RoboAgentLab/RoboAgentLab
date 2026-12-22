"""Dual-arm Gymnasium tasks. Use their registered action interfaces and evaluators."""

from __future__ import annotations

import numpy as np

from .drivers import Driver
from .joints import Aloha, JointControl


def free_bodies(model, data):
    """Free props precede the robot in some of these MJCFs. Never assume joint offsets."""
    return {
        model.body(i).name: data.xpos[i].tolist()
        for i in model.jnt_bodyid[model.jnt_type == 0]
        if model.body(i).name
    }


class GuidedVision(Aloha):
    """The 2-arm AV-ALOHA variants expose 14 actuator targets, including both grips."""

    focus = (0.0, 0.04, 0.14)
    view = (90.0, -32.0)
    distance = 1.23
    budget = 12

    def _open(self, seed):
        import gym_guided_vision  # noqa: F401
        import gymnasium as gym

        self.env = gym.make(
            self.task,
            cameras=["overhead_cam"],
            observation_width=320,
            observation_height=240,
        )
        self.obs, _ = self.env.reset(seed=seed)
        # The upstream MJCF gives some pin geoms a 100 m gap and counts
        # every detected contact. Newer MuJoCo builds can award full credit
        # before either hand moves. Reject such a reset, never rewrite reward.
        task = self.env.unwrapped
        if task.get_reward() == task.max_reward:
            self.env.close()
            raise RuntimeError(
                "AV-ALOHA reports success at reset. Check the seed and the pinned "
                "MuJoCo runtime with prepare.sh av-aloha."
            )
        sim = task._physics
        self.data, self.model = sim.data.ptr, sim.model.ptr

    def _feed_forward(self, side, angles):
        # AV's shoulder and elbow have substantial static friction. A bounded
        # feed-forward term helps small nudges without changing the MJCF.
        dofs = self.model.jnt_dofadr[self.indices(side)]
        error = angles - self.q(side)
        friction = self.model.dof_frictionloss[dofs]
        return super()._feed_forward(side, angles) + friction * np.tanh(error / 0.001)

    def servos(self, side):
        first = self.model.actuator(side + "_waist").id
        return slice(first, first + 6)

    def indices(self, side):
        return self.model.actuator_trnid[self.servos(side), 0]

    def tool(self, side):
        return side + "_gripper_control"

    def gap(self, side):
        return self.obs["agent_pos"][6 if side == "left" else 13]

    def tick(self, targets, i):
        action = self._servos(targets).astype(np.float32)
        self.obs, self.reward, done, timeout, info = self.env.step(action)
        self.success = bool(info["is_success"])
        self.ended = done or timeout

    def images(self):
        return {"top": self.obs["pixels"]["overhead_cam"]}

    def objects(self):
        return free_bodies(self.model, self.data)


class DuoBench(JointControl, Driver):
    """FR3 pair with Robotiq 2F-85 grippers and DuoBench's native stage evaluator."""

    sides = ("left", "right")
    budget = 5
    distance = 1.92
    view = (180.0, -27.0)

    def _open(self, seed):
        import gymnasium as gym
        from duobench.tasks import (  # noqa: F401
            ball_maze,
            bin_sort,
            block_balance,
            carry_pot,
            hinge_chest,
            join_blocks,
            pour_marbles,
            spring_door,
            transfer_cube,
            transfer_gate,
            transfer_reorient,
        )
        from rcs.envs.base import ControlMode, RelativeTo

        cfg = gym.registry[self.task].entry_point.config()
        cfg.headless = True
        cfg.sim_cfg.realtime = False
        cfg.control_mode = ControlMode.JOINTS
        cfg.relative_to = RelativeTo.NONE
        # The wrist and head poses are already in the MJCF. Our calibrated
        # renderer reads them directly. A second offscreen context from RCS
        # would contend with it on macOS when restarting a task.
        cfg.camera_cfgs = None
        self.env = gym.make(self.task, cfg=cfg)
        self.obs, _ = self.env.reset(seed=seed)
        sim = self.env.unwrapped.sim
        self.data, self.model = sim.data, sim.model
        self.table = float(cfg.root_frame_to_world.translation()[2])
        self.focus = (0.47, 0.0, self.table + 0.34)
        self.tool_offset = {
            s: cfg.robot_cfgs[s].tcp_offset.translation() for s in self.sides
        }
        # RCS returns tquat relative to the shared FR3 base. GUI picks use
        # world coordinates, hence the two transforms of the Vention stand.
        base = cfg.root_frame_to_world * cfg.shared_base_frame_to_root_frame
        for side in self.sides:
            expected = base.translation() + self.obs[side]["tquat"][:3]
            if np.linalg.norm(expected - self.position(side)) > 0.002:
                self.env.close()
                raise ValueError("DuoBench TCP and camera world disagree")

    def indices(self, side):
        first = self.model.joint("robot" + side + "_fr3_joint1").id
        return slice(first, first + 7)

    def tool(self, side):
        return "robot" + side + "_attachment_site"

    def gap(self, side):
        return self.obs[side]["gripper"][0]

    def tick(self, targets, i):
        action = {
            s: {
                "joints": t.angles.copy(),
                "gripper": np.array([t.opening], dtype=np.float32),
            }
            for s, t in targets.items()
        }
        self.obs, self.reward, done, timeout, info = self.env.step(action)
        self.ended = done or timeout
        self.success = bool(info["success"])

    def objects(self):
        return free_bodies(self.model, self.data)
