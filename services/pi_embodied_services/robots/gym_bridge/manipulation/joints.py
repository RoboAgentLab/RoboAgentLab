"""Joint-native tasks. Solve tool translation on a scratch state, never teleport the simulated arm."""

from __future__ import annotations

import numpy as np

from .drivers import Driver, GymDriver


class JointControl:
    joints = True

    tool_offset = None

    def xyz(self, data, side):
        site = data.site(self.tool(side))
        if self.tool_offset is None:
            return site.xpos
        return site.xpos + site.xmat.reshape(3, 3) @ self.tool_offset[side]

    def position(self, side):
        return self.xyz(self.data, side)

    def orientation(self, side):
        return self.data.site(self.tool(side)).xmat.reshape(3, 3)

    def prepare(self, targets):
        import mujoco as mj

        scratch = mj.MjData(self.model)
        for side, t in targets.items():
            if t.angles is not None:
                continue
            scratch.qpos[:] = self.data.qpos
            joint_ids = self.indices(side)
            cols = self.model.jnt_qposadr[joint_ids]
            dofs = self.model.jnt_dofadr[joint_ids]
            site = self.model.site(self.tool(side)).id
            low, high = self.ranges(side).T
            jac = np.empty((3, self.model.nv))
            for _ in range(50):
                mj.mj_forward(self.model, scratch)
                tip = self.xyz(scratch, side)
                err = t.xyz - tip
                if np.linalg.norm(err) < 0.0003:
                    break
                mj.mj_jac(
                    self.model, scratch, jac, None, tip, self.model.site_bodyid[site]
                )
                j = jac[:, dofs]
                dq = j.T @ np.linalg.solve(j @ j.T + np.eye(3) * 0.00025, err)
                scratch.qpos[cols] = np.clip(
                    scratch.qpos[cols] + np.clip(dq, -0.14, 0.14), low, high
                )
            t.angles = scratch.qpos[cols].copy()

    def q(self, side):
        return self.data.qpos[self.model.jnt_qposadr[self.indices(side)]]

    def ranges(self, side):
        return self.model.jnt_range[self.indices(side)]


class Aloha(JointControl, Driver):
    sides = ("left", "right")
    focus = (0.0, 0.48, 0.14)
    view = (90.0, -41.0)
    distance = 1.54
    table = 0.0
    budget = 15

    def _open(self, seed):
        import sim_env
        from utils import sample_box_pose, sample_insertion_pose

        sim_env.BOX_POSE[0] = (
            sample_box_pose()
            if "cube" in self.task
            else np.concatenate(sample_insertion_pose())
        )
        self.env = sim_env.make_sim_env(self.task)
        self.obs = self.env.reset().observation
        self.data = self.env.physics.data.ptr
        self.model = self.env.physics.model.ptr

    def indices(self, side):
        return slice(0, 6) if side == "left" else slice(8, 14)

    def tool(self, side):
        return "cali_" + side + "_site1"

    def gap(self, side):
        return self.obs["qpos"][6 if side == "left" else 13]

    def _feed_forward(self, side, angles):
        return self.data.qfrc_bias[self.model.jnt_dofadr[self.indices(side)]]

    def _servos(self, targets):
        commands = []
        for side, t in targets.items():
            # The native position servos sag under gravity. Offset each position
            # set-point by the bias torque / servo stiffness in the original
            # model. Keep the scene, gains and simulator integrator unchanged.
            bias = self._feed_forward(side, t.angles)
            stiffness = self.model.actuator_gainprm[self.servos(side), 0]
            lo, hi = self.ranges(side).T
            q = np.clip(t.angles + bias / stiffness, lo, hi)
            commands.append(np.r_[q, t.opening])
        return np.concatenate(commands)

    def servos(self, side):
        return self.indices(side)

    def tick(self, targets, i):
        ts = self.env.step(self._servos(targets))
        self.reward, self.ended, self.obs = ts.reward, ts.last(), ts.observation
        self.success = bool(ts.reward == self.env.task.max_reward)

    def images(self):
        return {"top": self.obs["images"]["top"]}

    def objects(self):
        return {"object": self.obs["env_state"][:3].tolist()}


class SO101(JointControl, GymDriver):
    registration = "so101_nexus.mujoco"
    contact_bodies = (("gripper",), ("moving_jaw_so101_v1",))
    focus = (0.16, 0, 0.1)
    view = (140.0, -35.0)
    distance = 0.74
    budget = 8
    table = 0.0

    def tool(self, side):
        return "gripperframe"

    def indices(self, side):
        return slice(0, 5)

    def gap(self, side):
        lo, hi = self.ranges_gripper()
        return (self.data.qpos[5] - lo) / (hi - lo)

    def ranges_gripper(self):
        return self.model.jnt_range[5]

    def tick(self, targets, i):
        t = targets["arm"]
        lo, hi = self.ranges_gripper()
        self.send(np.r_[t.angles, lo + t.opening * (hi - lo)])

    def objects(self):
        return {
            self.model.body(i).name: self.data.xpos[i].tolist()
            for i in range(9, self.model.nbody)
            if self.model.body(i).name
        }
