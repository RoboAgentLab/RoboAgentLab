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
"""SPAR's relative setpoints on LIBERO (``--setpoints``): the state and pictures SPAR reads, and the motion law that
carries out what it answers.

SPAR (https://github.com/manyuan97/spar @57390605, Apache-2.0, arXiv 2612.22941) answers each observation with changes
of the arm's pose and the gripper's width, and was trained in closed loop on one motion law. :class:`SetpointMotion`
is that law, ported from ``examples/eval/eval_libero.py`` (``LiberoMotionController``). Modified by pi-embodied: the
loop that stepped the simulator is :meth:`SetpointMotion.next`, so that every step still goes through the env server
(its video, step count and success latch); the names of the results; robosuite 1.5's names of the controller, the
gripper and the end effector's site beside 1.4's, as SPAR's ``eval_robosuite.py`` reads them. :data:`ENVIRONMENT` is that file's text, word for
word, and :func:`mirrored` and :func:`picture` are what it does to the task's words and to the pictures.

Quantities are in the robot base frame, in centimetres and radians: +x away from the base, +y to its left, +z up. The
pictures are turned by 180 degrees from what the simulator renders, which shows left and right swapped, so the task's
words "left" and "right" are swapped with them.
"""

from __future__ import annotations

import base64
import io
import math
import re
from typing import Any

import numpy as np

#: The cameras of an observation, in the order SPAR reads them: its name and LIBERO's.
CAMERAS = {"agentview": "agentview", "wrist": "robot0_eye_in_hand"}
#: The pictures' side in pixels and their JPEG quality.
SIDE, QUALITY = 512, 90
#: The control steps SPAR's evaluation gives an episode, by suite (another suite: 300).
STEP_BUDGET = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}
#: The most control steps one action may take.
MAX_STEPS = 100


def suite_budget(budgets: dict, suite: str, other: int) -> int:
    """The control steps of ``suite``, by its base suite.

    A LIBERO-Pro perturbation (``libero_goal_swap``) gets its base suite's budget, as in SPAR's evaluation, which
    runs the perturbed files under the base suite's name.

    Args:
        budgets: the control steps by base suite.
        suite: the suite's name.
        other: the budget of a suite ``budgets`` does not name.
    """
    for base, steps in budgets.items():
        if suite == base or str(suite).startswith(base + "_"):
            return steps
    return other


def arm_controller(robot: Any) -> Any:
    """The arm's OSC controller: ``robot.controller`` in robosuite 1.4, a part of the composite one in 1.5."""
    composite = getattr(robot, "composite_controller", None)
    if composite is None:
        return robot.controller
    parts = composite.part_controllers
    return parts.get("right") or next(v for k, v in parts.items() if "gripper" not in k)


class SetpointMotion:
    """One relative setpoint action on LIBERO's Franka Panda, a control step at a time (:meth:`next`): every target
    is the measured quantity plus the action's change, and the motion ends when they are reached and the arm is at
    rest, or when it is held up and has come to rest where it is."""

    SCHEMA: dict[str, tuple[str, ...]] = {
        "arm": ("x", "y", "z", "roll", "pitch", "yaw"),
        "gripper": ("width",),
    }
    DECIMAL_N_BY_QUANTITY = {
        "x": 1,
        "y": 1,
        "z": 1,
        "roll": 2,
        "pitch": 2,
        "yaw": 2,
        "width": 1,
    }
    POS_DELTA_M = 0.05
    ROT_DELTA_RAD = 0.5
    GRIP_RATE = 0.25
    GRIP_SPAN_CM = 8.0
    LEAD_S = 0.04
    SPAN_M = 0.015
    SPAN_RAD = 0.15
    DECOUPLE_DAMPING = 0.1
    DECOUPLE_MAX = 0.5
    DECOUPLE_JOINT_MARGIN_RAD = 0.2
    DECOUPLE_ROT_ERR_RAD = 0.1
    POS_TOL_M = 0.003
    ROT_TOL_RAD = 0.02
    REST_MPS = 0.03
    REST_RADPS = 0.15
    GRIP_STILL_M = 0.0005
    GRIP_TOL_CM = 0.5
    PROGRESS_M = 0.001
    PROGRESS_RAD = 0.005
    BLOCKED_STEP_N = 2
    STALL_STEP_N = 6
    MAX_ACTION_STEP_N = 100
    GIMBAL_LOCK_TOL = 1e-9

    def __init__(
        self, scene: Any, observation: dict[str, np.ndarray], action: dict[str, Any]
    ) -> None:
        import robosuite.utils.transform_utils as T

        self.scene = scene
        self.controller = arm_controller(scene.robots[0])
        gripper = scene.robots[0].gripper
        self.gripper = gripper["right"] if isinstance(gripper, dict) else gripper

        targets = self._measured_quantities(scene, observation)
        for quantity, change in action["arm"].items():
            targets[quantity] += float(change)

        base_pos, base_rot = self._base(scene)
        self.pos_target = base_pos + base_rot @ (
            np.array([targets["x"], targets["y"], targets["z"]]) / 100.0
        )
        self.quat_target = T.mat2quat(
            base_rot
            @ self._rpy_to_matrix([targets["roll"], targets["pitch"], targets["yaw"]])
        )

        width_change = float(action["gripper"]["width"])
        self.opening_target = (
            float(np.sign(width_change)) if width_change != 0.0 else None
        )
        self.width_target = (
            None
            if self.opening_target is None
            else self.GRIP_SPAN_CM * (self.opening_target + 1.0) / 2.0
        )

        self.observation = observation
        self.pos, self.quat, self.gap = self._tool(observation)
        self.vel, self.ang_vel = self._velocity()
        self.least_pos_err = self.least_rot_err = math.inf
        self.stall_step_n = self.slow_stall_step_n = 0
        self.is_stopping = False

    def next(
        self, observation: dict[str, np.ndarray] | None = None
    ) -> tuple[list[float] | None, str | None]:
        """The next native action and None, or None and how the motion ended (``reached`` or ``stopped``).
        ``observation`` is what the last action's step returned; the first call has none."""
        if observation is not None:
            outcome = self.outcome_of(observation)
            if outcome is not None:
                return None, outcome
        return np.concatenate(
            [self._arm_offsets(), [self._grip_direction()]]
        ).tolist(), None

    @classmethod
    def state(
        cls, scene: Any, observation: dict[str, np.ndarray]
    ) -> dict[str, dict[str, float]]:
        values = cls._measured_quantities(scene, observation)
        return {
            part: {
                quantity: round(
                    float(values[quantity]), cls.DECIMAL_N_BY_QUANTITY[quantity]
                )
                + 0.0
                for quantity in quantities
            }
            for part, quantities in cls.SCHEMA.items()
        }

    def _arm_offsets(self) -> np.ndarray:
        rot_err = self._rotation(self.quat_target, self.quat)
        twist = np.concatenate([self.vel, self.ang_vel])
        span = np.array([self.SPAN_M] * 3 + [self.SPAN_RAD] * 3)
        offsets = np.clip(
            (
                np.concatenate([self.pos_target - self.pos, rot_err])
                - self.LEAD_S * twist
            )
            / span,
            -1.0,
            1.0,
        )
        if (
            np.linalg.norm(rot_err) > self.DECOUPLE_ROT_ERR_RAD
            or self._joint_margin() < self.DECOUPLE_JOINT_MARGIN_RAD
        ):
            return offsets
        return self._decouple(offsets, twist)

    def _joint_margin(self) -> float:
        robot = self.scene.robots[0]
        sim = self.scene.sim
        joint_positions = sim.data.qpos[robot._ref_joint_pos_indexes]
        lower_limits, upper_limits = sim.model.jnt_range[robot._ref_joint_indexes].T
        return float(
            np.min(
                np.minimum(
                    joint_positions - lower_limits, upper_limits - joint_positions
                )
            )
        )

    def _decouple(self, offsets: np.ndarray, twist: np.ndarray) -> np.ndarray:
        from robosuite.utils.control_utils import opspace_matrices

        ctrl = self.controller
        if not getattr(ctrl, "uncoupling", False):
            return offsets
        lambda_full, lambda_pos, lambda_ori, _ = opspace_matrices(
            ctrl.mass_matrix, ctrl.J_full, ctrl.J_pos, ctrl.J_ori
        )
        block_inertia = np.zeros((6, 6))
        block_inertia[:3, :3], block_inertia[3:, 3:] = lambda_pos, lambda_ori
        scale = np.array([self.POS_DELTA_M] * 3 + [self.ROT_DELTA_RAD] * 3)
        coupling = np.linalg.solve(lambda_full, block_inertia) * (
            scale[None, :] / scale[:, None]
        )
        coupling_inverse = np.linalg.solve(
            coupling.T @ coupling + self.DECOUPLE_DAMPING**2 * np.eye(6), coupling.T
        )
        decoupled_offsets = coupling_inverse @ offsets + float(
            ctrl.kd[0] / ctrl.kp[0]
        ) * (np.eye(6) - coupling_inverse) @ (twist / scale)
        correction = np.clip(
            decoupled_offsets - offsets, -self.DECOUPLE_MAX, self.DECOUPLE_MAX
        )
        return np.clip(offsets + correction, -1.0, 1.0)

    def _grip_direction(self) -> float:
        if self.opening_target is None:
            return 0.0
        opening = self._opening()
        if opening > self.opening_target + self.GRIP_RATE / 2:
            return 1.0
        if opening < self.opening_target - self.GRIP_RATE / 2:
            return -1.0
        return 0.0

    def measure(self, observation: dict[str, np.ndarray]) -> None:
        """Read the arm and the fingers after a step, whatever it means for the motion."""
        self.observation = observation
        self.pos, self.quat, self.gap = self._tool(observation)
        self.vel, self.ang_vel = self._velocity()

    def is_slow(self) -> bool:
        return bool(
            np.linalg.norm(self.vel) < self.REST_MPS
            and np.linalg.norm(self.ang_vel) < self.REST_RADPS
        )

    def outcome_of(self, observation: dict[str, np.ndarray]) -> str | None:
        """How the step that returned ``observation`` ended the motion, or None while it goes on."""
        previous_gap = self.gap
        self.measure(observation)

        pos_err = float(np.linalg.norm(self.pos_target - self.pos))
        rot_err = float(np.linalg.norm(self._rotation(self.quat_target, self.quat)))
        is_slow = self.is_slow()

        fingers_done = (
            self.width_target is None
            or abs(self.gap - previous_gap) < self.GRIP_STILL_M
            or abs(self.gap * 100.0 - self.width_target) < self.GRIP_TOL_CM
        )
        opening_reached = (
            self.opening_target is None
            or abs(self._opening() - self.opening_target) < self.GRIP_RATE / 2
        )
        is_at_rest = is_slow and fingers_done and opening_reached
        arm_reached = pos_err < self.POS_TOL_M and rot_err < self.ROT_TOL_RAD

        if is_at_rest and (arm_reached or self.is_stopping):
            return "stopped" if self.is_stopping else "reached"
        if self.is_stopping:
            return None

        if (
            arm_reached
            or pos_err < self.least_pos_err - self.PROGRESS_M
            or rot_err < self.least_rot_err - self.PROGRESS_RAD
        ):
            self.least_pos_err, self.least_rot_err = (
                min(self.least_pos_err, pos_err),
                min(self.least_rot_err, rot_err),
            )
            self.stall_step_n = self.slow_stall_step_n = 0
        else:
            self.stall_step_n += 1
            self.slow_stall_step_n = self.slow_stall_step_n + 1 if is_slow else 0

        if not arm_reached and (
            self.slow_stall_step_n >= self.BLOCKED_STEP_N
            or self.stall_step_n >= self.STALL_STEP_N
        ):
            self.is_stopping = True
            self.pos_target, self.quat_target = self.pos.copy(), self.quat.copy()
            if is_at_rest:
                return "stopped"
        return None

    @classmethod
    def _measured_quantities(
        cls, scene: Any, observation: dict[str, np.ndarray]
    ) -> dict[str, float]:
        import robosuite.utils.transform_utils as T

        base_pos, base_rot = cls._base(scene)
        tool_pos, tool_quat, gap = cls._tool(observation)
        pos = base_rot.T @ (tool_pos - base_pos) * 100.0
        rpy = cls._matrix_to_rpy(base_rot.T @ T.quat2mat(tool_quat))
        values = dict(zip(cls.SCHEMA["arm"], [*pos, *rpy]))
        values["width"] = gap * 100.0
        return values

    @staticmethod
    def _base(scene: Any) -> tuple[np.ndarray, np.ndarray]:
        sim = scene.sim
        body = sim.model.body_name2id("robot0_base")
        return sim.data.body_xpos[body].copy(), sim.data.body_xmat[body].reshape(
            3, 3
        ).copy()

    def _velocity(self) -> tuple[np.ndarray, np.ndarray]:
        sim = self.scene.sim
        ctrl = self.controller
        site = ctrl.eef_name if hasattr(ctrl, "eef_name") else ctrl.ref_name
        return (
            np.array(sim.data.get_site_xvelp(site), dtype=np.float64),
            np.array(sim.data.get_site_xvelr(site), dtype=np.float64),
        )

    def _opening(self) -> float:
        return float(self.gripper.current_action[0])

    @staticmethod
    def _tool(
        observation: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, float]:
        return (
            np.array(observation["robot0_eef_pos"], dtype=np.float64),
            np.array(observation["robot0_eef_quat"], dtype=np.float64),
            float(
                observation["robot0_gripper_qpos"][0]
                - observation["robot0_gripper_qpos"][1]
            ),
        )

    @staticmethod
    def _rotation(quat_to: np.ndarray, quat_from: np.ndarray) -> np.ndarray:
        import robosuite.utils.transform_utils as T

        quat = T.quat_multiply(quat_to, T.quat_inverse(quat_from))
        if quat[3] < 0.0:
            quat = -quat
        return T.quat2axisangle(quat)

    @staticmethod
    def _rpy_to_matrix(rpy: list[float]) -> np.ndarray:
        cr, sr = math.cos(rpy[0]), math.sin(rpy[0])
        cp, sp = math.cos(rpy[1]), math.sin(rpy[1])
        cy, sy = math.cos(rpy[2]), math.sin(rpy[2])
        return np.array(
            [
                [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                [-sp, cp * sr, cp * cr],
            ]
        )

    @classmethod
    def _matrix_to_rpy(cls, rot: np.ndarray) -> np.ndarray:
        sp = min(1.0, max(-1.0, -float(rot[2, 0])))
        if abs(sp) < 1.0 - cls.GIMBAL_LOCK_TOL:
            return np.array(
                [
                    math.atan2(rot[2, 1], rot[2, 2]),
                    math.asin(sp),
                    math.atan2(rot[1, 0], rot[0, 0]),
                ]
            )
        return np.array([0.0, math.asin(sp), math.atan2(-rot[0, 1], rot[1, 1])])


ENVIRONMENT = (
    "- agentview: a fixed camera; the robot's base is at the top of its image, "
    "+x points toward the bottom of the image and +y toward its left.\n"
    "- wrist: a camera on the gripper; with the gripper pointing straight down at yaw 0, "
    "+x points toward the top of its image and +y toward its right.\n"
    "- the episode ends by itself as soon as the task is done: while observations keep coming, "
    "the task is not done yet."
)


def mirrored(language: str) -> str:
    """The task's words with left and right swapped, as the turned pictures show them."""
    swap = {"left": "right", "right": "left"}
    return re.sub(r"\b(left|right)\b", lambda m: swap[m[1]], language)


def picture(rendered: np.ndarray) -> str:
    """A camera's rendered frame as SPAR sees it: turned by 180 degrees, a JPEG in base64."""
    from PIL import Image

    out = io.BytesIO()
    turned = np.ascontiguousarray(np.asarray(rendered, dtype=np.uint8)[::-1, ::-1])
    Image.fromarray(turned).save(out, format="JPEG", quality=QUALITY)
    return base64.b64encode(out.getvalue()).decode("ascii")


def checked(action: dict[str, dict[str, Any]]) -> dict[str, dict[str, float]]:
    """``action`` with every change a finite number; ValueError otherwise."""
    for part, changes in action.items():
        for name, v in changes.items():
            if (
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
            ):
                raise ValueError(f"{part}.{name} must be a finite number, not {v!r}")
    return {p: {k: float(v) for k, v in c.items()} for p, c in action.items()}


def on_worker(env_fn):
    """Wrap a LIBERO worker ``env_fn`` so the env answers ``setpoint_state``, ``setpoint_begin``,
    ``setpoint_next`` and, for a motion with ``timing`` (timed.py), ``setpoint_clock`` (through the worker's ``env_call``): the motion law reads the simulator's mass matrix, joint
    ranges and velocities at every step, and the simulator lives only there. None raises, since an exception would end
    the worker with the env: a failure comes back as ``{"error": ...}``."""

    def fn():
        from pi_embodied_services.robots.libero.timed import Held, TimedMotion

        env = env_fn()
        motion: dict[str, SetpointMotion | TimedMotion] = {}
        held = Held()

        def scene():
            rob = env
            while hasattr(rob, "env"):
                rob = rob.env
            return rob

        def safe(f):
            def call(*args, **kwargs):
                try:
                    return f(*args, **kwargs)
                except Exception as e:  # noqa: BLE001
                    return {"error": f"{type(e).__name__}: {e}"}

            return call

        def state(update=False):
            # The numbers the last step returned; `update` measures the robot again after a motion, as SPAR's loop does.
            rob = scene()
            observation = (
                rob._get_observations(force_update=True)
                if update
                else rob._get_observations()
            )
            return SetpointMotion.state(rob, observation)

        def begin(action, timing=None):
            rob = scene()
            now = SetpointMotion(rob, rob._get_observations(), action)
            motion["now"] = now if timing is None else TimedMotion(now, timing, held)
            return {}

        def clock():
            # Measured now, as the next motion will read the arm: what it holds goes on only from the same pose.
            return motion["now"].clock(scene()._get_observations(force_update=True))

        def following(first=False):
            native, outcome = motion["now"].next(
                None if first else scene()._get_observations()
            )
            return {"action": native, "outcome": outcome}

        env.setpoint_state = safe(state)
        env.setpoint_begin = safe(begin)
        env.setpoint_next = safe(following)
        env.setpoint_clock = safe(clock)
        return env

    return fn
