"""Right arm inverse kinematics and motor control of the five W01 digits."""

from pathlib import Path

import mujoco as mj
import numpy as np

from .scene import build

WRIST = "right_hand_base_link"
ROT = np.array([[0.0, 0, 1], [1.0, 0, 0], [0, 1.0, 0]])
HAND = np.array([0.359, -0.224, 0.790])
ARM = slice(5, 12)
FINGER = slice(12, 34)
Q0 = np.array([-0.014, -0.256, 0.052, 1.741, -0.244, -0.092, -0.138])
REST = np.array(
    [1.52, -0.25, 0.08, 0, 0.05] + [0.04, 0, 0.1, 0.06] * 3 + [0.02, 0.04, 0, 0.1, 0.06]
)
CLOSED = np.array(
    [1.78, 0.02, 0.7, 0.05, 0.6]
    + [0.37, 0, 1.16, 0.72] * 3
    + [0.08, 0.43, 0, 1.06, 0.76]
)
FINGER_MAP = np.repeat(np.arange(5), [5, 4, 4, 4, 5])

# Fixed W01 three-point pinch poses. Obtained from fingertip kinematics plus
# projected contact loads through J.T. No object poses are read during control.
PINCH_OPEN = np.array(
    [
        1.919352842,
        0.299176344,
        -0.368794769,
        0.28622888,
        0,
        0.263916025,
        -0.010431856,
        1.024972372,
        0,
        0.588789530,
        -0.011489231,
        0.272119526,
        0.736641109,
    ]
)
PINCH_CLOSE = np.array(
    [
        1.919344981,
        0.3491,
        -0.330747925,
        0.290948439,
        0.023299053,
        0.326774869,
        -0.011365597,
        1.09551375,
        0.015528561,
        0.656304581,
        -0.013500405,
        0.334426241,
        0.761392036,
    ]
)
PINCH_TIGHT = np.array(
    [
        1.919729639,
        0.3491,
        -0.317516178,
        0.291706382,
        0.049700657,
        0.339298215,
        -0.011243844,
        1.138901724,
        0.032579030,
        0.665663403,
        -0.014070219,
        0.361416847,
        0.770586684,
    ]
)


def grasp(curls, assembly=False):
    mix = np.broadcast_to(curls, (5,))[FINGER_MAP]
    hand = REST + (CLOSED - REST) * mix
    if assembly:
        v = mix[:13]
        hand[:13] = (
            PINCH_OPEN
            + (PINCH_CLOSE - PINCH_OPEN) * np.minimum(v / 0.8, 1)
            + (PINCH_TIGHT - PINCH_CLOSE) * np.maximum((v - 0.8) / 0.2, 0)
        )
        # Leave other fingers clear of the collar when making a precision grasp.
        if np.ndim(curls) == 0:
            hand[13:] = REST[13:]
    return hand


def configure(m):
    kp = np.full(66, 200.0)
    damp = np.full(66, 7.0)
    inertia = np.full(66, 0.05)
    kp[:5] = [6000, 5600, 4400, 4400, 3000]
    damp[:5] = [410, 330, 230, 185, 160]
    inertia[:5] = [0.5, 0.4, 0.35, 0.3, 0.25]
    for start in (5, 34):
        kp[start : start + 7] = [1900, 2000, 1300, 1250, 680, 630, 620]
        damp[start : start + 7] = [87, 85, 41, 41, 13, 12, 12]
        inertia[start : start + 7] = [0.22, 0.22, 0.15, 0.14, 0.05, 0.045, 0.04]
    # W01 position gains and armatures follow the mjlab Sharpa Wave joint classes.
    for start in (12, 41):
        kp[start : start + 22] = (
            [6.95, 13.2, 4.76, 6.62, 0.9]
            + [4.76, 6.62, 0.9, 0.9] * 3
            + [1.38, 4.76, 6.62, 0.9, 0.9]
        )
        damp[start : start + 22] = (
            [0.332, 0.4672, 0.1433, 0.169, 0.03486]
            + [0.1489, 0.1758, 0.03533, 0.008577] * 3
            + [0.02893, 0.1489, 0.1758, 0.03533, 0.008577]
        )
        inertia[start : start + 22] = (
            [0.00451, 0.00451, 0.00129, 0.00129, 0.000415]
            + [0.00129, 0.00129, 0.000415, 0.0000242] * 3
            + [0.000136, 0.00129, 0.00129, 0.000415, 0.0000242]
        )
    m.dof_damping[:66] = damp
    m.dof_armature[:66] = inertia
    if not all(m.joint(i).name + "_motor" == m.actuator(i).name for i in range(66)):
        raise ValueError("Expected D01-S HA2.0 ordered motors and joints")
    return kp


def ik(m, scratch, pos, q, rot=ROT):
    bid = m.body(WRIST).id
    result = q.copy()
    jac = np.zeros((6, m.nv))
    lo, hi = m.jnt_range[ARM].T
    for _ in range(42):
        scratch.qpos[ARM] = result
        mj.mj_kinematics(m, scratch)
        mj.mj_comPos(m, scratch)
        delta = pos - scratch.xpos[bid]
        r = scratch.xmat[bid].reshape(3, 3)
        omega = 0.5 * np.cross(r.T, rot.T).sum(0)
        if np.linalg.norm(delta) < 2e-5 and np.linalg.norm(omega) < 2e-4:
            return result
        mj.mj_jacBody(m, scratch, jac[:3], jac[3:], bid)
        mat = jac[:, ARM]
        dx = mat.T @ np.linalg.solve(
            mat @ mat.T + np.eye(6) * 0.00005, np.r_[delta, omega]
        )
        result = np.clip(
            result + dx / max(1, np.max(np.abs(dx)) / 0.13), lo + 0.015, hi - 0.015
        )
    raise ValueError("该位置无法保持当前手腕姿态，请减小步长或换方向")


class World:
    def __init__(self, folder=Path("."), tactile=True, assembly=False):
        self.assembly = assembly
        self.m, self.masks = build(folder, tactile, assembly)
        self.kp = configure(self.m)
        self.d, self.scratch = mj.MjData(self.m), mj.MjData(self.m)
        self.reset()

    def reset(self, pos=HAND, hand=None, offset=(0.0, 0.0)):
        if hand is None:
            hand = grasp(0.0, self.assembly)
        m = self.m
        d = self.d
        mj.mj_resetData(m, d)
        d.qpos[66:68] += offset
        d.qpos[ARM] = ik(m, self.scratch, pos, Q0)
        d.qpos[FINGER] = hand
        d.qpos[34:41] = [-0.1, -0.24, 0, 0.24, 0, 0.09, 0]
        d.qpos[41:63] = (
            [0.6, 0.05, 0.2, 0, 0.17]
            + [0.21, 0, 0.3, 0.15] * 3
            + [0.03, 0.21, 0, 0.3, 0.15]
        )
        self.ctrl = d.qpos[:66].copy()
        self.target = pos.copy()
        self.rot = ROT.copy()
        mj.mj_forward(m, d)

    def run(self, delta=(0, 0, 0), hand=None, steps=300, pause=180, cb=None):
        m, d = self.m, self.d
        start = self.ctrl.copy()
        target = self.target + np.array(delta) / 1000
        if np.any(target < [0.284, -0.313, 0.773]) or np.any(
            target > [0.585, 0.178, 1.024]
        ):
            raise ValueError("该步超出右手工作区，请减小步长或换方向")
        goal = start.copy()
        goal[ARM] = ik(m, self.scratch, target, start[ARM], self.rot)
        if hand is not None:
            goal[FINGER] = hand
        self.target = target
        self.ctrl = goal
        for i in range(1, steps + pause + 1):
            t = min(i / steps, 1)
            commanded = start + (goal - start) * ((3 - 2 * t) * t * t)
            d.ctrl[:] = d.qfrc_bias[:66] + self.kp * (commanded - d.qpos[:66])
            mj.mj_step(m, d)
            if cb and cb(self):
                break
        mj.mj_forward(m, d)
