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

"""The ``mujoco`` backend of the ik service: IK and sampled collision-free paths on MuJoCo's geometry (ik_server.py).

The arms are the operator's, one JSON file (``--arms``)::

    {"arms": {"xarm7": {
        "mjcf": "arm.xml",                     or "asset": "<digest>", a record of the asset store (--asset-store)
        "joints": ["joint1", ...],             the arm joints a caller's q lists, base to tip
        "tool": "link7",                       the body the tool hangs off
        "tool_offset_xyz": [0, 0, 0.1],        where the TCP sits in that body's frame (default: at its origin)
        "home_q": [...],                       the rest pose, the first IK seed after the caller's
        "fixed_joints": {"finger": 0.04},      other joints, held there (default: where the model has them)
        "static": ["link1"],                   bodies that may touch the world (a first link in its table's box)
        "speed": [...], "acceleration": [...]  joint limits, for the timing (rad/s and rad/s^2; m/s for a slide)
    }}}

Poses are in the model's world frame, so the arm's base belongs at its origin. Only the collision geometry is used, and
nothing is simulated: a configuration is judged by MuJoCo's collision check against the obstacles of the call, the
model's own fixed geometry, and the arm itself. Which pairs of its bodies may touch is the model's to say (parent and
child, ``<exclude>``, contype and conaffinity); an arm in contact with itself at ``home_q`` is refused when it is
loaded, because no path of it could ever be found.

``plan`` tries the straight line first (of the TCP for a pose, of the joints for a configuration). When that is blocked
or leaves the arm's reach it samples: OMPL's RRT-Connect in joint space from the start to every goal configuration found,
then OMPL's shortcutting (BSD-3, the ``ik-mujoco`` extra). When that finds nothing in ``--plan-time`` the call is
refused. A path is checked every so often that no point of the arm moves more than twice the margin between two checks,
so with the 1 cm margin nothing thinner than the check can be passed through. An end of the path that is closer to an
obstacle than the margin, as a hand at a table is, lowers the margin to what that end keeps; one in contact is refused.

With ``speed`` and ``acceleration`` declared, the path carries ``times``: when each of its rows is reached, starting and
ending at rest, within both limits along the very line that was checked. It slows down for corners and is not smoothed.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.spatial.transform import Rotation

from pi_embodied_services.components.ik_server import (
    COLLISION_MARGIN_M,
    DEFAULT_ORI_TOL_RAD,
    DEFAULT_POS_TOL_M,
    MAX_JOINT_JUMP_RAD,
    RobotModel,
    _joint_jumps,
    _q_vector,
    interpolate_poses,
    parse_obstacle,
    parse_pose,
    plan_result,
    solve_result,
)
from pi_embodied_services.utils.logging import get_logger

logger = get_logger("ik_mujoco")

#: How long RRT-Connect may look for a path, and OMPL shorten it, seconds.
PLAN_TIME_S = 5.0
SIMPLIFY_TIME_S = 1.0
#: IK restarts from random configurations, and how many goal configurations a plan is given.
IK_RESTARTS = 24
GOALS = 6
#: A path is checked at least as closely as this margin (m) asks for, however little its ends keep.
MIN_MARGIN_M = 0.001
#: The longest step RRT-Connect takes at once, in metres of the arm's motion.
RANGE_M = 1.0
#: A corner may change a joint's speed by its acceleration limit over this long (s): one step of a slow controller.
CORNER_S = 0.02
#: Room MuJoCo may use for one check's contacts, bytes. A check that runs out of it counts as a contact.
MEMORY = 64 * 2**20
#: How many obstacle worlds keep their compiled model.
WORLDS = 4
_ALL = 2**31 - 1
_ARM_KEYS = {"mjcf", "asset", "joints", "tool", "tool_offset_xyz", "home_q", "fixed_joints", "static", "speed", "acceleration", "note"}  # fmt: skip


def _numbers(value: Any, n: int, where: str, *, positive: bool = False) -> tuple:
    ok = isinstance(value, list) and len(value) == n and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and (v > 0 or not positive)
        for v in value
    )  # fmt: skip
    if not ok:
        raise ValueError(f"{where} must be {n} {'positive ' if positive else ''}numbers")  # fmt: skip
    return tuple(float(v) for v in value)


def _names(value: Any, where: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value) or len(set(value)) != len(value):  # fmt: skip
        raise ValueError(f"{where} must list different names")
    return tuple(value)


@dataclass(frozen=True)
class ArmFile:
    """One arm of the ``--arms`` file: what the other backends know of a robot, and what is only here."""

    model: RobotModel
    source: Path | str
    speed: tuple[float, ...] | None
    acceleration: tuple[float, ...] | None


def read_arms(path: str | Path) -> dict[str, ArmFile]:
    """The arms of an ``--arms`` file, checked; ValueError with the reason otherwise."""
    path = Path(path).expanduser()
    try:
        tree = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"{path}: {e}") from None
    if not isinstance(tree, dict) or set(tree) != {"arms"} or not isinstance(tree["arms"], dict) or not tree["arms"]:  # fmt: skip
        raise ValueError(f'{path} must be {{"arms": {{name: arm}}}}')
    out = {}
    for name, arm in tree["arms"].items():
        at = f"{path.name}: {name}"
        if not isinstance(arm, dict) or not set(arm) <= _ARM_KEYS:
            unknown = sorted(set(arm) - _ARM_KEYS) if isinstance(arm, dict) else arm
            raise ValueError(f"{at} does not take {unknown}; an arm holds {', '.join(sorted(_ARM_KEYS))}")  # fmt: skip
        for key in ("joints", "tool", "home_q"):
            if key not in arm:
                raise ValueError(f"{at} needs {key}")
        if ("mjcf" in arm) == ("asset" in arm):
            raise ValueError(f"{at} needs one of mjcf and asset")
        joints = _names(arm["joints"], f"{at}.joints")
        n = len(joints)
        if not n:
            raise ValueError(f"{at}.joints is empty")
        fixed = arm.get("fixed_joints", {})
        if not isinstance(fixed, dict):
            raise ValueError(f"{at}.fixed_joints maps a joint to its value")
        if set(fixed) & set(joints):
            raise ValueError(f"{at}.fixed_joints names a joint of the arm")
        _numbers(list(fixed.values()), len(fixed), f"{at}.fixed_joints")
        if ("speed" in arm) != ("acceleration" in arm):
            raise ValueError(f"{at} needs both speed and acceleration, or neither")
        if not isinstance(arm.get("mjcf", ""), str) or not isinstance(arm.get("asset", ""), str) or not isinstance(arm["tool"], str):  # fmt: skip
            raise ValueError(f"{at}: mjcf, asset and tool are texts")
        source = (path.parent / Path(arm["mjcf"]).expanduser()) if "mjcf" in arm else arm["asset"]  # fmt: skip
        limits = [_numbers(arm[k], n, f"{at}.{k}", positive=True) if k in arm else None for k in ("speed", "acceleration")]  # fmt: skip
        model = RobotModel(
            name=name,
            description=str(source),
            ee_link=arm["tool"],
            arm_joints=joints,
            tool_offset_xyz=_numbers(arm.get("tool_offset_xyz", [0, 0, 0]), 3, f"{at}.tool_offset_xyz"),
            fixed_joints={k: float(v) for k, v in fixed.items()},
            home_q=_numbers(arm["home_q"], n, f"{at}.home_q"),
            static_links=_names(arm.get("static", []), f"{at}.static"),
            note=str(arm.get("note", "")),
        )  # fmt: skip
        out[name] = ArmFile(model, source, *limits)
    return out


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------


def time_path(path: np.ndarray, speed: Any, acceleration: Any) -> np.ndarray:
    """When each row of the joint path is reached, from rest to rest along the straight lines between the rows, with no
    joint over its ``speed`` or its ``acceleration``; at a corner the joints' speeds may step by ``CORNER_S`` of it."""
    path = np.asarray(path, dtype=np.float64)
    v_max, a_max = np.asarray(speed, dtype=np.float64), np.asarray(acceleration, dtype=np.float64)  # fmt: skip
    times = np.zeros(len(path))
    steps = np.diff(path, axis=0)
    length = np.linalg.norm(steps, axis=1)
    moving = np.flatnonzero(length > 1e-12)
    if not len(moving):
        return times
    length = length[moving]
    along = steps[moving] / length[:, None]
    with np.errstate(divide="ignore"):
        fastest = (v_max / np.abs(along)).min(axis=1)
        push = (a_max / np.abs(along)).min(axis=1)
        turn = (a_max * CORNER_S / np.abs(np.diff(along, axis=0))).min(axis=1)
    # The speed at each corner: what both sides and the turn allow, then what can be reached and braked from.
    at = np.zeros(len(moving) + 1)
    at[1:-1] = np.minimum(np.minimum(fastest[:-1], fastest[1:]), turn)
    for i in range(len(moving)):
        at[i + 1] = min(at[i + 1], math.sqrt(at[i] ** 2 + 2 * push[i] * length[i]))
    for i in reversed(range(len(moving))):
        at[i] = min(at[i], math.sqrt(at[i + 1] ** 2 + 2 * push[i] * length[i]))
    peak = np.minimum(fastest, np.sqrt((at[:-1] ** 2 + at[1:] ** 2) / 2 + push * length))  # fmt: skip
    ramps = (2 * peak**2 - at[:-1] ** 2 - at[1:] ** 2) / (2 * push)
    took = (2 * peak - at[:-1] - at[1:]) / push + np.maximum(length - ramps, 0) / peak
    spent = np.zeros(len(steps))
    spent[moving] = took
    times[1:] = np.cumsum(spent)
    return times


# ---------------------------------------------------------------------------
# One arm among obstacles
# ---------------------------------------------------------------------------


class World:
    """An arm's model with the obstacles of one call in it."""

    def __init__(self, arm: ArmFile, load: Callable[[], Any], obstacles: list[dict]):
        import mujoco

        self._mj, self.arm, model = mujoco, arm, arm.model
        spec = load()
        kinds = mujoco.mjtGeom
        for i, o in enumerate(obstacles):
            at = {"name": f"obstacle {i}", "contype": _ALL, "conaffinity": _ALL}
            if o["type"] == "halfspace":
                turn = Rotation.align_vectors([o["normal"]], [[0.0, 0.0, 1.0]])[0]
                at |= {"type": kinds.mjGEOM_PLANE, "size": [1, 1, 1], "pos": o["point"], "quat": _wxyz(turn.as_quat())}  # fmt: skip
            elif o["type"] == "sphere":
                at |= {"type": kinds.mjGEOM_SPHERE, "size": [o["radius"], 0, 0], "pos": o["center"]}  # fmt: skip
            elif o["type"] == "capsule":
                at |= {"type": kinds.mjGEOM_CAPSULE, "size": [o["radius"], o["height"] / 2, 0], "pos": o["position"], "quat": _wxyz(o["quat_xyzw"])}  # fmt: skip
            else:
                at |= {"type": kinds.mjGEOM_BOX, "size": o["extent"] / 2, "pos": o["position"], "quat": _wxyz(o["quat_xyzw"])}  # fmt: skip
            spec.worldbody.add_geom(**at)
        spec.memory = MEMORY
        self.m = m = spec.compile()
        self.d = mujoco.MjData(m)
        # The model's own switches are for its simulation. Contacts are always looked for here.
        m.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        m.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_OVERRIDE)
        m.opt.o_margin = COLLISION_MARGIN_M

        self.names = [o["name"] or f"{o['type']}_{i}" for i, o in enumerate(obstacles)]
        joints = [self._id("JOINT", j) for j in model.arm_joints]
        for j, name in zip(joints, model.arm_joints):
            kind = int(m.jnt_type[j])
            if kind not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):  # fmt: skip
                raise ValueError(f"{model.name}: joint {name} does not turn or slide")
            if kind == int(mujoco.mjtJoint.mjJNT_SLIDE) and not m.jnt_limited[j]:
                raise ValueError(f"{model.name}: the slide {name} has no range")
        self.dofs = np.array([m.jnt_dofadr[j] for j in joints])
        self._q = np.array([m.jnt_qposadr[j] for j in joints])
        free = np.array([[-2 * math.pi, 2 * math.pi]])
        limits = np.where(m.jnt_limited[joints][:, None] > 0, m.jnt_range[joints], free)
        self.lower, self.upper = limits.T
        self.d.qpos[:] = m.qpos0
        for name, value in model.fixed_joints.items():
            self.d.qpos[m.jnt_qposadr[self._id("JOINT", name)]] = value
        self.tool = self._id("BODY", model.ee_link)

        bodies = np.arange(m.nbody)
        #: Which bodies the arm joints carry; the rest is the world the arm moves in.
        moves = np.zeros(m.nbody, dtype=bool)
        moves[m.jnt_bodyid[joints]] = True
        for b in bodies[1:]:
            moves[b] |= moves[m.body_parentid[b]]
        if not moves[self.tool]:
            raise ValueError(f"{model.name}: none of its joints moves the tool body {model.ee_link}")  # fmt: skip
        static = np.zeros(m.nbody, dtype=bool)
        static[[self._id("BODY", b) for b in model.static_links]] = True
        solid = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
        # A base below the first joint is the arm's too: next to its first link by design, not something to keep away from.
        own = moves.copy()
        for j in joints:
            b = m.body_parentid[m.jnt_bodyid[j]]
            while b != 0:
                own[b] = True
                b = m.body_parentid[b]
        for b in bodies[1:]:
            own[b] |= own[m.body_parentid[b]]
        self._own = own[m.geom_bodyid]
        self._moves = moves[m.geom_bodyid]
        self._spared = static[m.geom_bodyid]
        self._limbs = np.flatnonzero(self._moves & ~self._spared & solid)
        if not (self._moves & solid).any():
            raise ValueError(f"{model.name}: its moving links have no collision geometry")  # fmt: skip
        self._obstacle = np.full(m.ngeom, -1)
        for i in range(len(obstacles)):
            self._obstacle[self._id("GEOM", f"obstacle {i}")] = i
        self.reach = self._reaches(joints, moves)

    def _id(self, kind: str, name: str) -> int:
        i = self._mj.mj_name2id(self.m, getattr(self._mj.mjtObj, f"mjOBJ_{kind}"), name)
        if i < 0:
            raise ValueError(f"{self.arm.model.name}: its model has no {kind.lower()} {name!r}")  # fmt: skip
        return i

    def _reaches(self, joints: list[int], moves: np.ndarray) -> np.ndarray:
        """For each arm joint, how far any point of the arm can move per unit of it (m): an upper bound at every
        configuration, by the lengths of the links between them."""
        m = self.m
        slides = m.jnt_type == int(self._mj.mjtJoint.mjJNT_SLIDE)
        span = np.abs(m.jnt_range).max(axis=1) * slides
        # From a body's own frame to its parent's: the offset, with whatever its joints' anchors and slides add.
        link = np.linalg.norm(m.body_pos, axis=1)
        for j in range(m.njnt):
            link[m.jnt_bodyid[j]] += 2 * np.linalg.norm(m.jnt_pos[j]) + span[j]
        size = np.where(m.geom_rbound > 0, m.geom_rbound, 0) + np.linalg.norm(m.geom_pos, axis=1)  # fmt: skip
        out = []
        for j in joints:
            if slides[j]:
                out.append(1.0)
                continue
            top, far = m.jnt_bodyid[j], np.linalg.norm(self.arm.model.tool_offset_xyz)
            for b in np.flatnonzero(moves):
                own = size[m.geom_bodyid == b].max(initial=far if b == self.tool else 0.0)  # fmt: skip
                at, away = b, 0.0
                while at != top and at != 0:
                    away, at = away + link[at], m.body_parentid[at]
                if at == top:
                    far = max(far, own + away)
            out.append(far + link[top] - np.linalg.norm(m.body_pos[top]))
        return np.maximum(out, 0.01)

    # -- one configuration ------------------------------------------------

    def place(self, q: np.ndarray) -> None:
        self.d.qpos[self._q] = q
        self._mj.mj_kinematics(self.m, self.d)

    def within(self, q: np.ndarray, slack: float = 1e-6) -> bool:
        return bool((q >= self.lower - slack).all() and (q <= self.upper + slack).all())

    def tcp(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.place(q)
        w, x, y, z = self.d.xquat[self.tool]
        rot = self.d.xmat[self.tool].reshape(3, 3)
        return self.d.xpos[self.tool] + rot @ self.arm.model.tool_offset_xyz, np.array([x, y, z, w])  # fmt: skip

    def touching(self, q: np.ndarray, margin: float) -> tuple[str, str, float] | None:
        """What the configuration touches: two names and how close they are; None when it is clear. The world counts
        from ``margin`` on, the arm itself only in contact."""
        m, d = self.m, self.d
        self.place(q)
        d.warning.number[:] = 0
        self._mj.mj_collision(m, d)
        if d.warning.number.any():
            return "the arm", "more things than can be checked", 0.0
        n = d.ncon
        if not n:
            return None
        a, b = d.contact.geom[:n].T
        dist = d.contact.dist[:n]
        moving = self._moves[a] | self._moves[b]
        both = moving & self._own[a] & self._own[b]
        one = moving & ~both
        spared = np.where(self._moves[a], self._spared[a], self._spared[b])
        bad = np.flatnonzero((both & (dist <= 0)) | (one & ~spared & (dist < margin)))
        if not len(bad):
            return None
        k = bad[np.argmin(dist[bad])]
        first, second = (a[k], b[k]) if self._moves[a[k]] else (b[k], a[k])
        return self._called(first), self._called(second), float(dist[k])

    def _called(self, geom: int) -> str:
        if self._obstacle[geom] >= 0:
            return self.names[self._obstacle[geom]]
        body = self.m.geom_bodyid[geom]
        if body == 0:
            return "the model's world"
        name = self._mj.mj_id2name(self.m, self._mj.mjtObj.mjOBJ_BODY, body)
        return name or f"body {body}"

    def clearance(self, q: np.ndarray) -> tuple[float, int]:
        """The smallest distance from the arm's links to an obstacle of the call, and which one."""
        self.place(q)
        m, d = self.m, self.d
        wall = np.flatnonzero(self._obstacle >= 0)
        least, which = np.inf, -1
        if not len(wall) or not len(self._limbs):
            return least, which
        gap = np.linalg.norm(d.geom_xpos[self._limbs][:, None] - d.geom_xpos[wall][None], axis=2)  # fmt: skip
        gap -= m.geom_rbound[self._limbs][:, None] + m.geom_rbound[wall][None]
        # A plane has no bounding sphere: it is never far.
        gap[:, m.geom_type[wall] == int(self._mj.mjtGeom.mjGEOM_PLANE)] = -np.inf
        for k in np.argsort(gap, axis=None):
            i, j = divmod(int(k), len(wall))
            if gap[i, j] >= least:
                break
            far = self._mj.mj_geomDistance(m, d, int(self._limbs[i]), int(wall[j]), 10.0, None)  # fmt: skip
            if far < least:
                least, which = float(far), int(self._obstacle[wall[j]])
        return least, which

    # -- IK ----------------------------------------------------------------

    def solve(self, pos: np.ndarray, quat: np.ndarray, seed: np.ndarray, steps: int = 100) -> tuple[np.ndarray, float, float]:  # fmt: skip
        """Damped least squares from ``seed``, inside the joint limits: the configuration and its two errors."""
        q, jp, jr = seed.copy(), np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        want = Rotation.from_quat(quat)
        for k in range(steps + 1):
            at, turned = self.tcp(q)
            dp, dr = pos - at, (want * Rotation.from_quat(turned).inv()).as_rotvec()
            p_err, r_err = float(np.linalg.norm(dp)), float(np.linalg.norm(dr))
            if k == steps or (p_err < 1e-5 and r_err < 1e-5):
                break
            self._mj.mj_comPos(self.m, self.d)
            self._mj.mj_jac(self.m, self.d, jp, jr, at, self.tool)
            jac = np.vstack([jp[:, self.dofs], jr[:, self.dofs]])
            err = np.concatenate([dp, dr])
            damp = 1e-4 + 1e-2 * float(err @ err)
            # A joint at its limit that would go further out is left out of the step.
            step = np.zeros(len(q))
            free = np.ones(len(q), dtype=bool)
            for _ in q:
                j = jac[:, free]
                step[:] = 0
                step[free] = j.T @ np.linalg.solve(j @ j.T + damp * np.eye(6), err)
                out = free & (((q <= self.lower) & (step < 0)) | ((q >= self.upper) & (step > 0)))  # fmt: skip
                if not out.any():
                    break
                free &= ~out
            step *= min(1.0, 0.3 / max(np.abs(step).max(), 1e-9))
            q = np.clip(q + step, self.lower, self.upper)
        return q, p_err, r_err


def _wxyz(quat_xyzw: Any) -> np.ndarray:
    x, y, z, w = quat_xyzw
    return np.array([w, x, y, z])


# ---------------------------------------------------------------------------
# The backend
# ---------------------------------------------------------------------------


class MujocoBackend:
    name = "mujoco"

    def __init__(
        self,
        arms: str | Path | dict[str, ArmFile],
        *,
        asset_store: str | Path | None = None,
        pos_tol: float = DEFAULT_POS_TOL_M,
        ori_tol: float = DEFAULT_ORI_TOL_RAD,
        plan_time: float = PLAN_TIME_S,
        seed: int = 0,
    ) -> None:
        try:
            import mujoco  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("MuJoCo is missing; install the services' `ik-mujoco` extra") from exc  # fmt: skip
        if not (math.isfinite(plan_time) and plan_time > 0):
            raise ValueError("the planning time must be a positive number of seconds")
        self.arms = arms if isinstance(arms, dict) else read_arms(arms)
        self.models = {name: arm.model for name, arm in self.arms.items()}
        self.pos_tol, self.ori_tol = float(pos_tol), float(ori_tol)
        self.plan_time = float(plan_time)
        self._store = asset_store
        self._seed = int(seed)
        self._seeded = False
        self._specs: dict[str, Any] = {}
        self._worlds: dict[Any, World] = {}

    # -- models ------------------------------------------------------------

    def loaded(self, name: str) -> bool:
        return name in self._specs

    def _spec(self, name: str) -> Any:
        """A fresh, editable copy of an arm's model."""
        import mujoco

        if name not in self._specs:
            arm = self.arms.get(name)
            if arm is None:
                raise ValueError(f"unknown robot {name!r}; known: {sorted(self.arms)}")
            if isinstance(arm.source, Path):
                spec = mujoco.MjSpec.from_file(str(arm.source))
            else:
                from pi_embodied_services.scenes import asset_spec
                from pi_embodied_services.scenes.asset_store import AssetStore
                from pi_embodied_services.scenes.compile import asset_mjcf

                store = AssetStore(self._store) if self._store else None
                asset = asset_spec.fetch(arm.source, name, store)
                if asset.standing:
                    raise ValueError(f"{name}: the asset stands by itself; an arm is mounted")  # fmt: skip
                spec = mujoco.MjSpec.from_string(asset_mjcf(asset))
            world = World(arm, spec.copy, [])
            home = np.asarray(arm.model.home_q)
            if not world.within(home):
                raise ValueError(f"{name}: home_q is outside the joint limits")
            hit = world.touching(home, 0.0)
            if hit:
                raise ValueError(f"{name}: at home_q {hit[0]} touches {hit[1]} by {-hit[2] * 1000:.1f} mm; exclude the pair in the model, or choose another home_q")  # fmt: skip
            self._specs[name] = spec
            self._worlds[(name, "[]")] = world
        return self._specs[name].copy()

    def _world(self, name: str, obstacles: list[dict[str, Any]]) -> World:
        self._spec(name) if name not in self._specs else None
        key = (name, repr([sorted((k, _plain(v)) for k, v in o.items()) for o in obstacles]))  # fmt: skip
        world = self._worlds.pop(key, None) or World(self.arms[name], lambda: self._spec(name), obstacles)  # fmt: skip
        self._worlds[key] = world
        # The oldest goes; an arm's own empty world is as quickly made again.
        while len(self._worlds) > WORLDS:
            self._worlds.pop(next(iter(self._worlds)))
        return world

    def robots(self) -> dict[str, dict[str, Any]]:
        out = {}
        for name, arm in self.arms.items():
            model = arm.model
            out[name] = {
                "description": model.description,
                "ee_link": model.ee_link,
                "tool_offset_xyz": list(model.tool_offset_xyz),
                "arm_joints": list(model.arm_joints),
                "fixed_joints": dict(model.fixed_joints),
                "home_q": list(model.home_q),
                "note": model.note,
                "loaded": name in self._specs,
                "timed": arm.speed is not None,
            }
            if name in self._specs:
                world = self._world(name, [])
                out[name].update(lower=world.lower.tolist(), upper=world.upper.tolist())
        return out

    # -- queries -----------------------------------------------------------

    def fk(self, robot: str, q: Any) -> tuple[np.ndarray, np.ndarray]:
        world = self._world(robot, [])
        return world.tcp(_q_vector(q, world.arm.model, "q"))

    def tcp_poses(self, robot: str, path: Any) -> np.ndarray:
        return np.stack([np.concatenate(self.fk(robot, q)) for q in path])

    def check(self, robot: str, path: Any, obstacles: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        world = self._world(robot, obstacles)
        rows = [world.clearance(_q_vector(q, world.arm.model, "q")) for q in path]
        return np.array([r[0] for r in rows]), np.array([r[1] for r in rows])

    def _reached(self, p_err: float, r_err: float) -> bool:
        return p_err <= self.pos_tol and r_err <= self.ori_tol

    def _seeds(self, world: World, first: np.ndarray | None):
        if first is not None:
            yield np.clip(first, world.lower, world.upper)
        yield np.asarray(world.arm.model.home_q)
        # The same seeds for the same question, whatever was asked before.
        rng = np.random.default_rng(self._seed)
        for _ in range(IK_RESTARTS):
            yield rng.uniform(world.lower, world.upper)

    def solve(self, robot: str, target_pose: Any, seed_q: Any = None) -> dict[str, Any]:
        """As the other backends' (no obstacles); a solution in which the arm touches itself or the model's own fixed
        geometry is passed over."""
        started = time.perf_counter()
        world = self._world(robot, [])
        pos, quat = parse_pose(target_pose, "target_pose")
        seed = None if seed_q is None else _q_vector(seed_q, world.arm.model, "seed_q")
        best, tried, touches = None, 0, None
        for s in self._seeds(world, seed):
            tried += 1
            q, p_err, r_err = world.solve(pos, quat, s)
            if self._reached(p_err, r_err):
                hit = world.touching(q, 0.0)
                if hit is None:
                    return solve_result(robot=robot, q=q, ok=True, error=None, position_err=p_err, orientation_err=r_err, started=started, seeds_tried=tried)  # fmt: skip
                touches = hit
            if best is None or p_err + r_err < best[1] + best[2]:
                best = (q, p_err, r_err)
        q, p_err, r_err = best
        error = f"unreachable: best of {tried} seeds misses by {p_err * 1000:.1f} mm and {r_err:.3f} rad"  # fmt: skip
        if touches:
            error = f"every one of the {tried} seeds that reaches it has {touches[0]} touch {touches[1]}"  # fmt: skip
        return solve_result(robot=robot, q=q, ok=False, error=error, position_err=p_err, orientation_err=r_err, started=started, seeds_tried=tried)  # fmt: skip

    # -- planning ----------------------------------------------------------

    def plan(
        self,
        robot: str,
        start_q: Any,
        goal_pose: Any = None,
        goal_q: Any = None,
        obstacles: Any = None,
        waypoints: int = 20,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        parsed = [parse_obstacle(o) for o in (obstacles or [])]
        world = self._world(robot, parsed)
        model = world.arm.model
        start = _q_vector(start_q, model, "start_q")
        if (goal_pose is None) == (goal_q is None):
            raise ValueError("plan takes exactly one of goal_pose or goal_q")
        n = int(waypoints)
        if not 2 <= n <= 1000:
            raise ValueError("waypoints must be from 2 to 1000")

        def refuse(error: str, **more: Any) -> dict[str, Any]:
            return plan_result(robot=robot, path=None, ok=False, error=error, started=started, collision_free=False, **more)  # fmt: skip

        if not world.within(start):
            return refuse("the start is outside the joint limits", status="INVALID_START_STATE_JOINT_LIMITS")  # fmt: skip
        hit = world.touching(start, 0.0)
        if hit:
            status = "SELF" if hit[1] in _bodies(world) else "WORLD"
            return refuse(f"at the start {hit[0]} touches {hit[1]}", status=f"INVALID_START_STATE_{status}_COLLISION")  # fmt: skip
        margin = _kept(world, start)

        if goal_q is not None:
            goal = _q_vector(goal_q, model, "goal_q")
            if not world.within(goal):
                return refuse("goal_q is outside the joint limits")
            hit = world.touching(goal, 0.0)
            if hit:
                return refuse(f"at goal_q {hit[0]} touches {hit[1]}")
            goals = [goal]
            line = np.linspace(start, goal, n)
        else:
            pos, quat = parse_pose(goal_pose, "goal_pose")
            goals = None
            line = self._straight(world, start, pos, quat, n)

        if line is not None:
            straight = min(margin, _kept(world, line[-1]))
            hit = self._blocked(world, line, straight)
            if hit is None:
                return self._answer(world, line, "straight", straight, started)
            why = f"on the straight line {hit[0]} touches {hit[1]}"
        else:
            why = "the straight line leaves the arm's reach or its joint limits"

        if goals is None:
            goals, reached = self._goals(world, pos, quat, start, line)
            if not goals:
                if not reached:
                    return refuse(f"the goal is out of reach; {why}", status="IK_FAIL")
                return refuse(f"no configuration found that reaches the goal is clear; {why}", status="IK_FAIL")  # fmt: skip
        margin = min(margin, max(_kept(world, g) for g in goals))
        path = self._sample(world, start, goals, margin)
        if path is None:
            return refuse(f"no path found in {self.plan_time:g} s of sampling; {why}", status="SAMPLING_FAIL")  # fmt: skip
        # Judged again, by its own steps and not OMPL's.
        hit = self._blocked(world, path, margin)
        if hit:
            return refuse(f"the sampled path has {hit[0]} touch {hit[1]}", status="SAMPLING_FAIL")  # fmt: skip
        return self._answer(world, _spread(path, n), "rrt_connect", margin, started)

    def _answer(self, world: World, path: np.ndarray, how: str, margin: float, started: float) -> dict[str, Any]:  # fmt: skip
        extra: dict[str, Any] = {}
        if world.arm.speed is not None:
            times = time_path(path, world.arm.speed, world.arm.acceleration)
            extra = {"times": times.tolist(), "duration_s": float(times[-1])}
        poses = [np.concatenate(world.tcp(q)).tolist() for q in path]
        least = min(world.clearance(q)[0] for q in path)
        return plan_result(
            robot=world.arm.model.name,
            path=path,
            ok=True,
            error=None,
            started=started,
            tcp_path=poses,
            method=how,
            margin_m=margin,
            collision_free=True,
            min_clearance_m=None if least == np.inf else least,
            max_joint_step_rad=_joint_jumps(path),
            **extra,
        )

    def _straight(self, world: World, start: np.ndarray, pos: np.ndarray, quat: np.ndarray, n: int) -> np.ndarray | None:  # fmt: skip
        """The joints along the straight line of the TCP, each solved from the one before; None where it breaks off."""
        path = [start]
        for p, r in interpolate_poses(*world.tcp(start), pos, quat, n)[1:]:
            q, p_err, r_err = world.solve(p, r, path[-1], steps=30)
            if not self._reached(p_err, r_err) or np.abs(q - path[-1]).max() > MAX_JOINT_JUMP_RAD:  # fmt: skip
                return None
            path.append(q)
        return np.stack(path)

    def _goals(self, world: World, pos: np.ndarray, quat: np.ndarray, start: np.ndarray, line: np.ndarray | None) -> tuple[list[np.ndarray], bool]:  # fmt: skip
        """Different clear configurations at the goal, and whether any at all reaches it."""
        found: list[np.ndarray] = []
        reached = False
        seeds = self._seeds(world, start if line is None else line[-1])
        for s in seeds:
            q, p_err, r_err = world.solve(pos, quat, s)
            if not self._reached(p_err, r_err):
                continue
            reached = True
            if world.touching(q, 0.0) is None and all(np.abs(q - f).max() > 0.1 for f in found):  # fmt: skip
                found.append(q)
                if len(found) == GOALS:
                    break
        return found, reached

    def _blocked(self, world: World, path: np.ndarray, margin: float) -> tuple[str, str, float] | None:  # fmt: skip
        """What the polyline touches, checked so closely that no point of the arm moves over two margins in between."""
        for a, b in zip(path[:-1], path[1:]):
            steps = max(
                1,
                math.ceil(
                    float(np.abs(b - a) @ world.reach) / (2 * max(margin, MIN_MARGIN_M))
                ),
            )
            for t in np.arange(steps) / steps:
                hit = world.touching(a + (b - a) * t, margin)
                if hit:
                    return hit
        return world.touching(path[-1], margin)

    def _sample(self, world: World, start: np.ndarray, goals: list[np.ndarray], margin: float) -> np.ndarray | None:  # fmt: skip
        """RRT-Connect and shortcutting, in coordinates of metres the arm moves (each joint times its reach), so that one
        resolution holds for every joint."""
        try:
            from ompl import base, geometric, util
        except ImportError as exc:
            raise RuntimeError("OMPL is missing; install the services' `ik-mujoco` extra (the straight line is blocked)") from exc  # fmt: skip
        if not self._seeded:
            # OMPL takes one seed per process, before its first random number.
            util.setLogLevel(util.LogLevel.LOG_ERROR)
            util.RNG.setSeed(self._seed + 1)
            self._seeded = True
        n, reach = len(start), world.reach
        space = base.RealVectorStateSpace(n)
        bounds = base.RealVectorBounds(n)
        for i in range(n):
            bounds.setLow(i, float(world.lower[i] * reach[i]) - 1e-6)
            bounds.setHigh(i, float(world.upper[i] * reach[i]) + 1e-6)
        space.setBounds(bounds)
        setup = geometric.SimpleSetup(space)
        info = setup.getSpaceInformation()

        def joints(state: Any) -> np.ndarray:
            return np.array([state[i] for i in range(n)]) / reach

        setup.setStateValidityChecker(lambda state: world.touching(joints(state), margin) is None)  # fmt: skip
        # The joints' motions add up to at most sqrt(n) times the distance.
        info.setStateValidityCheckingResolution(2 * max(margin, MIN_MARGIN_M) / math.sqrt(n) / space.getMaximumExtent())  # fmt: skip

        def state(q: np.ndarray) -> Any:
            s = space.allocState()
            for i in range(n):
                s[i] = float(q[i] * reach[i])
            return s

        setup.setStartState(state(start))
        ends = base.GoalStates(info)
        for g in goals:
            ends.addState(state(g))
        setup.setGoal(ends)
        planner = geometric.RRTConnect(info)
        planner.setRange(RANGE_M)
        setup.setPlanner(planner)
        setup.solve(self.plan_time)
        if not setup.haveExactSolutionPath():
            return None
        found = setup.getSolutionPath()
        geometric.PathSimplifier(info).simplify(found, SIMPLIFY_TIME_S, True)
        path = np.stack([joints(s) for s in found.getStates()])
        path[0] = start
        return path


def _plain(value: Any) -> Any:
    return value.tolist() if isinstance(value, np.ndarray) else value


def _bodies(world: World) -> set[str]:
    return {world._called(int(g)) for g in np.flatnonzero(world._own)}


def _kept(world: World, q: np.ndarray) -> float:
    """The margin the configuration keeps to the world."""
    hit = world.touching(q, COLLISION_MARGIN_M)
    return COLLISION_MARGIN_M if hit is None else max(0.0, min(COLLISION_MARGIN_M, hit[2]))  # fmt: skip


def _spread(path: np.ndarray, n: int) -> np.ndarray:
    """The same polyline in about ``n`` rows, its corners among them."""
    length = np.linalg.norm(np.diff(path, axis=0), axis=1)
    total = float(length.sum())
    rows = [path[:1]]
    for a, b, l in zip(path[:-1], path[1:], length):
        k = max(1, round((n - 1) * l / total)) if total > 0 else 1
        rows.append(a + (b - a) * (np.arange(1, k + 1) / k)[:, None])
    return np.concatenate(rows)
