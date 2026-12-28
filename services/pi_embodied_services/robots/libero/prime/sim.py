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

"""What a PRIME episode reads from and commands to LIBERO's simulator, inside the env's worker.

The robot's state, the scene's facts, the cameras and the step conversion are ported from
github.com/UMass-Embodied-AGI/PRIME @3fe253a9 (Copyright the PRIME authors, Apache License, Version 2.0):
benchmark_envs/libero.py (frames, state, finger geometry, support surface, gripper command), agent_runtime/cameras.py
(calibration, depth), agent_runtime/tools/snapshots.py (the robot's pixels) and tools/geometry.py (the end effector's
colliders). Modified by pi-embodied: gathered behind :func:`on_worker`, with robosuite 1.5's names beside 1.4's.

The motion planning is pi-embodied's own, **not PRIME's cuRobo planner**: :func:`plan_path` solves inverse kinematics
(damped least squares within the joint limits) along the straight line from the measured TCP pose to the target, the
orientation turning in step, timed by PRIME's smoothstep within PRIME's speed limits. It refuses a path on which the
arm's own collision geoms would touch each other (MuJoCo contacts on a scratch copy, pairs already touching at the
start left out); it does not check the scene, as PRIME's does not. :func:`reachable` is the same test without motion.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

CAMERAS = {"agentview": "agentview", "wrist": "robot0_eye_in_hand"}
SIZE = 512
BASE = "robot0_link0"  # the base frame of every public pose
HAND = "robot0_right_hand"  # the hand frame the TCP offset is told in
# robosuite 1.5 names a gripper's parts gripper0_right_*, 1.4 gripper0_*.
PREFIXES = ("gripper0_right_", "gripper0_")
# The TCP frame is the grip site turned -90 degrees about its z axis: the fingers open along TCP +-y, +z points to
# the fingertips (robosuite's grip site has them open along +-x). Quaternion wxyz.
TCP_FROM_SITE = (math.cos(-math.pi / 4), 0.0, 0.0, math.sin(-math.pi / 4))
# Inverse kinematics: a sample of the path is solved when the TCP is within these of it.
IK_POSITION = 0.0005  # m
IK_ROTATION = 0.005  # rad
IK_ITERATIONS = 80
# A smoothstep's fastest point moves 1.5 times its mean speed.
SMOOTHSTEP_PEAK = 1.5
REACH_SPACING = (0.02, 0.1)  # m, rad between the samples reachable() solves


def rotation(quaternion_wxyz):
    from scipy.spatial.transform import Rotation

    q = np.asarray(quaternion_wxyz, dtype=float)
    return Rotation.from_quat(q[[1, 2, 3, 0]])


def wxyz(rot) -> list[float]:
    return [float(v) for v in rot.as_quat()[[3, 0, 1, 2]]]


def smoothstep(p: float) -> float:
    return p * p * (3.0 - 2.0 * p)


def solve_ik(kin, seed, position, rot):
    """Joints near ``seed`` that put the TCP at ``position`` with rotation ``rot`` (damped least squares, clipped to
    the joint limits), or None."""
    from scipy.spatial.transform import Rotation

    low, high = kin.limits
    q = np.clip(np.asarray(seed, dtype=float), low, high)
    for _ in range(IK_ITERATIONS):
        at, turned = kin.fk(q)
        error = np.r_[
            position - at, (rot * Rotation.from_matrix(turned).inv()).as_rotvec()
        ]
        if (
            np.linalg.norm(error[:3]) <= IK_POSITION
            and np.linalg.norm(error[3:]) <= IK_ROTATION
        ):
            return q
        jacobian = kin.jacobian(q)
        step = jacobian.T @ np.linalg.solve(
            jacobian @ jacobian.T + 1e-4 * np.eye(6), error
        )
        step *= min(1.0, 0.3 / max(1e-12, float(np.abs(step).max())))
        q = np.clip(q + step, low, high)
    return None


def _line(kin, start, position, rot, fractions):
    """The joints at each fraction of the straight line from where ``start`` puts the TCP, or how far it got."""
    from scipy.spatial.transform import Rotation, Slerp

    at, turned = kin.fk(start)
    begin = Rotation.from_matrix(turned)
    turn = Slerp([0.0, 1.0], Rotation.concatenate([begin, rot]))
    touching = kin.contacts(start)
    q, path = np.asarray(start, dtype=float), []
    for fraction in fractions:
        q = solve_ik(
            kin, q, at + fraction * (np.asarray(position) - at), turn([fraction])[0]
        )
        if q is None:
            return (
                path,
                f"no joint solution within the joint limits {fraction:.0%} of the way along the straight line",
            )
        if kin.contacts(q) - touching:
            return (
                path,
                f"the arm would touch itself {fraction:.0%} of the way along the straight line",
            )
        path.append(q)
    return path, None


def plan_path(
    kin, start, position, quaternion_wxyz, dt: float, limits: dict, budget: int
) -> dict:
    """A joint path, one point a control step (the start left out), that moves the TCP on a straight line to the pose
    with PRIME's smoothstep timing, no faster than ``limits`` (translation_m_s, rotation_rad_s, joint_rad_s).
    ``{"joints", "complete", "details"}``; ``complete`` is False when ``budget`` steps cut it short. Without a path:
    ``{"failed": {"reason", "error", "details"}}``."""
    from scipy.spatial.transform import Rotation

    if budget <= 0:
        return {
            "failed": {
                "reason": "control_step_budget",
                "error": "No control steps remain",
                "details": {},
            }
        }
    rot = rotation(quaternion_wxyz)
    at, turned = kin.fk(start)
    distance = float(np.linalg.norm(np.asarray(position) - at))
    angle = float((rot * Rotation.from_matrix(turned).inv()).magnitude())
    steps = max(
        1,
        math.ceil(SMOOTHSTEP_PEAK * distance / (limits["translation_m_s"] * dt) - 1e-9),
        math.ceil(SMOOTHSTEP_PEAK * angle / (limits["rotation_rad_s"] * dt) - 1e-9),
    )
    for _ in range(4):
        path, problem = _line(
            kin,
            start,
            position,
            rot,
            [smoothstep(k / steps) for k in range(1, steps + 1)],
        )
        if problem:
            return {
                "failed": {
                    "reason": "tcp_path_unavailable",
                    "error": f"No path to the TCP pose: {problem}. No motion was executed.",
                    "details": {},
                }
            }
        fastest = float(np.abs(np.diff(np.vstack([start, *path]), axis=0)).max())
        ratio = fastest / (limits["joint_rad_s"] * dt)
        if ratio <= 1.0 + 1e-9:
            break
        steps = math.ceil(steps * ratio)
    joints = [[float(v) for v in q] for q in path[:budget]]
    return {
        "joints": joints,
        "complete": len(joints) == len(path),
        "details": {
            "tcp_path": "straight line",
            "path_distance_m": distance,
            "path_rotation_rad": angle,
        },
    }


def reachable(kin, start, position, quaternion_wxyz) -> bool:
    """Whether :func:`plan_path` would find a path from ``start`` (solved at wider spacing)."""
    from scipy.spatial.transform import Rotation

    rot = rotation(quaternion_wxyz)
    at, turned = kin.fk(start)
    distance = float(np.linalg.norm(np.asarray(position) - at))
    angle = float((rot * Rotation.from_matrix(turned).inv()).magnitude())
    steps = max(
        1, math.ceil(distance / REACH_SPACING[0]), math.ceil(angle / REACH_SPACING[1])
    )
    return (
        _line(kin, start, position, rot, [k / steps for k in range(1, steps + 1)])[1]
        is None
    )


def grip_command(
    target_opening: float,
    bias: float,
    weight: float,
    current: float,
    rate: float,
    force: bool,
):
    """robosuite's gripper action for one step toward a finger opening (each finger travels 0..0.04 m): +1 closes,
    -1 opens, 0 holds; ``force`` closes whatever is between the fingers."""
    if force:
        return 1.0
    wanted = float(np.clip((target_opening - bias) / weight, -1.0, 1.0))
    # command finger 1 rises when the action's sign is negative (PandaGripper.format_action)
    return (
        0.0 if abs(wanted - current) < rate / 2 else (-1.0 if wanted > current else 1.0)
    )


def camera_calibration(camera, height: int, width: int):
    """Pinhole calibration of the low-level rendering camera: intrinsics, camera-to-world (OpenCV axes), near, far.
    Pixel integer (0, 0) addresses the top-left pixel centre, so the principal point includes -0.5."""
    if camera.orthographic:
        raise ValueError("camera_calibration requires a perspective camera")
    near, far = float(camera.frustum_near), float(camera.frustum_far)
    span = float(camera.frustum_top - camera.frustum_bottom)
    if near <= 0 or span <= 0 or far <= near:
        raise ValueError("Invalid camera frustum")
    focal = height * near / span
    k = np.array(
        [
            [focal, 0, (width - 1) / 2 - camera.frustum_center * focal / near],
            [0, focal, height * camera.frustum_top / span - 0.5],
            [0, 0, 1.0],
        ]
    )
    forward = np.asarray(camera.forward, dtype=float).copy()
    forward /= np.linalg.norm(forward)
    up = np.asarray(camera.up, dtype=float).copy()
    up -= up.dot(forward) * forward
    up /= np.linalg.norm(up)
    right = np.cross(forward, up)
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack((right, -up, forward))
    transform[:3, 3] = camera.pos
    return k, transform, near, far


def hull(vertices) -> tuple[np.ndarray, np.ndarray]:
    """The convex hull of ``vertices``: its points and its triangles, wound outward."""
    from scipy.spatial import ConvexHull

    found = ConvexHull(np.asarray(vertices, dtype=float))
    index = {int(v): i for i, v in enumerate(found.vertices)}
    points = found.points[found.vertices]
    faces = np.array(
        [[index[int(v)] for v in simplex] for simplex in found.simplices],
        dtype=np.int64,
    )
    centre = points.mean(axis=0)
    a, b, c = (points[faces[:, i]] for i in range(3))
    inward = np.einsum("ij,ij->i", np.cross(b - a, c - a), a - centre) < 0
    faces[inward] = faces[inward][:, [0, 2, 1]]
    return points, faces


BOX = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)


class Scene:
    """The live LIBERO scene (a robosuite env) as PRIME's backend reads it."""

    def __init__(self, rob):
        import mujoco

        self.mujoco, self.rob = mujoco, rob
        self.model, self.data = rob.sim.model._model, rob.sim.data._data
        model = self.model
        self.base = self.body(BASE)
        self.site = self.named(mujoco.mjtObj.mjOBJ_SITE, "grip_site")
        joints = [
            self.id(mujoco.mjtObj.mjOBJ_JOINT, f"robot0_joint{i}") for i in range(1, 8)
        ]
        self.arm_qpos = np.array([model.jnt_qposadr[j] for j in joints])
        self.arm_dof = np.array([model.jnt_dofadr[j] for j in joints])
        self.limits = (
            model.jnt_range[joints, 0].copy(),
            model.jnt_range[joints, 1].copy(),
        )
        self.fingers = [
            self.named(mujoco.mjtObj.mjOBJ_JOINT, f"finger_joint{i}") for i in (1, 2)
        ]
        self.finger_bodies = {
            "left": self.named(mujoco.mjtObj.mjOBJ_BODY, "leftfinger"),
            "right": self.named(mujoco.mjtObj.mjOBJ_BODY, "rightfinger"),
        }
        self.hand_body = self.named(mujoco.mjtObj.mjOBJ_BODY, "right_gripper")
        self.scratch = mujoco.MjData(
            model
        )  # kinematics of targets, never the live state
        root = self.hand_body
        while model.body_parentid[root] != 0:
            root = int(model.body_parentid[root])
        self.robot_bodies = self.subtree(root)
        self.robot_geoms = np.flatnonzero(
            np.isin(model.geom_bodyid, sorted(self.robot_bodies))
        )
        gripper = rob.robots[0].gripper
        self.gripper = gripper["right"] if isinstance(gripper, dict) else gripper
        actuators = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
            for n in self.gripper.actuators
        ]
        ranges = model.actuator_ctrlrange[actuators]
        # robosuite: finger target = bias + weight * command, command in [-1, 1], -1 open
        self.grip_bias = 0.5 * (ranges[:, 1] + ranges[:, 0])
        self.grip_weight = 0.5 * (ranges[:, 1] - ranges[:, 0])
        # The command's change per control step: robosuite 1.5 formats the gripper's action once a control step
        # (its composite controller's set_goal), 1.4 once a physics step.
        physics_steps = round(1.0 / (rob.control_freq * model.opt.timestep))
        per_step = (
            1 if hasattr(rob.robots[0], "composite_controller") else physics_steps
        )
        self.grip_rate = float(self.gripper.speed) * per_step
        self.renderers: dict[str, Any] = {}
        self._finger_geoms: dict[str, list] = {}
        self._fingers_described = None

    # ---- names and frames --------------------------------------------------------------------------------------

    def id(self, kind, name: str) -> int:
        index = self.mujoco.mj_name2id(self.model, kind, name)
        if index < 0:
            raise ValueError(f"no {kind.name} named {name!r} in the LIBERO scene")
        return int(index)

    def named(self, kind, part: str) -> int:
        for prefix in PREFIXES:
            index = self.mujoco.mj_name2id(self.model, kind, prefix + part)
            if index >= 0:
                return int(index)
        raise ValueError(
            f"no {kind.name} named {' or '.join(p + part for p in PREFIXES)} in the LIBERO scene"
        )

    def body(self, name: str) -> int:
        return self.id(self.mujoco.mjtObj.mjOBJ_BODY, name)

    def subtree(self, root: int) -> set[int]:
        bodies = {int(root)}
        for body in range(self.model.nbody):  # a body's parent has a lower id
            if int(self.model.body_parentid[body]) in bodies:
                bodies.add(body)
        return bodies

    def base_frame(self, data=None):
        data = self.data if data is None else data
        return data.xmat[self.base].reshape(3, 3).copy(), data.xpos[self.base].copy()

    def tcp_world(self, data=None):
        """The TCP's world position and rotation matrix (the grip site turned by TCP_FROM_SITE)."""
        data = self.data if data is None else data
        turned = (
            data.site_xmat[self.site].reshape(3, 3)
            @ rotation(TCP_FROM_SITE).as_matrix()
        )
        return data.site_xpos[self.site].copy(), turned

    def tcp_base(self, data=None):
        world, origin = self.base_frame(data)
        position, turned = self.tcp_world(data)
        return world.T @ (position - origin), world.T @ turned

    # ---- kinematics on the scratch copy (plan_path's ``kin``) ---------------------------------------------------

    def _pose(self, q):
        scratch = self.scratch
        scratch.qpos[:] = self.data.qpos
        scratch.qpos[self.arm_qpos] = q
        self.mujoco.mj_kinematics(self.model, scratch)
        return scratch

    def fk(self, q):
        return self.tcp_base(self._pose(q))

    def jacobian(self, q):
        mujoco, scratch = self.mujoco, self._pose(q)
        mujoco.mj_comPos(self.model, scratch)
        jacp, jacr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, scratch, jacp, jacr, self.site)
        world, _ = self.base_frame(scratch)
        return np.vstack(
            [world.T @ jacp[:, self.arm_dof], world.T @ jacr[:, self.arm_dof]]
        )

    def contacts(self, q) -> set:
        """The pairs of the robot's own collision geoms that touch with the arm at ``q``."""
        mujoco, scratch = self.mujoco, self._pose(q)
        mujoco.mj_collision(self.model, scratch)
        own = set(int(g) for g in self.robot_geoms)
        return {
            (int(c.geom1), int(c.geom2))
            for c in scratch.contact[: scratch.ncon]
            if c.dist < 0 and int(c.geom1) in own and int(c.geom2) in own
        }

    def arm(self):
        return self.data.qpos[self.arm_qpos].copy()

    # ---- what the model is told once ---------------------------------------------------------------------------

    def support_surface(self):
        """(kind, robot-base z) of the table's highest collision box top, or of the floor without a table
        (LIBERO-Object). Assumes a level base frame."""
        mujoco, model, data = self.mujoco, self.model, self.data
        tables, floors = [], []
        for geom in range(model.ngeom):
            if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
                continue
            body = (
                mujoco.mj_id2name(
                    model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom])
                )
                or ""
            )
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom) or ""
            if (
                "table" in body.lower()
                and model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX
            ):
                extent = (
                    np.abs(data.geom_xmat[geom].reshape(3, 3)[2])
                    @ model.geom_size[geom]
                )
                tables.append(float(data.geom_xpos[geom][2] + extent))
            elif (
                model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_PLANE
                and "floor" in name.lower()
            ):
                floors.append(float(data.geom_xpos[geom][2]))
        base = float(data.xpos[self.base][2])
        if tables:
            return ["tabletop", max(tables) - base]
        if floors:
            return ["floor", max(floors) - base]
        raise RuntimeError("no table or floor in the LIBERO scene")

    def hand_to_tcp(self):
        hand = self.body(HAND)
        return (
            self.data.xmat[hand].reshape(3, 3).T
            @ (self.data.site_xpos[self.site] - self.data.xpos[hand])
        ).tolist()

    def eef(self):
        """The hand's and the fingers' compiled colliders in TCP-local metres, the fingers closed."""
        mujoco, model, data = self.mujoco, self.model, self.data
        position, turned = self.tcp_world()
        components = []
        bodies = [
            ("hand", self.hand_body, None),
            *((f"{s}_finger", b, s) for s, b in self.finger_bodies.items()),
        ]
        for name, body, finger in bodies:
            axis, displacement = np.zeros(3), 0.0
            if finger is not None:
                joint = self.fingers[0 if finger == "left" else 1]
                # Signed opening axis: a finger whose joint opens toward negative values (finger_joint2, range
                # [-0.04, 0]) opens along -axis, and its displacement is the opening's magnitude.
                sign = 1.0 if model.jnt_range[joint, 1] > 0 else -1.0
                axis = sign * (data.xmat[body].reshape(3, 3) @ model.jnt_axis[joint])
                displacement = sign * float(data.qpos[model.jnt_qposadr[joint]])
            for geom in np.flatnonzero(model.geom_bodyid == body):
                if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
                    continue
                kind = model.geom_type[geom]
                if kind == mujoco.mjtGeom.mjGEOM_MESH:
                    mesh = model.geom_dataid[geom]
                    start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                    vertices, faces = hull(model.mesh_vert[start : start + count])
                elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                    vertices, faces = hull(BOX * model.geom_size[geom])
                else:
                    raise ValueError(f"Unsupported EEF collider {geom}: {kind}")
                world = (
                    vertices @ data.geom_xmat[geom].reshape(3, 3).T
                    + data.geom_xpos[geom]
                )
                components.append(
                    {
                        "body": name,
                        "finger": finger,
                        "opening_axis_tcp": (axis @ turned).tolist(),
                        "geom_id": int(geom),
                        "vertices": (
                            (world - displacement * axis - position) @ turned
                        ).tolist(),
                        "faces": faces.tolist(),
                    }
                )
        return {"components": components}

    def static(self) -> dict:
        names = [f"joint{i}" for i in range(1, 8)]
        return {
            "limits": {
                n: [float(lo), float(hi)] for n, lo, hi in zip(names, *self.limits)
            },
            "hand_to_tcp": self.hand_to_tcp(),
            "surface": self.support_surface(),
            "eef": self.eef(),
            "control_dt": 1.0 / float(self.rob.control_freq),
        }

    # ---- the robot's state -------------------------------------------------------------------------------------

    def finger_geoms(self, side):
        """[(geom id, vertices in the geom frame, is a pad)] of the finger body and its subtree (robosuite's
        fingertip bodies carry the pads); non-mesh geoms by their bounding boxes."""
        if side not in self._finger_geoms:
            mujoco, model = self.mujoco, self.model
            bodies = self.subtree(self.finger_bodies[side])
            geoms = []
            for geom in np.flatnonzero(np.isin(model.geom_bodyid, sorted(bodies))):
                if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
                    continue
                if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
                    mesh = model.geom_dataid[geom]
                    start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                    vertices = model.mesh_vert[start : start + count].astype(float)
                else:
                    center, half = model.geom_aabb[geom][:3], model.geom_aabb[geom][3:]
                    vertices = center + BOX * half
                name = (
                    mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(geom)) or ""
                )
                geoms.append((int(geom), vertices, "pad" in name.lower()))
            if not geoms:
                raise RuntimeError(f"no collision geometry on the {side} finger")
            self._finger_geoms[side] = geoms
        return self._finger_geoms[side]

    def finger_points(self, side, pads_only=False):
        data = self.data
        return np.concatenate(
            [
                vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
                for geom, vertices, pad in self.finger_geoms(side)
                if pad or not pads_only
            ]
        )

    def describe_fingers(self):
        model, data = self.model, self.data
        position, turned = self.tcp_world()
        pads, everything, axes = {}, [], {}
        for side, joint in zip(("left", "right"), self.fingers):
            body = int(model.jnt_bodyid[joint])
            axis = data.xmat[body].reshape(3, 3) @ model.jnt_axis[joint]
            displacement = float(data.qpos[model.jnt_qposadr[joint]])

            def closed(points, axis=axis, displacement=displacement):
                # the finger closed: its points moved back along the joint axis by the joint's displacement
                return (points - displacement * axis - position) @ turned

            points = closed(self.finger_points(side))
            everything.append(points)
            if any(pad for _, _, pad in self.finger_geoms(side)):
                pad_points = closed(self.finger_points(side, pads_only=True))
                pads[side] = {
                    "min": pad_points.min(axis=0).round(6).tolist(),
                    "max": pad_points.max(axis=0).round(6).tolist(),
                }
            # opening direction: the joint axis signed so that opening is positive displacement
            axes[side] = np.round(
                (axis if displacement >= 0 else -axis) @ turned, 4
            ).tolist()
        everything = np.concatenate(everything)
        return {
            "frame": "tcp",
            "units": "metres",
            "source": "the LIBERO scene's compiled robosuite PandaGripper collision geoms",
            "pad_collision_bounds_at_zero_finger_displacement": pads,
            "finger_collision_z_range_tcp": [
                round(float(everything[:, 2].min()), 6),
                round(float(everything[:, 2].max()), 6),
            ],
            "opening_translation": (
                f"The left finger opens along TCP {axes['left']} and the right along "
                f"{axes['right']}, each by its measured displacement. Bounds describe "
                "collision geometry, not guaranteed contact or free space."
            ),
        }

    def state(self) -> dict:
        from scipy.spatial.transform import Rotation

        model, data = self.model, self.data
        names = [f"joint{i}" for i in range(1, 8)]
        position = data.qpos[self.arm_qpos]
        velocity = data.qvel[self.arm_dof]
        raw = [
            (
                float(data.qpos[model.jnt_qposadr[j]]),
                float(data.qvel[model.jnt_dofadr[j]]),
            )
            for j in self.fingers
        ]
        # (opening, opening velocity) per finger, positive when opening (finger_joint2 runs negative)
        fingers = [(abs(p), v if p >= 0 else -v) for p, v in raw]
        at, turned = self.tcp_base()
        if self._fingers_described is None:
            self._fingers_described = self.describe_fingers()
        world, origin = self.base_frame()
        base_z = (
            np.concatenate([self.finger_points(side) for side in ("left", "right")])
            @ world[:, 2]
        )
        base_z -= origin @ world[:, 2]
        return {
            "joint_position": {
                **{n: float(p) for n, p in zip(names, position)},
                "gripper_width": sum(p for p, _ in fingers),
            },
            "joint_velocity": {
                **{n: float(v) for n, v in zip(names, velocity)},
                "gripper_width": sum(v for _, v in fingers),
            },
            "tcp_pose": [*(float(v) for v in at), *wxyz(Rotation.from_matrix(turned))],
            "tcp_pose_frame": "robot_base",
            "tcp_axes_base": {
                axis: turned[:, i].tolist() for i, axis in enumerate(("x", "y", "z"))
            },
            "finger_collision_geometry": self._fingers_described,
            "finger_collision_z_range_base": [float(base_z.min()), float(base_z.max())],
            "finger_position": {"left": raw[0][0], "right": raw[1][0]},
        }

    # ---- the cameras -------------------------------------------------------------------------------------------

    def _renderer(self, kind):
        """PRIME's two renderers: the pictures', and a single-sample one for depth and segmentation (MSAA resolves
        depth off the pixel centre)."""
        mujoco, model = self.mujoco, self.model
        if kind not in self.renderers:
            samples = model.vis.quality.offsamples
            # LIBERO's scenes declare a 640x480 offscreen buffer; the renderer's own must hold a SIZE picture.
            glob = model.vis.global_
            buffer = (glob.offwidth, glob.offheight)
            if kind == "depth":
                model.vis.quality.offsamples = 0
            glob.offwidth, glob.offheight = max(buffer[0], SIZE), max(buffer[1], SIZE)
            try:
                renderer = mujoco.Renderer(model, height=SIZE, width=SIZE)
            finally:
                model.vis.quality.offsamples = samples
                glob.offwidth, glob.offheight = buffer
            if kind == "rgb":
                renderer._scene_option.geomgroup[0] = (
                    0  # robosuite's collision geometry
                )
                # robosuite's sites are markers, not measured surfaces: drawn, they put points at the TCP
                renderer._scene_option.sitegroup[:] = 0
            self.renderers[kind] = renderer
        return self.renderers[kind]

    def capture(self) -> dict:
        """Per camera: the picture, the rendered depth with its calibration in the robot base, the robot's pixels."""
        mujoco, data = self.mujoco, self.data
        rgb, deep = self._renderer("rgb"), self._renderer("depth")
        world, origin = self.base_frame()
        to_base = np.eye(4)
        to_base[:3, :3], to_base[:3, 3] = world.T, -world.T @ origin
        out = {}
        try:
            for name, camera_name in CAMERAS.items():
                rgb.update_scene(data, camera=camera_name)
                picture = np.asarray(rgb.render(), dtype=np.uint8).copy()
                camera = mujoco.mjv_averageCamera(
                    rgb.scene.camera[0], rgb.scene.camera[1]
                )
                k, camera_to_world, near, far = camera_calibration(camera, SIZE, SIZE)
                deep.update_scene(data, camera=-1, scene_option=rgb._scene_option)
                for target in deep.scene.camera:
                    for field in ("pos", "forward", "up"):
                        getattr(target, field)[:] = getattr(camera, field)
                    for field in (
                        "frustum_center",
                        "frustum_width",
                        "frustum_top",
                        "frustum_bottom",
                        "frustum_near",
                        "frustum_far",
                        "orthographic",
                    ):
                        setattr(target, field, getattr(camera, field))
                deep.enable_depth_rendering()
                try:
                    depth = deep.render().copy()
                finally:
                    deep.disable_depth_rendering()
                deep.enable_segmentation_rendering()
                try:
                    segmentation = deep.render().copy()
                finally:
                    deep.disable_segmentation_rendering()
                robot = (
                    segmentation[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
                ) & np.isin(segmentation[..., 0], self.robot_geoms)
                out[name] = {
                    "rgb": picture,
                    "depth": np.asarray(depth, dtype=np.float32),
                    "intrinsics": k,
                    "camera_to_base": to_base @ camera_to_world,
                    "near": near,
                    "far": far,
                    "robot": robot,
                }
        finally:
            # robosuite's own offscreen context draws the env's observations: give it the GL state back.
            context = getattr(self.rob.sim, "_render_context_offscreen", None)
            current = getattr(getattr(context, "gl_ctx", None), "make_current", None)
            if current is not None:
                current()
        return out

    # ---- one control step --------------------------------------------------------------------------------------

    def command(self, joints, width: float, force_close: bool) -> dict:
        """The step toward these joint targets and finger opening: the grip site's pose with the arm at ``joints``
        (world frame), which the OSC takes as its goal, and the gripper's action."""
        targets = np.asarray([*joints, width], dtype=float)
        if targets.shape != (8,) or not np.isfinite(targets).all():
            raise ValueError(
                "a LIBERO step takes 7 arm joint targets and one finger opening"
            )
        scratch = self._pose(targets[:7])
        current = float(self.gripper.current_action[0])
        grip = grip_command(
            targets[7] / 2,
            float(self.grip_bias[0]),
            float(self.grip_weight[0]),
            current,
            self.grip_rate,
            force_close,
        )
        return {
            "position": scratch.site_xpos[self.site].copy(),
            "rotation": scratch.site_xmat[self.site].reshape(3, 3).copy(),
            "grip": grip,
        }

    def close(self) -> None:
        for renderer in self.renderers.values():
            renderer.close()
        self.renderers = {}


def on_worker(env_fn):
    """Wrap a LIBERO worker ``env_fn`` (already wrapped by ``eta0.on_worker``, whose ``eta0_goal`` sets the OSC's
    goal) so the env answers ``prime_static``, ``prime_state``, ``prime_capture``, ``prime_plan``,
    ``prime_reachable`` and ``prime_command``. None raises, since an exception would end the worker with the env: a
    failure is ``{"error": ...}``."""
    from pi_embodied_services.robots.libero import eta0

    def fn():
        env = env_fn()
        held: dict[str, Any] = {}

        def scene() -> Scene:
            rob = env
            while hasattr(rob, "env"):
                rob = rob.env
            found = held.get("scene")
            if (
                found is None
                or found.model is not rob.sim.model._model
                or found.data is not rob.sim.data._data
            ):
                if found is not None:
                    found.close()
                found = held["scene"] = Scene(rob)
            return found

        def safe(f):
            def call(*args, **kwargs):
                try:
                    return f(*args, **kwargs)
                except Exception as e:  # noqa: BLE001
                    return {"error": f"{type(e).__name__}: {e}"}

            return call

        def plan(position, quaternion, dt, limits, budget):
            s = scene()
            return plan_path(
                s,
                s.arm(),
                np.asarray(position, dtype=float),
                quaternion,
                dt,
                limits,
                int(budget),
            )

        def reach(positions, quaternions):
            s = scene()
            start = s.arm()
            return {
                "reachable": [
                    reachable(s, start, np.asarray(p, dtype=float), q)
                    for p, q in zip(positions, quaternions)
                ]
            }

        def command(joints, width, force_close):
            s = scene()
            goal = s.command(joints, width, force_close)
            data, frame = s.data, s.body(eta0.FRAME)
            world, origin = data.xmat[frame].reshape(3, 3), data.xpos[frame]
            answer = env.eta0_goal(
                {
                    "position_m": (world.T @ (goal["position"] - origin)).tolist(),
                    "quaternion_wxyz": eta0.matrix_to_quaternion_wxyz(
                        world.T @ goal["rotation"]
                    ),
                }
            )
            if isinstance(answer, dict) and answer.get("error"):
                return answer
            return {"grip": goal["grip"]}

        env.prime_static = safe(lambda: scene().static())
        env.prime_state = safe(lambda: scene().state())
        env.prime_capture = safe(lambda: scene().capture())
        env.prime_plan = safe(plan)
        env.prime_reachable = safe(reach)
        env.prime_command = safe(command)
        return env

    return fn
