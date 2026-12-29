# Copyright 2026 The RPent Authors.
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
#
# Modified by pi-embodied: import paths rewritten; healthz service name; HTTP is
# the only --transport.
"""MotorMind mode on LIBERO: what runs where the simulator is.

The env server's facade (``env_server.py``) keeps MotorMind's episode, clock and commands; what reads or writes the
MuJoCo scene itself is here, called through the env worker (``mm_*``): the base frame and the controller's limits,
the side camera's mount, the frames with their calibration, the ground truth for ``--mm-truth`` and the interface
checks' rays, projections and forced body poses.

:func:`on_worker` adds the calls in the env server's own worker; an MSP service's worker gets the same ones from
``msp_hooks.py``. This module is imported there after MuJoCo: it must not import the env server.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from pi_embodied_services.robots.libero import motormind_rig as rig
from pi_embodied_services.robots.libero import setpoint
from pi_embodied_services.utils import ground_truth

#: The bodies tried, in order, for MotorMind's base frame.
MM_BASE_BODIES = ("robot0_base", "robot0_link0", "robot0_fixed_base_link")


# ---------------------------------------------------------------------------
# MotorMind mode: the worker side (the sim lives only in the env worker process)
# ---------------------------------------------------------------------------


def _model(sim):
    """The raw ``mujoco.MjModel`` behind robosuite's wrapper."""
    return getattr(sim.model, "_model", sim.model)


def _mm_base(rob) -> dict:
    """The first of MM_BASE_BODIES the model has: its name and world pose, unrounded."""
    m = rob.sim.model
    for name in MM_BASE_BODIES:
        try:
            i = m.body_name2id(name)
        except Exception:  # noqa: BLE001  robosuite raises ValueError for an unknown name
            continue
        return {
            "body": name,
            "pos": np.asarray(rob.sim.data.body_xpos[i], dtype=np.float64).tolist(),
            "xmat": np.asarray(rob.sim.data.body_xmat[i], dtype=np.float64)
            .reshape(3, 3)
            .tolist(),
        }
    return {"body": None}


def _mm_static(rob) -> dict:
    """What MotorMind reads once at connect: the base pose, the arm controller's output_max and
    reference frame, the control frequency and robosuite's horizon."""
    arm = rob.robots[0]
    ctl = setpoint.arm_controller(arm)
    return {
        "base": _mm_base(rob),
        "output_max": [float(v) for v in np.asarray(ctl.output_max).reshape(-1)[:6]],
        "ref_frame": str(getattr(ctl, "input_ref_frame", "world")),
        "controller": type(ctl).__name__,
        "control_freq": float(rob.control_freq),
        "horizon": int(rob.horizon),
    }


def _mm_scene(rob) -> tuple[list[dict], np.ndarray]:
    """The static geoms the table-top pick considers (welded to the world, rig.TABLE_GEOM_TYPES)
    and the world positions of the free-jointed bodies."""
    sim = rob.sim
    m = _model(sim)
    geoms = []
    for g in range(m.ngeom):
        if int(m.geom_type[g]) not in rig.TABLE_GEOM_TYPES:
            continue
        if int(m.body_weldid[m.geom_bodyid[g]]) != 0:
            continue
        geoms.append(
            {
                "name": sim.model.geom_id2name(g),
                "body": sim.model.body_id2name(int(m.geom_bodyid[g])),
                "type": int(m.geom_type[g]),
                "pos": np.asarray(sim.data.geom_xpos[g], dtype=np.float64),
                "xmat": np.asarray(sim.data.geom_xmat[g], dtype=np.float64).reshape(
                    3, 3
                ),
                "size": np.asarray(m.geom_size[g], dtype=np.float64),
            }
        )
    free = [
        np.asarray(sim.data.body_xpos[m.jnt_bodyid[j]], dtype=np.float64)
        for j in range(m.njnt)
        if int(m.jnt_type[j]) == 0
    ]
    return geoms, np.asarray(free).reshape(-1, 3)


def _mm_mount_side(rob, camera: str = "sideview", agent: str = "agentview") -> dict:
    """Mount ``camera`` by the side rule (rig.side_mount): writes cam_pos / cam_quat / cam_fovy
    and runs ``sim.forward()``. Left where the scene XML put it, with the reason, when the base,
    the table top or a worldbody parent is missing. ``pre`` is the pose before the write."""
    sim = rob.sim
    m = sim.model
    cid = m.camera_name2id(camera)
    parent = m.body_id2name(m.cam_bodyid[cid])
    pre = {
        "pos": np.asarray(m.cam_pos[cid], dtype=np.float64).tolist(),
        "quat_wxyz": np.asarray(m.cam_quat[cid], dtype=np.float64).tolist(),
        "fovy": float(m.cam_fovy[cid]),
    }
    out: dict[str, Any] = {
        "mounted": False,
        "camera": camera,
        "parent": parent,
        "pre": pre,
    }
    base = _mm_base(rob)
    if base["body"] is None:
        return {**out, "reason": "no base body"}
    if parent != "world":
        return {**out, "reason": f"the camera's parent is {parent}, not the worldbody"}
    top = rig.table_top(*_mm_scene(rob))
    if top is None:
        return {**out, "reason": "no static geom carries a free body (no table top)"}
    aid = m.camera_name2id(agent)
    pose = rig.side_mount(base["pos"], top["top_z"], sim.data.cam_xpos[aid])
    m.cam_pos[cid] = pose["eye"]
    m.cam_quat[cid] = pose["quat_wxyz"]
    m.cam_fovy[cid] = m.cam_fovy[aid]
    sim.forward()
    return {
        **out,
        "mounted": True,
        "pos": pose["eye"].tolist(),
        "quat_wxyz": pose["quat_wxyz"].tolist(),
        "fovy": float(m.cam_fovy[cid]),
        "aim_world": pose["aim"].tolist(),
        "standoff_m": pose["standoff"],
        "table_top": top,
        "cam_xpos": np.asarray(sim.data.cam_xpos[cid], dtype=np.float64).tolist(),
        "cam_xmat": np.asarray(sim.data.cam_xmat[cid], dtype=np.float64)
        .reshape(3, 3)
        .tolist(),
    }


def _mm_calibration(sim, cid: int) -> dict:
    return {
        "fovy": float(sim.model.cam_fovy[cid]),
        "cam_xpos": np.asarray(sim.data.cam_xpos[cid], dtype=np.float64).copy(),
        "cam_xmat": np.asarray(sim.data.cam_xmat[cid], dtype=np.float64)
        .reshape(3, 3)
        .copy(),
    }


def _mm_frames(rob, cameras: dict, size: int, depth=()) -> dict:
    """Render ``cameras`` (name -> MuJoCo camera) at ``size`` square, upright (rows flipped):
    ``rgb`` uint8, ``depth`` float32 metres for the names in ``depth`` (robosuite's linearised
    depth, NaN to 0), and each camera's fovy, position and orientation."""
    from robosuite.utils.camera_utils import get_real_depth_map

    sim = rob.sim
    out = {}
    for name, cam in cameras.items():
        cid = sim.model.camera_name2id(cam)
        want = name in depth
        img = sim.render(width=size, height=size, camera_name=cam, depth=want)
        rgb, dep = img if want else (img, None)
        entry = {
            "rgb": np.ascontiguousarray(np.asarray(rgb)[::-1]),
            **_mm_calibration(sim, cid),
        }
        if dep is not None:
            real = get_real_depth_map(sim, np.asarray(dep))
            entry["depth"] = np.ascontiguousarray(
                np.nan_to_num(real[::-1], nan=0.0).astype(np.float32)
            )
        out[name] = entry
    return out


def _mm_truth(rob, state: bool = False) -> dict:
    """Privileged ground truth for mm_truth.jsonl and the tests: the task objects' world poses,
    LIBERO's goal predicates and its success right now (not latched), the hand's world pose, the
    finger joints, the sim time and robosuite's step counter; ``state`` adds the flattened sim
    state."""
    sim = rob.sim
    out: dict[str, Any] = {
        "objects": ground_truth.mujoco_body_poses(sim, rob.obj_body_id),
        "sim_time_s": float(sim.data.time),
        "robosuite_timestep": int(rob.timestep),
    }
    try:
        goal = rob.parsed_problem["goal_state"]
        out["goal"] = [
            {"predicate": [str(v) for v in g], "value": bool(rob._eval_predicate(g))}
            for g in goal
        ]
        out["success_now"] = bool(rob._check_success())
    except Exception as e:  # noqa: BLE001  a task without BDDL predicates
        out["goal_error"] = f"{type(e).__name__}: {e}"
    m = sim.model
    try:
        site = m.site_name2id("gripper0_right_grip_site")
        out["grip_site"] = {
            "pos": np.asarray(sim.data.site_xpos[site], dtype=np.float64).tolist(),
            "xmat": np.asarray(sim.data.site_xmat[site], dtype=np.float64)
            .reshape(3, 3)
            .tolist(),
        }
    except Exception:  # noqa: BLE001  another gripper model
        pass
    arm = rob.robots[0]
    try:
        out["gripper_qpos"] = [
            float(sim.data.qpos[i])
            for i in np.asarray(arm._ref_gripper_joint_pos_indexes["right"]).reshape(-1)
        ]
        out["arm_qpos"] = [
            float(sim.data.qpos[i])
            for i in np.asarray(arm._ref_joint_pos_indexes).reshape(-1)
        ]
    except Exception:  # noqa: BLE001  robosuite 1.4 names them differently
        pass
    if state:
        out["sim_state"] = np.asarray(
            sim.get_state().flatten(), dtype=np.float64
        ).tolist()
    return out


#: The geom groups the cameras draw (and so the rays the depth checks cast): robosuite's offscreen
#: renderer hides group 0, the collision geoms (``render_collision_mesh=False``), and draws the
#: visual group 1. A ray that met collision geoms would stop short of what the camera sees, e.g.
#: 11 mm above the living-room table's visible top.
_RENDERED_GROUPS = np.array([0, 1, 1, 0, 0, 0], dtype=np.uint8)


def _mm_ray(sim, origin, direction) -> dict:
    """The first rendered geom along a world ray: distance (m, along the unit direction), the
    geom and its body; ``dist`` None when nothing is hit."""
    import mujoco

    d = np.asarray(direction, dtype=np.float64).reshape(3)
    d = d / np.linalg.norm(d)
    geom = np.zeros(1, dtype=np.int32)
    t = mujoco.mj_ray(
        _model(sim),
        getattr(sim.data, "_data", sim.data),
        np.asarray(origin, dtype=np.float64).reshape(3),
        d,
        _RENDERED_GROUPS,
        1,
        -1,
        geom,
    )
    if t < 0:
        return {"dist": None, "geom": None, "body": None}
    g = int(geom[0])
    return {
        "dist": float(t),
        "geom": sim.model.geom_id2name(g),
        "body": sim.model.body_id2name(int(_model(sim).geom_bodyid[g])),
    }


def _mm_rays(rob, origins, directions) -> list:
    return [_mm_ray(rob.sim, o, d) for o, d in zip(origins, directions)]


def _mm_project(
    rob,
    cameras: dict,
    size: int,
    points_world=(),
    bodies=(),
    depth_pixels=None,
) -> dict:
    """Per camera (name -> MuJoCo camera): its segmentation render (upright), each world point's
    pixel and the body seen there, each body prefix's pixel count, centroid and bounding box and
    its first body's origin projected, and for ``depth_pixels`` (name -> [[u, v], ...]) the rendered depth
    and a ray-cast distance along the same pixel ray (both as camera z, metres)."""
    from robosuite.utils.camera_utils import get_real_depth_map

    sim = rob.sim
    m = _model(sim)
    names = [sim.model.body_id2name(i) for i in range(m.nbody)]
    out = {}
    for name, cam in cameras.items():
        cid = sim.model.camera_name2id(cam)
        cal = _mm_calibration(sim, cid)
        k = rig.intrinsic(cal["fovy"], size, size)
        c2w = rig.cam2world(cal["cam_xpos"], cal["cam_xmat"])
        seg = np.asarray(
            sim.render(width=size, height=size, camera_name=cam, segmentation=True)
        )[::-1]
        geom_px = np.where(seg[..., 0] == 5, seg[..., 1], -1)  # mjOBJ_GEOM
        body_px = np.where(geom_px >= 0, m.geom_bodyid[np.clip(geom_px, 0, None)], -1)

        def seen(uv) -> dict:
            """What the segmentation render shows at pixel ``uv``: the object type (MuJoCo
            mjtObj: 5 geom, 6 site), the object's name and, for a geom, its body."""
            nothing = {"body": None, "objtype": None, "object": None}
            if uv is None:
                return nothing
            c, r = int(math.floor(uv[0])), int(math.floor(uv[1]))
            if not (0 <= r < size and 0 <= c < size):
                return nothing
            t, i = int(seg[r, c, 0]), int(seg[r, c, 1])
            if t == 5:
                return {
                    "body": names[int(m.geom_bodyid[i])],
                    "objtype": t,
                    "object": sim.model.geom_id2name(i),
                }
            obj = sim.model.site_id2name(i) if t == 6 and i >= 0 else None
            return {**nothing, "objtype": t, "object": obj}

        pts = []
        for p in points_world or ():
            uv = rig.project(k, c2w, p)
            pts.append(
                {
                    "uv": None if uv is None else [uv[0], uv[1]],
                    "z_m": None if uv is None else uv[2],
                    **seen(uv),
                }
            )
        found = {}
        for prefix in bodies or ():
            ids = [i for i, n in enumerate(names) if n and n.startswith(prefix)]
            mask = np.isin(body_px, ids)
            rows, cols = np.nonzero(mask)
            origin = None
            if ids:
                uv = rig.project(k, c2w, sim.data.body_xpos[ids[0]])
                origin = None if uv is None else {"uv": [uv[0], uv[1]], **seen(uv)}
            found[prefix] = {
                "bodies": [names[i] for i in ids],
                "pixels": int(mask.sum()),
                "centroid_uv": None
                if not len(rows)
                else [float(cols.mean() + 0.5), float(rows.mean() + 0.5)],
                "bbox_uv": None
                if not len(rows)
                else [
                    float(cols.min()),
                    float(rows.min()),
                    float(cols.max() + 1),
                    float(rows.max() + 1),
                ],
                "origin": origin,
            }
        depth = []
        want = (depth_pixels or {}).get(name) or []
        if want:
            _rgb, dep = sim.render(width=size, height=size, camera_name=cam, depth=True)
            real = np.nan_to_num(
                get_real_depth_map(sim, np.asarray(dep))[::-1], nan=0.0
            )
            r_c2w = c2w[:3, :3]
            for u, v in want:
                c, r = int(math.floor(u)), int(math.floor(v))
                ray_c = np.array(
                    [(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], 1.0]
                )
                hit = _mm_ray(sim, c2w[:3, 3], r_c2w @ ray_c)
                depth.append(
                    {
                        "uv": [float(u), float(v)],
                        "rendered_z_m": float(real[r, c]),
                        "ray_z_m": None
                        if hit["dist"] is None
                        else hit["dist"] / float(np.linalg.norm(ray_c)),
                        "ray_body": hit["body"],
                    }
                )
        out[name] = {
            "intrinsic": k.tolist(),
            "cam2world": c2w.tolist(),
            "points": pts,
            "bodies": found,
            "depth": depth,
        }
    return out


def _mm_set_body(rob, name: str, pos, quat_xyzw=None) -> dict:
    """Teleport a free-jointed body (``name``, or ``name_main``) to a world pose, zero its
    velocity and run ``sim.forward()`` (privileged test set-up)."""
    sim = rob.sim
    m = _model(sim)
    for candidate in (name, f"{name}_main"):
        try:
            b = sim.model.body_name2id(candidate)
            break
        except Exception:  # noqa: BLE001
            b = None
    if b is None:
        raise ValueError(f"no body {name!r}")
    j = int(m.body_jntadr[b])
    if j < 0 or int(m.jnt_type[j]) != 0:
        raise ValueError(f"{name!r} has no free joint")
    q, dof = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
    data = sim.data
    data.qpos[q : q + 3] = np.asarray(pos, dtype=np.float64).reshape(3)
    if quat_xyzw is not None:
        x, y, z, w = np.asarray(quat_xyzw, dtype=np.float64).reshape(4)
        data.qpos[q + 3 : q + 7] = [w, x, y, z]
    data.qvel[dof : dof + 6] = 0.0
    sim.forward()
    return {
        "body": sim.model.body_id2name(b),
        "pos": np.asarray(sim.data.body_xpos[b]).tolist(),
    }


def on_worker(env_fn):
    """Wrap a LIBERO worker ``env_fn`` so the env answers MotorMind mode's ``mm_*`` calls
    (through the worker's ``env_call``, target ``self``). Like ``_exposing_poses``, nothing
    raises in the worker (an exception there kills it): a failure comes back as ``{"error"}``."""

    def fn():
        env = env_fn()

        def sim_env():
            rob = env
            while hasattr(rob, "env"):
                rob = rob.env
            return rob

        def safe(f):
            def call(*args, **kwargs):
                try:
                    return f(sim_env(), *args, **kwargs)
                except Exception as e:  # noqa: BLE001
                    return {"error": f"{type(e).__name__}: {e}"}

            return call

        env.mm_static = safe(_mm_static)
        env.mm_mount_side = safe(_mm_mount_side)
        env.mm_frames = safe(_mm_frames)
        env.mm_truth = safe(_mm_truth)
        env.mm_rays = safe(_mm_rays)
        env.mm_project = safe(_mm_project)
        env.mm_set_body = safe(_mm_set_body)
        env.mm_scene = safe(lambda rob: {"table_top": rig.table_top(*_mm_scene(rob))})
        return env

    return fn
