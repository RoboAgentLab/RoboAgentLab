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
#
# Ported from github.com/RLinf/RPent @b732f22 (Copyright 2026 The RPent Authors, Apache License, Version 2.0):
# components/sim/libero/control.py (ControlObservation: the mounting base, the support surface, the grip site and the
# OSC controller's configuration) and robots/rl/envs/libero.py (LocalLiberoEnv's renderer and camera calibration).
# Modified by pi-embodied: read inside RLinf's LiberoEnv worker (RPent builds its own in-process ControlEnv), with
# robosuite 1.4's single controller accepted next to 1.5's part controllers; the renderer is a second one beside
# robosuite's own offscreen context, whose GL state is given back after each capture, and the "fast" render settings
# are set only while that renderer is made.

"""Inside the LIBERO env's worker: what RUA-R1's harness reads from the simulator."""

from __future__ import annotations

from typing import Any

import numpy as np

from pi_embodied_services.robots.libero import setpoint

#: RPent's camera names -> LIBERO's.
SIM_CAMERAS: dict[str, str] = {"agentview": "agentview", "wrist": "robot0_eye_in_hand"}
#: RPent's "fast" render quality (RPENT_RENDER_QUALITY's default): 512 px, no multisampling, small shadow maps.
IMAGE_SIZE = 512
_SUPPORTS = (
    "table_body",
    "living_room_table_body",
    "coffee_table_body",
    "floor_body",
)


def _of(value, arm):
    """A per-arm value of robosuite 1.5 (a dict by arm name) or robosuite 1.4's single one."""
    return value[arm] if isinstance(value, dict) else value


def support_surface(native) -> tuple[str, np.ndarray]:
    """The arena's table or floor top, measured from the compiled collision geometry."""
    model, data = native.sim.model, native.sim.data
    try:
        arena = native.model.mujoco_arena
    except AttributeError as exc:
        raise ValueError("general requires the compiled LIBERO arena model") from exc
    support = next(
        (
            (field, body)
            for field in _SUPPORTS
            if (body := getattr(arena, field, None)) is not None
        ),
        None,
    )
    if support is None:
        raise ValueError("general requires a supported LIBERO support body")
    field, body = support
    kind = "floor" if field == "floor_body" else "table"
    root = model.body_name2id(body.get("name"))
    descendants = {root}
    for body in range(root + 1, model.nbody):
        if int(model.body_parentid[body]) in descendants:
            descendants.add(body)
    surfaces = []
    for geom in range(model.ngeom):
        if int(model.geom_bodyid[geom]) not in descendants:
            continue
        if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        rotation = data.geom_xmat[geom].reshape(3, 3)
        point = data.geom_xpos[geom].copy()
        # MuJoCo box=6 and plane=0. A plane's size is not its thickness.
        geom_type = int(model.geom_type[geom])
        if geom_type == 6:
            if np.max(np.abs(rotation[2])) < 1 - 1e-6:
                continue
            point[2] += np.abs(rotation[2]) @ model.geom_size[geom]
        elif kind != "floor" or geom_type != 0 or rotation[2, 2] < 1 - 1e-6:
            continue
        surfaces.append(point)
    if not surfaces:
        raise ValueError(
            "general requires measured LIBERO support collision boxes or an upward floor plane"
        )
    return kind, max(surfaces, key=lambda point: point[2])


def calibration(native) -> dict:
    """The installed base and the support surface."""
    sim = native.sim
    robot = native.robots[0]
    base = sim.model.body_name2id(robot.robot_model.root_body)
    kind, surface = support_surface(native)
    return {
        "base_xyz": sim.data.body_xpos[base].copy(),
        "base_rotation": sim.data.body_xmat[base].reshape(3, 3).copy(),
        "tcp": "grip_site",
        f"{kind}_top_xyz": np.asarray(surface, dtype=float).copy(),
    }


def control_state(native, coordinate_calibration: dict) -> dict:
    """MuJoCo's grip-site frame, the gripper's joints and the active OSC controller's configuration."""
    robot = native.robots[0]
    arm = robot.arms[0] if hasattr(robot, "arms") else None
    controller = setpoint.arm_controller(robot)
    # robosuite 1.4 has no input_type: its use_delta says the same, and its deltas are in the world's axes.
    input_type = getattr(
        controller,
        "input_type",
        "delta" if getattr(controller, "use_delta", True) else "absolute",
    )
    if controller.name != "OSC_POSE" or input_type != "delta":
        raise ValueError("LIBERO RL requires the native delta OSC_POSE controller")
    sim = native.sim
    site = _of(robot.eef_site_id, arm)
    body = sim.model.body_name2id(_of(robot.robot_model.eef_name, arm))
    site_rotation = sim.data.site_xmat[site].reshape(3, 3).copy()
    reference = getattr(controller, "input_ref_frame", "world")
    origin = np.eye(3) if reference == "world" else np.asarray(controller.origin_ori)
    if origin.shape != (3, 3):
        raise ValueError("native OSC origin rotation is unavailable")
    gripper = _of(robot.gripper, arm)
    jaw_axes, qpos = [], []
    for name in gripper.joints:
        joint = sim.model.joint_name2id(name)
        joint_body = sim.model.jnt_bodyid[joint]
        axis_world = (
            sim.data.body_xmat[joint_body].reshape(3, 3) @ sim.model.jnt_axis[joint]
        )
        jaw_axes.append(site_rotation.T @ axis_world)
        qpos.append(float(sim.data.qpos[sim.model.get_joint_qpos_addr(name)]))
    return {
        "coordinate_calibration": coordinate_calibration,
        "jaw_slide_axes_site": np.asarray(jaw_axes),
        "xyz": sim.data.site_xpos[site].copy(),
        "rotation": site_rotation,
        "wrist_to_site_in_site": site_rotation.T
        @ (sim.data.site_xpos[site] - sim.data.body_xpos[body]),
        "control_to_world_rotation": origin.copy(),
        "input_min": np.asarray(controller.input_min).copy(),
        "input_max": np.asarray(controller.input_max).copy(),
        "output_min": np.asarray(controller.output_min).copy(),
        "output_max": np.asarray(controller.output_max).copy(),
        "gripper_qpos": qpos,
    }


class Renderer:
    """RPent's lean renderer: visual geoms only, no sites (robosuite's invisible grip-site cylinder would be in the
    wrist camera's depth), metric depth."""

    def __init__(self, native, size: int = IMAGE_SIZE):
        import mujoco

        self.mujoco, self.native, self.size = mujoco, native, size
        self.model = model = native.sim.model._model
        model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), size)
        model.vis.global_.offheight = max(int(model.vis.global_.offheight), size)
        quality = model.vis.quality
        kept = (int(quality.offsamples), int(quality.shadowsize))
        quality.offsamples, quality.shadowsize = 0, 512
        try:
            self.renderer = mujoco.Renderer(model, height=size, width=size)
        finally:
            # robosuite's own context is made again at a hard reset: it keeps the model's settings.
            quality.offsamples, quality.shadowsize = kept
        self.option = mujoco.MjvOption()
        # Visual geoms only (groups 1 and 2), never collision geoms (group 0), and no sites.
        self.option.geomgroup[:] = [0, 1, 1, 0, 0, 0]
        self.option.sitegroup[:] = 0

    def capture(self, camera: str) -> dict:
        from robosuite.utils import camera_utils

        mujoco, renderer, sim = self.mujoco, self.renderer, self.native.sim
        name, size = SIM_CAMERAS[camera], self.size
        try:
            renderer.update_scene(sim.data._data, camera=name, scene_option=self.option)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
            rgb = np.asarray(renderer.render(), dtype=np.uint8).copy()
            renderer.enable_depth_rendering()
            try:
                metric = np.asarray(renderer.render(), dtype=np.float32).copy()
            finally:
                renderer.disable_depth_rendering()
        finally:
            # robosuite's own offscreen context draws the env's observations: give it the GL state back.
            context = getattr(sim, "_render_context_offscreen", None)
            current = getattr(getattr(context, "gl_ctx", None), "make_current", None)
            if current is not None:
                current()
        extent = float(sim.model.stat.extent)
        near = float(sim.model.vis.map.znear) * extent
        far = float(sim.model.vis.map.zfar) * extent
        return {
            "rgb": rgb,
            "depth": valid_depth(metric, near, far),
            "intrinsic_K": np.asarray(
                camera_utils.get_camera_intrinsic_matrix(sim, name, size, size),
                dtype=np.float64,
            ),
            "extrinsic_cam2world": np.asarray(
                camera_utils.get_camera_extrinsic_matrix(sim, name), dtype=np.float64
            ),
            "depth_near": near,
            "depth_far": far,
        }

    def close(self) -> None:
        self.renderer.close()


def valid_depth(metric: np.ndarray, near: float, far: float) -> np.ndarray:
    """Metric depth with NaN where nothing was hit: at the near plane, at the far plane, not finite."""
    metric = np.asarray(metric, dtype=np.float32)
    if metric.ndim == 3:
        metric = metric[..., 0]
    valid = (
        np.isfinite(metric) & (metric > near * (1 + 1e-4)) & (metric < far * (1 - 1e-5))
    )
    return np.where(valid, metric, np.nan).astype(np.float32)


def on_worker(env_fn):
    """Wrap a LIBERO worker ``env_fn`` so the env answers ``ruar1_control`` (the control state; ``fresh`` measures the
    base and the support surface again, as RPent does at a reset) and ``ruar1_capture`` (one camera's RGB-D with its
    calibration). Neither raises, since an exception would end the worker with the env: a failure is
    ``{"error": ...}``."""

    def fn():
        env = env_fn()
        held: dict[str, Any] = {}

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

        def control(fresh=False):
            rob = scene()
            model = rob.sim.model._model
            if fresh or held.get("calibrated") is not model:
                held["calibration"], held["calibrated"] = calibration(rob), model
            return control_state(rob, held["calibration"])

        def capture(camera):
            rob = scene()
            found = held.get("renderer")
            if found is None or found.model is not rob.sim.model._model:
                if found is not None:
                    found.close()
                found = held["renderer"] = Renderer(rob)
            return found.capture(camera)

        env.ruar1_control = safe(control)
        env.ruar1_capture = safe(capture)
        return env

    return fn
