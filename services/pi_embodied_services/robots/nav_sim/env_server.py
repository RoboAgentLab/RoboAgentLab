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

"""The nav-sim env server: one navigation episode behind the env contract (env/nav-sim)::

    python -m pi_embodied_services.robots.nav_sim.env_server --task objectnav --scene FloorPlan_Train1_1 --seed 0
    python -m pi_embodied_services.robots.nav_sim.env_server --task pointnav --scene FloorPlan_Train2_3 --seed 4

The episode is AI2-THOR's (:mod:`.ai2thor_env`): RoboTHOR's LoCoBot in a RoboTHOR scene, iTHOR's agent elsewhere; RGB
and metric depth; the pose relative to the start. The server is the gym bridge's facade
(robots/gym_bridge/env_server.py) over that environment, so a step, its checks, the latched success, the episode's
end and code mode are the bridge's. It adds the navigation primitives of
packages/embodied/src/primitives/manifests/nav_sim.json:

- ``env.move_ahead(distance)``: 0.25 m steps, stopping at the first one an obstacle blocks;
- ``env.turn(direction, degrees)``: 30 degree turns; ``env.tilt_camera(direction)``: the camera tilted 30 degrees;
- ``env.stop_here()``: the episode ends where the agent is, and success is judged there, only there;
- ``env.render_camera(depth=True)``: the metric depth; ``env.get_camera_meta``: its intrinsics and the camera's pose
  in the episode's frame;
- ``env.nav_metrics()`` (pi's, not a program's): SPL, the path lengths and the shortest distance left to the goal,
  for the run's record.

Nothing the planner or a program receives tells how far the goal is. A named GPU (``--cuda-device``, else the
deployment's) is AI2-THOR's ``gpu_device``: AI2-THOR maps it to its Vulkan device with ``vulkaninfo``.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable, Sequence
from importlib import metadata
from typing import Any

import numpy as np

from pi_embodied_services.robots.gym_bridge.env_server import GymBridgeFacade, info_view
from pi_embodied_services.robots.nav_sim import ai2thor_env
from pi_embodied_services.robots.nav_sim.ai2thor_env import (
    DOWN,
    LEFT,
    LOOK_DEG,
    MOVE,
    RIGHT,
    STEP_M,
    STOP,
    TURN_DEG,
    UP,
    AI2ThorNav,
)
from pi_embodied_services.utils.gpu import add_cuda_argument, resolve_gpu

#: The simulators behind the navigation contract.
BACKENDS = ("ai2thor",)
#: The camera, its only one.
CAMERA = "rgb"
#: The most one call moves, in metres, and turns, in degrees.
MAX_DISTANCE, MAX_DEGREES = 5.0, 180
#: The navigation methods: each runs one or more of the episode's discrete actions.
NAV_METHODS = ("env.move_ahead", "env.turn", "env.tilt_camera", "env.stop_here")


def multiple(value: Any, unit: float, most: float, name: str) -> int:
    """How many ``unit`` steps ``value`` is: a positive whole multiple of ``unit``, at most ``most``."""
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} is a number, not {value!r}")
    n = round(float(value) / unit) if np.isfinite(float(value)) else 0
    if n < 1 or abs(n * unit - float(value)) > 1e-6:
        raise ValueError(f"{name} is a multiple of {unit:g}, not {value!r}")
    if n * unit > most + 1e-9:
        raise ValueError(f"{name} is at most {most:g}, not {value!r}")
    return n


def ai2thor_version() -> str | None:
    try:
        return f"ai2thor {metadata.version('ai2thor')}"
    except metadata.PackageNotFoundError:
        return None


class NavSimFacade(GymBridgeFacade):
    """A navigation episode (see the module doc). ``controller`` builds AI2-THOR's controller from its initialization
    parameters (default :func:`.ai2thor_env.make_controller`)."""

    SERVICE_NAME = "nav-sim-env"
    MANIFEST = "nav_sim"

    def __init__(
        self,
        *,
        task: str = "objectnav",
        scene: str = "FloorPlan_Train1_1",
        target: str = "",
        seed: int = 0,
        max_steps: int = ai2thor_env.MAX_STEPS,
        width: int = ai2thor_env.WIDTH,
        height: int = ai2thor_env.HEIGHT,
        backend: str = "ai2thor",
        gpu: int | None = None,
        controller: Callable[..., Any] | None = None,
    ):
        if backend not in BACKENDS:
            raise ValueError(f"--backend must be one of {', '.join(BACKENDS)}")
        self._nav_backend = backend
        nav = dict(
            task=task,
            scene=scene,
            target=target.strip(),
            max_steps=int(max_steps),
            width=int(width),
            height=int(height),
        )
        build = controller or ai2thor_env.make_controller

        def make(_spec: str, kwargs: dict, _imports: list, _render: bool) -> AI2ThorNav:
            return AI2ThorNav(
                **kwargs,
                controller=lambda **init: build(
                    **init, **({} if gpu is None else {"gpu_device": int(gpu)})
                ),
            )

        super().__init__(
            env=f"{backend}:{task}",
            seed=seed,
            kwargs=nav,
            success="info:success",
            embodiment="mobile_base",
            render=False,
            make=make,
        )

    def _register_rpc(self) -> None:
        super()._register_rpc()
        self._rpc["env.move_ahead"] = self.move_ahead
        self._rpc["env.turn"] = self.turn
        self._rpc["env.tilt_camera"] = self.tilt_camera
        self._rpc["env.stop_here"] = self.stop_episode
        self._rpc["env.nav_metrics"] = self.nav_metrics
        self._readonly_methods.add("env.nav_metrics")

    # ---- the contract ----

    def get_env_meta(self) -> dict:
        env: AI2ThorNav = self._env
        ep = env.episode
        meta = super().get_env_meta()
        meta.update(
            task=env.nav_task,
            env=self._nav_backend,
            backend=self._nav_backend,
            scene=env.scene,
            # The episode's target type (drawn from the seed unless --target named it); "" for PointNav.
            target=ep.target if ep else env.target_name,
            success_distance=env.success_distance,
            success_doc=self._success_doc(),
            step_m=STEP_M,
            turn_deg=TURN_DEG,
            look_deg=LOOK_DEG,
            fov_deg=env.fov,
            simulator=ai2thor_version(),
        )
        return meta

    def _success_doc(self) -> str:
        env: AI2ThorNav = self._env
        d = f"{env.success_distance:g} m"
        if env.nav_task == "objectnav":
            target = env.episode.target if env.episode else "target"
            where = f"with a {target} in view, within {d} of it"
        else:
            where = f"within {d} of the goal point"
        return (
            f"calling `stop_here` {where}. `stop_here` ends the episode and is judged right there: success is decided by "
            f"the simulator then and only then"
        )

    def render_camera(self, camera_name: str = CAMERA, depth: bool = False):
        if camera_name != CAMERA:
            raise ValueError(f"no camera {camera_name!r} (have: {CAMERA})")
        if not depth:
            return super().render_camera(camera_name)
        frame = self._env.depth
        if frame is None:
            raise ValueError("the simulator gave no depth frame")
        return frame

    def get_camera_meta(self, camera_name: str = CAMERA) -> dict:
        frame = self.render_camera(camera_name)
        return {
            "camera_name": camera_name,
            "height": int(frame.shape[0]),
            "width": int(frame.shape[1]),
            "intrinsic_K": self._env.camera_intrinsics(),
            # In the episode's frame: x right of the start heading, y ahead of it, z up (ai2thor_env.camera_pose).
            "extrinsic_cam2world": self._env.camera_pose(),
            "depth": True,
            "fov_deg": self._env.fov,
        }

    # ---- navigation ----

    def move_ahead(self, distance: float = STEP_M):
        """Forward in 0.25 m steps; stops at the first step an obstacle blocks."""
        n = multiple(distance, STEP_M, MAX_DISTANCE, "distance")
        return self._navigate([MOVE] * n)

    def turn(self, direction: str = "left", degrees: int = TURN_DEG):
        """Turn in place, 30 degrees at a time."""
        if direction not in ("left", "right"):
            raise ValueError(f"direction is left or right, not {direction!r}")
        n = multiple(degrees, TURN_DEG, MAX_DEGREES, "degrees")
        return self._navigate([LEFT if direction == "left" else RIGHT] * n)

    def tilt_camera(self, direction: str = "down"):
        """Tilt the camera 30 degrees."""
        if direction not in ("up", "down"):
            raise ValueError(f"direction is up or down, not {direction!r}")
        return self._navigate([UP if direction == "up" else DOWN])

    def stop_episode(self):
        """End the episode where the agent is; the simulator judges success there."""
        return self._navigate([STOP])

    def nav_metrics(self) -> dict:
        """The episode's success, SPL, path lengths and the shortest distance left to the goal (pi's record)."""
        return self._env.metrics()

    def _navigate(self, actions: list[int]):
        """The actions in order, as ``chunk_step`` runs them, but stopping also at the first blocked move:
        ``(observation, rewards, terminated, truncated, {executed, stopped, info})``."""
        self._check_live()
        rewards: list = []
        stopped = None
        for a in actions:
            if self.stop_requested():
                stopped = "cancelled"
                break
            self._apply(a)
            rewards.append(self._reward)
            if self._ended:
                stopped = self._ended
                break
            if self._info.get("collided"):
                stopped = "collided"
                break
        out = {"executed": len(rewards), "info": info_view(self._info)}
        if stopped:
            out["stopped"] = stopped
        return (
            self._packet(images=True),
            rewards,
            self._terminated,
            self._truncated,
            out,
        )

    def _code_reply(self, method: str, out: Any) -> Any:
        """A navigation call returns what ``chunk_step`` returns a program: the observation without images."""
        if method in NAV_METHODS:
            return super()._code_reply("env.chunk_step", out)
        return super()._code_reply(method, out)


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="The nav-sim env server.")
    p.add_argument("--transport", choices=["http"], default="http")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--task", choices=ai2thor_env.TASKS, default="objectnav")
    p.add_argument("--scene", default="FloorPlan_Train1_1")
    p.add_argument(
        "--target",
        default="",
        help="ObjectNav's target type (default: drawn from the seed among the challenge's types the scene has)",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=ai2thor_env.MAX_STEPS)
    p.add_argument("--width", type=int, default=ai2thor_env.WIDTH)
    p.add_argument("--height", type=int, default=ai2thor_env.HEIGHT)
    p.add_argument("--backend", choices=BACKENDS, default="ai2thor")
    p.add_argument(
        "--parent-watch",
        action="store_true",
        help="watch parent process via stdin pipe and exit when it dies",
    )
    add_cuda_argument(p)
    args = p.parse_args(argv)
    # AI2-THOR reads a GPU index through CUDA_VISIBLE_DEVICES; the physical one goes to it whole.
    gpu = resolve_gpu(args.cuda_device)
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    facade = NavSimFacade(
        task=args.task,
        scene=args.scene,
        target=args.target,
        seed=args.seed,
        max_steps=args.max_steps,
        width=args.width,
        height=args.height,
        backend=args.backend,
        gpu=gpu,
    )
    try:
        facade.serve(
            transport=args.transport,
            host=args.host,
            port=args.port,
            parent_watch=args.parent_watch,
        )
    finally:
        facade.close()


if __name__ == "__main__":
    main()
