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
- with ``--map``: ``env.nav_map()``, the floor map the episode's depth frames built (mapping.py), and
  ``env.go_to(right, ahead)``, which walks the shortest path that map has to a point of the episode's frame;
- with ``--scan``: ``env.scan(beams, sectors)``, the planar range scan of the current depth frame over the camera's
  field of view (scan.py), whose summary also rides in every observation as ``state.scan``;
- with ``--back-project``: ``env.back_project(row, col)``, where a pixel of the current image is, in the episode's
  frame, from the depth frame;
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
    wrap,
)
from pi_embodied_services.robots.nav_sim.mapping import (
    OCCUPIED,
    FloorMap,
    headings,
)
from pi_embodied_services.robots.nav_sim.scan import (
    LOCOBOT_BODY,
    Scan,
    planar_scan,
    summarize,
)
from pi_embodied_services.robots.nav_sim.scene_graph import SceneGraph
from pi_embodied_services.utils import back_projection
from pi_embodied_services.utils.gpu import add_cuda_argument, resolve_gpu

#: The simulators behind the navigation contract.
BACKENDS = ("ai2thor",)
#: The camera, its only one.
CAMERA = "rgb"
#: The most one call moves, in metres, and turns, in degrees.
MAX_DISTANCE, MAX_DEGREES = 5.0, 180
#: The navigation methods: each runs one or more of the episode's discrete actions.
NAV_METHODS = (
    "env.move_ahead",
    "env.turn",
    "env.tilt_camera",
    "env.stop_here",
    "env.go_to",
)
#: ``env.go_to``: the actions one call may take by default and at most, the plans it makes before it gives up, and
#: how far from an occupied goal it looks for a free cell to stand in, in metres.
GO_TO_ACTIONS, GO_TO_MOST, GO_TO_PLANS, GOAL_SLACK = 60, 200, 8, 0.5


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
    #: Every how many pixels of a depth frame, each way, the map reads one.
    MAP_STRIDE = 4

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
        mapping: bool = False,
        scene_graph: bool = False,
        scan: bool = False,
        back_project: bool = False,
        controller: Callable[..., Any] | None = None,
    ):
        if backend not in BACKENDS:
            raise ValueError(f"--backend must be one of {', '.join(BACKENDS)}")
        self._nav_backend = backend
        self._mapping = bool(mapping)
        self._map: FloorMap | None = None
        self._graphing = bool(scene_graph)
        self._graph: SceneGraph | None = None
        # Set before the bridge's first reset, whose observation already carries the scan.
        self._scanning = bool(scan)
        self._scan: Scan | None = None
        self._projecting = bool(back_project)
        nav = dict(
            task=task,
            scene=scene,
            target=target.strip(),
            max_steps=int(max_steps),
            width=int(width),
            height=int(height),
            segmentation=self._graphing,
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
        self._rpc["env.nav_map"] = self.nav_map
        self._rpc["env.go_to"] = self.go_to
        self._rpc["env.scene_graph"] = self.scene_graph
        self._rpc["env.scan"] = self.scan
        self._rpc["env.back_project"] = self.back_project

    def _has(self, capability: str) -> bool:
        return {
            "nav_map": self._mapping,
            "scene_graph": self._graphing,
            "lidar": self._scanning,
            "back_project": self._projecting,
        }.get(capability, False)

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
            map=self._mapping,
            scene_graph=self._graphing,
            scan=self._scanning,
            back_project=self._projecting,
        )
        if self._scanning:
            meta["state_keys"] = [*meta["state_keys"], "scan"]
        return meta

    # ---- the floor map (mapping.py) ----

    def reset(self, seed: int | None = None):
        # The bridge's reset returns the new episode's first observation: no scan of the last episode's frame in it.
        self._scan = None
        out = super().reset(seed)
        if self._mapping:
            # The floor is the start's own height below the agent: its height above the floor, which a robot knows.
            self._map = self._new_map()
        if self._graphing:
            self._graph = SceneGraph()
        self._see(None)
        return out

    def _new_map(self) -> FloorMap:
        return FloorMap(
            cell=STEP_M,
            floor_z=-float(self._env.episode.start["y"]),
            stride=self.MAP_STRIDE,
        )

    def _apply(self, action: Any) -> None:
        super()._apply(action)
        self._see(action)

    def _see(self, action: Any) -> None:
        """Add what the camera sees now, and what the last action told, to the map and to the scene graph."""
        # What the camera sees may have changed: the scan is read again when next asked for (_current_scan).
        self._scan = None
        if self._graph is not None:
            self._graph.observe(self._steps, self._env.seen_objects())
        m = self._map
        if m is None:
            return
        right, ahead, heading = (float(v) for v in self._obs["pose"])
        if self._env.depth is not None:
            m.integrate(
                self._env.depth, self._env.camera_intrinsics(), self._env.camera_pose()
            )
        m.stand(right, ahead)
        # Only a move is ever blocked (ai2thor_env sets `collided` on a failed MoveAhead).
        if action is not None and self._info.get("collided"):
            m.block(right, ahead, heading, STEP_M)

    def _need_map(self) -> FloorMap:
        if self._map is None:
            raise ValueError("this run keeps no map: start it with --nav-map")
        return self._map

    def nav_map(self, pixels: int = 16) -> dict:
        """The floor map of the episode so far (see mapping.py): its numbers, its frontiers, and its picture from
        above with the start heading up."""
        m = self._need_map()
        if (
            isinstance(pixels, bool)
            or not isinstance(pixels, int)
            or not 4 <= pixels <= 32
        ):
            raise ValueError(f"pixels is a whole number from 4 to 32, not {pixels!r}")
        agent = [float(v) for v in self._obs["pose"]]
        return {**m.summary(agent), "image": m.render(agent, pixels=pixels)}

    def scene_graph(self, types: list[str] | None = None) -> dict:
        """The objects the episode's camera has shown so far and their relations (see scene_graph.py), from the
        simulator's segmentation: ground truth about what was seen, nothing about what was not. ``types`` keeps
        the objects of those types."""
        if self._graph is None:
            raise ValueError(
                "this run keeps no scene graph: start it with --nav-scene-graph"
            )
        return self._graph.view(types)

    # ---- the range scan (scan.py) ----

    def scan(self, beams: int | None = None, sectors: int | None = None) -> dict:
        """The planar range scan of what the camera sees now (see scan.py): ``beams`` ranges over its horizontal field
        of view, how they were read, and their summary over ``sectors`` (by default 5, or every beam when there are
        fewer)."""
        if not self._scanning:
            raise ValueError("this run reads no range scan: start it with --nav-scan")
        s = self._current_scan() if beams is None else self._read_scan(beams)
        if s is None:
            raise ValueError("the simulator gave no depth frame")
        return s.view(self._steps, sectors)

    def _current_scan(self) -> Scan | None:
        """The scan of the current frame at its default beams, read once per frame (None without a depth frame)."""
        if self._scan is None:
            self._scan = self._read_scan(None)
        return self._scan

    def _read_scan(self, beams: int | None) -> Scan | None:
        if self._env.depth is None:
            return None
        return planar_scan(
            self._env.depth,
            self._env.camera_intrinsics(),
            self._env.camera_pose(),
            # The floor the map uses: the start's own height below the agent.
            floor_z=-float(self._env.episode.start["y"]),
            beams=beams,
            # A RoboTHOR scene's agent is the LoCoBot (ai2thor_env's agentMode), whose camera tilted down sees its
            # own base; iTHOR's agent never sees itself.
            body=LOCOBOT_BODY if self._env.robothor else None,
        )

    # ---- a pixel's place (utils/back_projection.py) ----

    def back_project(
        self,
        row: int | None = None,
        col: int | None = None,
        *,
        row_range=None,
        col_range=None,
        height_min: float | None = None,
        height_max: float | None = None,
        pixels=None,
    ) -> Any:
        """Where a pixel of the current image is: ``right`` and ``ahead`` in the pose's metres, ``height`` above the
        floor, and ``distance_m`` over the floor from the agent. ``row_range`` + ``col_range``: the median of what
        that window shows between ``height_min`` and ``height_max``. ``pixels`` [[row, col], ...]: a list of
        [right, ahead, height], None where there is no depth. It moves nothing."""
        if not self._projecting:
            raise ValueError(
                "this run back-projects no pixel: start it with --nav-back-project"
            )
        if self._env.depth is None:
            raise ValueError("the simulator gave no depth frame")
        pose = self._env.camera_pose()
        # Heights are above the floor, as the scene graph's: the episode's frame has its zero at the start.
        pose[2, 3] += float(self._env.episode.start["y"])
        out = back_projection.answer(
            back_projection.world_map(
                self._env.depth, self._env.camera_intrinsics(), pose
            ),
            {},
            row=row,
            col=col,
            row_range=row_range,
            col_range=col_range,
            z_min=height_min,
            z_max=height_max,
            pixels=pixels,
        )
        if not isinstance(out, dict) or "error" in out:
            return out
        # A window over a thing and the wall behind it: the median is on one of them, a midpoint between them.
        at = out["median_xyz"] if "median_xyz" in out else out["world_xyz"]
        here = self._obs["pose"]
        return {
            **{k: v for k, v in out.items() if not k.endswith("_xyz")},
            "right": at[0],
            "ahead": at[1],
            "height": at[2],
            "distance_m": round(
                float(np.hypot(at[0] - float(here[0]), at[1] - float(here[1]))), 4
            ),
        }

    def _packet(self, *, images: bool) -> dict:
        p = super()._packet(images=images)
        if self._scanning:
            # The summary only, never the ranges: env.scan gives those.
            s = self._current_scan()
            p["state"]["scan"] = None if s is None else summarize(s)
        return p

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

    def go_to(self, right: float, ahead: float, max_actions: int = GO_TO_ACTIONS):
        """Go to the point ``right`` metres to the right of the start heading and ``ahead`` metres ahead of the
        start, along the shortest path the map has (through cells it has not seen when it must), turning and moving
        with the episode's own actions. A blocked move or a newly seen obstacle makes a new plan. Returns what
        ``move_ahead`` returns, with ``arrived``, ``at`` (the agent's cell), ``goal`` (the cell it aimed at: the free
        cell nearest an occupied goal) and ``plans``; ``stopped`` is ``no_path``, ``blocked`` (too many plans),
        ``max_actions``, the episode's end, or ``cancelled``."""
        m = self._need_map()
        for name, value in (("right", right), ("ahead", ahead)):
            if isinstance(value, bool) or not isinstance(
                value, (int, float, np.integer, np.floating)
            ):
                raise ValueError(f"{name} is a number of metres, not {value!r}")
            if not np.isfinite(float(value)):
                raise ValueError(f"{name} is a number of metres, not {value!r}")
        if (
            isinstance(max_actions, bool)
            or not isinstance(max_actions, (int, np.integer))
            or not 1 <= int(max_actions) <= GO_TO_MOST
        ):
            raise ValueError(
                f"max_actions is a whole number from 1 to {GO_TO_MOST}, not {max_actions!r}"
            )
        self._check_live()
        wanted = m.index(float(right), float(ahead))
        rewards: list = []
        stopped: str | None = None
        arrived, plans, goal = False, 0, None

        def here() -> tuple[int, int]:
            return m.index(float(self._obs["pose"][0]), float(self._obs["pose"][1]))

        while stopped is None and not arrived:
            goal = (
                wanted
                if m.state(wanted) != OCCUPIED
                else m.nearest_free(wanted, GOAL_SLACK)
            )
            path = None if goal is None else m.path(here(), goal, through_unknown=True)
            if path is None:
                stopped = "no_path"
                break
            if plans >= GO_TO_PLANS:
                stopped = "blocked"
                break
            plans += 1
            for k, heading in enumerate(headings(path)):
                # What was seen since the plan may have closed the way.
                if any(m.state(c) == OCCUPIED for c in path[k + 1 :]):
                    break
                turn = round(wrap(heading - float(self._obs["pose"][2])) / TURN_DEG)
                for a in [RIGHT if turn > 0 else LEFT] * abs(turn) + [MOVE]:
                    if len(rewards) >= int(max_actions):
                        stopped = "max_actions"
                    elif self.stop_requested():
                        stopped = "cancelled"
                    else:
                        self._apply(a)
                        rewards.append(self._reward)
                        stopped = self._ended
                    if stopped:
                        break
                if stopped or self._info.get("collided"):
                    break
            else:
                arrived = True
        at = m.centre(here())
        out = {
            "executed": len(rewards),
            "arrived": arrived,
            "at": {"right": at[0], "ahead": at[1]},
            "goal": None
            if goal is None
            else {"right": m.centre(goal)[0], "ahead": m.centre(goal)[1]},
            "plans": plans,
            "info": info_view(self._info),
        }
        if stopped:
            out["stopped"] = stopped
        return (
            self._packet(images=True),
            rewards,
            self._terminated,
            self._truncated,
            out,
        )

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
        if method == "env.nav_map":
            # A program reads the numbers; the picture is the planner's.
            return {k: v for k, v in out.items() if k != "image"}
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
        "--map",
        action="store_true",
        help="keep a floor map built from the depth frames (env.nav_map) and plan paths over it (env.go_to)",
    )
    p.add_argument(
        "--scene-graph",
        action="store_true",
        help="keep a graph of the objects the camera has shown, from the simulator's segmentation (env.scene_graph)",
    )
    p.add_argument(
        "--scan",
        action="store_true",
        help="read a planar range scan from each depth frame over the camera's field of view (env.scan, state.scan)",
    )
    p.add_argument(
        "--back-project",
        action="store_true",
        help="answer where a pixel of the current image is, from the depth frame (env.back_project)",
    )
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
        mapping=args.map,
        scene_graph=args.scene_graph,
        scan=args.scan,
        back_project=args.back_project,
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
