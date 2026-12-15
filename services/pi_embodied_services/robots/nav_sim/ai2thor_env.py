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

"""AI2-THOR navigation episodes as a gymnasium environment (the nav-sim env server drives it as the gym bridge drives
any environment).

    env = AI2ThorNav(task="objectnav", scene="FloorPlan_Train1_1", target="Television")
    obs, info = env.reset(seed=0)

The agent is RoboTHOR's LoCoBot in a RoboTHOR scene (``FloorPlan_Train*``, ``FloorPlan_Val*``) and iTHOR's default
agent in the others. It moves 0.25 m and turns and tilts its camera 30 degrees (the RoboTHOR ObjectNav challenge's
settings, with the LoCoBot's action noise off so that a seed replays), sees RGB and metric depth, and knows its pose
relative to its start (``pose``: metres to the right, metres forward, degrees turned right): Habitat's GPS and
compass.

- ObjectNav: find an object of the target type; success when the agent stops with one in view within the success
  distance (1 m: the challenge's ``visibilityDistance``).
- PointNav: reach the goal given as ``pointgoal`` (metres, degrees to turn right to face it) from where the agent is;
  success when it stops within 0.2 m of the goal.

An episode is drawn from the reset seed: the target type, when none is named, among the challenge's types the scene
has; the start among the reachable positions with a path of at least 1 m to the goal; the heading in 30 degree steps.
The episode ends at ``Stop``, judged there, or after ``max_steps`` actions (a failure). Its last info carries SPL
(success weighted by the shortest path's length over the length of the path taken), both lengths and the shortest
distance left to the goal. Nothing during the episode tells the agent how far the target is.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np

#: The agent's actions, in the order of its Discrete action space.
ACTIONS = ("MoveAhead", "RotateLeft", "RotateRight", "LookUp", "LookDown", "Stop")
MOVE, LEFT, RIGHT, UP, DOWN, STOP = range(len(ACTIONS))
TASKS = ("objectnav", "pointnav")
#: The RoboTHOR ObjectNav challenge's target types: a target drawn from the seed is one of these the scene has.
OBJECTNAV_TARGETS = (
    "AlarmClock",
    "Apple",
    "BaseballBat",
    "BasketBall",
    "Bowl",
    "GarbageCan",
    "HousePlant",
    "Laptop",
    "Mug",
    "SprayBottle",
    "Television",
    "Vase",
)
#: Metres per MoveAhead, degrees per turn and per camera tilt.
STEP_M, TURN_DEG, LOOK_DEG = 0.25, 30, 30
#: ObjectNav succeeds with the target in view within this distance, PointNav within this distance of the goal.
OBJECT_DISTANCE, POINT_DISTANCE = 1.0, 0.2
#: Actions per episode (the challenge's limit).
MAX_STEPS = 500
#: A start has a path at least this long to the goal; at most TRIES starts are tried per episode.
MIN_PATH, TRIES = 1.0, 200
#: The camera's size in pixels unless given.
WIDTH, HEIGHT = 400, 300


def is_robothor(scene: str) -> bool:
    """A RoboTHOR scene (its agent is the LoCoBot)."""
    return scene.startswith("FloorPlan_")


def path_length(points: Sequence[Mapping[str, float]]) -> float:
    """The length of a path of ``{x, y, z}`` points, in metres."""
    return float(
        sum(
            math.dist((a["x"], a["y"], a["z"]), (b["x"], b["y"], b["z"]))
            for a, b in zip(points, points[1:])
        )
    )


def wrap(deg: float) -> float:
    """An angle in degrees in (-180, 180]."""
    d = (float(deg) + 180.0) % 360.0 - 180.0
    return 180.0 if d == -180.0 else d


def relative(
    origin: Mapping[str, float], yaw_deg: float, point: Mapping[str, float]
) -> tuple[float, float]:
    """``point`` seen from an agent at ``origin`` facing ``yaw_deg`` (AI2-THOR's yaw: degrees clockwise from +z, seen
    from above): (metres to its right, metres ahead)."""
    dx, dz = point["x"] - origin["x"], point["z"] - origin["z"]
    t = math.radians(yaw_deg)
    return dx * math.cos(t) - dz * math.sin(t), dx * math.sin(t) + dz * math.cos(t)


def make_controller(**init: Any) -> Any:
    """AI2-THOR's controller: the headless CloudRendering build (Vulkan) on Linux, the desktop build elsewhere."""
    from ai2thor.controller import Controller

    if sys.platform.startswith("linux"):
        from ai2thor.platform import CloudRendering

        return Controller(platform=CloudRendering, **init)
    return Controller(**init)


@dataclass
class Episode:
    """One navigation episode: where it starts, what it seeks and its shortest path."""

    scene: str
    #: ObjectNav: the target type; PointNav: "".
    target: str
    #: PointNav: the goal point; ObjectNav: None.
    goal: dict | None
    start: dict
    yaw: float
    #: The shortest path's corners from the start to the goal.
    shortest: list


class AI2ThorNav:
    """An AI2-THOR ObjectNav or PointNav episode with the gymnasium interface (see the module doc).

    ``controller`` builds AI2-THOR's controller from its initialization parameters (default :func:`make_controller`).
    """

    metadata = {"render_modes": []}
    render_mode = None

    def __init__(
        self,
        *,
        task: str = "objectnav",
        scene: str = "FloorPlan_Train1_1",
        target: str = "",
        max_steps: int = MAX_STEPS,
        width: int = WIDTH,
        height: int = HEIGHT,
        fov: float | None = None,
        success_distance: float | None = None,
        segmentation: bool = False,
        controller: Callable[..., Any] | None = None,
    ):
        import gymnasium as gym

        if task not in TASKS:
            raise ValueError(f"task must be one of {', '.join(TASKS)}, not {task!r}")
        if int(max_steps) < 1:
            raise ValueError("max_steps must be 1 or more")
        if task == "pointnav" and target.strip():
            raise ValueError(
                "a PointNav episode has no target type: its goal is a point"
            )
        self.nav_task, self.scene, self.target_name = task, scene, target.strip()
        self.max_steps = int(max_steps)
        self.robothor = is_robothor(scene)
        default = OBJECT_DISTANCE if task == "objectnav" else POINT_DISTANCE
        self.success_distance = float(
            default if success_distance is None else success_distance
        )
        # AI2-THOR's defaults: the LoCoBot sees 60 degrees, iTHOR's agent 90 (vertical).
        self.fov = float(fov if fov is not None else (60.0 if self.robothor else 90.0))
        self.width, self.height = int(width), int(height)
        init: dict[str, Any] = dict(
            scene=scene,
            agentMode="locobot" if self.robothor else "default",
            gridSize=STEP_M,
            # An object counts as visible within this distance: ObjectNav's success distance.
            visibilityDistance=self.success_distance if task == "objectnav" else 1.5,
            renderDepthImage=True,
            width=self.width,
            height=self.height,
            fieldOfView=self.fov,
            # 30 degree turns: on the grid a move follows the nearest of the four axes, not the heading.
            snapToGrid=False,
        )
        if segmentation:
            # The simulator's own object masks, for the scene graph of a run that asked for it (seen_objects).
            init.update(renderInstanceSegmentation=True)
        if self.robothor:
            # The LoCoBot's motion noise is off so that a seed replays. Its Gaussian settings at 0 still leave a
            # drift of a few tenths of a degree a turn; this switch is exact.
            init.update(applyActionNoise=False)
        self._controller = (controller or make_controller)(**init)
        self.action_space = gym.spaces.Discrete(len(ACTIONS))
        spaces = {
            "rgb": gym.spaces.Box(0, 255, (self.height, self.width, 3), np.uint8),
            "pose": gym.spaces.Box(-np.inf, np.inf, (3,), np.float32),
            "horizon": gym.spaces.Box(-90.0, 90.0, (1,), np.float32),
        }
        if task == "pointnav":
            spaces["pointgoal"] = gym.spaces.Box(-np.inf, np.inf, (2,), np.float32)
        self.observation_space = gym.spaces.Dict(spaces)
        self.spec = SimpleNamespace(
            id=f"AI2THOR-{task}",
            max_episode_steps=self.max_steps,
            reward_threshold=None,
        )
        self.action_doc = (
            f"0 MoveAhead: {STEP_M:g} m forward (an obstacle blocks it: the pose stays and the info says "
            f"collided); 1 RotateLeft, 2 RotateRight: turn {TURN_DEG} degrees; 3 LookUp, 4 LookDown: tilt the "
            f"camera {LOOK_DEG} degrees; 5 Stop: end the episode where you are, judged at once"
        )
        self.episode: Episode | None = None
        self.instruction = ""
        self.depth: np.ndarray | None = None
        self._reachable: list[dict] | None = None
        self._event: Any = None
        self._steps = 0
        self._path: list[dict] = []
        self._done, self._success = True, False

    @property
    def unwrapped(self) -> AI2ThorNav:
        return self

    # ---- the episode ----

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[dict, dict]:
        rng = np.random.default_rng(seed)
        self._event = self._controller.reset(scene=self.scene)
        self.episode = self._draw(rng)
        self._event = self._teleport(self.episode)
        self._steps, self._done, self._success = 0, False, False
        self._path = [dict(self.episode.start)]
        self.instruction = self._instruction()
        return self._observe(self._event), {
            "success": False,
            "last_action_success": True,
        }

    def step(self, action: Any) -> tuple[dict, float, bool, bool, dict]:
        if self._done:
            raise RuntimeError("the episode is over: reset first")
        a = int(np.asarray(action).reshape(-1)[0])
        if not 0 <= a < len(ACTIONS):
            raise ValueError(f"an action is 0 to {len(ACTIONS) - 1}, not {a}")
        self._steps += 1
        ok = True
        if a == STOP:
            self._success = self._judge(self._event)
        else:
            self._event = self._controller.step(**command(a, self.robothor))
            ok = bool(self._event.metadata.get("lastActionSuccess", False))
            # The path taken: every place the agent's position changed to.
            pos = self._event.metadata["agent"]["position"]
            if any(abs(pos[k] - self._path[-1][k]) > 1e-6 for k in "xyz"):
                self._path.append(dict(pos))
        terminated = a == STOP
        truncated = not terminated and self._steps >= self.max_steps
        info: dict[str, Any] = {"success": self._success, "last_action_success": ok}
        if a == MOVE and not ok:
            info["collided"] = True
        if terminated or truncated:
            self._done = True
            info.update(self._metrics())
        return self._observe(self._event), 0.0, terminated, truncated, info

    def metrics(self) -> dict:
        """The episode so far (its end, once it ended): success, judged only at Stop; SPL; the lengths of the path
        taken and of the shortest path; the shortest distance left to the goal. The run's record, never the agent's
        observation."""
        return {"success": self._success, **self._metrics()}

    def render(self) -> None:
        """No render camera: the observation's ``rgb`` is the agent's view."""
        return None

    def close(self) -> None:
        self._controller.stop()

    # ---- what the agent is told ----

    def _instruction(self) -> str:
        ep = self.episode
        assert ep is not None
        if self.nav_task == "objectnav":
            return f"Find a {ep.target} and stop with it in view, within {self.success_distance:g} m of it."
        return (
            f"Go to the goal point given by pointgoal (metres, degrees to turn right to face it) and stop within "
            f"{self.success_distance:g} m of it."
        )

    def camera_intrinsics(self) -> np.ndarray:
        """The camera's OpenCV intrinsic matrix K (AI2-THOR's field of view is vertical; square pixels)."""
        f = (self.height / 2.0) / math.tan(math.radians(self.fov) / 2.0)
        return np.array(
            [[f, 0.0, self.width / 2.0], [0.0, f, self.height / 2.0], [0.0, 0.0, 1.0]]
        )

    def camera_pose(self) -> np.ndarray:
        """The camera's pose in the episode's frame as a 4x4 OpenCV camera-to-frame transform (camera x right, y down,
        z along the view). The episode's frame is right-handed: x metres to the right of the start heading, y metres
        ahead of it, z metres up from the start position. A depth pixel (u, v, d) is the point
        ``pose @ [d (u - cx) / fx, d (v - cy) / fy, d, 1]``; the depth is along the view axis."""
        ep = self.episode
        assert ep is not None and self._event is not None
        agent = self._event.metadata["agent"]
        cam = self._event.metadata.get("cameraPosition") or agent["position"]
        right, ahead = relative(ep.start, ep.yaw, cam)
        phi = math.radians(float(agent["rotation"]["y"]) - ep.yaw)
        tilt = math.radians(float(agent["cameraHorizon"]))  # down is positive
        flat = np.array([math.sin(phi), math.cos(phi), 0.0])
        side = np.array([math.cos(phi), -math.sin(phi), 0.0])
        up = np.array([0.0, 0.0, 1.0])
        view = math.cos(tilt) * flat - math.sin(tilt) * up
        top = math.cos(tilt) * up + math.sin(tilt) * flat
        pose = np.eye(4)
        pose[:3, 0], pose[:3, 1], pose[:3, 2] = side, -top, view
        pose[:3, 3] = (right, ahead, float(cam["y"]) - float(ep.start["y"]))
        return pose

    def _observe(self, ev: Any) -> dict:
        ep = self.episode
        assert ep is not None
        agent = ev.metadata["agent"]
        pos, yaw = agent["position"], float(agent["rotation"]["y"])
        right, ahead = relative(ep.start, ep.yaw, pos)
        obs = {
            "rgb": np.asarray(ev.frame, dtype=np.uint8),
            "pose": np.array([right, ahead, wrap(yaw - ep.yaw)], np.float32),
            "horizon": np.array([agent["cameraHorizon"]], np.float32),
        }
        if self.nav_task == "pointnav":
            assert ep.goal is not None
            r, f = relative(pos, yaw, ep.goal)
            obs["pointgoal"] = np.array(
                [math.hypot(r, f), math.degrees(math.atan2(r, f))], np.float32
            )
        depth = getattr(ev, "depth_frame", None)
        self.depth = None if depth is None else np.asarray(depth, np.float32)
        return obs

    def seen_objects(self) -> list[dict]:
        """The objects in the camera frame now, from the simulator's instance segmentation (ground truth; empty
        without ``segmentation``): ``{"id", "type", "pixels", "right", "ahead", "height", "parents"}`` each, the
        position in the episode's frame and the height above the floor the agent started on."""
        ep, ev = self.episode, self._event
        masks = getattr(ev, "instance_masks", None) if ev is not None else None
        if ep is None or not masks:
            return []
        out = []
        for o in ev.metadata["objects"]:
            mask = masks.get(o["objectId"])
            if mask is None:
                continue
            right, ahead = relative(ep.start, ep.yaw, o["position"])
            out.append(
                {
                    "id": o["objectId"],
                    "type": o["objectType"],
                    "pixels": int(np.count_nonzero(mask)),
                    "right": right,
                    "ahead": ahead,
                    # The scenes' floors are at the simulator's height 0 (the floor map assumes the same).
                    "height": float(o["position"]["y"]),
                    "parents": list(o.get("parentReceptacles") or []),
                }
            )
        return out

    # ---- the simulator ----

    def _query(self, **args: Any) -> Any:
        """A query that moves nothing (reachable positions, shortest paths)."""
        return self._controller.step(**args)

    def _reachable_positions(self) -> list[dict]:
        if self._reachable is None:
            ev = self._query(action="GetReachablePositions")
            if not ev.metadata.get("lastActionSuccess", False):
                raise RuntimeError(
                    f"{self.scene}: no reachable positions ({ev.metadata.get('errorMessage', '')})"
                )
            self._reachable = [dict(p) for p in ev.metadata["actionReturn"]]
        return self._reachable

    def _path_to(
        self,
        start: Mapping[str, float],
        *,
        target: str = "",
        goal: Mapping | None = None,
    ) -> list | None:
        """The shortest path's corners from ``start`` to an object of type ``target`` or to ``goal``; None when
        there is none."""
        if target:
            ev = self._query(
                action="GetShortestPath", objectType=target, position=dict(start)
            )
        else:
            assert goal is not None
            ev = self._query(
                action="GetShortestPathToPoint",
                position=dict(start),
                target={k: goal[k] for k in "xyz"},
            )
        if not ev.metadata.get("lastActionSuccess", False):
            return None
        return [dict(c) for c in ev.metadata["actionReturn"]["corners"]]

    def _target_type(self, rng: np.random.Generator) -> str:
        have = sorted({o["objectType"] for o in self._event.metadata["objects"]})
        if self.target_name:
            if self.target_name not in have:
                raise ValueError(
                    f"{self.scene} has no {self.target_name}; it has {', '.join(have)}"
                )
            return self.target_name
        targets = [t for t in OBJECTNAV_TARGETS if t in have]
        if not targets:
            raise ValueError(
                f"{self.scene} has none of the ObjectNav target types; name one it has: {', '.join(have)}"
            )
        return targets[int(rng.integers(len(targets)))]

    def _draw(self, rng: np.random.Generator) -> Episode:
        reachable = self._reachable_positions()
        if not reachable:
            raise RuntimeError(f"{self.scene}: no reachable positions")
        target = self._target_type(rng) if self.nav_task == "objectnav" else ""
        for i in rng.permutation(len(reachable))[:TRIES]:
            start = reachable[int(i)]
            yaw = float(TURN_DEG * int(rng.integers(0, 360 // TURN_DEG)))
            goal = None
            if self.nav_task == "pointnav":
                goal = reachable[int(rng.integers(len(reachable)))]
                shortest = self._path_to(start, goal=goal)
            else:
                shortest = self._path_to(start, target=target)
            if shortest is None or path_length(shortest) < MIN_PATH:
                continue
            return Episode(self.scene, target, goal, dict(start), yaw, shortest)
        what = f"an object of type {target}" if target else "a goal point"
        raise RuntimeError(
            f"{self.scene}: no start with a path of at least {MIN_PATH:g} m to {what} in {TRIES} tries"
        )

    def _teleport(self, ep: Episode) -> Any:
        args: dict[str, Any] = dict(
            action="Teleport",
            position=dict(ep.start),
            rotation=dict(x=0.0, y=ep.yaw, z=0.0),
            horizon=0.0,
        )
        if not self.robothor:
            args["standing"] = True
        ev = self._controller.step(**args)
        if not ev.metadata.get("lastActionSuccess", False):
            raise RuntimeError(
                f"{self.scene}: cannot place the agent at {ep.start} ({ev.metadata.get('errorMessage', '')})"
            )
        return ev

    def _judge(self, ev: Any) -> bool:
        ep = self.episode
        assert ep is not None
        if self.nav_task == "objectnav":
            return any(
                o["objectType"] == ep.target and o.get("visible", False)
                for o in ev.metadata["objects"]
            )
        assert ep.goal is not None
        pos = ev.metadata["agent"]["position"]
        return (
            math.dist((pos["x"], pos["z"]), (ep.goal["x"], ep.goal["z"]))
            <= self.success_distance
        )

    def _metrics(self) -> dict:
        ep = self.episode
        assert ep is not None
        shortest, taken = path_length(ep.shortest), path_length(self._path)
        left = self._path_to(
            self._event.metadata["agent"]["position"], target=ep.target, goal=ep.goal
        )
        longest = max(taken, shortest)
        spl = (shortest / longest if longest > 0 else 1.0) if self._success else 0.0
        return {
            "spl": round(spl, 4),
            "path_length": round(taken, 3),
            "shortest_path_length": round(shortest, 3),
            "distance_to_goal": None if left is None else round(path_length(left), 3),
        }


def command(a: int, locobot: bool = False) -> dict:
    """The AI2-THOR action of action index ``a`` (not Stop, which the episode judges itself). The LoCoBot's camera
    tilts by its own fixed step, 30 degrees, and refuses a named angle."""
    if a == MOVE:
        return {"action": "MoveAhead", "moveMagnitude": STEP_M}
    if a in (LEFT, RIGHT):
        return {"action": ACTIONS[a], "degrees": TURN_DEG}
    if a in (UP, DOWN):
        return (
            {"action": ACTIONS[a]}
            if locobot
            else {"action": ACTIONS[a], "degrees": LOOK_DEG}
        )
    raise ValueError(f"no simulator action for {ACTIONS[a]}")
