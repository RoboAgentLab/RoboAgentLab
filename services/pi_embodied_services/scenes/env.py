"""``PiScene-v0``: a gymnasium environment on a compiled scene (``infra/gen_scene``).

    --import pi_embodied_services.scenes.env --env PiScene-v0 --kwargs '{"scene": "./out/scene.xml"}'

Importing this module registers the environment; a job names it with ``--import``, and a sandboxed
job thereby imports it, MuJoCo with it, before its child drops to the sandbox uid. ``scene`` is the
path of a ``scene.xml`` the scene job wrote. It is read once, in the constructor, through
``compile.read_scene``: a file that is not made of what the compiler writes is refused, so the
environment loads no include, no mesh file and no plugin whatever the file says, and since nothing is drawn, no
texture.

The scene brings the bodies; the environment brings the agent and the goal, and the spec has no
say in either. The agent is a puck (a short cylinder just above the ground) on two slide joints
bounded by the world, pushed by two motors; an action is the two motor commands in [-1, 1], held
for :data:`FRAME_SKIP` simulation steps. The other keyword arguments name the goal:

- ``task``: ``"reach"`` (the default: bring the agent to the target) or ``"push"`` (bring the body
  ``body``, one of the scene's free bodies, to the target);
- ``target``: ``[x, y]`` in the world; left out, one is drawn in the world at every reset;
- ``radius``: how close counts (0.1 m);
- ``start``: the agent's ``[x, y]`` at a reset; left out, the free spot nearest the world's centre.
  A start where the agent would overlap a body is refused.

A scene's articulated assets (``infra/gen_asset``) are furniture here, and so is the robot of one that has it: they stand where the scene puts
them with their joints at rest at every reset, the agent may bump into them and move their joints, no
task names one (``body`` is one of the scene's free bodies), and nothing of them is observed, a
joint's position included. A task that opens a door is not one of this environment's.

The observation is the task's own objects: the agent's position and velocity (x, y), for ``push``
the body's position (x, y, z) and velocity (x, y), then the target relative to what has to reach it.
The scene's other bodies and its assets are not observed. The reward is dense: ten times what the step closed of
a potential, and 1 on the step that succeeds. For ``reach`` the potential is the agent's distance to
the target; for ``push`` it is the body's distance to the target plus half the agent's to the body. ``info`` carries ``is_success`` and ``distance``. An episode ends on success, and without
it when the pushed body leaves the world or the state stops being finite; the time limit is
:data:`MAX_STEPS`. A reset is a function of its seed: the agent's start is jittered by, and a
target is drawn from, the environment's seeded generator, and the bodies start at the spec's poses.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

from pi_embodied_services.scenes.compile import (
    SCENE_BYTES,
    SceneError,
    read_scene,
    unpainted,
)

ENV_ID = "PiScene-v0"
TASKS = ("reach", "push")
#: Simulation steps per environment step (0.05 s at the compiler's timestep), and steps per episode.
FRAME_SKIP = 25
MAX_STEPS = 200
#: The agent: a cylinder of this radius and half height, hovering this far above the ground.
AGENT = "pi_agent"
AGENT_RADIUS = 0.03
AGENT_HALF_HEIGHT = 0.03
AGENT_CLEARANCE = 0.002
AGENT_MASS = 0.5
#: How far short of the world's wall the agent's joints end: a joint limit gives a few millimetres at speed.
LIMIT_MARGIN = 0.01
#: Newtons at full command, and the joints' damping: the agent tops out at FORCE / DAMPING = 1 m/s.
FORCE = 2.5
DAMPING = 2.5
#: Metres of uniform jitter on the agent's start at a reset.
JITTER = 0.01
#: Overlap at the start, in metres, past which a start is not free.
OVERLAP = 1e-4
#: Spacing of the spots tried for a start nobody named.
GRID = 0.1


def _pair(value, name: str, limit) -> np.ndarray:
    ok = (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
            for v in value
        )
    )
    if not ok:
        raise ValueError(f"{ENV_ID}: {name} must be [x, y], two finite numbers")
    out = np.array(value, dtype=np.float64)
    if np.any(np.abs(out) > limit):
        raise ValueError(
            f"{ENV_ID}: {name} {out.tolist()} is outside the world (|x| <= {limit[0]:g}, |y| <= {limit[1]:g})"
        )
    return out


class SceneEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        scene: str,
        task: str = "reach",
        target=None,
        body: str | None = None,
        radius: float = 0.1,
        start=None,
    ):
        path = Path(scene)
        if not path.is_file() or path.stat().st_size > SCENE_BYTES:
            raise ValueError(
                f"{ENV_ID}: scene {scene} is not a file of at most {SCENE_BYTES} bytes"
            )
        try:
            root, facts = read_scene(path.read_bytes())
        except SceneError as e:
            raise ValueError(
                f"{ENV_ID}: scene {scene} is not a compiled scene: {e}"
            ) from None
        if task not in TASKS:
            raise ValueError(f"{ENV_ID}: task must be one of {', '.join(TASKS)}, not {task!r}")  # fmt: skip
        free = [b["name"] for b in facts["bodies"] if b["free"]]
        if task == "push" and body not in free:
            raise ValueError(
                f"{ENV_ID}: task push needs body, one of the scene's free bodies ({', '.join(free) or 'it has none'})"
            )
        if task != "push" and body is not None:
            raise ValueError(f"{ENV_ID}: body is the push task's")
        x, y, z = facts["world"]
        self.world = np.array([x, y, z])
        # Where the agent's centre can be: the world, less its own radius and the joints' margin.
        self._reach = np.array([x / 2, y / 2]) - AGENT_RADIUS - LIMIT_MARGIN
        if self._reach.min() <= 0:
            raise ValueError(f"{ENV_ID}: the world is too small for the agent")
        if (
            isinstance(radius, bool)
            or not isinstance(radius, (int, float))
            or not 0 < radius <= max(x, y)
        ):
            raise ValueError(
                f"{ENV_ID}: radius must be a length in (0, {max(x, y):g}], not {radius!r}"
            )
        self.task, self.body, self.radius = task, body, float(radius)
        self.target = (
            None if target is None else _pair(target, "target", self.world[:2] / 2)
        )
        self.model = mujoco.MjModel.from_xml_string(self._with_agent(root))
        self.data = mujoco.MjData(self.model)
        self._agent_q = [self.model.joint(f"{AGENT}_{a}").qposadr[0] for a in "xy"]
        self._agent_v = [self.model.joint(f"{AGENT}_{a}").dofadr[0] for a in "xy"]
        self._agent_geom = self.model.geom(AGENT).id
        self._body_id = None if body is None else self.model.body(body).id
        self._body_v = None if body is None else self.model.joint(body).dofadr[0]
        if start is None:
            self.start = self._free_start()
        else:
            self.start = _pair(start, "start", self._reach)
            hit = self._overlap(self.start)
            if hit is not None:
                raise ValueError(
                    f"{ENV_ID}: at start {self.start.tolist()} the agent overlaps {hit}"
                )
        n = 6 if task == "reach" else 11
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        self._target = np.zeros(2)
        self._potential = 0.0

    def _with_agent(self, root: ET.Element) -> str:
        """The scene's model with the agent and its motors added: the only elements that are not the compiler's."""
        worldbody = root.find("worldbody")
        agent = ET.SubElement(
            worldbody,
            "body",
            {"name": AGENT, "pos": f"0 0 {AGENT_HALF_HEIGHT + AGENT_CLEARANCE!r}"},
        )
        for axis, vector, limit in zip("xy", ("1 0 0", "0 1 0"), self._reach):
            ET.SubElement(
                agent,
                "joint",
                {
                    "name": f"{AGENT}_{axis}",
                    "type": "slide",
                    "axis": vector,
                    "limited": "true",
                    "range": f"{-float(limit)!r} {float(limit)!r}",
                    "damping": repr(DAMPING),
                },
            )
        ET.SubElement(
            agent,
            "geom",
            {
                "name": AGENT,
                "type": "cylinder",
                "size": f"{AGENT_RADIUS!r} {AGENT_HALF_HEIGHT!r}",
                "mass": repr(AGENT_MASS),
                "rgba": "0.1 0.3 0.9 1",
            },
        )
        actuator = ET.SubElement(root, "actuator")
        for axis in "xy":
            ET.SubElement(
                actuator,
                "motor",
                {
                    "name": f"{AGENT}_{axis}",
                    "joint": f"{AGENT}_{axis}",
                    "gear": repr(FORCE),
                    "ctrllimited": "true",
                    "ctrlrange": "-1 1",
                },
            )
        return unpainted(ET.tostring(root, encoding="unicode"))

    def _place(self, xy) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self._agent_q] = xy
        mujoco.mj_forward(self.model, self.data)

    def _overlap(self, xy) -> str | None:
        """The geom the agent overlaps when it stands at ``xy`` with the scene as the spec has it, or None."""
        self._place(xy)
        for c in self.data.contact:
            if c.dist < -OVERLAP and self._agent_geom in (c.geom1, c.geom2):
                other = c.geom2 if c.geom1 == self._agent_geom else c.geom1
                return mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, other)
        return None

    def _free_start(self) -> np.ndarray:
        """The spot of a grid over the world that is nearest its centre and where the agent overlaps nothing."""
        nx, ny = (int(r // GRID) for r in self._reach)
        spots = sorted(
            ((i * GRID, j * GRID) for i in range(-nx, nx + 1) for j in range(-ny, ny + 1)),
            key=lambda p: (p[0] ** 2 + p[1] ** 2, p),
        )  # fmt: skip
        for spot in spots[:2000]:
            if self._overlap(spot) is None:
                return np.array(spot)
        raise ValueError(f"{ENV_ID}: the scene leaves the agent no free spot to start from")  # fmt: skip

    def _agent(self):
        return self.data.qpos[self._agent_q].copy(), self.data.qvel[
            self._agent_v
        ].copy()

    def _measure(self):
        """The observation, the distance the task is judged by, and the potential the reward follows."""
        pos, vel = self._agent()
        if self.task == "reach":
            distance = float(np.linalg.norm(self._target - pos))
            obs = np.concatenate([pos, vel, self._target - pos])
            return obs, distance, distance
        at = self.data.xipos[self._body_id].copy()
        distance = float(np.linalg.norm(self._target - at[:2]))
        obs = np.concatenate(
            [pos, vel, at, self.data.qvel[self._body_v : self._body_v + 2], self._target - at[:2]]
        )  # fmt: skip
        return obs, distance, distance + 0.5 * float(np.linalg.norm(at[:2] - pos))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        jitter = self.np_random.uniform(-JITTER, JITTER, 2)
        self._place(np.clip(self.start + jitter, -self._reach, self._reach))
        self._target = (
            self.target
            if self.target is not None
            else self.np_random.uniform(-self._reach, self._reach)
        )
        obs, distance, self._potential = self._measure()
        return obs.astype(np.float32), {"distance": distance}

    def step(self, action):
        # The motors' control range is the model's: MuJoCo holds a command past [-1, 1] at its limit.
        self.data.ctrl[:] = np.asarray(action, dtype=np.float64).reshape(2)
        warned = self.data.warning
        for _ in range(FRAME_SKIP):
            mujoco.mj_step(self.model, self.data)
        # MuJoCo resets a diverged state and counts a warning: the episode is over either way.
        broken = bool(
            not np.all(np.isfinite(self.data.qpos))
            or not np.all(np.isfinite(self.data.qvel))
            or any(
                warned[w].number
                for w in (
                    mujoco.mjtWarning.mjWARN_BADQPOS,
                    mujoco.mjtWarning.mjWARN_BADQVEL,
                    mujoco.mjtWarning.mjWARN_BADQACC,
                )
            )
        )
        if broken:
            # Nothing of a broken state is a number to observe or to score.
            obs = np.zeros(self.observation_space.shape, np.float32)
            return obs, 0.0, True, False, {"is_success": False, "distance": -1.0}
        obs, distance, potential = self._measure()
        left = False
        if self._body_id is not None:
            at = self.data.xipos[self._body_id]
            left = bool(
                np.any(np.abs(at[:2]) > self.world[:2] / 2)
                or at[2] < -0.05
                or at[2] > self.world[2]
            )
        success = bool(distance <= self.radius and not left)
        reward = 10.0 * (self._potential - potential) + (1.0 if success else 0.0)
        self._potential = potential
        info = {"is_success": success, "distance": distance}
        return obs.astype(np.float32), float(reward), success or left, False, info


if ENV_ID not in gym.registry:
    gym.register(id=ENV_ID, entry_point=SceneEnv, max_episode_steps=MAX_STEPS)
