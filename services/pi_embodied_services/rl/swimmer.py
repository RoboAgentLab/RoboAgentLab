"""``PiSwimmer-v0``: a gymnasium environment on a compiled swimmer body (``evo/morphology``).

    --import pi_embodied_services.rl.swimmer --env PiSwimmer-v0 --kwargs '{"body": "./out/body.xml"}'

Importing this module registers the environment; a job names it with ``--import``. ``body`` is the
path of a ``body.xml`` the body job wrote (``rl/bodies.py``). It is read once, in the constructor,
through ``bodies.read_body``: a file that is not byte for byte what the compiler writes for some
parameters is refused, so the environment loads no include, mesh or plugin whatever the file says.

The task is Gymnasium Swimmer's, on whatever body the file holds. An action is one command in
[-1, 1] per joint motor, held for :data:`FRAME_SKIP` simulation steps (a command past the bounds
counts as the bound). The observation is the head's heading and the joint angles, then every
velocity (the head's two planar ones, its turning rate, the joints'), so its length is ``2 n + 2``
for ``n`` links. The reward is forward progress minus control cost: the body's speed along +x over
the step, less :data:`CTRL_COST` times the squared commands. Two things differ from Swimmer, both so
that what is measured is the swimming. Progress is of the body's centre of mass, not of the head's
joint, so a body does not score by reaching its head forward, and bodies of different lengths are
measured alike. And a reset jitters the pose only and starts the body at rest: Swimmer jitters the
velocities too, and in a medium with this little drag a body that is given a speed coasts for the
whole episode, forward or back, whatever its policy does.

``info`` carries ``x_position`` (the centre of mass), ``x_velocity``, ``x_displacement`` (how far
+x the centre of mass has come since the reset) and ``is_success``: whether that displacement is at
least ``min_dx`` metres (a kwarg, :data:`MIN_DX` when left out). At the episode's last step this is
the episode's verdict, and the one a training job's evaluation records. A reset is a function of
its seed: the pose is the straight chain, with every position and angle jittered by up to
:data:`RESET_NOISE` from the environment's seeded generator, at rest.

An episode is always :data:`MAX_STEPS` steps, but for one case: the simulation went unstable. Some
bodies inside the bounds are too light for their motors (``rl/bodies.py``, whose audit refuses the
ones it catches), and a velocity then grows by orders of magnitude within a simulation step or two.
Every simulation step is held to ``bodies.unstable``: a coordinate that is not finite or moves
faster than ``bodies.MAX_SPEED`` (1000 m/s or rad/s), or a bad-state warning of MuJoCo's. The step
that fails it ends the episode (``terminated``) as a failure: the reward is 0, the observation all
zeros, ``is_success`` false and ``x_displacement`` 0, and ``info["unstable"]`` is true (the key is
there on no other step). So no step returns a number that is not finite, and none pays the speed of
a blow-up as progress.
"""

from __future__ import annotations

import math
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

from pi_embodied_services.rl.bodies import (
    BODY_BYTES,
    BodyError,
    read_body,
    to_mjcf,
    unstable,
)

ENV_ID = "PiSwimmer-v0"
#: Simulation steps per environment step (0.04 s at the compiler's timestep), and steps per episode.
FRAME_SKIP = 4
MAX_STEPS = 200
#: The weight of the squared commands in the reward, and the reset's jitter of the pose: Swimmer's.
CTRL_COST = 1e-4
RESET_NOISE = 0.1
#: Metres of forward displacement over an episode that count as success when ``min_dx`` is left out.
MIN_DX = 0.5
#: The largest ``min_dx`` taken, either way: no episode moves a body further.
MAX_MIN_DX = 100.0


class SwimmerEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, body: str, min_dx: float = MIN_DX):
        path = Path(body)
        if not path.is_file() or path.stat().st_size > BODY_BYTES:
            raise ValueError(
                f"{ENV_ID}: body {body} is not a file of at most {BODY_BYTES} bytes"
            )
        try:
            parsed = read_body(path.read_bytes())
        except BodyError as e:
            raise ValueError(
                f"{ENV_ID}: body {body} is not a compiled body: {e}"
            ) from None
        if (
            isinstance(min_dx, bool)
            or not isinstance(min_dx, (int, float))
            or not math.isfinite(min_dx)
            or abs(min_dx) > MAX_MIN_DX
        ):
            raise ValueError(
                f"{ENV_ID}: min_dx must be a distance in [-{MAX_MIN_DX:g}, {MAX_MIN_DX:g}] metres, not {min_dx!r}"
            )
        self.min_dx = float(min_dx)
        self.links = len(parsed.links)
        # The model is compiled from the parameters that were read back, which are the file's bytes.
        self.model = mujoco.MjModel.from_xml_string(to_mjcf(parsed))
        self.data = mujoco.MjData(self.model)
        self._head = self.model.body("link0").id
        self.dt = self.model.opt.timestep * FRAME_SKIP
        n = self.model.nq - 2 + self.model.nv
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (self.model.nu,), np.float32)
        self._start = 0.0

    def _x(self) -> float:
        """The x of the whole body's centre of mass."""
        return float(self.data.subtree_com[self._head][0])

    def _obs(self) -> np.ndarray:
        return np.concatenate([self.data.qpos[2:], self.data.qvel]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.np_random.uniform(
            -RESET_NOISE, RESET_NOISE, self.model.nq
        )
        mujoco.mj_forward(self.model, self.data)
        self._start = self._x()
        return self._obs(), {"x_position": self._start, "x_displacement": 0.0}

    def step(self, action):
        command = np.clip(
            np.asarray(action, dtype=np.float64).reshape(self.model.nu), -1.0, 1.0
        )
        self.data.ctrl[:] = command
        before = self._x()
        broken = False
        for _ in range(FRAME_SKIP):
            mujoco.mj_step(self.model, self.data)
            # Each simulation step, not each fourth: a speed can pass the bound and be reset by MuJoCo
            # within one environment step, and the bodies' test is of the state as it is now.
            if unstable(self.data):
                broken = True
                break
        if not broken:
            after = self._x()
            velocity = (after - before) / self.dt
            reward = velocity - CTRL_COST * float(np.sum(command**2))
            obs = self._obs()
            # The bound on the speeds bounds these too; this is the promise itself, whatever bounds it.
            broken = not (math.isfinite(reward) and bool(np.all(np.isfinite(obs))))
        if broken:
            # Nothing of a broken state is a number to observe or to score: no progress, no success.
            obs = np.zeros(self.observation_space.shape, np.float32)
            info = {
                "is_success": False,
                "x_position": self._start,
                "x_velocity": 0.0,
                "x_displacement": 0.0,
                "unstable": True,
            }
            return obs, 0.0, True, False, info
        moved = after - self._start
        info = {
            "is_success": bool(moved >= self.min_dx),
            "x_position": after,
            "x_velocity": velocity,
            "x_displacement": moved,
        }
        return obs, float(reward), False, False, info


if ENV_ID not in gym.registry:
    gym.register(id=ENV_ID, entry_point=SwimmerEnv, max_episode_steps=MAX_STEPS)
