"""Hand-written environments for the trainers' tests: a point on a line that must reach a goal. No simulator."""

import gymnasium
import numpy as np
from gymnasium import spaces


def _box(n):
    return spaces.Box(-10, 10, (n,), np.float32)


class Point(gymnasium.Env):
    """obs [x, goal], one action in [-1, 1] that moves x by 0.2 of it; pays minus the distance."""

    observation_space = _box(2)
    action_space = spaces.Box(-1, 1, (1,), np.float32)

    def __init__(self, start: float = 1.0):
        self.start = start

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.x = self.np_random.uniform(-self.start, self.start)
        self.goal = self.np_random.uniform(-1, 1)
        return self._obs(), {}

    def _obs(self):
        return np.array([self.x, self.goal], np.float32)

    def step(self, action):
        self.x = float(np.clip(self.x + 0.2 * float(action[0]), -10, 10))
        far = abs(self.x - self.goal)
        return self._obs(), -far, False, False, {"is_success": far < 0.1}


class Goal(Point):
    """The same as an environment with goals: pays -1 until x is within 0.1 of the goal."""

    observation_space = spaces.Dict({"observation": _box(1), "achieved_goal": _box(1), "desired_goal": _box(1)})  # fmt: skip

    def _obs(self):
        x = np.array([self.x], np.float32)
        return {"observation": x, "achieved_goal": x.copy(), "desired_goal": np.array([self.goal], np.float32)}  # fmt: skip

    def compute_reward(self, achieved, desired, info):
        far = np.linalg.norm(np.asarray(achieved) - np.asarray(desired), axis=-1)
        return -(far >= 0.1).astype(np.float32)

    def step(self, action):
        obs, _, terminated, truncated, info = super().step(action)
        pay = self.compute_reward(obs["achieved_goal"], obs["desired_goal"], info)
        return obs, float(pay), terminated, truncated, info


for name, cls in (("ToyPoint-v0", Point), ("ToyGoal-v0", Goal)):
    if name not in gymnasium.registry:
        gymnasium.register(name, entry_point=cls, max_episode_steps=20)


class VecPoint:
    """``Point`` as a vectorised simulator (rl/vec.py's contract), on numpy."""

    act_dim, max_episode_length, device = 1, 20, None
    low, high = np.array([-1.0]), np.array([1.0])

    def __init__(self, num_envs: int, start: float = 1.0, ends: bool = True):
        self.num_envs, self.start, self.ends = num_envs, start, ends

    def _new(self, mask):
        n = int(mask.sum())
        self.x[mask] = self.rng.uniform(-self.start, self.start, n)
        self.goal[mask] = self.rng.uniform(-1, 1, n)
        self.t[mask] = 0

    def _obs(self):
        return np.stack([self.x, self.goal], 1).astype(np.float32)

    def reset(self, seed):
        self.rng = np.random.default_rng(seed)
        self.x, self.goal, self.t = (np.zeros(self.num_envs) for _ in range(3))
        self._new(np.ones(self.num_envs, dtype=bool))
        return self._obs()

    def step(self, actions):
        assert isinstance(actions, np.ndarray) and np.all(np.abs(actions) <= 1)
        self.x += 0.2 * actions[:, 0]
        self.t += 1
        far = np.abs(self.x - self.goal)
        over = (self.t >= 20) & self.ends
        self._new(over)
        return (
            self._obs(),
            -far,
            np.zeros(self.num_envs, dtype=bool),
            over,
            {"success": far < 0.1},
        )

    def close(self):
        pass


def rsl_env(num_envs: int, start: float = 1.0):
    """``VecPoint`` behind rsl_rl's own ``VecEnv``, as Isaac Lab's and mjlab's wrappers give it."""
    import torch
    from rsl_rl.env import VecEnv
    from tensordict import TensorDict

    inner = VecPoint(num_envs, start)

    class Env(VecEnv):
        num_actions, max_episode_length, device, cfg = 1, 20, "cpu", {}

        def __init__(self):
            self.num_envs = num_envs
            self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long)
            self.obs = self._groups(inner.reset(0))

        @staticmethod
        def _groups(obs):
            obs = torch.as_tensor(obs)
            return TensorDict(
                {"policy": obs, "critic": torch.cat([obs, obs[:, :1] - obs[:, 1:]], 1)},
                [len(obs)],
            )

        def get_observations(self):
            return self.obs

        def step(self, actions):
            obs, reward, _, over, _ = inner.step(np.clip(actions.numpy(), -1, 1))
            self.obs = self._groups(obs)
            cut = torch.as_tensor(over)
            return (
                self.obs,
                torch.as_tensor(reward, dtype=torch.float32),
                cut.long(),
                {"time_outs": cut},
            )

    return Env()
