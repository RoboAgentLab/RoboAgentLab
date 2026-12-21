"""A gymnasium environment that takes a file among its keyword arguments (the ``--kwargs`` tests).

``KwFile-v0`` is a point on a line: each step moves it by the action times a gain, and the gain is
the number in the file ``scene`` names, read in the constructor. ``KwRoot-v0`` is the same point with
its gain in ``<root>/gain.txt``: a directory among the kwargs, which no job makes absolute or
digests, and a path the environment completes itself. Without that file the gain is 1, as a scene
directory falls back to its defaults; the gain is the observation's second number, so a policy's
observation statistics say which environment it was trained on. The jobs' tests name this module
with ``--import``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np


class FileEnv(gym.Env):
    def __init__(self, scene: str, scale: float = 1.0, rewrite: str | None = None):
        # A sandboxed child empties its import path when it enters the sandbox (rl/sandbox.py): an
        # environment made after that would read its file with the sandbox's rights.
        if not sys.path:
            raise RuntimeError("the environment was made inside the sandbox")
        self.scene = scene
        self.gain = float(Path(scene).read_text()) * scale
        # ``rewrite`` edits the file after it was read: "always", or "child" in a sandboxed child only
        # (told by its HOME: it makes its environment in the job's working directory, not its own).
        if rewrite == "always" or (
            rewrite == "child"
            and Path(os.environ.get("HOME", "")).name.startswith("pi-sandbox-")
        ):
            Path(scene).write_text(f"{self.gain / scale}\n\n")
        self.observation_space = gym.spaces.Box(-1e3, 1e3, (1,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
        self.x = 0.0

    def _obs(self):
        return np.array([self.x], dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.x = 0.0
        return self._obs(), {}

    def step(self, action):
        self.x += self.gain * float(np.asarray(action).reshape(-1)[0])
        return self._obs(), self.x, False, False, {"is_success": self.x > 0}


if "KwFile-v0" not in gym.registry:
    gym.register(id="KwFile-v0", entry_point=FileEnv, max_episode_steps=8)


class RootEnv(gym.Env):
    def __init__(
        self,
        root: str = "scene",
        lazy: bool = False,
        offset: float = 0.0,
        broken: bool = False,
    ):
        self.root = root
        # Two faults in this body that are TypeErrors, and no keyword the constructor lacks:
        # ``offset`` null (float(None)), and ``broken``, a call of its own with a keyword nobody gave.
        self.offset = float(offset)
        if broken:
            self._read(nope=1)
        # ``lazy`` reads the file at each reset instead: against the directory the process is in then.
        self.lazy = lazy
        self.gain = None if lazy else self._read()
        self.observation_space = gym.spaces.Box(-1e3, 1e3, (2,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
        self.x = 0.0

    def _read(self) -> float:
        file = Path(self.root) / "gain.txt"
        return float(file.read_text()) if file.is_file() else 1.0

    def _obs(self):
        return np.array([self.x, self.gain], dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.lazy:
            self.gain = self._read()
        self.x = self.offset
        return self._obs(), {}

    def step(self, action):
        self.x += self.gain * float(np.asarray(action).reshape(-1)[0])
        return self._obs(), self.x, False, False, {}


if "KwRoot-v0" not in gym.registry:
    gym.register(id="KwRoot-v0", entry_point=RootEnv, max_episode_steps=8)


class UnseededEnv(gym.Env):
    """A reset that draws from the process's own generator: not a function of its seed. ``g`` is a
    kwarg it accepts and ignores."""

    def __init__(self, g: float = 0.0):
        self.observation_space = gym.spaces.Box(-1e3, 1e3, (1,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
        self.x = 0.0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.x = float(np.random.uniform(-1, 1))
        return np.array([self.x], dtype=np.float32), {}

    def step(self, action):
        self.x += float(np.asarray(action).reshape(-1)[0])
        return np.array([self.x], dtype=np.float32), self.x, False, False, {}


if "KwUnseeded-v0" not in gym.registry:
    gym.register(id="KwUnseeded-v0", entry_point=UnseededEnv, max_episode_steps=8)
