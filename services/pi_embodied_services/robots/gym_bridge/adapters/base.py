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

"""What an adapter of an external environment class shares (see the package doc).

A repository's own simulator class (a ride with ``observe()`` and ``step(targets, throttle)``, a drone scene, a
whole-body scene) has its own observation, often a dictionary of named numbers, and its own way of taking a
command. The gym bridge, and the controller job that rides on it, want the Gymnasium calls: ``reset(seed=)``
returning ``(observation, info)``, ``step(action)`` returning ``(observation, reward, terminated, truncated,
info)``, and an ``action_space`` the bridge can read. An adapter subclasses :class:`EnvAdapter` and says three
things: how the external environment starts an episode (:meth:`EnvAdapter.begin`), how one flat action vector
becomes its command and one step (:meth:`EnvAdapter.advance`), and what of its observation the bridge sees
(:meth:`EnvAdapter.observe`). The base keeps the episode's bookkeeping, so every adapter refuses the same things
the same way: a step before a reset or after the episode ended, an action of the wrong size or with a number that
is not finite, and a step past ``max_steps`` (the episode is truncated there).

The module imports numpy only: the external environment is imported by the adapter's own module, in the
repository's own Python, and nothing of it is copied here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Any

import numpy as np


class Box:
    """A bounded vector space under the name the bridge reads a space by (``space_info`` goes by the class
    name), for a repository's Python that has no gymnasium. ``low`` and ``high`` are one number for
    every element or one per element."""

    def __init__(self, low: Any, high: Any, size: int, dtype: Any = np.float32):
        if size < 1:
            raise ValueError(f"a space has at least one element, not {size}")
        self.shape = (int(size),)
        self.dtype = np.dtype(dtype)
        self.low = np.broadcast_to(np.asarray(low, self.dtype), self.shape).copy()
        self.high = np.broadcast_to(np.asarray(high, self.dtype), self.shape).copy()
        if np.any(self.low > self.high):
            raise ValueError("a space's low is above its high")

    def __repr__(self) -> str:
        return f"Box({self.low.tolist()}, {self.high.tolist()}, {self.shape}, {self.dtype})"


def flatten(observation: Mapping[str, Any], keys: Sequence[str]) -> np.ndarray:
    """The numbers of a dictionary observation under ``keys``, in that order, as one float vector. A key is a
    name, or a dotted path into nested dictionaries (``"joints.knee"``); its value is a number or an array, taken
    flat. KeyError names a key the observation lacks."""
    parts = []
    for key in keys:
        value: Any = observation
        for name in key.split("."):
            if not isinstance(value, Mapping) or name not in value:
                raise KeyError(f"the observation has no {key!r}")
            value = value[name]
        parts.append(np.asarray(value, dtype=np.float64).reshape(-1))
    return np.concatenate(parts) if parts else np.zeros(0)


def named(action: Any, names: Sequence[str]) -> dict[str, float]:
    """A flat action vector as ``{name: value}`` in the order of ``names``: the form a command by name takes
    (joint targets by joint name). ValueError when the sizes differ."""
    flat = np.asarray(action, dtype=np.float64).reshape(-1)
    if flat.size != len(names):
        raise ValueError(f"the action has {flat.size} numbers for {len(names)} names")
    return {name: float(x) for name, x in zip(names, flat)}


class EnvAdapter:
    """An external environment behind the Gymnasium calls (see the module doc).

    A subclass sets ``action_space`` (and ``observation_space`` when it has one to state) and implements
    :meth:`begin` and :meth:`advance`; :meth:`observe` is the identity unless it overrides it. ``max_steps``
    truncates an episode the external environment does not end itself, and is what ``spec.max_episode_steps``
    reports, as a registered environment's time limit would."""

    action_space: Any = None
    observation_space: Any = None
    render_mode = None
    metadata: dict = {}

    def __init__(self, max_steps: int | None = None):
        if max_steps is not None and max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, not {max_steps}")
        self.spec = SimpleNamespace(max_episode_steps=max_steps, reward_threshold=None)
        self._steps = 0
        self._live = False

    # ---- what a subclass says ----

    def begin(self, seed: int | None) -> tuple[Any, dict]:
        """Start an episode of the external environment under ``seed``: its first observation, as it gives
        it, and the info."""
        raise NotImplementedError

    def advance(self, action: np.ndarray) -> tuple[Any, float, bool, dict]:
        """Turn ``action`` (float64, the action space's size, finite) into the external environment's command,
        step it once, and return its observation as it gives it, the reward, whether the episode ended of
        itself, and the info."""
        raise NotImplementedError

    def observe(self, raw: Any) -> Any:
        """What the bridge sees of an observation of the external environment (default: all of it)."""
        return raw

    def shut(self) -> None:
        """Release the external environment (default: nothing to release)."""

    # ---- the Gymnasium calls ----

    @property
    def unwrapped(self) -> "EnvAdapter":
        return self

    def reset(
        self, *, seed: int | None = None, options: Any = None
    ) -> tuple[Any, dict]:
        raw, info = self.begin(seed)
        self._steps, self._live = 0, True
        return self.observe(raw), dict(info or {})

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict]:
        if not self._live:
            raise RuntimeError(
                "step() before reset(), or after the episode ended: call reset()"
            )
        size = int(np.prod(self.action_space.shape))
        flat = np.array(action, dtype=np.float64).reshape(-1)
        if flat.size != size:
            raise ValueError(f"the action has {flat.size} numbers, not {size}")
        if not np.all(np.isfinite(flat)):
            raise ValueError("the action holds a number that is not finite")
        raw, reward, terminated, info = self.advance(flat)
        self._steps += 1
        terminated = bool(terminated)
        limit = self.spec.max_episode_steps
        truncated = not terminated and limit is not None and self._steps >= limit
        self._live = not (terminated or truncated)
        return self.observe(raw), float(reward), terminated, truncated, dict(info or {})

    def close(self) -> None:
        self._live = False
        self.shut()
