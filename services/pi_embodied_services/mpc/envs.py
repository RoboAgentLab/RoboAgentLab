"""Which gymnasium environments can be their own model, and how their state is copied.

Planning on the true environment needs a second copy of it that can be put into the state the real
one is in, again and again. A gymnasium environment has no such call, so each supported environment
has an adapter here that says where its state lives. An environment without one is refused: a guess
that restored only part of a state would plan on a model that is not the environment and say
nothing. A module given with ``--import`` may add an adapter for its own environment
(``ADAPTERS[<id>] = Adapter(...)``).

Beside the state, a snapshot holds the step counter of the time limit, so a rollout from a restored
state is cut where the real episode would be.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from pi_embodied_services.rl.reward import split_reward


@dataclass(frozen=True)
class Adapter:
    #: The environment's state, as a value of its own that later steps do not change.
    snapshot: Callable[[Any], Any]
    #: Put a snapshot's state into an environment of the same id.
    restore: Callable[[Any, Any], None]
    #: Whether a terminated episode succeeded, for an environment whose ``info`` does not say; None
    #: when termination says nothing of success.
    success: Callable[[bool], bool] | None = None


def _state_array() -> dict:
    """Classic control: the whole state is the array ``env.unwrapped.state``."""

    def snapshot(env):
        return np.array(env.unwrapped.state, copy=True)

    def restore(env, state):
        env.unwrapped.state = np.array(state, copy=True)

    return {"snapshot": snapshot, "restore": restore}


#: By environment id. Pendulum-v1 never terminates; MountainCarContinuous-v0 terminates only at the goal.
ADAPTERS: dict[str, Adapter] = {
    "Pendulum-v1": Adapter(**_state_array()),
    "MountainCarContinuous-v0": Adapter(**_state_array(), success=bool),
}


@dataclass(frozen=True)
class Snapshot:
    state: Any
    #: The time limit's step counter; None for an environment without a time limit.
    elapsed: int | None


def _time_limit(env):
    """The wrapper that counts the episode's steps, or None."""
    while env is not None:
        if hasattr(env, "_elapsed_steps"):
            return env
        env = getattr(env, "env", None)
    return None


def bounds_of(env) -> tuple[np.ndarray, np.ndarray]:
    """The action bounds of an environment a sampling planner can drive; ValueError otherwise."""
    a = env.action_space
    if type(a).__name__ != "Box":
        raise ValueError(
            f"actions are a {type(a).__name__}: the planners sample continuous actions, a Box only"
        )
    low, high = (
        np.asarray(a.low, dtype=np.float64),
        np.asarray(a.high, dtype=np.float64),
    )
    if not (np.all(np.isfinite(low)) and np.all(np.isfinite(high))):
        raise ValueError(
            "the action Box is unbounded: the planners sample between its bounds"
        )
    return low, high


def adapter_of(env_id: str) -> Adapter:
    if env_id not in ADAPTERS:
        raise ValueError(
            f"{env_id} has no state adapter (pi_embodied_services/mpc/envs.py), so its state cannot be "
            f"copied into a model: the environments with one are {', '.join(sorted(ADAPTERS))}"
        )
    return ADAPTERS[env_id]


def snapshot(env, adapter: Adapter) -> Snapshot:
    limit = _time_limit(env)
    return Snapshot(
        adapter.snapshot(env), None if limit is None else int(limit._elapsed_steps)
    )


def restore(env, adapter: Adapter, snap: Snapshot) -> None:
    adapter.restore(env, snap.state)
    limit = _time_limit(env)
    if limit is not None and snap.elapsed is not None:
        limit._elapsed_steps = snap.elapsed


class Model:
    """A second copy of the environment, rolled forward from snapshots of the real one."""

    def __init__(self, env, adapter: Adapter, reward=None):
        self.env = env
        self.adapter = adapter
        self.reward = reward
        #: Environment steps taken in rollouts, for the record's timing.
        self.steps = 0
        # A gymnasium environment refuses a step before its first reset; the state it draws is replaced.
        env.reset(seed=0)

    def returns(self, snap: Snapshot, obs, candidates: np.ndarray) -> np.ndarray:
        """Each candidate sequence's return from ``snap``: the environment's own reward, or the
        reward program's when the model has one. A rollout ends where the episode would."""
        out = np.zeros(len(candidates))
        dtype = self.env.action_space.dtype
        for i, actions in enumerate(candidates):
            restore(self.env, self.adapter, snap)
            before = obs
            for action in actions.astype(dtype):
                after, r, terminated, truncated, info = self.env.step(action)
                self.steps += 1
                if self.reward is not None:
                    info = {**info, "task_reward": float(r)}
                    r, _ = split_reward(self.reward(before, action, after, info))
                out[i] += float(r)
                if terminated or truncated:
                    break
                before = after
        return out
