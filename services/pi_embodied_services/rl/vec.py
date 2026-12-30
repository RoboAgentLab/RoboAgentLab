"""The vectorised-environment contract of ``rl.train --trainer rsl-rl-ppo``: many copies of a task stepped at once.

``--env vec:<module>:<callable>`` calls ``callable(num_envs=<n>, **kwargs)`` and gets an object with

- ``num_envs``, ``act_dim`` and ``max_episode_length`` (whole numbers), ``low`` and ``high`` (the action's
  bounds, infinite where it has none) and ``device`` (a torch device's name; None for an environment on numpy);
- ``reset(seed)``: every copy starts anew; the observations;
- ``step(actions)``: ``(observations, reward, terminated, truncated, info)``, each a row per copy. A copy whose
  episode ended has started its next one, and its row of ``observations`` is that episode's first. ``info`` may
  hold ``task_reward`` (the task's own reward where ``reward`` is another), ``success`` (whether the episode a
  copy just ended succeeded) and ``reward_terms`` (``{name: row per copy}``);
- ``close()``.

Observations are ``[num_envs, n]``, or a dict of such groups: ``policy`` is what the policy reads, and
``critic``, when there is one, what the critic reads. Arrays are numpy's or torch's on ``device``.

Three things fill it: ``GymVec`` (copies of a gymnasium environment in this process: for a small environment,
not for speed), an object with the members above, and an rsl_rl ``VecEnv``, which is what Isaac Lab's and
mjlab's own rsl_rl wrappers are (``FromRsl``). No simulator is imported here and none was run through it.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field

import numpy as np

from pi_embodied_services.rl import ppo

PREFIX = "vec:"


def policy_obs(obs):
    return obs["policy"] if isinstance(obs, dict) else obs


def rows(x) -> np.ndarray:
    """A row per copy as numpy, from numpy or torch."""
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


class GymVec:
    """``n`` copies of a gymnasium environment behind the contract, stepped one after another."""

    device = None

    def __init__(self, make, n: int):
        self._envs = [make() for _ in range(n)]
        sp = ppo.spaces_of(self._envs[0])
        if sp["kind"] != "box":
            self.close()
            raise ValueError(
                "actions are a Discrete: rsl_rl's policies here give numbers (a 1-D Box)"
            )
        self.num_envs, self.act_dim = n, sp["act_dim"]
        self.low, self.high = sp["low"], sp["high"]
        spec = getattr(getattr(self._envs[0], "env", self._envs[0]), "spec", None)
        self.max_episode_length = getattr(spec, "max_episode_steps", None) or 1000

    def reset(self, seed: int):
        return np.stack(
            [self._flat(e.reset(seed=seed + i)[0]) for i, e in enumerate(self._envs)]
        )

    @staticmethod
    def _flat(obs):
        return np.asarray(obs, dtype=np.float32).reshape(-1)

    def step(self, actions):
        n = self.num_envs
        obs, reward = [], np.zeros(n)
        terminated, truncated, success = (np.zeros(n, dtype=bool) for _ in range(3))
        task, terms = np.zeros(n), {}
        for i, env in enumerate(self._envs):
            o, reward[i], terminated[i], truncated[i], info = env.step(actions[i])
            task[i] = info.get("task_reward", reward[i])
            for name, v in (info.get("reward_terms") or {}).items():
                terms.setdefault(name, np.zeros(n))[i] = v
            if terminated[i] or truncated[i]:
                success[i] = bool(info.get("is_success", info.get("success", False)))
                o, _ = env.reset()
            obs.append(self._flat(o))
        info = {"task_reward": task, "success": success}
        if terms:
            info["reward_terms"] = terms
        return np.stack(obs), reward, terminated, truncated, info

    def close(self):
        for env in getattr(self, "_envs", []):
            env.close()


class FromRsl:
    """An rsl_rl ``VecEnv`` behind the contract. It states no action bounds: they are infinite. It is reset
    by whoever made it, so ``seed`` is that one's to use."""

    def __init__(self, env):
        self._env = env
        self.num_envs, self.act_dim = env.num_envs, env.num_actions
        length = env.max_episode_length
        self.max_episode_length = (
            int(length.max()) if hasattr(length, "max") else int(length)
        )
        self.device = str(env.device)
        self.low, self.high = (
            np.full(self.act_dim, -np.inf),
            np.full(self.act_dim, np.inf),
        )

    @staticmethod
    def _groups(obs):
        # A TensorDict of groups; `policy` is the name both wrappers give the policy's.
        return {k: obs[k] for k in ("policy", "critic") if k in obs}

    def reset(self, seed: int):
        return self._groups(self._env.get_observations())

    def step(self, actions):
        obs, reward, dones, extras = self._env.step(actions)
        dones = dones.bool()
        cut = extras.get("time_outs")
        cut = dones & cut.bool() if cut is not None else dones & False
        return self._groups(obs), reward, dones & ~cut, cut, {}

    def close(self):
        if hasattr(self._env, "close"):
            self._env.close()


def make_vec(env_id: str, n: int, kwargs, wrap=lambda env: env):
    """The contract's object for ``--env``: ``vec:<module>:<callable>``, else ``n`` copies of a gymnasium
    environment, each through ``wrap`` (a reward program)."""
    if not env_id.startswith(PREFIX):
        return GymVec(lambda: wrap(kwargs.make(env_id)), n)
    module, _, name = env_id[len(PREFIX) :].partition(":")
    factory = (
        getattr(importlib.import_module(module), name, None)
        if module and name
        else None
    )
    if not callable(factory):
        raise ValueError(f"--env {env_id}: expected {PREFIX}<module>:<callable>")
    kwargs.verify()
    env = factory(
        num_envs=n, **kwargs.given, **{k: a["file"] for k, a in kwargs.assets.items()}
    )
    if hasattr(env, "get_observations") and hasattr(env, "num_actions"):
        env = FromRsl(env)
    missing = [
        a
        for a in (
            "num_envs",
            "act_dim",
            "max_episode_length",
            "low",
            "high",
            "device",
            "reset",
            "step",
            "close",
        )
        if not hasattr(env, a)
    ]
    if missing:
        raise ValueError(
            f"--env {env_id}: the vectorised environment has no {', '.join(missing)}"
        )
    if env.num_envs != n:
        env.close()
        raise ValueError(f"--env {env_id} made {env.num_envs} copies, not {n}")
    return env


@dataclass
class VecLog:
    """A curve point over the last finished episodes of all copies, in ``ppo.EpisodeLog``'s form."""

    n: int
    episodes: int = 0
    _last: list = field(default_factory=list)
    _sums: dict = field(default_factory=dict)

    def step(self, reward, info: dict, over) -> None:
        reward, over = rows(reward), rows(over)
        terms = info.get("reward_terms") or {}
        given = {"": reward, "task": rows(info.get("task_reward", reward))}
        given.update({f"term:{name}": rows(v) for name, v in terms.items()})
        for name, v in given.items():
            self._sums.setdefault(name, np.zeros(self.n))
            self._sums[name] += v
        for i in np.flatnonzero(over):
            self.episodes += 1
            self._last.append({name: float(s[i]) for name, s in self._sums.items()})
        self._last = self._last[-ppo.EpisodeLog.LAST :]
        for s in self._sums.values():
            s[over.astype(bool)] = 0.0

    def point(self, steps: int) -> dict:
        def mean(name):
            return (
                float(np.mean([e.get(name, 0.0) for e in self._last]))
                if self._last
                else None
            )

        out = {
            "steps": steps,
            "episodes": self.episodes,
            "mean_return": mean(""),
            "mean_task_return": mean("task"),
        }
        terms = [name for name in self._sums if name.startswith("term:")]
        if terms and self._last:
            out["terms"] = {name[len("term:") :]: mean(name) for name in terms}
        return out


def evaluate_vec(env, policy, episodes: int, seed: int) -> dict:
    """``ppo.evaluate``'s account of the first episode of each of ``env``'s copies (one per episode)."""
    obs = rows(policy_obs(env.reset(seed)))
    n = env.num_envs
    total, length = np.zeros(n), np.zeros(n, dtype=int)
    open_, flags = np.ones(n, dtype=bool), [None] * n
    actions = np.zeros((n, env.act_dim), dtype=np.float32)
    for _ in range(int(env.max_episode_length) + 1):
        for i in np.flatnonzero(open_):
            actions[i] = policy.act(obs[i])
        obs, reward, terminated, truncated, info = env.step(_on(env, actions))
        obs = rows(policy_obs(obs))
        total += np.where(open_, rows(info.get("task_reward", reward)), 0.0)
        length += open_
        ended = open_ & (rows(terminated) | rows(truncated)).astype(bool)
        if "success" in info:
            for i in np.flatnonzero(ended):
                flags[i] = bool(rows(info["success"])[i])
        open_ &= ~ended
        if not open_.any():
            break
    if open_.any():
        raise ValueError(
            f"{int(open_.sum())} of {n} evaluation episodes did not end within max_episode_length "
            f"({env.max_episode_length})"
        )
    told = [f for f in flags if f is not None]
    return {
        "episodes": episodes,
        "mean_task_return": float(total.mean()),
        "min_task_return": float(total.min()),
        "mean_length": float(length.mean()),
        "success_rate": sum(told) / n if len(told) == n else None,
        "task_returns": [float(t) for t in total],
        "lengths": [int(v) for v in length],
        "successes": flags,
    }


def _on(env, actions: np.ndarray):
    """Actions as the environment takes them: numpy, or a torch tensor on its device."""
    if env.device is None:
        return actions.copy()
    import torch

    return torch.as_tensor(actions, device=env.device)
