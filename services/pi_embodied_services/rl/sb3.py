"""Stable-Baselines3 behind ``rl.train`` (``--trainer sb3-ppo``, ``sb3-sac``, ``sb3-td3``): written against 2.9.2.

One gymnasium environment on the CPU (or wherever SB3 puts its networks), SB3's own algorithms with SB3's
defaults except where the job names a hyperparameter; two hidden layers of ``hidden`` units. ``her`` above 0
relabels that many goals a transition (``HerReplayBuffer``, the ``future`` strategy) for ``sb3-sac`` and
``sb3-td3`` on an environment with goals: a dict observation of ``observation``, ``achieved_goal`` and
``desired_goal``, and ``compute_reward``. Observations are not normalised, as SB3 does not by default.

The policy is exported to ``rl/policy.py``'s arrays and compared with SB3's own ``predict`` on observations
of the training before it counts; SB3's zip is not written, since loading one unpickles it.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from pi_embodied_services.rl import ppo
from pi_embodied_services.rl.policy import MlpPolicy, mlp_arrays

GOAL_KEYS = ("achieved_goal", "desired_goal", "observation")
#: Environment steps between two curve points of an off-policy training.
POINT_STEPS = 1024
#: How far an exported policy's action may be from SB3's own, of the bounds' width or in absolute terms.
TOLERANCE = 1e-3


@dataclass(frozen=True)
class PpoConfig:
    steps: int = 50_000
    rollout: int = 2048
    epochs: int = 10
    minibatch: int = 64
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    entropy: float = 0.0
    hidden: int = 64


@dataclass(frozen=True)
class SacConfig:
    steps: int = 50_000
    lr: float = 3e-4
    gamma: float = 0.99
    minibatch: int = 256
    buffer: int = 1_000_000
    starts: int = 100
    tau: float = 0.005
    train_every: int = 1
    updates: int = 1
    hidden: int = 256
    her: int = 0


@dataclass(frozen=True)
class Td3Config(SacConfig):
    lr: float = 1e-3


def check(config) -> None:
    for name, v in vars(config).items():
        least = 0 if name in ("her", "starts") else 1
        if isinstance(v, int) and v < least:
            raise ValueError(f"{name} must be a whole number >= {least}, not {v}")
        if isinstance(v, float) and not (0 <= v if name == "entropy" else 0 < v):
            raise ValueError(f"{name} must be > 0, not {v}")


def spaces_of(env) -> dict:
    """``ppo.spaces_of`` with ``obs``: the keys and sizes of a dict observation in SB3's order, None for an array."""
    o = env.observation_space
    if type(o).__name__ != "Dict":
        return {**ppo.spaces_of(env), "obs": None}
    keys = {}
    for name, space in o.spaces.items():
        if type(space).__name__ != "Box":
            raise ValueError(
                f"the observation's {name} is a {type(space).__name__}: this trainer takes Boxes"
            )
        keys[name] = int(np.prod(space.shape))

    class Flat:
        observation_space = type("Box", (), {"shape": (sum(keys.values()),)})()
        action_space = env.action_space

    return {**ppo.spaces_of(Flat), "obs": keys}


def _wrapped(env, log: ppo.EpisodeLog, seen: deque):
    import gymnasium

    class Env(gymnasium.Env):
        """The job's environment as SB3 must have it (a ``gymnasium.Env``), its episodes written down."""

        observation_space = env.observation_space
        action_space = env.action_space

        def reset(self, *, seed=None, options=None):
            return env.reset(seed=seed)

        def step(self, action):
            obs, r, terminated, truncated, info = env.step(action)
            log.step(r, info, bool(terminated or truncated))
            seen.append(obs)
            return obs, r, terminated, truncated, info

        def compute_reward(self, achieved, desired, info):
            return env.unwrapped.compute_reward(achieved, desired, info)

        def close(self):
            env.close()

    return Env()


def _linear(modules) -> list:
    """``(W, b)`` of the fully connected layers, the way ``rl/policy.py`` multiplies them."""
    import torch

    return [
        (m.weight.detach().cpu().numpy().T, m.bias.detach().cpu().numpy())
        for m in modules
        if isinstance(m, torch.nn.Linear)
    ]


def export(model, algorithm: str, sp: dict) -> dict:
    p = model.policy
    if algorithm == "ppo":
        layers = _linear([*p.mlp_extractor.policy_net, p.action_net])
        form = {"activation": "tanh", "output": "linear"}
    elif algorithm == "sac":
        layers = _linear([*p.actor.latent_pi, p.actor.mu])
        form = {"activation": "relu", "output": "tanh"}
    else:
        layers = _linear(p.actor.mu)
        form = {"activation": "relu", "output": "tanh"}
    return mlp_arrays(
        layers, kind=sp["kind"], keys=sp["obs"], low=sp["low"], high=sp["high"], **form
    )


def same(arrays: dict, predict, seen) -> None:
    """ValueError unless the exported policy acts as the trainer's own (``predict``) on ``seen``."""
    policy = MlpPolicy(arrays)
    for obs in seen:
        want, got = (
            np.asarray(predict(obs)).reshape(-1),
            np.asarray(policy.act(obs)).reshape(-1),
        )
        scale = 1.0
        if policy.info["kind"] == "box":
            width = arrays["high"] - arrays["low"]
            scale = np.where(
                np.isfinite(width),
                np.maximum(width, 1.0),
                np.maximum(np.abs(want), 1.0),
            )
        if want.shape != got.shape or not np.all(
            np.abs(want - got) <= TOLERANCE * scale
        ):
            raise ValueError(
                f"the exported policy does not act as the trained one ({got.tolist()}, not {want.tolist()}): it is not written"
            )


def train(
    env,
    config,
    seed: int,
    on_update=None,
    algorithm: str = "ppo",
    replaced: bool = False,
):
    """``(policy arrays, curve, versions)``. ``replaced``: the environment's reward is a reward program's."""
    try:
        import stable_baselines3 as sb3
        import torch
        from stable_baselines3.common.callbacks import BaseCallback
    except ImportError as e:
        raise ValueError(
            f"--trainer sb3-{algorithm} needs stable-baselines3 in this Python (the services' rl-sb3 extra): {e}"
        ) from None
    check(config)
    sp = spaces_of(env)
    if algorithm != "ppo" and (
        sp["kind"] != "box" or not np.all(np.isfinite([sp["low"], sp["high"]]))
    ):
        raise ValueError(
            f"sb3-{algorithm} takes actions within finite bounds (a 1-D Box)"
        )
    log, seen, curve = ppo.EpisodeLog(), deque(maxlen=64), []
    every = min(config.rollout, config.steps) if algorithm == "ppo" else POINT_STEPS

    class Curve(BaseCallback):
        def _on_step(self) -> bool:
            if self.num_timesteps % every == 0:
                self.point()
            return True

        def point(self):
            curve.append(log.point(self.num_timesteps))
            if on_update:
                on_update(curve[-1])

    common = {
        "policy": "MultiInputPolicy" if sp["obs"] else "MlpPolicy",
        "env": _wrapped(env, log, seen),
        "learning_rate": config.lr,
        "gamma": config.gamma,
        "batch_size": config.minibatch,
        "policy_kwargs": {"net_arch": [config.hidden, config.hidden]},
        "seed": seed,
        "verbose": 0,
    }
    if algorithm == "ppo":
        if every < 2:
            raise ValueError("sb3-ppo needs a rollout of at least 2 steps")
        model = sb3.PPO(
            **{**common, "batch_size": min(config.minibatch, every)},
            n_steps=every, n_epochs=config.epochs, gae_lambda=config.lam, clip_range=config.clip,
            ent_coef=config.entropy, device="cpu",
        )  # fmt: skip
    else:
        extra = {}
        if config.her:
            if replaced:
                raise ValueError(
                    "her relabels with the environment's own compute_reward: it takes no --reward"
                )
            if tuple(sorted(sp["obs"] or ())) != GOAL_KEYS or not hasattr(
                env.unwrapped, "compute_reward"
            ):
                raise ValueError(
                    f"her needs an environment with goals: a dict observation of {', '.join(GOAL_KEYS)}, and compute_reward"
                )
            limit = getattr(getattr(env, "spec", None), "max_episode_steps", None)
            if not limit or config.starts < limit:
                raise ValueError(
                    f"her samples finished episodes: starts must be at least the episode's step limit ({limit}), not {config.starts}"
                )
            extra = {
                "replay_buffer_class": sb3.HerReplayBuffer,
                "replay_buffer_kwargs": {
                    "n_sampled_goal": config.her,
                    "goal_selection_strategy": "future",
                },
            }
        model = {"sac": sb3.SAC, "td3": sb3.TD3}[algorithm](
            **common, **extra, buffer_size=min(config.buffer, config.steps), learning_starts=config.starts,
            tau=config.tau, train_freq=config.train_every, gradient_steps=config.updates,
        )  # fmt: skip
    callback = Curve()
    model.learn(total_timesteps=config.steps, callback=callback)
    if not curve or curve[-1]["steps"] != model.num_timesteps:
        callback.point()
    arrays = export(model, algorithm, sp)
    same(arrays, lambda o: model.predict(o, deterministic=True)[0], seen)
    versions = {"stable-baselines3": sb3.__version__, "torch": torch.__version__}
    return arrays, curve, versions
