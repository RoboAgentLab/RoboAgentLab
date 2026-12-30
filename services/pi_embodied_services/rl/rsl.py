"""rsl_rl behind ``rl.train`` (``--trainer rsl-rl-ppo``): written against rsl-rl-lib 6.1.0, the trainer of Isaac Lab and mjlab.

PPO on ``num_envs`` copies of a task stepped at once (the contract of ``rl/vec.py``), with rsl_rl's own runner,
algorithm and defaults except where the job names a hyperparameter: ``layers`` hidden layers of ``hidden`` ELU
units for the policy and the critic, a Gaussian of learned width, observations normalised by their running mean
and deviation (``normalize`` 0 turns that off), and the learning rate adapted to ``desired_kl`` (0 keeps it).
``steps`` counts every copy's steps and is rounded up to whole rollouts. Training runs on the environment's device.

The policy is exported to ``rl/policy.py``'s arrays and compared with rsl_rl's own before it counts; an rsl_rl
checkpoint is not written, since rsl_rl loads one with ``torch.load(weights_only=False)``. Its other
algorithms, its recurrent and image models, distillation, and training on several GPUs are not used.
"""

from __future__ import annotations

import contextlib
import math
import sys
from collections import deque
from dataclasses import dataclass

import numpy as np

from pi_embodied_services.rl.policy import mlp_arrays
from pi_embodied_services.rl.sb3 import _linear, same
from pi_embodied_services.rl.vec import VecLog, policy_obs, rows


@dataclass(frozen=True)
class RslConfig:
    steps: int = 50_000
    num_envs: int = 16
    rollout: int = 24
    epochs: int = 5
    minibatches: int = 4
    lr: float = 1e-3
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    entropy: float = 0.01
    desired_kl: float = 0.01
    hidden: int = 128
    layers: int = 3
    init_std: float = 1.0
    normalize: int = 1


def check(config: RslConfig) -> None:
    for name, v in vars(config).items():
        least = 0 if name == "normalize" else 1
        if isinstance(v, int) and v < least:
            raise ValueError(f"{name} must be a whole number >= {least}, not {v}")
        if isinstance(v, float) and not (
            0 <= v if name in ("entropy", "desired_kl") else 0 < v
        ):
            raise ValueError(f"{name} must be > 0, not {v}")
    if config.num_envs * config.rollout < config.minibatches:
        raise ValueError(
            f"a rollout of {config.num_envs * config.rollout} steps does not split into {config.minibatches} minibatches"
        )


def _adapter(env, log: VecLog, seen: deque, seed: int):
    import torch
    from rsl_rl.env import VecEnv
    from tensordict import TensorDict

    where = env.device or "cpu"

    def tensor(x, dtype=torch.float32):
        return torch.as_tensor(x, dtype=dtype, device=where)

    def groups(obs):
        obs = obs if isinstance(obs, dict) else {"policy": obs}
        return TensorDict(
            {k: tensor(v) for k, v in obs.items()},
            batch_size=[env.num_envs],
            device=where,
        )

    low, high = tensor(env.low), tensor(env.high)

    class Adapter(VecEnv):
        num_envs, num_actions = env.num_envs, env.act_dim
        max_episode_length = int(env.max_episode_length)
        device = where
        cfg = {}

        def __init__(self):
            self.episode_length_buf = torch.zeros(
                env.num_envs, dtype=torch.long, device=where
            )
            self._obs = groups(env.reset(seed))

        def get_observations(self):
            return self._obs

        def step(self, actions):
            sent = torch.maximum(torch.minimum(actions, high), low)
            obs, reward, terminated, truncated, info = env.step(
                rows(sent).copy() if env.device is None else sent
            )
            over = tensor(terminated, torch.bool) | tensor(truncated, torch.bool)
            log.step(reward, info, over)
            self._obs = groups(obs)
            seen.append(rows(policy_obs(obs))[0].copy())
            self.episode_length_buf = torch.where(over, 0, self.episode_length_buf + 1)
            cut = tensor(truncated, torch.bool) & ~tensor(terminated, torch.bool)
            return self._obs, tensor(reward), over.long(), {"time_outs": cut}

    return Adapter()


def train(env, config: RslConfig, seed: int, on_update=None):
    """``(policy arrays, curve, versions)`` on ``env``, an object of ``rl/vec.py``'s contract."""
    check(config)
    try:
        from importlib.metadata import version

        import torch
        from rsl_rl.runners import OnPolicyRunner
    except ImportError as e:
        raise ValueError(
            f"--trainer rsl-rl-ppo needs rsl-rl-lib in this Python (the services' rl-rsl extra): {e}"
        ) from None
    torch.manual_seed(seed)
    log, seen, curve = VecLog(env.num_envs), deque(maxlen=64), []
    adapter = _adapter(env, log, seen, seed)
    net = {
        "class_name": "MLPModel",
        "hidden_dims": [config.hidden] * config.layers,
        "activation": "elu",
        "obs_normalization": bool(config.normalize),
    }
    critic = "critic" if "critic" in adapter.get_observations() else "policy"
    per = config.num_envs * config.rollout
    cfg = {
        "num_steps_per_env": config.rollout,
        "save_interval": 1 << 30,
        "obs_groups": {"actor": ["policy"], "critic": [critic]},
        "actor": {
            **net,
            "distribution_cfg": {
                "class_name": "GaussianDistribution",
                "init_std": config.init_std,
            },
        },
        "critic": net,
        "algorithm": {
            "class_name": "PPO",
            "num_learning_epochs": config.epochs,
            "num_mini_batches": config.minibatches,
            "learning_rate": config.lr,
            "gamma": config.gamma,
            "lam": config.lam,
            "clip_param": config.clip,
            "entropy_coef": config.entropy,
            "schedule": "adaptive" if config.desired_kl else "fixed",
            "desired_kl": config.desired_kl or 0.01,
        },
    }

    def point(_runner, it, _losses, _stats):
        curve.append(log.point((it + 1) * per))
        if on_update:
            on_update(curve[-1])

    # rsl_rl prints its networks and every iteration; the job's stdout is its result's.
    with contextlib.redirect_stdout(sys.stderr):
        runner = OnPolicyRunner(adapter, cfg, log_dir=None, device=adapter.device)
        runner.iteration_callbacks.append(point)
        runner.learn(math.ceil(config.steps / per))
        act = runner.get_inference_policy(device=adapter.device)
    actor = runner.alg.actor
    norm = None
    if config.normalize:
        n = actor.obs_normalizer
        norm = (rows(n.mean), rows(n.std) + n.eps)
    arrays = mlp_arrays(
        _linear(actor.mlp),
        kind="box",
        activation="elu",
        norm=norm,
        low=env.low,
        high=env.high,
    )

    def predict(obs):
        from tensordict import TensorDict

        x = torch.as_tensor(obs[None], dtype=torch.float32, device=adapter.device)
        with torch.inference_mode():
            out = act(TensorDict({"policy": x}, batch_size=[1]))
        return np.clip(rows(out)[0], env.low, env.high)

    same(arrays, predict, seen)
    return (
        arrays,
        curve,
        {"rsl-rl-lib": version("rsl-rl-lib"), "torch": torch.__version__},
    )
