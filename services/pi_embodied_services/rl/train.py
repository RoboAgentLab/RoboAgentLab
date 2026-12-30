"""The training job (``exec/rl_train``): a policy for a gymnasium environment, under a reward program or its own reward.

    python -m pi_embodied_services.rl.train --env CartPole-v1 --out <dir> [--reward reward.py]
        [--trainer ppo-numpy|sb3-ppo|sb3-sac|sb3-td3|rsl-rl-ppo] [--steps 50000] [--seed 0] [--eval-episodes 20] [--import <module>] [--kwargs <json object>]
        [--init <policy.npz>] [--<hyperparameter> <value>]

Writes ``<dir>/policy.npz`` (the arrays ``ppo.act`` takes), ``<dir>/reward.py`` (the reward program
it trained under, when there was one) and ``<dir>/train.json``: the environment, the keyword
arguments it was made with (``--kwargs``, ``rl/env_kwargs.py``: under ``kwargs`` the ones that named
no file, as given, and under ``assets`` the ones that did, by the SHA-256 of its bytes), the reward program's SHA-256
(null without one), the hyperparameters, the curve, and the evaluation of the final policy under
the environment's own reward. ``<dir>`` must not already hold a
``train.json``. The last line printed is the path of ``train.json``.

A training that is not finite fails: when a point of the curve, an array of the final policy or a
number of its evaluation is a NaN or an infinity (``ppo.not_finite``; an environment that pays a
reward past all bounds does this to the networks), the job writes nothing, says what was not finite
as its last line of stderr and exits 1. So a ``train.json`` is always strict JSON, and exit 0 always
means a policy whose every number is one. A training whose numbers are all finite is untouched by
this.

``--init <policy.npz>`` starts ``ppo-numpy`` from a policy it made for the same spaces and width, as a
level of a difficulty ladder does (``isolated.read_policy`` checks it); ``train.json`` then has ``init``.

``--trainer`` picks what trains, each with its own hyperparameters: ``ppo-numpy`` (``rl/ppo.py``, the default
and the reference, which needs numpy only), Stable-Baselines3's PPO, SAC and TD3 (``rl/sb3.py``) and rsl_rl's
PPO on many copies of an environment (``rl/rsl.py``, ``rl/vec.py``: ``--env vec:<module>:<callable>`` is a
vectorised simulator, and takes no ``--reward``). Whatever trains, the policy file is arrays
(``rl/policy.py``), those arrays are what is evaluated, and the evaluation is under the environment's own
reward. ``train.json`` then also has ``trainer_versions``. ``rl.isolated`` trains with ``ppo-numpy`` only.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np

from pi_embodied_services.rl import policy as policies
from pi_embodied_services.rl import ppo, rsl, sb3, vec
from pi_embodied_services.rl.env_kwargs import EnvKwargs
from pi_embodied_services.rl.reward import (
    RewardEnv,
    RewardError,
    load_reward,
    reward_sha256,
)

#: The hyperparameters of each trainer, by its name.
TRAINERS = {
    "ppo-numpy": ppo.Config,
    "sb3-ppo": sb3.PpoConfig,
    "sb3-sac": sb3.SacConfig,
    "sb3-td3": sb3.Td3Config,
    "rsl-rl-ppo": rsl.RslConfig,
}


class NotFinite(ValueError):
    """The training produced a number that is none; the message says where."""


def _finite(policy: dict, curve: list, evaluation: dict) -> None:
    where = ppo.not_finite(policy, curve, evaluation)
    if where:
        raise NotFinite(
            f"the training is not finite ({where} holds a NaN or an infinity): no policy is written"
        )


def _progress(point: dict) -> None:
    # Checked as it is printed: a training that went wrong stops at that update, not at its budget.
    _finite({}, [point], {})
    print(json.dumps(point, allow_nan=False), file=sys.stderr)


def _start(path: str, env, config) -> dict:
    """The policy training starts from: the reference trainer's own arrays, for these spaces and this width."""
    from pi_embodied_services.rl.isolated import SandboxError, read_policy

    try:
        return read_policy(Path(path), ppo.spaces_of(env), config.hidden)
    except SandboxError as e:
        raise ValueError(f"--init {path}: {e}") from None


def _trained(args, config, make, kwargs, wrap):
    """Train and evaluate: ``(policy, curve, evaluation, spaces, versions)``, checked for finite numbers."""
    seed = args.seed + 1_000_000
    init = getattr(args, "init", None)
    if args.trainer == "ppo-numpy":
        env = make()
        try:
            # Named only when there is one, so a training from scratch is called as it always was.
            start = {} if init is None else {"init": _start(init, env, config)}
            policy, curve = ppo.train(
                env, config, args.seed, on_update=_progress, **start
            )
        finally:
            env.close()
        _finite(policy, curve, {})
        env = make()
        try:
            evaluation = ppo.evaluate(env, policy, args.eval_episodes, seed)
        finally:
            env.close()
        return policy, curve, evaluation, ppo.spaces_of(env), None
    if args.trainer == "rsl-rl-ppo":
        env = vec.make_vec(args.env, config.num_envs, kwargs, wrap)
        try:
            policy, curve, versions = rsl.train(env, config, args.seed, _progress)
        finally:
            env.close()
        sp = {"obs_dim": policy["W1"].shape[0], "kind": "box", "act_dim": env.act_dim}
    else:
        env = make()
        try:
            sp = sb3.spaces_of(env)
            policy, curve, versions = sb3.train(
                env,
                config,
                args.seed,
                _progress,
                args.trainer[4:],
                args.reward is not None,
            )
        finally:
            env.close()
    where = policies.finite(policy)
    if where:
        raise NotFinite(
            f"the training is not finite ({where} holds a NaN or an infinity): no policy is written"
        )
    _finite({}, curve, {})
    acting = policies.MlpPolicy(policy)
    if args.env.startswith(vec.PREFIX):
        env = vec.make_vec(args.env, args.eval_episodes, kwargs)
        try:
            evaluation = vec.evaluate_vec(env, acting, args.eval_episodes, seed)
        finally:
            env.close()
    else:
        env = make()
        try:
            evaluation = ppo.evaluate(env, {}, args.eval_episodes, seed, acting.act)
        finally:
            env.close()
    return policy, curve, evaluation, sp, versions


def run(args) -> dict:
    out = Path(args.out)
    if (out / "train.json").exists():
        raise ValueError(
            f"{out / 'train.json'} already exists: a training job never overwrites another's"
        )
    # A caller that builds its own arguments may name none: the reference trainer.
    args.trainer = getattr(args, "trainer", "ppo-numpy")
    kind = TRAINERS[args.trainer]
    config = kind(**{f.name: getattr(args, f.name) for f in fields(kind)})
    vectorised = args.env.startswith(vec.PREFIX)
    if vectorised and args.trainer != "rsl-rl-ppo":
        raise ValueError(
            f"--env {args.env} is a vectorised environment: it needs --trainer rsl-rl-ppo"
        )
    if vectorised and args.reward:
        raise ValueError(
            "a vectorised environment trains under its own reward: it takes no --reward"
        )
    init = getattr(args, "init", None)
    if init is not None and args.trainer != "ppo-numpy":
        raise ValueError(
            f"--init is a policy of ppo-numpy's: --trainer {args.trainer} starts from scratch"
        )
    # The account states the hyperparameters, and an infinite rate or clip is no number JSON has.
    for name, value in ppo.config_dict(config).items():
        if isinstance(value, float) and not math.isfinite(value):
            raise NotFinite(f"--{name} must be a finite number, not {value}")
    if args.eval_episodes < 1:
        raise ValueError(f"--eval-episodes must be >= 1, not {args.eval_episodes}")
    source = Path(args.reward).read_text(encoding="utf-8") if args.reward else None
    fn = load_reward(source) if source is not None else None
    init_sha256 = init and hashlib.sha256(Path(init).read_bytes()).hexdigest()
    kwargs = EnvKwargs.read(args.kwargs)
    import gymnasium

    for module in args.imports:
        importlib.import_module(module)

    def wrap(env):
        return RewardEnv(env, fn) if fn else env

    policy, curve, evaluation, spaces, versions = _trained(
        args, config, lambda: wrap(kwargs.make(args.env)), kwargs, wrap
    )
    _finite({}, curve, evaluation)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "policy.npz", **policy)
    if source is not None:
        (out / "reward.py").write_text(source, encoding="utf-8")
    sp = {k: v for k, v in spaces.items() if k in ("obs_dim", "kind", "act_dim")}
    body = {
        "env": args.env,
        **kwargs.record(),
        "imports": list(args.imports),
        "gymnasium": gymnasium.__version__,
        "spaces": sp,
        "reward_sha256": reward_sha256(source) if source is not None else None,
        "trainer": args.trainer,
        **({"trainer_versions": versions} if versions else {}),
        "config": ppo.config_dict(config),
        "seed": args.seed,
        "curve": curve,
        "evaluation": evaluation,
        **(
            {"init": {"file": str(Path(init).resolve()), "sha256": init_sha256}}
            if init
            else {}
        ),
        "policy": {
            "file": "policy.npz",
            "sha256": hashlib.sha256((out / "policy.npz").read_bytes()).hexdigest(),
        },
    }
    # Strict JSON: with every number finite this writes what it always wrote, and it cannot write a NaN.
    (out / "train.json").write_text(
        json.dumps(body, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return body


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--env", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reward")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-episodes", type=int, default=20)
    ap.add_argument("--import", dest="imports", action="append", default=[])
    ap.add_argument(
        "--kwargs", help="a JSON object of the environment's keyword arguments"
    )
    ap.add_argument("--init", help="start from this policy.npz of ppo-numpy's")
    ap.add_argument("--trainer", choices=list(TRAINERS), default="ppo-numpy")
    # The hyperparameters are the trainer's own, so it is read first.
    named = ap.parse_known_args(argv)[0].trainer
    for f in fields(TRAINERS[named]):
        ap.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    args = ap.parse_args(argv)
    try:
        run(args)
    except (RewardError, ValueError, OSError, ImportError) as e:
        print(f"rl.train: {e}", file=sys.stderr)
        return 1
    except RuntimeError as e:
        # What torch, Stable-Baselines3 and rsl_rl refuse a training with.
        if args.trainer == "ppo-numpy":
            raise
        print(f"rl.train: {args.trainer}: {' '.join(str(e).split())}", file=sys.stderr)
        return 1
    print(Path(args.out) / "train.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
