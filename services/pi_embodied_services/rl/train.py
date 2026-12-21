"""The training job (``exec/rl_train``): a policy for a gymnasium environment, under a reward program or its own reward.

    python -m pi_embodied_services.rl.train --env CartPole-v1 --out <dir> [--reward reward.py]
        [--steps 50000] [--seed 0] [--eval-episodes 20] [--import <module>] [--kwargs <json object>]
        [--<hyperparameter> <value>]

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

from pi_embodied_services.rl import ppo
from pi_embodied_services.rl.env_kwargs import EnvKwargs
from pi_embodied_services.rl.reward import (
    RewardEnv,
    RewardError,
    load_reward,
    reward_sha256,
)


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


def run(args) -> dict:
    out = Path(args.out)
    if (out / "train.json").exists():
        raise ValueError(
            f"{out / 'train.json'} already exists: a training job never overwrites another's"
        )
    config = ppo.Config(**{f.name: getattr(args, f.name) for f in fields(ppo.Config)})
    # The account states the hyperparameters, and an infinite rate or clip is no number JSON has.
    for name, value in ppo.config_dict(config).items():
        if isinstance(value, float) and not math.isfinite(value):
            raise NotFinite(f"--{name} must be a finite number, not {value}")
    if args.eval_episodes < 1:
        raise ValueError(f"--eval-episodes must be >= 1, not {args.eval_episodes}")
    source = Path(args.reward).read_text(encoding="utf-8") if args.reward else None
    fn = load_reward(source) if source is not None else None
    kwargs = EnvKwargs.read(args.kwargs)
    import gymnasium

    for module in args.imports:
        importlib.import_module(module)

    def make():
        env = kwargs.make(args.env)
        return RewardEnv(env, fn) if fn else env

    env = make()
    try:
        policy, curve = ppo.train(env, config, args.seed, on_update=_progress)
    finally:
        env.close()
    _finite(policy, curve, {})
    env = make()
    try:
        evaluation = ppo.evaluate(
            env, policy, args.eval_episodes, args.seed + 1_000_000
        )
    finally:
        env.close()
    _finite(policy, curve, evaluation)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "policy.npz", **policy)
    if source is not None:
        (out / "reward.py").write_text(source, encoding="utf-8")
    sp = {
        k: v
        for k, v in ppo.spaces_of(env).items()
        if k in ("obs_dim", "kind", "act_dim")
    }
    body = {
        "env": args.env,
        **kwargs.record(),
        "imports": list(args.imports),
        "gymnasium": gymnasium.__version__,
        "spaces": sp,
        "reward_sha256": reward_sha256(source) if source is not None else None,
        "trainer": "ppo-numpy",
        "config": ppo.config_dict(config),
        "seed": args.seed,
        "curve": curve,
        "evaluation": evaluation,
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
    for f in fields(ppo.Config):
        ap.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    args = ap.parse_args(argv)
    try:
        run(args)
    except (RewardError, ValueError, OSError, ImportError) as e:
        print(f"rl.train: {e}", file=sys.stderr)
        return 1
    print(Path(args.out) / "train.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
