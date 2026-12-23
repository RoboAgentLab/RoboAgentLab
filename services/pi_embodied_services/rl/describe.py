"""What a reward program for a gymnasium environment is written against (``infra/reward_loop``).

    python -m pi_embodied_services.rl.describe --env CartPole-v1 [--import <module>] [--kwargs <json object>]

Prints one JSON object: the environment's id, its observation and action spaces as gymnasium
prints them, the trainer's reading of them (``ppo.spaces_of``: obs_dim, kind, act_dim and the
action bounds), the episode step limit and reward threshold its registration states (null when it
states none), the first observation of a reset from seed 0, and the keys of the numbers the info of
one random step reports (what a generated task's checker sees). ``documentation`` is the environment
class's own docstring, which says what the numbers of an observation mean, without every paragraph
that speaks of its reward: the reward is what some callers have a model write. It is null for a
class with none, and ends at a paragraph once it is long. ``--kwargs`` are the keyword
arguments the environment is made with (``rl/env_kwargs.py``), so the description is of the
environment the jobs will train on. No program of a model's is involved.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import re
import sys

import numpy as np

from pi_embodied_services.rl import ppo
from pi_embodied_services.rl.env_kwargs import EnvKwargs
from pi_embodied_services.rl.gen_task import info_numbers

#: Characters of an environment's docstring that a model is shown at most.
MAX_DOCUMENTATION = 6000
_HEADING = re.compile(r"#+\s")
_REWARD = re.compile(r"reward|\breturns?\b|\bpenal|\bcost\b", re.IGNORECASE)
_SKIPPED = re.compile(
    r"#+\s*(rewards?|version|credits?|references?|arguments?)\b", re.IGNORECASE
)


def documentation(cls: type) -> str | None:
    """The class's own docstring, by paragraphs, without what it says of rewards."""
    kept: list[str] = []
    size, skipping = 0, False
    for text in re.split(r"\n\s*\n", inspect.cleandoc(cls.__doc__ or "")):
        if _HEADING.match(text):
            skipping = bool(_SKIPPED.match(text))
        if skipping or not text.strip() or _REWARD.search(text):
            continue
        size += len(text) + 2
        if size > MAX_DOCUMENTATION:
            break
        kept.append(text.rstrip())
    return "\n\n".join(kept) or None


def describe(env_id: str, imports: list[str], kwargs: str | None = None) -> dict:
    for module in imports:
        importlib.import_module(module)
    env = EnvKwargs.read(kwargs).make(env_id)
    try:
        sp = ppo.spaces_of(env)
        obs, _ = env.reset(seed=0)
        first = np.asarray(obs, dtype=np.float64).reshape(-1).round(4).tolist()
        env.action_space.seed(0)
        _, _, _, _, info = env.step(env.action_space.sample())
        spec = env.spec
        return {
            "env": env_id,
            "observation_space": str(env.observation_space),
            "action_space": str(env.action_space),
            "obs_dim": sp["obs_dim"],
            "kind": sp["kind"],
            "act_dim": sp["act_dim"],
            "action_low": None if sp["low"] is None else sp["low"].tolist(),
            "action_high": None if sp["high"] is None else sp["high"].tolist(),
            "max_episode_steps": getattr(spec, "max_episode_steps", None),
            "reward_threshold": getattr(spec, "reward_threshold", None),
            "first_observation": first,
            "info_keys": sorted(info_numbers(info)),
            "documentation": documentation(type(env.unwrapped)),
        }
    finally:
        env.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--env", required=True)
    ap.add_argument("--import", dest="imports", action="append", default=[])
    ap.add_argument(
        "--kwargs", help="a JSON object of the environment's keyword arguments"
    )
    args = ap.parse_args(argv)
    try:
        print(json.dumps(describe(args.env, args.imports, args.kwargs)))
    except (ValueError, ImportError, OSError) as e:
        print(f"rl.describe: {e}", file=sys.stderr)
        return 1
    except Exception as e:  # noqa: BLE001 (gymnasium's own errors for an unknown id)
        print(f"rl.describe: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
