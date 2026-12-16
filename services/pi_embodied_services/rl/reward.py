"""A reward program (``act/reward``): Python text that defines ``reward(obs, action, next_obs, info)``.

The program is checked before it runs: it must parse, define that function with exactly those four
parameters, and import nothing but ``math`` and ``numpy``. The check is a statement of what a reward
program is, not a sandbox: the text runs in the training process with that process's rights, so it
is run for the operator who handed it over, never for a model.

``RewardEnv`` puts the program in place of an environment's reward. The environment's own reward
stays in ``info["task_reward"]``, which is what a trained policy is scored by.
"""

from __future__ import annotations

import ast
import hashlib
import math

import numpy as np

#: The parameters a reward program's ``reward`` function takes, in order.
SIGNATURE = ("obs", "action", "next_obs", "info")
#: The modules a reward program may import.
IMPORTS = ("math", "numpy")


class RewardError(ValueError):
    """A reward program that cannot be used, or a value it returned that is not a reward."""


def reward_sha256(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def check_reward(source: str) -> None:
    """Raise RewardError unless ``source`` is a reward program."""
    check_function(source, "reward", SIGNATURE, "reward program")


def check_function(
    source: str, name: str, signature: tuple[str, ...], what: str
) -> None:
    """Raise RewardError unless ``source`` parses, imports math and numpy only, and defines ``name`` once at
    its top level with exactly ``signature`` (no defaults, no ``*args``). ``what`` names it in the refusal."""
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        raise RewardError(
            f"the {what} does not parse: line {e.lineno}: {e.msg}"
        ) from None
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [(node.module or "").split(".")[0]] if node.level == 0 else [""]
        else:
            continue
        for module in names:
            if module not in IMPORTS:
                raise RewardError(
                    f"the {what} imports {module or 'a relative module'!r} (line {node.lineno}): "
                    f"it may import {' and '.join(IMPORTS)} only"
                )
    found = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(found) != 1:
        raise RewardError(
            f"the {what} defines `{name}` {len(found)} times at its top level: once is required"
        )
    a = found[0].args
    plain = not (a.vararg or a.kwarg or a.defaults or a.kwonlyargs or a.posonlyargs)
    if not plain or tuple(p.arg for p in a.args) != signature:
        raise RewardError(f"`{name}` must take exactly ({', '.join(signature)})")


def load_reward(source: str):
    """The ``reward`` function of a checked reward program."""
    check_reward(source)
    scope: dict = {"__name__": "reward_program"}
    exec(compile(source, "<reward program>", "exec"), scope)  # noqa: S102 (see the module's note)
    return scope["reward"]


def as_reward(value) -> float:
    """A reward function's return value as a float; RewardError when it is not one finite number."""
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        if not (
            isinstance(value, np.ndarray)
            and value.shape == ()
            and value.dtype.kind in "if"
        ):
            raise RewardError(f"`reward` returned {type(value).__name__}, not a number")
    value = float(value)
    if not math.isfinite(value):
        raise RewardError(f"`reward` returned {value}")
    return value


class RewardEnv:
    """An environment whose reward is a reward program's; its own reward is ``info["task_reward"]``."""

    def __init__(self, env, fn):
        self.env = env
        self.fn = fn
        self.observation_space = env.observation_space
        self.action_space = env.action_space
        self._obs = None

    def reset(self, **kwargs):
        self._obs, info = self.env.reset(**kwargs)
        return self._obs, info

    def step(self, action):
        obs, task_reward, terminated, truncated, info = self.env.step(action)
        info = {**info, "task_reward": float(task_reward)}
        value = as_reward(self.fn(self._obs, action, obs, info))
        self._obs = obs
        return obs, value, terminated, truncated, info

    def close(self):
        self.env.close()
