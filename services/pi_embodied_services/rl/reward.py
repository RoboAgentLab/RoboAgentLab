"""A reward program (``act/reward``): Python text that defines ``reward(obs, action, next_obs, info)``.

The program is checked before it runs: it must parse, define that function with exactly those four
parameters, and import nothing but ``math`` and ``numpy``. The check is a statement of what a reward
program is, not a sandbox: the text runs in the training process with that process's rights, so it
is run for the operator who handed it over, never for a model.

``RewardEnv`` puts the program in place of an environment's reward. The environment's own reward
stays in ``info["task_reward"]``, which is what a trained policy is scored by.

``reward`` returns one finite number, or that number and its terms: ``(total, {"name": number, ...})``.
The total is trained on; the terms are only recorded (``info["reward_terms"]``, and from there the
curve's ``terms``), so a prompt can say what each of them came to (``infra/reward_loop``). A term that
a step leaves out counts as 0 there. Nothing checks that the terms add up to the total.
"""

from __future__ import annotations

import ast
import hashlib
import math
import re

import numpy as np

from pi_embodied_services.utils.tool_check import imported

#: The parameters a reward program's ``reward`` function takes, in order.
SIGNATURE = ("obs", "action", "next_obs", "info")
#: The modules a reward program may import.
IMPORTS = ("math", "numpy")
#: How many terms a reward may name, and what a term's name is: a prompt shows both.
MAX_TERMS = 16
TERM_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,47}")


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
    for dotted, line in imported(tree):
        module = dotted.split(".")[0]
        if module not in IMPORTS:
            raise RewardError(
                f"the {what} imports {module or 'a relative module'!r} (line {line}): "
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


def split_reward(value) -> tuple[float, dict[str, float] | None]:
    """A reward function's return value as ``(total, terms)``: ``terms`` is None for a plain number.
    RewardError when it is neither one finite number nor such a number with a dict of named ones."""
    if not isinstance(value, tuple):
        return as_reward(value), None
    if len(value) != 2 or not isinstance(value[1], dict):
        raise RewardError(
            "`reward` returned a tuple that is not (number, {term name: number})"
        )
    total, given = as_reward(value[0]), value[1]
    if len(given) > MAX_TERMS:
        raise RewardError(
            f"`reward` returned {len(given)} terms: at most {MAX_TERMS} are taken"
        )
    terms = {}
    for name, v in given.items():
        if not isinstance(name, str) or not TERM_NAME.fullmatch(name):
            raise RewardError(
                "`reward` returned a term whose name is not an identifier of at most 48 characters"
            )
        try:
            terms[name] = as_reward(v)
        except RewardError as e:
            raise RewardError(f"term {name}: {e}") from None
    return total, terms


class RewardEnv:
    """An environment whose reward is a reward program's; its own reward is ``info["task_reward"]``,
    and the terms a program returned with its number are ``info["reward_terms"]``."""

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
        value, terms = split_reward(self.fn(self._obs, action, obs, info))
        if terms is not None:
            info["reward_terms"] = terms
        self._obs = obs
        return obs, value, terminated, truncated, info

    def close(self):
        self.env.close()
