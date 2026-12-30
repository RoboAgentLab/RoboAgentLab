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

``--source`` adds ``source``: the environment class's own code (not its bases'), so a reward can name the
state it is written from, with the environment's reward cut out (:func:`source`).
"""

from __future__ import annotations

import argparse
import ast
import importlib
import inspect
import json
import re
import sys
import textwrap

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


#: Characters of an environment's code that a model is shown at most.
MAX_SOURCE = 24_000
_NAMED = re.compile(r"reward|\brew\b|_rew\b|\brew_", re.IGNORECASE)


class _Cut(ast.NodeTransformer):
    """Takes a class's reward out: see :func:`source`."""

    def __init__(self, names: set[str]):
        self.names = names

    def _about(self, node) -> bool:
        for n in ast.walk(node):
            name = (
                getattr(n, "id", None)
                or getattr(n, "attr", None)
                or getattr(n, "arg", None)
            )
            if isinstance(name, str) and (name in self.names or _NAMED.search(name)):
                return True
            if (
                isinstance(n, ast.Constant)
                and isinstance(n.value, str)
                and _NAMED.search(n.value)
            ):
                return True
        return False

    def visit(self, node):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if _NAMED.search(node.name) or node.name in ("render", "close"):
                return None
            if (
                not isinstance(node, ast.ClassDef)
                and node.name != "step"
                and self._about(node.args)
            ):
                # An argument that sets the reward: the signature goes on without it.
                node.args = _without(node.args, self._about)
            node.decorator_list = [d for d in node.decorator_list if not self._about(d)]
            node.body = self._body(node.body)
            return node
        if isinstance(node, ast.Return):
            v = node.value
            if isinstance(v, ast.Tuple) and len(v.elts) == 5:
                v.elts[1] = ast.Constant(...)
                if self._about(v.elts[4]):
                    v.elts[4] = ast.Constant(...)
            return None if v is not None and self._about(v) else node
        if isinstance(node, (ast.If, ast.For, ast.While, ast.With, ast.Try)):
            head = [getattr(node, k, None) for k in ("test", "iter", "target")]
            if any(h is not None and self._about(h) for h in head):
                return None
            for field in ("body", "orelse", "finalbody"):
                if getattr(node, field, None):
                    setattr(node, field, self._body(getattr(node, field)))
            for h in getattr(node, "handlers", []):
                h.body = self._body(h.body)
            return node
        if isinstance(node, ast.stmt):
            return None if self._about(node) else node
        return node

    def _body(self, body):
        # A string on its own is a docstring or a comment: the documentation is given apart, without its reward.
        kept = [
            n
            for n in body
            if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))
        ]
        return [n for n in map(self.visit, kept) if n is not None] or [ast.Pass()]


#: Names an expression may use that are nobody's reward.
_PLAIN = ("self", "float", "int", "bool", "np", "math", "abs", "sum", "min", "max")


def _own(n) -> bool:
    return (
        isinstance(n, ast.Attribute)
        and isinstance(n.value, ast.Name)
        and n.value.id == "self"
    )


def _without(args: ast.arguments, about) -> ast.arguments:
    plain = args.posonlyargs + args.args
    defaults = [None] * (len(plain) - len(args.defaults)) + list(args.defaults)
    kept = [(a, d) for a, d in zip(plain, defaults) if not about(a)]
    named = [(a, d) for a, d in zip(args.kwonlyargs, args.kw_defaults) if not about(a)]
    return ast.arguments(
        posonlyargs=[], args=[a for a, _ in kept], vararg=args.vararg, kwarg=args.kwarg,
        defaults=[d for _, d in kept if d is not None],
        kwonlyargs=[a for a, _ in named], kw_defaults=[d for _, d in named],
    )  # fmt: skip


def source(cls: type) -> str:
    """The code of ``cls`` without its reward, for a proposer that writes one; ValueError when it cannot be cut.

    The reward is the second value ``step`` returns. Cut are: that value, every statement that assigns
    or reads a name it is made of, every function and statement that names a reward, all comments and
    docstrings, and ``render`` and ``close``, which say nothing of the state. A quantity only the reward
    reads stays when it is assigned under a name of its own (``distance = ...``): it is state, and the
    works that show code show it too. A class whose ``step`` does not return the five values itself (it
    calls its base's) is refused, since what its reward is made of cannot be told from its code."""
    try:
        text = textwrap.dedent(inspect.getsource(cls))
        tree = ast.parse(text)
    except (OSError, TypeError, SyntaxError) as e:
        raise ValueError(
            f"--source: the code of {cls.__name__} cannot be read: {e}"
        ) from None
    steps = [
        n
        for n in tree.body[0].body
        if isinstance(n, ast.FunctionDef) and n.name == "step"
    ]
    returns = [
        n.value
        for f in steps
        for n in ast.walk(f)
        if isinstance(n, ast.Return) and n.value is not None
    ]
    if not returns or not all(
        isinstance(v, ast.Tuple) and len(v.elts) == 5 for v in returns
    ):
        raise ValueError(
            f"--source: {cls.__name__}'s own step does not return the five values, so its reward cannot be cut out"
        )
    names: set[str] = set()
    paid = [v.elts[1] for v in returns]
    for part in paid:
        for n in ast.walk(part):
            if isinstance(n, ast.Name) and n.id not in _PLAIN:
                names.add(n.id)
    # An attribute in it is the reward's own only when nothing else reads it (an info may repeat it): the
    # others are the state it is made of.
    aside = {
        id(n)
        for v in returns
        for part in (v.elts[1], v.elts[4])
        for n in ast.walk(part)
    }
    read = {
        n.attr
        for n in ast.walk(tree)
        if isinstance(n, ast.Attribute)
        and isinstance(n.ctx, ast.Load)
        and id(n) not in aside
    }
    for part in paid:
        names |= {n.attr for n in ast.walk(part) if _own(n) and n.attr not in read}
    # What else the step gives back is state (an env that pays its own terminated flag): it is no reward's name,
    # unless the reward is that name itself (an info that repeats it).
    whole = {v.elts[1].id for v in returns if isinstance(v.elts[1], ast.Name)}
    for v in returns:
        for part in (v.elts[0], *v.elts[2:]):
            names -= {n.id for n in ast.walk(part) if isinstance(n, ast.Name)} - whole
    out = ast.unparse(_Cut(names).visit(tree.body[0]))
    if _NAMED.search(out):
        raise ValueError(
            f"--source: {cls.__name__}'s reward could not be cut out of its code"
        )
    if len(out) > MAX_SOURCE:
        out = out[:MAX_SOURCE].rsplit("\n", 1)[0] + "\n# (the rest is left out)"
    return out


def describe(
    env_id: str,
    imports: list[str],
    kwargs: str | None = None,
    with_source: bool = False,
) -> dict:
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
            **({"source": source(type(env.unwrapped))} if with_source else {}),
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
    ap.add_argument(
        "--source",
        action="store_true",
        help="also the environment's code, its reward cut out",
    )
    args = ap.parse_args(argv)
    try:
        print(json.dumps(describe(args.env, args.imports, args.kwargs, args.source)))
    except (ValueError, ImportError, OSError) as e:
        print(f"rl.describe: {e}", file=sys.stderr)
        return 1
    except Exception as e:  # noqa: BLE001 (gymnasium's own errors for an unknown id)
        print(f"rl.describe: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
