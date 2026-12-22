"""A simulator's state, taken and put back (``code.run``'s ``rehearse``, utils/code_exec.py).

A rehearsal runs a program in the simulator the episode itself runs in, then puts the episode
back where it was. What has to come back is three things, and a server names its own:

- MuJoCo's data (:func:`take_mujoco` / :func:`put_mujoco`): the whole ``MjData``, so the state
  a step integrates (time, positions, velocities, the controls, the mocap bodies, the solver's
  warm start) and what was last computed from it (the poses an observation reads). The model (geometry, the layout a reset wrote into it) is not part of it: a
  snapshot is good within the episode it was taken in.
- the plain attributes of the Python objects around it (:func:`take_attrs` / :func:`put_attrs`):
  an env's step counter, its previous observation, the target it drew. Plain is None, a bool, a
  number, a string, a numpy array or scalar, a ``numpy.random.Generator`` (its state), and
  lists, tuples and dicts of those, each put back into the object it was; anything else (the
  model, a renderer, a space) is left where it is.
- the process's global random streams (:func:`take_random` / :func:`put_random`).

Nothing here proves that a server named everything a step reads: its test does, by stepping the
same actions before and after a restore and comparing what comes out (tests/test_sim_snapshot.py
for the functions, the server's own test for the server).
"""

from __future__ import annotations

import copy
import random
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np

#: How deep a container of plain values may nest.
MAX_DEPTH = 6


def plain(value: Any, depth: int = 0) -> bool:
    """Whether ``value`` is data a snapshot copies (see the module docstring)."""
    if value is None or isinstance(value, (bool, int, float, str, bytes, np.generic)):
        return True
    if isinstance(value, np.ndarray):
        return value.dtype != object
    if isinstance(value, np.random.Generator):
        return True
    if depth >= MAX_DEPTH:
        return False
    if isinstance(value, (list, tuple)):
        return all(plain(v, depth + 1) for v in value)
    if isinstance(value, dict):
        return all(
            isinstance(k, (str, int)) and plain(v, depth + 1) for k, v in value.items()
        )
    return False


def _hold(value: Any) -> Callable[[], Any]:
    """What puts plain ``value`` back: into the object it is, which it returns.

    Never a fresh copy: an attribute may be a view of another array (Metaworld keeps two body
    positions as live views of MuJoCo's ``xpos``) or be held by someone else (a generator)."""
    if isinstance(value, np.ndarray):
        kept = value.copy()

        def array() -> np.ndarray:
            if value.flags.writeable:
                value[...] = kept
            return value

        return array
    if isinstance(value, np.random.Generator):
        state = copy.deepcopy(value.bit_generator.state)

        def generator() -> np.random.Generator:
            value.bit_generator.state = copy.deepcopy(state)
            return value

        return generator
    if isinstance(value, dict):
        parts = {k: _hold(v) for k, v in value.items()}

        def mapping() -> dict:
            now = {k: put() for k, put in parts.items()}
            value.clear()
            value.update(now)
            return value

        return mapping
    if isinstance(value, (list, tuple)):
        items = [_hold(v) for v in value]

        def sequence() -> list | tuple:
            now = [put() for put in items]
            if isinstance(value, list):
                value[:] = now
            return value

        return sequence
    return lambda: value


def take_attrs(obj: Any, names: Iterable[str] | None = None) -> dict[str, Any]:
    """``obj``'s plain attributes as they are, or those among ``names``."""
    have = vars(obj)
    return {
        name: _hold(have[name])
        for name in (have if names is None else names)
        if name in have and plain(have[name])
    }


def put_attrs(
    obj: Any, saved: dict[str, Any], names: Iterable[str] | None = None
) -> None:
    """Put :func:`take_attrs`'s attributes back (with the same ``names``); a plain attribute
    made since is removed."""
    have = vars(obj)
    for name in list(have if names is None else names):
        if name in have and name not in saved and plain(have[name]):
            delattr(obj, name)
    for name, put in saved.items():
        setattr(obj, name, put())


def take_mujoco(model: Any, data: Any) -> Any:
    """A copy of ``data``: the state and everything computed from it."""
    del model
    return copy.copy(data)


def put_mujoco(model: Any, data: Any, saved: Any) -> None:
    """Put :func:`take_mujoco`'s data back into ``data`` (the object the env holds).

    The Python bindings have no ``mj_copyData``, so: the integration state, a forward pass (it
    sizes the contacts and constraints for that state), then every array of the same shape as it
    was. The last matters because after ``mj_step`` the poses are those of the substep before the
    state, which a forward pass moves on.
    """
    import mujoco

    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(model, spec), dtype=np.float64)
    mujoco.mj_getState(model, saved, state, spec)
    mujoco.mj_setState(model, data, state, spec)
    mujoco.mj_forward(model, data)
    for name in dir(saved):
        if name.startswith("_"):
            continue
        was = getattr(saved, name)
        if not isinstance(was, np.ndarray):
            continue
        now = getattr(data, name)
        if now.shape == was.shape and now.flags.writeable:
            now[...] = was


def take_random() -> tuple:
    """The global ``random`` and ``numpy.random`` streams."""
    return random.getstate(), np.random.get_state()


def put_random(saved: tuple) -> None:
    random.setstate(saved[0])
    np.random.set_state(saved[1])
