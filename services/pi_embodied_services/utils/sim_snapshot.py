"""A simulator's state, taken and put back (``code.run``'s ``rehearse``, utils/code_exec.py).

A rehearsal runs a program in the simulator the episode itself runs in, then puts the episode
back where it was. What has to come back, of which a server names its own:

- MuJoCo's data (:func:`take_mujoco` / :func:`put_mujoco`): the whole ``MjData``, so the state
  a step integrates (time, positions, velocities, the controls, the mocap bodies, the solver's
  warm start) and what was last computed from it (the poses an observation reads). The model (geometry, the layout a reset wrote into it) is not part of it: a
  snapshot is good within the episode it was taken in.
- the plain attributes of the Python objects around it (:func:`take_attrs` / :func:`put_attrs`):
  an env's step counter, its previous observation, the target it drew. Plain is None, a bool, a
  number, a string, a numpy array or scalar, a ``numpy.random.Generator`` (its state), and
  lists, tuples and dicts of those, each put back into the object it was; anything else (the
  model, a renderer, a space) is left where it is.
- for state spread over many objects, a walk of them (:func:`take_graph` / :func:`put_graph`),
  which :func:`take_books` does for the grasp planner's and the perception's ids.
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


def take_graph(
    roots: Iterable[Any],
    packages: tuple[str, ...],
    *,
    skip: tuple[str, ...] = (),
    keep: frozenset[str] = frozenset(),
) -> list[Callable[[], None]]:
    """What puts back every object reachable from ``roots`` whose class is of ``packages``.

    For state spread over many objects: robosuite's robots, controllers and observables, the
    grasp planner and its books. From each root the walk follows attributes and containers
    into objects of those packages (not ``skip``'s: a client of another server), and holds
    every attribute it finds as the object it was, containers with the members they had. A
    foreign object (the model, a lock, a function) stays by reference and is not entered.
    ``keep`` names attributes a restore leaves as they are by then.
    """

    def within(value: Any, names: tuple[str, ...]) -> bool:
        module = type(value).__module__ or ""
        return any(module == n or module.startswith(n + ".") for n in names)

    puts: list[Callable[[], None]] = []
    seen: dict[int, Any] = {}  # holds the objects, so that no id is used twice
    todo = list(roots)
    while todo:
        value = todo.pop()
        if id(value) in seen:
            continue
        if isinstance(value, (list, dict, set, tuple)):
            seen[id(value)] = value
            todo.extend(value.values() if isinstance(value, dict) else value)
            if not isinstance(value, tuple):
                puts.append(_members(value))
        elif isinstance(value, (np.ndarray, np.random.Generator)):
            seen[id(value)] = value
            if plain(value):
                puts.append(_hold(value))
        elif (
            hasattr(value, "__dict__")
            and not isinstance(value, type)
            and within(value, packages)
            and not within(value, skip)
        ):
            seen[id(value)] = value
            had = {k: v for k, v in vars(value).items() if k not in keep}
            todo.extend(had.values())
            puts.append(_attributes(value, had, keep))
    return puts


def _members(value: list | dict | set) -> Callable[[], None]:
    """Puts a container's members back: the objects, not copies of them."""
    had = value.copy()

    def put() -> None:
        value.clear()
        value.extend(had) if isinstance(value, list) else value.update(had)

    return put


def _attributes(
    value: Any, had: dict[str, Any], keep: frozenset[str]
) -> Callable[[], None]:
    def put() -> None:
        # The dict itself: a frozen dataclass or a property setter has no say in it.
        have = vars(value)
        for name in [n for n in have if n not in had and n not in keep]:
            if plain(have[name]):
                del have[name]
        have.update(had)

    return put


def put_graph(puts: list[Callable[[], None]]) -> None:
    """Put :func:`take_graph`'s objects back."""
    for put in puts:
        put()


#: The id counter of the masks, grasps and placements, and each book's list of the ids it gave
#: (utils/detections.py): an id a rehearsal handed out must name nothing later, and is stale.
_KEEP = frozenset({"_counter", "_history"})


def take_books(facade: Any) -> list[Callable[[], None]]:
    """What the planner and perception of ``facade`` hold between calls: the ids of the current
    observation, what was selected or claimed, and which grasp the gripper is said to hold."""
    owners = [getattr(facade, n, None) for n in ("_grasp", "_perception", "_geometry")]
    return take_graph(
        [o for o in owners if o is not None],
        ("pi_embodied_services",),
        skip=("pi_embodied_services.utils.rpc",),
        keep=_KEEP,
    )


#: What a step may write in the model itself: LIBERO lights a stove's burner by its site's colour,
#: and moves a fixture by its body's pose.
MODEL_FIELDS = ("site_rgba", "geom_rgba", "body_pos", "body_quat")


def take_model(model: Any) -> dict[str, np.ndarray]:
    """The model's arrays a step may write (:data:`MODEL_FIELDS`)."""
    return {name: np.array(getattr(model, name)) for name in MODEL_FIELDS}


def put_model(model: Any, saved: dict[str, np.ndarray]) -> None:
    """Put :func:`take_model`'s arrays back; before :func:`put_mujoco`, which computes from them."""
    for name, kept in saved.items():
        getattr(model, name)[...] = kept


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
