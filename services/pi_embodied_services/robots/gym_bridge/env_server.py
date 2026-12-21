# Copyright 2026 The pi-embodied Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The gym bridge: one Gymnasium (or classic gym) environment behind the env contract.

A repository's own scene (MuJoCo, PyBullet, SAPIEN, Isaac Gym, ...) runs in that repository's own
Python, which also has this services tree on its path; the server imports the environment there and
serves it over the services' RPC::

    python -m pi_embodied_services.robots.gym_bridge.env_server --env Pusher-v5 --seed 0
    python -m pi_embodied_services.robots.gym_bridge.env_server --env FetchReach-v4 --import gymnasium_robotics
    python -m pi_embodied_services.robots.gym_bridge.env_server --env my_pkg.envs:make_env --kwargs '{"level": 2}'

``--env`` is a registered id (``--import`` names the modules that register it; ``module:EnvId-vN``
imports the module first, as ``gymnasium.make`` does) or ``module:callable``, which is called with
``--kwargs`` and returns the environment.

The planner drives the environment's native action space (Box, Discrete, MultiDiscrete or
MultiBinary): ``env.step`` takes one action and ``env.chunk_step`` several. An action of the wrong
size, a non-finite number, a value outside the space or a non-integer of an integer space is refused
before anything steps; nothing is clipped beyond float noise. Both stop once the episode ended (the
environment's ``terminated`` / ``truncated``, or the bridge's ``--max-steps``) and refuse a step after it.

Success is the environment's own signal and latches for the episode (``--success``):

- ``auto`` (default): the info key ``success`` or ``is_success`` when the environment reports one,
  else the episode's return reaching the registered ``reward_threshold``, else no success signal;
- ``info:<key>``: the info key; ``reward>=<x>``: one step's reward; ``return>=<x>``: the episode's
  return; ``terminated``: the environment terminated the episode; ``none``: never.

A return (``return>=<x>``, and ``auto``'s registered threshold) is an episode's total reward: it is
judged when the episode ends, never on the running sum (an environment with negative rewards would
pass its threshold on the first step).

The agent's claim never decides it (``env.verdict``). An observation is split into numbers (the
``state``, large arrays summarised) and images: the ``render`` camera when the environment renders
``rgb_array`` frames, and every ``uint8 [H, W, 3|4]`` array of a dict observation under its key.

``--limits FILE`` holds every action of ``env.step`` and ``env.chunk_step`` to the shared declarative filter
(:mod:`pi_embodied_services.components.limits`) after the space's own check and before anything steps: a Box
action's ``action_low`` / ``action_high`` and ``action_max_delta``, its largest change from the episode's previous
action. With ``--limits-mode refuse`` (the default) the rule above stands, an action outside the limits is refused
and nothing steps; ``clamp`` steps it clamped to them, and the observation the call returns names each clamped
action that stepped as it ran, with the filter's reason (``limits_applied``). ``env.describe`` serves the bounds
under ``limits``, and each observation counts what the filter did in the episode (``limits``: ``mode``,
``clamped``, ``refused``).

An environment may say which registry modules an episode of it runs (``declared_modules`` on the environment:
the Isaac Lab backend's ``env/isaac-lab``, a drone adapter's ``exec/drone``) and how its steps relate to time
(``timing``, a mapping). ``env.get_env_meta`` passes both on as ``modules`` and ``timing``; pi checks the modules
against its registry before the episode starts.

``--backend isaaclab`` serves one environment of an Isaac Lab task instead (``--env Isaac-Reach-Franka``; the Kit
app starts first, ``--kwargs`` set fields of the task's config, the termination terms are the info): see
:mod:`.isaaclab_backend`.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import re
import sys
import traceback
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from pi_embodied_services.components.env_facade_base import BaseEnvFacade
from pi_embodied_services.components.limits import ACTION_KEYS, Limits, load_limits
from pi_embodied_services.components.limits import MODES as LIMIT_MODES
from pi_embodied_services.robots.gym_bridge import isaaclab_backend
from pi_embodied_services.utils.code_exec import CodeRunMixin
from pi_embodied_services.utils.gpu import add_cuda_argument, pin_egl, pin_isaac
from pi_embodied_services.utils.logging import get_logger
from pi_embodied_services.utils.rpc.main_thread_serve import MainThreadServeMixin

logger = get_logger("gym_bridge")

#: The embodiment kinds ``--embodiment`` may declare (the manifest's variants, components/manifest.py).
EMBODIMENTS = (
    "arm",
    "dual_arm",
    "mobile_manipulator",
    "mobile_base",
    "humanoid",
    "quadruped",
    "drone",
    "multi_robot",
)
#: The info keys ``--success auto`` reads, in this order.
AUTO_KEYS = ("success", "is_success")
#: At most this many actions per ``env.chunk_step``.
MAX_CHUNK = 200
#: What serves the environment: gymnasium (or classic gym), or Isaac Lab (isaaclab_backend.py).
BACKENDS = ("gym", "isaaclab")
#: An array of at most this many numbers is given whole; a larger one as shape, min, max and mean.
STATE_FULL = 64
#: Info entries: at most this many keys, and arrays of at most this many numbers whole.
INFO_KEYS, INFO_FULL = 32, 16
#: Floats a Box action may lie outside its bounds (float noise; it is clipped to them).
BOUND_TOL = 1e-6
#: A code run keeps at most this many video frames (halved when full).
CODE_MAX_FRAMES = 300
#: A module an environment declares: a registry id, with an implementation after a colon when it names one.
MODULE_REF = re.compile(r"^[a-z]+/[a-z0-9_-]+(:[\w.-]+)?$")
#: A registered id with a version (``gymnasium.make``'s ``module:EnvId-vN`` form names one after a colon).
ENV_ID = re.compile(r"^(?:[\w.-]+/)?[\w.-]+-v\d+$")


# ---- the environment ----


def gym_module() -> Any:
    """gymnasium, else classic gym, else None."""
    for name in ("gymnasium", "gym"):
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    return None


def gym_version() -> str | None:
    """The gym package the process loaded (``gymnasium 1.1.1``), or None."""
    for name in ("gymnasium", "gym"):
        mod = sys.modules.get(name)
        if mod is not None:
            return f"{name} {getattr(mod, '__version__', '?')}"
    return None


def make_env(
    spec: str, kwargs: Mapping[str, Any], imports: Sequence[str], render: bool
) -> Any:
    """The environment ``spec`` names (see the module doc). ``render`` asks a registered id for
    ``rgb_array`` frames; a callable gets ``kwargs`` only (name ``render_mode`` there)."""
    for name in imports:
        importlib.import_module(name)
    if ":" in spec:
        module, _, rest = spec.partition(":")
        if not module or not rest:
            raise ValueError(f"--env {spec!r}: module:callable or module:EnvId-vN")
        if ENV_ID.match(rest):
            importlib.import_module(module)
            spec = rest
        else:
            target: Any = importlib.import_module(module)
            for part in rest.split("."):
                target = getattr(target, part)
            if not callable(target):
                raise ValueError(f"--env {spec!r}: {rest} is not callable")
            return target(**kwargs)
    gym = gym_module()
    if gym is None:
        raise RuntimeError(
            f"--env {spec!r} is a registered id, but neither gymnasium nor gym is installed here: "
            "install one, or name module:callable"
        )
    if render and "render_mode" not in kwargs:
        try:
            return gym.make(spec, render_mode="rgb_array", **kwargs)
        except TypeError:
            # Classic gym before 0.26 takes no render_mode (its render(mode=...) is asked per frame).
            pass
    return gym.make(spec, **kwargs)


def reset_env(env: Any, seed: int) -> tuple[Any, dict]:
    """``reset`` under either API: ``(obs, info)`` from ``reset(seed=)``, or classic gym's ``seed()``
    then ``reset()`` returning the observation alone."""
    try:
        out = env.reset(seed=seed)
    except TypeError:
        if hasattr(env, "seed"):
            env.seed(seed)
        out = env.reset()
    if isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], Mapping):
        return out[0], dict(out[1])
    return out, {}


def step_env(env: Any, action: Any) -> tuple[Any, Any, bool, bool, dict]:
    """``step`` under either API: classic gym's ``(obs, reward, done, info)`` becomes terminated
    or truncated by its ``TimeLimit.truncated`` info key."""
    out = env.step(action)
    if len(out) == 5:
        obs, reward, terminated, truncated, info = out
        return obs, reward, as_bool(terminated), as_bool(truncated), dict(info or {})
    if len(out) == 4:
        obs, reward, done, info = out
        info = dict(info or {})
        truncated = as_bool(info.get("TimeLimit.truncated", False))
        return obs, reward, as_bool(done) and not truncated, truncated, info
    raise ValueError(
        f"env.step returned {len(out)} values; a gym environment returns 4 or 5"
    )


def render_frame(env: Any) -> np.ndarray | None:
    """One ``rgb_array`` frame, or None: gymnasium (and gym >= 0.26) render in the mode they were
    made with; classic gym is asked for ``rgb_array`` (never its default, a window)."""
    mode = getattr(env, "render_mode", "missing")
    if mode == "missing":
        frame = env.render(mode="rgb_array")
    elif mode == "rgb_array":
        frame = env.render()
    else:
        return None
    frame = numpy_of(frame)
    return rgb(frame) if is_image(frame) else None


def default_instruction(env: Any, spec: str) -> str:
    """The environment's own task text (``instruction``, ``task_description`` or
    ``language_instruction``), else one naming the environment."""
    base = getattr(env, "unwrapped", env)
    for attr in ("instruction", "task_description", "language_instruction"):
        value = getattr(base, attr, None)
        if callable(value):
            try:
                value = value()
            except Exception:  # noqa: BLE001 - an accessor that fails names no task
                value = None
        if isinstance(value, str) and value.strip():
            return value.strip()
    return f"Reach the success condition of the {spec} environment."


def declared_modules(env: Any) -> list[str]:
    """The registry modules the environment says an episode of it runs (its ``declared_modules``; none without
    one), each once, in its order. ValueError for anything but a list of module references: what the run's record
    will say is not guessed from a malformed declaration."""
    given = getattr(getattr(env, "unwrapped", env), "declared_modules", None)
    if given is None:
        return []
    if isinstance(given, str) or not isinstance(given, Sequence):
        raise ValueError(
            f"the environment's declared_modules is a list of module ids, not {given!r}"
        )
    for ref in given:
        if not isinstance(ref, str) or not MODULE_REF.match(ref):
            raise ValueError(
                f"the environment declares the module {ref!r}, which is not <class>/<name> or <class>/<name>:<implementation>"
            )
    return list(dict.fromkeys(given))


def declared_timing(env: Any) -> dict | None:
    """How the environment says its steps relate to time (its ``timing``, a mapping of plain values), or None."""
    given = getattr(getattr(env, "unwrapped", env), "timing", None)
    return json.loads(json.dumps(dict(given))) if isinstance(given, Mapping) else None


def policy_task(env: Any, instruction: str) -> str:
    """The task a learned policy gets (``env.get_env_meta``'s ``policy_task``), as lerobot-eval reads one:
    ``--instruction`` when given, else the environment's ``task_description``, else its ``task``, else
    none. Never the text naming the environment that the planner gets."""
    if instruction.strip():
        return instruction.strip()
    base = getattr(env, "unwrapped", env)
    for attr in ("task_description", "task"):
        value = getattr(base, attr, None)
        if callable(value):
            try:
                value = value()
            except Exception:  # noqa: BLE001 - an accessor that fails names no task
                value = None
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


# ---- values ----


def numpy_of(value: Any) -> Any:
    """A torch tensor as a numpy array (Isaac Gym and Isaac Lab observations); anything else as is."""
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
        return value.detach().cpu().numpy()
    return value


def as_bool(value: Any) -> bool:
    """A flag the environment returned (a bool, a number or a one-element array or tensor)."""
    a = np.asarray(numpy_of(value))
    if a.size != 1:
        raise ValueError(f"expected one flag, got an array of shape {list(a.shape)}")
    return bool(a.reshape(-1)[0])


def as_float(value: Any) -> float | None:
    """A reward as a float: None when it is not finite or not one number (a vector reward)."""
    try:
        a = np.asarray(numpy_of(value), dtype=np.float64)
    except (TypeError, ValueError):
        return None
    return finite(float(a.reshape(-1)[0])) if a.size == 1 else None


def finite(x: Any) -> float | None:
    """A JSON-safe float: None for NaN or an infinity (JSON has neither)."""
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def truthy(value: Any) -> bool:
    """A success flag of the info: true when every element is above zero (a bool, a 0/1 float)."""
    try:
        a = np.asarray(numpy_of(value), dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return bool(value)
    return bool(a.size) and bool(np.all(a > 0))


def is_image(a: Any) -> bool:
    """An RGB(A) frame: ``uint8 [H, W, 3|4]``."""
    return (
        isinstance(a, np.ndarray)
        and a.dtype == np.uint8
        and a.ndim == 3
        and a.shape[2] in (3, 4)
        and a.shape[0] >= 8
        and a.shape[1] >= 8
    )


def rgb(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a[..., :3])


def _listed(a: np.ndarray) -> Any:
    if a.dtype.kind == "b":
        return a.tolist()
    if a.ndim == 0:
        return finite(a.item()) if a.dtype.kind == "f" else int(a.item())
    return [_listed(x) for x in a]


def summarize(value: Any, full: int = STATE_FULL, depth: int = 0) -> Any:
    """A JSON-safe view of an observation part: numbers and small arrays whole (non-finite
    floats as None), a larger array as ``{shape, dtype, min, max, mean}``, a mapping by key."""
    value = numpy_of(value)
    if isinstance(value, Mapping):
        if depth >= 3:
            return "<nested>"
        return {str(k): summarize(v, full, depth + 1) for k, v in value.items()}
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return finite(value)
    if isinstance(value, str):
        return value[:200]
    if isinstance(value, (list, tuple)):
        try:
            value = np.asarray(value)
        except (TypeError, ValueError):
            return repr(value)[:200]
    if isinstance(value, np.ndarray) and value.dtype.kind in "biuf":
        if value.size <= full:
            return _listed(
                value.astype(np.float64) if value.dtype.kind == "f" else value
            )
        flat = value.astype(np.float64).reshape(-1)
        ok = flat[np.isfinite(flat)]
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "min": finite(ok.min()) if ok.size else None,
            "max": finite(ok.max()) if ok.size else None,
            "mean": finite(ok.mean()) if ok.size else None,
        }
    if value is None:
        return None
    return repr(value)[:200]


def split_observation(obs: Any) -> tuple[dict, dict]:
    """``(state, images)``: a dict observation by key, any other as ``obs``; RGB(A) frames are
    images, everything else numbers."""
    state: dict = {}
    images: dict = {}
    items = obs.items() if isinstance(obs, Mapping) else [("obs", obs)]
    for key, value in items:
        value = numpy_of(value)
        if is_image(value):
            images[str(key)] = rgb(value)
        else:
            state[str(key)] = summarize(value)
    return state, images


def raw_observation(obs: Any) -> dict:
    """The observation whole, for a policy (``env.observation``): a dict observation by key (nested
    dicts kept, a tuple of parts by index), any other as ``obs``; arrays unsummarised, images as the
    environment made them."""

    def whole(value: Any) -> Any:
        value = numpy_of(value)
        if isinstance(value, Mapping):
            return {str(k): whole(v) for k, v in value.items()}
        if isinstance(value, tuple):
            return {str(i): whole(v) for i, v in enumerate(value)}
        return np.asarray(value)

    if isinstance(obs, Mapping):
        return {str(k): whole(v) for k, v in obs.items()}
    return {"obs": whole(obs)}


def info_view(info: Mapping[str, Any]) -> dict:
    """The info as the planner sees it: at most INFO_KEYS entries, small arrays whole, no
    ``_``-prefixed masks."""
    out: dict = {}
    for key, value in info.items():
        if len(out) >= INFO_KEYS:
            break
        if str(key).startswith("_"):
            continue
        out[str(key)] = summarize(value, INFO_FULL, 1)
    return out


# ---- actions ----


def space_info(space: Any) -> dict:
    """The action space as the planner and the checks see it, by its class name (gymnasium's and
    classic gym's spaces alike); any other space is refused."""
    kind = type(space).__name__
    if kind == "Box":
        shape = [int(n) for n in space.shape]
        low = np.broadcast_to(np.asarray(space.low, dtype=np.float64), shape).reshape(
            -1
        )
        high = np.broadcast_to(np.asarray(space.high, dtype=np.float64), shape).reshape(
            -1
        )
        return {
            "type": "box",
            "shape": shape,
            "size": int(np.prod(shape)) if shape else 1,
            "dtype": str(np.dtype(space.dtype)),
            "low": [finite(x) for x in low],
            "high": [finite(x) for x in high],
        }
    if kind == "Discrete":
        return {
            "type": "discrete",
            "n": int(space.n),
            "start": int(getattr(space, "start", 0)),
            "size": 1,
        }
    if kind == "MultiDiscrete":
        nvec = np.asarray(space.nvec, dtype=np.int64)
        start = np.broadcast_to(
            np.asarray(getattr(space, "start", 0), dtype=np.int64), nvec.shape
        )
        return {
            "type": "multi_discrete",
            "shape": [int(n) for n in nvec.shape],
            "size": int(nvec.size),
            "nvec": nvec.reshape(-1).tolist(),
            "start": start.reshape(-1).tolist(),
        }
    if kind == "MultiBinary":
        shape = [int(n) for n in space.shape]
        return {
            "type": "multi_binary",
            "shape": shape,
            "size": int(np.prod(shape)) if shape else 1,
        }
    raise ValueError(
        f"the gym bridge drives Box, Discrete, MultiDiscrete and MultiBinary action spaces, not {kind}"
    )


def describe_space(info: Mapping[str, Any]) -> str:
    """One line for the planner: what an action is."""
    t = info["type"]
    if t == "box":
        lo, hi = info["low"], info["high"]
        same = len(set(lo)) == 1 and len(set(hi)) == 1
        bounds = (
            f"each in [{_num(lo[0])}, {_num(hi[0])}]"
            if same
            else "bounds per element: low "
            + json.dumps(lo)
            + ", high "
            + json.dumps(hi)
        )
        return (
            f"{info['size']} numbers (Box {info['shape']}, {info['dtype']}), {bounds}"
        )
    if t == "discrete":
        lo = info["start"]
        return f"one integer from {lo} to {lo + info['n'] - 1} (Discrete {info['n']})"
    if t == "multi_discrete":
        return (
            f"{info['size']} integers, element i from start[i] to start[i] + nvec[i] - 1 "
            f"(MultiDiscrete nvec {info['nvec']}, start {info['start']})"
        )
    return f"{info['size']} integers, each 0 or 1 (MultiBinary {info['shape']})"


def _num(x: float | None) -> str:
    return "-inf/inf" if x is None else f"{x:g}"


def action_text(info: Mapping[str, Any], env: Any, limits: Limits | None = None) -> str:
    """:func:`describe_space`, then the environment's own words for its action when it has them (``action_doc``:
    an Isaac Lab task's action terms), then what --limits holds it to (:func:`limits_text`)."""
    own = getattr(env, "action_doc", None)
    text = describe_space(info)
    text = f"{text}; {own.strip()}" if isinstance(own, str) and own.strip() else text
    return f"{text}; {limits_text(limits)}" if limits is not None else text


def check_limits(limits: Limits, info: Mapping[str, Any]) -> None:
    """Refuse --limits the bridge cannot hold: it holds each element of a Box action to the ``action_*`` bounds, so
    another space, another bound (a workspace, a speed: another executor's), a list of another length than the
    action, bounds that miss the space and clamping an integer Box stop the start. No bound the file sets goes
    unchecked."""
    other = [k for k in limits.bounds if k not in ACTION_KEYS]
    if other:
        raise ValueError(
            f"--limits sets {', '.join(other)}: the gym bridge holds the environment's actions to {', '.join(ACTION_KEYS)} only"
        )
    if info["type"] != "box":
        raise ValueError(
            f"--limits holds Box actions; this environment's action is {describe_space(info)}"
        )
    n = info["size"]
    for key in ACTION_KEYS:
        v = limits.bounds.get(key)
        if isinstance(v, tuple) and len(v) != n:
            raise ValueError(
                f"--limits {key} has {len(v)} numbers; this environment's action has {n}"
            )
    # A clamped action lies inside the limits and between the previous action and the one given, so inside the
    # space too, as long as each element's limits overlap the space's bounds.
    low = np.broadcast_to(limits.bounds.get("action_low", -np.inf), (n,))
    high = np.broadcast_to(limits.bounds.get("action_high", np.inf), (n,))
    space_low = np.array([-np.inf if x is None else x for x in info["low"]])
    space_high = np.array([np.inf if x is None else x for x in info["high"]])
    apart = np.nonzero((low > space_high) | (high < space_low))[0]
    if apart.size:
        i = int(apart[0])
        raise ValueError(
            f"--limits holds action[{i}] to [{low[i]:g}, {high[i]:g}], outside the space's "
            f"[{_num(info['low'][i])}, {_num(info['high'][i])}]: no action could step"
        )
    if limits.mode == "clamp" and np.dtype(info["dtype"]).kind != "f":
        raise ValueError(
            f"--limits-mode clamp needs a Box of floats, not {info['dtype']}: a clamped action may fall between "
            "two integers (--limits-mode refuse clamps nothing)"
        )


def limits_text(limits: Limits) -> str:
    """--limits in words, for the planner: what an action is held to, and what becomes of one outside it."""
    low, high, delta = (limits.bounds.get(k) for k in ACTION_KEYS)
    lists = [v for v in (low, high, delta) if isinstance(v, tuple)]
    n = len(lists[0]) if lists else 0

    def per(v: Any, missing: str) -> str:
        """One bound per element (a number repeated), as JSON; an open side in words."""
        if v is None:
            return missing
        return json.dumps(list(v) if isinstance(v, tuple) else [float(v)] * n)

    held = []
    boxed = low is not None or high is not None
    if boxed and (isinstance(low, tuple) or isinstance(high, tuple)):
        held.append(
            f"element i to low[i]..high[i] (low {per(low, 'unbounded')}, high {per(high, 'unbounded')})"
        )
    elif boxed:
        lo = "-inf" if low is None else f"{low:g}"
        hi = "inf" if high is None else f"{high:g}"
        held.append(f"each element to [{lo}, {hi}]")
    if isinstance(delta, tuple):
        held.append(
            f"element i's change from the previous action to at most max_delta[i] (max_delta {per(delta, '')})"
        )
    elif delta is not None:
        held.append(
            f"each element's change from the previous action to at most {delta:g}"
        )
    rule = (
        "is refused and nothing steps"
        if limits.mode == "refuse"
        else "steps clamped to them"
    )
    return f"this run's limits hold {' and '.join(held)}; an action outside them {rule}"


def check_action(info: Mapping[str, Any], action: Any) -> Any:
    """``action`` as the environment takes it, or ValueError (nothing steps): the space's size,
    finite numbers, inside a Box's bounds (float noise clipped), integers of an integer space."""
    try:
        flat = np.asarray(action, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        raise ValueError(
            "an action is a flat list of numbers (Discrete: one integer)"
        ) from None
    if flat.size != info["size"]:
        raise ValueError(
            f"the action has {flat.size} numbers; this environment's takes {describe_space(info)}"
        )
    if not np.all(np.isfinite(flat)):
        raise ValueError("the action holds a number that is not finite")
    t = info["type"]
    if t == "box":
        low = np.array([-np.inf if x is None else x for x in info["low"]])
        high = np.array([np.inf if x is None else x for x in info["high"]])
        bad = np.nonzero((flat < low - BOUND_TOL) | (flat > high + BOUND_TOL))[0]
        if bad.size:
            i = int(bad[0])
            raise ValueError(
                f"action[{i}] = {flat[i]:g} is outside [{_num(info['low'][i])}, {_num(info['high'][i])}]"
            )
        return np.clip(flat, low, high).astype(info["dtype"]).reshape(info["shape"])
    ints = np.rint(flat)
    if np.any(np.abs(flat - ints) > 1e-9):
        raise ValueError(
            f"this environment's actions are integers: {describe_space(info)}"
        )
    if t == "discrete":
        k, lo = int(ints[0]), info["start"]
        if not lo <= k < lo + info["n"]:
            raise ValueError(f"action {k} is outside {lo}..{lo + info['n'] - 1}")
        return k
    if t == "multi_discrete":
        start, nvec = np.asarray(info["start"]), np.asarray(info["nvec"])
        bad = np.nonzero((ints < start) | (ints >= start + nvec))[0]
        if bad.size:
            i = int(bad[0])
            raise ValueError(
                f"action[{i}] = {int(ints[i])} is outside {start[i]}..{start[i] + nvec[i] - 1}"
            )
        return ints.astype(np.int64).reshape(info["shape"])
    if np.any((ints != 0) & (ints != 1)):
        raise ValueError("a MultiBinary action holds only 0 and 1")
    return ints.astype(np.int8).reshape(info["shape"])


# ---- success ----


def parse_success(rule: str) -> tuple[str, Any]:
    """``--success`` as ``(kind, argument)``; ValueError for anything else."""
    r = rule.strip()
    if r in ("auto", "terminated", "none"):
        return r, None
    if r.startswith("info:") and r[5:].strip():
        return "info", r[5:].strip()
    for kind in ("reward", "return"):
        if r.startswith(kind + ">="):
            try:
                x = float(r[len(kind) + 2 :])
            except ValueError:
                break
            if math.isfinite(x):
                return kind, x
    raise ValueError(
        f"--success must be auto, info:<key>, reward>=<x>, return>=<x>, terminated or none, not {rule!r}"
    )


def judge(
    rule: tuple[str, Any],
    info: Mapping[str, Any],
    reward: float | None,
    episode_return: float,
    terminated: bool,
    threshold: float | None,
    ended: bool = False,
) -> tuple[bool | None, str]:
    """One step's verdict under ``rule`` and the rule that gave it (None: no signal this step). A
    return is judged only on the step that ``ended`` the episode."""
    kind, arg = rule
    if kind == "auto":
        for key in AUTO_KEYS:
            if key in info:
                return truthy(info[key]), f"info:{key}"
        if threshold is not None:
            return (
                episode_return >= threshold if ended else None
            ), f"return>={threshold:g}"
        return None, "none"
    if kind == "info":
        return (truthy(info[arg]) if arg in info else None), f"info:{arg}"
    if kind == "reward":
        return (reward is not None and reward >= arg), f"reward>={arg:g}"
    if kind == "return":
        return (episode_return >= arg if ended else None), f"return>={arg:g}"
    if kind == "terminated":
        return terminated, "terminated"
    return False, "none"


def success_doc(
    rule: tuple[str, Any], threshold: float | None, reported: str | None
) -> str:
    """The success rule in words, for the planner. ``reported``: the info key the environment
    reported at reset (``auto`` then judges by it)."""
    kind, arg = rule
    ret = "the episode's return (its total reward) reaching {:g} when the episode ends: keep acting until it ends"
    if kind == "auto":
        if reported:
            return f"the environment's info flag `{reported}`"
        flag = "the environment's info flag `success` or `is_success`"
        if threshold is None:
            return f"{flag}, if it reports one"
        return f"{flag} when it reports one, else {ret.format(threshold)}"
    if kind == "info":
        return f"the environment's info flag `{arg}`"
    if kind == "reward":
        return f"one step's reward reaching {arg:g}"
    if kind == "return":
        return ret.format(arg)
    if kind == "terminated":
        return "the environment terminating the episode (a truncation is not success)"
    return "none (this run has no success signal: `success` stays false; finish when your best strategy is done)"


# ---- the facade ----


class GymBridgeFacade(CodeRunMixin, MainThreadServeMixin, BaseEnvFacade):
    """One environment, no batch dimension; every call runs on the main thread (a MuJoCo or
    PyBullet renderer keeps its GL context there)."""

    SERVICE_NAME = "gym-bridge-env"
    #: The primitive manifest (packages/embodied/src/primitives/manifests/<name>.json) code mode serves.
    MANIFEST = "gym_bridge"

    def __init__(
        self,
        *,
        env: str,
        seed: int = 0,
        kwargs: Mapping[str, Any] | None = None,
        imports: Sequence[str] = (),
        success: str = "auto",
        max_steps: int = 0,
        instruction: str = "",
        embodiment: str = "arm",
        render: bool = True,
        backend: str = "gym",
        limits: Limits | None = None,
        make: Callable[..., Any] | None = None,
    ):
        super().__init__()
        if backend not in BACKENDS:
            raise ValueError(f"--backend must be one of {', '.join(BACKENDS)}")
        if embodiment not in EMBODIMENTS:
            raise ValueError(f"--embodiment must be one of {', '.join(EMBODIMENTS)}")
        if max_steps < 0:
            raise ValueError(
                "--max-steps must be 0 (the environment's own limit) or more"
            )
        self._rule_text = success.strip()
        self._rule = parse_success(success)
        self._spec = env
        self._kwargs = dict(kwargs or {})
        self._imports = list(imports)
        self._seed = int(seed)
        self._max_steps = int(max_steps)
        self._embodiment = embodiment
        self._render = bool(render)
        self._backend = backend
        if make is None:
            make = isaaclab_backend.make if backend == "isaaclab" else make_env
        self._env = make(env, self._kwargs, self._imports, self._render)
        self._action = space_info(self._env.action_space)
        self._modules = declared_modules(self._env)
        self._timing = declared_timing(self._env)
        if limits is not None:
            check_limits(limits, self._action)
        # --limits: env.describe serves its bounds (components/manifest.py reads this attribute).
        self.command_limits = limits
        spec = getattr(self._env, "spec", None)
        self._threshold = (
            finite(getattr(spec, "reward_threshold", None)) if spec else None
        )
        limit = getattr(spec, "max_episode_steps", None) if spec else None
        self._env_limit = int(limit) if isinstance(limit, (int, np.integer)) else None
        # --instruction; without it the environment's own task text, read after each reset (reset).
        self._given = instruction.strip()
        self._gym = gym_version()
        self._run_start, self._run_frames, self._in_run = 0, [], False
        # The cameras and the state's keys are the first observation's.
        self.reset()

    def _register_rpc(self) -> None:
        super()._register_rpc()
        self._rpc["env.state"] = self.state
        self._rpc["env.verdict"] = self.verdict
        self._rpc["env.observation"] = self.observation
        self._readonly_methods.update(("env.verdict", "env.observation"))
        # The primitives are packages/embodied/src/primitives/manifests/<MANIFEST>.json (with pi);
        # code.api, the programs' whitelist and the startup self-check come from it.
        self._manifest_code_run(
            self.MANIFEST,
            have=self._has,
            reply=self._code_reply,
            begin=self._begin_run,
            finish=self._finish_run,
        )

    # ---- the contract ----

    def get_env_meta(self) -> dict:
        return {
            "task": self._spec,
            "env": self._spec,
            "seed": self._seed,
            "instruction": self._instruction,
            "policy_task": self._policy_task,
            "action_space": dict(self._action),
            "action_doc": action_text(self._action, self._env, self.command_limits),
            "cameras": list(self._cameras),
            "state_keys": list(self._state_keys),
            "max_steps": self._max_steps or None,
            "env_max_steps": self._env_limit,
            "success_rule": self._rule_text,
            "success_doc": success_doc(self._rule, self._threshold, self._reported),
            "reward_threshold": self._threshold,
            "embodiment": self._embodiment,
            "kwargs": dict(self._kwargs),
            "imports": list(self._imports),
            "backend": self._backend,
            "gym": self._gym,
            # What the environment declares of itself: the registry modules an episode of it runs, which pi checks
            # against its registry and records, and how its steps relate to time (None when it says nothing).
            "modules": list(self._modules),
            "timing": self._timing,
            # Which limits the server holds actions to: pi compares the file's digest with its --gym-limits.
            "limits": None
            if self.command_limits is None
            else {"mode": self.command_limits.mode, **self.command_limits.source},
        }

    def get_task_language(self) -> str:
        return self._instruction

    def reset(self, seed: int | None = None):
        """Reset to ``seed`` (default: the launch seed); the same seed gives the same start."""
        seed = self._seed if seed is None else int(seed)
        obs, info = reset_env(self._env, seed)
        # An environment may draw its task at reset (a navigation episode's target): its text is read after it.
        self._instruction = self._given or default_instruction(self._env, self._spec)
        self._policy_task = policy_task(self._env, self._given)
        self._steps, self._return, self._reward = 0, 0.0, None
        self._terminated = self._truncated = False
        self._ended: str | None = None
        # --limits, per episode: what the filter did, and the action the next one's change is measured from (the
        # episode's first has none).
        self._limit_counts = {"clamped": 0, "refused": 0}
        self._last_action: Any = None
        self._success, self._known, self._judged_by = False, False, None
        self._obs, self._info = obs, info
        # An info success key at reset says the signal exists; success itself needs a step.
        keys = {"auto": AUTO_KEYS, "info": (self._rule[1],)}.get(self._rule[0], ())
        self._reported = next((key for key in keys if key in info), None)
        if self._reported:
            self._known, self._judged_by = True, f"info:{self._reported}"
        self._renders = False
        if self._render:
            try:
                self._renders = render_frame(self._env) is not None
            except Exception as e:  # noqa: BLE001 - a scene that cannot render still steps
                logger.warning("no render camera: %s", e)
        state, images = split_observation(obs)
        self._state_keys = list(state)
        self._cameras = (["render"] if self._renders else []) + [
            k for k in images if k != "render"
        ]
        return self._packet(images=True), {
            "seed": seed,
            "instruction": self._instruction,
        }

    def step(self, action):
        """One action of the native space: ``(observation, reward, terminated, truncated, info)``."""
        self._check_live()
        held, clamped = self._limited(
            check_action(self._action, action), self._last_action
        )
        ran = self._step_held(held, clamped)
        packet = self._packet(images=True)
        if ran is not None:
            # What stepped in place of the action asked for, and why (only when --limits clamped it).
            packet["limits_applied"] = [{"index": 0, "action": ran, "reason": clamped}]
        return (
            packet,
            self._reward,
            self._terminated,
            self._truncated,
            info_view(self._info),
        )

    def chunk_step(self, actions, *, return_all_frames: bool = False):
        """Several actions, every one checked before the first steps; stops at the episode's end,
        at success or at a stop. ``(observation or one per action, rewards, terminated,
        truncated, {executed, stopped, info})``."""
        self._check_live()
        if not isinstance(actions, (list, tuple, np.ndarray)) or len(actions) == 0:
            raise ValueError("actions is a non-empty list of actions")
        if len(actions) > MAX_CHUNK:
            raise ValueError(
                f"at most {MAX_CHUNK} actions per call, not {len(actions)}"
            )
        checked = []
        # Each action's change is measured from the one before it in the chunk, as they will step.
        prev = self._last_action
        for i, a in enumerate(actions):
            try:
                prev, clamped = self._limited(check_action(self._action, a), prev)
            except ValueError as e:
                raise ValueError(f"actions[{i}]: {e}; nothing stepped") from None
            checked.append((prev, clamped))
        frames: list = []
        rewards: list = []
        applied: list = []
        stopped = None
        for i, (a, clamped) in enumerate(checked):
            if self.stop_requested():
                stopped = "cancelled"
                break
            ran = self._step_held(a, clamped)
            if ran is not None:
                applied.append({"index": i, "action": ran, "reason": clamped})
            rewards.append(self._reward)
            if return_all_frames:
                frames.append(self._packet(images=True))
            if self._ended:
                stopped = self._ended
                break
            if self._success:
                stopped = "success"
                break
        out = {"executed": len(rewards), "info": info_view(self._info)}
        if stopped:
            out["stopped"] = stopped
        reply = frames if return_all_frames else self._packet(images=True)
        if applied:
            # The clamped actions that stepped, on the call's last observation as on env.step's (one stepped, so
            # there is a frame).
            (frames[-1] if return_all_frames else reply)["limits_applied"] = applied
        return (
            reply,
            rewards,
            self._terminated,
            self._truncated,
            out,
        )

    def state(self) -> dict:
        """The observation's numbers, the reward, the return, the flags and the info; no images."""
        return self._packet(images=False)

    def observation(self) -> dict:
        """The environment's own observation, unsummarised (``raw_observation``): what a learned
        policy reads, LeRobot's loader among them."""
        return raw_observation(self._obs)

    def render_camera(self, camera_name: str = "render", depth: bool = False):
        if depth:
            raise ValueError("the gym bridge renders RGB only: no depth")
        images = self._images()
        if camera_name not in images:
            raise ValueError(
                f"no camera {camera_name!r} (have: {', '.join(images) or 'none'})"
            )
        return images[camera_name]

    def get_camera_meta(self, camera_name: str = "render") -> dict:
        frame = self.render_camera(camera_name)
        return {
            "camera": camera_name,
            "width": int(frame.shape[1]),
            "height": int(frame.shape[0]),
            "intrinsics": None,
            "extrinsics": None,
            "depth": False,
        }

    def verdict(self) -> dict:
        """The episode's success by the environment's own signal, never the agent's claim."""
        return {
            "success": self._success,
            "source": "simulator",
            "rule": self._judged_by or self._rule_text,
            "known": self._known,
            "return": finite(self._return),
        }

    def close(self) -> None:
        try:
            self._env.close()
        except Exception as e:  # noqa: BLE001 - closing a broken scene must not mask the error
            logger.warning("closing the environment: %s", e)

    # ---- internals ----

    def _check_live(self) -> None:
        if self._ended:
            raise ValueError(f"the episode is over ({self._ended}): call finish")

    def _limited(self, action: Any, prev: Any) -> tuple[Any, str | None]:
        """``action`` (the space's check passed) through --limits, its change measured from ``prev``: what steps,
        and the filter's reason when it was clamped (None when it steps as given). A refusal is counted and raises,
        so nothing of the call steps."""
        if self.command_limits is None:
            return action, None
        d = self.command_limits.check_action(action, prev)
        if d.verdict == "refused":
            self._limit_counts["refused"] += 1
            raise ValueError(f"{d.reason} (--limits)")
        return d.command, d.reason if d.verdict == "clamped" else None

    def _step_held(self, action: Any, clamped: str | None) -> list | None:
        """Step an action the filter passed; the next action's change is measured from it. A clamped one
        (``clamped``: why) counts once it stepped, so the counts say what ran, and comes back flat as it stepped."""
        # Copied before it steps: an environment may change the array it was given in place, and the next change
        # is measured from what was sent.
        sent = None if self.command_limits is None else np.array(action, np.float64)
        self._apply(action)
        if sent is None:
            return None
        self._last_action = sent
        if clamped is None:
            return None
        self._limit_counts["clamped"] += 1
        return sent.reshape(-1).tolist()

    def _apply(self, action: Any) -> None:
        obs, reward, terminated, truncated, info = step_env(self._env, action)
        self._steps += 1
        self._reward = as_float(reward)
        if self._reward is not None:
            self._return += self._reward
        self._terminated, self._truncated = terminated, truncated
        self._obs, self._info = obs, info
        if terminated:
            self._ended = "terminated"
        elif truncated:
            self._ended = "truncated"
        elif self._max_steps and self._steps >= self._max_steps:
            self._truncated, self._ended = True, f"--max-steps {self._max_steps}"
        verdict, by = judge(
            self._rule,
            info,
            self._reward,
            self._return,
            terminated,
            self._threshold,
            self._ended is not None,
        )
        if verdict is not None:
            self._known, self._judged_by = True, by
            self._success = self._success or bool(verdict)

    def _images(self) -> dict:
        _, images = split_observation(self._obs)
        if self._renders:
            try:
                frame = render_frame(self._env)
            except Exception as e:  # noqa: BLE001 - one failed frame leaves the others
                logger.warning("render failed: %s", e)
                frame = None
            if frame is not None:
                images = {"render": frame, **images}
        return images

    def _has(self, capability: str) -> bool:
        """Whether this run has a capability a manifest entry requires; the bridge itself has none."""
        return False

    def _packet(self, *, images: bool) -> dict:
        state, _ = split_observation(self._obs)
        p = {
            "state": state,
            "reward": self._reward,
            "return": finite(self._return),
            "env_steps": self._steps,
            "success": self._success,
            "success_known": self._known,
            "terminated": self._terminated,
            "truncated": self._truncated,
            "ended": self._ended,
            "info": info_view(self._info),
        }
        if self.command_limits is not None:
            p["limits"] = {"mode": self.command_limits.mode, **self._limit_counts}
        if images:
            p["images"] = self._images()
        return p

    # ---- code mode (utils/code_exec.py) ----

    def _begin_run(self) -> None:
        self._run_start, self._run_frames, self._in_run = self._steps, [], True

    def _finish_run(self) -> dict:
        """The run's effect for pi: steps taken, the latched success, the new observation (the
        tools' shape) and the run's video frames."""
        self._in_run = False
        return {
            "steps": self._steps - self._run_start,
            "success": self._success,
            "obs": self._packet(images=True),
            "frames": list(self._run_frames),
        }

    def _program(self, packet: dict) -> dict:
        """An observation as a program receives it: its first image goes to the run's video."""
        images = packet.get("images") or {}
        if images:
            if len(self._run_frames) >= CODE_MAX_FRAMES:
                self._run_frames = self._run_frames[::2]
            self._run_frames.append(next(iter(images.values())))
        return {k: v for k, v in packet.items() if k != "images"}

    def _code_reply(self, method: str, out: Any) -> Any:
        """What a program receives of a primitive's result: the tools' observation without its
        images."""
        if method == "env.step":
            return self._program(out[0])
        if method == "env.chunk_step":
            packets, rewards, _terminated, _truncated, extra = out
            if isinstance(packets, list):
                states = [self._program(p) for p in packets]
                last = states[-1] if states else self._packet(images=False)
                return {**last, "states": states, "rewards": rewards, **extra}
            return {**self._program(packets), "rewards": rewards, **extra}
        return out


def parse_kwargs(text: str) -> dict:
    try:
        value = json.loads(text or "{}")
    except json.JSONDecodeError as e:
        raise SystemExit(f"--kwargs is not JSON: {e}") from None
    if not isinstance(value, dict):
        raise SystemExit("--kwargs must be a JSON object")
    return value


def limits_option(path: str, mode: str | None) -> Limits | None:
    """--limits and --limits-mode as the filter (None without --limits); a file that does not load stops the start."""
    if not path:
        if mode is not None:
            raise SystemExit("--limits-mode needs --limits FILE")
        return None
    try:
        return load_limits(path, mode=mode or "refuse")
    except ValueError as e:
        raise SystemExit(f"--limits: {e}") from None


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="The gym bridge env server.")
    p.add_argument("--transport", choices=["http"], default="http")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=0)
    p.add_argument(
        "--env",
        required=True,
        help="a registered id, module:EnvId-vN, or module:callable returning the environment",
    )
    p.add_argument(
        "--import",
        dest="imports",
        action="append",
        default=[],
        metavar="MODULE",
        help="a module to import first (it registers the id); repeatable",
    )
    p.add_argument(
        "--kwargs",
        default="{}",
        help="the environment's keyword arguments (JSON object)",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--success",
        default="auto",
        help="auto, info:<key>, reward>=<x>, return>=<x>, terminated or none",
    )
    p.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="end the episode after this many steps (0: the environment's own limit)",
    )
    p.add_argument(
        "--instruction",
        default="",
        help="the task language (default: the environment's own)",
    )
    p.add_argument("--embodiment", choices=EMBODIMENTS, default="arm")
    p.add_argument("--no-render", action="store_true", help="no render camera")
    p.add_argument(
        "--backend",
        choices=BACKENDS,
        default="gym",
        help="isaaclab: --env is an Isaac Lab task, --kwargs set fields of its config",
    )
    p.add_argument(
        "--limits",
        default="",
        metavar="FILE",
        help="hold every action to these limits (components/limits.py; YAML, or JSON when FILE ends in .json)",
    )
    p.add_argument(
        "--limits-mode",
        choices=LIMIT_MODES,
        default=None,
        help="an action outside --limits: refuse (the default: nothing steps) or clamp (it steps clamped to them)",
    )
    p.add_argument(
        "--parent-watch",
        action="store_true",
        help="watch parent process via stdin pipe and exit when it dies",
    )
    add_cuda_argument(p)
    args = p.parse_args(argv)
    kwargs = parse_kwargs(args.kwargs)
    limits = limits_option(args.limits, args.limits_mode)
    isaac = args.backend == "isaaclab"
    if isaac:
        # One GPU visible (utils/gpu.py pin_isaac): Kit's renderer, PhysX and CUDA on its index 0; none named, GPU 0,
        # so Kit does not spread onto the others. NVIDIA's EULA is accepted as RoboLab's env server accepts it.
        os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
        if pin_isaac(args.cuda_device) is None:
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    else:
        # MuJoCo's EGL renderer and CUDA on one GPU (utils/gpu.py).
        pin_egl(args.cuda_device)
    try:
        facade = GymBridgeFacade(
            env=args.env,
            seed=args.seed,
            kwargs=kwargs,
            imports=[
                m.strip() for spec in args.imports for m in spec.split(",") if m.strip()
            ],
            success=args.success,
            max_steps=args.max_steps,
            instruction=args.instruction,
            embodiment=args.embodiment,
            render=not args.no_render,
            backend=args.backend,
            limits=limits,
        )
    except BaseException:
        if not isaac:
            raise
        # Kit is up: SimulationApp.close() at exit can swallow the traceback and exit 0 (isaaclab_backend.make).
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    try:
        facade.serve(
            transport=args.transport,
            host=args.host,
            port=args.port,
            parent_watch=args.parent_watch,
        )
    finally:
        facade.close()


if __name__ == "__main__":
    main()
