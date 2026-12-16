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

"""One declarative limit filter that executors pass their commands through (``exec/safety``).

The spec is a file of its own whose top level is the spec (:func:`load_limits`: YAML, or JSON when the name ends in
``.json``). Every key is optional and a null leaves it unset:

- vector actions (a gym Box action, a controller's command each tick): ``action_low`` and ``action_high`` (one
  number for every element, or one per element) and ``action_max_delta``, the largest change of an element from
  the previous action;
- position targets (x y z in m, z up): the box ``workspace_min`` / ``workspace_max`` (both corners), the floor
  ``z_floor_m``, and per call ``max_move_m`` (from the current position) and ``max_rotate_rad`` (the turn);
- joint targets: ``max_joint_step_rad`` per call and the speed ``max_joint_radps`` (one number, or one per joint);
- velocity commands (a ROS Twist): ``max_linear_mps``, ``max_angular_radps`` and ``command_expiry_s``, the age
  at which a command no longer runs;
- aerial bases: the altitude band ``altitude_min_m`` / ``altitude_max_m`` and ``geofence_m``, the largest
  ``|x|`` and ``|y|`` from home (the origin of the positions' frame).

An unknown key, a value that is not a finite number, a cap that is not positive, a minimum above its maximum,
lists of different lengths for one command's elements, bounds that leave a target no value on an axis and a spec
that sets nothing are refused. The real robots keep their own limit classes in their robot YAMLs (``max_step_m``,
``speed_mps``, ...) until those are folded in, so a robot YAML is no limits file: its ``limits:`` key is refused as
unknown. One decision function per kind of command (:meth:`Limits.check_action`,
:meth:`Limits.check_target`, :meth:`Limits.check_joints`, :meth:`Limits.check_twist`) returns a :class:`Decision`:
the command as given (``ok``), clamped to the limits (``clamped``, in ``clamp`` mode) or ``refused`` (in
``refuse`` mode; in either mode when the command is malformed or the check lacks what it needs, such as the
current position for a per-call move cap), always with the reason in words. An expired velocity command is
refused, or in ``clamp`` mode becomes a stop. The clock is injected (``clock``), so a test runs expiry on a fake
one.

The checks are written from the behaviour of the works this filter serves; none of their code is copied: the
bounds clamp and the per-step delta limit of Inspect_Robots' guard, PEACE's altitude band and geofence (a
target outside them is a violation), JEV_Smart_Robot_Control's command expiry, and PiPER_Astra_Jev's workspace
box and joint-step limit.
"""

from __future__ import annotations

import hashlib
import json
import math
import numbers
import os
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

#: What the filter does with a command outside the limits.
MODES = ("refuse", "clamp")
#: A decision's verdicts.
OK, CLAMPED, REFUSED = "ok", "clamped", "refused"
#: The spec's keys and their forms: ``number`` a finite number, ``cap`` a positive one, ``xyz`` three numbers,
#: ``numbers`` / ``caps`` one number for every element or a list of one per element.
KEYS: dict[str, str] = {
    "action_low": "numbers",
    "action_high": "numbers",
    "action_max_delta": "caps",
    "workspace_min": "xyz",
    "workspace_max": "xyz",
    "z_floor_m": "number",
    "max_move_m": "cap",
    "max_rotate_rad": "cap",
    "max_joint_step_rad": "caps",
    "max_joint_radps": "caps",
    "max_linear_mps": "cap",
    "max_angular_radps": "cap",
    "command_expiry_s": "cap",
    "altitude_min_m": "number",
    "altitude_max_m": "number",
    "geofence_m": "cap",
}
#: The keys :meth:`Limits.check_action` holds a vector action to.
ACTION_KEYS = ("action_low", "action_high", "action_max_delta")
#: The keys whose lists go element by element over one command: their lists have one length.
PER_ELEMENT = (ACTION_KEYS, ("max_joint_step_rad", "max_joint_radps"))
#: Float noise: a value past a bound by at most this, relative to the bound (absolute below 1), is inside it.
#: A float32 action at exactly a bound reads a little past it. A change from the previous action is allowed this
#: relative to the largest of the two actions and the cap (absolute below 1) instead: its rounding comes from the
#: actions, so two float32 actions near 1000 that differ by exactly a cap of 0.3 read up to 6e-5 past it, far more
#: than the cap's own share. A float32 value is off by at most 6e-8 of its size, so two stay well inside this.
TOL = 1e-6
AXES = ("x", "y", "z")
#: At most this many clamped elements are named in a reason; the rest are counted.
NAMED = 3


@dataclass(frozen=True)
class Decision:
    """What the filter made of one command: ``verdict`` (``ok``, ``clamped`` or ``refused``), the command to run
    (``command``: as given, clamped in the form it came in, or None when refused) and ``reason``, in words."""

    verdict: str
    command: Any
    reason: str


class _Refused(Exception):
    """A command refused in either mode: malformed, or its check lacks what it needs."""


# ---- the spec ----


def _number(value: Any, where: str) -> float:
    # A YAML true is a bool, and a bool is a Python int: neither is a limit.
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{where} must be a number, not {value!r}")
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(f"{where} must be finite, not {value!r}")
    return x


def _value(value: Any, form: str, where: str) -> float | tuple[float, ...]:
    if isinstance(value, np.ndarray):
        value = value.tolist()
    out: float | tuple[float, ...]
    if isinstance(value, (list, tuple)) and form not in ("number", "cap"):
        if not value:
            raise ValueError(f"{where} must not be an empty list")
        out = tuple(_number(x, f"{where}[{i}]") for i, x in enumerate(value))
        if form == "xyz" and len(out) != 3:
            raise ValueError(f"{where} must be 3 numbers [x, y, z], not {len(out)}")
    elif form == "xyz":
        raise ValueError(f"{where} must be 3 numbers [x, y, z], not {value!r}")
    else:
        out = _number(value, where)
    if form in ("cap", "caps") and min(np.atleast_1d(out)) <= 0:
        raise ValueError(f"{where} must be positive, not {value!r}")
    return out


def _ordered(bounds: Mapping[str, Any], low: str, high: str, where: str) -> None:
    """``bounds[low]`` at most ``bounds[high]``, element by element, when both are set."""
    if low not in bounds or high not in bounds:
        return
    lo, hi = np.broadcast_arrays(
        np.atleast_1d(bounds[low]), np.atleast_1d(bounds[high])
    )
    bad = np.nonzero(lo > hi)[0]
    if bad.size:
        i = int(bad[0])
        at = f"[{i}]" if lo.size > 1 else ""
        raise ValueError(
            f"{where}: {low}{at} = {lo[i]:g} is above {high}{at} = {hi[i]:g}"
        )


def _room(bounds: Mapping[str, Any], where: str) -> None:
    """Refuse limits that leave a position target no value on an axis: the workspace box, the z floor, the altitude
    band and the geofence together. Then clamping to each in turn ends inside all of them."""
    lo, hi = [-math.inf] * 3, [math.inf] * 3
    if "workspace_min" in bounds:
        lo, hi = list(bounds["workspace_min"]), list(bounds["workspace_max"])
    lo[2] = max(lo[2], bounds.get("z_floor_m", -math.inf))
    lo[2] = max(lo[2], bounds.get("altitude_min_m", -math.inf))
    hi[2] = min(hi[2], bounds.get("altitude_max_m", math.inf))
    if "geofence_m" in bounds:
        for i in (0, 1):
            lo[i] = max(lo[i], -bounds["geofence_m"])
            hi[i] = min(hi[i], bounds["geofence_m"])
    for i, axis in enumerate(AXES):
        if lo[i] > hi[i]:
            raise ValueError(
                f"{where}: the limits leave a target no {axis}: at least {lo[i]:g} m and at most {hi[i]:g} m"
            )


def parse_spec(
    spec: Any, where: str = "limits"
) -> dict[str, float | tuple[float, ...]]:
    """The bounds ``spec`` sets, validated (see the module doc): a number as a float, a list as a tuple."""
    if not isinstance(spec, Mapping):
        raise ValueError(
            f"{where} must be a mapping of limits, not {type(spec).__name__}"
        )
    unknown = sorted(str(k) for k in spec if k not in KEYS)
    if unknown:
        raise ValueError(
            f"{where}: unknown key(s) {', '.join(unknown)}; the keys are {', '.join(KEYS)}"
        )
    bounds = {
        key: _value(value, KEYS[key], f"{where}.{key}")
        for key, value in spec.items()
        if value is not None
    }
    if ("workspace_min" in bounds) != ("workspace_max" in bounds):
        raise ValueError(f"{where}: workspace_min and workspace_max go together")
    for group in PER_ELEMENT:
        lengths = {len(v) for k in group if isinstance(v := bounds.get(k), tuple)}
        if len(lengths) > 1:
            raise ValueError(
                f"{where}: the lists of {', '.join(group)} have {' and '.join(map(str, sorted(lengths)))} numbers"
            )
    _ordered(bounds, "workspace_min", "workspace_max", where)
    _ordered(bounds, "altitude_min_m", "altitude_max_m", where)
    _ordered(bounds, "action_low", "action_high", where)
    _room(bounds, where)
    if not bounds:
        raise ValueError(f"{where} sets no limit")
    return bounds


# ---- commands ----


def _vector(value: Any, what: str, n: int | None = None) -> np.ndarray:
    try:
        a = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        raise _Refused(f"{what} is not a list of numbers") from None
    if a.size == 0:
        raise _Refused(f"{what} is empty")
    if not np.all(np.isfinite(a)):
        raise _Refused(f"{what} holds a number that is not finite")
    if n is not None and a.size != n:
        raise _Refused(f"{what} has {a.size} numbers, not {n}")
    return a


def _slack(bound: Any) -> Any:
    # An open side (an infinity) has no noise to allow: inf - inf would make every comparison false.
    b = np.asarray(bound, dtype=np.float64)
    return np.where(np.isfinite(b), TOL * np.maximum(1.0, np.abs(b)), 0.0)


def _above(x: Any, bound: Any) -> Any:
    return x > bound + _slack(bound)


def _below(x: Any, bound: Any) -> Any:
    return x < bound - _slack(bound)


def _like(original: Any, values: np.ndarray) -> Any:
    """``values`` in the form ``original`` came in: a numpy array keeps its shape (and a float dtype), a list
    stays a list, a number a number."""
    if isinstance(original, np.ndarray):
        dtype = original.dtype if original.dtype.kind == "f" else np.float64
        return values.astype(dtype).reshape(original.shape)
    if isinstance(original, (list, tuple)):
        return values.reshape(np.shape(original)).tolist()
    return float(values[0])


def _named(notes: list[str]) -> str:
    more = len(notes) - NAMED
    return "; ".join(notes[:NAMED]) + (f"; and {more} more" if more > 0 else "")


def _span(lo: float, hi: float) -> str:
    return f"[{lo:g}, {hi:g}]"


class Limits:
    """A validated spec (``bounds``, see the module doc) with its ``mode`` and ``clock``. ``source`` names the file
    it was read from and that file's SHA-256 (:func:`load_limits`; None for both otherwise), so a client can tell
    which limits a server holds."""

    def __init__(
        self,
        spec: Any,
        *,
        mode: str = "refuse",
        clock: Callable[[], float] = time.monotonic,
        where: str = "limits",
        source: Mapping[str, Any] | None = None,
    ):
        if mode not in MODES:
            raise ValueError(f"the limits' mode is {' or '.join(MODES)}, not {mode!r}")
        self.bounds = parse_spec(spec, where)
        self.mode = mode
        self.clock = clock
        self.source = {"file": None, "sha256": None, **(source or {})}

    def to_dict(self) -> dict:
        """The mode and the bounds that are set, lists as lists (``env.describe``'s ``limits``)."""
        bounds = {
            k: list(v) if isinstance(v, tuple) else v for k, v in self.bounds.items()
        }
        return {"mode": self.mode, **bounds}

    # ---- the decisions ----

    def check_action(self, action: Any, prev: Any = None) -> Decision:
        """A vector action (a gym Box action, a controller's command each tick): every element inside
        [``action_low``, ``action_high``] and at most ``action_max_delta`` from ``prev``, the action run before it
        (None: the first, which has none). The box wins over the delta cap when ``prev`` lies outside it."""
        try:
            a = _vector(action, "the action")
            n = a.size
            low = self._per("action_low", n, -math.inf)
            high = self._per("action_high", n, math.inf)
            cap = self._per("action_max_delta", n, math.inf)
            p = None if prev is None else _vector(prev, "the previous action", n)
        except _Refused as e:
            return Decision(REFUSED, None, str(e))
        boxed = _below(a, low) | _above(a, high)
        if self.mode == "refuse" and boxed.any():
            i = int(np.argmax(boxed))
            return self._refused(
                f"action[{i}] = {a[i]:g} is outside the limits' {_span(low[i], high[i])}"
            )
        out = np.where(boxed, np.clip(a, low, high), a)
        jumped = np.zeros(n, dtype=bool)
        if p is not None:
            step = out - p
            # The noise allowed grows with the actions compared (TOL), not with the cap alone; an open cap stays open.
            size = np.maximum.reduce(
                [
                    np.ones(n),
                    np.abs(out),
                    np.abs(p),
                    np.where(np.isfinite(cap), cap, 0.0),
                ]
            )
            jumped = np.abs(step) > cap + TOL * size
            if self.mode == "refuse" and jumped.any():
                i = int(np.argmax(jumped))
                return self._refused(
                    f"action[{i}] changes by {step[i]:g} from the previous action; the limit is {cap[i]:g} per step"
                )
            out = np.where(jumped, np.clip(p + np.copysign(cap, step), low, high), out)
        notes = []
        for i in np.nonzero(boxed | jumped)[0]:
            held = [f"the limits' {_span(low[i], high[i])}"] if boxed[i] else []
            held += (
                [f"at most {cap[i]:g} from the previous action"] if jumped[i] else []
            )
            notes.append(f"action[{i}] = {a[i]:g} to {out[i]:g} ({', '.join(held)})")
        if not notes:
            return Decision(OK, action, "within the limits")
        return Decision(CLAMPED, _like(action, out), f"clamped: {_named(notes)}")

    def check_target(
        self, position: Any, *, current: Any = None, rotation: Any = None
    ) -> Decision:
        """A position target (an arm's move, a drone's waypoint; x y z in m, z up): inside the workspace box,
        above the z floor, inside the altitude band and the geofence, and at most ``max_move_m`` from ``current``;
        ``rotation``, the call's turn (a rotation vector or roll-pitch-yaw, rad), at most ``max_rotate_rad`` in norm.
        The command is ``(position, rotation)``. A clamped target is moved into the bounds, then at most
        ``max_move_m`` from ``current`` along the same line: from a robot outside the box a capped move ends nearer
        it, not always in it, so the robot can come back."""
        try:
            p = _vector(position, "the target", 3)
            c = None if current is None else _vector(current, "the current position", 3)
            r = None if rotation is None else _vector(rotation, "the rotation")
            if c is None and "max_move_m" in self.bounds:
                raise _Refused(
                    "the limits cap the move per call (max_move_m): a target needs the current position"
                )
        except _Refused as e:
            return Decision(REFUSED, None, str(e))
        out, notes = p.copy(), []
        for axis, lo, hi, words, name in self._regions():
            v = out[axis]
            if not (_below(v, lo) or _above(v, hi)):
                continue
            if self.mode == "refuse":
                return self._refused(f"the target's {AXES[axis]} = {v:g} m is {words}")
            out[axis] = min(max(v, lo), hi)
            notes.append(f"{AXES[axis]} {v:g} to {out[axis]:g} m ({name})")
        cap = self.bounds.get("max_move_m")
        if c is not None and cap is not None:
            dist = float(np.linalg.norm(out - c))
            if _above(dist, cap):
                if self.mode == "refuse":
                    return self._refused(
                        f"the target is {dist:g} m from the current position; the limit is {cap:g} m per call (max_move_m)"
                    )
                out = c + (out - c) * (cap / dist)
                notes.append(f"the move {dist:g} to {cap:g} m (max_move_m)")
        turn = r
        cap = self.bounds.get("max_rotate_rad")
        if r is not None and cap is not None:
            angle = float(np.linalg.norm(r))
            if _above(angle, cap):
                if self.mode == "refuse":
                    return self._refused(
                        f"the rotation turns {angle:g} rad; the limit is {cap:g} rad per call (max_rotate_rad)"
                    )
                turn = r * (cap / angle)
                notes.append(f"the turn {angle:g} to {cap:g} rad (max_rotate_rad)")
        if not notes:
            return Decision(OK, (position, rotation), "within the limits")
        command = (
            _like(position, out),
            None if rotation is None else _like(rotation, turn),
        )
        return Decision(CLAMPED, command, f"clamped: {_named(notes)}")

    def check_joints(
        self, target: Any, current: Any, *, dt: float | None = None
    ) -> Decision:
        """A joint target (rad): each joint at most ``max_joint_step_rad`` from ``current`` per call, and at most
        ``max_joint_radps`` times ``dt``, the seconds the move takes (a speed cap refuses a target without one)."""
        try:
            q = _vector(target, "the joint target")
            n = q.size
            q0 = _vector(current, "the current joints", n)
            step = self._per("max_joint_step_rad", n, math.inf)
            speed = self._per("max_joint_radps", n, math.inf)
            timed = "max_joint_radps" in self.bounds
            if timed and not (
                isinstance(dt, numbers.Real)
                and not isinstance(dt, bool)
                and math.isfinite(dt)
                and dt > 0
            ):
                raise _Refused(
                    "the limits cap joint speed (max_joint_radps): a joint target needs the seconds its move takes (dt)"
                )
        except _Refused as e:
            return Decision(REFUSED, None, str(e))
        allowed = np.minimum(step, speed * float(dt)) if timed else step
        move = q - q0
        out, notes = q.copy(), []
        for i in np.nonzero(_above(np.abs(move), allowed))[0]:
            if self.mode == "refuse":
                if _above(abs(move[i]), step[i]):
                    why = f"joint {i} moves {abs(move[i]):g} rad; the limit is {step[i]:g} rad per call (max_joint_step_rad)"
                else:
                    why = f"joint {i} moves at {abs(move[i]) / float(dt):g} rad/s; the limit is {speed[i]:g} rad/s (max_joint_radps)"
                return self._refused(why)
            out[i] = q0[i] + math.copysign(allowed[i], move[i])
            notes.append(f"joint {i} {q[i]:g} to {out[i]:g} rad")
        if not notes:
            return Decision(OK, target, "within the limits")
        return Decision(CLAMPED, _like(target, out), f"clamped: {_named(notes)}")

    def check_twist(
        self,
        linear: Any,
        angular: Any,
        *,
        stamp: float | None = None,
        position: Any = None,
    ) -> Decision:
        """A velocity command (a ROS Twist): ``linear`` (m/s) at most ``max_linear_mps`` and ``angular`` (rad/s) at
        most ``max_angular_radps`` in norm (a clamp scales them, keeping the direction). Issued at ``stamp`` on the
        filter's clock (None: now), it runs only until ``command_expiry_s`` has passed. With a workspace (the box or
        the z floor) ``position`` is the robot's, x y z in the frame of the box and of ``linear``, and a command
        that carries it further out from an edge or from beyond one is refused, or that part of it zeroed. An
        executor streaming velocities checks its last command again each tick and sends zero in place of one
        refused. The command is ``(linear, angular)``."""
        fenced = "workspace_min" in self.bounds or "z_floor_m" in self.bounds
        try:
            v = _vector(linear, "the linear velocity")
            w = _vector(angular, "the angular velocity")
            if stamp is not None:
                try:
                    stamp = _number(stamp, "the command's stamp")
                except ValueError as e:
                    raise _Refused(str(e)) from None
            if fenced:
                if position is None:
                    raise _Refused(
                        "the limits set a workspace: a twist needs the robot's position"
                    )
                p = _vector(position, "the position", 3)
                v = _vector(v, "with a workspace, the linear velocity", 3)
        except _Refused as e:
            return Decision(REFUSED, None, str(e))
        expiry = self.bounds.get("command_expiry_s")
        if expiry is not None and stamp is not None:
            age = self.clock() - stamp
            if _above(age, expiry):
                why = f"the command is {age:.3g} s old; commands expire after {expiry:g} s (command_expiry_s)"
                if self.mode == "refuse":
                    return self._refused(why)
                stop = (
                    _like(linear, np.zeros_like(v)),
                    _like(angular, np.zeros_like(w)),
                )
                return Decision(CLAMPED, stop, f"{why}: stop")
        out_v, out_w, notes = v.copy(), w.copy(), []
        for vec, key, unit, what in (
            (out_v, "max_linear_mps", "m/s", "linear"),
            (out_w, "max_angular_radps", "rad/s", "angular"),
        ):
            cap, speed = self.bounds.get(key), float(np.linalg.norm(vec))
            if cap is None or not _above(speed, cap):
                continue
            if self.mode == "refuse":
                return self._refused(
                    f"the {what} speed {speed:g} {unit} is above the limit {cap:g} {unit} ({key})"
                )
            vec *= cap / speed
            notes.append(f"the {what} speed {speed:g} to {cap:g} {unit} ({key})")
        if fenced:
            for i, side, bound in self._edges(p, out_v):
                if self.mode == "refuse":
                    return self._refused(
                        f"the robot is at the workspace's {side} ({bound:g} m) and the command moves it further out ({AXES[i]} at {out_v[i]:g} m/s)"
                    )
                notes.append(
                    f"{AXES[i]} {out_v[i]:g} to 0 m/s (the robot is at the workspace's {side})"
                )
                out_v[i] = 0.0
        if not notes:
            return Decision(OK, (linear, angular), "within the limits")
        command = (_like(linear, out_v), _like(angular, out_w))
        return Decision(CLAMPED, command, f"clamped: {_named(notes)}")

    # ---- internals ----

    def _refused(self, why: str) -> Decision:
        return Decision(REFUSED, None, why)

    def _per(self, key: str, n: int, default: float) -> np.ndarray:
        """``key`` for each of a command's ``n`` elements (``default`` when unset); a list of another length
        refuses the command."""
        v = self.bounds.get(key)
        if v is None:
            return np.full(n, default)
        if isinstance(v, tuple):
            if len(v) != n:
                raise _Refused(
                    f"the command has {n} numbers; the limits' {key} has {len(v)}"
                )
            return np.asarray(v, dtype=np.float64)
        return np.full(n, float(v))

    def _regions(self) -> list[tuple[int, float, float, str, str]]:
        """What a target's x, y and z must lie in: ``(axis, low, high, the bound in words, its name)``."""
        b, out = self.bounds, []
        if "workspace_min" in b:
            for i in range(3):
                lo, hi = b["workspace_min"][i], b["workspace_max"][i]
                words = f"outside the workspace box's {_span(lo, hi)} m"
                out.append((i, lo, hi, words, "the workspace box"))
        if "z_floor_m" in b:
            floor = b["z_floor_m"]
            words = f"below the z floor {floor:g} m"
            out.append((2, floor, math.inf, words, "the z floor"))
        if "altitude_min_m" in b or "altitude_max_m" in b:
            lo = b.get("altitude_min_m", -math.inf)
            hi = b.get("altitude_max_m", math.inf)
            words = f"outside the altitude band {_span(lo, hi)} m"
            out.append((2, lo, hi, words, "the altitude band"))
        if "geofence_m" in b:
            g = b["geofence_m"]
            for i in (0, 1):
                words = f"outside the geofence (|{AXES[i]}| at most {g:g} m from home)"
                out.append((i, -g, g, words, "the geofence"))
        return out

    def _edges(
        self, position: np.ndarray, linear: np.ndarray
    ) -> Iterable[tuple[int, str, float]]:
        """The workspace edges the robot is at or beyond that ``linear`` points further out of:
        ``(axis, the edge in words, its value)``."""
        b = self.bounds
        low = list(b.get("workspace_min", (-math.inf,) * 3))
        high = list(b.get("workspace_max", (math.inf,) * 3))
        sides = [f"{a} min" for a in AXES]
        floor = b.get("z_floor_m")
        if floor is not None and floor > low[2]:
            low[2], sides[2] = floor, "z floor"
        for i in range(3):
            if not _above(position[i], low[i]) and linear[i] < -TOL:
                yield i, sides[i], low[i]
            elif not _below(position[i], high[i]) and linear[i] > TOL:
                yield i, f"{AXES[i]} max", high[i]


# ---- files ----


def _yaml(text: str, where: str) -> Any:
    try:
        import yaml
    except ImportError:
        # The gym bridge runs in a repository's own Python, which may lack PyYAML; JSON needs nothing.
        raise ValueError(
            f"{where} is read as YAML and this Python has no PyYAML: install it, or write the file as JSON (.json)"
        ) from None
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise ValueError(f"{where} is not YAML: {e}") from None


def load_limits(
    path: str | os.PathLike,
    *,
    mode: str = "refuse",
    clock: Callable[[], float] = time.monotonic,
) -> Limits:
    """The limits in the file at ``path``, whose top level is the spec: JSON when its name ends in ``.json``, else
    YAML."""
    p = Path(path).expanduser()
    try:
        data = p.read_bytes()
    except OSError as e:
        raise ValueError(f"{path}: {e.strerror or e}") from None
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError(f"{path} is not UTF-8 text") from None
    if p.suffix.lower() == ".json":
        try:
            tree = json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path} is not JSON: {e}") from None
    else:
        tree = _yaml(text, str(path))
    source = {"file": str(p.resolve()), "sha256": hashlib.sha256(data).hexdigest()}
    return Limits(tree, mode=mode, clock=clock, where=str(path), source=source)
