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

"""Scripted motion primitives, the registry's ``exec/primitive``: ``push``, ``pull``, ``pick``
and ``place`` written once for every robot that can translate its hand a bounded straight step
and command its gripper, and ``run_legs``, the runner they share with the planned grasp chain
(utils/grasp_chain.py).

A primitive is a list of legs computed from the call's geometry alone (``push_legs``,
``pull_legs``, ``pick_legs``, ``place_legs``): each leg is a straight line to a named world
point holding a gripper command, or a gripper command in place. A robot runs them through a
``Mover``: ``current()`` (the TCP's position in the frame the robot's poses are given in),
``move(delta, gripper)`` (one bounded translation holding "open" or "close", or None: the
gripper as it is; its result's ``error`` or ``cancelled`` ends the run), ``gripper(command)``
(None on a robot without one), ``stop()`` and ``solved()``. The robot's own move keeps its
limits, its reach and workspace checks, its stop between control steps and its success latch:
nothing here steps a simulator.

A leg is cut into the fewest moves of at most ``max_step``, and each move aims at the leg's
point from where the hand is, so a move a real arm cuts short (its step budget, slow tracking near
the workspace's edge) is made up by the next one; a leg still more than ``tol_m`` short after its
planned moves gets up to ``CORRECTIONS`` more, and on a robot that asks for more (``corrections``)
further ones for as long as each closes a tenth of the gap or more (a blocked hand gets none).
The run ends at the first leg that stays more than ``tol_m`` short of its point, a move that
errors or is refused, a stop, or the task's success flag (checked before every leg and after
every move). ``status``: ``done`` (every leg ran), ``solved``, ``stopped`` or ``stalled``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

#: The env servers' methods with ``--scripted``.
SCRIPTED_METHODS = ("env.push", "env.pull", "env.pick", "env.place")
#: A leg counts as reached within this distance, m.
TOL_M = 0.01
#: The moves a leg may add after its planned ones while it is more than ``tol_m`` short.
CORRECTIONS = 2
#: The longest push or pull (for a door: the arc the handle travels), m.
MAX_DISTANCE_M = 0.30
#: The largest standoff (how far from the contact the hand starts or backs off to), m.
MAX_STANDOFF_M = 0.15
#: The largest hover (how far above its path the hand travels between legs), m.
MAX_HOVER_M = 0.20
#: The smallest hover of a pick or a place: lower, the hand would cross into what it reaches for, m.
MIN_CLEAR_M = 0.02
#: The largest swing of a door in one call, rad (120 deg).
MAX_SWING_RAD = 2.0 * math.pi / 3.0
#: A door's arc is followed in straight chords of at most this angle, rad (10 deg).
ARC_STEP_RAD = math.pi / 18.0
#: A hinge closer to the handle than this is refused: the arc would be a turn in place, m.
MIN_RADIUS_M = 0.05
#: The defaults: how far behind the contact a push comes down, how far from the handle a pull
#: comes to it, and the travel height above the path, m.
PUSH_STANDOFF_M = 0.05
PULL_STANDOFF_M = 0.06
HOVER_M = 0.10
#: The smallest share of the pull direction across the hinge-to-handle line (a door swings
#: along it; a direction straight toward or away from the hinge says nothing about which way).
MIN_TANGENT = 0.5

UP = np.array([0.0, 0.0, 1.0])


@dataclass(frozen=True)
class Leg:
    """A straight line to ``to`` holding ``gripper``, or ``gripper`` in place (``to`` None)."""

    name: str
    to: tuple[float, float, float] | None
    gripper: str | None


@dataclass
class Mover:
    """How a robot runs legs; see the module doc."""

    current: Callable[[], Any]
    move: Callable[[np.ndarray, str | None], dict]
    gripper: Callable[[str], dict] | None
    stop: Callable[[], bool]
    solved: Callable[[], bool]
    max_step: float
    tol_m: float = TOL_M
    corrections: int = CORRECTIONS


def _vec3(name: str, value: Any) -> np.ndarray:
    try:
        a = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be [x, y, z] in metres") from None
    if a.shape != (3,) or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be [x, y, z] in metres")
    return a


def _direction(value: Any) -> np.ndarray:
    try:
        a = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        raise ValueError("direction must be [dx, dy] or [dx, dy, dz]") from None
    if a.shape == (2,):
        a = np.array([a[0], a[1], 0.0])
    if a.shape != (3,) or not np.all(np.isfinite(a)):
        raise ValueError("direction must be [dx, dy] or [dx, dy, dz]")
    n = float(np.linalg.norm(a))
    if not n > 1e-9:
        raise ValueError("direction must not be zero")
    return a / n


def _metres(
    name: str, value: Any, low: float, high: float, *, open_low: bool = False
) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number of metres") from None
    if not math.isfinite(v) or v > high or v < low or (open_low and v <= low):
        bound = f"more than {low}" if open_low else f"at least {low}"
        raise ValueError(f"{name} must be {bound} and at most {high} m, not {value!r}")
    return v


def _point(name: str, p: np.ndarray, gripper: str | None) -> Leg:
    return Leg(name, (float(p[0]), float(p[1]), float(p[2])), gripper)


def _approach(start: Any, above: np.ndarray, gripper: str | None) -> list[Leg]:
    """Up to the travel height first when the hand is below it, then across: the hand never
    sweeps low through the scene on its way to a contact."""
    s = _vec3("the hand's position", start)
    legs = []
    if s[2] < above[2] - TOL_M:
        legs.append(_point("rise", np.array([s[0], s[1], above[2]]), gripper))
    legs.append(_point("above", above, gripper))
    return legs


def push_legs(
    start: Any,
    point: Any,
    direction: Any,
    distance: float,
    *,
    standoff: float = PUSH_STANDOFF_M,
    hover: float = HOVER_M,
    gripper: str | None = "close",
) -> list[Leg]:
    """A push: close the hand (the closed fingers are the pusher; ``gripper`` None on a robot
    without one), rise to the travel height, cross to ``hover`` above the start, descend to
    ``standoff`` behind ``point`` (opposite ``direction``), push through ``point`` to
    ``distance`` past it, and lift ``hover``.

    ``point`` is where the hand first touches the object: on its near side, at the height to
    push it at. The object then moves about ``distance`` along ``direction`` (a 2-vector is
    horizontal)."""
    p = _vec3("point", point)
    d = _direction(direction)
    dist = _metres("distance", distance, 0.0, MAX_DISTANCE_M, open_low=True)
    off = _metres("standoff", standoff, 0.0, MAX_STANDOFF_M)
    up = _metres("hover", hover, 0.0, MAX_HOVER_M)
    pre = p - d * off
    end = p + d * dist
    legs = [Leg("close", None, gripper)] if gripper else []
    legs += _approach(start, pre + UP * up, gripper)
    legs += [
        _point("pre", pre, gripper),
        _point("end", end, gripper),
        _point("lift", end + UP * up, gripper),
    ]
    return legs


def _swing(
    p: np.ndarray, d: np.ndarray, hinge: Any, dist: float
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """The handle's chords about the vertical axis through ``hinge``, its direction of travel
    at the start and at the end."""
    try:
        h = np.asarray(hinge, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        raise ValueError("hinge must be [x, y]: the door's vertical axis") from None
    if h.shape == (3,):
        h = h[:2]
    if h.shape != (2,) or not np.all(np.isfinite(h)):
        raise ValueError("hinge must be [x, y]: the door's vertical axis")
    r = p[:2] - h
    radius = float(np.linalg.norm(r))
    if radius < MIN_RADIUS_M:
        raise ValueError(
            f"the hinge is {radius:.3f} m from the handle; at least {MIN_RADIUS_M} m"
        )
    ccw = np.array([-r[1], r[0]]) / radius
    flat = float(np.linalg.norm(d[:2]))
    along = float(np.dot(d[:2], ccw)) / flat if flat > 1e-9 else 0.0
    if abs(along) < MIN_TANGENT:
        raise ValueError(
            "direction must be the handle's way round the hinge (across the line from the "
            "hinge to the handle), not toward or away from the hinge"
        )
    sign = 1.0 if along > 0 else -1.0
    angle = dist / radius
    if angle > MAX_SWING_RAD + 1e-9:
        raise ValueError(
            f"a {dist} m arc at {radius:.3f} m from the hinge swings the door "
            f"{math.degrees(angle):.0f} deg; at most {math.degrees(MAX_SWING_RAD):.0f}"
        )
    n = max(1, math.ceil(angle / ARC_STEP_RAD - 1e-9))
    out = []
    for k in range(1, n + 1):
        a = sign * angle * k / n
        c, s = math.cos(a), math.sin(a)
        q = h + np.array([c * r[0] - s * r[1], s * r[0] + c * r[1]])
        out.append(np.array([q[0], q[1], p[2]]))
    end_r = out[-1][:2] - h
    t_end = sign * np.array([-end_r[1], end_r[0], 0.0]) / radius
    return out, np.array([sign * ccw[0], sign * ccw[1], 0.0]), t_end


def pull_legs(
    start: Any,
    point: Any,
    direction: Any,
    distance: float,
    *,
    standoff: float = PULL_STANDOFF_M,
    hover: float = HOVER_M,
    approach: str = "above",
    hinge: Any = None,
    grip: bool = True,
    gripper: bool = True,
) -> list[Leg]:
    """A pull: open the hand, rise to the travel height, come to ``point`` (the handle) from
    ``standoff`` above it (``approach`` "above") or in front of it along the pull ("front"),
    close on it (``grip``; false hooks it with the open hand), pull it ``distance`` along
    ``direction`` (a drawer), or swing it ``distance`` of arc about the vertical axis through
    ``hinge`` [x, y] starting along ``direction`` (a door), open, and back off: straight up
    ``hover`` from above, or ``standoff`` back along the handle's last direction of travel
    and then up from the front. ``gripper`` false: the robot has none (only a hook pull)."""
    if approach not in ("above", "front"):
        raise ValueError(f"approach must be above or front, not {approach!r}")
    if grip and not gripper:
        raise ValueError(
            "this robot has no gripper; pull with grip=false to hook the handle"
        )
    p = _vec3("point", point)
    d = _direction(direction)
    dist = _metres("distance", distance, 0.0, MAX_DISTANCE_M, open_low=True)
    off = _metres("standoff", standoff, 0.0, MAX_STANDOFF_M)
    up = _metres("hover", hover, 0.0, MAX_HOVER_M)
    if hinge is None:
        path, t0, t1 = [p + d * dist], d, d
    else:
        path, t0, t1 = _swing(p, d, hinge, dist)
    hand = "open" if gripper else None
    held = "close" if grip else hand
    pre = p + (UP if approach == "above" else t0) * off
    legs = [Leg("open", None, "open")] if gripper else []
    legs += _approach(start, pre + UP * up, hand)
    legs += [_point("pre", pre, hand), _point("handle", p, hand)]
    if grip:
        legs.append(Leg("close", None, "close"))
    legs += [
        _point("end" if i == len(path) - 1 else f"swing{i + 1}", q, held)
        for i, q in enumerate(path)
    ]
    if grip:
        legs.append(Leg("release", None, "open"))
    end = path[-1]
    if approach == "front":
        back = end + t1 * off
        legs += [_point("back", back, hand), _point("lift", back + UP * up, hand)]
    else:
        legs.append(_point("lift", end + UP * up, hand))
    return legs


def _down(point: Any, hover: float) -> tuple[np.ndarray, np.ndarray]:
    """The point a pick or a place comes down to and the one ``hover`` above it."""
    p = _vec3("point", point)
    return p, p + UP * _metres("hover", hover, MIN_CLEAR_M, MAX_HOVER_M)


def pick_legs(start: Any, point: Any, *, hover: float = HOVER_M) -> list[Leg]:
    """A pick from above in the hand's orientation: open, rise to the travel height, cross to
    ``hover`` above ``point`` (where the fingers close on the object), descend, close, lift
    ``hover``. ``done`` says the hand made the path, not that it holds the object."""
    p, above = _down(point, hover)
    return [
        Leg("open", None, "open"),
        *_approach(start, above, "open"),
        _point("grasp", p, "open"),
        Leg("close", None, "close"),
        _point("lift", above, "close"),
    ]


def place_legs(start: Any, point: Any, *, hover: float = HOVER_M) -> list[Leg]:
    """A place from above: rise to the travel height with the gripper as it is, cross to
    ``hover`` above ``point`` (where the hand lets go), descend, open, lift ``hover``."""
    p, above = _down(point, hover)
    return [
        *_approach(start, above, None),
        _point("release", p, None),
        Leg("open", None, "open"),
        _point("lift", above, "open"),
    ]


def split(start: Any, target: Any, step: float) -> list[np.ndarray]:
    """A straight leg as equal deltas of at most ``step`` metres."""
    d = np.asarray(target, dtype=np.float64) - np.asarray(start, dtype=np.float64)
    n = max(1, math.ceil(float(np.linalg.norm(d)) / step - 1e-9))
    return [d / n for _ in range(n)]


#: The report's ``error`` when a run ended short of its last leg (stalled or stopped).
SHORT = "a leg stopped short; plan again from the new observation"
#: A leg's ``error`` when the episode's step limit ended the run (the robots' own wording).
STEP_LIMIT = "the episode's step limit is reached; no further motion runs: call finish"


def run_legs(
    name: str,
    legs: Sequence[Leg],
    mover: Mover,
    *,
    after_gripper: Callable[[str], None] | None = None,
) -> dict:
    """Run ``legs`` on ``mover``; see the module doc. ``after_gripper(command)`` runs after an
    in-place gripper command that succeeded (the grasp chain notes a closed grasp there).

    Returns ``name``, ``status``, ``legs`` (each ``to`` and ``final_dist_m`` for a motion,
    ``gripper``, ``error`` when it ended the run), ``control_steps``, ``frames`` (the moves'
    frames, in order, where the robot's calls return them) and, short of the last leg,
    ``stalled`` and ``error``."""
    reports: list[dict] = []
    frames: list = []
    steps = 0
    status = "done"

    def absorb(r: Any) -> str | None:
        nonlocal steps
        r = r if isinstance(r, dict) else {}
        frames.extend(r.get("frames") or [])
        steps += int(r.get("control_steps") or r.get("steps_used") or 0)
        if r.get("error"):
            return str(r["error"])
        if r.get("cancelled"):
            return "stopped"
        return None

    for leg in legs:
        if mover.solved():
            status = "solved"
            break
        if mover.stop():
            status = "stopped"
            reports.append({"gripper": leg.gripper, "error": "stopped"})
            break
        if leg.to is None:
            if mover.gripper is None:
                raise ValueError(f"{name}: this robot has no gripper to {leg.gripper}")
            try:
                error = absorb(mover.gripper(leg.gripper))
            except (
                Exception
            ) as exc:  # a refused call ends the run, like the robot's tool
                error = str(exc)
            reports.append(
                {"gripper": leg.gripper, **({"error": error} if error else {})}
            )
            if error:
                status = "stopped" if error == "stopped" else "stalled"
                break
            if after_gripper is not None:
                after_gripper(leg.gripper)
            continue
        target = np.asarray(leg.to, dtype=np.float64)
        error = None
        planned = len(split(mover.current(), target, mover.max_step))
        before = math.inf
        for n in range(planned + mover.corrections):
            here = np.asarray(mover.current(), dtype=np.float64)
            left = float(np.linalg.norm(target - here))
            if left < 1e-6 or (n >= planned and left <= mover.tol_m):
                break
            if n >= planned + CORRECTIONS and left > 0.9 * before:
                break
            before = left
            try:
                error = absorb(
                    mover.move(split(here, target, mover.max_step)[0], leg.gripper)
                )
            except Exception as exc:
                error = str(exc)
            if error or mover.solved():
                break
        dist = float(
            np.linalg.norm(target - np.asarray(mover.current(), dtype=np.float64))
        )
        reports.append(
            {
                "to": leg.name,
                "gripper": leg.gripper,
                "final_dist_m": round(dist, 4),
                **({"error": error} if error else {}),
            }
        )
        if not error and mover.solved():
            status = "solved"
            break
        if error or dist > mover.tol_m:
            status = "stopped" if error == "stopped" else "stalled"
            break
    out: dict = {
        "name": name,
        "status": status,
        "legs": reports,
        "control_steps": steps,
        "frames": frames,
    }
    if status in ("stalled", "stopped"):
        out["stalled"] = True
        out["error"] = SHORT
    return out


def waypoints(legs: Sequence[Leg]) -> dict:
    """The named points of ``legs``, rounded to 0.1 mm."""
    return {
        leg.name: [round(v, 4) for v in leg.to] for leg in legs if leg.to is not None
    }


def run(name: str, legs: Sequence[Leg], mover: Mover) -> dict:
    """``run_legs`` with the path's ``waypoints`` in the report."""
    return {**run_legs(name, legs, mover), "waypoints": waypoints(legs)}


def legs_for(
    method: str, start: Any, kwargs: dict, *, gripper: bool = True
) -> list[Leg]:
    """The legs a ``SCRIPTED_METHODS`` call with ``kwargs`` runs from ``start`` (the
    robots' methods and their code-mode travel caps build them the same way); ``gripper`` false
    on a robot without one."""
    if method in ("env.pick", "env.place"):
        name = method.removeprefix("env.")
        if not gripper:
            raise ValueError(f"this robot has no gripper to {name} with")
        legs = pick_legs if name == "pick" else place_legs
        return legs(start, kwargs.get("point"), hover=kwargs.get("hover", HOVER_M))
    common = {
        "standoff": kwargs.get(
            "standoff", PUSH_STANDOFF_M if method == "env.push" else PULL_STANDOFF_M
        ),
        "hover": kwargs.get("hover", HOVER_M),
    }
    args = (start, kwargs.get("point"), kwargs.get("direction"), kwargs.get("distance"))
    if method == "env.push":
        return push_legs(*args, **common, gripper="close" if gripper else None)
    if method == "env.pull":
        return pull_legs(
            *args,
            **common,
            approach=kwargs.get("approach", "above"),
            hinge=kwargs.get("hinge"),
            grip=bool(kwargs.get("grip", True)),
            gripper=gripper,
        )
    raise ValueError(f"{method} is not a scripted primitive")


def path_length(start: Any, legs: Sequence[Leg]) -> float:
    """How far the hand travels along ``legs`` from ``start``, m (a code run's translation cap)."""
    here = _vec3("the hand's position", start)
    total = 0.0
    for leg in legs:
        if leg.to is not None:
            to = np.asarray(leg.to, dtype=np.float64)
            total += float(np.linalg.norm(to - here))
            here = to
    return total


class ScriptedMotions:
    """The scripted primitives as an env server's methods (``SCRIPTED_METHODS``, registered with
    its ``--scripted``). The server gives ``_scripted(method, kwargs)``, which runs the call's
    legs on its ``Mover`` and answers as its other motions do, with the run's ``status`` (done,
    solved, stalled, stopped), ``legs`` and ``waypoints``."""

    def _scripted(self, method: str, kwargs: dict) -> dict:
        raise NotImplementedError

    def push(
        self,
        point,
        direction,
        distance: float,
        standoff: float = PUSH_STANDOFF_M,
        hover: float = HOVER_M,
    ) -> dict:
        """Push an object along ``direction`` ([dx, dy] or [dx, dy, dz]); see ``push_legs``."""
        return self._scripted(
            "env.push",
            {
                "point": point,
                "direction": direction,
                "distance": distance,
                "standoff": standoff,
                "hover": hover,
            },
        )

    def pull(
        self,
        point,
        direction,
        distance: float,
        standoff: float = PULL_STANDOFF_M,
        hover: float = HOVER_M,
        approach: str = "above",
        hinge=None,
        grip: bool = True,
    ) -> dict:
        """Pull a handle at ``point`` (a drawer, or a door round ``hinge``); see ``pull_legs``."""
        return self._scripted(
            "env.pull",
            {
                "point": point,
                "direction": direction,
                "distance": distance,
                "standoff": standoff,
                "hover": hover,
                "approach": approach,
                "hinge": hinge,
                "grip": grip,
            },
        )

    def pick(self, point, hover: float = HOVER_M) -> dict:
        """Close on an object at ``point`` from above and lift it; see ``pick_legs``."""
        return self._scripted("env.pick", {"point": point, "hover": hover})

    def place(self, point, hover: float = HOVER_M) -> dict:
        """Let go of what the hand holds at ``point`` from above; see ``place_legs``."""
        return self._scripted("env.place", {"point": point, "hover": hover})

    def _register_scripted(self) -> None:
        self._rpc.update({m: getattr(self, m[4:]) for m in SCRIPTED_METHODS})


__all__ = [
    "ARC_STEP_RAD",
    "CORRECTIONS",
    "Leg",
    "MAX_DISTANCE_M",
    "MAX_HOVER_M",
    "MAX_STANDOFF_M",
    "MAX_SWING_RAD",
    "MIN_CLEAR_M",
    "MIN_RADIUS_M",
    "Mover",
    "SCRIPTED_METHODS",
    "SHORT",
    "STEP_LIMIT",
    "ScriptedMotions",
    "TOL_M",
    "HOVER_M",
    "PULL_STANDOFF_M",
    "PUSH_STANDOFF_M",
    "legs_for",
    "path_length",
    "pick_legs",
    "place_legs",
    "pull_legs",
    "push_legs",
    "run",
    "run_legs",
    "split",
    "waypoints",
]
