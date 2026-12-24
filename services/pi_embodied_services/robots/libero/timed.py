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
"""A setpoint motion on a clock that keeps running while the planner thinks (AsyncRUA's controller on LIBERO).

AsyncRUA (https://github.com/SuhZhang/AsyncRUA @78eee8fa, MIT, Copyright (c) 2026 Shihua Zhang, arXiv 2612.35234) puts
a schedule around a SPAR model: the next command is forecast while the arm moves, the arm starts on the forecast while
the model answers the new observation, brakes when that answer disagrees, and passes a waypoint without stopping when
the next move goes on in nearly the same direction. The simulator waits for nothing by itself, so the measured
inference times are played as control steps of 50 ms. :class:`TimedMotion` is ``asyncrua/controller.py``
(``ActionController``). Modified by pi-embodied: the loop is a generator that yields the native actions, so that every
step still goes through the env server (its video, step count and success latch); the robot it reads is
:class:`~pi_embodied_services.robots.libero.setpoint.SetpointMotion`; a robot that something else moved since the last
motion starts from where it is. What is played (``timing``) is decided on pi's side, in ``src/modes/spar/schedule.ts``.
"""

from __future__ import annotations

import math
from typing import Any, Generator

import numpy as np

from pi_embodied_services.robots.libero.setpoint import SetpointMotion

#: One control step on the clock (20 Hz).
STEP_MS = 50.0
HALF_STEP_S = STEP_MS / 2000.0
#: The control steps AsyncRUA gives an episode, waiting included, by suite (another suite: 450).
STEP_BUDGET = {
    "libero_spatial": 330,
    "libero_object": 420,
    "libero_goal": 450,
    "libero_10": 780,
}
#: What a motion reports of its time.
CLOCK = (
    "execution_steps",
    "idle_steps",
    "provisional_steps",
    "braking_steps",
    "idle_before_ms",
    "idle_after_ms",
)

Pose = tuple[np.ndarray, np.ndarray]
Steps = Generator[list[float], dict[str, np.ndarray], Any]


class Held:
    """What one motion leaves to the next: the target the arm holds and the part of a step not yet waited."""

    def __init__(self) -> None:
        self.target: Pose | None = None
        self.residual_ms = 0.0
        self.pose: Pose | None = None

    def at(self, pose: Pose) -> tuple[Pose, float]:
        """The target to hold and the residual, for an arm at ``pose``: its own pose when it is not where the last
        motion left it (a reset, another tool)."""
        if self.target is None or not all(map(np.array_equal, pose, self.pose)):
            return pose, 0.0
        return self.target, self.residual_ms


class TimedMotion:
    """One command, with the wait before it, the provisional motion and the early switch of ``timing``:

    ``budget`` (control steps left in the episode), ``idle_ms`` (waited before anything moves), ``update_ms`` (how long
    the answer took), ``provisional`` (``arm``, ``steps``, ``braking``: the forecast's displacement from the measured
    pose, the steps on it and the steps of braking before the answer is there) and ``blend`` (``target``, ``arm``,
    ``ready_ms``: the state at the answer's target, the forecast's displacement from there, and when it is ready)."""

    MAX_SWITCH_DISTANCE_M = 0.04
    CORNER_DEVIATION_M = 0.0075
    OBSERVATION_OFFSET_M = 0.01
    MAX_BLEND_STEPS = 6

    def __init__(
        self, motion: SetpointMotion, timing: dict[str, Any], held: Held
    ) -> None:
        self.motion, self.timing, self.held = motion, timing, held
        self.start = motion.observation
        self.hold, self.residual_ms = held.at(self._pose())
        self.budget = int(timing["budget"])
        self.execution_steps = self.idle_steps = 0
        self.provisional_steps = self.braking_steps = 0
        self.idle_before_ms = self.idle_after_ms = 0.0
        self._steps = self._execute()
        self._begun = False

    def next(
        self, observation: dict[str, np.ndarray] | None = None
    ) -> tuple[list[float] | None, str | None]:
        """As :meth:`SetpointMotion.next`; the outcome is also ``early_transition``, ``timeout`` or ``budget``."""
        try:
            native = (
                next(self._steps) if not self._begun else self._steps.send(observation)
            )
            self._begun = True
            return native, None
        except StopIteration as end:
            return None, end.value

    def clock(self, observation: dict[str, np.ndarray]) -> dict[str, float]:
        """The steps and the waits so far; the target now held is left to the next motion."""
        self.motion.measure(observation)
        self.held.target, self.held.residual_ms = self._target(), self.residual_ms
        self.held.pose = self._pose()
        return {name: getattr(self, name) for name in CLOCK}

    @property
    def remaining(self) -> int:
        return self.budget - self.execution_steps - self.idle_steps

    def _pose(self) -> Pose:
        return self.motion.pos.copy(), self.motion.quat.copy()

    def _target(self) -> Pose:
        return self.motion.pos_target.copy(), self.motion.quat_target.copy()

    def _aim(self, pose: Pose) -> None:
        self.motion.pos_target, self.motion.quat_target = pose

    def _step(self, *, updated: bool = False, idle: bool = False) -> Steps:
        # Before the answer is there the gripper keeps its command.
        grip = self.motion._grip_direction() if updated else 0.0
        native = np.append(self.motion._arm_offsets(), grip).tolist()
        if idle:
            self.idle_steps += 1
        else:
            self.execution_steps += 1
        observation = yield native
        if updated:
            return self.motion.outcome_of(observation)
        self.motion.measure(observation)
        return None

    def _wait(self, duration_ms: float, which: str) -> Steps:
        """Wait, carrying the fraction of a step to the next wait; ``which`` counts what was waited, at any step."""
        if duration_ms <= 0:
            return
        residual = self.residual_ms
        steps = max(0, math.floor((residual + duration_ms) / STEP_MS + 0.5))
        self.residual_ms += duration_ms - steps * STEP_MS
        available = self.remaining

        def waited(n: int) -> None:
            setattr(self, which, min(duration_ms, max(0.0, n * STEP_MS - residual)))

        for n in range(min(available, steps)):
            waited(n + 1)
            yield from self._step(idle=True)
        if available < steps:
            waited(available)
        else:
            setattr(self, which, duration_ms)

    def _provisional(self, motion: dict[str, Any], update_ms: float) -> Steps:
        """Move on the forecast until the answer or the brake signal, then brake where the arm is."""
        ahead = SetpointMotion(
            self.motion.scene,
            self.start,
            {"arm": motion["arm"], "gripper": {"width": 0.0}},
        )
        self._aim((ahead.pos_target, ahead.quat_target))
        for _ in range(min(motion["steps"], self.remaining)):
            self.provisional_steps += 1
            yield from self._step()
        if not self.remaining:
            return
        if motion["braking"]:
            self._aim(self._pose())
            while self.braking_steps < motion["braking"] and not self.motion.is_slow():
                self.braking_steps += 1
                yield from self._step()
                if not self.remaining:
                    return
        # The arm may come to rest before the answer is there.
        yield from self._wait(
            update_ms - self.execution_steps * STEP_MS, "idle_after_ms"
        )

    def _execute(self) -> Steps:
        updated = self._target()
        update_ms, blend = float(self.timing["update_ms"]), self.timing.get("blend")
        if blend is not None:
            self._prepare(blend)
        self._aim(self.hold)
        yield from self._wait(float(self.timing["idle_ms"]), "idle_before_ms")
        provisional = self.timing.get("provisional")
        if provisional is not None and self.remaining:
            yield from self._provisional(provisional, update_ms)
        if not self.remaining:
            return "budget"

        # The answer takes over with its own target, whatever the arm has covered of it.
        self._aim(updated)
        handoff_ms = max(update_ms, self.execution_steps * STEP_MS)
        for step in range(1, min(self.motion.MAX_ACTION_STEP_N, self.remaining) + 1):
            outcome = yield from self._step(updated=True)
            if outcome is not None:
                return outcome
            ready = blend and handoff_ms + step * STEP_MS >= blend["ready_ms"]
            if ready and self._blend(step):
                return "early_transition"
        return "timeout" if self.remaining else "budget"

    def _prepare(self, blend: dict[str, Any]) -> None:
        """A is where the motion starts, B the answer's target, C the forecast's."""
        self.origin, _ = self._pose()
        self.waypoint, _ = self._target()
        move = self.waypoint - self.origin
        self.length_m = float(np.linalg.norm(move))
        self.blending = self.length_m > 1e-3
        if not self.blending:
            return
        self.direction = move / self.length_m
        base, turn = self.motion._base(self.motion.scene)
        there = [blend["target"][k] + blend["arm"][k] for k in ("x", "y", "z")]
        self.next_position = base + turn @ (np.array(there) / 100.0)
        segment = self.next_position - self.waypoint
        length = float(np.linalg.norm(segment))
        cosine = (
            float(segment @ move) / (length * self.length_m) if length > 1e-6 else 1.0
        )
        self.corner_rad = math.acos(max(-1.0, min(1.0, cosine)))
        self.switch_step: int | None = None

    def _toward(self, position: np.ndarray) -> None:
        self.motion.pos_target = position.copy()
        self.motion.least_pos_err = math.inf

    def _blend(self, step: int) -> bool:
        """Switch from B to C before braking, then observe near the plane 1 cm short of B."""
        m = self.motion
        if not self.blending or m.is_stopping or m.stall_step_n > 0:
            return False
        distance = self.length_m - float((m.pos - self.origin) @ self.direction)
        speed = max(0.0, float(m.vel @ self.direction))
        if self.switch_step is None:
            threshold = min(
                self.MAX_SWITCH_DISTANCE_M,
                m.SPAN_M + (m.LEAD_S + HALF_STEP_S) * speed,
            )
            if self.corner_rad > 1e-6:
                corner = self.CORNER_DEVIATION_M / math.sin(self.corner_rad / 2)
                threshold = min(threshold, corner)
            braking = m.SPAN_M + m.LEAD_S * float(np.linalg.norm(m.vel))
            if np.linalg.norm(self.next_position - m.pos) < braking:
                return False
            turned = np.linalg.norm(m._rotation(m.quat_target, m.quat))
            if distance > threshold or turned >= m.ROT_TOL_RAD:
                return False
            self.switch_step = step
            self._toward(self.next_position)
        short = min(self.OBSERVATION_OFFSET_M, self.length_m / 2)
        if distance - short <= speed * HALF_STEP_S:
            return True
        if step - self.switch_step >= self.MAX_BLEND_STEPS:
            self.blending = False
            self._toward(self.waypoint)
        return False


def checked_timing(timing: Any) -> dict[str, Any]:
    """``timing`` with every number finite and none below 0 but a displacement's; ValueError otherwise."""

    def number(where: str, v: Any, least: float | None = 0.0) -> float:
        if (
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(v)
        ):
            raise ValueError(f"{where} must be a finite number, not {v!r}")
        if least is not None and v < least:
            raise ValueError(f"{where} must be at least {least:g}, not {v!r}")
        return float(v)

    def pose(where: str, arm: Any) -> dict[str, float]:
        names = SetpointMotion.SCHEMA["arm"]
        if not isinstance(arm, dict) or set(arm) != set(names):
            raise ValueError(f"{where} must have exactly {', '.join(names)}")
        return {k: number(f"{where}.{k}", arm[k], None) for k in names}

    def part(where: str, given: Any, names: set[str]) -> dict[str, Any]:
        if not isinstance(given, dict) or set(given) != names:
            raise ValueError(f"{where} must have exactly {', '.join(sorted(names))}")
        return given

    given = dict(timing) if isinstance(timing, dict) else timing
    extra = {}
    if isinstance(given, dict):
        provisional, blend = given.pop("provisional", None), given.pop("blend", None)
        if provisional is not None:
            p = part("timing.provisional", provisional, {"arm", "steps", "braking"})
            extra["provisional"] = {
                "arm": pose("timing.provisional.arm", p["arm"]),
                "steps": int(number("timing.provisional.steps", p["steps"])),
                "braking": int(number("timing.provisional.braking", p["braking"])),
            }
        if blend is not None:
            b = part("timing.blend", blend, {"target", "arm", "ready_ms"})
            extra["blend"] = {
                "target": pose("timing.blend.target", b["target"]),
                "arm": pose("timing.blend.arm", b["arm"]),
                "ready_ms": number("timing.blend.ready_ms", b["ready_ms"]),
            }
    given = part("timing", given, {"budget", "idle_ms", "update_ms"})
    return {
        "budget": int(number("timing.budget", given["budget"], 1.0)),
        "idle_ms": number("timing.idle_ms", given["idle_ms"]),
        "update_ms": number("timing.update_ms", given["update_ms"]),
        **extra,
    }
