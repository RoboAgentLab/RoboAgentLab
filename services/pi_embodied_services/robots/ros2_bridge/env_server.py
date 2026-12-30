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

"""The ROS 2 bridge's env server: one reach-goal episode of a ROS 2 robot behind the env contract (env/ros2-bridge)::

    python -m pi_embodied_services.robots.ros2_bridge.env_server --rosbridge ws://127.0.0.1:9090 --seed 0
    python -m pi_embodied_services.robots.ros2_bridge.env_server --profile my_robot.json --goal 8,3 --tolerance 0.2

The ROS graph runs outside this server (an attach runtime): the robot, and rosbridge_server's websocket in front of
it (``setup_robostack.sh start`` runs turtlesim's). The server drives the robot through its profile (profile.py):
it publishes the velocity topic, reads the pose topic and calls the reset and teleport services, all over rosbridge
(rosbridge.py).

An episode (``env.reset``) calls the reset service, teleports the robot to a start drawn from the seed and draws
the goal (``--goal`` names it instead): the same seed gives the same start and goal. The primitives are those of
packages/embodied/src/primitives/manifests/ros2_bridge.json:

- ``env.move_ahead(distance, speed)``: forward by ``distance`` metres, closed loop on the pose topic;
- ``env.turn(degrees, speed)``: in place, counter-clockwise for a positive angle (ROS's yaw);
- ``env.navigate_to(x, y, heading_deg)``, for a profile with a ``navigate`` role: a goal for the navigation stack behind
  it (Nav2), which plans and drives the way itself, watched from here to the end;
- ``env.stop_here()``: the episode ends where the robot is and success is judged there, on a fresh pose: reached
  when it is at most ``--tolerance`` metres from the goal (``env.verdict`` records the distance);
- ``env.state()``: the pose, its age and the goal.

A move streams its velocity at the profile's rate, every command through the shared limit filter
(components/limits.py) with the profile's limits, or ``--limits FILE``'s (a file that caps a speed below the profile's
default for it stops the start, before rosbridge is reached). The call's own speed is checked before
anything moves: above a cap it is refused, counted, and nothing moves (``--limits-mode refuse``, the default), or it
runs at the cap (``clamp``) and the reply's ``limits_applied`` says what ran. Each streamed command is stamped with
the time its pose arrived, so one computed from a pose older than ``command_expiry_s`` does not run: the move ends
there with a zero velocity (refuse), or that tick sends zero (clamp). A move whose end point leaves the profile's
workspace and a move on a stale pose are refused before anything moves. ``stop`` (the RPC framework's, lock-free)
makes the running move send a zero velocity at its next tick and return ``cancelled: true``. A lost rosbridge link
makes ``healthz`` fail and every move refused; nothing reconnects quietly.

A stop here stops sending targets; it is not an emergency stop, which is why a profile with ``real: true`` is
refused until the bridge has the hardware lock and the motion gate the real arms have.
"""

from __future__ import annotations

import argparse
import math
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from pi_embodied_services.components.env_facade_base import BaseEnvFacade
from pi_embodied_services.components.limits import MODES as LIMIT_MODES
from pi_embodied_services.components.limits import Limits, load_limits
from pi_embodied_services.robots.ros2_bridge.profile import (
    TWIST_KEYS,
    Box,
    Profile,
    bundled,
    load_profile,
)
from pi_embodied_services.robots.ros2_bridge.rosbridge import (
    LinkDown,
    RosbridgeClient,
    RosbridgeError,
    WebSocketTransport,
)
from pi_embodied_services.utils.code_exec import CodeRunMixin
from pi_embodied_services.utils.logging import get_logger
from pi_embodied_services.utils.rpc.main_thread_serve import MainThreadServeMixin

logger = get_logger("ros2_bridge")

#: rosbridge_server's websocket where setup_robostack.sh starts it.
ROSBRIDGE_URL = "ws://127.0.0.1:9090"
#: The longest move and the largest turn one call may ask, in metres and degrees.
MAX_DISTANCE_M, MAX_DEGREES = 15.0, 180.0
#: A move ends within this of its distance, a turn within this of its angle.
MOVE_TOL_M, TURN_TOL_DEG = 0.01, 0.5
#: Over its end a move slows down: its speed is at most this gain times what is left (1/s), and at least the floors
#: below, so it neither overshoots at full speed nor crawls.
SLOW_GAIN, MIN_LINEAR_MPS, MIN_ANGULAR_RADPS = 2.0, 0.05, 0.1
#: A move holds its start heading at this gain (1/s), at most this yaw rate and half the angular cap.
HOLD_GAIN, HOLD_MAX_RADPS = 2.0, 0.5
#: A move or turn gives up after this many times its nominal duration plus the slack (a robot that does not follow).
TIMEOUT_FACTOR, TIMEOUT_SLACK_S = 3.0, 2.0
#: The longest nominal duration one move or turn may ask, s: a call then ends within 3 x 120 + 2 = 362 s, before the
#: 600 s pi waits for a motion call (packages/embodied/src/robots/ros2_bridge/index.ts), so no move outlives its caller.
MAX_CALL_S = 120.0
#: The longest a navigation goal may run, s, and how long its cancellation may take to be confirmed: together under the
#: 600 s pi waits.
NAVIGATE_S, CANCEL_S = 300.0, 10.0
#: The navigation stack drives, not this server's stream, so the limits hold what the pose shows: the speed over this
#: long, s, with this much allowed for the noise of a pose.
WATCH_S, WATCH_SLACK = 0.5, 1.2
#: How long a service call may take, and how long the server waits for a pose (the first, the start's), s.
SERVICE_TIMEOUT_S, POSE_TIMEOUT_S = 5.0, 5.0
#: How often the waits for a pose look, s.
POLL_S = 0.02
#: A drawn start and goal stay this far inside the workspace, and the goal this far from the start, m.
MARGIN_M, MIN_GOAL_M = 1.0, 2.0
#: How close the pose must come to the start after the teleport, m and rad.
START_TOL_M, START_TOL_RAD = 0.05, 0.05
#: The defaults of --tolerance (m) and --max-steps (moves and turns).
TOLERANCE_M, MAX_STEPS = 0.3, 40
#: The framework's methods that do not apply here: no camera, no raw action space.
NOT_SERVED = ("env.step", "env.chunk_step", "env.get_camera_meta", "env.render_camera")


def wrap(angle: float) -> float:
    """``angle`` in radians, wrapped to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


@dataclass(frozen=True)
class Pose:
    """The planar pose (m, m, rad counter-clockwise from +x) and when it arrived, on the server's clock."""

    x: float
    y: float
    heading: float
    stamp: float


def draw_episode(
    seed: int, box: Box, goal: tuple[float, float] | None = None
) -> tuple[tuple[float, float, float], tuple[float, float]]:
    """Seed ``seed``'s start (x, y, heading) and goal (x, y) in ``box``: drawn at least MARGIN_M inside it (a given
    ``goal`` anywhere inside), the start at least MIN_GOAL_M from the goal when the box has room. The same seed and
    goal give the same episode."""
    rng = random.Random(int(seed))
    # A small box keeps a margin of a quarter of its side.
    margin = min(MARGIN_M, (box.max[0] - box.min[0]) / 4, (box.max[1] - box.min[1]) / 4)
    lo = (box.min[0] + margin, box.min[1] + margin)
    hi = (box.max[0] - margin, box.max[1] - margin)

    def point() -> tuple[float, float]:
        return (
            round(rng.uniform(lo[0], hi[0]), 3),
            round(rng.uniform(lo[1], hi[1]), 3),
        )

    g = goal if goal is not None else point()
    s = point()
    for _ in range(200):
        if math.hypot(s[0] - g[0], s[1] - g[1]) >= MIN_GOAL_M:
            break
        s = point()
    heading = round(rng.uniform(-math.pi, math.pi), 4)
    return (s[0], s[1], heading), (float(g[0]), float(g[1]))


def held_limits(
    profile: Profile, limits_file: str, mode: str, clock: Callable[[], float]
) -> tuple[Limits, str]:
    """The limits every velocity is held to, on ``clock``, and where they come from: ``limits_file``'s (--limits)
    when one is given, else the profile's. A file must hold velocities only and set the command expiry, and it may
    not cap a speed below the profile's default for it: every move or turn that asks for no speed would then be
    refused, or clamped, though the planner asked for nothing above a limit. profile.py holds the profile's own
    limits to that rule."""
    if not limits_file:
        own = profile.command_limits(mode, clock)
        return own, f"the {profile.name} profile's limits"
    limits = load_limits(limits_file, mode=mode, clock=clock)
    extra = sorted(set(limits.bounds) - set(TWIST_KEYS))
    if extra:
        raise ValueError(
            f"--limits {limits_file}: the ROS 2 bridge holds velocities only ({', '.join(TWIST_KEYS)}; "
            f"its box is the profile's workspace), not {', '.join(extra)}"
        )
    if "command_expiry_s" not in limits.bounds:
        raise ValueError(
            f"--limits {limits_file} must set command_expiry_s: a move streams velocities, and each expires"
        )
    for cap, key, speed, unit, what in (
        ("max_linear_mps", "linear_mps", profile.linear_mps, "m/s", "move"),
        ("max_angular_radps", "angular_radps", profile.angular_radps, "rad/s", "turn"),
    ):
        most = limits.bounds.get(cap)
        if most is not None and speed > float(most):
            raise ValueError(
                f"--limits {limits_file}: {cap} ({float(most):g} {unit}) is below the {profile.name} profile's "
                f"speeds.{key} ({speed:g} {unit}), the speed of every {what} that asks for none: lower the "
                f"profile's speeds.{key} or raise the file's {cap}"
            )
    return limits, "--limits"


class Ros2BridgeFacade(CodeRunMixin, MainThreadServeMixin, BaseEnvFacade):
    """One ROS 2 robot through rosbridge; every business call runs on the main thread, ``stop`` and ``healthz``
    on the transport's."""

    SERVICE_NAME = "ros2-bridge-env"
    #: The primitive manifest (packages/embodied/src/primitives/manifests/<name>.json) code mode serves.
    MANIFEST = "ros2_bridge"

    def __init__(
        self,
        *,
        client: RosbridgeClient,
        profile: Profile,
        rosbridge: str = ROSBRIDGE_URL,
        seed: int = 0,
        goal: tuple[float, float] | None = None,
        tolerance: float = TOLERANCE_M,
        max_steps: int = MAX_STEPS,
        limits_file: str = "",
        limits_mode: str = "refuse",
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        # Which methods are registered depends on the profile's roles.
        self._profile = profile
        super().__init__()
        if isinstance(tolerance, bool) or not (
            isinstance(tolerance, (int, float))
            and math.isfinite(tolerance)
            and tolerance > 0
        ):
            raise ValueError(
                f"--tolerance must be a positive number of metres, not {tolerance!r}"
            )
        if (
            isinstance(max_steps, bool)
            or not isinstance(max_steps, int)
            or max_steps < 1
        ):
            raise ValueError(
                f"--max-steps must be a whole number of 1 or more, not {max_steps!r}"
            )
        if limits_mode not in LIMIT_MODES:
            raise ValueError(f"--limits-mode must be one of {', '.join(LIMIT_MODES)}")
        if goal is not None and not profile.workspace.contains(*goal):
            raise ValueError(
                f"--goal {goal[0]:g},{goal[1]:g} is outside the {profile.name} workspace ({profile.workspace.text()})"
            )
        self._client = client
        self._url = rosbridge
        self._clock, self._sleep = clock, sleep
        # The limits' clock is the server's, which stamps every pose: a command's age is the age of its pose.
        limits, self._limits_where = held_limits(
            profile, limits_file, limits_mode, clock
        )
        # env.describe serves its bounds (components/manifest.py reads this attribute).
        self.command_limits = limits
        # And the rate a move streams at as the control rate: the profile's, whatever its name, which the manifest
        # cannot know (components/manifest.py reads this attribute too).
        self.control_hz = profile.rate_hz
        self._seed = int(seed)
        self._goal_given = (
            (float(goal[0]), float(goal[1])) if goal is not None else None
        )
        self._tolerance = float(tolerance)
        self._max_steps = max_steps
        # The launch seed's episode: the one env.reset without a seed starts, which the meta tells.
        self._launch = draw_episode(self._seed, profile.workspace, self._goal_given)
        self._start, self._goal = self._launch
        self._started = False
        self._clear_episode()
        self._run_start = 0
        client.subscribe(profile.pose.name, profile.pose.type)
        client.advertise(profile.cmd_vel.name, profile.cmd_vel.type)
        self._first_pose()

    def _register_rpc(self) -> None:
        super()._register_rpc()
        # No camera and no raw action space: the robot moves through its primitives only.
        for method in NOT_SERVED:
            self._rpc.pop(method, None)
            self._readonly_methods.discard(method)
        self._rpc["env.state"] = self.state
        self._rpc["env.move_ahead"] = self.move_ahead
        self._rpc["env.turn"] = self.turn
        if self._profile.navigate is not None:
            self._rpc["env.navigate_to"] = self.navigate_to
        self._rpc["env.stop_here"] = self.stop_here
        self._rpc["env.verdict"] = self.verdict
        self._readonly_methods.add("env.verdict")
        # The primitives are packages/embodied/src/primitives/manifests/<MANIFEST>.json (with pi);
        # code.api, the programs' whitelist and the startup self-check come from it.
        self._manifest_code_run(
            self.MANIFEST,
            have=self._has,
            move_m=self._code_move_m,
            begin=self._begin_run,
            finish=self._finish_run,
        )

    def _builtin_dispatch(self, method: str, args: tuple, kwargs: dict) -> Any:
        # A lost link is an unhealthy server: pi's waits and /robot-check see healthz fail.
        if method == "healthz" and not self._client.connected:
            raise RuntimeError(
                f"{self.service_name}: the rosbridge link to {self._url} is down ({self._client.down_reason})"
            )
        return super()._builtin_dispatch(method, args, kwargs)

    # ---- the contract ----

    def get_env_meta(self) -> dict:
        p, box = self._profile, self._profile.workspace
        # The launch seed's episode, whatever seed an earlier env.reset ran: pi and the MCP server reset with no
        # seed, so this is the episode they start, and what pi checks its flags against and records.
        (sx, sy, heading), goal = self._launch
        return {
            "task": "reach_goal",
            "profile": p.name,
            "profile_file": p.file,
            "profile_sha256": p.sha256,
            "rosbridge": self._url,
            "seed": self._seed,
            "start": {"x": sx, "y": sy, "heading_deg": round(math.degrees(heading), 3)},
            "goal": {"x": goal[0], "y": goal[1]},
            "goal_given": self._goal_given is not None,
            "tolerance": self._tolerance,
            "max_steps": self._max_steps,
            "instruction": self._instruction_at(goal),
            "success_doc": self._success_doc(),
            "rate_hz": p.rate_hz,
            "workspace": {"min": list(box.min), "max": list(box.max)},
            "speeds": {"linear_mps": p.linear_mps, "angular_radps": p.angular_radps},
            "topics": {"cmd_vel": p.cmd_vel.name, "pose": p.pose.name},
            "services": {"reset": p.reset.name, "teleport": p.teleport.name},
            "navigate": None if p.navigate is None else p.navigate.name,
            "real": False,
            # Which limits every velocity is held to: pi compares the file's digest with its flags.
            "limits": {"mode": self.command_limits.mode, **self.command_limits.source},
        }

    def get_task_language(self) -> str:
        return self._instruction

    def reset(self, seed: int | None = None):
        """Start an episode: the reset service, then the teleport to the seed's start (default: the launch
        seed), and the pose there. ``(observation, {seed, instruction})``."""
        seed = self._seed if seed is None else int(seed)
        self._check_link()
        p = self._profile
        start, goal = draw_episode(seed, p.workspace, self._goal_given)
        self._halt()
        self._client.call_service(
            p.reset.name, p.reset.type, {}, timeout_s=SERVICE_TIMEOUT_S
        )
        sent = self._clock()
        self._client.call_service(
            p.teleport.name,
            p.teleport.type,
            p.teleport_args(*start),
            timeout_s=SERVICE_TIMEOUT_S,
        )
        self._await_start(start, sent)
        # The episode is the new seed's once the robot stands at its start.
        self._start, self._goal = start, goal
        self._started = True
        self._clear_episode()
        return self._packet(), {"seed": seed, "instruction": self._instruction}

    def state(self) -> dict:
        """The pose (x, y in m; heading_deg counter-clockwise from +x), its age, the goal, the step count, the
        episode's flags and what the limits did."""
        return self._packet()

    def verdict(self) -> dict:
        """The episode's success: reached when the robot stopped (``stop_here``) at most the tolerance from the
        goal, never the agent's claim. ``distance_m`` is the distance where it stopped, else the latest pose's."""
        if self._distance is not None:
            distance = self._distance
        else:
            pose = self._pose()
            distance = None if pose is None else self._to_goal(pose)
        return {
            "success": self._success,
            "known": self._known,
            "source": "pose",
            "rule": f"stop_here at most {self._tolerance:g} m from the goal",
            "distance_m": None if distance is None else round(distance, 4),
            "tolerance_m": self._tolerance,
        }

    def move_ahead(self, distance: float, speed: float | None = None) -> dict:
        """Forward by ``distance`` metres along the heading the move starts with, closed loop on the pose topic, at
        ``speed`` m/s (default: the profile's), slowing over its end and holding its heading. Refused before
        anything moves: a distance out of range, a stale pose, an end point outside the workspace, a speed the
        limits refuse, a move that would take longer than ``MAX_CALL_S``."""
        self._check_live()
        distance = _amount(distance, "distance", "m", MAX_DISTANCE_M)
        if distance <= 0:
            raise ValueError(
                "distance must be above 0 m (move_ahead only goes forward)"
            )
        asked = self._speed(speed, self._profile.linear_mps, "m/s")
        start = self._fresh_pose()
        box = self._profile.workspace
        end = (
            start.x + distance * math.cos(start.heading),
            start.y + distance * math.sin(start.heading),
        )
        if not box.contains(start.x, start.y):
            raise ValueError(
                f"the robot is at ({start.x:.2f}, {start.y:.2f}), outside the workspace ({box.text()}): nothing moved"
            )
        if not box.contains(*end):
            raise ValueError(
                f"the move would end at ({end[0]:.2f}, {end[1]:.2f}), outside the workspace ({box.text()}): nothing moved"
            )
        v, _, applied = self._nominal(asked, 0.0, f"asked {asked:g} m/s")
        _short_enough(distance / v, f"{distance:g} m at {v:g} m/s")
        hold = min(HOLD_MAX_RADPS, 0.5 * self._cap("max_angular_radps", math.inf))
        c, s = math.cos(start.heading), math.sin(start.heading)

        def command(p: Pose) -> tuple[float, float] | None:
            left = distance - ((p.x - start.x) * c + (p.y - start.y) * s)
            if left <= MOVE_TOL_M:
                return None
            linear = min(v, max(MIN_LINEAR_MPS, SLOW_GAIN * left))
            angular = HOLD_GAIN * wrap(start.heading - p.heading)
            return linear, max(-hold, min(hold, angular))

        out, sent = self._stream(
            command, TIMEOUT_FACTOR * distance / v + TIMEOUT_SLACK_S, applied, True
        )
        end_pose = self._settled()
        moved = (end_pose.x - start.x) * c + (end_pose.y - start.y) * s
        return self._ran(out, {"distance_m": round(moved, 4)}, applied, sent)

    def turn(self, degrees: float, speed: float | None = None) -> dict:
        """Turn in place by ``degrees``, counter-clockwise when positive (ROS's yaw), closed loop on the pose topic,
        at ``speed`` degrees per second (default: the profile's), slowing over its end. Refused before anything
        moves: an angle out of range, a stale pose, a speed the limits refuse, a turn that would take longer than
        ``MAX_CALL_S``."""
        self._check_live()
        degrees = _amount(degrees, "degrees", "degrees", MAX_DEGREES)
        if degrees == 0:
            raise ValueError(
                "degrees must not be 0 (positive turns left, negative right)"
            )
        asked = self._speed(speed, math.degrees(self._profile.angular_radps), "deg/s")
        start = self._fresh_pose()
        target = math.radians(degrees)
        # Signed the way the stream turns, so a clamp records the yaw rate that runs: negative for a clockwise turn.
        _, signed, applied = self._nominal(
            0.0, math.copysign(math.radians(asked), target), f"asked {asked:g} deg/s"
        )
        w = abs(signed)
        _short_enough(
            abs(target) / w, f"{abs(degrees):g} degrees at {math.degrees(w):g} deg/s"
        )
        # The turn so far, unwrapped: a half turn goes the way it was asked.
        turned, last = [0.0], [start.heading]

        def command(p: Pose) -> tuple[float, float] | None:
            turned[0] += wrap(p.heading - last[0])
            last[0] = p.heading
            error = target - turned[0]
            if abs(error) <= math.radians(TURN_TOL_DEG):
                return None
            rate = min(w, max(MIN_ANGULAR_RADPS, SLOW_GAIN * abs(error)))
            return 0.0, math.copysign(rate, error)

        out, sent = self._stream(
            command, TIMEOUT_FACTOR * abs(target) / w + TIMEOUT_SLACK_S, applied, False
        )
        end_pose = self._settled()
        total = turned[0] + wrap(end_pose.heading - last[0])
        return self._ran(
            out, {"turned_deg": round(math.degrees(total), 3)}, applied, sent
        )

    def navigate_to(self, x: float, y: float, heading_deg: float | None = None) -> dict:
        """Send the navigation stack to a point of the workspace, facing ``heading_deg`` there (default: the way from
        here), and watch it drive. Refused before anything moves: a point outside the workspace, a stale pose. The goal
        is cancelled when the robot leaves the workspace, its pose goes stale or shows a speed over the limits, at a
        stop, and after ``NAVIGATE_S``; the reply says so, and whether the stack confirmed it."""
        self._check_live()
        x, y = (_coordinate(v, n) for v, n in ((x, "x"), (y, "y")))
        box = self._profile.workspace
        if not box.contains(x, y):
            raise ValueError(
                f"({x:.2f}, {y:.2f}) is outside the workspace ({box.text()}): nothing moved"
            )
        start = self._fresh_pose()
        if not box.contains(start.x, start.y):
            raise ValueError(
                f"the robot is at ({start.x:.2f}, {start.y:.2f}), outside the workspace ({box.text()}): nothing moved"
            )
        if heading_deg is None:
            heading = math.atan2(y - start.y, x - start.x)
        else:
            heading = wrap(math.radians(_coordinate(heading_deg, "heading_deg")))
        role = self._profile.navigate
        goal = self._client.send_action_goal(
            role.name, role.type, self._profile.navigate_args(x, y, heading)
        )
        try:
            out = self._watch(goal)
        except BaseException:
            # Nobody watches any more (a pose that cannot be read): the stack must not drive on.
            if self._client.connected:
                self._client.cancel_action_goal(goal)
            raise
        remaining = self._profile.remaining(self._client.action_feedback(goal))
        try:
            if out and self._client.connected:
                self._client.cancel_action_goal(goal)
            done = self._client.action_result(goal, timeout_s=CANCEL_S)
            status = done["status"] or "unknown"
            left = self._profile.remaining(done["feedback"])
            remaining = remaining if left is None else left
            # Confirmed when the stack says how it ended; a goal that arrived while it was cancelled has arrived.
            if status == "succeeded":
                out = {k: v for k, v in out.items() if k == "cancelled"}
            elif not out:
                out = {"stopped": f"navigation {status}"}
        except RosbridgeError as e:
            # The bridge refused the goal, or lost it: no stack drives.
            status = "refused"
            out = out or {"stopped": f"navigation refused: {e}"}
        except (TimeoutError, LinkDown):
            status = "unknown"
            why = out.get("stopped") or f"link down ({self._client.down_reason})"
            out = {
                **out,
                "stopped": f"{why}; the navigation stack did not confirm that it stopped",
            }
            # It may still drive: nothing else may command the robot in this episode.
            self._truncated, self._ended = True, "navigation not confirmed stopped"
        self._halt()
        end = self._settled()
        moved = {
            "distance_m": round(math.hypot(end.x - start.x, end.y - start.y), 4),
            "navigation": status,
        }
        if remaining is not None:
            moved["remaining_m"] = round(remaining, 4)
        return self._ran(out, moved, [], 0)

    def _watch(self, goal: str) -> dict:
        """Wait for the goal's result; why it must be cancelled when something is wrong first, else nothing."""
        deadline = self._clock() + NAVIGATE_S
        expiry = self._cap("command_expiry_s", math.inf)
        seen: list[Pose] = []
        while not self._client.action_done(goal):
            if self.stop_requested():
                return {"stopped": "stop", "cancelled": True}
            pose = self._pose()
            if pose is None or self._clock() - pose.stamp > expiry:
                return {"stopped": "no fresh pose"}
            if not self._profile.workspace.contains(pose.x, pose.y):
                return {"stopped": "workspace"}
            if self._clock() > deadline:
                return {"stopped": "timeout"}
            if not seen or pose.stamp > seen[-1].stamp:
                seen.append(pose)
            while len(seen) > 2 and pose.stamp - seen[1].stamp >= WATCH_S:
                seen.pop(0)
            fast = self._too_fast(seen)
            if fast:
                self._limit_counts["refused"] += 1
                return {"stopped": f"limits: {fast}"}
            self._sleep(1.0 / self._profile.rate_hz)
        return {}

    def _too_fast(self, seen: list[Pose]) -> str | None:
        """Which limit the poses of the last ``WATCH_S`` show the robot over."""
        took = seen[-1].stamp - seen[0].stamp
        if took < WATCH_S:
            return None
        gone = turned = 0.0
        for a, b in zip(seen, seen[1:]):
            gone += math.hypot(b.x - a.x, b.y - a.y)
            turned += abs(wrap(b.heading - a.heading))
        for value, key, unit in (
            (gone / took, "max_linear_mps", "m/s"),
            (turned / took, "max_angular_radps", "rad/s"),
        ):
            cap = self._cap(key, math.inf)
            if value > cap * WATCH_SLACK:
                return f"the navigation stack drives at {value:.2f} {unit}, above {key} ({cap:g} {unit})"
        return None

    def stop_here(self) -> dict:
        """End the episode where the robot is: a zero velocity, then success judged on a fresh pose. A stale pose
        is refused and the episode goes on (nothing can be judged on it)."""
        self._check_live()
        self._halt()
        pose = self._fresh_pose()
        self._distance = self._to_goal(pose)
        self._success, self._known = self._distance <= self._tolerance, True
        self._terminated, self._ended = True, "terminated"
        return {**self._packet(), "distance_m": round(self._distance, 4)}

    def close(self) -> None:
        self._halt()
        self._client.close()

    # ---- the episode ----

    @property
    def _instruction(self) -> str:
        return self._instruction_at(self._goal)

    def _instruction_at(self, goal: tuple[float, float]) -> str:
        return (
            f"Drive the robot to the goal at x {goal[0]:.2f} m, y {goal[1]:.2f} m and stop there,"
            f" within {self._tolerance:g} m of it."
        )

    def _success_doc(self) -> str:
        return (
            f"calling `stop_here` at most {self._tolerance:g} m from the goal. `stop_here` ends the episode; "
            f"the episode also ends after {self._max_steps} moves and turns, as a failure"
        )

    def _to_goal(self, pose: Pose) -> float:
        return math.hypot(pose.x - self._goal[0], pose.y - self._goal[1])

    def _clear_episode(self) -> None:
        """A fresh episode's step count, flags and limit counts."""
        self._steps = 0
        self._success = self._known = False
        self._terminated = self._truncated = False
        self._ended: str | None = None
        # Where stop_here judged the episode, m (None before it).
        self._distance: float | None = None
        # What the limits did in this episode: each motion call counts once, refused or clamped.
        self._limit_counts = {"clamped": 0, "refused": 0}

    def _packet(self) -> dict:
        pose = self._pose()
        now = self._clock()
        return {
            "state": {
                "pose": None
                if pose is None
                else {
                    "x": round(pose.x, 4),
                    "y": round(pose.y, 4),
                    "heading_deg": round(math.degrees(pose.heading), 3),
                },
                "pose_age_s": None if pose is None else round(now - pose.stamp, 3),
                "goal": {"x": self._goal[0], "y": self._goal[1]},
            },
            "env_steps": self._steps,
            "success": self._success,
            "success_known": self._known,
            "terminated": self._terminated,
            "truncated": self._truncated,
            "ended": self._ended,
            "limits": {"mode": self.command_limits.mode, **self._limit_counts},
        }

    # ---- motion ----

    def _check_link(self) -> None:
        if not self._client.connected:
            raise RuntimeError(
                f"the rosbridge link to {self._url} is down ({self._client.down_reason}): nothing moves"
            )

    def _check_live(self) -> None:
        self._check_link()
        if not self._started:
            raise ValueError("no episode yet: env.reset starts one")
        if self._ended:
            raise ValueError(f"the episode is over ({self._ended}): call finish")

    def _cap(self, key: str, default: float) -> float:
        value = self.command_limits.bounds.get(key)
        return default if value is None else float(value)

    def _speed(self, speed: Any, default: float, unit: str) -> float:
        if speed is None:
            return default
        if (
            isinstance(speed, bool)
            or not isinstance(speed, (int, float))
            or not (math.isfinite(speed) and speed > 0)
        ):
            raise ValueError(
                f"speed must be a positive number of {unit}, not {speed!r}"
            )
        return float(speed)

    def _nominal(
        self, linear: float, angular: float, asked: str
    ) -> tuple[float, float, list]:
        """The call's own velocity through the limits before anything moves: the velocity that runs and, when the
        filter clamped it, what ran with the filter's reason (``limits_applied``). A refusal is counted and raises:
        nothing moved."""
        d = self.command_limits.check_twist([linear, 0.0, 0.0], [0.0, 0.0, angular])
        if d.verdict == "refused":
            self._limit_counts["refused"] += 1
            raise ValueError(
                f"{d.reason} ({self._limits_where}; {asked}); nothing moved"
            )
        if d.verdict == "ok":
            return linear, angular, []
        lin, ang = d.command
        # Copied as floats before it runs: the record is what was sent, whatever the filter hands back later.
        ran = [float(lin[0]), float(ang[2])]
        return ran[0], ran[1], [{"index": 0, "action": ran, "reason": d.reason}]

    def _stream(
        self,
        command: Callable[[Pose], tuple[float, float] | None],
        limit_s: float,
        applied: list,
        translates: bool,
    ) -> tuple[dict, int]:
        """Send ``command(pose)`` at the profile's rate until it returns None, every velocity through the limits
        and stamped with the time its pose arrived, then a zero velocity. What ended it early (``stopped``, and
        ``cancelled`` for a stop) and how many velocities went out; a clamp of the stream joins ``applied``."""
        period = 1.0 / self._profile.rate_hz
        t0 = self._clock()
        deadline = t0 + limit_s
        out: dict = {}
        sent = tick = 0
        try:
            while True:
                if self.stop_requested():
                    out = {"stopped": "stop", "cancelled": True}
                    break
                if not self._client.connected:
                    out = {"stopped": f"link down ({self._client.down_reason})"}
                    break
                pose = self._pose()
                if pose is None:
                    out = {"stopped": "no pose"}
                    break
                if translates and not self._profile.workspace.contains(pose.x, pose.y):
                    out = {"stopped": "workspace"}
                    break
                cmd = command(pose)
                if cmd is None:
                    break
                if self._clock() > deadline:
                    out = {"stopped": "timeout"}
                    break
                d = self.command_limits.check_twist(
                    [cmd[0], 0.0, 0.0], [0.0, 0.0, cmd[1]], stamp=pose.stamp
                )
                if d.verdict == "refused":
                    self._limit_counts["refused"] += 1
                    out = {"stopped": f"limits: {d.reason}"}
                    break
                if d.verdict == "clamped":
                    lin, ang = d.command
                    cmd = (float(lin[0]), float(ang[2]))
                    # Each velocity the stream ran clamped once, with the first reason it was clamped for.
                    if not any(a["action"] == list(cmd) for a in applied):
                        applied.append(
                            {"index": 0, "action": list(cmd), "reason": d.reason}
                        )
                self._send(*cmd)
                sent += 1
                tick += 1
                self._sleep(max(0.0, t0 + tick * period - self._clock()))
        except LinkDown as e:
            out = {"stopped": f"link down ({self._client.down_reason or e})"}
        finally:
            self._halt()
        return out, sent

    def _ran(self, out: dict, moved: dict, applied: list, sent: int) -> dict:
        """A motion call's reply, after it ran: the step counted (the episode ends at --max-steps), a clamp
        counted once it sent a velocity."""
        self._steps += 1
        if applied and sent:
            self._limit_counts["clamped"] += 1
        if self._steps >= self._max_steps and not self._ended:
            self._truncated, self._ended = True, f"--max-steps {self._max_steps}"
        reply = {**self._packet(), "moved": moved, **out}
        if applied and sent:
            reply["limits_applied"] = applied
        return reply

    def _send(self, linear: float, angular: float) -> None:
        self._client.publish(
            self._profile.cmd_vel.name, self._profile.twist(linear, angular)
        )

    def _halt(self) -> None:
        """A zero velocity while the link is up. A lost link carries nothing: the robot's own command timeout stops
        it (turtlesim's after 1 s)."""
        if not self._client.connected:
            return
        try:
            self._send(0.0, 0.0)
        except LinkDown:
            pass

    def _pose(self) -> Pose | None:
        self._client.pump()
        got = self._client.latest(self._profile.pose.name)
        if got is None:
            return None
        msg, stamp = got
        x, y, heading = self._profile.pose_of(msg)
        return Pose(x, y, heading, stamp)

    def _fresh_pose(self) -> Pose:
        """The latest pose, refused when there is none or it is older than the command expiry (a frozen pose
        topic, a stopped robot driver): nothing moves on it."""
        pose = self._pose()
        topic = self._profile.pose.name
        if pose is None:
            raise ValueError(f"no pose on {topic} yet: nothing moved")
        age = self._clock() - pose.stamp
        expiry = self._cap("command_expiry_s", math.inf)
        if age > expiry:
            raise ValueError(
                f"the pose on {topic} is {age:.2f} s old, older than the command expiry ({expiry:g} s): "
                "not acting on a stale pose; nothing moved"
            )
        return pose

    def _settled(self) -> Pose:
        """The pose once the zero velocity took effect: one period after it was sent."""
        self._sleep(1.0 / self._profile.rate_hz)
        pose = self._pose()
        assert pose is not None  # a pose arrived before any motion ran
        return pose

    def _first_pose(self) -> None:
        topic = self._profile.pose.name
        deadline = self._clock() + POSE_TIMEOUT_S
        while self._pose() is None:
            self._check_link()
            if self._clock() >= deadline:
                raise RuntimeError(
                    f"no pose on {topic} within {POSE_TIMEOUT_S:g} s: is the ROS graph up behind rosbridge at "
                    f"{self._url} (setup_robostack.sh start)?"
                )
            self._sleep(POLL_S)

    def _await_start(self, start: tuple[float, float, float], after: float) -> None:
        sx, sy, sh = start
        deadline = self._clock() + POSE_TIMEOUT_S
        while True:
            pose = self._pose()
            if (
                pose is not None
                and pose.stamp >= after
                and math.hypot(pose.x - sx, pose.y - sy) <= START_TOL_M
                and abs(wrap(pose.heading - sh)) <= START_TOL_RAD
            ):
                return
            self._check_link()
            if self._clock() >= deadline:
                where = (
                    "none"
                    if pose is None
                    else f"({pose.x:.3f}, {pose.y:.3f}, {pose.heading:.3f} rad)"
                )
                raise RuntimeError(
                    f"the robot is not at the start ({sx}, {sy}, {sh} rad) {POSE_TIMEOUT_S:g} s after "
                    f"{self._profile.teleport.name}; the last pose: {where}"
                )
            self._sleep(POLL_S)

    # ---- code mode (utils/code_exec.py) ----

    def _has(self, capability: str) -> bool:
        """Whether this run has a capability a manifest entry requires: ``navigate``, of a profile with that role."""
        return capability == "navigate" and self._profile.navigate is not None

    def _code_move_m(self, method: str, kwargs: dict) -> float:
        """A program's translation for --code-max-move: a move's distance, and a navigation goal's as the crow flies
        (the way there is the stack's to choose)."""
        if method == "env.navigate_to":
            pose = self._fresh_pose()
            return math.hypot(float(kwargs["x"]) - pose.x, float(kwargs["y"]) - pose.y)
        if method != "env.move_ahead":
            return 0.0
        return abs(float(kwargs["distance"]))

    def _begin_run(self) -> None:
        self._run_start = self._steps

    def _code_steps(self) -> None:
        """No env steps here: ``_steps`` counts motion calls."""
        return None

    def _finish_run(self) -> dict:
        """The run's effect for pi: the motion calls it made, the success and the new observation; no frames
        (there is no camera)."""
        return {
            "steps": self._steps - self._run_start,
            "success": self._success,
            "obs": self._packet(),
            "frames": [],
        }


def _short_enough(seconds: float, what: str) -> None:
    """Refuse a call whose nominal duration is above ``MAX_CALL_S``, before anything moves."""
    if seconds > MAX_CALL_S:
        raise ValueError(
            f"{what} takes {seconds:.0f} s, longer than one call may take ({MAX_CALL_S:g} s): ask a shorter "
            "move or a higher speed; nothing moved"
        )


def _coordinate(value: Any, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a number, not {value!r}")
    return float(value)


def _amount(value: Any, name: str, unit: str, most: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a number of {unit}, not {value!r}")
    if abs(value) > most:
        raise ValueError(f"{name} is at most {most:g} {unit} per call, not {value:g}")
    return float(value)


def parse_goal(text: str) -> tuple[float, float] | None:
    """``--goal X,Y`` as metres (None when empty); anything else stops the start."""
    if not text.strip():
        return None
    parts = text.split(",")
    try:
        x, y = (float(v) for v in parts)
    except ValueError:
        raise SystemExit(f"--goal must be X,Y in metres, not {text!r}") from None
    if not (math.isfinite(x) and math.isfinite(y)):
        raise SystemExit(f"--goal must be finite, not {text!r}")
    return x, y


def connect(url: str) -> RosbridgeClient:
    """A client on rosbridge's websocket at ``url``, its reader thread receiving."""
    return RosbridgeClient(WebSocketTransport(url))


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="The ROS 2 bridge's env server.")
    p.add_argument("--transport", choices=["http"], default="http")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=0)
    p.add_argument(
        "--rosbridge",
        default=ROSBRIDGE_URL,
        metavar="ws://HOST:PORT",
        help="rosbridge_server's websocket; the ROS graph behind it runs outside this server",
    )
    p.add_argument(
        "--profile",
        default="turtlesim",
        help=f"a bundled profile ({', '.join(bundled())}) or the path of a profile's JSON file",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--goal",
        default="",
        metavar="X,Y",
        help="the goal in metres of the pose's frame (default: drawn from the seed)",
    )
    p.add_argument(
        "--tolerance",
        type=float,
        default=TOLERANCE_M,
        help="success: stop_here at most this many metres from the goal",
    )
    p.add_argument(
        "--max-steps",
        type=int,
        default=MAX_STEPS,
        help="end the episode after this many moves and turns",
    )
    p.add_argument(
        "--limits",
        default="",
        metavar="FILE",
        help="hold every velocity to these limits instead of the profile's (components/limits.py: max_linear_mps, "
        "max_angular_radps, command_expiry_s, each cap at least the profile's default speed; YAML, or JSON when "
        "FILE ends in .json)",
    )
    p.add_argument(
        "--limits-mode",
        choices=LIMIT_MODES,
        default="refuse",
        help="a velocity outside the limits: refuse (the default: the call fails and nothing moves) or clamp (it "
        "runs at the limit)",
    )
    p.add_argument(
        "--parent-watch",
        action="store_true",
        help="watch parent process via stdin pipe and exit when it dies",
    )
    args = p.parse_args(argv)
    try:
        profile = load_profile(args.profile)
    except ValueError as e:
        raise SystemExit(f"--profile: {e}") from None
    goal = parse_goal(args.goal)
    # A limits file the server refuses stops the start before rosbridge is reached, so no link opens for it; the
    # facade reads the file again and checks what it holds the same way.
    try:
        held_limits(profile, args.limits, args.limits_mode, time.monotonic)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    try:
        client = connect(args.rosbridge)
    except (LinkDown, ValueError, ImportError) as e:
        raise SystemExit(f"--rosbridge: {e}") from None
    try:
        facade = Ros2BridgeFacade(
            client=client,
            profile=profile,
            rosbridge=args.rosbridge,
            seed=args.seed,
            goal=goal,
            tolerance=args.tolerance,
            max_steps=args.max_steps,
            limits_file=args.limits,
            limits_mode=args.limits_mode,
        )
    except ValueError as e:
        client.close()
        raise SystemExit(str(e)) from None
    except BaseException:
        client.close()
        raise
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
