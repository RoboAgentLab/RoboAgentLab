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

"""An in-process rosbridge in front of turtlesim, for the ROS 2 bridge's tests: no ROS, no websocket.

:class:`FakeRosbridge` is the far end of the client's transport (robots/ros2_bridge/rosbridge.py ``Transport``). It
answers ``advertise``, ``subscribe``, ``publish``, ``call_service``, ``send_action_goal`` and
``cancel_action_goal`` as rosbridge_server does, in front of :class:`Turtlesim`, a model of turtlesim's turtle1
written from turtlesim's documented behaviour: a unicycle updated every 16 ms (62.5 Hz) in an 11.09 m square arena
whose walls stop it, a velocity that lapses 1 s after the last ``cmd_vel``, the pose published at every update,
``/reset`` (turtle1 back at the centre, facing +x) and ``/turtle1/teleport_absolute``, and the
``/turtle1/rotate_absolute`` action. ``/navigate_to_pose`` stands for a navigation stack (Nav2's NavigateToPose): it
turns the turtle to the goal, drives it there at ``Turtlesim.nav_speed`` and turns it to the goal's heading. Time is the test's :class:`Clock`: a receive steps the model up to it, so a
test that sleeps on its clock moves the turtle. Knobs make the graph misbehave: ``freeze_pose`` (the pose stops),
``silent`` (services or actions that never answer), ``failing`` (services answered with an error status),
:meth:`FakeRosbridge.drop` (the link is lost) and :meth:`FakeRosbridge.inject` (any message, a stale reply among
them).
"""

from __future__ import annotations

import heapq
import json
import math
from collections.abc import Callable

from pi_embodied_services.robots.ros2_bridge.rosbridge import LinkDown

#: turtlesim's update period, s; its arena's side, m (499 px at 45 px per metre); its command timeout, s.
DT, ARENA_M, CMD_TIMEOUT_S = 0.016, 499 / 45, 1.0
CENTRE = ARENA_M / 2
#: What turtlesim's topics, services and actions carry.
TYPES = {
    "/turtle1/cmd_vel": "geometry_msgs/msg/Twist",
    "/turtle1/pose": "turtlesim/msg/Pose",
    "/reset": "std_srvs/srv/Empty",
    "/turtle1/teleport_absolute": "turtlesim/srv/TeleportAbsolute",
    "/turtle1/rotate_absolute": "turtlesim/action/RotateAbsolute",
    "/navigate_to_pose": "nav2_msgs/action/NavigateToPose",
}
SERVICES = ("/reset", "/turtle1/teleport_absolute")


class Clock:
    """A test's monotonic clock: ``sleep`` moves it on and runs what was scheduled up to the new time."""

    def __init__(self, t: float = 1000.0):
        self.t = t
        self._at: list[tuple[float, int, Callable[[], None]]] = []
        self._n = 0

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        end = self.t + max(0.0, float(s))
        while self._at and self._at[0][0] <= end:
            when, _, fn = heapq.heappop(self._at)
            self.t = max(self.t, when)
            fn()
        self.t = end

    def after(self, dt: float, fn: Callable[[], None]) -> None:
        """Run ``fn`` once the clock passes ``dt`` from now (inside a sleep)."""
        self._n += 1
        heapq.heappush(self._at, (self.t + dt, self._n, fn))


def _wrap(a: float) -> float:
    # turtlesim keeps its orientation in (-pi, pi].
    return a - 2 * math.pi * math.floor((a + math.pi) / (2 * math.pi))


class Turtlesim:
    """turtle1: its pose, its commanded velocity and when that came, stepped on the clock."""

    def __init__(self, clock: Clock):
        self.clock = clock
        self.t = clock()
        self.respawn()

    def respawn(self) -> None:
        self.x = self.y = CENTRE
        self.theta = 0.0
        self.linear = self.angular = 0.0
        self.commanded = -math.inf
        self.rotation: dict | None = None
        self.nav: dict | None = None

    #: How fast the navigation stack drives (m/s) and turns (rad/s).
    nav_speed, nav_turn = 0.5, 1.0

    def _navigate(self) -> None:
        """One update of the navigation stack: turn to the way, drive, turn to the goal's heading."""
        g = self.nav
        dx, dy = g["x"] - self.x, g["y"] - self.y
        left = g["remaining"] = math.hypot(dx, dy)
        want = g["heading"] if left < 0.02 else math.atan2(dy, dx)
        off = _wrap(want - self.theta)
        self.commanded, self.linear, self.angular = self.t, 0.0, 0.0
        if abs(off) > 0.02:
            self.angular = math.copysign(self.nav_turn, off)
        elif left < 0.02:
            g["arrived"] = True
        else:
            self.linear = self.nav_speed

    def command(self, linear: float, angular: float) -> None:
        self.linear, self.angular, self.commanded = linear, angular, self.clock()
        # A velocity command ends a rotate_absolute goal, as in turtlesim.
        if self.rotation is not None:
            self.rotation["aborted"] = True

    def step_to(self, now: float, on_update: Callable[[], None]) -> None:
        while self.t + DT <= now + 1e-12:
            self.t += DT
            if self.t - self.commanded > CMD_TIMEOUT_S:
                self.linear = self.angular = 0.0
            if self.nav is not None:
                self._navigate()
            angular = self.angular
            if self.rotation is not None and not self.rotation.get("aborted"):
                left = _wrap(self.rotation["theta"] - self.theta)
                self.rotation["remaining"] = left
                angular = 0.0 if abs(left) < 0.02 else math.copysign(1.0, left)
            self.theta = _wrap(self.theta + angular * DT)
            x = self.x + math.cos(self.theta) * self.linear * DT
            y = self.y + math.sin(self.theta) * self.linear * DT
            # The walls stop the turtle where it meets them.
            self.x, self.y = min(max(x, 0.0), ARENA_M), min(max(y, 0.0), ARENA_M)
            on_update()

    def pose(self) -> dict:
        return {
            "x": self.x,
            "y": self.y,
            "theta": self.theta,
            "linear_velocity": self.linear,
            "angular_velocity": self.angular,
        }


class FakeRosbridge:
    """rosbridge_server with turtlesim behind it, as a client's transport."""

    def __init__(self, clock: Clock, sim: Turtlesim | None = None):
        self.clock = clock
        self.sim = sim or Turtlesim(clock)
        self.out: list[dict] = []
        #: Every operation the client sent, in order.
        self.received: list[dict] = []
        #: Every velocity published on cmd_vel: (time, linear.x, angular.z).
        self.twists: list[tuple[float, float, float]] = []
        #: Service calls, by service: their arguments.
        self.calls: dict[str, list[dict]] = {}
        self.subscribed: dict[str, str] = {}
        self.advertised: dict[str, str] = {}
        self.freeze_pose = False
        self.silent: set[str] = set()
        #: Navigation goals, as they came; what the stack says of the next one instead of driving (a status).
        self.nav_goals: list[dict] = []
        self.nav_status: int | None = None
        #: Whether the stack hears a cancellation.
        self.deaf = False
        #: Services answered with an error status instead of a response, by service: the status text.
        self.failing: dict[str, str] = {}
        self.closed = False
        self._down: str | None = None
        self._pose_due = False
        self._goals: dict[str, dict] = {}

    # ---- knobs ----

    def drop(self, why: str = "connection reset") -> None:
        """The link is lost: every send and receive from now on raises."""
        self._down = why

    def inject(self, msg: dict) -> None:
        """Queue ``msg`` for the client, as if rosbridge sent it."""
        self.out.append(msg)

    # ---- the transport ----

    def send(self, text: str) -> None:
        if self._down:
            raise LinkDown(self._down)
        msg = json.loads(text)
        self.received.append(msg)
        self._advance()
        op = msg["op"]
        if op == "advertise":
            self.advertised[msg["topic"]] = msg["type"]
        elif op == "subscribe":
            want = TYPES.get(msg["topic"])
            if want is not None and msg["type"] != want:
                self._status(
                    msg.get("id"), f"{msg['topic']} is a {want}, not a {msg['type']}"
                )
            else:
                self.subscribed[msg["topic"]] = msg["type"]
        elif op == "unsubscribe":
            self.subscribed.pop(msg["topic"], None)
        elif op == "unadvertise":
            self.advertised.pop(msg["topic"], None)
        elif op == "publish":
            if msg["topic"] == "/turtle1/cmd_vel":
                m = msg["msg"]
                linear = m.get("linear", {}).get("x", 0.0)
                angular = m.get("angular", {}).get("z", 0.0)
                self.twists.append((self.clock(), linear, angular))
                self.sim.command(linear, angular)
        elif op == "call_service":
            self._service(msg)
        elif op == "send_action_goal":
            self._goal(msg)
        elif op == "cancel_action_goal":
            g = self._goals.get(msg["id"])
            if g is not None and not self.deaf:
                self._result(msg["id"], g, status=5)

    def receive(self, timeout: float) -> str | None:
        if self._down:
            raise LinkDown(self._down)
        self._advance()
        if (
            self._pose_due
            and "/turtle1/pose" in self.subscribed
            and not self.freeze_pose
        ):
            # rosbridge's queue_length 1: a slow client gets the newest pose, not a backlog.
            self.out.append(
                {"op": "publish", "topic": "/turtle1/pose", "msg": self.sim.pose()}
            )
        self._pose_due = False
        return json.dumps(self.out.pop(0)) if self.out else None

    def close(self) -> None:
        self.closed = True

    # ---- the graph ----

    def _advance(self) -> None:
        self.sim.step_to(self.clock(), self._updated)

    def _updated(self) -> None:
        self._pose_due = True
        for goal_id, g in list(self._goals.items()):
            if self.sim.nav is g:
                if g.get("arrived"):
                    self._result(goal_id, g, status=4)
                elif g["feedback"]:
                    values = {"distance_remaining": g["remaining"]}
                    self.out.append(
                        {
                            "op": "action_feedback",
                            "id": goal_id,
                            "action": g["action"],
                            "values": values,
                        }
                    )
                continue
            rot = self.sim.rotation
            if rot is not g:
                continue
            if g.get("aborted"):
                self._result(goal_id, g, status=6)
            elif abs(g.get("remaining", math.inf)) < 0.02:
                self._result(goal_id, g, status=4)
            elif g["feedback"]:
                self.out.append(
                    {
                        "op": "action_feedback",
                        "id": goal_id,
                        "action": g["action"],
                        "values": {"remaining": g.get("remaining")},
                    }
                )

    def _status(self, request_id, text: str) -> None:
        self.out.append(
            {"op": "status", "level": "error", "msg": text, "id": request_id}
        )

    def _service(self, msg: dict) -> None:
        name, args = msg["service"], msg.get("args", {})
        self.calls.setdefault(name, []).append(args)
        if name in self.silent:
            return
        if name in self.failing:
            self._status(msg["id"], self.failing[name])
            return
        if name not in SERVICES:
            self.out.append(
                {
                    "op": "service_response",
                    "id": msg["id"],
                    "service": name,
                    "values": f"Service {name} does not exist",
                    "result": False,
                }
            )
            return
        if name == "/reset":
            self.sim.respawn()
        else:
            self.sim.x, self.sim.y = (
                float(args.get("x", 0.0)),
                float(args.get("y", 0.0)),
            )
            self.sim.theta = _wrap(float(args.get("theta", 0.0)))
        self._pose_due = True
        self.out.append(
            {
                "op": "service_response",
                "id": msg["id"],
                "service": name,
                "values": {},
                "result": True,
            }
        )

    def _goal(self, msg: dict) -> None:
        if msg["action"] in self.silent:
            return
        if msg["action"] in self.failing:
            self._status(msg["id"], self.failing[msg["action"]])
            return
        if msg["action"] == "/navigate_to_pose":
            assert msg["action_type"] == TYPES["/navigate_to_pose"]
            pose = msg["args"]["pose"]["pose"]
            q = pose["orientation"]
            g = {
                "action": msg["action"],
                "start": self.sim.theta,
                "feedback": bool(msg.get("feedback")),
                "remaining": math.inf,
                **pose["position"],
                "heading": 2 * math.atan2(q["z"], q["w"]),
            }
            self.nav_goals.append(msg["args"])
            self._goals[msg["id"]] = g
            if self.nav_status is None:
                self.sim.nav = g
            else:
                self._result(msg["id"], g, status=self.nav_status)
            return
        g = {
            "action": msg["action"],
            "theta": float(msg.get("args", {}).get("theta", 0.0)),
            "start": self.sim.theta,
            "feedback": bool(msg.get("feedback")),
        }
        self._goals[msg["id"]] = g
        self.sim.rotation = g

    def _result(self, goal_id: str, g: dict, *, status: int) -> None:
        self._goals.pop(goal_id, None)
        if self.sim.rotation is g:
            self.sim.rotation = None
        if self.sim.nav is g:
            self.sim.nav = None
            self.sim.linear = self.sim.angular = 0.0
        self.out.append(
            {
                "op": "action_result",
                "id": goal_id,
                "action": g["action"],
                "values": {"delta": _wrap(self.sim.theta - g["start"])},
                "status": status,
                "result": status == 4,
            }
        )
