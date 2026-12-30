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

"""A rosbridge v2 client over an injected transport (env/ros2-bridge).

rosbridge_suite's server speaks JSON operations over a websocket. This client uses the ones a robot behind the env
contract needs:

- ``advertise`` and ``publish`` on a topic;
- ``subscribe`` to a topic, keeping its latest message with the time the client received it on the client's clock
  (monotonic unless one is injected), so a caller tells a fresh pose from a frozen one by its age;
- ``call_service``, and ``send_action_goal`` / ``cancel_action_goal``: each reply is matched to its request by the
  id the request carried, and every wait has a timeout. A reply that arrives after its wait gave up is dropped, so
  it never answers a later request.

Interface names are ROS 2's (``pkg/msg/Type``, ``pkg/srv/Type``, ``pkg/action/Type``). A ROS 1 name (``pkg/Type``)
is refused before anything is sent, so a profile written for a ROS 1 graph fails when it loads, not on the wire.

The transport is a narrow interface (:class:`Transport`: send one JSON text, receive one or None once the timeout
passes, close), so a test drives the client against an in-process graph (services/tests/fake_rosbridge.py). The
real one, :class:`WebSocketTransport`, is a thin layer over ``websockets`` (the services' ``ros2-bridge`` extra),
imported only when it connects. A transport that loses its link raises :class:`LinkDown`: from then on the client
is down (:attr:`RosbridgeClient.connected` is false) and every call raises it; nothing reconnects behind the
caller's back.

The operations are written from rosbridge's protocol specification (ROSBRIDGE_PROTOCOL.md in rosbridge_suite);
no client's code is copied.
"""

from __future__ import annotations

import inspect
import itertools
import json
import math
import re
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from pi_embodied_services.utils.logging import get_logger

logger = get_logger("ros2_bridge")

#: The kinds of ROS 2 interface: a topic's message, a service, an action.
KINDS = ("msg", "srv", "action")
_INTERFACE = re.compile(r"^([a-z][a-z0-9_]*)/(msg|srv|action)/([A-Z][A-Za-z0-9]*)$")
_ROS1 = re.compile(r"^([A-Za-z][A-Za-z0-9_]*)/([A-Z][A-Za-z0-9]*)$")
#: An absolute ROS 2 name of a topic, a service or an action (``/turtle1/cmd_vel``).
_NAME = re.compile(r"^(/[A-Za-z_][A-Za-z0-9_]*)+$")
#: How long a wait sleeps between looks at the transport when no reader thread receives for it, s.
POLL_S = 0.005
#: How long the reader thread's receive blocks before it looks whether the client closed, s.
READ_S = 0.1
#: The largest message the websocket accepts, bytes: a camera frame as JSON fits.
MAX_MESSAGE = 16 * 2**20
#: An action result's status (action_msgs/msg/GoalStatus), in words.
GOAL_STATUS = {
    0: "unknown",
    1: "accepted",
    2: "executing",
    3: "canceling",
    4: "succeeded",
    5: "canceled",
    6: "aborted",
}


class LinkDown(ConnectionError):
    """The link to rosbridge is lost, or was never up: nothing is sent or received any more."""


class RosbridgeError(RuntimeError):
    """rosbridge answered a request with a failure: a service call's ``result: false``, or an error status that
    names the request's id."""


def interface(name: Any, kind: str, where: str = "the type") -> str:
    """``name`` when it is a ROS 2 interface name of ``kind`` (``msg``, ``srv`` or ``action``), else ValueError
    with the reason."""
    if kind not in KINDS:
        raise ValueError(
            f"an interface kind is one of {', '.join(KINDS)}, not {kind!r}"
        )
    if not isinstance(name, str) or not name:
        raise ValueError(
            f"{where} must be a ROS 2 {kind} type (pkg/{kind}/Type), not {name!r}"
        )
    m = _INTERFACE.match(name)
    if m is None:
        old = _ROS1.match(name)
        if old:
            raise ValueError(
                f"{where} {name!r} is a ROS 1 name; ROS 2 names it {old.group(1)}/{kind}/{old.group(2)}"
            )
        raise ValueError(
            f"{where} {name!r} is not a ROS 2 {kind} type (pkg/{kind}/Type)"
        )
    if m.group(2) != kind:
        raise ValueError(
            f"{where} {name!r} is {_a(m.group(2))} type where {_a(kind)} type belongs (pkg/{kind}/Type)"
        )
    return name


def _a(kind: str) -> str:
    return f"an {kind}" if kind[0] in "aeiou" else f"a {kind}"


def ros_name(name: Any, where: str = "the name") -> str:
    """``name`` when it is an absolute ROS 2 topic, service or action name (``/turtle1/cmd_vel``), else
    ValueError: a relative name would resolve against a namespace this client does not know."""
    if not isinstance(name, str) or not _NAME.match(name):
        raise ValueError(
            f"{where} must be an absolute ROS 2 name such as /turtle1/cmd_vel, not {name!r}"
        )
    return name


class Transport(Protocol):
    """One rosbridge connection, JSON texts each way. ``receive`` returns None once ``timeout`` (s) passes with
    nothing; ``send`` and ``receive`` raise :class:`LinkDown` once the link is lost."""

    def send(self, text: str) -> None: ...

    def receive(self, timeout: float) -> str | None: ...

    def close(self) -> None: ...


@dataclass
class _Pending:
    """A request waiting for its reply: a service call or an action goal."""

    op: str
    name: str
    done: bool = False
    values: Any = None
    status: int | None = None
    result: bool | None = None
    error: str | None = None
    feedback: Any = None


class RosbridgeClient:
    """A rosbridge v2 client over ``transport``. With ``threaded`` (the default) a reader thread receives every
    message as it arrives, so a message's receipt time is when it came; without it, :meth:`pump` and the waits
    receive on the caller's thread (a test's fake graph, which runs on the test's clock and ``sleep``)."""

    def __init__(
        self,
        transport: Transport,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        threaded: bool = True,
        prefix: str = "pi-embodied",
    ):
        self._transport = transport
        self._clock = clock
        self._sleep = sleep
        self._threaded = threaded
        self._prefix = prefix
        self._ids = itertools.count(1)
        self._cond = threading.Condition()
        # Topic -> (message, the client clock's time it arrived); swapped whole under the lock.
        self._latest: dict[str, tuple[dict, float]] = {}
        self._subscribed: dict[str, str] = {}
        self._advertised: dict[str, str] = {}
        self._pending: dict[str, _Pending] = {}
        self._down: str | None = None
        self._closing = False
        #: The last status message that named no pending request (rosbridge's warnings and errors).
        self.last_status: dict | None = None
        self._reader: threading.Thread | None = None
        if threaded:
            self._reader = threading.Thread(
                target=self._read_loop, name="rosbridge-reader", daemon=True
            )
            self._reader.start()

    # ---- the link ----

    @property
    def connected(self) -> bool:
        """Whether the link is up: false for good once the transport lost it or the client closed."""
        return self._down is None

    @property
    def down_reason(self) -> str | None:
        """Why the link is down (None while it is up)."""
        return self._down

    def pump(self) -> None:
        """Receive what has arrived, without waiting. A no-op with a reader thread, which receives on its own."""
        if self._threaded:
            return
        while self._receive_one(0.0):
            pass

    def close(self) -> None:
        """Unsubscribe and unadvertise (best effort), then close the transport and stop the reader."""
        if self._closing:
            return
        self._closing = True
        if self._down is None:
            for topic in list(self._subscribed):
                self._try_send({"op": "unsubscribe", "topic": topic})
            for topic in list(self._advertised):
                self._try_send({"op": "unadvertise", "topic": topic})
        self._mark_down("the client closed")
        try:
            self._transport.close()
        except Exception as e:  # noqa: BLE001 - a broken link closes as well as it can
            logger.debug("closing the rosbridge transport: %s", e)
        if self._reader is not None and self._reader is not threading.current_thread():
            self._reader.join(timeout=2 * READ_S + 1.0)

    # ---- topics ----

    def advertise(self, topic: str, type_: str) -> None:
        """Announce that this client publishes ``topic`` with messages of ``type_``."""
        ros_name(topic, "the topic")
        interface(type_, "msg", f"the type of {topic}")
        self._send(
            {
                "op": "advertise",
                "id": self._id("advertise"),
                "topic": topic,
                "type": type_,
            }
        )
        self._advertised[topic] = type_

    def publish(self, topic: str, msg: Mapping[str, Any]) -> None:
        """Publish ``msg`` on an advertised ``topic``. A number that is not finite is refused, never sent."""
        if topic not in self._advertised:
            raise ValueError(f"{topic} is not advertised: advertise it first")
        _check_finite(msg, topic)
        self._send({"op": "publish", "topic": topic, "msg": dict(msg)})

    def subscribe(
        self, topic: str, type_: str, *, throttle_ms: int = 0, queue_length: int = 1
    ) -> None:
        """Receive ``topic``; :meth:`latest` keeps its newest message. ``queue_length`` 1 asks rosbridge to drop
        all but the newest message when the client falls behind (a pose stream is read, not replayed)."""
        ros_name(topic, "the topic")
        interface(type_, "msg", f"the type of {topic}")
        self._send(
            {
                "op": "subscribe",
                "id": self._id("subscribe"),
                "topic": topic,
                "type": type_,
                "throttle_rate": int(throttle_ms),
                "queue_length": int(queue_length),
            }
        )
        self._subscribed[topic] = type_

    def latest(self, topic: str) -> tuple[dict, float] | None:
        """The newest message of a subscribed ``topic`` and the time it arrived (the client's clock), or None
        before the first."""
        with self._cond:
            return self._latest.get(topic)

    # ---- services and actions ----

    def call_service(
        self,
        service: str,
        type_: str,
        args: Mapping[str, Any] | None = None,
        *,
        timeout_s: float,
    ) -> Any:
        """Call ``service`` and return its response's values. A ``result: false`` response or an error status
        for the call raises :class:`RosbridgeError`; no response within ``timeout_s`` raises TimeoutError and
        a late one is dropped."""
        ros_name(service, "the service")
        interface(type_, "srv", f"the type of {service}")
        request_id = self._id("call_service")
        self._expect(request_id, "call_service", service)
        msg = {
            "op": "call_service",
            "id": request_id,
            "service": service,
            "type": type_,
            "args": dict(args or {}),
        }
        self._request(request_id, msg)
        p = self._wait(request_id, timeout_s, f"the service {service}")
        if p.error is not None:
            raise RosbridgeError(f"{service}: {p.error}")
        return p.values

    def send_action_goal(
        self,
        action: str,
        type_: str,
        args: Mapping[str, Any] | None = None,
        *,
        feedback: bool = True,
    ) -> str:
        """Send a goal to ``action`` and return its id, for :meth:`action_result`, :meth:`action_feedback` and
        :meth:`cancel_action_goal`."""
        ros_name(action, "the action")
        interface(type_, "action", f"the type of {action}")
        goal_id = self._id("send_action_goal")
        self._expect(goal_id, "send_action_goal", action)
        self._request(
            goal_id,
            {
                "op": "send_action_goal",
                "id": goal_id,
                "action": action,
                "action_type": type_,
                "args": dict(args or {}),
                "feedback": bool(feedback),
            },
        )
        return goal_id

    def action_feedback(self, goal_id: str) -> Any:
        """The goal's latest feedback values (None before any)."""
        self.pump()
        with self._cond:
            p = self._pending.get(goal_id)
            return None if p is None else p.feedback

    def action_done(self, goal_id: str) -> bool:
        """Whether the goal's result is there (or the link is lost), so that :meth:`action_result` does not wait."""
        self.pump()
        with self._cond:
            p = self._pending.get(goal_id)
            return p is None or p.done or self._down is not None

    def action_result(self, goal_id: str, *, timeout_s: float) -> dict:
        """Wait for the goal's result: ``values``, ``status`` (in words), ``result`` (rosbridge's success flag)
        and the last ``feedback``. No result within ``timeout_s`` cancels the goal and raises TimeoutError: a
        goal nobody waits for any more does not keep running. An error status for the goal raises
        :class:`RosbridgeError`."""
        with self._cond:
            p = self._pending.get(goal_id)
            action = p.name if p is not None else None
        if action is None:
            raise ValueError(f"no goal {goal_id} is waiting for its result")
        try:
            p = self._wait(goal_id, timeout_s, f"the action {action}")
        except TimeoutError:
            self._try_send(
                {"op": "cancel_action_goal", "id": goal_id, "action": action}
            )
            raise TimeoutError(
                f"the action {action}: no result in {timeout_s:g} s; the goal was cancelled"
            ) from None
        if p.error is not None:
            raise RosbridgeError(f"{action}: {p.error}")
        return {
            "values": p.values,
            "status": GOAL_STATUS.get(p.status, f"status {p.status}")
            if p.status is not None
            else None,
            "result": p.result,
            "feedback": p.feedback,
        }

    def cancel_action_goal(self, goal_id: str) -> None:
        """Ask rosbridge to cancel the goal; its result (status ``canceled``) still comes to
        :meth:`action_result`."""
        with self._cond:
            p = self._pending.get(goal_id)
        if p is None:
            raise ValueError(f"no goal {goal_id} is in flight")
        self._send({"op": "cancel_action_goal", "id": goal_id, "action": p.name})

    # ---- internals ----

    def _id(self, op: str) -> str:
        return f"{self._prefix}:{op}:{next(self._ids)}"

    def _expect(self, request_id: str, op: str, name: str) -> None:
        # Registered before the request leaves, so a reply that comes at once finds its request.
        with self._cond:
            self._pending[request_id] = _Pending(op=op, name=name)

    def _request(self, request_id: str, msg: dict) -> None:
        try:
            self._send(msg)
        except BaseException:
            with self._cond:
                self._pending.pop(request_id, None)
            raise

    def _wait(self, request_id: str, timeout_s: float, what: str) -> _Pending:
        """The request once its reply came; a timeout or a lost link forgets the request, so a late reply is
        dropped."""
        if not (isinstance(timeout_s, (int, float)) and timeout_s > 0):
            raise ValueError(
                f"a timeout is a positive number of seconds, not {timeout_s!r}"
            )
        deadline = self._clock() + float(timeout_s)
        while True:
            with self._cond:
                p = self._pending[request_id]
                if p.done:
                    del self._pending[request_id]
                    return p
                if self._down is not None:
                    del self._pending[request_id]
                    raise LinkDown(f"{what}: the rosbridge link is down ({self._down})")
                left = deadline - self._clock()
                if left <= 0:
                    del self._pending[request_id]
                    raise TimeoutError(f"{what}: no reply in {timeout_s:g} s")
                if self._threaded:
                    self._cond.wait(min(left, READ_S))
                    continue
            if not self._receive_one(0.0):
                self._sleep(POLL_S)

    def _send(self, msg: dict) -> None:
        if self._down is not None:
            raise LinkDown(f"the rosbridge link is down ({self._down})")
        # allow_nan=False: JSON has no NaN, and a velocity that is not a number must never reach a robot.
        text = json.dumps(msg, allow_nan=False)
        try:
            self._transport.send(text)
        except LinkDown as e:
            self._mark_down(str(e))
            raise
        except OSError as e:
            self._mark_down(f"send failed: {e}")
            raise LinkDown(f"the rosbridge link is down ({self._down})") from None

    def _try_send(self, msg: dict) -> None:
        try:
            self._send(msg)
        except (LinkDown, ValueError) as e:
            logger.debug("rosbridge %s not sent: %s", msg.get("op"), e)

    def _mark_down(self, reason: str) -> None:
        with self._cond:
            if self._down is None:
                self._down = reason
                if not self._closing:
                    logger.warning("rosbridge link down: %s", reason)
            self._cond.notify_all()

    def _read_loop(self) -> None:
        while self._down is None and not self._closing:
            self._receive_one(READ_S)

    def _receive_one(self, timeout: float) -> bool:
        """Receive and handle one message; False when none came in ``timeout`` or the link is down."""
        if self._down is not None:
            return False
        try:
            text = self._transport.receive(timeout)
        except LinkDown as e:
            self._mark_down(str(e))
            return False
        except OSError as e:
            self._mark_down(f"receive failed: {e}")
            return False
        if text is None:
            return False
        try:
            msg = json.loads(text)
        except json.JSONDecodeError:
            logger.warning("rosbridge sent a message that is not JSON: %.80s", text)
            return True
        if isinstance(msg, dict):
            self._handle(msg)
        return True

    def _handle(self, msg: dict) -> None:
        op = msg.get("op")
        with self._cond:
            if op == "publish":
                topic = msg.get("topic")
                if topic in self._subscribed and isinstance(msg.get("msg"), dict):
                    # Stamped on receipt: the age a caller reads is how long ago this client got it.
                    self._latest[topic] = (msg["msg"], self._clock())
            elif op in ("service_response", "action_feedback", "action_result"):
                p = self._pending.get(msg.get("id"))
                if p is None:
                    # A reply for a request that gave up (or never was): it answers nothing now.
                    logger.debug("rosbridge %s for no pending id %s", op, msg.get("id"))
                elif op == "action_feedback":
                    if p.op == "send_action_goal":
                        p.feedback = msg.get("values")
                elif (op == "service_response") != (p.op == "call_service"):
                    logger.debug("rosbridge %s for the %s %s", op, p.op, msg.get("id"))
                else:
                    p.done = True
                    p.values = msg.get("values")
                    p.result = msg.get("result")
                    if op == "action_result":
                        status = msg.get("status")
                        p.status = status if isinstance(status, int) else None
                    elif p.result is False:
                        # A failed call's values are rosbridge's message, not the service's response.
                        p.error = str(p.values) if p.values else "the call failed"
            elif op == "status":
                p = self._pending.get(msg.get("id"))
                if p is not None and msg.get("level") == "error":
                    p.done, p.error = True, str(msg.get("msg") or "an error status")
                else:
                    self.last_status = msg
                    if msg.get("level") in ("error", "warning"):
                        logger.warning(
                            "rosbridge %s: %s", msg.get("level"), msg.get("msg")
                        )
            self._cond.notify_all()


def _check_finite(value: Any, where: str) -> None:
    if isinstance(value, Mapping):
        for k, v in value.items():
            _check_finite(v, f"{where}.{k}")
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            _check_finite(v, f"{where}[{i}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{where} is {value}: not sent")


def _require_websockets() -> tuple[Any, Any]:
    """websockets' synchronous ``connect`` and its ``ConnectionClosed``, with an actionable error if missing."""
    try:
        from websockets.exceptions import ConnectionClosed
        from websockets.sync.client import connect
    except ImportError as exc:
        raise ImportError(
            "the ROS 2 bridge reaches rosbridge through the websockets package, which this Python lacks: "
            "install the services' ros2-bridge extra (services/setup.sh ros2-bridge)"
        ) from exc
    return connect, ConnectionClosed


class WebSocketTransport:
    """rosbridge_server's websocket (``ws://host:port``, its ``rosbridge_websocket`` node) through the
    synchronous client of ``websockets``, connected directly whatever proxy the environment names. One reader (the
    client's thread) and one writer may use it at once."""

    def __init__(self, url: str, *, open_timeout: float = 10.0):
        if not isinstance(url, str) or not re.match(r"^wss?://[^/\s]+", url):
            raise ValueError(
                f"the rosbridge URL must be ws://HOST:PORT (or wss://), not {url!r}"
            )
        connect, self._closed = _require_websockets()
        self.url = url
        # A robot service is never reached through a proxy (infra/rpc.ts, utils/rpc/http_rpc.py): websockets 15 and
        # later take http_proxy, https_proxy and the like from the environment unless proxy=None says not to. 14 has
        # no such parameter and always connects directly.
        direct = (
            {"proxy": None} if "proxy" in inspect.signature(connect).parameters else {}
        )
        try:
            conn = connect(
                url, open_timeout=open_timeout, max_size=MAX_MESSAGE, **direct
            )
        except Exception as e:  # noqa: BLE001 - refused, unreachable, a failed handshake: the link is not up
            raise LinkDown(
                f"cannot reach rosbridge at {url}: {type(e).__name__}: {e}"
            ) from None
        # Entered as its context manager (websockets 17 deprecates a connection used without one); close() leaves
        # it.
        self._ws = conn.__enter__()

    def send(self, text: str) -> None:
        try:
            self._ws.send(text)
        except self._closed as e:
            raise LinkDown(f"rosbridge closed the connection ({e})") from None
        except OSError as e:
            raise LinkDown(f"the connection to rosbridge failed ({e})") from None

    def receive(self, timeout: float) -> str | None:
        try:
            m = self._ws.recv(timeout=timeout)
        except TimeoutError:
            return None
        except self._closed as e:
            raise LinkDown(f"rosbridge closed the connection ({e})") from None
        except OSError as e:
            raise LinkDown(f"the connection to rosbridge failed ({e})") from None
        # The client asks for JSON only; a binary frame would hold the same text.
        return m.decode("utf-8", "replace") if isinstance(m, bytes) else m

    def close(self) -> None:
        self._ws.close()
