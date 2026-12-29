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

"""A task of an MSP service behind the gym bridge.

MSP (Model Simulation Protocol, a draft of the Open X-Simulation Scene project) is a set of MCP tools over stdio
that runs a simulation task in the simulator its authors wrote it for: ``start_run`` (with ``controller="agent"``
the caller supplies the actions), ``get_run``, ``observe``, ``describe_sensors``, ``read_sensors``, ``step`` and
``close_run``. The service owns the simulator, wherever it runs; this adapter only speaks the protocol, so nothing
simulates in the bridge's own process::

    python -m pi_embodied_services.robots.gym_bridge.env_server \\
        --env pi_embodied_services.robots.gym_bridge.adapters.msp:make \\
        --kwargs '{"task": "dm-control", "channels": ["rgb/x"]}' --seed 0

``launcher`` is the command that starts the service on stdio, as a list (``["/path/to/native/oxs", "msp"]``); without
it, ``$OXS_MSP_LAUNCHER`` (one path, run with ``msp``), else ``native/oxs`` of the checkout at ``$OXS_SCENE_ROOT``.
The bridge's Python needs the ``mcp`` package.

One episode is one run. The run starts when the environment is built, because the action space is what the run's
first observation states (``action_spec``: its size and bounds, or its ``names``), and the bridge reads the space
before it resets. ``reset(seed)`` keeps that run when nothing stepped it and the seed is the same; any other reset
closes it and starts another, which must state the same action space. The service takes a seed other than 0 only
where the task's runtime can honour one, and refuses it elsewhere; that refusal is passed on, not worked around.

The observation is the run's own ``observation`` (a mapping of names to numbers), and with ``channels`` the sensor
channels of those names read at the same step: a camera channel arrives as an image, which the bridge shows.
The reward is the step's ``reward`` (0 where the task states none) and the episode ends when the run says
``ended``. A task that judges itself says ``success`` in its state (and ``success_once``, latched), which goes into
the info, where the bridge's ``--success auto`` reads it; for any other task name the criterion with ``--success``.
A task's own text (``native_state.instruction``) is the bridge's instruction.
``close()`` closes the run and keeps its last receipt (``receipt``).
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from pi_embodied_services.robots.gym_bridge.adapters.base import Box, EnvAdapter
from pi_embodied_services.robots.gym_bridge.adapters.clone import Refusal

#: The bridge's ``--env`` for this adapter.
ENV = "pi_embodied_services.robots.gym_bridge.adapters.msp:make"
#: Run states after which nothing more happens.
TERMINAL = frozenset({"succeeded", "failed", "closed", "stopped", "deleted"})
#: Run states in which an agent's run takes ``observe`` and ``step``.
LIVE = frozenset({"ready", "running"})
#: What the launched service inherits besides the MCP library's defaults (PATH, HOME and the like).
PASSED = ("OXS_DISPATCH_CONFIG", "OXS_ROOT", "SSH_AUTH_SOCK")


class Link(Protocol):
    """A connection to an MSP service: one tool call at a time."""

    def call(self, tool: str, **arguments: Any) -> dict: ...

    def close(self) -> None: ...


class StdioLink:
    """The service as a child process speaking MCP on stdio. The MCP client is asynchronous and the bridge is not:
    the connection lives on a loop in a thread of its own, and :meth:`call` waits for each answer."""

    def __init__(
        self,
        command: Sequence[str],
        timeout_s: float = 600.0,
        env: Mapping[str, str] | None = None,
    ):
        """``env``: variables the service gets besides :data:`PASSED`."""
        more = dict(env or {})
        if not command:
            raise Refusal("the MSP launcher is an empty command")
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
        except ImportError as e:
            raise Refusal(
                f"the MSP adapter needs the `mcp` package in the bridge's Python ({e})"
            ) from None
        self._timeout = timeout_s
        self._loop = asyncio.new_event_loop()
        self._session: Any = None
        self._failure: BaseException | None = None
        up = threading.Event()

        async def serve() -> None:
            self._stop = asyncio.Event()
            env = {**{k: os.environ[k] for k in PASSED if k in os.environ}, **more}
            server = StdioServerParameters(
                command=str(command[0]), args=[str(a) for a in command[1:]], env=env
            )
            try:
                async with (
                    stdio_client(server) as (rx, tx),
                    ClientSession(rx, tx) as session,
                ):
                    await session.initialize()
                    self._session = session
                    up.set()
                    await self._stop.wait()
            except BaseException as e:  # noqa: BLE001 (kept for the caller, who is on another thread)
                self._failure = e
            finally:
                self._session = None
                up.set()

        self._thread = threading.Thread(
            target=lambda: self._loop.run_until_complete(serve()), daemon=True
        )
        self._thread.start()
        if not up.wait(timeout_s) or self._session is None:
            self.close()
            raise Refusal(
                f"the MSP service did not start: {' '.join(map(str, command))} ({self._failure!r})"
            )

    def call(self, tool: str, **arguments: Any) -> dict:
        session = self._session
        if session is None:
            raise Refusal(f"the MSP service is gone ({self._failure!r})")
        future = asyncio.run_coroutine_threadsafe(
            session.call_tool(tool, arguments), self._loop
        )
        try:
            response = future.result(self._timeout)
        except TimeoutError:
            future.cancel()
            raise Refusal(
                f"the MSP service did not answer {tool} within {self._timeout:g} s"
            ) from None
        text = response.content[0].text if response.content else ""
        if response.isError:
            raise Refusal(f"MSP {tool}: {text}")
        return json.loads(text)

    def close(self) -> None:
        if self._thread.is_alive():
            self._loop.call_soon_threadsafe(
                lambda: getattr(self, "_stop", None) and self._stop.set()
            )
            self._thread.join(30)


def launcher_command(launcher: Sequence[str] | str | None = None) -> list[str]:
    """The command that starts the service (see the module doc). Refusal when the launcher is not a file."""
    if launcher is not None and not isinstance(launcher, str):
        command = [str(a) for a in launcher]
    else:
        given = launcher or os.environ.get("OXS_MSP_LAUNCHER", "").strip()
        if not given:
            root = os.environ.get("OXS_SCENE_ROOT", "").strip()
            if not root:
                raise Refusal(
                    "name the MSP launcher: `launcher`, $OXS_MSP_LAUNCHER, or $OXS_SCENE_ROOT"
                )
            given = str(Path(root).expanduser() / "native" / "oxs")
        command = [given, "msp"]
    if not command or not Path(command[0]).expanduser().is_file():
        raise Refusal(
            f"the MSP launcher is not a file: {command[0] if command else ''!r}"
        )
    return [str(Path(command[0]).expanduser()), *command[1:]]


def action_box(spec: Mapping[str, Any]) -> tuple[Box, tuple[str, ...]]:
    """The action space an ``action_spec`` states, and its ``names`` (empty when the action goes by position).
    The size is the names' count, else the one-dimensional ``shape``; the bounds are ``minimum`` / ``maximum``
    (``lower`` / ``upper``), unbounded where the task states none."""
    names = tuple(str(n) for n in spec.get("names") or ())
    if len(set(names)) != len(names):
        raise Refusal(f"the task's action names repeat: {list(names)}")
    shape = spec.get("shape")
    if names:
        size = len(names)
    elif isinstance(shape, Sequence) and len(shape) == 1:
        size = int(shape[0])
    else:
        raise Refusal(
            f"the task's action_spec states no one-dimensional size: {dict(spec)!r}"
        )
    if shape is not None and list(shape) != [size]:
        raise Refusal(
            f"the task's action_spec has {size} names for shape {list(shape)}"
        )
    low = spec.get("lower", spec.get("minimum"))
    high = spec.get("upper", spec.get("maximum"))
    for bound in (low, high):
        if bound is not None and np.asarray(bound).reshape(-1).size != size:
            raise Refusal(f"the task's action bounds are not {size} numbers: {bound!r}")
    return (
        Box(
            -np.inf if low is None else low,
            np.inf if high is None else high,
            size,
            np.float64,
        ),
        names,
    )


def decode(sample: Mapping[str, Any]) -> np.ndarray:
    """One channel's reading of an ``oxs.sensor-frame/1`` as an array of its stated shape and dtype."""
    shape = tuple(int(n) for n in sample["shape"])
    dtype = np.dtype(sample["dtype"])
    if sample.get("encoding", "json") == "base64":
        raw = base64.b64decode(sample["data"], validate=True)
        if len(raw) != int(np.prod(shape)) * dtype.itemsize:
            raise Refusal(
                f"a sensor reading of {len(raw)} bytes is not {shape} of {dtype}"
            )
        return np.frombuffer(raw, dtype).reshape(shape)
    value = np.asarray(sample["data"], dtype)
    if value.shape != shape:
        raise Refusal(f"a sensor reading of shape {value.shape} is not {shape}")
    return value


class MspEnv(EnvAdapter):
    """One task of an MSP service (see the module doc)."""

    def __init__(
        self,
        link: Link,
        task: str,
        *,
        profile: str | None = None,
        seed: int = 0,
        channels: Sequence[str] = (),
        prepared_run: str | None = None,
        max_steps: int | None = None,
        wait_s: float = 900.0,
        poll_s: float = 1.0,
    ):
        super().__init__(max_steps)
        if len(set(channels)) != len(channels):
            raise ValueError(f"the channels repeat: {list(channels)}")
        self._link = link
        self.task = task
        self._profile = profile
        self._channels = tuple(channels)
        self._prepared = prepared_run
        self._wait, self._poll = wait_s, poll_s
        self.receipt: dict | None = None
        self._run: str | None = None
        try:
            self._state = self._open(seed)
            self.action_space, self.action_names = action_box(
                self._state.get("action_spec") or {}
            )
        except BaseException:
            self.shut()
            raise

    # ---- the run ----

    def _open(self, seed: int) -> dict:
        """Start an agent's run under ``seed``, wait until it takes actions, and return its first observation."""
        start: dict[str, Any] = {
            "task_id": self.task,
            "controller": "agent",
            "seed": int(seed),
        }
        if self._profile:
            start["profile_id"] = self._profile
        if self._prepared:
            start["prepared_run_id"] = self._prepared
        receipt = self._link.call("start_run", **start)
        self._run, self._seed, self._fresh = receipt["run_id"], int(seed), True
        self.receipt = receipt
        deadline = time.monotonic() + self._wait
        while receipt["state"] not in LIVE:
            if receipt["state"] in TERMINAL or receipt["state"] == "unknown":
                raise Refusal(
                    f"MSP run {self._run} of {self.task} is {receipt['state']} before any action: {receipt!r}"
                )
            if time.monotonic() >= deadline:
                raise Refusal(
                    f"MSP run {self._run} of {self.task} was not ready within {self._wait:g} s"
                )
            time.sleep(self._poll)
            self.receipt = receipt = self._link.call("get_run", run_id=self._run)
        state = self._link.call("observe", run_id=self._run)
        if state.get("step_index") != 0:
            raise Refusal(
                f"MSP run {self._run} starts at step {state.get('step_index')!r}, not 0"
            )
        return state

    def _close_run(self) -> None:
        run, self._run = self._run, None
        if run is not None:
            self.receipt = self._link.call("close_run", run_id=run)

    # ---- what the base asks ----

    def begin(self, seed: int | None) -> tuple[Any, dict]:
        seed = self._seed if seed is None else int(seed)
        if self._run is None or not self._fresh or seed != self._seed:
            self._close_run()
            state = self._open(seed)
            space, names = action_box(state.get("action_spec") or {})
            same = (
                names == self.action_names
                and np.array_equal(space.low, self.action_space.low)
                and np.array_equal(space.high, self.action_space.high)
            )
            if not same:
                raise Refusal(
                    f"MSP run {self._run} states another action space than the one the bridge serves"
                )
            self._state = state
        return self._state, self._info(self._state)

    def advance(self, action: np.ndarray) -> tuple[Any, float, bool, dict]:
        self._fresh = False
        state = self._link.call(
            "step",
            run_id=self._run,
            expected_step=self._state["step_index"],
            action=action.tolist(),
        )
        self._state = state
        reward = state.get("reward")
        return (
            state,
            0.0 if reward is None else float(reward),
            bool(state.get("ended")),
            self._info(state),
        )

    def observe(self, raw: Any) -> Any:
        own = raw.get("observation")
        obs = (
            {str(k): np.asarray(v) for k, v in own.items()}
            if isinstance(own, Mapping)
            else ({} if own is None else {"obs": np.asarray(own)})
        )
        if self._channels:
            frame = self._link.call(
                "read_sensors",
                run_id=self._run,
                channels=list(self._channels),
                expected_step=raw["step_index"],
            )
            for name in self._channels:
                if name in obs:
                    raise Refusal(
                        f"the channel {name!r} has the name of an observation entry"
                    )
                obs[name] = decode(frame["samples"][name])
        return obs

    def shut(self) -> None:
        try:
            self._close_run()
        finally:
            self._link.close()

    def _info(self, state: Mapping[str, Any]) -> dict:
        info = {"run_id": self._run, "step_index": state.get("step_index")}
        for key in ("time_s", "discount", "success", "success_once", "native_state"):
            if state.get(key) is not None:
                info[key] = state[key]
        return info

    @property
    def instruction(self) -> str | None:
        """The task's own text, where the run states one (``native_state.instruction``); the bridge reads it."""
        native = self._state.get("native_state")
        text = native.get("instruction") if isinstance(native, Mapping) else None
        return text if isinstance(text, str) and text.strip() else None


def make(
    task: str,
    launcher: Sequence[str] | str | None = None,
    timeout_s: float = 600.0,
    **options: Any,
) -> MspEnv:
    """The bridge's ``module:callable``: start the service and one run of ``task`` (``options``: :class:`MspEnv`'s)."""
    link = StdioLink(launcher_command(launcher), timeout_s)
    try:
        return MspEnv(link, task, **options)
    except BaseException:
        link.close()
        raise
