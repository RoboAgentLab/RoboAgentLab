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

"""Jev_Drone's MuJoCo quadrotor behind the gym bridge: the registry's ``exec/drone``.

Jev_Drone (https://github.com/RomanSlack/jev-drone, MIT) flies a Skydio X2 through a five-station obstacle course in
MuJoCo with three layers of ordinary code under a hosted judgment model: a geometric controller at 500 Hz
(``flight.Pilot``), guidance with a safety reflex at 50 Hz (``run.Guidance``), which turns one of six maneuvers into
velocity and yaw setpoints, and a camera summary at 15 Hz (``flight.Eye``). Nothing of it is copied here. The adapter
imports its modules from a clone at the pinned commit, which the operator puts under the weights directory::

    git clone https://github.com/RomanSlack/jev-drone ${PI_EMBODIED_WEIGHTS:-~/.cache/pi-embodied}/jev-drone
    git -C ${PI_EMBODIED_WEIGHTS:-~/.cache/pi-embodied}/jev-drone checkout 974b4737

    python -m pi_embodied_services.robots.gym_bridge.env_server \\
        --env pi_embodied_services.robots.gym_bridge.adapters.jev_drone:make --embodiment drone

The planner's action is a guidance command, not motor commands: element 0 of the action names the command
(:data:`MANEUVERS`, by position), and when the guidance takes waypoints a last command ``go_to`` reads elements 1 to
3 as a point in metres. Success is the course's own: the drone passed ``goal_m`` along it.

Timing, declared. Jev's judgment model runs beside the flight on a wall clock: the drone keeps flying while the model
thinks, and a late judgment is dropped. pi blocks for one call at a time. So one ``step`` here holds its command for
one commit window (``window_s`` of simulated time, a whole number of guidance ticks), flies the window, and returns;
the simulation does not advance between calls, however long the planner takes. A run through this adapter is
therefore not a measure of a planner's latency, and the environment says so in ``timing`` (the bridge's
``env.get_env_meta``).

What the adapter needs of the three layers is the protocol below (:class:`World`, :class:`Guidance`,
:class:`Pilot`). The tests fly stand-ins with that protocol. :func:`bind` is the one place that knows the clone's own
classes; read its doc before the first run on a host.

The hold_course ablation needs no model::

    python -m pi_embodied_services.robots.gym_bridge.adapters.jev_drone --out hold_course.json

steps the environment through the bridge's own ``env.step`` with ``hold_course`` until the episode ends. Under
``--limits`` that rewrite the command (``--limits-mode clamp`` with ``action_low`` above 0) it stops at the first
window that flew another command and writes no account.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import math
import os
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from pi_embodied_services.robots.gym_bridge.adapters.base import Box, EnvAdapter

#: The bridge's ``--env`` for this adapter.
ENV = "pi_embodied_services.robots.gym_bridge.adapters.jev_drone:make"
REPO = "https://github.com/RomanSlack/jev-drone"
#: The commit the adapter was written against; the clone's checked-out commit must start with it.
COMMIT = "974b4737"
#: The clone's folder under the weights directory.
CLONE = "jev-drone"
#: The registry modules an episode of this environment runs (the bridge's ``env.get_env_meta`` passes them on).
MODULES = ("exec/drone",)
#: Jev_Drone's six maneuvers, in the order its README lists them: the commands every guidance here takes.
MANEUVERS = ("hold_course", "gap_left", "gap_right", "climb", "brake", "reacquire")
#: A command a guidance may take on top of them: fly to a point.
GO_TO = "go_to"
#: The box a waypoint lies in, metres (x along the course, y across it, z up), unless the kwargs name another.
WAYPOINT_LOW, WAYPOINT_HIGH = (-5.0, -8.0, 0.3), (90.0, 8.0, 4.0)
#: The state every world gives, with the size of each.
STATE = {"position": 3, "velocity": 3, "yaw": 1}
#: Seconds between two setpoints of Jev_Drone's guidance (the 50 Hz the repository gives it).
GUIDANCE_PERIOD = 0.02
#: The eye looks once in this many guidance ticks: about the 15 Hz the repository gives it.
EYE_EVERY = 3


class Refusal(RuntimeError):
    """The adapter's own refusal: the clone is absent or at another commit, its classes are not the ones the seam
    assumes, or the ablation did not fly what it is named for. The message says what to do; the ablation's command
    line prints it alone, without a traceback."""


# ---- what the adapter needs of the three layers ----


class World(Protocol):
    """The scene and its physics."""

    #: Seconds of simulated time one :meth:`step` advances.
    dt: float

    def reset(self, seed: int | None) -> None: ...

    def step(self, motors: Sequence[float]) -> None:
        """Advance ``dt`` under these motor commands."""

    def state(self) -> Mapping[str, Any]:
        """The drone's ``position`` (x, y, z in metres), ``velocity`` and ``yaw``, and any other numbers by name."""

    def progress(self) -> float:
        """Metres along the course."""

    def collisions(self) -> int:
        """Contacts of the drone with the scene since the reset."""

    def frame(self) -> np.ndarray | None:
        """The drone's camera, ``uint8 [H, W, 3]``, or None without a renderer."""

    def close(self) -> None: ...


class Guidance(Protocol):
    """The layer between a command and the pilot."""

    #: Seconds between two setpoints.
    period: float
    #: The commands it takes: :data:`MANEUVERS`, then :data:`GO_TO` when it flies to waypoints.
    commands: Sequence[str]

    def reset(self) -> None: ...

    def command(self, name: str, waypoint: tuple[float, float, float] | None) -> None:
        """The command that holds until the next one (``waypoint`` with ``go_to`` only)."""

    def setpoint(self, state: Mapping[str, Any]) -> Any:
        """What the pilot is to fly now, under the held command (the guidance's own reflex may override it)."""


class Pilot(Protocol):
    """The low-level controller."""

    def reset(self) -> None: ...

    def motors(self, state: Mapping[str, Any], setpoint: Any) -> Sequence[float]:
        """The motor commands for one step of the world."""


@dataclass
class Rig:
    """The three layers of one drone."""

    world: World
    guidance: Guidance
    pilot: Pilot


# ---- the clone ----


def weights_dir() -> Path:
    """``$PI_EMBODIED_WEIGHTS``, else ``~/.cache/pi-embodied`` (services/setup.sh's default)."""
    given = os.environ.get("PI_EMBODIED_WEIGHTS", "").strip()
    return Path(given).expanduser() if given else Path.home() / ".cache" / "pi-embodied"


def head_commit(clone: Path) -> str | None:
    """The commit ``clone`` has checked out, read from its ``.git`` without running git: ``HEAD`` when it holds a
    commit (a detached checkout), else the ref it names, loose or in ``packed-refs``. None when it cannot be read."""
    git = clone / ".git"
    try:
        if git.is_file():
            # A worktree or a submodule: .git is a file that names the directory.
            git = (clone / git.read_text().partition("gitdir:")[2].strip()).resolve()
        head = (git / "HEAD").read_text().strip()
        if head.startswith("ref:"):
            ref = head[4:].strip()
            if (git / ref).is_file():
                head = (git / ref).read_text().strip()
            else:
                packed = (git / "packed-refs").read_text().splitlines()
                head = next(
                    (line.split()[0] for line in packed if line.split()[1:] == [ref]),
                    "",
                )
    except OSError:
        return None
    return head if re.fullmatch(r"[0-9a-f]{40}([0-9a-f]{24})?", head) else None


def locate(clone: str | os.PathLike | None = None) -> Path:
    """The clone's directory (``clone``, else :data:`CLONE` under :func:`weights_dir`), checked: it exists and has
    the pinned commit checked out. A :class:`Refusal` says where to put it, at which commit, and how that is checked."""
    path = Path(clone).expanduser() if clone else weights_dir() / CLONE
    how = (
        f"the adapter reads the checked-out commit from {path / '.git'} (HEAD, else the ref HEAD names: what "
        f"`git -C {path} rev-parse HEAD` prints) and takes only one that starts with {COMMIT}"
    )
    if not path.is_dir():
        raise Refusal(
            f"Jev_Drone's clone is not at {path}: git clone {REPO} {path} && git -C {path} checkout {COMMIT}, then "
            f"its own setup.sh there (it fetches the Skydio X2 model); {how}"
        )
    found = head_commit(path)
    if found is None:
        raise Refusal(
            f"{path} has no commit to read (no .git, or a HEAD that names none): clone {REPO} there with git and "
            f"check out {COMMIT}; {how}"
        )
    if not found.startswith(COMMIT):
        raise Refusal(
            f"{path} is at commit {found[:12]}, not {COMMIT}: git -C {path} checkout {COMMIT}; {how}"
        )
    return path


def clone_module(clone: Path, name: str) -> Any:
    """A module of the clone, imported from it (the clone goes first on ``sys.path``: its modules import each
    other by bare name). A module of that name already imported from elsewhere is refused, not replaced."""
    root = str(clone.resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    module = importlib.import_module(name)
    file = getattr(module, "__file__", None)
    if file is None or Path(file).resolve().parent != Path(root):
        raise Refusal(
            f"the module {name!r} was imported from {file}, not from Jev_Drone's clone at {root}: another module "
            "of that name is on this Python's path"
        )
    return module


# ---- the seam: all this file assumes of Jev_Drone's own Python ----


def _takes(fn: Callable, n: int, what: str) -> None:
    """Refuse a callable of the clone that does not take ``n`` positional arguments, with its real signature."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        # No signature to read (a builtin): the call itself will tell.
        return
    try:
        sig.bind(*[None] * n)
    except TypeError:
        raise Refusal(
            f"the seam of adapters/jev_drone.py assumes {what}, {n} argument{'s' if n != 1 else ''}; at {COMMIT} "
            f"the signature is {sig}: correct bind() against the clone's source"
        ) from None


def _method(cls: type, name: str, n: int, what: str) -> None:
    """Refuse a class of the clone that does not define the method ``name`` with ``n`` positional arguments
    (``self`` counted). The method is looked up on the class and its bases, not on ``object`` or the metaclass:
    ``getattr`` finds a ``__call__`` on every class (the one that constructs it), which takes anything."""
    if not any(name in vars(base) for base in cls.__mro__ if base is not object):
        raise Refusal(
            f"the seam of adapters/jev_drone.py assumes {what}; the class at {COMMIT} defines no {name}: correct "
            "bind() against the clone's source"
        )
    _takes(getattr(cls, name), n, what)


def bind(clone: Path, render: bool) -> Rig:
    """The clone's own classes as a :class:`Rig`.

    This is the seam. It was written from a description of the repository (which classes exist and what each
    layer does), not from its source: the repository says ``flight.Pilot`` is the 500 Hz controller, ``flight.Eye``
    the camera summary with a ``look`` method, ``run.Guidance`` a callable 50 Hz guidance that maps a maneuver to
    velocity and yaw setpoints, and ``world.xml`` the course. The argument lists below are assumptions, and nothing
    here has run against the clone. Each is checked by its argument count as the rig is built: a method the class
    does not define is refused, and a mismatch is refused with the real signature, so a wrong assumption stops the
    start instead of flying something else. The
    first run on a host confirms or corrects these few lines; nothing outside them knows the clone.

    Assumed: ``flight.Pilot(model, data)`` and ``pilot.step(velocity, yaw)`` writing ``data.ctrl``;
    ``flight.Eye(model, data)`` and ``eye.look()`` returning the scene; ``run.Guidance()`` and
    ``guidance(scene, maneuver)`` returning ``(velocity, yaw)``; the drone is the model's first free joint and its
    forward camera the model's first camera; 500 Hz is the model's own timestep. Not covered: whatever
    ``run.py`` does inside its episode loop besides these calls (the scripted rover and the moving stations, if the
    loop is what moves them, stand still here), and its seeding (``reset`` restores the model's initial state under
    every seed).
    """
    flight, run = clone_module(clone, "flight"), clone_module(clone, "run")
    for module, name in ((flight, "Pilot"), (flight, "Eye"), (run, "Guidance")):
        if not isinstance(getattr(module, name, None), type):
            raise Refusal(
                f"the seam of adapters/jev_drone.py assumes a class {module.__name__}.{name}; the clone at "
                f"{COMMIT} has none: correct bind() against the clone's source"
            )
    _takes(flight.Pilot, 2, "flight.Pilot(model, data)")
    _method(flight.Pilot, "step", 3, "flight.Pilot.step(self, velocity, yaw)")
    _takes(flight.Eye, 2, "flight.Eye(model, data)")
    _method(flight.Eye, "look", 1, "flight.Eye.look(self)")
    _takes(run.Guidance, 0, "run.Guidance()")
    _method(run.Guidance, "__call__", 3, "run.Guidance.__call__(self, scene, maneuver)")
    scene = clone / "world.xml"
    if not scene.is_file():
        raise Refusal(f"Jev_Drone's course is not at {scene}")
    try:
        mujoco = importlib.import_module("mujoco")
    except ImportError as e:
        raise Refusal(
            f"Jev_Drone needs MuJoCo in this Python (pip install -r {clone / 'requirements.txt'}): {e}"
        ) from None
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    free = [
        j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
    ]
    if not free:
        raise Refusal(f"{scene} has no free joint: no drone to fly")
    pilot, eye, guide = (
        flight.Pilot(model, data),
        flight.Eye(model, data),
        run.Guidance(),
    )
    return Rig(
        _JevWorld(mujoco, model, data, free[0], render),
        _JevGuidance(guide, eye, GUIDANCE_PERIOD, EYE_EVERY),
        _JevPilot(pilot, data),
    )


class _JevWorld:
    """``world.xml`` under MuJoCo's own Python API (part of the seam: see :func:`bind`)."""

    def __init__(self, mujoco: Any, model: Any, data: Any, joint: int, render: bool):
        self._mj, self._model, self._data = mujoco, model, data
        self.dt = float(model.opt.timestep)
        self._q, self._v = int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint])
        self._body = int(model.jnt_bodyid[joint])
        self._renderer = mujoco.Renderer(model) if render and model.ncam else None
        self._hits, self._touching = 0, False

    def reset(self, seed: int | None) -> None:
        self._mj.mj_resetData(self._model, self._data)
        self._mj.mj_forward(self._model, self._data)
        self._hits, self._touching = 0, False

    def step(self, motors: Sequence[float]) -> None:
        self._data.ctrl[:] = motors
        self._mj.mj_step(self._model, self._data)
        # A collision is counted once when the drone's body comes into contact, not per step in contact.
        root = self._model.body_rootid
        touching = any(
            self._body
            in (
                root[self._model.geom_bodyid[c.geom1]],
                root[self._model.geom_bodyid[c.geom2]],
            )
            for c in self._data.contact[: self._data.ncon]
        )
        self._hits += touching and not self._touching
        self._touching = touching

    def state(self) -> dict:
        q, v = (
            self._data.qpos[self._q : self._q + 7],
            self._data.qvel[self._v : self._v + 3],
        )
        w, x, y, z = q[3:7]
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        return {"position": q[:3].copy(), "velocity": v.copy(), "yaw": yaw}

    def progress(self) -> float:
        return float(self._data.qpos[self._q])

    def collisions(self) -> int:
        return self._hits

    def frame(self) -> np.ndarray | None:
        if self._renderer is None:
            return None
        self._renderer.update_scene(self._data, camera=0)
        return self._renderer.render()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()


class _JevGuidance:
    """``run.Guidance`` fed by ``flight.Eye`` (part of the seam: see :func:`bind`). The eye looks every ``every``
    guidance ticks, about the 15 Hz the repository gives it at 50 Hz guidance; the six maneuvers are its only
    commands."""

    commands = MANEUVERS

    def __init__(self, guide: Any, eye: Any, period: float, every: int):
        self._guide, self._eye, self.period, self._every = guide, eye, period, every
        self.reset()

    def reset(self) -> None:
        self._name, self._tick, self._scene = MANEUVERS[0], 0, None

    def command(self, name: str, waypoint: Any) -> None:
        self._name = name

    def setpoint(self, state: Mapping[str, Any]) -> Any:
        if self._tick % self._every == 0:
            self._scene = self._eye.look()
        self._tick += 1
        return self._guide(self._scene, self._name)


class _JevPilot:
    """``flight.Pilot`` (part of the seam: see :func:`bind`): it writes the motor commands into the model's
    controls, which are read back for the world to step."""

    def __init__(self, pilot: Any, data: Any):
        self._pilot, self._data = pilot, data

    def reset(self) -> None:
        pass

    def motors(self, state: Mapping[str, Any], setpoint: Any) -> Any:
        velocity, yaw = setpoint
        self._pilot.step(velocity, yaw)
        return self._data.ctrl.copy()


# ---- the environment ----


def _whole(ratio: float, what: str) -> int:
    n = round(ratio)
    if n < 1 or abs(ratio - n) > 1e-6 * max(1.0, n):
        raise ValueError(f"{what} (their ratio is {ratio:g})")
    return n


class JevDroneEnv(EnvAdapter):
    """One drone behind the Gymnasium calls: an action is a guidance command held for one commit window (see the
    module doc). ``window_s`` is the window in simulated seconds, ``episode_s`` the flight time after which the
    episode is truncated, ``goal_m`` the progress along the course that is success; ``render_mode="rgb_array"``
    makes ``render()`` the drone's camera. An episode is a whole number of windows: an ``episode_s`` that is not is
    rounded up to the next one, and ``timing`` states the time that can be flown (65 s asked in 0.4 s windows is
    163 windows, 65.2 s) beside the time asked for."""

    metadata = {"render_modes": ["rgb_array"]}
    #: What the bridge passes on as the run's modules.
    declared_modules = MODULES

    def __init__(
        self,
        rig: Rig,
        *,
        window_s: float = 0.4,
        episode_s: float = 65.0,
        goal_m: float = 77.5,
        render_mode: str | None = None,
        waypoint_low: Sequence[float] = WAYPOINT_LOW,
        waypoint_high: Sequence[float] = WAYPOINT_HIGH,
    ):
        if render_mode not in (None, "rgb_array"):
            raise ValueError(f"render_mode is rgb_array or none, not {render_mode!r}")
        for name, value in (
            ("window_s", window_s),
            ("episode_s", episode_s),
            ("goal_m", goal_m),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number, not {value!r}")
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be above 0, not {value!r}")
        self.rig = rig
        period, dt = float(rig.guidance.period), float(rig.world.dt)
        self._ticks = _whole(
            window_s / period,
            f"window_s = {window_s:g} is not a whole number of guidance periods of {period:g} s",
        )
        self._substeps = _whole(
            period / dt,
            f"the guidance period {period:g} s is not a whole number of world steps of {dt:g} s",
        )
        if episode_s < window_s:
            raise ValueError(
                f"episode_s = {episode_s:g} is shorter than one window of {window_s:g} s"
            )
        self._window, self._goal = self._ticks * period, float(goal_m)
        # The last window is flown whole: the cap rounds the episode up, and the timing below says what that makes.
        windows = math.ceil(episode_s / self._window - 1e-9)
        super().__init__(max_steps=windows)
        self.render_mode = render_mode
        commands = tuple(rig.guidance.commands)
        if commands[: len(MANEUVERS)] != MANEUVERS or commands[
            len(MANEUVERS) :
        ] not in ((), (GO_TO,)):
            raise ValueError(
                f"a guidance takes {', '.join(MANEUVERS)}, then optionally {GO_TO}; this one names "
                f"{', '.join(commands)}"
            )
        self.commands = commands
        last = float(len(commands) - 1)
        if GO_TO in commands:
            self.action_space = Box([0.0, *waypoint_low], [last, *waypoint_high], 4)
        else:
            self.action_space = Box(0.0, last, 1)
        #: The timing rule in numbers, as the module doc states it in words.
        self.timing = {
            "window_s": self._window,
            "guidance_hz": 1.0 / period,
            "control_hz": 1.0 / dt,
            "guidance_ticks_per_window": self._ticks,
            # The flight time an episode can reach, which is what truncates it, and the time the kwargs asked for.
            "episode_s": windows * self._window,
            "episode_s_asked": float(episode_s),
            "windows_per_episode": windows,
            "clock": "simulated",
            "between_calls": "paused",
            "within_window": "command held",
        }
        names = ", ".join(f"{i} {name}" for i, name in enumerate(commands))
        point = (
            f"; elements 1 to 3 are a point x, y, z in metres, read by {GO_TO} only"
            if GO_TO in commands
            else ""
        )
        #: The bridge adds this to its own words for the space.
        self.action_doc = (
            f"element 0 is a guidance command, a whole number: {names}{point}; one action holds its command for "
            f"{self._window:g} s of simulated flight ({self._ticks} guidance ticks) and returns when the window is "
            "flown; the simulation is paused between actions"
        )
        self.instruction = f"Fly the quadrotor along the obstacle course until it has passed {self._goal:g} m."

    # ---- the adapter ----

    def begin(self, seed):
        rig = self.rig
        rig.world.reset(seed)
        rig.guidance.reset()
        rig.pilot.reset()
        self._time, self._held = 0.0, None
        self._furthest = float(rig.world.progress())
        self._state = self._read()
        return self._state, self._info(0, False)

    def advance(self, action):
        index = float(action[0])
        if index != round(index) or not 0 <= index < len(self.commands):
            raise ValueError(
                f"the command (action[0]) is a whole number from 0 to {len(self.commands) - 1}, not {index:g}"
            )
        name = self.commands[int(index)]
        waypoint = tuple(float(x) for x in action[1:4]) if name == GO_TO else None
        rig, before = self.rig, self._furthest
        # The command is given once and holds: the guidance is asked for a setpoint at every tick of the window.
        rig.guidance.command(name, waypoint)
        self._held = int(index)
        flown, done, lost = 0, False, False
        while flown < self._ticks and not (done or lost):
            setpoint = rig.guidance.setpoint(rig.world.state())
            for _ in range(self._substeps):
                rig.world.step(rig.pilot.motors(rig.world.state(), setpoint))
            flown += 1
            self._time += float(rig.guidance.period)
            try:
                self._state = self._read()
            except FloatingPointError:
                # A simulation that diverged has no state to fly on: the episode ends there, not solved. The last
                # finite state stays the observation.
                lost = True
                break
            self._furthest = max(self._furthest, float(rig.world.progress()))
            done = self._furthest >= self._goal
        info = self._info(flown, done and not lost)
        if lost:
            info["lost"] = "the simulation's state is no longer finite"
        info["command"] = name
        # The reward is the new ground made along the course in the window, in metres.
        return self._state, self._furthest - before, done or lost, info

    def observe(self, raw):
        return {
            **raw,
            "progress_m": np.array([self._furthest]),
            "time_s": np.array([self._time]),
            "collisions": np.array([self.rig.world.collisions()]),
            # The command held in the last window (-1 before the first).
            "command": np.array([-1 if self._held is None else self._held]),
        }

    def render(self):
        return self.rig.world.frame() if self.render_mode == "rgb_array" else None

    def shut(self):
        self.rig.world.close()

    # ---- internals ----

    def _read(self) -> dict:
        """The world's state as float arrays by name; FloatingPointError when a number of it is not finite."""
        raw = self.rig.world.state()
        out = {
            str(k): np.asarray(v, dtype=np.float64).reshape(-1).copy()
            for k, v in raw.items()
        }
        for key, size in STATE.items():
            if key not in out or out[key].size != size:
                raise ValueError(
                    f"the world's state has no {key!r} of {size} number{'s' if size != 1 else ''}"
                )
        if not all(np.all(np.isfinite(v)) for v in out.values()):
            raise FloatingPointError("the world's state is not finite")
        return out

    def _info(self, flown: int, success: bool) -> dict:
        return {
            "is_success": bool(success),
            "progress_m": self._furthest,
            "goal_m": self._goal,
            "collisions": int(self.rig.world.collisions()),
            "time_s": self._time,
            "guidance_ticks": flown,
        }


def make(clone: str | None = None, **options: Any) -> JevDroneEnv:
    """The environment over the clone's own layers (the bridge's ``module:callable``): ``clone`` names another
    directory than the default (:func:`locate`), the rest are :class:`JevDroneEnv`'s options."""
    path = locate(clone)
    return JevDroneEnv(bind(path, options.get("render_mode") == "rgb_array"), **options)


# ---- the hold_course ablation ----


def hold_course(facade: Any) -> dict:
    """Fly one episode on a gym bridge facade serving this environment with ``hold_course`` in every window, through
    the bridge's own ``step`` (its checks, its limits, its verdict), and account for it. No model takes part.

    The account's ``command`` is what the environment flew, as its own info names it after every window. Limits
    that clamp may rewrite the command before it steps (``action_low`` above 0 turns hold_course into another
    maneuver): the first window that flew anything else is refused (:class:`Refusal`) and there is no account, since
    that flight is not this ablation."""
    meta = facade.get_env_meta()
    size = meta["action_space"]["size"]
    low = meta["action_space"]["low"]
    # hold_course is command 0; a waypoint is not read by it and is given as its box's lower corner.
    asked = "hold_course"
    action = [float(MANEUVERS.index(asked)), *low[1:size]]
    windows, packet = 0, facade.state()
    while not packet["ended"]:
        packet = facade.step(action)[0]
        windows += 1
        flew = packet["info"].get("command")
        if flew != asked:
            why = "; ".join(str(a["reason"]) for a in packet.get("limits_applied", []))
            raise Refusal(
                f"window {windows} flew {flew}, not {asked}{f' ({why})' if why else ''}: this is not the "
                f"{asked} ablation and no account is written; run it without limits, or with limits that leave "
                "the command 0 as it is"
            )
    verdict = facade.verdict()
    limits = packet.get("limits")
    return {
        "env": meta["env"],
        "kwargs": meta["kwargs"],
        "seed": meta["seed"],
        "planner": "scripted",
        # Checked above after every window: the environment flew this command and no other.
        "command": asked,
        "windows": windows,
        "ended": packet["ended"],
        "success": verdict["success"],
        "success_rule": verdict["rule"],
        "return": verdict["return"],
        "info": packet["info"],
        "timing": meta["timing"],
        "limits": None
        if limits is None
        else {**limits, "sha256": meta["limits"]["sha256"]},
        # What ran: the environment's own modules, and the limit filter only when a limits file held the actions.
        "modules": sorted(
            [*meta["modules"], *(["exec/safety"] if limits is not None else [])]
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    from pi_embodied_services.robots.gym_bridge import env_server

    ap = argparse.ArgumentParser(description=hold_course.__doc__)
    ap.add_argument("--out", required=True, help="where the account is written (JSON)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--kwargs", default="{}", help="the environment's options, a JSON object"
    )
    ap.add_argument(
        "--limits", default="", metavar="FILE", help="hold every action to these limits"
    )
    ap.add_argument("--limits-mode", default=None, choices=env_server.LIMIT_MODES)
    args = ap.parse_args(argv)
    # The adapter's own refusals (no clone, another commit, a seam that does not fit, a flight that was not
    # hold_course) are messages for the operator: printed alone, exit 1. Anything else keeps its traceback.
    try:
        facade = env_server.GymBridgeFacade(
            env=ENV,
            seed=args.seed,
            kwargs=env_server.parse_kwargs(args.kwargs),
            embodiment="drone",
            limits=env_server.limits_option(args.limits, args.limits_mode),
        )
        try:
            account = hold_course(facade)
        finally:
            facade.close()
    except Refusal as e:
        print(f"jev_drone: {e}", file=sys.stderr)
        return 1
    Path(args.out).write_text(json.dumps(account, indent=2) + "\n")
    print(json.dumps({k: account[k] for k in ("windows", "ended", "success")}))
    return 0


if __name__ == "__main__":
    # Run as ``python -m``, this file is ``__main__`` while the bridge imports it again under its
    # package name: two copies, each with its own Refusal. The package's copy runs, so the refusals
    # the environment raises are the ones its main catches.
    from pi_embodied_services.robots.gym_bridge.adapters import jev_drone as _packaged

    sys.exit(_packaged.main())
