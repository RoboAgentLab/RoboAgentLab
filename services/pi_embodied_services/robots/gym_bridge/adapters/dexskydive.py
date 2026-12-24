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

"""DexSkydive's pen spinning behind the gym bridge: a dexterous hand steered by short commands.

DexSkydive (https://github.com/gulucaptain/DexSkydive, Apache-2.0, arXiv 2612.30130) lets a computer-use agent press
buttons on a web page while a Wuji Hand 2 (20 joints) spins a pen in MuJoCo. A button sends a fixed sentence to a
small text model, a learned curve model draws the joint reference every 20 ms, a frozen residual policy adds the
contact correction, and a safety filter tries every planned change in a copy of the simulation first. Nothing of it is
copied here. ``dexskydive_host.mjs``, in this folder, loads the repository's own modules under Node.js from a clone at
the pinned commit, which the operator puts under the weights directory::

    git clone https://github.com/gulucaptain/DexSkydive ${PI_EMBODIED_WEIGHTS:-~/.cache/pi-embodied}/dexskydive
    git -C ${PI_EMBODIED_WEIGHTS:-~/.cache/pi-embodied}/dexskydive checkout 23471082

    python -m pi_embodied_services.robots.gym_bridge.env_server \\
        --env pi_embodied_services.robots.gym_bridge.adapters.dexskydive:make

It needs Node.js 22 or newer (``PI_EMBODIED_NODE``, else ``node`` on the path) and no GPU; the physics is the MuJoCo
the clone ships as WebAssembly. A picture (``render_mode="rgb_array"``) needs ``mujoco`` in this Python as well, which
draws the state the host reports and steps nothing.

The planner's action is one number: which button to press (:data:`COMMANDS`, by position), or none. It is held for one
window of simulated time. Success is the pen having turned ``goal_deg`` in the hand; a dropped pen ends the episode
unsolved.

Timing, declared. On the page the pen keeps spinning while the agent thinks, and the safety filter runs beside it.
pi blocks for one call at a time, so the simulation stands still between two steps, and the filter's look ahead is
finished before the tick that needs it, as in the repository's own runs without a browser. A run through this adapter is
therefore not a measure of a planner's latency, and not the paper's live trial.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pi_embodied_services.robots.gym_bridge.adapters.base import Box, EnvAdapter
from pi_embodied_services.robots.gym_bridge.adapters.clone import (
    Refusal,
    locate_clone,
    weights_dir,
)

REPO = "https://github.com/gulucaptain/DexSkydive"
#: The commit the adapter was written against; the clone's checked-out commit must start with it.
COMMIT = "23471082"
#: The clone's folder under the weights directory.
CLONE = "dexskydive"
#: The registry modules an episode of this environment runs.
MODULES = ("exec/policy",)
#: The first command presses nothing; the others are the page's 13 buttons in its order, each with the sentence it sends.
COMMANDS: dict[str, str | None] = {
    "wait": None,
    "hold": "Hold it still",
    "resume": "Keep spinning",
    "spin_pen": "Spin the pen around one axis",
    "slowest": "Go as slow as you can",
    "slower": "Slow down",
    "normal_speed": "Back to normal speed",
    "faster": "Spin faster",
    "fastest": "Go as fast as you can",
    "thumb_in": "Bend the thumb",
    "thumb_out": "Straighten the thumb",
    "index_in": "Bend the index finger",
    "index_out": "Straighten the index finger",
    "reset_fingers": "Reset the hand posture",
}
#: Seconds the host may take to load, and to answer one call (a window of a few seconds takes a few seconds).
LOAD_S, REPLY_S = 180.0, 300.0
#: The oldest Node.js major version that runs the clone (its README).
NODE = 22
#: Variables that change what the clone's modules do: the host runs without them.
UNSET = ("FIELD_MODE", "TRIGRAM")
#: The image ``render()`` gives, height and width in pixels.
FRAME = (480, 640)


def locate(clone: str | os.PathLike | None = None) -> Path:
    """The clone's directory (``clone``, else :data:`CLONE` under the weights directory), checked by
    :func:`~.clone.locate_clone`."""
    return locate_clone(
        Path(clone).expanduser() if clone else weights_dir() / CLONE,
        name="DexSkydive",
        repo=REPO,
        commit=COMMIT,
    )


def node_command() -> str:
    """The Node.js that runs the host: ``$PI_EMBODIED_NODE``, else ``node`` on the path, checked for its version."""
    given = os.environ.get("PI_EMBODIED_NODE", "").strip() or "node"
    found = shutil.which(os.path.expanduser(given))
    if found is None:
        raise Refusal(
            f"DexSkydive runs under Node.js {NODE} or newer and {given!r} is not a program here: install it, or name "
            "it in PI_EMBODIED_NODE"
        )
    try:
        said = subprocess.run(
            [found, "--version"], capture_output=True, text=True, timeout=30
        ).stdout.strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        raise Refusal(f"{found} --version did not run: {e}") from None
    version = re.fullmatch(r"v(\d+)\..*", said)
    if version is None or int(version[1]) < NODE:
        raise Refusal(
            f"DexSkydive runs under Node.js {NODE} or newer and {found} is {said or 'of no version it says'}: name "
            "another one in PI_EMBODIED_NODE"
        )
    return found


class Host:
    """The process that runs the clone, one JSON line each way per call."""

    def __init__(self, argv: Sequence[str]):
        self._errors = tempfile.TemporaryFile()
        self._replies: queue.Queue = queue.Queue()
        env = {k: v for k, v in os.environ.items() if k not in UNSET}
        self._process = subprocess.Popen(
            list(argv),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._errors,
            env=env,
        )
        threading.Thread(target=self._read, daemon=True).start()
        try:
            self.hello = self._reply(LOAD_S)
        except BaseException:
            self.close()
            raise

    def _read(self) -> None:
        for line in self._process.stdout:
            self._replies.put(line)
        self._replies.put(None)

    def _said(self) -> str:
        """The end of what the process wrote to stderr."""
        size = self._errors.seek(0, os.SEEK_END)
        self._errors.seek(max(0, size - 2000))
        return self._errors.read().decode("utf-8", "replace").strip()

    def _reply(self, timeout: float) -> dict:
        try:
            line = self._replies.get(timeout=timeout)
        except queue.Empty:
            self.close()
            raise RuntimeError(
                f"DexSkydive's host gave no answer in {timeout:g} s and was stopped"
            ) from None
        if line is None:
            said = self._said()
            self.close()
            raise RuntimeError(
                "DexSkydive's host ended" + (f": {said}" if said else "")
            )
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(f"DexSkydive's host failed: {reply['error']}")
        return reply

    def call(self, op: str, **fields: Any) -> dict:
        if self._process.poll() is None:
            # A host that just died is told by the read below, with what it said.
            with contextlib.suppress(BrokenPipeError):
                self._process.stdin.write(
                    json.dumps({"op": op, **fields}).encode() + b"\n"
                )
                self._process.stdin.flush()
        elif self._errors.closed:
            raise RuntimeError("DexSkydive's host is closed")
        return self._reply(REPLY_S)

    def close(self) -> None:
        if self._process.poll() is None:
            self._process.kill()
        self._process.wait()
        with contextlib.suppress(BrokenPipeError):
            self._process.stdin.close()
        self._errors.close()


class Picture:
    """The hand and the pen as the page draws them, from the state the host reports. It draws; it steps nothing."""

    def __init__(self, pen_dir: Path):
        import mujoco

        self._mj = mujoco
        meshes = pen_dir / "downloads" / "wuji-description" / "meshes" / "right"
        # The scene names its meshes in a folder beside it, which the clone fills in memory.
        with tempfile.TemporaryDirectory() as at:
            shutil.copy(pen_dir / "scene.xml", Path(at) / "scene.xml")
            (Path(at) / "meshes").symlink_to(meshes.resolve())
            spec = mujoco.MjSpec.from_file(str(Path(at) / "scene.xml"))
            # The scene has no background (the page draws its own): without one the renderer leaves it black.
            spec.add_texture(
                name="background",
                type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
                rgb1=[0.93, 0.93, 0.93],
                rgb2=[0.93, 0.93, 0.93],
                width=64,
                height=384,
            )
            self._model = spec.compile()
        model = self._model
        model.vis.headlight.ambient[:] = 0.45
        model.vis.headlight.diffuse[:] = 0.6
        # As on the page: the shells and the pen's two ends are drawn, the shapes that only collide are not. The hand's
        # shells are nearly black: lifted to a grey, so that one finger is told from the next.
        for g in range(model.ngeom):
            name, material = model.geom(g).name, model.geom_matid[g]
            shell = model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0
            if not shell and not name.startswith("pen_end"):
                model.geom_matid[g] = -1
                model.geom_rgba[g][3] = 0.0
            elif not name.startswith("pen"):
                own = model.geom_rgba[g] if material < 0 else model.mat_rgba[material]
                model.geom_matid[g] = -1
                model.geom_rgba[g] = [*np.maximum(own[:3], 0.38), own[3]]
        self._data = mujoco.MjData(self._model)
        self._renderer = mujoco.Renderer(self._model, *FRAME)
        self._camera = mujoco.MjvCamera()
        # The page's view: from the front right, above.
        x, y, z = 0.6, -0.9, 0.7
        self._camera.azimuth = math.degrees(math.atan2(-y, -x))
        self._camera.elevation = -math.degrees(math.atan2(z, math.hypot(x, y)))
        self._camera.distance = 0.33
        self._aimed = False

    def frame(self, qpos: Sequence[float]) -> np.ndarray:
        self._data.qpos[:] = qpos
        self._mj.mj_forward(self._model, self._data)
        if not self._aimed:
            self._camera.lookat[:] = self._data.body("pen").xpos
            self._aimed = True
        self._renderer.update_scene(self._data, self._camera)
        return self._renderer.render()

    def close(self) -> None:
        self._renderer.close()


class DexSkydiveEnv(EnvAdapter):
    """One hand and one pen behind the Gymnasium calls (see the module doc): an action presses a button, or none, and
    runs one window of ``window_s`` simulated seconds. ``goal_deg`` is how far the pen must turn, ``episode_s`` the
    simulated time after which the episode is truncated, rounded up to whole windows. The seed picks the start: seed 0
    is the page's, the others start from the repository's other recorded grasps of the same motion, in turn."""

    metadata = {"render_modes": ["rgb_array"]}
    declared_modules = MODULES

    def __init__(
        self,
        host: Any,
        picture: Any = None,
        *,
        window_s: float = 1.0,
        episode_s: float = 40.0,
        goal_deg: float = 360.0,
    ):
        for name, value in (
            ("window_s", window_s),
            ("episode_s", episode_s),
            ("goal_deg", goal_deg),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number, not {value!r}")
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be above 0, not {value!r}")
        self.host, self.picture = host, picture
        dt = float(host.hello["control_dt"])
        self._ticks = round(window_s / dt)
        if abs(window_s / dt - self._ticks) > 1e-6 * self._ticks:
            raise ValueError(
                f"window_s = {window_s:g} is not a whole number of control ticks of {dt:g} s"
            )
        self._window, self._goal = self._ticks * dt, float(goal_deg)
        windows = math.ceil(episode_s / self._window - 1e-9)
        super().__init__(max_steps=windows)
        self.render_mode = "rgb_array" if picture is not None else None
        self.commands = tuple(COMMANDS)
        self.action_space = Box(0.0, float(len(self.commands) - 1), 1)
        self.timing = {
            "window_s": self._window,
            "control_hz": 1.0 / dt,
            "episode_s": windows * self._window,
            "episode_s_asked": float(episode_s),
            "windows_per_episode": windows,
            "clock": "simulated",
            "between_calls": "paused",
            "within_window": "command held",
        }
        names = ", ".join(f"{i} {name}" for i, name in enumerate(self.commands))
        self.action_doc = (
            f"one whole number, the button to press: {names}. wait presses nothing and lets the hand go on. One action "
            f"runs {self._window:g} s of simulated time; the simulation is paused between actions. The hand starts "
            "holding the pen still. spin_pen starts turning it, resume goes on after a hold, and hold stops at the "
            "next point where the grip is safe, which can take some seconds (stopping is 1 until then). slower and "
            "faster change the speed by 0.25 between 0.75 and 1.5; pressing them again changes it again. The finger "
            "buttons shift a finger by 0.025 rad, up to 0.05. A safety filter tests every change before the hand makes "
            "it and may put it off or stop the hand by itself (rescues counts that). In the state: joint_angle and "
            "joint_target are the 20 joints in rad, four each for the thumb, index, middle, ring and little finger; "
            "pen_position is the pen's middle from the wrist in metres; spin_deg is how far the pen has turned, "
            "spin_rate_deg_s its mean rate over the last window; stopped is 1 while the hand holds still; posture is "
            "the grip, thumb and index shift in rad"
        )
        self.instruction = (
            f"Turn the pen by {self._goal:g} degrees in the hand without dropping it."
        )

    # ---- the adapter ----

    def begin(self, seed):
        self._command, self._furthest, self._rate = 0, 0.0, 0.0
        self._state = self._take(
            self.host.call("reset", seed=0 if seed is None else int(seed))
        )
        return self._state, self._info(False)

    def advance(self, action):
        index = float(action[0])
        if index != round(index) or not 0 <= index < len(self.commands):
            raise ValueError(
                f"the action is a whole number from 0 to {len(self.commands) - 1}, not {index:g}"
            )
        name = self.commands[int(index)]
        reply = self.host.call(
            "window", press=COMMANDS[name], ticks=self._ticks, until_deg=self._goal
        )
        before, spin = self._furthest, self._state["spin_deg"]
        self._command, lost = int(index), None
        try:
            state = self._take(reply)
        except FloatingPointError:
            # A simulation that diverged has no state to go on from: the last finite one stays the observation.
            lost = "the simulation's state is no longer finite"
        else:
            seconds = state["time_s"] - self._state["time_s"]
            self._rate = (state["spin_deg"] - spin) / seconds if seconds else 0.0
            self._state = state
            self._furthest = max(before, abs(state["spin_deg"]))
            if state["lost"]:
                lost = "the pen dropped"
        solved = lost is None and self._furthest >= self._goal
        info = self._info(solved)
        info["command"] = name
        if lost:
            info["lost"] = lost
        # The reward is the new ground made in the window, in degrees; a drop makes none.
        reward = 0.0 if lost else self._furthest - before
        return self._state, reward, bool(lost or solved), info

    def observe(self, raw):
        one = {
            "spin_deg": raw["spin_deg"],
            "spin_rate_deg_s": self._rate,
            "stopped": raw["stopped"],
            "stopping": raw["stopping"],
            "speed": raw["speed"],
            "rescues": raw["rescues"],
            "time_s": raw["time_s"],
            "command": self._command,
        }
        return {
            "joint_angle": np.array(raw["joint_angle"]),
            "joint_target": np.array(raw["joint_target"]),
            "pen_position": np.array(raw["pen"][:3]),
            "posture": np.array(raw["posture"]),
            **{k: np.array([float(v)]) for k, v in one.items()},
        }

    def render(self):
        return None if self.picture is None else self.picture.frame(self._state["qpos"])

    def shut(self):
        self.host.close()
        if self.picture is not None:
            self.picture.close()

    # ---- internals ----

    @staticmethod
    def _take(reply: dict) -> dict:
        """The host's state; FloatingPointError when a number of it is not finite (JSON has no such number: the host
        writes null)."""
        for key in ("joint_angle", "joint_target", "pen", "posture", "qpos"):
            if any(x is None for x in reply[key]):
                raise FloatingPointError(key)
        if reply["spin_deg"] is None:
            raise FloatingPointError("spin_deg")
        return reply

    def _info(self, solved: bool) -> dict:
        return {
            "is_success": solved,
            "turned_deg": self._furthest,
            "goal_deg": self._goal,
            "time_s": self._state["time_s"],
            "rescues": self._state["rescues"],
        }


def make(
    clone: str | None = None, render_mode: str | None = None, **options: Any
) -> DexSkydiveEnv:
    """The environment over the clone's own modules (the bridge's ``module:callable``): ``clone`` names another
    directory than the default (:func:`locate`), the rest are :class:`DexSkydiveEnv`'s options."""
    if render_mode not in (None, "rgb_array"):
        raise ValueError(f"render_mode is rgb_array or none, not {render_mode!r}")
    pen = locate(clone).resolve() / "wuji-pen"
    script = Path(__file__).with_name("dexskydive_host.mjs")
    picture = Picture(pen) if render_mode else None
    host = Host([node_command(), "--no-warnings", str(script), str(pen)])
    try:
        return DexSkydiveEnv(host, picture, **options)
    except BaseException:
        host.close()
        raise
