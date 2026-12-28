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

"""The host side of a PRIME episode on LIBERO: the session, the robot functions and the python_exec worker.

Ported from github.com/UMass-Embodied-AGI/PRIME @3fe253a9 (Copyright the PRIME authors, Apache License, Version 2.0):
agent_runtime/session.py, interface.py, observations.py, tools/python_exec.py, tools/robot.py, tools/move_tcp.py,
tools/snapshots.py and tools/geometry.py. Modified by pi-embodied: one class over a :class:`Sim` the env server
provides instead of PRIME's session, robot adapter and cuRobo planner service; one arm, no speed argument, no
control economy; the conversation with the model is not here (pi's planner holds it and asks for each text).

What differs from PRIME's runtime, by design:

* ``move_tcp`` is planned by ``Sim.plan`` (sim.py: inverse kinematics along the straight TCP reference, retimed to
  PRIME's speed limits), not by cuRobo: no self-collision check, no recovery of a start outside the joint limits.
* ``check_reachable`` asks ``Sim.reachable`` (the same planning without motion), one pose after another.
* The worker's isolation is the platform's, with PRIME's on top where the kernel has it (next section).

Isolation of the model's Python. PRIME's interface text tells the model "No network, credentials or backend-private
state; file access is sandboxed", which PRIME enforces with Landlock and seccomp and refuses to run without. Here the
base is the one of the platform's code mode (``utils/code_exec.py``): a root env server on Linux runs the worker
under the sandbox uid it holds for its programs (``sandbox_uid()``), the server is non-dumpable, and without such a
uid ``python_exec`` is refused with ``code_isolation_error()``'s sentence unless the operator opted out
(``PI_EMBODIED_CODE_ALLOW_UNISOLATED=1`` or ``PI_EMBODIED_CODE_UID=none``). The worker then adds Landlock and
seccomp itself where the kernel has them (sandbox.py) and writes which are on at the top of its log
(``<episode folder>/worker.log``). What holds:

* **Under the uid alone** (a kernel without Landlock, 5.12 and older, and no seccomp filter): the code runs as a uid
  and gid that own nothing but the episode's analysis folder, with no supplementary groups. It cannot open files
  that only root or another uid may read (the server's and pi's stored keys under a 0700 home, 0600 files), cannot
  read the environment or memory of the server (non-dumpable) or of any other uid's process, and cannot signal
  them. It **can** read every file whose permissions are open to all (world-readable code, datasets and model
  files, ``/proc`` entries open to all), list world-readable directories, and write wherever any uid may (``/tmp``),
  up to 32 MiB a file. **The network is not blocked**, and it can start processes (at most 64 processes and threads
  of the uid at a time); all of them are killed when the worker ends, at a timeout and at the episode's end. The
  simulator's state is still out of reach: the worker holds no simulator, and the host answers only the robot
  functions' requests.
* **With seccomp** (Linux on x86-64, any kernel the platform runs on, 5.10 included): PRIME's filter also denies
  sockets (network and Unix), and new processes; threads stay allowed.
* **With Landlock** (kernel 5.13 and later): PRIME's file boundary as well: reads only under the system and Python
  library directories and the episode's observation data, writes only under the analysis folder.
* **With the operator's opt-out and no uid:** the code runs as the server's own uid; seccomp and Landlock are
  still added where the kernel has them, and nothing else is promised.

Files are the only channel between the two processes, and the worker owns the folder they are in, so the host opens
what the worker wrote relative to directory descriptors it holds, never through a symbolic link, creates its own
files exclusively, and keeps its log outside that folder: a root host cannot be made to read or write a file of the
worker's choosing.
"""

from __future__ import annotations

import base64
import inspect
import io
import json
import math
import os
import shutil
import stat
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np

from pi_embodied_services.robots.libero.prime import measurement, texts
from pi_embodied_services.robots.libero.prime.texts import CONFIG
from pi_embodied_services.utils import code_exec

WORKER_DIR = Path(__file__).resolve().parent
ARM = tuple(f"joint{i}" for i in range(1, 8))
# interface.py: move_tcp's speed limits and arrival tolerances.
SPEED_LIMITS = {
    "translation_m_s": 0.50,
    "rotation_rad_s": math.pi,
    "joint_rad_s": math.pi,
}
POSITION_TOLERANCE = 0.002  # m
ROTATION_TOLERANCE = 0.03  # rad
PLANNER = "straight-line inverse kinematics (pi-embodied), not cuRobo"
# The environment variable that names the Python the model's code runs in (default: the server's own).
PYTHON_ENV = "PI_EMBODIED_PRIME_PYTHON"
# What the host reads of a file the worker wrote, at most.
MAX_WORKER_FILE = 4 * 1024**2
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)


class WorkerFileError(RuntimeError):
    """The worker's folder holds something the protocol does not allow (a link, a file that is no JSON object)."""


def open_folder(path, dir_fd=None) -> int:
    """A descriptor of the directory itself: a symbolic link in its place is refused."""
    return os.open(path, os.O_RDONLY | os.O_DIRECTORY | _NOFOLLOW, dir_fd=dir_fd)


def write_new(dir_fd: int, name: str, text: str) -> None:
    """Create ``name`` in the directory; anything already there, a link included, is refused."""
    fd = os.open(
        name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NOFOLLOW, 0o644, dir_fd=dir_fd
    )
    with os.fdopen(fd, "w") as f:
        f.write(text)


def read_json(dir_fd: int, name: str) -> dict | None:
    """The JSON object in the regular file ``name`` of the directory, or None when it is not there."""
    try:
        fd = os.open(
            name, os.O_RDONLY | _NOFOLLOW | getattr(os, "O_NONBLOCK", 0), dir_fd=dir_fd
        )
    except FileNotFoundError:
        return None
    except OSError as error:
        raise WorkerFileError(f"{name}: {error.strerror}") from None
    with os.fdopen(fd, "rb") as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            raise WorkerFileError(f"{name}: not a regular file")
        data = f.read(MAX_WORKER_FILE + 1)
    if len(data) > MAX_WORKER_FILE:
        raise WorkerFileError(f"{name}: over {MAX_WORKER_FILE} bytes")
    try:
        value = json.loads(data.decode("utf-8"))
    except ValueError:
        raise WorkerFileError(f"{name}: not JSON") from None
    if not isinstance(value, dict):
        raise WorkerFileError(f"{name}: not a JSON object")
    return value


def open_up(folder: Path) -> None:
    """Make what the host exported readable by the worker's uid, whatever the server's umask."""
    for path in (folder, *folder.rglob("*")):
        os.chmod(path, 0o755 if path.is_dir() else 0o644)


class Sim(Protocol):
    """What the env server gives the host (env_server.py over sim.py)."""

    control_dt: float

    def state(self) -> dict:
        """PRIME's ``robot.state()`` plus ``finger_position``: joint_position and joint_velocity (joint1..7 and
        gripper_width), tcp_pose (xyz + quaternion wxyz in the robot base), tcp_pose_frame, tcp_axes_base,
        finger_collision_geometry, finger_collision_z_range_base."""

    def static(self) -> dict:
        """``limits`` ({joint: [low, high]}), ``hand_to_tcp`` (3), ``surface`` ([kind, z]) and ``eef`` (the end
        effector's colliders: components with body, finger, opening_axis_tcp, geom_id, vertices, faces)."""

    def capture(self) -> dict:
        """Per camera: rgb (HxWx3 uint8), depth (HxW metres), intrinsics, camera_to_base, near, far, robot (mask)."""

    def plan(self, position: list, quaternion: list, budget: int) -> dict:
        """``{"joints": [[7 floats], ...], "complete": bool, "details": {}}`` (one point a control step, the start
        left out) or ``{"failed": {"reason", "error", "details"}}``."""

    def reachable(self, positions: list, quaternions: list) -> list:
        """One bool a pose."""

    def step(self, joints: list, width: float, force_close: bool) -> None:
        """One control step toward these commanded targets."""

    def ended(self) -> str | None:
        """Why the episode is over (``task_success``, ``control_step_budget``), or None."""

    def stopped(self) -> bool:
        """Whether the operator stopped the call that is running: it takes no further step."""


@dataclass
class Result:
    """protocol.py ToolResult: ``observation`` is the snapshot taken when the tool ended."""

    ok: bool
    reason: str
    observation: dict
    details: dict[str, Any] = field(default_factory=dict)


def rotation_of(quaternion_wxyz):
    from scipy.spatial.transform import Rotation

    q = np.asarray(quaternion_wxyz, dtype=float)
    return Rotation.from_quat(q[[1, 2, 3, 0]])


def quaternion_to_rpy(quaternion, where=""):
    try:
        q = np.asarray(quaternion, float)
    except (TypeError, ValueError):
        q = None
    if (
        q is None
        or q.shape != (4,)
        or not np.isfinite(q).all()
        or np.linalg.norm(q) == 0
    ):
        raise ValueError(
            f"{where}quaternion_wxyz must contain four finite values, not all zero"
        )
    return rotation_of(q).as_euler("xyz", degrees=True).tolist()


def png(frame) -> str:
    from PIL import Image

    stream = io.BytesIO()
    Image.fromarray(np.asarray(frame, dtype=np.uint8)).save(stream, format="PNG")
    return base64.b64encode(stream.getvalue()).decode("ascii")


class Host:
    """One episode: PRIME's Session, RobotInterface, RobotActions, ObservedSnapshots and PythonExecTool."""

    def __init__(
        self,
        sim: Sim,
        episode_key: str,
        folder: str | Path,
        task: str,
        *,
        clock: Callable[[], float] = time.monotonic,
        started: float | None = None,
        uid: int | None = None,
        python: str | None = None,
    ):
        """``uid``: the uid the worker runs as (the env server's sandbox uid), or None for the server's own."""
        self.sim, self.clock, self.task = sim, clock, task
        self.uid, self.python = uid, python
        self.dt = float(sim.control_dt)
        self.started = clock() if started is None else started
        self.deadline = self.started + CONFIG["max_wall_time_seconds"]
        self.control_steps = 0
        self.status, self.reason = "running", None
        self.static = sim.static()
        self.limits = {
            name: tuple(float(v) for v in pair)
            for name, pair in self.static["limits"].items()
        }
        self.limits["gripper_width"] = (0.0, 0.08)
        # interface.py RobotInterface: the commanded targets persist between actions.
        self.targets = {n: float(v) for n, v in sim.state()["joint_position"].items()}
        self.force_close = False
        self.measurement = measurement.libero_model(episode_key)
        self.folder = Path(folder).resolve()
        self.root, self.exports = (
            self.folder / "analysis",
            self.folder / "observation_data",
        )
        self.root.mkdir(parents=True, exist_ok=True)
        self.exports.mkdir(parents=True, exist_ok=True)
        # The worker passes through the episode folder, owns the analysis folder and reads the exported data.
        os.chmod(self.folder, 0o711)
        os.chmod(self.root, 0o700)
        if uid is not None:
            os.chown(self.root, uid, uid)
        self.log_path = self.folder / "worker.log"
        (self.folder / "mpl").mkdir(exist_ok=True)
        os.chmod(self.folder / "mpl", 0o755)
        self._export_eef()
        open_up(self.exports)
        self.saved: set[str] = set()
        self._seen: tuple[int, dict] | None = None
        self.calls, self.process = 0, None
        self.records: list[dict] = []
        self.worker_log = ""
        self.motion_steps = CONFIG["max_tool_control_steps"]
        self.gripper_steps = min(
            self.motion_steps, max(1, math.ceil(2.0 / self.dt))
        )  # grippers run two seconds
        self.executors = {
            "move_tcp": self.move_tcp,
            "close_gripper": self.close_gripper,
            "release_gripper": self.release_gripper,
            "set_gripper": self.set_gripper,
            "wait": self.wait,
        }

    # ---- session.py --------------------------------------------------------------------------------------------

    def finish(self, status: str, reason: str) -> None:
        """The first status and reason stick."""
        if self.status == "running":
            self.status, self.reason = status, reason

    def check_limits(self) -> None:
        ended = self.sim.ended()
        if ended == "task_success":
            self.finish("success", "task_success")
        elif ended is not None:
            self.finish("budget_exhausted", ended)
        if self.clock() >= self.deadline:
            self.finish("budget_exhausted", "wall_time_budget")
        if self.control_steps >= CONFIG["max_control_steps"]:
            self.finish("budget_exhausted", "control_step_budget")

    def can_step(self) -> bool:
        self.check_limits()
        return self.status == "running" and not self.sim.stopped()

    def step(self, targets: dict) -> None:
        if not self.can_step():
            raise RuntimeError("Cannot advance a terminal episode")
        self.sim.step(
            [targets[n] for n in ARM], targets["gripper_width"], self.force_close
        )
        self.control_steps += 1
        self.check_limits()

    def remaining_budget(self, turn: int, total_tokens: int | None) -> dict:
        complete = total_tokens is not None
        return {
            "wall_time_seconds": max(0.0, self.deadline - self.clock()),
            "model_turns": max(0, CONFIG["max_turns"] - turn),
            "control_steps": max(0, CONFIG["max_control_steps"] - self.control_steps),
            "total_tokens": max(0, CONFIG["max_total_tokens"] - total_tokens)
            if complete
            else None,
            "token_usage_complete": complete,
        }

    def result(self) -> Result:
        observation = self.observe()
        return Result(
            self.status in {"running", "success"},
            "completed" if self.status == "running" else self.reason,
            observation,
        )

    # ---- observations.py, tools/geometry.py, tools/snapshots.py ------------------------------------------------

    def observe(self) -> dict:
        """The current snapshot: the robot's state, both cameras' pictures and, saved for the worker, each camera's
        measured points. One a control step: nothing moves between two reads at the same step."""
        self.check_limits()
        if self._seen is not None and self._seen[0] == self.control_steps:
            return self._seen[1]
        robot = dict(self.sim.state())
        measured = robot["joint_position"]
        robot["commanded_joint_position"] = dict(self.targets)
        robot["joint_position_error"] = {
            n: value - measured[n] for n, value in self.targets.items()
        }
        pose = np.asarray(robot["tcp_pose"], dtype=float)
        rotation = rotation_of(pose[3:])
        robot["tcp_rotation_base"] = rotation.as_matrix().tolist()
        robot["tcp_rpy_deg"] = rotation.as_euler("xyz", degrees=True).tolist()
        frames = self.sim.capture()
        rgb = {
            name: np.asarray(frames[name]["rgb"], dtype=np.uint8)
            for name in CONFIG["observation_cameras"]
        }
        robot["observation_images"] = {
            n: {"width": f.shape[1], "height": f.shape[0]} for n, f in rgb.items()
        }
        identity = f"obs_{self.control_steps:06d}"
        observation = {"robot": robot, "observation_id": identity, "rgb": rgb}
        self._save(observation, frames)
        self._seen = (self.control_steps, observation)
        return observation

    def _export_eef(self) -> None:
        arrays, components = {}, []
        for index, part in enumerate(self.static["eef"]["components"]):
            key = f"component_{index}"
            arrays[key + "_vertices"] = np.asarray(part["vertices"], dtype=float)
            arrays[key + "_faces"] = np.asarray(part["faces"], dtype=np.int64)
            components.append(
                {
                    "name": key,
                    "body": part["body"],
                    "finger": part["finger"],
                    "opening_axis_tcp": [float(v) for v in part["opening_axis_tcp"]],
                    "source": "existing compiled robot collision geometry",
                    "geom_id": int(part["geom_id"]),
                }
            )
        np.savez_compressed(self.exports / "eef.npz", **arrays)
        (self.exports / "eef.json").write_text(
            json.dumps(
                {
                    "frame": "tcp",
                    "units": "metres",
                    "source": "compiled robot collision geometry",
                    "components": components,
                },
                indent=2,
            )
        )

    def _save(self, observation: dict, frames: dict) -> None:
        identity = observation["observation_id"]
        if identity in self.saved:
            return
        folder = self.exports / identity
        folder.mkdir()
        metadata: dict[str, Any] = {"rgb": {}, "cameras": {}}
        for name in CONFIG["observation_cameras"]:
            shot = frames[name]
            frame = self.measurement(
                measurement.DepthFrame(
                    np.asarray(shot["depth"]),
                    np.asarray(shot["intrinsics"], dtype=float),
                    np.asarray(shot["camera_to_base"], dtype=float),
                    self.control_steps,
                    float(shot["near"]),
                    float(shot["far"]),
                    camera=name,
                )
            )
            is_robot = measurement.dilate_robot_mask(
                np.asarray(shot["robot"], dtype=bool), CONFIG["robot_mask_dilation_px"]
            )
            rgb = observation["rgb"][name]
            xyz, color, uv = measurement.unproject_image(frame, rgb, ~is_robot)
            ids = np.sort(measurement.voxel_representatives(xyz))
            path = f"{name}_cloud.npz"
            np.savez_compressed(
                folder / path,
                xyz=np.asarray(xyz[ids], np.float32),
                rgb=color[ids],
                pixel_uv=np.asarray(uv[ids], np.int16),
            )
            metadata.setdefault("camera_clouds", {})[name] = path
            np.save(folder / f"{name}.npy", rgb)
            metadata["rgb"][name] = f"{name}.npy"
            metadata["cameras"][name] = {
                "intrinsics": np.asarray(frame.intrinsics).tolist(),
                "camera_to_base": np.asarray(frame.camera_to_base).tolist(),
            }
        robot = dict(observation["robot"])
        robot["tcp_pose"] = [*robot["tcp_pose"][:3], *robot["tcp_rpy_deg"]]
        robot["tcp_pose_format"] = "xyz_rpy_deg"
        metadata.update(
            observation_id=identity,
            control_step=self.control_steps,
            robot=texts.jsonable(robot),
            labels={},
            frame="robot_base",
            units="metres",
            pixel_uv="cloud.npz",
            source="current_registered_RGBD_visible_surfaces_only",
            robot_filter="simulator_robot_only_segmentation",
            sampling_spacing_m=0.001,
            unknown_space="not observed; no occupancy completion",
        )
        (folder / "observation.json").write_text(json.dumps(metadata))
        open_up(folder)
        self.saved.add(identity)

    # ---- what the planner asks for ----------------------------------------------------------------------------

    def brief(self) -> dict:
        kind, z = self.static["surface"]
        return {
            "system": texts.system_prompt(
                self.task, self.static["hand_to_tcp"], kind, float(z), self.dt
            ),
            "tools": texts.tool_schemas(),
            "config": texts.model_config(),
        }

    def turn(self, turn: int, total_tokens: int | None) -> dict:
        """runner.py prepare_request: this turn's observation message and budget message."""
        for name, value in (("turn", turn), ("total_tokens", total_tokens)):
            if name == "total_tokens" and value is None:
                continue  # the usage is incomplete
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a whole number, 0 or above")
        observation = self.observe()
        return {
            "observation": texts.observation_text(observation["robot"]),
            "frames": {name: png(frame) for name, frame in observation["rgb"].items()},
            "budget": texts.budget_text(
                turn, self.remaining_budget(turn, total_tokens)
            ),
        }

    # ---- interface.py ------------------------------------------------------------------------------------------

    def validate_targets(self, targets: dict) -> dict:
        validated = {}
        for name, value in targets.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"{name} target must be a finite number")
            low, high = self.limits[name]
            if not low <= value <= high:
                raise ValueError(f"{name} must be in [{low}, {high}]")
            validated[name] = float(value)
        return validated

    def move(self, targets: dict, control_steps: int) -> Result:
        """Interpolate the commanded targets linearly to ``targets`` over ``control_steps``."""
        updates = self.validate_targets(targets)
        if "gripper_width" in updates:
            self.force_close = False
        start = dict(self.targets)
        goal = {**start, **updates}
        for index in range(1, control_steps + 1):
            if not self.can_step():
                break
            fraction = index / control_steps
            current = {n: start[n] + fraction * (goal[n] - start[n]) for n in start}
            self.step(current)
            self.targets = current
        return self.result()

    # ---- tools/robot.py ----------------------------------------------------------------------------------------

    def close_gripper(self) -> Result:
        self.force_close = True
        self.targets["gripper_width"] = 0.0
        result = self.move({}, self.gripper_steps)
        result.details["gripper_control_mode"] = "force_close"
        result.details["closed_gripper_width_m"] = self.limits["gripper_width"][0]
        return result

    def release_gripper(self) -> Result:
        open_width = self.limits["gripper_width"][1]
        result = self.move({"gripper_width": open_width}, self.gripper_steps)
        result.details["target_gripper_width_m"] = open_width
        return result

    def set_gripper(self, width) -> Result:
        result = self.move({"gripper_width": width}, self.gripper_steps)
        result.details["target_gripper_width_m"] = width
        return result

    def wait(self, seconds=1.0) -> Result:
        maximum = self.motion_steps * self.dt
        if (
            isinstance(seconds, bool)
            or not isinstance(seconds, (int, float))
            or not 0 < seconds <= maximum
        ):
            raise ValueError(f"seconds must be in (0,{maximum}]")
        began = self.control_steps
        result = self.move({}, min(self.motion_steps, math.ceil(seconds / self.dt)))
        result.details.update(
            parameters={"seconds": seconds},
            waited_seconds=(self.control_steps - began) * self.dt,
        )
        return result

    def _pose_errors(
        self, position, orientation
    ) -> tuple[np.ndarray, float, bool, bool]:
        state = self.sim.state()
        pose = np.asarray(state["tcp_pose"], dtype=float)
        error = position - pose[:3]
        rotation_error = float((orientation * rotation_of(pose[3:]).inv()).magnitude())
        reached = (
            np.linalg.norm(error) <= POSITION_TOLERANCE
            and rotation_error <= ROTATION_TOLERANCE
        )
        velocity = state["joint_velocity"]
        stationary = all(abs(velocity.get(name, float("inf"))) < 0.02 for name in ARM)
        return error, rotation_error, bool(reached), stationary

    def move_tcp(self, position, rpy_deg=None, quaternion_wxyz=None) -> Result:
        """tools/move_tcp.py: plan a path to the TCP pose (no orientation: keep the measured one), execute it one
        control step a point, then hold the final command until the arm settles (at most two seconds)."""
        from scipy.spatial.transform import Rotation

        if quaternion_wxyz is not None:
            if rpy_deg is not None:
                raise ValueError("give rpy_deg or quaternion_wxyz, not both")
            rpy_deg = quaternion_to_rpy(quaternion_wxyz)
        pose = np.asarray(self.sim.state()["tcp_pose"], dtype=float)
        if rpy_deg is None:
            rpy_deg = rotation_of(pose[3:]).as_euler("xyz", degrees=True).tolist()
        try:
            position, angles = np.asarray(position, float), np.asarray(rpy_deg, float)
        except (
            TypeError,
            ValueError,
        ):  # e.g. a dict for position: rejected as an invalid call
            raise ValueError(
                "position and rpy_deg must each be a list of three numbers"
            ) from None
        if (
            position.shape != (3,)
            or angles.shape != (3,)
            or not np.isfinite(position).all()
            or not np.isfinite(angles).all()
        ):
            raise ValueError(
                "position and rpy_deg must each contain three finite values"
            )
        orientation = Rotation.from_euler("xyz", angles, degrees=True)
        quaternion = orientation.as_quat()[[3, 0, 1, 2]].tolist()
        requested = {
            "requested_position": position.tolist(),
            "requested_rpy_deg": angles.tolist(),
            "frame": "robot_base",
        }
        remaining = max(0, CONFIG["max_control_steps"] - self.control_steps)
        plan = self.sim.plan(position.tolist(), quaternion, remaining)
        if "failed" in plan:
            failed = plan["failed"]
            details = {
                **failed.get("details", {}),
                "planner": PLANNER,
                **requested,
                "target_reached": False,
                "error": failed["error"],
                "tcp_position_error": (position - pose[:3]).tolist(),
                "tcp_rotation_error_radians": float(
                    (orientation * rotation_of(pose[3:]).inv()).magnitude()
                ),
            }
            return Result(False, failed["reason"], self.observe(), details)
        path, complete = plan["joints"], bool(plan["complete"])
        executed = 0
        for point in path:
            if not self.can_step():
                break
            targets = {**self.targets, **dict(zip(ARM, (float(v) for v in point)))}
            self.step(targets)
            self.targets = targets
            executed += 1
        stable, settling = 0, 0
        required_stable = max(1, math.ceil(0.1 / self.dt))
        if complete and executed == len(path):
            for _ in range(max(1, math.ceil(2.0 / self.dt))):
                if not self.can_step():
                    break
                self.step(self.targets)
                settling += 1
                _, _, reached, stationary = self._pose_errors(position, orientation)
                stable = stable + 1 if reached and stationary else 0
                if stable >= required_stable:
                    break
        error, rotation_error, reached, stationary = self._pose_errors(
            position, orientation
        )
        reached = reached and complete and executed == len(path)
        result = self.result()
        result.details.update(plan.get("details", {}))
        result.details.update(
            planner=PLANNER,
            **requested,
            path_steps=len(path),
            executed_path_steps=executed,
            settling_steps=settling,
            tcp_position_error=error.tolist(),
            tcp_rotation_error_radians=rotation_error,
            target_reached=bool(reached and stationary and stable >= required_stable),
            scene_collision_checked=False,
        )
        result.ok = result.ok and result.details["target_reached"]
        if result.reason == "completed":
            result.reason = (
                "completed"
                if result.details["target_reached"]
                else "target_not_settled"
                if reached
                else "target_not_reached"
            )
        return result

    def check_reachable(self, poses) -> list[dict]:
        """Whether move_tcp's planner would find a move to each pose from the current state; nothing moves."""
        from scipy.spatial.transform import Rotation

        if not isinstance(poses, (list, tuple)) or not poses:
            raise ValueError("poses must be a nonempty list of poses")
        limit = texts.MAX_REACHABILITY_POSES
        if len(poses) > limit:
            raise ValueError(
                f"at most {limit} poses per call, got {len(poses)}; split the list"
            )
        measured = rotation_of(
            np.asarray(self.sim.state()["tcp_pose"], dtype=float)[3:]
        )
        positions, quaternions = [], []
        for index, pose in enumerate(poses):
            if isinstance(pose, dict):
                unknown = set(pose) - {"position", "rpy_deg", "quaternion_wxyz"}
                if unknown or "position" not in pose:
                    raise ValueError(
                        f"poses[{index}]: a dict with position and optionally rpy_deg or quaternion_wxyz, "
                        f"got keys {sorted(pose)}"
                    )
                position, rpy, quaternion = (
                    pose["position"],
                    pose.get("rpy_deg"),
                    pose.get("quaternion_wxyz"),
                )
            elif isinstance(pose, (list, tuple)) and len(pose) == 2:
                (position, rpy), quaternion = pose, None
            else:
                raise ValueError(
                    f"poses[{index}]: give {{'position': [x,y,z], 'rpy_deg': [r,p,y]}} or [position, rpy_deg]"
                )
            if quaternion is not None:
                if rpy is not None:
                    raise ValueError(
                        f"poses[{index}]: give rpy_deg or quaternion_wxyz, not both"
                    )
                rpy = quaternion_to_rpy(quaternion, f"poses[{index}]: ")
            if rpy is None:
                rpy = measured.as_euler("xyz", degrees=True).tolist()
            try:
                position, angles = np.asarray(position, float), np.asarray(rpy, float)
            except (TypeError, ValueError):
                position = angles = None
            if (
                position is None
                or position.shape != (3,)
                or angles.shape != (3,)
                or not np.isfinite(position).all()
                or not np.isfinite(angles).all()
            ):
                raise ValueError(
                    f"poses[{index}]: position and rpy_deg must each contain three finite values"
                )
            positions.append(position.tolist())
            quaternions.append(
                Rotation.from_euler("xyz", angles, degrees=True)
                .as_quat()[[3, 0, 1, 2]]
                .tolist()
            )
        return [
            {"reachable": bool(found)}
            for found in self.sim.reachable(positions, quaternions)
        ]

    def action_record(self, action: str, arguments: dict, result: Result) -> dict:
        """The compact result model code receives for one robot action."""
        details = result.details
        if action == "move_tcp":
            record = {
                "ok": result.ok,
                "reason": result.reason,
                "target_reached": bool(details.get("target_reached")),
            }
            if not record["target_reached"]:
                for key in (
                    "tcp_position_error",
                    "tcp_rotation_error_radians",
                    "error",
                ):
                    if key in details:
                        record[key] = details[key]
        else:
            if action == "wait":
                payload = texts.wait_feedback(
                    result.ok, result.reason, details, arguments
                )
            else:
                width = result.observation["robot"]["joint_position"].get(
                    "gripper_width"
                )
                payload = texts.gripper_feedback(
                    result.ok, result.reason, details, action, width
                )
            record = {
                "ok": payload["ok"],
                "reason": payload["reason"],
                **payload["details"],
            }
            record.pop("parameters", None)
        return texts.jsonable({"action": action, **record})

    def handle(self, request: dict) -> dict:
        """One request of the worker: a robot action, or check_reachable."""
        action, arguments = request.get("action"), request.get("arguments") or {}
        if not isinstance(action, str) or not isinstance(arguments, dict):
            return {"rejected": "A robot request names an action and its arguments"}
        self.check_limits()
        if self.status != "running":
            return {"episode_ended": self.reason}
        if self.sim.stopped():
            return {"episode_ended": "cancelled"}
        function = (
            self.check_reachable
            if action == "check_reachable"
            else self.executors.get(action)
        )
        if function is None:
            return {"rejected": f"Unknown robot action {action!r}"}
        try:
            inspect.signature(function).bind(**arguments)
        except TypeError as error:
            return {"rejected": f"{action}: {error}"}
        try:
            result = function(**arguments)
        except ValueError as error:
            return {"rejected": f"{action}: {error}"}
        if action == "check_reachable":
            return {"result": texts.jsonable(result)}
        record = self.action_record(action, arguments, result)
        self.records.append(record)
        response = {
            "result": record,
            "observation_id": result.observation["observation_id"],
        }
        if self.status != "running":
            response["episode_ended"] = self.reason
        elif self.sim.stopped():
            response["episode_ended"] = "cancelled"
        return response

    def serve(self, call: int) -> float:
        """Answer the pending requests in the call folder's rpc directory (``call``: the folder's descriptor);
        returns the seconds spent executing them."""
        try:
            rpc = open_folder("rpc", dir_fd=call)
        except FileNotFoundError:
            return 0.0
        except OSError as error:
            raise WorkerFileError(f"rpc: {error.strerror}") from None
        spent = 0.0
        try:
            for name in sorted(n for n in os.listdir(rpc) if n.endswith(".req")):
                began = time.monotonic()
                request = read_json(rpc, name)
                if request is None:
                    continue
                response = self.handle(request)
                stem = name[: -len(".req")]
                try:
                    write_new(rpc, stem + ".resp_tmp", json.dumps(response))
                except OSError as error:
                    raise WorkerFileError(
                        f"{stem}.resp_tmp: {error.strerror}"
                    ) from None
                os.rename(
                    stem + ".resp_tmp", stem + ".resp", src_dir_fd=rpc, dst_dir_fd=rpc
                )
                os.unlink(name, dir_fd=rpc)
                spent += time.monotonic() - began
        finally:
            os.close(rpc)
        return spent

    # ---- tools/python_exec.py ----------------------------------------------------------------------------------

    def close(self) -> None:
        """End the worker: its session and, under a uid of its own, every process of that uid."""
        if self.process is not None:
            code_exec.kill_tree(self.process.pid, self.uid)
            self.process.wait()
            self.process = None

    def discard(self) -> None:
        """End the worker and remove the episode's files."""
        self.close()
        shutil.rmtree(self.folder, ignore_errors=True)

    def _start(self) -> None:
        python = self.python or os.environ.get(PYTHON_ENV) or sys.executable
        environment = {
            "PATH": str(Path(python).parent) + ":/usr/bin:/bin",
            "HOME": str(self.root),
            "TMPDIR": str(self.root),
            # Matplotlib reads this as it is imported, before the worker takes its uid: not a folder the uid owns.
            "MPLCONFIGDIR": str(self.folder / "mpl"),
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "PYTHONHASHSEED": "0",
            "PRIME_BLOCKED_MODULES": "open3d",
            "PRIME_FIRST_CALL": str(
                self.calls
            ),  # a restarted worker starts at this call
            # The worker imports what it needs, then takes this uid for good (sandbox.py).
            **({} if self.uid is None else {"PRIME_UID": str(self.uid)}),
        }
        # No process of the worker's uid, nor another of the server's own, reads the server's memory or environment.
        code_exec._prctl_dumpable_off()
        with self.log_path.open("a") as log:
            self.process = subprocess.Popen(
                [
                    python,
                    "-I",
                    str(WORKER_DIR / "worker.py"),
                    str(self.root),
                    str(self.exports),
                    str(WORKER_DIR / "robot_api.py"),
                ],
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

    def _shown_images(self, paths) -> list[str]:
        from PIL import Image

        images = []
        for name in paths if isinstance(paths, list) else []:
            if not isinstance(name, str):
                continue
            path = Path(name).resolve()
            if not path.is_relative_to(self.root):
                continue
            try:
                # a file the model code removed is skipped; a link is not followed
                fd = os.open(
                    path, os.O_RDONLY | _NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
                )
            except OSError:
                continue
            with os.fdopen(fd, "rb") as f:
                facts = os.fstat(f.fileno())
                if not stat.S_ISREG(facts.st_mode) or facts.st_size > 8 * 1024**2:
                    continue
                try:
                    with Image.open(f) as image:
                        image.thumbnail((1024, 1024))
                        stream = io.BytesIO()
                        image.convert("RGB").save(stream, format="PNG")
                except Exception:  # noqa: BLE001 (not a picture)
                    continue
                images.append(base64.b64encode(stream.getvalue()).decode())
        return images

    def _begin_call(self, code: str, identity: str) -> int:
        """Make the call's folder with the code and the request in it, hand it to the worker, and return its
        descriptor: everything the host later reads or writes there goes through it."""
        folder = self.root / f"call_{self.calls:04d}"
        os.mkdir(folder, 0o755)
        call = open_folder(folder)
        try:
            if os.fstat(call).st_uid != os.geteuid():
                raise WorkerFileError(f"{folder.name}: not the folder the host made")
            write_new(call, "code.py", code)
            write_new(call, "request.tmp", json.dumps({"observation_id": identity}))
            if self.uid is not None:
                os.fchown(
                    call, self.uid, self.uid
                )  # the worker writes its requests and its result here
            os.rename("request.tmp", "request.json", src_dir_fd=call, dst_dir_fd=call)
        except BaseException:
            os.close(call)
            raise
        return call

    def _run(self, code: str) -> Result:
        timeout = CONFIG["python_timeout_seconds"]
        identity = self.observe()["observation_id"]
        self.calls += 1
        started, served = time.monotonic(), 0.0
        details, tampered = None, None
        try:
            call = self._begin_call(code, identity)
        except (OSError, WorkerFileError) as error:
            call, tampered = None, f"the call folder could not be made: {error}"
        if call is not None:
            try:
                if self.process is None:
                    self._start()
                while True:
                    details = read_json(call, "result.json")
                    if (
                        details is not None
                        or self.process.poll() is not None
                        or time.monotonic() - started - served >= timeout
                        or self.clock() >= self.deadline
                    ):
                        break
                    served += self.serve(call)
                    time.sleep(0.02)
                if details is None and self.process.poll() is not None:
                    details = read_json(
                        call, "result.json"
                    )  # written just before the worker ended
                if details is not None and not isinstance(details.get("ok"), bool):
                    raise WorkerFileError("result.json: no ok")
            except WorkerFileError as error:
                details, tampered = (
                    None,
                    f"the worker's files are not the protocol's: {error}",
                )
            finally:
                os.close(call)
        if details is not None:
            ok = details.pop("ok")
            reason = "completed" if ok else "python_error"
            for stream in ("stdout", "stderr"):
                details[stream] = str(details.get(stream) or "")
        else:
            timed_out = (
                tampered is None
                and self.process is not None
                and self.process.poll() is None
            )
            self.close()
            log = (
                self.log_path.read_text(errors="replace")
                if self.log_path.exists()
                else ""
            )
            self.worker_log = (log + (f"\n{tampered}\n" if tampered else ""))[-12000:]
            details = {
                "stdout": "",
                "stderr": self.worker_log,
                "images": [],
                "timeout": timed_out,
            }
            ok, reason = False, "python_timeout" if timed_out else "python_worker_error"
            if timed_out and self.clock() < self.deadline:
                # only this call fails; the next one starts a fresh worker
                details["runtime_restarted"] = True
            else:
                self.finish("error", reason)
        images = self._shown_images(details.pop("images", []))
        details.update(
            observation_id=identity,
            elapsed_seconds=time.monotonic() - started,
            analysis_images=images,
            persistent_runtime=not details.get("runtime_restarted", False),
        )
        return Result(ok, reason, self.observe(), details)

    def execute(self, code) -> tuple[dict, list[str]]:
        """One python_exec call: what the model reads of it (runner.py handle_reply with PythonExecTool.dispatch
        and python_exec), and the pictures its show() calls made, which go into the next observation message."""
        try:
            self.check_limits()
            if self.status != "running":
                result = self.result()
            else:
                if not isinstance(code, str) or len(code) > texts.MAX_CODE_CHARS:
                    raise ValueError(
                        f"code must be a Python string of at most {texts.MAX_CODE_CHARS} characters"
                    )
                self.records = []
                result = self._run(code)
                if self.records:
                    result.details["actions"] = list(self.records)
                limit = CONFIG["stdout_limit_chars"]
                if len(result.details.get("stdout") or "") > limit:
                    result.details["stdout"] = result.details["stdout"][:limit]
                    result.details["stdout_truncated"] = True
        except ValueError as error:
            result = Result(
                False, "invalid_tool_call", self.observe(), {"error": str(error)}
            )
        payload = texts.python_feedback(result.ok, result.reason, result.details)
        images = payload["details"].pop("analysis_images", [])
        return payload, images
