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
"""Records what a robosuite env does, step by step, from inside the process that holds the simulator.

:func:`recording` wraps a worker's ``env_fn`` like the env server's other wrappers. Every env step is recorded where the
env takes it, whoever asked for it (a tool, a program, a VLA's chunk), so no path past pi can miss one. An episode is a
folder ``<out>/episode_<n>``:

- ``init.npz``: what a reset draws and :func:`restore` puts back, with the steps taken before the first recorded one
  (RLinf's settling) as ``warmup_actions``. The simulator's state vector alone is not enough: LIBERO moves its fixtures
  in the *model*, and the controller and the gripper keep a state of their own.
- ``steps.npz``: actions, rewards, successes and, one row more than those, joints, poses and simulator states.
- ``<camera>.rgb``: the frames each action was chosen on, upright, raw uint8.
- ``meta.json``: names, camera calibration, the controller, and ``turns``: which call took which steps.

A rehearsal's steps (``code.run``'s ``rehearse``) never happened for the episode and are dropped with it.
Needs numpy and MuJoCo only; ``write`` makes the dataset elsewhere.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

#: The cameras recorded: the record's name and robosuite's.
CAMERAS = {"agentview": "agentview", "wrist": "robot0_eye_in_hand"}
#: The rows kept of every state, as :class:`Recorder` collects them.
ROWS = ("joint_pos", "finger", "ee", "tcp", "object_pose", "object_vel", "state")


def inner(env: Any) -> Any:
    """The robosuite env inside LIBERO's wrappers."""
    while hasattr(env, "env"):
        env = env.env
    return env


def sim_state(sim: Any) -> np.ndarray:
    return np.asarray(sim.get_state().flatten(), dtype=np.float64).copy()


#: The model's arrays that come from its asset files (27 MB of a LIBERO scene's meshes and pictures).
ASSETS = ("mesh_", "skin_", "bvh_", "oct_", "tex_", "hfield_", "flex")


def _model_arrays(model: Any) -> dict[str, np.ndarray]:
    """The model's float arrays but its assets': what a reset or a randomizer may have changed."""
    out = {}
    for name in dir(model):
        if name.startswith(("_", *ASSETS)):
            continue
        try:
            value = getattr(model, name)
        except Exception:  # noqa: BLE001  not every attribute of a compiled model can be read
            continue
        if isinstance(value, np.ndarray) and value.dtype.kind == "f" and value.size:
            out[name] = value.copy()
    return out


def _arm(rob: Any) -> tuple[Any, Any]:
    """The one arm's controller and gripper."""
    robot = rob.robots[0]
    return robot.part_controllers["right"], robot.gripper["right"]


def initial(rob: Any) -> dict[str, np.ndarray]:
    """What :func:`restore` needs to begin this episode in another process."""
    controller, gripper = _arm(rob)
    out = {f"model.{k}": v for k, v in _model_arrays(rob.sim.model._model).items()}
    out["state"] = sim_state(rob.sim)
    # The contact solver starts from it: another start differs by rounding, which contacts grow into another motion.
    out["warmstart"] = np.array(rob.sim.data._data.qacc_warmstart)
    out["gripper"] = np.asarray(gripper.current_action, dtype=np.float64)
    for name in ("goal_pos", "goal_ori"):
        value = getattr(controller, name)
        if value is not None:
            out[f"controller.{name}"] = np.asarray(value, dtype=np.float64)
    return out


def restore(env: Any, saved: dict[str, np.ndarray]) -> Any:
    """Puts :func:`initial`'s episode into ``env`` (just reset) and returns its observation. The warm-up is the
    caller's to step."""
    rob = inner(env)
    model = rob.sim.model._model
    for key, value in saved.items():
        if key.startswith("model."):
            getattr(model, key[6:])[...] = value
    controller, gripper = _arm(rob)
    gripper.current_action = np.array(saved["gripper"])
    for name in ("goal_pos", "goal_ori"):
        value = saved.get(f"controller.{name}")
        setattr(controller, name, None if value is None else np.array(value))
    obs = env.set_init_state(saved["state"])
    if "warmstart" in saved:  # not in the records made before it was kept
        rob.sim.data._data.qacc_warmstart[:] = saved["warmstart"]
    return obs


def _quat(rotation: np.ndarray) -> np.ndarray:
    """Rotation matrix to wxyz with w >= 0."""
    import mujoco

    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(rotation, dtype=np.float64).reshape(9))
    return q if q[0] >= 0 else -q


class Recorder:
    """One env's episodes, written under ``out``."""

    def __init__(self, env: Any, out: str | Path):
        self.env, self.out = env, Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.count = sum(1 for _ in self.out.glob("episode_*"))
        self.dir: Path | None = None
        self.init: dict[str, np.ndarray] | None = None
        self.obs: Any = None
        self.warmup: list[np.ndarray] = []
        self.held: dict[str, Any] | None = None
        self.trying = False

    # ---- the episode ----

    def drawn(self, obs: Any) -> None:
        """The env was given its initial state: an episode may start."""
        self.finish()
        self.init, self.warmup, self.obs = initial(inner(self.env)), [], obs

    def begin(self) -> None:
        """The episode's first recorded state is the present one."""
        self.finish()
        if self.init is None:
            raise RuntimeError(
                "no initial state was seen: this reset cannot be recorded"
            )
        if self.obs is None:
            raise RuntimeError(
                "no observation was seen since the initial state: this reset cannot be recorded"
            )
        rob = inner(self.env)
        folder = self.out / f"episode_{self.count:06d}"
        folder.mkdir()
        self.count += 1
        self.actions: list[np.ndarray] = []
        self.rewards: list[float] = []
        self.successes: list[bool] = []
        self.contacts: list[list] = []
        self.turns: list[dict] = []
        self.rows: dict[str, list] = {k: [] for k in ROWS}
        self.meta = self._describe(rob)
        warm = np.array(self.warmup, dtype=np.float64)
        np.savez_compressed(folder / "init.npz", **self.init, warmup_actions=warm)
        self.files = {k: open(folder / f"{k}.rgb", "w+b") for k in CAMERAS}  # noqa: SIM115
        self.dir = folder
        self._row(rob)

    def step(self, action: Any, result: tuple) -> None:
        """``action`` was taken from the last observation and gave ``result``."""
        before, self.obs = self.obs, result[0]
        action = np.asarray(action, dtype=np.float64).reshape(-1).copy()
        if self.dir is None:
            self.warmup.append(action)
            return
        for name, camera in CAMERAS.items():
            frame = np.ascontiguousarray(before[f"{camera}_image"][::-1])
            self.files[name].write(frame.tobytes())
        rob = inner(self.env)
        self.actions.append(action)
        self.rewards.append(float(result[1]))
        self.successes.append(bool(self.env.check_success()))
        self._row(rob)

    def turn(self, name: str, arguments: str, start: int) -> None:
        """A call that took the steps from ``start`` on. Also writes the episode so far."""
        if self.dir is None or len(self.actions) <= start:
            return
        self.turns.append(
            {
                "name": name,
                "arguments": arguments,
                "start": start,
                "end": len(self.actions),
            }
        )
        # A rehearsal's steps never reach the files: an env killed during one would leave them there.
        if not self.trying:
            self.flush()

    def flush(self) -> None:
        if self.dir is None:
            return
        for f in self.files.values():
            f.flush()
        arrays = {k: np.array(v) for k, v in self.rows.items()}
        part = self.dir / "steps.part.npz"
        np.savez(
            part,
            actions=np.array(self.actions),
            reward=self.rewards,
            success=self.successes,
            **arrays,
        )
        part.replace(self.dir / "steps.npz")
        meta = {
            **self.meta,
            "steps": len(self.actions),
            "turns": self.turns,
            "contacts": self.contacts,
        }
        (self.dir / "meta.json").write_text(json.dumps(meta))

    def finish(self) -> None:
        if self.dir is None:
            return
        if self.trying:
            self.back()
        self.flush()
        for f in self.files.values():
            f.close()
        self.dir = None

    # ---- a rehearsal ----

    def hold(self) -> None:
        self.trying = self.dir is not None
        self.held = (
            {"obs": self.obs, "steps": len(self.actions), "turns": len(self.turns)}
            if self.dir
            else None
        )

    def back(self) -> None:
        """Drops what was recorded since :meth:`hold`."""
        self.trying = False
        if self.held is None or self.dir is None:
            return
        n, self.obs = self.held["steps"], self.held["obs"]
        for kept in (self.actions, self.rewards, self.successes):
            del kept[n:]
        for kept in (self.contacts, *self.rows.values()):
            del kept[n + 1 :]
        del self.turns[self.held["turns"] :]
        height, width = self.meta["resolution"]
        for f in self.files.values():
            f.truncate(n * height * width * 3)
            f.seek(0, 2)

    # ---- reading the simulator ----

    def _describe(self, rob: Any) -> dict:
        import mujoco

        sim, robot = rob.sim, rob.robots[0]
        model, controller = sim.model._model, _arm(rob)[0]
        self.base = sim.model.body_name2id("robot0_base")
        self.hand = sim.model.body_name2id(robot.robot_model.eef_name["right"])
        self.site = robot.eef_site_id["right"]
        self.objects = dict(rob.obj_body_id)
        self.fresh = mujoco.MjData(model)
        height, width = self.obs[f"{CAMERAS['agentview']}_image"].shape[:2]
        cameras = {}
        for name, camera in CAMERAS.items():
            i = sim.model.camera_name2id(camera)
            body = int(model.cam_bodyid[i])
            turn = np.zeros(9)
            mujoco.mju_quat2Mat(turn, model.cam_quat[i])
            pose = np.eye(4)
            pose[:3, :3], pose[:3, 3] = turn.reshape(3, 3), model.cam_pos[i]
            if body != self.hand:
                # Fixed in the scene: its world pose.
                pose[:3, :3], pose[:3, 3] = (
                    sim.data.cam_xmat[i].reshape(3, 3),
                    sim.data.cam_xpos[i],
                )
            pose[:3, :3] = pose[:3, :3] @ np.diag(
                [1.0, -1.0, -1.0]
            )  # MuJoCo's camera looks along -z
            f = height / 2 / np.tan(np.radians(model.cam_fovy[i]) / 2)
            cameras[name] = {
                "link": model.body(body).name if body == self.hand else "env",
                "pose": pose.tolist(),
                "intrinsics": [
                    [f, 0.0, width / 2],
                    [0.0, f, height / 2],
                    [0.0, 0.0, 1.0],
                ],
            }
        return {
            "resolution": [int(height), int(width)],
            "control_hz": float(rob.control_freq),
            "physics_dt": float(model.opt.timestep),
            "versions": {
                "mujoco": mujoco.__version__,
                "robosuite": _version("robosuite"),
            },
            "objects": list(self.objects),
            "cameras": cameras,
            "links": {
                "base": "robot0_base",
                "hand": model.body(self.hand).name,
                "tcp": model.site(self.site).name,
            },
            "joints": [str(j) for j in robot.robot_joints],
            "fingers": [str(j) for j in robot.gripper["right"].joints],
            "controller": {
                "name": type(controller).__name__,
                "input_type": controller.input_type,
                "input_ref_frame": controller.input_ref_frame,
                "goal_update_mode": controller._goal_update_mode,
                "kp": np.asarray(controller.kp).tolist(),
                "kd": np.asarray(controller.kd).tolist(),
                "input_range": [
                    float(np.min(controller.input_min)),
                    float(np.max(controller.input_max)),
                ],
                "output_max": np.asarray(controller.output_max).tolist(),
                "output_min": np.asarray(controller.output_min).tolist(),
            },
        }

    def _row(self, rob: Any) -> None:
        import mujoco

        sim, robot = rob.sim, rob.robots[0]
        model, data = sim.model._model, self.fresh
        # The env leaves its derived poses one physics step behind its joints. Taken again from the joints, on data
        # of our own, a row's numbers are of one moment and the env is not touched.
        data.qpos[:], data.qvel[:] = sim.data.qpos, sim.data.qvel
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_comVel(model, data)
        origin, turn = data.xpos[self.base], data.xmat[self.base].reshape(3, 3)

        def relative(position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
            return np.r_[
                turn.T @ (position - origin), _quat(turn.T @ rotation.reshape(3, 3))
            ]

        poses, speeds = [], []
        for body in self.objects.values():
            poses.append(np.r_[data.xpos[body], _quat(data.xmat[body])])
            v = np.zeros(6)
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, body, v, 0)
            speeds.append(np.r_[v[3:], v[:3]])
        values = {
            "joint_pos": data.qpos[robot._ref_joint_pos_indexes],
            "finger": data.qpos[robot._ref_gripper_joint_pos_indexes["right"]],
            "ee": relative(data.xpos[self.hand], data.xmat[self.hand]),
            "tcp": relative(data.site_xpos[self.site], data.site_xmat[self.site]),
            "object_pose": poses,
            "object_vel": speeds,
            "state": sim_state(sim),
        }
        for name in ROWS:
            self.rows[name].append(np.array(values[name], dtype=np.float64))
        forces: dict[tuple[str, str], np.ndarray] = {}
        solved = sim.data._data  # contacts and their forces are the last physics step's
        for i in range(solved.ncon):
            contact = solved.contact[i]
            a, b = (model.body(model.geom_bodyid[g]).name for g in contact.geom)
            wrench = np.zeros(6)
            mujoco.mj_contactForce(model, solved, i, wrench)
            force = contact.frame.reshape(3, 3).T @ wrench[:3]
            pair, sign = ((a, b), 1) if a <= b else ((b, a), -1)
            forces[pair] = forces.get(pair, np.zeros(3)) + sign * force
        self.contacts.append(
            [[a, b, float(np.linalg.norm(f))] for (a, b), f in forces.items()]
        )


def _version(package: str) -> str:
    from importlib.metadata import version

    return version(package)


def recording(
    env_fn: Callable[[], Any], out: str, placed: bool = False
) -> Callable[[], Any]:
    """Wraps a worker's ``env_fn`` so its env records its episodes under ``out``. It adds ``record_begin()``,
    ``record_turn(name, arguments, start)`` and ``record_steps()``, which like the server's other worker calls answer
    ``{"error"}`` instead of raising. A step that cannot be recorded does raise: a record with a hole would pass for
    a whole one.

    ``placed``: the env was given its initial state before it got here and has not stepped since (an MSP service's
    worker, ``libero/msp_hooks.py``), so the episode's initial state is the present one."""

    def fn():
        env = env_fn()
        recorder = Recorder(env, out)
        step, place, close = env.step, env.set_init_state, env.close

        def recorded_step(action):
            result = step(action)
            recorder.step(action, result)
            return result

        def recorded_place(state):
            obs = place(state)
            recorder.drawn(obs)
            return obs

        def recorded_close():
            recorder.finish()
            return close()

        def safe(f):
            def call(*args):
                try:
                    return f(*args) or {}
                except Exception as e:  # noqa: BLE001
                    return {"error": f"{type(e).__name__}: {e}"}

            return call

        env.step, env.set_init_state, env.close = (
            recorded_step,
            recorded_place,
            recorded_close,
        )
        env.record_begin = safe(recorder.begin)
        env.record_turn = safe(recorder.turn)
        env.record_steps = safe(
            lambda: {"steps": len(recorder.actions) if recorder.dir else 0}
        )
        env.record_hold, env.record_back = safe(recorder.hold), safe(recorder.back)
        if placed:
            # The first step taken (RLinf's settling, before ``record_begin``) brings the observation.
            recorder.drawn(None)
        return env

    return fn
