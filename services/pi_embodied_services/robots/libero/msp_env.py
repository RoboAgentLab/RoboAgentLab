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

"""LIBERO from an MSP service, in the place of RLinf's ``LiberoEnv`` under the env server's facade (``--msp``).

The simulator runs where the service runs it (Open X-Simulation's LIBERO tasks, ``libero-<suite>-<NN>``, and
LIBERO-plus's, ``libero-<suite>-plus-<NNNN>``); this
process only speaks the protocol (``gym_bridge/adapters/msp.py``). The facade and every tool on it stay as they
are: this class answers what the facade asks of ``LiberoEnv``, in the same shapes.

- ``reset()`` closes the run and starts another with the same seed (the task's released initial state number
  seed modulo their count; a LIBERO-plus task's own reset, its placement drawn from the seed, as RLinf starts
  it), then takes RLinf's fifteen zero-action steps with the gripper open.
- ``step`` clips the action to [-1, 1], as robosuite does, and reads the cameras and the arm at the new step.
  Success is the task's own predicate, latched (``info["episode"]["success_once"]``); the reward is 1 on a step
  where it holds; the episode is truncated ``max_episode_steps`` steps after the reset, or when the run ends.
- ``render_camera`` and ``get_camera_meta`` serve the sizes the service renders (256, 512 and 1024, square), as
  LIBERO hands them over: the bottom row first and the depth buffer normalized between the near and far planes.
- ``env.workers[0].env_call`` answers ``ground_truth_poses`` and ``robot_base_pose`` from the service's ground
  truth channels, and ``collision_world``, ``grip_geometry`` and ``touch_state`` from its MuJoCo channels
  (``mujoco/...``): the model is compiled here once from its MJCF text, without its textures, for its names and
  fixed sizes; the poses, sensor values and contacts are the simulator's own at this step, not recomputed.
- A rehearsal (``rehearse_take`` / ``rehearse_put``, code mode's ``rehearse``) runs in a second run of the
  task: the same seed and the episode's actions so far, checked against the episode's simulator state, takes
  the calls until the rehearsal ends and is then closed. The episode's own run is never stepped by it.
- Any other call goes to the service's ``call_extension``: what ``msp_hooks.attach`` added in the service's
  worker (SPAR's setpoint motions, ETA0's measurement and goal). ``make`` names that function to the launcher.
  What is not among them (MotorMind's rig, recording) comes back as ``{"error": ...}``, which the facade
  raises, and ``main`` refuses the flags that depend on them.
"""

from __future__ import annotations

import base64
import os
import sys
import time
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from pi_embodied_services.robots.gym_bridge.adapters import msp
from pi_embodied_services.robots.gym_bridge.adapters.clone import Refusal
from pi_embodied_services.robots.libero import msp_hooks
from pi_embodied_services.utils import collision, ground_truth
from pi_embodied_services.utils.geometry import mujoco_grip_state
from pi_embodied_services.utils.touch import mujoco_touch_state

#: The suites the service registers, and the short name in its task ids.
SUITES = {
    "libero_spatial": "spatial",
    "libero_object": "object",
    "libero_goal": "goal",
    "libero_10": "10",
    "libero_90": "90",
}
#: LIBERO-PRO's suites the service registers: four of LIBERO's, each perturbed four ways (the published task files).
SUITES.update(
    {
        f"{suite}_{kind}": f"{SUITES[suite]}-{kind}"
        for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10")
        for kind in ("lan", "object", "swap", "task")
    }
)
#: LIBERO-plus's suites: the package gives LIBERO's four names to its own, far longer, task lists.
PLUS_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
#: LIBERO's camera names and the service's channel names for them.
CAMERAS = {"agentview": "agentview", "robot0_eye_in_hand": "wrist"}
#: The sizes the service renders: the last step's frame, and two it renders when read.
SIZES = (256, 512, 1024)
#: RLinf's zero-action steps after every reset (``LiberoEnv.reset``).
RESET_STEPS = 15
#: What the arm's part of LIBERO's raw observation is called there and in the service's channels.
ARM = {
    "robot0_eef_pos": "eef_pos",
    "robot0_eef_quat": "eef_quat",
    "robot0_gripper_qpos": "gripper_qpos",
    "robot0_joint_pos": "joint_pos",
}
#: Read at every step: the two cameras as LIBERO's raw observation has them, and the arm.
STEP_CHANNELS = ("rgb/agentview", "rgb/wrist", *ARM.values())
TRUTH = "truth/pose/"
BASE = "robot0_base"
#: The service's MuJoCo channels (Open X-Simulation's ``msp/mujoco_io.py``): the model's text, and what the
#: simulator holds at a step. A contact row is geom1, geom2, efc_address, dist, pos 3, frame 9, force 6.
MODEL = "mujoco/xml"
HELD = {
    "xpos": "mujoco/xpos",
    "geom_xpos": "mujoco/geom_xpos",
    "geom_xmat": "mujoco/geom_xmat",
    "site_xpos": "mujoco/site_xpos",
    "site_xmat": "mujoco/site_xmat",
    "sensordata": "mujoco/sensordata",
}
CONTACTS = "mujoco/contacts"
#: What two runs of a task are compared by: the simulator's integration state, else the arm.
STATE = "mujoco/state"


def task_id(suite: str, task: int, plus: bool = False) -> str:
    """The service's id of ``task`` in ``suite``; with ``plus`` in LIBERO-plus's suite of that name."""
    if plus:
        if suite not in PLUS_SUITES:
            raise Refusal(
                f"--msp serves LIBERO-plus's {sorted(PLUS_SUITES)}, not {suite!r}"
            )
        return f"libero-{SUITES[suite]}-plus-{int(task):04d}"
    if suite not in SUITES:
        raise Refusal(
            f"--msp serves {sorted(SUITES)}, not {suite!r} (LIBERO-PRO's other suites are not registered)"
        )
    return f"libero-{SUITES[suite]}-{int(task):02d}"


def axis_angle(quat_xyzw) -> np.ndarray:
    """robosuite's ``quat2axisangle`` (RLinf's state vector uses it)."""
    q = np.asarray(quat_xyzw, dtype=np.float64).reshape(4).copy()
    q[3] = min(1.0, max(-1.0, q[3]))
    den = np.sqrt(1.0 - q[3] * q[3])
    if np.isclose(den, 0.0):
        return np.zeros(3)
    return (q[:3] * 2.0 * np.arccos(q[3])) / den


def wire(value):
    """A call's arguments as the service's extensions take them: JSON, an array as its bytes."""
    if isinstance(value, np.ndarray):
        data = base64.b64encode(np.ascontiguousarray(value).tobytes()).decode("ascii")
        return {
            "__ndarray__": data,
            "dtype": str(value.dtype),
            "shape": list(value.shape),
        }
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): wire(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [wire(v) for v in value]
    return value


def unwire(value):
    """A call's result, its arrays as arrays again."""
    if isinstance(value, dict):
        if "__ndarray__" in value:
            raw = base64.b64decode(value["__ndarray__"])
            return (
                np.frombuffer(raw, dtype=value["dtype"]).reshape(value["shape"]).copy()
            )
        if "__bytes__" in value:
            return base64.b64decode(value["__bytes__"])
        return {k: unwire(v) for k, v in value.items()}
    if isinstance(value, list):
        return [unwire(v) for v in value]
    return value


def load_mujoco():
    """The mujoco package, loaded without a GL library: nothing renders in this process (the env server
    names EGL for the simulator it otherwise runs itself, and a host may have none)."""
    if "mujoco" not in sys.modules:
        held = os.environ.get("MUJOCO_GL")
        os.environ["MUJOCO_GL"] = "disable"
        try:
            import mujoco  # noqa: F401
        except ImportError as e:
            raise Refusal(
                "the collision world, grip geometry and touch of an MSP run need the mujoco package here"
            ) from e
        finally:
            if held is None:
                del os.environ["MUJOCO_GL"]
            else:
                os.environ["MUJOCO_GL"] = held
    return sys.modules["mujoco"]


class _Model:
    """A compiled model under the names robosuite's wrapper gives it (``<kind>_name2id``, ``<kind>_id2name``);
    everything else is the model's own."""

    def __init__(self, raw):
        self._model = raw

    def __getattr__(self, name: str):
        kind, _, way = name.rpartition("_")
        if way in ("name2id", "id2name") and kind:
            mujoco = load_mujoco()
            obj = getattr(mujoco.mjtObj, "mjOBJ_" + kind.upper())
            if way == "id2name":
                return lambda i: mujoco.mj_id2name(self._model, obj, int(i))

            def name2id(text: str) -> int:
                i = mujoco.mj_name2id(self._model, obj, text)
                if i < 0:
                    raise ValueError(f"the model has no {kind} {text!r}")
                return i

            return name2id
        return getattr(self._model, name)


def compile_model(text: str) -> _Model:
    """The model of an MJCF text, without its textures (they change no pose, size or contact)."""
    mujoco = load_mujoco()
    root = ET.fromstring(text)
    for asset in root.iter("asset"):
        for texture in list(asset.findall("texture")):
            asset.remove(texture)
        for material in asset.findall("material"):
            material.attrib.pop("texture", None)
    return _Model(mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode")))


class _Worker:
    """What the facade asks of the env's worker process: ``env_call``."""

    def __init__(self, env: MspLiberoEnv):
        self._env = env
        self._touch_ids: dict = {}

    def env_call(self, method: str, args=(), kwargs=None, target: str = "self"):
        try:
            if method == "ground_truth_poses":
                return self._env.truth_poses()
            if method == "robot_base_pose":
                return self._env.truth_poses((BASE,))[BASE]
            if method == "collision_world":
                sim = self._env.sim()
                base = sim.data.xpos[sim.model.body_name2id(BASE)]
                return {"obstacles": collision.mujoco_collision_world(sim, base)}
            if method == "grip_geometry":
                return mujoco_grip_state(self._env.sim(contacts=True))
            if method == "touch_state":
                given = dict(zip(("objects",), args or ()), **(kwargs or {}))
                sim = self._env.sim(contacts=True)
                return mujoco_touch_state(
                    sim,
                    objects=bool(given.get("objects", False)),
                    cache=self._touch_ids,
                    force=lambda i: sim.data.contact[i].force,
                )
            if method == "rehearse_take":
                return self._env.rehearse_take()
            if method == "rehearse_put":
                return self._env.rehearse_put()
        except Exception as e:  # noqa: BLE001  as the worker's own calls: a result, not a dead worker
            return {"error": f"{type(e).__name__}: {e}"}
        try:
            return self._env.extension(method, args or (), kwargs or {})
        except Exception as e:  # noqa: BLE001
            return {
                "error": f"{method} is not among the calls the MSP service's worker answers ({e})"
            }


class _Inner:
    """``LiberoEnv.env``: the workers and the close."""

    def __init__(self, env: MspLiberoEnv):
        self.workers = [_Worker(env)]
        self._env = env

    def close(self) -> None:
        self._env.shut()


class MspLiberoEnv:
    """One LIBERO task of an MSP service, as the facade's ``LiberoEnv`` (see the module doc)."""

    def __init__(
        self,
        link: msp.Link,
        *,
        suite: str,
        task: int,
        seed: int,
        max_episode_steps: int = 10000,
        wait_s: float = 600.0,
        poll_s: float = 0.5,
        plus: bool = False,
    ):
        self._link = link
        self.task = task_id(suite, task, plus)
        self._seed = int(seed)
        self._max = int(max_episode_steps)
        self._wait, self._poll = float(wait_s), float(poll_s)
        # The run the calls go to (its id, step, whether it ended, the actions it took), and under a rehearsal
        # the episode's own (``live``). Not this module's class, so that a snapshot of this object
        # (``sim_snapshot.take_graph``) holds it as it is and leaves the two runs to rehearse_take / rehearse_put.
        self._at = SimpleNamespace(run=None, step=0, ended=False, actions=[], live=None)
        self._reset_in_place = True
        self._once = False
        self._elapsed = 0
        self._return = 0.0
        self._channels: dict[str, dict] = {}
        self._range: tuple[float, float] | None = None
        self._model: _Model | None = None
        self.receipt: dict | None = None
        self.current_raw_obs: list = [None]
        self.task_descriptions: list = [None]
        self.env = _Inner(self)

    # ---- the run ----

    _run = property(
        lambda self: self._at.run, lambda self, v: setattr(self._at, "run", v)
    )
    _step = property(
        lambda self: self._at.step, lambda self, v: setattr(self._at, "step", v)
    )
    _ended = property(
        lambda self: self._at.ended, lambda self, v: setattr(self._at, "ended", v)
    )

    def _start(self, at: SimpleNamespace) -> tuple[dict, dict]:
        """A new run of the task into ``at``, at step 0: its receipt and its first state."""
        receipt = self._link.call(
            "start_run", task_id=self.task, controller="agent", seed=self._seed
        )
        at.run, at.step, at.ended, at.actions = receipt["run_id"], 0, False, []
        deadline = time.monotonic() + self._wait
        while receipt["state"] not in msp.LIVE:
            if receipt["state"] in msp.TERMINAL or receipt["state"] == "unknown":
                raise Refusal(
                    f"MSP run {at.run} of {self.task} is {receipt['state']} before any action: {receipt!r}"
                )
            if time.monotonic() >= deadline:
                raise Refusal(
                    f"MSP run {at.run} of {self.task} was not ready within {self._wait:g} s"
                )
            time.sleep(self._poll)
            receipt = self._link.call("get_run", run_id=at.run)
        state = self._link.call("observe", run_id=at.run)
        if state.get("step_index") != 0:
            raise Refusal(
                f"MSP run {at.run} starts at step {state.get('step_index')!r}, not 0"
            )
        spec = state.get("action_spec") or {}
        if list(spec.get("shape") or []) != [7]:
            raise Refusal(
                f"{self.task} states the action {spec!r}, not LIBERO's seven numbers"
            )
        at.ended = bool(state.get("ended"))
        return receipt, state

    def _open(self) -> dict:
        self.receipt, state = self._start(self._at)
        described = self._link.call("describe_sensors", run_id=self._run)
        self._channels = dict(described.get("channels") or described)
        missing = [c for c in STEP_CHANNELS if c not in self._channels]
        if missing:
            raise Refusal(f"{self.task} has no channel {missing}")
        text = (state.get("native_state") or {}).get("instruction")
        self.task_descriptions = [text if isinstance(text, str) else None]
        return state

    def _close_run(self) -> None:
        at, live = self._at, self._at.live
        twin = at.run if live is not None else None
        run = live.run if live is not None else at.run
        at.run, at.live = None, None
        try:
            if twin is not None:
                self._link.call("close_run", run_id=twin)
        finally:
            if run is not None:
                self.receipt = self._link.call("close_run", run_id=run)

    def shut(self) -> None:
        try:
            self._close_run()
        finally:
            self._link.close()

    def _read(
        self, channels: Sequence[str], at: SimpleNamespace | None = None
    ) -> dict[str, np.ndarray]:
        at = self._at if at is None else at
        if at.run is None:
            raise Refusal("no episode is open: reset first")
        unknown = [c for c in channels if c not in self._channels]
        if unknown:
            raise Refusal(f"{self.task} has no channel {unknown}")
        frame = self._link.call(
            "read_sensors",
            run_id=at.run,
            channels=list(channels),
            expected_step=at.step,
        )
        if frame.get("step_index") != at.step:
            raise Refusal(
                f"MSP read step {frame.get('step_index')!r} of run {at.run}, not step {at.step}"
            )
        return {c: msp.decode(frame["samples"][c]) for c in channels}

    # ---- a rehearsal: a second run of the task, brought to where the episode is ----

    def rehearse_take(self) -> dict:
        """Start a second run with the episode's seed, give it the episode's actions so far, check that its
        simulator is where the episode's is, and send the calls there until ``rehearse_put``."""
        at = self._at
        if at.live is not None:
            raise Refusal("a rehearsal is already open")
        if at.run is None:
            raise Refusal("no episode is open: reset first")
        twin = SimpleNamespace(run=None, step=0, ended=False, actions=[])
        try:
            self._start(twin)
            for action in at.actions:
                state = self._link.call(
                    "step", run_id=twin.run, expected_step=twin.step, action=action
                )
                twin.step += 1
                twin.ended = bool(state.get("ended"))
            twin.actions = list(at.actions)
            same = [STATE] if STATE in self._channels else list(ARM.values())
            here, there = self._read(same), self._read(same, twin)
            if not all(np.array_equal(here[c], there[c]) for c in same):
                raise Refusal(
                    f"a second run of {self.task} with the same seed and the same {len(at.actions)} actions is "
                    "not where the episode is, so a rehearsal in it would say nothing of the episode"
                )
        except BaseException:
            if twin.run is not None:
                try:
                    self._link.call("close_run", run_id=twin.run)
                except Exception:  # noqa: BLE001  the first failure is the one to report
                    pass
            raise
        at.live = SimpleNamespace(
            run=at.run, step=at.step, ended=at.ended, actions=at.actions
        )
        at.run, at.step, at.ended, at.actions = (
            twin.run,
            twin.step,
            twin.ended,
            twin.actions,
        )
        return {}

    def rehearse_put(self) -> dict:
        """Close the rehearsal's run; the calls go to the episode's own again, which it never stepped."""
        at, live = self._at, self._at.live
        if live is None:
            raise Refusal("no rehearsal is open")
        twin = at.run
        at.run, at.step, at.ended, at.actions = (
            live.run,
            live.step,
            live.ended,
            live.actions,
        )
        at.live = None
        if twin is not None:
            self._link.call("close_run", run_id=twin)
        return {}

    # ---- the observation ----

    def _raw(self) -> dict:
        got = self._read(STEP_CHANNELS)
        raw = {name: np.array(got[channel]) for name, channel in ARM.items()}
        for camera, channel in CAMERAS.items():
            # LIBERO's raw frames have the bottom row first; the service's are upright.
            raw[camera + "_image"] = np.ascontiguousarray(got["rgb/" + channel][::-1])
        return raw

    def _wrap(self, raw: Mapping[str, Any]) -> dict:
        """RLinf's wrapped observation (``LiberoEnv._wrap_obs``), with the leading env dimension."""
        state = np.concatenate(
            [
                raw["robot0_eef_pos"],
                axis_angle(raw["robot0_eef_quat"]),
                raw["robot0_gripper_qpos"],
            ]
        )
        return {
            # RLinf turns the raw frames by 180 degrees (its policies' training frames).
            "main_images": np.ascontiguousarray(raw["agentview_image"][::-1, ::-1])[
                None
            ],
            "wrist_images": np.ascontiguousarray(
                raw["robot0_eye_in_hand_image"][::-1, ::-1]
            )[None],
            # Single precision, as RLinf's.
            "states": state.astype(np.float32)[None],
            "task_descriptions": list(self.task_descriptions),
        }

    def _advance(self, action) -> tuple[dict, bool]:
        """One step of the run: the raw observation after it and whether the task's predicate holds."""
        if self._run is None:
            raise Refusal("no episode is open: reset first")
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.shape != (7,) or not np.isfinite(a).all():
            raise Refusal(
                f"a LIBERO action is seven finite numbers, not {a.tolist()!r}"
            )
        sent = np.clip(a, -1.0, 1.0).tolist()
        state = self._link.call(
            "step",
            run_id=self._run,
            expected_step=self._step,
            action=sent,
        )
        if state.get("step_index") != self._step + 1:
            raise Refusal(
                f"MSP run {self._run} answered step {state.get('step_index')!r} after step {self._step}"
            )
        self._step += 1
        self._ended = bool(state.get("ended"))
        self._at.actions.append(sent)
        raw = self._raw()
        self.current_raw_obs = [raw]
        return raw, bool(state.get("success"))

    # ---- what the facade asks of LiberoEnv ----

    def _reopen(self) -> None:
        """The next episode at step 0: in the run's live worker when the service has ``reset_run`` (the same
        task, this seed, no new process), else a new run."""
        at = self._at
        if at.run is not None and at.live is None and self._reset_in_place:
            try:
                state = self._link.call("reset_run", run_id=at.run, seed=self._seed)
            except Exception:  # noqa: BLE001  (a service without the tool, or a run that cannot take it)
                self._reset_in_place = False
            else:
                if state.get("step_index") != 0:
                    raise Refusal(
                        f"MSP run {at.run} is at step {state.get('step_index')!r} after reset_run, not 0"
                    )
                at.step, at.ended, at.actions = 0, bool(state.get("ended")), []
                return
        self._close_run()
        self._open()

    def reset(self, seed: int | None = None):
        if seed is not None:
            self._seed = int(seed)
        self._reopen()
        idle = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
        raw = None
        for _ in range(RESET_STEPS):
            raw, _ = self._advance(idle)
        self._once, self._elapsed, self._return = False, 0, 0.0
        return self._wrap(raw), {}

    def step(self, actions=None, auto_reset: bool = True):
        raw, success = self._advance(np.asarray(actions).reshape(-1, 7)[0])
        self._elapsed += 1
        reward = float(success)
        self._return += reward * (not self._once)
        self._once = self._once or success
        truncated = self._ended or self._elapsed >= self._max
        info = {
            "episode": {
                "success_once": np.array([self._once]),
                "return": np.array([self._return]),
                "episode_len": np.array([self._elapsed]),
                "success_at_end": np.array([success]),
            }
        }
        return (
            self._wrap(raw),
            np.array([reward], dtype=np.float32),
            np.array([False]),
            np.array([truncated]),
            info,
        )

    def chunk_step(self, chunk_actions):
        chunk = np.asarray(chunk_actions).reshape(1, -1, 7)
        obs, rewards, truncs, infos = [], [], [], []
        for action in chunk[0]:
            o, r, _, t, i = self.step(action[None])
            obs.append(o)
            rewards.append(r)
            truncs.append(t)
            infos.append(i)
        truncations = np.zeros((1, len(obs)), dtype=bool)
        truncations[:, -1] = np.any(truncs)
        return (
            obs,
            np.stack(rewards, axis=1),
            np.zeros((1, len(obs)), dtype=bool),
            truncations,
            infos,
        )

    def _camera(self, camera_name: str, height: int, width: int) -> str:
        if camera_name not in CAMERAS:
            raise Refusal(
                f"--msp serves the cameras {sorted(CAMERAS)}, not {camera_name!r}"
            )
        if int(height) != int(width) or int(height) not in SIZES:
            raise Refusal(
                f"--msp renders square frames of {list(SIZES)} pixels, not {height}x{width}"
            )
        tail = CAMERAS[camera_name]
        return tail if int(height) == SIZES[0] else f"{tail}/{int(height)}"

    def _depth_range(self) -> tuple[float, float]:
        if self._range is None:
            near, far = self._read(["camera/depth_range"])["camera/depth_range"]
            self._range = (float(near), float(far))
        return self._range

    def render_camera(
        self,
        camera_name: str = "agentview",
        height: int = 1024,
        width: int = 1024,
        depth: bool = False,
    ):
        tail = self._camera(camera_name, height, width)
        if not depth:
            return np.ascontiguousarray(
                self._read(["rgb/" + tail])["rgb/" + tail][::-1]
            )
        got = self._read(["rgb/" + tail, "depth/" + tail])
        near, far = self._depth_range()
        metres = got["depth/" + tail].astype(np.float64)
        # MuJoCo's depth buffer: z = near / (1 - buffer * (1 - near / far)).
        buffer = (1.0 - near / np.maximum(metres, near)) / (1.0 - near / far)
        return (
            np.ascontiguousarray(got["rgb/" + tail][::-1]),
            np.ascontiguousarray(buffer[::-1].astype(np.float32))[..., None],
        )

    def get_camera_meta(
        self, camera_name: str = "agentview", height: int = 256, width: int = 256
    ) -> dict:
        tail = self._camera(camera_name, height, width)
        k, pose = f"camera/{tail}/intrinsics", f"camera/{CAMERAS[camera_name]}/pose"
        got = self._read([k, pose])
        near, far = self._depth_range()
        return {
            "camera_name": camera_name,
            "height": int(height),
            "width": int(width),
            "intrinsic_K": got[k].tolist(),
            "extrinsic_cam2world": got[pose].tolist(),
            "depth_near": near,
            "depth_far": far,
        }

    def truth_poses(self, names: Sequence[str] | None = None) -> dict:
        """World poses from the service's ground truth: LIBERO's object list (the default) or ``names``."""
        if names is None:
            names = sorted(
                c.removeprefix(TRUTH)
                for c in self._channels
                if c.startswith(TRUTH) and c != TRUTH + BASE
            )
        got = self._read([TRUTH + n for n in names])
        return {
            n: ground_truth.pose(got[TRUTH + n][:3], got[TRUTH + n][3:]) for n in names
        }

    def extension(
        self, method: str, args: Sequence = (), kwargs: Mapping | None = None
    ):
        """A call to what the launcher's extensions added in the service's worker (``msp_hooks.py``)."""
        if self._run is None:
            raise Refusal("no episode is open: reset first")
        answer = self._link.call(
            "call_extension",
            run_id=self._run,
            method=method,
            expected_step=self._step,
            args=wire(list(args)),
            kwargs=wire(dict(kwargs or {})),
        )
        return unwire(answer["result"])

    def sim(self, contacts: bool = False) -> SimpleNamespace:
        """The simulator at this step as the ``sim.model`` / ``sim.data`` pair the MuJoCo helpers read
        (``utils/collision.py``, ``geometry.py``, ``touch.py``): the model compiled once per process from the
        service's MJCF text (every run of a task has the same one), the data the service's own arrays."""
        if self._model is None:
            text = self._read([MODEL])[MODEL]
            self._model = compile_model(text.tobytes().decode("utf-8"))
        m = self._model
        wanted = {k: c for k, c in HELD.items() if c in self._channels}
        got = self._read([*wanted.values(), *([CONTACTS] if contacts else [])])
        data = SimpleNamespace(**{k: got[c] for k, c in wanted.items()})
        for k, n in (("xpos", m.nbody), ("geom_xpos", m.ngeom), ("site_xpos", m.nsite)):
            if len(getattr(data, k)) != n:
                raise Refusal(
                    f"the model compiled from {MODEL} has {n} rows of {k}, the service {len(getattr(data, k))}"
                )
        data.body_xpos = data.xpos
        if not hasattr(data, "sensordata"):
            data.sensordata = np.zeros(0)
        if contacts:
            rows = got[CONTACTS]
            rows = rows[rows[:, 0] >= 0]
            data.contact = [
                SimpleNamespace(
                    geom1=int(r[0]),
                    geom2=int(r[1]),
                    efc_address=int(r[2]),
                    dist=float(r[3]),
                    pos=r[4:7],
                    frame=r[7:16],
                    force=r[16:22],
                )
                for r in rows
            ]
            data.ncon = len(data.contact)
        return SimpleNamespace(model=m, data=data)


def make(
    suite: str,
    task: int,
    seed: int,
    *,
    launcher: Sequence[str] | str | None = None,
    max_episode_steps: int = 10000,
    timeout_s: float = 600.0,
    record_dir: str | None = None,
    plus: bool = False,
) -> MspLiberoEnv:
    """The LIBERO task behind the service that ``launcher`` starts (``gym_bridge/adapters/msp.py``). With
    ``record_dir`` the service's worker records every episode there (``oxs/record.py``): a folder it can write.
    With ``plus`` the task is LIBERO-plus's of that suite and number."""
    # The service's worker loads this package's hooks (msp_hooks.py), from where this process has the package.
    package = Path(__file__).resolve().parents[3]
    paths = filter(None, [str(package), os.environ.get("PYTHONPATH")])
    link = msp.StdioLink(
        msp.launcher_command(launcher),
        timeout_s=timeout_s,
        env={
            "OXS_WORKER_EXTENSIONS": msp_hooks.ENTRY,
            "PYTHONPATH": os.pathsep.join(paths),
            **(
                {msp_hooks.RECORD_DIR: str(Path(record_dir).resolve())}
                if record_dir
                else {}
            ),
        },
    )
    try:
        return MspLiberoEnv(
            link,
            suite=suite,
            task=task,
            seed=seed,
            max_episode_steps=max_episode_steps,
            plus=plus,
        )
    except BaseException:
        link.close()
        raise
