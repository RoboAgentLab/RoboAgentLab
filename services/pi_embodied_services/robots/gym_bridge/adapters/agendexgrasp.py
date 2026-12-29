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

"""AgenDexGrasp's cross-embodiment grasp in MuJoCo behind the gym bridge: an arm with a five-finger hand lifts an
object, and the planner picks which of the repository's preset grasp programs to try.

AgenDexGrasp (https://github.com/ForthgoerGa/AgenDexGrasp, MIT, arXiv 2612.37328) has a coding agent write closed-loop
Python policies for dexterous grasping. A kept policy needs no model: 120 times a second it turns the object's and the
support's point clouds and the measured joint angles into joint targets for the arm and the hand, with the grasp
planned once from the robot's own geometry. Its cross-embodiment experiment (``experiments/cross_embodiment``) runs
that policy in MuJoCo on 80 arm, hand and mount combinations. Nothing of it is copied here. The adapter imports the
experiment's modules from a clone at the pinned commit, which the operator puts under the weights directory::

    git clone https://github.com/ForthgoerGa/AgenDexGrasp ${PI_EMBODIED_WEIGHTS:-~/.cache/pi-embodied}/agendexgrasp
    git -C ${PI_EMBODIED_WEIGHTS:-~/.cache/pi-embodied}/agendexgrasp checkout 8f7959ca

    python -m pi_embodied_services.robots.gym_bridge.env_server \\
        --env pi_embodied_services.robots.gym_bridge.adapters.agendexgrasp:make

This Python needs what the experiment needs (``experiments/cross_embodiment/requirements.txt`` of the clone: numpy,
scipy, trimesh, fast-simplification, mujoco) and no GPU. The robot descriptions and three sample objects come with the
clone; the two object banks of the paper's protocol do not, and are not needed here.

One episode is one robot (``cell``: ``Hand.Arm.ArmMount.HandMount``, by default ``XHand.xArm7.Table.Vertical``), one
object (``object``: ``mug``, ``box`` or ``cylinder`` of the clone's samples, or the path of a single-link URDF) and
one placement of it on the table (the clone's bank index: ``index`` plus the episode's seed). The planner's action is
one number: which grasp program to try, by position among the clone's own preset variations of its shared policy
(``cloud_grasp.profiles.candidates``: the unchanged policy first, then seven variations of approach, pitch and finger
timing). One step is one whole attempt, 4 s at 120 Hz, from the same settled start every time, so attempts do not
disturb each other. Success is the clone's own rule: the object held 100 mm above its start, in contact with the
hand, for 121 samples in a row.

What this is and is not, declared. In the paper the tuner is a coding agent that rewrites the policy's code and keeps
a change after a paired comparison. Here the planner only chooses among the eight variations the repository ships,
with the outcome of each attempt as its feedback. An attempt is simulated time only: the simulation does not advance
between calls, and a run through this adapter says nothing of a planner's latency (``timing``, the bridge's
``env.get_env_meta``).

What the adapter needs of the clone is the protocol below (:class:`Trial`). The tests run a stand-in with that
protocol. :func:`bind` is the one place that knows the clone's own modules; read its doc before the first run on a
host.

The check that an attempt here is the clone's own needs no model::

    python -m pi_embodied_services.robots.gym_bridge.adapters.agendexgrasp --out check.json

runs every grasp program once through the environment and once through the clone's own ``simulation.rollout.run``
on the same robot, object and index, and refuses when a result differs.
"""

from __future__ import annotations

import argparse
import copy
import importlib
import inspect
import json
import math
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from pi_embodied_services.robots.gym_bridge.adapters.base import Box, EnvAdapter
from pi_embodied_services.robots.gym_bridge.adapters.clone import (  # noqa: F401 (head_commit: its tests)
    Refusal,
    head_commit,
    locate_clone,
    weights_dir,
)

#: The bridge's ``--env`` for this adapter.
ENV = "pi_embodied_services.robots.gym_bridge.adapters.agendexgrasp:make"
REPO = "https://github.com/ForthgoerGa/AgenDexGrasp"
#: The commit the adapter was written against; the clone's checked-out commit must start with it.
COMMIT = "8f7959ca"
#: The clone's folder under the weights directory.
CLONE = "agendexgrasp"
#: The experiment's folder in the clone: its modules import each other from there by bare name.
EXPERIMENT = ("experiments", "cross_embodiment")
#: The clone's sample objects, by the name the ``object`` option takes.
SAMPLES_DIR = ("assets", "sample_objects")
OBJECTS = ("mug", "box", "cylinder")
#: The registry modules an episode of this environment runs (the bridge's ``env.get_env_meta`` passes them on).
MODULES = ("exec/primitive",)
#: The robot and the placement an episode has unless the kwargs name others.
CELL = "XHand.xArm7.Table.Vertical"
INDEX = 20000
#: Attempts an episode has unless the kwargs name another number.
ATTEMPTS = 4
#: The clone's profile the grasp programs are variations of (``cloud_grasp.profiles.program``).
PROFILE = "shared"
#: The clone's attempt: control ticks (0 to 480), ticks a second, physics steps a tick, and the physics steps the
#: scene settles for before the first tick (``simulation.rollout.run``).
TICKS, HZ, SUBSTEPS, SETTLE = 481, 120, 4, 960
#: The picture ``render()`` gives, height and width in pixels.
FRAME = (480, 640)
#: The colours the picture gives the object and the hand's links (red, green, blue, opacity).
OBJECT_RGBA, HAND_RGBA = (0.95, 0.55, 0.1, 1.0), (0.75, 0.78, 0.85, 1.0)
#: What an attempt reports, in the order the observation lists it.
OUTCOME = ("feasible", "consecutive", "peak_lift_m", "final_lift_m", "held")


# ---- what the adapter needs of the clone ----


class Trial(Protocol):
    """One robot and one object, and the attempts on it."""

    #: The grasp programs, by name, in the order the action counts them.
    programs: Sequence[str]
    #: Samples in a row that are success (the clone's ``criterion.SAMPLES``).
    needed: int
    #: The lift, in metres, a sample must hold (the clone's ``criterion.LIFT_M``).
    lift_m: float

    def load(self, index: int) -> Mapping[str, Any]:
        """Place the object by this bank index and let the scene settle: the object's ``size_m`` (its bounding
        box, x, y, z) and ``start_m`` (where it rests). Every attempt until the next load starts from here."""

    def attempt(self, program: int) -> Mapping[str, Any]:
        """Run this grasp program for one whole attempt from the settled start: :data:`OUTCOME` by name
        (``feasible``: the program found a grasp it could reach; ``consecutive``: the longest run of samples that
        held the lift in contact; ``peak_lift_m`` and ``final_lift_m``: the object's height above its start;
        ``held``: the last sample was in contact above the lift), and ``fault`` when the simulation broke."""

    def frame(self) -> np.ndarray | None:
        """The scene as the last attempt left it (the settled start before any), ``uint8 [H, W, 3]``, or None
        without a renderer."""

    def close(self) -> None: ...


# ---- the clone ----


def locate(clone: str | os.PathLike | None = None) -> Path:
    """The clone's directory (``clone``, else :data:`CLONE` under :func:`weights_dir`), checked by
    :func:`~.clone.locate_clone`."""
    return locate_clone(
        Path(clone).expanduser() if clone else weights_dir() / CLONE,
        name="AgenDexGrasp",
        repo=REPO,
        commit=COMMIT,
        then=", then pip install -r experiments/cross_embodiment/requirements.txt in this Python",
    )


def clone_module(clone: Path, name: str) -> Any:
    """A module of the clone's experiment, imported from it (the experiment's folder goes first on ``sys.path``:
    its modules import each other by bare name). A module of that name already imported from elsewhere is refused,
    not replaced."""
    root = clone.resolve().joinpath(*EXPERIMENT)
    if not root.is_dir():
        raise Refusal(f"AgenDexGrasp's experiment is not at {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        module = importlib.import_module(name)
    except ImportError as e:
        raise Refusal(
            f"AgenDexGrasp's {name} does not import in this Python (pip install -r "
            f"{root / 'requirements.txt'}): {e}"
        ) from None
    file = getattr(module, "__file__", None)
    if file is None or root not in Path(file).resolve().parents:
        raise Refusal(
            f"the module {name!r} was imported from {file}, not from AgenDexGrasp's clone at {root}: another "
            "module of that name is on this Python's path"
        )
    return module


def object_urdf(clone: Path, given: str | os.PathLike) -> Path:
    """The object's URDF: one of the clone's samples by name (:data:`OBJECTS`), or a path."""
    text = str(given)
    if text in OBJECTS:
        path = clone.joinpath(*SAMPLES_DIR, text + ".urdf")
    elif text.endswith(".urdf"):
        path = Path(text).expanduser()
    else:
        raise ValueError(
            f"object is one of {', '.join(OBJECTS)} (the clone's samples) or the path of a .urdf, not {text!r}"
        )
    if not path.is_file():
        raise Refusal(f"the object's URDF is not at {path}")
    return path


# ---- the seam: all this file assumes of AgenDexGrasp's own Python ----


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
            f"the seam of adapters/agendexgrasp.py assumes {what}, {n} argument{'s' if n != 1 else ''}; at "
            f"{COMMIT} the signature is {sig}: correct bind() against the clone's source"
        ) from None


def _has(module: Any, name: str, what: str) -> Any:
    """A name of a module of the clone, refused when the module has none."""
    if not hasattr(module, name):
        raise Refusal(
            f"the seam of adapters/agendexgrasp.py assumes {what}; the clone at {COMMIT} has no "
            f"{module.__name__}.{name}: correct bind() against the clone's source"
        )
    return getattr(module, name)


def split_cell(cell: str, hands: Sequence[str], mounts: Sequence[str]) -> str:
    """``cell`` checked against the clone's own tables: a hand it knows, and an arm on a mount it has measured."""
    parts = str(cell).split(".")
    if len(parts) != 4 or not all(parts):
        raise ValueError(
            f"cell is Hand.Arm.ArmMount.HandMount (as {CELL}), not {cell!r}"
        )
    if parts[0] not in hands:
        raise ValueError(
            f"cell names the hand {parts[0]!r}; the clone has {', '.join(sorted(hands))}"
        )
    if ".".join(parts[1:]) not in mounts:
        raise ValueError(
            f"cell names the arm and mounts {'.'.join(parts[1:])!r}; the clone has {', '.join(sorted(mounts))}"
        )
    return str(cell)


def bind(clone: Path, cell: str, urdf: Path, render: bool) -> Trial:
    """The clone's own experiment as a :class:`Trial`.

    This is the seam: nothing outside it knows the clone. The robot is the clone's ``simulation.rigs.build(cell)``,
    the object its ``simulation.objects.prepare(urdf, index)``, the grasp programs its
    ``cloud_grasp.profiles.candidates(program("shared", cell))``. An attempt is what the clone's
    ``simulation.rollout.run`` does for one program, call for call and in the same order: the model from
    ``compile_model`` with ``enable_interdigit``, the arm at its home and the hand open, 960 physics steps to settle,
    then 481 ticks of ``Controller.step`` on the object's cloud at its pose, the support's cloud and the measured
    joints, four physics steps a tick, and the clone's own count of samples that hold the lift in contact
    (``criterion.consecutive``). An attempt here is the clone's own, number for number; :func:`reference` runs the
    clone's ``run`` itself so that a host can check it.

    One thing differs: ``run`` asserts that the object settled and that the solver raised no warning, and stops
    the process. Here an object that does not settle refuses the reset, and a solver warning ends the episode
    unsolved with the reason in its info.

    Each argument list used is checked by its count as the trial is built, and a mismatch is refused with the real
    signature.
    """
    profiles = clone_module(clone, "cloud_grasp.profiles")
    rigs = clone_module(clone, "simulation.rigs")
    objects = clone_module(clone, "simulation.objects")
    rollout = clone_module(clone, "simulation.rollout")
    criterion = clone_module(clone, "simulation.criterion")
    _takes(_has(profiles, "program", "profiles.program(profile, cell)"), 2, "profiles.program(profile, cell)")  # fmt: skip
    _takes(_has(profiles, "candidates", "profiles.candidates(base)"), 1, "profiles.candidates(base)")  # fmt: skip
    _takes(_has(rigs, "build", "rigs.build(cell)"), 1, "rigs.build(cell)")
    _takes(_has(objects, "prepare", "objects.prepare(path, index)"), 2, "objects.prepare(path, index)")  # fmt: skip
    _takes(_has(rollout, "compile_model", "rollout.compile_model(spec, obj)"), 2, "rollout.compile_model(spec, obj)")  # fmt: skip
    _takes(_has(rollout, "enable_interdigit", "rollout.enable_interdigit(model, first, spec)"), 3, "rollout.enable_interdigit(model, first, spec)")  # fmt: skip
    _takes(_has(rollout, "run", "rollout.run(spec, obj, configs, observe)"), 4, "rollout.run(spec, obj, configs, observe)")  # fmt: skip
    _takes(_has(rollout, "world_object", "rollout.world_object(cloud, rotation, position)"), 3, "rollout.world_object(cloud, rotation, position)")  # fmt: skip
    _takes(_has(rollout, "consecutive", "rollout.consecutive(previous, height, touch)"), 3, "rollout.consecutive(previous, height, touch)")  # fmt: skip
    controller = _has(rollout, "Controller", "a class rollout.Controller")
    if not isinstance(controller, type) or "step" not in vars(controller):
        raise Refusal(
            "the seam of adapters/agendexgrasp.py assumes a class rollout.Controller with a method step; the "
            f"clone at {COMMIT} has none: correct bind() against the clone's source"
        )
    _takes(controller, 2, "Controller(robot, program)")
    _takes(controller.step, 5, "Controller.step(self, t, points, environment, q)")
    for name in ("SAMPLES", "LIFT_M"):
        value = _has(criterion, name, f"a number criterion.{name}")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise Refusal(
                f"the seam of adapters/agendexgrasp.py assumes a number criterion.{name} above 0; at {COMMIT} it "
                f"is {value!r}: correct bind() against the clone's source"
            )
    cell = split_cell(
        cell,
        _has(rigs, "PALM", "a table rigs.PALM of hands"),
        _has(rigs, "MOUNTS", "a table rigs.MOUNTS of arms on their mounts"),
    )
    try:
        mujoco = importlib.import_module("mujoco")
    except ImportError as e:
        raise Refusal(
            f"AgenDexGrasp needs MuJoCo in this Python (pip install -r "
            f"{clone.joinpath(*EXPERIMENT, 'requirements.txt')}): {e}"
        ) from None
    return _CloneTrial(mujoco, profiles, rigs, objects, rollout, criterion, cell, urdf, render)  # fmt: skip


class _CloneTrial:
    """The clone's rig, object and rollout loop (the seam: see :func:`bind`)."""

    def __init__(
        self,
        mujoco: Any,
        profiles: Any,
        rigs: Any,
        objects: Any,
        rollout: Any,
        criterion: Any,
        cell: str,
        urdf: Path,
        render: bool,
    ):
        self._mj, self._objects, self._rollout = mujoco, objects, rollout
        self.cell, self.urdf = cell, urdf
        self.needed, self.lift_m = int(criterion.SAMPLES), float(criterion.LIFT_M)
        # The grasp programs: the clone's own variations of its shared policy for this robot, in its own order.
        self._configs = dict(profiles.candidates(profiles.program(PROFILE, cell)))
        self.programs = tuple(self._configs)
        self._spec = rigs.build(cell)
        # What rollout.run hands the controller of the rig.
        self._robot = {
            k: self._spec[k]
            for k in ("base", "offsets", "axes", "limits", "home", "tool", "cal")
        }
        self._render, self._renderer, self._camera = render, None, None
        self._index: int | None = None
        self._model = self._initial = self._data = None

    def load(self, index: int) -> dict:
        mj, rollout, spec = self._mj, self._rollout, self._spec
        self._obj = self._objects.prepare(self.urdf, index)
        self._index = int(index)
        m, addr, target, first = rollout.compile_model(spec, self._obj)
        rollout.enable_interdigit(m, first, spec)
        initial = mj.MjData(m)
        initial.qpos[addr] = initial.ctrl[:] = np.r_[
            spec["home"], np.zeros(m.nu - len(spec["home"]))
        ]
        mj.mj_step(m, initial, nstep=SETTLE)
        mj.mj_forward(m, initial)
        z0 = float(initial.xpos[target, 2])
        speed = float(np.linalg.norm(initial.qvel[-6:-3]))
        if not (z0 >= -0.01 and speed <= 0.20):
            raise Refusal(
                f"the object did not settle at index {index} (height {z0:.3f} m, speed {speed:.2f} m/s after "
                f"{SETTLE} steps): the clone's own run stops here too; take another index or seed"
            )
        self._model, self._initial, self._data = m, initial, initial
        self._addr, self._target, self._first, self._z0 = addr, target, first, z0
        self._close_renderer()
        if self._render:
            self._renderer = mj.Renderer(m, *FRAME)
            self._camera = mj.MjvCamera()
            self._camera.lookat[:] = initial.xpos[target] + np.array([0.0, 0.0, 0.08])
            self._camera.distance, self._camera.azimuth, self._camera.elevation = 0.8, 135.0, -25.0  # fmt: skip
            # The clone's model has neither a light nor a colour (it is never drawn there). Both are set for the
            # picture alone: the physics reads neither.
            m.vis.headlight.ambient[:] = 0.45
            m.vis.headlight.diffuse[:] = 0.7
            bodies = np.asarray(m.geom_bodyid)
            m.geom_rgba[bodies == target] = OBJECT_RGBA
            m.geom_rgba[(bodies >= first) & (bodies != target)] = HAND_RGBA
        cloud = rollout.world_object(
            self._obj["cloud"], initial.xmat[target], initial.xpos[target]
        )
        return {
            "size_m": np.ptp(np.asarray(cloud, dtype=np.float64), axis=0),
            "start_m": np.array(initial.xpos[target], dtype=np.float64),
        }

    def attempt(self, program: int) -> dict:
        if self._initial is None:
            raise RuntimeError("attempt() before load()")
        mj, rollout = self._mj, self._rollout
        m, addr, target, first, z0 = self._model, self._addr, self._target, self._first, self._z0  # fmt: skip
        # A copy of the settled start, as rollout.run takes for each of several programs.
        d = copy.copy(self._initial)
        control = rollout.Controller(
            self._robot, copy.deepcopy(self._configs[self.programs[program]])
        )
        cloud, env_pc = self._obj["cloud"], self._spec["cloud"]
        force = np.zeros(6)
        count = best = 0
        peak, held = -math.inf, False
        for t in range(TICKS):
            pos = d.xpos[target]
            object_pc = rollout.world_object(cloud, d.xmat[target], pos)
            q = d.qpos[addr]
            action = control.step(t, object_pc, env_pc, q)
            held = False
            lift = float(pos[2] - z0)
            if lift >= self.lift_m:
                for k, c in enumerate(d.contact):
                    u, v = m.geom_bodyid[c.geom]
                    if (u == target and v >= first) or (v == target and u >= first):
                        mj.mj_contactForce(m, d, k, force)
                        if force[0] > 1e-5:
                            held = True
                            break
            count = rollout.consecutive(count, pos[2] - z0, held)
            best = max(best, count)
            peak = max(peak, lift)
            if t < TICKS - 1:
                d.ctrl[:] = action
                mj.mj_step(m, d, nstep=SUBSTEPS)
                mj.mj_forward(m, d)
        self._data = d
        out = {
            "feasible": bool(control.ok),
            "consecutive": int(best),
            "peak_lift_m": peak,
            "final_lift_m": float(d.xpos[target, 2] - z0),
            "held": bool(held),
        }
        # rollout.run asserts both; here they end the episode with the reason.
        if any(d.warning.number):
            out["fault"] = "the solver raised a warning"
        elif abs(d.time - (SETTLE + (TICKS - 1) * SUBSTEPS) * m.opt.timestep) >= 1e-5:
            out["fault"] = f"the attempt ended at {d.time:g} s of simulated time, not where its ticks end"  # fmt: skip
        return out

    def reference(self, program: int) -> tuple[int, bool]:
        """The clone's own ``rollout.run`` for this program on the loaded robot, object and index, from a freshly
        prepared object: ``(consecutive, feasible)``, what :meth:`attempt` must give too."""
        if self._index is None:
            raise RuntimeError("reference() before load()")
        obj = self._objects.prepare(self.urdf, self._index)
        config = copy.deepcopy(self._configs[self.programs[program]])
        ((best, ok),) = self._rollout.run(self._spec, obj, [config], None)
        return int(best), bool(ok)

    def frame(self) -> np.ndarray | None:
        if self._renderer is None or self._data is None:
            return None
        self._renderer.update_scene(self._data, self._camera)
        return self._renderer.render()

    def _close_renderer(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
        self._renderer = None

    def close(self) -> None:
        self._close_renderer()


# ---- the environment ----


class AgenDexGraspEnv(EnvAdapter):
    """One robot and one object behind the Gymnasium calls: an action is a grasp program, a step one whole attempt
    with it (see the module doc). ``index`` is the bank index of seed 0 (the episode's index is ``index`` plus its
    seed), ``attempts`` the attempts after which the episode is truncated; ``render_mode="rgb_array"`` makes
    ``render()`` the scene as the last attempt left it."""

    metadata = {"render_modes": ["rgb_array"]}
    #: What the bridge passes on as the run's modules.
    declared_modules = MODULES

    def __init__(
        self,
        trial: Trial,
        *,
        index: int = INDEX,
        attempts: int = ATTEMPTS,
        render_mode: str | None = None,
        cell: str = CELL,
        thing: str = "object",
    ):
        if render_mode not in (None, "rgb_array"):
            raise ValueError(f"render_mode is rgb_array or none, not {render_mode!r}")
        for name, value, least in (("index", index, 0), ("attempts", attempts, 1)):
            if isinstance(value, bool) or not isinstance(value, int) or value < least:
                raise ValueError(
                    f"{name} must be a whole number of at least {least}, not {value!r}"
                )
        super().__init__(max_steps=attempts)
        self.trial, self.render_mode, self._index0 = trial, render_mode, index
        self.programs = tuple(str(p) for p in trial.programs)
        if not self.programs or len(set(self.programs)) != len(self.programs):
            raise ValueError(
                f"a trial names at least one grasp program, each once; this one names {', '.join(self.programs)}"
            )
        self.action_space = Box(0.0, float(len(self.programs) - 1), 1)
        needed, lift = int(trial.needed), float(trial.lift_m)
        #: The timing rule in numbers, as the module doc states it in words.
        self.timing = {
            "attempt_s": (TICKS - 1) / HZ,
            "control_hz": float(HZ),
            "control_ticks_per_attempt": TICKS,
            "physics_steps_per_tick": SUBSTEPS,
            "settle_s": SETTLE / (HZ * SUBSTEPS),
            "attempts_per_episode": attempts,
            "clock": "simulated",
            "between_calls": "paused",
            "within_attempt": "the grasp program runs closed loop; the planner is not asked",
            "start": "every attempt starts from the same settled scene",
        }
        names = ", ".join(f"{i} {name}" for i, name in enumerate(self.programs))
        #: The bridge adds this to its own words for the space.
        self.action_doc = (
            f"element 0 is a grasp program, a whole number: {names}; program 0 is the repository's shared policy "
            "unchanged and the others are its preset variations of approach offset, wrist pitch and finger timing; "
            f"one action runs one whole attempt of {(TICKS - 1) / HZ:g} s of simulated time with that program, "
            f"closed loop at {HZ} Hz, and returns when it is over; every attempt starts from the same settled "
            "scene, so an attempt does not move the object for the next one. In the state: object_size_m and "
            "object_start_m are the object's bounding box and resting place in metres; of the last attempt, "
            "program is the one tried (-1 before the first), feasible whether it found a grasp it could reach, "
            f"consecutive the longest run of samples that held the object {lift * 1000:g} mm up in contact with "
            f"the hand ({needed} are success), peak_lift_m and final_lift_m the object's height above its start, "
            "held whether the last sample was in contact above the lift, and attempts how many have been made"
        )
        self.instruction = (
            f"Grasp the {thing} with the {cell.split('.')[0]} hand and lift it {lift * 1000:g} mm: choose a grasp "
            f"program that holds it there for {needed} samples in a row."
        )
        self._lift, self._needed = lift, needed

    # ---- the adapter ----

    def begin(self, seed):
        self._index = self._index0 + (0 if seed is None else int(seed))
        facts = self.trial.load(self._index)
        self._object = {
            "object_size_m": self._vector(facts, "size_m"),
            "object_start_m": self._vector(facts, "start_m"),
        }
        self._tried, self._made, self._solved = -1, 0, False
        self._last = dict.fromkeys(OUTCOME, 0.0)
        return self._state(), self._info(None)

    def advance(self, action):
        index = float(action[0])
        if index != round(index) or not 0 <= index < len(self.programs):
            raise ValueError(
                f"the grasp program (action[0]) is a whole number from 0 to {len(self.programs) - 1}, not {index:g}"
            )
        out = self.trial.attempt(int(index))
        missing = [k for k in OUTCOME if k not in out]
        if missing:
            raise ValueError(f"the attempt reports no {', '.join(missing)}")
        last = {k: float(out[k]) for k in OUTCOME}
        fault = out.get("fault")
        if not all(math.isfinite(v) for v in last.values()):
            # A simulation that diverged has no outcome to report: the episode ends there, not solved.
            fault = fault or "the attempt's outcome is no longer finite"
            last = dict.fromkeys(OUTCOME, 0.0)
        self._tried, self._made, self._last = int(index), self._made + 1, last
        self._solved = not fault and last["consecutive"] >= self._needed
        info = self._info(self.programs[int(index)])
        if fault:
            info["lost"] = str(fault)
        return self._state(), float(self._solved), bool(self._solved or fault), info

    def render(self):
        return self.trial.frame() if self.render_mode == "rgb_array" else None

    def shut(self):
        self.trial.close()

    # ---- internals ----

    @staticmethod
    def _vector(facts: Mapping[str, Any], key: str) -> np.ndarray:
        value = np.asarray(facts.get(key), dtype=np.float64).reshape(-1)
        if value.size != 3 or not np.all(np.isfinite(value)):
            raise ValueError(f"the trial's {key} is not three finite numbers")
        return value.copy()

    def _state(self) -> dict:
        return {
            **{k: v.copy() for k, v in self._object.items()},
            "program": np.array([float(self._tried)]),
            **{k: np.array([self._last[k]]) for k in OUTCOME},
            "attempts": np.array([float(self._made)]),
        }

    def _info(self, name: str | None) -> dict:
        last = self._last
        return {
            "is_success": bool(self._solved),
            "program": name,
            "index": self._index,
            "attempts": self._made,
            "feasible": bool(last["feasible"]),
            "consecutive": int(last["consecutive"]),
            "needed": self._needed,
            "peak_lift_m": last["peak_lift_m"],
            "final_lift_m": last["final_lift_m"],
            "held": bool(last["held"]),
        }


def make(
    clone: str | None = None,
    cell: str = CELL,
    object: str = OBJECTS[0],  # noqa: A002 (the option's name)
    **options: Any,
) -> AgenDexGraspEnv:
    """The environment over the clone's own experiment (the bridge's ``module:callable``): ``clone`` names another
    directory than the default (:func:`locate`), ``cell`` the robot, ``object`` one of the clone's samples or a
    URDF's path; the rest are :class:`AgenDexGraspEnv`'s options."""
    path = locate(clone)
    urdf = object_urdf(path, object)
    trial = bind(path, cell, urdf, options.get("render_mode") == "rgb_array")
    return AgenDexGraspEnv(trial, cell=cell, thing=urdf.stem, **options)


# ---- the check against the clone's own run ----


def check(env: AgenDexGraspEnv, seed: int) -> dict:
    """Run every grasp program once through the environment and once through the clone's own ``rollout.run`` on
    the same robot, object and index, and account for both. No model takes part. A program whose two results
    differ is refused (:class:`Refusal`) and there is no account."""
    if not hasattr(env.trial, "reference"):
        raise Refusal("this trial has no reference run of the clone to check against")
    rows = []
    for k, name in enumerate(env.programs):
        # One attempt an episode: a success ends an episode, and every program is to be tried.
        env.reset(seed=seed)
        _, _, _, _, info = env.step([float(k)])
        here = (info["consecutive"], info["feasible"])
        there = env.trial.reference(k)
        if "lost" in info or here != tuple(there):
            raise Refusal(
                f"program {k} ({name}) gave consecutive, feasible = {here} here"
                f"{' (' + info['lost'] + ')' if 'lost' in info else ''} and {tuple(there)} in the clone's own "
                "run: the seam no longer follows simulation.rollout.run, and no account is written"
            )
        rows.append({"program": name, **{k: info[k] for k in ("feasible", "consecutive", "peak_lift_m", "final_lift_m", "held", "is_success")}})  # fmt: skip
    return {
        "env": ENV,
        "commit": COMMIT,
        "seed": seed,
        "index": info["index"],
        "needed": info["needed"],
        "programs": rows,
        "successes": sum(r["is_success"] for r in rows),
        "same_as_clone": True,
        "timing": env.timing,
        "modules": sorted(MODULES),
    }


def main(argv: Sequence[str] | None = None) -> int:
    from pi_embodied_services.robots.gym_bridge import env_server

    ap = argparse.ArgumentParser(description=check.__doc__)
    ap.add_argument("--out", required=True, help="where the account is written (JSON)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--kwargs", default="{}", help="the environment's options, a JSON object"
    )
    args = ap.parse_args(argv)
    # The adapter's own refusals (no clone, another commit, a seam that does not fit, a result that is not the
    # clone's) are messages for the operator: printed alone, exit 1. Anything else keeps its traceback.
    try:
        env = make(**env_server.parse_kwargs(args.kwargs))
        try:
            account = check(env, args.seed)
        finally:
            env.close()
    except Refusal as e:
        print(f"agendexgrasp: {e}", file=sys.stderr)
        return 1
    Path(args.out).write_text(json.dumps(account, indent=2) + "\n")
    print(json.dumps({k: account[k] for k in ("index", "successes", "same_as_clone")}))
    return 0


if __name__ == "__main__":
    # Run as ``python -m``, this file is ``__main__`` while a bridge would import it again under its package
    # name: two copies, each with its own Refusal. The package's copy runs.
    from pi_embodied_services.robots.gym_bridge.adapters import (
        agendexgrasp as _packaged,
    )

    sys.exit(_packaged.main())
