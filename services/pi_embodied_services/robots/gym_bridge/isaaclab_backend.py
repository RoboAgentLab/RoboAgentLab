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

"""Isaac Lab tasks behind the gym bridge (``--backend isaaclab``): one environment of a registered task.

    python -m pi_embodied_services.robots.gym_bridge.env_server --backend isaaclab --env Isaac-Reach-Franka

Isaac Lab may only be imported once the Kit app is up, so :func:`make` starts it first (headless, on the one GPU the
env server pinned; cameras and the viewport camera when the bridge renders; Kit's extra arguments from
``PI_EMBODIED_KIT_ARGS``), imports ``isaaclab_tasks`` (which registers the ``Isaac-*`` ids) and the bridge's
``--import`` modules (a repository's own tasks), builds the task's config with one environment (``--kwargs`` set its
fields, nested objects for nested fields, e.g. ``{"episode_length_s": 10}``) and makes it.

:class:`IsaacLabEnv` is that environment as the bridge drives any other: one environment's spaces, numpy in and out
(Isaac Lab steps batched torch tensors on the GPU), the termination terms in the info (a task's ``success`` term is
the bridge's ``auto`` success; ``--success info:<term>`` names another), the action terms in words (``action_doc``)
and frames of the viewport camera (Isaac Lab 2's ``rgb_array`` render; Isaac Lab 3 renders them through a Kit
visualizer). Isaac Lab resets an environment inside the step that ends its episode, so the observation that step
returns is the next episode's first; the bridge refuses any step after an episode ended.
"""

from __future__ import annotations

import dataclasses
import importlib
import os
import shlex
import sys
import traceback
import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

#: Extra Kit command-line arguments (shell-split), e.g. ``--/rtx/verifyDriverVersion/enabled=false`` where the
#: driver is older than Isaac Sim expects (robots/behavior/sim.py reads the same variable).
KIT_ARGS_ENV = "PI_EMBODIED_KIT_ARGS"
#: The device every Isaac process of the bridge runs on: the env server made the one GPU the only visible one.
DEVICE = "cuda:0"


def to_numpy(value: Any) -> Any:
    """One environment's part of a batch of one (a tensor, Isaac Lab 3's ``ProxyArray`` or a nest of them) in
    numpy."""
    if isinstance(value, Mapping):
        return {str(k): to_numpy(v) for k, v in value.items()}
    value = getattr(value, "torch", value)
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    a = np.asarray(value)
    if a.ndim == 0:
        return a
    if a.shape[0] != 1:
        raise ValueError(f"a batch of {a.shape[0]} environments: the bridge drives one")
    return a[0]


def _joints(cfg: Any) -> str:
    names = getattr(cfg, "joint_names", None)
    return ", ".join(names) if isinstance(names, (list, tuple)) and names else ""


def action_doc(manager: Any) -> str:
    """The action terms in the order they fill the action vector, in words."""
    parts = []
    for name in manager.active_terms:
        term = manager.get_term(name)
        cfg = getattr(term, "cfg", None)
        kind = type(term).__name__
        n = int(term.action_dim)
        what = [kind]
        controller = getattr(cfg, "controller", None)
        command = getattr(controller, "command_type", None)
        if command:
            relative = (
                "relative " if getattr(controller, "use_relative_mode", False) else ""
            )
            body = getattr(cfg, "body_name", None)
            what.append(
                f"{relative}{command} command" + (f" of {body}" if body else "")
            )
        elif _joints(cfg):
            what.append(f"joints {_joints(cfg)}")
        scale = getattr(cfg, "scale", None)
        if (
            isinstance(scale, (int, float))
            and not isinstance(scale, bool)
            and scale != 1
        ):
            what.append(f"scaled by {scale:g}")
        if "Binary" in kind:
            what.append("a negative value closes, any other opens")
        parts.append(f"{name}: {n} value{'s' if n != 1 else ''} ({', '.join(what)})")
    return "; ".join(parts)


class IsaacLabEnv:
    """One environment of an Isaac Lab task with the gymnasium interface the bridge drives (see the module doc).

    ``app`` is the Kit app :meth:`close` closes after the environment. ``to_tensor`` turns one action (numpy,
    float32) into the batch of one the environment steps; the default puts it on the environment's device.
    """

    metadata = {"render_modes": ["rgb_array"]}
    #: The simulator under the bridge, as the run records it (the bridge's ``env.get_env_meta``).
    declared_modules = ("env/isaac-lab",)

    def __init__(
        self,
        env: Any,
        app: Any = None,
        *,
        render: bool = True,
        to_tensor: Callable[[np.ndarray], Any] | None = None,
    ):
        self._env = env
        self._app = app
        base = env.unwrapped
        self._base = base
        self.observation_space = base.single_observation_space
        self.action_space = base.single_action_space
        self.render_mode = "rgb_array" if render else None
        self.spec = _with_length(getattr(env, "spec", None), base)
        self.action_doc = action_doc(base.action_manager)
        self._to_tensor = to_tensor or self._on_device

    def _on_device(self, action: np.ndarray) -> Any:
        import torch

        return torch.as_tensor(
            action, dtype=torch.float32, device=self._base.device
        ).reshape(1, -1)

    @property
    def unwrapped(self) -> IsaacLabEnv:
        return self

    def _terms(self, *, fresh: bool = False) -> dict:
        """The termination terms, every one False at a reset (the manager still holds the last step's)."""
        manager = self._base.termination_manager
        return {
            name: False if fresh else bool(to_numpy(manager.get_term(name)))
            for name in manager.active_terms
        }

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[Any, dict]:
        obs, _extras = self._env.reset(seed=seed, options=options)
        return to_numpy(obs), self._terms(fresh=True)

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict]:
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        obs, reward, terminated, truncated, _extras = self._env.step(self._to_tensor(a))
        return (
            to_numpy(obs),
            float(to_numpy(reward)),
            bool(to_numpy(terminated)),
            bool(to_numpy(truncated)),
            self._terms(),
        )

    def _visualizer_frame(self) -> Any:
        """Isaac Lab 3: the first visualizer that captures frames (the Kit viewport :func:`launch` asked for)."""
        for viz in getattr(getattr(self._base, "sim", None), "visualizers", None) or []:
            grab = getattr(viz, "render_rgb_array", None)
            if grab is None:
                continue
            try:
                frame = grab()
            except NotImplementedError:
                continue
            if frame is not None:
                return frame
        return None

    def render(self) -> np.ndarray | None:
        """The viewport camera's frame, ``uint8 [H, W, 3]``, or None."""
        if self.render_mode != "rgb_array":
            return None
        with warnings.catch_warnings():
            # Isaac Lab 3 deprecates rgb_array (and returns None); Isaac Lab 2 renders the viewport camera with it.
            warnings.simplefilter("ignore", DeprecationWarning)
            frame = self._env.render()
        if frame is None:
            frame = self._visualizer_frame()
        if frame is None:
            return None
        frame = getattr(frame, "torch", frame)
        if hasattr(frame, "detach"):
            frame = frame.detach().cpu().numpy()
        return np.asarray(frame)[..., :3]

    def close(self) -> None:
        try:
            self._env.close()
        finally:
            if self._app is not None:
                self._app.close()


def _with_length(spec: Any, base: Any) -> Any:
    """The registered spec with the task's episode length in steps (Isaac Lab registers none: its time_out term
    ends the episode at ``max_episode_length``), for the bridge's ``env_max_steps``."""
    length = getattr(base, "max_episode_length", None)
    if (
        dataclasses.is_dataclass(spec)
        and getattr(spec, "max_episode_steps", None) is None
        and isinstance(length, (int, np.integer))
        and not isinstance(length, bool)
    ):
        return dataclasses.replace(spec, max_episode_steps=int(length))
    return spec


def launch(*, cameras: bool) -> Any:
    """Start the Kit app headless on :data:`DEVICE`; with ``cameras``, rendering and (Isaac Lab 3) the Kit viewport
    visualizer the frames come from."""
    import argparse

    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(add_help=False)
    AppLauncher.add_app_launcher_args(parser)
    argv = ["--device", DEVICE]
    viz = ["--viz", "kit"] if cameras else []
    kit = shlex.split(os.environ.get(KIT_ARGS_ENV, ""))
    if kit:
        argv.append("--kit_args=" + " ".join(kit))
    args, rest = parser.parse_known_args(argv + viz)
    # Isaac Lab 2 has no --viz (its viewport renders through render_mode="rgb_array"): the pair is left over.
    if rest and rest != viz:
        raise ValueError(f"AppLauncher does not take {rest}")
    # Headless and the cameras are set on the parsed arguments: Isaac Lab 2 has --headless and --enable_cameras,
    # Isaac Lab 3 dropped both flags and still reads the two settings (--viz kit alone would open a window).
    args.headless = True
    args.enable_cameras = cameras
    # Kit renders on the simulation's GPU only, not on every GPU it finds (Vulkan ignores CUDA_VISIBLE_DEVICES).
    args.multi_gpu = False
    return AppLauncher(args).app


def make(
    task: str, kwargs: Mapping[str, Any], imports: Sequence[str], render: bool
) -> IsaacLabEnv:
    """``task``'s environment (see the module doc). A failure once Kit is up prints its traceback and leaves at
    once: ``SimulationApp.close()`` can swallow it and exit 0 (robots/robolab/env_server.py learnt that)."""
    app = launch(cameras=render)
    try:
        import gymnasium as gym
        import isaaclab_tasks  # noqa: F401  -- registers the Isaac-* ids
        from isaaclab_tasks.utils import parse_env_cfg

        for name in imports:
            importlib.import_module(name)
        cfg = parse_env_cfg(task, device=DEVICE, num_envs=1)
        if kwargs:
            cfg.from_dict(dict(kwargs))
        if cfg.scene.num_envs != 1:
            raise ValueError(
                "--kwargs sets scene.num_envs: the bridge drives one environment"
            )
        env = gym.make(task, cfg=cfg, render_mode="rgb_array" if render else None)
        return IsaacLabEnv(env, app, render=render)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
