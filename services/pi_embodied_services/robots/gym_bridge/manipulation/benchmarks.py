"""Local reference benchmark tasks, using native checks and the published controllers."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

from .drivers import Driver, Suite


class Libero(Suite):
    """Original BDDL and OSC_POSE on robosuite 1.4. No RLinf service or pickled states."""

    table = 0.9
    focus = (0.0, 0.0, 1.05)
    distance = 1.04

    def _open(self, seed):
        root = (
            Path(
                next(
                    iter(importlib.util.find_spec("libero").submodule_search_locations)
                )
            )
            / "libero"
        )
        # LIBERO prompts on first import without its configuration. Keep it local
        # to this environment process and never rewrite a user's ~/.libero.
        self.config = tempfile.TemporaryDirectory()
        os.environ["LIBERO_CONFIG_PATH"] = self.config.name
        paths = {
            "benchmark_root": "",
            "bddl_files": "bddl_files",
            "init_states": "init_files",
            "assets": "assets",
            "datasets": "../datasets",
        }
        Path(self.config.name, "config.yaml").write_text(
            json.dumps({key: str(root / rel) for key, rel in paths.items()})
        )
        from libero.libero.envs.env_wrapper import ControlEnv

        self.env = ControlEnv(
            bddl_file_name=str(root / "bddl_files" / (self.task + ".bddl")),
            use_camera_obs=False,
            has_offscreen_renderer=False,
            has_renderer=False,
        )
        self.env.seed(seed)
        self.obs = self.env.reset()
        # The native sampler drops objects above the table. Let them settle
        # before presenting depth, poses or tactile data for a first action.
        for _ in range(10):
            self.obs, _, done, _ = self.env.step(np.r_[np.zeros(6), -1.0])
            if done:
                raise RuntimeError("Task ended during initialization")
        self._bind()

    def _succeeded(self):
        return bool(self.env.check_success())

    def objects(self):
        return {
            name: self.obs[name + "_pos"].tolist()
            for name in self.env.obj_of_interest
            if name + "_pos" in self.obs
        }

    def close(self):
        try:
            super().close()
        finally:
            self.config.cleanup()


class MetaWorld(Driver):
    """RoboAgentLab's Sawyer task, seeding, observation and native goal check."""

    table = 0.0
    focus = (0.0, 0.68, 0.14)
    distance = 0.85
    view = (125.0, -31.0)
    contact_bodies = (("leftpad",), ("rightpad",))
    budget = 32
    tolerance = 0.00075

    def _open(self, seed):
        if sys.platform == "darwin":
            os.environ.setdefault("PYOPENGL_PLATFORM", "darwin")
        from pi_embodied_services.robots.metaworld.env_server import (
            ACTION_SCALE_M,
            MetaworldEnvFacade,
        )

        self.scale = ACTION_SCALE_M
        self.env = MetaworldEnvFacade(task=self.task, seed=seed)
        self.env.reset()
        self.model = self.env._env.model
        self.data = self.env._env.data

    def position(self, side):
        return self.env._tcp().copy()

    def q(self, side):
        return self.data.qpos[:7].copy()

    def gap(self, side):
        return float(np.clip((self.env._gripper_width() - 0.03) / 0.064, 0, 1))

    def prepare(self, targets):
        # The arm follows a mocap target through a weld. Integrating the TCP's
        # tracking error every step would overshoot when the hand lags behind.
        self.previous = self.position("arm")
        self.goal = self.env._mocap() + targets["arm"].xyz - self.previous

    def tick(self, targets, i):
        # At reset the TCP can drift by a full jog step while the weld settles.
        # Once the nominal command has arrived, trim the measured residual and
        # damp motion. Never increase a correction beyond half a native step.
        now = self.position("arm")
        if i and np.linalg.norm(self.goal - self.env._mocap()) < 1e-6:
            correction = 0.35 * (targets["arm"].xyz - now) - 0.85 * (
                now - self.previous
            )
            self.goal += np.clip(correction, -0.5 * self.scale, 0.5 * self.scale)
        self.previous = now
        delta = (self.goal - self.env._mocap()) / self.scale
        opening = targets["arm"].opening
        effort = np.clip((self.gap("arm") - opening) * 5, -1.0, 1.0)
        if opening in (0.0, 1.0):
            effort = 1.0 - 2.0 * opening
        self.reward, self.success, truncated, _ = self.env._step(np.r_[delta, effort])
        self.ended = self.success or truncated

    def objects(self):
        native = self.env._env
        return {
            "object": np.asarray(native._get_pos_objects()).reshape(-1)[:3].tolist(),
            "target": np.asarray(native._target_pos).tolist(),
        }
