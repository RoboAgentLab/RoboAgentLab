"""A RoboAgentLab env service for one sandboxed Mac manipulation task."""

from __future__ import annotations

import argparse
import zlib
from copy import copy

import numpy as np

from pi_embodied_services.components.env_facade_base import BaseEnvFacade
from pi_embodied_services.components.manifest import load_manifest, serve_code_api
from pi_embodied_services.utils import ground_truth
from pi_embodied_services.utils.rpc.main_thread_serve import MainThreadServeMixin

from .control import Controller
from .runtime import PROFILES, initialize


class ManipulationFacade(MainThreadServeMixin, BaseEnvFacade):
    """Keep rendering and physics on the same thread. The parent owns the episode."""

    REQUIRE_TOKEN = True
    SERVICE_NAME = "manipulation-env"

    def __init__(self, profile: str, seed: int, *, interactive: bool = False):
        self.profile = PROFILES[profile]
        self.interactive = interactive
        self.seed = seed
        self.controller = None
        self.video: list[bytes] = []
        self.version = -1
        super().__init__()
        serve_code_api(self, load_manifest("manipulation"), lambda _name: False)

    def _register_rpc(self):
        super()._register_rpc()
        self._rpc["env.gui_observe"] = self.observe
        self._rpc["env.gui_frames"] = self.video_frames
        self._rpc["env.ground_truth_poses"] = self.ground_truth_poses
        self._readonly_methods.update(
            {"env.gui_observe", "env.gui_frames", "env.ground_truth_poses"}
        )

    def ground_truth_poses(self, names=None):
        """Native body frames for the privileged pi tool, in world coordinates."""
        driver = self._active().driver
        if driver.engine == "MuJoCo":
            poses = {}
            for i in range(1, driver.model.nbody):
                name = driver.model.body(i).name or f"body:{i}"
                poses[name] = ground_truth.pose(
                    driver.data.xpos[i], driver.data.xquat[i]
                )
        else:
            position, (x, y, z, w) = driver.pb.getBasePositionAndOrientation(
                driver.env.objectUid
            )
            poses = {"object": ground_truth.pose(position, [w, x, y, z])}
        return ground_truth.respond(poses, names)

    def get_env_meta(self):
        config = (
            "locked"
            if self.profile["id"] in {"push", "slide"}
            else self.profile["driver"]
        )
        return {**self.profile, "seed": self.seed, "configuration": config}

    def get_task_language(self):
        return self.profile["label"]

    def reset(self, seed=None):
        if seed is not None and seed != self.seed:
            raise ValueError("Use a new episode to change seed")
        self.close()
        driver = initialize(self.profile["id"], self.seed, interactive=self.interactive)
        driver.stop_requested = self.stop_requested
        try:
            self.controller = Controller(driver)
        except Exception:
            driver.close()
            raise
        self.version += 1
        return self.observe()

    def _active(self):
        if self.controller is None:
            raise ValueError("Reset the episode first")
        return self.controller

    def observe(self, cloud=False, sensor=None, version=None, wide_wrist=False):
        controller = self._active()
        if version is not None and version != self.version:
            raise ValueError("Observation changed. Refresh before moving.")
        wide = wide_wrist is True and self.profile["driver"] == "act"
        controller.camera.wide_wrist = wide
        try:
            frame = controller.observe(cloud)
            if controller.driver.impact is not None:
                frame["arms"]["arm"]["peakPads"] = controller.driver.impact.pads
            budget = controller.driver.time_budget()
            if budget is not None:
                frame["budget"] = budget
            if self.profile["driver"] == "ogbench":
                frame["assignment"] = controller.driver.assignment
            if self.profile["driver"] == "act":
                frame["wristFov"] = 65 if wide else 20
            if sensor is not None:
                frame["sensor"] = controller.camera.sensor(sensor)
            return {"version": self.version, "frame": frame}
        finally:
            controller.camera.wide_wrist = False

    def video_frames(self, version, offset):
        """Read exact simulator frames in small batches, bound to the last action."""
        if type(version) is not int or version != self.version:
            raise ValueError("Video revision changed")
        if type(offset) is not int or not 0 <= offset <= len(self.video):
            raise ValueError("Invalid frame offset")
        camera = self._active().camera
        return [
            np.frombuffer(zlib.decompress(frame), dtype=np.uint8).reshape(
                camera.height, camera.width, 3
            )
            for frame in self.video[offset : offset + 8]
        ]

    def step(self, action, version, cloud=False, wide_wrist=False, record=False):
        controller = self._active()
        if type(version) is not int or version != self.version:
            raise ValueError("Observation changed. Refresh before moving.")
        self.video.clear()
        if record is True:

            def capture():
                self.video.append(zlib.compress(controller.camera.render_rgb(), 1))

            controller.driver.after_step = capture

        impact = controller.driver.impact
        if (
            impact is not None
            and isinstance(action, dict)
            and action.get("type") != "view"
        ):
            impact.reset()
        before = controller.driver.steps
        try:
            controller.dispatch(action)
        except Exception:
            # A cancelled multi-step command may have executed a prefix already.
            if controller.driver.steps != before:
                self.version += 1
            raise
        finally:
            controller.driver.after_step = None
        self.version += 1
        return self.observe(cloud, wide_wrist=wide_wrist)

    def chunk_step(self, actions, version, cloud=False):
        """Synchronized GUMI steps, validated as a complete queue before motion."""
        return self.step({"type": "units", "steps": actions}, version, cloud)

    def _view(self, camera_name):
        camera = copy(self._active().camera)
        eyes = camera.eyes()
        if camera_name != "head" and camera_name not in eyes:
            raise ValueError("Camera unavailable")
        camera.capture(eyes.get(camera_name))
        return camera

    def render_camera(self, camera_name="head", depth=False):
        view = self._view(camera_name)
        return view.depth.astype(np.float32) if depth else view.rgb

    def get_camera_meta(self, camera_name="head"):
        view = self._view(camera_name)
        sensor = view.sensor("head")
        return {
            "camera": camera_name,
            "width": view.width,
            "height": view.height,
            "intrinsics": sensor["K"],
            "extrinsics": sensor["T_world_from_camera_optical"],
            "depth": True,
        }

    def close(self):
        self.video.clear()
        controller = self.controller
        self.controller = None
        if controller is not None:
            controller.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("seed", type=int)
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--transport", choices=["http"], default="http")
    parser.add_argument("--host", choices=["127.0.0.1"], default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--parent-watch", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.seed <= 2**31 - 1:
        parser.error("seed out of range")
    facade = ManipulationFacade(args.profile, args.seed, interactive=args.interactive)
    facade.serve(
        transport=args.transport,
        host=args.host,
        port=args.port,
        parent_watch=args.parent_watch,
    )


if __name__ == "__main__":
    main()
