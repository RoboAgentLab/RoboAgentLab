"""A calibrated RGB-D view for screen gestures and 3-D waypoints."""

from __future__ import annotations

import base64
import io
from copy import copy

import numpy as np
from PIL import Image


def jpeg(pixels: np.ndarray) -> str:
    out = io.BytesIO()
    Image.fromarray(pixels[:, :, :3].astype(np.uint8, copy=False)).save(
        out, "JPEG", quality=88
    )
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode("ascii")


class Camera:
    wide_wrist = False

    def __init__(self, driver):
        self.driver = driver
        self.target = np.array(driver.focus, dtype=float)
        self.radius = driver.distance
        self.yaw, self.pitch = driver.view
        self.renderer = None
        self.height, self.width = 420, 630
        if driver.engine == "MuJoCo":
            import mujoco as mj

            self.model = driver.model
            self.model.vis.global_.offwidth = max(
                int(self.model.vis.global_.offwidth), self.width
            )
            self.model.vis.global_.offheight = max(
                int(self.model.vis.global_.offheight), self.height
            )
            self.scene_options = mj.MjvOption()
            if driver.profile["driver"] in {"suite", "libero", "zoo"}:
                self.scene_options.geomgroup[0] = 0
            self.renderer = mj.Renderer(
                self.model, width=self.width, height=self.height
            )

    def close(self):
        if self.renderer is not None and hasattr(self.renderer, "close"):
            self.renderer.close()
        self.renderer = None

    def _scene(self, camera):
        self.renderer.update_scene(
            self.driver.data, camera=camera, scene_option=self.scene_options
        )
        # ACT's 20° wrist cameras can occlude the table. The optional inspection
        # lens is rigidly mounted above the fingers in each gripper's local
        # frame. Only the rendering scene changes. The model stays untouched.
        if (
            self.wide_wrist
            and isinstance(camera, str)
            and camera in ("left_wrist", "right_wrist")
        ):
            side = camera.split("_")[0]
            grip = self.driver.data.body(f"vx300s_{side}/gripper_link")
            R = grip.xmat.reshape(3, 3)
            tip, normal = R[:, 0], R[:, 2]
            pitch = np.deg2rad(59)
            for eye in self.renderer.scene.camera:
                eye.pos[:] = grip.xpos + 0.04 * tip + 0.18 * normal
                eye.forward[:] = np.cos(pitch) * tip - np.sin(pitch) * normal
                eye.up[:] = np.sin(pitch) * tip + np.cos(pitch) * normal
                eye.frustum_top = eye.frustum_near * np.tan(np.deg2rad(65 / 2))
                eye.frustum_bottom = -eye.frustum_top

    def render_rgb(self, eye=None):
        """Render the operator's primary view without recalculating its depth map."""
        if self.renderer is not None:
            import mujoco as mj

            cam = mj.MjvCamera()
            mj.mjv_defaultCamera(cam)
            cam.type = mj.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = self.target
            cam.distance = self.radius
            cam.azimuth = self.yaw
            cam.elevation = self.pitch
            self._scene(cam if eye is None else eye)
            return self.renderer.render().copy()
        view = copy(self)
        view.bullet()
        return np.ascontiguousarray(view.rgb)

    def capture(self, eye=None) -> dict:
        if self.renderer is not None:
            self.rgb = self.render_rgb(eye)
            self.renderer.enable_depth_rendering()
            try:
                self.depth = self.renderer.render().copy()
            finally:
                self.renderer.disable_depth_rendering()
            left, right = self.renderer.scene.camera
            self.pos = (left.pos + right.pos).astype(float) * 0.5
            self.forward = left.forward.astype(float)
            self.up = left.up.astype(float)
            self.scale = float(left.frustum_top / left.frustum_near)
        else:
            self.bullet()
        self.right = np.cross(self.forward, self.up)
        self.fx = self.height * 0.5 / self.scale
        return {
            "rgb": jpeg(self.rgb),
            "width": self.width,
            "height": self.height,
            "camera": {
                "origin": self.pos.tolist(),
                "forward": self.forward.tolist(),
                "up": self.up.tolist(),
                "right": self.right.tolist(),
                "focal": self.fx,
            },
        }

    def sensor(self, name):
        if name == "head":
            view = self
        else:
            eyes = self.eyes()
            side = {
                "left_wrist": "left" if self.driver.sides != ("arm",) else "wrist",
                "right_wrist": "right",
            }.get(name)
            if side not in eyes:
                raise ValueError("This view has no wrist sensor")
            view = copy(self)
            view.capture(eyes[side])
        k = np.array(
            [
                [view.fx, 0.0, view.width / 2],
                [0.0, view.fx, view.height / 2],
                [0.0, 0.0, 1.0],
            ]
        )
        pose = np.eye(4)
        pose[:3, :] = np.column_stack([view.right, view.up, -view.forward, view.pos])
        optical = pose @ np.diag([1, -1, -1, 1])
        return {
            "width": view.width,
            "height": view.height,
            "K": k.tolist(),
            "T_world_from_camera": pose.tolist(),
            "T_task_from_camera": pose.tolist(),
            "T_world_from_camera_optical": optical.tolist(),
            "depth": base64.b64encode(view.depth.astype("<f4").tobytes()).decode(
                "ascii"
            ),
        }

    def eyes(self):
        return {
            "suite": {"wrist": "robot0_eye_in_hand"},
            "libero": {"wrist": "robot0_eye_in_hand"},
            "zoo": {"wrist": "robot0_eye_in_hand"},
            "metaworld": {"wrist": "gripperPOV"},
            "so101": {"wrist": "wrist_cam"},
            "act": {"left": "left_wrist", "right": "right_wrist"},
            "duo": {"left": "left_wrist", "right": "right_wrist"},
            "guided": {"left": "wrist_cam_left", "right": "wrist_cam_right"},
        }.get(self.driver.profile["driver"], {})

    def views(self):
        # Re-render from independent calibrated poses at the very same physics step.
        # Keep the primary depth map intact for subsequent clicks.
        views = {}
        for name, offset in (("back", 150.0), ("overhead", 260.0)):
            other = copy(self)
            other.yaw = self.yaw + offset
            other.pitch = -44.0 if name == "back" else -72.0
            views[name] = other.capture() | {"depth": other.cloud()}
        for name, eye in self.eyes().items():
            other = copy(self)
            views[name] = other.capture(eye) | {"depth": other.cloud()}
        return views

    def bullet(self, view_offset=None):
        import pybullet as pb

        if view_offset is None:
            v = pb.computeViewMatrixFromYawPitchRoll(
                self.target.tolist(), self.radius, self.yaw - 90, self.pitch, 0, 2
            )
        else:
            v = pb.computeViewMatrixFromYawPitchRoll(
                view_offset.tolist(), 0.36, 15, -50, 0, 2
            )
        near, far = 0.02, 6.0
        p = pb.computeProjectionMatrixFOV(48, self.width / self.height, near, far)
        _, _, rgb, d, _ = pb.getCameraImage(
            self.width, self.height, v, p, renderer=pb.ER_TINY_RENDERER
        )
        image = np.asarray(rgb, dtype=np.uint8).reshape(self.height, self.width, 4)[
            :, :, :3
        ]
        if view_offset is not None:
            return image
        self.rgb = image
        self.depth = (
            near
            * far
            / (far - (far - near) * np.asarray(d).reshape(self.height, self.width))
        )
        inv = np.linalg.inv(np.reshape(v, (4, 4), order="F"))
        self.pos, self.forward, self.up = inv[:3, 3], -inv[:3, 2], inv[:3, 1]
        self.scale = np.tan(np.deg2rad(24))

    def additional(self):
        pictures = self.driver.images()
        for name, camera in self.eyes().items():
            self._scene(camera)
            pictures[name] = self.renderer.render().copy()
        if "wrist" not in pictures and self.driver.sides == ("arm",):
            point = self.driver.position("arm").copy()
            if self.renderer is None:
                pictures["detail"] = self.bullet(point)
            else:
                import mujoco as mj

                cam = mj.MjvCamera()
                mj.mjv_defaultCamera(cam)
                cam.lookat[:] = point
                cam.distance = 0.41
                cam.azimuth = 70.0
                cam.elevation = -31.0
                self.renderer.update_scene(
                    self.driver.data, camera=cam, scene_option=self.scene_options
                )
                pictures["detail"] = self.renderer.render().copy()
        return {k: jpeg(v) for k, v in pictures.items()}

    def world(self, u, v, z=None):
        ray = (
            self.forward
            + ((u - 0.5) * self.width / self.fx) * self.right
            + ((0.5 - v) * self.height / self.fx) * self.up
        )
        if z is None:
            depth = self.depth[
                min(int(v * self.height), self.height - 1),
                min(int(u * self.width), self.width - 1),
            ]
        elif abs(ray[2]) > 1e-6:
            depth = (z - self.pos[2]) / ray[2]
        else:
            raise ValueError("ray parallel to work surface")
        if not (0.015 < depth < self.radius * 2.7):
            raise ValueError("No surface at this pixel")
        return self.pos + ray * depth

    def cloud(self) -> str:
        # A depth grid in mm. The matching frame and calibration travel in this response.
        depth_mm = np.clip(
            np.nan_to_num(self.depth[::3, ::3], nan=0) * 1000, 0, 65535
        ).astype("<u2")
        return base64.b64encode(depth_mm.tobytes()).decode("ascii")
