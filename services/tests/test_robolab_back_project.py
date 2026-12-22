"""RoboLab's env.back_project on the front camera's real calibration, without Isaac Sim: points of the base frame are
projected here by hand into a depth image, and must come back."""

import ast
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_robolab import FakeIsaac, Scene

from pi_embodied_services.robots.robolab import env_server

SOURCE = Path(env_server.__file__).with_name("franka.py").read_text()


def calibration():
    """franka.py's front-camera constants, read from its source: the module itself needs Isaac Lab."""
    out = {}
    for node in ast.parse(SOURCE).body:
        if isinstance(node, ast.Assign):
            names = [
                n.id
                for t in node.targets
                for n in ast.walk(t)
                if isinstance(n, ast.Name)
            ]
            if all(n.startswith("FRONT_CAM_") for n in names) and names[0] not in (
                "FRONT_CAM_QUAT",
            ):
                exec(compile(ast.Module([node], []), "franka", "exec"), out)
    return SimpleNamespace(**{k: v for k, v in out.items() if k.startswith("FRONT")})


CAL = calibration()
W, H = CAL.FRONT_CAM_W, CAL.FRONT_CAM_H


def pixel(point):
    """(row, col, depth) of a base-frame point: the camera's axes are the calibration's columns."""
    v = np.subtract(point, CAL.FRONT_CAM_POS)
    right, down, view = (
        float(np.dot(v, np.array(CAL.FRONT_CAM_R)[:, i])) for i in range(3)
    )
    k = CAL.FRONT_CAM_K
    return H / 2 + k[4] * down / view, W / 2 + k[0] * right / view, view


@pytest.fixture
def lab(monkeypatch):
    import pi_embodied_services.robots.robolab as package

    monkeypatch.setitem(sys.modules, "pi_embodied_services.robots.robolab.franka", CAL)
    monkeypatch.setattr(package, "franka", CAL, raising=False)
    isaac = FakeIsaac(monkeypatch)
    isaac.obs["image_obs"]["front_cam"] = np.zeros((1, H, W, 3), np.uint8)
    isaac.facade.reset()
    depth = np.zeros((1, H, W, 1), np.float32)
    robot = isaac.env.scene.robot
    camera = SimpleNamespace(
        data=SimpleNamespace(output={"distance_to_image_plane": depth})
    )

    class CameraScene(Scene):
        def __getitem__(self, name):
            return robot if name == "robot" else {"front_cam": camera}[name]

    isaac.env.scene = CameraScene(robot)
    return isaac.facade, depth[0, :, :, 0]


def test_a_point_seen_by_the_front_camera_comes_back(lab):
    f, depth = lab
    f.enable_back_project()
    for point in [(0.45, 0.0, 0.05), (0.6, 0.2, 0.02), (0.35, -0.25, 0.1)]:
        r, c, d = pixel(point)
        r, c = round(r), round(c)
        depth[r, c] = d
        out = f._rpc["env.back_project"](r, c)
        assert (out["camera"], out["pixel"]) == ("agentview", [r, c])
        # Half a pixel at about a metre.
        assert np.allclose(out["world_xyz"], point, atol=1.5e-3)
        assert f.back_project(pixels=[[r, c], [0, 0]]) == [out["world_xyz"], None]
    assert "pick another pixel" in f.back_project(0, 0)["error"]


def test_the_image_lies_as_the_prompt_says(lab):
    """The camera faces the robot: a lower pixel is farther from the base (+x), a pixel to the right is +y."""
    f, depth = lab
    depth[:] = 0
    rows, cols = np.mgrid[0:H, 0:W]
    k = CAL.FRONT_CAM_K
    rays = (
        np.stack([(cols - W / 2) / k[0], (rows - H / 2) / k[4], np.ones((H, W))], -1)
        @ np.array(CAL.FRONT_CAM_R).T
    )
    table = np.divide(
        -CAL.FRONT_CAM_POS[2],
        rays[..., 2],
        where=rays[..., 2] < 0,
        out=np.zeros((H, W)),
    )
    depth[:] = np.where(table < 3, table, 0)
    near, far = (
        f.back_project(400, 320)["world_xyz"],
        f.back_project(250, 320)["world_xyz"],
    )
    assert near[0] > far[0] and abs(near[2]) < 1e-3 and abs(far[2]) < 1e-3
    assert (
        f.back_project(300, 500)["world_xyz"][1]
        > f.back_project(300, 100)["world_xyz"][1]
    )
    window = f.back_project(
        row_range=[290, 310], col_range=[300, 340], z_min=-0.01, z_max=0.01
    )
    assert window["mode"] == "region" and abs(window["center_xyz"][2]) < 1e-3
    for band in (dict(z_min=0.01), dict(z_max=-0.01)):
        assert (
            "too few"
            in f.back_project(row_range=[290, 310], col_range=[300, 340], **band)[
                "error"
            ]
        )


@pytest.mark.parametrize("on", [False, True])
def test_it_is_served_only_when_enabled(lab, on):
    f, _ = lab
    if on:
        f.enable_back_project()
    f._manifest_ready()
    assert ("env.back_project" in f._rpc) is on
    assert ("back_project" in f._rpc["code.api"]("low")["available"]) is on
    assert ("env.back_project" in f._readonly_methods) is on
