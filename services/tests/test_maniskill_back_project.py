"""ManiSkill's env.back_project (--back-project) without a simulator: the pixel the model sees,
through the view's orientation and letterbox, is the world point the raw sensor pixel looks at."""

from __future__ import annotations

import numpy as np
import pytest

from tests.test_maniskill_motormind import facade as sensors

#: The view's camera and its sensor.
VIEWS = {"agentview": "base_camera", "wrist": "hand_camera"}


@pytest.fixture
def f():
    f = sensors()
    f._view_size = 256
    f._wrist_rotation, f._wrist_flip = 0, "none"
    f.enable_back_project()
    return f


def test_off_by_default_and_on_with_the_flag():
    f = sensors()
    assert not f._has("back_project") and "env.back_project" not in f._rpc
    f.enable_back_project()
    assert f._has("back_project") and "env.back_project" in f._readonly_methods


def test_a_scene_without_depth_refuses_the_flag():
    f = sensors()
    f._obs_mode = "rgb+segmentation"
    with pytest.raises(ValueError, match="needs depth, and .* renders none"):
        f.enable_back_project()
    assert not f._has("back_project")


@pytest.mark.parametrize(
    "rotation, flip", [(0, "none"), (90, "none"), (270, "vertical")]
)
@pytest.mark.parametrize("camera", list(VIEWS))
def test_the_pixel_shown_is_the_point_the_sensor_saw(f, camera, rotation, flip):
    f._wrist_rotation, f._wrist_flip = rotation, flip
    sensor = f._obs["sensor_data"][VIEWS[camera]]
    depth = sensor["depth"]
    h, w = depth.shape[1:3]
    # An object off both axes, 0.2 m nearer than what is behind it.
    r0, c0, n = h // 4, w // 5, h // 10
    far = int(depth[0, 0, 0, 0])
    depth[0, r0 : r0 + n, c0 : c0 + n, 0] = far - 200
    meta = f.get_camera_meta(camera)
    K, T = np.asarray(meta["intrinsic_K"]), np.asarray(meta["extrinsic_cam2world"])
    u, v, z = c0 + (n - 1) / 2, r0 + (n - 1) / 2, (far - 200) / 1000
    ray = np.array([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z, 1.0])
    want = (T @ ray)[:3]

    _rgb, shown = f.render_camera(camera, depth=True)
    rows, cols = np.nonzero(np.isclose(shown, z))
    assert len(rows) > 50
    got = f._rpc["env.back_project"](
        row=int(rows.mean()), col=int(cols.mean()), camera=camera
    )
    assert got["camera"] == camera
    assert np.allclose(got["world_xyz"], want, atol=0.006), (got, want)
    assert got["image_size"] == list(shown.shape)
    tcp = np.asarray(f._state()["tcp_pos"], dtype=float)
    assert np.allclose(np.add(got["from_tcp"], tcp), got["world_xyz"], atol=2e-4)
    window = f._rpc["env.back_project"](
        row_range=[int(rows.min()) - 3, int(rows.max()) + 4],
        col_range=[int(cols.min()) - 3, int(cols.max()) + 4],
        z_min=float(want[2]) - 0.05,
        camera=camera,
    )
    assert window["n_valid"] == len(rows)
    assert np.allclose(window["center_xyz"], want, atol=0.004), (window, want)
    assert np.allclose(np.add(window["from_tcp"], tcp), window["center_xyz"], atol=2e-4)


def test_the_letterbox_bars_and_a_missing_wrist_have_no_answer(f):
    # 640 x 480 in a square: bars of 32 rows above and below.
    assert "invalid" in f.back_project(row=5, col=128)["error"]
    assert "world_xyz" in f.back_project(row=128, col=128)
    assert f.back_project(pixels=[[5, 128], [128, 128]])[0] is None
    f._meta["wrist"] = False
    with pytest.raises(ValueError, match="no wrist camera"):
        f.back_project(row=1, col=1, camera="wrist")


def test_a_program_asks_as_the_tool_does(f):
    out = f._rpc["code.run"](
        "RESULT = [back_project(128, 128), back_project(pixels=[[128, 128], [0, 0]])]",
        timeout_s=30,
        tier="low",
    )
    assert out["status"] == "ran", out
    one, many = out["result"]
    assert many == [one["world_xyz"], None]
    assert out["steps"] == 0
