"""utils/back_projection.py: a pixel, a window and a list of pixels through a depth image."""

import numpy as np

from pi_embodied_services.utils import back_projection as bp

K = np.array([[100.0, 0, 20], [0, 50.0, 10], [0, 0, 1]])


def _down(x, y, z):
    """A camera at [x, y, z] looking straight down, image right = world +x."""
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = [x, y, z]
    return T


def test_every_valid_pixel_lands_on_the_plane_the_depth_describes():
    depth = np.full((24, 40), 0.9)
    xyz = bp.world_map(depth, K, _down(0.1, 0.2, 1.0))
    assert np.allclose(xyz[..., 2], 0.1)
    # Column 30 is 10 px right of the axis, row 5 is 5 px above it.
    assert np.allclose(xyz[5, 30], [0.1 + 0.9 * 10 / 100, 0.2 + 0.9 * 5 / 50, 0.1])


def test_missing_depth_is_nan():
    depth = np.full((4, 4), 1.0)
    depth[0, 0], depth[0, 1], depth[0, 2] = 0, np.nan, np.inf
    xyz = bp.world_map(depth, K, _down(0, 0, 2))
    assert np.isnan(xyz[0, :3]).all() and np.isfinite(xyz[0, 3]).all()


def _view():
    """A box top (z 0.3) at rows 4..10, cols 10..20 on a table at z 0.1; row 0 has no depth."""
    depth = np.full((24, 40), 0.9)
    depth[4:10, 10:20] = 0.7
    depth[0] = 0
    return bp.world_map(depth, K, _down(0, 0, 1.0))


def test_a_pixel_and_what_has_no_answer():
    xyz, base = _view(), {"camera": "x"}
    assert bp.answer(xyz, base, row=10, col=20) == {
        "camera": "x",
        "pixel": [10, 20],
        "world_xyz": [0.0, 0.0, 0.1],
    }
    assert "invalid" in bp.answer(xyz, base, row=0, col=5)["error"]
    # The image is 24 rows of 40 columns: each side has its own bound.
    assert "out of bounds for 24x40" in bp.answer(xyz, base, row=24, col=5)["error"]
    assert "out of bounds" in bp.answer(xyz, base, row=5, col=40)["error"]
    assert "out of bounds" in bp.answer(xyz, base, row=-1, col=5)["error"]
    assert "error" not in bp.answer(xyz, base, row=5, col=39)
    assert "give row and col" in bp.answer(xyz, base, row=5)["error"]


def test_a_window_s_centre_and_its_z_band():
    xyz = _view()
    window = {"row_range": [2, 14], "col_range": [5, 30]}
    top = bp.answer(xyz, {}, **window, z_min=0.2)
    assert top["n_valid"] == 60 and top["mode"] == "region"
    assert top["center_xyz"] == [-0.0385, 0.049, 0.3]
    table = bp.answer(xyz, {}, **window, z_max=0.2)
    assert table["center_xyz"][2] == 0.1 and table["n_valid"] == 12 * 25 - 60
    assert "too few" in bp.answer(xyz, {}, **window, z_min=0.5)["error"]
    assert "needs both" in bp.answer(xyz, {}, row_range=[2, 14])["error"]
    # The window may be given backwards and past the image's edge.
    assert bp.answer(xyz, {}, row_range=[60, 20], col_range=[60, 30])["n_valid"] == 40


def test_a_list_keeps_its_order_with_none_for_what_is_missing():
    out = bp.answer(_view(), {"camera": "x"}, pixels=[[0, 5], [10, 20], [24, 0]])
    assert out == [None, [0.0, 0.0, 0.1], None]


def test_the_offset_is_of_the_point_and_leaves_other_answers_alone():

    tcp = [0.1, -0.2, 0.3]
    assert bp.with_offset({"world_xyz": [0.3, 0.1, 0.05]}, tcp)["from_tcp"] == [
        0.2,
        0.3,
        -0.25,
    ]
    assert bp.with_offset({"center_xyz": [0.1, -0.2, 0.3]}, tcp)["from_tcp"] == [
        0,
        0,
        0,
    ]
    for out in ({"error": "x"}, [[0, 0, 0], None]):
        assert bp.with_offset(out, tcp) is out
