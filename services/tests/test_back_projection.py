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


# ---- one pixel of a depth image, the camera itself, a plane and other views ----


def _looking(eye, at):
    """A camera at ``eye`` looking at ``at``, image up = world +z as far as it can be."""
    eye, at = np.asarray(eye, float), np.asarray(at, float)
    z = (at - eye) / np.linalg.norm(at - eye)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, np.cross(z, x), z], axis=1)
    T[:3, 3] = eye
    return T


KW = np.array([[500.0, 0, 320], [0, 520.0, 240], [0, 0, 1]])


def test_a_pixel_s_point_is_the_map_s_and_a_hole_is_none():
    rng = np.random.default_rng(0)
    depth = rng.uniform(0.4, 2.0, (24, 40))
    T = _looking([0.8, -0.3, 1.1], [0, 0, 0])
    xyz = bp.world_map(depth, K, T)
    for r, c in ((0, 0), (5, 30), (23, 39)):
        assert np.allclose(bp.point(depth, K, T, r, c), xyz[r, c], atol=1e-12)
    for hole in (0.0, -1.0, np.nan, np.inf):
        depth[3, 3] = hole
        assert bp.point(depth, K, T, 3, 3) is None
    assert bp.point(depth, K, T, 24, 0) is None and bp.point(depth, K, T, 0, -1) is None
    # A far-plane value is a surface unless the server names its far plane.
    depth[3, 3] = 2e4
    assert bp.point(depth, K, T, 3, 3) is not None
    assert bp.point(depth, K, T, 3, 3, max_depth=1e4) is None
    # Around a hole: the median of the valid depths next to it, on the hole's own ray.
    depth[2:5, 2:5] = 1.5
    depth[3, 3] = 0
    around = bp.point(depth, K, T, 3, 3, radius=1)
    depth[3, 3] = 1.5
    assert np.allclose(around, bp.point(depth, K, T, 3, 3))


def test_a_depth_view_answers_as_the_map_does_and_reads_nothing_for_a_bad_question():
    rng = np.random.default_rng(1)
    depth = rng.uniform(0.4, 2.0, (24, 40))
    depth[rng.random((24, 40)) > 0.8] = 0
    T = _looking([0.8, -0.3, 1.1], [0, 0, 0])
    loads = []

    def load():
        loads.append(1)
        return depth, K, T

    view = bp.DepthView((24, 40), load)
    on_map = bp.MapView(bp.world_map(depth, K, T))
    for q in (
        {"row": 5, "col": 30},
        {"row_range": [2, 14], "col_range": [5, 30]},
        {"row_range": [2, 14], "col_range": [5, 30], "z_min": -0.2, "z_max": 0.3},
        {"pixels": [[0, 0], [5, 5], [99, 0]]},
    ):
        try:
            want = bp.solve(on_map, **q)
        except bp.NoAnswer as e:
            want = e.code
        try:
            got = bp.solve(view, **q)
        except bp.NoAnswer as e:
            got = e.code
        assert got == want, q
    assert len(loads) == 1, "the view is read once"
    unread = bp.DepthView((24, 40), lambda: 1 / 0)
    for q, code in (
        ({}, "no_pixel"),
        ({"row_range": [2, 14]}, "both_ranges"),
        ({"row": 24, "col": 0}, "out_of_bounds"),
    ):
        try:
            bp.solve(unread, **q)
            raise AssertionError(q)
        except bp.NoAnswer as e:
            assert e.code == code


def test_a_server_s_own_words_and_the_shared_ones():
    xyz = _view()
    texts = {"out_of_bounds": "pixel ({row}, {col}) is outside {w}x{h}"}
    for q, text in (
        ({"row": 24, "col": 5}, "pixel (24, 5) is outside 40x24"),
        ({"row": 0, "col": 5}, "invalid world xyz at (0,5); pick another pixel"),
    ):
        try:
            bp.ask(bp.MapView(xyz), {}, texts, **q)
            raise AssertionError(q)
        except ValueError as e:
            assert str(e) == text and not isinstance(e, bp.NoAnswer)
    assert bp.ask(bp.MapView(xyz), {"camera": "x"}, texts, row=10, col=20) == {
        "camera": "x",
        "pixel": [10, 20],
        "world_xyz": [0.0, 0.0, 0.1],
    }
    # Only two numbers are a range for a server that says so.
    three = {"row_range": [2, 9, 14], "col_range": [5, 30]}
    assert bp.solve(bp.MapView(xyz), **three)["mode"] == "region"
    try:
        bp.solve(bp.MapView(xyz), **three, pairs_only=True)
        raise AssertionError
    except bp.NoAnswer as e:
        assert e.code == "both_ranges"


def test_a_point_s_pixel_and_the_pixel_s_ray_are_each_other_s_inverse():
    rng = np.random.default_rng(2)
    T = _looking([0.9, 0.2, 0.7], [0, 0, 0.1])
    for p in rng.uniform(-0.3, 0.3, (20, 3)):
        seen = bp.project_point(KW, T, p)
        origin, d = bp.pixel_to_ray(KW, T, *seen["pixel"])
        assert np.allclose(origin, [0.9, 0.2, 0.7]) and np.isclose(np.linalg.norm(d), 1)
        along = float((p - origin) @ d)
        assert np.allclose(origin + d * along, p, atol=1e-12)
        # The depth is along the optical axis, as a depth image's.
        assert np.isclose(seen["depth"], float((p - origin) @ T[:3, 2]))
        depth = np.full((480, 640), seen["depth"])
        r, c = seen["pixel"]
        if 0 <= round(r) < 480 and 0 <= round(c) < 640:
            assert np.allclose(bp.point(depth, KW, T, r, c), p, atol=1e-9)
    assert bp.project_point(KW, T, [2.0, 0.4, 1.4]) is None, "behind the camera"
    assert bp.project_point(KW, T, [0.9, 0.2, 0.7]) is None, "at the camera"


def test_a_ray_on_a_plane_finds_the_point_on_it():
    T = _looking([0.9, 0.2, 0.7], [0, 0, 0.1])
    rng = np.random.default_rng(3)
    for x, y in rng.uniform(-0.3, 0.3, (20, 2)):
        for z in (0.0, 0.1, -0.25):
            r, c = bp.project_point(KW, T, [x, y, z])["pixel"]
            hit = bp.on_plane(KW, T, r, c, z, digits=9)
            assert hit["valid"] and np.allclose(hit["world_xyz"], [x, y, z], atol=1e-8)
            assert np.isclose(
                hit["range_m"], np.linalg.norm([x - 0.9, y - 0.2, z - 0.7])
            )
            assert 0 < hit["grazing_deg"] <= 90
    # A plane above the camera is met behind it by a ray that looks down.
    behind = bp.on_plane(KW, T, 240, 320, 2.0)
    assert (
        behind == {**behind, "valid": False, "error": "behind"}
        and "world_xyz" not in behind
    )
    # A level camera's centre ray never meets a level plane; a lower pixel's does.
    level = _looking([1.0, 0, 0.3], [0, 0, 0.3])
    assert bp.on_plane(KW, level, 240, 320, 0.0)["error"] == "level"
    floor = bp.on_plane(KW, level, 400, 320, 0.0)
    assert floor["valid"] and floor["world_xyz"][2] == 0 and floor["grazing_deg"] < 20
    # Straight down: the grazing angle is a right angle and the range is the height.
    down = bp.on_plane(K, _down(0.1, 0.2, 1.0), 10, 20, 0.1)
    assert down["world_xyz"] == [0.1, 0.2, 0.1] and down["grazing_deg"] == 90
    assert down["range_m"] == 0.9
    # Any plane: a wall x = 0.5 seen by the level camera.
    wall = bp.on_plane(KW, level, 240, 320, 0.5, normal=(1, 0, 0))
    assert wall["valid"] and np.allclose(wall["world_xyz"], [0.5, 0, 0.3])


def test_two_views_meet_where_the_point_is_and_say_by_how_much_they_miss():
    a = _looking([0.9, 0.2, 0.7], [0, 0, 0.1])
    b = _looking([0.0, -1.0, 0.5], [0, 0, 0.1])
    c = _looking([-0.5, 0.6, 1.2], [0, 0, 0.1])
    p = np.array([0.05, -0.08, 0.14])
    px = [bp.project_point(KW, T, p)["pixel"] for T in (a, b, c)]
    two = bp.from_views([(KW, a, *px[0]), (KW, b, *px[1])], digits=9)
    assert (
        two["valid"]
        and two["views"] == 2
        and np.allclose(two["world_xyz"], p, atol=1e-8)
    )
    assert two["skew_m"] < 1e-9 and two["residual_m"] < 1e-9
    three = bp.from_views([(KW, T, *q) for T, q in zip((a, b, c), px)], digits=9)
    assert three["valid"] and three["views"] == 3 and "skew_m" not in three
    assert np.allclose(three["world_xyz"], p, atol=1e-8) and three["residual_m"] < 1e-9
    # Ten pixels off in one view: the rays miss by millimetres, and a limit refuses them.
    off = [px[1][0] + 10, px[1][1]]
    near = bp.from_views([(KW, a, *px[0]), (KW, b, *off)])
    assert near["valid"] and 0.002 < near["skew_m"] < 0.03
    assert np.isclose(near["residual_m"], near["skew_m"] / 2, atol=1e-6)
    assert np.linalg.norm(np.array(near["world_xyz"]) - p) < 0.03
    limited = bp.from_views([(KW, a, *px[0]), (KW, b, *off)], max_residual_m=0.001)
    assert limited["valid"] is False and limited["error"] == "residual"
    assert (
        limited["world_xyz"] == near["world_xyz"]
        and limited["skew_m"] == near["skew_m"]
    )
    kept = bp.from_views([(KW, a, *px[0]), (KW, b, *off)], max_residual_m=0.05)
    assert kept["valid"]
    # Three views pull the point back towards the two that agree.
    pulled = bp.from_views([(KW, a, *px[0]), (KW, b, *off), (KW, c, *px[2])])
    assert pulled["valid"] and 0 < pulled["residual_m"] < 0.02
    assert np.linalg.norm(np.array(pulled["world_xyz"]) - p) < np.linalg.norm(
        np.array(near["world_xyz"]) - p
    )


def test_views_that_do_not_name_one_point_are_refused():
    a = _looking([0.9, 0.2, 0.7], [0, 0, 0.1])
    b = _looking([0.0, -1.0, 0.5], [0, 0, 0.1])
    same = bp.from_views([(KW, a, 240, 320), (KW, a, 240, 320)])
    assert same["valid"] is False and same["error"] == "parallel"
    thrice = bp.from_views([(KW, a, 240, 320)] * 3)
    assert thrice["error"] == "parallel"
    # Back to back: the lines come closest behind both cameras.
    east = _looking([1.0, 0, 0.5], [2.0, 0, 0.5])
    west = _looking([-1.0, 0, 0.5], [-2.0, 0.3, 0.5])
    apart = bp.from_views([(KW, east, 240, 320), (KW, west, 240, 320)])
    assert apart["valid"] is False and apart["error"] == "behind"
    assert bp.from_views(
        [(KW, east, 240, 320), (KW, west, 240, 320), (KW, b, 240, 320)]
    )["error"] in ("behind", "parallel")
    try:
        bp.from_views([(KW, a, 240, 320)])
        raise AssertionError
    except ValueError as e:
        assert "two views" in str(e)


def test_the_shared_cases_are_what_this_module_computes():
    """packages/embodied/test/back-projection-golden.test.ts holds MotorMind's TypeScript geometry
    to the same file."""
    import json

    import back_projection_golden as golden

    assert json.loads(golden.FIXTURE.read_text()) == json.loads(
        json.dumps(golden.cases())
    )
