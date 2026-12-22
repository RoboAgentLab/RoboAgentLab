"""nav_sim's env.back_project: a pixel of the frame against a room whose depth this file draws itself, by casting each
pixel's ray in AI2-THOR's own axes (x, y up, z), with none of the server's camera code."""

import math

import numpy as np
import pytest
from test_nav_sim import Thor

from pi_embodied_services.robots.nav_sim import env_server as ns

W, H, FOV = 80, 60, 60.0
CAMERA_Y, WALL_X, POST = (
    1.4,
    4.0,
    (2.6, 1.7, 0.2),
)  # a wall at x = 4, a post (x, z, half width)


def cast(pos, yaw, horizon):
    """The depth image and each pixel's (x, y, z) in the room: a floor, the wall x = WALL_X and a square post."""
    a, t = math.radians(yaw), math.radians(horizon)
    fwd = np.array([math.sin(a) * math.cos(t), -math.sin(t), math.cos(a) * math.cos(t)])
    right = np.array([math.cos(a), 0.0, -math.sin(a)])
    up = np.cross(fwd, right)
    if up[1] < 0:
        up = -up
    f = (H / 2) / math.tan(math.radians(FOV) / 2)
    eye = np.array([pos["x"], CAMERA_Y, pos["z"]])
    depth, points = np.zeros((H, W), np.float32), np.full((H, W, 3), np.nan)
    px, pz, half = POST
    for r in range(H):
        for c in range(W):
            ray = fwd + (c - W / 2) / f * right - (r - H / 2) / f * up
            hits = []
            if ray[1] < 0:
                hits.append(-CAMERA_Y / ray[1])
            if ray[0] > 0:
                hits.append((WALL_X - eye[0]) / ray[0])
                front = (px - half - eye[0]) / ray[0]
                if abs(eye[2] + front * ray[2] - pz) <= half:
                    hits.append(front)
            hits = [h for h in hits if h > 0]
            if hits:  # the ray's part along the view is 1, so its length is the depth
                depth[r, c] = min(hits)
                points[r, c] = eye + min(hits) * ray
    return depth, points


def room(yaw=90.0, horizon=0.0, **kw):
    f = ns.NavSimFacade(controller=Thor, width=W, height=H, back_project=True, **kw)
    env = f._env
    assert env.fov == FOV
    env.episode.start, env.episode.yaw = {"x": 1.0, "y": 0.9, "z": 1.0}, 90.0
    pos = {"x": 1.5, "y": 0.9, "z": 1.5}
    c = env._controller
    c.pos, c.yaw, c.horizon = pos, yaw, horizon
    env._event = c._event()
    f._obs = env._observe(env._event)
    env.depth, points = cast(pos, yaw, horizon)  # after the observation, which sets it
    return f, points


def expect(point):
    """A room point as [right, ahead, height] of an episode that started at (1, 1) facing +x."""
    x, y, z = point
    return [-(z - 1.0), x - 1.0, y]


@pytest.mark.parametrize("yaw,horizon", [(90.0, 0.0), (120.0, 30.0), (60.0, -30.0)])
def test_a_pixel_is_where_the_room_has_it(yaw, horizon):
    f, points = room(yaw, horizon)
    env = f._env
    seen = [tuple(map(int, rc)) for rc in np.argwhere(env.depth > 0)[::97]]
    assert len(seen) > 10
    for r, c in seen:
        out = f.back_project(r, c)
        want = expect(points[r, c])
        assert out["pixel"] == [r, c]
        assert np.allclose([out["right"], out["ahead"], out["height"]], want, atol=2e-3)
        # The agent stands at (1.5, 1.5): 0.5 m to the left, 0.5 m ahead.
        assert out["distance_m"] == pytest.approx(
            math.hypot(want[0] + 0.5, want[1] - 0.5), abs=2e-3
        )
    many = f.back_project(pixels=[list(seen[0]), [H, 0], list(seen[-1])])
    assert many[1] is None and np.allclose(many[0], expect(points[seen[0]]), atol=2e-3)


def test_a_window_answers_with_what_most_of_it_shows():
    f, points = room()
    post = np.abs(points[..., 0] - (POST[0] - POST[2])) < 1e-6
    rows, cols = np.argwhere(post).min(0), np.argwhere(post).max(0) + 1
    window = dict(
        row_range=[int(rows[0]), 40], col_range=[int(rows[1]) - 1, int(cols[1])]
    )
    out = f.back_project(**window)
    assert (
        out["mode"] == "region" and "median_xyz" not in out and "center_xyz" not in out
    )
    # On the post's front face, not between it and the wall 1.6 m behind.
    assert out["ahead"] == pytest.approx(POST[0] - POST[2] - 1.0, abs=2e-3)
    # Looking down, the bottom rows show the floor; it is left out by its height.
    f, _ = room(horizon=30.0)
    low = dict(row_range=[H - 8, H], col_range=[0, W])
    assert f.back_project(**low)["height"] == pytest.approx(0.0, abs=1e-3)
    assert "too few valid pixels" in f.back_project(**low, height_min=1.2)["error"]
    high = f.back_project(
        row_range=[0, H], col_range=[0, W], height_min=1.0, height_max=1.2
    )
    assert 1.0 <= high["height"] <= 1.2


def test_what_has_no_answer_and_a_run_without_the_flag():
    f, _ = room()
    f._env.depth[3, 4] = 0
    assert "pick another pixel" in f.back_project(3, 4)["error"]
    assert "out of bounds" in f.back_project(H, 0)["error"]
    assert "give row and col" in f.back_project()["error"]
    f._env.depth = None
    with pytest.raises(ValueError, match="no depth frame"):
        f.back_project(1, 1)
    plain = ns.NavSimFacade(controller=Thor, width=W, height=H)
    assert plain.get_env_meta()["back_project"] is False
    assert f.get_env_meta()["back_project"] is True
    with pytest.raises(ValueError, match="--nav-back-project"):
        plain.back_project(1, 1)
    for g, has in ((f, True), (plain, False)):
        g._manifest_ready()
        assert ("back_project" in g._rpc["code.api"]("low")["available"]) is has


def test_a_program_walks_to_a_pixel():
    f, _ = room(mapping=True)
    f._manifest_ready()
    out = f._rpc["code.run"](
        "p = back_project(30, 40)\nq = back_project(pixels=[[30, 40]])\nRESULT = [p, q]\n",
        timeout_s=30,
        tier="low",
    )
    assert out["status"] == "ran", out
    p, q = out["result"]
    assert q == [[p["right"], p["ahead"], p["height"]]]
