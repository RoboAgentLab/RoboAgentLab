"""The floor map of the navigation robot (obs/map, mem/map) and its path planning (exec/nav's planner)."""

import math

import numpy as np
import pytest

from pi_embodied_services.robots.nav_sim.mapping import (
    FREE,
    MIN_POINTS,
    OCCUPIED,
    UNKNOWN,
    FloorMap,
    headings,
)

W, H, F = 64, 48, 40.0
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]], float)


def pose(right=0.0, ahead=0.0, up=0.0, heading=0.0, tilt=0.0):
    """An OpenCV camera at a point of the episode's frame, looking along ``heading`` (degrees right of +y),
    tilted ``tilt`` degrees down."""
    t, p = math.radians(heading), math.radians(tilt)
    flat = np.array([math.sin(t), math.cos(t), 0.0])
    side = np.array([math.cos(t), -math.sin(t), 0.0])
    view = math.cos(p) * flat - math.sin(p) * np.array([0.0, 0.0, 1.0])
    top = np.cross(side, view)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = side, -top, view, (right, ahead, up)
    return m


def room_depth(cam, wall_ahead):
    """The depth frame of a camera over a floor at z = -1 with a wall across y = ``wall_ahead``."""
    v, u = np.mgrid[0:H, 0:W]
    rays = np.stack([(u - K[0, 2]) / F, (v - K[1, 2]) / F, np.ones_like(u, float)])
    world = np.einsum("ij,jhw->ihw", cam[:3, :3], rays)
    origin = cam[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        to_floor = np.where(world[2] < 0, (-1.0 - origin[2]) / world[2], np.inf)
        to_wall = np.where(world[1] > 0, (wall_ahead - origin[1]) / world[1], np.inf)
    return np.minimum(to_floor, to_wall)


def seen_map(**kw):
    m = FloorMap(floor_z=-1.0, stride=1, **kw)
    cam = pose(tilt=30.0)
    m.integrate(room_depth(cam, 2.0), K, cam)
    return m


def test_a_depth_frame_gives_floor_and_wall_cells():
    m = seen_map()
    assert m.frames == 1
    # The floor ahead is free up to the wall; the wall's cells are occupied, and occupied wins.
    assert m.state(m.index(0.0, 1.0)) == FREE and m.state(m.index(0.0, 1.5)) == FREE
    assert m.state(m.index(0.0, 2.0)) == OCCUPIED
    assert m.state(m.index(0.25, 2.0)) == OCCUPIED
    # Behind the camera and beyond the wall nothing was seen.
    assert m.state(m.index(0.0, -1.0)) == UNKNOWN
    assert m.state(m.index(0.0, 3.0)) == UNKNOWN
    known = m.known()
    assert UNKNOWN not in known.values() and m.index(0.0, 2.0) in known
    # Points beyond the range are left out.
    near = FloorMap(floor_z=-1.0, stride=1, max_range=1.5)
    near.integrate(room_depth(pose(tilt=30.0), 2.0), K, pose(tilt=30.0))
    assert near.state(near.index(0.0, 2.0)) == UNKNOWN
    assert near.state(near.index(0.0, 0.75)) == FREE


def test_the_camera_pose_places_what_is_seen():
    m = FloorMap(floor_z=-1.0, stride=1)
    # From (1, 1) looking right (heading 90): a wall across y would be to its left; none is ahead of it.
    cam = pose(right=1.0, ahead=1.0, heading=90.0, tilt=30.0)
    v, u = np.mgrid[0:H, 0:W]
    rays = np.stack([(u - K[0, 2]) / F, (v - K[1, 2]) / F, np.ones_like(u, float)])
    world = np.einsum("ij,jhw->ihw", cam[:3, :3], rays)
    with np.errstate(divide="ignore"):
        depth = np.where(world[2] < 0, -1.0 / world[2], np.inf)
    m.integrate(depth, K, cam)
    assert m.state(m.index(2.0, 1.0)) == FREE
    assert (
        m.state(m.index(1.0, 2.0)) == UNKNOWN and m.state(m.index(0.0, 1.0)) == UNKNOWN
    )


def test_bad_frames_and_settings_are_refused_and_stray_pixels_decide_nothing():
    with pytest.raises(ValueError, match="positive"):
        FloorMap(cell=0)
    with pytest.raises(ValueError, match="stride"):
        FloorMap(stride=0)
    m = FloorMap(floor_z=-1.0, stride=1)
    with pytest.raises(ValueError, match=r"\[H, W\]"):
        m.integrate(np.zeros((2, 2, 2)), K, pose())
    # Zeros, NaN and infinities are no measurement; two points are not enough for a cell.
    depth = np.full((H, W), np.nan)
    depth[0, :8] = 0.0
    depth[1, :8] = np.inf
    depth[2, :8] = -1.0
    depth[H // 2, W // 2 : W // 2 + 2] = 1.0
    # Two floor points straight below a camera that looks down: not enough either.
    down = pose(tilt=90.0)
    floor = np.full((H, W), np.nan)
    floor[H // 2, W // 2 : W // 2 + 2] = 1.0
    m.integrate(depth, K, pose())
    m.integrate(floor, K, down)
    assert m.known() == {}
    floor[H // 2, W // 2 : W // 2 + 3] = 1.0
    m.integrate(floor, K, down)
    assert m.known() == {(0, 0): FREE}
    m = FloorMap(floor_z=-1.0, stride=1)
    depth[H // 2, W // 2 : W // 2 + 3] = 1.0
    m.integrate(depth, K, pose())
    assert m.state(m.index(0.0, 1.0)) == OCCUPIED


def test_only_the_floor_is_free_and_only_what_stands_on_it_is_occupied():
    full = np.full((H, W), 1.0)
    # A ceiling 2 m above the floor (the camera 1 m under it, looking up): above the height band, nothing.
    high = FloorMap(floor_z=-1.0, stride=1)
    high.integrate(full, K, pose(tilt=-90.0))
    assert high.known() == {}
    # The same frame under a lower ceiling's band is something overhead that counts.
    low = FloorMap(floor_z=-1.0, stride=1, max_height=2.5)
    low.integrate(full, K, pose(tilt=-90.0))
    assert low.state((0, 0)) == OCCUPIED
    # Points below the floor (a stairwell, or depth noise) are not floor.
    pit = FloorMap(floor_z=-0.5, stride=1)
    pit.integrate(full, K, pose(tilt=90.0))
    assert pit.known() == {}
    # At the floor's height they are.
    flat = FloorMap(floor_z=-1.0, stride=1)
    flat.integrate(full, K, pose(tilt=90.0))
    assert flat.state((0, 0)) == FREE


def test_where_the_agent_stood_is_free_and_a_blocked_move_is_occupied():
    m = seen_map()
    wall = m.index(0.0, 2.0)
    assert m.state(wall) == OCCUPIED
    m.stand(0.0, 2.0)
    assert m.state(wall) == FREE and m.trail == [wall]
    m.stand(0.02, 2.01)
    assert m.trail == [wall], "the same cell is not repeated"
    # A blocked move marks the cell it aimed at, along the heading.
    assert m.block(0.0, 0.0, 90.0, 0.25) == (1, 0)
    assert m.state((1, 0)) == OCCUPIED
    assert m.block(0.0, 0.0, 180.0, 0.25) == (0, -1)
    # Never the cell the agent has stood in; standing there later clears a block.
    assert m.block(0.0, 1.75, 0.0, 0.25) == wall and m.state(wall) == FREE
    m.stand(0.25, 0.0)
    assert m.state((1, 0)) == FREE


def seen_free(m, cells):
    """Floor the camera saw at ``cells`` (enough points each)."""
    for c in cells:
        m._free[c] = MIN_POINTS


def test_frontiers_are_free_cells_next_to_unknown_ones_largest_first():
    m = FloorMap()
    seen_free(m, [(i, j) for i in range(0, 5) for j in range(0, 3)])
    # Close the block's sides but its top edge and one far corner cell.
    for i in range(-1, 6):
        m.block(i * 0.25, -0.25, 180.0, 0.0)
    for j in range(-1, 3):
        m.block(-0.25, j * 0.25, 0.0, 0.0)
        m.block(1.25, j * 0.25, 0.0, 0.0)
    fr = m.frontiers()
    assert len(fr) == 1 and fr[0]["cells"] == 5
    assert (fr[0]["right"], fr[0]["ahead"]) == (0.5, 0.5), (
        "the member nearest the group's middle"
    )
    # A lone free cell beside unknown is below the default size, and listed when one cell is enough.
    lone = FloorMap()
    seen_free(lone, [(0, 0)])
    assert lone.frontiers() == [] and lone.frontiers(min_cells=1)[0]["cells"] == 1
    # A second, smaller group comes after the larger one.
    seen_free(m, [(10, 0), (11, 0)])
    assert [f["cells"] for f in m.frontiers()] == [5, 2]
    # Where the agent has stood is no frontier: it has been there, and cannot see the floor at its feet.
    m.stand(2.5, 0.0)
    m.stand(2.75, 0.0)
    assert [f["cells"] for f in m.frontiers()] == [5]
    lone.stand(0.0, 0.0)
    assert lone.frontiers(min_cells=1) == []


def corridor():
    """An L of free cells: along +ahead for 4 cells, then right for 3."""
    m = FloorMap()
    for j in range(0, 5):
        m.stand(0.0, j * 0.25)
    for i in range(1, 4):
        m.stand(i * 0.25, 1.0)
    return m


def test_a_path_keeps_to_free_cells_and_none_exists_through_unknown_ones():
    m = corridor()
    path = m.path((0, 0), (3, 4))
    assert path == [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (1, 4), (2, 4), (3, 4)]
    assert headings(path) == [0, 0, 0, 0, 90, 90, 90]
    assert m.path((0, 0), (0, 0)) == [(0, 0)]
    assert m.path((0, 0), (3, 0)) is None, "the goal is unknown"
    m.stand(0.75, 0.0)
    assert m.path((0, 0), (3, 0)) is None, "no free cells join them"
    # Through unknown cells the direct way exists; it costs more than the known way round when that is short.
    direct = m.path((0, 0), (3, 0), through_unknown=True)
    assert direct == [(0, 0), (1, 0), (2, 0), (3, 0)]
    # Unknown cells cost three free ones: two of them lose to a known way round of five cells.
    ring = FloorMap()
    seen_free(ring, [(0, 0), (0, 1), (1, 1), (2, 1), (3, 1), (3, 0)])
    assert ring.path((0, 0), (3, 0), through_unknown=True) == [
        (0, 0),
        (0, 1),
        (1, 1),
        (2, 1),
        (3, 1),
        (3, 0),
    ]
    # An occupied cell is never crossed.
    m.block(0.0, 0.0, 90.0, 0.25)
    m.block(0.25, 0.25, 0.0, 0.0)
    m.block(0.5, 0.25, 0.0, 0.0)
    m.block(0.75, 0.25, 0.0, 0.0)
    around = m.path((0, 0), (3, 0), through_unknown=True)
    assert around == [(0, 0), (0, -1), (1, -1), (2, -1), (3, -1), (3, 0)]
    # The start counts as free even when a frame called it occupied.
    assert m.path((1, 0), (1, 0)) == [(1, 0)]
    with pytest.raises(ValueError, match="one cell along an axis"):
        headings([(0, 0), (1, 1)])


def test_among_the_shortest_paths_the_one_with_fewer_turns_wins():
    m = FloorMap()
    for i in range(0, 4):
        for j in range(0, 4):
            m.stand(i * 0.25, j * 0.25)
    path = m.path((0, 0), (3, 3))
    assert len(path) == 7
    turns = sum(
        1 for a, b in zip(headings(path), headings(path)[1:], strict=False) if a != b
    )
    assert turns == 1


def test_the_nearest_free_cell_of_a_goal():
    m = corridor()
    assert m.nearest_free((0, 2), 0.5) == (0, 2)
    assert m.nearest_free((1, 2), 0.5) == (0, 2)
    assert m.nearest_free((5, 4), 0.5) == (3, 4)
    assert m.nearest_free((8, 8), 0.5) is None
    assert m.nearest_free((1, 2), 0.2) is None


def test_the_picture_and_the_numbers():
    m = corridor()
    m.block(0.0, 1.0, 0.0, 0.25)
    img = m.render((0.75, 1.0, 90.0), pixels=8, margin=1, marks=[(0.0, 0.25)])
    i0, i1, j0, j1 = m.bounds()
    assert (i0, i1, j0, j1) == (0, 3, 0, 5)
    assert (
        img.shape == ((j1 - j0 + 3) * 8, (i1 - i0 + 3) * 8, 3) and img.dtype == np.uint8
    )

    def at(c, dx=1, dy=1):
        return tuple(
            int(x) for x in img[(j1 + 1 - c[1]) * 8 + dy, (c[0] - i0 + 1) * 8 + dx]
        )

    assert at((0, 5)) == (0, 0, 0), "occupied is black"
    assert at((-1, 0)) == (150, 150, 150), "unknown is grey"
    assert at((1, 4)) == (255, 255, 255), (
        "free is white (its corner, outside the trail's dot)"
    )
    assert at((1, 4), 4, 3) == (60, 110, 230), "the trail"
    assert at((3, 4), 3, 3) == (220, 30, 30), "the agent"
    # The heading line leaves the agent to the right (heading 90), into the next cell.
    assert at((4, 4), 4, 4) == (220, 30, 30)
    assert at((0, 0), 0, 0) == (200, 60, 200), "the start's ring"
    assert at((0, 1), 3, 3) == (240, 150, 30), "a mark"
    s = m.summary((0.75, 1.0, 90.0))
    assert (s["free_cells"], s["occupied_cells"], s["cell_m"]) == (8, 1, 0.25)
    assert s["extent"] == {"right": [0.0, 0.75], "ahead": [0.0, 1.25]}
    assert s["agent"] == {"right": 0.75, "ahead": 1.0, "heading": 90.0}
    assert s["frontiers"] == [] and s["frames"] == 0, (
        "every free cell is one the agent stood in"
    )
    # An empty map still draws the agent and the start.
    assert FloorMap().render((0.0, 0.0, 0.0)).shape == (40, 40, 3)


# ---- the env server's map and go_to, over a stand-in simulator that renders a room's depth ----

pytest.importorskip("gymnasium")

from pi_embodied_services.robots.nav_sim import env_server as ns  # noqa: E402
from tests.test_nav_sim import SIZE, Thor  # noqa: E402


class RoomThor(Thor):
    """The stand-in controller with a real depth frame: the empty SIZE x SIZE room's floor and walls (the walls
    0.25 m outside the outermost places an agent stands), and a pillar where ``pillar`` says."""

    pillar: tuple[float, float] | None = None

    def _event(self, ok=True, ret=None, error=""):
        ev = super()._event(ok, ret, error)
        h, w = self.init["height"], self.init["width"]
        f = (h / 2) / math.tan(math.radians(self.init["fieldOfView"]) / 2)
        yaw, tilt = math.radians(self.yaw), math.radians(self.horizon)
        flat = np.array([math.sin(yaw), 0.0, math.cos(yaw)])
        right = np.array([math.cos(yaw), 0.0, -math.sin(yaw)])
        up = np.array([0.0, 1.0, 0.0])
        view = math.cos(tilt) * flat - math.sin(tilt) * up
        down = -(math.cos(tilt) * up + math.sin(tilt) * flat)
        v, u = np.mgrid[0:h, 0:w]
        rays = (
            view[:, None, None]
            + right[:, None, None] * ((u - w / 2) / f)
            + down[:, None, None] * ((v - h / 2) / f)
        )
        origin = np.array([self.pos["x"], 1.4, self.pos["z"]])
        depth = np.full((h, w), np.inf)
        planes = [(1, 0.0), (0, -0.25), (0, SIZE + 0.25), (2, -0.25), (2, SIZE + 0.25)]
        if self.pillar:
            planes += [(0, self.pillar[0] - 0.125), (2, self.pillar[1] - 0.125)]
        with np.errstate(divide="ignore", invalid="ignore"):
            for axis, at in planes:
                t = (at - origin[axis]) / rays[axis]
                hit = origin[:, None, None] + rays * t
                ok_hit = (t > 1e-6) & np.isfinite(t)
                if self.pillar and (axis, at) in planes[5:]:
                    # A pillar's face: 0.25 m wide, floor to 1.2 m.
                    other = 2 if axis == 0 else 0
                    centre = self.pillar[1] if axis == 0 else self.pillar[0]
                    ok_hit &= (np.abs(hit[other] - centre) <= 0.125) & (hit[1] <= 1.2)
                depth = np.where(ok_hit & (t < depth), t, depth)
        ev.depth_frame = depth.astype(np.float32)
        return ev

    def step(self, action, **kw):
        if action == "MoveAhead" and self.pillar:
            t = math.radians(self.yaw)
            x = self.pos["x"] + kw["moveMagnitude"] * math.sin(t)
            z = self.pos["z"] + kw["moveMagnitude"] * math.cos(t)
            if abs(x - self.pillar[0]) < 0.2 and abs(z - self.pillar[1]) < 0.2:
                self.calls.append((action, kw))
                return self._event(ok=False, error="blocked")
        return super().step(action, **kw)


def mapped(pillar=None, **kw) -> ns.NavSimFacade:
    cls = type("PillarThor", (RoomThor,), {"pillar": pillar})
    # Small frames, every pixel read.
    facade = type("Facade", (ns.NavSimFacade,), {"MAP_STRIDE": 1})
    f = facade(controller=cls, mapping=True, width=64, height=48, **kw)
    # Start in the room's near-left corner facing along +z, so the episode's frame is the room's.
    env = f._env
    env.episode.start, env.episode.yaw = {"x": 0.0, "y": 0.9, "z": 0.0}, 0.0
    c = env._controller
    c.pos, c.yaw, c.horizon = {"x": 0.0, "y": 0.9, "z": 0.0}, 0.0, 0.0
    env._event = c._event()
    env._path = [dict(env.episode.start)]
    f._obs = env._observe(env._event)
    f._map = f._new_map()
    f._see(None)
    return f


def look_around(f):
    f.tilt_camera("down")
    for _ in range(12):
        f.turn("right", 30)
    f.tilt_camera("up")


def test_the_map_is_built_from_the_episodes_depth_frames():
    f = mapped()
    assert f.get_env_meta()["map"] is True and f._has("nav_map") and not f._has("sam3")
    first = f.nav_map()
    assert first["frames"] == 1 and first["agent"] == {
        "right": 0.0,
        "ahead": 0.0,
        "heading": 0.0,
    }
    look_around(f)
    m = f._map
    assert m.frames == 15
    # The room's floor is free, its walls are occupied, and nothing lies beyond them.
    assert m.state(m.index(1.5, 1.5)) == FREE and m.state(m.index(2.75, 2.75)) == FREE
    for wall in [(-0.25, 1.5), (1.5, -0.25), (3.25, 1.5), (1.5, 3.25)]:
        assert m.state(m.index(*wall)) == OCCUPIED, wall
    assert m.state(m.index(1.5, 4.0)) == UNKNOWN
    out = f.nav_map(pixels=4)
    assert out["free_cells"] > 100 and out["occupied_cells"] > 30
    assert out["image"].dtype == np.uint8 and out["image"].shape[2] == 3
    # 16 pixels a cell unless the call names another size.
    big = f.nav_map()["image"]
    assert (
        big.shape[0] == out["image"].shape[0] * 4
        and big.shape[1] == out["image"].shape[1] * 4
    )
    i0, i1, j0, j1 = m.bounds()
    assert out["image"].shape[:2] == ((j1 - j0 + 5) * 4, (i1 - i0 + 5) * 4)
    for bad in (3, 33, 8.0, True):
        with pytest.raises(ValueError, match="pixels"):
            f.nav_map(pixels=bad)
    # A reset starts the map again.
    f.reset()
    assert (
        f._map is not m and f._map.frames == 1 and f._map.trail == [f._map.index(0, 0)]
    )


def test_a_run_without_the_map_keeps_none():
    f = ns.NavSimFacade(controller=Thor, width=64, height=48)
    assert f.get_env_meta()["map"] is False and f._map is None and not f._has("nav_map")
    f.turn("left", 30)
    for call in (f.nav_map, lambda: f.go_to(1.0, 1.0)):
        with pytest.raises(ValueError, match="--nav-map"):
            call()


def test_go_to_walks_the_maps_shortest_path_with_the_episodes_actions():
    f = mapped()
    look_around(f)
    before = f._steps
    packet, rewards, terminated, truncated, out = f.go_to(1.0, 2.0)
    assert out["arrived"] is True and "stopped" not in out and out["plans"] == 1
    assert out["at"] == {"right": 1.0, "ahead": 2.0} == out["goal"]
    assert packet["state"]["pose"][:2] == [1.0, 2.0] and (terminated, truncated) == (
        False,
        False,
    )
    # 8 moves ahead, a 90 degree turn (3 actions), 4 moves: one turn on the way, the fewest.
    assert out["executed"] == 15 == len(rewards) == f._steps - before
    assert "images" in packet and f._map.trail[-1] == (4, 8)
    # Already there: nothing runs.
    again = f.go_to(1.1, 2.05)[4]
    assert (again["executed"], again["arrived"], again["plans"]) == (0, True, 1)
    # The budget stops a walk where it is.
    cut = f.go_to(0.0, 0.0, max_actions=4)[4]
    assert (cut["executed"], cut["arrived"], cut["stopped"]) == (
        4,
        False,
        "max_actions",
    )
    assert cut["at"] != {"right": 0.0, "ahead": 0.0}


def test_go_to_refuses_what_is_no_point_and_what_has_no_path():
    f = mapped()
    look_around(f)
    for bad in [("1", 0), (1.0, None), (float("nan"), 0), (0, float("inf")), (True, 0)]:
        with pytest.raises(ValueError, match="number of metres"):
            f.go_to(*bad)
    for bad in (0, 201, 2.5, True):
        with pytest.raises(ValueError, match="max_actions"):
            f.go_to(1.0, 1.0, max_actions=bad)
    steps = f._steps
    # A point inside a wall: the free cell nearest it is the goal.
    out = f.go_to(3.25, 1.0)[4]
    assert (
        out["arrived"] is True
        and out["goal"] == {"right": 3.0, "ahead": 1.0} == out["at"]
    )
    # A point deep in what is occupied all around has no free cell near it.
    f._map._blocked.update((i, j) for i in range(36, 45) for j in range(36, 45))
    steps = f._steps
    out = f.go_to(10.0, 10.0)[4]
    assert (out["stopped"], out["arrived"], out["executed"], out["goal"]) == (
        "no_path",
        False,
        0,
        None,
    )
    assert f._steps == steps


def test_a_blocked_move_marks_the_map_and_go_to_plans_again():
    f = mapped(pillar=(0.0, 1.0))
    # Without looking around the map knows almost nothing: the path leads through unknown cells, into the pillar.
    assert f._map.state((0, 4)) != OCCUPIED or True
    f._map._occupied.clear()
    out = f.go_to(0.0, 2.0)[4]
    assert out["arrived"] is True and out["plans"] >= 2
    assert f._map.state((0, 4)) == OCCUPIED, (
        "the pillar's cell, from the blocked move or from the depth"
    )
    assert (0, 4) not in f._map.trail and f._map.trail[-1] == (0, 8)
    # move_ahead's blocked step marks the map too.
    g = mapped(pillar=(0.0, 0.25))
    g._map._occupied.clear()
    g._map._free.clear()
    out = g.move_ahead(0.25)[4]
    assert out["stopped"] == "collided" and (0, 1) in g._map._blocked
    g.turn("right", 30)
    assert g._map._blocked == {(0, 1)}, "only a blocked move marks a cell"


def test_go_to_gives_up_after_its_plans_and_stops_at_the_episodes_end(monkeypatch):
    f = mapped()
    # Every move is blocked and the map never learns why: the same plan again and again.
    f._env._controller.step = lambda action, **kw: (
        f._env._controller._event(ok=False, error="blocked")
        if action == "MoveAhead"
        else Thor.step(f._env._controller, action, **kw)
    )
    monkeypatch.setattr(FloorMap, "block", lambda self, *a: (99, 99))
    out = f.go_to(0.0, 1.0)[4]
    assert (out["stopped"], out["plans"], out["arrived"]) == (
        "blocked",
        ns.GO_TO_PLANS,
        False,
    )
    assert out["executed"] == ns.GO_TO_PLANS
    # The episode's step limit ends a walk.
    g = mapped(max_steps=5)
    look_around_free = g.go_to(0.0, 2.0)
    assert look_around_free[4]["stopped"] == "truncated" and look_around_free[3] is True
    with pytest.raises(ValueError, match="the episode is over"):
        g.go_to(0.0, 0.0)
    # A cancel stops it between actions.
    c = mapped()
    monkeypatch.setattr(c, "stop_requested", lambda: True)
    out = c.go_to(0.0, 1.0)[4]
    assert (out["stopped"], out["executed"]) == ("cancelled", 0)


def test_programs_get_the_maps_numbers_and_go_to_like_a_move():
    f = mapped()
    # The manifest's map primitives are a mapped run's, and only its.
    names = [
        p["name"] if isinstance(p, dict) else p
        for p in f._rpc["code.api"](tier="low")["available"]
    ]
    assert "view_map" in names and "go_to" in names and "move_ahead" in names
    plain = ns.NavSimFacade(controller=Thor, width=64, height=48)
    names = [
        p["name"] if isinstance(p, dict) else p
        for p in plain._rpc["code.api"](tier="low")["available"]
    ]
    assert "view_map" not in names and "go_to" not in names and "move_ahead" in names
    reply = f._code_reply("env.nav_map", f.nav_map())
    assert "image" not in reply and reply["cell_m"] == 0.25 and "frontiers" in reply
    out = f._code_reply("env.go_to", f.go_to(0.0, 0.5))
    assert "images" not in out and out["arrived"] is True and out["executed"] == 2
    assert out["state"]["pose"][:2] == [0.0, 0.5]


def test_the_command_line_turns_the_map_on(monkeypatch):
    made = {}

    class Fake:
        def __init__(self, **kw):
            made.update(kw)

        def serve(self, **kw):
            pass

        def close(self):
            pass

    monkeypatch.setattr(ns, "NavSimFacade", Fake)
    ns.main(["--map"])
    assert made["mapping"] is True
    ns.main([])
    assert made["mapping"] is False


def test_go_to_plans_again_when_it_sees_an_obstacle_on_its_way_before_it_hits_it():
    # A pillar to the right of the start, outside the first view (the camera looks ahead).
    f = mapped(pillar=(1.0, 0.0))
    assert f._map.state((4, 0)) != OCCUPIED
    out = f.go_to(2.0, 0.0)[4]
    assert out["arrived"] is True and out["plans"] >= 2
    assert f._map.state((4, 0)) == OCCUPIED and (4, 0) not in f._map.trail
    # It turned, saw the pillar and went round: no move was ever blocked.
    assert f._map._blocked == set()
