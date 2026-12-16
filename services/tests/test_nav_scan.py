"""The planar range scan of the navigation robot (obs/lidar:depth_scan): ranges over the depth camera's field of view."""

import math

import numpy as np
import pytest

from pi_embodied_services.robots.nav_sim.mapping import BAND, in_band, points
from pi_embodied_services.robots.nav_sim.scan import (
    LOCOBOT_BODY,
    MAX_RANGE,
    Scan,
    lowest_height,
    planar_scan,
    summarize,
)
from tests.test_nav_map import F, H, K, W, pose, room_depth

#: The test camera's horizontal field of view, in degrees.
FOV = 2 * math.degrees(math.atan((W / 2) / F))


def intrinsics(fov, w=400, h=300):
    """AI2-THOR's camera at ``w`` x ``h`` pixels: its field of view, ``fov`` degrees, is vertical; square pixels."""
    f = (h / 2) / math.tan(math.radians(fov) / 2)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], float)


#: RoboTHOR's LoCoBot (60 degrees) and iTHOR's agent (90) at the challenge's 400x300.
LOCOBOT, ITHOR = intrinsics(60.0), intrinsics(90.0)


def rays(cam, k=K):
    """Each pixel's ray from the camera ``cam`` with the intrinsics ``k`` (the principal point at the frame's
    centre), in the episode's frame, at depth 1 along the view axis: ``[3, H, W]``."""
    h, w = round(2 * k[1, 2]), round(2 * k[0, 2])
    v, u = np.mgrid[0:h, 0:w]
    along = np.stack(
        [(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones_like(u, float)]
    )
    return np.einsum("ij,jhw->ihw", cam[:3, :3], along)


def plane_depth(cam, z, k=K):
    """The depth frame of a camera with the intrinsics ``k`` that sees only a level plane at the height ``z`` of the
    episode's frame."""
    world = rays(cam, k)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (z - cam[2, 3]) / world[2]
    return np.where(np.isfinite(t) & (t > 0), t, np.inf)


def wall_depth(cam, k, wall):
    """room_depth at the intrinsics ``k``: a floor at z = -1 and a wall across y = ``wall``."""
    world, o = rays(cam, k), cam[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        to_floor = np.where(world[2] < 0, (-1.0 - o[2]) / world[2], np.inf)
        to_wall = np.where(world[1] > 0, (wall - o[1]) / world[1], np.inf)
    return np.minimum(to_floor, to_wall)


#: The LoCoBot's base as its camera saw it in AI2-THOR: level plates around the camera's foot, each (height above
#: the floor, radius), the top plate 0.287 m up and the lowest seen 0.154 m up, nothing farther out than 0.25 m.
BASE = ((0.287, 0.12), (0.22, 0.18), (0.154, 0.24))


def base_depth(cam, k, wall, base=BASE):
    """wall_depth with the robot's own base under the camera: the plates of ``base`` around the camera's foot."""
    world, o = rays(cam, k), cam[:3, 3]
    depth = wall_depth(cam, k, wall)
    reach = np.hypot(world[0], world[1])
    for up, radius in base:
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(world[2] < 0, (up - 1.0 - o[2]) / world[2], np.inf)
        depth = np.where((t > 0) & (t * reach <= radius) & (t < depth), t, depth)
    return depth


def post_depth(cam, k, bearing, away, radius=0.03, top=2.0):
    """The depth frame of a camera that sees only a post, a cylinder ``radius`` metres thick from the floor at z = -1
    up to ``top`` metres above it, standing ``away`` metres from the camera at ``bearing`` degrees right of +y."""
    world, o = rays(cam, k), cam[:3, 3]
    b = math.radians(bearing)
    ox, oy = o[0] - away * math.sin(b), o[1] - away * math.cos(b)
    # Where a ray meets the cylinder in the floor's plane: the nearer root of |o + s ray - centre|^2 = radius^2.
    a = world[0] ** 2 + world[1] ** 2
    half = ox * world[0] + oy * world[1]
    disc = half**2 - a * (ox**2 + oy**2 - radius**2)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (-half - np.sqrt(disc)) / a
        up = o[2] + s * world[2] + 1.0
    hit = (disc >= 0) & (s > 0) & (up >= 0) & (up <= top)
    return np.where(hit, s, np.inf)


def bins(s):
    """Each beam's nearest and farthest bearing from the heading, in degrees."""
    w = s.fov_deg / len(s.ranges_m)
    return [(max(0.0, abs(a) - w / 2), abs(a) + w / 2) for a in s.angles_deg]


def wall_ranges_hold(s, wall):
    """Every beam returns the wall ``wall`` metres ahead at ``wall / cos`` of a bearing in its bin."""
    for r, (near, far) in zip(s.ranges_m, bins(s), strict=True):
        assert r is not None
        assert wall / math.cos(math.radians(near)) - 1e-9 <= r
        assert r <= wall / math.cos(math.radians(far)) + 1e-9


def test_a_wall_ahead_gives_its_distance_over_the_cosine_of_each_beams_angle():
    cam = pose()
    s = planar_scan(room_depth(cam, 2.0), K, cam, -1.0)
    assert s.fov_deg == pytest.approx(FOV) and s.source == "depth"
    assert (s.max_range_m, s.band_m) == (MAX_RANGE, BAND)
    # One beam per degree, but none finer than a pixel at the frame's centre: 53 here, left to right.
    assert len(s.ranges_m) == len(s.angles_deg) == int(math.radians(FOV) * F) == 53
    assert s.angles_deg[0] < 0 < s.angles_deg[-1]
    assert s.angles_deg == pytest.approx([-a for a in reversed(s.angles_deg)])
    wall_ranges_hold(s, 2.0)
    assert s.ranges_m[26] == pytest.approx(2.0, abs=1e-12)
    # As many beams as the frame allows: still a return in each.
    assert len(planar_scan(room_depth(cam, 2.0), K, cam, -1.0, beams=53).ranges_m) == 53
    one = planar_scan(room_depth(cam, 2.0), K, cam, -1.0, beams=1)
    assert one.ranges_m == pytest.approx((2.0,)) and one.angles_deg == pytest.approx(
        (0.0,)
    )


def test_a_tilted_camera_gives_the_ranges_a_level_one_gives():
    # Level and tilted down from 1.8 m above the floor (above the band: what it sees of the wall is all below it), and
    # tilted up from 1 m: the range is the distance along the floor. Tilted, a bin holds other pixels, so its range may
    # sit elsewhere in the bin.
    for up, tilt in ((0.8, 0.0), (0.8, 30.0), (0.0, -20.0)):
        cam = pose(up=up, tilt=tilt)
        s = planar_scan(room_depth(cam, 2.0), K, cam, -1.0)
        assert len(s.ranges_m) == 53
        wall_ranges_hold(s, 2.0)
        # The column through the image's centre stays in the heading's vertical plane.
        assert s.ranges_m[26] == pytest.approx(2.0, abs=1e-12)
    # The scan is the camera's own: the same frame from elsewhere, facing elsewhere, gives the same ranges.
    frame = room_depth(pose(tilt=30.0), 2.0)
    here = planar_scan(frame, K, pose(tilt=30.0), -1.0)
    there = pose(right=1.0, ahead=-2.0, heading=120.0, tilt=30.0)
    assert planar_scan(frame, K, there, -1.0).ranges_m == pytest.approx(here.ranges_m)


def test_angles_are_right_of_the_heading():
    # Turned 45 degrees right of a wall across y = 2: the wall is nearer on the left; on the right it is beyond reach.
    cam = pose(heading=45.0)
    s = planar_scan(room_depth(cam, 2.0), K, cam, -1.0)
    for a, r in zip(s.angles_deg, s.ranges_m, strict=True):
        reach = 2.0 / math.cos(math.radians(45.0 + a))
        if reach < MAX_RANGE - 0.3:
            assert r == pytest.approx(reach, rel=0.05)
        elif reach > MAX_RANGE + 0.3:
            assert r is None
    assert s.ranges_m[0] < s.ranges_m[26] and s.ranges_m[-1] is None
    assert summarize(s)["nearest"]["angle_deg"] == s.angles_deg[0]


def test_the_floor_and_the_ceiling_are_no_return_and_a_far_wall_is_none():
    floor = pose(tilt=90.0)
    assert set(planar_scan(plane_depth(floor, -1.0), K, floor, -1.0).ranges_m) == {None}
    # A ceiling 2.5 m above the floor is above the band; a table top 0.5 m above it is in the band.
    up = pose(tilt=-90.0)
    assert set(planar_scan(plane_depth(up, 1.5), K, up, -1.0).ranges_m) == {None}
    down = pose(tilt=30.0)
    assert None not in planar_scan(plane_depth(down, -0.5), K, down, -1.0).ranges_m
    # A wall 4.5 m ahead is within 5 m only near the middle: the outer beams have no return.
    cam = pose()
    far = planar_scan(room_depth(cam, 4.5), K, cam, -1.0)
    for r, (near, out) in zip(far.ranges_m, bins(far), strict=True):
        if 4.5 / math.cos(math.radians(near)) > MAX_RANGE:
            assert r is None
        elif 4.5 / math.cos(math.radians(out)) <= MAX_RANGE:
            assert r is not None and r <= MAX_RANGE
    assert far.ranges_m[0] is None and far.ranges_m[26] == pytest.approx(4.5)
    assert (
        None
        not in planar_scan(room_depth(cam, 4.5), K, cam, -1.0, max_range=6.0).ranges_m
    )


def one_row(height, depth=2.0):
    """A level camera ``height`` metres above the floor that sees only along its centre row, ``depth`` metres away: each
    point is exactly ``height`` above the floor."""
    d = np.full((H, W), np.inf)
    d[int(K[1, 2]), :] = depth
    return planar_scan(d, K, pose(up=height), 0.0)


def test_both_ends_of_the_band_are_in_it_and_a_range_of_max_range_is_a_return():
    low, high = BAND
    assert None not in one_row(low).ranges_m and None not in one_row(high).ranges_m
    assert set(one_row(np.nextafter(low, 0.0)).ranges_m) == {None}
    assert set(one_row(np.nextafter(high, 2.0)).ranges_m) == {None}
    # The pixel at the image's centre is MAX_RANGE ahead, exactly.
    d = np.full((H, W), np.inf)
    d[int(K[1, 2]), int(K[0, 2])] = MAX_RANGE
    s = planar_scan(d, K, pose(up=1.0), 0.0)
    assert s.ranges_m[26] == MAX_RANGE and s.ranges_m.count(None) == 52
    d[int(K[1, 2]), int(K[0, 2])] = np.nextafter(MAX_RANGE, 6.0)
    assert set(planar_scan(d, K, pose(up=1.0), 0.0).ranges_m) == {None}


def test_bad_scans_are_refused():
    cam = pose()
    depth = room_depth(cam, 2.0)
    for beams in (0, 54, 2.5, True, "9"):
        with pytest.raises(ValueError, match="beams is a whole number from 1 to 53"):
            planar_scan(depth, K, cam, -1.0, beams=beams)
    assert len(planar_scan(depth, K, cam, -1.0, beams=np.int64(9)).ranges_m) == 9
    for band in ((1.5, 0.15), (-0.1, 1.0), (0.5, 0.5)):
        with pytest.raises(ValueError, match="band is"):
            planar_scan(depth, K, cam, -1.0, band=band)
    for max_range in (0, -1.0, math.inf, math.nan, True):
        with pytest.raises(ValueError, match="max_range is a positive number"):
            planar_scan(depth, K, cam, -1.0, max_range=max_range)
    for body in ((0.0, 0.3), (0.25, -0.3), (math.nan, 0.3), (0.25, math.inf)):
        with pytest.raises(ValueError, match="body is"):
            planar_scan(depth, K, cam, -1.0, body=body)
    with pytest.raises(ValueError, match=r"\[H, W\]"):
        planar_scan(depth[None], K, cam, -1.0)
    # A camera rolled onto its side has no level image axis to measure bearings from.
    rolled = np.eye(4)
    rolled[:3, :3] = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="rolled"):
        planar_scan(depth, K, rolled, -1.0)


def test_by_default_a_beam_spans_a_degree():
    # At 400x300 a pixel at the frame's centre is finer than a degree: one beam per degree of the field of view.
    cam = pose()
    for k, n, sides in ((LOCOBOT, 75, 0.26), (ITHOR, 106, 0.15)):
        s = planar_scan(wall_depth(cam, k, 2.0), k, cam, -1.0)
        assert len(s.ranges_m) == n == round(s.fov_deg) and None not in s.ranges_m
        # The view takes in the corridor's whole width, 0.2 m to either side, only this far ahead (the docs' number).
        assert 0.2 / math.tan(math.radians(s.fov_deg / 2)) == pytest.approx(
            sides, abs=0.005
        )
    assert planar_scan(wall_depth(cam, LOCOBOT, 2.0), LOCOBOT, cam, -1.0).angles_deg[
        0
    ] == pytest.approx(-37.09, abs=0.005)


def test_what_a_tilted_camera_sees_beyond_the_field_of_view_is_no_return():
    # Tilted 30 degrees down, the LoCoBot's lower rows fan out to about 53 degrees aside, past the field of view's
    # edges at 37.6: a post in the band there, half a metre away, gives no return on either side.
    cam = pose(tilt=30.0)
    edge = planar_scan(wall_depth(cam, LOCOBOT, 2.0), LOCOBOT, cam, -1.0).fov_deg / 2
    assert edge == pytest.approx(37.59, abs=0.005)
    for bearing in (50.0, -50.0):
        depth = post_depth(cam, LOCOBOT, bearing, 0.5)
        world, height = points(depth, LOCOBOT, cam, floor_z=-1.0)
        seen = np.degrees(np.arctan2(world[0], world[1]))[in_band(height)]
        assert (
            seen.size > 100 and edge + 5 < np.abs(seen).min() < np.abs(seen).max() < 54
        )
        s = planar_scan(depth, LOCOBOT, cam, -1.0)
        assert set(s.ranges_m) == {None} and summarize(s)["status"] == "clear"


def test_blind_m_is_how_far_ahead_no_band_height_is_in_view():
    # iTHOR's camera 1.576 m up, above the band, tilted 30 degrees up: its lowest view, 15 degrees under level, meets
    # the band's top 0.076 / tan(15 degrees) m ahead. A wall nearer than that gives no return. That is within a move
    # and the body, so the status is read, clear, and low_m tells what clear leaves out: 0.35 m ahead the camera sees
    # nothing lower than about 1.48 m.
    up = pose(up=0.576, tilt=-30.0)
    s = planar_scan(wall_depth(up, ITHOR, 0.2), ITHOR, up, -1.0)
    assert len(s.ranges_m) == 106 and set(s.ranges_m) == {None}
    assert s.blind_m == pytest.approx(0.076 / math.tan(math.radians(15.0)))
    assert s.blind_m == pytest.approx(0.28, abs=0.005)
    assert (summarize(s)["blind_m"], summarize(s)["status"]) == (s.blind_m, "clear")
    assert summarize(s)["low_m"] == s.low_m == pytest.approx(1.48, abs=0.005)
    # Tilted 10 degrees farther up it is blind beyond 0.35 m: unknown.
    higher = pose(up=0.576, tilt=-40.0)
    s = planar_scan(wall_depth(higher, ITHOR, 0.2), ITHOR, higher, -1.0)
    assert s.blind_m == pytest.approx(0.076 / math.tan(math.radians(5.0)))
    assert summarize(s)["status"] == "unknown"
    # The level LoCoBot's camera sits within the band and sees the horizon: blind for nothing, and blocked by the wall.
    level = pose()
    s = planar_scan(wall_depth(level, LOCOBOT, 0.2), LOCOBOT, level, -1.0)
    assert s.blind_m == 0.0 and summarize(s)["status"] == "blocked"
    assert summarize(s)["nearest"]["range_m"] == pytest.approx(0.2)
    # 1.8 m up and level, the lowest view meets the band's top 0.3 / tan(atan(0.6)) = 0.5 m ahead: more than a move,
    # so unknown; with the wall beyond that the ranges are still read.
    high = pose(up=0.8)
    s = planar_scan(room_depth(high, 2.0), K, high, -1.0)
    assert s.blind_m == pytest.approx(0.5) and None not in s.ranges_m
    assert summarize(s)["status"] == "unknown"
    # No band height in view within reach: tilted up until the lowest view is above level, or with 0.4 m of reach.
    nothing = np.full((H, W), np.inf)
    for cam, reach in ((pose(up=0.8, tilt=-40.0), MAX_RANGE), (high, 0.4)):
        s = planar_scan(nothing, K, cam, -1.0, max_range=reach)
        assert s.blind_m is None and summarize(s)["status"] == "unknown"
    # Straight down or straight up from within the band, what is right beside the camera is in view.
    for tilt in (90.0, -90.0):
        assert planar_scan(nothing, K, pose(tilt=tilt), -1.0).blind_m == 0.0
    # Below the band, level: the band's bottom enters the top of the view 0.05 / 0.6 m ahead; looking straight down,
    # never.
    low = pose(up=-0.9)
    assert planar_scan(nothing, K, low, -1.0).blind_m == pytest.approx(0.05 / 0.6)
    assert planar_scan(nothing, K, pose(up=-0.9, tilt=90.0), -1.0).blind_m is None


def scan_of(*ranges, fov=50.0, ahead=None, blind=0.0, low=0.0):
    """A scan of these ranges in equal beams over ``fov`` degrees (five: at -20, -10, 0, 10 and 20 degrees), its way
    ahead ``ahead`` metres, blind for ``blind`` metres ahead, its lowest view ``low`` metres above the floor 0.35 m
    ahead."""
    w = fov / len(ranges)
    return Scan(
        angles_deg=tuple(-fov / 2 + (i + 0.5) * w for i in range(len(ranges))),
        ranges_m=ranges,
        fov_deg=fov,
        max_range_m=MAX_RANGE,
        band_m=BAND,
        ahead_m=ahead,
        blind_m=blind,
        low_m=low,
    )


def test_the_summary_gives_sectors_the_nearest_return_and_the_scans_way_ahead():
    s = summarize(scan_of(1.0, None, 2.0, 0.6, None, ahead=0.59))
    assert [(x["from_deg"], x["to_deg"], x["min_m"]) for x in s["sectors"]] == [
        (-25.0, -15.0, 1.0),
        (-15.0, -5.0, None),
        (-5.0, 5.0, 2.0),
        (5.0, 15.0, 0.6),
        (15.0, 25.0, None),
    ]
    assert s["nearest"] == {"range_m": 0.6, "angle_deg": 10.0}
    # The way ahead is the scan's own, read from its points: the summary takes it as it is, whatever the beams say.
    assert s["ahead_m"] == 0.59
    assert (s["status"], s["blind_m"], s["low_m"]) == ("clear", 0.0, 0.0)
    assert summarize(scan_of(1.0, None, None, None, None, low=None))["low_m"] is None
    # Two sectors: a beam belongs to the one its middle is in.
    two = summarize(scan_of(1.0, None, 2.0, 0.6, None), sectors=2)["sectors"]
    assert [(x["from_deg"], x["to_deg"], x["min_m"]) for x in two] == [
        (-25.0, 0.0, 1.0),
        (0.0, 25.0, 0.6),
    ]
    # Of equal ranges the one most ahead is the nearest.
    s = summarize(scan_of(0.9, 0.9, None, 3.0, None))
    assert s["nearest"] == {"range_m": 0.9, "angle_deg": -10.0} and s["ahead_m"] is None
    s = summarize(scan_of(0.9, None, None, None, 0.9))
    assert s["nearest"] == {"range_m": 0.9, "angle_deg": -20.0}
    none = summarize(scan_of(None, None, None, None, None))
    assert none["nearest"] is None and none["ahead_m"] is None
    assert none["status"] == "clear" and {x["min_m"] for x in none["sectors"]} == {None}
    # Five sectors unless the scan has fewer beams: then one a beam. Only a split asked for may be refused.
    three = scan_of(1.0, None, 2.0, fov=30.0)
    assert [(x["from_deg"], x["min_m"]) for x in summarize(three)["sectors"]] == [
        (-15.0, 1.0),
        (-5.0, None),
        (5.0, 2.0),
    ]
    with pytest.raises(
        ValueError, match="sectors is a whole number from 1 to 3, not 5"
    ):
        summarize(three, 5)
    assert three.view(0)["sectors"] == summarize(three)["sectors"]


def dots(*seen, cam=None, **kw):
    """The scan of a camera, by default level and 1 m above the floor, that sees only these pixels of its centre row,
    each ``(column, depth)``: from the level one, a point ``depth`` metres ahead along the heading and ``(column - 32) /
    40 * depth`` metres right of it, exactly 1 m above the floor."""
    d = np.full((H, W), np.inf)
    for u, depth in seen:
        d[int(K[1, 2]), u] = depth
    return planar_scan(d, K, pose() if cam is None else cam, -1.0, **kw)


def test_the_way_ahead_is_the_nearest_point_in_the_corridor_a_move_sweeps():
    # A point is in the corridor when it is at most 0.2 m to the side of the heading, both ends included, and then as
    # far ahead as it is along the heading: column 40 at 1 m is 0.2 m right of it, column 24 0.2 m left.
    for u in (40, 24):
        assert dots((u, 1.0)).ahead_m == 1.0
        assert dots((u, math.nextafter(1.0, 2.0))).ahead_m is None
    # A point beside the corridor is in no move's way, however near: 0.21 m to either side, 0.42 m ahead.
    for u in (52, 12):
        s = summarize(dots((u, 0.42)))
        assert s["ahead_m"] is None and s["status"] == "clear"
        assert s["nearest"]["range_m"] == pytest.approx(math.hypot(0.21, 0.42))
    # One in it blocks the move by its distance along the heading, not its range: 0.153 m aside and 0.34 m ahead is
    # 0.373 m away.
    s = summarize(dots((50, 0.34)))
    assert s["ahead_m"] == 0.34 and s["status"] == "blocked"
    assert s["nearest"]["range_m"] == pytest.approx(math.hypot(0.153, 0.34))
    # Of two in it the nearer along the heading counts, not the nearer by range: 0.4 m ahead and 0.19 m aside (0.443 m
    # away) before 0.42 m straight ahead.
    s = summarize(dots((51, 0.4), (32, 0.42)))
    assert s["ahead_m"] == 0.4 and s["status"] == "slow"
    assert s["nearest"]["range_m"] == pytest.approx(0.42)
    # Seen from a camera looking straight down, a point right under it is no distance ahead: in no move's way.
    down = np.eye(4)
    down[:3, :3] = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
    s = dots((32, 0.5), cam=down)
    assert s.ranges_m.count(0.0) == 1 and s.blind_m == 0.0
    assert s.ahead_m is None and summarize(s)["status"] == "clear"


def test_the_way_ahead_takes_only_the_points_the_beams_take():
    # Tilted 30 degrees down, the LoCoBot sees a thin post 0.28 m away 40 degrees to either side, just past the field
    # of view's edges at 37.6: it is in the corridor, 0.17 to 0.19 m aside and 0.21 to 0.22 m ahead, but outside the
    # view no beam takes it, and neither does the way ahead.
    cam = pose(tilt=30.0)
    for bearing in (40.0, -40.0):
        depth = post_depth(cam, LOCOBOT, bearing, 0.28, radius=0.005)
        world, height = points(depth, LOCOBOT, cam, floor_z=-1.0)
        aside, ahead = np.abs(world[0, in_band(height)]), world[1, in_band(height)]
        assert aside.size > 1000 and aside.max() < 0.19 and ahead.max() < 0.22
        assert np.degrees(np.arctan2(aside, ahead)).min() > 37.59 + 1.0
        s = planar_scan(depth, LOCOBOT, cam, -1.0)
        assert set(s.ranges_m) == {None} and s.ahead_m is None
        assert summarize(s)["status"] == "clear"
    # Nor beyond max_range: 0.3 m straight ahead counts with 0.3 m of reach, not with less; 0.15 m aside and 0.4 m
    # ahead is 0.427 m away, beyond 0.42 m of reach, though its distance along the heading is within it.
    s = dots((32, 0.3), max_range=0.3)
    assert s.ahead_m == 0.3 and summarize(s)["status"] == "blocked"
    s = dots((32, 0.3), max_range=math.nextafter(0.3, 0.0))
    assert s.ahead_m is None and summarize(s)["status"] == "clear"
    assert dots((47, 0.4), max_range=0.42).ahead_m is None
    assert dots((47, 0.4), max_range=0.43).ahead_m == 0.4


def test_every_beam_count_gives_the_same_way_ahead_and_status():
    # A thin post 0.38 m from the level LoCoBot, 31 degrees right, has its centre 0.326 m ahead and 0.196 m aside: its
    # near side is in the corridor, within a move and the body. Read from the beams, a scan put it at its beam's
    # middle angle: out of the corridor at 9 beams, straight ahead and slow at 1. Read from the points it is blocked at
    # every count, the most this 400x300 frame allows included (340: 360 would be finer than a pixel at its centre).
    # iTHOR's agent likewise, with a post 0.36 m away 20 degrees right (0.338 m ahead, 0.123 m aside).
    cam = pose()
    posts = ((LOCOBOT, 31.0, 0.38, 340), (ITHOR, 20.0, 0.36, 278))
    for k, bearing, away, most in posts:
        depth = post_depth(cam, k, bearing, away, radius=0.01)
        with pytest.raises(ValueError, match=f"from 1 to {most}, not 360"):
            planar_scan(depth, k, cam, -1.0, beams=360)
        counts = (None, 1, 3, 9, most)
        scans = [planar_scan(depth, k, cam, -1.0, beams=b) for b in counts]
        n = [len(s.ranges_m) for s in scans]
        assert n == [round(scans[0].fov_deg), 1, 3, 9, most]
        seen = {(summarize(s)["ahead_m"], summarize(s)["status"]) for s in scans}
        assert seen == {(scans[0].ahead_m, "blocked")}, n
        # The post's nearest point along the heading is its centre's distance along it less its radius.
        centre = away * math.cos(math.radians(bearing))
        assert scans[0].ahead_m == pytest.approx(centre - 0.01, abs=1e-3)


def test_the_status_is_blocked_within_a_move_and_the_body_and_slow_within_half_a_metre():
    # The status follows the way ahead alone: beams that return 0.1 m away all across leave it as ahead_m says.
    def status(ahead):
        return summarize(scan_of(0.1, 0.1, 0.1, 0.1, 0.1, ahead=ahead))["status"]

    assert [status(a) for a in (0.1, 0.3, 0.35)] == ["blocked"] * 3
    assert [status(a) for a in (np.nextafter(0.35, 1.0), 0.5)] == ["slow", "slow"]
    assert [status(a) for a in (np.nextafter(0.5, 1.0), None)] == ["clear", "clear"]
    ahead = scan_of(None, None, None, None, None, ahead=0.4)
    assert summarize(ahead)["status"] == "slow"
    assert summarize(ahead, slow_m=0.36)["status"] == "clear"
    assert summarize(ahead, stop_m=0.4)["status"] == "blocked"


def test_the_status_is_unknown_while_the_scan_is_blind_beyond_a_move_and_the_body():
    def status(blind, **kw):
        return summarize(
            scan_of(3.0, None, 0.4, None, None, ahead=0.4, blind=blind), **kw
        )["status"]

    assert [status(b) for b in (0.0, 0.35)] == ["slow", "slow"]
    assert [status(b) for b in (np.nextafter(0.35, 1.0), 2.0, None)] == ["unknown"] * 3
    # The bound is stop_m.
    assert status(0.3, stop_m=0.3) == "slow"
    assert status(np.nextafter(0.3, 1.0), stop_m=0.3) == "unknown"
    assert summarize(scan_of(None, None, None, blind=None))["blind_m"] is None


def test_low_m_is_the_lowest_height_the_camera_sees_a_move_and_the_body_ahead():
    nothing = np.full((300, 400), np.inf)

    def low(k, height, tilt):
        cam = pose(up=height - 1.0, tilt=tilt)
        return planar_scan(nothing, k, cam, -1.0).low_m

    # Level, the LoCoBot's camera 0.87 m up sees nothing lower than about 0.67 m 0.35 m ahead (its lowest view is 30
    # degrees under level), iTHOR's 1.576 m up nothing lower than about 1.23 m (45 degrees): a counter top 0.9 m high
    # there is out of iTHOR's view.
    assert low(LOCOBOT, 0.87, 0.0) == pytest.approx(
        0.87 - 0.35 * math.tan(math.radians(30.0))
    )
    assert low(LOCOBOT, 0.87, 0.0) == pytest.approx(0.67, abs=0.005)
    assert low(ITHOR, 1.576, 0.0) == pytest.approx(1.576 - 0.35)
    assert low(ITHOR, 1.576, 0.0) == pytest.approx(1.23, abs=0.005)
    # Tilting the camera down lowers it: 30 degrees down the LoCoBot sees down to about 0.26 m there.
    assert low(LOCOBOT, 0.87, 30.0) == pytest.approx(
        0.87 - 0.35 * math.tan(math.radians(60.0))
    )
    assert low(LOCOBOT, 0.87, 30.0) == pytest.approx(0.26, abs=0.005)
    # 60 degrees down the LoCoBot looks straight down and iTHOR's agent past it, back under itself: both see down to
    # the floor there.
    assert low(LOCOBOT, 0.87, 60.0) == 0.0 and low(ITHOR, 1.576, 60.0) == 0.0
    # Lower than 0.35 tan(60 degrees) m, the LoCoBot's lowest ray 30 degrees down meets the floor before 0.35 m: the
    # view there goes down to the floor. A centimetre higher it stops a centimetre above it.
    edge = 0.35 * math.tan(math.radians(60.0))
    assert low(LOCOBOT, edge - 0.01, 30.0) == 0.0
    assert low(LOCOBOT, edge + 0.01, 30.0) == pytest.approx(0.01, abs=1e-9)
    # Tilted up until even its lowest view passes over the band's top 0.35 m ahead, the camera sees no band height
    # there: iTHOR's 35 degrees up (1.514 m), not 30 (1.482 m).
    assert low(ITHOR, 1.576, -35.0) is None
    assert low(ITHOR, 1.576, -30.0) == pytest.approx(
        1.576 - 0.35 * math.tan(math.radians(15.0))
    )
    # Both ends of the band are in it: a lowest ray level at the band's top, a highest ray level at its bottom.
    assert lowest_height(0.0, 0.5, 0.0, 1.5, BAND, 0.35) == 1.5
    assert lowest_height(0.0, 0.5, 0.0, np.nextafter(1.5, 2.0), BAND, 0.35) is None
    assert lowest_height(-0.5, 0.5, 0.5, 0.15, BAND, 0.35) == 0.0
    assert lowest_height(-0.5, 0.5, 0.5, np.nextafter(0.15, 0.0), BAND, 0.35) is None
    # A view all at or above straight up, or all at or past straight down, has nothing ahead; past them it looks back,
    # where its rays' heights would read as ones ahead.
    assert lowest_height(math.pi / 2, 0.3, 0.0, 1.0, BAND, 0.35) is None
    assert lowest_height(-math.pi / 2, 0.0, 0.3, 1.0, BAND, 0.35) is None
    assert lowest_height(math.pi / 2 + 0.5, 0.3, 0.3, 1.0, BAND, 0.35) is None
    assert lowest_height(-math.pi / 2 - 0.5, 0.3, 0.3, 1.0, BAND, 0.35) is None


def test_the_locobots_own_base_is_left_out_and_nothing_else():
    # The LoCoBot's camera, 0.87 m up and tilted 60 degrees down, sees its base under it (0.154 to 0.287 m above the
    # floor, within 0.24 m of the camera) and a wall 0.6 m ahead. Left out, the base blocks nothing: the scan reads
    # the wall.
    cam = pose(up=-0.13, tilt=60.0)
    frame = base_depth(cam, LOCOBOT, 0.6)
    world, height = points(frame, LOCOBOT, cam, floor_z=-1.0)
    base = in_band(height) & (np.hypot(world[0], world[1]) <= 0.25)
    assert base.sum() > 1000
    assert 0.15 < height[base].min() < 0.16 and 0.28 < height[base].max() < 0.29
    left_out = planar_scan(frame, LOCOBOT, cam, -1.0, body=LOCOBOT_BODY)
    s = summarize(left_out)
    assert s["nearest"]["range_m"] == pytest.approx(0.6)
    assert s["ahead_m"] == pytest.approx(0.6, abs=0.005) and s["status"] == "clear"
    # The scan says what it left out, so a reader of the record can tell the filter applied.
    assert left_out.body == LOCOBOT_BODY == (0.25, 0.3)
    assert left_out.view(0)["body"] == {"radius_m": 0.25, "top_m": 0.3}
    # iTHOR's agent never sees itself, so it has no body: the same points are kept, and they block the way, the base
    # in front of the camera's foot within a few centimetres along the heading.
    seen_all = planar_scan(frame, LOCOBOT, cam, -1.0)
    s = summarize(seen_all)
    assert s["nearest"]["range_m"] < 0.01 and s["status"] == "blocked"
    assert s["ahead_m"] < 0.05 and seen_all.body is None
    assert seen_all.view(0)["body"] is None
    # Only what is inside the base is left out: a plate 0.31 m up is kept right under the camera; one 0.29 m up is left
    # out within 0.25 m of the camera and kept beyond, at 0.26 m among others.
    for up, near, far in ((0.31, 0.0, 0.01), (0.29, 0.25, 0.26)):
        plate = plane_depth(cam, up - 1.0, LOCOBOT)
        s = planar_scan(plate, LOCOBOT, cam, -1.0, body=LOCOBOT_BODY)
        assert near < summarize(s)["nearest"]["range_m"] < far, up


def test_the_summary_refuses_what_is_no_split():
    s = scan_of(1.0, None, 2.0, 0.6, None)
    for sectors in (0, 6, 2.0, True):
        with pytest.raises(ValueError, match="sectors is a whole number from 1 to 5"):
            summarize(s, sectors)
    for stop_m, slow_m in ((0.6, 0.5), (0.0, 0.5)):
        with pytest.raises(ValueError, match="0 < stop_m <= slow_m"):
            summarize(s, stop_m=stop_m, slow_m=slow_m)
    full = s.view(7, 1)
    assert full["step"] == 7 and full["sectors"][0]["min_m"] == 0.6
    assert full["body"] is None
    assert set(full) == {
        "angles_deg",
        "ranges_m",
        "fov_deg",
        "max_range_m",
        "band_m",
        "body",
        "source",
        "step",
        "sectors",
        "nearest",
        "ahead_m",
        "blind_m",
        "low_m",
        "status",
    }


# ---- the env server's scan, over the stand-in simulator ----

pytest.importorskip("gymnasium")

from pi_embodied_services.robots.nav_sim import env_server as ns  # noqa: E402
from tests.test_nav_sim import Thor, facade  # noqa: E402

SUMMARY = {"sectors", "nearest", "ahead_m", "blind_m", "low_m", "status"}


class WallThor(Thor):
    """The stand-in controller, its depth frames ``depth`` metres everywhere: a wall that far ahead of a level camera."""

    depth = 2.0

    def _event(self, ok=True, ret=None, error=""):
        ev = super()._event(ok, ret, error)
        ev.depth_frame = np.full_like(ev.depth_frame, self.depth)
        return ev


def scanned(**kw) -> ns.NavSimFacade:
    return ns.NavSimFacade(controller=WallThor, scan=True, width=64, height=48, **kw)


def code_names(f, tier="low"):
    return [
        p["name"] if isinstance(p, dict) else p
        for p in f._rpc["code.api"](tier=tier)["available"]
    ]


def test_the_servers_scan_reads_the_current_frame_and_rides_in_every_observation():
    f = scanned()
    meta = f.get_env_meta()
    assert meta["scan"] is True and meta["state_keys"] == ["pose", "horizon", "scan"]
    assert f._has("lidar") is True and f._has("nav_map") is False
    s = f.scan()
    # The LoCoBot's 60 degree vertical view is about 75 degrees across at 4:3.
    assert s["fov_deg"] == pytest.approx(
        2 * math.degrees(math.atan(4 / 3 * math.tan(math.radians(30))))
    )
    assert (s["source"], s["step"], s["status"], s["band_m"]) == (
        "depth",
        0,
        "clear",
        [0.15, 1.5],
    )
    # The way ahead is read from the points: a level camera's depth is the distance along its heading, the wall's 2 m.
    assert s["ahead_m"] == pytest.approx(2.0) and s["nearest"][
        "range_m"
    ] == pytest.approx(2.0)
    assert all(type(r) is float for r in s["ranges_m"] + s["angles_deg"])
    assert type(s["fov_deg"]) is float and type(s["step"]) is int
    assert type(s["ahead_m"]) is float and type(s["low_m"]) is float
    # The camera, 1.4 m above the floor and level, sits within the band and sees the horizon, and 0.35 m ahead
    # nothing lower than 0.35 tan(30 degrees) m under itself.
    assert s["blind_m"] == 0.0
    assert s["low_m"] == pytest.approx(1.4 - 0.35 * math.tan(math.radians(30.0)))
    # Every observation carries the summary of its own frame in five sectors, never the ranges.
    c = f._env._controller
    assert set(f.state()["state"]["scan"]) == SUMMARY
    assert len(f.state()["state"]["scan"]["sectors"]) == 5
    c.depth = 0.45
    packet = f.turn("left", 30)[0]
    assert packet["state"]["scan"]["status"] == "slow"
    assert packet["state"]["scan"]["ahead_m"] == pytest.approx(0.45, rel=0.005)
    c.depth = 0.2
    moved = f.step(1)[0]["state"]["scan"]
    assert moved["status"] == "blocked" and f.scan()["step"] == 2
    assert len(moved["sectors"]) == 5
    assert f.state()["state"]["scan"] == moved
    # A reset's first observation is of the new episode's frame.
    c.depth = 2.0
    assert f.reset(seed=1)[0]["state"]["scan"]["status"] == "clear"
    less = f.scan(beams=9, sectors=3)
    assert len(less["ranges_m"]) == 9 and len(less["sectors"]) == 3
    with pytest.raises(ValueError, match="beams is a whole number"):
        f.scan(beams=0)
    with pytest.raises(ValueError, match="sectors is a whole number from 1 to 9"):
        f.scan(beams=9, sectors=10)
    # Fewer beams than the default five sectors: one sector a beam, unless more are asked for.
    assert len(f.scan(beams=3)["sectors"]) == 3
    with pytest.raises(
        ValueError, match="sectors is a whole number from 1 to 3, not 5"
    ):
        f.scan(beams=3, sectors=5)
    f._env.depth = None
    f._scan = None
    with pytest.raises(ValueError, match="no depth frame"):
        f.scan()
    assert f.state()["state"]["scan"] is None


class LowWallThor(Thor):
    """The stand-in controller over a bare floor with a wall ``tall`` metres high across the way ``ahead`` metres in
    front of the camera, which is 1.4 m above the floor and 0.5 m above the agent's own position."""

    ahead, tall = 3.0, 0.3

    def _event(self, ok=True, ret=None, error=""):
        ev = super()._event(ok, ret, error)
        h, w = self.init["height"], self.init["width"]
        f = (h / 2) / math.tan(math.radians(self.init["fieldOfView"]) / 2)
        tilt = math.radians(self.horizon)
        down = (np.mgrid[0:h, 0:w][0] - h / 2) / f
        # Each pixel's ray at depth 1 along the view axis: how far it goes ahead, and up.
        ahead = math.cos(tilt) - down * math.sin(tilt)
        up = -(math.sin(tilt) + down * math.cos(tilt))
        with np.errstate(divide="ignore", invalid="ignore"):
            floor = np.where(up < 0, -1.4 / up, np.inf)
            t = np.where(ahead > 0, self.ahead / ahead, np.inf)
            z = 1.4 + t * up
        wall = np.where((z >= 0) & (z <= self.tall), t, np.inf)
        ev.depth_frame = np.minimum(floor, wall).astype(np.float32)
        return ev


def test_the_servers_band_is_measured_from_the_floor_the_map_uses():
    # The floor is the start's own height below the agent (0.9 m), 1.4 m below the camera: the low wall's upper half is
    # in the band, the floor is not. A band measured from the start's height, or from above it, holds neither.
    f = ns.NavSimFacade(controller=LowWallThor, scan=True, width=64, height=48)
    for tilt in (None, "down"):
        if tilt:
            # Tilted down, the floor in front of the wall is in view too.
            f.tilt_camera(tilt)
        # Nine beams: in a frame this small a tilted camera's columns can miss a beam of one degree.
        s = f.scan(beams=9)
        assert None not in s["ranges_m"] and s["blind_m"] == 0.0
        assert s["ahead_m"] == pytest.approx(3.0, abs=1e-3) and s["status"] == "clear"
        # The observation's summary reads the same frame from the same floor.
        packet = f.state()["state"]["scan"]
        assert packet["nearest"]["range_m"] == pytest.approx(3.0, abs=1e-3)
    assert f.state()["state"]["horizon"] == [30.0]


class BaseThor(Thor):
    """The stand-in controller with its camera 0.87 m above the floor and tilted 60 degrees down, as the LoCoBot's can
    be, over base_depth: the agent's own base under the camera and a wall 0.6 m ahead."""

    def _event(self, ok=True, ret=None, error=""):
        ev = super()._event(ok, ret, error)
        # The floor is at y = 0, 0.9 m below the agent's position.
        ev.metadata["cameraPosition"]["y"] = 0.87
        ev.metadata["agent"]["cameraHorizon"] = 60.0
        h, w = self.init["height"], self.init["width"]
        k = intrinsics(self.init["fieldOfView"], w, h)
        frame = base_depth(pose(up=0.87 - 1.0, tilt=60.0), k, 0.6)
        ev.depth_frame = frame.astype(np.float32)
        return ev


def test_the_server_leaves_out_the_base_of_the_locobot_and_of_no_other_agent():
    # A RoboTHOR scene's agent is the LoCoBot: its camera sees its own base, which the scan leaves out, and reads the
    # wall 0.6 m ahead.
    f = ns.NavSimFacade(controller=BaseThor, scan=True, width=64, height=48)
    assert f._env._controller.init["agentMode"] == "locobot"
    s = f.scan()
    assert s["nearest"]["range_m"] == pytest.approx(0.6, abs=1e-3)
    assert s["status"] == "clear" and f.state()["state"]["scan"]["status"] == "clear"
    # The scan says what it left out, at any beams; the summary every observation carries does not repeat it.
    assert s["body"] == f.scan(beams=9)["body"] == {"radius_m": 0.25, "top_m": 0.3}
    assert set(f.state()["state"]["scan"]) == SUMMARY
    # iTHOR's agent never sees itself: in an iTHOR scene the same points are kept, and they block the way.
    g = ns.NavSimFacade(
        controller=BaseThor, scan=True, width=64, height=48, scene="FloorPlan1"
    )
    assert g._env._controller.init["agentMode"] == "default"
    s = g.scan()
    assert s["nearest"]["range_m"] < 0.25 and s["status"] == "blocked"
    assert "body" in s and s["body"] is None
    assert set(g.state()["state"]["scan"]) == SUMMARY


class PostThor(Thor):
    """The stand-in controller whose camera, 1.4 m above the floor and level, sees only a thin post ``away`` metres
    off, ``bearing`` degrees right of its heading (post_depth at the agent's own intrinsics)."""

    bearing, away = 31.0, 0.38

    def _event(self, ok=True, ret=None, error=""):
        ev = super()._event(ok, ret, error)
        h, w = self.init["height"], self.init["width"]
        k = intrinsics(self.init["fieldOfView"], w, h)
        post = post_depth(pose(up=0.4), k, self.bearing, self.away, radius=0.01)
        ev.depth_frame = post.astype(np.float32)
        return ev


def test_the_servers_scans_of_one_frame_agree_on_the_way_ahead_whatever_the_beams():
    # The posts of the beam-count test, at the challenge's 400x300: whatever beams env.scan is asked for, its way ahead
    # and status are those of the observation's summary, blocked, for the LoCoBot and for iTHOR's agent.
    for scene, bearing, away, most in (
        ("FloorPlan_Train1_1", 31.0, 0.38, 340),
        ("FloorPlan1", 20.0, 0.36, 278),
    ):
        post = type("Post", (PostThor,), {"bearing": bearing, "away": away})
        f = ns.NavSimFacade(
            controller=post, scan=True, width=400, height=300, scene=scene
        )
        seen = f.state()["state"]["scan"]
        assert seen["status"] == "blocked"
        assert seen["ahead_m"] == pytest.approx(
            away * math.cos(math.radians(bearing)) - 0.01, abs=1e-3
        )
        for beams in (None, 1, 3, 9, most):
            s = f.scan(beams=beams)
            assert len(s["ranges_m"]) == (beams or round(s["fov_deg"]))
            assert (s["ahead_m"], s["status"]) == (seen["ahead_m"], "blocked"), beams


def test_a_run_without_the_scan_has_none_and_a_program_gets_it_only_with_it():
    f = facade(width=64, height=48)
    meta = f.get_env_meta()
    assert meta["scan"] is False and meta["state_keys"] == ["pose", "horizon"]
    assert f._has("lidar") is False
    with pytest.raises(ValueError, match="--nav-scan"):
        f.scan()
    assert "scan" not in f.state()["state"]
    assert "scan" not in f.move_ahead(0.25)[0]["state"]
    assert "scan" not in f.reset(seed=1)[0]["state"]
    f._manifest_ready()
    assert "view_scan" not in code_names(f) and "move_ahead" in code_names(f)
    g = scanned()
    g._manifest_ready()
    assert "view_scan" in code_names(g) and "view_map" not in code_names(g)
    assert "view_scan" not in code_names(g, "raw")
    out = g._rpc["code.run"](
        "s = view_scan(beams=9, sectors=3)\n"
        "m = move_ahead(0.25)\n"
        "RESULT = [len(s['ranges_m']), [x['min_m'] is not None for x in s['sectors']], s['status'],"
        " round(s['ahead_m'], 6), sorted(m['state']['scan']), state()['state']['scan']['status']]\n",
        timeout_s=30,
        tier="low",
    )
    assert out["status"] == "ran", out
    assert out["result"] == [
        9,
        [True, True, True],
        "clear",
        2.0,
        sorted(SUMMARY),
        "clear",
    ]


def test_the_command_line_asks_for_the_scan(monkeypatch):
    made = {}

    class Stop(Exception):
        pass

    def fake(**kw):
        made.update(kw)
        raise Stop

    monkeypatch.setattr(ns, "NavSimFacade", fake)
    for argv, want in ((["--scan"], True), ([], False)):
        with pytest.raises(Stop):
            ns.main(argv)
        assert made["scan"] is want
