# Copyright 2026 RoboAgentLab contributors
# SPDX-License-Identifier: Apache-2.0
"""A planar range scan read from the depth camera (``obs/lidar``, recorded as ``obs/lidar:depth_scan``): the ranges
a range sensor level with the floor would return, taken from the depth frame each episode already renders.

It covers the camera's horizontal field of view only, about 75 degrees for RoboTHOR's LoCoBot and about 106 for
iTHOR's agent at 400x300: a field-of-view scan, not a 360-degree lidar. Nothing beside or behind the camera is in it.

The method is depthimage-to-laserscan's. The frame's pixels are back-projected into the episode's frame (mapping.py's
``points``, as the floor map reads them), the points between 0.15 and 1.5 m above the floor are kept (the map's
obstacle band), and each beam's range is the horizontal distance from the camera to the nearest of them whose bearing
falls in the beam's angular bin; a beam with none within ``max_range`` has no return (None). Bearings and distances
are taken in the floor's plane, so a camera tilted up or down gives the ranges a level one gives, wherever it still
sees the band. Angles are degrees right of the camera's heading. The LoCoBot's camera tilted down sees the robot's own
base; its points are left out (``body``), since no obstacle can be inside the base.

The way ahead is read from the corridor a move sweeps, HALF_WIDTH to either side of the heading: ``ahead_m`` is how
far ahead, along the heading, the nearest point in it is, of the points the beams are read from (in the band, not the
robot's own, in the field of view and within ``max_range``), and one within STOP_M there (one 0.25 m move plus the
body in front of the camera) blocks the move. It is read from the points themselves, not from the beams, so every beam
count gives the same ``ahead_m`` and status. A point beside the corridor is in no move's way, however near. The field
of view takes in the corridor's whole width only from HALF_WIDTH / tan(fov / 2) ahead (about 0.26 m on the LoCoBot,
0.15 m on iTHOR's agent): nearer than that its sides are out of view.

``blind_m`` is how far ahead, along the heading, no height of the band is in the camera's view, from its pitch, its
height and its vertical field of view: 0 when the camera sits within the band and sees the horizon, None when no
band height is in view within ``max_range``. Within ``blind_m`` no return says nothing, so the summary's status is
``unknown`` while ``blind_m`` is None or beyond STOP_M. ``low_m`` is the lowest height above the floor the camera
sees STOP_M ahead along the heading, from the same three: an obstacle lower than that within STOP_M ahead is not in
the scan, as with any scan read from a depth camera, and tilting the camera down lowers it.

Ray casting over the floor map is left out: the map holds only what the camera has seen, so a ray through a cell it
has not seen has no answer.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from pi_embodied_services.robots.nav_sim.mapping import BAND, in_band, points

#: How far a beam reaches, in metres (the floor map reads depth as far).
MAX_RANGE = 5.0
#: The most beams one scan has.
MAX_BEAMS = 360
#: The summary's sectors, left to right (fewer when the scan has fewer beams).
SECTORS = 5
#: Half the robot's width, in metres: how far to either side of the heading a point is in the way of a move. Of the
#: half-widths tried on AI2-THOR's blocked moves (0.1 to 0.35 m, over one-degree beams), 0.2 m told them best for both
#: agents.
HALF_WIDTH = 0.2
#: How far ahead in the corridor, in metres, a point blocks the next move (one 0.25 m move plus the body in front of
#: the camera) and makes the way slow.
STOP_M, SLOW_M = 0.35, 0.5
#: The LoCoBot's own base as its camera sees it tilted 60 degrees down: points within SELF_RADIUS metres of the
#: camera, horizontally, and at most SELF_TOP metres above the floor. In open spots all that camera saw in the band
#: within 0.5 m was within 0.25 m of it, 0.154 to 0.287 m above the floor: the base.
SELF_RADIUS, SELF_TOP = 0.25, 0.3
#: ``planar_scan``'s ``body`` for the LoCoBot: (radius, top).
LOCOBOT_BODY = (SELF_RADIUS, SELF_TOP)


def whole(value: Any, name: str, most: int) -> int:
    """``value`` as a whole number from 1 to ``most``."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or not 1 <= int(value) <= most
    ):
        raise ValueError(f"{name} is a whole number from 1 to {most}, not {value!r}")
    return int(value)


@dataclass(frozen=True)
class Scan:
    """One planar scan; see the module doc. ``angles_deg[i]`` is the middle of beam ``i``'s bin, in degrees right of
    the camera's heading, and ``ranges_m[i]`` its range in metres (None: no return). ``ahead_m`` is the way ahead,
    read from the points (None: none in the corridor), ``blind_m`` the distance ahead within which no band height is
    in view (None: none within ``max_range_m``), ``low_m`` the lowest height above the floor in view STOP_M ahead
    (None: no band height there), ``body`` the robot's own body left out, ``(radius, top)`` in metres (None: nothing
    was). ``view`` is the typed result ``env.scan`` returns."""

    angles_deg: tuple[float, ...]
    ranges_m: tuple[float | None, ...]
    fov_deg: float
    max_range_m: float
    band_m: tuple[float, float]
    ahead_m: float | None
    blind_m: float | None
    low_m: float | None
    body: tuple[float, float] | None = None
    source: str = "depth"

    def view(self, step: int, sectors: int | None = None) -> dict:
        """The scan as ``env.scan`` returns it: the beams, how they were read (``body``: ``{"radius_m", "top_m"}`` of
        the robot's own body left out, None when nothing was), the episode's ``step`` and the summary over
        ``sectors`` (by default SECTORS, or every beam when there are fewer)."""
        return {
            "angles_deg": list(self.angles_deg),
            "ranges_m": list(self.ranges_m),
            "fov_deg": self.fov_deg,
            "max_range_m": self.max_range_m,
            "band_m": list(self.band_m),
            # What was left out as the robot's own is part of how the ranges were read: with it a reader of the
            # record can tell whether the filter applied, and with what size.
            "body": None
            if self.body is None
            else {"radius_m": self.body[0], "top_m": self.body[1]},
            "source": self.source,
            "step": int(step),
            **summarize(self, sectors),
        }


def planar_scan(
    depth: np.ndarray,
    K: np.ndarray,
    cam2world: np.ndarray,
    floor_z: float,
    band: Sequence[float] = BAND,
    max_range: float = MAX_RANGE,
    beams: int | None = None,
    body: Sequence[float] | None = None,
) -> Scan:
    """The scan of one depth frame (metres along the view axis, ``[H, W]``) taken with the intrinsics ``K`` (3x3)
    from ``cam2world`` (4x4, OpenCV camera to the episode's frame), the floor at the height ``floor_z``. ``beams``
    equal bins span the field of view, by default one per degree; at most one per pixel at the frame's centre, since
    a finer bin could fall between two pixel columns of a level camera and read as no return. ``body``, ``(radius,
    top)`` in metres, is the robot's own body as its camera sees it: the points within ``radius`` of the camera,
    horizontally, and at most ``top`` above the floor are left out (LOCOBOT_BODY for the LoCoBot; None for an agent
    whose camera never sees itself). The way ahead is read from the same points the beams are, whatever ``beams``."""
    lo, hi = (float(b) for b in band)
    if not 0 <= lo < hi:
        raise ValueError(
            f"band is (low, high) in metres above the floor, 0 <= low < high, not {tuple(band)!r}"
        )
    if body is not None:
        radius, top = (float(b) for b in body)
        if not (0 < radius < math.inf and 0 < top < math.inf):
            raise ValueError(
                f"body is (radius, top) in metres, both positive, not {tuple(body)!r}"
            )
    if isinstance(max_range, bool) or not (
        isinstance(max_range, (int, float, np.integer, np.floating))
        and 0 < max_range < math.inf
    ):
        raise ValueError(f"max_range is a positive number of metres, not {max_range!r}")
    world, height = points(depth, K, cam2world, floor_z=floor_z)
    k = np.asarray(K, np.float64)
    t = np.asarray(cam2world, np.float64)
    fx, cx = float(k[0, 0]), float(k[0, 2])
    left = math.degrees(math.atan2(-cx, fx))
    right = math.degrees(math.atan2(np.shape(depth)[1] - cx, fx))
    fov = right - left
    most = max(1, min(MAX_BEAMS, int(math.radians(fov) * fx)))
    n = max(1, min(round(fov), most)) if beams is None else whole(beams, "beams", most)
    # The image's x axis stays level when the camera tilts (AI2-THOR's camera pitches, never rolls), so it points
    # right of the heading whatever the tilt, straight down included.
    side = t[:2, 0]
    norm = math.hypot(side[0], side[1])
    if norm < 1e-9:
        raise ValueError(
            "the camera is rolled onto its side: its image has no level axis"
        )
    rx, ry = side / norm
    keep = in_band(height, (lo, hi))
    dx, dy = world[0, keep] - t[0, 3], world[1, keep] - t[1, 3]
    dist = np.hypot(dx, dy)
    if body is not None:
        # What the camera sees inside the robot's own body is the robot: no obstacle can be there.
        other = (dist > radius) | (height[keep] > top)
        dx, dy, dist = dx[other], dy[other], dist[other]
    # Each point's offset right of the heading and its distance along it are taken in the floor's plane, so that the
    # bearings and the corridor of a tilted camera are those of a level one.
    aside, along = dx * rx + dy * ry, dy * rx - dx * ry
    bearing = np.degrees(np.arctan2(aside, along))
    inside = (bearing >= left) & (bearing <= right) & (dist <= max_range)
    w = fov / n
    beam = np.minimum(((bearing[inside] - left) / w).astype(np.int64), n - 1)
    nearest = np.full(n, np.inf)
    np.minimum.at(nearest, beam, dist[inside])
    # The nearest return anywhere told AI2-THOR's blocked moves poorly, the beam straight ahead worse: what is beside
    # the corridor is in no move's way, however near, and what is in it is as far as its distance along the heading.
    # The corridor takes the points, not the beams: a beam's middle angle sits up to half a beam aside of the point
    # that gave its range, so a coarser scan would move a return into the corridor or out of it.
    lane = inside & (np.abs(aside) <= HALF_WIDTH) & (along > 0)
    # The heading's vertical plane holds the image's centre column (the camera never rolls): its rows look from
    # atan(cy / fy) above the view axis to atan((H - cy) / fy) below it.
    fy, cy = float(k[1, 1]), float(k[1, 2])
    pitch = math.atan2(t[2, 2], t[1, 2] * rx - t[0, 2] * ry)
    above, below = math.atan2(cy, fy), math.atan2(np.shape(depth)[0] - cy, fy)
    over_floor = float(t[2, 3]) - float(floor_z)
    return Scan(
        angles_deg=tuple(left + (i + 0.5) * w for i in range(n)),
        ranges_m=tuple(float(r) if np.isfinite(r) else None for r in nearest),
        fov_deg=fov,
        max_range_m=float(max_range),
        band_m=(lo, hi),
        ahead_m=float(along[lane].min()) if lane.any() else None,
        blind_m=blind_distance(
            pitch, above, below, over_floor, (lo, hi), float(max_range)
        ),
        low_m=lowest_height(pitch, above, below, over_floor, (lo, hi), STOP_M),
        body=None if body is None else (radius, top),
    )


def blind_distance(
    pitch: float,
    above: float,
    below: float,
    height: float,
    band: Sequence[float],
    max_range: float,
) -> float | None:
    """How far ahead, in metres along the floor, no height of ``band`` (metres above the floor) is in the view of a
    camera ``height`` metres above the floor whose view axis points ``pitch`` radians above level and whose view
    reaches ``above`` radians over that axis and ``below`` under it; None when no band height is in view within
    ``max_range``. Only what lies ahead counts."""
    lo, hi = band
    top, bottom = pitch + above, pitch - below
    if top <= -math.pi / 2 or bottom >= math.pi / 2:
        return None
    # At the distance x > 0 a band height is in view when the band's bottom is not above the view's top ray,
    # sin(top) x >= cos(top) (lo - height), and its top not below the bottom ray,
    # -sin(bottom) x >= -cos(bottom) (hi - height): each a bound on x of the form a x >= c. A view that reaches
    # straight up or straight down has no such ray ahead: that side bounds nothing.
    bounds = []
    if top < math.pi / 2:
        bounds.append((math.sin(top), math.cos(top) * (lo - height)))
    if bottom > -math.pi / 2:
        bounds.append((-math.sin(bottom), -math.cos(bottom) * (hi - height)))
    near, far = 0.0, max_range
    for a, c in bounds:
        if a > 0:
            near = max(near, c / a)
        elif a < 0:
            far = min(far, c / a)
        elif c > 0:
            return None
    return near if near <= far and far > 0 else None


def lowest_height(
    pitch: float,
    above: float,
    below: float,
    height: float,
    band: Sequence[float],
    at: float,
) -> float | None:
    """The lowest height above the floor, in metres, in the view ``at`` metres ahead along the heading of the camera
    blind_distance takes (``height`` metres above the floor, its view axis ``pitch`` radians above level, its view
    reaching ``above`` radians over that axis and ``below`` under it): ``height - at tan(d)`` for its lowest ray ``d``
    radians below level; 0 when that ray meets the floor before ``at`` or points straight down or past it; None when
    no height of ``band`` is in view there."""
    lo, hi = band
    top, bottom = pitch + above, pitch - below
    if top <= -math.pi / 2 or bottom >= math.pi / 2:
        return None
    # A ray ``e`` radians above level is ``height + at tan(e)`` above the floor ``at`` ahead, so a view whose rays go
    # down to straight down sees every height there down to the floor. Past straight down a ray looks back, where
    # tan(e) turns positive: it says nothing of what is ahead.
    low = 0.0 if bottom <= -math.pi / 2 else max(0.0, height + at * math.tan(bottom))
    high = math.inf if top >= math.pi / 2 else height + at * math.tan(top)
    return low if low <= hi and high >= lo else None


def summarize(
    scan: Scan,
    sectors: int | None = None,
    slow_m: float = SLOW_M,
    stop_m: float = STOP_M,
) -> dict:
    """The scan in a few numbers: ``sectors``, the field of view in that many equal sectors from left to right (by
    default SECTORS, or one a beam when the scan has fewer), each ``{"from_deg", "to_deg", "min_m"}`` with the
    nearest return of the beams whose middle is in it (None when none returns); ``nearest``, ``{"range_m",
    "angle_deg"}`` of the nearest return of all (None when no beam returns); ``ahead_m``, ``blind_m`` and ``low_m``,
    the scan's (``ahead_m`` the way ahead, read from the points in the corridor a move sweeps rather than from the
    beams, so every beam count gives the same; ``low_m`` STOP_M ahead, whatever ``stop_m``); and ``status``, read
    from ``ahead_m`` and ``blind_m`` and so the same for every beam count: ``unknown`` when ``blind_m`` is None or
    beyond ``stop_m`` (no return then says nothing of the next move), else ``blocked`` when ``ahead_m`` is within
    ``stop_m``, ``slow`` when it is within ``slow_m``, ``clear`` otherwise, nothing in the corridor included.
    ``clear`` says nothing of what the camera cannot see: what is lower than ``low_m``, or the corridor's sides near
    the camera."""
    n = len(scan.ranges_m)
    # An explicit split finer than the beams is refused; the default only shrinks to the beams there are.
    parts = min(SECTORS, n) if sectors is None else whole(sectors, "sectors", n)
    if not 0 < stop_m <= slow_m:
        raise ValueError(
            f"stop_m and slow_m are metres, 0 < stop_m <= slow_m, not {stop_m!r} and {slow_m!r}"
        )
    w = scan.fov_deg / n
    left = scan.angles_deg[0] - w / 2
    span = scan.fov_deg / parts
    returns = [
        (r, a)
        for a, r in zip(scan.angles_deg, scan.ranges_m, strict=True)
        if r is not None
    ]
    mins: list[float | None] = [None] * parts
    for r, a in returns:
        j = min(int((a - left) / span), parts - 1)
        mins[j] = r if mins[j] is None else min(mins[j], r)
    # The way ahead is the scan's, from its points: the beams would make it, and the status, follow their count.
    ahead = scan.ahead_m
    near = min(returns, key=lambda ra: (ra[0], abs(ra[1]), ra[1]), default=None)
    if scan.blind_m is None or scan.blind_m > stop_m:
        status = "unknown"
    elif ahead is None or ahead > slow_m:
        status = "clear"
    else:
        status = "blocked" if ahead <= stop_m else "slow"
    return {
        "sectors": [
            {"from_deg": left + j * span, "to_deg": left + (j + 1) * span, "min_m": m}
            for j, m in enumerate(mins)
        ],
        "nearest": None if near is None else {"range_m": near[0], "angle_deg": near[1]},
        "ahead_m": ahead,
        "blind_m": scan.blind_m,
        "low_m": scan.low_m,
        "status": status,
    }
