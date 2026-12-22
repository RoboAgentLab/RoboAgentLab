"""``obs/voxel_map`` (utils/voxel_map.py): the grid, what goes into it, and the path."""

import math

import numpy as np
import pytest

from pi_embodied_services.utils import voxel_map as vm_mod
from pi_embodied_services.utils.voxel_map import ValueMap, value_map

LO, HI = [0.0, 0.0, 0.0], [1.0, 1.0, 0.2]


def length(path):
    return sum(math.dist(a, b) for a, b in zip(path, path[1:]))


def wall(x=0.5, y0=0.0, y1=0.8, z1=0.2, step=0.01):
    """Points of a wall across x, open beyond y1."""
    ys, zs = np.arange(y0, y1, step), np.arange(0.0, z1, step)
    return np.array([[x, y, z] for y in ys for z in zs])


def test_cells_and_metres_agree():
    m = value_map(LO, HI, cell=0.1)
    assert m.shape == (10, 10, 2)
    assert m.index([0.05, 0.95, 0.19]) == (0, 9, 1)
    assert m.center((0, 9, 1)) == pytest.approx([0.05, 0.95, 0.15])
    # The upper faces belong to the last cells, and a point outside gives the nearest cell.
    assert m.index([1.0, 1.0, 0.2]) == (9, 9, 1)
    # A point on the face between two cells is the upper cell's, whatever its division rounds to.
    assert value_map(LO, HI, cell=0.05).index([0.3, 0.15, 0.1]) == (6, 3, 2)
    assert m.index([-3.0, 0.5, 9.0]) == (0, 5, 1)
    assert m.inside([1.0, 0.0, 0.2]) and not m.inside([1.0001, 0.0, 0.2])
    # A box that is no whole number of cells gets a last cell that reaches past it.
    assert value_map([0, 0, 0], [0.25, 0.1, 0.1], cell=0.1).shape == (3, 1, 1)
    assert value_map([0, 0, 0], [0.3, 0.1, 0.1], cell=0.1).shape == (3, 1, 1)
    assert m.summary() == {
        "lo": LO,
        "hi": HI,
        "cell": 0.1,
        "shape": [10, 10, 2],
        "targets": 0,
        "blocked": 0,
        "costly": 0,
    }


@pytest.mark.parametrize(
    "args, why",
    [
        (([0, 0], HI), "lo must be"),
        ((LO, [1, 1, float("nan")]), r"hi must be \[x, y, z\] in metres, finite"),
        ((LO, [1.0, 0.0, 0.2]), "hi must be above lo on every axis"),
        ((LO, HI, 0), "cell must be a positive number"),
        ((LO, HI, True), "cell must be a positive number"),
        ((LO, HI, float("inf")), "cell must be a positive number"),
        ((LO, [10, 10, 10], 0.01), "is over 262144: use a larger cell"),
    ],
)
def test_a_grid_that_cannot_be_is_refused(args, why):
    with pytest.raises(ValueError, match=why):
        value_map(*args)


def test_the_largest_grid_is_the_limit_itself():
    assert vm_mod.MAX_CELLS == 64**3
    assert ValueMap([0, 0, 0], [0.64, 0.64, 0.64], 0.01).shape == (64, 64, 64)
    with pytest.raises(ValueError, match="65x64x64 cells is over"):
        ValueMap([0, 0, 0], [0.65, 0.64, 0.64], 0.01)
    # One cell over, whatever the shape.
    with pytest.raises(ValueError, match="65x37x109 cells is over 262144"):
        ValueMap([0, 0, 0], [0.65, 0.37, 1.09], 0.01)


def test_a_free_path_is_the_straight_one():
    m = value_map(LO, HI, cell=0.05).attract([0.925, 0.525, 0.125])
    path = m.plan([0.075, 0.525, 0.125])
    assert path[0] == [0.075, 0.525, 0.125]
    assert path[-1] == pytest.approx([0.925, 0.525, 0.125])
    # Corners only: one straight run is its two ends.
    assert len(path) == 2
    assert m.last_cost == pytest.approx(0.85)
    # A start in the target's cell is a path of the start alone.
    assert m.plan([0.93, 0.53, 0.13]) == [[0.93, 0.53, 0.13]]


def test_a_path_goes_round_what_is_avoided_and_never_enters_a_blocked_cell():
    m = value_map(LO, HI, cell=0.05).attract([0.9, 0.3, 0.1])
    start = [0.1, 0.3, 0.1]
    free = length(m.plan(start))
    m.avoid(wall(), radius=0.1)
    path = m.plan(start)
    assert length(path) > free + 0.5
    # It passes the wall's plane beyond the wall's end, outside the blocked cells.
    assert max(p[1] for p in path) > 0.8
    dense = [
        np.array(a) + (np.array(b) - np.array(a)) * t
        for a, b in zip(path, path[1:])
        for t in np.linspace(0, 1, 50)
    ]
    assert not any(m.blocked[m.index(p)] for p in dense)
    # The cost keeps it away from the wall where there is room: more weight, a wider berth.
    far = value_map(LO, HI, cell=0.05).attract([0.9, 0.3, 0.1])
    far.avoid(wall(y1=0.5), radius=0.2, weight=100.0)
    near = value_map(LO, HI, cell=0.05).attract([0.9, 0.3, 0.1])
    near.avoid(wall(y1=0.5), radius=0.2, weight=0.01)
    assert max(p[1] for p in far.plan(start)) > max(p[1] for p in near.plan(start))


def test_no_path_is_an_error_that_says_why():
    m = value_map(LO, HI, cell=0.05)
    with pytest.raises(ValueError, match="the map has no target: call attract first"):
        m.plan([0.1, 0.1, 0.1])
    m.attract([0.9, 0.3, 0.1])
    with pytest.raises(
        ValueError, match=r"the start \[2.0, 0.1, 0.1\] is outside the box"
    ):
        m.plan([2.0, 0.1, 0.1])
    with pytest.raises(ValueError, match="start must be"):
        m.plan([0.1, 0.1])
    m.avoid(wall(y1=1.0), radius=0.06)
    with pytest.raises(
        ValueError, match="no path from the start to a target: the way is blocked"
    ):
        m.plan([0.1, 0.3, 0.1])
    with pytest.raises(ValueError, match="the start is in a blocked cell"):
        m.plan([0.5, 0.3, 0.1])
    shut = value_map(LO, HI, cell=0.05).attract([0.5, 0.3, 0.1]).avoid([0.5, 0.3, 0.1])
    with pytest.raises(ValueError, match="every target cell is blocked"):
        shut.plan([0.1, 0.3, 0.1])
    # A way that exists but costs more than allowed is no way.
    open_ = (
        value_map(LO, HI, cell=0.05).attract([0.9, 0.3, 0.1]).avoid(wall(), radius=0.06)
    )
    assert open_.plan([0.1, 0.3, 0.1], max_cost=100.0)
    with pytest.raises(
        ValueError, match="no path from the start to a target under max_cost 1"
    ):
        open_.plan([0.1, 0.3, 0.1], max_cost=1.0)


def test_a_target_is_a_cell_or_a_ball_and_never_outside_the_box():
    m = value_map(LO, HI, cell=0.05)
    with pytest.raises(
        ValueError, match=r"the target \[1.5, 0.3, 0.1\] is outside the box"
    ):
        m.attract([1.5, 0.3, 0.1])
    assert not m.target.any()
    m.attract([0.525, 0.525, 0.125])
    assert m.summary()["targets"] == 1
    m.attract([0.525, 0.525, 0.125], radius=0.06)
    # The centre's cell and its six face neighbours (0.05 away); the edge ones are 0.0707 away.
    assert m.summary()["targets"] == 7
    # The nearest target ends the path.
    m.attract([0.925, 0.525, 0.125])
    assert m.plan([0.875, 0.525, 0.125])[-1] == pytest.approx([0.925, 0.525, 0.125])


def test_avoid_blocks_the_cells_of_its_points_and_costs_less_with_distance():
    m = value_map(LO, HI, cell=0.05)
    m.avoid([[0.51, 0.51, 0.11]], radius=0.2, weight=4.0)
    at = m.index([0.51, 0.51, 0.11])
    # An off-centre point still blocks its own cell.
    assert m.blocked[at] and m.summary()["blocked"] == 1
    c = m.cost
    assert c[at] == c.max() and 3.4 < c[at] <= 4.0
    assert c[at] > c[at[0] + 1, at[1], at[2]] > c[at[0] + 2, at[1], at[2]] > 0
    assert c[at[0] + 5, at[1], at[2]] == 0
    # A second call never lowers what the first one set, and hard widens the blocked part.
    before = c.copy()
    m.avoid([[0.51, 0.51, 0.11]], radius=0.1, weight=1.0, hard=0.08)
    assert np.all(m.cost >= before) and m.summary()["blocked"] > 1
    # Points without a place (a depth image's invalid pixels) and points far outside change nothing.
    n = value_map(LO, HI, cell=0.05)
    n.avoid([[np.nan, 0.5, 0.1], [np.inf, 0.5, 0.1], [50.0, 50.0, 50.0]]).avoid([])
    assert n.summary()["blocked"] == 0 and n.summary()["costly"] == 0
    # A point just outside still costs the cells inside its radius, and blocks none.
    n.avoid([[-0.02, 0.5, 0.1]], radius=0.1)
    assert n.summary()["costly"] > 0 and n.summary()["blocked"] == 0
    # An image of points [H, W, 3] is taken as its points.
    img = np.full((4, 5, 3), np.nan)
    img[1, 2] = [0.3, 0.3, 0.1]
    assert value_map(LO, HI, cell=0.05).avoid(img).summary()["blocked"] == 1


@pytest.mark.parametrize(
    "kw, why",
    [
        ({"radius": 0}, "radius must be a positive number"),
        ({"weight": -1}, "weight must be a positive number"),
        ({"hard": 0.5, "radius": 0.1}, "hard .* cannot be larger"),
        ({"radius": "wide"}, "radius must be a positive number"),
    ],
)
def test_avoid_refuses_what_is_no_distance(kw, why):
    with pytest.raises(ValueError, match=why):
        value_map(LO, HI).avoid([[0.5, 0.5, 0.1]], **kw)
    with pytest.raises(ValueError, match="points must be points"):
        value_map(LO, HI).avoid([[0.5, 0.5]])


def test_a_dense_cloud_costs_no_more_than_its_cells():
    """A depth image gives hundreds of thousands of points; the map thins them to one per cell."""
    rng = np.random.default_rng(0)
    cloud = rng.uniform([0.4, 0.0, 0.0], [0.6, 1.0, 0.2], size=(200_000, 3))
    m = value_map(LO, HI, cell=0.02).avoid(cloud, radius=0.05)
    assert m.summary()["blocked"] >= 10 * 50 * 10 * 0.99
