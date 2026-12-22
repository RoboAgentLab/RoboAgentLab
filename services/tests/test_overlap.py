"""The depth of two primitive shapes in each other and the sweep of a joint (``scenes/overlap.py``): numpy only.

The ground truth here shares nothing with the module: its own reach of each kind of shape along a
direction, tried along many directions and polished around the best ones, and its own test of a point
against a shape. Any direction gives at least the true depth, so the search is never under it, and it
is at most :data:`MISSED` over it at the sizes used. A point that is ``m`` inside one shape and ``n``
inside the other proves a depth of ``m + n``.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from pi_embodied_services.scenes import overlap
from pi_embodied_services.scenes.overlap import CHORD, KINDS, Motion, Shapes, depths

SOLID = ("sphere", "capsule", "box", "cylinder")
PAIRS = [(a, b) for i, a in enumerate(SOLID) for b in SOLID[i:]]
#: Metres the search over directions may be over the true depth.
MISSED = 1e-3
#: Directions spread evenly over the sphere.
_K = np.arange(6000) + 0.5
_UP, _TURN = 1 - 2 * _K / 6000, np.pi * (1 + math.sqrt(5)) * _K
DIRECTIONS = np.stack([np.cos(_TURN) * np.sqrt(1 - _UP**2), np.sin(_TURN) * np.sqrt(1 - _UP**2), _UP], 1)  # fmt: skip


def rotation(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])  # fmt: skip


def shape(kind: str, size, pos=(0, 0, 0), quat=(1, 0, 0, 0)):
    """One shape: MuJoCo's sizes, half lengths."""
    return kind, np.array([*size, 0, 0][:3], float), np.array(pos, float), rotation(quat)  # fmt: skip


def shapes(items) -> Shapes:
    kinds, size, pos, mat = zip(*items)
    return Shapes(np.array([KINDS[k] for k in kinds]), np.array(size), np.array(pos), np.array(mat))  # fmt: skip


def depth(a, b) -> float:
    one = float(depths(shapes([a]), shapes([b]))[0][0])
    assert one == pytest.approx(float(depths(shapes([b]), shapes([a]))[0][0]), abs=2 * CHORD)  # fmt: skip
    return one


def reach(a, d: np.ndarray) -> np.ndarray:
    kind, size, _, mat = a
    x, y, z = np.abs(d @ mat).T
    if kind == "box":
        return x * size[0] + y * size[1] + z * size[2]
    if kind == "sphere":
        return np.full(len(d), size[0])
    return z * size[1] + size[0] * (1.0 if kind == "capsule" else np.hypot(x, y))


def searched(a, b) -> float:
    """The least overlap over many directions: at least the true depth, and at most MISSED over it."""
    c = b[2] - a[2]
    over = lambda d: reach(a, d) + reach(b, d) - np.abs(d @ c)  # noqa: E731
    value = over(DIRECTIONS)
    seeds = DIRECTIONS[np.argsort(value)[:12]]
    best, width = value.min(), 0.05
    while width > 1e-6:
        d = (seeds[:, None] + width * DIRECTIONS[None, ::60]).reshape(-1, 3)
        d /= np.linalg.norm(d, axis=1)[:, None]
        value = over(d)
        if value.min() < best - 1e-9:
            best = value.min()
            seeds = d[np.argsort(value)[:12]]
        else:
            width /= 2
    return float(best)


def inside(a, points: np.ndarray) -> np.ndarray:
    """How far each point is inside the shape: the radius of a ball around it that the shape holds."""
    kind, size, pos, mat = a
    p = (points - pos) @ mat
    if kind == "box":
        return (size - np.abs(p)).min(axis=1)
    if kind == "sphere":
        return size[0] - np.linalg.norm(p, axis=1)
    side, up = np.hypot(p[:, 0], p[:, 1]), np.abs(p[:, 2])
    if kind == "cylinder":
        return np.minimum(size[0] - side, size[1] - up)
    return size[0] - np.hypot(side, np.maximum(up - size[1], 0))


def proven(a, b, rng) -> float:
    """A depth the pair has at least, from points inside both; minus infinity when none was found."""
    local = rng.uniform(-1, 1, (4000, 3)) * (a[1] if a[0] == "box" else [a[1][0], a[1][0], a[1][0] + a[1][1]])  # fmt: skip
    points = np.concatenate([local @ a[3].T + a[2], [a[2], b[2], (a[2] + b[2]) / 2]])
    m, n = inside(a, points), inside(b, points)
    both = (m > 0) & (n > 0)
    return float((m + n)[both].max()) if both.any() else -math.inf


def sample(kind: str, rng, pos) -> tuple:
    """A shape with dimensions of 2 mm to 0.3 m, thin plates and long rods among them."""
    return shape(kind, 10 ** rng.uniform(-3, -0.8, 3), pos, rng.normal(size=4))


def cases(first: str, second: str, rng):
    """Pairs of the two kinds: strewn about, concentric, concentric and parallel, piercing, about to touch, contained."""
    for _ in range(12):
        yield sample(first, rng, rng.uniform(-0.06, 0.06, 3)), sample(second, rng, rng.uniform(-0.06, 0.06, 3))  # fmt: skip
    for _ in range(4):
        yield sample(first, rng, (0, 0, 0)), sample(second, rng, (0, 0, 0))
        turn = rng.normal(size=4)
        yield (first, 10 ** rng.uniform(-3, -0.8, 3), np.zeros(3), rotation(turn)), (
            second, 10 ** rng.uniform(-3, -0.8, 3), np.zeros(3), rotation(turn))  # fmt: skip
        # A plate or a disc and a rod through it, and a small shape in a large one.
        yield shape(first, (0.1, 0.005, 0.1), rng.uniform(-0.03, 0.03, 3)), shape(second, (0.006, 0.15, 0.006), rng.uniform(-0.03, 0.03, 3), rng.normal(size=4))  # fmt: skip
        yield shape(first, (0.12, 0.1, 0.11), (0, 0, 0), rng.normal(size=4)), shape(second, (0.01, 0.02, 0.01), rng.uniform(-0.05, 0.05, 3), rng.normal(size=4))  # fmt: skip
        # Moved along a line until they are 2 mm in each other, and until they are 2 mm apart.
        a, b = sample(first, rng, (0, 0, 0)), sample(second, rng, (0, 0, 0))
        way = rng.normal(size=3)
        way /= np.linalg.norm(way)
        for wanted in (0.002, -0.002):
            low, high = 0.0, 1.0
            for _ in range(12):
                mid = (low + high) / 2
                deeper = searched(a, (b[0], b[1], mid * way, b[3])) > wanted
                low, high = (mid, high) if deeper else (low, mid)
            yield a, (b[0], b[1], high * way, b[3])


@pytest.mark.parametrize("first, second", PAIRS)
def test_the_depth_is_the_one_an_independent_search_finds(first, second):
    rng = np.random.default_rng(PAIRS.index((first, second)))
    pairs = list(cases(first, second, rng))
    many, _ = depths(shapes([a for a, _ in pairs]), shapes([b for _, b in pairs]))
    allowed = CHORD * (first, second).count("cylinder") + 1e-6
    deep = 0
    for k, (a, b) in enumerate(pairs):
        got, truth = float(many[k]), searched(a, b)
        # Never under what a point in both proves: an overlap cannot be missed.
        assert got >= proven(a, b, rng) - 1e-9, k
        if truth > 0:
            deep += 1
            assert truth - MISSED <= got <= truth + allowed, k
        else:
            # Apart: said so, and by no more than they are.
            assert truth - MISSED <= got <= allowed, k
        assert got == pytest.approx(depth(a, b), abs=2 * CHORD)
        # When only more than a limit matters a value under it may be rough, but it stays under it, and over the truth.
        rough = float(depths(shapes([a]), shapes([b]), 0.002)[0][0])
        assert (rough > 0.002) == (got > 0.002) or abs(got - 0.002) < 2 * CHORD, k
        assert rough >= got - 2 * CHORD
    assert deep >= len(pairs) / 3


def test_the_depths_with_a_known_answer():
    side = (math.cos(math.pi / 4), 0, math.sin(math.pi / 4), 0)  # z turned to x
    wheel, axle = shape("cylinder", (0.05, 0.015)), shape("cylinder", (0.01, 0.1))
    for a, b, want in [
        # A solid wheel on its axle, and what MuJoCo's collider says nothing of either.
        (wheel, axle, 0.06),
        (shape("box", (0.05, 0.05, 0.015)), axle, 0.06),
        (shape("capsule", (0.05, 0.015)), axle, 0.06),
        (shape("box", (0.15, 0.15, 0.05)), shape("box", (0.005, 0.005, 0.2), (0.0625, -0.0375, -0.0125)), 0.0925),
        (shape("cylinder", (0.05, 0.1)), shape("cylinder", (0.01, 0.3), (0, 0, 0), side), 0.06),
        # Side by side: in each other by 1 mm, touching, 1 mm apart.
        (wheel, shape("cylinder", (0.05, 0.015), (0.099, 0, 0)), 0.001),
        (wheel, shape("cylinder", (0.05, 0.015), (0.1, 0, 0)), 0.0),
        (wheel, shape("cylinder", (0.05, 0.015), (0, 0, 0.031)), -0.001),
        (shape("sphere", (0.01,)), shape("box", (0.05, 0.05, 0.05), (0.059, 0, 0)), 0.001),
        (shape("sphere", (0.01,)), shape("sphere", (0.02,)), 0.03),
        (shape("sphere", (0.01,), (0.02, 0, 0)), wheel, 0.025),
        (shape("capsule", (0.01, 0.1)), shape("capsule", (0.01, 0.1), (0, 0.015, 0), side), 0.005),
        # Crossed axes: nothing but the radii holds them together.
        (shape("capsule", (0.01, 0.1)), shape("capsule", (0.02, 0.1), (0, 0, 0), side), 0.03),
    ]:  # fmt: skip
        assert depth(a, b) == pytest.approx(want, abs=2 * CHORD + 1e-9), (a, b)
    # The ground: how far the lowest point is under it, the pair either way round.
    ground = shape("plane", (1, 1, 0.05), (0, 0, 0.2))
    for b, want in [
        (shape("box", (0.1, 0.1, 0.1), (3, 0, 0.35)), -0.05),
        (shape("box", (0.1, 0.1, 0.1), (3, 0, 0.29)), 0.01),
        (shape("cylinder", (0.05, 0.3), (0, 0, 0.3), side), -0.05),
        (shape("capsule", (0.05, 0.3), (0, 0, 0.3)), 0.25),
        (shape("sphere", (0.05,), (0, 0, -1)), 1.25),
    ]:  # fmt: skip
        assert depth(ground, b) == pytest.approx(want), b


def test_the_error_of_a_cylinder_is_bounded_whatever_its_radius():
    radii = np.array([0.002, 0.05, 0.084, 0.5, 3, 10])
    many = shapes([shape("cylinder", (r, 0.1)) for r in radii])
    sides = overlap._sides(many)
    assert (radii * (1 - np.cos(np.pi / sides)) <= CHORD).all()
    assert list(sides[:3]) == [64, 64, 128]
    # The corner of a box in the side of a large cylinder, between two of its prism's sides.
    turn = math.pi / 7
    for r in (0.5, 10.0):
        quat = (math.cos(turn / 2), 0, 0, math.sin(turn / 2))
        out = r + 0.1 * math.sqrt(2) - 0.002
        turned = math.pi / 4 + turn
        corner = shape("box", (0.1, 0.1, 0.1), (out * math.cos(turned), out * math.sin(turned), 0), quat)  # fmt: skip
        assert 0.002 - 1e-9 <= depth(shape("cylinder", (r, 1.0)), corner) <= 0.002 + CHORD  # fmt: skip


X = np.array([1.0, 0, 0])
Z = np.array([0, 0, 1.0])


def swept(still, moved, levers, motion, span, most=10**9, slack=5e-5):
    return overlap.sweep(shapes(still), shapes(moved), np.array(levers, float), motion, span, 0.001, slack, 33, most)  # fmt: skip


def test_the_pairs_in_each_other_are_those_of_different_groups(monkeypatch):
    # A row of balls of radius 0.1, each 0.15 from the next: it is 0.05 in it, and clear of the one after.
    row = shapes([shape("sphere", [0.1], (0.15 * k, 0, 0)) for k in range(7)])
    a, b, how = overlap.overlapping(row, np.arange(7))
    assert (a.tolist(), b.tolist()) == ([0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6])
    assert how == pytest.approx(np.full(6, 0.05))
    # Those of one group may be in each other: here 0 and 1, 4 and 5, and the two ends.
    group = np.array([3, 3, 0, 1, 2, 2, 3])
    a, b, _ = overlap.overlapping(row, group)
    assert (a.tolist(), b.tolist()) == ([1, 2, 3, 5], [2, 3, 4, 6])
    assert [len(part) for part in overlap.overlapping(row, np.zeros(7))] == [0, 0, 0]
    assert [len(part) for part in overlap.overlapping(row.take([0]), np.zeros(1))] == [0, 0, 0]  # fmt: skip
    # The same however few pairs are measured at once.
    rng = np.random.default_rng(3)
    heap = shapes([
        shape(SOLID[k % 4], rng.uniform(0.02, 0.1, 3), rng.uniform(-0.15, 0.15, 3), rng.normal(size=4))
        for k in range(24)
    ])  # fmt: skip
    whole = overlap.overlapping(heap, np.arange(24) // 2)
    first, second = np.triu_indices(24, 1)
    alone = np.array([depths(heap.take([i]), heap.take([j]))[0][0] for i, j in zip(first, second)])  # fmt: skip
    into = (alone > 0) & (first // 2 != second // 2)
    assert 20 < into.sum() < 250
    for given, wanted in zip(whole, (first[into], second[into], alone[into])):
        assert given == pytest.approx(wanted)
    monkeypatch.setattr(overlap, "_POSES", 7)
    for given, wanted in zip(overlap.overlapping(heap, np.arange(24) // 2), whole):
        assert given == pytest.approx(wanted)


def test_no_panel_is_thin_enough_to_pass_between_two_poses_of_a_sweep():
    slide = Motion(False, X, np.zeros(3))
    # The thinnest a geom may be: 2 mm.
    panel = shape("box", (0.001, 0.05, 0.05))
    for at in np.linspace(0.011, 0.289, 23):
        got = swept([shape("box", (0.001, 0.05, 0.05), (at, 0, 0))], [panel], [1.0], slide, (0.0, 0.3, 0.0))  # fmt: skip
        assert got.pair == (0, 0) and abs(got.at - at) < 0.001, at
        assert 0.001 < got.depth <= 0.002 + 1e-9
        # The panels' centres are where the search looks, not at a grid of poses that fine.
        assert got.poses < 120
    # On a hinge the outer end of a bar goes farthest: a post out there is met too.
    bar = shape("box", (0.5, 0.01, 0.01), (0.5, 0, 0))
    turn = Motion(True, Z, np.zeros(3))
    for angle in np.linspace(0.3, 2.9, 11):
        post = shape("cylinder", (0.0015, 0.1), (0.97 * math.cos(angle), 0.97 * math.sin(angle), 0))  # fmt: skip
        got = swept([post], [bar], [1.01], turn, (0.0, 3.0, 0.0))
        assert got.pair == (0, 0) and abs(got.at - angle) < 0.02, angle
    # Three metres out it goes three times as far per radian as one metre out.
    long = shape("box", (1.5, 0.01, 0.01), (1.5, 0, 0))
    for angle in np.linspace(0.3, 2.9, 23):
        post = shape("cylinder", (0.0015, 0.1), (2.97 * math.cos(angle), 2.97 * math.sin(angle), 0))  # fmt: skip
        got = swept([post], [long], [3.01], turn, (0.0, 3.0, 0.0))
        assert got.pair == (0, 0) and abs(got.at - angle) < 0.01, angle
    # The pair and the pose are the deepest of those looked at; the joint need not start at the rest.
    got = swept([shape("box", (0.01, 0.01, 0.01), (9, 0, 0)), shape("box", (0.05, 0.05, 0.05), (0.2, 0, 0))],
                [shape("sphere", (0.001,), (0, 3, 0)), shape("box", (0.01, 0.01, 0.01), (0.1, 0, 0))], [1, 1], slide, (-0.1, 0.2, 0.1))  # fmt: skip
    # The moved part is given at 0.1 with the joint at 0.1: it is at the block's centre at 0.2.
    assert got.pair == (1, 1) and got.at == pytest.approx(0.2)
    assert got.depth == pytest.approx(0.06)


def test_a_sweep_that_cannot_tell_says_so_and_a_clear_one_is_clear():
    slide = Motion(False, X, np.zeros(3))
    floor = shape("box", (1.0, 0.1, 0.01))
    near = lambda gap: shape("box", (0.05, 0.05, 0.01), (0, 0, 0.02 + gap))  # noqa: E731
    span = (-0.8, 0.8, 0.0)
    # 1 mm above the floor all the way: clear, from few poses.
    got = swept([floor], [near(0.001)], [1.0], slide, span)
    assert (got.depth, got.pair, got.unsure) == (0.0, None, None) and got.poses < 600
    # In it by a hair less than is allowed, all the way: that takes very many poses, or is not told.
    got = swept([floor], [near(-0.00099)], [1.0], slide, span)
    assert got.depth == pytest.approx(0.00099) and got.unsure is None and got.poses > 5000  # fmt: skip
    got = swept([floor], [near(-0.00099)], [1.0], slide, span, most=20_000)
    assert got.unsure == (0, 0) and got.depth <= 0.001
    # An overlap that is found is a finding whatever was left to look at.
    got = swept([floor], [near(-0.003)], [1.0], slide, span, most=0)
    assert got.depth == pytest.approx(0.003) and got.unsure is None


def test_large_round_shapes_do_not_take_a_sweep_past_its_limit(monkeypatch):
    asked, measure = [], overlap.depths

    def counted(a, b, over=0.0):
        got = measure(a, b, over)
        asked.append(got[1])
        return got

    monkeypatch.setattr(overlap, "depths", counted)
    monkeypatch.setattr(overlap, "_PART", 1_000_000)
    turn = Motion(True, Z, np.zeros(3))
    disc = lambda x: shape("cylinder", (0.3, 0.01), (x, 0, 0))  # noqa: E731
    # Eight discs of 0.6 m beside eight others, the last two 4 mm apart and the rest a little more: every pair at every
    # one of 33 poses has to be measured finely, nine million directions in all.
    still = [disc(-0.0005 * (7 - k)) for k in range(8)]
    beside = [disc(0.604 + 0.0005 * (7 - k)) for k in range(8)]
    got = swept(still, beside, [0.91] * 8, turn, (-0.01, 0.01, 0.0))
    assert (got.depth, got.unsure, got.poses) == (0.0, None, 33) and sum(asked) > 9e6
    # With less to spend it ends after the part that went over that, not told, and names the pair that was closest.
    asked.clear()
    got = swept(still, beside, [0.91] * 8, turn, (-0.01, 0.01, 0.0), most=3_000_000)
    assert (got.depth, got.unsure) == (0.0, (7, 7)) and 1 < got.poses < 33
    # That part, and one more look at each pair to tell which it was.
    assert 3e6 < sum(asked) <= 5e6
    # Discs that lie in each other are found in the first part, and nothing more is measured.
    asked.clear()
    got = swept(still, still, [0.31] * 8, turn, (-1.0, 1.0, 0.0), most=3_000_000)
    assert got.depth > 0.001 and got.unsure is None and got.poses < 33
    assert len(asked) == 1 and asked[0] <= 1e6


def discs(*gaps) -> tuple[list, list]:
    """Discs of a metre that turn in place, one above the other, each beside a disc that stands still: ``gaps`` are the
    metres between the two, and the angle of the still one from where a prism of 8 sides says how far it reaches."""
    disc = lambda x, y, z: shape("cylinder", (0.5, 0.005), (x, y, z))  # noqa: E731
    still = []
    for k, (gap, off) in enumerate(gaps):
        a = math.pi / 8 + off
        still.append(disc((1 + gap) * math.cos(a), (1 + gap) * math.sin(a), k / 10))
    return still, [disc(0, 0, k / 10) for k in range(len(gaps))]


def test_the_depth_a_sweep_tells_is_the_one_there_is():
    turn = Motion(True, Z, np.zeros(3))
    for gap, off in itertools.product((0.005, 0.0, -0.0005), (0.0, 0.05, 0.2)):
        still, moved = discs((gap, off))
        got = swept(still, moved, [0.5], turn, (-0.02, 0.02, 0.0))
        # Rough, a disc of this size reaches four centimetres too far: that is not told of parts that are apart.
        assert max(0.0, -gap) - 1e-9 <= got.depth <= max(0.0, -gap) + 2 * CHORD, (
            gap,
            off,
        )
        assert got.unsure is None


def test_a_sweep_that_ends_early_names_the_pair_that_is_the_closest(monkeypatch):
    turn = Motion(True, Z, np.zeros(3))
    # The second pair is the closest, 1.1 mm apart. The others are 3 mm apart, but the first seems half a millimetre
    # apart in a rough look, which is all it gets since even so it is clear there; and a rough look at them all would
    # name the third.
    still, moved = discs((0.003, 0.07), (0.0011, 0.1), (0.003, 0.13))
    rough = overlap.depths(shapes(still), shapes(moved), 1.0)[0]
    assert -0.0011 < rough[0] < 0 < rough[1] < rough[2]
    # Over in the middle of the first poses, after a part of four pairs that the closest is not in.
    with monkeypatch.context() as patch:
        asked, measure = [], overlap.depths

        def counted(a, b, over=0.0):
            asked.append(len(a))
            return measure(a, b, over)

        patch.setattr(overlap, "_PART", 4 * 131 * 131)
        patch.setattr(overlap, "depths", counted)
        got = swept(still, moved, [0.5] * 3, turn, (-1.0, 1.0, 0.0), most=30_000)
        assert (got.depth, got.unsure, got.poses) == (0.0, (1, 1), 2)
        assert asked == [4, 4, 4, 4]
    # And over after the second look. Two smaller discs go a shorter way, so by then they are told to be clear, and are
    # not named though they are closer still.
    still.append(shape("cylinder", (0.06, 0.005), (0.1202, 0, 0.3)))
    moved.append(shape("cylinder", (0.06, 0.005), (0, 0, 0.3)))
    got = swept(still, moved, [0.5, 0.5, 0.5, 0.06], turn, (-1.0, 1.0, 0.0), most=1_500_000)  # fmt: skip
    assert (got.depth, got.unsure, got.poses) == (0.0, (1, 1), 65)


def test_a_pair_is_named_for_where_it_came_closest(monkeypatch):
    slide = Motion(False, X, np.zeros(3))
    block = shape("box", (0.05, 0.05, 0.01))
    # Two millimetres over a floor all the way, and in the first third of it half a millimetre under a plate.
    floor = shape("box", (2.0, 0.05, 0.01), (0, 0, -0.022))
    plate = shape("box", (0.05, 0.05, 0.01), (0.2, 0, 0.0205))
    for most in (8_000, 15_000):
        got = swept([floor, plate], [block], [1.0], slide, (0.0, 1.0, 0.0), most=most)
        assert (got.depth, got.unsure) == (0.0, (1, 0)) and (got.poses > 33) == (most > 8_000)  # fmt: skip
    # Over when the block is long past the plate, in parts of two poses.
    monkeypatch.setattr(overlap, "_PART", 4 * 25)
    got = swept([floor, plate], [block], [1.0], slide, (0.0, 1.0, 0.0), most=4_500)
    assert (got.depth, got.unsure) == (0.0, (1, 0)) and 16 < got.poses < 33


def test_a_turn_and_a_way_move_a_shape_as_a_joint_does():
    one = shapes([shape("box", (0.1, 0.1, 0.1), (1, 0, 0.5))] * 2)
    turned = Motion(True, Z, np.array([0.5, 0, 0])).move(one, np.array([math.pi / 2, 0.0]))  # fmt: skip
    assert turned.pos == pytest.approx(np.array([[0.5, 0.5, 0.5], [1, 0, 0.5]]))
    assert turned.mat[0] == pytest.approx(rotation((math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4))))  # fmt: skip
    slid = Motion(False, Z, np.zeros(3)).move(one, np.array([0.25, -0.5]))
    assert slid.pos == pytest.approx(np.array([[1, 0, 0.75], [1, 0, 0]]))
    assert (slid.mat == one.mat).all()
