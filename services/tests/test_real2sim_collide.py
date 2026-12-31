"""``infra/real2sim``: the colliders of a mesh. The solid of a surface in any state, the gates, and the pieces."""

from __future__ import annotations

import numpy as np
import pytest
from analytic_depth import box_mesh, cylinder_mesh, join, pose
from scipy.spatial import ConvexHull, Delaunay

from pi_embodied_services.scenes import mesh
from pi_embodied_services.scenes.real2sim import collide, rigid
from pi_embodied_services.scenes.real2sim.things import Board
from pi_embodied_services.scenes.spec import SpecError


def cup(radius=0.04, height=0.09, wall=0.005, sides=48):
    """An open cup as a surface, and its volume."""
    a = 2 * np.pi * np.arange(sides) / sides
    ring = lambda r, z: np.stack([r * np.cos(a), r * np.sin(a), np.full(sides, z)], 1)  # fmt: skip # noqa: E731
    v = np.concatenate([ring(radius, 0), ring(radius, height), ring(radius - wall, height), ring(radius - wall, wall), [[0, 0, 0], [0, 0, wall]]])  # fmt: skip
    i, j = np.arange(sides), np.roll(np.arange(sides), -1)
    band = lambda p, q: np.concatenate([np.stack([p + i, p + j, q + j], 1), np.stack([p + i, q + j, q + i], 1)])  # fmt: skip # noqa: E731
    n = sides
    f = np.concatenate([band(0, n), band(n, 2 * n), band(2 * n, 3 * n), np.stack([j, i, np.full(n, 4 * n)], 1), np.stack([3 * n + i, 3 * n + j, np.full(n, 4 * n + 1)], 1)])  # fmt: skip
    area = 0.5 * sides * np.sin(2 * np.pi / sides)
    return v, f, area * (radius**2 * height - (radius - wall) ** 2 * (height - wall))


def in_staves(radius=0.04, height=0.09, wall=0.005, sides=24):
    """The cup cut by hand: a floor and a wall of staves."""
    a = 2 * np.pi * np.arange(sides + 1) / sides
    out = []
    for s, e in zip(a, a[1:]):
        out.append(np.array([[r * np.cos(t), r * np.sin(t), z] for r in (radius, radius - wall) for t in (s, e) for z in (0, height)]))  # fmt: skip
    floor = np.array([[radius * np.cos(t), radius * np.sin(t), z] for t in a[:-1] for z in (0, wall)])  # fmt: skip
    return [*out, floor]


def test_a_cup_is_a_solid_with_its_hollow_open():
    v, f, volume = cup()
    body = collide.solid(v, f, cells=70)
    middle = np.rint((np.array([0, 0, 0.05]) - body.low) / body.cell).astype(int)
    assert not body.inside[tuple(middle)]
    got, centre, inertia = body.weigh()
    assert np.isclose(got, volume, rtol=0.06)
    assert np.allclose(centre[:2], 0, atol=1e-4) and np.isclose(inertia[0, 0], inertia[1, 1], rtol=0.01)  # fmt: skip


def test_walls_inside_and_holes_do_not_matter():
    v, f = cylinder_mesh(0.04, 0.09)
    volume = lambda v, f: collide.solid(v, f, cells=60).weigh()[0]  # fmt: skip # noqa: E731
    whole = volume(v, f)
    assert np.isclose(whole, np.pi * 0.04**2 * 0.09, rtol=0.02)
    assert np.isclose(volume(*join((v, f), box_mesh((0.02, 0.03, 0.04)))), whole, rtol=1e-3)  # fmt: skip
    # The same with every other triangle turned over.
    turned = f.copy()
    turned[::2] = turned[::2, ::-1]
    assert np.isclose(volume(v, turned), whole, rtol=1e-3)


def test_a_sheet_gets_a_thickness():
    v = np.array([[-0.1, -0.07, 0], [0.1, -0.07, 0], [0.1, 0.07, 0], [-0.1, 0.07, 0]])
    body = collide.solid(v, np.array([[0, 1, 2], [0, 2, 3]]), cells=80)
    assert body.sheet_share > 0.95
    assert 0.002 <= np.ptp(body.vertices[:, 2]) < 0.005
    got = collide.collider(v, np.array([[0, 1, 2], [0, 2, 3]]), cells=80)
    assert got.account["how"] == "one hull" and got.account["good"]
    for p in got.pieces:
        mesh.convex(p, "a piece")
        assert np.ptp(p.vertices, axis=0).min() >= 0.002


def test_what_is_nearly_convex_is_one_hull(monkeypatch):
    monkeypatch.setattr(collide, "cut", lambda *a, **k: pytest.fail("nothing to cut"))
    v, f = cylinder_mesh(0.03, 0.12)
    got = collide.collider(v @ pose((0, 0, 0), (30, 20, 0))[:3, :3].T, f, cells=60)
    assert got.account["how"] == "one hull" and got.account["good"]
    assert np.isclose(got.volume, np.pi * 0.03**2 * 0.12, rtol=0.03)
    # Its parts are convex, and the same hull together.
    assert len(got.pieces) == got.account["pieces"] == 8
    for p in got.pieces:
        mesh.convex(p, "a part")
    whole = ConvexHull(np.concatenate([p.vertices for p in got.pieces]).astype(float))
    assert np.isclose(sum(p.volume for p in got.pieces), whole.volume, rtol=1e-3)
    assert np.isclose(whole.volume, got.volume, rtol=0.03)


def test_a_hull_is_not_cut_thinner_than_a_piece_may_be():
    for size, n in (((0.09, 0.05, 0.004), 4), ((0.09, 0.05, 0.005), 8), ((0.09, 0.004, 0.003), 2)):  # fmt: skip
        got = collide.in_parts(box_mesh(size)[0])
        assert len(got) == n
        assert np.isclose(sum(ConvexHull(p).volume for p in got), np.prod(size))
        assert min(np.ptp(p, axis=0).min() for p in got) >= collide.WALL


def test_what_stands_on_one_flat_side_stays_put():
    """As one hull this carton rocks from corner to corner and goes 2 mm to the side in three seconds."""
    mujoco = pytest.importorskip("mujoco")
    got = collide.collider(*box_mesh((0.30, 0.22, 0.12)), cells=60)
    spec = mujoco.MjSpec()
    spec.option.enableflags |= int(mujoco.mjtEnableBit.mjENBL_MULTICCD)
    carton = spec.worldbody.add_body(name="carton", pos=[0, 0, 0.0601])
    carton.add_freejoint()
    board = [(spec.worldbody, box_mesh((0.6, 0.6, 0.04), (0, 0, -0.02))[0])]
    for k, (body, points) in enumerate(board + [(carton, p.vertices) for p in got.pieces]):  # fmt: skip
        spec.add_mesh(name=f"m{k}", uservert=np.asarray(points, float).ravel().tolist())  # fmt: skip
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m{k}", density=400, friction=[0.6, 0.005, 0.0001])  # fmt: skip
    model = spec.compile()
    data = mujoco.MjData(model)
    for _ in range(1500):
        mujoco.mj_step(model, data)
    assert np.linalg.norm(data.body("carton").xpos[:2]) < 0.0003


def test_the_corners_of_a_wide_board_are_no_sheets():
    # Coarse cells: its thickness is under six of them.
    size = np.array([0.45, 0.3, 0.02])
    body = collide.solid(*box_mesh(size), cells=40)
    assert body.cell == collide.CELL[1] and body.sheet_share == 0
    assert np.allclose(np.ptp(body.vertices, axis=0), size, atol=1e-3)


def test_a_side_that_is_nearly_flat_is_made_flat():
    turn = pose((0, 0, 0), (20, 10, 30))[:3, :3]
    for v, f in (box_mesh((0.12, 0.08, 0.06)), cylinder_mesh(0.03, 0.09, 48)):
        got = collide.piece(collide.solid(v @ turn.T, f, cells=50).vertices)
        hull = ConvexHull(got.vertices.astype(float))
        corners = hull.points[hull.simplices]
        area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) / 2  # fmt: skip
        # Everything that looks down lies in one plane.
        under = np.flatnonzero(hull.equations[:, :3] @ turn[:, 2] < -0.97)
        largest = under[area[under].argmax()]
        assert np.abs(hull.equations[under] - hull.equations[largest]).max() < 1e-4
        assert area[under].sum() == pytest.approx(ConvexHull(v[:, :2]).volume, rel=0.08)
    # A ball has no side.
    way = np.random.default_rng(0).normal(size=(800, 3))
    ball = 0.04 * way / np.linalg.norm(way, axis=1)[:, None]
    assert np.allclose(np.linalg.norm(collide.flattened(ball, 0.0005), axis=1), 0.04, atol=6e-4)  # fmt: skip


@pytest.mark.parametrize("what", ["a needle", "two edges"])
def test_no_piece_is_thinner_than_a_collider_may_be_whichever_way_it_lies(what):
    splinter = box_mesh((0.03, 0.001, 0.0005))[0]
    if what == "two edges":
        # Across each of its four sides it is over 2 mm, and across the two edges that lie over each other just 1.2.
        splinter = np.array([[0.015, 0, 0], [-0.015, 0, 0], [0, 0.015, 0.0012], [0, -0.015, 0.0012]])  # fmt: skip
    ways = np.random.default_rng(0).normal(size=(20000, 3))
    ways /= np.linalg.norm(ways, axis=1, keepdims=True)
    for turn in (np.eye(3), pose((0, 0, 0), (20, 10, 30))[:3, :3]):
        got = collide.piece(splinter @ turn.T).vertices.astype(np.float64)
        ways[:3] = turn.T
        across = np.ptp(got @ ways.T, axis=0)
        assert across.min() >= 0.999 * collide.WALL and across.max() < 0.033


def test_the_gates_tell_a_lid_and_a_gap():
    v, f, _ = cup()
    body = collide.solid(v, f, cells=70)
    length = 0.09
    lid = collide.measure([collide.piece(body.vertices)], body)
    assert lid["hollow_share"] > 0.4 and lid["hollow_kept"] < 0.05 and not collide.good(lid, length)  # fmt: skip
    staves = [collide.piece(p) for p in in_staves()]
    cut = collide.measure(staves, body)
    assert cut["hollow_kept"] > 0.99 and cut["missed_share"] < 0.05 and collide.good(cut, length)  # fmt: skip
    gap = collide.measure(staves[6:], body)
    assert gap["missed_share"] > 0.08 and not collide.good(gap, length)
    out = collide.measure([*staves, collide.piece(box_mesh((0.05, 0.05, 0.05), (0.06, 0, 0.04))[0])], body)  # fmt: skip
    assert out["sticks_out_mm"] > 10 and not collide.good(out, length)


def test_the_ladder_takes_the_first_good_cut_and_says_what_failed(monkeypatch):
    v, f, _ = cup()
    asked = []

    def cut(vertices, faces, *, threshold, triangles, seconds, **_):
        asked.append((threshold, triangles, seconds))
        if triangles > 2500:
            raise RuntimeError("not done in 120 s")
        return in_staves()

    monkeypatch.setattr(collide, "cut", cut)
    got = collide.collider(v, f, cells=70, patience=2.0)
    # After one that takes too long none is finer.
    assert asked == [(0.05, 6000, 120.0), (0.05, 2500, 120.0)]
    assert got.account["how"] == "CoACD 0.05, coarse" and got.account["good"]
    assert got.account["tried"][1] == {"how": "CoACD 0.05", "failed": "not done in 120 s"}  # fmt: skip
    assert len(got.pieces) == got.account["pieces"] == 25


def test_when_no_cut_ends_the_hull_stands_and_is_not_called_good(monkeypatch):
    v, f, _ = cup()
    asked = []

    def cut(vertices, faces, *, threshold, **_):
        asked.append(threshold)
        raise RuntimeError("no")

    monkeypatch.setattr(collide, "cut", cut)
    got = collide.collider(v, f, cells=50)
    assert asked == [0.05, 0.05, 0.10]
    assert got.account["how"] == "one hull" and not got.account["good"]


def test_a_cut_has_so_much_of_the_processors_time(monkeypatch):
    corners = box_mesh((0.1, 0.1, 0.1))[0]
    given = dict(threshold=0.05, most=4, triangles=100, resolution=50, search=20)
    done = "import time, numpy as np; time.sleep(1.2); np.savez(sys.argv[2], points=np.zeros((4, 3)), sizes=[4])"  # fmt: skip
    # Waiting for a processor is no work: this one has half a second, and is not done before 1.2.
    monkeypatch.setattr(collide, "_CUT", done)
    assert len(collide.cut(corners, corners, seconds=0.5, **given)) == 1
    monkeypatch.setattr(collide, "_CUT", "while True: pass")
    with pytest.raises(RuntimeError, match="not done in 0.5 s"):
        collide.cut(corners, corners, seconds=0.5, **given)


@pytest.mark.timeout(300)
def test_a_cut_by_coacd():
    pytest.importorskip("coacd")
    pytest.importorskip("fast_simplification")
    v, f, _ = cup()
    got = collide.collider(v, f, cells=70, patience=3)
    assert got.account["how"].startswith("CoACD") and got.account["good"], got.account
    for p in got.pieces:
        mesh.convex(p, "a piece")


def test_boards_are_their_own_pieces():
    door = (
        Board(np.array([0.0, 0, 0]), np.array([0.4, 0.02, 0.6])),
        Board(np.array([0.15, -0.03, 0]), np.array([0.02, 0.04, 0.02]), 0.3),
    )
    got = collide.of_boards(door)
    assert len(got.pieces) == 2 and got.account["good"]
    assert np.isclose(got.volume, 0.4 * 0.02 * 0.6 + 0.02 * 0.04 * 0.02)
    # The first alone: a plate's own numbers.
    alone = collide.of_boards(door[:1])
    assert np.allclose(np.diag(alone.inertia), [(0.02**2 + 0.6**2) / 12, (0.4**2 + 0.6**2) / 12, (0.4**2 + 0.02**2) / 12])  # fmt: skip


def test_the_weight_of_a_box():
    size = np.array([0.08, 0.05, 0.03])
    turn = rigid.motion([0.3, 0.2, 0.5], [0.4, 0, 0.1])
    v, f = box_mesh(size)
    volume, centre, inertia = collide.solid(rigid.put(turn, v), f, cells=90).weigh()
    want = turn[:3, :3] @ np.diag((size @ size - size**2) / 12) @ turn[:3, :3].T
    assert np.isclose(volume, size.prod(), rtol=0.02) and np.allclose(centre, [0.4, 0, 0.1], atol=3e-4)  # fmt: skip
    assert np.allclose(inertia, want, atol=0.02 * np.abs(want).max())


def test_a_finger_in_slices_keeps_the_opening_behind_its_pad():
    # An L: a bar along z, and a pad at its end that reaches over.
    bar = box_mesh((0.01, 0.01, 0.10), (0, 0, 0.05))
    pad = box_mesh((0.01, 0.03, 0.02), (0, 0.01, 0.09))
    parts = collide.slices(*join(bar, pad), [0, 0, 1], thick=0.01)
    assert len(parts) == 10
    within = lambda q: any(Delaunay(p.vertices).find_simplex(q) >= 0 for p in parts)  # fmt: skip # noqa: E731
    assert (
        not within([0, 0.02, 0.05]) and within([0, 0.02, 0.09]) and within([0, 0, 0.02])
    )


def test_what_is_no_body_is_refused():
    with pytest.raises(SpecError, match="without a triangle"):
        collide.solid(np.zeros((3, 3)), np.zeros((0, 3), int))
