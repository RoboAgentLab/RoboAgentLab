"""``infra/real2sim``: the shapes a thing may have. Something that knows the truth, or gets it wrong on purpose, stands for SAM 3D
Objects; the client itself is held against the server's own facade."""

from __future__ import annotations

import threading
from dataclasses import replace

import numpy as np
import pytest
import real2sim_recording as made
from analytic_depth import box_mesh, cylinder_mesh, join, look_at, pose, scene_view

from pi_embodied_services.components.sam3d_server import Sam3dFacade
from pi_embodied_services.scenes.real2sim import (
    collide,
    cutouts,
    outlines,
    render,
    rigid,
    shapes,
)
from pi_embodied_services.scenes.real2sim.things import Board, Joint, Thing
from pi_embodied_services.scenes.real2sim.track import Way
from pi_embodied_services.utils.rpc.http_rpc import HttpRpcServer
from pi_embodied_services.utils.rpc.rpc_client import RpcError

RIGHT, TALL, ASIDE = ((1, 1, 1), (0, 0, 0)), ((1, 1, 1.8), (0, 0, 0)), ((1, 1, 1), (0.03, 0, 0))  # fmt: skip


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    """The made-up recording, what the outlines' stage has of it, and the cut-outs of its two things."""
    rec, _ = made.make(tmp_path_factory.mktemp("bench"), before=5, after=1, held=3, times=2)  # fmt: skip
    seg = made.Colours()
    got = outlines.found(rec, seg, [Thing("can", "can"), Thing("carton", "carton")])
    cuts = cutouts.all_of(rec, seg, got.labels, got.guesses, got.ways, side=256)
    return rec, got, cuts


def candidates(bench, name, modeller, **more):
    rec, got, cuts = bench
    return shapes.of(modeller, rec, got.labels, got.guesses[name], got.ways[name], cuts[name], **more)  # fmt: skip


def test_all_the_pictures_judge_a_shape_not_the_one_it_was_made_from(bench):
    rec, got, _ = bench
    thing = got.guesses["can"].thing
    evidence = shapes.Evidence(rec, got.labels, thing, got.ways["can"])
    # Fewer than eight pictures from before the hold: those of the hold count as well, moved back along with the can.
    assert len(evidence.looks) == 5 + 6
    # The can as points of its surface, in the first cut-out's camera, and from there in the world.
    cut = bench[2]["can"][0]
    points, apart = made.Lots().sample(cut, cut.depth, 0)
    there = rigid.put(cut.camera, points)
    overlap, off = evidence.judge(there, apart)
    assert overlap > 0.93 and off < 0.02
    middle = made.CAN_AT[:3, 3]
    worse = [
        evidence.judge((there - middle) * stretch + middle + shift, apart)
        for stretch, shift in (TALL, ASIDE)
    ]
    assert all(o < overlap - 0.15 for o, _ in worse)
    assert all(o > 2 * off for _, o in worse[1:])


def test_a_later_hold_judges_a_shape_only_while_there_are_few_pictures(bench, monkeypatch):  # fmt: skip
    # The can is put down in the middle of its hold, and is turned round before the gripper has it again.
    rec, got, _ = bench
    (g,), thing = got.ways["can"].grasps, got.guesses["can"].thing
    half, turned = (g.from_s + g.to_s) / 2, rigid.motion([0, 0.8, 0], [0.02, 0, 0.03])
    way = Way((replace(g, to_s=half), replace(g, from_s=half, base=turned @ g.base)))
    counts = {}
    for enough in (5, 6, 20):
        monkeypatch.setattr(shapes, "ENOUGH_LOOKS", enough)
        counts[enough] = len(shapes.Evidence(rec, got.labels, thing, way).looks)
    # Where it stood; with the first hold; with both.
    assert counts[5] == 5 < counts[6] < counts[20] <= 5 + 6


def test_more_lots_are_drawn_until_the_pictures_agree_with_one(bench):
    lots = made.Lots(tries=(TALL, RIGHT, ASIDE))
    got = candidates(bench, "can", lots, seeds=3)
    # The first seed was wrong in every cut-out, the second right: nobody asked for a third.
    assert {seed for _, _, seed in lots.asked} == {0, 1}
    assert [c.account["seed"] for c in got] == [1, 1]
    best = got[0]
    assert best.how == "sam-3d-objects" and best.score > 0.85
    there = rigid.put(rigid.inverse(made.CAN_AT) @ best.pose, best.shape.vertices)
    np.testing.assert_allclose(np.abs(there).max(axis=0), [0.03, 0.03, 0.045], atol=1e-4)  # fmt: skip
    # At rest its cut-outs have a camera's depth, and in a hold the pads' distance.
    assert best.account["picture"].split("_")[1] in ("head", "wrist")


def test_a_lot_that_fails_is_not_the_end_but_no_server_is(bench):
    class Moody(made.Lots):
        def sample(self, cut, depth, seed):
            if seed == 0:
                raise RpcError("shape.sample", "the model drew an empty shape", traceback="…")  # fmt: skip
            return super().sample(cut, depth, seed)

    assert candidates(bench, "carton", Moody())[0].account["seed"] == 1
    with pytest.raises(RpcError, match="empty shape"):
        candidates(bench, "carton", Moody(), seeds=1)

    class Gone(made.Lots):
        def sample(self, cut, depth, seed):
            raise RpcError("shape.sample", "HTTP request failed")

    with pytest.raises(RpcError, match="HTTP request failed"):
        candidates(bench, "carton", Gone())


def test_a_camera_without_a_depth_gets_that_of_the_others(bench):
    rec, got, cuts = bench
    cut = next(c for c in cuts["carton"] if (c.depth > 0).mean() > 0.2)
    blind = replace(cut, depth=np.zeros_like(cut.depth))
    evidence = shapes.Evidence(rec, got.labels, got.guesses["carton"].thing, got.ways["carton"])  # fmt: skip
    laid = shapes.depth_for(blind, evidence.measured)
    assert (laid[cut.mask] > 0).all() and not laid[~cut.mask].any()
    assert np.median(np.abs(laid - cut.depth)[cut.mask & (cut.depth > 0)]) < 0.004
    # Nothing measured: the distance it is thought to be at.
    alone = shapes.depth_for(blind, np.zeros((0, 3)))
    assert set(np.unique(alone[cut.mask]).tolist()) == {np.float32(cut.far)}
    # Its own depth, and that of the pads, are not touched.
    assert shapes.depth_for(cut, evidence.measured) is cut.depth
    held = replace(blind, hold=1)
    assert shapes.depth_for(held, evidence.measured) is held.depth


def seen_from_above(mesh, at):
    """A cut-out of something on the table."""
    view, masks = scene_view([("table", box_mesh((1, 1, 0.04)), pose((0, 0, -0.02)), (9, 9, 9)), ("it", mesh, at, (200, 40, 40))], (0.12, -0.3, 0.45), (0, 0, 0), size=(300, 300), focal=420)  # fmt: skip
    mask = masks["it"]
    return cutouts.CutOut(0, 1.0, view.rgb, mask, np.zeros_like(mask), view.depth * ~mask, view.K, look_at((0.12, -0.3, 0.45), (0, 0, 0)), 0.55)  # fmt: skip


def test_the_outline_of_a_cord_is_laid_down_as_thick_as_it_is_wide():
    # Two round pieces at a right angle, 8 mm across. Of its own depth nothing is known.
    (a, f), (b, g) = cylinder_mesh(0.004, 0.16), cylinder_mesh(0.004, 0.10)
    cord = join((rigid.put(pose((0, 0, 0.004), (0, 90, 0)), a), f), (rigid.put(pose((0.076, 0.05, 0.004), (90, 0, 0)), b), g))  # fmt: skip
    shape, said = shapes.laid(seen_from_above(cord, np.eye(4)))
    assert 6 <= said["thick_mm"] <= 10
    low, high = shape.vertices.min(axis=0), shape.vertices.max(axis=0)
    np.testing.assert_allclose(low[:2], [-0.08, -0.004], atol=0.005)
    np.testing.assert_allclose(high[:2], [0.08, 0.10], atol=0.005)
    assert abs(low[2]) < 0.0015 and 0.005 < high[2] < 0.011
    # It is closed: it has the volume of a cord that long.
    corners = shape.vertices[shape.faces]
    volume = np.einsum("ni,ni->", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])) / 6  # fmt: skip
    assert volume == pytest.approx(0.26 * said["wide_mm"] * said["thick_mm"] / 1e6, rel=0.25)  # fmt: skip
    assert (np.abs(shape.colours.astype(int) - (200, 40, 40)).sum(axis=1) < 60).mean() > 0.8  # fmt: skip


def test_the_outline_of_a_slip_is_laid_down_as_a_sheet():
    slip = box_mesh((0.09, 0.05, 0.0004), (0, 0, 0.0002))
    cut = seen_from_above(slip, pose((0.02, 0.01, 0), (0, 0, 25)))
    shape, said = shapes.laid(cut)
    assert said["thick_mm"] == 1.6
    own = rigid.put(rigid.inverse(pose((0.02, 0.01, 0), (0, 0, 25))), shape.vertices)
    np.testing.assert_allclose(np.ptp(own, axis=0), [0.09, 0.05, 0.0016], atol=0.004)
    assert abs(own[:, 2].min()) < 0.0006
    # Without a depth around it nothing says how high it lies; and a picture along the table does not show its outline.
    assert shapes.laid(replace(cut, depth=np.zeros_like(cut.depth))) is None
    low = cut.camera.copy()
    low[:3, :3] = look_at((0.0, -0.5, 0.02), (0, 0, 0.02))[:3, :3]
    assert shapes.laid(replace(cut, camera=low)) is None


def test_a_mesh_is_tidied():
    v, f = box_mesh((0.1, 0.06, 0.04))
    crumb, g = box_mesh((0.002, 0.002, 0.002), (0.2, 0, 0))
    # Every triangle with corners of its own, some twice, one that is none; inside out.
    soup = np.concatenate([v[f].reshape(-1, 3), crumb[g].reshape(-1, 3)])
    faces = np.arange(len(soup)).reshape(-1, 3)[:, ::-1]
    faces = np.concatenate([faces, faces[:2], [[0, 0, 1]]])
    got = shapes.tidied(soup, faces, np.zeros((len(soup), 3), np.uint8))
    assert len(got.vertices) == len(got.colours) == 8 and len(got.faces) == 12
    corners = got.vertices[got.faces]
    assert np.einsum("ni,ni->", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])) / 6 == pytest.approx(0.1 * 0.06 * 0.04)  # fmt: skip


def test_a_drawer_is_the_boards_it_was_measured_to_be(bench):
    rec, got, _ = bench
    boards = (Board(np.array([0.4, 0.1, -0.2]), np.array([0.018, 0.4, 0.15]), 0.3), Board(np.array([0.5, 0.1, -0.27]), np.array([0.2, 0.4, 0.01]), 0.3))  # fmt: skip
    thing = Thing("drawer", "drawer", "slide", joint=Joint("slide", np.zeros(3), np.array([1.0, 0, 0]), (0, 0.3)), boards=boards)  # fmt: skip
    guess = replace(got.guesses["can"], thing=thing)
    (one,) = shapes.of(None, rec, got.labels, guess, got.ways["can"], [])
    assert one.how == "boards" and len(one.shape.faces) == 24
    assert np.array_equal(one.pose, np.eye(4))
    corners = one.shape.vertices[one.shape.faces]
    assert np.einsum("ni,ni->", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])) / 6 == pytest.approx(sum(np.prod(b.size) for b in boards))  # fmt: skip


def test_the_client_and_the_server_mean_the_same(bench):
    """Through HTTP: the thing lands where the model's words put it."""
    _, _, cuts = bench
    cut = cuts["carton"][0]
    v, f = box_mesh((1, 1, 1))

    class Model:
        model_id = "stand@1"

        def run(self, rgba, points, seed, *, mesh):
            middle = np.nanmedian(points[rgba[..., 3] > 0], axis=0)
            said = {"rotation": np.array([1.0, 0, 0, 0]), "translation": middle, "scale": np.array([0.08, 0.08, 0.08])}  # fmt: skip
            return {**said, "vertices": v, "faces": f, "colours": np.full((len(v), 3), 7)} if mesh else {**said, "cells": v}  # fmt: skip

    server = HttpRpcServer(("127.0.0.1", 0), Sam3dFacade(Model())._serve_dispatch)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        modeller = shapes.Modeller(f"http://127.0.0.1:{server.server_address[1]}")
        assert modeller.name == "stand@1"
        points, apart = modeller.sample(cut, cut.depth, 0)
        shape, camera_from = modeller.mesh(cut, cut.depth, 0)
        with pytest.raises(RpcError, match="fewer than 50") as refused:
            modeller.sample(cut, 0 * cut.depth, 0)
        assert refused.value.server_traceback
    finally:
        server.shutdown()
        server.server_close()
    assert apart == pytest.approx(0.08 / 64)
    # The two are of one cube, whose corners the mesh has in another order.
    there = rigid.put(camera_from, shape.vertices)
    assert np.abs(there[:, None] - points[None]).sum(axis=2).min(axis=1).max() < 1e-6
    world = rigid.put(cut.camera, points).mean(axis=0)
    assert np.linalg.norm(world - made.CARTON_AT[:3, 3]) < 0.06
    assert render.in_pixels(points, cut.K)[:, 2].min() > 0.2
    assert collide.WALL > 0
