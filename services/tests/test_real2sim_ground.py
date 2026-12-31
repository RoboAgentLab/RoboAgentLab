"""``infra/real2sim``: which plane the board is, and where a picture shows it."""

from __future__ import annotations

import base64
import io

import numpy as np
import pytest
import real2sim_recording as made
from analytic_depth import pose
from PIL import Image

from pi_embodied_services.scenes.real2sim import ground, rigid
from pi_embodied_services.scenes.real2sim.segment import Segmenter

LEVEL = np.array([0, 0, 1.0])


def patch(size, at, n, rng, sd=0.0):
    """Points on a level rectangle, and their normals."""
    p = np.column_stack([rng.uniform(-0.5, 0.5, (n, 2)) * size, np.zeros(n)]) + at
    return p + rng.normal(0, sd, (n, 3)) * LEVEL, np.tile(LEVEL, (n, 1))


def board_of(motion, truth):
    """How high the levelled scene has the truth's corners."""
    corners = np.array([[x, y, 0] for x in (-0.3, 0.3) for y in (-0.3, 0.3)])
    return rigid.put(motion @ truth, corners)[:, 2]


def test_a_leaning_board_is_made_level():
    rng = np.random.default_rng(0)
    truth = pose((0.1, 0.4, 0.03), (1.5, -1.0, 0))
    p, _ = patch((1.0, 0.8), (0, 0, 0), 8000, rng, 0.002)
    p, n = rigid.put(truth, p), np.tile(truth[:3, 2], (8000, 1))
    feet = [ground.Foot(f"thing_{k}", rigid.put(truth, np.array([x, y, 0.001])), 0.003, 0.95) for k, (x, y) in enumerate([(0.1, 0), (-0.2, 0.1), (0, -0.2)])]  # fmt: skip
    motion, account = ground.level(p, n, feet)
    assert np.abs(board_of(motion, truth)).max() < 0.002
    assert abs(account["lean_deg"] - np.hypot(1.5, 1.0)) < 0.2
    # It turns about where the things are: they stay in their places on the board.
    at = np.array([f.at for f in feet])
    assert np.abs(rigid.put(motion, at)[:, :2] - at[:, :2]).max() < 0.002


def test_the_feet_say_which_of_two_surfaces_is_the_board():
    rng = np.random.default_rng(1)
    # What the depth shows most of is the mirror image under a polished desk, 40 mm down.
    mirror, desk = patch((1.0, 0.8), (0, 0, -0.04), 9000, rng, 0.002), patch((0.5, 0.4), (0, 0, 0), 2500, rng, 0.002)  # fmt: skip
    p, n = (np.concatenate(x) for x in zip(mirror, desk))
    alone, account = ground.level(p, n, [])
    assert np.allclose(board_of(alone, np.eye(4)), 0.04, atol=0.002)
    assert account["chosen_by"] == "the surface"
    feet = [ground.Foot(f"thing_{k}", np.array([0.1 * k, 0, 0.001]), 0.003, 0.9) for k in range(4)]  # fmt: skip
    motion, _ = ground.level(p, n, feet)
    assert np.abs(board_of(motion, np.eye(4))).max() < 0.002


def test_a_foot_may_be_over_the_board_and_never_under_it():
    rng = np.random.default_rng(2)
    # A tray 25 mm high with two things on it, and two that stand beside it.
    board, tray = patch((1.0, 0.8), (0, 0, 0), 6000, rng, 0.001), patch((0.4, 0.4), (0.2, 0, 0.025), 5000, rng, 0.001)  # fmt: skip
    p, n = (np.concatenate(x) for x in zip(board, tray))
    feet = [ground.Foot(name, np.array(at), 0.003, 0.9) for name, at in (("a", (0.2, 0, 0.025)), ("b", (0.3, 0, 0.025)), ("c", (-0.2, 0, 0.0)), ("d", (0.1, -0.35, 0.0)))]  # fmt: skip
    motion, account = ground.level(p, n, feet)
    assert np.abs(board_of(motion, np.eye(4))).max() < 0.002
    assert account["feet_over_mm"]["a"] > 20 and abs(account["feet_over_mm"]["c"]) < 2


def test_without_any_surface_the_feet_alone_are_enough_and_without_both_nothing_moves():
    none = np.zeros((0, 3))
    feet = [ground.Foot(f"thing_{k}", np.array([0.1 * k, 0.05 * k * k, 0.02]), 0.003, 0.9) for k in range(4)]  # fmt: skip
    motion, _ = ground.level(none, none, feet)
    assert np.allclose(board_of(motion, np.eye(4)), -0.02, atol=0.001)
    motion, account = ground.level(none, none, [])
    assert np.allclose(motion, np.eye(4)) and account["chosen_by"] == "the recording"
    # One whose shape does not fill its outlines, or that is not known to a centimetre, has no say.
    poor = [ground.Foot("a", np.array([0, 0, 0.02]), 0.003, 0.6), ground.Foot("b", np.array([0, 0, 0.02]), 0.02, 0.9)]  # fmt: skip
    assert np.allclose(ground.level(none, none, poor)[0], np.eye(4))


def test_a_board_is_looked_for_farther_where_up_is_only_guessed():
    rng = np.random.default_rng(3)
    truth = pose((0.0, 0.1, -0.16), (6.0, -4.0, 0))
    p, _ = patch((1.0, 0.8), (0, 0, 0), 9000, rng, 0.002)
    p, n = rigid.put(truth, p), np.tile(truth[:3, 2], (9000, 1))
    feet = [ground.Foot(f"thing_{k}", rigid.put(truth, np.array([x, y, 0.001])), 0.003, 0.9) for k, (x, y) in enumerate([(0.1, 0), (-0.2, 0.1), (0, -0.2)])]  # fmt: skip
    as_it_was, account = ground.level(p, n, feet)
    assert np.allclose(as_it_was, np.eye(4)) and account["chosen_by"] == "the recording"
    motion, account = ground.level(p, n, feet, guessed=True)
    assert np.abs(board_of(motion, truth)).max() < 0.003
    assert account["chosen_by"] == "the surface" and account["raised_mm"] == pytest.approx(160, abs=20)  # fmt: skip


# -- the board in a picture ------------------------------------------------------------


class Sam3:
    """Answers as the service does, from masks it was given."""

    def __init__(self, named=None, at=None):
        self.named, self.at, self.asked = named or {}, at, []

    def segment(self, rgb, kwargs):
        self.asked.append(kwargs)
        masks = self.named.get(kwargs["text_prompt"], []) if "text_prompt" in kwargs else self.at(*kwargs["point"])  # fmt: skip
        found = []
        for mask in masks:
            buffer = io.BytesIO()
            Image.fromarray(mask.astype(np.uint8) * 255).save(buffer, format="PNG")
            found.append({"score": 0.9, "mask_png_base64": base64.b64encode(buffer.getvalue()).decode()})  # fmt: skip
        return {"found": bool(found), "detections": found}


@pytest.fixture
def seen(tmp_path):
    rec, masks = made.make(tmp_path, before=1, after=0)
    p, shown = rec.pictures[0], masks[0]
    free = ~(shown[made.TAKEN] | shown[made.STAYS])
    sole = rigid.put(made.CARTON_AT, np.array([[x, y, 0] for x in (-0.06, 0.06) for y in (-0.04, 0.04)]))[:, :2]  # fmt: skip
    ring = ground.around([sole])
    # An outline that fills the picture is none.
    shown["table"][:30] = False
    return rec.image(p), rec.depth(p), rec.sure(p), free, p.camera.K, p.cam2world, ring, shown  # fmt: skip


def test_a_ring_around_a_foot():
    ring = ground.around([np.array([[0, 0], [0.1, 0], [0.1, 0.06], [0, 0.06]]), np.zeros((3, 2))])  # fmt: skip
    inside = (ring[:, 0] > -0.007) & (ring[:, 0] < 0.107) & (ring[:, 1] > -0.007) & (ring[:, 1] < 0.067)  # fmt: skip
    assert len(ring) > 500 and not inside.any() and (ring[:, 2] == 0).all()
    assert np.abs(ring[:, :2] - [0.05, 0.03]).max() < 0.05 + 0.035


def test_the_board_is_what_was_measured_at_its_height(seen):
    rgb, depth, sure, free, K, camera, ring, shown = seen
    assert np.abs(ground.heights(depth, K, camera)[shown["table"]]).max() < 1e-4
    sam3 = Sam3({"table": [shown["table"]], "white cloth": [shown[made.STAYS]]}, lambda r, c: [])  # fmt: skip
    got, by = ground.outline(Segmenter(sam3), rgb, depth, sure, free, K, camera, ring)
    assert (got == shown["table"]).all() and by == {"table"}
    # Asked by its names, and at places on it that lie far apart.
    points = np.array([a["point"] for a in sam3.asked if "point" in a])
    assert len(points) == 13 and free[tuple(points.T)].all()
    assert np.ptp(points[:8], axis=0).min() > 80


def test_where_nothing_is_measured_the_feet_say_what_is_the_board(seen):
    rgb, depth, _, free, K, camera, ring, shown = seen
    nothing, unsure = np.zeros_like(depth), np.zeros(depth.shape, np.float32)
    ask = lambda table: ground.outline(Segmenter(Sam3({"desk": [table]}, lambda r, c: [])), rgb, nothing, unsure, free, K, camera, ring)  # fmt: skip # noqa: E731
    got, by = ask(shown["table"])
    assert (got == shown["table"]).all() and by == {"desk"}
    # An outline somewhere else is not taken, though nothing speaks against its height.
    corner = np.zeros(depth.shape, bool)
    corner[:60, :40] = True
    got, by = ask(corner & shown["table"])
    assert not got.any() and not by


def test_an_outline_at_another_height_is_not_the_board(seen):
    rgb, depth, sure, free, K, camera, _, shown = seen
    lower = rigid.motion(shift=[0, 0, 0.08]) @ camera
    sam3 = Sam3({"table": [shown["table"]]}, lambda r, c: [shown["table"]])
    got, by = ground.outline(Segmenter(sam3), rgb, depth, sure, free, K, lower, np.zeros((0, 3)))  # fmt: skip
    assert not got.any() and not by and not sam3.asked


def test_a_hard_top_is_told_by_its_names():
    assert ground.hard([{"table", "a point"}, {"desk", "table"}, set()])
    assert not ground.hard([{"bed", "table"}, {"bed", "table"}])
    assert not ground.hard([{"a point"}, set()]) and not ground.hard([])
