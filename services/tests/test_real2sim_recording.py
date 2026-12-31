"""``infra/real2sim``: the recording's format, the list of things, the holds, and depth pictures of a mesh."""

from __future__ import annotations

import json

import numpy as np
import pytest
import real2sim_recording as made
from analytic_depth import box_mesh, cylinder_mesh, pose, scene_view

from pi_embodied_services.scenes.real2sim import capture, holds, render, rigid, things
from pi_embodied_services.scenes.spec import SpecError


def rewritten(folder, change) -> None:
    """The recording read again after ``change`` has had its body."""
    path = folder / capture.NAME
    body = json.loads(path.read_text())
    change(body)
    path.write_text(json.dumps(body))
    capture.Recording.load(folder)


# -- motions ---------------------------------------------------------------------


def test_motions():
    a = rigid.motion([0.3, -0.2, 0.9], [1.0, 2, 3])
    assert np.allclose(rigid.inverse(a) @ a, np.eye(4))
    assert np.allclose(rigid.inverse(np.stack([a, np.eye(4)]))[0] @ a, np.eye(4))
    centre = np.array([0.4, 0.1, -0.2])
    assert np.allclose(rigid.put(rigid.about(centre, [0, 0, 1.0], [0, 0, 0.5]), centre), centre + [0, 0, 0.5])  # fmt: skip
    assert np.isclose(rigid.angle(a), np.linalg.norm([0.3, -0.2, 0.9]))
    half = rigid.between(np.array([0.0, 2.0]), np.stack([np.eye(4), rigid.motion([0, 0, 1.0], [2, 0, 0])]), [-1, 1.0, 5])  # fmt: skip
    assert np.allclose(half[0], np.eye(4)) and np.allclose(half[1], rigid.motion([0, 0, 0.5], [1, 0, 0]))  # fmt: skip
    assert np.allclose(half[2], rigid.motion([0, 0, 1.0], [2, 0, 0]))


# -- the recording ---------------------------------------------------------------


def test_a_recording_is_read_back_as_it_was_written(tmp_path):
    rec, masks = made.make(tmp_path, before=3, after=1)
    assert [p.name for p in rec.pictures] == ["0000_head", "0001_head", "0002_head", "0003_head"]  # fmt: skip
    p = rec.pictures[0]
    assert rec.image(p).shape == (120, 160, 3) and rec.depth(p).shape == (120, 160)
    seen = made.shoot("head", p.time_s, p.cam2world[:3, 3], (0, 0, 0.02))[0]
    assert np.abs(rec.depth(p) - seen["depth"]).max() < 1e-4
    assert rec.sure(p).min() == 1.0 and not rec.hidden(p).any()
    # The view's points are where the things are: the can's lie within its cylinder.
    rows, cols = np.nonzero(masks[0][made.TAKEN])
    points = rec.view(p).lift(rows, cols, rec.depth(p)[rows, cols])
    can = rigid.put(rigid.inverse(made.CAN_AT), points)
    assert np.hypot(can[:, 0], can[:, 1]).max() < made.CAN[0] + 1e-4
    g = rec.grippers["right"]
    a, b = g.pinch(2.0)
    assert np.isclose(np.linalg.norm(a - b), 2 * made.CAN[0])
    assert np.allclose((a + b) / 2, made.can_at(2.0)[:3, 3] + made.can_at(2.0)[:3, :3] @ [0, 0, 0.02])  # fmt: skip


def test_the_pads_face_each_other():
    pads = capture._pads({**made.PADS, "centre": [[0.0, 0, 0, 0.13, 0.0], [0.1, 0, 0, 0.11, 0.2]]}, "pads")  # fmt: skip
    a, b = pads.faces(0.0)
    assert np.allclose(a[:3, 3], [0, 0, 0.13]) and np.allclose(a[:3, 2], -b[:3, 2])
    a, b = pads.faces(0.05)
    assert np.allclose((a[:3, 3] + b[:3, 3]) / 2, [0, 0, 0.12])
    assert np.isclose(np.linalg.norm(a[:3, 3] - b[:3, 3]), 0.05)
    # Each looks at the other, leaning by the same angle back from the tips.
    assert np.allclose(a[:3, 2], [0, np.cos(0.1), -np.sin(0.1)]) and np.allclose(b[:3, 2], [0, -np.cos(0.1), -np.sin(0.1)])  # fmt: skip
    assert np.allclose(np.linalg.det(np.stack([a, b])[:, :3, :3]), 1)


@pytest.mark.parametrize(
    ("change", "says"),
    [
        (lambda b: b.update(format=2), "format must be 1"),
        (lambda b: b.update(depth_from="guess"), "depth_from must be one of"),
        (lambda b: b.update(up="sideways"), "up must be one of"),
        (lambda b: b.update(extra=1), "extra"),
        (
            lambda b: b["cameras"]["wrist"].update(on="left"),
            "no gripper of the recording",
        ),  # fmt: skip
        (lambda b: b["cameras"]["head"].update(size=[4160, 3120]), r"head.size\[0\]"),
        (lambda b: b["cameras"]["head"]["K"][0].__setitem__(1, 3.0), "no pinhole's"),
        (lambda b: b["pictures"][0].update(camera="tail"), "none of the recording's"),
        (lambda b: b["pictures"][0]["cam2world"][0].__setitem__(0, 5.0), "no pose"),
        (lambda b: b.update(pictures=[]), "at least one"),
        (
            lambda b: b.update(holds=[{"gripper": "right", "from_s": 2, "to_s": 1}]),
            "ends before it begins",
        ),  # fmt: skip
        (
            lambda b: b.update(holds=[{"gripper": "right", "from_s": 90, "to_s": 95}]),
            r"holds\[0\] is from 90 to 95 s, and the recording from 0 to 4 s",
        ),  # fmt: skip
        (
            lambda b: b["grippers"]["right"]["pads"].update(along=[0, 1, 0]),
            "square to each other",
        ),  # fmt: skip
        (lambda b: b["grippers"]["right"].update(track="../right.npz"), "right.npz"),
        (
            lambda b: b["grippers"]["right"].update(force_from="guess"),
            "force_from must be",
        ),
    ],
)
def test_a_recording_that_is_none_is_refused_by_name(tmp_path, change, says):
    made.make(tmp_path, before=1, after=0)
    with pytest.raises(SpecError, match=says):
        rewritten(tmp_path, change)


def test_a_hold_goes_no_further_than_the_recording(tmp_path):
    made.make(tmp_path, before=1, after=0)
    noted = [{"gripper": "right", "from_s": -3, "to_s": 1.5}, {"gripper": "right", "from_s": 2, "to_s": 1e5}]  # fmt: skip
    rewritten(tmp_path, lambda b: b.update(holds=noted))
    rec = capture.Recording.load(tmp_path)
    assert capture.span(rec) == (0.0, 4.0)
    assert [(h.from_s, h.to_s) for h in rec.noted] == [(0.0, 1.5), (2.0, 4.0)]


def test_files_are_held_to_what_the_recording_says(tmp_path):
    rec, _ = made.make(tmp_path, before=2, after=0)
    one, two = rec.pictures
    np.save(tmp_path / one.depth, np.zeros((4, 4), np.float32))
    with pytest.raises(SpecError, match=r"pictures\[0\].depth must be floating point"):
        rec.depth(one)
    # A file that would be unpickled, one that promises more than it holds, one outside, one that is a link.
    np.save(tmp_path / one.depth, np.array([{}], dtype=object), allow_pickle=True)
    with pytest.raises(SpecError, match="no plain array"):
        rec.depth(one)
    raw = (tmp_path / two.depth).read_bytes()
    (tmp_path / two.depth).write_bytes(raw[:-8])
    with pytest.raises(SpecError, match="no plain array"):
        rec.depth(two)
    (tmp_path / two.image).unlink()
    (tmp_path / two.image).symlink_to(tmp_path / one.image)
    with pytest.raises(SpecError):
        rec.image(two)
    (tmp_path / one.image).write_bytes(b"\x89PNG nothing")
    with pytest.raises(SpecError, match=r"pictures\[0\].image is no PNG or JPEG"):
        rec.image(one)


def test_a_depth_of_millimetres(tmp_path):
    from PIL import Image

    made.make(tmp_path, before=1, after=0)
    mm = np.full((120, 160), 1234, np.uint16)
    mm[0] = 0
    Image.fromarray(mm).save(tmp_path / "d.png")
    path = tmp_path / capture.NAME
    body = json.loads(path.read_text())
    body["pictures"][0]["depth"] = "d.png"
    path.write_text(json.dumps(body))
    rec = capture.Recording.load(tmp_path)
    got = rec.depth(rec.pictures[0])
    assert got.dtype == np.float32 and np.isclose(got[5, 5], 1.234) and got[0, 0] == 0


# -- the things -------------------------------------------------------------------


def listed(*given) -> str:
    return json.dumps({"format": 1, "things": list(given)})


DRAWER = {
    "name": "drawer",
    "kind": "slide",
    "joint": {"origin": [0.4, 0, 0], "axis": [-1, 0, 0], "range": [0, 0.3]},
    "boards": [{"centre": [0.4, 0, 0], "size": [0.018, 0.4, 0.15]}],
}


def test_things():
    mug, slip, drawer, fork = things.parse(
        listed(
            {"name": "white_mug"},
            {
                "name": "slip",
                "prompt": "白色纸条",
                "kind": "sheet",
                "material": "paper",
            },  # fmt: skip
            DRAWER,
            {
                "name": "fork",
                "in": "drawer",
                "mass": 0.03,
                "rough": {
                    "centre": [0.5, 0, 0],
                    "size": [0.19, 0.03, 0.02],
                    "yaw": 1.0,
                },
            },  # fmt: skip
        )
    )
    assert (mug.prompt, mug.kind, mug.material, mug.density) == ("white mug", "free", "ceramic", 2300)  # fmt: skip
    assert slip.prompt == "白色纸条" and slip.friction == 0.5 and slip.movable
    assert drawer.joint.range == (0, 0.3) and not drawer.movable
    assert (fork.inside, fork.material, fork.mass) == ("drawer", "metal", 0.03)
    corners = fork.rough.corners()
    assert np.allclose(corners.mean(0), [0.5, 0, 0]) and np.isclose(np.ptp(corners[:, 2]), 0.02)  # fmt: skip
    assert things.material_of("glass bottle") == "glass"
    assert things.material_of("thing") == "other"
    assert things.material_of("canopy") == "other"
    # A can of 330 ml weighs what is in it, not what as much metal would.
    assert things.material_of("soda can") == things.material_of("steel can") == "tin" and things.MATERIALS["tin"][0] == 1000  # fmt: skip
    assert [things.Thing("a", w, material=things.material_of(w)).clear for w in ("lab flask", "clear bottle", "test_tube", "bottle")] == [True, True, True, False]  # fmt: skip


@pytest.mark.parametrize(
    ("given", "says"),
    [
        ([{"name": "a"}, {"name": "a"}], "a name twice"),
        ([{"name": "A"}], "name"),
        ([{"name": "a", "kind": "soft"}], "kind must be one of"),
        ([{"name": "a", "kind": "hinge"}], "has a joint and boards"),
        ([{**DRAWER, "boards": []}], "1 to 32 boards"),
        ([{"name": "a", "material": "lava"}], "material must be one of"),
        ([{"name": "a", "in": "b"}], "must name a hinge or a slide"),
        ([{**DRAWER, "joint": {**DRAWER["joint"], "axis": [1, 1, 0]}}], "unit length"),
        (
            [{**DRAWER, "joint": {**DRAWER["joint"], "range": [0.1, 0.3]}}],
            "must hold 0",
        ),  # fmt: skip
        ([{"name": "a", "prompt": "\u0000"}], "printable"),
        ([], "1 to 250 things"),
    ],
)
def test_a_list_of_things_that_is_none_is_refused_by_name(given, says):
    with pytest.raises(SpecError, match=says):
        things.parse(listed(*given))


# -- the holds --------------------------------------------------------------------


def test_the_holds_of_the_recording(tmp_path):
    rec, _ = made.make(tmp_path, before=1, after=0)
    (h,) = holds.of(rec)
    assert h.gripper == "right" and abs(h.from_s - made.FROM_S) < 0.03 and abs(h.to_s - made.TO_S) < 0.03  # fmt: skip
    assert holds.touched(rec.grippers["right"], h) > 0.95
    given = [{"gripper": "right", "from_s": 1.5, "to_s": 2.0, "thing": "can"}]
    rec, _ = made.make(tmp_path / "noted", before=1, after=0, force=False, holds=given)
    assert holds.of(rec) == [capture.Hold("right", 1.5, 2.0, "can")]
    rec, _ = made.make(tmp_path / "numb", before=1, after=0, force=False)
    assert holds.of(rec) == []


def signal(*parts, dt=0.02):
    """Force and opening of ``(seconds, newtons, metres)``, one after the other."""
    return tuple(np.concatenate([np.full(round(s / dt), float(p[k])) for s, *p in parts]) for k in (0, 1))  # fmt: skip


def spans(force, width, dt=0.02):
    return [(round(a * dt, 2), round(b * dt, 2)) for a, b in holds.runs(holds.held(force, width, dt))]  # fmt: skip


def test_a_light_touch_stays_a_hold_until_the_jaw_opens():
    f, w = signal((1, 0, 0.10), (0.5, 3, 0.04), (2, 0, 0.041), (1, 0, 0.10))
    assert spans(f, w) == [(1.0, 3.5)]
    # Shut on nothing, or on something thin, the pads alone decide; and so with the jaw wide open.
    f, w = signal((1, 0, 0.10), (0.5, 3, 0.002), (2, 0, 0.002), (1, 0, 0.10))
    assert spans(f, w) == [(1.0, 1.5)]
    f, w = signal((1, 0, 0.10), (0.5, 3, 0.095), (2, 0, 0.095), (1, 0, 0.02))
    assert spans(f, w) == [(1.0, 1.5)]
    # A jaw that closes on goes tighter than what it had.
    f, w = signal((1, 0, 0.10), (0.5, 3, 0.04), (0.5, 0, 0.041), (1, 0, 0.02))
    assert spans(f, w) == [(1.0, 2.0)]


def test_a_jaw_that_closes_on_what_was_a_hold_has_it_no_more():
    # A fitting is let go lying along the jaw, 29 mm, and the fingers close to 23 beside it; then they take it across, 16 mm.
    f, w = signal((1, 0, 0.05), (1, 3, 0.029), (0.3, 0, 0.029), (1, 0, 0.023), (1, 3, 0.016), (1, 0, 0.05))  # fmt: skip
    assert spans(f, w) == [(1.0, 2.3), (3.3, 4.3)]
    # What gives a little under a touch that sinks is held on.
    f, w = signal((1, 0, 0.05), (1, 3, 0.029), (1, 0, 0.026), (1, 0, 0.05))
    assert spans(f, w) == [(1.0, 3.0)]


def test_pads_that_only_look_pressed_have_let_go_when_the_jaw_opens():
    t = np.arange(0, 6, 0.02)
    # Shut on a cup of 40 mm that gives a little, open at 2.5 s, shut at 4 s on a stick of 15 mm; the pads look pressed throughout.
    width = np.interp(t, [0, 0.8, 1.0, 2.5, 2.8, 3.6, 4.0, 6.0], [0.08, 0.08, 0.040, 0.044, 0.08, 0.08, 0.015, 0.015])  # fmt: skip
    force = np.where(t > 1.0, 1.0, 0.0)
    seen = holds.held(force, width, 0.02, seen=True)
    cup, stick = [(t[a], t[b - 1]) for a, b in holds.runs(seen)]
    assert cup == pytest.approx((1.02, 2.52), abs=0.04)
    assert stick == pytest.approx((4.0, 5.98), abs=0.06)
    # So with a sensor whose zero has wandered, when the jaw stands as wide as that.
    felt = holds.held(force, width, 0.02)
    assert len(holds.runs(felt)) == 2 and np.abs(felt.astype(int) - seen).sum() < 4
    # A thing that is turned between the pads pushes them 20 mm apart: the force goes on, and it is held.
    turned = np.interp(t, [0, 0.8, 1.0, 2.5, 2.8, 6.0], [0.08, 0.08, 0.04, 0.04, 0.06, 0.06])  # fmt: skip
    ((a, b),) = holds.runs(holds.held(force, turned, 0.02))
    assert t[a] == pytest.approx(1.02) and b == len(t)
    # The force falls as they open, though not to nothing: it was let go.
    falls = np.where(t > 2.55, 0.4, force)
    ((a, b),) = holds.runs(holds.held(falls, turned, 0.02))
    assert t[b - 1] == pytest.approx(2.52, abs=0.06)
    assert len(holds.runs(holds.held(force, turned, 0.02, seen=True))) == 1
    # A gap that would be one on a sensor is a flicker in a picture.
    blink = np.where((t > 1.4) & (t < 1.6), 0.0, force)
    assert len(holds.runs(holds.loaded(blink, 0.02, holds.FLICKER))) == 1
    assert len(holds.runs(holds.loaded(blink, 0.02))) == 2


def test_blinks_are_no_holds_and_no_gaps():
    f, w = signal((1, 0, 0.10), (0.04, 3, 0.04), (1, 0, 0.10))
    assert spans(f, w) == []
    f, w = signal((1, 0, 0.10), (1, 3, 0.004), (0.06, 0, 0.004), (1, 3, 0.004), (1, 0, 0.1))  # fmt: skip
    assert spans(f, w) == [(1.0, 3.06)]
    # Half a second without load and the jaw where it was: one hold; opened in between: two.
    f, w = signal((1, 0, 0.10), (1, 3, 0.004), (0.5, 0, 0.004), (1, 3, 0.004), (1, 0, 0.1))  # fmt: skip
    assert spans(f, w) == [(1.0, 3.5)]
    f, w = signal((1, 0, 0.10), (1, 3, 0.02), (0.5, 0, 0.05), (1, 3, 0.02), (1, 0, 0.1))
    assert spans(f, w) == [(1.0, 2.0), (2.5, 3.5)]
    # A force between the two limits keeps what was.
    f, w = signal((1, 0.15, 0.10), (1, 3, 0.004), (1, 0.15, 0.004), (1, 0, 0.1))
    assert spans(f, w) == [(1.0, 3.0)]


# -- depth pictures of a mesh --------------------------------------------------------


@pytest.mark.parametrize("mesh", [cylinder_mesh(0.04, 0.1), box_mesh((0.1, 0.06, 0.08))])  # fmt: skip
def test_the_drawn_depth_is_the_ray_cast_one(mesh):
    where = pose((0, 0, 0.05), (20, 30, 40))
    view, _ = scene_view([("thing", mesh, where, (9, 9, 9))], (0.4, 0.3, 0.4), (0, 0, 0.05), size=(120, 160), focal=150)  # fmt: skip
    p = rigid.put(rigid.inverse(view.T) @ where, mesh[0])
    (got,) = render.drawer("cpu").depths(p[None], mesh[1], view.K[None], (160, 120))
    both = (got > 0) & (view.depth > 0)
    assert both.sum() > 300 and ((got > 0) != (view.depth > 0)).sum() <= 2
    assert np.abs(got - view.depth)[both].max() < 1e-6


def test_drawing_what_is_partly_outside_or_behind():
    v, f = box_mesh((1.0, 1.0, 0.1), (0, 0, 1.0))
    K = np.array([[100.0, 0, 31.5], [0, 100, 23.5], [0, 0, 1]])
    (got,) = render.Cpu().depths(v[None], f, K[None], (64, 48))
    assert np.allclose(got, 0.95)
    (got,) = render.Cpu().depths(v[None] - [0, 0, 2.0], f, K[None], (64, 48))
    assert not got.any()
    d, face = render.draw(render.in_pixels(v, K), f, (64, 48))
    assert set(np.unique(face)) <= set(range(len(f))) and np.allclose(d, 0.95)
    with pytest.raises(ValueError, match="cpu or cuda"):
        render.drawer("tpu")
