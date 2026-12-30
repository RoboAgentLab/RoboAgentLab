"""``infra/real2sim``: a mesh laid out flat, and coloured from pictures of it."""

from __future__ import annotations

import numpy as np
import pytest
from analytic_depth import box_mesh, cylinder_mesh, join, look_at

from pi_embodied_services.scenes import mesh
from pi_embodied_services.scenes.real2sim import paint, render, rigid
from pi_embodied_services.scenes.real2sim.paint import Photo
from pi_embodied_services.scenes.spec import SpecError

K = np.array([[300.0, 0, 159.5], [0, 300.0, 119.5], [0, 0, 1]])
SIZE = (320, 240)


def colour(at):
    """A colour for every place, which changes slowly."""
    return 128 + 90 * np.sin(at * [23, 31, 27] + [0.3, 1.1, 2.0])


def thing():
    v, f = join(box_mesh((0.10, 0.07, 0.05), (0, 0, 0.025)), cylinder_mesh(0.02, 0.06, 24))  # fmt: skip
    v[-50:] += [0, 0, 0.08]
    return v, f


def shoot(v, f, eye, gain=1.0, hidden=None, shadow=None):
    """A picture of the mesh, whose colour is that of its places."""
    camera = look_at(eye, (0, 0, 0.04))
    points = render.in_pixels(rigid.put(rigid.inverse(camera), v), K)
    depth, face = render.draw(points, f, SIZE)
    row, col = np.indices(face.shape)
    z = np.where(face >= 0, depth, 0.0)
    ray = np.stack([(col - K[0, 2]) / K[0, 0] * z, (row - K[1, 2]) / K[1, 1] * z, z], axis=-1)  # fmt: skip
    at = rigid.put(camera, ray)
    rgb = np.where((face >= 0)[..., None], colour(at) * gain, 40)
    if shadow is not None:
        rgb[(np.linalg.norm(at[..., :2] - shadow, axis=-1) < 0.02) & (face >= 0)] *= 0.4
    shows = face >= 0
    if hidden is not None:
        shows = shows & ~hidden
    return Photo(np.clip(np.rint(rgb), 0, 255).astype(np.uint8), shows, K, camera, z.astype(np.float32), (0.002, 0.0))  # fmt: skip


def eyes(n, far=0.35, high=0.22):
    a = np.arange(n) * 2 * np.pi / n
    return np.stack([far * np.cos(a), far * np.sin(a), np.full(n, high)], axis=1)


def off(sheet, rgb, photos):
    """How far the picture is from the true colours where some photo shows them, in grey levels."""
    at, normal = sheet.blended(sheet.vertices), paint.normals(sheet)
    seen = np.zeros(len(at), bool)
    for p in photos:
        seen[paint.look(p, at, normal)[0]] = True
    return np.abs(rgb[tuple(sheet.cells.T)][seen] - colour(at[seen])).max(axis=1)


def test_a_mesh_is_laid_out_without_one_place_twice():
    v, f = thing()
    sheet = paint.laid_out(v, f, 256)
    # Every triangle is there with its own corners, and every pixel shows a place on the triangle it says.
    assert np.array_equal(sheet.of[sheet.faces], f) and sheet.side == 256
    assert np.allclose(sheet.vertices, v[sheet.of])
    assert (sheet.shares > -1e-9).all() and np.allclose(sheet.shares.sum(axis=1), 1)
    assert np.allclose(sheet.blended(sheet.at), sheet.cells[:, ::-1], atol=1e-6)
    # No pixel is at another chart's edge, and most triangles show in some pixel.
    assert len(np.unique(sheet.cells, axis=0)) == len(sheet.cells) > 0.2 * 256**2
    assert len(np.unique(sheet.face)) > 0.9 * len(f)
    # The platform's own reader takes what is written of it.
    got = mesh.parse_seen(mesh.to_obj(sheet.mesh()))
    assert len(got.faces) == len(f) and got.uv.min() > 0 and got.uv.max() < 1


def test_what_lies_under_another_part_gets_a_place_of_its_own():
    # Two plates over each other, both facing up.
    plate = box_mesh((0.1, 0.1, 0.002))
    v, f = join(plate, (plate[0] + [0, 0, 0.03], plate[1]))
    sheet = paint.laid_out(v, f, 128)
    up = [k for k, t in enumerate(f) if np.cross(v[t[1]] - v[t[0]], v[t[2]] - v[t[0]])[2] > 1e-9]  # fmt: skip
    assert len(up) == 4 and set(up) <= set(sheet.face.tolist())


def test_too_many_charts_for_the_largest_picture_are_refused(monkeypatch):
    v, f = thing()
    monkeypatch.setattr(paint.picture, "MAX_SIDE", 16)
    with pytest.raises(SpecError, match="charts has no room in a picture of 16 pixels"):
        paint.laid_out(v, f, 8)


def test_a_mesh_takes_the_colours_of_the_pictures():
    v, f = thing()
    # Each picture in a light of its own; the tone of the one that shows most is the one all get.
    gains = [1.0, 0.8, 1.2, 0.9, 1.1, 0.85, 1.0, 0.95]
    photos = [shoot(v, f, e, g) for e, g in zip(eyes(8), gains)]
    photos[0] = Photo(**{**photos[0].__dict__, "worth": 3.0})
    sheet = paint.laid_out(v, f, 256)
    rgb, seen = paint.painted(sheet, photos)
    wrong = off(sheet, rgb, photos)
    assert rgb.shape == (256, 256, 3) and 0.6 < seen < 1
    assert np.median(wrong) < 1.5 and np.percentile(wrong, 95) < 5


def test_a_shadow_in_two_pictures_of_eight_is_not_painted():
    v, f = thing()
    photos = [shoot(v, f, e, shadow=(0.035, 0.0) if k in (0, 4) else None) for k, e in enumerate(eyes(8))]  # fmt: skip
    sheet = paint.laid_out(v, f, 256)
    rgb, _ = paint.painted(sheet, photos)
    wrong = off(sheet, rgb, photos)
    # What is left is where only one other picture shows the place: nobody can tell which of the two is right.
    assert np.percentile(wrong, 90) < 2 and (wrong > 12).mean() < 0.05


def test_what_no_picture_shows_keeps_its_own_colour_in_their_tone():
    v, f = thing()
    photos = [shoot(v, f, e) for e in eyes(6)[:2]]
    sheet = paint.laid_out(v, f, 256)
    # The mesh's own colours are the true ones, but darker.
    own = colour(v) * 0.7
    _, seen = paint.painted(sheet, photos)
    rgb, _ = paint.painted(sheet, photos, own)
    at = sheet.blended(sheet.vertices)
    under = at[:, 2] < 0.001
    assert 0.1 < seen < 0.6 and under.sum() > 500
    corner = np.array([own[k] for k in range(len(v)) if v[k, 2] < 1e-6]).mean()
    assert rgb[tuple(sheet.cells[under].T)].mean() > corner + 15
    # And without any picture they are what it has; without either it is grey.
    alone, none = paint.painted(sheet, [], own)
    assert none == 0 and np.abs(alone[tuple(sheet.cells.T)] - sheet.blended(own[sheet.of])).max() < 1  # fmt: skip
    assert (paint.painted(sheet, [])[0] == 160).all()


def test_unmixed_the_first_picture_that_shows_a_place_gives_its_colour():
    v, f = thing()
    first, second = shoot(v, f, (0.35, 0, 0.22)), shoot(v, f, (0, 0.35, 0.22))
    second = Photo(**{**second.__dict__, "rgb": np.full_like(second.rgb, 7)})
    sheet = paint.laid_out(v, f, 128)
    at, normal = sheet.blended(sheet.vertices), paint.normals(sheet)
    rows = [paint.look(p, at, normal)[0] for p in (first, second)]
    rgb, seen = paint.painted(sheet, [first, second], mixed=False)
    got = rgb[tuple(sheet.cells.T)]
    assert np.abs(got[rows[0]] - colour(at[rows[0]])).max(axis=1).mean() < 4
    only = np.setdiff1d(rows[1], rows[0])
    assert len(only) > 100 and np.ptp(got[only]) <= 30
    assert seen == pytest.approx(len(np.union1d(*rows)) / len(at))
