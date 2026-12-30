"""``infra/real2sim``: the surface of a field, and depth pictures fused into one."""

from __future__ import annotations

import numpy as np
import real2sim_recording as made

from pi_embodied_services.scenes.real2sim import grid


def signed_volume(v, f):
    a, b, c = (v[f[:, k]] for k in range(3))
    return np.einsum("nk,nk->n", a, np.cross(b, c)).sum() / 6


def test_the_surface_of_a_field():
    p = np.stack(np.meshgrid(*[np.arange(24)] * 3, indexing="ij"), -1) - 11.3
    v, f = grid.surface(np.linalg.norm(p, axis=-1) - 8)
    assert np.abs(np.linalg.norm(v - 11.3, axis=1) - 8).max() < 0.2
    assert np.isclose(signed_volume(v, f), 4 / 3 * np.pi * 8**3, rtol=0.02)
    # Closed: every edge has two triangles.
    edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    assert (np.unique(edges, axis=0, return_counts=True)[1] == 2).all()


def test_a_flat_field_gives_a_flat_surface_and_nothing_where_nothing_is_known():
    field = np.broadcast_to(np.arange(8.0) - 3.25, (6, 6, 8))
    v, f = grid.surface(field)
    assert np.allclose(v[:, 2], 3.25) and len(f) == 2 * 4 * 4
    known = np.ones(field.shape, bool)
    known[:3] = False
    v, _ = grid.surface(field, known)
    assert v[:, 0].min() > 3


def test_fused_pictures_are_the_surface_they_show(tmp_path):
    rec, _ = made.make(tmp_path, before=8, after=0, noise=0.002)
    fused = grid.Fusion(0.004, 0.02)
    for p in rec.pictures:
        depth = grid.without_flying(rec.depth(p), made.FOCAL)
        fused.add(depth, p.camera.K, p.cam2world, np.ones(depth.shape, np.float32), rec.image(p))  # fmt: skip
    v, f, rgb = fused.surface(1.5)
    # The board is flat and level, across the blocks' borders too.
    board = (np.hypot(*v[:, :2].T) > 0.2) & (np.abs(v[:, 2]) < 0.02)
    assert board.sum() > 4000 and np.percentile(np.abs(v[board, 2]), 99) < 0.003
    assert np.abs(rgb[board].astype(int) - (150, 120, 90)).max() < 30
    # The carton's top is at its height, faces up, and has its colour.
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    c = v[f].mean(1)
    top = (np.linalg.norm(c[:, :2] - made.CARTON_AT[:2, 3], axis=1) < 0.03) & (c[:, 2] > 0.04)  # fmt: skip
    assert top.sum() > 100 and np.abs(c[top, 2] - made.CARTON[2]).max() < 0.004
    whole = n[top].sum(0)
    assert (n[top, 2] >= 0).all() and whole[2] > 0.999 * np.linalg.norm(whole)
    assert np.abs(rgb[f[top, 0]].astype(int) - (40, 80, 200)).max() < 30
    # No hole in the board where nothing stands on it: an edge with one triangle is at the rim of what was seen.
    edges, count = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0, return_counts=True)  # fmt: skip
    rim = v[edges[count == 1]].mean(1)
    calm = (np.hypot(*rim[:, :2].T) > 0.2) & (np.hypot(*rim[:, :2].T) < 0.3)
    assert not calm.any()


def test_flying_pixels_go():
    depth = np.full((20, 30), 1.0, np.float32)
    depth[:, 15:] = 0.6
    depth[:, 14] = 0.8
    got = grid.without_flying(depth, 600.0)
    assert (got[:, 14] == 0).all() and (got[:, :12] == 1).all() and np.allclose(got[:, 15:], 0.6)  # fmt: skip
    # A slanted board goes away by a centimetre from pixel to pixel at a short focal length, and is no jump.
    slanted = np.broadcast_to(0.6 + 0.008 * np.arange(20.0)[:, None], (20, 30)).astype(
        np.float32
    )
    assert (grid.without_flying(slanted, 150.0) == slanted).all()
