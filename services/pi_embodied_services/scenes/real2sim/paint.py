"""A mesh's picture (``infra/real2sim``): its surface laid out flat, and coloured from the pictures that show it.

:func:`laid_out` takes a surface apart into charts, each of triangles that face about one of the six ways along the axes,
and packs them into a square. :func:`painted` gives every pixel of that square the colour the recording's pictures have at its
place: each picture is brought to the tone of those before it, the one that looks at a place most squarely and from nearest
counts most, and one that differs from the others there (a shadow, a finger) hardly at all. What no picture shows keeps the
mesh's own colour, brought to the same tone, or takes the colour around it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from pi_embodied_services.scenes import picture
from pi_embodied_services.scenes.mesh import Mesh
from pi_embodied_services.scenes.real2sim import render, rigid
from pi_embodied_services.scenes.spec import SpecError

#: Pixels left free around a chart, so that nothing of its neighbour is seen at its edge.
MARGIN = 2
#: The ways a chart can face, and the two axes it then lies along.
_WAYS = np.concatenate([np.eye(3), -np.eye(3)])
_ALONG = np.array([[1, 2], [0, 2], [0, 1]] * 2)
#: How often what lies under another part of its own chart, this many pixels or more, is made a chart of its own.
_LAYERS, APART = 4, 4.0
#: A picture shows a place when it looks at its front no more slanted than this (cosine).
SQUARE = 0.25
#: Grey levels by which a picture may differ from the others at a place before it counts less there.
ODD = 18.0
#: Places both of two pictures must show before one is brought to the other's tone, and how much that may change it.
BOTH, GAIN = 200, (0.5, 2.0)
#: Places looked at to put the pictures in order.
_SOME = 60_000


@dataclass(frozen=True)
class Sheet:
    """A mesh laid out in a square of ``side`` pixels."""

    side: int
    #: The corners: each is there once for every chart it is in. ``of`` is its number in the mesh it comes from.
    vertices: np.ndarray
    faces: np.ndarray
    of: np.ndarray
    #: Column and row of each corner, in pixels, whole numbers at the middle of one.
    at: np.ndarray
    #: The pixels that show the mesh: row and column (T, 2), the triangle, and the shares of its three corners.
    cells: np.ndarray
    face: np.ndarray
    shares: np.ndarray

    def blended(self, values: np.ndarray) -> np.ndarray:
        """The corners' values (N, K) at the pixels."""
        corners = self.faces[self.face]
        return sum(values[corners[:, k]] * self.shares[:, k, None] for k in range(3))

    def mesh(self) -> Mesh:
        """The mesh with its texture coordinates."""
        uv = (self.at + 0.5) / self.side
        return Mesh(self.vertices.astype(np.float32), self.faces, uv.astype(np.float32))


@dataclass(frozen=True)
class Photo:
    """A picture a surface is coloured from."""

    rgb: np.ndarray
    #: The pixels that show the surface and nothing in front of it.
    shows: np.ndarray
    K: np.ndarray
    #: The mesh's frame from the camera.
    camera: np.ndarray
    #: How far the surface is in each pixel (m), 0 where nobody knows, and how far off that may be: metres, and metres
    #: for each metre of it.
    depth: np.ndarray
    off: tuple[float, float]
    #: How much it counts, and whether the others can be brought to its tone.
    worth: float = 1.0
    leads: bool = True


# ---------------------------------------------------------------------------
# Laying a surface out


def _neighbours(faces: np.ndarray) -> np.ndarray:
    """The pairs of triangles (E, 2) that share an edge."""
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    key = edges[:, 0].astype(np.int64) * (int(faces.max()) + 1) + edges[:, 1]
    order = np.argsort(key, kind="stable")
    same = key[order][1:] == key[order][:-1]
    whose = order // 3
    return np.stack([whose[:-1][same], whose[1:][same]], axis=1)


def _together(pairs: np.ndarray, *alike: np.ndarray) -> np.ndarray:
    """The number of the chart each triangle is in: neighbours that are alike are in one."""
    n = len(alike[0])
    same = np.logical_and.reduce([a[pairs[:, 0]] == a[pairs[:, 1]] for a in alike])
    a, b = pairs[same].T
    return connected_components(coo_array((np.ones(len(a)), (a, b)), (n, n)), directed=False)[1]  # fmt: skip


def _facing(corners: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """Which of the six ways each triangle faces. One that stands alone among others takes theirs where it can."""
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-30)[:, None]
    fits = normal @ _WAYS.T
    way = fits.argmax(axis=1)
    for _ in range(3):
        around = np.zeros_like(fits)
        np.add.at(around, (pairs[:, 0], way[pairs[:, 1]]), 0.25)
        np.add.at(around, (pairs[:, 1], way[pairs[:, 0]]), 0.25)
        way = np.where(fits > 0.3, fits + around, fits - 9).argmax(axis=1)
    return way


def _packed(sizes: np.ndarray, side: int) -> np.ndarray | None:
    """Where each box (C, 2; width, height) lies in a square, in rows from the tallest to the lowest; None when they do not
    all go in."""
    out = np.zeros_like(sizes)
    x = y = high = 0
    if sizes.max() > side:
        return None
    for c in np.lexsort((-sizes[:, 0], -sizes[:, 1])).tolist():
        w, h = sizes[c].tolist()
        if x + w > side:
            x, y, high = 0, y + high, 0
        if not high:
            high = h
        if y + h > side:
            return None
        out[c] = x, y
        x += w
    return out


def _boxes(
    flat: np.ndarray, chart: np.ndarray, side: int
) -> tuple[np.ndarray, float] | None:
    """The corners of all charts in pixels, as large as goes into the square, and the pixels of a metre; None when there are
    too many of them."""
    n = int(chart.max()) + 1
    low, high = np.full((n, 2), np.inf), np.full((n, 2), -np.inf)
    np.minimum.at(low, chart, flat)
    np.maximum.at(high, chart, flat)
    size = high - low
    # A tall one is laid down.
    lay = size[:, 1] > size[:, 0]
    size[lay] = size[lay][:, ::-1]
    own = flat - low[chart]
    own[lay[chart]] = own[lay[chart]][:, ::-1]
    edge = 1 + 2 * MARGIN
    scale = side / max(float(np.sqrt(size.prod(axis=1).sum())), float(size.max()), 1e-9)
    # The charts' margins alone may fill it.
    while n * edge**2 < 0.9 * side**2:
        at = _packed(np.ceil(size * scale).astype(int) + edge, side)
        if at is not None:
            return own * scale + at[chart] + MARGIN, scale
        scale *= 0.94
    return None


def laid_out(vertices: np.ndarray, faces: np.ndarray, side: int) -> Sheet:
    """The mesh in a square of ``side`` pixels, or of the next larger one that has room for its charts."""
    v = np.asarray(vertices, dtype=np.float64)
    pairs = _neighbours(faces)
    way = _facing(v[faces], pairs)
    layer = np.zeros(len(faces), int)
    for turn in range(_LAYERS + 1):
        chart = _together(pairs, way, layer)
        # A corner is there once in each chart.
        both, index = np.unique(np.stack([np.repeat(chart, 3), faces.ravel()], axis=1), axis=0, return_inverse=True)  # fmt: skip
        split, of = index.reshape(-1, 3), both[:, 1]
        facing = np.zeros(len(both), int)
        facing[split] = way[:, None]
        flat = np.take_along_axis(v[of], _ALONG[facing], axis=1)
        while (boxes := _boxes(flat, both[:, 0], side)) is None:
            side *= 2
            if side > picture.MAX_SIDE:
                raise SpecError(f"a mesh of {both[-1, 0] + 1} charts has no room in a picture of {picture.MAX_SIDE} pixels")  # fmt: skip
        at, scale = boxes
        # Of what a chart has twice at one place, the outer one is seen, and the other gets a chart of its own.
        inward = -np.einsum("nk,nk->n", v[of], _WAYS[facing])
        places = np.column_stack([at, inward])
        depth, face = render.draw(places, split, (side, side), parallel=True)
        col, row, own = places[split].mean(axis=1).T
        under = depth[np.rint(row).astype(int), np.rint(col).astype(int)] < own - APART / scale  # fmt: skip
        if turn == _LAYERS or not under.any():
            break
        layer[under] += 1
    cells = np.argwhere(face >= 0)
    which = face[face >= 0]
    p = cells[:, ::-1] - at[split[which, 0]]
    e, f = (at[split[which, k]] - at[split[which, 0]] for k in (1, 2))
    twice = e[:, 0] * f[:, 1] - f[:, 0] * e[:, 1]
    s = (p[:, 0] * f[:, 1] - f[:, 0] * p[:, 1]) / twice
    t = (e[:, 0] * p[:, 1] - p[:, 0] * e[:, 1]) / twice
    return Sheet(side, v[of], split, of, at, cells, which, np.stack([1 - s - t, s, t], axis=1))  # fmt: skip


# ---------------------------------------------------------------------------
# Colouring it


def normals(sheet: Sheet) -> np.ndarray:
    """The normal at every pixel, rounded over the mesh's edges."""
    n = int(sheet.of.max()) + 1
    corners = sheet.vertices[sheet.faces]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    whole = np.zeros((n, 3))
    for k in range(3):
        np.add.at(whole, sheet.of[sheet.faces[:, k]], normal)
    out = sheet.blended(whole[sheet.of] / np.maximum(np.linalg.norm(whole[sheet.of], axis=1), 1e-30)[:, None])  # fmt: skip
    return out / np.maximum(np.linalg.norm(out, axis=1), 1e-30)[:, None]


def look(photo: Photo, at: np.ndarray, normal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """Of places on the surface: which of them a picture shows, their colours there (0 to 255), and how much these count."""
    p = render.in_pixels(rigid.put(rigid.inverse(photo.camera), at), photo.K)
    h, w = photo.shows.shape
    rows = np.flatnonzero((p[:, 2] > 0.02) & (p[:, 0] > 1) & (p[:, 1] > 1) & (p[:, 0] < w - 2) & (p[:, 1] < h - 2))  # fmt: skip
    col, row, z = p[rows].T
    i, j = np.rint(row).astype(int), np.rint(col).astype(int)
    read = photo.depth[i, j]
    toward = photo.camera[:3, 3] - at[rows]
    square = np.einsum("nk,nk->n", toward, normal[rows]) / np.maximum(np.linalg.norm(toward, axis=1), 1e-9)  # fmt: skip
    ok = photo.shows[i, j] & (square > SQUARE)
    ok &= (read <= 0) | (np.abs(read - z) < photo.off[0] + photo.off[1] * z)
    rows, col, row, z = rows[ok], col[ok], row[ok], z[ok]
    weight = square[ok] ** 3 * photo.K[0, 0] / np.maximum(z, 0.05) * photo.worth
    i, j = np.floor(row).astype(int), np.floor(col).astype(int)
    s, t = (row - i)[:, None], (col - j)[:, None]
    rgb = photo.rgb
    colour = (1 - s) * ((1 - t) * rgb[i, j] + t * rgb[i, j + 1]) + s * ((1 - t) * rgb[i + 1, j] + t * rgb[i + 1, j + 1])  # fmt: skip
    return rows, colour, weight


def _filled(rgb: np.ndarray, known: np.ndarray) -> np.ndarray:
    """A picture whose unknown pixels take the colour around them: the average of the next coarser picture."""
    if known.all() or not known.any():
        return rgb
    h, w = known.shape
    wide = np.pad(known, ((0, h % 2), (0, w % 2)))
    n = wide.reshape(wide.shape[0] // 2, 2, wide.shape[1] // 2, 2).sum(axis=(1, 3))
    sums = np.pad(np.where(known[..., None], rgb, 0.0), ((0, h % 2), (0, w % 2), (0, 0)))  # fmt: skip
    half = sums.reshape(*n.shape[:1], 2, n.shape[1], 2, 3).sum(axis=(1, 3)) / np.maximum(n, 1)[..., None]  # fmt: skip
    coarse = _filled(half, n > 0).repeat(2, axis=0).repeat(2, axis=1)
    soft = ndimage.uniform_filter(coarse, (3, 3, 0), mode="nearest")[:h, :w]
    return np.where(known[..., None], rgb, soft)


def _in_order(photos: list[Photo], at: np.ndarray, normal: np.ndarray) -> list[Photo]:
    """The pictures that show something of the surface: first the one that shows most of it and can lead, then the
    others by how much they show."""
    step = max(len(at) // _SOME, 1)
    much = [float(look(p, at[::step], normal[::step])[2].sum()) for p in photos]
    leader = max((k for k, p in enumerate(photos) if p.leads), key=lambda k: much[k], default=None)  # fmt: skip
    order = sorted(range(len(photos)), key=lambda k: (k != leader, -much[k]))
    return [photos[k] for k in order if much[k] > 0]


def painted(sheet: Sheet, photos: list[Photo], own: np.ndarray | None = None, *, mixed: bool = True) -> tuple[np.ndarray, float]:  # fmt: skip
    """The sheet's picture (side, side, 3; uint8), and the share of the surface that is coloured from the photos. ``own`` are
    the colours of the mesh's corners (N, 3; 0 to 255), NaN where it has none. Without ``mixed`` every place has the
    colour of the first of the photos that shows it: for a surface that is not where they saw it, on which two of them
    would show everything twice."""
    at = sheet.blended(sheet.vertices)
    normal = normals(sheet)
    if mixed:
        photos = _in_order(photos, at, normal)
    # What they say together, each as much as the other, or the one that looks most squarely would outvote two that agree.
    total, count = np.zeros((len(at), 3)), np.zeros(len(at))
    gains = []
    for photo in photos:
        rows, colour, _ = look(photo, at, normal)
        both = count[rows] > 0
        gain = np.ones(3)
        if both.sum() > BOTH:
            there = total[rows[both]] / count[rows[both], None]
            gain = np.clip(np.median((there + 5) / (colour[both] + 5), axis=0), *GAIN)
        gains.append(gain)
        if not mixed:
            rows, colour = rows[~both], colour[~both]
        total[rows] += colour * gain
        count[rows] += 1
    seen = count > 0
    first = total / np.maximum(count, 1)[:, None]
    # Then the best of those that are not far from that counts nearly alone.
    total, weight = np.zeros_like(total), np.zeros(len(at))
    for photo, gain in zip(photos, gains) if mixed else ():
        rows, colour, w = look(photo, at, normal)
        colour = colour * gain
        odd = colour.mean(axis=1) - first[rows].mean(axis=1)
        w = w**4 * np.exp(-0.5 * (odd / ODD) ** 2)
        total[rows] += colour * w[:, None]
        weight[rows] += w
    sure = weight > 0
    colour = np.where(sure[:, None], total / np.where(sure, weight, 1.0)[:, None], first)  # fmt: skip
    known = seen.copy()
    if own is not None:
        base = sheet.blended(np.asarray(own, dtype=np.float64)[sheet.of])
        there = np.isfinite(base).all(axis=1)
        base = _in_tone(base, there, colour, seen)
        colour, known = np.where((there & ~seen)[:, None], base, colour), there | seen
    out = np.zeros((sheet.side, sheet.side, 3))
    marked = np.zeros((sheet.side, sheet.side), bool)
    out[tuple(sheet.cells.T)], marked[tuple(sheet.cells.T)] = colour, known
    if not known.any():
        out[:], marked[:] = 160.0, True
    out = np.rint(np.clip(_filled(out, marked), 0, 255)).astype(np.uint8)
    return out, float(seen.mean()) if len(seen) else 0.0


def _in_tone(own: np.ndarray, there: np.ndarray, colour: np.ndarray, seen: np.ndarray) -> np.ndarray:  # fmt: skip
    """The mesh's own colours as the pictures have them: by the affine map that fits where both are known."""
    both = there & seen
    if both.sum() <= 300:
        return own
    a, b = np.column_stack([own[both] / 255, np.ones(both.sum())]), colour[both] / 255
    # Near to no change, for what little the seen part says of the rest.
    ridge = 30.0
    square = a.T @ a + ridge * np.diag([1.0, 1.0, 1.0, 0.1])
    way = np.linalg.solve(square, a.T @ b + ridge * np.eye(4, 3))
    return np.column_stack([own / 255, np.ones(len(own))]) @ way * 255
