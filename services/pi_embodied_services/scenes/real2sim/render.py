"""Triangles as a camera sees them (``infra/real2sim``): the nearest depth of every pixel.

:class:`Cpu` is a z-buffer in numpy, and what the tests run. :class:`Cuda` gives the same through nvdiffrast, some
fifty times faster, where torch and a CUDA GPU are; nvdiffrast is under the NVIDIA Source Code License, which allows
non-commercial use only, so nothing needs it. A pixel is covered when its centre is, and (0, 0) is the centre of the
first one.
"""

from __future__ import annotations

import numpy as np

#: Nothing nearer than this is drawn (m).
NEAREST = 0.01
#: Pixels looked at in one go.
_AT_ONCE = 4_000_000


def in_pixels(points: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Points of the camera's frame (..., 3) as column, row and depth."""
    z = points[..., 2]
    safe = np.where(np.abs(z) > 1e-9, z, 1e-9)
    return np.stack(
        [
            K[..., 0, 0, None] * points[..., 0] / safe + K[..., 0, 2, None],
            K[..., 1, 1, None] * points[..., 1] / safe + K[..., 1, 2, None],
            z,
        ],
        axis=-1,
    )


def draw(points: np.ndarray, faces: np.ndarray, size: tuple[int, int], parallel: bool = False) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """The nearest depth of each pixel (H, W; infinity where nothing is) and the triangle there (-1). ``points`` are
    column, row and depth (N, 3); with ``parallel`` rays a depth may be any number."""
    w, h = size
    depth = np.full(w * h, np.inf)
    face = np.full(w * h, -1, dtype=np.int64)
    corners = points[faces]
    x, y, z = corners[..., 0], corners[..., 1], corners[..., 2]
    area = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])  # fmt: skip
    # The whole pixels in each triangle's box, clipped to the picture before they are numbers of a small type.
    left, right = np.ceil(np.clip(x.min(1), 0, w)), np.floor(np.clip(x.max(1), -1, w - 1))  # fmt: skip
    top, bottom = np.ceil(np.clip(y.min(1), 0, h)), np.floor(np.clip(y.max(1), -1, h - 1))  # fmt: skip
    wide, tall = np.maximum(right - left + 1, 0), np.maximum(bottom - top + 1, 0)
    count = (wide * tall).astype(np.int64)
    count[~(np.abs(area) > 1e-12)] = 0
    if not parallel:
        count[(z <= NEAREST).any(1)] = 0
    kept = np.flatnonzero(count)
    if not len(kept):
        return depth.reshape(h, w), face.reshape(h, w)
    ends = np.cumsum(count[kept])
    for part in np.split(kept, np.unique(np.searchsorted(ends, np.arange(_AT_ONCE, ends[-1], _AT_ONCE)))):  # fmt: skip
        n = count[part]
        t = np.repeat(part, n)
        k = np.arange(len(t)) - np.repeat(np.cumsum(n) - n, n)
        col = left[t] + k % wide[t]
        row = top[t] + k // wide[t]
        # The shares of the second and the third corner.
        dx, dy = col - x[t, 0], row - y[t, 0]
        b = (dx * (y[t, 2] - y[t, 0]) - (x[t, 2] - x[t, 0]) * dy) / area[t]
        c = ((x[t, 1] - x[t, 0]) * dy - dx * (y[t, 1] - y[t, 0])) / area[t]
        on = (b >= 0) & (c >= 0) & (b + c <= 1)
        t, b, c = t[on], b[on], c[on]
        at = (row[on] * w + col[on]).astype(np.int64)
        if parallel:
            d = (1 - b - c) * z[t, 0] + b * z[t, 1] + c * z[t, 2]
        else:
            d = 1 / ((1 - b - c) / z[t, 0] + b / z[t, 1] + c / z[t, 2])
        np.minimum.at(depth, at, d)
        first = d == depth[at]
        face[at[first]] = t[first]
    return depth.reshape(h, w), face.reshape(h, w)


def ahead(points: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """The triangles of a camera's frame, with what is behind it or too near cut off, and which each was."""
    near = 1.01 * NEAREST
    front = points[faces, 2] > near
    count = front.sum(axis=1)
    out, kept, was, n = [points], [faces[count == 3]], [np.flatnonzero(count == 3)], len(points)  # fmt: skip
    for inside in (1, 2):
        rows = faces[count == inside]
        if not len(rows):
            continue
        # The corner that is alone on its side of the plane, and the two others in turn.
        alone = (front[count == inside] == (inside == 1)).argmax(axis=1)
        a, b, c = (rows[np.arange(len(rows)), (alone + k) % 3] for k in range(3))
        for q in (b, c):
            share = (near - points[a, 2]) / (points[q, 2] - points[a, 2])
            cut = points[a] + share[:, None] * (points[q] - points[a])
            cut[:, 2] = near
            out.append(cut)
        ab = n + np.arange(len(rows))
        ac = ab + len(rows)
        n += 2 * len(rows)
        kept += [np.stack(t, axis=1) for t in ([(a, ab, ac)] if inside == 1 else [(ab, b, c), (ab, c, ac)])]  # fmt: skip
        was += inside * [np.flatnonzero(count == inside)]
    return np.concatenate(out), np.concatenate(kept), np.concatenate(was)


class Cpu:
    """Depth pictures, one after another."""

    def views(self, points: np.ndarray, faces: np.ndarray, K: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        """A mesh in each of B pictures: its depth (B, H, W; 0 where it is not) and the triangle there (-1). ``points``
        (B, N, 3) are its corners in each camera's frame."""
        out = np.zeros((len(points), size[1], size[0]), np.float32)
        which = np.full(out.shape, -1, dtype=np.int32)
        for i, p in enumerate(points):
            if (p[:, 2] <= NEAREST).any():
                p, f, was = ahead(p, faces)
            else:
                f, was = faces, None
            got, face = draw(in_pixels(p, K[i]), f, size)
            hit = face >= 0
            out[i][hit] = got[hit]
            which[i][hit] = face[hit] if was is None else was[face[hit]]
        return out, which

    def depths(self, points: np.ndarray, faces: np.ndarray, K: np.ndarray, size: tuple[int, int]) -> np.ndarray:  # fmt: skip
        """The depths alone."""
        return self.views(points, faces, K, size)[0]


class Cuda(Cpu):
    """The same on a GPU, all at once."""

    def __init__(self) -> None:
        try:
            import nvdiffrast.torch as dr
            import torch
        except ImportError:
            raise ImportError(
                "drawing on a GPU needs torch and nvdiffrast (services/setup.sh sam3d; nvdiffrast is for "
                "non-commercial use); --device cpu needs neither"
            ) from None
        self.torch, self.dr = torch, dr
        self.context = dr.RasterizeCudaContext()

    def views(self, points: np.ndarray, faces: np.ndarray, K: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        torch, (w, h), far = self.torch, size, 100.0
        p = torch.as_tensor(points, dtype=torch.float32, device="cuda")
        k = torch.as_tensor(K, dtype=torch.float32, device="cuda")[:, None]
        z = p[..., 2]
        # A pixel's centre is a whole number here and a half in clip space.
        clip = torch.stack(
            [
                (k[..., 0, 0] * p[..., 0] + (k[..., 0, 2] + 0.5) * z) * 2 / w - z,
                (k[..., 1, 1] * p[..., 1] + (k[..., 1, 2] + 0.5) * z) * 2 / h - z,
                ((far + NEAREST) * z - 2 * far * NEAREST) / (far - NEAREST),
                z,
            ],
            dim=-1,
        )
        f = torch.as_tensor(
            np.ascontiguousarray(faces), dtype=torch.int32, device="cuda"
        )
        hit, _ = self.dr.rasterize(self.context, clip.contiguous(), f, (h, w))
        got, _ = self.dr.interpolate(z[..., None].contiguous(), hit, f)
        depth = torch.where(hit[..., 3] > 0, got[..., 0], 0.0)
        return depth.cpu().numpy(), hit[..., 3].int().cpu().numpy() - 1


def drawer(device: str):
    """What draws on ``cpu`` or ``cuda``."""
    if device not in ("cpu", "cuda"):
        raise ValueError(f"the device is cpu or cuda, not {device}")
    return Cuda() if device == "cuda" else Cpu()
