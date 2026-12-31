"""The empty room between a gripper's fingers (``infra/real2sim``).

Asked for what a gripper has, or for something dark, SAM 3 also outlines the room between the fingers as if that were the thing: a
fitting of 3 cm became one of 23. In a picture of the gripper's own camera such an outline fills the room from finger to finger, lies in it for
the most part, and has the colours that are seen beside the fingers. A bottle can fill the room as well, but it does not look like the table.
What one sees through does: that is not judged by this.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError

from pi_embodied_services.scenes.real2sim import render, rigid
from pi_embodied_services.scenes.real2sim.capture import Picture, Recording
from pi_embodied_services.scenes.real2sim.guess import WIDE

#: Pixels below are those of a picture this wide. How far behind a pad's face its finger is looked for (m), and how far from there in the picture
#: (pixels); the least pixels of a gripper and of the room between its fingers.
BEHIND, NEAR, GRIPPER, ROOM = 0.006, 12, 2000, 400
#: The room is where the middle between the fingers is: this share of the gripper's breadth from either side.
MIDDLE = 0.3
#: An outline is of the room when the two have this much in common within the gripper's hull, this much of it lies in the room, and this share
#: of its pixels there has a colour of beside the fingers.
FILLS, INSIDE, LIKE = 0.55, 0.60, 0.62
#: Beside the fingers: between so many pixels from the gripper. A colour is seen there when this share of it is this near (CIE Lab, whose lightness
#: counts a little more: a shadow lies on the table as well).
BESIDE, SEEN, ALIKE, LIGHT = (6, 60), 0.03, 7.0, 1.15
#: The fewest pixels that say anything of the colours, and the most that are asked: of the outline, and of what is beside the fingers.
FEWEST, MOST = (100, 200), (400, 1200)


def _lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB colours in CIE Lab under daylight (D65)."""
    c = rgb / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]])  # fmt: skip
    f = xyz / (0.9505, 1.0, 1.089)
    f = np.where(f > 0.008856, np.cbrt(f), 7.787 * f + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)  # fmt: skip


class Fingers:
    """What a picture of a gripper's own camera shows of that gripper. ``hide`` are the pixels of people and grippers."""

    def __init__(self, recording: Recording, p: Picture, hide: np.ndarray):
        self.picture, self.rgb, self.hide = p, recording.image(p), hide
        self.scale = p.camera.size[0] / WIDE
        #: The room between the fingers, the hull of the gripper, and what is beside it; None where the picture does not show them.
        self.room = self.hull = self.beside = None
        if p.camera.on is not None and hide.any():
            self._look(recording.grippers[p.camera.on])

    def _look(self, gripper) -> None:
        from PIL import Image, ImageDraw

        p, eye = self.picture, rigid.inverse(self.picture.cam2world)
        faces = gripper.at(p.time_s) @ gripper.pads.faces(float(gripper.width_at(p.time_s)))  # fmt: skip
        ends = np.stack([rigid.put(f, [0.0, 0.0, -BEHIND]) for f in faces])
        at = render.in_pixels(rigid.put(eye, ends), p.camera.K)
        # The way the jaw closes, by the jaw wide open: shut, the two are one place.
        wide = gripper.at(p.time_s) @ gripper.pads.faces(float(gripper.width.max()))
        far = render.in_pixels(rigid.put(eye, wide[:, :3, 3]), p.camera.K)
        way = far[1, :2] - far[0, :2]
        if min(at[:, 2].min(), far[:, 2].min()) < 0.02 or np.linalg.norm(way) < 1:
            return
        way /= np.linalg.norm(way)
        parts, _ = ndimage.label(self.hide)
        off, (row, col) = ndimage.distance_transform_edt(~self.hide, return_indices=True)  # fmt: skip
        h, w = self.hide.shape
        mine = set()
        for x, y in np.rint(at[:, :2]).astype(int):
            # A finger's end may lie a little outside of the picture.
            x, y = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
            if off[y, x] <= NEAR * self.scale:
                mine.add(int(parts[row[y, x], col[y, x]]))
        own = np.isin(parts, list(mine)) & self.hide
        if own.sum() < GRIPPER * self.scale**2:
            return
        rows, cols = np.nonzero(own)
        corners = np.column_stack([cols, rows])
        try:
            rim = corners[ConvexHull(corners).vertices]
        except QhullError:
            return
        hull = Image.new("1", (w, h))
        ImageDraw.Draw(hull).polygon([tuple(x) for x in rim.tolist()], fill=1, outline=1)  # fmt: skip
        hull = np.asarray(hull)
        side = max(int(round(5 * self.scale)), 1)
        free, n = ndimage.label(ndimage.binary_opening(hull & ~self.hide, np.ones((side, side))))  # fmt: skip
        if not n:
            return
        across = corners @ way
        low, breadth = across.min(), max(np.ptp(across), 1)
        middle = np.array(ndimage.center_of_mass(free > 0, free, range(1, n + 1)))[:, ::-1]  # fmt: skip
        place = (middle @ way - low) / breadth
        area = np.bincount(free.ravel(), minlength=n + 1)[1:]
        area = np.where((place > MIDDLE) & (place < 1 - MIDDLE), area, 0)
        if area.max() < ROOM * self.scale**2:
            return
        self.room, self.hull = free == int(area.argmax()) + 1, hull
        # Beside the fingers, and no farther out than they reach.
        along = np.array([-way[1], way[0]])
        y, x = np.indices(hull.shape)
        height = x * along[0] + y * along[1]
        near = ndimage.distance_transform_edt(~hull)
        self.beside = (near > BESIDE[0] * self.scale) & (near < BESIDE[1] * self.scale)
        self.beside &= off > BESIDE[0] * self.scale
        self.beside &= (height >= height[self.room].min()) & (height <= height[self.room].max())  # fmt: skip

    def empty(self, mask: np.ndarray) -> bool:
        """Whether an outline is that of the room between the fingers, and nothing in it."""
        if self.room is None or not mask.any():
            return False
        within = mask & self.hull
        fills = (within & self.room).sum() / (within | self.room).sum()
        inside = (mask & self.room).sum() / mask.sum()
        return bool(fills > FILLS and inside > INSIDE and self._like_beside(mask & self.room) > LIKE)  # fmt: skip

    def _like_beside(self, pixels: np.ndarray) -> float:
        """The share of some pixels whose colour is one that is seen beside the fingers."""
        side = max(int(round(5 * self.scale)), 1)
        smooth = ndimage.gaussian_filter(self.rgb.astype(np.float32), (1.1 * self.scale, 1.1 * self.scale, 0))  # fmt: skip
        a = smooth[ndimage.binary_erosion(pixels, np.ones((side, side)))]
        b = smooth[self.beside]
        if len(a) < FEWEST[0] * self.scale**2 or len(b) < FEWEST[1] * self.scale**2:
            return 0.0
        rng = np.random.default_rng(0)
        a, b = (_lab(x[rng.choice(len(x), min(len(x), most), replace=False)]) for x, most in zip((a, b), MOST))  # fmt: skip
        off = np.linalg.norm((a[:, None] - b[None]) * (LIGHT, 1.0, 1.0), axis=2)
        return float(((off < ALIKE).mean(axis=1) > SEEN).mean())
