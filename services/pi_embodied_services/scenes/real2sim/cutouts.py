"""The pictures a thing's mesh is made from (``infra/real2sim``).

Of the pictures that show a thing the best are taken: where it is large, whole, sharp and free of others, and from clearly
different sides. Each is looked at once more by a pinhole camera turned to the thing, in which that fills a good third of
the width and what it stands on is seen as well; SAM 3 is asked for its outline again there, and the depth is laid in.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage

from pi_embodied_services.scenes.real2sim import guess, rigid
from pi_embodied_services.scenes.real2sim.capture import Picture, Recording
from pi_embodied_services.scenes.real2sim.guess import WIDE, Guess
from pi_embodied_services.scenes.real2sim.labels import Labels
from pi_embodied_services.scenes.real2sim.outlines import Sharp, as_seen_by, phase
from pi_embodied_services.scenes.real2sim.segment import Segmenter
from pi_embodied_services.scenes.real2sim.track import Way
from pi_embodied_services.scenes.real2sim.votes import grown

#: Pixels across a cut-out, how much wider it is than the thing, and the focal lengths it may have for that, in its own widths.
SIDE, WIDER, FOCAL = 1024, 2.6, (0.37, 5.9)
MOST = 4
#: How far apart the sides a thing is seen from are (degrees): the first two, and the others.
ASIDE = (12.0, 20.0)
#: An outline as wide as this many pixels, and a picture this sharp, are as good as any.
LARGE, SHARP = 330, 400
#: The least pixels of an outline worth a cut-out, in a picture of the usual width; and the nearest a gripper's own camera
#: may be to the thing (m).
LEAST, NEAREST = 36, 0.10


@dataclass(frozen=True)
class CutOut:
    #: The picture it is from, by its index, and how good that is.
    picture: int
    score: float
    rgb: np.ndarray
    #: The thing's pixels, and those of other things, people and grippers.
    mask: np.ndarray
    other: np.ndarray
    #: Metres along this camera's axis, 0 where there is none.
    depth: np.ndarray
    K: np.ndarray
    #: The world of the first moment from this camera, which was moved back along with the thing.
    camera: np.ndarray
    #: How far away the thing was thought to be (m).
    far: float
    #: 0 while it stood as at first, else which of its holds this is.
    hold: int = 0


def _turned_to(
    mask: np.ndarray, K: np.ndarray, side: int
) -> tuple[np.ndarray, np.ndarray]:
    """The camera that looks at the middle of a mask: its matrix, and its axes in the picture's camera, as columns."""
    rows, cols = np.nonzero(mask)
    middle = (cols.min() + cols.max()) / 2, (rows.min() + rows.max()) / 2
    half = max(np.ptp(cols), np.ptp(rows)) / 2 + 2
    z = np.array([(middle[0] - K[0, 2]) / K[0, 0], (middle[1] - K[1, 2]) / K[1, 1], 1.0])  # fmt: skip
    z /= np.linalg.norm(z)
    x = np.cross([0.0, 1.0, 0.0], z)
    x /= np.linalg.norm(x)
    focal = side * float(np.clip(0.5 / (WIDER * half / K[0, 0]), *FOCAL))
    new = np.array([[focal, 0, (side - 1) / 2], [0, focal, (side - 1) / 2], [0, 0, 1]])
    return new, np.stack([x, np.cross(z, x), z], axis=1)


def _seen_through(picture: np.ndarray, to_old: np.ndarray, side: int, smooth: bool) -> np.ndarray:  # fmt: skip
    """A picture as another camera at its place sees it; ``to_old`` brings that one's pixels to the picture's."""
    from PIL import Image

    # A pixel's centre is a whole number here and a half there.
    half = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1.0]])
    h = half @ to_old @ np.linalg.inv(half)
    how = Image.Resampling.BICUBIC if smooth else Image.Resampling.NEAREST
    got = Image.fromarray(picture).transform((side, side), Image.Transform.PERSPECTIVE, (h / h[2, 2]).ravel()[:8].tolist(), how)  # fmt: skip
    return np.asarray(got)


def _scored(recording: Recording, labels: Labels, sharp: Sharp, g: Guess, way: Way) -> list[tuple[float, Picture]]:  # fmt: skip
    """The pictures that show a thing, the best first."""
    out = []
    for p in recording.pictures:
        if p.index not in labels.of or phase(way, g.thing, p.time_s) is None:
            continue
        label, number = labels.of[p.index], labels.number(g.thing.name)
        mask = label == number
        (w, h), count = p.camera.size, int(mask.sum())
        if count < LEAST * (w / WIDE) ** 2 or count < 4:
            continue
        q = as_seen_by(way, recording, p)
        z = _far(g, q)
        if z < 0.05 or (p.camera.on is not None and z < NEAREST):
            continue
        rows, cols = np.nonzero(mask)
        cut = min(rows.min(), cols.min()) < 3 or cols.max() > w - 4 or rows.max() > h - 4  # fmt: skip
        rim = grown(mask, 3) & ~mask
        beside = float((label[rim] > 0).mean()) if rim.any() else 0.0
        whole = min(1.0, 1.2 * count / max(int(guess.silhouette(g.points, q).sum()), 1))
        # From straight above only the top is seen.
        slant = 1 - p.cam2world[2, 2] ** 4
        score = min(1.0, math.sqrt(count) / LARGE) * (0.25 if cut else 1.0) * (1 - 0.7 * beside)  # fmt: skip
        score *= (0.4 + 0.6 * whole) * (0.75 + 0.25 * slant) * min(1.0, 0.5 + sharp(p) / SHARP)  # fmt: skip
        out.append((score * (1.0 if p.camera.on is None else 0.85), p))
    return sorted(out, key=lambda x: (-x[0], x[1].index))


def _far(g: Guess, p: Picture) -> float:
    return float(np.median(rigid.put(rigid.inverse(p.cam2world), g.points)[:, 2]))


def of(recording: Recording, segmenter: Segmenter, labels: Labels, g: Guess, way: Way, sharp: Sharp, *, most: int = MOST, side: int = SIDE) -> list[CutOut]:  # fmt: skip
    """The cut-outs of one thing, the best first."""
    middle, chosen, toward = np.median(g.points, axis=0), [], []
    for score, p in _scored(recording, labels, sharp, g, way):
        q = as_seen_by(way, recording, p)
        look = (middle - q.cam2world[:3, 3]) / np.linalg.norm(middle - q.cam2world[:3, 3])  # fmt: skip
        apart = math.radians(ASIDE[len(chosen) >= 2])
        if all(math.acos(np.clip(look @ t, -1, 1)) > apart for t in toward):
            chosen.append((score, p, q))
            toward.append(look)
        if len(chosen) == most:
            break
    return [_cut(recording, segmenter, labels, g, way, *c, side) for c in chosen]


def _cut(recording: Recording, segmenter: Segmenter, labels: Labels, g: Guess, way: Way, score: float, p: Picture, q: Picture, side: int) -> CutOut:  # fmt: skip
    label, number, K = labels.of[p.index], labels.number(g.thing.name), p.camera.K
    new, axes = _turned_to(label == number, K, side)
    to_old = K @ axes @ np.linalg.inv(new)
    rgb = _seen_through(recording.image(p), to_old, side, True)
    seen = _seen_through(label, to_old, side, False)
    rough = seen == number
    answers = segmenter.named(rgb, g.thing.prompt, 0.3)
    core = np.argwhere(ndimage.binary_erosion(rough, np.ones((9, 9))))
    if len(core):
        # The mask's own pixel nearest to its middle: that of a ring is none of its own.
        row, col = core[((core - core.mean(axis=0)) ** 2).sum(axis=1).argmin()]
        answers = answers + segmenter.at(rgb, int(row), int(col), 0.3)
    over = lambda m: float((m & rough).sum() / max((m | rough).sum(), 1))  # noqa: E731
    best = max((m for m, _ in answers), key=over, default=rough)
    mask = best if over(best) > 0.7 else rough
    # The depth along the new axis of what the old one has along its own.
    rows, cols = np.indices((side, side))
    rays = np.stack([cols, rows, np.ones_like(cols)], axis=-1) @ np.linalg.inv(new).T
    rays = rays @ axes.T
    along = 1 / rays[..., 2]
    depth, hold = recording.depth(p), phase(way, g.thing, p.time_s)
    if depth is not None:
        deep = _seen_through(depth, to_old, side, False) * along
    else:
        deep = np.zeros((side, side))
        if hold:
            # What is between the fingers is as far off as they are.
            grasp = way.grasps[hold - 1]
            pinch = np.mean(recording.grippers[grasp.gripper].pinch(p.time_s), axis=0)
            deep[mask] = rigid.put(rigid.inverse(p.cam2world), pinch)[2] * along[mask]
    camera = q.cam2world.copy()
    camera[:3, :3] = camera[:3, :3] @ axes
    far = _far(g, replace(p, cam2world=camera))
    return CutOut(p.index, score, rgb, mask, (seen > 0) & ~rough & ~mask, deep.astype(np.float32), new, camera, far, hold)  # fmt: skip


def same(a: CutOut, b: CutOut) -> float:
    """How much two cut-outs of a thing at rest have of one outline in common: 1 all of it, 0 when they are of different
    pictures. What was made from the one can stand for the other when that is much."""
    if a.picture != b.picture or a.hold or b.hold:
        return 0.0
    turn = b.camera[:3, :3].T @ a.camera[:3, :3]
    there = _seen_through(b.mask, b.K @ turn @ np.linalg.inv(a.K), len(a.mask), False)
    return float((there & a.mask).sum() / max((there | a.mask).sum(), 1))


def all_of(recording: Recording, segmenter: Segmenter, labels: Labels, guesses: Mapping[str, Guess], ways: Mapping[str, Way], *, side: int = SIDE) -> dict[str, list[CutOut]]:  # fmt: skip
    """The cut-outs of every thing whose shape is not measured boards."""
    sharp = Sharp(recording)
    return {n: of(recording, segmenter, labels, g, ways[n], sharp, side=side) for n, g in guesses.items() if not g.thing.boards}  # fmt: skip
