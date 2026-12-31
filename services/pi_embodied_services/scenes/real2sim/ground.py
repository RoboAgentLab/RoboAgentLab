"""The board the things stand on (``infra/real2sim``): where it is, and where the pictures show it.

A recording's height is as good as whatever set it: the largest level surface can be a mat, a lid, or the mirror image in a
polished desk. The things that stand there know better, since outlines from many sides fix the height of each one's foot
to a few millimetres without any depth. So of all nearly level planes, those of the measured surface and those through each
foot, :func:`level` takes the one the feet agree with and much surface lies on. A foot can be above the board, on
something else, but never below it. The plane is then settled by all of them together.

:func:`outline` marks the board in a picture. Stereo loses its way on a bare table, a white cloth or a polished desk, and
the board's outline does not: SAM 3 is asked for what boards are called and for what lies at places that surely are board,
and an outline is taken when what was measured of it lies at the board's height, or when it lies all around the feet.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError

from pi_embodied_services.scenes.real2sim import rigid
from pi_embodied_services.scenes.real2sim.capture import Recording
from pi_embodied_services.scenes.real2sim.labels import Labels
from pi_embodied_services.scenes.real2sim.segment import Segmenter

#: How far the board may lean (degrees), how far it may be from where the recording has it (m), how many planes are looked
#: for, and what the recording's own level is taken to be good for (degrees): where it was measured, and where it was guessed.
MEASURED = (5.0, 0.06, 3, 1.5)
GUESSED = (9.0, 0.25, 8, 4.0)
#: How near a plane a measured point lies (m), and the points one needs.
NEAR, LEAST = 0.007, 400
#: A foot counts when the fit knows its height to this (m) and the thing fills this share of its outlines.
FOOT_SD, FOOT_OVERLAP = 0.012, 0.7
#: How much one lean (degrees) is worth against a foot; twice as much where up is guessed.
LEAN_COSTS = 3.0
#: What boards are called. The first ones are hard: what the depth has bent of them is flat.
HARD = ("table", "desk", "tabletop", "table mat", "desk mat", "countertop", "floor", "cabinet top", "shelf board", "washing machine lid")  # fmt: skip
SOFT = ("bed", "bed sheet", "mattress")
CLOTHS = ("tablecloth", "white cloth")


@dataclass(frozen=True)
class Foot:
    """The lowest place of something that stands."""

    name: str
    at: np.ndarray
    #: How surely the fit knows its height (m).
    sd: float
    overlap: float


def _height(plane: np.ndarray, at: np.ndarray) -> np.ndarray:
    return at[..., :2] @ plane[:2] + plane[2]


def planes(points: np.ndarray, *, near: float = NEAR, most: int = MEASURED[2], least: int = LEAST, lean: float = MEASURED[0], seed: int = 0) -> list[np.ndarray]:  # fmt: skip
    """The nearly level planes ``z = a x + b y + c`` with the most points, one after another."""
    rng = np.random.default_rng(seed)
    left, out = points, []
    while len(out) < most and len(left) >= least:
        some = left[rng.choice(len(left), min(len(left), 6000), replace=False)]
        a, b, c = some[rng.integers(len(some), size=(3, 2500))]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal, axis=1)
        ok = length > 4e-3
        normal, a = normal[ok] / length[ok, None], a[ok]
        ok = np.abs(normal[:, 2]) > math.cos(math.radians(lean))
        normal, a = normal[ok], a[ok]
        if not len(a):
            break
        tried = -normal[:, :2] / normal[:, 2:]
        tried = np.column_stack([tried, a[:, 2] - np.einsum("nk,nk->n", tried, a[:, :2])])  # fmt: skip
        votes = [(np.abs(some[:, 2] - _height(p, some)) < near).sum() for p in tried]
        plane = tried[int(np.argmax(votes))]
        for _ in range(4):
            on = left[np.abs(left[:, 2] - _height(plane, left)) < near]
            if len(on) < 12:
                break
            plane = np.linalg.lstsq(np.column_stack([on[:, :2], np.ones(len(on))]), on[:, 2], rcond=None)[0]  # fmt: skip
        off = np.abs(left[:, 2] - _height(plane, left))
        if (off < near).sum() >= least:
            out.append(plane)
        left = left[off > 2.5 * near]
    return out


def level(points: np.ndarray, normals: np.ndarray, feet: list[Foot], *, guessed: bool = False) -> tuple[np.ndarray, dict]:  # fmt: skip
    """The motion that brings the board to z = 0 and level, x and y staying where the things are, and why it is that one.
    ``points`` and ``normals`` are the surface before anything was touched; there may be none. ``guessed`` says that the
    recording is not sure which way is up or how high the board is."""
    lean_most, most, count, level_sd = GUESSED if guessed else MEASURED
    costs = LEAN_COSTS * (2 if guessed else 1)
    feet = [f for f in feet if f.sd < FOOT_SD and f.overlap > FOOT_OVERLAP]
    at = np.array([f.at for f in feet]).reshape(-1, 3)
    centre = np.median(at[:, :2], axis=0) if feet else np.median(points[:, :2], axis=0) if len(points) else np.zeros(2)  # fmt: skip
    around = 0.45 + (np.linalg.norm(at[:, :2] - centre, axis=1).max() if feet else 0.2)
    near = (normals[:, 2] > 0.9) & (np.abs(points[:, 2]) < most + 0.02) & (np.linalg.norm(points[:, :2] - centre, axis=1) < around)  # fmt: skip
    flat = points[near]
    if len(flat) > 30_000:
        flat = flat[np.random.default_rng(3).choice(len(flat), 30_000, replace=False)]
    sd = np.sqrt(np.array([f.sd for f in feet]) ** 2 + 0.0025**2)
    # A shape that does not fill its outlines says little about its foot.
    worth = np.minimum(1.0, 0.004 / np.maximum(sd, 0.004)) * np.clip((np.array([f.overlap for f in feet]) - FOOT_OVERLAP) / 0.2, 0.05, 1)  # fmt: skip
    total = max(math.sqrt(worth.sum()), 1.0)

    def judged(by: str, plane: np.ndarray) -> dict:
        over = at[:, 2] - _height(plane, at)
        agree = float(worth @ np.exp(-0.5 * (over / (1.5 * sd)) ** 2))
        under = float(worth @ (1 - np.exp(-0.5 * (np.minimum(over + 2 * sd, 0) / sd) ** 2)))  # fmt: skip
        share = float((np.abs(flat[:, 2] - _height(plane, flat)) < 0.010).mean()) if len(flat) else 0.0  # fmt: skip
        lean = math.degrees(math.atan(np.hypot(*plane[:2])))
        return {
            "by": by,
            "plane": plane,
            "score": (agree - under) / total
            + 0.8 * share
            - 0.3 * (lean / costs) ** 2,  # fmt: skip
            "feet": round(agree, 2),
            "feet_under": round(under, 2),
            "surface_share": round(share, 2),
            "lean_deg": round(lean, 2),
            "height_mm": round(float(_height(plane, centre)) * 1000, 1),
        }

    tried = [("the surface", p) for p in planes(flat, most=count, lean=lean_most)]
    tried += [(f"the foot of {f.name}", np.array([0.0, 0.0, f.at[2]])) for f in feet]
    tried.append(("the recording", np.zeros(3)))
    ranked = sorted((judged(by, p) for by, p in tried if abs(_height(p, centre)) <= most), key=lambda r: -r["score"])  # fmt: skip
    plane = _settled(ranked[0]["plane"], centre, flat, at, sd, level_sd)
    up = np.array([-plane[0], -plane[1], 1.0])
    up /= np.linalg.norm(up)
    axis = np.cross(up, [0, 0, 1.0])
    size = np.linalg.norm(axis)
    turn = axis / size * math.asin(min(size, 1.0)) if size > 1e-12 else np.zeros(3)
    height = float(_height(plane, centre))
    motion = rigid.about(np.array([*centre, height]), turn, [0, 0, -height])
    over = at[:, 2] - _height(plane, at)
    account = {
        "chosen_by": ranked[0]["by"],
        "raised_mm": round(-height * 1000, 1),
        "lean_deg": round(math.degrees(math.atan(np.hypot(*plane[:2]))), 2),
        "feet_over_mm": {f.name: round(float(o) * 1000, 1) for f, o in zip(feet, over)},
        "candidates": [{**{k: v for k, v in r.items() if k != "plane"}, "score": round(r["score"], 2)} for r in ranked[:6]],
    }  # fmt: skip
    return motion, account


def _settled(plane: np.ndarray, centre: np.ndarray, flat: np.ndarray, feet: np.ndarray, sd: np.ndarray, level_sd: float) -> np.ndarray:  # fmt: skip
    """The plane by all the evidence that is near it. Many points of one surface share their error, so a crowd counts as
    thirty."""
    for _ in range(6):
        rows = [np.eye(2, 3)]
        right = [np.zeros(2)]
        doubt = [np.full(2, math.tan(math.radians(level_sd)))]
        on = flat[np.abs(flat[:, 2] - _height(plane, flat)) < 0.012]
        if len(on) > 100:
            rows.append(np.column_stack([on[:, :2] - centre, np.ones(len(on))]))
            right.append(on[:, 2])
            doubt.append(np.full(len(on), 0.010 * math.sqrt(len(on) / 30)))
        over = np.abs(feet[:, 2] - _height(plane, feet))
        stand = (over < 3 * sd) & (over < 0.015)
        rows.append(np.column_stack([feet[stand, :2] - centre, np.ones(stand.sum())]))
        right.append(feet[stand, 2])
        doubt.append(sd[stand])
        w = 1 / np.concatenate(doubt)
        a, b, c = np.linalg.lstsq(np.concatenate(rows) * w[:, None], np.concatenate(right) * w, rcond=None)[0]  # fmt: skip
        new = np.array([a, b, c - a * centre[0] - b * centre[1]])
        if len(on) <= 100 and not stand.any():
            return plane
        if np.abs(new - plane).max() < 1e-6:
            return new
        plane = new
    return plane


# ---------------------------------------------------------------------------
# The board in a picture


def around(soles: list[np.ndarray], low: float = 0.008, high: float = 0.035, step: float = 0.003) -> np.ndarray:  # fmt: skip
    """Places on the board (N, 3) in a ring around each thing that stands there; ``soles`` are the lowest parts of
    them (K, 2)."""
    out = []
    for sole in soles:
        try:
            edges = ConvexHull(sole).equations
        except QhullError:
            continue
        a, b = sole.min(axis=0) - high, sole.max(axis=0) + high
        if (b - a).max() > 0.7:
            continue
        x, y = np.meshgrid(np.arange(a[0], b[0], step), np.arange(a[1], b[1], step))
        at = np.column_stack([x.ravel(), y.ravel()])
        off = (at @ edges[:, :2].T + edges[:, 2]).max(axis=1)
        out.append(at[(off > low) & (off < high)])
    flat = np.concatenate(out) if out else np.zeros((0, 2))
    return np.column_stack([flat, np.zeros(len(flat))])


def heights(depth: np.ndarray, K: np.ndarray, camera: np.ndarray) -> np.ndarray:
    """How high each pixel's place is over z = 0 (0 where there is no depth)."""
    rows, cols = np.indices(depth.shape)
    x, y = (cols - K[0, 2]) / K[0, 0], (rows - K[1, 2]) / K[1, 1]
    got = depth * (x * camera[2, 0] + y * camera[2, 1] + camera[2, 2]) + camera[2, 3]
    return np.where(depth > 0, got, 0.0)


def outline(segmenter: Segmenter, rgb: np.ndarray, depth: np.ndarray, sure: np.ndarray, free: np.ndarray, K: np.ndarray, camera: np.ndarray, ring: np.ndarray, seed: int = 0) -> tuple[np.ndarray, set[str]]:  # fmt: skip
    """Where a picture shows the board, and the words that found it. ``free`` is what no thing, person or gripper covers,
    ``camera`` the levelled scene from the camera, ``ring`` places on the board."""
    height = heights(depth, K, camera)
    measured = free & (depth > 0.1) & (depth < 2.0) & (sure > 0)
    surely = measured & (sure > 0.5)
    there = measured & (np.abs(height) < 0.012)
    round_feet = _marked(ring, K, camera, depth.shape) & free
    if there.sum() < 400 and round_feet.sum() < 150:
        return np.zeros(depth.shape, bool), set()
    found = [(words, m) for words in (*HARD, *SOFT, *CLOTHS) for m, _ in segmenter.named(rgb, words, 0.25)]  # fmt: skip
    for row, col in _far_apart(np.argwhere(ndimage.binary_erosion(there, np.ones((5, 5)))), 8, seed):  # fmt: skip
        found += [("a point", m) for m, _ in segmenter.at(rgb, row, col, 0.5)]
    feet = np.argwhere(round_feet)
    if len(feet) > 150:
        for row, col in feet[np.linspace(0, len(feet) - 1, 5).astype(int)]:
            found += [("a foot", m) for m, _ in segmenter.at(rgb, row, col, 0.5)]
    out, by = np.zeros(depth.shape, bool), set()
    for words, mask in found:
        mask = mask & free
        if mask.sum() < 1500 or mask.mean() > 0.75:
            continue
        known, on, sure_of = mask & measured, mask & there, mask & surely
        at_height = (
            known.sum() >= 300
            and on.sum() >= 0.55 * known.sum()
            and on.sum() >= 0.04 * there.sum()
            and (np.abs(height[known]) > 0.05).mean() < 0.2
        )
        about_feet = (
            round_feet.sum() >= 150
            and (mask & round_feet).sum() >= 0.6 * round_feet.sum()
            and (sure_of.sum() < 300 or (np.abs(height[sure_of]) > 0.08).mean() < 0.25)
        )
        if at_height or about_feet:
            out |= mask & ~(surely & (np.abs(height) > 0.05))
            by.add(words)
    return out, by


def boards(recording: Recording, labels: Labels, soles: list[np.ndarray], segmenter: Segmenter) -> tuple[Labels, bool]:  # fmt: skip
    """The labels of a levelled recording with the board in every picture that shows it, and whether it is a hard top. ``soles`` are the
    lowest parts (K, 2) of what stands on it."""
    ring, out, by = around(soles), {}, []
    for p in recording.pictures:
        if p.index not in labels.of or p.camera.on is not None or p.depth is None:
            continue
        free = (labels.of[p.index] == 0) & ~recording.hidden(p)
        mask, words = outline(segmenter, recording.image(p), recording.depth(p), recording.sure(p), free, p.camera.K, p.cam2world, ring)  # fmt: skip
        by.append(words)
        if mask.any():
            out[p.index] = mask
    return replace(labels, boards=out), hard(by)


def hard(by: list[set[str]]) -> bool:
    """Whether the board is a hard top, by the words that found it in each picture: then what bends of it is the
    depth's error, and not a quilt."""
    n = 0.4 * max(len(by), 1)
    said = lambda words: max(sum(w in b for b in by) for w in words)  # noqa: E731
    return bool(by) and said(HARD) >= n and said(SOFT) < n


def _marked(places: np.ndarray, K: np.ndarray, camera: np.ndarray, shape) -> np.ndarray:
    """The pixels some places of the scene fall on, with small gaps closed."""
    out = np.zeros(shape, bool)
    p = rigid.put(rigid.inverse(camera), places)
    p = p[p[:, 2] > 0.15]
    col = np.rint(K[0, 0] * p[:, 0] / p[:, 2] + K[0, 2]).astype(int)
    row = np.rint(K[1, 1] * p[:, 1] / p[:, 2] + K[1, 2]).astype(int)
    on = (col >= 0) & (row >= 0) & (col < shape[1]) & (row < shape[0])
    out[row[on], col[on]] = True
    return ndimage.binary_closing(out, np.ones((5, 5)))


def _far_apart(pixels: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Up to ``n`` of the pixels, each as far as can be from those before it."""
    if len(pixels) <= 50:
        return pixels[:0]
    taken = [int(np.random.default_rng(seed).integers(len(pixels)))]
    far = np.full(len(pixels), np.inf)
    for _ in range(n - 1):
        far = np.minimum(far, ((pixels - pixels[taken[-1]]) ** 2).sum(axis=1))
        taken.append(int(far.argmax()))
    return pixels[taken]
