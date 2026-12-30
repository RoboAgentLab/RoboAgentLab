# Copyright 2026 RoboAgentLab contributors
# SPDX-License-Identifier: Apache-2.0
"""A voxel map fused from posed depth views (``obs/map``, kept as ``mem/map``): free, occupied, unknown.

The common part of the maps the works build from posed RGB-D, on numpy alone:

- free and occupied evidence per voxel, unknown where no view decided: the volumes of 3D-Mem and CommCP (TSDF),
  DynaMem's voxel map and DimOS's. Evidence is added up and clamped as in OctoMap, so a voxel a thing left is cleared by
  the views that see through it, which DynaMem and Uni-StereoX do too;
- a mean colour, the step each voxel was last seen at (Uni-StereoX), and one label per voxel, voted by the masks
  of the detector (VLMaps and DynaMem keep a feature per voxel instead, and need its model to be asked);
- questions of a planner: the state of a place, where a label is, what is unseen, the nearest free place;
- the occupied voxels as boxes (``utils/collision.py``'s obstacles), as MAESTRO's planner takes its depth map.

The camera's pose is given (the env server's); nothing here estimates it.
"""

from __future__ import annotations

import io
import json
import math
from typing import Any

import numpy as np

from pi_embodied_services.spatial.views import DepthView, seen_by_all

UNKNOWN, FREE, OCCUPIED = 0, 1, 2
STATES = ("unknown", "free", "occupied")
#: The evidence of one view, and OctoMap's clamps set for a few deliberate views, not a sensor's stream: whatever
#: was seen before, one hit fills a voxel, and two views in a row that see through it clear it (one, if it was hit once).
HIT, MISS = 1.0, -1.0
HIGHEST, LOWEST = 2.0, -0.5
#: Depth points a voxel needs in one view to count as hit: a lone point at an edge is noise.
MIN_POINTS = 2
#: The most voxels of one map (about 40 bytes each while it works).
MAX_VOXELS = 8_000_000
MAX_LABELS = 1000
FORMAT = "pi-voxel-map-1"
_NEIGHBOURS = ((0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1))


def _triple(value: Any, what: str) -> np.ndarray:
    v = np.asarray(value, dtype=np.float64)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError(f"{what} is three numbers [x, y, z] in metres")
    return v


def _dilate(a: np.ndarray, times: tuple[int, int, int]) -> np.ndarray:
    """``a`` grown by a box of ``times`` voxels each way."""
    out = a
    for axis, n in enumerate(times):
        if n <= 0:
            continue
        # A running count along the axis: any true within n voxels.
        c = np.cumsum(out, axis=axis, dtype=np.int32)
        c = np.concatenate([np.zeros_like(np.take(c, [0], axis)), c], axis=axis)
        size = a.shape[axis]
        hi = np.minimum(np.arange(size) + n + 1, size)
        lo = np.maximum(np.arange(size) - n, 0)
        out = np.take(c, hi, axis) > np.take(c, lo, axis)
    return out


class VoxelMap:
    """The map; see the module doc. ``bounds`` (lo, hi) fixes the box it covers; without it the map grows to hold
    what each view shows within ``farthest`` metres of the camera."""

    def __init__(
        self,
        cell: float = 0.02,
        bounds: tuple[Any, Any] | None = None,
        *,
        farthest: float = 3.0,
        max_voxels: int = MAX_VOXELS,
    ) -> None:
        if not (math.isfinite(cell) and 0.002 <= cell <= 1.0):
            raise ValueError("cell is between 0.002 and 1 m")
        if not (math.isfinite(farthest) and farthest > cell):
            raise ValueError("farthest is a distance in metres")
        self.cell, self.farthest = float(cell), float(farthest)
        self.max_voxels = int(max_voxels)
        self.fixed = bounds is not None
        #: the corner of voxel (0, 0, 0), as a whole number of cells from the world's origin
        self.origin = np.zeros(3, dtype=np.int64)
        self.step = 0
        self.views = 0
        self.labels: list[str] = []
        self._make((0, 0, 0))
        if bounds is not None:
            lo, hi = (_triple(b, "a corner of the bounds") for b in bounds)
            if (hi - lo < self.cell).any():
                raise ValueError("the bounds must span a voxel each way, low corner first")  # fmt: skip
            first = np.floor(lo / self.cell + 1e-9).astype(np.int64)
            last = np.ceil(hi / self.cell - 1e-9).astype(np.int64)
            self._fits(last - first)
            self.origin = first
            self._make(tuple(last - first))

    def _make(self, shape: tuple[int, int, int]) -> None:
        self.odds = np.zeros(shape, dtype=np.float32)
        self.seen = np.full(shape, -1, dtype=np.int32)
        self.rgb = np.zeros((*shape, 3), dtype=np.uint8)
        self.colours = np.zeros(shape, dtype=np.uint8)
        self.label = np.zeros(shape, dtype=np.int16)
        self.votes = np.zeros(shape, dtype=np.int16)

    _FIELDS = ("odds", "seen", "rgb", "colours", "label", "votes")

    def _fits(self, shape: np.ndarray) -> None:
        n = int(np.prod(np.asarray(shape, dtype=object)))
        if n > self.max_voxels:
            raise ValueError(
                f"the map would need {n} voxels of {self.cell} m, over the limit of {self.max_voxels}: use a larger "
                "voxel, a shorter range or fixed bounds"
            )

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.odds.shape

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.origin * self.cell, (self.origin + self.shape) * self.cell

    def _grow(self, pts: np.ndarray) -> None:
        """Make room for ``pts`` and one voxel around them."""
        lo = np.floor(pts.min(axis=0) / self.cell).astype(np.int64) - 1
        hi = np.floor(pts.max(axis=0) / self.cell).astype(np.int64) + 2
        if self.odds.size:
            lo = np.minimum(lo, self.origin)
            hi = np.maximum(hi, self.origin + self.shape)
            if (lo == self.origin).all() and (hi == self.origin + self.shape).all():
                return
        self._fits(hi - lo)
        old = {f: getattr(self, f) for f in self._FIELDS}
        at = tuple(slice(a, a + n) for a, n in zip(self.origin - lo, self.shape))
        had = self.odds.size > 0
        self._make(tuple(hi - lo))
        if had:
            for f, a in old.items():
                getattr(self, f)[at] = a
        self.origin = lo

    def index(self, pts: Any) -> tuple[np.ndarray, np.ndarray]:
        """The voxel of each world point, and whether the map has it."""
        i = np.floor(np.asarray(pts, dtype=np.float64) / self.cell + 1e-9)
        i = i.astype(np.int64) - self.origin
        return i, ((i >= 0) & (i < self.shape)).all(axis=-1)

    def centre(self, index: Any) -> np.ndarray:
        return (np.asarray(index) + self.origin + 0.5) * self.cell

    # -- fusion ----------------------------------------------------------------

    def _label(self, name: str) -> int:
        name = " ".join(str(name).split())
        if not name:
            raise ValueError("a label is a name")
        if name not in self.labels:
            if len(self.labels) >= MAX_LABELS:
                raise ValueError(f"the map holds {MAX_LABELS} labels at most")
            self.labels.append(name)
        return self.labels.index(name) + 1

    def integrate(
        self,
        view: DepthView,
        *,
        labels: list[tuple[str, np.ndarray]] | None = None,
        ignore: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Fuse one view. ``labels`` are (name, mask) pairs in the detector's order, the first that covers a pixel
        naming it. The pixels of ``ignore`` (the robot's own, say) neither fill nor clear anything."""
        use = np.ones(view.shape, dtype=bool)
        if ignore is not None:
            ignore = np.asarray(ignore, dtype=bool)
            if ignore.shape != view.shape:
                raise ValueError(f"a mask of {ignore.shape} on a view of {view.shape}")
            use &= ~ignore
        named = np.zeros(view.shape, dtype=np.int16)
        for name, mask in labels or []:
            mask = np.asarray(mask, dtype=bool)
            if mask.shape != view.shape:
                raise ValueError(f"a mask of {mask.shape} on a view of {view.shape}")
            named[mask & (named == 0)] = self._label(name)
        pts, rows, cols = view.points(use, self.farthest)
        if not self.fixed and len(pts):
            # The camera's own place too: the space between it and what it sees is what the view clears.
            self._grow(np.vstack([pts, view.T[:3, 3][None]]))
        before = self.states()
        self.step += 1
        self.views += 1
        size = self.odds.size
        i, inside = self.index(pts)
        i, rows, cols = i[inside], rows[inside], cols[inside]
        flat = np.ravel_multi_index(tuple(i.T), self.shape) if size else i[:, 0]
        count = np.bincount(flat, minlength=size)
        hit = count >= MIN_POINTS
        free = self._seen_through(view, use) & ~hit
        # A lone point does not fill a voxel, and it keeps the view from clearing it.
        free &= count == 0
        odds = self.odds.reshape(-1)
        odds[hit] = np.minimum(odds[hit] + HIT, HIGHEST)
        odds[free] = np.maximum(odds[free] + MISS, LOWEST)
        self.seen.reshape(-1)[hit | free] = self.step
        gone = free & (odds <= 0)
        for f in ("colours", "label", "votes"):
            getattr(self, f).reshape(-1)[gone] = 0
        keep = hit[flat]
        if view.rgb is not None:
            self._colour(flat[keep], view.rgb[rows[keep], cols[keep]], size)
        if labels:
            self._vote(flat[keep], named[rows[keep], cols[keep]], size)
        after = self.states()
        return {
            "camera": view.camera,
            "step": self.step,
            "points": int(len(pts)),
            "outside_bounds": int((~inside).sum()),
            "filled": int(((after == OCCUPIED).sum()) - (before == OCCUPIED).sum()),
            "newly_seen": int((before == UNKNOWN).sum() - (after == UNKNOWN).sum()),
            "cleared": int(((before == OCCUPIED) & (after == FREE)).sum()),
        }

    def _seen_through(self, view: DepthView, use: np.ndarray) -> np.ndarray:
        """The voxels whose middle lies in front of what the view saw there. Where the picture is fine enough to have
        hit a surface inside the voxel, a quarter of a voxel is margin enough (so what stood on a table is cleared
        down to it); where it is not, half a voxel's diagonal."""
        out = np.zeros(self.odds.size, dtype=bool)
        if not self.odds.size:
            return out
        near = seen_by_all(np.where(use, view.depth, 0.0))
        wide = self.cell * math.sqrt(3) / 2
        focal = min(view.K[0, 0], view.K[1, 1])
        nx, ny, nz = self.shape
        yz = np.stack(np.meshgrid(np.arange(ny), np.arange(nz), indexing="ij"), axis=-1).reshape(-1, 2)  # fmt: skip
        for x in range(0, nx, 16):
            xs = np.arange(x, min(x + 16, nx))
            idx = np.empty((len(xs), len(yz), 3), dtype=np.int64)
            idx[..., 0], idx[..., 1:] = xs[:, None], yz
            row, col, z = view.project(self.centre(idx.reshape(-1, 3)))
            d = np.where(row >= 0, near[row, col], 0.0)
            margin = np.where(1.5 * z < self.cell * focal, self.cell / 4, wide)
            out[x * ny * nz : (x + len(xs)) * ny * nz] = (
                (d > 0) & (z < d - margin) & (z <= self.farthest)
            )
        return out

    def _colour(self, flat: np.ndarray, rgb: np.ndarray, size: int) -> None:
        n = np.bincount(flat, minlength=size)
        at = np.nonzero(n)[0]
        have = self.colours.reshape(-1)
        colour = self.rgb.reshape(-1, 3)
        old = have[at].astype(np.float64)
        for c in range(3):
            mean = np.bincount(flat, rgb[:, c], minlength=size)[at] / n[at]
            colour[at, c] = np.rint((colour[at, c] * old + mean) / (old + 1))
        # Up to 15 views weigh the same; after that the newest counts for a sixteenth, so a colour can still change.
        have[at] = np.minimum(old + 1, 15)

    def _vote(self, flat: np.ndarray, named: np.ndarray, size: int) -> None:
        """A majority vote over the views: the commonest label of a voxel's points is its vote."""
        some = named > 0
        if not some.any():
            return
        pair, n = np.unique(
            np.stack([flat[some], named[some]], axis=1), axis=0, return_counts=True
        )
        order = np.lexsort((-n, pair[:, 0]))
        pair = pair[order]
        first = np.r_[True, pair[1:, 0] != pair[:-1, 0]]
        at, name = pair[first, 0], pair[first, 1].astype(np.int16)
        label, votes = self.label.reshape(-1), self.votes.reshape(-1)
        same = label[at] == name
        votes[at[same]] = np.minimum(votes[at[same]] + 1, 30)
        other = at[~same]
        votes[other] -= 1
        turned = votes[other] <= 0
        label[other[turned]] = name[~same][turned]
        votes[other[turned]] = 1

    # -- questions -------------------------------------------------------------

    def states(self) -> np.ndarray:
        """``UNKNOWN`` / ``FREE`` / ``OCCUPIED`` per voxel."""
        out = np.full(self.shape, UNKNOWN, dtype=np.int8)
        out[(self.seen >= 0) & (self.odds <= 0)] = FREE
        out[(self.seen >= 0) & (self.odds > 0)] = OCCUPIED
        return out

    def at(self, point: Any) -> dict[str, Any]:
        """What the map holds at a place."""
        p = _triple(point, "point")
        i, inside = self.index(p)
        out: dict[str, Any] = {"point": p.tolist(), "state": "unknown", "inside": bool(inside)}  # fmt: skip
        if not inside:
            return out
        i = tuple(i)
        out["state"] = STATES[int(self.states()[i])]
        if self.seen[i] >= 0:
            out["last_seen"] = int(self.seen[i])
            out["views_ago"] = int(self.step - self.seen[i])
        if out["state"] == "occupied":
            if self.colours[i]:
                out["rgb"] = [int(c) for c in self.rgb[i]]
            if self.label[i]:
                out["label"] = self.labels[self.label[i] - 1]
        return out

    def _region(self, region: Any, cut: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """The voxels [lo, hi) of a box of the world, cut to the map (or counted on beyond it)."""
        if region is None:
            return np.zeros(3, dtype=np.int64), np.array(self.shape)
        if len(region) != 2:
            raise ValueError("a region is its low and high corner")
        lo, hi = (_triple(c, "a corner of the region") for c in region)
        if (hi <= lo).any():
            raise ValueError("a region's low corner comes first")
        a = np.floor(lo / self.cell + 1e-9).astype(np.int64) - self.origin
        b = np.ceil(hi / self.cell - 1e-9).astype(np.int64) - self.origin
        if not cut:
            return a, b
        return np.clip(a, 0, self.shape), np.clip(b, 0, self.shape)

    def where(self, label: str, most: int = 10) -> list[dict[str, Any]]:
        """The places of a label: connected groups of its voxels, the largest first."""
        from scipy import ndimage

        wanted = " ".join(str(label).split()).lower()
        ids = [i + 1 for i, n in enumerate(self.labels) if n.lower() == wanted]
        if not ids:
            return []
        on = np.isin(self.label, ids) & (self.states() == OCCUPIED)
        groups, n = ndimage.label(on, structure=np.ones((3, 3, 3)))
        out = []
        for k, box in enumerate(ndimage.find_objects(groups), start=1):
            idx = np.argwhere(groups[box] == k) + [s.start for s in box]
            seen = self.seen[tuple(idx.T)]
            out.append(
                {
                    "label": self.labels[ids[0] - 1],
                    "position": self.centre(idx).mean(axis=0).tolist(),
                    "low": ((idx.min(axis=0) + self.origin) * self.cell).tolist(),
                    "high": ((idx.max(axis=0) + 1 + self.origin) * self.cell).tolist(),
                    "voxels": int(len(idx)),
                    "last_seen": int(seen.max()),
                }
            )
        out.sort(key=lambda g: -g["voxels"])
        return out[:most]

    def unseen(self, region: Any = None, most: int = 10) -> dict[str, Any]:
        """What no view has decided, in ``region`` (default: the whole map): its share, and the connected groups
        that border free space (the frontier of 3D-Mem and CommCP), the largest border first, each with
        ``look_at``, the middle of the border."""
        from scipy import ndimage

        lo, hi = self._region(region)
        cut = tuple(slice(a, b) for a, b in zip(lo, hi))
        state = self.states()
        inner = state[cut]
        out: dict[str, Any] = {
            "voxels": int(inner.size),
            "unseen": int((inner == UNKNOWN).sum()),
            "frontiers": [],
        }
        if region is not None:
            # The part of the region the map does not even cover is unseen too.
            a, b = self._region(region, cut=False)
            beyond = int(np.prod((b - a).astype(object))) - inner.size
            out["voxels"] += beyond
            out["unseen"] += beyond
        out["share"] = round(out["unseen"] / out["voxels"], 4) if out["voxels"] else 1.0
        if not inner.size:
            return out
        free = state == FREE
        beside = np.zeros_like(free)
        for axis, way in _NEIGHBOURS:
            moved = np.roll(free, way, axis)
            edge = [slice(None)] * 3
            edge[axis] = 0 if way == 1 else -1
            moved[tuple(edge)] = False
            beside |= moved
        border = (beside & (state == UNKNOWN))[cut]
        groups, n = ndimage.label(border, structure=np.ones((3, 3, 3)))
        if not n:
            return out
        sizes = np.bincount(groups.reshape(-1))[1:]
        for k in np.argsort(-sizes, kind="stable")[:most]:
            idx = np.argwhere(groups == k + 1) + lo
            c = self.centre(idx)
            out["frontiers"].append(
                {
                    "look_at": c[
                        np.argmin(np.linalg.norm(c - c.mean(axis=0), axis=1))
                    ].tolist(),  # fmt: skip
                    "border_voxels": int(sizes[k]),
                }
            )
        return out

    def nearest_free(
        self,
        point: Any,
        size: Any = None,
        *,
        region: Any = None,
        supported: bool = False,
    ) -> dict[str, Any] | None:
        """The place nearest to ``point`` where a box of ``size`` (full edges, metres; default one voxel) meets only
        voxels seen free, or None. Unknown space is not free. ``supported`` asks for something occupied right
        below the box's middle (a table to put it on)."""
        p = _triple(point, "point")
        edges = np.full(3, self.cell) if size is None else _triple(size, "size")
        if (edges <= 0).any():
            raise ValueError("size is positive")
        if not self.odds.size:
            return None
        state = self.states()
        # Half the box, beyond half the voxel its middle is in.
        reach = np.ceil((edges / 2 - self.cell / 2) / self.cell - 1e-9).astype(int)
        reach = np.maximum(reach, 0)
        ok = ~_dilate(state != FREE, tuple(reach))
        for axis, n in enumerate(reach):  # the box stays in the map
            if n:
                edge = [slice(None)] * 3
                for s in (slice(0, n), slice(-n, None)):
                    edge[axis] = s
                    ok[tuple(edge)] = False
        if supported:
            # Below the box: a voxel or two, for a thin layer the free rays did not reach (the margin of the views).
            below = np.zeros_like(ok)
            full = state == OCCUPIED
            for k in (1, 2):
                n = int(reach[2]) + k
                if n < self.shape[2]:
                    below[:, :, n:] |= full[:, :, :-n]
            ok &= below
        lo, hi = self._region(region)
        inside = np.zeros_like(ok)
        inside[tuple(slice(a, b) for a, b in zip(lo, hi))] = True
        idx = np.argwhere(ok & inside)
        if not len(idx):
            return None
        c = self.centre(idx)
        d = np.linalg.norm(c - p, axis=1)
        k = int(np.argmin(d))
        return {"position": c[k].tolist(), "distance": float(d[k])}

    def obstacles(
        self,
        *,
        region: Any = None,
        unknown: bool = False,
        leave_out: list[Any] | None = None,
        most: int = 150,
    ) -> dict[str, Any]:
        """The occupied voxels (and with ``unknown`` the undecided ones) as axis-aligned boxes in
        ``utils/collision.py``'s form, which ``ik.*`` calls take as ``obstacles``. ``leave_out`` are boxes (low, high
        corner) whose voxels are no obstacle: the thing to be grasped. Boxes never cover a free voxel unless there
        are more than ``most``; then neighbouring voxels are taken together, twice as coarse until they fit, and
        ``voxel`` says how coarse."""
        if most < 1:
            raise ValueError("most is the number of boxes at most, one or more")
        state = self.states()
        full = state == OCCUPIED
        if unknown:
            full |= state == UNKNOWN
        keep = np.zeros_like(full)
        lo, hi = self._region(region)
        keep[tuple(slice(a, b) for a, b in zip(lo, hi))] = True
        for box in leave_out or []:
            a, b = self._region(box)
            keep[tuple(slice(p, q) for p, q in zip(a, b))] = False
        full &= keep
        size = 1
        while True:
            boxes = _boxes(full)
            if len(boxes) <= most:
                break
            pad = [(0, n % 2) for n in full.shape]
            full = np.pad(full, pad)
            x, y, z = (n // 2 for n in full.shape)
            full = full.reshape(x, 2, y, 2, z, 2).any(axis=(1, 3, 5))
            size *= 2
        cell = self.cell * size
        out = []
        for a, b in boxes:
            low = self.origin * self.cell + np.asarray(a) * cell
            high = self.origin * self.cell + np.asarray(b) * cell
            out.append(
                {
                    "type": "box",
                    "name": f"map/{len(out)}",
                    "position": ((low + high) / 2).tolist(),
                    "extent": (high - low).tolist(),
                    "fixed": True,
                }
            )
        return {
            "frame": "world",
            "source": "camera",
            "step": self.step,
            "voxel": cell,
            "unknown_included": bool(unknown),
            "obstacles": out,
        }

    def summary(self) -> dict[str, Any]:
        state = self.states()
        lo, hi = self.bounds
        n = np.bincount(state.reshape(-1), minlength=3)
        names = np.bincount(
            self.label[state == OCCUPIED], minlength=len(self.labels) + 1
        )
        return {
            "voxel": self.cell,
            "low": lo.tolist(),
            "high": hi.tolist(),
            "views": self.views,
            "unknown": int(n[UNKNOWN]),
            "free": int(n[FREE]),
            "occupied": int(n[OCCUPIED]),
            "labels": {
                name: int(names[i + 1])
                for i, name in enumerate(self.labels)
                if names[i + 1]
            },
        }

    def cloud(self) -> tuple[np.ndarray, np.ndarray]:
        """The occupied voxels' centres and colours: the merged cloud the works show."""
        idx = np.argwhere(self.states() == OCCUPIED)
        return self.centre(idx), self.rgb[tuple(idx.T)]

    # -- the record ------------------------------------------------------------

    def to_bytes(self, more: dict[str, Any] | None = None) -> bytes:
        """The map as a compressed ``.npz`` (numbers and one JSON text; nothing in it is unpickled)."""
        head = {
            "format": FORMAT,
            "cell": self.cell,
            "farthest": self.farthest,
            "origin": self.origin.tolist(),
            "fixed": self.fixed,
            "step": self.step,
            "views": self.views,
            "labels": self.labels,
            "source": "camera",
            **({"more": more} if more else {}),
        }
        buffer = io.BytesIO()
        np.savez_compressed(
            buffer,
            head=np.frombuffer(json.dumps(head).encode(), dtype=np.uint8),
            **{f: getattr(self, f) for f in self._FIELDS},
        )
        return buffer.getvalue()

    @classmethod
    def from_bytes(cls, raw: bytes, *, max_voxels: int = MAX_VOXELS) -> tuple[VoxelMap, dict[str, Any]]:  # fmt: skip
        """The map of :meth:`to_bytes`, and what was saved beside it. A file that is none is a ValueError."""
        try:
            with np.load(io.BytesIO(raw), allow_pickle=False) as z:
                head = json.loads(z["head"].tobytes().decode())
                if head.get("format") != FORMAT:
                    raise ValueError(f"its format is {head.get('format')!r}, not {FORMAT}")  # fmt: skip
                out = cls(head["cell"], farthest=head["farthest"], max_voxels=max_voxels)  # fmt: skip
                blank = {f: getattr(out, f) for f in cls._FIELDS}
                shape = None
                for f in cls._FIELDS:
                    a = z[f]
                    grid = a.shape[:3]
                    shape = grid if shape is None else shape
                    if (
                        a.dtype != blank[f].dtype
                        or a.ndim != blank[f].ndim
                        or grid != shape
                        or a.shape[3:] != blank[f].shape[3:]
                    ):
                        raise ValueError(f"its {f} does not fit the map")
                    setattr(out, f, a)
                out._fits(np.array(shape))
                labels = [str(n) for n in head["labels"]]
                if out.label.size and not (
                    0 <= out.label.min() and out.label.max() <= len(labels)
                ):
                    raise ValueError("its voxels name labels it does not have")
                out.labels = labels
                out.origin = np.array(head["origin"], dtype=np.int64).reshape(3)
                out.fixed = bool(head["fixed"])
                out.step, out.views = int(head["step"]), int(head["views"])
                return out, dict(head.get("more") or {})
        except ValueError as exc:
            raise ValueError(f"not a voxel map: {exc}") from None
        except Exception as exc:  # zipfile, zlib, json and KeyError, by what is broken
            raise ValueError(f"not a voxel map: {type(exc).__name__}: {exc}") from None


def _boxes(full: np.ndarray) -> list[tuple[tuple, tuple]]:
    """The true voxels as boxes [low, high): runs along x, then equal runs joined along y, then along z."""
    if not full.any():
        return []
    pad = np.pad(full, ((1, 1), (0, 0), (0, 0))).astype(np.int8)
    turn = np.diff(pad, axis=0)
    # argwhere of the transposed array lists the runs by (y, z), each in x order, so starts and ends pair up.
    a = np.argwhere(np.moveaxis(turn == 1, 0, -1))
    b = np.argwhere(np.moveaxis(turn == -1, 0, -1))
    runs = np.column_stack([a[:, 2], b[:, 2], a[:, 0], a[:, 0] + 1, a[:, 1], a[:, 1] + 1])  # fmt: skip
    for lo, same in ((2, (0, 1, 4, 5)), (4, (0, 1, 2, 3))):
        order = np.lexsort((runs[:, lo], *(runs[:, k] for k in reversed(same))))
        runs = runs[order]
        joins = np.r_[
            False,
            (runs[1:][:, same] == runs[:-1][:, same]).all(axis=1)
            & (runs[1:, lo] == runs[:-1, lo + 1]),
        ]
        first = np.nonzero(~joins)[0]
        last = np.r_[first[1:], len(runs)] - 1
        merged = runs[first].copy()
        merged[:, lo + 1] = runs[last, lo + 1]
        runs = merged
    return [((r[0], r[2], r[4]), (r[1], r[3], r[5])) for r in runs.tolist()]


__all__ = ["FREE", "OCCUPIED", "UNKNOWN", "VoxelMap"]
