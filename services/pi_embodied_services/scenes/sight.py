"""What the views show (``infra/real2sim``, numpy only): every pixel in one frame, the plane things stand on,
and the pixels of each thing that stands on it.

The frame is the support's: its plane is z = 0 and z points away from it. Which pixels are one object
is said by the views' ids, or, where there are none, found here: the pixels above the support that
hang together in an image without a jump in depth, and across the images the ones over the same spot
of the support.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from pi_embodied_services.scenes import rays
from pi_embodied_services.scenes.views import Views, ViewsError
from pi_embodied_services.utils.object_pose import filter_noise

#: The most pixels worked on: of larger views every n-th row and column is taken.
MAX_PIXELS = 2_000_000
#: Degrees the support may lean from the views' up.
SUPPORT_TILT = 10.0
#: Metres of depth within which the support is looked for, and, where the views say what the objects are, how far
#: from the box around them; and the most readings that take part in finding it.
SUPPORT_REACH = 5.0
SUPPORT_AROUND = 0.3
_SUPPORT_SAMPLE = 20_000
#: Metres a reading may be off the plane and still be the support's.
SUPPORT_TOL = 0.008
#: The least share of the readings outside the objects that has to be the support, and how far they have to
#: spread along either direction in it (a standard deviation, metres): a strip of a wall is no support.
SUPPORT_SHARE = 0.05
SUPPORT_SPREAD = 0.02
#: Metres above the support up to which a pixel is the support's, and from which one without an id counts as
#: something standing there; what is between the two says neither.
LOW = 0.005
ABOVE = 0.012
#: Metres two neighbouring pixels of one thing may be apart; or this many times what their rays are apart at that
#: depth, since a surface seen at a slant is spread over few pixels of a coarse image.
JUMP = 0.02
SLANT = 5.0
#: How many pixels wide the rim of a mask is that nobody trusts, and the least share of a mask that a piece of it
#: has to have to be the object's.
RIM = 3
PIECE = 0.1
#: The groups of two views are one thing when at least this share of either one's spot on the support, in cells
#: of :data:`CELL` metres, is the other's too or next to it: a view of one face has a spot one cell wide.
SAME_SPOT = 0.5
CELL = 0.01
#: A group without an id of fewer pixels than this is a speck: counted, and not listed.
SPECK = 10
#: The most points of a group that are kept to start a fit from.
_CLOUD = 1500


@dataclass(frozen=True)
class Sight:
    """The pixels of all views (every ``step``-th row and column), one after the other."""

    step: int
    #: Each camera's place, the size of its grid of pixels, and where its pixels begin.
    eyes: np.ndarray
    grids: tuple[tuple[int, int], ...]
    starts: tuple[int, ...]
    #: Per pixel: its camera, its direction of unit depth, the depth read (0: none), the point read, and its id
    #: (0: none; None without ids).
    view: np.ndarray
    way: np.ndarray
    seen: np.ndarray
    point: np.ndarray
    ids: np.ndarray | None

    def moved(self, frame: np.ndarray) -> Sight:
        """The same in another frame; ``frame`` (4x4) maps the points of this one."""
        turn, by = frame[:3, :3], frame[:3, 3]
        return replace(
            self,
            eyes=self.eyes @ turn.T + by,
            way=self.way @ turn.T,
            point=self.point @ turn.T + by,
        )


def sight(views: Views) -> Sight:
    """Every pixel of the views in the frame their cameras are posed in."""
    total = sum(v.depth.size for v in views.views)
    step = max(1, math.ceil(math.sqrt(total / MAX_PIXELS)))
    grids, starts, view, way, seen, ids = [], [], [], [], [], []
    at = 0
    for i, v in enumerate(views.views):
        rows, cols = np.arange(0, v.depth.shape[0], step), np.arange(0, v.depth.shape[1], step)  # fmt: skip
        r, c = (g.ravel() for g in np.meshgrid(rows, cols, indexing="ij"))
        grids.append((len(rows), len(cols)))
        starts.append(at)
        at += len(r)
        view.append(np.full(len(r), i))
        way.append(rays.ways(v.K, v.cam2world[:3, :3], r, c))
        seen.append(v.depth[r, c])
        if v.ids is not None:
            ids.append(v.ids[r, c])
    eyes = np.stack([v.cam2world[:3, 3] for v in views.views])
    view, way, seen = np.concatenate(view), np.concatenate(way), np.concatenate(seen)
    return Sight(
        step=step,
        eyes=eyes,
        grids=tuple(grids),
        starts=tuple(starts),
        view=view,
        way=way,
        seen=seen,
        point=eyes[view] + seen[:, None] * way,
        ids=np.concatenate(ids) if ids else None,
    )


# ---------------------------------------------------------------------------
# The support


def _lean(up: np.ndarray, normal: np.ndarray) -> float:
    return math.degrees(math.acos(min(1.0, float(up @ normal))))


def support(s: Sight, up: np.ndarray) -> tuple[np.ndarray, float, dict]:
    """The plane the things stand on, as its normal and its height along it, and what is known of it;
    ViewsError when there is none.

    Where the views say what the objects are it is looked for near them first: the floor behind a small table
    can fill more of the images than the table does."""
    read = (s.seen > 0) & (s.seen <= SUPPORT_REACH)
    if s.ids is None:
        return _plane(s, read, up)
    read &= s.ids == 0
    asked = s.point[(s.ids > 0) & (s.seen > 0)]
    if len(asked):
        off = np.maximum(asked.min(0) - s.point, s.point - asked.max(0))
        near = np.linalg.norm(np.maximum(off, 0.0), axis=1) <= SUPPORT_AROUND
        try:
            return _plane(s, read & near, up)
        except ViewsError:
            pass
    return _plane(s, read, up)


def _plane(
    s: Sight, read: np.ndarray, up: np.ndarray
) -> tuple[np.ndarray, float, dict]:
    """The plane most of the readings ``read`` lie on among those within :data:`SUPPORT_TILT` of level.

    Every direction of a grid over the cone about ``up`` is tried, and along each the readings are counted
    in steps of a centimetre: so a table at any height and leaning by some degrees is found in one pass,
    and nothing is drawn at random. The readings near the best plane then place it by least squares, a
    reading of depth z weighing by 1/z^4, since a depth's error grows with its square."""
    index = np.flatnonzero(read)
    if len(index) < 3:
        raise ViewsError(
            f"the views show no support: outside the objects nothing is read within {SUPPORT_REACH:g} m"
        )
    points, weight = s.point[index], s.seen[index] ** -4.0
    some = points[:: math.ceil(len(points) / _SUPPORT_SAMPLE)]
    # A grid of directions a degree apart, in two axes across up.
    side = np.eye(3)[int(np.argmin(np.abs(up)))]
    e1 = np.cross(up, side) / np.linalg.norm(np.cross(up, side))
    e2 = np.cross(up, e1)
    span = np.arange(-SUPPORT_TILT, SUPPORT_TILT + 1)
    a, b = (g.ravel() for g in np.meshgrid(span, span, indexing="ij"))
    inside = np.hypot(a, b) <= SUPPORT_TILT
    tilt = np.tan(np.radians(np.stack([a[inside], b[inside]])))
    normals = up + tilt[0][:, None] * e1 + tilt[1][:, None] * e2
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    heights = np.floor(some @ normals.T / 0.01).astype(np.int64)
    low = int(heights.min())
    bins = int(heights.max()) - low + 2
    flat = (heights - low) + bins * np.arange(len(normals))
    count = np.bincount(flat.ravel(), minlength=bins * len(normals)).reshape(-1, bins)
    # A plane between two steps fills both.
    count = count[:, :-1] + count[:, 1:]
    k, h = np.unravel_index(int(count.argmax()), count.shape)
    normal, height = normals[k], (low + int(h) + 1) * 0.01
    near = np.zeros(len(points), dtype=bool)
    for tol in [2.5 * SUPPORT_TOL, 1.5 * SUPPORT_TOL] + [SUPPORT_TOL] * 20:
        now = np.abs(points @ normal - height) <= tol
        if tol == SUPPORT_TOL and np.array_equal(now, near):
            break
        near = now
        if near.sum() < 3:
            break
        p, w = points[near], weight[near] / weight[near].sum()
        centre = w @ p
        # The direction the readings spread least along.
        _, axes = np.linalg.eigh((p - centre).T @ ((p - centre) * w[:, None]))
        normal = axes[:, 0] * (1 if axes[:, 0] @ up > 0 else -1)
        height = float(normal @ centre)
    share, lean = float(near.mean()), _lean(up, normal)
    spread = 0.0
    if near.sum() >= 3:
        # Not weighed: a wall's strip is thin wherever its readings are.
        p = points[near] - points[near].mean(0)
        spread = math.sqrt(max(0.0, float(np.linalg.eigvalsh(p.T @ p / len(p))[1])))
    if share < SUPPORT_SHARE or spread < SUPPORT_SPREAD or lean > SUPPORT_TILT:
        raise ViewsError(
            f"the views show no support: the most level plane found holds {share:.1%} of the readings outside "
            f"the objects, spread by {spread:.3f} m, and leans {lean:.1f} degrees from up; it takes "
            f"{SUPPORT_SHARE:.0%}, {SUPPORT_SPREAD:g} m and at most {SUPPORT_TILT:g} degrees"
        )
    off = np.abs(points[near] @ normal - height)
    known = {"readings": int(near.sum()), "share": round(share, 4), "tilt_deg": round(lean, 3), "median_off_m": round(float(np.median(off)), 5)}  # fmt: skip
    return normal, height, known


def level(normal: np.ndarray, height: float) -> np.ndarray:
    """The frame (4x4, mapping the views' points) in which that plane is z = 0: the shortest turn that takes its
    normal to z, so that directions along it stay as near as they can to what they were."""
    x, y, z = normal
    # Rodrigues' formula for the turn from the normal to z; its axis is (y, -x, 0).
    c = 1 / (1 + z)
    turn = np.array([[1 - x * x * c, -x * y * c, -x], [-x * y * c, 1 - y * y * c, -y], [x, y, z]])  # fmt: skip
    out = np.eye(4)
    out[:3, :3], out[2, 3] = turn, -height
    return out


# ---------------------------------------------------------------------------
# The things on it


@dataclass(frozen=True)
class Group:
    """The pixels that show one thing."""

    #: Its name in the views' objects, or None where the views name none.
    name: str | None
    #: Of the pixels with a reading, and the views they are in.
    pixels: np.ndarray
    views: tuple[int, ...]
    #: Whether it runs into the image's edge in each of those views.
    cut: tuple[bool, ...]
    #: Some of its points without stray ones, what a fit starts from.
    cloud: np.ndarray


def components(n: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The lowest node each of ``n`` nodes hangs together with, over the edges ``a[i]``-``b[i]``."""
    root = np.arange(n)
    while True:
        low, high = np.minimum(root[a], root[b]), np.maximum(root[a], root[b])
        if np.array_equal(low, high):
            return root
        np.minimum.at(root, high, low)
        while not np.array_equal(root[root], root):
            root = root[root]


def _cloud(points: np.ndarray) -> np.ndarray:
    some = points[:: math.ceil(len(points) / _CLOUD)]
    # Readings between a thing and what is behind it hang in the air alone.
    clear = filter_noise(some, eps=0.02, min_samples=6)
    return clear if len(clear) >= len(some) // 2 else some


def _group(s: Sight, name: str | None, pixels: np.ndarray) -> Group:
    views, cut = [], []
    for v in np.unique(s.view[pixels]):
        rows, cols = np.divmod(pixels[s.view[pixels] == v] - s.starts[v], s.grids[v][1])
        high, wide = s.grids[v]
        edge = rows.min() == 0 or cols.min() == 0 or rows.max() == high - 1 or cols.max() == wide - 1  # fmt: skip
        views.append(int(v))
        cut.append(bool(edge))
    return Group(name, pixels, tuple(views), tuple(cut), _cloud(s.point[pixels]))


def _hanging(s: Sight, label: np.ndarray) -> np.ndarray:
    """The lowest pixel each pixel hangs together with: neighbours of one label (0 is none) without a
    :data:`JUMP` between their points."""
    a, b = [], []
    for start, (high, wide) in zip(s.starts, s.grids):
        index = np.arange(start, start + high * wide).reshape(high, wide)
        for one, other in ((index[:, :-1], index[:, 1:]), (index[:-1], index[1:])):
            one, other = one.ravel(), other.ravel()
            both = (label[one] > 0) & (label[one] == label[other])
            one, other = one[both], other[both]
            across = s.seen[one] * np.linalg.norm(s.way[one] - s.way[other], axis=1)
            close = np.linalg.norm(s.point[one] - s.point[other], axis=1) <= np.maximum(JUMP, SLANT * across)  # fmt: skip
            a.append(one[close])
            b.append(other[close])
    return components(len(label), np.concatenate(a), np.concatenate(b))


def settled(s: Sight) -> np.ndarray:
    """The ids of masks a model or a person drew, with their rims where the depth puts them.

    Such a mask ends some pixels beside the object: on the ground, on a wall behind it, or short of its edge.
    So a mask takes in the unnamed pixels up to :data:`RIM` around it, and of all these the ones that lie on
    the support, and the pieces that hang apart from the rest, are not the object's."""
    label = s.ids.copy()
    for start, (high, wide) in zip(s.starts, s.grids):
        grid = label[start : start + high * wide].reshape(high, wide)
        for _ in range(RIM):
            edge = np.pad(grid, 1)
            beside = np.max([edge[:-2, 1:-1], edge[2:, 1:-1], edge[1:-1, :-2], edge[1:-1, 2:]], axis=0)  # fmt: skip
            grid[...] = np.where(grid == 0, beside, grid)
    label = np.where((s.seen > 0) & (s.point[:, 2] > LOW), label, 0)
    piece = _hanging(s, label)
    # Of each piece and of each mask in each view, the pixels that were in the mask to begin with.
    drawn = np.where(s.ids == label, label, 0)
    held = np.bincount(piece, weights=drawn > 0, minlength=len(label))[piece]
    mask = label + (int(label.max()) + 1) * s.view
    whole = np.bincount(mask, weights=drawn > 0)[mask]
    return np.where((label > 0) & (held >= PIECE * whole) & (held > 0), label, 0)


def named(s: Sight, objects: tuple[str, ...], drawn: bool = False) -> list[Group]:
    """One group per object of the views, in their order; one without a reading has no pixels. ``drawn`` masks
    are :func:`settled` first."""
    ids = settled(s) if drawn else s.ids
    out = []
    for k, name in enumerate(objects):
        pixels = np.flatnonzero((ids == k + 1) & (s.seen > 0))
        out.append(_group(s, name, pixels) if len(pixels) else Group(name, pixels, (), (), np.zeros((0, 3))))  # fmt: skip
    return out


def _spot(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The cells of the support under the points, as one number each, and those cells with the ones next to them."""
    cell = np.floor(points[:, :2] / CELL).astype(np.int64)
    spot = np.unique(cell[:, 0] * (1 << 24) + cell[:, 1])
    beside = [i * (1 << 24) + j for i in (-1, 0, 1) for j in (-1, 0, 1)]
    return spot, np.unique(spot[:, None] + beside)


def found(s: Sight) -> tuple[list[Group], dict]:
    """The things above the support in views without ids, the ones of the most pixels first, and the specks:
    how many groups were too small to list, and their pixels."""
    above = (s.seen > 0) & (s.point[:, 2] > ABOVE)
    root = _hanging(s, above.astype(np.int64))
    index = np.flatnonzero(above)
    index = index[np.argsort(root[index], kind="stable")]
    parts = np.split(index, np.flatnonzero(np.diff(root[index])) + 1)
    parts = sorted((p for p in parts if len(p)), key=lambda p: (-len(p), p[0]))
    specks = [p for p in parts if len(p) < SPECK]
    parts = [p for p in parts if len(p) >= SPECK]
    view = [int(s.view[p[0]]) for p in parts]
    spot = [_spot(s.point[p]) for p in parts]
    height = [np.quantile(s.point[p, 2], (0.02, 0.98)) for p in parts]
    a, b = [], []
    for i in range(len(parts)):
        for j in range(i):
            # Two groups of one view are two things: something parts them there.
            if view[i] == view[j]:
                continue
            share = max(np.isin(spot[m][0], spot[n][1]).mean() for m, n in ((i, j), (j, i)))  # fmt: skip
            # One over the other (a gripper above a box) shares the spot and no height.
            level_ = min(height[i][1], height[j][1]) > max(height[i][0], height[j][0])
            if share >= SAME_SPOT and level_:
                a.append(i)
                b.append(j)
    root = components(len(parts), np.array(a, dtype=int), np.array(b, dtype=int))
    groups = joined(s, [[parts[i] for i in np.flatnonzero(root == r)] for r in np.unique(root)])  # fmt: skip
    return groups, {"groups": len(specks), "pixels": sum(len(p) for p in specks)}


def joined(s: Sight, sets: list[list[np.ndarray]]) -> list[Group]:
    """One group without a name for each set of pixels' parts, the one of the most pixels first."""
    groups = [_group(s, None, np.sort(np.concatenate(parts))) for parts in sets]
    return sorted(groups, key=lambda g: (-len(g.pixels), g.pixels[0]))
