"""How deep two geoms are in each other, from their shapes and poses alone (numpy; scipy for a mesh).

The asset checks (``asset_check.py``) ask this of every pair of geoms of different links, and the
scene audit (``audit.py``) of every pair of geoms that can meet. It is not asked of MuJoCo: its
collider (3.3.0) lists no contact for a cylinder that shares its centre with a box, a cylinder or a
capsule, nor for many boxes that pierce each other, and ``mj_geomDistance`` says 0 for the first
kind too.

The depth is the shortest way one of the two must be moved to part them, and negative when they are
apart. All shapes are convex, so along any unit direction ``d`` the sum of their reaches less the
distance of their centres is at least the depth, and the depth is the least of it over all
directions. A value computed here is therefore never under the true depth (but for rounding): a pair
that is found clear is clear. What has to be shown is that a direction close enough to the best one
is always looked at:

- a sphere is a point and a capsule a segment, each with a radius around it, which only adds to the
  depth. Two of them, or one and a solid its segment misses, are measured by distance (:data:`EXACT`);
- two boxes, or a box and a segment, are measured by the separating axes, which are all there are;
- a cylinder is held to the separating axes of a prism inscribed in it, and measured along them as
  the cylinder it is. The prism falls short of the cylinder by at most ``r (1 - cos(pi / n))``, so the
  value is at most that much over the true depth; ``n`` is taken for that to be under :data:`CHORD`;
- a mesh is the convex hull of its vertices. What one shape can be moved by without parting from the other
  is a convex solid too, the Minkowski difference of the two, and its faces are all the directions there are
  (:func:`_hulls`). They are found for the pairs that no cheap direction parts.

So a value over 0 is over the true depth by at most :data:`CHORD` per cylinder (or no more than what
the caller is after: :func:`depths`). A value under 0 says that the two are apart by at least that much;
they may be farther apart.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

#: The kinds of shape. A plane is the half-space below the z of its own frame.
PLANE, SPHERE, CAPSULE, BOX, CYLINDER, MESH = range(6)
KINDS = {"plane": PLANE, "sphere": SPHERE, "capsule": CAPSULE, "box": BOX, "cylinder": CYLINDER}  # fmt: skip
#: Metres a value may be over the true depth for each cylinder of the pair, and for a pair measured by distance.
CHORD = 1e-4
EXACT = 1e-9
#: Pairs whose bounding spheres are this far apart are not looked at any closer.
APART = 0.01
#: The sides of the prism tried first, and the fewest of the one that decides: a power of two times this.
COARSE, FINE = 8, 64
#: The most directions measured at once, and the most poses of pairs: what bounds the memory.
_AT_ONCE = 1 << 20
_POSES = 1 << 16
#: The most directions a sweep measures before it looks again at what it has found and spent.
_PART = 1 << 24
#: What looking at a pair costs beside the directions measured for it, counted in them.
_LOOK = 100


@dataclass(frozen=True)
class Shapes:
    """N shapes: their kinds, sizes (MuJoCo's: a box's half edges; the radius and half the length of a
    cylinder or a capsule; a sphere's radius), centres and rotations."""

    kind: np.ndarray
    size: np.ndarray
    pos: np.ndarray
    mat: np.ndarray
    #: For a mesh, which of ``meshes`` it is: the vertices (V, 3) in its own frame. None when there is no mesh.
    mesh: np.ndarray | None = None
    meshes: tuple[np.ndarray, ...] = ()

    def __len__(self) -> int:
        return len(self.kind)

    def take(self, index) -> Shapes:
        mesh = None if self.mesh is None else self.mesh[index]
        return Shapes(self.kind[index], self.size[index], self.pos[index], self.mat[index], mesh, self.meshes)  # fmt: skip

    def corners(self, i: int) -> np.ndarray:
        """The vertices of shape ``i``, a mesh, turned as it is, from its own origin."""
        return self.meshes[self.mesh[i]] @ self.mat[i].T

    def bound(self) -> np.ndarray:
        """The radius of each shape's bounding sphere."""
        s, k = self.size, self.kind
        if self.mesh is not None:
            far = [np.linalg.norm(m, axis=1).max() for m in self.meshes]
            far = np.array([*far, 0.0])[np.where(k == MESH, self.mesh, -1)]
            rest = replace(self, kind=np.where(k == MESH, PLANE, k), mesh=None)
            return np.where(k == MESH, far, rest.bound())
        return np.select(
            [k == SPHERE, k == CAPSULE, k == CYLINDER, k == PLANE],
            [s[:, 0], s[:, 0] + s[:, 1], np.hypot(s[:, 0], s[:, 1]), 0.0],
            np.linalg.norm(s, axis=1),
        )


@dataclass(frozen=True)
class Motion:
    """What a joint does to the parts it moves: a turn about ``axis`` through ``anchor``, or a way along it."""

    hinge: bool
    axis: np.ndarray
    anchor: np.ndarray

    def move(self, shapes: Shapes, by: np.ndarray) -> Shapes:
        """Shape i moved by ``by[i]`` (rad or m)."""
        if not self.hinge:
            return replace(shapes, pos=shapes.pos + by[:, None] * self.axis)
        x, y, z = self.axis
        cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        turn = (
            np.eye(3)
            + np.sin(by)[:, None, None] * cross
            + (1 - np.cos(by))[:, None, None] * (cross @ cross)
        )
        pos = self.anchor + np.einsum("nij,nj->ni", turn, shapes.pos - self.anchor)
        return replace(shapes, pos=pos, mat=turn @ shapes.mat)


def _reach(s: Shapes, d: np.ndarray, core: bool = False) -> np.ndarray:
    """How far each shape reaches from its centre along its directions ``d`` (N, M, 3); with ``core`` a
    sphere's or a capsule's radius is left out."""
    along = np.abs(d @ s.mat)
    if s.kind[0] == BOX:
        return np.einsum("nmk,nk->nm", along, s.size)
    r, half = s.size[:, :1], s.size[:, 1:2]
    if s.kind[0] == SPHERE:
        return np.zeros(d.shape[:2]) if core else np.broadcast_to(r, d.shape[:2])
    end = half * along[:, :, 2]
    if s.kind[0] == CYLINDER:
        return end + r * np.sqrt(np.maximum(0.0, 1 - along[:, :, 2] ** 2))
    return end if core else end + r


def _faces(s: Shapes, sides: int) -> tuple[np.ndarray, np.ndarray]:
    """The normals and the edges of N shapes of one kind (N, m, 3), each up to its sign."""
    n = len(s)
    columns = np.swapaxes(s.mat, 1, 2)
    if s.kind[0] == BOX:
        return columns, columns
    if s.kind[0] == SPHERE:
        return np.zeros((n, 0, 3)), np.zeros((n, 0, 3))
    if s.kind[0] == CAPSULE:
        return np.zeros((n, 0, 3)), columns[:, 2:]
    # Half the sides: the others are parallel to them.
    a = np.pi * (2 * np.arange(sides // 2) + 1) / sides
    zero, x, y = np.zeros_like(a), np.cos(a), np.sin(a)
    up = [[0.0, 0.0, 1.0]]
    normals = np.concatenate([up, np.stack([x, y, zero], 1)])
    edges = np.concatenate([up, np.stack([-y, x, zero], 1)])
    return normals @ columns, edges @ columns


def _axes(a: Shapes, b: Shapes, sides: tuple[int, int]) -> np.ndarray:
    """The least overlap of the N pairs (one kind each side) along the separating axes of their cores."""
    na, ea = _faces(a, sides[0])
    nb, eb = _faces(b, sides[1])
    cross = np.cross(ea[:, :, None], eb[:, None, :]).reshape(len(a), -1, 3)
    d = np.concatenate([na, nb, cross], axis=1)
    length = np.linalg.norm(d, axis=2)
    # Parallel edges have no cross product, and need none: the normals and the other edges give every axis.
    d = d / np.maximum(length, 1e-12)[:, :, None]
    gap = np.abs(np.einsum("nmk,nk->nm", d, b.pos - a.pos))
    value = _reach(a, d, core=True) + _reach(b, d, core=True) - gap
    return np.where(length > 1e-9, value, np.inf).min(axis=1)


def _count(kind: int, sides: int) -> tuple[int, int]:
    """How many normals and edges :func:`_faces` gives."""
    return {BOX: (3, 3), SPHERE: (0, 0), CAPSULE: (0, 1)}.get(kind, (1 + sides // 2,) * 2)  # fmt: skip


def _sides(s: Shapes) -> np.ndarray:
    """The sides of the prism that is within :data:`CHORD` of each shape (:data:`FINE` for no cylinder)."""
    sides = np.full(len(s), FINE)
    if len(s) and s.kind[0] == CYLINDER:
        while (short := s.size[:, 0] * (1 - np.cos(np.pi / sides)) > CHORD).any():
            sides = np.where(short, 2 * sides, sides)
    return sides


def _solids(a: Shapes, b: Shapes, over: float) -> tuple[np.ndarray, int]:
    """:func:`_axes` for N pairs of one kind each side, as fine as :func:`depths` says where a coarse look
    finds more than ``over``; and the directions measured."""
    kinds = int(a.kind[0]), int(b.kind[0])
    value, work = np.full(len(a), np.inf), 0

    def measure(index, sides):
        nonlocal work
        (na, ea), (nb, eb) = (_count(k, s) for k, s in zip(kinds, sides))
        each = na + nb + ea * eb
        work += each * len(index)
        step = max(1, _AT_ONCE // each)
        for k in range(0, len(index), step):
            part = index[k : k + step]
            value[part] = np.minimum(value[part], _axes(a.take(part), b.take(part), sides))  # fmt: skip

    measure(np.arange(len(a)), (COARSE, COARSE))
    if CYLINDER in kinds:
        left = np.flatnonzero(value > over)
        fine = np.stack([_sides(a.take(left)), _sides(b.take(left))], 1)
        for sides in np.unique(fine, axis=0):
            measure(left[(fine == sides).all(axis=1)], tuple(int(n) for n in sides))
    return value, work


def _segments(a: Shapes, b: Shapes) -> np.ndarray:
    """The distance of the segments (or points) inside N pairs of spheres and capsules."""
    u, v = a.mat[:, :, 2], b.mat[:, :, 2]
    la = np.where(a.kind == CAPSULE, a.size[:, 1], 0.0)
    lb = np.where(b.kind == CAPSULE, b.size[:, 1], 0.0)
    w = b.pos - a.pos
    dot = lambda x, y: np.einsum("nk,nk->n", x, y)  # noqa: E731

    def to(p, line, half):  # from the points p to a segment around the origin
        t = np.clip(dot(p, line), -half, half)
        return np.linalg.norm(p - t[:, None] * line, axis=1)

    # The nearest points are an end of one and a point of the other, or both are inside.
    best = np.minimum.reduce(
        [to(w + s * lb[:, None] * v, u, la) for s in (-1, 1)]
        + [to(s * la[:, None] * u - w, v, lb) for s in (-1, 1)]
    )
    c, wu, wv = dot(u, v), dot(w, u), dot(w, v)
    det = np.maximum(1 - c * c, 1e-300)
    s, t = (wu - c * wv) / det, (c * wu - wv) / det
    inside = (1 - c * c > 1e-12) & (np.abs(s) <= la) & (np.abs(t) <= lb)
    apart = np.linalg.norm(w + t[:, None] * v - s[:, None] * u, axis=1)
    return np.where(inside, np.minimum(best, apart), best)


def _to_solid(a: Shapes, b: Shapes) -> np.ndarray:
    """The distance of the segments (or points) inside N spheres or capsules ``a`` to boxes or cylinders ``b``."""
    at = np.einsum("nji,nj->ni", b.mat, a.pos - b.pos)
    way = np.einsum("nji,nj->ni", b.mat, a.mat[:, :, 2])
    way = way * np.where(a.kind == CAPSULE, a.size[:, 1], 0.0)[:, None]

    def off(t):
        p = np.abs(at + t[:, None] * way)
        if b.kind[0] == BOX:
            return np.linalg.norm(np.maximum(p - b.size, 0.0), axis=1)
        side = np.maximum(np.hypot(p[:, 0], p[:, 1]) - b.size[:, 0], 0.0)
        return np.hypot(side, np.maximum(p[:, 2] - b.size[:, 1], 0.0))

    low, high = np.full(len(a), -1.0), np.ones(len(a))
    if a.kind[0] == SPHERE:
        return off(low)
    # The distance to a convex shape is convex along a line: a third of the interval goes at a time.
    for _ in range(60):
        third = (high - low) / 3
        left = off(low + third) < off(high - third)
        low, high = np.where(left, low, low + third), np.where(left, high - third, high)
    return off((low + high) / 2)


def _core(s: Shapes, i: int) -> np.ndarray:
    """The corners of shape ``i`` from its centre: a sphere's point, a capsule's segment, a cylinder's prism."""
    kind, size, turn = int(s.kind[i]), s.size[i], s.mat[i].T
    if kind == MESH:
        return s.corners(i)
    if kind == SPHERE:
        return np.zeros((1, 3))
    if kind == CAPSULE:
        return np.array([[0, 0, -size[1]], [0, 0, size[1]]]) @ turn
    if kind == BOX:
        return np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * size @ turn  # fmt: skip
    n = int(_sides(s.take([i]))[0])
    a = 2 * np.pi * np.arange(n) / n
    rim = np.stack([size[0] * np.cos(a), size[0] * np.sin(a)], 1)
    return np.concatenate([np.insert(rim, 2, z, axis=1) for z in (-size[1], size[1])]) @ turn  # fmt: skip


def _to_triangles(corners: np.ndarray) -> float:
    """The distance of the origin to the nearest of M triangles (M, 3, 3)."""
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    dot = lambda x, y: np.einsum("nk,nk->n", x, y)  # noqa: E731
    best = np.full(len(a), np.inf)
    for p, q in ((a, b), (b, c), (c, a)):
        way = q - p
        t = np.clip(-dot(p, way) / np.maximum(dot(way, way), 1e-300), 0.0, 1.0)
        best = np.minimum(best, np.linalg.norm(p + t[:, None] * way, axis=1))
    normal = np.cross(b - a, c - a)
    length = np.linalg.norm(normal, axis=1)
    # Over a triangle's inside the way to its plane is the shortest: on the same side of all three edges.
    side = np.stack([dot(np.cross(q - p, -p), normal) for p, q in ((a, b), (b, c), (c, a))])  # fmt: skip
    over = (side >= 0).all(axis=0) & (length > 1e-14)
    flat = np.abs(dot(a, normal)) / np.maximum(length, 1e-300)
    return float(np.where(over, np.minimum(best, flat), best).min())


def _hulls(a: Shapes, b: Shapes, over: float) -> tuple[np.ndarray, int]:
    """:func:`depths` for N pairs of a shape and a mesh ``b``."""
    from scipy.spatial import ConvexHull

    round_ = a.kind[0] in (SPHERE, CAPSULE)
    value, work = np.empty(len(a)), 0
    for i in range(len(a)):
        one, w = a.take([i]), b.pos[i] - a.pos[i]
        radius = float(a.size[i, 0]) if round_ else 0.0
        mine, theirs = _core(a, i), b.corners(i)

        def reach(d):
            if a.kind[0] == CYLINDER:
                return _reach(one, d[None])[0]
            return (d @ mine.T).max(axis=1)

        # The way between the centres, and the axes of both frames: most pairs that are apart are parted by one.
        d = np.concatenate([w[None], a.mat[i].T, b.mat[i].T])
        length = np.linalg.norm(d, axis=1)
        d = d[length > 1e-12] / length[length > 1e-12][:, None]
        d = np.concatenate([d, -d])
        cheap = radius + (reach(d) + (-d @ theirs.T).max(axis=1) - d @ w).min()
        work += _LOOK
        if cheap <= min(over, 0.0):
            value[i] = cheap
            continue
        # The shapes' centres apart by ``x`` meet when x is a corner of ``a`` less one of ``b``, or between such.
        both = (mine[:, None] - theirs[None]).reshape(-1, 3) - w
        got = ConvexHull(both)
        work += len(both)
        normal, off = got.equations[:, :3], got.equations[:, 3]
        if off.max() > 0 and round_:
            value[i] = radius - _to_triangles(both[got.simplices])
        elif a.kind[0] == CYLINDER:
            value[i] = (reach(normal) + (-normal @ theirs.T).max(axis=1) - normal @ w).min()  # fmt: skip
        else:
            value[i] = radius - off.max()
    return value, work


def _alike(a: Shapes, b: Shapes, over: float) -> tuple[np.ndarray, int]:
    """:func:`depths` for N pairs of one kind each side, the kinds in order."""
    if b.kind[0] == MESH and a.kind[0] == PLANE:
        up, rise = a.mat[:, :, 2], b.pos - a.pos
        low = [((b.corners(i) + rise[i]) @ up[i]).min() for i in range(len(b))]
        return -np.array(low), len(a)
    if b.kind[0] == MESH:
        return _hulls(a, b, over)
    if a.kind[0] == PLANE:
        up = a.mat[:, :, 2]
        height = np.einsum("nk,nk->n", b.pos - a.pos, up)
        return _reach(b, up[:, None])[:, 0] - height, len(a)
    if a.kind[0] in (BOX, CYLINDER):
        return _solids(a, b, over)
    if b.kind[0] in (SPHERE, CAPSULE):
        return a.size[:, 0] + b.size[:, 0] - _segments(a, b), len(a)
    gap, work = _to_solid(a, b), 120 * len(a)
    value = a.size[:, 0] - gap
    into = np.flatnonzero(gap <= 0)
    if len(into):
        core, more = _solids(
            a.take(into), b.take(into), max(0.0, over - a.size[into, 0].max())
        )
        # A segment that enters the solid is in it by 0 at least.
        value[into] += np.maximum(core, 0.0)
        work += more
    return value, work


def depths(a: Shapes, b: Shapes, over: float = 0.0, within: float = APART) -> tuple[np.ndarray, int]:  # fmt: skip
    """How deep shape i of ``a`` is in shape i of ``b`` (m; the module doc says how exactly), and how many
    directions were measured for it all, which is what the time goes by. A depth no greater than ``over``
    only says that the true one is no greater than it: a cylinder is not measured finely for less. Of two shapes
    whose bounding spheres are ``within`` or farther apart, that distance is all that is told."""
    apart = np.linalg.norm(b.pos - a.pos, axis=1)
    plane = (a.kind == PLANE) | (b.kind == PLANE)
    value = a.bound() + b.bound() - apart
    near = np.flatnonzero(plane | (value > -within))
    work = _LOOK * len(a)
    first = np.where(a.kind[near] <= b.kind[near], a.kind[near], b.kind[near])
    pairs = first * 8 + np.maximum(a.kind[near], b.kind[near])
    for pair in np.unique(pairs):
        index = near[pairs == pair]
        for way, x, y in ((True, a, b), (False, b, a)):
            part = index[(a.kind[index] <= b.kind[index]) == way]
            if len(part):
                value[part], more = _alike(x.take(part), y.take(part), over)
                work += more
    return value, work


def of_model(model, data, geoms=None) -> Shapes:
    """The geoms of a loaded MuJoCo model where ``data`` has them, or those of the ids ``geoms``. Of the kinds the
    compiler writes, the ground's plane included: any other is a KeyError."""
    import mujoco

    kinds = {int(getattr(mujoco.mjtGeom, f"mjGEOM_{name.upper()}")): kind for name, kind in KINDS.items()}  # fmt: skip
    kinds[int(mujoco.mjtGeom.mjGEOM_MESH)] = MESH
    at = np.arange(model.ngeom) if geoms is None else np.asarray(geoms, dtype=int)
    kind = np.array([kinds[int(k)] for k in model.geom_type[at]], dtype=int)
    mesh, meshes = None, ()
    if (kind == MESH).any():
        used, which = np.unique(model.geom_dataid[at], return_inverse=True)
        mesh = which.reshape(-1)
        # MuJoCo's vertices are in the frame its geom_xpos and geom_xmat are of, not the file's.
        spans = [(model.mesh_vertadr[m], model.mesh_vertnum[m]) if m >= 0 else (0, 1) for m in used]  # fmt: skip
        meshes = tuple(model.mesh_vert[k : k + n].astype(np.float64) for k, n in spans)
    return Shapes(
        kind,
        model.geom_size[at],
        data.geom_xpos[at],
        data.geom_xmat[at].reshape(-1, 3, 3),
        mesh,
        meshes,
    )


def overlapping(shapes: Shapes, group: np.ndarray, skip=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """The pairs of shapes of different groups that are in each other: the lower index of each, the higher,
    and how deep (:func:`depths`). ``skip(a, b)`` says which pairs of these indices are not asked about."""
    a, b = np.triu_indices(len(shapes), 1)
    other = group[a] != group[b]
    if skip is not None:
        other &= ~skip(a, b)
    a, b, depth = a[other], b[other], np.zeros(int(other.sum()))
    for k in range(0, len(a), _POSES):
        part = slice(k, k + _POSES)
        depth[part], _ = depths(shapes.take(a[part]), shapes.take(b[part]))
    into = depth > 0
    return a[into], b[into], depth[into]


@dataclass(frozen=True)
class Swept:
    """What a sweep found: the greatest depth at a pose it looked at, with its pair (indices) and where the joint
    was; and the pair it gave up on, None when it looked closely enough at all of them."""

    depth: float
    pair: tuple[int, int] | None
    at: float | None
    poses: int
    unsure: tuple[int, int] | None


def _at_once(a: Shapes, b: Shapes) -> int:
    """How many pairs of a shape of ``a`` and one of ``b`` can be measured without going over :data:`_PART`."""

    def edges(s):
        sides = _sides(s.take(np.flatnonzero(s.kind == CYLINDER)))
        return _count(CYLINDER, int(sides.max()))[1] if len(sides) else 3

    # The normals of both and the crosses of their edges, of the shape with the most of them.
    return max(1, min(_POSES, _PART // ((edges(a) + 2) * (edges(b) + 2))))


def sweep(
    still: Shapes,
    moved: Shapes,
    levers: np.ndarray,
    motion: Motion,
    span: tuple[float, float, float],
    allowed: float,
    slack: float,
    grid: int,
    most: int,
    skip=None,
) -> Swept:
    """Every shape of ``moved`` against every one of ``still`` while the joint goes from ``span[0]`` to
    ``span[1]``; the shapes are given where they are with the joint at ``span[2]``.

    A shape no point of which goes more than ``levers`` metres per unit of the joint cannot be deeper
    by more than that times the unit: between two poses at which a pair is ``f`` and ``g`` deep and the
    shape goes ``w``, it is nowhere deeper than ``(f + g + w) / 2``. So after ``grid`` equal poses each
    interval in which some pair could be deeper than ``allowed + slack`` is halved until none is left.
    A pair over ``allowed`` ends the search. So does having measured ``most`` directions, but for the
    :data:`_PART` it was at and another to tell which pair is the closest: a pair that is all but ``allowed``
    deep the whole of a long way would take very many poses, and large round shapes take many directions each.
    ``skip(a, b)`` says which pairs of ``still`` and ``moved`` are not looked at."""
    low, high, rest = span
    a, b = (g.ravel() for g in np.meshgrid(np.arange(len(still)), np.arange(len(moved)), indexing="ij"))  # fmt: skip
    if skip is not None:
        kept = ~skip(a, b)
        a, b = a[kept], b[kept]
    seen, work, step = 0, 0, _at_once(still, moved)
    best, unsure = (0.0, None, None), None
    # How deep each pair was found at most, and where.
    deepest, where = np.full(len(a), -np.inf), np.full(len(a), rest)

    def measure(pairs, at, over):
        return depths(still.take(a[pairs]), motion.move(moved.take(b[pairs]), at - rest), over)  # fmt: skip

    def closest(pairs):
        """The pair of these that came closest to a collision. What a search finds of a pair with cylinders may be
        over its true depth by much, and by more than for the next pair: each is measured finely where it was found
        the deepest, or those found so are when there are too many."""
        pairs = pairs[np.argsort(-deepest[pairs], kind="stable")][:step]
        k = pairs[int(measure(pairs, where[pairs], -np.inf)[0].argmax())]
        return int(a[k]), int(b[k])

    def look(i, at):
        """How deep the pairs ``i`` are at the poses ``at``, or None when that ended the search."""
        nonlocal seen, work, best, unsure
        out, done, over = np.empty(len(i)), 0, False
        while done < len(i) and not over:
            part, q = i[done : done + step], at[done : done + step]
            # What would be the deepest so far is measured finely, so that its depth is told as it is.
            got, more = measure(part, q, best[0])
            out[done : done + step] = got
            work, done = work + more, done + len(part)
            # A pair is in a part at many poses: the deepest of them is written last.
            up = np.argsort(got, kind="stable")
            up = up[got[up] > deepest[part[up]]]
            deepest[part[up]], where[part[up]] = got[up], q[up]
            k = int(got.argmax())
            if got[k] > best[0]:
                best = (float(got[k]), (int(a[part[k]]), int(b[part[k]])), float(q[k]))
            if best[0] > allowed:
                over = True
            elif work > most and done < len(i):
                unsure, over = closest(np.unique(i)), True
        seen += len(np.unique(at[:done]))
        return None if over else out

    # Pose by pose, so that what is deep at the first one is found first.
    poses, pair = np.linspace(low, high, grid), np.arange(len(a))
    f = look(np.tile(pair, grid), np.repeat(poses, len(pair)))
    if f is not None:
        f = f.reshape(grid, len(pair)).T
        i = np.repeat(pair, grid - 1)
        q0, q1 = np.tile(poses[:-1], len(pair)), np.tile(poses[1:], len(pair))
        f0, f1 = f[:, :-1].ravel(), f[:, 1:].ravel()
    while f is not None:
        ceiling = (f0 + f1 + levers[b[i]] * (q1 - q0)) / 2
        open_ = ceiling > allowed + slack
        if not open_.any():
            break
        # A cheap look at every open pair is counted before it is taken, so a level's arrays are bounded too.
        if work + _LOOK * int(open_.sum()) > most:
            unsure = closest(np.unique(i[open_]))
            break
        i, q0, q1, f0, f1 = (v[open_] for v in (i, q0, q1, f0, f1))
        mid = (q0 + q1) / 2
        f = look(i, mid)
        if f is not None:
            i, q0, q1, f0, f1 = (np.concatenate(p) for p in ((i, i), (q0, mid), (mid, q1), (f0, f), (f, f1)))  # fmt: skip
    return Swept(*best, seen, unsure)
