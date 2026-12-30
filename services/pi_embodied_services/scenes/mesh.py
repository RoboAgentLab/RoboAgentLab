"""Triangle meshes of an asset (``infra/gen_asset``): read from a file's bytes, and made into convex pieces.

:func:`parse` reads STL (binary or text) and OBJ. It is this module's own reader, so MuJoCo is never handed
a file: the compiler writes the numbers read here into the model. Of an OBJ only the ``v`` and ``f`` lines
are read; a material library, a texture or a group is passed over and nothing it names is opened. Vertices
are single precision, as MuJoCo keeps them; equal ones are made one, in the file's order, and a triangle
that thereby has two corners in one place is left out.

MuJoCo collides with the convex hull of a mesh, whatever its shape is. So a mesh that is to collide must be
convex (:func:`convex`), and one that is not is cut into pieces that are, by :func:`pieces`: ``hull`` is one
piece, the hull of it all, and ``coacd`` the pieces of CoACD, where that package is installed.

Needs numpy, and scipy for the hulls.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from pi_embodied_services.scenes.spec import SpecError

#: The longest mesh file, and the most triangles in one.
MESH_BYTES = 32 << 20
MAX_TRIANGLES = 200_000
#: The most vertices of a convex piece that collides: what MuJoCo's collider and ``overlap.py`` go through each time.
PIECE_VERTICES = 64
#: No coordinate of a file is larger, whatever its unit.
COORDINATE = 1e6
#: How much of its hull's volume a convex piece may lack: a rounding, not a dent.
DENT = 1e-3
#: CoACD's concavity threshold (its own default) and the most pieces asked of it.
COACD_THRESHOLD = 0.05
COACD_PIECES = 32
HOW = ("hull", "coacd")


@dataclass(frozen=True)
class Mesh:
    """Vertices (N, 3; float32) and triangles (M, 3)."""

    vertices: np.ndarray
    faces: np.ndarray

    @cached_property
    def volume(self) -> float:
        """The volume inside a closed mesh, whichever way its triangles turn."""
        v = self.vertices.astype(np.float64)
        a, b, c = (v[self.faces[:, k]] - v.mean(axis=0) for k in range(3))
        return abs(float(np.einsum("nk,nk->n", a, np.cross(b, c)).sum())) / 6


def _made(corners: np.ndarray, what: str) -> Mesh:
    """The mesh of triangles given by their corners (M, 3, 3)."""
    points = np.asarray(corners, dtype=np.float64).reshape(-1, 3)
    if not np.isfinite(points).all() or np.abs(points).max(initial=0.0) > COORDINATE:
        raise SpecError(f"{what} has a coordinate that is no number or over {COORDINATE:g}")  # fmt: skip
    # Adding zero makes a negative zero the same vertex as a zero.
    points = points.astype(np.float32) + np.float32(0)
    _, first, which = np.unique(points, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    faces = rank[which.reshape(-1)].reshape(-1, 3)
    whole = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])  # fmt: skip
    if not whole.any():
        raise SpecError(f"{what} has no triangle")
    return Mesh(points[first[order]], faces[whole])


def _count(n: int, what: str) -> None:
    if not 1 <= n <= MAX_TRIANGLES:
        raise SpecError(f"{what} has {n} triangles; 1 to {MAX_TRIANGLES} are taken")


def _stl_text(raw: bytes, what: str) -> Mesh:
    words = [line.split() for line in raw.splitlines()]
    corners = [w[1:] for w in words if w and w[0] == b"vertex"]
    _count(len(corners) // 3, what)
    if len(corners) % 3 or any(len(c) != 3 for c in corners):
        raise SpecError(f"{what} is no STL: its facets have not three corners each")
    try:
        return _made(np.array([[float(x) for x in c] for c in corners]).reshape(-1, 3, 3), what)  # fmt: skip
    except ValueError as e:
        if isinstance(e, SpecError):
            raise
        raise SpecError(f"{what} is no STL: a corner is not three numbers") from None


def _obj(raw: bytes, what: str) -> Mesh:
    vertices, faces = [], []
    try:
        for line in raw.splitlines():
            words = line.split()
            if not words:
                continue
            if words[0] == b"v":
                x, y, z = words[1:4]
                vertices.append((float(x), float(y), float(z)))
            elif words[0] == b"f":
                n = len(vertices)
                at = [int(w.split(b"/")[0]) for w in words[1:]]
                # From 1, or back from the last vertex so far.
                at = [i - 1 if i > 0 else n + i for i in at]
                if len(at) < 3 or min(at) < 0:
                    raise ValueError
                faces += [(at[0], at[k], at[k + 1]) for k in range(1, len(at) - 1)]
                if len(faces) > MAX_TRIANGLES:
                    _count(len(faces), what)
    except (ValueError, IndexError) as e:
        if isinstance(e, SpecError):
            raise
        raise SpecError(f"{what} is neither an STL nor an OBJ this reader takes") from None  # fmt: skip
    _count(len(faces), what)
    index = np.array(faces)
    if index.max() >= len(vertices):
        raise SpecError(f"{what} names a vertex it does not have")
    return _made(np.array(vertices, dtype=np.float64)[index], what)


def parse(raw: bytes, what: str = "the mesh") -> Mesh:
    """The mesh a file's bytes hold; SpecError when they hold none that is taken."""
    if len(raw) > MESH_BYTES:
        raise SpecError(f"{what} is {len(raw)} bytes; at most {MESH_BYTES} are taken")
    if len(raw) >= 84:
        # A binary STL is told by its length alone: its header may hold anything, the word solid too.
        (n,) = struct.unpack_from("<I", raw, 80)
        if len(raw) == 84 + 50 * n:
            _count(n, what)
            facets = np.frombuffer(raw, np.dtype([("f", "<f4", (4, 3)), ("a", "<u2")]), n, 84)  # fmt: skip
            return _made(facets["f"][:, 1:], what)
    if raw.lstrip()[:5].lower() == b"solid":
        return _stl_text(raw, what)
    return _obj(raw, what)


def to_stl(mesh: Mesh) -> bytes:
    """The mesh as a binary STL: the same mesh gives the same bytes."""
    corners = mesh.vertices[mesh.faces]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    length = np.linalg.norm(normal, axis=1, keepdims=True)
    normal = np.divide(normal, length, out=np.zeros_like(normal), where=length > 0)
    out = np.zeros(len(corners), np.dtype([("f", "<f4", (4, 3)), ("a", "<u2")]))
    out["f"][:, 0], out["f"][:, 1:] = normal, corners
    return b"\0" * 80 + struct.pack("<I", len(corners)) + out.tobytes()


def _qhull(points: np.ndarray, what: str):
    from scipy.spatial import ConvexHull, QhullError

    try:
        return ConvexHull(points)
    except (QhullError, ValueError):
        raise SpecError(f"{what} is flat, or has too few vertices: it has no convex hull") from None  # fmt: skip


def hull(points: np.ndarray, what: str = "the mesh") -> Mesh:
    """The convex hull of points, its triangles turned outwards."""
    points = np.asarray(points, dtype=np.float64)
    got = _qhull(points, what)
    corners = points[got.simplices]
    side = np.einsum("nk,nk->n", np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), got.equations[:, :3])  # fmt: skip
    corners[side < 0] = corners[side < 0][:, ::-1]
    return _made(corners, what)


def convex(mesh: Mesh, what: str) -> None:
    """SpecError unless the mesh is a closed convex shape a collision can be made of."""
    if len(mesh.vertices) > PIECE_VERTICES:
        raise SpecError(
            f"{what} has {len(mesh.vertices)} vertices; a piece that collides has at most {PIECE_VERTICES}"
        )
    full = float(_qhull(mesh.vertices.astype(np.float64), what).volume)
    if abs(mesh.volume - full) > DENT * full:
        raise SpecError(
            f"{what} is not convex, or not closed: it fills {mesh.volume:.3g} of its hull's {full:.3g}. "
            "MuJoCo would collide with the hull; cut the mesh into convex pieces (scenes.asset_import)"
        )


def few(points: np.ndarray, most: int, what: str) -> tuple[Mesh, float]:
    """A hull of at most ``most`` of the points, and how far the farthest point is outside of it (0 when it holds
    them all). It starts from the farthest points along the axes, and takes the one farthest outside at a time."""
    full = hull(points, what)
    if len(full.vertices) <= most:
        return full, 0.0
    points = full.vertices.astype(np.float64)
    taken = list(dict.fromkeys(int(i) for i in np.concatenate([points.argmin(axis=0), points.argmax(axis=0)])))  # fmt: skip
    while True:
        try:
            got = _qhull(points[taken], what)
        except SpecError:
            # The farthest six may lie in a plane: any vertex off it helps, and the farthest from their middle is one try.
            left = np.setdiff1d(np.arange(len(points)), taken)
            _, _, axes = np.linalg.svd(points[taken] - points[taken].mean(axis=0))
            off = np.abs((points[left] - points[taken].mean(axis=0)) @ axes[-1])
            taken.append(int(left[off.argmax()]))
            continue
        out = (points @ got.equations[:, :3].T + got.equations[:, 3]).max(axis=1)
        far = int(out.argmax())
        if len(taken) >= most or out[far] <= 0 or far in taken:
            return hull(points[taken], what), max(0.0, float(out[far]))
        taken.append(far)


def pieces(mesh: Mesh, how: str = "hull", what: str = "the mesh") -> tuple[list[Mesh], float]:  # fmt: skip
    """Convex pieces of at most :data:`PIECE_VERTICES` vertices that stand for the mesh in collisions, and how far
    the hulls they were cut to are outside of them at most. ImportError when ``coacd`` is asked and not installed."""
    if how not in HOW:
        raise SpecError(f"colliders are made by one of {', '.join(HOW)}, not {how}")
    parts = [mesh.vertices]
    if how == "coacd":
        try:
            import coacd
        except ImportError:
            raise ImportError("colliders by coacd need the package coacd (pip install coacd); hull needs nothing more") from None  # fmt: skip
        cut = coacd.run_coacd(
            coacd.Mesh(mesh.vertices.astype(np.float64), mesh.faces),
            threshold=COACD_THRESHOLD,
            max_convex_hull=COACD_PIECES,
            seed=0,
        )
        parts = [np.asarray(vertices) for vertices, _ in cut]
        if not parts:
            raise SpecError(f"coacd cut {what} into no piece")
    made = [few(p, PIECE_VERTICES, what) for p in parts]
    return [m for m, _ in made], max(short for _, short in made)
