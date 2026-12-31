"""What the scene looks like (``infra/real2sim``): its meshes, each with a picture painted from the recording (``paint.py``).

A thing is painted from the pictures its mesh agrees with, each brought back to the first moment. The board and the rest of the
room are painted from the pictures of the cameras no gripper carries, without what stands or moves there. What lies behind
everything that was measured, a wall, a window, the far end of the room, goes on a wide ball around the cameras.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from pi_embodied_services.scenes import mesh, picture
from pi_embodied_services.scenes.asset_store import AssetStore
from pi_embodied_services.scenes.mesh import Mesh
from pi_embodied_services.scenes.real2sim import paint, rigid
from pi_embodied_services.scenes.real2sim.capture import Picture, Recording
from pi_embodied_services.scenes.real2sim.labels import Labels
from pi_embodied_services.scenes.real2sim.paint import Photo, Sheet
from pi_embodied_services.scenes.real2sim.placed import Placed, fewer
from pi_embodied_services.scenes.real2sim.surroundings import Surroundings
from pi_embodied_services.scenes.real2sim.track import Track
from pi_embodied_services.scenes.real2sim.votes import grown

#: The most triangles of one thing, of all things together, of the room, and of its doors and drawers together, which are
#: in one asset with it; and the most corners of all their skins, each of which takes about 100 bytes of the compiled
#: scene, which may have 32 MB.
THING_FACES, THINGS_FACES, ROOM_FACES, JOINTED_FACES = 16_000, 120_000, 130_000, 60_000
CORNERS = 240_000
#: Pixels along a thing's picture, those of one larger than LARGE (m2), and those of the room's and of what is behind it.
THING_SIDE, LARGE, LARGE_SIDE, ROOM_SIDE = 512, 0.08, 1024, 2048
#: The share of a picture a thing has to fill to be painted from it, and how well its mesh has to agree with its outline.
LEAST, AGREES = 0.0006, 0.62
#: At most this many pictures of a thing by the cameras no gripper carries, and by those of each gripper.
HEADS, HANDS = 13, 6
#: How much a picture of a thing in a hand counts among them.
IN_HAND = 0.6
#: How far a thing's surface may be from where its mesh is drawn, the room's from its depth, and the board's: metres, and
#: metres for each metre of depth.
ON_THING, ON_ROOM, ON_BOARD = (0.004, 0.0), (0.010, 0.010), (0.035, 0.020)
#: What is drawn of the room: within this of the things, and no nearer to them than that (m); scraps have fewer triangles.
SHOWN, BESIDE, SCRAP = 2.2, 0.007, 60
#: A pixel of the board's picture (m).
FINE = 0.0015
#: The radius of the ball (m), the pictures it is painted from by the cameras no gripper carries and by those of each
#: gripper, the least share of it that is worth one more, and how near to the first camera one had better be (m).
BALL, BALL_HEADS, BALL_HANDS, WORTH, NEARBY = 4.0, 70, 35, 0.0005, 0.10


@dataclass(frozen=True)
class Skin:
    """A mesh with its picture."""

    mesh: Mesh
    rgb: np.ndarray
    #: The share of it that a picture of the recording shows.
    seen: float

    def cut(self, n: int) -> list[Skin]:
        """The same in ``n`` parts side by side, or as many as it has triangles, which have one picture. A corner that two
        parts share is there twice."""
        v, f = self.mesh.vertices, self.mesh.faces
        along = v[f].mean(axis=1)[:, np.ptp(v, axis=0).argmax()]
        out = []
        for faces in np.array_split(f[along.argsort(kind="stable")], min(n, len(f))):
            used, faces = np.unique(faces, return_inverse=True)
            part = Mesh(self.mesh.vertices[used], faces.reshape(-1, 3), self.mesh.uv[used])  # fmt: skip
            out.append(replace(self, mesh=part))
        return out

    def visual(self, store: AssetStore, frame: np.ndarray) -> dict:
        """A visual of an asset record, whose frame from the mesh's is ``frame``."""
        v = rigid.put(frame, self.mesh.vertices.astype(np.float64)).astype(np.float32)
        h, w = self.rgb.shape[:2]
        return {
            "mesh": store.put(mesh.to_obj(Mesh(v, self.mesh.faces, self.mesh.uv))),
            "material": {"texture": store.put(picture.png(w, h, self.rgb.tobytes()))},
        }


def _skin(vertices: np.ndarray, faces: np.ndarray, side: int, photos: list[Photo], own: np.ndarray | None = None) -> Skin:  # fmt: skip
    sheet = paint.laid_out(vertices, faces, side)
    return Skin(sheet.mesh(), *paint.painted(sheet, photos, own))


def _thinned(vertices: np.ndarray, faces: np.ndarray, most: int, side: int, corners: int) -> tuple[Sheet, np.ndarray]:  # fmt: skip
    """The mesh laid out with at most ``most`` triangles, and with fewer when it has more than so many ``corners`` then: one
    is there once for every chart it is in. Also for each corner of the thinned mesh the nearest one it had."""
    for share in (1, 0.8, 0.65, 0.5, 0.35):
        v, f, of = fewer(vertices, faces, int(most * share))
        sheet = paint.laid_out(v, f, side)
        if len(sheet.vertices) <= corners:
            break
    return sheet, of


def _clear(taken: np.ndarray, by: int) -> np.ndarray:
    """The pixels ``by`` or more (of a picture 800 pixels wide) from what is taken and from the picture's edge."""
    return ~grown(np.pad(taken, 1, constant_values=True), by)[1:-1, 1:-1]


def _area(vertices: np.ndarray, faces: np.ndarray) -> float:
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    return float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()) / 2


# ---------------------------------------------------------------------------
# Things


def of_thing(recording: Recording, labels: Labels, p: Placed, track: Track, drawer, most: int = THING_FACES) -> Skin:  # fmt: skip
    """A thing's mesh, in its own frame, painted from the largest and sharpest of the pictures it agrees with."""
    side = LARGE_SIDE if _area(p.shape.vertices, p.shape.faces) > LARGE else THING_SIDE
    sheet, of = _thinned(p.shape.vertices, p.shape.faces, most, side, most)
    v, f = sheet.vertices, sheet.faces
    gone = track.gone(p.thing.name)
    best: dict[str | None, list[tuple[float, Photo]]] = {}
    for q in recording.pictures:
        label = labels.of.get(q.index)
        if label is None:
            continue
        mask = labels.shows(q.index, p.thing.name)
        camera = rigid.inverse(gone[q.index] @ p.pose) @ q.cam2world
        seen = rigid.put(rigid.inverse(camera), v)
        if mask.sum() < LEAST * mask.size or seen[:, 2].min() < 0.03:
            continue
        depth = drawer.depths(seen[None], f, q.camera.K[None], q.camera.size)[0]
        free = (depth > 0) & ((label == 0) | mask)
        overlap = float((free & mask).sum() / (free | mask).sum())
        if overlap < AGREES:
            continue
        rgb = recording.image(q)
        sharp = float(ndimage.laplace(rgb.mean(axis=2))[mask].std())
        good = overlap**3 * float(mask.sum()) ** 0.5 * (sharp + 2)
        if track.carried(p.thing.name, q.time_s):
            good *= IN_HAND
        photo = Photo(rgb, _clear(~mask, 2), q.camera.K, camera, depth, ON_THING, overlap**3, q.camera.on is None)  # fmt: skip
        group = best.setdefault(q.camera.on, [])
        group.append((good, photo))
        group.sort(key=lambda g: -g[0])
        del group[HEADS if q.camera.on is None else HANDS :]
    photos = [photo for group in best.values() for _, photo in group]
    return Skin(sheet.mesh(), *paint.painted(sheet, photos, p.shape.colours[of]))


# ---------------------------------------------------------------------------
# The room


def _of_room(recording: Recording, pictures: list[Picture], taken: Callable[[Picture], np.ndarray], off: tuple[float, float], board: Labels | None = None) -> list[Photo]:  # fmt: skip
    """The pictures as photos of the room. Those of the ``board`` need no depth where its outline is known."""
    out = []
    for p in pictures:
        depth, shows = recording.depth(p), _clear(taken(p), 6)
        if board is not None and p.index in board.boards:
            depth = np.where(board.boards[p.index], np.float32(0), depth)
        elif board is None:
            shows &= depth > 0
        out.append(Photo(recording.image(p), shows, p.camera.K, p.cam2world, depth, off))  # fmt: skip
    return out


def of_board(recording: Recording, labels: Labels, pictures: list[Picture], taken: Callable[[Picture], np.ndarray], tops: list[np.ndarray]) -> Skin:  # fmt: skip
    """The top of the board: the outlines of its slabs, at z = 0."""
    corners = np.concatenate(tops)
    faces, first = [], 0
    for top in tops:
        n = len(top)
        faces += [(first, first + k, first + k + 1) for k in range(1, n - 1)]
        first += n
    length = float(np.ptp(corners, axis=0).max())
    side = int(2 ** np.clip(np.ceil(np.log2(length / FINE)), 8, np.log2(ROOM_SIDE)))
    v = np.column_stack([corners, np.zeros(len(corners))])
    return _skin(v, np.array(faces), side, _of_room(recording, pictures, taken, ON_BOARD, labels))  # fmt: skip


def of_room(recording: Recording, pictures: list[Picture], taken: Callable[[Picture], np.ndarray], room: Surroundings, things: list[np.ndarray], corners: int = CORNERS) -> Skin | None:  # fmt: skip
    """The fused surface without the board, near the things and off them, with at most so many ``corners``. ``things`` are the
    corners of each thing."""
    v, f = room.vertices, room.faces
    middle = v[f].mean(axis=1)
    keep = ~room.foreign & ~(room.board[f].any(axis=1) if room.tops else np.zeros(len(f), bool))  # fmt: skip
    if things:
        every = np.concatenate(things)
        keep &= np.linalg.norm(middle - np.median(every, axis=0), axis=1) < SHOWN
        rows = np.flatnonzero(keep)
        keep[rows[cKDTree(every).query(middle[rows], distance_upper_bound=BESIDE)[0] < BESIDE]] = False  # fmt: skip
    f = f[keep]
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]]])
    whose = connected_components(coo_array((np.ones(len(edges)), edges.T), (len(v),) * 2), directed=False)[1]  # fmt: skip
    f = f[np.bincount(whose[f[:, 0]], minlength=1)[whose[f[:, 0]]] >= SCRAP]
    if not len(f):
        return None
    used, f = np.unique(f, return_inverse=True)
    sheet, of = _thinned(v[used], f.reshape(-1, 3), ROOM_FACES, ROOM_SIDE, corners)
    photos = _of_room(recording, pictures, taken, ON_ROOM)
    return Skin(sheet.mesh(), *paint.painted(sheet, photos, room.colours[used][of]))


def _ball(middle: np.ndarray, far: float, rows: int = 32, cols: int = 64) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """A ball that is seen from inside."""
    down, turn = np.meshgrid(np.linspace(0, np.pi, rows + 1), np.arange(cols) * 2 * np.pi / cols, indexing="ij")  # fmt: skip
    way = np.stack([np.sin(down) * np.cos(turn), np.sin(down) * np.sin(turn), np.cos(down)], axis=-1)  # fmt: skip
    a = np.arange(rows * cols).reshape(rows, cols)
    b = np.roll(a, -1, axis=1)
    c, d = a + cols, b + cols
    # The first and the last row end in a point, where one of each square's two triangles is none.
    faces = [np.stack(t, axis=-1).reshape(-1, 3) for t in ((a[:-1], d[:-1], c[:-1]), (a[1:], b[1:], d[1:]))]  # fmt: skip
    return middle + far * way.reshape(-1, 3), np.concatenate(faces)


def behind(recording: Recording, taken: Callable[[Picture], np.ndarray], drawer, measured: list[tuple[np.ndarray, np.ndarray]]) -> Skin | None:  # fmt: skip
    """What the pictures show where no line of sight meets anything ``measured`` (meshes of the scene), on a ball around the
    cameras. Its places are not where they were seen, so each has the colour of one picture: first of those from about the
    first camera's place."""
    heads = [p for p in recording.pictures if p.camera.on is None]
    others = [[p for p in recording.pictures if p.camera.on == name] for name in recording.grippers]  # fmt: skip
    groups = [group for group in (heads, *others) if group]
    first = groups[0][0].cam2world[:3, 3]
    middle = np.median([p.cam2world[:3, 3] for p in groups[0]], axis=0)
    sheet = paint.laid_out(*_ball(middle, BALL), ROOM_SIDE)
    step = max(len(sheet.cells) // 30_000, 1)
    at, normal = sheet.blended(sheet.vertices)[::step], paint.normals(sheet)[::step]
    v = np.concatenate([m[0] for m in measured]) if measured else np.zeros((0, 3))
    starts = np.cumsum([0, *(len(m[0]) for m in measured)])
    f = np.concatenate([m[1] + a for m, a in zip(measured, starts)]) if measured else np.zeros((0, 3), int)  # fmt: skip
    order, known = [], np.zeros(len(at), bool)
    for part, most in ((groups[:1], BALL_HEADS), (groups[1:], BALL_HANDS)):
        found = []
        for group in part:
            for k in np.unique(np.linspace(0, len(group) - 1, min(most, len(group))).round().astype(int)):  # fmt: skip
                p = group[k]
                seen = rigid.put(rigid.inverse(p.cam2world), v)
                hit = drawer.depths(seen[None], f, p.camera.K[None], p.camera.size)[0] > 0  # fmt: skip
                # A hole of a few pixels in a surface is no way to what is behind it.
                hit = ~grown(~grown(hit, 2), 2)
                clear = _clear(taken(p), 7)
                nothing = np.broadcast_to(np.float32(0), clear.shape)
                photo = Photo(recording.image(p), clear & ~hit, p.camera.K, p.cam2world, nothing, (0.0, 0.0))  # fmt: skip
                away = np.linalg.norm(p.cam2world[:3, 3] - first)
                near = 1 / (1 + (away / NEARBY) ** 2) if p.camera.on is None else 1.0
                found.append((photo, clear, near))
        # Then what they show on a surface itself, for a look past its edge.
        for bare in (True, False):
            left = [(p if bare else replace(p, shows=clear), near) for p, clear, near in found]  # fmt: skip
            rows = [paint.look(p, at, normal)[0] for p, _ in left]
            while left:
                gain = [near * (~known[r]).sum() for (_, near), r in zip(left, rows)]
                best = int(np.argmax(gain))
                if gain[best] < WORTH * len(at):
                    break
                known[rows.pop(best)] = True
                order.append(left.pop(best)[0])
    if not order:
        return None
    return Skin(sheet.mesh(), *paint.painted(sheet, order, mixed=False))
