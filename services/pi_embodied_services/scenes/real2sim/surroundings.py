"""What stands around the things (``infra/real2sim``): the depth pictures fused into one surface, and that surface as
something to bump into.

The surface is used twice. What it was before anything was touched tells ``ground.py`` where the board is. What all the
pictures show, without people, grippers and things, is the room: it is drawn as it is, and its flat parts become slabs
(``flats.py``), the rest near the work convex pieces (CoACD) of what is seen, given a thickness away from the eye.

Not all of the surface is the room's. The edges of an arm smear, a shadow or a cable leaves a crust on the board, a thing
leaves its lower rim. What the pictures (``votes.py``) say is a thing's, what they look through, what hardly one of them shows
away from an arm, and what lies on a board that shows bare in other pictures is taken off.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Container, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError, cKDTree

from pi_embodied_services.scenes.mesh import Mesh
from pi_embodied_services.scenes.real2sim import collide, flats, grid, rigid
from pi_embodied_services.scenes.real2sim.capture import Picture, Recording
from pi_embodied_services.scenes.real2sim.collide import Collider
from pi_embodied_services.scenes.real2sim.flats import Patches
from pi_embodied_services.scenes.real2sim.labels import Labels, Taken
from pi_embodied_services.scenes.real2sim.placed import Placed
from pi_embodied_services.scenes.real2sim.track import Track
from pi_embodied_services.scenes.real2sim.votes import Look, Votes, grown
from pi_embodied_services.scenes.spec import SpecError

#: The most pictures the room is asked of, and the places it is wanted about of each gripper's way.
ASKED, COMES_TO = 48, 200
#: Cells and farthest depth of the fused surface (m).
VOXEL, FAR = 0.004, 2.5
#: The weights of a vertex's pictures have to come to this.
SEEN = 0.25
#: How far from where grippers and things go the room is wanted at all, and how far its odd parts are pieces (m).
AROUND, WORK = 1.3, 0.30
#: The surface is the thing's this near to it, and within its hull (m).
ON_THING, IN_THING = 0.010, 0.008
#: Cells of the board from above, and how far around the work it is looked for (m).
BOARD_CELL, BOARD_REACH = 0.008, 1.6
#: The side of a patch (m): the surface is thinned to one point in each.
PATCH = 0.008
#: Cells of what is no plane, the thickness it gets (m), and the cells a lump needs.
LUMP_CELL, LUMP_THICK, LUMP = 0.006, 0.012, 150
#: Lumps smaller than this must stand on something (m); at most this many are cut, the largest first.
SMALL, LUMPS = 0.25, 60
#: How exactly a lump is cut (m), and the seconds a cut has.
LUMP_OFF, SECONDS = 0.024, 60.0
#: Corners of a lump's piece, and the share of it that has to be left once it makes room for the things.
CORNERS, LEFT = 40, 0.25
#: Places times planes that are worked out at once.
AT_ONCE = 20_000_000


@dataclass(frozen=True)
class Standing:
    """A thing as the room has to do with it, at its first place in the levelled scene."""

    name: str
    vertices: np.ndarray
    faces: np.ndarray
    #: The corners of its convex pieces.
    pieces: list[np.ndarray]
    #: Whether it can be taken away: the room then shows nothing in its hull.
    movable: bool
    #: Whether a gripper has it at first: then it stands nowhere.
    in_hand: bool = False


@dataclass
class Surroundings:
    #: The room as it is drawn, in the levelled scene.
    vertices: np.ndarray
    faces: np.ndarray
    colours: np.ndarray
    #: The vertices of the board, which are at z = 0, and the faces that are not the room's.
    board: np.ndarray
    foreign: np.ndarray
    #: What it is to bump into, and the outlines (K, 2) of the slabs whose free side is the board.
    pieces: list[Mesh]
    tops: list[np.ndarray] = field(default_factory=list)
    account: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# One surface of many pictures


def rooms(recording: Recording) -> list[Picture]:
    """The pictures that show the room: with depth, by cameras no gripper carries, or by all where there is none of
    these."""
    deep = [p for p in recording.pictures if p.depth is not None]
    return [p for p in deep if p.camera.on is None] or deep


def chosen(recording: Recording, labelled: Container[int], most: int = ASKED) -> list[Picture]:  # fmt: skip
    """The pictures the room is asked of and painted from: those with labels, and others spread over the rest."""
    every = rooms(recording)
    out = [p for p in every if p.index in labelled]
    others = [p for p in every if p.index not in labelled]
    room = min(max(most - len(out), 0), len(others))
    out += [others[k] for k in np.linspace(0, len(others) - 1, room).round().astype(int)] if room else []  # fmt: skip
    return sorted(out, key=lambda p: (p.time_s, p.index))


def fused(recording: Recording, pictures: Iterable[Picture], left_out: Callable[[Picture], np.ndarray], cell: float = VOXEL):  # fmt: skip
    """The surface of the pictures' depths: vertices, triangles that face the cameras, and colours. ``left_out`` gives the
    pixels of a picture that are not to be in it."""
    out = grid.Fusion(cell)
    for p in pictures:
        depth = recording.depth(p)
        if depth is None:
            continue
        depth = grid.without_flying(depth, float(p.camera.K[0, 0]))
        depth[(depth > FAR) | grown(left_out(p), 5)] = 0
        if (depth > 0).sum() < 100:
            continue
        # A measured depth counts seven times a filled in one, and a near one more than a far one.
        weight = (0.15 + 0.85 * recording.sure(p)) * np.clip((0.6 / np.maximum(depth, 0.1)) ** 2, 0.15, 1.5)  # fmt: skip
        out.add(depth, p.camera.K, p.cam2world, weight, recording.image(p))
    return out.surface(SEEN)


def faces_of(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """The middle, the unit normal and the area of each triangle."""
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    normal = np.cross(b - a, c - a)
    twice = np.linalg.norm(normal, axis=1)
    return (a + b + c) / 3, normal / np.maximum(twice, 1e-12)[:, None], twice / 2


# ---------------------------------------------------------------------------
# The board


def _runs_on(at: np.ndarray, normal: np.ndarray, area: np.ndarray, hard: bool) -> tuple[np.ndarray, dict | None]:  # fmt: skip
    """The triangles that go on from z = 0 without a step. Stereo bends a bare dark table by a centimetre or two, and all of
    that is the table; more is a quilt, whose shape is its own, unless the board is known to be ``hard``."""
    cell, near = 0.02, 3
    out = np.zeros(len(at), bool)
    rows = np.flatnonzero((normal[:, 2] > 0.9) & (np.abs(at[:, 2]) < 0.045))
    if len(rows) < 200:
        return out, None
    ij = np.floor((at[rows, :2] - at[rows, :2].min(axis=0)) / cell).astype(int) + near
    shape = tuple(ij.max(axis=0) + 1 + near)
    own, high = np.zeros(shape), np.zeros(shape)
    np.add.at(own, tuple(ij.T), area[rows])
    np.add.at(high, tuple(ij.T), area[rows] * at[rows, 2])
    high /= np.maximum(own, 1e-12)
    there = own > 0.15 * cell**2
    reached = there & (np.abs(high) < 0.006)
    steps = [(i, j) for i in range(-near, near + 1) for j in range(-near, near + 1) if 0 < i * i + j * j <= near * near]  # fmt: skip
    before = -1
    while before != reached.sum():
        before = reached.sum()
        for i, j in steps:
            step = np.abs(high - np.roll(high, (i, j), (0, 1)))
            reached |= there & np.roll(reached, (i, j), (0, 1)) & (step < 0.0045 * max(math.hypot(i, j), 1))  # fmt: skip
    if not reached.any():
        return out, None
    rms = math.sqrt((own * high**2)[reached].sum() / own[reached].sum())
    flat = bool(rms < 0.016 or hard)
    if flat:
        at_cell = tuple(ij.T)
        out[rows[reached[at_cell] & (np.abs(at[rows, 2] - high[at_cell]) < 0.010)]] = True  # fmt: skip
    return out, {
        "area_m2": round(float(own[reached].sum()), 3),
        "bent_by_mm": round(rms * 1000, 1),
        "made_flat": flat,
        "hard": hard,
    }


def _from_above(votes: Votes, middle: np.ndarray) -> np.ndarray:
    """The cells (N, 2) of z = 0 that most pictures say are the board, things and hands counting neither way."""
    n = int(2 * BOARD_REACH / BOARD_CELL)
    low = middle - BOARD_REACH
    ij = np.stack(np.indices((n, n)), axis=-1).reshape(-1, 2)
    say = votes.ask(np.column_stack([(ij + 0.5) * BOARD_CELL + low, np.zeros(len(ij))]))
    board = ((say.bare > 0.5 * say.open) & (say.open >= 2)).reshape(n, n)
    if not board.any():
        return np.zeros((0, 2))
    board = ndimage.binary_closing(ndimage.binary_opening(board, np.ones((3, 3))), np.ones((5, 5)))  # fmt: skip
    # What no picture shows and lies between parts of the board is board as well.
    hidden = (say.open < 2).reshape(n, n)
    wide = np.pad(board, 40)
    board |= ndimage.binary_closing(wide, iterations=30)[40:-40, 40:-40] & hidden
    parts, _ = ndimage.label(board)
    large = np.bincount(parts.ravel()) * BOARD_CELL**2 > 0.01
    return (np.argwhere(large[parts] & board) + 0.5) * BOARD_CELL + low


def _left_on_board(at: np.ndarray, votes: Votes, board: np.ndarray) -> np.ndarray:
    """Of places over the board, those where other pictures show it bare, and those hardly any picture shows at all: what an
    arm, a cable or a shadow left there."""
    out = np.zeros(len(at), bool)
    if not len(board) or not len(at):
        return out
    # Four centimetres in from its edge: what stands at the edge is a wall or a front.
    raster = flats.Raster(board.min(axis=0), board.max(axis=0), BOARD_CELL)
    inner = ndimage.binary_erosion(ndimage.binary_closing(raster.marked(board), iterations=2), iterations=5)  # fmt: skip
    rows = np.flatnonzero(raster.of(inner, at[:, :2]) & (at[:, 2] > 0.003) & (at[:, 2] < 0.6))  # fmt: skip
    if not len(rows):
        return out
    say = votes.ask(at[rows])
    # Over cubes of 2 cm and those around them, since one place alone is a matter of a pixel.
    ij = tuple(np.floor((at[rows] - at[rows].min(axis=0)) / 0.02).astype(int).T)

    def about(values: np.ndarray) -> np.ndarray:
        cells = np.zeros([k.max() + 1 for k in ij])
        np.add.at(cells, ij, values)
        return ndimage.uniform_filter(cells, 3, mode="constant")[ij] * 27

    count, in_view = about(np.ones(len(rows))), about(say.open)
    bare = (in_view >= 2 * count) & (about(say.bare) > 0.25 * in_view)
    out[rows] = bare | (about(say.there) < 2 * count)
    return out


# ---------------------------------------------------------------------------
# The rest


def _thickened(p: Patches, solids: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Cells of the surface and of a little behind it, without those that are in a thing; and where they begin."""
    behind = np.arange(0, LUMP_THICK + 0.0005, 0.004)
    at = np.concatenate([p.at - p.normal * s for s in behind])
    low = at.min(axis=0) - 4 * LUMP_CELL
    cells = np.zeros(np.ceil((at.max(axis=0) - low) / LUMP_CELL).astype(int) + 6, bool)
    cells[tuple(np.rint((at - low) / LUMP_CELL).astype(int).T)] = True
    cells = ndimage.binary_closing(cells)
    ij = np.argwhere(cells)
    at = ij * LUMP_CELL + low
    for solid in solids:
        cells[tuple(ij[_within(at, solid, 0.005)].T)] = False
    return cells, low


def _over(at: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """How far each place is outside of a convex body, by its planes; negative inside."""
    try:
        planes = ConvexHull(corners).equations
    except QhullError:
        return np.full(len(at), np.inf)
    parts = np.array_split(at, len(at) * len(planes) // AT_ONCE + 1)
    return np.concatenate([(p @ planes[:, :3].T + planes[:, 3]).max(axis=1) for p in parts])  # fmt: skip


def _within(at: np.ndarray, corners: np.ndarray, reach: float) -> np.ndarray:
    """Which places are in a convex body or less than ``reach`` outside of its planes. A room has millions of places, and the hull of a
    round thing thousands of planes: only the places about it are held against them."""
    out = np.zeros(len(at), bool)
    low, high = corners.min(axis=0) - reach, corners.max(axis=0) + reach
    rows = np.flatnonzero(((at > low) & (at < high)).all(axis=1))
    out[rows] = _over(at[rows], corners) < reach
    return out


def _held_up(at: np.ndarray, board: cKDTree | None, slabs: list[np.ndarray]) -> bool:
    """Whether a small lump stands on the board, or at a wall, a shelf, a front. What hangs in the air by itself is not
    there."""
    foot = at[at[:, 2] < at[:, 2].min() + 0.01]
    if board is not None and foot[:, 2].min() < 0.02 and board.query(foot[:, :2])[0].min() < 0.03:  # fmt: skip
        return True
    some = at[:: max(len(at) // 400, 1)]
    return any(_over(some, slab).min() < 0.018 for slab in slabs)


def _blocks(at: np.ndarray, side: float = 0.05) -> list[np.ndarray]:
    """A lump in cubes, each with its own hull: coarser than a cut along its hollows, and always done."""
    _, which = np.unique(np.floor(at / side).astype(int), axis=0, return_inverse=True)
    corners = np.stack(np.meshgrid(*[(-0.5, 0.5)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)  # fmt: skip
    return [(at[which.ravel() == k][:, None] + corners * LUMP_CELL).reshape(-1, 3) for k in range(which.max() + 1)]  # fmt: skip


def _lumps(p: Patches, solids: list[np.ndarray], board: np.ndarray, slabs: list[np.ndarray], patience: float, workers: int) -> tuple[list[Mesh], dict]:  # fmt: skip
    """The convex pieces of what is no plane."""
    account = {"lumps": 0, "in_the_air": 0, "in_blocks": 0}
    if len(p) < 100:
        return [], account
    cells, low = _thickened(p, solids)
    parts, n = ndimage.label(cells, np.ones((3, 3, 3)))
    ground = cKDTree(board) if len(board) else None
    jobs = []
    for i, box in enumerate(ndimage.find_objects(parts), 1):
        mine = parts[box] == i
        if mine.sum() < LUMP:
            continue
        at = (np.argwhere(mine) + [s.start for s in box]) * LUMP_CELL + low
        if np.ptp(at, axis=0).max() < SMALL and not _held_up(at, ground, slabs):
            account["in_the_air"] += 1
            continue
        jobs.append(at)
    jobs.sort(key=len, reverse=True)

    def cut(at: np.ndarray) -> tuple[list[np.ndarray], bool]:
        first = at.min(axis=0) - 2 * LUMP_CELL
        full = np.zeros(np.rint(np.ptp(at, axis=0) / LUMP_CELL).astype(int) + 5)
        full[tuple(np.rint((at - first) / LUMP_CELL).astype(int).T)] = 1.0
        v, f = grid.surface(0.45 - ndimage.gaussian_filter(full, 0.7))
        length = float(np.ptp(v, axis=0).max()) * LUMP_CELL
        try:
            return collide.cut(v * LUMP_CELL + first, f, threshold=float(np.clip(LUMP_OFF / length, 0.02, 0.2)), most=int(np.clip(len(at) / 60, 4, 96)), triangles=9000, resolution=80, search=60, seconds=SECONDS * patience), True  # fmt: skip
        except RuntimeError:
            return _blocks(at), False

    out = []
    with ThreadPoolExecutor(workers) as pool:
        for made, exact in pool.map(cut, jobs[:LUMPS]):
            account["lumps"] += 1
            account["in_blocks"] += not exact
            for corners in made:
                try:
                    whole = ConvexHull(corners).volume
                    left = collide.cut_back(corners, solids)
                    if left is not None and ConvexHull(left).volume >= LEFT * whole:
                        out.append(collide.piece(left, "a piece of the room", CORNERS))
                except (QhullError, SpecError):  # a sliver: nothing to bump into
                    continue
    return out, account


# ---------------------------------------------------------------------------


def of(vertices: np.ndarray, faces: np.ndarray, colours: np.ndarray, votes: Votes, things: list[Standing], ways: np.ndarray, *, hard: bool = False, patience: float = 1.0, workers: int = 2) -> Surroundings:  # fmt: skip
    """The room by its fused surface. ``ways`` are places (N, 3) the grippers come to, ``hard`` says that the board is a hard top."""
    at, normal, area = faces_of(vertices, faces)
    flat, support = _runs_on(at, normal, area, hard)
    points = np.concatenate([ways, *[_spread(t.vertices, t.faces) for t in things]])
    if not len(points):
        points = at[:1]
    middle = np.median(points[:, :2], axis=0)
    board = np.zeros((0, 2))
    if support is None or support["made_flat"]:
        # The board's outline in the pictures knows better than any depth what is board.
        board = _from_above(votes, middle)
        rows = np.flatnonzero(np.abs(at[:, 2]) < 0.25)
        say = votes.ask(at[rows])
        own = (say.boarded > say.beside) & (np.abs(at[rows, 2]) < 0.05)
        flat[rows[own | ((say.boarded >= 3) & (0.3 * say.boarded > 0.7 * say.beside))]] = True  # fmt: skip
    at = at.copy()
    at[flat, 2], normal[flat] = 0.0, (0, 0, 1.0)

    near = cKDTree(points).query(at, distance_upper_bound=AROUND)[0]
    wanted = np.isfinite(near) & (at[:, 2] > -1.1)
    use = wanted.copy()
    taken_off = _not_the_rooms(at, use, flat, votes, things, board)
    use &= ~np.logical_or.reduce(list(taken_off.values()))
    foreign = wanted & ~use & ~flat

    solids = [c for t in things if not t.in_hand for c in t.pieces]
    patches = _patches(at[use], normal[use], area[use], points)
    feet = [(float(t.vertices[:, 2].min()), t.vertices[t.vertices[:, 2] < t.vertices[:, 2].min() + 0.02][:, :2]) for t in things if not t.in_hand]  # fmt: skip
    planes, left = flats.slabs(patches, votes, standing=feet, board=board, solids=solids)  # fmt: skip
    # What was left out for being badly seen, and lies in a wall, is the wall's: it is drawn.
    weak = np.flatnonzero((taken_off["left on the board"] | taken_off["at an arm's edge"]) & ~taken_off["looked through"])  # fmt: skip
    for plane in planes:
        if not plane.level and plane.area > 0.05:
            in_it = (np.abs(at[weak] @ plane.normal - plane.height) < 0.03) & (normal[weak] @ plane.normal > 0.6)  # fmt: skip
            foreign[weak[in_it]] = False
    flat_pieces = [collide.piece(s, "a slab") for plane in planes for s in plane.slabs]
    rows = left & (patches.near < WORK)
    rest = Patches(patches.at[rows], patches.normal[rows], patches.area[rows], patches.near[rows])  # fmt: skip
    slabs = [m.vertices.astype(np.float64) for m in flat_pieces]
    others, lumps = _lumps(rest, solids, board, slabs, patience, workers)
    pieces = flat_pieces + others

    shown = vertices.copy()
    of_board = np.zeros(len(vertices), bool)
    of_board[faces[flat]] = True
    shown[of_board, 2] = 0.0
    account = {
        "board": support,
        "board_by_outlines_m2": round(len(board) * BOARD_CELL**2, 2),
        "planes": [p.account() for p in planes],
        "slabs": len(flat_pieces),
        "other_pieces": len(others),
        **lumps,
        "taken_off": {k: int(v.sum()) for k, v in taken_off.items()},
        **_measured(patches.at[patches.near < WORK], pieces),
    }
    boards = [s for plane in planes if plane.level and plane.height == 0 for s in plane.slabs]  # fmt: skip
    tops = [_in_order(s[s[:, 2] > -1e-6][:, :2]) for s in boards]
    return Surroundings(shown, faces, colours, of_board, foreign, pieces, tops, account)


def found(recording: Recording, labels: Labels, placed: list[Placed], colliders: Mapping[str, Collider], track: Track, drawer, *, hard: bool = False, patience: float = 1.0, workers: int = 2) -> Surroundings:  # fmt: skip
    """The room of a levelled recording, whose things are placed."""
    pictures = chosen(recording, labels.of)
    looks = [Look(p.camera.K, p.cam2world, recording.depth(p), recording.sure(p), recording.hidden(p), labels.of.get(p.index), labels.boards.get(p.index)) for p in pictures]  # fmt: skip
    things = [
        Standing(p.thing.name, p.vertices, p.shape.faces, [rigid.put(p.pose, c.vertices.astype(np.float64)) for c in colliders[p.thing.name].pieces], p.thing.movable, p.in_hand is not None)
        for p in placed
    ]  # fmt: skip
    times = np.linspace(*track.span, COMES_TO)
    ways = [np.mean(g.pinch(t), axis=0) for g in recording.grippers.values() for t in times]  # fmt: skip
    v, f, colours = fused(recording, pictures, Taken(recording, labels, placed, track, drawer))  # fmt: skip
    return of(v, f, colours, Votes(looks), things, np.array(ways).reshape(-1, 3), hard=hard, patience=patience, workers=workers)  # fmt: skip


def _in_order(corners: np.ndarray) -> np.ndarray:
    """The corners of a convex outline, one after another around it."""
    return corners[ConvexHull(corners).vertices]


def _spread(vertices: np.ndarray, faces: np.ndarray, n: int = 6000) -> np.ndarray:
    """Points all over a mesh, by the area of its triangles."""
    _, _, area = faces_of(vertices, faces)
    rng = np.random.default_rng(0)
    which = rng.choice(len(faces), n, p=area / area.sum())
    share = rng.dirichlet((1.0, 1.0, 1.0), n)
    return np.einsum("nk,nkd->nd", share, vertices[faces[which]])


def _not_the_rooms(at: np.ndarray, use: np.ndarray, flat: np.ndarray, votes: Votes, things: list[Standing], board: np.ndarray) -> dict[str, np.ndarray]:  # fmt: skip
    """The triangles that are not the room's, by why."""
    out = {why: np.zeros(len(at), bool) for why in ("on a thing", "in a thing", "a thing's by its outline", "looked through", "left on the board", "at an arm's edge")}  # fmt: skip
    rows = np.flatnonzero(use)
    surface = [_spread(t.vertices, t.faces) for t in things]
    if surface:
        off = cKDTree(np.concatenate(surface)).query(at[rows], distance_upper_bound=0.02)[0]  # fmt: skip
        out["on a thing"][rows[off < ON_THING]] = True
    rows = np.flatnonzero(use & ~flat)
    for t in things:
        if t.movable:
            out["in a thing"][rows[_within(at[rows], t.vertices, IN_THING)]] = True
    say = votes.ask(at[rows])
    out["a thing's by its outline"][rows] = (say.owned >= 1) & (2 * say.owned > say.shown)  # fmt: skip
    out["looked through"][rows] = (say.through >= 2) & (say.through > 0.7 * say.there)
    out["left on the board"][rows] = _left_on_board(at[rows], votes, board)
    out["at an arm's edge"][rows] = say.clear < 2
    return out


def _patches(at: np.ndarray, normal: np.ndarray, area: np.ndarray, points: np.ndarray) -> Patches:  # fmt: skip
    """The surface averaged in small cubes, without those whose triangles face different ways."""
    _, which = np.unique(np.rint(at / PATCH).astype(int), axis=0, return_inverse=True)
    which = which.ravel()
    n = which.max() + 1 if len(which) else 0
    total = np.bincount(which, area, n)

    def mean(values: np.ndarray) -> np.ndarray:
        return np.stack([np.bincount(which, area * values[:, k], n) for k in range(3)], axis=1) / total[:, None]  # fmt: skip

    middle, way = mean(at), mean(normal)
    size = np.linalg.norm(way, axis=1)
    ok = size > 0.5
    return Patches(middle[ok], way[ok] / size[ok, None], total[ok], cKDTree(points).query(middle[ok])[0])  # fmt: skip


def _measured(at: np.ndarray, pieces: list[Mesh]) -> dict:
    """How far the surface near the work is from the pieces that stand for it."""
    if not len(at) or not pieces:
        return {"within_10_mm": None, "off_mm": None}
    at = at[:: max(len(at) // 20_000, 1)]
    off = np.full(len(at), np.inf)
    for p in pieces:
        off = np.minimum(off, _over(at, p.vertices.astype(np.float64)))
    off = np.abs(off)
    return {
        "within_10_mm": round(float((off < 0.010).mean()), 3),
        "off_mm": {
            f"p{q}": round(float(np.percentile(off, q)) * 1000, 1) for q in (50, 95)
        },  # fmt: skip
    }
