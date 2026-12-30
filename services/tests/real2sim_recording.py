"""A made-up recording for the tests of ``infra/real2sim``: a cup-like block and a box on a table, seen from a ring of cameras and, once
a gripper takes the block and sets it down elsewhere, from that gripper's own. Everything is computed, so the truth is known."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from analytic_depth import box_mesh, cylinder_mesh, look_at, pose, scene_view
from scipy import ndimage

from pi_embodied_services.scenes.real2sim import (  # fmt: skip
    capture,
    collide,
    holds,
    render,
    rigid,
    surroundings,
)
from pi_embodied_services.scenes.real2sim import track as tracks
from pi_embodied_services.scenes.real2sim.labels import Labels, Taken
from pi_embodied_services.scenes.real2sim.placed import Placed, Shape
from pi_embodied_services.scenes.real2sim.things import Thing
from pi_embodied_services.scenes.real2sim.votes import Look, Votes

SIZE = (160, 120)
FOCAL = 150.0
#: What the gripper takes and when, and what stays.
TAKEN, STAYS = "can", "carton"
FROM_S, TO_S = 1.0, 3.0
CAN = (0.03, 0.09)
CARTON = (0.12, 0.08, 0.06)
CAN_AT = pose((0.05, 0.02, CAN[1] / 2))
CARTON_AT = pose((-0.10, 0.06, CARTON[2] / 2), (0, 0, 30))
#: Where the can stands once the gripper has let go.
CAN_LATER = pose((0.10, -0.12, CAN[1] / 2))
PADS = {"closing": [0, 1, 0], "along": [0, 0, 1], "size": [0.02, 0.03], "centre": [0, 0, 0.12]}  # fmt: skip
OPEN = 0.10


def hand_at(can: np.ndarray) -> np.ndarray:
    """The gripper's base when it has the can between its pads, coming from above at a slant."""
    down = np.array([[1.0, 0, 0], [0, -1, 0], [0, 0, -1]])
    turn = rigid.motion([0.0, 0.5, 0.0]) @ rigid.motion(down)
    return rigid.motion(shift=can[:3, 3] + [0, 0, 0.02]) @ turn @ rigid.motion(shift=[0, 0, -0.12])  # fmt: skip


def track(step: float = 0.02):
    """The gripper's own record: time, base, opening, force."""
    key = [0.0, FROM_S, FROM_S + 0.6, TO_S - 0.6, TO_S, TO_S + 1.0]
    away, up = rigid.motion(shift=[0, 0, 0.25]), rigid.motion(shift=[0, 0, 0.12])
    first, last = hand_at(CAN_AT), hand_at(CAN_LATER)
    where = np.stack([away @ first, first, up @ first, up @ last, last, away @ last])
    t = np.arange(0, key[-1] + step / 2, step)
    shut = (t >= FROM_S) & (t < TO_S)
    return {
        "time_s": t,
        "base": rigid.between(np.array(key), where, t),
        "width": np.where(shut, 2 * CAN[0], OPEN),
        "force": np.where(shut, 3.0, 0.0),
    }


def can_at(time_s: float) -> np.ndarray:
    """Where the can is: it goes with the gripper while that has it."""
    got = track()
    base = rigid.between(got["time_s"], got["base"], np.clip(time_s, FROM_S, TO_S))
    return base @ rigid.inverse(hand_at(CAN_AT)) @ CAN_AT


#: What each thing's surface looks like; nothing else in a picture has its colour.
COLOURS = {"table": (150, 120, 90), TAKEN: (200, 40, 40), STAYS: (40, 80, 200)}


def meshes(time_s: float):
    """The things at a moment, as ``analytic_depth.scene_view`` takes them."""
    return [
        ("table", box_mesh((1.2, 1.2, 0.04)), pose((0, 0, -0.02)), COLOURS["table"]),
        (TAKEN, cylinder_mesh(*CAN, sides=24), can_at(time_s), COLOURS[TAKEN]),
        (STAYS, box_mesh(CARTON), CARTON_AT, COLOURS[STAYS]),
    ]


class Colours:
    """Stands for SAM 3 (``segment.Segmenter``): a thing is what has its colour, and of the names in ``many`` every piece that has it.
    ``blind`` to some names, it finds those things by a pixel alone."""

    def __init__(self, of=None, blind=(), many=()):
        self.of, self.blind, self.many = of or COLOURS, set(blind), set(many)

    def _pieces(self, rgb, name):
        near = np.stack([np.abs(rgb.astype(int) - c).sum(axis=2) for c in self.of.values()])  # fmt: skip
        mine = (near.argmin(axis=0) == list(self.of).index(name)) & (near.min(axis=0) < 90)  # fmt: skip
        return ndimage.label(mine)[0] if name in self.many else mine.astype(int)

    def named(self, rgb, words, least):
        if words not in self.of or words in self.blind:
            return []
        pieces = self._pieces(rgb, words)
        return [(pieces == k, 0.9) for k in range(1, pieces.max() + 1) if (pieces == k).sum() > 3]  # fmt: skip

    def at(self, rgb, row, col, least):
        for name in self.of:
            pieces = self._pieces(rgb, name)
            if pieces[row, col]:
                return [(pieces == pieces[row, col], 0.8)]
        return []


class Lots:
    """Stands for SAM 3D Objects (``shapes.Modeller``): it knows the things by their colours, and what each is like and where it stood at first
    (``truth``). By ``tries`` its answers are off: for each seed how much the thing is stretched along its own axes, and how far it
    is moved in the world."""

    name = "stand-in"

    def __init__(self, truth=None, tries=(((1, 1, 1), (0, 0, 0)),)):
        self.truth = truth or {TAKEN: (cylinder_mesh(*CAN, sides=48), CAN_AT), STAYS: (box_mesh(CARTON), CARTON_AT)}  # fmt: skip
        self.tries, self.asked = tries, []

    def mesh(self, cut, depth, seed):
        shown = np.median(cut.rgb[cut.mask], axis=0)
        name = min(self.truth, key=lambda n: np.abs(shown - COLOURS[n]).sum())
        self.asked.append((name, cut.picture, seed))
        (v, f), at = self.truth[name]
        stretch, shift = self.tries[seed % len(self.tries)]
        # A shape comes in a frame of its own, whose axes are the thing's in another order.
        own = rigid.motion([np.pi / 2, 0, 0], [0.02, -0.01, 0.03])
        colours = np.tile(np.uint8(COLOURS[name]), (len(v), 1))
        shape = Shape(rigid.put(own, v * stretch), f, colours)
        world = rigid.motion(shift=shift) @ at @ rigid.inverse(own)
        return shape, rigid.inverse(cut.camera) @ world

    def sample(self, cut, depth, seed, n: int = 6000):
        """Points all over its surface."""
        shape, camera_from = self.mesh(cut, depth, seed)
        corners = shape.vertices[shape.faces]
        area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) / 2  # fmt: skip
        rng = np.random.default_rng(seed)
        t = rng.choice(len(area), n, p=area / area.sum())
        u = np.sort(rng.random((n, 2)), axis=1)
        share = np.stack([u[:, 0], u[:, 1] - u[:, 0], 1 - u[:, 1]], axis=1)
        points = np.einsum("nk,nkd->nd", share, corners[t])
        return rigid.put(camera_from, points), 1.5 * float(np.sqrt(area.sum() / n))


def lens(times: int = 1):
    """The matrix of a camera whose pictures are ``times`` as large as :data:`SIZE`."""
    return [[times * FOCAL, 0, (times * SIZE[0] - 1) / 2], [0, times * FOCAL, (times * SIZE[1] - 1) / 2], [0, 0, 1]]  # fmt: skip


K = lens()


def shoot(name: str, time_s: float, eye, target, noise: float = 0.0, seed: int = 0, things=None, times: int = 1):  # fmt: skip
    """One picture of the format's writer, ``times`` as large as :data:`SIZE`, and what it shows by name."""
    h, w = (times * n for n in SIZE[::-1])
    view, masks = scene_view(things or meshes(time_s), eye, target, size=(h, w), focal=times * FOCAL, noise=noise, seed=seed)  # fmt: skip
    return {"camera": name, "time_s": time_s, "cam2world": view.T, "image": view.rgb, "depth": view.depth}, masks  # fmt: skip


def ring(n: int, far: float = 0.45, high: float = 0.40, wide: float = 2 * np.pi, first: float = 0.0):  # fmt: skip
    """Where ``n`` cameras stand around the middle, over ``wide`` radians of it."""
    a = first + np.arange(n) * wide / n
    return [(far * np.cos(x), far * np.sin(x), high) for x in a]


def of(folder, things, eyes, target=(0, 0, 0.02), noise: float = 0.0):
    """A recording of things that stand still, by a camera without a gripper, and the masks of each picture."""
    shots = [shoot("head", 0.1 * k, eye, target, noise, k, things) for k, eye in enumerate(eyes)]  # fmt: skip
    recording = capture.write(folder, "bench", {"head": {"K": K, "size": list(SIZE)}}, [s for s, _ in shots])  # fmt: skip
    return recording, [masks for _, masks in shots]


def make(folder, *, before: int = 6, after: int = 4, held: int = 0, noise: float = 0.0, force: bool = True, holds=None, times: int = 1):  # fmt: skip
    """A recording under ``folder`` and the masks of each picture, in the order the recording has them: from all around ``before``
    the can is taken and ``after`` it was set down again, and ``held`` of the hold from the gripper's own camera and as many from the
    others'."""
    shots = []
    for k in range(before + after):
        a = 2 * np.pi * k / before
        eye = (0.45 * np.cos(a), 0.45 * np.sin(a), 0.40)
        when = 0.1 * k if k < before else TO_S + 0.6 + 0.1 * (k - before)
        shots.append(shoot("head", when, eye, (0, 0, 0.02), noise, k, times=times))
    for k in range(held):
        when = FROM_S + 0.2 + (TO_S - FROM_S - 0.4) * k / max(held - 1, 1)
        eye = aim(when)
        shots.append(shoot("wrist", when, eye[:3, 3], eye[:3, 3] + eye[:3, 2], noise, 100 + k, times=times))  # fmt: skip
        shots.append(shoot("head", when, (0.5, -0.3, 0.45), can_at(when)[:3, 3], noise, 200 + k, times=times))  # fmt: skip
    got = track()
    if not force:
        del got["force"]
    recording = capture.write(
        folder,
        "bench",
        {
            "head": {"K": lens(times), "size": [times * n for n in SIZE]},
            "wrist": {
                "K": lens(times),
                "size": [times * n for n in SIZE],
                "on": "right",
            },  # fmt: skip
        },
        [s for s, _ in shots],
        grippers={"right": {"track": got, "pads": PADS}},
        holds=holds,
    )
    return recording, [masks for _, masks in shots]


def aim(time_s: float) -> np.ndarray:
    """The wrist camera's pose: beside the gripper, looking at what is between the pads."""
    got = track()
    base = rigid.between(got["time_s"], got["base"], time_s)
    eye = rigid.put(base, np.array([0.10, 0.0, 0.0]))
    return look_at(eye, rigid.put(base, np.array([0, 0, 0.12])))


def outlines(recording, masks, names=(TAKEN, STAYS), board: str = "table") -> Labels:
    """What the outlines' stage would say of the pictures if it made no mistake."""
    labels, boards = {}, {}
    for p, shown in zip(sorted(recording.pictures, key=lambda p: p.index), masks):
        labels[p.index] = sum(np.uint8(n) * shown[name] for n, name in enumerate(names, 1))  # fmt: skip
        boards[p.index] = shown[board]
    return Labels(tuple(names), labels, boards)


def things() -> list[Placed]:
    """The can and the carton as the stage that places them gives them: their true shapes, where they stood."""
    out = []
    for name, material, (v, f), at, rgb in (
        (TAKEN, "metal", cylinder_mesh(*CAN, sides=24), CAN_AT, (200, 40, 40)),
        (STAYS, "paper", box_mesh(CARTON), CARTON_AT, (40, 80, 200)),
    ):
        shape = Shape(v, f, np.tile(np.uint8(rgb), (len(v), 1)))
        out.append(Placed(Thing(name, name, material=material), shape, at, 0.95))
    return out


def stages(folder):
    """The recording with what the stages before the scene make of it: the outlines, the placed things, their colliders
    and their track."""
    rec, masks = make(folder)
    placed = things()
    colliders = {p.thing.name: collide.collider(p.shape.vertices, p.shape.faces, cells=60) for p in placed}  # fmt: skip
    ways, named = tracks.assigned(rec.grippers, {p.thing.name: (p.thing, p.vertices) for p in placed}, holds.of(rec))  # fmt: skip
    placed = [replace(p, way=ways[p.thing.name]) for p in placed]
    return rec, outlines(rec, masks), placed, colliders, tracks.by_holds(rec, ways, named)  # fmt: skip


def room(rec, labels, placed, colliders, followed):
    """What stands around the things."""
    taken = Taken(rec, labels, placed, followed, render.Cpu())
    pictures = surroundings.chosen(rec, labels.of)
    looks = [
        Look(p.camera.K, p.cam2world, rec.depth(p), rec.sure(p), rec.hidden(p), labels.of[p.index], labels.boards[p.index])
        for p in pictures
    ]  # fmt: skip
    standing = [
        surroundings.Standing(
            p.thing.name,
            p.vertices,
            p.shape.faces,
            [rigid.put(p.pose, c.vertices.astype(float)) for c in colliders[p.thing.name].pieces],
            True,
        )
        for p in placed
    ]  # fmt: skip
    v, f, c = surroundings.fused(rec, pictures, taken)
    return surroundings.of(v, f, c, Votes(looks), standing, np.zeros((0, 3)))
