"""The scene (``infra/real2sim``): every thing and what stands around them as records of the asset store, painted from the
recording and brought to rest, in a scene spec of the platform's second version (``scenes/spec.py``).

A scene holds only so much, and what does not fit is left out by name: things beyond the most assets, pieces of the room
beyond the most shapes, the smallest first.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from pi_embodied_services.scenes import asset_spec, export
from pi_embodied_services.scenes import spec as base
from pi_embodied_services.scenes.asset_store import AssetStore
from pi_embodied_services.scenes.real2sim import (
    record,
    rigid,
    skin,
    stand,
    surroundings,
)
from pi_embodied_services.scenes.real2sim.capture import Recording
from pi_embodied_services.scenes.real2sim.collide import Collider
from pi_embodied_services.scenes.real2sim.labels import Labels, Taken
from pi_embodied_services.scenes.real2sim.placed import Placed
from pi_embodied_services.scenes.real2sim.record import Layout, Maker
from pi_embodied_services.scenes.real2sim.skin import Skin
from pi_embodied_services.scenes.real2sim.surroundings import Surroundings
from pi_embodied_services.scenes.real2sim.things import ROOM
from pi_embodied_services.scenes.real2sim.track import Track


@dataclass(frozen=True)
class Scene:
    #: The spec, ``scenes.gen``'s input.
    spec: dict
    #: The platform's scene from the levelled one.
    shift: np.ndarray
    things: dict[str, dict]
    room: dict | None
    left_out: list[dict] = field(default_factory=list)


def _room_skins(recording: Recording, labels: Labels, room: Surroundings | None, placed: list[Placed], taken: Taken, drawer, corners: int) -> dict[str, Skin]:  # fmt: skip
    """What is seen of the room: the board, the rest of the fused surface with at most so many ``corners``, and what is
    behind it all."""
    out, measured = {}, []
    if room is not None:
        pictures = surroundings.chosen(recording, labels.of)
        if room.tops:
            out["board"] = skin.of_board(recording, labels, pictures, taken, room.tops)
        rest = skin.of_room(recording, pictures, taken, room, [p.vertices for p in placed], corners)  # fmt: skip
        if rest is not None:
            out["surface"] = rest
        measured = [(s.mesh.vertices.astype(np.float64), s.mesh.faces) for s in out.values()]  # fmt: skip
    far = skin.behind(recording, taken, drawer, measured)
    return out if far is None else {**out, "behind": far}


def _as_many_as_fit(placed: list[Placed], colliders: dict[str, Collider], slabs: int) -> tuple[list[Placed], list[dict]]:  # fmt: skip
    """The things a scene has places for, in the order of the list and beside the room with its ``slabs``, which they stand on; and of the
    others why not."""
    kept, left_out, assets, pieces = [], [], 1, slabs
    for p in placed:
        own, parts = p.way.joint is None, len(colliders[p.thing.name].pieces)
        if assets + own <= base.MAX_WIDE_ASSETS and pieces + parts <= base.MAX_SHAPES:
            kept.append(p)
            assets, pieces = assets + own, pieces + parts
        else:
            full = pieces + parts > base.MAX_SHAPES
            holds = f"{base.MAX_SHAPES} pieces" if full else f"{base.MAX_WIDE_ASSETS} assets"  # fmt: skip
            left_out.append({"name": p.thing.name, "why": f"a scene holds {holds}"})
    return kept, left_out


def build(recording: Recording, labels: Labels, placed: list[Placed], colliders: dict[str, Collider], track: Track, room: Surroundings | None, store: AssetStore, *, drawer, model: str | None = None) -> Scene:  # fmt: skip
    """The scene of a levelled recording. ``model`` is what made the things' shapes."""
    maker = Maker(recording, store, model)
    taken = Taken(recording, labels, placed, track, drawer)
    kept, left_out = _as_many_as_fit(placed, colliders, 0 if room is None else room.account["slabs"])  # fmt: skip
    single = [p for p in kept if p.way.joint is None]
    jointed = [p for p in kept if p.way.joint is not None]
    kept = [*single, *jointed]
    most = min(skin.THING_FACES, skin.THINGS_FACES // max(len(kept), 1))
    skins = {p.thing.name: skin.of_thing(recording, labels, p, track, drawer, most) for p in single}  # fmt: skip
    most = min(most, skin.JOINTED_FACES // max(len(jointed), 1))
    skins |= {p.thing.name: skin.of_thing(recording, labels, p, track, drawer, most) for p in jointed}  # fmt: skip

    assets, corners = {}, [np.zeros((1, 3))]
    for p in single:
        c = colliders[p.thing.name]
        digest, foot = record.of_thing(p, c, skins[p.thing.name], maker)
        assets[p.thing.name] = (digest, rigid.motion(shift=foot))
    for p in kept:
        corners += [
            rigid.put(p.pose, c.vertices) for c in colliders[p.thing.name].pieces
        ]
    around = None
    # The slabs come first, then the rest from the largest to the smallest.
    free = base.MAX_SHAPES - sum(len(colliders[p.thing.name].pieces) for p in kept)
    pieces = [] if room is None else room.pieces[:free]
    # No asset is without a collider: where the depth shows nothing near the work there is no room.
    if pieces or jointed:
        free = skin.CORNERS - sum(len(s.mesh.vertices) for s in skins.values())
        seen = _room_skins(recording, labels, room, placed, taken, drawer, free)  # fmt: skip
        parts = [(p, colliders[p.thing.name], skins[p.thing.name]) for p in jointed]
        digest = record.of_room(pieces, list(seen.values()), parts, maker)
        assets = {ROOM: (digest, np.eye(4)), **assets}
        corners += [piece.vertices for piece in pieces]
        around = {
            **({} if room is None else room.account),
            "asset": digest,
            "pieces": len(pieces),
            "pieces_left_out": 0 if room is None else len(room.pieces) - len(pieces),
            "painted": {n: {"seen": round(s.seen, 3), "triangles": len(s.mesh.faces)} for n, s in seen.items()},
        }  # fmt: skip
    every = np.concatenate(corners).astype(np.float64)
    layout = Layout(recording.name, assets, every.min(axis=0), every.max(axis=0), record.cameras_of(recording))  # fmt: skip
    spec = layout.spec()
    held = {p.thing.name for p in single if p.in_hand is not None}
    whole = base.validate(spec, store)
    rest = stand.settled(whole, held)
    spec = _at_rest(spec, whole, rest.poses)
    base.validate(spec, store)

    things = {}
    for p in kept:
        name, c = p.thing.name, colliders[p.thing.name]
        things[name] = {
            "asset": assets[name][0] if name in assets else None,
            "mass_kg": round(record.mass_of(p, c), 4),
            "mass_by": "given"
            if p.thing.mass is not None
            else f"{c.volume * 1e6:.0f} cm3 of {p.thing.material}",  # fmt: skip
            "friction": p.thing.friction,
            "triangles": len(skins[name].mesh.faces),
            "painted": round(skins[name].seen, 3),
            "in_hand": p.in_hand,
            **rest.account.get(name, {}),
        }
    if around is not None:
        around["deepest_overlap_mm"] = [round(d * 1000, 2) for d in rest.deepest]
    return Scene(spec, rigid.motion(shift=layout.shift), things, around, left_out)


def _at_rest(spec: dict, whole: base.Scene, poses: dict[str, np.ndarray]) -> dict:
    """The spec, which ``whole`` is as read, with the things where they came to rest. What stands on the ground has sunk into it by
    some hundredths of a millimetre, as things do in MuJoCo, and a spec takes nothing from under it: so much it is lifted."""
    out = copy.deepcopy(spec)
    for asset, read in zip(out["assets"], whole.assets):
        if asset["name"] in poses:
            pose = poses[asset["name"]]
            at, quat = pose[:3, 3].tolist(), export.quaternion(pose[:3, :3])
            boxes = asset_spec.rest_boxes(read["spec"], at, quat)
            at[2] -= min(0.0, *(low[2] for _, _, low, _ in boxes))
            asset["pos"], asset["quat"] = at, quat
    return out
