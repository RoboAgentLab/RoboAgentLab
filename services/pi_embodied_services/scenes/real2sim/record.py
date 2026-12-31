"""Things and their surroundings as records of the asset store, and the scene that holds them (``infra/real2sim``).

Every thing is an asset of its own, whose frame stands upright with its origin under the thing: its convex pieces collide, its
mesh is seen, and its mass and inertia are those of the solid its mesh stands for. What stands around the things is one more
asset, ``room``, which is fixed to the world. Doors and drawers are links of that one, since a door may touch the frame it is hung
in, and only links of one asset can be told not to collide.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from pi_embodied_services.scenes import asset_spec, export, mesh
from pi_embodied_services.scenes import spec as base
from pi_embodied_services.scenes.asset_record import MAX_GEOMS
from pi_embodied_services.scenes.asset_store import AssetStore
from pi_embodied_services.scenes.mesh import Mesh
from pi_embodied_services.scenes.mesh_import import plain_text
from pi_embodied_services.scenes.real2sim import rigid
from pi_embodied_services.scenes.real2sim.capture import Recording
from pi_embodied_services.scenes.real2sim.collide import Collider
from pi_embodied_services.scenes.real2sim.placed import Placed
from pi_embodied_services.scenes.real2sim.skin import Skin
from pi_embodied_services.scenes.real2sim.things import ROOM

#: The lightest a thing can be (kg).
LIGHTEST = 1e-3
#: The least second moment of a kilogram about any axis (m2), and of a thing (kg m2): a sheet's is a millimetre's at least, or it
#: would spin up at the first touch.
THINNEST, LEAST_MOMENT = 1e-6, 5e-8
#: The friction of what stands around.
ROOM_FRICTION = 0.6
#: What a joint resists with, which no picture shows: damping (N m s/rad, N s/m) and friction (N m, N) of an ordinary door
#: and drawer.
RESISTS = {"hinge": (0.2, 0.1), "slide": (5.0, 1.0)}
#: Room left around the scene and over it (m).
AROUND, ABOVE = 0.3, 0.5


@dataclass(frozen=True)
class Maker:
    """Whom the records name for what they hold."""

    recording: Recording
    store: AssetStore
    #: The model that made the shapes; None when they came from somewhere else.
    model: str | None = None

    def source(self, model: str | None) -> dict:
        sha = self.recording.sha256
        # A hub's models have a slash in their names, and a record's text takes none.
        model = model and plain_text(model)
        made = {"provider": "real2sim", "model": model, "inputs": {"recording": sha}}
        return {"format": "views", "sha256": sha, "made": made}

    def put(self, record: dict) -> str:
        """The record's digest in the store, once it is one that the platform takes."""
        text = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)  # fmt: skip
        asset_spec.load(text, self.store)
        return self.store.put(text.encode())


def _geoms(pieces: list[Mesh], frame: np.ndarray, friction: float, store: AssetStore) -> list[dict]:  # fmt: skip
    out = []
    for p in pieces:
        v = rigid.put(frame, p.vertices.astype(np.float64)).astype(np.float32)
        out.append({"type": "mesh", "mesh": store.put(mesh.to_stl(Mesh(v, p.faces))), "friction": friction})  # fmt: skip
    return out


def mass_of(p: Placed, c: Collider) -> float:
    given = p.thing.mass
    return max(c.volume * p.thing.density, LIGHTEST) if given is None else given


def inertial(p: Placed, c: Collider, frame: np.ndarray) -> dict:
    """The mass, its centre and the inertia about that, in the frame ``frame`` has from the thing's own."""
    mass, turn = mass_of(p, c), frame[:3, :3]
    inertia = turn @ c.inertia @ turn.T * mass
    # The second moments along the main axes are what a thin thing has too little of.
    second, axes = np.linalg.eigh(np.eye(3) * np.trace(inertia) / 2 - inertia)
    second = np.maximum(second, max(mass * THINNEST, LEAST_MOMENT))
    inertia = np.eye(3) * second.sum() - (axes * second) @ axes.T
    (xx, xy, xz), (_, yy, yz), (_, _, zz) = inertia.tolist()
    return {
        "mass": mass,
        "pos": rigid.put(frame, c.centre).tolist(),
        "inertia": [xx, yy, zz, xy, xz, yz],
    }


def of_thing(p: Placed, c: Collider, skin: Skin, maker: Maker) -> tuple[str, np.ndarray]:  # fmt: skip
    """The digest of a thing's record, and where in the scene the record's origin is."""
    v = p.vertices
    low, high = v.min(axis=0), v.max(axis=0)
    foot = np.array([*(low[:2] + high[:2]) / 2, low[2]])
    frame = rigid.motion(shift=-foot) @ p.pose
    body = {
        "name": "body",
        "geoms": _geoms(c.pieces, frame, p.thing.friction, maker.store),
        "visuals": [skin.visual(maker.store, frame)],
        "inertial": inertial(p, c, frame),
    }
    record = {
        "version": 2,
        "name": p.thing.name,
        "description": plain_text(p.thing.prompt),
        "mount": "standing" if p.thing.movable else "mounted",
        "origin": {
            "scale": "estimated",
            "mass": "estimated" if p.thing.mass is None else "measured",
            "friction": "prior",
        },
        "source": maker.source(maker.model),
        "links": [body],
        "joints": [],
    }
    return maker.put(record), foot


def of_room(pieces: list[Mesh], skins: list[Skin], jointed: list[tuple[Placed, Collider, Skin]], maker: Maker) -> str:  # fmt: skip
    """The digest of the record of what stands around, in the scene's own frame."""
    geoms = _geoms(pieces, np.eye(4), ROOM_FRICTION, maker.store)
    parts = [geoms[k : k + MAX_GEOMS] for k in range(0, len(geoms), MAX_GEOMS)] or [[]]
    links = [{"name": ROOM if k == 0 else f"{ROOM}_{k + 1}", "geoms": g} for k, g in enumerate(parts)]  # fmt: skip
    fixed = [link["name"] for link in links]
    # A link with nothing to be seen is drawn as what it touches with: each gets its part of the largest skin.
    *rest, largest = sorted(skins, key=lambda s: len(s.mesh.faces)) or [None]
    for link, skin in zip(links, largest.cut(len(links)) if largest else []):
        link["visuals"] = [skin.visual(maker.store, np.eye(4))]
    links[0].setdefault("visuals", []).extend(s.visual(maker.store, np.eye(4)) for s in rest)  # fmt: skip
    joints = [{"name": n, "parent": ROOM, "child": n, "type": "fixed", "origin": [0, 0, 0]} for n in fixed[1:]]  # fmt: skip
    for p, c, skin in jointed:
        name, joint = p.thing.name, p.way.joint
        frame = rigid.motion(shift=-joint.origin) @ p.pose
        damping, friction = RESISTS[joint.kind]
        links.append(
            {
                "name": name,
                "geoms": _geoms(c.pieces, frame, p.thing.friction, maker.store),
                "visuals": [skin.visual(maker.store, frame)],
                "inertial": inertial(p, c, frame),
            }
        )
        joints.append(
            {
                "name": name,
                "parent": ROOM,
                "child": name,
                "type": joint.kind,
                "axis": joint.axis.tolist(),
                "origin": joint.origin.tolist(),
                "range": list(joint.range),
                "damping": damping,
                "friction_loss": friction,
            }
        )
    record = {
        "version": 2,
        "name": ROOM,
        "description": f"What stands around the things of {maker.recording.name}",
        "mount": "mounted",
        "origin": {"scale": "measured", "mass": "estimated" if jointed else "unstated", "friction": "prior"},
        "source": maker.source(None),
        "links": links,
        "joints": joints,
        "contact_free": [[p.thing.name, link] for p, _, _ in jointed for link in fixed],
    }  # fmt: skip
    return maker.put(record)


@dataclass
class Layout:
    """The records where they stand, in the levelled scene."""

    name: str
    #: By their names: the digest of a record, and the scene from its frame.
    assets: dict[str, tuple[str, np.ndarray]]
    #: Everything that collides lies between these.
    low: np.ndarray
    high: np.ndarray
    cameras: list[tuple[dict, np.ndarray]] = field(default_factory=list)

    @property
    def shift(self) -> np.ndarray:
        """From the levelled scene to the one the platform takes, whose ground is the lowest there is and which is about
        its middle."""
        return -np.array([*(self.low[:2] + self.high[:2]) / 2, self.low[2]])

    def spec(self) -> dict:
        """The scene of these records (``scenes/spec.py``)."""
        shift = self.shift
        wide = np.ptp([self.low, self.high], axis=0) + [2 * AROUND, 2 * AROUND, ABOVE]
        put = lambda pose: {"pos": (pose[:3, 3] + shift).tolist(), "quat": export.quaternion(pose[:3, :3])}  # noqa: E731  # fmt: skip
        return {
            "version": base.WIDE,
            "name": self.name,
            "world": {"size": wide.tolist()},
            "ground": {"friction": ROOM_FRICTION},
            "bodies": [],
            "assets": [{"name": n, "asset": d, **put(pose)} for n, (d, pose) in self.assets.items()],
            "cameras": [{**look, **put(pose)} for look, pose in self.cameras],
        }  # fmt: skip


def cameras_of(recording: Recording) -> list[tuple[dict, np.ndarray]]:
    """The cameras no gripper carries as a scene's, and where each is at first. A scene's camera looks at the middle of its
    picture, and one of a recording may look a little beside it."""
    out = []
    for name, camera in recording.cameras.items():
        first = next((p for p in recording.pictures if p.camera is camera), None)
        if camera.on is not None or first is None:
            continue
        # A scene's camera looks along its -z and has y up.
        pose = first.cam2world @ np.diag([1.0, -1.0, -1.0, 1.0])
        w, h = camera.size
        fovy = 2 * np.degrees(np.arctan(h / 2 / camera.K[1, 1]))
        out.append(({"name": name, "fovy": float(fovy), "size": [w, h]}, pose))
    return out
