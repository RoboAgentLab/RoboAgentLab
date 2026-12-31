"""The check of a reconstruction (``infra/real2sim``): the recorded grippers go their recorded ways through the scene, and the things
have to do what they did.

There are two runs. In the first a thing is tied to the gripper that carried it, for as long as it did (``track.py``), and led in it: from
where the two are to each other when the hold begins to where the recording has them at every moment (``guide.py``). Let go, it is
left to the physics. That shows whether the fingers closed on the thing, and whether it stays where it was set down. In the second
nothing is tied or led. The fingers press as hard as the recording felt them press, and friction has to do the rest. Each says for
every hold how many of its seconds the thing really went with the gripper, by their poses, and how many it was on its recorded way, and
for every thing how far it was from that. (Replaying the recorded motion as the check: RoboSimStudio, DexAgent;
a hold that needs no tie: RoboSkills, DexAgent, RoboShadow.)

The gripper is the user's own MuJoCo model (:func:`load`), whose fingers collide as slices, since the hull of a whole finger fills the
opening behind its pad. Without one it is what the recording says of it: two pads that stand where they stood, with nothing
behind them. Either goes its way as strongly as an arm and no more: where something stands in its way it stays behind. The contacts
are firmer than in the scene as it is compiled, whose are MuJoCo's defaults: by those a light thing sinks into what it is pressed on,
and a held one creeps out of the fingers.

Needs MuJoCo.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

from pi_embodied_services.scenes import compile as compiler
from pi_embodied_services.scenes import export
from pi_embodied_services.scenes import spec as base
from pi_embodied_services.scenes.real2sim import collide, guide, rigid
from pi_embodied_services.scenes.real2sim.capture import Gripper, Recording
from pi_embodied_services.scenes.real2sim.stand import came_apart
from pi_embodied_services.scenes.real2sim.track import CARRIES, Track
from pi_embodied_services.scenes.spec import Scene, SpecError

#: Seconds from one kept pose to the next.
EVERY = 0.02
#: How near the fingers a thing has to be to be what they hold (m).
NEAR = 0.060
#: How far a thing may move and turn in the hand that carries it (m, degrees); it counts from this long after the hold began (s).
KEPT, KEPT_DEG, CLOSED = 0.020, 25.0, 0.2
#: A thing is on its recorded way when it is no farther from it than this (m, degrees). It moved when that way goes this far.
ON_ITS_WAY, MOVED = (0.030, 30.0), (0.020, 20.0)
#: A thing is led onto its recorded way over this time at least (s), and no faster than this (m/s, rad/s).
EASED, SHIFTED, TURNED = 0.35, 0.15, 3.0
#: The newtons a finger may use outside of a hold; and in one, the least and the most of what the recording felt.
FREE, PRESS = 20.0, (5.0, 12.0)
#: How much further shut the fingers want to be in a hold without a tie (m, each), and the seconds over which they come to it.
SHUTS, SMOOTH = 0.020, 0.08
#: The fingers' drive at the pad: N/m, and N s/m of damping.
STIFF, DAMPED = 1000.0, 15.0
#: What pads are to a contact, whatever they touch: sliding, spinning and rolling friction, unless the gripper's file has others, and the
#: time a contact takes.
PAD_FRICTION, PAD_SOLREF = (1.5, 0.05, 0.001), (0.004, 1.0)
#: What everything else is to a contact: the time one takes, and how little it gives. By MuJoCo's defaults 20 N press a carton of 150 g
#: through a board of 3 cm.
FIRM = (0.006, 1.0), (0.95, 0.99, 0.001)
#: By how much harder a contact holds against sliding and spinning than against pressing. MuJoCo's friction gives way slowly under any
#: load: at 10 a can that pads touch at one point each turns between them by 5 degrees a second, with a third of what they could hold.
HOLDS_STILL = 100
#: Bare pads: their thickness and their weight (m, kg).
PLATE, PLATE_MASS = 0.006, 0.05
PADS = ("pad_0", "pad_1")
#: What a gripper hangs on, as on the end of an arm: its weight and its moment about any axis (kg, kg m2). What it takes up has to be light
#: beside it, or draws it off its way.
CARRIER = (1.0, 0.01)
#: The most it pushes and turns with (N, N m), and how stiffly it follows its way (1/s), whose speed is evened over so many steps.
PUSHES, TWISTS, FOLLOWS, EVENED = 80.0, 8.0, 150.0, 20
#: How much faster than its way it goes to come back to that (m/s, rad/s): any faster, and it could not stop there with what it has.
BACK = (0.5, 5.0)
#: The time the gear between the fingers takes, and a tie (s).
GEARED, HELD = 0.004, 0.006
#: The radius of the point distances are measured from (m).
PROBE = 0.0005
FILE_BYTES = 1 << 20


# ---------------------------------------------------------------------------
# A gripper for the simulator


@dataclass(frozen=True)
class Jaw:
    """A joint that moves one finger."""

    joint: str
    #: Rows of [opening (m), the joint's position there], by rising opening.
    at: np.ndarray
    #: What the joint has to give for a newton at the pad: 1 for a slide, the arm's length (m) for a hinge.
    arm: float = 1.0

    def where(self, width) -> np.ndarray:
        return np.interp(width, self.at[:, 0], self.at[:, 1])

    @property
    def shuts(self) -> float:
        """The way the joint goes when the opening shrinks."""
        return math.copysign(1.0, self.at[0, 1] - self.at[-1, 1])


@dataclass(frozen=True)
class Hand:
    """A gripper's model: a MuJoCo spec of it, the body whose frame is the recording's base, and what moves its fingers."""

    make: Callable[[Gripper], object]
    base: str
    jaws: tuple[Jaw, Jaw]
    #: Bare pads, which stand where the recording has them at each opening.
    bare: bool = False
    #: What it was made from, for the account, and the digest that tells it from others (:func:`_digest`).
    of: str = "its two pads alone"
    sha256: str | None = None


def _as_pad(geom, friction=PAD_FRICTION) -> None:
    geom.friction, geom.solref = friction, PAD_SOLREF
    geom.condim, geom.priority = 4, 1


def _plates(gripper: Gripper):
    """The pads as two plates, each on a slide along its own normal."""
    import mujoco

    spec = mujoco.MjSpec()
    top = spec.worldbody.add_body(name="base")
    across, along = gripper.pads.size
    for name in PADS:
        plate = top.add_body(name=name)
        plate.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1])
        geom = plate.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[across / 2, along / 2, PLATE / 2],
            pos=[0, 0, -PLATE / 2],
            mass=PLATE_MASS,
        )
        _as_pad(geom)
    return spec


#: The hand of a recording without a model. Its joints are 0 where the recording has the pads, and rise as they shut.
BARE = Hand(_plates, "base", tuple(Jaw(n, np.array([[0.0, 0.0], [1.0, -0.0]])) for n in PADS), True)  # fmt: skip


def load(path: str | Path) -> Hand:
    """A gripper of the user's own, from a file beside its MuJoCo model:

    {"model": "gripper.xml", "base": "palm", "pads": ["left_pad", "right_pad"],
     "pad_friction": [1.3, 0.007, 0.0002],
     "jaws": [{"joint": "left", "at": [[0.0, 0.40], [0.10, 0.0]], "arm": 0.125},
              {"joint": "right", "at": [[0.0, -0.40], [0.10, 0.0]], "arm": 0.125}]}

    ``base`` is the body whose frame the recording's track gives, ``pads`` the geoms that touch, and ``at`` where a joint is
    at an opening between them. ``pad_friction`` is theirs where it is known: sliding, spinning (m) and rolling (m), as MuJoCo has it. ``arm`` is for a joint that turns: the metres from it to the pad."""
    path = Path(path)
    if path.stat().st_size > FILE_BYTES:
        raise SpecError(f"{path.name} is over {FILE_BYTES} bytes")
    raw = path.read_bytes()
    body = base.parse(raw, FILE_BYTES)
    base._object(body, "the gripper", ("model", "base", "jaws"), ("pads", "pad_friction"))  # fmt: skip
    jaws, pads = body["jaws"], body.get("pads", [])
    friction = base._vector(body.get("pad_friction", list(PAD_FRICTION)), "pad_friction", 3, 0, 5)  # fmt: skip
    if not isinstance(jaws, list) or len(jaws) != 2:
        raise SpecError("jaws must be the joints of the two fingers")
    names = [body["model"], body["base"], *(pads if isinstance(pads, list) else [None])]
    if not all(isinstance(n, str) for n in names):
        raise SpecError("model and base must be names, and pads a list of names of geoms")  # fmt: skip
    out = []
    for i, given in enumerate(jaws):
        at = f"jaws[{i}]"
        base._object(given, at, ("joint", "at"), ("arm",))
        rows = given["at"]
        if not isinstance(given["joint"], str) or not isinstance(rows, list) or not 2 <= len(rows) <= 256:  # fmt: skip
            raise SpecError(f"{at} must name a joint, and where it is at two openings or more")  # fmt: skip
        rows = np.array([base._vector(r, f"{at}.at[{k}]", 2, -10, 10) for k, r in enumerate(rows)])  # fmt: skip
        if (np.diff(rows[:, 0]) <= 0).any() or rows[0, 1] == rows[-1, 1]:
            raise SpecError(f"{at}.at must be rows of [opening, position] by rising opening, in which the joint moves")  # fmt: skip
        out.append(Jaw(given["joint"], rows, base._number(given.get("arm", 1.0), f"{at}.arm", 1e-3, 10)))  # fmt: skip
    model = path.parent / body["model"]
    return Hand(lambda gripper: _own(model, gripper, body["base"], out, pads, friction), body["base"], tuple(out), False, path.name, _digest(raw, model))  # fmt: skip


def _digest(raw: bytes, path: Path) -> str:
    """The SHA-256 of a gripper's file and of the model it names with its meshes, as MuJoCo compiles it."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(path))
    whole = np.zeros(mujoco.mj_sizeModel(model), np.uint8)
    mujoco.mj_saveModel(model, None, whole)
    return hashlib.sha256(raw + whole.tobytes()).hexdigest()


def _own(path: Path, gripper: Gripper, top: str, jaws: list[Jaw], pads: list[str], friction: list[float]):  # fmt: skip
    """The spec of a gripper's model, its fingers cut into slices."""
    import mujoco

    spec = mujoco.MjSpec.from_file(str(path))
    model = _named(spec)
    data = mujoco.MjData(model)
    try:
        palm = model.body(top).id
        for jaw in jaws:
            data.qpos[model.joint(jaw.joint).qposadr[0]] = jaw.at[:, 1].mean()
        fingers = [int(model.joint(j.joint).bodyid[0]) for j in jaws]
        soft = {int(model.geom(n).id) for n in pads}
    except KeyError as e:
        raise SpecError(f"{path.name}: {str(e.args[0])[:200]}") from None
    mujoco.mj_kinematics(model, data)
    along = data.xmat[palm].reshape(3, 3) @ gripper.pads.along
    for k in range(1, model.nbody):
        part = spec.body(model.body(k).name)
        for i, geom in enumerate(list(part.geoms)):
            g = int(model.body_geomadr[k]) + i
            if g in soft:
                _as_pad(geom, friction)
            elif _finger(model, k, fingers) and (model.geom_contype[g] or model.geom_conaffinity[g]) and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:  # fmt: skip
                _slice(spec, part, geom, f"slice_{g}", *_mesh_of(model, g), data.xmat[k].reshape(3, 3).T @ along)  # fmt: skip
    return spec


def _named(spec):
    """Gives every body of a spec a name, and compiles a copy of it."""
    for i, body in enumerate(spec.bodies):
        body.name = body.name or f"part_{i}"
    return spec.copy().compile()


def _finger(model, k: int, fingers: list[int]) -> int:
    """The finger a body belongs to; 0 for one that belongs to none."""
    while k and k not in fingers:
        k = int(model.body_parentid[k])
    return k


def _mesh_of(model, g: int) -> tuple[np.ndarray, np.ndarray]:
    """The triangles of a geom's mesh in its body's frame."""
    k = int(model.geom_dataid[g])
    v = model.mesh_vert[model.mesh_vertadr[k] :][: model.mesh_vertnum[k]].astype(float)
    f = model.mesh_face[model.mesh_faceadr[k] :][: model.mesh_facenum[k]]
    w, x, y, z = model.geom_quat[g]
    return rigid.put(rigid.motion(np.array(base._matrix([w, x, y, z])), model.geom_pos[g]), v), f  # fmt: skip


def _slice(spec, part, geom, name: str, v: np.ndarray, f: np.ndarray, along: np.ndarray) -> None:  # fmt: skip
    """Puts slices in place of what a geom touches with; what it weighs and how it looks stay its own."""
    import mujoco

    for n, piece in enumerate(collide.slices(v, f, along)):
        corners, faces = piece.vertices.astype(float).ravel(), piece.faces.ravel()
        spec.add_mesh(name=f"{name}_{n}", uservert=corners, userface=faces)
        new = part.add_geom(name=f"{name}_{n}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{name}_{n}")  # fmt: skip
        new.mass, new.friction, new.contype, new.conaffinity = 0, geom.friction, geom.contype, geom.conaffinity  # fmt: skip
        new.condim, new.rgba, new.group = geom.condim, [0, 0, 0, 0], 3
    geom.contype = geom.conaffinity = 0


# ---------------------------------------------------------------------------
# The scene with the grippers in it


@dataclass(frozen=True)
class _Grip:
    """A gripper's places in the compiled model."""

    body: int
    #: Where its place and turn begin among the scene's, and their speeds.
    qpos: int
    dof: int
    drives: list[int]
    #: The bodies of bare pads.
    plates: list[int]


def _nothing(geom) -> None:
    """Makes a geom one that touches nothing and is not seen."""
    geom.contype = geom.conaffinity = 0
    geom.rgba = [0, 0, 0, 0]


def _tie(spec, name: str, kind, a: str, b: str) -> None:
    """A tie between two bodies that is off."""
    import mujoco

    tie = spec.add_equality(name=name, type=kind, objtype=mujoco.mjtObj.mjOBJ_BODY, name1=a, name2=b)  # fmt: skip
    tie.active, tie.solref = False, [HELD, 1.0]
    # Both at one place, in one frame, and a turn weighed as a shift of a metre.
    tie.data = [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1] if kind == mujoco.mjtEq.mjEQ_WELD else [0.0] * 11  # fmt: skip


def _fitted(hand: Hand, gripper: Gripper):
    """The gripper's spec, whose parts are blind to each other but for the two fingers, and its base's frame from the
    model's world."""
    import mujoco

    spec = hand.make(gripper)
    model = _named(spec)
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    try:
        k = model.body(hand.base).id
        fingers = [int(model.joint(j.joint).bodyid[0]) for j in hand.jaws]
    except KeyError as e:
        raise SpecError(f"the gripper's model: {str(e.args[0])[:200]}") from None
    names = [model.body(k).name for k in range(model.nbody)]
    whose = [_finger(model, k, fingers) for k in range(model.nbody)]
    for a in range(1, model.nbody):
        for b in range(a + 1, model.nbody):
            if whose[a] == whose[b] or not whose[a] or not whose[b]:
                spec.add_exclude(bodyname1=names[a], bodyname2=names[b])
    return spec, rigid.inverse(rigid.motion(data.xmat[k].reshape(3, 3), data.xpos[k]))


class _World:
    """The compiled scene with every gripper of the recording in it. Each hangs on a body that is pushed along its recorded way, and
    is tied to every thing by a tie that is off until it is needed."""

    def __init__(self, scene: Scene, recording: Recording, hands: Mapping[str, Hand], start_s: float):  # fmt: skip
        import mujoco

        self.mujoco, self.grippers, self.hands = mujoco, recording.grippers, hands
        kinds, objects = mujoco.mjtEq, mujoco.mjtObj
        spec = mujoco.MjSpec.from_string(compiler.unpainted(compiler.to_mjcf(scene)))
        spec.option.cone, spec.option.impratio = (
            mujoco.mjtCone.mjCONE_ELLIPTIC,
            HOLDS_STILL,
        )
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        for geom in spec.geoms:
            geom.solref, geom.solimp[:3] = FIRM
        plain = spec.copy().compile()
        # The body of each thing: free, or on the joint of the room that has its name.
        bodies = {}
        for asset in scene.assets:
            if asset["spec"]["mount"] == "standing":
                k = plain.joint(f"{asset['name']}/{compiler.ASSET_ROOT}").bodyid[0]
                bodies[asset["name"]] = plain.body(k).name, kinds.mjEQ_WELD
            for joint in asset["spec"]["joints"]:
                if joint["type"] != "fixed":
                    bodies[joint["name"]] = f"{asset['name']}/{joint['child']}", kinds.mjEQ_CONNECT  # fmt: skip
        _nothing(spec.worldbody.add_body(name="pi_probe").add_geom(name="pi_probe", size=[PROBE, 0, 0]))  # fmt: skip
        for name, gripper in self.grippers.items():
            hand, at = hands[name], gripper.at(start_s)
            place = {"pos": at[:3, 3], "quat": export.quaternion(at[:3, :3])}
            carrier = spec.worldbody.add_body(name=f"pi_{name}", **place)
            carrier.add_freejoint()
            carrier.mass, carrier.inertia, carrier.explicitinertial = CARRIER[0], [CARRIER[1]] * 3, True  # fmt: skip
            # Left out, the middle of its weight is as far from the gripper as that is from the world.
            carrier.ipos, carrier.iquat = [0, 0, 0], [1, 0, 0, 0]
            own, fit = _fitted(hand, gripper)
            frame = carrier.add_frame(pos=fit[:3, 3], quat=export.quaternion(fit[:3, :3]))  # fmt: skip
            spec.attach(own, prefix=f"pi_{name}/", frame=frame)
            # The fingers are geared together: what stands between them is centred, and neither gives way alone.
            first, second = hand.jaws
            way = [0.0, 1.0] if hand.bare else np.polyfit(first.where(second.at[:, 0]), second.at[:, 1], 1)[::-1]  # fmt: skip
            ends = {"name1": f"pi_{name}/{second.joint}", "name2": f"pi_{name}/{first.joint}"}  # fmt: skip
            gear = spec.add_equality(name=f"pi_{name}_gear", type=kinds.mjEQ_JOINT, objtype=objects.mjOBJ_JOINT, **ends)  # fmt: skip
            gear.solref, gear.data = [GEARED, 1.0], [*way, *[0.0] * 9]
            for jaw in hand.jaws:
                at = f"pi_{name}/{jaw.joint}"
                drive = spec.add_actuator(name=at, target=at, trntype=mujoco.mjtTrn.mjTRN_JOINT)  # fmt: skip
                stiff, damped = STIFF * jaw.arm**2, DAMPED * jaw.arm**2
                drive.gainprm[0], drive.biastype = stiff, mujoco.mjtBias.mjBIAS_AFFINE
                drive.biasprm[1], drive.biasprm[2] = -stiff, -damped
                drive.forcelimited, drive.forcerange = True, [-1.0, 1.0]
            for thing, (body, kind) in bodies.items():
                _tie(spec, f"pi_{name}_has_{thing}", kind, f"pi_{name}", body)  # fmt: skip
        try:
            self.model = model = spec.compile()
        except ValueError as e:
            raise SpecError(f"the scene does not load with the grippers in it: {str(e)[:300]}") from None  # fmt: skip
        self.data = mujoco.MjData(model)
        self.probe = model.geom("pi_probe").id
        self.things = {n: int(model.body(b).id) for n, (b, _) in bodies.items()}
        solid = (model.geom_contype | model.geom_conaffinity) != 0
        self.shapes = {n: np.flatnonzero(solid & (model.geom_bodyid == k)) for n, k in self.things.items()}  # fmt: skip
        self.grips = {
            name: _Grip(
                int(model.body(f"pi_{name}").id),
                int(model.jnt_qposadr[model.body(f"pi_{name}").jntadr[0]]),
                int(model.body(f"pi_{name}").dofadr[0]),
                [int(model.actuator(f"pi_{name}/{j.joint}").id) for j in hands[name].jaws],
                [int(model.body(f"pi_{name}/{n}").id) for n in PADS] if hands[name].bare else [],
            )
            for name in self.grippers
        }  # fmt: skip
        # A model may bring drives of its own.
        for a in set(range(model.nu)) - {a for g in self.grips.values() for a in g.drives}:  # fmt: skip
            model.actuator_gainprm[a], model.actuator_biasprm[a] = 0, 0
        for name, gripper in self.grippers.items():
            for jaw in hands[name].jaws:
                at = model.joint(f"pi_{name}/{jaw.joint}").qposadr[0]
                self.data.qpos[at] = jaw.where(float(gripper.width_at(start_s)))
        #: The ties that are on: by gripper, the tie and the thing.
        self.has: dict[str, tuple[int, str]] = {}

    def pose(self, body: int) -> np.ndarray:
        return rigid.motion(self.data.xmat[body].reshape(3, 3), self.data.xpos[body])

    def push(self, ways: Mapping[str, tuple[np.ndarray, np.ndarray]]) -> list[str]:
        """Pushes each gripper to where it is to be now, at the speed it has there (m/s, and rad/s about its own axes). Those that
        would need more than they have."""
        model, data = self.model, self.data
        want, force = np.zeros(model.nv), np.zeros(model.nv)
        for name, (at, speed) in ways.items():
            grip, turn = self.grips[name], np.zeros(9)
            place, k = data.qpos[grip.qpos :][:7], slice(grip.dof, grip.dof + 6)
            self.mujoco.mju_quat2Mat(turn, place[3:])
            off = Rotation.from_matrix(turn.reshape(3, 3).T @ at[:3, :3]).as_rotvec()
            off = np.concatenate([at[:3, 3] - place[:3], off])
            back = FOLLOWS / 2 * off
            for part, most in zip((slice(3), slice(3, 6)), BACK):
                back[part] /= max(float(np.linalg.norm(back[part])) / most, 1.0)
            want[k] = 2 * FOLLOWS * (speed + back - data.qvel[k])
        self.mujoco.mj_mulM(model, data, force, want)
        short = []
        for name in ways:
            k = self.grips[name].dof
            k = slice(k, k + 3), slice(k + 3, k + 6)
            needs = max(float(np.linalg.norm(force[p])) / most for p, most in zip(k, (PUSHES, TWISTS)))  # fmt: skip
            if needs > 1:
                short.append(name)
            for part in k:
                # Less of the push takes as much less of the turn: its weight is beside the place it is pushed at, and the one alone would
                # set it spinning. What holds it up against its own weight is not part of that.
                data.qfrc_applied[part] = force[part] / max(needs, 1.0) + data.qfrc_bias[part]  # fmt: skip
        return short

    def grip(self, name: str, width: float, shut: float, most: float) -> None:
        """How wide a gripper stands, by how much further shut its fingers want to be (m, each), and the newtons each may use
        for it."""
        grip, model, data = self.grips[name], self.model, self.data
        if grip.plates:
            for body, face in zip(grip.plates, self.grippers[name].pads.faces(width)):
                model.body_pos[body] = face[:3, 3]
                self.mujoco.mju_mat2Quat(model.body_quat[body], face[:3, :3].ravel())
        for drive, jaw in zip(grip.drives, self.hands[name].jaws):
            data.ctrl[drive] = jaw.where(width) + jaw.shuts * shut / jaw.arm
            model.actuator_forcerange[drive] = -most * jaw.arm, most * jaw.arm

    def far(self, name: str, thing: str) -> float:
        """How far a thing is from what a gripper's fingers close on (m): the middle between its pads, along the finger and
        toward each of them."""
        gripper, at = self.grippers[name], self.pose(self.grips[name].body)
        faces = gripper.pads.faces(self._opening(name))
        middle, half = faces[:, :3, 3].mean(axis=0), gripper.pads.size[1] / 2
        points = [middle, *(middle + s * half * gripper.pads.along for s in (-1, 1)), *((middle + f[:3, 3]) / 2 for f in faces)]  # fmt: skip
        best, data = np.inf, self.data
        for p in rigid.put(at, np.array(points)):
            data.geom_xpos[self.probe] = p
            for g in self.shapes[thing]:
                off = float(np.linalg.norm(data.geom_xpos[g] - p)) - float(self.model.geom_rbound[g])  # fmt: skip
                if off < best:
                    reach = min(best, 10.0)
                    off = self.mujoco.mj_geomDistance(self.model, data, self.probe, int(g), reach, None)  # fmt: skip
                    best = min(best, max(float(off) + PROBE, 0.0))
        return best

    def _opening(self, name: str) -> float:
        """How wide a gripper stands now, by its first finger's joint."""
        jaw, grip = self.hands[name].jaws[0], self.grips[name]
        at = float(self.data.qpos[self.model.joint(f"pi_{name}/{jaw.joint}").qposadr[0]])  # fmt: skip
        if grip.plates:
            a, b = (self.model.body_pos[k] for k in grip.plates)
            return max(float(np.linalg.norm(a - b)) - 2 * at, 0.0)
        rows = jaw.at[np.argsort(jaw.at[:, 1])]
        return float(np.interp(at, rows[:, 1], rows[:, 0]))

    def tie(self, name: str, thing: str) -> None:
        """Ties a thing to a gripper as the two are to each other now: in place and turn, or, when it is on a joint, at the
        middle between the pads alone, for its joint says how it turns."""
        model, data = self.model, self.data
        tie = int(model.equality(f"pi_{name}_has_{thing}").id)
        a, b = self.pose(self.grips[name].body), self.pose(self.things[thing])
        point = self.grippers[name].pads.faces(self._opening(name))[:, :3, 3].mean(axis=0)  # fmt: skip
        there = rigid.put(rigid.inverse(b) @ a, point)
        if model.eq_type[tie] == self.mujoco.mjtEq.mjEQ_CONNECT:
            model.eq_data[tie, :6] = [*point, *there]
        else:
            quat = export.quaternion((rigid.inverse(a) @ b)[:3, :3])
            model.eq_data[tie] = [*there, *point, *quat, 1.0]
        data.eq_active[tie] = 1
        self.has[name] = tie, thing

    def held(self, name: str, thing: str) -> np.ndarray:
        """A thing in the frame of a gripper's base."""
        return rigid.inverse(self.pose(self.grips[name].body)) @ self.pose(self.things[thing])  # fmt: skip

    def lead(self, name: str, held: np.ndarray) -> None:
        """Has the tie of what a gripper holds draw it to a place in that."""
        tie = self.has[name][0]
        data = self.model.eq_data[tie]
        if self.model.eq_type[tie] == self.mujoco.mjtEq.mjEQ_CONNECT:
            data[:3] = rigid.put(held, data[3:6])
        else:
            data[3:6], data[6:10] = rigid.put(held, data[:3]), export.quaternion(held[:3, :3])  # fmt: skip

    def let_go(self, name: str) -> None:
        if name in self.has:
            self.data.eq_active[self.has.pop(name)[0]] = 0


# ---------------------------------------------------------------------------
# A run


@dataclass(frozen=True)
class Run:
    #: Whether a carried thing was tied to its gripper; if not, friction had to hold it.
    tied: bool
    time_s: np.ndarray
    #: Where every thing and every gripper was (N, 4, 4), and where the recording has the things.
    things: dict[str, np.ndarray]
    grippers: dict[str, np.ndarray]
    ways: dict[str, np.ndarray]
    #: What each gripper had and when, and how near its fingers were to it.
    events: list[dict]
    account: dict = field(default_factory=dict)


def _pressing(gripper: Gripper, times: np.ndarray, spans: list[tuple[float, float]], tied: bool) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """How much further shut the fingers want to be at each time, and the force they may use."""
    shut, most = np.zeros(len(times)), np.full(len(times), FREE)
    if tied or not spans:
        return shut, most
    held = np.zeros(len(times))
    for a, b in spans:
        held[(times >= a) & (times <= b)] = 1.0
    n = max(round(SMOOTH / (times[1] - times[0])), 1)
    smooth = lambda x: np.convolve(np.pad(x, n, "edge"), np.ones(n) / n, "same")[n:-n]  # fmt: skip # noqa: E731
    on = smooth(held)
    press = smooth(np.where(held > 0, np.clip(gripper.force_at(times), *PRESS), 0.0))
    return SHUTS * on, np.where(on > 0, np.minimum((1 - on) * FREE + press, FREE), FREE)


def _speeds(at: np.ndarray, dt: float) -> np.ndarray:
    """How fast something goes that is at ``at`` (N, 4, 4) one step after the other: m/s, and rad/s about its own axes."""
    turns = Rotation.from_matrix((rigid.inverse(at[:-1]) @ at[1:])[:, :3, :3]).as_rotvec() / dt  # fmt: skip
    out = np.concatenate([np.gradient(at[:, :3, 3], dt, axis=0), np.concatenate([turns, turns[-1:]])], axis=1)  # fmt: skip
    return ndimage.uniform_filter1d(out, EVENED, axis=0, mode="nearest")


def _onto(now: np.ndarray, want: np.ndarray, since: np.ndarray, middle: np.ndarray) -> np.ndarray:  # fmt: skip
    """The places a held thing is led through, so long after the hold began (s): from where it is, ``now``, to where it is to be."""
    far = float(np.linalg.norm(rigid.put(now, middle) - rigid.put(want[0], middle)))
    takes = max(EASED, far / SHIFTED, float(rigid.angle(rigid.inverse(now) @ want[0])) / TURNED)  # fmt: skip
    return guide.between(now, want, guide.eased(since / takes), middle)


def replay(scene: Scene, recording: Recording, track: Track, *, hands: Mapping[str, Hand] | None = None, tied: bool = True) -> Run:  # fmt: skip
    """The recorded grippers' ways through a scene. ``recording`` and ``track`` are in the scene's own frame, and ``hands`` are the
    models of the grippers, bare pads for those that have none."""
    hands = {n: (hands or {}).get(n, BARE) for n in recording.grippers}
    start, end = track.span
    world = _World(scene, recording, hands, start)
    model, data, mujoco = world.model, world.data, world.mujoco
    mujoco.mj_forward(model, data)
    first = {n: world.pose(k) for n, k in world.things.items()}
    ways = guide.Guide(track, recording.grippers, {n: data.xipos[k].copy() for n, k in world.things.items()})  # fmt: skip
    dt = float(model.opt.timestep)
    times = start + np.arange(max(round((end - start) / dt), 2)) * dt
    base = {n: g.at(times) for n, g in recording.grippers.items()}
    speed = {n: _speeds(at, dt) for n, at in base.items()}
    for n, grip in world.grips.items():
        data.qvel[grip.dof :][:6] = speed[n][0]
    width = {n: g.width_at(times) for n, g in recording.grippers.items()}
    press = {n: _pressing(g, times, [(h.from_s, h.to_s) for h in track.holds.get(n, [])], tied) for n, g in recording.grippers.items()}  # fmt: skip
    #: What begins and ends when.
    due = sorted(((h.from_s, n, h) for n, rows in track.holds.items() for h in rows), key=lambda x: x[0])  # fmt: skip
    room = (model.geom_contype | model.geom_conaffinity) != 0
    room &= np.isin(model.body_weldid[model.geom_bodyid], (0,))
    whose = np.full(model.ngeom, -1)
    for i, n in enumerate(recording.grippers):
        whose[[g for g in range(model.ngeom) if model.body(model.geom_bodyid[g]).name.startswith(f"pi_{n}/")]] = i  # fmt: skip
    on_room = np.zeros(len(recording.grippers))
    events, open_until, kept = [], {}, max(round(EVERY / dt), 1)
    leads: dict[str, tuple[int, np.ndarray]] = {}
    rows = {"time": [], **{n: [] for n in (*world.things, *world.grips)}}
    lag = {n: [] for n in world.grips}
    held_up = dict.fromkeys(world.grips, 0.0)
    whole = True
    for i, now in enumerate(times):
        for n in world.grips:
            world.grip(n, float(width[n][i]), float(press[n][0][i]), float(press[n][1][i]))  # fmt: skip
        # A hold begins and ends at the step that is nearest: of two that follow each other the first is over when the next begins.
        for n in [n for n, until in open_until.items() if until <= now + dt / 2]:
            world.let_go(n)
            del open_until[n]
        while due and due[0][0] <= now + dt / 2:
            _, n, h = due.pop(0)
            world.let_go(n)
            # The poses of this very moment: a tie set by those of the last step would begin with a pull.
            mujoco.mj_forward(model, data)
            near = world.far(n, h.object) if h.object in world.things else None
            mine = h.role == CARRIES and near is not None and near < NEAR
            during = times[i:][times[i:] + dt / 2 < h.to_s]
            if tied and mine and len(during) and all(thing != h.object for _, thing in world.has.values()):  # fmt: skip
                world.tie(n, h.object)
                open_until[n] = h.to_s
                if h.object in ways.stretches:
                    want = rigid.inverse(recording.grippers[n].at(during)) @ ways.gone(h.object, during) @ first[h.object]  # fmt: skip
                    middle = model.body_ipos[world.things[h.object]]
                    leads[n] = i, _onto(world.held(n, h.object), want, during - now, middle)  # fmt: skip
            events.append({"gripper": n, "from_s": round(h.from_s, 2), "to_s": round(h.to_s, 2), "thing": h.object, "role": h.role, "near_mm": None if near is None else round(near * 1000, 1)})  # fmt: skip
        for n in world.has:
            if n in leads and i - leads[n][0] < len(leads[n][1]):
                world.lead(n, leads[n][1][i - leads[n][0]])
        if i % kept == 0:
            if i:
                mujoco.mj_kinematics(model, data)
            else:
                mujoco.mj_forward(model, data)
            rows["time"].append(now)
            for n, k in world.things.items():
                rows[n].append(world.pose(k))
            for n, grip in world.grips.items():
                rows[n].append(world.pose(grip.body))
                lag[n].append(float(np.linalg.norm(data.xpos[grip.body] - recording.grippers[n].at(now)[:3, 3])))  # fmt: skip
        for n in set(world.push({n: (base[n][i], speed[n][i]) for n in base})):
            held_up[n] += dt
        mujoco.mj_step(model, data)
        a, b = data.contact.geom[: data.ncon].T if data.ncon else (np.zeros(0, int),) * 2  # fmt: skip
        for x, y in ((a, b), (b, a)):
            on_room[np.unique(whose[x[room[y] & (whose[x] >= 0)]])] += dt
        if came_apart(data):
            whole = False
            break
    account = {
        "seconds": round(len(rows["time"]) * kept * dt, 2),
        "of_seconds": round(end - start, 2),
        "whole": whole,
        "hands": {n: h.of for n, h in hands.items()},
        "behind_mm": {n: round(float(np.percentile(x, 95)) * 1000, 1) for n, x in lag.items()},
        "held_up_s": {n: round(s, 2) for n, s in held_up.items()},
        "on_the_room_s": {n: round(float(s), 2) for n, s in zip(recording.grippers, on_room)},
    }  # fmt: skip
    stack = lambda names: {n: np.array(rows[n]) for n in names}  # noqa: E731
    clock = np.array(rows["time"])
    wanted = {n: ways.gone(n, clock) @ first[n] for n in ways.stretches}
    return Run(tied, clock, stack(world.things), stack(world.grips), wanted, events, account)  # fmt: skip


# ---------------------------------------------------------------------------
# What a run says


def _off(run: Run, name: str) -> tuple[np.ndarray, np.ndarray]:
    """How far a thing was from its recorded way at every moment (m, degrees)."""
    now, want = run.things[name], run.ways[name]
    far = np.linalg.norm(now[:, :3, 3] - want[:, :3, 3], axis=1)
    return far, np.degrees(rigid.angle(rigid.inverse(want) @ now))


def carried(run: Run) -> list[dict]:
    """For every hold in which a gripper carries a thing: how many of its seconds the thing really went with it, by the poses
    alone, and how many it was on its recorded way. One that came from the other gripper counts from when that let go, for two recorded
    tracks need not agree to the millimetre while both have it."""
    out = []
    for e in run.events:
        if e["role"] != CARRIES:
            continue
        row = {**e, "carried_s": 0.0, "on_its_way_s": 0.0, "of_s": round(e["to_s"] - e["from_s"], 2), "slid_mm": None, "lost_s": None}  # fmt: skip
        out.append(row)
        inside = np.flatnonzero((run.time_s >= e["from_s"] - 1e-6) & (run.time_s <= e["to_s"] + 1e-6))  # fmt: skip
        if e["thing"] in run.ways:
            far, turned = _off(run, e["thing"])
            on = (far < ON_ITS_WAY[0]) & (turned < ON_ITS_WAY[1])
            row["on_its_way_s"] = round(min(float(on[inside].sum() * EVERY), row["of_s"]), 2)  # fmt: skip
        if e["near_mm"] is None or e["near_mm"] >= NEAR * 1000 or not len(inside):
            continue
        time = run.time_s[inside]
        hand = rigid.inverse(run.grippers[e["gripper"]][inside]) @ run.things[e["thing"]][inside]  # fmt: skip
        k = min(int(np.searchsorted(time, e["from_s"] + CLOSED)), len(time) - 1)
        off = np.linalg.norm(hand[:, :3, 3] - hand[k, :3, 3], axis=1)
        turned = np.degrees(rigid.angle(rigid.inverse(hand[k]) @ hand))
        bad = np.flatnonzero((off > KEPT) | (turned > KEPT_DEG))
        after = bad[bad > k]
        last = after[0] if len(after) else len(time)
        row["carried_s"] = round(min(float(last * EVERY), row["of_s"]), 2)
        row["slid_mm"] = round(float(off[k:last].max()) * 1000, 1)
        row["lost_s"] = round(float(time[last]), 2) if len(after) else None
    return out


def places(run: Run, track: Track) -> list[dict]:
    """How far every thing was from its recorded way, over the whole run."""
    out = []
    for i, name in enumerate(track.things):
        if name not in run.ways or not len(run.time_s):
            continue
        way = run.ways[name]
        far, turned = _off(run, name)
        goes = np.linalg.norm(way[:, :3, 3] - way[0, :3, 3], axis=1).max() > MOVED[0]
        goes |= np.degrees(rigid.angle(rigid.inverse(way[0]) @ way)).max() > MOVED[1]
        on = (far < ON_ITS_WAY[0]) & (turned < ON_ITS_WAY[1])
        out.append({
            "thing": name,
            "moved": bool(goes),
            "by": "its outlines" if np.isfinite(track.agreement[i]).any() else "the grippers' ways",
            "median_mm": round(float(np.median(far)) * 1000, 1),
            "p90_mm": round(float(np.percentile(far, 90)) * 1000, 1),
            "end_mm": round(float(np.median(far[-5:])) * 1000, 1),
            "end_deg": round(float(np.median(turned[-5:])), 1),
            "on_its_way": round(float(on.mean()), 3),
        })  # fmt: skip
    return out


def report(run: Run, track: Track) -> dict:
    """What a run says, for the account."""
    rows = carried(run)
    total = lambda key: round(sum(r[key] for r in rows), 2)  # noqa: E731
    return {
        **run.account,
        "carried_s": total("carried_s"),
        "on_its_way_s": total("on_its_way_s"),
        "held_s": total("of_s"),
        "holds": rows,
        "places": places(run, track),
    }
