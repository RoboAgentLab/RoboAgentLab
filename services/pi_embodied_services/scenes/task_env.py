"""``PiTask-v0``: a gymnasium environment made of one task file (``task.py``; ``infra/gen_task``).

    --import pi_embodied_services.scenes.task_env --env PiTask-v0 --kwargs '{"task": "./out/task.json"}'

``task`` is the file and ``store`` the directory of the asset store with what it names by SHA-256, or, left out, the
directory ``files`` beside it, where the admission job puts that. Both are read in the constructor alone: a sandboxed job makes the environment first and gives up its rights then.

A reset with a seed gives the same episode every time. The seed draws the scene, when the task stands on a template,
and the joints ``start`` leaves open; the program's ``reset``, if it has one, is given numbers drawn from it. Things that
are then in each other are drawn again, :data:`TRIES` times at most, and refused after that. The scene is let settle for
:data:`SETTLE_S` seconds, and where everything is then is where the episode begins.

Who acts moves by steps, and an action of zeros holds still. Every number of an action is in [-1, 1]:

- the gripper's are x, y, z (:data:`REACH_M` metres at most), the turn about the vertical (:data:`TURN_RAD`) and the
  fingers (more than 0 opens, less closes);
- the robot's are its joints in the order of its record, each up to :data:`HINGE_RAD` or :data:`SLIDE_M`.

They move the place each joint is driven to, not the joint: one that meets something pushes. Its own weight does not
pull on either.

What is observed is ``labels``: who acts, then every thing of the scene that can move (and, of a template, every thing),
the joints of its assets, and what the goal remembers of the episode. A program's ``observe`` replaces it.

The reward is 1 on the step that does the task and 0 on any other, or what the program's ``reward`` returns. An episode
ends when the task is done, when something of ``never`` holds, when a thing leaves the world or the simulation breaks,
and after ``horizon`` steps. ``info`` has ``is_success``, ``left`` and ``broke``, and ``goal``, which of the goal's parts
hold.
"""

from __future__ import annotations

import collections
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

from pi_embodied_services.rl.bodies import whole
from pi_embodied_services.scenes import (
    asset_record,  # noqa: F401 (what drawing a scene needs is imported before a sandboxed job gives up its rights)
    goals,
    layout,  # noqa: F401
    mesh,  # noqa: F401
    picture,  # noqa: F401
    variants,
)
from pi_embodied_services.scenes import spec as base
from pi_embodied_services.scenes import task as _task
from pi_embodied_services.scenes.asset_store import AssetStore
from pi_embodied_services.scenes.audit import PENETRATION, in_each_other
from pi_embodied_services.scenes.compile import read_scene, to_mjcf, unpainted
from pi_embodied_services.scenes.functions import DRAWS, FunctionError, Functions
from pi_embodied_services.scenes.rooms import PREFIX
from pi_embodied_services.scenes.spec import SpecError

ENV_ID = "PiTask-v0"
TRIES = 20
SETTLE_S = 0.3
#: Scenes of a template kept made, so that an episode that is run again needs none.
KEPT = 16
#: What a full command moves the place a joint is driven to in one step.
REACH_M = 0.02
TURN_RAD = 0.15
FINGER_M = 0.0125
HINGE_RAD = 0.1
SLIDE_M = 0.02
#: How far that place may be ahead of the joint: what bounds the force of a push.
AHEAD = 4
#: The gripper: the most each finger opens to its side, and how far above everything it begins when nobody says.
OPEN_M = 0.05
ABOVE_M = 0.15
HAND = "pi_hand"
FINGERS = ("pi_finger_left", "pi_finger_right")
#: The joints of the gripper: the axis, the stiffness, the damping and the force of what drives it.
_DRIVES = {
    "x": ("1 0 0", 500.0, 35.0, 40.0),
    "y": ("0 1 0", 500.0, 35.0, 40.0),
    "z": ("0 0 1", 500.0, 35.0, 40.0),
    "yaw": ("0 0 1", 8.0, 0.6, 5.0),
}
#: How fast a robot's joint goes where it is driven, in rad/s, and the least inertia its motor makes of what turns.
STIFF = 20.0
LEAST_INERTIA = 1e-3
#: The part of one step's way that a joint's friction may keep it from where it is driven.
SLACK = 0.2
#: The most a drive may turn in one timestep, in radians of its own swing: above 1 the simulation breaks.
SWING = 0.4


def _gripper(root: ET.Element, world) -> None:
    """The hand, its fingers and what drives them, added to a compiled scene."""
    x, y, z = world
    spans = {"x": (-x / 2, x / 2), "y": (-y / 2, y / 2), "z": (0.0, z), "yaw": (-math.pi, math.pi)}  # fmt: skip
    text = lambda *v: " ".join(repr(float(c)) for c in v)  # noqa: E731
    of = lambda parent, tag, **a: ET.SubElement(parent, tag, {k.rstrip("_"): v for k, v in a.items()})  # noqa: E731  # fmt: skip
    drives = of(root, "actuator")

    def drive(joint: str, kp: float, kv: float, force: float, span):
        of(drives, "position", name=joint, joint=joint, kp=text(kp), kv=text(kv), ctrllimited="true", ctrlrange=text(*span),
           forcelimited="true", forcerange=text(-force, force))  # fmt: skip

    hand = of(root.find("worldbody"), "body", name=HAND, gravcomp="1")
    for name, (axis, kp, kv, force) in _DRIVES.items():
        kind = "hinge" if name == "yaw" else "slide"
        more = {"armature": "0.01"} if name == "yaw" else {}
        of(hand, "joint", name=f"{HAND}_{name}", type=kind, axis=axis, limited="true", range=text(*spans[name]), **more)  # fmt: skip
        drive(f"{HAND}_{name}", kp, kv, force, spans[name])
    of(hand, "geom", name=HAND, type="box", size="0.012 0.06 0.01", pos="0 0 0.08", mass="0.4", rgba="0.3 0.3 0.3 1")  # fmt: skip
    for name, side in zip(FINGERS, (1, -1)):
        finger = of(hand, "body", name=name, gravcomp="1")
        span = (0.0, OPEN_M)
        of(finger, "joint", name=name, type="slide", axis=f"0 {side} 0", limited="true", range=text(*span), armature="0.05")  # fmt: skip
        of(finger, "geom", name=name, type="box", size="0.01 0.005 0.04", pos=f"0 {side * 0.005} 0.025", mass="0.05",
           friction="1.5 0.02 0.0001", condim="4", rgba="0.1 0.3 0.9 1")  # fmt: skip
        drive(name, 600.0, 14.0, 20.0, span)


class _World:
    """One scene of the task, made ready: the model, and where in its state everything is."""

    def __init__(self, scene, agent: dict):
        self.scene = scene
        root, self.facts = read_scene(to_mjcf(scene))
        kind = agent.get("type") or ("robot" if self.facts["robot"] else "gripper")
        if kind == "robot" and not self.facts["robot"]:
            raise SpecError("agent.type is robot, and the scene has none")
        self.size = np.array(self.facts["world"])
        self.kind = kind
        arm = self.facts["robot"] if kind == "robot" else None
        if arm is None:
            _gripper(root, self.size)
        else:
            joints = self._arm(root, arm)
        self.model = model = mujoco.MjModel.from_xml_string(unpainted(ET.tostring(root, encoding="unicode")))  # fmt: skip
        self.data = data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        self.drives = [int(model.actuator_trnid[k, 0]) for k in range(model.nu)]
        self.act_q = model.jnt_qposadr[self.drives]
        self.act_v = model.jnt_dofadr[self.drives]
        self.low, self.high = model.actuator_ctrlrange.T.copy()
        if arm is None:
            self.step = np.array([REACH_M] * 3 + [TURN_RAD, FINGER_M, FINGER_M])
            self.ahead = np.array([AHEAD * REACH_M] * 3 + [AHEAD * TURN_RAD, OPEN_M, OPEN_M])  # fmt: skip
            self.point = model.body(HAND).id
            self.start = agent.get("pos") or self._above(scene)
        else:
            hinge = model.jnt_type[self.drives] == mujoco.mjtJoint.mjJNT_HINGE
            self.step = np.where(hinge, HINGE_RAD, SLIDE_M)
            self._stiffen(joints, self.step)
            self.ahead = AHEAD * self.step
            # The robot's point is the frame of its last link.
            links = next(a for a in self.facts["assets"] if a["name"] == arm)["links"]
            self.point = model.body(links[-1]).id
        self._name(arm)

    @staticmethod
    def _arm(root: ET.Element, arm: str) -> list[str]:
        joints = []
        for body in root.iter("body"):
            if body.attrib.get("name", "").startswith(f"{arm}/"):
                body.set("gravcomp", "1")
                joints += [(j.attrib["name"], j.attrib) for j in body.findall("joint")]
        if not joints:
            raise SpecError("the robot has no joint that moves: name a gripper as agent")  # fmt: skip
        drives = ET.SubElement(root, "actuator")
        for name, of in joints:
            limited = of["limited"] == "true"
            span = {"ctrllimited": "true", "ctrlrange": of["range"]} if limited else {"ctrllimited": "false"}  # fmt: skip
            ET.SubElement(drives, "position", {"name": name, "joint": name, "kp": "1", **span})  # fmt: skip
        return [name for name, _ in joints]

    def _stiffen(self, joints: list[str], step: np.ndarray) -> None:
        """Each joint is driven as stiffly as what hangs on it is heavy, and damped not to swing past. One that is light
        for its own friction and damping, as a wrist's, is driven as stiffly as it takes to overcome them."""
        model, dt = self.model, self.model.opt.timestep
        full = np.zeros((model.nv, model.nv))
        mujoco.mj_fullM(model, full, self.data.qM)
        for k, name in enumerate(joints):
            v = model.joint(name).dofadr[0]
            inertia = max(float(full[v, v]), LEAST_INERTIA)
            model.dof_armature[v] += inertia - full[v, v]
            drag, rubs = float(model.dof_damping[v]), float(model.dof_frictionloss[v])
            kp = max(inertia * STIFF**2, drag * STIFF, rubs / (SLACK * step[k]))
            # The simulation takes the joint's own damping in one implicit step, so it counts as inertia.
            kp = min(kp, (SWING / dt) ** 2 * (inertia + dt * drag))
            model.actuator_gainprm[k, 0] = kp
            model.actuator_biasprm[k, 1:3] = -kp, -max(0.0, 2 * math.sqrt(kp * inertia) - drag)  # fmt: skip
        mujoco.mj_setConst(model, self.data)
        mujoco.mj_forward(model, self.data)

    def _above(self, scene) -> list[float]:
        boxes = [b for b in map(base.boxes_of, [*scene.bodies, *scene.assets]) for b in b]  # fmt: skip
        top = max((high[2] for _, _, high in boxes), default=0.0)
        return [0.0, 0.0, min(top + ABOVE_M, float(self.size[2]) - 0.1)]

    def _name(self, arm: str | None) -> None:
        """Which thing, and which link of it, each body of the model is; the things and joints a goal can name."""
        model = self.model
        self.owner: list[tuple[str, str | None] | None] = [None] * model.nbody
        self.owner[0] = ("world", None)
        for room in self.facts.get("rooms", ()):
            self.owner[model.body(PREFIX + room).id] = ("world", None)
        self.roots, self.links, self.joints = {}, {}, {}
        things = {}
        for body in self.facts["bodies"]:
            i = model.body(body["name"]).id
            self.owner[i], self.roots[body["name"]] = (body["name"], None), i
            things[body["name"]] = {"free": body["free"], "links": {}}
        for asset in self.facts["assets"]:
            name = asset["name"]
            for link in asset["links"]:
                self.owner[model.body(link).id] = (goals.AGENT if name == arm else name, link.partition("/")[2])  # fmt: skip
            if name == arm:
                continue
            i = self.roots[name] = model.body(asset["root"]).id
            free = bool(model.body_dofnum[i] == 6)
            self.links[name] = {n.partition("/")[2]: model.body(n).id for n in asset["links"]}  # fmt: skip
            still = model.body_weldid[i]
            things[name] = {"free": free, "links": {n: free or bool(model.body_weldid[b] != still) for n, b in self.links[name].items()}}  # fmt: skip
            for joint in asset["joints"]:
                self.joints[joint] = model.joint(joint).id
        if arm is None:
            for i in range(model.nbody):
                if self.owner[i] is None:
                    self.owner[i] = (goals.AGENT, model.body(i).name)
        spans = {n: [float(v) for v in model.jnt_range[j]] if model.jnt_limited[j] else None for n, j in self.joints.items()}  # fmt: skip
        self.has = {"things": things, "joints": {n: {"range": r} for n, r in spans.items()}}  # fmt: skip
        pull = float(np.linalg.norm(model.opt.gravity))
        self.weight = {n: max(float(model.body_subtreemass[i]) * pull, 1e-9) for n, i in self.roots.items()}  # fmt: skip
        solid = (model.geom_contype | model.geom_conaffinity) != 0
        ends = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
        # The corners of each shape's own box, in the frame of its body.
        self.corners: dict[int, np.ndarray] = {}
        for g in np.flatnonzero(solid):
            turn = np.zeros(9)
            mujoco.mju_quat2Mat(turn, model.geom_quat[g])
            own = model.geom_aabb[g, :3] + ends * model.geom_aabb[g, 3:]
            i = int(model.geom_bodyid[g])
            at = model.geom_pos[g] + own @ turn.reshape(3, 3).T
            self.corners[i] = np.vstack([self.corners[i], at]) if i in self.corners else at  # fmt: skip

    def boxes(self) -> dict[int, list]:
        """The box around each thing, in its root's frame and with its joints where they are, and around each link."""
        out = {}
        for name, i in self.roots.items():
            links = self.links.get(name, {None: i})
            found = []
            for b in links.values():
                if b not in self.corners:
                    continue
                at = self.corners[b]
                if name in self.links:
                    out[(name, b)] = [at.min(axis=0).tolist(), at.max(axis=0).tolist()]
                far = self.data.xpos[b] + at @ self.data.xmat[b].reshape(3, 3).T
                found.append((far - self.data.xpos[i]) @ self.data.xmat[i].reshape(3, 3))  # fmt: skip
            at = np.vstack(found) if found else np.zeros((1, 3))
            out[name] = [at.min(axis=0).tolist(), at.max(axis=0).tolist()]
        return out


class TaskEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, task: str, store: str | None = None):
        path = Path(task)
        with open(path, "rb") as f:
            raw = f.read(_task.TASK_BYTES + 1)
        root = path.parent / _task.FILES if store is None else Path(store)
        if store is not None and not root.is_dir():
            raise ValueError(f"{ENV_ID}: store {store} is not a directory")
        kept = _task.Loaded.of(AssetStore(root), raw)
        self.store = kept
        self.task = _task.load(raw, kept)
        self._worlds: collections.OrderedDict[int, _World] = collections.OrderedDict()
        self._functions = None
        self.labels: list[str] | None = None
        self._one = None if self.task.template else self._made(0)
        self._use(self._world(0))
        if self.task.functions:
            self._functions = Functions(self.task.spec["program"], self.task.functions)
        try:
            # Once here: what is wrong with the task is said before anybody runs it, and every module is loaded.
            obs, _ = self.reset(seed=0)
        except BaseException:
            self.close()
            raise
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, obs.shape, np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (len(self.actions),), np.float32)

    # -- the scene -----------------------------------------------------------

    def _made(self, seed: int) -> _World:
        if self.task.template:
            _, scene, _ = variants.draw(self.task.scene, seed, 0, self.store)
        else:
            scene = base.validate(self.task.scene, self.store)
        return _World(scene, self.task.spec.get("agent", {}))

    def _world(self, seed: int) -> _World:
        if self._one is not None:
            return self._one
        if seed not in self._worlds:
            self._worlds[seed] = self._made(seed)
            while len(self._worlds) > KEPT:
                self._worlds.popitem(last=False)
        self._worlds.move_to_end(seed)
        return self._worlds[seed]

    def _use(self, world: _World) -> None:
        """Act in this scene from here on. What a goal may name, and what is observed, is the same in every one."""
        self.world, self.model, self.data = world, world.model, world.data
        spec = self.task.spec
        self.goal = goals.read(spec["goal"], world.has, _task.STEP_S) if "goal" in spec else None  # fmt: skip
        self.never = [goals.read(g, world.has, _task.STEP_S, f"never[{i}]") for i, g in enumerate(spec.get("never", []))]  # fmt: skip
        self._starts = {}
        for name, value in spec.get("start", {}).items():
            if name not in world.joints:
                raise SpecError(f"start names {name[:80]!r}, which is no joint of the scene's assets")  # fmt: skip
            span = world.has["joints"][name]["range"] or [-100.0, 100.0]
            low, high = value if isinstance(value, list) and len(value) == 2 else (value, value)  # fmt: skip
            low, high = (base._number(v, f"start.{name}", *span) for v in (low, high))
            if low > high:
                raise SpecError(f"start.{name}: its low end is over its high end")
            self._starts[name] = low, high
        if world.kind == "gripper":
            self.actions = ["x", "y", "z", "yaw", "open"]
            who = ["agent.x", "agent.y", "agent.z", "agent.yaw_sin", "agent.yaw_cos", "agent.open",
                   "agent.vx", "agent.vy", "agent.vz"]  # fmt: skip
        else:
            self.actions = [self.model.joint(j).name for j in world.drives]
            who = [f"{n}{what}" for what in ("", ".speed") for n in self.actions]
            who += ["agent.x", "agent.y", "agent.z"]
        self._seen = [n for n, t in world.has["things"].items() if t["free"] or self.task.template]  # fmt: skip
        pose = ("x", "y", "z", "qw", "qx", "qy", "qz")
        labels = who + [f"{n}.{c}" for n in self._seen for c in pose + (("vx", "vy", "vz") if world.has["things"][n]["free"] else ())]  # fmt: skip
        labels += [f"{n}{what}" for n in world.joints for what in ("", ".speed")]
        labels += [f"goal.{k}" for k in range(len(self.goal.memory()) if self.goal else 0)]  # fmt: skip
        if self.labels is not None and self.labels != labels:
            raise SpecError("the template's scenes do not all have the same things and joints")  # fmt: skip
        self.labels = labels

    # -- an episode ----------------------------------------------------------

    def _go(self, function) -> bool:
        """Whether MuJoCo did it and the state is still one."""
        if not whole(function, self.model, self.data):
            return False
        warned = mujoco.mjtWarning
        return bool(
            np.all(np.isfinite(self.data.qpos))
            and np.all(np.isfinite(self.data.qvel))
            and not any(self.data.warning[w].number for w in (warned.mjWARN_BADQPOS, warned.mjWARN_BADQVEL, warned.mjWARN_BADQACC))
        )  # fmt: skip

    def _placed(self, rng) -> str | None:
        """Put everything where an episode has it before it settles; what is wrong with that, or None."""
        world, model, data = self.world, self.model, self.data
        mujoco.mj_resetData(model, data)
        for name, (low, high) in self._starts.items():
            data.qpos[model.jnt_qposadr[world.joints[name]]] = low + (high - low) * rng.random()  # fmt: skip
        if world.kind == "gripper":
            data.qpos[world.act_q] = [*world.start, 0.0, OPEN_M, OPEN_M]
        if "reset" in self.task.functions:
            mujoco.mj_forward(model, data)
            self._begin()
            put = self._functions.ask(("reset",), self._state(), draws=rng.random(DRAWS).tolist())["reset"]  # fmt: skip
            for name, pose in put["things"].items():
                if not world.has["things"].get(name, {}).get("free"):
                    raise FunctionError(f"`reset` puts {name[:80]!r}, which is no thing of the scene that can move")  # fmt: skip
                at = model.jnt_qposadr[model.body_jntadr[world.roots[name]]]
                data.qpos[at : at + 7] = [*pose["pos"], *pose["quat"]]
            for name, q in put["joints"].items():
                if name not in world.joints:
                    raise FunctionError(f"`reset` puts {name[:80]!r}, which is no joint of the scene's assets")  # fmt: skip
                span = world.has["joints"][name]["range"]
                if span and not span[0] <= q <= span[1]:
                    raise FunctionError(f"`reset` puts {name} at {q:.3g}, outside its range")  # fmt: skip
                data.qpos[model.jnt_qposadr[world.joints[name]]] = q
        data.ctrl[:] = np.clip(data.qpos[world.act_q], world.low, world.high) if world.kind == "gripper" else data.qpos[world.act_q]  # fmt: skip
        if not self._go(mujoco.mj_forward):
            return "the simulation breaks"
        deep = in_each_other(model, data, self.world.facts.get("apart", []))
        if deep and deep[0][0] > PENETRATION:
            depth, a, b = deep[0]
            return f"{a} and {b} are {depth:.3g} m in each other"
        for _ in range(round(SETTLE_S / model.opt.timestep)):
            if not self._go(mujoco.mj_step):
                return "the simulation breaks"
        gone = self._gone()
        return f"{gone} is outside the world" if gone else None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        why = ""
        for _ in range(TRIES):
            if self.task.template:
                self._use(self._world(int(self.np_random.integers(2**31))))
            why = self._placed(self.np_random)
            if why is None:
                break
        else:
            raise SpecError(f"the episode of seed {seed} cannot begin: {why}")
        # The clock starts here; what the settling left in the solver stays.
        self.data.time, self.steps = 0.0, 0
        self._target = self.data.ctrl.copy()
        self._begin()
        state = self._state()
        info, _ = self._judge(state)
        return self._observed(state), info

    def _begin(self) -> None:
        world = self.world
        self._boxes = world.boxes()
        self._from = {n: {"pos": self.data.xpos[i].tolist(), "quat": self.data.xquat[i].tolist()} for n, i in world.roots.items()}  # fmt: skip
        for goal in (self.goal, *self.never):
            if goal is not None:
                goal.begin()

    def _gone(self) -> str | None:
        """A thing whose middle is outside the world, or None."""
        x, y, z = self.world.size
        for name, i in self.world.roots.items():
            if self.world.has["things"][name]["free"]:
                at = self.data.xipos[i]
                if abs(at[0]) > x / 2 or abs(at[1]) > y / 2 or not -0.05 < at[2] < z:
                    return name
        return None

    def _state(self) -> dict:
        """What a goal and the program are asked about: plain numbers, by name."""
        world, model, data = self.world, self.model, self.data
        pose = lambda i: {"pos": data.xpos[i].tolist(), "quat": data.xquat[i].tolist()}  # noqa: E731  # fmt: skip
        things = {}
        for name, i in world.roots.items():
            speed = np.zeros(6)
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, i, speed, 0)
            things[name] = {
                **pose(i),
                "vel": speed[3:].tolist(),
                "spin": speed[:3].tolist(),
                "box": self._boxes[name],
                "weight": world.weight[name],
                "start": self._from[name],
            }
            if name in world.links:
                things[name]["links"] = {n: {**pose(b), "box": self._boxes.get((name, b), [[0.0] * 3] * 2)} for n, b in world.links[name].items()}  # fmt: skip
        touch: dict[tuple, float] = {}
        force = np.zeros(6)
        for k in range(data.ncon):
            c = data.contact[k]
            if c.dist > 0:
                continue
            one, two = (world.owner[model.geom_bodyid[g]] for g in (c.geom1, c.geom2))
            if one[0] == two[0]:
                continue
            mujoco.mj_contactForce(model, data, k, force)
            # The contact's axes are its frame's rows, and the force is on the second of the two.
            up = float(c.frame.reshape(3, 3)[:, 2] @ force[:3])
            key = (*two, *one)
            if (*one, *two) in touch:
                key, up = (*one, *two), -up
            touch[key] = touch.get(key, 0.0) + up
        agent = {**pose(world.point), "joints": data.qpos[world.act_q].tolist()}
        if world.kind == "gripper":
            agent["open"] = float(data.qpos[world.act_q[4]] + data.qpos[world.act_q[5]])
        return {
            "step": getattr(self, "steps", 0),
            "time": float(data.time),
            "agent": agent,
            "things": things,
            "joints": {n: {"pos": float(data.qpos[model.jnt_qposadr[j]]), "speed": float(data.qvel[model.jnt_dofadr[j]])} for n, j in world.joints.items()},
            "touch": [[*key, up] for key, up in touch.items()],
        }  # fmt: skip

    def _judge(self, state: dict, action=None) -> tuple[dict, float]:
        """What the state is worth: the step's info, and its reward (0 of a state no action led to). The goal and every
        part of ``never`` are asked once a step, whatever the others say: they count."""
        broken = [g.holds(state) for g in self.never]
        done = self.goal.holds(state) if self.goal else True
        left = self._gone() is not None
        asked = tuple(n for n in ("reward", "success") if n in self.task.functions and (n != "reward" or action is not None))  # fmt: skip
        got = self._functions.ask(asked, state, action) if asked else {}
        success = done and got.get("success", True) and not any(broken) and not left
        info = {"is_success": success, "left": left, "broke": any(broken)}
        if self.goal:
            info["goal"] = np.array([bool(f and f[0]) for f in self.goal.found], np.float64)  # fmt: skip
        return info, got.get("reward", 1.0 if success and action is not None else 0.0)

    def _observed(self, state: dict) -> np.ndarray:
        if "observe" in self.task.functions:
            obs = self._functions.ask(("observe",), state)["observe"]
            space = getattr(self, "observation_space", None)
            if space is not None and len(obs) != space.shape[0]:
                raise FunctionError(f"`observe` returned {len(obs)} numbers, and {space.shape[0]} before")  # fmt: skip
            return np.array(obs, np.float32)
        q, v = self.data.qpos[self.world.act_q], self.data.qvel[self.world.act_v]
        if self.world.kind == "gripper":
            obs = [*q[:3], math.sin(q[3]), math.cos(q[3]), q[4] + q[5], *v[:3]]
        else:
            obs = [*q, *v, *state["agent"]["pos"]]
        for name in self._seen:
            t = state["things"][name]
            obs += [*t["pos"], *t["quat"], *(t["vel"] if self.world.has["things"][name]["free"] else ())]  # fmt: skip
        for joint in state["joints"].values():
            obs += [joint["pos"], joint["speed"]]
        if self.goal:
            obs += self.goal.memory()
        return np.array(obs, np.float32)

    def said(self) -> list[str]:
        """How every part of the goal was found in the last state, in words."""
        if self.goal is None:
            return []
        return [f"{want}: {'not asked yet' if got is None else ('yes, ' if got[0] else 'no, ') + got[1]}" for want, got in zip(self.goal.said, self.goal.found)]  # fmt: skip

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64).reshape(len(self.actions)), -1, 1)  # fmt: skip
        world, data = self.world, self.data
        given = [*action, action[-1]] if world.kind == "gripper" else action
        at = data.qpos[world.act_q]
        target = np.clip(self._target + np.asarray(given) * world.step, at - world.ahead, at + world.ahead)  # fmt: skip
        limited = self.model.actuator_ctrllimited.astype(bool)
        self._target = np.where(limited, np.clip(target, world.low, world.high), target)
        data.ctrl[:] = self._target
        self.steps += 1
        for _ in range(_task.FRAME_SKIP):
            if not self._go(mujoco.mj_step):
                # Nothing of a broken state is a number to observe or to score.
                obs = np.zeros(self.observation_space.shape, np.float32)
                return obs, 0.0, True, False, {"is_success": False, "left": True, "broke": False}  # fmt: skip
        state = self._state()
        info, reward = self._judge(state, action.tolist())
        over = info["is_success"] or info["left"] or info["broke"]
        late = not over and self.steps >= self.task.spec["horizon"]
        return self._observed(state), float(reward), over, late, info

    def close(self) -> None:
        if self._functions is not None:
            self._functions.close()


if ENV_ID not in gym.registry:
    gym.register(id=ENV_ID, entry_point=TaskEnv)
