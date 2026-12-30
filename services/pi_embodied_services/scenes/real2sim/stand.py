"""Things brought to rest where they were seen (``infra/real2sim``).

A fit is good to a millimetre or two, and a simulator lets nothing be in anything else: what overlaps at the start is thrown
apart. So first what is in the board or the walls is lifted off them. Then everything is held softly at its place while the contacts part
what still overlaps, the hold is let go slowly as the weight comes on, and in the end each thing has to stay by itself. One that
does keeps the pose it came to; one that falls over or slides off is put back where it was seen, and the account says so. (Rest and
overlaps before the first step: RoboSkills, SceneRig, LiteReality-Agent, SimFoundry.)

Needs MuJoCo.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from pi_embodied_services.scenes import compile as compiler
from pi_embodied_services.scenes import export
from pi_embodied_services.scenes.audit import in_each_other
from pi_embodied_services.scenes.real2sim import rigid
from pi_embodied_services.scenes.spec import Scene, SpecError

#: Rounds of lifting, how deep a thing may stay in what carries it, and how far one round and all of them may lift it (m).
ROUNDS, LEFT_IN, A_ROUND, ALL_ROUNDS = 40, 0.0008, 0.004, 0.030
#: Seconds everything is held, is let go in, and stands by itself.
HELD_S, LET_GO_S, FREE_S = 0.5, 0.8, 1.0
#: How strongly a thing is held (rad/s), and one that a gripper has at first; the share of its weight it has while held;
#: and what of its speed it keeps in each step.
HOLD, IN_HAND, LIGHT, SLOWED = 25.0, 60.0, 0.2, 0.95
#: A thing stands when it moves less than this once it is free, and ends no farther than that from where it was seen: metres
#: and degrees.
STILL, NEAR = (0.005, 4.0), (0.040, 25.0)
#: Things put back must not be in each other by more than this (m).
OVERLAP = 0.0005


@dataclass(frozen=True)
class Standing:
    #: Where each thing is in the scene, by its name.
    poses: dict[str, np.ndarray]
    account: dict[str, dict]
    #: The deepest any two shapes are in each other, before and after (m).
    deepest: tuple[float, float]


class _Bench:
    """A compiled scene and the things in it that are free."""

    def __init__(self, scene: Scene, names: list[str]):
        import mujoco

        self.mujoco, xml = mujoco, compiler.to_mjcf(scene)
        _, facts = compiler.read_scene(xml)
        self.apart = facts.get("apart", [])
        self.model = mujoco.MjModel.from_xml_string(compiler.unpainted(xml))
        self.data = mujoco.MjData(self.model)
        root = compiler.SEPARATOR + compiler.ASSET_ROOT
        self.at = {n: int(self.model.joint(n + root).qposadr[0]) for n in names}
        self.body = {n: int(self.model.joint(n + root).bodyid[0]) for n in names}
        self.gravity = self.model.opt.gravity.copy()
        self.go(mujoco.mj_forward)

    def go(self, function) -> None:
        from pi_embodied_services.rl.bodies import whole

        if not whole(function, self.model, self.data):
            raise SpecError(f"its {self.model.ngeom - 1} shapes have more contacts than there is memory for")  # fmt: skip

    def pose(self, name: str) -> np.ndarray:
        """The scene from a thing's frame."""
        turn = np.zeros(9)
        q = self.data.qpos[self.at[name] :][:7]
        self.mujoco.mju_quat2Mat(turn, q[3:])
        return rigid.motion(turn.reshape(3, 3), q[:3])

    def put(self, name: str, pose: np.ndarray) -> None:
        q = self.data.qpos[self.at[name] :][:7]
        q[:3], q[3:] = pose[:3, 3], export.quaternion(pose[:3, :3])

    def lift(self) -> dict[str, float]:
        """Lifts what is in the board, a shelf or a slope off it."""
        whose = {b: n for n, b in self.body.items()}
        lifted = dict.fromkeys(self.body, 0.0)
        for _ in range(ROUNDS):
            up: dict[str, float] = {}
            for c in self.data.contact[: self.data.ncon]:
                deep = -c.dist - LEFT_IN
                a, b = (whose.get(int(self.model.geom_bodyid[g])) for g in c.geom)
                if deep <= 0 or (a is None) == (b is None):
                    continue
                # The normal points from the first shape to the second.
                if (c.frame[2] if a is None else -c.frame[2]) > 0.5:
                    up[a or b] = max(up.get(a or b, 0.0), min(deep, A_ROUND))
            up = {n: u for n, u in up.items() if lifted[n] < ALL_ROUNDS}
            if not up:
                break
            for n, u in up.items():
                self.data.qpos[self.at[n] + 2] += u
                lifted[n] += u
            self.go(self.mujoco.mj_forward)
        return lifted

    def run(self, seconds: float, home: dict, held: set[str], hold: Callable[[float], float], weight: Callable[[float], float]) -> None:  # fmt: skip
        """Steps the scene with everything drawn to its ``home``; ``hold`` and ``weight`` go by the share of the time that is
        over. What is in ``held`` stays there."""
        model, data, speed = self.model, self.data, np.zeros(6)
        steps = round(seconds / model.opt.timestep)
        for i in range(steps):
            on = hold(i / steps)
            model.opt.gravity[:] = self.gravity * weight(i / steps)
            for name, k in self.body.items():
                w = IN_HAND if name in held else HOLD * on
                at, turn = home[name]
                mass, axes = float(model.body_mass[k]), data.ximat[k].reshape(3, 3)
                off = turn @ data.xmat[k].reshape(3, 3).T
                by = 0.5 * np.array([off[2, 1] - off[1, 2], off[0, 2] - off[2, 0], off[1, 0] - off[0, 1]])  # fmt: skip
                self.mujoco.mj_objectVelocity(model, data, self.mujoco.mjtObj.mjOBJ_BODY, k, speed, 0)  # fmt: skip
                force = mass * (w**2 * (at - data.xipos[k]) - 2 * w * speed[3:])
                if name in held:
                    force -= mass * model.opt.gravity
                data.xfrc_applied[k, :3] = force
                data.xfrc_applied[k, 3:] = (axes * model.body_inertia[k]) @ axes.T @ (w**2 * by - 2 * w * speed[:3])  # fmt: skip
            self.go(self.mujoco.mj_step)
            if on > 0:
                data.qvel[:] *= SLOWED
        if came_apart(data):
            raise SpecError("the things were thrown about while they were set down: the simulation came apart")  # fmt: skip

    def deepest(self) -> tuple[float, set[str]]:
        """How deep two shapes are in each other at most, and the things that are in something by over OVERLAP."""
        pairs = in_each_other(self.model, self.data, self.apart)
        own = lambda geom: geom.split(compiler.SEPARATOR)[0]  # noqa: E731
        return (pairs[0][0] if pairs else 0.0), {own(g) for d, *two in pairs if d > OVERLAP for g in two}  # fmt: skip


def came_apart(data) -> bool:
    """Whether a simulation's state stopped being numbers. MuJoCo then starts over from the beginning, and only its warnings
    say so."""
    from mujoco import mjtWarning as warned

    bad = (warned.mjWARN_BADQPOS, warned.mjWARN_BADQVEL, warned.mjWARN_BADQACC)
    return not np.isfinite(data.qpos).all() or any(data.warning[w].number for w in bad)  # fmt: skip


def _apart(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Metres and degrees from one pose to another."""
    return float(np.linalg.norm(a[:3, 3] - b[:3, 3])), math.degrees(float(rigid.angle(rigid.inverse(a) @ b)))  # fmt: skip


def settled(scene: Scene, held: set[str] = frozenset()) -> Standing:
    """The things of a scene at rest. ``held`` are those that a gripper has at first, which stay where they are."""
    names = [a["name"] for a in scene.assets if a["spec"]["mount"] == "standing"]
    bench = _Bench(scene, names)
    data = bench.data
    seen = {n: bench.pose(n) for n in names}
    before, _ = bench.deepest()
    lifted = bench.lift()
    start = {n: bench.pose(n) for n in names}
    home = {n: (data.xipos[k].copy(), data.xmat[k].reshape(3, 3).copy()) for n, k in bench.body.items()}  # fmt: skip
    data.qvel[:] = 0
    bench.run(HELD_S, home, held, lambda t: 1.0, lambda t: LIGHT)
    bench.run(LET_GO_S, home, held, lambda t: (1 - t) ** 2, lambda t: LIGHT + (1 - LIGHT) * t)  # fmt: skip
    let_go = {n: bench.pose(n) for n in names}
    bench.run(FREE_S, home, held, lambda t: 0.0, lambda t: 1.0)
    end = {n: bench.pose(n) for n in names}

    account, poses = {}, {}
    for n in names:
        (moved, turned), (far, over) = _apart(let_go[n], end[n]), _apart(seen[n], end[n])  # fmt: skip
        stands = moved < STILL[0] and turned < STILL[1] and far < NEAR[0] and over < NEAR[1]  # fmt: skip
        poses[n] = seen[n] if n in held else end[n] if stands else start[n]
        account[n] = {
            "stands": None if n in held else stands,
            "lifted_mm": round(lifted[n] * 1000, 1),
            "settled_by_mm": round(far * 1000, 1),
            "settled_by_deg": round(over, 1),
            "still_moving_mm": round(moved * 1000, 1),
        }
    bench.model.opt.gravity[:] = bench.gravity
    # One that was put back can be in what has come to rest beside it: then it lies where it fell.
    for _ in range(len(names) + 1):
        for n in names:
            bench.put(n, poses[n])
        bench.go(bench.mujoco.mj_forward)
        after, into = bench.deepest()
        back = [n for n in names if n in into and n not in held and poses[n] is not end[n]]  # fmt: skip
        if not back:
            break
        for n in back:
            poses[n] = end[n]
            account[n]["left_where_it_fell"] = True
    return Standing(poses, account, (before, after))
