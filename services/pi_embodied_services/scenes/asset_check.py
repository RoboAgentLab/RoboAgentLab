"""The checks of an articulated asset in MuJoCo (``infra/gen_asset``): does it stand, and do its joints work.

:func:`check` compiles a validated asset, loads it and runs every test of :data:`TESTS`, none of them
stopped by another's failure. A test is ``passed``, ``failed`` (with its one named reason and the
readings behind it), ``not_applicable`` (no prior to hold the asset to, no ground under a mounted
one) or ``not_run`` (the model did not load, its simulation did not stay finite, or a sweep was over
before it could tell). The verdict:

- ``verified``: every test that applies passed;
- ``partial``: the asset is sound at rest (every test of the part ``rest`` that applies passed), but
  its motion or its prior failed: a fixture and no working mechanism;
- ``failed``: a test of the part ``rest`` failed or was not run.

The order of work and the kinds of test follow SimSure (static and dynamic behaviour tests, each
failure a named reason, three verdicts), and the collision sweep over a joint's range Artisan's.
Both are written here from their descriptions, and the thresholds below are this module's own: they
are nobody's published numbers.

Two models are simulated. The asset by itself, as it stands or is mounted, with nothing acting on
it (``settle``); and the asset held where it stands, for what is asked of its joints: a pose-by-pose
sweep of each joint through its range with the others at rest, and a push on each joint towards each
of its ends. The push is a hand's: a force at the farthest point the joint moves, just over the
moved part's weight and never more than :data:`PUSH_MAX`, let up when the joint moves as fast as it
is meant to and kept up at the end of the range. It lasts :data:`PUSH_S`, and for a joint that is not
at its end by then up to :data:`PUSH_LONGEST_S`, or until nothing moves any more under all the hand gives:
one that is short of its end even so ``falls_short``. The sentence says how far it got and what acted against
the push there, read from the forces on the joint, the greatest first and each with its share of the push: the
weight it moves, its damping, its friction loss, what it takes to speed the part up, and the contacts by their
two geoms; and what acted with the push. It does not say which of them to change. MuJoCo's friction is soft and
lets what it holds creep on, to the end of a short range in the time a push lasts. Here it does not: a joint that
its dry friction can hold is put back where it was (:meth:`_Held.stick`), and shapes that rub are held by the
``noslip`` solver, up to half of the friction they have. Pulled harder they slide as they do in a scene.

Overlap is measured from the geoms' shapes and poses (``overlap.py``), every pair of geoms of
different links and every geom against the ground, and never by MuJoCo's collider, which misses some
deep overlaps. The sweep of a joint looks at the pairs that joint moves against each other: between
two poses it relies on a bound of how much deeper a pair can get on the way, and looks at more poses
until no overlap of more than :data:`SWEEP_OVERLAP` and :data:`SWEEP_SLACK` together can be left
between two of them. That is less than the thinnest geoms there are overlap by when one goes through the
other. When it takes more than :data:`SWEEP_WORK`, the sweep is not called clear: it is ``too_close_to_tell``.

An asset of the second format (``asset_record.py``) is asked the same. Its visuals are nothing, links it names in
``contact_free`` are never held against each other, links a fixed joint holds are one thing with what they are held to,
a hinge without an end is swept through a whole turn and not pushed, and a test of joints does not apply to an
object without any. No motor holds a joint here: a robot's arm falls, and ``opens_by_itself``.
"""

from __future__ import annotations

import collections
import dataclasses
import itertools
import math

from pi_embodied_services.scenes import asset_spec, overlap
from pi_embodied_services.scenes.asset_spec import Asset
from pi_embodied_services.scenes.compile import asset_mjcf, unpainted
from pi_embodied_services.scenes.spec import SpecError

#: The version of the checks: it changes with a test or a threshold, so two reports say if they compare.
CHECKS = 2

#: A link's least mass (kg), and the least and the most its mass may be for the volume of its geoms (kg/m^3):
#: lighter than foam or heavier than gold is a slip of the writer's. (Geoms that overlap count twice.)
LINK_MASS = 1e-3
LINK_DENSITY = (5.0, 25000.0)
#: The least principal inertia of a link (kg m^2): below it a contact's force turns it too fast for the timestep.
LINK_INERTIA = 1e-9
#: Metres two links may overlap at rest, and at any pose of a sweep. The second must be under a geom's least
#: dimension (``spec.DIMENSION``): two of the thinnest panels are no deeper than that when one passes through the other.
OVERLAP = 1e-3
SWEEP_OVERLAP = 1e-3
#: Metres the parts a joint moves may be from everything else of the asset at rest. A joint holds a part wherever it is
#: written, so a door over a cabinet's roof stands and swings as well as one in its front.
APART = 0.02
#: The equal poses a sweep starts from; how far over ``SWEEP_OVERLAP`` an overlap between two poses may be and
#: go unseen; and what a joint's sweep may take before it is given up, in directions measured (``overlap.sweep``):
#: some seconds.
SWEEP_POSES = 33
SWEEP_SLACK = 5e-5
SWEEP_WORK = 100_000_000
#: The shortest range that is a joint's, and how far one may drift with nothing pushing it: radians, metres.
RANGE = {"hinge": 0.05, "slide": 0.005}
DRIFT = {"hinge": 0.05, "slide": 0.005}
#: Seconds the asset is left alone, the last seconds of them in which it must be still, and how still
#: (the fastest coordinate, m/s or rad/s).
SETTLE_S = 2.0
TAIL_S = 0.25
STILL = 0.05
#: How far a standing asset may lean (radians) and wander over the ground (metres) while left alone.
LEAN = 0.1
WANDER = 0.01
#: The push: newtons a hand gives anyhow, how many times the moved part's weight it gives on top, the most
#: it gives, the seconds it means to take from one end of the range to the other, those in which it goes from
#: nothing to all it gives on a joint that does not move, and those it pushes at least and at most. A joint that
#: gets to its end after the least is pushed on for another ``PUSH_HOLD_S`` to see it stop there; and a push is over
#: earlier when nothing moves any more under all the hand gives (``REST``).
PUSH = 2.0
PUSH_WEIGHT = 1.5
PUSH_MAX = 60.0
PUSH_TRAVEL_S = 1.0
PUSH_RISE_S = 0.2
PUSH_S = 3.0
PUSH_LONGEST_S = 10.0
PUSH_HOLD_S = 0.5
#: The share of the range a pushed joint may stop short of its end by, and how far it may go past it: MuJoCo's
#: limits are soft, and give the more the lighter the part is for the push.
SHORT = 0.05
PAST = {"hinge": 0.1, "slide": 0.01}
#: The corners a cylinder's rim is taken to have when it is asked how far the part reaches.
RIM = 64
#: Iterations of MuJoCo's ``noslip`` solver for the held asset. Without it a drawer that is stuck on its shell's floor
#: creeps on under a push by a millimetre a second. (Its elliptic cones would hold a part no worse, but they press shapes
#: that are a little in each other at rest together with another force than its default ones, which a scene has: with a
#: twentieth of it for a friction of 0.3.)
NOSLIP = 20
#: The speed (rad/s or m/s) no joint of the asset may have for nothing to move any more: at this one it would get on by
#: a tenth of a millimetre at most until the longest push is over.
REST = 1e-5
#: How many findings a test's sentence lists, and how many forces each way in a push; the least share of the push one of
#: those is named for, unless it is the greatest; and the last seconds of the push they are the means of.
LISTED = 3
NAMED = 0.05
AGAINST_S = 0.5
#: What a sentence about an overlap ends with: the one way out that the spec's shapes leave.
NO_HOLES = (
    " (every shape is solid and has no hole: a shaft in a wheel or a pin in a hub overlaps it. Leave a gap: "
    "build the outer part from several pieces around the inner one, or set the parts side by side)"
)

#: Every test in the order it is reported: its part, and the reason a failure is given.
TESTS = {
    "loads": ("rest", "does_not_load"),
    "link_mass": ("rest", "implausible_mass"),
    "link_inertia": ("rest", "implausible_inertia"),
    "no_overlap_at_rest": ("rest", "interpenetrates"),
    "state_finite": ("rest", "not_finite"),
    "settles": ("rest", "does_not_settle"),
    "stays_upright": ("rest", "topples"),
    "stays_put": ("rest", "slides_away"),
    "joints_stay_at_rest": ("rest", "opens_by_itself"),
    "mass_as_expected": ("prior", "mass_outside_prior"),
    "size_as_expected": ("prior", "size_outside_prior"),
    "parts_are_together": ("motion", "floats_free"),
    "joint_ranges": ("motion", "range_too_small"),
    "joints_move": ("motion", "falls_short"),
    "joints_stop_at_limits": ("motion", "passes_limit"),
    "sweep_is_clear": ("motion", "collides_on_sweep"),
    "sweep_is_resolved": ("motion", "too_close_to_tell"),
}
THRESHOLDS = {
    "link_mass_kg": LINK_MASS,
    "link_density_kg_m3": list(LINK_DENSITY),
    "link_inertia_kg_m2": LINK_INERTIA,
    "overlap_m": OVERLAP,
    "apart_m": APART,
    "sweep_overlap_m": SWEEP_OVERLAP,
    "range": RANGE,
    "drift": DRIFT,
    "settle_s": SETTLE_S,
    "tail_s": TAIL_S,
    "still": STILL,
    "lean_rad": LEAN,
    "wander_m": WANDER,
    "push_n": PUSH,
    "push_weight": PUSH_WEIGHT,
    "push_max_n": PUSH_MAX,
    "push_travel_s": PUSH_TRAVEL_S,
    "push_rise_s": PUSH_RISE_S,
    "push_s": PUSH_S,
    "push_longest_s": PUSH_LONGEST_S,
    "push_hold_s": PUSH_HOLD_S,
    "push_still": REST,
    "short_of_limit": SHORT,
    "past_limit": PAST,
    "sweep_poses": SWEEP_POSES,
    "sweep_slack_m": SWEEP_SLACK,
    "sweep_work": SWEEP_WORK,
}


def _movers(asset: Asset, bounded: bool = False) -> list[dict]:
    """The joints that move, or those of them that have two ends."""
    return [j for j in asset.spec["joints"] if j["type"] != "fixed" and (j["range"] or not bounded)]  # fmt: skip


def _pushed(asset: Asset) -> list[dict]:
    """The joints a hand can push to an end: those with two ends that move a shape to push on."""
    return [
        j
        for j in _movers(asset, bounded=True)
        if any(link["geoms"] for link, *_ in asset_spec.walk(asset.spec, j["child"]))
    ]


def _volume(geom: dict) -> float:
    if geom["type"] == "mesh":
        from scipy.spatial import ConvexHull

        return float(ConvexHull(geom["points"]).volume)
    if geom["type"] == "box":
        return math.prod(geom["size"])
    r = geom["radius"]
    if geom["type"] == "sphere":
        return 4 / 3 * math.pi * r**3
    rod = math.pi * r**2 * geom["length"]
    return rod + 4 / 3 * math.pi * r**3 if geom["type"] == "capsule" else rod


def verdict_of(tests: dict) -> str:
    """The verdict of a report's tests, as the module doc states it."""
    bad = {t["part"] for t in tests.values() if t["status"] in ("failed", "not_run")}
    return "failed" if "rest" in bad else "partial" if bad else "verified"


def _spans(asset: Asset):
    """What says where two overlapping shapes are: each one's extent along x, y and z at rest in the root's frame. A
    child's numbers are in its own frame, so the depth alone does not tell a writer which of them to change."""
    boxes = {f"{link}_{i}": (lo, hi) for link, i, lo, hi in asset_spec.rest_boxes(asset.spec)}  # fmt: skip

    def said(*names: str) -> str:
        parts = [
            f"{n} spans "
            + ", ".join(
                f"{axis} {round(lo, 4) + 0.0:.3g} to {round(hi, 4) + 0.0:.3g}"
                for axis, lo, hi in zip("xyz", *boxes[n])
            )
            for n in names
            if n in boxes
        ]
        return f" (in the root's frame {' and '.join(parts)})" if parts else ""

    return said


def _apart(asset: Asset) -> dict[str, float]:
    """How far the parts each joint moves are from the rest of the asset at rest, by the shapes' boxes in the root's
    frame: never more than they are, so parts that touch are never taken for apart."""
    boxes: dict[str, list] = {}
    for link, _, lo, hi in asset_spec.rest_boxes(asset.spec):
        boxes.setdefault(link, []).append((lo, hi))
    out = {}
    for joint in _movers(asset):
        moved = {link["name"] for link, *_ in asset_spec.walk(asset.spec, joint["child"])}  # fmt: skip
        ways = [
            math.hypot(*(max(a[0][k] - b[1][k], b[0][k] - a[1][k], 0.0) for k in range(3)))
            for name in moved & boxes.keys()
            for a in boxes[name]
            for other in boxes.keys() - moved
            for b in boxes[other]
        ]  # fmt: skip
        # A side without a shape, only a weight, is nowhere to be apart from.
        out[joint["name"]] = min(ways, default=0.0)
    return out


class _Tests:
    """The tests' results, each ``not_run`` until something is said of it."""

    def __init__(self):
        self.all = {
            name: {"part": part, "status": "not_run", "reason": None, "detail": None, "readings": {}}
            for name, (part, _) in TESTS.items()
        }  # fmt: skip

    def judge(
        self, name: str, found: list[str], readings: dict, advice: str = ""
    ) -> None:
        """``found`` is what is wrong, a sentence each: none is a pass. ``advice`` ends the detail of a failure."""
        self.all[name].update(
            status="failed" if found else "passed",
            reason=TESTS[name][1] if found else None,
            detail="; ".join(found[:LISTED])
            + (f"; and {len(found) - LISTED} more" if len(found) > LISTED else "")
            + advice
            if found
            else None,
            readings=readings,
        )

    def skip(self, name: str) -> None:
        self.all[name]["status"] = "not_applicable"


class _Held:
    """A loaded model of the asset, and what of it the tests read by the spec's names."""

    def __init__(self, asset: Asset, hold: bool):
        import mujoco

        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_string(
            unpainted(asset_mjcf(asset, hold=hold))
        )
        if hold:
            self.model.opt.noslip_iterations = NOSLIP
        self.data = mujoco.MjData(self.model)
        self.count = sum(len(link["geoms"]) for link in asset.spec["links"])
        self.root = self.model.body(asset_spec.root_of(asset.spec)).id
        joints = _movers(asset)
        self.q = {j["name"]: int(self.model.joint(j["name"]).qposadr[0]) for j in joints}  # fmt: skip
        self.v = {j["name"]: int(self.model.joint(j["name"]).dofadr[0]) for j in joints}  # fmt: skip
        self._parts(asset)

    def _parts(self, asset: Asset) -> None:
        """The geoms that collide, what of the model moves as one, and which bodies never touch."""
        import numpy as np

        m = self.model
        self.solid = np.flatnonzero(m.geom_contype | m.geom_conaffinity)
        self.whole = np.arange(m.nbody)
        for b in range(self.root + 1, m.nbody):
            if not m.body_jntnum[b]:
                self.whole[b] = self.whole[m.body_parentid[b]]
        self.free = np.zeros((m.nbody, m.nbody), dtype=bool)
        for pair in asset.spec.get("contact_free", []):
            i, j = (m.body(n).id for n in pair)
            self.free[i, j] = self.free[j, i] = True

    def _never(self, a, b):
        """Which pairs of geoms never touch."""
        return self.free[self.model.geom_bodyid[a], self.model.geom_bodyid[b]]

    def rest(self) -> None:
        self.mj.mj_resetData(self.model, self.data)
        self._go(self.mj.mj_forward)

    def step(self) -> bool:
        """One step; False once the state is nothing to read (``rl.bodies.unstable``)."""
        from pi_embodied_services.rl.bodies import unstable

        self._go(self.mj.mj_step)
        # What has no joint and is held has no state at all.
        return not self.model.nv or not unstable(self.data)

    def _go(self, function) -> None:
        """Let MuJoCo compute. SpecError when it had no memory for all the contacts (``rl.bodies.whole``)."""
        from pi_embodied_services.rl.bodies import whole

        if not whole(function, self.model, self.data):
            raise SpecError(
                f"the checks of its {self.count} shapes ran out of memory at {self.data.ncon} contacts: use fewer "
                "shapes, and leave a gap between the parts"
            )

    def name(self, geom: int) -> str:
        return self.model.geom(geom).name

    def overlaps(self) -> tuple[dict[tuple[str, str], float], float]:
        """The pairs of geoms of different links, and of a geom and the ground, that are in each other at
        the current pose, with how far; and the depth of the deepest pair, 0 when none is."""
        g = self.solid
        shapes = overlap.of_model(self.model, self.data, g)
        group = self.whole[self.model.geom_bodyid[g]]
        found = zip(*overlap.overlapping(shapes, group, lambda a, b: self._never(g[a], g[b])))  # fmt: skip
        out = {(self.name(g[a]), self.name(g[b])): float(d) for a, b, d in found}
        return out, max(out.values(), default=0.0)

    def sweep(self, joint: dict) -> overlap.Swept:
        """The joint through its range with the others at rest: the parts it moves against all the others."""
        import numpy as np

        self.rest()
        shapes = overlap.of_model(self.model, self.data)
        j = self.model.joint(joint["name"]).id
        _, moved = self.moved(joint["child"])
        still, moved = np.setdiff1d(self.solid, moved), np.array(moved, dtype=int)
        motion = overlap.Motion(
            joint["type"] == "hinge",
            self.data.xaxis[j].copy(),
            self.data.xanchor[j].copy(),
        )
        levers = np.array([self.lever(joint, [g]) for g in moved])
        got = overlap.sweep(
            shapes.take(still),
            shapes.take(moved),
            levers,
            motion,
            (*(joint["range"] or (joint["rest"] - math.pi, joint["rest"] + math.pi)), joint["rest"]),
            SWEEP_OVERLAP,
            SWEEP_SLACK,
            SWEEP_POSES,
            SWEEP_WORK,
            lambda a, b: self._never(still[a], moved[b]),
        )  # fmt: skip
        named = lambda p: p and (self.name(still[p[0]]), self.name(moved[p[1]]))  # noqa: E731
        return dataclasses.replace(got, pair=named(got.pair), unsure=named(got.unsure))

    def moved(self, child: str) -> tuple[float, list[int]]:
        """The mass a joint moves, and its geoms that collide: the child link's and those of every link below it."""
        top = self.model.body(child).id
        below = {top}
        for b in range(top + 1, self.model.nbody):
            if int(self.model.body_parentid[b]) in below:
                below.add(b)
        geoms = [int(g) for g in self.solid if int(self.model.geom_bodyid[g]) in below]
        return float(self.model.body_subtreemass[top]), geoms

    def _rows(self, dof: int):
        """The force of every constraint of the last step along a degree of freedom, positive against it."""
        import numpy as np

        d, unit = self.data, np.zeros(self.model.nv)
        unit[dof] = 1
        along = np.zeros(len(d.efc_force))
        self.mj.mj_mulJacVec(self.model, d, along, unit)
        return -along * d.efc_force

    def stick(self, before, dof: int, more: float) -> bool:
        """After a step, put every joint back to ``before`` that its dry friction can hold at rest, with ``more`` on
        top of what pushes ``dof``; and whether ``dof`` is one of them. MuJoCo's own friction lets such a joint creep
        on, a light knob by a twentieth of a radian a second and a chain of links faster still."""
        import numpy as np

        d, loss = self.data, self.model.dof_frictionloss
        rows = d.efc_type == int(self.mj.mjtConstraint.mjCNSTR_FRICTION_DOF)
        friction = np.zeros(self.model.nv)
        friction[d.efc_id[rows]] = d.efc_force[rows]
        load = d.qfrc_applied - d.qfrc_bias + d.qfrc_constraint - friction
        load[dof] += more
        # A joint whose friction is used up goes on. Any other comes to rest before it has moved as far as it does in 5 ms
        # at its speed, and is stopped here. (A held asset has one coordinate and one speed to a joint.)
        still = (np.abs(friction) < loss) & (np.abs(load) <= loss)
        d.qpos[still], d.qvel[still] = before[still], 0.0
        return bool(still[dof])

    def against(self, dof: int, moved: list[int], stuck: bool = False) -> tuple[dict[str, float], dict[tuple[int, int], float]]:  # fmt: skip
        """What acted on a joint in the last step against its own direction (N m or N), but for its contacts: with
        them all of it adds up to what it was pushed with. And the contacts, each by its two geoms, the one of
        ``moved`` (:meth:`moved`) first. Of a joint that was ``stuck`` (:meth:`stick`), its friction takes what the
        step would have moved it with."""
        d, rows, of = self.data, self._rows(dof), self.mj.mjtConstraint
        touches: dict[tuple[int, int], float] = {}
        for row in (d.efc_type >= int(of.mjCNSTR_CONTACT_FRICTIONLESS)).nonzero()[0]:
            a, b = (int(g) for g in d.contact.geom[d.efc_id[row]])
            pair = (a, b) if a in moved else (b, a)
            touches[pair] = touches.get(pair, 0.0) + float(rows[row])
        took = {
            "weight": float(d.qfrc_bias[dof]),
            "damping": -float(d.qfrc_damper[dof]),
            "friction": float(rows[d.efc_type == int(of.mjCNSTR_FRICTION_DOF)].sum()),
            "stop": float(rows[d.efc_type == int(of.mjCNSTR_LIMIT_JOINT)].sum()),
            "inertia": float(d.qfrc_applied[dof] + d.qfrc_passive[dof] + d.qfrc_constraint[dof] - d.qfrc_bias[dof]),
        }  # fmt: skip
        if stuck:
            took["friction"] += took["damping"] + took["inertia"]
            took["damping"] = took["inertia"] = 0.0
        return took, touches

    def lever(self, joint: dict, geoms: list[int]) -> float:
        """How far from a hinge's axis the part it turns reaches (m): no less than it does, and no more than a
        five-hundredth of a cylinder's radius over it. 1 for a slide, whose force is itself."""
        import numpy as np

        if joint["type"] == "slide":
            return 1.0
        self.rest()
        j = self.model.joint(joint["name"]).id
        anchor, axis = self.data.xanchor[j], self.data.xaxis[j]
        turn = np.arange(RIM) * 2 * math.pi / RIM
        rim = np.stack((np.cos(turn), np.sin(turn)), axis=1) / math.cos(math.pi / RIM)
        far = 0.0
        for g in geoms:
            kind, (a, b, c) = self.model.geom_type[g], self.model.geom_size[g]
            # What holds the shape: points, each with a ball of this radius around it. Of a cylinder, the corners of
            # the prism around it; a sphere is a capsule of no length.
            ball = 0.0
            if kind == self.mj.mjtGeom.mjGEOM_BOX:
                points = itertools.product((-a, a), (-b, b), (-c, c))
            elif kind == self.mj.mjtGeom.mjGEOM_MESH:
                mesh = self.model.geom_dataid[g]
                points = self.model.mesh_vert[self.model.mesh_vertadr[mesh] :][: self.model.mesh_vertnum[mesh]]  # fmt: skip
            elif kind == self.mj.mjtGeom.mjGEOM_CYLINDER:
                points = ((a * x, a * y, z) for x, y in rim for z in (-b, b))
            else:
                points, ball = ((0, 0, -b), (0, 0, b)), a
            arm = self.data.geom_xpos[g] + np.array(list(points)) @ self.data.geom_xmat[g].reshape(3, 3).T - anchor  # fmt: skip
            arm -= np.outer(arm @ axis, axis)
            far = max(far, float(np.linalg.norm(arm, axis=1).max() + ball))
        return far


def _as_one(asset: dict) -> dict[str, list[dict]]:
    """The links that move as one, by the name of the first: each by itself, but for those a fixed joint holds. A
    group with neither a shape nor a mass, such as a mounted robot's empty base, is left out."""
    out: dict[str, list[dict]] = {}
    top: dict[str, str] = {}
    for link, joint, _ in asset_spec.walk(asset):
        held = joint is not None and joint["type"] == "fixed"
        top[link["name"]] = top[joint["parent"]] if held else link["name"]
        out.setdefault(top[link["name"]], []).append(link)
    first = {link["name"]: i for i, link in enumerate(asset["links"])}
    return {
        name: links
        for name, links in sorted(out.items(), key=lambda t: first[t[0]])
        if any(link["geoms"] or link.get("inertial") for link in links)
    }


def _weight(held: _Held, names: list[str]) -> tuple[float, list[float]]:
    """The mass of links that move as one, and their principal inertias together, the least first."""
    import numpy as np

    bodies = [held.model.body(n) for n in names]
    if len(bodies) == 1:
        return float(bodies[0].mass[0]), sorted(float(v) for v in bodies[0].inertia)
    held.rest()
    mass = np.array([float(b.mass[0]) for b in bodies])
    at = np.array([held.data.xipos[b.id] for b in bodies])
    off = at - (mass[:, None] * at).sum(axis=0) / max(mass.sum(), 1e-300)
    whole = np.zeros((3, 3))
    for b, m, o in zip(bodies, mass, off):
        turn = held.data.ximat[b.id].reshape(3, 3)
        whole += turn @ np.diag(b.inertia) @ turn.T + m * (o @ o * np.eye(3) - np.outer(o, o))  # fmt: skip
    return float(mass.sum()), [float(v) for v in np.linalg.eigvalsh(whole)]


def _unit(joint: dict) -> str:
    return "rad" if joint["type"] == "hinge" else "m"


def _static(asset: Asset, held: _Held, tests: _Tests) -> None:
    s = asset.spec
    masses, densities, inertias = {}, {}, {}
    wrong_mass, wrong_inertia = [], []
    for name, links in _as_one(s).items():
        mass, (a, b, c) = _weight(held, [link["name"] for link in links])
        volume = math.fsum(_volume(g) for link in links for g in link["geoms"])
        # What has no shape that collides has no volume to hold its mass to.
        density = mass / volume if volume else None
        masses[name], densities[name], inertias[name] = mass, density, a
        if not mass >= LINK_MASS:
            wrong_mass.append(f"the link {name} weighs {mass:.3g} kg, under {LINK_MASS:g} kg")  # fmt: skip
        elif volume and not LINK_DENSITY[0] <= density <= LINK_DENSITY[1]:
            wrong_mass.append(
                f"the link {name} weighs {mass:.3g} kg, {density:.3g} kg/m^3 for its volume, outside "
                f"[{LINK_DENSITY[0]:g}, {LINK_DENSITY[1]:g}]"
            )
        if not a >= LINK_INERTIA:
            wrong_inertia.append(
                f"the link {name} has the principal inertias {a:.3g}, {b:.3g}, {c:.3g} kg m^2 (the least must be {LINK_INERTIA:g})"
            )
    tests.judge("link_mass", wrong_mass, {"mass_kg": masses, "density_kg_m3": densities})  # fmt: skip
    tests.judge("link_inertia", wrong_inertia, {"least_kg_m2": inertias})

    total = math.fsum(masses.values())
    low, high = asset_spec.extent(s)
    size = [h - l for l, h in zip(low, high)]  # noqa: E741
    prior = s["prior"]
    if "mass" in prior:
        lo, hi = prior["mass"]
        tests.judge(
            "mass_as_expected",
            []
            if lo <= total <= hi
            else [
                f"the asset weighs {total:.3g} kg, outside its prior [{lo:g}, {hi:g}]"
            ],
            {"mass_kg": total},
        )
    else:
        tests.skip("mass_as_expected")
    if "size" in prior:
        lo, hi = prior["size"]
        tests.judge(
            "size_as_expected",
            [
                f"the asset is {size[k]:.3g} m along {'xyz'[k]} at rest, outside its prior [{lo[k]:g}, {hi[k]:g}]"
                for k in range(3)
                if not lo[k] <= size[k] <= hi[k]
            ],
            {"size_m": size},
        )
    else:
        tests.skip("size_as_expected")

    held.rest()
    touching, deepest = held.overlaps()
    where = _spans(asset)
    tests.judge(
        "no_overlap_at_rest",
        [
            f"{a} and {b} overlap by {d:.3g} m at rest{where(a, b)}"
            for (a, b), d in sorted(touching.items(), key=lambda t: -t[1])
            if d > OVERLAP
        ],
        {"deepest_m": deepest},
        NO_HOLES
        if s["version"] == asset_spec.FORMAT
        else NO_HOLES[:-1]
        + "; or, when the two links never touch in the real thing, name them in contact_free)",
    )
    movers = _movers(asset)
    if not movers:
        for name in ("parts_are_together", "joint_ranges"):
            tests.skip(name)
        return
    apart = _apart(asset)
    tests.judge(
        "parts_are_together",
        [
            f"{j['child']}, which the joint {j['name']} moves, is {apart[j['name']]:.3g} m from every other part at rest"
            + where(f"{j['child']}_0")
            for j in movers
            if apart[j["name"]] > APART
        ],
        {"apart_m": apart},
        " (a part's shapes are placed from its joint's origin, not from the root: an offset given in both counts twice)",
    )
    movers = _movers(asset, bounded=True)
    if not movers:
        tests.skip("joint_ranges")
        return
    spans = {j["name"]: j["range"][1] - j["range"][0] for j in movers}
    tests.judge(
        "joint_ranges",
        [
            f"the joint {j['name']} moves {spans[j['name']]:.3g} {_unit(j)} in all, under {RANGE[j['type']]:g}"
            for j in movers
            if spans[j["name"]] < RANGE[j["type"]]
        ],
        {"range": spans},
    )


def _settle(asset: Asset, tests: _Tests) -> str | None:
    """Leave the asset alone; what broke, when its state did not stay finite."""
    import numpy as np

    alone = _Held(asset, hold=False)
    alone.rest()
    joints = _movers(asset)
    dt = float(alone.model.opt.timestep)
    steps, tail = round(SETTLE_S / dt), round(TAIL_S / dt)
    start = alone.data.xpos[alone.root].copy()
    lean = wander = speed = 0.0
    drift = {j["name"]: 0.0 for j in joints}
    for k in range(steps):
        if not alone.step():
            return f"left alone, after {(k + 1) * dt:.3f} s"
        d = alone.data
        lean = max(lean, math.acos(max(-1.0, min(1.0, float(d.xmat[alone.root][8])))))
        wander = max(wander, float(np.linalg.norm((d.xpos[alone.root] - start)[:2])))
        for j in joints:
            q = float(d.qpos[alone.q[j["name"]]])
            if abs(q - j["rest"]) > abs(drift[j["name"]]):
                drift[j["name"]] = q - j["rest"]
        if k >= steps - tail:
            speed = max(speed, float(np.abs(d.qvel).max(initial=0.0)))
    _judge_alone(asset, tests, speed, lean, wander, drift)
    return None


def _judge_alone(
    asset: Asset, tests: _Tests, speed: float, lean: float, wander: float, drift: dict
) -> None:
    """The tests of the asset left alone, from what :func:`_settle` read."""
    tests.judge(
        "settles",
        [f"it still moves at {speed:.3g} m/s or rad/s after {SETTLE_S - TAIL_S:g} s"]
        if speed > STILL
        else [],
        {"speed": speed},
    )
    if asset.standing:
        tests.judge(
            "stays_upright",
            [f"it leans {lean:.3g} rad with nothing pushing it, over {LEAN:g}"]
            if lean > LEAN
            else [],
            {"lean_rad": lean},
        )
        tests.judge(
            "stays_put",
            [f"it moves {wander:.3g} m over the ground with nothing pushing it, over {WANDER:g}"]
            if wander > WANDER
            else [],
            {"wander_m": wander},
        )  # fmt: skip
    else:
        tests.skip("stays_upright")
        tests.skip("stays_put")
    if not drift:
        tests.skip("joints_stay_at_rest")
        return
    tests.judge(
        "joints_stay_at_rest",
        [
            f"the joint {j['name']} leaves its rest {j['rest']:.3g} by {drift[j['name']]:.3g} {_unit(j)} with nothing pushing it"
            for j in _movers(asset)
            if abs(drift[j["name"]]) > DRIFT[j["type"]]
        ],
        {"drift": drift},
    )


def _listed(shares: dict[str, float]) -> str:
    """Forces with their shares of the push, the greatest first: the greatest one, what else has a share worth its
    name, up to :data:`LISTED` in all, and the rest together when that has one."""
    ranked = sorted(shares, key=lambda k: -shares[k])
    named = [k for n, k in enumerate(ranked[:LISTED]) if not n or shares[k] >= NAMED]
    # Those of less than half a percent do not count: every contact that ever touched is among them.
    rest = [shares[k] for k in ranked[len(named) :] if shares[k] >= 0.005]
    more = f" and {len(rest)} more ({sum(rest):.0%})" if sum(rest) >= NAMED else ""
    return ", ".join(f"{k} ({shares[k]:.0%})" for k in named) + more


@dataclasses.dataclass(frozen=True)
class Pushed:
    """What a push on a joint towards one of its ends came to. The last four are of a joint that stayed short of the
    end, over the push's last :data:`AGAINST_S`; a push that got there leaves them out."""

    far: float  #: the farthest it got, in the joint's numbers
    force: float  #: the most the hand gives (N)
    mass: float  #: what the joint moves (kg)
    seconds: float  #: how long it was pushed
    speed: float = 0.0  #: how fast it still got on (rad/s or m/s)
    still: bool = False  #: nothing moved any more, under all the hand gives
    #: What acted against the push, in shares of all the hand can give (``_Held.against``): and the contacts, by the
    #: names of their two geoms.
    takes: dict[str, float] = dataclasses.field(default_factory=dict)
    touches: dict[tuple[str, str], float] = dataclasses.field(default_factory=dict)

    def why(self, joint: dict, sign: int) -> str:
        """The end of the sentence on a joint that stayed short: what acted against the push, and what with it."""
        part, start = f"the {self.mass:.4g} kg it moves", "low" if sign > 0 else "high"
        forces = {
            f"the weight of {part}": self.takes["weight"],
            f"speeding up {part}": self.takes["inertia"],
            f"its damping {joint['damping']:g}": self.takes["damping"],
            f"its friction loss {joint['friction_loss']:g}": self.takes["friction"],
            f"the stop at its {start} end": self.takes["stop"],
        } | {f"the contact of {a} with {b}": took for (a, b), took in self.touches.items()}  # fmt: skip
        said = "against the push: " + _listed({k: v for k, v in forces.items() if v > 0})  # fmt: skip
        helped = {k: -v for k, v in forces.items() if v < 0}
        return said + (f"; with the push: {_listed(helped)}" if sum(helped.values()) >= NAMED else "")  # fmt: skip


def _short(far: float, joint: dict, sign: int) -> bool:
    """Whether a joint pushed as far as ``far`` stayed short of its end."""
    low, high = joint["range"]
    return sign * far < sign * (high if sign > 0 else low) - SHORT * (high - low)


def _push(held: _Held, joint: dict, sign: int) -> Pushed | None:
    """Push a joint towards one end; None when the state did not stay finite."""
    import numpy as np

    name = joint["name"]
    mass, geoms = held.moved(joint["child"])
    lever = held.lever(joint, geoms)
    force = min(PUSH + PUSH_WEIGHT * mass * 9.81, PUSH_MAX)
    pace = (joint["range"][1] - joint["range"][0]) / PUSH_TRAVEL_S
    torque = force * lever
    held.rest()
    q, v, d = held.q[name], held.v[name], held.data
    dt = float(held.model.opt.timestep)
    window, longest = round(AGAINST_S / dt), round(PUSH_LONGEST_S / dt)
    # How far it was after each step, towards the end: it never goes back. And what acted against the hand in the
    # last steps of a push that stays short of it.
    far = [sign * float(d.qpos[q])]
    against: collections.deque = collections.deque(maxlen=window)
    # The last step in which anything moved, or the hand did not give all it can.
    last, moving = longest, 0
    share, arrived = 0.0, False
    while len(far) <= last:
        # The hand presses harder while the joint is slower than the pace and lets up while it is faster.
        share += (1 - sign * float(d.qvel[v]) / pace) * dt / PUSH_RISE_S
        share = min(1.0, max(0.0, share))
        d.qfrc_applied[v] = sign * share * torque
        before = d.qpos.copy()
        if not held.step():
            return None
        stuck = held.stick(before, v, sign * (1 - share) * torque)
        far.append(max(far[-1], sign * float(d.qpos[q])))
        n = len(far) - 1
        if arrived:
            continue
        if not _short(sign * far[-1], joint, sign):
            arrived, last = True, max(round(PUSH_S / dt), n + round(PUSH_HOLD_S / dt))
            continue
        if share < 1 or np.abs(d.qvel).max() > REST:
            moving = n
        last = min(longest, moving + 2 * window)
        if n > last - window:
            against.append(held.against(v, geoms, stuck))
    got = Pushed(sign * far[-1], force, mass, last * dt)
    if arrived:
        return got
    shares: dict = collections.Counter()
    for forces, contacts in against:
        for key, took in (*forces.items(), *contacts.items()):
            shares[key] += sign * took / (len(against) * torque)
    return dataclasses.replace(
        got,
        speed=(far[-1] - far[-1 - window]) / AGAINST_S,
        still=last < longest,
        takes={k: shares.pop(k) for k in against[0][0]},
        touches={(held.name(a), held.name(b)): took for (a, b), took in shares.items()},
    )


def _judge_pushes(
    asset: Asset, tests: _Tests, pushed: dict[tuple[str, int], Pushed], broken: bool
) -> None:
    """The tests of the pushes, by joint and direction. ``broken``: a push did not stay finite, which says
    nothing of its joint, so a test that found no failure was not run."""
    short, past = [], []
    reached, over, forces, seconds = {}, {}, {}, {}
    for joint in _pushed(asset):
        name, unit = joint["name"], _unit(joint)
        low, high = joint["range"]
        for sign, end, limit in ((1, "high", high), (-1, "low", low)):
            got = pushed.get((name, sign))
            if got is None:
                continue
            at = f"{name}.{end}"
            reached[at], forces[name], seconds[at] = got.far, got.force, got.seconds
            beyond = sign * (got.far - limit)
            over[at] = max(0.0, beyond)
            said = f"the joint {name} pushed with {got.force:.3g} N"
            if _short(got.far, joint, sign):
                # Less than ``REST`` is what the solver leaves of nothing, and is told as nothing.
                far, speed = (f"{round(v, 5) + 0.0:.3g} {unit}" for v in (got.far, got.speed))  # fmt: skip
                way = f"gets no farther than {far}" if got.still else f"for {got.seconds:.3g} s gets to {far} (at {speed}/s by then)"  # fmt: skip
                short.append(f"{said} {way}, short of its {end} end {limit:g}; {got.why(joint, sign)}")  # fmt: skip
            if beyond > PAST[joint["type"]]:
                past.append(
                    f"{said} goes {beyond:.3g} {unit} past its {end} end {limit:g}"
                )
    for name, found, readings in (
        (
            "joints_move",
            short,
            {"reached": reached, "force_n": forces, "seconds": seconds},
        ),
        ("joints_stop_at_limits", past, {"past": over}),
    ):
        if found or not broken:
            tests.judge(name, found, readings)


def _judge_sweeps(asset: Asset, tests: _Tests, swept: dict[str, overlap.Swept]) -> None:
    """The tests of the sweeps, by joint."""
    hits, unsure = [], []
    for joint in _movers(asset):
        name, got = joint["name"], swept[joint["name"]]
        if got.depth > SWEEP_OVERLAP:
            hits.append(
                f"with the joint {name} at {got.at:.3g} {_unit(joint)}, {got.pair[0]} and {got.pair[1]} "
                f"overlap by {got.depth:.3g} m"
            )
        if got.unsure:
            unsure.append(
                f"{got.unsure[0]} and {got.unsure[1]} come so close while the joint {name} moves that the time "
                f"a sweep may take was over, after {got.poses} poses, before it was told whether they collide: "
                "leave a wider gap between them"
            )
    if hits or not unsure:
        depths = {name: got.depth for name, got in swept.items()}
        tests.judge("sweep_is_clear", hits, {"deepest_seen_m": depths}, NO_HOLES)
    tests.judge("sweep_is_resolved", unsure, {"poses": {n: got.poses for n, got in swept.items()}})  # fmt: skip


def _motion(asset: Asset, held: _Held, tests: _Tests) -> list[str]:
    """The sweep and the push of every joint; the pushes that did not stay finite."""
    joints = _movers(asset)
    if not joints:
        for name in ("joints_move", "joints_stop_at_limits", "sweep_is_clear", "sweep_is_resolved"):  # fmt: skip
            tests.skip(name)
        return []
    _judge_sweeps(asset, tests, {j["name"]: held.sweep(j) for j in joints})
    pushed, broken = {}, []
    joints = _pushed(asset)
    if not joints:
        # A wheel has no end to be pushed to, and a bare weight nothing to push on.
        tests.skip("joints_move")
        tests.skip("joints_stop_at_limits")
        return []
    for joint in joints:
        for sign, end in ((1, "high"), (-1, "low")):
            got = _push(held, joint, sign)
            if got is None:
                broken.append(f"the joint {joint['name']} pushed to its {end} end")
            else:
                pushed[joint["name"], sign] = got
    _judge_pushes(asset, tests, pushed, bool(broken))
    return broken


def check(asset: Asset) -> dict:
    """The report of one validated asset: the versions, the thresholds, every test and the verdict. SpecError when
    it has more contacts than the checks have memory for."""
    import mujoco

    tests = _Tests()
    try:
        held = _Held(asset, hold=True)
        _Held(asset, hold=False)
    except ValueError as e:
        # MuJoCo's own refusal of a model is a ValueError; its text is kept as it came, capped.
        tests.judge("loads", [str(e)[:400]], {})
    else:
        tests.judge("loads", [], {})
        _static(asset, held, tests)
        left = _settle(asset, tests)
        broken = ([left] if left else []) + _motion(asset, held, tests)
        tests.judge(
            "state_finite", [f"the simulation went unstable: {b}" for b in broken], {}
        )
    return {
        "checks": CHECKS,
        "mujoco": mujoco.__version__,
        "thresholds": THRESHOLDS,
        "tests": tests.all,
        "verdict": verdict_of(tests.all),
        "reasons": [
            f"{t['reason']}: {t['detail']}"
            for t in tests.all.values()
            if t["status"] == "failed"
        ],
    }
