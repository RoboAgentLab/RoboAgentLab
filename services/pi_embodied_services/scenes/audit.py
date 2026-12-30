"""The audit of a compiled scene in MuJoCo (``infra/gen_scene``): does it load, and does it stand.

:func:`audit` takes the MJCF text the compiler wrote, loads it, and steps it for a settling time
with nothing acting on it. It reports:

- ``loads``, and MuJoCo's ``error`` when it does not;
- ``start``: the pairs of geoms that are in each other by more than the tolerance in the pose the
  spec gives, with how deep, and the depth of the deepest pair of all. The depths are measured from
  the shapes (``overlap.py``) and not read from MuJoCo's contacts, which miss some pairs altogether.
  Two bodies that are both fixed, or a fixed one and the ground, never collide in MuJoCo, so they
  may be in each other and are not reported; nor are links an asset says never touch, or visuals;
- ``left_world``: the bodies one of whose geoms reached outside the world's box at some step by
  more than ``world_slack`` (:data:`WORLD_SLACK`; below the ground, ``ground_slack``,
  :data:`GROUND_SLACK`, which is wider because a landing body is in the ground for a moment). It
  is the test the spec's validation makes of the pose the spec gives, each geom's extent along
  each axis against the box, made of the poses the simulation gives; where a body's frame is does
  not matter to either;
- ``non_finite``, whether the state stopped being numbers (or MuJoCo warned of an unstable
  simulation);
- ``bodies``: every body's resting pose, and how far it moved from the spec's;
- ``assets``, only for a scene that holds some: every articulated asset's resting pose, how far its
  root moved from the spec's, and where each of its joints was at the start (its rest) and at the
  end. A joint that moved is reported, not failed: whether an asset's joints hold still is what
  ``asset_check.py`` asks of the asset by itself. An asset leaves the world as a body does, by any
  geom of any link, and is named in ``left_world`` by the name it was placed under;
- ``energy`` at the end (potential and kinetic) and ``at_rest`` (kinetic under
  :data:`REST_ENERGY`). A scene that is still moving is reported, not failed: a ball on a slope is
  a scene.

``passed`` is the verdict and ``reasons`` why not: the scene does not load, two geoms are in each
other at the start by more than the tolerance, a body left the world, or the state is not finite. A scene that was
not stepped at all is never passed: the settling time must be at least one timestep
(:data:`MIN_SETTLE_S`), and a report of no steps says so in its reasons.

A scene with more contacts than MuJoCo has memory for is refused (SpecError) and gets no report: MuJoCo
goes on without any contact, and every body falls through the ground.
"""

from __future__ import annotations

import math

from pi_embodied_services.scenes import overlap
from pi_embodied_services.scenes.compile import (
    SEPARATOR,
    TIMESTEP,
    SceneError,
    read_scene,
    unpainted,
)
from pi_embodied_services.scenes.spec import SpecError

#: Seconds of simulation an audit steps the scene for.
SETTLE_S = 2.0
#: The shortest settling time taken: one timestep of a compiled scene, so every audit steps at least once.
#: The launcher refuses a shorter ``--settle`` by the same number (``MIN_SETTLE_S`` in gen-scene.ts).
MIN_SETTLE_S = TIMESTEP
#: The longest.
MAX_SETTLE_S = 60.0
#: Metres two geoms may be in each other at the start.
PENETRATION = 1e-3
#: Metres a geom may reach past the world's sides or its top while settling. Nothing holds a body back there,
#: so the slack only keeps a body the spec stands exactly at the edge from failing over a rounding.
WORLD_SLACK = 5e-3
#: Metres a geom may reach below the ground. The ground is a plane no body passes, and MuJoCo's contacts are
#: soft: a body at rest is some tenths of a millimetre in it, and one that lands is in it for a moment by about
#: 6 mm per m/s of its speed (0.17 m after the longest fall a spec can describe, 20 m under 20 m/s^2). That
#: is a landing, not a body that left, so only a geom further down than any landing counts as below the world.
#: At the end of the settling the bound below is ``WORLD_SLACK`` again: a body that stays in the ground left.
GROUND_SLACK = 0.5
#: Joules of kinetic energy under which the scene counts as at rest.
REST_ENERGY = 1e-4
#: How many of the deepest pairs at the start are listed.
LISTED = 20


def _half_extents(kind, size, rot, types):
    """Half the size of each geom's axis-aligned box in the world, from MuJoCo's own sizes (half sizes) and
    rotations: what ``spec.half_extents`` computes of a spec's geom, here of a simulated one."""
    import numpy as np

    # A cylinder and a capsule lie along their own z axis: the world's share of it is the rotation's third column.
    axis = np.abs(rot[:, :, 2])
    r, h = size[:, 0:1], size[:, 1:2]
    half = np.repeat(r, 3, axis=1)  # a sphere
    box = np.einsum("nij,nj->ni", np.abs(rot), size)
    capsule = axis * h + r
    cylinder = axis * h + r * np.sqrt(np.clip(1.0 - axis**2, 0.0, None))
    for t, value in ((types.mjGEOM_BOX, box), (types.mjGEOM_CAPSULE, capsule), (types.mjGEOM_CYLINDER, cylinder)):  # fmt: skip
        half = np.where((kind == int(t))[:, None], value, half)
    return half


def _bounds(kind, size, pos, rot, types, points=None):
    """The low and the high corner of each geom's box in the world. ``points`` are the vertices of the geoms that are
    meshes (M, V, 3), in their order, each filled up to as many with one of its own."""
    import numpy as np

    half = _half_extents(kind, size, rot, types)
    low, high = pos - half, pos + half
    if points is not None:
        at = kind == int(types.mjGEOM_MESH)
        out = np.einsum("nij,nvj->nvi", rot[at], points) + pos[at][:, None]
        low[at], high[at] = out.min(axis=1), out.max(axis=1)
    return low, high


def check_options(settle_s: float, penetration: float) -> None:
    """Raise ValueError unless the audit takes these options. The scene job calls it before it reads the spec."""
    if not (math.isfinite(settle_s) and MIN_SETTLE_S <= settle_s <= MAX_SETTLE_S):
        raise ValueError(f"the settling time must be in [{MIN_SETTLE_S:g}, {MAX_SETTLE_S:g}] seconds (at least one step), not {settle_s}")  # fmt: skip
    if not (math.isfinite(penetration) and 0 <= penetration <= 1):
        raise ValueError(f"the penetration tolerance must be in [0, 1] metres, not {penetration}")  # fmt: skip


def in_each_other(model, data, apart) -> list[tuple[float, str, str]]:
    """The pairs of solid shapes that are in each other where ``data`` has them, with how deep, the deepest first.
    ``apart`` are the pairs of links that never touch."""
    import mujoco
    import numpy as np

    name = lambda g: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g)  # noqa: E731
    # What is welded to the same thing never collides: the fixed bodies and the ground are welded to the world.
    welded = model.body_weldid[model.geom_bodyid]
    solid = np.flatnonzero(model.geom_contype | model.geom_conaffinity)
    free = np.zeros((model.nbody, model.nbody), dtype=bool)
    for pair in apart:
        i, j = (model.body(n).id for n in pair)
        free[i, j] = free[j, i] = True
    body = model.geom_bodyid[solid]
    shapes = overlap.of_model(model, data, solid)
    found = zip(*overlap.overlapping(shapes, welded[solid], lambda a, b: free[body[a], body[b]]))  # fmt: skip
    return sorted(((float(d), name(solid[a]), name(solid[b])) for a, b, d in found), key=lambda p: -p[0])  # fmt: skip


def audit(
    xml: str, settle_s: float = SETTLE_S, penetration: float = PENETRATION
) -> dict:
    """The audit's report of one compiled scene (the module doc lists its fields). SpecError when the scene has more
    contacts than MuJoCo has memory for."""
    import mujoco
    import numpy as np

    from pi_embodied_services.rl.bodies import whole

    check_options(settle_s, penetration)
    report: dict = {
        "mujoco": mujoco.__version__,
        "settle_s": settle_s,
        "penetration_tolerance": penetration,
        "world_slack": WORLD_SLACK,
        "ground_slack": GROUND_SLACK,
        "loads": False,
        "error": None,
        "passed": False,
        "reasons": [],
    }
    try:
        _, facts = read_scene(xml)
        # Nothing is drawn here: what a scene is painted with is a file beside it, and is not asked for.
        model = mujoco.MjModel.from_xml_string(unpainted(xml))
    except (SceneError, ValueError) as e:
        # MuJoCo's own refusal is a ValueError; its text is kept as it came, capped.
        report["error"] = str(e)[:400]
        report["reasons"] = [f"the scene does not load: {report['error']}"]
        return report
    data = mujoco.MjData(model)

    def go(function):
        if not whole(function, model, data):
            raise SpecError(
                f"the audit of its {model.ngeom - 1} shapes ran out of memory at {data.ncon} contacts: use fewer "
                "shapes, and leave a gap between them"
            )

    go(mujoco.mj_forward)
    report["loads"] = True
    # A visual touches nothing, and is not asked about either.
    solid = np.flatnonzero(model.geom_contype | model.geom_conaffinity)
    pairs = in_each_other(model, data, facts.get("apart", []))
    deep = [p for p in pairs if p[0] > penetration]
    report["start"] = {
        "deepest": pairs[0][0] if pairs else 0.0,
        "penetrations": [
            {"a": a, "b": b, "depth": depth} for depth, a, b in deep[:LISTED]
        ],
        "count": len(deep),
    }
    names = [b["name"] for b in facts["bodies"]]
    ids = [model.body(n).id for n in names]
    # After the bodies the assets, each by its root; the root's joints are what moves its other links.
    placed = facts["assets"]
    names += [a["name"] for a in placed]
    ids += [model.body(a["root"]).id for a in placed]
    start = data.xpos[ids].copy()
    x, y, z = facts["world"]
    low = np.array([-x / 2 - WORLD_SLACK, -y / 2 - WORLD_SLACK, -GROUND_SLACK])
    high = np.array([x / 2, y / 2, z]) + WORLD_SLACK
    # The geoms of the spec's bodies and assets, and for each the index of what it belongs to in ``names``.
    index = {i: k for k, i in enumerate(ids)}
    for a in placed:
        index.update({model.body(link).id: names.index(a["name"]) for link in a["links"]})  # fmt: skip
    geoms = np.array([g for g in solid if int(model.geom_bodyid[g]) in index], dtype=int)  # fmt: skip
    owner = np.array([index[int(model.geom_bodyid[g])] for g in geoms], dtype=int)
    kind = model.geom_type[geoms]
    size = model.geom_size[geoms]
    corners = [
        model.mesh_vert[model.mesh_vertadr[m] :][: model.mesh_vertnum[m]]
        for m in model.geom_dataid[geoms][kind == int(mujoco.mjtGeom.mjGEOM_MESH)]
    ]
    most = max(map(len, corners), default=0)
    points = np.array([np.pad(c, ((0, most - len(c)), (0, 0)), "edge") for c in corners]) if corners else None  # fmt: skip

    def reached():
        return _bounds(kind, size, data.geom_xpos[geoms], data.geom_xmat[geoms].reshape(-1, 3, 3), mujoco.mjtGeom, points)  # fmt: skip

    left: set[int] = set()
    bad = False
    steps = int(round(settle_s / model.opt.timestep))
    for _ in range(steps):
        go(mujoco.mj_step)
        # MuJoCo resets a diverged state and counts a warning: either way the scene did not hold.
        if (
            not np.all(np.isfinite(data.qpos))
            or not np.all(np.isfinite(data.qvel))
            or data.warning[mujoco.mjtWarning.mjWARN_BADQPOS].number
            or data.warning[mujoco.mjtWarning.mjWARN_BADQVEL].number
            or data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number
        ):
            bad = True
            break
        bottom, top = reached()
        out = np.any((bottom < low) | (top > high), axis=1)
        left.update(int(k) for k in owner[out])
    if steps and not bad:
        # The ground's slack is for the moment of a landing. Where the scene ends, a body that is still
        # further in the ground than a resting contact goes is under the world, not on it.
        left.update(int(k) for k in owner[reached()[0][:, 2] < -WORLD_SLACK])
    report["steps"] = steps
    report["non_finite"] = bad
    report["left_world"] = [names[i] for i in sorted(left)]
    if not bad:
        mujoco.mj_energyPos(model, data)
        mujoco.mj_energyVel(model, data)
        poses = {
            n: {
                "pos": [float(v) for v in data.xpos[i]],
                "quat": [float(v) for v in data.xquat[i]],
                "moved": float(np.linalg.norm(data.xpos[i] - start[k])),
            }
            for k, (n, i) in enumerate(zip(names, ids))
        }
        report["bodies"] = {b["name"]: poses[b["name"]] for b in facts["bodies"]}
        if placed:
            at = {j: model.joint(j).qposadr[0] for a in placed for j in a["joints"]}
            report["assets"] = {
                a["name"]: {
                    **poses[a["name"]],
                    "joints": {
                        j.split(SEPARATOR)[1]: {
                            "rest": float(model.qpos0[at[j]]),
                            "end": float(data.qpos[at[j]]),
                        }
                        for j in a["joints"]
                    },
                }
                for a in placed
            }
        report["energy"] = {
            "potential": float(data.energy[0]),
            "kinetic": float(data.energy[1]),
        }
        report["at_rest"] = bool(data.energy[1] < REST_ENERGY)
    reasons = []
    if deep:
        depth, a, b = deep[0]
        reasons.append(
            f"{len(deep)} pair(s) of geoms overlap at the start by more than {penetration:g} m: {a} and {b} by {depth:.4g} m"
        )
    if bad:
        reasons.append("the simulation's state stopped being finite numbers")
    if left:
        reasons.append(
            f"left the world while settling: {', '.join(report['left_world'])}"
        )
    if steps < 1:
        # Nothing was simulated, so nothing above is a finding about the scene standing.
        reasons.append(f"the settling time {settle_s:g} s is no step of the simulation: the scene was not stepped")  # fmt: skip
    report["reasons"] = reasons
    report["passed"] = not reasons
    return report
