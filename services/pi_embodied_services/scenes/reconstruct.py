"""The reconstruction job (``infra/real2sim``): a views file in, a scene spec of primitive bodies out.

    python -m pi_embodied_services.scenes.reconstruct --views views.npz --out <dir> [--name reconstructed]
        [--fixed a,b] [--density 1000] [--friction 1] [--mass name=kg]... [--largest 0.5]
    python -m pi_embodied_services.scenes.reconstruct --views views.npz --out <dir> --spec <scene spec>
        [--frame <reconstruction.json>]

No model takes part, and no simulator: it is geometry (``scenes/sight.py``, ``scenes/fit.py``). The
plane the things stand on becomes the ground, each thing the views show becomes one body of the
simplest primitive shape that gives the depth that was read, and the finished scene is cast back
into every view and compared with it. ``<dir>`` (which must not hold a ``reconstruction.json`` yet)
gets ``spec.json``, which the scene job (``scenes.gen``) takes, and ``reconstruction.json``, the
account: per object its shape, the sides the views leave open and the sizes that were assumed, how
well it explains its pixels and the verdict; what was left out and why; the frame; and, when the
views came with the truth, how far off the scene is. The same views give the same bytes.

What the views do not say is said to be missing. A side is ``open`` when it could be a centimetre
further out and no view would show it: the size there is a lower bound. A thing seen from one side
only is given a depth equal to its width, ``assumed``. Mass and friction are never seen: they are the
options' or the spec's defaults, and always ``assumed``. A thing that hovers stays where it was seen
and is fixed there. A thing no upright primitive explains (tilted, hollow, two in one) is kept with the
verdict ``poor``.

With ``--spec`` nothing is fitted: a scene somebody else wrote is cast into the views and scored the
same way, for an agent that writes scenes. ``--frame`` is the account whose frame the scene is written
in; without it the scene is in the frame the cameras are posed in.

Exit 0 when the account was written, whatever its verdicts; 4 when the views (or the spec) are
refused or hold nothing to reconstruct, with the reason in the last line of stderr; 1 on anything
else.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from pi_embodied_services.scenes import asset_spec, fit, overlap, rays, sight
from pi_embodied_services.scenes import spec as base
from pi_embodied_services.scenes.overlap import Shapes
from pi_embodied_services.scenes.sight import Group, Sight
from pi_embodied_services.scenes.views import Views, ViewsError, load
from pi_embodied_services.utils.object_pose import wxyz_of_matrix

#: The account's format.
FORMAT = 1
EXIT_REFUSED = 4
#: Metres along its longest direction past which a thing is part of the room.
LARGEST = 0.5
#: The fewest pixels, over all views, a thing is fitted to.
FEWEST = 40
#: A thing stands on a body its solid would otherwise be this deep in, when that body's top is no more than
#: so far (metres) above all but the lowest tenth of what is seen of the thing.
INTO = 0.01
UNDER = 0.015
#: A thing hovers when its underside is seen this far (metres) above what is under it.
HOVER = 0.01
#: How much worse (metres of misfit) one account of the views has to be for another to be taken: the ground and
#: not the body a thing might stand on, the air and not what is under it, two things and not one.
WORSE = 1e-3
#: The most a body is moved, in all, so that it no longer overlaps another, and the overlap that counts (metres).
APART = 0.01
TOUCH = 1e-6
#: A pixel is explained when the scene gives its depth within this much (metres).
WITHIN = 0.01
#: What a good body needs: the share of its pixels explained, the share of the pixels it fills at which it
#: stands in front of what was read, and the median error of the depth (metres).
GOOD = {"explained": 0.9, "overreach": 0.05, "median_error": 0.005}
#: Metres between the middles of a body and of a true object that can still be the same.
MATCH = 0.1
#: Cells along each side of the box in which two solids' overlap is counted.
_GRID = 96


@dataclass
class Body:
    """One thing as a body of the scene."""

    name: str
    group: Group
    fit: fit.Fit
    runner_up: fit.Fit
    #: The fit before a size no view shows was made up for.
    shown: fit.Fit
    #: The body it stands on; None for the ground, and for one that hovers.
    under: Body | None = None
    hovers: bool = False
    fixed: bool = False
    open: list[str] = field(default_factory=list)
    assumed: dict[str, str] = field(default_factory=dict)
    apart: np.ndarray = field(default_factory=lambda: np.zeros(2))

    @property
    def on(self) -> str | None:
        if self.hovers:
            return None
        return self.under.name if self.under else "ground"

    @property
    def top(self) -> float:
        high = fit.C if "c" in self.fit.form.free else fit.A
        return float(
            self.fit.p[fit.BASE] + self.fit.p[high] * (1 if high == fit.C else 2)
        )


# ---------------------------------------------------------------------------
# From the views to bodies


def _why_not(s: Sight, group: Group, largest: float) -> tuple[str, str] | None:
    """Why a group is not fitted, as a word and a sentence; None when it is."""
    if len(group.pixels) < FEWEST:
        return "few", f"{len(group.pixels)} pixels show it; {FEWEST} are needed"
    if all(group.cut):
        return "cut", "the image's edge cuts it in every view that shows it"
    size = np.ptp(group.cloud, axis=0)
    # Its longest direction on the support is not one of the frame's axes.
    flat = group.cloud[:, :2] - group.cloud[:, :2].mean(0)
    turns = np.radians(np.arange(0, 180, 5))
    long = float(np.ptp(flat @ np.stack([np.cos(turns), np.sin(turns)]), axis=0).max())
    if max(long, size[2]) > largest:
        return "large", f"it is {max(long, size[2]):.2f} m long; at most {largest:g} m is taken for an object"  # fmt: skip
    return None


def _on(solid: Shapes, group: Group, bodies: list[Body]) -> Body | None:
    """The highest body the solid would be inside of, were it to stand on the ground."""
    low = float(np.quantile(group.cloud[:, 2], 0.1))
    held = [b for b in bodies if b.top <= low + UNDER]
    if not held:
        return None
    deep, _ = overlap.depths(solid.take([0] * len(held)), _all(held))
    into = [b for b, d in zip(held, deep) if d > INTO]
    return max(into, key=lambda b: b.top) if into else None


def _body(s: Sight, group: Group, name: str, bodies: list[Body], largest: float) -> Body:  # fmt: skip
    lowest = float(np.quantile(group.cloud[:, 2], 0.02))
    chosen, second = fit.choose(fit.fit(s, group, 0.0, largest))
    under = _on(fit.solids(chosen.form, chosen.p[None]), group, bodies)
    if under:
        there, after = fit.choose(fit.fit(s, group, under.top, largest))
        # A thing behind that body is hidden as far up as one on it begins; what shows beside it tells them apart.
        if there.misfit <= chosen.misfit + WORSE:
            chosen, second = there, after
        else:
            under = None
    floor = under.top if under else 0.0
    out = Body(name, group, chosen, second, chosen, under)
    if lowest - floor > HOVER:
        above, after = fit.choose(fit.fit(s, group, lowest, largest, lift=True))
        gap = above.p[fit.BASE] - floor
        if gap >= HOVER and above.misfit + WORSE < chosen.misfit:
            out = Body(name, group, above, after, above, hovers=True, fixed=True)
    everything = fit.evidence(s, group, len(group.pixels))
    out.fit, out.assumed = fit.complete(out.shown, everything, largest)
    out.open = fit.open_sides(out.fit, everything)
    return out


def _all(bodies: list[Body]) -> Shapes:
    return rays.together([fit.solids(b.fit.form, b.fit.p[None]) for b in bodies])


def _legal(name: str, taken: set[str]) -> str:
    """A body's name for an object's: the spec's letters only, and not one that is taken."""
    out = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    if not re.match(r"[a-z]", out) or out in base.RESERVED or out.startswith(base.RESERVED_PREFIX):  # fmt: skip
        out = f"object_{out}".rstrip("_")
    out, n = out[:32].rstrip("_"), 2
    first = out
    while out in taken:
        out, n = f"{first[: 31 - len(str(n))]}_{n}", n + 1
    return out


def _left(group: Group, reason: str, why: str) -> dict:
    out = {"name": group.name, "reason": reason, "why": why, "pixels": len(group.pixels), "views": list(group.views)}  # fmt: skip
    if len(group.cloud):
        low, high = group.cloud.min(0), group.cloud.max(0)
        # The group itself, not a place in the finished scene yet: the caller shifts it.
        out |= {"at": (low + high) / 2, "size": high - low}
    return out


def _halves(s: Sight, bodies: list[Body], largest: float) -> list[tuple[Body, Body]]:
    """The pairs of nameless bodies that are one thing, seen from two sides or in two pieces past something in
    front of it: each is deep in the other, as no two things are, and one solid explains the pixels of both
    about as well as the two do. The deepest first, and each body once."""
    i, j = np.triu_indices(len(bodies), 1)
    if not len(i):
        return []
    solid = _all(bodies)
    deep, _ = overlap.depths(solid.take(i), solid.take(j))
    out, taken = [], set()
    for k in np.argsort(-deep, kind="stable"):
        a, b = bodies[i[k]], bodies[j[k]]
        nameless = a.group.name is None and b.group.name is None
        if deep[k] <= INTO or not nameless or {a.name, b.name} & taken:
            continue
        (both,) = sight.joined(s, [[a.group.pixels, b.group.pixels]])
        if _why_not(s, both, largest):
            continue
        floor = min(a.fit.p[fit.BASE], b.fit.p[fit.BASE])
        one, _ = fit.choose(fit.fit(s, both, floor, largest))
        if one.misfit <= max(a.fit.misfit, b.fit.misfit) + WORSE:
            out.append((a, b))
            taken |= {a.name, b.name}
    return out


def bodies_of(
    s: Sight, groups: list[Group], largest: float
) -> tuple[list[Body], list[dict]]:
    """A body for every group that can have one, what stands lowest first, and the groups left out."""
    bodies, left = [], []
    names: dict[int, str] = {}
    for k, group in enumerate(groups):
        reason = _why_not(s, group, largest)
        if reason is None and len(names) == base.MAX_BODIES:
            reason = "many", f"a scene holds at most {base.MAX_BODIES} bodies"
        if reason:
            left.append(_left(group, *reason))
        else:
            wanted = (
                group.name if group.name is not None else f"object_{len(names) + 1}"
            )
            names[k] = _legal(wanted, set(names.values()))
    for k in sorted(names, key=lambda k: float(np.quantile(groups[k].cloud[:, 2], 0.02))):  # fmt: skip
        body = _body(s, groups[k], names[k], bodies, largest)
        if body.hovers and body.group.name is None:
            # Nobody asked about it, and what stands on nothing is held by something: a robot's arm.
            up = 100 * body.fit.p[fit.BASE]
            why = f"it stands on nothing: its underside is seen {up:.1f} cm above the support"
            left.append(_left(body.group, "held", why))
        else:
            bodies.append(body)
    pairs = _halves(s, bodies, largest)
    if pairs:
        both = {id(b.group) for pair in pairs for b in pair}
        sets = [[g.pixels] for g in groups if id(g) not in both]
        sets += [[a.group.pixels, b.group.pixels] for a, b in pairs]
        return bodies_of(s, sight.joined(s, sets), largest)
    for body in bodies if len(bodies) > 1 else ():
        if body.assumed:
            # As deep as it is wide may reach into what stands behind it.
            others = _all([b for b in bodies if b is not body])
            everything = fit.evidence(s, body.group, len(body.group.pixels))
            body.fit, body.assumed = fit.complete(body.shown, everything, largest, others)  # fmt: skip
            body.open = fit.open_sides(body.fit, everything)
    order = list(names.values())
    return sorted(bodies, key=lambda b: order.index(b.name)), left


# ---------------------------------------------------------------------------
# From bodies to a scene


def _tidy(body: Body) -> None:
    """The body's numbers as the spec will have them: sizes to 0.1 mm, its place to 0.01 mm, its turn to 0.01
    degrees within the least turn that says it. What it stands on has to be tidy already: it is put on top."""
    p, form = body.fit.p.copy(), body.fit.form
    whole = {"box": (fit.A, fit.B, fit.C)}.get(form.type, (fit.B, fit.C))
    for k in whole:
        p[k] = max(round(p[k], 4), fit.SMALLEST)
    if form.type != "box":
        p[fit.A] = max(round(p[fit.A], 4), fit.SMALLEST / 2)
    if form.type == "capsule":
        size = fit.B if form.lying else fit.C
        # Its straight part is a dimension of the spec too, and has the least one.
        p[size] = max(p[size], round(2 * p[fit.A] + base.DIMENSION[0], 4))
    p[fit.YAW] = math.radians(round(math.degrees(p[fit.YAW]), 2))
    p[[fit.X, fit.Y]] = np.round(p[[fit.X, fit.Y]], 5)
    if not body.hovers:
        p[fit.BASE] = body.under.top if body.under else 0.0
    p[fit.BASE] = round(p[fit.BASE], 6)
    body.fit = replace(body.fit, p=p)


def _part(bodies: list[Body]) -> list[dict]:
    """Move bodies that overlap apart along the ground, by the shortest way and half each; the overlaps that
    :data:`APART` was not enough for."""
    turns = np.radians(np.arange(0, 360, 5))
    ways = np.stack([np.cos(turns), np.sin(turns), np.zeros(len(turns))], 1)
    far = np.arange(1, 201) * 1e-4
    tried, by = np.repeat(ways, len(far), 0), np.tile(far, len(ways))
    left: dict[tuple[int, int], float] = {}
    for _ in range(50):
        solid = _all(bodies)
        i, j = (np.array(v) for v in np.triu_indices(len(bodies), 1))
        deep, _ = overlap.depths(solid.take(i), solid.take(j)) if len(i) else ([], 0)
        left, moved = {}, False
        for a, b, d in zip(i, j, deep):
            if d <= TOUCH:
                continue
            left[int(a), int(b)] = float(d)
            free = [k for k in (a, b) if not bodies[k].hovers]
            if moved or not free:
                continue
            one = solid.take([a] * len(tried))
            other = solid.take([b] * len(tried))
            clear, _ = overlap.depths(one, replace(other, pos=other.pos + tried * by[:, None]))  # fmt: skip
            ends = np.flatnonzero(clear <= TOUCH)
            if not len(ends):
                continue
            k = ends[np.argmin(by[ends])]
            step = tried[k, :2] * by[k] / len(free)
            after = [bodies[n].apart + (step if n == b else -step) for n in free]
            if any(np.linalg.norm(v) > APART for v in after):
                continue
            for n, v in zip(free, after):
                p = bodies[n].fit.p.copy()
                p[:2] = np.round(p[:2] + v - bodies[n].apart, 6)
                bodies[n].fit, bodies[n].apart = replace(bodies[n].fit, p=p), v
            moved = True
        if not moved:
            break
    return [
        {"bodies": [bodies[a].name, bodies[b].name], "depth": round(d, 5)}
        for (a, b), d in left.items()
    ]


def _quat(yaw: float) -> list[float]:
    # Rounded, which leaves it upright; the spec's validation makes it a unit quaternion again.
    return [round(math.cos(yaw / 2), 9), 0.0, 0.0, round(math.sin(yaw / 2), 9)]


def _spec_body(body: Body, rgba, material: dict) -> dict:
    """The body as a spec writes it: its yaw is the body's, and a lying solid lies along the body's x."""
    form, p = body.fit.form, [float(v) for v in body.fit.p]
    solid = fit.solids(form, body.fit.p[None])
    geom: dict = {"type": form.type}
    if form.type == "box":
        geom["size"] = [p[fit.A], p[fit.B], p[fit.C]]
    else:
        geom["radius"] = p[fit.A]
        if form.type != "sphere":
            geom["length"] = round(2 * float(solid.size[0, 1]), 6)
    if form.lying:
        # Not rounded: a turn a millionth off would dip the end of a long body into the ground.
        geom["quat"] = [math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0]
    geom |= material
    if rgba is not None:
        geom["rgba"] = rgba
    return {
        "name": body.name,
        "pos": [round(float(v), 6) for v in solid.pos[0]],
        "quat": _quat(p[fit.YAW]),
        "fixed": body.fixed,
        "geoms": [geom],
    }


def _colour(rgb: np.ndarray | None, pixels: np.ndarray) -> list[float] | None:
    if rgb is None:
        return None
    seen = rgb[pixels]
    seen = seen[seen[:, 0] >= 0]
    return [round(float(v) / 255, 3) for v in np.median(seen, axis=0)] + [1.0] if len(seen) else None  # fmt: skip


def _world(bodies: list[Body]) -> list[float]:
    """A world with half a metre of room around the bodies, and never smaller than two metres by two by one."""
    solid = _all(bodies)
    out = np.abs(solid.pos) + solid.bound()[:, None]
    high = max(float(out[:, 2].max()) + 0.5, 1.0)
    wide = max(2 * (float(out[:, :2].max()) + 0.5), 2.0)
    return [math.ceil(10 * v - 1e-9) / 10 for v in (wide, wide, high)]


# ---------------------------------------------------------------------------
# A scene against the views


@dataclass(frozen=True)
class Cast:
    """A whole scene in every view: per pixel its depth, and the body that gives it (-1: the ground or nothing)."""

    depth: np.ndarray
    body: np.ndarray


def _solids_of(scene: base.Scene) -> tuple[Shapes, np.ndarray, list[str]]:
    """Every geom of a scene, the body or asset (by number) each belongs to, and those bodies' names. An asset
    is taken with its joints at rest."""
    parts, owner, names = [], [], []
    for body in scene.bodies:
        parts.append(rays.of_geoms(body["geoms"], body["pos"], body["quat"]))
        owner += [len(names)] * len(body["geoms"])
        names.append(body["name"])
    for asset in scene.assets:
        at = {None: (asset["pos"], asset["quat"])}
        for link, joint, _ in asset_spec.walk(asset["spec"]):
            pos, quat = at[joint["parent"] if joint else None]
            if joint:
                local, turn = asset_spec.joint_pose(joint)
                rows = np.array(base._matrix(quat))
                pos, quat = (np.array(pos) + rows @ local).tolist(), base._mul(quat, turn)  # fmt: skip
            at[link["name"]] = (pos, quat)
            parts.append(rays.of_geoms(link["geoms"], pos, quat))
            owner += [len(names)] * len(link["geoms"])
        names.append(asset["name"])
    return rays.together(parts), np.array(owner), names


def cast(s: Sight, solid: Shapes, owner: np.ndarray) -> Cast:
    """The scene's depth at every pixel, its ground included."""
    depth, which = rays.nearest(solid, s.eyes, s.view, s.way)
    floor = rays.ground(s.eyes, s.view, s.way)
    body = np.where((which >= 0) & (depth <= floor), owner[which], -1)
    return Cast(np.minimum(depth, floor), body)


def _object_check(s: Sight, c: Cast, pixels: np.ndarray, body: int | None) -> dict:
    """How well body number ``body`` of a cast scene accounts for one thing's pixels."""
    off = np.abs(c.depth[pixels] - s.seen[pixels])
    filled = (c.body == body) & (s.seen > 0) if body is not None else np.zeros(1, bool)
    front = float((s.seen[filled] - c.depth[filled] > WITHIN).mean()) if filled.any() else 0.0  # fmt: skip
    hit = np.isfinite(off)
    out = {
        "explained": round(float((off <= WITHIN).mean()), 4) if len(off) else 0.0,
        "overreach": round(front, 4),
        "median_error": round(float(np.median(off[hit])), 5) if hit.any() else None,
    }
    good = (
        body is not None
        and out["explained"] >= GOOD["explained"]
        and out["overreach"] <= GOOD["overreach"]
        and out["median_error"] is not None
        and out["median_error"] <= GOOD["median_error"]
    )
    return {**out, "verdict": "good" if good else "poor"}


def _scene_check(s: Sight, c: Cast, world: list[float]) -> dict:
    """The whole scene against every reading it speaks of: the ones inside its world, and the ones a body of it
    stands in the way of."""
    p = s.point
    inside = (np.abs(p[:, 0]) <= world[0] / 2) & (np.abs(p[:, 1]) <= world[1] / 2)
    inside &= (p[:, 2] >= -WITHIN) & (p[:, 2] <= world[2])
    asked = (s.seen > 0) & (inside | (c.body >= 0))
    n = max(1, int(asked.sum()))
    off = s.seen[asked] - c.depth[asked]
    return {
        "pixels": int(asked.sum()),
        "agree": round(int((np.abs(off) <= WITHIN).sum()) / n, 4),
        "scene_in_front": round(int((off > WITHIN).sum()) / n, 4),
        "scene_behind": round(int((off < -WITHIN).sum()) / n, 4),
    }


# ---------------------------------------------------------------------------
# Against the truth


def _iou(a: Shapes, b: Shapes) -> float:
    """The volume two sets of solids share, over the volume of both together, by counting the middles of a grid's
    cells: the same number every time."""
    low, high = [], []
    for k in range(len(a) + len(b)):
        one = a.take([k]) if k < len(a) else b.take([k - len(a)])
        reach = overlap._reach(one, np.eye(3)[None])[0]
        low.append(one.pos[0] - reach)
        high.append(one.pos[0] + reach)
    low, high = np.min(low, 0), np.max(high, 0)
    axes = [low[k] + (np.arange(_GRID) + 0.5) * (high[k] - low[k]) / _GRID for k in range(3)]  # fmt: skip
    points = np.stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")], 1)
    one, other = rays.inside(a, points).any(0), rays.inside(b, points).any(0)
    return float((one & other).sum() / max(1, (one | other).sum()))


def _upright(geom: dict) -> tuple[str, dict, float | None]:
    """A posed geom as the fit names solids: its form's label, its sizes and its yaw (None where it has none, or
    the solid leans)."""
    turn = np.array(base._matrix(geom["quat"]))
    if geom["type"] == "sphere":
        return "sphere", {"radius": geom["radius"]}, None
    lean = np.abs(turn[2])
    if geom["type"] == "box":
        up = int(lean.argmax())
        if lean[up] < math.cos(math.radians(2)):
            return "tilted box", {}, None
        x, y = [k for k in range(3) if k != up]
        yaw = math.degrees(math.atan2(turn[1, x], turn[0, x]))
        size = geom["size"]
        return "box", {"x": size[x], "y": size[y], "z": size[up]}, yaw
    whole = geom["length"] + (2 * geom["radius"] if geom["type"] == "capsule" else 0)
    sizes = {"radius": geom["radius"], "length": whole}
    if lean[2] >= math.cos(math.radians(2)):
        return f"standing {geom['type']}", sizes, None
    if lean[2] <= math.sin(math.radians(2)):
        return f"lying {geom['type']}", sizes, math.degrees(math.atan2(turn[1, 2], turn[0, 2]))  # fmt: skip
    return f"tilted {geom['type']}", {}, None


def _against(body: dict, truth: dict, frame: np.ndarray) -> dict:
    """One body of the scene against the true object it is matched with."""
    mine = rays.of_geoms(body["geoms"], body["pos"], body["quat"])
    true = rays.of_geoms(truth["geoms"])
    turn, by = frame[:3, :3], frame[:3, 3]
    true = replace(true, pos=true.pos @ turn.T + by, mat=turn @ true.mat)
    # The middle of an object of several solids is the middle of the box around their middles.
    middle = (true.pos.min(0) + true.pos.max(0)) / 2
    out: dict = {
        "centre_error": round(float(np.linalg.norm(mine.pos[0] - middle)), 5),
        "iou": round(_iou(mine, true), 4),
    }
    posed = dict(body["geoms"][0])
    posed["quat"] = list(base._mul(body["quat"], posed["quat"]))
    label, sizes, yaw = _upright(posed)
    if len(true) > 1:
        return {
            "type": label,
            "true_type": "several solids",
            "type_right": False,
            **out,
        }
    quat = wxyz_of_matrix(true.mat[0]).tolist()
    true_label, true_sizes, true_yaw = _upright({**truth["geoms"][0], "quat": quat})
    out = {"type": label, "true_type": true_label, "type_right": label == true_label, **out}  # fmt: skip
    if label != true_label:
        return out
    if yaw is not None:
        # The same solid is described by yaws half a turn apart, a box also by one a quarter turn away with its
        # sizes along x and y exchanged.
        options = [(true_yaw, true_sizes)]
        if label == "box":
            swapped = {**true_sizes, "x": true_sizes["y"], "y": true_sizes["x"]}
            options.append((true_yaw + 90, swapped))
        off, true_sizes = min(
            ((abs((yaw - y + 90) % 180 - 90), z) for y, z in options),
            key=lambda option: option[0],
        )
        out["yaw_error_deg"] = round(off, 3)
    out["size_errors"] = {k: round(sizes[k] - true_sizes[k], 5) for k in sizes}
    return out


def fidelity(bodies: list[dict], named: dict[str, str], truth: dict, frame: np.ndarray) -> dict:  # fmt: skip
    """How far the scene is from the truth: per true object the body that is it, by the object's name (``named``,
    from object to body) or, where the views name none, by where it stands."""
    left = {b["name"]: b for b in bodies}
    pairs, missed = {}, []
    if named:
        for name in truth["objects"]:
            if named.get(name) in left:
                pairs[name] = left.pop(named[name])
            else:
                missed.append(name)
    else:
        near = []
        for name, t in truth["objects"].items():
            at = np.mean([g["pos"] for g in t["geoms"]], axis=0)
            at = frame[:3, :3] @ at + frame[:3, 3]
            near += [(float(np.linalg.norm(at - b["pos"])), name, b["name"]) for b in bodies]  # fmt: skip
        for far, name, body in sorted(near):
            if far <= MATCH and name not in pairs and body in left:
                pairs[name] = left.pop(body)
        missed = [name for name in truth["objects"] if name not in pairs]
    out = [
        {"object": name, "body": b["name"], **_against(b, truth["objects"][name], frame), "approximate": truth["objects"][name]["approximate"]}
        for name, b in pairs.items()
    ]  # fmt: skip
    return {"matched_by": "name" if named else "place", "objects": out, "missed": missed, "unmatched": sorted(left)}  # fmt: skip


# ---------------------------------------------------------------------------
# The job


@dataclass(frozen=True)
class Options:
    name: str = "reconstructed"
    fixed: tuple[str, ...] = ()
    density: float | None = None
    friction: float | None = None
    mass: dict[str, float] = field(default_factory=dict)
    largest: float = LARGEST


def _round(values, digits: int = 5) -> list[float]:
    return [round(float(v), digits) + 0.0 for v in values]


def _views_block(views: Views) -> dict:
    return {
        "sha256": views.sha256,
        "cameras": [v.name for v in views.views],
        "depth_from": views.depth_from,
        "ids_from": views.ids_from,
        **({"source": views.source} if views.source is not None else {}),
    }


def _constants() -> dict:
    """The thresholds an account was made with."""
    return {
        "support": {"tilt_deg": sight.SUPPORT_TILT, "off": sight.SUPPORT_TOL, "share": sight.SUPPORT_SHARE, "spread": sight.SUPPORT_SPREAD, "around": sight.SUPPORT_AROUND},
        "groups": {"low": sight.LOW, "above": sight.ABOVE, "jump": sight.JUMP, "slant": sight.SLANT, "same_spot": sight.SAME_SPOT, "fewest_pixels": FEWEST},
        "masks": {"rim": sight.RIM, "piece": sight.PIECE},
        "fit": {"truncate": fit.TRUNCATE, "front": fit.FRONT, "margin": list(fit.MARGIN)},
        "open": {"by": fit.OPEN, "pixels": list(fit.OPEN_PIXELS), "front": fit.OPEN_FRONT},
        "stands": {"into": INTO, "under": UNDER, "hovers": HOVER, "worse": WORSE},
        "apart": APART,
        "within": WITHIN,
        "good": dict(GOOD),
    }  # fmt: skip


def _groups(s: Sight, views: Views) -> tuple[list[Group], dict | None]:
    if s.ids is None:
        return sight.found(s)
    return sight.named(s, views.objects, drawn=views.ids_from != "simulator"), None


def _pixels_rgb(views: Views, step: int) -> np.ndarray | None:
    """The views' colours in the order of a sight's pixels, -1 where a view has none."""
    if all(v.rgb is None for v in views.views):
        return None
    out = []
    for v in views.views:
        rows, cols = np.arange(0, v.depth.shape[0], step), np.arange(0, v.depth.shape[1], step)  # fmt: skip
        r, c = (g.ravel() for g in np.meshgrid(rows, cols, indexing="ij"))
        out.append(v.rgb[r, c].astype(np.int16) if v.rgb is not None else np.full((len(r), 3), -1, np.int16))  # fmt: skip
    return np.concatenate(out)


def reconstruct(views: Views, options: Options) -> tuple[bytes, dict]:
    """The views as a scene: the spec's text and the account; ViewsError when there is nothing to make one of."""
    s = sight.sight(views)
    normal, height, support = sight.support(s, views.up)
    frame = sight.level(normal, height)
    s = s.moved(frame)
    groups, specks = _groups(s, views)
    bodies, left = bodies_of(s, groups, options.largest)
    if not bodies:
        why = "; ".join(f"{g['name'] or 'a group'} ({g['pixels']} pixels): {g['why']}" for g in left)  # fmt: skip
        raise ViewsError(
            f"the views show nothing to reconstruct: {why or 'no pixel stands above the support'}"
        )
    source = {b.name: b.group.name for b in bodies}
    known = {*source, *(n for n in source.values() if n is not None)}
    for name in (*options.fixed, *options.mass):
        if name not in known:
            raise ValueError(
                f"{name} is not one of the objects: {', '.join(sorted(known))}"
            )
    held = {n for n, f in zip(views.objects, views.fixed) if f} | set(options.fixed)
    for b in sorted(bodies, key=lambda b: b.fit.p[fit.BASE]):
        _tidy(b)
        b.fixed = b.fixed or bool(held & {b.name, b.group.name})
    solid = _all(bodies)
    reach = solid.bound()[:, None]
    middle = np.round(((solid.pos - reach).min(0) + (solid.pos + reach).max(0)) / 2, 4)
    middle[2] = 0.0
    shift = np.eye(4)
    shift[:3, 3] = -middle
    s, frame = s.moved(shift), shift @ frame
    for b in bodies:
        p = b.fit.p.copy()
        p[:2] = np.round(p[:2] - middle[:2], 6)
        b.fit = replace(b.fit, p=p)
    overlaps = _part(bodies)
    rgb = _pixels_rgb(views, s.step)
    written = []
    for b in bodies:
        mass = options.mass.get(b.name, options.mass.get(b.group.name))
        material = {"mass": mass} if mass is not None else {"density": base.DEFAULT_DENSITY if options.density is None else options.density}  # fmt: skip
        material["friction"] = base.DEFAULT_FRICTION if options.friction is None else options.friction  # fmt: skip
        written.append(_spec_body(b, _colour(rgb, b.group.pixels), material))
    scene = base.validate(
        {
            "version": base.FORMAT,
            "name": options.name,
            "description": f"Reconstructed from {len(views.views)} depth view{'s' * (len(views.views) > 1)}.",
            "world": {"size": _world(bodies)},
            "bodies": written,
        }
    )
    text = (json.dumps(scene.spec, indent=2) + "\n").encode("utf-8")
    solid, owner, _ = _solids_of(scene)
    seen = cast(s, solid, owner)
    objects = []
    for k, (b, w) in enumerate(zip(bodies, scene.bodies)):
        geom = w["geoms"][0]
        objects.append(
            {
                "name": b.name,
                "object": b.group.name,
                "form": b.fit.form.label,
                "sizes": {key: geom[key] for key in base.GEOMS[geom["type"]]},
                "pos": w["pos"],
                "yaw_deg": round(math.degrees(b.fit.p[fit.YAW]), 2),
                "on": b.on,
                "hovers": b.hovers,
                "fixed": b.fixed,
                "open": b.open,
                "assumed": {
                    **{f"size_{axis}": how for axis, how in b.assumed.items()},
                    **{key: geom[key] for key in ("mass", "density", "friction") if key in geom},
                },
                "misfit": round(b.fit.misfit, 6),
                "runner_up": {"form": b.runner_up.form.label, "misfit": round(b.runner_up.misfit, 6)},
                "pixels": len(b.group.pixels),
                "views": [views.views[v].name for v in b.group.views],
                "moved_apart": _round(b.apart),
                **_object_check(s, seen, b.group.pixels, k),
            }
        )  # fmt: skip
    account = {
        "format": FORMAT,
        "fitted": True,
        "views": _views_block(views),
        "every_nth_pixel": s.step,
        "spec": {"file": "spec.json", "sha256": hashlib.sha256(text).hexdigest()},
        "support": support,
        "scene_from_source": [_round(row, 9) for row in frame],
        "objects": objects,
        "left_out": _placed(left, views, middle),
        **({"specks": specks} if specks is not None else {}),
        "overlaps": overlaps,
        "check": _scene_check(s, seen, scene.world),
    }
    if views.truth is not None:
        by_name = {b.group.name: b.name for b in bodies if b.group.name is not None}
        account["fidelity"] = fidelity(scene.bodies, by_name if views.objects else {}, views.truth, frame)  # fmt: skip
    return text, account


def _placed(left: list[dict], views: Views, middle: np.ndarray) -> list[dict]:
    """The groups left out, with their places in the scene's frame."""
    out = []
    for g in left:
        g = {**g, "views": [views.views[v].name for v in g["views"]]}
        if "at" in g:
            g |= {"at": _round(g["at"] - middle, 3), "size": _round(g["size"], 3)}
        out.append(g)
    return out


def score(views: Views, scene: base.Scene, frame: np.ndarray, largest: float) -> dict:
    """A scene somebody else wrote against the views; ``frame`` maps their points into the scene's."""
    s = sight.sight(views).moved(frame)
    groups, specks = _groups(s, views)
    solid, owner, names = _solids_of(scene)
    seen = cast(s, solid, owner)
    objects, left, taken = [], [], set()
    for group in groups:
        reason = _why_not(s, group, largest) if group.name is None else None
        if reason:
            left.append(_left(group, *reason))
            continue
        body = None
        if group.name is not None and _legal(group.name, set()) in names:
            body = names.index(_legal(group.name, set()))
        elif group.name is None:
            # The body most of its pixels meet.
            met = seen.body[group.pixels]
            met = met[met >= 0]
            body = int(np.bincount(met).argmax()) if len(met) else None
        if body is not None:
            taken.add(names[body])
        objects.append(
            {
                "object": group.name,
                "name": names[body] if body is not None else None,
                "pixels": len(group.pixels),
                "views": [views.views[v].name for v in group.views],
                **_object_check(s, seen, group.pixels, body),
            }
        )
    others = []
    for k, name in enumerate(names):
        if name not in taken:
            check = _object_check(s, seen, np.zeros(0, dtype=int), k)
            others.append({"name": name, "pixels": int(((seen.body == k) & (s.seen > 0)).sum()), "overreach": check["overreach"]})  # fmt: skip
    return {
        "format": FORMAT,
        "fitted": False,
        "views": _views_block(views),
        "every_nth_pixel": s.step,
        "scene_from_source": [_round(row, 9) for row in frame],
        "objects": objects,
        "left_out": _placed(left, views, np.zeros(3)),
        **({"specks": specks} if specks is not None else {}),
        "bodies_of_no_object": others,
        "check": _scene_check(s, seen, scene.world),
    }


def _frame_of(path: str | None) -> np.ndarray:
    if path is None:
        return np.eye(4)
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))["scene_from_source"]
        frame = np.array(value, dtype=np.float64)
        good = frame.shape == (4, 4) and np.isfinite(frame).all() and np.abs(frame[:3, :3] @ frame[:3, :3].T - np.eye(3)).max() < 1e-3  # fmt: skip
    except (ValueError, KeyError, TypeError):
        good = False
    if not good:
        raise ValueError(f"--frame: {path} is not a reconstruction's account")
    return frame


def _options(args) -> Options:
    mass = {}
    for text in args.mass or []:
        name, _, kg = text.rpartition("=")
        try:
            value = float(kg) if name else None
        except ValueError:
            value = None
        if value is None:
            raise ValueError(f"--mass {text!r} is not <name>=<kg>")
        mass[name] = base._number(value, f"--mass {name}", *base.MASS)
    for key, bounds in (("density", base.DENSITY), ("friction", base.FRICTION), ("largest", (0.05, 5.0))):  # fmt: skip
        if getattr(args, key) is not None:
            base._number(getattr(args, key), f"--{key}", *bounds)
    name = base._name(args.name or Options.name, "--name")
    fixed = tuple(n.strip() for n in args.fixed.split(",")) if args.fixed else ()
    return Options(name, fixed, args.density, args.friction, mass, args.largest)


def run(args) -> dict:
    try:
        options = _options(args)
    except base.SpecError as e:
        # The caller's words are checked by the spec's rules, and are no spec that is refused.
        raise ValueError(str(e)) from None
    given = ["name", "fixed", "density", "friction", "mass"] if args.spec else ["frame"]
    for key in given:
        if getattr(args, key) is not None:
            raise ValueError(
                f"--{key} is for {'a reconstruction' if args.spec else 'a scene that is scored'}: "
                f"it does not go {'with' if args.spec else 'without'} --spec"
            )
    out = Path(args.out)
    if (out / "reconstruction.json").exists():
        raise ValueError(
            f"{out / 'reconstruction.json'} already exists: a reconstruction never overwrites another's"
        )
    views = load(args.views)
    if args.spec:
        raw = Path(args.spec).read_bytes()
        account = score(views, base.load(raw), _frame_of(args.frame), options.largest)
        account["spec"] = {"file": Path(args.spec).name, "sha256": hashlib.sha256(raw).hexdigest()}  # fmt: skip
        text = None
    else:
        text, account = reconstruct(views, options)
        account["options"] = {
            "name": options.name,
            "fixed": list(options.fixed),
            "density": options.density,
            "friction": options.friction,
            "mass": options.mass,
            "largest": options.largest,
        }
    account["constants"] = _constants()
    out.mkdir(parents=True, exist_ok=True)
    if text is not None:
        (out / "spec.json").write_bytes(text)
    (out / "reconstruction.json").write_text(json.dumps(account, indent=2) + "\n", encoding="utf-8")  # fmt: skip
    return account


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--views", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name")
    ap.add_argument("--fixed")
    ap.add_argument("--density", type=float)
    ap.add_argument("--friction", type=float)
    ap.add_argument("--mass", action="append", metavar="NAME=KG")
    ap.add_argument("--largest", type=float, default=LARGEST)
    ap.add_argument("--spec")
    ap.add_argument("--frame")
    args = ap.parse_args(argv)
    try:
        run(args)
    except (ViewsError, base.SpecError) as e:
        print(f"scenes.reconstruct: {e}", file=sys.stderr)
        return EXIT_REFUSED
    except (ValueError, OSError) as e:
        print(f"scenes.reconstruct: {e}", file=sys.stderr)
        return 1
    print(Path(args.out) / "reconstruction.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
