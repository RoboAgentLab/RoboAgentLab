"""The asset spec (``infra/gen_asset``): one articulated object as a JSON object, and its validation.

    {
      "version": 1,
      "name": "cabinet",
      "description": "A cabinet with one hinged door.",
      "mount": "standing",
      "links": [
        {"name": "case", "geoms": [{"type": "box", "size": [0.4, 0.3, 0.02], "pos": [0, 0, 0.01]}, ...]},
        {"name": "door", "geoms": [{"type": "box", "size": [0.39, 0.015, 0.45], "pos": [0.195, 0, 0], "mass": 1.5}]}
      ],
      "joints": [
        {"name": "hinge", "parent": "case", "child": "door", "type": "hinge", "axis": [0, 0, 1],
         "origin": [-0.195, -0.165, 0.25], "range": [-1.6, 0], "rest": 0, "damping": 0.2, "friction_loss": 0.05}
      ],
      "prior": {"mass": [5, 20], "size": [[0.3, 0.2, 0.4], [0.5, 0.4, 0.6]]}
    }

A link is a rigid part of one to :data:`spec.MAX_GEOMS` primitive geoms, each written and checked as
a scene body's geom is (``spec.py``): whole dimensions in metres, a pose in the link's frame, a
``mass`` or a ``density``. A joint hangs its ``child`` on its ``parent``: the child's frame has its
origin at ``origin`` in the parent's frame and the parent's orientation when the joint is at 0. A
``hinge`` turns the child about ``axis`` through that origin (radians, right-handed); a ``slide``
moves it along ``axis`` (metres). ``range`` is ``[low, high]``, and ``rest`` (0 when left out) the
position the asset is made in. The links and joints are exactly one tree: every link but one, the
root, is the child of one joint. ``mount`` says what the root stands on: ``standing`` is free on the
ground, ``mounted`` is fixed to the world.

``prior`` is what the asset's writer expects of it, and the checks (``asset_check.py``) hold the
compiled asset to it: ``mass`` the whole mass in kg as ``[low, high]``, ``size`` the lowest and the
highest extent along x, y and z at rest. Either may be left out.

Validation is as strict as a scene's, since a spec is the only thing of a model's that reaches the
simulator: an unknown key, a duplicate name or key, a number that is not finite or outside its
bounds, a joint that names no link, a link with two parents, a cycle, a link no joint reaches, an
axis of no length, a range that is empty and a rest outside it are each refused with the field
named. :func:`load` reads a text and :func:`validate` a parsed object; both return an
:class:`Asset`, the normal form the compiler takes, or raise ``spec.SpecError``.

A spec whose ``version`` is 2 may hold mesh files of an asset store, and is ``asset_record.py``'s to read.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from pi_embodied_services.scenes import spec as base
from pi_embodied_services.scenes.asset_store import AssetStore
from pi_embodied_services.scenes.spec import SpecError

#: The asset format this module reads (the spec's ``version``).
FORMAT = 1
#: The longest asset spec taken by itself (a scene that holds assets has the scene's limit).
ASSET_BYTES = 64 << 10
MAX_LINKS = 12
MOUNTS = ("standing", "mounted")
#: Bounds (inclusive) of a joint's numbers, by type where the unit differs: radians for a hinge,
#: metres for a slide. Damping is N m s/rad or N s/m, friction loss N m or N.
JOINTS = {"hinge": (-math.pi, math.pi), "slide": (-2.0, 2.0)}
DAMPING = (0.0, 1000.0)
FRICTION_LOSS = (0.0, 1000.0)
DEFAULT_DAMPING = 0.1
DEFAULT_FRICTION_LOSS = 0.0
#: The shortest axis taken: it is normalised, and one shorter than this has no direction to speak of.
MIN_AXIS = 1e-3


@dataclass(frozen=True)
class Asset:
    """A validated asset in normal form: what :func:`validate` returns and the compiler takes."""

    spec: dict
    #: The digests of the store's files it is made of; none for an asset of primitive shapes.
    files: tuple[str, ...] = ()

    @property
    def name(self) -> str:
        return self.spec["name"]

    @property
    def standing(self) -> bool:
        return self.spec["mount"] == "standing"


def _pair(value, where: str, low: float, high: float) -> list[float]:
    """``[low, high]`` with the first below the second."""
    out = base._vector(value, where, 2, low, high)
    if not out[0] < out[1]:
        raise SpecError(
            f"{where} is empty: its low end {out[0]:g} is not below its high end {out[1]:g}"
        )
    return out


def _names(items: list[dict], where: str) -> dict[str, int]:
    seen: dict[str, int] = {}
    for i, item in enumerate(items):
        if item["name"] in seen:
            raise SpecError(f"{where}[{i}].name {item['name']} is used twice")
        seen[item["name"]] = i
    return seen


def _link(value, where: str) -> dict:
    base._object(value, where, ("name", "geoms"), ())
    geoms = value["geoms"]
    if not isinstance(geoms, list) or not 1 <= len(geoms) <= base.MAX_GEOMS:
        raise SpecError(f"{where}.geoms must be a list of 1 to {base.MAX_GEOMS} geoms")
    return {
        "name": base._name(value["name"], f"{where}.name"),
        "geoms": [base._geom(g, f"{where}.geoms[{i}]") for i, g in enumerate(geoms)],
    }


def _joint(value, where: str, bounds: dict = JOINTS) -> dict:
    base._object(
        value,
        where,
        ("name", "parent", "child", "type", "axis", "origin", "range"),
        ("rest", "damping", "friction_loss"),
    )
    kind = value["type"]
    if not isinstance(kind, str) or kind not in JOINTS:
        raise SpecError(f"{where}.type must be one of {', '.join(JOINTS)}")
    axis = base._vector(value["axis"], f"{where}.axis", 3, -1.0, 1.0)
    length = math.sqrt(sum(c * c for c in axis))
    if length < MIN_AXIS:
        raise SpecError(f"{where}.axis has no direction: its length is {length:g}")
    span = _pair(value["range"], f"{where}.range", *bounds[kind])
    rest = base._number(value.get("rest", 0.0), f"{where}.rest", *bounds[kind])
    if not span[0] <= rest <= span[1]:
        raise SpecError(
            f"{where}.rest {rest:g} is outside the joint's range [{span[0]:g}, {span[1]:g}]"
        )
    return {
        "name": base._name(value["name"], f"{where}.name"),
        "parent": base._name(value["parent"], f"{where}.parent"),
        "child": base._name(value["child"], f"{where}.child"),
        "type": kind,
        "axis": [c / length + 0.0 for c in axis],
        "origin": base._vector(value["origin"], f"{where}.origin", 3, -10.0, 10.0),
        "range": span,
        "rest": rest,
        "damping": base._number(
            value.get("damping", DEFAULT_DAMPING), f"{where}.damping", *DAMPING
        ),
        "friction_loss": base._number(
            value.get("friction_loss", DEFAULT_FRICTION_LOSS),
            f"{where}.friction_loss",
            *FRICTION_LOSS,
        ),
    }


def _tree(links: list[dict], joints: list[dict], at: str) -> None:
    """SpecError unless the joints make one tree of the links."""
    known = {link["name"] for link in links}
    parent: dict[str, int] = {}
    for i, joint in enumerate(joints):
        for end in ("parent", "child"):
            if joint[end] not in known:
                raise SpecError(
                    f"{at}joints[{i}].{end} {joint[end]} is not one of the links"
                )
        if joint["child"] in parent:
            raise SpecError(
                f"{at}joints[{i}].child {joint['child']} already hangs on joints[{parent[joint['child']]}]: "
                "a link has one parent"
            )
        parent[joint["child"]] = i
    roots = [link["name"] for link in links if link["name"] not in parent]
    if len(roots) > 1:
        raise SpecError(
            f"{at}links {', '.join(roots)} are the child of no joint: exactly one link is the root"
        )
    # With one parent each and one root at most, a link the root does not reach is on a cycle or below one.
    reached, front = set(roots), list(roots)
    while front:
        at_link = front.pop()
        for joint in joints:
            if joint["parent"] == at_link:
                reached.add(joint["child"])
                front.append(joint["child"])
    lost = [link["name"] for link in links if link["name"] not in reached]
    if lost:
        raise SpecError(f"{at}joints make a cycle of the links {', '.join(lost)}")


def _prior(value, where: str) -> dict:
    base._object(value, where, (), ("mass", "size"))
    out: dict = {}
    if "mass" in value:
        out["mass"] = _pair(value["mass"], f"{where}.mass", *base.MASS)
    if "size" in value:
        size = value["size"]
        if not isinstance(size, list) or len(size) != 2:
            raise SpecError(
                f"{where}.size must be the lowest and the highest size: two lists of 3 numbers"
            )
        low, high = (
            base._vector(s, f"{where}.size[{i}]", 3, 0.0, 20.0)
            for i, s in enumerate(size)
        )
        for k in range(3):
            if not low[k] < high[k]:
                raise SpecError(
                    f"{where}.size is empty along {'xyz'[k]}: {low[k]:g} is not below {high[k]:g}"
                )
        out["size"] = [low, high]
    return out


def validate(value, at: str = "", store: AssetStore | None = None) -> Asset:
    """The spec ``value`` (a parsed JSON object) in normal form; SpecError when it is refused.
    ``at`` goes before every field's name: an asset inside a scene is ``assets[0].spec.``. ``store`` holds the
    files a spec of the second format names."""
    from pi_embodied_services.scenes import asset_record

    if asset_record.is_one(value):
        spec, files = asset_record.validate(value, at, store)
        return Asset(spec, tuple(files))
    base._object(
        value,
        at.rstrip(".") or "the spec",
        ("version", "name", "mount", "links", "joints"),
        ("description", "prior"),
    )
    version = value["version"]
    if isinstance(version, bool) or not isinstance(version, int) or version != FORMAT:
        raise SpecError(
            f"{at}version must be {FORMAT}, or {asset_record.FORMAT} for an asset with mesh files"
        )
    mount = value["mount"]
    if not isinstance(mount, str) or mount not in MOUNTS:
        raise SpecError(f"{at}mount must be one of {', '.join(MOUNTS)}")
    links, joints = value["links"], value["joints"]
    if not isinstance(links, list) or not 2 <= len(links) <= MAX_LINKS:
        raise SpecError(f"{at}links must be a list of 2 to {MAX_LINKS} links")
    if not isinstance(joints, list) or not 1 <= len(joints) < MAX_LINKS:
        raise SpecError(f"{at}joints must be a list of 1 to {MAX_LINKS - 1} joints")
    out = {
        "version": FORMAT,
        "name": base._name(value["name"], f"{at}name"),
        "description": base._text(value.get("description", ""), f"{at}description"),
        "mount": mount,
        "links": [_link(v, f"{at}links[{i}]") for i, v in enumerate(links)],
        "joints": [_joint(v, f"{at}joints[{i}]") for i, v in enumerate(joints)],
        "prior": _prior(value.get("prior", {}), f"{at}prior"),
    }
    _names(out["links"], f"{at}links")
    _names(out["joints"], f"{at}joints")
    _tree(out["links"], out["joints"], at)
    return Asset(out)


def load(text: str | bytes, store: AssetStore | None = None) -> Asset:
    """A spec's text (UTF-8 JSON, at most :data:`ASSET_BYTES`, or ``asset_record.RECORD_BYTES`` for the second
    format) as an :class:`Asset`; SpecError otherwise."""
    from pi_embodied_services.scenes import asset_record

    value = base.parse(text, asset_record.RECORD_BYTES)
    if not asset_record.is_one(value):
        value = base.parse(text, ASSET_BYTES)
    return validate(value, store=store)


def fetch(digest, where: str, store: AssetStore | None) -> Asset:
    """The asset a store keeps under a digest; its files are the record's own and the record itself."""
    from pi_embodied_services.scenes import asset_record

    if store is None:
        raise SpecError(f"{where} is a file of the asset store, and no store was named")
    raw = store.get(digest, asset_record.RECORD_BYTES, where)
    value = base.parse(raw, asset_record.RECORD_BYTES)
    asset = validate(value, f"{where}: ", store)
    return Asset(asset.spec, tuple(sorted({digest, *asset.files})))


# ---------------------------------------------------------------------------
# The tree at rest


def root_of(asset: dict) -> str:
    """The name of the one link no joint carries."""
    children = {joint["child"] for joint in asset["joints"]}
    return next(l["name"] for l in asset["links"] if l["name"] not in children)  # noqa: E741


def walk(
    asset: dict, name: str | None = None, joint: dict | None = None, depth: int = 0
):
    """Each link of a normal-form asset as ``(link, joint that carries it or None, depth)``, parents
    first and children in the joints' order: the order the compiler nests them in."""
    name = root_of(asset) if name is None else name
    yield next(link for link in asset["links"] if link["name"] == name), joint, depth
    for j in asset["joints"]:
        if j["parent"] == name:
            yield from walk(asset, j["child"], j, depth + 1)


def joint_pose(joint: dict) -> tuple[list[float], list[float]]:
    """The child's frame in its parent's with the joint at rest, as a position and a quaternion."""
    if "quat" in joint:
        # The second format: the child's frame is turned against its parent's, and the axis with it.
        if joint["type"] == "fixed":
            return list(joint["origin"]), list(joint["quat"])
        plain = {k: v for k, v in joint.items() if k != "quat"}
        along, turn = joint_pose({**plain, "origin": [0.0, 0.0, 0.0]})
        rows = base._matrix(joint["quat"])
        pos = [o + sum(rows[i][k] * along[k] for k in range(3)) for i, o in enumerate(joint["origin"])]  # fmt: skip
        return [p + 0.0 for p in pos], list(base._mul(joint["quat"], turn))
    if joint["type"] == "slide":
        pos = [o + a * joint["rest"] for o, a in zip(joint["origin"], joint["axis"])]
        return [p + 0.0 for p in pos], list(base.IDENTITY)
    half = joint["rest"] / 2
    turned = [a * math.sin(half) + 0.0 for a in joint["axis"]]
    return list(joint["origin"]), [math.cos(half), *turned]


def frames(asset: dict, pos=(0.0, 0.0, 0.0), quat=base.IDENTITY) -> dict[str, dict]:
    """Where each link's frame is with the asset at rest and its root at ``pos`` and ``quat``, parents first."""
    at: dict[str, dict] = {}
    for link, joint, _ in walk(asset):
        if joint is None:
            frame = {"pos": list(pos), "quat": list(quat)}
        else:
            parent = at[joint["parent"]]
            local, turn = joint_pose(joint)
            rows = base._matrix(parent["quat"])
            frame = {
                "pos": [
                    parent["pos"][i] + sum(rows[i][k] * local[k] for k in range(3))
                    for i in range(3)
                ],
                "quat": list(base._mul(parent["quat"], turn)),
            }
        at[link["name"]] = frame
    return at


def rest_boxes(asset: dict, pos=(0.0, 0.0, 0.0), quat=base.IDENTITY):
    """Every geom's axis-aligned box with the asset at rest and its root at ``pos`` and ``quat``, as
    ``(link name, geom index, low, high)``."""
    links = {link["name"]: link for link in asset["links"]}
    for name, frame in frames(asset, pos, quat).items():
        for i, geom in enumerate(links[name]["geoms"]):
            low, high = base.world_box(frame, geom)
            yield name, i, low, high


def extent(asset: dict) -> tuple[list[float], list[float]]:
    """The whole asset's axis-aligned box at rest, in its root's frame."""
    boxes = list(rest_boxes(asset))
    return (
        [min(b[2][k] for b in boxes) for k in range(3)],
        [max(b[3][k] for b in boxes) for k in range(3)],
    )
