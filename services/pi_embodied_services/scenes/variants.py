"""Many scenes from one description, by a seed (``infra/gen_scene``).

    python -m pi_embodied_services.scenes.variants --spec template.json --out <dir> [--count 1] [--seed 0]
        [--store <dir>] [--timeout <s>]

A template is a scene spec of version 2 (``spec.py``) with one key more, ``variants``:

    "variants": {
      "tries": 20,
      "set": [
        {"at": "bodies/cup/geoms/0/mass", "uniform": [0.1, 0.3]},
        {"at": "bodies/cup/geoms/0/rgba", "choice": [[1, 0, 0, 1], [0, 0, 1, 1]]},
        {"at": ["bodies/cup/scale", "assets/tray/scale"], "uniform": [0.9, 1.1]},
        {"at": "assets/tray/asset", "choice": ["<SHA-256>", "<SHA-256>"]},
        {"at": "cameras/front/pos", "uniform": [[0.9, -0.1, 1.0], [1.1, 0.1, 1.2]]},
        {"at": "cameras/front/size/0", "integer": [320, 640]}
      ],
      "scatter": [
        {"name": "tray", "on": "table", "yaw": [-0.3, 0.3], "clearance": 0.01},
        {"name": "cup", "in": "tray", "region": [[-0.1, -0.05], [0.1, 0.05]]},
        {"name": "ball", "box": [[-0.5, -0.5, 1.0], [0.5, 0.5, 1.4]], "turn": "any"},
        {"name": "sofa", "room": "living", "against": "wall"},
        {"name": "picture", "room": "living", "against": "wall", "height": [1.4, 1.6]}
      ]
    }

``set`` draws a value and writes it where ``at`` says, or in each of several places the same: ``uniform`` between two
numbers, or two lists of them of one length; ``integer`` a whole number from the first to the last; ``choice`` one of a
list, whatever it holds. ``at`` is a way into the spec by its keys, a thing of a list by its ``name`` and what has none
by its number. The last key may be one the spec leaves out. A name, the version and the variants themselves are not
set. One way is no key: ``scale`` of a body or an asset makes it as many times as large, with everything in it: the
sizes and offsets of its shapes, its joints' places and the ways of its slides, and what is given as a mass by the third
power, so that its density stays (an asset named by its SHA-256 is thereby written into the spec whole).

``scatter`` draws where a thing is, which then has neither ``pos`` nor ``place`` in the spec: ``on`` a support (or the
``world``'s ground) or ``in`` a thing, at a point of ``region`` along that one's own x and y (all of it when left
out) and turned by ``yaw`` (any when left out); or in a ``box`` of the world, there also with ``"turn": "any"``. What
has a place on the thing goes with it. In a ``room`` of the scene's floor plan (``rooms.py``) a thing is on its floor, at
a point of ``region`` about the room's middle, or ``against`` a wall of it: then its own -y side is at the wall and its
front, +y, to the room, and with ``height`` it hangs there, that high, when it is fixed. In a scene with rooms nothing
is put in front of a door or a window. A pose is drawn anew when the thing would reach out of the world, stand
partly beside its support, or be nearer than ``clearance`` (0.005 m) to something other than that
(``layout.scatter``). Things are placed in this order, but a support before what stands on it.

A variant is what is left without the block: a spec like any other, whose file has a SHA-256 of its own. It is
validated here, and drawn anew as a whole, at most ``tries`` times, when it is refused, when a thing fits nowhere, or
when two things are in each other by more than an audit allows, or when ``rooms.look`` finds something. Every number of variant ``k`` is a function of the
seed, ``k``, the draw, and the ``at`` or the name it is drawn for: not of the other variants, and not of
what else the block draws.

``<dir>`` gets ``template.json`` (the bytes as they were given), ``specs/00000.json`` and on, and, last,
``index.json``: the template's digest, the seed, and for each variant its file, its SHA-256, the number of
draws it took, what was drawn, and ``same_as``, an earlier variant with the same bytes. ``specs`` is a folder
of proposals as ``gen-scene.mjs`` takes one.

Exit 0; 4 when the template is refused or some variant has no draw that is a scene (nothing is written; the reason
is the last line of stderr); 1 on anything else.
"""

from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import math
import random
import sys
from pathlib import Path

from pi_embodied_services.scenes import asset_record, layout, rooms
from pi_embodied_services.scenes import spec as base
from pi_embodied_services.scenes.asset_store import AssetStore
from pi_embodied_services.scenes.audit import PENETRATION
from pi_embodied_services.scenes.spec import SPEC_BYTES, WIDE, Scene, SpecError

FORMAT = 1
MAX_COUNT = 10_000
MAX_SEED = 2**53 - 1
MAX_SET = 64
MAX_AT = 16
MAX_CHOICE = 256
TRIES = 20
MAX_TRIES = 1000
CLEARANCE = 0.005
#: How many times as large a thing may be made.
SCALE = (0.01, 100.0)
LISTS = ("bodies", "assets", "cameras", "lights")
KINDS = ("uniform", "integer", "choice")
#: Numbers a spec has no use for beyond this.
FAR = 1e6


def _whole(value, where: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise SpecError(f"{where} must be a whole number in [{low}, {high}]")
    return value


def _ordered(low, high, where: str) -> None:
    if not low <= high:
        raise SpecError(f"{where} is empty: {low:g} is not up to {high:g}")


def _range(value, where: str):
    """Two numbers, or two lists of as many numbers, the first no greater than the second."""
    if not isinstance(value, list) or len(value) != 2:
        raise SpecError(f"{where} must be the lowest and the highest: two numbers, or two lists of numbers")  # fmt: skip
    if not isinstance(value[0], list) and not isinstance(value[1], list):
        low, high = (base._number(v, f"{where}[{i}]", -FAR, FAR) for i, v in enumerate(value))  # fmt: skip
        _ordered(low, high, where)
        return [low, high]
    n = len(value[0]) if isinstance(value[0], list) else 0
    if not 1 <= n <= 16:
        raise SpecError(f"{where} must be two numbers, or two lists of 1 to 16 numbers")
    low, high = (base._vector(v, f"{where}[{i}]", n, -FAR, FAR) for i, v in enumerate(value))  # fmt: skip
    for a, b in zip(low, high):
        _ordered(a, b, where)
    return [low, high]


def _dimension(value, where: str) -> dict:
    base._object(value, where, ("at",), KINDS)
    kinds = [k for k in KINDS if k in value]
    if len(kinds) != 1:
        raise SpecError(f"{where} needs one of {', '.join(KINDS)}")
    ways = value["at"] if isinstance(value["at"], list) else [value["at"]]
    if not 1 <= len(ways) <= MAX_AT or not all(isinstance(w, str) and len(w) <= 200 for w in ways):  # fmt: skip
        raise SpecError(f"{where}.at must be a way into the spec, or a list of 1 to {MAX_AT}")  # fmt: skip
    kind, given = kinds[0], value[kinds[0]]
    if kind == "uniform":
        given = _range(given, f"{where}.uniform")
    elif kind == "integer":
        if not isinstance(given, list) or len(given) != 2:
            raise SpecError(f"{where}.integer must be the first and the last whole number")  # fmt: skip
        given = [_whole(v, f"{where}.integer[{i}]", -int(FAR), int(FAR)) for i, v in enumerate(given)]  # fmt: skip
        _ordered(*given, f"{where}.integer")
    elif not isinstance(given, list) or not 1 <= len(given) <= MAX_CHOICE:
        raise SpecError(f"{where}.choice must be a list of 1 to {MAX_CHOICE} values")
    return {"at": ways, "kind": kind, "of": given}


def _want(value, where: str) -> layout.Want:
    base._object(value, where, ("name",), ("on", "in", "box", "room", "part", "region", "yaw", "turn", "clearance", "against", "height"))  # fmt: skip
    how = [k for k in ("on", "in", "box", "room") if k in value]
    if len(how) != 1:
        raise SpecError(f"{where} needs one of on, in and box, or a room")
    how = how[0]
    parent = part = region = None
    yaw = [-math.pi, math.pi]
    if "yaw" in value:
        yaw = _range(value["yaw"], f"{where}.yaw")
        if not isinstance(yaw[0], float) or max(map(abs, yaw)) > 2 * math.pi:
            raise SpecError(f"{where}.yaw must be two numbers in [-2 pi, 2 pi]")
    height = None
    if ("against" in value and how != "room") or ("height" in value and "against" not in value):  # fmt: skip
        raise SpecError(f"{where}: against is for a room, and height for what is against its wall")  # fmt: skip
    if how == "room":
        parent = base._name(value["room"], f"{where}.room")
        if "part" in value or "turn" in value:
            raise SpecError(f"{where} is in a room: it has no part and no turn")
        if "against" in value:
            if value["against"] != "wall" or "yaw" in value or "region" in value:
                raise SpecError(f'{where}.against is "wall", and then there is no yaw and no region')  # fmt: skip
            how = "wall"
        if "height" in value:
            height = _range(value["height"], f"{where}.height")
            if not isinstance(height[0], float):
                raise SpecError(f"{where}.height must be two numbers")
    if how == "wall":
        pass
    elif how == "box":
        if "part" in value or "region" in value:
            raise SpecError(f"{where} is in a box: it has no part and no region")
        region = _range(value["box"], f"{where}.box")
        if not isinstance(region[0], list) or len(region[0]) != 3:
            raise SpecError(f"{where}.box must be two corners, each x, y and z")
        if "turn" in value:
            if value["turn"] != "any" or "yaw" in value:
                raise SpecError(f'{where}.turn is "any", and then there is no yaw')
            yaw = None
    else:
        if "turn" in value:
            raise SpecError(f"{where}.turn is for a box: on a support a thing is turned by yaw")  # fmt: skip
        if how != "room":
            # The same checks a place of the spec gets.
            place = base._place({how: value[how], **({"part": value["part"]} if "part" in value else {})}, where)  # fmt: skip
            parent, part = place["parent"], place["part"]
        if "region" in value:
            region = _range(value["region"], f"{where}.region")
            if not isinstance(region[0], list) or len(region[0]) != 2:
                raise SpecError(f"{where}.region must be two corners, each x and y")
    clearance = base._number(value.get("clearance", CLEARANCE), f"{where}.clearance", 0.0, 1.0)  # fmt: skip
    return layout.Want(base._name(value["name"], f"{where}.name"), how, parent, part, region, yaw, clearance, height)  # fmt: skip


def read_block(value) -> dict:
    """The ``variants`` block of a template, checked."""
    base._object(value, "variants", (), ("tries", "set", "scatter"))
    given, scattered = value.get("set", []), value.get("scatter", [])
    if not isinstance(given, list) or len(given) > MAX_SET:
        raise SpecError(f"variants.set must be a list of at most {MAX_SET} dimensions")
    if not isinstance(scattered, list) or len(scattered) > base.MAX_BODIES:
        raise SpecError(f"variants.scatter must be a list of at most {base.MAX_BODIES} things")  # fmt: skip
    if not given and not scattered:
        raise SpecError("variants draws nothing: it needs a set or a scatter")
    dims = [_dimension(d, f"variants.set[{i}]") for i, d in enumerate(given)]
    wants = [_want(w, f"variants.scatter[{i}]") for i, w in enumerate(scattered)]
    ways = [w for d in dims for w in d["at"]]
    for of, names in (("set", ways), ("scatter", [w.name for w in wants])):
        twice = [n for n, k in collections.Counter(names).items() if k > 1]
        if twice:
            raise SpecError(f"variants.{of} has {twice[0][:80]} twice")
    return {
        "tries": _whole(value.get("tries", TRIES), "variants.tries", 1, MAX_TRIES),
        "set": dims,
        "scatter": wants,
    }


# ---------------------------------------------------------------------------
# Ways into a spec


def _enter(spec: dict, way: str):
    """What holds the last key of a way, and that key. SpecError when the way leads nowhere, or to what is not set."""
    keys = way.split("/")
    if len(keys) < 2 or not all(keys) or keys[-1] == "name" or keys[0] in ("version", "variants"):  # fmt: skip
        raise SpecError(f"variants.set: {way[:80]!r} is no way to a value that can be set")  # fmt: skip
    here = spec
    for k, key in enumerate(keys):
        last = k == len(keys) - 1
        if isinstance(here, dict):
            if last:
                return here, key
            if key in ("ground", "joints"):
                # Left out, they are what they are with nothing in them.
                here.setdefault(key, {})
            if key not in here:
                raise SpecError(f"variants.set: {way[:80]!r} leads nowhere: there is no {key[:40]!r}")  # fmt: skip
            here = here[key]
            continue
        found = None
        if isinstance(here, list):
            found = next((i for i, v in enumerate(here) if isinstance(v, dict) and v.get("name") == key), None)  # fmt: skip
            if found is None and key.isascii() and key.isdigit() and int(key[:9]) < len(here):  # fmt: skip
                found = int(key[:9])
        if found is None:
            raise SpecError(f"variants.set: {way[:80]!r} leads nowhere: there is no {key[:40]!r}")  # fmt: skip
        if last:
            return here, found
        here = here[found]


def _times(value, k: float):
    """A number, or a list of them, k times; anything else as it is, for the validation to refuse."""
    if isinstance(value, list):
        return [_times(v, k) for v in value]
    return value * k if type(value) in (int, float) else value


def _grow(thing: dict, powers: dict[str, int], k: float) -> None:
    for key, power in powers.items():
        if key in thing:
            thing[key] = _times(thing[key], k**power)


def _parts(thing, key: str) -> list[dict]:
    value = thing.get(key) if isinstance(thing, dict) else None
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def _grow_geom(geom: dict, k: float) -> None:
    _grow(geom, {"size": 1, "radius": 1, "length": 1, "pos": 1, "mass": 3}, k)
    if "mesh" in geom:
        geom["scale"] = _times(geom.get("scale", [1.0, 1.0, 1.0]), k)


def scale(thing: dict, k: float, store: AssetStore | None, where: str) -> None:
    """Make a body or an asset of a spec ``k`` times as large, in place."""
    for geom in _parts(thing, "geoms"):
        _grow_geom(geom, k)
    if "geoms" in thing:
        return
    if "asset" in thing:
        if store is None:
            raise SpecError(f"{where}.asset is a file of the asset store, and no store was named")  # fmt: skip
        raw = store.get(thing.pop("asset"), asset_record.RECORD_BYTES, f"{where}.asset")
        thing["spec"] = base.parse(raw, asset_record.RECORD_BYTES)
    of = thing.get("spec")
    for link in _parts(of, "links"):
        for geom in _parts(link, "geoms") + _parts(link, "visuals"):
            _grow_geom(geom, k)
        if isinstance(link.get("inertial"), dict):
            _grow(link["inertial"], {"mass": 3, "pos": 1, "inertia": 5}, k)
    for joint in _parts(of, "joints"):
        slides = joint.get("type") == "slide"
        _grow(joint, {"origin": 1, **({"range": 1, "rest": 1} if slides else {})}, k)
        at = thing.get("joints")
        if slides and isinstance(at, dict) and isinstance(joint.get("name"), str):
            _grow(at, {joint["name"]: 1}, k)
    if isinstance(of, dict) and isinstance(of.get("prior"), dict):
        _grow(of["prior"], {"mass": 3, "size": 1}, k)


def _put(spec: dict, way: str, value, store: AssetStore | None) -> None:
    here, key = _enter(spec, way)
    keys = way.split("/")
    if key == "scale" and len(keys) == 3 and keys[0] in ("bodies", "assets"):
        k = base._number(value, f"the scale of {keys[1][:40]}", *SCALE)
        scale(here, k, store, f"{keys[0]}/{keys[1][:40]}")
        return
    here[key] = copy.deepcopy(value)


# ---------------------------------------------------------------------------
# Drawing


def stream(*of):
    """A function that draws numbers in [0, 1), the same for the same ``of``. Python keeps ``random()`` of an
    integer seed the same from version to version."""
    text = json.dumps(of, separators=(",", ":"))
    seed = int.from_bytes(hashlib.sha256(text.encode()).digest(), "big")
    return random.Random(seed).random


def _drawn(dim: dict, draw):
    kind, of = dim["kind"], dim["of"]
    if kind == "choice":
        return of[int(draw() * len(of))]
    low, high = of
    if kind == "integer":
        return low + int(draw() * (high - low + 1))
    if isinstance(low, list):
        return [layout._between_two(a, b, draw()) for a, b in zip(low, high)]
    return layout._between_two(low, high, draw())


def _things(spec: dict, wants: list[layout.Want], store) -> list[tuple[str, dict]]:
    """The scene's things in normal form. Those of ``wants`` have a pose that says nothing."""
    names = {w.name: i for i, w in enumerate(wants)}
    out, files = [], set()
    # The robot stands on a support as well as anything does.
    robot = [("robot", spec["robot"], "asset")] if "robot" in spec else []
    lists = [(f"{of}[{i}]", v, of) for of in ("bodies", "assets") for i, v in enumerate(_listed(spec, of))]  # fmt: skip
    for where, value, of in lists + robot:
        wanted = isinstance(value, dict) and isinstance(value.get("name"), str) and value["name"] in names  # fmt: skip
        if wanted:
            if "pos" in value or "place" in value:
                raise SpecError(f"{where} gives a pos or a place, and variants.scatter draws it: one of them")  # fmt: skip
            value = {**value, "pos": [0, 0, 0]}
            names.pop(value["name"])
        made = base._body(value, where, True, base.painter(store, files)) if of == "bodies" else base._placed(value, where, store, files)  # fmt: skip
        out.append((where, made))
    if names:
        raise SpecError(f"variants.scatter[{min(names.values())}].name is no thing of the scene that is there once")  # fmt: skip
    return out


def _listed(spec: dict, key: str) -> list:
    value = spec.get(key, [])
    if not isinstance(value, list):
        raise SpecError(f"{key} must be a list")
    return value


def draw(template: dict, seed: int, index: int, store: AssetStore | None = None) -> tuple[dict, Scene, dict]:  # fmt: skip
    """Variant ``index`` of a parsed template: its spec, that as a validated scene, and ``{draws, drawn, placed}``."""
    if not isinstance(template, dict) or type(template.get("version")) is not int or template["version"] != WIDE:  # fmt: skip
        raise SpecError(f"a scene with variants is of version {WIDE}")
    block = read_block(template.get("variants"))
    plain = {k: v for k, v in template.items() if k != "variants"}
    why: collections.Counter = collections.Counter()
    for attempt in range(block["tries"]):
        spec, drawn = copy.deepcopy(plain), []
        for dim in block["set"]:
            value = _drawn(dim, stream(seed, index, attempt, "set", *dim["at"]))
            for way in dim["at"]:
                _put(spec, way, value, store)
            drawn.append({"at": dim["at"], "value": value})
        placed = {}
        try:
            if block["scatter"]:
                world = base._object(
                    spec.get("world"), "world", ("size",), ("gravity",)
                )
                size = base._vector(world["size"], "world.size", 3, *base.WORLD_SIZE)
                things = _things(spec, block["scatter"], store)
                plan = rooms.read(spec["floor_plan"], base.painter(store, set())) if "floor_plan" in spec else None  # fmt: skip
                things += layout.walls_of(plan)
                numbers = lambda name: stream(seed, index, attempt, "scatter", name)  # noqa: E731, B023  # fmt: skip
                placed = layout.scatter(things, block["scatter"], size, numbers, plan)
                for of in ("bodies", "assets", "robot"):
                    for thing in _listed(spec, of) if of != "robot" else [spec.get(of)]:
                        if thing and thing["name"] in placed:
                            thing.update(placed[thing["name"]])
            scene = base.validate(spec, store)
        except SpecError as e:
            why[str(e)] += 1
            continue
        solids = [layout.solid(t, w) for w, t in layout.things_of(scene)]
        deep = layout.overlapping(solids, PENETRATION)
        findings = (rooms.look(scene) or {"findings": []})["findings"]
        if not deep and findings:
            why[findings[0]] += 1
            continue
        if not deep:
            return spec, scene, {"draws": attempt + 1, "drawn": drawn, "placed": placed}
        a, b = solids[deep[0].a].labels[deep[0].i], solids[deep[0].b].labels[deep[0].j]
        why[f"{a} and {b} are in each other"] += 1
    reason, n = why.most_common(1)[0]
    raise SpecError(f"variant {index}: none of {block['tries']} draws is a scene; {n} of them: {reason}")  # fmt: skip


def text_of(spec: dict) -> bytes:
    """The bytes a variant is kept as."""
    return (json.dumps(spec, indent=2, allow_nan=False) + "\n").encode("utf-8")


def run(args) -> dict:
    _whole(args.count, "--count", 1, MAX_COUNT)
    _whole(args.seed, "--seed", 0, MAX_SEED)
    out = Path(args.out)
    if (out / "index.json").exists():
        raise ValueError(f"{out / 'index.json'} already exists: a set of variants never overwrites another")  # fmt: skip
    with open(args.spec, "rb") as f:
        raw = f.read(SPEC_BYTES + 1)
    if len(raw) > SPEC_BYTES:
        raise SpecError(f"the spec is over the {SPEC_BYTES} bytes that are taken")
    template = base.parse(raw, SPEC_BYTES)
    store = AssetStore(args.store) if args.store else None
    texts, listed, first = [], [], {}
    for k in range(args.count):
        spec, _, said = draw(template, args.seed, k, store)
        text = text_of(spec)
        if len(text) > SPEC_BYTES:
            raise SpecError(f"variant {k} is {len(text)} bytes; at most {SPEC_BYTES} are taken in a spec")  # fmt: skip
        digest = hashlib.sha256(text).hexdigest()
        texts.append(text)
        listed.append({"index": k, "file": f"specs/{k:05d}.json", "sha256": digest, "same_as": first.get(digest), **said})  # fmt: skip
        first.setdefault(digest, k)
    (out / "specs").mkdir(parents=True, exist_ok=True)
    (out / "template.json").write_bytes(raw)
    for text, one in zip(texts, listed):
        (out / one["file"]).write_bytes(text)
    index = {
        "format": FORMAT,
        "name": template["name"],
        "template": {
            "file": "template.json",
            "sha256": hashlib.sha256(raw).hexdigest(),
        },  # fmt: skip
        "seed": args.seed,
        "variants": listed,
    }
    (out / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")  # fmt: skip
    return index


def main(argv=None) -> int:
    # The job of one scene has the same way to end in time and to say that a spec is refused.
    from pi_embodied_services.scenes.gen import EXIT_REFUSED, ending_after

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--store")
    ap.add_argument("--timeout", type=float)
    args = ap.parse_args(argv)
    try:
        with ending_after(args.timeout):
            run(args)
    except SpecError as e:
        print(f"scenes.variants: {e}", file=sys.stderr)
        return EXIT_REFUSED
    except (ValueError, OSError, ImportError) as e:
        print(f"scenes.variants: {e}", file=sys.stderr)
        return 1
    print(Path(args.out) / "index.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
