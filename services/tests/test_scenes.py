"""Scenes from a spec (``infra/gen_scene``): validation, the compiler, the audit, ``PiScene-v0`` and the job.

The spec and the compiler need no simulator and always run; what loads a scene in MuJoCo is skipped
where MuJoCo is not installed.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from pi_embodied_services.scenes import compile as compiling
from pi_embodied_services.scenes import gen, spec
from pi_embodied_services.scenes.compile import SceneError, read_scene, to_mjcf
from pi_embodied_services.scenes.spec import Scene, SpecError, load, validate
from tests.test_asset_check import cabinet, chest, drawer, rack


def good() -> dict:
    return {
        "version": 1,
        "name": "two_blocks",
        "description": "A block and a ball on the ground, and a fixed wall.",
        "world": {"size": [2.0, 2.0, 1.0]},
        "ground": {"friction": 1.0},
        "bodies": [
            {
                "name": "block",
                "pos": [0.3, 0.0, 0.05],
                "geoms": [
                    {"type": "box", "size": [0.1, 0.1, 0.1], "mass": 0.2, "friction": 0.8,
                     "rgba": [0.8, 0.2, 0.2, 1]}
                ],
            },
            {
                "name": "ball",
                "pos": [-0.3, 0.2, 0.05],
                "geoms": [{"type": "sphere", "radius": 0.05, "density": 500}],
            },
            {
                "name": "wall",
                "pos": [0.0, 0.8, 0.1],
                "fixed": True,
                "geoms": [{"type": "box", "size": [1.0, 0.05, 0.2]}],
            },
        ],
        "assets": [],
    }  # fmt: skip


def placed(name="cupboard", pos=(-0.5, -0.3, 0.0), make=cabinet) -> dict:
    """An articulated asset where a scene puts it."""
    return {"name": name, "pos": list(pos), "spec": make()}


def furnished(*assets) -> dict:
    return {**good(), "assets": list(assets) or [placed()]}


def changed(edit) -> dict:
    value = good()
    edit(value)
    return value


def setter(path: str, new):
    """An edit that sets ``path`` (``bodies.0.geoms.0.size``) of a spec to ``new``."""

    def edit(value):
        *keys, last = path.split(".")
        for key in keys:
            value = value[int(key)] if key.isdigit() else value[key]
        value[int(last) if last.isdigit() else last] = new

    return edit


def dropper(path: str):
    def edit(value):
        *keys, last = path.split(".")
        for key in keys:
            value = value[int(key)] if key.isdigit() else value[key]
        del value[last]

    return edit


# ---------------------------------------------------------------------------
# The spec


def test_a_spec_is_validated_into_its_normal_form_with_every_default_filled_in():
    scene = validate(good())
    assert scene.name == "two_blocks" and scene.world == (2.0, 2.0, 1.0)
    s = scene.spec
    assert s["world"]["gravity"] == [0.0, 0.0, -9.81]
    assert s["ground"] == {"friction": 1.0, "rgba": [0.8, 0.8, 0.8, 1.0]}
    block, ball, wall = s["bodies"]
    assert (block["fixed"], wall["fixed"]) == (False, True)
    assert block["quat"] == [1.0, 0.0, 0.0, 0.0]
    assert block["geoms"][0] == {
        "type": "box",
        "size": [0.1, 0.1, 0.1],
        "pos": [0.0, 0.0, 0.0],
        "quat": [1.0, 0.0, 0.0, 0.0],
        "mass": 0.2,
        "friction": 0.8,
        "rgba": [0.8, 0.2, 0.2, 1.0],
    }
    # Neither a mass nor a density: water's density.
    assert wall["geoms"][0]["density"] == 1000.0 and "mass" not in wall["geoms"][0]
    assert ball["geoms"][0]["density"] == 500.0
    # The optional fields may all be left out, and the text of a spec reads to the same scene.
    bare = changed(lambda v: [v.pop(k) for k in ("description", "ground", "assets")])
    assert validate(bare).spec == {**s, "description": ""}
    assert load(json.dumps(good())) == scene == load(json.dumps(good()).encode())
    # A rounded quaternion is taken and normalised.
    turned = validate(changed(setter("bodies.0.quat", [0.707, 0, 0, 0.707])))
    q = turned.spec["bodies"][0]["quat"]
    assert math.isclose(sum(c * c for c in q), 1.0, abs_tol=1e-12) and q[1] == 0.0


REFUSED = [
    # The shape, and unknown keys at every level.
    (lambda v: v.update(extra=1), r"the spec has the unknown key 'extra'"),
    (setter("world.walls", True), r"world has the unknown key 'walls'"),
    (setter("ground.texture", "wood"), r"ground has the unknown key 'texture'"),
    (setter("bodies.0.joint", "hinge"), r"bodies\[0\] has the unknown key 'joint'"),
    (setter("bodies.0.geoms.0.mesh", "a.stl"), r"bodies\[0\]\.geoms\[0\] has the unknown key 'mesh'"),
    (setter("bodies.1.geoms.0.size", [0.1, 0.1, 0.1]), r"bodies\[1\]\.geoms\[0\] has the unknown key 'size'"),
    (dropper("version"), r"the spec needs version"),
    (dropper("name"), r"the spec needs name"),
    (dropper("world"), r"the spec needs world"),
    (dropper("bodies"), r"the spec needs bodies"),
    (dropper("world.size"), r"world needs size"),
    (dropper("bodies.0.name"), r"bodies\[0\] needs name"),
    (dropper("bodies.0.pos"), r"bodies\[0\] needs pos"),
    (dropper("bodies.0.geoms"), r"bodies\[0\] needs geoms"),
    (dropper("bodies.0.geoms.0.size"), r"bodies\[0\]\.geoms\[0\] needs size"),
    (dropper("bodies.1.geoms.0.radius"), r"bodies\[1\]\.geoms\[0\] needs radius"),
    (setter("world", [2, 2, 1]), r"world must be an object"),
    (setter("ground", None), r"ground must be an object"),
    (setter("bodies.0", "block"), r"bodies\[0\] must be an object"),
    # The version.
    (setter("version", 2), r"version must be 1"),
    (setter("version", 1.0), r"version must be 1"),
    (setter("version", True), r"version must be 1"),
    (setter("version", "1"), r"version must be 1"),
    # The articulated assets: what an asset itself may be is tests/test_asset_check.py's.
    (setter("assets", [{"mesh": "cup.stl"}]), r"assets\[0\] has the unknown key 'mesh'"),
    (setter("assets", {}), r"assets must be a list of at most 8 assets"),
    (setter("assets", None), r"assets must be a list of at most 8 assets"),
    (lambda v: v.update(assets=[placed(f"a{i}") for i in range(9)]), r"assets must be a list of at most 8 assets"),
    (lambda v: v.update(assets=[placed(), 3]), r"assets\[1\] must be an object"),
    (lambda v: v.update(assets=[{"name": "cupboard", "pos": [0, 0, 0]}]), r"assets\[0\] needs spec"),
    (lambda v: v.update(assets=[{**placed(), "file": "/etc/passwd"}]), r"assets\[0\] has the unknown key 'file'"),
    (lambda v: v.update(assets=[{**placed(), "record": "asset-0"}]), r"assets\[0\] has the unknown key 'record'"),
    (lambda v: v.update(assets=[placed("Cup/board")]), r"assets\[0\]\.name must be a name"),
    (lambda v: v.update(assets=[placed("block")]), r"assets\[0\]\.name block is used twice"),
    (lambda v: v.update(assets=[placed(), placed()]), r"assets\[1\]\.name cupboard is used twice"),
    (lambda v: v.update(assets=[{**placed(), "quat": [1, 1, 0, 0]}]), r"assets\[0\]\.quat must be a unit quaternion"),
    (lambda v: v.update(assets=[{**placed(), "spec": "cabinet"}]), r"assets\[0\]\.spec must be an object"),
    (lambda v: v.update(assets=[{**placed(), "spec": {**cabinet(), "joints": []}}]),
     r"assets\[0\]\.spec\.joints must be a list of 1 to 11"),
    (lambda v: v.update(assets=[placed(pos=(0.9, 0, 0))]),
     r"assets\[0\]'s link case, geoms\[0\], reaches outside the world along x: it spans \[0\.7, 1\.1\]"),
    # Turned a quarter, the cabinet's door is on its x side: only the door is out.
    (lambda v: v.update(assets=[{**placed(pos=(0.835, 0, 0)), "quat": [math.sqrt(0.5), 0, 0, math.sqrt(0.5)]}]),
     r"assets\[0\]'s link door, geoms\[0\], reaches outside the world along x"),
    (lambda v: v.update(assets=[placed(pos=(0, 0, -0.01))]), r"assets\[0\]'s link case, .* along z"),
    # Names.
    (setter("name", "Two"), r"name must be a name of lower-case"),
    (setter("name", "a" * 33), r"name must be a name of lower-case"),
    (setter("name", "2blocks"), r"name must be a name of lower-case"),
    (setter("name", ""), r"name must be a name of lower-case"),
    (setter("name", 7), r"name must be a name of lower-case"),
    (setter("name", "block\n"), r"name must be a name of lower-case"),
    (setter("bodies.0.name", "world"), r"bodies\[0\]\.name is world: world and names starting pi_"),
    (setter("bodies.0.name", "pi_agent"), r"bodies\[0\]\.name is pi_agent"),
    (setter("bodies.1.name", "block"), r"bodies\[1\]\.name block is used twice"),
    (setter("description", "x" * 401), r"description must be at most 400 characters"),
    (setter("description", ["a"]), r"description must be at most 400 characters"),
    # Counts.
    (setter("bodies", []), r"bodies must be a list of 1 to 64 bodies"),
    (setter("bodies", {"block": {}}), r"bodies must be a list of 1 to 64 bodies"),
    (lambda v: v.update(bodies=[{**v["bodies"][1], "name": f"b{i}"} for i in range(65)]),
     r"bodies must be a list of 1 to 64 bodies"),
    (setter("bodies.0.geoms", []), r"bodies\[0\]\.geoms must be a list of 1 to 8 geoms"),
    (lambda v: v["bodies"][0].update(geoms=v["bodies"][0]["geoms"] * 9),
     r"bodies\[0\]\.geoms must be a list of 1 to 8 geoms"),
    # Geom types and dimensions.
    (setter("bodies.0.geoms.0.type", "mesh"), r"bodies\[0\]\.geoms\[0\]\.type must be one of box, sphere, cylinder, capsule"),
    (setter("bodies.0.geoms.0.type", 3), r"geoms\[0\]\.type must be one of"),
    (dropper("bodies.0.geoms.0.type"), r"geoms\[0\]\.type must be one of"),
    (setter("bodies.0.geoms.0", "box"), r"geoms\[0\]\.type must be one of"),
    (setter("bodies.0.geoms.0.size", [0.1, 0.1]), r"size must be a list of 3 numbers"),
    (setter("bodies.0.geoms.0.size", 0.1), r"size must be a list of 3 numbers"),
    (setter("bodies.0.geoms.0.size", [0.1, 0.1, 0.001]), r"size\[2\] must be in \[0\.002, 10\], not 0\.001"),
    (setter("bodies.0.geoms.0.size", [0.1, 0.1, 11]), r"size\[2\] must be in \[0\.002, 10\]"),
    (setter("bodies.0.geoms.0.size", [0.1, -0.1, 0.1]), r"size\[1\] must be in"),
    (setter("bodies.1.geoms.0.radius", 0), r"radius must be in \[0\.002, 10\]"),
    (setter("bodies.1.geoms.0.radius", [0.05]), r"radius must be a number"),
    # Numbers.
    (setter("bodies.0.pos", [0.3, "0", 0.05]), r"bodies\[0\]\.pos\[1\] must be a number"),
    (setter("bodies.0.pos", [0.3, True, 0.05]), r"bodies\[0\]\.pos\[1\] must be a number"),
    (setter("bodies.0.pos", [0.3, None, 0.05]), r"bodies\[0\]\.pos\[1\] must be a number"),
    (setter("bodies.0.pos", [0.3, float("nan"), 0.05]), r"pos\[1\] must be a finite number"),
    (setter("bodies.0.pos", [0.3, float("inf"), 0.05]), r"pos\[1\] must be a finite number"),
    (setter("bodies.0.pos", [0.3, 10**400, 0.05]), r"pos\[1\] must be a finite number"),
    (setter("bodies.0.pos", [0.3, 0.0]), r"bodies\[0\]\.pos must be a list of 3 numbers"),
    (setter("bodies.0.pos", [0.3, 2000, 0.05]), r"pos\[1\] must be in \[-1000, 1000\]"),
    (setter("bodies.0.geoms.0.pos", [0, 0, 1e4]), r"geoms\[0\]\.pos\[2\] must be in"),
    (setter("world.size", [2, 2]), r"world\.size must be a list of 3 numbers"),
    (setter("world.size", [2, 2, 0.05]), r"world\.size\[2\] must be in \[0\.1, 20\]"),
    (setter("world.size", [21, 2, 1]), r"world\.size\[0\] must be in \[0\.1, 20\]"),
    (setter("world.gravity", [0, 0, -30]), r"world\.gravity\[2\] must be in \[-20, 20\]"),
    (setter("world.gravity", [0, 0]), r"world\.gravity must be a list of 3 numbers"),
    (setter("bodies.0.geoms.0.mass", 0), r"mass must be in \[0\.0001, 10000\]"),
    (setter("bodies.0.geoms.0.mass", 1e5), r"mass must be in"),
    (setter("bodies.0.geoms.0.density", 1000), r"gives a mass and a density: one of them"),
    (setter("bodies.1.geoms.0.density", 0.5), r"density must be in \[1, 30000\]"),
    (setter("bodies.1.geoms.0.density", 1e5), r"density must be in"),
    (setter("bodies.0.geoms.0.friction", -0.1), r"friction must be in \[0, 10\]"),
    (setter("bodies.0.geoms.0.friction", 11), r"friction must be in \[0, 10\]"),
    (setter("ground.friction", 11), r"ground\.friction must be in \[0, 10\]"),
    (setter("bodies.0.geoms.0.rgba", [1, 0, 0, 1.5]), r"rgba\[3\] must be in \[0, 1\]"),
    (setter("bodies.0.geoms.0.rgba", [1, 0, 0]), r"rgba must be a list of 4 numbers"),
    (setter("ground.rgba", [1, 0, -1, 1]), r"ground\.rgba\[2\] must be in \[0, 1\]"),
    (setter("bodies.0.quat", [1, 1, 0, 0]), r"bodies\[0\]\.quat must be a unit quaternion \[w, x, y, z\]"),
    (setter("bodies.0.quat", [0, 0, 0, 0]), r"quat must be a unit quaternion"),
    (setter("bodies.0.quat", [0.99, 0, 0, 0]), r"quat must be a unit quaternion"),
    (setter("bodies.0.quat", [1, 0, 0]), r"quat must be a list of 4 numbers"),
    (setter("bodies.0.geoms.0.quat", [2, 0, 0, 0]), r"geoms\[0\]\.quat\[0\] must be in"),
    (setter("bodies.0.fixed", 1), r"bodies\[0\]\.fixed must be true or false"),
    (setter("bodies.0.fixed", "true"), r"bodies\[0\]\.fixed must be true or false"),
    # Everything inside the world.
    (setter("bodies.0.pos", [0.96, 0.0, 0.05]), r"bodies\[0\]\.geoms\[0\] reaches outside the world along x: it spans \[0\.91, 1\.01\]"),
    (setter("bodies.0.pos", [-0.96, 0.0, 0.05]), r"reaches outside the world along x"),
    (setter("bodies.0.pos", [0.3, 0.96, 0.05]), r"reaches outside the world along y"),
    (setter("bodies.0.pos", [0.3, 0.0, 0.04]), r"reaches outside the world along z: it spans \[-0\.01, 0\.09\] and the world \[0, 1\]"),
    (setter("bodies.0.pos", [0.3, 0.0, 0.96]), r"reaches outside the world along z"),
    (setter("bodies.0.geoms.0.pos", [0.0, 0.0, -0.01]), r"reaches outside the world along z"),
]  # fmt: skip


@pytest.mark.parametrize("edit, why", REFUSED)
def test_a_spec_is_refused_for_each_thing_wrong_with_it(edit, why):
    with pytest.raises(SpecError, match=why):
        validate(changed(edit))


def test_a_value_that_is_no_object_and_text_that_is_no_spec_are_refused():
    for value in (None, [], "spec", 1):
        with pytest.raises(SpecError, match="the spec must be an object"):
            validate(value)
    text = json.dumps(good())
    refused = [
        ("{", "the spec is not JSON"),
        ("[1]", "the spec must be an object"),
        (text.replace('"mass": 0.2', '"mass": NaN'), "NaN is no JSON number"),
        (text.replace('"mass": 0.2', '"mass": Infinity'), "Infinity is no JSON number"),
        (text.replace('"mass": 0.2', '"mass": -Infinity'), "-Infinity is no JSON number"),
        (text.replace('"mass": 0.2', '"mass": 1e999'), "mass must be a finite number"),
        # The second of two equal keys would silently win in a plain reader.
        (text.replace('"version": 1,', '"version": 2, "version": 1,'), "gives the key 'version' twice"),
        (text.replace('"mass": 0.2', '"mass": 0.2, "mass": 0.3'), "gives the key 'mass' twice"),
        (text.encode() + b"\xff", "the spec is not UTF-8 text"),
        (text + " " * spec.SPEC_BYTES, r"the spec is \d+ bytes; at most 262144 are taken"),
        ("[" * 100_000, "nested too deeply|not JSON"),
    ]  # fmt: skip
    for bad, why in refused:
        with pytest.raises(SpecError, match=why):
            load(bad)


def test_the_inside_the_world_test_counts_each_geoms_rotation():
    half = math.sqrt(0.5)

    def box(size, quat, pos, gquat=None):
        v = good()
        v["world"]["size"] = [1.0, 1.0, 1.0]
        g = {"type": "box", "size": size}
        if gquat:
            g["quat"] = gquat
        v["bodies"] = [{"name": "b", "pos": pos, "quat": quat, "geoms": [g]}]
        return v

    # A 0.9 m plank fits along x, and along y after a quarter turn about z. At 45 degrees a box
    # spans (length + width) / sqrt(2): a narrow plank still fits, a wide one does not.
    validate(box([0.9, 0.1, 0.1], [1, 0, 0, 0], [0, 0, 0.05]))
    validate(box([0.9, 0.1, 0.1], [half, 0, 0, half], [0, 0, 0.05]))
    eighth = [math.cos(math.pi / 8), 0, 0, math.sin(math.pi / 8)]
    validate(box([0.9, 0.1, 0.1], eighth, [0, 0, 0.05]))
    with pytest.raises(SpecError, match="along x"):
        validate(box([0.9, 0.6, 0.1], eighth, [0, 0, 0.05]))
    # Stood on end (a quarter turn about y) the plank is 0.9 m tall and must be lifted.
    with pytest.raises(SpecError, match=r"along z: it spans \[-0\.4, 0\.5\]"):
        validate(box([0.9, 0.1, 0.1], [half, 0, half, 0], [0, 0, 0.05]))
    validate(box([0.9, 0.1, 0.1], [half, 0, half, 0], [0, 0, 0.45]))
    # The geom's own turn composes with its body's: two quarter turns about y lay it flat again.
    validate(box([0.9, 0.1, 0.1], [half, 0, half, 0], [0, 0, 0.05], [half, 0, half, 0]))
    # A geom's offset is turned with its body: 0.4 along the body's x is 0.4 up after a quarter turn about y
    # (which takes x to -z, so the other way round it goes into the ground).
    off = box([0.1, 0.1, 0.1], [half, 0, -half, 0], [0, 0, 0.05])
    off["bodies"][0]["geoms"][0]["pos"] = [0.4, 0, 0]
    validate(off)
    off["bodies"][0]["quat"] = [half, 0, half, 0]
    with pytest.raises(SpecError, match="along z"):
        validate(off)

    def rod(kind, quat, z):
        v = box([0.1, 0.1, 0.1], quat, [0, 0, z])
        v["bodies"][0]["geoms"] = [{"type": kind, "radius": 0.05, "length": 0.8}]
        return v

    # Upright, a cylinder is its length tall and a capsule its length and two radii.
    validate(rod("cylinder", [1, 0, 0, 0], 0.4))
    with pytest.raises(SpecError, match=r"along z: it spans \[-0\.05, 0\.85\]"):
        validate(rod("capsule", [1, 0, 0, 0], 0.4))
    validate(rod("capsule", [1, 0, 0, 0], 0.45))
    # Lying down both are two radii tall.
    validate(rod("cylinder", [half, 0, half, 0], 0.05))
    validate(rod("capsule", [half, 0, half, 0], 0.05))
    with pytest.raises(SpecError, match="along z"):
        validate(rod("cylinder", [half, 0, half, 0], 0.04))
    # A lying capsule is longer than a lying cylinder by its caps.
    long = rod("cylinder", [half, 0, half, 0], 0.05)
    long["bodies"][0]["geoms"][0]["length"] = 0.95
    validate(long)
    long["bodies"][0]["geoms"][0]["type"] = "capsule"
    with pytest.raises(SpecError, match=r"along x: it spans \[-0\.525, 0\.525\]"):
        validate(long)
    # A sphere is its radius every way.
    ball = rod("sphere", [1, 0, 0, 0], 0.05)
    ball["bodies"][0]["geoms"] = [{"type": "sphere", "radius": 0.05}]
    validate(ball)
    ball["bodies"][0]["pos"] = [0.46, 0, 0.05]
    with pytest.raises(SpecError, match=r"along x: it spans \[0\.41, 0\.51\]"):
        validate(ball)


# ---------------------------------------------------------------------------
# Injection: the spec's strings


#: What a model might write into a string to reach the simulator's reader or the file system.
PAYLOADS = [
    'a"><include file="/etc/passwd"/><geom name="b',
    "<include file='secrets.xml'/>",
    "<mesh file='cup.stl'/>",
    "a&b;",
    "a<!--",
    "]]>",
    "../../etc/passwd",
    "/abs/scene.xml",
    "a/b",
    "a\\b",
    "a b",
    "a'b",
    'a"b',
    "a\x00b",
    "a\nb",
    "ａ",
]
#: Every string a spec holds, by where it is.
STRINGS = ["name", "description", "bodies.0.name", "bodies.0.geoms.0.type"]


@pytest.mark.parametrize("where", STRINGS)
def test_markup_and_paths_in_any_string_of_a_spec_are_refused_by_validation(where):
    for payload in PAYLOADS:
        if where == "description" and payload == "a b":
            continue  # words are what a description is made of
        with pytest.raises(SpecError):
            validate(changed(setter(where, payload)))
        with pytest.raises(SpecError):
            load(json.dumps(changed(setter(where, payload))))
    # A key is a string too: an unknown one is refused wherever it is, and quoted cut short.
    for payload in PAYLOADS:
        for at in (lambda v: v, lambda v: v["world"], lambda v: v["bodies"][0], lambda v: v["bodies"][0]["geoms"][0]):  # fmt: skip
            with pytest.raises(SpecError, match="unknown key"):
                validate(changed(lambda v: at(v).update({payload: 1})))
    with pytest.raises(SpecError) as e:
        validate(changed(lambda v: v.update({"<" * 500: 1})))
    assert len(str(e.value)) < 200


def test_the_compiler_would_still_write_a_hostile_name_as_an_attribute_and_not_as_markup():
    # Validation is the first line. Past it (a Scene built by hand here, which no reader of a spec
    # makes), the writer's escaping is the second: the text stays one attribute's value.
    honest = validate(good())
    shape = [el.tag for el in ET.fromstring(to_mjcf(honest)).iter()]
    for payload in PAYLOADS:
        if "\x00" in payload:
            continue  # no XML text holds a NUL; validation alone stands against it
        forged = copy.deepcopy(honest.spec)
        forged["name"] = payload
        forged["bodies"][0]["name"] = payload
        xml = to_mjcf(Scene(forged))
        root = ET.fromstring(xml)
        assert [el.tag for el in root.iter()] == shape, payload
        assert root.attrib["model"] == payload
        body = root.find("worldbody/body")
        assert body.attrib["name"] == payload
        assert root.find(".//include") is None and root.find(".//mesh") is None
        # And the third: the reader of a compiled scene takes no such file.
        with pytest.raises(SceneError):
            read_scene(xml)
    # A geom type is never written through: one the compiler has no size rule for is not compiled.
    forged = copy.deepcopy(honest.spec)
    forged["bodies"][0]["geoms"][0]["type"] = "mesh"
    with pytest.raises(ValueError, match="no such geom type"):
        to_mjcf(Scene(forged))
    with pytest.raises(TypeError, match="takes a validated spec"):
        to_mjcf(good())
    with pytest.raises(TypeError):
        to_mjcf(json.dumps(good()))


# ---------------------------------------------------------------------------
# The compiler

GOLDEN = """<mujoco model="one">
\t<compiler angle="radian"/>
\t<option timestep="0.002" gravity="0.0 0.0 -9.81"/>
\t<custom>
\t\t<numeric name="pi_scene_format" data="1.0"/>
\t\t<numeric name="pi_scene_world" data="1.0 2.0 0.5"/>
\t</custom>
\t<worldbody>
\t\t<geom name="pi_ground" type="plane" size="0.5 1.0 0.05" friction="0.7 0.005 0.0001" rgba="0.8 0.8 0.8 1.0"/>
\t\t<body name="rod" pos="0.1 0.0 0.2" quat="1.0 0.0 0.0 0.0">
\t\t\t<freejoint name="rod"/>
\t\t\t<geom name="rod_0" type="capsule" size="0.01 0.1" pos="0.0 0.0 0.0" quat="1.0 0.0 0.0 0.0" density="1000.0" friction="1.0 0.005 0.0001" rgba="0.5 0.5 0.5 1.0"/>
\t\t\t<geom name="rod_1" type="box" size="0.01 0.02 0.03" pos="0.0 0.0 0.1" quat="1.0 0.0 0.0 0.0" mass="0.001" friction="1e-05 0.005 0.0001" rgba="0.0 1.0 0.0 0.5"/>
\t\t</body>
\t\t<body name="post" pos="-0.2 0.0 0.1" quat="1.0 0.0 0.0 0.0">
\t\t\t<geom name="post_0" type="cylinder" size="0.02 0.1" pos="0.0 0.0 0.0" quat="1.0 0.0 0.0 0.0" density="1000.0" friction="1.0 0.005 0.0001" rgba="0.5 0.5 0.5 1.0"/>
\t\t</body>
\t</worldbody>
</mujoco>
"""


def one() -> dict:
    return {
        "version": 1,
        "name": "one",
        "world": {"size": [1, 2, 0.5]},
        "ground": {"friction": 0.7},
        "bodies": [
            {
                "name": "rod",
                "pos": [0.1, 0, 0.2],
                "geoms": [
                    {"type": "capsule", "radius": 0.01, "length": 0.2},
                    {"type": "box", "size": [0.02, 0.04, 0.06], "pos": [0, 0, 0.1], "mass": 0.001,
                     "friction": 0.00001, "rgba": [0, 1, 0, 0.5]},
                ],
            },
            {
                "name": "post",
                "pos": [-0.2, 0, 0.1],
                "fixed": True,
                "geoms": [{"type": "cylinder", "radius": 0.02, "length": 0.2}],
            },
        ],
    }  # fmt: skip


def test_the_compiler_writes_the_same_bytes_for_the_same_spec():
    xml = to_mjcf(validate(one()))
    # Whole dimensions became half sizes, a fixed body has no joint, and the bytes are these.
    assert xml == GOLDEN
    assert to_mjcf(validate(one())) == xml == to_mjcf(load(json.dumps(one())))
    # The order of a spec's keys, and how its numbers were spelt, do not reach the scene.
    shuffled = json.loads(json.dumps(one(), sort_keys=True))
    assert list(shuffled) != list(one())
    assert to_mjcf(validate(shuffled)) == xml
    spelt = json.dumps(one()).replace("0.2", "2e-1")
    assert spelt != json.dumps(one()) and to_mjcf(load(spelt)) == xml
    # A negative zero is zero, in a position and in a quaternion.
    signed = one()
    signed["bodies"][0]["pos"] = [0.1, -0.0, 0.2]
    signed["bodies"][0]["quat"] = [1, -0.0, 0, -0.0]
    assert "-0.0" in json.dumps(signed) and to_mjcf(validate(signed)) == xml
    # Defaults written out are the defaults.
    explicit = one()
    explicit.update(description="", assets=[])
    explicit["world"]["gravity"] = [0, 0, -9.81]
    explicit["ground"]["rgba"] = [0.8, 0.8, 0.8, 1]
    explicit["bodies"][0].update(fixed=False, quat=[1, 0, 0, 0])
    explicit["bodies"][0]["geoms"][0].update(density=1000, friction=1.0, pos=[0, 0, 0])
    assert to_mjcf(validate(explicit)) == xml
    # The description is not written; another body order is another file.
    assert to_mjcf(validate({**one(), "description": "Words."})) == xml
    swapped = one()
    swapped["bodies"].reverse()
    assert to_mjcf(validate(swapped)) != xml
    # Nothing but what the compiler writes: no file, mesh, plugin, actuator or sensor.
    tags = {el.tag for el in ET.fromstring(to_mjcf(validate(good()))).iter()}
    assert tags == {"mujoco", "compiler", "option", "custom", "numeric", "worldbody", "geom", "body", "freejoint"}  # fmt: skip
    assert "<!" not in xml and "<?" not in xml and "file" not in xml


def test_a_compiled_scene_is_read_back_and_anything_else_is_refused():
    xml = to_mjcf(validate(good()))
    root, facts = read_scene(xml)
    assert root.tag == "mujoco"
    assert facts == {
        "name": "two_blocks",
        "world": [2.0, 2.0, 1.0],
        "gravity": [0.0, 0.0, -9.81],
        "bodies": [
            {"name": "block", "free": True},
            {"name": "ball", "free": True},
            {"name": "wall", "free": False},
        ],
        "assets": [],
    }
    assert read_scene(xml.encode())[1] == facts
    # The largest scene the spec allows is read too.
    full = good()
    full["bodies"] = [
        {"name": f"b{i}", "pos": [0, 0, 0.5], "fixed": True, "geoms": [{"type": "sphere", "radius": 0.01}] * 8}
        for i in range(64)
    ]  # fmt: skip
    assert len(read_scene(to_mjcf(validate(full)))[1]["bodies"]) == 64
    block = '<body name="block" pos="0.3 0.0 0.05" quat="1.0 0.0 0.0 0.0">'
    geom = '<geom name="block_0" type="box"'
    assert block in xml and geom in xml
    foreign = [
        (xml.replace("<worldbody>", '<include file="/etc/passwd"/><worldbody>'), "elements where the compiler writes 4"),
        (xml.replace("</worldbody>", '<include file="x.xml"/></worldbody>'), "<include> where the compiler writes <body>"),
        (xml.replace("</worldbody>", "</worldbody><actuator/>"), "elements where the compiler writes 4"),
        (xml.replace('<compiler angle="radian"/>', '<compiler angle="radian"><lengthrange/></compiler>'), "<compiler> has 1 elements where the compiler writes 0"),
        (xml.replace(' gravity="0.0 0.0 -9.81"/>', ' gravity="0.0 0.0 -9.81"><flag contact="disable"/></option>'), "<option> has 1 elements"),
        (xml.replace("\t</custom>", '\t\t<numeric name="extra" data="1.0"/>\n\t</custom>'), "<custom> has 3 elements where the compiler writes 2"),
        (xml.replace(' data="1.0"/>', ' data="1.0"><x/></numeric>'), "<numeric> has 1 elements"),
        (xml.replace('<freejoint name="block"/>', '<freejoint name="block"><x/></freejoint>'), "<freejoint> has 1 elements"),
        (xml.replace(' rgba="0.8 0.2 0.2 1.0"/>', ' rgba="0.8 0.2 0.2 1.0"><plugin plugin="x"/></geom>'), "<geom> has 1 elements"),
        (xml.replace(' rgba="0.8 0.8 0.8 1.0"/>', ' rgba="0.8 0.8 0.8 1.0"><plugin plugin="x"/></geom>'), "<geom> has 1 elements"),
        (xml.replace("<custom>", "<asset>").replace("</custom>", "</asset>"), "<asset> where the compiler writes <custom>"),
        (xml.replace(geom, '<geom mesh="cup" name="block_0" type="box"'), "attributes the compiler does not write"),
        (xml.replace('type="box"', 'type="mesh"', 1), "a geom's type is not one the compiler writes"),
        (xml.replace('type="plane"', 'type="hfield"'), "a geom's type is not one the compiler writes"),
        (xml.replace('<freejoint name="block"/>', '<joint name="block"/>'), "<joint> where the compiler writes <geom>"),
        (xml.replace('<freejoint name="block"/>', '<freejoint name="ball"/>'), "not named after its body"),
        (xml.replace(geom, '<geom name="other" type="box"'), "a geom is not named after its body"),
        (xml.replace('<body name="wall"', '<body name="block"'), "there twice"),
        (xml.replace(block, block.replace('"block"', '"Block"')), "a body's name is not one the compiler writes"),
        (xml.replace(block, block + "<body/>"), "<body> where the compiler writes <geom>"),
        (xml.replace(block, block.replace(">", ' childclass="x">')), "attributes the compiler does not write"),
        (xml.replace(block, block.replace('pos="0.3', 'pos="nan')), "a body's pos is not 3 numbers"),
        (xml.replace(block, block.replace('pos="0.3 ', 'pos="')), "a body's pos is not 3 numbers"),
        (xml.replace('mass="0.2"', 'mass="0.2" density="1.0"'), "not exactly one of mass and density"),
        (xml.replace('mass="0.2" ', ""), "not exactly one of mass and density"),
        (xml.replace('timestep="0.002"', 'timestep="0.5"'), "timestep is not the compiler's"),
        (xml.replace('angle="radian"', 'angle="degree"'), "angles are not radians"),
        (xml.replace('angle="radian"', 'angle="radian" meshdir="/tmp"'), "attributes the compiler does not write"),
        (xml.replace('data="1.0"', 'data="2.0"'), "the scene is not of format 1"),
        (xml.replace("pi_scene_world", "world"), "custom numbers are not"),
        (xml.replace('name="pi_ground"', 'name="floor"'), "first geom is not the ground"),
        (xml.replace("<worldbody>", "<worldbody>text"), "<worldbody> carries text"),
        (xml.replace("</body>", "</body>tail", 1), "<body> carries text"),
        (xml.replace('<mujoco model="two_blocks">', '<mujoco model="two_blocks" x="1">'), "attributes the compiler does not write"),
        ("<!DOCTYPE mujoco [<!ENTITY a 'b'>]>" + xml, "a declaration, a doctype or a comment"),
        (xml.replace("<worldbody>", "<!-- note --><worldbody>"), "a declaration, a doctype or a comment"),
        ('<?xml version="1.0"?>' + xml, "a declaration, a doctype or a comment"),
        (xml.replace("</mujoco>", ""), "not well-formed XML"),
        (xml.encode() + b"\xff", "not well-formed XML"),
        (xml + " " * compiling.SCENE_BYTES, r"the scene is \d+ bytes"),
        ("<mujoco/>", "attributes the compiler does not write, or lacks some: model"),
        ("<robot/>", "<robot> where the compiler writes <mujoco>"),
    ]  # fmt: skip
    for text, why in foreign:
        assert text != xml, why
        with pytest.raises(SceneError, match=why):
            read_scene(text)
    # No body at all, and one too many.
    none = xml[: xml.index("\t\t<body")] + "\t</worldbody>\n</mujoco>\n"
    with pytest.raises(SceneError, match="the scene has 0 bodies, not 1 to 64"):
        read_scene(none)
    with pytest.raises(SceneError, match="the scene has no ground"):
        read_scene(none.replace(none[none.index("\t\t<geom") : none.index("\t</worldbody>")], ""))  # fmt: skip
    wall = xml[xml.index('\t\t<body name="wall"') : xml.index("\t</worldbody>")]
    many = xml.replace(wall, "".join(wall.replace("wall", f"w{i}") for i in range(63)))
    with pytest.raises(SceneError, match="the scene has 65 bodies"):
        read_scene(many)
    wall_geom = wall.splitlines()[1] + "\n"
    nine = "".join(wall_geom.replace("wall_0", f"wall_{i}") for i in range(9))
    with pytest.raises(SceneError, match="the body wall has 9 geoms"):
        read_scene(xml.replace(wall_geom, nine))
    with pytest.raises(SceneError, match="the body wall has 0 geoms"):
        read_scene(xml.replace(wall_geom, ""))


# ---------------------------------------------------------------------------
# MuJoCo: the compiled scene, the audit, the job


@pytest.fixture
def mujoco():
    return pytest.importorskip("mujoco")


def test_the_compiled_scene_loads_in_mujoco_and_has_the_specs_bodies(mujoco):
    model = mujoco.MjModel.from_xml_string(to_mjcf(validate(good())))
    names = [model.body(i).name for i in range(model.nbody)]
    assert names == ["world", "block", "ball", "wall"]
    # Two free bodies (a free joint each), one welded to the world; no actuator, sensor or mesh.
    assert (model.njnt, model.nq, model.nu, model.nsensor, model.nmesh) == (
        2,
        14,
        0,
        0,
        0,
    )
    assert [model.joint(i).name for i in range(2)] == ["block", "ball"]
    assert model.body("wall").jntnum[0] == 0
    assert np.allclose(model.body("block").pos, [0.3, 0.0, 0.05])
    # A box's edge lengths became half sizes; the mass is the spec's, a density became one.
    assert np.allclose(model.geom("block_0").size, [0.05, 0.05, 0.05])
    assert math.isclose(model.body("block").mass[0], 0.2)
    assert math.isclose(model.body("ball").mass[0], 500 * 4 / 3 * math.pi * 0.05**3)
    assert np.allclose(model.geom("wall_0").size, [0.5, 0.025, 0.1])
    assert math.isclose(model.geom("block_0").friction[0], 0.8)
    assert math.isclose(model.opt.timestep, compiling.TIMESTEP)
    assert np.allclose(model.opt.gravity, [0, 0, -9.81])
    assert np.allclose(model.numeric("pi_scene_world").data[:3], [2.0, 2.0, 1.0])
    # A cylinder and a capsule: the radius, and half the length.
    rods = mujoco.MjModel.from_xml_string(GOLDEN)
    assert np.allclose(rods.geom("rod_0").size[:2], [0.01, 0.1])
    assert np.allclose(rods.geom("post_0").size[:2], [0.02, 0.1])
    assert math.isclose(rods.body("rod").mass[0], 0.001 + 1000 * (math.pi * 1e-4 * 0.2 + 4 / 3 * math.pi * 1e-6))  # fmt: skip


def overlapping() -> dict:
    return changed(setter("bodies.1.pos", [0.32, 0.0, 0.08]))


def test_the_audit_passes_a_scene_that_stands(mujoco):
    from pi_embodied_services.scenes.audit import audit

    report = audit(to_mjcf(validate(good())))
    assert report["passed"] is True and report["reasons"] == []
    assert (report["loads"], report["error"]) == (True, None)
    assert report["mujoco"] == mujoco.__version__
    assert (report["settle_s"], report["steps"]) == (2.0, 1000)
    assert report["penetration_tolerance"] == 0.001
    assert (report["world_slack"], report["ground_slack"]) == (0.005, 0.5)
    assert report["start"] == {"deepest": 0.0, "penetrations": [], "count": 0}
    assert (report["left_world"], report["non_finite"]) == ([], False)
    # Every body's resting pose, close to where the spec put it.
    assert list(report["bodies"]) == ["block", "ball", "wall"]
    assert np.allclose(report["bodies"]["block"]["pos"], [0.3, 0.0, 0.05], atol=2e-3)
    assert report["bodies"]["block"]["moved"] < 2e-3
    assert report["bodies"]["wall"]["moved"] == 0.0
    assert len(report["bodies"]["ball"]["quat"]) == 4
    assert report["at_rest"] is True and report["energy"]["kinetic"] < 1e-4
    assert report["energy"]["potential"] > 0
    # A body dropped from a height is still falling after a short settle: reported, not failed.
    dropped = to_mjcf(validate(changed(setter("bodies.0.pos", [0.3, 0.0, 0.9]))))
    falling = audit(dropped, settle_s=0.1)
    assert falling["passed"] is True and falling["at_rest"] is False
    assert falling["steps"] == 50 and falling["energy"]["kinetic"] > 1e-2
    assert falling["bodies"]["block"]["moved"] > 0.01
    landed = audit(dropped, settle_s=3.0)
    assert landed["at_rest"] is True and landed["bodies"]["block"]["pos"][2] < 0.06
    for bad in ({"settle_s": 0}, {"settle_s": 61}, {"settle_s": math.nan}, {"penetration": -1e-3}, {"penetration": 2}):  # fmt: skip
        with pytest.raises(ValueError, match="must be in"):
            audit(dropped, **bad)


def test_the_audit_steps_every_scene_it_passes(mujoco, monkeypatch, tmp_path, capsys):
    from pi_embodied_services.scenes import audit as auditing

    xml = to_mjcf(validate(good()))
    # One timestep is the shortest settling time: anything shorter would round to no step at all.
    assert auditing.MIN_SETTLE_S == compiling.TIMESTEP == 0.002
    one = auditing.audit(xml, settle_s=0.002)
    assert (one["steps"], one["passed"]) == (1, True)
    for short in (0.0019, 0.001, 0.0005, 1e-9):
        with pytest.raises(ValueError, match=r"must be in \[0\.002, 60\] seconds"):
            auditing.audit(xml, settle_s=short)
    # The job refuses the option before it reads the spec: the reason is the option, not the missing file.
    status = gen.main(["--spec", str(tmp_path / "none.json"), "--out", str(tmp_path / "o"), "--settle", "0.0005"])  # fmt: skip
    assert status == 1 and not (tmp_path / "o").exists()
    assert "the settling time must be in [0.002, 60] seconds" in capsys.readouterr().err
    status = gen.main(["--spec", str(tmp_path / "none.json"), "--out", str(tmp_path / "o"), "--penetration", "2"])  # fmt: skip
    assert status == 1 and "the penetration tolerance must be in" in capsys.readouterr().err  # fmt: skip
    # Were the bound ever to let a time through that is no step, the report could not say passed,
    # and the job would not name the model scene.xml.
    monkeypatch.setattr(auditing, "MIN_SETTLE_S", 1e-6)
    unstepped = auditing.audit(xml, settle_s=0.0005)
    assert (unstepped["steps"], unstepped["passed"], unstepped["loads"]) == (0, False, True)  # fmt: skip
    assert unstepped["reasons"] == ["the settling time 0.0005 s is no step of the simulation: the scene was not stepped"]  # fmt: skip
    out, status = run_gen(tmp_path, good(), "--settle", "0.0005")
    assert status == 0
    assert sorted(p.name for p in out.iterdir()) == ["rejected.xml", "scene.json", "spec.json"]  # fmt: skip
    account = json.loads((out / "scene.json").read_text())
    assert (account["passed"], account["audit"]["steps"]) == (False, 0)


def test_the_audit_fails_bodies_that_start_inside_each_other(mujoco):
    from pi_embodied_services.scenes.audit import audit

    report = audit(to_mjcf(validate(overlapping())))
    assert report["passed"] is False and report["loads"] is True
    assert len(report["reasons"]) == 1
    # The ball's centre is inside the block, 0.02 m under its top: it has to go up by that and its radius.
    assert report["reasons"][0] == "1 pair(s) of geoms overlap at the start by more than 0.001 m: block_0 and ball_0 by 0.07 m"  # fmt: skip
    assert report["start"]["count"] == 1
    (hit,) = report["start"]["penetrations"]
    assert (hit["a"], hit["b"]) == ("block_0", "ball_0")
    assert hit["depth"] == report["start"]["deepest"] == pytest.approx(0.07, abs=1e-9)
    # The tolerance is the caller's: a wide one passes the same scene, and reports the depth still.
    lax = audit(to_mjcf(validate(overlapping())), penetration=0.5)
    assert lax["passed"] is True and lax["start"]["penetrations"] == []
    assert lax["start"]["deepest"] == hit["depth"]
    # A body sunk into the ground by less than the tolerance passes; by more, it fails against the ground.
    # A spec cannot say so: validation holds a geom above the ground to a rounding, and what it lets
    # through is no contact to speak of. The depths past that are reached by editing the model's text.
    with pytest.raises(SpecError, match="reaches outside the world along z"):
        validate(changed(setter("bodies.0.pos", [0.3, 0.0, 0.0495])))
    sunk = audit(to_mjcf(validate(changed(setter("bodies.0.pos", [0.3, 0.0, 0.05 - 5e-10])))))  # fmt: skip
    assert sunk["passed"] is True and sunk["start"]["deepest"] < 1e-6
    xml = to_mjcf(validate(good())).replace(
        'pos="0.3 0.0 0.05"', 'pos="0.3 0.0 0.0495"'
    )
    assert audit(xml)["passed"] is True and 4e-4 < audit(xml)["start"]["deepest"] < 6e-4
    deeper = audit(xml.replace("0.0495", "0.045"))
    assert deeper["passed"] is False
    assert {deeper["start"]["penetrations"][0][k] for k in "ab"} == {
        "pi_ground",
        "block_0",
    }


def two(first: dict, second: dict, at=(0.0, 0.0, 0.5), quat=(1, 0, 0, 0), fixed=(True, False)) -> dict:  # fmt: skip
    """Two bodies ``a`` and ``b`` of one geom each in the middle of the air, ``b`` where it is put."""
    value = good()
    value["bodies"] = [
        {"name": "a", "pos": [0.0, 0.0, 0.5], "fixed": fixed[0], "geoms": [first]},
        {"name": "b", "pos": list(at), "quat": list(quat), "fixed": fixed[1], "geoms": [second]},
    ]  # fmt: skip
    return value


ROD = {"type": "cylinder", "radius": 0.05, "length": 0.2}
CUBE = {"type": "box", "size": [0.1, 0.1, 0.1]}
BAR = {"type": "box", "size": [0.4, 0.04, 0.04]}
SIDEWAYS = (math.sqrt(0.5), 0, 0, math.sqrt(0.5))


@pytest.mark.parametrize(
    "value, depth",
    [
        # About one centre: MuJoCo 3.3.0 lists no contact of a cylinder with a box, a cylinder or a capsule.
        (two(CUBE, ROD), 0.1),
        (two(ROD, {**ROD, "radius": 0.02}), 0.07),
        (two(ROD, {**ROD, "type": "capsule", "radius": 0.02}), 0.07),
        # Two bars crossed at their middles, and one put through the other from end to end.
        (two(BAR, BAR, quat=SIDEWAYS), 0.04),
        (two(CUBE, {**BAR, "size": [0.4, 0.04, 0.04]}), 0.07),
        # By 1.5 mm at a face, which is over the tolerance: half of it, as a contact may say, is not.
        (two(CUBE, CUBE, at=(0.0985, 0.0, 0.5)), 0.0015),
    ],
)
def test_the_audit_finds_overlaps_from_the_shapes(mujoco, value, depth):
    from pi_embodied_services.scenes.audit import audit

    report = audit(to_mjcf(validate(value)))
    assert report["passed"] is False
    assert report["start"]["count"] == 1
    (hit,) = report["start"]["penetrations"]
    assert (hit["a"], hit["b"]) == ("a_0", "b_0")
    assert hit["depth"] == report["start"]["deepest"] == pytest.approx(depth, abs=2.1e-4)  # fmt: skip
    # The same two as fixed bodies are welded to the world: nothing moves either, and one may be in the other.
    value["bodies"][1]["fixed"] = True
    still = audit(to_mjcf(validate(value)))
    assert (still["passed"], still["start"]) == (True, {"deepest": 0.0, "penetrations": [], "count": 0})  # fmt: skip


def test_the_audit_lists_the_deepest_overlaps_first_and_counts_them_all(mujoco):
    from pi_embodied_services.scenes.audit import LISTED, audit

    # A row of balls, each further in the next: ball k is 0.002 k in ball k + 1 and clear of the others.
    value, x = good(), -0.9
    value["bodies"] = []
    for k in range(LISTED + 4):
        ball = {"type": "sphere", "radius": 0.03}
        value["bodies"].append({"name": f"ball_{k}", "pos": [x, 0.0, 0.5], "geoms": [ball]})  # fmt: skip
        x += 0.06 - 0.002 * k if k < 15 else 0.06 - 0.028
    report = audit(to_mjcf(validate(value)), settle_s=0.002)
    depths = [p["depth"] for p in report["start"]["penetrations"]]
    assert len(depths) == LISTED < report["start"]["count"]
    assert depths == sorted(depths, reverse=True)
    assert depths[0] == report["start"]["deepest"]


def alone(gravity, friction=0.0) -> dict:
    """The block alone on ground without friction, under a gravity that may pull it sideways or up."""
    value = good()
    value["world"]["gravity"] = gravity
    value["ground"]["friction"] = friction
    value["bodies"] = value["bodies"][:1]
    value["bodies"][0]["geoms"][0]["friction"] = friction
    return value


def test_the_audit_fails_a_body_that_leaves_the_world(mujoco):
    from pi_embodied_services.scenes.audit import audit

    # Gravity with a sideways pull on frictionless ground: the block slides out through the wall's side.
    def slides(v):
        v["world"]["gravity"] = [5.0, 0.0, -9.81]
        v["ground"]["friction"] = 0.0
        v["bodies"][0]["geoms"][0]["friction"] = 0.0

    report = audit(to_mjcf(validate(changed(slides))))
    assert report["passed"] is False and report["loads"] is True
    assert "block" in report["left_world"] and "wall" not in report["left_world"]
    assert any(r.startswith("left the world while settling: ") and "block" in r for r in report["reasons"])  # fmt: skip
    assert report["bodies"]["block"]["pos"][0] > 1.0
    # The same pull for a shorter time: it has not left yet.
    assert audit(to_mjcf(validate(changed(slides))), settle_s=0.2)["passed"] is True
    # Every side of the world and its top are a way out, and the report names who took it.
    for gravity, axis, sign in [
        ([-5.0, 0.0, -9.81], 0, -1),
        ([0.0, -5.0, -9.81], 1, -1),
        ([0.0, 5.0, -9.81], 1, 1),
        ([0.0, 0.0, 5.0], 2, 1),
    ]:
        xml = to_mjcf(validate(alone(gravity)))
        gone = audit(xml)
        assert gone["passed"] is False and gone["left_world"] == ["block"], gravity
        assert gone["reasons"] == ["left the world while settling: block"], gravity
        assert sign * gone["bodies"]["block"]["pos"][axis] > 1.0, gravity
        assert audit(xml, settle_s=0.2)["passed"] is True, gravity
    # It is the block's hull that must stay inside, as the spec's validation has it: with its centre
    # still in the world and its leading face past the edge by more than the slack, it has left.
    xml = to_mjcf(validate(alone([5.0, 0.0, -9.81])))
    edge = audit(xml, settle_s=0.52)
    assert edge["left_world"] == ["block"] and 0.96 < edge["bodies"]["block"]["pos"][0] < 1.0  # fmt: skip
    # Up to the slack it has not: the face is under three millimetres past the edge here.
    near = audit(xml, settle_s=0.512)
    assert near["passed"] is True and 0.951 < near["bodies"]["block"]["pos"][0] < 0.955


def test_the_audit_judges_a_bodys_geoms_and_not_its_frame(mujoco, monkeypatch):
    from pi_embodied_services.scenes import audit as auditing

    # A body's frame may be anywhere: the spec's validation looks at the geoms, and so does the audit.
    # Here both frames are outside the world, far past any slack, and every geom is inside and stays.
    def offset(v):
        v["bodies"][0].update(pos=[1.5, 0.0, 0.05])
        v["bodies"][0]["geoms"][0]["pos"] = [-1.2, 0.0, 0.0]
        v["bodies"][2].update(pos=[0.0, -3.0, 0.1])
        v["bodies"][2]["geoms"][0]["pos"] = [0.0, 3.8, 0.0]

    report = auditing.audit(to_mjcf(validate(changed(offset))))
    assert report["passed"] is True and report["left_world"] == []
    assert np.allclose(report["bodies"]["block"]["pos"], [1.5, 0.0, 0.05], atol=2e-3)
    assert report["bodies"]["block"]["moved"] < 2e-3
    assert report["bodies"]["wall"]["pos"][1] == -3.0

    # The other way round: a frame that stays inside does not keep a geom that is outside in the world.
    def reaching(v):
        v["world"]["gravity"] = [0.0, 0.0, 0.0]
        v["bodies"] = [{"name": "arm", "pos": [0.0, 0.0, 0.5], "geoms": [
            {"type": "sphere", "radius": 0.05, "mass": 1.0},
            {"type": "sphere", "radius": 0.05, "mass": 1.0, "pos": [0.94, 0.0, 0.0]}]}]  # fmt: skip

    xml = to_mjcf(validate(changed(reaching)))
    assert auditing.audit(xml, settle_s=0.1)["passed"] is True
    turned = auditing.audit(xml.replace('pos="0.94 0.0 0.0"', 'pos="0.96 0.0 0.0"'), settle_s=0.1)  # fmt: skip
    assert turned["left_world"] == ["arm"] and turned["bodies"]["arm"]["moved"] < 1e-9
    # A geom's extent is that of its shape as it is turned, for every shape: what the validation
    # computes of the spec's pose is what the audit computes of MuJoCo's.
    turn = [0.5, 0.5, 0.5, 0.5]
    lean = [math.cos(0.4), math.sin(0.4), 0.0, 0.0]
    shapes = [
        {"type": "box", "size": [0.3, 0.02, 0.1], "pos": [0.1, 0.0, 0.05], "quat": lean},
        {"type": "sphere", "radius": 0.04, "pos": [0.0, 0.2, 0.0]},
        {"type": "cylinder", "radius": 0.05, "length": 0.4, "quat": lean},
        {"type": "capsule", "radius": 0.05, "length": 0.4, "pos": [0.0, -0.2, 0.1], "quat": lean},
    ]  # fmt: skip
    scene = validate(changed(setter("bodies", [{"name": "mix", "pos": [0.1, -0.1, 0.5], "quat": turn, "fixed": True, "geoms": shapes}])))  # fmt: skip
    model = mujoco.MjModel.from_xml_string(to_mjcf(scene))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    (body,) = scene.bodies
    ids = [model.geom(f"mix_{i}").id for i in range(4)]
    half = auditing._half_extents(model.geom_type[ids], model.geom_size[ids], data.geom_xmat[ids].reshape(-1, 3, 3), mujoco.mjtGeom)  # fmt: skip
    for k, geom in enumerate(body["geoms"]):
        low, high = spec.world_box(body, geom)
        assert np.allclose(data.geom_xpos[ids[k]] - half[k], low, atol=1e-9), geom[
            "type"
        ]
        assert np.allclose(data.geom_xpos[ids[k]] + half[k], high, atol=1e-9), geom[
            "type"
        ]
    # The four extents differ from one another and from the shapes' unturned ones.
    assert len({tuple(np.round(h, 6)) for h in half}) == 4
    assert not np.allclose(half[0], [0.15, 0.01, 0.05]) and not np.allclose(half[2], half[3])  # fmt: skip
    # The ground is no way out: a body that lands is in it for a moment, deeper than the sides' slack,
    # and has not left. Only a geom further down than any landing is below the world.
    dropped = to_mjcf(validate(alone([0.0, 0.0, -9.81], friction=1.0) | {"bodies": [
        {"name": "block", "pos": [0.3, 0.0, 0.9], "geoms": [{"type": "box", "size": [0.1, 0.1, 0.1], "mass": 0.2}]}]}))  # fmt: skip
    step, lowest = mujoco.mj_step, []

    def watch(model, data):
        step(model, data)
        lowest.append(min((c.dist for c in data.contact), default=0.0))

    monkeypatch.setattr(mujoco, "mj_step", watch)
    landed = auditing.audit(dropped)
    assert landed["passed"] is True and -0.1 < min(lowest) < -auditing.WORLD_SLACK

    count = [0]

    def dip(model, data):
        # 15 steps down and 15 back up: 0.15 m under the ground for a moment, on it at the end.
        count[0] += 1
        data.qpos[2] += -0.01 if count[0] <= 15 else 0.01
        mujoco.mj_kinematics(model, data)

    def sink(model, data):
        data.qpos[2] -= 0.01
        mujoco.mj_kinematics(model, data)

    assert dropped.count('pos="0.3 0.0 0.9"') == 1
    resting = dropped.replace('pos="0.3 0.0 0.9"', 'pos="0.3 0.0 0.05"')
    monkeypatch.setattr(mujoco, "mj_step", dip)
    assert auditing.audit(resting, settle_s=0.06)["passed"] is True
    monkeypatch.setattr(mujoco, "mj_step", sink)
    # 30 steps down and no way back: 0.3 m under the ground is inside the slack of a landing, but
    # the body ends there, and that is under the world.
    assert auditing.audit(resting, settle_s=0.06)["left_world"] == ["block"]
    under = auditing.audit(resting, settle_s=0.2)
    assert (
        under["left_world"] == ["block"] and under["bodies"]["block"]["pos"][2] < -0.9
    )


def test_the_audit_fails_a_state_that_is_not_finite_and_text_that_is_no_scene(mujoco, monkeypatch):  # fmt: skip
    from pi_embodied_services.scenes.audit import audit

    xml = to_mjcf(validate(good()))
    # Text that is not the compiler's never reaches MuJoCo's reader.
    loaded = []
    real = mujoco.MjModel.from_xml_string
    monkeypatch.setattr(mujoco.MjModel, "from_xml_string", lambda *a, **k: loaded.append(a) or real(*a, **k))  # fmt: skip
    foreign = audit(xml.replace("<worldbody>", '<include file="/etc/hosts"/><worldbody>'))  # fmt: skip
    assert (foreign["loads"], foreign["passed"], loaded) == (False, False, [])
    assert foreign["reasons"] == [f"the scene does not load: {foreign['error']}"]
    assert "bodies" not in foreign
    assert audit(xml)["passed"] is True and len(loaded) == 1
    # MuJoCo's own refusal of a model is a failed audit with its message, not an exception.
    monkeypatch.setattr(mujoco.MjModel, "from_xml_string", lambda *a, **k: (_ for _ in ()).throw(ValueError("XML Error: no")))  # fmt: skip
    refused = audit(xml)
    assert (refused["loads"], refused["passed"]) == (False, False)
    assert refused["error"] == "XML Error: no"
    monkeypatch.setattr(mujoco.MjModel, "from_xml_string", real)
    # A state that stops being numbers ends the audit there.
    step, calls = mujoco.mj_step, []

    def diverge(model, data):
        step(model, data)
        calls.append(1)
        if len(calls) == 3:
            data.qpos[0] = np.nan

    monkeypatch.setattr(mujoco, "mj_step", diverge)
    report = audit(xml)
    assert report["passed"] is False and report["non_finite"] is True
    assert report["reasons"] == ["the simulation's state stopped being finite numbers"]
    assert len(calls) == 3 and "bodies" not in report and "energy" not in report


def run_gen(tmp_path: Path, value, *extra: str):
    source = tmp_path / "in.json"
    source.write_text(value if isinstance(value, str) else json.dumps(value, indent=1))
    out = tmp_path / "out"
    return out, gen.main(["--spec", str(source), "--out", str(out), *extra])


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_job_writes_the_scene_and_its_account(mujoco, tmp_path, capsys):
    out, status = run_gen(tmp_path, good())
    assert status == 0
    assert capsys.readouterr().out == f"{out / 'scene.json'}\n"
    assert sorted(p.name for p in out.iterdir()) == ["scene.json", "scene.xml", "spec.json"]  # fmt: skip
    account = json.loads((out / "scene.json").read_text())
    assert list(account) == ["format", "name", "bodies", "spec", "xml", "mujoco", "audit", "passed"]  # fmt: skip
    assert (account["format"], account["name"], account["bodies"]) == (1, "two_blocks", 3)  # fmt: skip
    # The spec is kept byte for byte, and both digests are of the files beside the account.
    assert (out / "spec.json").read_bytes() == (tmp_path / "in.json").read_bytes()
    assert account["spec"] == {"file": "spec.json", "sha256": sha(out / "spec.json")}
    assert account["xml"] == {"file": "scene.xml", "sha256": sha(out / "scene.xml")}
    assert (out / "scene.xml").read_text() == to_mjcf(validate(good()))
    assert account["mujoco"] == mujoco.__version__ == account["audit"]["mujoco"]
    assert account["passed"] is True is account["audit"]["passed"]
    # A job never overwrites another's.
    assert gen.main(["--spec", str(tmp_path / "in.json"), "--out", str(out)]) == 1
    assert capsys.readouterr().err.endswith("already exists: a scene job never overwrites another's\n")  # fmt: skip


def test_a_scene_job_whose_seconds_are_over_ends_itself(tmp_path):
    code = (
        "import sys\n"
        "from pi_embodied_services.scenes import gen\n"
        "gen.auditing.audit = lambda *args: sum(range(10**13))\n"
        "sys.exit(gen.main(sys.argv[1:]))\n"
    )
    (tmp_path / "in.json").write_text(json.dumps(good()))
    job = [sys.executable, "-c", code, "--spec", str(tmp_path / "in.json"), "--out", str(tmp_path / "out")]  # fmt: skip
    ended = subprocess.run([*job, "--timeout", "0.2"], cwd=Path(__file__).parents[1], timeout=60)  # fmt: skip
    assert ended.returncode == -signal.SIGALRM and not (tmp_path / "out").exists()


def test_the_job_keeps_a_failed_scene_out_of_scene_xml_and_writes_nothing_for_a_refused_spec(
    mujoco, tmp_path, capsys
):
    out, status = run_gen(tmp_path / "a", overlapping()) if (tmp_path / "a").mkdir() is None else None  # fmt: skip
    assert status == 0
    assert sorted(p.name for p in out.iterdir()) == ["rejected.xml", "scene.json", "spec.json"]  # fmt: skip
    account = json.loads((out / "scene.json").read_text())
    assert account["passed"] is False and account["audit"]["reasons"]
    assert account["xml"] == {"file": "rejected.xml", "sha256": sha(out / "rejected.xml")}  # fmt: skip
    # The audit's options are the job's.
    (tmp_path / "b").mkdir()
    out, status = run_gen(tmp_path / "b", overlapping(), "--penetration", "0.5", "--settle", "0.1")  # fmt: skip
    account = json.loads((out / "scene.json").read_text())
    assert status == 0 and account["passed"] is True and (out / "scene.xml").exists()
    assert (account["audit"]["settle_s"], account["audit"]["steps"]) == (0.1, 50)
    capsys.readouterr()
    # Refused by validation: its own exit status, the reason on stderr, no directory.
    (tmp_path / "c").mkdir()
    out, status = run_gen(tmp_path / "c", changed(setter("bodies.0.name", "<include/>")))  # fmt: skip
    assert status == gen.EXIT_REFUSED == 4 and not out.exists()
    assert capsys.readouterr().err.startswith("scenes.gen: bodies[0].name must be a name")  # fmt: skip
    (tmp_path / "d").mkdir()
    out, status = run_gen(tmp_path / "d", "not json")
    assert status == 4 and not out.exists()
    assert capsys.readouterr().err.startswith("scenes.gen: the spec is not JSON")
    (tmp_path / "e").mkdir()
    out, status = run_gen(tmp_path / "e", json.dumps(good()) + " " * spec.SPEC_BYTES)
    assert status == 4 and "at most 262144 are taken" in capsys.readouterr().err
    # Anything else is a failed job, not a refused spec.
    assert gen.main(["--spec", str(tmp_path / "none.json"), "--out", str(tmp_path / "f")]) == 1  # fmt: skip
    assert capsys.readouterr().err.startswith("scenes.gen: ")
    (tmp_path / "g").mkdir()
    out, status = run_gen(tmp_path / "g", good(), "--settle", "0")
    assert status == 1 and "must be in [0.002, 60]" in capsys.readouterr().err
    assert not out.exists()


# ---------------------------------------------------------------------------
# PiScene-v0


@pytest.fixture
def scene(mujoco, tmp_path):
    """A compiled scene file and ``gymnasium.make`` on it."""
    gymnasium = pytest.importorskip("gymnasium")
    from pi_embodied_services.scenes import env as scenes_env  # noqa: F401 (registers PiScene-v0)

    path = tmp_path / "scene.xml"
    path.write_text(to_mjcf(validate(good())))

    def make(**kwargs):
        return gymnasium.make("PiScene-v0", scene=str(path), **kwargs)

    make.path = path
    return make


def drive(env, policy, seed=0, limit=400):
    """One episode under ``policy(obs)``: the observations, rewards and the last step's flags and info."""
    obs, info = env.reset(seed=seed)
    seen, rewards = [obs], []
    for _ in range(limit):
        obs, reward, terminated, truncated, info = env.step(policy(obs))
        seen.append(obs)
        rewards.append(reward)
        if terminated or truncated:
            break
    return np.array(seen), rewards, terminated, truncated, info


def to_target(obs):
    return np.clip(5 * obs[4:6], -1, 1).astype(np.float32)


def test_piscene_reaches_a_target_and_is_a_function_of_its_seed(scene):
    env = scene(target=[0.5, 0.5])
    assert env.observation_space.shape == (6,) and env.action_space.shape == (2,)
    assert env.spec.max_episode_steps == 200
    first, info = env.reset(seed=3)
    again, _ = env.reset(seed=3)
    other, _ = env.reset(seed=4)
    assert first.dtype == np.float32
    assert np.array_equal(first, again) and not np.array_equal(first, other)
    # The agent starts within the jitter of the free spot nearest the centre, at rest; the last two
    # numbers are the target as seen from it.
    assert np.all(np.abs(first[:2]) <= 0.01) and np.all(first[2:4] == 0)
    assert np.allclose(first[:2] + first[4:6], [0.5, 0.5], atol=1e-6)
    assert math.isclose(info["distance"], np.linalg.norm(first[4:6]), rel_tol=1e-5)
    seen, rewards, terminated, truncated, info = drive(env, to_target, seed=3)
    assert terminated and not truncated and info["is_success"] is True
    assert info["distance"] <= 0.1 and len(rewards) < 60
    # Dense: ten times the distance closed, and 1 at the end.
    start = float(np.linalg.norm(seen[0][4:6]))
    assert math.isclose(sum(rewards), 10 * (start - info["distance"]) + 1, rel_tol=1e-4)
    assert all(r > 0 for r in rewards[1:])
    # Step by step: ten times what the step closed of the distance to the target, and 1 more on the last.
    gaps = np.linalg.norm(seen[:, 4:6].astype(np.float64), axis=1)
    paid = 10 * (gaps[:-1] - gaps[1:])
    paid[-1] += 1
    assert np.allclose(rewards, paid, atol=1e-4) and max(rewards[:-1]) < 1
    # The same seed and actions are the same episode, in this environment and in another one.
    seen2, rewards2, *_ = drive(env, to_target, seed=3)
    seen3, rewards3, *_ = drive(scene(target=[0.5, 0.5]), to_target, seed=3)
    assert np.array_equal(seen, seen2) and rewards == rewards2
    assert np.array_equal(seen, seen3) and rewards == rewards3
    # Doing nothing is no success: the time limit ends the episode, and nothing was earned.
    still = lambda obs: np.zeros(2, np.float32)  # noqa: E731
    seen, rewards, terminated, truncated, info = drive(env, still, seed=3)
    assert (terminated, truncated, len(rewards)) == (False, True, 200)
    assert info["is_success"] is False and abs(sum(rewards)) < 1e-6
    # Walking away is paid for: the reward is the distance closed, not the distance covered.
    away = lambda obs: (-np.clip(5 * obs[4:6], -1, 1)).astype(np.float32)  # noqa: E731
    _, rewards, *_ = drive(env, away, seed=3, limit=20)
    assert sum(rewards) < -1
    # The agent cannot leave the world: its joints end short of the walls by more than they give.
    seen, _, terminated, _, _ = drive(env, lambda obs: np.array([-1, -1], np.float32), seed=0)  # fmt: skip
    assert not terminated and np.all(np.abs(seen[:, :2]) <= 0.97)
    assert np.min(seen[:, 0]) < -0.9
    # An action past [-1, 1] is the command at its limit.
    a = drive(env, lambda obs: np.array([9, 0], np.float32), seed=0, limit=5)[0]
    b = drive(env, lambda obs: np.array([1, 0], np.float32), seed=0, limit=5)[0]
    assert np.array_equal(a, b)


def test_piscene_draws_a_target_at_each_reset_when_none_is_named(scene):
    env = scene()
    targets = []
    for seed in (0, 1, 0):
        obs, _ = env.reset(seed=seed)
        targets.append(obs[:2] + obs[4:6])
    assert np.array_equal(targets[0], targets[2])
    assert not np.allclose(targets[0], targets[1])
    assert np.all(np.abs(targets) <= 0.96 + 1e-6)
    # Without a new seed the generator goes on: the next episode has another target.
    env.reset(seed=0)
    obs, _ = env.reset()
    assert not np.allclose(obs[:2] + obs[4:6], targets[0])


def push_block(obs):
    """Get behind the block (on its -x side, in line with it), then push it along +x."""
    ax, ay, bx, by = obs[0], obs[1], obs[4], obs[5]
    if ax < bx and abs(ay - by) < 0.03:
        return np.array([1.0, 0.0], np.float32)
    back = -1.0 if ax > bx - 0.15 else 0.0
    return np.array([back, np.clip(20 * (by - ay), -1, 1)], np.float32)


def test_piscene_pushes_a_named_body_to_a_target(scene):
    env = scene(task="push", body="block", target=[0.7, 0.0])
    assert env.observation_space.shape == (11,)
    obs, info = env.reset(seed=1)
    # The agent, the block where the spec put it (at rest), and the target as seen from the block.
    assert np.allclose(obs[4:7], [0.3, 0.0, 0.05], atol=1e-6) and np.all(obs[7:9] == 0)
    assert np.allclose(obs[9:11], [0.4, 0.0], atol=1e-6)
    assert math.isclose(info["distance"], 0.4, rel_tol=1e-6)
    seen, rewards, terminated, truncated, info = drive(env, push_block, seed=1)
    assert terminated and info["is_success"] is True and info["distance"] <= 0.1
    assert seen[-1][4] > 0.59 and sum(rewards) > 1
    # The reward follows a potential: the block's distance to the target plus half the agent's to the
    # block, so coming up to the block is paid for before it moves. Each step pays ten times what it
    # closed of that, and the last one 1 more.
    seen64 = seen.astype(np.float64)
    to_go = np.linalg.norm(seen64[:, 9:11], axis=1)
    apart = np.linalg.norm(seen64[:, 4:6] - seen64[:, 0:2], axis=1)
    potential = to_go + 0.5 * apart
    paid = 10 * (potential[:-1] - potential[1:])
    paid[-1] += 1
    assert np.allclose(rewards, paid, atol=1e-4)
    # Both terms are at work in this episode: the agent closed in on the block and the block on the target.
    assert apart[0] - apart.min() > 0.1 and to_go[0] - to_go[-1] > 0.25
    # The block was moving while it was pushed: its velocity is observed.
    assert np.max(seen[:, 7]) > 0.1
    # Doing nothing leaves the block where it is, and is no success.
    _, _, terminated, truncated, info = drive(env, lambda obs: np.zeros(2, np.float32), seed=1)  # fmt: skip
    assert (terminated, truncated, info["is_success"]) == (False, True, False)
    assert math.isclose(info["distance"], 0.4, abs_tol=1e-3)
    # A body pushed out of the world ends the episode without success, target or not.
    out = scene(task="push", body="block", target=[0.99, 0.0], radius=0.01)
    seen, rewards, terminated, truncated, info = drive(out, push_block, seed=1)
    assert terminated and not truncated and info["is_success"] is False
    assert seen[-1][4] > 1.0


def test_piscene_refuses_kwargs_that_name_no_task_of_the_scene(scene, tmp_path):
    for kwargs, why in [
        ({"task": "fly"}, "task must be one of reach, push, not 'fly'"),
        ({"task": "push"}, r"task push needs body, one of the scene's free bodies \(block, ball\)"),
        ({"task": "push", "body": "wall"}, "task push needs body"),
        ({"task": "push", "body": "pi_agent"}, "task push needs body"),
        ({"body": "block"}, "body is the push task's"),
        ({"target": [1.5, 0]}, r"target \[1\.5, 0\.0\] is outside the world"),
        ({"target": [0, -1.01]}, "is outside the world"),
        ({"target": [0, 0, 0]}, r"target must be \[x, y\], two finite numbers"),
        ({"target": "0,0"}, r"target must be \[x, y\]"),
        ({"target": [0, float("nan")]}, r"target must be \[x, y\]"),
        ({"target": [0, True]}, r"target must be \[x, y\]"),
        ({"radius": 0}, r"radius must be a length in \(0, 2\], not 0"),
        ({"radius": 3}, "radius must be a length"),
        ({"radius": "0.1"}, "radius must be a length"),
        ({"radius": True}, "radius must be a length"),
        ({"start": [0.3, 0.0]}, r"at start \[0\.3, 0\.0\] the agent overlaps block_0"),
        ({"start": [0.99, 0.0]}, r"start \[0\.99, 0\.0\] is outside the world"),
        ({"start": [0.0]}, r"start must be \[x, y\]"),
    ]:  # fmt: skip
        with pytest.raises(ValueError, match=why):
            scene(**kwargs)
    # A start that is free is the start; one nobody named is the free spot nearest the centre.
    env = scene(start=[-0.5, -0.5], target=[0.5, 0.5])
    obs, _ = env.reset(seed=0)
    assert np.all(np.abs(obs[:2] - [-0.5, -0.5]) <= 0.01)
    assert np.array_equal(scene().unwrapped.start, [0.0, 0.0])
    # With a body on the centre the agent starts beside it, at the first spot it does not touch.
    centred = changed(setter("bodies.0.pos", [0.0, 0.0, 0.05]))
    gymnasium = pytest.importorskip("gymnasium")
    path = tmp_path / "centred.xml"
    path.write_text(to_mjcf(validate(centred)))
    start = gymnasium.make("PiScene-v0", scene=str(path)).unwrapped.start
    assert np.array_equal(start, [-0.1, 0.0])
    # A scene filled wall to wall leaves no start.
    filled = changed(setter("bodies", [{"name": "slab", "pos": [0, 0, 0.05], "fixed": True,
                                       "geoms": [{"type": "box", "size": [2.0, 2.0, 0.1]}]}]))  # fmt: skip
    path.write_text(to_mjcf(validate(filled)))
    with pytest.raises(ValueError, match="leaves the agent no free spot"):
        gymnasium.make("PiScene-v0", scene=str(path))
    tiny = changed(lambda v: v.update(world={"size": [0.1, 0.1, 0.5]}, bodies=[
        {"name": "dot", "pos": [0, 0, 0.3], "fixed": True, "geoms": [{"type": "sphere", "radius": 0.01}]}]))  # fmt: skip
    path.write_text(to_mjcf(validate(tiny)))
    assert gymnasium.make("PiScene-v0", scene=str(path), radius=0.05).unwrapped.start.tolist() == [0.0, 0.0]  # fmt: skip


def test_piscene_loads_only_a_scene_the_compiler_wrote(scene, tmp_path):
    gymnasium = pytest.importorskip("gymnasium")
    xml = scene.path.read_text()
    secret = tmp_path / "secret.xml"
    secret.write_text("<mujoco><worldbody><body name='leak'/></worldbody></mujoco>")
    for i, text in enumerate([
        xml.replace("<worldbody>", f'<include file="{secret}"/><worldbody>'),
        xml.replace("</worldbody>", "</worldbody><actuator><motor joint='block'/></actuator>"),
        xml.replace('type="sphere"', 'type="mesh"'),
        "<mujoco/>",
        "",
    ]):  # fmt: skip
        path = tmp_path / f"foreign{i}.xml"
        path.write_text(text)
        with pytest.raises(ValueError, match="is not a compiled scene: "):
            gymnasium.make("PiScene-v0", scene=str(path))
    for missing in (tmp_path / "none.xml", tmp_path):
        with pytest.raises(ValueError, match="is not a file of at most"):
            gymnasium.make("PiScene-v0", scene=str(missing))
    big = tmp_path / "big.xml"
    big.write_text(xml + " " * compiling.SCENE_BYTES)
    with pytest.raises(ValueError, match="is not a file of at most"):
        gymnasium.make("PiScene-v0", scene=str(big))
    # What the environment adds is the agent and its two motors, and nothing else.
    model = scene().unwrapped.model
    assert [model.body(i).name for i in range(model.nbody)] == ["world", "block", "ball", "wall", "pi_agent"]  # fmt: skip
    assert (model.nu, model.nsensor, model.nmesh) == (2, 0, 0)
    assert [model.actuator(i).name for i in range(2)] == ["pi_agent_x", "pi_agent_y"]


def test_piscene_ends_an_episode_whose_state_is_no_longer_finite(scene, mujoco, monkeypatch, tmp_path):  # fmt: skip
    # MuJoCo writes its warning of an unstable simulation into a log in the working directory.
    monkeypatch.chdir(tmp_path)
    env = scene(target=[0.5, 0.5])
    env.reset(seed=0)
    step = mujoco.mj_step

    def diverge(model, data):
        step(model, data)
        data.qvel[0] = np.inf

    monkeypatch.setattr(mujoco, "mj_step", diverge)
    obs, reward, terminated, truncated, info = env.step(np.zeros(2, np.float32))
    assert terminated and not truncated and reward == 0.0
    assert info == {"is_success": False, "distance": -1.0}
    assert np.all(obs == 0) and obs.shape == (6,)


# ---------------------------------------------------------------------------
# The RL jobs on a scene


ONE = "def reward(obs, action, next_obs, info):\n    return -float((next_obs[4] ** 2 + next_obs[5] ** 2) ** 0.5)\n"  # fmt: skip
SMALL = ["--steps", "512", "--rollout", "256", "--epochs", "2", "--hidden", "8", "--eval-episodes", "2"]  # fmt: skip
IMPORT = ["--import", "pi_embodied_services.scenes.env"]


def test_the_isolated_job_trains_on_a_scene_named_by_kwargs_and_records_its_digest(
    mujoco, tmp_path, monkeypatch, capsys
):
    pytest.importorskip("gymnasium")
    from pi_embodied_services.rl import isolated
    from pi_embodied_services.utils import code_exec

    # This host cannot give the program a uid of its own: run it with isolation waived.
    monkeypatch.setenv(code_exec.ALLOW_UNISOLATED_ENV, "1")
    monkeypatch.setattr(code_exec, "sandbox_uid", lambda: None)
    made, status = run_gen(tmp_path, good())
    assert status == 0
    account = json.loads((made / "scene.json").read_text())
    (tmp_path / "reward.py").write_text(ONE)
    monkeypatch.chdir(tmp_path)
    base = ["--env", "PiScene-v0", "--reward", "reward.py", *SMALL]
    out = tmp_path / "job"
    status = isolated.main([*base, "--out", str(out), *IMPORT, "--kwargs", '{"scene": "./out/scene.xml"}'])  # fmt: skip
    assert status == 0, capsys.readouterr().err
    t = json.loads((out / "train.json").read_text())
    # The scene is a file kwarg: recorded under assets by its path and digest, which is the
    # scene job's own digest of the model it compiled, and not among the plain kwargs.
    assert t["kwargs"] == {}
    assert t["assets"] == {"scene": {"file": str((made / "scene.xml").resolve()), "sha256": account["xml"]["sha256"]}}  # fmt: skip
    assert t["assets"]["scene"]["sha256"] == sha(made / "scene.xml")
    assert (t["env"], t["imports"]) == ("PiScene-v0", ["pi_embodied_services.scenes.env"])  # fmt: skip
    assert t["spaces"] == {"obs_dim": 6, "kind": "box", "act_dim": 2}
    assert t["isolation"]["waiver"] == f"{code_exec.ALLOW_UNISOLATED_ENV}=1"
    # The policy was trained in the child and scored here, and the environment reports success.
    assert t["evaluation"]["episodes"] == 2 and t["evaluation"]["success_rate"] is not None  # fmt: skip
    assert t["curve"] and t["curve"][-1]["steps"] == 512
    # The other kwargs are the task's, recorded as given.
    out = tmp_path / "push"
    kwargs = json.dumps({"scene": "./out/scene.xml", "task": "push", "body": "block", "target": [0.7, 0.0]})  # fmt: skip
    assert isolated.main([*base, "--out", str(out), *IMPORT, "--kwargs", kwargs]) == 0
    t = json.loads((out / "train.json").read_text())
    assert t["kwargs"] == {"task": "push", "body": "block", "target": [0.7, 0.0]}
    assert list(t["assets"]) == ["scene"] and t["spaces"]["obs_dim"] == 11
    capsys.readouterr()
    # A scene that failed its audit has no scene.xml to name; kwargs the environment refuses are the
    # job's refusal. (What a job without the import does is in the plain job's test below.)
    args = [*base, "--kwargs", '{"scene": "./out/scene.xml"}']
    for extra, why in [
        ((*IMPORT, "--kwargs", '{"scene": "./out/scene.xml", "task": "fly"}'), "task must be one of reach, push"),
        ((*IMPORT, "--kwargs", '{"scene": "./out/rejected.xml"}'), "is not a file of at most"),
    ]:  # fmt: skip
        assert isolated.main([*args, "--out", str(tmp_path / "no"), *extra]) == 1
        assert why in capsys.readouterr().err
    assert not (tmp_path / "no").exists()


def test_the_plain_training_job_takes_the_scene_too(mujoco, tmp_path, monkeypatch, capsys):  # fmt: skip
    pytest.importorskip("gymnasium")
    from pi_embodied_services.rl import train

    made, status = run_gen(tmp_path, good())
    assert status == 0
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "job"
    status = train.main(["--env", "PiScene-v0", "--out", str(out), *SMALL, *IMPORT,
                         "--kwargs", '{"scene": "./out/scene.xml", "target": [0.5, 0.5]}'])  # fmt: skip
    assert status == 0, capsys.readouterr().err
    t = json.loads((out / "train.json").read_text())
    assert t["kwargs"] == {"target": [0.5, 0.5]}
    assert t["assets"]["scene"]["sha256"] == sha(made / "scene.xml")
    assert t["evaluation"]["success_rate"] is not None
    # The import is what registers the environment: a job of its own process that is not given it
    # does not know PiScene-v0 and trains nothing, and the same job with it does.
    env = {**os.environ, "PYTHONPATH": str(Path(spec.__file__).parents[2])}
    line = [sys.executable, "-m", "pi_embodied_services.rl.train", "--env", "PiScene-v0", *SMALL,
            "--kwargs", '{"scene": "./out/scene.xml"}']  # fmt: skip
    bare = subprocess.run([*line, "--out", "bare"], cwd=tmp_path, env=env, capture_output=True, text=True)  # fmt: skip
    assert bare.returncode != 0 and bare.stderr.strip()
    assert not (tmp_path / "bare" / "train.json").exists()
    named = subprocess.run([*line, "--out", "named", *IMPORT], cwd=tmp_path, env=env, capture_output=True, text=True)  # fmt: skip
    assert named.returncode == 0, named.stderr
    assert json.loads((tmp_path / "named" / "train.json").read_text())["imports"] == IMPORT[1:]  # fmt: skip


def test_piscene_judges_the_pushed_body_where_it_is_and_not_where_its_frame_is(
    mujoco, tmp_path
):
    gymnasium = pytest.importorskip("gymnasium")
    from pi_embodied_services.scenes import env as scenes_env  # noqa: F401 (registers PiScene-v0)

    # The audit passes a body whose frame is outside the world with its geom inside. The block is at
    # x = 0.3; its frame is at 1.5, past the world's edge at 1.
    def offset(v):
        v["bodies"][0].update(pos=[1.5, 0.0, 0.05])
        v["bodies"][0]["geoms"][0]["pos"] = [-1.2, 0.0, 0.0]

    path = tmp_path / "scene.xml"
    path.write_text(to_mjcf(validate(changed(offset))))
    env = gymnasium.make("PiScene-v0", scene=str(path), task="push", body="block", target=[0.7, 0.0])  # fmt: skip
    obs, info = env.reset(seed=1)
    assert np.allclose(obs[4:7], [0.3, 0.0, 0.05], atol=1e-6)
    assert math.isclose(info["distance"], 0.4, rel_tol=1e-6)
    obs, _, terminated, truncated, info = env.step(np.zeros(2, np.float32))
    assert not terminated and not truncated and info["is_success"] is False
    seen, _, terminated, _, info = drive(env, push_block, seed=1)
    assert terminated and info["is_success"] is True


def test_the_audit_fails_a_body_that_ends_in_the_ground(mujoco):
    from pi_embodied_services.scenes import audit as auditing

    # A light ball under a very heavy slab is pressed into the soft ground and stays there: the slack
    # below the ground is for a landing, not for where a body ends.
    def pressed(v):
        v["world"]["size"] = [4.0, 4.0, 3.0]
        v["bodies"] = [
            {"name": "ball", "pos": [0.0, 0.0, 0.3], "geoms": [{"type": "sphere", "radius": 0.3, "mass": 0.1}]},
            {"name": "slab", "pos": [0.0, 0.0, 0.65], "geoms": [{"type": "box", "size": [1.0, 1.0, 0.1], "mass": 1e4}]},
        ]  # fmt: skip

    report = auditing.audit(to_mjcf(validate(changed(pressed))))
    assert report["passed"] is False and "ball" in report["left_world"]

    # A body that lands is in the ground for a moment and ends on it: that passes.
    def dropped(v):
        v["bodies"][0]["pos"][2] = 0.9

    landed = auditing.audit(to_mjcf(validate(changed(dropped))))
    assert landed["passed"] is True and landed["left_world"] == []


# ---------------------------------------------------------------------------
# Articulated assets in a scene (infra/gen_asset)


def test_a_scene_without_assets_compiles_to_the_bytes_it_did_before_there_were_any():
    # The digests of these two specs' models as the compiler wrote them before assets were part of the format.
    for value, digest in (
        (good(), "16c8edbf632f29f65465f832659498da5595457fc6972dac83f9ceb4af955e2f"),
        (one(), "ddcad32ab93b9a9fff594702aa044d90640ad5e18fdf84a883df9201fb6f9ea4"),
    ):
        xml = to_mjcf(validate(value))
        assert hashlib.sha256(xml.encode()).hexdigest() == digest
        assert to_mjcf(validate({**value, "assets": []})) == xml


def test_an_asset_is_written_into_a_scene_behind_its_name_and_read_back():
    value = furnished(placed(), placed("chest", (0.6, -0.5, 0), chest))
    value["assets"][1]["spec"]["mount"] = "mounted"
    xml = to_mjcf(validate(value))
    assert to_mjcf(load(json.dumps(value))) == xml
    # The bodies are written as they are without assets; what is new is the contact flag and the assets after them.
    bare = to_mjcf(validate(good()))
    option = '<option timestep="0.002" gravity="0.0 0.0 -9.81"'
    head = bare[: bare.index("\t</worldbody>")].replace(
        f"{option}/>", f'{option}>\n\t\t<flag filterparent="disable"/>\n\t</option>'
    )
    assert xml.startswith(head)
    _, facts = read_scene(xml)
    assert facts["bodies"] == read_scene(bare)[1]["bodies"]
    assert facts["assets"] == [
        {"name": "cupboard", "root": "cupboard/case", "links": ["cupboard/case", "cupboard/door"],
         "joints": ["cupboard/hinge"], "free": True},
        {"name": "chest", "root": "chest/tub", "links": ["chest/tub", "chest/lid"], "joints": ["chest/hinge"],
         "free": False},
    ]  # fmt: skip
    # A body may be called what a link is called, and two placings of one asset share nothing.
    twice = furnished(placed(), placed("other", (0.5, -0.3, 0)))
    twice["bodies"][0]["name"] = "case"
    assert len(read_scene(to_mjcf(validate(twice)))[1]["assets"]) == 2


def test_a_scene_file_with_an_asset_the_compiler_did_not_write_is_refused():
    xml = to_mjcf(validate(furnished()))
    read_scene(xml)
    door = '<body name="cupboard/door"'
    hinge = '<joint name="cupboard/hinge" type="hinge"'
    flag = '<flag filterparent="disable"/>'
    foreign = [
        (xml.replace(flag, '<flag contact="disable"/>'), "attributes the compiler does not write"),
        (xml.replace(flag, '<flag filterparent="enable"/>'), "contact flag is not the compiler's"),
        (xml.replace(flag, ""), "<option> has 0 elements where the compiler writes 1"),
        (to_mjcf(validate(good())).replace('-9.81"/>', f'-9.81">{flag}</option>'), "<option> has 1 elements where the compiler writes 0"),
        (xml.replace(door, '<body name="cellar/door"'), "a link of the asset cupboard is not named after it"),
        (xml.replace(door, '<body name="cupboard/case"'), "a link of the asset cupboard is not named after it, or is there twice"),
        (xml.replace('name="cupboard/', 'name="block/'), "an asset's name is not one the compiler writes, or is there twice"),
        (xml.replace('name="cupboard/', 'name="Cup/'), "an asset's name is not one the compiler writes"),
        (xml.replace("cupboard/pi_root", "cupboard/root"), "the free joint of the asset cupboard is not its root's"),
        (xml.replace(hinge, '<joint name="cupboard/hinge" type="ball"'), "the joint cupboard/hinge is not a limited hinge or slide"),
        (xml.replace('limited="true"', 'limited="false"'), "is not a limited hinge or slide"),
        (xml.replace(hinge, '<joint name="hinge" type="hinge"'), "a joint of the asset cupboard is not named after it"),
        (xml.replace(hinge, f'{hinge} stiffness="9"'), "attributes the compiler does not write"),
        (xml.replace('ref="0.0"', 'ref="nan"'), "a joint's ref is not 1 numbers"),
        (xml.replace(hinge, '<joint name="other/hinge" type="hinge"'), "a joint of the asset cupboard is not named after it"),
        (xml.replace(hinge, f"<geom/>{hinge}"), "<geom> where the compiler writes <joint>"),
        (xml.replace('name="cupboard/door_0"', 'name="cupboard/door_1"'), "a geom is not named after its link"),
        (xml.replace('name="cupboard/door_0" type="box"', 'name="cupboard/door_0" type="mesh"'), "a geom's type is not one"),
        (xml.replace(door, f'<include file="x.xml"/>{door}'), "<include> where the compiler writes <body>"),
        (xml.replace('<geom name="cupboard/case_0"', '<site name="s"/><geom name="cupboard/case_0"'), "has not 1 to 8 geoms before its links"),
    ]  # fmt: skip
    for text, why in foreign:
        assert text != xml, why
        with pytest.raises(SceneError, match=why):
            read_scene(text)
    # A link with nothing in it, a joint's name used twice, a link with nine geoms.
    start = xml.index("\n", xml.index(door))
    end = xml.index("\t\t\t</body>", start)
    with pytest.raises(SceneError, match="the link cupboard/door has no joint"):
        read_scene(xml[:start] + xml[end:])
    link = xml[xml.index(f"\t\t\t{door}") : xml.index("\t\t</body>\n\t</worldbody>")]  # fmt: skip
    with pytest.raises(SceneError, match="a joint of the asset cupboard is not named after it, or is there twice"):  # fmt: skip
        read_scene(xml.replace(link, link + link.replace("/door", "/flap")))
    geom = link[link.index("\t\t\t\t<geom") : link.index("\t\t\t</body>")]
    nine = "".join(geom.replace("door_0", f"door_{i}") for i in range(9))
    with pytest.raises(SceneError, match="cupboard/door has not 1 to 8 geoms"):
        read_scene(xml.replace(geom, nine))
    # Nothing moves in it, too many of its links, too many assets.
    start, end = xml.index(f"\t\t\t{door}"), xml.index("\t\t</body>\n\t</worldbody>")
    with pytest.raises(SceneError, match="the asset cupboard has no joint"):
        read_scene(xml[:start] + xml[end:])
    link = xml[start:end]
    more = "".join(link.replace("/door", f"/door{i}").replace("/hinge", f"/hinge{i}") for i in range(12))  # fmt: skip
    with pytest.raises(SceneError, match="the asset cupboard has more than 12 links"):
        read_scene(xml.replace(link, more))
    asset = xml[xml.index('\t\t<body name="cupboard/case"') : xml.index("\t</worldbody>")]  # fmt: skip
    many = "".join(asset.replace("cupboard/", f"c{i}/") for i in range(9))
    with pytest.raises(SceneError, match="the scene has 9 assets, not at most 8"):
        read_scene(xml.replace(asset, many))


def test_a_scene_that_holds_assets_is_audited_with_their_joints(mujoco):
    from pi_embodied_services.scenes.audit import audit

    value = furnished(placed(), placed("dresser", (0.5, -0.5, 0), drawer))
    report = audit(to_mjcf(validate(value)))
    assert (report["passed"], report["reasons"], report["at_rest"]) == (True, [], True)
    assert list(report["bodies"]) == ["block", "ball", "wall"]
    assert list(report["assets"]) == ["cupboard", "dresser"]
    cupboard = report["assets"]["cupboard"]
    assert list(cupboard) == ["pos", "quat", "moved", "joints"]
    assert cupboard["pos"] == pytest.approx([-0.5, -0.3, 0], abs=1e-3)
    assert cupboard["moved"] < 1e-3
    assert cupboard["joints"]["hinge"]["rest"] == 0
    assert abs(cupboard["joints"]["hinge"]["end"]) < 1e-3
    # A scene without assets is reported as it was.
    assert "assets" not in audit(to_mjcf(validate(good())))
    # A joint that does not hold still is reported and is no failure of the scene's.
    ajar = furnished(placed("chest", (-0.5, -0.3, 0), chest))
    ajar["assets"][0]["spec"]["joints"][0]["rest"] = 0.9
    report = audit(to_mjcf(validate(ajar)))
    lid = report["assets"]["chest"]["joints"]["hinge"]
    assert report["passed"] and lid["rest"] == 0.9 and abs(lid["end"]) < 0.05
    # An asset placed into a body starts inside it, and one whose lid leaves the world left it, by the name it has here.
    deep = audit(to_mjcf(validate(furnished(placed(pos=(0.3, 0.0, 0.0))))))
    assert not deep["passed"] and "block_0" in deep["reasons"][0] and "cupboard/" in deep["reasons"][0]  # fmt: skip
    out = furnished(placed("chest", (-0.5, 0.85, 0.2), chest))
    out["bodies"] = out["bodies"][:2]
    spec_ = out["assets"][0]["spec"]
    spec_["mount"] = "mounted"
    # Hinged near the wall and let go a little past upright, the lid falls out of the world while the tub stays in.
    spec_["joints"][0].update(range=[0, 3], rest=1.7)
    assert audit(to_mjcf(validate(out)))["left_world"] == ["chest"]


def test_a_scene_with_more_contacts_than_there_is_memory_for_is_refused_by_name(mujoco, tmp_path, monkeypatch, capsys):  # fmt: skip
    from pi_embodied_services.scenes.audit import audit

    # MuJoCo goes on without any contact then: whatever lies on the ground falls through it, and the audit said it left.
    value = furnished(*({"name": f"rack{k}", "pos": [k - 3.0, 3, 1], "spec": rack(11)} for k in range(4)))  # fmt: skip
    value["world"]["size"] = [20, 20, 5]
    out, status = run_gen(tmp_path, value)
    assert status == gen.EXIT_REFUSED and not out.exists()
    shapes = sum(len(b["geoms"]) for b in value["bodies"]) + 4 * 92
    why = f"scenes.gen: the audit of its {shapes} shapes ran out of memory at \\d+ contacts: use fewer shapes, and leave a gap between them"
    assert re.fullmatch(why, capsys.readouterr().err.splitlines()[-1])
    # And one that has too many only later, on its way to rest.
    steps, real = [], mujoco.mj_step

    def full_at_the_third(model, data):
        real(model, data)
        steps.append(1)
        data.warning[mujoco.mjtWarning.mjWARN_CNSTRFULL].number += len(steps) == 3

    monkeypatch.setattr(mujoco, "mj_step", full_at_the_third)
    with pytest.raises(SpecError, match="ran out of memory at"):
        audit(to_mjcf(validate(good())))
    assert len(steps) == 3

    # MuJoCo may also stop altogether, already where the audit looks at the start.
    def none_left(model, data):
        raise mujoco.FatalError("mj_stackAlloc: out of memory, stack overflow")

    monkeypatch.setattr(mujoco, "mj_forward", none_left)
    with pytest.raises(SpecError, match="ran out of memory at 0 contacts"):
        audit(to_mjcf(validate(good())))
    assert len(steps) == 3


def test_the_job_counts_a_scenes_assets(mujoco, tmp_path):
    out, status = run_gen(tmp_path, furnished())
    account = json.loads((out / "scene.json").read_text())
    assert status == 0 and account["passed"] is True
    assert (account["bodies"], account["assets"]) == (3, 1)
    assert (out / "scene.xml").read_text() == to_mjcf(validate(furnished()))


def test_piscene_loads_a_scene_with_an_asset_as_furniture(scene, mujoco):
    ajar = furnished(placed(pos=(0.0, 0.6, 0)))
    ajar["assets"][0]["spec"]["joints"][0]["rest"] = -0.8
    scene.path.write_text(to_mjcf(validate(ajar)))
    env = scene(target=[0.6, -0.6], start=[0.0, -0.1])
    model, data = env.unwrapped.model, env.unwrapped.data
    at = model.joint("cupboard/hinge").qposadr[0]
    # What is observed does not grow by the asset: the agent and the target, and no joint of the cupboard's.
    obs, _ = env.reset(seed=0)
    assert obs.shape == (6,) and data.qpos[at] == -0.8
    # Driven into the open door, the agent pushes it to; a reset puts the joint back at its rest.
    for _ in range(20):
        env.step(np.array([0.0, 1.0], np.float32))
    assert data.qpos[at] > -0.6
    env.reset(seed=0)
    assert data.qpos[at] == -0.8
    _, _, terminated, _, info = drive(env, to_target)
    assert terminated and info["is_success"]
    # An asset is no body to push.
    for name in ("cupboard", "cupboard/case"):
        with pytest.raises(ValueError, match="one of the scene's free bodies"):
            scene(task="push", body=name)
