"""Articulated assets (``infra/gen_asset``): the spec, the compiler, the checks and the job.

The spec and the compiler need no simulator and always run; what loads an asset in MuJoCo is skipped
where MuJoCo is not installed.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import itertools
import json
import math
import re
import signal
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from pi_embodied_services.scenes import (
    asset_check,
    asset_spec,
    gen_asset,
    overlap,
    spec,
)
from pi_embodied_services.scenes import compile as compiler
from pi_embodied_services.scenes.asset_spec import load, validate
from pi_embodied_services.scenes.asset_store import AssetStore
from pi_embodied_services.scenes.compile import (
    SceneError,
    asset_mjcf,
    check_asset_file,
)
from pi_embodied_services.scenes.spec import SpecError


def box(size, pos=(0, 0, 0), **more) -> dict:
    return {"type": "box", "size": list(size), "pos": list(pos), **more}


def cabinet() -> dict:
    """A cabinet on the ground with a door hung 2.5 mm in front of its left edge, which opens outwards."""
    return {
        "version": 1,
        "name": "cabinet",
        "description": "A cabinet with one hinged door.",
        "mount": "standing",
        "links": [
            {
                "name": "case",
                "geoms": [
                    box((0.4, 0.3, 0.02), (0, 0, 0.01)),
                    box((0.4, 0.3, 0.02), (0, 0, 0.49)),
                    box((0.02, 0.3, 0.46), (-0.19, 0, 0.25)),
                    box((0.02, 0.3, 0.46), (0.19, 0, 0.25)),
                    box((0.36, 0.02, 0.46), (0, 0.14, 0.25)),
                ],
            },
            {"name": "door", "geoms": [box((0.396, 0.015, 0.496), (0.2, 0, 0), density=600)]},
        ],
        "joints": [
            {
                "name": "hinge",
                "parent": "case",
                "child": "door",
                "type": "hinge",
                "axis": [0, 0, 1],
                "origin": [-0.2, -0.16, 0.252],
                "range": [-1.6, 0],
                "damping": 0.2,
                "friction_loss": 0.05,
            }
        ],
        "prior": {"mass": [5, 30], "size": [[0.3, 0.2, 0.4], [0.5, 0.4, 0.6]]},
    }  # fmt: skip


def drawer() -> dict:
    """A shell with a drawer that slides out along -y."""
    t, wood = 0.015, {"density": 700}
    return {
        "version": 1,
        "name": "drawer_box",
        "mount": "standing",
        "links": [
            {
                "name": "shell",
                "geoms": [
                    box((0.4, 0.4, t), (0, 0, t / 2), **wood),
                    box((0.4, 0.4, t), (0, 0, 0.2 - t / 2), **wood),
                    box((t, 0.4, 0.17), (-0.1925, 0, 0.1), **wood),
                    box((t, 0.4, 0.17), (0.1925, 0, 0.1), **wood),
                    box((0.37, t, 0.17), (0, 0.1925, 0.1), **wood),
                ],
            },
            {
                "name": "drawer",
                "geoms": [
                    box((0.36, 0.36, 0.01), (0, 0, -0.07), **wood),
                    box((0.36, 0.01, 0.13), (0, -0.175, 0), **wood),
                    box((0.36, 0.01, 0.13), (0, 0.175, 0), **wood),
                ],
            },
        ],
        "joints": [
            {
                "name": "runner",
                "parent": "shell",
                "child": "drawer",
                "type": "slide",
                "axis": [0, -1, 0],
                "origin": [0, 0, 0.1],
                "range": [0, 0.25],
                "damping": 5,
                "friction_loss": 1,
            }
        ],
    }


def chest() -> dict:
    """An open tub with a lid that lies on it, hinged at the back."""
    wood = {"density": 600}
    return {
        "version": 1,
        "name": "lidded_box",
        "mount": "standing",
        "links": [
            {
                "name": "tub",
                "geoms": [
                    box((0.3, 0.2, 0.01), (0, 0, 0.005), **wood),
                    box((0.3, 0.01, 0.14), (0, -0.095, 0.08), **wood),
                    box((0.3, 0.01, 0.14), (0, 0.095, 0.08), **wood),
                    box((0.01, 0.18, 0.14), (-0.145, 0, 0.08), **wood),
                    box((0.01, 0.18, 0.14), (0.145, 0, 0.08), **wood),
                ],
            },
            {"name": "lid", "geoms": [box((0.3, 0.2, 0.01), (0, -0.1, 0.0055), **wood)]},
        ],
        "joints": [
            {
                "name": "hinge",
                "parent": "tub",
                "child": "lid",
                "type": "hinge",
                "axis": [-1, 0, 0],
                "origin": [0, 0.1, 0.1505],
                "range": [0, 1.5],
                "damping": 0.02,
            }
        ],
    }  # fmt: skip


def changed(value: dict, *edits) -> dict:
    """``value`` with each ``(path, new)`` set (``links.0.geoms.1.size``)."""
    for path, new in edits:
        at = value
        *keys, last = path.split(".")
        for key in keys:
            at = at[int(key)] if key.isdigit() else at[key]
        at[int(last) if last.isdigit() else last] = new
    return value


def link(name: str) -> dict:
    return {"name": name, "geoms": [box((0.1, 0.1, 0.1))]}


def joint(name: str, parent: str, child: str) -> dict:
    return {"name": name, "parent": parent, "child": child, "type": "hinge", "axis": [0, 0, 1],
            "origin": [0, 0, 0.2], "range": [0, 1]}  # fmt: skip


# ---------------------------------------------------------------------------
# The spec


def test_an_asset_is_validated_into_its_normal_form_with_every_default_filled_in():
    asset = validate(cabinet())
    s = asset.spec
    assert (asset.name, asset.standing, asset_spec.root_of(s)) == ("cabinet", True, "case")  # fmt: skip
    # A geom is a scene body's geom: water's density when it names no weight.
    assert s["links"][0]["geoms"][0]["density"] == 1000.0
    hinge = s["joints"][0]
    assert (hinge["rest"], hinge["damping"], hinge["friction_loss"]) == (0.0, 0.2, 0.05)
    bare = validate(chest()).spec
    assert (bare["description"], bare["prior"]) == ("", {})
    assert (bare["joints"][0]["damping"], bare["joints"][0]["friction_loss"]) == (0.02, 0.0)  # fmt: skip
    less = chest()
    del less["joints"][0]["damping"]
    assert validate(less).spec["joints"][0]["damping"] == 0.1
    # An axis is a direction: its length is no matter.
    turned = validate(changed(cabinet(), ("joints.0.axis", [0, 0.3, 0.4]))).spec
    assert turned["joints"][0]["axis"] == pytest.approx([0, 0.6, 0.8])
    # The text reads to the same asset, and a normal form is itself a spec of the same asset.
    assert load(json.dumps(cabinet())) == asset == validate(s)


REFUSED = [
    # The shape, and unknown keys at every level.
    ([("extra", 1)], r"the spec has the unknown key 'extra'"),
    ([("links.0.mesh", "a.stl")], r"links\[0\] has the unknown key 'mesh'"),
    ([("links.0.pos", [0, 0, 0])], r"links\[0\] has the unknown key 'pos'"),
    ([("links.0.geoms.0.file", "a.stl")], r"links\[0\]\.geoms\[0\] has the unknown key 'file'"),
    ([("joints.0.stiffness", 3)], r"joints\[0\] has the unknown key 'stiffness'"),
    ([("prior.colour", "red")], r"prior has the unknown key 'colour'"),
    ([("links.0", "case")], r"links\[0\] must be an object"),
    ([("joints.0", None)], r"joints\[0\] must be an object"),
    ([("prior", [5, 30])], r"prior must be an object"),
    ([("version", 3)], r"^version must be 1"),
    ([("version", True)], r"^version must be 1"),
    ([("version", 1.0)], r"^version must be 1"),
    ([("mount", "hanging")], r"^mount must be one of standing, mounted"),
    ([("mount", ["standing"])], r"^mount must be one of"),
    ([("description", "<b>")], r"^description must be at most 400 characters"),
    # Counts.
    ([("links", [])], r"^links must be a list of 2 to 12 links"),
    ([("links", [link("case")])], r"^links must be a list of 2 to 12 links"),
    ([("links", [link(f"l{i}") for i in range(13)])], r"^links must be a list of 2 to 12 links"),
    ([("joints", [])], r"^joints must be a list of 1 to 11 joints"),
    ([("joints", {})], r"^joints must be a list of 1 to 11 joints"),
    ([("joints", [joint(f"j{i}", "case", "door") for i in range(12)])], r"^joints must be a list of 1 to 11"),
    ([("links.0.geoms", [])], r"links\[0\]\.geoms must be a list of 1 to 8 geoms"),
    ([("links.0.geoms", [box((0.1, 0.1, 0.1))] * 9)], r"links\[0\]\.geoms must be a list of 1 to 8 geoms"),
    # Names.
    ([("name", 'a"><include/>')], r"^name must be a name of lower-case"),
    ([("links.0.name", "pi_root")], r"links\[0\]\.name is pi_root"),
    ([("links.0.name", "world")], r"links\[0\]\.name is world"),
    ([("links.0.name", "a/b")], r"links\[0\]\.name must be a name"),
    ([("joints.0.name", "../x")], r"joints\[0\]\.name must be a name"),
    ([("joints.0.parent", 3)], r"joints\[0\]\.parent must be a name"),
    ([("links.1.name", "case")], r"links\[1\]\.name case is used twice"),
    ([("links", [link("a"), link("b"), link("c")]), ("joints", [joint("j", "a", "b"), joint("j", "a", "c")])],
     r"joints\[1\]\.name j is used twice"),
    # The tree.
    ([("joints.0.parent", "frame")], r"joints\[0\]\.parent frame is not one of the links"),
    ([("joints.0.child", "lid")], r"joints\[0\]\.child lid is not one of the links"),
    ([("links", [link("a"), link("b"), link("c")]), ("joints", [joint("j", "a", "c"), joint("k", "b", "c")])],
     r"joints\[1\]\.child c already hangs on joints\[0\]: a link has one parent"),
    ([("links", [link("a"), link("b"), link("c")]), ("joints", [joint("j", "a", "b")])],
     r"links a, c are the child of no joint: exactly one link is the root"),
    ([("links", [link("a"), link("b")]), ("joints", [joint("j", "a", "b"), joint("k", "b", "a")])],
     r"joints make a cycle of the links a, b"),
    ([("links", [link("a"), link("b"), link("c")]), ("joints", [joint("j", "b", "c"), joint("k", "c", "b")])],
     r"joints make a cycle of the links b, c"),
    ([("links", [link("a"), link("b")]), ("joints", [joint("j", "b", "b")])], r"joints make a cycle of the links b"),
    # A joint's numbers.
    ([("joints.0.type", "ball")], r"joints\[0\]\.type must be one of hinge, slide"),
    ([("joints.0.type", None)], r"joints\[0\]\.type must be one of"),
    ([("joints.0.axis", [0, 0, 0])], r"joints\[0\]\.axis has no direction: its length is 0"),
    ([("joints.0.axis", [0, 0, 5e-4])], r"joints\[0\]\.axis has no direction"),
    ([("joints.0.axis", [0, 0, 2])], r"joints\[0\]\.axis\[2\] must be in \[-1, 1\]"),
    ([("joints.0.axis", [0, 1])], r"joints\[0\]\.axis must be a list of 3 numbers"),
    ([("joints.0.origin", [0, 0, 11])], r"joints\[0\]\.origin\[2\] must be in \[-10, 10\]"),
    ([("joints.0.range", [0, 0])], r"joints\[0\]\.range is empty: its low end 0 is not below its high end 0"),
    ([("joints.0.range", [0, -1.6])], r"joints\[0\]\.range is empty"),
    ([("joints.0.range", [-1.6])], r"joints\[0\]\.range must be a list of 2 numbers"),
    ([("joints.0.range", [-4, 0])], r"joints\[0\]\.range\[0\] must be in \[-3\.14159, 3\.14159\]"),
    ([("joints.0.type", "slide"), ("joints.0.range", [0, 2.5])], r"joints\[0\]\.range\[1\] must be in \[-2, 2\]"),
    ([("joints.0.range", [-1.6, float("nan")])], r"joints\[0\]\.range\[1\] must be a finite number"),
    ([("joints.0.rest", 0.1)], r"joints\[0\]\.rest 0\.1 is outside the joint's range \[-1\.6, 0\]"),
    ([("joints.0.rest", -1.7)], r"joints\[0\]\.rest -1\.7 is outside the joint's range"),
    # The default rest is held to the range too.
    ([("joints.0.range", [0.1, 1])], r"joints\[0\]\.rest 0 is outside the joint's range \[0\.1, 1\]"),
    ([("joints.0.damping", -1)], r"joints\[0\]\.damping must be in \[0, 1000\]"),
    ([("joints.0.damping", 1001)], r"joints\[0\]\.damping must be in"),
    ([("joints.0.friction_loss", float("inf"))], r"joints\[0\]\.friction_loss must be a finite number"),
    ([("joints.0.friction_loss", True)], r"joints\[0\]\.friction_loss must be a number"),
    # A geom's, by the scene's own checks.
    ([("links.1.geoms.0.size", [0.4, 0.001, 0.4])], r"links\[1\]\.geoms\[0\]\.size\[1\] must be in \[0\.002, 10\]"),
    ([("links.1.geoms.0.type", "mesh")], r"links\[1\]\.geoms\[0\]\.type must be one of"),
    # The prior.
    ([("prior.mass", [5, 5])], r"prior\.mass is empty"),
    ([("prior.mass", [0, 5])], r"prior\.mass\[0\] must be in \[0\.0001, 10000\]"),
    ([("prior.size", [0.3, 0.5])], r"prior\.size\[0\] must be a list of 3 numbers"),
    ([("prior.size", [[1, 1, 1]])], r"prior\.size must be the lowest and the highest size"),
    ([("prior.size", [[0.1, 0.5, 0.1], [0.2, 0.4, 0.2]])], r"prior\.size is empty along y: 0\.5 is not below 0\.4"),
]  # fmt: skip


@pytest.mark.parametrize("edits, why", REFUSED)
def test_an_asset_is_refused_for_each_thing_wrong_with_it(edits, why):
    with pytest.raises(SpecError, match=why):
        validate(changed(cabinet(), *edits))
    # Inside a scene the same refusal says where the asset is.
    with pytest.raises(SpecError, match=r"assets\[3\]\.spec"):
        validate(changed(cabinet(), *edits), "assets[3].spec.")


def test_a_required_key_left_out_and_text_that_is_no_spec_are_refused():
    for path in ("version", "name", "mount", "links", "joints"):
        value = cabinet()
        del value[path]
        with pytest.raises(SpecError, match=f"the spec needs {path}"):
            validate(value)
    for key in ("name", "parent", "child", "type", "axis", "origin", "range"):
        value = cabinet()
        del value["joints"][0][key]
        with pytest.raises(SpecError, match=rf"joints\[0\] needs {key}"):
            validate(value)
    text = json.dumps(cabinet())
    for bad, why in [
        ("{", "the spec is not JSON"),
        ("[]", "the spec must be an object"),
        (text.replace('"rest"', '"rest"').replace('"damping": 0.2', '"damping": NaN'), "NaN is no JSON number"),
        (text.replace('"damping": 0.2', '"damping": 0.2, "damping": 0.3'), "gives the key 'damping' twice"),
        (text + " " * asset_spec.ASSET_BYTES, r"the spec is \d+ bytes; at most 65536 are taken"),
    ]:  # fmt: skip
        with pytest.raises(SpecError, match=why):
            load(bad)


def test_the_extent_at_rest_follows_the_joints_to_their_rest():
    # Closed, the lid lies on the tub; at rest open by a quarter turn it stands up behind it.
    low, high = asset_spec.extent(validate(chest()).spec)
    assert low == pytest.approx([-0.15, -0.1, 0]) and high == pytest.approx([0.15, 0.1, 0.161])  # fmt: skip
    opened = changed(chest(), ("joints.0.rest", math.pi / 2), ("joints.0.range", [0, 3]))  # fmt: skip
    low, high = asset_spec.extent(validate(opened).spec)
    assert high == pytest.approx([0.15, 0.1105, 0.3505])
    # A slide's child is where its rest puts it, along the axis.
    out = changed(drawer(), ("joints.0.rest", 0.2))
    assert asset_spec.extent(validate(out).spec)[0] == pytest.approx([-0.2, -0.38, 0])
    # A chain adds up: each link's frame is in its parent's, turned with it.
    chain = {"version": 1, "name": "arm", "mount": "mounted", "links": [link("a"), link("b"), link("c")],
             "joints": [{**joint("j", "a", "b"), "axis": [0, 1, 0], "range": [0, 3], "rest": math.pi / 2},
                        {**joint("k", "b", "c"), "origin": [0, 0, 0.3]}]}  # fmt: skip
    boxes = {name: (lo, hi) for name, _, lo, hi in asset_spec.rest_boxes(validate(chain).spec)}  # fmt: skip
    # b stands 0.2 above a and is turned so that its z is the asset's x: c is 0.3 along that.
    assert boxes["c"][0] == pytest.approx([0.25, -0.05, 0.15])


# ---------------------------------------------------------------------------
# The compiler

GOLDEN = """<mujoco model="two">
\t<compiler angle="radian"/>
\t<option timestep="0.002" gravity="0.0 0.0 -9.81">
\t\t<flag filterparent="disable"/>
\t</option>
\t<custom>
\t\t<numeric name="pi_asset_format" data="1.0"/>
\t</custom>
\t<worldbody>
\t\t<geom name="pi_ground" type="plane" size="1.2 1.2 0.05" friction="1.0 0.005 0.0001" rgba="0.8 0.8 0.8 1.0"/>
\t\t<body name="base" pos="0.0 0.0 0.1" quat="1.0 0.0 0.0 0.0">
\t\t\t<freejoint name="pi_root"/>
\t\t\t<geom name="base_0" type="box" size="0.1 0.1 0.1" pos="0.0 0.0 0.0" quat="1.0 0.0 0.0 0.0" mass="2.0" friction="1.0 0.005 0.0001" rgba="0.5 0.5 0.5 1.0"/>
\t\t\t<body name="slider" pos="0.0 0.0 0.35" quat="1.0 0.0 0.0 0.0">
\t\t\t\t<joint name="lift" type="slide" axis="0.0 0.0 1.0" limited="true" range="0.0 0.2" ref="0.05" damping="1.0" frictionloss="3.0" solimplimit="0.99 0.999 0.001" solimpfriction="0.999 0.999 0.001"/>
\t\t\t\t<geom name="slider_0" type="sphere" size="0.02" pos="0.0 0.0 0.0" quat="1.0 0.0 0.0 0.0" density="1000.0" friction="1.0 0.005 0.0001" rgba="0.5 0.5 0.5 1.0"/>
\t\t\t</body>
\t\t</body>
\t</worldbody>
</mujoco>
"""


def two() -> dict:
    return {
        "version": 1,
        "name": "two",
        "mount": "standing",
        "links": [
            {"name": "base", "geoms": [box((0.2, 0.2, 0.2), mass=2)]},
            {"name": "slider", "geoms": [{"type": "sphere", "radius": 0.02}]},
        ],
        "joints": [
            {"name": "lift", "parent": "base", "child": "slider", "type": "slide", "axis": [0, 0, 1],
             "origin": [0, 0, 0.3], "range": [0, 0.2], "rest": 0.05, "damping": 1, "friction_loss": 3}
        ],
    }  # fmt: skip


def test_the_compiler_writes_the_same_bytes_for_the_same_asset():
    xml = asset_mjcf(validate(two()))
    assert xml == GOLDEN == asset_mjcf(load(json.dumps(two(), sort_keys=True)))
    # Neither the words nor the prior reach the model; the order of the links does not change the tree.
    said = {**two(), "description": "Words.", "prior": {"mass": [1, 5]}}
    assert asset_mjcf(validate(said)) == xml
    assert asset_mjcf(validate({**two(), "links": two()["links"][::-1]})) == xml
    # Mounted: fixed at the origin, and no ground. Held: a standing one without its free joint, where it stands.
    mounted = asset_mjcf(validate({**two(), "mount": "mounted"}))
    assert "pi_ground" not in mounted and "freejoint" not in mounted
    assert '<body name="base" pos="0.0 0.0 0.0"' in mounted
    # And with room for the matrix of the contacts' solver, which the checks turn on.
    held = asset_mjcf(validate(two()), hold=True)
    size = (
        '\t<compiler angle="radian"/>\n',
        '\t<compiler angle="radian"/>\n\t<size memory="256M"/>\n',
    )
    assert held == xml.replace('\t\t\t<freejoint name="pi_root"/>\n', "").replace(*size)
    tags = {el.tag for el in ET.fromstring(asset_mjcf(validate(cabinet()))).iter()}
    assert tags == {"mujoco", "compiler", "option", "flag", "custom", "numeric", "worldbody", "geom", "body",
                    "freejoint", "joint"}  # fmt: skip
    with pytest.raises(TypeError, match="takes a validated asset"):
        asset_mjcf(two())


def test_links_nest_as_the_joints_say_and_siblings_close_before_the_next():
    value = {"version": 1, "name": "tree", "mount": "mounted",
             "links": [link(n) for n in ("d", "c", "b", "a", "e")],
             "joints": [joint("ab", "a", "b"), joint("bc", "b", "c"), joint("ad", "a", "d"), joint("de", "d", "e")]}  # fmt: skip
    root = ET.fromstring(asset_mjcf(validate(value))).find("worldbody/body")

    def tree(body):
        return {body.attrib["name"]: [tree(b) for b in body.findall("body")]}

    assert tree(root) == {"a": [{"b": [{"c": []}]}, {"d": [{"e": []}]}]}


def test_an_asset_file_is_taken_only_when_it_is_what_the_compiler_writes_for_the_spec():
    asset = validate(two())
    check_asset_file(GOLDEN.encode(), asset)
    for bad in (
        GOLDEN.replace('ref="0.05"', 'ref="0.06"'),
        GOLDEN.replace("</worldbody>", '<include file="x.xml"/></worldbody>'),
        GOLDEN + "\n",
        asset_mjcf(asset, hold=True),
    ):
        with pytest.raises(SceneError, match="not the compiler's model of the asset two"):  # fmt: skip
            check_asset_file(bad.encode(), asset)


# ---------------------------------------------------------------------------
# The checks


@pytest.fixture
def mujoco():
    return pytest.importorskip("mujoco")


def checked(value: dict) -> dict:
    return asset_check.check(validate(value))


def failed(report: dict) -> dict[str, str]:
    """The failed tests' reasons and sentences."""
    return {t["reason"]: t["detail"] for t in report["tests"].values() if t["status"] == "failed"}  # fmt: skip


def test_the_model_is_made_at_rest_and_its_joints_read_in_the_specs_numbers(mujoco):
    opened = validate(changed(chest(), ("joints.0.rest", 0.9)))
    model = mujoco.MjModel.from_xml_string(asset_mjcf(opened))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    at = model.joint("hinge").qposadr[0]
    assert data.qpos[at] == model.qpos0[at] == 0.9
    lid = data.geom_xpos[model.geom("lid_0").id].copy()
    # The spec's own reading of the pose is the simulator's, and the closed lid is where a closed one is made.
    boxes = [b for b in asset_spec.rest_boxes(opened.spec) if b[0] == "lid"]
    assert (boxes[0][2][2] + boxes[0][3][2]) / 2 == pytest.approx(lid[2])
    data.qpos[at] = 0
    mujoco.mj_forward(model, data)
    closed = mujoco.MjModel.from_xml_string(asset_mjcf(validate(chest())))
    there = mujoco.MjData(closed)
    mujoco.mj_forward(closed, there)
    assert data.geom_xpos[model.geom("lid_0").id] == pytest.approx(there.geom_xpos[closed.geom("lid_0").id])  # fmt: skip


def arm() -> dict:
    """Three bent links and one that slides off the last, none of its joints at zero at rest."""

    def bent(j, axis, rest):
        return {**j, "axis": axis, "range": [-2, 2], "rest": rest}

    return {
        "version": 1, "name": "arm", "mount": "mounted",
        "links": [{"name": n, "geoms": [box((0.04, 0.06, 0.2), (0.01, 0, 0.1))]} for n in ("a", "b", "c", "d")],
        "joints": [bent(joint("ab", "a", "b"), [0, 1, 0], 0.7), bent(joint("bc", "b", "c"), [1, 0, 1], -0.9),
                   {**bent(joint("cd", "c", "d"), [0, 1, 1], 0.1), "type": "slide"}],
    }  # fmt: skip


def test_a_chain_at_rest_is_where_the_simulator_puts_it(mujoco):
    asset = validate(arm())
    held = asset_check._Held(asset, hold=True)
    held.rest()
    for name, i, low, high in asset_spec.rest_boxes(asset.spec):
        g = held.model.geom(f"{name}_{i}").id
        reach = abs(held.data.geom_xmat[g].reshape(3, 3)) @ held.model.geom_size[g]
        assert low == pytest.approx(held.data.geom_xpos[g] - reach), name
        assert high == pytest.approx(held.data.geom_xpos[g] + reach), name


def test_a_joint_is_pushed_for_all_it_moves_and_where_that_is_farthest_from_its_axis(mujoco):  # fmt: skip
    held = asset_check._Held(validate(arm()), hold=True)
    joints = {j["name"]: j for j in validate(arm()).spec["joints"]}
    one = 0.04 * 0.06 * 0.2 * 1000
    for name, child, links in (("ab", "b", "bcd"), ("bc", "c", "cd"), ("cd", "d", "d")):  # fmt: skip
        mass, geoms = held.moved(child)
        assert mass == pytest.approx(len(links) * one)
        assert [held.model.geom(g).name for g in geoms] == [f"{n}_0" for n in links]
    # Read at rest, wherever the joints were left.
    _, geoms = held.moved("b")
    far = held.lever(joints["ab"], geoms)
    held.data.qpos[:] = 1.5
    mujoco.mj_forward(held.model, held.data)
    assert held.lever(joints["ab"], geoms) == pytest.approx(far)
    assert held.lever(joints["cd"], held.moved("d")[1]) == 1.0
    # A door's height is no part of its lever: the far edge is 0.398 m from the hinge, half its thickness off.
    door = asset_check._Held(validate(cabinet()), hold=True)
    lever = door.lever(cabinet()["joints"][0], door.moved("door")[1])
    assert lever == pytest.approx(math.hypot(0.398, 0.0075))


def test_a_part_reaches_as_far_as_its_farthest_point(mujoco):
    import numpy as np

    rng = np.random.default_rng(0)
    ball = {"type": "sphere", "radius": 0.02}
    pill = {"type": "capsule", "radius": 0.02, "length": 0.05}

    def lever(geom, **joint) -> float:
        held = asset_check._Held(validate(pair(box((0.1, 0.1, 0.02)), geom, **joint)), hold=True)  # fmt: skip
        return held.lever({"name": "turn", "type": "hinge"}, held.moved("part")[1])

    # Turned about its own axis, a dial is pushed at its rim, and not at the corner of a box around it.
    for dial in (rod(0.02, 0.03), ball, pill):
        assert 0.02 <= lever(dial) <= 0.02 * 1.002
    for geom in (ball, pill):
        assert lever({**geom, "pos": [0.1, 0, 0.3]}) == pytest.approx(0.12)
    assert lever(pill, axis=[1, 0, 0]) == pytest.approx(0.045)
    # A box about each of its own axes: its other two sides count.
    for axis, sides in (([1, 0, 0], (0.1, 0.15)), ([0, 1, 0], (0.05, 0.15)), ([0, 0, 1], (0.05, 0.1))):  # fmt: skip
        assert lever(box((0.1, 0.2, 0.3)), axis=axis) == pytest.approx(math.hypot(*sides))  # fmt: skip
    # A rod turned about an axis across it, whichever way its own frame is rolled; and one at any angle.
    for roll in (0, 0.4, math.pi / 4):
        spun = rod(0.02, 0.3, quat=[math.cos(roll / 2), 0, 0, math.sin(roll / 2)])
        assert lever(spun, axis=[1, 0, 0]) == pytest.approx(math.hypot(0.15, 0.02), rel=2e-3)  # fmt: skip
    turn = np.linspace(0, 2 * math.pi, 3600)
    for _ in range(20):
        radius, length = rng.uniform(0.005, 0.2, 2)
        axis, at = rng.normal(size=3), rng.uniform(-0.2, 0.2, 3)
        axis /= np.linalg.norm(axis)
        rim = np.stack((radius * np.cos(turn), radius * np.sin(turn), np.zeros_like(turn)), axis=1)  # fmt: skip
        points = at + np.concatenate((rim + [0, 0, length / 2], rim - [0, 0, length / 2]))  # fmt: skip
        real = np.linalg.norm(np.cross(points, axis), axis=1).max()
        got = lever(rod(radius, length, pos=at.tolist()), axis=axis.tolist())
        assert real - 1e-6 <= got <= real + radius / 500


def test_a_push_gives_no_more_than_a_hand_does(mujoco):
    heavy = changed(drawer(), ("links.1.geoms.0", box((0.36, 0.36, 0.01), (0, 0, -0.07), mass=20)))  # fmt: skip
    force = checked(heavy)["tests"]["joints_move"]["readings"]["force_n"]["runner"]
    assert force == asset_check.PUSH_MAX == 60
    light = checked(drawer())["tests"]["joints_move"]["readings"]["force_n"]["runner"]
    assert light == pytest.approx(2 + 1.5 * 9.81 * 700 * 0.36 * 0.01 * (0.36 + 2 * 0.13))  # fmt: skip


def test_a_part_that_swings_into_the_ground_collides_on_its_sweep(mujoco):
    # A flap hinged 0.1 m up a standing block, 0.3 m long: straight down it would be 0.2 m under the ground.
    flap = {
        "version": 1, "name": "flap", "mount": "standing",
        "links": [{"name": "block", "geoms": [box((0.3, 0.3, 0.3), (0, 0, 0.15))]},
                  {"name": "leaf", "geoms": [box((0.3, 0.3, 0.01), (0.155, 0, 0), mass=0.2)]}],
        "joints": [{"name": "hinge", "parent": "block", "child": "leaf", "type": "hinge", "axis": [0, 1, 0],
                    "origin": [0.16, 0, 0.1], "range": [0, 1.5], "friction_loss": 2}],
    }  # fmt: skip
    found = failed(checked(flap))
    assert "pi_ground and leaf_0 overlap by 0.2" in found["collides_on_sweep"]
    assert set(found) == {"collides_on_sweep", "falls_short"}


@pytest.mark.parametrize("make", [cabinet, drawer, chest])
@pytest.mark.parametrize("mount", ["standing", "mounted"])
def test_a_sound_asset_is_verified_standing_and_mounted(mujoco, make, mount):
    report = checked({**make(), "mount": mount})
    assert (report["verdict"], report["reasons"]) == ("verified", [])
    tests = report["tests"]
    assert list(tests) == list(asset_check.TESTS)
    away = {n for n, t in tests.items() if t["status"] == "not_applicable"}
    assert away == ({"stays_upright", "stays_put"} if mount == "mounted" else set()) | (
        set() if make is cabinet else {"mass_as_expected", "size_as_expected"}
    )
    assert {t["status"] for n, t in tests.items() if n not in away} == {"passed"}
    assert (report["checks"], report["mujoco"]) == (asset_check.CHECKS, mujoco.__version__)  # fmt: skip
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    if make is cabinet:
        assert tests["mass_as_expected"]["readings"]["mass_kg"] == pytest.approx(15.399744)  # fmt: skip
        assert tests["size_as_expected"]["readings"]["size_m"] == pytest.approx([0.4, 0.3175, 0.5])  # fmt: skip
        # The door was pushed to both its ends and stopped there.
        reached = tests["joints_move"]["readings"]["reached"]
        assert reached["hinge.low"] == pytest.approx(-1.6, abs=0.05)
        assert reached["hinge.high"] == pytest.approx(0, abs=0.05)
    # The same asset gives the same report.
    assert checked({**make(), "mount": mount}) == report


def tiny(mass: float, size) -> dict:
    """A tub with a pin of ``size`` that slides up out of the air above it."""
    pin = {"name": "pin", "geoms": [box(size, mass=mass)]}
    return changed(chest(), ("mount", "mounted"), ("links.1", pin), ("joints.0.child", "pin"),
                   ("joints.0.type", "slide"), ("joints.0.axis", [0, 0, 1]), ("joints.0.origin", [0, 0, 0.3]),
                   ("joints.0.range", [0, 0.1]), ("joints.0.friction_loss", 0.02))  # fmt: skip


def pendulum() -> dict:
    """A weight on a frictionless hinge, let go 0.02 rad off its lowest point."""
    bob = {"name": "bob", "geoms": [box((0.02, 0.02, 0.02), (0, 0, -0.1), mass=0.1)]}
    return changed(chest(), ("mount", "mounted"), ("links.1", bob), ("joints.0.child", "bob"),
                   ("joints.0.axis", [1, 0, 0]), ("joints.0.origin", [0, -0.3, 0.3]), ("joints.0.rest", 0.02),
                   ("joints.0.range", [-0.02, 1]), ("joints.0.damping", 0))  # fmt: skip


def slope() -> dict:
    """A light board with a heavy block let go on a steep rail above it."""
    return {
        "version": 1, "name": "slope", "mount": "standing",
        "links": [{"name": "base", "geoms": [box((1.2, 0.6, 0.02), (0, 0, 0.01), mass=0.5)]},
                  {"name": "block", "geoms": [box((0.1, 0.1, 0.1), mass=20)]}],
        "joints": [{"name": "rail", "parent": "base", "child": "block", "type": "slide",
                    "axis": [-math.cos(1), 0, -math.sin(1)], "origin": [0.2, 0, 0.6], "range": [0, 0.4], "damping": 0}],
    }  # fmt: skip


def pair(parent: dict, child: dict, **joint) -> dict:
    """Two links of one geom each, the first fixed to the world, with a hinge about z at its middle."""
    return {
        "version": 1, "name": "pair", "mount": "mounted",
        "links": [{"name": "base", "geoms": [parent]}, {"name": "part", "geoms": [child]}],
        "joints": [{"name": "turn", "parent": "base", "child": "part", "type": "hinge", "axis": [0, 0, 1],
                    "origin": [0, 0, 0], "range": [-1, 1], **joint}],
    }  # fmt: skip


def rod(radius: float, length: float, **more) -> dict:
    return {"type": "cylinder", "radius": radius, "length": length, **more}


def wheel() -> dict:
    """A solid wheel on its axle: MuJoCo lists no contact for the two."""
    return pair(rod(0.01, 0.2), rod(0.05, 0.03))


def pierced() -> dict:
    """A bar through a solid block, which MuJoCo lists no contact for."""
    return pair(box((0.3, 0.3, 0.1)), box((0.01, 0.01, 0.4)), type="slide", origin=[0.0625, -0.0375, -0.0125],
                range=[-0.05, 0.05], damping=1, friction_loss=1)  # fmt: skip


def panels(at=0.0131) -> dict:
    """A panel as thin as a geom may be that slides through another, ``at`` between two poses of the grid."""
    thin = (0.002, 0.1, 0.1)
    return pair(box(thin, (at, 0, 0)), box(thin), type="slide", axis=[1, 0, 0], range=[0, 0.3])  # fmt: skip


def scraping(low=0.0005, **joint) -> dict:
    """The drawer hung so low that its floor is ``low`` metres in its shell's."""
    return changed(drawer(), ("joints.0.origin", [0, 0, 0.09 - low]), *((f"joints.0.{k}", v) for k, v in joint.items()))  # fmt: skip


def posts() -> dict:
    """A bar that slides against two posts, the second 0.1 mm nearer than the first."""
    bar = pair(box((0.6, 0.4, 0.02)), box((0.02, 0.3, 0.02), (0, 0, 0.1)), type="slide", axis=[1, 0, 0], range=[0, 0.3])  # fmt: skip
    bar["links"][0]["geoms"] += [box((0.02, 0.02, 0.2), (x, y, 0.11)) for x, y in ((0.1501, 0.1), (0.15, -0.1))]  # fmt: skip
    return bar


def trunk(**joint) -> dict:
    """A trunk's lid of 18 kg, more than a hand can lift at its edge."""
    return {
        "version": 1, "name": "trunk", "mount": "mounted",
        "links": [{"name": "tub", "geoms": [box((0.9, 0.5, 0.02), (0, 0, 0.01))]},
                  {"name": "lid", "geoms": [box((0.9, 0.5, 0.04), (0, -0.25, 0))]}],
        "joints": [{"name": "hinge", "parent": "tub", "child": "lid", "type": "hinge", "axis": [-1, 0, 0],
                    "origin": [0, 0.25, 0.4], "range": [0, 1.5], **joint}],
    }  # fmt: skip


def propped() -> dict:
    """The trunk with its lid half a radian open on a post that does not let it shut."""
    posts = [{"type": "capsule", "radius": 0.02, "length": 0.58, "pos": [0, -0.2, 0.3098]}]  # fmt: skip
    value = changed(trunk(), ("joints.0.rest", 0.5))
    value["links"][0]["geoms"] += posts
    return value


def knob(**joint) -> dict:
    """A knob that turns freely, 1 mm off its base."""
    return pair(box((0.1, 0.1, 0.02)), rod(0.02, 0.03), origin=[0, 0, 0.026], range=[-3, 3], **joint)  # fmt: skip


SPHERE = {"type": "sphere", "radius": 0.0025, "mass": 0.0011}
#: Per named reason an asset made to fail for it: the asset, words of the finding, the verdict, and every
#: reason it fails for. Where a defect has consequences (a door that starts inside its case is thrown
#: open), they are all listed: no test keeps quiet because another spoke.
BAD = [
    ("implausible_mass", lambda: tiny(8e-4, (0.01, 0.01, 0.01)), "the link pin weighs 0.0008 kg, under 0.001 kg",
     "failed", set()),
    ("implausible_mass", lambda: tiny(0.2, (0.01, 0.01, 0.01)), r"the link pin weighs 0.2 kg, 2e+05 kg/m^3",
     "failed", set()),
    ("implausible_mass", lambda: tiny(0.002, (0.1, 0.1, 0.1)), r"the link pin weighs 0.002 kg, 2 kg/m^3",
     "failed", set()),
    ("implausible_inertia", lambda: tiny(1.05e-3, (0.002, 0.002, 0.012)), "the link pin has the principal inertias 7e-10",
     "failed", set()),
    # 1.5 mm: a contact between boxes reports half of it, which would pass.
    ("interpenetrates", lambda: changed(cabinet(), ("joints.0.origin", [-0.2, -0.156, 0.252])),
     "case_0 and door_0 overlap by 0.0015 m at rest", "failed", {"opens_by_itself", "collides_on_sweep"}),
    ("interpenetrates", wheel, "base_0 and part_0 overlap by 0.06 m at rest (in the root's frame base_0 spans x -0.01 to 0.01, y -0.01 to 0.01, z -0.",
     "failed", {"collides_on_sweep"}),
    ("interpenetrates", pierced, "base_0 and part_0 overlap by 0.0925 m at rest", "failed", {"collides_on_sweep"}),
    ("does_not_settle", pendulum, "it still moves at", "failed", set()),
    ("topples", lambda: changed(cabinet(), ("links.0.geoms.4", box((0.36, 0.3, 0.05), (0, 0.3, 0.45), mass=30)), ("prior", {})),
     "with nothing pushing it, over 0.1", "failed", {"slides_away", "opens_by_itself"}),
    ("slides_away", slope, "over the ground with nothing pushing it, over 0.01", "failed",
     {"topples", "opens_by_itself", "passes_limit"}),
    ("opens_by_itself", lambda: changed(chest(), ("joints.0.rest", 0.9)), "the joint hinge leaves its rest 0.9 by -0.9",
     "failed", set()),
    ("mass_outside_prior", lambda: changed(cabinet(), ("prior.mass", [1, 2])),
     "the asset weighs 15.4 kg, outside its prior [1, 2]", "partial", set()),
    ("size_outside_prior", lambda: changed(cabinet(), ("prior.size", [[0.3, 0.2, 0.6], [0.5, 0.4, 0.7]])),
     "the asset is 0.5 m along z at rest, outside its prior [0.6, 0.7]", "partial", set()),
    ("mass_outside_prior", lambda: changed(cabinet(), ("prior.mass", [20, 30])),
     "the asset weighs 15.4 kg, outside its prior [20, 30]", "partial", set()),
    ("size_outside_prior", lambda: changed(cabinet(), ("prior.size", [[0.3, 0.2, 0.4], [0.5, 0.3, 0.7]])),
     "the asset is 0.318 m along y at rest, outside its prior [0.2, 0.3]", "partial", set()),
    # The door's height given in its joint's origin and again in its shape's pos: it swings freely, over the roof.
    ("floats_free", lambda: changed(cabinet(), ("links.1.geoms.0.pos", [0.2, 0, 0.6]), ("prior", {})),
     "door, which the joint hinge moves, is 0.104 m from every other part at rest (in the root's frame door_0 spans x -0.198 to 0.198, ",
     "partial", set()),
    ("range_too_small", lambda: changed(cabinet(), ("joints.0.range", [-0.03, 0])),
     "the joint hinge moves 0.03 rad in all, under 0.05", "partial", set()),
    ("falls_short", lambda: changed(cabinet(), ("joints.0.friction_loss", 500)), "the joint hinge pushed with 28 N gets no farther than "
     "0 rad, short of its low end -1.6; against the push: its friction loss 500 (100%)", "partial", set()),
    # Its friction holds the knob still: with MuJoCo's own it creeps by half a radian or more, to the end of a short range.
    ("falls_short", lambda: knob(friction_loss=500), "gets no farther than 0 rad, short of its high end 3; "
     "against the push: its friction loss 500 (100%);", "partial", set()),
    ("falls_short", lambda: changed(knob(friction_loss=0.052), ("joints.0.range", [0, 0.3])), "gets no farther than 0 rad, "
     "short of its high end 0.3; against the push: its friction loss 0.052 (100%)", "partial", set()),
    # What a hand cannot lift is held by its weight, whatever friction there is.
    ("falls_short", trunk, "the joint hinge pushed with 60 N gets no farther than 0 rad, short of its high end 1.5; against the push: "
     "the weight of the 18 kg it moves (147%); with the push: the stop at its low end (47%)", "partial", set()),
    ("falls_short", lambda: trunk(friction_loss=2), "against the push: the weight of the 18 kg it moves (147%), its friction loss 2 (7%); "
     "with the push: the stop at its low end (54%)", "partial", set()),
    # Lifted from where it hangs, it gets as far as the push and the weight are the same.
    ("falls_short", lambda: pair(box((0.9, 0.02, 0.02)), box((0.9, 0.04, 0.5), (0, 0, -0.27)), axis=[1, 0, 0], origin=[0, 0, -0.02],
                                 range=[0, 1.5]),
     "for 10 s gets to 0.741 rad (at 0 rad/s by then), short of its high end 1.5; against the push: the weight of the 18 kg it moves (99%)",
     "partial", set()),
    # And pushed shut on a post, it is stopped by that: its weight only helps.
    ("falls_short", propped, "gets no farther than 0.498 rad, short of its low end 0; against the push: the contact of lid_0 with tub_1 (229%); "
     "with the push: the weight of the 18 kg it moves (129%)", "partial", {"collides_on_sweep"}),
    # A drawer that scrapes on the floor of its shell is held by that alone: neither its damping nor its mass is at fault.
    ("falls_short", posts, "short of its high end 0.3; against the push: the contact of part_0 with base_2 (72%), "
     "the contact of part_0 with base_1 (28%)", "partial", {"collides_on_sweep"}),
    ("falls_short", scraping, "gets no farther than 0 m, short of its high end 0.25; "
     "against the push: the contact of drawer_0 with shell_0 (9", "partial", set()),
    ("falls_short", lambda: scraping(damping=0, friction_loss=0), "gets no farther than 0 m, short of its high end 0.25; "
     "against the push: the contact of drawer_0 with shell_0 (100%)", "partial", set()),
    # Damped, it turns all the while: 0.5 rad in 10 s, or so slowly that only the damping tells.
    ("falls_short", lambda: knob(damping=1), "for 10 s gets to 0.506 rad (at 0.0512 rad/s by then), short of its high end 3; "
     "against the push: its damping 1 (100%);", "partial", set()),
    ("falls_short", lambda: knob(damping=1000), "gets to 0.00051 rad (at 5e-05 rad/s by then), short of its high end 3; "
     "against the push: its damping 1000 (100%);", "partial", set()),
    # What is only heavy is told so.
    ("falls_short", lambda: pair(box((0.1, 0.1, 0.02)), box((1, 1, 0.5), mass=9000), type="slide", axis=[1, 0, 0],
                                 origin=[0, 0, 0.3], range=[0, 1]),
     "against the push: speeding up the 9000 kg it moves (100%)", "partial", set()),
    # Two panels of 2 mm that go through each other: 2 mm deep at most, and seen wherever they stand.
    ("collides_on_sweep", panels, "base_0 and part_0 overlap by 0.001", "partial", set()),
    ("collides_on_sweep", lambda: panels(0.15), "base_0 and part_0 overlap by 0.002 m (every shape is solid and has no hole", "partial", set()),
    ("passes_limit", lambda: changed(cabinet(), ("links.1.geoms.0", SPHERE), ("joints.0.friction_loss", 0),
                                     ("joints.0.damping", 0), ("prior", {})),
     "rad past its high end 0", "partial", set()),
    # A post in the door's way: the sweep finds it, and the pushed door stops at it.
    ("falls_short", lambda: changed(cabinet(), ("links.0.geoms.4", box((0.02, 0.02, 0.4), (0, -0.3, 0.25))), ("prior", {})),
     "against the push: the contact of door_0 with case_4 (100%)", "partial", {"collides_on_sweep"}),
    ("collides_on_sweep", lambda: changed(cabinet(), ("links.0.geoms.4", box((0.02, 0.02, 0.4), (0, -0.3, 0.25))), ("prior", {})),
     "case_4 and door_0 overlap by", "partial", {"falls_short"}),
]  # fmt: skip


@pytest.mark.parametrize("reason, make, words, verdict, others", BAD)
def test_a_bad_asset_fails_for_its_reason_and_every_consequence_is_named(mujoco, reason, make, words, verdict, others):  # fmt: skip
    report = checked(make())
    found = failed(report)
    assert words in found[reason], report["reasons"]
    assert report["verdict"] == verdict
    # Most of these hold the moved part off in the air to fail for one thing only. floats_free has its own tests.
    assert set(found) - {"floats_free"} == {reason, *others} - {"floats_free"}
    assert f"{reason}: {found[reason]}" in report["reasons"]
    assert len(report["reasons"]) == len(found)


def test_a_joint_that_arrives_late_is_watched_at_its_end(mujoco, monkeypatch):
    # The knob is there after more than the 3 s a push lasts at least, and is pushed for half a second more.
    asset = validate(knob())
    joint = asset.spec["joints"][0]
    held = asset_check._Held(asset, hold=True)
    late = asset_check._push(held, joint, 1)
    monkeypatch.setattr(asset_check, "PUSH_HOLD_S", 0.0)
    there = asset_check._push(held, joint, 1)
    assert there.seconds > 3.5 and late.seconds == pytest.approx(there.seconds + 0.5)
    # It was 5% of its range short of the end when it counted as there, and the hold sees it at its limit.
    assert there.far == pytest.approx(3 - 0.05 * 6, abs=0.01) and late.far > 2.9


def test_a_swing_that_stands_still_at_the_end_is_not_settled(mujoco):
    # Let go 0.1 rad off its lowest point, a rod that swings once a second is still after two seconds, for that moment.
    length = 1.5 * 9.81 / (2 * math.pi) ** 2
    swing = pair(box((0.02, 0.02, 0.02)), box((0.01, 0.01, length), (0, 0, -length / 2)), axis=[0, 1, 0], origin=[0, 0.05, 0],
                 range=[-1, 1], rest=0.1, damping=0)  # fmt: skip
    alone = asset_check._Held(validate(swing), hold=False)
    alone.rest()
    speeds = []
    for _ in range(1000):
        assert alone.step()
        speeds.append(abs(float(alone.data.qvel[0])))
    assert speeds[-1] < 0.05 < 0.5 < max(speeds[-125:])
    assert checked(swing)["tests"]["settles"]["readings"]["speed"] == pytest.approx(max(speeds[-125:]))  # fmt: skip


def test_a_wheel_with_a_gap_around_its_axle_and_a_slow_knob_are_verified(mujoco):
    # What the reason tells the writer to do: the hub in two pieces beside the axle.
    piece = lambda x: box((0.03, 0.05, 0.03), (x, 0, 0))  # noqa: E731
    built = pair(rod(0.01, 0.2), piece(0.0265), friction_loss=0.01)
    built["links"][1]["geoms"].append(piece(-0.0265))
    report = checked(built)
    assert (report["verdict"], report["reasons"]) == ("verified", [])
    # With the default damping the knob takes more than the 3 s a push lasts at least, and it gets there.
    report = checked(knob())
    assert (report["verdict"], report["reasons"]) == ("verified", [])
    seconds = report["tests"]["joints_move"]["readings"]["seconds"]
    assert 3.5 < seconds["turn.high"] < 6 and seconds == pytest.approx({"turn.high": seconds["turn.high"], "turn.low": seconds["turn.high"]})  # fmt: skip
    # A joint that is there early is pushed for the least time.
    seconds = checked(cabinet())["tests"]["joints_move"]["readings"]["seconds"]
    assert seconds == pytest.approx({"hinge.high": 3, "hinge.low": 3})


def test_the_geoms_are_read_and_moved_as_the_simulator_moves_them(mujoco):
    import numpy as np

    from pi_embodied_services.scenes import overlap

    asset = validate({**arm(), "mount": "standing"})
    held = asset_check._Held(asset, hold=True)
    held.rest()
    shapes = overlap.of_model(held.model, held.data)
    assert shapes.kind[held.model.geom("pi_ground").id] == overlap.PLANE
    for j in asset.spec["joints"]:
        held.rest()
        k = held.model.joint(j["name"]).id
        motion = overlap.Motion(j["type"] == "hinge", held.data.xaxis[k].copy(), held.data.xanchor[k].copy())  # fmt: skip
        _, geoms = held.moved(j["child"])
        held.data.qpos[held.q[j["name"]]] = 1.3
        mujoco.mj_forward(held.model, held.data)
        there = motion.move(shapes.take(geoms), np.full(len(geoms), 1.3 - j["rest"]))
        assert there.pos == pytest.approx(held.data.geom_xpos[geoms])
        assert there.mat == pytest.approx(held.data.geom_xmat[geoms].reshape(-1, 3, 3))


def test_a_sweep_starts_from_the_rest_and_a_pose_is_held_to_the_ground_too(mujoco):
    # Made 0.1 m along its way, the panel meets the other where it did: within 1 mm of 0.0131 m of the joint.
    report = checked(changed(panels(), ("joints.0.rest", 0.1)))
    at = re.search(r"at ([\d.]+) m, base_0 and part_0", failed(report)["collides_on_sweep"])  # fmt: skip
    assert float(at[1]) == pytest.approx(0.0131, abs=0.001)
    # Every geom the joint moves is looked at, the first being clear of all.
    second = panels()
    second["links"][1]["geoms"].insert(0, box((0.01, 0.01, 0.01), (0, 0.5, 0)))
    assert "base_0 and part_1 overlap" in failed(checked(second))["collides_on_sweep"]
    # A door dropped by 0.3 m would be in the ground; at rest nothing is.
    dropped = changed(cabinet(), ("joints.0.type", "slide"), ("joints.0.range", [-0.5, 0]))  # fmt: skip
    held = asset_check._Held(validate(dropped), hold=True)
    held.rest()
    assert held.overlaps() == ({}, 0.0)
    held.data.qpos[0] = -0.3
    mujoco.mj_forward(held.model, held.data)
    # Its lower edge was 4 mm over the ground.
    assert held.overlaps()[0]["pi_ground", "door_0"] == pytest.approx(0.296)


def test_a_sweep_that_cannot_tell_in_time_is_not_called_clear(mujoco, monkeypatch):
    # A plate that slides 1 mm deep in another: clear by what is allowed, and close all the way.
    plate = box((0.4, 0.4, 0.02))
    close = pair(plate, plate, type="slide", axis=[1, 0, 0], origin=[0, 0, 0.0191], range=[-0.5, 0.5])  # fmt: skip
    tests = checked(close)["tests"]
    assert (tests["sweep_is_clear"]["status"], tests["sweep_is_resolved"]["status"]) == ("passed", "passed")  # fmt: skip
    assert tests["sweep_is_clear"]["readings"]["deepest_seen_m"]["turn"] == pytest.approx(0.0009)  # fmt: skip
    monkeypatch.setattr(asset_check, "SWEEP_WORK", 1000)
    report = checked(close)
    tests = report["tests"]
    assert tests["sweep_is_clear"]["status"] == "not_run"
    assert "base_0 and part_0 come so close while the joint turn moves" in failed(report)["too_close_to_tell"]  # fmt: skip
    assert report["verdict"] == "partial"


# Every threshold, held from both sides by what a test says of numbers just inside and just outside it. The numbers
# are written out: a threshold that is changed fails here, and the docs' table with it.


def told(judge, *readings, asset=None) -> set[str]:
    """The reasons a judge of the module gives for readings."""
    tests = asset_check._Tests()
    judge(validate(asset or cabinet()), tests, *readings)
    return {t["reason"] for t in tests.all.values() if t["status"] == "failed"}


def test_the_thresholds_of_an_asset_left_alone():
    alone = asset_check._judge_alone
    still = {"hinge": 0.0}
    for just, over, reason in [
        ((0.0499, 0, 0, still), (0.0501, 0, 0, still), "does_not_settle"),
        ((0, 0.0999, 0, still), (0, 0.1001, 0, still), "topples"),
        ((0, 0, 0.00999, still), (0, 0, 0.01001, still), "slides_away"),
        ((0, 0, 0, {"hinge": -0.0499}), (0, 0, 0, {"hinge": -0.0501}), "opens_by_itself"),
    ]:  # fmt: skip
        assert (told(alone, *just), told(alone, *over)) == (set(), {reason})
    for drift, reasons in ((0.00499, set()), (-0.00501, {"opens_by_itself"})):
        assert told(alone, 0, 0, 0, {"runner": drift}, asset=drawer()) == reasons


def pushed(far, joint="hinge", sign=1, touches=(), **takes):
    """What a push came to, by the joint and the way; ``takes`` names what acted against it, in shares of it."""
    every = dict.fromkeys(("weight", "damping", "friction", "stop", "inertia"), 0.0)
    return {(joint, sign): asset_check.Pushed(far, 5.0, 2.0, 10.0, 0.25, False, {**every, **takes}, dict(touches))}  # fmt: skip


def test_the_thresholds_of_a_push():
    pushes = asset_check._judge_pushes
    # The door goes from -1.6 to 0, the drawer from 0 to 0.25: 5% of that short of an end.
    for asset, low, high in ((cabinet(), -1.6, 0.0), (drawer(), 0.0, 0.25)):
        name = asset["joints"][0]["name"]
        past = {"hinge": 0.1, "runner": 0.01}[name]
        span = high - low
        for sign, end in ((1, high), (-1, low)):
            for by, reasons in (
                (-0.0499 * span, set()),
                (-0.0501 * span, {"falls_short"}),
                (0.999 * past, set()),
                (1.001 * past, {"passes_limit"}),
            ):
                got = pushed(end + sign * by, name, sign=sign)
                assert told(pushes, got, False, asset=asset) == reasons, (name, by)


def test_what_acted_against_a_push_is_listed_the_greatest_first():
    def said(**got) -> str:
        """The finding on the cabinet's door (damping 0.2, friction loss 0.05), held 1 rad short of its end."""
        tests = asset_check._Tests()
        asset_check._judge_pushes(validate(cabinet()), tests, pushed(-1, **got), False)
        (t,) = (t for t in tests.all.values() if t["status"] == "failed")
        assert t["reason"] == "falls_short"
        words = "the joint hinge pushed with 5 N for 10 s gets to -1 rad (at 0.25 rad/s by then), short of its high end 0; against the push: "
        assert t["detail"].startswith(words)
        return t["detail"].removeprefix(words)

    post, floor = ("door_0", "case_4"), ("door_0", "case_1")
    # Five posts that each hold a fifth of it.
    many = {("door_0", f"case_{k}"): 0.2 for k in range(5)}
    for got, want in [
        ({"damping": 0.6, "friction": 0.4}, "its damping 0.2 (60%), its friction loss 0.05 (40%)"),
        ({"weight": 0.3, "touches": {post: 0.7}}, "the contact of door_0 with case_4 (70%), the weight of the 2 kg it moves (30%)"),
        ({"inertia": 0.9, "damping": 0.1}, "speeding up the 2 kg it moves (90%), its damping 0.2 (10%)"),
        # No more than three by name, and none of under a twentieth but the greatest; the rest is told when it is a twentieth.
        ({"weight": 0.4, "damping": 0.1, "inertia": 0.2, "touches": {post: 0.25, floor: 0.05}},
         "the weight of the 2 kg it moves (40%), the contact of door_0 with case_4 (25%), speeding up the 2 kg it moves (20%) and 2 more (15%)"),
        ({"touches": many}, "the contact of door_0 with case_0 (20%), the contact of door_0 with case_1 (20%), "
                            "the contact of door_0 with case_2 (20%) and 2 more (40%)"),
        ({"weight": 0.9, "friction": 0.0501, "damping": 0.0499}, "the weight of the 2 kg it moves (90%), its friction loss 0.05 (5%)"),
        ({"weight": 0.9, "friction": 0.045, "damping": 0.0051, "touches": {post: 0.0049}}, "the weight of the 2 kg it moves (90%) and 2 more (5%)"),
        ({"damping": 0.04}, "its damping 0.2 (4%)"),
        ({"damping": 1.04, "weight": -0.04}, "its damping 0.2 (104%)"),
        ({"damping": 1.06, "weight": -0.03, "friction": -0.03}, "its damping 0.2 (106%); with the push: the weight of the 2 kg it moves (3%)"),
        # A weight may take more than the push. What helped the push is told apart, whatever its share.
        ({"weight": 1.4, "stop": -0.4}, "the weight of the 2 kg it moves (140%); with the push: the stop at its low end (40%)"),
        ({"weight": -1.4, "stop": 0.3, "touches": {post: 1.1, floor: 0.95, ("door_0", "case_2"): -0.049}},
         "the contact of door_0 with case_4 (110%), the contact of door_0 with case_1 (95%), the stop at its low end (30%); "
         "with the push: the weight of the 2 kg it moves (140%)"),
    ]:  # fmt: skip
        assert said(**got) == want
    # From the other end it is the other stop, and what is under the speed of nothing is told as nothing.
    door, one = validate(cabinet()), pushed(-4e-6, sign=-1, weight=1.4, stop=-0.4)["hinge", -1]  # fmt: skip
    for got, way in (
        (dataclasses.replace(one, speed=-4e-6), "for 10 s gets to 0 rad (at 0 rad/s by then)"),
        (dataclasses.replace(one, speed=0, still=True), "gets no farther than 0 rad"),
    ):  # fmt: skip
        tests = asset_check._Tests()
        asset_check._judge_pushes(door, tests, {("hinge", -1): got}, False)
        assert tests.all["joints_move"]["detail"] == (
            f"the joint hinge pushed with 5 N {way}, short of its low end -1.6; against the push: "
            "the weight of the 2 kg it moves (140%); with the push: the stop at its high end (40%)"
        )


def test_what_acts_on_a_joint_adds_up_to_the_push(mujoco):
    import numpy as np

    seen = set()
    # A puck half a millimetre in its table: MuJoCo lists a cylinder before a box, the moved one first here.
    puck = pair(box((0.6, 0.4, 0.02)), rod(0.05, 0.1), type="slide", axis=[1, 0, 0], origin=[0, 0, 0.0595], range=[0, 0.2])  # fmt: skip
    # A chain that swings, a drawer that scrapes, a lid that lies on its limit and a knob that friction slows.
    for value in (arm(), scraping(), puck, trunk(friction_loss=1), knob(friction_loss=0.01, damping=0.05)):  # fmt: skip
        asset = validate(value)
        held = asset_check._Held(asset, hold=True)
        held.rest()
        held.data.qfrc_applied[:] = push = 0.3
        for _ in range(100):
            assert held.step()
        data, speed = held.data, np.zeros(held.model.nv)
        mujoco.mj_mulM(held.model, data, speed, data.qacc)
        for joint in asset.spec["joints"]:
            v = held.v[joint["name"]]
            moved = held.moved(joint["child"])[1]
            got, touches = held.against(v, moved)
            # A contact's two geoms are told the moved one first.
            assert all(a in moved and b not in moved for (a, b), f in touches.items() if abs(f) > 1e-9)  # fmt: skip
            got["contact"] = sum(touches.values())
            assert sum(got.values()) == pytest.approx(push)
            assert got["inertia"] == pytest.approx(speed[v], abs=1e-9)
            assert abs(got["friction"]) <= joint["friction_loss"] + 1e-9
            seen |= {k for k, f in got.items() if abs(f) > 0.01}
    assert seen == {"weight", "damping", "friction", "contact", "inertia", "stop"}


def chain(links: int, **joint) -> dict:
    """Short bars, each hinged at the end of the last."""
    bars = [box((0.1, 0.02, 0.02), (0.056, 0, 0)) for _ in range(links)]
    turns = [{"name": f"turn{i}", "parent": f"bar{i}", "child": f"bar{i + 1}", "type": "hinge", "axis": [0, 0, 1],
              "origin": [0.112, 0, 0], "range": [-0.1, 0.1], **joint} for i in range(links - 1)]  # fmt: skip
    return {"version": 1, "name": "chain", "mount": "mounted", "joints": turns,
            "links": [{"name": f"bar{i}", "geoms": [bar]} for i, bar in enumerate(bars)]}  # fmt: skip


@pytest.mark.parametrize("sign", [1, -1])
def test_a_joint_that_friction_holds_does_not_move(mujoco, sign):
    def pushed_for(value) -> list[asset_check.Pushed]:
        asset = validate(value)
        held = asset_check._Held(asset, hold=True)
        return [asset_check._push(held, j, sign) for j in asset.spec["joints"]]

    # A hand turns the knob with 0.051 N m: friction over that holds it, and friction under it does not slow it much.
    (got,) = pushed_for(knob(friction_loss=0.0515))
    assert got.far == 0 and got.speed == 0 and got.still
    assert got.takes == {"weight": pytest.approx(0, abs=1e-9), "damping": 0, "friction": pytest.approx(1), "stop": 0, "inertia": 0}  # fmt: skip
    for loss in (0, 0.045):
        (got,) = pushed_for(knob(friction_loss=loss, damping=0))
        assert sign * got.far > 3 and got.seconds == 3
    # In a chain every joint's friction has the others' to bear with.
    for got in pushed_for(chain(8, friction_loss=500)):
        assert got.far == 0 and got.takes["friction"] == pytest.approx(1)
    assert all(sign * got.far > 0.1 for got in pushed_for(chain(8, friction_loss=0.01)))


@pytest.mark.parametrize("sign", [1, -1])
def test_a_joint_is_put_back_only_where_its_friction_can_hold_it(mujoco, sign):
    def after(push, more=0.0, speed=0.0, **kwargs) -> tuple[bool, float, float]:
        """Whether a knob is held in a step; how far it has got, and how fast it is after it, in the push's direction."""
        held = asset_check._Held(validate(knob(damping=0, **kwargs)), hold=True)
        held.rest()
        d = held.data
        d.qvel[:], d.qfrc_applied[:] = sign * speed, sign * push
        before = d.qpos.copy()
        assert held.step()
        stuck = held.stick(before, 0, sign * more)
        return stuck, sign * float(d.qpos[0]), sign * float(d.qvel[0])

    assert after(0.04, friction_loss=0.05) == (True, 0, 0) == after(0.04, more=0.009, friction_loss=0.05)  # fmt: skip
    # With all the hand can add it would go; and one as fast as this its friction takes more than a step to stop.
    assert not after(0.04, more=0.011, friction_loss=0.05)[0]
    for got in (after(0.04, speed=100.0, friction_loss=0.05), after(0.04, friction_loss=0)):  # fmt: skip
        assert not got[0] and min(got[1:]) > 0


def test_a_joint_is_held_with_all_that_bears_on_it(mujoco):
    def speed(value, push, steps) -> float:
        """How fast a joint moves after so many steps under ``push`` and what its weight takes at the start."""
        held = asset_check._Held(validate(value), hold=True)
        held.rest()
        d = held.data
        d.qfrc_applied[0] = d.qfrc_bias[0] + push
        for _ in range(steps):
            before = d.qpos.copy()
            assert held.step()
            held.stick(before, 0, 0.0)
        return float(d.qvel[0])

    # A lid in the air: its friction has only to hold what its weight and the push leave of each other.
    lid = changed(trunk(friction_loss=5), ("joints.0.rest", 0.5))
    assert speed(lid, 4.9, 1) == speed(lid, -4.9, 1) == 0
    assert speed(lid, -5.1, 1) < 0 < speed(lid, 5.1, 1)
    # A knob pressed against the end of its range: the end takes most of the push.
    pressed = changed(knob(friction_loss=0.01, damping=0), ("joints.0.range", [0, 3]))
    assert speed(pressed, -0.05, 100) == 0 > speed(pressed, -0.05, 1)


def nested(parts: int) -> dict:
    """Channels in one another, each half a millimetre in both walls of the one around it."""
    links, joints, wide = [], [], 0.2
    for i in range(parts):
        walls = [box((0.01, 0.3, 0.1), (x * (wide / 2 - 0.005), 0, 0.05)) for x in (-1, 1)]  # fmt: skip
        links.append({"name": f"part{i}", "geoms": [*walls, box((wide, 0.3, 0.01))]})
        joints.append({"name": f"way{i}", "parent": f"part{i}", "child": f"part{i + 1}", "type": "slide",
                       "axis": [0, 1, 0], "origin": [0, 0, 0.012], "range": [-0.005, 0.005], "damping": 0})  # fmt: skip
        wide -= 0.019
    return {"version": 1, "name": "nested", "mount": "mounted", "links": links, "joints": joints[:-1]}  # fmt: skip


@pytest.mark.parametrize("sign", [1, -1])
def test_parts_that_rub_on_each_other_do_not_creep(mujoco, sign):
    # With MuJoCo's own friction the first gets on by millimetres a second.
    asset = validate(nested(3))
    held = asset_check._Held(asset, hold=True)
    for j in asset.spec["joints"]:
        got = asset_check._push(held, j, sign)
        assert abs(got.far) < 5e-5 and got.still
        assert sum(got.touches.values()) == pytest.approx(1, abs=1e-3)


@pytest.mark.parametrize("friction", [0.3, 1, 2])
def test_parts_that_rub_slide_as_they_do_in_a_scene_or_not_at_all(mujoco, friction):
    # A block half a millimetre in the plate under it, along a rail that does not let it up.
    plate, block = box((0.9, 0.4, 0.02), friction=friction), box((0.12, 0.12, 0.02), density=3500, friction=friction)  # fmt: skip
    asset = validate(pair(plate, block, type="slide", axis=[1, 0, 0], origin=[0, 0, 0.0195], range=[-0.3, 0.3], damping=0.1))  # fmt: skip
    (j,) = asset.spec["joints"]
    held, scene = (asset_check._Held(asset, hold=True) for _ in range(2))
    scene.model.opt.noslip_iterations = 0
    held.rest()
    pressed = sum(float(f) for f in held.data.efc_force)
    got, there = asset_check._push(held, j, 1), asset_check._push(scene, j, 1)
    assert there.far > 0.01
    if got.force < friction * pressed / 2:
        assert got.far < 1e-9 and got.still
    else:
        # It waits a little longer than there: until the hand has more than that half.
        assert got.far == pytest.approx(there.far, abs=1e-3)


def test_a_push_is_over_when_nothing_moves_any_more(mujoco):
    def push(value, name, sign=1) -> asset_check.Pushed:
        asset = validate(value)
        (j,) = (j for j in asset.spec["joints"] if j["name"] == name)
        return asset_check._push(asset_check._Held(asset, hold=True), j, sign)

    # All of the hand's force is on it after 0.2 s, and one second after that it is over.
    got = push(knob(friction_loss=500), "turn")
    assert got.still and got.seconds == pytest.approx(1.2, abs=0.005)
    # A joint that only just moves is pushed on, and so is one that is held while another of the asset still swings.
    assert (push(knob(damping=1000), "turn").seconds, push(knob(damping=1000), "turn").still) == (10, False)  # fmt: skip
    held = changed(arm(), ("joints.0.friction_loss", 500), ("joints.1.damping", 0), ("joints.1.friction_loss", 0))  # fmt: skip
    got = push(held, "ab")
    assert (got.far, got.seconds, got.still) == (0.7, 10, False)
    # One that slows down until it stands still, short of its end, is let go then.
    got = push(posts(), "turn")
    assert got.still and 1.2 < got.seconds < 9 and got.far == pytest.approx(0.133, abs=1e-3)  # fmt: skip
    # What moves again after a while is waited for, and what acted is that of the last half second.
    asset = validate(trunk())
    held = asset_check._Held(asset, hold=True)
    step, steps = held.step, itertools.count(1)

    def heavier() -> bool:
        if next(steps) == 500:
            held.model.opt.gravity[:] *= 1.2
        return step()

    held.step = heavier
    got = asset_check._push(held, asset.spec["joints"][0], 1)
    assert got.still and got.seconds > 2
    assert got.takes["weight"] == pytest.approx(1.2 * 18 * 9.81 * 0.25 / 30, rel=1e-3)


@pytest.mark.parametrize("sign", [1, -1])
def test_friction_takes_no_more_than_its_loss(mujoco, sign):
    def after(seconds, push=0.05, speed=0.0, **kwargs) -> tuple[dict, float]:
        """What acts against a push on the knob, and its speed, in the push's direction."""
        held = asset_check._Held(validate(knob(**kwargs)), hold=True)
        held.rest()
        held.data.qvel[:], held.data.qfrc_applied[:] = sign * speed, sign * push
        for _ in range(round(seconds / held.model.opt.timestep)):
            assert held.step()
        got, _ = held.against(0, held.moved("part")[1])
        assert sum(got.values()) == pytest.approx(sign * push, abs=1e-12)
        return {k: sign * f for k, f in got.items()}, sign * float(held.data.qvel[0])

    # What the push has over the friction goes into the damping and the speed.
    got, _ = after(0.01, friction_loss=0.02, damping=1e-3)
    assert got["friction"] == pytest.approx(0.02) and min(got["damping"], got["inertia"]) > 1e-3  # fmt: skip
    got, speed = after(0.1, friction_loss=0.02, damping=0.1)
    assert got["damping"] == pytest.approx(0.1 * speed) == pytest.approx(0.03)
    # Nothing pushes a knob that still turns: its speed is what keeps it going.
    got, speed = after(0.002, push=0.0, speed=10.0, friction_loss=0.005, damping=0)
    assert speed > 0 and got["friction"] == pytest.approx(0.005) == pytest.approx(-got["inertia"])  # fmt: skip


def test_the_thresholds_of_a_sweep():
    from pi_embodied_services.scenes.overlap import Swept

    for depth, reasons in ((0.00099, set()), (0.00101, {"collides_on_sweep"})):
        got = {"hinge": Swept(depth, ("a", "b"), 0.0, 33, None)}
        assert told(asset_check._judge_sweeps, got) == reasons


def test_the_thresholds_of_an_asset_at_rest(mujoco):
    def of(value) -> set[str]:
        tests, asset = asset_check._Tests(), validate(value)
        asset_check._static(asset, asset_check._Held(asset, hold=True), tests)
        found = {t["reason"] for t in tests.all.values() if t["status"] == "failed"}
        return found - {"floats_free"}  # the pins below are held off in the air

    centimetre = (0.01, 0.01, 0.01)
    # The door's back is at the case's front when its hinge is half its thickness before it.
    hung = lambda y: changed(cabinet(), ("joints.0.origin", [-0.2, -0.1575 + y, 0.252]))  # noqa: E731  # fmt: skip
    span = lambda make, end: changed(make(), ("joints.0.range", [0, end]))  # noqa: E731
    for just, over, reason in [
        (tiny(1.01e-3, centimetre), tiny(0.99e-3, centimetre), "implausible_mass"),
        (tiny(0.00505, (0.1, 0.1, 0.1)), tiny(0.00495, (0.1, 0.1, 0.1)), "implausible_mass"),
        (tiny(0.02495, centimetre), tiny(0.02505, centimetre), "implausible_mass"),
        # m a^2 / 6 about the long axis of a pin of the width a.
        (tiny(1.01e-3, (0.00245, 0.00245, 0.012)), tiny(1.01e-3, (0.00243, 0.00243, 0.012)), "implausible_inertia"),
        (hung(0.0009), hung(0.0011), "interpenetrates"),
        (span(chest, 0.0501), span(chest, 0.0499), "range_too_small"),
        (span(drawer, 0.00501), span(drawer, 0.00499), "range_too_small"),
    ]:  # fmt: skip
        assert of(just) == set(), reason
        assert of(over) == {reason}


def test_the_hand_presses_as_it_is_said_to(mujoco):
    # The force is pinned above. A free drawer is brought through its range in about the time the hand means to
    # take: it is there after 1 s and not after 0.8 s, and what holds it still is pushed with all of it after 0.2 s.
    asset = validate(changed(drawer(), ("joints.0.friction_loss", 0)))
    held = asset_check._Held(asset, hold=True)
    joint = asset.spec["joints"][0]
    where, given = [], []
    step = held.step

    def seen():
        given.append(float(held.data.qfrc_applied[0]))
        where.append(float(held.data.qpos[0]))
        return step()

    held.step = seen
    got = asset_check._push(held, joint, 1)
    dt = held.model.opt.timestep
    arrives = next(k for k, q in enumerate(where) if q >= 0.95 * 0.25) * dt
    assert 0.9 < arrives < 1.2 and (got.seconds, len(where)) == (3.0, 1500)
    held.model.dof_frictionloss[0] = 1000
    given.clear()
    jammed = asset_check._push(held, joint, 1)
    assert jammed.far == 0 and jammed.seconds == pytest.approx(len(given) * dt)
    most = next(k for k, f in enumerate(given) if f >= 0.999 * jammed.force) * dt
    assert most == pytest.approx(0.2, abs=0.01)


def rack(drawers: int) -> dict:
    """A case with drawers of eight boxes, each half a millimetre in both sides of it, whose boards are double."""
    side = [
        box((0.02, 0.3, 0.1 * drawers), (x, 0, 0.05 * drawers)) for x in (-0.2, 0.2)
    ]
    links, joints = [{"name": "case", "geoms": 2 * side}], []
    for i in range(drawers):
        boxes = [box((0.381, 0.01, 0.05), (0, round(0.03 * k - 0.105, 3), 0)) for k in range(8)]  # fmt: skip
        links.append({"name": f"drawer{i}", "geoms": boxes})
        joints.append({"name": f"way{i}", "parent": "case", "child": f"drawer{i}", "type": "slide",
                       "axis": [0, -1, 0], "origin": [0, 0, 0.1 * i + 0.05], "range": [0, 0.2]})  # fmt: skip
    return {"version": 1, "name": "rack", "mount": "mounted", "links": links, "joints": joints}  # fmt: skip


def test_an_asset_that_rubs_in_very_many_places_is_held_by_all_of_them(mujoco, monkeypatch):  # fmt: skip
    # More than MuJoCo's own memory has room for with the noslip solver on: it then goes on without any contact and
    # without the stops, and the drawer went half a metre past the end of its way.
    monkeypatch.setattr(asset_check, "AGAINST_S", 0.02)
    asset = validate(rack(3))
    held = asset_check._Held(asset, hold=True)
    held.rest()
    assert (held.data.ncon, held.data.nefc) == (384, 4 * 384)
    got = asset_check._push(held, asset.spec["joints"][0], 1)
    assert got.still and abs(got.far) < 1e-5
    # Every one of its eight boxes is held by all four boards, and by nothing else.
    took = [share for share in got.touches.values() if share]
    assert len(took) == 8 * 4 and sum(took) == pytest.approx(1)


def test_an_asset_with_more_contacts_than_there_is_memory_for_is_refused_by_name(mujoco, tmp_path, monkeypatch, capsys):  # fmt: skip
    # From no room for a contact to room for all of them but not for what they do. Between the two there are sizes at
    # which MuJoCo ends in an error of its own.
    seen = set()
    for size in range(1000, 60000, 500):
        monkeypatch.setattr(compiler, "HELD_MEMORY", str(size))
        with pytest.raises(SpecError) as e:
            asset_check.check(validate(nested(3)))
        said = re.fullmatch(
            r"the checks of its 9 shapes ran out of memory at (\d+) contacts: use fewer shapes, and leave a gap between the parts",
            str(e.value),
        )
        seen.add(int(said[1]))
    assert min(seen) == 0 and max(seen) == 32
    # The job tells it as any refusal of a spec, and leaves nothing behind.
    capsys.readouterr()
    out, status = run(tmp_path, nested(3))
    assert status == gen_asset.EXIT_REFUSED and not out.exists()
    assert capsys.readouterr().err.splitlines()[-1] == f"scenes.gen_asset: {e.value}"


def test_only_a_lack_of_memory_is_told_as_one(mujoco, monkeypatch):
    held = asset_check._Held(validate(cabinet()), hold=True)

    def broken(model, data):
        raise mujoco.FatalError("something else")

    with pytest.raises(mujoco.FatalError, match="something else"):
        held._go(broken)


def test_the_docs_state_the_thresholds_the_code_holds():
    c = asset_check
    docs = Path(__file__).parents[2] / "packages/embodied/docs/modules-and-papers.md"
    text = " ".join(docs.read_text(encoding="utf-8").split())
    row = {m[1]: m[2] for m in re.finditer(r"\| `(\w+)` \| `\w+` \| ([^|]+) \|", text)}
    reasons = dict(re.findall(r"\| `(\w+)` \| `(\w+)` \| [^|]+ \|", text))
    assert {n: r for n, (_, r) in c.TESTS.items()} == {n: reasons.get(n) for n in c.TESTS}  # fmt: skip
    mm = lambda m: f"{m * 1000:g} mm"  # noqa: E731
    cm = lambda m: f"{m * 100:g} cm"  # noqa: E731
    for name, *said in [
        ("link_mass", f"under {c.LINK_MASS * 1000:g} g,", f"under {c.LINK_DENSITY[0]:g} or over {c.LINK_DENSITY[1]:,.0f} kg/m³"),
        ("link_inertia", "under 1e-9 kg m²"),
        ("no_overlap_at_rest", f"more than {mm(c.OVERLAP)} at rest"),
        ("settles", f"for {c.SETTLE_S:g} s", f"faster than {c.STILL:g} m/s or rad/s in the last {c.TAIL_S:g} s"),
        ("stays_upright", f"more than {c.LEAN:g} rad"),
        ("stays_put", f"more than {cm(c.WANDER)} over"),
        ("joints_stay_at_rest", f"more than {c.DRIFT['hinge']:g} rad or {mm(c.DRIFT['slide'])} with"),
        ("parts_are_together", f"more than {cm(c.APART)} from"),
        ("joint_ranges", f"under {c.RANGE['hinge']:g} rad or {mm(c.RANGE['slide'])}"),
        ("joints_move", f"pushed for {c.PUSH_LONGEST_S:g} s", f"more than {c.SHORT:.0%} of its range"),
        ("joints_stop_at_limits", f"more than {c.PAST['hinge']:g} rad or {cm(c.PAST['slide'])} past"),
        ("sweep_is_clear", f"more than {mm(c.SWEEP_OVERLAP)} at"),
    ]:  # fmt: skip
        for words in said:
            assert words in row[name], (name, words)
    assert (c.LINK_INERTIA, c.PUSH_WEIGHT, c.AGAINST_S) == (1e-9, 1.5, 0.5)
    for words in (
        f"{c.PUSH:g} N and one and a half times the moved part's weight, at most {c.PUSH_MAX:g} N",
        f"rises within {c.PUSH_RISE_S:g} s and lets up when the joint would cross its range in under {c.PUSH_TRAVEL_S:g} s",
        f"It lasts {c.PUSH_S:g} s, and up to {c.PUSH_LONGEST_S:g} s for a joint that is not at its end by then: {c.PUSH_HOLD_S:g} s longer",
        f"until nothing has moved for {2 * c.AGAINST_S:g} s",
        "lists what acted against the push over the last half second",
        f"starts from {c.SWEEP_POSES} poses",
        f"more than {mm(c.SWEEP_OVERLAP + c.SWEEP_SLACK)} deep there",
        f"one of up to {mm(c.SWEEP_OVERLAP + c.SWEEP_SLACK)} between them",
        f"No geom is thinner than {mm(spec.DIMENSION[0])}",
        f"more than {c.SWEEP_WORK // 10**6} million directions",
        f"at most {mm(overlap.CHORD)} for each cylinder",
        "more contacts than the checks have memory for (some 1,400)",
    ):  # fmt: skip
        assert words in text, words
    # A contact has four rows, and the matrix a number of 8 bytes for every two rows.
    assert (
        1400
        < math.sqrt(int(compiler.HELD_MEMORY.removesuffix("M")) * 2**20 / 8) / 4
        < 1450
    )
    # And the report carries them all.
    assert c.THRESHOLDS == {
        "link_mass_kg": 1e-3, "link_density_kg_m3": [5, 25000], "link_inertia_kg_m2": 1e-9, "overlap_m": 1e-3, "apart_m": 0.02,
        "sweep_overlap_m": 1e-3, "range": {"hinge": 0.05, "slide": 0.005}, "drift": {"hinge": 0.05, "slide": 0.005},
        "settle_s": 2, "tail_s": 0.25, "still": 0.05, "lean_rad": 0.1, "wander_m": 0.01, "push_n": 2, "push_weight": 1.5,
        "push_max_n": 60, "push_travel_s": 1, "push_rise_s": 0.2, "push_s": 3, "push_longest_s": 10, "push_hold_s": 0.5,
        "push_still": 1e-5,
        "short_of_limit": 0.05, "past_limit": {"hinge": 0.1, "slide": 0.01}, "sweep_poses": 33, "sweep_slack_m": 5e-5, "sweep_work": 100_000_000,
    }  # fmt: skip


def test_every_reason_but_a_refused_model_has_an_asset_that_fails_for_it():
    named = {reason for _, reason in asset_check.TESTS.values()}
    # What a sweep cannot tell in bounded time takes a while to find out: a test of its own does, with less time. And
    # which simulation goes unstable hangs on the last digit of a number: a test of its own breaks one.
    assert named - {b[0] for b in BAD} == {
        "does_not_load",
        "too_close_to_tell",
        "not_finite",
    }


def test_a_model_mujoco_refuses_is_reported_and_runs_no_other_test(mujoco, monkeypatch):
    monkeypatch.setattr(asset_check, "asset_mjcf", lambda asset, hold: "<mujoco><nothing/></mujoco>")  # fmt: skip
    report = checked(cabinet())
    assert report["verdict"] == "failed"
    assert [t["status"] for t in report["tests"].values()] == ["failed"] + ["not_run"] * 16  # fmt: skip
    assert len(report["reasons"]) == 1 and report["reasons"][0].startswith("does_not_load: ")  # fmt: skip


def test_a_push_that_goes_unstable_is_named(mujoco, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # MuJoCo logs it where it runs
    step, pushed_steps = asset_check._Held.step, itertools.count(1)

    def breaking(self) -> bool:
        if self.model.nv < 7 and next(pushed_steps) == 100:
            self.data.qvel[:] = math.nan
        return step(self)

    monkeypatch.setattr(asset_check._Held, "step", breaking)
    report = checked(cabinet())
    assert failed(report) == {"not_finite": "the simulation went unstable: the joint hinge pushed to its high end"}  # fmt: skip
    assert report["verdict"] == "failed"
    assert (tmp_path / "MUJOCO_LOG.TXT").exists()


def test_a_test_whose_simulation_broke_was_not_run_and_never_passes(
    mujoco, monkeypatch
):
    step = asset_check._Held.step
    # Broken from the first step of the asset left alone: nothing is said of how it stands.
    monkeypatch.setattr(asset_check._Held, "step", lambda self: self.model.nv < 7 and step(self))  # fmt: skip
    report = checked(cabinet())
    alone = {"settles", "stays_upright", "stays_put", "joints_stay_at_rest"}
    assert {n for n, t in report["tests"].items() if t["status"] == "not_run"} == alone
    assert failed(report) == {"not_finite": "the simulation went unstable: left alone, after 0.002 s"}  # fmt: skip
    assert report["verdict"] == "failed"
    # Broken in the pushes: the pushes' tests were not run, unless one of them had found something already.
    monkeypatch.setattr(asset_check._Held, "step", lambda self: self.model.nv >= 7 and step(self))  # fmt: skip
    report = checked(cabinet())
    assert {n for n, t in report["tests"].items() if t["status"] == "not_run"} == {"joints_move", "joints_stop_at_limits"}  # fmt: skip
    assert report["verdict"] == "failed" and set(failed(report)) == {"not_finite"}


def test_the_verdict_is_the_worst_of_the_parts():
    def of(**status):
        return asset_check.verdict_of({n: {"part": part, "status": status.get(n, "passed")}
                                       for n, (part, _) in asset_check.TESTS.items()})  # fmt: skip

    assert of() == "verified" == of(stays_put="not_applicable", mass_as_expected="not_applicable")  # fmt: skip
    for name, (part, _) in asset_check.TESTS.items():
        for status in ("failed", "not_run"):
            assert of(**{name: status}) == ("failed" if part == "rest" else "partial"), name  # fmt: skip
    assert of(joints_move="failed", settles="failed") == "failed"


def test_a_door_stops_at_the_case_whether_the_asset_stands_or_is_mounted(mujoco):
    # MuJoCo's own filter would let a link through its parent unless the parent is fixed to the world.
    for mount in ("standing", "mounted"):
        inside = changed(cabinet(), ("mount", mount), ("joints.0.origin", [-0.2, -0.15, 0.252]))  # fmt: skip
        assert "interpenetrates" in failed(checked(inside)), mount


def test_dry_friction_holds_a_lid_open(mujoco):
    # The lid's weight turns it with 0.35 N m at most: 0.5 N m of dry friction hold it, 0.1 do not.
    for loss, held in ((0.5, True), (0.1, False)):
        report = checked(changed(chest(), ("joints.0.rest", 0.9), ("joints.0.friction_loss", loss)))  # fmt: skip
        assert (report["verdict"] == "verified") is held, report["reasons"]


# ---------------------------------------------------------------------------
# The job


def run(tmp_path, value, name="in.json"):
    source = tmp_path / name
    source.write_text(value if isinstance(value, str) else json.dumps(value))
    out = tmp_path / f"{name}.out"
    return out, gen_asset.main(["--spec", str(source), "--out", str(out)])


def test_the_job_writes_the_asset_and_its_account(mujoco, tmp_path, capsys):
    out, status = run(tmp_path, cabinet())
    assert status == 0 and capsys.readouterr().out == f"{out / 'asset.json'}\n"
    assert sorted(p.name for p in out.iterdir()) == ["asset.json", "asset.xml", "spec.json"]  # fmt: skip
    account = json.loads((out / "asset.json").read_text())
    sha = {p: hashlib.sha256((out / p).read_bytes()).hexdigest() for p in ("spec.json", "asset.xml")}  # fmt: skip
    assert {k: v for k, v in account.items() if k != "check"} == {
        "format": 1,
        "name": "cabinet",
        "mount": "standing",
        "links": 2,
        "joints": 1,
        "spec": {"file": "spec.json", "sha256": sha["spec.json"]},
        "xml": {"file": "asset.xml", "sha256": sha["asset.xml"]},
        "compiler": 1,
        "mujoco": mujoco.__version__,
        "verdict": "verified",
    }
    assert account["check"] == checked(cabinet())
    assert (out / "spec.json").read_bytes() == (tmp_path / "in.json").read_bytes()
    assert (out / "asset.xml").read_text() == asset_mjcf(validate(cabinet()))
    assert gen_asset.main(["--spec", str(tmp_path / "in.json"), "--out", str(out)]) == 1
    assert "already exists: an asset job never overwrites another's" in capsys.readouterr().err  # fmt: skip


def test_only_a_verified_asset_is_called_asset_xml_and_a_refused_spec_writes_nothing(mujoco, tmp_path, capsys):  # fmt: skip
    jammed = changed(cabinet(), ("joints.0.friction_loss", 500))
    falls = changed(chest(), ("joints.0.rest", 0.9))
    for name, value, verdict in (("p.json", jammed, "partial"), ("f.json", falls, "failed")):  # fmt: skip
        out, status = run(tmp_path, value, name)
        account = json.loads((out / "asset.json").read_text())
        assert (status, account["verdict"], account["xml"]["file"]) == (0, verdict, "rejected.xml")  # fmt: skip
        assert not (out / "asset.xml").exists() and (out / "rejected.xml").exists()
    capsys.readouterr()
    for name, value, why in (
        ("a.json", changed(cabinet(), ("joints.0.rest", 3)), "joints[0].rest 3 is outside"),
        ("b.json", "not json", "the spec is not JSON"),
        ("c.json", json.dumps(cabinet()) + " " * asset_spec.ASSET_BYTES, "at most 65536 are taken"),
    ):  # fmt: skip
        out, status = run(tmp_path, value, name)
        assert status == gen_asset.EXIT_REFUSED == 4 and not out.exists()
        err = capsys.readouterr().err
        assert err.startswith("scenes.gen_asset: ") and why in err
    assert gen_asset.main(["--spec", str(tmp_path / "none"), "--out", str(tmp_path / "x")]) == 1  # fmt: skip


def test_a_job_whose_seconds_are_over_ends_itself_in_the_middle_of_a_step(tmp_path):
    # A sum that does not return to Python: a handler of Python's would wait for its end.
    code = (
        "import sys\n"
        "from pi_embodied_services.scenes import gen_asset\n"
        "gen_asset.asset_check.check = lambda asset: sum(range(10**13))\n"
        "sys.exit(gen_asset.main(sys.argv[1:]))\n"
    )
    (tmp_path / "in.json").write_text(json.dumps(cabinet()))
    job = [sys.executable, "-c", code, "--spec", str(tmp_path / "in.json"), "--out", str(tmp_path / "out")]  # fmt: skip
    ended = subprocess.run([*job, "--timeout", "0.2"], cwd=Path(__file__).parents[1], timeout=60)  # fmt: skip
    assert ended.returncode == -signal.SIGALRM and not (tmp_path / "out").exists()


def test_a_job_that_is_done_in_time_is_not_ended_later(mujoco, tmp_path, capsys):
    (tmp_path / "in.json").write_text(json.dumps(cabinet()))
    job = ["--spec", str(tmp_path / "in.json"), "--out", str(tmp_path / "out")]
    assert gen_asset.main([*job, "--timeout", "60"]) == 0
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)
    capsys.readouterr()
    for seconds in ("0", "-1", "nan"):
        assert gen_asset.main([*job, "--timeout", seconds]) == 1
        assert "--timeout must be over 0 seconds, not " in capsys.readouterr().err


def test_a_compiled_file_that_is_not_the_specs_gets_no_account(mujoco, tmp_path, monkeypatch, capsys):  # fmt: skip
    # A compiler that wrote other bytes than it writes when asked again.
    real = gen_asset.asset_mjcf
    monkeypatch.setattr(gen_asset, "asset_mjcf", lambda asset: real(asset) + "\n")
    out, status = run(tmp_path, cabinet())
    assert status == 1 and not (out / "asset.json").exists()
    assert "is not the compiler's model" in capsys.readouterr().err


def test_an_overlap_at_rest_says_where_both_shapes_are_in_the_roots_frame(mujoco):
    asset = validate(
        {
            "version": 1,
            "name": "chest",
            "mount": "standing",
            "links": [
                {"name": "case", "geoms": [{"type": "box", "size": [0.4, 0.3, 0.02], "pos": [0, 0, 0.01]}]},
                {"name": "drawer", "geoms": [{"type": "box", "size": [0.2, 0.2, 0.04], "pos": [0.05, 0, 0]}]},
            ],
            "joints": [
                {"name": "slide", "parent": "case", "child": "drawer", "type": "slide", "axis": [0, -1, 0],
                 "origin": [0, 0.1, 0.03], "range": [0, 0.2]}
            ],
        }
    )  # fmt: skip
    got = asset_check.check(asset)["tests"]["no_overlap_at_rest"]["detail"]
    # The drawer's box is given in its own frame, 0.1 along y and 0.03 up from the case's: the sentence has moved it.
    assert got.startswith(
        "case_0 and drawer_0 overlap by 0.01 m at rest (in the root's frame "
        "case_0 spans x -0.2 to 0.2, y -0.15 to 0.15, z 0 to 0.02 and "
        "drawer_0 spans x -0.05 to 0.15, y 0 to 0.2, z 0.01 to 0.05) (every shape is solid"
    )


def test_what_a_joint_moves_is_held_to_two_centimetres_of_the_rest(mujoco):
    def apart(value) -> dict:
        return asset_check._apart(validate(value))

    def judged(gap: float) -> str:
        # A lid over a slab, its underside so far above it.
        lid = pair(box((0.1, 0.1, 0.02)), box((0.1, 0.1, 0.02)), origin=[0, 0, 0.02 + gap])  # fmt: skip
        tests, asset = asset_check._Tests(), validate(lid)
        asset_check._static(asset, asset_check._Held(asset, hold=True), tests)
        got = tests.all["parts_are_together"]
        assert got["readings"]["apart_m"] == {"turn": pytest.approx(gap)}
        return got["status"]

    assert (judged(0.0199), judged(0.0201)) == ("passed", "failed")
    # Along two axes at once the way is the diagonal, and parts in each other are 0 apart.
    corner = pair(box((0.1, 0.1, 0.02)), box((0.1, 0.1, 0.02)), origin=[0.13, 0.14, 0])
    assert apart(corner) == {"turn": pytest.approx(0.05)}
    assert apart(wheel()) == {"turn": 0.0}
    # A knob on a door is held to the door, and the door to its case though the knob is far from that.
    knobbed = changed(cabinet(), ("prior", {}))
    knobbed["links"].append({"name": "knob", "geoms": [box((0.02, 0.02, 0.02))]})
    knobbed["joints"].append({"name": "twist", "parent": "door", "child": "knob", "type": "hinge", "axis": [0, 1, 0],
                              "origin": [0.35, -0.0275, 0], "range": [-1, 1]})  # fmt: skip
    got = apart(knobbed)
    assert got["hinge"] < 0.005 and got["twist"] == pytest.approx(0.01)


# ---------------------------------------------------------------------------
# Assets of the second format


def wide(value: dict, store=None, **more) -> dict:
    """The asset in the second format, each of its boxes a mesh of the store's when there is one."""
    from pi_embodied_services.scenes import mesh

    out = copy.deepcopy(value) | {"version": 2, "origin": dict.fromkeys(("scale", "mass", "friction"), "unstated")} | more  # fmt: skip
    if store is not None:
        corners = [[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)]  # fmt: skip
        cube = store.put(mesh.to_stl(mesh.hull(corners)))
        for part in out["links"]:
            for geom in part["geoms"]:
                if geom["type"] == "box":
                    geom |= {"type": "mesh", "mesh": cube, "scale": geom.pop("size")}
    return out


@pytest.fixture
def store(tmp_path):
    return AssetStore(tmp_path / "store")


def look(value: dict, store=None) -> dict:
    return asset_check.check(validate(value, store=store))


@pytest.mark.parametrize("make", [cabinet, drawer, chest])
def test_a_sound_mechanism_of_meshes_is_verified_as_the_one_of_boxes(mujoco, store, make):  # fmt: skip
    boxes, meshes = checked(make()), look(wide(make(), store), store)
    assert (boxes["verdict"], meshes["verdict"]) == ("verified", "verified"), meshes["reasons"]  # fmt: skip
    for name, test in boxes["tests"].items():
        other = meshes["tests"][name]
        assert other["status"] == test["status"], name
        if name in ("link_mass", "joint_ranges", "parts_are_together", "no_overlap_at_rest"):  # fmt: skip
            for key, said in test["readings"].items():
                assert other["readings"][key] == pytest.approx(said, rel=1e-4, abs=1e-5)


@pytest.mark.parametrize("make", [pierced, panels, wheel])
def test_a_bad_mechanism_of_meshes_fails_as_the_one_of_boxes(mujoco, store, make):
    boxes, meshes = checked(make()), look(wide(make(), store), store)
    assert boxes["verdict"] == meshes["verdict"] != "verified"
    # Two boxes right through each other have no contact in MuJoCo; two meshes may, and then stop the push as well.
    assert failed(boxes).keys() <= failed(meshes).keys() <= failed(boxes).keys() | {"falls_short"}  # fmt: skip


def test_links_that_never_touch_are_not_held_against_each_other(mujoco):
    bad = failed(look(wide(pierced())))
    assert "name them in contact_free)" in bad["interpenetrates"]
    assert "contact_free" not in failed(checked(pierced()))["interpenetrates"]
    good = look(wide(pierced(), contact_free=[["part", "base"]]))
    assert good["verdict"] == "verified", good["reasons"]
    assert good["tests"]["sweep_is_clear"]["readings"]["deepest_seen_m"] == {"turn": 0.0}  # fmt: skip


def held_door(**more) -> dict:
    """The cabinet with a knob that is fixed to its door, and through it."""
    value = wide(cabinet(), prior={}, **more)
    value["links"].append({"name": "knob", "geoms": [{"type": "sphere", "radius": 0.012}]})  # fmt: skip
    value["joints"].append({"name": "glue", "parent": "door", "child": "knob", "type": "fixed", "origin": [0.35, -0.01, 0]})  # fmt: skip
    return value


def test_what_a_fixed_joint_holds_is_one_with_what_it_is_held_to(mujoco):
    report = look(held_door())
    assert report["verdict"] == "verified", report["reasons"]
    masses = report["tests"]["link_mass"]["readings"]["mass_kg"]
    alone = checked(cabinet())["tests"]["link_mass"]["readings"]["mass_kg"]
    knob = 1000 * 4 / 3 * math.pi * 0.012**3
    assert masses == pytest.approx({**alone, "door": alone["door"] + knob})
    assert set(report["tests"]["joints_move"]["readings"]["force_n"]) == {"hinge"}
    # The knob goes round with the door, and into what is in its way.
    value = held_door()
    value["links"].append({"name": "post", "geoms": [box((0.03, 0.03, 0.5), (0.05, -0.4, 0.25))]})  # fmt: skip
    value["joints"].append({"name": "stand", "parent": "case", "child": "post", "type": "fixed", "origin": [0, 0, 0]})  # fmt: skip
    assert "collides_on_sweep" in failed(look(value))


def test_a_light_link_counts_with_what_holds_it_and_not_by_itself(mujoco):
    value = held_door()
    value["links"][2] = {"name": "knob", "geoms": [], "inertial": {"mass": 1.1e-4, "inertia": [1e-10, 1e-10, 1e-10, 0, 0, 0]}}  # fmt: skip
    assert look(value)["verdict"] == "verified"
    value["joints"][1] = {**value["joints"][1], "type": "hinge", "axis": [0, 1, 0], "range": [-1, 1]}  # fmt: skip
    bad = failed(look(value))
    assert "the link knob weighs 0.00011 kg" in bad["implausible_mass"]
    assert "the link knob has the principal inertias 1e-10" in bad["implausible_inertia"]  # fmt: skip


def test_the_inertia_of_links_that_move_as_one_is_that_of_the_whole(mujoco):
    # A slab in two halves, one of them turned about the vertical by a quarter.
    whole = {"name": "a", "geoms": [box((0.4, 0.1, 0.02), mass=2)]}
    half = {"name": "a", "geoms": [box((0.2, 0.1, 0.02), (-0.1, 0, 0), mass=1)]}
    other = {"name": "b", "geoms": [box((0.1, 0.2, 0.02), mass=1)]}
    glue = {"name": "glue", "parent": "a", "child": "b", "type": "fixed", "origin": [0.1, 0, 0], "quat": [math.sqrt(0.5), 0, 0, math.sqrt(0.5)]}  # fmt: skip

    def least(links, joints):
        asset = validate(wide({"name": "it", "mount": "mounted", "links": links, "joints": joints}))  # fmt: skip
        return asset_check._weight(asset_check._Held(asset, hold=True), [v["name"] for v in links])  # fmt: skip

    one, two = least([whole], []), least([half, other], [glue])
    assert one[0] == pytest.approx(two[0]) and one[1] == pytest.approx(two[1])


@pytest.mark.parametrize("mount", ["standing", "mounted"])
def test_a_thing_without_joints_is_checked_at_rest(mujoco, store, mount):
    block = {"name": "block", "mount": mount, "links": [{"name": "body", "geoms": [box((0.2, 0.2, 0.1))]}], "joints": []}  # fmt: skip
    report = look(wide(block, store), store)
    assert report["verdict"] == "verified", report["reasons"]
    skipped = {n for n, t in report["tests"].items() if t["status"] == "not_applicable"}
    motion = {n for n, (part, _) in asset_check.TESTS.items() if part == "motion"}
    upright = {"stays_upright", "stays_put"} if mount == "mounted" else set()
    assert skipped == motion | upright | {"joints_stay_at_rest", "mass_as_expected", "size_as_expected"}  # fmt: skip


def test_a_hinge_without_an_end_is_swept_all_the_way_round_and_not_pushed(mujoco):
    def spun(at, **more):
        # A pointer on a disc's axle, and a post it meets half a turn from where it rests.
        value = wide(pair(box((0.3, 0.3, 0.02)), box((0.12, 0.01, 0.01), (0.07, 0, 0.03)), range=None, friction_loss=0.1, **more))  # fmt: skip
        value["links"][0]["geoms"].append(box((0.02, 0.02, 0.06), (at, 0, 0.03)))
        return look(value)

    clear = spun(-0.14)
    assert clear["verdict"] == "verified", clear["reasons"]
    for name in ("joints_move", "joints_stop_at_limits", "joint_ranges"):
        assert clear["tests"][name]["status"] == "not_applicable"
    assert clear["tests"]["sweep_is_clear"]["status"] == "passed"
    for rest in (0.0, 1.0):
        hit = failed(spun(-0.1, rest=rest))
        assert set(hit) == {"collides_on_sweep"} and "base_1 and part_0 overlap" in hit["collides_on_sweep"]  # fmt: skip


def test_what_is_only_seen_is_nothing_to_the_checks(mujoco, store):
    value = wide(cabinet(), store)
    # A visual as large as the case, all through the door.
    cube = value["links"][0]["geoms"][0]["mesh"]
    value["links"][0]["visuals"] = [{"mesh": cube, "scale": [0.9, 0.9, 0.9]}]
    value["links"][1]["visuals"] = [{"mesh": cube, "scale": [0.9, 0.9, 0.9]}]
    report = look(value, store)
    assert report["verdict"] == "verified", report["reasons"]


def test_a_joint_that_moves_only_a_weight_has_nothing_to_collide(mujoco):
    value = wide(pair(box((0.1, 0.1, 0.1)), box((0.1, 0.1, 0.1))))
    value["links"][1] = {"name": "part", "geoms": [], "inertial": {"mass": 1, "inertia": [0.01, 0.01, 0.01, 0, 0, 0]}}  # fmt: skip
    report = look(value)
    assert report["tests"]["sweep_is_clear"]["readings"] == {"deepest_seen_m": {"turn": 0.0}}  # fmt: skip
    assert report["tests"]["link_mass"]["readings"]["density_kg_m3"]["part"] is None
    assert report["tests"]["parts_are_together"]["status"] == "passed"
    # A hand has nothing to push on.
    assert report["tests"]["joints_move"]["status"] == "not_applicable"
    assert report["tests"]["joint_ranges"]["status"] == "passed"


def test_the_job_checks_a_record_of_the_store(mujoco, store, tmp_path, capsys):
    raw = json.dumps(wide(cabinet(), store)).encode()
    digest = store.put(raw)
    at = ["--store", str(store.root)]
    assert gen_asset.main(["--asset", digest, *at, "--out", str(tmp_path / "a")]) == 0
    account = json.loads((tmp_path / "a" / "asset.json").read_text())
    assert (account["format"], account["verdict"], account["spec"]["sha256"]) == (2, "verified", digest)  # fmt: skip
    assert len(account["files"]) == 1 and (tmp_path / "a" / "spec.json").read_bytes() == raw  # fmt: skip
    (tmp_path / "in.json").write_bytes(raw)
    assert gen_asset.main(["--spec", str(tmp_path / "in.json"), *at, "--out", str(tmp_path / "b")]) == 0  # fmt: skip
    capsys.readouterr()
    for given, status, why in (
        (["--asset", digest], 1, "it needs --store"),
        (["--spec", str(tmp_path / "in.json")], 4, "no store was named"),
        (["--asset", "0" * 64, *at], 4, "is not in the asset store"),
    ):
        assert gen_asset.main([*given, "--out", str(tmp_path / "c")]) == status
        assert why in capsys.readouterr().err and not (tmp_path / "c").exists()
