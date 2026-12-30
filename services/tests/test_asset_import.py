"""URDF and MJCF files made into records of the asset store (``scenes/asset_import.py``).

What compares an import with MuJoCo's own reading of the file is skipped where MuJoCo is not installed.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pi_embodied_services.scenes import asset_import, asset_spec, mesh, spec
from pi_embodied_services.scenes.asset_import import load_file
from pi_embodied_services.scenes.asset_store import AssetStore
from pi_embodied_services.scenes.compile import asset_mjcf
from pi_embodied_services.scenes.spec import SpecError
from tests.test_asset_record import box, ell

URDF = """<?xml version="1.0"?>
<!-- An arm. -->
<robot name="Test-Arm">
  <material name="red"><color rgba="1 0 0 1"/></material>
  <link name="Base.Link">
    <inertial><origin xyz="0 0 0.05" rpy="0 0 1.5707963267948966"/><mass value="2"/>
      <inertia ixx="0.01" iyy="0.02" izz="0.025" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><origin xyz="0 0 0.1"/><geometry><mesh filename="package://arm/meshes/ell.obj" scale="0.1 0.1 0.1"/></geometry><material name="red"/></visual>
    <visual><geometry><mesh filename="meshes/base.dae"/></geometry></visual>
    <collision><origin xyz="-0.05 -0.05 0"/><geometry><mesh filename="meshes/box.STL" scale="0.1 0.1 0.1"/></geometry></collision>
  </link>
  <link name="upper">
    <collision><origin xyz="0 0 0.1" rpy="0.1 0.2 0.3"/><geometry><cylinder radius="0.02" length="0.2"/></geometry></collision>
    <collision><origin xyz="0 0 0.2"/><geometry><sphere radius="0.03"/></geometry></collision>
  </link>
  <link name="tool0"/>
  <link name="slider"><collision><geometry><box size="0.05 0.04 0.03"/></geometry></collision></link>
  <link name="wheel"><collision><geometry><box size="0.05 0.04 0.03"/></geometry></collision></link>
  <joint name="lift" type="revolute"><parent link="Base.Link"/><child link="upper"/><origin xyz="0 0 0.12" rpy="0.4 -0.3 1.1"/>
    <axis xyz="0 2 0"/><limit lower="0.2" upper="1.5" effort="10" velocity="2"/><dynamics damping="0.7" friction="0.1"/></joint>
  <joint name="tip" type="fixed"><parent link="upper"/><child link="tool0"/><origin xyz="0 0 0.25"/></joint>
  <joint name="slide" type="prismatic"><parent link="tool0"/><child link="slider"/><origin xyz="0 0 0.05"/><limit lower="-0.1" upper="0.1"/><mimic joint="lift"/></joint>
  <joint name="roll" type="continuous"><parent link="slider"/><child link="wheel"/><origin xyz="0 0 0.05"/></joint>
  <transmission name="t"/>
</robot>
"""  # fmt: skip

MJCF = """<mujoco model="lamp">
  <compiler angle="degree" meshdir="meshes" eulerseq="XYZ"/>
  <default>
    <geom friction="0.6 0.01 0.001" density="300"/>
    <default class="hinge"><joint axis="0 1 0" damping="0.3" range="-30 60"/>
      <default class="stiff"><joint damping="2"/></default></default>
    <default class="tilted"><geom quat="0 1 0 0"/></default>
    <default class="visual"><geom contype="0" conaffinity="0" group="1" density="0"/></default>
  </default>
  <asset>
    <mesh name="cube" file="box.STL" scale="0.2 0.1 0.05"/>
    <mesh name="tetra" vertex="0 0 0 0.1 0 0 0 0.1 0 0 0 0.1"/>
    <mesh name="ell" file="ell.obj" scale="0.05 0.05 0.05"/>
    <texture name="t" type="2d" builtin="flat" width="4" height="4"/>
  </asset>
  <worldbody>
    <light pos="0 0 3"/>
    <body name="lamp" pos="1 2 3">
      <freejoint/>
      <geom type="mesh" mesh="cube" pos="-0.1 -0.05 0" mass="0.8"/>
      <geom type="mesh" mesh="ell" class="visual" rgba="0 1 0 1"/>
      <body name="arm" pos="0 0 0.06" euler="10 20 30" childclass="hinge">
        <joint name="bend" class="stiff" pos="0 0 0.02"/>
        <geom type="capsule" size="0.01" fromto="0 0 0.02 0.03 0 0.2"/>
        <site name="s"/>
        <body name="head" pos="0.03 0 0.21" xyaxes="0 1 0 -1 0 0">
          <joint name="turn" axis="0 0 1" type="hinge" limited="false"/>
          <geom type="mesh" mesh="tetra" axisangle="0 0 1 45" mass="0.3"/>
          <inertial pos="0.01 0.02 0.03" mass="0.2" diaginertia="0.001 0.002 0.0025" euler="0 0 90"/>
          <body name="cap" zaxis="1 0 1"><geom class="tilted" type="box" size="0.01 0.02 0.03" pos="0 0 0.2" axisangle="0 0 1 90"/></body>
        </body>
      </body>
    </body>
  </worldbody>
  <contact><exclude body1="lamp" body2="cap"/></contact>
  <actuator><motor joint="bend"/></actuator>
</mujoco>
"""  # fmt: skip


@pytest.fixture
def folder(tmp_path) -> Path:
    root = tmp_path / "robot"
    (root / "meshes").mkdir(parents=True)
    (root / "meshes" / "box.STL").write_bytes(box())
    (root / "meshes" / "ell.obj").write_bytes(ell())
    (root / "arm.urdf").write_text(URDF)
    (root / "lamp.xml").write_text(MJCF)
    return root


@pytest.fixture
def store(tmp_path) -> AssetStore:
    return AssetStore(tmp_path / "store")


def test_a_urdf_is_made_into_a_record(folder, store):
    digest, report = load_file(folder / "arm.urdf", store)
    record = asset_spec.fetch(digest, "it", store).spec
    assert record["name"] == report["name"] == "test_arm" and record["mount"] == "mounted"  # fmt: skip
    assert report["renamed"] == {"link Base.Link": "base_link"}
    assert report["left_out"] == {
        "joint limit effort": 1, "joint limit velocity": 1, "joint mimic": 1,
        "transmission": 1, "visual .dae": 1,
    }  # fmt: skip
    assert report["colliders"] == {"meshes/box.STL": {"pieces": 1, "off": 0.0}}
    base, upper, tool, slider, _ = record["links"]
    assert base["geoms"][0]["type"] == "mesh" and base["geoms"][0]["scale"] == [0.1] * 3
    assert base["visuals"][0]["rgba"] == [1, 0, 0, 1]
    # A quarter turn about z changes the places of x and y.
    assert np.allclose(base["inertial"]["inertia"], [0.02, 0.01, 0.025, 0, 0, 0])
    assert [g["type"] for g in upper["geoms"]] == ["cylinder", "sphere"]
    assert tool["geoms"] == [] and slider["geoms"][0]["size"] == [0.05, 0.04, 0.03]
    lift, tip, slide, roll = record["joints"]
    assert lift["type"] == "hinge" and lift["range"] == [0.2, 1.5] and lift["rest"] == 0.2  # fmt: skip
    assert lift["axis"] == [0, 1, 0] and (lift["damping"], lift["friction_loss"]) == (0.7, 0.1)  # fmt: skip
    assert tip["type"] == "fixed" and slide["type"] == "slide" and roll["range"] is None
    # Neighbours, also over the fixed joint; the wheel is next to the slider alone.
    pairs = {frozenset(p) for p in record["contact_free"]}
    assert pairs == {frozenset(p) for p in (("base_link", "upper"), ("upper", "slider"), ("slider", "wheel"))}  # fmt: skip
    # The same file gives the same record.
    assert load_file(folder / "arm.urdf", store)[0] == digest


def test_a_mass_without_an_inertia_is_spread_over_the_shapes(folder, store):
    zeros = URDF.replace('ixx="0.01" iyy="0.02" izz="0.025"', 'ixx="0" iyy="0" izz="0"')
    (folder / "arm.urdf").write_text(zeros)
    digest, report = load_file(folder / "arm.urdf", store)
    base = asset_spec.fetch(digest, "it", store).spec["links"][0]
    assert base["inertial"] is None and math.isclose(base["geoms"][0]["mass"], 2)
    assert report["left_out"]["inertia of zeros"] == 1
    # A mass that is none leaves the shapes at their density.
    (folder / "arm.urdf").write_text(
        URDF.replace('mass value="2"', 'mass value="1e-8"')
    )
    digest, report = load_file(folder / "arm.urdf", store)
    base = asset_spec.fetch(digest, "it", store).spec["links"][0]
    assert base["inertial"] is None and base["geoms"][0]["density"] == 1000
    assert report["left_out"]["inertial of no mass"] == 1


def test_links_may_be_named_that_never_touch(folder, store):
    digest, _ = load_file(folder / "arm.urdf", store, free=["Base.Link:wheel", "Base.Link:upper"])  # fmt: skip
    pairs = asset_spec.fetch(digest, "it", store).spec["contact_free"]
    assert ["base_link", "wheel"] in pairs and len(pairs) == 4
    for bad in ("Base.Link", "Base.Link:lid", "wheel:wheel", "a:b:c"):
        with pytest.raises(SpecError, match="not two links of the file"):
            load_file(folder / "arm.urdf", store, free=[bad])


def test_links_in_each_other_at_rest_are_reported_and_not_freed(folder, store):
    # The slider is let down into the base: they are no neighbours.
    text = URDF.replace('<child link="slider"/><origin xyz="0 0 0.05"/>', '<child link="slider"/><origin xyz="0 0 -0.3"/>')  # fmt: skip
    (folder / "deep.urdf").write_text(text)
    digest, report = load_file(folder / "deep.urdf", store)
    (first, *_) = report["overlaps"]
    assert first["links"] == ["Base.Link", "slider"] and first["free"] == "Base.Link:slider"  # fmt: skip
    depths = [o["depth"] for o in report["overlaps"]]
    assert depths == sorted(depths, reverse=True) and depths[-1] > 1e-3
    free = asset_spec.fetch(digest, "it", store).spec["contact_free"]
    assert ["base_link", "slider"] not in free and ["slider", "base_link"] not in free
    # Named, each is no longer reported.
    _, report = load_file(folder / "deep.urdf", store, free=[o["free"] for o in report["overlaps"]])  # fmt: skip
    assert report["overlaps"] == []


def test_a_collider_that_falls_short_is_reported_in_metres(folder, store):
    # A ball of 2 m in the file, used at a tenth and at a twentieth.
    rng = np.random.default_rng(0)
    ball = rng.normal(size=(1000, 3))
    ball /= np.linalg.norm(ball, axis=1, keepdims=True)
    (folder / "meshes" / "box.STL").write_bytes(mesh.to_stl(mesh.hull(ball)))
    _, off = mesh.few(ball, mesh.PIECE_VERTICES, "it")
    _, report = load_file(folder / "arm.urdf", store)
    said = report["colliders"]["meshes/box.STL"]
    assert said["pieces"] == 1 and math.isclose(said["off"], off / 10, abs_tol=1e-5)


def test_an_import_may_be_scaled(folder, store):
    one = asset_spec.fetch(load_file(folder / "arm.urdf", store)[0], "it", store).spec
    two = asset_spec.fetch(load_file(folder / "arm.urdf", store, scale=2)[0], "it", store).spec  # fmt: skip
    low, high = (np.array(v) for v in asset_spec.extent(one))
    low2, high2 = (np.array(v) for v in asset_spec.extent(two))
    # But for the slide, whose rest is its zero both times.
    assert np.allclose([low * 2, high * 2], [low2, high2], atol=1e-6)
    assert two["joints"][2]["range"] == [-0.2, 0.2]
    assert two["links"][0]["inertial"]["mass"] == 16
    assert math.isclose(two["links"][0]["inertial"]["inertia"][0], 0.02 * 32)


def test_an_mjcf_is_made_into_a_record(folder, store):
    digest, report = load_file(folder / "lamp.xml", store)
    record = asset_spec.fetch(digest, "it", store).spec
    assert record["mount"] == "standing" and len(record["links"]) == 4
    assert report["left_out"] == {"actuator motor": 1, "site": 1}
    lamp, arm, head, cap = record["links"]
    assert lamp["geoms"][0]["mass"] == 0.8 and lamp["geoms"][0]["friction"] == 0.6
    assert lamp["visuals"][0]["rgba"] == [0, 1, 0, 1]
    # Its own rotation takes the place of its class's.
    half = math.sqrt(0.5)
    assert np.allclose(cap["geoms"][0]["quat"], [half, 0, 0, half])
    assert arm["geoms"][0]["density"] == 300 and head["inertial"]["mass"] == 0.2
    bend, turn, fixed = record["joints"]
    assert bend["damping"] == 2 and np.allclose(bend["range"], np.radians([-30, 60]))
    assert turn["range"] is None and turn["damping"] == 0.3 and fixed["type"] == "fixed"
    # The arm's frame is at its joint's anchor, 2 cm up its own z.
    assert np.allclose(np.linalg.norm(np.array(bend["origin"]) - [0, 0, 0.06]), 0.02)
    assert {"lamp", "cap"} in [set(p) for p in record["contact_free"]]


REFUSED = [
    (lambda t: '<!DOCTYPE robot [<!ENTITY a "b">]>' + t.split("?>", 1)[1], "a document type"),
    (lambda t: t.replace("<!-- An arm. -->", '<!DOCTYPE robot SYSTEM "file:///etc/passwd">'), "a document type"),
    (lambda t: t.replace("<!-- An arm. -->", "<?x y?>"), "an instruction"),
    (lambda t: t.replace('name="Test-Arm"', "<"), "no XML"),
    (lambda t: t.replace("robot", "sdf"), "neither a URDF"),
    (lambda t: t.replace("meshes/box.STL", "../secret.stl"), "no file below"),
    (lambda t: t.replace("meshes/box.STL", "meshes/../../secret.stl"), "no file below"),
    (lambda t: t.replace("meshes/box.STL", "/etc/passwd.stl"), "no file below"),
    (lambda t: t.replace("meshes/box.STL", "file:///etc/passwd.stl"), "no file below"),
    (lambda t: t.replace("meshes/box.STL", "package://../secret.stl"), "cannot be read"),
    (lambda t: t.replace("meshes/box.STL", "http://example.com/a.stl"), "no file below"),
    (lambda t: t.replace("meshes/box.STL", "meshes/none.stl"), "cannot be read"),
    (lambda t: t.replace("meshes/box.STL", "link.stl"), "cannot be read"),
    (lambda t: t.replace("meshes/box.STL", "linked/box.STL"), "cannot be read"),
    (lambda t: t.replace("meshes/box.STL", "pipe.stl"), "no regular file"),
    (lambda t: t.replace("meshes/box.STL", "meshes/base.dae"), "STL and OBJ are read"),
    (lambda t: t.replace("meshes/box.STL", "arm.urdf.obj"), "cannot be read"),
    (lambda t: t.replace('type="revolute"', 'type="planar"'), "is of the type 'planar'"),
    (lambda t: t.replace('child link="upper"', 'child link="lower"'), "no child among the links"),
    (lambda t: t.replace('link name="wheel"', 'link name="upper"'), "two links are named"),
    (lambda t: t.replace('radius="0.02"', 'radius="-1"'), "not over 0"),
    (lambda t: t.replace('radius="0.02"', 'radius="nan"'), "is not 1 numbers"),
    (lambda t: t.replace("<sphere", "<plane"), "collides as a <plane>"),
    (lambda t: t.replace('ixx="0.01"', 'ixx="0.5"'), "is no body's"),
    (lambda t: t.replace('axis xyz="0 2 0"', 'axis xyz="0 0 0"'), "no rotation|no direction"),
    (lambda t: t.replace("</robot>", '<link name="lost"/></robot>'), "exactly one link is the root"),
    (lambda t: t.replace("</robot>", "".join(f'<link name="l{i}"/>' for i in range(60)) + "</robot>"), "at most 64"),
]  # fmt: skip


@pytest.mark.parametrize("change, why", REFUSED)
def test_a_urdf_is_refused(folder, store, tmp_path, change, why):
    (tmp_path / "secret.stl").write_bytes(box())
    (folder / "link.stl").symlink_to(tmp_path / "secret.stl")
    (folder / "linked").symlink_to(folder / "meshes")
    os.mkfifo(folder / "pipe.stl")
    (folder / "bad.urdf").write_text(change(URDF))
    with pytest.raises(SpecError, match=why):
        load_file(folder / "bad.urdf", store)


def test_what_a_file_names_is_looked_for_below_the_folder_it_is_given(folder, store):
    (folder / "urdf").mkdir()
    (folder / "urdf" / "arm.urdf").write_text(URDF.replace('"meshes/', '"../meshes/'))
    with pytest.raises(SpecError, match="no file below"):
        load_file(folder / "urdf" / "arm.urdf", store)
    load_file(folder / "urdf" / "arm.urdf", store, root=folder)
    with pytest.raises(SpecError, match="not below the folder"):
        load_file(folder / "arm.urdf", store, root=folder / "urdf")
    # In a folder of the package's name too.
    (folder.parent / "arm").symlink_to(folder)
    with pytest.raises(SpecError, match="cannot be read|no file below"):
        load_file(folder / "arm.urdf", store, root=folder.parent)


def test_other_encodings_and_long_files_are_refused(folder, store, monkeypatch):
    (folder / "bad.urdf").write_bytes(URDF.encode("utf-16"))
    with pytest.raises(SpecError, match="not UTF-8"):
        load_file(folder / "bad.urdf", store)
    monkeypatch.setattr(asset_import, "XML_BYTES", 100)
    with pytest.raises(SpecError, match="at most 100"):
        load_file(folder / "arm.urdf", store)


REFUSED_MJCF = [
    (lambda t: t.replace("<asset>", '<include file="/etc/passwd"/><asset>'), "<include>"),
    (lambda t: t.replace("<site", "<attach").replace("<asset>", "<asset>"), "<attach>"),
    (lambda t: t.replace('<site name="s"/>', '<replicate count="9"/>'), "<replicate>"),
    (lambda t: t.replace('<site name="s"/>', "<thing/>"), "has a <thing>"),
    (lambda t: t.replace('file="box.STL"', 'file="../../secret.stl"'), "no file below"),
    (lambda t: t.replace('meshdir="meshes"', 'meshdir="/etc"'), "no file below"),
    (lambda t: t.replace('file="box.STL"', 'file="box.msh"'), "STL and OBJ are read"),
    (lambda t: t.replace('mesh="tetra"', 'mesh="none"'), "does not have"),
    (lambda t: t.replace('class="stiff" pos', 'class="soft" pos'), "no default class 'soft'"),
    (lambda t: t.replace('type="capsule"', 'type="ellipsoid"'), "collides as a ellipsoid"),
    (lambda t: t.replace('limited="false"', 'ref="3"'), "has a ref"),
    (lambda t: t.replace('name="turn" axis', 'name="turn" type="ball" x').replace('type="hinge" limited', 'limited'), "'ball'"),
    (lambda t: t.replace('<site name="s"/>', '<joint/>'), "has 2 joints"),
    (lambda t: t.replace("<freejoint/>", "<joint/>"), "a joint to the world"),
    (lambda t: t.replace('<site name="s"/>', '<freejoint/>'), "is in a body"),
    (lambda t: t.replace("</worldbody>", '<body name="other"/></worldbody>'), "it has lamp, other"),
    (lambda t: t.replace('eulerseq="XYZ"', 'eulerseq="abc"'), "eulerseq"),
    (lambda t: t.replace('angle="degree"', 'coordinate="global"'), "not local"),
    (lambda t: t.replace('euler="10 20 30"', 'euler="10 20 30" quat="1 0 0 0"'), "two ways"),
    (lambda t: t.replace('scale="0.2 0.1 0.05"', 'refpos="1 0 0"'), "has a refpos"),
    (lambda t: t.replace('vertex="0 0 0 ', 'vertex="0 0 '), "three numbers to a vertex"),
    (lambda t: t.replace(' name="tetra"', ' name="tetra" face="0 1 9"'), "three of its vertices"),
    (lambda t: t.replace('range="-30 60"', 'range="60 -30"'), "range"),
]  # fmt: skip


@pytest.mark.parametrize("change, why", REFUSED_MJCF)
def test_an_mjcf_is_refused(folder, store, tmp_path, change, why):
    (tmp_path / "secret.stl").write_bytes(box())
    text = change(MJCF)
    assert text != MJCF
    (folder / "bad.xml").write_text(text)
    with pytest.raises(SpecError, match=why):
        load_file(folder / "bad.xml", store)


def test_one_body_of_a_world_is_taken_by_its_name(folder, store):
    (folder / "two.xml").write_text(MJCF.replace("</worldbody>", '<body name="Stool"><geom size="0.1"/></body></worldbody>'))  # fmt: skip
    digest, report = load_file(folder / "two.xml", store, body="Stool", name="stool")
    assert (report["links"], report["mount"], report["name"]) == (1, "mounted", "stool")


def test_a_deep_file_is_refused_and_does_not_end_the_reader(folder, store):
    deep = "<body>" * 5000 + "</body>" * 5000
    (folder / "deep.xml").write_text(f"<mujoco><worldbody>{deep}</worldbody></mujoco>")
    with pytest.raises(SpecError, match="over 64 links"):
        load_file(folder / "deep.xml", store)


def test_the_command_prints_the_record_and_refuses(folder, store):
    run = lambda *a: subprocess.run([sys.executable, "-m", "pi_embodied_services.scenes.asset_import", "--store", str(store.root), *a], capture_output=True, text=True, cwd=Path(__file__).parents[1])  # noqa: E731  # fmt: skip
    done = run("--file", str(folder / "arm.urdf"), "--name", "arm")
    assert done.returncode == 0, done.stderr
    said = json.loads(done.stdout)
    assert asset_spec.fetch(said["asset"], "it", store).name == "arm"
    (folder / "bad.urdf").write_text("<robot>")
    assert run("--file", str(folder / "bad.urdf")).returncode == 4
    assert run("--file", str(folder / "none.urdf")).returncode == 1


# ---------------------------------------------------------------------------
# MuJoCo's own reading of the same file


@pytest.mark.parametrize("name", ["arm.urdf", "lamp.xml"])
def test_the_record_is_the_model_mujoco_reads(folder, store, name):
    mujoco = pytest.importorskip("mujoco")
    text = (folder / name).read_text()
    text = text.replace('<visual><geometry><mesh filename="meshes/base.dae"/></geometry></visual>', "")  # fmt: skip
    text = text.replace("package://arm/", "")
    # MuJoCo welds a URDF's fixed links into one and drops their paths unless it is told not to.
    keep = '<mujoco><compiler strippath="false" fusestatic="false" discardvisual="true"/></mujoco>'  # fmt: skip
    text = text.replace("</robot>", keep + "</robot>")
    (folder / name).write_text(text)
    theirs = mujoco.MjModel.from_xml_path(str(folder / name))
    digest, _ = load_file(folder / name, store)
    asset = asset_spec.fetch(digest, "it", store)
    ours = mujoco.MjModel.from_xml_string(asset_mjcf(asset))
    names = {link["name"] for link in asset.spec["links"]}
    given = {"base_link": "Base.Link"}
    a, b = mujoco.MjData(theirs), mujoco.MjData(ours)
    rng = np.random.default_rng(0)
    root = asset_spec.root_of(asset.spec)
    for _ in range(5):
        for joint in asset.spec["joints"]:
            if joint["type"] != "fixed":
                at = rng.uniform(*(joint["range"] or (-3, 3)))
                a.joint(joint["name"]).qpos[0] = b.joint(joint["name"]).qpos[0] = at
        mujoco.mj_forward(theirs, a)
        mujoco.mj_forward(ours, b)

        def seen(data, model, body, frame):
            """Where a body's centre of mass and shapes are, from the root body."""
            at = data.body(body)
            turn = data.body(frame).xmat.reshape(3, 3)
            geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == at.id and model.geom_contype[g]]  # fmt: skip
            points = [at.xipos, *(data.geom_xpos[g] for g in geoms)]
            return [(p - data.body(frame).xpos) @ turn for p in points]

        for link in names:
            other = given.get(link, link)
            if not theirs.body(other).mass[0]:
                continue
            want = seen(a, theirs, other, given.get(root, root))
            got = seen(b, ours, link, root)
            assert len(want) == len(got)
            for p, q in zip(want, got):
                assert np.allclose(p, q, atol=1e-5), (link, p, q)
            assert math.isclose(theirs.body(other).mass[0], ours.body(link).mass[0], rel_tol=1e-4)  # fmt: skip
            assert np.allclose(sorted(theirs.body(other).inertia), sorted(ours.body(link).inertia), rtol=1e-3, atol=1e-9)  # fmt: skip


def test_rotations_are_read_as_they_are_written():
    along = asset_import._along
    for z in ([0, 0, 1], [0, 0, -1], [1, 0, 0], [1, -2, 3]):
        turn = np.array(spec._matrix(along(z, "it")))
        assert np.allclose(turn[:, 2], np.array(z) / np.linalg.norm(z))
    rng = np.random.default_rng(0)
    for _ in range(50):
        x, y = rng.normal(size=(2, 3))
        turn = np.array(spec._matrix(asset_import._of_axes(x, y, "it")))
        assert np.allclose(turn[:, 0], x / np.linalg.norm(x)) and turn[:, 1] @ y > 0
        assert np.allclose(turn @ turn.T, np.eye(3)) and np.linalg.det(turn) > 0
