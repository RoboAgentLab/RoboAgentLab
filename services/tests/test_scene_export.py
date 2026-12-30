"""Scenes and assets written as USD and as SDF (``scenes/export.py``). The masses, places and joints of both are held against
MuJoCo's reading of the compiled model, and the USD is read by OpenUSD's own library where that is installed (usd-core)."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from pi_embodied_services.scenes import export, picture
from pi_embodied_services.scenes.asset_store import AssetStore
from pi_embodied_services.scenes.compile import read_scene, to_mjcf
from pi_embodied_services.scenes.spec import _matrix, validate
from tests.test_asset_record import with_robot


def full(store) -> dict:
    """A scene with one of everything: an asset with joints, a robot, a room, pictures, a camera and lights."""
    red = store.put(picture.png(2, 2, bytes([200, 0, 0] * 4)))
    s = with_robot(store)
    s["world"] = {"size": [6, 6, 3], "gravity": [0, 1, -9]}
    s["ground"] = {"material": {"texture": red, "tile": 0.5}}
    s["bodies"][1]["geoms"][0]["material"] = {
        "texture": red,
        "roughness": 0.3,
        "metallic": 0.1,
    }
    s["bodies"].append({"name": "pill", "pos": [1.2, 1, 1], "quat": [0.8, 0.6, 0, 0], "geoms": [
        {"type": "capsule", "radius": 0.05, "length": 0.2, "density": 500},
        {"type": "sphere", "radius": 0.06, "pos": [0, 0.02, 0.15], "mass": 0.4},
        {"type": "box", "size": [0.1, 0.2, 0.05], "pos": [0.05, 0, -0.1], "quat": [0.6, 0, 0.8, 0]},
    ]})  # fmt: skip
    s["lights"] = [{"name": "sun", "pos": [0, 0, 2.5], "look_at": [0.75, 0, 0]}]
    s["floor_plan"] = {"rooms": [{"name": "hall", "center": [0, 0], "size": [5, 5]}], "openings": [{"name": "way", "type": "door", "room": "hall", "wall": "east", "at": 1}]}  # fmt: skip
    return s


def turned(r: float, p: float, y: float) -> np.ndarray:
    """What SDFormat says these three angles are."""
    cr, sr, cp, sp, cy, sy = (f(a) for a in (r, p, y) for f in (math.cos, math.sin))
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])  # fmt: skip


def placed(pose) -> np.ndarray:
    out = np.eye(4)
    out[:3, 3], out[:3, :3] = pose[:3], turned(*pose[3:])
    return out


@pytest.fixture
def made(tmp_path):
    store = AssetStore(tmp_path / "store")
    xml = to_mjcf(validate(full(store), store))
    (tmp_path / "scene.xml").write_text(xml)
    return tmp_path, store, xml


def mujoco_of(xml: str):
    mujoco = pytest.importorskip("mujoco")
    from pi_embodied_services.scenes.compile import unpainted

    model = mujoco.MjModel.from_xml_string(unpainted(xml))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def test_masses_and_places_are_mujocos(made):
    _, _, xml = made
    model, data = mujoco_of(xml)
    root, _ = read_scene(xml)
    links = export._Model(root).links
    assert len(links) == model.nbody - 1
    for link in links:
        i = model.body(link["name"]).id
        assert link["at"][:3, 3] == pytest.approx(data.xpos[i], abs=1e-9)
        assert link["at"][:3, :3] == pytest.approx(data.xmat[i].reshape(3, 3), abs=1e-9)
        mass, centre, inertia = link["mass"]
        turn = np.array(_matrix(model.body_iquat[i]))
        assert mass == pytest.approx(model.body_mass[i], rel=1e-5)
        assert centre == pytest.approx(model.body_ipos[i], abs=1e-6)
        assert inertia == pytest.approx(
            turn @ np.diag(model.body_inertia[i]) @ turn.T, rel=1e-4, abs=1e-8
        )


def test_rotations_go_there_and_back():
    rng = np.random.default_rng(0)
    qs = [
        *rng.normal(size=(50, 4)),
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0.5**0.5, 0, 0.5**0.5, 0],
        [0.5, 0.5, 0.5, 0.5],
        [0.5**0.5, 0, -(0.5**0.5), 0],
    ]
    for q in qs:
        m = np.array(_matrix(np.array(q) / np.linalg.norm(q)))
        assert np.array(_matrix(export.quaternion(m))) == pytest.approx(m, abs=1e-9)
        r, p, y = export.rpy(m)
        assert turned(r, p, y) == pytest.approx(m, abs=1e-7)


def test_openusd_reads_what_was_meant(made):
    pytest.importorskip("pxr.Usd")
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    folder, store, xml = made
    said = export.export("usd", folder / "usd", store, scene=folder / "scene.xml")
    stage = Usd.Stage.Open(str(folder / "usd" / said["file"]))
    assert (
        UsdGeom.GetStageMetersPerUnit(stage) == 1
        and UsdGeom.GetStageUpAxis(stage) == "Z"
    )
    model, data = mujoco_of(xml)
    cache = UsdGeom.XformCache()
    world = lambda prim: np.array(cache.GetLocalToWorldTransform(prim)).T  # noqa: E731
    moving = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    assert {p.GetName() for p in moving} == {
        "cup",
        "pill",
        "body",
        "flap",
        "upper",
        "hand",
    }
    for prim in moving:
        path = str(prim.GetPath()).split("/")[2:]
        i = model.body("/".join(path)).id
        assert world(prim)[:3, 3] == pytest.approx(data.xpos[i], abs=1e-6)
        assert world(prim)[:3, :3] == pytest.approx(
            data.xmat[i].reshape(3, 3), abs=1e-6
        )
        assert UsdPhysics.MassAPI(prim).GetMassAttr().Get() == pytest.approx(
            model.body_mass[i], rel=1e-5
        )
    # At each joint both frames meet when the joint is moved from its zero to where the asset rests.
    hinge = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath("/World/tray/Joint_flap"))
    frames = []
    for k in ("0", "1"):
        body = stage.GetPrimAtPath(getattr(hinge, f"GetBody{k}Rel")().GetTargets()[0])
        q = getattr(hinge, f"GetLocalRot{k}Attr")().Get()
        at = np.eye(4)
        at[:3, :3] = _matrix([q.GetReal(), *q.GetImaginary()])
        at[:3, 3] = getattr(hinge, f"GetLocalPos{k}Attr")().Get()
        frames.append(world(body) @ at)
    between = np.linalg.inv(frames[0]) @ frames[1]
    assert between[:3, 3] == pytest.approx([0, 0, 0], abs=1e-6)
    assert math.atan2(between[2, 1], between[1, 1]) == pytest.approx(0.5, abs=1e-6)
    axis = data.xaxis[model.joint("tray/hinge").id]
    assert frames[1][:3, 0] == pytest.approx(axis, abs=1e-6)
    assert hinge.GetLowerLimitAttr().Get() == pytest.approx(math.degrees(-1))
    assert hinge.GetCollisionEnabledAttr().Get() is True
    drive = UsdPhysics.DriveAPI(hinge.GetPrim(), "angular")
    assert (
        drive.GetDampingAttr().Get() == pytest.approx(0.1 * math.pi / 180)
        and drive.GetStiffnessAttr().Get() == 0
    )
    assert (
        not UsdPhysics.RevoluteJoint(stage.GetPrimAtPath("/World/arm/Joint_upper"))
        .GetLowerLimitAttr()
        .HasAuthoredValue()
    )
    pairs = (
        UsdPhysics.FilteredPairsAPI(stage.GetPrimAtPath("/World/tray/body"))
        .GetFilteredPairsRel()
        .GetTargets()
    )
    assert [str(p) for p in pairs] == ["/World/tray/flap"]
    # Every path that is named is there, and every shape that collides rubs.
    for prim in stage.Traverse():
        for rel in prim.GetRelationships():
            assert all(
                stage.GetPrimAtPath(t.GetPrimPath()) for t in rel.GetTargets()
            ), rel
        for a in prim.GetAttributes():
            assert all(stage.GetAttributeAtPath(t) for t in a.GetConnections()), a
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            rub, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
            assert (
                UsdPhysics.MaterialAPI(rub.GetPrim()).GetDynamicFrictionAttr().Get() > 0
            )
    solid = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
    assert len(solid) == int((model.geom_contype > 0).sum())
    gravity = UsdPhysics.Scene(stage.GetPrimAtPath("/World/pi_physics"))
    assert np.array(
        gravity.GetGravityDirectionAttr().Get()
    ) * gravity.GetGravityMagnitudeAttr().Get() == pytest.approx([0, 1, -9], abs=1e-5)


def test_a_picture_goes_beside_the_usd_the_right_way_up(made):
    pytest.importorskip("pxr.Usd")
    from pxr import Usd, UsdGeom

    folder, store, xml = made
    said = export.export("usd", folder / "usd", store, scene=folder / "scene.xml")
    (texture,) = said["files"]
    text = (folder / "usd" / "scene.usda").read_text()
    assert (
        f"@./{texture}@" in text
        and (folder / "usd" / texture).read_bytes()[:4] == b"\x89PNG"
    )
    stage = Usd.Stage.Open(str(folder / "usd" / "scene.usda"))
    floor = stage.GetPrimAtPath("/World/pi_ground_picture")
    points = np.array(UsdGeom.Mesh(floor).GetPointsAttr().Get())
    st = np.array(UsdGeom.PrimvarsAPI(floor).GetPrimvar("st").Get())
    # Two pictures a metre, up in the picture where y goes up.
    assert (st - st[0]) == pytest.approx((points - points[0])[:, :2] * 2)


def test_an_sdf_has_every_link_joint_and_shape(made):
    folder, store, xml = made
    said = export.export("sdf", folder / "sdf", store, scene=folder / "scene.xml")
    world = ET.parse(folder / "sdf" / "scene.sdf").getroot().find("world")
    models = {m.get("name"): m for m in world.findall("model")}
    assert set(models) == {
        "pi_ground",
        "pi_cameras",
        "table",
        "cup",
        "pill",
        "tray",
        "arm",
        "pi_room_hall",
    }
    assert (
        models["table"].findtext("static") == "true"
        and models["cup"].findtext("static") == "false"
    )
    assert models["pi_room_hall"].findtext("static") == "true"
    model, data = mujoco_of(xml)
    number = lambda el, tag: [float(w) for w in el.findtext(tag).split()]  # noqa: E731

    for whose in ("tray", "arm"):
        for link in models[whose].findall("link"):
            i = model.body(f"{whose}/{link.get('name')}").id
            at = placed(number(models[whose], "pose")) @ placed(number(link, "pose"))
            assert at[:3, 3] == pytest.approx(data.xpos[i], abs=1e-6)
            assert at[:3, :3] == pytest.approx(data.xmat[i].reshape(3, 3), abs=1e-6)
            assert number(link, "inertial/mass") == pytest.approx(
                [model.body_mass[i]], rel=1e-5
            )
    flap = models["tray"].find("joint")
    # Counted from where it rests, half a radian from its zero.
    assert (number(flap, "axis/limit/lower"), number(flap, "axis/limit/upper")) == (
        [-1.5],
        [0.5],
    )
    assert [j.get("type") for j in models["arm"].findall("joint")] == [
        "fixed",
        "revolute",
        "fixed",
    ]
    assert models["arm"].find("joint").findtext("parent") == "world"
    for uri in [*world.iter("uri"), *world.iter("albedo_map")]:
        assert uri.text in said["files"] and (folder / "sdf" / uri.text).is_file()
    names = [[e.get("name") for e in x if e.get("name")] for m in models.values() for x in (m.findall("link") + m.findall("joint"), *m.findall("link"))]  # fmt: skip
    assert all(len(n) == len(set(n)) for n in names)


def test_an_sdf_camera_looks_where_mujocos_does(made):
    folder, store, xml = made
    export.export("sdf", folder / "sdf", store, scene=folder / "scene.xml")
    world = ET.parse(folder / "sdf" / "scene.sdf").getroot().find("world")
    _, data = mujoco_of(xml)
    r, p, y = [
        float(w)
        for w in world.find("model[@name='pi_cameras']")
        .find("link/sensor/pose")
        .text.split()
    ][3:]
    ahead = [math.cos(y) * math.cos(p), math.sin(y) * math.cos(p), -math.sin(p)]
    model, _ = mujoco_of(xml)
    assert ahead == pytest.approx(
        -data.cam_xmat[model.camera("front").id].reshape(3, 3)[:, 2], abs=1e-6
    )


def test_what_is_lost_is_said_where_it_applies(made):
    folder, store, _ = made
    usd = export.export("usd", folder / "a", store, scene=folder / "scene.xml")["lost"]
    sdf = export.export("sdf", folder / "b", store, scene=folder / "scene.xml")["lost"]
    assert "a joint's dry friction" in usd and "a joint's dry friction" not in sdf
    assert (
        "the pairs of links that must not touch" in sdf
        and "the pairs of links that must not touch" not in usd
    )
    plain = {
        "version": 1,
        "name": "s",
        "world": {"size": [2, 2, 2]},
        "bodies": [
            {
                "name": "a",
                "pos": [0, 0, 0.1],
                "geoms": [{"type": "sphere", "radius": 0.1}],
            }
        ],
    }
    (folder / "plain.xml").write_text(to_mjcf(validate(plain)))
    for to in export.TO:
        lost = export.export(
            to, folder / f"plain_{to}", store, scene=folder / "plain.xml"
        )["lost"]
        assert len(lost) == 2, "only what is so of every contact"


def test_an_asset_goes_alone_and_nothing_foreign_gets_in(made, capsys):
    folder, store, xml = made
    digest = next(a["asset"] for a in with_robot(store)["assets"])
    call = ["--store", str(folder / "store"), "--out"]
    for to, name in (("usd", "scene.usda"), ("sdf", "scene.sdf")):
        assert (
            export.main(["--to", to, *call, str(folder / to), "--asset", digest]) == 0
        )
        assert json.loads(capsys.readouterr().out)["file"] == name
        # Never over what is there.
        assert (
            export.main(["--to", to, *call, str(folder / to), "--asset", digest]) == 1
        )
    (folder / "bad.xml").write_text(
        xml.replace("<worldbody>", '<worldbody><include file="/etc/hosts"/>')
    )
    assert (
        export.main(
            [
                "--to",
                "usd",
                *call,
                str(folder / "c"),
                "--scene",
                str(folder / "bad.xml"),
            ]
        )
        == 4
    )
    assert (
        export.main(["--to", "usd", *call, str(folder / "c"), "--asset", "../x"]) == 4
    )
    assert not (folder / "c").exists()
