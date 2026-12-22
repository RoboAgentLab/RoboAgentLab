"""Captures of a MuJoCo scene (``infra/real2sim``): the rays, the objects, the cameras and the way back to a scene.

What casts a ray is skipped where MuJoCo is not installed. The depth is held to the sphere tracing of
``tests/test_reconstruct.py``, which knows nothing of MuJoCo.
"""

from __future__ import annotations

import hashlib
import json
import math
import re

import numpy as np
import pytest

from pi_embodied_services.scenes import capture, gen, reconstruct, views
from pi_embodied_services.scenes.compile import to_mjcf
from pi_embodied_services.scenes.spec import DIMENSION, validate
from tests.test_reconstruct import FLOOR, SIX, ball, box, matrix, traced


@pytest.fixture
def mujoco():
    return pytest.importorskip("mujoco")


#: The six things of the reconstruction's tests under names a spec takes.
THINGS = {reconstruct._legal(name, set()): thing for name, thing in SIX.items()}


def scene_of(things: dict[str, dict], **more) -> dict:
    bodies = [
        {"name": name, "pos": t["pos"], "quat": t["quat"], "fixed": name in more.get("fixed", ()), "geoms": [{k: v for k, v in t.items() if k not in ("pos", "quat")}]}
        for name, t in things.items()
    ]  # fmt: skip
    return {"version": 1, "name": "six", "world": {"size": [2.0, 2.0, 1.0]}, "bodies": bodies}  # fmt: skip


@pytest.fixture
def six(mujoco, tmp_path):
    """The compiled scene of the six things, and a capture of it by the command."""
    path = tmp_path / "scene.xml"
    path.write_text(to_mjcf(validate(scene_of(THINGS))))

    def shoot(name: str, *line: str) -> views.Views:
        out = tmp_path / f"{name}.npz"
        assert capture.main(["--scene", str(path), "--out", str(out), *line]) == 0
        return views.load(out)

    shoot.path = path
    return shoot


def test_a_ray_per_pixel_gives_the_depth_along_the_optical_axis_and_whose_it_is(six, capsys):  # fmt: skip
    v = six("a", "--views", "2", "--size", "160x120")
    assert capsys.readouterr().out.strip().endswith("a.npz")
    assert v.objects == tuple(THINGS) and v.fixed == (False,) * 6
    assert (v.depth_from, v.ids_from) == ("simulator", "simulator")
    assert [x.name for x in v.views] == ["view_1", "view_2"]
    for x in v.views:
        depth, hit = traced([FLOOR, *THINGS.values()], x.cam2world, x.K, (160, 120))
        read = x.depth > 0
        # The scene's ground ends with its world; the tracer's does not.
        r, c = np.nonzero(~read)
        way = np.stack([(c - x.K[0, 2]) / x.K[0, 0], (r - x.K[1, 2]) / x.K[1, 1], np.ones(len(c))], 1)  # fmt: skip
        at = x.cam2world[:3, 3] + depth[r, c][:, None] * (way @ x.cam2world[:3, :3].T)
        far = np.abs(at[:, :2]).max(1)
        assert ((depth[r, c] == 0) | (far > 0.999)).all()
        same = x.ids == np.maximum(hit, 0)
        assert (~same & read).sum() <= 5
        assert np.abs(x.depth - depth)[read & same].max() < 1e-4
        # Every object is in the picture, and none is cut by its edge.
        assert set(np.unique(x.ids)) == set(range(7))
        assert not np.concatenate([x.ids[0], x.ids[-1], x.ids[:, 0], x.ids[:, -1]]).any()  # fmt: skip


def test_the_capture_says_what_was_captured_and_holds_the_truth(six):
    v = six("a", "--size", "64x48", "--elevation", "50", "--distance", "1.5")
    raw = six.path.read_bytes()
    assert v.source["scene"] == {"name": "six", "sha256": hashlib.sha256(raw).hexdigest()}  # fmt: skip
    assert v.source["cameras"] == {"views": 3, "distance": 1.5, "elevation": 50, "fovy": 45, "size": [64, 48]}  # fmt: skip
    assert "noise" not in v.source and "env" not in v.source
    assert str(six.path.parent) not in json.dumps(v.source)
    # The first of them sees two sides of a box that is square to the world.
    ahead = v.views[0].cam2world[:3, 2]
    assert math.degrees(math.atan2(-ahead[1], -ahead[0])) == pytest.approx(30)
    for x in v.views:
        eye, ahead = x.cam2world[:3, 3], x.cam2world[:3, 2]
        assert -ahead[2] == pytest.approx(math.sin(math.radians(50)), abs=1e-6)
        assert abs(x.cam2world[2, 0]) < 1e-9 and x.cam2world[2, 1] < 0
        assert np.linalg.norm(eye - v.views[0].cam2world[:3, 3]) == pytest.approx(0 if x is v.views[0] else 1.5 * math.cos(math.radians(50)) * math.sqrt(3), abs=1e-6)  # fmt: skip
    assert set(v.truth["objects"]) == set(THINGS)
    for name, thing in THINGS.items():
        (geom,), approximate = v.truth["objects"][name]["geoms"], v.truth["objects"][name]["approximate"]  # fmt: skip
        assert geom["type"] == thing["type"] and approximate is False
        assert geom["pos"] == pytest.approx(thing["pos"], abs=1e-9)
        assert np.abs(matrix(geom["quat"]) - matrix(thing["quat"])).max() < 1e-6
        for key in ("size", "radius", "length"):
            assert geom.get(key) == (pytest.approx(thing[key], abs=1e-9) if key in thing else None)  # fmt: skip


def test_the_ring_stands_as_far_away_as_shows_everything(six, mujoco, tmp_path):
    for size, fovy in (("60x160", "45"), ("160x60", "30")):
        v = six(size, "--size", size, "--fovy", fovy, "--views", "2")
        high = v.views[0].depth.shape[0]
        assert v.views[0].K[1, 1] == pytest.approx(high / 2 / math.tan(math.radians(float(fovy)) / 2))  # fmt: skip
        assert v.source["cameras"]["fovy"] == float(fovy)
        for x in v.views:
            assert set(np.unique(x.ids)) == set(range(7))
            assert not np.concatenate([x.ids[0], x.ids[-1], x.ids[:, 0], x.ids[:, -1]]).any()  # fmt: skip
    # And no nearer to a small thing than a depth camera reads.
    path = tmp_path / "small.xml"
    path.write_text(to_mjcf(validate(scene_of({"pea": ball(0.01, (0, 0, 0.01))}))))
    assert capture.main(["--scene", str(path), "--out", str(tmp_path / "small.npz"), "--size", "32x24"]) == 0  # fmt: skip
    small = views.load(tmp_path / "small.npz")
    assert small.source["cameras"]["distance"] == 0.4
    for x in small.views:
        assert np.linalg.norm(x.cam2world[:3, 3] - (0, 0, 0.01)) == pytest.approx(0.4)


def test_the_colours_are_the_geoms_own(six):
    v = six("a", "--views", "1", "--size", "64x48")
    grey = validate(scene_of(THINGS)).bodies[0]["geoms"][0]["rgba"][0]
    assert (v.views[0].rgb[v.views[0].ids == 1] == round(255 * grey)).all()
    assert v.views[0].rgb.shape == (48, 64, 3)


def test_noise_grows_with_the_square_of_the_depth_and_is_its_seeds(six):
    size = ("--size", "160x120", "--views", "2")
    clean = six("clean", *size)
    a = six("a", *size, "--noise", "0.003", "--noise-seed", "4")
    b = six("b", *size, "--noise", "0.003", "--noise-seed", "4")
    c = six("c", *size, "--noise", "0.003", "--noise-seed", "5")
    assert a.source["noise"] == {"sd_at_1m": 0.003, "seed": 4}
    assert a.sha256 == b.sha256 != c.sha256
    # Another seed draws other errors, and is not only said to.
    assert not np.array_equal(a.views[0].depth, c.views[0].depth)
    errors = []
    for x, y in zip(a.views, clean.views):
        read = y.depth > 0
        assert ((x.depth > 0) == read).all()
        error = (x.depth - y.depth)[read] / y.depth[read] ** 2
        assert error.std() == pytest.approx(0.003, rel=0.03) and abs(error.mean()) < 1e-4  # fmt: skip
        near = y.depth[read] < np.median(y.depth[read])
        assert error[near].std() == pytest.approx(error[~near].std(), rel=0.05)
        assert (x.ids == y.ids).all()
        errors.append(np.where(read, x.depth - y.depth, 0) / np.maximum(y.depth, 0.1) ** 2)  # fmt: skip
    # The two cameras do not draw the same ones.
    assert abs(np.corrcoef(errors[0].ravel(), errors[1].ravel())[0, 1]) < 0.05


def test_a_file_that_is_there_is_not_written_over_and_only_a_compiled_scene_is_read(six, mujoco, tmp_path, capsys):  # fmt: skip
    six("a", "--size", "32x24")
    before = (tmp_path / "a.npz").read_bytes()
    assert capture.main(["--scene", str(six.path), "--out", str(tmp_path / "a.npz")]) == 1  # fmt: skip
    assert (tmp_path / "a.npz").read_bytes() == before
    # A model of anybody's, though it has a free body to look at: a compiled scene is known to bring in no file.
    (tmp_path / "other.xml").write_text("<mujoco><worldbody><body name='a'><freejoint/><geom size='1'/></body></worldbody></mujoco>")  # fmt: skip
    capsys.readouterr()
    assert capture.main(["--scene", str(tmp_path / "other.xml"), "--out", str(tmp_path / "b.npz")]) == 1  # fmt: skip
    assert capsys.readouterr().err.startswith("scenes.capture: ")
    assert not (tmp_path / "b.npz").exists()
    assert capture.objects_of(mujoco.MjModel.from_xml_path(str(tmp_path / "other.xml")), None)  # fmt: skip


# ---------------------------------------------------------------------------
# An environment


MODEL = """
<mujoco>
  <asset>
    <mesh name="wedge" vertex="0 0 0  0.12 0 0  0 0.08 0  0 0 0.06"/>
    <material name="paint" rgba="0.2 0.6 0.4 1"/>
    <material name="glass" rgba="1 1 1 0"/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 .1"/>
    <camera name="front" pos="0.9 0 0.45" xyaxes="0 1 0 -0.4472135955 0 0.894427191" fovy="38"/>
    <camera name="lens" pos="0 0 1" sensorsize="0.01 0.01" focal="0.01 0.01" resolution="64 48"/>
    <body name="arm" pos="-0.4 0 0.1">
      <joint name="turn" type="hinge" axis="0 0 1"/>
      <geom type="capsule" fromto="0 0 0 0.1 0 0.2" size=".03"/>
      <body name="finger" pos="0.1 0 0.2">
        <joint name="bend" type="hinge" axis="0 1 0"/>
        <geom type="box" size=".02 .02 .05"/>
      </body>
    </body>
    <body name="cup" pos="0 0 0.05">
      <freejoint/>
      <geom type="box" size=".05 .04 .05" material="paint"/>
      <geom type="sphere" size=".2" group="3"/>
      <geom type="sphere" size=".15" material="glass"/>
      <body name="handle" pos="0 0.06 0"><geom type="box" size=".01 .02 .03" rgba="1 0 0 1"/></body>
    </body>
    <body name="crab" pos="0.3 0.35 0.05">
      <freejoint/>
      <geom type="sphere" size=".05"/>
      <body name="claw" pos="0.08 0 0"><joint type="hinge" axis="0 0 1"/><geom type="sphere" size=".03"/></body>
    </body>
    <body name="wedge" pos="0 0.3 0.001"><freejoint/><geom type="mesh" mesh="wedge"/></body>
    <body name="egg" pos="0 -0.3 0.03"><freejoint/><geom type="ellipsoid" size=".05 .03 .03"/></body>
    <body name="shelf" pos="0.3 -0.3 0.05"><geom type="box" size=".08 .05 .05"/></body>
    <body name="ghost" pos="0.5 0.5 0.05"><freejoint/><geom type="sphere" size=".05" group="4"/></body>
  </worldbody>
</mujoco>
"""


@pytest.fixture
def table(mujoco, tmp_path):
    """An environment that is not this package's: a robot, free things, a mesh, and geoms nobody sees."""
    gymnasium = pytest.importorskip("gymnasium")

    class Table(gymnasium.Env):
        made: list = []

        def __init__(self, turn: float = 0.0, notes: str | None = None):
            self.model = mujoco.MjModel.from_xml_string(MODEL)
            self.data = mujoco.MjData(self.model)
            self.turn, self.closed = turn, False
            Table.made.append(self)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            mujoco.mj_resetData(self.model, self.data)
            self.data.joint("turn").qpos = self.turn
            cup = self.model.body("cup").jntadr[0]
            self.data.qpos[self.model.jnt_qposadr[cup]] += self.np_random.uniform(0.01, 0.1)  # fmt: skip
            self.before = self.data.qpos.copy(), self.data.xpos.copy()
            return np.zeros(1), {}

        def close(self):
            self.closed = True

    class Plain(gymnasium.Env):
        def reset(self, *, seed=None, options=None):
            return np.zeros(1), {}

    for name, entry in (("PiTestTable-v0", Table), ("PiTestPlain-v0", Plain)):
        entry.observation_space = gymnasium.spaces.Box(-1, 1, (1,))
        entry.action_space = gymnasium.spaces.Box(-1, 1, (1,))
        gymnasium.register(name, entry_point=entry, disable_env_checker=True)

    def shoot(name: str, *line: str) -> views.Views:
        out = tmp_path / f"{name}.npz"
        assert capture.main(["--env", "PiTestTable-v0", "--out", str(out), "--size", "160x120", *line]) == 0  # fmt: skip
        return views.load(out)

    shoot.made = Table.made
    yield shoot
    for name in ("PiTestTable-v0", "PiTestPlain-v0"):
        del gymnasium.registry[name]


def test_the_objects_of_an_environment_are_its_free_bodies_without_joints_of_their_own(table, tmp_path):  # fmt: skip
    # The ghost is free too, and no ray sees it: it has to be left out by name.
    out = str(tmp_path / "no.npz")
    assert capture.main(["--env", "PiTestTable-v0", "--out", out]) == 1
    v = table("a", "--objects", "cup,wedge,egg", "--views", "2")
    assert v.objects == ("cup", "wedge", "egg") and v.fixed == (False, False, False)
    shown = {k for x in v.views for k in np.unique(x.ids).tolist()}
    assert shown == {0, 1, 2, 3}
    # What is in the cup's subtree is the cup's; what is hidden or clear is nobody's, and is not hit.
    cup = v.truth["objects"]["cup"]
    assert [g["type"] for g in cup["geoms"]] == ["box", "box"] and not cup["approximate"]  # fmt: skip
    red = np.concatenate([x.ids[(x.rgb == (255, 0, 0)).all(-1)] for x in v.views])
    assert len(red) and (red == 1).all()
    green = np.concatenate([x.ids[(x.rgb == (51, 153, 102)).all(-1)] for x in v.views])
    assert len(green) > 100 and (green == 1).all()


def test_an_environments_free_bodies_are_found_by_themselves(mujoco):
    model = mujoco.MjModel.from_xml_string(MODEL)
    shown = capture.objects_of(model, None)
    assert [o.name for o in shown] == ["cup", "wedge", "egg", "ghost"]
    assert [len(o.bodies) for o in shown] == [2, 1, 1, 1]
    (shelf, arm) = capture.objects_of(model, ["shelf", "arm"])
    assert shelf.fixed and not arm.fixed and len(arm.bodies) == 2
    with pytest.raises(ValueError, match="--objects: mug is not a body of the model: arm, finger, cup"):  # fmt: skip
        capture.objects_of(model, ["mug"])
    with pytest.raises(ValueError, match="--objects: world is not a body"):
        capture.objects_of(model, ["world"])
    bare = mujoco.MjModel.from_xml_string("<mujoco><worldbody><geom size='1'/></worldbody></mujoco>")  # fmt: skip
    with pytest.raises(ValueError, match="no body that is free .* name the objects"):
        capture.objects_of(bare, None)


def test_a_mesh_is_in_the_truth_as_its_box_and_says_so(table, mujoco):
    v = table("a", "--objects", "wedge,egg", "--views", "1")
    wedge, egg = (v.truth["objects"][n] for n in ("wedge", "egg"))
    assert wedge["approximate"] and egg["approximate"]
    (g,) = wedge["geoms"]
    # Every vertex of the mesh is in its box, and the box is as tight as the mesh's own frame allows.
    corners = np.array([[0, 0, 0], [0.12, 0, 0], [0, 0.08, 0], [0, 0, 0.06]]) + (0, 0.3, 0.001)  # fmt: skip
    local = (corners - g["pos"]) @ matrix(g["quat"])
    half = np.array(g["size"]) / 2
    assert (np.abs(local) <= half + 1e-6).all()
    assert np.abs(local).max(0) == pytest.approx(half, abs=1e-6)
    (g,) = egg["geoms"]
    assert g["type"] == "box" and g["size"] == pytest.approx([0.1, 0.06, 0.06])


def test_a_solid_no_spec_can_say_is_the_nearest_one_it_can_and_approximate(mujoco):
    model = mujoco.MjModel.from_xml_string("<mujoco><worldbody><body name='card'><freejoint/><geom type='box' size='.04 .03 .0002'/></body></worldbody></mujoco>")  # fmt: skip
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    truth = capture.truth_of(model, data, capture.objects_of(model, None))
    card = truth["objects"]["card"]
    assert card["approximate"] is True
    assert card["geoms"][0]["size"] == pytest.approx([0.08, 0.06, DIMENSION[0]])


def test_an_environment_is_captured_after_its_seeded_reset_and_left_as_it_was(table, tmp_path):  # fmt: skip
    notes = tmp_path / "notes.txt"
    notes.write_text("hello")
    line = ("--objects", "cup", "--views", "1")
    v = table("a", *line, "--seed", "3", "--kwargs", json.dumps({"turn": 0.5, "notes": str(notes)}))  # fmt: skip
    env = table.made[-1]
    assert env.closed
    assert np.array_equal(env.data.qpos, env.before[0]) and np.array_equal(env.data.xpos, env.before[1])  # fmt: skip
    assert v.source["env"] == {
        "id": "PiTestTable-v0",
        "imports": [],
        "kwargs": {"turn": 0.5},
        "assets": {"notes": hashlib.sha256(b"hello").hexdigest()},
        "seed": 3,
    }
    at = v.truth["objects"]["cup"]["geoms"][0]["pos"]
    assert table("b", *line, "--seed", "3").truth["objects"]["cup"]["geoms"][0]["pos"] == at  # fmt: skip
    assert table("c", *line, "--seed", "4").truth["objects"]["cup"]["geoms"][0]["pos"] != at  # fmt: skip


def test_a_camera_of_the_model_is_taken_where_it_is(table, mujoco):
    v = table("a", "--objects", "shelf", "--camera", "front")
    (x,) = v.views
    assert x.name == "front" and v.source["cameras"] == {"size": [160, 120]}
    assert x.cam2world[:3, 3] == pytest.approx([0.9, 0, 0.45])
    assert x.cam2world[:3, 2] == pytest.approx([-0.8944, 0, -0.4472], abs=1e-4)
    assert x.K[1, 1] == pytest.approx(60 / math.tan(math.radians(19)))
    solid = box((0.16, 0.1, 0.1), (0.3, -0.3, 0.05))
    depth, _ = traced([solid], x.cam2world, x.K, (160, 120))
    mine = x.ids == 1
    assert mine.sum() > 100 and np.abs(x.depth - depth)[mine].max() < 1e-4
    # A thing of the world itself is held where it is.
    assert v.fixed == (True,)


REFUSED = {
    "no camera of that name": (["--camera", "back"], "--camera: back is not a camera of the model: front, lens"),
    "a camera with a lens of its own": (["--camera", "lens"], "--camera: lens has a sensor size of its own"),
    "a ring and a camera": (["--camera", "front", "--views", "2"], "--views places a ring of cameras"),
    "a height and a camera": (["--camera", "front", "--elevation", "20"], "--elevation places a ring"),
    "no view": (["--views", "0"], r"--views must be in \[1, 16\], not 0"),
    "too many views": (["--views", "17"], r"--views must be in \[1, 16\]"),
    "a camera from straight above": (["--elevation", "90"], r"--elevation must be in \[-80, 89\]"),
    "a camera in the objects": (["--distance", "0"], r"--distance must be in \[0.05, 100\]"),
    "a fish's eye": (["--fovy", "170"], r"--fovy must be in \[5, 150\]"),
    "more noise than depth": (["--noise", "2"], r"--noise must be in \[0, 0.1\]"),
    "noise that is no number": (["--noise", "nan"], "--noise must be in"),
    "a seed below zero": (["--seed", "-1"], r"--seed must be in \[0, 9007199254740991\], not -1"),
    "a seed no reader keeps": (["--seed", "9007199254740992"], "--seed must be in"),
    "a noise seed no reader keeps": (["--noise-seed", "9007199254740992"], "--noise-seed must be in"),
    "a size in words": (["--size", "large"], "--size must be <width>x<height>"),
    "a size too large": (["--size", "4000x100"], "--size must be 8 to 2048 pixels a side"),
    "an object nobody has": (["--objects", "mug"], "--objects: mug is not a body"),
    "an object nobody sees": (["--objects", "ghost"], "ghost has no geom the rays see"),
    "an environment that takes no such word": (["--kwargs", '{"colour": 1}'], "does not take them"),
}  # fmt: skip


@pytest.mark.parametrize("case", REFUSED)
def test_what_a_capture_does_not_take_is_said_and_nothing_is_written(table, tmp_path, capsys, case):  # fmt: skip
    line, says = REFUSED[case]
    out = tmp_path / "v.npz"
    objects = [] if "--objects" in line else ["--objects", "cup"]
    assert capture.main(["--env", "PiTestTable-v0", "--out", str(out), *objects, *line]) == 1  # fmt: skip
    err = capsys.readouterr().err.splitlines()[-1]
    assert err.startswith("scenes.capture: ") and re.search(says, err), err
    assert not out.exists()


def test_words_of_an_environment_do_not_go_with_a_scene(six, tmp_path, capsys):
    for line in (["--kwargs", "{}"], ["--import", "json"]):
        assert capture.main(["--scene", str(six.path), "--out", str(tmp_path / "v.npz"), *line]) == 1  # fmt: skip
        assert "is an environment's: it needs --env" in capsys.readouterr().err


def test_an_environment_nobody_registered_is_refused_in_a_line(mujoco, tmp_path, capsys):  # fmt: skip
    pytest.importorskip("gymnasium")
    assert capture.main(["--env", "PiNobody-v0", "--out", str(tmp_path / "v.npz")]) == 1
    assert capsys.readouterr().err.startswith("scenes.capture: --env: ")


def test_an_environment_of_another_simulator_is_refused(table, tmp_path, capsys):
    assert capture.main(["--env", "PiTestPlain-v0", "--out", str(tmp_path / "v.npz")]) == 1  # fmt: skip
    assert "PiTestPlain-v0 is not MuJoCo's" in capsys.readouterr().err


def test_a_scene_is_captured_through_its_environment_too(six, tmp_path):
    """PiScene-v0 holds the same bodies; the scene's file is in the source by its digest."""
    pytest.importorskip("gymnasium")
    out = tmp_path / "env.npz"
    line = ["--env", "PiScene-v0", "--import", "pi_embodied_services.scenes.env", "--kwargs", json.dumps({"scene": str(six.path)})]  # fmt: skip
    assert capture.main([*line, "--out", str(out), "--size", "64x48", "--objects", ",".join(THINGS)]) == 0  # fmt: skip
    v = views.load(out)
    digest = hashlib.sha256(six.path.read_bytes()).hexdigest()
    assert v.source["env"]["assets"] == {"scene": digest} and v.source["env"]["kwargs"] == {}  # fmt: skip
    assert v.source["env"]["imports"] == ["pi_embodied_services.scenes.env"]
    direct = six("direct", "--size", "64x48")
    for name in THINGS:
        one, other = (x.truth["objects"][name]["geoms"][0]["pos"] for x in (v, direct))
        assert one == pytest.approx(other, abs=2e-3)


# ---------------------------------------------------------------------------
# There and back


@pytest.mark.parametrize("noise", ["0", "0.002"])
def test_a_scene_comes_back_as_it_was_and_stands(six, tmp_path, noise):
    v = six("v", "--noise", noise, "--size", "240x180")
    out = tmp_path / "back"
    assert reconstruct.main(["--views", str(tmp_path / "v.npz"), "--out", str(out)]) == 0  # fmt: skip
    a = json.loads((out / "reconstruction.json").read_text())
    assert a["views"]["source"]["scene"]["sha256"] == v.source["scene"]["sha256"]
    f = a["fidelity"]
    assert f["missed"] == [] == f["unmatched"] == a["left_out"] and a["overlaps"] == []
    for o in f["objects"]:
        assert o["type_right"] and o["centre_error"] < 1e-3 and o["iou"] > 0.95
        assert max(map(abs, o["size_errors"].values())) < 1.5e-3
        assert o.get("yaw_error_deg", 0) < 1
    assert all(o["verdict"] == "good" for o in a["objects"])
    assert a["check"]["agree"] > 0.95
    # The scene job takes the spec beside it, and what was seen standing stands.
    assert gen.main(["--spec", str(out / "spec.json"), "--out", str(out)]) == 0
    scene = json.loads((out / "scene.json").read_text())
    assert scene["passed"], scene["audit"]["reasons"]
    assert scene["spec"]["sha256"] == a["spec"]["sha256"]
    assert max(b["moved"] for b in scene["audit"]["bodies"].values()) < 2e-3


def test_what_is_held_in_the_scene_is_held_in_the_one_made_of_its_views(mujoco, tmp_path):  # fmt: skip
    things = {"wall": box((0.3, 0.04, 0.2), (0, 0.2, 0.1)), "ball": ball(0.04, (0, 0, 0.04))}  # fmt: skip
    (tmp_path / "scene.xml").write_text(to_mjcf(validate(scene_of(things, fixed=("wall",)))))  # fmt: skip
    line = ["--scene", str(tmp_path / "scene.xml"), "--objects", "wall,ball", "--size", "160x120"]  # fmt: skip
    assert capture.main([*line, "--out", str(tmp_path / "v.npz")]) == 0
    assert views.load(tmp_path / "v.npz").fixed == (True, False)
    assert reconstruct.main(["--views", str(tmp_path / "v.npz"), "--out", str(tmp_path / "out")]) == 0  # fmt: skip
    spec_ = json.loads((tmp_path / "out" / "spec.json").read_text())
    assert {b["name"]: b["fixed"] for b in spec_["bodies"]} == {"wall": True, "ball": False}  # fmt: skip
