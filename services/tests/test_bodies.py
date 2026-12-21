"""Parametric bodies (``evo/morphology``): validation, the compiler, the body job and ``PiSwimmer-v0``.

Validation and the compiler need no simulator and always run; what loads a body in MuJoCo is
skipped where MuJoCo is not installed.
"""

from __future__ import annotations

import copy
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from pi_embodied_services.rl import bodies, ppo
from pi_embodied_services.rl.bodies import (
    Body,
    BodyError,
    ParamsError,
    load,
    read_body,
    to_mjcf,
    validate,
)


def good(n: int = 3) -> dict:
    return {
        "version": 1,
        "family": "swimmer",
        "links": [{"length": 1.0, "radius": 0.1} for _ in range(n)],
        "joints": [{"range": 1.75, "gear": 150} for _ in range(n - 1)],
    }


def changed(edit, n: int = 3) -> dict:
    params = copy.deepcopy(good(n))
    edit(params)
    return params


def setter(path: str, value):
    """An edit that sets ``a.0.b`` to ``value``."""
    *head, last = path.split(".")

    def edit(params):
        at = params
        for key in head:
            at = at[int(key)] if isinstance(at, list) else at[key]
        if isinstance(at, list):
            at[int(last)] = value
        else:
            at[last] = value

    return edit


def remover(path: str):
    *head, last = path.split(".")

    def edit(params):
        at = params
        for key in head:
            at = at[int(key)] if isinstance(at, list) else at[key]
        del at[last]

    return edit


def test_parameters_are_validated_into_a_normal_form_of_floats():
    body = validate(good())
    assert isinstance(body, Body)
    assert body.params == {
        "version": 1,
        "family": "swimmer",
        "links": [{"length": 1.0, "radius": 0.1}] * 3,
        "joints": [{"range": 1.75, "gear": 150.0}] * 2,
    }
    assert all(type(j["gear"]) is float for j in body.joints)
    assert len(body.links) == 3 and len(body.joints) == 2
    # Every count of links the format names, and each bound itself, is taken.
    for n in (3, 4, 5, 6):
        assert len(validate(good(n)).links) == n
    for path, bounds in (
        ("links.0.length", bodies.LENGTH),
        ("links.2.radius", bodies.RADIUS),
        ("joints.0.range", bodies.RANGE),
        ("joints.1.gear", bodies.GEAR),
    ):
        for bound in bounds:
            validate(changed(setter(path, bound)))
    # The links may be exactly the total length in all.
    assert validate(changed(setter("links", [{"length": 2.0, "radius": 0.1}] * 3)))


REFUSED = [
    (lambda p: p.update(name="fast"), "the parameters has the unknown key 'name'; its keys are version, family, links, joints"),
    (remover("version"), "the parameters needs version"),
    (remover("family"), "the parameters needs family"),
    (remover("links"), "the parameters needs links"),
    (remover("joints"), "the parameters needs joints"),
    (setter("version", 2), "version must be 1: the one format this reader takes"),
    (setter("version", "1"), "version must be 1: the one format this reader takes"),
    (setter("version", True), "version must be 1: the one format this reader takes"),
    (setter("family", "walker"), "family must be 'swimmer': the one family of bodies there is"),
    (setter("family", ["swimmer"]), "family must be 'swimmer': the one family of bodies there is"),
    (setter("links", {}), "links must be a list of 3 to 6 links"),
    (setter("links", [{"length": 1.0, "radius": 0.1}] * 2), "links must be a list of 3 to 6 links"),
    (setter("links", [{"length": 0.5, "radius": 0.1}] * 7), "links must be a list of 3 to 6 links"),
    (setter("joints", [{"range": 1.0, "gear": 100}]), "joints must be a list of 2 joints: one between each two of the 3 links"),
    (setter("joints", [{"range": 1.0, "gear": 100}] * 3), "joints must be a list of 2 joints: one between each two of the 3 links"),
    (setter("joints", "two"), "joints must be a list of 2 joints: one between each two of the 3 links"),
    (setter("links.1", [1.0, 0.1]), "links[1] must be an object"),
    (setter("links.1", {"length": 1.0, "radius": 0.1, "mesh": "fin.stl"}), "links[1] has the unknown key 'mesh'; its keys are length, radius"),
    (remover("links.2.radius"), "links[2] needs radius"),
    (remover("joints.0.gear"), "joints[0] needs gear"),
    (setter("joints.1", {"range": 1.0, "gear": 100, "damping": 1}), "joints[1] has the unknown key 'damping'; its keys are range, gear"),
    (setter("links.0.length", "1.0"), "links[0].length must be a number"),
    (setter("links.0.length", True), "links[0].length must be a number"),
    (setter("links.0.length", None), "links[0].length must be a number"),
    (setter("links.0.length", float("nan")), "links[0].length must be a finite number"),
    (setter("links.0.radius", float("inf")), "links[0].radius must be a finite number"),
    (setter("joints.0.gear", 10**400), "joints[0].gear must be a finite number"),
    (setter("links.0.length", 0.19), "links[0].length must be in [0.2, 2], not 0.19"),
    (setter("links.0.length", 2.01), "links[0].length must be in [0.2, 2], not 2.01"),
    (setter("links.1.radius", 0.019), "links[1].radius must be in [0.02, 0.2], not 0.019"),
    (setter("links.1.radius", 0.21), "links[1].radius must be in [0.02, 0.2], not 0.21"),
    (setter("links.1.radius", -0.1), "links[1].radius must be in [0.02, 0.2], not -0.1"),
    (setter("joints.0.range", 0.1), "joints[0].range must be in [0.2, 2.5], not 0.1"),
    (setter("joints.0.range", 2.6), "joints[0].range must be in [0.2, 2.5], not 2.6"),
    (setter("joints.1.gear", 9), "joints[1].gear must be in [10, 300], not 9"),
    (setter("joints.1.gear", 301), "joints[1].gear must be in [10, 300], not 301"),
    (setter("links", [{"length": 2.0, "radius": 0.1}] * 3 + [{"length": 0.2, "radius": 0.1}]), "joints must be a list of 3 joints: one between each two of the 4 links"),
]  # fmt: skip


@pytest.mark.parametrize(("edit", "why"), REFUSED)
def test_parameters_are_refused_for_each_thing_wrong_with_them(edit, why):
    with pytest.raises(ParamsError) as e:
        validate(changed(edit))
    assert str(e.value) == why


def test_links_longer_in_all_than_the_bound_and_values_that_are_no_parameters_are_refused():
    long = good(4)
    long["links"] = [{"length": 2.0, "radius": 0.1}] * 3 + [{"length": 0.2, "radius": 0.1}]  # fmt: skip
    with pytest.raises(ParamsError) as e:
        validate(long)
    assert str(e.value) == "the links are 6.2 m long in all; at most 6 m is taken"
    for value in (None, [], "swimmer", 3):
        with pytest.raises(ParamsError, match="^the parameters must be an object$"):
            validate(value)


def test_a_files_text_is_read_strictly():
    text = json.dumps(good())
    assert load(text).params == validate(good()).params == load(text.encode()).params
    for bad, why in (
        ("not json", "the parameters are not JSON"),
        (b"\xff{}", "the parameters are not JSON"),
        ("[" * 100_000, "the parameters are 100000 bytes; at most 16384 are taken"),
        (text.replace("1.75", "NaN", 1), "the parameters hold NaN, which is not JSON"),
        (text.replace("150", "Infinity", 1), "the parameters hold Infinity, which is not JSON"),
        (text[:-1] + ', "links": []}', "the key 'links' is there twice"),
        (text.replace('"radius": 0.1}', '"radius": 0.1, "radius": 0.2}', 1), "the key 'radius' is there twice"),
        (text + " " * bodies.PARAMS_BYTES, f"the parameters are {len(text) + bodies.PARAMS_BYTES} bytes; at most 16384 are taken"),
    ):  # fmt: skip
        with pytest.raises(ParamsError) as e:
            load(bad)
        assert str(e.value) == why, bad[:40]
    # Exactly at the limit is taken.
    assert load(text + " " * (bodies.PARAMS_BYTES - len(text)))


# ---------------------------------------------------------------------------
# The compiler


def test_the_compiler_writes_the_whole_model_from_the_numbers():
    params = changed(setter("links.1", {"length": 0.5, "radius": 0.05}))
    params["joints"][1] = {"range": 0.75, "gear": 40}
    xml = to_mjcf(validate(params))
    root = ET.fromstring(xml)
    assert [el.tag for el in root] == ["compiler", "option", "custom", "worldbody", "actuator"]  # fmt: skip
    # Swimmer's medium, and nothing a file or a plugin could come in through.
    option = root.find("option")
    assert (option.get("density"), option.get("viscosity"), option.get("timestep")) == ("4000.0", "0.1", "0.01")  # fmt: skip
    assert {el.tag for el in root.iter()} == {
        "mujoco", "compiler", "option", "flag", "custom", "numeric", "worldbody", "body", "joint", "geom", "actuator", "motor",
    }  # fmt: skip
    # A chain: each link is the one child body of the link before it, at that link's tail.
    chain, at = [], root.find("worldbody")
    while at.find("body") is not None:
        assert len(at.findall("body")) == 1
        at = at.find("body")
        chain.append(at)
    assert [b.get("name") for b in chain] == ["link0", "link1", "link2"]
    assert [b.get("pos") for b in chain] == ["0.0 0.0 0.0", "-1.0 0.0 0.0", "-0.5 0.0 0.0"]  # fmt: skip
    geoms = [b.find("geom") for b in chain]
    assert [g.get("fromto") for g in geoms] == ["0.0 0.0 0.0 -1.0 0.0 0.0", "0.0 0.0 0.0 -0.5 0.0 0.0", "0.0 0.0 0.0 -1.0 0.0 0.0"]  # fmt: skip
    assert [g.get("size") for g in geoms] == ["0.1", "0.05", "0.1"]
    # The head carries the planar joints, every other link its one hinge with the joint's range.
    assert [j.get("name") for j in chain[0].findall("joint")] == ["root_x", "root_y", "root_yaw"]  # fmt: skip
    hinges = [b.findall("joint") for b in chain[1:]]
    assert [[(j.get("name"), j.get("range")) for j in js] for js in hinges] == [
        [("joint1", "-1.75 1.75")],
        [("joint2", "-0.75 0.75")],
    ]
    motors = root.find("actuator").findall("motor")
    assert [(m.get("joint"), m.get("gear"), m.get("ctrlrange")) for m in motors] == [
        ("joint1", "150.0", "-1.0 1.0"),
        ("joint2", "40.0", "-1.0 1.0"),
    ]
    with pytest.raises(TypeError):
        to_mjcf(good())


def test_the_compiler_writes_the_same_bytes_for_the_same_parameters():
    once, again = to_mjcf(validate(good(5))), to_mjcf(load(json.dumps(good(5))))
    assert once == again and once.endswith("</mujoco>\n")
    # Other key order and whole numbers for floats are the same body; another number is another.
    shuffled = {k: good(5)[k] for k in ("joints", "links", "family", "version")}
    shuffled["links"] = [{"radius": 0.1, "length": 1} for _ in range(5)]
    assert to_mjcf(validate(shuffled)) == once
    assert to_mjcf(validate(changed(setter("joints.0.gear", 151), 5))) != once
    assert bodies.COMPILER == 1


def test_a_compiled_body_is_read_back_and_anything_else_is_refused():
    params = changed(setter("links.2", {"length": 0.3, "radius": 0.03}), 4)
    xml = to_mjcf(validate(params))
    assert read_body(xml).params == validate(params).params == read_body(xml.encode()).params  # fmt: skip
    plain = "the body is not the compiler's: its parameters compile to other bytes"
    shape = "the body is not made of what the compiler writes"
    edits = [
        # What an edit by hand could bring in: a file, a mesh, a plugin, a sensor, another option.
        (xml.replace("\t<worldbody>", '\t<include file="/etc/passwd"/>\n\t<worldbody>'), plain),
        (xml.replace("\t<worldbody>", '\t<asset><mesh file="fin.stl"/></asset>\n\t<worldbody>'), plain),
        (xml.replace("\t<custom>", '\t<extension><plugin plugin="x"/></extension>\n\t<custom>'), plain),
        (xml.replace('viscosity="0.1"', 'viscosity="0.0"'), plain),
        (xml.replace('<flag contact="disable"/>', '<flag contact="enable"/>'), plain),
        (xml.replace('name="link1" type="capsule"', 'name="link1" type="capsule" mass="9"'), plain),
        (xml.replace('ctrlrange="-1.0 1.0"', 'ctrlrange="-9.0 9.0"', 1), plain),
        # The same model written otherwise is not the compiler's bytes.
        (xml.replace('size="0.03"', 'size="0.030"'), plain),
        (xml.replace("\t", "  "), plain),
        (xml + "\n", plain),
        (xml.rstrip("\n"), plain),
        # A number out of its bounds, a missing element, and text that is no XML at all.
        (xml.replace('gear="150.0"', 'gear="900.0"', 1), shape),
        (xml.replace('size="0.03"', 'size="nan"'), shape),
        (xml.replace("\t<actuator>", "\t<actuator>\n\t\t<motor/>"), "the body's motors are not one per joint"),
        (xml.replace("<actuator>", "<act>").replace("</actuator>", "</act>"), shape),
        ('<mujoco model="pi_swimmer"/>', shape),
        ("<mujoco", "the body is not well-formed XML"),
        (b"\xff", "the body is not well-formed XML"),
        ("", "the body is not well-formed XML"),
        ("<!-- a note -->" + xml, "the body holds a declaration, a doctype or a comment"),
        ('<?xml version="1.0"?>\n' + xml, "the body holds a declaration, a doctype or a comment"),
        ('<!DOCTYPE m [<!ENTITY e SYSTEM "file:///etc/passwd">]>' + xml, "the body holds a declaration, a doctype or a comment"),
        (xml + " " * bodies.BODY_BYTES, f"the body is {len(xml) + bodies.BODY_BYTES} bytes; at most 65536 are read"),
    ]  # fmt: skip
    for text, why in edits:
        assert text != xml
        with pytest.raises(BodyError) as e:
            read_body(text)
        assert str(e.value) == why, str(text)[:80]


# ---------------------------------------------------------------------------
# In MuJoCo


@pytest.fixture
def mujoco():
    return pytest.importorskip("mujoco")


@pytest.mark.parametrize("n", [3, 4, 5, 6])
def test_the_compiled_body_loads_in_mujoco_with_its_links_and_motors(mujoco, n):
    body = validate(good(n))
    model = mujoco.MjModel.from_xml_string(to_mjcf(body))
    assert (model.nbody, model.nu, model.nq, model.nv) == (n + 1, n - 1, n + 2, n + 2)
    assert [model.body(i + 1).name for i in range(n)] == [f"link{i}" for i in range(n)]
    assert model.opt.density == 4000 and model.opt.viscosity == 0.1
    assert bodies.loaded(to_mjcf(body), body) == {
        "mujoco": mujoco.__version__,
        "bodies": n,
        "motors": n - 1,
        "mass": pytest.approx(float(model.body_subtreemass[1])),
    }
    # A model that is not the chain the parameters describe is a fault, not a body.
    with pytest.raises(
        ValueError, match="loads as 3 links with 2 motors, not 4 with 3"
    ):
        bodies.loaded(to_mjcf(validate(good(3))), validate(good(4)))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_job(tmp_path: Path, params, name: str = "out"):
    source = tmp_path / f"{name}.json"
    source.write_text(params if isinstance(params, str) else json.dumps(params))
    out = tmp_path / name
    return out, bodies.main(["--params", str(source), "--out", str(out)])


def test_the_body_job_writes_the_body_and_its_account(mujoco, tmp_path, capsys, monkeypatch):  # fmt: skip
    monkeypatch.chdir(tmp_path)
    out, status = run_job(tmp_path, good(4))
    assert status == 0
    assert capsys.readouterr().out == f"{out / 'body.json'}\n"
    assert sorted(p.name for p in out.iterdir()) == ["body.json", "body.xml", "params.json"]  # fmt: skip
    account = json.loads((out / "body.json").read_text())
    assert list(account) == ["format", "family", "links", "params", "source", "xml", "compiler", "mujoco", "loaded", "audit"]  # fmt: skip
    assert (account["format"], account["family"], account["links"], account["compiler"]) == (1, "swimmer", 4, 1)  # fmt: skip
    assert account["params"] == validate(good(4)).params
    # The parameters are kept byte for byte, and both digests are of the files beside the account.
    assert (out / "params.json").read_bytes() == (tmp_path / "out.json").read_bytes()
    assert account["source"] == {"file": "params.json", "sha256": sha(out / "params.json")}  # fmt: skip
    assert account["xml"] == {"file": "body.xml", "sha256": sha(out / "body.xml")}
    assert (out / "body.xml").read_text() == to_mjcf(validate(good(4)))
    assert account["mujoco"] == mujoco.__version__
    assert account["loaded"]["bodies"] == 4 and account["loaded"]["motors"] == 3
    assert account["loaded"]["mass"] > 0
    # The audit that passed: what was simulated, the bound it was held to and the fastest it got.
    audit = account["audit"]
    assert list(audit) == ["strokes", "seconds", "max_speed", "peak_speed"]
    assert audit["strokes"] == ["no", "full", "alternating", "random"]
    assert (audit["seconds"], audit["max_speed"]) == (8.0, 1000.0) == (bodies.AUDIT_STEPS * bodies.TIMESTEP, bodies.MAX_SPEED)  # fmt: skip
    assert 1.0 < audit["peak_speed"] < 100.0
    assert audit == bodies.audit((out / "body.xml").read_text())
    # A job never overwrites another's.
    assert bodies.main(["--params", str(tmp_path / "out.json"), "--out", str(out)]) == 1
    assert capsys.readouterr().err.endswith("already exists: a body job never overwrites another's\n")  # fmt: skip


def unstable_params() -> dict:
    """A body inside every bound that MuJoCo cannot integrate: the thinnest, shortest links with the
    strongest motors. Under full commands its velocities pass 1e4 within a few steps."""
    return {
        "version": 1,
        "family": "swimmer",
        "links": [{"length": 0.2, "radius": 0.02} for _ in range(6)],
        "joints": [{"range": 2.5, "gear": 300} for _ in range(5)],
    }


def test_the_body_job_refuses_a_body_inside_the_bounds_that_is_unstable_in_simulation(
    mujoco, tmp_path, capsys, monkeypatch
):
    # MuJoCo logs an unstable simulation into the working directory: this test's own.
    monkeypatch.chdir(tmp_path)
    body = validate(unstable_params())
    with pytest.raises(ParamsError, match=r"^the body is unstable in simulation: under full commands a coordinate was not finite or moved faster than 1000 m/s or rad/s after 0\.\d\d s "):  # fmt: skip
        bodies.audit(to_mjcf(body))
    out, status = run_job(tmp_path, unstable_params(), "thin")
    assert status == bodies.EXIT_REFUSED and not out.exists()
    err = capsys.readouterr().err
    assert err.startswith("rl.bodies: the body is unstable in simulation: under full commands ") and err.count("\n") == 1  # fmt: skip
    # The same links with the weakest motors pass, and so does Swimmer's own body with the strongest.
    weak = unstable_params()
    for joint in weak["joints"]:
        joint["gear"] = 10
    strong = changed(lambda p: [j.update(gear=300) for j in p["joints"]])
    for name, params in (("weak", weak), ("strong", strong)):
        out, status = run_job(tmp_path, params, name)
        assert status == 0, capsys.readouterr().err
        assert json.loads((out / "body.json").read_text())["audit"]["peak_speed"] < bodies.MAX_SPEED  # fmt: skip


def test_a_state_is_unstable_past_the_speed_bound_when_not_finite_or_after_a_warning(mujoco):  # fmt: skip
    model = mujoco.MjModel.from_xml_string(to_mjcf(validate(good())))
    data = mujoco.MjData(model)
    assert bodies.MAX_SPEED == 1000.0 and not bodies.unstable(data)
    for index in (0, 2, 4):
        for speed, verdict in ((1000.0, False), (-1000.0, False), (1000.5, True), (-1e4, True), (np.nan, True), (np.inf, True)):  # fmt: skip
            data.qvel[:] = 0
            data.qvel[index] = speed
            assert bodies.unstable(data) is verdict, (index, speed)
    data.qvel[:] = 0
    for bad in (np.nan, -np.inf):
        data.qpos[1] = bad
        assert bodies.unstable(data) is True
    data.qpos[:] = 0
    assert not bodies.unstable(data)
    # A warning MuJoCo counted stays, though the state it reset to looks sound.
    for warning in ("BADQPOS", "BADQVEL", "BADQACC"):
        fresh = mujoco.MjData(model)
        fresh.warning[getattr(mujoco.mjtWarning, f"mjWARN_{warning}")].number = 1
        assert bodies.unstable(fresh) is True, warning
    other = mujoco.MjData(model)
    other.warning[mujoco.mjtWarning.mjWARN_CONTACTFULL].number = 1
    assert not bodies.unstable(other)


def test_the_body_job_writes_nothing_for_refused_parameters(mujoco, tmp_path, capsys):
    out, status = run_job(tmp_path, changed(setter("joints.0.gear", 301)), "a")
    assert status == bodies.EXIT_REFUSED == 4 and not out.exists()
    assert capsys.readouterr().err == "rl.bodies: joints[0].gear must be in [10, 300], not 301\n"  # fmt: skip
    out, status = run_job(tmp_path, '<mujoco><include file="x"/></mujoco>', "b")
    assert status == 4 and not out.exists()
    assert capsys.readouterr().err == "rl.bodies: the parameters are not JSON\n"
    out, status = run_job(tmp_path, json.dumps(good()) + " " * bodies.PARAMS_BYTES, "c")
    assert status == 4 and "at most 16384 are taken" in capsys.readouterr().err
    # Anything else is a failed job, not refused parameters.
    assert bodies.main(["--params", str(tmp_path / "none.json"), "--out", str(tmp_path / "d")]) == 1  # fmt: skip
    assert capsys.readouterr().err.startswith("rl.bodies: ")


# ---------------------------------------------------------------------------
# PiSwimmer-v0


@pytest.fixture
def swimmer(mujoco, tmp_path):
    """A compiled body file and ``gymnasium.make`` on it."""
    gymnasium = pytest.importorskip("gymnasium")
    from pi_embodied_services.rl import swimmer as module  # noqa: F401 (registers PiSwimmer-v0)

    path = tmp_path / "body.xml"
    path.write_text(to_mjcf(validate(good())))

    def make(**kwargs):
        return gymnasium.make("PiSwimmer-v0", **{"body": str(path), **kwargs})

    make.path = path
    return make


def gait(k: int, n: int = 2) -> np.ndarray:
    """A travelling wave down the joints: an open-loop stroke that moves a chain."""
    return np.array([np.sin(0.25 * k + 2.0 * j) for j in range(n)], dtype=np.float32)


def episode(env, seed: int, stroke=gait):
    obs, info = env.reset(seed=seed)
    seen, rewards, k, over = [obs], [], 0, False
    while not over:
        obs, reward, terminated, truncated, info = env.step(stroke(k))
        seen.append(obs)
        rewards.append(reward)
        k += 1
        over = terminated or truncated
    return np.array(seen), rewards, terminated, truncated, info


def test_piswimmer_is_swimmers_task_on_the_body_and_a_function_of_its_seed(swimmer):
    from pi_embodied_services.rl.swimmer import CTRL_COST, MAX_STEPS

    env = swimmer()
    assert env.observation_space.shape == (8,) and env.action_space.shape == (2,)
    assert (env.action_space.low.tolist(), env.action_space.high.tolist()) == ([-1, -1], [1, 1])  # fmt: skip
    obs, info = env.reset(seed=3)
    assert obs.shape == (8,) and obs.dtype == np.float32
    assert info["x_displacement"] == 0.0 and set(info) == {"x_position", "x_displacement"}  # fmt: skip
    start = info["x_position"]
    # One step: the reward is the centre of mass's speed along +x less the cost of the commands.
    command = np.array([1.0, -0.5], dtype=np.float32)
    obs, reward, terminated, truncated, info = env.step(command)
    assert not terminated and not truncated
    assert set(info) == {"is_success", "x_position", "x_velocity", "x_displacement"}
    assert info["x_displacement"] == pytest.approx(info["x_position"] - start)
    assert info["x_velocity"] == pytest.approx(info["x_displacement"] / 0.04)
    assert reward == pytest.approx(info["x_velocity"] - CTRL_COST * 1.25)
    # A command past the bounds is the bound: the same step, the same cost.
    other = swimmer()
    other.reset(seed=3)
    past = other.step(np.array([7.0, -0.5], dtype=np.float32))
    assert np.array_equal(past[0], obs) and past[1] == reward
    # An episode is always MAX_STEPS long, and the same seed and commands are the same episode.
    a, b = episode(swimmer(), 5), episode(swimmer(), 5)
    assert len(a[1]) == MAX_STEPS == 200 and a[3] and not a[2]
    assert np.array_equal(a[0], b[0]) and a[1] == b[1] and a[4] == b[4]
    c = episode(swimmer(), 6)
    assert not np.array_equal(a[0][0], c[0][0])
    # The bodies differ in their observations' length with their links.
    path = swimmer.path.with_name("five.xml")
    path.write_text(to_mjcf(validate(good(5))))
    five = swimmer(body=str(path))
    assert five.observation_space.shape == (12,) and five.action_space.shape == (4,)


def test_piswimmer_measures_displacement_and_calls_success_at_min_dx(swimmer):
    env = swimmer()
    seen, rewards, _, _, info = episode(env, 0)
    moved = info["x_displacement"]
    # The stroke moves the body, and the rewards add up to what it moved, less the commands' cost.
    assert abs(moved) > 0.05
    cost = sum(1e-4 * float(np.sum(gait(k) ** 2)) for k in range(200))
    assert sum(rewards) == pytest.approx(moved / 0.04 - cost, abs=1e-6)
    assert info["is_success"] is (moved >= 0.5)
    # The same episode judged at other thresholds: success is the displacement reaching min_dx.
    for min_dx, verdict in ((moved - 1e-6, True), (moved + 1e-6, False), (-100, True), (100, False)):  # fmt: skip
        last = episode(swimmer(min_dx=min_dx), 0)[4]
        assert last["x_displacement"] == moved and last["is_success"] is verdict, min_dx
    # The stroke mirrored in time swims the other way: displacement is signed.
    back = episode(swimmer(), 0, lambda k: gait(-k))[4]["x_displacement"]
    assert back * moved < 0
    # A reset starts the body at rest, in a jittered pose: with no command it goes nowhere, so the
    # displacement is the policy's doing and none of it is a speed the reset gave.
    env = swimmer()
    obs, _ = env.reset(seed=1)
    assert np.any(obs[:3] != 0) and np.all(obs[3:] == 0)
    still = episode(swimmer(), 1, lambda k: np.zeros(2, np.float32))[4]
    assert abs(still["x_displacement"]) < 1e-9 and still["is_success"] is False


def test_piswimmer_measures_progress_at_the_centre_of_mass_not_at_the_head(swimmer):
    # A body that is heavy at the tail: its centre of mass is far from the head's joint.
    path = swimmer.path.with_name("tail.xml")
    params = changed(lambda p: p["links"][2].update(radius=0.2, length=1.5))
    params["links"][0]["radius"] = 0.05
    path.write_text(to_mjcf(validate(params)))
    env = swimmer(body=str(path))
    model, data = env.unwrapped.model, env.unwrapped.data

    def centre() -> float:
        # Independently of the environment: the links' masses and the positions of their own centres.
        mass = model.body_mass[1:]
        return float(np.sum(mass * data.xipos[1:, 0]) / np.sum(mass))

    _, info = env.reset(seed=2)
    start, head = centre(), float(data.qpos[0])
    assert info["x_position"] == pytest.approx(start, abs=1e-12)
    assert abs(start - head) > 1.0
    for k in range(60):
        before = centre()
        _, reward, _, _, info = env.step(gait(k))
        assert info["x_position"] == pytest.approx(centre(), abs=1e-12)
        assert info["x_displacement"] == pytest.approx(centre() - start, abs=1e-12)
        assert info["x_velocity"] == pytest.approx((centre() - before) / 0.04, abs=1e-9)
    # The head went somewhere else than the body did: measured there, the score would be another.
    assert abs((float(data.qpos[0]) - head) - info["x_displacement"]) > 0.01


@pytest.mark.parametrize("n", [3, 5])
def test_piswimmer_observes_the_heading_and_joint_angles_then_every_velocity(swimmer, mujoco, n):  # fmt: skip
    path = swimmer.path.with_name("observed.xml")
    path.write_text(to_mjcf(validate(good(n))))
    env = swimmer(body=str(path))
    model, data = env.unwrapped.model, env.unwrapped.data
    names = [model.joint(i).name for i in range(model.njnt)]
    assert names == ["root_x", "root_y", "root_yaw", *[f"joint{i}" for i in range(1, n)]]  # fmt: skip

    def expected() -> np.ndarray:
        # The heading, the n - 1 joint angles, then the n + 2 velocities in the joints' order.
        return np.array([data.qpos[2], *data.qpos[3:], *data.qvel], dtype=np.float32)

    obs, _ = env.reset(seed=4)
    assert obs.dtype == np.float32 and obs.shape == (2 * n + 2,)
    assert np.array_equal(obs, expected())
    for k in range(25):
        obs, *_ = env.step(gait(k, n - 1))
        assert np.array_equal(obs, expected()), k
    # By then every entry is its own number, so no two of them could have been swapped unnoticed.
    assert len(set(obs.tolist())) == 2 * n + 2 and np.all(obs != 0)
    assert obs[0] == np.float32(data.qpos[2]) and obs[n] == np.float32(data.qvel[0])
    assert obs[n + 2] == np.float32(data.qvel[2]) and obs[-1] == np.float32(data.qvel[-1])  # fmt: skip
    # The head's place in the plane is in no entry: the same pose elsewhere is the same observation.
    data.qpos[0] += 3.0
    data.qpos[1] -= 2.0
    mujoco.mj_forward(model, data)
    assert np.array_equal(env.unwrapped._obs(), obs)


def test_piswimmer_refuses_kwargs_that_are_no_body_or_no_distance(swimmer, tmp_path):
    for bad in (True, "0.5", None, float("nan"), float("inf"), 101, -101):
        with pytest.raises(ValueError, match="min_dx must be a distance"):
            swimmer(min_dx=bad)
    with pytest.raises(ValueError, match="is not a file of at most 65536 bytes"):
        swimmer(body=str(tmp_path / "none.xml"))
    with pytest.raises(ValueError, match="is not a file of at most 65536 bytes"):
        swimmer(body=str(tmp_path))
    # Only what the compiler wrote is loaded: an edited file is refused before MuJoCo sees it.
    edited = tmp_path / "edited.xml"
    edited.write_text(
        swimmer.path.read_text().replace(
            "\t<worldbody>", '\t<include file="x.xml"/>\n\t<worldbody>'
        )  # fmt: skip
    )
    with pytest.raises(ValueError, match="is not a compiled body: the body is not the compiler's"):  # fmt: skip
        swimmer(body=str(edited))
    stronger = tmp_path / "stronger.xml"
    stronger.write_text(swimmer.path.read_text().replace('gear="150.0"', 'gear="1e9"'))
    with pytest.raises(ValueError, match="is not a compiled body"):
        swimmer(body=str(stronger))
    # A kwarg the environment does not have is the constructor's to refuse.
    with pytest.raises(TypeError):
        swimmer(scene="x")


def test_piswimmer_ends_an_episode_whose_state_is_no_longer_finite(swimmer, mujoco, monkeypatch, tmp_path):  # fmt: skip
    # MuJoCo writes its warning of an unstable simulation into a log in the working directory.
    monkeypatch.chdir(tmp_path)
    env = swimmer(min_dx=-100)
    env.reset(seed=0)
    step = mujoco.mj_step

    def diverge(model, data):
        step(model, data)
        data.qvel[0] = np.inf

    monkeypatch.setattr(mujoco, "mj_step", diverge)
    obs, reward, terminated, truncated, info = env.step(np.zeros(2, np.float32))
    assert terminated and not truncated and reward == 0.0
    # Never a success, whatever min_dx is, and no progress to rank by.
    assert info["is_success"] is False and info["x_displacement"] == 0.0
    assert np.all(obs == 0) and obs.shape == (8,)
    assert info["unstable"] is True


def test_piswimmer_ends_an_episode_at_the_step_a_speed_passes_the_bound(swimmer, mujoco, monkeypatch, tmp_path):  # fmt: skip
    monkeypatch.chdir(tmp_path)
    # A speed of a blow-up that MuJoCo itself does not yet call one (its own test is 1e10), there
    # after the second of the four simulation steps and put back before the third integrates it.
    for index, speed, ends in ((0, 5e4, True), (4, -5e4, True), (0, 999.0, False), (3, 1001.0, True)):  # fmt: skip
        env = swimmer(min_dx=-100)
        env.reset(seed=0)
        step, calls, was = mujoco.mj_step, [], []

        def spike(model, data, index=index, speed=speed, step=step, calls=calls, was=was):  # fmt: skip
            if len(calls) == 2:
                data.qvel[index] = was[0]
            step(model, data)
            calls.append(1)
            if len(calls) == 2:
                was.append(float(data.qvel[index]))
                data.qvel[index] = speed

        monkeypatch.setattr(mujoco, "mj_step", spike)
        obs, reward, terminated, truncated, info = env.step(np.zeros(2, np.float32))
        monkeypatch.setattr(mujoco, "mj_step", step)
        assert terminated is ends and not truncated, (index, speed)
        assert info.get("unstable", False) is ends
        if ends:
            # It ended at that simulation step, with nothing of the state in what it returned.
            assert len(calls) == 2 and reward == 0.0 and np.all(obs == 0)
            assert info == {"is_success": False, "x_position": info["x_position"], "x_velocity": 0.0, "x_displacement": 0.0, "unstable": True}  # fmt: skip
        else:
            assert len(calls) == 4 and "unstable" not in info


def test_piswimmer_returns_no_number_that_is_none_even_where_the_state_passed_for_sound(
    swimmer, mujoco, monkeypatch, tmp_path
):
    from pi_embodied_services.rl import swimmer as module

    monkeypatch.chdir(tmp_path)
    # The test of the state is taken away, and a velocity that is no number is put into a state it
    # would have refused: what the step returns is still held to being finite.
    monkeypatch.setattr(module, "unstable", lambda data: False)
    for index, bad in ((3, np.nan), (0, np.inf), (4, -np.inf)):
        env = swimmer(min_dx=-100)
        env.reset(seed=0)
        step = mujoco.mj_step

        def poison(model, data, index=index, bad=bad, step=step):
            step(model, data)
            data.qvel[index] = bad

        monkeypatch.setattr(mujoco, "mj_step", poison)
        obs, reward, terminated, truncated, info = env.step(np.zeros(2, np.float32))
        monkeypatch.setattr(mujoco, "mj_step", step)
        assert terminated and not truncated and reward == 0.0 and np.all(obs == 0)
        assert info["unstable"] is True and info["is_success"] is False


#: No body swims this fast, in m/s: a reward past it is the speed of a blow-up, not of a stroke.
SANE_REWARD = 100.0


def test_piswimmer_on_a_real_unstable_body_never_returns_a_number_that_is_none_or_the_speed_of_a_blow_up(
    swimmer, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "thin.xml"
    path.write_text(to_mjcf(validate(unstable_params())))
    ended = 0
    # Sixty episodes: in most the blow-up is over within one step, and in about one in five a speed
    # stays between the bound and MuJoCo's own 1e10 for a step or more, which is what was once paid.
    for seed in range(60):
        env = swimmer(body=str(path), min_dx=-100)
        rng = np.random.default_rng(seed)
        obs, _ = env.reset(seed=seed)
        over, steps = False, 0
        while not over:
            # Full commands, then commands as a fresh Gaussian policy's are: drawn anew every step.
            command = np.ones(5) if seed == 0 else np.clip(rng.standard_normal(5), -1, 1)  # fmt: skip
            obs, reward, terminated, truncated, info = env.step(command.astype(np.float32))  # fmt: skip
            steps += 1
            over = terminated or truncated
            assert np.all(np.isfinite(obs)) and np.isfinite(reward), (seed, steps)
            assert abs(reward) < SANE_REWARD and np.all(np.abs(obs) <= bodies.MAX_SPEED), (seed, steps, reward)  # fmt: skip
            assert all(np.isfinite(v) for v in info.values())
        if terminated:
            ended += 1
            # The episode that went unstable is a failure whatever min_dx is, with no progress.
            assert steps < 200 and info["unstable"] is True and reward == 0.0
            assert info["is_success"] is False and info["x_displacement"] == 0.0
        else:
            assert steps == 200 and "unstable" not in info
    # The body is the unstable one: under these commands its episodes do not last.
    assert ended >= 30


# ---------------------------------------------------------------------------
# The evaluation's displacement, and the training job on a body


class Moves:
    """An environment of two steps whose last ``info`` reports what ``moved`` says, per episode."""

    def __init__(self, moved):
        import gymnasium

        self.observation_space = gymnasium.spaces.Box(-1, 1, (1,), np.float32)
        self.action_space = gymnasium.spaces.Discrete(2)
        self.moved, self.episode, self.t = moved, -1, 0

    def reset(self, seed=None):
        self.episode, self.t = self.episode + 1, 0
        return np.zeros(1, np.float32), {}

    def step(self, action):
        self.t += 1
        info = {"is_success": True, **self.moved[self.episode]}
        return np.zeros(1, np.float32), 1.0, False, self.t == 2, info


def test_an_evaluation_carries_displacement_only_when_every_episode_reported_one():
    pytest.importorskip("gymnasium")
    env = Moves([{}] * 4)
    policy, _ = ppo.train(env, ppo.Config(steps=8, rollout=4, epochs=1, minibatch=4, hidden=2), 0)  # fmt: skip
    plain = ["episodes", "mean_task_return", "min_task_return", "mean_length", "success_rate", "task_returns", "lengths", "successes"]  # fmt: skip
    # An environment that reports none has the evaluation it always had.
    assert list(ppo.evaluate(Moves([{}] * 3), policy, 3, 0)) == plain
    moved = [{"x_displacement": v} for v in (0.5, -0.25, 2)]
    e = ppo.evaluate(Moves(moved), policy, 3, 0)
    assert list(e) == [*plain, "x_displacements", "mean_x_displacement", "unstable_episodes"]  # fmt: skip
    assert e["unstable_episodes"] == 0
    # An episode that ended unstable is counted: its 0.0 is no measurement.
    blown = [moved[0], {"x_displacement": 0.0, "unstable": True}, moved[2]]
    assert ppo.evaluate(Moves(blown), policy, 3, 0)["unstable_episodes"] == 1
    assert e["x_displacements"] == [0.5, -0.25, 2.0] and e["mean_x_displacement"] == 0.75  # fmt: skip
    # One episode without a number, or with one that is none, and the mean would be of fewer: left out.
    for hole in ({}, {"x_displacement": float("nan")}, {"x_displacement": True}, {"x_displacement": "1"}):  # fmt: skip
        assert list(ppo.evaluate(Moves([moved[0], hole, moved[2]]), policy, 3, 0)) == plain, hole  # fmt: skip


SMALL = ["--steps", "512", "--rollout", "256", "--epochs", "2", "--hidden", "8", "--eval-episodes", "2"]  # fmt: skip


def test_the_training_job_on_a_body_records_it_under_assets_and_its_displacement(
    mujoco, tmp_path, monkeypatch, capsys
):
    pytest.importorskip("gymnasium")
    from pi_embodied_services.rl import train

    made, status = run_job(tmp_path, good())
    assert status == 0
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "job"
    status = train.main(["--env", "PiSwimmer-v0", "--out", str(out), *SMALL,
                         "--import", "pi_embodied_services.rl.swimmer",
                         "--kwargs", '{"body": "./out/body.xml", "min_dx": -100}'])  # fmt: skip
    assert status == 0, capsys.readouterr().err
    t = json.loads((out / "train.json").read_text())
    assert t["env"] == "PiSwimmer-v0" and t["imports"] == ["pi_embodied_services.rl.swimmer"]  # fmt: skip
    assert t["kwargs"] == {"min_dx": -100}
    assert t["assets"] == {"body": {"file": str(made / "body.xml"), "sha256": sha(made / "body.xml")}}  # fmt: skip
    assert t["spaces"] == {"obs_dim": 8, "kind": "box", "act_dim": 2}
    e = t["evaluation"]
    # Every episode ran its whole length and was judged; the displacement is per episode and in the mean.
    assert e["lengths"] == [200, 200] and e["successes"] == [True, True] and e["success_rate"] == 1.0  # fmt: skip
    assert len(e["x_displacements"]) == 2
    assert e["mean_x_displacement"] == pytest.approx(sum(e["x_displacements"]) / 2)
    # The same job with a threshold no body reaches: the same policy and displacement, no success.
    capsys.readouterr()
    status = train.main(["--env", "PiSwimmer-v0", "--out", str(tmp_path / "far"), *SMALL,
                         "--import", "pi_embodied_services.rl.swimmer",
                         "--kwargs", '{"body": "./out/body.xml", "min_dx": 100}'])  # fmt: skip
    assert status == 0, capsys.readouterr().err
    far = json.loads((tmp_path / "far" / "train.json").read_text())["evaluation"]
    assert far["successes"] == [False, False] and far["x_displacements"] == e["x_displacements"]  # fmt: skip


def test_the_training_job_on_a_real_unstable_body_writes_strict_json_or_fails_with_the_reason(
    mujoco, tmp_path, monkeypatch, capsys
):
    pytest.importorskip("gymnasium")
    from pi_embodied_services.rl import train

    monkeypatch.chdir(tmp_path)
    (tmp_path / "thin.xml").write_text(to_mjcf(validate(unstable_params())))
    out = tmp_path / "job"
    status = train.main(["--env", "PiSwimmer-v0", "--out", str(out), "--steps", "1024", "--rollout", "256",
                         "--epochs", "2", "--hidden", "8", "--eval-episodes", "3",
                         "--import", "pi_embodied_services.rl.swimmer", "--kwargs", '{"body": "./thin.xml"}'])  # fmt: skip
    err = capsys.readouterr().err
    if status != 0:
        # Not this body's way any more, but the only other end a job may come to: nothing written.
        assert status == 1 and not out.exists()
        assert err.splitlines()[-1].startswith("rl.train: the training is not finite (")
        return

    def constant(name):
        raise AssertionError(f"train.json holds {name}")

    t = json.loads((out / "train.json").read_text(), parse_constant=constant)
    policy = np.load(out / "policy.npz")
    assert all(np.all(np.isfinite(policy[k])) for k in policy.files)
    e = t["evaluation"]
    numbers = [e["mean_task_return"], e["min_task_return"], *e["task_returns"], *e["x_displacements"], e["mean_x_displacement"]]  # fmt: skip
    numbers += [p[k] for p in t["curve"] for k in ("mean_return", "mean_task_return")]
    assert all(isinstance(v, float) and np.isfinite(v) for v in numbers)
    # No return is the sum of a blow-up's speeds: at most what the fastest sane body would be paid.
    assert all(abs(v) < SANE_REWARD * 200 for v in numbers)
    assert all(0 < n <= 200 for n in e["lengths"])
    # An episode that went unstable is cut short, counts as a failure and moved the body nowhere.
    assert e["unstable_episodes"] == sum(n < 200 for n in e["lengths"])
    for length, success, moved in zip(e["lengths"], e["successes"], e["x_displacements"]):  # fmt: skip
        if length < 200:
            assert success is False and moved == 0.0
