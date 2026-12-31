"""``infra/real2sim``: things brought to rest where they were seen. Every test steps MuJoCo."""

from __future__ import annotations

import json
from argparse import Namespace

import numpy as np
import pytest
import real2sim_recording as made
from analytic_depth import box_mesh, cylinder_mesh, pose

pytest.importorskip("mujoco")

from pi_embodied_services.scenes import gen, spec  # noqa: E402
from pi_embodied_services.scenes.asset_store import AssetStore  # noqa: E402
from pi_embodied_services.scenes.real2sim import collide, render, stand  # noqa: E402
from pi_embodied_services.scenes.real2sim import scene as scenes  # noqa: E402
from pi_embodied_services.scenes.real2sim.record import Layout, Maker, _geoms  # noqa: E402

BOARD = box_mesh((1.0, 1.0, 0.03), (0, 0, -0.015))


class Recording:
    name, sha256 = "bench", "0" * 64


def scene(folder, things, board=BOARD):
    """A scene of meshes on a board: ``things`` by name, each a mesh and where it is."""
    store = AssetStore(folder)
    maker = Maker(Recording, store)

    def put(name, v, f, mount):
        size = np.ptp(v, axis=0)
        inertia = 0.2 / 12 * (size @ size - size**2)
        body = {
            "name": "body",
            "geoms": _geoms([collide.piece(v)], np.eye(4), 0.6, store),
            "inertial": {"mass": 0.2, "pos": (v.min(axis=0) + size / 2).tolist(), "inertia": [*inertia, 0.0, 0.0, 0.0]},
        }  # fmt: skip
        origin = dict.fromkeys(("scale", "mass", "friction"), "prior")
        return maker.put({"version": 2, "name": name, "mount": mount, "origin": origin, "links": [body], "joints": []})  # fmt: skip

    assets = {"room": (put("room", *board, "mounted"), np.eye(4))}
    for name, (v, f), at in things:
        assets[name] = (put(name, v, f, "standing"), at)
    layout = Layout("bench", assets, np.array([-0.5, -0.5, -0.03]), np.array([0.5, 0.5, 0.6]))  # fmt: skip
    return spec.validate(layout.spec(), store), layout.shift


def test_what_is_in_the_board_is_lifted_and_what_hovers_comes_down(tmp_path):
    box = box_mesh((0.08, 0.06, 0.05), (0, 0, 0.025))
    things = [("low", box, pose((0, 0, -0.004))), ("high", box, pose((0.2, 0, 0.003))), ("on_it", box, pose((0.2, 0, 0.055)))]  # fmt: skip
    whole, shift = scene(tmp_path, things)
    got = stand.settled(whole)
    json.dumps(got.account)
    assert all(a["stands"] for a in got.account.values())
    assert got.account["low"]["lifted_mm"] == pytest.approx(3.2, abs=0.8)
    assert got.deepest[0] == pytest.approx(0.004, abs=3e-4) and got.deepest[1] < 0.0005
    height = {n: at[2, 3] - shift[2] for n, at in got.poses.items()}
    assert height["low"] == pytest.approx(0, abs=1e-3) and height["high"] == pytest.approx(0, abs=1e-3)  # fmt: skip
    assert height["on_it"] == pytest.approx(0.05, abs=2e-3)
    for name, _, at in things:
        assert np.linalg.norm(got.poses[name][:2, 3] - shift[:2] - at[:2, 3]) < 1e-3


def test_two_things_in_each_other_are_parted(tmp_path):
    can = cylinder_mesh(0.03, 0.10, 24)
    things = [("one", can, pose((0, 0, 0.05))), ("two", can, pose((0.057, 0, 0.05)))]
    whole, _ = scene(tmp_path, things)
    got = stand.settled(whole)
    assert all(a["stands"] for a in got.account.values())
    assert got.deepest[0] > 0.0025 and got.deepest[1] < 0.0005
    apart = got.poses["two"][:2, 3] - got.poses["one"][:2, 3]
    assert np.linalg.norm(apart) >= 0.0595 and all(a["settled_by_mm"] < 3 for a in got.account.values())  # fmt: skip


def test_what_does_not_stand_is_put_back_and_said_so(tmp_path):
    pole = cylinder_mesh(0.01, 0.2, 16)
    leaning = pose((0, 0, 0.1), (25, 0, 0))
    leaning[2, 3] = 0.2 / 2 * np.cos(np.radians(25)) + 0.01 * np.sin(np.radians(25))
    whole, shift = scene(tmp_path, [("pole", pole, leaning)])
    got = stand.settled(whole)
    assert got.account["pole"]["stands"] is False
    assert np.allclose(got.poses["pole"][:3, 3] - shift, leaning[:3, 3], atol=2e-3)


def test_what_a_gripper_has_at_first_stays_in_the_air(tmp_path):
    box = box_mesh((0.05, 0.05, 0.05))
    whole, shift = scene(tmp_path, [("held", box, pose((0, 0, 0.3))), ("below", box, pose((0, 0, 0.025)))])  # fmt: skip
    got = stand.settled(whole, {"held"})
    assert got.account["held"]["stands"] is None and got.account["below"]["stands"]
    assert got.account["held"]["settled_by_mm"] < 1
    assert np.allclose(got.poses["held"][:3, 3] - shift, [0, 0, 0.3], atol=1e-9)


def test_the_scene_of_a_recording_passes_the_audit_of_the_platform(tmp_path):
    rec, labels, placed, colliders, followed = made.stages(tmp_path / "recording")
    room = made.room(rec, labels, placed, colliders, followed)
    store = AssetStore(tmp_path / "store")
    got = scenes.build(rec, labels, placed, colliders, followed, room, store, drawer=render.Cpu())  # fmt: skip
    assert all(got.things[n]["stands"] and got.things[n]["settled_by_mm"] < 3 for n in (made.TAKEN, made.STAYS))  # fmt: skip
    (tmp_path / "spec.json").write_text(json.dumps(got.spec))
    options = Namespace(spec=tmp_path / "spec.json", out=tmp_path / "scene", settle=1.0, penetration=0.001, store=tmp_path / "store")  # fmt: skip
    report = gen.run(options)
    assert report["passed"], report["audit"]["reasons"]
    assert report["audit"]["at_rest"] and report["audit"]["start"]["deepest"] < 0.0005
