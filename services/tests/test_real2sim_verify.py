"""``infra/real2sim``: the recorded grippers go through the scene again. Most of the tests step MuJoCo."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
import real2sim_recording as made
from analytic_depth import box_mesh, join, pose

pytest.importorskip("mujoco")

from pi_embodied_services.scenes import spec  # noqa: E402
from pi_embodied_services.scenes.asset_store import AssetStore  # noqa: E402
from pi_embodied_services.scenes.real2sim import render, rigid, verify  # noqa: E402
from pi_embodied_services.scenes.real2sim import scene as scenes  # noqa: E402
from pi_embodied_services.scenes.spec import SpecError  # noqa: E402


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    """The scene of the made-up recording, the recording in its frame, and its track."""
    folder = tmp_path_factory.mktemp("bench")
    rec, labels, placed, colliders, followed = made.stages(folder / "recording")
    placed = [replace(p, thing=replace(p.thing, mass=0.15)) for p in placed]
    room = made.room(rec, labels, placed, colliders, followed)
    store = AssetStore(folder / "store")
    got = scenes.build(rec, labels, placed, colliders, followed, room, store, drawer=render.Cpu())  # fmt: skip
    return spec.load(json.dumps(got.spec), store), rec.moved(got.shift), followed, got.shift  # fmt: skip


def at_the_end(run, shift):
    return rigid.inverse(shift) @ run.things[made.TAKEN][-1]


def test_a_tied_thing_goes_where_the_recording_took_it(bench):
    whole, rec, followed, shift = bench
    run = verify.replay(whole, rec, followed)
    got = verify.report(run, followed, shift)
    json.dumps(got)
    (hold,) = got["holds"]
    assert hold["thing"] == made.TAKEN and hold["near_mm"] == 0 and got["whole"]
    assert got["carried_s"] == got["held_s"] == pytest.approx(made.TO_S - made.FROM_S, abs=0.05)  # fmt: skip
    can, carton = got["places"]
    assert can["moved"] and can["by"] == "the grippers' ways" and can["end_mm"] < 1
    assert not carton["moved"] and carton["p90_mm"] < 2
    # It stands on the board where it was set down.
    end = at_the_end(run, shift)
    assert np.allclose(end[:2, 3], made.CAN_LATER[:2, 3], atol=1e-3)
    assert end[2, 2] > 0.9999
    # The gripper is where the recording has it at every moment, not behind.
    assert max(got["behind_mm"].values()) < 1


def test_friction_alone_carries_it_too(bench):
    whole, rec, followed, shift = bench
    run = verify.replay(whole, rec, followed, tied=False)
    got = verify.report(run, followed, shift)
    assert got["carried_s"] == pytest.approx(got["held_s"], abs=0.05)
    assert got["holds"][0]["slid_mm"] < 3
    assert np.allclose(at_the_end(run, shift)[:2, 3], made.CAN_LATER[:2, 3], atol=3e-3)


def test_what_the_fingers_miss_is_not_carried(bench):
    whole, rec, followed, shift = bench
    # The gripper's track is 5 cm off to the side: the pads close on air.
    aside = rigid.motion(shift=[0.05, 0.0, 0.0])
    off = replace(rec.grippers["right"], base=aside @ rec.grippers["right"].base)
    moved = rec.moved(np.eye(4))
    moved.grippers = {"right": off}
    run = verify.replay(whole, moved, followed, tied=False)
    got = verify.report(run, followed, shift)
    (hold,) = got["holds"]
    assert hold["near_mm"] > 10 and got["carried_s"] < 0.5
    assert next(p for p in got["places"] if p["thing"] == made.TAKEN)["end_mm"] > 50


def gripper(folder, *, arm=0.12):
    """A gripper whose fingers turn at the palm, bent outward so that their hulls would fill what is between them."""
    out = []
    for side in (1, -1):
        # A finger along z from its joint: away from the middle by 3 cm, back at the tip.
        parts = [
            box_mesh((0.02, 0.008, 0.05), (0, side * 0.030, 0.025)),
            box_mesh((0.02, 0.030, 0.008), (0, side * 0.019, 0.054)),
            box_mesh((0.02, 0.030, 0.008), (0, side * 0.019, 0.004)),
            box_mesh((0.02, 0.008, 0.07), (0, side * 0.008, 0.093)),
        ]
        v, f = join(*parts)
        out.append((v, f))
    text = lambda x: " ".join(repr(round(float(n), 6)) for n in np.ravel(x))  # noqa: E731
    index = lambda x: " ".join(str(int(n)) for n in np.ravel(x))  # noqa: E731
    meshes = "".join(f'<mesh name="f{i}" vertex="{text(v)}" face="{index(f)}"/>' for i, (v, f) in enumerate(out))  # fmt: skip
    fingers = "".join(
        f'<body name="finger{i}" pos="0 0 {0.12 - arm}"><joint name="j{i}" type="hinge" axis="1 0 0" damping="0.05"/>'
        f'<geom name="g{i}" type="mesh" mesh="f{i}" density="500"/>'
        f'<geom name="pad{i}" type="box" size="0.01 0.002 0.015" pos="0 {s * 0.002} {arm}" mass="0.01"/></body>'
        for i, s in enumerate((1, -1))
    )  # fmt: skip
    (folder / "gripper.xml").write_text(
        f'<mujoco><asset>{meshes}</asset><worldbody><body name="palm" pos="0.3 0 0.2" quat="0.7071068 0 0.7071068 0">'
        f'<geom type="box" size="0.02 0.03 0.01" pos="0 0 -0.02" mass="0.2"/>{fingers}</body></worldbody>'
        '<actuator><motor joint="j0" gear="5"/></actuator></mujoco>'
    )  # fmt: skip
    # Pads that meet at 0: an opening of w turns each by w / 2 over the arm.
    rows = [[w, w / 2 / arm] for w in (0.0, 0.1)]
    body = {
        "model": "gripper.xml",
        "base": "palm",
        "pads": ["pad0", "pad1"],
        "jaws": [
            {"joint": "j0", "at": [[w, -q] for w, q in rows], "arm": arm},
            {"joint": "j1", "at": rows, "arm": arm},
        ],
    }
    (folder / "gripper.json").write_text(json.dumps(body))
    return folder / "gripper.json", body


def test_a_gripper_of_ones_own_with_its_fingers_in_slices(bench, tmp_path):
    import mujoco

    whole, rec, followed, shift = bench
    path, _ = gripper(tmp_path)
    hand = verify.load(path)
    model = verify._named(hand.make(rec.grippers["right"]))
    sliced = [g for g in range(model.ngeom) if model.geom(g).name.startswith("slice_")]
    assert len(sliced) >= 20 and not model.geom("g0").contype[0]
    # The opening behind the pads is free: a rod there touches no slice, and would be in the hull of a finger.
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    at = data.body("palm").xmat.reshape(3, 3) @ [0, 0.012, 0.027] + data.body("palm").xpos  # fmt: skip
    off = [verify_distance(model, data, g, at) for g in sliced]
    assert min(off) > 0.005
    run = verify.replay(whole, rec, followed, hands={"right": hand}, tied=False)
    got = verify.report(run, followed, shift)
    assert got["hands"] == {"right": "gripper.json"}
    assert got["carried_s"] > 0.9 * got["held_s"]


def verify_distance(model, data, g, at):
    """From a place to the corners of a slice's mesh, which are millimetres apart."""
    k = model.geom_dataid[g]
    v = model.mesh_vert[model.mesh_vertadr[k] :][: model.mesh_vertnum[k]]
    return np.linalg.norm(v @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g] - at, axis=1).min()  # fmt: skip


def test_a_gripper_that_is_none_is_refused(tmp_path):
    path, body = gripper(tmp_path)

    def refused(change, match):
        path.write_text(json.dumps({**body, **change}))
        with pytest.raises(SpecError, match=match):
            hand = verify.load(path)
            hand.make(None)

    refused({"jaws": body["jaws"][:1]}, "the two fingers")
    refused({"jaws": [body["jaws"][0], {"joint": "j1", "at": [[0.1, 0], [0.0, 1]]}]}, r"jaws\[1\]\.at must be rows")  # fmt: skip
    refused({"pads": "pad0"}, "pads a list")
    refused({"base": "wrist"}, "wrist")
    refused({"pads": ["pad9"]}, "pad9")


def test_a_place_in_a_picture_counts_when_the_outline_agrees():
    from pi_embodied_services.scenes.real2sim.track import Segment, Track

    t = np.linspace(0, 1, 6)
    moves = np.tile(np.eye(4), (1, 6, 1, 1))
    moves[0, :, 0, 3] = 0.1 * t
    agreement = np.array([[0.9, 0.9, 0.1, 0.9, 0.9, 0.9]])
    seen = Track({"mug": [Segment("rest", 0, 1)]}, {}, (0, 1), np.arange(6), t, moves, agreement)  # fmt: skip
    clock = np.linspace(0, 1, 51)
    still = np.tile(pose((0.2, 0.1, 0.0)), (51, 1, 1))
    (got,) = verify.places(verify.Run(True, clock, {"mug": still}, {}, []), seen)
    assert got["by"] == "its outlines" and got["pictures"] == 5
    assert got["end_mm"] == pytest.approx(70, abs=0.1) and got["median_mm"] == pytest.approx(60, abs=0.1)  # fmt: skip
    # Said in another frame the same motion is as far off.
    turn = pose((1.0, 2.0, 0.0), (0, 0, 90))
    (same,) = verify.places(verify.Run(True, clock, {"mug": turn @ still}, {}, []), seen, turn)  # fmt: skip
    assert same["end_mm"] == got["end_mm"]
