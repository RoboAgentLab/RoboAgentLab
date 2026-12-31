"""``infra/real2sim``: the recorded grippers go through the scene again. Most of the tests step MuJoCo."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
import real2sim_recording as made
from analytic_depth import box_mesh, join

pytest.importorskip("mujoco")

from pi_embodied_services.scenes import spec  # noqa: E402
from pi_embodied_services.scenes.asset_store import AssetStore  # noqa: E402
from pi_embodied_services.scenes.real2sim import collide, render, rigid, verify  # noqa: E402
from pi_embodied_services.scenes.real2sim import scene as scenes  # noqa: E402
from pi_embodied_services.scenes.real2sim import track as tracks  # noqa: E402
from pi_embodied_services.scenes.real2sim.capture import Hold  # noqa: E402
from pi_embodied_services.scenes.real2sim.placed import Placed, Shape  # noqa: E402
from pi_embodied_services.scenes.real2sim.things import Board, Joint, Thing  # noqa: E402
from pi_embodied_services.scenes.spec import SpecError  # noqa: E402


@pytest.fixture(scope="module")
def parts(tmp_path_factory):
    """What the stages before the scene make of the made-up recording."""
    rec, labels, placed, colliders, followed = made.stages(tmp_path_factory.mktemp("recording"))  # fmt: skip
    placed = [replace(p, thing=replace(p.thing, mass=0.15)) for p in placed]
    room = made.room(rec, labels, placed, colliders, followed)
    return rec, labels, placed, colliders, followed, room


@pytest.fixture(scope="module")
def bench(parts, tmp_path_factory):
    """The scene of the made-up recording, the recording in its frame, and its track."""
    *_, followed, _ = parts
    rec, store = parts[0], AssetStore(tmp_path_factory.mktemp("store"))
    got = scenes.build(*parts, store, drawer=render.Cpu())
    return spec.load(json.dumps(got.spec), store), rec.moved(got.shift), followed.moved(got.shift), got.shift  # fmt: skip


def at_the_end(run, shift):
    return rigid.inverse(shift) @ run.things[made.TAKEN][-1]


def test_a_tied_thing_goes_where_the_recording_took_it(bench):
    whole, rec, followed, shift = bench
    run = verify.replay(whole, rec, followed)
    got = verify.report(run, followed)
    json.dumps(got)
    (hold,) = got["holds"]
    assert hold["thing"] == made.TAKEN and hold["near_mm"] == 0 and got["whole"]
    assert got["carried_s"] == got["held_s"] == pytest.approx(made.TO_S - made.FROM_S, abs=0.05)  # fmt: skip
    assert got["on_its_way_s"] == got["held_s"]
    can, carton = got["places"]
    assert can["moved"] and can["by"] == "the grippers' ways" and can["end_mm"] < 1
    assert not carton["moved"] and carton["p90_mm"] < 2
    # It stands on the board where it was set down.
    end = at_the_end(run, shift)
    assert np.allclose(end[:2, 3], made.CAN_LATER[:2, 3], atol=1e-3)
    assert end[2, 2] > 0.9999
    # The gripper is where the recording has it at every moment, not behind.
    assert max(got["behind_mm"].values()) < 1 and got["held_up_s"] == {"right": 0.0}


def test_friction_alone_carries_it_too(bench):
    whole, rec, followed, shift = bench
    run = verify.replay(whole, rec, followed, tied=False)
    got = verify.report(run, followed)
    assert got["carried_s"] == pytest.approx(got["held_s"], abs=0.05)
    assert got["holds"][0]["slid_mm"] < 3
    assert np.allclose(at_the_end(run, shift)[:2, 3], made.CAN_LATER[:2, 3], atol=3e-3)


@pytest.mark.parametrize("handed_s", [2.0, 2.0005])
def test_a_thing_goes_on_with_the_gripper_it_is_handed_to(parts, bench, handed_s):
    rec, _, placed, *_ = parts
    whole, _, _, shift = bench
    right = rec.grippers["right"]
    t = right.time_s
    # The other one comes from beside it, and both have the can for a fifth of a second.
    quarter = rigid.motion([0, 0, np.pi / 2])
    beside = [made.can_at(s) @ quarter @ rigid.inverse(made.can_at(s)) @ b for s, b in zip(t, right.base)]  # fmt: skip
    shut = lambda a, b: np.where((t >= a) & (t < b), 2 * made.CAN[0], made.OPEN)  # noqa: E731
    here = rec.moved(np.eye(4))
    here.grippers = {
        "right": replace(right, width=shut(made.FROM_S, handed_s)),
        "left": replace(right, name="left", base=np.array(beside), width=shut(handed_s - 0.2, made.TO_S)),
    }  # fmt: skip
    holds = [Hold("right", made.FROM_S, handed_s, made.TAKEN), Hold("left", handed_s - 0.2, made.TO_S, made.TAKEN)]  # fmt: skip
    ways, named = tracks.assigned(here.grippers, {p.thing.name: (p.thing, p.vertices) for p in placed}, holds)  # fmt: skip
    followed = tracks.by_holds(here, ways, named)
    run = verify.replay(whole, here.moved(shift), followed.moved(shift))
    got = verify.report(run, followed)
    assert [h["gripper"] for h in got["holds"]] == ["right", "left"]
    assert all(h["carried_s"] == h["of_s"] for h in got["holds"])
    assert got["places"][0]["end_mm"] < 2


def shown(rec, followed, change):
    """The track with a picture every twentieth of a second. ``change`` is what the can does in the gripper that carries it: a motion for
    each share of the hold."""
    t = np.arange(0.025, followed.span[1], 0.05)
    share = (t - made.FROM_S) / (made.TO_S - made.FROM_S)
    during = (share > 0) & (share < 1)
    moves = np.tile(np.eye(4), (len(followed.things), len(t), 1, 1))
    k = list(followed.things).index(made.TAKEN)
    hand = rec.grippers["right"]
    moves[k, during] = hand.at(t[during]) @ np.array([change(u) for u in share[during]])
    moves[k, share > 1] = hand.at(made.TO_S)
    moves[k, share > 0] = moves[k, share > 0] @ rigid.inverse(hand.at(made.FROM_S))
    return replace(followed, pictures=np.arange(len(t)), time_s=t, moves=moves, agreement=np.full(moves.shape[:2], 0.9))  # fmt: skip


def test_a_hold_that_ends_before_a_step_begins_is_none(parts, bench):
    rec, _, placed, *_ = parts
    whole, moved, _, shift = bench
    late = made.TO_S + 0.0015, made.TO_S + 0.0018
    holds = [Hold("right", made.FROM_S, made.TO_S, made.TAKEN), Hold("right", *late, made.TAKEN)]  # fmt: skip
    ways, named = tracks.assigned(rec.grippers, {p.thing.name: (p.thing, p.vertices) for p in placed}, holds)  # fmt: skip
    followed = tracks.by_holds(rec, ways, named)
    got = verify.report(verify.replay(whole, moved, followed.moved(shift)), followed)
    first, last = got["holds"]
    assert first["carried_s"] == first["of_s"] == 2 and last["of_s"] == 0


def test_a_tied_thing_is_led_as_the_pictures_show_it_slide(bench):
    whole, rec, followed, _ = bench
    # While it is carried it slides 12 mm back along the fingers, and down again.
    seen = shown(rec, followed, lambda u: rigid.motion(shift=[0, 0, -0.012 * np.sin(np.pi * u)]))  # fmt: skip
    run = verify.replay(whole, rec, seen)
    got = verify.report(run, seen)
    can = next(p for p in got["places"] if p["thing"] == made.TAKEN)
    assert can["by"] == "its outlines" and can["p90_mm"] < 2 and can["end_mm"] < 3
    assert got["on_its_way_s"] == got["carried_s"] == got["held_s"]
    assert 8 < got["holds"][0]["slid_mm"] < 12.5
    # Nothing leads it when friction has to hold it: it goes on as the fingers have it.
    (hold,) = verify.report(verify.replay(whole, rec, seen, tied=False), seen)["holds"]  # fmt: skip
    assert hold["slid_mm"] < 3 and hold["on_its_way_s"] == hold["of_s"]


def test_a_thing_that_is_elsewhere_in_the_hand_is_led_onto_its_way(bench):
    whole, rec, followed, _ = bench
    # The recording has it 25 mm further to the side in the fingers for as long as they have it.
    aside = rigid.motion([0.0, 0.0, 0.0], [0.025, 0.0, 0.0])
    run = verify.replay(whole, rec, shown(rec, followed, lambda u: aside))
    can, way = run.things[made.TAKEN], run.ways[made.TAKEN]
    off = np.linalg.norm(can[:, :3, 3] - way[:, :3, 3], axis=1)
    at = lambda s: off[np.searchsorted(run.time_s, made.FROM_S + s)]  # noqa: E731
    assert at(0.02) > 0.022 and 0.005 < at(0.18) < 0.02 and at(0.6) < 0.002
    # It comes there without a jump.
    k = np.searchsorted(run.time_s, [made.FROM_S, made.FROM_S + 0.5])
    steps = np.diff(can[k[0] : k[1], :3, 3] - rec.grippers["right"].at(run.time_s[k[0] : k[1]])[:, :3, 3], axis=0)  # fmt: skip
    assert np.linalg.norm(steps, axis=1).max() / verify.EVERY < 0.2


def test_a_drawer_is_pulled_open_with_what_lies_in_it(parts, tmp_path):
    rec, labels, _, _, _, room = parts
    labels = replace(labels, names=("tray", "block"), of={k: 0 * x for k, x in labels.of.items()})  # fmt: skip
    # A tray that slides along x, over the board, with a lip its gripper takes from above; a block lies in it.
    lip = Board(np.array([0.0, 0.0, 0.10]), np.array([0.018, 0.16, 0.08]))
    floor = Board(np.array([-0.10, 0.0, 0.066]), np.array([0.18, 0.16, 0.012]))
    joint = Joint("slide", lip.centre, np.array([1.0, 0, 0]), (0.0, 0.25))
    tray = Thing("tray", "tray", "slide", "wood", joint=joint, boards=(lip, floor))
    block = Thing("block", "block", material="wood", mass=0.1, inside="tray")
    grey = lambda v: np.full((len(v), 3), 128, np.uint8)  # noqa: E731
    v, f = join(*(box_mesh(b.size, b.centre) for b in tray.boards))
    w, g = box_mesh((0.04, 0.04, 0.04))
    things = {"tray": (tray, Shape(v, f, grey(v)), np.eye(4)), "block": (block, Shape(w, g, grey(w)), rigid.motion(shift=[-0.10, 0, 0.0921]))}  # fmt: skip
    colliders = {"tray": collide.of_boards(tray.boards), "block": collide.collider(w, g, cells=40)}  # fmt: skip
    # Down on the lip, 15 cm along it, and up.
    down = rigid.motion(np.array([[0.0, 1, 0], [1, 0, 0], [0, 0, -1]]))
    at = lambda x, z: rigid.motion(shift=[x, 0, z]) @ down  # noqa: E731
    t = np.arange(0, 4.01, 0.02)
    key = np.array([at(0, 0.36), at(0, 0.24), at(0.15, 0.24), at(0.15, 0.36)])
    base = rigid.between(np.array([0.0, 1.0, 3.0, 4.0]), key, t)
    shut = (t >= 1) & (t < 3)
    hand = replace(rec.grippers["right"], time_s=t, base=base, width=np.where(shut, 0.018, 0.08), force=np.where(shut, 4.0, 0.0))  # fmt: skip
    opened = rec.moved(np.eye(4))
    opened.grippers = {"right": hand}
    ways, named = tracks.assigned(opened.grippers, {n: (x, s.vertices @ m[:3, :3].T + m[:3, 3]) for n, (x, s, m) in things.items()}, [Hold("right", 1.0, 3.0, "tray")])  # fmt: skip
    placed = [Placed(x, s, m, 0.9, ways[n]) for n, (x, s, m) in things.items()]
    followed = tracks.by_holds(opened, ways, named, {"tray": None, "block": "tray"})
    store = AssetStore(tmp_path)
    got = scenes.build(opened, labels, placed, colliders, followed, room, store, drawer=render.Cpu())  # fmt: skip
    whole = spec.load(json.dumps(got.spec), store)
    run = verify.replay(whole, opened.moved(got.shift), followed.moved(got.shift))
    said = verify.report(run, followed)
    (hold,) = said["holds"]
    assert hold["thing"] == "tray" and hold["near_mm"] < 1 and said["whole"]
    assert said["on_its_way_s"] == said["carried_s"] == said["held_s"] == 2.0
    for name, most in (("tray", 2), ("block", 10)):
        way = run.things[name][:, 0, 3] - run.things[name][0, 0, 3]
        assert way[-1] == pytest.approx(0.15, abs=most / 1000), name
    assert {p["thing"]: p["moved"] for p in said["places"]} == {"tray": True, "block": True}  # fmt: skip


def test_a_gripper_does_not_press_a_thing_through_the_board(bench):
    whole, rec, followed, shift = bench
    # It comes down on the carton from above, and its way goes on through that for another 4 cm and more.
    top = (shift @ made.CARTON_AT)[:3, 3] + [0, 0, made.CARTON[2] / 2]
    down = rigid.motion(np.diag([1.0, -1.0, -1.0])) @ rigid.motion(shift=[0, 0, -0.12])
    at = lambda z: rigid.motion(shift=top + [0, 0, z]) @ down  # noqa: E731
    t = np.arange(0, 2.01, 0.02)
    base = rigid.between(np.array([0.0, 1.0]), np.array([at(0.04), at(-0.04)]), t)
    moved = rec.moved(np.eye(4))
    moved.grippers = {"right": replace(rec.grippers["right"], time_s=t, base=base, width=np.full(len(t), 0.05), force=np.zeros(len(t)))}  # fmt: skip
    alone = replace(followed, holds={"right": []}, span=(0.0, 2.0))
    run = verify.replay(whole, moved, alone)
    got = verify.report(run, alone)
    assert got["whole"] and got["held_up_s"]["right"] > 0.8
    # The carton gives, as things do in MuJoCo: once it leans, a mesh stands on one corner at a time. It is not pressed through the board,
    # which is 3 cm thick.
    carton = run.things[made.STAYS][:, 2, 3]
    gives = 1000 * (carton[0] - carton.min())
    assert gives < 22
    # The tips of the pads are 1.5 cm below their middles, which were to be 4 cm below the top.
    assert 55 - gives - 2 < got["behind_mm"]["right"] < 56


def test_what_a_gripper_hangs_on_has_its_weight_at_the_gripper(bench):
    whole, rec, _, _ = bench
    world = verify._World(whole, rec, {"right": verify.BARE}, 0.0)
    world.mujoco.mj_forward(world.model, world.data)
    k, at = world.grips["right"].body, rec.grippers["right"].at(0.0)[:3, 3]
    assert np.linalg.norm(at) > 0.2
    # Beside it, what turns the gripper would have to swing that weight about.
    assert np.allclose(world.data.xpos[k], at) and np.allclose(world.data.xipos[k], at)


@pytest.mark.parametrize("jump", [0.03, 0.15])
def test_a_jump_of_the_track_does_not_throw_the_gripper_off(bench, jump):
    whole, rec, followed, _ = bench
    # The tracker has the gripper elsewhere for a moment in the middle of the hold, and turned.
    hand, middle = rec.grippers["right"], (made.FROM_S + made.TO_S) / 2
    lost = np.abs(hand.time_s - middle) < 0.06
    base = hand.base.copy()
    base[lost] = base[lost] @ rigid.motion([0.0, 4 * jump, 0.0], [jump, 0.0, 0.0])
    moved = rec.moved(np.eye(4))
    moved.grippers = {"right": replace(hand, base=base)}
    run = verify.replay(whole, moved, followed)
    off = rigid.inverse(hand.at(run.time_s)) @ run.grippers["right"]
    far, turned = np.linalg.norm(off[:, :3, 3], axis=1), rigid.angle(off)
    # It goes hardly farther than there, and is back as fast as it may go.
    assert 0.5 * jump < far.max() < 1.35 * jump and turned.max() < 1.5 * 4 * jump
    after = run.time_s > middle + 0.06 + 1.35 * jump / verify.BACK[0] + 0.1
    assert far[after].max() < 0.002
    got = verify.report(run, followed)
    assert got["whole"] and 0 < got["held_up_s"]["right"] < 0.3
    assert got["carried_s"] == got["held_s"] and got["places"][0]["end_mm"] < 1


def test_what_the_fingers_miss_is_not_carried(bench):
    whole, rec, followed, shift = bench
    # The gripper's track is 5 cm off to the side: the pads close on air.
    aside = rigid.motion(shift=[0.05, 0.0, 0.0])
    off = replace(rec.grippers["right"], base=aside @ rec.grippers["right"].base)
    moved = rec.moved(np.eye(4))
    moved.grippers = {"right": off}
    run = verify.replay(whole, moved, followed, tied=False)
    got = verify.report(run, followed)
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
    got = verify.report(run, followed)
    assert got["hands"] == {"right": "gripper.json"}
    assert got["carried_s"] > 0.9 * got["held_s"]


def test_pads_hold_by_their_own_friction_whatever_they_touch(bench, tmp_path):
    _, rec, _, _ = bench
    path, body = gripper(tmp_path)
    own = [0.8, 0.007, 0.0002]
    for given, friction in (({}, verify.PAD_FRICTION), ({"pad_friction": own}, own)):
        path.write_text(json.dumps({**body, **given}))
        model = verify._named(verify.load(path).make(rec.grippers["right"]))
        for name in body["pads"]:
            pad = model.geom(name)
            assert np.allclose(pad.friction, friction) and pad.priority[0] == 1


def test_what_a_pad_touches_at_one_point_does_not_turn_slowly_in_it(parts, tmp_path):
    rec, labels, placed, colliders, followed, room = parts
    # The can bulges by a millimetre where the pads close on it, 2 cm above its middle, and is heavier on one side.
    can = colliders[made.TAKEN]
    bulge = np.array([[0, s * (made.CAN[0] + 0.001), 0.02] for s in (-1, 1)])
    whole = np.concatenate([*(p.vertices for p in can.pieces), bulge])
    heavy = replace(can, pieces=[collide.piece(whole)], centre=np.array([-0.015, 0, 0]))
    store = AssetStore(tmp_path / "store")
    got = scenes.build(rec, labels, placed, {**colliders, made.TAKEN: heavy}, followed, room, store, drawer=render.Cpu())  # fmt: skip
    path, body = gripper(tmp_path)
    path.write_text(json.dumps({**body, "pad_friction": [1.3, 0.007, 0.0002]}))
    followed = followed.moved(got.shift)
    run = verify.replay(spec.load(json.dumps(got.spec), store), rec.moved(got.shift), followed, hands={"right": verify.load(path)}, tied=False)  # fmt: skip
    said = verify.report(run, followed)
    assert said["carried_s"] == pytest.approx(said["held_s"], abs=0.05)
    # Its weight turns it with 0.02 N m, a third of what the pads can hold.
    first, last = np.searchsorted(run.time_s, (made.FROM_S + 0.4, made.TO_S - 0.1))
    a, b = (rigid.inverse(run.grippers["right"][k]) @ run.things[made.TAKEN][k] for k in (first, last))  # fmt: skip
    assert np.degrees(rigid.angle(rigid.inverse(a) @ b)) < 3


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
    refused({"pad_friction": [1.3]}, "pad_friction")
