"""Where things of a scene can be (``scenes/layout.py``) and many scenes from one description (``scenes/variants.py``).

What asks the audit for its opinion is skipped where MuJoCo is not installed.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math

import numpy as np
import pytest

from pi_embodied_services.scenes import asset_record, layout, overlap, spec, variants
from pi_embodied_services.scenes import gen as job
from pi_embodied_services.scenes.compile import SceneError, read_scene, to_mjcf
from pi_embodied_services.scenes.spec import SpecError, validate
from tests.test_asset_record import kept, one_box, scene, store, tray, with_robot  # noqa: F401  # fmt: skip


def box(name, size=(0.1, 0.1, 0.1), **more) -> dict:
    return {"name": name, "geoms": [{"type": "box", "size": list(size)}], **more}


def cup(name="cup", **more) -> dict:
    return {"name": name, "geoms": [{"type": "cylinder", "radius": 0.03, "length": 0.08}], **more}  # fmt: skip


def table(**more) -> dict:
    return box("table", (1, 0.8, 0.4), fixed=True, **({"pos": [0, 0, 0.2]} | more))


def wide(*bodies, **more) -> dict:
    return {"version": 2, "name": "desk", "world": {"size": [3, 3, 2]}, "bodies": list(bodies), **more}  # fmt: skip


def template(*bodies, scatter=(), dims=(), tries=None, **more) -> dict:
    block = {"scatter": list(scatter), "set": list(dims)}
    if tries is not None:
        block["tries"] = tries
    return wide(*bodies, variants=block, **more)


def solids(value, kept_in=None) -> dict[str, layout.Solid]:
    return {t["name"]: layout.solid(t, w) for w, t in layout.things_of(validate(value, kept_in))}  # fmt: skip


def drawn(value, seed=0, index=0, kept_in=None):
    return variants.draw(value, seed, index, kept_in)


def named(value: dict, name: str) -> dict:
    return next(b for b in value["bodies"] + value.get("assets", []) if b["name"] == name)  # fmt: skip


# ---------------------------------------------------------------------------
# Shapes where they are


def test_what_a_fixed_joint_holds_moves_as_one(store):  # noqa: F811
    value = with_robot(store)
    arm = solids(value, store)["arm"]
    # Mounted: the base is the world's; the hand is fixed to the upper arm, and one with it.
    assert arm.labels == ["arm/base_0", "arm/upper_0", "arm/hand_0"]
    assert arm.parts[0] == 0 and arm.parts[1] == arm.parts[2] > 0


def test_the_boxes_of_the_shapes_are_the_specs(store):  # noqa: F811
    for one in solids(with_robot(store), store).values():
        for i, (_, low, high) in enumerate(spec.boxes_of(one.thing)):
            if one.shapes.kind[i] == overlap.MESH:
                points = one.shapes.corners(i) + one.shapes.pos[i]
                assert np.allclose(points.min(axis=0), low, atol=1e-6)
                assert np.allclose(points.max(axis=0), high, atol=1e-6)
            else:
                assert np.allclose(one.shapes.pos[i], np.add(low, high) / 2)


def test_what_the_world_holds_and_what_never_touches_is_not_in_each_other(store):  # noqa: F811
    held = wide(table(), box("shelf", (0.2, 0.2, 0.2), fixed=True, pos=[0, 0, 0.4]))
    assert layout.overlapping(list(solids(held).values())) == []
    held["bodies"][1]["fixed"] = False
    (found,) = layout.overlapping(list(solids(held).values()))
    assert math.isclose(found.depth, 0.1)
    record = tray(store)
    # The flap's joint puts it into the wall.
    one = wide(
        assets=[{"name": "tray", "asset": kept(store, record), "pos": [0, 0, 0]}]
    )
    record["joints"][0]["origin"] = [0.15, 0, 0.08]
    del record["contact_free"]
    one["assets"][0]["asset"] = kept(store, record)
    assert layout.overlapping(list(solids(one, store).values()), 1e-3)
    record["contact_free"] = [["body", "flap"]]
    one["assets"][0]["asset"] = kept(store, record)
    assert layout.overlapping(list(solids(one, store).values())) == []
    assert layout.overlapping([]) == []


def test_the_meshes_of_two_things_are_not_taken_for_each_other(store):  # noqa: F811
    big, small = (kept(store, one_box(store, size=s)) for s in ((0.4, 0.4, 0.1), (0.1, 0.1, 0.3)))  # fmt: skip
    value = wide(assets=[{"name": "big", "asset": big, "pos": [0, 0, 0]}, {"name": "small", "asset": small, "pos": [0, 0, 0.09]}])  # fmt: skip
    (found,) = layout.overlapping(list(solids(value, store).values()))
    assert math.isclose(found.depth, 0.01, abs_tol=1e-6)


def test_a_foot_needs_something_under_it():
    there = solids(wide(table(), box("a", pos=[0.45, 0, 0.45]), box("b", pos=[0.46, 0, 0.45]), cup(pos=[0.47, 0, 0.44]), cup("d", pos=[0.48, 0, 0.44])))  # fmt: skip
    floor = there["table"].shapes
    on = {n: layout.supported(layout._feet(s.shapes), floor) for n, s in there.items()}
    # A box's corner over the edge and a cup's rim over it are off the table.
    assert on == {"table": True, "a": True, "b": False, "cup": True, "d": False}
    assert layout.supported(np.array([[0, 0, 0.0005]]), None)
    assert not layout.supported(np.array([[0, 0, 0.002]]), None)
    # A ball stands on the one point under its middle.
    ball = {"name": "ball", "geoms": [{"type": "sphere", "radius": 0.05}]}
    at = lambda x: layout._feet(solids(wide({**ball, "pos": [x, 0, 0.45]}))["ball"].shapes)  # noqa: E731  # fmt: skip
    assert len(at(0.4999)) == 1
    assert layout.supported(at(0.4999), floor) and not layout.supported(at(0.502), floor)  # fmt: skip


# ---------------------------------------------------------------------------
# A way out


def fix_of(value, kept_in=None, over=1e-3):
    return layout.fixes(validate(value, kept_in), over)


def carried_out(value: dict, fix: dict) -> dict:
    """The spec with the thing moved as the fix says."""
    out = copy.deepcopy(value)
    thing = out["robot"] if out.get("robot", {}).get("name") == fix["move"] else named(out, fix["move"])  # fmt: skip
    if "at" in fix:
        thing.pop("pos", None)
        thing["place"]["at"] = fix["at"]
    else:
        thing.pop("place", None)
        thing["pos"] = fix["pos"]
    return out


def test_a_cup_in_its_table_is_lifted_out():
    value = wide(table(), cup(pos=[0, 0, 0.42]))
    (fix,) = fix_of(value)
    assert (fix["a"], fix["b"], fix["move"]) == ("table_0", "cup_0", "cup")
    assert fix["by"][:2] == [0, 0] and 0.02 <= fix["by"][2] <= 0.0202
    assert fix["with"] == [] and "at" not in fix
    assert fix["text"] == "table_0 and cup_0 overlap by 0.02 m: move cup by [0, 0, 0.02] m, to pos [0, 0, 0.44]"  # fmt: skip
    assert fix_of(carried_out(value, fix)) == []


def test_a_thing_goes_the_shorter_way_and_stays_on_its_table():
    # b is 3 cm into a, which fills the table to its edge there: b goes along y, or a would fall.
    value = wide(table(), box("a", (0.2, 0.2, 0.1), pos=[0.4, 0, 0.45]), box("b", pos=[0.28, 0, 0.45]))  # fmt: skip
    (fix,) = fix_of(value)
    assert fix["move"] == "b" and fix["by"] == [-0.031, 0, 0]
    assert fix_of(carried_out(value, fix)) == []
    # Of a fixed thing and a free one, the free one goes, though the way is no shorter.
    value["bodies"][2]["fixed"] = True
    value["bodies"][1]["pos"] = [0.38, 0, 0.45]
    (fix,) = fix_of(value)
    assert fix["move"] == "a" and np.linalg.norm(fix["by"]) > 0.05
    assert fix_of(carried_out(value, fix)) == []


def test_what_is_moved_is_clear_of_everything_and_in_the_world():
    # Between two walls there is no room sideways within reach but along y.
    wall = lambda n, x: box(n, (0.6, 0.5, 0.8), fixed=True, pos=[x, 0, 0.4])  # noqa: E731
    value = wide(wall("left", -0.34), wall("right", 0.35), box("a", pos=[0, 0, 0.05]))
    (fix,) = fix_of(value)
    assert fix["move"] == "a" and fix["by"][0] == 0 and abs(fix["by"][1]) > 0.3
    assert fix_of(carried_out(value, fix)) == []
    # The world ends right behind it on one side.
    value = wide(box("a", pos=[1.45, 0, 0.05]), box("b", fixed=True, pos=[1.38, 0, 0.05]))  # fmt: skip
    (fix,) = fix_of(value)
    assert fix["move"] == "a" and fix["by"][0] <= 0
    assert fix_of(carried_out(value, fix)) == []


def test_what_stands_on_it_is_not_left_behind():
    # The cup says it stands on the crate, and goes with it.
    crate = box("crate", (0.2, 0.2, 0.2), place={"on": "world", "at": [0.12, 0]})
    pillar = box("pillar", (0.1, 0.1, 0.5), fixed=True, pos=[0, 0, 0.25])
    value = wide(pillar, crate, cup(place={"on": "crate", "at": [0.02, 0]}))
    (fix,) = fix_of(value)
    assert fix["move"] == "crate" and fix["with"] == ["cup"] and "cup goes with it" in fix["text"]  # fmt: skip
    assert np.allclose(fix["at"], [0.151, 0]) and "of its place, with no pos" in fix["text"]  # fmt: skip
    assert fix_of(carried_out(value, fix)) == []
    # Without the word it would be left in the air: the crate is not moved, and the pillar is.
    value["bodies"][2] = cup(pos=[0.14, 0, 0.24])
    (fix,) = fix_of(value)
    assert fix["move"] == "pillar"
    assert fix_of(carried_out(value, fix)) == []


def test_a_place_on_a_turned_support_is_moved_along_its_own_axes():
    support = table(quat=[math.cos(0.5), 0, 0, math.sin(0.5)])
    value = wide(support, box("a", place={"on": "table", "at": [0.1, 0.1]}), box("b", place={"on": "table", "at": [0.17, 0.12], "yaw": 0.4}))  # fmt: skip
    (fix,) = fix_of(value)
    after = carried_out(value, fix)
    assert fix_of(after) == []
    before, now = (solids(v)[fix["move"]].thing["pos"] for v in (value, after))
    assert np.allclose(np.subtract(now, before), fix["by"], atol=1e-5)
    # A lift out of what is beside it leaves its place.
    value = wide(table(), box("low", (0.9, 0.7, 0.02), fixed=True, pos=[0, 0, 0.41]), box("b", place={"on": "table"}))  # fmt: skip
    (fix,) = fix_of(value)
    assert fix["move"] == "b" and "at" not in fix and "without its place" in fix["text"]
    assert fix["by"][2] == 0.02 and fix_of(carried_out(value, fix)) == []


def test_a_place_on_a_support_that_lies_on_its_side_is_left_for_a_pos():
    support = table(pos=[0, 0, 0.5], quat=[math.sqrt(0.5), 0, math.sqrt(0.5), 0])
    value = wide(support, box("a", fixed=True, pos=[0, 0, 1.05]), box("b", place={"on": "table", "at": [0, 0.08]}))  # fmt: skip
    (fix,) = fix_of(value)
    assert fix["move"] == "b" and fix["by"][2] == 0 and "at" not in fix
    assert "without its place" in fix["text"] and fix_of(carried_out(value, fix)) == []


def test_what_has_no_way_out_is_said_to_have_none():
    # It fills the world: nowhere to go.
    value = wide(box("a", (2.9, 2.9, 1.9), pos=[0, 0, 0.95]), box("b", (2.9, 2.9, 0.5), pos=[0, 0, 1.6]))  # fmt: skip
    (fix,) = fix_of(value)
    assert "move" not in fix and "no way of up to 0.5 m" in fix["text"]
    assert set(fix) == {"a", "b", "depth", "text"}
    # There is room, and it is too far away.
    value = wide(box("a", (2, 2, 1.2), fixed=True, pos=[0, 0, 0.6]), box("b", pos=[0, 0, 0.6]), world={"size": [5, 5, 4]})  # fmt: skip
    (fix,) = fix_of(value)
    assert "move" not in fix


def test_two_links_of_one_asset_are_not_moved_apart(store):  # noqa: F811
    record = tray(store)
    record["joints"][0]["origin"] = [0.15, 0, 0.08]
    del record["contact_free"]
    value = wide(assets=[{"name": "it", "asset": kept(store, record), "pos": [0, 0, 0]}])  # fmt: skip
    (fix,) = fix_of(value, store)
    assert fix["links"] == ["body", "flap"] and "move" not in fix
    assert "--free body:flap" in fix["text"]


def test_each_two_things_are_told_once_and_so_many(monkeypatch):
    legs = {"name": "stool", "pos": [0, 0, 0.09], "geoms": [{"type": "box", "size": [0.04, 0.04, 0.1], "pos": [x, 0, 0]} for x in (-0.1, 0.1)]}  # fmt: skip
    value = wide(box("base", (0.5, 0.5, 0.05), fixed=True, pos=[0, 0, 0.025]), legs, box("a", pos=[1, 0, 0.05]), box("b", pos=[1.05, 0, 0.05]))  # fmt: skip
    assert [(f["a"], f["b"]) for f in fix_of(value)] == [("a_0", "b_0"), ("base_0", "stool_0")]  # fmt: skip
    monkeypatch.setattr(layout, "LISTED", 1)
    assert len(fix_of(value)) == 1
    assert fix_of(value, over=0.06) == []


# ---------------------------------------------------------------------------
# Scattering


def test_things_are_scattered_on_a_support_and_stay_on_it():
    support = table(quat=[math.cos(0.4), 0, 0, math.sin(0.4)])
    names = [f"b{i}" for i in range(8)]
    value = template(support, *map(box, names), cup(place={"on": "b0"}), scatter=[{"name": n, "on": "table", "clearance": 0.02} for n in names])  # fmt: skip
    seen = set()
    for k in range(5):
        made, _, said = drawn(value, 3, k)
        assert "variants" not in made and set(said["placed"]) == set(names)
        there = solids(made)
        floor = there["table"].shapes
        for n in names:
            assert layout.supported(layout._feet(there[n].shapes), floor)
            seen.add(tuple(named(made, n)["place"]["at"]))
            for other in names:
                if other != n:
                    assert layout._deepest(there[n].shapes, there[other].shapes, 0.02).max() <= -0.02  # fmt: skip
        assert layout.supported(layout._feet(there["cup"].shapes), there["b0"].shapes)
    assert len(seen) == 40


def test_a_thing_is_scattered_in_a_region_in_a_tray_with_what_is_on_it(store):  # noqa: F811
    value = scene(store)
    value["bodies"][1] = box("dish", (0.06, 0.06, 0.02))
    value["bodies"].append(cup("egg", place={"on": "dish"}))
    value["assets"][0].pop("place")
    # The dish before the tray it is in, in the block; the tray is stood first all the same.
    value["variants"] = {"scatter": [{"name": "dish", "in": "tray", "part": "body", "region": [[-0.1, 0], [0.1, 0.1]], "yaw": [0, 0.1]}, {"name": "tray", "on": "table", "yaw": [0.5, 0.5]}]}  # fmt: skip
    for k in range(4):
        made, whole, _ = drawn(value, 0, k, store)
        place = named(made, "dish")["place"]
        assert -0.1 <= place["at"][0] <= 0.1 and 0 <= place["at"][1] <= 0.1 and 0 <= place["yaw"] <= 0.1  # fmt: skip
        assert place["part"] == "body" and named(made, "tray")["place"]["yaw"] == 0.5
        assert math.isclose(next(b for b in whole.bodies if b["name"] == "egg")["pos"][2], 0.4 + 0.01 + 0.02 + 0.04, abs_tol=1e-6)  # fmt: skip


def test_a_thing_is_scattered_on_the_ground_and_in_the_air():
    value = template(box("a"), box("b", (0.3, 0.05, 0.05)), box("c", (0.3, 0.05, 0.05), quat=[0, 1, 0, 0]),
                     scatter=[{"name": "a", "on": "world"}, {"name": "b", "box": [[-1, -1, 0.5], [1, 1, 1.5]], "turn": "any"}, {"name": "c", "box": [[0, 0, 1], [0, 0, 1]], "yaw": [0.2, 0.2]}])  # fmt: skip
    ups = []
    for k in range(30):
        made, whole, _ = drawn(value, 1, k)
        a, b, c = whole.bodies
        assert a["pos"][2] == 0.05 and "place" not in made["bodies"][1]
        assert 0.5 <= b["pos"][2] <= 1.5 and math.isclose(np.linalg.norm(b["quat"]), 1)
        ups.append(np.array(spec._matrix(b["quat"]))[2, 0])
        assert np.allclose(c["quat"], [0, math.cos(0.1), math.sin(0.1), 0])
    # Its long side points everywhere, up as well as along the ground.
    assert min(ups) < -0.5 and max(ups) > 0.5


@pytest.mark.parametrize(
    "bodies, scatter, why",
    [
        ([box("a", (1.2, 0.1, 0.1))], {"name": "a", "on": "table"}, "a fits nowhere on table in 100 tries: .*partly off table"),
        ([box("a")], {"name": "a", "on": "table", "region": [[0.6, 0.6], [0.7, 0.7]]}, "100 beside table"),
        ([box("a"), box("b", (0.9, 0.7, 0.3), pos=[0, 0, 0.55])], {"name": "a", "on": "table"}, r"\d+ in or too near to b"),
        ([box("a")], {"name": "a", "box": [[1.48, 0, 1], [1.49, 0, 1]]}, "a fits nowhere in its box in 100 tries: 100 outside the world"),
        ([box("a")], {"name": "a", "on": "world", "region": [[2, 2], [3, 3]]}, "nowhere on world in 100 tries: 100 outside the world"),
        ([box("a"), box("low", (0.2, 0.2, 0.02), pos=[0, 0, 0.41])], {"name": "a", "in": "low"}, "100 not inside low"),
        ([box("a", (0.1, 0.1, 1.55))], {"name": "a", "on": "table"}, "nowhere on table"),
    ],
)  # fmt: skip
def test_what_fits_nowhere_is_named_with_what_was_in_the_way(bodies, scatter, why):
    if "1.55" in str(bodies):
        why += ".*outside the world"
        bodies[0]["geoms"][0]["size"][2] = 1.61
    with pytest.raises(SpecError, match="variant 0: none of 1 draws is a scene; 1 of them: .*" + why):  # fmt: skip
        drawn(template(table(), *bodies, scatter=[scatter], tries=1))


def test_a_clearance_is_kept_beyond_a_centimetre():
    # 0.1 wide each on a strip of 0.5: with 0.2 between them there is one arrangement or so, with 0.35 none.
    strip = box("strip", (0.5, 0.1, 0.1), fixed=True, pos=[0, 0, 0.05])
    want = lambda c: [{"name": n, "on": "strip", "yaw": [0, 0], "region": [[-0.25, 0], [0.25, 0]], "clearance": c} for n in "ab"]  # noqa: E731  # fmt: skip
    made, whole, _ = drawn(template(strip, box("a"), box("b"), scatter=want(0.2)))
    assert abs(whole.bodies[1]["pos"][0] - whole.bodies[2]["pos"][0]) >= 0.3
    # Two cubes 0.12 apart are farther than 0.1, though the balls around them are not.
    alone = [{"name": "a", "box": [[0.22, 0, 1], [0.22, 0, 1]], "yaw": [0, 0], "clearance": 0.1}]  # fmt: skip
    assert drawn(template(box("a"), box("b", pos=[0, 0, 1]), scatter=alone))[2]["draws"] == 1  # fmt: skip
    alone[0]["clearance"] = 0.13
    with pytest.raises(SpecError, match="100 in or too near to b"):
        drawn(template(box("a"), box("b", pos=[0, 0, 1]), scatter=alone, tries=1))
    with pytest.raises(SpecError, match="b fits nowhere|a fits nowhere"):
        drawn(template(strip, box("a"), box("b"), scatter=want(0.35)))


# ---------------------------------------------------------------------------
# The block


def test_values_are_drawn_where_the_block_says():
    value = template(
        box("table", (1, 0.8, 0.4), fixed=True, place={"on": "world"}), cup(place={"on": "table"}), box("a", place={"on": "table", "at": [0.3, 0]}),
        dims=[
            {"at": "bodies/table/geoms/0/size/2", "uniform": [0.3, 0.5]},
            {"at": ["bodies/cup/geoms/0/friction", "ground/friction"], "uniform": [0.2, 0.9]},
            {"at": "bodies/cup/geoms/0/rgba", "choice": [[1, 0, 0, 1], [0, 1, 0, 1]]},
            {"at": "bodies/a/scale", "choice": [0.5, 2]},
            {"at": "bodies/a/geoms/0/mass", "uniform": [0.1, 0.2]},
            {"at": "cameras/front/pos", "uniform": [[0.9, 0, 1], [1.1, 0, 1]]},
            {"at": "cameras/front/size/0", "integer": [320, 322]},
            {"at": "lights/0/rgb", "uniform": [[0, 0, 0], [1, 1, 1]]},
            {"at": "world/gravity", "choice": [[0, 0, -9.81], [0, 0, -1.62]]},
        ],
        cameras=[{"name": "front", "pos": [1, 0, 1], "look_at": [0, 0, 0], "size": [640, 480]}],
        lights=[{"name": "lamp", "pos": [0, 0, 1.9], "look_at": [0, 0, 0]}],
    )  # fmt: skip
    before = copy.deepcopy(value)
    made = [drawn(value, 0, k) for k in range(20)]
    assert value == before
    for one, whole, said in made:
        t, c, a = whole.bodies
        height = t["geoms"][0]["size"][2]
        assert 0.3 <= height <= 0.5 and math.isclose(t["pos"][2], height / 2)
        # What stands on the table goes up and down with it.
        assert math.isclose(c["pos"][2], height + 0.04)
        assert c["geoms"][0]["friction"] == whole.spec["ground"]["friction"]
        assert 0.2 <= c["geoms"][0]["friction"] <= 0.9
        assert a["geoms"][0]["size"][0] in (0.05, 0.2) and 0.1 <= a["geoms"][0]["mass"] <= 0.2  # fmt: skip
        assert whole.cameras[0]["size"][0] in (320, 321, 322)
        assert said["draws"] == 1 and len(said["drawn"]) == 9
        assert said["drawn"][1] == {"at": ["bodies/cup/geoms/0/friction", "ground/friction"], "value": c["geoms"][0]["friction"]}  # fmt: skip
        assert validate(one).spec == whole.spec
    for pick, n in (
        (lambda w: w.cameras[0]["size"][0], 3),
        (lambda w: tuple(w.bodies[1]["geoms"][0]["rgba"]), 2),
        (lambda w: w.spec["world"]["gravity"][2], 2),
        (lambda w: w.cameras[0]["pos"][0], 20),
        (lambda w: tuple(w.lights[0]["rgb"]), 20),
    ):
        assert len({pick(w) for _, w, _ in made}) == n


def test_a_variant_is_a_function_of_the_seed_and_its_number():
    a, b = box("a", fixed=True, pos=[1, 1, 0.05]), box("b")
    dims = [{"at": "bodies/a/geoms/0/friction", "uniform": [0, 1]}]
    value = template(a, b, dims=dims, scatter=[{"name": "b", "on": "world"}])
    same = [variants.text_of(drawn(value, 5, k)[0]) for k in (2, 0, 2)]
    assert same[0] == same[2] != same[1]
    assert variants.text_of(drawn(value, 6, 2)[0]) != same[0]
    ways = lambda seed, k: drawn(value, seed, k)[2]["placed"]["b"]["place"]["at"]  # noqa: E731  # fmt: skip
    assert len({tuple(ways(*at)) for at in ((5, 2), (6, 2), (5, 3))}) == 3
    # One dimension more leaves what the others draw as it was.
    more = copy.deepcopy(value)
    more["variants"]["set"].insert(0, {"at": "bodies/a/geoms/0/rgba", "choice": [[1, 0, 0, 1]]})  # fmt: skip
    one, two = drawn(value, 5, 2)[0], drawn(more, 5, 2)[0]
    assert one["bodies"][1] == two["bodies"][1]
    assert one["bodies"][0]["geoms"][0]["friction"] == two["bodies"][0]["geoms"][0]["friction"]  # fmt: skip
    # What is drawn does not go by the interpreter or the machine: these are kept.
    draw = variants.stream(5, 2, 0, "set", "x")
    assert [draw(), draw()] == [0.3097958919261341, 0.5735306783359222]


def test_a_draw_that_is_no_scene_is_drawn_anew():
    # Half the offsets put the box into the pillar.
    pillar = box("pillar", fixed=True, pos=[0, 0, 0.05])
    dims = [{"at": "bodies/a/pos/0", "uniform": [0, 0.2]}]
    value = template(pillar, box("a", pos=[0, 0, 0.05]), dims=dims)
    took = [drawn(value, 0, k) for k in range(12)]
    assert {m["bodies"][1]["pos"][0] >= 0.099 for m, _, _ in took} == {True}
    assert max(s["draws"] for _, _, s in took) > 1
    value["variants"]["set"][0]["uniform"] = [0, 0.05]
    value["variants"]["tries"] = 3
    with pytest.raises(SpecError, match="none of 3 draws is a scene; 3 of them: pillar_0 and a_0 are in each other"):  # fmt: skip
        drawn(value)
    # Out of the world is a refusal of the spec's, and drawn anew as well.
    value["variants"] = {"set": [{"at": "bodies/a/pos/0", "uniform": [1.3, 1.6]}]}
    assert all(drawn(value, 0, k)[0]["bodies"][1]["pos"][0] <= 1.45 for k in range(8))


def edit(**block):
    return template(table(), box("a", pos=[0, 0, 0.45]), box("b"), **{"scatter": [{"name": "b", "on": "table"}], **block})  # fmt: skip


@pytest.mark.parametrize(
    "value, why",
    [
        ({**edit(), "version": 1}, "of version 2"),
        ([], "of version 2"),
        (wide(table()), "variants must be an object"),
        (wide(table(), variants={}), "draws nothing"),
        (wide(table(), variants={"seed": 1}), "unknown key 'seed'"),
        (edit(tries=0), "variants.tries must be a whole number"),
        (edit(tries=True), "variants.tries must be a whole number"),
        (edit(dims=[{"at": "bodies/a/pos"}]), "needs one of uniform, integer, choice"),
        (edit(dims=[{"at": "bodies/a/pos", "uniform": [0, 1], "choice": [1]}]), "needs one of uniform"),
        (edit(dims=[{"at": [], "choice": [1]}]), "must be a way"),
        (edit(dims=[{"at": 5, "choice": [1]}]), "must be a way"),
        (edit(dims=[{"at": "bodies/a/fixed", "choice": []}]), "choice must be a list of 1 to 256"),
        (edit(dims=[{"at": "bodies/a/pos/0", "uniform": [1, 0]}]), "is empty: 1 is not up to 0"),
        (edit(dims=[{"at": "bodies/a/pos/0", "uniform": 1}]), "the lowest and the highest"),
        (edit(dims=[{"at": "bodies/a/pos/0", "uniform": [0, "1"]}]), "must be a number"),
        (edit(dims=[{"at": "bodies/a/pos", "uniform": [[0, 0, 1], [1, 1]]}]), "must be a list of 3 numbers"),
        (edit(dims=[{"at": "bodies/a/pos", "uniform": [0, [1, 1]]}]), "1 to 16 numbers"),
        (edit(dims=[{"at": "bodies/a/pos", "uniform": [[0, 2], [1, 1]]}]), "is empty: 2 is not up to 1"),
        (edit(dims=[{"at": "bodies/a/pos/0", "integer": [0, 1.0]}]), r"integer\[1\] must be a whole number"),
        (edit(dims=[{"at": "bodies/a/pos/0", "integer": [2, 1]}]), "is empty"),
        (edit(dims=[{"at": "bodies/a/pos/0", "integer": 2}]), "first and the last"),
        (edit(dims=[{"at": "bodies/a/pos/0", "choice": [0]}, {"at": ["bodies/a/pos/0"], "choice": [0]}]), "bodies/a/pos/0 twice"),
        (edit(dims=[{"at": f"bodies/a/pos/{i}", "choice": [0]} for i in range(65)]), "at most 64 dimensions"),
        (edit(dims=[{"at": "bodies/a/name", "choice": ["c"]}]), "no way to a value"),
        (edit(dims=[{"at": "version", "choice": [1]}]), "no way to a value"),
        (edit(dims=[{"at": "bodies//pos", "choice": [1]}]), "no way to a value"),
        (edit(dims=[{"at": "variants/tries", "choice": [1]}]), "no way to a value"),
        (edit(dims=[{"at": "bodies/c/pos", "choice": [1]}]), "there is no 'c'"),
        (edit(dims=[{"at": "bodies/9/pos", "choice": [1]}]), "there is no '9'"),
        (edit(dims=[{"at": "bodies/a/colour/0", "choice": [1]}]), "there is no 'colour'"),
        (edit(dims=[{"at": "bodies/a/pos/0/x", "choice": [1]}]), "there is no 'x'"),
        (edit(dims=[{"at": "bodies/a/colour", "choice": [1]}]), "20 of them: .*unknown key 'colour'"),
        (edit(dims=[{"at": "bodies/a/scale", "choice": [0]}]), "scale of a must be in"),
        (edit(scatter=[{"name": "b"}]), "needs one of on, in and box"),
        (edit(scatter=[{"name": "b", "on": "table", "in": "a"}]), "needs one of on, in and box"),
        (edit(scatter=[{"name": "b", "in": "world"}]), "which has no inside"),
        (edit(scatter=[{"name": "b", "on": "table", "yaw": [0, 7]}]), "two numbers in"),
        (edit(scatter=[{"name": "b", "on": "table", "yaw": [[0], [1]]}]), "two numbers in"),
        (edit(scatter=[{"name": "b", "on": "table", "turn": "any"}]), "turn is for a box"),
        (edit(scatter=[{"name": "b", "on": "table", "region": [[0, 0, 0], [1, 1, 1]]}]), "each x and y"),
        (edit(scatter=[{"name": "b", "on": "table", "clearance": -1}]), "clearance must be in"),
        (edit(scatter=[{"name": "b", "box": [[0, 0], [1, 1]]}]), "each x, y and z"),
        (edit(scatter=[{"name": "b", "box": [[0, 0, 1], [1, 1, 1]], "region": [[0, 0], [1, 1]]}]), "no part and no region"),
        (edit(scatter=[{"name": "b", "box": [[0, 0, 1], [1, 1, 1]], "turn": "up"}]), 'turn is "any"'),
        (edit(scatter=[{"name": "b", "box": [[0, 0, 1], [1, 1, 1]], "turn": "any", "yaw": [0, 1]}]), 'turn is "any"'),
        (edit(scatter=[{"name": "b", "on": "table"}] * 2), "scatter has b twice"),
        (edit(scatter=[{"name": "b", "on": "table"}, {"name": "c", "on": "table"}]), r"scatter\[1\].name is no thing"),
        (edit(scatter=[{"name": "a", "on": "table"}]), r"bodies\[1\] gives a pos or a place"),
        (edit(scatter=[{"name": "b", "on": "lamp"}]), "goes in a circle: b"),
        (edit(scatter=[{"name": "b", "on": "b"}]), "goes in a circle: b"),
    ],
)  # fmt: skip
def test_a_block_is_refused_for_each_thing_wrong_with_it(value, why):
    with pytest.raises(SpecError, match=why):
        drawn(value)


def test_a_spec_with_variants_is_no_scene():
    with pytest.raises(SpecError, match="draw them first"):
        validate(edit())
    with pytest.raises(SpecError, match="unknown key 'variants'"):
        validate({**wide(table()), "version": 1, "variants": {}})


def test_a_thing_is_made_as_many_times_as_large(store):  # noqa: F811
    record = tray(store, prior={"mass": [1, 2], "size": [[0.1, 0.1, 0.05], [0.6, 0.6, 0.6]]})  # fmt: skip
    record["joints"].append({"name": "way", "parent": "body", "child": "knob", "type": "slide", "axis": [0, 1, 0], "origin": [0, 0.2, 0.05], "range": [0, 0.1], "rest": 0.05})  # fmt: skip
    record["links"].append({"name": "knob", "geoms": [{"type": "sphere", "radius": 0.01, "density": 300}]})  # fmt: skip
    thing = {"name": "tray", "asset": kept(store, record), "pos": [0, 0, 0], "joints": {"way": 0.02, "hinge": 0.5}}  # fmt: skip
    value = wide(assets=[thing], variants={"set": [{"at": "assets/tray/scale", "choice": [2]}]})  # fmt: skip
    made, whole, _ = drawn(value, kept_in=store)
    assert "asset" not in made["assets"][0]
    old = validate(wide(assets=[copy.deepcopy(thing)]), store).assets[0]
    new = whole.assets[0]
    for a, b in zip(spec.boxes_of(old), spec.boxes_of(new)):
        assert np.allclose(np.array(a[1:]) * 2, b[1:], atol=1e-6)
    for a, b in zip(old["spec"]["links"], new["spec"]["links"]):
        assert [g["friction"] for g in a["geoms"]] == [g["friction"] for g in b["geoms"]]  # fmt: skip
        assert np.allclose([np.multiply(v["points"], 2) for v in a["visuals"]], [v["points"] for v in b["visuals"]], atol=1e-6)  # fmt: skip
    body = [t["spec"]["links"][0]["inertial"] for t in (old, new)]
    assert body[1]["mass"] == body[0]["mass"] * 8 and np.allclose(body[1]["pos"], [0, 0, 0.06])  # fmt: skip
    assert np.allclose(body[1]["inertia"], np.array(body[0]["inertia"]) * 32)
    assert new["spec"]["links"][1]["geoms"][0]["mass"] == 0.05 * 8
    assert new["spec"]["links"][2]["geoms"][0]["density"] == 300
    hinge, way = new["spec"]["joints"]
    assert hinge["range"] == [-1, 1] and hinge["rest"] == 0.5 and np.allclose(hinge["origin"], [0.42, 0, 0.16])  # fmt: skip
    assert way["range"] == [0, 0.2] and way["rest"] == 0.04
    assert new["spec"]["prior"] == {"mass": [8, 16], "size": [[0.2, 0.2, 0.1], [1.2, 1.2, 1.2]]}  # fmt: skip
    with pytest.raises(SpecError, match="no store was named"):
        drawn(value)


def test_a_choice_among_assets_is_by_their_digests(store):  # noqa: F811
    crates = [kept(store, one_box(store, size=s)) for s in ((0.2, 0.2, 0.1), (0.1, 0.1, 0.3))]  # fmt: skip
    value = wide(table(), assets=[{"name": "it", "asset": crates[0]}],
                 variants={"set": [{"at": "assets/it/asset", "choice": crates}], "scatter": [{"name": "it", "on": "table"}]})  # fmt: skip
    got = {made["assets"][0]["asset"]: whole for made, whole, _ in (drawn(value, 0, k, store) for k in range(8))}  # fmt: skip
    assert set(got) == set(crates)
    for digest, whole in got.items():
        assert digest in whole.files and set(crates) - {digest} - set(whole.files)
        assert math.isclose(whole.assets[0]["pos"][2], 0.4, abs_tol=1e-6)


def test_the_robot_is_scattered_too(store):  # noqa: F811
    value = with_robot(store)
    value["robot"].pop("pos")
    value["variants"] = {"scatter": [{"name": "arm", "on": "world", "region": [[-1.2, -1], [-0.8, 1]]}]}  # fmt: skip
    made, whole, _ = drawn(value, kept_in=store)
    assert made["robot"]["place"]["on"] == "world" and -1.2 <= whole.robot["pos"][0] <= -0.8  # fmt: skip


# ---------------------------------------------------------------------------
# The command


def ran(tmp_path, value, *options, out="out"):
    (tmp_path / "t.json").write_text(json.dumps(value) if not isinstance(value, str) else value)  # fmt: skip
    return variants.main(["--spec", str(tmp_path / "t.json"), "--out", str(tmp_path / out), *options])  # fmt: skip


def test_the_command_writes_the_variants_and_an_index(tmp_path, capsys, store):  # noqa: F811
    value = edit(dims=[{"at": "bodies/a/fixed", "choice": [True, False]}])
    assert ran(tmp_path, value, "--count", "4", "--seed", "9", "--timeout", "60") == 0
    out = tmp_path / "out"
    assert capsys.readouterr().out.strip() == str(out / "index.json")
    index = json.loads((out / "index.json").read_text())
    raw = (tmp_path / "t.json").read_bytes()
    assert (out / "template.json").read_bytes() == raw
    assert index["template"] == {"file": "template.json", "sha256": hashlib.sha256(raw).hexdigest()}  # fmt: skip
    assert (index["format"], index["name"], index["seed"]) == (1, "desk", 9)
    assert sorted(p.name for p in (out / "specs").iterdir()) == [f"{k:05d}.json" for k in range(4)]  # fmt: skip
    for k, one in enumerate(index["variants"]):
        text = (out / one["file"]).read_bytes()
        assert one["index"] == k and one["sha256"] == hashlib.sha256(text).hexdigest()
        assert spec.load(text).spec == drawn(value, 9, k)[1].spec
        assert one["same_as"] is None and one["draws"] == 1 and set(one["placed"]) == {"b"}  # fmt: skip
    # Never over another set.
    assert ran(tmp_path, value) == 1 and "already exists" in capsys.readouterr().err


def test_equal_variants_are_said_to_be_equal(tmp_path):
    value = wide(table(), variants={"set": [{"at": "bodies/table/geoms/0/friction", "choice": [0.5, 1.0]}]})  # fmt: skip
    assert ran(tmp_path, value, "--count", "8") == 0
    listed = json.loads((tmp_path / "out" / "index.json").read_text())["variants"]
    first = [v for v in listed if v["same_as"] is None]
    assert len(first) == 2 and len({v["sha256"] for v in listed}) == 2
    for v in listed:
        if v["same_as"] is not None:
            assert listed[v["same_as"]]["same_as"] is None
            assert v["same_as"] < v["index"] and listed[v["same_as"]]["sha256"] == v["sha256"]  # fmt: skip


def test_the_command_refuses_and_writes_nothing(tmp_path, capsys, monkeypatch):
    why = lambda: capsys.readouterr().err.strip().splitlines()[-1]  # noqa: E731
    never = edit(scatter=[{"name": "b", "on": "table", "region": [[1, 1], [1, 1]]}], tries=2)  # fmt: skip
    assert ran(tmp_path, never) == 4 and why().startswith("scenes.variants: variant 0: none of 2")  # fmt: skip
    assert ran(tmp_path, "{") == 4 and "not JSON" in why()
    assert ran(tmp_path, edit(), "--count", "0") == 4 and "--count must be" in why()
    assert ran(tmp_path, edit(), "--seed", "-1") == 4 and "--seed must be" in why()
    assert ran(tmp_path, edit(), "--timeout", "0") == 1 and "--timeout" in why()
    assert variants.main(["--spec", str(tmp_path / "none"), "--out", str(tmp_path / "out")]) == 1  # fmt: skip
    capsys.readouterr()
    monkeypatch.setattr(variants, "SPEC_BYTES", len(json.dumps(edit())))
    assert ran(tmp_path, edit()) == 4 and "variant 0 is" in why()
    monkeypatch.setattr(variants, "SPEC_BYTES", 100)
    assert ran(tmp_path, edit()) == 4 and "over the 100 bytes" in why()
    assert not (tmp_path / "out").exists()


# ---------------------------------------------------------------------------
# Lights, and shapes that are shared


def lit(**more) -> dict:
    lamp = {"name": "lamp", "pos": [0, 0, 1.5], "look_at": [0, 1.5, 1.5], "rgb": [1, 0.5, 0], **more}  # fmt: skip
    return wide(table(), lights=[lamp])


def test_a_light_is_written_and_read_back():
    text = to_mjcf(validate(lit(parallel=True, shadow=False)))
    assert '<light name="lamp" pos="0.0 0.0 1.5" dir="0.0 1.0 0.0" directional="true" castshadow="false" diffuse="1.0 0.5 0.0"/>' in text  # fmt: skip
    assert read_scene(text)[1]["cameras"] == []
    assert "<light" not in to_mjcf(validate(wide(table())))
    line = next(v for v in text.splitlines() if "<light" in v)
    for wrong, why in (
        (text.replace('name="lamp"', 'name="Lamp"'), "a light's name"),
        (text.replace('directional="true"', 'directional="yes"'), "neither parallel nor not"),
        (text.replace('dir="0.0 1.0 0.0"', 'dir="0.0 1.0"'), "a light's dir"),
        (text.replace('diffuse="', 'texture="x" diffuse="'), "<light> has attributes"),
        (text.replace(line, f"{line}\n{line}"), "two of one name"),
        (text.replace(line, "\n".join(line.replace("lamp", f"l{i}") for i in range(9))), "too many lights"),
    ):  # fmt: skip
        assert wrong != text
        with pytest.raises(SceneError, match=why):
            read_scene(wrong)


@pytest.mark.parametrize(
    "value, why",
    [
        (lit(look_at=[0, 0, 1.5]), "where the light is"),
        (lit(shadow=1), "shadow must be true or false"),
        (lit(rgb=[2, 0, 0]), r"rgb\[0\] must be in"),
        (lit(name="pi_lamp"), "the environment's own"),
        ({**lit(), "lights": {}}, "at most 8 lights"),
        ({**lit(), "lights": lit()["lights"] * 9}, "at most 8 lights"),
        ({**lit(), "lights": lit()["lights"] * 2}, "a name twice"),
        ({**lit(), "version": 1}, "unknown key 'lights'"),
    ],
)
def test_a_light_is_refused(value, why):
    with pytest.raises(SpecError, match=why):
        validate(value)


def test_the_things_of_a_scene_share_their_shapes(store, monkeypatch):  # noqa: F811
    digest = kept(store, tray(store))
    trays = [{"name": f"t{i}", "asset": digest, "pos": [i - 1, 0, 0]} for i in range(3)]
    whole = validate(wide(assets=trays), store)
    a, b, _ = (t["spec"]["links"][0] for t in whole.assets)
    assert a["visuals"][0]["faces"] is b["visuals"][0]["faces"]
    assert a["geoms"][0]["points"] is b["geoms"][0]["points"]
    assert store.shapes is None and store.triangles == store.hulls == 0
    n = len(a["visuals"][0]["faces"])
    monkeypatch.setattr(asset_record, "SCENE_TRIANGLES", n)
    validate(wide(assets=trays), store)
    monkeypatch.setattr(asset_record, "SCENE_TRIANGLES", n - 1)
    with pytest.raises(SpecError, match=f"over {n - 1} triangles together"):
        validate(wide(assets=trays), store)
    monkeypatch.undo()
    monkeypatch.setattr(spec, "MAX_SHAPES", 8)
    with pytest.raises(SpecError, match="over 8 shapes that collide"):
        validate(wide(assets=trays), store)


# ---------------------------------------------------------------------------
# The simulator's opinion


@pytest.fixture
def audit():
    pytest.importorskip("mujoco")
    from pi_embodied_services.scenes import audit

    return audit.audit


def test_the_overlaps_are_the_audits(audit, store):  # noqa: F811
    value = with_robot(store)
    value["bodies"] += [box("a", pos=[0.3, 0.3, 0.44]), cup("c", pos=[0.33, 0.3, 0.43]), box("d", fixed=True, pos=[-1, 0, 0.12], quat=[0.9238795, 0.3826834, 0, 0])]  # fmt: skip
    whole = validate(value, store)
    solid = [layout.solid(t, w) for w, t in layout.things_of(whole)]
    ours = {(solid[o.a].labels[o.i], solid[o.b].labels[o.j]): o.depth for o in layout.overlapping(solid, 1e-3)}  # fmt: skip
    theirs = {(p["a"], p["b"]): p["depth"] for p in audit(to_mjcf(whole), 0.002)["start"]["penetrations"]}  # fmt: skip
    assert len(ours) >= 4 and ours.keys() == theirs.keys()
    for pair, depth in ours.items():
        assert math.isclose(depth, theirs[pair], abs_tol=1e-6)


def test_drawn_scenes_pass_the_audit_and_stand_still(audit, store):  # noqa: F811
    value = scene(store)
    value["bodies"][1].pop("place")
    value["assets"][0].pop("place")
    value["bodies"] += [box(f"b{i}") for i in range(4)]
    value["lights"] = lit()["lights"]
    value["variants"] = {
        "set": [{"at": "assets/tray/scale", "uniform": [0.8, 1.1]}, {"at": "bodies/table/geoms/0/friction", "uniform": [0.5, 1]}],
        "scatter": [{"name": "tray", "on": "table"}, {"name": "cup", "in": "tray"}, *({"name": f"b{i}", "on": "table"} for i in range(4))],
    }  # fmt: skip
    for k in range(4):
        report = audit(to_mjcf(drawn(value, 0, k, store)[1]))
        assert report["passed"], report["reasons"]
        moved = {**report["bodies"], **report["assets"]}
        assert max(m["moved"] for m in moved.values()) < 5e-3


def test_the_job_says_how_what_is_in_each_other_could_be_parted(audit, tmp_path):
    def account(value, out):
        (tmp_path / "s.json").write_text(json.dumps(value))
        assert job.main(["--spec", str(tmp_path / "s.json"), "--out", str(tmp_path / out)]) == 0  # fmt: skip
        return json.loads((tmp_path / out / "scene.json").read_text())

    value = wide(table(), cup(pos=[0, 0, 0.42]))
    got = account(value, "a")
    (fix,) = got["audit"]["start"]["fixes"]
    assert not got["passed"] and fix["move"] == "cup"
    # Nothing was changed by it, and what is carried out passes and has none.
    assert json.loads((tmp_path / "a" / "spec.json").read_text()) == value
    after = account(carried_out(value, fix), "b")
    assert after["passed"] and "fixes" not in after["audit"]["start"]
    # An overlap under the tolerance is none.
    value["bodies"][1]["pos"][2] = 0.4395
    assert "fixes" not in account(value, "c")["audit"]["start"]
