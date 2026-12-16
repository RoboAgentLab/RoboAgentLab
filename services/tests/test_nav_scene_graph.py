"""The scene graph of the navigation robot (obs/gt_scene_graph): the objects an episode has seen."""

import pytest

from pi_embodied_services.robots.nav_sim.scene_graph import SceneGraph

pytest.importorskip("gymnasium")

from pi_embodied_services.robots.nav_sim import env_server as ns  # noqa: E402
from tests.test_nav_sim import Thor, facade, nav, place  # noqa: E402


def obj(oid, kind, pixels=500, right=0.0, ahead=1.0, height=0.5, parents=()):
    return {
        "id": oid,
        "type": kind,
        "pixels": pixels,
        "right": right,
        "ahead": ahead,
        "height": height,
        "parents": list(parents),
    }


def test_objects_are_named_by_type_in_the_order_seen_and_keep_their_names():
    g = SceneGraph()
    now = g.observe(
        0, [obj("m|1", "Mug"), obj("t|1", "DiningTable"), obj("m|2", "Mug", right=2.0)]
    )
    assert now == ["DiningTable_1", "Mug_1", "Mug_2"] and len(g) == 3
    # Seen again from elsewhere: the same name, the new position; a new mug gets the next number.
    now = g.observe(3, [obj("m|2", "Mug", right=2.5, pixels=200), obj("m|3", "Mug")])
    assert now == ["Mug_2", "Mug_3"]
    v = g.view()
    assert [o["name"] for o in v["objects"]] == [
        "DiningTable_1",
        "Mug_1",
        "Mug_2",
        "Mug_3",
    ]
    mug2 = v["objects"][2]
    assert (mug2["right"], mug2["first_seen"], mug2["last_seen"], mug2["in_view"]) == (
        2.5,
        0,
        3,
        True,
    )
    assert v["objects"][1]["in_view"] is False and v["objects"][1]["last_seen"] == 0
    assert v["types"] == {"DiningTable": 1, "Mug": 3} and v["step"] == 3
    assert set(v["objects"][0]) == {
        "name",
        "type",
        "right",
        "ahead",
        "height",
        "first_seen",
        "last_seen",
        "in_view",
    }
    # Ten of a type sort by number, not by text.
    many = SceneGraph()
    many.observe(0, [obj(f"b|{i}", "Book") for i in range(11)])
    assert [o["name"] for o in many.view()["objects"]][-2:] == ["Book_10", "Book_11"]


def test_a_sliver_and_the_room_itself_are_not_seen():
    g = SceneGraph()
    assert (
        g.observe(0, [obj("m|1", "Mug", pixels=149), obj("f|1", "Floor", pixels=9000)])
        == []
    )
    assert len(g) == 0 and g.view()["objects"] == []
    assert g.observe(1, [obj("m|1", "Mug", pixels=150)]) == ["Mug_1"]
    assert g.view()["objects"][0]["first_seen"] == 1
    # The threshold and the skipped types are settings.
    loose = SceneGraph(min_pixels=1, skip=())
    assert loose.observe(0, [obj("f|1", "Floor", pixels=1)]) == ["Floor_1"]
    with pytest.raises(ValueError, match="min_pixels"):
        SceneGraph(min_pixels=0)


def test_relations_join_seen_objects_only():
    g = SceneGraph()
    g.observe(
        0,
        [obj("m|1", "Mug", parents=["t|1"]), obj("a|1", "Apple", parents=["fridge|1"])],
    )
    assert g.view()["relations"] == [], "neither parent has been seen"
    g.observe(
        1,
        [obj("t|1", "DiningTable", parents=["f|1"]), obj("f|1", "Floor", pixels=9000)],
    )
    assert g.view()["relations"] == [["Mug_1", "on", "DiningTable_1"]]
    # A later frame may change what an object rests on.
    g.observe(2, [obj("m|1", "Mug", parents=[])])
    assert g.view()["relations"] == []


def test_a_view_of_some_types():
    g = SceneGraph()
    g.observe(
        0,
        [
            obj("m|1", "Mug", parents=["t|1"]),
            obj("t|1", "DiningTable"),
            obj("tv|1", "Television"),
        ],
    )
    v = g.view(types=["mug", " Television "])
    assert [o["name"] for o in v["objects"]] == ["Mug_1", "Television_1"]
    # The relation's other end is named even when the filter leaves it out; the counts are the whole graph's.
    assert v["relations"] == [["Mug_1", "on", "DiningTable_1"]]
    assert v["types"] == {"DiningTable": 1, "Mug": 1, "Television": 1}
    assert g.view(types=[])["objects"] == [] and g.view(types=["Sofa"])["objects"] == []
    for bad in ("Mug", [1], [None]):
        with pytest.raises(ValueError, match="list of object type names"):
            g.view(types=bad)


# ---- the simulator's objects, and the server's graph ----


def test_the_simulator_gives_masks_only_when_asked_and_seen_objects_are_in_the_episodes_frame():
    plain = nav()
    plain.reset(seed=0)
    assert "renderInstanceSegmentation" not in plain._controller.init
    assert plain.seen_objects() == []
    env = nav(segmentation=True)
    assert env.seen_objects() == [], "no episode yet"
    env.reset(seed=0)
    assert env._controller.init["renderInstanceSegmentation"] is True
    # The start at (1, 2) heading along +x: the episode's ahead is the room's x, its right the room's -z.
    env.episode.start, env.episode.yaw = {"x": 1.0, "y": 0.9, "z": 2.0}, 90.0
    c = env._controller
    c.pos, c.yaw = {"x": 1.0, "y": 0.9, "z": 2.0}, 90.0
    env._event = c._event()
    seen = {o["type"]: o for o in env.seen_objects()}
    # The mug and the sofa are outside the heading's 45 degrees; the wall's mask is no object of the metadata.
    assert set(seen) == {"Television", "Floor"}
    tv = seen["Television"]
    assert (tv["id"], tv["parents"]) == ("Television|1", [])
    assert (round(tv["right"], 6), round(tv["ahead"], 6), tv["height"]) == (
        -0.5,
        1.5,
        1.1,
    )
    assert tv["pixels"] == 239
    # Facing the sofa from 1 m: what it rests on comes with it.
    c.pos, c.yaw = {"x": 0.5, "y": 0.9, "z": 0.25}, 90.0
    env._event = c._event()
    sofa = {o["type"]: o for o in env.seen_objects()}["Sofa"]
    assert (sofa["parents"], sofa["height"], sofa["pixels"]) == (["Floor|0"], 0.5, 600)


def graphed(**kw) -> ns.NavSimFacade:
    f = facade(scene_graph=True, width=64, height=48, **kw)
    place(f, 1.0, 1.0, 0.0)
    f._graph = ns.SceneGraph()
    f._see(None)
    return f


def test_the_servers_graph_grows_with_what_the_camera_shows():
    f = graphed()
    assert f.get_env_meta()["scene_graph"] is True
    assert f._has("scene_graph") is True and f._has("nav_map") is False
    # Heading +z from (1, 1): the mug at (0.5, 2.5) is in view, 1.58 m away: 240 pixels.
    first = f.scene_graph()
    assert [o["name"] for o in first["objects"]] == ["Mug_1"]
    assert first["relations"] == [] and first["step"] == 0
    mug = first["objects"][0]
    assert (round(mug["right"], 6), round(mug["ahead"], 6), mug["height"]) == (
        -0.5,
        1.5,
        0.45,
    )
    # Turning shows the sofa behind (the television, 2.1 m away, is too small to count); each action adds a
    # frame, whichever method made it.
    for _ in range(3):
        f.turn("right", 30)
    f.step(2)
    for _ in range(2):
        f.turn("right", 30)
    g = f.scene_graph()
    assert [o["name"] for o in g["objects"]] == ["Mug_1", "Sofa_1"]
    assert g["relations"] == [["Mug_1", "on", "Sofa_1"]]
    assert g["types"] == {"Mug": 1, "Sofa": 1} and g["step"] == 6
    by = {o["name"]: o for o in g["objects"]}
    assert by["Mug_1"]["in_view"] is False and by["Sofa_1"]["in_view"] is True
    assert (by["Mug_1"]["first_seen"], by["Mug_1"]["last_seen"]) == (0, 0)
    assert [o["name"] for o in f.scene_graph(types=["sofa"])["objects"]] == ["Sofa_1"]
    with pytest.raises(ValueError, match="list of object type names"):
        f.scene_graph(types="Sofa")
    # A reset starts the graph again, with the first frame in it.
    f.reset(seed=1)
    again = f.scene_graph()
    assert again["step"] == 0 and len(again["objects"]) <= 3
    assert all(o["first_seen"] == 0 for o in again["objects"])


def test_a_far_object_is_not_seen_until_it_is_near_enough():
    f = graphed()
    place(f, 0.0, 0.0, 45.0)
    f._graph = ns.SceneGraph()
    f._see(None)
    # The television at (2.5, 2.5) is 3.54 m away: 48 pixels, under the 150 that count.
    assert "Television" not in f.scene_graph()["types"]
    for _ in range(8):
        f.move_ahead(0.25)
    assert "Television" in f.scene_graph()["types"]


def test_a_run_without_the_graph_has_none_and_a_program_gets_it_only_with_it():
    f = facade(width=64, height=48)
    assert f.get_env_meta()["scene_graph"] is False and f._has("scene_graph") is False
    assert "renderInstanceSegmentation" not in Thor.made[-1].init
    with pytest.raises(ValueError, match="--nav-scene-graph"):
        f.scene_graph()

    def names(x):
        return [
            p["name"] if isinstance(p, dict) else p
            for p in x._rpc["code.api"](tier="low")["available"]
        ]

    assert "view_scene_graph" not in names(f) and "move_ahead" in names(f)
    g = graphed()
    assert "view_scene_graph" in names(g) and "view_map" not in names(g)
    both = facade(scene_graph=True, mapping=True, width=64, height=48)
    assert {"view_scene_graph", "view_map", "go_to"} <= set(names(both))
    assert both._map is not None and both._graph is not None


def test_the_command_line_asks_for_the_graph(monkeypatch):
    made = {}

    class Stop(Exception):
        pass

    def fake(**kw):
        made.update(kw)
        raise Stop

    monkeypatch.setattr(ns, "NavSimFacade", fake)
    for argv, want in ((["--scene-graph"], True), ([], False)):
        with pytest.raises(Stop):
            ns.main(argv)
        assert made["scene_graph"] is want
