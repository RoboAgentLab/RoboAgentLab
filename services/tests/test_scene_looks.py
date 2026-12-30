"""Textures and materials (``scenes/picture.py``, ``skin.py``) and rooms (``scenes/rooms.py``) of version 2's spec, and that
a spec without them compiles to the bytes it always did. The audit and the job run in MuJoCo and are skipped without it."""

from __future__ import annotations

import collections
import copy
import hashlib
import io
import json
import struct
import zlib

import numpy as np
import pytest

from pi_embodied_services.scenes import layout, mesh, picture, rooms, variants
from pi_embodied_services.scenes.asset_store import AssetStore
from pi_embodied_services.scenes.compile import (
    SceneError,
    read_scene,
    textures_of,
    to_mjcf,
    unpainted,
)
from pi_embodied_services.scenes.skin import skin
from pi_embodied_services.scenes.spec import SpecError, validate

RED = picture.png(2, 2, bytes([200, 0, 0] * 4))
BLUE = picture.png(3, 1, bytes([0, 0, 200] * 3))


@pytest.fixture
def store(tmp_path) -> AssetStore:
    return AssetStore(tmp_path / "store")


def sha(raw) -> str:
    return hashlib.sha256(raw if isinstance(raw, bytes) else raw.encode()).hexdigest()


# ---------------------------------------------------------------------------
# What was there before

TETRA = b"""v 0 0 0
v 0.1 0 0
v 0 0.1 0
v 0 0 0.1
f 1 3 2
f 1 2 4
f 1 4 3
f 2 3 4
"""


def old(store) -> dict:
    """A scene of version 2 with a mesh, a visual, a robot, a camera and a light, whose numbers need no rounding."""
    origin = {"scale": "unstated", "mass": "unstated", "friction": "unstated"}
    piece = store.put(TETRA)
    link = {"name": "body", "geoms": [{"type": "mesh", "mesh": piece, "friction": 0.5}], "visuals": [{"mesh": piece, "scale": [2, 2, 2]}]}  # fmt: skip
    thing = {"version": 2, "name": "thing", "mount": "standing", "origin": origin, "source": {"format": "urdf", "sha256": sha(b"")}, "links": [link], "joints": []}  # fmt: skip
    arm = {
        "version": 2, "name": "arm", "mount": "mounted", "origin": origin,
        "links": [{"name": "base", "geoms": [{"type": "box", "size": [0.1, 0.1, 0.1]}]}, {"name": "hand", "geoms": [{"type": "sphere", "radius": 0.05}]}],
        "joints": [{"name": "turn", "parent": "base", "child": "hand", "type": "hinge", "axis": [0, 0, 1], "origin": [0, 0, 0.25], "range": [-1, 1]}],
        "contact_free": [["base", "hand"]],
    }  # fmt: skip
    return {
        "version": 2, "name": "before", "world": {"size": [4, 4, 2]}, "ground": {"rgba": [0.5, 0.5, 0.5, 1]},
        "bodies": [{"name": "table", "fixed": True, "pos": [0, 0, 0.25], "geoms": [{"type": "box", "size": [0.5, 0.5, 0.5]}]}],
        "assets": [{"name": "thing", "asset": store.put(json.dumps(thing).encode()), "pos": [0, 0, 0.75]}],
        "robot": {"name": "arm", "asset": store.put(json.dumps(arm).encode()), "pos": [1, 0, 0.5]},
        "cameras": [{"name": "front", "pos": [1, 0, 1], "quat": [1, 0, 0, 0]}],
        "lights": [{"name": "lamp", "pos": [0, 0, 1.5], "look_at": [0, 0, 0]}],
    }  # fmt: skip


#: Made with the code before there were materials and rooms (974503568): the model, the normal form, and what the reader says.
BEFORE = (
    "1d086cc1da3d828d033e93ce8a2132774c37918fb39572d7ee0bd22ca95f4be5",
    "40e46836951973df7c48d0911920959a666178b82bf7294a0debd2f388564728",
    "c88662c4f85146baf4663a8df36d30ab684a3fe955152e51e6d763fc379fb2bb",
)


def test_a_scene_without_looks_and_rooms_is_what_it_was(store):
    made = validate(old(store), store)
    xml = to_mjcf(made)
    facts = read_scene(xml)[1]
    assert (sha(xml), sha(json.dumps(made.spec, sort_keys=True)), sha(json.dumps(facts, sort_keys=True))) == BEFORE  # fmt: skip
    assert unpainted(xml) == xml and textures_of(xml) == [] and rooms.look(made) is None


# ---------------------------------------------------------------------------
# Pictures


def chunk(kind: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + kind
        + data
        + struct.pack(">I", zlib.crc32(kind + data))
    )


def test_a_picture_is_made_the_stores_one_kind():
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGBA", (5, 3), (10, 20, 30, 99)).save(out, "PNG", pnginfo=None)
    assert picture.check(picture.make(out.getvalue())) == (5, 3)
    out = io.BytesIO()
    Image.new("RGB", (picture.MAX_SIDE + 4, 8)).save(out, "JPEG")
    assert picture.check(picture.make(out.getvalue()))[0] == picture.MAX_SIDE
    out = io.BytesIO()
    Image.new("RGB", (4, 4)).save(out, "GIF")
    for bad in (out.getvalue(), b"", RED[:20]):
        with pytest.raises(SpecError, match="no PNG or JPEG"):
            picture.make(bad)


@pytest.mark.parametrize(
    "change, why",
    [
        (lambda r: b"GIF89a" + r, "no PNG"),
        (lambda r: r[:-1], "ends within|cut off"),
        (lambda r: r[:40] + b"\0" + r[41:], "damaged"),
        (lambda r: r + b"more", "chunk"),
        (lambda r: r[:33] + chunk(b"tEXt", b"run me") + r[33:], "a chunk b'tEXt'"),
        (
            lambda r: (
                r[:8]
                + chunk(b"IHDR", struct.pack(">II5B", 2, 2, 16, 2, 0, 0, 0))
                + r[33:]
            ),
            "8-bit RGB",
        ),
        (
            lambda r: (
                r[:8]
                + chunk(b"IHDR", struct.pack(">II5B", 9999, 2, 8, 2, 0, 0, 0))
                + r[33:]
            ),
            "at most",
        ),
        (
            lambda r: (
                r[:8]
                + chunk(b"IHDR", struct.pack(">II5B", 2, 1, 8, 2, 0, 0, 0))
                + r[33:]
            ),
            "as many pixels",
        ),
        (
            lambda r: (
                r[:33]
                + chunk(b"IDAT", zlib.compress(b"\0" * 10**6))
                + chunk(b"IEND", b"")
            ),
            "as many pixels",
        ),
        (
            lambda r: (
                r[:33]
                + chunk(b"IDAT", zlib.compress(b"\7" + b"\0" * 13))
                + chunk(b"IEND", b"")
            ),
            "filter",
        ),
        (lambda r: r[:33] + chunk(b"IEND", b""), "chunk"),
    ],
)
def test_a_texture_of_another_kind_is_refused(change, why):
    assert picture.check(RED) == (2, 2)
    with pytest.raises(SpecError, match=why):
        picture.check(change(RED))


# ---------------------------------------------------------------------------
# Materials


def painted(store, **more) -> dict:
    red = store.put(RED)
    return {
        "version": 2, "name": "painted", "world": {"size": [6, 6, 3]},
        "bodies": [
            {"name": "crate", "fixed": True, "pos": [0, 0, 0.5], "geoms": [
                {"type": "cylinder", "radius": 0.1, "length": 0.5, "pos": [1, 0, 0]},
                {"type": "box", "size": [1, 1, 1], "material": {"texture": red, "tile": 0.25, "roughness": 0.4}},
            ]},
            {"name": "ball", "pos": [0, 0, 1.2], "geoms": [{"type": "sphere", "radius": 0.1, "material": {"metallic": 1}}]},
        ],
        **more,
    }  # fmt: skip


@pytest.mark.parametrize("tile", [None, 0.3])
@pytest.mark.parametrize(
    "geom",
    [
        {"type": "box", "size": [0.4, 0.6, 1]},
        {"type": "sphere", "radius": 0.5},
        {"type": "cylinder", "radius": 0.3, "length": 1},
        {"type": "capsule", "radius": 0.3, "length": 1},
    ],
)
def test_a_skin_is_the_geoms_closed_surface(geom, tile):
    s = skin(geom, tile)
    points, faces = np.array(s["points"]), np.array(s["faces"])
    corners = points[faces]
    whole = mesh._made(corners, "the skin")
    edges = collections.Counter(
        (a, b) for f in whole.faces.tolist() for a, b in zip(f, f[1:] + f[:1])
    )
    assert set(edges.values()) == {1} and all((b, a) in edges for a, b in edges)
    solid = {
        "box": 0.24, "sphere": 4 / 3 * np.pi * 0.125, "cylinder": np.pi * 0.09, "capsule": np.pi * 0.09 + 4 / 3 * np.pi * 0.027,
    }[geom["type"]]  # fmt: skip
    # Turned outwards, and no larger than what it is the skin of.
    assert 0.95 * solid < whole.volume <= solid * (1 + 1e-6)
    assert len(s["uv"]) == len(points)
    if geom["type"] == "box":
        # A metre of the face is as many pictures as fit in it.
        uv = np.array(s["uv"])[faces]
        area = lambda a, b: np.linalg.norm(np.cross(a, b))  # noqa: E731
        for f, t in zip(corners, uv):
            on_face = area(f[1] - f[0], f[2] - f[0])
            on_picture = abs(
                np.cross(np.append(t[1] - t[0], 0), np.append(t[2] - t[0], 0))[2]
            )
            size = tile**2 if tile else on_face / on_picture
            assert on_picture * size == pytest.approx(on_face, rel=1e-5)


def test_a_painted_scene_goes_out_and_is_read_back(store):
    made = validate(
        painted(store, ground={"material": {"texture": store.put(BLUE), "tile": 0.5}}),
        store,
    )
    # White, so that the picture shows its own colours; the metal has the usual grey.
    crate, ball = (b["geoms"][-1] for b in made.spec["bodies"])
    assert crate["rgba"] == [1.0] * 4 and ball["rgba"] != [1.0] * 4
    xml = to_mjcf(made)
    root, facts = read_scene(xml)
    assert (
        sorted(facts["textures"])
        == sorted([sha(RED), sha(BLUE)])
        == sorted(textures_of(xml))
    )
    hard = root.find("worldbody/body/geom[@name='crate_1']")
    seen = root.find("worldbody/body/geom[@name='crate/skin_1']")
    assert (
        hard.get("group") == "3" and seen.get("contype") == "0" and seen.get("material")
    )
    assert root.find("worldbody/geom").get("material")
    assert "<texture" not in unpainted(xml) and "texture=" not in unpainted(xml)
    mujoco = pytest.importorskip("mujoco")
    whole = mujoco.MjModel.from_xml_string(
        xml, {f"{sha(p)}.png": p for p in (RED, BLUE)}
    )
    plain = mujoco.MjModel.from_xml_string(unpainted(xml))
    assert (whole.ntex, plain.ntex) == (2, 0) and np.array_equal(
        whole.body_mass, plain.body_mass
    )
    bare = copy.deepcopy(painted(store))
    del bare["bodies"][0]["geoms"][1]["material"]
    assert np.array_equal(
        plain.body_mass,
        mujoco.MjModel.from_xml_string(to_mjcf(validate(bare, store))).body_mass,
    )


def test_a_painted_visual_of_a_record_has_its_coordinates(store):
    red = store.put(RED)
    flat = store.put(
        mesh.to_obj(
            mesh._made(
                [[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], "x", [[[0, 0], [1, 0], [0, 1]]]
            )
        )
    )
    record = json.loads(store.get(old(store)["assets"][0]["asset"], 1 << 20, ""))

    def scene(**visual):
        record["links"][0]["visuals"] = [visual]
        digest = store.put(json.dumps(record).encode())
        return validate(
            {
                **old(store),
                "assets": [{"name": "thing", "asset": digest, "pos": [0, 0, 0.75]}],
            },
            store,
        )

    def coordinates(made):
        seen = [
            m
            for m in read_scene(to_mjcf(made))[0].findall("asset/mesh")
            if m.get("face")
        ]
        return sorted(
            np.array(seen[0].get("texcoord").split(), float).reshape(-1, 2).tolist()
        )

    assert coordinates(scene(mesh=flat, material={"texture": red})) == [
        [0, 0],
        [0, 1],
        [1, 0],
    ]
    # Every quarter of a metre of the thing, which is twice as large as its file.
    laid = np.array(
        coordinates(
            scene(mesh=flat, scale=[2, 2, 2], material={"texture": red, "tile": 0.25})
        )
    )
    assert np.ptp(laid, axis=0) == pytest.approx([8, 8])
    with pytest.raises(SpecError, match="no texture coordinates"):
        scene(mesh=store.put(TETRA), material={"texture": red})


@pytest.mark.parametrize(
    "look, why",
    [
        ({}, "says nothing"),
        ({"tile": 1}, "says nothing"),
        ({"roughness": 2}, "roughness"),
        ({"roughness": 0.5, "tile": 1}, "tile is a texture's"),
        ({"texture": "../x.png"}, "named by its SHA-256"),
        ({"texture": "0" * 64}, "texture|store"),
        ({"texture": "RED", "tile": 0}, "tile"),
        ({"texture": "RED", "file": "x"}, "unknown key"),
        ({"texture": "TETRA"}, "no PNG"),
    ],
)
def test_a_material_that_says_nothing_of_use_is_refused(store, look, why):
    look = {
        k: {"RED": store.put(RED), "TETRA": store.put(TETRA)}.get(v, v)
        for k, v in look.items()
    }
    spec = painted(store)
    spec["bodies"][1]["geoms"][0]["material"] = look
    with pytest.raises(SpecError, match=why):
        validate(spec, store)


def test_the_first_format_has_no_materials_and_no_rooms(store):
    spec = {"version": 1, "name": "s", "world": {"size": [2, 2, 2]}, "bodies": [{"name": "a", "pos": [0, 0, 1], "geoms": [{"type": "sphere", "radius": 0.1}]}]}  # fmt: skip
    validate(spec)
    one = copy.deepcopy(spec)
    one["bodies"][0]["geoms"][0]["material"] = {"metallic": 1}
    for bad in (
        one,
        {**spec, "floor_plan": {}},
        {**spec, "ground": {"material": {"metallic": 1}}},
    ):
        with pytest.raises(SpecError, match="unknown key"):
            validate(bad)


def test_a_changed_painted_scene_is_refused(store):
    xml = to_mjcf(validate(painted(store), store))
    red = sha(RED)
    for a, b, why in [
        (f'file="{red}.png"', 'file="/etc/passwd"', "named by its SHA-256"),
        (f'file="{red}.png"', f'file="../{red}.png"', "named by its SHA-256"),
        (f'texture="{red}"', 'texture="other"', "does not have"),
        ('name="crate/skin_1"', 'name="crate/skin_7"', "not named after a geom"),
        ('name="crate/skin_1"', 'name="crate/more"', "does not write"),
        (
            'name="crate_1" type="box" size="0.5 0.5 0.5" group="3"',
            'name="crate_1" type="box" size="0.5 0.5 0.5"',
            "group",
        ),
        ('texcoord="', 'texcoord="nan ', "coordinates"),
    ]:
        assert a in xml, a
        with pytest.raises(SceneError, match=why):
            read_scene(xml.replace(a, b))


def test_a_variant_may_change_what_a_thing_looks_like(store):
    red, blue = store.put(RED), store.put(BLUE)
    spec = painted(
        store,
        variants={
            "set": [
                {"at": "bodies/crate/geoms/1/material/texture", "choice": [red, blue]}
            ]
        },
    )
    drawn = {
        textures_of(to_mjcf(variants.draw(spec, k, 0, store)[1]))[0] for k in range(12)
    }
    assert drawn == {red, blue}


# ---------------------------------------------------------------------------
# Rooms


def flat(**more) -> dict:
    """Two rooms side by side, the living room west of the hall, with a door out and one between."""
    plan = {
        "rooms": [{"name": "living", "center": [-1.5, 0], "size": [3, 4]}, {"name": "hall", "center": [1, 0], "size": [2, 4]}],
        "openings": [
            {"name": "way_in", "type": "door", "room": "hall", "wall": "south", "at": 0.5},
            {"name": "between", "type": "door", "room": "living", "wall": "east", "at": 1},
            {"name": "light", "type": "window", "room": "living", "wall": "north", "at": 0.8},
        ],
        **more,
    }  # fmt: skip
    box = lambda size: [{"type": "box", "size": size}]  # noqa: E731
    return {
        "version": 2, "name": "flat", "world": {"size": [8, 8, 3]}, "floor_plan": plan,
        "bodies": [
            {"name": "sofa", "fixed": True, "pos": [-2.4, 0, 0.3], "geoms": box([0.6, 1, 0.6])},
            {"name": "cup", "pos": [1, 1, 0.05], "geoms": box([0.1, 0.1, 0.1])},
        ],
    }  # fmt: skip


def solid_at(plan: dict, name: str, x: float, y: float, z: float) -> bool:
    body = next(r["body"] for r in plan["rooms"] if r["name"] == name)
    return any(
        all(abs(c - p) < s / 2 for c, p, s in zip((x, y, z), g["pos"], g["size"]))
        for g in body["geoms"]
    )


def test_walls_are_there_but_for_the_openings():
    plan = validate(flat()).plan
    t = 0.05
    # The living room's walls are inside its size, each with its own.
    assert solid_at(plan, "living", -3 + t / 2, 0, 1) and not solid_at(
        plan, "living", -3 + t * 1.1, 0, 1
    )
    # The door from y = -1 to -0.1 goes through both walls, up to 2.1 m.
    for name, x in (("living", -t / 2), ("hall", t / 2)):
        assert solid_at(plan, name, x, -1.01, 1) and solid_at(plan, name, x, -0.5, 2.2)
        assert not solid_at(plan, name, x, -0.5, 1) and not solid_at(
            plan, name, x, -0.5, 0.01
        )
    # Under the window, in it, above it.
    assert [solid_at(plan, "living", -1.6, 2 - t / 2, z) for z in (0.5, 1.5, 2.3)] == [
        True,
        False,
        True,
    ]
    # The volume of all is that of the four walls less what is cut out.
    room = next(r for r in plan["rooms"] if r["name"] == "living")
    volume = sum(np.prod(g["size"]) for g in room["body"]["geoms"])
    assert volume == pytest.approx(
        (2 * 3 + 2 * 3.9) * t * 2.5 - 0.9 * 2.1 * t - 1.2 * 1.2 * t
    )


def test_no_wall_is_in_another():
    plan = validate(flat()).plan
    boxes = [
        (np.array(g["pos"]), np.array(g["size"]))
        for r in plan["rooms"]
        for g in r["body"]["geoms"]
    ]
    for i, (p, s) in enumerate(boxes):
        for q, t in boxes[:i]:
            assert (np.abs(p - q) - (s + t) / 2).max() > -1e-9


@pytest.mark.parametrize(
    "change, why",
    [
        (lambda p: p["rooms"][1].update(center=[0.5, 0]), "hall is in the room living"),
        (lambda p: p["rooms"][1].update(name="living"), "used twice"),
        (
            lambda p: p["rooms"][1].update(name="a_name_that_is_much_too_long"),
            "at most 20",
        ),
        (lambda p: p["rooms"][1].update(size=[0.05, 4]), "no room between|size"),
        (lambda p: p["rooms"][1].update(center=[3.5, 0]), "world"),
        (lambda p: p.update(height=3.5), "world"),
        (lambda p: p.update(rooms=[]), "1 to 16"),
        (lambda p: p["openings"][0].update(room="attic"), "no room of the plan"),
        (lambda p: p["openings"][0].update(wall="up"), "wall must be"),
        (lambda p: p["openings"][0].update(type="hatch"), "type must be"),
        (lambda p: p["openings"][0].update(sill=1), "unknown key"),
        (lambda p: p["openings"][0].update(at=1.2), "has room for one"),
        (lambda p: p["openings"][0].update(height=2.45), "goes up to"),
        (lambda p: p["openings"][0].update(name="light"), "used twice"),
        (
            lambda p: p["openings"][2].update(wall="east", at=2.2),
            "windows are to the outside",
        ),
        (
            lambda p: p["openings"].append(
                {"name": "x", "type": "door", "room": "hall", "wall": "west", "at": 1.5}
            ),
            "in the opening between",
        ),
        (lambda p: p["rooms"][1].update(center=[1, 1.5]), "partly behind"),
    ],
)
def test_a_plan_that_cannot_be_built_is_refused(change, why):
    spec = flat()
    change(spec["floor_plan"])
    with pytest.raises(SpecError, match=why):
        validate(spec)


def test_a_plan_is_looked_over():
    look = lambda spec: rooms.look(validate(spec))  # noqa: E731
    good = look(flat())
    assert (
        good["holds"] == {"living": ["sofa"], "hall": ["cup"]}
        and good["findings"] == []
    )
    assert good["doors"] == {"way_in": ["hall", None], "between": ["living", "hall"]}
    spec = flat()
    spec["bodies"][0]["pos"] = [-0.5, -0.3, 0.3]
    assert look(spec)["findings"] == ["sofa stands in front of between"]
    spec["bodies"][0]["pos"] = [-1.5, 1.4, 0.3]
    assert look(spec)["findings"] == [], "a sofa under a window is no finding"
    spec["bodies"][0]["geoms"][0]["size"] = [0.6, 1, 1.4]
    spec["bodies"][0]["pos"] = [-1.5, 1.4, 0.7]
    assert look(spec)["findings"] == ["sofa stands in front of light"]
    spec = flat()
    spec["bodies"][0]["pos"] = [-2.8, 0, 0.3]
    assert look(spec)["findings"][0].startswith("sofa is held 0.")
    spec = flat()
    del spec["floor_plan"]["openings"][1]
    assert look(spec)["findings"] == ["no door leads to the room living"]
    # By the garden it is reached.
    spec["floor_plan"]["openings"].append(
        {"name": "back", "type": "open", "room": "living", "wall": "west", "at": 1}
    )
    assert look(spec)["findings"] == []


def test_things_are_scattered_into_rooms_and_against_walls():
    spec = flat()
    spec["bodies"].append(
        {
            "name": "frame",
            "fixed": True,
            "pos": [0, 0, 1],
            "geoms": [{"type": "box", "size": [0.4, 0.04, 0.3]}],
        }
    )
    spec["variants"] = {"scatter": [
        {"name": "sofa", "room": "living", "against": "wall"}, {"name": "cup", "room": "hall"},
        {"name": "frame", "room": "hall", "against": "wall", "height": [1.4, 1.6]},
    ]}  # fmt: skip
    for body in spec["bodies"]:
        del body["pos"]
    seen = set()
    for k in range(12):
        _, scene, _ = variants.draw(spec, k, 3)
        found = rooms.look(scene)
        assert found["findings"] == [] and found["holds"] == {
            "living": ["sofa"],
            "hall": ["cup", "frame"],
        }
        things = {b["name"]: b for b in scene.spec["bodies"]}
        low, high = rooms.inner(scene.plan, "living")
        turn = things["sofa"]["quat"]
        yaw = round(np.degrees(2 * np.arctan2(turn[3], turn[0]))) % 360
        # Its back, half a metre behind its middle, is at the wall its front looks away from.
        x, y, _ = things["sofa"]["pos"]
        gap = {0: y - low[1], 180: high[1] - y, 90: high[0] - x, 270: x - low[0]}[yaw]
        assert 0.5 - 1e-6 <= gap < 0.5 + 0.02
        seen.add(yaw)
        assert 1.4 <= things["frame"]["pos"][2] <= 1.6 + 0.3
    assert len(seen) > 1


@pytest.mark.parametrize(
    "want, why",
    [
        ({"room": "attic"}, "room"),
        ({"room": "hall", "on": "sofa"}, "needs one of"),
        ({"on": "sofa", "against": "wall"}, "against is for a room"),
        ({"room": "hall", "height": [1, 2]}, "against"),
        ({"room": "hall", "against": "table"}, "against is"),
        ({"room": "hall", "against": "wall", "yaw": [0, 1]}, "no yaw"),
    ],
)
def test_a_want_of_a_room_is_checked(want, why):
    spec = flat()
    del spec["bodies"][1]["pos"]
    with pytest.raises(SpecError, match=why):
        variants.draw(
            {**spec, "variants": {"scatter": [{"name": "cup", **want}]}}, 0, 0
        )


def test_a_plan_with_floors_of_its_own_is_read_back(store):
    red = store.put(RED)
    spec = flat(walls={"material": {"texture": red, "tile": 1}})
    spec["floor_plan"]["rooms"][0]["floor"] = {
        "material": {"texture": red, "tile": 0.5}
    }
    root, facts = read_scene(to_mjcf(validate(spec, store)))
    assert facts["rooms"] == ["living", "hall"] and [
        b["name"] for b in facts["bodies"]
    ] == ["sofa", "cup"]
    floor = root.find("worldbody/body/geom[@name='pi_room_living/floor']")
    assert (
        floor.get("contype") == "0"
        and root.find("worldbody/body/geom[@name='pi_room_hall/floor']") is None
    )


def test_the_job_audits_a_flat_and_writes_its_pictures(store, tmp_path, capsys):
    pytest.importorskip("mujoco")
    from pi_embodied_services.scenes import gen

    spec = flat(walls={"material": {"texture": store.put(RED), "tile": 1}})

    def job(name):
        (tmp_path / f"{name}.json").write_text(json.dumps(spec))
        gen.main(
            [
                "--spec",
                str(tmp_path / f"{name}.json"),
                "--out",
                str(tmp_path / name),
                "--store",
                str(store.root),
            ]
        )
        capsys.readouterr()
        return json.loads((tmp_path / name / "scene.json").read_text())

    good = job("good")
    assert good["passed"] and good["audit"]["rooms"]["holds"]["living"] == ["sofa"]
    assert (tmp_path / "good" / f"{sha(RED)}.png").read_bytes() == RED and sha(
        RED
    ) in good["files"]
    spec["bodies"][0]["pos"] = [-0.5, -0.3, 0.3]
    bad = job("bad")
    assert not bad["passed"] and bad["audit"]["reasons"] == [
        "sofa stands in front of between"
    ]
    assert (tmp_path / "bad" / "rejected.xml").exists()


def test_layouts_fixes_leave_the_walls_where_they_are():
    spec = flat()
    spec["bodies"][1]["pos"] = [0.08, 1, 0.05]
    made = validate(spec)
    assert all(
        not f.get("name", "").startswith(rooms.PREFIX)
        for f in layout.fixes(made, 0.001)
    )
