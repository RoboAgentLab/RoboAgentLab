"""Assets from a folder of them (``scenes/library.py``), from a mesh file (``glb.py``, ``mesh_import.py``) and from a model
the operator runs (``generated.py``). The libraries here are small stand-ins laid out as the real ones are, and the models
stand-ins too: a script and a server of this file that hand back a box."""

from __future__ import annotations

import base64
import gzip
import hashlib
import http.server
import json
import os
import struct
import sys
import threading

import numpy as np
import pytest

from pi_embodied_services.scenes import (
    asset_spec,
    generated,
    glb,
    library,
    mesh,
    mesh_import,
    picture,
)
from pi_embodied_services.scenes.asset_store import AssetStore
from pi_embodied_services.scenes.compile import read_scene, to_mjcf
from pi_embodied_services.scenes.spec import SpecError, validate

QUADS = [
    (0, 1, 3, 2),
    (4, 6, 7, 5),
    (0, 4, 5, 1),
    (2, 3, 7, 6),
    (0, 2, 6, 4),
    (1, 5, 7, 3),
]
POINTS = np.array(
    [[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], np.float32
)
FACES = np.array([t for a, b, c, d in QUADS for t in ((a, b, c), (a, c, d))], np.uint16)
PNG = picture.png(2, 2, bytes([255, 0, 0, 0, 255, 0, 0, 0, 255, 9, 9, 9]))


def make_glb(size=(1, 1, 1), png=None, node=None, change=None, extra=b"") -> bytes:
    """A box as a GLB, its y up."""
    points = (POINTS * np.array(size, np.float32)).astype("<f4")
    uv = points[:, :2].astype("<f4")
    parts = [points.tobytes(), FACES.astype("<u2").tobytes(), uv.tobytes(), png or b""]
    views, blob = [], b""
    for p in parts:
        blob += b"\0" * (-len(blob) % 4)
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(p)})
        blob += p
    blob += extra + b"\0" * (-(len(blob) + len(extra)) % 4)
    material = {
        "pbrMetallicRoughness": {
            "baseColorFactor": [1, 0.5, 0, 1],
            "metallicFactor": 0,
            "roughnessFactor": 0.25,
        }
    }
    head = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, **(node or {})}],
        "meshes": [
            {
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "TEXCOORD_0": 2},
                        "indices": 1,
                        "material": 0,
                    }
                ]
            }
        ],
        "materials": [material],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5123, "count": 36, "type": "SCALAR"},
            {"bufferView": 2, "componentType": 5126, "count": 8, "type": "VEC2"},
        ],
        "bufferViews": views,
        "buffers": [{"byteLength": len(blob)}],
    }
    if png:
        material["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}
        head |= {
            "textures": [{"source": 0}],
            "images": [{"bufferView": 3, "mimeType": "image/png"}],
        }
    else:
        views.pop()
    if change:
        change(head)
    text = json.dumps(head).encode()
    text += b" " * (-len(text) % 4)
    body = (
        struct.pack("<I4s", len(text), b"JSON")
        + text
        + struct.pack("<I4s", len(blob), b"BIN\0")
        + blob
    )
    return b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body


def obj(size=(1, 1, 1), mtl=False) -> bytes:
    out = ["mtllib model.mtl"] if mtl else []
    out += ["v " + " ".join(str(float(c)) for c in p) for p in POINTS * size]
    out += ["vt 0 0", "vt 1 0", "vt 1 1"] + (["usemtl skin"] if mtl else [])
    out += ["f " + " ".join(f"{i + 1}/{k + 1}" for k, i in enumerate(f)) for f in FACES]
    return ("\n".join(out) + "\n").encode()


MTL = b"newmtl skin\nKd 0.2 0.4 0.6\nmap_Kd texture.png\n"


def put(root, name: str, raw) -> None:
    file = root / name
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(raw if isinstance(raw, bytes) else json.dumps(raw).encode())


@pytest.fixture
def store(tmp_path):
    return AssetStore(tmp_path / "store")


def spec_of(digest: str, store: AssetStore) -> dict:
    return asset_spec.fetch(digest, "the asset", store).spec


# ---------------------------------------------------------------------------
# GLB


def test_a_glb_is_read_with_its_nodes_its_colour_and_its_picture():
    turn = {
        "translation": [1, 0, 0],
        "scale": [2, 1, 1],
        "rotation": [0, 0, 2**-0.5, 2**-0.5],
    }
    (part,), left_out = glb.parts(make_glb(png=PNG, node=turn))
    # Made twice as long along x, turned a quarter about z, then moved.
    assert part.corners.min(axis=(0, 1)) == pytest.approx([0, 0, 0], abs=1e-6)
    assert part.corners.max(axis=(0, 1)) == pytest.approx([1, 2, 1], abs=1e-6)
    assert part.picture == PNG and part.uv.shape == (12, 3, 2)
    assert part.rgba == pytest.approx(
        (1, 0.7354, 0, 1), abs=1e-3
    )  # a share of light as a screen's
    assert (part.roughness, part.metallic) == (0.25, 0) and left_out == {}


def test_a_mirrored_part_is_not_turned_inside_out():
    def volume(node):
        c = glb.parts(make_glb(node=node))[0][0].corners
        return np.einsum("ij,ij->", c[:, 0], np.cross(c[:, 1], c[:, 2])) / 6

    assert volume({}) == pytest.approx(volume({"scale": [-1, 1, 1]})) and abs(
        volume({})
    ) == pytest.approx(1)


def test_strips_and_fans_are_triangles():
    def strip(mode):
        def change(head):
            head["meshes"][0]["primitives"][0]["mode"] = mode
            head["accessors"][1]["count"] = 4

        return change  # fmt: skip

    index = FACES.reshape(-1)[:4]
    for mode, want in ((5, [(0, 1, 2), (2, 1, 3)]), (6, [(0, 1, 2), (0, 2, 3)])):
        (part,), _ = glb.parts(make_glb(change=strip(mode)))
        assert part.corners == pytest.approx(POINTS[index[np.array(want)]])


@pytest.mark.parametrize(
    "change, why",
    [
        (
            lambda h: h.update(extensionsRequired=["KHR_draco_mesh_compression"]),
            "needs KHR_draco",
        ),
        (
            lambda h: h["buffers"][0].update(uri="http://127.0.0.1/x.bin"),
            "another file",
        ),
        (lambda h: h["accessors"][0].update(count=10_000), "after the end"),
        (lambda h: h["accessors"][0].update(count=10**12), "count"),
        (lambda h: h["accessors"][1].update(byteOffset=70), "after the end"),
        (lambda h: h["bufferViews"][0].update(byteLength=10**9), "byteLength"),
        (lambda h: h["bufferViews"][0].update(byteStride=4), "after the end"),
        (lambda h: h["accessors"][0].update(sparse={}), "sparse"),
        (lambda h: h["accessors"][1].update(count=35), "three corners"),
        (lambda h: h["nodes"][0].update(children=[0]), "no tree"),
        (lambda h: h["nodes"][0].update(mesh=True), "whole number"),
        (lambda h: h["nodes"][0].update(scale=[1, 1, "x"]), "scale"),
        (lambda h: h["nodes"][0].update(rotation=[0, 0, 0, 0]), "rotation"),
        (lambda h: h.update(nodes={}), "nodes"),
        (lambda h: h["accessors"][0].update(componentType=5123), "type"),
        (lambda h: h["meshes"][0]["primitives"][0].update(mode=1), "no triangle"),
        (lambda h: h["scenes"][0].update(nodes=[]), "no triangle"),
    ],
)
def test_a_glb_that_is_not_whole_is_refused(change, why):
    with pytest.raises(SpecError, match=why):
        glb.parts(make_glb(change=change))


def test_a_glb_names_no_vertex_it_has_not_and_is_not_cut_off(monkeypatch):
    raw = make_glb()
    at = raw.index(FACES.astype("<u2").tobytes())
    with pytest.raises(SpecError, match="vertex"):
        glb.parts(raw[:at] + b"\xff\xff" + raw[at + 2 :])
    for bad in (raw[:-4], raw[:30], b"", b"glTF" + raw[4:8] + b"\0" * 12):
        with pytest.raises(SpecError):
            glb.parts(bad)
    monkeypatch.setattr(glb, "GLB_BYTES", 100)
    with pytest.raises(SpecError, match="at most"):
        glb.parts(raw)


def test_a_picture_outside_the_glb_is_left_out_and_said():
    def away(head):
        head["images"] = [{"uri": "../../secret.png"}]

    (part,), left_out = glb.parts(make_glb(png=PNG, change=away))
    assert part.picture is None and left_out == {"picture in another file": 1}


# ---------------------------------------------------------------------------
# A mesh file as a record


def test_a_glb_becomes_a_record_that_stands_in_a_scene(store):
    digest, report = mesh_import.load(
        make_glb((1, 2, 4), PNG), ".glb", store, "Coffee Mug!", longest=0.4, mass=0.3
    )
    # The file's y is up: 2 of 4, so 0.2 m high.
    assert report["size"] == pytest.approx([0.1, 0.4, 0.2]) and report[
        "scale"
    ] == pytest.approx(0.1)
    s = spec_of(digest, store)
    assert s["name"] == "coffee_mug" and s["origin"] == {
        "scale": "estimated",
        "mass": "estimated",
        "friction": "unstated",
    }
    low, high = asset_spec.extent(s)
    assert (*low, *high) == pytest.approx((-0.05, -0.2, 0, 0.05, 0.2, 0.2), abs=1e-6)
    assert sum(g["mass"] for g in s["links"][0]["geoms"]) == pytest.approx(0.3)
    (seen,) = s["links"][0]["visuals"]
    assert (
        seen["material"]["texture"]
        == hashlib.sha256(PNG).hexdigest()
        == report["textures"][0]
    )
    scene = validate(
        {
            "version": 2,
            "name": "s",
            "world": {"size": [3, 3, 2]},
            "bodies": [],
            "assets": [{"name": "mug", "asset": digest, "pos": [0, 0, 1]}],
        },
        store,
    )
    _, facts = read_scene(to_mjcf(scene))
    assert facts["textures"] == report["textures"]


def test_the_size_is_said_in_one_of_three_ways(store):
    raw = make_glb((1, 2, 4))
    size = lambda **k: mesh_import.load(raw, ".glb", store, **k)[1]["size"]  # noqa: E731
    assert size(scale=0.1) == pytest.approx([0.1, 0.4, 0.2])
    assert size(fit=[1, 0.2, 1]) == pytest.approx([0.05, 0.2, 0.1])
    assert size(fit=[1, 0.2, 1], up="z") == pytest.approx([0.1, 0.2, 0.4])
    with pytest.raises(SpecError, match="one of scale"):
        size(scale=1, longest=1)
    with pytest.raises(SpecError, match="m long"):
        size(scale=1000)
    with pytest.raises(SpecError, match="one of them"):
        size(mass=1, density=1)


def test_a_files_front_is_the_things_front(store):
    # An L seen from above in the file's axes: y up, and z the front.
    def mark(x, y, z):
        return [np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0]]) + (x, y, z)]

    corners = np.array([*POINTS[FACES], *mark(0.5, 0.5, 2), *mark(3, 0, 0.5)], float)
    turned = lambda *a: mesh_import.turned_up(corners, *a)[[12, 13], 0].tolist()  # noqa: E731
    # z to y, y to z, and x to -x, so that nothing is mirrored.
    assert turned("y") == [[-0.5, 2, 0.5], [-3, 0.5, 0]]
    assert turned("y", 90) == [[-2, -0.5, 0.5], [-0.5, -3, 0]]
    assert turned("z") == [[0.5, 0.5, 2], [3, 0, 0.5]]
    for up in ("y", "z"):
        c = mesh_import.turned_up(POINTS[FACES].astype(float), up, 30)
        assert np.einsum(
            "ij,ij->", c[:, 0], np.cross(c[:, 1], c[:, 2])
        ) / 6 == pytest.approx(volume_of_the_box())
    assert mesh_import.load(make_glb((1, 2, 4)), ".glb", store, scale=0.1, turn=90)[1][
        "size"
    ] == pytest.approx([0.4, 0.1, 0.2])


def volume_of_the_box() -> float:
    c = POINTS[FACES].astype(float)
    return np.einsum("ij,ij->", c[:, 0], np.cross(c[:, 1], c[:, 2])) / 6


def test_an_obj_has_its_colours_and_pictures_from_beside_it(tmp_path, store):
    put(tmp_path, "m/model.obj", obj(mtl=True))
    put(tmp_path, "m/model.mtl", MTL)
    read = mesh_import.reader(tmp_path, "m")
    digest, report = mesh_import.load(
        obj(mtl=True), ".obj", store, read=read, scale=0.1
    )
    # No picture yet: the colour stays.
    (seen,) = spec_of(digest, store)["links"][0]["visuals"]
    assert seen["rgba"] == pytest.approx([0.2, 0.4, 0.6, 1]) and report["left_out"] == {
        "picture that is not there": 1
    }
    put(tmp_path, "m/texture.png", PNG)
    digest, report = mesh_import.load(
        obj(mtl=True), ".obj", store, read=read, scale=0.1
    )
    (seen,) = spec_of(digest, store)["links"][0]["visuals"]
    assert (
        seen["rgba"] == [1, 1, 1, 1] and report["textures"] and not report["left_out"]
    )


def test_an_obj_reaches_nothing_outside_its_folder(tmp_path, store):
    put(tmp_path, "secret.mtl", MTL)
    (tmp_path / "m").mkdir()
    os.symlink(tmp_path / "secret.mtl", tmp_path / "m" / "model.mtl")
    for name in (b"model.mtl", b"../secret.mtl", str(tmp_path / "secret.mtl").encode()):
        raw = obj(mtl=True).replace(b"mtllib model.mtl", b"mtllib " + name)
        _, report = mesh_import.load(
            raw, ".obj", store, read=mesh_import.reader(tmp_path / "m", ""), scale=0.1
        )
        assert (
            report["left_out"] == {"material library that is not there": 1}
            and not report["textures"]
        )


def test_more_looks_than_a_link_may_have_are_put_together(store):
    corners = POINTS[FACES].astype(float)
    parts = [glb.Part(corners[: 2 + k], rgba=(k / 40, 0, 0, 1)) for k in range(10)] * 2
    parts += [glb.Part(corners[:1], rgba=(0, k / 40, 0, 1)) for k in range(1, 12)]
    left_out = mesh_import.collections.Counter()
    made = mesh_import.visuals_of(parts, store, left_out)
    assert len(made) == 16 and left_out == {"look of a small part": 6}
    total = sum(len(mesh.parse(store.get(v["mesh"], 1 << 20, "")).faces) for v in made)
    # The same triangle drawn again and again is one piece of file each time.
    assert total == sum(len(p.corners) for p in parts)


def test_names_and_texts_of_a_library_are_made_the_formats():
    assert mesh_import.plain_name("003_cracker box") == "cracker_box"
    assert (
        mesh_import.plain_name("椅子") == "object"
        and mesh_import.plain_name("world") == "object"
    )
    assert mesh_import.plain_text("CC-BY 4.0 <b>/x'\n") == "CC-BY 4.0 b x"


# ---------------------------------------------------------------------------
# Libraries


def one_of_each(root) -> dict[str, tuple]:
    """Small folders laid out as the libraries are, and what is expected of the one asset in each."""
    note = {
        "category": "office chair", "description": "A black office chair.", "onFloor": True, "onWall": False, "onObject": False,
        "assetMetadata": {"boundingBox": {"x": 60, "y": 100, "z": 50}}, "license_info": {"license": "by"},
    }  # fmt: skip
    small = {
        **note,
        "assetMetadata": {
            "boundingBox": {
                "min": {"x": 0, "y": 0, "z": 0},
                "max": {"x": 0.6, "y": 1, "z": 0.5},
            }
        },
    }
    put(
        root,
        "objathor/annotations.json.gz",
        gzip.compress(json.dumps({"aa11": small, "bb22": note}).encode()),
    )
    put(root, "objathor/assets/aa11/aa11.glb", make_glb((60, 100, 50)))
    put(root, "objathor/assets/bb22/bb22.pkl.gz", b"\x80\x04no pickle is opened")
    put(
        root,
        "objaverse/metadata_index.json",
        {"u1": {"name": "Mug", "category": "mug", "bounding_box": [0.1, 0.1, 0.12]}},
    )
    put(root, "objaverse/assets/u1/u1.glb", make_glb((0.1, 0.12, 0.1)))
    put(
        root,
        "hssd/hssd_wnsynsetkey_index.json",
        {
            "desk.n.01": [
                {"id": "d0e", "name": "Oak Desk", "up": "0,1,0"},
                {"id": "../x"},
            ]
        },
    )
    put(root, "hssd/objects/d/d0e.glb", make_glb((1.4, 0.7, 0.7)))
    row = "uuid,primary_category,secondary_category,category,description,generate_time,urdf_path\n"
    put(
        root,
        "csv/dataset_index.csv",
        (
            row
            + 'e1,Kitchen,Cups,cup,"A cup, blue",x,cups/e1.urdf\ne2,,,cup,,x,../../e.urdf\n'
        ).encode(),
    )
    urdf = '<robot name="r"><link name="b"><visual><geometry><mesh filename="{}" scale="{}"/></geometry></visual><collision><geometry><mesh filename="{}" scale="{}"/></geometry></collision></link>{}</robot>'
    put(
        root,
        "csv/cups/e1.urdf",
        urdf.format("e1.obj", "1 1 1", "e1.obj", "1 1 1", "").encode(),
    )
    put(root, "csv/cups/e1.obj", obj((0.1, 0.1, 0.1)))
    door = '<link name="door"><collision><geometry><mesh filename="textured_objs/b.obj"/></geometry></collision></link><joint name="j" type="revolute"><parent link="b"/><child link="door"/><origin xyz="0 0 1.1"/><axis xyz="0 0 1"/><limit lower="0" upper="1"/></joint>'
    put(
        root,
        "partnet/7119/mobility.urdf",
        urdf.format(
            "textured_objs/a.obj", "1 1 1", "textured_objs/b.obj", "1 1 1", door
        ).encode(),
    )
    put(root, "partnet/7119/textured_objs/a.obj", obj(mtl=True))
    put(root, "partnet/7119/textured_objs/b.obj", obj())
    put(root, "partnet/7119/textured_objs/model.mtl", MTL)
    put(root, "partnet/7119/textured_objs/texture.png", PNG)
    put(root, "partnet/7119/meta.json", {"model_cat": "Microwave"})
    put(
        root,
        "partnet/7119/bounding_box.json",
        {"min": [-1, -0.5, -1], "max": [1, 0.5, 1]},
    )
    put(
        root,
        "partnet/7119/semantics.txt",
        b"link_0 hinge door\nlink_1 heavy base_body\n",
    )
    put(root, "ycb/003_cracker_box/google_16k/textured.obj", obj((0.06, 0.16, 0.21)))
    put(root, "ycb/073-a_lego_duplo/poisson/x.obj", obj())
    put(root, "gso/Shoe_Rack_Blue/meshes/model.obj", obj((0.3, 0.2, 0.1), mtl=True))
    put(root, "gso/Shoe_Rack_Blue/meshes/model.mtl", MTL)
    put(root, "gso/Shoe_Rack_Blue/materials/textures/texture.png", PNG)
    text = 'name: "Shoe Rack Blue"\ndescription: "A rack, 3\\" high"\nlegal { license: "Creative Commons Attribution 4.0" }\ncategories {\n  first: "Shoe"\n}\nauthors { name: "Someone" }\n'
    put(
        root,
        "gso/Shoe_Rack_Blue/metadata.pbtxt",
        text.replace("{ license", "{\n license").encode(),
    )
    put(
        root,
        "files/tools/red_hammer.stl",
        mesh.to_stl(mesh.parse(obj((0.1, 0.1, 0.3)))),
    )
    put(
        root,
        "files/arm/arm.urdf",
        urdf.format("a.obj", "1 1 1", "a.obj", "1 1 1", "").encode(),
    )
    put(root, "files/arm/a.obj", obj())
    put(
        root,
        "manifest/library.jsonl",
        b'{"file": "x/a.obj", "name": "Bowl", "category": "bowl", "licence": "MIT", "placement": ["object"], "size": [0.1, 0.1, 0.1]}\n\n{"file": "gone.obj"}\n',
    )
    put(root, "manifest/x/a.obj", obj((0.1, 0.1, 0.1)))
    return {
        "objathor": ("aa11", "office chair", [0.6, 0.5, 1.0], "by", {"no GLB": 1}),
        "objaverse": ("u1", "Mug", [0.1, 0.1, 0.12], None, {}),
        "hssd": ("d0e", "Oak Desk", None, None, {}),
        "csv": ("e1", "cup", None, None, {"no URDF": 1}),
        "partnet": ("7119", "Microwave", [2.0, 2.0, 1.0], None, {}),
        "ycb": (
            "003_cracker_box",
            "cracker box",
            None,
            None,
            {"no google_16k/textured.obj": 1},
        ),
        "gso": (
            "Shoe_Rack_Blue",
            "Shoe Rack Blue",
            None,
            "Creative Commons Attribution 4.0",
            {},
        ),
        "manifest": ("x/a", "Bowl", [0.1, 0.1, 0.1], "MIT", {"no file": 1}),
    }


def test_each_layout_is_told_and_read(tmp_path):
    for layout, (id, name, size, licence, skipped) in one_of_each(tmp_path).items():
        made = library.index(tmp_path / layout)
        assert (made["layout"], made["library"], made["skipped"]) == (
            layout,
            layout,
            skipped,
        )
        (item,) = made["items"]
        assert (item["id"], item["name"], item["size"], item["licence"]) == (
            id,
            name,
            size,
            licence,
        ), layout
    made = library.index(tmp_path / "files")
    assert [i["id"] for i in made["items"]] == ["arm/arm.urdf", "tools/red_hammer.stl"]
    assert (
        made["skipped"] == {"a part of a URDF": 1}
        and made["items"][1]["name"] == "red hammer"
    )


def test_what_a_library_says_of_an_asset_is_kept(tmp_path):
    one_of_each(tmp_path)
    item = lambda layout: library.index(tmp_path / layout)["items"][0]  # noqa: E731
    assert (
        item("objathor")["placement"] == ["floor"]
        and item("objathor")["description"] == "A black office chair."
    )
    assert item("hssd")["category"] == "desk"
    assert (
        item("csv")["tags"] == ["Kitchen", "Cups"]
        and item("csv")["description"] == "A cup, blue"
    )
    assert item("partnet")["tags"] == ["articulated", "door", "base body"]
    assert (
        item("gso")["category"] == "Shoe"
        and item("gso")["description"] == "A rack, 3 high"
    )


def test_a_licence_is_the_librarys_the_operators_or_not_known(tmp_path):
    one_of_each(tmp_path)
    assert (
        library.index(tmp_path / "ycb", licence="CC BY 4.0")["items"][0]["licence"]
        == "CC BY 4.0"
    )
    # What the asset says of itself is not overwritten.
    assert (
        library.index(tmp_path / "manifest", licence="CC BY 4.0")["items"][0]["licence"]
        == "MIT"
    )


def test_every_kind_of_asset_can_be_taken(tmp_path, store):
    for layout, (id, _, size, licence, _) in one_of_each(tmp_path).items():
        digest, report = library.take(
            library.index(tmp_path / layout),
            id,
            store,
            scale=0.5 if layout == "partnet" else None,
        )
        s = spec_of(digest, store)
        assert (s["source"]["library"], s["source"]["licence"]) == (layout, licence)
        assert s["source"]["id"] == mesh_import.plain_text(id)
        if layout == "objathor":
            # Its file is in other units than its annotation, which counts.
            assert report["size"] == pytest.approx(size)
        validate(
            {
                "version": 2,
                "name": "s",
                "world": {"size": [9, 9, 4]},
                "bodies": [],
                "assets": [{"name": "it", "asset": digest, "pos": [0, 0, 1]}],
            },
            store,
        )


def test_a_urdf_of_a_library_has_its_pictures_and_its_joints(tmp_path, store):
    one_of_each(tmp_path)
    digest, _ = library.take(
        library.index(tmp_path / "partnet"), "7119", store, longest=0.5
    )
    s = spec_of(digest, store)
    assert [j["type"] for j in s["joints"]] == ["hinge"] and s["links"][0]["visuals"][
        0
    ]["material"]["texture"]
    low, high = asset_spec.extent(s)
    assert max(b - a for a, b in zip(low, high)) == pytest.approx(0.5, abs=1e-6)


def test_the_picture_of_a_scanned_object_is_found_in_its_own_folder(tmp_path, store):
    one_of_each(tmp_path)
    _, report = library.take(library.index(tmp_path / "gso"), "Shoe_Rack_Blue", store)
    assert (
        report["textures"] == [hashlib.sha256(PNG).hexdigest()]
        and report["left_out"] == {}
    )


def test_a_surface_becomes_a_texture(tmp_path, store):
    put(tmp_path, "surfaces/WoodFloor051/WoodFloor051_1K-JPG_Color.png", PNG)
    put(tmp_path, "surfaces/WoodFloor051/WoodFloor051_1K-JPG_NormalGL.png", PNG)
    put(tmp_path, "surfaces/Nothing001/readme.txt", b"x")
    made = library.index(tmp_path / "surfaces", licence="CC0")
    assert made["layout"] == "materials" and made["skipped"] == {
        "no picture of its colour": 1
    }
    assert [(i["id"], i["name"], i["format"]) for i in made["items"]] == [
        ("WoodFloor051", "Wood Floor", "picture")
    ]
    digest, report = library.take(made, "WoodFloor051", store)
    assert digest == report["texture"] == hashlib.sha256(PNG).hexdigest()
    assert report["source"] == {
        "library": "surfaces",
        "id": "WoodFloor051",
        "licence": "CC0",
    }


def test_the_job_of_a_picture(tmp_path, capsys):
    put(tmp_path, "a.png", PNG)
    call = ["--store", str(tmp_path / "store"), "--file"]
    assert picture.main([*call, str(tmp_path / "a.png")]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "texture": hashlib.sha256(PNG).hexdigest(),
        "size": [2, 2],
    }
    assert picture.main([*call, str(tmp_path / "nothing.png")]) == 1
    put(tmp_path, "b.png", b"no picture")
    assert picture.main([*call, str(tmp_path / "b.png")]) == 4


def test_a_store_is_a_library_whose_records_are_copied(tmp_path, store):
    digest, _ = mesh_import.load(
        make_glb(png=PNG), ".glb", store, "crate", scale=0.3, source={"licence": "MIT"}
    )
    made = library.index(tmp_path / "store")
    assert made["layout"] == "records" and [
        (i["id"], i["name"], i["licence"]) for i in made["items"]
    ] == [(digest, "crate", "MIT")]
    other = AssetStore(tmp_path / "other")
    assert library.take(made, digest, other)[0] == digest
    assert spec_of(digest, other) == spec_of(digest, store)
    with pytest.raises(SpecError, match="as it is"):
        library.take(made, digest, other, scale=2)


def test_nothing_is_read_through_a_link_or_out_of_the_root(tmp_path, store):
    put(tmp_path, "outside/a.glb", make_glb())
    lib = tmp_path / "lib"
    lib.mkdir()
    os.symlink(tmp_path / "outside" / "a.glb", lib / "link.glb")
    os.symlink(tmp_path / "outside", lib / "folder")
    assert library.index(lib, "files")["items"] == []
    put(
        lib,
        "library.jsonl",
        b"\n".join(
            json.dumps({"file": f}).encode()
            for f in (
                "link.glb",
                "folder/a.glb",
                "../outside/a.glb",
                str(tmp_path / "outside/a.glb"),
            )
        ),
    )
    made = library.index(lib)
    assert made["items"] == [] and made["skipped"] == {"no file": 4}
    # An index somebody changed takes no more than that either.
    item = {"id": "x", "name": "x", "file": "../outside/a.glb", "format": "glb"}
    with pytest.raises(SpecError, match="below the folder"):
        library.take({**made, "items": [item]}, "x", store)


@pytest.mark.parametrize(
    "name, raw, why",
    [
        ("library.jsonl", b"{", "no JSON"),
        ("library.jsonl", b'{"file": "a.pkl"}', "no file of"),
        ("library.jsonl", b'{"file": "a.glb", "run": "x"}', "no object of"),
        ("annotations.json.gz", b"\x1f\x8bnothing", "unpacked"),
        ("annotations.json", b"[]", "no object"),
        ("metadata_index.json", b"[1]", "no object"),
    ],
)
def test_a_library_that_is_not_what_it_says_is_refused(tmp_path, name, raw, why):
    put(tmp_path, name, raw)
    with pytest.raises(SpecError, match=why):
        library.index(tmp_path)


def test_a_packed_description_is_unpacked_up_to_a_size(tmp_path, monkeypatch):
    monkeypatch.setattr(library, "BIG", 1000)
    put(
        tmp_path,
        "annotations.json.gz",
        gzip.compress(b'{"a": "' + b"x" * 10_000 + b'"}'),
    )
    with pytest.raises(SpecError, match="when it is unpacked"):
        library.index(tmp_path)


def test_the_jobs_say_what_they_did(tmp_path, capsys):
    one_of_each(tmp_path)
    out = tmp_path / "index.json"
    assert (
        library.main(["index", "--root", str(tmp_path / "ycb"), "--out", str(out)]) == 0
    )
    said = json.loads(capsys.readouterr().out)
    assert (said["items"], said["without_licence"]) == (1, 1)
    take = ["take", "--index", str(out), "--store", str(tmp_path / "store")]
    assert library.main([*take, "--id", "003_cracker_box", "--mass", "0.4"]) == 0
    digest = json.loads(capsys.readouterr().out)["asset"]
    assert spec_of(digest, AssetStore(tmp_path / "store"))["source"]["licence"] is None
    assert library.main([*take, "--id", "nothing"]) == 4
    assert "no asset 'nothing'" in capsys.readouterr().err
    assert (
        library.main(
            [
                "index",
                "--root",
                str(tmp_path / "ycb"),
                "--layout",
                "gso",
                "--out",
                str(out),
            ]
        )
        == 4
    )


# ---------------------------------------------------------------------------
# A provider

SCRIPT = """
import json, os, sys
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
json.dump({"args": args, "env": sorted(os.environ), "cwd": os.getcwd(),
           "image": open(args["--image"], "rb").read().hex() if "--image" in args else None}, open(os.environ["SEEN"], "w"))
open(args["--out"], "wb").write(open(os.environ["MESH"], "rb").read())
"""


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    """A command that stands in for a model: it says what it was given and hands back a file."""
    put(tmp_path, "run.py", SCRIPT.encode())
    put(tmp_path, "box.glb", make_glb(png=PNG))
    monkeypatch.setenv("SEEN", str(tmp_path / "seen.json"))
    monkeypatch.setenv("MESH", str(tmp_path / "box.glb"))
    monkeypatch.setenv("PI_SECRET", "hunter2-value")
    return [sys.executable, str(tmp_path / "run.py")]


def test_a_command_makes_a_mesh_of_a_picture_and_a_text(tmp_path, store, stand_in):
    text = "a {seed} box; rm -rf $HOME"
    words = [
        *stand_in,
        "--image",
        "{image}",
        "--text",
        "{text}",
        "--seed",
        "{seed}",
        "--out",
        "{out}",
    ]
    digest, report = generated.make(
        store,
        "stand-in",
        model="none-1",
        command=words,
        image=PNG,
        text=text,
        seed=7,
        passed=["SEEN", "MESH"],
        longest=0.2,
    )
    seen = json.loads((tmp_path / "seen.json").read_text())
    # One word, whatever is in it, and no key that nobody named.
    assert (
        seen["args"]["--text"] == text
        and seen["args"]["--seed"] == "7"
        and seen["image"] == PNG.hex()
    )
    assert "PI_SECRET" not in seen["env"]
    assert not os.path.exists(seen["cwd"])
    s = spec_of(digest, store)
    inputs = {
        "image": hashlib.sha256(PNG).hexdigest(),
        "text": hashlib.sha256(text.encode()).hexdigest(),
    }
    assert (
        s["source"]["made"]
        == {"provider": "stand-in", "model": "none-1", "inputs": inputs}
        == report["made"]
    )
    assert max(report["size"]) == pytest.approx(0.2) and text not in json.dumps(s)


def test_a_command_that_fails_says_so_without_the_key(store, monkeypatch):
    monkeypatch.setenv("PI_SECRET", "hunter2-value")

    def run(code, **more):
        words = [sys.executable, "-c", code, "{out}", "{text}"]
        return generated.make(
            store,
            "x",
            command=words,
            text="a box",
            passed=["PI_SECRET"],
            scale=1,
            **more,
        )

    with pytest.raises(generated.ProviderError, match=r"exited 3: bad \*\*\*") as e:
        run("import os, sys; print('bad', os.environ['PI_SECRET']); sys.exit(3)")
    assert "hunter2" not in str(e.value)
    with pytest.raises(generated.ProviderError, match="wrote no file"):
        run("pass")
    with pytest.raises(generated.ProviderError, match="did not end in 0.5 s"):
        run("import time; time.sleep(30)", timeout=0.5)
    with pytest.raises(SpecError, match="no GLB"):
        run(
            "import sys; open(sys.argv[1], 'w').write('no mesh at all, but long enough')"
        )
    with pytest.raises(SpecError, match="cannot be read"):
        run("import os, sys; os.symlink('/etc/hosts', sys.argv[1])")


def test_a_call_that_is_wrong_starts_nothing(store):
    def refused(why, **more):
        with pytest.raises((ValueError, SpecError), match=why):
            generated.make(
                store,
                "x",
                **{
                    "command": ["false", "{out}", "{text}"],
                    "text": "a",
                    "scale": 1,
                    **more,
                },
            )

    refused("no true size", scale=None)
    refused("name one", url="http://127.0.0.1/")
    refused("no place for {image}", image=PNG)
    refused("a place for {seed}", command=["x", "{out}", "{text}", "{seed}"])
    refused("no place for {out}", command=["x", "{text}"])
    refused("list of words", command="rm {out}")
    refused("a picture or a text", text=" ")
    refused("of a picture", mask=PNG)
    refused("the image", image=b"not one", command=["x", "{out}", "{text}", "{image}"])


@pytest.fixture
def service():
    """A server that stands in for one that runs a model."""
    asked, answer = [], {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            asked.append(
                (
                    self.headers,
                    json.loads(self.rfile.read(int(self.headers["Content-Length"]))),
                )
            )
            self.send_response(answer.get("status", 200))
            for k, v in answer.get(
                "headers", {"Content-Type": "model/gltf-binary"}
            ).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(answer.get("body", b""))

        do_GET = do_POST

        def log_message(self, *a):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/generate", asked, answer
    server.shutdown()
    server.server_close()


def test_a_service_answers_with_a_mesh(store, service):
    url, asked, answer = service
    answer["body"] = make_glb()
    digest, _ = generated.make(
        store,
        "s",
        url=url,
        image=PNG,
        mask=PNG,
        seed=1,
        model="m",
        key="k-1",
        fit=[0.1, 0.1, 0.1],
    )
    headers, body = asked[0]
    assert headers["Authorization"] == "Bearer k-1"
    one = base64.b64encode(PNG).decode()
    assert body == {"image": one, "mask": one, "seed": 1, "model": "m", "format": "glb"}
    # The same mesh as JSON is the same asset, and neither the key nor the address is in it.
    answer |= {
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps({"mesh": base64.b64encode(make_glb()).decode()}).encode(),
    }
    assert (
        generated.make(
            store, "s", url=url, image=PNG, mask=PNG, model="m", fit=[0.1, 0.1, 0.1]
        )[0]
        == digest
    )
    text = json.dumps(spec_of(digest, store))
    assert "k-1" not in text and "127.0.0.1" not in text


def test_a_service_is_not_followed_anywhere(store, service, monkeypatch):
    url, asked, answer = service

    def make(url=url, **more):
        return generated.make(store, "s", url=url, text="a", scale=1, **more)

    answer |= {"status": 302, "headers": {"Location": url}}
    with pytest.raises(generated.ProviderError, match="answered 302"):
        make()
    assert len(asked) == 1
    answer |= {
        "status": 200,
        "headers": {"Content-Type": "application/json"},
        "body": b'{"geometry_path": "/etc/passwd"}',
    }
    with pytest.raises(generated.ProviderError, match="no mesh in base64"):
        make()
    monkeypatch.setattr(generated, "ANSWER_BYTES", 10)
    with pytest.raises(generated.ProviderError, match="over 10 bytes"):
        make()
    for bad in ("file:///etc/passwd", "http://a:b@127.0.0.1/", "ftp://x/y"):
        with pytest.raises(ValueError, match="--url"):
            make(bad)
    with pytest.raises(ValueError, match="https"):
        make("http://models.example/x", key="k")


def test_the_job_of_a_provider(tmp_path, capsys, stand_in):
    put(tmp_path, "in.png", PNG)
    call = [
        "--store",
        str(tmp_path / "store"),
        "--provider",
        "stand-in",
        "--image",
        str(tmp_path / "in.png"),
        "--longest",
        "0.3",
        "--name",
        "crate",
    ]
    words = json.dumps([*stand_in, "--image", "{image}", "--out", "{out}"])
    assert (
        generated.main([*call, "--command", words, "--env", "SEEN", "--env", "MESH"])
        == 0
    )
    assert json.loads(capsys.readouterr().out)["name"] == "crate"
    assert generated.main([*call, "--command", words, "--env", "NOT_SET_ANYWHERE"]) == 1
    assert "NOT_SET_ANYWHERE" in capsys.readouterr().err
    put(tmp_path, "box.glb", b"glTF, but nothing like one at all")
    assert (
        generated.main([*call, "--command", words, "--env", "SEEN", "--env", "MESH"])
        == 4
    )
