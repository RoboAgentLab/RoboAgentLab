"""Assets with mesh files (``infra/gen_asset``) and scenes of version 2 (``infra/gen_scene``): the store, the mesh
reader, the record, places, the robot and cameras, the compiler and its reader, and overlap of convex pieces.

What loads a scene in MuJoCo is skipped where MuJoCo is not installed.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pi_embodied_services.scenes import (
    asset_record,
    asset_spec,
    mesh,
    overlap,
    spec,
)
from pi_embodied_services.scenes import compile as compiling
from pi_embodied_services.scenes.asset_store import AssetStore
from pi_embodied_services.scenes.compile import (
    SceneError,
    asset_mjcf,
    read_scene,
    to_mjcf,
)
from pi_embodied_services.scenes.spec import SpecError, validate

CUBE = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
GOOD_ORIGIN = {"scale": "measured", "mass": "estimated", "friction": "prior"}


def box(low=(0, 0, 0), high=(1, 1, 1)) -> bytes:
    low, high = np.array(low, float), np.array(high, float)
    return mesh.to_stl(mesh.hull(low + CUBE * (high - low)))


def ell() -> bytes:
    """An L: a closed mesh that is not convex (two boxes that share a face's plane)."""
    at = [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]
    points = [(x, y, z) for z in (0, 1) for x, y in at]
    faces = [(0, 2, 1), (0, 3, 2), (0, 4, 3), (0, 5, 4), (6, 7, 8), (6, 8, 9), (6, 9, 10), (6, 10, 11)]  # fmt: skip
    for i in range(6):
        j = (i + 1) % 6
        faces += [(i, j, j + 6), (i, j + 6, i + 6)]
    lines = [f"v {x} {y} {z}" for x, y, z in points]
    lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in faces]
    return "\n".join(lines).encode()


@pytest.fixture
def store(tmp_path) -> AssetStore:
    return AssetStore(tmp_path / "store")


def tray(store: AssetStore, **more) -> dict:
    """A tray of 0.4 x 0.3 m, 0.1 high, open at the top, of five boxes and a mesh one, with a lid on a hinge."""
    wall = store.put(box())
    piece = lambda pos, scale: {"type": "mesh", "mesh": wall, "pos": pos, "scale": scale, "friction": 0.7}  # noqa: E731  # fmt: skip
    return {
        "version": 2,
        "name": "tray",
        "mount": "standing",
        "origin": dict(GOOD_ORIGIN),
        "links": [
            {
                "name": "body",
                "geoms": [
                    piece([-0.2, -0.15, 0.0], [0.4, 0.3, 0.01]),
                    piece([-0.2, -0.15, 0.01], [0.01, 0.3, 0.09]),
                    piece([0.19, -0.15, 0.01], [0.01, 0.3, 0.09]),
                    {"type": "box", "size": [0.38, 0.01, 0.09], "pos": [0, -0.145, 0.055]},  # fmt: skip
                    {"type": "box", "size": [0.38, 0.01, 0.09], "pos": [0, 0.145, 0.055]},  # fmt: skip
                ],
                "visuals": [{"mesh": store.put(ell()), "scale": [0.1, 0.1, 0.05], "rgba": [1, 0, 0, 1]}],
                "inertial": {"mass": 1.5, "pos": [0, 0, 0.03], "inertia": [0.02, 0.03, 0.04, 0, 0, 0]},
            },
            {"name": "flap", "geoms": [{"type": "box", "size": [0.05, 0.2, 0.01], "pos": [0.03, 0, 0], "mass": 0.05}]},
        ],
        "joints": [
            {"name": "hinge", "parent": "body", "child": "flap", "type": "hinge", "axis": [0, 1, 0],
             "origin": [0.21, 0, 0.08], "range": [-1.0, 1.0], "friction_loss": 0.5}
        ],
        "contact_free": [["body", "flap"]],
        **more,
    }  # fmt: skip


def one_box(store, name="crate", size=(0.2, 0.2, 0.1), **more) -> dict:
    return {
        "version": 2,
        "name": name,
        "mount": "standing",
        "origin": dict(GOOD_ORIGIN),
        "links": [{"name": "body", "geoms": [{"type": "mesh", "mesh": store.put(box()), "scale": list(size), "density": 200}]}],
        "joints": [],
        **more,
    }  # fmt: skip


def kept(store, record) -> str:
    return store.put(json.dumps(record).encode())


def scene(store, **more) -> dict:
    return {
        "version": 2,
        "name": "table_top",
        "world": {"size": [3, 3, 2]},
        "bodies": [
            {"name": "table", "fixed": True, "pos": [0, 0, 0.2], "geoms": [{"type": "box", "size": [1, 0.8, 0.4]}]},
            {"name": "cup", "place": {"in": "tray", "at": [0.05, 0.02]}, "geoms": [{"type": "cylinder", "radius": 0.03, "length": 0.08}]},
        ],
        "assets": [{"name": "tray", "asset": kept(store, tray(store)), "place": {"on": "table", "at": [0.1, 0.1], "yaw": 0.3}, "joints": {"hinge": 0.5}}],
        "cameras": [{"name": "front", "pos": [1, 0, 1], "look_at": [0, 0, 0.4], "fovy": 60, "size": [320, 240]}],
        **more,
    }  # fmt: skip


def with_robot(store) -> dict:
    arm = {
        "version": 2,
        "name": "arm",
        "mount": "mounted",
        "origin": dict.fromkeys(asset_record.OF, "unstated"),
        "links": [
            {"name": "base", "geoms": [{"type": "cylinder", "radius": 0.05, "length": 0.1, "pos": [0, 0, 0.05]}]},
            {"name": "upper", "geoms": [{"type": "capsule", "radius": 0.03, "length": 0.2, "pos": [0, 0, 0.15]}]},
            {"name": "hand", "geoms": [{"type": "mesh", "mesh": store.put(box()), "scale": [0.04, 0.04, 0.04], "pos": [-0.02, -0.02, 0]}]},
        ],
        "joints": [
            {"name": "spin", "parent": "base", "child": "upper", "type": "hinge", "axis": [1, 0, 0], "origin": [0, 0, 0.1], "quat": [0.7071068, 0, 0, 0.7071068], "range": None, "damping": 5},
            {"name": "wrist", "parent": "upper", "child": "hand", "type": "fixed", "origin": [0, 0, 0.3], "quat": [0, 1, 0, 0]},
        ],
        "contact_free": [["base", "upper"], ["upper", "hand"]],
    }  # fmt: skip
    out = scene(store, robot={"name": "arm", "asset": kept(store, arm), "pos": [-1, 0, 0]})  # fmt: skip
    out["cameras"].append({"name": "wrist", "on": "arm/hand", "pos": [0, 0, 0.05], "quat": [1, 0, 0, 0]})  # fmt: skip
    return out


# ---------------------------------------------------------------------------
# The store


def test_the_store_gives_back_what_was_put_in_by_its_digest_only(store, tmp_path):
    digest = store.put(b"abc")
    assert digest == hashlib.sha256(b"abc").hexdigest() == store.put(b"abc")
    assert store.get(digest, 3, "it") == b"abc"
    path = store.root / digest[:2] / digest
    assert path.read_bytes() == b"abc" and [p.name for p in path.parent.iterdir()] == [digest]  # fmt: skip
    with pytest.raises(SpecError, match="over the 2 bytes"):
        store.get(digest, 2, "it")
    with pytest.raises(SpecError, match="not in the asset store"):
        store.get("0" * 64, 9, "it")
    for name in ("../" + digest, digest.upper(), digest[:-1], digest + "\n", "/etc/passwd", "", None, 5, [digest]):  # fmt: skip
        with pytest.raises(SpecError, match="named by its SHA-256"):
            store.get(name, 9, "it")


def test_a_file_of_the_store_that_is_no_longer_itself_is_refused(store, tmp_path):
    digest = store.put(b"abc")
    path = store.root / digest[:2] / digest
    path.write_bytes(b"abd")
    with pytest.raises(SpecError, match="was changed"):
        store.get(digest, 9, "it")
    path.unlink()
    (tmp_path / "real").write_bytes(b"abc")
    path.symlink_to(tmp_path / "real")
    with pytest.raises(SpecError, match="cannot be read"):
        store.get(digest, 9, "it")
    # Putting it again replaces the link, and leaves what it led to alone.
    (tmp_path / "real").write_bytes(b"other")
    store.put(b"abc")
    assert not path.is_symlink() and store.get(digest, 9, "it") == b"abc"
    assert (tmp_path / "real").read_bytes() == b"other"
    path.unlink()
    path.mkdir()
    with pytest.raises(SpecError):
        store.get(digest, 9, "it")
    path.rmdir()
    os.mkfifo(path)
    with pytest.raises(SpecError, match="no file"):
        store.get(digest, 9, "it")


# ---------------------------------------------------------------------------
# Meshes


def test_the_same_shape_is_read_from_every_form_of_a_mesh_file():
    binary = box()
    cube = mesh.parse(binary)
    assert cube.vertices.shape == (8, 3) and len(cube.faces) == 12
    assert math.isclose(cube.volume, 1)
    lines = ["solid cube"]
    for face in cube.faces:
        lines += ["facet normal 0 0 0", "outer loop"]
        lines += ["vertex " + " ".join(map(str, cube.vertices[i])) for i in face]
        lines += ["endloop", "endfacet"]
    text = mesh.parse("\n".join([*lines, "endsolid cube"]).encode())
    assert np.array_equal(text.vertices, cube.vertices) and np.array_equal(text.faces, cube.faces)  # fmt: skip
    # A binary STL may begin with the word solid; its length tells.
    assert np.array_equal(mesh.parse(b"solid" + binary[5:]).vertices, cube.vertices)
    quads = b"mtllib /etc/passwd\nusemtl x\n" + b"\n".join(b"v %d %d %d" % tuple(v) for v in CUBE.astype(int))  # fmt: skip
    quads += b"\nvn 0 0 1\nf 1/1/1 2//1 4 3\nf -4 -2 -1 -3\nf 1 5 6 2\nf 3 4 8 7\nf 1 3 7 5\nf 2 6 8 4\n"  # fmt: skip
    obj = mesh.parse(quads)
    assert len(obj.faces) == 12 and math.isclose(obj.volume, 1)
    assert mesh.to_stl(cube) == binary


@pytest.mark.parametrize(
    "raw, why",
    [
        (b"", "0 triangles"),
        (b"solid x\nendsolid", "0 triangles"),
        (b"solid x\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1", "three corners"),
        (b"solid x\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 a", "not three numbers"),
        (b"solid x\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 nan 1", "no number"),
        (b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 4", "a vertex it does not have"),
        (b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 -4", "neither an STL nor an OBJ"),
        (b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 0 1 2", "neither an STL nor an OBJ|a vertex"),
        (b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2", "neither an STL nor an OBJ"),
        (b"v 0 0\nf 1 1 1", "neither an STL nor an OBJ"),
        (b"v 0 0 0\nv 1 0 0\nv 1e30 1 0\nf 1 2 3", "no number or over"),
        (b"v 0 0 0\nv 1 0 0\nv 1 1 0\nf 1 1 3", "no triangle"),
        (b"<COLLADA/>", "0 triangles"),
        (b"v 0 0 0\n" + b"f" + b" 1" * 210000, "triangles; 1 to"),
        (
            b"\0" * 80 + struct.pack("<I", 200001) + b"\0" * 50 * 200001,
            "200001 triangles",
        ),
    ],
)
def test_what_is_no_mesh_is_refused(raw, why):
    with pytest.raises(SpecError, match=why):
        mesh.parse(raw)


def test_a_mesh_file_over_the_limit_is_refused(monkeypatch):
    monkeypatch.setattr(mesh, "MESH_BYTES", 100)
    with pytest.raises(SpecError, match="at most 100"):
        mesh.parse(box())


def test_a_shape_is_cut_to_a_hull_of_few_vertices_and_says_how_far_off_it_is():
    rng = np.random.default_rng(0)
    ball = rng.normal(size=(2000, 3))
    ball /= np.linalg.norm(ball, axis=1, keepdims=True)
    made, off = mesh.few(ball, 64, "it")
    assert len(made.vertices) <= 64 and 0 < off < 0.15
    mesh.convex(made, "it")
    # Every vertex is one of the ball's, and none of the ball's is farther out than it says.
    near = np.linalg.norm(made.vertices[:, None] - ball[None], axis=2).min(axis=1)
    assert near.max() < 1e-6
    a, b, c = (made.vertices[made.faces[:, k]].astype(float) for k in range(3))
    normal = np.cross(b - a, c - a)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    out = (ball @ normal.T - np.einsum("nk,nk->n", a, normal)).max()
    assert math.isclose(out, off, abs_tol=1e-6)
    few, none = mesh.few(CUBE, 64, "it")
    assert none == 0 and len(few.vertices) == 8
    # The farthest along the axes may all be in one plane.
    leaning = CUBE @ np.array([[1, 0, 1], [0, 1, 0], [0, 0, 1e-3]])
    assert len(mesh.few(leaning, 6, "it")[0].vertices) == 6
    with pytest.raises(SpecError, match="flat"):
        mesh.hull(CUBE * [1, 1, 0])


def test_only_a_closed_convex_mesh_collides():
    mesh.convex(mesh.parse(box()), "it")
    with pytest.raises(SpecError, match="not convex, or not closed"):
        mesh.convex(mesh.parse(ell()), "it")
    cube = mesh.parse(box())
    with pytest.raises(SpecError, match="not convex, or not closed"):
        mesh.convex(mesh.Mesh(cube.vertices, cube.faces[:-2]), "it")
    turn = np.arange(33) * 2 * np.pi / 33
    rim = np.stack([np.cos(turn), np.sin(turn)], axis=1)
    disc = mesh.hull(np.concatenate([np.insert(rim, 2, z, axis=1) for z in (0, 1)]))
    with pytest.raises(SpecError, match="66 vertices; a piece that collides has at most 64"):  # fmt: skip
        mesh.convex(disc, "it")
    made, off = mesh.pieces(mesh.parse(ell()))
    assert len(made) == 1 and math.isclose(made[0].volume, 3.5, rel_tol=1e-6) and off == 0  # fmt: skip
    with pytest.raises(SpecError, match="one of hull, coacd"):
        mesh.pieces(cube, "vhacd")


def test_coacd_cuts_an_l_in_two_or_says_it_is_not_there():
    try:
        import coacd  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="pip install coacd"):
            mesh.pieces(mesh.parse(ell()), "coacd")
        return
    made, _ = mesh.pieces(mesh.parse(ell()), "coacd")
    assert len(made) >= 2 and 2.8 < sum(m.volume for m in made) < 3.2
    for m in made:
        mesh.convex(m, "it")


# ---------------------------------------------------------------------------
# The record


def test_a_record_is_read_with_its_files(store):
    asset = asset_spec.validate(tray(store), store=store)
    assert asset.spec["version"] == 2 and asset.spec["origin"] == GOOD_ORIGIN
    assert set(asset.files) == {store.put(box()), store.put(ell())}
    low, high = asset_spec.extent(asset.spec)
    assert np.allclose(low, [-0.2, -0.15, 0], atol=1e-6)
    assert np.allclose(high, [0.265, 0.15, 0.1], atol=1e-6)
    digest = kept(store, tray(store))
    assert asset_spec.fetch(digest, "it", store).files == tuple(sorted([digest, *asset.files]))  # fmt: skip
    assert asset_spec.load(json.dumps(tray(store)), store) == asset


def edit(path, value):
    def change(record):
        at = record
        for key in path[:-1]:
            at = at[key]
        if value is KeyError:
            del at[path[-1]]
        else:
            at[path[-1]] = value

    return change


BODY, MESH = ("links", 0), ("links", 0, "geoms", 0)
BAD_RECORDS = [
    (edit(("origin",), KeyError), "needs origin"),
    (edit(("origin", "mass"), "guessed"), "origin.mass must be one of measured"),
    (edit(("origin", "mass"), ["prior"]), "origin.mass must be one of measured"),
    (edit(("origin", "size"), "prior"), "size"),
    (edit(("source",), {"format": "usd"}), "source.format must be one of"),
    (edit(("source",), {"format": "urdf", "sha256": "x"}), "must be a SHA-256"),
    (edit(("mount",), "floating"), "mount must be one of"),
    (edit(("links",), []), "1 to 64 links"),
    (edit((*MESH, "mesh"), "cup.stl"), r"links\[0\].geoms\[0\].mesh must be a SHA-256"),
    (edit((*MESH, "mesh"), "../../etc/passwd"), "must be a SHA-256"),
    (edit((*MESH, "mesh"), 7), "must be a SHA-256"),
    (edit((*MESH, "mesh"), "0" * 64), "is not in the asset store"),
    (edit((*MESH, "file"), "cup.stl"), "file"),
    (edit((*MESH, "scale"), [1, 0, 1]), "scale has a number under"),
    (edit((*MESH, "scale"), [30, 1, 1]), "30 m long"),
    (edit((*MESH, "scale"), [1, 1, 0.001]), "0.001 m thin"),
    (edit((*MESH, "scale"), [1, 1]), "scale"),
    (edit((*MESH, "mass"), 1.0), "a mass or a density, and its link an inertial"),
    (edit((*BODY, "geoms", 3, "density"), 9.0), "a mass or a density, and its link an inertial"),
    (edit((*BODY, "visuals", 0, "friction"), 1), "friction"),
    (edit((*BODY, "visuals"), [{}] * 17), "at most 16 meshes"),
    (edit((*BODY, "geoms"), [{}] * 65), "at most 64 geoms"),
    (edit((*BODY, "inertial", "mass"), 0), "inertial.mass"),
    (edit((*BODY, "inertial", "inertia"), [1, 1, 3, 0, 0, 0]), "is no body's"),
    (edit((*BODY, "inertial", "inertia"), [1, 1, 1, 2, 0, 0]), "is no body's"),
    (edit((*BODY, "inertial", "inertia"), [0, 1, 1, 0, 0, 0]), "is no body's"),
    (edit(("links", 1, "geoms"), []), "flap moves and has no mass"),
    (edit(("joints", 0, "range"), None), None),
    (edit(("joints", 0, "range"), [-20, 1]), "range"),
    (edit(("joints", 0, "quat"), [1, 1, 0, 0]), "quat"),
    (edit(("joints", 0, "type"), "ball"), "type must be one of"),
    (edit(("joints", 0, "type"), "fixed"), "axis|range"),
    (edit(("contact_free",), [["body", "lid"]]), "two different links"),
    (edit(("contact_free",), [["body", "body"]]), "two different links"),
    (edit(("contact_free",), [["body", "flap"], ["flap", "body"]]), "there twice"),
    (edit(("contact_free",), [[["body"], "flap"]]), "two different links"),
    (edit(("contact_free",), "all"), "a list of pairs"),
    (edit(("joints",), []), "exactly one link is the root"),
    (edit(("joints",), {}), "at most 63 joints"),
]  # fmt: skip


@pytest.mark.parametrize("change, why", BAD_RECORDS)
def test_a_record_is_refused_for_each_thing_wrong_with_it(store, change, why):
    record = tray(store)
    change(record)
    if why is None:
        assert asset_spec.validate(record, store=store).spec["joints"][0]["range"] is None  # fmt: skip
        return
    with pytest.raises(SpecError, match=why):
        asset_spec.validate(record, store=store)


def test_a_record_needs_convex_colliders_a_store_and_something_that_collides(store):
    with pytest.raises(SpecError, match="no store was named"):
        asset_spec.validate(tray(store))
    with pytest.raises(SpecError, match="no store was named"):
        asset_spec.fetch("0" * 64, "it", None)
    bent = one_box(store)
    bent["links"][0]["geoms"][0]["mesh"] = store.put(ell())
    with pytest.raises(SpecError, match="not convex"):
        asset_spec.validate(bent, store=store)
    seen = one_box(store)
    seen["links"][0]["visuals"] = [{"mesh": store.put(ell())}]
    seen["links"][0]["geoms"] = []
    seen["links"][0]["inertial"] = {"mass": 1, "inertia": [1, 1, 1, 0, 0, 0]}
    with pytest.raises(SpecError, match="nothing of the asset would collide"):
        asset_spec.validate(seen, store=store)
    # The first format still knows no mesh, and no key of the second.
    plain = {**one_box(store), "version": 1}
    with pytest.raises(SpecError):
        asset_spec.validate(plain, store=store)


def test_a_mirrored_visual_is_turned_outside_out(store):
    for scale in ([1, 1, 1], [-1, 1, 1], [-1, -1, 2]):
        record = tray(store)
        record["links"][0]["visuals"] = [{"mesh": store.put(box()), "scale": scale}]
        seen = asset_spec.validate(record, store=store).spec["links"][0]["visuals"][0]
        points = np.array(seen["points"])
        a, b, c = (points[np.array(seen["faces"])[:, k]] for k in range(3))
        # Positive when every triangle turns the way that faces out.
        inside = np.einsum("nk,nk->n", a, np.cross(b, c)).sum() / 6
        assert math.isclose(inside, abs(math.prod(scale)), rel_tol=1e-5)


def test_the_triangles_of_all_visuals_are_counted_together(store, monkeypatch):
    monkeypatch.setattr(asset_record, "MAX_TRIANGLES", 39)
    record = tray(store)
    asset_spec.validate(record, store=store)
    record["links"][1]["visuals"] = record["links"][0]["visuals"]
    with pytest.raises(SpecError, match="over 39 triangles together"):
        asset_spec.validate(record, store=store)


# ---------------------------------------------------------------------------
# The scene


def settled(store, value) -> dict:
    s = validate(value, store).spec
    return {t["name"]: t for t in [*s["bodies"], *s["assets"], s["robot"]] if t}


def test_things_are_stood_on_and_in_each_other(store):
    at = settled(store, scene(store))
    # The table's top is at 0.4; the tray's bottom is its frame.
    assert np.allclose(at["tray"]["pos"], [0.1, 0.1, 0.4], atol=1e-6)
    assert np.allclose(at["tray"]["quat"], [math.cos(0.15), 0, 0, math.sin(0.15)])
    c, s = math.cos(0.3), math.sin(0.3)
    x, y = 0.1 + c * 0.05 - s * 0.02, 0.1 + s * 0.05 + c * 0.02
    # On the tray's floor (0.01), not on its rim.
    assert np.allclose(at["cup"]["pos"], [x, y, 0.4 + 0.01 + 0.04], atol=1e-6)
    assert at["tray"]["spec"]["joints"][0]["rest"] == 0.5


def test_a_place_says_what_is_wrong_with_it(store):
    cup = lambda place, **more: scene(store, bodies=[scene(store)["bodies"][0], {**scene(store)["bodies"][1], "place": place, **more}])  # noqa: E731  # fmt: skip
    cases = [
        ({"on": "tray", "in": "tray"}, "on or in, one of them"),
        ({}, "on or in, one of them"),
        ({"on": "shelf"}, "names shelf, which is not in the scene"),
        ({"in": "world"}, "no inside"),
        ({"on": "tray", "at": [1, 0]}, "over no shape of tray"),
        ({"on": "tray", "part": "lid"}, "no link of tray"),
        ({"on": "tray"}, "not on tray but in it"),
        ({"in": "table"}, "not in table"),
        ({"in": "tray", "at": [0.18, 0]}, "not in tray"),
        ({"on": "cup"}, "in a circle"),
        ({"on": "../tray"}, "place.on"),
        ({"on": "tray", "yaw": 9}, "yaw"),
        ({"on": "tray", "above": 1}, "above"),
    ]
    for place, why in cases:
        with pytest.raises(SpecError, match=why):
            validate(cup(place), store)
    assert np.allclose(settled(store, cup({"on": "world", "at": [0.8, 0.8]}))["cup"]["pos"], [0.8, 0.8, 0.04])  # fmt: skip
    flap = settled(store, cup({"on": "tray", "part": "flap", "at": [0.24, 0]}))
    assert flap["cup"]["pos"][2] > 0.45
    # One that lies on its side is turned about the vertical, not about its own axis.
    half = math.sqrt(0.5)
    lying = settled(store, cup({"on": "world", "at": [0.8, 0.8], "yaw": math.pi / 2}, quat=[half, 0, half, 0]))["cup"]  # fmt: skip
    along = np.array(spec._matrix(lying["quat"]))[:, 2]
    assert np.allclose(along, [0, 1, 0], atol=1e-6)
    assert math.isclose(lying["pos"][2], 0.03, abs_tol=1e-6)
    # A pose that is given is kept, when it is where the place says.
    good = settled(store, scene(store))["cup"]["pos"]
    assert settled(store, cup({"in": "tray"}, pos=good))["cup"]["pos"] == good
    for off, why in ((0.02, "0.02 m too high"), (-0.02, "0.02 m too low")):
        with pytest.raises(SpecError, match=why):
            validate(cup({"in": "tray"}, pos=[good[0], good[1], good[2] + off]), store)
    with pytest.raises(SpecError, match="a pos, and a place with at or yaw"):
        validate(cup({"in": "tray", "yaw": 1}, pos=good), store)
    lost = scene(store)
    del lost["bodies"][0]["pos"]
    with pytest.raises(SpecError, match="needs pos, or a place"):
        validate(lost, store)


BAD_SCENES = [
    (edit(("assets", 0, "asset"), "tray.json"), "named by its SHA-256"),
    (edit(("assets", 0, "asset"), "0" * 64), "is not in the asset store"),
    (edit(("assets", 0, "spec"), {}), "spec or asset, one of them"),
    (edit(("assets", 0, "asset"), KeyError), "spec or asset, one of them"),
    (edit(("assets", 0, "joints"), {"lid": 0}), "no joint of it that moves"),
    (edit(("assets", 0, "joints"), {"hinge": 2}), "joints.hinge"),
    (edit(("assets", 0, "joints"), [1]), "joints must be an object"),
    (edit(("cameras", 0, "quat"), [1, 0, 0, 0]), "quat or look_at, one of them"),
    (edit(("cameras", 0, "look_at"), KeyError), "quat or look_at, one of them"),
    (edit(("cameras", 0, "look_at"), [1, 0, 1]), "where the camera is"),
    (edit(("cameras", 0, "on"), "tray/body"), "no look_at"),
    (edit(("cameras", 0, "on"), "tray"), "<link>"),
    (edit(("cameras", 0, "size"), [320, 5000]), "whole numbers of pixels"),
    (edit(("cameras", 0, "size"), [320, 240.0]), "whole numbers of pixels"),
    (edit(("cameras", 0, "fovy"), 180), "fovy"),
    (edit(("cameras", 0, "name"), "Front"), "name"),
    (edit(("cameras",), [{"name": "a", "pos": [0, 0, 1], "quat": [1, 0, 0, 0]}] * 2), "used twice"),
    (edit(("cameras",), [{"name": "a", "pos": [0, 0, 1], "quat": [1, 0, 0, 0], "on": "tray/lid"}]), "no link of an asset"),
    (edit(("cameras",), [{}] * 17), "at most 16"),
    (edit(("robot",), {"name": "tray", "spec": {}}), "robot"),
    (edit(("version",), 1), "robot|cameras"),
    (edit(("version",), True), "version must be 1|cameras"),
]  # fmt: skip


@pytest.mark.parametrize("change, why", BAD_SCENES)
def test_a_wide_scene_is_refused_for_each_thing_wrong_with_it(store, change, why):
    value = scene(store)
    change(value)
    with pytest.raises(SpecError, match=why):
        validate(value, store)


def test_a_scene_needs_its_store_and_takes_so_many_shapes(store, monkeypatch):
    with pytest.raises(SpecError, match="no store was named"):
        validate(scene(store))
    monkeypatch.setattr(spec, "MAX_SHAPES", 7)
    with pytest.raises(SpecError, match="8 shapes that collide; at most 7"):
        validate(scene(store), store)


def test_a_camera_looks_where_it_is_told(store):
    for pos, at in (([1, 0, 1], [0, 0, 0.4]), ([-1, 2, 0.3], [0, 0, 0.9]), ([0, 0, 1], [0, 0, 0]), ([0, 0, 0.1], [0, 0, 1])):  # fmt: skip
        turn = np.array(spec._matrix(spec._looking(pos, at, "it")))
        way = (np.array(at) - pos) / np.linalg.norm(np.array(at) - pos)
        assert np.allclose(-turn[:, 2], way, atol=1e-9)
        # The picture's right is level, and its top up.
        assert abs(turn[2, 0]) < 1e-9 and turn[2, 1] >= -1e-9


def test_a_wide_scene_is_written_whole_and_read_back(store):
    made = validate(with_robot(store), store)
    xml = to_mjcf(made)
    assert xml == to_mjcf(validate(with_robot(store), store))
    assert "file" not in xml and str(store.root) not in xml
    _, facts = read_scene(xml)
    assert facts["robot"] == "arm" and facts["cameras"] == ["front", "wrist"]
    assert [a["name"] for a in facts["assets"]] == ["tray", "arm"]
    assert facts["assets"][1]["joints"] == ["arm/spin"]
    assert facts["apart"] == [["tray/body", "tray/flap"], ["arm/base", "arm/upper"], ["arm/upper", "arm/hand"]]  # fmt: skip
    # A mesh that is used at one scale is written once: a floor, two walls alike, a hand and the visual.
    assert xml.count("<mesh ") == 4
    # An asset of the first format alone, in a scene of the second, needs no store.
    alone = {"version": 2, "name": "s", "world": {"size": [1, 1, 1]}, "bodies": [{"name": "b", "place": {"on": "world"}, "geoms": [{"type": "sphere", "radius": 0.1}]}]}  # fmt: skip
    assert read_scene(to_mjcf(validate(alone)))[1]["bodies"] == [{"name": "b", "free": True}]  # fmt: skip


def test_a_wide_scene_holds_more_assets_than_one_of_the_first_version(store):
    crate = kept(store, one_box(store, size=(0.1, 0.1, 0.1)))
    row = lambda n: {**scene(store), "world": {"size": [10, 10, 2]}, "bodies": [], "assets": [{"name": f"crate_{i}", "asset": crate, "pos": [0.2 * (i % 8), 0.2 * (i // 8), 0]} for i in range(n)]}  # noqa: E731  # fmt: skip
    _, facts = read_scene(to_mjcf(validate(row(64), store)))
    assert len(facts["assets"]) == 64
    with pytest.raises(SpecError, match="at most 64 assets"):
        validate(row(65), store)


def test_a_scene_of_many_triangles_is_refused_and_not_cut(store, monkeypatch):
    monkeypatch.setattr(compiling, "SCENE_BYTES", 3000)
    with pytest.raises(SpecError, match="too many triangles together"):
        to_mjcf(validate(scene(store), store))


def test_a_wide_scene_that_was_changed_is_refused(store):
    xml = to_mjcf(validate(with_robot(store), store))
    wall, seen = store.put(box()), store.put(ell())
    foreign = [
        (xml.replace(f'<mesh name="{wall}_0"', f'<mesh file="/etc/passwd" name="{wall}_0"'), "attributes the compiler does not write"),
        (xml.replace(f'<mesh name="{wall}_0"', '<mesh name="cup"'), "a mesh's name is not one"),
        (xml.replace("\t<asset>", '\t<asset>\n\t\t<texture file="x"/>'), "<texture> has attributes the compiler does not write"),
        (xml.replace("\t<asset>", '\t<asset file="x">'), "<asset> has attributes"),
        (xml.replace('inertia="shell"', 'inertia="exact"'), "a mesh's inertia"),
        (xml.replace(' inertia="convex" vertex="', ' inertia="convex" vertex="nan ', 1), "coordinates|a mesh's vertices"),
        (xml.replace(' face="', ' face="99 0 1 '), "a mesh's triangles"),
        (xml.replace(' face="', ' face="0 '), "a mesh's triangles"),
        (xml.replace(' face="', ' face="-1 0 1 '), "a mesh's triangles"),
        (xml.replace(f'mesh="{wall}_0"', f'mesh="{wall}_9"'), "a mesh the scene does not have"),
        (xml.replace(f'type="mesh" mesh="{wall}_0"', f'type="mesh" mesh="{seen}_2"'), "a mesh the scene does not have, or one that is only seen"),
        (xml.replace('contype="0"', 'contype="1"'), "touches something"),
        (xml.replace(' group="2"', ' group="1"'), "touches something"),
        (xml.replace('name="tray/body/0"', 'name="tray/body/1"'), "not named after its link"),
        (xml.replace("</worldbody>", "</worldbody><actuator/>"), "other elements|<actuator>"),
        (xml.replace("\t<contact>", "\t<contact>\n\t\t<pair/>"), "<pair> where the compiler writes <exclude>"),
        (xml.replace('body2="arm/upper"', 'body2="tray/body"'), "not two links of one asset"),
        (xml.replace('body2="arm/upper"', 'body2="pi_ground"'), "not two links of one asset"),
        (xml.replace('data="arm"', 'data="tray"'), "robot is not the last"),
        (xml.replace('name="wrist"', 'name="front"'), "two of one name"),
        (xml.replace('resolution="320 240"', 'resolution="320"'), "resolution"),
        (xml.replace('fovy="60.0"', 'fovy="60.0" user="1"'), "attributes the compiler does not write"),
        (xml.replace("fullinertia", "diaginertia"), "attributes the compiler does not write"),
        (xml.replace(' multiccd="enable"', ""), "multiccd"),
        (xml.replace(' multiccd="enable"', ' multiccd="disable"'), "contact flag"),
        (xml.replace('name="pi_scene_robot"', 'name="other"'), "custom text"),
        (xml.replace('name="pi_scene_format" data="2.0"', 'name="pi_scene_format" data="1.0"'), "where the compiler writes 4"),
    ]  # fmt: skip
    for text, why in foreign:
        assert text != xml, why
        with pytest.raises(SceneError, match=why):
            read_scene(text)


# ---------------------------------------------------------------------------
# Overlap of convex pieces


def shapes_of(kind, size, pos, mat, points=None) -> overlap.Shapes:
    mesh_ = None if points is None else np.array([0])
    return overlap.Shapes(np.array([kind]), np.array([size], float), np.array([pos], float), np.array([mat], float), mesh_, () if points is None else (points,))  # fmt: skip


def turned(rng) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else -q


def deep(a, b, over=0.0) -> float:
    # One Shapes holds both, as a model's do; a mesh is there for either.
    value, _ = overlap.depths(a, b, over)
    return float(value[0])


def test_a_mesh_box_is_as_deep_in_everything_as_the_box_it_is():
    rng = np.random.default_rng(1)
    half = np.array([0.1, 0.2, 0.05])
    points = (CUBE * 2 - 1) * half
    others = {
        overlap.BOX: [0.08, 0.1, 0.12],
        overlap.SPHERE: [0.1, 0, 0],
        overlap.CAPSULE: [0.05, 0.12, 0],
        overlap.CYLINDER: [0.07, 0.1, 0],
        overlap.PLANE: [0, 0, 0],
    }
    into = 0
    for kind, size in others.items():
        for _ in range(60):
            m, n, at = turned(rng), turned(rng), rng.normal(size=3) * 0.13
            other = shapes_of(kind, size, at, n)
            box_ = shapes_of(overlap.BOX, half, [0, 0, 0], m)
            as_mesh = shapes_of(overlap.MESH, half, [0, 0, 0], m, points)
            want, got = deep(other, box_), deep(other, as_mesh)
            assert math.isclose(got, deep(as_mesh, other), abs_tol=1e-12)
            into += want > 0
            if want > 0 or got > 0:
                assert abs(want - got) < 2e-4, (kind, want, got)
    assert into > 100
    # Two meshes, against two boxes.
    for _ in range(60):
        m, n, at = turned(rng), turned(rng), rng.normal(size=3) * 0.13
        want = deep(shapes_of(overlap.BOX, half, [0, 0, 0], m), shapes_of(overlap.BOX, half, at, n))  # fmt: skip
        got = deep(shapes_of(overlap.MESH, half, [0, 0, 0], m, points), shapes_of(overlap.MESH, half, at, n, points))  # fmt: skip
        assert abs(max(want, 0) - max(got, 0)) < 1e-9


def test_a_ball_beside_a_corner_is_apart_by_the_way_to_the_corner():
    points = CUBE * 2 - 1
    cube = shapes_of(overlap.MESH, [1, 1, 1], [0, 0, 0], np.eye(3), points)
    # No face parts them: the corner is nearest, at sqrt(3) * 0.1.
    for r, out in ((0.17, -1), (0.18, 1)):
        ball = shapes_of(overlap.SPHERE, [r, 0, 0], [1.1, 1.1, 1.1], np.eye(3))
        got = deep(ball, cube)
        assert got * out > 0
        if got > 0:
            assert math.isclose(got, r - math.sqrt(3) * 0.1, abs_tol=1e-9)
    # A shape that is not the same both ways: a wedge, from its thick side and from its thin one.
    wedge = np.array([[0, -1, 0], [0, 1, 0], [0, -1, 1], [0, 1, 1], [3, -1, 0], [3, 1, 0]], float)  # fmt: skip
    solid = shapes_of(overlap.MESH, [0, 0, 0], [0, 0, 0], np.eye(3), wedge)
    probe = lambda x, z: deep(shapes_of(overlap.SPHERE, [0.1, 0, 0], [x, 0, z], np.eye(3)), solid)  # noqa: E731  # fmt: skip
    assert math.isclose(probe(-0.05, 0.5), 0.05, abs_tol=1e-9)
    assert probe(3.05, 0.5) < 0 < probe(3.05, 0.0)
    ground = shapes_of(overlap.PLANE, [0, 0, 0], [0, 0, 0.25], np.eye(3))
    assert math.isclose(deep(ground, solid), 0.25)


# ---------------------------------------------------------------------------
# MuJoCo


@pytest.fixture
def mujoco():
    return pytest.importorskip("mujoco")


def audited(store, value, **options) -> dict:
    from pi_embodied_services.scenes.audit import audit

    return audit(to_mjcf(validate(value, store)), **options)


def test_mujoco_has_the_scene_the_spec_gives(mujoco, store):
    made = validate(with_robot(store), store)
    model = mujoco.MjModel.from_xml_string(to_mjcf(made))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    at = {t["name"]: t for t in [*made.bodies, *made.assets, made.robot]}
    # Every shape's box is where the spec's reader has it, meshes included.
    for name in ("tray", "arm"):
        thing = at[name]
        for link, i, low, high in asset_spec.rest_boxes(thing["spec"], thing["pos"], thing["quat"]):  # fmt: skip
            g = model.geom(f"{name}/{link}_{i}").id
            if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            m = model.geom_dataid[g]
            points = model.mesh_vert[model.mesh_vertadr[m] :][: model.mesh_vertnum[m]]
            world = points @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
            assert np.allclose(world.min(axis=0), low, atol=1e-6)
            assert np.allclose(world.max(axis=0), high, atol=1e-6)
    assert math.isclose(model.body("tray/body").mass[0], 1.5)
    assert np.allclose(sorted(model.body("tray/body").inertia), [0.02, 0.03, 0.04])
    joint = model.joint("arm/spin")
    assert not joint.limited[0] and model.njnt == 4 and model.ncam == 2
    assert math.isclose(data.joint("tray/hinge").qpos[0], 0.5)
    assert tuple(model.cam_resolution[0]) == (320, 240) and model.cam_fovy[0] == 60
    # The joint's own turn: its axis x is the parent's y.
    assert np.allclose(data.joint("arm/spin").xaxis, [0, 1, 0], atol=1e-6)
    seen = model.geom("tray/body/0")
    assert seen.contype[0] == seen.conaffinity[0] == 0
    assert np.allclose(data.body("arm/hand").xpos, [-1, 0, 0.4], atol=1e-6)


def test_a_scene_of_placed_things_stands(mujoco, store):
    report = audited(store, with_robot(store))
    assert report["passed"], report["reasons"]
    assert report["start"]["count"] == 0 and report["start"]["deepest"] < 1e-5
    # What stands on a mesh stands on more than one point of it, and does not sink in.
    assert report["bodies"]["cup"]["moved"] < 2e-3
    assert report["assets"]["tray"]["moved"] < 2e-3


def test_the_audit_sees_a_mesh_in_a_thing_and_not_what_never_touches(mujoco, store):
    # A cup through the tray's wall.
    value = scene(store)
    value["bodies"][1] = {**value["bodies"][1], "pos": [0.1, 0.1, 0.42]}
    del value["bodies"][1]["place"]
    report = audited(store, value)
    names = {frozenset((p["a"], p["b"])) for p in report["start"]["penetrations"]}
    assert not report["passed"] and frozenset(("cup_0", "tray/body_0")) in names
    # The flap in the tray's body: free of it as the record says, and in it without that.
    bent = tray(store)
    bent["joints"][0]["origin"][0] = 0.17
    value = scene(store, bodies=scene(store)["bodies"][:1])
    value["assets"][0]["asset"] = kept(store, bent)
    assert audited(store, value)["start"]["count"] == 0
    del bent["contact_free"]
    value["assets"][0]["asset"] = kept(store, bent)
    assert audited(store, value)["start"]["count"] >= 1


def test_the_audit_sees_a_mesh_leave_the_world(mujoco, store):
    value = {
        "version": 2,
        "name": "edge",
        "world": {"size": [1, 1, 1]},
        "bodies": [],
        "assets": [{"name": "crate", "asset": kept(store, one_box(store)), "pos": [-0.1, -0.1, 0.0]}],
    }  # fmt: skip
    report = audited(store, value)
    assert report["passed"] and report["left_world"] == []
    # The ground is as good as a slope now, and the crate slides over its end.
    value["world"]["gravity"] = [15.0, 0, -9.81]
    assert audited(store, value)["left_world"] == ["crate"]


def test_a_long_mesh_is_no_wider_than_it_is(mujoco, store):
    # A rod of 0.9 m in a world of 1 m: its box is its vertices', not a ball's around it.
    rod = one_box(store, size=(0.9, 0.04, 0.04))
    value = {"version": 2, "name": "rod", "world": {"size": [1, 0.2, 0.2]}, "bodies": [], "assets": [{"name": "rod", "asset": kept(store, rod), "pos": [-0.45, -0.02, 0]}]}  # fmt: skip
    report = audited(store, value)
    assert report["passed"], report["reasons"]
    # It slides along itself: its end is out of the world long before its middle is.
    value["world"]["gravity"] = [18.0, 0, -9.81]
    report = audited(store, value, settle_s=0.15)
    assert report["left_world"] == ["rod"]
    assert report["assets"]["rod"]["pos"][0] + 0.45 < 0.3


def test_the_model_of_an_asset_alone_loads(mujoco, store):
    asset = asset_spec.validate(tray(store), store=store)
    model = mujoco.MjModel.from_xml_string(asset_mjcf(asset))
    assert model.nmesh == 3 and model.nexclude == 1 and model.njnt == 2


def test_the_job_writes_a_scene_from_the_store_and_a_scene_env_takes_it(mujoco, store, tmp_path):  # fmt: skip
    given = tmp_path / "spec.json"
    given.write_text(json.dumps(with_robot(store)))
    run = lambda out, *more: subprocess.run([sys.executable, "-m", "pi_embodied_services.scenes.gen", "--spec", str(given), "--out", str(tmp_path / out), "--settle", "0.2", *more], capture_output=True, text=True, cwd=Path(__file__).parents[1])  # noqa: E731  # fmt: skip
    refused = run("none")
    assert refused.returncode == 4 and "no store was named" in refused.stderr
    done = run("out", "--store", str(store.root))
    assert done.returncode == 0, done.stderr
    account = json.loads((tmp_path / "out" / "scene.json").read_text())
    assert account["format"] == 2 and account["passed"] and account["robot"] == "arm"
    assert account["cameras"] == ["front", "wrist"] and account["assets"] == 1
    assert set(account["files"]) >= {store.put(box()), store.put(ell())}
    pytest.importorskip("gymnasium")
    from pi_embodied_services.scenes.env import SceneEnv

    env = SceneEnv(str(tmp_path / "out" / "scene.xml"), start=[1.2, 1.2])
    env.reset(seed=0)
    env.step(np.zeros(2, dtype=np.float32))
    assert env.model.nmesh == 4
