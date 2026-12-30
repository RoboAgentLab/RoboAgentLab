"""A GLB file (glTF 2.0, https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html) read into coloured triangles: what the
libraries of objects and the models that make one deliver.

:func:`parts` gives one :class:`Part` for each primitive of triangles of the file's scene, where its nodes put it, in
the file's own axes (y is up) and unit (a metre). This is a reader of the file's bytes alone: everything must be in
its one binary chunk, a file or an address it names is never opened, and every offset and count is held to the bytes that
are there before anything is made of them. Refused is a file that needs an extension this reader has not (Draco,
meshopt), and sparse numbers. Animations, skins (a mesh is shown as it was drawn), cameras, lights, and every
picture but the base colour's are left out, and :func:`parts` says so in ``left_out``.

Needs numpy.
"""

from __future__ import annotations

import collections
import json
import math
import struct
from dataclasses import dataclass

import numpy as np

from pi_embodied_services.scenes import mesh
from pi_embodied_services.scenes import spec as base
from pi_embodied_services.scenes.spec import SpecError

GLB_BYTES = 64 << 20
JSON_BYTES = 16 << 20
MAX_NODES = 10_000
MAX_DEPTH = 64
#: Extensions a file may need: they are read here, or change only how light falls.
KNOWN = ("KHR_texture_transform", "KHR_materials_pbrSpecularGlossiness", "KHR_materials_unlit", "KHR_materials_specular", "KHR_materials_ior", "KHR_materials_emissive_strength")  # fmt: skip
_TYPES = {5120: "<i1", 5121: "<u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_WIDE = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
#: Triangles, a strip of them, a fan.
_MODES = (4, 5, 6)


@dataclass(frozen=True)
class Part:
    """Triangles of one look: their corners (M, 3, 3), texture coordinates (M, 3, 2) with ``v`` 0 at the top of the
    picture, or None, the colour, the picture's bytes as they came, or None, and how rough and metallic it is."""

    corners: np.ndarray
    uv: np.ndarray | None = None
    rgba: tuple[float, ...] = (0.8, 0.8, 0.8, 1.0)
    picture: bytes | None = None
    roughness: float | None = None
    metallic: float | None = None


def _whole(value, what: str, most: int, least: int = 0) -> int:
    if type(value) is not int or not least <= value <= most:
        raise SpecError(f"the GLB's {what} is not a whole number in [{least}, {most}]")
    return value


def _numbers(value, n: int, what: str, plain) -> list[float]:
    return base._vector(list(plain) if value is None else value, f"the GLB's {what}", n, -1e6, 1e6)  # fmt: skip


def _object(value, what: str) -> dict:
    if not isinstance(value, dict):
        raise SpecError(f"the GLB's {what} is no object")
    return value


def srgb(c: float) -> float:
    """A share of light as the share of a screen's colour that shows it."""
    c = min(max(c, 0.0), 1.0)
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


class _File:
    def __init__(self, raw: bytes):
        if len(raw) > GLB_BYTES:
            raise SpecError(f"the GLB is {len(raw)} bytes; at most {GLB_BYTES} are taken")  # fmt: skip
        if len(raw) < 20 or raw[:4] != b"glTF":
            raise SpecError("the file is no GLB")
        version, length = struct.unpack_from("<II", raw, 4)
        if version != 2 or length != len(raw):
            raise SpecError("the file is no GLB of version 2, or is cut off")
        chunks, at = [], 12
        while at < len(raw):
            if len(raw) - at < 8:
                raise SpecError("the GLB ends within a chunk")
            n, kind = struct.unpack_from("<I4s", raw, at)
            if n > len(raw) - at - 8:
                raise SpecError("the GLB ends within a chunk")
            chunks.append((kind, at + 8, n))
            at += 8 + n
        if not chunks or chunks[0][0] != b"JSON" or chunks[0][2] > JSON_BYTES:
            raise SpecError("the GLB does not begin with its description, or that is too long")  # fmt: skip
        _, at, n = chunks[0]
        try:
            self.head = json.loads(raw[at : at + n].decode("utf-8"), parse_constant=base._constant)  # fmt: skip
        except (UnicodeDecodeError, RecursionError, ValueError):
            raise SpecError("the GLB's description is no JSON") from None
        _object(self.head, "description")
        self.bin = b""
        if len(chunks) > 1 and chunks[1][0] == b"BIN\0":
            _, at, n = chunks[1]
            self.bin = raw[at : at + n]
        needs = self.head.get("extensionsRequired", [])
        if not isinstance(needs, list) or any(not isinstance(e, str) for e in needs):
            raise SpecError("the GLB's extensionsRequired is no list of names")
        missing = sorted(set(needs) - set(KNOWN))
        if missing:
            raise SpecError(f"the GLB needs {', '.join(e[:60] for e in missing[:5])}, which this reader has not")  # fmt: skip
        self.left_out: collections.Counter = collections.Counter()

    def item(self, of: str, index) -> dict:
        found = self.head.get(of, [])
        if not isinstance(found, list):
            raise SpecError(f"the GLB's {of} is no list")
        return _object(found[_whole(index, f"number of one of its {of}", len(found) - 1)], of)  # fmt: skip

    def view(self, index) -> tuple[int, int, int]:
        """Where a buffer view is in the binary chunk, how long it is, and its stride (0: none given)."""
        v = self.item("bufferViews", index)
        if _whole(v.get("buffer"), "buffer", 0) == 0 and "uri" in self.item("buffers", 0):  # fmt: skip
            raise SpecError("the GLB has its numbers in another file: one that is whole is taken")  # fmt: skip
        at = _whole(v.get("byteOffset", 0), "byteOffset", len(self.bin))
        n = _whole(v.get("byteLength"), "byteLength", len(self.bin) - at)
        return at, n, _whole(v.get("byteStride", 0), "byteStride", 252)

    def array(self, index, wide: str, kinds: tuple[int, ...], what: str) -> np.ndarray:
        """The numbers of an accessor, (count, width). Whole numbers that stand for shares of one are made such."""
        a = self.item("accessors", index)
        if "sparse" in a or "bufferView" not in a:
            raise SpecError(f"the GLB's {what} is sparse, which this reader has not")
        kind = a.get("componentType")
        if a.get("type") != wide or type(kind) is not int or kind not in kinds:
            raise SpecError(f"the GLB's {what} is of a type this reader has not")
        count = _whole(a.get("count"), f"count of {what}", 3 * mesh.MAX_TRIANGLES, 1)
        at, n, stride = self.view(a["bufferView"])
        size = np.dtype(_TYPES[kind]).itemsize
        row = size * _WIDE[wide]
        stride = stride or row
        start = _whole(a.get("byteOffset", 0), "byteOffset", n)
        if stride < row or start + stride * (count - 1) + row > n:
            raise SpecError(f"the GLB's {what} goes on after the end of its bytes")
        out = np.ndarray((count, _WIDE[wide]), _TYPES[kind], self.bin, at + start, (stride, size))  # fmt: skip
        if a.get("normalized") is True and kind != 5126:
            out = out / float(np.iinfo(out.dtype).max)
        return out

    def texture(self, given, uv_of):
        """The bytes of the picture a material names, and the texture coordinates for it; None when there is none."""
        info = _object(given, "texture of a material")
        t = self.item("textures", info.get("index"))
        if "source" not in t:
            self.left_out["picture of another format"] += 1
            return None
        image = self.item("images", t["source"])
        if "bufferView" not in image:
            self.left_out["picture in another file"] += 1
            return None
        if image.get("mimeType") not in ("image/png", "image/jpeg"):
            self.left_out["picture of another format"] += 1
            return None
        more = _object(_object(info.get("extensions", {}), "extensions").get("KHR_texture_transform", {}), "texture transform")  # fmt: skip
        uv = uv_of(_whole(more.get("texCoord", info.get("texCoord", 0)), "texCoord", 7))
        if uv is None:
            self.left_out["picture without texture coordinates"] += 1
            return None
        if more:
            (ox, oy), (sx, sy) = (_numbers(more.get(k), 2, k, p) for k, p in (("offset", (0, 0)), ("scale", (1, 1))))  # fmt: skip
            turn = _numbers([more.get("rotation", 0)], 1, "rotation", ())[0]
            c, s = math.cos(turn), math.sin(turn)
            u, v = uv[..., 0] * sx, uv[..., 1] * sy
            uv = np.stack([c * u + s * v + ox, -s * u + c * v + oy], axis=-1)
        at, n, _ = self.view(image["bufferView"])
        return self.bin[at : at + n], uv

    def look(self, index, uv_of) -> dict:
        """What the part has of its material."""
        if index is None:
            return {}
        m = self.item("materials", index)
        for key in ("normalTexture", "occlusionTexture", "emissiveTexture"):
            if key in m:
                self.left_out[key] += 1
        shiny = _object(m.get("extensions", {}), "extensions").get("KHR_materials_pbrSpecularGlossiness")  # fmt: skip
        out = {}
        if "pbrMetallicRoughness" not in m and shiny is not None:
            p, colour, picture = _object(shiny, "material"), "diffuseFactor", "diffuseTexture"  # fmt: skip
        else:
            p, colour, picture = _object(m.get("pbrMetallicRoughness", {}), "material"), "baseColorFactor", "baseColorTexture"  # fmt: skip
            if "metallicRoughnessTexture" in p:
                # The factors are only what the picture is multiplied by, and say nothing alone.
                self.left_out["metallicRoughnessTexture"] += 1
            else:
                for key in ("roughness", "metallic"):
                    share = _numbers([p.get(f"{key}Factor", 1)], 1, f"{key}Factor", ())[0]  # fmt: skip
                    out[key] = min(max(share, 0.0), 1.0)
        rgba = _numbers(p.get(colour), 4, colour, (1, 1, 1, 1))
        out["rgba"] = (*(srgb(c) for c in rgba[:3]), min(max(rgba[3], 0.0), 1.0))
        if m.get("alphaMode", "OPAQUE") != "BLEND":
            out["rgba"] = (*out["rgba"][:3], 1.0)
        got = self.texture(p[picture], uv_of) if picture in p else None
        if got is not None:
            out["picture"], out["uv"] = got
        return out

    def primitive(self, p: dict, turn: np.ndarray) -> Part | None:
        mode = p.get("mode", 4)
        if type(mode) is not int or mode not in _MODES:
            self.left_out["points or lines"] += 1
            return None
        if p.get("targets"):
            self.left_out["morph target"] += 1
        has = _object(p.get("attributes"), "attributes of a primitive")
        points = self.array(has.get("POSITION"), "VEC3", (5126,), "positions").astype(np.float64)  # fmt: skip
        if "indices" in p:
            index = self.array(p["indices"], "SCALAR", (5121, 5123, 5125), "indices")[:, 0].astype(np.int64)  # fmt: skip
            if index.max() >= len(points):
                raise SpecError("the GLB names a vertex it does not have")
        else:
            index = np.arange(len(points))
        if mode == 4:
            if len(index) % 3:
                raise SpecError("the GLB's triangles have not three corners each")
            faces = index.reshape(-1, 3)
        elif len(index) < 3:
            return None
        elif mode == 5:
            faces = np.stack([index[:-2], index[1:-1], index[2:]], axis=1)
            faces[1::2] = faces[1::2][:, [1, 0, 2]]
        else:
            faces = np.stack([np.full(len(index) - 2, index[0]), index[1:-1], index[2:]], axis=1)  # fmt: skip

        def uv_of(k: int):
            if f"TEXCOORD_{k}" not in has:
                return None
            uv = self.array(has[f"TEXCOORD_{k}"], "VEC2", (5121, 5123, 5126), "texture coordinates")  # fmt: skip
            if len(uv) != len(points):
                raise SpecError("the GLB has not a texture coordinate for each vertex")
            return uv.astype(np.float64)[faces]

        corners = (points @ turn[:3, :3].T + turn[:3, 3])[faces]
        if np.linalg.det(turn[:3, :3]) < 0:
            # A mirrored part would be seen from inside.
            faces = faces[:, ::-1]
            corners = corners[:, ::-1]
        return Part(corners, **self.look(p.get("material"), uv_of))

    def matrix(self, node: dict) -> np.ndarray:
        if "matrix" in node:
            return np.array(_numbers(node["matrix"], 16, "matrix", ())).reshape(4, 4).T
        x, y, z, w = _numbers(node.get("rotation"), 4, "rotation", (0, 0, 0, 1))
        long = math.sqrt(x * x + y * y + z * z + w * w)
        if long < 1e-6:
            raise SpecError("the GLB has a rotation that is none")
        out = np.eye(4)
        rows = np.array(base._matrix([c / long for c in (w, x, y, z)]))
        out[:3, :3] = rows * _numbers(node.get("scale"), 3, "scale", (1, 1, 1))
        out[:3, 3] = _numbers(node.get("translation"), 3, "translation", (0, 0, 0))
        return out

    def parts(self) -> list[Part]:
        nodes = self.head.get("nodes", [])
        if not isinstance(nodes, list) or len(nodes) > MAX_NODES:
            raise SpecError(f"the GLB has over {MAX_NODES} nodes, or none that are a list")  # fmt: skip
        for key in ("animations", "skins", "cameras"):
            if self.head.get(key):
                self.left_out[key] += 1
        if self.head.get("scenes"):
            front = self.item("scenes", self.head.get("scene", 0)).get("nodes", [])
        else:
            front = list(range(len(nodes)))
            below = {c for n in nodes if isinstance(n, dict) for c in n.get("children", []) if type(c) is int}  # fmt: skip
            front = [i for i in front if i not in below]
        out, seen, triangles = [], set(), 0
        waiting = [(i, np.eye(4), 0) for i in self._list(front)]
        while waiting:
            index, turn, depth = waiting.pop(0)
            node = self.item("nodes", index)
            if index in seen or depth > MAX_DEPTH:
                raise SpecError("the GLB's nodes are no tree, or one too deep")
            seen.add(index)
            turn = turn @ self.matrix(node)
            waiting += [(i, turn, depth + 1) for i in self._list(node.get("children", []))]  # fmt: skip
            if "mesh" not in node:
                continue
            for p in self._list(self.item("meshes", node["mesh"]).get("primitives", [])):  # fmt: skip
                part = self.primitive(_object(p, "primitive"), turn)
                if part is None:
                    continue
                triangles += len(part.corners)
                if triangles > mesh.MAX_TRIANGLES:
                    raise SpecError(f"the GLB has over {mesh.MAX_TRIANGLES} triangles: make them fewer first")  # fmt: skip
                out.append(part)
        if not out:
            raise SpecError("the GLB has no triangle")
        return out

    @staticmethod
    def _list(value) -> list:
        if not isinstance(value, list):
            raise SpecError("the GLB has something else where a list is")
        return value


def parts(raw: bytes) -> tuple[list[Part], dict[str, int]]:
    """The parts of a GLB's scene, and what was left out of it, each with how often. SpecError when it is refused."""
    file = _File(raw)
    out = file.parts()
    return out, dict(sorted(file.left_out.items()))
