"""The pictures a scene's materials are painted with (``infra/gen_scene``, ``infra/gen_asset``).

    python -m pi_embodied_services.scenes.picture --file wood.jpg --store <dir>

puts one into the asset store and prints ``{"texture": "<SHA-256>", "size": [w, h]}`` (exit 4 when it is refused).

A texture is a file of the asset store (``asset_store.py``), named by its SHA-256 like a mesh, and there it is of one
plain kind: a PNG of 8-bit RGB, not interlaced, with the chunks IHDR, IDAT and IEND and no other. :func:`make` turns the
bytes of a PNG or a JPEG into one (it needs Pillow; colour profiles, text and transparency are left behind), and
:func:`check` holds a file to it, with the standard library alone. So what decodes a texture later, MuJoCo or a viewer,
is only ever handed the one form.
"""

from __future__ import annotations

import argparse
import io
import json
import struct
import sys
import zlib

from pi_embodied_services.scenes.spec import SpecError

#: The longest picture file read or kept.
PICTURE_BYTES = 64 << 20
#: Pixels along an edge: of a picture that is read, and of one that is kept (a larger one is made smaller).
MAX_READ = 16384
MAX_SIDE = 4096
_MAGIC = b"\x89PNG\r\n\x1a\n"
#: Width, height, then 8 bits, RGB, and the one way to pack, to filter and not to interlace.
_HEAD = struct.Struct(">II5B")
_KIND = (8, 2, 0, 0, 0)


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))  # fmt: skip


def png(width: int, height: int, rgb: bytes) -> bytes:
    """The file of these pixels, row by row from the top: the same pixels give the same bytes with one zlib."""
    if len(rgb) != 3 * width * height:
        raise ValueError(f"{width} x {height} pixels are not {len(rgb)} bytes")
    rows = b"".join(b"\0" + rgb[y * 3 * width : (y + 1) * 3 * width] for y in range(height))  # fmt: skip
    return _MAGIC + _chunk(b"IHDR", _HEAD.pack(width, height, *_KIND)) + _chunk(b"IDAT", zlib.compress(rows, 6)) + _chunk(b"IEND", b"")  # fmt: skip


def check(raw: bytes, what: str = "the texture") -> tuple[int, int]:
    """The width and height of a texture of the store; SpecError when the file is not of the one kind."""

    def refuse(why: str):
        raise SpecError(f"{what} is no texture of the store: {why} (scenes.picture makes one of a PNG or a JPEG)")  # fmt: skip

    if len(raw) > PICTURE_BYTES:
        refuse(f"it is {len(raw)} bytes, over {PICTURE_BYTES}")
    if not raw.startswith(_MAGIC):
        refuse("it is no PNG")
    at, kinds, packed, size = len(_MAGIC), [], [], (0, 0)
    while at < len(raw):
        if len(raw) - at < 12:
            refuse("it ends within a chunk")
        (n,), kind = struct.unpack_from(">I", raw, at), raw[at + 4 : at + 8]
        data = raw[at + 8 : at + 8 + n]
        if len(raw) - at < 12 + n or raw[at + 8 + n : at + 12 + n] != struct.pack(">I", zlib.crc32(kind + data)):  # fmt: skip
            refuse("a chunk is cut off or damaged")
        at += 12 + n
        if not kinds:
            if kind != b"IHDR" or n != _HEAD.size:
                refuse("its first chunk is no header")
            width, height, *form = _HEAD.unpack(data)
            if tuple(form) != _KIND:
                refuse("it is not 8-bit RGB without interlacing")
            if not (1 <= width <= MAX_SIDE and 1 <= height <= MAX_SIDE):
                refuse(f"it is {width} x {height}; at most {MAX_SIDE} pixels an edge are taken")  # fmt: skip
            size = width, height
        elif kind == b"IDAT" and kinds[-1] in (b"IHDR", b"IDAT"):
            packed.append(data)
        elif not (kind == b"IEND" and kinds[-1] == b"IDAT" and not n and at == len(raw)):  # fmt: skip
            refuse(f"it has a chunk {kind!r} there")
        kinds.append(kind)
    if kinds[-1:] != [b"IEND"]:
        refuse("it does not end")
    # No more is unpacked than the picture has, whatever the file would come to.
    row = 1 + 3 * size[0]
    unpack = zlib.decompressobj()
    try:
        rows = unpack.decompress(b"".join(packed), row * size[1] + 1)
    except zlib.error:
        refuse("its pixels cannot be unpacked")
    if len(rows) != row * size[1] or not unpack.eof or unpack.unused_data:
        refuse("it has not as many pixels as it says")
    if max(rows[::row]) > 4:
        refuse("a row has a filter there is none of")
    return size


def make(raw: bytes, what: str = "the picture") -> bytes:
    """The texture of a PNG's or a JPEG's bytes. SpecError when they are neither, ImportError without Pillow."""
    try:
        from PIL import Image
    except ImportError:
        raise ImportError("a texture is made with Pillow (pip install pillow)") from None  # fmt: skip
    if len(raw) > PICTURE_BYTES:
        raise SpecError(f"{what} is {len(raw)} bytes; at most {PICTURE_BYTES} are taken")  # fmt: skip
    try:
        with Image.open(io.BytesIO(raw), formats=("PNG", "JPEG")) as image:
            # Only the header has been read so far.
            if max(image.size) > MAX_READ or image.size[0] * image.size[1] > Image.MAX_IMAGE_PIXELS:  # fmt: skip
                raise SpecError(f"{what} is {image.size[0]} x {image.size[1]} pixels: too large")  # fmt: skip
            image.load()
            plain = image.convert("RGB")
    except SpecError:
        raise
    except Exception as e:
        # Pillow raises many kinds for a damaged file, SyntaxError among them.
        raise SpecError(f"{what} is no PNG or JPEG that can be read: {type(e).__name__}") from None  # fmt: skip
    if max(plain.size) > MAX_SIDE:
        plain.thumbnail((MAX_SIDE, MAX_SIDE))
    return png(*plain.size, plain.tobytes())


def main(argv=None) -> int:
    from pi_embodied_services.scenes.asset_store import AssetStore

    ap = argparse.ArgumentParser(description="A picture as a texture of the asset store.")  # fmt: skip
    ap.add_argument("--file", required=True)
    ap.add_argument("--store", required=True)
    a = ap.parse_args(argv)
    try:
        with open(a.file, "rb") as f:
            made = make(f.read(PICTURE_BYTES + 1))
        size = check(made)
        print(json.dumps({"texture": AssetStore(a.store).put(made), "size": size}))
    except (ValueError, OSError, ImportError) as e:
        print(f"scenes.picture: {e}", file=sys.stderr)
        return 4 if isinstance(e, SpecError) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
