"""A store of asset files by their content (``infra/gen_asset``): mesh files, textures and asset records.

A file is kept under the SHA-256 of its bytes, ``<root>/<first two digits>/<digest>``, and is only ever asked
for by that digest. So no text of a spec is a path: what is not 64 lower-case hexadecimal digits is refused
before the disk is looked at. A file is read in one piece, up to a limit the caller names, and its bytes are
digested again: a symbolic link in its place, or one that was changed since, is refused and not used.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
import tempfile
from pathlib import Path

from pi_embodied_services.scenes.spec import SpecError

DIGEST = re.compile(r"[0-9a-f]{64}\Z")


class AssetStore:
    """The files under ``root``. Reading makes nothing; :meth:`put` makes the directories it needs."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        #: The shapes made of this store's files while one scene is read, by what they are (``asset_record.py``);
        #: None when nobody shares them.
        self.shapes: dict | None = None
        self.triangles = 0
        self.hulls = 0
        #: The digests of its pictures that were found sound.
        self.pictures: set[str] = set()

    def for_one_scene(self) -> AssetStore:
        """The same files, for the things of one scene to share the shapes they make of them."""
        out = AssetStore(self.root)
        out.shapes = {}
        return out

    def _path(self, digest: str) -> Path:
        if not isinstance(digest, str) or not DIGEST.match(digest):
            raise SpecError("a file of the asset store is named by its SHA-256, 64 digits 0-9 a-f")  # fmt: skip
        return self.root / digest[:2] / digest

    def put(self, raw: bytes) -> str:
        """Keep these bytes; their digest."""
        digest = hashlib.sha256(raw).hexdigest()
        path = self._path(digest)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Whole or not at all, and never through a link that is there: the name is replaced, not written to.
        fd, made = tempfile.mkstemp(dir=path.parent, prefix=".put-")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(raw)
            os.chmod(made, 0o644)
            os.replace(made, path)
        except BaseException:
            os.unlink(made)
            raise
        return digest

    def get(self, digest: str, limit: int, what: str) -> bytes:
        """The bytes of this digest; SpecError when the store has none, or they are over ``limit`` or no longer it."""
        path = self._path(digest)
        try:
            # A pipe in the file's place would block the open without O_NONBLOCK.
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            raise SpecError(f"{what} {digest} is not in the asset store") from None
        except OSError as e:
            raise SpecError(f"{what} {digest} cannot be read from the asset store: {os.strerror(e.errno)}") from None  # fmt: skip
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise SpecError(f"{what} {digest} is no file in the asset store")
            with os.fdopen(fd, "rb", closefd=False) as f:
                raw = f.read(limit + 1)
        finally:
            os.close(fd)
        if len(raw) > limit:
            raise SpecError(f"{what} {digest} is over the {limit} bytes that are taken")
        if hashlib.sha256(raw).hexdigest() != digest:
            raise SpecError(f"{what} {digest} was changed in the asset store: its bytes have another SHA-256")  # fmt: skip
        return raw
