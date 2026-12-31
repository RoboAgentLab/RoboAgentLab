"""What the stages leave for one another (``infra/real2sim``): one file for each, with its numbers as arrays and the rest as JSON, so
that reading one runs nothing that is in it. A file is written beside its place and swapped in: one that is there is whole."""

from __future__ import annotations

import io
import json
import os
from dataclasses import fields, is_dataclass
from pathlib import Path

import numpy as np

from pi_embodied_services.scenes.mesh import Mesh
from pi_embodied_services.scenes.real2sim.capture import Hold
from pi_embodied_services.scenes.real2sim.collide import Collider
from pi_embodied_services.scenes.real2sim.cutouts import CutOut
from pi_embodied_services.scenes.real2sim.guess import Guess
from pi_embodied_services.scenes.real2sim.labels import Labels
from pi_embodied_services.scenes.real2sim.outlines import Outlines
from pi_embodied_services.scenes.real2sim.place import Placing
from pi_embodied_services.scenes.real2sim.placed import Placed, Shape
from pi_embodied_services.scenes.real2sim.shapes import Candidate
from pi_embodied_services.scenes.real2sim.surroundings import Surroundings
from pi_embodied_services.scenes.real2sim.things import Board, Joint, Spot, Thing
from pi_embodied_services.scenes.real2sim.track import Grasp, Way

#: What a file may hold, by name.
KINDS = {k.__name__: k for k in (Board, Candidate, Collider, CutOut, Grasp, Guess, Hold, Joint, Labels, Mesh, Outlines, Placed, Placing, Shape, Spot, Surroundings, Thing, Way)}  # fmt: skip


def write(path: Path, raw: bytes) -> None:
    """A file at once and whole."""
    path.parent.mkdir(parents=True, exist_ok=True)
    beside = path.with_name(f".{path.name}.{os.getpid()}")
    beside.write_bytes(raw)
    os.replace(beside, path)


def write_arrays(path: Path, arrays: dict[str, np.ndarray]) -> None:
    out = io.BytesIO()
    np.savez_compressed(out, **arrays)
    write(path, out.getvalue())


def save(path: Path, value) -> None:
    arrays: dict[str, np.ndarray] = {}

    def plain(x):
        if isinstance(x, np.ndarray):
            arrays[f"a{len(arrays)}"] = x
            return {"array": f"a{len(arrays) - 1}"}
        if isinstance(x, np.generic):
            return x.item()
        if is_dataclass(x):
            return {"kind": type(x).__name__, "has": {f.name: plain(getattr(x, f.name)) for f in fields(x)}}  # fmt: skip
        if isinstance(x, dict):
            return {"dict": [[plain(k), plain(v)] for k, v in x.items()]}
        if isinstance(x, tuple):
            return {"tuple": [plain(v) for v in x]}
        return [plain(v) for v in x] if isinstance(x, list) else x

    tree = np.frombuffer(json.dumps(plain(value)).encode(), np.uint8)
    write_arrays(path, {"tree": tree, **arrays})


def load(path: Path):
    with np.load(path, allow_pickle=False) as arrays:

        def whole(x):
            if isinstance(x, list):
                return [whole(v) for v in x]
            if not isinstance(x, dict):
                return x
            if "array" in x:
                return arrays[x["array"]]
            if "dict" in x:
                return {whole(k): whole(v) for k, v in x["dict"]}
            if "tuple" in x:
                return tuple(whole(v) for v in x["tuple"])
            return KINDS[x["kind"]](**{k: whole(v) for k, v in x["has"].items()})

        return whole(json.loads(arrays["tree"].tobytes()))
