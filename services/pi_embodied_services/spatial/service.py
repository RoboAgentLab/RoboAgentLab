# Copyright 2026 RoboAgentLab contributors
# SPDX-License-Identifier: Apache-2.0
"""``spatial`` as primitives of an env server (``--spatial``, pi's flag of that name).

- ``env.update_spatial``: look with one or more cameras now, and take in what they show: the voxels, the objects of
  the current detections, the followed points. Nothing is taken in between: the planner says when to look.
- ``env.query_map``, ``env.map_obstacles`` (``map``); ``env.view_objects`` (``graph``); ``env.estimate_pose``
  (``pose``); ``env.track_points`` (``points``).

The frames are ``utils/perception.Perception``'s, the ones its detection ids are cut from, so a mask, its depth
(an estimate, where ``env.enhance_depth`` made one) and the camera's pose belong together. ``env.reset`` starts the
episode's memory anew: empty, or as ``--map-load`` left it.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import numpy as np

from pi_embodied_services.spatial.objects import ObjectGraph, lift
from pi_embodied_services.spatial.options import bounds_of, parts_of
from pi_embodied_services.spatial.points import PointTracks
from pi_embodied_services.spatial.registration import Shape, register
from pi_embodied_services.spatial.views import DepthView
from pi_embodied_services.spatial.voxels import VoxelMap

#: The largest saved map and shape file read.
MAP_BYTES = 256 << 20
SHAPE_BYTES = 32 << 20
SHAPES = (".stl", ".obj", ".npy")
QUESTIONS = ("summary", "at", "where", "unseen", "nearest_free")


def _read(path: Path, most: int) -> bytes:
    if path.stat().st_size > most:
        raise ValueError(f"{path.name} is over {most >> 20} MB")
    return path.read_bytes()


def read_shape(path: Path) -> Shape:
    raw = _read(path, SHAPE_BYTES)
    if path.suffix.lower() == ".npy":
        import io

        return Shape.of_cloud(np.load(io.BytesIO(raw), allow_pickle=False))
    from pi_embodied_services.scenes.mesh import parse

    mesh = parse(raw, path.name)
    return Shape.of_mesh(mesh.vertices, mesh.faces)


class Spatial:
    """The parts one env server keeps; see the module doc."""

    def __init__(
        self,
        perception: Any,
        parts: tuple[str, ...],
        *,
        voxel: float = 0.02,
        bounds: tuple[Any, Any] | None = None,
        load: str = "",
        save: str = "",
        models: str = "",
    ) -> None:
        if not parts:
            raise ValueError("--spatial names no part")
        if (load or save) and "map" not in parts:
            raise ValueError("--map-load and --map-save go with --spatial map")
        self._perception, self.parts = perception, parts
        self._voxel, self._bounds = voxel, bounds
        self._save = Path(save) if save else None
        self._loaded = _read(Path(load), MAP_BYTES) if load else None
        self._shapes: dict[str, Path] = {}
        self._read: dict[str, Shape] = {}
        if "pose" in parts:
            if not models or not Path(models).is_dir():
                raise ValueError("--spatial pose needs --object-models, a folder of known shapes")  # fmt: skip
            for p in sorted(Path(models).iterdir()):
                if p.suffix.lower() in SHAPES and p.is_file():
                    if p.stem in self._shapes:
                        raise ValueError(f"--object-models: two files are named {p.stem}")  # fmt: skip
                    self._shapes[p.stem] = p
            if not self._shapes:
                raise ValueError(f"--object-models: no {', '.join(SHAPES)} file in it")
        self._digests = {
            name: hashlib.sha256(_read(p, SHAPE_BYTES)).hexdigest()
            for name, p in sorted(self._shapes.items())
        }
        self.reset()

    def reset(self) -> None:
        """The state an episode starts with."""
        self.map = self.graph = None
        self.points: dict[str, PointTracks] = {}
        more: dict[str, Any] = {}
        if "map" in self.parts:
            if self._loaded is not None:
                self.map, more = VoxelMap.from_bytes(self._loaded)
            else:
                self.map = VoxelMap(self._voxel, self._bounds)
        if "graph" in self.parts:
            saved = more.get("graph")
            self.graph = ObjectGraph.from_json(saved) if saved else ObjectGraph()

    def capabilities(self) -> dict[str, Any]:
        """What runs, with the digests of the files it started from: the caller's record names those, not paths."""
        out: dict[str, Any] = {"parts": list(self.parts), "cameras": self._perception.cameras}  # fmt: skip
        if self.map is not None:
            out["voxel"] = self.map.cell
            out["bounds"] = [list(c) for c in self._bounds] if self._bounds else None
            out["loaded"] = hashlib.sha256(self._loaded).hexdigest() if self._loaded else None  # fmt: skip
        if self._shapes:
            out["pose"], out["models"] = "registration", self._digests
        return out

    def methods(self) -> dict[str, Any]:
        on = set(self.parts)
        out: dict[str, Any] = {}
        if on - {"pose"}:
            out["env.update_spatial"] = self.update
        if "map" in on:
            out["env.query_map"] = self.query_map
            out["env.map_obstacles"] = self.map_obstacles
        if "graph" in on:
            out["env.view_objects"] = self.view_objects
        if "pose" in on:
            out["env.estimate_pose"] = self.estimate_pose
        if "points" in on:
            out["env.track_points"] = self.track_points
        return out

    # -- primitives ------------------------------------------------------------

    def _view(self, camera: str) -> DepthView:
        return DepthView.of(self._perception.posed(camera), camera)

    def _masks(self, camera: str, ids: Any) -> tuple[list[dict[str, Any]], list[str]]:
        """The current detections of a camera that have a mask and a name (all but the rejected, or ``ids``), and
        the ids left out for the lack of either."""
        book = self._perception.book
        rejected = set(book.rejected)
        wanted = [i for i in book.ids if i not in rejected] if ids is None else [str(i) for i in ids]  # fmt: skip
        out, left = [], []
        for i in wanted:
            item = book.get(i)
            if item.get("camera") != camera:
                continue
            name = str(item.get("phrase") or item.get("prompt") or "").strip()
            if item.get("mask") is None or not name:
                left.append(i)
                continue
            out.append({**item, "label": name})
        return out, left

    def update(
        self,
        cameras: list[str] | None = None,
        *,
        ids: list[str] | None = None,
        ignore_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Take in what ``cameras`` (default: the first) show now, with the current detections (``ids``: only
        these). The pixels of ``ignore_ids`` (the robot's own hand, say) are left out of the map and the objects."""
        cameras = list(cameras or self._perception.cameras[:1])
        # A frame, once taken, stays until the robot moves. All of them first: a camera that cannot be used is an
        # error before anything was changed.
        views = {c: self._view(c) for c in dict.fromkeys(cameras)}
        skip = [str(i) for i in ignore_ids or []]
        book = self._perception.book
        for i in [*(ids or []), *skip]:
            item = book.get(str(i))
            if item.get("mask") is None:
                raise ValueError(f"{i} is a box without a mask: segment it first")
            if item["camera"] not in views:
                raise ValueError(f"{i} is of camera {item['camera']}, which this update does not look with")  # fmt: skip
        out: dict[str, Any] = {"observation": self._perception.epoch.observation, "views": []}  # fmt: skip
        for n, (camera, view) in enumerate(views.items()):
            masks, left = self._masks(camera, ids)
            masks = [m for m in masks if m["id"] not in skip]
            ignore = np.zeros(view.shape, dtype=bool)
            for i in skip:
                if book.get(i)["camera"] == camera:
                    ignore |= book.get(i)["mask"]
            said: dict[str, Any] = {"camera": camera}
            if left:
                said["unnamed_or_boxes"] = left
            if self.map is not None:
                said["map"] = self.map.integrate(view, labels=[(m["label"], m["mask"]) for m in masks], ignore=ignore)  # fmt: skip
            if self.graph is not None:
                seen = [lift(view, m["label"], m.get("score"), m["mask"] & ~ignore, m["id"]) for m in masks]  # fmt: skip
                flat = [m["id"] for m, s in zip(masks, seen) if s is None]
                real = [s for s in seen if s is not None]
                got = self.graph.observe(view, real, again=n > 0)
                said["objects"] = {s.ref: name for s, name in zip(real, got["names"])}
                said["events"] = got["events"]
                if flat:
                    said["without_depth"] = flat
            if camera in self.points:
                said["points"] = self.points[camera].update(view)
            out["views"].append(said)
        if self.map is not None:
            out["map"] = self.map.summary()
            if self._save is not None:
                self._write()
        return out

    def _write(self) -> None:
        more = {"graph": self.graph.to_json()} if self.graph is not None else None
        part = self._save.with_name(f".{self._save.name}.{os.getpid()}.part")
        self._save.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(self.map.to_bytes(more))
        os.replace(part, self._save)

    def query_map(
        self,
        ask: str = "summary",
        *,
        point: list[float] | None = None,
        label: str | None = None,
        size: list[float] | None = None,
        region: list[list[float]] | None = None,
        supported: bool = False,
    ) -> dict[str, Any]:
        """``summary``; ``at`` a ``point``; ``where`` a ``label`` is; what is ``unseen`` (in a ``region``); the
        ``nearest_free`` place to a ``point`` for a box of ``size``."""
        head = {"ask": ask, "source": "camera", "step": self.map.step}
        if ask not in QUESTIONS:
            raise ValueError(f"ask is one of {', '.join(QUESTIONS)}")
        if ask in ("at", "nearest_free") and point is None:
            raise ValueError(f"{ask} needs a point [x, y, z]")
        if not self.map.views:
            return {**head, "error": "the map is empty: update it first"}
        if ask == "summary":
            return {**head, **self.map.summary()}
        if ask == "at":
            return {**head, **self.map.at(point)}
        if ask == "unseen":
            return {**head, **self.map.unseen(region)}
        if ask == "where":
            if not (label or "").strip():
                raise ValueError("where needs a label")
            places = self.map.where(label)
            out = {**head, "found": bool(places), "places": places}
            return out if places else {**out, "labels": self.map.labels}
        got = self.map.nearest_free(point, size, region=region, supported=supported)
        return {**head, "found": got is not None, **(got or {})}

    def map_obstacles(
        self,
        *,
        region: list[list[float]] | None = None,
        unknown: bool = False,
        leave_out: list[list[list[float]]] | None = None,
        most: int = 150,
    ) -> dict[str, Any]:
        """The map as obstacles for a motion planner (``VoxelMap.obstacles``), in the world's frame."""
        return self.map.obstacles(region=region, unknown=unknown, leave_out=leave_out, most=int(most))  # fmt: skip

    def view_objects(self, types: list[str] | None = None, *, name: str | None = None) -> dict[str, Any]:  # fmt: skip
        """The object graph, or with ``name`` one object's track."""
        return self.graph.view(types) if name is None else self.graph.track(name)

    def estimate_pose(
        self,
        id: str,
        model: str,
        *,
        above_z: float | None = None,
        any_of_symmetric: bool = False,
    ) -> dict[str, Any]:
        """The pose of the known shape ``model`` in the mask ``id`` of the current observation."""
        path = self._shapes.get(str(model))
        if path is None:
            raise ValueError(f"no shape {model!r}; known: {sorted(self._shapes)}")
        item = self._perception.book.get(str(id))
        if item.get("mask") is None:
            raise ValueError(f"{id} is a box without a mask: segment it first")
        if model not in self._read:
            self._read[model] = read_shape(path)
        view = self._view(item["camera"])
        got = register(self._read[model], view, item["mask"], above=above_z, any_of_symmetric=any_of_symmetric)  # fmt: skip
        return {"id": id, "model": model, "camera": item["camera"], "provider": "registration", "source": "camera", **got}  # fmt: skip

    def track_points(self, points: list[list[float]] | None = None, *, camera: str | None = None, name: str | None = None) -> dict[str, Any]:  # fmt: skip
        """Follow ``points`` [[row, col], ...] of a camera's current picture from here on; without them, where the
        followed points are; with ``name`` one point's track."""
        camera = camera or self._perception.cameras[0]
        if points:
            view = self._view(camera)
            tracks = self.points.get(camera) or PointTracks()
            started = tracks.start(view, points)
            self.points[camera] = tracks
            return {"camera": camera, "started": started}
        tracks = self.points.get(camera)
        if tracks is None:
            raise ValueError(f"no point of camera {camera} is followed: give points")
        if name is not None:
            return {"camera": camera, "name": name, "track": tracks.track(name)}
        return {"camera": camera, **tracks.view()}


def install_spatial(facade: Any, perception: Any, args: Any) -> Spatial:
    """Add the primitives of ``args.spatial`` to a facade that has its :class:`Perception`."""
    spatial = Spatial(
        perception,
        parts_of(args.spatial),
        voxel=args.map_voxel,
        bounds=bounds_of(args.map_bounds),
        load=args.map_load,
        save=args.map_save,
        models=args.object_models,
    )
    rpc = facade._rpc
    meta, reset = rpc["env.get_env_meta"], rpc.get("env.reset")

    def get_env_meta(*a: Any, **k: Any) -> Any:
        out = meta(*a, **k)
        if isinstance(out, dict):
            caps = dict(out.get("capabilities") or {})
            caps["perception"] = {**(caps.get("perception") or {}), "spatial": spatial.capabilities()}  # fmt: skip
            out = {**out, "capabilities": caps}
        return out

    rpc["env.get_env_meta"] = get_env_meta
    if reset is not None:

        def again(*a: Any, **k: Any) -> Any:
            try:
                return reset(*a, **k)
            finally:
                spatial.reset()

        rpc["env.reset"] = again
    for name, fn in spatial.methods().items():
        rpc[name] = fn
        facade._readonly_methods.add(name)
    facade._spatial = spatial
    return spatial


__all__ = ["Spatial", "install_spatial"]
