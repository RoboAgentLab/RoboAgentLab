# Copyright 2026 RoboAgentLab contributors
# SPDX-License-Identifier: Apache-2.0
"""The objects a navigation episode has seen, as a graph (``obs/gt_scene_graph``, kept for the episode).

This is ground truth. The server keeps it under ``--scene-graph`` (pi's ``--nav-scene-graph``), and pi records
``view_scene_graph`` as ``obs/gt_scene_graph``, an O3 module (simulator truth). An object enters the graph when the
simulator's own instance segmentation shows it in the camera frame, with the simulator's type and position for it
and the simulator's receptacle relation to other objects. What the camera never showed is never in it, so the graph
does not tell where an unseen target is.

A node is named by its type and the order it was first seen in (``Mug_1``, ``Mug_2``); its position is in the
episode's frame (metres right of the start heading, metres ahead of the start) with its height above the floor.
An edge ``[child, "on", parent]`` is the simulator's receptacle relation (on or in) between two seen objects.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

#: Mask pixels an object needs in a frame to count as seen (a sliver at the frame's edge is nothing seen).
MIN_PIXELS = 150
#: Types that are the room itself, not things in it.
STRUCTURE = ("Floor",)


class SceneGraph:
    """The seen objects of one episode; see the module doc."""

    def __init__(
        self, *, min_pixels: int = MIN_PIXELS, skip: Sequence[str] = STRUCTURE
    ):
        if min_pixels < 1:
            raise ValueError("min_pixels must be 1 or more")
        self.min_pixels, self.skip = int(min_pixels), tuple(skip)
        self._nodes: dict[str, dict] = {}
        self._count: dict[str, int] = {}
        self.step = 0

    def observe(self, step: int, objects: Iterable[Mapping]) -> list[str]:
        """Add one frame's objects: ``{"id", "type", "pixels", "right", "ahead", "height", "parents": [ids]}``
        each. Returns the names of the objects in this frame. An object below ``min_pixels`` or of a skipped type
        is not seen; one seen again keeps its name and takes the new position."""
        self.step = int(step)
        now = []
        for o in objects:
            kind = str(o["type"])
            if kind in self.skip or int(o["pixels"]) < self.min_pixels:
                continue
            node = self._nodes.get(o["id"])
            if node is None:
                self._count[kind] = self._count.get(kind, 0) + 1
                node = {
                    "name": f"{kind}_{self._count[kind]}",
                    "type": kind,
                    "first_seen": self.step,
                    "pixels": 0,
                }
                self._nodes[o["id"]] = node
            node.update(
                right=float(o["right"]),
                ahead=float(o["ahead"]),
                height=float(o["height"]),
                parents=[str(p) for p in (o.get("parents") or [])],
                last_seen=self.step,
                pixels=max(node["pixels"], int(o["pixels"])),
            )
            now.append(node["name"])
        return sorted(now)

    def __len__(self) -> int:
        return len(self._nodes)

    def view(self, types: Sequence[str] | None = None) -> dict:
        """The graph: ``objects`` (by name; ``in_view`` says the last frame showed it), ``relations`` and the
        ``types`` seen with their counts. ``types`` keeps only objects of those types (and their relations)."""
        if types is not None:
            if isinstance(types, str) or not all(isinstance(t, str) for t in types):
                raise ValueError("types is a list of object type names")
            wanted = {t.strip().lower() for t in types if t.strip()}
        else:
            wanted = None
        kept = {
            oid: n
            for oid, n in self._nodes.items()
            if wanted is None or n["type"].lower() in wanted
        }
        order = sorted(
            kept.values(), key=lambda n: (n["type"], int(n["name"].rsplit("_", 1)[1]))
        )
        objects = [
            {
                "name": n["name"],
                "type": n["type"],
                "right": n["right"],
                "ahead": n["ahead"],
                "height": n["height"],
                "first_seen": n["first_seen"],
                "last_seen": n["last_seen"],
                "in_view": n["last_seen"] == self.step,
            }
            for n in order
        ]
        relations = [
            [n["name"], "on", self._nodes[p]["name"]]
            for n in order
            for p in n["parents"]
            if p in self._nodes
        ]
        counts: dict[str, int] = {}
        for n in self._nodes.values():
            counts[n["type"]] = counts.get(n["type"], 0) + 1
        return {
            "objects": objects,
            "relations": relations,
            "types": dict(sorted(counts.items())),
            "step": self.step,
        }
