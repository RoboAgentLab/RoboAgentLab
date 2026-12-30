# Copyright 2026 RoboAgentLab contributors
# SPDX-License-Identifier: Apache-2.0
"""The objects the camera's detections showed, kept over views as a graph (``obs/scene_graph``) and as tracks
(``obs/tracker``).

This is perception. A node is a detector's mask with the depth under it: its label is the phrase that was asked
for, its place and box are its points', and it can be wrong in all of them. The ground-truth graph, from the
simulator's own segmentation and names, is ``robots/nav_sim/scene_graph.py`` (``obs/gt_scene_graph``); the two
print alike, and this one says ``source: "perceived"``.

Where each part comes from:

- one node per thing over views, by how much of the new points lies on the known ones: ConceptGraphs' geometric
  similarity, with the label in place of its CLIP feature;
- ``on``, ``in`` and ``near`` from the boxes: REFLECT's and X-Harness's heuristics;
- a node that was moved keeps its name, one the camera looks through is gone, one hidden stays: the stable ids
  and last-known places of Orchestra, StreamRUA and HELPER, the clearing of DynaMem.

A thing seen from one side has a box of that side only. ``size`` is what was seen so far, not the thing's size.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from pi_embodied_services.spatial.views import DepthView, seen_by_any

#: Points a mask needs to make an object, and the most an object keeps (one per ``GRAIN`` cube).
MIN_POINTS = 30
GRAIN = 0.005
MAX_POINTS = 4000
#: Two sets of points touch where they are this near; so much of the new ones must, to be the same thing.
TOUCH = 0.015
OVERLAP = 0.25
#: A thing of the same label found elsewhere is the same one, moved, if its extents agree this well (ratio).
ALIKE = 0.6
#: Depth beyond a node's point by more than this, in every pixel around it, is a view through it; this share of its
#: points makes it gone. (A thing flatter than this on a table is not missed when it goes.)
THROUGH = 0.012
GONE = 0.6
#: What stands this far before it hides it.
HIDES = 0.03
#: ``on``: bottom to top within this; ``near``: the gap between two boxes.
CONTACT = 0.02
NEAR = 0.10
#: A track keeps the latest this many places.
TRACK = 200


def _thin(pts: np.ndarray, grain: float = GRAIN) -> tuple[np.ndarray, float]:
    """One point (the mean) per ``grain`` cube, and the grain: coarser until ``MAX_POINTS`` hold a large thing."""
    while True:
        _, which, n = np.unique(
            np.floor(pts / grain).astype(np.int64),
            axis=0,
            return_inverse=True,
            return_counts=True,
        )
        if len(n) <= MAX_POINTS:
            which = which.reshape(-1)
            return np.stack([np.bincount(which, pts[:, k]) / n for k in range(3)], axis=1), grain  # fmt: skip
        grain *= 1.5


def _main_part(pts: np.ndarray, gap: float) -> np.ndarray:
    """The largest connected part of a mask's points: a mask's edge takes in what lies behind it."""
    from scipy.sparse import coo_array
    from scipy.sparse.csgraph import connected_components

    pairs = cKDTree(pts).query_pairs(gap, output_type="ndarray")
    m = coo_array((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(pts),) * 2)  # fmt: skip
    _, part = connected_components(m, directed=False)
    return pts[part == np.bincount(part).argmax()]


class Seen:
    """One detection lifted to the world: its label, score, points and box."""

    def __init__(self, label: str, score: float | None, pts: np.ndarray, ref: Any = None, grain: float = GRAIN):  # fmt: skip
        self.grain = grain
        self.label = " ".join(str(label).split())
        self.score = None if score is None else float(score)
        self.points = pts
        self.ref = ref
        self.low, self.high = pts.min(axis=0), pts.max(axis=0)

    @property
    def centre(self) -> np.ndarray:
        return (self.low + self.high) / 2


def lift(view: DepthView, label: str, score: float | None, mask: np.ndarray, ref: Any = None) -> Seen | None:  # fmt: skip
    """A detection as :class:`Seen`, or None when too little of its mask has depth."""
    if not str(label).strip():
        raise ValueError("a detection needs a label to become an object")
    pts, _, _ = view.points(mask)
    if len(pts) < MIN_POINTS:
        return None
    pts, grain = _thin(pts)
    return Seen(label, score, _main_part(pts, max(0.02, 2.5 * grain)), ref, grain)


class ObjectGraph:
    """The objects of one session; see the module doc."""

    def __init__(self) -> None:
        self._nodes: dict[str, dict[str, Any]] = {}
        self._count: dict[str, int] = {}
        self.step = 0

    def __len__(self) -> int:
        return len(self._nodes)

    # -- views -----------------------------------------------------------------

    def observe(self, view: DepthView, seen: Sequence[Seen], *, again: bool = False) -> dict[str, Any]:  # fmt: skip
        """Take in one view and what the detector found in it; ``again`` is another camera at the same moment.
        Returns the ``step``, the name of each detection (in order) and the events: ``new``, ``moved``,
        ``found_again``, ``gone``."""
        if not again:
            self.step += 1
        events: list[dict[str, Any]] = []
        names: list[str | None] = [None] * len(seen)
        # What the view says of the places of the known things, before anything is updated.
        near = seen_by_any(view.depth)
        looks = {name: self._look(view, near, n) for name, n in self._nodes.items()}
        for i, name in self._same_place(seen):
            names[i] = name
        # The same label elsewhere: the thing itself, if nothing is left where it was and no other could be meant.
        for i, name in self._moved(seen, names, looks):
            names[i] = name
            events.append({"event": "moved", "name": name, "by": self._distance(name, seen[i])})  # fmt: skip
            self._nodes[name]["points"] = seen[i].points[:0]
        for i, s in enumerate(seen):
            name = names[i]
            if name is None:
                key = s.label.lower()
                self._count[key] = self._count.get(key, 0) + 1
                name = names[i] = f"{s.label.replace(' ', '_')}_{self._count[key]}"
                self._nodes[name] = {
                    "name": name,
                    "type": s.label,
                    "first_seen": self.step,
                    "points": s.points[:0],
                    "track": [],
                    "scores": [],
                    "views": 0,
                    "grain": s.grain,
                    "looked": 0,
                    "state": "seen",
                }
                events.append({"event": "new", "name": name})
            elif self._nodes[name]["state"] == "gone":
                events.append({"event": "found_again", "name": name})
            self._take(self._nodes[name], s)
        for name, n in self._nodes.items():
            look = looks.get(name)
            # What another camera saw at this moment stands: this one may only see it from behind.
            if look is None or n["last_seen"] == self.step:
                continue
            if look == "hidden" and n["looked"] == self.step:
                continue
            n["looked"] = self.step
            was = n["state"]
            n["state"] = look
            if look == "gone" and was != "gone":
                events.append({"event": "gone", "name": name})
        return {"step": self.step, "names": names, "events": events}

    def _take(self, n: dict[str, Any], s: Seen) -> None:
        pts, grain = s.points, s.grain
        if len(n["points"]):
            pts, grain = _thin(np.vstack([n["points"], pts]), max(grain, n["grain"]))
        n["points"], n["grain"] = pts, grain
        n["low"], n["high"] = pts.min(axis=0), pts.max(axis=0)
        n["last_seen"] = self.step
        n["views"] += 1
        n["state"] = "seen"
        if s.score is not None:
            n["scores"] = [*n["scores"], s.score][-20:]
        centre = (n["low"] + n["high"]) / 2
        n["track"] = [*n["track"], (self.step, centre)][-TRACK:]

    def _look(self, view: DepthView, near: np.ndarray, n: dict[str, Any]) -> str | None:
        """What a view says of a known thing's place: ``gone`` (seen through), ``hidden`` (something before it),
        ``unnamed`` (something still there), or None: out of the picture, or too little of it in it."""
        pts = n["points"]
        row, col, z = view.project(pts)
        d = np.where(row >= 0, near[row, col], 0.0)
        ok = d > 0
        if ok.sum() < max(MIN_POINTS / 3, 0.5 * len(pts)):
            return None
        behind = (d - z)[ok]
        room = max(THROUGH, 1.5 * n["grain"])
        if (behind > room).mean() >= GONE:
            return "gone"
        if (behind < -HIDES).mean() > 0.5:
            return "hidden"
        return "unnamed"

    def _same_place(self, seen: Sequence[Seen]) -> list[tuple[int, str]]:
        """Pairs of detections and nodes of one label whose points overlap, the best sum of overlaps. A node that is
        gone counts too: it was put back."""
        names = [k for k, n in self._nodes.items() if len(n["points"])]
        if not names or not seen:
            return []
        score = np.zeros((len(seen), len(names)))
        for j, name in enumerate(names):
            n = self._nodes[name]
            tree = None
            for i, s in enumerate(seen):
                if s.label.lower() != n["type"].lower():
                    continue
                touch = max(TOUCH, 1.5 * s.grain, 1.5 * n["grain"])
                if (s.low > n["high"] + touch).any() or (s.high < n["low"] - touch).any():  # fmt: skip
                    continue
                tree = tree or cKDTree(n["points"])
                d, _ = tree.query(s.points, distance_upper_bound=touch)
                score[i, j] = np.isfinite(d).mean()
        rows, cols = linear_sum_assignment(-score)
        return [(i, names[j]) for i, j in zip(rows, cols) if score[i, j] >= OVERLAP]

    def _moved(
        self,
        seen: Sequence[Seen],
        names: Sequence[str | None],
        looks: dict[str, str | None],
    ) -> list[tuple[int, str]]:
        out = []
        for label in {s.label.lower() for s in seen}:
            fresh = [i for i, s in enumerate(seen) if names[i] is None and s.label.lower() == label]  # fmt: skip
            lost = [
                k
                for k, n in self._nodes.items()
                if n["type"].lower() == label
                and k not in names
                and "gone" in (looks.get(k), n["state"] if looks.get(k) is None else "")
            ]
            # One of each, or it is anybody's guess which went where: then the new ones are new.
            if len(fresh) != 1 or len(lost) != 1:
                continue
            a = np.sort(seen[fresh[0]].high - seen[fresh[0]].low)
            b = np.sort(self._nodes[lost[0]]["high"] - self._nodes[lost[0]]["low"])
            if (np.minimum(a, b)[1:] / np.maximum(np.maximum(a, b)[1:], 1e-6)).min() >= ALIKE:  # fmt: skip
                out.append((fresh[0], lost[0]))
        return out

    def _distance(self, name: str, s: Seen) -> float:
        n = self._nodes[name]
        return round(float(np.linalg.norm(s.centre - (n["low"] + n["high"]) / 2)), 4)

    # -- reading ---------------------------------------------------------------

    def _node(self, name: str) -> dict[str, Any]:
        n = self._nodes.get(str(name))
        if n is None:
            raise ValueError(f"no object {name!r}; known: {sorted(self._nodes)}")
        return n

    def view(self, types: Sequence[str] | None = None, near: float = NEAR) -> dict[str, Any]:  # fmt: skip
        """The graph in the ground-truth graph's form: ``objects`` by type and number, ``relations``
        ``[child, "on" | "in" | "near", parent]``, ``types`` with their counts, ``step``. Things that are gone are
        listed as such and stand in no relation."""
        if types is not None:
            if isinstance(types, str) or not all(isinstance(t, str) for t in types):
                raise ValueError("types is a list of object type names")
            types = [t.strip().lower() for t in types if t.strip()]
        order = sorted(
            self._nodes.values(),
            key=lambda n: (n["type"].lower(), int(n["name"].rsplit("_", 1)[1])),
        )
        kept = [n for n in order if types is None or n["type"].lower() in types]
        counts: dict[str, int] = {}
        for n in order:
            if n["state"] != "gone":
                counts[n["type"]] = counts.get(n["type"], 0) + 1
        named = {n["name"] for n in kept}
        return {
            "source": "perceived",
            "objects": [self._public(n) for n in kept],
            "relations": [r for r in self._relations(order, near) if r[0] in named],
            "types": dict(sorted(counts.items())),
            "step": self.step,
        }

    def _public(self, n: dict[str, Any]) -> dict[str, Any]:
        return {
            "name": n["name"],
            "type": n["type"],
            "position": [round(float(v), 4) for v in (n["low"] + n["high"]) / 2],
            "size": [round(float(v), 4) for v in n["high"] - n["low"]],
            "confidence": round(float(np.mean(n["scores"])), 3)
            if n["scores"]
            else None,  # fmt: skip
            "views": n["views"],
            "first_seen": n["first_seen"],
            "last_seen": n["last_seen"],
            "in_view": n["last_seen"] == self.step,
            "state": n["state"],
        }

    def _relations(self, nodes: list[dict[str, Any]], near: float) -> list[list[str]]:
        here = [n for n in nodes if n["state"] != "gone"]
        out, under = [], {}
        for a in here:
            best = None
            for b in here:
                if a is b:
                    continue
                kind = _rests(a, b)
                # Of several supports the highest, in a thing rather than on what that stands on.
                if kind and (best is None or b["low"][2] > best[1]["low"][2]):
                    best = (kind, b)
            if best:
                under[a["name"]] = best[1]["name"]
                out.append([a["name"], best[0], best[1]["name"]])
        # What a thing rests on, and what that rests on, is not said to be near it too.
        joined = set()
        for name in under:
            up, seen = name, {name}
            while (up := under.get(up)) and up not in seen:
                seen.add(up)
                joined.add(frozenset((name, up)))
        for i, a in enumerate(here):
            for b in here[i + 1 :]:
                gap = np.maximum(np.maximum(a["low"] - b["high"], b["low"] - a["high"]), 0)  # fmt: skip
                if (
                    math.sqrt(float(gap @ gap)) <= near
                    and frozenset((a["name"], b["name"])) not in joined
                ):
                    out.append([a["name"], "near", b["name"]])
        return out

    def track(self, name: str) -> dict[str, Any]:
        """Where an object was seen, view by view, and whether it is lost now: ``state`` is ``seen`` (the last view
        showed it), ``unseen`` (not in the last views' pictures), ``unnamed`` (something is still there), ``hidden``
        or ``gone``."""
        n = self._node(name)
        state = n["state"]
        if state == "seen" and n["last_seen"] != self.step:
            state = "unseen"
        return {
            "name": n["name"],
            "source": "perceived",
            "state": state,
            "lost": state in ("gone", "hidden", "unseen"),
            "last_seen": n["last_seen"],
            "track": [
                {"step": k, "position": [round(float(v), 4) for v in p]}
                for k, p in n["track"]
            ],
        }

    def points(self, name: str) -> np.ndarray:
        return self._node(name)["points"].copy()

    # -- the record ------------------------------------------------------------

    def to_json(self) -> dict[str, Any]:
        def plain(v: Any) -> Any:
            return np.round(v, 5).tolist() if isinstance(v, np.ndarray) else v

        return {
            "step": self.step,
            "count": self._count,
            "nodes": [
                {
                    **{k: plain(v) for k, v in n.items() if k != "track"},
                    "track": [[k, plain(p)] for k, p in n["track"]],
                }
                for n in self._nodes.values()
            ],
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> ObjectGraph:
        out = cls()
        out.step = int(d["step"])
        out._count = {str(k): int(v) for k, v in d["count"].items()}
        for n in d["nodes"]:
            pts = np.asarray(n["points"], dtype=np.float64).reshape(-1, 3)
            low, high = (np.asarray(n[k], dtype=np.float64).reshape(3) for k in ("low", "high"))  # fmt: skip
            out._nodes[str(n["name"])] = {
                **n,
                "points": pts,
                "low": low,
                "high": high,
                "track": [
                    (int(k), np.asarray(p, dtype=np.float64)) for k, p in n["track"]
                ],  # fmt: skip
            }
        return out


def _rests(a: dict[str, Any], b: dict[str, Any]) -> str | None:
    """``in`` or ``on`` when ``a``'s box stands in or on ``b``'s, else None."""
    side = np.minimum(a["high"], b["high"])[:2] - np.maximum(a["low"], b["low"])[:2]
    own = np.maximum((a["high"] - a["low"])[:2], 1e-6)
    if (side <= 0).any() or float(np.prod(side / own)) < 0.3:
        return None
    middle = (a["low"] + a["high"]) / 2
    within = ((middle[:2] > b["low"][:2]) & (middle[:2] < b["high"][:2])).all()
    # In: lower than the rim by more than resting on it would be, and no larger than the thing it is in.
    if (
        within
        and b["low"][2] - CONTACT <= a["low"][2] < b["high"][2] - CONTACT
        and ((a["high"] - a["low"])[:2] < (b["high"] - b["low"])[:2]).all()
    ):
        return "in"
    if abs(a["low"][2] - b["high"][2]) <= CONTACT and middle[2] > b["high"][2]:
        return "on"
    return None


__all__ = ["ObjectGraph", "Seen", "lift"]
