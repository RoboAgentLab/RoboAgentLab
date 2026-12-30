# Copyright 2026 RoboAgentLab contributors
# SPDX-License-Identifier: Apache-2.0
"""Points followed from view to view of one camera (``obs/tracker``), without a learned model.

Lucas-Kanade optical flow and template matching, both OpenCV's (Apache-2.0; the ``spatial`` extra): what Kinesis
follows and finds its objects again with. The works that follow points with CoTracker (X-Harness, Agentic_Real2Sim)
bring its weights; they hold on through longer gaps and larger turns.

A step is honest about loss: a point is kept only when the flow back from where it went returns to where it was and
the picture there still looks like the point. A lost one is looked for in the whole picture at every later step, and
found again only where one place matches well and no second does nearly as well. The patch is compared as it was when the
point was given: a camera that turns by much more than ten degrees about its axis, or comes much nearer, loses it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pi_embodied_services.spatial.views import DepthView

MAX_POINTS = 64
#: Half the edge of the patch a point is known by (pixels).
HALF = 10
#: The flow's return may miss by so many pixels; the patch must agree this well (normalised correlation).
RETURN_PX = 1.5
ALIKE = 0.7
#: To be found again: at least this alike, and better than any second place by this much.
AGAIN = 0.85
CLEAR = 0.08
#: The least contrast (standard deviation, grey levels) of a patch that can be followed.
CONTRAST = 6.0
#: Between two looks a point may be this far from where a still scene would put it, before template matching takes over.
WINDOW = 21
TRACK = 200


def _library() -> Any:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "point tracks need OpenCV: pip install 'pi-embodied-services[spatial]'"
        ) from exc
    return cv2


def _patch(grey: np.ndarray, x: float, y: float) -> np.ndarray | None:
    c, r = int(round(x)), int(round(y))
    h, w = grey.shape
    if not (HALF <= r < h - HALF and HALF <= c < w - HALF):
        return None
    return grey[r - HALF : r + HALF + 1, c - HALF : c + HALF + 1]


def _alike(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(dtype=np.float64), b - b.mean(dtype=np.float64)
    n = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / n) if n > 0 else 0.0


class PointTracks:
    """The followed points of one camera."""

    def __init__(self) -> None:
        self._cv = _library()
        self._grey: np.ndarray | None = None
        self._points: dict[str, dict[str, Any]] = {}
        self._count = 0
        self.step = 0

    def _see(self, view: DepthView) -> np.ndarray:
        if view.rgb is None:
            raise ValueError("points are followed in the colour picture, and the view has none")  # fmt: skip
        return self._cv.cvtColor(np.ascontiguousarray(view.rgb), self._cv.COLOR_RGB2GRAY)  # fmt: skip

    def _world(self, view: DepthView, x: float, y: float) -> list[float] | None:
        """The median of the depth around the pixel, at the pixel."""
        r, c = int(round(y)), int(round(x))
        d = view.depth[max(r - 1, 0) : r + 2, max(c - 1, 0) : c + 2]
        d = d[d > 0]
        if not d.size:
            return None
        p = view.lift(np.array([y]), np.array([x]), np.array([float(np.median(d))]))[0]
        return [round(float(v), 4) for v in p]

    def start(self, view: DepthView, pixels: Any) -> list[dict[str, Any]]:
        """Follow points ``[[row, col], ...]`` of this view, which :meth:`update` has not to have seen."""
        px = np.asarray(pixels, dtype=np.float64)
        if px.ndim != 2 or px.shape[1] != 2 or not len(px) or not np.isfinite(px).all():
            raise ValueError("points are [[row, col], ...]")
        if len(self._points) + len(px) > MAX_POINTS:
            raise ValueError(f"{MAX_POINTS} points at most are followed")
        grey = self._see(view)
        found = []
        for r, c in px:
            patch = _patch(grey, c, r)
            if patch is None:
                raise ValueError(f"[{r:g}, {c:g}] is within {HALF} pixels of the picture's edge")  # fmt: skip
            if patch.std() < CONTRAST:
                raise ValueError(f"[{r:g}, {c:g}] has nothing around it to follow it by: choose a corner or a mark")  # fmt: skip
            found.append((r, c, patch.copy()))
        if self._grey is not None and self._points:
            self.update(view)
        self._grey = grey
        out = []
        for r, c, patch in found:
            self._count += 1
            name = f"p{self._count}"
            p = {"name": name, "state": "tracked", "xy": (c, r), "patch": patch, "track": []}  # fmt: skip
            self._points[name] = p
            self._note(p, view)
            out.append(self._public(p))
        return out

    def _note(self, p: dict[str, Any], view: DepthView) -> None:
        x, y = p["xy"]
        p["world"] = self._world(view, x, y)
        p["last_seen"] = self.step
        p["track"] = [*p["track"], {"step": self.step, "pixel": [round(y, 1), round(x, 1)], "position": p["world"]}][-TRACK:]  # fmt: skip

    def update(self, view: DepthView) -> dict[str, list[str]]:
        """Follow every point into this view. Returns the names ``lost`` now and ``found_again``."""
        grey = self._see(view)
        self.step += 1
        out: dict[str, list[str]] = {"lost": [], "found_again": []}
        if self._grey is None or grey.shape != self._grey.shape:
            raise ValueError("the picture's size changed: start the points again")
        kept = [p for p in self._points.values() if p["state"] == "tracked"]
        went = self._flow(grey, kept, view)
        for p, xy in zip(kept, went):
            if xy is None:
                xy = self._find(grey, p["patch"])
            if xy is None:
                p["state"] = "lost"
                out["lost"].append(p["name"])
                continue
            p["xy"] = xy
            self._note(p, view)
        for p in self._points.values():
            if p["state"] == "lost" and p["name"] not in out["lost"]:
                xy = self._find(grey, p["patch"])
                if xy is not None:
                    p["xy"], p["state"] = xy, "tracked"
                    self._note(p, view)
                    out["found_again"].append(p["name"])
        self._grey = grey
        return out

    def _flow(self, grey: np.ndarray, pts: list[dict[str, Any]], view: DepthView) -> list[tuple[float, float] | None]:  # fmt: skip
        if not pts:
            return []
        cv = self._cv
        was = np.array([p["xy"] for p in pts], dtype=np.float32).reshape(-1, 1, 2)
        # Where a point would be if only the camera had moved.
        guess = was.copy()
        for i, p in enumerate(pts):
            if p["world"] is not None:
                row, col, _ = view.project(np.array([p["world"]]))
                if row[0] >= 0:
                    guess[i, 0] = (col[0], row[0])
        how = dict(winSize=(WINDOW, WINDOW), maxLevel=3)
        there, ok, _ = cv.calcOpticalFlowPyrLK(self._grey, grey, was, guess.copy(), flags=cv.OPTFLOW_USE_INITIAL_FLOW, **how)  # fmt: skip
        back, ok2, _ = cv.calcOpticalFlowPyrLK(grey, self._grey, there, was.copy(), flags=cv.OPTFLOW_USE_INITIAL_FLOW, **how)  # fmt: skip
        out: list[tuple[float, float] | None] = []
        for i, p in enumerate(pts):
            x, y = (float(v) for v in there[i, 0])
            patch = _patch(grey, x, y) if np.isfinite([x, y]).all() else None
            good = (
                bool(ok[i, 0])
                and bool(ok2[i, 0])
                and float(np.linalg.norm(back[i, 0] - was[i, 0])) <= RETURN_PX
                and patch is not None
                and _alike(patch, p["patch"]) >= ALIKE
            )
            out.append((x, y) if good else None)
        return out

    def _find(self, grey: np.ndarray, patch: np.ndarray) -> tuple[float, float] | None:
        """The one place of the picture that looks like the patch, or None."""
        m = self._cv.matchTemplate(grey, patch, self._cv.TM_CCOEFF_NORMED)
        m = np.where(np.isfinite(m), m, -1.0)
        r, c = np.unravel_index(int(np.argmax(m)), m.shape)
        best = float(m[r, c])
        m[max(r - HALF, 0) : r + HALF + 1, max(c - HALF, 0) : c + HALF + 1] = -1.0
        if best < AGAIN or best - float(m.max()) < CLEAR:
            return None
        return float(c + HALF), float(r + HALF)

    def _public(self, p: dict[str, Any]) -> dict[str, Any]:
        x, y = p["xy"]
        return {
            "name": p["name"],
            "state": p["state"],
            "pixel": [round(y, 1), round(x, 1)],
            "position": p["world"],
            "last_seen": p["last_seen"],
        }

    def view(self) -> dict[str, Any]:
        """Every point: where it is, or was last seen when it is ``lost``."""
        return {"source": "camera", "step": self.step, "points": [self._public(p) for p in self._points.values()]}  # fmt: skip

    def track(self, name: str) -> list[dict[str, Any]]:
        if name not in self._points:
            raise ValueError(f"no point {name!r}; known: {sorted(self._points)}")
        return list(self._points[name]["track"])

    def __len__(self) -> int:
        return len(self._points)


__all__ = ["MAX_POINTS", "PointTracks"]
