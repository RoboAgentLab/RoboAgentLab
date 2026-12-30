# Copyright 2026 The pi-embodied Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Perception primitives an env server composes over its current observation.

The env server is the one place that has both the latest camera frames and their
intrinsics, so it (not the TS client) calls the model servers and keeps the results
bound to the observation they came from (OpenETA port spec, section 0.2):

- ``env.segment``: SAM3 on one camera of the current observation; ``all=True`` returns
  every mask with a short id (``d7``), otherwise the best one. Ids live in a
  :class:`DetectionBook` and die with the observation.
- ``env.select_detection`` / ``env.reject_detection``: pick or exclude one id (OpenETA's
  ``select_sam3_detection`` / ``reject_sam3_detection``); stale ids are refused with
  the observation they belonged to.
- ``env.enhance_depth``: UniDepth V2 on one camera; the estimate fills the holes of the
  sensor depth (or stands in for a camera without depth) and replaces that camera's
  depth in the current observation, so later ids project through it.

- ``env.detect_objects`` / ``env.segment_at`` (``--detector``, pi's flag of that name): boxes for
  phrases from an open-vocabulary detector (``components/detector_server.py``) or from the
  caller, each cut into a mask by SAM 3's box prompt when ``masks`` asks for it; and SAM 3 from
  labelled points, a box, or a text mask corrected by points. Same ids, same result shape as
  the segmentation. A box without a mask has ``region: "box"`` and no mask: its centre and the
  depth around it, nothing a grasp could be planned on.

A server without a Franka-style ``env.get_observation`` (the simulators, which render on
demand) gives :class:`Perception` a ``view(camera) -> {"rgb", "depth"?, "intrinsic_K"?}``
instead of the observation layout: frames are then rendered when a primitive first needs
them and dropped at every new observation of the :class:`Epoch` (a motion). Such servers
already serve their own ``env.segment`` code primitive, so they install the id primitives
under other names (``names``, :data:`SIM_NAMES`: ``env.detect`` for the segmentation with
ids); ``render_view`` builds the view from ``env.render_camera`` / ``env.get_camera_meta``.

:class:`Perception` is installed on a facade after its own ``_register_rpc``: it wraps
``env.get_observation`` (a new observation invalidates the ids when the robot state changed
since they were cut, or always when the facade gave the :class:`Epoch` no state digest, and
when its frames show another scene than the ones the ids were cut from: an object moved by
hand, a restored table; ``env.segment`` / ``env.enhance_depth`` take a fresh observation
first, so they never work on a frame older than the call) and
the motion methods (``MOTION_METHODS``: a move invalidates them too, observed or not), wraps
``env.get_env_meta`` (``capabilities.perception`` says what is on), and registers only the
primitives whose service URL was given. Without ``--sam3`` / ``--unidepth`` / ``--detector``
nothing changes.
The ids come from the facade's :class:`Epoch`, shared with the grasp planner when there is one.
"""

from __future__ import annotations

import base64
import io
from typing import Any, Callable

import numpy as np

from pi_embodied_services.utils.depth import DepthEstimator, fuse_depth
from pi_embodied_services.utils.detections import (
    MOTION_METHODS,
    DetectionBook,
    DetectionStale,
    Epoch,
    decode_mask_png,
    describe_mask,
    frame_signature,
    overlay_masks,
    public,
    scene_changed,
)
from pi_embodied_services.utils.logging import get_logger

logger = get_logger("perception")

#: camera alias -> (image key, depth key, index into a stacked extra view, or the key of a
#: per-camera dict such as the dual Franka's ``raw_camera_frames``, or None)
Cameras = dict[str, tuple[str, str, int | str | None]]

#: ``view(camera)``: one camera now, ``{"rgb": uint8[H, W, 3], "depth": float32[H, W] (metres)
#: or None, "intrinsic_K": [3, 3] or None}`` (the grasp planner's ``utils/grasp.View`` shape).
View = Callable[[str], dict[str, Any]]

#: The primitives' RPC names on a Franka server (the defaults) and on the other servers,
#: whose own ``env.segment`` is the code-mode primitive.
NAMES = {
    "segment": "env.segment",
    "select_detection": "env.select_detection",
    "reject_detection": "env.reject_detection",
    "enhance_depth": "env.enhance_depth",
    "detect_objects": "env.detect_objects",
    "segment_at": "env.segment_at",
    "detector_frame": "env.detector_frame",
}
#: ``--detector`` values that name no detector server: SAM 3 with its other prompts only, and
#: boxes that come with the call (pi asked a model for them).
NO_SERVER = ("sam3", "given")
#: The most boxes one call registers (each one a SAM 3 call with ``masks``), best first.
MAX_BOXES = 24
SIM_NAMES = {**NAMES, "segment": "env.detect"}

#: The franka servers' observation layout: main = wrist, extra_view[0] = external.
FRANKA_CAMERAS: Cameras = {
    "wrist": ("main_images", "main_depths", None),
    "third_person": ("extra_view_images", "extra_view_depths", 0),
}


def _png_base64(rgb: np.ndarray) -> str:
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8), mode="RGB").save(
        buffer, format="PNG"
    )
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _pick(obs: dict[str, Any], key: str, index: int | str | None) -> np.ndarray | None:
    value = obs.get(key)
    if value is None:
        return None
    if isinstance(index, str):
        entry = value.get(index) if isinstance(value, dict) else None
        return None if entry is None else np.asarray(entry)
    array = np.asarray(value)
    if index is None:
        return array
    if array.ndim < 1 or index >= array.shape[0]:
        return None
    return array[index]


def franka_intrinsics(meta: Any, key: str) -> np.ndarray | None:
    """``intrinsic_K`` of observation key ``main`` / ``extra_N`` from franka camera meta."""
    if not isinstance(meta, dict) or "error" in meta:
        return None
    name = (meta.get("observation_camera_map") or {}).get(key)
    cam = (meta.get("cameras") or {}).get(name) if name else None
    K = (cam or {}).get("intrinsic_K")
    if K is None:
        return None
    K = np.asarray(K, dtype=np.float64)
    return K if K.shape == (3, 3) and np.all(np.isfinite(K)) else None


def _inside(box: Any, width: int, height: int) -> list[float] | None:
    """An ``xyxy`` pixel box clipped to the image, or None when less than a pixel of it is there."""
    b = np.asarray(box, dtype=np.float64)
    if b.shape != (4,) or not np.isfinite(b).all():
        raise ValueError(f"a box is [x0, y0, x1, y1] in pixels, not {box!r}")
    b = b.clip([0, 0, 0, 0], [width, height, width, height])
    if b[2] - b[0] < 1 or b[3] - b[1] < 1:
        return None
    return [round(float(v), 2) for v in b]


def _pixels(box: list[float], shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    """The rows and columns ``[r0, r1) [c0, c1)`` a box covers, at least one of each."""
    r0 = min(int(box[1]), shape[0] - 1)
    c0 = min(int(box[0]), shape[1] - 1)
    r1 = min(max(int(np.ceil(box[3])), r0 + 1), shape[0])
    c1 = min(max(int(np.ceil(box[2])), c0 + 1), shape[1])
    return r0, r1, c0, c1


def _describe_box(
    box: list[float], depth: np.ndarray | None, K: Any | None
) -> dict[str, Any]:
    """:func:`describe_mask` for a box without a mask: its centre, and the median depth over the
    middle third of it each way, where the object rather than the background is likeliest."""
    w, h = (box[2] - box[0]) / 3, (box[3] - box[1]) / 3
    rows = int(np.ceil(box[3])) + 1
    shape = depth.shape if depth is not None else (rows, int(np.ceil(box[2])) + 1)
    r0, r1, c0, c1 = _pixels([box[0] + w, box[1] + h, box[2] - w, box[3] - h], shape)
    # A few pixels say nothing about depth (describe_mask wants ten): a small box is read whole.
    if (r1 - r0) * (c1 - c0) < 10:
        r0, r1, c0, c1 = _pixels(box, shape)
    middle = np.zeros(shape, dtype=bool)
    middle[r0:r1, c0:c1] = True
    out = describe_mask(middle, depth, K)
    out["area_px"] = None
    return out


def _outline(box: list[float], shape: tuple[int, ...]) -> np.ndarray:
    """A box's border as a mask, for the overlay."""
    r0, r1, c0, c1 = _pixels(box, shape)
    t = max(1, round(min(shape[:2]) / 200))
    out = np.zeros(shape[:2], dtype=bool)
    out[r0:r1, c0:c1] = True
    out[r0 + t : r1 - t, c0 + t : c1 - t] = False
    return out


class Perception:
    """Segmentation ids and depth enhancement over an env server's current observation.

    ``sam3`` / ``unidepth`` are RPC clients (``call(method, args, kwargs)``) or None;
    ``cameras`` maps the aliases the tools take to observation keys; ``intrinsics``
    returns the 3x3 K of an observation image key (``main``, ``extra_0``, or a camera's
    dict key such as ``d455_rgb``) or None. With ``view`` the frames come from it instead
    (``cameras`` is then the list of aliases it renders) and are dropped at every tick of
    the epoch; ``names`` renames the primitives' RPC methods (:data:`SIM_NAMES`).
    """

    def __init__(
        self,
        *,
        sam3: Any | None = None,
        unidepth: Any | None = None,
        detector: Any | None = None,
        cameras: Cameras | list[str] | tuple[str, ...],
        intrinsics: Callable[[str], np.ndarray | None] = lambda key: None,
        epoch: Epoch | None = None,
        view: View | None = None,
        names: dict[str, str] | None = None,
    ) -> None:
        self._sam3 = sam3
        #: a client of the detector service, or one of NO_SERVER, or None (off)
        self._detector = detector
        self._detector_info: dict[str, Any] = {}
        self._depth = DepthEstimator(unidepth) if unidepth is not None else None
        if view is None and not isinstance(cameras, dict):
            raise ValueError(
                "cameras must map aliases to observation keys without a view"
            )
        self._cameras = (
            dict(cameras)
            if isinstance(cameras, dict)
            else {c: ("", "", None) for c in cameras}
        )
        self._intrinsics = intrinsics
        self._view = view
        self._names = {**NAMES, **(names or {})}
        self._epoch = epoch if epoch is not None else Epoch()
        self._book = DetectionBook(self._epoch)
        self._book.bind(self._epoch.observation)
        self._frames: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
        self._signatures: dict[str, dict[str, Any]] = {}
        #: the facade's own env.get_observation (install), for a fresh capture per call
        self._capture: Callable[[], Any] | None = None
        self._intr: dict[str, np.ndarray | None] = {}
        #: the camera poses the view gave with its frames (``posed``)
        self._cam2world: dict[str, np.ndarray | None] = {}
        self._enhanced: dict[str, dict[str, Any]] = {}
        if view is not None:
            # No observation call rebinds the book: the current one is, until the next motion.
            # A rendered frame belongs to the observation it was rendered in.
            self._epoch.on_tick(lambda _observation: self._forget())

    def _forget(self) -> None:
        self._frames = {}
        self._intr = {}
        self._cam2world = {}
        self._enhanced = {}

    @classmethod
    def from_urls(
        cls,
        *,
        sam3: str | None,
        unidepth: str | None,
        detector: str | None = None,
        cameras: Cameras | list[str] | tuple[str, ...],
        intrinsics: Callable[[str], np.ndarray | None] = lambda key: None,
        view: View | None = None,
        names: dict[str, str] | None = None,
        epoch: Epoch | None = None,
    ) -> Perception | None:
        """A Perception for the given service URLs, or None when all are empty."""
        if not sam3 and not unidepth and not detector:
            return None
        from pi_embodied_services.utils.rpc.http_rpc import HttpRpcClient

        return cls(
            sam3=HttpRpcClient(sam3) if sam3 else None,
            unidepth=HttpRpcClient(unidepth) if unidepth else None,
            detector=(
                HttpRpcClient(detector)
                if detector and detector not in NO_SERVER
                else detector or None
            ),
            cameras=cameras,
            intrinsics=intrinsics,
            view=view,
            names=names,
            epoch=epoch,
        )

    # -- wiring ----------------------------------------------------------------

    def capabilities(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "segment": self._sam3 is not None,
            "enhance_depth": self._depth is not None,
        }
        # Only with --detector: a server without one reports what it always did.
        if self._detector is not None:
            out["detector"] = self._describe_detector()
        return out

    def _describe_detector(self) -> dict[str, Any]:
        """What finds the boxes (the detector service's ``detect.info``) and the SAM 3 that cuts
        the masks, or why one of them does not answer (``error``, ``sam3_error``). An answer is
        kept: the caller's record names the model it started with, and a call that another
        model answers is refused (:meth:`_boxes_of`)."""
        info = self._detector_info
        if "provider" not in info:
            info.pop("error", None)
            if self._detector in NO_SERVER:
                info["provider"] = self._detector
            else:
                try:
                    info.update(
                        self._detector.call("detect.info", (), {}, timeout_s=60.0)
                    )
                except Exception as exc:
                    info["error"] = f"{type(exc).__name__}: {exc}"
        if self._sam3 is not None and "sam3_model" not in info:
            info.pop("sam3_error", None)
            try:
                said = self._sam3.call("sam3.info", (), {}, timeout_s=180.0)
                info["sam3_model"] = str(said["model"])
            except Exception as exc:
                info["sam3_error"] = f"{type(exc).__name__}: {exc}"
        return dict(info)

    def methods(self) -> dict[str, str]:
        """The RPC name of each primitive this Perception serves."""
        given = self._detector == "given"
        on = {
            "segment": self._sam3 is not None,
            "select_detection": self._sam3 is not None or self._detector is not None,
            "enhance_depth": self._depth is not None,
            "detect_objects": self._detector is not None and self._detector != "sam3",
            "segment_at": self._detector is not None and self._sam3 is not None,
            "detector_frame": given,
        }
        on["reject_detection"] = on["select_detection"]
        return {k: v for k, v in self._names.items() if on[k]}

    def install(
        self, facade: Any, *, mutating: tuple[str, ...] = MOTION_METHODS
    ) -> None:
        """Wrap ``env.get_observation`` (without a view) / ``env.get_env_meta`` and the
        motion methods (``mutating``), and add the primitives under their ``names``."""
        rpc: dict[str, Callable[..., Any]] = facade._rpc
        meta = rpc["env.get_env_meta"]
        if self._view is None:
            observe = rpc["env.get_observation"]

            def get_observation(*args: Any, **kwargs: Any) -> Any:
                obs = observe(*args, **kwargs)
                self.observe(obs)
                return obs

            rpc["env.get_observation"] = get_observation
            self._capture = observe

        def get_env_meta(*args: Any, **kwargs: Any) -> Any:
            out = meta(*args, **kwargs)
            if isinstance(out, dict):
                caps = dict(out.get("capabilities") or {})
                caps["perception"] = self.capabilities()
                out = {**out, "capabilities": caps}
            return out

        rpc["env.get_env_meta"] = get_env_meta
        self._epoch.install(facade, mutating)
        for key, name in self.methods().items():
            rpc[name] = getattr(self, key)
            if key != "enhance_depth":
                facade._readonly_methods.add(name)

    def observe(self, obs: Any) -> list[str]:
        """A new observation. The ids expire (and its frames replace the cached ones) when the
        robot state changed since they were cut (:meth:`Epoch.refresh`) or a camera shows
        another scene (:func:`scene_changed`: an object moved under an unmoved robot); else
        the cached frames, their ids and any enhanced depth stay. Returns the ids dropped."""
        frames: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
        if isinstance(obs, dict):
            for alias, (image_key, depth_key, index) in self._cameras.items():
                rgb = _pick(obs, image_key, index)
                if rgb is None or rgb.ndim != 3:
                    continue
                depth = _pick(obs, depth_key, index)
                if depth is not None and depth.shape != rgb.shape[:2]:
                    depth = None
                frames[alias] = (rgb[..., :3], depth)
        signatures = {a: frame_signature(rgb, d) for a, (rgb, d) in frames.items()}
        ids = self._book.ids
        # Without a state digest the wrapped motions already tick; an observation alone then
        # expires ids only through its frames.
        moved = self._epoch.refresh() if self._epoch.has_digest else False
        # A camera seen for the first time has no ids cut from it: nothing to compare.
        changed = any(a not in signatures for a in self._signatures) or any(
            scene_changed(self._signatures[a], s)
            for a, s in signatures.items()
            if a in self._signatures
        )
        if not (moved or changed):
            for alias in set(frames) - set(self._frames):
                self._frames[alias] = frames[alias]
                self._signatures[alias] = signatures[alias]
            return []
        if not moved:
            self._epoch.tick()
        self._frames = frames
        self._signatures = signatures
        self._enhanced = {}
        return ids

    # -- primitives ------------------------------------------------------------

    @property
    def sam3(self) -> Any | None:
        """The SAM3 client (the grasp planner segments its ``object`` text with it too)."""
        return self._sam3

    @property
    def book(self) -> DetectionBook:
        return self._book

    @property
    def epoch(self) -> Epoch:
        return self._epoch

    def frame(self, camera: str) -> tuple[np.ndarray, np.ndarray | None]:
        """The current observation's (rgb, depth) for a camera alias, after a fresh capture
        (``observe``: the cached frame stays while the scene is the same)."""
        if camera not in self._cameras:
            raise ValueError(
                f"unknown camera {camera!r}; use one of {sorted(self._cameras)}"
            )
        if self._capture is not None:
            self.observe(self._capture())
        elif camera not in self._frames and self._view is not None:
            v = self._view(camera)
            rgb = np.asarray(v["rgb"])
            depth = v.get("depth")
            depth = None if depth is None else np.asarray(depth, dtype=np.float32)
            if depth is not None:
                depth = depth.reshape(depth.shape[:2])
            if depth is not None and depth.shape != rgb.shape[:2]:
                depth = None
            K = v.get("intrinsic_K")
            K = None if K is None else np.asarray(K, dtype=np.float64)
            self._intr[camera] = (
                K
                if K is not None and K.shape == (3, 3) and np.all(np.isfinite(K))
                else None
            )
            self._cam2world[camera] = v.get("extrinsic_cam2world")
            self._frames[camera] = (rgb[..., :3], depth)
        if camera not in self._frames:
            raise ValueError(
                f"no current frame for camera {camera!r}: take an observation first"
                + (
                    ""
                    if self._frames
                    else " (the last env.get_observation returned no frames)"
                )
            )
        return self._frames[camera]

    @property
    def cameras(self) -> list[str]:
        return list(self._cameras)

    def posed(self, camera: str) -> dict[str, Any]:
        """The frame the ids are cut from, with its calibration and the camera's pose in the world where the server
        gives them (None where it does not): what ``spatial`` fuses."""
        rgb, depth = self.frame(camera)
        return {
            "rgb": rgb,
            "depth": depth,
            "intrinsic_K": self._K(camera),
            "extrinsic_cam2world": self._cam2world.get(camera),
        }

    def _K(self, camera: str) -> np.ndarray | None:
        if self._view is not None:
            return self._intr.get(camera)
        image_key, _depth_key, index = self._cameras[camera]
        key = (
            "main"
            if index is None
            else index
            if isinstance(index, str)
            else f"extra_{index}"
        )
        try:
            return self._intrinsics(key)
        except Exception as exc:  # intrinsics are optional: no 3D, still masks
            logger.warning("intrinsics for %s unavailable: %s", camera, exc)
            return None

    def _sam3_call(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        result = self._sam3.call("sam3.segment", (), kwargs, timeout_s=120.0)
        if not isinstance(result, dict):
            raise RuntimeError(f"invalid SAM3 response: {result!r}")
        return result

    def segment(
        self,
        camera: str = "wrist",
        *,
        prompt: str | None = None,
        point: list[int] | None = None,
        min_score: float = 0.2,
        all: bool = False,
    ) -> dict[str, Any]:
        """SAM3 on the current frame of ``camera``; each mask gets a short id.

        ``all=False`` keeps the best mask only (one id). The result carries the
        overlay (uint8 [H, W, 3], every mask in its palette colour, the ids in rank
        order) and ``invalidated``: the ids dropped since the last perception call.
        """
        rgb, depth = self.frame(camera)
        invalidated = self._book.drain_invalidated()
        kwargs: dict[str, Any] = {
            "image_base64": _png_base64(rgb),
            "min_score": min_score,
        }
        if prompt is not None and prompt.strip():
            kwargs["text_prompt"] = prompt.strip()
        elif point is not None:
            kwargs["point"] = [int(point[0]), int(point[1])]
        else:
            raise ValueError("give a text prompt or a point [row, col]")
        if all:
            raw = self._sam3_call({**kwargs, "all": True})
            candidates = list(raw.get("detections") or [])
        else:
            raw = self._sam3_call(kwargs)
            candidates = [raw] if raw.get("found") else []
        K = self._K(camera)
        detections: list[dict[str, Any]] = []
        masks: list[np.ndarray] = []
        for rank, cand in enumerate(candidates):
            png = cand.get("mask_png_base64")
            if not png:
                continue
            mask = decode_mask_png(png)
            if mask.shape != rgb.shape[:2] or not mask.any():
                continue
            item = {
                "camera": camera,
                "prompt": kwargs.get("text_prompt"),
                "point": kwargs.get("point"),
                "rank": rank,
                "score": cand.get("score"),
                "box": cand.get("box"),
                **describe_mask(mask, depth, K),
                "mask_png_base64": png,
                "mask": mask,
            }
            item["id"] = self._book.add(item)
            detections.append(public(item))
            masks.append(mask)
        out: dict[str, Any] = {
            "found": bool(detections),
            "observation": self._epoch.observation,
            "camera": camera,
            "count": len(detections),
            "detections": detections,
            "ids": [d["id"] for d in detections],
            "invalidated": invalidated,
        }
        if detections:
            out["overlay"] = overlay_masks(rgb, masks)
        elif raw.get("reason"):
            out["reason"] = raw["reason"]
        return out

    def detector_frame(self, camera: str = "wrist") -> dict[str, Any]:
        """The current frame of ``camera`` for a caller that finds the boxes itself, and the
        observation those boxes must name (``detect_objects(boxes=..., observation=...)``)."""
        rgb, _depth = self.frame(camera)
        return {
            "observation": self._epoch.observation,
            "rgb": np.ascontiguousarray(rgb, dtype=np.uint8),
            "invalidated": self._book.drain_invalidated(),
        }

    def _boxes_of(
        self, rgb: np.ndarray, phrases: list[str], min_score: float | None, all: bool
    ) -> dict[str, Any]:
        """The detector service's boxes, from the model this server's meta named."""
        kwargs: dict[str, Any] = {
            "image_base64": _png_base64(rgb),
            "phrases": phrases,
            "all": all,
        }
        if min_score is not None:
            kwargs["box_threshold"] = min_score
        out = self._detector.call("detect.boxes", (), kwargs, timeout_s=300.0)
        if not isinstance(out, dict) or not isinstance(out.get("detections"), list):
            raise RuntimeError(f"invalid detector response: {out!r}")
        known = self._detector_info.get("model")
        if known is not None and out.get("model") != known:
            raise RuntimeError(
                f"the detector server now runs {out.get('model')}, not {known}: start the robot again"
            )
        return out

    def detect_objects(
        self,
        camera: str = "wrist",
        *,
        phrases: list[str] | None = None,
        min_score: float | None = None,
        all: bool = False,
        masks: bool = False,
        boxes: list[dict[str, Any]] | None = None,
        observation: int | None = None,
    ) -> dict[str, Any]:
        """Boxes for ``phrases`` on the current frame of ``camera``, each with a short id.

        ``all=False`` keeps the best box of each phrase; ``min_score`` replaces the detector's
        own least score. ``masks=True`` cuts each box into a mask with SAM 3's box prompt; a
        box SAM 3 finds nothing in is left out and counted (``unsegmented``). ``boxes``
        (``{"box": [x0, y0, x1, y1] pixels, "phrase", "score"?}``, with the ``observation``
        they were found on) are taken instead of a detector's where the server was started with
        ``--detector given``. The result is :meth:`segment`'s; a detection also has ``phrase``
        and ``region``: ``mask`` or ``box``.
        """
        given = self._detector == "given"
        if given == (boxes is None) or given == (phrases is not None):
            raise ValueError(
                "this server takes boxes, not phrases"
                if given
                else "this server's detector takes phrases, not boxes"
            )
        if masks and self._sam3 is None:
            raise ValueError("masks need a SAM3 server (--sam3)")
        rgb, depth = self.frame(camera)
        if given and observation != self._epoch.observation:
            raise ValueError(
                f"the boxes were found on observation {observation}, the current one is "
                f"{self._epoch.observation}: detect again"
            )
        found: dict[str, Any] = (
            {"detections": boxes}
            if given
            else self._boxes_of(rgb, list(phrases or []), min_score, all)
        )
        invalidated = self._book.drain_invalidated()
        candidates = found["detections"]
        K = self._K(camera)
        items: list[dict[str, Any]] = []
        shown: list[np.ndarray] = []
        unsegmented = 0
        for cand in candidates[:MAX_BOXES]:
            box = _inside(cand.get("box"), rgb.shape[1], rgb.shape[0])
            if box is None:
                continue
            item: dict[str, Any] = {
                "camera": camera,
                "prompt": None,
                "point": None,
                "phrase": cand.get("phrase"),
                "rank": len(items),
                "score": cand.get("score"),
                "box": box,
            }
            if cand.get("text"):
                item["text"] = cand["text"]
            if masks:
                cut = self._sam3_call(
                    {"image_base64": _png_base64(rgb), "box": box, "min_score": 0.0}
                )
                png = cut.get("mask_png_base64") if cut.get("found") else None
                mask = decode_mask_png(png) if png else None
                if mask is None or mask.shape != rgb.shape[:2] or not mask.any():
                    unsegmented += 1
                    continue
                item.update(
                    {
                        "region": "mask",
                        "mask_score": cut.get("score"),
                        **describe_mask(mask, depth, K),
                        "mask_png_base64": png,
                        "mask": mask,
                    }
                )
                shown.append(mask)
            else:
                item.update({"region": "box", **_describe_box(box, depth, K)})
                shown.append(_outline(box, rgb.shape[:2]))
            items.append(item)
        for item in items:
            item["id"] = self._book.add(item)
        out: dict[str, Any] = {
            "found": bool(items),
            "observation": self._epoch.observation,
            "camera": camera,
            "count": len(items),
            "detections": [public(d) for d in items],
            "ids": [d["id"] for d in items],
            "invalidated": invalidated,
        }
        if len(candidates) > MAX_BOXES:
            out["left_out"] = len(candidates) - MAX_BOXES
        if unsegmented:
            out["unsegmented"] = unsegmented
        if items:
            out["overlay"] = overlay_masks(rgb, shown)
        else:
            out["reason"] = found.get("reason") or (
                "SAM3 cut no mask out of the boxes" if unsegmented else "no box"
            )
        return out

    def segment_at(
        self,
        camera: str = "wrist",
        *,
        points: list[list[int]] | None = None,
        labels: list[int] | None = None,
        box: list[float] | None = None,
        prompt: str | None = None,
        min_score: float = 0.2,
    ) -> dict[str, Any]:
        """One SAM 3 mask from labelled ``points`` ``[[row, col], ...]`` (1 on the object, 0 off
        it), a ``box`` ``[x0, y0, x1, y1]``, or both; or the best mask of ``prompt`` corrected
        by the points. The result is :meth:`segment`'s."""
        text = (prompt or "").strip()
        if text and not points:
            raise ValueError("prompt goes with the points that correct its mask")
        if not points and box is None:
            raise ValueError("give points, a box, or both")
        rgb, depth = self.frame(camera)
        invalidated = self._book.drain_invalidated()
        kwargs: dict[str, Any] = {
            "image_base64": _png_base64(rgb),
            "min_score": min_score,
        }
        if text:
            kwargs["text_prompt"] = text
        if points:
            kwargs["points"] = points
            kwargs["labels"] = labels if labels is not None else [1] * len(points)
        if box is not None:
            kwargs["box"] = box
        raw = self._sam3_call(kwargs)
        out: dict[str, Any] = {
            "found": False,
            "observation": self._epoch.observation,
            "camera": camera,
            "count": 0,
            "detections": [],
            "ids": [],
            "invalidated": invalidated,
        }
        png = raw.get("mask_png_base64") if raw.get("found") else None
        mask = decode_mask_png(png) if png else None
        if mask is None or mask.shape != rgb.shape[:2] or not mask.any():
            out["reason"] = raw.get("reason") or "no mask"
            return out
        item = {
            "camera": camera,
            "prompt": text or None,
            "point": None,
            "rank": 0,
            "score": raw.get("score"),
            "box": box,
            "region": "mask",
            **describe_mask(mask, depth, self._K(camera)),
            "mask_png_base64": png,
            "mask": mask,
        }
        item["id"] = self._book.add(item)
        out.update(
            found=True,
            count=1,
            detections=[public(item)],
            ids=[item["id"]],
            overlay=overlay_masks(rgb, [mask]),
        )
        return out

    def _resolve(self, id: str, action: str) -> dict[str, Any]:
        invalidated = self._book.drain_invalidated()
        try:
            item = getattr(self._book, action)(str(id))
        except DetectionStale as exc:
            return {
                "ok": False,
                "id": id,
                "error": str(exc),
                "invalidated": invalidated,
                **self._book.summary(),
            }
        return {
            "ok": True,
            "detection": public(item),
            "invalidated": invalidated,
            **self._book.summary(),
        }

    def select_detection(self, id: str) -> dict[str, Any]:
        """Make ``id`` the selected mask of the current observation."""
        return self._resolve(id, "select")

    def reject_detection(self, id: str) -> dict[str, Any]:
        """Exclude ``id`` (it stays resolvable but is marked rejected)."""
        return self._resolve(id, "reject")

    def enhance_depth(self, camera: str = "wrist") -> dict[str, Any]:
        """Replace ``camera``'s depth in the current observation with the fused depth.

        Sensor holes are filled with the UniDepth estimate scaled to their overlap;
        a camera without depth takes the estimate as-is (``utils/depth.py``). Returns
        the fused depth (float32 [H, W], metres, 0 = none) and the fusion report.
        """
        rgb, sensor = self.frame(camera)
        mono, info = self._depth.estimate(rgb, self._K(camera))
        fused, report = fuse_depth(sensor, mono)
        self._frames[camera] = (rgb, fused)
        self._enhanced[camera] = report
        return {
            "ok": True,
            "observation": self._epoch.observation,
            "camera": camera,
            "depth": fused,
            "report": report,
            "estimate": info,
            "invalidated": self._book.drain_invalidated(),
        }


def render_view(
    facade: Any,
    *,
    size: int | None = None,
    intrinsics: bool = True,
    flip: bool = False,
    cameras: dict[str, str] | None = None,
) -> View:
    """A :data:`View` over a simulator facade's ``env.render_camera`` (``depth=True``: rgb, or
    ``[rgb, depth]``) and ``env.get_camera_meta``: the frame the model sees. ``size`` passes
    ``height`` / ``width`` to both; ``flip`` turns a bottom-up render (robosuite's native
    orientation) upright; ``cameras`` maps an alias to the server's camera name. K is left out
    where it does not describe the image: ``intrinsics=False`` (a letterbox, an OpenGL
    convention), a flipped image, a camera without metadata, or metadata of another size."""
    rpc = facade._rpc

    def view(camera: str) -> dict[str, Any]:
        name = (cameras or {}).get(camera, camera)
        sized = {"height": size, "width": size} if size else {}
        out = rpc["env.render_camera"](camera_name=name, depth=True, **sized)
        rgb, depth = (
            (out[0], out[1])
            if isinstance(out, (list, tuple)) and len(out) == 2
            else (out, None)
        )
        rgb = np.asarray(rgb)
        if depth is not None:
            depth = np.asarray(depth, dtype=np.float32)
        if flip:
            rgb = np.ascontiguousarray(rgb[::-1])
            depth = None if depth is None else np.ascontiguousarray(depth[::-1])
        K = T = None
        if intrinsics and not flip:
            try:
                meta = rpc["env.get_camera_meta"](camera_name=name, **sized)
            except Exception:  # a camera without calibration: masks, no camera point
                meta = None
            if isinstance(meta, dict):
                h, w = meta.get("height"), meta.get("width")
                if (h is None or int(h) == rgb.shape[0]) and (
                    w is None or int(w) == rgb.shape[1]
                ):
                    K = meta.get("intrinsic_K")
                    T = meta.get("extrinsic_cam2world")
        out = {"rgb": rgb, "depth": depth, "intrinsic_K": K}
        # The camera pose too where the meta has it (the grasp planner's View needs it).
        if T is not None:
            out["extrinsic_cam2world"] = np.asarray(T, dtype=np.float64)
        return out

    return view


def install_perception(
    facade: Any,
    args: Any,
    *,
    cameras: Cameras | list[str] | tuple[str, ...],
    view: View | None = None,
    intrinsics: Callable[[str], np.ndarray | None] = lambda key: None,
    mutating: tuple[str, ...] = (),
    names: dict[str, str] | None = None,
    grasp: Any | None = None,
) -> Perception | None:
    """Install a :class:`Perception` for ``args.sam3`` / ``args.unidepth`` on a constructed
    facade (nothing without either): the primitives under ``names`` (default
    :data:`SIM_NAMES`), ids expiring on :data:`MOTION_METHODS` plus the robot's own
    ``mutating`` motions. With ``grasp`` (a facade's :class:`GraspPlanner` built before the
    perception) the two share one id counter and observation clock, and the planner accepts
    the detection ids as ``mask_id``: two books minting ``d1`` for two objects would let
    ``plan_grasp(mask_id="d1")`` grasp the other one."""
    perception = Perception.from_urls(
        sam3=getattr(args, "sam3", None) or None,
        unidepth=getattr(args, "unidepth", None) or None,
        detector=getattr(args, "detector", None) or None,
        cameras=cameras,
        intrinsics=intrinsics,
        view=view,
        names=SIM_NAMES if names is None else names,
        epoch=grasp.epoch if grasp is not None else None,
    )
    spatial = getattr(args, "spatial", "") or ""
    if perception is None and spatial:
        # The map needs the cameras and the observation clock, not the detector.
        perception = Perception(
            cameras=cameras,
            intrinsics=intrinsics,
            view=view,
            names=SIM_NAMES if names is None else names,
            epoch=grasp.epoch if grasp is not None else None,
        )
    if perception is not None:
        perception.install(facade, mutating=MOTION_METHODS + tuple(mutating))
        # Named on the facade for a rehearsal, which puts its ids back (utils/sim_snapshot.py).
        facade._perception = perception
        if grasp is not None:
            grasp.attach_masks(perception.book)
        if spatial:
            from pi_embodied_services.spatial.service import install_spatial

            install_spatial(facade, perception, args)
    return perception


def add_perception_arguments(parser: Any, *, sam3: bool = False) -> None:
    """``--unidepth`` (and ``--sam3`` for a server without one): the perception services."""
    if sam3:
        parser.add_argument(
            "--sam3",
            default="",
            help="SAM3 server URL: adds env.detect / env.select_detection / env.reject_detection",
        )
    parser.add_argument(
        "--unidepth",
        default="",
        help="UniDepth server URL: adds env.enhance_depth",
    )
    parser.add_argument(
        "--detector",
        default="",
        help="open-vocabulary detector server URL: adds env.detect_objects, and with --sam3 "
        "env.segment_at; 'sam3' adds only the latter, 'given' takes the caller's boxes",
    )
    from pi_embodied_services.spatial.options import add_spatial_arguments

    add_spatial_arguments(parser)


__all__ = [
    "FRANKA_CAMERAS",
    "MAX_BOXES",
    "NAMES",
    "SIM_NAMES",
    "Cameras",
    "Perception",
    "View",
    "add_perception_arguments",
    "franka_intrinsics",
    "install_perception",
    "render_view",
]
