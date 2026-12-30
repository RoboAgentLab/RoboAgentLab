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

"""RPC server for open-vocabulary object detection: boxes for phrases.

Run manually with::

    python -m pi_embodied_services.components.detector_server --port 18920 \
        --provider grounding-dino|owlv2 [--model <Hub id> | <folder>] \
        [--box-threshold X] [--text-threshold X] [--device auto|cpu|cuda] [--threads N]

An env server started with ``--detector <url>`` asks it (``utils/perception.py``,
``env.detect_objects``), which pi's ``--detector grounding-dino|owlv2`` sets up;
``--serve-models detector`` starts it at ``services.detector`` with the interpreter the
deployment config names as ``python.detector``: the ``detector`` extra's own venv
(``services/setup.sh detector``). Two model families, both through transformers:

- ``grounding-dino`` (``IDEA-Research/grounding-dino-tiny``, Apache-2.0): the phrases of one
  call are joined into one caption, ``mug. plate.``, as the model expects. A box belongs to
  the phrase that holds its highest token; that token's probability is its score
  (``box_threshold``), and ``text`` is the phrase's words at or above ``text_threshold``.
- ``owlv2`` (``google/owlv2-base-patch16-ensemble``, Apache-2.0): each phrase is one query,
  put as ``a photo of a <phrase>``; a box belongs to the phrase with the highest probability.

Boxes come back as ``[x0, y0, x1, y1]`` in pixels of the image sent, clipped to it, best
first; of two boxes of one phrase that overlap by more than ``--nms-iou`` the better stays.
``detect.info`` and every reply name the model by its name and the SHA-256 of its weights.
The weights are read from a folder, or fetched by huggingface_hub at the first start
(``HF_ENDPOINT`` selects a mirror, ``HF_HUB_OFFLINE=1`` reads the cache only).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from PIL import Image

from pi_embodied_services.components.embed_server import weights_id
from pi_embodied_services.utils.logging import get_logger
from pi_embodied_services.utils.rpc import RpcFacade

logger = get_logger("detector_server")

#: By provider: the default model, the ``model_type`` of its transformers config, and the least
#: score of a box (the values of the two model cards' own examples).
PROVIDERS: dict[str, dict[str, Any]] = {
    "grounding-dino": {
        "model": "IDEA-Research/grounding-dino-tiny",
        "model_type": "grounding-dino",
        "box_threshold": 0.4,
        "text_threshold": 0.3,
    },
    "owlv2": {
        "model": "google/owlv2-base-patch16-ensemble",
        "model_type": "owlv2",
        "box_threshold": 0.1,
        "text_threshold": None,
    },
}
MAX_PHRASES = 32
MAX_PHRASE_CHARS = 120
#: The tokens Grounding DINO's text encoder reads: a longer caption loses its last phrases.
MAX_CAPTION_TOKENS = 256


@dataclass
class Raw:
    """What a model says of an image: ``scores[query, phrase]`` in [0, 1], ``boxes[query]`` as
    ``cxcywh`` fractions of ``extent`` (width, height in pixels of the image sent), and per
    query and phrase the words that matched, where the model tells them apart."""

    scores: np.ndarray
    boxes: np.ndarray
    extent: tuple[float, float]
    words: list[dict[int, str]] = field(default_factory=list)


class Backend(Protocol):
    """What the facade needs of a detector (transformers', or a test's stand-in)."""

    provider: str
    model_id: str

    def forward(
        self, image: Image.Image, phrases: list[str], text_threshold: float | None
    ) -> Raw: ...


def cxcywh_to_xyxy(boxes: np.ndarray, extent: tuple[float, float]) -> np.ndarray:
    """``[cx, cy, w, h]`` fractions of ``extent`` as ``[x0, y0, x1, y1]`` pixels."""
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    w, h = extent
    out = np.stack(
        [
            b[:, 0] - b[:, 2] / 2,
            b[:, 1] - b[:, 3] / 2,
            b[:, 0] + b[:, 2] / 2,
            b[:, 1] + b[:, 3] / 2,
        ],
        axis=1,
    )
    return out * np.array([w, h, w, h], dtype=np.float64)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union of two ``xyxy`` boxes."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return float(
        inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    )


def clean_phrases(phrases: Any) -> list[str]:
    """The phrases as the models get them: one line each, without the full stop that would end a
    phrase inside a caption. Two that become the same are an error: a box could not name one."""
    if not isinstance(phrases, list) or not 1 <= len(phrases) <= MAX_PHRASES:
        raise ValueError(f"phrases is a list of 1 to {MAX_PHRASES} strings")
    if not all(isinstance(p, str) for p in phrases):
        raise ValueError("each phrase is a string")
    out = [re.sub(r"[\s.]+", " ", p).strip().lower() for p in phrases]
    if not all(out) or any(len(p) > MAX_PHRASE_CHARS for p in out):
        raise ValueError(f"each phrase has 1 to {MAX_PHRASE_CHARS} characters")
    if len(set(out)) != len(out):
        raise ValueError(f"the phrases {out} are not all different")
    return out


def caption_spans(phrases: list[str]) -> tuple[str, list[tuple[int, int]]]:
    """Grounding DINO's caption (``mug. plate.``) and each phrase's characters in it."""
    caption, spans = "", []
    for p in phrases:
        if caption:
            caption += " "
        spans.append((len(caption), len(caption) + len(p)))
        caption += p + "."
    return caption, spans


def ground(
    probs: np.ndarray,
    offsets: list[tuple[int, int]],
    spans: list[tuple[int, int]],
    caption: str,
    text_threshold: float,
) -> tuple[np.ndarray, list[dict[int, str]]]:
    """Token probabilities ``[query, token]`` as phrase scores ``[query, phrase]``, and the
    words of each phrase at or above ``text_threshold``. ``offsets`` are the tokens' characters
    in ``caption`` (empty for the special ones); the full stops belong to no phrase."""
    tokens = [
        [t for t, (a, b) in enumerate(offsets) if a < b and a >= lo and b <= hi]
        for lo, hi in spans
    ]
    if not all(tokens):
        raise ValueError(
            "the caption is longer than the model reads: give fewer phrases"
        )
    scores = np.stack([probs[:, t].max(axis=1) for t in tokens], axis=1)
    words: list[dict[int, str]] = []
    for row in probs:
        said: dict[int, str] = {}
        for i, own in enumerate(tokens):
            kept = [t for t in own if row[t] >= text_threshold]
            # Two tokens of one word ("rame", "##kin") are not put apart.
            text = ""
            for n, t in enumerate(kept):
                a, b = offsets[t]
                glued = n > 0 and offsets[kept[n - 1]][1] == a
                text += ("" if glued or not text else " ") + caption[a:b]
            said[i] = text
        words.append(said)
    return scores, words


def owl_query(phrase: str) -> str:
    """A phrase as OWLv2's training prompts put it."""
    if phrase.startswith("a photo of"):
        return phrase
    return "a photo of a " + re.sub(r"^(?:a|an|the) ", "", phrase)


class _Transformers:
    """The folder, the id and the device of a transformers checkpoint."""

    def __init__(
        self, provider: str, model: str, device: str, threads: int | None
    ) -> None:
        try:
            import torch
            import transformers  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "torch or transformers is missing; install the detector extra into its own "
                'environment (services/setup.sh detector, or pip install -e "services[detector]") '
                "and name its python as python.detector"
            ) from exc
        if threads:
            torch.set_num_threads(threads)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        folder = Path(model).expanduser()
        if not folder.is_dir():
            from huggingface_hub import snapshot_download

            folder = Path(
                snapshot_download(
                    model, allow_patterns=["*.json", "*.txt", "*.safetensors"]
                )
            )
        kind = json.loads((folder / "config.json").read_text()).get("model_type")
        if kind != PROVIDERS[provider]["model_type"]:
            raise RuntimeError(f"{model} is a {kind} model, not {provider}")
        self.provider = provider
        self.model_id = f"{model.rstrip('/').split('/')[-1]}@{weights_id(folder)}"
        logger.info("loading %s on %s", self.model_id, device)
        self._folder = str(folder)
        self._torch = torch
        self._device = device

    def _ready(self, model: Any) -> Any:
        return model.float().to(self._device).eval()


class GroundingDinoBackend(_Transformers):
    """Grounding DINO: a caption of phrases, and per query a logit for each of its tokens."""

    def __init__(self, model: str, device: str, threads: int | None = None) -> None:
        super().__init__("grounding-dino", model, device, threads)
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self._processor = AutoProcessor.from_pretrained(self._folder)
        self._model = self._ready(
            AutoModelForZeroShotObjectDetection.from_pretrained(
                self._folder, use_safetensors=True
            )
        )

    def forward(
        self, image: Image.Image, phrases: list[str], text_threshold: float | None
    ) -> Raw:
        caption, spans = caption_spans(phrases)
        inputs = self._processor(images=image, text=caption, return_tensors="pt")
        encoded = self._processor.tokenizer(caption, return_offsets_mapping=True)
        ids = inputs["input_ids"][0].tolist()
        if len(ids) > MAX_CAPTION_TOKENS or list(encoded["input_ids"]) != ids:
            raise ValueError(
                "the caption is longer than the model reads: give fewer phrases"
            )
        with self._torch.inference_mode():
            out = self._model(**inputs.to(self._device))
        probs = out.logits[0].sigmoid().cpu().numpy()
        offsets = [(int(a), int(b)) for a, b in encoded["offset_mapping"]]
        scores, words = ground(
            probs, offsets, spans, caption, float(text_threshold or 0)
        )
        return Raw(scores, out.pred_boxes[0].cpu().numpy(), image.size, words)


class Owlv2Backend(_Transformers):
    """OWLv2: one text query per phrase. Its processor pads the image to a square at the right
    and the bottom, so its boxes are fractions of the longer side both ways."""

    def __init__(self, model: str, device: str, threads: int | None = None) -> None:
        super().__init__("owlv2", model, device, threads)
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self._processor = Owlv2Processor.from_pretrained(self._folder)
        self._model = self._ready(
            Owlv2ForObjectDetection.from_pretrained(self._folder, use_safetensors=True)
        )

    def forward(
        self, image: Image.Image, phrases: list[str], text_threshold: float | None
    ) -> Raw:
        inputs = self._processor(
            text=[[owl_query(p) for p in phrases]],
            images=image,
            return_tensors="pt",
            truncation=True,
        ).to(self._device)
        with self._torch.inference_mode():
            out = self._model(**inputs)
        side = float(max(image.size))
        return Raw(
            out.logits[0].sigmoid().cpu().numpy(),
            out.pred_boxes[0].cpu().numpy(),
            (side, side),
        )


BACKENDS = {"grounding-dino": GroundingDinoBackend, "owlv2": Owlv2Backend}


def decode(
    raw: Raw,
    phrases: list[str],
    size: tuple[int, int],
    *,
    box_threshold: float,
    nms_iou: float,
    best_of_each: bool,
) -> list[dict[str, Any]]:
    """The boxes at or above ``box_threshold``, best first: each query for its best phrase only,
    clipped to the image (``size``: width, height), empty ones dropped, duplicates of one phrase
    dropped; ``best_of_each`` keeps the best box of each phrase."""
    boxes = cxcywh_to_xyxy(raw.boxes, raw.extent)
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, size[0])
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, size[1])
    phrase = raw.scores.argmax(axis=1)
    score = raw.scores.max(axis=1)
    kept: list[dict[str, Any]] = []
    for q in np.argsort(-score, kind="stable"):
        if not score[q] >= box_threshold:
            break
        box, i = boxes[q], int(phrase[q])
        # Less than a pixel wide or high shows nothing.
        if not np.isfinite(box).all() or box[2] - box[0] < 1 or box[3] - box[1] < 1:
            continue
        same = [k for k in kept if k["phrase_index"] == i]
        if same and (
            best_of_each or any(iou(box, np.asarray(k["box"])) > nms_iou for k in same)
        ):
            continue
        item = {
            "box": [round(float(v), 2) for v in box],
            "score": round(float(score[q]), 5),
            "phrase_index": i,
            "phrase": phrases[i],
        }
        if raw.words:
            item["text"] = raw.words[q][i]
        kept.append(item)
    return kept


def _fraction(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1")
    return float(value)


class DetectorFacade(RpcFacade):
    """RPC server wrapping one open-vocabulary detector."""

    SERVICE_NAME = "detector"

    def __init__(
        self,
        backend: Backend,
        *,
        box_threshold: float | None = None,
        text_threshold: float | None = None,
        nms_iou: float = 0.5,
    ) -> None:
        super().__init__()
        self._backend = backend
        own = PROVIDERS[backend.provider]
        self._box = _fraction(
            "box_threshold",
            own["box_threshold"] if box_threshold is None else box_threshold,
        )
        if own["text_threshold"] is None:
            if text_threshold is not None:
                raise ValueError(f"{backend.provider} has no text threshold")
            self._text = None
        else:
            self._text = _fraction(
                "text_threshold",
                own["text_threshold"] if text_threshold is None else text_threshold,
            )
        self._nms = _fraction("nms_iou", nms_iou)
        self._rpc["detect.info"] = self.info
        self._rpc["detect.boxes"] = self.boxes
        self._readonly_methods.update({"detect.info", "detect.boxes"})

    def info(self) -> dict[str, Any]:
        """The provider, the model's id and the thresholds a call without its own uses."""
        return {
            "provider": self._backend.provider,
            "model": self._backend.model_id,
            "box_threshold": self._box,
            "text_threshold": self._text,
            "nms_iou": self._nms,
        }

    def boxes(
        self,
        image_base64: str,
        phrases: list[str],
        *,
        box_threshold: float | None = None,
        text_threshold: float | None = None,
        all: bool = True,
    ) -> dict[str, Any]:
        """Boxes for ``phrases`` in one image; ``all=False`` keeps the best of each phrase.

        Returns ``detections`` (``box`` xyxy in pixels, ``score``, ``phrase`` and its index,
        ``text``: Grounding DINO's matched words), ``model``, ``provider``, ``image_size``
        [width, height], and with no box ``reason`` (the best score there was).
        """
        asked = clean_phrases(phrases)
        least = (
            self._box
            if box_threshold is None
            else _fraction("box_threshold", box_threshold)
        )
        if text_threshold is not None and self._text is None:
            raise ValueError(f"{self._backend.provider} has no text threshold")
        words = (
            self._text
            if text_threshold is None
            else _fraction("text_threshold", text_threshold)
        )
        if not isinstance(image_base64, str) or not image_base64:
            raise ValueError("image_base64 must be a non-empty string")
        try:
            with Image.open(
                io.BytesIO(base64.b64decode(image_base64, validate=True))
            ) as source:
                image = source.convert("RGB")
        except Exception as exc:
            raise ValueError(f"invalid image data: {exc}") from exc
        raw = self._backend.forward(image, asked, words)
        found = decode(
            raw,
            asked,
            image.size,
            box_threshold=least,
            nms_iou=self._nms,
            best_of_each=not all,
        )
        out: dict[str, Any] = {
            "detections": found,
            "provider": self._backend.provider,
            "model": self._backend.model_id,
            "image_size": list(image.size),
        }
        if not found:
            top = float(raw.scores.max()) if raw.scores.size else 0.0
            out["reason"] = f"no box at or above the score {least:.3f} (best {top:.3f})"
        return out


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="pi-embodied open-vocabulary detector server"
    )
    parser.add_argument("--transport", choices=["http"], default="http")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18920)
    parser.add_argument(
        "--provider", choices=sorted(PROVIDERS), default="grounding-dino"
    )
    parser.add_argument(
        "--model",
        default="",
        help="a model of the provider's family: its folder, or its id on the Hugging Face Hub",
    )
    parser.add_argument(
        "--box-threshold",
        type=float,
        default=None,
        help="least score of a box (grounding-dino 0.4, owlv2 0.1)",
    )
    parser.add_argument(
        "--text-threshold",
        type=float,
        default=None,
        help="grounding-dino: least score of a word that is named as matched (0.3)",
    )
    parser.add_argument(
        "--nms-iou",
        type=float,
        default=0.5,
        help="two boxes of one phrase that overlap by more are one (1: keep all)",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--threads", type=int, default=None, help="CPU threads (torch's choice)"
    )
    parser.add_argument(
        "--cuda-device",
        type=int,
        default=None,
        help="GPU device exposed through CUDA_VISIBLE_DEVICES.",
    )
    parser.add_argument(
        "--parent-watch",
        action="store_true",
        help="watch parent process via stdin pipe and exit when it dies",
    )
    return parser


def main() -> None:
    """Load the detector and serve until terminated."""
    args = _build_argparser().parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    if args.cuda_device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.cuda_device)
    model = args.model or PROVIDERS[args.provider]["model"]
    facade = DetectorFacade(
        BACKENDS[args.provider](model, args.device, args.threads),
        box_threshold=args.box_threshold,
        text_threshold=args.text_threshold,
        nms_iou=args.nms_iou,
    )
    facade.serve(
        transport=args.transport,
        host=args.host,
        port=args.port,
        parent_watch=args.parent_watch,
    )


if __name__ == "__main__":
    main()
