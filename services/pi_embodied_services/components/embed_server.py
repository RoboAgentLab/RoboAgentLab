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

"""RPC server that turns texts into embedding vectors, for search by meaning.

Run manually with::

    python -m pi_embodied_services.components.embed_server --port 18910 \
        [--model intfloat/e5-base-v2 | <folder>] [--device auto|cpu|cuda] [--threads N]

pi's ``--retrieval dense|hybrid`` asks it at ``services.embed``; ``--serve-models embed``
starts it there with the interpreter the deployment config names as ``python.embed``: the
``embed`` extra's own venv (``services/setup.sh embed``). The model is an E5 text encoder
(``intfloat/e5-base-v2``, MIT, by default), used as its model card says: a query is
embedded as ``query: <text>`` and a stored text as ``passage: <text>``, the last hidden
states are averaged over the text's tokens, and the mean is scaled to length 1, so that a
dot product is the cosine. Texts are cut at the model's 512 tokens; a reply counts how many
were.

``embed.info`` and every reply name the model by its name and the SHA-256 of its weights, so
that a caller never compares vectors of two models. The weights are read from a folder, or
fetched by huggingface_hub at the first start (``HF_ENDPOINT`` selects a mirror,
``HF_HUB_OFFLINE=1`` reads the cache only).
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from pi_embodied_services.utils.logging import get_logger
from pi_embodied_services.utils.rpc import RpcFacade

logger = get_logger("embed_server")

DEFAULT_MODEL = "intfloat/e5-base-v2"
#: What an E5 model expects in front of a text, by what the text is.
PREFIX = {"query": "query: ", "passage": "passage: "}
MAX_TOKENS = 512
#: The most texts one call embeds, and how many of them run through the model at once.
MAX_TEXTS = 256
BATCH = 16


def average_pool(hidden: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The mean of the last hidden states ``[texts, tokens, dim]`` over the tokens ``mask`` keeps."""
    m = np.asarray(mask, dtype=np.float64)[..., None]
    return (np.asarray(hidden, dtype=np.float64) * m).sum(axis=1) / m.sum(axis=1)


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Each row at length 1, float32."""
    v = np.asarray(vectors, dtype=np.float64)
    n = np.linalg.norm(v, axis=1, keepdims=True)
    if not np.isfinite(n).all() or (n == 0).any():
        raise ValueError("the model gave a vector that is zero or not finite")
    return (v / n).astype(np.float32)


def weights_id(folder: Path) -> str:
    """``<sha256, 16 hex>`` of a model folder's safetensors files, by name and bytes."""
    files = sorted(folder.glob("*.safetensors"))
    if not files:
        raise RuntimeError(f"{folder}: no .safetensors weights")
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode())
        one = hashlib.sha256()
        with f.open("rb") as fh:
            while chunk := fh.read(1 << 22):
                one.update(chunk)
        h.update(one.digest())
    return h.hexdigest()[:16]


class Backend(Protocol):
    """What the facade needs of a text encoder (E5's, or a test's stand-in)."""

    model_id: str
    dim: int

    def hidden_states(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray, int]:
        """Last hidden states, attention mask, and how many texts were cut."""
        ...


class E5Backend:
    """A BERT-style encoder of transformers, in float32."""

    def __init__(self, model: str, device: str, threads: int | None = None) -> None:
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "torch or transformers is missing; install the embed extra into its own "
                'environment (services/setup.sh embed, or pip install -e "services[embed]") '
                "and name its python as python.embed"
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
        name = model.rstrip("/").split("/")[-1]
        self.model_id = f"{name}@{weights_id(folder)}"
        logger.info("loading %s on %s", self.model_id, device)
        self._torch = torch
        self._device = device
        self._tokenizer = AutoTokenizer.from_pretrained(str(folder))
        self._model = AutoModel.from_pretrained(str(folder), use_safetensors=True)
        self._model = self._model.float().to(device).eval()
        self.dim = int(self._model.config.hidden_size)

    def hidden_states(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray, int]:
        batch = self._tokenizer(
            texts,
            max_length=MAX_TOKENS,
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(self._device)
        # A full row may just fit: only a text that is longer without the limit was cut.
        full = batch["attention_mask"].sum(dim=1) >= MAX_TOKENS
        cut = sum(
            len(self._tokenizer(t, truncation=False)["input_ids"]) > MAX_TOKENS
            for t, f in zip(texts, full.tolist(), strict=True)
            if f
        )
        with self._torch.inference_mode():
            out = self._model(**batch).last_hidden_state
        return out.cpu().numpy(), batch["attention_mask"].cpu().numpy(), cut


class EmbedFacade(RpcFacade):
    """RPC server wrapping one text encoder."""

    SERVICE_NAME = "embed"

    def __init__(self, backend: Backend) -> None:
        super().__init__()
        self._backend = backend
        self._rpc["embed.info"] = self.info
        self._rpc["embed.encode"] = self.encode
        self._readonly_methods.update({"embed.info", "embed.encode"})

    def info(self) -> dict[str, Any]:
        """The model's id, the length of its vectors, and where a text is cut."""
        return {
            "model": self._backend.model_id,
            "dim": self._backend.dim,
            "max_tokens": MAX_TOKENS,
        }

    def encode(self, texts: list[str], kind: str) -> dict[str, Any]:
        """Unit vectors ``float32[len(texts), dim]`` of ``texts``, each a ``query`` or a ``passage``.

        Returns ``vectors``, ``model`` and ``cut`` (how many texts were longer than the model reads).
        """
        if kind not in PREFIX:
            raise ValueError(f"kind is one of {sorted(PREFIX)}, not {kind!r}")
        if not isinstance(texts, list) or not 1 <= len(texts) <= MAX_TEXTS:
            raise ValueError(f"texts is a list of 1 to {MAX_TEXTS} strings")
        if not all(isinstance(t, str) and t.strip() for t in texts):
            raise ValueError("each text is a non-empty string")
        out, cut = [], 0
        for i in range(0, len(texts), BATCH):
            hidden, mask, n = self._backend.hidden_states(
                [PREFIX[kind] + t for t in texts[i : i + BATCH]]
            )
            out.append(normalize(average_pool(hidden, mask)))
            cut += n
        return {
            "vectors": np.concatenate(out),
            "model": self._backend.model_id,
            "cut": cut,
        }


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="pi-embodied text embedding server")
    parser.add_argument("--transport", choices=["http"], default="http")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18910)
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="an E5 model: its folder, or its id on the Hugging Face Hub",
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
    """Load the encoder and serve until terminated."""
    args = _build_argparser().parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    if args.cuda_device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.cuda_device)
    facade = EmbedFacade(E5Backend(args.model, args.device, args.threads))
    facade.serve(
        transport=args.transport,
        host=args.host,
        port=args.port,
        parent_watch=args.parent_watch,
    )


if __name__ == "__main__":
    main()
