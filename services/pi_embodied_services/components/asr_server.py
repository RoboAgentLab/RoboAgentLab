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

"""RPC server that turns an operator's spoken words into text (speech recognition).

Run manually with::

    python -m pi_embodied_services.components.asr_server --port 18900 \
        [--model tiny.en|base.en|small.en] [--device auto|cpu|cuda]

pi's ``--serve-models asr`` starts it on the port of ``services.asr`` with the
interpreter the deployment config names as ``python.asr``: the ``asr`` extra's own
venv (``services/setup.sh asr``). The model is faster-whisper (MIT): Whisper
converted to CTranslate2, int8 on the CPU and float16 on a CUDA GPU. Its weights
(``Systran/faster-whisper-<model>`` on the Hugging Face Hub) are fetched by
huggingface_hub at the first start, so ``HF_ENDPOINT`` selects a mirror and
``HF_HUB_OFFLINE=1`` reads the cache only.

The service exposes ``asr.transcribe``: one WAV clip (16-bit PCM, mono or stereo,
any sample rate; base64 bytes, or a path on the server's host) to its text and the
segments the model found. A clip whose loudest 20 ms frame stays below
``--silence-dbfs`` is silence: its text is empty and the model does not run on it.
On the clips that do run, faster-whisper's voice-activity filter (Silero VAD) skips
the stretches without speech.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import logging
import math
import os
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from pi_embodied_services.utils.logging import get_logger
from pi_embodied_services.utils.rpc import RpcFacade

logger = get_logger("asr_server")

#: The sample rate Whisper's features are computed at.
TARGET_RATE = 16_000
#: The English-only Whisper sizes this server loads (``--model``).
MODELS = ("tiny.en", "base.en", "small.en")
DEFAULT_MODEL = "tiny.en"
#: Loudest-frame level below which a clip is silence, in dB relative to full scale
#: (a full-scale square wave is 0 dBFS, a full-scale sine -3 dBFS). Speech near a
#: microphone peaks far above it; a quiet room's hiss stays below.
DEFAULT_SILENCE_DBFS = -50.0
FRAME_S = 0.02

_PCM = 1
_EXTENSIBLE = 0xFFFE
#: KSDATAFORMAT_SUBTYPE_PCM, the sub-format of a WAVE_FORMAT_EXTENSIBLE file that holds PCM.
_PCM_GUID = bytes.fromhex("0100000000001000800000aa00389b71")
_ENCODINGS = {
    2: "Microsoft ADPCM",
    3: "IEEE float",
    6: "A-law",
    7: "mu-law",
    0x11: "IMA ADPCM",
    0x55: "MP3",
}


def decode_wav(data: bytes) -> tuple[np.ndarray, int]:
    """16-bit PCM WAV bytes as float32 samples ``[frames, channels]`` in [-1, 1) and the sample rate.

    Mono and stereo only; any other encoding, sample width or channel count is refused
    with the reason, as is a file whose data chunk is shorter than its header says
    (a clip that was still being written).
    """
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("not a WAV file (no RIFF/WAVE header)")
    fmt: bytes | None = None
    pcm: bytes | None = None
    pos = 12
    while pos + 8 <= len(data):
        chunk = data[pos : pos + 4]
        size = int.from_bytes(data[pos + 4 : pos + 8], "little")
        body = data[pos + 8 : pos + 8 + size]
        if chunk == b"fmt ":
            fmt = body
        elif chunk == b"data":
            if len(body) < size:
                raise ValueError(
                    f"WAV data chunk is cut short: {len(body)} of {size} bytes "
                    "(was the clip still being written?)"
                )
            pcm = body
            break
        # Chunks are word-aligned: an odd size is followed by a pad byte.
        pos += 8 + size + (size & 1)
    if fmt is None:
        raise ValueError("WAV has no fmt chunk")
    if pcm is None:
        raise ValueError("WAV has no data chunk")
    if len(fmt) < 16:
        raise ValueError("WAV fmt chunk is too short")
    tag = int.from_bytes(fmt[0:2], "little")
    channels = int.from_bytes(fmt[2:4], "little")
    rate = int.from_bytes(fmt[4:8], "little")
    block = int.from_bytes(fmt[12:14], "little")
    bits = int.from_bytes(fmt[14:16], "little")
    if tag == _EXTENSIBLE:
        if len(fmt) < 40:
            raise ValueError("WAV extensible fmt chunk is too short")
        if fmt[24:40] != _PCM_GUID:
            raise ValueError(
                "WAV extensible sub-format is not PCM: only 16-bit PCM is supported"
            )
        tag = _PCM
    if tag != _PCM:
        name = _ENCODINGS.get(tag, f"format {tag}")
        raise ValueError(
            f"WAV encoding {name} is not supported: only 16-bit PCM (mono or stereo)"
        )
    if bits != 16:
        raise ValueError(f"WAV is {bits}-bit PCM: only 16-bit PCM is supported")
    if channels not in (1, 2):
        raise ValueError(
            f"WAV has {channels} channels: only mono and stereo are supported"
        )
    if rate <= 0:
        raise ValueError(f"WAV sample rate {rate} is not positive")
    if block != 2 * channels:
        raise ValueError(
            f"WAV block align {block} does not fit {channels} channel(s) of 16 bits"
        )
    frames = len(pcm) // block
    samples = np.frombuffer(pcm[: frames * block], dtype="<i2").reshape(
        frames, channels
    )
    return samples.astype(np.float32) / 32768.0, rate


#: Fraction of the lower Nyquist frequency the resampler passes; the rest is its
#: transition band.
_ROLLOFF = 0.95
#: Zero crossings of the windowed sinc on each side, and the Kaiser window's beta.
_ZEROS = 16
_BETA = 8.6
_CHUNK = 4096


def resample(samples: np.ndarray, rate: int, target: int = TARGET_RATE) -> np.ndarray:
    """Mono float samples at ``rate`` as float32 samples at ``target``.

    Band-limited interpolation through a Kaiser-windowed sinc: going down, it first
    removes what the new rate cannot hold (above its Nyquist frequency), so that
    44.1 or 48 kHz recordings do not fold their high frequencies into the speech band.
    The kernel depends only on an output sample's phase between two input samples, so
    it is computed once per phase (as many as ``target / gcd(rate, target)``).
    """
    x = np.asarray(samples, dtype=np.float64)
    if rate == target or len(x) == 0:
        return x.astype(np.float32)
    g = math.gcd(rate, target)
    up, down = target // g, rate // g
    scale = min(1.0, target / rate) * _ROLLOFF
    half = math.ceil(_ZEROS / scale)
    offsets = np.arange(-half + 1, half + 1)
    # The kernel for each phase p: output sample at input position base + p / up.
    d = (np.arange(up)[:, None] / up) - offsets[None, :]
    u = d * scale / _ZEROS
    window = np.where(
        np.abs(u) < 1,
        np.i0(_BETA * np.sqrt(np.clip(1 - u * u, 0, None))) / np.i0(_BETA),
        0.0,
    )
    kernels = scale * np.sinc(scale * d) * window
    n_out = round(len(x) * target / rate)
    padded = np.concatenate([np.zeros(half), x, np.zeros(half + 1)])
    out = np.empty(n_out, dtype=np.float32)
    for start in range(0, n_out, _CHUNK):
        position = np.arange(start, min(start + _CHUNK, n_out)) * down
        base, phase = position // up, position % up
        taps = padded[base[:, None] + offsets[None, :] + half]
        out[start : start + len(base)] = (taps * kernels[phase]).sum(axis=1)
    return out


def loudest_dbfs(samples: np.ndarray, rate: int) -> float:
    """The level of the loudest ``FRAME_S`` frame of mono samples, dB relative to full scale (-inf: none)."""
    n = max(1, int(rate * FRAME_S))
    x = np.asarray(samples, dtype=np.float64)
    if len(x) == 0:
        return -math.inf
    frames = -(-len(x) // n)
    padded = np.zeros(frames * n)
    padded[: len(x)] = x
    power = (padded.reshape(frames, n) ** 2).mean(axis=1).max()
    return 10 * math.log10(power) if power > 0 else -math.inf


class Backend(Protocol):
    """What the facade needs of a speech model (faster-whisper's, or a test's stand-in)."""

    model_id: str

    def transcribe(
        self, audio: np.ndarray, language: str | None
    ) -> tuple[list[dict[str, Any]], str | None]:
        """16 kHz mono float32 audio as segments ``{start_s, end_s, text}`` and the language."""
        ...


class FasterWhisperBackend:
    """faster-whisper's WhisperModel, loaded once: int8 on the CPU, float16 on a CUDA GPU."""

    def __init__(self, model: str, device: str) -> None:
        try:
            import ctranslate2
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper is missing; install the asr extra into its own "
                'environment (services/setup.sh asr, or pip install -e "services[asr]") '
                "and name its python as python.asr"
            ) from exc
        if device == "auto":
            device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"
        logger.info("loading faster-whisper %s (%s on %s)", model, compute_type, device)
        self._model = WhisperModel(model, device=device, compute_type=compute_type)
        self.model_id = f"{model} {compute_type} on {device}"

    def transcribe(
        self, audio: np.ndarray, language: str | None
    ) -> tuple[list[dict[str, Any]], str | None]:
        segments, info = self._model.transcribe(
            audio, language=language, vad_filter=True
        )
        # The segments come from a generator: decoding runs while it is read.
        out = [
            {
                "start_s": round(float(s.start), 3),
                "end_s": round(float(s.end), 3),
                "text": s.text.strip(),
            }
            for s in segments
        ]
        return out, info.language


class AsrFacade(RpcFacade):
    """RPC server wrapping one speech-recognition backend."""

    SERVICE_NAME = "asr"

    def __init__(
        self, backend: Backend, *, silence_dbfs: float = DEFAULT_SILENCE_DBFS
    ) -> None:
        super().__init__()
        self._backend = backend
        self._silence_dbfs = float(silence_dbfs)
        self._rpc["asr.transcribe"] = self.transcribe
        self._readonly_methods.add("asr.transcribe")

    def transcribe(
        self,
        wav_base64: str | None = None,
        path: str | None = None,
        language: str | None = None,
    ) -> dict[str, Any]:
        """The text of one WAV clip, given as exactly one of ``wav_base64`` and ``path``.

        ``language``: a language code such as ``en`` (the model detects it when null).
        Returns ``text``, ``segments`` (``start_s``, ``end_s``, ``text``), ``language``,
        ``duration_s`` (the clip's length), ``gated`` and ``model``. A silent clip is
        gated: the model does not run, so the reply names none (``gated`` true,
        ``model`` null, empty text). A clip the model ran on and found no words in has
        empty text too, with ``gated`` false and its ``model``.
        """
        if (wav_base64 is None) == (path is None):
            raise ValueError("asr.transcribe takes exactly one of wav_base64 and path")
        if language is not None and (
            not isinstance(language, str) or not language.strip()
        ):
            raise ValueError("language must be a language code such as 'en', or null")
        if wav_base64 is not None:
            if not isinstance(wav_base64, str):
                raise ValueError("wav_base64 must be a base64 string")
            try:
                data = base64.b64decode(wav_base64, validate=True)
            except binascii.Error as exc:
                raise ValueError(f"wav_base64 is not base64: {exc}") from exc
        elif not isinstance(path, str):
            raise ValueError("path must be a string")
        else:
            data = Path(path).expanduser().read_bytes()
        samples, rate = decode_wav(data)
        mono = samples.mean(axis=1)
        out: dict[str, Any] = {
            "text": "",
            "segments": [],
            "language": language,
            "duration_s": round(len(mono) / rate, 3),
            # A reply names a model only when that model ran on the clip.
            "gated": True,
            "model": None,
        }
        if loudest_dbfs(mono, rate) < self._silence_dbfs:
            return out
        segments, detected = self._backend.transcribe(resample(mono, rate), language)
        out["gated"] = False
        out["model"] = self._backend.model_id
        out["segments"] = segments
        out["text"] = " ".join(s["text"] for s in segments if s["text"]).strip()
        out["language"] = detected
        return out


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="pi-embodied speech recognition server"
    )
    parser.add_argument("--transport", choices=["http"], default="http")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18900)
    parser.add_argument("--model", choices=MODELS, default=DEFAULT_MODEL)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="cuda when CTranslate2 sees a CUDA GPU (auto), else the CPU",
    )
    parser.add_argument(
        "--cuda-device",
        type=int,
        default=None,
        help="GPU device exposed through CUDA_VISIBLE_DEVICES.",
    )
    parser.add_argument(
        "--silence-dbfs",
        type=float,
        default=DEFAULT_SILENCE_DBFS,
        help="a clip whose loudest 20 ms frame is below this level is silence (-120 to 0)",
    )
    parser.add_argument(
        "--parent-watch",
        action="store_true",
        help="watch parent process via stdin pipe and exit when it dies",
    )
    return parser


def main() -> None:
    """Load the speech model and serve until terminated."""
    args = _build_argparser().parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    if not -120 <= args.silence_dbfs <= 0:
        raise SystemExit("--silence-dbfs must be between -120 and 0")
    if args.cuda_device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.cuda_device)
    facade = AsrFacade(
        FasterWhisperBackend(args.model, args.device), silence_dbfs=args.silence_dbfs
    )
    facade.serve(
        transport=args.transport,
        host=args.host,
        port=args.port,
        parent_watch=args.parent_watch,
    )


if __name__ == "__main__":
    main()
