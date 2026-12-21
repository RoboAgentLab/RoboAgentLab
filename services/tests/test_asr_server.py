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

"""The speech-recognition server (components/asr_server.py) without a model: WAV decoding,
resampling, the silence gate and the ``asr.transcribe`` contract over a stand-in backend.

Every clip is synthesized here (tones, silence, noise); no recorded voice is in the
repository. The real faster-whisper case runs only where the package is installed and
``PI_EMBODIED_ASR_REAL=1`` asks for it (it fetches tiny.en through huggingface_hub);
``PI_EMBODIED_ASR_CLIP`` (a WAV of someone speaking) with ``PI_EMBODIED_ASR_EXPECT``
(words it must contain) adds a check of the words.
"""

from __future__ import annotations

import base64
import io
import os
import threading
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from pi_embodied_services.components.asr_server import (
    MODELS,
    TARGET_RATE,
    AsrFacade,
    _build_argparser,
    decode_wav,
    loudest_dbfs,
    resample,
)


def _chunk(cid: bytes, body: bytes) -> bytes:
    pad = b"\0" if len(body) % 2 else b""
    return cid + len(body).to_bytes(4, "little") + body + pad


def _fmt(tag: int, channels: int, rate: int, bits: int, extra: bytes = b"") -> bytes:
    block = channels * bits // 8
    return (
        tag.to_bytes(2, "little")
        + channels.to_bytes(2, "little")
        + rate.to_bytes(4, "little")
        + (rate * block).to_bytes(4, "little")
        + block.to_bytes(2, "little")
        + bits.to_bytes(2, "little")
        + extra
    )


def _riff(*chunks: bytes) -> bytes:
    body = b"WAVE" + b"".join(chunks)
    return b"RIFF" + len(body).to_bytes(4, "little") + body


def wav(samples: np.ndarray, rate: int) -> bytes:
    """16-bit PCM WAV bytes of float samples [frames] or [frames, channels], as Python's wave module writes them."""
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    pcm = np.clip(np.round(x * 32767), -32768, 32767).astype("<i2")
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return out.getvalue()


def tone(freq: float, seconds: float, rate: int, amplitude: float = 0.1) -> np.ndarray:
    t = np.arange(round(seconds * rate)) / rate
    return amplitude * np.sin(2 * np.pi * freq * t)


def dominant_hz(x: np.ndarray, rate: int) -> float:
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return float(np.fft.rfftfreq(len(x), 1 / rate)[spectrum.argmax()])


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))


class FakeBackend:
    """A stand-in model: returns the text it was given, and keeps what it heard."""

    model_id = "fake tiny.en"

    def __init__(self, text: str = "pick up the red cup") -> None:
        self.text = text
        self.calls: list[tuple[np.ndarray, str | None]] = []

    def transcribe(self, audio, language):
        self.calls.append((audio, language))
        return [{"start_s": 0.1, "end_s": 0.9, "text": self.text}], language or "en"


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


# --- WAV decoding -------------------------------------------------------------------------


def test_decode_mono_and_stereo_16_bit_pcm():
    mono = np.array([0.0, 0.5, -0.5, 0.25])
    samples, rate = decode_wav(wav(mono, 22_050))
    assert rate == 22_050
    assert samples.shape == (4, 1) and samples.dtype == np.float32
    assert np.allclose(samples[:, 0], mono, atol=1e-4)

    left, right = np.array([0.1, 0.2, 0.3]), np.array([-0.4, -0.5, -0.6])
    samples, rate = decode_wav(wav(np.stack([left, right], axis=1), 48_000))
    assert rate == 48_000 and samples.shape == (3, 2)
    assert np.allclose(samples[:, 0], left, atol=1e-4)
    assert np.allclose(samples[:, 1], right, atol=1e-4)


def test_decode_skips_other_chunks_with_their_pad_byte_and_reads_extensible_pcm():
    pcm = np.array([1000, -1000, 2000], dtype="<i2").tobytes()
    odd = _chunk(b"LIST", b"INFOabc")  # 7 bytes: a pad byte follows
    plain = _riff(_chunk(b"fmt ", _fmt(1, 1, 8000, 16)), odd, _chunk(b"data", pcm))
    samples, rate = decode_wav(plain)
    assert rate == 8000
    assert np.allclose(samples[:, 0] * 32768, [1000, -1000, 2000])
    # WAVE_FORMAT_EXTENSIBLE with the PCM sub-format is 16-bit PCM too.
    guid = bytes.fromhex("0100000000001000800000aa00389b71")
    extra = (
        (22).to_bytes(2, "little")
        + (16).to_bytes(2, "little")
        + (4).to_bytes(4, "little")
        + guid
    )
    ext = _riff(_chunk(b"fmt ", _fmt(0xFFFE, 1, 8000, 16, extra)), _chunk(b"data", pcm))
    assert np.array_equal(decode_wav(ext)[0], samples)


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        (b"ID3\x04 not a wav at all", "not a WAV file"),
        (
            _riff(_chunk(b"fmt ", _fmt(3, 1, 16000, 32)), _chunk(b"data", b"\0" * 8)),
            "IEEE float is not supported",
        ),
        (
            _riff(_chunk(b"fmt ", _fmt(7, 1, 8000, 8)), _chunk(b"data", b"\0" * 8)),
            "mu-law is not supported",
        ),
        (
            _riff(_chunk(b"fmt ", _fmt(1, 1, 16000, 24)), _chunk(b"data", b"\0" * 9)),
            "24-bit PCM",
        ),
        (
            _riff(_chunk(b"fmt ", _fmt(1, 1, 16000, 8)), _chunk(b"data", b"\0" * 8)),
            "8-bit PCM",
        ),
        (
            _riff(_chunk(b"fmt ", _fmt(1, 3, 16000, 16)), _chunk(b"data", b"\0" * 12)),
            "3 channels",
        ),
        (_riff(_chunk(b"fmt ", _fmt(1, 1, 16000, 16))), "no data chunk"),
        (_riff(_chunk(b"data", b"\0" * 4)), "no fmt chunk"),
        (
            _riff(
                _chunk(
                    b"fmt ",
                    _fmt(
                        0xFFFE,
                        1,
                        16000,
                        16,
                        (22).to_bytes(2, "little")
                        + b"\0" * 6
                        + bytes.fromhex("0300000000001000800000aa00389b71"),
                    ),
                ),
                _chunk(b"data", b"\0" * 4),
            ),
            "sub-format is not PCM",
        ),
    ],
)
def test_decode_refuses_what_is_not_16_bit_pcm_mono_or_stereo(data, reason):
    with pytest.raises(ValueError, match=reason):
        decode_wav(data)


def test_decode_refuses_a_clip_that_was_still_being_written():
    whole = wav(tone(440, 0.5, 16_000), 16_000)
    with pytest.raises(ValueError, match="cut short"):
        decode_wav(whole[: len(whole) - 100])


# --- resampling and the silence gate ------------------------------------------------------


@pytest.mark.parametrize("rate", [8_000, 22_050, 44_100, 48_000])
def test_resample_keeps_a_tone_its_level_and_the_length(rate):
    x = tone(440, 1.0, rate)
    y = resample(x, rate)
    assert y.dtype == np.float32
    assert len(y) == TARGET_RATE
    assert abs(dominant_hz(y, TARGET_RATE) - 440) <= 1.0
    # The edges ramp in over the kernel's half width; the middle keeps the level.
    middle = y[1000:-1000]
    assert rms(middle) == pytest.approx(rms(x), rel=0.02)


def test_resample_removes_what_16_khz_cannot_hold():
    # 12 kHz is above 16 kHz's Nyquist frequency: without the low-pass it would fold to 4 kHz.
    x = tone(12_000, 1.0, 48_000)
    y = resample(x, 48_000)
    assert rms(y[1000:-1000]) < 1e-3 * rms(x)
    # 6 kHz is in the band the filter passes whole (it rolls off above 6.5 kHz) and stays.
    kept = resample(tone(6_000, 1.0, 48_000), 48_000)
    assert rms(kept[1000:-1000]) == pytest.approx(rms(x), rel=0.01)


def test_resample_at_the_target_rate_changes_nothing():
    x = tone(300, 0.1, TARGET_RATE)
    assert np.allclose(resample(x, TARGET_RATE), x, atol=1e-6)
    assert len(resample(np.zeros(0), 44_100)) == 0


def test_loudest_frame_finds_a_short_sound_in_a_long_silence():
    assert loudest_dbfs(np.zeros(16_000), 16_000) == -np.inf
    assert loudest_dbfs(np.ones(320), 16_000) == pytest.approx(0.0)
    quiet = np.zeros(10 * 16_000)
    quiet[80_000:80_320] = tone(1000, 0.02, 16_000, amplitude=0.1)
    # 20 ms of a -20 dB tone in 10 s: the clip's mean level is far lower, its loudest frame is not.
    assert loudest_dbfs(quiet, 16_000) == pytest.approx(-23.0, abs=0.2)


# --- asr.transcribe -----------------------------------------------------------------------


def test_transcribe_returns_the_backend_text_from_base64_and_feeds_it_16_khz_mono():
    backend = FakeBackend()
    facade = AsrFacade(backend)
    stereo = np.stack([tone(440, 1.5, 44_100), tone(440, 1.5, 44_100)], axis=1)
    r = facade.transcribe(wav_base64=b64(wav(stereo, 44_100)))
    assert r == {
        "text": "pick up the red cup",
        "segments": [{"start_s": 0.1, "end_s": 0.9, "text": "pick up the red cup"}],
        "language": "en",
        "duration_s": 1.5,
        "gated": False,
        "model": "fake tiny.en",
    }
    [(audio, language)] = backend.calls
    assert language is None
    assert audio.dtype == np.float32 and audio.ndim == 1 and len(audio) == 24_000
    assert abs(dominant_hz(audio, TARGET_RATE) - 440) <= 1.0
    # The language asked for goes to the model.
    facade.transcribe(wav_base64=b64(wav(stereo, 44_100)), language="en")
    assert backend.calls[-1][1] == "en"


def test_transcribe_reads_a_path_on_the_server(tmp_path: Path):
    clip = tmp_path / "clip.wav"
    clip.write_bytes(wav(tone(220, 0.5, 16_000), 16_000))
    backend = FakeBackend("stop")
    r = AsrFacade(backend).transcribe(path=str(clip))
    assert (r["text"], r["duration_s"], len(backend.calls)) == ("stop", 0.5, 1)
    with pytest.raises(FileNotFoundError):
        AsrFacade(backend).transcribe(path=str(tmp_path / "gone.wav"))


@pytest.mark.parametrize(
    "clip",
    [
        np.zeros(16_000),  # digital silence
        np.random.default_rng(0).normal(
            0.0, 10 ** (-70 / 20), 16_000
        ),  # room hiss at -70 dBFS
    ],
)
def test_silence_gives_empty_text_without_running_the_model(clip):
    backend = FakeBackend()
    r = AsrFacade(backend).transcribe(wav_base64=b64(wav(clip, 16_000)), language="en")
    # The gate fired: no model ran, so the reply names none.
    assert r == {
        "text": "",
        "segments": [],
        "language": "en",
        "duration_s": 1.0,
        "gated": True,
        "model": None,
    }
    assert backend.calls == []
    # A gate set lower lets the hiss through to the model.
    AsrFacade(backend, silence_dbfs=-90).transcribe(wav_base64=b64(wav(clip, 16_000)))
    assert len(backend.calls) == (0 if not clip.any() else 1)


def test_a_clip_the_model_finds_no_words_in_keeps_its_model_and_is_not_gated():
    class Wordless(FakeBackend):
        def transcribe(self, audio, language):
            self.calls.append((audio, language))
            return [], "en"

    backend = Wordless()
    r = AsrFacade(backend).transcribe(
        wav_base64=b64(wav(tone(440, 1.0, 16_000), 16_000))
    )
    assert r == {
        "text": "",
        "segments": [],
        "language": "en",
        "duration_s": 1.0,
        "gated": False,
        "model": "fake tiny.en",
    }
    assert len(backend.calls) == 1


def test_stereo_is_mixed_before_the_gate_a_tone_on_one_channel_is_heard():
    backend = FakeBackend("stop")
    # A silent left channel and a tone on the right: the first channel alone would be gated.
    stereo = np.stack([np.zeros(16_000), tone(440, 1.0, 16_000)], axis=1)
    r = AsrFacade(backend).transcribe(wav_base64=b64(wav(stereo, 16_000)))
    assert (r["text"], r["gated"], r["model"]) == ("stop", False, "fake tiny.en")
    [(audio, _)] = backend.calls
    assert rms(audio) > 0.02


def test_transcribe_refuses_bad_requests():
    facade = AsrFacade(FakeBackend())
    clip = b64(wav(tone(440, 0.2, 16_000), 16_000))
    with pytest.raises(ValueError, match="exactly one of wav_base64 and path"):
        facade.transcribe()
    with pytest.raises(ValueError, match="exactly one of wav_base64 and path"):
        facade.transcribe(wav_base64=clip, path="/tmp/x.wav")
    with pytest.raises(ValueError, match="not base64"):
        facade.transcribe(wav_base64="no base64 here!")
    with pytest.raises(ValueError, match="not a WAV file"):
        facade.transcribe(wav_base64=b64(b"OggS" + b"\0" * 40))
    with pytest.raises(ValueError, match="language must be"):
        facade.transcribe(wav_base64=clip, language="")


def test_the_rpc_contract_over_http():
    from pi_embodied_services.utils.rpc.http_rpc import HttpRpcClient
    from pi_embodied_services.utils.rpc.rpc_client import RpcError

    served = AsrFacade(FakeBackend("go to the table"))
    bound: dict = {}
    original = served._bind_and_announce

    def capture(*args, **kwargs):
        server = original(*args, **kwargs)
        bound["port"] = server.server_address[1]
        return server

    served._bind_and_announce = capture  # type: ignore[method-assign]
    serving = threading.Thread(
        target=served.serve,
        kwargs={"transport": "http", "host": "127.0.0.1", "port": 0},
        daemon=True,
    )
    serving.start()
    deadline = time.time() + 30
    while "port" not in bound:
        assert time.time() < deadline, "server did not bind"
        time.sleep(0.01)
    client = HttpRpcClient(f"http://127.0.0.1:{bound['port']}")
    try:
        assert client.call("healthz", timeout_s=10)["service"] == "asr"
        r = client.call(
            "asr.transcribe",
            kwargs={"wav_base64": b64(wav(tone(440, 1.0, 48_000), 48_000))},
            timeout_s=30,
        )
        assert (r["text"], r["language"], r["duration_s"], r["gated"], r["model"]) == (
            "go to the table",
            "en",
            1.0,
            False,
            "fake tiny.en",
        )
        with pytest.raises(RpcError, match="only 16-bit PCM"):
            client.call(
                "asr.transcribe",
                kwargs={
                    "wav_base64": b64(
                        _riff(
                            _chunk(b"fmt ", _fmt(1, 1, 16000, 24)),
                            _chunk(b"data", b"\0" * 3),
                        )
                    )
                },
                timeout_s=30,
            )
    finally:
        client.call("shutdown", timeout_s=10)
        serving.join(timeout=10)


def test_the_command_line_takes_the_three_english_sizes():
    args = _build_argparser().parse_args([])
    assert (args.model, args.device, args.port, args.silence_dbfs) == (
        "tiny.en",
        "auto",
        18900,
        -50.0,
    )
    assert MODELS == ("tiny.en", "base.en", "small.en")
    assert (
        _build_argparser().parse_args(["--model", "small.en", "--device", "cpu"]).model
        == "small.en"
    )
    with pytest.raises(SystemExit):
        _build_argparser().parse_args(["--model", "large-v3"])


# --- the real model (opt-in) --------------------------------------------------------------


@pytest.mark.skipif(
    os.environ.get("PI_EMBODIED_ASR_REAL") != "1",
    reason="set PI_EMBODIED_ASR_REAL=1 to load tiny.en",
)
@pytest.mark.timeout(600)
def test_faster_whisper_tiny_en_answers_the_contract():
    pytest.importorskip("faster_whisper")
    from pi_embodied_services.components.asr_server import FasterWhisperBackend

    backend = FasterWhisperBackend(
        "tiny.en", os.environ.get("PI_EMBODIED_ASR_DEVICE", "auto")
    )
    facade = AsrFacade(backend)
    r = facade.transcribe(
        wav_base64=b64(wav(tone(440, 1.0, 16_000), 16_000)), language="en"
    )
    assert r["model"].startswith("tiny.en ")
    assert (
        r["duration_s"] == 1.0 and r["language"] == "en" and isinstance(r["text"], str)
    )
    for s in r["segments"]:
        assert 0 <= s["start_s"] <= s["end_s"] and isinstance(s["text"], str)
    clip, expect = (
        os.environ.get("PI_EMBODIED_ASR_CLIP"),
        os.environ.get("PI_EMBODIED_ASR_EXPECT"),
    )
    if clip and expect:
        heard = facade.transcribe(path=clip)["text"].lower()
        for word in expect.lower().split():
            assert word in heard, f"{word!r} not in {heard!r}"
