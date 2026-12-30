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
"""The detector server (components/detector_server.py) over stand-in models: box conventions, whose box it
is, thresholds, duplicates, empty results and what a call refuses. The real models run only where
``PI_EMBODIED_DETECT_REAL`` names the folder that holds ``grounding-dino-tiny`` and
``owlv2-base-patch16-ensemble``."""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PIL.Image")
from PIL import Image

from pi_embodied_services.components.detector_server import (
    BACKENDS,
    MAX_PHRASES,
    PROVIDERS,
    DetectorFacade,
    Raw,
    _build_argparser,
    caption_spans,
    clean_phrases,
    cxcywh_to_xyxy,
    decode,
    ground,
    iou,
    owl_query,
)


def png(width: int = 200, height: int = 100) -> str:
    b = io.BytesIO()
    Image.fromarray(np.zeros((height, width, 3), np.uint8)).save(b, format="PNG")
    return base64.b64encode(b.getvalue()).decode()


class Stand:
    """A model that answers the same whatever the picture."""

    model_id = "stand@0"

    def __init__(self, raw: Raw, provider: str = "owlv2") -> None:
        self.raw, self.provider = raw, provider
        self.seen: list[tuple] = []

    def forward(self, image, phrases, text_threshold):
        self.seen.append((image.size, phrases, text_threshold))
        return self.raw


def raw(scores, boxes, extent=(200, 100), words=()):
    return Raw(
        np.array(scores, dtype=np.float32),
        np.array(boxes, dtype=np.float32).reshape(-1, 4),
        extent,
        list(words),
    )


def test_a_centre_box_becomes_corners_in_pixels_of_each_side():
    got = cxcywh_to_xyxy(np.array([[0.5, 0.25, 0.2, 0.1]]), (200, 100))
    assert got.tolist() == [pytest.approx([80, 20, 120, 30])]


def test_iou():
    a = np.array([0, 0, 10, 10])
    assert iou(a, a) == 1
    assert iou(a, np.array([5, 0, 15, 10])) == pytest.approx(1 / 3)
    assert iou(a, np.array([10, 0, 20, 10])) == 0
    assert iou(a, np.array([20, 20, 30, 30])) == 0


def test_the_boxes_of_a_padded_square_are_fractions_of_the_longer_side():
    # OWLv2 pads a 200 x 100 picture to 200 x 200: y = 0.25 of the square is row 50.
    m = Stand(raw([[0.9]], [[0.5, 0.25, 0.1, 0.1]], extent=(200, 200)))
    r = DetectorFacade(m).boxes(png(), ["mug"])
    assert r["detections"][0]["box"] == [90, 40, 110, 60]
    assert r["image_size"] == [200, 100]
    assert m.seen == [((200, 100), ["mug"], None)]


def test_each_box_goes_to_its_best_phrase_best_first_and_no_phrase_sees_anothers():
    m = Stand(
        raw(
            [[0.2, 0.6], [0.8, 0.1], [0.05, 0.02]],
            [[0.2, 0.5, 0.1, 0.2], [0.8, 0.5, 0.1, 0.2], [0.5, 0.5, 0.1, 0.2]],
        )
    )
    r = DetectorFacade(m).boxes(png(), ["Red  Mug.", "plate"])
    assert [(d["phrase"], d["phrase_index"], d["score"]) for d in r["detections"]] == [
        ("red mug", 0, 0.8),
        ("plate", 1, 0.6),
    ]
    assert r["model"] == "stand@0" and r["provider"] == "owlv2"
    assert "reason" not in r and "text" not in r["detections"][0]


def test_the_threshold_is_the_providers_the_servers_or_the_calls():
    m = Stand(raw([[0.1], [0.09]], [[0.2, 0.5, 0.1, 0.2], [0.8, 0.5, 0.1, 0.2]]))
    n = lambda f, **k: len(f.boxes(png(), ["mug"], **k)["detections"])  # noqa: E731
    own = DetectorFacade(m)
    # The value the server is given is float32's 0.1, a little over 0.1: at the threshold is in.
    assert n(own) == 1
    assert n(own, box_threshold=0.05) == 2
    assert n(own, box_threshold=0) == 2
    assert n(DetectorFacade(m, box_threshold=0.05)) == 2
    assert own.info() == {
        "provider": "owlv2",
        "model": "stand@0",
        "box_threshold": 0.1,
        "text_threshold": None,
        "nms_iou": 0.5,
    }
    empty = own.boxes(png(), ["mug"], box_threshold=0.5)
    assert empty["detections"] == []
    assert empty["reason"] == "no box at or above the score 0.500 (best 0.100)"


def test_no_query_at_all_is_an_empty_result():
    r = DetectorFacade(Stand(raw(np.zeros((0, 1)), []))).boxes(png(), ["mug"])
    assert r["detections"] == [] and "best 0.000" in r["reason"]


def test_duplicates_are_dropped_within_a_phrase_only():
    same = [0.5, 0.5, 0.2, 0.4]
    near = [0.51, 0.5, 0.2, 0.4]
    far = [0.1, 0.5, 0.1, 0.4]
    boxes = raw([[0.9, 0], [0.8, 0], [0, 0.7], [0.6, 0]], [same, near, same, far])
    ask = lambda **k: [  # noqa: E731
        (d["phrase"], round(d["score"], 1))
        for d in DetectorFacade(Stand(boxes), **k.pop("f", {})).boxes(
            png(), ["mug", "cup"], **k
        )["detections"]
    ]
    assert ask() == [("mug", 0.9), ("cup", 0.7), ("mug", 0.6)]
    assert ask(f={"nms_iou": 1.0}) == [
        ("mug", 0.9),
        ("mug", 0.8),
        ("cup", 0.7),
        ("mug", 0.6),
    ]
    assert ask(all=False) == [("mug", 0.9), ("cup", 0.7)]


def test_boxes_are_clipped_and_one_with_no_pixel_in_the_picture_is_dropped():
    r = decode(
        raw(
            [[0.9], [0.8], [0.7], [0.6]],
            [
                [0.0, 0.5, 0.2, 2.0],
                [1.5, 0.5, 0.2, 0.2],
                [0.5, 0.5, 0.001, 0.5],
                [np.nan, 0.5, 0.1, 0.1],
            ],
        ),
        ["mug"],
        (200, 100),
        box_threshold=0.1,
        nms_iou=0.5,
        best_of_each=False,
    )
    assert [d["box"] for d in r] == [[0, 0, 20, 100]]


def test_a_score_that_is_not_a_number_is_no_box():
    r = DetectorFacade(Stand(raw([[np.nan]], [[0.5, 0.5, 0.2, 0.2]]))).boxes(
        png(), ["mug"]
    )
    assert r["detections"] == []


# -- Grounding DINO's caption ---------------------------------------------------------------


def test_the_caption_ends_every_phrase_and_the_spans_are_its_characters():
    caption, spans = caption_spans(["red mug", "plate"])
    assert caption == "red mug. plate."
    assert [caption[a:b] for a, b in spans] == ["red mug", "plate"]


#: [CLS] red mug . pla ##te . [SEP], as a fast tokenizer gives their characters
OFFSETS = [(0, 0), (0, 3), (4, 7), (7, 8), (9, 12), (12, 14), (14, 15), (0, 0)]


def test_a_phrase_scores_its_highest_token_and_names_the_words_over_the_text_threshold():
    caption, spans = caption_spans(["red mug", "plate"])
    probs = np.array(
        [
            # The full stops and the special tokens belong to nobody, however high.
            [0.99, 0.2, 0.7, 0.98, 0.1, 0.1, 0.97, 0.99],
            [0.0, 0.0, 0.31, 0.0, 0.5, 0.6, 0.0, 0.0],
            [0.0, 0.4, 0.4, 0.0, 0.0, 0.2, 0.0, 0.0],
        ]
    )
    scores, words = ground(probs, OFFSETS, spans, caption, 0.3)
    assert scores.tolist() == [[0.7, 0.1], [0.31, 0.6], [0.4, 0.2]]
    assert words == [
        {0: "mug", 1: ""},
        {0: "mug", 1: "plate"},
        {0: "red mug", 1: ""},
    ]


def test_a_phrase_the_encoder_did_not_read_is_an_error():
    caption, spans = caption_spans(["red mug", "plate"])
    with pytest.raises(ValueError, match="fewer phrases"):
        ground(np.zeros((1, 4)), OFFSETS[:4], spans, caption, 0.3)


def test_the_matched_words_and_the_text_threshold_reach_the_reply():
    m = Stand(
        raw([[0.9]], [[0.5, 0.5, 0.2, 0.2]], words=[{0: "mug"}]), "grounding-dino"
    )
    f = DetectorFacade(m)
    assert f.boxes(png(), ["red mug"])["detections"][0]["text"] == "mug"
    f.boxes(png(), ["red mug"], text_threshold=0.1)
    assert [s[2] for s in m.seen] == [0.3, 0.1]
    assert f.info()["box_threshold"] == 0.4
    owl = DetectorFacade(Stand(m.raw))
    with pytest.raises(ValueError, match="no text threshold"):
        owl.boxes(png(), ["mug"], text_threshold=0.1)
    with pytest.raises(ValueError, match="no text threshold"):
        DetectorFacade(Stand(m.raw), text_threshold=0.1)


def test_owl_prompts():
    assert owl_query("the red mug") == "a photo of a red mug"
    assert owl_query("mug") == "a photo of a mug"
    assert owl_query("theatre") == "a photo of a theatre"
    assert owl_query("a photo of two mugs") == "a photo of two mugs"


@pytest.mark.parametrize(
    ("phrases", "why"),
    [
        ([], "1 to 32"),
        ("mug", "1 to 32"),
        (["m"] * (MAX_PHRASES + 1), "1 to 32"),
        ([1], "each phrase is a string"),
        ([" . "], "1 to 120"),
        (["x" * 121], "1 to 120"),
        (["Mug", "mug."], "not all different"),
    ],
)
def test_phrases_that_are_refused(phrases, why):
    with pytest.raises(ValueError, match=why):
        clean_phrases(phrases)


@pytest.mark.parametrize(
    ("args", "why"),
    [
        ({"box_threshold": 1.5}, "between 0 and 1"),
        ({"box_threshold": True}, "must be a number"),
        ({"box_threshold": float("nan")}, "between 0 and 1"),
        ({"image_base64": "AAAA"}, "invalid image"),
        ({"image_base64": ""}, "non-empty"),
    ],
)
def test_calls_that_are_refused_before_the_model_runs(args, why):
    m = Stand(raw([[0.9]], [[0.5, 0.5, 0.2, 0.2]]))
    with pytest.raises(ValueError, match=why):
        DetectorFacade(m).boxes(**{"image_base64": png(), "phrases": ["mug"], **args})
    assert m.seen == []


def test_the_server_registers_two_reading_methods_and_its_providers_agree():
    f = DetectorFacade(Stand(raw([[0.9]], [[0.5, 0.5, 0.2, 0.2]])))
    assert {"detect.info", "detect.boxes"} <= f._readonly_methods
    assert set(PROVIDERS) == set(BACKENDS)
    a = _build_argparser().parse_args([])
    assert (a.port, a.provider, a.model) == (18920, "grounding-dino", "")


REAL = os.environ.get("PI_EMBODIED_DETECT_REAL", "")


@pytest.mark.skipif(not REAL, reason="PI_EMBODIED_DETECT_REAL names no folder")
@pytest.mark.parametrize("provider", sorted(PROVIDERS))
def test_the_real_models_box_a_red_disc_on_white_in_a_wide_picture(provider):
    folder = Path(REAL) / PROVIDERS[provider]["model"].split("/")[1]
    yy, xx = np.mgrid[0:240, 0:480]
    image = np.full((240, 480, 3), 255, np.uint8)
    image[(yy - 150) ** 2 + (xx - 360) ** 2 < 50**2] = (210, 20, 20)
    b = io.BytesIO()
    Image.fromarray(image).save(b, format="PNG")
    f = DetectorFacade(BACKENDS[provider](str(folder), "cpu", 2))
    r = f.boxes(
        base64.b64encode(b.getvalue()).decode(), ["red circle", "blue car"], all=False
    )
    best = r["detections"][0]
    assert best["phrase"] == "red circle"
    assert best["box"] == pytest.approx([310, 100, 410, 200], abs=12)
    other = next(p for p in PROVIDERS if p != provider)
    with pytest.raises(RuntimeError, match=f"not {other}"):
        BACKENDS[other](str(folder), "cpu")
