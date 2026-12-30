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
"""sam3.segment's box, labelled points and corrected text against a stand-in model (no weights): what
reaches ``predict_inst``, which mask comes back, and what a call refuses; and ``sam3.info``."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
from test_sam3_all import H, W, _facade, _mask, _png_base64

from pi_embodied_services.utils.detections import decode_mask_png

TEXT_BOX = [2.0, 8.0, 12.0, 16.0]


class Head:
    """The interactive head: keeps what it is asked, answers one or three masks."""

    inst_interactive_predictor = object()

    def __init__(self) -> None:
        self.asked: list[dict] = []

    def predict_inst(self, state, **kwargs):
        self.asked.append(kwargs)
        n = 3 if kwargs["multimask_output"] else 1
        masks = np.stack([_mask(i, i + 2) for i in range(n)])
        low = np.full((n, 4, 4), len(self.asked), dtype=np.float32)
        return masks, np.array([0.3, 0.9, 0.6], np.float32)[:n], low


@pytest.fixture
def facade():
    f = _facade()
    f._model = Head()
    f._processor.set_text_prompt = lambda *, prompt, state: {
        "masks": _mask(8, 16)[None, None],
        "scores": np.array([0.8], np.float32),
        "boxes": np.array([TEXT_BOX], np.float32),
    }
    return f


def ask(f, **kwargs):
    return f._dispatch("sam3.segment", (), {"image_base64": _png_base64(), **kwargs})


def test_a_box_goes_to_the_model_as_xyxy_and_gives_one_mask(facade) -> None:
    out = ask(facade, box=[2, 3, 10, 9.5])
    (sent,) = facade._model.asked
    assert set(sent) == {"box", "multimask_output"}
    assert sent["box"].tolist() == [2, 3, 10, 9.5] and sent["multimask_output"] is False
    assert out["found"] and out["score"] == pytest.approx(0.3)
    assert np.array_equal(decode_mask_png(out["mask_png_base64"]), _mask(0, 2) > 0)


def test_points_are_row_col_here_and_x_y_there_with_their_labels(facade) -> None:
    ask(facade, points=[[1, 5], [12, 7]], labels=[1, 0], box=[0, 0, 5, 5])
    ask(facade, points=[[1, 5]])
    both, alone = facade._model.asked
    assert both["point_coords"].tolist() == [[5, 1], [7, 12]]
    assert both["point_labels"].tolist() == [1, 0]
    assert both["box"].tolist() == [0, 0, 5, 5]
    assert alone["point_labels"].tolist() == [1] and "box" not in alone


def test_all_gives_the_three_masks_best_first(facade) -> None:
    out = ask(facade, points=[[1, 5]], all=True)
    assert facade._model.asked[0]["multimask_output"] is True
    assert [d["score"] for d in out["detections"]] == [
        pytest.approx(s) for s in (0.9, 0.6, 0.3)
    ]


def test_points_correct_the_text_mask_through_the_heads_own_mask_of_its_box(
    facade,
) -> None:
    out = ask(facade, text_prompt="bowl", points=[[9, 3]], labels=[0])
    first, second = facade._model.asked
    assert first["box"].tolist() == TEXT_BOX and "point_coords" not in first
    assert "mask_input" not in first and first["multimask_output"] is False
    assert second["point_coords"].tolist() == [[3, 9]]
    assert second["point_labels"].tolist() == [0]
    assert second["mask_input"].shape == (1, 4, 4) and second["mask_input"].max() == 1
    assert "box" not in second
    assert out["found"] is True


def test_a_text_that_finds_nothing_has_nothing_to_correct(facade) -> None:
    out = ask(facade, text_prompt="bowl", points=[[9, 3]], min_score=0.85)
    assert out == {
        "found": False,
        "score": pytest.approx(0.8),
        "reason": "top score 0.800 is below min_score 0.850",
    }
    every = ask(facade, text_prompt="bowl", points=[[9, 3]], min_score=0.85, all=True)
    assert every["count"] == 0 and every["detections"] == [] and every["reason"]
    assert facade._model.asked == []


def test_min_score_holds_for_a_box_too(facade) -> None:
    assert ask(facade, box=[2, 3, 10, 9], min_score=0.31)["found"] is False


@pytest.mark.parametrize(
    ("kwargs", "why"),
    [
        ({}, "exactly one of text_prompt or point"),
        ({"text_prompt": "a", "point": [1, 1]}, "exactly one of text_prompt or point"),
        ({"point": [1, 1], "box": [0, 0, 5, 5]}, "point goes alone"),
        ({"point": [1, 1], "points": [[1, 1]]}, "point goes alone"),
        ({"text_prompt": "a", "box": [0, 0, 5, 5]}, "not both"),
        ({"labels": [1], "box": [0, 0, 5, 5]}, "labels go with points"),
        ({"points": []}, "1 to 32"),
        ({"points": [[1, 1]] * 33}, "1 to 32"),
        ({"points": [[1, 1.5]]}, "whole pixels"),
        ({"points": [1, 1]}, "whole pixels"),
        ({"points": [[True, 1]]}, "whole pixels"),
        ({"points": [[1, 1]], "labels": [1, 0]}, "one 0 or 1"),
        ({"points": [[1, 1]], "labels": [2]}, "one 0 or 1"),
        ({"points": [[H, 0]]}, "outside image shape"),
        ({"points": [[0, W]]}, "outside image shape"),
        ({"points": [[-1, 0]]}, "outside image shape"),
        ({"box": [0, 0, 5]}, "x0, y0, x1, y1"),
        ({"box": [5, 0, 5, 5]}, "x0 < x1"),
        ({"box": [0, 5, 5, 0]}, "y0 < y1"),
        ({"box": [0, 0, 5, float("nan")]}, "x0, y0, x1, y1"),
        ({"box": [W, 0, W + 5, 5]}, "outside the image"),
        ({"box": [0, H, 5, H + 5]}, "outside the image"),
    ],
)
def test_prompts_that_are_refused(facade, kwargs, why) -> None:
    with pytest.raises(ValueError, match=why):
        ask(facade, **kwargs)
    assert facade._model.asked == []


def test_info_names_the_checkpoint_by_its_bytes_and_reads_it_once(tmp_path) -> None:
    f = _facade()
    f._checkpoint = tmp_path / "sam3.pt"
    f._checkpoint.write_bytes(b"weights")
    f._model_id = None
    name = "sam3.pt@" + hashlib.sha256(b"weights").hexdigest()[:16]
    assert f._dispatch("sam3.info", (), {})["model"] == name
    f._checkpoint.unlink()
    assert f._dispatch("sam3.info", (), {})["model"] == name
