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

"""The embedding server (components/embed_server.py) over a stand-in encoder: E5's prefixes, the mean over
a text's own tokens, unit vectors, the model's id and what a call refuses. The real model runs only where
``PI_EMBODIED_EMBED_REAL`` names its folder: the similarities of E5's model card, and a passage that shares
no word with the query."""

from __future__ import annotations

import os

import numpy as np
import pytest

from pi_embodied_services.components.embed_server import (
    BATCH,
    MAX_TEXTS,
    E5Backend,
    EmbedFacade,
    average_pool,
    normalize,
    weights_id,
)


class Letters:
    """Hidden states that count letters: token i of a text is a one-hot of its i-th character."""

    model_id = "letters@0"
    dim = 128

    def __init__(self) -> None:
        self.seen: list[list[str]] = []

    def hidden_states(self, texts):
        self.seen.append(texts)
        n = max(len(t) for t in texts)
        hidden = np.full((len(texts), n, self.dim), 7.0)
        mask = np.zeros((len(texts), n), dtype=np.int64)
        for i, t in enumerate(texts):
            for j, c in enumerate(t):
                hidden[i, j] = np.eye(self.dim)[ord(c) % self.dim]
                mask[i, j] = 1
        return hidden, mask, sum("long" in t for t in texts)


def test_the_mean_leaves_padding_out_and_the_vector_has_length_one():
    hidden = np.array([[[3.0, 0.0], [0.0, 4.0], [99.0, 99.0]]])
    mean = average_pool(hidden, np.array([[1, 1, 0]]))
    assert mean.tolist() == [[1.5, 2.0]]
    assert normalize(mean).tolist() == [pytest.approx([0.6, 0.8])]
    assert normalize(mean).dtype == np.float32
    for bad in ([[0.0, 0.0]], [[np.nan, 1.0]]):
        with pytest.raises(ValueError, match="zero or not finite"):
            normalize(np.array(bad))


def test_a_query_and_a_passage_get_their_prefix_and_a_batch_does_not_change_a_vector():
    model = Letters()
    facade = EmbedFacade(model)
    texts = [f"text {i} " + "x" * i for i in range(BATCH + 3)] + ["a long one"]
    r = facade.encode(texts, "passage")
    assert [len(b) for b in model.seen] == [BATCH, 4]
    assert model.seen[0][0] == "passage: text 0 "
    assert r["model"] == "letters@0" and r["cut"] == 1
    assert r["vectors"].shape == (BATCH + 4, 128)
    assert np.allclose(np.linalg.norm(r["vectors"], axis=1), 1)
    alone = facade.encode([texts[3]], "passage")["vectors"][0]
    assert np.allclose(alone, r["vectors"][3])
    facade.encode(["mug"], "query")
    assert model.seen[-1] == ["query: mug"]
    assert facade.info() == {"model": "letters@0", "dim": 128, "max_tokens": 512}


@pytest.mark.parametrize(
    "texts, kind",
    [
        (["a"], "document"),
        ([], "query"),
        (["a"] * (MAX_TEXTS + 1), "query"),
        ("a", "query"),
        (["a", "  "], "query"),
        (["a", 3], "query"),
    ],
)
def test_a_call_it_cannot_answer_is_refused(texts, kind):
    model = Letters()
    with pytest.raises(ValueError):
        EmbedFacade(model).encode(texts, kind)
    assert not model.seen


def test_the_weights_id_follows_the_bytes_and_the_names(tmp_path):
    with pytest.raises(RuntimeError, match="no .safetensors"):
        weights_id(tmp_path)
    (tmp_path / "model.safetensors").write_bytes(b"one")
    (tmp_path / "config.json").write_text("{}")
    first = weights_id(tmp_path)
    (tmp_path / "config.json").write_text('{"x": 1}')
    assert weights_id(tmp_path) == first and len(first) == 16
    (tmp_path / "model.safetensors").write_bytes(b"two")
    assert weights_id(tmp_path) != first


#: The example of E5's model card (intfloat/e5-base-v2, MIT).
CARD_QUERIES = ["how much protein should a female eat", "summit define"]
CARD_PASSAGES = [
    "As a general guideline, the CDC's average requirement of protein for women ages 19 to 70 is 46 grams "
    "per day. But, as you can see from this chart, you'll need to increase that if you're expecting or "
    "training for a marathon. Check out the chart below to see how much protein you should be eating each day.",
    "Definition of summit for English Language Learners. : 1  the highest point of a mountain : the top of a "
    "mountain. : 2  the highest level. : 3  a meeting or series of meetings between the leaders of two or "
    "more governments.",
]


def card_scores(folder: str) -> np.ndarray:
    """What the card's own steps give: the card prints no numbers, so they are computed beside ours."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    texts = [f"query: {t}" for t in CARD_QUERIES]
    texts += [f"passage: {t}" for t in CARD_PASSAGES]
    tokenizer = AutoTokenizer.from_pretrained(folder)
    model = AutoModel.from_pretrained(folder)
    batch = tokenizer(
        texts, max_length=512, padding=True, truncation=True, return_tensors="pt"
    )
    with torch.no_grad():
        hidden = model(**batch).last_hidden_state
    kept = hidden.masked_fill(~batch["attention_mask"][..., None].bool(), 0.0)
    mean = kept.sum(dim=1) / batch["attention_mask"].sum(dim=1)[..., None]
    unit = F.normalize(mean, p=2, dim=1)
    return (unit[:2] @ unit[2:].T).numpy()


@pytest.mark.skipif(
    not os.environ.get("PI_EMBODIED_EMBED_REAL"), reason="needs an E5 model folder"
)
def test_the_real_model_gives_what_the_model_card_s_steps_give():
    folder = os.environ["PI_EMBODIED_EMBED_REAL"]
    facade = EmbedFacade(E5Backend(folder, "cpu", 1))
    q = facade.encode(CARD_QUERIES, "query")["vectors"]
    p = facade.encode(CARD_PASSAGES, "passage")["vectors"]
    ours = q @ p.T
    print("similarities", ours.tolist())
    assert ours == pytest.approx(card_scores(folder), abs=1e-4)
    # Each query's own passage is the nearer one.
    assert ours[0, 0] > ours[0, 1] and ours[1, 1] > ours[1, 0]
    long = facade.encode(["mug " * 600, "mug"], "passage")
    assert long["cut"] == 1


@pytest.mark.skipif(
    not os.environ.get("PI_EMBODIED_EMBED_REAL"), reason="needs an E5 model folder"
)
def test_the_real_model_finds_a_passage_that_shares_no_word_with_the_query():
    facade = EmbedFacade(E5Backend(os.environ["PI_EMBODIED_EMBED_REAL"], "cpu", 1))
    stored = [
        "open the top drawer of the cabinet",
        "put the coffee cup onto the dish",
        "turn on the stove burner",
        "close the microwave door",
    ]
    q = facade.encode(["place mug upon plate"], "query")["vectors"][0]
    scores = facade.encode(stored, "passage")["vectors"] @ q
    print("paraphrase", scores.tolist())
    assert int(np.argmax(scores)) == 1
