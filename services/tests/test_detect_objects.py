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
"""The env servers' boxes for phrases (utils/perception.py, ``--detector``) over stand-in detector and SAM 3
clients: ids, masks cut from boxes, boxes alone, boxes a caller found, SAM 3's other prompts, and what the
server says of the models behind them."""

from __future__ import annotations

import argparse

import numpy as np
import pytest
from test_detections import FakeSam3, H, SimServer, W, _box, _mask_png

from pi_embodied_services.utils.perception import (
    MAX_BOXES,
    SIM_NAMES,
    Perception,
    add_perception_arguments,
    install_perception,
    render_view,
)

INFO = {
    "provider": "grounding-dino",
    "model": "tiny@0",
    "box_threshold": 0.4,
    "text_threshold": 0.3,
    "nms_iou": 0.5,
}


class Detector:
    """detect.info / detect.boxes with fixed boxes."""

    def __init__(self, boxes=None) -> None:
        self.info = dict(INFO)
        self.model = "tiny@0"
        self.calls: list[tuple[str, dict]] = []
        self.boxes = boxes or [
            {
                "box": [10, 4, 20, 12],
                "score": 0.9,
                "phrase": "mug",
                "phrase_index": 0,
                "text": "mug",
            },
            {"box": [2, 14, 8, 20], "score": 0.5, "phrase": "cup", "phrase_index": 1},
        ]

    def call(self, method, args=(), kwargs=None, *, timeout_s=None):
        self.calls.append((method, dict(kwargs or {})))
        if method == "detect.info":
            if self.info is None:
                raise ConnectionError("refused")
            return self.info
        assert method == "detect.boxes"
        out = {"detections": self.boxes, "model": self.model}
        return out if self.boxes else {**out, "reason": "no box at or above"}


class Sam3(FakeSam3):
    """Cuts the lower half of a box it is given; nothing out of one that starts at x = 2."""

    model = "sam3.pt@1"
    empty_at = 2

    def call(self, method, args=(), kwargs=None, *, timeout_s=None):
        if method == "sam3.info":
            if self.model is None:
                raise RuntimeError("unknown method sam3.info")
            return {"model": self.model, "prompts": []}
        if not {"box", "points"} & set(kwargs):
            return super().call(method, args, kwargs, timeout_s=timeout_s)
        self.calls.append(dict(kwargs))
        x0, y0, x1, y1 = (int(v) for v in kwargs.get("box") or [0, 0, 4, 4])
        if x0 == self.empty_at:
            return {"found": False, "reason": "SAM3 returned an empty mask"}
        return {
            "found": True,
            "score": 0.7,
            "mask_png_base64": _mask_png(_box((y0 + y1) // 2, y1, x0, x1)),
            "mask_shape": [H, W],
        }


def server(detector=None, sam3=None, depth=True):
    s = SimServer(depth)
    p = Perception(
        sam3=sam3,
        detector=detector,
        cameras=["agentview", "wrist"],
        view=render_view(s),
        names=SIM_NAMES,
    )
    p.install(s)
    return s, p


def ask(s, method="env.detect_objects", **kwargs):
    return s._dispatch(method, (), {"camera": "agentview", **kwargs})


NEW = {"env.detect_objects", "env.segment_at", "env.detector_frame"}
CHOOSE = {"env.select_detection", "env.reject_detection"}


@pytest.mark.parametrize(
    ("detector", "sam3", "has"),
    [
        (None, True, {"env.detect"} | CHOOSE),
        ("url", False, {"env.detect_objects"} | CHOOSE),
        (
            "url",
            True,
            {"env.detect", "env.detect_objects", "env.segment_at"} | CHOOSE,
        ),
        ("sam3", True, {"env.detect", "env.segment_at"} | CHOOSE),
        ("given", False, {"env.detect_objects", "env.detector_frame"} | CHOOSE),
        ("given", True, {"env.detect"} | NEW | CHOOSE),
    ],
)
def test_what_a_server_serves(detector, sam3, has) -> None:
    s, _ = server(
        Detector() if detector == "url" else detector, Sam3() if sam3 else None
    )
    ids = {"env.detect"} | NEW | CHOOSE
    assert ids & set(s._rpc) == has
    assert has <= s._readonly_methods
    caps = s._dispatch("env.get_env_meta", (), {})["capabilities"]["perception"]
    assert caps["segment"] is sam3
    assert ("detector" in caps) is (detector is not None)


def test_boxes_alone_have_a_centre_and_the_depth_of_their_middle_but_no_mask() -> None:
    d = Detector()
    s, p = server(d)
    far = np.full((H, W), 2.0, dtype=np.float32)
    far[6:10, 13:17] = 0.5  # the object, in the middle of the first box
    s._rpc["env.render_camera"] = lambda camera_name, depth=False, **_: [
        np.full((H, W, 3), 90, np.uint8),
        far,
    ]
    out = ask(s, phrases=["mug", "cup"], min_score=0.2, all=True)
    method, sent = d.calls[-1]
    assert method == "detect.boxes" and sent.pop("image_base64")
    assert sent == {"phrases": ["mug", "cup"], "all": True, "box_threshold": 0.2}
    assert out["found"] and out["count"] == 2 and out["ids"] == ["d1", "d2"]
    a, b = out["detections"]
    assert (a["phrase"], a["text"], a["score"], a["region"]) == (
        "mug",
        "mug",
        0.9,
        "box",
    )
    assert a["box"] == [10, 4, 20, 12]
    assert a["centroid_rc"] == [7, 14] and a["area_px"] is None
    assert a["depth_m"] == 0.5
    assert "text" not in b and b["depth_m"] == 2.0
    assert not {"mask", "mask_png_base64"} & set(a)
    # The overlay is the outline: the middle of the box keeps the picture.
    assert out["overlay"][8, 15].tolist() == [90, 90, 90]
    assert out["overlay"][4, 12].tolist() != [90, 90, 90]
    assert "mask" not in p.book.get("d1")
    # Without a least score the detector's own holds.
    ask(s, phrases=["mug"])
    assert "box_threshold" not in d.calls[-1][1] and d.calls[-1][1]["all"] is False


def test_each_box_is_cut_into_a_mask_and_one_sam3_finds_nothing_in_is_counted() -> None:
    sam = Sam3()
    s, p = server(Detector(), sam)
    out = ask(s, phrases=["mug", "cup"], all=True, masks=True)
    assert [c["box"] for c in sam.calls] == [[10, 4, 20, 12], [2, 14, 8, 20]]
    assert all(c["min_score"] == 0.0 for c in sam.calls)
    (a,) = out["detections"]
    assert out["unsegmented"] == 1
    assert a["id"] == "d1" and a["region"] == "mask" and a["score"] == 0.9
    assert a["mask_score"] == 0.7 and a["area_px"] == 4 * 10
    assert a["box"] == [10, 4, 20, 12], "the detector's box"
    assert a["point_camera"] is not None
    assert p.book.get("d1")["mask"].sum() == 40
    assert s._dispatch("env.select_detection", (), {"id": "d1"})["ok"]
    s._dispatch("env.move_delta", (0.1,), {})
    assert not s._dispatch("env.select_detection", (), {"id": "d1"})["ok"]


def test_nothing_found_and_nothing_cut_say_so() -> None:
    d = Detector()
    s, _ = server(d, Sam3())
    d.boxes = [d.boxes[1]]
    out = ask(s, phrases=["cup"], masks=True)
    assert out["found"] is False and out["ids"] == [] and out["unsegmented"] == 1
    assert out["reason"] == "SAM3 cut no mask out of the boxes" and "overlay" not in out
    d.boxes = []
    out = ask(s, phrases=["cup"])
    assert out["found"] is False and out["reason"] == "no box at or above"


def test_boxes_past_the_limit_are_counted_and_one_outside_the_picture_is_left_out() -> (
    None
):
    many = [{"box": [10, 4, 20, 12], "score": 0.9, "phrase": "mug"}] * (MAX_BOXES + 3)
    out = ask(server(Detector(many))[0], phrases=["mug"], all=True)
    assert out["count"] == MAX_BOXES and out["left_out"] == 3
    edge = [
        {"box": [W - 4, -5, W + 9, 6], "score": 0.9, "phrase": "mug"},
        {"box": [W + 1, 0, W + 9, 6], "score": 0.8, "phrase": "mug"},
    ]
    out = ask(server(Detector(edge))[0], phrases=["mug"], all=True)
    assert [d["box"] for d in out["detections"]] == [[W - 4, 0, W, 6]]
    with pytest.raises(ValueError, match="a box is"):
        ask(server(Detector([{"box": [1, 2, 3]}]))[0], phrases=["mug"])


def test_a_callers_boxes_must_name_the_observation_they_were_found_on() -> None:
    s, _ = server("given", Sam3())
    frame = ask(s, "env.detector_frame")
    assert frame["rgb"].shape == (H, W, 3)
    boxes = [{"box": [10, 4, 20, 12], "phrase": "mug"}]
    out = ask(s, boxes=boxes, observation=frame["observation"], masks=True)
    assert out["detections"][0]["score"] is None
    assert out["detections"][0]["phrase"] == "mug"
    s._dispatch("env.move_delta", (0.1,), {})
    with pytest.raises(ValueError, match="detect again"):
        ask(s, boxes=boxes, observation=frame["observation"])
    for bad in ({}, {"phrases": ["mug"]}, {"phrases": ["mug"], "boxes": boxes}):
        with pytest.raises(ValueError, match="takes boxes, not phrases"):
            ask(s, **bad)
    with pytest.raises(ValueError, match="takes phrases, not boxes"):
        ask(server(Detector())[0], boxes=boxes, observation=0)
    with pytest.raises(ValueError, match="takes phrases, not boxes"):
        ask(server(Detector())[0], phrases=["mug"], boxes=boxes)
    with pytest.raises(ValueError, match="masks need"):
        ask(server(Detector())[0], phrases=["mug"], masks=True)


def test_points_box_and_corrected_text_reach_sam3() -> None:
    sam = Sam3()
    s, _ = server("sam3", sam)
    out = ask(s, "env.segment_at", points=[[1, 2], [5, 6]], labels=[1, 0])
    sent = sam.calls[-1]
    assert sent.pop("image_base64")
    assert sent == {"points": [[1, 2], [5, 6]], "labels": [1, 0], "min_score": 0.2}
    assert (
        out["found"] and out["ids"] == ["d1"] and out["detections"][0]["score"] == 0.7
    )
    assert out["overlay"].shape == (H, W, 3)
    ask(s, "env.segment_at", points=[[1, 2]], prompt=" bowl ", min_score=0.5)
    sent = sam.calls[-1]
    assert (sent["text_prompt"], sent["labels"], sent["min_score"]) == (
        "bowl",
        [1],
        0.5,
    )
    out = ask(s, "env.segment_at", box=[10, 4, 20, 12])
    assert out["detections"][0]["box"] == [10, 4, 20, 12]
    assert out["detections"][0]["area_px"] == 40
    empty = ask(s, "env.segment_at", box=[2, 14, 8, 20])
    assert empty["found"] is False and empty["reason"] == "SAM3 returned an empty mask"
    with pytest.raises(ValueError, match="prompt goes with the points"):
        ask(s, "env.segment_at", prompt="bowl", box=[1, 1, 5, 5])
    with pytest.raises(ValueError, match="give points, a box"):
        ask(s, "env.segment_at")


def test_the_meta_names_the_models_and_says_which_one_does_not_answer() -> None:
    meta = lambda s: s._dispatch("env.get_env_meta", (), {})[  # noqa: E731
        "capabilities"
    ]["perception"]["detector"]
    d, sam = Detector(), Sam3()
    s, _ = server(d, sam)
    assert meta(s) == {**INFO, "sam3_model": "sam3.pt@1"}
    meta(s)
    assert [m for m, _k in d.calls] == ["detect.info"], "asked once"
    down, old = Detector(), Sam3()
    down.info, old.model = None, None
    s, _ = server(down, old)
    said = meta(s)
    assert said["error"] == "ConnectionError: refused"
    assert "sam3.info" in said["sam3_error"] and "provider" not in said
    # It may still be loading: the next question asks again.
    down.info, old.model = dict(INFO), "sam3.pt@1"
    assert meta(s) == {**INFO, "sam3_model": "sam3.pt@1"}
    assert meta(server("given")[0]) == {"provider": "given"}


def test_a_server_that_changed_its_model_is_refused() -> None:
    d = Detector()
    s, _ = server(d)
    s._dispatch("env.get_env_meta", (), {})
    d.model = "base@1"
    with pytest.raises(RuntimeError, match="now runs base@1, not tiny@0"):
        ask(s, phrases=["mug"])


def test_a_box_without_a_mask_cannot_be_grasped() -> None:
    from pi_embodied_services.utils.grasp import (
        GraspError,
        add_grasp_arguments,
        install_grasp_planner,
    )

    parser = argparse.ArgumentParser()
    add_grasp_arguments(parser)
    s, p = server(Detector(), Sam3())
    planner = install_grasp_planner(
        s,
        parser.parse_args(["--anyplace", "http://anyplace"]),
        view=render_view(s),
        cameras=["agentview"],
        eef_pose=lambda a: (np.zeros(3), np.array([1.0, 0, 0, 0])),
        perception=p,
    )
    ask(s, phrases=["mug"])
    ask(s, phrases=["mug"], masks=True)
    with pytest.raises(GraspError, match="d1 carries no mask"):
        planner._mask_item("d1")
    assert planner._mask_item("d3")["mask"].any()


def test_the_flag_reaches_the_perception() -> None:
    parser = argparse.ArgumentParser()
    add_perception_arguments(parser, sam3=True)
    for value, detector in (("given", "given"), ("sam3", "sam3")):
        s = SimServer()
        args = parser.parse_args(["--detector", value, "--sam3", "http://127.0.0.1:1"])
        p = install_perception(
            s, args, cameras=["agentview"], view=render_view(s), mutating=()
        )
        assert p._detector == detector and "env.segment_at" in s._rpc
    s = SimServer()
    args = parser.parse_args(["--detector", "http://127.0.0.1:18920"])
    p = install_perception(s, args, cameras=["agentview"], view=render_view(s))
    assert p._detector not in ("given", "sam3") and "env.detect_objects" in s._rpc
    assert "env.detect" not in s._rpc and "env.segment_at" not in s._rpc
    assert (
        install_perception(
            SimServer(), parser.parse_args([]), cameras=["agentview"], view=lambda c: {}
        )
        is None
    )
