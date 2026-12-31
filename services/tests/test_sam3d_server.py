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
"""The SAM 3D Objects server (components/sam3d_server.py) over a stand-in for the model: the frames and the units of what it gives,
and what a call refuses. The model itself needs a GPU, its packages and its gated weights."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PIL.Image")
from scipy.spatial.transform import Rotation

from pi_embodied_services.components import sam3d_server as S

K = np.array([[60.0, 0, 15.5], [0, 60.0, 11.5], [0, 0, 1]])
RGB = np.zeros((24, 32, 3), np.uint8)
MASK = np.zeros((24, 32), bool)
MASK[6:18, 8:24] = True
DEPTH = np.where(MASK, 0.8, 0.0).astype(np.float32)
#: A turn with no symmetry, as a quaternion with its real part first; where it stands; a size along each axis.
TURN = Rotation.from_rotvec([0.4, -0.9, 0.7])
RAW = {
    "rotation": TURN.as_quat()[[3, 0, 1, 2]] * 1.7,
    "translation": np.array([0.05, -0.10, 0.80]),
    "scale": np.array([0.2, 0.2, 0.2]),
}


class Stand:
    """A model that draws the same whatever the picture, and remembers what it was asked."""

    model_id = "stand@0"

    def __init__(self, **said):
        self.said, self.asked = {**RAW, **said}, []

    def run(self, rgba, points, seed, *, mesh):
        self.asked.append((rgba, points, seed, mesh))
        return self.said


def in_picture(own: np.ndarray) -> np.ndarray:
    """Where the model's words put points of its own frame: its poses are of rows, scaled, turned and moved in turn, in a camera whose x is to
    the left and whose y is up."""
    return (own * RAW["scale"] @ TURN.as_matrix() + RAW["translation"]) * [-1, -1, 1]


def test_a_sample_is_in_metres_in_the_pictures_camera():
    cells = np.array([[0.5, 0, 0], [0, 0.25, 0], [0, 0, -0.5], [0.1, 0.2, 0.3]])
    model = Stand(cells=cells)
    got = S.Sam3dFacade(model).sample(RGB, MASK, DEPTH, K, seed=3)
    np.testing.assert_allclose(got["points"], in_picture(cells), atol=1e-6)
    np.testing.assert_allclose(got["cell"], 0.2 / 64)
    # The pose is that camera from the shape's own frame.
    own = cells * RAW["scale"]
    np.testing.assert_allclose(own @ got["pose"][:3, :3].T + got["pose"][:3, 3], got["points"], atol=1e-6)  # fmt: skip
    assert np.linalg.det(got["pose"][:3, :3]) == pytest.approx(1)
    rgba, points, seed, mesh = model.asked[0]
    assert seed == 3 and not mesh
    assert (rgba[..., 3] == 255 * MASK).all()
    # What the model is told of the depth: its camera's x is to the left, its y up, and no reading is none.
    assert np.isnan(points[0, 0]).all()
    np.testing.assert_allclose(points[10, 20], [-(20 - 15.5) / 60 * 0.8, -(10 - 11.5) / 60 * 0.8, 0.8], atol=1e-6)  # fmt: skip


def test_a_mesh_stands_where_its_sample_does():
    # The model writes meshes with y up: a corner of the coarse shape at (x, y, z) is written as (x, z, -y).
    corners = np.array([[0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5], [0, 0, 0.0]])
    written = corners[:, [0, 2, 1]] * [1, 1, -1]
    faces = np.array([[0, 1, 2], [0, 2, 3], [1, 0, 3], [2, 1, 3]])
    colours = np.full((4, 3), 9)
    got = S.Sam3dFacade(Stand(vertices=written, faces=faces, colours=colours)).mesh(RGB, MASK, DEPTH, K)  # fmt: skip
    np.testing.assert_allclose(got["vertices"], corners * 0.2, atol=1e-6)
    there = got["vertices"] @ got["pose"][:3, :3].T + got["pose"][:3, 3]
    np.testing.assert_allclose(there, in_picture(corners), atol=1e-6)
    assert got["faces"].tolist() == faces.tolist() and got["colours"].dtype == np.uint8
    assert got["model"] == "stand@0"


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"rgb": RGB.astype(np.float32)}, "uint8"),
        ({"mask": MASK.astype(np.uint8)}, "mask must be bool"),
        ({"mask": MASK[:-1]}, "mask must be bool"),
        ({"depth": DEPTH[:, :-1]}, "depth must be"),
        ({"depth": np.where(MASK, np.nan, 0.8)}, "fewer than 50 pixels"),
        ({"K": np.diag([60.0, 0.0, 1.0])}, "positive focal lengths"),
        ({"seed": -1}, "seed"),
        ({"seed": True}, "seed"),
    ],
)
def test_what_a_call_refuses(change, why):
    model = Stand(cells=np.zeros((1, 3)))
    asked = {"rgb": RGB, "mask": MASK, "depth": DEPTH, "K": K, "seed": 0, **change}
    with pytest.raises(ValueError, match=why):
        S.Sam3dFacade(model).sample(**asked)
    assert not model.asked


def test_an_empty_answer_is_an_error():
    none = Stand(cells=np.zeros((0, 3)), vertices=np.zeros((0, 3)), faces=np.zeros((0, 3), int), colours=np.zeros((0, 3)))  # fmt: skip
    with pytest.raises(RuntimeError, match="empty shape"):
        S.Sam3dFacade(none).sample(RGB, MASK, DEPTH, K)
    with pytest.raises(RuntimeError, match="empty mesh"):
        S.Sam3dFacade(none).mesh(RGB, MASK, DEPTH, K)


def test_the_weights_are_named_by_the_commit_they_were_downloaded_at(tmp_path):
    folder = tmp_path / "weights" / "checkpoints"
    folder.mkdir(parents=True)
    assert S.revision(folder) == ""
    note = tmp_path / "weights/.cache/huggingface/download/checkpoints/pipeline.yaml.metadata"  # fmt: skip
    note.parent.mkdir(parents=True)
    note.write_text("2e73555018d2741ccd486e56c24fac41155a1dc6\nabc\n1.0\n")
    assert S.revision(folder) == "@2e73555018d2"


def test_without_its_folders_the_server_says_what_is_missing(tmp_path):
    with pytest.raises(RuntimeError, match="--root: there is no"):
        S.Sam3dBackend(tmp_path, tmp_path, tmp_path)


def test_the_install_script_is_well_formed():
    script = Path(S.__file__).parent / "sam3d_install.sh"
    assert subprocess.run(["bash", "-n", script]).returncode == 0


@pytest.mark.parametrize(
    ("endpoint", "weights", "said"),
    [
        ("https://mirror.example", ["--weights"], "come from huggingface.co alone"),
        (
            "https://huggingface.co.example",
            ["--weights"],
            "come from huggingface.co alone",
        ),
        ("https://huggingface.co/", ["--weights"], "is not an executable python"),
        ("", ["--weights"], "is not an executable python"),
        ("https://mirror.example", [], "is not an executable python"),
    ],
)
def test_gated_weights_come_through_no_mirror(tmp_path, endpoint, weights, said):
    script = Path(S.__file__).parent / "sam3d_install.sh"
    given = ["bash", script, tmp_path / "python", tmp_path / "made", *weights]
    run = subprocess.run(given, env={**os.environ, "HF_ENDPOINT": endpoint}, capture_output=True, text=True)  # fmt: skip
    assert run.returncode == 1 and said in run.stderr
    assert not list(tmp_path.iterdir())
