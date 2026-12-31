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

"""RPC server for SAM 3D Objects: the mesh of one thing from a picture, its outline and the depth there.

Run manually with::

    python -m pi_embodied_services.components.sam3d_server --port 18930 \
        [--root <sam-3d-objects>] [--dinov2 <dinov2>] [--checkpoints <folder of pipeline.yaml>]

The three folders default to ``SAM3D_ROOT``, ``SAM3D_DINOV2`` and ``SAM3D_CHECKPOINTS``, which
``services/setup.sh sam3d`` writes into its venv's ``pi-embodied.env``; the server runs from that
venv (Python 3.10, torch 2.6 for CUDA 12.4), and takes about 18 GB of the GPU.

SAM 3D Objects (Meta) gives a thing that a picture shows from one side a whole mesh with colours,
and says where it stands. Its code and its weights are under the SAM License, the weights
(``facebook/sam-3d-objects``) behind a request to Meta. It guesses a depth of its own unless it is
given one; this server always gives it the caller's, so that its sizes are metres, and does not
load the model that guesses (MoGe).

- ``shape.sample`` draws a coarse shape: the filled cells of it, in the picture's camera;
- ``shape.mesh`` draws the same lot and works it out: the mesh in its own frame, and the pose;
- ``shape.info`` names the model.

What it draws depends on ``seed``: one picture and one seed give one shape, another seed another.
A caller draws some coarse ones, compares them with what else it knows (``scenes/real2sim``: with
all the other pictures), and has the best worked out.
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from pi_embodied_services.components.unidepth_server import decode_rgb
from pi_embodied_services.utils.logging import get_logger
from pi_embodied_services.utils.rpc import RpcFacade

logger = get_logger("sam3d_server")

MODEL = "facebook/sam-3d-objects"
#: The camera of a picture (x right, y down, z ahead) from the one the model speaks of, which is
#: PyTorch3D's (x left, y up, z ahead), and back.
TURNED = np.diag([-1.0, -1.0, 1.0])
#: The axes of the model's coarse shapes and poses (z up) from those of the meshes it writes (y up).
UPRIGHT = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
#: Cells along a side of a coarse shape's cube.
CELLS = 64
#: The fewest pixels of an outline that need a depth.
LEAST = 50


class Backend(Protocol):
    """What the facade needs of the model (or of a test's stand-in)."""

    model_id: str

    def run(
        self, rgba: np.ndarray, points: np.ndarray, seed: int, *, mesh: bool
    ) -> dict[str, np.ndarray]:
        """One lot for a picture (uint8 [H, W, 4], alpha the outline) and its points (float32
        [H, W, 3] in the model's camera, NaN where there is none). ``rotation`` [4] (a
        quaternion, real part first), ``translation`` [3] and ``scale`` [3]; then the middles of
        the filled ``cells`` [N, 3], or with ``mesh`` its ``vertices`` [N, 3], ``faces`` [M, 3]
        and ``colours`` [N, 3]."""


@contextlib.contextmanager
def _replaced(owner: Any, name: str, value: Any):
    was = getattr(owner, name)
    setattr(owner, name, value)
    try:
        yield was
    finally:
        setattr(owner, name, was)


class Sam3dBackend:
    """The torch side: SAM 3D Objects loaded once, without what is not needed for a mesh."""

    def __init__(self, root: Path, dinov2: Path, checkpoints: Path) -> None:
        for what, path in (
            ("--root", root / "sam3d_objects" / "pipeline"),
            ("--dinov2", dinov2 / "hubconf.py"),
            ("--checkpoints", checkpoints / "pipeline.yaml"),
        ):
            if not path.exists():
                raise RuntimeError(f"{what}: there is no {path}")
        # The package reads these when it is imported.
        os.environ.update(
            LIDRA_SKIP_INIT="true",
            ATTN_BACKEND="xformers",
            SPARSE_ATTN_BACKEND="xformers",
            SPCONV_ALGO="native",
        )
        sys.path.insert(0, str(root))
        try:
            import torch
            from hydra.utils import instantiate
            from omegaconf import OmegaConf

            if not torch.cuda.is_available():
                raise RuntimeError("sam3d_server requires a CUDA-capable GPU")
            # On some cards the package asks for flash_attn by the card's name, whatever was set.
            with _replaced(torch.cuda, "get_device_name", lambda *a, **k: "GPU"):
                import sam3d_objects.pipeline.inference_pipeline_pointmap  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                f"SAM 3D Objects does not import ({exc}); run the server from the venv that "
                "services/setup.sh sam3d builds"
            ) from exc
        config = OmegaConf.load(checkpoints / "pipeline.yaml")
        config.rendering_engine = "pytorch3d"
        config.compile_model = False
        config.workspace_dir = str(checkpoints)
        config.depth_model = {"_target_": "types.SimpleNamespace"}
        load = torch.hub.load

        def local(repo_or_dir=None, model=None, *args, **kwargs):
            # The checkpoint brings the weights of its picture encoder with it.
            return load(str(dinov2), model, source="local", pretrained=False)

        started = time.perf_counter()
        with _replaced(torch.hub, "load", local):
            self._pipeline = instantiate(config)
        decode = self._pipeline.decode_slat
        # Only the mesh is decoded; what comes after looks for a splat all the same.
        self._pipeline.decode_slat = lambda slat, formats: {
            "gaussian": [None],
            **decode(slat, formats),
        }
        self._torch = torch
        self.model_id = MODEL + revision(checkpoints)
        logger.info("loaded %s in %.0f s", self.model_id, time.perf_counter() - started)

    def run(
        self, rgba: np.ndarray, points: np.ndarray, seed: int, *, mesh: bool
    ) -> dict[str, np.ndarray]:
        torch = self._torch
        how: dict[str, Any] = {"stage1_only": True}
        if mesh:
            how = {
                "with_mesh_postprocess": False,
                "with_texture_baking": False,
                "with_layout_postprocess": False,
                "use_vertex_color": True,
                "decode_formats": ["mesh"],
            }
        got = self._pipeline.run(
            rgba, None, seed, pointmap=torch.from_numpy(points), **how
        )
        out = {
            name: got[name][0].double().cpu().numpy().reshape(-1)
            for name in ("rotation", "translation", "scale")
        }
        if mesh:
            made = got["glb"]
            out["vertices"] = np.asarray(made.vertices, dtype=np.float64)
            out["faces"] = np.asarray(made.faces, dtype=np.int32)
            out["colours"] = np.asarray(made.visual.vertex_colors)[:, :3]
        else:
            out["cells"] = got["voxel"].double().cpu().numpy()
        del got
        torch.cuda.empty_cache()
        return out


def revision(checkpoints: Path) -> str:
    """``@`` and the commit the weights were downloaded at, where huggingface_hub has noted it."""
    note = Path(".cache/huggingface/download")
    for folder, name in (
        (checkpoints, Path("pipeline.yaml.metadata")),
        (checkpoints.parent, Path(checkpoints.name, "pipeline.yaml.metadata")),
    ):
        path = folder / note / name
        if path.is_file():
            return "@" + path.read_text().split("\n", 1)[0].strip()[:12]
    return ""


def point_map(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    """What each pixel shows, in the model's camera (float32 [H, W, 3]); NaN without a depth."""
    rows, cols = np.indices(depth.shape)
    points = np.stack(
        [
            (cols - K[0, 2]) / K[0, 0] * depth,
            (rows - K[1, 2]) / K[1, 1] * depth,
            depth,
        ],
        axis=-1,
    )
    points[depth <= 0] = np.nan
    return (points @ TURNED.T).astype(np.float32)


def pose_of(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """The picture's camera from the shape's own frame (4x4), from the model's row-vector pose."""
    w, x, y, z = np.asarray(rotation, dtype=np.float64) / np.linalg.norm(rotation)
    turn = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    pose = np.eye(4)
    pose[:3, :3] = TURNED @ turn.T
    pose[:3, 3] = TURNED @ translation
    return pose


class Sam3dFacade(RpcFacade):
    """RPC server wrapping one SAM 3D Objects."""

    SERVICE_NAME = "sam3d"

    def __init__(self, backend: Backend) -> None:
        super().__init__()
        self._backend = backend
        self._rpc["shape.info"] = self.info
        self._rpc["shape.sample"] = self.sample
        self._rpc["shape.mesh"] = self.mesh
        self._readonly_methods.update({"shape.info", "shape.sample", "shape.mesh"})

    def info(self) -> dict[str, Any]:
        return {"model": self._backend.model_id, "licence": "SAM License"}

    def _drawn(self, rgb: Any, mask: Any, depth: Any, K: Any, seed: Any, mesh: bool):
        image = decode_rgb(rgb)
        mask, depth = np.asarray(mask), np.asarray(depth, dtype=np.float32)
        if mask.dtype != bool or mask.shape != image.shape[:2]:
            raise ValueError(f"mask must be bool {image.shape[:2]}, got {mask.dtype} {mask.shape}")  # fmt: skip
        if depth.shape != image.shape[:2]:
            raise ValueError(f"depth must be {image.shape[:2]}, got {depth.shape}")
        camera = np.asarray(K, dtype=np.float64)
        if camera.shape != (3, 3) or not np.isfinite(camera).all() or min(camera[0, 0], camera[1, 1]) <= 0:  # fmt: skip
            raise ValueError("K must be a finite 3x3 matrix with positive focal lengths")  # fmt: skip
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**31:
            raise ValueError("seed must be a whole number from 0")
        depth = np.where(np.isfinite(depth), depth, 0)
        if (depth[mask] > 0).sum() < LEAST:
            raise ValueError(f"the outline has a depth at fewer than {LEAST} pixels")
        rgba = np.dstack([image, np.uint8(mask) * np.uint8(255)])
        started = time.perf_counter()
        made = self._backend.run(rgba, point_map(depth, camera), seed, mesh=mesh)
        said = {
            "pose": pose_of(made["rotation"], made["translation"]),
            "model": self._backend.model_id,
            "inference_s": round(time.perf_counter() - started, 3),
        }
        return made, said

    def sample(
        self, rgb: Any, mask: Any, depth: Any, K: Any, seed: int = 0
    ) -> dict[str, Any]:
        """A coarse shape of what ``mask`` shows.

        ``rgb`` uint8 [H, W, 3] (or a base64 PNG), ``mask`` bool [H, W], ``depth`` metres along
        the camera's axis [H, W] (0 where there is none; at least 50 pixels of the mask need
        one), ``K`` the 3x3 pinhole matrix. Returns ``points`` float32 [N, 3]: the middles of the
        shape's filled cells, in metres in the picture's camera (x right, y down, z ahead); the
        ``cell`` size [3]; and ``pose``, that camera from the shape's own frame.
        """
        made, said = self._drawn(rgb, mask, depth, K, seed, mesh=False)
        if not len(made["cells"]):
            raise RuntimeError("the model drew an empty shape")
        own = made["cells"] * made["scale"]
        points = own @ said["pose"][:3, :3].T + said["pose"][:3, 3]
        cell = np.broadcast_to(made["scale"], 3) / CELLS
        return {"points": points.astype(np.float32), "cell": cell.astype(np.float32), **said}  # fmt: skip

    def mesh(
        self, rgb: Any, mask: Any, depth: Any, K: Any, seed: int = 0
    ) -> dict[str, Any]:
        """The mesh of the shape :meth:`sample` draws for the same arguments: ``vertices`` float32
        [N, 3] in metres in its own frame, ``faces`` int32 [M, 3], ``colours`` uint8 [N, 3], and
        ``pose``, the picture's camera from that frame."""
        made, said = self._drawn(rgb, mask, depth, K, seed, mesh=True)
        if not len(made["faces"]):
            raise RuntimeError("the model made an empty mesh")
        own = made["vertices"] @ UPRIGHT.T * made["scale"]
        return {
            "vertices": own.astype(np.float32),
            "faces": np.asarray(made["faces"], dtype=np.int32),
            "colours": np.asarray(made["colours"], dtype=np.uint8),
            **said,
        }


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="pi-embodied SAM 3D Objects server")
    parser.add_argument("--transport", choices=["http"], default="http")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18930)
    for name, what in (
        ("root", "checkout of facebookresearch/sam-3d-objects"),
        ("dinov2", "checkout of facebookresearch/dinov2"),
        ("checkpoints", "folder of the weights' pipeline.yaml"),
    ):
        variable = f"SAM3D_{name.upper()}"
        parser.add_argument(
            f"--{name}",
            type=Path,
            default=os.environ.get(variable),
            help=f"{what} (default: ${variable})",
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
    """Load SAM 3D Objects and serve until terminated."""
    parser = _build_argparser()
    args = parser.parse_args()
    folders = [args.root, args.dinov2, args.checkpoints]
    if None in folders:
        parser.error("name --root, --dinov2 and --checkpoints (services/setup.sh sam3d writes them)")  # fmt: skip
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    if args.cuda_device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.cuda_device)
    facade = Sam3dFacade(Sam3dBackend(*(Path(f).expanduser() for f in folders)))
    facade.serve(
        transport=args.transport,
        host=args.host,
        port=args.port,
        parent_watch=args.parent_watch,
    )


if __name__ == "__main__":
    main()
