#!/usr/bin/env bash
# Install SAM 3D Objects for components/sam3d_server.py into a venv of Python 3.10 (services/setup.sh sam3d runs it after
# the [real2sim] extra):
#
#   sam3d_install.sh <venv python> <dir> [--weights]
#
# - <dir>/src: SAM 3D Objects, DINOv2 (the architecture of its picture encoder), MoGe and utils3d (functions it imports),
#   PyTorch3D and nvdiffrast, at pinned commits (git; set GIT_PROXY to clone through a proxy);
# - torch 2.6.0 for CUDA 12.4 (TORCH_INDEX_URL for a mirror) and the xformers, spconv, cumm and kaolin builds for it. That is
#   newer than SAM 3D Objects' own list (torch 2.5.1 for CUDA 12.1), and of that list only what the server imports is
#   taken: no notebooks, no training, no Gaussian splats, and xformers in place of flash_attn;
# - PyTorch3D and nvdiffrast, compiled for TORCH_CUDA_ARCH_LIST (default: the visible GPUs) with the nvcc of CUDA_HOME, which
#   must match torch's CUDA major version;
# - with --weights, <dir>/weights: the checkpoints (Hugging Face facebook/sam-3d-objects, 12 GB). They are gated: ask for them at
#   https://huggingface.co/facebook/sam-3d-objects, and set HF_TOKEN to a token of the account that was let in. They come from
#   huggingface.co alone: with HF_ENDPOINT set to anything else, --weights is refused before anything is installed.
#
# Licences: SAM 3D Objects, code and weights, is under Meta's SAM License; nvdiffrast is under NVIDIA's Source Code License,
# for research and evaluation only (scenes/real2sim uses it for --device cuda; SAM 3D Objects for textures, which the
# server leaves out); PyTorch3D BSD-3-Clause; DINOv2, kaolin and spconv Apache-2.0 or MIT; MoGe and utils3d MIT. Three
# packages are under the GPL: igraph (2.0 or later) and pymeshfix (3.0), by which SAM 3D Objects mends meshes, and plyfile
# (3.0 or later), by which it writes splats. It imports them when it is loaded, and the server asks for neither.
#
# Prints the server's environment (SAM3D_ROOT, SAM3D_DINOV2, SAM3D_CHECKPOINTS) at the end. Idempotent: existing checkouts,
# built modules and complete downloads are kept.
set -euo pipefail

PY=${1:?usage: sam3d_install.sh <venv python> <dir> [--weights]}
DIR=${2:?usage: sam3d_install.sh <venv python> <dir> [--weights]}
WEIGHTS=${3:-}
SAM3D_SHA=f91db411c50efee93d8db7aeb323885650f6f722
DINOV2_SHA=7764ea0f912e53c92e82eb78a2a1631e92725fc8
MOGE_SHA=a8c37341bc0325ca99b9d57981cc3bb2bd3e255b
UTILS3D_SHA=3913c65d81e05e47b9f367250cf8c0f7462a0900
PYTORCH3D_SHA=75ebeeaea0908c5527e7b1e305fbc7681382db47
NVDIFFRAST_SHA=253ac4fcea7de5f396371124af597e6cc957bfae
WEIGHTS_REPO=facebook/sam-3d-objects
WEIGHTS_REV=2e73555018d2741ccd486e56c24fac41155a1dc6
TORCH_INDEX_URL=${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}
KAOLIN_LINKS=${KAOLIN_LINKS:-https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.6.0_cu124.html}

die() { echo "sam3d_install.sh: $*" >&2; exit 1; }
note() { echo "== $*"; }
HUB=https://huggingface.co
if [ "$WEIGHTS" = --weights ]; then
	case ${HF_ENDPOINT:-$HUB} in
	"$HUB" | "$HUB/") ;;
	*) die "the weights of $WEIGHTS_REPO are gated and come from huggingface.co alone: unset HF_ENDPOINT, or leave --weights out" ;;
	esac
fi
run() {
	printf '+'
	printf ' %q' "$@"
	printf '\n'
	"$@"
}
pip_install() {
	if command -v uv >/dev/null; then
		run uv pip install --python "$PY" "$@"
	else
		run "$PY" -m pip install "$@"
	fi
}

[ -x "$PY" ] || die "$PY is not an executable python"
"$PY" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 10))' || die "$PY is not Python 3.10, which the spconv and kaolin builds are for"
mkdir -p "$DIR/src"
DIR=$(cd "$DIR" && pwd)

# checkout NAME URL SHA
checkout() {
	local d=$DIR/src/$1
	if [ ! -d "$d/.git" ]; then
		run git ${GIT_PROXY:+-c http.proxy=$GIT_PROXY} clone -q "$2" "$d"
	fi
	if [ "$(git -C "$d" rev-parse HEAD)" != "$3" ]; then
		git -C "$d" cat-file -e "$3^{commit}" 2>/dev/null ||
			run git ${GIT_PROXY:+-c http.proxy=$GIT_PROXY} -C "$d" fetch -q origin
		run git -C "$d" checkout -q "$3"
	fi
}
checkout sam-3d-objects https://github.com/facebookresearch/sam-3d-objects.git $SAM3D_SHA
checkout dinov2 https://github.com/facebookresearch/dinov2.git $DINOV2_SHA
checkout MoGe https://github.com/microsoft/MoGe.git $MOGE_SHA
checkout utils3d https://github.com/EasternJournalist/utils3d.git $UTILS3D_SHA
checkout pytorch3d https://github.com/facebookresearch/pytorch3d.git $PYTORCH3D_SHA
checkout nvdiffrast https://github.com/NVlabs/nvdiffrast.git $NVDIFFRAST_SHA

if "$PY" -c 'import torch; assert torch.__version__.startswith("2.6.0")' 2>/dev/null; then
	note "torch 2.6.0 present"
else
	pip_install torch==2.6.0 torchvision==0.21.0 --index-url "$TORCH_INDEX_URL"
fi
pip_install "numpy>=1.26,<2" "setuptools==75.8.0" wheel ninja "pillow>=10" scipy opencv-python-headless==4.11.0.86 \
	tqdm loguru easydict omegaconf hydra-core==1.3.2 optree==0.14.1 plyfile trimesh timm==0.9.16 xatlas==0.0.9 pymeshfix==0.17.0 \
	pyvista igraph==0.11.8 astor einops einops-exts seaborn matplotlib imageio safetensors "huggingface_hub<1.0" roma==1.5.1 \
	lightning==2.3.3 open3d==0.18.0 scikit-image fvcore iopath
# Their own requirements would bring another torch.
pip_install --no-deps xformers==0.0.29.post3 spconv-cu124==2.3.8 cumm-cu124==0.7.11 ccimport pccm pybind11 fire portalocker termcolor gsplat==1.5.3
pip_install --no-deps kaolin==0.18.0 --find-links "$KAOLIN_LINKS"
pip_install warp-lang usd-core pygltflib ipycanvas ipyevents "jupyter_client<8" flask tornado comm
"$PY" -c 'import moge, utils3d' 2>/dev/null || pip_install --no-deps --no-build-isolation "$DIR/src/utils3d" "$DIR/src/MoGe"

# PyTorch3D and nvdiffrast against this torch.
built() { "$PY" -c "import torch, $1" 2>/dev/null; }
if built pytorch3d._C && built nvdiffrast.torch; then
	note "pytorch3d and nvdiffrast present"
else
	read -r TORCH_CUDA TORCH_ARCHS < <("$PY" - <<'PY'
import torch
if not torch.cuda.is_available() or torch.version.cuda is None:
    raise SystemExit("torch sees no CUDA device")
caps = sorted({torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())})
print(torch.version.cuda, ";".join(f"{a}.{b}" for a, b in caps))
PY
) || die "torch sees no CUDA device: PyTorch3D and nvdiffrast are compiled for the GPU they run on"
	export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-$TORCH_ARCHS}
	if [ -z "${CUDA_HOME:-}" ]; then
		CUDA_HOME=$("$PY" -c 'from torch.utils.cpp_extension import CUDA_HOME; print(CUDA_HOME or "")')
	fi
	[ -x "$CUDA_HOME/bin/nvcc" ] || die "no nvcc under CUDA_HOME=$CUDA_HOME; set CUDA_HOME to a CUDA $TORCH_CUDA toolkit"
	NVCC_CUDA=$("$CUDA_HOME/bin/nvcc" --version | sed -n 's/.*release \([0-9.]*\).*/\1/p')
	[ "${NVCC_CUDA%%.*}" = "${TORCH_CUDA%%.*}" ] || die "nvcc $NVCC_CUDA ($CUDA_HOME) does not match torch's CUDA $TORCH_CUDA; set CUDA_HOME"
	export CUDA_HOME PATH="$CUDA_HOME/bin:$PATH" FORCE_CUDA=1 MAX_JOBS=${MAX_JOBS:-8}
	note "torch CUDA $TORCH_CUDA, nvcc $NVCC_CUDA ($CUDA_HOME), TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST"
	built nvdiffrast.torch || pip_install --no-deps --no-build-isolation "$DIR/src/nvdiffrast"
	built pytorch3d._C || pip_install --no-deps --no-build-isolation "$DIR/src/pytorch3d"
fi
"$PY" -c 'import torch, xformers, spconv, kaolin, pytorch3d, utils3d, moge, nvdiffrast.torch; print("SAM 3D Objects: its packages import, torch", torch.__version__)'

if [ "$WEIGHTS" = --weights ]; then
	run env HF_ENDPOINT="$HUB" "$PY" -c 'import sys; from huggingface_hub import snapshot_download as d; d(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3], allow_patterns=["checkpoints/*", "LICENSE"])' \
		"$WEIGHTS_REPO" "$WEIGHTS_REV" "$DIR/weights" ||
		die "download of $WEIGHTS_REPO failed (it is gated: ask for it at $HUB/$WEIGHTS_REPO and set HF_TOKEN)"
	[ -s "$DIR/weights/checkpoints/pipeline.yaml" ] || die "$WEIGHTS_REPO@$WEIGHTS_REV has no checkpoints/pipeline.yaml"
fi

note "environment for sam3d_server:"
echo "export SAM3D_ROOT=$DIR/src/sam-3d-objects"
echo "export SAM3D_DINOV2=$DIR/src/dinov2"
echo "export SAM3D_CHECKPOINTS=$DIR/weights/checkpoints"
