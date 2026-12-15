#!/usr/bin/env bash
# Isaac Lab for the gym bridge's --gym-backend isaaclab: a venv with Isaac Lab 3.0 (EA, wheel 3.0.0rc1) on Isaac Sim
# 6.1, its tasks (isaaclab_tasks, in the same wheel) and what the env server needs besides.
#
#   install_isaaclab.sh <venv>
#
# The stack of the other Isaac robots (robots/robolab/install_isaac61.sh): Python 3.12, torch 2.11 cu128 (it has
# sm_120). Then run pi with --gym-backend isaaclab and PI_EMBODIED_ISAACLAB_PYTHON=<venv>/bin/python. On a driver
# older than Isaac Sim expects (570.x), also PI_EMBODIED_KIT_ARGS=--/rtx/verifyDriverVersion/enabled=false.
#
# A bare container (no desktop packages) also needs, on the loader path: the Vulkan loader (libvulkan1), libXt, libSM,
# libICE and libGLU; and where the NVIDIA Vulkan ICD names libGLX_nvidia (it needs an X display), an ICD file naming
# libEGL_nvidia.so.0 in VK_ICD_FILENAMES. Without them Kit starts with "vkCreateInstance failed" and renders nothing.
# Where pypi.nvidia.* times out on the 5.5 GiB isaacsim-extscache-kit wheel, download it with a resumable client
# and `uv pip install --no-deps <wheel>` into the venv before running this script.
#
# Index choices: pypi.nvidia.com for the NVIDIA wheels (set NVIDIA_INDEX, e.g. https://pypi.nvidia.cn),
# PIP_INDEX for the rest, TORCH_FIND_LINKS for torch (default download.pytorch.org cu128).
set -euo pipefail
V=${1:?venv dir}
PIP_INDEX=${PIP_INDEX:-https://pypi.org/simple}
NVIDIA_INDEX=${NVIDIA_INDEX:-https://pypi.nvidia.com}
TORCH_FIND_LINKS=${TORCH_FIND_LINKS:-https://download.pytorch.org/whl/cu128}
TORCH=(torch==2.11.0+cu128 torchvision==0.26.0+cu128 torchaudio==2.11.0+cu128)
[ -x "$V/bin/python" ] || uv venv --python 3.12 "$V"
uv pip install --python "$V/bin/python" --index-url "$PIP_INDEX" --find-links "$TORCH_FIND_LINKS" "${TORCH[@]}"
uv pip install --python "$V/bin/python" --index-url "$PIP_INDEX" --extra-index-url "$NVIDIA_INDEX" \
	--find-links "$TORCH_FIND_LINKS" --index-strategy unsafe-best-match --prerelease allow \
	--override <(printf '%s\n' "${TORCH[@]}") \
	"isaaclab[isaacsim]==3.0.0rc1"
# The services' own dependencies: the env server runs from the services tree on PYTHONPATH, not installed here.
uv pip install --python "$V/bin/python" --index-url "$PIP_INDEX" --override <(printf '%s\n' "${TORCH[@]}") \
	scipy PyYAML
# Isaac Lab imports only under a running Kit app: located here, imported by the env server.
"$V/bin/python" - <<'PY'
import importlib.util

import gymnasium
import torch

missing = [m for m in ("isaaclab", "isaaclab_tasks", "isaacsim") if importlib.util.find_spec(m) is None]
if missing:
    raise SystemExit(f"not installed: {', '.join(missing)}")
print("torch", torch.__version__, torch.cuda.get_arch_list(), "gymnasium", gymnasium.__version__)
PY
echo "PI_EMBODIED_ISAACLAB_PYTHON=$V/bin/python"
