#!/usr/bin/env bash
# Install the pi-embodied services for one robot: a venv with the matching pyproject extra, the
# robot's assets, and (with --weights) its model checkpoints. Idempotent: an existing venv, an
# applied patch or a complete download is kept. Prints every command it runs; stops at the first
# failure.
#
#   services/setup.sh <target> [--venv DIR] [--weights] [--weights-dir DIR] [--no-assets] [--dry-run]
#
# Targets (the extra, the Python, and what else it fetches):
#   libero          [libero] py3.11, LIBERO scene assets (RLinf/LIBERO-PRO-assets, ~430 MB, pinned and
#                   checked file by file; robots/libero/assets.py)   --weights: Pi0.5 LIBERO SFT, SAM3 (gated)
#   libero-pro      [libero-pro] py3.11, LIBERO-PRO assets (patched downloader), linked for standard LIBERO
#                   too   --weights: as libero
#   libero-plus     [libero-plus] py3.11, LIBERO-plus assets (~6.4 GB zip, 9.5 GB unpacked; needs system
#                   ImageMagick, e.g. apt install libmagickwand-6.q16-6)   --weights: as libero
#   robocasa        [robocasa] py3.10, kitchen assets (~10 GB, robocasa-download-assets)   --weights: RLDX-1-FT-RC365 + RLDX-1-VLM
#   robotwin        [robotwin] py3.11, RoboTwin assets   --weights: LingBot-VLA RoboTwin EEF
#   maniskill       [maniskill] py3.11, real2sim rigs (robots/maniskill/fetch_real2sim.sh)
#   robosuite       [robosuite] py3.11 (robosuite 1.5, CaP-X tasks; its own venv: LIBERO needs 1.4)
#   metaworld       [metaworld] py3.11 (Metaworld MT50, no assets; MuJoCo renders through EGL)
#                   --weights: Pi0.5 MetaWorld SFT and its server's dependencies ([metaworld-vla], the VLA alone;
#                   on sm_120 install torch==2.7.1+cu128 into the venv afterwards)
#   genesis         [genesis] py3.11 (Genesis 1.4, OpenETA's Franka cube_pick, no assets; wants torch>=2.8,
#                   on sm_120 install a cu128 torch into the venv first)
#   manipulation    macOS GUI profiles with separate OXS Scene environments and an optional local planner
#   gym-bridge      [gym-bridge] py3.11 (gymnasium with classic-control and MuJoCo; install the environment's own
#                   package into the venv, or point python.gym_bridge / PI_EMBODIED_GYM_PYTHON at its Python)
#   isaaclab        Isaac Sim 6.1 venv with Isaac Lab 3.0 and its tasks for the gym bridge's --gym-backend isaaclab
#                   (robots/gym_bridge/install_isaaclab.sh)
#   nav-sim         [nav-sim] py3.11 (AI2-THOR 5.0 for the navigation robot; its Unity build, about 1 GB, is
#                   downloaded at the first start and renders through Vulkan on Linux)
#   ros2-bridge     [ros2-bridge] py3.11 (websockets, for the ROS 2 bridge's rosbridge client), and unless --no-assets
#                   the ROS 2 graph its turtlesim profile drives: turtlesim and rosbridge_server from RoboStack in a
#                   pixi workspace under the weights dir (needs pixi; robots/ros2_bridge/setup_robostack.sh)
#   robolab         Isaac Sim 6.1 venv + patched RoboLab (robots/robolab/install_isaac61.sh)
#   robodojo        Isaac Sim 6.1 venv + patched RoboDojo + its cuRobo v2 fork (robots/robodojo/install_isaac61.sh);
#                   Assets/ (~41 GB) under the weights dir unless --no-assets
#   humanclaw       HumanCLAW venv (py3.10, torch 2.6 cu124 + its constraints; HUMANCLAW_TORCH on sm_120), patched
#                   Habitat-Sim, paper_fullval_v1 weights, HSSD val41 (gated; robots/humanclaw/install.sh)
#   behavior        Isaac Sim 6.1 venv + patched OmniGibson 3.9 + its cuRobo from a BEHAVIOR-1K checkout
#                   (robots/behavior/install_isaac61.sh; B1K_STACK=isaac51 for OmniGibson's own Isaac Sim 5.1 stack, install.sh)
#                   --weights: Pi0.5 BEHAVIOR-1K (the VLA alone; its server runs from a venv with RLinf, see the robot's serve.sh)
#   franka          [franka,sam3] py3.11 (real arm; RLinf controller stack and Ray on the box)
#   franka-polymetis [franka-polymetis] py3.10 (real arm on a Polymetis NUC)
#   dual-franka     [franka,sam3] py3.11 (two real arms)
#   piper           [piper] system python with --system-site-packages (source ROS Noetic first)
#   ur5e            [ur5e] py3.11 (real arm: ur_rtde, RealSense / webcam / RTSP cameras)
#   finetuned       Show-Harness adapter + base model (finetuned/download.py; FT_ADAPTER, default qwen3_5_2b_sim)
#   llamafactory    LLaMA-Factory training venv (finetuned/setup_llamafactory.sh)
#   flywheel        [flywheel] py3.11, lerobot 0.4 (LeRobot v3.0) for /flywheel-export; its own venv: pass
#                   pi --flywheel-python <venv>/bin/python (lerobot 0.3 writes v2.1, which the export refuses)
#   lerobot-policy  [lerobot-policy] py3.12, lerobot 0.7 for --lerobot-policy (exec/policy) with gym-pusht and
#                   gym-aloha; checks that its torch sees the GPU (on a CUDA 12.8 driver install
#                   torch==2.11.0 torchvision==0.26.0 from the cu128 index into the venv first)
#   rl-train        [rl-sb3,rl-rsl,rl-onnx] py3.11, Stable-Baselines3 and rsl_rl for the training job's --trainer
#                   (rl/train.py) and the policies of --rl-policy; exported as PI_EMBODIED_RL_PYTHON
#   asr             [asr] py3.11, faster-whisper >= 1.2.1 (earlier releases fail at import in a fresh venv) for pi's
#                   --listen (components/asr_server.py); its own venv, exported as PI_EMBODIED_ASR_PYTHON for
#                   --serve-models asr (or name it as python.asr; only the robots that start their model servers
#                   have --serve-models, the others attach to a server started by hand through services.asr); the
#                   model is fetched from the Hugging Face Hub when the server first starts
#   embed           [embed] py3.11, torch and transformers for pi's --retrieval dense | hybrid
#                   (components/embed_server.py); its own venv, exported as PI_EMBODIED_EMBED_PYTHON for
#                   --serve-models embed (or name it as python.embed); the model is fetched from the Hugging Face
#                   Hub when the server first starts (EMBED_MODEL names a folder instead)
#   detector        [detector] py3.11, torch and transformers for pi's --detector grounding-dino | owlv2
#                   (components/detector_server.py); its own venv, exported as PI_EMBODIED_DETECTOR_PYTHON for
#                   --serve-models detector (or name it as python.detector); the model is fetched from the Hugging
#                   Face Hub when the server first starts (DETECTOR_MODEL names a folder instead)
#   graspnet1b      [graspnet1b] py3.11, graspnet-baseline + GSNet with their CUDA ops and MinkowskiEngine
#                   (components/graspnet1b_install.sh; needs nvcc and libopenblas-dev; on sm_120 install a
#                   cu128 torch into the venv first)   --weights: GSNet and graspnet-baseline checkpoints
#   real2sim        [real2sim] py3.12: scenes made from recordings (scenes/real2sim; packages/embodied/src/scripts/real2sim.mjs)
#                   on the CPU, exported as PI_EMBODIED_REAL2SIM_PYTHON. It asks SAM 3 and SAM 3D Objects as services, from
#                   venvs of their own ([sam3]; the target sam3d)
#   sam3d           [real2sim] py3.10 and SAM 3D Objects with a torch 2.6 for CUDA 12.4 (components/sam3d_install.sh; needs
#                   nvcc: PyTorch3D and nvdiffrast are compiled; SAM License and NVIDIA's non-commercial one) for
#                   components/sam3d_server.py; scenes/real2sim run from this venv draws on the GPU (--device cuda)
#                   --weights: facebook/sam-3d-objects (gated, 12 GB, from huggingface.co alone: refused with another HF_ENDPOINT)
#
# Defaults: --venv services/.venv-<target>, --weights-dir $PI_EMBODIED_WEIGHTS (default
# ~/.cache/pi-embodied), assets under the same directory; relative paths are taken from the current
# directory and written out absolute. Downloads honour HF_ENDPOINT (e.g.
# https://hf-mirror.com) and HF_TOKEN, and pip/uv honour UV_INDEX_URL / PIP_INDEX_URL. --dry-run
# prints the commands without running them. The environment the robot reads is written to
# <venv>/pi-embodied.env (source it before pi / serve.sh / eval.sh) as soon as the venv is installed,
# and again at the end with what the later steps add; then the preflight command is printed. A failed
# step leaves the venv's own pi-embodied.env; rerunning the same command resumes.
set -euo pipefail

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }
die() { echo "setup.sh: $*" >&2; exit 1; }

SERVICES=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PKG=$(cd "$SERVICES/../packages/embodied" 2>/dev/null && pwd || true)
target=""
venv=""
weights=false
assets=true
dry=false
wdir=${PI_EMBODIED_WEIGHTS:-$HOME/.cache/pi-embodied}
while [ $# -gt 0 ]; do
	case $1 in
	--venv) venv=${2:?--venv DIR}; shift ;;
	--venv=*) venv=${1#*=} ;;
	--weights) weights=true ;;
	--weights-dir) wdir=${2:?--weights-dir DIR}; shift ;;
	--weights-dir=*) wdir=${1#*=} ;;
	--no-assets) assets=false ;;
	--dry-run) dry=true ;;
	-h | --help) usage; exit 0 ;;
	-*) die "unknown option $1 (see --help)" ;;
	*) [ -z "$target" ] || die "one target only, got $target and $1"; target=$1 ;;
	esac
	shift
done
[ -n "$target" ] || { usage >&2; exit 2; }

# The extra, the Python version ("system" = the host python3 with its site packages).
case $target in
libero | libero-pro | libero-plus) extra=$target py=3.11 ;;
robocasa) extra=robocasa py=3.10 ;;
robotwin) extra=robotwin py=3.11 ;;
maniskill) extra=maniskill py=3.11 ;;
metaworld) extra=metaworld py=3.11 ;;
genesis) extra=genesis py=3.11 ;;
gym-bridge) extra=gym-bridge py=3.11 ;;
nav-sim) extra=nav-sim py=3.11 ;;
ros2-bridge) extra=ros2-bridge py=3.11 ;;
robosuite) extra=robosuite py=3.11 ;;
graspnet1b) extra=graspnet1b py=3.11 ;;
flywheel) extra=flywheel py=3.11 ;;
asr) extra=asr py=3.11 ;;
embed) extra=embed py=3.11 ;;
detector) extra=detector py=3.11 ;;
lerobot-policy) extra=lerobot-policy py=3.12 ;;
real2sim) extra=real2sim py=3.12 ;;
sam3d) extra=real2sim py=3.10 ;;
rl-train) extra=rl-sb3,rl-rsl,rl-onnx py=3.11 ;;
franka | dual-franka) extra=franka,sam3 py=3.11 ;;
franka-polymetis) extra=franka-polymetis py=3.10 ;;
piper) extra=piper py=system ;;
ur5e) extra=ur5e py=3.11 ;;
manipulation | isaaclab | robolab | robodojo | behavior | finetuned | llamafactory | humanclaw) extra="" py="" ;;
*) die "unknown target '$target' (see --help)" ;;
esac
# pi-embodied.env is sourced from any directory: every path in it is absolute.
abspath() {
	case $1 in
	/*) printf '%s' "$1" ;;
	"~" | "~/"*) printf '%s%s' "$HOME" "${1#\~}" ;;
	*) printf '%s/%s' "$PWD" "${1#./}" ;;
	esac
}
venv=$(abspath "${venv:-$SERVICES/.venv-$target}")
wdir=$(abspath "$wdir")
PY=$venv/bin/python
ENV_LINES=()

# run CMD...: print it, then run it unless --dry-run.
run() {
	printf '+'
	printf ' %q' "$@"
	printf '\n'
	$dry || "$@"
}
note() { echo "== $*"; }
export_env() { ENV_LINES+=("export $1=$(printf '%q' "$2")"); }
# env_lines: the steps' lines, then the venv's own.
env_lines() {
	[ ${#ENV_LINES[@]} -eq 0 ] || printf '%s\n' "${ENV_LINES[@]}"
	case $target in finetuned | llamafactory | graspnet1b | flywheel | lerobot-policy | rl-train | asr | embed | detector | real2sim | sam3d) ;; *) printf 'export PI_EMBODIED_PYTHON=%q\n' "$PY" ;; esac
	printf 'export PI_EMBODIED_SERVICES=%q\n' "$SERVICES"
}
venv_ready=false
write_env() {
	$dry || [ ! -d "$venv" ] || env_lines >"$venv/pi-embodied.env"
}
on_exit() {
	local rc=$?
	if [ $rc -ne 0 ] && $venv_ready; then
		echo "setup.sh: $target stopped (exit $rc) after its venv was installed: $venv/pi-embodied.env holds the venv's environment but not the failed step's. Fix the cause above and rerun the same command to resume (the venv and finished downloads are kept)." >&2
	fi
}
trap on_exit EXIT

make_venv() {
	if [ -x "$PY" ]; then
		note "venv $venv exists ($("$PY" -V 2>&1))"
		return
	fi
	local site=()
	if [ "$py" = system ]; then
		site=(--system-site-packages)
		py=$(command -v python3) || die "python3 not found"
	fi
	if command -v uv >/dev/null; then
		run uv venv ${site[@]+"${site[@]}"} --python "$py" "$venv"
	else
		local exe=$py
		[ "$py" = "${py#/}" ] && exe=python$py
		command -v "$exe" >/dev/null || die "no uv and no $exe: install uv (https://docs.astral.sh/uv/) or Python $py"
		run "$exe" -m venv ${site[@]+"${site[@]}"} "$venv"
		run "$venv/bin/python" -m pip install -U pip
	fi
}

pip_install() {
	if command -v uv >/dev/null; then
		run uv pip install --python "$PY" "$@"
	else
		run "$PY" -m pip install "$@"
	fi
}

# hf_get REPO REV DIR [FILE...] [--repo-type TYPE]: a Hugging Face snapshot (or some files of it) into DIR
# (DIR "-" = the HF cache). huggingface_hub reads HF_ENDPOINT and HF_TOKEN itself. Through its Python API
# (hf_get.py beside this script), not the `hf` CLI: in the BEHAVIOR-1K venv the CLI exits 1 after a complete download
# (Isaac Sim pins click 8.1.7, huggingface_hub needs typer >= 0.20, and the two do not fit).
hf_get() {
	local repo=$1 rev=$2 dir=$3
	shift 3
	if ! $dry && ! "$PY" -c 'import huggingface_hub' 2>/dev/null; then
		pip_install "huggingface_hub>=0.34"
	fi
	run "$PY" "$SERVICES/hf_get.py" "$repo" "$rev" "$dir" "$@" ||
		die "download of $repo failed (gated repos need HF_TOKEN and an accepted license; set HF_ENDPOINT for a mirror)"
}

libero_weights() {
	local pi05=$wdir/RLinf-Pi05-LIBERO-130-fullshot-SFT sam3=$wdir/sam3
	hf_get RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT 6222623f635769bfc73c9472e29fab9b7fd8e027 "$pi05"
	hf_get facebook/sam3 3c879f39826c281e95690f02c7821c4de09afae7 "$sam3" sam3.pt
	export_env PI05_CHECKPOINT_PATH "$pi05"
	export_env SAM3_CHECKPOINT_PATH "$sam3/sam3.pt"
}

# LIBERO-PRO's downloader reports a partial snapshot as ready; the patch verifies every file first.
liberopro_assets() {
	local patch=$SERVICES/pi_embodied_services/robots/libero/liberopro-verify-assets.patch site
	if $dry; then
		note "patch the installed liberopro downloader with $patch"
	else
		site=$("$PY" -c 'import liberopro, os; print(os.path.dirname(os.path.dirname(liberopro.__file__)))') ||
			die "liberopro is not importable from $PY"
		if grep -q _verify_complete "$site/liberopro/liberopro/utils/download_utils.py"; then
			note "liberopro downloader already verifies downloads"
		else
			run patch -p1 -d "$site" -i "$patch"
		fi
	fi
	run "$venv/bin/liberopro-download-assets" --skip-existing
	# Standard LIBERO (--libero-type standard) reads the same scenes from its own package directory.
	run "$PY" -m pi_embodied_services.robots.libero.assets --from-package liberopro.liberopro
}

# Standard LIBERO reads every scene from its package's libero/libero/assets, which the [libero]
# install does not ship: link it to RLinf/LIBERO-PRO-assets, pinned and checked against the Hub's file
# list before it is linked (a cached partial snapshot is never trusted).
libero_assets() {
	$dry || "$PY" -c 'import huggingface_hub' 2>/dev/null || pip_install "huggingface_hub>=0.34"
	run "$PY" -m pi_embodied_services.robots.libero.assets ||
		die "the LIBERO scene assets are not complete (above: why; where a mirror keeps answering 429, unset HF_ENDPOINT to fetch from huggingface.co, through a proxy if needed)"
}

# liberoplus-download-assets rejects the published assets.zip (its tree sits under a deep build path,
# not at the archive root), so fetch and unpack it here and link the package to it. The 6.4 GB zip is
# checked against the sha256 of the pinned revision and deleted after the unpack; the sha256 stays
# in <dir>/assets.zip.sha256. The package imports Wand, which needs the system ImageMagick library.
liberoplus_assets() {
	local dir=$wdir/liberoplus-assets
	if [ -d "$dir/scenes" ]; then
		note "LIBERO-plus assets present in $dir"
	else
		hf_get Sylvest/LIBERO-plus dd2bd61b7d9a6fef1abc52d606e983b41886a149 "$wdir/liberoplus-zip" assets.zip --repo-type dataset
		run "$PY" -c 'import hashlib, os, shutil, sys, zipfile
z, d, want = sys.argv[1:]
h = hashlib.sha256()
with open(z, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 24), b""):
        h.update(chunk)
if h.hexdigest() != want:
    sys.exit(f"{z}: sha256 {h.hexdigest()}, expected {want}")
t = d + ".tmp"
shutil.rmtree(t, True)
zipfile.ZipFile(z).extractall(t)
os.replace(next(r for r, ds, _ in os.walk(t) if "scenes" in ds), d)
shutil.rmtree(t)
with open(os.path.join(d, "assets.zip.sha256"), "w") as f:
    f.write(f"{want}  assets.zip ({os.path.getsize(z)} bytes, Sylvest/LIBERO-plus dd2bd61b)\n")
shutil.rmtree(os.path.dirname(z))' "$wdir/liberoplus-zip/assets.zip" "$dir" \
			96764a4bfbdaea98d4411598caeab235458318fe0f549611b93d1a323027b3cf
	fi
	run "$venv/bin/liberoplus-download-assets" --link "$dir"
	$dry || "$PY" -c 'import wand.image' 2>/dev/null ||
		die "Wand cannot load ImageMagick: install it (Debian/Ubuntu: apt install libmagickwand-6.q16-6)"
}

note "target $target, services $SERVICES, venv $venv$($dry && echo ' (dry run)')"
case $target in
manipulation)
	# The selected profile always runs under OXS. The common shell environment
	# names a default Python for pi utilities and the pinned video encoder.
	[ -n "$PKG" ] || die "run this target from a RoboAgentLab checkout"
	root=$(abspath "${OXS_SCENE_ROOT:-$HOME/workspace/open-x-simulation-scene}")
	run env OXS_SCENE_ROOT="$root" bash "$PKG/src/robots/manipulation/run.sh" --prepare
	run mkdir -p "$venv"
	PY=$root/local/_ral-manipulation/envs/panda-mujoco-gym/bin/python
	export_env OXS_SCENE_ROOT "$root"
	export_env PI_EMBODIED_MANIPULATION_PYTHON "$PY"
	ENV_LINES+=("export PATH=$(printf '%q' "$root/local/_ral-manipulation/media/bin"):\$PATH")
	;;
humanclaw)
	root=${HUMANCLAW_ROOT:-$HOME/HumanCLAW}
	run bash "$SERVICES/pi_embodied_services/robots/humanclaw/install.sh" "$venv" "$root" ${HSSD_ROOT:-}
	export_env HUMANCLAW_PYTHON "$venv/bin/python"
	;;
isaaclab)
	run bash "$SERVICES/pi_embodied_services/robots/gym_bridge/install_isaaclab.sh" "$venv"
	export_env PI_EMBODIED_ISAACLAB_PYTHON "$venv/bin/python"
	export_env OMNI_KIT_ACCEPT_EULA YES
	note "run an Isaac Lab task with: pi -e <gym_bridge> --gym-backend isaaclab --task Isaac-Reach-Franka"
	;;
robolab)
	root=${ROBOLAB_ROOT:-$HOME/RoboLab}
	run bash "$SERVICES/pi_embodied_services/robots/robolab/install_isaac61.sh" "$venv" "$root"
	export_env ROBOLAB_ROOT "$root"
	export_env OMNI_KIT_ACCEPT_EULA YES
	;;
robodojo)
	root=${ROBODOJO_ROOT:-$HOME/RoboDojo}
	adir=""
	if $assets; then adir=$wdir/robodojo-assets; fi
	run bash "$SERVICES/pi_embodied_services/robots/robodojo/install_isaac61.sh" "$venv" "$root" $adir
	export_env ROBODOJO_ROOT "$root"
	export_env OMNI_KIT_ACCEPT_EULA YES
	;;
behavior)
	root=${BEHAVIOR_1K_ROOT:-$HOME/BEHAVIOR-1K}
	b1k=install_isaac61.sh
	[ "${B1K_STACK:-isaac61}" = isaac51 ] && b1k=install.sh
	run bash "$SERVICES/pi_embodied_services/robots/behavior/$b1k" "$venv" "$root"
	export_env OMNIGIBSON_DATA_PATH "${OMNIGIBSON_DATA_PATH:-$root/datasets}"
	export_env OMNI_KIT_ACCEPT_EULA YES
	# The VLA alone (--vla-alone pi0): RLinf's Pi0.5 BEHAVIOR-1K checkpoint. Its server needs RLinf and openpi,
	# which this venv does not carry: packages/embodied/src/robots/behavior/serve.sh takes another venv's python.
	if $weights; then
		hf_get RLinf/RLinf-Pi05-BEHAVIOR-1K-PT50-CS32 860dc24b6449b4e26596af9ba864aaffb778b59a "$wdir/RLinf-Pi05-BEHAVIOR-1K-PT50-CS32"
		export_env PI05_BEHAVIOR_CHECKPOINT_PATH "$wdir/RLinf-Pi05-BEHAVIOR-1K-PT50-CS32"
	fi
	;;
finetuned)
	command -v python3 >/dev/null || die "python3 not found"
	adapter=${FT_ADAPTER:-qwen3_5_2b_sim}
	(cd "$SERVICES" && run python3 -m pi_embodied_services.finetuned.download --adapter "$adapter" --dest "$wdir")
	note "serve it: MODEL=$wdir/<base> LORA=<name>=$wdir/Show-Harness-VLMs/$adapter VLLM_VENV=<venv with vllm> bash $SERVICES/pi_embodied_services/finetuned/serve.sh"
	;;
llamafactory)
	# The script's defaults are under <checkout>/.local; here its venv sits beside the other venvs and the
	# caches are the user's.
	command -v uv >/dev/null || die "llamafactory needs uv"
	run env LF_VENV="${LF_VENV:-$venv}" UV="${UV:-$(command -v uv)}" \
		UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME/.cache/uv}" UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$HOME/.local/share/uv/python}" \
		WHEELS="${WHEELS:-$wdir/wheels/cu129}" ${CUDA_HOME:+CUDA_HOME="$CUDA_HOME"} \
		bash "$SERVICES/pi_embodied_services/finetuned/setup_llamafactory.sh"
	;;
*)
	make_venv
	constraint=()
	if [ "$target" = robocasa ]; then
		constraint=(--constraint "$SERVICES/pi_embodied_services/robots/robocasa/eval/target50-constraints.txt")
	fi
	pip_install -e "$SERVICES[$extra]" ${constraint[@]+"${constraint[@]}"}
	# Written now so that `source <venv>/pi-embodied.env` works even if an asset or weights step fails.
	if ! $dry; then
		write_env
		venv_ready=true
		note "wrote $venv/pi-embodied.env (the steps below add to it)"
	fi
	case $target in
	libero | libero-pro | libero-plus)
		if $assets; then ${target//-/}_assets; fi
		if $weights; then libero_weights; fi
		;;
	robocasa)
		if $assets; then
			run "$venv/bin/robocasa-download-assets" --assets-path "$wdir/robocasa/assets" \
				--macros-path "$wdir/robocasa/macros_private.py" --skip-existing -y
			export_env ROBOCASA_ASSETS_PATH "$wdir/robocasa/assets"
			export_env ROBOCASA_MACROS_PATH "$wdir/robocasa/macros_private.py"
		fi
		if $weights; then
			hf_get RLWRLD/RLDX-1-FT-RC365 587e9ecdcc5e7184fcc17f58713908edff5af041 "$wdir/RLDX-1-FT-RC365"
			hf_get RLWRLD/RLDX-1-VLM 4b9f870d1287e0d38d7eb1445e6d8c60afe66dd7 -
			export_env RLDX_MODEL_PATH "$wdir/RLDX-1-FT-RC365"
		fi
		export_env ROBOCASA_PYTHON "$PY"
		;;
	robotwin)
		if $assets; then
			if [ -e "$wdir/robotwin-assets/embodiments" ]; then
				note "RoboTwin assets present in $wdir/robotwin-assets"
			else
				run "$venv/bin/robotwin-download-assets" --output "$wdir/robotwin-assets"
			fi
			export_env ROBOTWIN_ASSETS_PATH "$wdir/robotwin-assets"
		fi
		if $weights; then
			hf_get RLinf/LingBot-VLA-RoboTwin-EEF-ckpt1500 e727b46cd220b66981ea4d2fd9ba84adc189e2cc "$wdir/LingBot-VLA-RoboTwin-EEF-ckpt1500"
			export_env LINGBOT_MODEL_PATH "$wdir/LingBot-VLA-RoboTwin-EEF-ckpt1500"
		fi
		;;
	graspnet1b)
		run bash "$SERVICES/pi_embodied_services/components/graspnet1b_install.sh" "$PY" "$wdir/graspnet1b" \
			$($weights && echo --weights)
		export_env GRASPNET_BASELINE_ROOT "$wdir/graspnet1b/src/graspnet-baseline"
		export_env GRASPNESS_ROOT "$wdir/graspnet1b/src/graspness_implementation"
		export_env GRASPNET1B_PYTHON "$PY"
		;;
	real2sim)
		$dry || "$PY" -c 'import coacd, fast_simplification, mujoco' || die "coacd, fast-simplification or mujoco does not import in $venv"
		export_env PI_EMBODIED_REAL2SIM_PYTHON "$PY"
		;;
	sam3d)
		run bash "$SERVICES/pi_embodied_services/components/sam3d_install.sh" "$PY" "$wdir/sam3d" $($weights && echo --weights)
		export_env PI_EMBODIED_SAM3D_PYTHON "$PY"
		export_env PI_EMBODIED_REAL2SIM_PYTHON "$PY"
		export_env SAM3D_ROOT "$wdir/sam3d/src/sam-3d-objects"
		export_env SAM3D_DINOV2 "$wdir/sam3d/src/dinov2"
		export_env SAM3D_CHECKPOINTS "$wdir/sam3d/weights/checkpoints"
		note "serve it: $PY -m pi_embodied_services.components.sam3d_server --port 18930"
		;;
	flywheel)
		# The export writes LeRobot v3.0: a lerobot that writes another codebase version is refused here.
		$dry || "$PY" -c 'from lerobot.datasets.lerobot_dataset import CODEBASE_VERSION as v
assert v == "v3.0", f"lerobot writes {v}, the Flywheel export needs v3.0 (lerobot 0.4)"' ||
			die "the flywheel venv's lerobot does not write LeRobot v3.0"
		export_env PI_EMBODIED_FLYWHEEL_PYTHON "$PY"
		note "export with: pi ... --flywheel-python $PY"
		;;
	maniskill)
		if $assets; then
			run env PYTHON="$PY" bash "$SERVICES/pi_embodied_services/robots/maniskill/fetch_real2sim.sh" "$wdir/RLinf-real2sim"
			export_env RLINF_ROOT "$wdir/RLinf-real2sim"
		fi
		;;
	gym-bridge)
		export_env PI_EMBODIED_GYM_PYTHON "$PY"
		;;
	asr)
		$dry || "$PY" -c 'import faster_whisper' || die "faster-whisper does not import in $venv"
		export_env PI_EMBODIED_ASR_PYTHON "$PY"
		note "serve it: pi ... --listen <spool folder> --serve-models asr (the robots that start their model servers: behavior, genesis, libero, maniskill, metaworld, robocasa, robodojo, robolab, robosuite, robotwin), or by hand for the others (services.asr): $PY -m pi_embodied_services.components.asr_server --port 18900"
		;;
	embed)
		$dry || "$PY" -c 'import torch, transformers' || die "torch or transformers does not import in $venv"
		export_env PI_EMBODIED_EMBED_PYTHON "$PY"
		note "serve it: pi ... --retrieval hybrid --serve-models embed (the robots that start their model servers), or by hand for the others (services.embed): $PY -m pi_embodied_services.components.embed_server --port 18910"
		;;
	detector)
		$dry || "$PY" -c 'import torch, transformers' || die "torch or transformers does not import in $venv"
		export_env PI_EMBODIED_DETECTOR_PYTHON "$PY"
		note "serve it: pi ... --detector grounding-dino --serve-models detector (the robots that start their model servers), or by hand for the others (services.detector): $PY -m pi_embodied_services.components.detector_server --provider grounding-dino --port 18920"
		;;
	nav-sim)
		export_env PI_EMBODIED_NAV_PYTHON "$PY"
		;;
	ros2-bridge)
		# The venv only speaks to rosbridge's websocket; the ROS 2 graph behind it is RoboStack's conda packages, in a
		# pixi workspace of its own. --no-assets leaves it out, for a graph that runs elsewhere.
		robostack=$SERVICES/pi_embodied_services/robots/ros2_bridge/setup_robostack.sh
		if $assets; then
			run env PI_EMBODIED_WEIGHTS="$wdir" bash "$robostack" install
			note "start the graph with: PI_EMBODIED_WEIGHTS=$wdir bash $robostack start"
		fi
		export_env PI_EMBODIED_ROS2_PYTHON "$PY"
		;;
	lerobot-policy)
		# LeRobot's default torch wheel can be built for a newer CUDA than the host's driver: torch then sees no
		# GPU and LeRobot quietly runs every checkpoint on the CPU. Refused here, where another torch can go in.
		if ! $dry && nvidia-smi -L >/dev/null 2>&1 && ! "$PY" -c 'import sys, torch; sys.exit(not torch.cuda.is_available())'; then
			die "torch $("$PY" -c 'import torch; print(torch.__version__)' 2>/dev/null) in $venv sees no GPU (driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)): install a torch built for the driver's CUDA, e.g. uv pip install --python $PY torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128, then rerun"
		fi
		export_env PI_EMBODIED_LEROBOT_PYTHON "$PY"
		note "run a checkpoint with: pi -e <robot> --lerobot-policy <hub id or pretrained_model dir>"
		;;
	rl-train)
		export_env PI_EMBODIED_RL_PYTHON "$PY"
		note "train with: node packages/embodied/src/scripts/rl-train.mjs <dir> --env CartPole-v1 --trainer sb3-ppo"
		;;
	metaworld)
		# The VLA alone (--vla-alone pi0): RLinf's Pi0.5 MetaWorld SFT, served from this venv by
		# packages/embodied/src/robots/metaworld/serve.sh (metaworld pins LIBERO's mujoco, so RLinf fits).
		if $weights; then
			pip_install -e "$SERVICES[metaworld-vla]"
			hf_get RLinf/RLinf-Pi05-MetaWorld-SFT 60b2d0309af8bb087c9e9b250f8c7f9db50c0f8e "$wdir/RLinf-Pi05-MetaWorld-SFT"
			export_env PI05_METAWORLD_CHECKPOINT_PATH "$wdir/RLinf-Pi05-MetaWorld-SFT"
		fi
		;;
	esac
	;;
esac

note "environment for pi, serve.sh and eval.sh:"
env_lines
if ! $dry && [ -d "$venv" ]; then
	write_env
	note "wrote $venv/pi-embodied.env"
fi
case $target in
franka-polymetis) robot=franka ;;
dual-franka) robot=dual_franka ;;
gym-bridge) robot=gym_bridge ;;
nav-sim) robot=nav_sim ;;
ros2-bridge) robot=ros2_bridge ;;
isaaclab) robot="gym_bridge --gym-backend isaaclab" ;;
libero-pro | libero-plus) robot=libero ;;
finetuned | llamafactory | graspnet1b | flywheel | lerobot-policy | rl-train | asr | embed | detector | real2sim | sam3d) robot="" ;;
*) robot=$target ;;
esac
if [ -n "$robot" ] && [ -n "$PKG" ]; then
	note "preflight: source $venv/pi-embodied.env && PI_EMBODIED_PYTHON=$PY PI_EMBODIED_SERVICES=$SERVICES node $PKG/src/infra/check.ts $robot"
	note "in pi with the robot loaded: /robot-check"
fi
