#!/bin/bash
# One loopback-only MuJoCo workspace. Reopening this command preserves a running episode.
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../../../../.."
port=${RAL_DEXTERITY_PORT:-18745}
case "$port" in
  ''|*[!0-9]*|0*) echo "Invalid RAL_DEXTERITY_PORT" >&2; exit 2 ;;
esac
if (( port < 1024 || port > 65535 )); then echo "Invalid RAL_DEXTERITY_PORT" >&2; exit 2; fi
url=http://127.0.0.1:$port
case "${1:-}" in
  ""|--no-open|--prepare|--check) ;;
  *) echo "Usage: $0 [--no-open|--prepare|--check]" >&2; exit 2 ;;
esac

if [[ "${1:-}" != --prepare && "${1:-}" != --check ]] && result=$(curl --noproxy '*' -sS --max-time 6 "$url/health" 2>/dev/null); then
  if [[ "$result" != ral-d01-v1 ]]; then echo "Port $port is in use." >&2; exit 1; fi
  echo "RoboAgentLab · Sharpa D01-S   $url/"
  if [[ -z "${1:-}" ]]; then /usr/bin/open "$url/"; fi
  exit 0
fi

cache=${RAL_DEXTERITY_CACHE:-"$HOME/Library/Caches/RoboAgentLab/dexterity"}
export RAL_DEXTERITY_CACHE="$cache" PYTHONPATH="$PWD/services" PYTHONNOUSERSITE=1
service=pi_embodied_services.robots.gym_bridge.dexterity
req=services/pi_embodied_services/robots/gym_bridge/dexterity/requirements.txt
py=$cache/py/bin/python
mkdir -p "$cache"
if [[ ! -x "$py" ]] || ! cmp -s "$cache/installed.txt" "$req" || ! "$py" -c 'import mujoco, numpy, PIL, imageio_ffmpeg, pxr' >/dev/null 2>&1; then
  if ! command -v uv >/dev/null; then echo "Install uv to create the local Python environment." >&2; exit 1; fi
  if [[ ! -x "$py" ]]; then uv venv --python 3.11 "$cache/py"; fi
  uv pip install --python "$py" --only-binary :all: -r "$req"
  cp "$req" "$cache/installed.txt"
fi
if [[ ! -d "$cache/assets-v2" ]] && ! git lfs version >/dev/null 2>&1; then
  echo "Install Git LFS to retrieve the Sharpa meshes." >&2
  exit 1
fi
"$py" -m "$service.assets"
if [[ "${1:-}" == --check ]]; then exec "$py" -m "$service.check"; fi
if [[ "${1:-}" == --prepare ]]; then exit 0; fi
args=(--port "$port")
if [[ -n "${RAL_DEXTERITY_RUNS:-}" ]]; then args+=(--runs "$RAL_DEXTERITY_RUNS"); fi
if [[ -z "${1:-}" ]]; then args+=(--open); fi
exec "$py" -u -m "$service.studio" "${args[@]}"
