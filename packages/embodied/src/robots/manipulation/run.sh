#!/bin/bash
# One local Pi operator. Reopen a running manual instance without resetting its scene.
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../../../../.."
here=packages/embodied/src/capabilities/manipulation
service=services/pi_embodied_services/robots/gym_bridge/manipulation
port=${RAL_GUI_PORT:-18741}
case "$port" in
  ''|*[!0-9]*) echo 'Invalid RAL_GUI_PORT' >&2; exit 2 ;;
esac
if (( port < 1 || port > 65535 )); then echo 'Invalid RAL_GUI_PORT' >&2; exit 2; fi
export RAL_GUI_PORT="$port"
url=http://127.0.0.1:$port
launch=--open
case "${1:-}" in
  --no-open) launch= ;;
  --prepare) launch=prepare ;;
  '') ;;
  *) echo "Usage: $0 [--no-open|--prepare]" >&2; exit 2 ;;
esac
if ! command -v node >/dev/null || ! node -e 'process.exit(Number(!process.features.typescript))'; then
  echo 'Install a recent Node.js with native TypeScript support first.' >&2; exit 1
fi
if [ "$launch" != prepare ] && catalog=$(curl --noproxy '*' --max-time 4 -sS "$url/catalog" 2>/dev/null); then
  if ! printf '%s' "$catalog" | node -e '
    const data=JSON.parse(require("node:fs").readFileSync(0,"utf8"))
    if(data.app!=="RoboAgentLab" || data.mode!=="manual" || !Array.isArray(data.panels))process.exit(1)
  '; then
    echo "Port $port is already in use." >&2; exit 1
  fi
  echo "RoboAgentLab · Manipulation   $url/gallery"
  if [ -n "$launch" ]; then /usr/bin/open "$url/gallery"; fi
  exit 0
fi
if [ ! -d node_modules/@earendil-works/pi-coding-agent ]; then
  npm ci --no-fund --no-audit --ignore-scripts
fi
export NODE_USE_SYSTEM_CA=1
if [ ! -f packages/coding-agent/dist/cli.js ]; then bash scripts/build-pinned-models.sh; fi
node "$here/cli.ts" --prepare
bash "$service/prepare.sh"
if [ "$launch" = prepare ]; then exit 0; fi
exec node "$here/cli.ts" $launch
