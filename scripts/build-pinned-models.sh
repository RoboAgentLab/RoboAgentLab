#!/usr/bin/env bash
# Fork: build with the model data of upstream's pinned catalog revision (nix/model-catalog.json) instead of the live
# catalog, so a model a provider adds or retires between two commits cannot change the build. The pin moves only with
# an upstream sync. If the pin is older than the source (upstream publishes a revision after main has used a new
# provider or model type), the pinned build fails and this falls back to the live catalog, with a warning.
set -euo pipefail
cd "$(dirname "$0")/.."

revision=$(node -p 'JSON.parse(require("fs").readFileSync("nix/model-catalog.json","utf8")).revision')
case "$revision" in
	sha256-*) ;;
	*) echo "build-pinned-models: unexpected revision in nix/model-catalog.json: $revision" >&2; exit 1 ;;
esac
expected=${revision#sha256-}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
catalog="$tmp/models.all.json"

sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }

pinned() {
	curl -fsSL --retry 3 --max-time 120 -o "$catalog" \
		"https://pi.dev/api/models/revisions/${revision}?types=chat,image,classifier" || return 1
	actual=$(sha256 "$catalog")
	if [ "$actual" != "$expected" ]; then
		echo "build-pinned-models: catalog hash $actual does not match the pin $expected" >&2
		return 1
	fi
	node packages/ai/scripts/hydrate-model-catalog.ts "$catalog" && npm run build:offline
}

if pinned; then
	echo "build-pinned-models: built with catalog revision $revision"
else
	echo "::warning::The pinned model catalog ($revision) did not build; building from the live catalog instead."
	npm run build
fi
