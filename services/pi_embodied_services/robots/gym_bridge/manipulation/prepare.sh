#!/bin/bash
# Build only the selected OXS environments. Reuse git objects, never a mutable checkout.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root="${OXS_SCENE_ROOT:-$HOME/workspace/open-x-simulation-scene}"
if [ ! -x "$root/tools/local_run.sh" ]; then
  echo 'Set OXS_SCENE_ROOT to your Mac OXS installation.' >&2
  exit 1
fi
cd "$root"
for requested in "$@"; do
  if ! cut -f1 "$here/env/revisions.tsv" | grep -Fxq -- "$requested"; then
    echo "Unknown OXS work: $requested" >&2
    exit 2
  fi
done
while read -r slug version repo revision; do
  if [ "$#" -gt 0 ] && [[ " $* " != *" $slug "* ]]; then continue; fi
  echo "Preparing $slug"
  tools/local_run.sh _ral-manipulation nice -n 15 env UV_CONCURRENT_DOWNLOADS=2 UV_CONCURRENT_INSTALLS=1 UV_CONCURRENT_BUILDS=1 /bin/bash -eu -o pipefail -c '
    name=$1; lock=$2; version=$3; repo=$4; revision=$5; folder=envs/$name
    digest=$(shasum -a 256 "$lock" | cut -d " " -f1)
    if [ ! -x "$folder/bin/python" ]; then uv venv --python "$version" "$folder"; fi
    if [ "$revision" != - ] && [ ! -f "$folder/src/$revision/.pinned" ]; then
      mkdir -p "$folder/src"
      tmp=$(mktemp -d "$TMPDIR/ral-src.XXXXXXXX")
      gitdir=../$name/src
      if ! git -C "$gitdir" cat-file -e "$revision^{commit}" 2>/dev/null; then
        gitdir=$tmp/git
        git init --quiet "$gitdir"
        git -C "$gitdir" fetch --quiet --depth=1 "https://github.com/$repo.git" "$revision"
      fi
      mkdir "$tmp/tree"
      git -C "$gitdir" archive "$revision" | tar -xf - -C "$tmp/tree"
      echo "$revision" > "$tmp/tree/.pinned"
      mv "$tmp/tree" "$folder/src/$revision"
      rm -rf -- "$tmp"
    fi
    ready=$(cat "$folder/.ready" 2>/dev/null || :)
    assets_ok() {
      if [ "$name" = duobench ]; then
        grep -Fxq "rcs-core==$(cat "$HOME/.rcs/assets/.version" 2>/dev/null || :)" "$lock" &&
          grep -Fxq "duobench==$(cat "$HOME/.duobench/assets/.version" 2>/dev/null || :)" "$lock"
      fi
    }
    if [ "$ready" = "$digest $version $revision" ]; then
      if assets_ok; then exit 0; fi
    fi
    if [ "$ready" != "$digest $version $revision" ]; then
      install_runtime() { uv pip install -q --no-deps --python "$folder/bin/python" -r "$lock" "$@"; }
      install_runtime --offline || install_runtime
    fi
    if [ "$name" = so101-nexus ]; then
      uv pip install -q --no-deps --python "$folder/bin/python" "$folder/src/$revision"
    fi
    # Fetch pinned RCS and DuoBench assets here, before the RPC startup
    # deadline. Importing the package invokes its own versioned installer.
    if ! assets_ok; then
      "$folder/bin/python" -B -c "import duobench"
      assets_ok
    fi
    echo "$digest $version $revision" > "$folder/.ready"
  ' env "$slug" "$here/env/$slug.txt" "$version" "$repo" "$revision" </dev/null
done < "$here/env/revisions.tsv"

# Replay and pi share the same video encoder, outside the simulators' interpreters.
if [ "$#" -eq 0 ]; then
  tools/local_run.sh _ral-manipulation /bin/bash -eu -o pipefail -c '
    if [ ! -x media/bin/ffmpeg ] || [ ! -d media/imageio_ffmpeg-0.6.0.dist-info ]; then
      opts=(--no-deps --target media --python envs/panda-mujoco-gym/bin/python imageio-ffmpeg==0.6.0)
      uv pip install --offline "${opts[@]}" || uv pip install "${opts[@]}"
      mkdir -p media/bin
      cd media/bin
      test ! -e ffmpeg || test -L ffmpeg
      ln -sfn ../imageio_ffmpeg/binaries/ffmpeg-macos-* ffmpeg
      ./ffmpeg -version >/dev/null
    fi
  '
fi
