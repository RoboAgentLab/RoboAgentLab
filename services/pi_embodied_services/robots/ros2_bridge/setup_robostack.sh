#!/usr/bin/env bash
# The ROS 2 graph the ROS 2 bridge's turtlesim profile drives (env/ros2-bridge): turtlesim and rosbridge_server from
# RoboStack (ROS 2 Jazzy as conda packages: no system ROS, no root), in a pixi workspace of its own.
#
#   setup_robostack.sh install    create the workspace and install ros-jazzy-turtlesim and ros-jazzy-rosbridge-server,
#                                 with ros-jazzy-ros2run and ros-jazzy-ros2launch: the ros2 CLI those two pull in
#                                 has no run or launch verb of its own
#   setup_robostack.sh start      run turtlesim_node (headless) and rosbridge's websocket on 127.0.0.1:9090 until
#                                 one of them exits; Ctrl-C stops both
#
# The workspace is ROS2_BRIDGE_WORKSPACE, default <weights dir>/ros2-bridge/robostack-jazzy, the weights dir being
# PI_EMBODIED_WEIGHTS (default ~/.cache/pi-embodied). pixi must be on PATH. The channels are robostack-jazzy and
# conda-forge by name, which pixi resolves against its own default; ROS2_BRIDGE_CONDA_MIRROR, a conda mirror's base
# URL, takes both from it instead (<mirror>/robostack-jazzy, <mirror>/conda-forge). The channels are written when
# the workspace is created: to change them, remove the workspace and install again. ROS2_BRIDGE_ADDRESS and
# ROS2_BRIDGE_PORT (default 127.0.0.1 and 9090) are where rosbridge listens; the env server's --rosbridge names
# the same place. `start` sets ROS_HOME, unless it is set, to <workspace>/ros-home, so that ROS writes its logs there
# rather than in ~/.ros. It sets ROS_AUTOMATIC_DISCOVERY_RANGE, unless it is set, to LOCALHOST (Jazzy's replacement for
# ROS_LOCALHOST_ONLY), so that DDS discovery stays on this host: ROS graphs on other hosts of the network, all in
# domain 0 unless ROS_DOMAIN_ID says otherwise, neither join this graph nor see it.
set -euo pipefail

die() { echo "setup_robostack.sh: $*" >&2; exit 1; }

cmd=${1:-}
weights=${PI_EMBODIED_WEIGHTS:-$HOME/.cache/pi-embodied}
WS=${ROS2_BRIDGE_WORKSPACE:-$weights/ros2-bridge/robostack-jazzy}
ADDRESS=${ROS2_BRIDGE_ADDRESS:-127.0.0.1}
PORT=${ROS2_BRIDGE_PORT:-9090}
PACKAGES=(ros-jazzy-turtlesim ros-jazzy-rosbridge-server ros-jazzy-ros2run ros-jazzy-ros2launch)
mirror=${ROS2_BRIDGE_CONDA_MIRROR:-}
mirror=${mirror%/}
CHANNELS=(robostack-jazzy conda-forge)
if [ -n "$mirror" ]; then
	CHANNELS=("$mirror/robostack-jazzy" "$mirror/conda-forge")
fi

case $cmd in install | start) ;; *) sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//' >&2; exit 2 ;; esac
command -v pixi >/dev/null || die "pixi is not on PATH: install pixi first (the workspace is a pixi project)"
# The platform's files never go under pi's own directory.
case $WS in "$HOME/.pi" | "$HOME/.pi/"*) die "the workspace must not be under ~/.pi (set ROS2_BRIDGE_WORKSPACE)" ;; esac
manifest=$WS/pixi.toml

if [ "$cmd" = install ]; then
	if [ ! -f "$manifest" ]; then
		channels=()
		for c in "${CHANNELS[@]}"; do channels+=(--channel "$c"); done
		mkdir -p "$WS"
		pixi init "${channels[@]}" "$WS"
	fi
	pixi add --manifest-path "$manifest" "${PACKAGES[@]}"
	pixi install --manifest-path "$manifest"
	echo "installed in $WS; start the graph with: $0 start"
	exit 0
fi

[ -f "$manifest" ] || die "no workspace at $WS: run $0 install first"
# ROS writes its logs under ROS_HOME, which would be ~/.ros, outside the workspace. Discovery stays on this host, so
# that no graph elsewhere on the network joins this one. A value the caller set wins over either default.
export ROS_HOME=${ROS_HOME:-$WS/ros-home}
export ROS_AUTOMATIC_DISCOVERY_RANGE=${ROS_AUTOMATIC_DISCOVERY_RANGE:-LOCALHOST}
mkdir -p "$ROS_HOME"
# Each in a process group of its own (job control), so a stop reaches the nodes that pixi and ros2 launch start
# under them.
set -m
# turtlesim draws its arena in a Qt window: the offscreen platform renders it nowhere, so a host without a
# display runs it.
env QT_QPA_PLATFORM=offscreen pixi run --manifest-path "$manifest" ros2 run turtlesim turtlesim_node &
sim=$!
pixi run --manifest-path "$manifest" ros2 launch rosbridge_server rosbridge_websocket_launch.xml \
	"address:=$ADDRESS" "port:=$PORT" &
bridge=$!
stop() {
	trap - EXIT
	kill -TERM -- "-$sim" "-$bridge" 2>/dev/null || true
	wait 2>/dev/null || true
}
trap stop EXIT
trap 'exit 130' INT TERM
echo "turtlesim (pid $sim) and rosbridge on ws://$ADDRESS:$PORT (pid $bridge); Ctrl-C stops both"
# Until one of them exits. The pause is waited for rather than run in the foreground, so a Ctrl-C reaches this
# script's traps at once (and macOS's bash 3.2 has no wait -n).
while kill -0 "$sim" 2>/dev/null && kill -0 "$bridge" 2>/dev/null; do
	sleep 1 &
	wait $! || true
done
kill -0 "$sim" 2>/dev/null || die "turtlesim_node exited; stopping rosbridge"
die "rosbridge exited; stopping turtlesim_node"
