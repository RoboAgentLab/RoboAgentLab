#!/usr/bin/env python3
"""Register the Mac user's loopback socket, or pass it to the existing manual dashboard."""

import ctypes
import os
from pathlib import Path
import plistlib
import shutil
import socket
import subprocess
import sys

HERE = Path(__file__).resolve()
ROOT = HERE.parents[5]
ENTRY = HERE.parents[2] / "capabilities/manipulation/cli.ts"
LABEL = "org.roboagentlab.manipulation"
DOMAIN = f"gui/{os.getuid()}"
PLIST = Path.home() / "Library/LaunchAgents" / f"{LABEL}.plist"
ADDRESS = ("127.0.0.1", 18741)


def serve(node: str) -> None:
    # launchd retains its copy of this socket across idle shutdowns. Rebinding
    # the same port in Node would drop the connection that woke us up.
    libc = ctypes.CDLL(None)
    descriptors = ctypes.POINTER(ctypes.c_int)()
    count = ctypes.c_size_t()
    result = libc.launch_activate_socket(b"Dashboard", ctypes.byref(descriptors), ctypes.byref(count))
    if result:
        raise OSError(result, os.strerror(result))
    try:
        if count.value != 1:
            raise RuntimeError("Expected one dashboard socket")
        fd = descriptors[0]
    finally:
        libc.free(descriptors)
    with socket.fromfd(fd, socket.AF_INET, socket.SOCK_STREAM) as listener:
        if listener.getsockname() != ADDRESS or listener.getsockopt(socket.SOL_SOCKET, socket.SO_TYPE) != socket.SOCK_STREAM:
            raise RuntimeError("Unexpected dashboard address")
    os.set_inheritable(fd, True)
    os.execv(node, [node, str(ENTRY), "--socket", str(fd)])


def main() -> None:
    if sys.platform != "darwin" or not os.getuid():
        raise SystemExit("Use a regular macOS login session")
    if len(sys.argv) == 3 and sys.argv[1] == "serve":
        serve(sys.argv[2])
    if len(sys.argv) != 2 or sys.argv[1] not in ("enable", "disable", "status"):
        raise SystemExit(f"Usage: python3 {HERE.name} enable|disable|status")
    action = sys.argv[1]
    service = f"{DOMAIN}/{LABEL}"
    loaded = subprocess.run(
        ["/bin/launchctl", "print", service], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    ).returncode == 0
    if action == "status":
        print("On demand enabled" if loaded else "On demand disabled")
        return
    if PLIST.exists():
        job = plistlib.loads(PLIST.read_bytes())
        if job.get("Label") != LABEL or str(HERE) not in job.get("ProgramArguments", []):
            raise SystemExit(f"Another installation owns {PLIST}")
    elif loaded:
        raise SystemExit(f"Another installation owns {service}")
    if action == "disable":
        if loaded:
            subprocess.run(["/bin/launchctl", "bootout", service], check=True)
        PLIST.unlink(missing_ok=True)
        print("On demand disabled")
        return
    if loaded:
        print("On demand already enabled")
        return
    node = shutil.which("node")
    python = shutil.which("python3") or sys.executable
    if not node or not ENTRY.is_file() or not (ROOT / "packages/coding-agent/dist/cli.js").is_file():
        raise SystemExit("Prepare the simulator with run.sh --prepare first")
    subprocess.run([node, "-e", "process.exit(Number(!process.features.typescript))"], check=True)
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(ADDRESS)
    log = Path.home() / "Library/Logs/RoboAgentLab"
    log.mkdir(mode=0o700, parents=True, exist_ok=True)
    env = {"PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin", "LANG": "en_US.UTF-8"}
    if os.environ.get("OXS_SCENE_ROOT"):
        env["OXS_SCENE_ROOT"] = str(Path(os.environ["OXS_SCENE_ROOT"]).resolve())
    job = {
        "Label": LABEL,
        "ProgramArguments": [python, "-I", "-B", str(HERE), "serve", node],
        "WorkingDirectory": str(ROOT),
        "EnvironmentVariables": env,
        "StandardErrorPath": str(log / "manipulation.log"),
        "ProcessType": "Interactive",
        "ThrottleInterval": 3,
        "Sockets": {"Dashboard": {
            "SockFamily": "IPv4", "SockNodeName": ADDRESS[0],
            "SockServiceName": str(ADDRESS[1]), "SockType": "stream",
        }},
    }
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    prior = PLIST.read_bytes() if PLIST.exists() else None
    PLIST.write_bytes(plistlib.dumps(job))
    PLIST.chmod(0o600)
    try:
        subprocess.run(["/bin/launchctl", "bootstrap", DOMAIN, str(PLIST)], check=True)
    except subprocess.CalledProcessError:
        if prior is None:
            PLIST.unlink(missing_ok=True)
        else:
            PLIST.write_bytes(prior)
        raise
    print(f"On demand enabled at http://{ADDRESS[0]}:{ADDRESS[1]}/gallery")


if __name__ == "__main__":
    main()
