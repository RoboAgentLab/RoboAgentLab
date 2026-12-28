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

"""The python_exec worker: one persistent Python namespace per episode, in a sandboxed process.

Run by host.py as ``python -I worker.py <analysis dir> <snapshot dir> <robot_api.py>``. It executes
call_NNNN/code.py when call_NNNN/request.json appears and writes call_NNNN/result.json; it never touches the
simulator (robot functions are file requests the host answers, robot_api.py).

From github.com/UMass-Embodied-AGI/PRIME @3fe253a9, agent_runtime/worker/worker.py (Copyright the PRIME authors,
Apache License, Version 2.0). Modified by pi-embodied: the turn's robot-state formatter is in this file (the worker
imports no package of the server), Matplotlib is used when the worker's Python has it, and the worker confines
itself with ``sandbox.confine``: it first imports what model code commonly needs (:data:`PRELOAD`), then takes the
uid ``PRIME_UID`` names (set by the host when the env server has a uid for its programs), then adds Landlock and
seccomp where the kernel has them. Its first output lines, in the host's worker log, say which of these are on.
"""

import contextlib
import importlib.util
import io
import json
import mimetypes
import os
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np

# Everything is imported before isolation. `python -I` puts neither this directory nor agent_runtime on sys.path.
sys.path[:0] = [str(Path(__file__).resolve().parent)]
from sandbox import confine  # noqa: E402

del sys.path[:1]

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # show() still takes arrays, PIL images and paths
    plt = None
mimetypes.init()

# Imported before the uid drop: afterwards a root server's interpreter (e.g. under /root, mode 0700) may be
# unreadable, and only what is loaded already can be used. utils/code_exec.py's PRELOAD, and what PRIME's interface
# text tells the model it has (NumPy, SciPy, trimesh, Pillow, Matplotlib). Where the interpreter is world-readable
# every other installed module imports after the drop as before.
PRELOAD = tuple(
    "array bisect cmath collections copy dataclasses datetime decimal enum fractions "
    "functools heapq itertools json math numbers operator pprint random re statistics "
    "string struct textwrap time typing numpy.linalg numpy.random numpy.fft".split()
)
PRELOAD_OPTIONAL = tuple(
    "scipy.spatial.transform scipy.spatial scipy.ndimage scipy.optimize scipy.interpolate scipy.linalg "
    "PIL.Image PIL.ImageDraw PIL.PngImagePlugin PIL.JpegImagePlugin matplotlib.backends.backend_agg "
    "mpl_toolkits.mplot3d trimesh".split()
)


def preload():
    for name in (*PRELOAD, *PRELOAD_OPTIONAL):
        with contextlib.suppress(ImportError):
            importlib.import_module(name)


def minimal_robot_state(robot):
    """The formatter the per-turn observations use (texts.py minimal_robot_state)."""
    pose = robot.get("tcp_pose")
    tcp = None
    if pose is not None:
        if isinstance(pose, dict):
            tcp = {"position": list(pose["position"]), "rpy_deg": list(pose["rpy_deg"])}
        else:
            if robot.get("tcp_rpy_deg") is not None:
                angles = list(robot["tcp_rpy_deg"])
            elif len(pose) == 6 and robot.get("tcp_pose_format") == "xyz_rpy_deg":
                angles = list(pose[3:])
            else:
                raise ValueError(
                    "TCP pose must carry tcp_rpy_deg or be labelled xyz_rpy_deg"
                )
            tcp = {"position": list(pose[:3]), "rpy_deg": angles}
    width = robot.get(
        "gripper_width", robot.get("joint_position", {}).get("gripper_width")
    )
    return {"tcp_pose": tcp, "gripper_width": width}


def sandbox_read_paths(exports):
    # This runtime can inherit dependencies from other venvs via .pth files.
    # Permit their installed packages read-only, not arbitrary sys.path entries
    # (which may include source trees or the current working directory).
    packages = [
        Path(entry).resolve()
        for entry in sys.path
        if entry and Path(entry).resolve().name in {"site-packages", "dist-packages"}
    ]
    # Plain library directories those environments add through their own .pth files (path lines only);
    # editable source trees (a project file at the top) stay unreadable.
    project_files = ("pyproject.toml", "setup.py", "setup.cfg", ".git")
    for site in list(packages):
        for pth in sorted(site.glob("*.pth")):
            for line in pth.read_text(errors="ignore").splitlines():
                line = line.strip()
                if (
                    line.startswith("/")
                    and Path(line).is_dir()
                    and not any((Path(line) / name).exists() for name in project_files)
                ):
                    packages.append(Path(line).resolve())
    paths = [
        Path("/usr"),
        Path("/lib"),
        Path("/lib64"),
        Path(sys.base_prefix),
        Path(sys.executable).parent.parent,
        Path(exports),
        *packages,
    ]
    return list(dict.fromkeys(str(path.resolve()) for path in paths if path.exists()))


def run(root, exports, extension, first_call):
    """Serve calls from ``first_call`` on (a worker restarted after a timeout does not re-run earlier calls);
    ``extension`` (robot_api.py) installs the robot functions."""
    current_id = None
    request_index = 0
    observation_hooks = []  # an extension's changes to every observation the namespace sees

    def resolve_id(identity):
        if identity is None:
            identity = current_id
        if (
            not isinstance(identity, str)
            or not identity
            or identity in {".", ".."}
            or Path(identity).name != identity
        ):
            raise ValueError(
                "observation_id must be a snapshot ID string, or omitted for the current snapshot"
            )
        folder = exports / identity
        if (
            not folder.resolve().is_relative_to(exports.resolve())
            or not (folder / "observation.json").is_file()
        ):
            available = sorted(
                p.name
                for p in exports.iterdir()
                if p.is_dir() and (p / "observation.json").is_file()
            )
            shown = ", ".join(available[-12:]) or "(none)"
            raise ValueError(
                f"Unknown observation ID {identity!r}. Available IDs (up to 12): {shown}. "
                "Omit the ID for the current snapshot."
            )
        return identity

    def get_observation(observation_id=None):
        observation_id = resolve_id(observation_id)
        folder = exports / observation_id
        value = json.loads((folder / "observation.json").read_text())
        value["rgb"] = {
            camera: np.load(folder / path) for camera, path in value["rgb"].items()
        }
        # JSON stores the matrices as nested lists; model code indexes them as arrays (K[0, 2], c2b[:3, :3]).
        for calibration in value.get("cameras", {}).values():
            for key in ("intrinsics", "camera_to_base"):
                if calibration.get(key) is not None:
                    calibration[key] = np.asarray(calibration[key], dtype=float)
        value.setdefault("labels", {})
        value.setdefault("observation_id", observation_id)
        for robot in [value.setdefault("robot", {}), *value.get("robots", {}).values()]:
            robot.update(minimal_robot_state(robot))
            for alias in ("tcp_rpy_deg", "tcp_pose_format"):
                robot.pop(alias, None)
            if "joint_position" in robot:
                robot["joint_position"].pop("gripper_width", None)
        for hook in observation_hooks:
            value = hook(value)
        return value

    def load_eef(folder):
        """The end-effector colliders the host exported to folder/eef.{json,npz} (tools/geometry.py export_eef)."""
        eef = json.loads((folder / "eef.json").read_text())
        with np.load(folder / "eef.npz") as archive:
            for component in eef["components"]:
                key = component["name"]
                component["vertices_tcp_closed"] = archive[key + "_vertices"]
                component["faces"] = archive[key + "_faces"]
                component["opening_axis_tcp"] = np.asarray(
                    component["opening_axis_tcp"]
                )
        return eef

    def get_eef_geometry():
        return load_eef(exports)

    current_folder = None
    images, dropped = [], 0

    def show(value):
        nonlocal dropped
        from PIL import Image

        if len(images) >= 4:
            # Over the limit the call keeps running; the dropped count is reported on stderr.
            dropped += 1
            return
        path = current_folder / f"plot_{len(images)}.png"
        if hasattr(value, "savefig"):
            value.savefig(path)
        elif isinstance(value, (str, Path)):
            original = Path(value).resolve()
            if not original.is_relative_to(root):
                raise ValueError("Image must be beneath the episode analysis directory")
            path = original
        elif isinstance(value, Image.Image):
            value.save(path)
        else:
            Image.fromarray(np.asarray(value)).save(path)
        images.append(str(path))

    globals_ = {
        "__name__": "__main__",
        "np": np,
        "get_observation": get_observation,
        "get_eef_geometry": get_eef_geometry,
        "show": show,
        "show_image": show,
        "Path": Path,
    }

    # Agg has no display window: explicitly return pyplot figures to the model.
    # Each open figure is shown once and closed, so later calls do not show it again.
    def show_plots(*args, **kwargs):
        for number in plt.get_fignums():
            figure = plt.figure(number)
            show(figure)
            plt.close(figure)

    if plt is not None:
        plt.show = show_plots

    def refresh(identity):
        """Make a newer snapshot current after a host-executed action."""
        nonlocal current_id
        current_id = resolve_id(identity)
        observation = get_observation(current_id)
        globals_["obs"], globals_["robot"] = observation, observation["robot"]

    def next_request():
        nonlocal request_index
        request_index += 1
        return request_index

    extension.install(
        globals_,
        SimpleNamespace(
            folder=lambda: current_folder,
            refresh=refresh,
            next_request=next_request,
            exports=exports,
            resolve_id=resolve_id,
            observation_hooks=observation_hooks,
            load_eef=load_eef,
        ),
    )
    index = first_call
    while True:
        request = root / f"call_{index:04d}" / "request.json"
        if not request.exists():
            time.sleep(0.02)
            continue
        current_folder, images, dropped = request.parent, [], 0
        payload = json.loads(request.read_text())
        current_id = payload["observation_id"]
        observation = get_observation(payload["observation_id"])
        globals_["obs"], globals_["robot"] = observation, observation["robot"]
        stdout, stderr, ok = io.StringIO(), io.StringIO(), True
        failure, stopped_by = {}, None
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            try:
                exec(
                    compile(
                        (current_folder / "code.py").read_text(), "code.py", "exec"
                    ),
                    globals_,
                    globals_,
                )
            except BaseException as error:
                # An extension may end a call early on purpose (e.g. to return new images).
                stopped_by = getattr(error, "prime_stop", None)
                if stopped_by is None:
                    ok = False
                    # Keep automatic traceback separate from user-written stderr.
                    # The host logs the full trace; the model receives its callsite.
                    frames = traceback.extract_tb(error.__traceback__)
                    callsites = [
                        frame for frame in frames if frame.filename == "code.py"
                    ]
                    frame = (
                        callsites[-1] if callsites else (frames[-1] if frames else None)
                    )
                    filename = (
                        (error.filename or "code.py")
                        if isinstance(error, SyntaxError)
                        else (frame.filename if frame else "code.py")
                    )
                    line = (
                        error.lineno
                        if isinstance(error, SyntaxError)
                        else (frame.lineno if frame else None)
                    )
                    location = Path(filename).name + (
                        f":{line}" if line is not None else ""
                    )
                    message = (
                        error.msg if isinstance(error, SyntaxError) else str(error)
                    )
                    failure = {
                        "error": f"{location}: {type(error).__name__}: {message}",
                        "traceback": traceback.format_exc(),
                    }
        # Figures still open (e.g. passed to show(fig) explicitly) do not carry over to the next call.
        if plt is not None:
            plt.close("all")
        output, error = stdout.getvalue(), stderr.getvalue()
        notice = (
            f"show(): {dropped} more image{'s were' if dropped > 1 else ' was'} not returned (limit 4 per call)\n"
            if dropped
            else ""
        )
        result = {
            "ok": ok,
            "stdout": output[:24000],
            "stderr": error[:12000] + notice,
            "stdout_truncated": len(output) > 24000,
            "stderr_truncated": len(error) > 12000,
            "images": images,
            "observation_id": payload["observation_id"],
            **failure,
        }
        if stopped_by is not None:
            result["stopped_by"] = stopped_by
        if current_id != payload["observation_id"]:
            result["final_observation_id"] = current_id
        temporary = current_folder / "result.tmp"
        temporary.write_text(json.dumps(result))
        temporary.replace(current_folder / "result.json")
        index += 1


def isolate(environ, exports, root):
    """A uid of its own when the host named one (``PRIME_UID``), after importing what could not be imported
    under it; then Landlock, seccomp and resource limits where the kernel has them (sandbox.py). Returns the
    lines for the log."""
    uid = int(environ["PRIME_UID"]) if environ.get("PRIME_UID") else None
    if uid is not None:
        preload()
    return confine(uid, sandbox_read_paths(exports), str(root))


if __name__ == "__main__":
    root, exports = (Path(value).resolve() for value in sys.argv[1:3])
    # the robot functions (robot_api.py), loaded before isolation
    spec = importlib.util.spec_from_file_location("prime_worker_extension", sys.argv[3])
    extension = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(extension)
    for line in isolate(os.environ, exports, root):
        print(line, flush=True)
    os.chdir(root)
    run(root, exports, extension, int(os.environ.get("PRIME_FIRST_CALL", "1")))
