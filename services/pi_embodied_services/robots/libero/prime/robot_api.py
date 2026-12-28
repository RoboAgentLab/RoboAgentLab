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

"""Robot functions inside the python_exec worker.

worker.py loads this file before sandboxing (stdlib only; no simulator access). A robot action is a file request in
the current call folder. The host (host.py) executes it in the simulator, then answers with a compact result and the
new snapshot ID, which becomes the current obs/robot/get_cloud() snapshot.

From github.com/UMass-Embodied-AGI/PRIME @3fe253a9, agent_runtime/worker/robot_api.py (Copyright the PRIME authors,
Apache License, Version 2.0). Modified by pi-embodied: the functions of the configuration PRIME evaluates LIBERO with
are always installed (check_reachable, get_cloud), and those of other configurations (a speed argument, several
arms) are left out.
"""

import importlib.abc
import json
import os
import sys
import time


class _BlockedModules(importlib.abc.MetaPathFinder):
    """Importing a blocked module fails."""

    def __init__(self, names):
        self.names = names

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in self.names:
            raise ModuleNotFoundError(
                f"{name} is not available; use NumPy, SciPy or trimesh.", name=name
            )
        return None


class StopExecution(BaseException):
    """Ends the call without an error. BaseException, so `except Exception` does not swallow it."""

    def __init__(self, reason, message):
        super().__init__(message)
        self.prime_stop = reason


def _plain(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def make_request(context):
    """The worker's robot request function for the call folders of `context`."""

    def request(action, **arguments):
        folder = context.folder() / "rpc"
        folder.mkdir(exist_ok=True)
        path = folder / f"{context.next_request():05d}"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps({"action": action, "arguments": _plain(arguments)})
        )
        temporary.replace(path.with_suffix(".req"))
        answer = path.with_suffix(".resp")
        while not answer.exists():
            time.sleep(0.005)
        response = json.loads(answer.read_text())
        if response.get("observation_id"):
            context.refresh(response["observation_id"])
        if "rejected" in response:
            raise ValueError(response["rejected"])
        if "episode_ended" in response:
            raise StopExecution(
                "episode_ended", f"The episode ended ({response['episode_ended']})."
            )
        return response["result"]

    return request


def install(globals_, context):
    # top-level modules model code may not import (comma separated)
    blocked = tuple(
        name for name in os.environ.get("PRIME_BLOCKED_MODULES", "").split(",") if name
    )
    if blocked:
        for name in [m for m in sys.modules if m.split(".")[0] in blocked]:
            del sys.modules[name]
        sys.meta_path.insert(0, _BlockedModules(blocked))

    request = make_request(context)

    def on_arm(arm):
        """The arm argument of a request: sent only when given (a single-arm host takes none)."""
        return {} if arm is None else {"arm": arm}

    def move(position, rpy_deg, quaternion_wxyz, arm, speed_m_s=None):
        """move_tcp's request: the arguments given, without the omitted ones."""
        optional = {
            "rpy_deg": rpy_deg,
            "quaternion_wxyz": quaternion_wxyz,
            "speed_m_s": speed_m_s,
        }
        return request(
            "move_tcp",
            position=position,
            **{k: v for k, v in optional.items() if v is not None},
            **on_arm(arm),
        )

    def move_tcp(position, rpy_deg=None, quaternion_wxyz=None, arm=None):
        """Move the TCP to an absolute robot-base pose; omit both orientations to keep the current one."""
        return move(position, rpy_deg, quaternion_wxyz, arm)

    def close_gripper(arm=None):
        """Close and keep closing (force mode); report the measured opening."""
        return request("close_gripper", **on_arm(arm))

    def release_gripper(arm=None):
        """Open fully."""
        return request("release_gripper", **on_arm(arm))

    def set_gripper(width, arm=None):
        """Command a total opening in metres."""
        return request("set_gripper", width=width, **on_arm(arm))

    def wait(seconds=1.0):
        """Hold the current commands while the simulation advances."""
        return request("wait", seconds=seconds)

    def look():
        """End this call now; the next turn shows the current camera images."""
        raise StopExecution("look", "Ended by look().")

    globals_.update(
        move_tcp=move_tcp,
        close_gripper=close_gripper,
        release_gripper=release_gripper,
        set_gripper=set_gripper,
        wait=wait,
        look=look,
    )

    def check_reachable(poses, arm=None):
        """For each TCP pose ({'position': [x,y,z], 'rpy_deg': [r,p,y]} or [position, rpy_deg]), whether move_tcp
        would find a motion to it from the current state: a list of {'reachable': bool}, one per pose. True means
        move_tcp called now with that pose finds a path to it (contact with objects, which the planner does not
        model, or running out of control steps can still stop the motion). Does not move the robot or use control
        steps. One call takes up to 64 poses and checks them together: pass all candidates in one list, much
        faster than one call per pose. arm= as move_tcp's (multi-arm robots only)."""
        return request("check_reachable", poses=poses, **on_arm(arm))

    globals_["check_reachable"] = check_reachable
    install_camera_cloud(globals_, context)


def install_camera_cloud(globals_, context):
    """code.camera_cloud: get_cloud(observation_id=None, camera=None) reads one camera's points with the pixel each
    came from (the per-camera clouds the snapshots save), and observations drop the always-empty labels."""
    np = globals_["np"]

    def drop_labels(observation):
        observation.pop("labels", None)
        return observation

    context.observation_hooks.append(drop_labels)

    def get_cloud(observation_id=None, camera=None):
        """One camera's measured points: xyz, rgb, pixel_uv (column u, row v in obs['rgb'][camera]), camera and
        observation_id. camera defaults to the first observation camera."""
        observation_id = context.resolve_id(observation_id)
        folder = context.exports / observation_id
        metadata = json.loads((folder / "observation.json").read_text())
        clouds = metadata.get("camera_clouds") or {}
        cameras = [name for name in metadata.get("rgb", {}) if name in clouds]
        if camera is None and cameras:
            camera = cameras[0]
        if not isinstance(camera, str) or camera not in clouds:
            raise ValueError(f"camera must be one of {cameras}, got {camera!r}")
        with np.load(folder / clouds[camera]) as archive:
            cloud = {
                "xyz": archive["xyz"],
                "rgb": archive["rgb"],
                "pixel_uv": archive["pixel_uv"],
                "camera": camera,
                "observation_id": observation_id,
            }
        return cloud

    globals_["get_cloud"] = get_cloud
