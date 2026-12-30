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

"""A ROS 2 robot's profile for the bridge (env/ros2-bridge): what its roles are on the graph and how it may move.

A profile is a JSON file (``profiles/<name>.json`` beside this module, or any path) whose top level holds:

- ``name`` (letters, digits, ``_`` and ``-``) and an optional ``description``;
- ``roles``, each a ROS 2 name, its interface type and a field map whose values are the message's fields as dotted
  paths (``linear.x``). ``cmd_vel``: the velocity topic the bridge publishes (``linear``, ``angular``: the forward
  and the yaw velocity). ``pose``: the topic the planar pose is read from (``x``, ``y``, and ``heading``, a yaw in
  radians, or ``orientation``, a quaternion). ``reset``: the service that restores the world, called with no
  arguments. ``teleport``: the service that puts the robot at a pose (``x``, ``y``, ``heading``: its request's
  fields). These four are required: an episode starts by resetting and teleporting, and moves by both topics.
  ``navigate`` is optional: the action of a navigation stack that drives the robot to a pose (Nav2's
  ``nav2_msgs/action/NavigateToPose``: the goal's fields ``x``, ``y``, ``orientation``, a quaternion, and ``frame``,
  its frame's name; ``remaining``, the feedback's distance to go), with ``frame_id``, the name of the frame the pose
  topic is in. With it the robot has ``navigate_to``;
- ``rate_hz``: how often a move sends its velocity (1 to 100);
- ``workspace``: the planar box the robot stays in, ``min`` and ``max`` as [x, y] in metres of the pose's frame;
- ``limits``: the shared limit filter's spec (components/limits.py) every published velocity passes, with exactly
  its velocity keys ``max_linear_mps``, ``max_angular_radps`` and ``command_expiry_s``. Each command is stamped
  with the time its pose arrived, so the expiry is also how old a pose a move may act on;
- ``speeds``: the speeds a move and a turn run at unless the call asks for another (``linear_mps``,
  ``angular_radps``), at most the limits;
- ``real``: false, or left out. A real robot needs the hardware lock and the motion gate the real arms have, which
  this bridge does not have yet: ``real: true`` is refused outright.

Everything is checked when the profile loads: an unknown key, a missing role, a ROS 1 or ill-formed name, a number
that is not finite or out of its range is refused with the reason, so nothing half-read drives a robot.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pi_embodied_services.components.limits import Limits, parse_spec
from pi_embodied_services.robots.ros2_bridge.rosbridge import interface, ros_name

#: The bundled profiles' directory.
PROFILES = Path(__file__).with_name("profiles")
#: The refusal of a real robot, in the words the bridge gives.
REAL_REFUSED = (
    "real profiles need the hardware lock and the motion gate, not yet supported"
)
#: The limits a profile sets: the filter's velocity keys, every one.
TWIST_KEYS = ("max_linear_mps", "max_angular_radps", "command_expiry_s")
#: The top-level keys and the required ones.
KEYS = {
    "name",
    "description",
    "real",
    "rate_hz",
    "roles",
    "workspace",
    "limits",
    "speeds",
}
REQUIRED = KEYS - {"description", "real"}
#: Each role: its kind (a topic or a service), its interface kind, the fields its map names.
ROLES: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "cmd_vel": ("topic", "msg", ("linear", "angular")),
    "pose": ("topic", "msg", ("x", "y")),
    "reset": ("service", "srv", ()),
    "teleport": ("service", "srv", ("x", "y", "heading")),
}
#: The roles a profile may leave out, and those of their fields it may leave out.
OPTIONAL_ROLES: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "navigate": ("action", "action", ("x", "y", "orientation", "frame")),
}
OPTIONAL_FIELDS = {"pose": ("heading", "orientation"), "navigate": ("remaining",)}
_FRAME = re.compile(r"^[A-Za-z][A-Za-z0-9_/]*$")
#: The pose's heading is one of these: a yaw in radians, or a quaternion message.
HEADINGS = ("heading", "orientation")
_PROFILE_NAME = re.compile(r"^[A-Za-z0-9_-]+$")
_FIELD = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*$")
#: The stream's rate bounds, Hz: below one a move is not closed loop; above a hundred rosbridge's JSON is the load.
RATE_HZ = (1.0, 100.0)


@dataclass(frozen=True)
class Role:
    """One role on the graph: its ROS 2 name, interface type and field map (role field -> message path)."""

    name: str
    type: str
    fields: Mapping[str, str]


@dataclass(frozen=True)
class Box:
    """The planar workspace, ``min`` and ``max`` as (x, y) in metres."""

    min: tuple[float, float]
    max: tuple[float, float]

    def contains(self, x: float, y: float) -> bool:
        return self.min[0] <= x <= self.max[0] and self.min[1] <= y <= self.max[1]

    def text(self) -> str:
        return f"x {self.min[0]:g}..{self.max[0]:g} m, y {self.min[1]:g}..{self.max[1]:g} m"


@dataclass(frozen=True)
class Profile:
    """A validated profile; ``file`` and ``sha256`` name the file it came from (None for both otherwise)."""

    name: str
    description: str
    rate_hz: float
    cmd_vel: Role
    pose: Role
    reset: Role
    teleport: Role
    workspace: Box
    limits: Mapping[str, float]
    linear_mps: float
    angular_radps: float
    #: The navigation action and the frame its goals are in; None when the profile has none.
    navigate: Role | None = None
    frame_id: str = ""
    file: str | None = None
    sha256: str | None = None

    def command_limits(self, mode: str, clock: Callable[[], float]) -> Limits:
        """The profile's limits as the filter, on ``clock`` (the server's), naming the profile's file."""
        return Limits(
            dict(self.limits),
            mode=mode,
            clock=clock,
            where=f"the {self.name} profile's limits",
            source={"file": self.file, "sha256": self.sha256},
        )

    def twist(self, linear: float, angular: float) -> dict:
        """The ``cmd_vel`` message for a forward velocity (m/s) and a yaw rate (rad/s)."""
        msg: dict = {}
        _put(msg, self.cmd_vel.fields["linear"], float(linear))
        _put(msg, self.cmd_vel.fields["angular"], float(angular))
        return msg

    def pose_of(self, msg: Mapping[str, Any]) -> tuple[float, float, float]:
        """``(x, y, heading)`` of a ``pose`` message, the heading in radians counter-clockwise from +x; a missing
        or non-finite field raises ValueError."""
        f, where = self.pose.fields, self.pose.name
        x = _number(_get(msg, f["x"], where), f"{where} {f['x']}")
        y = _number(_get(msg, f["y"], where), f"{where} {f['y']}")
        if "heading" in f:
            heading = _number(_get(msg, f["heading"], where), f"{where} {f['heading']}")
        else:
            q = _get(msg, f["orientation"], where)
            qx, qy, qz, qw = (
                _number(
                    _get(q, k, f"{where} {f['orientation']}"),
                    f"{where} {f['orientation']}.{k}",
                )
                for k in ("x", "y", "z", "w")
            )
            heading = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        return x, y, heading

    def teleport_args(self, x: float, y: float, heading: float) -> dict:
        """The ``teleport`` request for a pose."""
        msg: dict = {}
        for key, value in (("x", x), ("y", y), ("heading", heading)):
            _put(msg, self.teleport.fields[key], float(value))
        return msg

    def navigate_args(self, x: float, y: float, heading: float) -> dict:
        """The ``navigate`` goal for a pose. Its stamp stays zero: the latest transform there is."""
        msg: dict = {}
        fields = self.navigate.fields
        _put(msg, fields["frame"], self.frame_id)
        _put(msg, fields["x"], float(x))
        _put(msg, fields["y"], float(y))
        turn = {
            "x": 0.0,
            "y": 0.0,
            "z": math.sin(heading / 2),
            "w": math.cos(heading / 2),
        }
        _put(msg, fields["orientation"], turn)
        return msg

    def remaining(self, feedback: Any) -> float | None:
        """The distance to go in a ``navigate`` feedback; None when it does not say."""
        path = self.navigate.fields.get("remaining")
        if path is None or feedback is None:
            return None
        try:
            return _number(_get(feedback, path, self.navigate.name), path)
        except ValueError:
            return None


def _put(msg: dict, path: str, value: Any) -> None:
    *parents, last = path.split(".")
    for part in parents:
        msg = msg.setdefault(part, {})
    msg[last] = value


def _get(msg: Any, path: str, where: str) -> Any:
    for part in path.split("."):
        if not isinstance(msg, Mapping) or part not in msg:
            raise ValueError(f"the message on {where} has no field {path}")
        msg = msg[part]
    return msg


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where} must be a number, not {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{where} must be finite, not {value}")
    return float(value)


def _keys(
    tree: Any, allowed: set[str] | tuple[str, ...], required, where: str
) -> Mapping:
    if not isinstance(tree, Mapping):
        raise ValueError(f"{where} must be an object, not {type(tree).__name__}")
    unknown = sorted(str(k) for k in tree if k not in allowed)
    if unknown:
        raise ValueError(
            f"{where}: unknown key(s) {', '.join(unknown)}; the keys are {', '.join(sorted(allowed))}"
        )
    missing = sorted(k for k in required if k not in tree)
    if missing:
        raise ValueError(f"{where}: missing {', '.join(missing)}")
    return tree


def _role(name: str, tree: Any, where: str) -> Role:
    kind, iface, needed = {**ROLES, **OPTIONAL_ROLES}[name]
    fields = set(needed) | set(OPTIONAL_FIELDS.get(name, ()))
    _keys(tree, {kind, "type"} | fields, {kind, "type", *needed}, f"{where}.{name}")
    if name == "pose" and sum(k in tree for k in HEADINGS) != 1:
        raise ValueError(
            f"{where}.pose: one of heading (a yaw in radians) or orientation (a quaternion)"
        )
    ros_name(tree[kind], f"{where}.{name}.{kind}")
    interface(tree["type"], iface, f"{where}.{name}.type")
    out = {}
    for k in sorted(fields & set(tree)):
        path = tree[k]
        if not isinstance(path, str) or not _FIELD.match(path):
            raise ValueError(
                f"{where}.{name}.{k} must be a message field as a dotted path (linear.x), not {path!r}"
            )
        out[k] = path
    return Role(name=tree[kind], type=tree["type"], fields=out)


def _point(value: Any, where: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{where} must be [x, y] in metres, not {value!r}")
    x, y = (_number(v, where) for v in value)
    return x, y


def parse_profile(
    tree: Any,
    *,
    where: str = "the profile",
    file: str | None = None,
    sha256: str | None = None,
) -> Profile:
    """The profile ``tree`` holds, validated (see the module doc)."""
    if not isinstance(tree, Mapping):
        raise ValueError(f"{where} must be an object, not {type(tree).__name__}")
    # Before anything else: a real robot is refused whatever the rest of its profile says.
    real = tree.get("real", False)
    if not isinstance(real, bool):
        raise ValueError(f"{where}.real must be true or false, not {real!r}")
    if real:
        raise ValueError(f"{where}: {REAL_REFUSED}")
    _keys(tree, KEYS, REQUIRED, where)
    name = tree["name"]
    if not isinstance(name, str) or not _PROFILE_NAME.match(name):
        raise ValueError(f"{where}.name must be letters, digits, _ and -, not {name!r}")
    description = tree.get("description", "")
    if not isinstance(description, str):
        raise ValueError(f"{where}.description must be text")
    rate = _number(tree["rate_hz"], f"{where}.rate_hz")
    if not RATE_HZ[0] <= rate <= RATE_HZ[1]:
        raise ValueError(
            f"{where}.rate_hz must be {RATE_HZ[0]:g} to {RATE_HZ[1]:g}, not {rate:g}"
        )
    known = set(ROLES) | set(OPTIONAL_ROLES)
    roles = dict(_keys(tree["roles"], known, set(ROLES), f"{where}.roles"))
    frame_id = ""
    if "navigate" in roles and isinstance(roles["navigate"], Mapping):
        roles["navigate"] = dict(roles["navigate"])
        frame_id = roles["navigate"].pop("frame_id", None)
        if not isinstance(frame_id, str) or not _FRAME.match(frame_id):
            raise ValueError(
                f"{where}.roles.navigate.frame_id must name the pose topic's frame (map), not {frame_id!r}"
            )
    parsed = {r: _role(r, roles[r], f"{where}.roles") for r in roles}
    box = _keys(tree["workspace"], {"min", "max"}, {"min", "max"}, f"{where}.workspace")
    lo = _point(box["min"], f"{where}.workspace.min")
    hi = _point(box["max"], f"{where}.workspace.max")
    if not (lo[0] < hi[0] and lo[1] < hi[1]):
        raise ValueError(
            f"{where}.workspace: min must be below max on x and y, got {list(lo)} and {list(hi)}"
        )
    spec = _keys(tree["limits"], set(TWIST_KEYS), set(TWIST_KEYS), f"{where}.limits")
    # The filter's own checks: a positive finite cap. A null leaves a key unset there, which a profile may not.
    limits = parse_spec(dict(spec), f"{where}.limits")
    unset = [k for k in TWIST_KEYS if k not in limits]
    if unset:
        raise ValueError(f"{where}.limits: {', '.join(unset)} must be set, not null")
    speeds = _keys(
        tree["speeds"],
        {"linear_mps", "angular_radps"},
        {"linear_mps", "angular_radps"},
        f"{where}.speeds",
    )
    linear = _number(speeds["linear_mps"], f"{where}.speeds.linear_mps")
    angular = _number(speeds["angular_radps"], f"{where}.speeds.angular_radps")
    for value, key, cap in (
        (linear, "linear_mps", "max_linear_mps"),
        (angular, "angular_radps", "max_angular_radps"),
    ):
        if not 0 < value <= limits[cap]:
            raise ValueError(
                f"{where}.speeds.{key} must be above 0 and at most limits.{cap} ({limits[cap]:g}), not {value:g}"
            )
    return Profile(
        name=name,
        description=description,
        rate_hz=rate,
        cmd_vel=parsed["cmd_vel"],
        pose=parsed["pose"],
        reset=parsed["reset"],
        teleport=parsed["teleport"],
        workspace=Box(min=lo, max=hi),
        limits={k: float(limits[k]) for k in TWIST_KEYS},
        linear_mps=linear,
        angular_radps=angular,
        navigate=parsed.get("navigate"),
        frame_id=frame_id,
        file=file,
        sha256=sha256,
    )


def profile_path(spec: str) -> Path:
    """A profile by name (``profiles/<name>.json``) or by path (one with a ``/`` or ending in ``.json``)."""
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError(
            "a profile is a name (turtlesim) or a path to a profile's JSON file"
        )
    spec = spec.strip()
    if "/" in spec or spec.endswith(".json"):
        return Path(spec).expanduser()
    if not _PROFILE_NAME.match(spec):
        raise ValueError(f"a profile name is letters, digits, _ and -, not {spec!r}")
    return PROFILES / f"{spec}.json"


def bundled() -> list[str]:
    """The names of the bundled profiles."""
    return sorted(p.stem for p in PROFILES.glob("*.json"))


def load_profile(spec: str) -> Profile:
    """The profile ``spec`` names (:func:`profile_path`), validated, with its file and that file's SHA-256."""
    path = profile_path(spec)
    try:
        data = path.read_bytes()
    except OSError as e:
        if path.parent == PROFILES:
            raise ValueError(
                f"no profile {spec!r}; the bundled ones are {', '.join(bundled()) or 'none'}"
            ) from None
        raise ValueError(f"{path}: {e.strerror or e}") from None
    try:
        tree = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"{path} is not JSON: {e}") from None
    return parse_profile(
        tree,
        where=str(path) if path.parent != PROFILES else f"profile {path.stem}",
        file=str(path.resolve()),
        sha256=hashlib.sha256(data).hexdigest(),
    )
