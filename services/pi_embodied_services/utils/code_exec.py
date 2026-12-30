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

"""Code mode (CaP-X's "write code, execute it"): ``code.api`` and ``code.run`` for an env server.

The model's program runs in a **spawned subprocess that holds no simulator and no env
object**, only stub functions, one per primitive of the requested tier. A stub sends
``(name, args, kwargs)`` to the parent over a pipe and waits for the answer; the parent (the
env server, inside its one-call-at-a-time ``code.run``) runs the primitive through the
facade method the robot's tools call, so the same limits and the same stop generation
apply. CaP-X's executor instead ``exec``'d the code in-process with ``env`` in its globals
(``capx/envs/tasks/base.py``), which let a program bypass every check.

The pipe carries JSON, never pickle (arrays as ``{"__ndarray__": ...}`` of a numeric dtype,
see :func:`encode` / :func:`decode`): a message from the child cannot make the server
unpickle an object, a message over :data:`MAX_MESSAGE` ends the run, and any other message
the protocol does not allow (wrong kinds or field types, nesting too deep) ends it as the
child's failure, with the run's accounting kept.

Isolation. The child is a fresh ``python -c`` process (it does not re-import the server's
main module) started with an environment built for it (:func:`child_env`: the server's
minus the secret-looking variables, :func:`scrub_env`; the server's own ``os.environ`` is
never touched). It runs in its own session, with stdin and stdout on /dev/null. The server
is non-dumpable (``prctl(PR_SET_DUMPABLE, 0)``, set when a runner is built and before every
run), so no process of its uid can read its /proc/<pid>/environ or memory or ptrace it. That
floor protects the server's own process, but not the pi process that launched it: on Linux a
same-uid program can still read *its* ``/proc/<pid>/environ`` (the API keys), and that
process's dumpable flag is not something this server can set; off Linux a same-uid program can
read the environment of that uid's other processes too, and on any platform it opens every file
of that uid (pi's stored keys among them). So the real isolation is a uid of the program's own,
which only a root server on Linux can give; any other server (not root, or not Linux) therefore
refuses code mode (:func:`code_isolation_error`) unless the operator opts out for a deployment
isolated another way (a container or VM), and ``code.preflight`` says which it is. A root server
on Linux runs the program under an unprivileged
uid of its own (:func:`sandbox_uid`, ``PI_EMBODIED_CODE_UID`` overrides): the child imports what it needs
(:data:`PRELOAD`), sets its rlimits, then drops to that uid and gid for good before the
program runs, in a temporary directory it owns. ``RLIMIT_NPROC`` (then binding: the uid
already has this process) refuses new processes and threads, and ``RLIMIT_FSIZE``,
``RLIMIT_AS`` and ``RLIMIT_CPU`` apply. At the end of every run :func:`kill_tree` kills the
child's session and group, its descendants and every process of the sandbox uid (cgroups
are read-only in the containers the servers run in). It can still open sockets: the env
server refuses business calls while a run executes, and a server that must keep the
program off the network runs inside a container, as pi's own isolation does.

Per run: a wall-clock timeout (a stop is issued to the robot the moment it passes, also
inside a running primitive, whose outbound RPCs are bounded by what is left of it, and the
child is killed), a primitive-call budget, arguments with NaN or infinity refused, an
accumulated translation cap (the units' ``maxMoveM`` idea), a temporary working directory,
and stdout, stderr (``sys.stderr`` and the child's fd 2, drained through one pipe) the traceback
and ``RESULT`` each capped at 8 KB. A primitive runs on a worker thread; one still running
:data:`ABANDON_GRACE_S` after the deadline (it ignores stop) is abandoned: the program is
killed, the run returns, and since Python cannot interrupt a thread :attr:`CodeRunner.wedged`
names it until it returns (the facade refuses business calls meanwhile). A ``stop`` that
arrives while a run executes kills the child (:meth:`CodeRunner.abort`, from the facade's
``_on_stop``).

An env server that declares its primitive registry (``components/code_api.py``, ``code.api``)
builds the runner with :func:`registry_primitives`: every call then goes through
``CodeApi.resolve`` (the declared name, parameters and tier) to the registered RPC method, and
``code.api`` stays the registry's; :class:`CodeRunMixin` installs ``code.run`` with the token,
the exclusivity and the stop handling every such server needs (see ``robots/libero/env_server.py``
and the other simulators' servers). A server without a
registry may still hand :class:`CodeRunner` bound facade methods as :class:`Primitive` objects and
serve ``runner.api`` itself.
"""

from __future__ import annotations

import base64
import contextlib
import functools
import inspect
import io
import ipaddress
import json
import math
import multiprocessing
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import types
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from pi_embodied_services.components import code_api as registry
from pi_embodied_services.utils import tool_check
from pi_embodied_services.utils.rpc.deadline import call_deadline
from pi_embodied_services.utils.voxel_map import value_map

#: ``code.api`` / ``code.run`` tiers: CaP-X's S2 (perception + high-level primitives), S3
#: (low-level moves only) and S4 (S3 with the docstrings' examples stripped). S1 is any tier
#: ``code.api`` / ``code.run`` tiers (PARAMS.md, CaP-X's levels): ``high`` (S2, the semantic
#: functions), ``low`` (S3, perception and motion parts), ``low-noexamples`` (S4, the low tier
#: without the docstrings' examples), ``raw`` (step and the raw observation) and ``privileged``
#: (S1, the high tier with the simulator's ground truth).
TIERS = (
    "high",
    "low",
    "low-noexamples",
    "raw",
    "privileged",
    "low+privileged",
    "low-noexamples+privileged",
    "raw+privileged",
)
DEFAULT_TIMEOUT_S = 60.0
DEFAULT_MAX_CALLS = 50
#: stdout, stderr, the traceback and the encoded RESULT of a run are each cut here.
OUTPUT_CAP = 8 * 1024
#: A primitive still running this long after the run's deadline (it ignores stop) is
#: abandoned: the program is killed and the run returns; see :meth:`CodeRunner.wedged`.
ABANDON_GRACE_S = 10.0
#: A pipe message (either direction) above this ends the run.
MAX_MESSAGE = 64 << 20
#: Files the program writes are cut here (RLIMIT_FSIZE).
RLIMIT_FSIZE_BYTES = 64 << 20
#: Environment variable names the child never sees (case-insensitive substrings / prefixes).
SECRET_ENV_PATTERN = re.compile(
    r"(KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|COOKIE|AUTH)"
    r"|^(AWS_|AZURE_|GOOGLE_|GCP_|GITHUB_|GH_|SSH_|ANTHROPIC_|OPENAI_)",
    re.IGNORECASE,
)
#: The child's address-space headroom beyond what the interpreter has mapped when the program
#: starts (numpy and the stubs need well under 1 GiB). Relative, because a spawned child
#: re-imports the server's main module, and torch/CUDA libraries map tens of GB of virtual
#: address space that an absolute cap would already exceed.
RLIMIT_AS_BYTES = 4 << 30
#: Elements above which an array in RESULT or the call log is replaced by its shape.
ARRAY_CAP = 4096
#: Values above which an argument in the call log is cut to its length and its first item. The planner reads the log:
#: the 5,112 pixels of one ``back_project`` call came to 176 KB and overran a model's context.
LOG_VALUES = 64
#: Characters above which a string in the call log is cut.
LOG_STR_CAP = 200
#: Array dtypes the pipe carries (no object arrays: nothing on the pipe may hold code).
WIRE_DTYPES = frozenset(
    "bool int8 int16 int32 int64 uint8 uint16 uint32 uint64 float16 float32 float64".split()
)


class CodeLimitError(RuntimeError):
    """A primitive call refused by the run's budget (raised inside the child)."""


class _Abandoned(Exception):
    """A primitive outlived the run's deadline by :data:`ABANDON_GRACE_S` (internal)."""


class CodeIsolationError(RuntimeError):
    """``code.run`` refused because the program could not be isolated (see
    :func:`code_isolation_error`)."""


@dataclass(frozen=True)
class Primitive:
    """One function the program may call: a bound facade method, the tiers that offer it,
    how far it may move the arm (for the run's translation cap), and whether it needs
    ``--privileged`` (simulator ground truth)."""

    name: str
    fn: Callable[..., Any]
    tiers: tuple[str, ...] = ("high", "low")
    move_m: Callable[[tuple, dict], float] | None = None
    privileged: bool = False
    #: Raises to refuse a call before it runs (e.g. a size the run's wall clock cannot bound).
    check: Callable[[tuple, dict], None] | None = None
    #: Shown instead of ``fn``'s own signature and docstring (registry-declared primitives).
    signature: str | None = None
    doc: str | None = None

    def describe(self, *, examples: bool = True) -> dict:
        doc = self.doc if self.doc is not None else (inspect.getdoc(self.fn) or "")
        return {
            "name": self.name,
            "signature": self.signature or signature_of(self.fn),
            "doc": doc if examples else strip_examples(doc),
            "kind": "primitive",
        }


def signature_of(fn: Callable[..., Any]) -> str:
    """``(a, b=1) -> dict`` with the annotations evaluated (a module's ``from __future__
    import annotations`` would otherwise quote them)."""
    try:
        return str(inspect.signature(fn, eval_str=True))
    except Exception:
        return str(inspect.signature(fn))


def base_tier(tier: str) -> tuple[str, bool]:
    """``(the primitive tier, whether docstring examples are kept)`` of a ``code.api`` tier."""
    if tier not in TIERS:
        raise ValueError(f"unknown code tier {tier!r}; one of {list(TIERS)}")
    return registry.base_tier(tier), not tier.startswith(registry.NO_EXAMPLES)


def registry_primitives(
    api: registry.CodeApi,
    rpc: Mapping[str, Callable[..., Any]],
    *,
    move_m: Callable[[str, dict], float] | None = None,
    after: Callable[[registry.Primitive], None] | None = None,
    check: Callable[[str, dict], None] | None = None,
    reply: Callable[[str, Any], Any] | None = None,
) -> list[Primitive]:
    """The runner's primitives for a server's declared registry: one stub per declared primitive
    whose calls go through ``api.resolve`` (declared name, parameters, tier) to the registered RPC
    method. Positional arguments fill the declared parameters in order. ``move_m(method, kwargs)``
    estimates a call's translation for the run's cap; ``check(method, kwargs)`` raises to refuse a
    call before it runs; ``after(primitive)`` runs after every mutating call (frames for the
    episode video); ``reply(method, result)`` is what the program receives of the method's result
    (the facade method is the tools' own; this drops what a program must not see, such as object
    state in a raw observation, or bulk it need not carry, such as a motion's video frames)."""
    out: list[Primitive] = []
    # One runner entry per (tier, primitive): a call resolves in the tier it was offered in.
    for tier in (
        "high",
        "low",
        "raw",
        "privileged",
        "low+privileged",
        "raw+privileged",
    ):
        for p in api.primitives(tier):
            out.append(
                Primitive(
                    p.name,
                    _registry_call(api, rpc, p, tier, after, reply),
                    (tier,),
                    move_m=(
                        lambda a, k, _p=p, _t=tier: move_m(
                            *api.resolve(_p.name, _bind(_p, a, k), _t)
                        )
                    )
                    if move_m
                    else None,
                    check=(
                        lambda a, k, _p=p, _t=tier: check(
                            *api.resolve(_p.name, _bind(_p, a, k), _t)
                        )
                    )
                    if check
                    else None,
                    privileged=tier == "privileged",
                    signature=_registry_signature(p),
                    doc=_registry_doc(p),
                )
            )
    return out


def _bind(p: registry.Primitive, args: tuple, kwargs: dict) -> dict:
    names = list(p.params)
    if len(args) > len(names):
        raise TypeError(
            f"{p.name}() takes at most {len(names)} positional arguments ({len(args)} given)"
        )
    bound = dict(zip(names, args))
    dup = [k for k in kwargs if k in bound]
    if dup:
        raise TypeError(f"{p.name}() got multiple values for {', '.join(dup)}")
    bound.update(kwargs)
    return bound


def _registry_call(
    api, rpc, p: registry.Primitive, tier: str | None, after, reply=None
):
    def call(*args, **kwargs):
        method, kw = api.resolve(p.name, _bind(p, args, kwargs), tier)
        out = rpc[method](**kw)
        if after is not None and p.mutating:
            after(p)
        return out if reply is None else reply(method, out)

    call.__name__ = call.__qualname__ = p.name
    return call


def _registry_signature(p: registry.Primitive) -> str:
    parts = [
        f"{k}: {v.type}" if v.required else f"{k}: {v.type} = None"
        for k, v in p.params.items()
    ]
    return f"({', '.join(parts)})"


def _registry_doc(p: registry.Primitive) -> str:
    lines = [p.doc.strip()]
    if p.params:
        lines += ["", "Args:"]
        for k, v in p.params.items():
            kind = v.type if v.required else f"{v.type}, optional"
            lines.append(f"    {k} ({kind}): {v.description}".rstrip(": "))
    if p.mutating:
        lines += ["", "Moves the robot."]
    return "\n".join(lines)


strip_examples = registry.strip_examples


def jsonable(value: Any, cap: int = ARRAY_CAP, str_cap: int | None = None) -> Any:
    """A JSON-able copy: arrays become lists (or a shape stub past ``cap`` elements),
    numpy scalars plain numbers, strings cut at ``str_cap``, anything else its ``repr``."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        if str_cap is not None and len(value) > str_cap:
            return f"{value[:str_cap]}...[{len(value) - str_cap} more chars]"
        return value
    if isinstance(value, np.ndarray):
        if value.size > cap:
            return {"ndarray": str(value.dtype), "shape": list(value.shape)}
        return jsonable(value.tolist(), cap, str_cap)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): jsonable(v, cap, str_cap) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v, cap, str_cap) for v in value]
    return repr(value)[:LOG_STR_CAP]


def _values(value: Any) -> int:
    """How many plain values ``value`` holds, at any depth (an empty container counts as one)."""
    if isinstance(value, dict):
        return max(1, sum(_values(v) for v in value.values()))
    if isinstance(value, (list, tuple)):
        return max(1, sum(_values(v) for v in value))
    return 1


def logged(value: Any) -> Any:
    """An argument as the call log shows it: ``jsonable``, and past :data:`LOG_VALUES` values a
    list becomes its length and first item and a dict keeps its first keys, each value cut so."""
    if isinstance(value, dict):
        out = {str(k): logged(v) for k, v in list(value.items())[:LOG_VALUES]}
        if len(value) > LOG_VALUES:
            out["..."] = f"{len(value) - LOG_VALUES} more keys"
        return out
    if isinstance(value, (list, tuple)):
        if _values(value) > LOG_VALUES:
            return {"list": len(value), "first": logged(value[0])}
        return [logged(v) for v in value]
    return jsonable(value, LOG_VALUES, LOG_STR_CAP)


def _cap(text: str, tail: bool = False) -> str:
    data = text.encode("utf-8", "replace")
    if len(data) <= OUTPUT_CAP:
        return text
    if tail:  # a traceback: its last line is the error
        kept = data[-OUTPUT_CAP:].decode("utf-8", "ignore")
        return f"[truncated {len(data) - OUTPUT_CAP} bytes]\n{kept}"
    head = data[:OUTPUT_CAP].decode("utf-8", "ignore")
    return f"{head}\n[truncated {len(data) - OUTPUT_CAP} bytes]"


# ---------------------------------------------------------------------------
# The wire: JSON both ways. Arrays travel as {"__ndarray__": dtype, "shape": [...], "data":
# base64}; a dtype outside WIRE_DTYPES is refused. Anything else non-JSON is its repr.


def encode(value: Any, strict: bool = False) -> Any:
    """``value`` as JSON-able data with arrays kept intact (see the module docstring).
    Anything else is its ``repr``, or a TypeError when ``strict`` (the program's arguments:
    a primitive must not silently get a string for an object)."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.ndarray):
        if str(value.dtype) not in WIRE_DTYPES:
            raise TypeError(f"an array of dtype {value.dtype} cannot cross the pipe")
        data = np.ascontiguousarray(value)
        return {
            "__ndarray__": str(data.dtype),
            "shape": list(data.shape),
            "data": base64.b64encode(data.tobytes()).decode("ascii"),
        }
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): encode(v, strict) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(v, strict) for v in value]
    if strict:
        raise TypeError(
            f"an argument of type {type(value).__name__} cannot cross the pipe; pass "
            "numbers, strings, lists, dicts or numeric arrays"
        )
    return repr(value)[:LOG_STR_CAP]


def decode(value: Any) -> Any:
    """The inverse of :func:`encode`; a malformed array stub is a ValueError."""
    if isinstance(value, dict):
        if "__ndarray__" in value:
            dtype = value.get("__ndarray__")
            shape = value.get("shape")
            data = value.get("data")
            if (
                dtype not in WIRE_DTYPES
                or not isinstance(shape, list)
                or not all(isinstance(n, int) and n >= 0 for n in shape)
                or not isinstance(data, str)
            ):
                raise ValueError("malformed array on the pipe")
            raw = base64.b64decode(data, validate=True)
            arr = np.frombuffer(raw, dtype=np.dtype(dtype))
            if arr.size != math.prod(shape):
                raise ValueError("array bytes do not match its shape")
            return arr.reshape(shape).copy()
        return {k: decode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [decode(v) for v in value]
    return value


def _send(conn, message: Any, strict: bool = False) -> None:
    conn.send_bytes(json.dumps(encode(message, strict)).encode("utf-8"))


def _recv(conn) -> Any:
    """The next message; ``OSError("bad message length")`` when it is over MAX_MESSAGE."""
    return decode(json.loads(conn.recv_bytes(MAX_MESSAGE).decode("utf-8")))


def scrub_env(env: Mapping[str, str]) -> dict[str, str]:
    """``env`` without the variables :data:`SECRET_ENV_PATTERN` matches."""
    return {k: v for k, v in env.items() if not SECRET_ENV_PATTERN.search(k)}


# ---------------------------------------------------------------------------
# Helpers (--code-helpers): CaP-X's skill library, control_reduced_skill_library.py:44-56.
# Pure numpy; none of them moves the robot. They run inside the child.


def rotation_matrix_to_quaternion(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to a unit quaternion [w, x, y, z] (Sheppard's method)."""
    R = np.asarray(R, dtype=np.float64)
    tr = np.trace(R)
    if tr > 0:
        S = np.sqrt(tr + 1.0) * 2
        w, x, y, z = (
            0.25 * S,
            (R[2, 1] - R[1, 2]) / S,
            (R[0, 2] - R[2, 0]) / S,
            (R[1, 0] - R[0, 1]) / S,
        )
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (
            (R[2, 1] - R[1, 2]) / S,
            0.25 * S,
            (R[0, 1] + R[1, 0]) / S,
            (R[0, 2] + R[2, 0]) / S,
        )
    elif R[1, 1] > R[2, 2]:
        S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (
            (R[0, 2] - R[2, 0]) / S,
            (R[0, 1] + R[1, 0]) / S,
            0.25 * S,
            (R[1, 2] + R[2, 1]) / S,
        )
    else:
        S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (
            (R[1, 0] - R[0, 1]) / S,
            (R[0, 2] + R[2, 0]) / S,
            (R[1, 2] + R[2, 1]) / S,
            0.25 * S,
        )
    return np.array([w, x, y, z])


def decompose_transform(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a 4x4 homogeneous transform into (position (3,), quaternion [w, x, y, z])."""
    T = np.asarray(T, dtype=np.float64)
    return T[:3, 3], rotation_matrix_to_quaternion(T[:3, :3])


def depth_to_point_cloud(depth_img: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    """Depth map (H, W) in metres + 3x3 K -> (H, W, 3) points in the camera frame."""
    depth_img = np.asarray(depth_img, dtype=np.float64)
    if depth_img.ndim == 3:
        depth_img = depth_img[:, :, 0]
    K = np.asarray(intrinsics, dtype=np.float64)
    h, w = depth_img.shape
    y_grid, x_grid = np.mgrid[0:h, 0:w]
    z = depth_img
    x = (x_grid - K[0, 2]) * z / K[0, 0]
    y = (y_grid - K[1, 2]) * z / K[1, 1]
    return np.dstack((x, y, z))


def mask_to_world_points(
    mask: np.ndarray, depth: np.ndarray, intrinsics: np.ndarray, extrinsics: np.ndarray
) -> np.ndarray:
    """Pixels of a binary mask (H, W) -> (N, 3) world points (extrinsics: 4x4 cam-to-world);
    pixels without depth (<= 0) are dropped."""
    mask = np.asarray(mask)
    depth = np.asarray(depth, dtype=np.float64)
    if depth.ndim == 3:
        depth = depth[:, :, 0]
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return np.empty((0, 3))
    z = depth[ys, xs]
    valid = z > 0
    ys, xs, z = ys[valid], xs[valid], z[valid]
    K = np.asarray(intrinsics, dtype=np.float64)
    x_cam = (xs - K[0, 2]) * z / K[0, 0]
    y_cam = (ys - K[1, 2]) * z / K[1, 1]
    points_cam = np.stack([x_cam, y_cam, z], axis=-1)
    hom = np.hstack([points_cam, np.ones((len(points_cam), 1))])
    return (np.asarray(extrinsics, dtype=np.float64) @ hom.T).T[:, :3]


def pixel_to_world_point(
    u: int, v: int, z: float, intrinsics: np.ndarray, extrinsics: np.ndarray
) -> np.ndarray:
    """One pixel (u = column, v = row) at depth z (m) -> [x, y, z] in the world frame."""
    K = np.asarray(intrinsics, dtype=np.float64)
    p_cam = np.array([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z, 1.0])
    return (np.asarray(extrinsics, dtype=np.float64) @ p_cam)[:3]


def transform_points(points: np.ndarray, transform_matrix: np.ndarray) -> np.ndarray:
    """Apply a 4x4 transform to (N, 3) or (H, W, 3) points; same shape back."""
    points = np.asarray(points, dtype=np.float64)
    flat = points.reshape(-1, 3)
    hom = np.hstack((flat, np.ones((flat.shape[0], 1))))
    out = (np.asarray(transform_matrix, dtype=np.float64) @ hom.T).T
    return out[:, :3].reshape(points.shape)


def interpolate_segment(
    p1: np.ndarray, p2: np.ndarray, step: float = 0.03
) -> list[np.ndarray]:
    """Waypoints from p1 to p2 (both included) at most ``step`` metres apart."""
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    dist = np.linalg.norm(p2 - p1)
    if dist < 1e-6:
        return [p1]
    n = int(np.ceil(dist / step))
    return [p1 + (p2 - p1) * t for t in np.linspace(0, 1, n + 1)]


def normalize_vector(v: np.ndarray) -> np.ndarray:
    """v / |v| (v itself when |v| < 1e-6)."""
    v = np.asarray(v, dtype=np.float64)
    norm = np.linalg.norm(v)
    return v if norm < 1e-6 else v / norm


def select_top_down_grasp(
    grasps: np.ndarray,
    scores: np.ndarray,
    cam_to_world: np.ndarray,
    vertical_threshold: float = 0.8,
) -> tuple:
    """Best-scoring grasp (N, 4, 4, camera frame) whose approach axis (gripper +z) points
    down in the world at least ``vertical_threshold``: (4x4 world grasp, score), or (None, -inf)."""
    best, best_score = None, -np.inf
    world_z = np.array([0.0, 0.0, 1.0])
    T = np.asarray(cam_to_world, dtype=np.float64)
    for g_camera, score in zip(np.asarray(grasps, dtype=np.float64), scores):
        g_world = T @ g_camera
        if -np.dot(g_world[:3, 2], world_z) > vertical_threshold and score > best_score:
            best, best_score = g_world, float(score)
    return best, best_score


HELPERS: dict[str, Callable[..., Any]] = {
    f.__name__: f
    for f in (
        rotation_matrix_to_quaternion,
        decompose_transform,
        depth_to_point_cloud,
        mask_to_world_points,
        pixel_to_world_point,
        transform_points,
        interpolate_segment,
        normalize_vector,
        select_top_down_grasp,
    )
}


#: ``obs/voxel_map`` (--code-value-map): the value map a program composes and plans through
#: (``utils/voxel_map.py``). A group of its own, so --code-helpers stays CaP-X's nine.
VALUE_MAP_HELPERS: dict[str, Callable[..., Any]] = {"value_map": value_map}

#: The helper groups ``code.helpers`` describes, and every helper a child may be given.
HELPER_GROUPS = {"capx": HELPERS, "value_map": VALUE_MAP_HELPERS}
ALL_HELPERS = {**HELPERS, **VALUE_MAP_HELPERS}


def describe_helpers(group: str = "capx") -> list[dict]:
    """``code.helpers``: the helpers of ``group`` (``capx``, the default: --code-helpers' nine;
    ``value_map``: --code-value-map's one)."""
    if group not in HELPER_GROUPS:
        raise ValueError(
            f"unknown helper group {group!r}; one of {', '.join(HELPER_GROUPS)}"
        )
    return [
        {
            "name": name,
            "signature": signature_of(fn),
            "doc": inspect.getdoc(fn) or "",
            "kind": "helper",
        }
        for name, fn in HELPER_GROUPS[group].items()
    ]


def reserved_names(primitives) -> frozenset[str]:
    """The names no tool of a harness may have (``utils/tool_check.py``), besides Python's own: the globals
    every program has, the helpers, and ``primitives``, the names of a robot's primitives of every tier."""
    return frozenset({"np", "math", "RESULT", *ALL_HELPERS, *primitives})


def _load_tool(name: str, source: str) -> Callable[..., Any]:
    """The function of tool ``name``, defined in a namespace of its own with ``np`` and ``math``: it sees no
    primitive, no helper, no other tool and nothing of the program. Only the sandboxed child calls this."""
    scope: dict[str, Any] = {"__name__": f"tool_{name}", "np": np, "math": math}
    exec(compile(source, f"<tool {name}>", "exec"), scope, scope)  # noqa: S102
    return scope[name]


def _bound(fn: Callable[..., Any], stubs: dict[str, Callable[..., Any]]):
    """Skill ``fn`` as the program calls it: its ``robot`` is what it names, the program's own stubs of the primitives
    and the tools and skills loaded before it, each counted as the program's own call of it is."""
    robot = types.SimpleNamespace(**stubs)

    @functools.wraps(fn)
    def call(*args, **kwargs):
        return fn(robot, *args, **kwargs)

    return call


def _counted(fn: Callable[..., Any], counts: dict[str, int], name: str):
    """``fn`` as the program gets it: every call of it is counted."""

    @functools.wraps(fn)
    def call(*args, **kwargs):
        counts[name] += 1
        return fn(*args, **kwargs)

    return call


#: The most calls of one tool a child is believed to have made.
MAX_TOOL_CALLS = 2**53


def _tool_calls(reported: Any, sent: list[str]) -> dict[str, int] | None:
    """The calls of each tool that was sent, from a child's word for them; None unless it gives every one a
    whole number of 0 or more. A name that was not sent is dropped."""
    if not isinstance(reported, dict):
        return None
    out: dict[str, int] = {}
    for name in sent:
        n = reported.get(name)
        if type(n) is not int or not 0 <= n <= MAX_TOOL_CALLS:
            return None
        out[name] = n
    return out


# ---------------------------------------------------------------------------
# Process isolation (Linux; best effort elsewhere)

#: The unprivileged uids a root server runs its programs as: one per server, held by an
#: flock on ``<lock dir>/pi-embodied-sandbox-<uid>.lock`` for the server's lifetime, so a
#: sweep of "every process of the sandbox uid" only ever hits this server's program.
SANDBOX_UID_BASE = 61000
SANDBOX_UID_COUNT = 256
#: ``PI_EMBODIED_CODE_UID``: a fixed uid for the programs, or ``none`` to keep the server's
#: uid (an explicit opt-out: run the program unisolated, see :func:`code_isolation_error`).
SANDBOX_UID_ENV = "PI_EMBODIED_CODE_UID"
#: Set truthy to allow code mode when the program cannot be given a uid of its own (a non-root
#: server, or one off Linux, that is isolated another way -- a container or VM). See
#: :func:`code_isolation_error`.
ALLOW_UNISOLATED_ENV = "PI_EMBODIED_CODE_ALLOW_UNISOLATED"
#: Set truthy to let a caller on *another host* run programs unisolated here when
#: :func:`code_isolation_error` refuses (its pi's keys are not in this host's processes, but every
#: file of this server's uid on this host, and the environment of every other process of that uid
#: -- the shell that started it, a bridge started from it; on Linux their memory too -- stays
#: readable to its programs). Decided per call from the transport's peer address
#: (:meth:`CodeRunner.remote_waiver`); a same-host caller is never waived.
REMOTE_OK_ENV = "PI_EMBODIED_CODE_REMOTE_OK"
#: Modules imported before the child drops its uid: afterwards a root server's interpreter
#: (e.g. under /root, mode 0700) may be unreadable, so later imports can fail.
PRELOAD = tuple(
    "array bisect cmath collections copy dataclasses datetime decimal enum fractions "
    "functools heapq itertools json math numbers operator pprint random re statistics "
    "string struct textwrap time typing numpy.linalg numpy.random numpy.fft".split()
)
PRELOAD_OPTIONAL = ("scipy.spatial.transform",)
PR_SET_DUMPABLE = 4

_sandbox_lock: Any = None
_sandbox_uid: int | None = None


def _prctl_dumpable_off() -> bool:
    """``prctl(PR_SET_DUMPABLE, 0)``: other processes of this uid can no longer read this
    process's /proc/<pid>/environ, /proc/<pid>/mem or ptrace it. Linux only."""
    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        return libc.prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) == 0
    except (OSError, AttributeError):
        return False


def _proc_isolation_relevant() -> bool:
    """Whether a same-uid process here can also read another's memory through ``/proc`` (Linux
    with ``/proc``). Off Linux it can still read another's environment (macOS: the process
    arguments sysctl), not its memory."""
    return sys.platform.startswith("linux") and os.path.isdir("/proc")


def is_local_address(addr: str | None) -> bool:
    """Whether a peer address is this host's own: loopback, unspecified, an IPv4-mapped loopback,
    or an address one of this host's interfaces holds (a UDP socket can bind to it), so a pi on
    this host reaching the server by its FQDN, LAN or tailnet address is local. Anything that is
    not an IP address (no peer known, a stub) counts as local: nothing says it is remote."""
    if not addr:
        return True
    host = addr.split("%", 1)[0]
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return True
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        ip = mapped
    if ip.is_loopback or ip.is_unspecified:
        return True
    family = socket.AF_INET6 if ip.version == 6 else socket.AF_INET
    try:
        with socket.socket(family, socket.SOCK_DGRAM) as probe:
            probe.bind((addr if ip.version == 6 else str(ip), 0))
        return True
    except OSError:
        return False


def unisolated_allowed() -> str | None:
    """The operator's opt-out from isolation (``PI_EMBODIED_CODE_UID=none`` or a truthy
    ``PI_EMBODIED_CODE_ALLOW_UNISOLATED``) as ``NAME=value`` (the value trimmed and lowercased),
    else None."""
    if os.environ.get(SANDBOX_UID_ENV, "").strip().lower() == "none":
        return f"{SANDBOX_UID_ENV}=none"
    allow = os.environ.get(ALLOW_UNISOLATED_ENV, "").strip().lower()
    if allow in ("1", "true", "yes", "on"):
        return f"{ALLOW_UNISOLATED_ENV}={allow}"
    return None


def code_isolation_error() -> str | None:
    """Why ``code.run`` must refuse to run a program here, or ``None`` when it may.

    A program is isolated when it runs under the sandbox uid (:func:`sandbox_uid`: one a root
    server on Linux found unused, or the one ``PI_EMBODIED_CODE_UID`` names, which the operator
    keeps for the programs alone). Without one it runs as this server's uid: it can open every
    file that uid can (pi's stored API keys among them) and read the environment of that uid's
    other processes (the launching pi's API keys); on Linux, through ``/proc``, their memory too
    whenever such a process is dumpable, a flag of *that* process this server cannot set. So code
    mode is refused on every platform unless the program gets the sandbox uid -- except when the
    operator has explicitly opted out (``PI_EMBODIED_CODE_UID=none`` or
    ``PI_EMBODIED_CODE_ALLOW_UNISOLATED=1``, :func:`unisolated_allowed`), for a server isolated
    another way (a container or VM)."""
    if sandbox_uid() is not None:
        return None
    if unisolated_allowed() is not None:
        return None
    uid = os.getuid() if hasattr(os, "getuid") else "?"
    if uid == 0 and _proc_isolation_relevant():
        return (
            "run_code refused: no sandbox uid is free on this host (the uids "
            f"{SANDBOX_UID_BASE}-{SANDBOX_UID_BASE + SANDBOX_UID_COUNT - 1} are held by other "
            "servers), so the program would run as root. Stop a server, or name an unused uid with "
            f"{SANDBOX_UID_ENV}=<uid>."
        )
    return (
        "run_code refused: only a root env server on Linux can run the program under a uid of "
        f"its own; this one runs as uid {uid}, so the program would share it and could "
        f"{_exposure()}. Run the server as root on Linux, or -- only if it is isolated another "
        f"way (a container or VM) -- set {ALLOW_UNISOLATED_ENV}=1 (or {SANDBOX_UID_ENV}=none) to "
        "allow it unisolated."
    )


def _exposure() -> str:
    """What a program that shares the server's uid can reach on this host."""
    if _proc_isolation_relevant():
        return (
            "open every file that uid can and read the environment (the launching pi's API keys "
            "among them) and the memory of that uid's other processes through /proc"
        )
    return (
        "open every file that uid can and read the environment of that uid's other processes "
        "(the launching pi's API keys among them)"
    )


def sandbox_uid() -> int | None:
    """The uid this server's programs run as, or None (not root, not Linux, or disabled)."""
    global _sandbox_lock, _sandbox_uid
    if _sandbox_uid is not None:
        return _sandbox_uid
    fixed = os.environ.get(SANDBOX_UID_ENV, "").strip()
    if fixed.lower() == "none":
        return None
    if not hasattr(os, "getuid") or os.getuid() != 0 or not os.path.isdir("/proc"):
        return None
    if fixed:
        # A uid of the programs' own: a number above 0 (0 is root's, and nothing else names a uid).
        uid = int(fixed) if fixed.isdecimal() else 0
        if uid <= 0:
            return None
        _sandbox_uid = uid
        return _sandbox_uid
    taken = take_uid()
    if taken is None:
        return None
    _sandbox_lock, _sandbox_uid = taken
    return _sandbox_uid


def take_uid() -> tuple[int, int] | None:
    """A uid of the sandbox's range that no server holds and no process has, with the lock that holds it: a file
    descriptor, and the uid is free again once it is closed. None when there is none. For a root server on Linux."""
    import fcntl

    lock_dir = "/run/lock" if os.path.isdir("/run/lock") else tempfile.gettempdir()
    for uid in range(SANDBOX_UID_BASE, SANDBOX_UID_BASE + SANDBOX_UID_COUNT):
        path = os.path.join(lock_dir, f"pi-embodied-sandbox-{uid}.lock")
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            continue
        if _uid_processes(uid):
            # A leftover of a server that died without its sweep: take the next uid.
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
            continue
        return fd, uid
    return None


def _proc_status(pid: int) -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                k, _, v = line.partition(":")
                out[k] = v.strip()
    except OSError:
        pass
    return out


def _pids() -> list[int]:
    try:
        return [int(p) for p in os.listdir("/proc") if p.isdigit()]
    except OSError:
        return []


def _uid_processes(uid: int) -> list[int]:
    """Live processes with ``uid`` as any of their real / effective / saved uids."""
    out = []
    for pid in _pids():
        st = _proc_status(pid)
        uids = st.get("Uid", "").split()
        if str(uid) in uids[:3] and not st.get("State", "").startswith("Z"):
            out.append(pid)
    return out


def _tree(root: int) -> set[int]:
    """``root``'s descendants (by parent pid) and every process in its session or group."""
    table = {}
    for pid in _pids():
        try:
            with open(f"/proc/{pid}/stat") as f:
                fields = f.read().rsplit(")", 1)[1].split()
        except (OSError, IndexError):
            continue
        if fields[0] == "Z":
            continue
        table[pid] = (int(fields[1]), int(fields[2]), int(fields[3]))  # ppid, pgrp, sid
    found = {p for p, (_, pgrp, sid) in table.items() if pgrp == root or sid == root}
    frontier = {root} | found
    while frontier:
        nxt = {p for p, (ppid, _, _) in table.items() if ppid in frontier} - found
        found |= nxt
        frontier = nxt
    found.discard(os.getpid())
    return found


def kill_tree(pid: int | None, uid: int | None) -> None:
    """SIGKILL the child's session and group, its descendants and, when it ran under the
    sandbox uid, every process of that uid (which catches double-forked orphans), until
    none is left. Called before the child is reaped, so its pid is not reused meanwhile."""
    if pid is None:
        return
    with contextlib.suppress(OSError):
        os.killpg(pid, signal.SIGKILL)
    if not os.path.isdir("/proc"):
        return
    for _ in range(50):
        victims = _tree(pid) | (set(_uid_processes(uid)) if uid is not None else set())
        if not victims:
            return
        for v in victims:
            with contextlib.suppress(OSError):
                os.kill(v, signal.SIGKILL)
        time.sleep(0.02)


# ---------------------------------------------------------------------------
# The child


class _CappedReader:
    """Drain a pipe on a thread, keeping its first :data:`OUTPUT_CAP` bytes and counting the
    rest (read and discarded, so the writer never blocks on a full pipe)."""

    def __init__(self, stream) -> None:
        self._stream = stream
        self._kept = bytearray()
        self._dropped = 0
        self._thread = threading.Thread(
            target=self._drain, daemon=True, name="run_code-stderr"
        )
        self._thread.start()

    def _drain(self) -> None:
        with contextlib.suppress(OSError, ValueError):
            while True:
                chunk = self._stream.read1(65536)
                if not chunk:
                    return
                room = OUTPUT_CAP - len(self._kept)
                self._kept += chunk[: max(0, room)]
                self._dropped += max(0, len(chunk) - max(0, room))

    def text(self, wait_s: float = 2.0) -> str:
        self._thread.join(wait_s)
        with contextlib.suppress(OSError, ValueError):
            self._stream.close()
        out = bytes(self._kept).decode("utf-8", "replace")
        if self._dropped:
            out += f"\n[truncated {self._dropped} bytes]"
        return out


def _mapped_bytes() -> int:
    """The process's virtual size (Linux: VmSize; 0 elsewhere)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmSize:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def _set_limit(which: int, soft: int, hard: int) -> None:
    try:
        import resource

        resource.setrlimit(which, (soft, hard))
    except (ImportError, ValueError, OSError):
        # Not every platform accepts every limit (macOS refuses RLIMIT_AS); best effort.
        pass


def _stub(conn, name: str) -> Callable[..., Any]:
    def call(*args, **kwargs):
        try:
            _send(conn, ["call", name, list(args), dict(kwargs)], strict=True)
        except TypeError as exc:
            raise TypeError(f"{name}(): {exc}") from None
        kind, payload = _recv(conn)
        if kind == "ok":
            return payload
        if kind == "limit":
            raise CodeLimitError(payload)
        raise RuntimeError(payload)

    call.__name__ = call.__qualname__ = name
    return call


def _drop_privileges(uid: int) -> None:
    """Become ``uid`` (and gid ``uid``, no supplementary groups) for good; refuse to go on
    if it did not take."""
    os.setgroups([])
    os.setresgid(uid, uid, uid)
    os.setresuid(uid, uid, uid)
    if os.getresuid() != (uid, uid, uid) or os.getresgid() != (uid, uid, uid):
        raise SystemExit("run_code: could not drop privileges")
    try:
        os.setuid(0)
    except PermissionError:
        return
    raise SystemExit("run_code: privileges came back")


def _child_entry(fd: int) -> None:
    """``python -c`` entry of the child: the setup arrives as the first pipe message."""
    from multiprocessing.connection import Connection

    conn = Connection(fd)
    setup = json.loads(conn.recv_bytes(MAX_MESSAGE).decode("utf-8"))
    _child_main(
        conn,
        setup["code"],
        setup["names"],
        setup["helpers"],
        setup["limits"],
        setup["cwd"],
        setup.get("uid"),
        setup.get("tools"),
    )


def _child_main(
    conn,
    code: str,
    names: list[str],
    helpers: list[str],
    limits: dict,
    cwd: str,
    uid: int | None = None,
    tools: list[dict] | None = None,
):
    """The child: stdin off, preloaded modules, rlimits, the sandbox uid, a temp cwd, stubs
    for the tier's primitives, the harness's tools, then the program; nothing else of the server
    is in its globals. A tool is loaded here, after the limits and the uid drop, and a tool that
    does not load ends the run before the program starts, with an error that names it."""
    import importlib
    import resource

    with contextlib.suppress(OSError):
        null = os.open(os.devnull, os.O_RDONLY)
        os.dup2(null, 0)
        os.close(null)
    if uid is not None:  # only a dropped uid may be unable to import later
        for name in (*PRELOAD, *PRELOAD_OPTIONAL):
            with contextlib.suppress(ImportError):
                importlib.import_module(name)
    cap = _mapped_bytes() + limits["as_bytes"]
    _set_limit(resource.RLIMIT_AS, cap, cap)
    used = resource.getrusage(resource.RUSAGE_SELF)
    cpu = int(math.ceil(used.ru_utime + used.ru_stime)) + limits["cpu_s"]
    _set_limit(resource.RLIMIT_CPU, cpu, cpu + 5)
    _set_limit(resource.RLIMIT_FSIZE, limits["fsize_bytes"], limits["fsize_bytes"])
    if uid is not None:
        _drop_privileges(uid)
    # No new processes or threads: every clone counts against NPROC and the uid already has
    # this process (root is exempt, hence the uid drop above).
    _set_limit(resource.RLIMIT_NPROC, 1, 1)
    os.chdir(cwd)
    os.environ["HOME"] = cwd
    g: dict[str, Any] = {"__name__": "__main__", "RESULT": None, "np": np, "math": math}
    for name in names:
        g[name] = _stub(conn, name)
    for name in helpers:
        g[name] = ALL_HELPERS[name]
    out, err = io.StringIO(), io.StringIO()
    tb: str | None = None
    counts: dict[str, int] = {tool["name"]: 0 for tool in tools or []}
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        for tool in tools or []:
            try:
                fn = _load_tool(tool["name"], tool["source"])
                given = [*tool.get("uses", ()), *tool.get("skills", ())]
                if given:
                    # A skill: the stubs as they are now, whatever the program does to its names. What it calls of
                    # the other tools was loaded before it (the parent sends them in that order).
                    fn = _bound(fn, {n: g[n] for n in given})
                g[tool["name"]] = _counted(fn, counts, tool["name"])
            except BaseException as exc:  # whatever its text raised as it was defined
                tb = (
                    f"{traceback.format_exc()}\ntool `{tool['name']}` failed to load "
                    f"({type(exc).__name__}): no line of the program ran"
                )
                break
        if tb is None:
            try:
                exec(compile(code, "<run_code>", "exec"), g, g)
            except BaseException:  # the program's own failure, whatever it raised
                tb = traceback.format_exc()
    result = jsonable(g.get("RESULT"))
    if len(json.dumps(result).encode("utf-8")) > OUTPUT_CAP:
        result = {"truncated": f"RESULT is over {OUTPUT_CAP} bytes; return less"}
    _send(
        conn,
        [
            "done",
            {
                "stdout": _cap(out.getvalue()),
                "stderr": _cap(err.getvalue()),
                "traceback": None if tb is None else _cap(tb, tail=True),
                "result": result,
                **({} if tools is None else {"tools": counts}),
            },
        ],
    )
    conn.close()


#: Set to 1 in the child's environment (:func:`child_env`).
SINGLE_THREAD_ENV = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def child_env(env: Mapping[str, str], cwd: str) -> dict[str, str]:
    """The child's whole environment, built explicitly (the server's own ``os.environ`` is
    never modified): ``env`` scrubbed, the services root on PYTHONPATH, HOME the temp dir."""
    out = scrub_env(env)
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out["PYTHONPATH"] = os.pathsep.join(
        p for p in (root, out.get("PYTHONPATH", "")) if p
    )
    out["HOME"] = cwd
    out["PYTHONDONTWRITEBYTECODE"] = "1"
    # One BLAS/OpenMP thread: the child's numpy import would otherwise start a pool per core
    # (64 on the 208-core box) that spins while the program computes and charges RLIMIT_CPU
    # ~25x faster than the wall clock, so a busy program died of SIGXCPU long before its timeout.
    out.update(dict.fromkeys(SINGLE_THREAD_ENV, "1"))
    return out


def _malformed(reason: str) -> _Outcome:
    return _Outcome("died", f"it sent a malformed message ({reason})")


@dataclass(frozen=True)
class _Outcome:
    kind: str
    reason: str = ""


# ---------------------------------------------------------------------------
# The parent


def _nonfinite(value: Any, depth: int = 0) -> bool:
    """Whether ``value`` holds a NaN or an infinity (numbers, numeric arrays, lists, dicts)."""
    if depth > 64:
        return False
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, np.integer)):
        return False
    if isinstance(value, (float, np.floating)):
        return not math.isfinite(float(value))
    if isinstance(value, np.ndarray):
        return value.dtype.kind in "fc" and not bool(np.isfinite(value).all())
    if isinstance(value, dict):
        return any(_nonfinite(v, depth + 1) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_nonfinite(v, depth + 1) for v in value)
    return False


def _parse(msg: Any) -> tuple[str, Any]:
    """A child message as ``("done", fields)`` or ``("call", (name, args, kwargs))``; a
    ValueError names what is wrong with anything else."""
    if not isinstance(msg, list) or not msg or not isinstance(msg[0], str):
        raise ValueError("not a [kind, ...] list")
    if msg[0] == "done":
        if len(msg) != 2 or not isinstance(msg[1], dict):
            raise ValueError("done without its fields")
        done = msg[1]
        for k in ("stdout", "stderr"):
            if not isinstance(done.get(k, ""), str):
                raise ValueError(f"done.{k} is not a string")
        if not isinstance(done.get("traceback"), (str, type(None))):
            raise ValueError("done.traceback is not a string")
        result = jsonable(done.get("result"))
        if len(json.dumps(result).encode("utf-8")) > OUTPUT_CAP:
            result = {"truncated": f"RESULT is over {OUTPUT_CAP} bytes; return less"}
        return "done", {
            "stdout": done.get("stdout", ""),
            "stderr": done.get("stderr", ""),
            "traceback": done.get("traceback"),
            "result": result,
            # The child's word for how often each tool was called: CodeRunner.run believes what it can.
            "tools": done.get("tools"),
        }
    if msg[0] == "call":
        if len(msg) != 4:
            raise ValueError("call is not [call, name, args, kwargs]")
        _, name, args, kwargs = msg
        if not isinstance(name, str) or not isinstance(args, list):
            raise ValueError("call name / args of the wrong type")
        if not isinstance(kwargs, dict):
            raise ValueError("call kwargs is not an object")
        return "call", (name, tuple(args), kwargs)
    raise ValueError(f"unknown message kind {msg[0][:40]!r}")


#: The most control steps one recorded run keeps (:class:`StepRecord`).
RECORD_MAX_STEPS = 2000


class StepRecord:
    """The control steps of one program, for the Flywheel (``code.run``'s ``record``).

    The facade adds every env step it takes while :attr:`on` (its tools' own record is per call,
    and a program makes many). A run over ``cap`` steps keeps none: part of an episode would read
    as the whole of one. pi takes the steps afterwards in slices (``code.recorded``); a slice handed
    out is let go here.
    """

    def __init__(self, cap: int = RECORD_MAX_STEPS) -> None:
        self.on = False
        self.cap = cap
        self.count = 0
        self._steps: list[Any] = []

    def begin(self) -> None:
        self.on, self.count, self._steps = True, 0, []

    def end(self) -> dict:
        self.on = False
        return {"steps": self.count, "complete": self.count <= self.cap}

    def add(self, step: dict) -> None:
        if not self.on:
            return
        self.count += 1
        if self.count <= self.cap:
            self._steps.append(step)
        else:
            self._steps = []

    def take(self, start: int, count: int) -> list:
        """Steps ``start`` to ``start + count`` of the last run, each handed out once."""
        if self.on:
            raise RuntimeError("code.recorded: the program is still running")
        start, count = int(start), int(count)
        if start < 0 or count < 1:
            raise ValueError("code.recorded: start is at least 0 and count at least 1")
        out = self._steps[start : start + count]
        if any(s is None for s in out):
            raise ValueError("code.recorded: these steps were handed out already")
        self._steps[start : start + count] = [None] * len(out)
        return out


class CodeRunner:
    """``code.api`` / ``code.run`` over a facade's primitives.

    ``stop_requested`` is the facade's; ``on_timeout`` is called once when a run hits its
    wall-clock timeout (the facade issues a stop to the robot); ``begin`` / ``finish`` bracket
    a run for the facade's bookkeeping (``finish`` returns fields merged into the result:
    steps taken, the latest observation, frames). :attr:`active` is true while a run
    executes (the facade refuses other business calls meanwhile).
    """

    def __init__(
        self,
        primitives: list[Primitive],
        *,
        stop_requested: Callable[[], bool] = lambda: False,
        on_timeout: Callable[[], None] | None = None,
        begin: Callable[[], None] | None = None,
        finish: Callable[[], dict] | None = None,
        primitive_thread: bool = True,
        on_abandon: Callable[[str], None] | None = None,
        on_released: Callable[[str], None] | None = None,
        peer: Callable[[], str | None] | None = None,
        snapshot: Callable[[], Any] | None = None,
        restore: Callable[[Any], None] | None = None,
        steps: Callable[[], int | None] | None = None,
        record: StepRecord | None = None,
    ) -> None:
        self._primitives = list(primitives)
        # Where the facade keeps a program's control steps (None: it keeps none).
        self._record = record
        # The env steps the running program has taken, by the facade's own count (None: it keeps
        # none): ``run``'s ``max_steps`` needs it, and ``preflight`` says whether it is there.
        self._steps = steps
        # A simulator's facade that can put its episode back (utils/sim_snapshot.py) gives both:
        # ``run``'s ``rehearse`` needs them, and ``preflight`` says whether they are there.
        self._snapshot = snapshot
        self._restore = restore
        #: The running call's peer address as the transport saw it (the facade's ``active_peer``;
        #: None: unknown, which counts as local). Read per call by :meth:`remote_waiver`.
        self._peer = peer
        # Primitives run on a worker thread so the run's deadline can abandon one that never
        # returns. A server whose backend needs every call on one thread (MainThreadServeMixin)
        # passes False: its primitives run on the calling thread and cannot be abandoned.
        self._primitive_thread = primitive_thread
        # An abandoned primitive keeps running: ``on_abandon(name)`` halts the robot the moment
        # it is abandoned (the facade stops motion in flight and refuses any later motion),
        # ``on_released(name)`` runs once its thread has returned (stop again, then lift).
        self._on_abandon = on_abandon
        self._on_released = on_released
        self._abandoned: list[threading.Thread] = []
        self._stop_requested = stop_requested
        self._on_timeout = on_timeout
        self._begin = begin
        self._finish = finish
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._uid: int | None = None
        self._abort = threading.Event()
        self._active = False
        # The floor of the isolation: no process of this uid may read this one's memory or
        # /proc/<pid>/environ (the server's API keys), whether or not the uid drop happens.
        _prctl_dumpable_off()

    @property
    def active(self) -> bool:
        """Whether a run is executing (its program may be calling the server)."""
        return self._active

    @property
    def wedged(self) -> str | None:
        """The primitive an earlier run abandoned while it still runs on its server thread,
        else None. Python cannot interrupt a thread, so the server must not run another call
        until it returns (it may still touch the env): the facade refuses business calls."""
        with self._lock:
            self._abandoned = [t for t in self._abandoned if t.is_alive()]
            return (
                self._abandoned[0].name.removeprefix("run_code:")
                if self._abandoned
                else None
            )

    def primitives(self, tier: str, privileged: bool = False) -> list[Primitive]:
        """The tier's primitives. ``privileged=True`` with the high tier is the privileged tier.
        A primitive listed without a registry (its tiers name only high / low) is offered in the
        privileged tier when it is high or privileged, and outside it only when not privileged."""
        base, _ = base_tier(tier)
        if privileged and base == "high":
            base = "privileged"
        elif privileged and base in ("low", "raw"):
            base = f"{base}+privileged"
        plain = base.removesuffix("+privileged")
        with_truth = base == "privileged" or base.endswith("+privileged")
        out: dict[str, Primitive] = {}
        for p in self._primitives:
            if base in p.tiers:
                out[p.name] = p
            elif (
                base == "privileged"
                and "privileged" not in p.tiers
                and ("high" in p.tiers or p.privileged)
            ):
                out.setdefault(p.name, p)
            elif with_truth and plain in p.tiers and not any("+" in t for t in p.tiers):
                # A primitive listed without a registry: its tier with the privileged ones.
                out.setdefault(p.name, p)
        return [
            p
            for p in out.values()
            if with_truth or "privileged" in p.tiers or not p.privileged
        ]

    def api(
        self, tier: str = "high", helpers: bool = False, privileged: bool = False
    ) -> list[dict]:
        """``[{name, signature, doc, kind}]`` of what a program may call in ``tier``."""
        _, examples = base_tier(tier)
        out = [p.describe(examples=examples) for p in self.primitives(tier, privileged)]
        if helpers:
            out.extend(describe_helpers())
        return out

    def tools(self, tools: list[dict]) -> list[dict]:
        """``code.tools``: ``[{name, signature, doc, sha256, kind}]`` of a harness's tools, a list of
        ``{name, source, sha256}``, or a ValueError that says why one is refused
        (``utils/tool_check.py``). A tool may not have the name of a primitive of any tier of this
        robot. Nothing of a tool runs here. A skill (a tool that takes ``robot``) has ``kind`` ``skill``
        and ``uses``, the primitives it calls, each one of this robot's in some tier, and ``skills``, the
        others of the list it calls, where it calls any."""
        known = {p.name for p in self._primitives}
        described = tool_check.check_all(tools, reserved_names(known))
        for d in described:
            unknown = [n for n in d.get("uses", ()) if n not in known]
            if unknown:
                raise tool_check.ToolError(
                    f"skill `{d['name']}` calls {', '.join(unknown)}, which this robot has in no tier "
                    "and which is no other tool of the run"
                )
        return [{**d, "kind": "skill" if "uses" in d else "tool"} for d in described]

    def remote_waiver(self) -> str | None:
        """Why this call may run a program although :func:`code_isolation_error` refuses, else
        None: the call comes from another host (the transport's peer address is neither loopback
        nor one of this host's own, :func:`is_local_address`; what the caller says about itself
        is not consulted) *and* the operator set ``PI_EMBODIED_CODE_REMOTE_OK`` on this server,
        accepting that the program can still open every file of the server's uid here and read
        that uid's other processes (their environment; on Linux their memory too).
        Decided per call, never remembered: a later same-host caller is refused as usual."""
        peer = self._peer() if self._peer is not None else None
        if is_local_address(peer):
            return None
        if os.environ.get(REMOTE_OK_ENV, "").strip().lower() not in (
            "1",
            "true",
            "yes",
            "on",
        ):
            return None
        return f"remote caller {peer} ({REMOTE_OK_ENV} set)"

    def _refusal(self) -> str | None:
        """Why this call's programs are refused (:func:`code_isolation_error`, unless
        :meth:`remote_waiver`), with the remote caller's way out named when it applies."""
        error = code_isolation_error()
        if error is None or self.remote_waiver() is not None:
            return None
        peer = self._peer() if self._peer is not None else None
        if not is_local_address(peer):
            error += (
                f" This caller is on another host ({peer}): set {REMOTE_OK_ENV}=1 on the server "
                "to let its programs run unisolated here (every file of this server's uid on this "
                "host, and the environment of its other processes, stays readable to them)."
            )
        return error

    def preflight(self, remote: bool | None = None) -> dict:
        """Code mode's start check (``code.preflight``), before the robot resets or an operator
        confirms anything: ``{"isolated", "error"}``. ``isolated`` is whether a program runs under
        the sandbox uid (:func:`sandbox_uid`), which the answer then names (``uid``; servers
        before it answered ``isolated`` true whenever nothing was refused, so pi reads true only
        with ``uid``); ``error`` says why every program would be refused
        (:func:`code_isolation_error`); ``unisolated`` names the operator's opt-out a program runs
        under without it (:func:`unisolated_allowed`) and the uid it then runs as, ``waived`` why a
        refusal does not apply to this caller (:meth:`remote_waiver`). ``remote`` is what older pi
        said about itself; it is ignored -- the server decides from the call's peer address.
        Only a server that can rehearse a program (:meth:`run`'s ``rehearse``) adds
        ``rehearse`` true, only one that counts a program's env steps (``max_steps``)
        ``max_steps`` true, and only one that can hand them back (``record``) ``record`` true."""
        out = self._preflight()
        if self.can_rehearse:
            out["rehearse"] = True
        if self.counts_steps:
            out["max_steps"] = True
        if self._record is not None:
            out["record"] = True
        return out

    @property
    def counts_steps(self) -> bool:
        """Whether the facade counts the env steps of a program."""
        return self._steps is not None and self._steps() is not None

    @property
    def can_rehearse(self) -> bool:
        """Whether the facade gave both halves of a snapshot."""
        return self._snapshot is not None and self._restore is not None

    def _preflight(self) -> dict:
        uid = sandbox_uid()
        if uid is not None:
            return {"isolated": True, "error": None, "uid": uid}
        allowed = unisolated_allowed()
        if allowed is not None:
            own = os.getuid() if hasattr(os, "getuid") else "?"
            return {
                "isolated": False,
                "error": None,
                "unisolated": f"{allowed}: programs run as this server's uid {own}",
            }
        waived = self.remote_waiver()
        if waived is not None:
            return {"isolated": False, "error": None, "waived": waived}
        return {"isolated": False, "error": self._refusal()}

    def abort(self) -> None:
        """Kill the running child (a ``stop`` while a run executes); no-op when idle."""
        self._abort.set()
        with self._lock:
            proc, uid = self._proc, self._uid
        if proc is not None:
            kill_tree(proc.pid, uid)

    def run(
        self,
        code: str,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        tier: str = "high",
        max_calls: int = DEFAULT_MAX_CALLS,
        max_move_m: float | None = None,
        helpers: bool = False,
        privileged: bool = False,
        tools: list[dict] | None = None,
        value_map: bool = False,
        rehearse: bool = False,
        max_steps: int | None = None,
        record: bool = False,
    ) -> dict:
        """Run ``code`` (:meth:`_run`), or with ``rehearse`` run it and put the simulator back.

        A rehearsal is the same run in the same simulator, between the facade's ``snapshot``
        and ``restore``: the result is what the program did and where the episode would then
        be (``finish``'s fields, without the video frames), and the episode is where it was.
        It adds ``rehearsed`` true. A server without a snapshot refuses it before anything
        runs. One thing is not put back: a primitive that outlived the run on its server
        thread (``abandoned``) is still stepping, so the state is left as it is and the result
        says ``restored`` false; that server refuses every later call anyway.

        ``record`` keeps the program's control steps for ``code.recorded``; the result then has
        ``recorded``: how many there were, and whether all were kept (:class:`StepRecord`).
        """
        if record is not True and record is not False:
            raise ValueError("record must be true or false")
        if record and self._record is None:
            raise ValueError("record: this env server does not keep a program's steps")
        if record and rehearse:
            raise ValueError("record: a rehearsal is no part of the episode")
        if rehearse is not True and rehearse is not False:
            raise ValueError("rehearse must be true or false")
        if max_steps is not None:
            if (
                isinstance(max_steps, bool)
                or not isinstance(max_steps, int)
                or max_steps < 1
            ):
                raise ValueError("max_steps must be a whole number of at least 1")
            if not self.counts_steps:
                raise ValueError(
                    "max_steps: this env server does not count the env steps of a program"
                )
        args = (code, timeout_s, tier, max_calls, max_move_m, helpers, privileged)
        extra = {"tools": tools, "value_map": value_map, "max_steps": max_steps}
        if record:
            self._record.begin()
            try:
                result = self._run(*args, **extra)
            finally:
                kept = self._record.end()
            return {**result, "recorded": kept}
        if not rehearse:
            return self._run(*args, **extra)
        if not self.can_rehearse:
            raise ValueError(
                "rehearse: this env server cannot put its simulator back where it was "
                "(it has no snapshot), so a program can only be run"
            )
        token = self._snapshot()
        restored = False
        try:
            result = self._run(*args, **extra)
        finally:
            if self.wedged is None:
                self._restore(token)
                restored = True
        result.pop("frames", None)
        result["rehearsed"] = True
        if not restored:
            result["restored"] = False
        return result

    def _run(
        self,
        code: str,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        tier: str = "high",
        max_calls: int = DEFAULT_MAX_CALLS,
        max_move_m: float | None = None,
        helpers: bool = False,
        privileged: bool = False,
        tools: list[dict] | None = None,
        value_map: bool = False,
        max_steps: int | None = None,
    ) -> dict:
        """Run ``code`` in a fresh subprocess; see the module docstring for the limits.

        ``max_steps`` (pi's ``--replan-every steps:N``) refuses every primitive call once the
        program has taken that many env steps: the primitive that reaches it runs to its end.
        ``value_map`` binds :data:`VALUE_MAP_HELPERS` as ``helpers`` binds CaP-X's nine.
        ``tools`` are a harness's (``[{name, source, sha256}]``, see :meth:`tools`): checked again
        here, before anything starts, and bound in the program's globals beside the primitives.

        Result: ``status`` (``ran``, ``error``: the program raised, was stopped or broke the
        pipe protocol, ``timeout``), ``stdout``, ``stderr`` (8 KB each), ``traceback``,
        ``error`` (its last line), ``result`` (the program's ``RESULT`` variable, JSON-able),
        ``calls`` (the primitive log), ``n_calls``, ``move_m``, ``limit`` (the budget that
        refused a call, if any), ``cancelled`` (a stop arrived), ``stop_issued`` (a timeout
        stopped the robot), ``ms``, plus ``finish``'s fields (always, whatever the child did).
        Only with ``tools``: ``tools``, how often the program called each (``{name: n}``), which is
        the sandboxed child's own word and null when it was killed before it gave it.
        """
        if not isinstance(code, str) or not code.strip():
            raise ValueError("code must be a non-empty string")
        timeout_s = float(timeout_s)
        if not (timeout_s > 0) or not math.isfinite(timeout_s):
            raise ValueError("timeout_s must be positive")
        if max_move_m is not None and not (float(max_move_m) >= 0):
            raise ValueError("max_move_m must be a non-negative number")
        described = None if tools is None else self.tools(tools)
        tool_names = None if described is None else [d["name"] for d in described]
        refusal = self._refusal()
        if refusal is not None:
            raise CodeIsolationError(refusal)
        stuck = self.wedged
        if stuck is not None:
            raise RuntimeError(
                f"run_code refused: primitive {stuck} of an earlier run never returned and still "
                "runs on its server thread; restart the env server"
            )
        allowed = self.primitives(tier, privileged)
        names = [p.name for p in allowed]
        for d in described or ():
            absent = [n for n in d.get("uses", ()) if n not in names]
            if absent:
                raise tool_check.ToolError(
                    f"skill `{d['name']}` calls {', '.join(absent)}, which this run's {tier} tier does not have"
                )
        helper_names = [
            *(HELPERS if helpers else ()),
            *(VALUE_MAP_HELPERS if value_map else ()),
        ]
        started = time.monotonic()
        state = _Run(
            max_calls=int(max_calls),
            max_move_m=max_move_m,
            deadline=started + timeout_s,
            max_steps=max_steps,
        )
        uid = sandbox_uid()
        _prctl_dumpable_off()
        cwd = tempfile.mkdtemp(prefix="run_code-")
        if uid is not None:
            os.chown(cwd, uid, uid)
        parent_conn, child_conn = multiprocessing.Pipe()
        setup = {
            "code": code,
            "names": names,
            "helpers": helper_names,
            "limits": {
                "as_bytes": RLIMIT_AS_BYTES,
                "cpu_s": int(math.ceil(timeout_s)) + 2,
                "fsize_bytes": RLIMIT_FSIZE_BYTES,
            },
            "cwd": cwd,
            "uid": uid,
        }
        if tools is not None:
            source = {t["name"]: t["source"] for t in tools}
            by_name = {d["name"]: d for d in described or ()}
            setup["tools"] = [
                {
                    "name": name,
                    "source": source[name],
                    "uses": by_name[name].get("uses", []),
                    "skills": by_name[name].get("skills", []),
                }
                for name in tool_check.call_order(described or [])
            ]
        if self._begin:
            self._begin()
        with self._lock:
            self._abort.clear()
            self._active = True
            self._uid = uid
        proc: subprocess.Popen | None = None
        fd_err: _CappedReader | None = None
        outcome = _Outcome("died", "it did not start")
        try:
            fd = child_conn.fileno()
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    "from pi_embodied_services.utils.code_exec import _child_entry; "
                    f"_child_entry({fd})",
                ],
                pass_fds=(fd,),
                env=child_env(os.environ, cwd),
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                # fd 2 (os.write, C extensions, a crash before the program's own capture) goes
                # through the same 8 KB cap as its sys.stderr, never to the server's stderr.
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
            fd_err = _CappedReader(proc.stderr)
            with self._lock:
                self._proc = proc
            child_conn.close()
            if not self._abort.is_set():
                parent_conn.send_bytes(json.dumps(setup).encode("utf-8"))
            outcome = self._serve(parent_conn, proc, allowed, state)
        except Exception as exc:  # never lose the run's accounting (finish below)
            outcome = _Outcome("died", f"{type(exc).__name__}: {exc}"[:500])
        finally:
            kill_tree(proc.pid if proc is not None else None, uid)
            if proc is not None:
                with contextlib.suppress(Exception):
                    proc.kill()
                with contextlib.suppress(Exception):
                    proc.wait(5)
            with self._lock:
                self._proc = None
                self._active = False
            parent_conn.close()
            child_conn.close()
            shutil.rmtree(cwd, ignore_errors=True)
        done = state.done or {}
        err_text = done.get("stderr", "")
        extra = fd_err.text() if fd_err is not None else ""
        if extra:
            err_text = f"{err_text}\n{extra}" if err_text else extra
        result: dict[str, Any] = {
            "status": "ran",
            "stdout": _cap(done.get("stdout", "")),
            "stderr": _cap(err_text),
            "traceback": done.get("traceback"),
            "error": None,
            "result": done.get("result"),
            "calls": state.log,
            "n_calls": state.calls,
            "move_m": round(state.moved, 5),
            "timeout_s": timeout_s,
            "ms": int((time.monotonic() - started) * 1000),
        }
        if state.limit:
            result["limit"] = state.limit
        if tool_names is not None:
            result["tools"] = _tool_calls(done.get("tools"), tool_names)
        if outcome.kind == "abandoned":
            result["status"] = "timeout"
            result["abandoned"] = outcome.reason
            result["stop_issued"] = True
            result["error"] = (
                f"primitive {outcome.reason} did not return {ABANDON_GRACE_S:g} s after the "
                f"run's {timeout_s:g} s timeout (it ignores stop): the program was killed and the "
                "primitive's server thread abandoned; this server refuses further calls until it "
                "returns (restart it)"
            )
            self._issue_stop(state)
        elif outcome.kind == "timeout":
            result["status"] = "timeout"
            result["error"] = (
                f"the program ran past its {timeout_s:g} s timeout and was killed"
            )
            result["stop_issued"] = True
            self._issue_stop(state)
        elif outcome.kind == "oversized":
            result["status"] = "error"
            result["error"] = (
                f"the program sent a message over {MAX_MESSAGE >> 20} MB and was killed"
            )
        elif outcome.kind == "cancelled":
            result["status"] = "error"
            result["cancelled"] = True
            result["error"] = "stopped: the run was aborted"
        elif outcome.kind == "died":
            result["status"] = "error"
            rc = proc.returncode if proc is not None else None
            result["error"] = (
                f"the code process was killed: {outcome.reason}"
                if outcome.reason
                else f"the code process exited unexpectedly (exit code {rc})"
            )
        elif done.get("traceback"):
            result["status"] = "error"
            lines = done["traceback"].rstrip().splitlines()
            result["error"] = (lines[-1] if lines else "the program failed")[:2000]
        if self._finish:
            result.update(self._finish())
        return result

    def _issue_stop(self, state: _Run) -> None:
        """Stop the robot once per run (the timeout: from the timer inside a primitive, or
        after the child was killed)."""
        with self._lock:
            if state.stop_issued:
                return
            state.stop_issued = True
        if self._on_timeout:
            self._on_timeout()

    def _gone(self, proc: subprocess.Popen) -> _Outcome:
        return _Outcome("cancelled" if self._abort.is_set() else "died")

    def _serve(
        self, conn, proc: subprocess.Popen, allowed: list[Primitive], state: _Run
    ) -> _Outcome:
        """Answer the child's primitive calls until it is done, times out, is aborted, dies or
        breaks the protocol (the child's failure: the run's accounting is kept)."""
        by_name = {p.name: p for p in allowed}
        deadline = state.deadline
        while True:
            now = time.monotonic()
            if state.stop_issued or now >= deadline:
                return _Outcome("timeout")
            if self._abort.is_set():
                return _Outcome("cancelled")
            try:
                ready = conn.poll(min(0.05, deadline - now))
            except (EOFError, OSError):
                return self._gone(proc)
            if not ready:
                if proc.poll() is None:
                    continue
                # The child has exited. What it wrote just before (its done message) may have
                # arrived after the poll above timed out: read the pipe before declaring the
                # child gone (an exited child's pipe is readable: its data, then EOF).
                try:
                    if not conn.poll(0):
                        return self._gone(proc)
                except (EOFError, OSError):
                    return self._gone(proc)
            try:
                raw = conn.recv_bytes(MAX_MESSAGE)
            except (EOFError, OSError) as exc:
                if "bad message length" in str(exc):
                    return _Outcome("oversized")
                return self._gone(proc)
            try:
                kind, payload = _parse(decode(json.loads(raw.decode("utf-8"))))
            except (ValueError, TypeError, RecursionError, MemoryError) as exc:
                return _malformed(f"{type(exc).__name__}: {exc}"[:200])
            if kind == "done":
                state.done = payload
                return _Outcome("done")
            name, args, kwargs = payload
            try:
                reply = self._call(by_name, name, args, kwargs, state)
            except RecursionError:
                return _malformed("arguments nested too deeply")
            if state.abandoned is not None:
                return _Outcome("abandoned", state.abandoned)
            # The timeout's stop may have aborted this run too: it is still a timeout.
            if state.stop_issued or time.monotonic() >= deadline:
                return _Outcome("timeout")
            if self._abort.is_set():
                return _Outcome("cancelled")
            try:
                data = json.dumps(encode(reply)).encode("utf-8")
            except (TypeError, ValueError, RecursionError) as exc:
                why = f"{name} returned a value that cannot cross the pipe: {exc}"[:500]
                state.log[-1]["error"] = why
                data = json.dumps(["error", why]).encode("utf-8")
            try:
                conn.send_bytes(data)
            except (BrokenPipeError, OSError):
                return self._gone(proc)

    def _invoke(self, prim: Primitive, args, kwargs, state: _Run):
        """Run one primitive under the run's deadline. On a worker thread (the default), wait
        at most until :data:`ABANDON_GRACE_S` past the deadline (or past an abort); a primitive
        still running then is abandoned (:class:`_Abandoned`): Python cannot interrupt a thread,
        so it is left running and :attr:`wedged` reports it."""

        def work():
            with call_deadline(state.deadline):
                return prim.fn(*args, **kwargs)

        if not self._primitive_thread:
            return work()
        box: dict[str, Any] = {}

        def target():
            try:
                box["out"] = work()
            except BaseException as exc:  # handed to the waiting thread
                box["exc"] = exc

        th = threading.Thread(target=target, daemon=True, name=f"run_code:{prim.name}")
        th.start()
        limit = state.deadline + ABANDON_GRACE_S
        aborted_at: float | None = None
        while True:
            th.join(0.05)
            if not th.is_alive():
                break
            now = time.monotonic()
            if self._abort.is_set() and aborted_at is None:
                aborted_at = now
            if now >= limit or (
                aborted_at is not None and now >= aborted_at + ABANDON_GRACE_S
            ):
                with self._lock:
                    self._abandoned.append(th)
                self._halt_abandoned(prim.name, th)
                raise _Abandoned(prim.name)
        if "exc" in box:
            exc = box["exc"]
            if isinstance(exc, Exception):
                raise exc
            raise RuntimeError(f"{prim.name} ended with {type(exc).__name__}")
        return box.get("out")

    def _halt_abandoned(self, name: str, th: threading.Thread) -> None:
        """Halt the robot now, and lift the halt only after the abandoned thread returned."""
        if self._on_abandon is not None:
            try:
                self._on_abandon(name)
            except Exception:
                traceback.print_exc()

        def watch() -> None:
            th.join()
            if self._on_released is not None:
                try:
                    self._on_released(name)
                except Exception:
                    traceback.print_exc()

        threading.Thread(
            target=watch, daemon=True, name=f"run_code-watch:{name}"
        ).start()

    def _call(
        self, by_name: dict[str, Primitive], name: str, args, kwargs, state: _Run
    ):
        entry: dict[str, Any] = {
            "name": name[:LOG_STR_CAP],
            "args": [logged(a) for a in args],
            "kwargs": logged(dict(kwargs)),
        }
        state.log.append(entry)
        prim = by_name.get(name)
        if prim is None:
            entry["error"] = f"{name[:LOG_STR_CAP]} is not a primitive of this tier"
            return ("error", entry["error"])
        if self._stop_requested():
            entry["error"] = "stopped: a stop was requested"
            self._abort.set()
            return ("error", entry["error"])
        if state.calls >= state.max_calls:
            state.limit = "max_calls"
            entry["error"] = entry["refused"] = (
                f"call budget exhausted: at most {state.max_calls} primitive calls per run_code"
            )
            return ("limit", entry["error"])
        if state.max_steps is not None and self._steps is not None:
            taken = self._steps() or 0
            if taken >= state.max_steps:
                state.limit = "max_steps"
                entry["error"] = entry["refused"] = (
                    f"step budget exhausted: {taken} env steps taken, the planner decides again "
                    f"after {state.max_steps}"
                )
                return ("limit", entry["error"])
        # Before any accounting: a NaN would pass every budget comparison (and poison the
        # accumulated translation, so that every later move passed the cap too).
        if _nonfinite(args) or _nonfinite(kwargs):
            entry["error"] = (
                f"ValueError: {name}() got a non-finite number (NaN or inf)"
            )
            return ("error", entry["error"])
        if prim.check is not None:
            try:
                prim.check(args, kwargs)
            except Exception as exc:
                entry["error"] = f"{type(exc).__name__}: {exc}"[:2000]
                return ("error", entry["error"])
        move = 0.0
        if prim.move_m is not None:
            try:
                move = float(prim.move_m(args, kwargs))
            except Exception as exc:  # a malformed argument: the primitive reports it
                entry["error"] = f"{type(exc).__name__}: {exc}"[:2000]
                return ("error", entry["error"])
            if not math.isfinite(move) or move < 0:
                entry["error"] = (
                    f"ValueError: {name}() commands a non-finite translation"
                )
                return ("error", entry["error"])
            if (
                state.max_move_m is not None
                and state.moved + move > state.max_move_m + 1e-9
            ):
                state.limit = "max_move_m"
                entry["error"] = entry["refused"] = (
                    f"move budget exhausted: this call moves {move:.3f} m, {state.moved:.3f} m "
                    f"already moved, at most {state.max_move_m:g} m per run_code"
                )
                return ("limit", entry["error"])
        state.calls += 1
        t0 = time.monotonic()
        # The wall clock holds inside the primitive too: when the deadline passes while it
        # runs, the robot gets its stop now (the primitive returns through it), not after;
        # and every outbound RPC it makes is bounded by what is left (utils/rpc/deadline.py).
        timer = threading.Timer(
            max(0.0, state.deadline - t0), self._issue_stop, args=(state,)
        )
        timer.daemon = True
        timer.start()
        try:
            out = self._invoke(prim, args, kwargs, state)
        except _Abandoned:
            entry["ms"] = int((time.monotonic() - t0) * 1000)
            entry["error"] = entry["abandoned"] = (
                f"{name} did not return {ABANDON_GRACE_S:g} s after the run's deadline (it "
                "ignores stop); its server thread was abandoned"
            )
            state.abandoned = name
            return ("error", entry["error"])
        except Exception as exc:
            entry["ms"] = int((time.monotonic() - t0) * 1000)
            entry["error"] = f"{type(exc).__name__}: {exc}"[:2000]
            return ("error", entry["error"])
        finally:
            timer.cancel()
        entry["ms"] = int((time.monotonic() - t0) * 1000)
        if move:
            state.moved += move
            entry["move_m"] = round(move, 5)
        if isinstance(out, dict) and out.get("cancelled"):
            entry["cancelled"] = True
        return ("ok", out)


class _Run:
    """One run's budget and log."""

    def __init__(
        self,
        *,
        max_calls: int,
        max_move_m: float | None,
        deadline: float,
        max_steps: int | None = None,
    ) -> None:
        self.max_calls = max_calls
        self.max_steps = max_steps
        self.max_move_m = None if max_move_m is None else float(max_move_m)
        self.deadline = deadline
        self.calls = 0
        self.moved = 0.0
        self.limit: str | None = None
        self.log: list[dict] = []
        self.done: dict | None = None
        self.stop_issued = False
        self.abandoned: str | None = None


class CodeRunMixin:
    """``code.run`` and ``code.helpers`` for an env facade (an :class:`RpcFacade` subclass; mix
    it in ahead of the facade's bases) that declares its registry with ``register_code_api``.

    It holds what every such server must: the RPC token (a program could otherwise call the
    server's port itself), the refusal of other business calls while a program runs
    (``_exclusive_call_active``) and the kill of the program on ``stop`` (``_on_stop``). The
    facade calls :meth:`_install_code_run` at the end of its ``_register_rpc`` with its hooks
    (:func:`registry_primitives`, :class:`CodeRunner`); a timed-out program gets the robot a
    stop like an abort would send.
    """

    REQUIRE_TOKEN = True
    _code: CodeRunner | None = None
    #: Set by a facade that adds each env step it takes to it (``code.run``'s ``record``).
    _run_record: StepRecord | None = None

    def _install_code_run(
        self,
        api: registry.CodeApi,
        *,
        move_m: Callable[[str, dict], float] | None = None,
        after: Callable[[registry.Primitive], None] | None = None,
        check: Callable[[str, dict], None] | None = None,
        reply: Callable[[str, Any], Any] | None = None,
        begin: Callable[[], None] | None = None,
        finish: Callable[[], dict] | None = None,
        snapshot: Callable[[], Any] | None = None,
        restore: Callable[[Any], None] | None = None,
    ) -> CodeRunner:
        from pi_embodied_services.utils.rpc.main_thread_serve import (
            MainThreadServeMixin,
        )

        self._code = CodeRunner(
            registry_primitives(
                api, self._rpc, move_m=move_m, after=after, check=check, reply=reply
            ),
            stop_requested=self.stop_requested,
            on_timeout=lambda: self.request_stop(),
            begin=begin,
            finish=finish,
            # A server that runs every call on its main thread (the simulators' GL / physics
            # contexts) runs the primitives there too: no worker thread, no abandonment.
            primitive_thread=not isinstance(self, MainThreadServeMixin),
            on_abandon=self._halt_for_abandoned,
            on_released=self._release_abandoned,
            # The call's peer address (the transport's): a caller on another host may be waived.
            peer=lambda: getattr(self, "active_peer", None),
            snapshot=snapshot,
            restore=restore,
            steps=self._code_steps,
            record=self._run_record,
        )
        if self._run_record is not None:
            self._rpc["code.recorded"] = self._run_record.take
        self._rpc["code.run"] = self._code.run
        self._rpc["code.preflight"] = self._code.preflight
        # It names the robot's primitives, so a manifest server serves it only once they are known.
        self._rpc["code.tools"] = self._code.tools
        self._rpc["code.helpers"] = describe_helpers
        self._readonly_methods.update({"code.helpers", "code.tools"})
        return self._code

    def _code_steps(self) -> int | None:
        """The env steps of the running program (``code.run``'s ``max_steps``): the facade's own
        count since its ``begin`` hook, ``_run_steps`` or ``_steps`` from ``_run_start``; None
        for a facade that keeps neither (a real arm counts no steps)."""
        own = getattr(self, "_run_steps", None)
        if own is not None:
            return int(own)
        steps, start = getattr(self, "_steps", None), getattr(self, "_run_start", None)
        return None if steps is None or start is None else int(steps) - int(start)

    def _halt_for_abandoned(self, name: str) -> None:
        # The abandoned primitive keeps running and would otherwise see no stop once code.run
        # returned (stop_requested is per call): halt motion for good, and stop what is in flight.
        self.halt_motion(
            f"run_code primitive {name} was abandoned and may still run; no motion until it returns"
        )
        self.request_stop()

    def _release_abandoned(self, name: str) -> None:
        # Its thread returned: stop anything it started on its way out, then lift the halt.
        self.request_stop()
        self.clear_motion_halt()

    #: Set by :meth:`_manifest_code_run`: the robot's manifest name, its capability check and hooks.
    _manifest_plan: tuple[str, Callable[[str], bool], dict] | None = None
    _manifest_done = False

    def _manifest_code_run(
        self,
        robot: str,
        *,
        have: Callable[[str], bool],
        move_m: Callable[[str, dict], float] | None = None,
        after: Callable[[registry.Primitive], None] | None = None,
        check: Callable[[str, dict], None] | None = None,
        reply: Callable[[str, Any], Any] | None = None,
        begin: Callable[[], None] | None = None,
        finish: Callable[[], dict] | None = None,
        snapshot: Callable[[], Any] | None = None,
        restore: Callable[[Any], None] | None = None,
    ) -> None:
        """Serve ``code.api`` and ``code.run`` from the robot's primitive manifest
        (components/manifest.py). The whitelist, ``code.api`` and the startup self-check are
        built once every RPC method is installed (perception and the planners are installed
        after ``_register_rpc``): at :meth:`serve`, or at the first ``code.*`` call."""
        self._manifest_plan = (
            robot,
            have,
            dict(
                move_m=move_m,
                after=after,
                check=check,
                reply=reply,
                begin=begin,
                finish=finish,
                snapshot=snapshot,
                restore=restore,
            ),
        )
        self._manifest_done = False
        self._rpc["code.api"] = lambda tier=None: self._manifest_ready()["code.api"](
            tier
        )
        self._rpc["code.run"] = lambda *a, **k: self._manifest_ready()["code.run"](
            *a, **k
        )
        # pi calls it first, when code mode starts (see CodeRunner.preflight).
        self._rpc["code.preflight"] = lambda *a, **k: self._manifest_ready()[
            "code.preflight"
        ](*a, **k)
        self._rpc["code.tools"] = lambda *a, **k: self._manifest_ready()["code.tools"](
            *a, **k
        )
        self._rpc["code.helpers"] = describe_helpers
        self._readonly_methods.update({"code.api", "code.helpers"})

    def _manifest_ready(self) -> dict:
        """Build the manifest's whitelist once: self-check the server (fail closed), serve
        ``code.api`` and install ``code.run``."""
        if self._manifest_plan is not None and not self._manifest_done:
            from pi_embodied_services.components import manifest as manifests

            robot, have, hooks = self._manifest_plan
            api = manifests.serve_code_api(self, manifests.load_manifest(robot), have)
            self._install_code_run(api, **hooks)
            self._manifest_done = True
        return self._rpc

    def serve(self, *args: Any, **kwargs: Any) -> Any:
        # The self-check runs before the port is bound: a server whose manifest does not match
        # its RPC methods never answers.
        self._manifest_ready()
        return super().serve(*args, **kwargs)

    def _on_stop(self, generation: int) -> None:
        super()._on_stop(generation)
        # A stop while a program runs kills its process; the primitive loops see stop_requested.
        if self._code is not None:
            self._code.abort()

    def _exclusive_call_active(self) -> bool:
        # While a program runs, only its own primitives (called in-process) touch the env,
        # and while a primitive an earlier run abandoned still runs (it may touch the env).
        return (
            self._code is not None
            and (self._code.active or self._code.wedged is not None)
        ) or super()._exclusive_call_active()


__all__ = [
    "CodeRunMixin",
    "registry_primitives",
    "DEFAULT_MAX_CALLS",
    "DEFAULT_TIMEOUT_S",
    "HELPERS",
    "MAX_MESSAGE",
    "OUTPUT_CAP",
    "SECRET_ENV_PATTERN",
    "TIERS",
    "CodeIsolationError",
    "CodeLimitError",
    "CodeRunner",
    "Primitive",
    "base_tier",
    "decode",
    "describe_helpers",
    "encode",
    "jsonable",
    "ABANDON_GRACE_S",
    "ALLOW_UNISOLATED_ENV",
    "REMOTE_OK_ENV",
    "child_env",
    "code_isolation_error",
    "is_local_address",
    "kill_tree",
    "sandbox_uid",
    "scrub_env",
    "strip_examples",
    "unisolated_allowed",
]
