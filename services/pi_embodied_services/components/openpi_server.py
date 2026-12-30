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
#
# The wire (metadata first, then one msgpack reply per request; a text frame is an error), the numpy
# encoding and resize_with_pad follow openpi's openpi_client package (Physical-Intelligence/openpi,
# Apache-2.0): websocket_client_policy.py, msgpack_numpy.py and image_tools.py.

"""A policy served over openpi's websocket protocol, as a VLA adapter (pi's ``--vla-adapter openpi``).

    python -m pi_embodied_services.components.openpi_server --policy ws://127.0.0.1:8000 --port 18850

The policy runs where its owner serves it (openpi's ``scripts/serve_policy.py``, or any server that speaks the same
protocol); no model is loaded here and no GPU is needed. This process answers ``vla.predict`` in the Pi0.5 wire format,
as the other adapters do (vla_adapter_base.py), and asks the policy for every chunk.

What the policy is sent and what comes back is declared in an embodiment file (``--embodiment``: ``libero``, or the
path of a JSON file), because the protocol itself says neither:

- ``request``: the keys of the policy's observation, each ``from`` one of ``main`` and ``wrist`` (the camera frames,
  resized with padding to ``size`` squared), ``state`` (its ``size`` is the state's dimension) and ``instruction``;
- ``actions``: the reply's ``key``, the ``dim`` of an action, how many actions of a chunk to ``execute`` before asking
  again, and ``limit``, the largest magnitude an action of this space can sensibly have;
- ``action_space``: one the robots execute (vla_adapter_base.py). The robot refuses another than its own;
- ``statistics``: ``server``, the only one there is: the policy normalises its input and un-normalises its output with
  its checkpoint's own statistics, as openpi's does.

A reply with another dimension, fewer actions than ``execute``, or a value that is not finite or beyond ``limit`` is an
error and nothing of it reaches the robot. That catches a policy of another robot, not one trained on another task.

The protocol names no checkpoint and takes no seed. ``vla.info`` therefore reports ``--model`` (what the operator says is
served) or the address, and ``seeded: false``; a call that asks for a seed is refused rather than answered as if it had
been used. A key for the server (``Authorization: Api-Key``) is read from ``$OPENPI_API_KEY``, and is not sent over a
plain ``ws://`` to another machine.
"""

from __future__ import annotations

import argparse
import inspect
import ipaddress
import json
import math
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np

from pi_embodied_services.components.vla_adapter_base import (
    ACTION_DIM,
    BRIDGE_EE_DELTA_EULER,
    LIBERO_OSC,
    ChunkVLAFacade,
    Frame,
)
from pi_embodied_services.components.vla_facade_base import inference_seed
from pi_embodied_services.utils.logging import get_logger

logger = get_logger("openpi_server")

EMBODIMENTS = Path(__file__).with_name("openpi_embodiments")
#: What a request key may be filled from, and whether it needs a ``size``.
SOURCES = {"main": True, "wrist": True, "state": True, "instruction": False}
ACTION_SPACES = (LIBERO_OSC, BRIDGE_EE_DELTA_EULER)
#: The largest message taken from a policy, bytes: a chunk of actions is a few kilobytes.
MAX_MESSAGE = 16 * 2**20
#: Together under the 120 s pi waits for a chunk; a policy that compiles at its first inference may need a warm-up call.
CONNECT_S, REPLY_S = 10.0, 95.0
API_KEY_ENV = "OPENPI_API_KEY"
_DTYPE = re.compile(r"^[<>|=]?(?:b1|[iu][1248]|f[248])$")


# ---------------------------------------------------------------------------
# msgpack with openpi's numpy extension
# ---------------------------------------------------------------------------


def _encode(obj: Any) -> Any:
    if isinstance(obj, np.ndarray) and _DTYPE.match(obj.dtype.str):
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }
    raise TypeError(f"a policy request cannot hold a {type(obj).__name__}")


def _dtype(value: Any) -> np.dtype:
    if not isinstance(value, str) or not _DTYPE.match(value):
        raise ValueError(f"an array of dtype {value!r:.40} is not read")
    return np.dtype(value)


def _decode(obj: dict) -> Any:
    if b"__ndarray__" in obj:
        dtype, shape, data = _dtype(obj.get(b"dtype")), obj.get(b"shape"), obj.get(b"data")  # fmt: skip
        if not (
            isinstance(shape, list)
            and len(shape) <= 8
            and all(type(n) is int and n >= 0 for n in shape)
            and isinstance(data, bytes)
            and math.prod(shape) * dtype.itemsize == len(data)
        ):
            raise ValueError("an array whose shape and bytes disagree")
        return np.frombuffer(data, dtype=dtype).reshape(shape)
    if b"__npgeneric__" in obj:
        return _dtype(obj.get(b"dtype")).type(obj.get(b"data"))
    return obj


def pack(obj: Any) -> bytes:
    import msgpack

    return msgpack.packb(obj, default=_encode)


def unpack(data: bytes) -> Any:
    """The message ``data`` holds. Arrays are rebuilt from plain numbers only: no object dtype, so nothing pickled."""
    import msgpack

    return msgpack.unpackb(data, object_hook=_decode, strict_map_key=False)


# ---------------------------------------------------------------------------
# The connection
# ---------------------------------------------------------------------------


class PolicyError(RuntimeError):
    """The policy server cannot be reached, answered with an error, or answered something else than asked."""


def _loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class OpenpiClient:
    """One connection to a policy server, opened at the first call and again after a failure. A call that failed is not
    repeated: its reply may still be on its way, which is why the connection is dropped with it."""

    def __init__(self, url: str, *, api_key: str | None = None, reply_s: float = REPLY_S):  # fmt: skip
        parts = urlsplit(url)
        if parts.scheme not in ("ws", "wss") or not parts.hostname or parts.username:
            raise ValueError(f"--policy must be ws://HOST:PORT or wss://HOST:PORT, not {url!r}")  # fmt: skip
        if api_key and parts.scheme == "ws" and not _loopback(parts.hostname):
            raise ValueError(
                f"${API_KEY_ENV} is not sent over plain ws:// to {parts.hostname}: use wss://, or a tunnel to this machine"
            )
        self._url, self._key, self._reply_s = url, api_key, reply_s
        #: Where the policy is, without a query that may hold a secret.
        self.url = f"{parts.scheme}://{parts.netloc}"
        self._ws: Any = None
        #: What the server said of itself when the connection opened (openpi's policy metadata; often empty).
        self.metadata: dict = {}

    def _open(self) -> None:
        try:
            from websockets.sync.client import connect
        except ImportError as exc:
            raise PolicyError(
                "the websockets and msgpack packages are missing: install the services' openpi-client extra"
            ) from exc
        # Never through a proxy the environment names (as the ROS 2 bridge's transport); websockets 14 has no such option.
        direct = {"proxy": None} if "proxy" in inspect.signature(connect).parameters else {}  # fmt: skip
        headers = {"Authorization": f"Api-Key {self._key}"} if self._key else None
        try:
            # Entered as a context manager, as websockets 17 asks; close() leaves it.
            self._ws = connect(
                self._url, compression=None, max_size=MAX_MESSAGE, open_timeout=CONNECT_S, additional_headers=headers, **direct
            ).__enter__()  # fmt: skip
            metadata = self._read(CONNECT_S)
        except PolicyError:
            raise
        except Exception as e:  # noqa: BLE001 - refused, unreachable, a failed handshake
            self.close()
            raise PolicyError(f"cannot reach a policy server at {self.url}: {type(e).__name__}: {e}") from None  # fmt: skip
        self.metadata = metadata

    def _read(self, timeout: float) -> dict:
        try:
            frame = self._ws.recv(timeout=timeout)
        except TimeoutError:
            self.close()
            raise PolicyError(f"the policy server at {self.url} did not answer in {timeout:g} s") from None  # fmt: skip
        except Exception as e:  # noqa: BLE001 - closed, or a frame over the limit
            self.close()
            raise PolicyError(f"the policy server at {self.url} closed the connection: {e}") from None  # fmt: skip
        if isinstance(frame, str):
            # openpi's server sends its traceback as text and closes; the last line says what was wrong.
            self.close()
            lines = frame.strip().splitlines() or ["(nothing)"]
            raise PolicyError(f"the policy failed: {lines[-1][:500]}")
        try:
            reply = unpack(frame)
        except Exception as e:  # noqa: BLE001 - msgpack has several of its own
            self.close()
            raise PolicyError(f"the policy server's message cannot be read: {e}") from None  # fmt: skip
        if not isinstance(reply, dict):
            self.close()
            raise PolicyError(f"the policy server sent a {type(reply).__name__}, not a map")  # fmt: skip
        return reply

    def infer(self, request: dict) -> dict:
        if self._ws is None:
            self._open()
        try:
            self._ws.send(pack(request))
        except Exception as e:  # noqa: BLE001 - the server closed since the last call
            self.close()
            raise PolicyError(f"the policy server at {self.url} is gone: {e}") from None
        return self._read(self._reply_s)

    def close(self) -> None:
        ws, self._ws = self._ws, None
        if ws is not None:
            ws.close()


# ---------------------------------------------------------------------------
# The embodiment
# ---------------------------------------------------------------------------


def _keys(tree: Any, keys: set[str], where: str) -> dict:
    if not isinstance(tree, dict) or set(tree) != keys:
        got = sorted(tree) if isinstance(tree, dict) else type(tree).__name__
        raise ValueError(f"{where} holds {', '.join(sorted(keys))}, not {got}")
    return tree


def _count(value: Any, where: str, most: int) -> int:
    if type(value) is not int or not 1 <= value <= most:
        raise ValueError(f"{where} must be a whole number from 1 to {most}, not {value!r}")  # fmt: skip
    return value


def parse_embodiment(tree: Any, where: str = "the embodiment") -> dict:
    """``tree``, checked (see the module doc); ValueError with the reason otherwise."""
    _keys(tree, {"action_space", "request", "actions", "statistics"}, where)
    if tree["action_space"] not in ACTION_SPACES:
        raise ValueError(
            f"{where}.action_space: the robots execute {' or '.join(ACTION_SPACES)}, not {tree['action_space']!r}"
        )
    if tree["statistics"] != "server":
        raise ValueError(
            f'{where}.statistics must be "server": the policy un-normalises its actions itself, not {tree["statistics"]!r}'
        )
    request = tree["request"]
    if not isinstance(request, dict) or not request:
        raise ValueError(f"{where}.request maps the policy's observation keys to what fills them")  # fmt: skip
    for key, item in request.items():
        source = item.get("from") if isinstance(item, dict) else None
        if source not in SOURCES:
            raise ValueError(f"{where}.request.{key}: from is one of {', '.join(SOURCES)}, not {source!r}")  # fmt: skip
        sized = SOURCES[source]
        _keys(item, {"from", "size"} if sized else {"from"}, f"{where}.request.{key}")
        if sized:
            _count(item["size"], f"{where}.request.{key}.size", 2048)
    used = [item["from"] for item in request.values()]
    if "main" not in used or "instruction" not in used:
        raise ValueError(f"{where}.request must send the main camera and the instruction")  # fmt: skip
    actions = _keys(tree["actions"], {"key", "dim", "execute", "limit"}, f"{where}.actions")  # fmt: skip
    if not isinstance(actions["key"], str) or not actions["key"]:
        raise ValueError(f"{where}.actions.key names the reply's actions")
    if actions["dim"] != ACTION_DIM:
        raise ValueError(f"{where}.actions.dim: {tree['action_space']} has {ACTION_DIM} values, not {actions['dim']!r}")  # fmt: skip
    _count(actions["execute"], f"{where}.actions.execute", 100)
    limit = actions["limit"]
    if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not (math.isfinite(limit) and limit > 0):  # fmt: skip
        raise ValueError(f"{where}.actions.limit must be a positive number, not {limit!r}")  # fmt: skip
    return tree


def load_embodiment(name: str) -> dict:
    """An embodiment shipped here by its name, or one of the operator's by its path (with a ``/`` or ending in .json)."""
    given = "/" in name or name.endswith(".json")
    path = Path(name).expanduser() if given else EMBODIMENTS / f"{name}.json"
    if not given and name not in shipped():
        raise ValueError(f"no embodiment {name!r}: the shipped ones are {', '.join(shipped())}, or give a file's path")  # fmt: skip
    try:
        tree = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"{path}: {e}") from None
    return parse_embodiment(tree, path.stem)


def shipped() -> list[str]:
    return sorted(p.stem for p in EMBODIMENTS.glob("*.json"))


# ---------------------------------------------------------------------------
# The adapter
# ---------------------------------------------------------------------------


def resize_with_pad(img: np.ndarray, size: int) -> np.ndarray:
    """openpi's ``resize_with_pad``: the image scaled bilinearly to fit ``size`` squared, black around it."""
    from PIL import Image

    h, w = img.shape[:2]
    if (h, w) == (size, size):
        return img
    ratio = max(w / size, h / size)
    nh, nw = int(h / ratio), int(w / ratio)
    scaled = Image.fromarray(img).resize((nw, nh), resample=Image.BILINEAR)
    out = np.zeros((size, size, 3), dtype=np.uint8)
    top, left = int((size - nh) / 2), int((size - nw) / 2)
    out[top : top + nh, left : left + nw] = np.asarray(scaled)
    return out


class OpenpiFacade(ChunkVLAFacade):
    SERVICE_NAME = "openpi"

    def __init__(self, *, client: Any, embodiment: dict, model: str, suite: str | None = None):  # fmt: skip
        self._client = client
        self._request, self._actions = embodiment["request"], embodiment["actions"]
        self.horizon = self._actions["execute"]
        self.uses_wrist = any(i["from"] == "wrist" for i in self._request.values())
        super().__init__(model=model, revision=None, suite=suite, action_space=embodiment["action_space"])  # fmt: skip

    def info(self) -> dict:
        return {**super().info(), "seeded": False}

    def predict(self, obs: dict, options: dict | None = None) -> np.ndarray:
        if inference_seed(options) is not None:
            raise ValueError("openpi's protocol takes no seed: call without one (vla.info says seeded: false)")  # fmt: skip
        return super().predict(obs, options)

    def _fill(self, item: dict, frame: Frame) -> Any:
        source = item["from"]
        if source == "instruction":
            return frame.instruction
        if source == "state":
            if frame.state.shape != (item["size"],):
                raise ValueError(f"the policy takes a state of {item['size']} values, the robot gives {frame.state.size}")  # fmt: skip
            return frame.state
        image = frame.main if source == "main" else frame.wrist
        if image is None:
            raise ValueError("the policy takes a wrist image, and the robot has none")
        return resize_with_pad(image, item["size"])

    def _act(self, frame: Frame) -> np.ndarray:
        reply = self._client.infer({key: self._fill(item, frame) for key, item in self._request.items()})  # fmt: skip
        key, dim, limit = self._actions["key"], self._actions["dim"], self._actions["limit"]  # fmt: skip
        if key not in reply:
            raise RuntimeError(f"the policy's reply has no {key!r}, only {sorted(map(str, reply))[:10]}")  # fmt: skip
        chunk = np.asarray(reply[key])
        if chunk.ndim != 2 or chunk.shape[1] != dim or chunk.dtype.kind not in "fiu":
            raise RuntimeError(f"the policy's actions are {chunk.dtype} {list(chunk.shape)}, not [steps, {dim}]: another robot's?")  # fmt: skip
        if len(chunk) < self.horizon:
            raise RuntimeError(f"the policy predicts {len(chunk)} actions, and the embodiment executes {self.horizon}")  # fmt: skip
        chunk = chunk[: self.horizon]
        # Written so that a NaN fails it too.
        if not (np.abs(chunk) <= limit).all():
            raise RuntimeError(f"the policy's actions reach {np.abs(chunk).max():g}, beyond {limit:g}: another action space or statistics?")  # fmt: skip
        return chunk


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="A policy behind openpi's websocket protocol, as a VLA adapter")  # fmt: skip
    p.add_argument("--transport", choices=["http"], default="http")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--parent-watch", action="store_true", help="exit when the parent process dies")  # fmt: skip
    p.add_argument("--policy", required=True, metavar="ws://HOST:PORT", help="the policy server; it runs outside this one")  # fmt: skip
    p.add_argument("--embodiment", default="libero", help=f"{', '.join(shipped())}, or a JSON file's path (default libero)")  # fmt: skip
    p.add_argument("--model", default=None, help="what the server holds, for the record (the protocol does not say): pi05_libero")  # fmt: skip
    p.add_argument("--suite", default=None, help="the one LIBERO suite the checkpoint was fine-tuned on; the robot then refuses another's episode")  # fmt: skip
    args = p.parse_args(argv)
    try:
        embodiment = load_embodiment(args.embodiment)
        client = OpenpiClient(args.policy, api_key=os.environ.get(API_KEY_ENV) or None)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    OpenpiFacade(client=client, embodiment=embodiment, model=args.model or client.url, suite=args.suite).serve(
        transport=args.transport, host=args.host, port=args.port, parent_watch=args.parent_watch
    )  # fmt: skip


if __name__ == "__main__":
    main()
