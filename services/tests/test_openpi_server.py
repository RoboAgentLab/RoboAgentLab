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

"""The openpi adapter (components/openpi_server.py) against a websocket server written here that speaks openpi's
protocol: metadata first, one msgpack reply per request, a text frame for an error and then the close."""

from __future__ import annotations

import copy
import json
import pickle
import threading
import time

import numpy as np
import pytest

msgpack = pytest.importorskip("msgpack")

from pi_embodied_services.components import openpi_server as op  # noqa: E402

LIBERO = op.load_embodiment("libero")


def wire(o):
    """openpi's ``pack_array``, written out: what its server sends."""
    if isinstance(o, np.ndarray):
        return {b"__ndarray__": True, b"data": o.tobytes(), b"dtype": o.dtype.str, b"shape": o.shape}  # fmt: skip
    if isinstance(o, np.generic):
        return {b"__npgeneric__": True, b"data": o.item(), b"dtype": o.dtype.str}
    return o


def packed(o) -> bytes:
    return msgpack.packb(o, default=wire)


def chunk(steps=10, dim=7, value=0.5, dtype=np.float64):
    return np.arange(steps * dim, dtype=dtype).reshape(steps, dim) / (steps * dim) * value  # fmt: skip


def obs(**over):
    rng = np.random.default_rng(0)
    return {
        "main_images": rng.integers(0, 255, (1, 128, 256, 3), dtype=np.uint8),
        "wrist_images": rng.integers(0, 255, (1, 256, 256, 3), dtype=np.uint8),
        "states": np.arange(8, dtype=np.float32)[None] / 10,
        "task_descriptions": ["pick up the black bowl"],
        **over,
    }


class Policy:
    """A policy server on a free port. ``answer(request)`` gives the reply: bytes or a str go out as they are."""

    def __init__(self, answer, metadata=None):
        serve = pytest.importorskip("websockets.sync.server").serve
        self.answer, self.metadata, self.seen, self.headers = answer, metadata, [], []
        self.server = serve(self.handle, "127.0.0.1", 0, compression=None, max_size=None)  # fmt: skip
        self.url = f"ws://127.0.0.1:{self.server.socket.getsockname()[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def handle(self, ws):
        self.headers.append(ws.request.headers.get("Authorization"))
        ws.send(packed(self.metadata or {}))
        for frame in ws:
            self.seen.append(msgpack.unpackb(frame))
            reply = self.answer(len(self.seen))
            ws.send(reply if isinstance(reply, (bytes, str)) else packed(reply))
            if isinstance(reply, str):
                return

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.server.shutdown()


def facade(url_or_client, embodiment=LIBERO, **kw):
    client = op.OpenpiClient(url_or_client, **kw) if isinstance(url_or_client, str) else url_or_client  # fmt: skip
    return op.OpenpiFacade(client=client, embodiment=embodiment, model="pi05_libero")


class Fixed:
    """A client whose policy always gives ``reply``."""

    def __init__(self, reply):
        self.reply, self.seen = reply, []

    def infer(self, request):
        self.seen.append(request)
        return self.reply


def predict(f, o=None, options=None):
    return f._serve_dispatch("vla.predict", (o or obs(), options), {})


# ---- the protocol ---------------------------------------------------------------------------


def test_a_chunk_through_a_real_websocket():
    answer = {"actions": chunk(), "policy_timing": {"infer_ms": 3.0}, "server_timing": {"n": np.float32(1)}}  # fmt: skip
    with Policy(lambda n: answer, {"policy": "x"}) as policy:
        f = facade(policy.url)
        out = predict(f)
        predict(f)
    assert out.shape == (1, 5, 7) and out.dtype == np.float32
    np.testing.assert_allclose(out[0], chunk()[:5], rtol=1e-6)
    assert f._client.metadata == {"policy": "x"}
    assert policy.headers == [None], "one connection for both calls, and no key"
    sent = policy.seen[0]
    assert list(sent) == ["observation/image", "observation/wrist_image", "observation/state", "prompt"]  # fmt: skip
    assert sent["prompt"] == "pick up the black bowl"
    image = sent["observation/image"]
    assert image[b"dtype"] == "|u1" and image[b"shape"] == [224, 224, 3]
    assert sent["observation/state"][b"dtype"] == "<f4"
    np.testing.assert_array_equal(
        np.frombuffer(sent["observation/state"][b"data"], "<f4"), obs()["states"][0]
    )


def test_a_policy_that_fails_says_why_and_the_next_call_connects_again():
    trace = "Traceback (most recent call last):\n  File ...\nKeyError: 'observation/image'\n"
    with Policy(lambda n: trace if n == 1 else {"actions": chunk()}) as policy:
        f = facade(policy.url, api_key="k")
        with pytest.raises(op.PolicyError, match="^the policy failed: KeyError: 'observation/image'$"):  # fmt: skip
            predict(f)
        assert predict(f).shape == (1, 5, 7)
    assert policy.headers == ["Api-Key k"] * 2


def test_a_message_over_the_limit_is_not_taken():
    big = bytes(op.MAX_MESSAGE + 1)
    assert op.MAX_MESSAGE == 16 * 2**20
    with Policy(lambda n: {"actions": chunk(), "more": big}) as policy:
        with pytest.raises(op.PolicyError, match="closed the connection"):
            predict(facade(policy.url))


def test_the_link_never_goes_through_a_proxy_of_the_environment(monkeypatch):
    # Nothing listens on port 1.
    for name in ("http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:1")
        monkeypatch.setenv(name.upper(), "http://127.0.0.1:1")
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    with Policy(lambda n: {"actions": chunk()}) as policy:
        assert predict(facade(policy.url)).shape == (1, 5, 7)


def test_a_late_reply_never_answers_the_next_call():
    def slow(n):
        if n == 1:
            time.sleep(0.5)
        return {"actions": chunk(value=float(n))}

    with Policy(slow) as policy:
        f = facade(policy.url, reply_s=0.1)
        with pytest.raises(op.PolicyError, match="did not answer in 0.1 s"):
            predict(f)
        f._client._reply_s = 5
        np.testing.assert_allclose(predict(f)[0], chunk(value=2.0)[:5], rtol=1e-6)


def test_a_server_that_is_not_there_or_not_a_policy():
    with Policy(lambda n: b"\xc1") as policy:
        with pytest.raises(op.PolicyError, match="message cannot be read"):
            predict(facade(policy.url))
        assert policy.seen
    with Policy(lambda n: [1, 2]) as policy:
        with pytest.raises(op.PolicyError, match="sent a list, not a map"):
            predict(facade(policy.url))
    with pytest.raises(
        op.PolicyError, match="cannot reach a policy server at ws://127"
    ):
        predict(facade(policy.url))


def test_a_reply_over_the_limit_is_not_read(monkeypatch):
    monkeypatch.setattr(op, "MAX_MESSAGE", 1000)
    with Policy(lambda n: {"actions": chunk(1000)}) as policy:
        with pytest.raises(op.PolicyError, match="closed the connection"):
            predict(facade(policy.url))


@pytest.mark.parametrize(
    "fields",
    [
        {b"dtype": "|O", b"data": pickle.dumps([1]), b"shape": [1]},
        {b"dtype": "V8", b"data": b"\0" * 8, b"shape": [1]},
        {b"dtype": "<f4,<f4", b"data": b"\0" * 8, b"shape": [1]},
        {b"dtype": "<f4", b"data": b"\0" * 8, b"shape": [3]},
        {b"dtype": "<f4", b"data": b"\0" * 8, b"shape": [-1]},
        {b"dtype": "<f4", b"data": b"\0" * 4, b"shape": [True]},
        {b"dtype": "<f4", b"data": b"\0" * 4, b"shape": [1] * 9},
        {b"dtype": "<f4", b"data": "abcd", b"shape": [1]},
        {b"dtype": "<f4", b"data": b"\0" * 4},
        {b"dtype": 4, b"data": b"\0" * 4, b"shape": [1]},
    ],
)
def test_an_array_is_rebuilt_from_plain_numbers_only(fields):
    with pytest.raises(ValueError):
        op.unpack(msgpack.packb({"actions": {b"__ndarray__": True, **fields}}))


def test_the_encoding_goes_both_ways():
    a = np.arange(6, dtype=np.int16).reshape(2, 3)
    back = op.unpack(op.pack({"a": a, "b": [1, "x"]}))
    np.testing.assert_array_equal(back["a"], a)
    assert back["a"].dtype == np.int16 and back["b"] == [1, "x"]
    assert op.unpack(packed({"t": np.float32(1.5)})) == {"t": 1.5}
    assert op.pack({"a": a}) == packed({"a": a}), "byte for byte what openpi's packer gives"  # fmt: skip
    for bad in (np.array([None]), object()):
        with pytest.raises(TypeError):
            op.pack({"a": bad})


@pytest.mark.parametrize(
    "url", ["http://127.0.0.1:8000", "127.0.0.1:8000", "ws://", "ws://u:p@h:1"]
)
def test_an_address_that_is_no_websocket(url):
    with pytest.raises(ValueError, match="--policy must be"):
        op.OpenpiClient(url)


def test_a_key_does_not_leave_the_machine_in_the_clear():
    for url in ("ws://10.0.0.2:8000", "ws://policy.example:8000"):
        with pytest.raises(ValueError, match="OPENPI_API_KEY is not sent over plain ws://"):  # fmt: skip
            op.OpenpiClient(url, api_key="secret")
        op.OpenpiClient(url)
    for url in ("wss://policy.example", "ws://localhost:1", "ws://[::1]:1"):
        op.OpenpiClient(url, api_key="secret")
    assert op.OpenpiClient("wss://policy.example/x?token=t").url == "wss://policy.example"  # fmt: skip


# ---- the adapter ----------------------------------------------------------------------------


def test_the_info_says_what_the_protocol_cannot():
    f = facade(Fixed({}))
    assert f._serve_dispatch("vla.info", (), {}) == {
        "service": "openpi",
        "model": "pi05_libero",
        "revision": None,
        "suite": None,
        "action_space": "libero_osc",
        "horizon": 5,
        "action_dim": 7,
        "wrist": True,
        "seeded": False,
    }
    assert f._serve_dispatch("vla.reset", (), {}) == {"ok": True}


def test_a_seed_is_refused_before_the_policy_is_asked():
    client = Fixed({"actions": chunk()})
    with pytest.raises(ValueError, match="takes no seed"):
        predict(facade(client), options={"mode": "eval", "seed": 3})
    assert not client.seen
    assert predict(facade(client), options={"mode": "eval"}).shape == (1, 5, 7)


@pytest.mark.parametrize(
    "reply, why",
    [
        ({"action": chunk()}, "has no 'actions', only"),
        ({"actions": chunk(dim=8)}, r"float64 \[10, 8\], not \[steps, 7\]"),
        ({"actions": chunk()[0]}, r"\[7\], not"),
        ({"actions": np.zeros((10, 7), bool)}, "bool"),
        ({"actions": chunk(4)}, "predicts 4 actions, and the embodiment executes 5"),
        ({"actions": chunk(value=9.0)}, "beyond 2: another action space"),
        ({"actions": np.full((10, 7), np.nan)}, "beyond 2"),
        ({"actions": np.full((10, 7), -np.inf)}, "beyond 2"),
    ],
)
def test_a_reply_that_does_not_fit_the_robot(reply, why):
    with pytest.raises(RuntimeError, match=why):
        predict(facade(Fixed(reply)))


def test_only_the_executed_part_is_judged():
    actions = chunk()
    actions[5:] = 100
    assert predict(facade(Fixed({"actions": actions}))).max() < 1


def test_an_observation_the_policy_cannot_take():
    f = facade(Fixed({"actions": chunk()}))
    with pytest.raises(ValueError, match="a state of 8 values, the robot gives 7"):
        predict(f, obs(states=np.zeros((1, 7), np.float32)))
    with pytest.raises(ValueError, match="takes a wrist image"):
        predict(f, obs(wrist_images=None))


def test_resize_keeps_the_picture_whole():
    img = np.full((100, 200, 3), 255, np.uint8)
    out = op.resize_with_pad(img, 224)
    assert out.shape == (224, 224, 3) and out.dtype == np.uint8
    assert (out[56:168] == 255).all() and not out[:56].any() and not out[168:].any()
    tall = op.resize_with_pad(np.full((200, 100, 3), 255, np.uint8), 224)
    assert (tall[:, 56:168] == 255).all() and not tall[:, :56].any()
    same = np.zeros((224, 224, 3), np.uint8)
    assert op.resize_with_pad(same, 224) is same


# ---- the embodiment --------------------------------------------------------------------------


def changed(path, value):
    tree = copy.deepcopy(LIBERO)
    *parents, last = path
    at = tree
    for p in parents:
        at = at[p]
    if value is KeyError:
        del at[last]
    else:
        at[last] = value
    return tree


@pytest.mark.parametrize(
    "path, value, why",
    [
        (["action_space"], "droid_joint_velocity", "the robots execute libero_osc or"),
        (["statistics"], "client", 'must be "server"'),
        (["statistics"], KeyError, "holds action_space, actions, request, statistics"),
        (["extra"], 1, "holds"),
        (["request"], {}, "maps the policy's observation keys"),
        (["request", "prompt"], {"from": "task"}, "from is one of"),
        (["request", "prompt"], "instruction", "from is one of"),
        (["request", "prompt"], {"from": "instruction", "size": 3}, "holds from"),
        (["request", "prompt"], KeyError, "must send the main camera and the inst"),
        (["request", "observation/image"], KeyError, "must send the main camera"),
        (["request", "observation/image", "size"], 0, "from 1 to 2048"),
        (["request", "observation/image", "size"], True, "from 1 to 2048"),
        (["actions", "key"], "", "names the reply's actions"),
        (["actions", "dim"], 8, "has 7 values, not 8"),
        (["actions", "execute"], 0, "from 1 to 100"),
        (["actions", "limit"], 0, "positive number"),
        (["actions", "limit"], float("nan"), "positive number"),
        (["actions", "limit"], True, "positive number"),
    ],
)
def test_an_embodiment_that_is_refused(path, value, why):
    with pytest.raises(ValueError, match=why):
        op.parse_embodiment(changed(path, value))


def test_embodiments_by_name_and_by_path(tmp_path):
    assert op.shipped() == ["libero"]
    with pytest.raises(ValueError, match="no embodiment 'droid': the shipped ones are libero"):  # fmt: skip
        op.load_embodiment("droid")
    mine = tmp_path / "mine.json"
    mine.write_text(json.dumps(changed(["actions", "execute"], 10)))
    assert facade(Fixed({}), op.load_embodiment(str(mine))).horizon == 10
    mine.write_text("{")
    with pytest.raises(ValueError, match="mine.json"):
        op.load_embodiment(str(mine))
    one = changed(["request", "observation/wrist_image"], KeyError)
    f = facade(Fixed({"actions": chunk()}), op.parse_embodiment(one))
    assert f.info()["wrist"] is False
    assert predict(f, obs(wrist_images=None)).shape == (1, 5, 7)


@pytest.mark.parametrize("args", [["--policy", "http://x"], ["--policy", "ws://x:1", "--embodiment", "droid"]])  # fmt: skip
def test_the_start_is_refused_with_the_reason(args):
    with pytest.raises(SystemExit, match="must be ws|no embodiment"):
        op.main(args)
