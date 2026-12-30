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

"""Code mode's runner (``code.api`` / ``code.run``) over toy primitives, no simulator: the
child holds no env, budgets refuse, a timeout kills and stops, an abort kills."""

from __future__ import annotations

import hashlib
import os
import socket
import threading
import time

import numpy as np
import pytest

from pi_embodied_services.utils import code_exec
from pi_embodied_services.utils.code_exec import (
    OUTPUT_CAP,
    CodeRunner,
    Primitive,
    StepRecord,
    decode,
    encode,
    jsonable,
    scrub_env,
    strip_examples,
)


class Toy:
    """A toy arm: `move` translates, `look` returns an image, `slow` sleeps in the parent."""

    def __init__(self):
        self.pos = np.zeros(3)
        self.stopped = False
        self.calls: list[str] = []
        self.stop_flag = False

    def move(self, dxyz) -> dict:
        """Move by dxyz.

        Args:
            dxyz: [dx, dy, dz] in metres.

        Example:
            >>> move([0.1, 0, 0])
        """
        self.calls.append("move")
        self.pos = self.pos + np.asarray(dxyz, dtype=np.float64)
        return {"pos": self.pos.tolist()}

    def look(self) -> dict:
        """The camera image and the position."""
        self.calls.append("look")
        return {"rgb": np.zeros((4, 4, 3), dtype=np.uint8), "pos": self.pos}

    def slow(self, seconds: float) -> dict:
        """Sleep in the parent, honouring a stop between ticks."""
        self.calls.append("slow")
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if self.stop_flag:
                return {"cancelled": True}
            time.sleep(0.01)
        return {"slept": seconds}

    def boom(self) -> None:
        """Always fails."""
        raise ValueError("bad thing")


def runner(toy: Toy, **kw) -> CodeRunner:
    def move_m(args, kwargs):
        d = kwargs.get("dxyz", args[0] if args else None)
        return float(np.linalg.norm(np.asarray(d, dtype=np.float64)))

    return CodeRunner(
        [
            Primitive("move", toy.move, ("high", "low"), move_m=move_m),
            Primitive("look", toy.look, ("high",)),
            Primitive("slow", toy.slow, ("high", "low")),
            Primitive("boom", toy.boom, ("high",)),
            Primitive("cheat", toy.look, ("high", "low"), privileged=True),
        ],
        stop_requested=lambda: toy.stop_flag,
        on_timeout=lambda: setattr(toy, "stopped", True),
        **kw,
    )


def test_api_lists_the_tier_with_signatures_docs_and_helpers():
    r = runner(Toy())
    high = r.api("high")
    assert [p["name"] for p in high] == ["move", "look", "slow", "boom"]
    move = high[0]
    assert move["signature"] == "(dxyz) -> dict"
    assert "Example:" in move["doc"]
    assert [p["name"] for p in r.api("low")] == ["move", "slow"]
    assert "Example:" not in r.api("low-noexamples")[0]["doc"]
    assert "Args:" in r.api("low-noexamples")[0]["doc"]
    assert [p["name"] for p in r.api("low", privileged=True)] == [
        "move",
        "slow",
        "cheat",
    ]
    helpers = [p["name"] for p in r.api("low", helpers=True) if p["kind"] == "helper"]
    assert "normalize_vector" in helpers and len(helpers) == 9
    with pytest.raises(ValueError, match="unknown code tier"):
        r.api("medium")


def test_strip_examples_keeps_the_other_sections():
    doc = "Move.\n\nArgs:\n    x: a\n\nExample:\n    >>> move(1)\n    >>> move(2)\n\nReturns:\n    None"
    assert strip_examples(doc) == "Move.\n\nArgs:\n    x: a\n\nReturns:\n    None"


def test_the_program_runs_in_another_process_without_an_env_and_returns_result():
    toy = Toy()
    out = runner(toy).run(
        "import os\n"
        "print('hello')\n"
        "r = move([0.1, 0, 0])\n"
        "img = look()['rgb']\n"
        "RESULT = {'pid': os.getpid(), 'env': 'env' in globals() or '_env' in globals(),"
        " 'self': 'self' in globals(), 'pos': r['pos'], 'shape': list(img.shape),"
        " 'np': np.array([1, 2]).sum()}\n",
        timeout_s=20,
    )
    assert out["status"] == "ran", out
    assert out["result"]["pid"] != os.getpid(), "the program ran in a subprocess"
    assert out["result"]["env"] is False and out["result"]["self"] is False
    assert out["result"]["pos"] == [0.1, 0, 0]
    assert out["result"]["shape"] == [4, 4, 3]
    assert out["result"]["np"] == 3
    assert out["stdout"] == "hello\n"
    assert toy.calls == ["move", "look"]
    assert [c["name"] for c in out["calls"]] == ["move", "look"]
    assert out["calls"][0]["move_m"] == pytest.approx(0.1)
    assert out["n_calls"] == 2 and out["move_m"] == pytest.approx(0.1)
    assert out["error"] is None and out["traceback"] is None


def test_only_the_tiers_primitives_exist_in_the_child():
    toy = Toy()
    out = runner(toy).run("look()", tier="low", timeout_s=20)
    assert out["status"] == "error"
    assert "NameError" in out["error"]
    assert toy.calls == []
    out = runner(toy).run("RESULT = cheat()['pos'].tolist()", timeout_s=20)
    assert "NameError" in out["error"]
    out = runner(toy).run(
        "RESULT = cheat()['pos'].tolist()", privileged=True, timeout_s=20
    )
    assert out["result"] == [0, 0, 0]


def test_an_exception_is_an_error_with_its_traceback_and_a_primitive_error_reaches_the_program():
    out = runner(Toy()).run("move([0, 0, 0])\nraise KeyError('x')", timeout_s=20)
    assert out["status"] == "error"
    assert out["error"] == "KeyError: 'x'"
    assert '<run_code>", line 2' in out["traceback"]
    out = runner(Toy()).run(
        "try:\n    boom()\nexcept RuntimeError as e:\n    RESULT = str(e)\n",
        timeout_s=20,
    )
    assert out["status"] == "ran"
    assert out["result"] == "ValueError: bad thing"
    assert out["calls"][0]["error"] == "ValueError: bad thing"


def test_the_call_log_cuts_a_long_argument_and_the_primitive_still_gets_all_of_it():
    got = {}

    def points(pixels, **kw):
        got.update(kw, pixels=pixels)
        return len(pixels)

    r = CodeRunner([Primitive("points", points, ("high",))], on_timeout=lambda: None)
    out = r.run(
        "px = [[i, 1] for i in range(5112)]\n"
        "a = points(px)\n"
        "b = points(pixels=px, camera='wrist')\n"
        "c = points([[1, 2], [3, 4]], names={str(i): i for i in range(100)})\n"
        "d = points([list(range(100))])\n"
        "RESULT = [a, b, c, d]\n",
        timeout_s=20,
    )
    assert out["result"] == [5112, 5112, 2, 1], out
    assert got["pixels"] == [list(range(100))] and len(got["names"]) == 100
    long = {"list": 5112, "first": [0, 1]}
    first, second, third, fourth = out["calls"]
    assert first["args"] == [long]
    assert second["kwargs"] == {"pixels": long, "camera": "wrist"}
    assert third["args"] == [[[1, 2], [3, 4]]], "a short one is logged as it is"
    names = third["kwargs"]["names"]
    assert len(names) == 65 and names["..."] == "36 more keys"
    assert fourth["args"] == [{"list": 1, "first": {"list": 100, "first": 0}}]


def test_an_infinite_loop_is_killed_at_the_timeout_and_the_robot_is_stopped():
    toy = Toy()
    out = runner(toy).run("while True:\n    pass\n", timeout_s=0.5)
    assert out["status"] == "timeout"
    assert out["stop_issued"] is True and toy.stopped is True
    assert "0.5 s timeout" in out["error"]
    assert out["ms"] < 5000


def test_an_abort_kills_the_child_and_ends_the_running_primitive():
    toy = Toy()
    r = runner(toy)
    box: dict = {}

    def go():
        box["out"] = r.run("slow(30)\nRESULT = 'never'", timeout_s=60)

    t = threading.Thread(target=go)
    t.start()
    for _ in range(200):
        if toy.calls:
            break
        time.sleep(0.05)
    assert toy.calls == ["slow"], "the primitive started"
    # pi's abort: `stop` on the server sets the stop generation (the primitive returns) and
    # the facade's _on_stop kills the child.
    toy.stop_flag = True
    r.abort()
    t.join(10)
    assert not t.is_alive()
    out = box["out"]
    assert out["status"] == "error" and out["cancelled"] is True
    assert out["result"] is None
    assert out["calls"][0].get("cancelled") is True


def test_a_stop_before_a_call_refuses_it_and_ends_the_run():
    toy = Toy()
    toy.stop_flag = True
    out = runner(toy).run("move([0.1, 0, 0])\nRESULT = 1", timeout_s=20)
    assert out["status"] == "error" and out["cancelled"] is True
    assert toy.calls == []
    assert "stopped" in out["calls"][0]["error"]


def test_the_call_budget_and_the_move_cap_refuse():
    toy = Toy()
    code = (
        "log = []\n"
        "for i in range(4):\n"
        "    try:\n"
        "        move([0.03, 0, 0])\n"
        "        log.append('ok')\n"
        "    except Exception as e:\n"
        "        log.append(type(e).__name__ + ': ' + str(e))\n"
        "RESULT = log\n"
    )
    out = runner(toy).run(code, timeout_s=20, max_calls=2)
    assert out["status"] == "ran" and out["limit"] == "max_calls"
    assert out["result"][:2] == ["ok", "ok"]
    assert out["result"][2].startswith("CodeLimitError: call budget exhausted")
    assert toy.calls == ["move", "move"]
    assert out["calls"][2]["refused"]
    toy = Toy()
    out = runner(toy).run(code, timeout_s=20, max_move_m=0.07)
    assert out["limit"] == "max_move_m"
    assert out["result"][:2] == ["ok", "ok"]
    assert "move budget exhausted" in out["result"][2]
    assert toy.pos[0] == pytest.approx(0.06)
    assert out["move_m"] == pytest.approx(0.06)


def test_max_steps_ends_a_program_at_its_next_call_once_the_env_steps_are_spent():
    toy = Toy()
    code = "for i in range(5):\n    move([0.01, 0, 0])\nRESULT = 'all of it'\n"
    # Each move takes four env steps by the facade's count.
    r = runner(toy, steps=lambda: 4 * toy.calls.count("move"))
    out = r.run(code, timeout_s=20, max_steps=6)
    # The call that crosses the budget runs to its end; the next one is refused.
    assert toy.calls == ["move", "move"]
    assert out["status"] == "error" and out["limit"] == "max_steps", out
    assert "step budget exhausted: 8 env steps taken" in out["error"]
    assert out["n_calls"] == 2 and out["calls"][2]["refused"]
    toy.calls.clear()
    # Four of the five moves spend it exactly: the fifth is refused.
    assert r.run(code, timeout_s=20, max_steps=16)["n_calls"] == 4
    toy.calls.clear()
    whole = r.run(code, timeout_s=20, max_steps=20)
    assert whole["result"] == "all of it" and "limit" not in whole
    toy.calls.clear()
    assert "limit" not in r.run(code, timeout_s=20)


def test_max_steps_needs_a_server_that_counts_them():
    for r in (runner(Toy()), runner(Toy(), steps=lambda: None)):
        assert "max_steps" not in r.preflight()
        with pytest.raises(ValueError, match="does not count the env steps"):
            r.run("look()", max_steps=5)
    counting = runner(Toy(), steps=lambda: 0)
    assert counting.preflight()["max_steps"] is True
    for bad in (0, -1, True, 2.5, "5"):
        with pytest.raises(ValueError, match="whole number"):
            counting.run("look()", max_steps=bad)


def test_the_facades_step_count_is_what_its_run_hooks_keep():
    from pi_embodied_services.utils.code_exec import CodeRunMixin

    class Bare(CodeRunMixin):
        pass

    f = Bare()
    assert f._code_steps() is None
    f._steps, f._run_start = 12, 5
    assert f._code_steps() == 7
    f._run_steps = 3
    assert f._code_steps() == 3


def test_stdout_and_stderr_are_capped_and_the_result_is_json_able():
    out = runner(Toy()).run(
        "import sys\nprint('x' * 20000)\nprint('e' * 20000, file=sys.stderr)\n"
        "RESULT = {'a': np.arange(3), 'b': np.float32(1.5), 'c': (1, 2), 'd': object()}\n",
        timeout_s=20,
    )
    assert out["status"] == "ran"
    assert len(out["stdout"].encode()) < OUTPUT_CAP + 100
    assert out["stdout"].endswith("bytes]")
    assert out["stderr"].endswith("bytes]")
    assert out["result"]["a"] == [0, 1, 2]
    assert out["result"]["b"] == 1.5
    assert out["result"]["c"] == [1, 2]
    assert out["result"]["d"].startswith("<object object")


def test_helpers_are_injected_only_when_asked():
    out = runner(Toy()).run(
        "RESULT = normalize_vector(np.array([3.0, 4.0])).tolist()",
        helpers=True,
        timeout_s=20,
    )
    assert out["result"] == [0.6, 0.8]
    out = runner(Toy()).run("RESULT = normalize_vector([1, 0])", timeout_s=20)
    assert "NameError" in out["error"]


def test_the_value_map_is_a_helper_group_of_its_own():
    """--code-value-map: `value_map` is bound only when asked, with or without CaP-X's nine,
    and it plans in the sandboxed child, round what the program told it to avoid."""
    program = (
        "vm = value_map([0, 0, 0], [1, 1, 0.2], cell=0.05)\n"
        "wall = [[0.5, y / 100, z / 100] for y in range(0, 80) for z in range(0, 20)]\n"
        "vm.attract([0.9, 0.3, 0.1]).avoid(wall, radius=0.1)\n"
        "path = vm.plan([0.1, 0.3, 0.1])\n"
        "RESULT = {'n': len(path), 'top': max(p[1] for p in path), 'end': path[-1],\n"
        "          'nine': 'normalize_vector' in globals(), 'map': vm.summary()['blocked']}\n"
    )
    out = runner(Toy()).run(program, value_map=True, timeout_s=30)
    assert out["status"] == "ran", out["error"]
    assert out["result"]["top"] > 0.8 and out["result"]["n"] > 2
    assert out["result"]["end"] == pytest.approx([0.925, 0.325, 0.125])
    assert out["result"]["nine"] is False and out["result"]["map"] > 0
    both = runner(Toy()).run(
        "RESULT = [callable(value_map), callable(normalize_vector)]",
        value_map=True,
        helpers=True,
        timeout_s=20,
    )
    assert both["result"] == [True, True]
    for kw in ({}, {"helpers": True}):
        out = runner(Toy()).run(
            "RESULT = value_map([0, 0, 0], [1, 1, 1])", timeout_s=20, **kw
        )
        assert "NameError" in out["error"]
    # A map's own refusal is the program's error, with its sentence.
    out = runner(Toy()).run(
        "value_map([0, 0, 0], [1, 1, 1]).plan([0.5, 0.5, 0.5])",
        value_map=True,
        timeout_s=20,
    )
    assert (
        out["status"] == "error"
        and "the map has no target: call attract first" in out["error"]
    )


def test_the_helper_groups_are_described_apart():
    nine = code_exec.describe_helpers()
    assert nine == code_exec.describe_helpers("capx") and len(nine) == 9
    assert "value_map" not in [h["name"] for h in nine]
    (one,) = code_exec.describe_helpers("value_map")
    assert one["name"] == "value_map" and one["kind"] == "helper"
    assert one["signature"] == "(lo, hi, cell: float = 0.02)"
    for said in (
        "vm.attract(xyz",
        "vm.avoid(points",
        "vm.plan(start",
        "reads no sensor and moves nothing",
    ):
        assert said in one["doc"]
    with pytest.raises(
        ValueError, match="unknown helper group 'voxels'; one of capx, value_map"
    ):
        code_exec.describe_helpers("voxels")
    # No tool of a harness may take the name, whether or not a run binds it.
    assert "value_map" in code_exec.reserved_names(())


def test_begin_and_finish_bracket_a_run_and_extend_the_result():
    seen: list[str] = []
    r = runner(Toy(), begin=lambda: seen.append("begin"), finish=lambda: {"steps": 7})
    out = r.run("RESULT = 1", timeout_s=20)
    assert seen == ["begin"] and out["steps"] == 7


def test_run_refuses_bad_arguments():
    with pytest.raises(ValueError):
        runner(Toy()).run("", timeout_s=1)
    with pytest.raises(ValueError):
        runner(Toy()).run("RESULT = 1", timeout_s=0)
    with pytest.raises(ValueError):
        runner(Toy()).run("RESULT = 1", tier="nope")


def test_jsonable_caps_large_arrays():
    assert jsonable(np.zeros((100, 100)))["shape"] == [100, 100]
    assert jsonable({"k": np.int64(3)}) == {"k": 3}


# ---- the sandbox --------------------------------------------------------------------------


def test_the_pipe_is_json_arrays_round_trip_and_object_arguments_are_refused():
    toy = Toy()
    # A primitive's array reaches the program as an ndarray; the program's array reaches the
    # primitive as one (dtype kept); a tuple is a list on the other side.
    out = runner(toy).run(
        "img = look()['rgb']\n"
        "assert type(img).__name__ == 'ndarray' and img.dtype == np.uint8, img\n"
        "move(np.array([0.5, 0, 0], dtype=np.float32))\n"
        "RESULT = [img.shape, look()['pos'].tolist()]\n"
    )
    assert out["status"] == "ran", out
    assert out["result"] == [[4, 4, 3], [0.5, 0.0, 0.0]]
    assert np.allclose(toy.pos, [0.5, 0, 0])
    # An object is not JSON and never becomes a string behind the program's back.
    out = runner(toy).run("class X: pass\nmove(X())\n")
    assert out["status"] == "error" and "cannot cross the pipe" in out["traceback"]
    assert toy.calls.count("move") == 1


def test_encode_and_decode_refuse_object_arrays_and_malformed_stubs():
    a = np.arange(6, dtype=np.int16).reshape(2, 3)
    wire = encode({"a": a, "t": (1, 2), "s": np.float32(1.5)})
    assert wire["t"] == [1, 2] and wire["s"] == 1.5
    back = decode(wire)
    assert np.array_equal(back["a"], a) and back["a"].dtype == np.int16
    with pytest.raises(TypeError, match="dtype object"):
        encode(np.array([object()]))
    for bad in (
        {"__ndarray__": "object", "shape": [1], "data": ""},
        {"__ndarray__": "int8", "shape": [5], "data": "AAA="},
        {"__ndarray__": "int8", "shape": "x", "data": "AAA="},
    ):
        with pytest.raises(ValueError):
            decode(bad)
    # No pickle anywhere: a message is bytes of JSON.
    src = open(code_exec.__file__).read()
    assert (
        "conn.recv()" not in src
        and "conn.send(" not in src
        and "import pickle" not in src
    )


def test_the_child_sees_no_secret_environment_variables(monkeypatch):
    monkeypatch.setenv("FAKE_API_KEY", "sk-1")
    monkeypatch.setenv("SOME_TOKEN", "t")
    monkeypatch.setenv("AWS_REGION", "eu")
    monkeypatch.setenv("PLAIN_SETTING", "keep")
    assert set(scrub_env({"A_KEY": "", "Path": "", "auth_x": ""})) == {"Path"}
    out = runner(Toy()).run(
        "import os\n"
        "RESULT = [k for k in ('FAKE_API_KEY', 'SOME_TOKEN', 'AWS_REGION', 'PLAIN_SETTING', 'PATH')"
        " if k in os.environ]\n"
        # /proc exists on Linux only; elsewhere the scrubbed os.environ is the whole check.
        # Under a dropped uid the child is non-dumpable: even its own environ is unreadable.
        "p = '/proc/self/environ'\n"
        "try:\n"
        "    RESULT.append(open(p, 'rb').read().count(b'sk-1') if os.path.exists(p) else 0)\n"
        "except PermissionError:\n"
        "    RESULT.append(0)\n"
    )
    assert out["status"] == "ran", out
    assert out["result"] == ["PLAIN_SETTING", "PATH", 0]
    # The parent keeps them.
    assert os.environ["FAKE_API_KEY"] == "sk-1"


def test_the_programs_subprocesses_die_with_the_run():
    out = runner(Toy()).run(
        "import subprocess\n"
        "try:\n"
        "    p = subprocess.Popen(['sleep', '30'])\n"
        "    RESULT = p.pid\n"
        "except OSError:\n"
        "    RESULT = None  # RLIMIT_NPROC refused it (a non-root user)\n"
    )
    assert out["status"] == "ran", out
    pid = out["result"]
    if pid is not None:
        for _ in range(50):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        else:
            os.kill(pid, 9)
            raise AssertionError("the program's subprocess survived the run")


def test_result_and_traceback_are_capped_and_oversized_messages_end_the_run(
    monkeypatch,
):
    out = runner(Toy()).run("RESULT = 'x' * 20000\n")
    assert out["status"] == "ran" and "over" in out["result"]["truncated"]
    # 300 distinct frames (Python collapses repeated ones): a traceback well over the cap.
    chain = "".join(f"def f{i}():\n    return f{i + 1}()\n" for i in range(300))
    out = runner(Toy()).run(f"{chain}def f300():\n    return 1 / 0\nf0()\n")
    assert out["status"] == "error"
    assert len(out["traceback"].encode()) < OUTPUT_CAP + 200
    assert out["traceback"].startswith("[truncated"), (
        "the tail is kept: it has the error"
    )
    assert out["error"] == "ZeroDivisionError: division by zero"
    monkeypatch.setattr(code_exec, "MAX_MESSAGE", 1 << 20)
    out = runner(Toy()).run("move(np.zeros(400000))\n")
    assert out["status"] == "error" and "over 1 MB" in out["error"]


def test_the_timeout_stops_the_robot_inside_a_running_primitive():
    toy = Toy()

    def stop():
        toy.stopped = True
        toy.stop_flag = True  # what the facade's stop does: the primitive returns

    r = CodeRunner(
        [Primitive("slow", toy.slow, ("high",))],
        stop_requested=lambda: toy.stop_flag,
        on_timeout=stop,
    )
    # Load-independent: the deadline leaves the child ample time to start and call slow (a
    # 2 s deadline could pass before a loaded machine even started it), and the bound is the
    # primitive's own 600 s, which only the stop can cut short.
    t0 = time.monotonic()
    out = r.run("slow(600)\nRESULT = 'never'", timeout_s=8)
    assert time.monotonic() - t0 < 120, (
        "the primitive returned through the stop, not after 600 s"
    )
    assert out["status"] == "timeout" and out["stop_issued"] is True and toy.stopped
    assert out["calls"][0]["name"] == "slow" and out["result"] is None
    assert out["calls"][0].get("ms", 0) < 120_000


# ---- the audit's findings (sandbox) ----------------------------------------------------------

LINUX = os.path.isdir("/proc/self") and hasattr(os, "getresuid")


def _pipe_of(name: str) -> str:
    """Program text that digs the stub's pipe out of its closure (a tampering program)."""
    return (
        f"c = [x.cell_contents for x in {name}.__closure__"
        " if hasattr(x.cell_contents, 'send_bytes')][0]\n"
    )


def test_a_nan_argument_is_refused_before_any_accounting_and_keeps_the_move_cap():
    toy = Toy()
    out = runner(toy).run(
        "errs = []\n"
        "for d in ([float('nan'), 0, 0], [float('inf'), 0, 0], np.array([0, np.nan, 0])):\n"
        "    try:\n"
        "        move(d)\n"
        "    except RuntimeError as e:\n"
        "        errs.append(str(e))\n"
        "for _ in range(5):\n"
        "    move([0.5, 0, 0])\n",
        max_move_m=1.0,
    )
    assert out["status"] == "error" and out["limit"] == "max_move_m", out
    assert toy.calls == ["move", "move"], "only the two finite moves within the cap ran"
    assert out["move_m"] == 1.0
    assert all("non-finite" in c["error"] for c in out["calls"][:3])


@pytest.mark.parametrize(
    "tamper, reason",
    [
        ('c.send_bytes(b\'["call", "move", 5, {}]\')\nc.recv_bytes()\n', "args"),
        (
            "c.send_bytes(b'[' * 200000 + b']' * 200000)\nc.recv_bytes()\n",
            "RecursionError",
        ),
        (
            'c.send_bytes(b\'["done", {"stdout": 5, "traceback": ""}]\')\n'
            "import time; time.sleep(2)\n",
            "stdout",
        ),
        ("c.send_bytes(b'{\"call\": 1}')\nc.recv_bytes()\n", "list"),
    ],
)
def test_a_malformed_message_is_the_childs_failure_and_the_accounting_is_kept(
    tamper, reason
):
    finished = []
    r = runner(Toy(), finish=lambda: finished.append(1) or {"steps": 3})
    out = r.run("move([0.01, 0, 0])\n" + _pipe_of("move") + tamper)
    assert finished == [1]
    assert out["status"] == "error" and out["steps"] == 3, out
    assert "malformed message" in out["error"] and reason in out["error"], out["error"]
    assert out["n_calls"] == 1 and out["move_m"] == 0.01


def test_a_result_that_cannot_cross_the_pipe_is_that_calls_error():
    r = CodeRunner([Primitive("names", lambda: np.array(["a", "b"]), ("high",))])
    out = r.run("try:\n    names()\nexcept RuntimeError as e:\n    RESULT = str(e)\n")
    assert out["status"] == "ran", out
    assert "cannot cross the pipe" in out["result"]
    assert "cannot cross the pipe" in out["calls"][0]["error"]


def test_the_runs_deadline_bounds_every_outbound_rpc_of_a_primitive():
    import http.server

    class Hang(http.server.BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            time.sleep(10)

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hang)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    from pi_embodied_services.utils.rpc.http_rpc import HttpRpcClient

    client = HttpRpcClient(f"http://127.0.0.1:{srv.server_address[1]}")

    def segment():
        # like env.segment: one SAM3 call with its own 120 s timeout, no stop polling
        return client.call("sam3.segment", timeout_s=120.0)

    r = CodeRunner([Primitive("segment", segment, ("high",))], on_timeout=lambda: None)
    t0 = time.monotonic()
    out = r.run("segment()\n", timeout_s=1.5)
    took = time.monotonic() - t0
    srv.shutdown()
    assert out["status"] == "timeout", out
    assert took < 4, f"the primitive outlived the run's timeout by {took - 1.5:.1f} s"


def test_the_servers_environment_is_never_modified_during_a_spawn(monkeypatch):
    monkeypatch.setenv("FAKE_API_KEY", "sk-1")
    reads = [0]
    wrong: list[str | None] = []
    stop = threading.Event()

    def watch():
        # Bounded: counts reads and keeps only a wrong value (an unbounded append in a tight
        # loop held the GIL and grew memory for the whole spawn, starving the run it watched).
        while not stop.is_set():
            v = os.environ.get("FAKE_API_KEY")
            reads[0] += 1
            if v != "sk-1":
                wrong.append(v)
            time.sleep(0)

    th = threading.Thread(target=watch)
    th.start()
    try:
        out = runner(Toy()).run("x = 1\n" + "#" * (2 << 20) + "\n")
    finally:
        stop.set()
        th.join()
    assert out["status"] == "ran", (out["status"], out["error"])
    assert reads[0] > 0 and wrong == [], wrong[:5]
    env = code_exec.child_env({"FAKE_API_KEY": "x", "PATH": "/bin"}, "/tmp/w")
    assert "FAKE_API_KEY" not in env and env["HOME"] == "/tmp/w"
    assert env["PYTHONPATH"].split(os.pathsep)[0].endswith("services")


@pytest.mark.skipif(not LINUX, reason="/proc and prctl are Linux-only")
def test_the_child_cannot_read_the_servers_environ_or_memory():
    # The secret is in the server's initial environment block (as pi's API keys are), which
    # is what /proc/<pid>/environ shows: start the server as a subprocess to get one.
    import subprocess
    import sys

    prog = (
        "import os, json\n"
        "from pi_embodied_services.utils.code_exec import CodeRunner, Primitive\n"
        "r = CodeRunner([Primitive('noop', lambda: {}, ('high',))])\n"
        'out = r.run("import os\\n'
        "pid = os.getppid()\\n"
        "res = {'uid': os.getuid()}\\n"
        "for what in ('environ', 'mem'):\\n"
        "    try:\\n"
        "        with open(f'/proc/{pid}/{what}', 'rb') as f:\\n"
        "            res[what] = f.read(1 << 20).count(b'sk-audit-1')\\n"
        "    except OSError as e:\\n"
        "        res[what] = type(e).__name__\\n"
        'RESULT = res\\n")\n'
        "print(json.dumps([os.getuid(), out['status'], out['result']]))\n"
    )
    env = {
        **os.environ,
        "FAKE_API_KEY": "sk-audit-1",
        code_exec.ALLOW_UNISOLATED_ENV: "1",
    }
    done = subprocess.run(
        [sys.executable, "-c", prog],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    import json

    server_uid, status, res = json.loads(done.stdout.strip().splitlines()[-1])
    assert status == "ran", res
    assert res["environ"] == "PermissionError", res
    assert res["mem"] == "PermissionError", res
    if server_uid == 0:
        assert res["uid"] >= code_exec.SANDBOX_UID_BASE, "a root server drops the uid"


@pytest.mark.skipif(not LINUX, reason="/proc is Linux-only")
def test_a_setsid_double_forked_grandchild_dies_with_the_run():
    marker = f"/tmp/run_code_marker_{os.getpid()}"
    out = runner(Toy()).run(
        "import os, time\n"
        "try:\n"
        "    pid = os.fork()\n"
        "except OSError:\n"
        "    RESULT = None  # RLIMIT_NPROC refused it\n"
        "else:\n"
        "    if pid == 0:\n"
        "        os.setsid()\n"
        "        if os.fork() == 0:\n"
        f"            open({marker!r}, 'w').write(str(os.getpid()))\n"
        "            time.sleep(60)\n"
        "        os._exit(0)\n"
        "    os.waitpid(pid, 0)\n"
        "    time.sleep(0.5)\n"
        f"    RESULT = int(open({marker!r}).read())\n"
    )
    with __import__("contextlib").suppress(OSError):
        os.unlink(marker)
    assert out["status"] == "ran", out
    gpid = out["result"]
    if gpid is None:
        return
    time.sleep(0.2)
    try:
        with open(f"/proc/{gpid}/stat") as f:
            state = f.read().rsplit(")", 1)[1].split()[0]
    except OSError:
        return
    if state != "Z":
        os.kill(gpid, 9)
        raise AssertionError("the grandchild outlived the run")


@pytest.mark.parametrize(
    "linux,uid",
    [(True, 1000), (False, 501), (False, 0)],
    ids=["linux", "off-linux", "root-off-linux"],
)
def test_code_isolation_error_unless_the_program_has_a_uid_of_its_own_or_the_operator_opts_out(
    monkeypatch, linux, uid
):
    # Without the sandbox uid the program shares the server's: its files (pi's stored keys among
    # them) and its other processes' environment everywhere, on Linux their memory too.
    monkeypatch.setattr(code_exec, "_proc_isolation_relevant", lambda: linux)
    monkeypatch.setattr(code_exec, "sandbox_uid", lambda: None)
    monkeypatch.setattr(code_exec.os, "getuid", lambda: uid)
    monkeypatch.delenv(code_exec.ALLOW_UNISOLATED_ENV, raising=False)
    monkeypatch.delenv(code_exec.SANDBOX_UID_ENV, raising=False)
    msg = code_exec.code_isolation_error()
    assert msg and msg.startswith("run_code refused"), msg
    assert f"runs as uid {uid}" in msg and "open every file that uid can" in msg
    assert "read the environment" in msg and "other processes" in msg, msg
    assert ("/proc" in msg) is linux, msg
    # A switch that is not truthy is no opt-out.
    monkeypatch.setenv(code_exec.ALLOW_UNISOLATED_ENV, "0")
    assert code_exec.code_isolation_error() == msg
    # A uid of the program's own closes it.
    monkeypatch.setattr(code_exec, "sandbox_uid", lambda: 61000)
    assert code_exec.code_isolation_error() is None
    # Explicit opt-outs close it too.
    monkeypatch.setattr(code_exec, "sandbox_uid", lambda: None)
    monkeypatch.setenv(code_exec.ALLOW_UNISOLATED_ENV, "1")
    assert code_exec.code_isolation_error() is None
    monkeypatch.delenv(code_exec.ALLOW_UNISOLATED_ENV)
    monkeypatch.setenv(code_exec.SANDBOX_UID_ENV, "none")
    assert code_exec.code_isolation_error() is None


@pytest.mark.parametrize("fixed", ["0", "-1", "abc", "61000x", ""])
def test_a_fixed_sandbox_uid_that_names_no_uid_of_the_programs_own_is_none(
    monkeypatch, fixed
):
    # A root server on Linux, simulated: PI_EMBODIED_CODE_UID must name a uid above 0.
    monkeypatch.setattr(code_exec, "_sandbox_uid", None)
    monkeypatch.setattr(code_exec.os, "getuid", lambda: 0)
    monkeypatch.setattr(code_exec.os.path, "isdir", lambda p: True)
    monkeypatch.setenv(code_exec.SANDBOX_UID_ENV, fixed or "0")
    assert code_exec.sandbox_uid() is None
    monkeypatch.setenv(code_exec.SANDBOX_UID_ENV, "61234")
    assert code_exec.sandbox_uid() == 61234
    monkeypatch.setattr(code_exec, "_sandbox_uid", None)


def test_a_root_linux_server_with_no_free_sandbox_uid_says_so(monkeypatch):
    monkeypatch.setattr(code_exec, "_proc_isolation_relevant", lambda: True)
    monkeypatch.setattr(code_exec, "sandbox_uid", lambda: None)
    monkeypatch.setattr(code_exec.os, "getuid", lambda: 0)
    monkeypatch.delenv(code_exec.ALLOW_UNISOLATED_ENV, raising=False)
    monkeypatch.delenv(code_exec.SANDBOX_UID_ENV, raising=False)
    msg = code_exec.code_isolation_error()
    assert msg.startswith("run_code refused: no sandbox uid is free on this host"), msg
    assert "would run as root" in msg and code_exec.SANDBOX_UID_ENV in msg
    assert "Run the server as root" not in msg


@pytest.mark.parametrize("linux", [True, False], ids=["linux", "off-linux"])
def test_run_refuses_when_it_cannot_isolate(monkeypatch, linux):
    toy = Toy()
    r = runner(toy)
    monkeypatch.setattr(code_exec, "_proc_isolation_relevant", lambda: linux)
    monkeypatch.setattr(code_exec, "sandbox_uid", lambda: None)
    monkeypatch.delenv(code_exec.ALLOW_UNISOLATED_ENV, raising=False)
    monkeypatch.delenv(code_exec.SANDBOX_UID_ENV, raising=False)
    with pytest.raises(code_exec.CodeIsolationError, match="run_code refused"):
        r.run("move([0.1, 0, 0])\nRESULT = 1\n")
    assert toy.calls == [], "the program never ran"


@pytest.mark.parametrize("linux", [True, False], ids=["linux", "off-linux"])
def test_preflight_says_isolated_only_for_a_uid_of_the_programs_own_and_names_an_opt_out(
    monkeypatch, linux
):
    monkeypatch.setattr(code_exec, "_proc_isolation_relevant", lambda: linux)
    monkeypatch.setattr(code_exec, "sandbox_uid", lambda: None)
    monkeypatch.delenv(code_exec.ALLOW_UNISOLATED_ENV, raising=False)
    monkeypatch.delenv(code_exec.SANDBOX_UID_ENV, raising=False)
    r = runner(Toy())
    refused = r.preflight()
    assert refused == {"isolated": False, "error": code_exec.code_isolation_error()}
    assert refused["error"].startswith("run_code refused")
    # An opt-out lets programs run, and the answer still says they are not isolated, and why.
    own = os.getuid()
    monkeypatch.setenv(code_exec.ALLOW_UNISOLATED_ENV, " Yes ")
    assert r.preflight() == {
        "isolated": False,
        "error": None,
        "unisolated": f"{code_exec.ALLOW_UNISOLATED_ENV}=yes: programs run as this server's uid {own}",
    }
    monkeypatch.delenv(code_exec.ALLOW_UNISOLATED_ENV)
    monkeypatch.setenv(code_exec.SANDBOX_UID_ENV, "none")
    assert r.preflight() == {
        "isolated": False,
        "error": None,
        "unisolated": f"{code_exec.SANDBOX_UID_ENV}=none: programs run as this server's uid {own}",
    }
    # The sandbox uid is isolation, whatever else is set, and the answer names it.
    monkeypatch.delenv(code_exec.SANDBOX_UID_ENV)
    monkeypatch.setenv(code_exec.ALLOW_UNISOLATED_ENV, "1")
    monkeypatch.setattr(code_exec, "sandbox_uid", lambda: 61000)
    assert r.preflight() == {"isolated": True, "error": None, "uid": 61000}


@pytest.mark.skipif(
    not (LINUX and os.getuid() == 0),
    reason="what a root server on Linux does, unpatched (CI runs the suite as root)",
)
def test_a_root_server_isolates_with_the_opt_out_set():
    # conftest.py sets PI_EMBODIED_CODE_ALLOW_UNISOLATED for the whole suite: on a root server the
    # program still runs under the sandbox uid, and the preflight says so.
    assert os.environ.get(code_exec.ALLOW_UNISOLATED_ENV) == "1"
    r = runner(Toy())
    uid = code_exec.sandbox_uid()
    assert uid is not None and uid >= code_exec.SANDBOX_UID_BASE
    assert r.preflight() == {"isolated": True, "error": None, "uid": uid}
    out = r.run("import os\nRESULT = [os.getuid(), os.getgid()]\n")
    assert out["status"] == "ran", out
    assert out["result"] == [uid, uid]


@pytest.mark.skipif(LINUX, reason="what a server off Linux does, unpatched")
def test_off_linux_a_server_refuses_code_mode_by_default_and_runs_unisolated_only_when_opted_out(
    monkeypatch, tmp_path
):
    # Nothing patched: this host cannot give the program a uid of its own.
    monkeypatch.delenv(code_exec.ALLOW_UNISOLATED_ENV, raising=False)
    monkeypatch.delenv(code_exec.SANDBOX_UID_ENV, raising=False)
    secret = tmp_path / "secret.txt"
    secret.write_text("the server's user's file")
    toy = Toy()
    r = runner(toy)
    pre = r.preflight()
    assert pre["isolated"] is False and pre["error"].startswith("run_code refused"), pre
    program = f"RESULT = open({str(secret)!r}).read()\n"
    with pytest.raises(code_exec.CodeIsolationError):
        r.run(program)
    monkeypatch.setenv(code_exec.ALLOW_UNISOLATED_ENV, "1")
    assert r.preflight() == {
        "isolated": False,
        "error": None,
        "unisolated": f"{code_exec.ALLOW_UNISOLATED_ENV}=1: programs run as this server's uid {os.getuid()}",
    }
    assert r.run(program)["result"] == "the server's user's file"


@pytest.mark.skipif(not LINUX, reason="/proc is Linux-only")
@pytest.mark.skipif(
    os.getuid() == 0, reason="the leak only exists for a non-root server"
)
def test_a_non_root_server_refuses_code_mode_but_the_optout_runs_isolated_only_by_the_floor():
    # Run the server as the current (non-root) user in a subprocess. By default code mode is
    # refused (the program never runs, so it can read nothing); with the explicit opt-out it
    # runs, and even then the server's own environ (the parent's) stays unreadable (the
    # PR_SET_DUMPABLE floor).
    import json
    import subprocess
    import sys

    prog = (
        "import os, json\n"
        "from pi_embodied_services.utils.code_exec import CodeRunner, CodeIsolationError, Primitive\n"
        "r = CodeRunner([Primitive('noop', lambda: {'ok': 1}, ('high',))])\n"
        "res = {'uid': os.getuid()}\n"
        "try:\n"
        "    r.run('RESULT = 1')\n"
        "    res['default'] = 'ran'\n"
        "except CodeIsolationError:\n"
        "    res['default'] = 'refused'\n"
        "os.environ['PI_EMBODIED_CODE_ALLOW_UNISOLATED'] = '1'\n"
        'out = r.run("import os\\n'
        "p = f'/proc/{os.getppid()}/environ'\\n"
        "try:\\n"
        "    RESULT = open(p, 'rb').read().count(b'sk-audit-1')\\n"
        "except OSError as e:\\n"
        '    RESULT = type(e).__name__\\n")\n'
        "res['optout_status'] = out['status']\n"
        "res['optout_parent_environ'] = out['result']\n"
        "print(json.dumps(res))\n"
    )
    env = {**os.environ, "FAKE_API_KEY": "sk-audit-1"}
    env.pop("PI_EMBODIED_CODE_ALLOW_UNISOLATED", None)
    env.pop("PI_EMBODIED_CODE_UID", None)
    done = subprocess.run(
        [sys.executable, "-c", prog],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    res = json.loads(done.stdout.strip().splitlines()[-1])
    assert res["uid"] != 0, res
    assert res["default"] == "refused", res
    assert res["optout_status"] == "ran", res
    assert res["optout_parent_environ"] == "PermissionError", res


def test_the_child_runs_single_threaded_blas_and_the_server_env_is_untouched(
    monkeypatch,
):
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    out = runner(Toy()).run(
        "import os\nRESULT = [os.environ.get(k) for k in "
        "('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')]\n",
        timeout_s=20,
    )
    assert out["status"] == "ran", out
    assert out["result"] == ["1", "1", "1"]
    assert os.environ["OMP_NUM_THREADS"] == "8"
    assert "OPENBLAS_NUM_THREADS" not in os.environ


def test_fd_level_stderr_is_capped_and_never_reaches_the_servers_stderr(capfd):
    out = runner(Toy()).run(
        "import os, sys\n"
        "sys.stderr.write('py-level\\n')\n"
        "os.write(2, b'X' * 200000)\n"
        "RESULT = 1\n"
    )
    assert out["status"] == "ran", out
    assert "py-level" in out["stderr"]
    assert "X" * 100 in out["stderr"] and "[truncated" in out["stderr"]
    assert len(out["stderr"].encode()) < 2 * code_exec.OUTPUT_CAP + 200
    assert "XXXXXXXXXX" not in capfd.readouterr().err, (
        "nothing went to the server's stderr"
    )


def test_a_child_crash_before_its_own_capture_is_reported_in_stderr():
    out = runner(Toy()).run("import os\nos.write(2, b'boom-on-fd2')\nos._exit(3)\n")
    assert out["status"] == "error" and "boom-on-fd2" in out["stderr"], out


def test_a_primitive_that_ignores_stop_is_abandoned_at_the_deadline(monkeypatch):
    monkeypatch.setattr(code_exec, "ABANDON_GRACE_S", 0.5)
    release = threading.Event()

    def spin():
        # An internal loop that never polls stop (the #13 case).
        while not release.is_set():
            time.sleep(0.01)
        return {}

    stopped = []
    r = CodeRunner(
        [Primitive("spin", spin, ("high",)), Primitive("look", Toy().look, ("high",))],
        on_timeout=lambda: stopped.append(1),
    )
    t0 = time.monotonic()
    out = r.run("spin()\nRESULT = 'never'\n", timeout_s=4)
    assert time.monotonic() - t0 < 12, "the run returned at deadline + grace"
    assert out["status"] == "timeout" and out["abandoned"] == "spin", out
    assert "abandoned" in out["error"] and "restart" in out["error"]
    assert out["calls"][0]["abandoned"] and out["stop_issued"] and stopped
    assert r.wedged == "spin"
    with pytest.raises(RuntimeError, match="never returned"):
        r.run("look()\n")
    release.set()
    for _ in range(100):
        if r.wedged is None:
            break
        time.sleep(0.02)
    assert r.wedged is None, "the thread returned: the server may run calls again"
    assert r.run("RESULT = 2\n")["result"] == 2


def test_primitives_can_stay_on_the_calling_thread():
    seen = []
    r = CodeRunner(
        [
            Primitive(
                "where", lambda: seen.append(threading.get_ident()) or {}, ("high",)
            )
        ],
        primitive_thread=False,
    )
    assert r.run("where()\n")["status"] == "ran"
    assert seen == [threading.get_ident()]


def test_an_abandoned_primitive_is_stopped_and_refused_when_it_wakes_to_move(
    monkeypatch,
):
    """Audit: an abandoned primitive kept running after the timeout with no stop, and on a
    real arm woke up and drove it. Now the runner halts the facade the moment it abandons
    the primitive, the late move is refused, and the halt lifts only after it returned."""
    from pi_embodied_services.components.code_api import Primitive as Decl
    from pi_embodied_services.components.code_api import register_code_api
    from pi_embodied_services.utils.code_exec import CodeRunMixin
    from pi_embodied_services.utils.rpc import RpcFacade

    monkeypatch.setattr(code_exec, "ABANDON_GRACE_S", 0.3)
    wake = threading.Event()

    class FakeArm(CodeRunMixin, RpcFacade):
        def __init__(self):
            super().__init__()
            self.stops: list[float] = []
            self.moves: list[str] = []
            self.refused: list[str] = []
            self._rpc["env.slow_move"] = self.slow_move
            api = register_code_api(
                self,
                [
                    Decl(
                        "slow_move",
                        "env.slow_move",
                        "sleeps, then moves",
                        mutating=True,
                    )
                ],
            )
            self._install_code_run(api)

        def _on_stop(self, generation):
            self.stops.append(time.monotonic())
            super()._on_stop(generation)

        def slow_move(self):
            wake.wait(30)  # stuck past the deadline, ignoring stop
            # The motion primitive's pre-command check (what UR5e/Piper do before hardware).
            if self.stop_requested():
                self.refused.append("move")
                return {"refused": True}
            self.moves.append("move")
            return {"moved": True}

    f = FakeArm()
    out = f._rpc["code.run"]("slow_move()\n", timeout_s=3, tier="low")
    assert out["status"] == "timeout" and out["abandoned"] == "slow_move", out
    abandoned_at = time.monotonic()
    assert f.stops, "stop was called"
    assert f.motion_halt and f.stop_requested(), "halted outside any call"
    n_stops = len(f.stops)
    wake.set()  # the stuck primitive wakes up and tries to move
    for _ in range(200):
        if f.motion_halt is None:
            break
        time.sleep(0.02)
    assert f.refused == ["move"] and f.moves == [], "the late move was refused"
    assert f.motion_halt is None and not f.stop_requested(), (
        "halt lifted after it returned"
    )
    assert len(f.stops) > n_stops and f.stops[-1] >= abandoned_at, (
        "stopped again on return"
    )


@pytest.mark.parametrize("linux", [True, False], ids=["linux", "off-linux"])
def test_preflight_reports_the_refusal_up_front_and_the_server_decides_who_is_remote(
    monkeypatch, linux
):
    """Audit a2c880c #12: the refusal came only inside code.run, after the robot's reset and
    the operator's confirmation. Audit 92245e3 CM-3 / S1 / S3: the waiver trusted the caller's
    `remote` flag and was latched for the server's lifetime; now the server decides per call
    from the transport's peer address, and only with PI_EMBODIED_CODE_REMOTE_OK set. Off Linux
    too, where a server refuses as well."""
    monkeypatch.setattr(code_exec, "_proc_isolation_relevant", lambda: linux)
    monkeypatch.setattr(code_exec, "sandbox_uid", lambda: None)
    monkeypatch.delenv(code_exec.ALLOW_UNISOLATED_ENV, raising=False)
    monkeypatch.delenv(code_exec.SANDBOX_UID_ENV, raising=False)
    monkeypatch.delenv(code_exec.REMOTE_OK_ENV, raising=False)
    peer: dict = {"addr": None}
    r = runner(Toy(), peer=lambda: peer["addr"])
    local = r.preflight()
    assert local["isolated"] is False and "run_code refused" in local["error"]
    with pytest.raises(code_exec.CodeIsolationError):
        r.run("RESULT = 1\n")
    # What the caller says about itself is not consulted.
    assert r.preflight(remote=True)["error"] is not None
    # A same-host caller by its LAN / FQDN address is local: no waiver, whatever the operator set.
    monkeypatch.setenv(code_exec.REMOTE_OK_ENV, "1")
    peer["addr"] = "127.0.0.1"
    assert r.preflight()["error"] is not None
    # A caller on another host (TEST-NET-3 is never one of this host's addresses).
    peer["addr"] = "203.0.113.5"
    monkeypatch.delenv(code_exec.REMOTE_OK_ENV)
    refused = r.preflight()
    assert refused["error"] is not None and code_exec.REMOTE_OK_ENV in refused["error"]
    # What the waiver exposes, everywhere: the uid's files and the environment of its other processes.
    assert (
        "every file of this server's uid on this host, and the environment of its other processes"
        in (refused["error"])
    )
    with pytest.raises(code_exec.CodeIsolationError, match=code_exec.REMOTE_OK_ENV):
        r.run("RESULT = 1\n")
    monkeypatch.setenv(code_exec.REMOTE_OK_ENV, "1")
    remote = r.preflight()
    assert remote["error"] is None and remote["waived"].startswith(
        "remote caller 203.0.113.5"
    )
    assert r.run("RESULT = 1\n")["result"] == 1
    # Never latched: the next call from this host is refused as before.
    peer["addr"] = None
    assert r.preflight()["error"] is not None
    with pytest.raises(code_exec.CodeIsolationError):
        r.run("RESULT = 1\n")


def test_is_local_address_knows_loopback_this_host_and_nothing_else():
    local = code_exec.is_local_address
    for addr in (
        None,
        "",
        "127.0.0.1",
        "127.0.0.2",
        "::1",
        "::ffff:127.0.0.1",
        "0.0.0.0",
        "::",
    ):
        assert local(addr), addr
    # Not an IP address (a stub, a unix socket): nothing says it is remote.
    assert local("robot-pc.local")
    # An address this host holds (the one a socket to loopback binds).
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.connect(("127.0.0.1", 9))
        assert local(probe.getsockname()[0])
    # Documentation ranges are never one of this host's interfaces.
    assert not local("203.0.113.5")
    assert not local("2001:db8::1")


def test_a_done_message_written_just_before_the_child_exits_is_read_not_lost():
    """Race in the runner's wait loop: the poll timed out empty, then the child wrote its done
    message and exited before the liveness check. The run was declared "died" (the program's
    RESULT, stdout and status lost) although the message sat in the pipe. Seen under load as a
    successful run reported as an error with no traceback."""
    import json

    done = json.dumps(
        ["done", {"stdout": "hi\n", "stderr": "", "traceback": None, "result": 7}]
    ).encode()

    class Conn:
        """The pipe as the parent sees it: empty at the first poll, then the done message
        (written by the child just before it exited), then EOF."""

        def __init__(self):
            self.polls = 0
            self.data = [done]

        def poll(self, timeout=0.0):
            self.polls += 1
            return (
                self.polls > 1
            )  # the first poll's window closed just before the write

        def recv_bytes(self, maxlength=None):
            if self.data:
                return self.data.pop(0)
            raise EOFError

    class ExitedProc:
        returncode = 0

        def poll(self):
            return 0  # by the liveness check, the child has already exited

    r = CodeRunner([])
    state = code_exec._Run(max_calls=5, max_move_m=None, deadline=time.monotonic() + 30)
    outcome = r._serve(Conn(), ExitedProc(), [], state)
    assert outcome.kind == "done", outcome
    assert state.done["result"] == 7 and state.done["stdout"] == "hi\n"


# --- a harness's tools (evo/tool) ---------------------------------------------------------------


def _tool(name: str, source: str) -> dict:
    import hashlib

    return {
        "name": name,
        "source": source,
        "sha256": hashlib.sha256(source.encode()).hexdigest(),
    }


SCALE = _tool(
    "scale",
    'K = 2\n\n\ndef scale(v):\n    """Twice v."""\n    return [K * x for x in v]\n',
)
SEES = _tool(
    "sees",
    'def sees():\n    """What its own globals hold."""\n    return sorted(k for k in globals() if not k.startswith("_"))\n',
)


def test_a_tool_is_called_by_its_name_and_its_calls_are_counted(monkeypatch):
    toy = Toy()
    r = runner(toy)
    assert r.tools([SCALE]) == [
        {
            "name": "scale",
            "signature": "scale(v)",
            "doc": "Twice v.",
            "sha256": SCALE["sha256"],
            "kind": "tool",
        }
    ]
    other = _tool("other", 'def other():\n    """Never called."""\n    return 1\n')
    out = r.run(
        "a = scale([0.1, 0, 0])\nmove(scale(a))\nRESULT = [a, scale.__doc__]\n",
        tools=[SCALE, other],
    )
    assert out["status"] == "ran", out["error"]
    assert out["result"] == [[0.2, 0, 0], "Twice v."]
    assert out["tools"] == {"scale": 2, "other": 0}
    assert toy.pos.tolist() == [0.4, 0, 0]
    # A run without tools says nothing of them, and an empty list is a run with none to count.
    assert "tools" not in r.run("RESULT = 1\n")
    assert r.run("RESULT = 1\n", tools=[])["tools"] == {}


def test_a_tool_sees_no_primitive_no_helper_and_no_other_tool(monkeypatch):
    # `globals` is refused by the form's check: the question here is what the loader gives a tool.
    monkeypatch.setattr(
        code_exec.tool_check,
        "check_all",
        lambda tools, reserved=(): [{"name": t["name"]} for t in tools],
    )
    out = runner(Toy()).run(
        "RESULT = [sees(), 'scale' in globals(), 'move' in globals()]\n",
        tools=[SCALE, SEES],
        helpers=True,
    )
    assert out["status"] == "ran", out["error"]
    assert out["result"] == [["math", "np", "sees"], True, True]


def test_a_tool_that_does_not_load_ends_the_run_before_the_program_starts(monkeypatch):
    toy = Toy()
    bad = _tool("bad", 'X = 1 / 0\n\n\ndef bad():\n    """Never defined."""\n')
    out = runner(toy).run("move([0.1, 0, 0])\nRESULT = 1\n", tools=[SCALE, bad])
    assert out["status"] == "error"
    assert out["error"].startswith("tool `bad` failed to load (ZeroDivisionError)")
    assert "ZeroDivisionError: division by zero" in out["traceback"]
    assert toy.calls == [] and out["n_calls"] == 0 and out["result"] is None
    assert out["tools"] == {"scale": 0, "bad": 0}


def test_tools_are_checked_before_anything_starts():
    toy = Toy()
    r = runner(toy)
    begun: list[int] = []
    r._begin = lambda: begun.append(1)
    for name in ("move", "cheat", "look", "normalize_vector", "np", "len"):
        clash = _tool(name, f'def {name}():\n    """Hides another."""\n')
        with pytest.raises(ValueError, match=f"tool `{name}`: the name is taken"):
            r.run("RESULT = 1\n", tools=[clash], tier="low")
        with pytest.raises(ValueError, match="the name is taken"):
            r.tools([clash])
    with pytest.raises(ValueError, match="imports 'os'"):
        r.run("RESULT = 1\n", tools=[_tool("t", "import os\n")])
    with pytest.raises(ValueError, match="is not the text its digest names"):
        r.run("RESULT = 1\n", tools=[{**SCALE, "sha256": "0" * 64}])
    with pytest.raises(ValueError, match="tools is a list of"):
        r.run("RESULT = 1\n", tools="scale")
    assert begun == [] and toy.calls == [] and not r.active


TWICE = _tool(
    "twice",
    'def twice(robot, d, n=2):\n    """Move by d, n times."""\n    return [robot.move(d) for _ in range(n)][-1]\n',
)


def test_a_skill_calls_the_primitives_it_names_with_the_programs_budget_and_log():
    toy = Toy()
    r = runner(toy)
    assert [(d["kind"], d["uses"], d["signature"]) for d in r.tools([TWICE])] == [
        ("skill", ["move"], "twice(d, n=2)")
    ]
    # The program's own names are not the skill's: it still reaches the robot.
    out = r.run("move = None\ntwice([0.1, 0, 0])\n", tools=[TWICE, SCALE], tier="low")
    assert out["status"] == "ran", out["error"]
    assert toy.pos.tolist() == [0.2, 0, 0] and out["n_calls"] == 2
    assert [c["name"] for c in out["calls"]] == ["move", "move"]
    assert out["tools"] == {"twice": 1, "scale": 0}
    out = r.run("twice([0.1, 0, 0], n=9)\n", tools=[TWICE], tier="low", max_calls=3)
    assert out["status"] == "error" and out["limit"] == "max_calls"
    assert toy.pos[0] == pytest.approx(0.5)


def test_a_skill_calls_another_skill_and_a_tool_within_the_runs_limits():
    toy = Toy()
    r = runner(toy)
    # Sent before the ones it calls: the child is given them in the order they are called in.
    outer = _tool(
        "outer",
        'def outer(robot, d):\n    """Moves twice d, twice."""\n    robot.twice(robot.scale(d))\n    return robot.move(d)\n',
    )
    tools = [outer, SCALE, TWICE]
    by = {d["name"]: d for d in r.tools(tools)}
    assert by["outer"]["uses"] == ["move"]
    assert by["outer"]["skills"] == ["scale", "twice"]
    out = r.run("twice = None\nRESULT = outer([0.1, 0, 0])\n", tools=tools)
    assert out["status"] == "ran", out["traceback"]
    assert [c["name"] for c in out["calls"]] == ["move"] * 3
    # A call inside a skill is counted like the program's own.
    assert out["tools"] == {"outer": 1, "scale": 1, "twice": 1}
    out = r.run("outer([0.1, 0, 0])\n", tools=tools, max_calls=1)
    assert out["limit"] == "max_calls" and out["n_calls"] == 1
    peek = _tool(
        "peek", 'def peek(robot):\n    """Looks."""\n    return robot.look()\n'
    )
    via = _tool("via", 'def via(robot):\n    """Looks."""\n    return robot.peek()\n')
    # A primitive the tier lacks is refused wherever in the closure it is called.
    with pytest.raises(ValueError, match="skill `peek` calls look"):
        r.run("RESULT = 1\n", tools=[via, peek], tier="low")
    with pytest.raises(ValueError, match="skill `via` calls peek, which this robot"):
        r.run("RESULT = 1\n", tools=[via])


def test_a_skill_that_calls_what_the_run_has_not_is_refused_before_anything_starts():
    toy = Toy()
    r = runner(toy)
    fly = _tool("up", 'def up(robot):\n    """Up."""\n    robot.fly()\n')
    with pytest.raises(
        ValueError, match="skill `up` calls fly, which this robot has in no tier"
    ):
        r.tools([fly])
    peek = _tool("peek", 'def peek(robot):\n    """Peek."""\n    robot.cheat()\n')
    assert r.tools([peek])[0]["uses"] == ["cheat"]
    with pytest.raises(ValueError, match="calls cheat, which this run's low tier"):
        r.run("RESULT = 1\n", tools=[peek], tier="low")
    assert toy.calls == [] and not r.active


def test_a_killed_program_has_no_counts():
    out = runner(Toy()).run(
        "scale([1])\nwhile True:\n    pass\n", timeout_s=0.5, tools=[SCALE]
    )
    assert out["status"] == "timeout" and out["tools"] is None
    out = runner(Toy()).run("scale([1])\nimport os\nos._exit(3)\n", tools=[SCALE])
    assert out["status"] == "error" and out["tools"] is None


@pytest.mark.parametrize(
    ("reported", "believed"),
    [
        ({"scale": 3, "sees": 0}, {"scale": 3, "sees": 0}),
        ({"scale": 3, "sees": 0, "move": 9}, {"scale": 3, "sees": 0}),
        ({"scale": 3}, None),
        ({"scale": 3, "sees": -1}, None),
        ({"scale": 3, "sees": 1.0}, None),
        ({"scale": True, "sees": 1}, None),
        ({"scale": "3", "sees": 1}, None),
        ({"scale": 2**53 + 1, "sees": 1}, None),
        ([3, 0], None),
        (None, None),
    ],
)
def test_a_childs_word_for_its_tool_calls_is_believed_only_as_whole_numbers_of_the_tools_sent(
    reported, believed
):
    assert code_exec._tool_calls(reported, ["scale", "sees"]) == believed
    kind, done = code_exec._parse(["done", {"traceback": None, "tools": reported}])
    assert kind == "done" and done["tools"] == reported


def test_a_program_that_lies_about_its_tool_calls_is_not_believed():
    # The program is the child: it can reach the counter. What it cannot do is name a tool it was not sent.
    out = runner(Toy()).run(
        "scale.__closure__[0].cell_contents['scale'] = -5\nRESULT = 1\n", tools=[SCALE]
    )
    assert out["status"] == "ran" and out["tools"] is None
    out = runner(Toy()).run(
        "scale.__closure__[0].cell_contents['move'] = 5\nRESULT = 1\n", tools=[SCALE]
    )
    assert out["tools"] == {"scale": 0}


@pytest.mark.skipif(
    not (LINUX and os.getuid() == 0), reason="only a root server on Linux drops the uid"
)
def test_a_tool_is_loaded_after_the_uid_drop(monkeypatch):
    monkeypatch.setattr(
        code_exec.tool_check,
        "check_all",
        lambda tools, reserved=(): [{"name": t["name"]} for t in tools],
    )
    who = _tool(
        "who",
        'import os\n\nUID = os.getuid()\n\n\ndef who():\n    """The uid the tool was loaded under."""\n    return UID\n',
    )
    out = runner(Toy()).run("RESULT = who()\n", tools=[who])
    assert out["status"] == "ran", out["error"]
    assert out["result"] >= code_exec.SANDBOX_UID_BASE


def _rehearser(toy: Toy, **kw):
    """A runner whose facade can put the toy back; ``log`` is what it was asked."""
    log: list = []

    def snapshot():
        log.append("snapshot")
        return {"pos": toy.pos.copy(), "n": len(toy.calls)}

    def restore(saved):
        log.append(("restore", saved["pos"].tolist()))
        toy.pos = saved["pos"].copy()
        del toy.calls[saved["n"] :]

    kw.setdefault(
        "finish",
        lambda: {"steps": len(toy.calls), "pos": toy.pos.tolist(), "frames": [1, 2]},
    )
    return runner(toy, snapshot=snapshot, restore=restore, **kw), log


def test_a_rehearsal_reports_the_run_and_puts_the_simulator_back():
    toy = Toy()
    toy.move([0.1, 0, 0])
    r, log = _rehearser(toy)
    out = r.run("RESULT = move([0, 0.2, 0])['pos']", rehearse=True)
    assert out["status"] == "ran" and out["result"] == pytest.approx([0.1, 0.2, 0])
    assert out["rehearsed"] is True and "restored" not in out
    # finish saw where the rehearsal ended, before the restore; the frames are not sent.
    assert out["pos"] == pytest.approx([0.1, 0.2, 0]) and out["steps"] == 2
    assert "frames" not in out
    assert out["n_calls"] == 1 and out["move_m"] == pytest.approx(0.2)
    assert toy.pos.tolist() == [0.1, 0, 0] and toy.calls == ["move"]
    assert log == ["snapshot", ("restore", [0.1, 0, 0])]
    # The same program run for good is the same run, and stays.
    real = r.run("RESULT = move([0, 0.2, 0])['pos']")
    assert real["result"] == out["result"] and "rehearsed" not in real
    assert real["frames"] == [1, 2]
    assert toy.pos.tolist() == pytest.approx([0.1, 0.2, 0])
    assert log == ["snapshot", ("restore", [0.1, 0, 0])], "a run takes no snapshot"


def test_a_rehearsal_that_fails_or_times_out_is_put_back_too():
    toy = Toy()
    r, log = _rehearser(toy)
    out = r.run("move([0.3, 0, 0])\nboom()", rehearse=True)
    assert out["status"] == "error" and "bad thing" in out["error"]
    assert out["rehearsed"] is True and toy.pos.tolist() == [0, 0, 0]
    out = r.run(
        "import time\nmove([0.3, 0, 0])\ntime.sleep(30)", timeout_s=1, rehearse=True
    )
    assert out["status"] == "timeout" and out["rehearsed"] is True
    assert toy.pos.tolist() == [0, 0, 0] and toy.calls == []
    assert [e for e in log if e != "snapshot"] == [("restore", [0, 0, 0])] * 2


def test_a_rehearsal_whose_run_is_refused_is_put_back_and_the_refusal_raised():
    toy = Toy()
    r, log = _rehearser(toy)
    with pytest.raises(ValueError, match="non-empty"):
        r.run("  ", rehearse=True)
    assert log == ["snapshot", ("restore", [0, 0, 0])]


def test_rehearse_needs_both_halves_of_a_snapshot_and_a_boolean():
    toy = Toy()
    for kw in ({}, {"snapshot": lambda: 1}, {"restore": lambda s: None}):
        r = runner(toy, **kw)
        assert r.can_rehearse is False and "rehearse" not in r.preflight()
        with pytest.raises(ValueError, match="cannot put its simulator back"):
            r.run("RESULT = 1", rehearse=True)
        assert toy.calls == []
    r, log = _rehearser(toy)
    assert r.can_rehearse is True and r.preflight()["rehearse"] is True
    for bad in (1, "true", None, 0):
        with pytest.raises(ValueError, match="rehearse must be true or false"):
            r.run("move([0.1, 0, 0])", rehearse=bad)
    assert log == [] and toy.calls == []


def test_a_rehearsal_with_a_primitive_still_running_is_not_put_back(monkeypatch):
    toy = Toy()
    r, log = _rehearser(toy)
    monkeypatch.setattr(CodeRunner, "wedged", property(lambda self: "slow"))
    monkeypatch.setattr(
        CodeRunner, "_run", lambda self, *a, **k: {"status": "timeout", "frames": []}
    )
    out = r.run("slow(1)", rehearse=True)
    assert out == {"status": "timeout", "rehearsed": True, "restored": False}
    assert log == ["snapshot"]


def test_a_rehearsal_is_given_the_value_map_and_the_tools_a_run_is_given():
    r, _ = _rehearser(Toy())
    source = 'def twice(v):\n    """Twice v."""\n    return 2 * v\n'
    tool = {
        "name": "twice",
        "source": source,
        "sha256": hashlib.sha256(source.encode()).hexdigest(),
    }
    code = "RESULT = [callable(value_map), twice(4)]"
    out = r.run(code, tools=[tool], value_map=True, rehearse=True)
    assert out["result"] == [True, 8] and out["tools"] == {"twice": 1}, out


def test_a_recorded_program_leaves_its_steps_to_be_taken_once_in_slices():
    toy = Toy()
    kept = StepRecord()
    move = toy.move

    def stepping(dxyz):
        for _ in range(3):
            kept.add({"n": kept.count})
        return move(dxyz)

    toy.move = stepping
    r = runner(toy, record=kept)
    code = "move([0.01, 0, 0])\nmove([0.01, 0, 0])\n"
    assert r.preflight()["record"] is True
    assert "recorded" not in r.run(code, timeout_s=20)
    assert kept.take(0, 9) == [], "a run without record keeps nothing"
    out = r.run(code, timeout_s=20, record=True)
    assert out["status"] == "ran" and out["recorded"] == {"steps": 6, "complete": True}
    assert not kept.on
    assert [s["n"] for s in kept.take(0, 4)] == [0, 1, 2, 3]
    assert [s["n"] for s in kept.take(4, 4)] == [4, 5]
    assert kept.take(6, 4) == []
    with pytest.raises(ValueError, match="handed out already"):
        kept.take(5, 1)
    for start, count in ((-1, 1), (0, 0)):
        with pytest.raises(ValueError, match="at least"):
            kept.take(start, count)
    # The next recorded run begins anew, whatever the last one left.
    assert r.run(code, timeout_s=20, record=True)["recorded"]["steps"] == 6
    # A program that failed was still an episode: its steps are there.
    failed = r.run(code + "raise ValueError('no')\n", timeout_s=20, record=True)
    assert failed["status"] == "error" and failed["recorded"]["steps"] == 6


def test_a_recorded_run_over_the_cap_keeps_none_and_says_so():
    kept = StepRecord(cap=2)
    kept.add({"n": "off"})
    assert kept.count == 0
    kept.begin()
    for n in range(2):
        kept.add({"n": n})
    with pytest.raises(RuntimeError, match="still running"):
        kept.take(0, 1)
    assert kept.end() == {"steps": 2, "complete": True} and len(kept.take(0, 9)) == 2
    kept.begin()
    for n in range(4):
        kept.add({"n": n})
    assert kept.end() == {"steps": 4, "complete": False} and kept.take(0, 9) == []


def test_record_is_refused_where_it_would_record_nothing():
    plain = runner(Toy())
    assert "record" not in plain.preflight()
    with pytest.raises(ValueError, match="does not keep a program's steps"):
        plain.run("RESULT = 1", record=True)
    r = runner(Toy(), record=StepRecord(), snapshot=lambda: 1, restore=lambda _: None)
    with pytest.raises(ValueError, match="no part of the episode"):
        r.run("RESULT = 1", record=True, rehearse=True)
    with pytest.raises(ValueError, match="true or false"):
        r.run("RESULT = 1", record=1)
