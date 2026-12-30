"""The functions of a task's program (``infra/gen_task``), asked in a process of their own.

A task may come with Python for what its goal cannot say: a reward, a further test of success, what is observed, how an
episode begins. The text is usually a model's. It is never loaded into this process: :class:`Functions` starts one
interpreter for it, which gives up its rights before it reads the program, as the programs of ``rl/sandbox.py`` do, and
then answers one question at a time for as long as the environment lives. What it is sent and what it answers is JSON
over a socket. An answer is data: it is checked here to be the number, the truth value or the placement it should be.

The process runs as a uid of its own that no other program has, so neither can it reach this one's files and
environment, nor the expert a task is tried with, which runs as another. Only a server that is root on Linux can give it
one. Everywhere else a task with a program is refused (IsolationError), and nothing waives that.

A question that is not answered in :data:`ANSWER_S` seconds, a process that ended, and an answer that is no answer are a
:class:`FunctionError`, and the process is not asked again. It ends when its end of the socket does.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from pi_embodied_services.rl import sandbox
from pi_embodied_services.rl.sandbox import IsolationError
from pi_embodied_services.utils import code_exec

#: Seconds for the process to be ready, and for one question.
START_S = 60.0
ANSWER_S = 5.0
#: The longest message either way.
MESSAGE_BYTES = 4 << 20
#: Processor seconds one process has. It is killed when its environment's process ends; this is for when it is not.
CPU_S = 24 * 3600
AS_BYTES = 1 << 30
#: The most numbers ``observe`` may return, and how many random ones ``reset`` is given.
MAX_OBSERVED = 512
DRAWS = 32


class FunctionError(RuntimeError):
    """A function of the program failed, or returned what it may not."""


def own_uid() -> tuple[int, int]:
    """A lock and the uid it holds, for one program alone; IsolationError where there is none."""
    root = hasattr(os, "getuid") and os.getuid() == 0
    taken = code_exec.take_uid() if root and code_exec._proc_isolation_relevant() else None  # fmt: skip
    if taken is None:
        raise IsolationError(
            "the task's program is refused: it runs only under a uid of its own, which a server that is root on "
            "Linux can give it. Write the task without a program, or run it there."
        )
    return taken


_spawner: tuple[int, ThreadPoolExecutor] | None = None
_spawning = threading.Lock()


def _start(line: list[str], **how) -> subprocess.Popen:
    """Start a process from one thread that lives as long as this process. The system ends a child that asked for it
    when the *thread* that started it ends, and whoever makes an environment may be a thread that is gone long before."""
    global _spawner
    with _spawning:
        # A fork has the pool and not its thread.
        if _spawner is None or _spawner[0] != os.getpid():
            _spawner = os.getpid(), ThreadPoolExecutor(1, "pi-functions")
        pool = _spawner[1]
    return pool.submit(subprocess.Popen, line, **how).result()


def _send(sock: socket.socket, value) -> None:
    sock.sendall(json.dumps(value, allow_nan=False).encode("utf-8") + b"\n")


class Functions:
    """The functions ``names`` of the program ``source``, in a process that is started here."""

    def __init__(self, source: str, names: tuple[str, ...]):
        self.names = names
        self._lock, self._uid = own_uid()
        self._child = None
        self._sock, there = socket.socketpair()
        self._work = tempfile.mkdtemp(prefix="pi-functions-")
        self._owner = os.getpid(), os.getuid()
        self._left = b""
        self._asked = 0
        try:
            if self._uid is not None:
                os.chown(self._work, self._uid, self._uid)
                os.chmod(self._work, 0o700)
            self._child = _start(
                [sys.executable, "-c", f"from {__name__} import _serve; _serve()", str(there.fileno())],
                cwd=self._work,
                env=code_exec.child_env(os.environ, self._work),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                pass_fds=[there.fileno()],
                start_new_session=True,
            )  # fmt: skip
            there.close()
            setup = {"work": self._work, "uid": self._uid, "as_bytes": AS_BYTES, "cpu_s": CPU_S, "fsize_bytes": sandbox.FSIZE_BYTES}  # fmt: skip
            self._ask({"setup": setup, "source": source, "names": list(names)}, START_S)
        except BaseException:
            there.close()
            self.close()
            raise

    def _ask(self, question: dict, seconds: float = ANSWER_S):
        if self._sock is None:
            raise FunctionError("the task's program has ended")
        try:
            until = time.monotonic() + seconds
            self._sock.settimeout(seconds)
            self._asked += 1
            _send(self._sock, {**question, "n": self._asked})
            while b"\n" not in self._left:
                self._sock.settimeout(max(1e-3, until - time.monotonic()))
                part = self._sock.recv(1 << 16)
                self._left += part
                if not part or len(self._left) > MESSAGE_BYTES:
                    raise FunctionError("the task's program ended" if not part else "the task's program answers without end")  # fmt: skip
            raw, _, self._left = self._left.partition(b"\n")
            # One answer to one question, by its number: what else the process says was not asked for.
            answer = json.loads(raw) if not self._left else None
            if not isinstance(answer, dict) or answer.get("n") != self._asked:
                raise FunctionError("the task's program answers what was not asked")
        except (OSError, ValueError, RecursionError, FunctionError) as e:
            self.close()
            if isinstance(e, FunctionError):
                raise
            slow = isinstance(e, TimeoutError)
            raise FunctionError(f"the task's program did not answer in {seconds:g} s" if slow else "the task's program ended or gave no JSON") from None  # fmt: skip
        if "error" in answer:
            raise FunctionError(str(answer["error"])[:400])
        return answer

    def ask(self, names: tuple[str, ...], state: dict, action=None, draws=None) -> dict:
        """What these functions return for one state, each checked to be of its kind."""
        got = self._ask({"ask": names, "state": state, "action": action, "draws": draws})  # fmt: skip
        return {n: _CHECKS[n](got.get(n)) for n in names}

    def close(self) -> None:
        sock, self._sock = self._sock, None
        if sock is None:
            return
        sock.close()
        # A sandboxed process that has the environment gave up the right to do this; its parent ends it all.
        if self._owner == (os.getpid(), os.getuid()):
            if self._child is not None:
                code_exec.kill_tree(self._child.pid, self._uid)
                self._child.wait()
            shutil.rmtree(self._work, ignore_errors=True)
        if self._lock is not None:
            os.close(self._lock)

    def __del__(self):
        if getattr(self, "_sock", None) is not None:
            self.close()


def _is_number(v) -> bool:
    return type(v) in (int, float) and math.isfinite(v)


def _reward(v) -> float:
    if not _is_number(v):
        raise FunctionError("`reward` returned no finite number")
    return float(v)


def _success(v) -> bool:
    if type(v) is not bool:
        raise FunctionError("`success` returned neither True nor False")
    return v


def _observe(v) -> list[float]:
    if not isinstance(v, list) or not 1 <= len(v) <= MAX_OBSERVED or not all(map(_is_number, v)):  # fmt: skip
        raise FunctionError(f"`observe` returned no list of 1 to {MAX_OBSERVED} finite numbers")  # fmt: skip
    return [float(x) for x in v]


def _reset(v) -> dict:
    """``{"things": {name: {"pos", "quat"}}, "joints": {name: number}}``; whether the scene has them is asked later."""
    if not isinstance(v, dict) or not set(v) <= {"things", "joints"}:
        raise FunctionError("`reset` returned no object of things and joints")
    things, joints = v.get("things", {}), v.get("joints", {})
    if not isinstance(things, dict) or not isinstance(joints, dict):
        raise FunctionError("`reset`: things and joints must each be an object")
    out = {"things": {}, "joints": {}}
    for name, pose in things.items():
        if not isinstance(pose, dict) or "pos" not in pose or not set(pose) <= {"pos", "quat"}:  # fmt: skip
            raise FunctionError(f"`reset`: {name[:80]} needs a pos, and may have a quat")  # fmt: skip
        for key, n in (("pos", 3), ("quat", 4)):
            x = pose.get(key, [1, 0, 0, 0])
            if not isinstance(x, list) or len(x) != n or not all(map(_is_number, x)):
                raise FunctionError(f"`reset`: {name[:80]}'s {key} is not {n} finite numbers")  # fmt: skip
        quat = [float(c) for c in pose.get("quat", [1, 0, 0, 0])]
        if abs(math.hypot(*quat) - 1) > 1e-3:
            raise FunctionError(f"`reset`: {name[:80]}'s quat is not of length 1")
        out["things"][name] = {"pos": [float(c) for c in pose["pos"]], "quat": quat}
    for name, q in joints.items():
        if not _is_number(q):
            raise FunctionError(f"`reset`: the joint {name[:80]} is at no finite number")  # fmt: skip
        out["joints"][name] = float(q)
    return out


_CHECKS = {"reward": _reward, "success": _success, "observe": _observe, "reset": _reset}


# ---------------------------------------------------------------------------
# The process


def _plain(value):
    """What a function returned, as JSON has it: numpy's numbers and arrays are Python's."""
    import numpy as np

    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _end_with_parent() -> None:
    """Have the system kill this process when the one that started it ends (:func:`_start`: not some thread of it)."""
    import ctypes
    import signal

    if sys.platform.startswith("linux"):
        parent = os.getppid()
        ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0)  # PR_SET_PDEATHSIG
        if os.getppid() != parent:
            os._exit(1)


def _serve() -> None:
    import ctypes  # noqa: F401 (once the rights are given up nothing more can be imported)
    import signal  # noqa: F401

    sock = socket.socket(fileno=int(sys.argv[1]))
    lines = sock.makefile("rb")
    first = json.loads(lines.readline())
    sandbox.enter(first["setup"])
    # After the change of uid, which clears it.
    _end_with_parent()
    scope: dict = {"__name__": "task_program"}

    def answer(n: int, make) -> None:
        try:
            _send(sock, {**make(), "n": n})
        except OSError:
            os._exit(0)
        except BaseException as e:  # noqa: BLE001 (whatever the program raises is its answer)
            _send(sock, {"error": f"{type(e).__name__}: {e}"[:400], "n": n})

    def start():
        exec(compile(first["source"], "<program>", "exec"), scope)  # noqa: S102 (in this process only)
        return {"ready": True}

    def one(name: str, asked: dict):
        given = {"reward": ("state", "action"), "reset": ("state", "draws")}.get(name, ("state",))  # fmt: skip
        try:
            # Each is given a state of its own, so that none sees what another wrote into it.
            return _plain(scope[name](*(json.loads(json.dumps(asked[k])) for k in given)))  # fmt: skip
        except Exception as e:
            raise RuntimeError(f"`{name}` raised {type(e).__name__}: {e}") from None

    answer(1, start)
    for line in lines:
        asked = json.loads(line)
        answer(asked["n"], lambda: {name: one(name, asked) for name in asked["ask"]})
