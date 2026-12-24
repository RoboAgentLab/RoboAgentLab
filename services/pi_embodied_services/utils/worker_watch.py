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
"""An env server whose simulator runs in a process of its own ends with it.

RLinf's LIBERO env steps in a worker process. When that process dies (the kernel kills it for memory, MuJoCo crashes),
the server lives on and every call answers a broken pipe: the planner spends the rest of the episode on it, and the
episode is scored as the planner's failure. :func:`end_with_worker` exits the server instead, which pi records as the
environment's error (``env_error``).
"""

from __future__ import annotations

import os
import signal
import sys
import threading
import time
from multiprocessing import connection
from typing import Any, Callable

#: The server's exit code when its worker died.
WORKER_DIED = 70
#: Exit codes of a worker that was asked to stop: its own end, SIGINT and SIGTERM.
_STOPPED = (0, -signal.SIGINT, -signal.SIGTERM)


def cause(code: int | None) -> str:
    """How the worker ended, in words."""
    if code is None or code >= 0:
        return f"exit code {code}"
    try:
        name = signal.Signals(-code).name
    except ValueError:
        name = f"signal {-code}"
    return f"{name}, as the kernel does when memory runs out" if code == -9 else name


def end_with_worker(
    process: Any,
    closing: Callable[[], bool],
    leave: Callable[[int], Any] = os._exit,
    grace_s: float = 1.0,
) -> threading.Thread:
    """Watch ``process`` (a started ``multiprocessing`` process) on a daemon thread and leave when it dies.

    A worker that stops because the server does is no death: ``closing()`` says so, and is asked again after
    ``grace_s``, since a signal to the whole process group reaches the worker first. ``leave`` ends the process at
    once, for a call may be waiting on the dead worker's pipe.
    """

    def watch() -> None:
        # The sentinel, not join(): the server's own close joins the process from another thread.
        connection.wait([process.sentinel])
        if closing():
            return
        time.sleep(grace_s)
        code = process.exitcode
        if closing() or code in _STOPPED:
            return
        print(
            f"the simulator's process died ({cause(code)}): the env server ends",
            file=sys.stderr,
            flush=True,
        )
        leave(WORKER_DIED)

    thread = threading.Thread(target=watch, name="worker-watch", daemon=True)
    thread.start()
    return thread
