"""An env server ends when the process its simulator runs in dies (utils/worker_watch.py)."""

import multiprocessing
import os
import signal
import subprocess
import sys
import textwrap
import time

import pytest

from pi_embodied_services.utils.worker_watch import WORKER_DIED, cause, end_with_worker

SPAWN = multiprocessing.get_context("spawn")


def _wait(pipe):
    """A worker as RLinf's: it ends when the server's end of the pipe closes."""
    try:
        pipe.recv()
    except EOFError:
        return
    os._exit(3)


def _started():
    ours, theirs = SPAWN.Pipe()
    process = SPAWN.Process(target=_wait, args=(theirs,), daemon=True)
    process.start()
    theirs.close()
    return process, ours


@pytest.mark.parametrize(
    ("end", "left"),
    [
        (lambda p, pipe: os.kill(p.pid, signal.SIGKILL), [WORKER_DIED]),
        (lambda p, pipe: os.kill(p.pid, signal.SIGSEGV), [WORKER_DIED]),
        (lambda p, pipe: pipe.send("fail"), [WORKER_DIED]),
        (lambda p, pipe: os.kill(p.pid, signal.SIGTERM), []),
        (lambda p, pipe: pipe.close(), []),
    ],
    ids=["killed", "crashed", "failed", "terminated", "ended"],
)
def test_the_server_leaves_when_the_worker_dies_and_not_when_it_is_stopped(end, left):
    process, pipe = _started()
    codes = []
    thread = end_with_worker(process, lambda: False, codes.append, grace_s=0.05)
    time.sleep(0.2)
    assert codes == [] and thread.is_alive()
    end(process, pipe)
    thread.join(20)
    assert not thread.is_alive() and codes == left


@pytest.mark.parametrize("late", [False, True])
def test_a_server_that_is_closing_is_left_alone(late):
    process, _pipe = _started()
    codes, closes_at = [], []

    def closing():
        # A server that is late says so a while after its worker died.
        closes_at.append(time.monotonic() + 0.3) if not closes_at else None
        return not late or time.monotonic() > closes_at[0]

    thread = end_with_worker(process, closing, codes.append, grace_s=0.6)
    os.kill(process.pid, signal.SIGKILL)
    thread.join(20)
    assert not thread.is_alive() and codes == []


def test_the_cause_is_named():
    assert cause(-9) == "SIGKILL, as the kernel does when memory runs out"
    assert cause(-11) == "SIGSEGV"
    assert cause(-99) == "signal 99"
    assert cause(1) == "exit code 1"


def test_a_call_that_waits_on_the_dead_worker_does_not_keep_the_server(tmp_path):
    script = tmp_path / "server.py"
    script.write_text(
        textwrap.dedent("""
        import multiprocessing, os, signal, time
        from pi_embodied_services.utils.worker_watch import end_with_worker

        def worker():
            time.sleep(60)

        if __name__ == "__main__":
            p = multiprocessing.get_context("spawn").Process(target=worker, daemon=True)
            p.start()
            end_with_worker(p, lambda: False, grace_s=0.05)
            os.kill(p.pid, signal.SIGKILL)
            time.sleep(60)
        """)
    )
    out = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        timeout=40,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    assert out.returncode == WORKER_DIED
    assert "the simulator's process died (SIGKILL" in out.stderr


def test_liberos_close_says_so_before_it_ends_the_worker():
    from types import SimpleNamespace

    from pi_embodied_services.robots.libero.env_server import LiberoEnvFacade

    facade = object.__new__(LiberoEnvFacade)
    seen = []
    env = SimpleNamespace(close=lambda: seen.append(facade._closing))
    facade._env, facade._closed = SimpleNamespace(env=env), False
    assert facade._closing is False
    facade.close()
    assert seen == [True]
