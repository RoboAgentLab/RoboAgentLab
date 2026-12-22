"""A parent can shut an RPC server down explicitly or by dropping its pipe."""

import subprocess
import sys

import pytest


@pytest.mark.parametrize("eof", [False, True])
def test_parent_watch(eof):
    script = (
        """
import threading
import time
from pi_embodied_services.utils.daemon import watch_parent_death
signal = threading.Event()
watch_parent_death(signal.set)
time.sleep(0.1)
assert not signal.is_set()
print("ready", flush=True)
if %s:
    assert signal.wait(4)
"""
        % eof
    )
    with subprocess.Popen(
        [sys.executable, "-c", script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as child:
        try:
            assert child.stdout.readline().strip() == "ready"
            if eof:
                child.stdin.close()
            assert child.wait(timeout=7) == 0, child.stderr.read()
        finally:
            if child.poll() is None:
                child.kill()
