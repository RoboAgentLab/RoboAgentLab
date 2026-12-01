"""Suite-wide guards."""

from __future__ import annotations

import time

import pytest

from pi_embodied_services.utils import code_exec

#: The clock functions tests stub. A replacement left on the global ``time`` module outlives its
#: test: a helper that set ``time.sleep = lambda s: None`` once made every later test in the
#: process sleep for zero seconds, and the stop-timing tests failed in full-suite runs only.
_REAL_TIME = {name: getattr(time, name) for name in ("sleep", "monotonic", "time")}


@pytest.fixture(autouse=True)
def _no_leaked_time_patches():
    """Fail the test that leaves a ``time`` function replaced, and restore it for the rest."""
    yield
    leaked = [n for n, f in _REAL_TIME.items() if getattr(time, n) is not f]
    for name in leaked:
        setattr(time, name, _REAL_TIME[name])
    assert not leaked, f"this test left time.{', time.'.join(leaked)} replaced"


@pytest.fixture(autouse=True)
def _allow_unisolated_programs(monkeypatch):
    """The tests run programs through code.run on whatever host runs them. A server that cannot
    give a program a uid of its own (not root, or not Linux) refuses code mode unless the
    operator opts out (code_exec.code_isolation_error), so the suite opts out for the programs
    it runs. A root server on Linux (CI) still runs them under its sandbox uid: the opt-out
    allows a program without one, it does not take one away
    (test_code_exec.py::test_a_root_server_isolates_with_the_opt_out_set). The refusal tests
    clear it and force the gate themselves."""
    monkeypatch.setenv(code_exec.ALLOW_UNISOLATED_ENV, "1")
    monkeypatch.delenv(code_exec.SANDBOX_UID_ENV, raising=False)
