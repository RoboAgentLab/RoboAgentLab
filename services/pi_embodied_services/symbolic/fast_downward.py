"""Plan with a Fast Downward the operator installed (``exec/pddl``; ``plan.py --fast-downward <its fast-downward.py>``).

Fast Downward is GPL-3.0 and is not part of this package: nothing of it is copied, shipped or fetched here. It runs as a
program of its own, on two files, and answers with a third.

    fast-downward.py --overall-time-limit 60s --plan-file plan --sas-file output.sas [--alias <name>] domain.pddl problem.pddl [--search <text>]

``--search`` names one of :data:`SEARCHES`: the first plan of LAMA, LAMA until the time is up, or a plan of least cost
by LM-cut or by the empty heuristic. The problem is read by this package's parser first, so the language is the same as
the built-in planner's; the plan that comes back is checked step by step on the problem before anything believes it.
The program gets the folder it works in and an environment without the caller's keys, and is stopped with everything it
started when the time is up.
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from . import pddl

#: What ``--search`` may name with this planner, and what the program is asked for.
SEARCHES: dict[str, tuple[list[str], list[str]]] = {
    "lama-first": (["--alias", "lama-first"], []),
    "lama": (["--alias", "seq-sat-lama-2011"], []),
    "seq-opt-lmcut": (["--alias", "seq-opt-lmcut"], []),
    "astar-lmcut": ([], ["--search", "astar(lmcut())"]),
    "astar-blind": ([], ["--search", "astar(blind())"]),
}
#: The program's exit codes (its driver's documentation): no plan exists; out of time or memory.
_UNSOLVABLE = (10, 11)
#: The program cannot read what it was given, the writer's to mend.
_INPUT = 31
_LIMIT = {12: "its search gave up without proving anything", 20: "out of memory", 21: "out of time", 22: "out of memory", 23: "out of time", 24: "out of time and memory"}  # fmt: skip
#: How long after its own limit the program is stopped from outside, seconds.
GRACE_S = 5.0
_KEPT = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "SYSTEMROOT")
_LOG = 1 << 20


class FastDownwardError(RuntimeError):
    """The program is not there, broke down, or answered with a plan that does not hold: nothing a writer of PDDL could
    mend."""


@dataclass
class Answer:
    status: str  # solved | unsolvable | limit
    plan: list[tuple[str, ...]]
    expanded: int
    seconds: float
    #: Why, for ``limit``.
    reason: str | None = None


def _command(program: str) -> list[str]:
    path = Path(program).expanduser()
    if not path.is_file():
        raise FastDownwardError(f"no Fast Downward at {program}: name its fast-downward.py")  # fmt: skip
    path = path.resolve()
    # A checkout that lost its executable bits is still a Python program.
    return [str(path)] if os.access(path, os.X_OK) else [sys.executable, str(path)]


def _run(cmd: list[str], cwd: Path, seconds: float) -> tuple[int | None, str]:
    """The exit code, None when it had to be stopped, and the end of what it printed."""
    env = {k: v for k, v in os.environ.items() if k in _KEPT}
    with tempfile.TemporaryFile() as log:
        try:
            p = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)  # fmt: skip
        except OSError as e:
            raise FastDownwardError(f"Fast Downward does not start: {e}") from None
        try:
            code = p.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            code = None
        finally:
            # Its driver starts the translator and the search as programs of their own.
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            p.wait()
        size = log.seek(0, os.SEEK_END)
        log.seek(max(0, size - _LOG))
        return code, log.read().decode("utf-8", "replace")


def _plans(folder: Path) -> list[Path]:
    """The plan files, the last (LAMA numbers them, each better than the one before) at the end."""
    found = [p for p in folder.iterdir() if re.fullmatch(r"plan(\.\d+)?", p.name) and p.is_file()]  # fmt: skip
    return sorted(found, key=lambda p: int(p.suffix[1:] or 0))


def version(program: str) -> str | None:
    """What the program calls its version; None when it does not say."""
    with tempfile.TemporaryDirectory(prefix="fast-downward-") as d:
        code, text = _run([*_command(program), "--version"], Path(d), 30.0)
    line = text.strip().splitlines()[-1:] if code == 0 else []
    return line[0].strip()[:80] if line else None


def search(program: str, domain_text: str, problem_text: str, domain: pddl.Domain, problem: pddl.Problem, how: str, seconds: float) -> Answer:  # fmt: skip
    """``problem`` planned by the program at ``program``; PddlError when it cannot read the problem, FastDownwardError when
    it fails or its plan does not hold."""
    if how not in SEARCHES:
        raise pddl.PddlError(f"search {how} is not one of {', '.join(SEARCHES)}")
    before, after = SEARCHES[how]
    with tempfile.TemporaryDirectory(prefix="fast-downward-") as d:
        folder = Path(d)
        (folder / "domain.pddl").write_text(domain_text)
        (folder / "problem.pddl").write_text(problem_text)
        limit = max(1, round(seconds))
        cmd = [*_command(program), "--overall-time-limit", f"{limit}s", "--plan-file", "plan", "--sas-file", "output.sas",
               *before, "domain.pddl", "problem.pddl", *after]  # fmt: skip
        start = time.monotonic()
        code, text = _run(cmd, folder, limit + GRACE_S)
        took = time.monotonic() - start
        expanded = sum(int(n) for n in re.findall(r"\bExpanded (\d+) state", text))  # fmt: skip
        plans = _plans(folder)
        # A plan counts however the search ended: LAMA writes one after the other until its time is up.
        if plans and (code is None or code in (0, 1, 2, 3) or code in _LIMIT):
            raw = plans[-1].read_text()
        elif code in _UNSOLVABLE:
            return Answer("unsolvable", [], expanded, took)
        elif code is None or code in _LIMIT:
            return Answer("limit", [], expanded, took, "out of time" if code is None else _LIMIT[code])  # fmt: skip
        else:
            tail = " | ".join(text.strip().splitlines()[-3:])[-400:]
            kind = pddl.PddlError if code == _INPUT else FastDownwardError
            raise kind(f"Fast Downward failed (exit {code}): {tail or 'it printed nothing'}")  # fmt: skip
    steps = [pddl.parse_step(s) for s in raw.splitlines() if s.strip() and not s.startswith(";")]  # fmt: skip
    ran = pddl.execute(domain, problem.objects, problem.init, steps)
    if ran["failed_at"] is not None:
        raise FastDownwardError(f"Fast Downward's plan does not hold on the problem: step {ran['failed_at'] + 1}, {ran['step']}: {ran['reason']}")  # fmt: skip
    if not pddl.goal_met(ran["state"], problem.goal):
        raise FastDownwardError(
            "Fast Downward's plan does not reach the problem's goal"
        )
    return Answer("solved", steps, expanded, took)
