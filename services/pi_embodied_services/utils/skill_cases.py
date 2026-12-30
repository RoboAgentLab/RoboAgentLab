"""The test cases beside a skill (pi's ``--skill-library``: ``<skill>/cases.json``), run where a skill always runs.

``python -m pi_embodied_services.utils.skill_cases`` reads one JSON object from stdin,
``{"tools": [{"name", "source", "sha256"}], "cases": {"<tool>": [<case>, ...]}}``, and prints
``{"tools": [<description>, ...], "cases": [{"tool", "case", "ok", "why"?}, ...]}``: the descriptions of
``utils/tool_check.py`` and whether each case held. It exits 0 when all did, 1 when a tool is refused or a case failed
(a refusal is one line on stderr), and 2 when no program may run on this host.

A case is one call::

    {"name": "...", "args": {...}, "robot": {"<primitive>": [<answer>, ...]},
     "calls": ["<primitive>", ...], "expect": <value>, "tolerance": 1e-6, "raises": "<text>"}

There is no robot. Each primitive the call reaches answers with the next value of its list under ``robot``, and one
that has none left fails the case. ``calls`` is the primitives in the order they were called, ``expect`` what the
function returns (numbers within ``tolerance``) and ``raises`` a part of the error it ends with; a case states one of
them at least. So a case shows what a skill computes and calls for given answers, and not that its motions work.

The function runs in :class:`code_exec.CodeRunner`'s child, behind the same boundary as a program of an episode: the
sandbox uid where the host can give one, else a refusal unless the operator opted out. Nothing of it runs in this
process.
"""

from __future__ import annotations

import json
import math
import sys
from typing import Any

from pi_embodied_services.utils import tool_check
from pi_embodied_services.utils.code_exec import (
    CodeIsolationError,
    CodeRunner,
    Primitive,
    reserved_names,
)

TIMEOUT_S = 20.0
MAX_CALLS = 200
MAX_CASES = 32
TOLERANCE = 1e-6
NONE_LEFT = "the case has no answer left for "
KEYS = frozenset(("name", "args", "robot", "calls", "expect", "tolerance", "raises"))


def same(a: Any, b: Any, tolerance: float) -> bool:
    """Whether two JSON values are equal, numbers within ``tolerance``."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b or math.isclose(a, b, rel_tol=0.0, abs_tol=tolerance)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k], tolerance) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(
            same(x, y, tolerance) for x, y in zip(a, b, strict=True)
        )
    return type(a) is type(b) and a == b


def _primitives(described: list[dict], answers: dict[str, list]) -> list[Primitive]:
    """A stand-in for every primitive the tools name: it gives the case's answers in order."""

    def stand_in(name: str) -> Primitive:
        left = list(answers.get(name, []))

        def answer(*_args: Any, **_kwargs: Any) -> Any:
            if not left:
                raise RuntimeError(f"{NONE_LEFT}{name}")
            return left.pop(0)

        return Primitive(name, answer, ("high",))

    return [
        stand_in(n) for n in sorted({n for d in described for n in d.get("uses", ())})
    ]


def run_case(
    tools: list[dict], described: list[dict], name: str, case: dict
) -> str | None:
    """Why ``case`` of tool ``name`` does not hold, or None. The call runs in the sandboxed child."""
    unknown = set(case) - KEYS
    if unknown:
        return f"unknown key {', '.join(sorted(unknown))}"
    if not {"expect", "calls", "raises"} & set(case):
        return "it states none of expect, calls and raises, so it checks nothing"
    runner = CodeRunner(_primitives(described, case.get("robot") or {}))
    # The arguments go in as a JSON text in a string literal: nothing of a case is code.
    args = json.dumps(json.dumps(case.get("args") or {}))
    out = runner.run(
        f"import json\nRESULT = {name}(**json.loads({args}))\n",
        timeout_s=TIMEOUT_S,
        max_calls=MAX_CALLS,
        tools=tools,
    )
    # Told by the runner's log: the function may have caught the error.
    for call in out["calls"]:
        if NONE_LEFT in str(call.get("error", "")):
            return f"{NONE_LEFT}{call['name']}"
    if "raises" in case:
        if out["status"] != "error" or str(case["raises"]) not in (out["error"] or ""):
            return f"it ended with {out['error'] or 'no error'}, not one with {case['raises']!r}"
    elif out["status"] != "ran":
        return str(out["error"])
    if "calls" in case:
        called = [c["name"] for c in out["calls"]]
        if called != case["calls"]:
            return f"it called {', '.join(called) or 'nothing'}, not {', '.join(case['calls']) or 'nothing'}"
    if "expect" in case and not same(
        out["result"], case["expect"], float(case.get("tolerance", TOLERANCE))
    ):
        got = json.dumps(out["result"])
        return f"it returned {got[:300]}, not {json.dumps(case['expect'])[:300]}"
    return None


def main(text: str | None = None) -> int:
    given = json.loads(sys.stdin.read() if text is None else text)
    tools, cases = given["tools"], given.get("cases") or {}
    try:
        described = tool_check.check_all(tools, reserved_names(()))
    except tool_check.ToolError as e:
        print(e, file=sys.stderr)
        return 1
    results = []
    unknown = set(cases) - {d["name"] for d in described}
    if unknown:
        print(f"cases of no tool: {', '.join(sorted(unknown))}", file=sys.stderr)
        return 1
    for name in sorted(cases):
        if len(cases[name]) > MAX_CASES:
            print(f"tool `{name}`: at most {MAX_CASES} cases", file=sys.stderr)
            return 1
        for i, case in enumerate(cases[name]):
            try:
                why = run_case(tools, described, name, case)
            except CodeIsolationError as e:
                print(f"no case can run here: {e}", file=sys.stderr)
                return 2
            results.append(
                {
                    "tool": name,
                    "case": str(case.get("name", i)),
                    "ok": why is None,
                    **({} if why is None else {"why": why}),
                }
            )
    print(json.dumps({"tools": described, "cases": results}))
    return 0 if all(r["ok"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
