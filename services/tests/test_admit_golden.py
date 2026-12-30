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

"""The fixture that holds the TypeScript outcome rules (packages/embodied/src/infra/admit.ts) to the ones here:
result rows with what each rule says of them, written by this side and read by test/admit.test.ts.

    ADMIT_GOLDEN_WRITE=1 pytest tests/test_admit_golden.py   # after a rule changed on purpose
"""

from __future__ import annotations

import itertools
import json
import os
from pathlib import Path

from pi_embodied_services.admit import rules

FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "packages/embodied/test/fixtures/admit-golden.json"
)
ABSENT = object()

FIELDS = {
    "claimed": [ABSENT, "success", "failure", None, True],
    "success": [ABSENT, True, False, None, "true"],
    "success_known": [ABSENT, False, True],
    "terminated": [ABSENT, False, True],
    "operator_verdict": [ABSENT, "success", "failure", "", True],
    "env_error": [ABSENT, True, False, "yes"],
    "planner_error": [ABSENT, "boom", "", False, 0, 1, [], {}],
    "planner_unparsed_call": [ABSENT, True, False, 1],
}


def rows() -> list[dict]:
    """Every pair of fields over all their values on a base row that passes, and each field alone on an empty row:
    a deterministic set that reaches every branch of the three rules."""
    base = {"claimed": "success", "success": True}
    out: list[dict] = [{}, dict(base)]
    seen = {json.dumps(r, sort_keys=True) for r in out}

    def add(row: dict) -> None:
        key = json.dumps(row, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(row)

    for (ka, va), (kb, vb) in itertools.combinations(FIELDS.items(), 2):
        for a, b in itertools.product(va, vb):
            row = dict(base)
            for k, v in ((ka, a), (kb, b)):
                if v is ABSENT:
                    row.pop(k, None)
                else:
                    row[k] = v
            add(row)
    for k, values in FIELDS.items():
        for v in values:
            if v is not ABSENT:
                add({k: v})
    return out


def golden() -> dict:
    return {
        "note": "Written by services/tests/test_admit_golden.py; do not edit by hand.",
        "stages": list(rules.STAGES),
        "cases": [
            {
                "result": r,
                "judged_failed": rules.judged_failed(r),
                "claimed_success": rules.claimed_success(r),
                "result_success": rules.result_success(r),
            }
            for r in rows()
        ],
    }


def test_the_fixture_is_what_the_rules_say():
    want = json.dumps(golden(), indent="\t", ensure_ascii=False) + "\n"
    if os.environ.get("ADMIT_GOLDEN_WRITE"):
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_text(want, encoding="utf-8")
    assert FIXTURE.read_text(encoding="utf-8") == want


def test_the_cases_reach_every_answer():
    cases = golden()["cases"]
    for rule in ("judged_failed", "claimed_success", "result_success"):
        assert {c[rule] for c in cases} == {True, False}, rule
    assert len(cases) > 400
    # No row, and a row that is no object.
    assert not rules.claimed_success(None) and not rules.result_success(None)
