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

"""The admission rules hold what the exporters kept before there was one module: each old rule is here verbatim,
compared with the shared one on generated episodes."""

from __future__ import annotations

import itertools
import random

from pi_embodied_services.admit import rules

OLD_GROUND_TRUTH = (
    "obs/sim_state",
    "obs/gt_poses",
    "obs/success_query",
    "obs/gt_scene_graph",
    "obs/env_source",
)
OLD_MODEL_PLANNERS = ("model", "ensemble", "fallback", "roles", "score", "finetuned")


def old_excluded(result, conv, include):
    # flywheel/planner_export.py excluded() at 3e91e4b88.
    if "privileged" not in include:
        if result.get("privileged"):
            return "privileged"
        modules = result.get("modules")
        if isinstance(modules, list) and any(
            isinstance(m, str) and m.split(":")[0] in OLD_GROUND_TRUTH for m in modules
        ):
            return "ground_truth"
        if result.get("nav_scene_graph") is True:
            return "ground_truth"
    judged = (
        result.get("operator_verdict")
        or result.get("operator_finished")
        or result.get("verdict_source")
    )
    if judged and "operator" not in include:
        return "operator"
    return None


def old_skip(
    status, unparsed, planner, result, *, fmt, include_failures, include, planners
):
    # export_planner's loop at 3e91e4b88, up to the first row it would build: the skip reason, or None.
    if status in ("success", "failure") and unparsed:
        status = "planner_unparsed_call"
    wanted = (
        status in ("success", "failure")
        if fmt == "verl-rl" or include_failures
        else status == "success"
    )
    if not wanted:
        return status
    why = (
        f"planner_{planner}"
        if "all" not in planners and planner not in planners
        else old_excluded(result, {}, include)
    )
    return why or None


def results(rng: random.Random):
    for _ in range(400):
        r = {}
        if rng.random() < 0.3:
            r["privileged"] = rng.choice([True, False, 1, 0, None])
        if rng.random() < 0.4:
            r["modules"] = rng.choice(
                [
                    ["obs/rgb", "act/tools"],
                    ["obs/gt_poses:sim"],
                    ["obs/segmenter:sam3", "obs/sim_state"],
                    "obs/sim_state",
                    [3, None],
                    ["obs/scene_graph"],
                    [],
                ]
            )
        if rng.random() < 0.2:
            r["nav_scene_graph"] = rng.choice([True, False, "yes"])
        for k in ("operator_verdict", "operator_finished", "verdict_source"):
            if rng.random() < 0.15:
                r[k] = rng.choice(["success", "failure", True, False, "", "operator"])
        yield r


def test_the_session_rule_is_the_planner_export_s():
    rng = random.Random(7)
    statuses = [
        "success",
        "failure",
        "env_error",
        "planner_error",
        "missing",
        "duplicate_result",
        "timeout",
        "None",
    ]
    planner_types = [*OLD_MODEL_PLANNERS, "human", "flash", "replay"]
    includes = [set(), {"privileged"}, {"operator"}, {"privileged", "operator"}]
    seen = set()
    for result in results(rng):
        status = rng.choice(statuses)
        unparsed = rng.random() < 0.15
        planner = rng.choice(planner_types)
        for fmt, failures, include in itertools.product(
            ("sharegpt", "verl-rl"), (False, True), includes
        ):
            for planners in (
                set(OLD_MODEL_PLANNERS),
                {*OLD_MODEL_PLANNERS, "human"},
                {"all"},
            ):
                old = old_skip(
                    status,
                    unparsed,
                    planner,
                    result,
                    fmt=fmt,
                    include_failures=failures,
                    include=include,
                    planners=planners,
                )
                new = rules.session_reason(
                    status,
                    unparsed,
                    planner,
                    result,
                    {},
                    any_outcome=fmt == "verl-rl" or failures,
                    include=include,
                    planners=planners,
                )
                assert new == old, (status, unparsed, planner, result, fmt, failures)
                seen.add(old)
    # The generator reaches every reason the export counts by, and the kept case.
    assert {
        None,
        "privileged",
        "ground_truth",
        "operator",
        "failure",
        "env_error",
    } <= seen
    assert {"planner_unparsed_call", "planner_human", "planner_flash"} <= seen
    assert rules.GROUND_TRUTH_MODULES == OLD_GROUND_TRUTH
    assert rules.MODEL_PLANNERS == OLD_MODEL_PLANNERS


def test_the_planner_is_read_only_for_a_wanted_verdict():
    def never():
        raise AssertionError("read for an episode with no wanted verdict")

    assert rules.session_reason("env_error", False, never, {}, {}) == "env_error"
    assert rules.session_reason("failure", False, never, {}, {}) == "failure"
    assert (
        rules.session_reason("success", True, never, {}, {}) == "planner_unparsed_call"
    )
    assert (
        rules.session_reason("success", False, lambda: "human", {}, {})
        == "planner_human"
    )


def test_each_reason_has_its_stage():
    stage = rules.stage_of
    assert [stage(r) for r in ("privileged", "ground_truth")] == ["hygiene"] * 2
    assert [
        stage(r) for r in ("failure", "operator", "planner_human", "planner_replay")
    ] == ["outcome"] * 4
    for r in (
        "env_error",
        "planner_error",
        "planner_unparsed_call",
        "missing",
        "timeout",
        "duplicate_result",
    ):
        assert stage(r) == "validity", r
