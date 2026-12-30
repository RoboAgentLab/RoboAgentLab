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

"""The admission rules, as plain functions over what an episode recorded: no file is read here but a unit-token
rollout's own (finetuned/check_dataset.py reads it). A rule gives None for an episode it lets pass, else
``(reason, detail)``: a short code the decision record counts by, and the words for a person (or None)."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

#: The stages, in the order the admit step runs them.
STAGES = ("validity", "outcome", "quality", "hygiene", "selection", "dedup")

#: What an outcome rule leaves out unless asked for (``include``).
INCLUDES = ("privileged", "operator")

#: The modules the registry tiers O3 (packages/embodied/src/infra/modules/registry.json): a run that composed one
#: had simulator ground truth on offer. Held to the registry by services/tests/test_planner_export.py.
GROUND_TRUTH_MODULES = (
    "obs/sim_state",
    "obs/gt_poses",
    "obs/success_query",
    "obs/gt_scene_graph",
    "obs/env_source",
)
#: Planner providers that are no model planning: a recording run again, or a person in the model's place.
NON_MODEL_PROVIDERS = ("flash", "replay", "human")
#: The planner types that are a model planning (packages/embodied/src/planner/kind.ts).
MODEL_PLANNERS = ("model", "ensemble", "fallback", "roles", "score", "finetuned")

#: An episode's statuses that an outcome rule reads; any other status is an episode that did not validly finish.
SCORED = ("success", "failure")

Refusal = tuple[str, str | None]


def excluded(
    result: dict[str, Any], conv: dict[str, Any], include: set[str]
) -> str | None:
    """Why an episode is left out by default: ``privileged`` (``--privileged``: the simulator's
    ground truth was on offer), ``ground_truth`` (its ``modules`` hold one the registry tiers O3,
    ``GROUND_TRUTH_MODULES``, or it is a nav_sim run with ``nav_scene_graph``: simulator truth was on
    offer another way), ``operator`` (a human judged or ended it), or None. ``include``
    ``privileged`` takes both kinds of ground truth."""
    if "privileged" not in include:
        if result.get("privileged"):
            return "privileged"
        modules = result.get("modules")
        # A reference may name its implementation after a colon (obs/segmenter:sam3).
        if isinstance(modules, list) and any(
            isinstance(m, str) and m.split(":")[0] in GROUND_TRUTH_MODULES
            for m in modules
        ):
            return "ground_truth"
        # nav_sim's scene graph was recorded as obs/scene_graph (or, in pure code runs, not at all)
        # before it was tiered O3; its own field has said that the graph was on offer since it came.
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


def stage_of(reason: str) -> str:
    """The stage a session's reason belongs to: ground truth on offer is a leak (hygiene), a verdict of failure and
    who judged or planned the episode are the outcome's, and a status that is no verdict (an error, a timeout, a
    reply left unparsed) is an episode that cannot be read as one (validity)."""
    if reason in ("privileged", "ground_truth"):
        return "hygiene"
    if reason in ("failure", "operator", "not_successful"):
        return "outcome"
    if reason.startswith("planner_") and reason not in (
        "planner_error",
        "planner_unparsed_call",
    ):
        return "outcome"
    return "validity"


def session_reason(
    status: str,
    unparsed: bool,
    planner: Any,
    result: dict[str, Any],
    conv: dict[str, Any],
    *,
    any_outcome: bool = False,
    include: Iterable[str] = (),
    planners: Iterable[str] = MODEL_PLANNERS,
) -> str | None:
    """Why a planner session is no training data, or None: the rule of the planner export
    (flywheel/planner_export.py), in its order. ``status`` is the episode's (eval.sh's: ``success``, ``failure``,
    or what kept it from a verdict); a reply that left a tool call as text (``unparsed``) is no training target;
    without ``any_outcome`` only a success is wanted; a session no model planned (``planners``; ``all`` takes
    every type) is left out as ``planner_<type>``; then ``excluded``. ``planner`` is the type, or a function that
    gives it, called only for an episode with a wanted verdict (the type is read from the session's turns)."""
    if status in SCORED and unparsed:
        status = "planner_unparsed_call"
    if not (status in SCORED if any_outcome else status == "success"):
        return status
    planners = set(planners)
    if callable(planner):
        planner = planner()
    if "all" not in planners and planner not in planners:
        return f"planner_{planner}"
    return excluded(result, conv, set(include))


def _js_true(v: Any) -> bool:
    # What the TypeScript side reads as true (a JSON value's truthiness there: an empty list or object is true).
    return not (v is None or v is False or v == "" or (_number(v) and v == 0))


def _number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def judged_failed(r: Mapping[str, Any]) -> bool:
    """Whether the environment or the operator judged a run a failure (packages/embodied/src/infra/admit.ts
    ``judgedFailed``): ``success`` (not where the row says it is not known), ``terminated`` where a robot reports
    its success so (LIBERO), or an operator's verdict. A row without any is not judged."""
    if r.get("success_known") is not False and isinstance(r.get("success"), bool):
        if r["success"] is False:
            return True
    elif "success" not in r and r.get("terminated") is False:
        return True
    v = r.get("operator_verdict")
    return isinstance(v, str) and v != "success"


def claimed_success(r: Mapping[str, Any] | None) -> bool:
    """The teacher-session rule (admit.ts ``claimedSuccess``, which sessions_to_sft.ts keeps sessions by): the
    result claims success, is not judged a failure, has no env or planner error, and its last reply left no tool
    call unparsed."""
    return (
        isinstance(r, Mapping)
        and r.get("claimed") == "success"
        and isinstance(r.get("claimed"), str)
        and not judged_failed(r)
        and r.get("env_error") is not True
        and not _js_true(r.get("planner_error"))
        and r.get("planner_unparsed_call") is not True
    )


def result_success(r: Mapping[str, Any] | None) -> bool:
    """The rule for a session read alone (admit.ts ``resultSuccess``, annotate.ts): the result's own ``success``
    is true."""
    return isinstance(r, Mapping) and r.get("success") is True


def environment_success(metadata: Mapping[str, Any]) -> Refusal | None:
    """The rule for a raw trajectory (flywheel/export.py): its ``is_success``, which the recorder set from the
    robot's success mask and ``validate_episode`` held to the transitions."""
    return None if metadata["is_success"] else ("failure", None)


def unit_tokens(ep: Path) -> Refusal | None:
    """Show-Harness's contract for a unit-token rollout (finetuned/check_dataset.py ``check_episode``)."""
    from pi_embodied_services.finetuned.check_dataset import check_episode

    problems = check_episode(ep)
    if problems is None:
        return "still_generating", None
    if not problems:
        return None
    return "unit_contract", "; ".join(p.removeprefix(f"{ep}: ") for p in problems)


def joint_motion(
    q: Any,
    *,
    max_jump_deg: float | None = 30.0,
    max_reversal_frac: float | None = None,
    deadband_rad: float = 1e-3,
) -> Refusal | None:
    """Joint positions per step (``[T, J]``, rad): no joint may change by more than ``max_jump_deg`` between two
    steps (a discontinuity: open-evo-wam's filter drops a joint jump above 30 degrees), and no joint may reverse
    its direction in more than ``max_reversal_frac`` of its moves (a move is a change above ``deadband_rad``; a
    reversal is a move against the one before it; jitter around a pose labels noise as motion). None turns a
    check off; the reversal limit is off by default, since the catalogue gives no number for it."""
    import numpy as np

    q = np.asarray(q, dtype=np.float64)
    if q.ndim != 2 or not np.isfinite(q).all():
        return "joints_unreadable", f"joint positions of shape {q.shape}"
    if q.shape[0] < 2:
        return None
    d = np.diff(q, axis=0)
    if max_jump_deg is not None:
        jump = np.abs(d)
        t, j = np.unravel_index(int(np.argmax(jump)), jump.shape)
        if math.degrees(float(jump[t, j])) > max_jump_deg:
            return (
                "joint_jump",
                f"joint {j} changes {math.degrees(float(jump[t, j])):.1f} deg at step {t}; the limit is {max_jump_deg:g} deg",
            )
    if max_reversal_frac is not None:
        for j in range(d.shape[1]):
            moves = np.sign(d[:, j][np.abs(d[:, j]) > deadband_rad])
            if moves.size < 2:
                continue
            flips = int((moves[1:] != moves[:-1]).sum())
            frac = flips / (moves.size - 1)
            if frac > max_reversal_frac:
                return (
                    "direction_reversals",
                    f"joint {j} reverses in {flips} of {moves.size - 1} moves ({100 * frac:.0f}%); the limit is {100 * max_reversal_frac:g}%",
                )
    return None


def within_limits(
    limits: Any, *, actions: Any = None, joints: Any = None, dt: float | None = None
) -> Refusal | None:
    """The robot's own limits (components/limits.py, in refuse mode) over a recorded episode: every action after
    the one before it (``check_action``), and every joint position as a target from the one before it
    (``check_joints``, ``dt`` seconds apart). The first command the filter would have refused excludes it."""
    import numpy as np

    if actions is not None:
        prev = None
        for t, a in enumerate(np.asarray(actions, dtype=np.float64)):
            verdict = limits.check_action(a, prev)
            if verdict.verdict != "ok":
                return "limits", f"action {t}: {verdict.reason}"
            prev = a
    if joints is not None:
        q = np.asarray(joints, dtype=np.float64)
        for t in range(1, len(q)):
            verdict = limits.check_joints(q[t], q[t - 1], dt=dt)
            if verdict.verdict != "ok":
                return "limits", f"joints at step {t}: {verdict.reason}"
    return None


def _same(a: Any, b: Any) -> bool:
    # A task flag is recorded as the text the command line gave ("3"); a suite file may hold the number.
    return a == b or (
        not isinstance(a, (dict, list))
        and not isinstance(b, (dict, list))
        and a is not None
        and b is not None
        and str(a) == str(b)
    )


def overlap(
    task: Mapping[str, Any], instances: Sequence[Mapping[str, Any]]
) -> Refusal | None:
    """Whether an episode's task (its ``robot_task`` fields, the robot among them) is one an evaluation holds:
    an instance matches when the task has every field it names, with the same value. An instance that names a
    suite alone holds every task of the suite; one with the seed holds that start alone."""
    for i, inst in enumerate(instances):
        if inst and all(k in task and _same(task[k], v) for k, v in inst.items()):
            return "eval_overlap", f"instance {i}: {dict(sorted(inst.items()))}"
    return None


def below(score: float | None, minimum: float) -> Refusal | None:
    """A score threshold: kept at ``minimum`` or above; an episode without the score is excluded."""
    if score is None or not math.isfinite(score):
        return "no_score", None
    if score < minimum:
        return "below_threshold", f"{score:g} is below {minimum:g}"
    return None


def top_share(scores: Mapping[str, float], share: float) -> set[str]:
    """The ids of the best ``share`` of the scored episodes: ``ceil(share * n)`` of them, the higher score first
    and, between equal scores, the id that sorts first."""
    if not 0 < share <= 1:
        raise ValueError("a top share is above 0 and at most 1")
    ranked = sorted(scores, key=lambda i: (-scores[i], i))
    return set(ranked[: math.ceil(share * len(ranked))])


def duplicates(digests: Sequence[tuple[str, str | None]]) -> dict[str, str]:
    """Of ``(id, digest)`` in order, the ids whose digest an earlier one holds, each with that earlier id."""
    first: dict[str, str] = {}
    out: dict[str, str] = {}
    for i, d in digests:
        if d is None:
            continue
        if d in first:
            out[i] = first[d]
        else:
            first[d] = i
    return out
