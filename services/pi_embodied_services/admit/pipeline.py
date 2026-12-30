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

"""The admit step: episodes of one kind through the stages, and the decisions as the body of a ``dataset`` record.

An item is one episode: ``{"id", "digest", ...}`` with what its source read (:func:`sessions`, :func:`trajectories`,
:func:`units`). A stage is ``{"stage", "provider", "params", "each" | "across"}``: ``each(item)`` gives None or
``(reason, detail)`` for one episode, ``across(items)`` gives ``{id: (reason, detail)}`` over the episodes still
kept (ranking and duplicates need them together). The record itself (id, digest, parents) is written by
packages/embodied/src/infra/admit.ts from what is printed here."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from pi_embodied_services.admit import rules

SOURCES = ("sessions", "trajectories", "units")
Stage = dict[str, Any]


def sha256_files(paths: Iterable[Path]) -> str:
    h = hashlib.sha256()
    for p in paths:
        data = Path(p).read_bytes()
        h.update(len(data).to_bytes(8, "big"))
        h.update(data)
    return h.hexdigest()


def decide(
    source: str,
    items: Sequence[dict[str, Any]],
    stages: Sequence[Stage],
    task_of: Callable[[dict[str, Any]], dict] | None = None,
) -> dict:
    """Run ``stages`` in order over ``items`` and give the decisions: the body of the dataset record. With
    ``task_of`` every kept episode also holds its task instance (``task``: the fields it recorded), which a later
    evaluation of what is trained on it is compared with."""
    if source not in SOURCES:
        raise ValueError(f"source is one of {SOURCES}, not {source!r}")
    ids = [it["id"] for it in items]
    if len(set(ids)) != len(ids):
        raise ValueError("two episodes share an id")
    order = {s: i for i, s in enumerate(rules.STAGES)}
    seen = -1
    why: dict[str, dict[str, Any]] = {}
    for st in stages:
        if st["stage"] not in order or order[st["stage"]] < seen:
            raise ValueError(
                f"stage {st['stage']!r} is out of order: the stages run as {', '.join(rules.STAGES)}"
            )
        seen = order[st["stage"]]
        kept = [it for it in items if it["id"] not in why]
        if "across" in st:
            found = st["across"](kept)
        else:
            found = {it["id"]: r for it in kept if (r := st["each"](it)) is not None}
        for i, (reason, detail) in found.items():
            # A provider may name the stage its reason belongs to (the planner export's rule spans three).
            stage = st["stage_of"](reason) if "stage_of" in st else st["stage"]
            why[i] = {
                "stage": stage,
                "provider": st["provider"],
                "reason": reason,
                "detail": detail,
            }
    episodes = [
        {
            "id": it["id"],
            "digest": it.get("digest"),
            "decision": "excluded" if it["id"] in why else "kept",
            **(
                why.get(it["id"])
                or {"stage": None, "provider": None, "reason": None, "detail": None}
            ),
            **({"task": _task(task_of(it))} if task_of and it["id"] not in why else {}),
        }
        for it in items
    ]
    counts: dict[str, int] = {}
    for e in episodes:
        if e["decision"] == "excluded":
            key = f"{e['stage']}/{e['reason']}"
            counts[key] = counts.get(key, 0) + 1
    return {
        "source": source,
        "stages": [
            {"stage": s["stage"], "provider": s["provider"], "params": s["params"]}
            for s in stages
        ],
        "episodes": episodes,
        "totals": {
            "episodes": len(episodes),
            "kept": sum(e["decision"] == "kept" for e in episodes),
            "excluded": dict(sorted(counts.items())),
        },
    }


def _task(fields: dict[str, Any]) -> dict[str, Any] | None:
    """The recorded task fields, or None when the episode recorded none."""
    return {
        k: v for k, v in fields.items() if isinstance(v, (str, int, float, bool))
    } or None


def kept(body: dict) -> list[str]:
    return [e["id"] for e in body["episodes"] if e["decision"] == "kept"]


def _ids(paths: Sequence[Path]) -> list[str]:
    """Each path's id: its last component, with as many parents in front as tell all of them apart."""
    parts = [p.resolve().parts for p in paths]
    for n in range(1, max((len(p) for p in parts), default=1) + 1):
        ids = ["/".join(p[-n:]) for p in parts]
        if len(set(ids)) == len(ids):
            return ids
    raise ValueError("the same episode is named twice")


def sessions(roots: Iterable[Path]) -> tuple[list[dict[str, Any]], list[Path]]:
    """The pi sessions below ``roots`` as items (flywheel/planner_export.py's readers), and the sessions a directory
    search passed over."""
    from pi_embodied_services.flywheel import planner_export as px

    found, passed_over = px.find_sessions(roots)
    items = []
    for session, name in zip(found, _ids([s for s in found])):
        entries = px.branch(px._read_jsonl(session))
        status, result = px.outcome(session, entries)
        task = next(
            (
                e.get("data")
                for e in entries
                if e.get("type") == "custom" and e.get("customType") == px.TASK_ENTRY
            ),
            {},
        )
        items.append(
            {
                "id": name,
                "digest": sha256_files([session]),
                "path": session,
                "entries": entries,
                "status": status,
                "result": result,
                "unparsed": px.unparsed_call(entries, result),
                # Read only for an episode with a wanted verdict, as the export reads it.
                "planner": lambda result=result, entries=entries: px.planner_type(
                    result, entries
                ),
                "task": {**(task or {})},
            }
        )
    return items, passed_over


def trajectories(paths: Iterable[Path], spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Raw Flywheel episodes (``episode.json`` with ``transitions.npz``) as items: each validated against the
    robot's ``spec`` (flywheel/episode.py), with what refused it when it does not hold."""
    from pi_embodied_services.flywheel.episode import validate_episode

    dirs = [
        Path(p)
        for p in paths
        if Path(p).is_dir() and not Path(p).name.endswith(".partial")
    ]
    items = []
    for path, name in zip(dirs, _ids(dirs)):
        item: dict[str, Any] = {"id": name, "digest": None, "path": path, "spec": spec}
        try:
            item["metadata"] = validate_episode(path, spec=spec)
            item["digest"] = sha256_files(
                [path / "episode.json", path / "transitions.npz"]
            )
        except (OSError, ValueError, KeyError) as e:
            item["invalid"] = str(e)
        items.append(item)
    return items


def units(root: Path) -> list[dict[str, Any]]:
    """Unit-token rollouts (``<root>/<task>/rollout_*`` or ``<root>/rollout_*`` with ``actions.jsonl``)."""
    from pi_embodied_services.finetuned.check_dataset import task_dirs

    eps = [
        ep
        for task in task_dirs(Path(root))
        for ep in sorted(task.glob("rollout_*"))
        if (ep / "actions.jsonl").exists()
    ]
    return [
        {
            "id": name,
            "digest": sha256_files(
                [p for p in (ep / "actions.jsonl", ep / "metadata.json") if p.exists()]
            ),
            "path": ep,
        }
        for ep, name in zip(eps, _ids(eps))
    ]


def instances(path: Path) -> list[dict[str, Any]]:
    """The task instances an evaluation holds: a JSON file with a list of them (objects of task fields), or an
    eval dir, whose every session's ``robot_task`` entry is one (the seed included)."""
    from pi_embodied_services.flywheel import planner_export as px

    path = Path(path)
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list) or not all(
            isinstance(i, dict) and i for i in data
        ):
            raise ValueError(
                f"{path}: a list of task instances (objects of task fields)"
            )
        return data
    found, _ = px.find_sessions([path])
    out = []
    for session in found:
        for e in px._read_jsonl(session):
            if e.get("type") == "custom" and e.get("customType") == px.TASK_ENTRY:
                if e.get("data"):
                    out.append(dict(e["data"]))
    if not out:
        raise ValueError(f"{path}: no session with a robot_task entry")
    return out


# The stages, built from their parameters: what the command line and the exporters share.


def session_stage(
    *,
    any_outcome: bool = False,
    include: Iterable[str] = (),
    planners: Iterable[str] = rules.MODEL_PLANNERS,
) -> Stage:
    include, planners = sorted(set(include)), sorted(set(planners))
    unknown = set(include) - set(rules.INCLUDES)
    if unknown:
        raise ValueError(f"include takes {rules.INCLUDES}, not {sorted(unknown)}")

    def each(it: dict[str, Any]) -> rules.Refusal | None:
        reason = rules.session_reason(
            it["status"],
            it["unparsed"],
            it["planner"],
            it["result"],
            {},
            any_outcome=any_outcome,
            include=include,
            planners=planners,
        )
        return None if reason is None else (reason, None)

    return {
        "stage": "validity",
        "provider": "planner_session",
        "params": {
            "any_outcome": any_outcome,
            "include": include,
            "planners": planners,
        },
        "each": each,
        "stage_of": rules.stage_of,
    }


def trajectory_stages(*, include_failures: bool = False) -> list[Stage]:
    stages: list[Stage] = [
        {
            "stage": "validity",
            "provider": "flywheel_episode",
            "params": {},
            "each": lambda it: (
                ("invalid_episode", it["invalid"]) if "invalid" in it else None
            ),
        }
    ]
    if not include_failures:
        stages.append(
            {
                "stage": "outcome",
                "provider": "environment_success",
                "params": {},
                "each": lambda it: rules.environment_success(it["metadata"]),
            }
        )
    return stages


def expert_privileged(it: dict[str, Any]) -> bool:
    """Whether a raw episode says a scripted expert that read the simulator's state planned it."""
    return it.get("metadata", {}).get("privileged") is True


def expert_stage(*, include_privileged: bool = False) -> Stage:
    """The planner sessions' rule for a run with simulator truth on offer, for a raw episode that is marked so (an
    expert's, packages/embodied/src/infra/expert.ts). Its images and states are the robot's own; its actions are not
    ones a policy that sees only those could have chosen."""
    return {
        "stage": "hygiene",
        "provider": "expert_privileged",
        "params": {"include": ["privileged"] if include_privileged else []},
        "each": lambda it: (
            ("privileged", None)
            if expert_privileged(it) and not include_privileged
            else None
        ),
    }


def _columns(text: str | None) -> list[int] | None:
    if not text:
        return None
    out: list[int] = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out.extend(range(int(lo), int(hi or lo) + 1))
    return out


def motion_stage(
    *,
    joints: str,
    columns: str | None = None,
    unit: str = "rad",
    max_jump_deg: float | None = 30.0,
    max_reversal_frac: float | None = None,
    deadband_rad: float = 1e-3,
) -> Stage:
    if unit not in ("rad", "deg"):
        raise ValueError("the joint unit is rad or deg")
    cols = _columns(columns)

    def each(it: dict[str, Any]) -> rules.Refusal | None:
        q = joint_array(it["path"], joints, cols, unit)
        if isinstance(q, tuple):
            return q
        return rules.joint_motion(
            q,
            max_jump_deg=max_jump_deg,
            max_reversal_frac=max_reversal_frac,
            deadband_rad=deadband_rad,
        )

    return {
        "stage": "quality",
        "provider": "joint_motion",
        "params": {
            "joints": joints,
            "columns": columns,
            "unit": unit,
            "max_jump_deg": max_jump_deg,
            "max_reversal_frac": max_reversal_frac,
            "deadband_rad": deadband_rad,
        },
        "each": each,
    }


def joint_array(path: Path, key: str, cols: list[int] | None, unit: str) -> Any:
    import numpy as np

    with np.load(Path(path) / "transitions.npz", allow_pickle=False) as data:
        if key not in data.files:
            return "joints_unreadable", f"transitions.npz has no {key}"
        q = np.asarray(data[key], dtype=np.float64)
    if q.ndim != 2 or (cols and max(cols) >= q.shape[1]):
        return "joints_unreadable", f"{key} has shape {q.shape}"
    q = q[:, cols] if cols else q
    return np.radians(q) if unit == "deg" else q


def limits_stage(
    limits_file: Path,
    *,
    fps: float | None,
    joints: str | None = None,
    columns: str | None = None,
    unit: str = "rad",
) -> Stage:
    import numpy as np

    from pi_embodied_services.components.limits import load_limits

    limits = load_limits(limits_file, mode="refuse")
    cols = _columns(columns)
    dt = 1.0 / fps if fps else None

    def each(it: dict[str, Any]) -> rules.Refusal | None:
        with np.load(Path(it["path"]) / "transitions.npz", allow_pickle=False) as data:
            actions = np.asarray(data["actions"], dtype=np.float64)
        q = None
        if joints:
            q = joint_array(it["path"], joints, cols, unit)
            if isinstance(q, tuple):
                return q
        return rules.within_limits(limits, actions=actions, joints=q, dt=dt)

    return {
        "stage": "quality",
        "provider": "robot_limits",
        "params": {
            "limits_sha256": limits.source["sha256"] if limits.source else None,
            "joints": joints,
            "columns": columns,
            "unit": unit,
            "fps": fps,
        },
        "each": each,
    }


def unit_stage() -> Stage:
    return {
        "stage": "quality",
        "provider": "unit_tokens",
        "params": {"source": "Show-Harness scripts/robolab/check_dataset.py @137d571"},
        "each": lambda it: rules.unit_tokens(it["path"]),
    }


def overlap_stage(against: Path, task_of: Callable[[dict[str, Any]], dict]) -> Stage:
    held = instances(against)
    digest = hashlib.sha256(
        json.dumps(held, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()

    def each(it: dict[str, Any]) -> rules.Refusal | None:
        task = task_of(it)
        # An instance that names a field the episode did not record can never match it: an episode no instance can
        # be compared with was not checked, which must not read as "no overlap".
        known = {k for k, v in task.items() if v is not None}
        if not any(set(inst) <= known for inst in held):
            raise ValueError(
                f"{it['id']}: no instance of {against} can be compared with it: the episode records "
                f"{', '.join(sorted(known)) or 'no task field'}, the instances name "
                f"{', '.join(sorted({k for i in held for k in i}))}"
            )
        return rules.overlap(task, held)

    return {
        "stage": "hygiene",
        "provider": "eval_overlap",
        "params": {"instances": len(held), "instances_sha256": digest},
        "each": each,
    }


def score_stages(
    score_of: Callable[[dict[str, Any]], float | None],
    name: str,
    *,
    minimum: float | None = None,
    share: float | None = None,
) -> list[Stage]:
    stages: list[Stage] = []
    if minimum is not None:
        stages.append(
            {
                "stage": "selection",
                "provider": "score_threshold",
                "params": {"score": name, "min": minimum},
                "each": lambda it: rules.below(score_of(it), minimum),
            }
        )
    if share is not None:

        def across(items: list[dict[str, Any]]) -> dict[str, rules.Refusal]:
            scores = {it["id"]: score_of(it) for it in items}
            missing = {i: ("no_score", None) for i, s in scores.items() if s is None}
            top = rules.top_share(
                {i: s for i, s in scores.items() if s is not None}, share
            )
            return {
                **missing,
                **{
                    i: ("below_top_share", None)
                    for i in scores
                    if i not in top and i not in missing
                },
            }

        stages.append(
            {
                "stage": "selection",
                "provider": "top_share",
                "params": {"score": name, "share": share},
                "across": across,
            }
        )
    return stages


def dedup_stage() -> Stage:
    return {
        "stage": "dedup",
        "provider": "content_digest",
        "params": {},
        "across": lambda items: {
            i: ("duplicate", f"of {first}")
            for i, first in rules.duplicates(
                [(it["id"], it.get("digest")) for it in items]
            ).items()
        },
    }
