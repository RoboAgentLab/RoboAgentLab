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

"""The admit step's command line: decide, and print (or write) the decisions.

    python -m pi_embodied_services.admit sessions <session.jsonl | dir>... [--include-failures]
        [--include-privileged] [--include-operator] [--include-planner <type>[,...]] [--against <file | eval dir>]
        [--score <result key> [--min-score X] [--top-share S]] [--keep-duplicates] [--out decisions.json]
    python -m pi_embodied_services.admit trajectories --robot R [--space S] <episode dir | dir of episode_*>...
        [--include-failures] [--joints KEY [--joint-columns 0-5,7-12] [--joint-unit rad|deg]]
        [--max-joint-jump-deg 30] [--max-reversal-frac F] [--limits FILE] [--against <file>]
        [--score return [--min-score X] [--top-share S]] [--include-privileged] [--keep-duplicates]
        [--out decisions.json]
    python -m pi_embodied_services.admit units <root> [--keep-duplicates] [--out decisions.json]

The output is the body of a ``dataset`` record; packages/embodied/src/scripts/admit.mjs runs this and stores it.
Exit 0 with the decisions written (whatever was kept), 1 on a refusal (a path that is no episode, a bad option).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

from pi_embodied_services.admit import pipeline, rules


def _trajectory_dirs(paths: list[Path]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        if (p / "episode.json").exists():
            out.append(p)
        elif p.is_dir():
            out.extend(sorted(d for d in p.rglob("episode_*") if d.is_dir()))
        else:
            raise ValueError(f"{p}: no episode directory")
    if not out:
        raise ValueError("no episode found")
    return out


def _return(it: dict[str, Any]) -> float | None:
    import numpy as np

    with np.load(Path(it["path"]) / "transitions.npz", allow_pickle=False) as data:
        return float(np.asarray(data["rewards"], dtype=np.float64).sum())


def _result_score(key: str):
    def score(it: dict[str, Any]) -> float | None:
        v = it["result"].get(key)
        return (
            float(v)
            if isinstance(v, (int, float)) and not isinstance(v, bool)
            else None
        )

    return score


#: The options each source reads; one given to another source is refused, since a filter that did not run must not
#: look as if it had.
_READS = {
    "sessions": {
        "include_failures",
        "include_privileged",
        "include_operator",
        "include_planner",
        "against",
        "with_tasks",
        "score",
        "min_score",
        "top_share",
    },
    "trajectories": {
        "include_failures",
        "include_privileged",
        "robot",
        "space",
        "joints",
        "joint_columns",
        "joint_unit",
        "max_joint_jump_deg",
        "max_reversal_frac",
        "limits",
        "against",
        "with_tasks",
        "score",
        "min_score",
        "top_share",
    },
    "units": set(),
}


def _check_options(args: argparse.Namespace, defaults: dict[str, Any]) -> None:
    given = {k for k, v in defaults.items() if getattr(args, k) != v}
    flag = lambda k: "--" + k.replace("_", "-")  # noqa: E731
    stray = sorted(
        given - _READS[args.source] - {"paths", "source", "keep_duplicates", "out"}
    )
    if stray:
        raise ValueError(f"{args.source} takes no {', '.join(map(flag, stray))}")
    motion = given & {
        "joint_columns",
        "joint_unit",
        "max_joint_jump_deg",
        "max_reversal_frac",
    }
    if motion and not args.joints:
        raise ValueError(f"{', '.join(map(flag, sorted(motion)))} needs --joints")
    if args.score and args.min_score is None and args.top_share is None:
        raise ValueError("--score needs --min-score or --top-share")
    for k in ("max_joint_jump_deg", "max_reversal_frac", "min_score", "top_share"):
        v = getattr(args, k)
        if v is not None and not math.isfinite(v):
            raise ValueError(f"{flag(k)} is a finite number")


def build(args: argparse.Namespace) -> dict:
    stages: list[pipeline.Stage]
    if args.source == "sessions":
        items, passed_over = pipeline.sessions(args.paths)
        if not items:
            raise ValueError("no pi session found")
        planners = [
            *rules.MODEL_PLANNERS,
            *(
                t.strip()
                for v in args.include_planner
                for t in v.split(",")
                if t.strip()
            ),
        ]
        stages = [
            pipeline.session_stage(
                any_outcome=args.include_failures,
                include=[
                    k
                    for k, on in (
                        ("privileged", args.include_privileged),
                        ("operator", args.include_operator),
                    )
                    if on
                ],
                planners=planners,
            )
        ]
        task_of = lambda it: it["task"]  # noqa: E731
        score_of = _result_score(args.score) if args.score else None
    elif args.source == "trajectories":
        from pi_embodied_services.flywheel.specs import spec as robot_spec

        spec = robot_spec(args.robot, args.space)
        items = pipeline.trajectories(_trajectory_dirs(args.paths), spec)
        stages = pipeline.trajectory_stages(include_failures=args.include_failures)
        if args.joints:
            stages.append(
                pipeline.motion_stage(
                    joints=args.joints,
                    columns=args.joint_columns,
                    unit=args.joint_unit,
                    max_jump_deg=args.max_joint_jump_deg,
                    max_reversal_frac=args.max_reversal_frac,
                )
            )
        if args.limits:
            stages.append(
                pipeline.limits_stage(
                    args.limits,
                    fps=spec.get("fps"),
                    joints=args.joints,
                    columns=args.joint_columns,
                    unit=args.joint_unit,
                )
            )
        # Only where it can decide something: an admission of episodes without the mark keeps the stages it had.
        if args.include_privileged or any(map(pipeline.expert_privileged, items)):
            stages.append(
                pipeline.expert_stage(include_privileged=args.include_privileged)
            )
        group = tuple(spec.get("group", ()))
        task_of = lambda it: {  # noqa: E731
            "robot": spec["robot"],
            **{k: it["metadata"].get(k) for k in group},
        }
        if args.score not in (None, "return"):
            raise ValueError("a trajectory's score is its return (--score return)")
        score_of = _return if args.score else None
    else:
        if len(args.paths) != 1:
            raise ValueError("units takes one root")
        items = pipeline.units(args.paths[0])
        if not items:
            raise ValueError(f"no rollout with actions.jsonl under {args.paths[0]}")
        stages = [pipeline.unit_stage()]
        task_of = score_of = None
    if args.against:
        if task_of is None:
            raise ValueError("unit-token rollouts name no task instance to compare")
        stages.append(pipeline.overlap_stage(args.against, task_of))
    if args.min_score is not None or args.top_share is not None:
        if score_of is None:
            raise ValueError("--min-score and --top-share need --score")
        stages.extend(
            pipeline.score_stages(
                score_of, args.score, minimum=args.min_score, share=args.top_share
            )
        )
    if not args.keep_duplicates:
        stages.append(pipeline.dedup_stage())
    return pipeline.decide(
        args.source, items, stages, task_of if args.with_tasks else None
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m pi_embodied_services.admit",
        description="Data admission: decide which episodes may become training data.",
    )
    ap.add_argument("source", choices=pipeline.SOURCES)
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--include-failures", action="store_true")
    ap.add_argument("--include-privileged", action="store_true")
    ap.add_argument("--include-operator", action="store_true")
    ap.add_argument("--include-planner", action="append", default=[])
    ap.add_argument("--robot")
    ap.add_argument("--space")
    ap.add_argument("--joints", help="the transitions.npz array of joint positions")
    ap.add_argument(
        "--joint-columns", help="its columns that are joints, e.g. 0-5,7-12"
    )
    ap.add_argument("--joint-unit", default="rad", choices=("rad", "deg"))
    ap.add_argument("--max-joint-jump-deg", type=float, default=30.0)
    ap.add_argument("--max-reversal-frac", type=float)
    ap.add_argument("--limits", type=Path, help="a limits file (components/limits.py)")
    ap.add_argument(
        "--against", type=Path, help="the task instances an evaluation holds"
    )
    ap.add_argument(
        "--with-tasks",
        action="store_true",
        help="list each kept episode's task instance",
    )
    ap.add_argument("--score")
    ap.add_argument("--min-score", type=float)
    ap.add_argument("--top-share", type=float)
    ap.add_argument("--keep-duplicates", action="store_true")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    try:
        _check_options(args, vars(ap.parse_args([args.source, "-"])))
        if args.source == "trajectories" and not args.robot:
            raise ValueError("trajectories needs --robot")
        body = build(args)
    except (ValueError, OSError) as e:
        print(f"admit: {e}", file=sys.stderr)
        return 1
    text = json.dumps(body, indent=2, ensure_ascii=False) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    t = body["totals"]
    print(
        f"admit: kept {t['kept']} of {t['episodes']} episodes"
        + "".join(f"; {k} {v}" for k, v in t["excluded"].items()),
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
