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

"""The rules' annotation of raw episodes, printed as JSON.

    python -m pi_embodied_services.annotate --robot R [--space S] <episode dir | dir of episode_*>...
        [--include-failures] [--min-length N] [--pause N] [--frames DIR [--max-frames 12]]

Each episode is validated against the robot's spec first. ``--frames`` also writes the pictures of the keyframes and of
evenly spaced steps to DIR (which must not lie inside an episode), for a model to be asked with, and adds a few lines of the
measured state. Exit 1 on a refusal: a path that is no episode, an episode that does not hold the spec, a bad option.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

from pi_embodied_services.admit.__main__ import _trajectory_dirs
from pi_embodied_services.admit.rules import environment_success
from pi_embodied_services.annotate import segments as rules
from pi_embodied_services.annotate.labels import digest
from pi_embodied_services.flywheel.episode import validate_episode
from pi_embodied_services.flywheel.specs import ROBOTS, spec

#: Steps whose measured state is written out for a model.
TRACE_STEPS = 40
#: An episode's id names its pictures' folder, so it is held to the recorder's own form.
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def _trace(
    states: np.ndarray, spec_: dict[str, Any], steps: list[int]
) -> list[dict[str, Any]]:
    names = spec_["state_names"]
    shown = [
        *rules.position_columns(spec_),
        *(j for _, _, f in rules.grippers(spec_) for j in f),
    ]
    return [
        {
            "at": s,
            "text": ", ".join(
                f"{names[j]} {float(states[s + 1][j]):.3f}" for j in shown
            ),
        }
        for s in steps
    ]


def _write_frames(
    data: dict[str, np.ndarray],
    spec_: dict[str, Any],
    steps: list[int],
    folder: Path,
) -> list[dict[str, Any]]:
    try:
        from PIL import Image
    except ImportError as exc:
        raise ValueError("--frames needs pillow") from exc
    folder.mkdir(parents=True)
    out = []
    for step in steps:
        for key, camera in spec_["cameras"].items():
            file = folder / f"{step:06d}-{camera}.png"
            # The view once the step's action was taken: a segment's last frame shows what it did.
            Image.fromarray(data[key][step + 1]).save(file)
            out.append({"at": step, "camera": camera, "file": str(file)})
    return out


def annotate(args: argparse.Namespace) -> dict[str, Any]:
    spec_ = spec(args.robot, args.space)
    if not {"states", "actions"} <= set(spec_["arrays"]):
        raise ValueError(f"{args.robot} records no states and actions")
    min_length = args.min_length or max(1, spec_["fps"] // 2)
    pause = args.pause or max(2, spec_["fps"] // 4)
    paths = _trajectory_dirs(args.paths)
    episodes, skipped, seen = [], [], set()
    for path in paths:
        root = path.resolve()
        if root in seen:
            continue
        seen.add(root)
        metadata = validate_episode(root, spec=spec_)
        name = metadata["episode_id"]
        if not isinstance(name, str) or not _ID.fullmatch(name):
            raise ValueError(f"{path}: {name!r} is no episode id")
        if any(name == e["id"] for e in episodes):
            raise ValueError(f"{path}: a second episode {name}")
        failed = environment_success(metadata)
        if failed is not None and not args.include_failures:
            skipped.append({"id": name, "why": "not successful"})
            continue
        if metadata["step_count"] == 0:
            skipped.append({"id": name, "why": "no step"})
            continue
        with np.load(root / "transitions.npz", allow_pickle=False) as npz:
            wanted = {"states", "actions", "primitive_id"}
            if args.frames:
                wanted |= set(spec_["cameras"])
            data = {key: npz[key] for key in wanted}
        cuts = rules.segments(
            data,
            metadata["primitive_names"],
            spec_,
            min_length=min_length,
            pause=pause,
        )
        keys = rules.keyframes(cuts)
        count = metadata["step_count"]
        episode = {
            "id": name,
            "source": {
                "file": "transitions.npz",
                "sha256": digest(root / "transitions.npz"),
            },
            "unit": "step",
            "first": 0,
            "last": count - 1,
            "instruction": metadata.get("task_language"),
            "success": failed is None,
            "segments": cuts,
            "keyframes": keys,
        }
        if args.frames:
            folder = args.frames.resolve() / name
            if folder.is_relative_to(root):
                raise ValueError("--frames must not lie inside an episode")
            steps = rules.picture_steps(
                [k["at"] for k in keys],
                count,
                max(1, args.max_frames // len(spec_["cameras"])),
            )
            episode["frames"] = _write_frames(data, spec_, steps, folder)
            episode["trace"] = _trace(
                data["states"], spec_, rules.spaced(count, TRACE_STEPS)
            )
        episodes.append(episode)
    return {
        "params": {
            "robot": args.robot,
            "space": args.space,
            "min_length": min_length,
            "pause": pause,
            "include_failures": args.include_failures,
        },
        "episodes": episodes,
        "skipped": skipped,
    }


def _positive(text: str) -> int:
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("at least 1")
    return n


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m pi_embodied_services.annotate")
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--robot", choices=ROBOTS, required=True)
    parser.add_argument("--space")
    parser.add_argument("--include-failures", action="store_true")
    parser.add_argument(
        "--min-length", type=_positive, help="steps; default half a second"
    )
    parser.add_argument(
        "--pause", type=_positive, help="steps; default a quarter of a second"
    )
    parser.add_argument("--frames", type=Path)
    parser.add_argument("--max-frames", type=_positive, default=12)
    args = parser.parse_args(argv)
    try:
        out = annotate(args)
    except (OSError, ValueError, KeyError) as exc:
        print(f"annotate: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
