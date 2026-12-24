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
"""LIBERO's own demonstrations as a demos file (``loop/demos``, ``--demos-file``).

LIBERO publishes 50 teleoperated demonstrations per task, one HDF5 file per task. This writes some of them as worked
examples for a planner of the ``libero`` robot::

    python -m pi_embodied_services.robots.libero.demo_file --suite libero_spatial --demos 0 --frames 6 \\
        --out demos.json <task>_demo.hdf5 ...

An example's text is the demonstration's path in the calls that robot offers: the corners of the hand's path as
``move_to`` (``move_pose`` where the hand tilts), the gripper's as ``set_gripper`` and ``release``. A person drove the
arm in small steps and made no such calls, and the text says so. Its pictures are the demonstration's two cameras,
upright, after some of the calls (evenly spaced, the first and the last among them). Its task fields are the robot's own
``suite`` and ``task``, so ``--demos <k>`` retrieves it like any other.

Runs in the Python LIBERO is installed in, which numbers the suite's tasks and has h5py. A file whose task the suite
does not have, a demonstration that was not solved and an ``--out`` that exists are refused.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pi_embodied_services.utils.grasp import pitch_of, yaw_of

#: How far, in metres, the written path may leave the hand's own between two corners.
CORNER = 0.015
#: A turn or a tilt smaller than this (radians, about 17 degrees) is the hand's drift and is not written.
TURN = 0.3
#: The farthest xy leg written: ``move_to`` refuses one beyond 0.30 m.
LEG = 0.28
#: Steps the gripper takes to close on an object: what ``set_gripper`` is given.
CLOSE = 10
#: A gripper command held for fewer steps than this is a slip of the hand.
SLIP = 3
#: The demonstration's cameras, in the order the robot shows its own.
VIEWS = (("agentview", "obs/agentview_rgb"), ("wrist", "obs/eye_in_hand_rgb"))
#: The most pictures an example holds, as src/infra/demo-frames.ts bounds a prompt's.
MAX_FRAMES = 40


def _corners(path: np.ndarray, tol: float) -> list[int]:
    """The indices of ``path`` a line through them leaves by at most ``tol``, its ends among them."""
    keep, spans = {0, len(path) - 1}, [(0, len(path) - 1)]
    while spans:
        a, b = spans.pop()
        if b - a < 2:
            continue
        leg, rel = path[b] - path[a], path[a + 1 : b] - path[a]
        t = np.clip(rel @ leg / max(float(leg @ leg), 1e-12), 0.0, 1.0)
        off = np.linalg.norm(rel - t[:, None] * leg, axis=1)
        far = int(np.argmax(off))
        if off[far] > tol:
            mid = a + 1 + far
            keep.add(mid)
            spans += [(a, mid), (mid, b)]
    return sorted(keep)


def _grips(closed: np.ndarray) -> list[tuple[int, int, bool]]:
    """The stretches ``(first, last, closed)`` of one gripper command, slips joined to what came before."""
    runs: list[list] = []
    for i, c in enumerate(closed.tolist()):
        if runs and runs[-1][2] == c:
            runs[-1][1] = i
        else:
            runs.append([i, i, c])
    out: list[list] = []
    for run in runs:
        if out and (run[2] == out[-1][2] or run[1] - run[0] + 1 < SLIP):
            out[-1][1] = run[1]
        else:
            out.append(run)
    return [tuple(r) for r in out]


def _near(a: float, b: float) -> float:
    return abs((a - b + np.pi) % (2 * np.pi) - np.pi)


def calls_of(
    position: np.ndarray, rotation: np.ndarray, gripper: np.ndarray
) -> list[tuple[str, dict, int]]:
    """A demonstration as calls ``(tool, arguments, step)``: ``step`` is the control step it is done at.

    ``position`` [T, 3] (m, world) and ``rotation`` [T, 3, 3] are the hand's after each step, ``gripper`` [T] the
    command of each step (above 0 closes)."""
    yaws, pitches = [yaw_of(R) for R in rotation], [pitch_of(R) for R in rotation]
    yaw, pitch, at = yaws[0], pitches[0], position[0]
    calls: list[tuple[str, dict, int]] = []
    was = False
    runs = _grips(np.asarray(gripper) > 0)
    for k, (first, last, closed) in enumerate(runs):
        if closed != was:
            done = min(first + CLOSE - 1, last)
            calls.append(
                ("set_gripper", {"gripper": 1, "steps": CLOSE}, done)
                if closed
                else ("release", {}, done)
            )
            was = closed
        # The hand still moves while the fingers close: they close where it is when they have, so the way there
        # belongs to the calls before set_gripper, and the way on starts there.
        begin = done if was else first
        end = last
        if not closed and k + 1 < len(runs):
            end = min(runs[k + 1][0] + CLOSE - 1, runs[k + 1][1])
        for i in _corners(position[begin : end + 1], CORNER)[1:]:
            i += begin
            turns, tilts = (
                _near(yaws[i], yaw) > TURN,
                _near(pitches[i], pitch) > TURN,
            )
            if np.linalg.norm(position[i] - at) < 0.005 and not (turns or tilts):
                continue
            legs = max(1, int(np.ceil(np.linalg.norm((position[i] - at)[:2]) / LEG)))
            for n in range(1, legs + 1):
                to = at + (position[i] - at) * n / legs
                args: dict[str, Any] = {
                    "xyz": [round(float(v), 3) for v in to],
                    "gripper": 1 if closed else -1,
                }
                name = "move_to"
                if n == legs and turns:
                    yaw = args["target_yaw"] = round(float(yaws[i]), 2)
                if n == legs and tilts:
                    name = "move_pose"
                    pitch = args["target_pitch"] = round(float(pitches[i]), 2)
                calls.append((name, args, i))
            at = position[i]
    return calls


def _spaced(items: Sequence, n: int) -> list:
    """``n`` of ``items``, evenly spaced, the first and the last among them (the last alone for one)."""
    if n >= len(items):
        return list(items)
    if n <= 1:
        return list(items[-1:]) if n else []
    return [items[round(i * (len(items) - 1) / (n - 1))] for i in range(n)]


def _png(rgb: np.ndarray) -> bytes:
    from PIL import Image

    # The files hold MuJoCo's own rows, the bottom one first.
    out = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8)[::-1])).save(
        out, "PNG"
    )
    return out.getvalue()


def example(
    demo: Mapping[str, Any],
    language: str,
    suite: str,
    task: int,
    name: str,
    frames: int,
) -> tuple[dict, list[tuple[str, bytes]]]:
    """One demonstration as an example of a demos file, without its pictures, and those as ``(caption, PNG)``.

    ``demo`` is a demonstration's group of the file, or anything that gives its arrays by the same names."""
    from scipy.spatial.transform import Rotation

    ident = f"{suite}-{task}-{name}"
    if not np.asarray(demo["dones"]).any():
        raise ValueError(f"{ident} was not solved: it is no example of how to do it")
    position = np.asarray(demo["obs/ee_pos"], dtype=np.float64)
    calls = calls_of(
        position,
        Rotation.from_rotvec(np.asarray(demo["obs/ee_ori"])).as_matrix(),
        np.asarray(demo["actions"])[:, 6],
    )
    text = [
        f'"{language}", done by a person who drove this arm by hand in {len(position)} small steps. Their path in this '
        "robot's calls (they made none; positions in metres in the world frame, angles in radians):",
        *(
            f"{n}. {tool} {json.dumps(args, separators=(',', ':'))}"
            for n, (tool, args, _) in enumerate(calls, 1)
        ),
    ]
    pictures = [
        (f"after call {n} ({tool}), {view}", _png(demo[key][step]))
        for n, (tool, _, step) in _spaced(list(enumerate(calls, 1)), frames)
        for view, key in VIEWS
    ]
    fields = {"suite": suite, "task": str(task)}
    return {"id": ident, "task": fields, "text": "\n".join(text)}, pictures


def task_number(suite: str, file: Path) -> int:
    """The number LIBERO's ``suite`` gives the task of ``file`` (``<task>_demo.hdf5``)."""
    from libero.libero import benchmark

    suites = benchmark.get_benchmark_dict()
    if suite not in suites:
        raise ValueError(f"LIBERO has no suite {suite}; it has {', '.join(suites)}")
    names = [t.name for t in suites[suite]().tasks]
    wanted = re.sub(r"_demo$", "", file.stem)
    if wanted not in names:
        raise ValueError(f"{suite} has no task {wanted}")
    return names.index(wanted)


def write(
    files: Sequence[Path], suite: str, demos: Sequence[int], frames: int, out: Path
) -> dict:
    """Write the demos file ``out`` (and ``<out without .json>-frames/`` when ``frames``) and return it."""
    import h5py

    folder = out.with_name(f"{out.name.removesuffix('.json')}-frames")
    for path in (out, *([folder] if frames else [])):
        if path.exists():
            raise ValueError(
                f"{path} exists; a demos file is never rewritten, since runs name it by its digest"
            )
    if frames * len(VIEWS) > MAX_FRAMES:
        raise ValueError(
            f"--frames {frames} is {frames * len(VIEWS)} pictures an example; a prompt shows at most {MAX_FRAMES}"
        )
    examples, images, sources = [], {}, []
    for file in files:
        task = task_number(suite, file)
        digest = hashlib.sha256()
        with open(file, "rb") as f:
            while block := f.read(1 << 20):
                digest.update(block)
        sources.append(f"{file.name} (sha256 {digest.hexdigest()})")
        with h5py.File(file, "r") as h5:
            data = h5["data"]
            info = json.loads(data.attrs["problem_info"])
            language = str(info["language_instruction"]).strip().strip('"')
            for n in demos:
                name = f"demo_{n}"
                if name not in data:
                    raise ValueError(f"{file} has no {name}; it holds {len(data)}")
                entry, pictures = example(
                    data[name], language, suite, task, name, frames
                )
                if pictures:
                    entry["frames"] = []
                for i, (caption, png) in enumerate(pictures, 1):
                    path = f"{folder.name}/{entry['id']}-{i:02d}.png"
                    images[path] = png
                    entry["frames"].append(
                        {
                            "file": path,
                            "sha256": hashlib.sha256(png).hexdigest(),
                            "caption": caption,
                        }
                    )
                examples.append(entry)
    made = {
        "source": "LIBERO's teleoperated demonstrations: " + "; ".join(sources),
        "examples": examples,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    if images:
        folder.mkdir()
        for path, png in images.items():
            (out.parent / path).write_bytes(png)
    # Last: a file that is there names only pictures that are.
    out.write_text(json.dumps(made, indent=2) + "\n")
    return made


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="demo_file", description="LIBERO demonstrations as a demos file."
    )
    ap.add_argument(
        "files", nargs="+", type=Path, help="LIBERO's <task>_demo.hdf5 files"
    )
    ap.add_argument("--suite", required=True, help="their suite, e.g. libero_spatial")
    ap.add_argument(
        "--demos",
        default="0",
        help="which demonstrations of each file, by number (0,3,7)",
    )
    ap.add_argument(
        "--frames",
        type=int,
        default=0,
        help="moments of each shown as pictures, two views each",
    )
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    if not re.fullmatch(r"\d+(,\d+)*", args.demos):
        ap.error("--demos is numbers separated by commas")
    if args.frames < 0:
        ap.error("--frames is 0 or more")
    numbers = list(dict.fromkeys(int(n) for n in args.demos.split(",")))
    try:
        made = write(args.files, args.suite, numbers, args.frames, args.out)
    except (ValueError, OSError) as e:
        print(f"demo_file: {e}", file=sys.stderr)
        return 1
    pictures = sum(len(e.get("frames", [])) for e in made["examples"])
    print(f"{args.out}: {len(made['examples'])} examples, {pictures} pictures")
    return 0


if __name__ == "__main__":
    sys.exit(main())
