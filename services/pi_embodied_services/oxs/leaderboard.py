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
"""Writes the files of a RUA Leaderboard LIBERO submission from the episodes ``record`` left::

    python -m pi_embodied_services.oxs.leaderboard --out <folder> [--agent agent.json] <records dir>

``<records dir>`` is what an evaluation's ``--record-dir`` was given: a folder per cell,
``libero_<suite>_t<task>_s<seed>``. The leaderboard (github.com/Littleor/RUA-Leaderboards, SUBMIT.md) names a rollout
``<suite>-<task>-<init state>``; the env server starts seed ``s`` of a task from init state ``s % 50``, so seeds 0-49 of
the ten tasks of ``libero_spatial``, ``libero_object``, ``libero_goal`` and ``libero_10`` are its 2,000 samples.

Written: ``results.jsonl`` (success, steps, turns, why the rollout ended), ``states/<sample>.npz`` (the simulator's state
at the start and after every control step, with the model's body positions and orientations), ``traces/<sample>.json``
(each call with the steps it ran; with ``<cell>/session.jsonl``, pi's session, also what the model read and wrote) and
``submission.json``. ``agent.json`` holds what a record cannot know and is copied into ``submission.json``:
``agent`` (``name``, ``params``, ``interface``), ``protocol`` (``sampling``, ``trained_on_eval_init_states``) and
``software.libero``, and may give ``protocol.max_steps``, the control steps a rollout of each suite may take (by default
openpi's LIBERO evaluation's: 220, 280, 300 and 520). The simulator's versions come from the records. The dataset card
(``README.md``) and the camera images are left to the submitter.

One rollout counts per sample: a cell run again (``<cell>_2``) and a second episode of a cell are not exported, and two
cells that are the same sample are refused. A rollout longer than its suite's step limit is cut at the limit, and
succeeded only if the task's check held by then. The answer lists what a whole submission still lacks.

Needs numpy only.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

#: The leaderboard's name of each suite, and the control steps an episode of it may take unless the submission says
#: otherwise (openpi's LIBERO evaluation, examples/libero/main.py).
SUITES = {
    "libero_spatial": ("spatial", 220),
    "libero_object": ("object", 280),
    "libero_goal": ("goal", 300),
    "libero_10": ("long", 520),
}
TASKS, STATES = 10, 50
CELL = re.compile(r"^(libero_[a-z0-9]+)_t(\d+)_s(\d+)$")
#: What submission.json must hold besides what the records give.
ASKED = {
    "agent": ("name", "params", "interface"),
    "protocol": ("sampling", "trained_on_eval_init_states"),
    "software": ("libero",),
}


def samples() -> list[str]:
    """Every sample of a whole submission."""
    return [
        f"{short}-{t:02d}-{i:02d}"
        for short, _ in SUITES.values()
        for t in range(TASKS)
        for i in range(STATES)
    ]


def sample_of(cell: str) -> tuple[str, str] | None:
    """A cell folder's sample and suite, or None when it is none of the leaderboard's."""
    m = CELL.match(cell)
    if not m or m[1] not in SUITES or int(m[2]) >= TASKS:
        return None
    return f"{SUITES[m[1]][0]}-{int(m[2]):02d}-{int(m[3]) % STATES:02d}", m[1]


def _text(content: Any) -> tuple[str, int]:
    """A message's text, and how many of its parts are no text (images)."""
    if isinstance(content, str):
        return content, 0
    parts = [p for p in content or [] if isinstance(p, dict)]
    text = "\n".join(p.get("text", "") for p in parts if p.get("type") == "text")
    return text, sum(
        1 for p in parts if p.get("type") not in ("text", "thinking", "toolCall")
    )


def read_session(path: Path) -> list[dict]:
    """The model's turns of a pi session: what was new to it, what it thought and wrote, and the calls it made."""
    turns: list[dict] = []
    fresh: list[dict] = []
    for line in path.read_text().splitlines():
        event = json.loads(line)
        message = event.get("message") if event.get("type") == "message" else None
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if message.get("role") != "assistant":
            text, images = _text(content)
            item = {"type": "text", "text": text, "role": str(message.get("role"))}
            if images:
                item["images_left_out"] = images
            fresh.append(item)
            continue
        parts = (
            [p for p in content if isinstance(p, dict)]
            if isinstance(content, list)
            else []
        )
        turn = {
            "input": fresh,
            "output": _text(content)[0],
            "calls": [
                {"name": p.get("name"), "args": p.get("arguments") or {}}
                for p in parts
                if p.get("type") == "toolCall"
            ],
        }
        thought = "\n".join(
            p.get("thinking", "") for p in parts if p.get("type") == "thinking"
        )
        if thought:
            turn["reasoning"] = thought
        usage = message.get("usage")
        if isinstance(usage, dict) and isinstance(usage.get("output"), int):
            turn["output_tokens"] = usage["output"]
        turns.append(turn)
        fresh = []
    return turns


def _recorded(meta: dict, steps: int) -> list[dict]:
    """The record's calls that began within ``steps``, each with the steps it ran."""
    out = []
    for turn in meta["turns"]:
        if turn["start"] >= steps:
            break
        try:
            args = json.loads(turn["arguments"])
        except ValueError:
            args = {"text": turn["arguments"]}
        out.append(
            {
                "name": turn["name"].split(".", 1)[-1],
                "args": args,
                "steps": [turn["start"], min(turn["end"], steps)],
            }
        )
    return out


def trace(
    sample: str, instruction: str, calls: list[dict], session: list[dict] | None
) -> dict:
    """The sample's trace. Without a session every recorded call is a turn of its own, with no text of the model's."""
    if session is None:
        turns = [{"input": [], "output": "", "calls": [c]} for c in calls]
        return {"sample": sample, "instruction": instruction, "turns": turns}
    left = list(calls)
    turns = []
    for t in session:
        made = []
        for c in t["calls"]:
            # The record's calls in order, by name and arguments; a call that took no step has none.
            for k, r in enumerate(left):
                asked = c["args"] if isinstance(c["args"], dict) else {}
                given = r["args"] if isinstance(r["args"], dict) else {}
                same = all(given[a] == v for a, v in asked.items() if a in given)
                if same and (
                    c["name"] == r["name"]
                    or (r["name"] == "run" and c["name"] == "run_code")
                ):
                    c, left = {**c, "steps": r["steps"]}, left[k + 1 :]
                    break
            made.append(c)
        turns.append(
            {k: v for k, v in {**t, "calls": made}.items() if k != "output_tokens"}
        )
    return {"sample": sample, "instruction": instruction, "turns": turns}


def export(records: Path, out: Path, agent: dict | None = None) -> dict:
    """Write the submission's files for every cell under ``records``; the answer says what was written and left."""
    given = agent or {}
    limits = given.get("protocol", {}).get("max_steps") or {
        short: n for short, n in SUITES.values()
    }
    wanted = [short for short, _ in SUITES.values()]
    if sorted(limits) != sorted(wanted) or not all(
        type(v) is int and v > 0 for v in limits.values()
    ):
        raise ValueError(
            f"protocol.max_steps needs a whole number of steps for each of {', '.join(wanted)}"
        )
    (out / "states").mkdir(parents=True, exist_ok=True)
    (out / "traces").mkdir(exist_ok=True)
    rows: dict[str, dict] = {}
    source: dict[str, str] = {}
    skipped: list[str] = []
    versions: dict[str, set] = {"robosuite": set(), "mujoco": set()}
    for cell in sorted(p for p in records.iterdir() if p.is_dir()):
        named = sample_of(cell.name)
        if named is None and sample_of(re.sub(r"_\d+$", "", cell.name)):
            skipped.append(
                f"{cell.name}: the cell was run again, and only its first run counts"
            )
            continue
        if named is None:
            skipped.append(f"{cell.name}: not a cell of the leaderboard's four suites")
            continue
        sample, suite = named
        if sample in source:
            raise ValueError(
                f"{cell.name} and {source[sample]} are both {sample}: one rollout counts per sample"
            )
        if (
            not (cell / "server.json").exists()
            or not (cell / "episode_000000" / "meta.json").exists()
        ):
            skipped.append(f"{cell.name}: no recorded episode")
            continue
        server = json.loads((cell / "server.json").read_text())
        folder = cell / "episode_000000"
        meta = json.loads((folder / "meta.json").read_text())
        with np.load(folder / "steps.npz") as f:
            state, success = (
                np.asarray(f["state"], dtype=np.float64),
                np.asarray(f["success"], dtype=bool),
            )
        with np.load(folder / "init.npz") as f:
            body_pos, body_quat = f["model.body_pos"], f["model.body_quat"]
        if len(state) != len(success) + 1 or meta["steps"] != len(success):
            raise ValueError(
                f"{folder}: steps and states do not count the same: the record was cut off"
            )
        limit = limits[SUITES[suite][0]]
        steps = min(len(success), limit)
        solved = bool(success[:steps].any())
        if steps and not (np.diff(state[: steps + 1, 0]) > 0).all():
            raise ValueError(
                f"{folder}: the simulator's time does not increase from state to state"
            )
        np.savez_compressed(
            out / "states" / f"{sample}.npz",
            states=state[: steps + 1],
            body_pos=np.asarray(body_pos, dtype=np.float64),
            body_quat=np.asarray(body_quat, dtype=np.float64),
        )
        session = (
            read_session(cell / "session.jsonl")
            if (cell / "session.jsonl").exists()
            else None
        )
        made = trace(sample, server["language"], _recorded(meta, steps), session)
        (out / "traces" / f"{sample}.json").write_text(
            json.dumps(made, ensure_ascii=False)
        )
        row: dict[str, Any] = {
            "sample": sample,
            "success": solved,
            "steps": steps,
            "turns": len(made["turns"]),
            "end_reason": "success"
            if solved
            else "step_limit"
            if len(success) >= limit
            else "ended",
        }
        if session is not None and all("output_tokens" in t for t in session):
            row["output_tokens"] = sum(t["output_tokens"] for t in session)
        rows[sample], source[sample] = row, cell.name
        if len(list(cell.glob("episode_*"))) > 1:
            skipped.append(f"{cell.name}: only its first episode counts")
        for k in versions:
            versions[k].add(meta["versions"][k])
    for k, seen in versions.items():
        if len(seen) > 1:
            raise ValueError(
                f"the records were made with more than one {k}: {', '.join(sorted(seen))}"
            )
    order = [s for s in samples() if s in rows]
    (out / "results.jsonl").write_text(
        "".join(json.dumps(rows[s]) + "\n" for s in order)
    )
    submission = {
        "benchmark": "libero",
        **{
            k: v
            for k, v in given.items()
            if k not in ("benchmark", "protocol", "software")
        },
        "protocol": {
            **given.get("protocol", {}),
            "max_steps": limits,
        },
        "software": {
            **given.get("software", {}),
            **{k: next(iter(v)) for k, v in versions.items() if v},
        },
    }
    (out / "submission.json").write_text(
        json.dumps(submission, indent=1, ensure_ascii=False) + "\n"
    )
    lacking = [
        f"{part}.{k}"
        for part, keys in ASKED.items()
        for k in keys
        if submission.get(part, {}).get(k) in (None, "", {})
    ]
    return {
        "samples": len(order),
        "successes": sum(rows[s]["success"] for s in order),
        "missing": len(samples()) - len(order),
        "submission_lacks": lacking,
        "without_session": sum(
            1 for s in order if not (records / source[s] / "session.jsonl").exists()
        ),
        "skipped": skipped,
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "records", type=Path, help="the folder an evaluation's --record-dir was given"
    )
    p.add_argument(
        "--out", type=Path, required=True, help="the submission folder to write"
    )
    p.add_argument(
        "--agent", type=Path, help="JSON with agent, protocol and software.libero"
    )
    args = p.parse_args()
    agent = json.loads(args.agent.read_text()) if args.agent else None
    print(json.dumps(export(args.records, args.out, agent), indent=1))


if __name__ == "__main__":
    main()
