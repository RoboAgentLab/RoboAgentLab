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

"""What a LeRobot export takes from an ``annotations`` record (flywheel/export.py): the task language of each frame."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

#: What a frame's task becomes: the subtask it is in, or one of the episode's rewritten instructions.
USES = ("subtask", "rewrite")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Labels:
    """The annotated episodes of one record file, looked up by episode id."""

    def __init__(self, path: Path | str, use: str = "subtask") -> None:
        if use not in USES:
            raise ValueError(f"an annotation is used as {' or '.join(USES)}, not {use}")
        self.path, self.use = Path(path), use
        text = self.path.read_bytes()
        record = json.loads(text)
        body = record.get("body") if isinstance(record, dict) else None
        if (
            not isinstance(body, dict)
            or record.get("kind") != "annotations"
            or not isinstance(body.get("episodes"), list)
        ):
            raise ValueError(f"{path} is no annotations record")
        self.record = {
            "id": record.get("id"),
            "sha256": hashlib.sha256(text).hexdigest(),
            "use": use,
        }
        self.episodes = {
            e["id"]: e for e in body["episodes"] if e.get("unit") == "step"
        }

    def tasks(
        self, episode: Path, metadata: dict[str, Any], count: int, index: int
    ) -> list[str]:
        """The task of each of the first ``count`` steps of ``episode``, the ``index``-th of the dataset. The record must
        hold this episode as it is now, and its segments every step of it."""
        name = metadata["episode_id"]
        found = self.episodes.get(name)
        if found is None:
            raise ValueError(f"{self.path} holds no annotation of {name}")
        if found["source"]["sha256"] != digest(episode / "transitions.npz"):
            raise ValueError(
                f"{self.path}: {name} was annotated from other transitions"
            )
        whole = metadata["task_language"]
        if self.use == "rewrite":
            wordings = found.get("instructions") or []
            if not wordings:
                raise ValueError(f"{self.path}: {name} has no rewritten instruction")
            return [wordings[index % len(wordings)]] * count
        out: list[str] = []
        for s in found["segments"]:
            if s["start"] != len(out) or s["end"] < s["start"]:
                raise ValueError(
                    f"{self.path}: the segments of {name} leave a gap or overlap at step {len(out)}"
                )
            out += [s.get("label") or whole] * (s["end"] - s["start"] + 1)
        if len(out) != metadata["step_count"]:
            raise ValueError(
                f"{self.path}: the segments of {name} cover {len(out)} of {metadata['step_count']} steps"
            )
        return out[:count]
