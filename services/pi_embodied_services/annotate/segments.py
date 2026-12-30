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

"""Where the subtasks of a raw episode end, by rules on what was recorded.

Three kinds of event end a segment, and an episode is cut at all of them:

- ``gripper_closed`` / ``gripper_opened``: the command to a gripper changed side (its midpoint over the episode) and
  held for DEBOUNCE steps. The segment ends once the fingers have settled, so a grasp holds its own closing. Which side is
  closed is measured, not assumed: robots differ in the command's sign, so the side on which the fingers were nearer
  is the closed one. Where the state has no finger column the event is ``gripper_changed``;
- ``call``: another recorded primitive began or ended (``primitive_id``);
- ``pause``: the tool stood still for ``pause`` steps (its speed under PAUSE_SPEED of the episode's 95th percentile).

Two ends closer than ``min_length`` steps are one: a gripper's event stays before a call's, a call's before a pause's.
Every step is in exactly one segment. Steps are the actions, counted from 0; ``end`` is the segment's last one.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

#: A command's change of side counts once it has held this many steps.
DEBOUNCE = 3
#: Slower than this share of the episode's 95th percentile speed is standing still.
PAUSE_SPEED = 0.05
#: Fingers that move less than this share of their range in a step have settled.
SETTLED = 0.02
#: Which event stays when two are closer than the shortest segment.
RANK = {
    "gripper_closed": 0,
    "gripper_opened": 0,
    "gripper_changed": 0,
    "call": 1,
    "pause": 2,
}

_POSITION = re.compile(r"(?:^|_)[xyz]$")


def grippers(spec: dict[str, Any]) -> list[tuple[str, int, list[int]]]:
    """Each gripper of a spec: its arm's prefix, its action column and its finger columns in the state."""
    out = []
    for i, name in enumerate(spec["action_names"]):
        if name == "gripper" or name.endswith("_gripper"):
            arm = name[: -len("gripper")]
            fingers = [
                j
                for j, s in enumerate(spec["state_names"])
                if s.startswith(f"{arm}gripper")
            ]
            out.append((arm, i, fingers))
    return out


def position_columns(spec: dict[str, Any]) -> list[int]:
    """The state's tool positions; every column but the fingers' for a state of joints."""
    names = spec["state_names"]
    tool = [
        j
        for j, s in enumerate(names)
        if _POSITION.search(s) and not s.startswith("base_")
    ]
    return tool or [j for j, s in enumerate(names) if "gripper" not in s]


def _held(side: np.ndarray) -> np.ndarray:
    """``side`` with every run shorter than DEBOUNCE given to the run before it."""
    out = side.copy()
    starts = [0, *(np.flatnonzero(side[1:] != side[:-1]) + 1), len(side)]
    for a, b in zip(starts[1:-1], starts[2:]):
        if b - a < DEBOUNCE:
            out[a:b] = out[a - 1]
    return out


def gripper_events(
    states: np.ndarray, actions: np.ndarray, spec: dict[str, Any], settle: int
) -> list[tuple[int, str]]:
    """The last step of each segment a gripper ends, with which way the gripper went."""
    out = []
    for _, column, fingers in grippers(spec):
        command = actions[:, column]
        low, high = float(command.min()), float(command.max())
        if high - low < 1e-6:
            continue
        side = _held(command > (low + high) / 2)
        # Fingers are recorded as mirrored joints or as one width: the sum of their sizes opens with both.
        width = np.abs(states[:, fingers]).sum(axis=1) if fingers else None
        span = float(np.ptp(width)) if width is not None else 0.0
        closed_side = None
        if width is not None and span > 1e-6 and side.any() and not side.all():
            after = width[1:]  # the fingers once each action was taken
            closed_side = float(np.median(after[side])) < float(np.median(after[~side]))
        flips = [int(i) for i in np.flatnonzero(side[1:] != side[:-1]) + 1]
        for i, following in zip(flips, [*flips[1:], len(actions)]):
            end = i
            if closed_side is None:
                kind = "gripper_changed"
            else:
                kind = (
                    "gripper_closed"
                    if bool(side[i]) == closed_side
                    else "gripper_opened"
                )
                step = np.abs(np.diff(width)) / span
                last = min(following - 1, end + settle)
                moving = [t for t in range(end, last + 1) if step[t] >= SETTLED]
                end = moving[-1] if moving else end
            out.append((end, kind))
    return out


def call_events(primitive_id: np.ndarray) -> list[tuple[int, str]]:
    return [
        (int(i), "call") for i in np.flatnonzero(primitive_id[1:] != primitive_id[:-1])
    ]


def pause_events(
    states: np.ndarray, spec: dict[str, Any], pause: int
) -> list[tuple[int, str]]:
    """The middle of every stretch the tool stood still in, but one the episode begins or ends with."""
    speed = np.linalg.norm(np.diff(states[:, position_columns(spec)], axis=0), axis=1)
    if not len(speed):
        return []
    slow = speed <= PAUSE_SPEED * float(np.percentile(speed, 95))
    if slow.all():
        return []
    edges = [0, *(np.flatnonzero(slow[1:] != slow[:-1]) + 1), len(slow)]
    return [
        (int((a + b - 1) // 2), "pause")
        for a, b in zip(edges[:-1], edges[1:])
        if slow[a] and b - a >= pause and a > 0 and b < len(slow)
    ]


def merge(
    events: list[tuple[int, str]], count: int, min_length: int
) -> list[tuple[int, str]]:
    """The events in order, no segment shorter than ``min_length`` between them or at either end."""
    kept: list[tuple[int, str]] = []
    for at, kind in sorted(events, key=lambda e: (RANK[e[1]], e[0])):
        if at + 1 < min_length or count - 1 - at < min_length:
            continue
        if all(abs(at - other) >= min_length for other, _ in kept):
            kept.append((at, kind))
    return sorted(kept)


def segments(
    data: dict[str, np.ndarray],
    names: list[str],
    spec: dict[str, Any],
    *,
    min_length: int,
    pause: int,
) -> list[dict[str, Any]]:
    """The segments of one episode: ``start`` and ``end`` (steps, both inside), what ended it, and the primitive that
    was running when it was one alone."""
    states, actions = data["states"], data["actions"]
    count = len(actions)
    if count == 0:
        return []
    ids = data["primitive_id"]
    events = [
        *gripper_events(states, actions, spec, settle=max(1, spec["fps"])),
        *call_events(ids),
        *pause_events(states, spec, pause),
    ]
    cuts = [*merge(events, count, min_length), (count - 1, "end")]
    out = []
    start = 0
    for end, kind in cuts:
        ran = {int(i) for i in ids[start : end + 1]}
        only = ran.pop() if len(ran) == 1 else -1
        out.append(
            {
                "start": start,
                "end": end,
                "ended_by": kind,
                "label": names[only] if 0 <= only < len(names) else None,
            }
        )
        start = end + 1
    return out


def keyframes(cuts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The first step and the last of every segment, with why it is one."""
    if not cuts:
        return []
    frames = [] if cuts[0]["end"] == 0 else [{"at": 0, "why": "start"}]
    return [*frames, *({"at": s["end"], "why": s["ended_by"]} for s in cuts)]


def spaced(count: int, n: int) -> list[int]:
    """``n`` steps of ``count``, evenly spaced, the first and the last among them."""
    if n >= count:
        return list(range(count))
    if n <= 1:
        return [count - 1]
    return sorted({round(i * (count - 1) / (n - 1)) for i in range(n)})


def picture_steps(keys: list[int], count: int, n: int) -> list[int]:
    """At most ``n`` steps to show: the keyframes (spaced among themselves when they are more), then evenly spaced ones."""
    if len(keys) >= n:
        return sorted({keys[i] for i in spaced(len(keys), n)})
    out = set(keys)
    rest = [s for s in range(count) if s not in out]
    room = min(n - len(out), len(rest))
    # Points between the ends: the ends are keyframes.
    for i in range(room):
        out.add(rest[(2 * i + 1) * len(rest) // (2 * room)])
    return sorted(out)
