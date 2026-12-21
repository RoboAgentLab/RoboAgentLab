"""The obstruction world's geometry: what ``symbolic.tamp`` asks about each action of domain.pddl.

The table top is seen from above. ``state.json`` holds the table and the target as ``[x0, y0, x1, y1]``,
the hand's base and reach, and each block as an axis-aligned rectangle (``x``, ``y`` its lower left
corner, ``w``, ``h`` its size; no corner while it is held). A block is ``on target`` when it covers any
part of the target and ``on side`` otherwise, so a block that juts into the target is on it.

A refiner takes the state, the action's arguments and a ``random.Random``, and answers with the
parameters it chose and the state they lead to, or with why this sample does not work. ``pick`` has
nothing to choose. ``place`` draws where the block's corner goes: anywhere it lies wholly inside the
target, or anywhere on the table clear of the target, and the sample fails when the block would cover
another block or its centre would be out of the hand's reach.
"""

from __future__ import annotations

import math

PREDICATES = ("on", "holding", "handempty")
EPS = 1e-9


def _rect(b: dict) -> tuple[float, float, float, float]:
    return (b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"])


def _overlap(p, q) -> bool:
    return (
        p[0] < q[2] - EPS
        and q[0] < p[2] - EPS
        and p[1] < q[3] - EPS
        and q[1] < p[3] - EPS
    )


def _inside(p, q) -> bool:
    return (
        p[0] >= q[0] - EPS
        and p[1] >= q[1] - EPS
        and p[2] <= q[2] + EPS
        and p[3] <= q[3] + EPS
    )


def _reachable(state: dict, r) -> bool:
    bx, by = state["reach"]["base"]
    return (
        math.hypot((r[0] + r[2]) / 2 - bx, (r[1] + r[3]) / 2 - by)
        <= state["reach"]["radius"] + EPS
    )


def facts(state: dict) -> list[str]:
    out = [] if state["holding"] else ["(handempty)"]
    for name, b in state["blocks"].items():
        if name == state["holding"]:
            out.append(f"(holding {name})")
        else:
            where = "target" if _overlap(_rect(b), state["target"]) else "side"
            out.append(f"(on {name} {where})")
    return out


def check(state: dict) -> list[str]:
    """What is wrong with a state: a block off the table, or two blocks covering each other."""
    out = []
    down = {n: _rect(b) for n, b in state["blocks"].items() if n != state["holding"]}
    for n, r in down.items():
        if not _inside(r, state["table"]):
            out.append(f"{n} is not wholly on the table")
    names = sorted(down)
    for i, n in enumerate(names):
        for m in names[i + 1 :]:
            if _overlap(down[n], down[m]):
                out.append(f"{n} and {m} overlap")
    return out


def pick(state: dict, args: tuple[str, ...], rng) -> dict:
    name = args[0]
    if not _reachable(state, _rect(state["blocks"][name])):
        return {"ok": False, "reason": f"{name} is out of reach", "final": True}
    b = state["blocks"][name]
    state["blocks"][name] = {"w": b["w"], "h": b["h"]}
    state["holding"] = name
    return {"ok": True, "params": {}, "state": state, "deterministic": True}


def place(state: dict, args: tuple[str, ...], rng) -> dict:
    name, region = args
    b = state["blocks"][name]
    box = state["target"] if region == "target" else state["table"]
    room_x, room_y = box[2] - box[0] - b["w"], box[3] - box[1] - b["h"]
    if room_x < -EPS or room_y < -EPS:
        return {
            "ok": False,
            "reason": f"{name} ({b['w']} by {b['h']}) is larger than the {region if region == 'target' else 'table'}",
            "final": True,
        }
    x = round(box[0] + rng.random() * max(room_x, 0.0), 4)
    y = round(box[1] + rng.random() * max(room_y, 0.0), 4)
    r = (x, y, x + b["w"], y + b["h"])
    if region != "target" and _overlap(r, state["target"]):
        return {"ok": False, "reason": f"{name} would cover part of the target"}
    for other, o in sorted(state["blocks"].items()):
        if other not in (name, state["holding"]) and _overlap(r, _rect(o)):
            return {"ok": False, "reason": f"{name} would overlap {other}"}
    if not _reachable(state, r):
        return {"ok": False, "reason": f"{name} would be out of reach"}
    state["blocks"][name] = {"x": x, "y": y, "w": b["w"], "h": b["h"]}
    state["holding"] = None
    return {"ok": True, "params": {"x": x, "y": y}, "state": state}


REFINERS = {"pick": pick, "place": place}
