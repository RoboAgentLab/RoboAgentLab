"""When a gripper has something in it (``infra/real2sim``), read from its own record: the force on its pads and its opening.

Loaded pads are a hold. But a thing kept with a light touch lets the force sink to nothing while the jaw stays shut on it,
so where a loaded stretch ends with something thick between the pads the hold goes on for as long as the opening stays
what it was. A jaw that is shut has nothing thick in it, and one that stands wide open has no room left to let go by
opening: there the pads alone decide. A force can also stay when the thing is gone, one read from pictures of the pads and one from a
sensor whose zero wanders: a jaw that opens has let go, unless the force it was held with goes on, for a thing that is turned
between the pads pushes them apart. A recording that says its holds itself is taken at its word.
"""

from __future__ import annotations

import numpy as np

from pi_embodied_services.scenes.real2sim.capture import Gripper, Hold, Recording

#: Newtons at which pads count as loaded, and below which they no longer do.
ON, OFF = 0.2, 0.1
#: A gap in the load, or a load, shorter than this (s) is noise of the sensor.
BLINK = 0.08
#: The same for a force read from pictures of the pads, which flickers.
FLICKER = 0.3
#: Under this opening (m) nothing thick is between the pads.
THIN = 0.005
#: Over this share of the widest opening there is no room to let go by opening.
WIDE = 0.9
#: How much wider the jaw may stand, and how much tighter, while it still has what it had (m).
WIDER, TIGHTER = 0.005, 0.010
#: A jaw this much wider than it was under load has let go (m).
LET_GO = 0.0075
#: A jaw this much wider than it stood shut has let go, and holds the next thing once it has closed again by this much (m). Up to so
#: much wider it still stands shut, and a thing that gives lets it come open slowly (m/s).
OPENED, AGAIN, STANDS, GIVES = 0.012, 0.007, 0.003, 0.005
#: A force from a sensor that is still this share of what it was says that the thing is there all the same, but for a jaw that stands
#: this much wider (m). It is taken over so long (s).
GOES_ON, WIDE_OPEN, FELT = 0.5, 0.029, 0.3
#: A jaw that closes no faster than this (m/s) has come to a stop on something.
STOPPED = 0.025
#: Two holds this close in time (s) with the jaw hardly moved between them are one.
PAUSE = 0.7
#: The shortest hold that counts, and the shortest without any load (s).
SHORTEST, SHORTEST_UNLOADED = 0.25, 0.3
STEP = 0.02


def runs(on: np.ndarray) -> list[tuple[int, int]]:
    """The stretches in which ``on`` is true, as [start, end)."""
    edges = np.flatnonzero(np.diff(np.r_[0, np.asarray(on).astype(int), 0]))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def loaded(force: np.ndarray, dt: float, blink: float = BLINK) -> np.ndarray:
    """Where the pads are loaded, with short gaps closed and short loads dropped."""
    # Between OFF and ON it stays as it was: the last reading outside of that band decides.
    known = np.where(force > ON, 1, np.where(force <= OFF, 0, -1))
    known[0] = max(known[0], 0)
    last = np.maximum.accumulate(np.where(known >= 0, np.arange(len(known)), 0))
    out = known[last] == 1
    n = round(blink / dt)
    for (_, a), (b, _) in zip(runs(out), runs(out)[1:]):
        if b - a < n:
            out[a:b] = True
    for a, b in runs(out):
        if b - a < n:
            out[a:b] = False
    return out


def held(force: np.ndarray, width: np.ndarray, dt: float, seen: bool = False) -> np.ndarray:  # fmt: skip
    """Where the gripper has something in it. ``width`` is its opening (m) at the same moments, ``dt`` apart (s). ``seen`` is for a
    force read from pictures of the pads."""
    load = loaded(force, dt, FLICKER if seen else BLINK)
    out = load.copy()
    n, lately = len(out), max(round(0.2 / dt), 1)
    widest = WIDE * float(width.max())
    for a, b in runs(load):
        kept = float(np.median(width[max(a, b - lately) : b]))
        if THIN < kept < widest:
            on = (width[b:] <= kept + WIDER) & (width[b:] >= kept - TIGHTER) & ~load[b:]
            out[b : b + (len(on) if on.all() else int(np.argmin(on)))] = True
    _drop_what_was_let_go(out, load, width, dt)
    _drop_what_only_looks_held(out, width, dt, None if seen else force)
    for a, b in runs(out):
        if (b - a) * dt < SHORTEST_UNLOADED and not load[a:b].any():
            out[a:b] = False
    # The pads blink while the jaw stays shut on a thing: that is one hold.
    just = max(round(0.1 / dt), 1)
    for (a, b), (c, d) in zip(runs(out), runs(out)[1:]):
        before = np.median(width[max(a, b - just) : b])
        after = np.median(width[c : min(d, c + just)])
        if (c - b) * dt < PAUSE and width[b:c].max() < before + LET_GO / 2 and abs(after - before) < LET_GO:  # fmt: skip
            out[b:c] = True
    for a, b in runs(out):
        if (b - a) * dt < SHORTEST and 0 < a and b < n:
            out[a:b] = False
    return out


def _drop_what_was_let_go(out: np.ndarray, load: np.ndarray, width: np.ndarray, dt: float) -> None:  # fmt: skip
    """What the jaw has opened on is gone, until the pads are loaded again or the jaw has closed again by as much."""
    follow = min(dt / 0.1, 1.0)
    kept = widest = None
    gone = False
    for k in range(len(out)):
        if load[k]:
            gone = False
            fresh = kept is None or k == 0 or not load[k - 1]
            kept = width[k] if fresh else kept + follow * (width[k] - kept)
        elif kept is not None:
            if not gone and width[k] > kept + LET_GO:
                gone, widest = True, width[k]
            if gone:
                widest = max(widest, width[k])
                if width[k] < widest - LET_GO:
                    gone, kept = False, None
                else:
                    out[k] = False


def _drop_what_only_looks_held(out: np.ndarray, width: np.ndarray, dt: float, force: np.ndarray | None = None) -> None:  # fmt: skip
    """A jaw that opens from where it stood shut has let go, however its pads look, and unless their ``force`` goes on; what it holds
    next it holds from when it has closed again and come to a stop."""
    just, follow = max(round(0.05 / dt), 1), min(dt / FELT, 1.0)
    kept = widest = usual = None
    since, gone = 0, False
    for k in range(len(out)):
        if not out[k]:
            kept = usual = None
            gone = False
        elif gone:
            widest = max(widest, width[k])
            closing = (width[max(k - just, 0)] - width[k]) / (just * dt)
            if width[k] < widest - AGAIN and closing < STOPPED:
                gone, kept, since, usual = False, width[k], k, None
            else:
                out[k] = False
        else:
            kept = width[k] if kept is None else min(width[k], kept + GIVES * dt)
            if width[k] <= kept + STANDS:
                since = k
            if force is None:
                goes_on = False
            else:
                if usual is None:
                    usual = force[k]
                elif since == k:
                    usual += follow * (force[k] - usual)
                goes_on = force[k] >= GOES_ON * usual
            if width[k] > kept + (WIDE_OPEN if goes_on else OPENED):
                gone, widest = True, width[k]
                out[since + 1 : k + 1] = False


def found(gripper: Gripper, step: float = STEP) -> list[Hold]:
    """The holds of a gripper whose pads feel. One whose pads do not has none that could be found: its recording has to
    name them."""
    if gripper.force is None or len(gripper.time_s) < 2:
        return []
    t = np.arange(gripper.time_s[0], gripper.time_s[-1] + step / 2, step)
    on = held(gripper.force_at(t), gripper.width_at(t), step, gripper.force_from == "pictures")  # fmt: skip
    return [Hold(gripper.name, float(t[a]), float(t[b - 1] + step)) for a, b in runs(on)]  # fmt: skip


def of(recording: Recording) -> list[Hold]:
    """Every hold of a recording by the time it begins: those it names, else those its grippers felt."""
    given = recording.noted
    if given is None:
        given = [h for g in recording.grippers.values() for h in found(g)]
    return sorted(given, key=lambda h: (h.from_s, h.gripper))


def touched(gripper: Gripper, hold: Hold) -> float:
    """The share of a hold in which the pads are loaded. A thing can be held further back, in the opening between the
    fingers: then the pads do not touch it, and their distance says nothing about it."""
    t = np.arange(hold.from_s, max(hold.to_s, hold.from_s + 0.1), STEP)
    blink = FLICKER if gripper.force_from == "pictures" else BLINK
    return float(loaded(gripper.force_at(t), STEP, blink).mean())
