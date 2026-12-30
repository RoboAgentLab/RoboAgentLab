"""The way the recording has every thing go (``infra/real2sim``), at any moment and not only where there is a picture.

A thing in a gripper goes with that, by the gripper's own track, and by what the pictures show it slip or turn between the fingers. One
that rests stays where it was put, and one that is tipped over goes from the one place to the other.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from pi_embodied_services.scenes.real2sim import rigid
from pi_embodied_services.scenes.real2sim.capture import Gripper
from pi_embodied_services.scenes.real2sim.track import REST, Segment, Track

#: A picture counts when the thing's outline agrees with it by this much, or when hardly any of its stretch does.
AGREES = 0.45
#: What the pictures of a stretch say is evened out over this time (s), and worked out this often.
SMOOTH, EVERY = 0.15, 0.02


def between(a: np.ndarray, b: np.ndarray, share: np.ndarray, middle: np.ndarray) -> np.ndarray:  # fmt: skip
    """The motions a ``share`` (N) of the way from one, ``a``, to others (N, 4, 4): evenly turned, with ``middle`` on a straight line."""
    turn = Rotation.from_matrix(a[:3, :3].T @ b[:, :3, :3]).as_rotvec()
    out = np.tile(np.eye(4), (len(b), 1, 1))
    out[:, :3, :3] = a[:3, :3] @ Rotation.from_rotvec(share[:, None] * turn).as_matrix()
    there = b[:, :3, :3] @ middle + b[:, :3, 3]
    line = rigid.put(a, middle) + share[:, None] * (there - rigid.put(a, middle))
    out[:, :3, 3] = line - out[:, :3, :3] @ middle
    return out


def eased(share: np.ndarray) -> np.ndarray:
    """A share of a way, gone slowly at both ends."""
    share = np.clip(share, 0, 1)
    return share * share * (3 - 2 * share)


def _evened(times: np.ndarray, poses: np.ndarray, middle: np.ndarray, at: np.ndarray) -> np.ndarray:  # fmt: skip
    """The poses at the times ``at``, each the mean of those near it in time: of the turns, and of where they put ``middle``."""
    apart = np.abs(at[:, None] - times)
    # The second part leaves what is far from any picture with the nearest.
    weight = np.exp(-0.5 * (apart / SMOOTH) ** 2) + 1e-9 * np.exp(-apart)
    weight /= weight.sum(axis=1, keepdims=True)
    turns = Rotation.from_matrix(poses[:, :3, :3]).as_quat()
    _, axes = np.linalg.eigh(np.einsum("tp,pi,pj->tij", weight, turns, turns))
    out = np.tile(np.eye(4), (len(at), 1, 1))
    out[:, :3, :3] = Rotation.from_quat(axes[..., -1]).as_matrix()
    places = poses[:, :3, :3] @ middle + poses[:, :3, 3]
    out[:, :3, 3] = weight @ places - out[:, :3, :3] @ middle
    return out


@dataclass(frozen=True)
class Stretch:
    """A time in which one gripper had the thing, or none."""

    mode: str
    from_s: float
    #: The thing's motion since the first moment as the gripper's base sees it, or the scene when it rests: one for every step.
    seen: np.ndarray
    turned: tuple[float, float] | None = None


def _begun(rows: list[Segment] | list[Stretch], at: np.ndarray) -> np.ndarray:
    """Which of the times one after another it is at some moments: the last that has begun."""
    return np.clip(np.searchsorted([s.from_s for s in rows], at, side="right") - 1, 0, None)  # fmt: skip


class Guide:
    """The ways of a track's things. ``middles`` are where those have their middles at first; track, grippers and middles are in one
    frame."""

    def __init__(self, track: Track, grippers: Mapping[str, Gripper], middles: Mapping[str, np.ndarray]):  # fmt: skip
        self.grippers, self.middles = grippers, middles
        self.stretches: dict[str, list[Stretch]] = {}
        for i, (name, segments) in enumerate(track.things.items()):
            if name in middles:
                self.stretches[name] = rows = []
                begun, good = _begun(segments, track.time_s), np.nan_to_num(track.agreement[i]) > AGREES  # fmt: skip
                for k, s in enumerate(segments):
                    mine = np.flatnonzero(begun == k)
                    agreed = mine[good[mine]]
                    mine = agreed if len(agreed) > 1 else mine
                    rows.append(self._stretch(s, rows, track.time_s[mine], track.moves[i, mine], middles[name]))  # fmt: skip
        self.zero = {n: rigid.inverse(self._in(rows[0], np.array([track.span[0]]))[0]) for n, rows in self.stretches.items()}  # fmt: skip

    def _base(self, mode: str, at: np.ndarray) -> np.ndarray:
        return np.tile(np.eye(4), (len(at), 1, 1)) if mode == REST else self.grippers[mode].at(at)  # fmt: skip

    def _stretch(self, s: Segment, before: list[Stretch], times: np.ndarray, moves: np.ndarray, middle: np.ndarray) -> Stretch:  # fmt: skip
        """A segment by the pictures that are of it, after the stretches ``before``."""
        if len(times):
            seen = rigid.inverse(self._base(s.mode, times)) @ moves
            steps = np.arange(s.from_s, s.to_s + EVERY, EVERY)
            return Stretch(s.mode, s.from_s, _evened(times, seen, middle, steps), s.turned)  # fmt: skip
        # No picture is of this time: it is had as it was when the time began.
        start = np.array([s.from_s])
        gone = self._in(before[-1], start) if before else np.eye(4)[None]
        return Stretch(s.mode, s.from_s, rigid.inverse(self._base(s.mode, start)) @ gone, s.turned)  # fmt: skip

    def _in(self, s: Stretch, at: np.ndarray) -> np.ndarray:
        step = np.clip(np.rint((at - s.from_s) / EVERY), 0, len(s.seen) - 1).astype(int)
        return self._base(s.mode, at) @ s.seen[step]

    def gone(self, name: str, at: np.ndarray) -> np.ndarray:
        """A thing's motion since the first moment, at some times (N)."""
        rows = self.stretches[name]
        which, out = _begun(rows, at), np.empty((len(at), 4, 4))
        for k in np.unique(which):
            out[which == k] = self._in(rows[k], at[which == k])
        for before, s in zip(rows, rows[1:]):
            if s.turned is not None:
                a, b = s.turned
                mine = (at >= a) & (at <= b)
                share = (at[mine] - a) / max(b - a, 1e-6)
                (was,) = self._in(before, np.array([a]))
                after = np.tile(self._in(s, np.array([b])), (len(share), 1, 1))
                out[mine] = between(was, after, eased(share), self.middles[name])
        return out @ self.zero[name]
