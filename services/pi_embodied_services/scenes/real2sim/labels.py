"""Whose each pixel of a picture is (``infra/real2sim``): a thing's, a person's or a gripper's, or the room's.

:class:`Labels` is what the outlines' stage found in the pictures it looked at. :class:`Taken` says it of every picture: it
draws each thing where it was at that moment as well, so that one that nobody outlined there is still not taken for the
room.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pi_embodied_services.scenes.real2sim import rigid
from pi_embodied_services.scenes.real2sim.capture import Picture, Recording
from pi_embodied_services.scenes.real2sim.placed import Placed, fewer
from pi_embodied_services.scenes.real2sim.track import Track

#: The number of a person or a gripper.
HAND = 255
#: Triangles of a thing that is only drawn to know where it is.
DRAWN = 3000


@dataclass(frozen=True)
class Labels:
    """The outlines in the pictures somebody looked at, by the pictures' indices."""

    names: tuple[str, ...]
    #: The thing each pixel shows (H, W; uint8): 0 none, n the n-th of ``names``, 255 a person or a gripper.
    of: dict[int, np.ndarray] = field(default_factory=dict)
    #: The pixels of the board (H, W; bool), where it was looked for and found.
    boards: dict[int, np.ndarray] = field(default_factory=dict)

    def number(self, name: str) -> int:
        return self.names.index(name) + 1

    def shows(self, picture: int, name: str) -> np.ndarray:
        """The pixels of a picture that show a thing."""
        return self.of[picture] == self.number(name)


class Taken:
    """The pixels of people, grippers and things in any picture of a recording."""

    def __init__(self, recording: Recording, labels: Labels, placed: list[Placed], track: Track, drawer):  # fmt: skip
        self.recording, self.labels, self.drawer = recording, labels, drawer
        self.things = []
        for p in placed:
            v, f = fewer(p.vertices, p.shape.faces, DRAWN)[:2]
            self.things.append((v, f, track.gone(p.thing.name)))

    def __call__(self, p: Picture) -> np.ndarray:
        out = self.recording.hidden(p)
        if p.index in self.labels.of:
            out = out | (self.labels.of[p.index] > 0)
        eye = rigid.inverse(p.cam2world)
        for v, f, gone in self.things:
            seen = rigid.put(eye @ gone[p.index], v)
            out = out | (self.drawer.depths(seen[None], f, p.camera.K[None], p.camera.size)[0] > 0)  # fmt: skip
        return out
