"""What the pictures say of places in the room (``infra/real2sim``): how many show something there, how many look through it,
and whose it is.

The depth of one picture is wrong at edges, on dark wood, behind an arm. So nothing is taken for a part of the room, or taken
off it, on the word of a single one: every place is put to all the pictures of the cameras no gripper carries.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
from scipy import ndimage

from pi_embodied_services.scenes.real2sim import render, rigid

#: Places between these depths have a say in a picture (m).
NEAREST, FARTHEST = 0.15, 2.2
#: Something is there when the depth is within this of the place, and looked through when it is that much behind: metres,
#: and metres for each metre of depth.
THERE = (0.012, 0.012)
THROUGH = (0.030, 0.030)
#: Loosely there: enough to ask whose it is.
ABOUT = (0.020, 0.020)
#: The number of a person or a gripper among the labels.
HAND = 255


@dataclass(frozen=True)
class Look:
    """One picture of a camera that no gripper carries."""

    K: np.ndarray
    #: The levelled scene from the camera.
    camera: np.ndarray
    #: Metres along the optical axis, 0 for no reading; and where that was measured, not filled in.
    depth: np.ndarray
    sure: np.ndarray
    #: The pixels of people and grippers.
    hide: np.ndarray
    #: The thing each pixel shows: 0 none, n the n-th of the list, 255 a person or a gripper. None where nobody looked.
    label: np.ndarray | None = None
    #: The pixels of the board; None where nobody looked.
    board: np.ndarray | None = None


@dataclass(frozen=True)
class Say:
    """Of each place, a number of pictures."""

    #: Those whose depth is at the place; those that measured something behind it.
    there: np.ndarray
    through: np.ndarray
    #: Of ``there``, those that have no person and no gripper near it: the edges of an arm smear.
    clear: np.ndarray
    #: Of the labelled ones, those whose depth is about there, and of them those that say a thing, a person or a gripper
    #: is there.
    shown: np.ndarray
    owned: np.ndarray
    #: Of those with the board's outline and a depth about there, the ones that have the place in it, and the others.
    boarded: np.ndarray
    beside: np.ndarray
    #: Those that have the place in view and nothing known in front of it, and of them those in which the board shows there. A
    #: thing that stands on the board hides it in all of them; what an arm, a cable or a shadow left behind does not.
    open: np.ndarray
    bare: np.ndarray


def grown(mask: np.ndarray, by: int) -> np.ndarray:
    """A mask and ``by`` pixels around it, of a picture 800 pixels wide; in a smaller one as many fewer, but one."""
    r = max(round(by * mask.shape[1] / 800), 1)
    return ndimage.maximum_filter(mask.astype(np.uint8), 2 * r + 1) > 0


class Votes:
    def __init__(self, looks: list[Look]):
        self.looks = [self._ready(look) for look in looks]

    @staticmethod
    def _ready(look: Look) -> dict:
        known = look.hide if look.label is None else look.hide | (look.label > 0)
        return {
            "K": look.K,
            "eye": rigid.inverse(look.camera),
            "depth": look.depth,
            "sure": look.sure > 0,
            "near_hand": grown(look.hide, 4),
            "about_hand": grown(look.hide, 20),
            "owned": None if look.label is None else grown(look.label > 0, 2),
            "known": grown(known, 3),
            "board": look.board,
        }

    def ask(self, places: np.ndarray) -> Say:
        """What the pictures say of places (N, 3) of the levelled scene."""
        out = {f.name: np.zeros(len(places), int) for f in fields(Say)}
        for look in self.looks:
            depth, h, w = look["depth"], *look["depth"].shape
            at = render.in_pixels(rigid.put(look["eye"], places), look["K"])
            on = (at[:, 2] > NEAREST) & (at[:, 0] > 1.5) & (at[:, 1] > 1.5)
            on = np.flatnonzero(on & (at[:, 0] < w - 2.5) & (at[:, 1] < h - 2.5))
            col, row = np.rint(at[on, :2]).astype(int).T
            z, d = at[on, 2], depth[row, col]
            off, read = d - z, d > 0.1
            about = read & (np.abs(off) < ABOUT[0] + ABOUT[1] * z)
            near = read & (z < FARTHEST) & ~look["near_hand"][row, col]
            there = near & (np.abs(off) < THERE[0] + THERE[1] * z)
            out["there"][on] += there
            out["clear"][on] += there & ~look["about_hand"][row, col]
            out["through"][on] += near & look["sure"][row, col] & (off > THROUGH[0] + THROUGH[1] * z)  # fmt: skip
            if look["owned"] is not None:
                out["shown"][on] += about
                out["owned"][on] += about & look["owned"][row, col]
            if look["board"] is not None:
                board = look["board"][row, col]
                out["boarded"][on] += about & board
                out["beside"][on] += about & ~board
                free = ~look["known"][row, col]
                out["open"][on] += free
                out["bare"][on] += free & board
        return Say(**out)
