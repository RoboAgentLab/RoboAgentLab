"""Rigid motions as 4 x 4 matrices, ``a_from_b``, one or a stack of them (``infra/real2sim``)."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def motion(turn=None, shift=None) -> np.ndarray:
    """The motion of a rotation (3 x 3, or a rotation vector) and a shift."""
    out = np.eye(4)
    if turn is not None:
        turn = np.asarray(turn, dtype=np.float64)
        out[:3, :3] = turn if turn.shape == (3, 3) else Rotation.from_rotvec(turn).as_matrix()  # fmt: skip
    if shift is not None:
        out[:3, 3] = shift
    return out


def inverse(m: np.ndarray) -> np.ndarray:
    turn = np.swapaxes(m[..., :3, :3], -1, -2)
    out = np.zeros_like(m)
    out[..., :3, :3] = turn
    out[..., :3, 3] = -np.einsum("...ij,...j->...i", turn, m[..., :3, 3])
    out[..., 3, 3] = 1.0
    return out


def put(m: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Points (..., 3) moved by one motion."""
    return points @ m[:3, :3].T + m[:3, 3]


def about(centre, turn, shift=(0.0, 0.0, 0.0)) -> np.ndarray:
    """A turn about ``centre`` (a rotation vector), then a shift."""
    out = motion(turn)
    out[:3, 3] = np.asarray(centre) - out[:3, :3] @ centre + shift
    return out


def angle(m: np.ndarray) -> np.ndarray:
    """How far each motion turns, in radians."""
    turns = np.asarray(m)[..., :3, :3].reshape(-1, 3, 3)
    return Rotation.from_matrix(turns).magnitude().reshape(np.shape(m)[:-2])


def between(times: np.ndarray, poses: np.ndarray, at) -> np.ndarray:
    """The poses at the times ``at``, turned and shifted evenly from one reading to the next; the first before them
    all, and the last after."""
    at = np.clip(np.asarray(at, dtype=np.float64), times[0], times[-1])
    if len(times) == 1:
        return np.broadcast_to(poses[0], (*at.shape, 4, 4)).copy()
    flat = at.reshape(-1)
    out = np.zeros((len(flat), 4, 4))
    out[:, :3, :3] = Slerp(times, Rotation.from_matrix(poses[:, :3, :3]))(flat).as_matrix()  # fmt: skip
    for k in range(3):
        out[:, k, 3] = np.interp(flat, times, poses[:, k, 3])
    out[:, 3, 3] = 1.0
    return out.reshape(*at.shape, 4, 4)
