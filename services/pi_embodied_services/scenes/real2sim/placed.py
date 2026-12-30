"""What a thing was made into (``infra/real2sim``): its mesh, where that stood at the first moment, and what took it along.

From here on everything is in the levelled scene, whose z = 0 is the board. The frame of a thing is its mesh's own; that of a
door or a drawer is the recording's world, in which its joint and its boards are given.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from pi_embodied_services.scenes.real2sim import rigid
from pi_embodied_services.scenes.real2sim.things import Thing
from pi_embodied_services.scenes.real2sim.track import Way


@dataclass(frozen=True)
class Shape:
    """A mesh in metres, its triangles turned outwards."""

    vertices: np.ndarray
    faces: np.ndarray
    #: A colour for each vertex (N, 3; uint8).
    colours: np.ndarray


@dataclass(frozen=True)
class Placed:
    thing: Thing
    shape: Shape
    #: The scene from the thing's frame, at the first moment.
    pose: np.ndarray
    #: How well its outlines agree with the pictures', 0 to 1.
    overlap: float
    way: Way = Way()
    #: The gripper that has it at the first moment.
    in_hand: str | None = None
    account: dict = field(default_factory=dict)

    @property
    def vertices(self) -> np.ndarray:
        """The mesh's corners in the scene, at the first moment."""
        return rigid.put(self.pose, self.shape.vertices)


def fewer(vertices: np.ndarray, faces: np.ndarray, most: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """The mesh with no more than ``most`` triangles, and for each of its corners the nearest one it had."""
    if len(faces) <= most:
        return vertices, faces, np.arange(len(vertices))
    try:
        import fast_simplification
    except ImportError:
        raise ImportError("a mesh with too many triangles is thinned with fast-simplification (services/setup.sh real2sim)") from None  # fmt: skip
    v, f = fast_simplification.simplify(vertices.astype(np.float32), faces.astype(np.int32), target_count=most, agg=5)  # fmt: skip
    used, f = np.unique(f, return_inverse=True)
    v = v[used].astype(np.float64)
    return v, f.reshape(-1, 3), cKDTree(vertices).query(v)[1]
