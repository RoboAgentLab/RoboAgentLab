# Copyright 2026 RoboAgentLab contributors
# SPDX-License-Identifier: Apache-2.0
"""The env servers' arguments for ``spatial`` (its own module: every server's parser reads it, few need the rest)."""

from __future__ import annotations

from typing import Any

#: ``map`` (voxels), ``graph`` (objects, relations and their tracks), ``pose`` (known shapes), ``points`` (tracks).
PARTS = ("map", "graph", "pose", "points")


def parts_of(text: str) -> tuple[str, ...]:
    """The parts a comma-separated list names, in ``PARTS``' order."""
    named = [p.strip() for p in str(text or "").split(",") if p.strip()]
    unknown = sorted(set(named) - set(PARTS))
    if unknown:
        raise ValueError(f"unknown part {unknown[0]!r}: of {', '.join(PARTS)}")
    return tuple(p for p in PARTS if p in named)


def bounds_of(text: str) -> tuple[list[float], list[float]] | None:
    """``x0,y0,z0,x1,y1,z1`` as two corners; None when empty."""
    if not str(text or "").strip():
        return None
    try:
        v = [float(x) for x in str(text).split(",")]
    except ValueError:
        v = []
    if len(v) != 6:
        raise ValueError(f"bounds are x0,y0,z0,x1,y1,z1 in metres, not {text!r}")
    return v[:3], v[3:]


def add_spatial_arguments(parser: Any) -> None:
    parser.add_argument(
        "--spatial",
        default="",
        help=f"what is kept of the camera views, comma-separated: {', '.join(PARTS)}",
    )
    parser.add_argument("--map-voxel", type=float, default=0.02, help="voxel edge (m)")
    parser.add_argument(
        "--map-bounds",
        default="",
        help="x0,y0,z0,x1,y1,z1 (world, m): the map covers this box (default: it grows with the views)",
    )
    parser.add_argument(
        "--map-load", default="", help="a saved map (.npz) every episode starts with"
    )
    parser.add_argument(
        "--map-save", default="", help="where the map is written after each update"
    )
    parser.add_argument(
        "--object-models",
        default="",
        help="folder of known shapes in metres (.stl, .obj; .npy: points [N, 3]) for env.estimate_pose",
    )
