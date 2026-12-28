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

"""The depth a PRIME model measures: a simulated stereo sensor's error, and the points of a depth image.

Ported from github.com/UMass-Embodied-AGI/PRIME @3fe253a9 (Copyright the PRIME authors, Apache License, Version 2.0):
agent_runtime/measurement.py (the noise, itself a NumPy port of SRU's ``DepthNoise``, MIT, see
:func:`stereo_disparity_noise`), agent_runtime/cameras.py (``DepthFrame``), benchmark_envs/factory.py (the noise's
seed) and agent_runtime/tools/snapshots.py (the unprojection, the robot mask's dilation, one point per millimetre).
Modified by pi-embodied: gathered in one module, with the model built from LIBERO's config (:func:`libero_model`).
The rendered RGB is never changed; only the depth is.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from pi_embodied_services.robots.libero.prime.texts import CONFIG


@dataclass
class DepthFrame:
    """A registered depth image in OpenCV camera axes (+x right, +y down, +z forward); depth is optical z in metres."""

    depth_m: Any
    intrinsics: Any
    camera_to_base: Any
    source_control_step: int
    near_m: float = 0.0
    far_m: float = float("inf")
    camera: str = ""  # lets a per-camera measurement model apply


@dataclass(frozen=True)
class StereoDepthNoise:
    """Parameters of ``stereo_disparity_noise`` (an active-stereo sensor such as a RealSense D455).

    ``seed`` seeds the per-frame noise together with the control step and camera. ``working_downsample`` is the
    integer factor between the rendered depth image and the resolution the simulated stereo matcher works at."""

    seed: int
    baseline_m: float
    filter_size: int
    inlier_threshold_range: tuple[float, float]
    match_prob_range: tuple[float, float]
    disparity_step_px: float
    min_depth_m: float
    max_depth_m: float
    working_downsample: int

    def __post_init__(self):
        import math

        def number(name, value):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"depth_noise.{name} must be a finite number")
            return float(value)

        def interval(name, low_bound, high_bound):
            value = getattr(self, name)
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                raise ValueError(f"depth_noise.{name} must be a [low, high] pair")
            low, high = (number(name, v) for v in value)
            if not low_bound <= low <= high <= high_bound:
                raise ValueError(
                    f"depth_noise.{name} must satisfy {low_bound} <= low <= high <= {high_bound}"
                )
            object.__setattr__(self, name, (low, high))

        for name in ("seed", "filter_size", "working_downsample"):
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name == "seed" else 1):
                raise ValueError(
                    f"depth_noise.{name} must be a positive integer (seed: nonnegative)"
                )
        if self.filter_size % 2 != 1:
            raise ValueError("depth_noise.filter_size must be odd")
        for name in ("baseline_m", "disparity_step_px", "min_depth_m", "max_depth_m"):
            object.__setattr__(self, name, number(name, getattr(self, name)))
        if self.baseline_m <= 0 or self.disparity_step_px <= 0:
            raise ValueError(
                "depth_noise.baseline_m and disparity_step_px must be positive"
            )
        if not 0 <= self.min_depth_m < self.max_depth_m:
            raise ValueError("depth_noise needs 0 <= min_depth_m < max_depth_m")
        interval("inlier_threshold_range", -math.inf, math.inf)
        interval("match_prob_range", 0.0, 1.0)


def _sru_filter_kernels(filter_size):
    idx = np.arange(filter_size) - filter_size // 2
    sqr_radius = idx[:, None] ** 2 + idx[None, :] ** 2
    radius = np.sqrt(sqr_radius)
    weights = 1.0 / np.where(sqr_radius == 0, 1.0, radius)
    weights /= weights.sum()
    # As in SRU: the substitute (fill) neighbourhood compares the *squared* radius with filter_size.
    substitutes = (sqr_radius <= filter_size).astype(float)
    return weights, substitutes


def _sru_filter_disparity(disparity, valid, noise, rng):
    """SRU's DepthNoise.filter_disparity on one image: returns (output disparity, measured mask)."""
    from scipy.ndimage import correlate

    weights, substitutes = _sru_filter_kernels(noise.filter_size)
    # Random draws in SRU's order: per-image match probability, per-pixel match mask, per-image threshold.
    prob = rng.uniform(*noise.match_prob_range)
    random_mask = rng.random(disparity.shape) < prob
    # 1/r-weighted local mean (center weight 1); zero padding as F.conv2d(padding=center). Invalid input
    # pixels carry disparity 0 (no measurement), like the padding.
    weighted = correlate(disparity, weights, mode="constant", cval=0.0)
    differences = np.abs(disparity - weighted)
    # Statistics over the measurable (valid) pixels only; torch.std is the unbiased (ddof=1) estimate.
    sample = differences[valid]
    mean_diff = sample.mean() if sample.size else 0.0
    std_diff = (sample.std(ddof=1) if sample.size > 1 else 0.0) + 1e-6
    normalized = (differences - mean_diff) / std_diff
    threshold = rng.uniform(*noise.inlier_threshold_range)
    update = (normalized < threshold) & random_mask & valid
    quantized = np.round(disparity / noise.disparity_step_px) * noise.disparity_step_px
    # SRU fills every pixel with >= 1 matched neighbour (substitute kernel, center included) with the average of
    # its matched neighbours. As in the original this also overwrites the matched pixels themselves with that
    # average; every other pixel is invalid.
    filled = correlate(update * quantized, substitutes, mode="constant", cval=0.0)
    counts = (
        correlate(update.astype(float), substitutes, mode="constant", cval=0.0) + 1e-9
    )
    measured = counts >= 1
    return np.where(measured, filled / counts, 0.0), measured


def stereo_disparity_noise(depth, focal_px, noise, near, far, rng):
    """Active-stereo depth artifacts: unmatched pixels, edge dropout, fill smearing, disparity quantization.

    A NumPy port of ``DepthNoise`` (network/noise_utils/depth_noise.py) from SRU, Copyright (c) 2025 Fan Yang,
    Robotic Systems Lab, ETH Zurich, released under the MIT License:

        Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
        associated documentation files (the "Software"), to deal in the Software without restriction, including
        without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
        copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the
        following conditions: The above copyright notice and this permission notice shall be included in all
        copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
        KIND, EXPRESS OR IMPLIED.

    Unlike the original, only valid input pixels (finite, near < z < far) take part, and invalid input stays 0.

    ``noise.working_downsample`` = s runs the matcher at 1/s resolution (block-center samples, focal / s) and
    nearest-upsamples the measured mask and the disparity error, which is added to the full-resolution disparity so
    surface detail stays at the rendered resolution. Returns depth in ``depth``'s dtype; 0 = invalid.
    """
    clean = np.asarray(depth)
    z = clean.astype(float)
    valid = np.isfinite(z) & (z > near) & (z < far)
    fb = float(focal_px) * noise.baseline_m
    disparity = np.where(valid, fb / np.where(valid, z, 1.0), 0.0)
    s = noise.working_downsample
    height, width = z.shape
    if height % s or width % s:
        raise ValueError(
            f"depth image {height}x{width} is not divisible by working_downsample={s}"
        )
    low_valid = valid[s // 2 :: s, s // 2 :: s]
    low_disparity = disparity[s // 2 :: s, s // 2 :: s] / s
    low_out, low_measured = _sru_filter_disparity(low_disparity, low_valid, noise, rng)
    error = np.where(low_measured & low_valid, low_out - low_disparity, 0.0) * s
    block = np.ones((s, s), dtype=bool)
    measured = np.kron(low_measured & low_valid, block).astype(bool)
    out_disparity = disparity + np.kron(error, block.astype(float))
    keep = measured & valid & (out_disparity > 0)
    out = np.zeros_like(z)
    out[keep] = fb / out_disparity[keep]
    out[(out > noise.max_depth_m) | (out < noise.min_depth_m)] = 0.0
    return out.astype(clean.dtype, copy=False)


@dataclass(frozen=True)
class DepthEdgeFilter:
    """Removal of depth pixels at depth discontinuities (a stereo sensor's flying pixels). A valid pixel is removed
    when some valid pixel in the ``window_px`` x ``window_px`` window around it is nearer or farther by more than
    ``relative_jump`` times its own depth."""

    window_px: int
    relative_jump: float

    def __post_init__(self):
        if (
            type(self.window_px) is not int
            or self.window_px < 3
            or self.window_px % 2 == 0
        ):
            raise ValueError("depth_edge_filter.window_px must be an odd integer >= 3")
        if (
            isinstance(self.relative_jump, bool)
            or not isinstance(self.relative_jump, (int, float))
            or not 0 < self.relative_jump < 1
        ):
            raise ValueError(
                "depth_edge_filter.relative_jump must be a number in (0, 1)"
            )


def depth_edge_filter(depth, edge_filter):
    """``depth`` (metres, 0 = invalid) with the pixels at depth discontinuities set to 0 (DepthEdgeFilter)."""
    from scipy.ndimage import maximum_filter, minimum_filter

    depth = np.asarray(depth)
    valid = depth > 0
    farthest = maximum_filter(
        np.where(valid, depth, -np.inf), size=edge_filter.window_px, mode="nearest"
    )
    nearest = minimum_filter(
        np.where(valid, depth, np.inf), size=edge_filter.window_px, mode="nearest"
    )
    jump = edge_filter.relative_jump * depth
    remove = valid & ((farthest - depth > jump) | (depth - nearest > jump))
    out = depth.copy()
    out[remove] = 0
    return out


class MeasurementModel:
    """Callable ``DepthFrame -> DepthFrame``: the depth the agent measures. ``depth_noise`` (a StereoDepthNoise or
    None) is applied first, then ``depth_edge_filter`` (a DepthEdgeFilter or None). The noise is seeded by its own
    seed, the control step and the camera, so every reader of one observation sees the same frame."""

    def __init__(self, depth_noise, depth_edge_filter):
        self.depth_noise = depth_noise
        self.depth_edge_filter = depth_edge_filter

    def __call__(self, frame):
        if not frame.camera:
            raise ValueError("measurement model needs the depth frame's camera name")
        depth = frame.depth_m
        if self.depth_noise is not None:
            rng = np.random.default_rng(
                [
                    self.depth_noise.seed,
                    int(frame.source_control_step),
                    zlib.crc32(frame.camera.encode()),
                ]
            )
            k = np.asarray(frame.intrinsics, dtype=float)
            if not np.isclose(k[0, 0], k[1, 1], rtol=1e-6):
                raise ValueError("stereo depth noise needs square pixels (fx == fy)")
            depth = stereo_disparity_noise(
                depth, k[0, 0], self.depth_noise, frame.near_m, frame.far_m, rng
            )
        if self.depth_edge_filter is not None:
            depth = depth_edge_filter(depth, self.depth_edge_filter)
        return replace(
            frame,
            depth_m=depth,
            intrinsics=np.array(frame.intrinsics, dtype=float, copy=True),
            camera_to_base=np.asarray(frame.camera_to_base, dtype=float),
        )


def libero_model(episode_key: str) -> MeasurementModel:
    """configs/eval/libero.json's sensor for one episode. ``episode_key`` is ``<suite>/<task>/<init state>``: an
    episode gets the same noise whichever model runs it (benchmark_envs/factory.py)."""
    noise = dict(CONFIG["depth_noise"])
    for name in ("inlier_threshold_range", "match_prob_range"):
        noise[name] = tuple(noise[name])
    return MeasurementModel(
        StereoDepthNoise(seed=zlib.crc32(episode_key.encode()), **noise),
        DepthEdgeFilter(**CONFIG["depth_edge_filter"]),
    )


def unproject_image(frame, rgb, keep):
    """The robot-base points, colours and source pixels (u, v) of the valid depth pixels of ``frame`` in ``keep``."""
    depth = np.asarray(frame.depth_m)
    yy, xx = np.indices(depth.shape)
    valid = np.isfinite(depth) & (depth > frame.near_m) & (depth < frame.far_m) & keep
    uv = np.column_stack((xx[valid], yy[valid]))
    rays = np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(frame.intrinsics).T
    camera = rays * (depth[valid] / rays[:, 2])[:, None]
    xyz = camera @ frame.camera_to_base[:3, :3].T + frame.camera_to_base[:3, 3]
    return xyz, np.asarray(rgb)[valid, :3], uv


def dilate_robot_mask(mask, pixels):
    from scipy.ndimage import distance_transform_edt

    mask = np.asarray(mask, bool)
    if pixels == 0 or not mask.any():
        return mask.copy()
    return distance_transform_edt(~mask) <= pixels


def voxel_representatives(xyz):
    """Indices of one point per occupied 1 mm voxel (the first), keeping the measured coordinates."""
    return np.unique(np.floor(xyz / 0.001).astype(np.int64), axis=0, return_index=True)[
        1
    ]
