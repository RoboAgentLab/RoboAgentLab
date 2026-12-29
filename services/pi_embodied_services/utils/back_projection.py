"""``env.back_project``'s answer: the place in the world of a pixel, of a window of pixels, or of
a list of them. A robot's env server renders its view and names the camera; how a pixel becomes a
point, what counts as valid depth, the region rule and the error texts are here once, for every
robot.

Three sources say how far along its ray a pixel's point lies:

- depth: a rendered metric depth image (``world_map`` for a whole view, ``point`` for one pixel);
- a plane: where the ray meets a plane at a known height (``on_plane``), for a camera without
  depth looking at a table or a floor;
- other views: where the rays of the same point in two or more calibrated views come closest
  (``from_views``).

``pixel_to_ray`` and ``project_point`` are the two directions of the camera itself. ``solve`` is the
question ``env.back_project`` asks of a view (``MapView`` over a world map, ``DepthView`` over a
depth image); ``answer`` returns what it found as the tool's reply and ``ask`` raises instead, with
a server's own words. A server whose camera follows another convention (OpenGL axes, a depth
reader of its own) keeps that step and hands the result here."""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

import numpy as np

#: Fewest valid pixels a region is answered from.
MIN_REGION_PIXELS = 8


def world_map(depth: Any, K: Any, cam2world: Any) -> np.ndarray:
    """World xyz ``[h, w, 3]`` of every pixel of a metric ``depth`` image through the 3x3
    intrinsics ``K`` and the OpenCV camera-to-world extrinsic; NaN where the depth is missing (0, not
    finite)."""
    z = np.asarray(depth, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    T = np.asarray(cam2world, dtype=np.float64)
    rows, cols = np.mgrid[0 : z.shape[0], 0 : z.shape[1]]
    # The whole inverse: a view turned by 90 degrees has its focal lengths off the diagonal.
    rays = np.stack([cols, rows, np.ones_like(cols)], axis=-1) @ np.linalg.inv(K).T
    with np.errstate(invalid="ignore"):  # a depth that is not finite: NaN below
        xyz = (rays * z[..., None]) @ T[:3, :3].T + T[:3, 3]
    valid = np.isfinite(xyz).all(-1) & (np.abs(xyz).sum(-1) > 1e-6) & (z > 0)
    xyz[~valid] = np.nan
    return xyz


class NoAnswer(ValueError):
    """A question ``solve`` cannot answer. ``code`` names why (``both_ranges``, ``few_pixels``,
    ``no_pixel``, ``out_of_bounds``, ``no_depth``) and ``info`` holds what a server's own text
    may name (``n``, ``row``, ``col``, ``h``, ``w``); the message is the shared text."""

    def __init__(self, code: str, text: str, **info: Any):
        super().__init__(text)
        self.code = code
        self.info = info


def point(
    depth: Any,
    K: Any,
    cam2world: Any,
    row: Any,
    col: Any,
    *,
    radius: int = 0,
    max_depth: Optional[float] = None,
) -> Optional[np.ndarray]:
    """World xyz of one pixel of a metric ``depth`` image (along the optical axis) through the
    pinhole ``K`` and the OpenCV camera-to-world ``cam2world``; None outside the image or without
    depth (not finite, not above 0, not below ``max_depth`` when given). The depth is read at the
    nearest pixel, with ``radius`` the median of the valid depths that far around it, and the ray
    goes through ``row``, ``col`` as given (they may lie between pixels). ``K`` and ``cam2world``
    are used in the precision they come in."""
    d = np.asarray(depth)
    if d.ndim == 3:
        d = d[..., 0]
    h, w = d.shape[:2]
    r, c = int(round(row)), int(round(col))
    if not (0 <= r < h and 0 <= c < w):
        return None
    if radius:
        patch = np.asarray(
            d[max(0, r - radius) : r + radius + 1, max(0, c - radius) : c + radius + 1],
            dtype=np.float64,
        )
        ok = np.isfinite(patch) & (patch > 0)
        if max_depth is not None:
            ok &= patch < max_depth
        valid = patch[ok]
        if valid.size == 0:
            return None
        z = float(np.median(valid))
    else:
        z = float(d[r, c])
        if not (z > 0) or not np.isfinite(z):
            return None
        if max_depth is not None and not z < max_depth:
            return None
    K = np.asarray(K)
    p = np.array([(col - K[0, 2]) * z / K[0, 0], (row - K[1, 2]) * z / K[1, 1], z, 1.0])
    return (np.asarray(cam2world) @ p)[:3]


def window_median(
    xyz: np.ndarray, row: int, col: int, k: int, min_valid: int = 3
) -> Optional[np.ndarray]:
    """Median world xyz of the finite pixels of a (2k+1)^2 window of a world map around ``row``,
    ``col``; None with fewer than ``min_valid`` of them."""
    h, w = xyz.shape[:2]
    win = xyz[
        max(0, row - k) : min(h, row + k + 1), max(0, col - k) : min(w, col + k + 1)
    ]
    pts = win.reshape(-1, 3)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    return None if len(pts) < min_valid else np.median(pts, axis=0)


class MapView:
    """A view as the world xyz of its every pixel (``world_map``, or a server's own projection).
    ``finite``: a pixel counts only when all three of its numbers are finite (else: when none is
    NaN). ``around`` ``(k, min_valid)``: a pixel is answered by ``window_median``."""

    def __init__(
        self,
        xyz: np.ndarray,
        *,
        finite: bool = False,
        around: Optional[tuple[int, int]] = None,
    ):
        self.xyz = xyz
        self.shape = tuple(xyz.shape[:2])
        self._finite = finite
        self._around = around

    def at(self, r: int, c: int) -> Optional[np.ndarray]:
        if self._around is not None:
            return window_median(self.xyz, r, c, *self._around)
        p = self.xyz[r, c]
        return None if np.isnan(p).any() else p

    def block(self, r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
        pts = self.xyz[r0:r1, c0:c1].reshape(-1, 3)
        if self._finite:
            return pts[np.all(np.isfinite(pts), axis=1)]
        return pts[~np.isnan(pts).any(1)]


class DepthView:
    """A view as its depth image and calibration, read pixel by pixel with ``point``. ``load``
    returns ``(depth, K, cam2world)`` and is called when the first pixel is read, so a question
    refused for its form renders nothing; ``shape`` is the image's ``(rows, columns)``."""

    def __init__(self, shape: Sequence[int], load: Callable[[], tuple[Any, Any, Any]]):
        self.shape = (int(shape[0]), int(shape[1]))
        self._load = load
        self._view: Optional[tuple[Any, Any, Any]] = None

    def at(self, r: int, c: int) -> Optional[np.ndarray]:
        if self._view is None:
            self._view = self._load()
        return point(*self._view, r, c)

    def block(self, r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
        pts = [
            p
            for p in (self.at(r, c) for r in range(r0, r1) for c in range(c0, c1))
            if p is not None
        ]
        return np.asarray(pts, dtype=np.float64).reshape(-1, 3)


def solve(
    view: Any,
    *,
    row: Any = None,
    col: Any = None,
    row_range=None,
    col_range=None,
    z_min: Any = None,
    z_max: Any = None,
    pixels=None,
    digits: int = 4,
    pairs_only: bool = False,
    whole_pixels: bool = False,
    band: Optional[Callable[[Any], float]] = None,
) -> Any:
    """What a view (``MapView``, ``DepthView``) says of one question, or ``NoAnswer``.
    ``pixels`` [[row, col], ...]: a list of points, None where there is no depth or the pixel is
    outside the image. ``row_range`` + ``col_range`` ([first, last), in either order, clipped to
    the image): ``mode`` ``region`` with ``center_xyz``, the midpoint of world x and y over the
    window and the median z, of the pixels within ``z_min`` .. ``z_max``, with ``median_xyz`` and
    ``n_valid``. Else ``pixel`` and its ``world_xyz``. Numbers are rounded to ``digits``.

    The servers' differences: ``pairs_only`` reads a range that is not two numbers as no range;
    ``whole_pixels`` turns ``row`` and ``col`` into whole numbers before the bounds are checked;
    ``band`` converts ``z_min`` and ``z_max`` (``float``) when the window is read."""
    h, w = view.shape

    def rounded(p):
        return [round(float(v), digits) for v in p]

    def at(r: int, c: int):
        if not (0 <= r < h and 0 <= c < w):
            return None
        p = view.at(r, c)
        return None if p is None else rounded(p)

    if pixels is not None:
        return [at(int(r), int(c)) for r, c in pixels]

    def span(v):
        if v is None or (pairs_only and len(v) != 2):
            return None
        return v if max(v) > min(v) else None

    rows, cols = span(row_range), span(col_range)
    if rows or cols:
        if not (rows and cols):
            raise NoAnswer(
                "both_ranges", "region mode needs both row_range and col_range"
            )
        r0, r1 = (int(np.clip(v, 0, h)) for v in (min(rows), max(rows)))
        c0, c1 = (int(np.clip(v, 0, w)) for v in (min(cols), max(cols)))
        pts = view.block(r0, r1, c0, c1)
        if z_min is not None:
            pts = pts[pts[:, 2] >= (band(z_min) if band else z_min)]
        if z_max is not None:
            pts = pts[pts[:, 2] <= (band(z_max) if band else z_max)]
        if len(pts) < MIN_REGION_PIXELS:
            raise NoAnswer(
                "few_pixels",
                f"too few valid pixels in region ({len(pts)}); widen the window or the z band",
                n=len(pts),
            )
        lo, hi = pts.min(0), pts.max(0)
        return {
            "mode": "region",
            "center_xyz": [
                round(float((lo[0] + hi[0]) / 2), digits),
                round(float((lo[1] + hi[1]) / 2), digits),
                round(float(np.median(pts[:, 2])), digits),
            ],
            "median_xyz": rounded(np.median(pts, 0)),
            "n_valid": int(len(pts)),
        }
    if row is None or col is None:
        raise NoAnswer("no_pixel", "give row and col, or row_range and col_range")
    if whole_pixels:
        row, col = int(row), int(col)
    if not (0 <= row < h and 0 <= col < w):
        raise NoAnswer(
            "out_of_bounds",
            f"pixel ({row},{col}) out of bounds for {h}x{w}",
            row=row,
            col=col,
            h=h,
            w=w,
        )
    p = at(int(row), int(col))
    if p is None:
        raise NoAnswer(
            "no_depth",
            f"invalid world xyz at ({row},{col}); pick another pixel",
            row=row,
            col=col,
        )
    return {"pixel": [int(row), int(col)], "world_xyz": p}


def answer(
    xyz: np.ndarray,
    base: dict,
    *,
    row: Optional[int] = None,
    col: Optional[int] = None,
    row_range=None,
    col_range=None,
    z_min: Optional[float] = None,
    z_max: Optional[float] = None,
    pixels=None,
) -> Any:
    """What ``env.back_project`` returns, on the ``world_map`` of a view: ``solve``'s answer with
    ``base`` before it (a list of ``pixels`` as it is). A question without an answer comes back
    as ``error``."""
    try:
        out = solve(
            MapView(xyz),
            row=row,
            col=col,
            row_range=row_range,
            col_range=col_range,
            z_min=z_min,
            z_max=z_max,
            pixels=pixels,
        )
    except NoAnswer as e:
        return {"error": str(e)}
    return out if isinstance(out, list) else {**base, **out}


def ask(view: Any, base: dict, texts: dict[str, str], **question: Any) -> Any:
    """``solve`` for a server that raises: its answer with ``base`` before it, or ``ValueError``
    in the server's own words (``texts`` by ``NoAnswer.code``, formatted with its ``info``; the
    shared text where the server has none)."""
    try:
        out = solve(view, **question)
    except NoAnswer as e:
        text = texts.get(e.code)
        raise ValueError(str(e) if text is None else text.format(**e.info)) from None
    return out if isinstance(out, list) else {**base, **out}


def with_offset(out: Any, tcp: Any) -> Any:
    """``out`` of ``answer`` with ``from_tcp``, its point minus the ``tcp`` position, along the same
    world axes: a model that reads ``world_xyz`` as a move goes to the wrong place."""
    point = isinstance(out, dict) and (out.get("world_xyz") or out.get("center_xyz"))
    if not point:
        return out
    return {
        **out,
        "from_tcp": [round(float(a) - float(b), 4) for a, b in zip(point, tcp)],
    }


# ---- the camera itself, and the two sources that need no depth ----

#: A ray counts as level with a plane below this share of its length across the plane (MotorMind's).
LEVEL = 1e-3


def pixel_to_ray(
    K: Any, cam2world: Any, row: float, col: float
) -> tuple[np.ndarray, np.ndarray]:
    """The ray of pixel ``row``, ``col``: the camera's position and the unit direction
    ``R K^-1 [col, row, 1]`` in the frame of ``cam2world`` (OpenCV: x right, y down, z forward)."""
    K = np.asarray(K, dtype=np.float64)
    T = np.asarray(cam2world, dtype=np.float64)
    d = T[:3, :3] @ (np.linalg.inv(K) @ np.array([float(col), float(row), 1.0]))
    return T[:3, 3].copy(), d / np.linalg.norm(d)


def project_point(K: Any, cam2world: Any, xyz: Any) -> Optional[dict]:
    """Where a point of the frame of ``cam2world`` falls in the image: ``pixel`` [row, col] (not
    rounded, and maybe outside the image) and its ``depth`` along the optical axis; None when it
    is not in front of the camera."""
    K = np.asarray(K, dtype=np.float64)
    T = np.asarray(cam2world, dtype=np.float64)
    q = T[:3, :3].T @ (np.asarray(xyz, dtype=np.float64) - T[:3, 3])
    if q[2] <= 1e-6:
        return None
    u = K @ (q / q[2])
    return {"pixel": [float(u[1]), float(u[0])], "depth": float(q[2])}


def _refusal(code: str, text: str, **more: Any) -> dict:
    return {"valid": False, "error": code, "detail": text, **more}


def on_plane(
    K: Any,
    cam2world: Any,
    row: float,
    col: float,
    height: float = 0.0,
    normal: Any = (0.0, 0.0, 1.0),
    digits: int = 4,
) -> dict:
    """Where the ray of a pixel meets the plane ``normal . p = height`` (by default the horizontal
    plane at z = ``height``), for a view without depth: ``valid``, ``world_xyz``, ``range_m`` (how
    far along the ray) and ``grazing_deg`` (the angle between ray and plane: near 0 a pixel's
    width covers a long stretch of the plane). Not valid, with ``error`` ``level`` or ``behind``,
    when the ray runs level with the plane or meets it behind the camera. The point is on the
    plane: an object standing on it is seen at its far side unless the pixel is at its foot."""
    origin, d = pixel_to_ray(K, cam2world, row, col)
    n = np.asarray(normal, dtype=np.float64)
    n = n / np.linalg.norm(n)
    across = float(d @ n)
    if abs(across) < LEVEL:
        return _refusal("level", "the pixel's ray runs level with the plane")
    t = (float(height) - float(origin @ n)) / across
    if t <= 0:
        return _refusal("behind", "the pixel's ray meets the plane behind the camera")
    return {
        "valid": True,
        "world_xyz": [round(float(v), digits) for v in origin + d * t],
        "range_m": round(float(t), digits),
        "grazing_deg": round(float(np.degrees(np.arcsin(min(1.0, abs(across))))), 2),
    }


def from_views(
    views: Sequence[Any], max_residual_m: Optional[float] = None, digits: int = 4
) -> dict:
    """The point that the same thing's pixel in two or more calibrated views names: ``views`` are
    ``(K, cam2world, row, col)``, all in one frame. Two views: the midpoint of the closest points
    of the two rays, as MotorMind's ``triangulate`` (packages/embodied/src/modes/motormind/
    geometry.ts; Motor-Mind/MotorMind-Code @3732bf3, MIT, see NOTICE), with ``skew_m``, the gap
    between the rays. More: the point with the least summed squared distance to the rays. Either
    way ``residual_m`` is the point's largest distance from a ray (two views: half the skew).

    ``valid`` with ``world_xyz``; not valid with ``error`` ``parallel`` (the rays do not cross:
    the views are of one direction), ``behind`` (the point lies behind a camera: the pixels are
    not of one thing) or ``residual`` (``residual_m`` above ``max_residual_m``; the numbers are
    still given)."""
    rays = [pixel_to_ray(K, T, row, col) for K, T, row, col in views]
    if len(rays) < 2:
        raise ValueError("from_views needs the pixel in at least two views")
    if len(rays) == 2:
        (oa, da), (ob, db) = rays
        w = oa - ob
        aa, ab, bb = float(da @ da), float(da @ db), float(db @ db)
        det = aa * bb - ab * ab
        if det < 1e-12:
            return _refusal("parallel", "the two rays are parallel")
        ad, bd = float(da @ w), float(db @ w)
        ta = (ab * bd - bb * ad) / det
        tb = (aa * bd - ab * ad) / det
        if ta <= 0 or tb <= 0:
            return _refusal("behind", "the rays come closest behind a camera")
        qa, qb = oa + da * ta, ob + db * tb
        p = (qa + qb) * 0.5
        skew = float(np.linalg.norm(qa - qb))
        residual = skew / 2
        more = {"skew_m": round(skew, max(6, digits))}
    else:
        # Sum of the projectors off each ray: singular when every ray has one direction.
        A = sum(np.eye(3) - np.outer(d, d) for _o, d in rays)
        b = sum((np.eye(3) - np.outer(d, d)) @ o for o, d in rays)
        if np.linalg.cond(A) > 1e9:
            return _refusal("parallel", "the rays are parallel")
        p = np.linalg.solve(A, b)
        if any(float((p - o) @ d) <= 0 for o, d in rays):
            return _refusal("behind", "the point lies behind a camera")
        residual = max(
            float(np.linalg.norm((p - o) - d * float((p - o) @ d))) for o, d in rays
        )
        more = {}
    out = {
        "world_xyz": [round(float(v), digits) for v in p],
        "residual_m": round(residual, max(6, digits)),
        **more,
        "views": len(rays),
    }
    if max_residual_m is not None and residual > max_residual_m:
        return _refusal(
            "residual",
            f"the rays miss each other by more than {max_residual_m} m",
            **out,
        )
    return {"valid": True, **out}
