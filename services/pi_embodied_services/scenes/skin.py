"""The surface of a primitive shape as a mesh with texture coordinates (standard library only).

A texture on a primitive is drawn on such a skin: a mesh of the same shape that is only seen, in the frame of the shape,
while the shape itself still collides. Coordinates are as MuJoCo and glTF have them: ``v`` is 0 at the top of the
picture. With ``tile`` (metres) the picture repeats every so many metres, laid on each face along its own two axes and
counted from the frame ``at`` is given in, so that the boxes of one wall go on from each other; without it, it covers
each face once (a round side, once around). The projection by a face's own axes is SceneSmith's for its walls and floors
(MIT, 67cc408f), written anew here.
"""

from __future__ import annotations

import math

#: Around a round shape, and from the pole of a ball to its middle.
AROUND = 32
UP = 8


class _Skin:
    def __init__(self):
        self.points: list[tuple] = []
        self.uv: list[tuple] = []
        self.faces: list[tuple] = []

    def grid(self, columns: list[list[tuple]]) -> None:
        """Quadrilaterals between columns of (point, uv), turned outwards when the columns go around counterclockwise and
        up. A side that is one point makes a triangle."""
        first = len(self.points)
        n = len(columns[0])
        for column in columns:
            self.points += [p for p, _ in column]
            self.uv += [t for _, t in column]
        at = lambda c, r: first + c * n + r  # noqa: E731
        for c in range(len(columns) - 1):
            for r in range(n - 1):
                a, b, d, e = at(c, r), at(c + 1, r), at(c + 1, r + 1), at(c, r + 1)
                if self.points[a] != self.points[b]:
                    self.faces.append((a, b, d))
                if self.points[d] != self.points[e]:
                    self.faces.append((a, d, e))

    def disc(self, radius: float, z: float, up: bool, put) -> None:
        first = len(self.points)
        rim = [(radius * c, radius * s) for c, s, _ in _angles()[:-1]]
        for x, y in [(0.0, 0.0), *rim]:
            self.points.append((x, y, z))
            self.uv.append(put(x, y))
        for k in range(AROUND):
            a, b = first + 1 + k, first + 1 + (k + 1) % AROUND
            self.faces.append((first, a, b) if up else (first, b, a))


def _angles() -> list[tuple[float, float, float]]:
    """The cosine and the sine around, the last the first again to the bit, and the share of the way."""
    turns = [2 * math.pi * (k % AROUND) / AROUND for k in range(AROUND + 1)]
    return [(math.cos(a), math.sin(a), k / AROUND) for k, a in enumerate(turns)]


def _box(size, tile, at) -> _Skin:
    out = _Skin()
    half = [s / 2 for s in size]
    for axis in range(3):
        # The face's two axes: the vertical one, where there is one, is upright in the picture.
        i, j = {0: (1, 2), 1: (0, 2), 2: (0, 1)}[axis]
        for side in (-1, 1):
            # Seen from outside, the picture's right is this way along the first axis.
            right = side if axis != 1 else -side
            columns = []
            for a in (-right, right):
                column = []
                for b in (-1, 1):
                    p = [0.0] * 3
                    p[axis], p[i], p[j] = side * half[axis], a * half[i], b * half[j]
                    if tile is None:
                        uv = ((a * right + 1) / 2, (1 - b) / 2)
                    else:
                        uv = (right * (p[i] + at[i]) / tile, -(p[j] + at[j]) / tile)
                    column.append((tuple(p), uv))
                columns.append(column)
            out.grid(columns)
    return out


def _round(profile: list[tuple[float, float, float]], radius: float, long: float, tile) -> _Skin:  # fmt: skip
    """A surface of turning: ``profile`` is (radius, z, way along it) from below."""
    out = _Skin()
    across, up = (1.0, 1.0 / long) if tile is None else (2 * math.pi * radius / tile, 1.0 / tile)  # fmt: skip
    out.grid([
        [((r * c, r * s, z), (across * share, (long - way) * up)) for r, z, way in profile]
        for c, s, share in _angles()
    ])  # fmt: skip
    return out


def skin(geom: dict, tile: float | None = None, at=(0.0, 0.0, 0.0)) -> dict:
    """``points``, ``faces`` and ``uv`` of the surface of a geom in normal form, not of a mesh."""
    kind = geom["type"]
    if kind == "box":
        out = _box(geom["size"], tile, at)
    else:
        r = geom["radius"]
        half = geom.get("length", 0.0) / 2
        if kind == "cylinder":
            out = _round([(r, -half, 0.0), (r, half, 2 * half)], r, 2 * half, tile)
            put = (lambda x, y: ((x / r + 1) / 2, (1 - y / r) / 2)) if tile is None else (lambda x, y: (x / tile, -y / tile))  # fmt: skip
            out.disc(r, half, True, put)
            out.disc(r, -half, False, put)
        elif kind in ("sphere", "capsule"):
            quarter = [math.pi / 2 * k / UP for k in range(UP + 1)]
            low = [(r * math.sin(a), -half - r * math.cos(a), r * a) for a in quarter]
            way = r * math.pi / 2 + 2 * half
            high = [(r * math.cos(a), half + r * math.sin(a), way + r * a) for a in quarter]  # fmt: skip
            # The poles are points, whatever a cosine rounds to; a ball has its middle once.
            low[0], high[-1] = (0.0, -half - r, 0.0), (0.0, half + r, high[-1][2])
            out = _round(low + high[0 if half else 1 :], r, high[-1][2], tile)
        else:
            raise ValueError(f"no skin for a {str(kind)[:40]!r}")
    # A negative zero is the same number and would be other bytes.
    clean = lambda rows: tuple(tuple(c + 0.0 for c in row) for row in rows)  # noqa: E731  # fmt: skip
    return {"points": clean(out.points), "faces": tuple(out.faces), "uv": clean(out.uv)}
