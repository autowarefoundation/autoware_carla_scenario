"""The polyline geometry of t4_scene.route's walk: a centreline resampled to
its stations, the distance from points to the segments of polylines, and the
unit tangents of polylines.

t4_scene.route re-exports every name here under the name it has always had
there; this module is pure numpy, so Codon checks it.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "_DISTANCE_BLOCK",
    "_STATIONS",
    "_resample",
    "_segment_distance",
    "_segment_distance_dense",
    "_unit_tangents",
]

#: Stations of a resampled centreline (T4's ``POINTS_PER_LANELET``).
_STATIONS = 20
#: Elements of one ``[points, lanelets, segments]`` block of
#: :func:`_segment_distance`: its ``[..., 2]`` float64 temporaries are about
#: 16 MB each, whatever the drive's length.
_DISTANCE_BLOCK = 1 << 20


def _resample(
    points: np.ndarray[tuple[int, int], np.dtype[np.float64]],
) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
    """*points* at :data:`_STATIONS` stations of equal arc length; a degenerate
    polyline repeats its first point."""
    # The leading 0 as an array: Codon types a list display by its first
    # element, so [[0.0], array] does not compile.
    s = np.concatenate(
        [np.array([0.0]), np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    )
    if len(points) < 2 or s[-1] <= 1e-9:
        return np.repeat(points[:1], _STATIONS, axis=0)
    at = np.linspace(0.0, s[-1], _STATIONS)
    return np.stack([np.interp(at, s, points[:, k]) for k in range(2)], axis=1)


def _segment_distance(
    points: np.ndarray[tuple[int, int], np.dtype[np.float64]],
    lines: np.ndarray[tuple[int, int, int], np.dtype[np.float64]],
    block: int = _DISTANCE_BLOCK,
) -> tuple[
    np.ndarray[tuple[int, int], np.dtype[np.float64]],
    np.ndarray[tuple[int, int], np.dtype[np.intp]],
]:
    """Distance from each of ``[R, 2]`` *points* to each of ``[L, P, 2]``
    *lines*, and the segment it falls on.  To the segments, not the stations:
    a long lanelet's stations can be tens of metres apart.

    A few points at a time, so that the temporaries stay near *block*
    ``[points, lanelets, segments]`` elements however long the route: a
    driven route has a point per metre, and its box takes in most of a map
    (#2726).  Each point's row is computed alone, so the result is the same.
    """
    rows = max(1, block // max(1, lines.shape[0] * (lines.shape[1] - 1)))
    if len(points) <= rows:
        return _segment_distance_dense(points, lines)
    parts = [
        _segment_distance_dense(points[i : i + rows], lines)
        for i in range(0, len(points), rows)
    ]
    return (
        np.concatenate([d for d, _ in parts]),
        np.concatenate([s for _, s in parts]),
    )


def _segment_distance_dense(
    points: np.ndarray[tuple[int, int], np.dtype[np.float64]],
    lines: np.ndarray[tuple[int, int, int], np.dtype[np.float64]],
) -> tuple[
    np.ndarray[tuple[int, int], np.dtype[np.float64]],
    np.ndarray[tuple[int, int], np.dtype[np.intp]],
]:
    """:func:`_segment_distance` for every point at once."""
    start, step = lines[:, :-1], np.diff(lines, axis=1)  # [L, S, 2]
    length2 = np.maximum((step**2).sum(-1), 1e-12)
    offset = points[:, None, None, :] - start[None]  # [R, L, S, 2]
    t = np.clip((offset * step[None]).sum(-1) / length2[None], 0.0, 1.0)
    gap = np.linalg.norm(offset - t[..., None] * step[None], axis=-1)  # [R, L, S]
    segment = gap.argmin(axis=-1)
    return np.take_along_axis(gap, segment[..., None], axis=-1)[..., 0], segment


def _unit_tangents(
    lines: np.ndarray[tuple[int, int], np.dtype[np.float64]],
) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
    """Unit tangents of ``[..., P, 2]`` polylines, by central differences."""
    tangent = np.gradient(lines, axis=-2)
    return tangent / np.maximum(np.linalg.norm(tangent, axis=-1, keepdims=True), 1e-9)
