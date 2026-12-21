"""Plan-view polyline measurements: arc length, segment headings, and the
foot of the perpendicular from a point.

What a lanelet's centreline and an OpenDRIVE road's reference line are both
measured with (:mod:`..coordinate.transform`,
:mod:`..maps.road_network`), so that a point reads the same ``s``, ``t`` and
heading whichever of the two frames asks.  Pure numpy; nothing here knows
about maps.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

__all__ = [
    "arc_lengths_2d",
    "foot_on_polyline",
    "foot_on_segments",
    "segment_heading",
]


def arc_lengths_2d(points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Cumulative arc lengths along a 2D polyline (shape N×2)."""
    deltas = np.diff(points, axis=0)
    seg_lengths = np.linalg.norm(deltas, axis=1)
    arc_lengths = np.zeros(len(points))
    arc_lengths[1:] = np.cumsum(seg_lengths)
    return arc_lengths


def segment_heading(
    xs: npt.NDArray[np.float64],
    ys: npt.NDArray[np.float64],
    idx: int,
) -> float:
    """The direction (rad) of segment *idx* of the polyline ``(xs, ys)``,
    clamped to its segments.

    A segment of zero length -- a repeated point, which a centreline often
    ends on -- has no direction: the last one of non-zero length before it is
    read instead, else the first after it (#2545, as
    :func:`~autoware_carla_scenario.trajectory.relative_lane._heading_at` does
    since #2367), else 0 (a polyline of one distinct point).  Read off the
    repeated point itself, the heading was ``atan2(0, 0)``: East, whichever
    way the polyline ran.
    """
    count = len(xs) - 1
    if count < 1:
        return 0.0
    idx = max(0, min(idx, count - 1))
    for i in range(idx, -1, -1):
        dx = float(xs[i + 1] - xs[i])
        dy = float(ys[i + 1] - ys[i])
        if dx != 0.0 or dy != 0.0:
            return math.atan2(dy, dx)
    for i in range(idx + 1, count):
        dx = float(xs[i + 1] - xs[i])
        dy = float(ys[i + 1] - ys[i])
        if dx != 0.0 or dy != 0.0:
            return math.atan2(dy, dx)
    return 0.0


def foot_on_polyline(
    xy: npt.NDArray[np.float64],
    arc_lengths: npt.NDArray[np.float64],
    x: float,
    y: float,
) -> tuple[int, float, float, float, float]:
    """Project (x, y) onto the plan-view polyline *xy* (N x 2), whose
    cumulative arc lengths are *arc_lengths* (:func:`arc_lengths_2d`).

    The foot of the perpendicular on every segment at once, clamped to the
    segment, the nearest winning; a foot exactly on an interior vertex belongs
    to the segment that starts there.  Zero-length segments are skipped; a
    polyline of one distinct point reads ``s = 0``, heading 0 and ``t`` the
    offset north of it.

    Returns ``(segment, dist, s, heading, t)``: the index of the vertex the
    foot's segment starts at, the distance to the foot, the arc length there,
    the segment's direction (rad) and the signed offset from its line
    (positive = left).
    """
    deltas = np.diff(xy, axis=0)
    return foot_on_segments(
        xy, arc_lengths, deltas, np.linalg.norm(deltas, axis=1), x, y
    )


def foot_on_segments(
    xy: npt.NDArray[np.float64],
    arc_lengths: npt.NDArray[np.float64],
    deltas: npt.NDArray[np.float64],
    lengths: npt.NDArray[np.float64],
    x: float,
    y: float,
) -> tuple[int, float, float, float, float]:
    """:func:`foot_on_polyline`, given the polyline's segment vectors
    (``np.diff(xy, axis=0)``) and their lengths, for a caller that keeps
    them."""
    point = np.array([x, y], dtype=np.float64)
    has_length = lengths > 0.0
    if not has_length.any():
        # One distinct point: no direction to measure along.
        gap = float(np.linalg.norm(point - xy[0]))
        return 0, gap, 0.0, 0.0, float(point[1] - xy[0, 1])

    offsets = point - xy[:-1]
    # Fraction of each segment at the foot of the perpendicular, clamped.
    # (Row-wise dot products written out.)
    dot = offsets[:, 0] * deltas[:, 0] + offsets[:, 1] * deltas[:, 1]
    u = np.clip(dot / np.where(has_length, lengths**2, 1.0), 0.0, 1.0)
    gap_x = offsets[:, 0] - u * deltas[:, 0]
    gap_y = offsets[:, 1] - u * deltas[:, 1]
    # A segment of zero length has no foot.
    dists = np.where(has_length, gap_x * gap_x + gap_y * gap_y, np.inf)
    idx = int(np.argmin(dists))
    if float(u[idx]) == 1.0:
        # The foot is the end vertex, which the next segment of any length
        # starts at: it is at least as near there, and a vertex belongs to
        # the segment it starts.
        following = idx + 1
        while following < len(lengths) and float(lengths[following]) == 0.0:
            following += 1
        if following < len(lengths):
            idx = following

    dx, dy = float(deltas[idx, 0]), float(deltas[idx, 1])
    length = float(lengths[idx])
    s = float(arc_lengths[idx] + u[idx] * length)
    # 2D cross product of the unit direction with the offset: positive = left.
    ox, oy = float(offsets[idx, 0]), float(offsets[idx, 1])
    t = (dx * oy - dy * ox) / length
    return idx, math.sqrt(float(dists[idx])), s, math.atan2(dy, dx), t
