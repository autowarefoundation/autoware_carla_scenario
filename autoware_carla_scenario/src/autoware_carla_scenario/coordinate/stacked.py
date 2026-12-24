"""Which of the lanelets under a pose it is on: one rule for every caller.

Where lanelets overlap in plan view a pose is "on" several of them at once:
lanelets that overlap on one level -- a junction's, or two that meet at a
seam -- and lanelets stacked over one another -- an overpass and the road
beneath it, metres apart.  :func:`choose_lanelet` tells them apart the same
way wherever a pose is resolved to a lanelet (:func:`.transform.to_lanelet2`,
:func:`~autoware_carla_scenario.trajectory.relative_lane.reference_lane_pose`):

1. the pose's elevation picks the level -- only the lanelets whose surface
   at the pose (the centreline's height interpolated at the pose's arc
   position, not the lanelet's mean height) is within
   :data:`STACKED_HEIGHT_TOLERANCE_M` of the nearest one stay;
2. of those, the one whose direction is nearest the pose's heading wins;
3. then the one nearest the pose's elevation, then the lowest id.

Elevation first because a deck and the road under it often run nearly
parallel: ranked by heading first, a hundredth of a radian between them
decides, and the pose lands on the wrong level (#2221).

Which lanelets are weighed is one rule too (:func:`lanelets_at`): those
nearest in plan view -- every one within :data:`STACKED_REACH_M` where more
than :data:`STACKED_CANDIDATES` are that near (#2909) -- and, when none of
them is at the pose's level, the nearest at it within
:data:`STACKED_REACH_M` (#2678, #4124).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Callable, TypeVar

# autoware_lanelet2_extension_python must be imported before lanelet2.
from autoware_lanelet2_extension_python.projection import MGRSProjector as _  # noqa: F401
import lanelet2.core
import lanelet2.geometry

if TYPE_CHECKING:
    from lanelet2.core import Lanelet, LaneletLayer

__all__ = [
    "STACKED_CANDIDATES",
    "STACKED_HEIGHT_TOLERANCE_M",
    "STACKED_REACH_M",
    "choose_lanelet",
    "height_at",
    "lanelets_at",
]

#: How much farther (m) from a point's elevation than the nearest lanelet
#: surface over or under it a lanelet's surface may be and still hold the
#: point.  Lanelets that overlap on one level -- a junction's -- all hold it;
#: of lanelets stacked over one another -- an overpass and the road beneath
#: it, metres apart -- only the one at the point's level does.
STACKED_HEIGHT_TOLERANCE_M = 1.0

#: How many lanelets nearest in plan view are weighed against the pose's
#: elevation, to tell stacked lanelets apart; where all of them are within
#: :data:`STACKED_REACH_M` of the nearest, every lanelet within that reach is
#: read (#2909).
STACKED_CANDIDATES = 8

#: How much farther (m) in plan view than the nearest lanelet or road a
#: lanelet or road at the pose's level may be and still be read before one
#: off it (#2678).  Height decides first among stacked roads: a pose on a
#: deck, just past its lanelet's bound, lies inside the outline of the road
#: metres below -- nearer in plan -- yet is on the deck.  Bounded, so that a
#: pose whose elevation is off is never read on a road some way off that
#: happens to be at that height.
STACKED_REACH_M = 2.0

#: How much farther (m) in plan view than the nearest lanelet another may be
#: and still be as near: lanelets that overlap in a junction, or meet at a
#: seam, are all at distance 0.
_SEAM_TOLERANCE_M = 1e-3

#: What a caller measures of a lanelet besides its ``dz``.
_Measured = TypeVar("_Measured")


def _by_distance(result: tuple[float, Lanelet]) -> float:
    """The sort key of a ``(distance, lanelet)`` result: its distance."""
    return result[0]


def lanelets_at(
    layer: LaneletLayer,
    x: float,
    y: float,
    measure: Callable[[Lanelet], tuple[float, _Measured]],
) -> list[tuple[float, Lanelet, _Measured]]:
    """``(dz, lanelet, measured)`` of each lanelet a pose at ``(x, y)`` may be
    on, for :func:`choose_lanelet` to choose among.

    Args:
        layer: The map's lanelet layer.
        x, y: The pose in the Lanelet2 map frame (m).
        measure: ``(dz, measured)`` of a lanelet: how far (m) the pose's
            elevation is from the lanelet's surface at the pose (``0`` when
            the elevation is not known), and whatever else the caller reads
            of it there (its ``s``, ``t``, direction).  Each caller projects
            the pose its own way (``height_at``'s note, #2545).

    The lanelets nearest in plan view -- read from every one within
    :data:`STACKED_REACH_M` where all :data:`STACKED_CANDIDATES` nearest are
    that near, as in a large junction (#2909) -- and, when none of them is at the
    pose's level, the nearest at it no more than :data:`STACKED_REACH_M`
    farther, with those as near as that one: a pose on a deck just past its
    lanelet's bound, over the road beneath it (#2678).  Empty when the layer
    has no lanelets.
    """
    query = lanelet2.core.BasicPoint2d(x, y)
    results = lanelet2.geometry.findNearest(layer, query, STACKED_CANDIDATES)
    if not results:
        return []
    if (
        len(results) == STACKED_CANDIDATES
        and results[-1][0] <= results[0][0] + STACKED_REACH_M
    ):
        # More lanelets than that may be as near -- a junction's, all at
        # distance 0 -- and which of them come back is arbitrary: the one the
        # pose's heading picks may not (#2909).  Read every one within reach.
        results = lanelet2.geometry.findWithin2d(
            layer, query, results[0][0] + STACKED_REACH_M
        )
        results.sort(key=_by_distance)
    nearest = results[0][0]
    # (distance, dz, lanelet, measured) of the lanelets nearest in plan view,
    # then of those a little farther (see below).
    measured: list[tuple[float, float, Lanelet, _Measured]] = []
    in_nearest = 0
    lowest = math.inf
    for distance, candidate in results:
        in_plan = distance <= nearest + _SEAM_TOLERANCE_M
        # Height first (#2678): while none of the nearest is at the pose's
        # level, a lanelet a little farther in plan that is wins -- a pose on
        # a deck just past its lanelet's bound, over the road beneath it.  On
        # the nearest one's level, nothing farther is measured.
        if not in_plan and (
            lowest <= STACKED_HEIGHT_TOLERANCE_M or distance > nearest + STACKED_REACH_M
        ):
            break
        dz, extra = measure(candidate)
        measured.append((distance, dz, candidate, extra))
        if in_plan:
            in_nearest += 1
            lowest = min(lowest, dz)
    pool = measured[:in_nearest]
    farther = measured[in_nearest:]
    if farther:
        farther_lowest = min(m[1] for m in farther)
        if farther_lowest + STACKED_HEIGHT_TOLERANCE_M < lowest:
            # The nearest are all off the pose's level: read the nearest of
            # those at it, and those as near as it.
            level = farther_lowest + STACKED_HEIGHT_TOLERANCE_M
            at_level = [m for m in farther if m[1] <= level]
            nearest_at_level = min(m[0] for m in at_level)
            pool = [m for m in at_level if m[0] <= nearest_at_level + _SEAM_TOLERANCE_M]
    return [(dz, candidate, extra) for _distance, dz, candidate, extra in pool]


def choose_lanelet(candidates: list[tuple[float, float, int]]) -> int:
    """The index in *candidates* of the lanelet a pose is on.

    Args:
        candidates: ``(dz, turn, lanelet_id)`` of each lanelet the pose is on
            in plan view: how far (m) the pose's elevation is from the
            lanelet's surface at the pose, and the absolute angle (rad)
            between the pose's heading and the lanelet's direction there.
            Pass ``dz = 0`` for every candidate when the elevation is not
            known; heading alone then decides.

    Of the candidates on the pose's level -- ``dz`` within
    :data:`STACKED_HEIGHT_TOLERANCE_M` of the smallest -- the one with the
    smallest ``turn`` wins, then the smallest ``dz``, then the lowest id.

    Raises:
        ValueError: If there are no candidates.
    """
    if not candidates:
        raise ValueError("no lanelet to choose from")
    lowest = min(dz for dz, _turn, _id in candidates)
    best = -1
    for index, (dz, turn, lanelet_id) in enumerate(candidates):
        if dz > lowest + STACKED_HEIGHT_TOLERANCE_M:
            continue
        if best < 0:
            best = index
            continue
        best_dz, best_turn, best_id = candidates[best]
        if (turn, dz, lanelet_id) < (best_turn, best_dz, best_id):
            best = index
    return best


def height_at(points: list[tuple[float, float, float]], s: float) -> float:
    """The height of the polyline *points* at plan-view arc length *s*.

    Linear between vertices; clamped to the first and last vertex.
    """
    # Centreline interpolation is written four times, on purpose (#2545):
    # here, ``trajectory.relative_lane._point_at`` (the same walk in plan view,
    # 2D points), ``transform._interpolate_at_s`` (numpy's ``interp``) and
    # ``walk_graph._Walkable.at`` (precomputed ``s``).  Their floating-point
    # results differ by an ulp or so, and at the ends (``s <= 0``, NaN), so
    # sharing one would move every pose they give.
    if len(points) == 1 or s <= 0.0:
        return points[0][2]
    travelled = 0.0
    for index in range(len(points) - 1):
        x0, y0, z0 = points[index]
        x1, y1, z1 = points[index + 1]
        span = math.hypot(x1 - x0, y1 - y0)
        if span > 0.0 and travelled + span >= s:
            return z0 + (s - travelled) / span * (z1 - z0)
        travelled += span
    return points[-1][2]
