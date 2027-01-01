"""How far across a lane one entity stands from another.

The lateral half of OpenSCENARIO's ``coordinateSystem: lane``, whose
longitudinal half is :mod:`.lane_distance`.  The source's lane is followed
both ways along the Lanelet2 map's routing graph, without a lane change, and
the target is measured against it where it stands beside it: the difference
of the two offsets from the lane's centreline.  On a bend that is how far
across the road the two are, which an offset across the source's heading is
not once they are some way apart along it.

An OpenDRIVE road's ``t`` would not do: it is from the road's reference line,
which another road's need not continue.
"""

from __future__ import annotations

import heapq
import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from .map_manager import MapManager
from .poses import CarlaWorldPose
from .stacked import STACKED_HEIGHT_TOLERANCE_M
from .transform import (
    _carla_to_lanelet2_frame,
    _interpolate_at_s,
    _project_with_height,
    lanelet_length,
    to_lanelet2,
)

if TYPE_CHECKING:
    import lanelet2

__all__ = ["LaneLateral", "lane_lateral"]

logger = logging.getLogger(__name__)

#: How far past the entities' straight separation their lane is followed (m),
#: and by what factor of it: a lane that bends between them is longer.
_MARGIN_M = 50.0
_WINDING = 1.5

#: The farthest a lane is followed (m), as :mod:`.lane_distance`'s chains are.
_MAX_REACH_M = 200.0

#: How far past the lane's end (m) a target is still beside it: where two
#: lanelets meet at an angle, a point outside the bend is past both.
_PAST_END_M = 1.0

_warned_without_map = False


@dataclass(frozen=True)
class LaneLateral:
    """Where a target is across a source's lane.

    Attributes:
        offset: How far to the left of the source the target is across the
            lane, in its direction of travel (m); negative to the right.
        source_yaw: The lane's heading beside the source, in CARLA's frame
            (degrees).
        target_yaw: The lane's heading beside the target.
    """

    offset: float
    source_yaw: float
    target_yaw: float


def lane_lateral(
    source: CarlaWorldPose, target: CarlaWorldPose
) -> Optional[LaneLateral]:
    """Where *target* is across the lane *source* is on.

    The lane is the source's lanelet and those before and after it, every
    branch of a fork included; the target is measured against the one it is
    nearest.  So a target in the next lane is a lane's width away, whatever
    the road does between the two, and one on a road that crosses the lane is
    as far away as it stands from it.

    Returns:
        The offset, or ``None`` when there is none to measure: no map is
        loaded (logged once), the lane does not reach beside the target
        within 200 m, or the target is over or under it on another level.
    """
    global _warned_without_map

    try:
        here = to_lanelet2(source)
        mm = MapManager.get_instance()
        graph = mm.routing_graph
        z_offset = mm.z_offset
    except RuntimeError:
        if not _warned_without_map:
            _warned_without_map = True
            logger.warning(
                "A lateral lane-coordinate distance needs a loaded map and "
                "none is initialized, so the condition cannot measure and "
                "will never fire. Load a map, or ask for the entity "
                "coordinate system."
            )
        return None
    except ValueError:
        logger.debug("lateral lane distance: the source is on no lanelet")
        return None

    lanelet = mm.lanelet_map.laneletLayer[here.lanelet_id]
    sx, sy, _ = _carla_to_lanelet2_frame(source)
    tx, ty, _ = _carla_to_lanelet2_frame(target)
    apart = math.hypot(tx - sx, ty - sy)
    reach = min(_MAX_REACH_M, _WINDING * apart + _MARGIN_M)

    source_dz, _s, _t, source_heading = _project_with_height(
        lanelet, sx, sy, source.z + z_offset
    )
    best: Optional[tuple[float, float, float, float]] = None
    for candidate in _lane(graph, lanelet, here.s, reach):
        dz, s, t, heading = _project_with_height(candidate, tx, ty, target.z + z_offset)
        foot = _interpolate_at_s([(p.x, p.y, p.z) for p in candidate.centerline], s)
        distance = math.hypot(tx - foot[0], ty - foot[1])
        if best is None or distance < best[0]:
            best = (distance, t, heading, dz)
    assert best is not None  # noqa: S101 -- the source's own lanelet is one
    distance, t, heading, dz = best
    past = math.sqrt(max(0.0, distance * distance - t * t))
    if past > max(_PAST_END_M, 0.5 * abs(t)):
        return None
    # Against the source's own, so that a map drawn off CARLA's height reads
    # as one that is not.
    if dz - source_dz > STACKED_HEIGHT_TOLERANCE_M:
        return None
    return LaneLateral(
        offset=t - here.t,
        source_yaw=-math.degrees(source_heading),
        target_yaw=-math.degrees(heading),
    )


def _lane(
    graph: "lanelet2.routing.RoutingGraph",
    start: "lanelet2.core.Lanelet",
    s: float,
    reach: float,
) -> "list[lanelet2.core.Lanelet]":
    """*start* and the lanelets before and after it that begin within *reach*
    metres along the lane of *s* on it, by the shortest way to each."""
    found: "dict[int, lanelet2.core.Lanelet]" = {int(start.id): start}
    for forward in (True, False):
        step = graph.following if forward else graph.previous
        first = int(start.id)
        # Nearest first, so each lanelet is stepped from once.
        frontier = [(lanelet_length(first) - s if forward else s, first)]
        done: set[int] = set()
        while frontier:
            along, key = heapq.heappop(frontier)
            if key in done or along >= reach:
                continue
            done.add(key)
            for other in step(found[key], False):
                then = int(other.id)
                found.setdefault(then, other)
                if then not in done:
                    heapq.heappush(frontier, (along + lanelet_length(then), then))
    return list(found.values())
