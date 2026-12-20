"""Stop line pose computation from Lanelet2 map data."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import lanelet2

from ..utils.stop_line import (
    _StopLineSearch,
    get_stop_line_linestrings as _linestrings_of,
)
from .map_manager import MapManager
from .poses import Lanelet2Pose

if TYPE_CHECKING:
    from lanelet2.core import ConstLanelet, ConstLineString3d

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# The ambient map
#
# `utils.stop_line` reads whatever map it is given, which is what keeps it
# underneath this package rather than on top of it. Supplying the map a run
# happens to have loaded is this module's job, because `MapManager` is this
# package's singleton.
# ---------------------------------------------------------------------------


def get_stop_line_linestrings(lanelet_id: int) -> list[ConstLineString3d]:
    """Return stop line linestrings for *lanelet_id* in the loaded map.

    Requires :class:`MapManager` to be initialised.  Pass a map explicitly to
    :func:`..utils.stop_line.get_stop_line_linestrings` to avoid that.

    Raises:
        ValueError: If the lanelet ID is not found in the map.
    """
    return _linestrings_of(MapManager.get_instance().lanelet_map, lanelet_id)


def get_stop_line_linestrings_with_following(
    lanelet_id: int, depth: int = 1
) -> list[tuple[int, ConstLineString3d]]:
    """Return stop lines for *lanelet_id* and its successors in the loaded map,
    up to *depth* steps of successors.

    Successors are found in the :attr:`MapManager.routing_graph` (by German
    traffic rules, for a vehicle, as one built for the call would be), which
    is built once for the run rather than on every call -- and only when
    they are searched: a lanelet with a stop line of its own, one not in the
    map, or a *depth* of ``0`` never asks for it.

    Requires :class:`MapManager` to be initialised.

    Raises:
        ValueError: If *depth* is negative, or the lanelet ID is not found in
            the map.
    """
    mm = MapManager.get_instance()
    # The search's first half reads the lanelet's own stop lines; only the
    # second, for its successors, needs the graph (some 40 s on a city map),
    # so it is fetched only then (#2509).
    search = _StopLineSearch(mm.lanelet_map, lanelet_id, depth)
    if not search.needs_routing_graph():
        return search.own
    return search.following(mm.routing_graph)


def _linestring_to_pose(ls: ConstLineString3d, lanelet_id: int) -> Lanelet2Pose | None:
    """Project a linestring centroid onto a lanelet centerline."""
    mm = MapManager.get_instance()
    lanelet = mm.lanelet_map.laneletLayer[lanelet_id]

    points = list(ls)
    if not points:
        return None

    cx = sum(p.x for p in points) / len(points)
    cy = sum(p.y for p in points) / len(points)

    pt = lanelet2.core.BasicPoint2d(cx, cy)
    centerline_2d = lanelet2.geometry.to2D(lanelet.centerline)
    arc = lanelet2.geometry.toArcCoordinates(centerline_2d, pt)

    return Lanelet2Pose(lanelet_id=lanelet_id, s=arc.length, t=0.0)


def get_stop_line_poses(lanelet_id: int) -> list[Lanelet2Pose]:
    """Return Lanelet2Pose list for stop lines associated with the given lanelet.

    Uses :func:`~autoware_carla_scenario.utils.stop_line.get_stop_line_linestrings`
    to find stop line linestrings, then converts each centroid to a
    :class:`Lanelet2Pose` via arc-length projection.

    Requires :class:`MapManager` to be initialised.

    Args:
        lanelet_id: The Lanelet2 lanelet ID to search for stop lines.

    Returns:
        List of :class:`Lanelet2Pose` for each unique stop line found.
        Empty list if no stop lines are associated with the lanelet.

    Raises:
        ValueError: If the lanelet ID is not found in the map.
    """
    linestrings = get_stop_line_linestrings(lanelet_id)
    if not linestrings:
        return []

    poses: list[Lanelet2Pose] = []
    for ls in linestrings:
        pose = _linestring_to_pose(ls, lanelet_id)
        if pose is not None:
            poses.append(pose)

    return poses


def get_stop_line_poses_with_following(
    lanelet_id: int, depth: int = 1
) -> list[Lanelet2Pose]:
    """Return stop line poses searching the lanelet and its successors.

    The stop lines a vehicle stops at (a traffic light's, a stop sign's, a
    road marking's) lying across the lanelet, else across the first step of
    its following lanelets that has any, up to *depth* steps, as the loaded
    map's stop-line index has them
    (:meth:`~..route.stop_index.StopLineIndex.steps_from`, #3776): each on the
    lanelet it lies across, where its middle projects.  A junction's own
    lines, past its entry, are none.

    Args:
        lanelet_id: The starting Lanelet2 lanelet ID.
        depth: How many steps of successors to search, ``0`` or more.

    Returns:
        List of :class:`Lanelet2Pose` for each unique stop line found.
        Empty list if no stop lines are found.

    Raises:
        ValueError: If *depth* is negative, or the lanelet ID is not found in
            the map.
    """
    if depth < 0:
        raise ValueError(f"Stop line search depth must not be negative, got {depth}")
    mm = MapManager.get_instance()
    if not mm.lanelet_map.laneletLayer.exists(int(lanelet_id)):
        raise ValueError(f"Lanelet ID {lanelet_id} not found in map")
    features = mm.features
    # A Lanelet, held as the routing graph's ConstLanelets are.
    lanelet: ConstLanelet = mm.lanelet_map.laneletLayer[int(lanelet_id)]
    records = features.stop_lines.steps_from(lanelet, depth)
    return [
        Lanelet2Pose(lanelet_id=record.lanelet_id, s=record.s, t=0.0)
        for record in records
    ]
