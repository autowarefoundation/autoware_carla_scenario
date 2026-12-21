"""Stop line pose computation from Lanelet2 map data."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from ..utils.stop_line import get_stop_line_linestrings as _linestrings_of
from .map_manager import MapManager
from .poses import Lanelet2Pose

if TYPE_CHECKING:
    from lanelet2.core import ConstLanelet, ConstLineString3d

    from ..route.stop_index import StopLineRecord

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


def _records_from(lanelet_id: int, depth: int) -> list[StopLineRecord]:
    """The loaded map's stop-line index's lines on *lanelet_id*, else on the
    first step of its successors that has any, up to *depth* steps on
    (:meth:`~..route.stop_index.StopLineIndex.steps_from`).

    Raises:
        ValueError: If *depth* is negative, or the lanelet ID is not found in
            the map.
    """
    if depth < 0:
        raise ValueError(f"Stop line search depth must not be negative, got {depth}")
    mm = MapManager.get_instance()
    if not mm.lanelet_map.laneletLayer.exists(int(lanelet_id)):
        raise ValueError(f"Lanelet ID {lanelet_id} not found in map")
    # A Lanelet, held as the routing graph's ConstLanelets are.
    lanelet: ConstLanelet = mm.lanelet_map.laneletLayer[int(lanelet_id)]
    return mm.features.stop_lines.steps_from(lanelet, depth)


def get_stop_line_linestrings_with_following(
    lanelet_id: int, depth: int = 1
) -> list[tuple[int, ConstLineString3d]]:
    """Return stop lines for *lanelet_id* and its successors in the loaded map,
    up to *depth* steps of successors, as ``(lanelet_id, linestring)`` pairs.

    The lines :func:`get_stop_line_poses_with_following` places, each with
    the lanelet it lies across: the loaded map's stop-line index's (#3776).

    Requires :class:`MapManager` to be initialised.

    Raises:
        ValueError: If *depth* is negative, or the lanelet ID is not found in
            the map.
    """
    layer = MapManager.get_instance().lanelet_map.lineStringLayer
    return [
        (record.lanelet_id, layer[record.line_id])
        for record in _records_from(lanelet_id, depth)
    ]


def get_stop_line_poses(lanelet_id: int) -> list[Lanelet2Pose]:
    """Return Lanelet2Pose list for stop lines lying across the given lanelet.

    :func:`get_stop_line_poses_with_following` of the lanelet alone
    (``depth=0``): the stop lines a vehicle stops at lying across it, as the
    loaded map's stop-line index has them.

    Requires :class:`MapManager` to be initialised.

    Args:
        lanelet_id: The Lanelet2 lanelet ID to search for stop lines.

    Returns:
        List of :class:`Lanelet2Pose` for each stop line found.
        Empty list if no stop line lies across the lanelet.

    Raises:
        ValueError: If the lanelet ID is not found in the map.
    """
    return get_stop_line_poses_with_following(lanelet_id, 0)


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
    return [
        Lanelet2Pose(lanelet_id=record.lanelet_id, s=record.s, t=0.0)
        for record in _records_from(lanelet_id, depth)
    ]
