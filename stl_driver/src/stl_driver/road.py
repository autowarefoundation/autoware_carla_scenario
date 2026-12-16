# SPDX-License-Identifier: Apache-2.0
"""Keeping a requested lateral offset on the road.

The runtime may ask the ego to drive off its route by a lateral offset
(``CarlaRendererData.lateral_offset_m``), as Autoware takes a side shift.
Autoware shifts only within its drivable area, and so does this policy when
it has the map (``ctx.map``): at each route waypoint the offset is cut back to
what keeps the vehicle's side ``road_edge_margin_m`` inside the road there,
the road being every lanelet a vehicle drives on, whichever way it runs
(``MapFiles.drivable_extent``). A drift towards the oncoming lane is still a
drift on the road; one towards a road edge, a bicycle lane or a walkway stops
short of it.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from carla_driver_interface.geometry import Pose

__all__ = ["RoadMap", "offsets_on_road"]


class RoadMap(Protocol):
    """What :func:`offsets_on_road` asks of a map (``MapFiles`` answers it)."""

    def drivable_extent(
        self, points: np.ndarray, headings: np.ndarray, reach_m: float = ...
    ) -> tuple[np.ndarray, np.ndarray]: ...


def _headings(route_xy: np.ndarray) -> np.ndarray:
    """Each waypoint's heading along the polyline (central where it can be)."""
    tangent = np.empty_like(route_xy)
    tangent[1:-1] = route_xy[2:] - route_xy[:-2]
    tangent[0] = route_xy[1] - route_xy[0]
    tangent[-1] = route_xy[-1] - route_xy[-2]
    return np.arctan2(tangent[:, 1], tangent[:, 0])


def offsets_on_road(
    route_in_rig: np.ndarray,
    anchor: Pose,
    offset_m: float | np.ndarray,
    road: RoadMap,
    *,
    half_width_m: float,
    margin_m: float,
    reach_m: float = 20.0,
) -> np.ndarray:
    """The lateral offset at each waypoint of the route, kept on the road.

    Args:
        route_in_rig: ``(N, 3)`` route waypoints in the rig frame, as published
            (not yet shifted).
        anchor: The rig's pose in the ``local`` frame, the map's
            (``session.latest_pose()``).
        offset_m: The offset asked for, positive to the left: one for every
            waypoint, or ``(N,)``, one each.
        road: The map (``ctx.map``).
        half_width_m: Half the vehicle's width.
        margin_m: How far inside the road edge its side keeps.
        reach_m: How far either side the road is looked for.

    Returns:
        ``(N,)`` offsets: ``offset_m`` where the road leaves room for it, else
        as far as the room goes, never past the route itself. Where the route
        is on no road the map knows, the offset is as asked.
    """
    route = np.asarray(route_in_rig, dtype=np.float64)
    asked = np.broadcast_to(np.asarray(offset_m, dtype=np.float64), (len(route),)).copy()
    if not np.any(asked != 0.0) or len(route) < 2:
        return asked
    xy = route[:, :2]
    points_local = anchor.transform_points(route)[:, :2]
    headings_local = _headings(xy) + anchor.yaw
    left, right = road.drivable_extent(points_local, headings_local, reach_m)
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    room = half_width_m + margin_m
    upper = np.maximum(left - room, 0.0)
    lower = np.minimum(-(right - room), 0.0)
    kept = np.clip(asked, lower, upper)
    # A waypoint on no road (both extents 0) is the map not knowing, not a
    # road with no room: drive the offset there as asked.
    unknown = (left <= 0.0) & (right <= 0.0)
    return np.where(unknown, asked, kept)
