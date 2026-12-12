# SPDX-License-Identifier: Apache-2.0
"""The route as a coordinate system: station along it, offset across it.

Planning in ``(s, d)`` rather than ``(x, y)`` is what makes the specification
expressible.  "Stay in the lane" is a bound on ``d``; "stop before the line" is
a bound on ``s``.  In Cartesian coordinates both are awkward functions of the
road's shape; here they are constants.

Everything in this module is numpy and happens once per ``drive()`` call --
the route does not depend on which plan we are considering, so resampling it
per candidate would be wasted work.  The torch side (:mod:`stl_driver.rollout`)
only ever indexes into the table this module builds.

The arc-length primitives come from ``carla_driver_interface.polyline``.  They
are already tested and already used by the runtime to lay out the route we are
handed, so reimplementing them here would risk the two disagreeing about where
the road is.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from carla_driver_interface import polyline

__all__ = ["RouteTable", "build_route_table", "distance_behind_start", "project_to_frenet"]


#: How far behind the route's start (metres) a point may lie before the table
#: is extended to cover it: closer, extending it gains nothing.
_LEVEL_M = 1e-6


@dataclass(frozen=True)
class RouteTable:
    """A route resampled onto a uniform station grid.

    Uniform spacing is the entire trick.  It reduces the differentiable
    station lookup in :mod:`stl_driver.rollout` to index arithmetic -- no
    search, no sort -- and gives an exact piecewise-linear derivative, which a
    non-uniform grid would not.
    """

    #: Station spacing, metres. Constant by construction.
    ds: float
    #: ``(M, 2)`` centreline positions in the rig frame.
    xy: np.ndarray
    #: ``(M,)`` heights, carried through but never used for distance.
    z: np.ndarray
    #: ``(M, 2)`` unit tangents.
    tangent: np.ndarray
    #: ``(M,)`` signed curvature, positive for a left turn. Read directly by
    #: the rollout rather than recovered by differentiating the path; see
    #: `build_route_table`.
    curvature: np.ndarray
    #: Station where the route as published ends, before extrapolation: its
    #: arc length, plus `route_start_m`. The table itself runs past this so
    #: that plan lookups never clamp; `stay_on_route` is what discourages
    #: planning beyond it.
    published_length_m: float
    #: Station of the route's first published point. Zero unless the table
    #: was extended behind it (`build_route_table`'s ``behind_m``), stations
    #: being counted from the table's own start.
    route_start_m: float = 0.0

    def __len__(self) -> int:
        return len(self.xy)

    @property
    def table_length_m(self) -> float:
        return float((len(self.xy) - 1) * self.ds)

    def position_at(self, station_m: float) -> np.ndarray:
        """Centreline point at one station, as ``(x, y)``. For tests and debug."""
        return self.frenet_to_xy(station_m, 0.0)

    def frenet_to_xy_many(
        self, stations: np.ndarray, offsets: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorised inverse of :func:`project_to_frenet`.

        Returns the positions and the unit route tangent at each station, the
        latter because anything predicted along the road also needs to know
        which way the road is pointing there.

        A station beyond either end of the table is extrapolated along the
        first or last segment, as the rollout's ``_lookup_centreline`` does,
        rather than clamped onto the end: a clamp would park a vehicle
        predicted past the end there, and one predicted behind the start
        beside the ego. Past an end, the tangent is held at that end's.
        """
        stations = np.asarray(stations, dtype=np.float64).ravel()
        offsets = np.asarray(offsets, dtype=np.float64).ravel()

        index = stations / self.ds
        low = np.clip(np.floor(index).astype(np.int64), 0, len(self.xy) - 2)
        # Unclamped: below 0 or above 1 on the end segments, which is the
        # extrapolation.
        weight = (index - low)[:, None]

        point = self.xy[low] * (1.0 - weight) + self.xy[low + 1] * weight
        held = np.clip(weight, 0.0, 1.0)
        tangent = self.tangent[low] * (1.0 - held) + self.tangent[low + 1] * held
        tangent = tangent / np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
        normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
        return point + offsets[:, None] * normal, tangent

    def frenet_to_xy(self, station_m: float, offset_m: float) -> np.ndarray:
        """Inverse of :func:`project_to_frenet`, for round-trip tests."""
        positions, _ = self.frenet_to_xy_many(np.array([station_m]), np.array([offset_m]))
        return positions[0]


def distance_behind_start(route_in_rig: np.ndarray, point_xy: np.ndarray) -> float:
    """How far *point_xy* lies behind the route's first point, along its first
    segment; zero when it is level with it or ahead.

    A runtime need not publish the route from where the ego is: this
    project's sends it from the rig's projection, but at the start of the road
    network, or from another publisher, it may start ahead -- the actor's
    centre, say, ``rear_axle_offset`` ahead of the rig. `build_route_table`'s
    ``behind_m`` takes this to reach back over the ego.
    """
    route = np.asarray(route_in_rig, dtype=np.float64).reshape(-1, 3)
    heading = _start_heading(route)
    if heading is None:
        return 0.0
    offset = np.asarray(point_xy, dtype=np.float64).reshape(2) - route[0, :2]
    return max(0.0, -float(np.dot(offset, heading)))


def _start_heading(route: np.ndarray) -> np.ndarray | None:
    """Unit ``(x, y)`` direction the route leaves its first point in; ``None``
    when it never moves."""
    if len(route) < 2:
        return None
    segment = route[1:, :2] - route[0, :2]
    lengths = np.linalg.norm(segment, axis=1)
    moving = np.flatnonzero(lengths > 1e-9)
    if not len(moving):
        return None
    return segment[moving[0]] / lengths[moving[0]]


def shift_route(route_in_rig: np.ndarray, offset_m: float | np.ndarray) -> np.ndarray:
    """The route moved ``offset_m`` sideways, positive to the **left**.

    Each waypoint moves along the polyline's left normal there (the tangent
    from its neighbours, central where it has two), so the shifted line keeps
    the route's shape: the route a runtime asks the ego to drive off by a
    lateral offset (``CarlaRendererData.lateral_offset_m``). ``offset_m`` is
    one offset for every waypoint, or ``(N,)``, one each (an offset kept on
    the road, `stl_driver.road`). ``z`` is kept. A route of fewer than two
    distinct points is returned as it is.
    """
    route = np.asarray(route_in_rig, dtype=np.float64)
    offsets = np.broadcast_to(np.asarray(offset_m, dtype=np.float64), (len(route),))
    if not np.any(offsets != 0.0) or len(route) < 2:
        return route
    xy = route[:, :2]
    tangent = np.empty_like(xy)
    tangent[1:-1] = xy[2:] - xy[:-2]
    tangent[0] = xy[1] - xy[0]
    tangent[-1] = xy[-1] - xy[-2]
    norm = np.linalg.norm(tangent, axis=1)
    if not np.all(norm > 0.0):
        return route
    tangent /= norm[:, None]
    left = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    shifted = route.copy()
    shifted[:, :2] = xy + offsets[:, None] * left
    return shifted


def build_route_table(
    route_in_rig: np.ndarray,
    *,
    ds: float,
    length_m: float,
    behind_m: float = 0.0,
) -> RouteTable:
    """Resample a route polyline onto a uniform station grid.

    Args:
        route_in_rig: ``(N, 3)`` route waypoints in the rig frame, as the
            runtime publishes them.
        ds: Station spacing for the resampled table.
        length_m: How far past the route's first point the table must reach.
            Should exceed anything the fastest plan could travel, so that the
            lookup in :mod:`stl_driver.rollout` never hits its clamp and loses
            gradient.
        behind_m: How far behind the route's first point the table must
            reach too -- `distance_behind_start` of the ego, so the ego
            projects onto the table rather than off its start. The
            table then starts one spacing further back than that, rounded to
            the grid, continuing the first segment's heading; its stations
            count from there, so the route's first point is at
            `RouteTable.route_start_m`.

    Raises:
        ValueError: if the route has fewer than two distinct points.
    """
    route = np.asarray(route_in_rig, dtype=np.float64).reshape(-1, 3)
    if len(route) < 2:
        raise ValueError(f"a route needs at least two points, got {len(route)}")

    arc = polyline.arc_lengths(route)
    published_length = float(arc[-1])
    if published_length < 1e-6:
        raise ValueError("route has zero length")

    # Extrapolating past the published end is required, not optional: the
    # runtime publishes an 80 m horizon and four seconds at 20 m/s is exactly
    # 80 m, so a fast plan runs off the end on an ordinary step. `polyline`
    # continues along the final segment's heading, which keeps the table
    # smooth where a clamp would put a kink -- and a kink in the table is a
    # discontinuity in the gradient.
    stations = np.arange(0.0, length_m + ds, ds)
    sampled = polyline.sample(route, arc, stations, extrapolate=True)

    # Before the start `polyline` clamps, which would put every point behind
    # the route's first one on top of it. The first segment's heading
    # continued backward, as the end is continued forward, puts an ego behind
    # the route's start on the table itself, at a station of its own. Whole
    # spacings, one more than needed, so the grid ahead is the one an
    # unextended table has and the ego has a segment behind it.
    n_back = int(np.ceil(behind_m / ds)) + 1 if behind_m > _LEVEL_M else 0
    route_start = n_back * ds
    if n_back:
        heading = _start_heading(route)
        assert heading is not None  # the route has a nonzero length
        direction = np.array([heading[0], heading[1], 0.0])
        back = -ds * np.arange(n_back, 0, -1, dtype=np.float64)
        sampled = np.concatenate([route[0] + back[:, None] * direction, sampled])

    xy = sampled[:, :2]
    z = sampled[:, 2]

    # Central differences give a tangent that is continuous across vertices,
    # unlike per-segment headings which jump at every one.
    deltas = np.gradient(xy, axis=0)
    norms = np.linalg.norm(deltas, axis=1, keepdims=True)
    tangent = deltas / np.maximum(norms, 1e-9)

    # Curvature, tabulated here rather than recovered downstream.
    #
    # The rollout used to obtain lateral acceleration by differencing the
    # planned positions twice. Those positions are read off this table, which
    # is a polyline, and a polyline carries all of its turning at the
    # vertices: whether a 0.1 s step straddles one decides whether the second
    # difference sees a corner or a straight. On a genuinely constant 25 m
    # bend at 7 m/s -- true lateral acceleration a flat 1.96 m/s^2 -- that
    # aliasing made the trace oscillate between 1.80 and 2.20 at this
    # spacing, and between 1.60 and 2.80 at 2 m. The mean was right; the peak
    # was not, and `comfort` is an `Always`, so the peak is the only part that
    # is read.
    #
    # Differentiating the heading once, here, on the uniform grid, gives a
    # curvature that is smooth in station and can be interpolated. It is
    # cheaper too -- two second differences over 2-D positions disappear.
    #
    # Second order at the two ends as well as inside (where it is the same
    # central difference). The first-order one-sided difference there, taken
    # twice, read a constant 20 m bend (0.05 /m) as 0.025 at the table's
    # first point -- the ego's -- and 0.0375 at the next, under-reporting
    # lateral acceleration over the opening metres of every plan by up to
    # half. Only for the curvature: the tangent kept above points along the
    # end segments, which is the line the table is extrapolated along past
    # its ends (`RouteTable.frenet_to_xy_many`, `project_to_frenet`). Second
    # order needs three points; a two-point table has no bend to get wrong.
    edge_order = 2 if len(xy) >= 3 else 1
    ends = np.gradient(xy, axis=0, edge_order=edge_order)
    heading = np.unwrap(np.arctan2(ends[:, 1], ends[:, 0]))
    curvature = np.gradient(heading, edge_order=edge_order) / ds

    return RouteTable(
        ds=float(ds),
        xy=np.ascontiguousarray(xy),
        z=np.ascontiguousarray(z),
        tangent=np.ascontiguousarray(tangent),
        curvature=np.ascontiguousarray(curvature),
        published_length_m=route_start + published_length,
        route_start_m=route_start,
    )


def project_to_frenet(table: RouteTable, points_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project points onto the route, returning station and signed offset.

    The offset is positive to the **left** of the direction of travel, which
    is the rig frame's ``+y``.  Getting that sign backwards is the single
    easiest mistake here and produces a policy that steers confidently the
    wrong way, so :mod:`tests.test_frenet` pins it explicitly.

    Args:
        table: the route to project onto.
        points_xy: ``(N, 2)`` points in the rig frame.

    Returns:
        ``(station, offset)``, each ``(N,)``.
    """
    points = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)

    # Nearest grid station first, then an exact projection onto the polyline
    # around it. The foot of the perpendicular lies on one of the two segments
    # that meet at the nearest vertex -- the one behind it when the point is in
    # the back half of that segment, the one ahead when it is in the front
    # half -- so both are tried and the closer foot kept. Trying only the one
    # ahead clamps every back-half point onto the vertex, an error of up to
    # ds/2 that jumps at each segment midpoint. At the first and last vertex
    # the two candidates coincide.
    deltas = points[:, None, :] - table.xy[None, :, :]
    nearest = np.argmin(np.einsum("nmk,nmk->nm", deltas, deltas), axis=1)
    last_segment = len(table.xy) - 2
    candidates = np.stack(
        [np.clip(nearest - 1, 0, last_segment), np.clip(nearest, 0, last_segment)], axis=1
    )

    base = table.xy[candidates]
    segment = table.xy[candidates + 1] - base
    segment_length_sq = np.einsum("nck,nck->nc", segment, segment)

    offset_vector = points[:, None, :] - base
    # Fraction along each segment, clamped so a point beyond a vertex projects
    # onto it rather than off the segment -- except past the table's two ends,
    # where the first and last segments are extended: a point beyond either
    # end gets a station below zero or past `table_length_m`, as
    # `RouteTable.frenet_to_xy_many` extrapolates, rather than the end's own.
    fraction = np.where(
        segment_length_sq > 1e-12,
        np.einsum("nck,nck->nc", offset_vector, segment) / np.maximum(segment_length_sq, 1e-12),
        0.0,
    )
    lowest = np.where(candidates == 0, -np.inf, 0.0)
    highest = np.where(candidates == last_segment, np.inf, 1.0)
    fraction = np.clip(fraction, lowest, highest)

    foot = base + fraction[..., None] * segment
    residual = points[:, None, :] - foot
    # Ties (a point exactly level with the vertex) go to the segment ahead,
    # which reproduces the vertex's own station either way.
    distance_sq = np.einsum("nck,nck->nc", residual, residual)
    choice = (distance_sq[:, 1] <= distance_sq[:, 0]).astype(np.int64)
    rows = np.arange(len(points))
    index = candidates[rows, choice]
    weight = fraction[rows, choice]
    residual = residual[rows, choice]

    station = (index + weight) * table.ds

    # The tangent interpolated at the foot, as `RouteTable.frenet_to_xy_many`
    # uses for the inverse; unlike a vertex tangent it does not jump when the
    # foot crosses from one segment to the next. Past an end of the table it
    # is held at that end's, as there too.
    held = np.clip(weight, 0.0, 1.0)[:, None]
    tangent = table.tangent[index] * (1.0 - held) + table.tangent[index + 1] * held
    tangent = tangent / np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    # 2-D cross product: positive when the point lies to the left of the
    # tangent, matching the rig frame's +y.
    offset = tangent[:, 0] * residual[:, 1] - tangent[:, 1] * residual[:, 0]

    return station, offset
