"""Distances along the route an entity has been assigned.

OpenSCENARIO measures a distance in the ``lane`` coordinate system along a
chain of lane centre lines between where the two entities project onto it,
and only "when the path between start and target positions forms an
unambiguous chain" (ASAM OpenSCENARIO XML 1.3/1.4, 6.4 "Distances"); where
the road network offers several, the chain is the *helping route*, and its
``routingAlgorithm: assignedRoute`` "use[s] the route which has already been
assigned to the entity at the start position at the point in time when the
distance shall be calculated".

That is the question :mod:`.lane_distance` cannot settle on its own inside a
junction: the connecting lanes overlap there, so a point alone does not say
which of them a vehicle is driving, and an entity on a lane that crosses the
source's -- a car creeping into a turn across an oncoming one -- is on no
chain of lanes from the source at all.  The route a road user was given
does say: it is the way the entity is going.  So a lane-frame condition
measured *from* an entity with an assigned route measures along that route
(:func:`along_assigned_route`): both entities are projected onto it, the
distance along it is the difference of their arc lengths, and across it the
difference of their offsets from it, left positive.  Where the source has
no route, or the target is past either end of it, the lane chain answers as
before.

**Assigned.**  A trajectory run (``routing`` in ``follow`` or ``position``
mode, a lane change, ...) assigns its path to the entity it moves as the run
begins; a ``routing`` run in ``driver`` mode, the path its driver was given
and is paced along (:class:`~..actions.routing.RoutingAction`).  A route
given to a driver unpaced is its driver's own and known to no one here, so
there is none.  The path is the entity's until another is assigned or the
action that assigned it is closed or reset, and only for the actor it was
assigned to: an entity spawned again under the same role has not been given
it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from .lane_distance import _ABREAST_OVERSHOOT_M, _MAX_CHAIN_METRES, _MIN_STRETCH

if TYPE_CHECKING:
    from ..trajectory.model import ResolvedTrajectory

__all__ = [
    "AlongRoute",
    "RoutePlace",
    "along_assigned_route",
    "assign_route",
    "assigned_route",
    "clear_assigned_routes",
    "release_route",
]

#: How far along the route, either way from the source, the target is looked
#: for (m): as far as the lane chain reaches.
_REACH_M = _MAX_CHAIN_METRES

#: How far past either end of an open route, along it, an entity may be and
#: still be read against it (m), as past either end of a lane.
_OVERSHOOT_M = _ABREAST_OVERSHOOT_M

_NEAR_ZERO = 1e-9


@dataclass(frozen=True)
class _Assigned:
    actor_id: int
    path: "ResolvedTrajectory"
    owner: object


#: Role name -> the route assigned to it.
_ROUTES: "dict[str, _Assigned]" = {}


def assign_route(
    role_name: str, actor_id: int, path: "ResolvedTrajectory", owner: object
) -> None:
    """Assign *path* (CARLA world coordinates) to the entity *role_name*,
    whose actor is *actor_id*, by *owner* (the action moving it along it)."""
    _ROUTES[str(role_name)] = _Assigned(int(actor_id), path, owner)


def release_route(role_name: str, owner: object) -> None:
    """Forget the route *owner* assigned to *role_name*; one another action
    assigned since is kept."""
    found = _ROUTES.get(str(role_name))
    if found is not None and found.owner is owner:
        del _ROUTES[str(role_name)]


def clear_assigned_routes() -> None:
    """Forget every assigned route (a scenario's start)."""
    _ROUTES.clear()


def assigned_route(
    role_name: str, actor_id: Optional[int]
) -> "Optional[ResolvedTrajectory]":
    """The route assigned to *role_name*'s actor *actor_id*, or ``None``."""
    found = _ROUTES.get(str(role_name))
    if found is None or actor_id is None or found.actor_id != int(actor_id):
        return None
    return found.path


@dataclass(frozen=True)
class RoutePlace:
    """Where a point is on a route.

    Attributes:
        s: How far along the route its foot is (m).
        offset: How far left of the route it is there (m; negative right).
        forward: The route's direction there, a unit vector in CARLA's frame.
        left: Its left there, in CARLA's frame.
    """

    s: float
    offset: float
    forward: "tuple[float, float]"
    left: "tuple[float, float]"


def _place(
    path: "ResolvedTrajectory",
    x: float,
    y: float,
    near: Optional[float] = None,
) -> Optional[RoutePlace]:
    """``(x, y)`` (CARLA) on *path*, searched within :data:`_REACH_M` of
    *near* (the whole path without), or ``None`` past either end of an open
    one by more than :data:`_OVERSHOOT_M`."""
    if near is None:
        s = path.project(x, y)
    else:
        s = path.project(x, y, near=near, window=_REACH_M)
    sample = path.at_distance(s, 1.0)
    fx, fy = sample.vx, sample.vy
    norm = math.hypot(fx, fy)
    if norm < _NEAR_ZERO:
        return None
    fx, fy = fx / norm, fy / norm
    # CARLA's frame is left-handed: the left of (fx, fy) is (fy, -fx).
    lx, ly = fy, -fx
    dx, dy = x - sample.x, y - sample.y
    if not path.closed and (s <= 0.0 or s >= path.length):
        if abs(dx * fx + dy * fy) > _OVERSHOOT_M:
            return None
    return RoutePlace(s, dx * lx + dy * ly, (fx, fy), (lx, ly))


@dataclass(frozen=True)
class AlongRoute:
    """Two entities on the source's assigned route (:func:`along_assigned_route`).

    Attributes:
        path: The route.
        source: Where the source is on it.
        target: Where the target is on it.
    """

    path: "ResolvedTrajectory"
    source: RoutePlace
    target: RoutePlace

    @property
    def gap(self) -> float:
        """How far the target is ahead of the source along the route (m),
        negative behind; on a closed route, the shorter way round."""
        gap = self.target.s - self.source.s
        if self.path.closed and self.path.length > _NEAR_ZERO:
            gap = math.remainder(gap, self.path.length)
        return gap

    @property
    def offset(self) -> float:
        """How far the target is left of the source across the route (m)."""
        return self.target.offset - self.source.offset

    def rate(self, place: RoutePlace, vx: float, vy: float) -> Optional[float]:
        """How fast the foot of an entity at *place*, moving at ``(vx, vy)``
        (CARLA, m/s), runs along the route (m/s).

        Not the speed along the route's direction: off a route bending at
        ``curvature`` (positive to the left) an entity ``offset`` to its
        left moves its foot at ``v * cos(angle) / (1 - curvature * offset)``,
        faster inside the bend and slower outside it, as
        :func:`.lane_distance._speed_along_s` reads a road's ``s``; the
        curvature is the polyline's own there, read as
        :meth:`~..maps.road_network.ReferenceLine.curvature_at` reads a
        reference line's.  ``None`` as near the centre of curvature as
        :data:`.lane_distance._MIN_STRETCH` says, where no rate can be read.
        """
        along = vx * place.forward[0] + vy * place.forward[1]
        if abs(along) < _NEAR_ZERO:
            return 0.0
        curvature = _curvature_at(self.path, place.s)
        if curvature is None:
            return None
        stretch = 1.0 - curvature * place.offset
        if stretch < _MIN_STRETCH:
            return None
        return along / stretch

    def closing_speed(
        self,
        source_velocity: "tuple[float, float]",
        target_velocity: "tuple[float, float]",
    ) -> Optional[float]:
        """How fast the distance along the route between the two shrinks
        (m/s), for the source and the target moving at these velocities
        (CARLA, m/s); ``None`` when they are level along it, with no way
        along it to close, or where either rate cannot be read."""
        gap = self.gap
        if abs(gap) < _NEAR_ZERO:
            return None
        source_rate = self.rate(self.source, *source_velocity)
        target_rate = self.rate(self.target, *target_velocity)
        if source_rate is None or target_rate is None:
            return None
        towards = 1.0 if gap > 0.0 else -1.0
        return towards * (source_rate - target_rate)


def _curvature_at(path: "ResolvedTrajectory", s: float) -> Optional[float]:
    """The curvature (1/m, positive bending left, the way the route runs)
    of *path* at *s*: the turn between the segments either side of the one
    *s* falls on, over the arc length between their midpoints, stepping past
    segments of zero length (the rule of
    :meth:`~..maps.road_network.ReferenceLine.curvature_at`); ``None``
    where no two such segments are left to turn between."""
    xs, ys = path.xs, path.ys
    count = len(xs)
    if count < 3:
        return 0.0
    lengths = [
        math.hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i]) for i in range(count - 1)
    ]
    last = count - 2
    travelled, index = 0.0, 0
    while index < last and travelled + lengths[index] <= s:
        travelled += lengths[index]
        index += 1
    before, after = max(index - 1, 0), min(index + 1, last)
    while before >= 0 and lengths[before] < _NEAR_ZERO:
        before -= 1
    while after <= last and lengths[after] < _NEAR_ZERO:
        after += 1
    if before < 0 or after > last or after <= before:
        return None

    def heading(i: int) -> float:
        # CARLA's y is to the right: flipped, a left turn is positive.
        return math.atan2(-(ys[i + 1] - ys[i]), xs[i + 1] - xs[i])

    span = (
        0.5 * lengths[before] + sum(lengths[before + 1 : after]) + 0.5 * lengths[after]
    )
    if span < _NEAR_ZERO:
        return None
    return math.remainder(heading(after) - heading(before), math.tau) / span


def along_assigned_route(
    role_name: str,
    actor_id: Optional[int],
    source_xy: "tuple[float, float]",
    target_xy: "tuple[float, float]",
) -> Optional[AlongRoute]:
    """The source *role_name* (actor *actor_id*) and the target, both at
    CARLA points, on the route assigned to the source; ``None`` when it has
    none, or when either is past an end of it (see the module docstring).
    The target is looked for within :data:`_REACH_M` along the route of the
    source."""
    path = assigned_route(role_name, actor_id)
    if path is None:
        return None
    source = _place(path, *source_xy)
    if source is None:
        return None
    target = _place(path, *target_xy, near=source.s)
    if target is None:
        return None
    if abs(target.s - source.s) > _REACH_M and not path.closed:
        return None
    return AlongRoute(path, source, target)
