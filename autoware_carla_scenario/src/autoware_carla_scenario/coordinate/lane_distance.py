"""Distance measured along the road, rather than across the map.

OpenSCENARIO's ``coordinateSystem: lane`` asks for the gap a driver would
describe: how far along the lane the vehicle in front is.  The entity
coordinate system answers a different question -- a straight-line offset
projected onto a direction -- and the two agree only where the road is
straight.

This module is the shared half of that measurement.  All three distance-based
conditions reach for it, so the decisions that make it correct live here once
rather than three times.  Each asks a different question, so there is one
function per question rather than one that returns a tuple nobody wants whole:

* :func:`lane_separation` -- how far apart, unsigned.  Needs no velocity.
* :func:`lane_gap` -- how far *ahead*, signed by the source's travel.
* :func:`lane_offset` -- how far ahead, signed by the source's heading: the
  same for a source standing still.
* :func:`lane_closing_speed` -- how fast that gap is shrinking.
* :func:`lane_lateral` -- how far across the source's lane the target is.

What is here, and what is not
-----------------------------
Both entities are projected onto the road network and their ``s`` compared,
following the chain of connected roads between them when they are not on the
same one.

Following the chain is not a refinement, it is the difference between the
measurement working and not.  An OpenDRIVE map is cut into short roads -- on
this project's own fixture the median road is about 30 m and three quarters
are under 50 m -- so a leader at an ordinary following distance is usually on
the *next* road, not the one behind it.  Measuring within a single road would
answer "no measurement" to most of the following scenarios this coordinate
system exists for, which is exactly the silent never-fires it exists to
remove.  The links are read off the OpenDRIVE map itself, so
this needs no routing graph.

A **junction** is measured too, and said so.  Its connecting roads are ordinary
roads carrying ``junction="<id>"``, and they name their incoming and outgoing
roads as roads, so the chain reaches them like any other -- two entities on one
connecting road need no walk at all, and nearly every connecting road of this
project's fixture is entered from an ordinary road that way.  What a junction
genuinely cannot settle is *which* way out a vehicle will take: several roads
leave it, and that is a route rather than a geometric fact.

So the ambiguity is reported rather than hidden.  Where several chains reach the
target the **shortest** answers -- by distance, not by which link the file
happened to list first -- and every measurement says whether it ran through a
junction.  Each function takes ``across_junctions``, so a caller that must not
have a turn chosen for it refuses instead, and one measuring inside an
intersection gets its number.  Nothing falls back to the straight line: a
scenario that silently changes what it measures passes for the wrong reason,
which is worse than not firing.

Inside a junction a point is often held by **several** connecting roads, which
overlap there, and the point alone cannot say which one a vehicle is on.
Placing each entity on its own nearest road can put one of them on a road
crossing its way, and the chain between them then runs around the junction --
or does not exist -- though the two are a few metres apart along one route
(#2908).  So the two roads are chosen **together**: see :func:`_placed`.

Across the lane
---------------
:func:`lane_lateral` is the exception: it reads the **Lanelet2** map and its
routing graph, not the OpenDRIVE roads.  A road's ``t`` is measured from its
reference line, which need not carry on from one road to the next; a
lanelet's is measured from the lane's own centreline, left of the way it
runs, which is what "across the lane" means.  The source's lane is one line
of lanelets it drives on without changing lanes, straight on ahead of it and
straight back behind it, their centrelines joined, and the target is
projected onto that; it is measured only in that lane or in a lane beside it
there (the routing graph's neighbours).  Where lanelets overlap, the source
and the target may each be on any of them, and every reading must agree, or
the target is not measured.
"""

from __future__ import annotations

import heapq
import logging
import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import numpy as np
import numpy.typing as npt

from ..lanelet_junction import TURN_DIRECTION_TAG
from .map_manager import MapManager
from .poses import CarlaWorldPose, OpenDrivePose
from .transform import (
    carla_xy_to_map,
    project_onto_road,
    roads_holding,
    to_lanelet2,
    to_opendrive,
)
from ..utils.polyline import arc_lengths_2d, foot_on_polyline

if TYPE_CHECKING:
    import lanelet2.core

    from ..maps.road_network import OpenDriveNetwork

logger = logging.getLogger(__name__)

__all__ = [
    "LaneLateral",
    "lane_closing_speed",
    "lane_gap",
    "lane_lateral",
    "lane_offset",
    "lane_separation",
]

#: How a vehicle's motion relates to the road is read from the projection
#: itself, not sampled.  See :func:`_speed_along_s`.
_NEAR_ZERO = 1e-9

#: The smallest ``1 - curvature * t`` a rate of change of ``s`` is read at.
#:
#: A point offset ``t`` from a reference line bending at ``curvature`` moves
#: its projection along at ``1 / (1 - curvature * t)`` times its own speed
#: along the road (:func:`_speed_along_s`).  The nearest-point projection keeps
#: that denominator positive, and it reaches zero only at the centre of
#: curvature, where every ``s`` is as near and the rate is unbounded.  Below
#: this -- 95 % of the way from the reference line to that centre, a factor of
#: twenty -- the rate is too ill-conditioned to divide a separation by, and it
#: is reported as no measurement rather than as a huge number.
_MIN_STRETCH = 0.05

#: Guard for the "no map" warning below.  A condition is evaluated every tick,
#: so an unguarded warning would print at the tick rate for a whole run and
#: bury everything else, and the fact it reports does not change between ticks.
_warned_without_map = False


def lane_separation(
    source: CarlaWorldPose,
    target: CarlaWorldPose,
    *,
    across_junctions: bool = True,
) -> Optional[float]:
    """Return how far apart the two are along their shared road, unsigned.

    No velocity is needed: a separation has no direction, so neither entity has
    to be moving for this to mean something.

    Args:
        across_junctions: Whether a chain that runs through a junction may
            answer.  ``True`` measures it -- the arc length is exact -- and
            ``False`` refuses, for a caller that must not have one of the ways
            out of a junction chosen for it.  Two entities on one road are
            unaffected either way, a junction's own connecting road included.

    Returns:
        Metres along the road, or ``None`` when there is no such measurement
        (see :func:`lane_gap` for what those cases are).
    """
    placed = _placed(source, target, across_junctions=across_junctions)
    if placed is None:
        return None
    _source_od, _target_od, reach = placed
    return reach.distance


def lane_gap(
    source: CarlaWorldPose,
    travel_x: float,
    travel_y: float,
    target: CarlaWorldPose,
    *,
    across_junctions: bool = True,
) -> Optional[float]:
    """Return how far *target* is ahead of *source* along their shared road.

    Positive is ahead of the source in its direction of travel, negative is
    behind it.  What to do with the sign is the caller's: a headway wants only
    what is in front.

    Every failure below is reported as no measurement rather than as a number,
    because a caller handed a number cannot tell it came from somewhere else:

    * **No map is loaded.**  Nothing can be projected onto a road.  Logged
      once, because unlike the others this is a misconfiguration rather than a
      fact about the scenario, and a condition that never fires for a whole run
      should say why.
    * **No chain of roads joins the two.**  They are further apart than a
      measurement reaches, or -- with ``across_junctions=False`` only -- the
      chain that joins them runs through a junction; see the module
      docstring.
    * **The source is not moving.**  There is no direction of travel to measure
      along.
    * **The source is moving square across the road.**  It makes no progress
      along the road, so there is no gap in front of it to measure.

    The last three change from tick to tick as vehicles move, so they are
    silent: they are answers, not faults.

    Args:
        source: Where the measurement is taken from, in CARLA world
            coordinates.
        travel_x: The source's velocity, x component (CARLA world frame).
        travel_y: The source's velocity, y component.
        target: The other entity's position, in CARLA world coordinates.
        across_junctions: Whether a chain that runs through a junction may
            answer.  ``True`` measures it, ``False`` refuses rather than have
            one of the ways out of a junction chosen for it.

    Returns:
        The signed along-road distance in metres, or ``None``.
    """
    found = _gap_on_road(
        source, travel_x, travel_y, target, across_junctions=across_junctions
    )
    return None if found is None else found[0]


def _gap_on_road(
    source: CarlaWorldPose,
    travel_x: float,
    travel_y: float,
    target: CarlaWorldPose,
    *,
    across_junctions: bool = True,
) -> "Optional[tuple[float, OpenDrivePose]]":
    """Return :func:`lane_gap`, and the road the source was placed on for it.

    A caller that goes on to read the source's motion along the road -- a
    headway covers the gap at the rate the source's ``s`` changes -- must
    read it on that road (``_along_s(..., road_id=...)``): the roads are
    chosen together (:func:`_placed`), so the nearest road may be another.
    """
    if math.hypot(travel_x, travel_y) < _NEAR_ZERO:
        return None
    placed = _placed(source, target, across_junctions=across_junctions)
    if placed is None:
        return None
    source_od, _target_od, reach = placed
    fix = _travel_on_road(source, travel_x, travel_y, road_id=source_od.road_id)
    if fix is None:
        return None
    _facing_od, along = fix
    if abs(along) < _NEAR_ZERO:
        # Moving, but square across the road: no progress along it to measure
        # a gap in front of.
        return None

    # `reach.forward` is where the target lies in the source road's own `s`;
    # `along` is which way the source is driving in it.  Ahead is when the two
    # agree.
    driving_forward = along > 0
    sign = 1.0 if reach.forward == driving_forward else -1.0
    return sign * reach.distance, source_od


def lane_offset(
    source: CarlaWorldPose,
    target: CarlaWorldPose,
    *,
    across_junctions: bool = True,
) -> Optional[float]:
    """Return how far *target* is ahead of *source* along their shared road,
    signed by the way *source* faces (its ``yaw``): positive ahead, negative
    behind.

    :func:`lane_gap` with the source's heading for its travel, so a source
    standing still has a front and a back too (a car stopped at a light, and
    the road users it has left behind).  ``None`` as :func:`lane_gap` says,
    but for the source not moving.
    """
    heading = math.radians(source.yaw)
    return lane_gap(
        source,
        math.cos(heading),
        math.sin(heading),
        target,
        across_junctions=across_junctions,
    )


def lane_closing_speed(
    source: CarlaWorldPose,
    source_travel_x: float,
    source_travel_y: float,
    target: CarlaWorldPose,
    target_travel_x: float,
    target_travel_y: float,
    *,
    across_junctions: bool = True,
) -> Optional[float]:
    """Return how fast the along-road separation between the two is shrinking.

    Positive means closing, negative means opening.  Both speeds are the
    **rate of change of** ``s``, the measure the separation is in, which is
    the whole point: a straight-line closing speed on a curve counts a
    vehicle's cornering as approach, and a time-to-collision built on it is
    short for the wrong reason.  Nor is it the speed along the road's tangent:
    ``s`` runs along the reference line, and a vehicle offset from it on a bend
    covers ``s`` faster (inside the bend) or slower (outside) than it drives,
    so separation over that speed would mix two measures; see
    :func:`_speed_along_s`.

    **Which way is "towards" comes from where the two are, not from how the
    source is driving.**  That distinction is the difference between this and
    :func:`lane_gap`, and it decides two cases a collision measure must not
    lose:

    * a **stationary** source with something bearing down on it -- the closing
      speed is the target's, and the pair has a perfectly finite time to
      collision;
    * a **faster target behind**, which is a rear-end collision and closes just
      as surely as one in front.

    Signing by the source's travel instead would answer ``None`` to both, which
    is the silent never-fires this whole coordinate system exists to remove.

    Args:
        across_junctions: Whether a chain that runs through a junction may
            answer.  ``True`` measures it, ``False`` refuses rather than have
            one of the ways out of a junction chosen for it.

    Returns:
        Metres of ``s`` per second, or ``None`` when no chain of roads joins
        the two, when either cannot be placed on one, when either moving one is
        too near its road's centre of curvature for a rate of ``s`` to be read
        (:data:`_MIN_STRETCH`), or when they are level along it -- with no
        separation there is no direction to close along.
    """
    placed = _placed(source, target, across_junctions=across_junctions)
    if placed is None:
        return None
    source_od, target_od, reach = placed
    if reach.distance < _NEAR_ZERO:
        # Level along the road: no separation, so no direction to close along.
        return None

    # Each speed is read off the road the entity was placed on for the
    # separation: `reach` signs them by those roads' own `s`.
    source_along = _along_s(
        source, source_travel_x, source_travel_y, road_id=source_od.road_id
    )
    target_along = _along_s(
        target, target_travel_x, target_travel_y, road_id=target_od.road_id
    )
    if source_along is None or target_along is None:
        return None

    # Both speeds are read off their own road's `s`, and the two roads may
    # number it opposite ways round.  Putting each on the axis that runs from
    # the source to the target is what makes them subtractable: the separation
    # then shrinks at source minus target, whichever of the two is behind.
    source_sign = 1.0 if reach.forward else -1.0
    target_sign = 1.0 if reach.target_forward else -1.0
    return source_sign * source_along - target_sign * target_along


def _along_s(
    pose: CarlaWorldPose,
    travel_x: float,
    travel_y: float,
    *,
    road_id: Optional[str] = None,
) -> Optional[float]:
    """Return the rate the entity's ``s`` increases at, zero when it is still.

    A stationary entity is not an unanswerable one: its progress along the road
    is zero, which is a number a closing speed can be built from.  ``None`` is
    kept for the entity that cannot be placed on the road at all.

    Read off *road_id* when given, else off the road the entity is nearest.
    """
    if math.hypot(travel_x, travel_y) < _NEAR_ZERO:
        return 0.0
    fix = _speed_along_s(pose, travel_x, travel_y, road_id=road_id)
    return None if fix is None else fix[1]


def _warn_without_map() -> None:
    """Say once that there is no map to measure on (:data:`_warned_without_map`)."""
    global _warned_without_map

    if not _warned_without_map:
        _warned_without_map = True
        logger.warning(
            "A lane-coordinate distance needs a loaded map and none is "
            "initialized, so the condition cannot measure and will never "
            "fire. Load a map, or ask for the entity coordinate system."
        )


def _project(pose: CarlaWorldPose) -> Optional[OpenDrivePose]:
    """Return *pose* on its nearest OpenDRIVE road, or ``None``.

    ``to_opendrive`` raises when no map is loaded, which must not take a run
    down: a condition that cannot measure says so by not firing.
    """
    try:
        return to_opendrive(pose)
    except RuntimeError:
        _warn_without_map()
        return None
    except Exception:
        # Transient and positional -- a pose off the road network, a road the
        # network does not carry.  Debug rather than warning: it can be true
        # for a few ticks of a legitimate run.
        logger.debug(
            "lane-coordinate distance: (%.2f, %.2f) could not be placed on a road",
            pose.x,
            pose.y,
        )
        return None


def _project_onto(pose: CarlaWorldPose, road_id: str) -> Optional[OpenDrivePose]:
    """Return *pose* on the loaded road *road_id*, or ``None``.

    :func:`_project` for a road already chosen, so as silent: a road the
    network does not carry, or no map, is no measurement rather than a fault.
    """
    try:
        return project_onto_road(pose, road_id)
    except Exception:
        return None


def _placements(pose: CarlaWorldPose) -> "list[OpenDrivePose]":
    """Return every road *pose* could be on, the one it is nearest first.

    The first is :func:`_project`'s; the rest are the other roads whose lanes
    hold the point (:func:`.transform.roads_holding`) -- the connecting roads
    that overlap it in a junction, or the road on the far side of a seam.
    Empty when the pose cannot be placed at all.
    """
    nearest = _project(pose)
    if nearest is None:
        return []
    placements = [nearest]
    try:
        holding = roads_holding(pose)
    except Exception:
        return placements
    for road_id in holding:
        if road_id == nearest.road_id:
            continue
        other = _project_onto(pose, road_id)
        if other is not None:
            placements.append(other)
    return placements


#: What placing an entity on a road other than its nearest costs (m), when
#: the roads the two entities are on are chosen together (:func:`_placed`).
#:
#: A point in a junction lies on several connecting roads, and most pairs of
#: them are joined somehow; the nearest road is where the vehicle most likely
#: is, so another has to earn its place by a chain shorter by more than this.
#:
#: The figures below come from this project's nishishinjuku fixture map
#: (``data/nishishinjuku_carla.xodr``, #2908).  Where the nearest roads are
#: the wrong ones they are joined only the long way round -- around the
#: block, or back through the junction -- and the chain through the right
#: road is at least 18 m shorter.  Where they are the right ones, a crossing
#: or parallel connecting road, or the reversed road overlapping this one, can
#: still cut the corner, by at most 7.4 m for one entity moved and 21.3 m for
#: both.  Over the fixture's 2053 lanelet pairs every cost from 11 m to 18 m
#: makes the same choices, and this is the middle of that range.  The value
#: was checked on CARLA's Town10HD_Opt.xodr as well.
#:
#: It also keeps the nearest road on a seam, which the road on the far side
#: holds as well, and where the chains differ by the centimetres their ends
#: lie apart.
_PLACEMENT_COST_M = 15.0


def _placed(
    source: CarlaWorldPose,
    target: CarlaWorldPose,
    *,
    across_junctions: bool = True,
) -> "Optional[tuple[OpenDrivePose, OpenDrivePose, _Reach]]":
    """Place both entities on roads, choosing the two roads **together**.

    Each entity is nearest one road (:func:`_project`), but inside a junction
    the point lies on several connecting roads that overlap there, and the
    nearest may cross the vehicle's way.  Placed on it, the two entities are
    joined by no chain, or by one that runs the long way round instead of
    along the route they are on: lanelet 301035 to its successor 3001067 read
    no distance, lanelet 583 to its successor 124199 read 139 m rather than
    2 m (#2908).  The point cannot tell the overlapping roads apart -- that
    needs a heading, which many callers do not have (a place on the map) or
    only guess -- but the link graph can: a route through a junction exists
    for only one of them.

    The choice itself is :func:`_choose`'s, over every road holding each point
    (:func:`_placements`).

    Args:
        across_junctions: Whether a chain through a junction may answer.
            ``False`` chooses among the pairs whose chain crosses none, so a
            pair that does not is not refused because another that does was
            shorter.

    Returns:
        ``(source on its road, target on its road, how one reaches the
        other)``, or ``None`` when either cannot be placed, no pair of their
        roads is joined within :data:`_MAX_CHAIN_METRES`, or the pairs that
        are disagree about which way the target lies (:func:`_choose`).
    """
    return _choose(
        _placements(source), _placements(target), across_junctions=across_junctions
    )


def _choose(
    sources: "list[OpenDrivePose]",
    targets: "list[OpenDrivePose]",
    *,
    across_junctions: bool = True,
) -> "Optional[tuple[OpenDrivePose, OpenDrivePose, _Reach]]":
    """Choose the roads two entities are on, from where each could be.

    *sources* and *targets* are :func:`_placements`: every road each point
    lies on, its nearest first.  Every pair is measured, and the pair whose
    chain is **shortest** answers -- the rule :func:`_reach` applies among the
    chains between two roads -- with :data:`_PLACEMENT_COST_M` added for each
    entity placed off its nearest road.  Where each point lies on one road, or
    the nearest pair is joined and no other is much shorter, the answer is the
    nearest pair's, as it was when the two were placed independently.

    Where the pairs about as good as the best -- within
    :data:`_PLACEMENT_COST_M` of its cost -- disagree about which way the
    target lies from the source, there is no measurement: the point alone
    cannot say which is right, and a number with the wrong sign is worse than
    none, since a caller cannot tell it from the right one.  The direction is
    the way the chain leaves the source, in the map's plane, so it needs no
    heading and asks the same of every caller.  On the nishishinjuku fixture
    it refuses the two junctions where the best pair ran backwards (lanelet
    302 to 299 and 305 to 294, either way round); over its 2053 lanelet pairs
    measured both ways, it also refuses one more wrong result and five right
    ones.

    A caller placing one entity against many -- a pedestrian against every
    vehicle -- reads the one's placements once and passes them here.
    """
    if not sources or not targets:
        return None

    measured: "list[tuple[float, OpenDrivePose, OpenDrivePose, _Reach]]" = []
    for source_index, source_od in enumerate(sources):
        for target_index, target_od in enumerate(targets):
            found = _reach(source_od, target_od)
            if found is None or (found.through_junction and not across_junctions):
                continue
            moved = (source_index > 0) + (target_index > 0)
            measured.append(
                (
                    found.distance + _PLACEMENT_COST_M * moved,
                    source_od,
                    target_od,
                    found,
                )
            )
    if not measured:
        return None
    # `min` keeps the first of equal costs: the nearest pair is measured first,
    # and so keeps a tie.
    best_cost, source_od, target_od, best = min(measured, key=lambda entry: entry[0])
    way = _leaving(source_od, best)
    for cost, other_source, _other_target, other in measured:
        if other is best or cost > best_cost + _PLACEMENT_COST_M:
            continue
        other_way = _leaving(other_source, other)
        if way[0] * other_way[0] + way[1] * other_way[1] < 0.0:
            return None
    return source_od, target_od, best


def _leaving(source: OpenDrivePose, reach: _Reach) -> "tuple[float, float]":
    """Return the unit direction, in the map's plane, the chain *reach* leaves
    *source* in: along its road's ``s`` or against it, as the chain runs."""
    try:
        road = MapManager.get_instance().road_network.roads[str(source.road_id)]
        heading = road.position(source.s)[3]
    except Exception:
        # Not a direction any other chain can disagree with.
        return (0.0, 0.0)
    sign = 1.0 if reach.forward else -1.0
    return (sign * math.cos(heading), sign * math.sin(heading))


def _travel_on_road(
    pose: CarlaWorldPose,
    travel_x: float,
    travel_y: float,
    *,
    road_id: Optional[str] = None,
) -> "Optional[tuple[OpenDrivePose, float]]":
    """Return where the entity is on its road, and its speed along the road's
    tangent there.

    ``s`` runs along the road's reference line and a vehicle may drive either
    way along it, so the sign has to come from somewhere.  It is not read off
    ``lane_id``: that sign says which *side* of the reference line a lane is
    on, and its relationship to the direction of travel is a convention -- one
    left-hand traffic inverts.

    It is read off the projection instead.  :attr:`OpenDrivePose.heading` is
    already the angle between the pose's own heading and the road's, so
    projecting the entity with its **velocity** in place of its yaw makes that
    field the angle between travel and road directly.  ``cos`` of it is then
    the fraction of the speed going along the road: the sign says which way
    along ``s`` the entity is going, which is all :func:`lane_gap` needs.  How
    fast ``s`` changes is :func:`_speed_along_s`.

    One projection, exact, and with nothing to fall off: an earlier version
    sampled a point two metres ahead and compared ``s``, which refused to
    measure whenever that point crossed into the neighbouring road -- as it
    does for any vehicle within a probe's length of where its road begins.

    Args:
        road_id: The road to read the travel on -- the one the entity was
            placed on for a separation (:func:`_placed`).  ``None`` reads it
            on the road the entity is nearest (:func:`_project`).

    Returns:
        ``(pose on its road, signed speed along the tangent)``, or ``None``
        when the entity is stationary or cannot be placed on a road.
    """
    speed = math.hypot(travel_x, travel_y)
    if speed < _NEAR_ZERO:
        return None

    # CARLA's world frame is left-handed, and `to_opendrive` reads a pose's
    # direction as `-radians(yaw)`, so the velocity's yaw follows the same
    # convention as any other CARLA heading.
    facing = CarlaWorldPose(
        x=pose.x,
        y=pose.y,
        z=pose.z,
        yaw=math.degrees(math.atan2(travel_y, travel_x)),
    )
    projected = _project(facing) if road_id is None else _project_onto(facing, road_id)
    if projected is None:
        return None
    facing_od: OpenDrivePose = projected

    return facing_od, speed * math.cos(facing_od.heading)


def _speed_along_s(
    pose: CarlaWorldPose,
    travel_x: float,
    travel_y: float,
    *,
    road_id: Optional[str] = None,
) -> "Optional[tuple[OpenDrivePose, float]]":
    """Return where the entity is on its road, and the rate its ``s`` changes.

    A separation here is a difference of reference-line ``s``, so a closing
    speed has to be in metres of ``s`` per second for the two to divide.  The
    speed along the road's tangent (:func:`_travel_on_road`) is that only on
    the reference line itself or where the road is straight: a point offset
    ``t`` from a reference line bending at ``curvature`` sweeps the line at

        ds/dt = v * cos(angle to the road) / (1 - curvature * t)

    with ``curvature`` positive bending left and ``t`` positive to the left,
    as :attr:`OpenDrivePose.t` is.  Inside a bend its ``s`` runs ahead of its
    own travel, outside it falls behind -- a lane 6 m off a 20 m-radius
    reference line covers ``s`` 30 % faster or 23 % slower than it drives, and
    a time to collision taken over the tangent speed is off by as much.

    The curvature is the sampled reference line's own at ``s``
    (:func:`_curvature_at`), the line every ``s`` here is measured along.

    Returns:
        ``(pose on its road, signed rate of change of s)``, or ``None`` when
        the entity is stationary, cannot be placed on a road, or is too near
        its road's centre of curvature for the rate to be read
        (:data:`_MIN_STRETCH`).  A caller that treats a stationary entity as
        having zero along-road speed must say so itself; the two are not the
        same answer.
    """
    fix = _travel_on_road(pose, travel_x, travel_y, road_id=road_id)
    if fix is None:
        return None
    facing_od, along = fix
    found = _curvature_at(facing_od.road_id, facing_od.s)
    if found is None:
        return None
    curvature: float = found
    stretch = 1.0 - curvature * facing_od.t
    if stretch < _MIN_STRETCH:
        # At (or past) the centre of curvature: no rate of `s` to divide by.
        return None
    return facing_od, along / stretch


def _curvature_at(road_id: str, s: float) -> Optional[float]:
    """Return the curvature (1/m, positive bending left) of the loaded road
    *road_id*'s reference line at *s*, or ``None``.

    Read off the reference line ``s`` and ``t`` are measured along
    (:func:`.transform.to_opendrive`), whatever the geometry it was sampled
    from (:meth:`~..maps.road_network.ReferenceLine.curvature_at`).

    ``None`` without a map, for a road the network does not carry, or where
    no two segments of non-zero length are left to turn between.
    """
    try:
        network = MapManager.get_instance().road_network
    except RuntimeError:
        return None
    road = network.roads.get(str(road_id))
    if road is None:
        return None
    return road.reference_line.curvature_at(s)


# ---------------------------------------------------------------------------
# Walking the chain of connected roads
# ---------------------------------------------------------------------------

#: How far along the chain of connected roads a measurement will reach.
#:
#: Bounded because the search runs over a graph the scenario does not control,
#: and because a pair further apart than this is not one any of these
#: conditions is written about.  200 m covers a time-to-collision at motorway
#: speed over the handful of seconds a threshold is set at, which is the
#: longest range asked for here.
_MAX_CHAIN_METRES = 200.0

#: Belt to the budget's braces: links that form a loop would otherwise be
#: walked until the distance cap caught them, once per condition per tick.
_MAX_CHAIN_HOPS = 24


@dataclass(frozen=True)
class _Reach:
    """How *target* was reached from *source* along the roads joining them.

    Attributes:
        distance: Along-road metres between the two points, never negative.
            Which way the target lies is *forward*.
        forward: Whether it lies in the direction its source's road numbers
            ``s``, rather than against it.
        target_forward: Whether the **target's** road numbers ``s`` the same
            way the measurement runs.  A chain can enter a road from its far
            end, and a speed read off that road's own ``s`` then has the wrong
            sign for a closing speed.
        through_junction: Whether the chain between the two ran through a
            road inside a junction.  The distance is exact either way -- it is
            arc length over real roads -- but a junction offers several ways
            out, and which one a vehicle will take is a route rather than a
            geometric fact, so a caller that must not have a turn chosen for it
            can refuse on this.  Two entities on one road never set it, a
            junction's own connecting road included: nothing was crossed and
            nothing was chosen.
    """

    distance: float
    forward: bool
    target_forward: bool
    through_junction: bool


def _road_length(road_id: str) -> Optional[float]:
    """Return the length in metres of the loaded road with *road_id*, or ``None``.

    The length of the reference line every ``s`` here is measured along
    (:attr:`~..maps.road_network.OpenDriveRoad.length`): the XML ``length``
    can differ from it by centimetres, and a distance summed over several
    roads mixed the two at every seam (#2545).
    """
    try:
        network = MapManager.get_instance().road_network
    except RuntimeError:
        return None
    road = network.roads.get(str(road_id))
    return None if road is None else road.length


#: The road link graph, rebuilt when a different map is loaded.
#:
#: Keyed by the identity of the loaded network rather than by a map name: a
#: scenario queue re-initializes :class:`MapManager`, and a stale graph would
#: measure against the previous run's roads.  The network itself is held and
#: compared with ``is``, as :func:`.transform._ref_lines` does: keyed by its
#: ``id`` alone, a new network allocated at a freed one's address would be
#: handed the old map's graph.
_links_for: "Optional[tuple[OpenDriveNetwork, dict[tuple[str, str], list[tuple[str, str]]]]]" = None

#: Roads that sit inside a junction, by id, for the loaded network (held, as
#: in :data:`_links_for`).
_junction_roads_for: "Optional[tuple[OpenDriveNetwork, set[str]]]" = None


def _link_graph() -> "dict[tuple[str, str], list[tuple[str, str]]]":
    """Return every road reached by leaving a given road at a given end.

    A node is ``(road_id, end)`` -- the end being left by, ``"start"`` or
    ``"end"`` -- and the value is **all** the roads entered from it, each with
    the end it is entered at.  More than one is the normal case at a junction
    and at a merge, which is why this is a list rather than one road: keeping
    only the first left about one in four of the ways on in this project's
    own fixture unreachable, and which one survived was the order the roads
    happened to appear in the file.

    Built in one pass and cached, for two reasons:

    * **Every link is read both ways.**  A road-to-road link is usually
      written from one side only: OpenDRIVE has a road adjoining a junction
      name the *junction*, not the connecting road on the far side, so B
      commonly says "predecessor: junction 7" where A says "successor: B".
      On this project's fixture about four in five road-to-road successors
      have no matching road predecessor, and most of that is this idiom
      rather than anything wrong.  A walk that trusted each road's own ``predecessor``
      would measure A to B and then refuse B to A, and a separation that
      depends on which vehicle is asked is not a separation.
    * A condition is evaluated every tick, and the graph does not change
      between ticks.

    Links naming a **junction** carry no road to walk to, so they contribute
    nothing here.  That is not what keeps a junction out of a measurement:
    a junction's connecting roads name their incoming and outgoing roads as
    *roads* in their own ``link``, so reading every link both ways reaches them
    -- nearly every connecting road of this fixture is entered from an
    ordinary road.  Crossing one is therefore something the walk can do and
    reports having done, rather than something it cannot; see
    :attr:`_Reach.through_junction`.

    The map's own statement comes first, so a map that spells out both
    directions is read as it is written, and the reversed reading only adds
    what it left out.
    """
    global _links_for

    try:
        network = MapManager.get_instance().road_network
    except RuntimeError:
        return {}
    if _links_for is not None and _links_for[0] is network:
        return _links_for[1]

    explicit: "dict[tuple[str, str], list[tuple[str, str]]]" = {}
    derived: "dict[tuple[str, str], list[tuple[str, str]]]" = {}
    for road_id, road in network.roads.items():
        # A road is left by its `end` to reach a successor, by its `start` to
        # reach a predecessor.
        for kind, leaving in (("successor", "end"), ("predecessor", "start")):
            for link in road.links:
                if link.direction != kind or link.element_type != "road":
                    continue
                other = link.element_id
                if other is None:
                    continue
                # A link without a contactPoint is joined where the two
                # roads' ends lie together (#4595).
                entered = network.linked_end(str(road_id), link)
                explicit.setdefault((str(road_id), leaving), []).append(
                    (str(other), entered)
                )
                # Coming back the other way leaves the far road by the very
                # end this link met it at.
                derived.setdefault((str(other), entered), []).append(
                    (str(road_id), leaving)
                )

    graph: "dict[tuple[str, str], list[tuple[str, str]]]" = {}
    for node in set(explicit) | set(derived):
        ways: "list[tuple[str, str]]" = []
        for way in explicit.get(node, []) + derived.get(node, []):
            if way not in ways:
                ways.append(way)
        graph[node] = ways
    _links_for = (network, graph)
    return graph


def _junction_roads() -> "set[str]":
    """Return the ids of roads that sit inside a junction.

    A connecting road carries ``junction="<id>"``; every other road carries
    ``-1`` or nothing at all.
    """
    global _junction_roads_for

    try:
        network = MapManager.get_instance().road_network
    except RuntimeError:
        return set()
    if _junction_roads_for is not None and _junction_roads_for[0] is network:
        return _junction_roads_for[1]

    inside = {
        str(road_id)
        for road_id, road in network.roads.items()
        if str(road.xml.get("junction", "-1")) not in ("-1", "")
    }
    _junction_roads_for = (network, inside)
    return _junction_roads_for[1]


def _next_roads(road_id: str, along_s: bool) -> "list[tuple[str, bool]]":
    """Return every road continuing past *road_id*, and how each is entered.

    Travelling along ``s`` leaves a road by its ``end``, and against ``s`` by
    its ``start``.  Entering the next road at its ``start`` leaves the walk
    travelling along that road's ``s``; entering at its ``end`` turns it
    around.

    Empty where the network ends.  Several where a junction or a merge offers
    more than one way on -- all of them are returned, and which is taken is
    decided by distance in :func:`_reach`, not by the order the file lists
    them in.
    """
    return [
        (next_id, entered == "start")
        for next_id, entered in _link_graph().get(
            (str(road_id), "end" if along_s else "start"), []
        )
    ]


def _reach(source: OpenDrivePose, target: OpenDrivePose) -> Optional[_Reach]:
    """Return how far *target* lies from *source* along the roads joining them.

    The same road needs no walk.  Otherwise the chains leaving both ends of the
    source's road are followed, because a leader on the next road along is the
    ordinary case rather than the exotic one: an OpenDRIVE map is cut into
    short roads -- a median of about 30 m on this project's own fixture, three
    quarters of them under 50 m -- so a vehicle at a comfortable following
    distance is usually *not* on the road behind it.  Measuring only within one
    road would answer ``None`` to most of the following scenarios this
    coordinate system exists for, which is the silent never-fires it exists to
    remove.

    Where more than one chain reaches the target -- which a junction and a
    merge both produce -- the **shortest** is the answer, and it is found by
    distance rather than by which link the file happened to list first.  The
    route it took is reported in :attr:`_Reach.through_junction` so a caller
    that must not have a turn chosen for it can refuse.

    Returns:
        A :class:`_Reach`, or ``None`` when no chain of roads joins the two
        within :data:`_MAX_CHAIN_METRES`.
    """
    if source.road_id == target.road_id:
        offset = target.s - source.s
        forward = offset >= 0
        return _Reach(
            abs(offset),
            forward=forward,
            target_forward=forward,
            through_junction=False,
        )

    best: Optional[_Reach] = None
    for forward in (True, False):
        found = _walk(source, target, forward)
        if found is not None and (best is None or found.distance < best.distance):
            best = found
    return best


def _walk(
    source: OpenDrivePose, target: OpenDrivePose, forward: bool
) -> Optional[_Reach]:
    """Follow the chains one way from *source*, shortest first, to *target*.

    A uniform-cost search rather than a single-file walk, because the graph
    branches: one road can be left onto several, and the first branch the file
    lists is not the nearest.  Frontier entries are ordered by metres, and an
    entry that *is* the answer sorts before one that is still to be expanded at
    the same distance -- so the first answer taken off the frontier is the
    shortest any chain gives, and file order cannot decide it.
    """
    source_length = _road_length(source.road_id)
    if source_length is None:
        return None

    inside_junction = _junction_roads()

    # As far as the end of the source's own road that the walk leaves by.
    start = (source_length - source.s) if forward else source.s
    if start > _MAX_CHAIN_METRES:
        return None

    #: (metres, kind, hops, road_id, along_s, crossed a junction), where kind 0
    #: is a reached target and 1 is a road still to be expanded.
    _ANSWER, _EXPAND = 0, 1
    frontier: "list[tuple[float, int, int, str, bool, bool]]" = [
        (start, _EXPAND, 0, source.road_id, forward, source.road_id in inside_junction)
    ]
    seen: "set[tuple[str, bool]]" = set()

    while frontier:
        travelled, kind, hops, road_id, along_s, crossed = heapq.heappop(frontier)

        if kind == _ANSWER:
            return _Reach(
                travelled,
                forward=forward,
                target_forward=along_s,
                through_junction=crossed,
            )

        if (road_id, along_s) in seen:
            continue
        seen.add((road_id, along_s))
        if hops >= _MAX_CHAIN_HOPS:
            continue

        for next_id, next_along_s in _next_roads(road_id, along_s):
            length = _road_length(next_id)
            if length is None:
                continue
            next_crossed = crossed or next_id in inside_junction

            if next_id == target.road_id:
                # `next_along_s` says whether this road numbers `s` the way the
                # walk is travelling, which is what turns its `s` into a
                # distance from where the walk entered it.
                inner = target.s if next_along_s else (length - target.s)
                total = travelled + inner
                if total <= _MAX_CHAIN_METRES:
                    heapq.heappush(
                        frontier,
                        (total, _ANSWER, hops + 1, next_id, next_along_s, next_crossed),
                    )
                # Not `continue`: a road can also be driven through on the way
                # to a shorter way round to the same place.

            onward = travelled + length
            if onward > _MAX_CHAIN_METRES or (next_id, next_along_s) in seen:
                continue
            heapq.heappush(
                frontier,
                (onward, _EXPAND, hops + 1, next_id, next_along_s, next_crossed),
            )

    return None


# ---------------------------------------------------------------------------
# Across the source's lane
# ---------------------------------------------------------------------------

#: How far past either end of the source's lane, along it, a target may be
#: and still be read against it (m): a target level with the end of a lane
#: that stops there.
_ABREAST_OVERSHOOT_M = 0.5

#: How many lanes beside the source's lane, either side, a target may be in
#: (:func:`_beside`): more than any road carries.
_MAX_LANES_BESIDE = 8

#: How far the source's lane may turn, accumulated along it from the way the
#: source faces, before it is cut there (rad), either way: past this it is
#: coming back the other way -- a U-turn, or round a block -- and the lane
#: beside it, or the oncoming one, would be read as on it.
_MAX_CHAIN_TURN = math.radians(135.0)

#: How near every reading of the target must be to the others for it to be
#: measured (m), where more than one lanelet holds the source or the target.
_AGREE_M = 0.3

#: A point of the source's lane within this of one it had left
#: :data:`_LOOP_GAP_M` or more along the lane before (m) has come back round:
#: the lane is cut there.
_LOOP_RADIUS_M = 10.0
_LOOP_GAP_M = 30.0

#: The most a lanelet holding the source (or the target) may turn from the
#: way it faces and be a lanelet it may be on (rad): where lanelets overlap
#: -- a junction, a fork's start, a seam -- it may be on any such, however
#: far from its centreline, and each must read the same.  On none that
#: turns so little, it is in no lane (:func:`_candidates`).
_MAX_CANDIDATE_TURN = math.radians(20.0)

#: How far along a lanelet's centreline, either way from a point's foot on
#: it, the segments whose heading the way the point faces is compared with
#: reach (m), besides the foot's segment and the one either side of it: a
#: turn's centreline is drawn in few segments, and a car off it projects
#: onto the neighbour of the segment it is beside, 20 to 30 degrees round.
_CANDIDATE_HEADING_REACH_M = 1.0

#: The lanelets a pedestrian walks, by subtype (as
#: :data:`..route.geometry._WALKABLE`): walked either way, whichever way
#: they are drawn, so :func:`_runs_along` reads them both ways.
_WALKED_SUBTYPES = frozenset({"crosswalk", "walkway", "stairs"})

#: How many places along the lanes :func:`_looped` keeps its answer for.
_MAX_LOOPS = 4096

#: The most the target's lanelet may turn from the source's lane where the
#: target is and not be the lane the other way (rad).
_MAX_TARGET_TURN = math.pi / 2.0


@dataclass(frozen=True)
class LaneLateral:
    """Where a target is across the source's lane (:func:`lane_lateral`).

    Attributes:
        offset: The target's offset from the lane's centreline less the
            source's, positive when the target is further to the lane's left
            (the left of the way the lane runs), in metres.
        source_left: The unit vector to the lane's left where the source is,
            in CARLA's frame (``x``, ``y``).
        target_left: The same where the target projects onto the lane.
    """

    offset: float
    source_left: "tuple[float, float]"
    target_left: "tuple[float, float]"


@dataclass(frozen=True)
class _Chain:
    """The source's lane from one lanelet (:func:`_chain`): one line of
    lanelets, behind it to ahead of it, and their centrelines joined.

    Attributes:
        ids: The lanelets, in the order the lane runs.
        origin: How far along the joined centreline the lanelet it was built
            from begins (m).
        xy: The joined centreline, N x 2, in the map's frame.
        arcs: Its cumulative arc lengths.
        owner: For each segment, the index in *ids* of the lanelet it lies on.
        turning: For each segment, its heading (rad), unwrapped: how far the
            lane has turned, and which way, accumulated along it.
    """

    ids: "tuple[int, ...]"
    origin: float
    xy: "npt.NDArray[np.float64]"
    arcs: "npt.NDArray[np.float64]"
    owner: "npt.NDArray[np.int64]"
    turning: "npt.NDArray[np.float64]"


@dataclass
class _LaneletCaches:
    """What :func:`lane_lateral` reads off the loaded lanelet map, kept: each
    lanelet's plan-view centreline and its arc lengths, the lane
    :func:`_chain` built from each, and the lanelets :func:`_beside` found
    beside each."""

    lanelet_map: object
    centrelines: "dict[int, tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]]"
    chains: "dict[int, _Chain]"
    beside: "dict[int, frozenset[int]]"
    loops: "OrderedDict[tuple[int, int], tuple[int, int]]"


#: The caches for the loaded lanelet map (held and compared with ``is``, as
#: in :data:`_links_for`).
_lanelet_caches_for: "Optional[_LaneletCaches]" = None


def _lanelet_caches() -> _LaneletCaches:
    """The caches for the loaded lanelet map, new for a new one."""
    global _lanelet_caches_for

    lanelet_map = MapManager.get_instance().lanelet_map
    if (
        _lanelet_caches_for is None
        or _lanelet_caches_for.lanelet_map is not lanelet_map
    ):
        _lanelet_caches_for = _LaneletCaches(lanelet_map, {}, {}, {}, OrderedDict())
    return _lanelet_caches_for


def _centreline(
    lanelet_id: int,
) -> "tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]":
    """The plan-view centreline of *lanelet_id* (N x 2, the map's frame) and
    its cumulative arc lengths."""
    centrelines = _lanelet_caches().centrelines
    found = centrelines.get(lanelet_id)
    if found is None:
        lanelet = MapManager.get_instance().lanelet_map.laneletLayer[lanelet_id]
        xy = np.array([(p.x, p.y) for p in lanelet.centerline], dtype=np.float64)
        found = (xy, arc_lengths_2d(xy))
        centrelines[lanelet_id] = found
    return found


def _length(lanelet_id: int) -> float:
    """The plan-view length of *lanelet_id*'s centreline (m)."""
    return float(_centreline(lanelet_id)[1][-1])


def _turn(a: float, b: float) -> float:
    """How far apart two headings are (rad, in ``[0, pi]``)."""
    return abs(math.remainder(a - b, math.tau))


def _straight_on(
    options: "list[lanelet2.core.ConstLanelet]", heading: float
) -> "Optional[lanelet2.core.ConstLanelet]":
    """Of the lanelets following one, the one its lane goes on along: the one
    tagged ``turn_direction: straight``, else the one that turns least from
    *heading*, the way the lanelet ends (as
    :func:`~..trajectory.relative_lane.advance_along_lane` walks ahead)."""
    for option in options:
        attributes = option.attributes
        if (
            TURN_DIRECTION_TAG in attributes
            and str(attributes[TURN_DIRECTION_TAG]) == "straight"
        ):
            return option
    if not options:
        return None

    def turn(option: "lanelet2.core.ConstLanelet") -> "tuple[float, int]":
        xy, _arcs = _centreline(int(option.id))
        start = math.atan2(float(xy[1, 1] - xy[0, 1]), float(xy[1, 0] - xy[0, 0]))
        return (_turn(heading, start), int(option.id))

    return min(options, key=turn)


def _chain(lanelet_id: int) -> _Chain:
    """The source's lane, from a source on *lanelet_id*: the lanelets it
    drives on without changing lanes, as one line.

    Ahead, one lanelet at each step, straight on (:func:`_straight_on`), not
    every branch; behind, the one it runs back along
    (:func:`~..trajectory.relative_lane._lane_behind`: not a left or right
    turn in from another road, then the one meeting it most nearly head on --
    between near-parallel lanes merging, an arbitrary one).  Each way as far
    as :data:`_MAX_CHAIN_METRES` from any point of *lanelet_id*.  Where it
    turns back or comes back round is read from where the source is
    (:func:`_across`, :func:`_looped`).
    """
    from ..trajectory.relative_lane import _lane_behind  # noqa: PLC0415

    chains = _lanelet_caches().chains
    found = chains.get(lanelet_id)
    if found is not None:
        return found
    manager = MapManager.get_instance()
    graph = manager.routing_graph
    layer = manager.lanelet_map.laneletLayer

    def end_heading(lanelet_id: int) -> float:
        xy, _arcs = _centreline(lanelet_id)
        return math.atan2(float(xy[-1, 1] - xy[-2, 1]), float(xy[-1, 0] - xy[-2, 0]))

    ahead = [lanelet_id]
    reach = _length(lanelet_id)
    while reach < _MAX_CHAIN_METRES + _length(lanelet_id):
        options = list(graph.following(layer[ahead[-1]], False))
        following = _straight_on(options, end_heading(ahead[-1]))
        if following is None or int(following.id) in ahead:
            break
        ahead.append(int(following.id))
        reach += _length(ahead[-1])
    behind: "list[int]" = []
    reach = 0.0
    current = layer[lanelet_id]
    while reach < _MAX_CHAIN_METRES:
        before = _lane_behind(list(graph.previous(current, False)), current, graph)
        if before is None:
            break
        before_id = int(before.id)
        if before_id in ahead or before_id in behind:
            break
        behind.append(before_id)
        reach += _length(before_id)
        current = before
    ids = list(reversed(behind)) + ahead

    # The centrelines joined, a seam's point once.
    points: "list[npt.NDArray[np.float64]]" = []
    owners: "list[int]" = []
    for index, chain_id in enumerate(ids):
        xy, _arcs = _centreline(chain_id)
        if points and float(np.linalg.norm(points[-1][-1] - xy[0])) < 1e-6:
            xy = xy[1:]
        points.append(xy)
        owners.extend([index] * len(xy))
    joined = np.concatenate(points)
    arcs = arc_lengths_2d(joined)
    # A segment lies on the lanelet its end vertex belongs to.
    vertex_owner = np.array(owners, dtype=np.int64)
    segment_owner = vertex_owner[1:]
    start_index = len(behind)
    first = int(np.argmax(segment_owner == start_index))
    origin = float(arcs[first])

    deltas = np.diff(joined, axis=0)
    turning = np.unwrap(np.arctan2(deltas[:, 1], deltas[:, 0]))
    found = _Chain(
        ids=tuple(ids),
        origin=origin,
        xy=joined,
        arcs=arcs,
        owner=segment_owner,
        turning=turning,
    )
    chains[lanelet_id] = found
    return found


def _looped(lanelet_id: int, chain: _Chain, at: int) -> "tuple[int, int]":
    """The vertices ``[start, stop)`` of *chain* (built from *lanelet_id*),
    within :data:`_MAX_CHAIN_METRES` of vertex *at*, where the source is,
    that do not come back round.

    Going out from the source each way, a point within
    :data:`_LOOP_RADIUS_M` of one nearer the source along the lane but
    :data:`_LOOP_GAP_M` or more from it along the lane has come back round
    -- after a U-turn, beside the lane it left; round a block, onto it --
    and the lane is cut there.  The last :data:`_MAX_LOOPS` places asked
    about are kept.
    """
    cache = _lanelet_caches().loops
    key = (lanelet_id, at)
    found = cache.get(key)
    if found is not None:
        cache.move_to_end(key)
        return found
    here = float(chain.arcs[at])
    low = int(np.searchsorted(chain.arcs, here - _MAX_CHAIN_METRES, side="right"))
    high = int(np.searchsorted(chain.arcs, here + _MAX_CHAIN_METRES, side="left"))
    low, high = max(low - 1, 0), min(high + 1, len(chain.arcs))
    xy, arcs = chain.xy[low:high], chain.arcs[low:high]
    out = np.abs(arcs - here)
    gap = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    apart = np.abs(arcs[:, None] - arcs[None, :]) >= _LOOP_GAP_M
    nearer = out[None, :] < out[:, None]
    back_round = np.any((gap < _LOOP_RADIUS_M) & apart & nearer, axis=1)
    start, stop = low, high
    offset = at - low
    ahead = np.nonzero(back_round[offset:])[0]
    if len(ahead):
        stop = low + offset + int(ahead[0])
    behind = np.nonzero(back_round[: offset + 1])[0]
    if len(behind):
        start = low + int(behind[-1]) + 1
    found = (start, stop)
    cache[key] = found
    if len(cache) > _MAX_LOOPS:
        cache.popitem(last=False)
    return found


def _beside(lanelet_id: int) -> "frozenset[int]":
    """*lanelet_id* and the lanelets of the lanes beside it, either side: the
    routing graph's neighbours (:func:`.transform.lanelets_beside`), and
    theirs, up to :data:`_MAX_LANES_BESIDE` lanes across."""
    from .transform import lanelets_beside  # noqa: PLC0415

    cache = _lanelet_caches().beside
    found = cache.get(lanelet_id)
    if found is not None:
        return found
    reached = {lanelet_id}
    edge = {lanelet_id}
    for _ in range(_MAX_LANES_BESIDE):
        edge = {
            neighbour
            for current in edge
            for neighbour in lanelets_beside(current)
            if neighbour not in reached
        }
        if not edge:
            break
        reached |= edge
    found = frozenset(reached)
    cache[lanelet_id] = found
    return found


def _holding(x: float, y: float, placed: int) -> "list[int]":
    """The lanelets holding the map point ``(x, y)``: *placed* (where
    :func:`.transform.to_lanelet2` put it) first, then every other whose area
    it is in -- those overlapping there, at a turn or a seam."""
    import lanelet2.core  # noqa: PLC0415
    import lanelet2.geometry  # noqa: PLC0415

    found = [placed]
    layer = MapManager.get_instance().lanelet_map.laneletLayer
    for _distance, lanelet in lanelet2.geometry.findWithin2d(
        layer, lanelet2.core.BasicPoint2d(x, y), 0.0
    ):
        if int(lanelet.id) not in found:
            found.append(int(lanelet.id))
    return found


def _on(lanelet_id: int, x: float, y: float) -> "tuple[float, float, float]":
    """``(s, t, heading)`` of the map point on *lanelet_id*'s centreline."""
    xy, arcs = _centreline(lanelet_id)
    _seg, _dist, s, heading, t = foot_on_polyline(xy, arcs, x, y)
    return s, t, heading


def _left_in_carla(heading: float) -> "tuple[float, float]":
    """The left of a map-frame *heading* (rad), in CARLA's frame: the map's
    left is a quarter turn anticlockwise, and CARLA's frame is the map's with
    ``y`` flipped."""
    return (-math.sin(heading), -math.cos(heading))


def _runs_along(lanelet_id: int, x: float, y: float, facing: float) -> bool:
    """Whether the map point ``(x, y)``, facing *facing* (map frame, rad),
    runs along *lanelet_id*, however far from its centreline.

    It runs along it facing within :data:`_MAX_CANDIDATE_TURN` of the
    heading of a segment of the centreline near the foot -- the foot's
    segment, the one either side, or one within
    :data:`_CANDIDATE_HEADING_REACH_M` along it -- or, on a crosswalk or a
    walkway (:data:`_WALKED_SUBTYPES`), of its opposite: a pedestrian
    walking over one against the way it is drawn is on it, and not on a turn
    that happens to run that way under it.  Generous, so as never to miss
    the lanelet the point is on (a car 1 m or 2 m off a turn drawn in few
    segments projects onto one 20 to 30 degrees round from the one it is
    beside): a lanelet it counts that the point is not on can only make
    :func:`lane_lateral` disagree, and read nothing."""
    attributes = (
        MapManager.get_instance().lanelet_map.laneletLayer[lanelet_id].attributes
    )
    walked = "subtype" in attributes and (
        str(attributes["subtype"]) in _WALKED_SUBTYPES
    )
    xy, arcs = _centreline(lanelet_id)
    segment, _dist, s, _heading, _t = foot_on_polyline(xy, arcs, x, y)
    deltas = np.diff(xy, axis=0)
    near = (arcs[1:] >= s - _CANDIDATE_HEADING_REACH_M) & (
        arcs[:-1] <= s + _CANDIDATE_HEADING_REACH_M
    )
    near[max(segment - 1, 0) : segment + 2] = True
    near &= np.hypot(deltas[:, 0], deltas[:, 1]) > 0.0
    headings = np.arctan2(deltas[near, 1], deltas[near, 0])
    turns = np.abs(np.remainder(headings - facing + math.pi, math.tau) - math.pi)
    if walked:
        turns = np.minimum(turns, math.pi - turns)
    return bool(np.any(turns <= _MAX_CANDIDATE_TURN))


def _candidates(x: float, y: float, facing: float, placed: int) -> "list[int]":
    """The lanelets the map point ``(x, y)``, facing *facing* (map frame,
    rad), may be on, *placed* (where :func:`.transform.to_lanelet2` put it)
    first: every one holding it that it runs along (:func:`_runs_along`),
    however far it is from the centreline.  None is dropped for being
    further off than another: the lanelet a car 1.1 m off its own
    centreline is on was, where another overlapping it read the car on it
    (at a junction's exit, a fork's start).  Two lanes side by side a car
    straddles read it the same.

    None where it runs along no lanelet holding it -- a pedestrian crossing
    the road off a crosswalk, a car across its lane: it is in no lane to be
    measured in, and is not measured, rather than read against the lanelet
    it is placed on whichever way that runs.  A pedestrian on a crosswalk,
    walking along it either way, may be on the crosswalk, which is in no
    lane (:func:`_across`); one facing within :data:`_MAX_CANDIDATE_TURN`
    of a road lanelet holding it too (near a kink of the crosswalk, or
    turned to the traffic) may be on that lanelet as well."""
    return [
        lanelet_id
        for lanelet_id in _holding(x, y, placed)
        if _runs_along(lanelet_id, x, y, facing)
    ]


def _across(
    chain: _Chain,
    source_lanelet: int,
    source_xy: "tuple[float, float]",
    facing: float,
    target_xy: "tuple[float, float]",
    target_lanelet: int,
    in_its_lane: bool = False,
) -> Optional[LaneLateral]:
    """:func:`lane_lateral` on the source's lane *chain*, built from
    *source_lanelet*, for a source facing *facing* (map frame, rad) and a
    target on *target_lanelet*, or ``None``; with *in_its_lane*, ``None``
    unless *target_lanelet* is on the lane itself there."""
    if len(chain.xy) < 2:
        return None
    source_s, source_t, source_heading = _on(source_lanelet, *source_xy)
    here = chain.origin + source_s
    # As far as the lane is followed from the source, each way: 200 m, not
    # past where it comes back round, nor where it has turned back from the
    # way the source faces.
    at = int(np.searchsorted(chain.arcs, here, side="right")) - 1
    at = min(max(at, 0), len(chain.turning) - 1)
    low, high = _looped(source_lanelet, chain, at)
    reference = float(chain.turning[at]) + math.remainder(
        facing - float(chain.turning[at]), math.tau
    )
    turned = np.abs(chain.turning - reference) > _MAX_CHAIN_TURN
    back = np.nonzero(turned[:at])[0]
    if len(back):
        low = max(low, int(back[-1]) + 1)
    ahead = np.nonzero(turned[at:])[0]
    if len(ahead):
        high = min(high, at + int(ahead[0]) + 1)
    xy, arcs = chain.xy[low:high], chain.arcs[low:high]
    if len(xy) < 2:
        return None
    segment, dist, s, heading, t = foot_on_polyline(xy, arcs, *target_xy)
    if abs(s - here) > _MAX_CHAIN_METRES:
        return None
    if s <= float(arcs[0]) or s >= float(arcs[-1]):
        # Level with an end of the lane: ``t`` is from its end segment's
        # line, extended, so this is how far past the end along it.
        if math.sqrt(max(0.0, dist * dist - t * t)) > _ABREAST_OVERSHOOT_M:
            return None
    # The target is read against the lanelet of the lane it is abreast of,
    # or the one before or after it: their lanelets are cut at different
    # places in lanes side by side.
    index = int(chain.owner[low + segment])
    near: "set[int]" = set()
    for chain_id in chain.ids[max(index - 1, 0) : index + 2]:
        near |= {chain_id} if in_its_lane else _beside(chain_id)
    if target_lanelet not in near:
        return None
    if _turn(_on(target_lanelet, *target_xy)[2], heading) > _MAX_TARGET_TURN:
        # The lane the other way.
        return None
    return LaneLateral(
        offset=t - source_t,
        source_left=_left_in_carla(source_heading),
        target_left=_left_in_carla(heading),
    )


def _loaded_mgrs_offset() -> "Optional[tuple[float, float]]":
    """The loaded map's MGRS offset, or ``None`` when no map is loaded
    (:class:`MapManager` sets it with the map): the one condition
    :func:`lane_lateral` warns of (:func:`_warn_without_map`), told from a
    ``RuntimeError`` reading the map raises for anything else."""
    try:
        return MapManager.get_instance().mgrs_offset
    except RuntimeError:
        return None


def lane_lateral(
    source: CarlaWorldPose, target: CarlaWorldPose, *, in_its_lane: bool = False
) -> Optional[LaneLateral]:
    """Return how far *target* is across *source*'s lane from *source*.

    The source's lane is one line of lanelets (:func:`_chain`): the ones it
    drives on without changing lanes, ahead of it straight on and behind it
    straight back, as far as :data:`_MAX_CHAIN_METRES` each way, and cut
    where it has turned more than :data:`_MAX_CHAIN_TURN` from the way the
    source faces or comes back round.

    The target is projected onto the lane's centreline, the nearest foot.
    It is measured when its lanelet is on the lane there, or in a lane beside
    it (the routing graph's neighbours), and does not run the other way.  The
    answer is the difference of their offsets from the lane's centreline,
    the lane's left positive: a target in the lane to its left reads about a
    lane's width.  With *in_its_lane*, only a target in the lane itself is
    measured, not one in a lane beside it: what scenario_simulator_v2 reads
    with its default routing, which changes no lanes.

    Each of the two may be on any lanelet holding it that it runs along
    (:func:`_candidates`): where lanelets overlap -- a junction, where turns
    merge into its exit, a fork's start, a seam -- on more than one, and
    each lane built from a lanelet the source may be on, with each lanelet
    the target may be on, must read the target, within :data:`_AGREE_M` of
    the others; the one built from the lanelet :func:`.transform.to_lanelet2`
    places the source on answers.  Where they do not all agree, it is not
    measured: what lane the source is in is not known there.  Where either
    runs along no lanelet holding it -- a pedestrian crossing the road, a
    car across its lane -- it is in no lane, and is not measured either.  A
    crosswalk or a walkway is walked either way: a pedestrian on one, facing
    along it either way, may be on it, and it is in no lane -- unless the
    pedestrian also faces along a road lanelet holding it.

    Returns:
        A :class:`LaneLateral`, or ``None`` -- as :func:`lane_separation`
        answers for two no chain of roads joins -- when no map is loaded,
        either cannot be located on it, the target is in neither the
        source's lane nor (unless *in_its_lane*) a lane beside it where it
        is abreast of it (the
        lane the other way, the crossing road, a road the lane does not go
        on along, a crosswalk), either runs along no lanelet holding it, is
        past either end of the lane, or the lanelets either may be on do not
        all read the same.
    """
    mgrs_offset = _loaded_mgrs_offset()
    if mgrs_offset is None:
        _warn_without_map()
        return None
    try:
        placed = int(to_lanelet2(source).lanelet_id)
        target_placed = int(to_lanelet2(target).lanelet_id)
        source_xy = carla_xy_to_map(source.x, source.y, mgrs_offset)
        target_xy = carla_xy_to_map(target.x, target.y, mgrs_offset)
        facing = -math.radians(source.yaw)
        sources = _candidates(*source_xy, facing, placed)
        targets = _candidates(*target_xy, -math.radians(target.yaw), target_placed)
        if not sources or not targets:
            return None
        readings: "list[LaneLateral]" = []
        for source_lanelet in sources:
            chain = _chain(source_lanelet)
            for target_lanelet in targets:
                reading = _across(
                    chain,
                    source_lanelet,
                    source_xy,
                    facing,
                    target_xy,
                    target_lanelet,
                    in_its_lane,
                )
                if reading is None:
                    return None
                readings.append(reading)
    except Exception:
        logger.debug(
            "lane-coordinate lateral distance: (%.2f, %.2f) or (%.2f, %.2f) "
            "could not be located on a lanelet",
            source.x,
            source.y,
            target.x,
            target.y,
        )
        return None
    offsets = [reading.offset for reading in readings]
    if max(offsets) - min(offsets) > _AGREE_M:
        return None
    if placed in sources:
        return readings[sources.index(placed) * len(targets)]
    return readings[0]
