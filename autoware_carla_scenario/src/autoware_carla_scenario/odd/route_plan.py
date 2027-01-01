"""Plan a scenario's route on the Lanelet2 map before it runs.

The route-planning half of :mod:`~autoware_carla_scenario.odd.route`, which
re-exports everything here under the same names: where a route starts, the
poses it passes through and where it ends (:class:`PlannedRoute`), and the
lanelets it drives on, with the metres driven on each (:func:`plan_route`),
as the shortest path in the map's routing graph, lane changes allowed.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional, Sequence


if TYPE_CHECKING:
    from lanelet2.core import ConstLanelet, LaneletMap
    from lanelet2.routing import LaneletPath, RoutingGraph

    from ..coordinate.poses import Lanelet2Pose
    from ..scenario_base import BaseScenario

logger = logging.getLogger(__name__)

__all__ = [
    "PlannedRoute",
    "RouteError",
    "onto_the_road",
    "plan_route",
    "route_lanelets",
    "route_poses",
]


class RouteError(ValueError):
    """A route that cannot be planned: no goal, an unknown lanelet, no path."""

    def __init__(self, message: str) -> None:
        super().__init__(message)


@dataclass(frozen=True)
class PlannedRoute:
    """Where a route starts, the lanelets it passes through, and where it ends.

    Args:
        start: The ego's initial pose.
        goal: Where it is routed to.  ``None`` cannot be planned.
        via: Poses the route passes through, in order (their lanelets).
        name: What the report calls it.

    Each pose's ``lanelet_id`` is a whole number (``460`` or ``460.0``);
    planning refuses a bool or ``460.9`` with a :class:`RouteError` rather
    than reading it as lanelet 1 or 460 (#4097).
    """

    start: "Lanelet2Pose"
    goal: Optional["Lanelet2Pose"] = None
    via: Sequence["Lanelet2Pose"] = ()
    name: str = ""

    @classmethod
    def of_scenario(cls, scenario: "BaseScenario", name: str = "") -> "PlannedRoute":
        """The route a scenario's ego will be given: spawn, waypoints, goal.

        Read before ``setup()``, so a goal or waypoints the scenario only
        derives there are not known yet.

        Raises:
            RouteError: if the scenario has no spawn pose.
        """
        # Read once; a duck-typed scenario may not have the attribute at all.
        try:
            spawn: Optional[Lanelet2Pose] = scenario._spawn_pose
        except AttributeError:
            spawn = None
        if spawn is None:
            raise RouteError(
                f"{type(scenario).__name__} names no spawn pose to start a route at"
            )
        return cls(
            start=spawn,
            goal=scenario.goal_pose,
            via=tuple(scenario.waypoint_poses),
            name=name or type(scenario).__name__,
        )


def _lanelet(lanelet_map: LaneletMap, lanelet_id: int, what: str) -> ConstLanelet:
    """The lanelet *lanelet_id* (a pose's, which nothing checked before) names.

    The id is a whole number, as map_fit checks one (#2089): ``int()`` alone
    truncated ``460.9`` to lanelet 460 and read ``True`` as lanelet 1 (#4097).

    Raises:
        RouteError: naming *what*, for an id that is no whole number or a
            lanelet not in the map.
    """
    # map_fit pulls in omegaconf, which importing the odd package does not.
    from ..map_fit import _lanelet_id  # noqa: PLC0415

    try:
        # A plain int, as int() gave: an IntEnum is no id to report.
        whole = int(_lanelet_id(f"the {what}'s lanelet id", lanelet_id))
    except ValueError as exc:
        raise RouteError(str(exc)) from exc
    layer = lanelet_map.laneletLayer
    if not layer.exists(whole):
        raise RouteError(f"the {what} names lanelet {whole}, not in the map")
    # A Lanelet, held as the routing graph's ConstLanelets are.
    lanelet: ConstLanelet = layer[whole]
    return lanelet


def route_lanelets(
    route: PlannedRoute,
    lanelet_map: LaneletMap,
    routing_graph: RoutingGraph,
    *,
    bidirectional: bool = False,
) -> list[ConstLanelet]:
    """The lanelets of *route*, in order, from its start to its goal.

    Each leg (start to the first waypoint, ... to the goal) is the shortest
    path in *routing_graph*, lane changes allowed.  A leg that ends behind
    where it begins on the same lanelet goes round a loop back to it, so the
    lanelet is in the route twice; so does one that ends behind where it
    begins on a lane beside it, which changing lanes there would reach
    driving backwards (#2807).  A *bidirectional* graph -- a pedestrian's
    -- has every lanelet both ways round: a leg may end on a lanelet
    inverted, and the first may start on one.

    Raises:
        RouteError: if the route has no goal, names a lanelet the map does
            not have, or a leg has no path (a leg that ends behind where it
            begins has none when there is no loop back round).
    """
    path: list[ConstLanelet] = []
    for leg in _legs(route, lanelet_map, routing_graph, bidirectional, False):
        # Each leg starts on the lanelet the last one ended on.
        path.extend(leg.lanelets[1:] if path else leg.lanelets)
    return path


def plan_route(
    route: PlannedRoute,
    lanelet_map: LaneletMap,
    routing_graph: RoutingGraph,
) -> list[tuple[int, float]]:
    """The lanelets of *route*, in order, with the metres driven on each.

    The lanelets are :func:`route_lanelets`'s, and the metres those
    :func:`route_poses` drives on each: a lane change splits the stretch the
    two lanelets run side by side at the point it crosses.

    Raises:
        RouteError: if the route has no goal, names a lanelet the map does
            not have, or a leg has no path.
    """
    planned: list[tuple[int, float]] = []
    for leg in _legs(route, lanelet_map, routing_graph, False, False):
        spans = _driven(leg, _lengths(leg.lanelets), routing_graph)
        for i, (lanelet, (begin, end)) in enumerate(zip(leg.lanelets, spans)):
            if i == 0 and planned:
                # Where the last leg ended: the same lanelet, driven on.
                lanelet_id, metres = planned[-1]
                planned[-1] = (lanelet_id, metres + (end - begin))
            else:
                planned.append((int(lanelet.id), end - begin))
    return planned


def route_poses(
    route: PlannedRoute,
    lanelet_map: LaneletMap,
    routing_graph: RoutingGraph,
    step: float,
    *,
    bidirectional: bool = False,
    straight_legs: bool = False,
) -> list[Lanelet2Pose]:
    """Poses every *step* metres along *route*, from its start to its goal.

    The centrelines of each leg's lanelets, sampled, each leg ending on its
    waypoint and the last on the goal.  A lane change is driven across the
    middle of the two lanelets side by side -- unless the leg begins past it,
    when it crosses where the leg begins, or ends before it, when it crosses
    abreast of where the leg ends: the poses leave the first lanelet there and
    join the second abreast of it -- or, where the second ends before that
    point, the lanelet after it that lies abreast (#4407) -- so they never run
    back.  With *straight_legs* a leg *routing_graph* has no path for is its
    end pose alone, for whatever follows the poses to go straight there;
    without, it is a :class:`RouteError`.

    Raises:
        RouteError: as :func:`route_lanelets`.
    """
    poses: list[Lanelet2Pose] = []
    for leg in _legs(route, lanelet_map, routing_graph, bidirectional, straight_legs):
        if not leg.lanelets:
            _add(poses, leg.end)
            continue
        lengths = _lengths(leg.lanelets)
        spans = _driven(leg, lengths, routing_graph)
        last = len(leg.lanelets) - 1
        for i, lanelet in enumerate(leg.lanelets):
            begin, end = spans[i]
            if i == 0:
                # Where the leg begins, even when it changes lanes right there.
                _add(poses, _pose_at(lanelet, lengths[i], begin))
            u = begin
            while u < end:
                _add(poses, _pose_at(lanelet, lengths[i], u))
                u += step
            if i == last:
                _add(poses, _pose_at(lanelet, lengths[i], end))
    return poses


def _tangent(line: Any, s: float) -> float:
    """The heading (radians) of the 2D *line* at *s* metres along it."""
    import lanelet2  # noqa: PLC0415

    geometry = lanelet2.geometry
    length = geometry.length(line)
    a = geometry.interpolatedPointAtDistance(line, min(max(s - 0.5, 0.0), length))
    b = geometry.interpolatedPointAtDistance(line, min(max(s + 0.5, 0.0), length))
    return math.atan2(b.y - a.y, b.x - a.x)


#: How far (metres) past either end of a lanelet a point still counts as
#: abreast of it (:func:`onto_the_road`): a lanelet's ends meet the next's.
_ABREAST_M = 0.5


#: How far (metres) off a shoulder the road lanelet its route starts from
#: may be, when none shares a bound with it (:func:`onto_the_road`).
_ONTO_THE_ROAD_M = 5.0


def onto_the_road(
    origin: Lanelet2Pose, lanelet_map: LaneletMap, routing_graph: RoutingGraph
) -> Lanelet2Pose:
    """*origin*, or, where *routing_graph* has no way on from its lanelet
    -- a road shoulder (``subtype=road_shoulder``), which the traffic
    rules give no vehicle passage along; not a crosswalk or a walkway -- the point abreast of it on the road lanelet beside it, which
    the route then starts from (or goes through, or ends at), its ``t`` how
    far left of that lanelet's centreline *origin* is.

    A route that starts parked on a shoulder had no lanes at all; from the
    lane beside it the route is one it is a lane off, as a mission planner
    plans it. The lanelet beside is the one
    sharing the shoulder's left or right bound, else the nearest within
    :data:`_ONTO_THE_ROAD_M`, of those running the ego's way there (not
    the oncoming lane across a median shoulder); *origin* itself when there
    is none.

    A waypoint or goal on a shoulder had no route to it either: the route
    goes through, or ends, abreast of it on the road.
    """
    import lanelet2  # noqa: PLC0415

    from ..coordinate import Lanelet2Pose as Pose  # noqa: PLC0415

    layer = lanelet_map.laneletLayer
    passable = routing_graph.passableLaneletSubmap().laneletLayer
    lanelet_id = int(origin.lanelet_id)
    if passable.exists(lanelet_id):
        return origin
    here = layer[lanelet_id]
    subtype = here.attributes["subtype"] if "subtype" in here.attributes else ""
    if subtype != "road_shoulder":
        # A crosswalk or a walkway is no place for a vehicle to stop off
        # the road: left as it is, for the route to be refused there.
        return origin
    geometry = lanelet2.geometry
    centre = geometry.to2D(here.centerline)
    on_centre = geometry.interpolatedPointAtDistance(centre, float(origin.s))
    tangent = _tangent(centre, float(origin.s))
    t = float(getattr(origin, "t", 0.0) or 0.0)
    point = type(on_centre)(
        on_centre.x - t * math.sin(tangent), on_centre.y + t * math.cos(tangent)
    )
    heading = tangent + float(getattr(origin, "heading", 0.0) or 0.0)

    def along(lanelet: Any) -> bool:
        """Whether *lanelet* runs the ego's way where it is abreast of it --
        and it is abreast of it: past either end the offset read off it
        would be the distance to that end, not across."""
        line = geometry.to2D(lanelet.centerline)
        at = geometry.toArcCoordinates(line, point).length
        if not -_ABREAST_M <= at <= geometry.length(line) + _ABREAST_M:
            return False
        turn = _tangent(line, at) - heading
        return math.cos(turn) > 0.0

    bounds = {abs(int(here.leftBound.id)), abs(int(here.rightBound.id))}
    beside = [
        lanelet
        for lanelet in passable
        if bounds & {abs(int(lanelet.leftBound.id)), abs(int(lanelet.rightBound.id))}
        and along(lanelet)
    ]
    if not beside:
        beside = [
            lanelet
            for distance, lanelet in geometry.findNearest(passable, point, 8)
            if distance <= _ONTO_THE_ROAD_M and along(lanelet)
        ]
    if not beside:
        return origin
    road = min(
        beside, key=lambda lanelet: geometry.distance(geometry.to2D(lanelet), point)
    )
    line = geometry.to2D(road.centerline)
    arc = geometry.toArcCoordinates(line, point)
    s = min(max(arc.length, 0.0), geometry.length(line))
    return Pose(lanelet_id=int(road.id), s=s, t=float(arc.distance))


def _onto_the_road_of(lanelet_map: LaneletMap, routing_graph: RoutingGraph) -> Any:
    """What moves a route's stop onto the road (:func:`onto_the_road`), on
    *lanelet_map*, once :func:`_lanelet` has found its lanelet there (or
    raised a :class:`RouteError` naming *what* it is); a graph that cannot
    say which lanelets are passable leaves every stop where it is."""
    passable = hasattr(routing_graph, "passableLaneletSubmap")

    def road(pose: Lanelet2Pose, what: str) -> Lanelet2Pose:
        _lanelet(lanelet_map, pose.lanelet_id, what)
        if not passable:
            return pose
        try:
            return onto_the_road(pose, lanelet_map, routing_graph)
        except Exception:  # noqa: BLE001 -- planned from where it is, as before
            logger.debug("Could not find the road beside the %s", what, exc_info=True)
            return pose

    return road


@dataclass
class _Leg:
    """From *begin* to *end*, on *lanelets* -- none for a leg to go straight."""

    begin: Lanelet2Pose
    end: Lanelet2Pose
    lanelets: list[ConstLanelet]


def _legs(
    route: PlannedRoute,
    lanelet_map: LaneletMap,
    routing_graph: RoutingGraph,
    bidirectional: bool,
    straight_legs: bool,
) -> list[_Leg]:
    """The legs of *route*: start to the first waypoint, ... to the goal."""
    if route.goal is None:
        raise RouteError("no goal: the route cannot be planned")
    road = _onto_the_road_of(lanelet_map, routing_graph)
    start = road(route.start, "start")
    stops: list[tuple[Lanelet2Pose, str]] = [(start, "start")]
    for i, pose in enumerate(route.via, 1):
        stops.append((road(pose, f"waypoint {i}"), f"waypoint {i}"))
    goal: Lanelet2Pose = road(route.goal, "goal")
    stops.append((goal, "goal"))

    here = _lanelet(lanelet_map, start.lanelet_id, "start")
    # Which way round the lanelet the next leg starts on is travelled: set by
    # the leg that ended on it, and free on a bidirectional graph until then.
    free = bidirectional
    legs: list[_Leg] = []
    for (begin, _), (end, what) in zip(stops, stops[1:]):
        there = _lanelet(lanelet_map, end.lanelet_id, what)
        starts = [here, here.invert()] if free else [here]
        ends = [there, there.invert()] if bidirectional else [there]
        found: list[ConstLanelet] = []
        behind = False
        if there.id != here.id:
            found, behind = _other_lanelet_leg(routing_graph, starts, ends, begin, end)
        else:
            found = _same_lanelet_leg(routing_graph, starts, ends, begin, end)
        if not found:
            if not straight_legs:
                if there.id == here.id:
                    message = (
                        f"no route from lanelet {here.id} back round to itself "
                        f"({what} is behind)"
                    )
                elif behind:
                    message = (
                        f"no route from lanelet {here.id} round to lanelet "
                        f"{there.id} ({what} is behind, beside it)"
                    )
                else:
                    message = (
                        f"no route from lanelet {here.id} to lanelet {there.id} "
                        f"({what})"
                    )
                raise RouteError(message)
            legs.append(_Leg(begin, end, found))
            here, free = there, bidirectional
            continue
        legs.append(_Leg(begin, end, found))
        here, free = found[-1], False
    return legs


def _same_lanelet_leg(
    routing_graph: RoutingGraph,
    starts: Sequence[ConstLanelet],
    ends: Sequence[ConstLanelet],
    begin: Lanelet2Pose,
    end: Lanelet2Pose,
) -> list[ConstLanelet]:
    """A leg from *begin* to *end* on the same lanelet, or none.

    The lanelet alone when *end* is not behind *begin* the way one of *starts*
    is travelled; otherwise round a loop back to it: from the lanelet, or a
    lane it changes to as any other leg may, along the shortest path from a
    lanelet that follows that one to one of *ends*.  Compared by length, as
    :func:`_shortest_leg` compares.
    """
    for start in starts:
        length = _lengths([start])[0]
        at = _along(start, length, _clamp(begin.s, length))
        if _along(start, length, _clamp(end.s, length)) >= at:
            return [start]
    return _round_leg(routing_graph, starts, ends)


#: How far behind where a leg's last lane changes begin its end may be,
#: abreast on the lane it ends on, and still be reached by changing lanes
#: (m): the lanes beside one another are not quite parallel.
_ABREAST_TOLERANCE = 0.5


def _other_lanelet_leg(
    routing_graph: RoutingGraph,
    starts: Sequence[ConstLanelet],
    ends: Sequence[ConstLanelet],
    begin: Lanelet2Pose,
    end: Lanelet2Pose,
) -> tuple[list[ConstLanelet], bool]:
    """A leg from *begin* to *end* on another lanelet, or none, and whether
    *end* is behind *begin*.

    The shortest path from one of *starts* to one of *ends* -- unless it
    ends with lane changes to *end*, and *end* is behind where it entered
    them, abreast (#2807): changing lanes there would drive backwards.  Such a path is
    passed over for another of *starts* or *ends*, and with none left the
    leg goes round a loop to *end*, as :func:`_same_lanelet_leg` goes:
    *end* is behind.  The lane changes a path makes after following a
    lanelet are entered at that lanelet's beginning (:func:`_runs_back`).
    """
    best: list[ConstLanelet] = []
    best_length = 0.0
    behind = False
    for start in starts:
        for there in ends:
            lanelets = _shortest_leg(routing_graph, [start], [there])
            if not lanelets:
                continue
            if _runs_back(lanelets, begin, end, routing_graph):
                behind = True
                continue
            length = sum(_lengths(lanelets))
            if not best or length < best_length:
                best, best_length = lanelets, length
    if best or not behind:
        return best, False
    return _round_leg(routing_graph, starts, ends), True


def _runs_back(
    lanelets: Sequence[ConstLanelet],
    begin: Lanelet2Pose,
    end: Lanelet2Pose,
    routing_graph: RoutingGraph,
) -> bool:
    """Whether the leg from *begin* to *end* along *lanelets* ends with lane
    changes to a point behind where it entered them.

    The last run of lane changes is entered at *begin* when it starts on
    the first lanelet, else at the beginning of the lanelet it starts on,
    reached by following the one before.  It is behind when either of two
    comparisons says so: that point carried abreast across each lane
    changed to and compared with *end* on the last lanelet, or *end*
    carried back across them and compared with that point on the first.
    Abreast is clamped to each lane's ends, which can only hide a point
    behind, never make one: carried forward it is hidden where a lane of
    the run is shorter than the point is far along (it ends abreast of
    less), carried back where a lane beside starts earlier (staggered).
    """
    last = len(lanelets) - 1
    first = last
    while first > 0 and lanelets[first].id not in {
        ll.id for ll in routing_graph.following(lanelets[first - 1])
    }:
        first -= 1
    if first == last:
        # Not reached by a lane change: no run of them to end behind.
        return False
    lengths = _lengths(lanelets)
    u = (
        _along(lanelets[first], lengths[first], _clamp(begin.s, lengths[first]))
        if first == 0
        else 0.0
    )
    at = _along(lanelets[last], lengths[last], _clamp(end.s, lengths[last]))
    forward = u
    for i in range(first, last):
        forward = _abreast(
            lanelets[i], lengths[i], forward, lanelets[i + 1], lengths[i + 1]
        )
    if at < forward - _ABREAST_TOLERANCE:
        return True
    back = at
    for i in range(last - 1, first - 1, -1):
        back = _abreast(lanelets[i + 1], lengths[i + 1], back, lanelets[i], lengths[i])
    return back < u - _ABREAST_TOLERANCE


def _round_leg(
    routing_graph: RoutingGraph,
    starts: Sequence[ConstLanelet],
    ends: Sequence[ConstLanelet],
) -> list[ConstLanelet]:
    """The shortest leg round a loop from one of *starts* to one of *ends*,
    or none: from the lanelet, or a lane it changes to, along the shortest
    path from a lanelet that follows that one."""
    best: list[ConstLanelet] = []
    best_length = 0.0
    for start in starts:
        # Leave the lanelet ahead, never by lane changes alone: changing out
        # and back is beside the begin, not round to behind it.
        for lanes in _lane_changes_from(routing_graph, start):
            for following in routing_graph.following(lanes[-1]):
                rest = _shortest_leg(routing_graph, [following], ends)
                if not rest:
                    continue
                lanelets = lanes + rest
                length = sum(_lengths(lanelets))
                if not best or length < best_length:
                    best, best_length = lanelets, length
    return best


def _lane_changes_from(
    routing_graph: RoutingGraph, lanelet: ConstLanelet
) -> list[list[ConstLanelet]]:
    """*lanelet* alone, then each run of lane changes from it, left and right:
    ``[lanelet, left]``, ``[lanelet, left, left of that]``, ..."""
    runs: list[list[ConstLanelet]] = [[lanelet]]
    for right in (False, True):
        lanes: list[ConstLanelet] = [lanelet]
        while True:
            beside = (
                routing_graph.right(lanes[-1])
                if right
                else routing_graph.left(lanes[-1])
            )
            if beside is None or any(ll.id == beside.id for ll in lanes):
                break
            lane: ConstLanelet = beside
            lanes = lanes + [lane]
            runs.append(lanes)
    return runs


def _shortest_leg(
    routing_graph: RoutingGraph,
    starts: Sequence[ConstLanelet],
    ends: Sequence[ConstLanelet],
) -> list[ConstLanelet]:
    """The shortest of the paths from any of *starts* to any of *ends*, or none.

    Compared by length, which is the cost Lanelet2 routes by by default.
    """
    best: list[ConstLanelet] = []
    best_length = 0.0
    for start in starts:
        for end in ends:
            leg: Optional[LaneletPath] = routing_graph.shortestPath(start, end)
            if leg is None:
                continue
            found: LaneletPath = leg
            lanelets = list(found)
            length = sum(_lengths(lanelets))
            if not best or length < best_length:
                best, best_length = lanelets, length
    return best


def _spans(leg: _Leg, lengths: Sequence[float]) -> list[tuple[float, float]]:
    """``(begin, end)`` metres along each lanelet of *leg*, the way it is
    travelled: the first from the leg's begin on, the last up to its end."""
    last = len(leg.lanelets) - 1
    spans: list[tuple[float, float]] = []
    for i, lanelet in enumerate(leg.lanelets):
        length = lengths[i]
        begin = _along(lanelet, length, _clamp(leg.begin.s, length)) if i == 0 else 0.0
        end = (
            _along(lanelet, length, _clamp(leg.end.s, length)) if i == last else length
        )
        spans.append((begin, max(begin, end)))
    return spans


def _driven(
    leg: _Leg, lengths: Sequence[float], routing_graph: RoutingGraph
) -> list[tuple[float, float]]:
    """``(begin, end)`` metres driven along each lanelet of *leg*, the way it
    is travelled: its :func:`_spans`, cut where a lane change crosses.

    A lanelet left by a lane change is left at its middle -- or where it is
    entered (the leg's begin, or where a lane change joined it), when that
    is past the middle, or abreast of where the leg ends, when that is
    before it -- and the lanelet changed to is joined abreast of that point,
    no further on than the leg ends on it.  Where the lane changed to ends
    before that point, it is joined on the lanelet of the leg after it that
    lies abreast (:func:`_join`), and the lanelets wholly behind the point
    are not driven: an empty span at their end (#4407).
    """
    spans = _spans(leg, lengths)
    changes = _lane_changes(leg.lanelets, routing_graph)
    last = len(leg.lanelets) - 1
    # How far each lanelet may be driven: to its span's end, and on one left
    # by a lane change no further than abreast of how far the next may be --
    # back through a run of lane changes to where the leg ends.
    limits = [end for _begin, end in spans]
    for i in range(last - 1, -1, -1):
        if changes[i][1]:
            back = _abreast(
                leg.lanelets[i + 1],
                lengths[i + 1],
                limits[i + 1],
                leg.lanelets[i],
                lengths[i],
            )
            limits[i] = min(limits[i], back)
    driven: list[tuple[float, float]] = []
    # The lanelet a lane change joins (-1: none yet), and where along it.
    target = -1
    joined = 0.0
    for i, lanelet in enumerate(leg.lanelets):
        begin, end = spans[i]
        _before, after = changes[i]
        if i < target:
            # Wholly behind where the lane change joins the lanelets after it.
            driven.append((end, end))
            continue
        if i == target:
            begin = min(max(begin, joined), end)
        if after:
            # At the middle, though not behind where the lanelet is entered
            # nor past how far it may be driven; joined abreast of that, even
            # when it is the middle: half of a lanelet of another length is
            # not beside it, and joining there would run back or skip ahead.
            end = max(begin, min(limits[i], lengths[i] / 2.0))
            target, joined = _join(leg.lanelets, lengths, i, end, routing_graph)
            joined = min(joined, limits[target])
        driven.append((begin, end))
    return driven


def _join(
    lanelets: Sequence[ConstLanelet],
    lengths: Sequence[float],
    i: int,
    u: float,
    routing_graph: RoutingGraph,
) -> tuple[int, float]:
    """``(j, metres along lanelets[j])`` where a lane change from *u* metres
    along ``lanelets[i]`` joins the lanelets after it: abreast of that point
    on ``lanelets[i + 1]`` -- or, where that lane ends more than
    :data:`~autoware_carla_scenario.trajectory.relative_lane.ABREAST_MARGIN_M`
    before the point and the next lanelet follows it, on along the lane to
    the first lanelet the point is not past the end of (#4407), as
    :func:`~autoware_carla_scenario.trajectory.relative_lane.walk_abreast`
    walks, though only along the leg's lanelets."""
    # Imported here, as _lengths imports.
    from ..trajectory.relative_lane import (  # noqa: PLC0415
        ABREAST_MARGIN_M,
        _overrun,
    )

    x, y = _point(lanelets[i], lengths[i], u)
    j = i + 1
    joined = _onto(lanelets[j], lengths[j], x, y)
    while (
        j + 1 < len(lanelets)
        and joined >= lengths[j] - ABREAST_MARGIN_M
        and _overrun(_mapped(lanelets[j]), x, y) > ABREAST_MARGIN_M
        and lanelets[j + 1].id in {ll.id for ll in routing_graph.following(lanelets[j])}
    ):
        j += 1
        joined = _onto(lanelets[j], lengths[j], x, y)
    return j, joined


def _abreast(
    lanelet: ConstLanelet,
    length: float,
    u: float,
    beside: ConstLanelet,
    beside_length: float,
) -> float:
    """Metres along *beside*, the way it is travelled, abreast of *u* metres
    along *lanelet*: where that centreline point projects onto its centreline."""
    x, y = _point(lanelet, length, u)
    return _onto(beside, beside_length, x, y)


def _mapped(lanelet: ConstLanelet) -> ConstLanelet:
    """*lanelet* as mapped, not inverted: ``s`` is measured on it."""
    return lanelet.invert() if lanelet.inverted() else lanelet


def _point(lanelet: ConstLanelet, length: float, u: float) -> tuple[float, float]:
    """The centreline point *u* metres along *lanelet*, the way it is travelled."""
    # Imported here, as _lengths imports.
    from ..trajectory.relative_lane import _centreline, _point_at  # noqa: PLC0415

    return _point_at(_centreline(_mapped(lanelet)), _along(lanelet, length, u))


def _onto(lanelet: ConstLanelet, length: float, x: float, y: float) -> float:
    """Metres along *lanelet*, the way it is travelled, where ``(x, y)``
    projects onto its centreline, clamped to its ends."""
    # Imported here, as _lengths imports.
    from ..trajectory.relative_lane import _arc  # noqa: PLC0415

    s, _t = _arc(_mapped(lanelet), x, y)
    return _along(lanelet, length, min(s, length))


def _lane_changes(
    path: Sequence[ConstLanelet], routing_graph: RoutingGraph
) -> list[tuple[bool, bool]]:
    """For each lanelet of *path*: whether it is reached by a lane change, and
    whether it is left by one, rather than to and from a lanelet that follows."""
    steps = [
        path[i + 1].id not in {ll.id for ll in routing_graph.following(path[i])}
        for i in range(len(path) - 1)
    ]
    return [
        (i > 0 and steps[i - 1], i < len(steps) and steps[i]) for i in range(len(path))
    ]


def _lengths(lanelets: Sequence[ConstLanelet]) -> list[float]:
    """The centreline length of each of *lanelets* (m)."""
    # Imported here: trajectory.model, which relative_lane imports, imports
    # the conditions, which import traffic.base, which names PlannedRoute.
    from ..trajectory.relative_lane import _length  # noqa: PLC0415

    return [_length(lanelet) for lanelet in lanelets]


def _along(lanelet: ConstLanelet, length: float, value: float) -> float:
    """``s`` <-> metres the way *lanelet* is travelled: the same unless it is
    travelled backwards (inverted), as a pedestrian may walk it."""
    return length - value if lanelet.inverted() else value


def _pose_at(lanelet: ConstLanelet, length: float, u: float) -> Lanelet2Pose:
    from ..coordinate.poses import Lanelet2Pose  # noqa: PLC0415

    return Lanelet2Pose(lanelet_id=int(lanelet.id), s=_along(lanelet, length, u))


def _add(poses: list[Lanelet2Pose], pose: Lanelet2Pose) -> None:
    """Append *pose* unless it is the last one again (where legs meet)."""
    if not poses or poses[-1] != pose:
        poses.append(pose)


def _clamp(s: float, length: float) -> float:
    return min(max(float(s), 0.0), length)
