"""A route match laid on its map: route s to lanelet poses and back.

:class:`RouteFrame` is the route's *reference line*: the centrelines of its
lanelets end to end, from ``start_s`` on the first to ``end_s`` on the last,
with route s running along it.  It answers the two questions everything else
asks -- where is route s (:meth:`RouteFrame.locate`, :meth:`RouteFrame.point`)
and how far along is this point (:meth:`RouteFrame.project`).  Projecting a
point measures its progress *along the route*, whichever lane beside the route
it is in: a vehicle that changed onto a parallel lane is abreast of the same
route s.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import replace
from typing import TYPE_CHECKING, Optional

from ..trajectory.relative_lane import (
    _centreline,
    _heading_at,
    _length,
    _point_at,
    advance_along_lane,
)
from .geometry import (
    Crosswalk,
    MapFeatures,
    _project_on_segment,
    _segment_intersection,
    shared_lead,
)
from .model import (
    BEND_HALF_WINDOW_M,
    BEND_STEP_M,
    JunctionSegmentSpec,
    KerbPassSpec,
    RouteMatch,
)
from .stop_index import light_clearance_m

if TYPE_CHECKING:
    from lanelet2.core import ConstLanelet, LaneletMap
    from lanelet2.routing import RoutingGraph

__all__ = ["RouteFrame", "kerb_pass_fits", "road_users_fit"]

#: How far (m) either side of the last answer :meth:`RouteFrame.project` looks
#: when it is given one.
PROJECT_WINDOW_M = 40.0
#: Farther than this (m) from the route within the window, a projection
#: searches the whole route instead (a few lane widths).
PROJECT_FALLBACK_M = 12.0


class RouteFrame:
    """A :class:`~.model.RouteMatch` on the lanelet map it was found on.

    Raises:
        ValueError: If the match names a lanelet the map does not have.
    """

    match: RouteMatch
    map: LaneletMap
    graph: RoutingGraph
    features: MapFeatures
    lanelets: list[ConstLanelet]
    _offsets: list[float]
    _xs: list[float]
    _ys: list[float]
    _arc: list[float]
    #: Route s of the anchors placed on the map (route.positions), by text.
    anchors: dict[str, float]
    #: The route search's road user passing the ego on its kerb side
    #: (``route.kerb_pass``): what a pose's ``offset=kerb_pass`` reads.
    kerb_pass: Optional[KerbPassSpec]
    #: The length (m) of the ego the route stops (the route search's
    #: ``ego_length_m``; ``None`` the nominal car): how far short of a lane
    #: segment's end a stop line it ends at may lie
    #: (:func:`~.stop_index.light_clearance_m`), read as the search reads it.
    ego_length_m: Optional[float]

    def __init__(
        self,
        match: RouteMatch,
        lanelet_map: LaneletMap,
        routing_graph: RoutingGraph,
        *,
        features: Optional[MapFeatures] = None,
        kerb_pass: Optional[KerbPassSpec] = None,
        ego_length_m: Optional[float] = None,
    ) -> None:
        self.match = match
        self.kerb_pass = kerb_pass
        self.ego_length_m = ego_length_m
        self.map = lanelet_map
        self.graph = routing_graph
        # The map's own, where it has them (MapManager.features), so the
        # route reads a lanelet's answers once with the rest of the run.
        if features is None or features.map is not lanelet_map:
            features = MapFeatures(lanelet_map, routing_graph)
        self.features = features
        self.lanelets = []
        for lanelet_id in match.lanelet_ids:
            try:
                # A Lanelet, held as the routing graph's ConstLanelets are.
                lanelet: ConstLanelet = lanelet_map.laneletLayer[int(lanelet_id)]
                self.lanelets.append(lanelet)
            except Exception as exc:  # noqa: BLE001 -- lanelet2 raises its own
                raise ValueError(
                    f"the route names lanelet {lanelet_id}, which this map does "
                    "not have"
                ) from exc
        # Route s of each lanelet's start (its own s = 0).
        self._offsets = []
        travelled = -match.start_s
        for lanelet in self.lanelets:
            self._offsets.append(travelled)
            travelled += _length(lanelet)
        # The reference line, sampled at the lanelets' own points.
        xs: list[float] = []
        ys: list[float] = []
        arc: list[float] = []
        for index, lanelet in enumerate(self.lanelets):
            points = _centreline(lanelet)
            along = 0.0
            for i, (x, y) in enumerate(points):
                if i:
                    along += math.hypot(x - points[i - 1][0], y - points[i - 1][1])
                s = self._offsets[index] + along
                if arc and s <= arc[-1] + 1e-9:
                    continue
                xs.append(x)
                ys.append(y)
                arc.append(s)
        self._xs, self._ys, self._arc = xs, ys, arc
        self.anchors = {}

    @property
    def length(self) -> float:
        """The route's length (m)."""
        return self.match.length

    # -- route s to the map ----------------------------------------------------

    def locate(self, s: float, *, one_way_ahead: bool = False) -> tuple[int, float]:
        """``(lanelet_id, s)`` of route s *s*.

        Before the route's start the lane is followed backwards from it, past
        its end forwards, the straightest way (as a
        :class:`~autoware_carla_scenario.trajectory.RelativeLanePose` is).
        With *one_way_ahead*, past the end only while one lanelet follows
        (:func:`~autoware_carla_scenario.trajectory.relative_lane.advance_along_lane`):
        a route pose there is placed on the way the lane goes on, or refused.

        Raises:
            ValueError: If that runs off the map, or, with *one_way_ahead*,
                past the end comes to a lanelet that several follow.
        """
        if s < 0.0:
            return advance_along_lane(
                self.map, self.graph, self.match.lanelet_ids[0], self.match.start_s, s
            )
        if s > self.length:
            return advance_along_lane(
                self.map,
                self.graph,
                self.match.lanelet_ids[-1],
                self.match.end_s,
                s - self.length,
                one_way_ahead=one_way_ahead,
            )
        index = max(0, bisect.bisect_right(self._offsets, s) - 1)
        lanelet = self.lanelets[index]
        return int(lanelet.id), min(
            max(s - self._offsets[index], 0.0), _length(lanelet)
        )

    def point(self, s: float) -> tuple[float, float, float]:
        """``(x, y, heading)`` of route s *s* on the reference line, map frame."""
        lanelet_id, along = self.locate(s)
        points = _centreline(self.map.laneletLayer[lanelet_id])
        x, y = _point_at(points, along)
        return x, y, _heading_at(points, along)

    def narrowest_lane(
        self, start: float, end: float
    ) -> Optional[tuple[float, int, float]]:
        """``(width, lanelet_id, route s)`` of the narrowest point of the
        route's lanes between route s *start* and *end*, outside junctions;
        ``None`` where there is none (all junction).

        A lane's width is measured at each point of its centreline (the
        map's own points, no sampling of ours) in range: the distance to its
        left bound plus that to its right bound.
        """
        best: Optional[tuple[float, int, float]] = None
        for index, lanelet in enumerate(self.lanelets):
            if self.features.is_junction(lanelet):
                continue
            points = _centreline(lanelet)
            along = 0.0
            for i, (x, y) in enumerate(points):
                if i:
                    along += math.hypot(x - points[i - 1][0], y - points[i - 1][1])
                s = self._offsets[index] + along
                if s < start - 1e-9 or s > end + 1e-9:
                    continue
                lx, ly = self.features.nearest_on(lanelet.leftBound, x, y)
                rx, ry = self.features.nearest_on(lanelet.rightBound, x, y)
                width = math.hypot(lx - x, ly - y) + math.hypot(rx - x, ry - y)
                if best is None or width < best[0]:
                    best = (width, int(lanelet.id), s)
        return best

    def tightest_bend(
        self,
        start: float,
        end: float,
        half_window_m: float = BEND_HALF_WINDOW_M,
        step_m: float = BEND_STEP_M,
    ) -> Optional[tuple[float, int, float]]:
        """``(radius, lanelet_id, route s)`` of the tightest bend of the
        route's reference line between route s *start* and *end*, junctions
        included; ``None`` where the line runs straight throughout (or is
        too short to read a bend on).

        The bend at route s ``s`` is the radius of the circle through the
        line's points at ``s - half_window_m``, ``s`` and ``s + half_window_m``
        (:data:`~.model.BEND_HALF_WINDOW_M`), read every *step_m*: not a
        vertex's own angle, which a map's noise sets, but the turn the line
        makes over a wheelbase or so, which a vehicle following it has to
        make.  The window may reach past *start* and *end*, over the route's
        lanelets; a point whose window runs off the reference line is not
        read.
        """
        first = max(start, self._arc[0] + half_window_m)
        last = min(end, self._arc[-1] - half_window_m)
        if last < first:
            return None
        count = int(math.floor((last - first) / step_m + 1e-9))
        stations = [first + i * step_m for i in range(count + 1)]
        if stations[-1] < last - 1e-9:
            stations.append(last)
        best: Optional[tuple[float, float]] = None
        for s in stations:
            ax, ay, _ = self.reference(s - half_window_m)
            bx, by, _ = self.reference(s)
            cx, cy, _ = self.reference(s + half_window_m)
            radius = _circumradius(ax, ay, bx, by, cx, cy)
            if radius is not None and (best is None or radius < best[0]):
                best = (radius, s)
        if best is None:
            return None
        radius, s = best
        return radius, self.locate(s)[0], s

    def route_s_of(self, lanelet_id: int, s: float) -> float:
        """Route s of the lanelet pose ``(lanelet_id, s)``, clamped to the route.

        On a lanelet of the route, the inverse of :meth:`locate` -- the first
        pass, where the route passes that lanelet more than once.  On one
        beside it, the route s its centreline point there is abreast of
        (:meth:`project`), the progress a
        :class:`~autoware_carla_scenario.conditions.RouteProgressCondition`
        measures there.

        Raises:
            ValueError: If the map has no such lanelet.
        """
        for index, lanelet in enumerate(self.lanelets):
            if int(lanelet.id) == int(lanelet_id):
                along = min(max(s, 0.0), _length(lanelet))
                return min(max(self._offsets[index] + along, 0.0), self.length)
        try:
            other = self.map.laneletLayer[int(lanelet_id)]
        except Exception as exc:  # noqa: BLE001 -- lanelet2 raises its own
            raise ValueError(f"the map has no lanelet {lanelet_id}") from exc
        x, y = _point_at(_centreline(other), s)
        return self.project(x, y)[0]

    def reference(self, s: float) -> tuple[float, float, float]:
        """``(x, y, heading)`` of route s *s* on the cached reference line.

        What :meth:`point` gives, read off the line :meth:`project` searches
        rather than the lanelet's centreline: no lanelet is looked up, so it is
        cheap enough for every tick.  Clamped to the reference line, not to
        the route: the line runs over the route's whole lanelets, from the
        first one's start (route s ``-start_s``, before route s 0) to the last
        one's end (past :attr:`length`), and an *s* beyond it is held at its
        nearer end.
        """
        arc = self._arc
        i = min(max(bisect.bisect_right(arc, s) - 1, 0), len(arc) - 2)
        x0, y0 = self._xs[i], self._ys[i]
        x1, y1 = self._xs[i + 1], self._ys[i + 1]
        span = arc[i + 1] - arc[i]
        f = min(max((s - arc[i]) / span, 0.0), 1.0) if span > 0.0 else 0.0
        return x0 + f * (x1 - x0), y0 + f * (y1 - y0), math.atan2(y1 - y0, x1 - x0)

    # -- the map to route s ----------------------------------------------------

    def project(
        self, x: float, y: float, near: Optional[float] = None
    ) -> tuple[float, float]:
        """``(s, distance)``: route s of the point nearest ``(x, y)``, and how far.

        Clamped to the route.  *near* first restricts the search to
        :data:`PROJECT_WINDOW_M` either side of it, so a route that passes the
        same place twice answers with the pass that is meant; when the point
        is more than :data:`PROJECT_FALLBACK_M` from the route there -- the
        entity was teleported, or *near* is stale -- the whole route is
        searched and the nearer answer taken.
        """
        if near is not None:
            windowed = self._nearest(
                x, y, (near - PROJECT_WINDOW_M, near + PROJECT_WINDOW_M)
            )
            if windowed[0] <= PROJECT_FALLBACK_M:
                return self._clamped(windowed)
            whole = self._nearest(x, y, None)
            return self._clamped(min(windowed, whole))
        return self._clamped(self._nearest(x, y, None))

    def project_within(
        self, x: float, y: float, start: float, end: float
    ) -> tuple[float, float]:
        """``(s, distance)`` as :meth:`project` gives, the search held to route
        s *start* to *end* (no fallback to the whole route): where the route
        passes the same place twice, the pass on that stretch."""
        return self._clamped(self._nearest(x, y, (start, end)))

    def _clamped(self, found: tuple[float, float]) -> tuple[float, float]:
        gap, s = found
        if gap is math.inf:
            return 0.0, math.inf
        return min(max(s, 0.0), self.length), gap

    def _nearest(
        self, x: float, y: float, window: Optional[tuple[float, float]]
    ) -> tuple[float, float]:
        """``(distance, s)`` of the nearest reference-line point, within the
        window (route s from, to; ``None``: the whole line)."""
        best = (math.inf, 0.0)
        first, stop = self._segments(window)
        arc = self._arc
        for i in range(first, stop):
            f, _px, _py, gap = _project_on_segment(
                self._xs[i], self._ys[i], self._xs[i + 1], self._ys[i + 1], x, y
            )
            if gap < best[0]:
                best = (gap, arc[i] + f * (arc[i + 1] - arc[i]))
        return best

    def _segments(self, window: Optional[tuple[float, float]]) -> tuple[int, int]:
        """``(first, stop)``: the range of reference-line segments that reach
        into *window* (route s from, to; ``None``: every segment)."""
        arc = self._arc
        if window is None:
            return 0, len(arc) - 1
        start, end = window
        # From the one ending at or past its start to the last one starting at
        # or before its end (arc does not decrease).
        first = max(bisect.bisect_left(arc, start) - 1, 0)
        stop = min(bisect.bisect_right(arc, end), len(arc) - 1)
        return first, stop

    def crossing_with(
        self,
        points: list[tuple[float, float]],
        within: Optional[tuple[float, float]] = None,
        fork: bool = False,
    ) -> Optional[tuple[float, float]]:
        """``(route s, distance along points)`` where the reference line first
        crosses the polyline *points* (map frame) going along the route, or
        ``None`` where they do not cross.

        *within* (route s from, to) holds the search to that stretch of the
        route -- a junction's own (:meth:`junction_stretch`) where the route
        passes it twice; ``None``, the whole line.

        *fork*: *points* forks off the reference line (a path from the
        ego's own lane, which is left out of it): the stretch they share
        from its start (:func:`~.geometry.shared_lead`), where they touch
        without crossing, is no crossing (#3179).
        """
        best: Optional[tuple[float, float]] = None
        lo = -math.inf
        hi = math.inf
        if within is not None:
            lo, hi = within
        arcs = [0.0]
        for k in range(1, len(points)):
            arcs.append(
                arcs[-1]
                + math.hypot(
                    points[k][0] - points[k - 1][0], points[k][1] - points[k - 1][1]
                )
            )
        first, stop = self._segments(within)
        lead = (
            shared_lead(points, self._xs[first : stop + 1], self._ys[first : stop + 1])
            if fork
            else -1
        )
        for i in range(first, stop):
            p0 = (self._xs[i], self._ys[i])
            p1 = (self._xs[i + 1], self._ys[i + 1])
            for j in range(len(points) - 1):
                found = _segment_intersection(p0, p1, points[j], points[j + 1])
                if found is None:
                    continue
                fractions: tuple[float, float] = found
                a, b = fractions
                if j <= lead:
                    continue  # on the stretch the path shares, or parts from it
                s = self._arc[i] + a * (self._arc[i + 1] - self._arc[i])
                if s < lo or s > hi:
                    continue
                along = arcs[j] + b * (arcs[j + 1] - arcs[j])
                if best is None or s < best[0]:
                    best = (s, along)
            if best is not None:
                # The first segment of the line that crosses: none later is
                # before it.
                return best
        return best

    def height(self, s: float) -> float:
        """The reference line's elevation at route s *s* (map frame, m)."""
        lanelet_id, along = self.locate(min(max(s, 0.0), self.length))
        points = [
            (float(p.x), float(p.y), float(p.z))
            for p in self.map.laneletLayer[lanelet_id].centerline
        ]
        travelled = 0.0
        for (x0, y0, z0), (x1, y1, z1) in zip(points, points[1:]):
            span = math.hypot(x1 - x0, y1 - y0)
            if span > 0.0 and travelled + span >= along:
                return z0 + (z1 - z0) * max(0.0, (along - travelled) / span)
            travelled += span
        return points[-1][2]

    def junction_way(
        self, index: int
    ) -> tuple[list[ConstLanelet], Optional[ConstLanelet], Optional[ConstLanelet]]:
        """Junction *index*'s lanelets, and the lanelets it is entered from and left onto.

        The entry (exit) is the route's own lanelet before (after) it, or the
        straightest one the map has when the junction starts (ends) the route.

        Raises:
            ValueError: If the route has no such junction.
        """
        first, last = self._junction_lanelets(index)
        way = self.lanelets[first : last + 1]
        features = self.features
        entry: Optional[ConstLanelet] = None
        if first > 0:
            entry = self.lanelets[first - 1]
        else:
            entry = features.straightest_previous(way[0])
        exit_: Optional[ConstLanelet] = None
        if last + 1 < len(self.lanelets):
            exit_ = self.lanelets[last + 1]
        else:
            exit_ = features.straightest_following(way[-1])
        return way, entry, exit_

    def junction_stretch(self, index: int) -> tuple[float, float]:
        """Route s from the start of the lanelet junction *index* is entered
        from to the end of the one it is left onto (the reference line's
        start / end where the junction starts / ends the route): the stretch
        its anchors placed on the map (``junction:K:centre``,
        ``cross:K:...``) are looked for on, so that a route passing the same
        junction twice finds them on this pass.

        Raises:
            ValueError: If the route has no such junction.
        """
        first, last = self._junction_lanelets(index)
        start = self._offsets[max(first - 1, 0)]
        end = self._arc[-1]
        if last + 2 < len(self._offsets):
            end = self._offsets[last + 2]
        return start, end

    def lane_crosswalks(self, index: int) -> list[Crosswalk]:
        """The crosswalks across lane segment *index* (counting every
        segment, as ``segment:K:...`` does) away from the junctions it meets
        (:meth:`~.geometry.MapFeatures.lane_crosswalks`), each ``u`` the
        route s where the route crosses it; ordered by it.

        Raises:
            ValueError: If the route has no such segment, or it is a junction.
        """
        segments = self.match.segments
        if not 0 <= index < len(segments) or segments[index].kind != "lane":
            raise ValueError(f"the route has no lane segment {index}")
        segment = segments[index]
        first = sum(len(s.lanelet_ids) for s in segments[:index])
        last = first + len(segment.lanelet_ids) - 1
        found = self.features.lane_crosswalks(
            self.lanelets[first : last + 1],
            segment.start - self._offsets[first],
            segment.end - self._offsets[last],
        )
        return [replace(c, u=segment.start + c.u) for c in found]

    def _junction_lanelets(self, index: int) -> tuple[int, int]:
        """Indices (in :attr:`lanelets`) of junction *index*'s first and last lanelets."""
        segment = self.match.junction(index)
        ids = list(self.match.lanelet_ids)
        first = ids.index(segment.lanelet_ids[0])
        return first, first + len(segment.lanelet_ids) - 1


def ego_placement(
    frame: RouteFrame,
    spawn_s: float,
    goal: bool,
    goal_margin: float,
    *,
    d_lane: int = 0,
    side: str = "left",
    ego_width_m: Optional[float] = None,
    ego_length_m: Optional[float] = None,
    ego_path_radius_m: Optional[float] = None,
) -> tuple[tuple[int, float], Optional[tuple[int, float]]]:
    """``((lanelet, s) of the ego's spawn, (lanelet, s) of its goal or None)``.

    The spawn is *spawn_s* metres along the route, then *d_lane* same-direction
    lanes across (``+1`` one towards *side*, ``-1`` one away; *side* one of
    :data:`~.model.PLACEMENT_SIDES`, read at the spawn), as a ``lane`` route
    vertex's ``d_lane`` and ``side`` are; the goal *goal_margin* before the
    route's end, or further back, clear of a traffic light's stop line ahead
    for an ego *ego_length_m* long (:func:`goal_clear_of_stop_lines`). A spawn across the lanes must still reach the goal: the
    routing graph must have a route (lane changes included) from the one to
    the other.  With *ego_width_m*, every lane of the route between the
    spawn and the goal (the route's end without one), outside junctions, must
    be at least that wide (:meth:`RouteFrame.narrowest_lane`, #4295).  With
    *ego_path_radius_m* (the circle the ego's rear axle's centre draws at
    full lock, :attr:`~.model.RouteSearchSpec.ego_path_radius_m`), the route
    between them, junctions included, must bend no tighter
    (:meth:`RouteFrame.tightest_bend`).

    Raises:
        ValueError: If the spawn is not on the route, not before the goal, has
            no lane *d_lane* across, or cannot reach the goal from there; or
            *side* is named by the traffic where nothing tells it; or a
            lane of the route is narrower than *ego_width_m*; or the route
            bends tighter than *ego_path_radius_m*.
    """
    # Every comparison with a NaN is false: without this, a NaN spawn_s
    # passes both checks below and locate() puts it on the last lanelet.
    if not math.isfinite(spawn_s) or spawn_s < 0.0:
        raise ValueError(f"ego_spawn_s must be finite and not negative, got {spawn_s}")
    if not math.isfinite(goal_margin) or goal_margin < 0.0:
        raise ValueError(
            f"ego_goal_margin must be finite and not negative, got {goal_margin}"
        )
    if spawn_s > frame.length:
        raise ValueError(
            f"ego_spawn_s {spawn_s:g} m is past the end of the route "
            f"({frame.length:.1f} m)"
        )
    spawn = frame.locate(spawn_s)
    abreast = spawn
    if d_lane:
        # Imported here: positions imports this module.
        from .positions import _shift, _towards  # noqa: PLC0415

        sign = _towards(frame, side, *spawn)
        spawn = _shift(frame, spawn[0], spawn[1], sign * d_lane)
    if not goal:
        _check_lane_width(frame, spawn_s, frame.length, ego_width_m)
        _check_turning(frame, spawn_s, frame.length, ego_path_radius_m)
        no_goal: Optional[tuple[int, float]] = None
        return spawn, no_goal
    goal_s = goal_clear_of_stop_lines(
        frame, max(0.0, frame.length - goal_margin), ego_length_m
    )
    if goal_s <= spawn_s:
        raise ValueError(
            f"the goal ({goal_s:.1f} m along the route) is not ahead of the "
            f"spawn ({spawn_s:g} m)"
        )
    _check_lane_width(frame, spawn_s, goal_s, ego_width_m)
    _check_turning(frame, spawn_s, goal_s, ego_path_radius_m)
    goal_at: Optional[tuple[int, float]] = frame.locate(goal_s)
    if d_lane and goal_at is not None:
        layer = frame.map.laneletLayer
        found = frame.graph.getRoute(layer[spawn[0]], layer[goal_at[0]])
        if found is None:
            raise ValueError(
                f"the ego's spawn {d_lane:+d} lane(s) towards the {side} "
                f"(lanelet {spawn[0]}) "
                f"has no route to the goal (lanelet {goal_at[0]})"
            )
        astray = _off_the_route(frame, spawn, abreast[0], goal_at, abs(d_lane))
        if astray is not None:
            raise ValueError(
                f"the ego's spawn {d_lane:+d} lane(s) towards the {side} "
                f"(lanelet {spawn[0]}) reaches the goal (lanelet {goal_at[0]}) "
                f"only by going round, through lanelet {astray}: the map allows "
                "no lane change onto the route there (lane_change=no)"
            )
        if _merges_into_the_route(frame, spawn, goal_at):
            # The ego's own lane runs into the route (a lane that merges):
            # it reaches the goal without changing lanes, so a spawn across
            # the lanes asks for a lane change there is none of. Held to its lane while it signalled, it drifted out of it
            # as the lane bent into the route's (NIFLCL-0-1 #2/#4, #4272).
            raise ValueError(
                f"the ego's spawn {d_lane:+d} lane(s) towards the {side} "
                f"(lanelet {spawn[0]}) runs into the route: it reaches the "
                f"goal (lanelet {goal_at[0]}) without changing lanes"
            )
    return spawn, goal_at


def _check_lane_width(
    frame: RouteFrame, start: float, end: float, ego_width_m: Optional[float]
) -> None:
    """Refuse a route a lane of which, between route s *start* and *end*
    outside junctions, is narrower than *ego_width_m* (``None``: no check)."""
    if ego_width_m is None:
        return
    narrowest = frame.narrowest_lane(start, end)
    if narrowest is not None and narrowest[0] < ego_width_m:
        width, lanelet_id, s = narrowest
        raise ValueError(
            f"lanelet {lanelet_id} is {width:.2f} m wide at route s {s:.1f} m, "
            f"narrower than the ego ({ego_width_m:.3f} m): it cannot be driven "
            "inside its lane"
        )


def _check_turning(
    frame: RouteFrame, start: float, end: float, radius_m: Optional[float]
) -> None:
    """Refuse a route that bends, between route s *start* and *end*
    (junctions included), tighter than the circle of *radius_m* the ego's
    rear axle's centre draws at full lock (``None``: no check;
    :meth:`RouteFrame.tightest_bend`)."""
    if radius_m is None:
        return
    tightest = frame.tightest_bend(start, end)
    if tightest is not None and tightest[0] < radius_m:
        radius, lanelet_id, s = tightest
        raise ValueError(
            f"the route bends on a {radius:.2f} m radius at route s {s:.1f} m "
            f"(lanelet {lanelet_id}), tighter than the ego turns ({radius_m:.3f} "
            "m, its rear axle's centre at full lock): it cannot follow the route "
            "there"
        )


def _circumradius(
    ax: float, ay: float, bx: float, by: float, cx: float, cy: float
) -> Optional[float]:
    """The radius of the circle through the three points; ``None`` when they
    are in a line (or two coincide)."""
    cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    ab = math.hypot(bx - ax, by - ay)
    bc = math.hypot(cx - bx, cy - by)
    ca = math.hypot(ax - cx, ay - cy)
    if abs(cross) <= 1e-12 * max(ab * ca, 1e-12) or min(ab, bc) <= 1e-9:
        return None
    return ab * bc * ca / (2.0 * abs(cross))


def _lane_widths(
    features: MapFeatures, lanelet: ConstLanelet
) -> list[tuple[float, float, float]]:
    """``(x, y, width)`` at each point of *lanelet*'s centreline (the map's
    own points): the distance to its left bound plus that to its right
    bound, as :meth:`RouteFrame.narrowest_lane` measures a lane."""
    out: list[tuple[float, float, float]] = []
    for x, y in _centreline(lanelet):
        lx, ly = features.nearest_on(lanelet.leftBound, x, y)
        rx, ry = features.nearest_on(lanelet.rightBound, x, y)
        out.append((x, y, math.hypot(lx - x, ly - y) + math.hypot(rx - x, ry - y)))
    return out


def _interior_foot(
    points: list[tuple[float, float]], x: float, y: float
) -> Optional[tuple[float, float]]:
    """``(distance, heading)`` from ``(x, y)`` to the polyline *points*, where
    its foot falls inside the polyline (not clamped to either end): a point
    beyond either end is not beside it.  ``None`` when it is beyond."""
    best: Optional[tuple[float, float]] = None
    last = len(points) - 2
    for k, ((x0, y0), (x1, y1)) in enumerate(zip(points, points[1:])):
        f, _px, _py, gap = _project_on_segment(x0, y0, x1, y1, x, y)
        # Clamped to the polyline's first or last point: beyond its end.
        if (k == 0 and f <= 0.0) or (k == last and f >= 1.0):
            continue
        if best is None or gap < best[0]:
            best = (gap, math.atan2(y1 - y0, x1 - x0))
    return best


def road_users_fit(
    frame: RouteFrame,
    segments: tuple[object, ...],
    spawn_s: float,
    goal_s: float,
    ego_width_m: Optional[float],
    road_user_width_m: Optional[float],
) -> None:
    """Refuse a match on which a road user the scenario drives does not fit.

    * One along the ego's own lanes (*road_user_width_m*): a lane of the
      route between route s *spawn_s* and *goal_s*, outside junctions, is
      narrower than it (:meth:`RouteFrame.narrowest_lane`).
    * One along a junction path (a :class:`~.model.JunctionPathSpec` of
      *segments* with a ``width_m``; the path a crossing pose takes,
      :func:`~.positions.crossing_path`): a lane of the path (the lanelet it
      enters from, its junction lanelets, the one it leaves onto), outside
      the junction, is narrower than it; or, with *ego_width_m*, a lanelet
      of the path is a neighbour of one of the ego's route (they share a
      bound, either way: the lane beside it, oncoming or alongside) and a
      point of its centreline beside that lanelet's centreline (its foot
      not past either end) is nearer it than half the two widths: the two
      cannot pass side by side there.  Lanes that only cross, fork or merge
      share no bound, and meet in time, not abreast.

    Raises:
        ValueError: Naming the road user, the lanelet and the widths.
    """
    if road_user_width_m is not None:
        narrowest = frame.narrowest_lane(spawn_s, goal_s)
        if narrowest is not None and narrowest[0] < road_user_width_m:
            width, lanelet_id, s = narrowest
            raise ValueError(
                f"lanelet {lanelet_id} is {width:.2f} m wide at route s {s:.1f} m, "
                f"narrower than the road user on the ego's lanes "
                f"({road_user_width_m:.3f} m)"
            )
    # Imported here: positions imports this module.
    from .positions import _chosen_member, _ego_lanelets  # noqa: PLC0415

    features = frame.features
    junction = -1
    for segment in segments:
        if not isinstance(segment, JunctionSegmentSpec):
            continue
        junction += 1
        for path in segment.paths:
            if path.width_m is None:
                continue
            chosen = _chosen_member(
                frame, junction, path.approach, path.turn, path.path, path.private
            )
            lanelets, _before = features.path_lanelets(
                chosen.lanelet, _ego_lanelets(frame, junction)
            )
            where = f"the road user on the path from the {path.approach} turning {path.turn}"
            for lanelet in lanelets:
                if features.is_junction(lanelet):
                    continue
                for _x, _y, width in _lane_widths(features, lanelet):
                    if width < path.width_m:
                        raise ValueError(
                            f"lanelet {int(lanelet.id)} is {width:.2f} m wide, narrower "
                            f"than {where} ({path.width_m:.3f} m)"
                        )
            if ego_width_m is None:
                continue
            need = 0.5 * (ego_width_m + path.width_m)
            ours_all = [(o, _bound_ids(o), _centreline(o)) for o in frame.lanelets]
            for theirs in lanelets:
                bounds = _bound_ids(theirs)
                points = _centreline(theirs)
                for ours, our_bounds, centre in ours_all:
                    if int(ours.id) == int(theirs.id) or not bounds & our_bounds:
                        continue
                    for x, y in points:
                        foot = _interior_foot(centre, x, y)
                        if foot is None or foot[0] >= need:
                            continue
                        raise ValueError(
                            f"{where} ({path.width_m:.3f} m) runs abreast of the ego "
                            f"({ego_width_m:.3f} m) on lanelets {int(theirs.id)} and "
                            f"{int(ours.id)} {foot[0]:.2f} m apart, centre to centre: "
                            f"nearer than half the two widths ({need:.2f} m)"
                        )


def kerb_pass_fits(
    frame: RouteFrame, kerb_pass: KerbPassSpec, spawn_s: float, goal_s: float
) -> None:
    """Refuse a match on which a road user passing the ego on its kerb side
    does not have the room *kerb_pass* asks for.

    The stretch is the ego's route from *kerb_pass*'s ``from_anchor`` plus
    ``from_ds`` (the spawn, route s *spawn_s*, without one) to its
    ``to_anchor`` plus ``to_ds`` (the goal, route s *goal_s*), held to the
    spawn and the goal.  At each point of
    the centreline of a lanelet of the route there (the map's own points,
    as :meth:`RouteFrame.narrowest_lane` measures), outside junctions, the
    room on the kerb side (:func:`~.positions.kerb_room`) must be at least
    :attr:`~.model.KerbPassSpec.need_m`.

    Raises:
        ValueError: Naming the lanelet, the route s and the two rooms, or
            saying the stretch is empty on this match.
    """
    # Imported here: positions imports this module.
    from .positions import kerb_room, route_anchor_s  # noqa: PLC0415

    start, end = spawn_s, goal_s
    if kerb_pass.from_anchor is not None:
        start = max(
            start, route_anchor_s(frame, kerb_pass.from_anchor) + kerb_pass.from_ds
        )
    if kerb_pass.to_anchor is not None:
        end = min(end, route_anchor_s(frame, kerb_pass.to_anchor) + kerb_pass.to_ds)
    if end < start:
        raise ValueError(
            f"the kerb pass's stretch is empty on this match: it would end at "
            f"route s {end:.1f} m, before it starts ({start:.1f} m)"
        )
    need = kerb_pass.need_m
    features = frame.features
    for index, lanelet in enumerate(frame.lanelets):
        if features.is_junction(lanelet):
            continue
        points = _centreline(lanelet)
        along = 0.0
        for i, (x, y) in enumerate(points):
            if i:
                along += math.hypot(x - points[i - 1][0], y - points[i - 1][1])
            s = frame._offsets[index] + along
            if s < start - 1e-9 or s > end + 1e-9:
                continue
            room = kerb_room(features, lanelet, along, kerb_pass.side)
            if room is not None and room < need:
                raise ValueError(
                    f"lanelet {int(lanelet.id)} has {room:.2f} m of room on its "
                    f"{kerb_pass.side} side at route s {s:.1f} m, less than the "
                    "kerb pass "
                    f"needs ({need:.3f} m: the ego's offset "
                    f"{kerb_pass.ego_offset_m:.3f} m, its half width "
                    f"{0.5 * kerb_pass.ego_width_m:.3f} m, the clearance "
                    f"{kerb_pass.clearance_m:.3f} m and the road user's width "
                    f"{kerb_pass.width_m:.3f} m)"
                )


def _bound_ids(lanelet: ConstLanelet) -> set[int]:
    """The ids of *lanelet*'s left and right bounds: a lanelet sharing one
    is its neighbour, either way."""
    return {int(lanelet.leftBound.id), int(lanelet.rightBound.id)}


def _lane_route(
    frame: RouteFrame,
    spawn: tuple[int, float],
    abreast: int,
    goal: tuple[int, float],
) -> list[ConstLanelet]:
    """The ego's lane route, the one a run plans
    (:func:`~autoware_carla_scenario.odd.route_plan.route_lanelets`): from
    *spawn* through the route's lanelets after *abreast* (the one beside the
    spawn), as waypoints, to *goal* (:func:`_off_the_route`).

    Raises:
        ValueError: If there is none.
    """
    from ..coordinate import Lanelet2Pose  # noqa: PLC0415
    from ..odd.route_plan import PlannedRoute, RouteError, route_lanelets  # noqa: PLC0415

    ids = [int(i) for i in frame.match.lanelet_ids]
    first = ids.index(abreast) + 1 if abreast in ids else 0
    last = ids.index(goal[0]) if goal[0] in ids else len(ids)
    planned = PlannedRoute(
        start=Lanelet2Pose(lanelet_id=spawn[0], s=spawn[1]),
        goal=Lanelet2Pose(lanelet_id=goal[0], s=goal[1]),
        via=[Lanelet2Pose(lanelet_id=i, s=0.0) for i in ids[first:last]],
    )
    try:
        return list(route_lanelets(planned, frame.map, frame.graph))
    except RouteError as error:
        raise ValueError(
            f"the ego's spawn (lanelet {spawn[0]}) has no lane route to the goal "
            f"through the route's lanelets: {error}"
        ) from error


def _merges_into_the_route(
    frame: RouteFrame, spawn: tuple[int, float], goal: tuple[int, float]
) -> bool:
    """Whether the ego's own lane, from *spawn*, runs into the route and on to
    *goal* without a lane change or a junction on the way: a lane that merges
    into the route's. A way round the block turns through a junction, and
    does not count."""
    layer = frame.map.laneletLayer
    path = frame.graph.shortestPath(
        layer[spawn[0]], layer[goal[0]], withLaneChanges=False
    )
    if path is None:
        return False
    on_route = {int(i) for i in frame.match.lanelet_ids}
    for lanelet in path:
        if int(lanelet.id) in on_route:
            # Joined; the rest is the route's own way to the goal.
            return True
        if frame.features.is_junction(lanelet):
            return False
    return False


def _beside_the_route(frame: RouteFrame, d_lane: int) -> set[int]:
    """The route's lanelets and those within *d_lane* lanes beside one of
    them."""
    near = {int(i) for i in frame.match.lanelet_ids}
    edge = set(near)
    graph = frame.graph
    for _ in range(d_lane):
        step: set[int] = set()
        for lanelet_id in edge:
            lanelet = frame.map.laneletLayer[lanelet_id]
            for way in ("left", "right", "adjacentLeft", "adjacentRight"):
                beside = getattr(graph, way)(lanelet)
                if beside is not None and int(beside.id) not in near:
                    step.add(int(beside.id))
        near |= step
        edge = step
    return near


def _off_the_route(
    frame: RouteFrame,
    spawn: tuple[int, float],
    abreast: int,
    goal: tuple[int, float],
    d_lane: int,
) -> Optional[int]:
    """The first lanelet of the ego's lane route that is neither the route's
    nor within *d_lane* lanes beside one of its lanelets; ``None`` when there
    is none.

    The lane route is the one a run plans
    (:func:`~autoware_carla_scenario.odd.route_plan.route_lanelets`): from
    *spawn* through the route's lanelets after *abreast* (the one beside the
    spawn), as waypoints, to *goal* -- as
    :meth:`~autoware_carla_scenario.declarative.DeclarativeScenario._send_ego_along`
    hands them. An ego spawned lanes across from the route
    (``ego_spawn_d_lane``) that the map lets change lanes onto it before the
    first waypoint moves across onto the route. Where it may not -- a line
    tagged ``lane_change=no``, as Autoware maps mark many dashed lines -- its
    route goes on along its own lane and round the block back onto the
    route's: there is no lane change in it to make or signal (#4166).
    """
    lanelets = _lane_route(frame, spawn, abreast, goal)
    near = _beside_the_route(frame, d_lane)
    for lanelet in lanelets:
        if int(lanelet.id) not in near:
            return int(lanelet.id)
    return None


def goal_clear_of_stop_lines(
    frame: RouteFrame, goal_s: float, ego_length_m: Optional[float] = None
) -> float:
    """*goal_s* (route s), or as far back from it as keeps where a vehicle
    stops for a traffic light at least
    :func:`~.stop_index.light_clearance_m` of *ego_length_m* ahead of the
    goal: the ego comes to rest as far as that short of a red light, so with
    the light nearer it would never reach its goal (#3776).

    The light is looked for along the route and, past its end, along any way
    on (:meth:`~.stop_index.StopLineIndex.clear_of_lights`): its stop line
    where it governs, or where a light with none is stopped for.  A stop
    sign's line is not: the vehicle stands there for a moment and goes on.
    """
    start = frame.match.start_s
    return (
        frame.features.stop_lines.clear_of_lights(
            frame.lanelets, start + goal_s, light_clearance_m(ego_length_m)
        )
        - start
    )
