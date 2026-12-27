"""Find the routes of a map that match a route search.

A match is a sequence of lanelets, each following the one before it in the
routing graph (no lane changes), cut into the search's segments in order:

* a **lane segment** covers one or more consecutive lanelets that are not
  junction lanelets; a **junction segment** one or more consecutive junction
  lanelets (up to :data:`~.model.MAX_JUNCTION_LANELETS`);
* segments meet at lanelet boundaries, with two exceptions that keep a
  segment's length within its range: a **first** lane segment may start
  part-way into its first lanelet, and a **last** lane segment may end
  part-way into its last one.

Which part of the road a match covers is fixed by these rules, so the same
road is found once, not once per lanelet it could start on:

* a first lane segment is grown *backwards* from where it ends as far as its
  ``length.max`` (or :data:`~.model.DEFAULT_SEGMENT_MAX_M`), and is cut there;
  shorter, it has to start where the road does -- after a junction, or where
  nothing precedes it -- because otherwise it would have grown further;
* a last lane segment is grown forwards the same way and ends at its maximum,
  at a junction, or where the road ends;
* every other lane segment covers whole lanelets, and its length is what they
  add up to;
* a first junction segment starts where its junction does, and a last one ends
  where it does.

Where the road forks, every branch is tried.  The search is a depth-first walk
from every lanelet that may start the first segment, by id, bounded by each
segment's maximum length and lanelet count and by
:data:`~.model.MAX_EXPANSIONS` steps in all; matches are sorted by their
lanelet ids, then by where they start and end, then by where their segments
meet.
"""

from __future__ import annotations

import logging
import math
import random
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

from ..kinematics.angle import normalize_angle_rad
from ..trajectory.relative_lane import (
    _VERTEX_TOLERANCE_M,
    _centreline,
    _heading_at,
)
from .geometry import (
    MapFeatures,
    map_features,
    _joined_centreline,
    junction_form,
    junction_turn,
    paths_from_left,
    polylines_cross,
)
from .model import (
    APPROACHES,
    MAX_EXPANSIONS,
    MAX_JUNCTION_LANELETS,
    MAX_LANELETS_PER_SEGMENT,
    STRAIGHT_MAX_TURN_DEG,
    JunctionSegmentSpec,
    LaneSegmentSpec,
    RouteMatch,
    RouteSearchSpec,
    RouteSegmentMatch,
    tristate_holds,
)
from .sight import require_background
from .stop_index import (
    STOP_KINDS,
    STOP_LINE_WINDOW_M,
    TRAFFIC_LIGHT,
    UNSIGNALISED_KINDS,
    light_clearance_m,
)

if TYPE_CHECKING:
    from pathlib import Path

    from lanelet2.core import ConstLanelet, LaneletMap, RegulatoryElement
    from lanelet2.routing import RoutingGraph

#: The lanelets of a lane segment near its end that its stop lines are read
#: over (:meth:`_Search._stop_window`), how far along them it ends, and how
#: far either side of that end a line counts.
_StopWindow = tuple[Sequence["ConstLanelet"], float, float]

# junction_turn is route.geometry's, re-exported where it used to be defined.
__all__ = ["find_route_matches", "junction_turn", "lane_shape", "search_features"]

logger = logging.getLogger(__name__)

# The light bulb arrow for the ego's turn through a junction (an Autoware
# map's ``arrow`` attribute; ``up`` is straight on).
_ARROW_OF_TURN = {"left": "left", "right": "right", "straight": "up"}


class _Exhausted(Exception):
    """The search ran out of steps."""

    def __init__(self) -> None:
        super().__init__()


def lane_shape(heading_change_rad: float) -> str:
    """``straight``, ``curved_left`` or ``curved_right`` of a net heading change."""
    degrees = math.degrees(heading_change_rad)
    if abs(degrees) <= STRAIGHT_MAX_TURN_DEG:
        return "straight"
    return "curved_left" if degrees > 0.0 else "curved_right"


def _net_heading_change(
    lanelets: list[ConstLanelet], start_s: float, stop_s: float
) -> float:
    """The heading change (rad, anticlockwise positive) along *lanelets*'
    centrelines, from *start_s* on the first to *stop_s* on the last: the
    turns from each centreline segment to the next added up, not wrapped,
    so a loop ramp turning 270 deg left reads +270 deg -- not the -90 deg
    its two end headings differ by (#3216).  Zero-length segments have no
    direction and are skipped, as :func:`_heading_at` skips them."""
    headings = [_heading_at(_centreline(lanelets[0]), start_s)]
    for i, lanelet in enumerate(lanelets):
        low = start_s if i == 0 else -math.inf
        high = stop_s - 1e-6 if i == len(lanelets) - 1 else math.inf
        travelled = 0.0
        points = _centreline(lanelet)
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            span = math.hypot(x1 - x0, y1 - y0)
            if span > 0.0 and travelled + span > low + _VERTEX_TOLERANCE_M:
                if travelled > high:
                    break
                headings.append(math.atan2(y1 - y0, x1 - x0))
            travelled += span
    headings.append(_heading_at(_centreline(lanelets[-1]), max(0.0, stop_s - 1e-6)))
    return sum(
        normalize_angle_rad(after - before)
        for before, after in zip(headings, headings[1:])
    )


@dataclass
class _Search:
    spec: RouteSearchSpec
    features: MapFeatures
    expansions: int = 0
    # Set by __post_init__; declared, but no part of what the dataclass
    # compares or shows.
    found: dict[tuple[tuple[int, ...], float, float, tuple[int, ...]], RouteMatch] = (
        field(init=False, repr=False, compare=False)
    )
    _junction_ok: dict[
        tuple[int, tuple[int, ...], Optional[int], Optional[int]], bool
    ] = field(init=False, repr=False, compare=False)
    #: Whether the lane before junction segment *k* ends at the stop line of
    #: the way in (:meth:`_junction_holds`), by *k*, the lane's lanelets,
    #: the way's and the exit.
    _entry_ok: dict[
        tuple[int, tuple[int, ...], tuple[int, ...], Optional[int]], bool
    ] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.found = {}
        self._junction_ok = {}
        self._entry_ok = {}

    @property
    def clearance(self) -> float:
        """How far (m) a route's end is kept short of where the ego stops for
        a traffic light (:func:`~.stop_index.light_clearance_m` of the
        search's ``ego_length_m``)."""
        return light_clearance_m(self.spec.ego_length_m)

    # -- the walk ------------------------------------------------------------

    def walk(self) -> Generator[None, None, None]:
        """Walk the map from each starting lanelet in turn, by id, yielding
        once each one's matches are in :attr:`found`: every match of a later
        starting lanelet sorts after them (its lanelet ids begin with its
        start), so a caller that has enough can stop."""
        first = self.spec.segments[0]
        for lanelet in sorted(
            self.features.map.laneletLayer, key=lambda ll: int(ll.id)
        ):
            if not self.features.is_road(lanelet) or not self.features.routable(
                lanelet
            ):
                # Not a road, or one the routing graph leaves out.
                continue
            junction = self.features.is_junction(lanelet)
            if first.kind == "lane" and junction:
                continue
            if (
                first.kind == "lane"
                and len(self.spec.segments) == 1
                and not self._starts_road(lanelet)
            ):
                # A lone lane segment starts where its road does.
                continue
            if first.kind == "junction":
                if not junction or any(
                    self.features.is_junction(p)
                    for p in self.features.previous(lanelet)
                ):
                    continue
            start: ConstLanelet = lanelet
            self._extend([start], 0, [0])
            yield

    def _step(self) -> None:
        self.expansions += 1
        if self.expansions > MAX_EXPANSIONS:
            raise _Exhausted()

    def _extend(self, path: list[ConstLanelet], k: int, starts: list[int]) -> None:
        """*path*'s last lanelet has just joined segment *k* (starting at ``starts[k]``)."""
        self._step()
        seg = self.spec.segments[k]
        if isinstance(seg, LaneSegmentSpec):
            self._extend_lane(path, k, starts, seg)
        else:
            assert isinstance(seg, JunctionSegmentSpec)
            self._extend_junction(path, k, starts, seg)

    def _successors(self, path: list[ConstLanelet]) -> list[ConstLanelet]:
        on = {int(ll.id) for ll in path}
        return [
            ll
            for ll in self.features.following(path[-1])
            if int(ll.id) not in on
            and self.features.is_road(ll)
            and self.features.routable(ll)
        ]

    def _extend_lane(
        self, path: list[ConstLanelet], k: int, starts: list[int], seg: LaneSegmentSpec
    ) -> None:
        f = self.features
        last_index = len(self.spec.segments) - 1
        lanelets = path[starts[k] :]
        total = sum(f.length(ll) for ll in lanelets)
        limit = seg.max_length
        minimum = seg.length.min or 0.0
        successors = self._successors(path)
        plain = [ll for ll in successors if not f.is_junction(ll)]

        if k == last_index:
            # Grown forwards: to its maximum, a junction, or the road's end.
            if total >= limit - 1e-9:
                end_s = f.length(path[-1]) - (total - limit)
                self._finish(path, starts, end_s)
                return
            ends_here = not plain or any(f.is_junction(ll) for ll in successors)
            if ends_here and total >= minimum - 1e-9:
                self._finish(path, starts, f.length(path[-1]))
            if len(lanelets) < MAX_LANELETS_PER_SEGMENT:
                for nxt in plain:
                    path.append(nxt)
                    self._extend(path, k, starts)
                    path.pop()
            return

        if k == 0:
            # Grown backwards from its end; past its maximum by more than its
            # first lanelet, it would start on a later one: found from there.
            if total - f.length(path[0]) >= limit - 1e-9:
                return
            fits = min(total, limit) >= minimum - 1e-9 and (
                total > limit - 1e-9 or self._starts_road(path[0])
            )
        else:
            if total > limit + 1e-9:
                return
            fits = total >= minimum - 1e-9
        nxt_seg = self.spec.segments[k + 1]
        openers = [
            nxt
            for nxt in successors
            if f.is_junction(nxt) == (nxt_seg.kind == "junction")
        ]
        # The stop lines first: asking them is cheap, the shape walks the
        # lanelets' headings.  Into a junction, its way is not known yet: a
        # stop line wanted must be on some way through it, and the way taken
        # is asked once it is known (:meth:`_junction_holds`).
        if fits and openers:
            into = nxt_seg.kind == "junction"
            window = self._stop_window(lanelets, None)
            openers = [
                nxt
                for nxt in openers
                if self._stop_lines_hold(
                    seg, window, (nxt,), then_any=into, only_yes=into
                )
            ]
        if fits and openers and self._lane_holds(path, starts, k, seg, None):
            for nxt in openers:
                path.append(nxt)
                self._extend(path, k + 1, starts + [len(path) - 1])
                path.pop()
        if len(lanelets) < MAX_LANELETS_PER_SEGMENT and (k == 0 or total < limit):
            for nxt in plain:
                path.append(nxt)
                self._extend(path, k, starts)
                path.pop()

    def _starts_road(self, lanelet: ConstLanelet) -> bool:
        """Whether a lane segment cannot be grown back past *lanelet*."""
        f = self.features
        return all(f.is_junction(p) or not f.is_road(p) for p in f.previous(lanelet))

    def _extend_junction(
        self,
        path: list[ConstLanelet],
        k: int,
        starts: list[int],
        seg: JunctionSegmentSpec,
    ) -> None:
        f = self.features
        last_index = len(self.spec.segments) - 1
        way = path[starts[k] :]
        successors = self._successors(path)
        if k == last_index:
            if not any(f.is_junction(ll) for ll in successors):
                exit_ = f.straightest_following(path[-1])
                if self._junction_holds(path, starts, k, seg, exit_):
                    self._finish(path, starts, f.length(path[-1]))
        else:
            nxt_seg = self.spec.segments[k + 1]
            for nxt in successors:
                if f.is_junction(nxt) != (nxt_seg.kind == "junction"):
                    continue
                if not self._junction_holds(path, starts, k, seg, nxt):
                    continue
                path.append(nxt)
                self._extend(path, k + 1, starts + [len(path) - 1])
                path.pop()
        if len(way) < MAX_JUNCTION_LANELETS:
            for nxt in successors:
                if f.is_junction(nxt):
                    path.append(nxt)
                    self._extend(path, k, starts)
                    path.pop()

    # -- segment properties --------------------------------------------------

    def _start_trim(self, path: list[ConstLanelet], starts: list[int]) -> float:
        """Where on the first lanelet the route starts."""
        first = self.spec.segments[0]
        if not isinstance(first, LaneSegmentSpec) or len(self.spec.segments) == 1:
            return 0.0
        end = starts[1] if len(starts) > 1 else len(path)
        total = sum(self.features.length(ll) for ll in path[:end])
        return max(0.0, total - first.max_length)

    def _lane_holds(
        self,
        path: list[ConstLanelet],
        starts: list[int],
        k: int,
        seg: LaneSegmentSpec,
        end_s: Optional[float],
    ) -> bool:
        """Whether lane segment *k* (ending at ``end_s`` on its last lanelet)
        fits, its stop lines aside (:meth:`_stop_lines_hold`)."""
        f = self.features
        end = starts[k + 1] if k + 1 < len(starts) else len(path)
        lanelets = path[starts[k] : end]
        for ll in lanelets:
            if not seg.lanes_left.contains(f.lanes_beside(ll, "left")):
                return False
            if not seg.lanes_right.contains(f.lanes_beside(ll, "right")):
                return False
            if seg.opposite_lane != "any" and not tristate_holds(
                seg.opposite_lane, f.opposite(ll) is not None
            ):
                return False
            if seg.opposite_lane_gap.is_set:
                gap = f.opposite_gap(ll)
                if gap is None or not seg.opposite_lane_gap.contains(gap):
                    return False
            if not tristate_holds(seg.private, f.is_private(ll)):
                return False
            if seg.speed_limit.is_set:
                limit = f.speed_limit_kmh(ll)
                if limit is not None and not seg.speed_limit.contains(limit):
                    return False
        if seg.shape != "any":
            last = lanelets[-1]
            stop_s = f.length(last) if end_s is None else end_s
            start_s = self._start_trim(path, starts) if k == 0 else 0.0
            turned = _net_heading_change(lanelets, start_s, stop_s)
            if lane_shape(turned) != seg.shape:
                return False
        if seg.crosswalk != "any":
            start_s = self._start_trim(path, starts) if k == 0 else 0.0
            crosswalks = f.lane_crosswalks(lanelets, start_s, end_s)
            if not tristate_holds(seg.crosswalk, bool(crosswalks)):
                return False
        return True

    def _stop_window(
        self,
        lanelets: Sequence[ConstLanelet],
        end_s: Optional[float],
        within: float = STOP_LINE_WINDOW_M,
    ) -> _StopWindow:
        """The lanelets of a lane segment over *lanelets*, ending ``end_s``
        along the last (its end: ``None``), that its stop lines are read
        over: those reaching within *within* (m; by default
        :data:`~.stop_index.STOP_LINE_WINDOW_M`) of its end, and the junction
        lanelets just before them (where a way through a junction starts
        counts for a line at its entry); with how far along them it ends and
        *within*."""
        f = self.features
        # How far the window's first lanelet starts before the window does.
        reach = (f.length(lanelets[-1]) if end_s is None else end_s) - within
        first = len(lanelets) - 1
        while first > 0 and reach <= 1e-6:
            first -= 1
            reach += f.length(lanelets[first])
        while first > 0 and f.is_junction(lanelets[first - 1]):
            first -= 1
        window = lanelets[first:]
        end = math.fsum(f.length(ll) for ll in window[:-1])
        end += f.length(window[-1]) if end_s is None else end_s
        return window, end, within

    def _stop_lines_hold(
        self,
        seg: LaneSegmentSpec,
        window: _StopWindow,
        after: Sequence[ConstLanelet] = (),
        *,
        then_any: bool = False,
        only_yes: bool = False,
    ) -> bool:
        """Whether lane segment *seg*, over the lanelets of *window*
        (:meth:`_stop_window`) and going on along *after* (then, with
        *then_any*, any way on), has the stop lines it asks for: one of its
        kinds within the window's reach (by default
        :data:`~.stop_index.STOP_LINE_WINDOW_M`) either side of its end (:meth:`~.stop_index.StopLineIndex.next_stop_line`, a line
        at a junction's entry read at that entry).  ``stop_line`` reads the
        stop lines no traffic light governs, a stop sign's or a road
        marking's; ``traffic_light_stop_line`` a traffic light's.  With
        *only_yes* only the ``yes`` answers are asked."""
        wanted = [
            (value, kinds)
            for value, kinds in (
                (seg.stop_line, UNSIGNALISED_KINDS),
                (seg.traffic_light_stop_line, frozenset({TRAFFIC_LIGHT})),
            )
            if value != "any" and (value == "yes" or not only_yes)
        ]
        if not wanted:
            return True
        near = self._kinds_near(window, after, then_any)
        return all(
            tristate_holds(value, not near.isdisjoint(kinds)) for value, kinds in wanted
        )

    def _kinds_near(
        self, window: _StopWindow, after: Sequence[ConstLanelet], then_any: bool
    ) -> frozenset[str]:
        """The kinds of the stop lines within the reach of *window*
        (:meth:`_stop_window`) either side of its end, along it and *after*
        (then, with *then_any*, any way on), a line at a junction's entry
        read at that entry: every kind in one walk."""
        lanelets, end, within = window
        start = max(0.0, end - within)
        return frozenset(
            self.features.stop_lines.nearest_by_kind(
                [*lanelets, *after],
                start,
                kinds=STOP_KINDS,
                horizon=end + within - start,
                then_any=then_any,
                boundary=True,
            )
        )

    def _junction_holds(
        self,
        path: list[ConstLanelet],
        starts: list[int],
        k: int,
        seg: JunctionSegmentSpec,
        exit_: Optional[ConstLanelet],
    ) -> bool:
        """Whether junction segment *k*, left onto *exit_*, fits."""
        f = self.features
        end = starts[k + 1] if k + 1 < len(starts) else len(path)
        way = path[starts[k] : end]
        entry: Optional[ConstLanelet] = None
        if starts[k] > 0:
            entry = path[starts[k] - 1]
        else:
            entry = f.straightest_previous(way[0])
        key = (
            k,
            tuple(int(ll.id) for ll in way),
            None if entry is None else int(entry.id),
            None if exit_ is None else int(exit_.id),
        )
        if key not in self._junction_ok:
            self._junction_ok[key] = self._junction_fits(seg, way, entry, exit_)
        if not self._junction_ok[key]:
            return False
        before = self.spec.segments[k - 1] if k > 0 else None
        if isinstance(before, LaneSegmentSpec):
            # The lane before it ends at the stop line of this way in.
            lane = path[starts[k - 1] : starts[k]]
            entry_key = (k, tuple(int(ll.id) for ll in lane), key[1], key[3])
            if entry_key not in self._entry_ok:
                onward = [*way, *([] if exit_ is None else [exit_])]
                self._entry_ok[entry_key] = self._stop_lines_hold(
                    before, self._stop_window(lane, None), onward
                )
            return self._entry_ok[entry_key]
        return True

    def _junction_fits(
        self,
        seg: JunctionSegmentSpec,
        way: list[ConstLanelet],
        entry: Optional[ConstLanelet],
        exit_: Optional[ConstLanelet],
    ) -> bool:
        f = self.features
        if seg.turn != "any" and junction_turn(f, way) != seg.turn:
            return False
        if seg.length.min is not None or seg.length.max is not None:
            if not seg.length.contains(math.fsum(f.length(ll) for ll in way)):
                return False
        if not all(tristate_holds(seg.private, f.is_private(ll)) for ll in way):
            return False
        if seg.traffic_light != "any" or seg.traffic_light_arrow != "any":
            lights = self._lights_in(way, entry)
            lit = bool(lights)
            if not tristate_holds(seg.traffic_light, lit):
                return False
            # Either answer about an arrow is about a signalised turn: an
            # unsignalised junction has no arrow, but no "no arrow" either.
            if seg.traffic_light_arrow != "any" and not lit:
                return False
        if seg.traffic_light_arrow != "any":
            arrows: set[str] = set()
            for light in lights:
                arrows |= f.light_arrows(light)
            bulb = _ARROW_OF_TURN.get(junction_turn(f, way))
            has_arrow = bulb is not None and any(bulb in a.split("_") for a in arrows)
            if not tristate_holds(seg.traffic_light_arrow, has_arrow):
                return False
        if seg.form != "any" and junction_form(f.junction_arms(way)) != seg.form:
            return False
        if seg.sights:
            sight = f.junction_sight(way, entry)
            for side, wanted in seg.sights:
                if side not in sight or not wanted.contains(sight[side]):
                    return False
        if seg.paths or any(
            seg.crossing(a) != "any" or seg.approach(a) != "any" for a in APPROACHES
        ):
            members = f.junction_members(way)
            ways_in = {m.approach for m in members}
            crossing = {m.approach for m in members if m.conflicts}
            for side in APPROACHES:
                if not tristate_holds(seg.crossing(side), side in crossing):
                    return False
                if not tristate_holds(seg.approach(side), side in ways_in):
                    return False
            for path in seg.paths:
                options = [
                    m
                    for m in members
                    if m.approach == path.approach
                    and m.turn == path.turn
                    and tristate_holds(path.private, f.is_private(m.lanelet))
                ]
                if not options:
                    return False
                if path.path is not None and len(options) < path.path:
                    return False
                bounds = (
                    path.before.min,
                    path.before.max,
                    path.after.min,
                    path.after.max,
                )
                if all(bound is None for bound in bounds) and path.crosses == "any":
                    continue
                if path.path is not None:
                    chosen = paths_from_left(options)[path.path - 1]
                else:
                    # The path a crossing pose takes: conflicting first, then
                    # the lowest id.
                    chosen = min(
                        options, key=lambda m: (not m.conflicts, int(m.lanelet.id))
                    )
                before, after = f.path_reach(chosen.lanelet)
                if not path.before.contains(before) or not path.after.contains(after):
                    return False
                if path.crosses != "any":
                    ego_way: list[ConstLanelet] = []
                    if entry is not None:
                        entering: ConstLanelet = entry
                        ego_way.append(entering)
                    ego_way.extend(way)
                    if exit_ is not None:
                        leaving: ConstLanelet = exit_
                        ego_way.append(leaving)
                    # A path from the ego's own entry lanelet forks off the
                    # ego's way: the lane they share is no crossing (#3179).
                    shared = [int(ll.id) for ll in way]
                    if entry is not None:
                        shared.append(int(entering.id))
                    crossed = polylines_cross(
                        f.path_centreline(chosen.lanelet, shared),
                        _joined_centreline(ego_way),
                        fork=f.forks_off(chosen.lanelet, shared),
                    )
                    if not tristate_holds(path.crosses, crossed):
                        return False
        if seg.crosswalk_entry != "any" or seg.crosswalk_exit != "any":
            crosswalks = f.junction_crosswalks(way, entry, exit_)
            for leg, want in (
                ("entry", seg.crosswalk_entry),
                ("exit", seg.crosswalk_exit),
            ):
                if not tristate_holds(want, any(c.leg == leg for c in crosswalks)):
                    return False
        return True

    def _lights_in(
        self, way: list[ConstLanelet], entry: Optional[ConstLanelet]
    ) -> list[RegulatoryElement]:
        """The traffic lights governing the way in at junction *way*,
        entered from *entry*: the light whose stop line a lane segment
        ending there reads (:meth:`_stop_lines_hold`), and a light
        regulating a lanelet of *way* that has no stop line at all
        (:meth:`~.stop_index.StopLineIndex.lights_without_line`)."""
        f = self.features
        index = f.stop_lines
        lead = [] if entry is None else [entry]
        at = math.fsum(f.length(ll) for ll in lead)
        start = max(0.0, at - STOP_LINE_WINDOW_M)
        found = index.next_stop_line(
            [*lead, *way],
            start,
            kinds=(TRAFFIC_LIGHT,),
            horizon=at + STOP_LINE_WINDOW_M - start,
            boundary=True,
        )
        lights = [] if found is None else [index.element(found.record.element_id)]
        seen = {int(light.id) for light in lights}
        for lanelet in way:
            for element in index.lights_without_line(int(lanelet.id)):
                if int(element.id) not in seen:
                    seen.add(int(element.id))
                    lights.append(element)
        return lights

    # -- a match ---------------------------------------------------------------

    def _clear_of_lights(
        self, path: list[ConstLanelet], starts: list[int], end_s: float
    ) -> Optional[tuple[list[ConstLanelet], float]]:
        """*path*, ending *end_s* along its last lanelet, or ended as far back
        as keeps every place a vehicle stops for a traffic light ahead at
        least :attr:`clearance` beyond its end
        (:meth:`~.stop_index.StopLineIndex.clear_of_lights`): the ego comes
        to rest as far as that short of a red light, so a route ending nearer
        one has an end it never reaches -- one ending at a junction whose
        light has a line at its entry, so.  ``None`` when that end is not on
        the last segment's lanelets.  The goal is placed the same way
        (:func:`~.frame.goal_clear_of_stop_lines`)."""
        f = self.features
        ends = sum(f.length(ll) for ll in path[:-1]) + end_s
        clear = f.stop_lines.clear_of_lights(path, ends, self.clearance)
        if clear >= ends - 1e-9:
            return path, end_s
        kept = list(path)
        begin = ends - end_s
        while clear <= begin + 1e-9:
            if len(kept) - 1 <= starts[-1]:
                return None
            kept.pop()
            begin -= f.length(kept[-1])
        return kept, clear - begin

    def _finish(
        self, path: list[ConstLanelet], starts: list[int], end_s: float
    ) -> None:
        """Record *path* as a match ending *end_s* along its last lanelet, or
        further back: clear of the traffic lights ahead
        (:meth:`_clear_of_lights`)."""
        f = self.features
        if len(starts) != len(self.spec.segments):
            return
        clear = self._clear_of_lights(path, starts, end_s)
        if clear is None:
            return
        path, end_s = clear
        last = self.spec.segments[-1]
        # Ended short of a light, the segment still ends at its line: read
        # at least as far as it was ended short.
        within = max(STOP_LINE_WINDOW_M, self.clearance)
        if isinstance(last, LaneSegmentSpec) and not (
            self._stop_lines_hold(
                last,
                self._stop_window(path[starts[-1] :], end_s, within),
                then_any=True,
            )
            and self._lane_holds(path, starts, len(starts) - 1, last, end_s)
        ):
            return
        start_s = self._start_trim(path, starts)
        if isinstance(last, LaneSegmentSpec):
            # Ended further back, the last segment may be shorter than asked.
            begin = sum(f.length(ll) for ll in path[: starts[-1]])
            if len(starts) == 1:
                begin += start_s
            ends = sum(f.length(ll) for ll in path[:-1]) + end_s
            if ends - begin < (last.length.min or 0.0) - 1e-9:
                return
        offsets = [0.0]
        for ll in path:
            offsets.append(offsets[-1] + f.length(ll))
        segments: list[RouteSegmentMatch] = []
        for k, first in enumerate(starts):
            stop = starts[k + 1] if k + 1 < len(starts) else len(path)
            if k + 1 < len(starts):
                seg_end = offsets[stop] - start_s
            else:
                seg_end = offsets[stop - 1] + end_s - start_s
            seg_start = 0.0 if k == 0 else segments[-1].end
            lanelets = path[first:stop]
            kind = self.spec.segments[k].kind
            segments.append(
                RouteSegmentMatch(
                    kind=kind,
                    start=seg_start,
                    end=seg_end,
                    lanelet_ids=tuple(int(ll.id) for ll in lanelets),
                    turn=junction_turn(f, lanelets) if kind == "junction" else "",
                )
            )
        ids = tuple(int(ll.id) for ll in path)
        # Where the segments meet is part of the match: two lane segments over
        # three lanelets split after the first or after the second are two.
        key = (
            ids,
            round(start_s, 6),
            round(end_s, 6),
            tuple(len(seg.lanelet_ids) for seg in segments),
        )
        if key not in self.found:
            self.found[key] = RouteMatch(
                lanelet_ids=ids,
                start_s=start_s,
                end_s=end_s,
                segments=tuple(segments),
            )


def search_features(
    spec: RouteSearchSpec,
    lanelet_map: LaneletMap,
    routing_graph: Optional[RoutingGraph] = None,
    lanelet2_path: Optional[Path] = None,
) -> MapFeatures:
    """The map features a search of *spec* reads: *lanelet_map*'s shared
    ones (:func:`~.geometry.map_features`), given the static background of
    the file the map was read from, *lanelet2_path*, when the search asks
    for a sight distance (:func:`~.sight.require_background`, which keeps
    one per file; the sight distances measured are kept with it) -- read up
    front, so a map without a point cloud map is refused before the search,
    not by whichever junction it meets first.

    Raises:
        ValueError: If a sight distance is asked for on a map without a
            static background.
    """
    background = require_background(lanelet2_path) if spec.needs_sight else None
    features = map_features(lanelet_map, routing_graph)
    if background is not None:
        features.background = background
    return features


def _match_order(
    m: RouteMatch,
) -> tuple[tuple[int, ...], float, float, tuple[int, ...]]:
    """The order of the matches a search returns: by lanelet ids, then by
    start, end and segment boundaries."""
    return (
        m.lanelet_ids,
        m.start_s,
        m.end_s,
        tuple(len(seg.lanelet_ids) for seg in m.segments),
    )


def find_route_matches(
    spec: RouteSearchSpec,
    lanelet_map: LaneletMap,
    routing_graph: Optional[RoutingGraph] = None,
    *,
    features: Optional[MapFeatures] = None,
    lanelet2_path: Optional[Path] = None,
    accept: Optional[Callable[[RouteMatch], bool]] = None,
) -> list[RouteMatch]:
    """Every route of *lanelet_map* that matches *spec*, up to ``spec.max_matches``.

    It reads *features*, else the map's shared ones (:func:`search_features`).

    Sorted by lanelet ids, then by start, end and segment boundaries; with
    ``spec.seed`` shuffled by it
    first.  Each match's :attr:`~.model.RouteMatch.index` is its position in
    the list returned.  When the search runs out of steps
    (:data:`~.model.MAX_EXPANSIONS`) it returns what it found, and logs that.

    With *accept*, only the matches it accepts are returned and counted
    against ``spec.max_matches``: the search goes on, in the same order,
    until it has that many or runs out, so a match *accept* refuses (one the
    ego cannot be placed on,
    :func:`~autoware_carla_scenario.sweeper.expand.find_placed_route_matches`)
    leaves room for the next one.  *accept* is asked of each match in the
    order the list is made, once, and no further than it has to be; the
    match it is asked of already carries the index it gets if accepted.  The
    result is what accepting the matches of a search without a cap would
    give, cut to ``spec.max_matches``.

    A search asking for a sight distance reads the static background of the
    file the map was read from, *lanelet2_path*
    (:func:`~.sight.require_background`), unless *features* carries one.

    Raises:
        ValueError: If a sight distance is asked for on a map without a
            static background, or a segment names a side by the traffic
            (``lanes_kerb``, ``turn: offside``, ``sight_kerb``, ...,
            :data:`~.model.TRAFFIC_NAMES`) on a map whose traffic side is not
            told.
    """
    if features is None:
        features = search_features(spec, lanelet_map, routing_graph, lanelet2_path)
    elif spec.needs_sight and features.background is None:
        raise ValueError(
            "a sight distance needs the map's point cloud map, and the map "
            "features given carry no static background"
        )
    # The sides named by the traffic (kerb, offside) as the left and the
    # right, by the map's traffic side, once: a map that does not tell it is
    # refused before the search too.
    spec = spec.by_traffic(features.traffic_side)
    search = _Search(spec, features)
    out: list[RouteMatch] = []
    checked = 0

    def take(found: list[RouteMatch]) -> bool:
        """Accept *found* (in order) until there are enough; whether there are."""
        nonlocal checked
        for m in found:
            candidate = RouteMatch(
                m.lanelet_ids, m.start_s, m.end_s, m.segments, index=len(out)
            )
            checked += 1
            if accept is None or accept(candidate):
                out.append(candidate)
                if len(out) >= spec.max_matches:
                    return True
        return False

    # Sorted by lanelet ids, the matches from one starting lanelet come before
    # those of any later one: unshuffled, the walk can stop once it has enough
    # (accepted) matches.  Shuffled, the whole map is walked first.
    taken = 0
    walk = search.walk()
    try:
        for _ in walk:
            if spec.seed is None:
                fresh = sorted(list(search.found.values())[taken:], key=_match_order)
                taken = len(search.found)
                if take(fresh):
                    break
    except _Exhausted:
        logger.warning(
            "Route search stopped after %d steps with %d match(es); the map may "
            "have more.",
            MAX_EXPANSIONS,
            len(search.found),
        )
    finally:
        walk.close()
    if len(out) < spec.max_matches:
        rest = sorted(list(search.found.values())[taken:], key=_match_order)
        if spec.seed is not None:
            random.Random(spec.seed).shuffle(rest)
        take(rest)
    if accept is None:
        logger.info("Route search found %d match(es)", len(out))
    else:
        logger.info(
            "Route search found %d match(es), of the %d it checked",
            len(out),
            checked,
        )
    return out
