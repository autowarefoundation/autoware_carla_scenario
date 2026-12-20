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
    Range,
    RouteMatch,
    RouteSearchSpec,
    RouteSegmentMatch,
    tristate_holds,
)
from .sight import SIGHT_SIDES, require_background

if TYPE_CHECKING:
    from pathlib import Path

    from lanelet2.core import ConstLanelet, LaneletMap
    from lanelet2.routing import RoutingGraph

# junction_turn is route.geometry's, re-exported where it used to be defined.
__all__ = ["find_route_matches", "junction_turn", "lane_shape"]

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
    # The sight distances each segment asks for, by side (one of
    # SIGHT_SIDES: the spec names its sides by direction, by_traffic()).
    _sights: tuple[tuple[tuple[str, Range], ...], ...] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        self.found = {}
        self._junction_ok = {}
        self._sights = tuple(
            tuple(
                (side, seg.sight(side))
                for side in SIGHT_SIDES
                if isinstance(seg, JunctionSegmentSpec) and seg.sight(side).is_set
            )
            for seg in self.spec.segments
        )

    # -- the walk ------------------------------------------------------------

    def run(self, stop_after: Optional[int]) -> None:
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
            if stop_after is not None and len(self.found) >= stop_after:
                return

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
        # Into a junction, the stop line may be the junction lanelet's: asked
        # per opener; otherwise once, of the last lanelet alone.
        into_junction = nxt_seg.kind == "junction"
        if (
            fits
            and openers
            and self._lane_holds(path, starts, k, seg, None)
            and (into_junction or self._stop_lines_hold(seg, path[-1], None, None))
        ):
            for nxt in openers:
                if into_junction and not self._stop_lines_hold(
                    seg, path[-1], None, nxt
                ):
                    continue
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
            if not tristate_holds(seg.private, f.is_private(ll)):
                return False
        if seg.shape != "any":
            last = lanelets[-1]
            stop_s = f.length(last) if end_s is None else end_s
            start_s = self._start_trim(path, starts) if k == 0 else 0.0
            turned = _net_heading_change(lanelets, start_s, stop_s)
            if lane_shape(turned) != seg.shape:
                return False
        return True

    def _stop_lines_hold(
        self,
        seg: LaneSegmentSpec,
        last: ConstLanelet,
        end_s: Optional[float],
        junction: Optional[ConstLanelet],
    ) -> bool:
        """Whether a lane segment ending at ``end_s`` on *last* (its end:
        ``None``), into the junction lanelet *junction* if any, has the stop
        lines *seg* asks for (:meth:`~.geometry.MapFeatures.approach_stop_lines`)."""
        if seg.stop_line == "any" and seg.traffic_light_stop_line == "any":
            return True
        f = self.features
        stop_line, traffic_light_stop_line = f.approach_stop_lines(
            last, f.length(last) if end_s is None else end_s, junction
        )
        return tristate_holds(seg.stop_line, stop_line) and tristate_holds(
            seg.traffic_light_stop_line, traffic_light_stop_line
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
            self._junction_ok[key] = self._junction_fits(k, seg, way, entry, exit_)
        return self._junction_ok[key]

    def _junction_fits(
        self,
        k: int,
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
            lit = any(f.has_traffic_light(ll) for ll in way) or (
                entry is not None and f.has_traffic_light(entry)
            )
            if not tristate_holds(seg.traffic_light, lit):
                return False
            # Either answer about an arrow is about a signalised turn: an
            # unsignalised junction has no arrow, but no "no arrow" either.
            if seg.traffic_light_arrow != "any" and not lit:
                return False
        if seg.traffic_light_arrow != "any":
            arrows: set[str] = set()
            for ll in [*way, *([] if entry is None else [entry])]:
                arrows |= f.traffic_light_arrows(ll)
            bulb = _ARROW_OF_TURN.get(junction_turn(f, way))
            has_arrow = bulb is not None and any(bulb in a.split("_") for a in arrows)
            if not tristate_holds(seg.traffic_light_arrow, has_arrow):
                return False
        if seg.form != "any" and junction_form(f.junction_arms(way)) != seg.form:
            return False
        if self._sights[k]:
            sight = f.junction_sight(way, entry)
            for side, wanted in self._sights[k]:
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

    # -- a match ---------------------------------------------------------------

    def _finish(
        self, path: list[ConstLanelet], starts: list[int], end_s: float
    ) -> None:
        f = self.features
        if len(starts) != len(self.spec.segments):
            return
        last = self.spec.segments[-1]
        if isinstance(last, LaneSegmentSpec) and not (
            self._lane_holds(path, starts, len(starts) - 1, last, end_s)
            and self._stop_lines_hold(last, path[-1], end_s, None)
        ):
            return
        start_s = self._start_trim(path, starts)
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


def find_route_matches(
    spec: RouteSearchSpec,
    lanelet_map: LaneletMap,
    routing_graph: Optional[RoutingGraph] = None,
    *,
    features: Optional[MapFeatures] = None,
    lanelet2_path: Optional[Path] = None,
) -> list[RouteMatch]:
    """Every route of *lanelet_map* that matches *spec*, up to ``spec.max_matches``.

    Sorted by lanelet ids, then by start, end and segment boundaries; with
    ``spec.seed`` shuffled by it
    first.  Each match's :attr:`~.model.RouteMatch.index` is its position in
    the list returned.  When the search runs out of steps
    (:data:`~.model.MAX_EXPANSIONS`) it returns what it found, and logs that.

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
    if routing_graph is None:
        from ..sweeper.constraints import create_routing_graph  # noqa: PLC0415

        routing_graph = create_routing_graph(lanelet_map)
    # Read up front: a map without a point cloud map is refused before the
    # search, not by whichever junction it meets first.
    if features is None:
        background = require_background(lanelet2_path) if spec.needs_sight else None
        features = MapFeatures(lanelet_map, routing_graph, background)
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
    # Sorted by lanelet ids, the matches from one starting lanelet come before
    # those of any later one: unshuffled, the walk can stop once it has enough.
    stop_after = spec.max_matches if spec.seed is None else None
    try:
        search.run(stop_after)
    except _Exhausted:
        logger.warning(
            "Route search stopped after %d steps with %d match(es); the map may "
            "have more.",
            MAX_EXPANSIONS,
            len(search.found),
        )
    matches = sorted(
        search.found.values(),
        key=lambda m: (
            m.lanelet_ids,
            m.start_s,
            m.end_s,
            tuple(len(seg.lanelet_ids) for seg in m.segments),
        ),
    )
    if spec.seed is not None:
        random.Random(spec.seed).shuffle(matches)
    matches = matches[: spec.max_matches]
    out = [
        RouteMatch(m.lanelet_ids, m.start_s, m.end_s, m.segments, index=i)
        for i, m in enumerate(matches)
    ]
    logger.info("Route search found %d match(es)", len(out))
    return out
