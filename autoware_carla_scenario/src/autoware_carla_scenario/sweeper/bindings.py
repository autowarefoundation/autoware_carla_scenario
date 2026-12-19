"""Binding resolution for auto-deriving parameter values per lanelet.

Bindings are parsed from the ``sweep.bindings`` section of a scenario YAML.
Each binding computes a parameter value (e.g. ``ego.spawn_s``) as a function
of the matched lanelet (e.g. "15 m before the stop line").
"""

from __future__ import annotations

import heapq
import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional, Protocol

import lanelet2.core
import lanelet2.geometry

from ..lanelet_junction import is_junction_lanelet
from ..trajectory.relative_lane import _lane_behind
from ..utils.stop_line import _collect_stop_lines_from_reg_elems
from ..value_text import shown
from .constraints import _real_number

if TYPE_CHECKING:
    from lanelet2.core import ConstLanelet, ConstLineString3d, LaneletMap
    from lanelet2.routing import RoutingGraph

logger = logging.getLogger(__name__)

#: How far (m) before a lanelet's start a stop_line_offset spawn may come out
#: and still be read as at its start: floating-point rounding (#2730).
_AT_START_M = 1e-9


# ---------------------------------------------------------------------------
# Binding protocol & implementations
# ---------------------------------------------------------------------------


@dataclass
class BindingResult:
    """Result of resolving a binding.

    Attributes:
        value: The computed parameter value (e.g. ``spawn_s``).  A number for
            a scalar parameter, or a list for one that takes a sequence
            (``scenario.expected_route_lanelet_ids``, say).
        lanelet_id_override: If set, the spawn whose ``s`` this binding
            writes is on this lanelet, not the pick: a predecessor, because
            the pick did not have enough distance to satisfy the offset, or
            a lanelet after it, because the stop line is more than the offset
            past the pick's end (#2730).  The sweep moves that
            spawn's own lanelet key (``ego.spawn_s`` ->
            ``ego.spawn_lanelet_id``, ``<entity>.s`` -> ``<entity>.lanelet_id``),
            not the sweep target's.
    """

    value: float | int | list[int]
    lanelet_id_override: int | None = None
    #: Whether ``lanelet_id_override`` is a lanelet after the pick rather than
    #: a predecessor.  Where the spawn so moved is the sweep target's own, the
    #: sweep resolves the case's bindings again from that lanelet (#2730).
    walked_forward: bool = False


class Binding(Protocol):
    """Interface that all parameter bindings must satisfy."""

    @property
    def target_key(self) -> str:
        """Hydra override key this binding writes to (e.g. ``ego.spawn_s``)."""
        ...

    def resolve(
        self,
        lanelet_id: int,
        lanelet_map: LaneletMap,
        routing_graph: Optional[RoutingGraph] = None,
    ) -> BindingResult:
        """Compute the parameter value for the given lanelet."""
        ...


@dataclass
class StopLineOffsetBinding:
    """Compute ``spawn_s = stop_line_arc_length - offset``.

    The stop line arc-length is determined by projecting the stop line
    centroid onto the lanelet centerline, following the same pattern as
    :func:`~autoware_carla_scenario.coordinate.stop_line._linestring_to_pose`.

    An offset longer than the road before the stop line walks back onto its
    predecessors, through a junction too, along the lane that leads in at
    each lanelet: a predecessor that is not a left or right turn, then the
    straightest (#3398); a stop line more than *offset*
    metres past the pick's end walks forward onto the lanelet the spawn is
    on, along the lanelets the stop-line search followed (#2730).  ``through_junction: false`` keeps
    the walk off junction lanelets, along the straightest predecessor that
    is not one: a pick whose road
    before the stop line is clear of junctions for less than *offset* metres
    is dropped, as is one
    whose walk forward lands on a junction lanelet, so the case starts on the
    approach to its own junction and no other::

        ego.spawn_s:
          type: stop_line_offset
          offset: 50.0
          through_junction: false
    """

    target_key: str
    offset: float = 15.0
    #: Whether the walk back may step onto a junction lanelet (one tagged
    #: ``turn_direction``); ``False`` drops the pick where it would.
    through_junction: bool = True

    def __post_init__(self) -> None:
        _check_offset("stop_line_offset", self.offset)
        # Read by its truth, the text "false" would turn it on (#1946).
        if not isinstance(self.through_junction, bool):
            raise ValueError(
                "stop_line_offset through_junction must be true or false, "
                f"got {self.through_junction!r}"
            )

    @staticmethod
    def _project_stop_line(ls: ConstLineString3d, lanelet: ConstLanelet) -> float:
        """Project stop line centroid onto lanelet centerline, return arc-length."""
        points = list(ls)
        if not points:
            raise ValueError("Stop line linestring has no points.")
        cx = sum(p.x for p in points) / len(points)
        cy = sum(p.y for p in points) / len(points)
        pt = lanelet2.core.BasicPoint2d(cx, cy)
        centerline_2d = lanelet2.geometry.to2D(lanelet.centerline)
        arc = lanelet2.geometry.toArcCoordinates(centerline_2d, pt)
        return arc.length

    def _walk_back_to_predecessor(
        self,
        shortfall: float,
        lanelet: ConstLanelet,
        lanelet_map: LaneletMap,
        routing_graph: RoutingGraph,
        original_lanelet_id: int,
    ) -> BindingResult:
        """Walk backwards through predecessor lanelets to satisfy the offset.

        When the distance from the spawn lanelet start to the stop line is
        less than the requested offset, we need to place the vehicle on an
        earlier (predecessor) lanelet: at each lanelet, one that is not a
        left or right turn, then the one that turns least into it, then the lowest
        id; without ``through_junction``, the straightest of the non-junction
        ones.

        Args:
            shortfall: Remaining distance that could not be satisfied on the
                original spawn lanelet (always > 0).
            lanelet: The original spawn lanelet object.
            lanelet_map: The lanelet2 map.
            routing_graph: The routing graph for predecessor lookups.
            original_lanelet_id: The ID of the original spawn lanelet.

        Returns:
            A :class:`BindingResult` with the spawn position on a
            predecessor lanelet and the predecessor's ID as override.

        Raises:
            ValueError: If the walk runs out of predecessors before it has
                covered *shortfall*: the road before the stop line is shorter
                than the offset, and no spawn on it is *offset* metres before
                the line (#2392); or, without ``through_junction``, if it
                reaches a lanelet only junction lanelets precede first.
        """
        current: ConstLanelet = lanelet
        remaining = shortfall

        # Each lanelet walked past is shorter than what remains, so what
        # remains stays positive: the walk ends on a lanelet long enough, or
        # raises at the road's start.
        while True:
            # A predecessor that is not a turn of the junction before, where
            # there is one, then the straightest (#3398).
            predecessors = list(routing_graph.previous(current))
            prev = _lane_behind(predecessors, current)
            if prev is None:
                # The start of the last lanelet would be short of the offset,
                # so the case would not start where the scenario says (#2392):
                # refuse, and the sweep drops the pick.
                raise ValueError(
                    f"[{self.target_key}] lanelet {current.id} has no lanelet "
                    f"before it: the road behind the stop line of lanelet "
                    f"{original_lanelet_id} is {self.offset - remaining:.2f} m "
                    f"long, short of the {self.offset:g} m offset; cannot "
                    "resolve stop_line_offset binding."
                )
            if not self.through_junction and is_junction_lanelet(prev):
                # The straightest predecessor that is no junction lanelet,
                # however much more it turns (#3398).
                road = _lane_behind(
                    (p for p in predecessors if not is_junction_lanelet(p)),
                    current,
                )
                if road is None:
                    # The approach is shorter than the offset: the spawn would
                    # be before another junction, so the sweep drops the pick.
                    raise ValueError(
                        f"[{self.target_key}] lanelet {current.id} follows "
                        f"junction lanelet {prev.id}: the road behind the stop "
                        f"line of lanelet {original_lanelet_id} is clear of "
                        f"junctions for {self.offset - remaining:.2f} m, short "
                        f"of the {self.offset:g} m offset (through_junction: "
                        "false); cannot resolve stop_line_offset binding."
                    )
                prev = road
            prev_length = lanelet2.geometry.length2d(prev)

            if prev_length >= remaining:
                result_s = prev_length - remaining
                logger.info(
                    "[%s] Offset not satisfiable on spawn lanelet %d "
                    "(shortfall=%.2f m). Walked back to predecessor lanelet %d "
                    "-> spawn_s=%.2f m (lanelet length=%.2f m).",
                    self.target_key,
                    original_lanelet_id,
                    shortfall,
                    prev.id,
                    result_s,
                    prev_length,
                )
                return BindingResult(value=result_s, lanelet_id_override=prev.id)

            remaining -= prev_length
            current = prev

    def _walk_forward(
        self,
        spawn_s: float,
        index: int,
        reached: list[tuple[ConstLanelet, float, int]],
        original_lanelet_id: int,
    ) -> BindingResult:
        """Walk forward to the lanelet holding a spawn past the pick's end.

        Args:
            spawn_s: The spawn's distance from the pick's start along the
                lanelets the search followed: more than the pick's length.
            index: The entry of *reached* whose stop line it is measured to.
            reached: The search's entries: (lanelet, distance from the
                pick's start to the lanelet's start, the entry it was
                reached from, -1 for the pick).
            original_lanelet_id: The ID of the pick.

        Returns:
            A :class:`BindingResult` with the spawn's ``s`` on the lanelet
            that holds it, and that lanelet's ID as override (#2730).

        Raises:
            ValueError: Without ``through_junction``, if that lanelet is a
                junction lanelet: the case would start inside another
                junction than its stop line's.
        """
        # Back from the stop line's lanelet along the chain the search
        # followed, to the last lanelet that starts at or before the spawn.
        # The pick's own entry starts at 0, so the walk always ends.
        holder, start, parent = reached[index]
        while start > spawn_s and parent >= 0:
            holder, start, parent = reached[parent]
        if not self.through_junction and is_junction_lanelet(holder):
            raise ValueError(
                f"[{self.target_key}] the spawn {self.offset:g} m before the "
                f"stop line ahead of lanelet {original_lanelet_id} is on "
                f"junction lanelet {holder.id} (through_junction: false); "
                "cannot resolve stop_line_offset binding."
            )
        result_s = spawn_s - start
        logger.info(
            "[%s] %.2f m before the stop line is past the end of spawn lanelet "
            "%d. Walked forward to lanelet %d -> spawn_s=%.2f m.",
            self.target_key,
            self.offset,
            original_lanelet_id,
            holder.id,
            result_s,
        )
        return BindingResult(
            value=result_s, lanelet_id_override=holder.id, walked_forward=True
        )

    def resolve(
        self,
        lanelet_id: int,
        lanelet_map: LaneletMap,
        routing_graph: Optional[RoutingGraph] = None,
    ) -> BindingResult:
        """Return the arc-length position *offset* metres before the stop line.

        Walks the spawn lanelet and its following lanelets (via the routing
        graph, by distance from the spawn lanelet's start) searching for the
        nearest stop line: at a fork, the one fewest metres ahead, however
        many lanelets lie before it.  The result is
        ``accumulated + stop_s - offset``.

        If the offset cannot be satisfied within the spawn lanelet (i.e. the
        result would be negative), the method walks backwards through
        predecessor lanelets to find a position that satisfies the full
        offset distance, returning a :class:`BindingResult` with the
        predecessor lanelet ID as ``lanelet_id_override``.  It raises
        :class:`ValueError` where the predecessors run out first, so the
        sweep drops the pick rather than start a case short of the offset.

        If the result lies past the spawn lanelet's end (the stop line is on
        a following lanelet, more than *offset* metres in), the method walks
        forward along the lanelets the search followed to that stop line, to
        the one the spawn is on, and returns the ``s`` on it with that
        lanelet's ID as ``lanelet_id_override`` (#2730): the case starts
        *offset* metres before the line, not at the pick's end.  Without
        ``through_junction`` it raises :class:`ValueError` where that lanelet
        is a junction lanelet.

        The search terminates when the accumulated distance from the spawn
        lanelet end exceeds the offset (a stop line further on would put the
        spawn on a lanelet past the pick and the one after it).
        """
        # A Lanelet, then the routing graph's ConstLanelets.
        lanelet: ConstLanelet = lanelet_map.laneletLayer[lanelet_id]
        spawn_lanelet_length = lanelet2.geometry.length2d(lanelet)

        if routing_graph is None:
            from .constraints import create_routing_graph

            routing_graph = create_routing_graph(lanelet_map)

        # A search by distance (Dijkstra) over the lanelet chain: spawn ->
        # following -> following -> ..., so the nearest stop line wins, not
        # the first one in fewest lanelets (#2539).  The frontier holds
        # (distance from the spawn lanelet's start, index into `reached`):
        # a lanelet's start, or, once the lanelet has been read, its stop
        # line.  A lanelet is read once, the first time it comes off the
        # frontier, which is at its shortest distance.  Each entry keeps the
        # index of the entry it was reached from (-1 for the pick), so a spawn
        # past the pick's end can be walked forward to (#2730).
        reached: list[tuple[ConstLanelet, float, int]] = [(lanelet, 0.0, -1)]
        frontier: list[tuple[float, int]] = [(0.0, 0)]
        stop_line_at: dict[int, float] = {}
        visited: set[int] = set()
        seen_ids: set[int] = set()

        while frontier:
            _, index = heapq.heappop(frontier)
            current, accumulated, _parent = reached[index]
            if index in stop_line_at:
                # Nothing left on the frontier is nearer than this stop line.
                stop_s = stop_line_at[index]
                raw_result = accumulated + stop_s - self.offset
                if -_AT_START_M <= raw_result < 0.0:
                    # Rounding, not road: a spawn at the lanelet's very start
                    # -- one a forward walk put there, re-resolved from it --
                    # must not walk back onto a predecessor (#2730).
                    raw_result = 0.0

                if raw_result < 0:
                    logger.info(
                        "[%s] Stop line at %.2f m on lanelet %d "
                        "(accumulated=%.2f m from spawn lanelet %d). "
                        "%.2f m before stop line requires %.2f m "
                        "beyond spawn lanelet start; "
                        "walking back to predecessors.",
                        self.target_key,
                        stop_s,
                        current.id,
                        accumulated,
                        lanelet_id,
                        self.offset,
                        -raw_result,
                    )
                    return self._walk_back_to_predecessor(
                        shortfall=-raw_result,
                        lanelet=lanelet,
                        lanelet_map=lanelet_map,
                        routing_graph=routing_graph,
                        original_lanelet_id=lanelet_id,
                    )

                if raw_result > spawn_lanelet_length:
                    return self._walk_forward(raw_result, index, reached, lanelet_id)

                result = raw_result
                logger.info(
                    "[%s] Stop line at %.2f m on lanelet %d "
                    "(accumulated=%.2f m from spawn lanelet %d). "
                    "%.2f m before stop line -> spawn_s=%.2f m "
                    "on spawn lanelet.",
                    self.target_key,
                    stop_s,
                    current.id,
                    accumulated,
                    lanelet_id,
                    self.offset,
                    result,
                )
                return BindingResult(value=result)

            if current.id in visited:
                continue
            visited.add(current.id)

            stop_lines = _collect_stop_lines_from_reg_elems(
                current.regulatoryElements, seen_ids
            )
            if stop_lines:
                # Not past it: any stop line beyond is further away.
                stop_s = self._project_stop_line(stop_lines[0], current)
                stop_line_at[index] = stop_s
                heapq.heappush(frontier, (accumulated + stop_s, index))
                continue

            new_accumulated = accumulated + lanelet2.geometry.length2d(current)

            # Stop expanding beyond offset from spawn lanelet end.
            if new_accumulated - spawn_lanelet_length > self.offset:
                continue

            for fll in routing_graph.following(current):
                if fll.id not in visited:
                    reached.append((fll, new_accumulated, index))
                    heapq.heappush(frontier, (new_accumulated, len(reached) - 1))

        raise ValueError(
            f"Lanelet {lanelet_id} and its following lanelets have no stop line; "
            "cannot resolve stop_line_offset binding."
        )


def _check_offset(kind: str, value: Any) -> None:
    """Refuse a stop-line *offset* that is no finite number of metres >= 0.

    An int or a float, or another real number (numpy's ``int64`` or
    ``float32``, say); never a bool, which would be 1 m or 0 m (#1951)
    (:func:`.constraints._real_number`).
    """
    number = _real_number(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(
            f"{kind} offset: a finite number of metres >= 0, got {shown(value)}"
        )


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------


@dataclass
class RouteThroughBinding:
    """The lanelets a case drives, starting from the one the sweep picked.

    The picked lanelet is what the case is *about* -- the right-turn lanelet of
    a junction, say -- and the route is that lanelet plus the ``depth``
    lanelets that follow it.  A scenario asserts on those, and for an ego that
    plans for itself the last of them is where it is sent::

        bindings:
          scenario.expected_route_lanelet_ids:
            type: route_through
            depth: 1

    With ``last_only: true`` only the last lanelet is returned, as an ID, which
    is what ``ego.goal_lanelet_id`` takes.

    With ``through_junction: true`` the route goes on past ``depth`` while its
    last lanelet is still in a junction (it has a ``turn_direction`` tag), to
    the first lanelet out of it.  A turn's junction can be several lanelets
    long, and a route that ends inside it never says which way out the turn
    leads::

        bindings:
          scenario.expected_route_lanelet_ids:
            type: route_through
            depth: 1
            through_junction: true

    Where the graph forks, the lowest lanelet ID is taken, so the same map
    always expands to the same cases.  A pick the route cannot be walked from
    raises, and the caller (:func:`~autoware_carla_scenario.sweeper.expand.expand_sweep`)
    drops that case.
    """

    target_key: str
    depth: int = 1
    #: Only the route's last lanelet, as an ID rather than a list: a goal.
    last_only: bool = False
    #: Walk on past ``depth`` until the route's last lanelet is out of a
    #: junction.
    through_junction: bool = False

    def __post_init__(self) -> None:
        # Read by their truth, so the text "off" would turn one on (#1946).
        if not isinstance(self.last_only, bool):
            raise ValueError(
                f"route_through last_only must be true or false, got {self.last_only!r}"
            )
        if not isinstance(self.through_junction, bool):
            raise ValueError(
                "route_through through_junction must be true or false, "
                f"got {self.through_junction!r}"
            )
        # A whole number: "2" would fail the comparison with a TypeError, and
        # true would be read as 1 (#1951).
        if isinstance(self.depth, bool) or not isinstance(self.depth, int):
            raise ValueError(
                f"route_through depth must be a whole number >= 1, got {shown(self.depth)}"
            )
        if self.depth < 1:
            raise ValueError(f"route_through depth must be >= 1, got {self.depth}")

    def resolve(
        self,
        lanelet_id: int,
        lanelet_map: LaneletMap,
        routing_graph: Optional[RoutingGraph] = None,
    ) -> BindingResult:
        """Return the picked lanelet and the ``depth`` lanelets after it, and
        with ``through_junction`` the rest of the junction the last is in."""
        from .constraints import create_routing_graph

        if routing_graph is None:
            routing_graph = create_routing_graph(lanelet_map)
        route = [lanelet_id]
        # A Lanelet, then the routing graph's ConstLanelets.
        current: ConstLanelet = lanelet_map.laneletLayer[lanelet_id]
        steps = 0
        while steps < self.depth or (
            self.through_junction and is_junction_lanelet(current)
        ):
            steps += 1
            following = sorted(routing_graph.following(current), key=lambda ll: ll.id)
            if not following:
                raise ValueError(
                    f"[{self.target_key}] lanelet {current.id} has no following "
                    f"lanelet; cannot walk a route of depth {self.depth} from "
                    f"lanelet {lanelet_id}."
                )
            current = following[0]
            if current.id in route:
                raise ValueError(
                    f"[{self.target_key}] the route from lanelet {lanelet_id} "
                    f"comes back to lanelet {current.id} without leaving the "
                    "junction."
                )
            route.append(current.id)
        if self.last_only:
            return BindingResult(value=route[-1])
        return BindingResult(value=route)


@dataclass
class AdjacentBinding:
    """The lanelet beside the pick that a vehicle may change into from it, by
    ID: where another vehicle drives alongside the ego::

        bindings:
          scenario.npc_lanelet_id:
            type: adjacent
            side: left

    The lane ``has_adjacent`` asks about, from the routing graph's ``left`` /
    ``right``. ``side: kerb`` is the side away from the pick's opposite
    traffic and ``side: opposite`` the side towards it, read off the map at
    the pick's middle (:meth:`~..route.geometry.MapFeatures.placement_side`),
    so one sweep binds the lane on the kerb side in left- and right-hand
    traffic.  A pick with no such lane on that side raises, and the case is
    dropped.
    """

    target_key: str
    side: str = "left"

    def __post_init__(self) -> None:
        from ..route.model import PLACEMENT_SIDES  # noqa: PLC0415

        if self.side not in PLACEMENT_SIDES:
            raise ValueError(
                f"adjacent side must be one of {', '.join(PLACEMENT_SIDES)}, "
                f"got {self.side!r}"
            )

    def resolve(
        self,
        lanelet_id: int,
        lanelet_map: LaneletMap,
        routing_graph: Optional[RoutingGraph] = None,
    ) -> BindingResult:
        """Return the ID of the lanelet beside the pick."""
        from .constraints import create_routing_graph

        if routing_graph is None:
            routing_graph = create_routing_graph(lanelet_map)
        lanelet = lanelet_map.laneletLayer[lanelet_id]
        side = _placement_side(self.side, lanelet, lanelet_map, routing_graph)
        beside: Optional[ConstLanelet] = None
        if side == "left":
            beside = routing_graph.left(lanelet)
        else:
            beside = routing_graph.right(lanelet)
        if beside is None:
            raise ValueError(
                f"[{self.target_key}] lanelet {lanelet_id} has no lane to change "
                f"into on its {_named(self.side, side)}."
            )
        found: ConstLanelet = beside
        return BindingResult(value=found.id)


def _placement_side(
    side: str,
    lanelet: ConstLanelet,
    lanelet_map: LaneletMap,
    routing_graph: RoutingGraph,
) -> str:
    """*side* of *lanelet* at its middle as ``left`` or ``right``."""
    if side in ("left", "right"):
        return side
    from ..route.geometry import MapFeatures  # noqa: PLC0415
    from ..trajectory.relative_lane import _centreline, _point_at  # noqa: PLC0415

    features = _FEATURES.get(id(lanelet_map))
    if features is None or features.map is not lanelet_map:
        features = MapFeatures(lanelet_map, routing_graph)
        _FEATURES.clear()
        _FEATURES[id(lanelet_map)] = features
    x, y = _point_at(_centreline(lanelet), features.length(lanelet) / 2.0)
    return features.placement_side(side, lanelet, x, y)


def _named(side: str, resolved: str) -> str:
    """How an error names *side*: ``kerb side (right)``, or ``left``."""
    return resolved if side == resolved else f"{side} side ({resolved})"


#: The last map's :class:`~..route.geometry.MapFeatures`, so a sweep's cases
#: read its traffic side once, not once a case.
_FEATURES: dict[int, Any] = {}


@dataclass
class MatchedBinding:
    """The lanelet the sweep picked, by ID: another place on the same lane::

        bindings:
          scenario.spawn_overrides.npc1.lanelet_id:
            type: matched

    What a case means by "the ego's lane" when the ego's own spawn has been
    walked back off it by ``stop_line_offset``, and how a second slot -- a
    pedestrian's spawn, the ego's goal -- follows the pick.
    """

    target_key: str

    def resolve(
        self,
        lanelet_id: int,
        lanelet_map: LaneletMap,
        routing_graph: Optional[RoutingGraph] = None,
    ) -> BindingResult:
        """Return the pick itself."""
        return BindingResult(value=lanelet_id)


@dataclass
class StopLineApproachBinding:
    """The lanelet ``stop_line_offset`` with the same offset spawns on, by ID::

        bindings:
          scenario.param_overrides.p_stop.lanelet_id:
            type: stop_line_approach
            offset: 15.0

    The pick when the offset fits on it, else the predecessor it walks back
    to, or the lanelet after the pick it walks forward to where the stop line
    is more than *offset* metres past the pick's end (#2730): the lanelet a
    spawn *offset* metres before the stop line is on, which is where a search
    for that stop line has to start from.
    """

    target_key: str
    offset: float = 15.0
    #: As ``stop_line_offset``'s, so the two land on the same lanelet.
    through_junction: bool = True

    def __post_init__(self) -> None:
        _check_offset("stop_line_approach", self.offset)
        # Read by its truth, the text "false" would turn it on (#1946).
        if not isinstance(self.through_junction, bool):
            raise ValueError(
                "stop_line_approach through_junction must be true or false, "
                f"got {self.through_junction!r}"
            )

    def resolve(
        self,
        lanelet_id: int,
        lanelet_map: LaneletMap,
        routing_graph: Optional[RoutingGraph] = None,
    ) -> BindingResult:
        """Return the lanelet the offset lands on."""
        landed = StopLineOffsetBinding(
            self.target_key, self.offset, self.through_junction
        ).resolve(lanelet_id, lanelet_map, routing_graph)
        return BindingResult(value=landed.lanelet_id_override or lanelet_id)


#: The bindings keyed by their ``type`` string.
_BINDING_REGISTRY: dict[str, Any] = {
    "stop_line_offset": StopLineOffsetBinding,
    "route_through": RouteThroughBinding,
    "adjacent": AdjacentBinding,
    "matched": MatchedBinding,
    "stop_line_approach": StopLineApproachBinding,
}


def parse_binding(target_key: str, cfg: dict[str, Any]) -> Binding:
    """Instantiate a :class:`Binding` from a YAML mapping.

    Args:
        target_key: The Hydra override key (e.g. ``"ego.spawn_s"``).
        cfg: A dict with at least a ``type`` key and optional parameters.

    Returns:
        The corresponding binding instance.

    Raises:
        ValueError: If *cfg* is not a mapping, its ``type`` is not recognised,
            or it is given a key the binding does not take or a value it
            refuses (#1951).
    """
    from collections.abc import Mapping  # noqa: PLC0415 -- run time only

    if not isinstance(cfg, Mapping):
        raise ValueError(
            f"Binding {target_key} must be a mapping with a 'type' "
            f"({{type: ...}}), got {shown(cfg)}"
        )
    binding_type = cfg.get("type")
    if binding_type is None:
        raise ValueError(f"Binding config is missing 'type': {cfg}")
    cls = _BINDING_REGISTRY.get(binding_type) if isinstance(binding_type, str) else None
    if cls is None:
        raise ValueError(
            f"Unknown binding type: {shown(binding_type)}. "
            f"Available: {list(_BINDING_REGISTRY)}"
        )
    kwargs = {k: v for k, v in cfg.items() if k != "type"}
    # A key the binding does not take is named here rather than as the
    # constructor's TypeError (#1951).
    import dataclasses  # noqa: PLC0415 -- run time only

    names = [
        f.name for f in dataclasses.fields(cls) if f.init and f.name != "target_key"
    ]
    unknown = [k for k in kwargs if k not in names]
    if unknown:
        raise ValueError(
            f"{binding_type} binding {target_key}: unknown key(s) {unknown}; it "
            f"takes {names if names else 'no keys besides type'}"
        )
    try:
        return cls(target_key=target_key, **kwargs)
    except TypeError as exc:
        raise ValueError(f"{binding_type} binding {target_key}: {exc}") from exc


def walk_back_sibling(s_key: str) -> Optional[str]:
    """The lanelet key beside the spawn's ``s`` key *s_key*, or ``None``.

    ``<prefix>.s`` -> ``<prefix>.lanelet_id``, ``<prefix>.spawn_s`` ->
    ``<prefix>.spawn_lanelet_id`` and ``<prefix>.goal_s`` ->
    ``<prefix>.goal_lanelet_id``; ``None`` for any other key.  The one table
    both the walk-back (:func:`_walk_back_lanelet_key`) and the map check
    (``map_fit``) read.
    """
    prefix, _, leaf = s_key.rpartition(".")
    if leaf == "s":
        sibling = "lanelet_id"
    elif leaf == "spawn_s":
        sibling = "spawn_lanelet_id"
    elif leaf == "goal_s":
        sibling = "goal_lanelet_id"
    else:
        return None
    return f"{prefix}.{sibling}" if prefix else sibling


def _walk_back_lanelet_key(s_key: str, lanelet_id: int) -> str:
    """The lanelet key of the spawn whose ``s`` a walk-back moved, by *s_key*.

    A ``stop_line_offset`` binding that walks back off the pick puts its spawn
    on a predecessor, and one that walks forward on a lanelet after the pick
    (#2730): that spawn's lanelet key has to say so, and no other.
    The spawn keys come in pairs, so the lanelet key is the ``s`` key's
    sibling: ``<prefix>.s`` -> ``<prefix>.lanelet_id`` (an entity's
    ``scenario.spawn_overrides.<entity>``), ``<prefix>.spawn_s`` ->
    ``<prefix>.spawn_lanelet_id`` and ``<prefix>.goal_s`` ->
    ``<prefix>.goal_lanelet_id`` (the ego's).

    Raises:
        ValueError: If *s_key* is none of those, so there is no lanelet key
            to move to *lanelet_id*.
    """
    sibling = walk_back_sibling(s_key)
    if sibling is None:
        raise ValueError(
            f"sweep.bindings: {s_key} moves to lanelet {lanelet_id}, but "
            "is not a spawn's s (<prefix>.s, <prefix>.spawn_s or "
            "<prefix>.goal_s), so there is no lanelet key to move with it. "
            "Bind stop_line_offset to a spawn's s, or use an offset that puts "
            "the spawn on the pick."
        )
    return sibling
