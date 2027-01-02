"""A scenario_simulator_v2 scenario as a :class:`ScenarioDocument`.

The document is the one the Scenario Editor edits and ``scenario-document``
exports (``authoring.models``): entities with a spawn (and, for the ego, a
goal and a driver), a flat list of actions each gated by its own condition
tree, and pass / fail assertions.  OpenSCENARIO's storyboard is flattened:

* an event's action becomes one action per actor, triggered by its event's
  start trigger once its act has started (``all(sticky(act), event)``);
* ssv2's ``exitSuccess`` / ``exitFailure`` custom commands are not actions but
  assertions: their trigger passes or fails the run;
* the init phase becomes the entities' spawns, initial speeds and the ego's
  goal, and init-phase actions.

What scenario_simulator_v2 does that the scenario does not say is carried
over too, so that the document behaves as the scenario does there:

* a road user no ``SpeedAction`` gives a speed is driven along its lane at the
  lane's speed limit (ssv2's behaviour tree's default target speed);
* a speed or lane change takes over from the one before it (``overrides``);
* a condition's edge (``rising``, ``falling``) is the change ssv2 sees, and
  its delay is a duration it has held for;
* ssv2's global timeout, 180 s by default, fails a run nothing ended.

Parameters: a numeric ``ParameterDeclaration`` that no action changes becomes
a document parameter where a value reads it, so the document stays written in
it (``${npc_speed * 3.6}``); ``ScenarioModifiers`` and a deterministic
``ParameterValueDistribution`` become the document's sweep over them, unless a
value the document cannot write as an expression (a lanelet id, ...) reads
one, when :func:`convert` writes one document per case instead.

What the document cannot say is reported, never guessed at: a diagnostic each
(:class:`Diagnostic`).  A condition with no equivalent leaves out the
condition group it is in (the group could otherwise hold earlier than
written); a trigger left with no group, and an action with no equivalent,
leave out the action.

Lane positions carry over as they are -- ssv2's ``laneId`` is a Lanelet2 id,
which is what the document names lanelets by -- so the document runs on the
same Lanelet2 map with its OpenDRIVE counterpart.  World and relative
positions, an absolute lane change and the speed limits need that map
(:class:`MapFiles`).
"""

from __future__ import annotations

import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Iterable,
    Literal,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Union,
)

from ..action_state import ActionState
from ..authoring.road_user_bounds import (
    EGO_DECEL_PARAMETER,
    EGO_PACE_DECEL_PARAMETER,
)
from ..authoring.vehicle_info import turning_radius_m
from ..authoring.vehicle_info import vehicle_info_axles as _vehicle_info_axles
from ..lanelet_junction import TURN_DIRECTION_TAG, neighbour
from .tree import (
    Axis,
    Catalogs,
    Node,
    Packages,
    SourceScenario,
    Ssv2Error,
    attr,
    cases,
    child,
    children,
    choice,
    package_names,
    read_file,
    read_text,
)
from .values import (
    NUMERIC_TYPES,
    Parameter,
    Unsupported,
    Values,
    declarations,
    shifted,
)

if TYPE_CHECKING:
    from ..authoring.models import ConditionNode, Entity, ScenarioDocument

#: ssv2's default ``global_timeout`` (s): a run nothing has ended by then fails.
DEFAULT_TIMEOUT_S = 180.0

#: How far ahead of a pedestrian's spawn ssv2's default walk along its lane is
#: routed (m).
_WALK_AHEAD_M = 300.0
#: The gap every vehicle keeps to the vehicle ahead (``min_gap_m``): ssv2's
#: ``front_entity_margin`` (behavior_tree_plugin's FollowFrontEntityAction).
#: ssv2 matches the speed of a vehicle it follows within its stop distance
#: plus its length plus this margin, and closes on one farther away; the
#: TrafficManager keeps ``min_gap_m`` plus its own speed term.  On
#: Kashiwanoha's ``all-in-one`` vehicle-1 then follows the ego as ssv2's does
#: (10.5 m centre to centre, spread 0.9 m; ssv2 10.5 m, 0.8 m), where the
#: backend's own gap closes to 8.4 m, spread 2.1 m.
SSV2_FOLLOW_GAP_M = 5.0

#: How much faster than the vehicle ahead an ssv2 vehicle closes on it, km/h:
#: behavior_tree_plugin's FollowFrontEntityAction ``speed_step``, 2 m/s.
SSV2_CLOSING_KMH = 7.2
#: How far ahead an ssv2 vehicle looks for one to follow: its speed times
#: this, s, within :data:`SSV2_LOOK_AHEAD_M` (``ActionNode::getHorizon``).
SSV2_LOOK_AHEAD_S = 5.0
SSV2_LOOK_AHEAD_M = (20.0, 50.0)
#: What it follows: ssv2's front entity is any entity on its way, an object
#: (a cone, a barricade) as much as a vehicle.
_AHEAD_KINDS = ("ego", "vehicle", "motorcycle", "bicycle", "prop")

#: How far on ssv2's way straight on a vehicle with no route is routed.
_STRAIGHT_ROUTE_M = 2000.0

_RULES = {
    "lessThan": "less_than",
    "lessOrEqual": "less_than_or_equal",
    "greaterThan": "greater_than",
    "greaterOrEqual": "greater_than_or_equal",
    "equalTo": "equal_to",
}

_COLLISION_TYPES = {
    "vehicle": "VEHICLE",
    "pedestrian": "PEDESTRIAN",
    "miscellaneous": "STATIC",
}

_DISTANCE_TYPES = {
    "longitudinal": "LONGITUDINAL",
    "lateral": "LATERAL",
    "euclidianDistance": "EUCLIDEAN",
    "euclideanDistance": "EUCLIDEAN",
    "cartesianDistance": "EUCLIDEAN",
}

#: Autoware's ``limit.min_acc`` (autoware_launch, ``common.param.yaml``), as a
#: braking magnitude: the hardest it plans to brake.
AUTOWARE_LIMIT_DECEL_MPS2 = 2.5
#: Autoware's ``normal.min_acc`` (the same file), as a braking magnitude: how
#: hard it brakes for an ordinary slow-down.
AUTOWARE_NORMAL_DECEL_MPS2 = 1.0
_ELEMENT_STATES = {state.value for state in ActionState}
#: Autoware's turn indicator reports (``TurnIndicatorsReport``), as the
#: framework's turn_indicator condition names what a vehicle shows.
_TURN_INDICATORS = {
    "DISABLE": "OFF",
    "ENABLE_LEFT": "LEFT",
    "ENABLE_RIGHT": "RIGHT",
}
#: Autoware control_evaluator's metric topics a UserDefinedValueCondition may
#: read (``/control/control_evaluator/metrics/<name>``) that the document
#: measures itself: the distance from the ego's body to the nearest
#: uncrossable boundary on its left or right, as an area_distance condition
#: to the linestrings of :data:`UNCROSSABLE_BOUNDARY_ATTRIBUTES` on that side.
#: Every other metric topic is left out.
_CONTROL_EVALUATOR_METRICS = "/control/control_evaluator/metrics/"
_UNCROSSABLE_BOUNDARY_SIDES = {
    "left_uncrossable_boundary_distance": "left",
    "right_uncrossable_boundary_distance": "right",
}
#: The linestrings that are Autoware's uncrossable boundaries, as an area's
#: ``attributes``: boundary_departure_checker's default uncrossable types
#: (``get_uncrossable_linestrings_near_pose``), ``road_border`` alone, matched
#: on the linestring's ``type``, which control_evaluator leaves as they are.
UNCROSSABLE_BOUNDARY_ATTRIBUTES = "type=road_border"
#: The rules that hold at a large distance, where Autoware reads its search
#: distance for no boundary in reach and the area_distance condition reads
#: nothing, and so does not hold.
_HOLDS_FAR_RULES = ("greaterThan", "greaterOrEqual")
#: The rules that hold below their value: where it is at least Autoware's
#: least search distance (5 m, with a footprint of no offset), Autoware may
#: hold for a boundary out of its reach, or none, that the document measures
#: as far as it is.
_HOLDS_NEAR_RULES = ("lessThan", "lessOrEqual")
_LEAST_SEARCH_DISTANCE_M = 5.0
#: A phase ssv2 holds (``duration: INF``) as a document's phase: long enough
#: that no run sees it end (:meth:`_Translation._phase_duration`).
_HELD_PHASE_S = 1.0e7
#: The states a check that runs no command is in once done, and stays in
#: (:meth:`_Translation._no_op_event`).
_DONE_STATES = ("completeState", "endTransition")
#: The shell commands that do nothing: a check's only action.
_NO_OP_COMMANDS = re.compile(r"\s*(?::|true|echo(?:\s.*)?)\s*", re.S)


#: The entity kinds a driver drives along the lanes, keeping a lane offset.
_ROAD_USER_KINDS = ("ego", "vehicle", "motorcycle", "bicycle")


def _lane_offset_given(position: Optional[Node], values: Any) -> bool:
    """Whether *position* is a LanePosition or RelativeLanePosition with a
    non-zero ``offset``: a place off its lane's centre that ssv2 drives a
    road user on from at that offset."""
    kind, body = choice(position)
    if kind not in ("LanePosition", "RelativeLanePosition"):
        return False
    return bool(values.number(attr(body, "offset", "0")) != 0)


def _latched_after(node: "ConditionNode", started: "ConditionNode") -> "ConditionNode":
    """*node* with each ``sticky`` in it latching only once *started* holds.

    ssv2 evaluates an event's start trigger only while its act runs, so a
    ``conditionEdge: sticky`` there latches on what happens after the act
    started -- not on a standstill at the scenario's start, say, before the
    act it guards began.

    *started* is shared by each ``sticky``, not copied, and a node *node*
    shares is latched once (:func:`_simplify`): a chain of checks or flags,
    each latching the one before, would otherwise copy twice as much a
    link (#4687).  A *started* that always holds (:func:`_simplify`) changes
    nothing, so *node* is as it was."""
    if _simplify(started) is None:
        return node
    latched: dict[int, "ConditionNode"] = {}

    def latch(each: "ConditionNode") -> "ConditionNode":
        found = latched.get(id(each))
        if found is None:
            children = [latch(c) for c in each.children]
            if each.type == "sticky":
                children = [_node("all", [started, *children])]
            found = latched[id(each)] = each.model_copy(update={"children": children})
        return found

    return latch(node)


def _walk_straight_command(action: Node) -> bool:
    """Whether *action* is ssv2's ``WalkStraightAction`` custom command."""
    command = child(child(action, "UserDefinedAction"), "CustomCommandAction")
    command_type = attr(command, "type") if command is not None else None
    return (
        isinstance(command_type, str) and command_type.strip() == "WalkStraightAction"
    )


def _no_op_command(action: Node) -> bool:
    """Whether *action* is a custom command that does nothing
    (:data:`_NO_OP_COMMANDS`)."""
    command = child(child(action, "UserDefinedAction"), "CustomCommandAction")
    command_type = attr(command, "type") if command is not None else None
    return command_type is not None and bool(_NO_OP_COMMANDS.fullmatch(command_type))


#: set_speed's band for a speed reached (``ARRIVAL_TOLERANCE_KMH`` and
#: ``ARRIVAL_TOLERANCE_FRACTION`` of actions/set_speed.py, which the
#: converter does not import: it runs without CARLA).
_ARRIVAL_MIN_MPS = 0.5 / 3.6
_ARRIVAL_FRACTION = 0.03


def _arrival_band(speed_mps: float) -> float:
    """How near *speed_mps* set_speed holds a vehicle to have reached it."""
    return max(_ARRIVAL_MIN_MPS, _ARRIVAL_FRACTION * abs(speed_mps))


_VEHICLE_KINDS = {
    "bicycle": "bicycle",
    "motorbike": "motorcycle",
}

_GREATER = ("greater_than", "greater_than_or_equal")

#: The limits ssv2 holds a walker to, by its controller's property, and the
#: default of each (``SimulatorCore::applyAssignControllerAction``;
#: ``DynamicConstraints.msg``).
_WALKER_LIMITS = {"maxSpeed": 50.0, "maxAcceleration": 10.0, "maxDeceleration": 10.0}
#: The kinds of entity a catalog entry may be.
_ENTITY_KINDS = ("Vehicle", "Pedestrian", "MiscObject")
#: The elements a ScenarioObject's entity may be (its other child is its
#: ObjectController).
_ENTITY_OBJECTS = (
    "Vehicle",
    "Pedestrian",
    "MiscObject",
    "CatalogReference",
    "EntitySelection",
    "ExternalObjectReference",
)

Severity = Literal["info", "warning", "error"]


@dataclass(frozen=True)
class Diagnostic:
    """Something the conversion says about the scenario: ``info`` (carried
    over, but differently written), ``warning`` (the document may not do
    what the scenario does) or ``error`` (left out)."""

    severity: Severity
    path: str
    message: str

    def __str__(self) -> str:
        return f"{self.severity}: {self.path}: {self.message}"


@dataclass(frozen=True)
class MapFiles:
    """The map a converted document runs on.

    ``group`` / ``name`` name a built-in map group of the framework
    (``nishishinjuku``, ``town10hd_opt``); ``lanelet2`` / ``xodr`` are its
    files on this machine, read for the geometry the conversion needs (world
    positions, neighbouring lanes, speed limits) and, without a group,
    written into the document as its map.  ``directory`` and ``source`` are
    the framework's ``map.directory`` / ``map.source``.
    """

    group: Optional[str] = None
    name: Optional[str] = None
    lanelet2: Optional[str] = None
    xodr: Optional[str] = None
    directory: Optional[str] = None
    source: Optional[str] = None
    #: Whether to write ``lanelet2`` / ``xodr`` into the document's map block.
    write_paths: bool = True


@dataclass
class Conversion:
    """One document a scenario converted to, and what was said about it."""

    document: "ScenarioDocument"
    diagnostics: list[Diagnostic]
    #: The case of a scenario expanded into one document per case: the
    #: modifier and parameter values by name (empty for an unexpanded one).
    case: dict[str, str] = field(default_factory=dict)

    @property
    def errors(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.severity == "error"]


# ---------------------------------------------------------------- the map


@dataclass
class _Place:
    lanelet_id: int
    s: Any = 0.0
    t: float = 0.0
    heading: float = 0.0


class LoadedMap:
    """A Lanelet2 map the converter reads, with what it derives from it: the
    routing graph and the traffic rules ssv2 reads the map with.

    Each is made once, when first asked for.  A conversion only reads them
    (no attribute is written, no primitive added or moved, nothing is kept on
    the map by lanelet), so one :class:`LoadedMap` serves any number of
    conversions on the map, one after another, each converting as it would
    on a map of its own: pass it to :func:`convert_source` as *loaded_map*.
    The Scenario Editor keeps one between imports (:mod:`.editor`).

    *load* reads the map.  A load that raises is not kept, so the next
    conversion asking tries again, as one on a map of its own would; with
    *keep_failure* it raises the same error again instead, without reading
    the map again (the editor's import, where a broken map would otherwise be
    read once per scenario).
    """

    def __init__(self, load: Callable[[], Any], *, keep_failure: bool = False) -> None:
        self._load = load
        self._keep_failure = keep_failure
        self._failure: Optional[Exception] = None
        self._map: Any = None
        self._graph: Any = None
        self._rules: Any = None

    @classmethod
    def of_files(
        cls,
        lanelet2: Union[str, Path],
        xodr: Optional[Union[str, Path]] = None,
        *,
        cached: bool = False,
        keep_failure: bool = False,
    ) -> LoadedMap:
        """The map of these files, read when first asked for
        (:func:`~..sweeper.map_loader.load_lanelet2_map`; *cached*: shared
        with the rest of the process)."""

        def load() -> Any:
            from ..sweeper.map_loader import load_lanelet2_map  # noqa: PLC0415

            return load_lanelet2_map(lanelet2, xodr, cached=cached)

        return cls(load, keep_failure=keep_failure)

    @property
    def loaded(self) -> bool:
        """Whether the map has been read."""
        return self._map is not None

    def lanelet_map(self) -> Any:
        if self._failure is not None:
            raise self._failure.with_traceback(None)
        if self._map is None:
            try:
                self._map = self._load()
            except Exception as error:
                if self._keep_failure:
                    self._failure = error
                raise
        return self._map

    def graph(self) -> Any:
        from ..coordinate.map_manager import create_routing_graph  # noqa: PLC0415

        lanelet_map = self.lanelet_map()
        if self._graph is None:
            self._graph = create_routing_graph(lanelet_map)
        return self._graph

    def rules(self) -> Any:
        import lanelet2  # noqa: PLC0415

        if self._rules is None:
            # ssv2's hdmap_utils reads the map with these rules.
            self._rules = lanelet2.traffic_rules.create(
                lanelet2.traffic_rules.Locations.Germany,
                lanelet2.traffic_rules.Participants.Vehicle,
            )
        return self._rules


class _Geometry:
    """The Lanelet2 map's geometry, loaded once when first asked for, or the
    :class:`LoadedMap` given."""

    def __init__(self, files: MapFiles, loaded: Optional[LoadedMap] = None) -> None:
        self.files = files
        self._loaded = loaded
        if self._loaded is None and files.lanelet2:
            # Shared with the other scenarios converted on this map.
            self._loaded = LoadedMap.of_files(files.lanelet2, files.xodr, cached=True)

    def _held(self, needed_for: str) -> LoadedMap:
        if not self.files.lanelet2 or self._loaded is None:
            raise Unsupported(f"{needed_for}, with no Lanelet2 map to work it out on")
        return self._loaded

    def lanelet_map(self, needed_for: str) -> Any:
        return self._held(needed_for).lanelet_map()

    def lanelet(self, lanelet_id: int, needed_for: str) -> Any:
        layer = self.lanelet_map(needed_for).laneletLayer
        if lanelet_id not in layer:
            raise Unsupported(f"lanelet {lanelet_id} is not on the map")
        return layer[lanelet_id]

    def graph(self, needed_for: str) -> Any:
        return self._held(needed_for).graph()

    def signal_elements(self, signal_id: int) -> list[int]:
        """The regulatory elements ssv2's traffic signal id *signal_id*
        names: itself, if it is one; else every traffic light element that
        refers to it (it is a traffic light's linestring, as ssv2 takes)."""
        if not self.files.lanelet2:
            return [signal_id]
        layer = self.lanelet_map("a traffic signal").regulatoryElementLayer
        if signal_id in layer:
            return [signal_id]
        found = []
        for element in layer:
            parameters = element.parameters
            refers = parameters["refers"] if "refers" in parameters else []
            if any(getattr(r, "id", None) == signal_id for r in refers):
                found.append(int(element.id))
        if not found:
            raise Unsupported(f"traffic signal {signal_id} is not on the map")
        return sorted(found)

    def length(self, lanelet: Any) -> float:
        from ..trajectory.relative_lane import _length  # noqa: PLC0415

        return _length(lanelet)

    def speed_limit_kmh(self, lanelet_id: int) -> float:
        needed_for = "the speed limit of its lane"
        lanelet = self.lanelet(lanelet_id, needed_for)
        return float(self._held(needed_for).rules().speedLimit(lanelet).speedLimit)

    def pose(self, place: _Place) -> tuple[float, float, float]:
        """The map-frame pose (x, y, yaw) of a lanelet pose, as the framework
        reads one (``trajectory.relative_lane``'s centreline walk: a vertex
        belongs to the segment that starts there)."""
        from ..trajectory.relative_lane import (  # noqa: PLC0415
            _centreline,
            _heading_at,
            _point_at,
        )

        lanelet = self.lanelet(place.lanelet_id, "a lane pose")
        points = _centreline(lanelet)
        if len(points) < 2:
            raise Unsupported(f"lanelet {place.lanelet_id} has no centreline")
        s = float(place.s) if not isinstance(place.s, str) else 0.0
        s = min(max(s, 0.0), self.length(lanelet))
        x, y = _point_at(points, s)
        direction = _heading_at(points, s)
        return (
            x - math.sin(direction) * place.t,
            y + math.cos(direction) * place.t,
            direction + place.heading,
        )

    def locate(self, x: float, y: float, yaw: Optional[float]) -> _Place:
        """The lanelet pose of a map-frame pose, on the lanelet the framework
        puts it on (``trajectory.relative_lane.reference_lane_pose``): of the
        lanelets nearest, the one whose direction is nearest its heading, then
        the lowest id.  With no heading, the lowest id of them."""
        from ..coordinate.stacked import lanelets_at  # noqa: PLC0415
        from ..trajectory.relative_lane import (  # noqa: PLC0415
            _arc,
            reference_lane_pose,
        )

        lanelet_map = self.lanelet_map("a world position")
        if yaw is not None:
            try:
                pose = reference_lane_pose(lanelet_map, x, y, yaw)
            except ValueError:
                raise Unsupported("a world position on no lanelet") from None
            return _Place(
                int(pose.lanelet_id),
                round(float(pose.s), 3),
                round(float(pose.t), 3),
                round(float(pose.heading), 4),
            )
        found = lanelets_at(lanelet_map.laneletLayer, x, y, lambda _ll: (0.0, None))
        if not found:
            raise Unsupported("a world position on no lanelet")
        lanelet = min((ll for _dz, ll, _ in found), key=lambda ll: int(ll.id))
        s, t = _arc(lanelet, x, y)
        return _Place(int(lanelet.id), round(s, 3), round(t, 3), 0.0)


def _straight_on(lanelets: Iterable[Any]) -> Optional[Any]:
    """Of the lanelets following (or preceding) one, in the routing graph's
    order, the one to go on along: the one tagged ``turn_direction:
    straight``, else the first; ``None`` for none.  It is the rule the
    importer's way straight on follows, as ssv2 routes a vehicle with no route
    of its own.

    Every walk along the lanes here takes it -- a relative lane position's
    ``ds`` (through the framework's
    :func:`~..trajectory.relative_lane.advance_along_lane`), the way straight
    on a vehicle is routed, a lane change's target ahead, a pedestrian's
    default walk -- so each goes the same way at a fork (#4526)."""
    options = list(lanelets)
    for lanelet in options:
        if (
            TURN_DIRECTION_TAG in lanelet.attributes
            and lanelet.attributes[TURN_DIRECTION_TAG] == "straight"
        ):
            return lanelet
    return options[0] if options else None


# ---------------------------------------------------------------- conditions


def _node(
    type_: str, children_: Sequence["ConditionNode"] = (), **params: Any
) -> "ConditionNode":
    from ..authoring.models import ConditionNode  # noqa: PLC0415

    return ConditionNode(type=type_, params=params, children=list(children_))


def _on_edge(node: "ConditionNode", edge: str) -> "ConditionNode":
    """*node* on its rising and/or falling edge, as ssv2 evaluates one.

    ssv2 fires an edge only on a change it has seen: a condition already true
    when the run starts never rises.  The framework evaluates a condition by
    its value, so the edge is the value now against one seen before: risen,
    once it has been false (``sticky(not c)``) and is true; fallen, once it
    has been true and is false.  *node* is shared, not copied
    (:func:`_simplify`)."""

    def negated(c: "ConditionNode") -> "ConditionNode":
        # Whether the child holds, not its verdict: a condition that does not
        # hold has no verdict yet (NotCondition's holds_when_pending).
        return _node("not", [c], holds_when_pending=True)

    def sticky(c: "ConditionNode") -> "ConditionNode":
        return _node("sticky", [c])

    rising = _node("all", [sticky(negated(node)), node])
    falling = _node("all", [sticky(node), negated(node)])
    if edge == "rising":
        return rising
    if edge == "falling":
        return falling
    return _node("any", [rising, falling])


def _simplify(
    node: Optional["ConditionNode"], keep_latches: bool = False
) -> Optional["ConditionNode"]:
    """*node* without what always holds once the run has started; ``None``
    when nothing is left (the trigger holds at once).

    ssv2 starts most acts on ``SimulationTime > 0``: true from the first tick,
    and a zero duration the framework refuses.  So ``elapsed_time`` past 0 is
    dropped, an ``all`` drops what is dropped, an ``any`` with a dropped child
    holds at once, and a ``sticky`` of nothing is nothing.

    The translation shares a condition where it repeats one -- an edge, an
    act's trigger in each latch, a check or a flag in each trigger that
    waits on it -- rather than copying it: no condition is changed once it
    is made, and the document is read again from its dump
    (:meth:`_Translation.document`), which copies each.  So a trigger is a
    graph -- written out as a tree, a chain's would double a link -- and
    this, as :func:`_latched_after`, :func:`_depth` and the passes'
    comparison (:func:`_shape`) do, visits each node once (#4687).

    *keep_latches* keeps a ``sticky`` of nothing, as one of ``always_true``:
    a trigger that is waited on is yet to be latched after an act's start
    (:func:`_latched_after`), which that ``sticky`` then holds from."""
    simplified: dict[int, Optional["ConditionNode"]] = {}

    def simplify(each: "ConditionNode") -> Optional["ConditionNode"]:
        key = id(each)
        if key not in simplified:
            simplified[key] = _simplified(each, simplify, keep_latches)
        return simplified[key]

    return None if node is None else simplify(node)


def _simplified(
    node: "ConditionNode",
    simplify: Callable[["ConditionNode"], Optional["ConditionNode"]],
    keep_latches: bool,
) -> Optional["ConditionNode"]:
    """:func:`_simplify` of *node*, its children by *simplify*."""
    t = node.type
    if t == "elapsed_time":
        duration = node.params.get("duration_seconds", 0.0)
        trivial = (
            node.params.get("rule") in _GREATER
            and not isinstance(duration, str)
            and duration <= 0.0
        )
        return None if trivial else node
    if t == "always_true":
        return None
    if t in ("all", "any", "sticky"):
        kids = [simplify(c) for c in node.children]
        if t == "any" and any(c is None for c in kids):
            return None
        kept = [c for c in kids if c is not None]
        if not kept:
            if t == "sticky" and keep_latches:
                return _node("sticky", [_node("always_true")])
            return None
        if len(kept) == 1 and t != "sticky":
            return kept[0]
        return node.model_copy(update={"children": kept})
    return node.model_copy(
        update={
            "children": [
                c if (c := simplify(k)) is not None else _node("always_true")
                for k in node.children
            ]
        }
    )


class _Never:
    """A trigger none of whose condition groups the document can say."""


_NEVER = _Never()
_Trigger = Union["ConditionNode", None, _Never]


# ---------------------------------------------------------------- the translation


def _look_ahead(entity_id: str) -> dict[str, Any]:
    """The condition a vehicle *entity_id* is ahead within ssv2's look-ahead
    of: within the short distance, or within the time and the long one."""
    near, far = SSV2_LOOK_AHEAD_M

    def within(metres: float) -> dict[str, Any]:
        return {
            "type": "entity_distance",
            "params": {
                "source": entity_id,
                "target": "$candidate",
                "rule": "less_than",
                "distance": metres,
            },
        }

    return {
        "type": "any",
        "children": [
            within(near),
            {
                "type": "all",
                "children": [
                    {
                        "type": "time_headway",
                        "params": {
                            "entity": entity_id,
                            "target": "$candidate",
                            "rule": "less_than",
                            "seconds": SSV2_LOOK_AHEAD_S,
                        },
                    },
                    within(far),
                ],
            },
        ],
    }


def _snake(name: str, used: set[str], fallback: str) -> str:
    """A lower_snake_case id for *name*, unique among *used*."""
    base = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    base = re.sub(r"[^a-z0-9]+", "_", base.lower()).strip("_") or fallback
    if not base[0].isalpha():
        base = f"{fallback}_{base}"
    candidate, n = base, 2
    while candidate in used:
        candidate, n = f"{base}_{n}", n + 1
    used.add(candidate)
    return candidate


def _signal_colour(state: str) -> str:
    """The colour of an ssv2 signal state (``red solidOn circle``, ``green``)."""
    words = state.lower().replace(";", " ").replace(",", " ").split()
    for colour in ("red", "amber", "yellow", "green"):
        if colour in words:
            return "yellow" if colour == "amber" else colour
    raise Unsupported(f"the signal state {state!r}")


class _Learned(NamedTuple):
    """What a storyboard pass learned, which the next reads
    (:meth:`_Translation._storyboard`)."""

    #: The action ids and the event ids, by name.
    ids: tuple[dict[str, list[str]], dict[str, list[str]]]
    #: The scopes' action ids: element type -> name -> ids.
    elements: dict[str, dict[str, list[str]]]
    #: The flags: parameter -> (value, setting event's trigger) each.
    sets: dict[str, list[tuple[str, Any]]]
    #: The checks: element type -> name -> when each is done.
    done: dict[str, dict[str, list["ConditionNode"]]]
    #: The SpeedActions' ends (:meth:`_Translation._speed_end`).
    speed_ends: dict[str, tuple[str, Any]]
    #: :meth:`_Translation._content` and :meth:`_Translation._known`.
    content: dict[tuple[str, ...], str]
    known: frozenset[tuple[str, str]]


@dataclass
class _Entity:
    name: str
    id: str
    kind: str  # the document kind
    node: Node  # the object element (Vehicle, Pedestrian, MiscObject)
    values: Values  # scoped to the catalog entry it came from
    autoware: bool = False
    #: Its ``ObjectController``'s controller, inline or from a catalog, and
    #: the parameters it is read with (the catalog entry's, with the
    #: reference's assignments).
    controller: Optional[Node] = None
    controller_values: Optional[Values] = None


@dataclass(frozen=True)
class _EventAction:
    """An event's ``Action`` as the document makes it: the source's node,
    and the speed a pedestrian walks the route it gives at, where the event
    also sets one (:meth:`_Translation._fold_walking_speed`)."""

    node: Node
    walking_speed: Optional[str] = None


#: The parameter of each action type that gives its road user a lane offset
#: to keep as it drives on.
_LANE_OFFSET_PARAMS = {
    "lane_change": "target_lane_offset_m",
    "lane_offset": "offset_m",
    "teleport": "lane_offset_m",
    "routing": "lane_offset_m",
}


def _sets_lane_offset(action_type: str, params: dict[str, Any]) -> bool:
    """Whether an action of *action_type* with *params* leaves its road user
    off its lane's centre: a non-zero offset."""
    name = _LANE_OFFSET_PARAMS.get(action_type)
    if name is None:
        return False
    value = params.get(name)
    if value is None or isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return value != 0
    return True


class _Translation:
    def __init__(
        self,
        root: Node,
        *,
        source: SourceScenario,
        geometry: _Geometry,
        catalogs: Catalogs,
        packages: Packages,
        options: Mapping[str, Any],
        variations: Sequence[Axis],
    ) -> None:
        self.root = root
        self.source = source
        self.geometry = geometry
        self.catalogs = catalogs
        self.packages = packages
        self.options = options
        self.variations = variations
        self.diagnostics: list[Diagnostic] = []
        self.entities: dict[str, _Entity] = {}
        #: Entities (by source name) whose document driver is Autoware.
        self._autoware_driven: set[str] = set()
        self.models: dict[str, "Entity"] = {}
        self.actions: list[Any] = []
        #: The document's entity selectors (:meth:`_following`).
        self.selectors: list[Any] = []
        self.pass_conditions: list["ConditionNode"] = []
        self.fail_conditions: list["ConditionNode"] = []
        #: The triggers this pass wrote that the document's budget counts
        #: (:meth:`_why_left_out`): each one's rank (the stop trigger 0, an
        #: ``exitSuccess`` or ``exitFailure`` 1, an action 2), key and size,
        #: in the storyboard's order; and how often this pass met each place.
        self._budgeted: list[tuple[int, tuple[str, ...], int]] = []
        self._budget_places: dict[tuple[str, ...], int] = {}
        #: The triggers left out to keep the document within its budget
        #: (:meth:`_over_budget`), by key, with why: kept from pass to pass,
        #: and only ever added to.
        self._left_out: dict[tuple[str, ...], str] = {}
        #: Where each action this pass wrote and each ``exitSuccess``,
        #: ``exitFailure`` and stop trigger (by the node's ``id()``) came
        #: from, to say so should it be left out (:meth:`_without_dangling`).
        self._written_at: dict[str, str] = {}
        self._verdicts_at: dict[int, str] = {}
        self.action_ids: dict[str, list[str]] = {}
        self.event_ids: dict[str, list[str]] = {}
        #: Storyboard element type -> name -> the document action ids it became.
        self.element_ids: dict[str, dict[str, list[str]]] = {}
        self._open_scopes: list[list[str]] = []
        #: Storyboard element type -> name -> when its no-op commands are done
        #: (:meth:`_no_op_event`); each open scope's list, by the scope's id,
        #: with the (type, name)s it is the list of.
        self.element_done: dict[str, dict[str, list["ConditionNode"]]] = {}
        self._done_of: dict[
            int, tuple[list["ConditionNode"], list[tuple[str, str]]]
        ] = {}
        self._learned_done: dict[str, dict[str, list["ConditionNode"]]] = {}
        self._learned: tuple[dict[str, list[str]], dict[str, list[str]]] = ({}, {})
        self._learned_elements: dict[str, dict[str, list[str]]] = {}
        self.parameter_sets: dict[str, list[tuple[str, Any]]] = {}
        self._learned_sets: dict[str, list[tuple[str, Any]]] = {}
        #: The SpeedActions ssv2 holds done once their actor is at a speed
        #: (:meth:`_speed_end`): action id -> (actor, m/s), this pass's and
        #: the pass before's (learned as the ids are).
        self._speed_ends: dict[str, tuple[str, Any]] = {}
        self._learned_speed_ends: dict[str, tuple[str, Any]] = {}
        #: What the pass before learned beyond the ids (:meth:`_content`), and
        #: what it found (:meth:`_known`).
        self._learned_content: dict[tuple[str, ...], str] = {}
        self._learned_known: frozenset[tuple[str, str]] = frozenset()
        #: Each shape of a condition the passes compared (:func:`_shape`).
        self._shapes: dict[str, int] = {}
        #: The flags (``("flag", ref)``) and checks (``("check", type,
        #: name)``) a trigger read as it was translated, this pass: the
        #: current one's, the act's, and the event's with its act's; and what
        #: each flag's setting events and each check's (by its type and name)
        #: read.
        self._reads: set[tuple[str, ...]] = set()
        self._act_reads: set[tuple[str, ...]] = set()
        self._event_reads: set[tuple[str, ...]] = set()
        self._flag_reads: dict[str, set[tuple[str, ...]]] = {}
        self._done_reads: dict[tuple[str, str], set[tuple[str, ...]]] = {}
        #: The flags and checks that wait on themselves, this pass.
        self._endless: set[tuple[str, ...]] = set()
        self._used_action_ids: set[str] = set()
        self._speeded: set[str] = set()
        # The source never changes during a translation: read once.
        self._groups_by_actor: Optional[dict[str, list[Node]]] = None
        self._commanded: Optional[set[float]] = None
        self._assigned_parameters: Optional[set[str]] = None
        #: The entities the storyboard adds during the run, by name
        #: (:meth:`_never_added`).
        self._added: Optional[set[str]] = None
        self.values = Values(self._parameters())

    # ---------------------------------------------------------- diagnostics

    def say(self, severity: Severity, path: str, message: str) -> None:
        self.diagnostics.append(Diagnostic(severity, path, message))

    def info(self, path: str, message: str) -> None:
        self.say("info", path, message)

    def warn(self, path: str, message: str) -> None:
        self.say("warning", path, message)

    def error(self, path: str, message: str) -> None:
        self.say("error", path, message)

    # ---------------------------------------------------------- parameters

    def _parameters(self) -> dict[str, Parameter]:
        out: dict[str, Parameter] = {}
        for name, type_, value in declarations(self.root):
            out[name] = Parameter(name, type_, value)
        storyboard = child(self.root, "Storyboard")
        for story in children(storyboard, "Story"):
            for name, type_, value in declarations(story):
                out.setdefault(name, Parameter(name, type_, value))
                out[f"{attr(story, 'name')}::{name}"] = Parameter(name, type_, value)
        # Parameters actions set change during the run.
        for action in _walk(self.root, "ParameterAction"):
            ref = attr(action, "parameterRef")
            if ref and ref in out:
                out[ref].changes = True
        for action in _walk(self.root, "ParameterSetAction") + _walk(
            self.root, "ParameterModifyAction"
        ):
            ref = attr(action, "parameterRef")
            if ref and ref in out:
                out[ref].changes = True
        # Variations: a parameter a distribution varies, a modifier read as one.
        for axis in self.variations:
            for i, name in enumerate(axis.names):
                values = []
                for row in axis.rows:
                    try:
                        values.append(float(row[i]))
                    except ValueError:
                        values = []
                        break
                if axis.binding == "parameter" and name in out:
                    out[name].varied = True
                    out[name].sweep_values = values
                elif axis.binding == "modifier":
                    out[name] = Parameter(
                        name,
                        "double",
                        axis.rows[0][i] if axis.rows else "0",
                        varied=True,
                        sweep_values=values,
                    )
        return out

    # ---------------------------------------------------------- the document

    def document(self) -> "ScenarioDocument":
        from ..authoring.models import (  # noqa: PLC0415
            Assertions,
            DocumentParameter,
            DocumentSweep,
            MapRef,
            ScenarioDocument,
        )

        header = child(self.root, "FileHeader")
        self._entities()
        self._storyboard()
        entities = list(self.models.values())
        if not self.pass_conditions:
            self.warn(
                "Storyboard",
                "nothing ends the run with success: it passes only by not failing "
                "before the timeout",
            )
        parameters = []
        sweep: dict[str, list[dict[str, Any]]] = {}
        for source_name, name in self.values.exposed.items():
            p = self.values.parameters[source_name]
            parameters.append(
                DocumentParameter(
                    name=name,
                    default=float(self.values.read(p.value).value),
                    description=f"ssv2 parameter {source_name}"
                    if not p.varied
                    or p.type != "double"
                    or source_name in self._declared()
                    else f"ssv2 ScenarioModifier {source_name}",
                )
            )
            if p.varied and p.sweep_values:
                sweep[name] = [{"type": "values", "values": p.sweep_values}]
        parameters += self._road_user_bounds({p.name for p in parameters})
        stem = self.source.name.rsplit("/", 1)[-1]
        stem = re.sub(r"\.[^.]*$", "", stem) if stem else ""
        timeout = float(self.options.get("timeout") or DEFAULT_TIMEOUT_S)
        from ..authoring.package_names import framework_name_problem  # noqa: PLC0415

        scenario_id = self.options.get("scenario_id") or _snake(stem, set(), "scenario")
        if not self.options.get("scenario_id") and framework_name_problem(scenario_id):
            scenario_id = f"{scenario_id}_ssv2"
        document = ScenarioDocument(
            id=scenario_id,
            title=self.options.get("title") or stem or "scenario",
            description=self._description(header),
            timeout_seconds=timeout,
            map=MapRef(**self._map()),
            entities=entities,
            selectors=self.selectors,
            actions=self.actions,
            assertions=Assertions.model_validate(
                {"pass": self.pass_conditions, "fail": self.fail_conditions}
            ),
            parameters=parameters,
            sweep=DocumentSweep(constraints=sweep) if sweep else None,
        )
        # A condition is copied where an edge or an act's trigger repeats it:
        # read again without condition ids, each gets the one its place
        # derives -- unique, and the same every time the scenario converts.
        data = _without_condition_ids(
            document.model_dump(mode="json", by_alias=True, exclude_none=True)
        )
        return ScenarioDocument.model_validate(data)

    def _road_user_bounds(self, taken: set[str]) -> list[Any]:
        """What other road users may do, as the framework's ego driver keeps
        clear of it (``authoring.road_user_bounds``): a lateral and a braking
        bound for each kind of road user the scenario places.

        The braking bound is the scenario's own where it gives one -- the
        hardest ``Performance.maxDeceleration`` of that kind, which ssv2 holds
        each vehicle to -- and otherwise, as the lateral bound, the published
        figure the editor's starter uses (JAMA Ver 4.0); a pedestrian's are
        :meth:`_pedestrian_bounds`."""
        from ..authoring.models import DocumentParameter  # noqa: PLC0415
        from ..authoring.starter import _vehicle_bounds  # noqa: PLC0415

        published = {p.name.replace("vehicle_", "", 1): p for p in _vehicle_bounds()}
        out = []
        kinds: dict[str, list[_Entity]] = {}
        for e in self.entities.values():
            if e.kind not in ("ego", "prop"):
                kinds.setdefault(e.kind, []).append(e)
        for kind, members in kinds.items():
            if kind == "pedestrian":
                bounds = self._pedestrian_bounds(members)
            else:
                decels = []
                for e in members:
                    performance = child(e.node, "Performance")
                    try:
                        decel_of = e.values.number(attr(performance, "maxDeceleration"))
                    except Unsupported:
                        continue
                    # An unbounded one (INF, which ssv2 allows) bounds nothing.
                    if math.isfinite(decel_of):
                        decels.append(decel_of)
                lateral = published["lateral_speed_max_mps"]
                decel = (
                    (
                        max(decels),
                        "m/s^2",
                        "The hardest Performance.maxDeceleration the scenario gives",
                    )
                    if decels
                    else (
                        published["decel_max_mps2"].default,
                        "m/s^2",
                        published["decel_max_mps2"].description,
                    )
                )
                bounds = [
                    (
                        "lateral_speed_max_mps",
                        lateral.default,
                        lateral.unit,
                        lateral.description,
                    ),
                    ("decel_max_mps2", *decel),
                ]
            for field_name, value, unit, description in bounds:
                name = f"{kind}_{field_name}"
                if name in taken:
                    continue
                out.append(
                    DocumentParameter(
                        name=name,
                        default=value,
                        unit=unit,
                        description=description,
                        min=0.0,
                        max=value,
                    )
                )
        if self._autoware_driven and EGO_DECEL_PARAMETER not in taken:
            # Autoware plans no harder a stop than its limit: a driver standing
            # in for it keeps to the same (the preview's limits.max_decel_mps2).
            out.append(
                DocumentParameter(
                    name=EGO_DECEL_PARAMETER,
                    default=AUTOWARE_LIMIT_DECEL_MPS2,
                    unit="m/s^2",
                    description=(
                        "The hardest the ego plans to brake: Autoware's "
                        "limit.min_acc (autoware_launch's common.param.yaml)"
                    ),
                    min=0.0,
                    max=AUTOWARE_LIMIT_DECEL_MPS2,
                )
            )
        if self._autoware_driven and EGO_PACE_DECEL_PARAMETER not in taken:
            out.append(
                DocumentParameter(
                    name=EGO_PACE_DECEL_PARAMETER,
                    default=AUTOWARE_NORMAL_DECEL_MPS2,
                    unit="m/s^2",
                    description=(
                        "How hard the ego brakes for an ordinary slow-down: "
                        "Autoware's normal.min_acc (autoware_launch's "
                        "common.param.yaml)"
                    ),
                    min=0.0,
                    max=AUTOWARE_LIMIT_DECEL_MPS2,
                )
            )
        return out

    def _pedestrian_bounds(
        self, walkers: Sequence[_Entity]
    ) -> list[tuple[str, float, str, str]]:
        """The pedestrians' bounds, as ``(setting, value, unit, description)``:
        the limits ssv2 holds each walker to, which its controller's
        ``maxSpeed``, ``maxAcceleration`` and ``maxDeceleration`` properties
        give (``AssignControllerAction``, as ssv2 assigns the
        ``ObjectController`` when it adds the walker), else ssv2's defaults
        (50 m/s, 10 m/s^2, 10 m/s^2).

        The lateral bound is the fastest the scenario walks one (1.4 m/s,
        the framework's walking speed, where it gives none faster) held to
        the largest ``maxSpeed``; the braking bound the hardest
        ``maxDeceleration``; an acceleration bound is given only where a
        controller gives ``maxAcceleration``. A controller from a catalog is
        read with its entry's parameters and the reference's assignments.
        An unbounded limit (``INF``), a negative one or one that cannot be
        read bounds nothing, as a vehicle's ``Performance`` does not: that
        walker counts with ssv2's default (10 m/s^2 for braking), as a
        vehicle with an ``INF`` ``maxDeceleration`` counts with the
        published one."""
        walking = [1.4] + [
            float(self.values.read(_absolute_speed(a)).value)
            for a in _walk(child(self.root, "Storyboard"), "PrivateAction")
            if _absolute_speed(a) is not None
            and _is_float(str(self.values.read(_absolute_speed(a)).value))
        ]
        #: Each walker's limits, by property; the properties a controller gives.
        limits: dict[str, list[float]] = {name: [] for name in _WALKER_LIMITS}
        given: set[str] = set()
        for e in walkers:
            properties = {
                self._safe_text(attr(p, "name")) or "": attr(p, "value")
                for p in children(child(e.controller, "Properties"), "Property")
            }
            values = e.controller_values or self.values
            for name, default in _WALKER_LIMITS.items():
                limit = default
                if name in properties:
                    try:
                        read = values.number(
                            properties[name],
                            what=f"{e.name}'s controller's {name}",
                        )
                    except (Unsupported, ValueError) as why:
                        self.warn(
                            f"Entities/{e.name}",
                            f"its controller's {name} bounds nothing: {why}",
                        )
                    else:
                        if read < 0:
                            self.warn(
                                f"Entities/{e.name}",
                                f"its controller's {name} {read:g} is negative: it "
                                f"bounds nothing (ssv2's default {default:g})",
                            )
                        elif math.isfinite(read):
                            limit = read
                            given.add(name)
                limits[name].append(limit)

        def hardest(name: str) -> float:
            return max(limits[name])

        fastest = max(walking)
        lateral = (
            "lateral_speed_max_mps",
            fastest,
            "m/s",
            "The fastest the scenario walks a pedestrian",
        )
        if "maxSpeed" in given and hardest("maxSpeed") < fastest:
            lateral = (
                "lateral_speed_max_mps",
                hardest("maxSpeed"),
                "m/s",
                "The largest maxSpeed the scenario's pedestrian controllers give",
            )
        decel = (
            ("decel_max_mps2", 10.0, "m/s^2", "ssv2's default deceleration limit")
            if "maxDeceleration" not in given
            else (
                "decel_max_mps2",
                hardest("maxDeceleration"),
                "m/s^2",
                "The hardest maxDeceleration the scenario's pedestrian controllers "
                "give (ssv2's default 10 where one gives none)",
            )
        )
        bounds = [lateral, decel]
        if "maxAcceleration" in given:
            bounds.append(
                (
                    "accel_max_mps2",
                    hardest("maxAcceleration"),
                    "m/s^2",
                    "The hardest maxAcceleration the scenario's pedestrian "
                    "controllers give (ssv2's default 10 where one gives none)",
                )
            )
        return bounds

    def _declared(self) -> set[str]:
        return {name for name, _, _ in declarations(self.root)}

    def _description(self, header: Optional[Node]) -> str:
        text = attr(header, "description") or ""
        try:
            text = self.values.text(text) if text else ""
        except Unsupported:
            pass
        origin = (
            f"Converted from scenario_simulator_v2 ({self.source.name or 'scenario'})."
        )
        return f"{text}\n\n{origin}".strip() if text else origin

    def _map(self) -> dict[str, Any]:
        files = self.geometry.files
        out: dict[str, Any] = {}
        if files.group:
            out["group"] = files.group
        if files.name:
            out["name"] = files.name
        if files.directory:
            out["directory"] = files.directory
            if not files.name and not files.group:
                world = _pack_map_name(files.directory)
                if world:
                    out["name"] = world
        if files.source:
            out["source"] = files.source
        if not files.group and (out.get("directory") or out.get("source")):
            # Run through a group of its own: no built-in group's name.
            out["group"] = ""
        if files.write_paths and not files.group:
            # A map of no group is the directory it is in, as the framework
            # reads one (its .osm, map_projector_info.yaml and .xodr): the
            # paths alone would be taken for the default group's.
            if not (files.directory or files.source) and files.lanelet2:
                directory = Path(files.lanelet2).parent
                out["directory"] = str(directory)
                out["name"] = files.name or _pack_map_name(directory)
                if not out["name"]:
                    out["name"] = directory.name
                    self.warn(
                        "RoadNetwork",
                        f"map.name was taken from the map's folder name "
                        f"({directory.name!r}): set it to the CARLA world the map "
                        "is loaded as (map.name)",
                    )
                out["group"] = ""
            elif not (files.directory or files.source):
                if files.xodr:
                    out["xodr_path"] = files.xodr
        if not (files.group or files.directory or files.source or files.lanelet2):
            logic = attr(
                child(child(self.root, "RoadNetwork"), "LogicFile"), "filepath"
            )
            self.warn(
                "RoadNetwork",
                f"the scenario's map ({logic!r}) is not given: the document runs on "
                "the framework's default map, which its lanelet ids may not be on",
            )
        out["traffic_signal_controllers"] = self._signal_controllers()
        return out

    def _phase_duration(self, phase: Node, path: str) -> float:
        """A phase's duration, seconds.  ssv2 holds a phase of ``INF`` until
        an action moves the controller on; the document's phases are finite,
        and the framework holds one by its being long enough
        (:class:`~..actions.traffic_signal_controller.TrafficSignalControllerAction`):
        :data:`_HELD_PHASE_S`, longer than any run."""
        duration = self.values.number(attr(phase, "duration"))
        if math.isinf(duration) and duration > 0:
            self.info(
                path,
                f"phase {attr(phase, 'name')!r} is held (INF): {_HELD_PHASE_S:g} s, longer than any run",
            )
            return _HELD_PHASE_S
        return duration

    def _signal_controllers(self) -> list[Any]:
        from ..authoring.models import (  # noqa: PLC0415
            SignalControllerRef,
            SignalPhaseRef,
            SignalStateRef,
        )

        out = []
        signals = child(child(self.root, "RoadNetwork"), "TrafficSignals")
        for c in children(signals, "TrafficSignalController"):
            name = attr(c, "name") or ""
            path = f"RoadNetwork/TrafficSignals/{name}"
            if not children(c, "Phase"):
                self.info(
                    path, "left out: a controller with no phases drives no signal"
                )
                continue
            try:
                phases = [
                    SignalPhaseRef(
                        name=self.values.text(attr(p, "name")),
                        duration_seconds=self._phase_duration(p, path),
                        states=[
                            SignalStateRef(
                                lanelet2_regulatory_element_id=element,
                                state=_signal_colour(
                                    self.values.text(attr(st, "state"))
                                ),
                            )
                            for st in children(p, "TrafficSignalState")
                            for element in self.geometry.signal_elements(
                                int(self.values.number(attr(st, "trafficSignalId")))
                            )
                        ],
                    )
                    for p in children(c, "Phase")
                ]
                out.append(
                    SignalControllerRef(
                        name=name,
                        phases=phases,
                        delay_seconds=self.values.number(attr(c, "delay", "0")),
                        reference=attr(c, "reference"),
                    )
                )
            except (Unsupported, ValueError) as why:
                self.warn(path, f"left out: {why}")
        return out

    # ---------------------------------------------------------- entities

    def _controller(self, scenario_object: Node) -> Optional[tuple[Node, Values]]:
        """A ScenarioObject's controller, inline or from a catalog, with the
        parameters it is read with: the scenario's, or the catalog entry's
        with the reference's assignments."""
        controller = child(scenario_object, "ObjectController")
        if controller is None:
            return None
        kind, body = choice(controller)
        if kind == "CatalogReference":
            return self._catalog_entry(body, "ObjectController")
        return (body, self.values) if kind == "Controller" else None

    def _is_autoware(self, controller: Optional[tuple[Node, Values]]) -> bool:
        """ssv2's ``Controller::isAutoware``: a controller named ``Autoware``,
        or with the property ``isEgo``."""
        if controller is None:
            return False
        node, values = controller

        def text(value: Optional[str]) -> str:
            try:
                return values.text(value)
            except Unsupported:
                return value or ""

        if text(attr(node, "name")) == "Autoware":
            return True
        for p in children(child(node, "Properties"), "Property"):
            if attr(p, "name") == "isEgo" and text(attr(p, "value")).lower() == "true":
                return True
        return False

    def _catalog_entry(
        self, reference: Node, path: str
    ) -> Optional[tuple[Node, Values]]:
        catalog = self.values.text(attr(reference, "catalogName"))
        entry = self.values.text(attr(reference, "entryName"))
        found = self.catalogs.find(catalog, entry)
        if found is None:
            self.warn(path, f"catalog entry {catalog}/{entry} is not found")
            return None
        assigned = {
            attr(a, "parameterRef") or "": attr(a, "value") or ""
            for a in children(
                child(reference, "ParameterAssignments"), "ParameterAssignment"
            )
        }
        declared = declarations(found.node)
        names = {name for name, _, _ in declared}
        # ssv2 also takes an assignment the entry does not declare.
        inner = self.values.scoped(
            [
                (name, type_, assigned.get(name, value))
                for name, type_, value in declared
            ]
            + [
                (name, "string", value)
                for name, value in assigned.items()
                if name and name not in names
            ]
        )
        return found.node, inner

    def _entities(self) -> None:
        from ..authoring.models import Entity, EntitySize  # noqa: PLC0415
        from pydantic import ValidationError  # noqa: PLC0415

        objects = children(child(self.root, "Entities"), "ScenarioObject")
        # Each object's controller, read once: one from a catalog that is not
        # found is warned of once.
        controllers = {id(o): self._controller(o) for o in objects}
        egos = [
            attr(o, "name") or ""
            for o in objects
            if self._is_autoware(controllers[id(o)])
        ]
        names = [attr(o, "name") or "" for o in objects]
        ego = egos[0] if egos else ("ego" if "ego" in names else None)
        if len(egos) > 1:
            self.warn(
                "Entities", f"{len(egos)} entities are Autoware's: {egos[0]} is the ego"
            )
        if ego is None:
            self.error(
                "Entities", "no ego: no entity is driven by Autoware or named ego"
            )
        if ego is not None and not egos:
            self.info(
                f"Entities/{ego}",
                "no entity is driven by Autoware: the one named ego is the ego, driven "
                "as ssv2 drives a vehicle with no controller",
            )
        used: set[str] = set()
        for o in objects:
            name = attr(o, "name") or ""
            path = f"Entities/{name}"
            kind, body = next(
                ((k, o[k]) for k in _ENTITY_OBJECTS if isinstance(o.get(k), dict)),
                ("", {}),
            )
            values = self.values
            if kind == "CatalogReference":
                entry = self._catalog_entry(body, path)
                catalog_kind = ""
                if entry is not None:
                    found = self.catalogs.find(
                        self.values.text(attr(body, "catalogName")),
                        self.values.text(attr(body, "entryName")),
                    )
                    catalog_kind = found.kind if found else ""
                    body, values = entry
                    kind = catalog_kind
                else:
                    kind = self._catalog_kind(body, path)
                    body = {}
            if kind not in ("Vehicle", "Pedestrian", "MiscObject"):
                self.error(
                    path, f"a {kind or 'missing'} entity has no equivalent; left out"
                )
                continue
            document_kind = {
                "Vehicle": "vehicle",
                "Pedestrian": "pedestrian",
                "MiscObject": "prop",
            }[kind]
            if kind == "Vehicle":
                category = (attr(body, "vehicleCategory") or "car").strip()
                document_kind = _VEHICLE_KINDS.get(category, "vehicle")
            is_ego = name == ego
            if is_ego and document_kind not in ("vehicle",):
                self.error(
                    path,
                    f"the ego is a {document_kind}, which the document's ego is not",
                )
                continue
            entity_id = _snake(name, used, "entity")
            fields: dict[str, Any] = {"id": entity_id, "title": name}
            autoware = is_ego and bool(egos)
            if is_ego:
                fields["kind"] = "ego"
                driver = self.options.get("ego_driver")
                fields["driven_by"] = driver or (
                    "autoware" if autoware else "autopilot"
                )
                if fields["driven_by"] == "autoware":
                    self._autoware_driven.add(name)
            else:
                fields["kind"] = document_kind
            box = child(body, "BoundingBox")
            dimensions = child(box, "Dimensions")
            if is_ego and kind == "Vehicle":
                specified = self._specified_vehicle(
                    body, values, path, autoware=fields.get("driven_by") == "autoware"
                )
                if specified is not None:
                    fields["specified_vehicle"] = specified
            if (
                not is_ego
                and document_kind in ("vehicle", "motorcycle", "bicycle")
                and dimensions
            ):
                chosen = self.options.get("vehicle_type")
                if chosen:
                    fields["vehicle_type"] = chosen
                else:
                    try:
                        size = EntitySize(
                            length=values.number(attr(dimensions, "length")),
                            width=values.number(attr(dimensions, "width")),
                        )
                    except Unsupported as why:
                        self.warn(path, f"its size is left to the default model: {why}")
                    else:
                        # The height too, so that a tall van is not taken
                        # for a car of its length and width; optional, so
                        # one that cannot be read leaves the length and
                        # width.
                        try:
                            size = EntitySize(
                                length=size.length,
                                width=size.width,
                                height=values.number(attr(dimensions, "height")),
                            )
                        except Unsupported as why:
                            self.warn(
                                path, f"its height is left out of its size: {why}"
                            )
                        except ValidationError:
                            self.warn(
                                path,
                                "its height is left out of its size: "
                                "it is not a positive size",
                            )
                        fields["size"] = size
                        fields["vehicle_type"] = "auto"
            elif document_kind == "pedestrian" and self.options.get("pedestrian_type"):
                fields["vehicle_type"] = self.options["pedestrian_type"]
            elif document_kind == "prop":
                fields["vehicle_type"] = self.options.get(
                    "prop_type", "static.prop.constructioncone"
                )
                self.info(path, "a misc object is a prop: placed, never moved")
            model = Entity(**fields)
            controller = controllers[id(o)]
            self.entities[name] = _Entity(
                name,
                entity_id,
                str(model.kind),
                body,
                values,
                autoware,
                controller=controller[0] if controller else None,
                controller_values=controller[1] if controller else None,
            )
            self.models[entity_id] = model

    def _specified_vehicle(
        self, vehicle: Node, values: Values, path: str, *, autoware: bool = False
    ) -> Any:
        """The ego's vehicle as the scenario specifies it: its box, its axles
        and how tight it turns (the front axle's ``maxSteering``).

        An ego Autoware drives turns as Autoware's ``vehicle_info`` says, not
        as the scenario's axles do: ssv2 drives Autoware's vehicle model, and
        a scenario's axles are often its defaults. Given one (the
        ``vehicle_info`` option), its wheelbase, track and steering stand in
        for the axles'; the box stays the scenario's, which ssv2 sizes from
        the same ``vehicle_info``."""
        from ..authoring.models import SpecifiedVehicle  # noqa: PLC0415

        try:
            dimensions = child(child(vehicle, "BoundingBox"), "Dimensions")
            fields: dict[str, Any] = {
                "category": values.text(attr(vehicle, "vehicleCategory", "car")),
                "length_m": values.number(attr(dimensions, "length")),
                "width_m": values.number(attr(dimensions, "width")),
                "height_m": values.number(attr(dimensions, "height")),
            }
            axles = child(vehicle, "Axles")
            front, rear = child(axles, "FrontAxle"), child(axles, "RearAxle")
            if front is not None and rear is not None:
                wheelbase = values.number(attr(front, "positionX")) - values.number(
                    attr(rear, "positionX")
                )
                if wheelbase > 0:
                    fields["wheelbase_m"] = wheelbase
                    fields.update(self._axles_turning(front, wheelbase, values, path))
            info = self.options.get("vehicle_info")
            if autoware and info is not None:
                axles = _vehicle_info_axles(info)
                fields.update(axles)
                self.info(
                    path,
                    "the ego turns as the vehicle_info given: "
                    + ", ".join(f"{k} {v}" for k, v in axles.items()),
                )
            return SpecifiedVehicle(**fields)
        except (Unsupported, ValueError) as why:
            self.warn(path, f"the ego's specification is not carried over: {why}")
            return None

    def _axles_turning(
        self, front: Node, wheelbase: float, values: Values, path: str
    ) -> dict[str, float]:
        """The track and turning radius the front axle gives, as
        :class:`~..authoring.models.SpecifiedVehicle` fields.

        ``maxSteering`` is taken as the bicycle model's angle, as a
        ``vehicle_info``'s ``max_steer_angle`` is: the rear axle's centre
        draws a circle of ``wheelbase / tan(maxSteering)``, and the radius
        kept is the outer front wheel's centre's, half the axle's
        ``trackWidth`` further out (:func:`turning_radius_m`), so a preview
        turns as tight as the axles say and no tighter (#4671). Without a
        usable track the outer wheel's circle is unknown, so no radius is
        given, as a ``vehicle_info`` without a ``wheel_tread`` gives none."""
        try:
            track = values.number(attr(front, "trackWidth"))
        except Unsupported:
            track = math.nan
        if not (math.isfinite(track) and track > 0):
            self.warn(
                path,
                "the front axle has no usable trackWidth: the ego's track and "
                "how tight it turns are not carried over",
            )
            return {}
        fields = {"wheel_tread_m": track}
        steering = values.number(attr(front, "maxSteering"))
        if 0 < steering < math.pi / 2:
            fields["minimum_turning_radius_m"] = round(
                turning_radius_m(wheelbase, track, steering), 3
            )
        return fields

    def _catalog_kind(self, reference: Node, path: str) -> str:
        """The kind of the entity a catalog reference whose entry is not
        found places: that of its catalog's other entries, where the catalog
        was read (from any of the scenario's catalog locations or the
        catalog files given), else a guess by the names, warned of."""
        catalog = self.values.text(attr(reference, "catalogName"))
        read = self.catalogs.kinds(catalog)
        kinds = read & set(_ENTITY_KINDS)
        if len(kinds) == 1:
            (kind,) = kinds
            self.info(
                path, f"taken for a {kind}: the kind of catalog {catalog}'s entries"
            )
            return kind
        words = f"{catalog} {self.values.text(attr(reference, 'entryName'))}".lower()
        guess = (
            "Pedestrian"
            if "pedestrian" in words or "walker" in words
            else "MiscObject"
            if "misc" in words or "obstacle" in words
            else "Vehicle"
        )
        why = (
            f"catalog {catalog} holds {' and '.join(sorted(kinds))} entries"
            if kinds
            else f"catalog {catalog} holds no entity entries"
            if read
            else f"catalog {catalog} is not read"
        )
        self.warn(path, f"{why}: taken for a {guess} by its catalog entry's name")
        return guess

    def _ego_id(self) -> Optional[str]:
        for e in self.entities.values():
            if e.kind == "ego":
                return e.id
        return None

    def _entity_id(self, text: Optional[str], *, props: bool = False) -> str:
        name = self.values.text(text)
        entity = self.entities.get(name)
        if entity is None or (entity.kind == "prop" and not props):
            raise Unsupported(f"{name} is not an entity the document drives")
        return entity.id

    # ---------------------------------------------------------- positions

    def place(
        self,
        position: Optional[Node],
        path: str,
        *,
        expr: bool = False,
        note: bool = True,
    ) -> _Place:
        kind, body = choice(position)
        v = self.values
        if kind == "LanePosition":
            heading = 0.0
            orientation = child(body, "Orientation")
            if orientation is not None and attr(orientation, "h") is not None:
                if (attr(orientation, "type") or "relative") == "absolute":
                    x, y, _ = self._lane_pose(body)
                    return self.geometry.locate(x, y, v.number(attr(orientation, "h")))
                heading = v.number(attr(orientation, "h"))
            try:
                lanelet = int(v.number(attr(body, "laneId"), what="a lanelet id"))
            except Unsupported:
                raise Unsupported(
                    f"lane id {attr(body, 'laneId')!r} is not a Lanelet2 id"
                ) from None
            s = (
                v.quantity(attr(body, "s"))
                if expr
                else v.number(attr(body, "s"), what="an s")
            )
            return _Place(lanelet, s, v.number(attr(body, "offset", "0")), heading)
        if kind == "WorldPosition":
            yaw = attr(body, "h")
            return self._located(
                v.number(attr(body, "x")),
                v.number(attr(body, "y")),
                v.number(yaw) if yaw is not None else None,
                path,
            )
        if kind in (
            "RelativeWorldPosition",
            "RelativeObjectPosition",
            "RelativeLanePosition",
        ):
            return self._relative(kind, body, path, note=note)
        raise Unsupported(f"a {kind or 'missing'} position")

    def _lane_pose(self, lane: Node) -> tuple[float, float, float]:
        v = self.values
        return self.geometry.pose(
            _Place(
                int(v.number(attr(lane, "laneId"))),
                v.number(attr(lane, "s")),
                v.number(attr(lane, "offset", "0")),
            )
        )

    def _located(self, x: float, y: float, yaw: Optional[float], path: str) -> _Place:
        placed = self.geometry.locate(x, y, yaw)
        self.info(path, f"a world position placed on lanelet {placed.lanelet_id}")
        return placed

    def _spawn_place(self, name: str) -> _Place:
        entity = self.entities.get(name)
        model = self.models.get(entity.id) if entity else None
        if model is None or not model.spawn.lanelet_id:
            raise Unsupported(
                f"a position relative to {name}, whose place is not known"
            )
        s = model.spawn.s.value
        return _Place(
            model.spawn.lanelet_id,
            float(self.values.read(s).value) if isinstance(s, str) else s,
            model.spawn.t,
            model.spawn.heading,
        )

    def _box_centred(self, place: _Place, name: str, path: str) -> _Place:
        """*place*, where ssv2 puts entity *name*'s reference point, moved to
        where the entity's box centre then is.

        ssv2 places an entity by its reference point (a vehicle's rear axle),
        and its ``BoundingBox`` ``Center`` is the box's offset from that point
        in the entity's frame. The framework places an entity by its box
        centre, so a vehicle spawned at ssv2's place sat that far behind."""
        entity = self.entities.get(name)
        if entity is None:
            return place
        centre = child(child(entity.node, "BoundingBox"), "Center")
        if centre is None:
            return place
        try:
            x = entity.values.number(attr(centre, "x", "0"))
            y = entity.values.number(attr(centre, "y", "0"))
        except Unsupported as why:
            self.warn(path, f"placed by its reference point: {why}")
            return place
        if not (x or y):
            return place
        cos, sin = math.cos(place.heading), math.sin(place.heading)
        along = round(x * cos - y * sin, 4)
        across = round(x * sin + y * cos, 4)
        s = place.s
        if isinstance(s, str):
            s = "${(" + s[2:-1] + ") + " + f"{along:g}" + "}" if along else s
        else:
            s = s + along
        return _Place(place.lanelet_id, s, place.t + across, place.heading)

    def _relative(
        self, kind: str, body: Node, path: str, *, note: bool = True
    ) -> _Place:
        """A position relative to an entity, from where that entity spawns
        (ssv2 resolves it when the action runs: in the init phase, that is
        where the entity spawned)."""
        v = self.values
        reference = v.text(attr(body, "entityRef"))
        base = self._spawn_place(reference)
        if kind == "RelativeLanePosition":
            return self._along_lanes(base, body)
        x, y, yaw = self.geometry.pose(base)
        dx, dy = v.number(attr(body, "dx", "0")), v.number(attr(body, "dy", "0"))
        if kind == "RelativeObjectPosition":
            dx, dy = (
                dx * math.cos(yaw) - dy * math.sin(yaw),
                dx * math.sin(yaw) + dy * math.cos(yaw),
            )
        heading = yaw
        orientation = child(body, "Orientation")
        if orientation is not None and attr(orientation, "h") is not None:
            h = v.number(attr(orientation, "h"))
            heading = (
                yaw + h
                if (attr(orientation, "type") or "relative") == "relative"
                else h
            )
        if note:
            self.info(
                path, f"placed {dx:+.1f}, {dy:+.1f} m from where {reference} spawns"
            )
        return self._located(x + dx, y + dy, heading, path)

    def _relative_to(
        self, position: Optional[Node], name: str, path: str
    ) -> Optional[dict[str, Any]]:
        """A relative position as the ``relative_to`` of a spawn or teleport
        during the run (#4525), placed against where its reference is as it
        fires, as ssv2 resolves it; ``None`` for one it does not say (a world
        or absolute one, a RelativeWorldPosition, an absolute orientation,
        ``dsLane``, or against *name* itself or an entity not in the
        document). By the entities' reference points, as ssv2 places them:
        entity *name*'s box centre on the place, the reference's measured
        from its origin, taken as its box centre (:meth:`_box_centred`)."""
        kind, body = choice(position)
        if kind not in ("RelativeObjectPosition", "RelativeLanePosition"):
            return None
        v = self.values
        reference = self.entities.get(v.text(attr(body, "entityRef")))
        if reference is None or reference.name == name:
            return None
        dyaw = 0.0
        orientation = child(body, "Orientation")
        if orientation is not None and attr(orientation, "h") is not None:
            if (attr(orientation, "type") or "relative") != "relative":
                return None
            dyaw = v.number(attr(orientation, "h"))
        lane = kind == "RelativeLanePosition"
        if lane and attr(body, "ds") is None and attr(body, "dsLane") is not None:
            return None
        along, across = ("ds", "offset") if lane else ("dx", "dy")
        own = self._box_centred(
            _Place(
                0,
                v.number(attr(body, along, "0")),
                v.number(attr(body, across, "0")),
                dyaw,
            ),
            name,
            path,
        )
        origin = self._box_centred(_Place(0), reference.name, path)
        record: dict[str, Any] = {
            "entity": reference.id,
            along: round(float(own.s) - float(origin.s), 3),
            # A lane offset is from the target lane's centre, not the
            # reference's.
            across: round(own.t - (0.0 if lane else origin.t), 3),
        }
        if lane:
            record["d_lane"] = int(v.number(attr(body, "dLane", "0")))
        if dyaw:
            record["dyaw"] = dyaw
        self.info(path, f"placed against where {reference.name} is as it fires")
        return record

    def _along_lanes(self, base: _Place, body: Node) -> _Place:
        """``ds`` on along the lane, then ``dLane`` lanes across (+ left), as
        the framework resolves a relative lane position
        (:func:`~..trajectory.relative_lane.advance_along_lane`,
        :func:`~..trajectory.relative_lane.shift_lanes`) -- past a lanelet's
        end straight on at a fork (:func:`_straight_on`), as the importer's
        own way straight on goes (ssv2 does not implement the element)."""
        from ..trajectory.relative_lane import (  # noqa: PLC0415
            advance_along_lane,
            shift_lanes,
        )

        v = self.values
        if attr(body, "dsLane") is not None and attr(body, "ds") is None:
            raise Unsupported("a relative lane position by dsLane")
        graph = self.geometry.graph("a relative lane position")
        lanelet_map = self.geometry.lanelet_map("a relative lane position")
        self.geometry.lanelet(base.lanelet_id, "a relative lane position")
        d_lane = int(v.number(attr(body, "dLane", "0")))
        ds = v.number(attr(body, "ds", "0"))
        try:
            lanelet_id, s = advance_along_lane(
                lanelet_map,
                graph,
                base.lanelet_id,
                float(base.s),
                ds,
                at_branch=_straight_on,
            )
            if d_lane:
                lanelet_id, s = shift_lanes(lanelet_map, graph, lanelet_id, s, d_lane)
        except ValueError as why:
            raise Unsupported(f"a relative lane position: {why}") from None
        heading = 0.0
        orientation = child(body, "Orientation")
        if orientation is not None and attr(orientation, "h") is not None:
            heading = v.number(attr(orientation, "h"))
        return _Place(
            int(lanelet_id), round(s, 3), v.number(attr(body, "offset", "0")), heading
        )

    def _lane_change_to(
        self,
        actor: Optional[str],
        target: int,
        base: Optional[tuple[int, float]],
        path: str,
    ) -> tuple[str, float]:
        """How a lane change to lanelet *target* reads relative to the lane:
        ``(side, ahead_m)`` -- the side of the lanelet whose start is that far
        on, straight on at each fork, from where the actor is when it fires --
        or ``("keep", 0.0)`` on *target* already.

        Where it is when it fires is *base*, read off a trigger of reaching a
        place on its lane (:func:`_place_reached`); otherwise where it spawns.
        Relative, it keeps its meaning wherever a sweep puts the scenario."""
        entity = self.entities.get(actor or "")
        model = self.models.get(entity.id) if entity else None
        # Where it fires is known only from the place its trigger has it reach;
        # from where it spawns, it may have changed lanes since.
        placed = base is not None
        if base is None and model is not None and model.spawn.lanelet_id:
            s = model.spawn.s.value
            base = (
                int(model.spawn.lanelet_id),
                float(s) if isinstance(s, (int, float)) else 0.0,
            )
        if base is None:
            raise Unsupported(
                f"a lane change to lanelet {target} by {actor}, whose lane is unknown"
            )
        others = [t for t in self._lane_change_targets(actor or "") if t != target]
        if base[0] == target and (placed or not others):
            self.info(path, f"{actor} is on lanelet {target} as it fires: it keeps it")
            return "keep", 0.0
        graph = self.geometry.graph(f"a lane change to lanelet {target}")
        lanelet = self.geometry.lanelet(base[0], "a lane change")
        ahead, count, seen = -base[1], 0, {int(lanelet.id)}
        while True:
            side = _side_of(graph, lanelet, target)
            if side is not None:
                if count:
                    self.info(
                        path,
                        f"lanelet {target} is to the {side} of lanelet {lanelet.id}, "
                        f"which begins {max(0.0, ahead):.1f} m on: it crosses from "
                        "there",
                    )
                return side, max(0.0, ahead)
            ahead += self.geometry.length(lanelet)
            following = _straight_on(graph.following(lanelet, False))
            if following is None or ahead > _LANE_CHANGE_REACH_M:
                break
            lanelet = following
            if int(lanelet.id) in seen:
                break
            seen.add(int(lanelet.id))
            count += 1
        # The lanes its other lane changes send it to: one may take it back
        # from there, the lane it is on by then.
        for other in others:
            try:
                beside = self.geometry.lanelet(other, "a lane change")
            except Unsupported:
                continue
            side = _side_of(graph, beside, target)
            if side is not None:
                self.info(
                    path,
                    f"lanelet {target} is to the {side} of lanelet {other}, "
                    f"which another lane change of {actor} takes it to",
                )
                return side, 0.0
        raise Unsupported(
            f"lanelet {target} is beside no lane {actor} drives on straight from "
            f"lanelet {base[0]}"
        )

    def _lane_change_targets(self, actor: str) -> list[int]:
        """The lanelets *actor*'s lane changes with an absolute target send it
        to, in the scenario's order."""
        targets: list[int] = []
        for group in self._groups_of(actor):
            for change in _walk(group, "LaneChangeAction"):
                kind, target = choice(child(change, "LaneChangeTarget"))
                if kind != "AbsoluteTargetLane":
                    continue
                try:
                    targets.append(int(self.values.number(attr(target, "value"))))
                except (Unsupported, TypeError, ValueError):
                    continue
        return targets

    # ---------------------------------------------------------- the storyboard

    def _storyboard(self) -> None:
        """Init and stories into actions and assertions.

        In passes: a storyboard element state condition may name an action
        the storyboard only comes to later, so a pass learns every action's
        id (ids are made from names, the same each pass), the checks and the
        flags, which the next pass reads, and is then thrown away with what
        it said -- until a pass learns what the one before did.

        What is learned is the ids, the scopes, the speeds SpeedActions end
        at, and which flags and checks there are and what each flag's
        setting events and each check wait on (:meth:`_content`): a flag is
        read as the pass before made its setting events' triggers.  A chain
        of events each waiting on the next is learned a link a pass, for as
        long as each pass learns more (:meth:`_pass_limit`).

        A flag or a check that waits on itself, or on one that does, is a
        level deeper each pass: it is held as the pass that first learned
        the ids again read it (:meth:`_hold`), and does not keep the others
        from settling.  Where they do not settle all the same -- what some
        conditions allow can come and go -- the translation is the one that
        pass made, or, where the ids never settle, the one from what the
        eighth pass learned.

        The translation the passes end on, with the storyboard's stop
        trigger, is then held to the document's budget (:meth:`_over_budget`):
        the triggers that bring it past :data:`_LARGEST_DOCUMENT` are left out
        from then on, and the passes go on from what they learned, until one
        leaves out nothing more.  What the passes learn does not hang on the
        budget -- the triggers they count are those the passes write, in
        full -- so a document within it is translated as if there were none;
        and what one leaves out stays out, so the passes end: there are only
        so many triggers to leave out.

        Each round of the budget starts the passes afresh, from what they
        knew before the first, with what is left out left out from the
        first pass on: what waits on it, link by link, then never has it to
        unlearn.  Gone on from what the round before learned, the passes
        unlearned a long chain a link a pass, knowing less each, and fell
        back on what the eighth learned, where a link was written that
        waited on one that was not (#4702).  Whatever the passes end on,
        what the document writes names only what it writes
        (:meth:`_without_dangling`)."""
        said = self.diagnostics
        models = {k: m.model_copy(deep=True) for k, m in self.models.items()}
        start = self._learned_now()
        self._settle(said, models)
        self._stop_trigger()
        while self._over_budget():
            self._learn(start)
            self.models.update({k: m.model_copy(deep=True) for k, m in models.items()})
            self._settle(said, models)
            self._stop_trigger()
        self._without_dangling()

    def _settle(self, said: list[Diagnostic], models: dict[str, "Entity"]) -> None:
        """The passes of :meth:`_storyboard`, from what the ones before
        learned, to the translation they end on; *said* is what the
        translation said before the storyboard, *models* the entities as
        they were before it."""
        limit = self._pass_limit()
        settled = False
        #: What the pass that first learned the ids again was made from, and
        #: what the eighth pass learned.
        since: Optional[_Learned] = None
        eighth: Optional[_Learned] = None
        #: The passes since the ids settled.
        steady = 0
        passes = 0
        stalled = False
        while True:
            passes += 1
            used = self._learned_now()
            self.diagnostics = []
            self._translate_once()
            known = self._known()
            keys = (
                (dict(self.action_ids), dict(self.event_ids)),
                {
                    k: {n: list(i) for n, i in v.items()}
                    for k, v in self.element_ids.items()
                },
                set(self.parameter_sets),
                {k: set(v) for k, v in self.element_done.items()},
            )
            content = self._content()
            learned = (
                self._learned,
                self._learned_elements,
                set(self._learned_sets),
                {k: set(v) for k, v in self._learned_done.items()},
            )
            same_keys = keys == learned
            # An element with no action is read as one the document has no
            # action for (:meth:`_value_condition`): an action left out once
            # what it waits on is learned -- too large, say -- is met with
            # none where it was not met before, which the next pass reads
            # the same way.  Its ids have not moved, and the passes go on to
            # say why it is left out, rather than fall back on what the
            # eighth pass learned.
            moved = not same_keys and _with_ids(keys) != _with_ids(learned)
            settled = same_keys and content == self._learned_content
            if not same_keys:
                since, steady = None, 0
            elif since is None:
                since = used
            steady += same_keys
            grew = known > self._learned_known
            self._learned_done = self.element_done
            self._learned, self._learned_elements = keys[0], keys[1]
            self._learned_sets = dict(self.parameter_sets)
            self._learned_speed_ends = self._speed_ends
            self._learned_content, self._learned_known = content, known
            if since is not None:
                self._hold(since)
            if passes == 8:
                eighth = self._learned_now()
            if settled:
                # Translated from what it learned in the pass before, which
                # this one learned again: what a further pass would give.
                break
            self.models.update({k: m.model_copy(deep=True) for k, m in models.items()})
            stalled = moved and passes >= 8 and not grew
            # A flag or check learns what it waits on a link a pass.
            if passes >= limit or stalled or steady > len(content) + 1:
                break
        if settled:
            self.diagnostics = said + self.diagnostics
        else:
            if since is not None:
                self._learn(since)
            elif stalled and eighth is not None:
                self._learn(eighth)
            self.models.update({k: m.model_copy(deep=True) for k, m in models.items()})
            self.diagnostics = list(said)
            self._translate_once()

    def _hold(self, since: _Learned) -> None:
        """Keep each flag and check that waits on itself (:meth:`_content`)
        as the pass that first learned the ids again read it, so that the
        passes that learn the others do not make it a level deeper each."""
        if not self._endless:
            return
        sets, done = since.sets, since.done
        self._learned_done = {k: dict(v) for k, v in self._learned_done.items()}
        for key in self._endless:
            if key[0] == "flag" and key[1] in sets:
                self._learned_sets[key[1]] = sets[key[1]]
            elif key[0] == "check":
                kept = done.get(key[1], {}).get(key[2])
                if kept is not None:
                    self._learned_done.setdefault(key[1], {})[key[2]] = kept

    def _pass_limit(self) -> int:
        """How many passes the storyboard may take: eight, or a pass for
        each act and event and two (a chain learns a link a pass)."""
        storyboard = child(self.root, "Storyboard")
        elements = len(_walk(storyboard, "Event")) + len(_walk(storyboard, "Act"))
        return max(8, elements + 2)

    def _learned_now(self) -> _Learned:
        return _Learned(
            ids=self._learned,
            elements=self._learned_elements,
            sets=self._learned_sets,
            done=self._learned_done,
            speed_ends=self._learned_speed_ends,
            content=self._learned_content,
            known=self._learned_known,
        )

    def _learn(self, learned: _Learned) -> None:
        self._learned = learned.ids
        self._learned_elements = learned.elements
        self._learned_sets = learned.sets
        self._learned_done = learned.done
        self._learned_speed_ends = learned.speed_ends
        self._learned_content = learned.content
        self._learned_known = learned.known

    def _content(self) -> dict[tuple[str, ...], str]:
        """What this pass learned beyond the ids: what each flag's setting
        events wait on and when each check is done, as conditions without
        their ids (:func:`_shape`) -- but for a flag or a check that waits on
        itself, through others or not, or on one that does: that one holds
        a level more of itself each pass, and settles only by the ids."""
        waits: dict[tuple[str, ...], set[tuple[str, ...]]] = {
            ("flag", ref): reads for ref, reads in self._flag_reads.items()
        }
        for kind, table in self.element_done.items():
            for name, done in table.items():
                waits[("check", kind, name)] = self._done_reads.get((kind, name), set())
        endless: dict[tuple[str, ...], bool] = {}

        def loops(key: tuple[str, ...], path: set[tuple[str, ...]]) -> bool:
            if key in path:
                return True
            if key not in endless:
                path.add(key)
                endless[key] = any(loops(k, path) for k in waits.get(key, ()))
                path.discard(key)
            return endless[key]

        shapes: dict[int, int] = {}

        def shape(node: Optional["ConditionNode"]) -> Optional[int]:
            return None if node is None else _shape(node, shapes, self._shapes)

        self._endless = {key for key in waits if loops(key, set())}
        found: dict[tuple[str, ...], str] = {}
        for ref, sets in self.parameter_sets.items():
            if ("flag", ref) not in self._endless:
                found[("flag", ref)] = json.dumps([[v, shape(t)] for v, t in sets])
        for kind, table in self.element_done.items():
            for name, done in table.items():
                if ("check", kind, name) not in self._endless:
                    found[("check", kind, name)] = json.dumps([shape(d) for d in done])
        return found

    def _known(self) -> frozenset[tuple[str, str]]:
        """What this pass found can be waited on: the actions, events and
        scopes with an action, the checks and the flags, by name."""
        found = {("action", n) for n, ids in self.action_ids.items() if ids}
        found |= {("event", n) for n, ids in self.event_ids.items() if ids}
        for kind, table in self.element_ids.items():
            found |= {(kind, n) for n, ids in table.items() if ids}
        for kind, done_table in self.element_done.items():
            found |= {(f"{kind} check", n) for n, done in done_table.items() if done}
        found |= {("flag", n) for n in self.parameter_sets}
        return frozenset(found)

    def _translate_once(self) -> None:
        """One pass over the storyboard, from what earlier ones learned."""
        self._reset()
        self._init()
        self._stories()
        self._added_speeds()
        self._kept_lane_offsets()
        self._follow_gaps()
        self._following()

    def _reset(self) -> None:
        self.actions, self.pass_conditions, self.fail_conditions = [], [], []
        self._budgeted, self._budget_places = [], {}
        self._written_at, self._verdicts_at = {}, {}
        self.selectors = []
        self._used_action_ids = set()
        self.action_ids, self.event_ids = {}, {}
        self.element_ids = {}
        self.element_done, self._done_of = {}, {}
        self._open_scopes = []
        self.parameter_sets = {}
        self._speed_ends = {}
        self._reads, self._act_reads, self._event_reads = set(), set(), set()
        self._flag_reads, self._done_reads = {}, {}
        #: Entity id -> the lane offset (m, positive left) a road user spawns
        #: at by a LanePosition, which ssv2 keeps along its route.
        self._spawn_offsets: dict[str, float] = {}

    def _unlit_signals(self) -> None:
        """ssv2's traffic signals show nothing until the scenario sets them,
        and nothing stops for a signal that shows nothing.  CARLA's cycle on
        their own, so they are all set green, and held, before anything else
        (a signal the scenario sets is set after)."""
        from ..authoring.models import ActionNode  # noqa: PLC0415

        if self.options.get("keep_signals"):
            return
        self.actions.append(
            ActionNode(
                id=self._action_id("ssv2_unlit_signals"),
                type="traffic_signal",
                title="ssv2's signals: unlit until set",
                params={"state": "Green", "target": "all", "freeze": True},
                phase="init",
            )
        )

    def _own_lane(self) -> None:
        """ssv2's vehicles keep to their lane: one changes lanes when the
        scenario says, never of its own accord to pass a slower one, as the
        TrafficManager's do.  Their driver is told so before anything else."""
        from ..authoring.models import ActionNode  # noqa: PLC0415

        if not any(
            e.kind in ("vehicle", "motorcycle", "bicycle")
            for e in self.entities.values()
        ):
            return
        self.actions.append(
            ActionNode(
                id=self._action_id("ssv2_own_lane"),
                type="traffic_parameters",
                title="ssv2's vehicles: no lane change of their own",
                params={"lane_changes": False},
                phase="init",
            )
        )

    def _init(self) -> None:
        self._unlit_signals()
        self._own_lane()
        init = child(child(self.root, "Storyboard"), "Init")
        actions = child(init, "Actions")
        for i, g in enumerate(children(actions, "GlobalAction")):
            path = f"Storyboard/Init/GlobalAction[{i}]"
            set_action = _parameter_set(g)
            if set_action is not None:
                # Set before anything reads it: the value it starts with.
                ref, value = set_action
                if ref in self.values.parameters and value is not None:
                    self.values.parameters[ref].value = value
                continue
            self._add({"GlobalAction": g}, None, None, path, f"init_{i}", phase="init")
        for i, u in enumerate(children(actions, "UserDefinedAction")):
            self._add(
                {"UserDefinedAction": u},
                None,
                None,
                f"Storyboard/Init/UserDefinedAction[{i}]",
                f"init_user_{i}",
                phase="init",
            )
        self._speeded = set()
        for private in children(actions, "Private"):
            name = self.values.text(attr(private, "entityRef"))
            for i, action in enumerate(children(private, "PrivateAction")):
                path = f"Storyboard/Init/Private[{name}]/PrivateAction[{i}]"
                try:
                    self._init_private(name, action, path)
                except Unsupported as why:
                    self.warn(path, f"left out: {why}")
        self._default_speeds()
        for name in list(self.entities):
            self._straight_route(name, None)

    def _init_private(self, name: str, action: Node, path: str) -> None:
        from ..authoring.models import GoalSpec, SpawnSpec, SValue  # noqa: PLC0415

        entity = self.entities.get(name)
        if entity is None:
            raise Unsupported(f"{name} is not an entity of the document")
        model = self.models[entity.id]
        kind, body = choice(action)
        inner_kind, inner = choice(body)
        if kind == "TeleportAction":
            place = self._box_centred(
                self.place(child(body, "Position"), path, expr=True), name, path
            )
            model.spawn = SpawnSpec(
                lanelet_id=place.lanelet_id,
                s=SValue(value=place.s),
                t=place.t,
                heading=place.heading,
            )
            self._note_spawn_offset(entity, child(body, "Position"), place)
            return
        if entity.kind == "prop":
            raise Unsupported(f"a {kind} of a prop")
        if kind == "LongitudinalAction" and inner_kind == "SpeedAction":
            target_kind, target = choice(child(inner, "SpeedActionTarget"))
            if target_kind != "AbsoluteTargetSpeed":
                raise Unsupported("an initial speed relative to another entity")
            dynamics = child(inner, "SpeedActionDynamics")
            shape = self._safe_text(attr(dynamics, "dynamicsShape")) or "step"
            driven = entity.kind == "ego" and entity.autoware
            if entity.kind == "pedestrian" or (shape != "step" and not driven):
                # A change over time starts from rest: ssv2 runs it from the
                # entity's speed as the run begins, as it does any speed
                # action's dynamics; spawned at the target, the vehicle would
                # be at it at once and the change would have nothing to do.
                model.initial_speed_kmh = 0.0
            else:
                model.initial_speed_kmh = self.values.quantity(
                    attr(target, "value"), scale=3.6
                )
            self._speeded.add(name)
            if not driven:
                # ssv2 holds the speed after the init phase too; spawned at it,
                # a vehicle would be driven at its driver's own speed after.
                self._add(action, name, None, path, "initial speed", phase="init")
            return
        if (
            kind == "RoutingAction"
            and inner_kind == "AcquirePositionAction"
            and entity.kind == "ego"
            and model.driven_by == "autoware"
        ):
            place = self.place(child(inner, "Position"), path)
            model.goal = GoalSpec(lanelet_id=place.lanelet_id, s=float(place.s))
            return
        self._add(action, name, None, path, "init", phase="init")

    def _note_spawn_offset(
        self, entity: Any, position: Optional[Node], place: _Place
    ) -> None:
        """Remember the lane offset road user *entity* spawns at, *place*'s
        ``t``, when a LanePosition or RelativeLanePosition with an offset
        puts it there: ssv2 keeps a
        road user's lane offset as it drives its route
        (:meth:`_kept_lane_offsets`).  None for a pedestrian, nor for a world
        position, whose offset from the lane is where it happens to stand;
        the ego's is dropped there if Autoware drives it."""
        if entity.kind not in _ROAD_USER_KINDS:
            return
        if not _lane_offset_given(position, self.values):
            self._spawn_offsets.pop(entity.id, None)
            return
        self._spawn_offsets[entity.id] = round(float(place.t), 3)

    def _kept_lane_offsets(self) -> None:
        """Every road user spawned off its lane's centre (a LanePosition's or
        RelativeLanePosition's ``offset``) keeps that offset as it drives on,
        as ssv2 keeps it: a bicycle spawned near the road's edge rides there.
        Along the routes its driver drives (``lane_offset_m`` of a ``driver``
        mode routing), or, with none, from the start (an init ``lane_offset``).
        The offset is the spawn's; a route goal's own offset is not honoured
        separately.  ssv2 ends a lane change at its ``targetLaneOffset`` (0
        unless given) and a teleport at the place's offset: not at the
        spawn's, nor at one an earlier action gave, which the traffic backend
        keeps until given another.  An ego Autoware drives keeps its own
        place in the lane, and one no Autoware drives keeps a lane offset
        only along a route."""
        from ..authoring.models import ActionNode  # noqa: PLC0415

        kept: set[str] = set()
        spawns = {a.actor: a.id for a in self.actions if a.type == "spawn"}
        offsets = {
            actor: offset
            for actor, offset in self._spawn_offsets.items()
            if (model := self.models.get(actor)) is not None
            and not (model.kind == "ego" and model.driven_by == "autoware")
        }
        for node in self.actions:
            actor = node.actor or ""
            offset = offsets.get(actor)
            if offset is None or node.type != "routing":
                continue
            if node.params.get("mode", "driver") != "driver":
                continue
            node.params["lane_offset_m"] = offset
            kept.add(actor)
            self.info(
                f"Storyboard/{node.id}",
                f"keeps the {offset:+.2f} m lane offset it spawns at along its "
                "route, as ssv2 does",
            )
        for actor, offset in offsets.items():
            if actor in kept:
                continue
            path = f"Storyboard/Init/{actor}"
            if self.models[actor].kind == "ego":
                self.warn(
                    path,
                    f"spawns {offset:+.2f} m off its lane's centre, which ssv2 "
                    "keeps as it drives on, but it is given no route to keep it "
                    "along: its driver drives it on the lane's centre",
                )
                continue
            # One added during the run keeps it from when it is spawned.
            spawned_by = spawns.get(actor)
            self.actions.append(
                ActionNode(
                    id=self._action_id(f"{actor}_lane_offset"),
                    type="lane_offset",
                    title=f"ssv2's lane offset ({actor})",
                    actor=actor,
                    params={"offset_m": offset},
                    trigger=(
                        None
                        if spawned_by is None
                        else _node(
                            "action_state", action=spawned_by, state="completeState"
                        )
                    ),
                    phase="init" if spawned_by is None else "pre_tick",
                )
            )
            kept.add(actor)
            self.info(
                path,
                f"keeps the {offset:+.2f} m lane offset it spawns at as it drives "
                "on, as ssv2 does",
            )
        # So does one an action gives an offset (a lane change's
        # targetLaneOffset, a teleport off the centre, ...): the traffic
        # backend keeps it until it is given another.  Whether that action
        # comes before or after in the storyboard, which need not be the order
        # they run in, the offset ssv2 ends the others at is given: it is the
        # one ssv2 ends them at either way.
        kept.update(
            node.actor
            for node in self.actions
            if node.actor and _sets_lane_offset(node.type, node.params)
        )
        for node in self.actions:
            if (node.actor or "") not in kept:
                continue
            if node.type == "lane_change" and node.params.get("direction") != "keep":
                node.params.setdefault("target_lane_offset_m", 0.0)
            elif node.type == "teleport":
                node.params.setdefault("lane_offset_m", 0.0)

    def _default_speeds(self) -> None:
        """What ssv2 does with a road user no init SpeedAction gives a speed:
        its behaviour takes it along its lane at the lane's speed limit.

        The limit is the Lanelet2 map's, as ssv2 reads it.  A vehicle's driver
        is told that speed (``set_speed``) -- the ego only when no Autoware
        drives it, which keeps to its own -- and a pedestrian, which no driver
        moves, is walked along the lanes ahead of where it spawns, at the
        limit, as far off their centre as it stands."""
        from ..authoring.models import ActionNode  # noqa: PLC0415

        for name, entity in self.entities.items():
            model = self.models[entity.id]
            if name in self._speeded or entity.kind == "prop":
                continue
            if entity.kind == "ego" and model.driven_by == "autoware":
                continue
            path = f"Storyboard/Init/{name}"
            if not model.spawn.lanelet_id:
                continue
            try:
                limit = self.geometry.speed_limit_kmh(model.spawn.lanelet_id)
            except Unsupported as why:
                self.warn(
                    path,
                    "not given a speed, so ssv2 takes it along its lane at the speed "
                    f"limit; left to its driver's speed: {why}",
                )
                continue
            if entity.kind == "pedestrian":
                if self._moved_later(
                    name,
                    (
                        "AcquirePositionAction",
                        "AssignRouteAction",
                        "FollowTrajectoryAction",
                    ),
                ):
                    self.warn(
                        path,
                        "not given a speed until a route moves it: ssv2 walks it along "
                        "its lane at the speed limit before then",
                    )
                    continue
                self.actions.append(self._walk_the_lane(name, limit))
                self.info(
                    path,
                    "not given a speed: walked along its lane at the limit, as ssv2 does",
                )
                continue
            self.actions.append(
                ActionNode(
                    id=self._action_id(f"{name}_default_speed"),
                    type="set_speed",
                    title=f"ssv2's default speed ({name})",
                    actor=entity.id,
                    params={"target_speed_kmh": limit},
                    phase="init",
                )
            )
            self.info(
                path,
                f"not given a speed: driven at the speed limit, {limit:g} km/h, as ssv2 does",
            )

    def _follow_gaps(self) -> None:
        """Every vehicle keeps ssv2's margin to the vehicle ahead
        (``vehicle_parameters``' ``min_gap_m``, :data:`SSV2_FOLLOW_GAP_M`):
        the traffic backend's own is shorter, and a vehicle following another
        closes up and stops and starts where ssv2's holds its distance.  A
        vehicle added during the run is given it once it is in."""
        from ..authoring.models import ActionNode  # noqa: PLC0415

        spawned = {a.actor: a for a in self.actions if a.type == "spawn"}
        given = False
        for name, entity in self.entities.items():
            model = self.models.get(entity.id)
            if entity.kind != "vehicle" or model is None:
                continue
            spawn = spawned.get(entity.id) if model.spawn.hidden else None
            if model.spawn.hidden and spawn is None:
                continue
            self.actions.append(
                ActionNode(
                    id=self._action_id(f"{name}_follow_gap"),
                    type="vehicle_parameters",
                    title=f"ssv2's following distance ({name})",
                    actor=entity.id,
                    params={"min_gap_m_mean": SSV2_FOLLOW_GAP_M},
                    trigger=None
                    if spawn is None
                    else _node("action_state", action=spawn.id, state="completeState"),
                    phase="init" if spawn is None else "pre_tick",
                )
            )
            given = True
        if given:
            self.info(
                "Storyboard",
                f"vehicles keep {SSV2_FOLLOW_GAP_M:g} m to the vehicle ahead, "
                "ssv2's margin behind a vehicle it follows",
            )

    def _following(self) -> None:
        """Every vehicle follows the vehicle ahead of it as ssv2's do
        (behavior_tree_plugin's FollowFrontEntityAction): within its
        look-ahead -- :data:`SSV2_LOOK_AHEAD_S` at its speed, between
        :data:`SSV2_LOOK_AHEAD_M` -- it closes on the nearest vehicle ahead in
        its lane at :data:`SSV2_CLOSING_KMH` more than that one, and drives
        at its own speed with none.  Written as an entity selector of that
        vehicle (``ahead_of_<id>``) and a ``speed_cap`` at it, which caps
        whatever speed the scenario commands; the margin it keeps is
        :meth:`_follow_gaps`'.  A vehicle added during the run follows once
        it is in."""
        from ..authoring.models import ActionNode, EntitySelector  # noqa: PLC0415

        spawned = {a.actor: a for a in self.actions if a.type == "spawn"}
        taken = {e.id for e in self.entities.values()}
        given = False
        for name, entity in self.entities.items():
            model = self.models.get(entity.id)
            if entity.kind != "vehicle" or model is None:
                continue
            spawn = spawned.get(entity.id) if model.spawn.hidden else None
            if model.spawn.hidden and spawn is None:
                continue
            selector_id = _snake(f"ahead_of_{entity.id}", taken, "ahead")
            self.selectors.append(
                EntitySelector.model_validate(
                    {
                        "id": selector_id,
                        "title": f"the vehicle ahead of {name}, as ssv2 sees it",
                        "kinds": list(_AHEAD_KINDS),
                        "where": _look_ahead(entity.id),
                        "pick": {"type": "nearest_ahead", "of": entity.id},
                    }
                )
            )
            self.actions.append(
                ActionNode(
                    id=self._action_id(f"{name}_follows"),
                    type="speed_cap",
                    title=f"ssv2's following ({name})",
                    actor=entity.id,
                    params={
                        "relative_to": selector_id,
                        "delta_kmh": SSV2_CLOSING_KMH,
                    },
                    trigger=None
                    if spawn is None
                    else _node("action_state", action=spawn.id, state="completeState"),
                )
            )
            given = True
        if given:
            self.info(
                "Storyboard",
                "vehicles follow the vehicle ahead as ssv2's do: within "
                f"{SSV2_LOOK_AHEAD_S:g} s ({SSV2_LOOK_AHEAD_M[0]:g}-"
                f"{SSV2_LOOK_AHEAD_M[1]:g} m) they close on it at "
                f"{SSV2_CLOSING_KMH:g} km/h more than it (a speed cap)",
            )

    def _added_speeds(self) -> None:
        """A vehicle the scenario adds during the run (``AddEntityAction``)
        is driven at its lane's speed limit from then, as ssv2 drives one no
        SpeedAction has given a speed (:meth:`_default_speeds`): the framework
        brings it in standing, off its driver, until it is given one.  Its
        speed is set once it is spawned; a SpeedAction later takes over."""
        from ..authoring.models import ActionNode  # noqa: PLC0415

        names = {e.id: name for name, e in self.entities.items()}
        for spawn in [a for a in self.actions if a.type == "spawn"]:
            name = names.get(spawn.actor or "")
            if name is None:
                continue
            entity = self.entities[name]
            if entity.kind not in ("vehicle", "motorcycle", "bicycle"):
                continue
            path = f"Storyboard/{name}/AddEntityAction"
            try:
                limit = self.geometry.speed_limit_kmh(
                    int(
                        spawn.params.get("lanelet_id")
                        or self.models[entity.id].spawn.lanelet_id
                    )
                )
            except Unsupported as why:
                self.warn(
                    path,
                    "not given a speed, so ssv2 takes it along its lane at the speed "
                    f"limit; it stands where it is added: {why}",
                )
                continue
            self.actions.append(
                ActionNode(
                    id=self._action_id(f"{name}_added_speed"),
                    type="set_speed",
                    title=f"ssv2's default speed once added ({name})",
                    actor=entity.id,
                    params={"target_speed_kmh": limit},
                    trigger=_node(
                        "action_state", action=spawn.id, state="completeState"
                    ),
                    phase="pre_tick",
                )
            )
            self.info(
                path,
                f"added during the run: driven at the speed limit, {limit:g} km/h, "
                "once it is in, as ssv2 does",
            )
            self._straight_route(name, spawn.id)

    def _straight_route(self, name: str, spawned_by: Optional[str]) -> None:
        """Route a vehicle no route of the scenario's moves the way ssv2 drives
        one: straight on at each junction -- the lanelet tagged
        ``turn_direction: straight``, else the first after its own
        (``HdMapUtils::getFollowingLanelets``) -- to where its lanes end, or
        :data:`_STRAIGHT_ROUTE_M` on.  The TrafficManager would pick a way at
        random, and stop short of a dead end; on a route it drives to its
        end and stops there, as ssv2's vehicle does at a dead end.

        Left alone: the ego Autoware drives, a vehicle a route, trajectory or
        lane change of the scenario's moves (a fixed route would pull it back
        from a lane change), and one whose lanes do not branch or end within
        reach.  *spawned_by*: the spawn action that brings it in during the
        run, after which it is routed."""
        from ..authoring.models import ActionNode  # noqa: PLC0415

        entity = self.entities[name]
        model = self.models[entity.id]
        if entity.kind not in ("ego", "vehicle", "motorcycle", "bicycle"):
            return
        if entity.kind == "ego" and model.driven_by == "autoware":
            return
        if not model.spawn.lanelet_id or model.goal is not None:
            return
        if any(a.type == "routing" and a.actor == entity.id for a in self.actions):
            return  # routed by the scenario from the start
        if spawned_by is None and model.spawn.hidden:
            return  # routed once it is brought in
        path = f"Storyboard/{name}"
        if self._moved_later(
            name,
            ("AcquirePositionAction", "AssignRouteAction", "FollowTrajectoryAction"),
        ):
            return
        if self._moved_later(name, ("LaneChangeAction",)):
            self.info(
                path,
                "ssv2 drives it straight on at junctions; it changes lanes, so it "
                "is given no route, and its driver picks its way at a junction",
            )
            return
        try:
            graph = self.geometry.graph("ssv2's way straight on")
            lanelet = self.geometry.lanelet(
                model.spawn.lanelet_id, "ssv2's way straight on"
            )
        except Unsupported:
            return
        ahead, branched = 0.0, []
        while ahead < _STRAIGHT_ROUTE_M:
            following = list(graph.following(lanelet, False))
            on = _straight_on(following)
            if on is None:
                break
            # Round a loop again and again, as ssv2 does, as far as it is routed.
            lanelet = on
            if len(following) > 1:
                branched.append(int(lanelet.id))
            ahead += self.geometry.length(lanelet)
        ends = not list(graph.following(lanelet, False))
        if not branched and not ends:
            return
        goal_s = max(0.0, self.geometry.length(lanelet) - 1.0)
        self.actions.append(
            ActionNode(
                id=self._action_id(f"{name}_straight_on"),
                type="routing",
                title=f"ssv2's way straight on ({name})",
                actor=entity.id,
                params={
                    "path_source": "goal",
                    "goal_lanelet_id": int(lanelet.id),
                    "goal_s": round(goal_s, 3),
                    "waypoint_lanelet_ids": branched,
                    "mode": "driver",
                },
                trigger=(
                    None
                    if spawned_by is None
                    else _node("action_state", action=spawned_by, state="completeState")
                ),
                phase="init" if spawned_by is None else "pre_tick",
            )
        )
        self.info(
            path,
            "no route of its own: routed straight on at junctions, as ssv2 drives it, "
            + (
                f"to where its lane ends on lanelet {lanelet.id}"
                if ends
                else f"{ahead:.0f} m on, to lanelet {lanelet.id}"
            ),
        )

    def _walk_the_lane(self, name: str, limit_kmh: float) -> Any:
        from ..authoring.models import ActionNode  # noqa: PLC0415

        entity = self.entities[name]
        model = self.models[entity.id]
        graph = self.geometry.graph("a lane to walk along")
        lanelet = self.geometry.lanelet(model.spawn.lanelet_id, "a lane to walk along")
        ids, ahead = [int(lanelet.id)], 0.0
        while ahead < _WALK_AHEAD_M:
            following = _straight_on(graph.following(lanelet))
            if following is None:
                break
            lanelet = following
            if int(lanelet.id) in ids:
                break
            ids.append(int(lanelet.id))
            ahead += self.geometry.length(lanelet)
        return ActionNode(
            id=self._action_id(f"{name}_default_walk"),
            type="routing",
            title=f"ssv2's default walk ({name})",
            actor=entity.id,
            params={
                "path_source": "lanelets",
                "lanelet_ids": ids,
                "mode": "follow",
                "speed_ms": limit_kmh / 3.6,
                "lateral_offset_m": model.spawn.t,
            },
            phase="init",
        )

    def _groups_of(self, name: str) -> list[Node]:
        """The maneuver groups *name* is an actor of, in the scenario's order."""
        if self._groups_by_actor is None:
            self._groups_by_actor = {}
            for group in _walk(child(self.root, "Storyboard"), "ManeuverGroup"):
                for e in children(child(group, "Actors"), "EntityRef"):
                    actor = self._safe_text(attr(e, "entityRef"))
                    if actor is not None:
                        self._groups_by_actor.setdefault(actor, []).append(group)
        return self._groups_by_actor.get(name, [])

    def _moved_later(self, name: str, kinds: tuple[str, ...]) -> bool:
        return any(_walk(g, k) for g in self._groups_of(name) for k in kinds)

    def _safe_text(self, text: Optional[str]) -> Optional[str]:
        if text is None:
            return None
        try:
            return self.values.text(text)
        except Unsupported:
            return None

    def _stories(self) -> None:
        storyboard = child(self.root, "Storyboard")
        for story in children(storyboard, "Story"):
            story_name = attr(story, "name") or ""
            saved = self.values
            self.values = self.values.scoped(declarations(story))
            story_scope = self._scope("story", story_name)
            try:
                for act in children(story, "Act"):
                    act_name = attr(act, "name") or ""
                    act_scope = self._scope(
                        "act", act_name, f"{story_name}::{act_name}"
                    )
                    path = f"Storyboard/Story[{story_name}]/Act[{act_name}]"
                    if child(act, "StopTrigger") and children(
                        child(act, "StopTrigger"), "ConditionGroup"
                    ):
                        self.warn(
                            path, "an act's stop trigger has no equivalent; ignored"
                        )
                    self._reads = set()
                    act_trigger = self._trigger(
                        child(act, "StartTrigger"), f"{path}/StartTrigger"
                    )
                    self._act_reads = self._reads
                    if isinstance(act_trigger, _Never):
                        self.error(
                            path, "the act cannot start in the document; left out"
                        )
                        continue
                    for group in children(act, "ManeuverGroup"):
                        group_name = attr(group, "name") or ""
                        group_scope = self._scope(
                            "maneuverGroup",
                            group_name,
                            f"{story_name}::{act_name}::{group_name}",
                        )
                        self._group(
                            group,
                            act_trigger,
                            f"{path}/ManeuverGroup[{group_name}]",
                            f"{story_name}::{act_name}::{group_name}",
                        )
                        self._close(group_scope)
                    self._close(act_scope)
            finally:
                self.values = saved
                self._close(story_scope)

    def _close(self, scope: list[str]) -> None:
        self._open_scopes = [x for x in self._open_scopes if x is not scope]
        self._done_of.pop(id(scope), None)

    def _scope(self, element_type: str, *names: str) -> list[str]:
        """Open a storyboard element that the action ids made inside it
        belong to, under each of its *names* (its own, its path)."""
        ids: list[str] = []
        done: list["ConditionNode"] = []
        table = self.element_ids.setdefault(element_type, {})
        done_table = self.element_done.setdefault(element_type, {})
        for name in names:
            table.setdefault(name, ids)
            done_table.setdefault(name, done)
        # The names it is the list of: not one an element before it with the
        # same path has.
        keys = [(element_type, n) for n in names if done_table[n] is done]
        self._open_scopes.append(ids)
        self._done_of[id(ids)] = (done, keys)
        return ids

    def _group(
        self,
        group: Node,
        act_trigger: Optional["ConditionNode"],
        path: str,
        prefix: str = "",
    ) -> None:
        if self._count(attr(group, "maximumExecutionCount")) > 1:
            self.warn(path, "a maneuver group runs once in the document")
        actors_node = child(group, "Actors")
        if (attr(actors_node, "selectTriggeringEntities") or "").lower() == "true":
            self.warn(path, "triggering entities as actors have no equivalent")
        actors = [
            self._safe_text(attr(e, "entityRef")) or ""
            for e in children(actors_node, "EntityRef")
        ]
        # A maneuver is written in the group, or taken from a catalog, read
        # with the reference's parameter assignments.
        maneuvers: list[tuple[Node, Values]] = [
            (m, self.values) for m in children(group, "Maneuver")
        ]
        for reference in children(group, "CatalogReference"):
            found = self._catalog_entry(reference, path)
            if found is None:
                self.error(
                    path,
                    f"a maneuver from a catalog ({attr(reference, 'entryName')}) is not found; left out",
                )
                continue
            maneuvers.append(found)
        for maneuver, outer in maneuvers:
            events = children(maneuver, "Event")
            maneuver_name = attr(maneuver, "name") or ""
            m_path = f"{path}/Maneuver[{maneuver_name}]"
            maneuver_scope = self._scope(
                "maneuver", maneuver_name, f"{prefix}::{maneuver_name}"
            )
            if len(events) > 1 and any(
                (attr(e, "priority") or "parallel") != "parallel" for e in events
            ):
                self.warn(
                    m_path,
                    "event priorities (override / skip) have no equivalent: every event runs in parallel",
                )
            saved = self.values
            self.values = outer.scoped(declarations(maneuver))
            try:
                for event in events:
                    event_name = attr(event, "name") or ""
                    self._event(
                        event,
                        actors,
                        act_trigger,
                        f"{m_path}/Event[{event_name}]",
                        f"{prefix}::{maneuver_name}::{event_name}",
                    )
            finally:
                self.values = saved
            self._close(maneuver_scope)

    def _event(
        self,
        event: Node,
        actors: list[str],
        act_trigger: Optional["ConditionNode"],
        path: str,
        full_name: str = "",
    ) -> None:
        if self._count(attr(event, "maximumExecutionCount")) > 1:
            self.warn(path, "an event runs once in the document")
        self._reads = set()
        own = self._trigger(child(event, "StartTrigger"), f"{path}/StartTrigger")
        self._event_reads = self._reads | self._act_reads
        if isinstance(own, _Never):
            self.error(path, "the event cannot start in the document; left out")
            return
        if act_trigger is not None and own is not None:
            started = _node("sticky", [act_trigger])
            trigger: Optional["ConditionNode"] = _node(
                "all", [started, _latched_after(own, started)]
            )
        else:
            trigger = own if own is not None else act_trigger
        # Simplified here, not only as it is written: a check or a flag is
        # kept as this, and each that waits on one would nest what is dropped
        # deeper, until the depth guard cut the chain (#4702).
        trigger = _simplify(trigger, keep_latches=True)
        event_name = attr(event, "name") or ""
        if self._no_op_event(event, trigger, path, event_name, full_name):
            return
        ids: list[str] = []
        for action in self._fold_walking_speed(children(event, "Action"), actors, path):
            name = attr(action.node, "name")
            label = name or event_name or "event"
            made = self._event_action(
                action,
                actors,
                trigger,
                f"{path}/Action[{name or ''}]",
                label,
            )
            ids += made
            if name:
                self.action_ids.setdefault(name, []).extend(made)
        self.event_ids.setdefault(event_name, []).extend(ids)
        if full_name:
            self.event_ids.setdefault(full_name, []).extend(ids)
        for scope in self._open_scopes:
            scope.extend(ids)

    def _no_op_event(
        self,
        event: Node,
        trigger: Optional["ConditionNode"],
        path: str,
        event_name: str,
        full_name: str,
    ) -> bool:
        """An event whose every action is a shell command that does nothing
        (``:``, ``true``, ``echo ...``) -- a check, which a scenario waits
        for by the state of its event, maneuver or act -- has no action in
        the document.  It is done once its trigger holds after its act
        started, and stays done: that is kept for the storyboard element
        state conditions that name it or what holds it
        (:meth:`_value_condition`)."""
        actions = children(event, "Action")
        if not actions or not all(_no_op_command(a) for a in actions):
            return False
        done = _node("sticky", [trigger or _node("always_true")])
        table = self.element_done.setdefault("event", {})
        lists = [
            (table.setdefault(n, []), [("event", n)])
            for n in {event_name, full_name} - {""}
        ]
        lists += [self._done_of[id(scope)] for scope in self._open_scopes]
        for done_list, keys in lists:
            done_list.append(done)
            for key in keys:
                self._done_reads.setdefault(key, set()).update(self._event_reads)
        self.info(
            path,
            "a check that runs no command: done once its trigger holds, for the "
            "conditions that wait on it",
        )
        return True

    def _fold_walking_speed(
        self, actions: list[Node], actors: list[str], path: str
    ) -> list[_EventAction]:
        """A pedestrian has no speed action: its walking speed is its route's.
        A speed in an event that also routes the (pedestrian) actors becomes
        that route's ``walking_speed``."""
        if not actors or any(
            (e := self.entities.get(a)) is None or e.kind != "pedestrian"
            for a in actors
        ):
            return [_EventAction(a) for a in actions]
        speeds = [a for a in actions if _absolute_speed(a) is not None]
        routes = [
            a
            for a in actions
            if _walk(a, "AcquirePositionAction") or _walk(a, "AssignRouteAction")
        ]
        if len(speeds) != 1 or not routes:
            return [_EventAction(a) for a in actions]
        speed = _absolute_speed(speeds[0])
        out = [
            _EventAction(a, speed if any(a is r for r in routes) else None)
            for a in actions
            if a is not speeds[0]
        ]
        self.info(path, "the pedestrian's speed is its route's walking speed")
        return out

    def _event_action(
        self,
        action: _EventAction,
        actors: list[str],
        trigger: Optional["ConditionNode"],
        path: str,
        label: str,
    ) -> list[str]:
        named = action.node
        walking = action.walking_speed
        kind, body = choice(named)
        if kind == "UserDefinedAction":
            command = child(body, "CustomCommandAction")
            command_type = self._safe_text(attr(command, "type")) or ""
            if command_type in ("exitSuccess", "exitFailure"):
                condition = _simplify(trigger)
                written = 0 if condition is None else _size(condition)
                if (why := self._why_left_out(1, (path,), written)) is not None:
                    self.error(path, f"left out: a trigger {why}")
                    return []
                if condition is None:
                    condition = _node("always_true")
                    self.warn(path, "the run ends as it starts")
                target = (
                    self.pass_conditions
                    if command_type == "exitSuccess"
                    else self.fail_conditions
                )
                target.append(condition.model_copy(deep=True))
                self._verdicts_at[id(target[-1])] = path
                return []
        if kind == "GlobalAction":
            set_action = _parameter_set(body)
            if set_action is not None:
                ref, value = set_action
                self.parameter_sets.setdefault(ref, []).append(
                    ((self._safe_text(value) or "").lower(), trigger)
                )
                self._flag_reads.setdefault(ref, set()).update(self._event_reads)
                self.info(
                    path, f"setting ${ref} is carried by the conditions that read it"
                )
                return []
            entity_action = child(body, "EntityAction")
            if entity_action is not None:
                entity = self._safe_text(attr(entity_action, "entityRef"))
                made = self._add(
                    named, entity, trigger, path, label, walking_speed=walking
                )
                return [made] if made else []
            made = self._add(named, None, trigger, path, label, walking_speed=walking)
            return [made] if made else []
        made_ids = []
        targets: list[Optional[str]] = list(actors) or [None]
        for actor in targets:
            made = self._add(named, actor, trigger, path, label, walking_speed=walking)
            if made:
                made_ids.append(made)
        return made_ids

    def _stop_trigger(self) -> None:
        stop = child(child(self.root, "Storyboard"), "StopTrigger")
        if stop is not None and children(stop, "ConditionGroup"):
            trigger = self._trigger(stop, "Storyboard/StopTrigger")
            if isinstance(trigger, _Never) or trigger is None:
                self.warn(
                    "Storyboard/StopTrigger",
                    "the storyboard's stop trigger has no equivalent",
                )
                return
            written = _size(trigger)
            why = self._why_left_out(0, ("Storyboard/StopTrigger",), written)
            if why is not None:
                self.error(
                    "Storyboard/StopTrigger",
                    f"the storyboard's stop trigger is left out: {why}",
                )
                return
            # ssv2 ends a run its stop trigger stops without a verdict: as a
            # failure, since no exitSuccess passed it.
            self.fail_conditions.append(trigger)
            self._verdicts_at[id(trigger)] = "Storyboard/StopTrigger"
            self.info(
                "Storyboard/StopTrigger",
                "the storyboard's stop trigger fails the run, as it ends it in ssv2 with no success",
            )

    def _why_left_out(
        self, rank: int, place: tuple[str, ...], written: int
    ) -> Optional[str]:
        """Why a trigger written out as *written* conditions (:func:`_size`)
        at *place* is left out, or ``None``: past :data:`_LARGEST` on its
        own, or left out to keep the document within its budget in a pass
        before (:meth:`_over_budget`).  One that is written is counted
        towards the budget, with its *rank* there: the storyboard's stop
        trigger 0, an ``exitSuccess`` or ``exitFailure`` 1, an action 2.

        A place is a trigger's path (and an action's actor), and how often
        the pass met it before: the same each pass, whatever is left out."""
        seen = self._budget_places.get(place, 0)
        self._budget_places[place] = seen + 1
        key = (*place, str(seen))
        if written > _LARGEST:
            return _too_large(written)
        if key in self._left_out:
            return self._left_out[key]
        self._budgeted.append((rank, key, written))
        return None

    def _over_budget(self) -> bool:
        """Leave out, from now on, the triggers that bring the translation
        just made past :data:`_LARGEST_DOCUMENT` conditions together, and
        say whether there were any.

        They are counted the storyboard's stop trigger first, then its
        ``exitSuccess`` and ``exitFailure`` triggers, then its actions, each
        in the storyboard's order: a document too large keeps its ends and
        leaves out its later actions, and one that still fits after one left
        out is kept.  What is left out stays out, though a pass after may
        find it would fit (what waited on what it left out, left out with it
        or not, is smaller there): the passes could otherwise go back and
        forth between two translations, each of which leaves out what the
        other needs."""
        total = 0
        added = False
        for _, key, written in sorted(self._budgeted, key=lambda item: item[0]):
            if total + written <= _LARGEST_DOCUMENT:
                total += written
                continue
            self._left_out[key] = (
                f"written out as {_conditions(written)}, which would bring the "
                f"document's triggers to {total + written}, more than "
                f"{_LARGEST_DOCUMENT}"
            )
            added = True
        return added

    def _without_dangling(self) -> None:
        """Leave out each action, ``exitSuccess``, ``exitFailure`` and the
        stop trigger that names an action the document does not write --
        and then what names one of those -- until what is written names only
        what is written.

        The passes read an action they have no id for as one the document
        has no action for, and leave out what waits on it, so a translation
        they settle on names none: this holds the document to that whatever
        they end on (#4702).  It leaves out nothing from one that is
        already whole.

        An entity the storyboard adds during the run (``AddEntityAction``),
        placed nowhere before, whose every add is left out -- too large,
        over the budget, unsupported, or waiting on what is left out -- is
        left out with them (:meth:`_never_added`): it has no place to be in,
        and ssv2 never has it in the scene.  What names it -- its own
        actions, one placed against it, a condition or selector on it -- is
        left out the same way, and what names that in turn."""
        from ..authoring.models import condition_refs  # noqa: PLC0415
        from ..authoring.registry import field_holders, get_action_spec  # noqa: PLC0415

        def missing(
            nodes: list[Optional["ConditionNode"]],
            written: Optional[set[str]],
            gone: set[str],
        ) -> tuple[str, str]:
            """The first action not *written* (none looked for without
            *written*) or entity *gone* that *nodes* name, with its kind."""
            seen: set[int] = set()
            stack = [n for n in nodes if n is not None]
            while stack:
                node = stack.pop()
                if id(node) in seen:
                    continue
                seen.add(id(node))
                if written is not None:
                    for ref in condition_refs(node, "action"):
                        if ref not in written:
                            return "action", ref
                if gone:
                    for ref in condition_refs(node, "entity"):
                        if ref in gone:
                            return "entity", ref
                stack.extend(reversed(node.children))
            return "", ""

        def named(action: Any, written: set[str], gone: set[str]) -> tuple[str, str]:
            if gone and (action.actor or "") in gone:
                return "entity", str(action.actor)
            spec = get_action_spec(action.type)
            if spec is not None:
                for field_spec, holder in field_holders(spec.fields, action.params):
                    value = holder.get(field_spec.name)
                    if not value:
                        continue
                    if field_spec.kind == "action" and str(value) not in written:
                        return "action", str(value)
                    if not gone or field_spec.kind not in ("entity", "entity_list"):
                        continue
                    for ref in value if isinstance(value, list) else [value]:
                        if str(ref) in gone:
                            return "entity", str(ref)
            gates = [g.condition for g in action.advance_conditions]
            return missing([action.trigger, *gates], written, gone)

        def why(kind: str, ref: str) -> str:
            if kind == "action":
                return f"action {ref!r}, which the document does not write"
            return f"entity {ref!r}, which the document leaves out"

        selectors = list(self.selectors)
        entities: dict[str, str] = {}
        while True:
            written = {a.id for a in self.actions}
            for name, entity_id in self._never_added(written).items():
                if name not in entities:
                    entities[name] = entity_id
                    self.error(
                        f"Entities/{name}",
                        "left out: the storyboard adds it during the run, but "
                        "the document writes no action that adds it",
                    )
            gone = set(entities.values())
            dropped: dict[str, tuple[str, str]] = {}
            while True:
                for selector in selectors:
                    if selector.id in dropped:
                        continue
                    of = selector.pick.of or ""
                    found = ("entity", of) if of in gone else ("", "")
                    if not found[0]:
                        found = missing([selector.where], None, gone)
                    if found[0]:
                        dropped[selector.id] = found
                        gone.add(selector.id)
                        break
                else:
                    break
            kept = []
            for action in self.actions:
                kind, ref = named(action, written, gone)
                if kind == "entity" and action.id not in self._written_at:
                    # ssv2's own behaviour of an entity left out (its
                    # default speed, its following, ...), which the
                    # scenario does not write: it goes with it unsaid.
                    continue
                if kind:
                    verb = "waits on" if kind == "action" else "names"
                    self.error(
                        self._written_at.get(action.id, "Storyboard"),
                        f"left out: {action.id} {verb} {why(kind, ref)}",
                    )
                else:
                    kept.append(action)
            if len(kept) == len(self.actions):
                break
            self.actions = kept
        for name, entity_id in entities.items():
            self.models.pop(entity_id, None)
            self.entities.pop(name, None)
        for conditions in (self.pass_conditions, self.fail_conditions):
            whole = []
            for condition in conditions:
                kind, ref = missing([condition], written, gone)
                if kind:
                    verb = "waits on" if kind == "action" else "names"
                    self.error(
                        self._verdicts_at.get(id(condition), "Storyboard"),
                        f"left out: a trigger that {verb} {why(kind, ref)}",
                    )
                else:
                    whole.append(condition)
            conditions[:] = whole
        kept_selectors = []
        for selector in self.selectors:
            if selector.id in dropped:
                kind, ref = dropped[selector.id]
                if selector.pick.of == ref:
                    continue  # its look-ahead, as ssv2 follows: unsaid
                self.error(
                    f"Selector[{selector.id}]",
                    f"left out: the selector {selector.id} names {why(kind, ref)}",
                )
                continue
            kept_selectors.append(selector)
            # A selector is no trigger: it is written, and said of.
            kind, ref = missing([selector.where], written, set())
            if kind:
                self.error(
                    f"Selector[{selector.id}]",
                    f"the selector {selector.id} picks on action {ref!r}, which "
                    "the document does not write",
                )
        self.selectors[:] = kept_selectors

    def _never_added(self, written: set[str]) -> dict[str, str]:
        """The entities, name to id, that the storyboard's stories add
        during the run (``AddEntityAction``), that the init does not place
        -- hidden until added, or on no lanelet at all -- and that no action
        of *written* adds: every add of theirs was left out."""
        if self._added is None:
            storyboard = child(self.root, "Storyboard")

            def adds(node: Any) -> set[str]:
                return {
                    self._safe_text(attr(action, "entityRef")) or ""
                    for action in _walk(node, "EntityAction")
                    if isinstance(action.get("AddEntityAction"), dict)
                }

            init = child(storyboard, "Init")
            # An add in the init is written with no actor: what it adds is
            # not known from the document, so nothing it names is left out;
            # nor is one the init places, there from the start.
            placed = {
                self._safe_text(attr(private, "entityRef")) or ""
                for private in children(child(init, "Actions"), "Private")
                if any(
                    child(action, "TeleportAction") is not None
                    for action in children(private, "PrivateAction")
                )
            }
            self._added = adds(children(storyboard, "Story")) - adds(init) - placed
            self._added.discard("")
        spawned = {
            a.actor for a in self.actions if a.type == "spawn" and a.id in written
        }
        out: dict[str, str] = {}
        for name, entity in self.entities.items():
            model = self.models.get(entity.id)
            if (
                name not in self._added
                or model is None
                or entity.kind == "ego"
                or entity.id in spawned
            ):
                continue
            spawn = model.spawn
            if spawn.hidden or (spawn.mode == "fixed" and spawn.lanelet_id <= 0):
                out[name] = entity.id
        return out

    def _count(self, text: Optional[str]) -> float:
        try:
            return self.values.number(text) if text is not None else 1.0
        except Unsupported:
            return 1.0

    # ---------------------------------------------------------- actions

    def _action_id(self, name: str) -> str:
        return _snake(name, self._used_action_ids, "action")

    def _add(
        self,
        action: Node,
        actor: Optional[str],
        trigger: Optional["ConditionNode"],
        path: str,
        name: str,
        *,
        phase: str = "pre_tick",
        walking_speed: Optional[str] = None,
    ) -> Optional[str]:
        from ..authoring._builders_generated import OVERRIDING_ACTIONS  # noqa: PLC0415
        from ..authoring.models import ActionNode  # noqa: PLC0415

        budgeted = len(self._budgeted)
        try:
            actor_id = None
            if actor is not None:
                entity = self.entities.get(actor)
                if (
                    entity is None
                    or entity.kind == "prop"
                    and not _walk(action, "DeleteEntityAction")
                    and not _walk(action, "TeleportAction")
                ):
                    raise Unsupported(f"{actor} is not an entity the document drives")
                actor_id = entity.id
                if entity.kind == "pedestrian" and _walk_straight_command(action):
                    # ssv2's WalkStraightAction has a pedestrian walk ahead,
                    # off its lane: the way the document walks every one
                    # (walk_straight, from its SpeedActions).
                    self.info(
                        path,
                        f"WalkStraightAction: {actor} walks straight ahead, as"
                        " the document walks a pedestrian",
                    )
                    return None
            simplified = _simplify(trigger)
            written = 0 if simplified is None else _size(simplified)
            why = self._why_left_out(2, (path, actor or ""), written)
            if why is not None:
                # An event's actions are written, and counted, an actor each.
                of = f" of {actor}" if actor and written <= _LARGEST else ""
                raise Unsupported(f"a trigger{of} {why}")
            type_, params, gates = self._action(
                action, actor, path, simplified, walking_speed=walking_speed
            )
        except Unsupported as why:
            # Not written, so not counted either.
            del self._budgeted[budgeted:]
            self.error(path, f"left out: {why}")
            return None
        if trigger is None and phase == "pre_tick":
            phase = "init"
        node = ActionNode(
            id=self._action_id(f"{actor}_{name}" if actor else name),
            type=type_,
            title=f"{name} ({actor})" if actor else name,
            actor=actor_id,
            params=params,
            trigger=simplified,
            advance_conditions=gates,
            phase="init" if phase == "init" and simplified is None else "pre_tick",
            # ssv2: a new speed, lane change or route takes over from the one
            # before it.
            overrides=type_ in OVERRIDING_ACTIONS,
        )
        self.actions.append(node)
        self._written_at[node.id] = path
        if type_ == "set_speed" and actor_id is not None:
            end = self._speed_end(action)
            if end is not None:
                self._speed_ends[node.id] = (actor_id, end)
        return node.id

    def _speed_end(self, action: Node) -> Optional[Any]:
        """The speed (m/s) at which ssv2 holds the SpeedAction *action* done,
        when that is all it waits for: an absolute target reached by a ramp.

        ssv2 has no overriding: a SpeedAction another one takes over from
        stays running until its actor reaches *its* target, however that
        happens -- never, if the newer one holds it elsewhere -- where the
        framework, as OpenSCENARIO, completes the action it stops."""
        for found in _walk(action, "SpeedAction"):
            target_kind, target = choice(child(found, "SpeedActionTarget"))
            shape = (
                self._safe_text(
                    attr(child(found, "SpeedActionDynamics"), "dynamicsShape")
                )
                or "step"
            )
            if target_kind != "AbsoluteTargetSpeed" or shape == "step":
                return None
            try:
                return self.values.quantity(attr(target, "value"))
            except Unsupported:
                return None
        return None

    def _action(
        self,
        action: Node,
        actor: Optional[str],
        path: str,
        trigger: Optional["ConditionNode"] = None,
        *,
        walking_speed: Optional[str] = None,
    ) -> tuple[str, dict[str, Any], list[Any]]:
        """The document action *action* is: its type, parameters and the
        conditions it advances on. *walking_speed* is the speed a pedestrian
        walks a route at (:class:`_EventAction`)."""
        v = self.values
        kind, body = choice(action)
        if kind == "PrivateAction":
            kind, body = choice(body)
        entity = self.entities.get(actor or "")
        if kind == "LongitudinalAction":
            inner_kind, inner = choice(body)
            if inner_kind == "SpeedAction":
                return self._speed(inner, entity, path)
            raise Unsupported(f"a {inner_kind}")
        if kind == "LateralAction":
            inner_kind, inner = choice(body)
            if inner_kind == "LaneChangeAction":
                return self._lane_change(inner, actor, trigger, path)
            raise Unsupported(f"a {inner_kind}")
        if kind == "RoutingAction":
            inner_kind, inner = choice(body)
            if inner_kind == "AcquirePositionAction":
                place = self.place(child(inner, "Position"), path)
                params: dict[str, Any] = {
                    "path_source": "goal",
                    "goal_lanelet_id": place.lanelet_id,
                    "goal_s": float(place.s),
                    "mode": "driver",
                }
                if walking_speed is not None:
                    params["walking_speed"] = v.quantity(walking_speed)
                return "routing", params, []
            if inner_kind == "AssignRouteAction":
                route = child(inner, "Route")
                if route is None:
                    raise Unsupported("a route from a catalog")
                places = [
                    self.place(child(w, "Position"), path)
                    for w in children(route, "Waypoint")
                ]
                if not places:
                    raise Unsupported("a route with no waypoint")
                if (attr(route, "closed") or "").lower() == "true":
                    self.warn(path, "a closed route is driven once")
                params = {
                    "path_source": "goal",
                    "goal_lanelet_id": places[-1].lanelet_id,
                    "goal_s": float(places[-1].s),
                    "waypoint_lanelet_ids": [p.lanelet_id for p in places[:-1]],
                    "mode": "driver",
                }
                if walking_speed is not None:
                    params["walking_speed"] = v.quantity(walking_speed)
                return "routing", params, []
            if inner_kind == "FollowTrajectoryAction":
                return self._follow_trajectory(inner, entity, path)
            raise Unsupported(f"a {inner_kind}")
        if kind == "TeleportAction":
            if entity is None:
                raise Unsupported("a teleport of no entity")
            if entity.kind == "ego":
                raise Unsupported("a teleport of the ego during the run")
            relative = self._relative_to(child(body, "Position"), entity.name, path)
            if relative is not None:
                params = {"relative_to": relative}
                if entity.kind in _ROAD_USER_KINDS and relative.get("offset"):
                    params["lane_offset_m"] = relative["offset"]
                return "teleport", params, []
            place = self._box_centred(
                self.place(child(body, "Position"), path, expr=True),
                entity.name,
                path,
            )
            params = {
                "lanelet_id": place.lanelet_id,
                "s": place.s,
                "t": place.t,
                "heading": place.heading,
            }
            if entity.kind in _ROAD_USER_KINDS and _lane_offset_given(
                child(body, "Position"), v
            ):
                # ssv2 drives it on at the lane offset it was put at.
                params["lane_offset_m"] = round(float(place.t), 3)
            return "teleport", params, []
        if kind == "GlobalAction":
            return self._global(body, actor, path)
        if kind == "UserDefinedAction":
            command = child(body, "CustomCommandAction")
            raise Unsupported(
                f"the custom command {self._safe_text(attr(command, 'type'))!r}"
            )
        if kind == "ControllerAction":
            return self._assigned_controller(body, entity, path)
        raise Unsupported(f"a {kind or 'missing'} action")

    def _assigned_controller(
        self, body: Node, entity: Optional[_Entity], path: str
    ) -> tuple[str, dict[str, Any], list[Any]]:
        """A controller assigned to the ego with a ``maxSpeed`` property: the
        velocity limit ssv2 hands Autoware, which is what ``set_speed`` gives
        a driven ego -- a limit its driver keeps under, not a speed it is put
        at.  Its other properties tune the stack ssv2 runs, and have no
        equivalent; the drivers of the document's vehicles are its own."""
        controller = child(child(body, "AssignControllerAction"), "Controller")
        properties = {
            self._safe_text(attr(p, "name")) or "": attr(p, "value")
            for p in children(child(controller, "Properties"), "Property")
        }
        if entity is None or entity.kind != "ego" or "maxSpeed" not in properties:
            raise Unsupported(
                "a controller action (the document's drivers are not assigned)"
            )
        others = sorted(set(properties) - {"maxSpeed"})
        if others:
            self.info(path, f"the controller's {', '.join(others)}: no equivalent")
        self.info(
            path,
            "the ego's maxSpeed is the velocity limit its driver keeps under (set_speed)",
        )
        return (
            "set_speed",
            {
                "target_speed_kmh": self.values.quantity(
                    properties["maxSpeed"], scale=3.6
                )
            },
            [],
        )

    def _speed(
        self, inner: Node, entity: Optional[_Entity], path: str
    ) -> tuple[str, dict[str, Any], list[Any]]:
        v = self.values
        target_kind, target = choice(child(inner, "SpeedActionTarget"))
        dynamics = child(inner, "SpeedActionDynamics")
        shape = self._safe_text(attr(dynamics, "dynamicsShape")) or "step"
        dimension = self._safe_text(attr(dynamics, "dynamicsDimension")) or "time"
        rate: Optional[Any] = None
        if shape != "step" and dimension == "rate":
            # ssv2 takes a rate's size, whatever its sign (EntityBase's
            # setLinearAcceleration: std::abs): a deceleration is often
            # written negative, and from a parameter as often as not.
            rate = v.quantity(attr(dynamics, "value"), scale=3.6)
            if isinstance(rate, float):
                rate = abs(rate)
            elif isinstance(rate, str) and rate.startswith("${") and rate.endswith("}"):
                rate = f"${{abs({rate[2:-1]})}}"
        elif shape != "step" and v.number(attr(dynamics, "value", "0")) != 0:
            self.warn(
                path,
                f"a speed change over a {dimension} is commanded at once: the "
                "vehicle's driver takes it there at its own rate",
            )
        if target_kind == "AbsoluteTargetSpeed":
            if entity is not None and entity.kind == "pedestrian":
                return (
                    "walk_straight",
                    {"speed_ms": v.quantity(attr(target, "value"))},
                    [],
                )
            params: dict[str, Any] = {
                "target_speed_kmh": v.quantity(attr(target, "value"), scale=3.6)
            }
            if rate is not None:
                params["rate_kmh_s"] = rate
            return "set_speed", params, []
        if target_kind == "RelativeTargetSpeed":
            if entity is not None and entity.kind == "pedestrian":
                raise Unsupported("a pedestrian's speed relative to another entity's")
            value_type = (
                self._safe_text(attr(target, "speedTargetValueType")) or "delta"
            )
            params = {"relative_to": self._entity_id(attr(target, "entityRef"))}
            if value_type == "factor":
                params["factor"] = v.quantity(attr(target, "value"))
                params["delta_kmh"] = 0.0
            else:
                params["delta_kmh"] = v.quantity(attr(target, "value"), scale=3.6)
            params["continuous"] = (
                self._safe_text(attr(target, "continuous")) or "false"
            ).lower() == "true"
            if rate is not None:
                params["rate_kmh_s"] = rate
            return "set_relative_speed", params, []
        raise Unsupported(f"a {target_kind or 'missing'} speed target")

    def _lane_change(
        self,
        inner: Node,
        actor: Optional[str],
        trigger: Optional["ConditionNode"],
        path: str,
    ) -> tuple[str, dict[str, Any], list[Any]]:
        v = self.values
        target_kind, target = choice(child(inner, "LaneChangeTarget"))
        params: dict[str, Any] = {}
        if target_kind == "AbsoluteTargetLane":
            entity = self.entities.get(actor or "")
            side, ahead = self._lane_change_to(
                actor,
                int(v.number(attr(target, "value"))),
                _place_reached(trigger, entity.id if entity else None),
                path,
            )
            params["direction"] = side
            if side == "keep":
                return "lane_change", params, []
            if ahead:
                params["start_after_m"] = round(ahead, 3)
        elif target_kind == "RelativeTargetLane":
            if (self._safe_text(attr(target, "entityRef")) or "") != actor:
                raise Unsupported("a lane change relative to another entity's lane")
            lanes = v.number(attr(target, "value"))
            if abs(lanes) != 1:
                raise Unsupported(f"a lane change across {lanes:g} lanes")
            params["direction"] = "left" if lanes > 0 else "right"
        else:
            raise Unsupported(f"a {target_kind or 'missing'} lane change target")
        offset = attr(inner, "targetLaneOffset")
        if offset is not None and v.number(offset) != 0:
            # Across to the new lane, it drives on that far off its centre.
            params["target_lane_offset_m"] = round(v.number(offset), 3)
        dynamics = child(inner, "LaneChangeActionDynamics")
        dimension = self._safe_text(attr(dynamics, "dynamicsDimension")) or "distance"
        if dimension == "distance" and attr(dynamics, "value") is not None:
            length = v.quantity(attr(dynamics, "value"))
            if not (isinstance(length, float) and length <= 0):
                # ssv2 crosses the lane line halfway along its lane change,
                # and turns back one taken over before then.  The traffic
                # backend's crossing, once started, is not taken back: it
                # starts there instead, so one taken over before is dropped.
                before = float(params.get("start_after_m", 0.0))
                params["start_after_m"] = (
                    round(before + length / 2, 3)
                    if isinstance(length, float)
                    else f"${{{before:g} + ({length[2:-1]}) / 2}}"
                    if before
                    else f"${{({length[2:-1]}) / 2}}"
                )
                self.info(
                    path,
                    "the lane change crosses from halfway along its distance, "
                    "where ssv2's crosses the lane line",
                )
        elif dimension == "time":
            self.info(
                path, "a lane change over a time takes the length the backend takes"
            )
        return "lane_change", params, []

    def _follow_trajectory(
        self, inner: Node, entity: Optional[_Entity], path: str
    ) -> tuple[str, dict[str, Any], list[Any]]:
        from ..authoring.models import VertexCondition  # noqa: PLC0415

        v = self.values
        trajectory = child(child(inner, "TrajectoryRef"), "Trajectory") or child(
            inner, "Trajectory"
        )
        if trajectory is None:
            raise Unsupported("a trajectory from a catalog")
        shape_kind, shape = choice(child(trajectory, "Shape"))
        if shape_kind != "Polyline":
            raise Unsupported(f"a {shape_kind or 'missing'} trajectory")
        vertices: list[list[Optional[float]]] = []
        gates = []
        timing = child(inner, "TimeReference")
        timing_kind, timing_body = choice(timing)
        timed = timing_kind == "Timing"
        for i, vertex in enumerate(children(shape, "Vertex"), start=1):
            position = child(vertex, "Position")
            kind, body = choice(position)
            if kind == "WorldPosition":
                yaw = attr(body, "h")
                vertices.append(
                    [
                        v.number(attr(body, "x")),
                        v.number(attr(body, "y")),
                        v.number(yaw) if yaw is not None else None,
                    ]
                )
            else:
                place = self.place(position, path)
                x, y, heading = self.geometry.pose(place)
                oriented = attr(child(body, "Orientation"), "h") is not None
                vertices.append([x, y, heading if oriented else None])
            if timed and attr(vertex, "time") is not None:
                gates.append(
                    VertexCondition(
                        vertex=i,
                        condition=_node(
                            "trajectory_time", time=v.quantity(attr(vertex, "time"))
                        ),
                    )
                )
        if not vertices:
            raise Unsupported("a trajectory with no vertex")
        if gates and len(gates) < len(vertices):
            timed_vertices = {g.vertex for g in gates}
            for i in range(1, len(vertices) + 1):
                if i not in timed_vertices:
                    gates.append(
                        VertexCondition(vertex=i, condition=_node("always_true"))
                    )
            gates.sort(key=lambda g: g.vertex)
            self.info(path, "an untimed vertex is passed without waiting")
        if (attr(trajectory, "closed") or "").lower() == "true":
            self.warn(path, "a closed trajectory is followed once")
        following = (
            self._safe_text(
                attr(child(inner, "TrajectoryFollowingMode"), "followingMode")
            )
            or "position"
        )
        if timed and not gates:
            self.info(path, "a time reference with no vertex timed: untimed")
            timed = False
        params: dict[str, Any] = {
            "path_source": "vertices",
            "vertices": vertices,
            # ssv2's "follow" is a controller tracking the path; "position"
            # places the entity on it.
            "mode": "follow" if following == "follow" else "position",
            "time_domain": (
                self._safe_text(attr(timing_body, "domainAbsoluteRelative"))
                or "absolute"
            )
            if timed
            else "none",
            "time_scale": v.quantity(attr(timing_body, "scale", "1")) if timed else 1.0,
            "time_offset": v.quantity(attr(timing_body, "offset", "0"))
            if timed
            else 0.0,
            "initial_distance_offset": v.quantity(
                attr(inner, "initialDistanceOffset", "0")
            ),
        }
        return "routing", params, gates

    def _global(
        self, body: Node, actor: Optional[str], path: str
    ) -> tuple[str, dict[str, Any], list[Any]]:
        from ..authoring.models import SpawnSpec, SValue  # noqa: PLC0415

        v = self.values
        kind, inner = choice(body)
        if kind == "EntityAction":
            action_kind, action = choice(inner)
            name = self._safe_text(attr(inner, "entityRef")) or ""
            entity = self.entities.get(name)
            if entity is None:
                raise Unsupported(f"{name} is not an entity of the document")
            if action_kind == "AddEntityAction":
                relative = self._relative_to(child(action, "Position"), name, path)
                place = self._box_centred(
                    self.place(child(action, "Position"), path, note=relative is None),
                    name,
                    path,
                )
                model = self.models[entity.id]
                if model.kind == "ego":
                    raise Unsupported("adding the ego during the run")
                model.spawn = SpawnSpec(
                    lanelet_id=place.lanelet_id,
                    s=SValue(value=place.s),
                    t=place.t,
                    heading=place.heading,
                    hidden=True,
                )
                self._note_spawn_offset(entity, child(action, "Position"), place)
                if relative is not None:
                    # Declared where the reference spawned, for a run that
                    # cannot place it against where the reference is.
                    return "spawn", {"relative_to": relative}, []
                return (
                    "spawn",
                    {
                        "lanelet_id": place.lanelet_id,
                        "s": float(place.s),
                        "t": place.t,
                        "heading": place.heading,
                    },
                    [],
                )
            if action_kind == "DeleteEntityAction":
                return "despawn", {}, []
            raise Unsupported(f"a {action_kind or 'missing'} entity action")
        if kind == "InfrastructureAction":
            signal_kind, signal = choice(child(inner, "TrafficSignalAction"))
            if signal_kind == "TrafficSignalStateAction":
                return (
                    "traffic_signal",
                    {
                        "state": _signal_colour(
                            v.text(attr(signal, "state"))
                        ).capitalize(),
                        "target": "ids",
                        "lanelet2_traffic_light_ids": self.geometry.signal_elements(
                            int(v.number(attr(signal, "name")))
                        ),
                        "freeze": True,
                    },
                    [],
                )
            if signal_kind == "TrafficSignalControllerAction":
                return (
                    "traffic_signal_controller",
                    {
                        "controller": v.text(
                            attr(signal, "trafficSignalControllerRef")
                        ),
                        "signal_phase": v.text(attr(signal, "phase")),
                    },
                    [],
                )
            raise Unsupported(f"a {signal_kind or 'missing'} traffic signal action")
        if kind == "EnvironmentAction":
            raise Unsupported("an environment action (ssv2 does not simulate weather)")
        if kind == "ParameterAction":
            raise Unsupported("a parameter modified during the run")
        raise Unsupported(f"a {kind or 'missing'} global action")

    # ---------------------------------------------------------- conditions

    def _trigger(self, trigger: Optional[Node], path: str) -> _Trigger:
        """The trigger as one condition: ``None`` for none (it holds at once),
        ``_NEVER`` when none of its groups can be said."""
        if trigger is None:
            return None
        groups_ = children(trigger, "ConditionGroup")
        if not groups_:
            return None
        groups = []
        for g, group in enumerate(groups_):
            try:
                conditions = [
                    self._condition(
                        c,
                        f"{path}/ConditionGroup[{g}]/Condition[{attr(c, 'name') or ''}]",
                    )
                    for c in children(group, "Condition")
                ]
            except Unsupported as why:
                self.error(
                    f"{path}/ConditionGroup[{g}]", f"condition group left out: {why}"
                )
                continue
            if not conditions:
                continue
            groups.append(
                conditions[0] if len(conditions) == 1 else _node("all", conditions)
            )
        if not groups:
            return _NEVER
        return groups[0] if len(groups) == 1 else _node("any", groups)

    def _condition(self, condition: Node, path: str) -> "ConditionNode":
        v = self.values
        delay = v.number(attr(condition, "delay", "0"))
        edge = self._safe_text(attr(condition, "conditionEdge")) or "none"
        if edge not in ("none", "rising", "falling", "risingOrFalling", "sticky"):
            raise Unsupported(f"a condition on its {edge} edge")
        by_entity = child(condition, "ByEntityCondition")
        if by_entity is not None:
            triggering = child(by_entity, "TriggeringEntities")
            entities = [
                v.text(attr(e, "entityRef")) for e in children(triggering, "EntityRef")
            ]
            kind, body = choice(child(by_entity, "EntityCondition"))
            nodes = [
                self._entity_condition(kind, body, e, path, triggering=entities)
                for e in entities
            ]
            if not nodes:
                raise Unsupported("an entity condition with no entity")
            rule = self._safe_text(attr(triggering, "triggeringEntitiesRule")) or "any"
            node = (
                nodes[0]
                if len(nodes) == 1
                else _node("all" if rule == "all" else "any", nodes)
            )
        else:
            kind, body = choice(child(condition, "ByValueCondition"))
            node = self._value_condition(kind, body, path)
        if delay:
            node = self._delayed(node, delay, path)
        if edge == "sticky":
            node = _node("sticky", [node])
        elif edge != "none":
            node = _on_edge(node, edge)
        return node

    def _delayed(
        self, node: "ConditionNode", delay: float, path: str
    ) -> "ConditionNode":
        """*node* as ssv2 reads it *delay* seconds late.

        On elapsed time that is exact: the threshold moves by the delay.
        Otherwise ``persistent``: the condition has held for the delay -- the
        same for one that stays true once true."""
        if node.type == "elapsed_time" and str(node.params.get("rule", "")).startswith(
            "greater"
        ):
            node.params["duration_seconds"] = shifted(
                node.params["duration_seconds"], delay
            )
            return node
        self.warn(
            path,
            f"delayed {delay:g} s: read as having held for {delay:g} s, which is the "
            "same only for a condition that stays true once true",
        )
        return _node("persistent", [node], duration=delay)

    def _rule(
        self, rule: Optional[str], build: Callable[[str], "ConditionNode"]
    ) -> "ConditionNode":
        name = self.values.text(rule)
        if name == "notEqualTo":
            return _node("not", [build("equal_to")], holds_when_pending=True)
        if name not in _RULES:
            raise Unsupported(f"the rule {name!r}")
        return build(_RULES[name])

    def _done(self, element_type: str, element: str) -> list["ConditionNode"]:
        """When the no-op checks in storyboard element *element* are done
        (:meth:`_no_op_event`): this pass's, else what the pass before
        learned (a condition may name an element the storyboard comes to
        later)."""
        for tables in (self.element_done, self._learned_done):
            table = tables.get(element_type, {})
            for name in (element, element.rsplit("::", 1)[-1]):
                found = table.get(name)
                if found:
                    self._reads.add(("check", element_type, name))
                    return found
        return []

    def _element_state(self, action_id: str, state: str) -> "ConditionNode":
        """Action *action_id* in *state*, as ssv2 holds it: a SpeedAction
        ramping to an absolute target is complete from when its actor first
        reaches that speed after it started (:meth:`_speed_end`) -- within
        the framework's own band for a speed reached (``set_speed``'s)."""
        # One made in this pass is as this pass made it; one the storyboard
        # comes to later, as the pass before did.
        end = (
            self._speed_ends.get(action_id)
            if action_id in self._used_action_ids
            else self._learned_speed_ends.get(action_id)
        )
        if state != "completeState" or end is None:
            return _node("action_state", action=action_id, state=state)
        actor, target = end
        if isinstance(target, float):
            band = _arrival_band(target)
            low: Any = target - band
            high: Any = target + band
        else:
            inner = target[2:-1]
            band_text = (
                f"max({_ARRIVAL_MIN_MPS:.6g}, {_ARRIVAL_FRACTION:g} * abs({inner}))"
            )
            low = f"${{({inner}) - {band_text}}}"
            high = f"${{({inner}) + {band_text}}}"
        return _node(
            "sticky",
            [
                _node(
                    "all",
                    [
                        _node(
                            "not",
                            [
                                _node(
                                    "action_state",
                                    action=action_id,
                                    state="standbyState",
                                )
                            ],
                            holds_when_pending=True,
                        ),
                        _node(
                            "speed",
                            entity=actor,
                            rule="greater_than_or_equal",
                            value=low,
                            direction="MAGNITUDE",
                        ),
                        _node(
                            "speed",
                            entity=actor,
                            rule="less_than_or_equal",
                            value=high,
                            direction="MAGNITUDE",
                        ),
                    ],
                )
            ],
        )

    def _value_condition(self, kind: str, body: Node, path: str) -> "ConditionNode":
        v = self.values
        if kind == "SimulationTimeCondition":
            return self._rule(
                attr(body, "rule"),
                lambda r: _node(
                    "elapsed_time",
                    rule=r,
                    duration_seconds=v.quantity(attr(body, "value")),
                ),
            )
        if kind == "StoryboardElementStateCondition":
            element = v.text(attr(body, "storyboardElementRef"))
            element_type = v.text(attr(body, "storyboardElementType"))
            state = v.text(attr(body, "state"))
            if state not in _ELEMENT_STATES:
                raise Unsupported(f"the storyboard element state {state!r}")
            learned_actions, learned_events = self._learned
            table = {
                "action": learned_actions,
                "event": learned_events,
                **self._learned_elements,
            }.get(element_type)
            if table is None:
                raise Unsupported(f"the state of a {element_type}")
            ids = table.get(element) or table.get(element.rsplit("::", 1)[-1])
            done = self._done(element_type, element)
            if not ids and not done:
                raise Unsupported(
                    f"the state of {element_type} {element!r}, which the document has no action for"
                )
            if done and state not in _DONE_STATES:
                raise Unsupported(
                    f"the {state} of {element_type} {element!r}, a check that runs no command"
                )
            if any(_depth(d) > _deepest() for d in done):
                raise Unsupported(
                    f"the state of {element_type} {element!r}, a check whose trigger "
                    f"nests more than {_deepest()} conditions deep"
                )
            nodes = [self._element_state(i, state) for i in ids or []]
            nodes += done
            return nodes[0] if len(nodes) == 1 else _node("all", nodes)
        if kind == "TrafficSignalCondition":
            colour = _signal_colour(v.text(attr(body, "state"))).capitalize()
            nodes = [
                _node(
                    "traffic_signal",
                    lanelet2_regulatory_element_id=element,
                    state=colour,
                )
                for element in self.geometry.signal_elements(
                    int(v.number(attr(body, "name")))
                )
            ]
            return nodes[0] if len(nodes) == 1 else _node("all", nodes)
        if kind == "TrafficSignalControllerCondition":
            return _node(
                "traffic_signal_controller",
                controller=v.text(attr(body, "trafficSignalControllerRef")),
                signal_phase=v.text(attr(body, "phase")),
            )
        if kind == "ParameterCondition":
            return self._parameter_condition(body, path)
        if kind == "UserDefinedValueCondition":
            return self._user_defined_value(body, path)
        raise Unsupported(f"a {kind or 'missing'} condition")

    def _commanded_speeds(self) -> set[float]:
        """Every absolute speed (m/s) a SpeedAction of the scenario sets,
        that can be read as a number."""
        if self._commanded is None:
            self._commanded = set()
            for target in _walk(self.root, "AbsoluteTargetSpeed"):
                try:
                    self._commanded.add(
                        round(self.values.number(attr(target, "value")), 6)
                    )
                except Unsupported:
                    continue
        return self._commanded

    def _speed_threshold(self, body: Node, path: str) -> Any:
        """The threshold of a SpeedCondition.  ssv2 holds a commanded speed
        exactly; a driven vehicle only comes within set_speed's arrival band
        of it.  A strict threshold at a speed the scenario commands --
        "faster than the 10 m/s it is told to keep" -- moves out by that
        band, so the vehicle holding its speed does not cross it."""
        v = self.values
        value = v.quantity(attr(body, "value"))
        rule = v.text(attr(body, "rule"))
        if isinstance(value, str) or rule not in (
            "greaterThan",
            "greaterOrEqual",
            "lessThan",
            "lessOrEqual",
        ):
            return value
        if round(float(value), 6) not in self._commanded_speeds():
            return value
        band = _arrival_band(float(value))
        moved = float(value) + (band if rule.startswith("greater") else -band)
        self.info(
            path,
            f"{rule} {float(value):g} m/s, a speed the scenario commands, read as"
            f" {rule} {moved:.3f} m/s: a driven vehicle holds a speed within"
            f" {band:.3f} m/s, where ssv2 holds it exactly",
        )
        return moved

    def _user_defined_value(self, body: Node, path: str) -> "ConditionNode":
        """The values ssv2's interpreter computes itself, where the document
        has a condition that reads the same."""
        v = self.values
        name = (v.text(attr(body, "name")) or "").strip()
        call = re.fullmatch(r"RelativeHeadingCondition\((.*)\)", name)
        if call:
            args = [a.strip() for a in call.group(1).split(",")]
            if len(args) not in (1, 3):
                raise Unsupported(f"the user-defined value {name!r}")
            entity = self._entity_id(args[0])
            where: dict[str, Any] = {}
            if len(args) == 3:
                # ssv2 reads them as a LanePosition: lane id (a lanelet), s.
                where = {
                    "lanelet_id": int(v.number(args[1])),
                    "s": v.number(args[2]),
                }
            return self._rule(
                attr(body, "rule"),
                lambda r: _node(
                    "relative_heading",
                    entity=entity,
                    rule=r,
                    value=v.quantity(attr(body, "value")),
                    **where,
                ),
            )
        state = re.fullmatch(r"([^.]+)\.currentMinimumRiskManeuverState\.state", name)
        if state and state.group(1) not in self._autoware_driven:
            # A minimum risk maneuver is Autoware's: an ego the document does
            # not drive by Autoware never starts one, and stays NORMAL.
            self._entity_id(state.group(1))
            normal = (v.text(attr(body, "value")) or "") == "NORMAL"
            rule = v.text(attr(body, "rule"))
            if rule in ("equalTo", "notEqualTo"):
                holds = normal == (rule == "equalTo")
                self.info(
                    path,
                    f"{name} is NORMAL: {state.group(1)} is not driven by Autoware,"
                    " which alone starts a minimum risk maneuver",
                )
                return _always(holds)
        if name.startswith(_CONTROL_EVALUATOR_METRICS):
            return self._control_evaluator_metric(
                name[len(_CONTROL_EVALUATOR_METRICS) :], body, path
            )
        indicators = re.fullmatch(r"(.+)\.currentTurnIndicatorsState", name)
        if indicators:
            # Autoware's TurnIndicatorsReport: what the vehicle shows, as the
            # framework's turn_indicator condition reads it, a driver
            # policy's command included.
            shows = _TURN_INDICATORS.get((v.text(attr(body, "value")) or "").strip())
            rule = v.text(attr(body, "rule"))
            if shows is None or rule not in ("equalTo", "notEqualTo"):
                raise Unsupported(f"the user-defined value {name!r}")
            shown = _node(
                "turn_indicator",
                entity=self._entity_id(indicators.group(1)),
                state=shows,
            )
            return shown if rule == "equalTo" else _node("not", [shown])
        raise Unsupported(f"the user-defined value {name!r}")

    def _control_evaluator_metric(
        self, metric: str, body: Node, path: str
    ) -> "ConditionNode":
        """A metric of Autoware's control_evaluator the document measures
        itself: the distance from the ego's body to the nearest uncrossable
        boundary on its left or right, as an area_distance condition to the
        road borders on that side, in plan, by the same rule and value.
        Autoware reads it from the footprint its vehicle_info gives; the
        condition from the ego's bounding box.

        Raises:
            Unsupported: Any other metric, or no ego to measure.
        """
        v = self.values
        side = _UNCROSSABLE_BOUNDARY_SIDES.get(metric)
        if side is None:
            raise Unsupported(f"the control_evaluator metric {metric!r}")
        ego = self._ego_id()
        if ego is None:
            raise Unsupported(f"the control_evaluator metric {metric!r} with no ego")
        rule = v.text(attr(body, "rule"))
        if rule in _HOLDS_NEAR_RULES:
            # Read, not pinned: a sweep over it is still one.
            try:
                value = float(v.read(attr(body, "value")).value)
            except (Unsupported, TypeError, ValueError):
                value = math.inf
            if not value < _LEAST_SEARCH_DISTANCE_M:
                self.warn(
                    path,
                    f"{metric} {rule} {attr(body, 'value')}: Autoware reads at "
                    "most its search distance (its largest footprint offset "
                    "plus 5 m), so this may hold there for a boundary beyond "
                    "it, or none, that the document measures as far as it is",
                )
        if rule in _HOLDS_FAR_RULES:
            self.warn(
                path,
                f"{metric} {rule}: Autoware reads its search distance (its "
                "largest footprint offset plus 5 m) where no uncrossable "
                "boundary is in reach, which this rule holds at; "
                "the document measures to the nearest road border on that "
                "side however far, and with none there it does not hold",
            )
        return self._rule(
            attr(body, "rule"),
            lambda r: _node(
                "area_distance",
                entity=ego,
                ground="LINESTRING",
                attributes=UNCROSSABLE_BOUNDARY_ATTRIBUTES,
                side=side,
                # control_evaluator measures in plan, without heights: a
                # border on a road above or below is as near as in plan.
                levels="plan",
                rule=r,
                distance=v.quantity(attr(body, "value")),
            ),
        )

    def _entity_at(self, position: Optional[Node]) -> Optional[str]:
        """The document id of the entity *position* is exactly at, if it is
        one (a relative position with no offset)."""
        kind, body = choice(position)
        offsets = {
            "RelativeWorldPosition": ("dx", "dy", "dz"),
            "RelativeObjectPosition": ("dx", "dy", "dz"),
            "RelativeLanePosition": ("dLane", "ds", "offset"),
        }.get(kind)
        if offsets is None:
            return None
        try:
            if any(self.values.number(attr(body, k, "0")) != 0 for k in offsets):
                return None
            return self._entity_id(attr(body, "entityRef"), props=True)
        except Unsupported:
            return None

    def _measure(self, coordinate_system: Optional[str]) -> str:
        system = self._safe_text(coordinate_system) or "entity"
        return "lane" if system in ("lane", "road", "trajectory") else "entity"

    def _entity_condition(
        self,
        kind: str,
        body: Node,
        entity: str,
        path: str,
        *,
        triggering: Sequence[str] = (),
    ) -> "ConditionNode":
        v = self.values
        subject = self._entity_id(entity)
        other = self._entity_at(child(body, "Position"))
        if (
            kind in ("ReachPositionCondition", "DistanceCondition")
            and other is not None
        ):
            if kind == "ReachPositionCondition":
                return _node(
                    "entity_distance",
                    source=subject,
                    target=other,
                    rule="less_than",
                    distance=v.quantity(attr(body, "tolerance")),
                    measure="entity",
                    distance_type="EUCLIDEAN",
                )
            return self._relative_distance(body, subject, other, path)
        if kind == "ReachPositionCondition":
            place = self.place(child(body, "Position"), path, expr=True)
            # Off the centreline too: a straight-line distance to the point,
            # as ssv2 measures it, whatever lanelet the entity is matched to
            # there (beside a shoulder, say).
            reach: dict[str, Any] = {
                "entity": subject,
                "lanelet_id": place.lanelet_id,
                "s": place.s,
            }
            if place.t:
                reach["t"] = place.t
            reach["rule"] = "less_than"
            reach["distance"] = v.quantity(attr(body, "tolerance"))
            return _node("distance", **reach)
        if kind == "DistanceCondition":
            place = self.place(child(body, "Position"), path, expr=True)
            component: dict[str, Any] = {}
            along = self._safe_text(attr(body, "relativeDistanceType"))
            if place.t:
                # To that point, off its lane's centre.
                component["t"] = place.t
            if (self._safe_text(attr(body, "freespace")) or "false") == "true":
                # From the entity's bounding box, as ssv2 measures free space.
                component["edge_to_edge"] = True
                if self._measure(
                    attr(body, "coordinateSystem")
                ) != "lane" and along in (
                    "longitudinal",
                    "lateral",
                ):
                    self.warn(
                        path,
                        f"a free-space {along} distance to a position in the "
                        "entity's frame is measured as the straight line from "
                        "its bounding box",
                    )
            if self._measure(attr(body, "coordinateSystem")) == "lane" and along in (
                "longitudinal",
                "lateral",
            ):
                # ssv2 reads the lane position of the place relative to the
                # entity's: along the lane it is signed, ahead positive and
                # negative once past (a "> 0" is "not there yet").
                component.update(
                    {"distance_type": "LONGITUDINAL", "signed": True}
                    if along == "longitudinal"
                    else {"distance_type": "LATERAL"}
                )
            return self._rule(
                attr(body, "rule"),
                lambda r: _node(
                    "distance",
                    entity=subject,
                    lanelet_id=place.lanelet_id,
                    s=place.s,
                    rule=r,
                    distance=v.quantity(attr(body, "value")),
                    **component,
                ),
            )
        if kind == "RelativeDistanceCondition":
            return self._relative_distance(
                body,
                subject,
                self._entity_id(attr(body, "entityRef"), props=True),
                path,
            )
        if kind == "SpeedCondition":
            direction = self._safe_text(attr(body, "direction"))
            value = self._speed_threshold(body, path)
            return self._rule(
                attr(body, "rule"),
                lambda r: _node(
                    "speed",
                    entity=subject,
                    rule=r,
                    value=value,
                    direction=direction.upper() if direction else "MAGNITUDE",
                ),
            )
        if kind == "RelativeSpeedCondition":
            direction = self._safe_text(attr(body, "direction"))
            return self._rule(
                attr(body, "rule"),
                lambda r: _node(
                    "relative_speed",
                    entity=subject,
                    reference=self._entity_id(attr(body, "entityRef")),
                    rule=r,
                    value=v.quantity(attr(body, "value")),
                    direction=direction.upper() if direction else "MAGNITUDE",
                ),
            )
        if kind == "AccelerationCondition":
            # With no direction ssv2 reads the signed acceleration along the
            # entity's heading (its accel.linear.x): the longitudinal one.
            direction = self._safe_text(attr(body, "direction")) or "longitudinal"
            return self._rule(
                attr(body, "rule"),
                lambda r: _node(
                    "acceleration",
                    entity=subject,
                    rule=r,
                    value=v.quantity(attr(body, "value")),
                    direction=direction.upper(),
                ),
            )
        if kind == "RelativeClearanceCondition":
            return self._relative_clearance(
                body, subject, {self._entity_id(e) for e in triggering} | {subject}
            )
        if kind == "StandStillCondition":
            return _node(
                "standstill",
                entity=subject,
                duration=v.quantity(attr(body, "duration")),
            )
        if kind == "CollisionCondition":
            target = child(body, "EntityRef")
            if target is not None:
                return _node(
                    "collision",
                    target=self._entity_id(attr(target, "entityRef"), props=True),
                )
            by_type = self._safe_text(attr(child(body, "ByType"), "type"))
            target_type = _COLLISION_TYPES.get(by_type or "")
            if target_type is None:
                raise Unsupported(f"a collision with any {by_type}")
            if subject != self._ego_id():
                raise Unsupported(
                    "a collision of an entity other than the ego, by type"
                )
            return _node("collision", target_type=target_type)
        if kind == "TimeHeadwayCondition":
            return self._rule(
                attr(body, "rule"),
                lambda r: _node(
                    "time_headway",
                    entity=subject,
                    target=self._entity_id(attr(body, "entityRef")),
                    rule=r,
                    seconds=v.quantity(attr(body, "value")),
                    measure=self._measure(attr(body, "coordinateSystem")),
                ),
            )
        if kind == "TimeToCollisionCondition":
            target_kind, target = choice(child(body, "TimeToCollisionConditionTarget"))
            freespace = (self._safe_text(attr(body, "freespace")) or "false") == "true"
            if target_kind == "EntityRef":
                return self._rule(
                    attr(body, "rule"),
                    lambda r: _node(
                        "ttc",
                        source=subject,
                        target=self._entity_id(attr(target, "entityRef")),
                        rule=r,
                        seconds=v.quantity(attr(body, "value")),
                        measure=self._measure(attr(body, "coordinateSystem")),
                        edge_to_edge=freespace,
                    ),
                )
            place = self.place(target, path)
            return self._rule(
                attr(body, "rule"),
                lambda r: _node(
                    "ttc_to_position",
                    entity=subject,
                    lanelet_id=place.lanelet_id,
                    s=float(place.s),
                    rule=r,
                    seconds=v.quantity(attr(body, "value")),
                    edge_to_edge=freespace,
                ),
            )
        raise Unsupported(f"a {kind or 'missing'} condition")

    def _relative_clearance(
        self, body: Node, subject: str, triggering: set[str]
    ) -> "ConditionNode":
        # ssv2 measures along the lanes, each entity from its reference point
        # or (freeSpace) between the boxes, signed the way the subject faces;
        # an entity no route reaches is clear.  Its oppositeLanes is read and
        # not used.  Without EntityRefs every entity but the triggering ones
        # (all of them, not only this one) must keep clear.
        if children(body, "RelativeLaneRange"):
            raise Unsupported("a RelativeClearanceCondition with a RelativeLaneRange")
        refs = [attr(r, "entityRef") for r in children(body, "EntityRef")]
        if refs:
            targets = [self._entity_id(r, props=True) for r in refs]
        else:
            targets = [e.id for e in self.entities.values() if e.id not in triggering]
        targets = [t for t in targets if t != subject]
        if not targets:
            # Nothing to keep clear of: it holds, as ssv2's check of every one
            # of none does.
            return _node("always_true")

        def bound(name: str) -> Any:
            # INF, written or a parameter's value, is all the way: no bound,
            # and no parameter of an infinite value.
            text = attr(body, name) or "0"
            if math.isinf(self.values.number(text)):
                return None
            return self.values.quantity(text)

        return _node(
            "relative_clearance",
            entity=subject,
            targets=targets,
            forward=bound("distanceForward"),
            backward=bound("distanceBackward"),
            free_space=(self._safe_text(attr(body, "freeSpace")) or "false") == "true",
        )

    def _relative_distance(
        self, body: Node, subject: str, target: str, path: str
    ) -> "ConditionNode":
        v = self.values
        type_text = (
            self._safe_text(attr(body, "relativeDistanceType")) or "euclidianDistance"
        )
        distance_type = _DISTANCE_TYPES.get(type_text)
        if distance_type is None:
            raise Unsupported(f"the relative distance type {type_text!r}")
        lane = self._measure(attr(body, "coordinateSystem")) == "lane"
        params: dict[str, Any] = {
            "source": subject,
            "target": target,
            "distance": v.quantity(attr(body, "value")),
            "measure": "lane" if lane else "entity",
            "edge_to_edge": (self._safe_text(attr(body, "freespace")) or "false")
            == "true",
        }
        routing = self._safe_text(attr(body, "routingAlgorithm")) or "undefined"
        if not lane:
            params["distance_type"] = distance_type
        elif distance_type == "LATERAL":
            # Across the triggering entity's lane (#4524), routed as the
            # longitudinal one is: by default without lane changes -- the
            # signed offset (the lane's left positive), and none to an
            # entity in a lane beside, for which ssv2 finds no route.
            params["distance_type"] = distance_type
            if routing == "undefined":
                params["signed"] = True
                params["in_its_lane"] = True
            else:
                self.warn(
                    path,
                    f"a distance across the lane routed {routing!r}: measured "
                    "unsigned, in the lane or a lane beside",
                )
        elif distance_type == "LONGITUDINAL":
            if routing == "undefined":
                # As ssv2 measures along the lane, routed without lane changes:
                # ahead of the subject positive, behind it negative, and no
                # distance to one in a lane beside.
                params["signed"] = True
                params["in_its_lane"] = True
            else:
                self.warn(
                    path,
                    f"a distance along the lane routed {routing!r}: measured "
                    "unsigned, whichever lane each is in",
                )
        return self._rule(
            attr(body, "rule"), lambda r: _node("entity_distance", rule=r, **params)
        )

    def _parameter_condition(self, body: Node, path: str) -> "ConditionNode":
        """A parameter used as a flag: set to one value, only by
        ``ParameterSetAction``s, and compared for equality with it.  Then it
        holds once any of the events that set it has fired -- exactly what
        ``any(sticky(trigger))`` says."""
        v = self.values
        name = attr(body, "parameterRef") or ""
        constant = self._constant_parameter_condition(body, path)
        if constant is not None:
            return constant
        if v.text(attr(body, "rule")) != "equalTo":
            raise Unsupported(f"a parameter condition on ${name} other than equal to")
        wanted = v.text(attr(body, "value")).lower()
        self._reads.add(("flag", name))
        sets = self._learned_sets.get(name)
        if sets is None:
            raise Unsupported(
                f"a parameter condition on ${name}, which is not set as a flag"
            )
        p = self.values.parameters.get(name)
        initial = (p.value if p else "").lower()
        set_values = {value for value, _ in sets}
        if len(set_values) != 1 or initial in set_values:
            raise Unsupported(
                f"a parameter condition on ${name}, which is set to more than one value"
            )
        if wanted not in set_values | {initial}:
            raise Unsupported(f"${name} == {wanted}, which it never is")
        if any(t is not None and _depth(t) > _deepest() for _, t in sets):
            raise Unsupported(
                f"a parameter condition on ${name}, whose setting event's trigger "
                f"nests more than {_deepest()} conditions deep"
            )
        nodes = [
            _node(
                "sticky",
                [t if t is not None else _node("always_true")],
            )
            for _, t in sets
        ]
        fired = nodes[0] if len(nodes) == 1 else _node("any", nodes)
        if wanted == initial:
            self.info(path, f"${name} == {wanted}: until an event that sets it fires")
            return _node("not", [fired], holds_when_pending=True)
        self.info(path, f"${name} == {wanted}: once an event that sets it has fired")
        return fired

    def _constant_parameter_condition(
        self, body: Node, path: str
    ) -> Optional["ConditionNode"]:
        """A parameter no action sets and no sweep varies, compared with a
        value: the comparison is decided before the run, true or false."""
        v = self.values
        name = attr(body, "parameterRef") or ""
        tail = name.rsplit("::", 1)[-1]
        if self._assigned_parameters is None:
            self._assigned_parameters = {
                ref.rsplit("::", 1)[-1]
                for kind in (
                    "ParameterAction",
                    "ParameterSetAction",
                    "ParameterModifyAction",
                )
                for action in _walk(self.root, kind)
                if (ref := attr(action, "parameterRef"))
            }
        if tail in self._assigned_parameters:
            return None
        try:
            parameter = v._lookup(name)
            actual = v.read(f"${name}")
            wanted = v.read(attr(body, "value"))
        except Unsupported:
            return None
        sources = {parameter.name} | actual.refs | wanted.refs
        if any((p := v.parameters.get(n)) is not None and p.varied for n in sources):
            return None
        rule = v.text(attr(body, "rule"))
        holds = _compare_constants(actual.value, rule, wanted.value)
        if holds is None:
            return None
        self.info(
            path,
            f"${name} {rule} {wanted.value}: {'always' if holds else 'never'} true, as"
            f" ${name} is {actual.value} throughout",
        )
        return _always(holds)


#: How far straight on a lane change's target is looked for, m.
_LANE_CHANGE_REACH_M = 300.0


def _place_reached(
    trigger: Optional["ConditionNode"], entity_id: Optional[str]
) -> Optional[tuple[int, float]]:
    """``(lanelet_id, s)`` of a place on its lane *entity_id* reaches as
    *trigger* fires -- a ``distance`` to it, alone, in an ``all`` or held by
    a ``sticky`` -- or ``None``."""
    if trigger is None or entity_id is None:
        return None
    if trigger.type == "distance":
        p = trigger.params
        if p.get("entity") == entity_id and isinstance(p.get("lanelet_id"), int):
            s = p.get("s", 0.0)
            return int(p["lanelet_id"]), float(s) if isinstance(
                s, (int, float)
            ) else 0.0
        return None
    if trigger.type in ("all", "sticky"):
        for each in trigger.children:
            found = _place_reached(each, entity_id)
            if found is not None:
                return found
    return None


def _side_of(graph: Any, lanelet: Any, target: int) -> Optional[str]:
    """``left`` or ``right``: the side of *lanelet* lanelet *target* is
    beside, lane changes allowed or not (:func:`~..lanelet_junction.neighbour`);
    ``None`` beside neither."""
    for side in ("left", "right"):
        beside = neighbour(graph, lanelet, side == "left")
        if beside is not None and beside.id == target:
            return side
    return None


def _always(holds: bool) -> "ConditionNode":
    """A condition that always holds, or never does."""
    if holds:
        return _node("always_true")
    return _node("not", [_node("always_true")], holds_when_pending=True)


def _compare_constants(actual: Any, rule: Optional[str], wanted: Any) -> Optional[bool]:
    """``actual <rule> wanted`` as ssv2 compares two values, or ``None``
    for a rule or values it does not compare."""

    def number(x: Any) -> Optional[float]:
        try:
            return float(x)
        except (TypeError, ValueError):
            text = str(x).strip().lower()
            return {"true": 1.0, "false": 0.0}.get(text)

    a, b = number(actual), number(wanted)
    if a is None or b is None:
        if rule == "equalTo":
            return str(actual) == str(wanted)
        if rule == "notEqualTo":
            return str(actual) != str(wanted)
        return None
    close = math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
    return {
        "equalTo": close,
        "notEqualTo": not close,
        "lessThan": a < b and not close,
        "lessOrEqual": a < b or close,
        "greaterThan": a > b and not close,
        "greaterOrEqual": a > b or close,
    }.get(rule or "")


# ---------------------------------------------------------------- helpers


def _walk(node: Any, name: str) -> list[Node]:
    """Every element *name* anywhere under *node*."""
    found: list[Node] = []

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            for key, sub in value.items():
                if key == name:
                    for each in sub if isinstance(sub, list) else [sub]:
                        if isinstance(each, dict):
                            found.append(each)
                visit(sub)
        elif isinstance(value, list):
            for sub in value:
                visit(sub)

    visit(node)
    return found


def _depth(node: "ConditionNode") -> int:
    """How many conditions deep *node* nests (itself one), each node it
    shares measured once (:func:`_simplify`)."""
    depths: dict[int, int] = {}
    stack = [(node, False)]
    while stack:
        each, visited = stack.pop()
        if id(each) in depths:
            continue
        if visited:
            depths[id(each)] = 1 + max(
                (depths[id(c)] for c in each.children), default=0
            )
            continue
        stack.append((each, True))
        stack.extend((c, False) for c in each.children if id(c) not in depths)
    return depths[id(node)]


def _size(node: "ConditionNode") -> int:
    """How many conditions *node* is written out as (itself one): a node it
    shares counted each time it is written, as the document's dump copies it
    (:meth:`_Translation.document`), each counted once here (:func:`_depth`)."""
    sizes: dict[int, int] = {}
    stack = [(node, False)]
    while stack:
        each, visited = stack.pop()
        if id(each) in sizes:
            continue
        if visited:
            sizes[id(each)] = 1 + sum(sizes[id(c)] for c in each.children)
            continue
        stack.append((each, True))
        stack.extend((c, False) for c in each.children if id(c) not in sizes)
    return sizes[id(node)]


#: The most conditions a trigger may be written out as (:func:`_size`).  A
#: trigger shares the conditions it repeats (:func:`_simplify`), but the
#: document writes each out wherever it is, so an edge, or two conditions on
#: one check, makes a chain's trigger twice as large or more a link, well
#: within the depth guard (:func:`_deepest`): a storyboard's trigger of 22.5
#: million conditions ran out of memory when written (#4702).  Converting
#: and dumping a document takes some 0.17 ms and 5.7 KB a condition (0.4 ms
#: on a loaded machine): a trigger of 196 000 conditions took 33 s and
#: 1.1 GB (14 s and 0.6 GB to convert).  The tests' storyboards write at
#: most 9, and a chain of checks each on the next's rising edge 196 603 at
#: 14 links, the longest this keeps.  Past this a
#: trigger is left out, said in a second rather than after minutes of
#: writing.  It is checked where a trigger is written
#: (:meth:`_Translation._add`, an ``exitSuccess`` or ``exitFailure``, the
#: storyboard's stop trigger), not where a check or a flag is waited on:
#: what waits on it may not write it out at all (simplified away, or cut by
#: the depth guard further on).
_LARGEST = 200_000

#: The most conditions the triggers of a document may be written out as
#: together (:meth:`_Translation._over_budget`): each under
#: :data:`_LARGEST`, nine triggers of 196 000 conditions ran out of memory
#: all the same (#4702).  This many take some 2.9 GB and 85 s to convert and
#: dump, as one trigger at the 500 000 :data:`_LARGEST` was before; a
#: trigger that would bring the document past it is left out.  The passes
#: write their triggers in full (shared, so the same conditions, not copies
#: of them): only the document is written out.
_LARGEST_DOCUMENT = 500_000


def _with_ids(keys: tuple[Any, ...]) -> tuple[Any, ...]:
    """What a pass learned (:meth:`_Translation._storyboard`'s keys) without
    the actions, events and elements that became no action: one that is not
    there is read the same way."""
    (actions, events), elements, *rest = keys

    def named(table: dict[str, list[str]]) -> dict[str, list[str]]:
        return {name: ids for name, ids in table.items() if ids}

    return (
        (named(actions), named(events)),
        {kind: named(table) for kind, table in elements.items()},
        *rest,
    )


def _too_large(written: int) -> str:
    return f"written out as {_conditions(written)}, more than {_LARGEST}"


def _conditions(count: int) -> str:
    """*count* conditions, in words: ``1 condition``, ``2045 conditions``."""
    return f"{count} condition" if count == 1 else f"{count} conditions"


#: The least :func:`_deepest` is, however low the recursion limit: a check
#: or a flag on a condition, with its act's latch and an edge.
_DEEPEST_FLOOR = 8


def _deepest() -> int:
    """How deep a check's or a flag's trigger may nest to be waited on: a
    chain of checks or flags, each waiting on the one before, nests its
    triggers deeper a link (two levels, simplified: :func:`_simplify`), and copying or writing
    a condition recurses once a level, several frames each.  Deeper than
    this and the conversion would run out of stack (``RecursionError``);
    the condition group is left out instead.  121 at Python's default
    limit of 1000, which 58 links of checks reach; never less than
    :data:`_DEEPEST_FLOOR`, which a recursion limit below 206 would make it
    (zero at 150, and less below)."""
    return max(_DEEPEST_FLOOR, (sys.getrecursionlimit() - 150) // 7)


def _shape(node: "ConditionNode", shapes: dict[int, int], known: dict[str, int]) -> int:
    """What *node* is without its conditions' ids, as a number: two
    conditions have the same one exactly when they dump the same (in JSON,
    but for the ids).  *known* numbers each shape met, *shapes* each node
    met (by node), so that a node shared is read once where a dump would
    write it out at each place (:func:`_simplify`)."""
    stack = [(node, False)]
    while stack:
        each, visited = stack.pop()
        if id(each) in shapes:
            continue
        if not visited:
            stack.append((each, True))
            stack.extend((c, False) for c in each.children if id(c) not in shapes)
            continue
        own = each.model_dump(mode="json", exclude={"id", "children"})
        text = json.dumps(
            [
                {k: _without_condition_ids(v, inside=True) for k, v in own.items()},
                [shapes[id(c)] for c in each.children],
            ],
            sort_keys=True,
            separators=(",", ":"),
        )
        shapes[id(each)] = known.setdefault(text, len(known))
    return shapes[id(node)]


def _without_condition_ids(value: Any, inside: bool = False) -> Any:
    """*value* (a dumped document) with no condition node's ``id``."""
    if isinstance(value, dict):
        is_condition = inside and "type" in value and "children" in value
        out = {}
        for key, sub in value.items():
            if key == "id" and is_condition:
                continue
            out[key] = _without_condition_ids(
                sub,
                inside
                or key
                in (
                    "trigger",
                    "assertions",
                    "condition",
                    "advance_conditions",
                    "where",
                ),
            )
        return out
    if isinstance(value, list):
        return [_without_condition_ids(v, inside) for v in value]
    return value


def _parameter_set(
    global_action: Optional[Node],
) -> Optional[tuple[str, Optional[str]]]:
    """``(parameter, value)`` of a ParameterSetAction (1.0's
    ``ParameterAction/SetAction`` or 1.1's ``ParameterSetAction``)."""
    action = child(global_action, "ParameterAction")
    if action is not None and child(action, "SetAction") is not None:
        return attr(action, "parameterRef") or "", attr(
            child(action, "SetAction"), "value"
        )
    action = child(global_action, "ParameterSetAction")
    if action is not None:
        return attr(action, "parameterRef") or "", attr(action, "value")
    return None


def _absolute_speed(action: Node) -> Optional[str]:
    for speed in _walk(action, "SpeedAction"):
        kind, target = choice(child(speed, "SpeedActionTarget"))
        if kind == "AbsoluteTargetSpeed":
            return attr(target, "value")
    return None


# ---------------------------------------------------------------- the entry point


def _catalogs(
    root: Node,
    source: SourceScenario,
    packages: Packages,
    extra: Iterable[Union[str, Path]],
    said: list[Diagnostic],
) -> Catalogs:
    catalogs = Catalogs()
    for path in extra:
        catalogs.add_file(Path(path))
    base = source.path.parent if source.path else None
    for location in (child(root, "CatalogLocations") or {}).values():
        for loc in location if isinstance(location, list) else [location]:
            directory = (
                attr(child(loc, "Directory"), "path") if isinstance(loc, dict) else None
            )
            if not directory:
                continue
            resolved, missing = packages.resolve(directory, base)
            if resolved is None:
                if not catalogs.entries:
                    said.append(
                        Diagnostic(
                            "warning",
                            "CatalogLocations",
                            f"{directory}: the package {', '.join(missing)} is not found "
                            "(give its share directory, or the catalog files)",
                        )
                    )
                continue
            catalogs.add_directory(resolved)
    return catalogs


def _pack_map_name(directory: Union[str, Path]) -> Optional[str]:
    """The CARLA world a map folder in a content pack is of
    (:func:`~..maps.pack_reference.pack_map_name`), or ``None``."""
    from ..maps.pack_reference import pack_map_name  # noqa: PLC0415

    return pack_map_name(directory)


def map_from_logic_file(
    root: Node, packages: Packages, base: Optional[Path]
) -> Optional[MapFiles]:
    """The map files the scenario's ``RoadNetwork/LogicFile`` names, when its
    directory is on this machine: ``lanelet2_map.osm`` and an OpenDRIVE file
    beside it."""
    logic = attr(child(child(root, "RoadNetwork"), "LogicFile"), "filepath")
    if not logic:
        return None
    resolved, _ = packages.resolve(logic, base)
    if resolved is None:
        return None
    directory = resolved if resolved.is_dir() else resolved.parent
    osm = resolved if resolved.suffix == ".osm" else directory / "lanelet2_map.osm"
    if not osm.is_file():
        return None
    xodrs = sorted(directory.glob("*.xodr"))
    return MapFiles(lanelet2=str(osm), xodr=str(xodrs[0]) if xodrs else None)


def convert_source(
    source: SourceScenario,
    *,
    map_files: Optional[MapFiles] = None,
    packages: Optional[Packages] = None,
    catalog_files: Sequence[Union[str, Path]] = (),
    expand: Optional[bool] = None,
    loaded_map: Optional[LoadedMap] = None,
    **options: Any,
) -> list[Conversion]:
    """Convert a scenario read with :func:`~.tree.read_file` /
    :func:`~.tree.read_text`; one :class:`Conversion` per document.

    The scenario's variations become the document's sweep where the document
    can carry them, else one document per case; *expand* ``True`` asks for one
    document per case whatever they are, ``False`` for one document (the
    first case where they cannot be swept).

    Options: ``scenario_id``, ``title``, ``timeout`` (s), ``ego_driver``
    (``autoware`` / ``autopilot``: who drives the ego, by default Autoware
    where the scenario's ego is Autoware's), ``vehicle_type`` /
    ``pedestrian_type`` / ``prop_type`` (every non-ego vehicle's /
    pedestrian's / prop's blueprint; a vehicle with a size is ``auto`` by
    default), ``vehicle_info`` (an Autoware ``vehicle_info.param.yaml``, or
    its parameters: how an Autoware-driven ego turns, in place of the
    scenario's axles).

    *loaded_map* is the Lanelet2 map of *map_files* already read, to convert
    on without reading it again (:class:`LoadedMap`); by default the map is
    read when first needed, shared with the rest of the process.
    """
    packages = packages or Packages()
    said: list[Diagnostic] = []
    files = (
        map_files
        or map_from_logic_file(
            source.root, packages, source.path.parent if source.path else None
        )
        or MapFiles()
    )
    geometry = _Geometry(files, loaded_map)
    catalogs = _catalogs(source.root, source, packages, catalog_files, said)

    def one(
        root: Node, variations: Sequence[Axis], case: dict[str, str]
    ) -> tuple[Conversion, dict[str, list[str]]]:
        t = _Translation(
            root,
            source=source,
            geometry=geometry,
            catalogs=catalogs,
            packages=packages,
            options=options,
            variations=variations,
        )
        document = t.document()
        diagnostics = list(said) + t.diagnostics
        from ..authoring.validator import validate_document  # noqa: PLC0415

        for issue in validate_document(document).issues:
            diagnostics.append(
                Diagnostic(
                    "error" if issue.severity == "error" else "warning",
                    f"document/{issue.path}",
                    issue.message,
                )
            )
        return Conversion(document, diagnostics, case), t.values.pinned

    axes = source.axes
    sweepable = all(
        len(a.names) == 1 and all(_is_float(row[0]) for row in a.rows) for a in axes
    )
    if axes and expand is not True and sweepable:
        # Modifiers substituted only where they are not read as parameters.
        conversion, pinned = one(_modifiers_as_parameters(source, axes), axes, {})
        if not pinned:
            return [conversion]
        if expand is False:
            for name, uses in pinned.items():
                conversion.diagnostics.append(
                    Diagnostic(
                        "warning",
                        "variations",
                        f"{name} is swept, but {', '.join(sorted(set(uses)))} reading it is not",
                    )
                )
            return [conversion]
        said.append(
            Diagnostic(
                "info",
                "variations",
                f"{', '.join(sorted(pinned))} is read where the document writes no "
                "expression: one document per case",
            )
        )
    if not axes:
        return [one(source.root, (), {})[0]]
    all_cases = cases(axes)
    if expand is False:
        all_cases = all_cases[:1]
    out = []
    for index, (modifiers, parameters) in enumerate(all_cases):
        root = source.case(modifiers, parameters)
        conversion, _ = one(root, (), {**modifiers, **parameters})
        if len(all_cases) > 1:
            conversion.document.id = f"{conversion.document.id}_{index}"
            conversion.document.title = f"{conversion.document.title} [{index}]"
        out.append(conversion)
    return out


def _is_float(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _modifiers_as_parameters(source: SourceScenario, axes: Sequence[Axis]) -> Node:
    """The scenario with each modifier name standing alone in a value made a
    reference to the parameter of that name (which :class:`_Translation`
    declares from the axes), and substituted with its first value wherever it
    is part of a longer text."""
    names = [n for a in axes if a.binding == "modifier" for n in a.names]
    first = {
        n: a.rows[0][a.names.index(n)]
        for a in axes
        if a.binding == "modifier"
        for n in a.names
    }
    if not names:
        return source.root
    order = sorted(names, key=len, reverse=True)

    def walk(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: walk(x) for k, x in value.items()}
        if isinstance(value, list):
            return [walk(x) for x in value]
        if isinstance(value, str):
            stripped = value.strip()
            if stripped in first:
                return f"${stripped}"
            for name in order:
                if name in value:
                    # Inside an expression the modifier is the parameter.
                    if stripped.startswith("${"):
                        value = re.sub(
                            rf"(?<![$\w]){re.escape(name)}(?!\w)", f"${name}", value
                        )
                    else:
                        value = value.replace(name, first[name])
            return value
        return value

    return walk(source.root)


def convert(
    path: Union[str, Path],
    **kwargs: Any,
) -> list[Conversion]:
    """Convert the scenario file at *path* (TIER IV YAML or ``.xosc``); see
    :func:`convert_source` for the options."""
    return convert_source(read_file(path), **kwargs)


def convert_text(
    text: str,
    name: str = "scenario.yaml",
    *,
    referenced: Optional[Mapping[str, str]] = None,
    **kwargs: Any,
) -> list[Conversion]:
    """Convert a scenario from its text (as the Scenario Editor has it): *name*
    is its file name, *referenced* the other files it may name (a
    distribution's scenario), by file name."""
    return convert_source(read_text(text, name, referenced=referenced), **kwargs)


__all__ = [
    "DEFAULT_TIMEOUT_S",
    "Conversion",
    "Diagnostic",
    "LoadedMap",
    "MapFiles",
    "Packages",
    "Ssv2Error",
    "convert",
    "convert_source",
    "convert_text",
    "map_from_logic_file",
    "package_names",
    "NUMERIC_TYPES",
]
