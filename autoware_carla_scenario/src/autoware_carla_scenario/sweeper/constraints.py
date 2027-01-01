"""Constraint engine for filtering lanelets by declarative conditions.

Constraints are parsed from the ``sweep.constraints`` section of a scenario
YAML and evaluated against every lanelet in the map to produce a list of
matching lanelet IDs.

Composite constraints (``and``, ``or``, ``not``) allow arbitrary boolean
combinations::

    # YAML example — stop line that comes from a traffic light
    - type: and
      constraints:
        - type: has_stop_line
        - type: has_traffic_light_stop_line

    # Junction lanelet (turn_direction tagged, no approach lane)
    - type: is_junction

    # Traffic light on a junction — required for CARLA
    - type: and
      constraints:
        - type: has_traffic_light_stop_line
        - type: is_junction

    # Negation
    - type: not
      constraint:
        type: has_traffic_light_stop_line

Simple value constraints::

    # Match a specific lanelet by ID
    - type: equals
      value: 3002141

    # Match any lanelet (useful for debugging)
    - type: equals
      value: any

Set-level relational constraints (``previous_of``, ``following_of``) evaluate
inner constraints across all lanelets first, then resolve to the
previous/following neighbours via the routing graph::

    # Lanelets immediately before those with a traffic light stop line
    - type: previous_of
      constraints:
        - type: has_traffic_light_stop_line

    # Lanelets immediately after those with a stop line
    - type: following_of
      constraints:
        - type: has_stop_line
"""

from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional, cast

from ..lanelet_junction import TURN_DIRECTION_TAG, is_junction_lanelet
from ..value_text import shown

if TYPE_CHECKING:
    from lanelet2.core import ConstLanelet, LaneletMap
    from lanelet2.routing import RoutingGraph

    from ..conditions.comparison import ComparisonRule

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constraint protocol & leaf implementations
# ---------------------------------------------------------------------------


class Constraint(ABC):
    """Interface that all lanelet constraints must satisfy.

    The constraints of this module derive from it.  At run time a constraint need not derive from it --
    anything with an ``evaluate()`` method still works where a constraint is
    taken, as it did when this was a ``Protocol``.
    """

    @abstractmethod
    def evaluate(self, lanelet: ConstLanelet) -> bool:
        """Return ``True`` if *lanelet* satisfies this constraint."""
        ...

    def _bind_set_level(
        self, lanelet_map: LaneletMap, routing_graph: Optional[RoutingGraph]
    ) -> None:
        """Pre-compute what :meth:`evaluate` needs of the whole map.

        :func:`_bind_set_level_constraints` of this constraint: by default,
        that of its children (a ``constraints`` sequence, a ``constraint``).
        The set-level constraints also cache the IDs they match.
        """
        _bind_children(self, lanelet_map, routing_graph)


class _StopLineConstraint(Constraint):
    """A constraint matching the lanelets a stop line of some kinds lies
    across, as the map's stop-line index has them
    (:attr:`~..route.geometry.MapFeatures.stop_lines`, #3776) -- the index
    route search, the ``stop_line_offset`` binding and the stop-line
    measures ask, so the sweeper's pick and the line a case then stops at
    agree.  A line lies on the lanelet it crosses (not on the lanelet whose
    element names it), a line at a junction's entry on the junction lanelet
    it crosses, and a junction's own lines, past its entry, on none.

    The index is read when the constraint is bound to a map
    (:func:`_bind_set_level_constraints`, which :func:`find_matching_lanelets`
    does): :meth:`evaluate` before that raises.
    """

    def _kinds(self) -> frozenset[str]:
        """The kinds of stop line that match (:mod:`~..route.stop_index`)."""
        raise NotImplementedError

    def find_matching_ids(
        self, lanelet_map: LaneletMap, routing_graph: Optional[RoutingGraph] = None
    ) -> set[int]:
        """The IDs of the lanelets a stop line of the kinds lies across."""
        from ..route.geometry import map_features  # noqa: PLC0415

        index = map_features(lanelet_map, routing_graph).stop_lines
        return {record.lanelet_id for record in index.records(self._kinds())}

    def _bind_set_level(
        self, lanelet_map: LaneletMap, routing_graph: Optional[RoutingGraph]
    ) -> None:
        _cache_ids(self, self.find_matching_ids(lanelet_map, routing_graph))

    def evaluate(self, lanelet: ConstLanelet) -> bool:
        """Whether a stop line of the kinds lies across *lanelet*."""
        try:
            matched: set[int] = object.__getattribute__(self, "_cached_ids")
        except AttributeError:
            raise RuntimeError(
                f"{type(self).__name__} reads the map's stop-line index: bind "
                "it to the map first (find_matching_lanelets does)"
            ) from None
        return int(lanelet.id) in matched


@dataclass(frozen=True)
class HasStopLineConstraint(_StopLineConstraint):
    """Matches lanelets a stop line a vehicle stops at lies across: a
    traffic light's, a stop sign's or a road marking's
    (:data:`~..route.stop_index.STOP_KINDS`), as the map's stop-line index
    has them (:class:`_StopLineConstraint`).  A detection area's line, any
    other traffic sign's and a junction's own lines are none.
    """

    type: str = "has_stop_line"
    #: The IDs :meth:`find_matching_ids` found, which
    #: :func:`_bind_set_level_constraints` caches before :meth:`evaluate`.
    _cached_ids: set[int] = field(init=False, repr=False, compare=False)

    def _kinds(self) -> frozenset[str]:
        from ..route.stop_index import STOP_KINDS  # noqa: PLC0415

        return STOP_KINDS


def _lanelet_id(owner: str, name: str, value: Any) -> int:
    """*value* as a lanelet id, or ``ValueError`` naming ``owner.name``.

    A string of ASCII digits -- quoted in YAML, or typed into the editor --
    names the lanelet of that id, and so does any whole, finite real number
    (``1001.0``, numpy's ``float32(1001)``, ``Fraction(1001)`` and
    ``Decimal("1001")`` all equal ``1001``).  A bool, a number with a fraction, and any other text name no
    lanelet: kept, they would silently match nothing.
    """
    if isinstance(value, bool):
        raise ValueError(f"{owner}.{name}: a lanelet id is no bool, got {shown(value)}")
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        number = float(value)
        if math.isfinite(number) and number.is_integer():
            return int(number)
    elif isinstance(value, str):
        text = str(value)
        if text.isascii() and text.isdigit():
            return int(text)
    else:
        # Another number (numpy's, a Fraction, a Decimal) still names its
        # lanelet when it is whole; numpy's bool_ is none of them.
        import decimal  # noqa: PLC0415 -- run time only
        import numbers  # noqa: PLC0415
        import operator  # noqa: PLC0415

        # numpy's bool_ is no lanelet id, but the numpy that runs on
        # Python 3.10 (2.2) still takes it as an index, with a warning.
        is_bool = getattr(getattr(value, "dtype", None), "kind", None) == "b"
        if not is_bool:
            try:
                return operator.index(value)
            except TypeError:
                pass
        if isinstance(value, (numbers.Real, decimal.Decimal)):
            try:
                # numbers.Real declares no __int__ to a type checker.
                whole = int(cast(Any, value))
            except (ValueError, OverflowError):  # NaN, an infinity
                pass
            else:
                if whole == value:
                    return whole
    raise ValueError(
        f"{owner}.{name}: a lanelet id is a whole number or a string of "
        f"digits, got {shown(value)}"
    )


def _unresolved(values: Any) -> bool:
    """Whether *values* is one interpolation (``${...}``) Hydra has yet to resolve.

    The editor and an export parse a scenario's constraints before Hydra
    composes it, with ``${map.no_3d_model_lanelet_ids}`` still a string.  Only
    a string that is a single whole reference is one: ``"${x} junk"`` and
    ``"${a}${b}"`` are refused as any other text.
    """
    if not isinstance(values, str):
        return False
    import re  # noqa: PLC0415

    # Past the isinstance() above, str() is *values* itself.
    return re.fullmatch(r"\s*\$\{[^{}]+\}\s*", str(values)) is not None


def _lanelet_ids(owner: str, name: str, values: Any) -> tuple[int, ...]:
    """Each of *values* as a lanelet id (:func:`_lanelet_id`)."""
    if isinstance(values, str):
        # A string is iterable, and its characters are no ids.
        raise ValueError(
            f"{owner}.{name}: a list of lanelet ids, got the string {shown(values)}"
        )
    try:
        iter(values)
    except TypeError:
        raise ValueError(
            f"{owner}.{name}: a list of lanelet ids, got {shown(values)}"
        ) from None
    return tuple(_lanelet_id(owner, name, value) for value in values)


@dataclass(frozen=True)
class EqualsConstraint(Constraint):
    """Matches a lanelet whose ID equals the given value.

    A general-purpose equality check on the lanelet ID::

        - type: equals
          value: 3002141

    Use ``"any"`` to match all lanelets (useful for debugging)::

        - type: equals
          value: any
    """

    value: int | str = 0

    def __post_init__(self) -> None:
        # The id is read as in_set and on_route read theirs (_lanelet_id): a
        # string of digits -- quoted in YAML, or typed into the editor's text
        # field -- or a whole number names a lanelet; a bool, a number with a
        # fraction and any other text are refused, naming equals.value, as
        # kept they would silently match nothing (or True lanelet 1).
        # Exactly "any", the wildcard evaluate() matches, and an unresolved
        # ${...} reference, which the editor and an export parse before Hydra
        # resolves it, are kept as they are.
        value = self.value
        if isinstance(value, str) and (str(value) == "any" or _unresolved(str(value))):
            return
        number = _lanelet_id("equals", "value", value)
        object.__setattr__(self, "value", number)

    def evaluate(self, lanelet: ConstLanelet) -> bool:
        value = self.value
        if isinstance(value, str) and str(value) == "any":
            return True
        return lanelet.id == value


@dataclass(frozen=True)
class InSetConstraint(Constraint):
    """Matches lanelets whose ID is contained in a given set of values.

    Useful for filtering by a pre-defined list of lanelet IDs (e.g. IDs
    loaded from a map configuration parameter)::

        - type: in_set
          values: [100, 200, 300]

    Combine with ``not`` to *exclude* specific IDs::

        - type: not
          constraint:
            type: in_set
            values: ${map.no_3d_model_lanelet_ids}
    """

    values: tuple[int, ...] = field(default_factory=tuple)
    _lookup: frozenset[int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if _unresolved(self.values):
            # Kept as it always was, before Hydra resolves it: matching nothing.
            object.__setattr__(self, "_lookup", frozenset(self.values))
            return
        values = _lanelet_ids("in_set", "values", self.values)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "_lookup", frozenset(values))

    def evaluate(self, lanelet: ConstLanelet) -> bool:
        return lanelet.id in self._lookup


@dataclass(frozen=True)
class OnRouteConstraint(Constraint):
    """Matches the lanelets of a route: those a drive runs along, by ID.

    Where a scenario is to be tried only along a route -- the legs of a reference
    drive, say -- its lanelets are given here.  No lanelets is no route, and sets
    no constraint: every lanelet matches, so a scenario can carry the constraint
    and leave the route to whoever runs it::

        - type: on_route
          lanelet_ids: []   # the route's lanelet IDs, e.g. [12, 13, 14]

    Unlike ``in_set``, whose empty set matches nothing.
    """

    lanelet_ids: tuple[int, ...] = field(default_factory=tuple)
    _lookup: frozenset[int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if _unresolved(self.lanelet_ids):
            # Kept as it always was, before Hydra resolves it: matching nothing.
            object.__setattr__(self, "_lookup", frozenset(self.lanelet_ids))
            return
        lanelet_ids = _lanelet_ids("on_route", "lanelet_ids", self.lanelet_ids)
        object.__setattr__(self, "lanelet_ids", lanelet_ids)
        object.__setattr__(self, "_lookup", frozenset(lanelet_ids))

    def evaluate(self, lanelet: ConstLanelet) -> bool:
        return not self._lookup or lanelet.id in self._lookup


@dataclass(frozen=True)
class HasTrafficLightStopLineConstraint(_StopLineConstraint):
    """Matches lanelets a traffic light's stop line lies across
    (:data:`~..route.stop_index.TRAFFIC_LIGHT`: an element
    :meth:`~..route.geometry.MapFeatures.is_traffic_light` names), as the
    map's stop-line index has them (:class:`_StopLineConstraint`).  Other
    elements with a ``stopLine`` -- lanelet2's ``RightOfWay``, Autoware's
    ``DetectionArea`` and ``NoStoppingArea`` -- are no traffic light.
    """

    type: str = "has_traffic_light_stop_line"
    #: The IDs :meth:`find_matching_ids` found, which
    #: :func:`_bind_set_level_constraints` caches before :meth:`evaluate`.
    _cached_ids: set[int] = field(init=False, repr=False, compare=False)

    def _kinds(self) -> frozenset[str]:
        from ..route.stop_index import TRAFFIC_LIGHT  # noqa: PLC0415

        return frozenset({TRAFFIC_LIGHT})


class _JunctionConstraint(Constraint):
    """A constraint on the map's junction lanelets
    (:func:`~..lanelet_junction.is_junction_lanelet`), which depend on a
    lanelet's neighbours in the routing graph: a ``turn_direction``-tagged
    turn pocket beside an untagged lane, and the flare leading only into it,
    are no junction lanelets (#3083).

    The IDs it matches are read when it is bound to a map
    (:func:`_bind_set_level_constraints`, which :func:`find_matching_lanelets`
    does), from the map's shared features
    (:meth:`~..route.geometry.MapFeatures.is_junction`) -- the judgment route
    search and the bindings read.  :meth:`evaluate` unbound asks the map
    loaded at the call (``MapManager``), or the tag alone while none is.
    """

    def _matches(self, features: Any, lanelet: ConstLanelet) -> bool:
        """Whether *lanelet* matches, on the map of *features*."""
        raise NotImplementedError

    def _may_match(self, lanelet: ConstLanelet) -> bool:
        """Whether *lanelet* has the tag a match needs, which no map is asked
        for: one without it never matches."""
        return TURN_DIRECTION_TAG in lanelet.attributes

    def find_matching_ids(
        self, lanelet_map: LaneletMap, routing_graph: Optional[RoutingGraph] = None
    ) -> set[int]:
        """The IDs of the lanelets that match."""
        from ..route.geometry import map_features  # noqa: PLC0415

        features = map_features(lanelet_map, routing_graph)
        return {
            int(each.id)
            for each in lanelet_map.laneletLayer
            if self._matches(features, each)
        }

    def _bind_set_level(
        self, lanelet_map: LaneletMap, routing_graph: Optional[RoutingGraph]
    ) -> None:
        _cache_ids(self, self.find_matching_ids(lanelet_map, routing_graph))

    def evaluate(self, lanelet: ConstLanelet) -> bool:
        """Whether *lanelet* matches, on the map the constraint is bound to:
        unbound, on the map loaded at the call (``MapManager``), or by the tag
        alone while none is, without binding it.  A lanelet without the tag it
        needs matches on no map, so it is answered without one."""
        if not self._may_match(lanelet):
            return False
        try:
            matched: set[int] = object.__getattribute__(self, "_cached_ids")
        except AttributeError:
            # Unbound: asked afresh each time of the map loaded then, read on
            # the class (MapFeatures.is_junction), which falls back to the
            # tag alone while none is -- nothing is kept from it.
            from ..route.geometry import MapFeatures  # noqa: PLC0415

            return self._matches(MapFeatures, lanelet)
        return int(lanelet.id) in matched


@dataclass(frozen=True)
class IsJunctionConstraint(_JunctionConstraint):
    """Matches lanelets that are inside a junction (intersection).

    A lanelet is considered a junction lanelet when it has the
    ``turn_direction`` attribute in its tags, the convention of Lanelet2
    maps for Autoware, and it is no approach lane: a turn pocket or
    turn-only lane before the intersection, tagged for the blinker beside an
    ordinary lane, and a tagged lanelet leading only into approach lanes,
    are before the junction, not in it (#3083;
    :func:`~..lanelet_junction.is_junction_lanelet`).  It reads the map the
    constraint is bound to (:class:`_JunctionConstraint`).

    .. note::

        In CARLA, traffic lights must be associated with a junction.
        If a lanelet with a traffic-light stop line is **not** inside a
        junction (i.e. lacks ``turn_direction``), the traffic light
        cannot be mapped to a CARLA junction and the scenario will fail.
        Use this constraint together with ``has_traffic_light_stop_line``
        to filter for valid lanelets::

            - type: and
              constraints:
                - type: has_traffic_light_stop_line
                - type: is_junction
    """

    type: str = "is_junction"
    #: The IDs :meth:`find_matching_ids` found, which
    #: :func:`_bind_set_level_constraints` caches before :meth:`evaluate`.
    _cached_ids: set[int] = field(init=False, repr=False, compare=False)

    def _matches(self, features: Any, lanelet: ConstLanelet) -> bool:
        return bool(features.is_junction(lanelet))


@dataclass(frozen=True)
class TurnDirectionConstraint(_JunctionConstraint):
    """Matches junction lanelets whose ``turn_direction`` tag has a given value.

    :class:`IsJunctionConstraint` asks whether the tag is there at all;  this
    one asks what it says, which is what picks one manoeuvre out of a map::

        - type: turn_direction
          value: right

    Autoware's Lanelet2 maps tag every lanelet inside a junction with
    ``turn_direction``: ``left``, ``right`` or ``straight``.  A lanelet
    outside a junction never matches: one without the tag, and a turn pocket
    before the junction tagged for the blinker, which is no junction lanelet
    (:class:`IsJunctionConstraint`, #3083).  It reads the map the constraint
    is bound to (:class:`_JunctionConstraint`).

    Pair it with :class:`HasTrafficLightStopLineConstraint` to keep to the
    signalised turns, which are the ones CARLA can map to a junction::

        - type: and
          constraints:
            - type: turn_direction
              value: right
            - type: has_traffic_light_stop_line
    """

    value: str = "straight"
    #: The IDs :meth:`find_matching_ids` found, which
    #: :func:`_bind_set_level_constraints` caches before :meth:`evaluate`.
    _cached_ids: set[int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        valid = {"left", "right", "straight"}
        if self.value not in valid:
            raise ValueError(
                f"Unknown turn_direction {self.value!r}. Available: {sorted(valid)}"
            )

    def _matches(self, features: Any, lanelet: ConstLanelet) -> bool:
        return bool(features.turn(lanelet) == self.value)

    def _may_match(self, lanelet: ConstLanelet) -> bool:
        attributes = lanelet.attributes
        return (
            TURN_DIRECTION_TAG in attributes
            and str(attributes[TURN_DIRECTION_TAG]) == self.value
        )


@dataclass(frozen=True)
class LaneletLengthConstraint(Constraint):
    """Matches lanelets whose 2D centerline length satisfies a comparison rule.

    Uses ``lanelet2.geometry.length2d()`` to compute the length and the
    :class:`~autoware_carla_scenario.conditions.comparison.ComparisonRule`
    enum for the comparison operator::

        # Only lanelets at least 10 metres long
        - type: lanelet_length
          rule: greater_than_or_equal
          value: 10.0

        # Lanelets shorter than 5 metres
        - type: lanelet_length
          rule: less_than
          value: 5.0

    Supported ``rule`` values: ``greater_than``, ``less_than``,
    ``equal_to``, ``greater_than_or_equal``, ``less_than_or_equal``.
    """

    rule: str = "greater_than_or_equal"
    value: float = 0.0

    def __post_init__(self) -> None:
        from ..conditions.comparison import ComparisonRule

        rules = list(ComparisonRule)
        valid = {r.name.lower() for r in rules}
        if self.rule not in valid:
            raise ValueError(f"Unknown rule {self.rule!r}. Available: {sorted(valid)}")
        _check_length(self.value)

    def evaluate(self, lanelet: ConstLanelet) -> bool:
        """Return ``True`` if lanelet length satisfies the comparison rule."""
        import lanelet2.geometry

        from ..conditions.comparison import compare

        length = lanelet2.geometry.length2d(lanelet)
        rule_enum = _comparison_rule(self.rule.upper())
        return compare(length, rule_enum, self.value)


def _real_number(value: Any) -> float:
    """*value* as a float when it is a real number, else ``nan``.

    An int or a float, or another real number (numpy's ``int64`` or
    ``float32``, say); never a bool, which would be 1 or 0 (#1951).  An int
    too large for a float is ``inf``: no finite number either.  What
    :func:`_check_length` and the stop-line bindings' offset check
    (:func:`.bindings._check_offset`) read a number of metres with.
    """
    number = math.nan
    if isinstance(value, bool):
        pass
    elif isinstance(value, int) or isinstance(value, float):
        try:
            number = float(value)
        except OverflowError:
            number = math.inf
    else:
        import numbers  # noqa: PLC0415 -- run time only

        # numpy registers its integers and floats as numbers.Real, and its
        # bool_ as none of them.
        if isinstance(value, numbers.Real):
            try:
                number = float(value)
            except OverflowError:
                number = math.inf
    return number


def _check_length(value: Any) -> None:
    """Refuse a ``lanelet_length`` value that is no finite number of metres.

    An int or a float, or another real number (numpy's ``int64`` or
    ``float32``, say), as ``compare`` takes one; never a bool
    (:func:`_real_number`).
    """
    if not math.isfinite(_real_number(value)):
        raise ValueError(
            f"lanelet_length.value: a finite number of metres, got {shown(value)}"
        )


def _comparison_rule(name: str) -> ComparisonRule:
    """``ComparisonRule[name]``: the member called *name* (``KeyError`` if none)."""
    from ..conditions.comparison import ComparisonRule

    return ComparisonRule[name]


@dataclass(frozen=True)
class HasAdjacentConstraint(Constraint):
    """Matches lanelets that have an adjacent lane in the specified direction.

    Uses the routing graph to determine whether a same-direction passable
    neighbour exists via ``routing_graph.left()`` or
    ``routing_graph.right()``.  This is useful for finding lanelets
    suitable for lane-change scenarios::

        # Lanelets with a left adjacent lane
        - type: has_adjacent
          value: left

        # Lanelets with a right adjacent lane
        - type: has_adjacent
          value: right

    Combine with ``not`` to find lanelets *without* an adjacent lane
    (lane-change-fail scenarios)::

        - type: not
          constraint:
            type: has_adjacent
            value: left

    With ``include_forks: true`` a lane that forks off beside the lanelet,
    or joins beside it, counts too (#1066).  A turn pocket that forks off the
    same predecessor as its through lane overlaps that lane but shares no
    boundary with it, so the routing graph gives neither a neighbour; the
    option makes the pocket the through lane's neighbour, and the through
    lane the pocket's.  A *fork* is another lanelet that follows one of the
    lanelet's predecessors, a *join* one that precedes one of its
    successors; either counts when it is not a junction lanelet
    (:func:`~..lanelet_junction.is_junction_lanelet`: a movement through a
    junction is not a lane beside another) and its centreline, a little way from the shared end, lies on
    that side of the lanelet's centreline, in the lanelet's own frame (the
    sign of ``t``).  It is off by default: a lane-change sweep must not pick
    a lane the routing graph cannot change out of, so only a sweep that asks
    for the lane at the kerb (``pedestrian_dart_out``) sets it::

        - type: not
          constraint:
            type: has_adjacent
            value: left
            include_forks: true
    """

    value: str = "left"
    #: Count a non-junction lanelet that forks off or joins beside it too.
    include_forks: bool = False

    def __post_init__(self) -> None:
        if self.value not in ("left", "right"):
            raise ValueError(
                f"HasAdjacentConstraint value must be 'left' or 'right', "
                f"got {self.value!r}"
            )
        # Read by its truth below, so the text "no" would turn it on (#1946).
        if not isinstance(self.include_forks, bool):
            raise ValueError(
                f"HasAdjacentConstraint include_forks must be true or false, "
                f"got {self.include_forks!r}"
            )

    #: The IDs :meth:`find_matching_ids` found, which
    #: :func:`_bind_set_level_constraints` caches before :meth:`evaluate`.
    #: Declared, but left out of the constructor, the repr and the
    #: comparisons; unset until the constraint is bound.
    _cached_ids: set[int] = field(init=False, repr=False, compare=False)

    def find_matching_ids(
        self, lanelet_map: LaneletMap, routing_graph: Optional[RoutingGraph] = None
    ) -> set[int]:
        """Return IDs of lanelets that have an adjacent lane."""
        if routing_graph is None:
            routing_graph = create_routing_graph(lanelet_map)
        # The neighbour on that side.
        left = self.value == "left"
        result: set[int] = set()
        for each in lanelet_map.laneletLayer:
            lanelet: ConstLanelet = each
            if left:
                beside = routing_graph.left(lanelet)
            else:
                beside = routing_graph.right(lanelet)
            if beside is not None:
                result.add(lanelet.id)
            elif self.include_forks and _forks_beside(lanelet, routing_graph, left):
                result.add(lanelet.id)
        return result

    def _bind_set_level(
        self, lanelet_map: LaneletMap, routing_graph: Optional[RoutingGraph]
    ) -> None:
        _cache_ids(self, self.find_matching_ids(lanelet_map, routing_graph))

    def evaluate(self, lanelet: ConstLanelet) -> bool:
        """Check membership in pre-computed adjacent set."""
        return lanelet.id in self._cached_ids


#: How far (m) from the shared end a fork's or join's centreline is sampled
#: to tell which side of the lanelet it lies on: at most half the shorter of
#: the two lanelets.
_FORK_SAMPLE_M = 10.0
#: How far (m) off the lanelet's centreline that sample must be to lie on a
#: side: two lanelets that run on top of each other are on neither.
_FORK_MIN_OFFSET_M = 0.1


def _forks_beside(
    lanelet: ConstLanelet, routing_graph: RoutingGraph, left: bool
) -> bool:
    """Whether a non-junction lanelet forks off, or joins, on that side of
    *lanelet* (:class:`HasAdjacentConstraint`'s ``include_forks``)."""
    for before in routing_graph.previous(lanelet):
        for sibling in routing_graph.following(before):
            if _lies_beside(routing_graph, lanelet, sibling, True, left):
                return True
    for after in routing_graph.following(lanelet):
        for sibling in routing_graph.previous(after):
            if _lies_beside(routing_graph, lanelet, sibling, False, left):
                return True
    return False


def _lies_beside(
    routing_graph: RoutingGraph,
    lanelet: ConstLanelet,
    other: ConstLanelet,
    from_start: bool,
    left: bool,
) -> bool:
    """Whether *other*, sharing *lanelet*'s start (or its end), lies on that
    side of it near the shared end, by the sign of ``t`` in its frame."""
    import lanelet2.core
    import lanelet2.geometry

    if other.id == lanelet.id or is_junction_lanelet(other, routing_graph):
        return False
    points = [(float(p.x), float(p.y)) for p in other.centerline]
    if len(points) < 2:
        return False
    if not from_start:
        points.reverse()
    reach = min(
        _FORK_SAMPLE_M,
        0.5 * _polyline_length(points),
        0.5 * float(lanelet2.geometry.length2d(lanelet)),
    )
    x, y = _point_along(points, reach)
    arc = lanelet2.geometry.toArcCoordinates(
        lanelet2.geometry.to2D(lanelet.centerline), lanelet2.core.BasicPoint2d(x, y)
    )
    # Lanelet2's arc distance is positive on the left of the centreline.
    t = float(arc.distance)
    if left:
        return t > _FORK_MIN_OFFSET_M
    return t < -_FORK_MIN_OFFSET_M


def _polyline_length(points: list[tuple[float, float]]) -> float:
    """The length (m) of the polyline through *points*."""
    total = 0.0
    for i in range(1, len(points)):
        total += math.hypot(
            points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]
        )
    return total


def _point_along(
    points: list[tuple[float, float]], distance: float
) -> tuple[float, float]:
    """The point *distance* (m) along the polyline through *points*."""
    travelled = 0.0
    for i in range(1, len(points)):
        x0, y0 = points[i - 1]
        x1, y1 = points[i]
        span = math.hypot(x1 - x0, y1 - y0)
        if span > 0.0 and travelled + span >= distance:
            fraction = (distance - travelled) / span
            return x0 + fraction * (x1 - x0), y0 + fraction * (y1 - y0)
        travelled += span
    return points[-1]


# ---------------------------------------------------------------------------
# Composite constraints (and / or / not)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AndConstraint(Constraint):
    """Logical AND — all child constraints must be satisfied."""

    constraints: tuple[Constraint, ...] = field(default_factory=tuple)

    def evaluate(self, lanelet: ConstLanelet) -> bool:
        return all(c.evaluate(lanelet) for c in self.constraints)

    def _bind_set_level(
        self, lanelet_map: LaneletMap, routing_graph: Optional[RoutingGraph]
    ) -> None:
        _bind_children(self, lanelet_map, routing_graph)


@dataclass(frozen=True)
class OrConstraint(Constraint):
    """Logical OR — at least one child constraint must be satisfied."""

    constraints: tuple[Constraint, ...] = field(default_factory=tuple)

    def evaluate(self, lanelet: ConstLanelet) -> bool:
        return any(c.evaluate(lanelet) for c in self.constraints)

    def _bind_set_level(
        self, lanelet_map: LaneletMap, routing_graph: Optional[RoutingGraph]
    ) -> None:
        _bind_children(self, lanelet_map, routing_graph)


@dataclass(frozen=True)
class NotConstraint(Constraint):
    """Logical NOT — the child constraint must *not* be satisfied."""

    constraint: Constraint

    def evaluate(self, lanelet: ConstLanelet) -> bool:
        return not self.constraint.evaluate(lanelet)

    def _bind_set_level(
        self, lanelet_map: LaneletMap, routing_graph: Optional[RoutingGraph]
    ) -> None:
        _bind_children(self, lanelet_map, routing_graph)


# ---------------------------------------------------------------------------
# Set-level relational constraints (previous_of / following_of)
# ---------------------------------------------------------------------------


def create_routing_graph(lanelet_map: LaneletMap) -> RoutingGraph:
    """Build a routing graph for *lanelet_map* using default traffic rules
    (:func:`~..coordinate.map_manager.create_routing_graph`, re-exported here)."""
    from ..coordinate.map_manager import (  # noqa: PLC0415
        create_routing_graph as _create,
    )

    return _create(lanelet_map)


@dataclass(frozen=True)
class PreviousOfConstraint(Constraint):
    """Matches lanelets that are *previous* neighbours of the inner result set.

    Inner constraints are evaluated against the full map first.  Then the
    routing graph is queried for the **previous** lanelets (depth=1) of
    every match.  The resulting IDs are cached so that the per-lanelet
    ``evaluate()`` call is a simple set-membership check.
    """

    constraints: tuple[Constraint, ...] = field(default_factory=tuple)
    #: The IDs :meth:`find_matching_ids` found, which
    #: :func:`_bind_set_level_constraints` caches before :meth:`evaluate`.
    #: Declared, but left out of the constructor, the repr and the
    #: comparisons; unset until the constraint is bound.
    _cached_ids: set[int] = field(init=False, repr=False, compare=False)

    def find_matching_ids(
        self, lanelet_map: LaneletMap, routing_graph: Optional[RoutingGraph] = None
    ) -> set[int]:
        """Return IDs of lanelets previous to the inner-constraint matches."""
        if routing_graph is None:
            routing_graph = create_routing_graph(lanelet_map)
        # One graph for the whole tree: the set-level children (has_adjacent,
        # a nested previous_of / following_of) would each build their own
        # otherwise.  _matching_lanelets binds the children too (#2372).
        inner_matched = _matching_lanelets(
            list(self.constraints), lanelet_map, routing_graph
        )
        result: set[int] = set()
        for lid in inner_matched:
            lanelet = lanelet_map.laneletLayer[lid]
            for prev_ll in routing_graph.previous(lanelet):
                result.add(prev_ll.id)
        return result

    def _bind_set_level(
        self, lanelet_map: LaneletMap, routing_graph: Optional[RoutingGraph]
    ) -> None:
        # find_matching_ids binds the children already (_matching_lanelets).
        _cache_ids(self, self.find_matching_ids(lanelet_map, routing_graph))

    def evaluate(self, lanelet: ConstLanelet) -> bool:
        """Check membership in pre-computed previous set."""
        return lanelet.id in self._cached_ids


@dataclass(frozen=True)
class FollowingOfConstraint(Constraint):
    """Matches lanelets that are *following* neighbours of the inner result set.

    Behaves identically to :class:`PreviousOfConstraint` but queries
    ``routing_graph.following()`` instead.
    """

    constraints: tuple[Constraint, ...] = field(default_factory=tuple)
    #: The IDs :meth:`find_matching_ids` found, which
    #: :func:`_bind_set_level_constraints` caches before :meth:`evaluate`.
    #: Declared, but left out of the constructor, the repr and the
    #: comparisons; unset until the constraint is bound.
    _cached_ids: set[int] = field(init=False, repr=False, compare=False)

    def find_matching_ids(
        self, lanelet_map: LaneletMap, routing_graph: Optional[RoutingGraph] = None
    ) -> set[int]:
        """Return IDs of lanelets following the inner-constraint matches."""
        if routing_graph is None:
            routing_graph = create_routing_graph(lanelet_map)
        # One graph for the whole tree: the set-level children (has_adjacent,
        # a nested previous_of / following_of) would each build their own
        # otherwise.  _matching_lanelets binds the children too (#2372).
        inner_matched = _matching_lanelets(
            list(self.constraints), lanelet_map, routing_graph
        )
        result: set[int] = set()
        for lid in inner_matched:
            lanelet = lanelet_map.laneletLayer[lid]
            for fol_ll in routing_graph.following(lanelet):
                result.add(fol_ll.id)
        return result

    def _bind_set_level(
        self, lanelet_map: LaneletMap, routing_graph: Optional[RoutingGraph]
    ) -> None:
        # find_matching_ids binds the children already (_matching_lanelets).
        _cache_ids(self, self.find_matching_ids(lanelet_map, routing_graph))

    def evaluate(self, lanelet: ConstLanelet) -> bool:
        """Check membership in pre-computed following set."""
        return lanelet.id in self._cached_ids


def _bind_set_level_constraints(
    constraint: Any,
    lanelet_map: LaneletMap,
    routing_graph: Optional[RoutingGraph] = None,
) -> None:
    """Recursively pre-compute cached IDs for set-level constraints.

    Walks the constraint tree and, for every
    :class:`PreviousOfConstraint` / :class:`FollowingOfConstraint` /
    :class:`HasAdjacentConstraint`, calls ``find_matching_ids`` and stores the
    result as ``_cached_ids`` (:func:`_cache_ids`).  Each class says what it
    binds (:meth:`Constraint._bind_set_level`), so the walk dispatches
    through the base class.  A constraint that does not derive from :class:`Constraint`
    only has its children walked, as before.
    """
    if isinstance(constraint, Constraint):
        constraint._bind_set_level(lanelet_map, routing_graph)
    else:
        _bind_children(constraint, lanelet_map, routing_graph)


def _bind_children(
    constraint: Any, lanelet_map: LaneletMap, routing_graph: Optional[RoutingGraph]
) -> None:
    """:func:`_bind_set_level_constraints` of *constraint*'s children, if any."""
    if hasattr(constraint, "constraints"):
        for child in constraint.constraints:
            _bind_set_level_constraints(child, lanelet_map, routing_graph)
    if hasattr(constraint, "constraint"):
        _bind_set_level_constraints(constraint.constraint, lanelet_map, routing_graph)


def _cache_ids(constraint: Any, ids: set[int]) -> None:
    """Store *ids* as the set-level *constraint*'s ``_cached_ids``.

    With ``object.__setattr__``, since the dataclasses are frozen.
    """
    object.__setattr__(constraint, "_cached_ids", ids)


# ---------------------------------------------------------------------------
# Parsing & matching helpers
# ---------------------------------------------------------------------------


# Leaf constraints keyed by their ``type`` string.
_LEAF_REGISTRY: dict[str, Any] = {
    "has_stop_line": HasStopLineConstraint,
    "has_traffic_light_stop_line": HasTrafficLightStopLineConstraint,
    "is_junction": IsJunctionConstraint,
    "turn_direction": TurnDirectionConstraint,
    "has_adjacent": HasAdjacentConstraint,
    "lanelet_length": LaneletLengthConstraint,
    "equals": EqualsConstraint,
    "in_set": InSetConstraint,
    "on_route": OnRouteConstraint,
}


def parse_constraint(cfg: dict[str, Any]) -> Constraint:
    """Recursively instantiate a :class:`Constraint` tree from a YAML mapping.

    Supported composite types:

    * ``and`` — requires a ``constraints`` list of child configs.
    * ``or``  — requires a ``constraints`` list of child configs.
    * ``not`` — requires a single ``constraint`` child config.
    * ``previous_of`` — requires a ``constraints`` list; resolves to
      lanelets immediately *before* the inner matches via routing graph.
    * ``following_of`` — requires a ``constraints`` list; resolves to
      lanelets immediately *after* the inner matches via routing graph.

    All other ``type`` values are looked up in the leaf registry.

    Args:
        cfg: A dict with at least a ``type`` key.

    Returns:
        The corresponding (possibly composite) constraint instance.

    Raises:
        ValueError: If *cfg* is not a mapping, its ``type`` is not recognised,
            a composite's children are not a list (or a mapping, for ``not``),
            or a leaf is given a key it does not take, lacks one it needs or
            refuses a value (#1951).
    """
    from collections.abc import Mapping, Sequence  # noqa: PLC0415 -- run time only

    if not isinstance(cfg, Mapping):
        raise ValueError(
            f"A constraint must be a mapping with a 'type' (- type: ...), got {shown(cfg)}"
        )
    constraint_type = cfg.get("type")
    if constraint_type is None:
        raise ValueError(f"Constraint config is missing 'type': {cfg}")
    if not isinstance(constraint_type, str):
        raise ValueError(
            f"A constraint's 'type' must be a string, got {shown(constraint_type)}"
        )
    composite_keys = {
        "and": "constraints",
        "or": "constraints",
        "previous_of": "constraints",
        "following_of": "constraints",
        "not": "constraint",
    }
    if constraint_type in composite_keys:
        child_key = composite_keys[constraint_type]
        unknown = [k for k in cfg if k not in ("type", child_key)]
        if unknown:
            raise ValueError(
                f"{constraint_type} constraint: unknown key(s) {unknown}; it "
                f"takes ['{child_key}']"
            )
        children_cfg = cfg.get(child_key)
        # A list as YAML or a Hydra node (ListConfig) holds one; a string is
        # no list of constraints.
        if (
            child_key == "constraints"
            and children_cfg
            and (
                isinstance(children_cfg, (str, bytes, Mapping))
                or not isinstance(children_cfg, Sequence)
            )
        ):
            raise ValueError(
                f"'{constraint_type}' constraint requires a 'constraints' list, "
                f"got {shown(children_cfg)}"
            )

    # --- composite: and ---
    if constraint_type == "and":
        children_cfg = cfg.get("constraints")
        if not children_cfg:
            raise ValueError("'and' constraint requires a 'constraints' list.")
        children = tuple(parse_constraint(c) for c in children_cfg)
        return AndConstraint(constraints=children)

    # --- composite: or ---
    if constraint_type == "or":
        children_cfg = cfg.get("constraints")
        if not children_cfg:
            raise ValueError("'or' constraint requires a 'constraints' list.")
        children = tuple(parse_constraint(c) for c in children_cfg)
        return OrConstraint(constraints=children)

    # --- composite: not ---
    if constraint_type == "not":
        child_cfg = cfg.get("constraint")
        if not child_cfg:
            raise ValueError("'not' constraint requires a 'constraint' mapping.")
        return NotConstraint(constraint=parse_constraint(child_cfg))

    # --- set-level: previous_of / following_of ---
    if constraint_type in ("previous_of", "following_of"):
        children_cfg = cfg.get("constraints")
        if not children_cfg:
            raise ValueError(
                f"'{constraint_type}' constraint requires a 'constraints' list."
            )
        children = tuple(parse_constraint(c) for c in children_cfg)
        if constraint_type == "previous_of":
            return PreviousOfConstraint(constraints=children)
        return FollowingOfConstraint(constraints=children)

    # --- leaf ---
    cls = _LEAF_REGISTRY.get(constraint_type)
    if cls is None:
        raise ValueError(
            f"Unknown constraint type: {constraint_type!r}. "
            f"Available leaves: {list(_LEAF_REGISTRY)}, "
            f"composites: ['and', 'or', 'not', 'previous_of', 'following_of']"
        )
    kwargs = {k: v for k, v in cfg.items() if k != "type"}
    # Convert list values to tuples for frozen dataclasses.
    for k, v in kwargs.items():
        if isinstance(v, list):
            kwargs[k] = tuple(v)
    # A key the constraint does not take, or one it needs left out, is named
    # here rather than as the constructor's TypeError (#1951).
    import dataclasses  # noqa: PLC0415 -- run time only

    taken = [f for f in dataclasses.fields(cls) if f.init]
    names = [f.name for f in taken]
    unknown = [k for k in kwargs if k not in names]
    if unknown:
        raise ValueError(
            f"{constraint_type} constraint: unknown key(s) {unknown}; it takes "
            f"{names if names else 'no keys besides type'}"
        )
    missing = [
        f.name
        for f in taken
        if f.name not in kwargs
        and f.default is dataclasses.MISSING
        and f.default_factory is dataclasses.MISSING
    ]
    if missing:
        raise ValueError(f"{constraint_type} constraint is missing {missing}")
    try:
        return cls(**kwargs)
    except TypeError as exc:
        raise ValueError(f"{constraint_type} constraint: {exc}") from exc


def find_matching_lanelets(
    constraints: list[Constraint],
    lanelet_map: LaneletMap,
    routing_graph: Optional[RoutingGraph] = None,
) -> list[int]:
    """Return IDs of lanelets satisfying *all* constraints.

    Args:
        constraints: List of constraint objects to evaluate.
        lanelet_map: A ``lanelet2.core.LaneletMap`` instance.
        routing_graph: Optional pre-built routing graph.  When *None* a new
            graph is created internally only if set-level constraints exist.

    Only lanelets a vehicle drives on are matched: a crosswalk, walkway,
    stairs, road shoulder, bicycle lane or parking lot never is, whatever the
    constraints say
    (:meth:`~autoware_carla_scenario.route.geometry.MapFeatures.is_road`, as
    the background traffic's regions and the test vehicle routes read it).
    A constraint that holds on an empty attribute (``not has_adjacent``,
    ``lanelet_length``, ``not is_junction``) would otherwise put a case's
    vehicle on one (#2730).  The inner constraints of ``previous_of`` and
    ``following_of`` still see every lanelet: they say where a pick is, not
    what it is.

    Returns:
        Sorted list of lanelet IDs that pass every constraint.
    """
    from ..route.geometry import MapFeatures  # noqa: PLC0415 -- imports this

    matched = [
        lanelet_id
        for lanelet_id in _matching_lanelets(constraints, lanelet_map, routing_graph)
        if MapFeatures.is_road(lanelet_map.laneletLayer[lanelet_id])
    ]
    logger.info("Constraint matching found %d lanelet(s): %s", len(matched), matched)
    return matched


def _matching_lanelets(
    constraints: list[Constraint],
    lanelet_map: LaneletMap,
    routing_graph: Optional[RoutingGraph] = None,
) -> list[int]:
    """The sorted IDs of every lanelet satisfying *all* constraints, of any
    subtype: :func:`find_matching_lanelets` before it keeps the vehicle
    lanelets, and the inner set of ``previous_of`` / ``following_of``."""
    # Pre-compute cached IDs for set-level constraints (previous_of, following_of)
    # so that their evaluate() calls become simple set-membership checks.
    for c in constraints:
        _bind_set_level_constraints(c, lanelet_map, routing_graph)

    matched: list[int] = []
    for each in lanelet_map.laneletLayer:
        # A Lanelet, as evaluate() takes it.
        lanelet: ConstLanelet = each
        if all(c.evaluate(lanelet) for c in constraints):
            matched.append(lanelet.id)
    matched.sort()
    return matched
