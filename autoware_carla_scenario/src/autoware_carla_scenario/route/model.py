"""A route search and its matches, as data: no map, no lanelet2, no CARLA.

A *logical* scenario describes the ego's drive as a pattern of road --
"60-120 m of two-lane road, a signalised left turn with traffic crossing from
the right, then 30 m out of it" -- instead of as lanelet ids, so it runs on any
map that has such a road.  This module holds the two halves of that as plain
data:

* the **search**: an ordered list of segment patterns (:class:`LaneSegmentSpec`,
  :class:`JunctionSegmentSpec`) with how the ego is placed on a match
  (:class:`RouteSearchSpec`), read from the ``sweep.route`` mapping a scenario
  document renders (:func:`parse_route_search`);
* a **match**: the concrete lanelet sequence a map answers with, and where each
  segment starts and ends along it (:class:`RouteMatch`), which is what an
  expanded scenario carries from ``scenario-expand`` to the run.

Distances along a match are *route s*: metres along the centrelines of its
lanelets, ``0`` where the route starts (which may be part-way into its first
lanelet).  The named points on it a scenario refers to are *anchors*
(:func:`parse_anchor`).

The search itself (:mod:`.search`) and everything that needs the map's geometry
live elsewhere; this module is imported by the editor, which has no simulator.
See ``docs/logical_scenarios.md`` for the semantics.
"""

from __future__ import annotations

import decimal
import math
import operator
import re
from dataclasses import MISSING, Field, dataclass, field, fields, replace
from functools import cached_property
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence

from ..config_flags import check_flag
from ..number_settings import is_finite
from ..traffic_side import (
    PLACEMENT_NAMES,
    PLACEMENT_WORDS,
    ROUTE_WORDS,
    SideByTraffic,
)
from ..value_text import shown
from .sight import SIGHT_MAX_M, SIGHT_SIDES

__all__ = [
    "BEND_HALF_WINDOW_M",
    "BEND_STEP_M",
    "ANCHOR_PATTERN",
    "APPROACHES",
    "CROSSWALK_LEGS",
    "DEFAULT_MAX_MATCHES",
    "DEFAULT_SEGMENT_MAX_M",
    "EGO_STOP_REACH_M",
    "EgoStopSpec",
    "JunctionPathSpec",
    "JunctionSegmentSpec",
    "KERB_OFFSET_KEY",
    "SEGMENT_ENDS_KEY",
    "SPEED_LIMIT_KEY",
    "KERB_PASS",
    "KERB_SIDE",
    "PASS_SIDES",
    "KerbPassSpec",
    "LaneSegmentSpec",
    "MAX_MATCHES_LIMIT",
    "OPPOSITE_SIDE",
    "PATH_APPROACHES",
    "PATH_TURNS",
    "PLACEMENT_SIDES",
    "PLACEMENT_SIDE_ALIASES",
    "Range",
    "RouteMatch",
    "RouteSearchSpec",
    "RouteSegmentMatch",
    "SEGMENT_LENGTH_KEYS",
    "SHAPES",
    "SIDES",
    "SIGHT_KEYS",
    "STRAIGHT_MAX_TURN_DEG",
    "TRAFFIC_NAMES",
    "TRAFFIC_SIDES",
    "TRISTATE",
    "TURNS",
    "U_TURN",
    "anchor_needs_map",
    "anchor_problem",
    "by_traffic",
    "ego_stop_depart_id",
    "parse_anchor",
    "parse_cross",
    "other_side",
    "parse_placement_side",
    "parse_route_search",
    "rear_axle_radius_m",
    "same_name",
    "side_by_traffic",
    "side_sign",
    "sight_bounds",
]

# ---------------------------------------------------------------------------
# Thresholds and caps (documented in docs/logical_scenarios.md)
# ---------------------------------------------------------------------------

#: A lane segment is ``straight`` when its net heading change, from where it
#: starts to where it ends, is at most this many degrees either way; beyond it
#: it is ``curved_left`` (anticlockwise) or ``curved_right``.
STRAIGHT_MAX_TURN_DEG = 15.0
#: The longest a lane segment with no ``length.max`` is grown to (m).
DEFAULT_SEGMENT_MAX_M = 300.0
#: How many lanelets one lane segment may span.
MAX_LANELETS_PER_SEGMENT = 50
#: How many consecutive junction lanelets one junction segment may span.
MAX_JUNCTION_LANELETS = 4
#: How many DFS steps one search may take before it stops (and says so).
MAX_EXPANSIONS = 200_000
#: How many matches a search returns when the document does not say.
DEFAULT_MAX_MATCHES = 64
#: The most matches a document may ask for.
MAX_MATCHES_LIMIT = 1000

#: How far (m) either side of a point of the route the search reads the
#: route's bend there: the radius of the circle through the route's reference
#: line at route s ``s - h``, ``s`` and ``s + h``
#: (:meth:`~.frame.RouteFrame.tightest_bend`).  A 4 m window, the stencil
#: the STL driver's route table measures its curvature over (headings by
#: central differences on a 1 m grid, differentiated by central
#: differences), about a wheelbase: a kink a vehicle cannot follow within
#: its wheelbase is read as the bend it is, and a map's vertex noise, a few
#: centimetres over a metre, is not.
BEND_HALF_WINDOW_M = 2.0
#: How far apart (m) along the route the bend is read.
BEND_STEP_M = 0.25

#: Values of a yes / no / don't-care property.
TRISTATE: tuple[str, ...] = ("any", "yes", "no")
#: Values of a lane segment's ``shape``.
SHAPES: tuple[str, ...] = ("any", "straight", "curved_left", "curved_right")
#: Sides of the road.
SIDES: tuple[str, ...] = ("left", "right")
#: The side of a lane away from its opposite traffic: the left in left-hand
#: traffic, the right in right-hand traffic
#: (:attr:`~..traffic_side.SideByTraffic.KERB`, as a placement spells it).
KERB_SIDE = PLACEMENT_NAMES[SideByTraffic.KERB]
#: The side of a lane its opposite traffic is on: the right in left-hand
#: traffic, the left in right-hand traffic
#: (:attr:`~..traffic_side.SideByTraffic.OFFSIDE`, as a placement spells it).
OPPOSITE_SIDE = PLACEMENT_NAMES[SideByTraffic.OFFSIDE]
#: Sides of the road named by the traffic, not the direction: the map says
#: which of :data:`SIDES` each is, lane by lane
#: (:meth:`~.geometry.MapFeatures.placement_side`), so one document places
#: a thing at the kerb in left- and in right-hand traffic.
TRAFFIC_SIDES: tuple[str, ...] = (KERB_SIDE, OPPOSITE_SIDE)
#: What a placement's ``side`` may be: :data:`SIDES` or :data:`TRAFFIC_SIDES`.
PLACEMENT_SIDES: tuple[str, ...] = SIDES + TRAFFIC_SIDES
#: Other names a placement's ``side`` takes, each read as the one of
#: :data:`PLACEMENT_SIDES` it is: ``offside``, as a route search names the
#: side towards opposite traffic (:data:`TRAFFIC_NAMES`), is ``opposite``
#: (:data:`~..traffic_side.PLACEMENT_WORDS`).
PLACEMENT_SIDE_ALIASES: Mapping[str, str] = {
    word: PLACEMENT_NAMES[side]
    for word, side in PLACEMENT_WORDS.items()
    if word != PLACEMENT_NAMES[side]
}
#: The left and the right named by the traffic in a route search, each the
#: :data:`TRAFFIC_SIDES` side it is (``offside``, since ``opposite`` is an
#: approach; :data:`~..traffic_side.ROUTE_WORDS`), read by the map's traffic
#: side (:func:`by_traffic`, :meth:`RouteSearchSpec.by_traffic`).  Where they
#: may stand: docs/logical_scenarios.md, "Sides named by the traffic".
TRAFFIC_NAMES: Mapping[str, str] = {
    word: PLACEMENT_NAMES[side] for word, side in ROUTE_WORDS.items()
}
#: Values of a junction segment's ``turn`` (and :data:`TRAFFIC_NAMES`).
TURNS: tuple[str, ...] = ("any", "left", "right", "straight", *TRAFFIC_NAMES)
#: Values of a junction segment's ``form``, by the arms the junction has
#: (:func:`~.geometry.junction_form`).
FORMS: tuple[str, ...] = ("any", "crossroad", "t_junction", "y_junction")
#: The approaches traffic can enter a junction from, seen from the ego's own.
APPROACHES: tuple[str, ...] = ("left", "right", "opposite")
#: The approaches another path through a junction can enter it from: the
#: ego's own (another lane of it), :data:`APPROACHES`, and
#: :data:`TRAFFIC_NAMES`.
PATH_APPROACHES: tuple[str, ...] = ("same", *APPROACHES, *TRAFFIC_NAMES)
#: A path through a junction that turns round: its heading changes by at
#: least ``U_TURN_MIN_DEG`` along it, summed and net (a loop does not),
#: whichever road it leads onto (:meth:`~.geometry.MapFeatures.u_turn_exit`).  Only
#: another vehicle's path takes it, never the ego's way (:data:`TURNS`).
U_TURN = "u_turn"
#: The ways a path through a junction turns (and :data:`TRAFFIC_NAMES`).
PATH_TURNS: tuple[str, ...] = ("left", "right", "straight", *TRAFFIC_NAMES, U_TURN)
#: The legs of a junction a crosswalk may cross.
CROSSWALK_LEGS: tuple[str, ...] = ("entry", "exit")


def other_side(side: str) -> str:
    """The one of :data:`SIDES` that *side* is not."""
    return "left" if side == "right" else "right"


def side_sign(side: str) -> int:
    """``1`` for ``left``, ``-1`` for ``right``: the sign of an offset or a
    lane count towards *side*, which count to the left."""
    return 1 if side == "left" else -1


def side_by_traffic(side: str, traffic_side: str) -> str:
    """*side*, one of :data:`TRAFFIC_SIDES`, as one of :data:`SIDES`, where
    opposite traffic keeps to *traffic_side*.

    Deprecated: kept for scenario packages that import it; use
    :meth:`~..traffic_side.SideByTraffic.resolve`
    (``PLACEMENT_WORDS[side].resolve(traffic_side)``).  As before, any *side*
    but ``opposite`` reads as the kerb.
    """
    named = SideByTraffic.OFFSIDE if side == OPPOSITE_SIDE else SideByTraffic.KERB
    return named.resolve(traffic_side)


def parse_placement_side(where: str, value: Any) -> str:
    """*value*, a placement's ``side``, stripped, as one of
    :data:`PLACEMENT_SIDES`: ``left`` or ``right`` as it is, a side by the
    traffic by :meth:`~..traffic_side.SideByTraffic.parse` with
    :data:`~..traffic_side.PLACEMENT_WORDS` (``offside`` is ``opposite``,
    :data:`PLACEMENT_SIDE_ALIASES`), spelled as a placement spells it.

    Raises:
        ValueError: *value* is none of them, naming *where* and listing
            :data:`PLACEMENT_SIDES` (not the aliases).
    """
    text = value.strip() if isinstance(value, str) else None
    if text is not None and text in SIDES:
        return text
    try:
        side = SideByTraffic.parse(value, where, words=PLACEMENT_WORDS)
    except ValueError:
        # The refusal lists the sides a placement has, left and right too.
        raise ValueError(
            f"{where} must be one of {list(PLACEMENT_SIDES)}, got {value!r}"
        ) from None
    return PLACEMENT_NAMES[side]


def by_traffic(
    name: str, traffic_side: Callable[[], Optional[str]], where: Optional[str] = None
) -> str:
    """*name*, one of :data:`TRAFFIC_NAMES`, as the one of :data:`SIDES` it
    is where opposite traffic keeps to the side *traffic_side* returns
    (:meth:`~.geometry.MapFeatures.traffic_side`), asked only then; any
    other name as it is.

    Raises:
        ValueError: *name* is one of :data:`TRAFFIC_NAMES` and
            *traffic_side* returns ``None``; the message names *where*, or
            *name*.
    """
    named = ROUTE_WORDS.get(name)
    if named is None:
        return name
    return named.on_map(traffic_side, where or repr(name))


def same_name(a: str, b: str) -> Optional[bool]:
    """Whether junction approaches or turns *a* and *b* are the same on every
    map; ``None`` when that depends on the map's traffic side: one names a
    side by the traffic (:data:`TRAFFIC_NAMES`) and the other by direction
    (:data:`SIDES`)."""
    if a == b:
        return True
    if (a in TRAFFIC_NAMES and b in SIDES) or (b in TRAFFIC_NAMES and a in SIDES):
        return None
    return False


def _default(spec_field: "Field[Any]") -> Any:
    """What a dataclass field holds when it is not given."""
    if spec_field.default_factory is not MISSING:
        return spec_field.default_factory()
    return spec_field.default


def _traffic_keyed(spec: Any) -> Iterator[tuple[Field[Any], str, str]]:
    """``(field, stem, name)`` of each field of *spec* (a route segment or a
    junction path) set and keyed ``<stem>_<name>`` with *name* one of
    :data:`TRAFFIC_NAMES` (``lanes_kerb``, ``sight_offside``, ...)."""
    for each in fields(spec):
        stem, _, name = each.name.rpartition("_")
        if name in TRAFFIC_NAMES and getattr(spec, each.name) != _default(each):
            yield each, stem, name


def _by_direction(
    spec: Any, traffic_side: Callable[[], Optional[str]], where: str
) -> Iterator[tuple[str, Any]]:
    """``(field, value)``: what to set on *spec* (a route segment or a
    junction path, at *where* in the document) so it names by the left and
    the right what it names by the traffic (:func:`by_traffic`) -- a set
    ``<stem>_kerb`` back to unset and its value on ``<stem>_left`` or
    ``<stem>_right``, which the document left unset (:func:`_one_naming`);
    a ``kerb`` / ``offside`` value as ``left`` / ``right``; the paths so
    rewritten.  Nothing for a spec that names nothing by the traffic."""
    for each, stem, name in _traffic_keyed(spec):
        label = f"{where}.{each.name}"
        yield each.name, _default(each)
        yield (
            f"{stem}_{by_traffic(name, traffic_side, label)}",
            getattr(spec, each.name),
        )
    for each in fields(spec):
        value = getattr(spec, each.name)
        if each.name == "paths":
            paths = tuple(
                _named_by_direction(path, traffic_side, f"{where}.paths[{i}]")
                for i, path in enumerate(value)
            )
            if any(new is not old for new, old in zip(paths, value)):
                yield each.name, paths
        elif isinstance(value, str) and value in TRAFFIC_NAMES:
            label = f"{where}.{each.name}: {value}"
            yield each.name, by_traffic(value, traffic_side, label)


def _named_by_direction(
    spec: Any, traffic_side: Callable[[], Optional[str]], where: str
) -> Any:
    """*spec* with :func:`_by_direction`'s changes; *spec* itself when it
    names nothing by the traffic."""
    changes = dict(_by_direction(spec, traffic_side, where))
    return replace(spec, **changes) if changes else spec


def _one_naming(where: str, spec: Any) -> Any:
    """*spec*, a parsed route segment, refused when it sets the same sides
    both by direction (``lanes_left``) and by the traffic (``lanes_kerb``):
    which of them is which depends on the map."""
    for each, stem, _name in _traffic_keyed(spec):
        for side in SIDES:
            if getattr(spec, f"{stem}_{side}") != _default(each):
                raise ValueError(
                    f"{where}: {stem}_{side} names a side by direction and "
                    f"{each.name} by the traffic, which is the same side on "
                    f"some maps; give the {stem}_* keys one way or the other"
                )
    return spec


def sight_bounds(low: Any, high: Any) -> tuple[Any, Any]:
    """A sight range's bounds ``(min, max)`` with each that holds every sight
    distance -- a ``min`` of 0 or less, a ``max`` of :data:`~.sight.SIGHT_MAX_M`
    or more -- left open (``None``): the range is set only when it rules a
    sight distance out, so an expression can turn it off.  A bound that is
    not a number (an expression not yet evaluated) is kept."""

    def number(value: Any) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    return (
        None if number(low) and low <= 0.0 else low,
        None if number(high) and high >= SIGHT_MAX_M else high,
    )


def _tristate(name: str, value: Any) -> str:
    """*value* as one of :data:`TRISTATE`; YAML booleans read as yes / no."""
    if value is None:
        return "any"
    if isinstance(value, bool):
        return "yes" if value else "no"
    text = str(value).strip().lower()
    if text not in TRISTATE:
        raise ValueError(f"{name} must be one of {list(TRISTATE)}, got {value!r}")
    return text


def _choice(
    name: str, value: Any, choices: Sequence[str], default: Optional[str]
) -> str:
    """*value* as one of *choices*, refused naming *name* and showing the
    value; null is *default*, or refused when there is none.

    Only null is the default: ``false``, ``0`` or ``''`` read as ``any``
    used to let a mistyped constraint match every segment, and ``str()``
    made null the text ``'None'`` (#2161).
    """
    if value is None and default is not None:
        return default
    text = value.strip() if isinstance(value, str) else None
    if text is None or text not in choices:
        raise ValueError(f"{name} must be one of {list(choices)}, got {value!r}")
    return text


def tristate_holds(wanted: str, actual: bool) -> bool:
    """Whether *actual* satisfies a :data:`TRISTATE` *wanted*."""
    if wanted == "any":
        return True
    return actual if wanted == "yes" else not actual


# ---------------------------------------------------------------------------
# The search
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Range:
    """An inclusive range; an unset bound is open."""

    min: Optional[float] = None
    max: Optional[float] = None

    def __post_init__(self) -> None:
        for bound in (self.min, self.max):
            # is_finite: an int too big for a float (10**400) too (#4576).
            if bound is not None and not is_finite(bound):
                raise ValueError("a range bound must be finite")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError(f"range min {self.min:g} is above its max {self.max:g}")

    @property
    def is_set(self) -> bool:
        """Whether either bound is set: the range selects anything."""
        return self.min is not None or self.max is not None

    def contains(self, value: float) -> bool:
        """Whether *value* lies in the range."""
        if self.min is not None and value < self.min - 1e-9:
            return False
        return self.max is None or value <= self.max + 1e-9

    @classmethod
    def parse(cls, name: str, value: Any, *, whole: bool = False) -> "Range":
        """A range from ``{min, max}``, a bare number (exactly that), or nothing."""
        if value is None:
            return cls()
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            try:
                number = float(value)
            except OverflowError:
                # An int too big for a float (10**400): not finite (#1652).
                raise ValueError(f"{name}: a range bound must be finite") from None
            # Built inside the try, as a mapping's is: an infinite bare number
            # is refused with the field's name.
            try:
                exact = cls(number, number)
            except ValueError as exc:
                raise ValueError(f"{name}: {exc}") from exc
            if whole and not number.is_integer():
                raise ValueError(f"{name} is a count, a whole number, got {value!r}")
            return exact
        if not isinstance(value, Mapping):
            raise ValueError(
                f"{name} must be a mapping " + "{min, max}" + f", got {value!r}"
            )
        unknown = sorted(set(value) - {"min", "max"})
        if unknown:
            raise ValueError(f"{name} takes only min and max, not {unknown}")
        bounds: list[Optional[float]] = []
        for key in ("min", "max"):
            raw = value.get(key)
            if raw is None:
                bounds.append(None)
                continue
            # Only null is an open bound: a YAML boolean is no number, and a
            # blank is refused, not read as unset (#2143).
            if isinstance(raw, bool) or (isinstance(raw, str) and not raw.strip()):
                raise ValueError(f"{name}.{key} must be a number, got {raw!r}")
            try:
                number = float(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name}.{key} must be a number, got {raw!r}") from exc
            except OverflowError:
                # An int too big for a float (10**400): not finite (#1652).
                raise ValueError(f"{name}: a range bound must be finite") from None
            if whole and not number.is_integer():
                raise ValueError(f"{name}.{key} is a count, a whole number")
            bounds.append(number)
        try:
            return cls(bounds[0], bounds[1])
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc


@dataclass(frozen=True)
class LaneSegmentSpec:
    """A stretch of road between junctions (no junction lanelet: a turn
    pocket tagged ``turn_direction`` beside an untagged lane, and the flare
    leading only into it, are road, #3083).

    Attributes:
        length: Its length along the route (m).  Unset ``max`` grows it to
            :data:`DEFAULT_SEGMENT_MAX_M` at most, so a longer ``min`` needs
            a ``max``.
        lanes_left: How many lanes of the same direction lie to its left --
            on every lanelet of the segment.
        lanes_right: The same, to its right.
        lanes_kerb / lanes_offside: The same, named by the traffic
            (:data:`TRAFFIC_NAMES`), one way or the other.
        opposite_lane: Whether a lane of the opposite direction runs beside
            the road -- on every lanelet of the segment (``yes``), on none
            (``no``), or either.
        opposite_lane_gap: How wide the unmapped area between the road and
            its opposite lane is (m), on every lanelet of the segment,
            abreast of its middle (:meth:`~.geometry.MapFeatures.opposite_gap`):
            ``0`` where they share a bound, a median's width where the map
            leaves one between them; a gap a barrier crosses (a kerbed median
            island) holds no range.  Set, a lanelet without an opposite lane
            holds no range, so it asks for one (``opposite_lane: no`` with it
            is refused).
        shape: ``straight``, ``curved_left`` or ``curved_right`` by its net
            heading change (:data:`STRAIGHT_MAX_TURN_DEG`); ``any``.
        stop_line: Whether the segment ends at a stop line no traffic
            light governs (a stop sign's or a road marking's)
            (:meth:`~.stop_index.StopLineIndex.ending_at`): the line of the
            way into the junction it leads into (a junction entry line, or
            one across its last lanelet whose element that lanelet or the
            junction's first lanelet holds), or another lying no more than
            :func:`~.stop_index.light_clearance_m` of the ego's length short
            of its end, and not past it.
        traffic_light_stop_line: Whether it ends at a traffic light's stop
            line, read the same way.
        private: Whether its lanelets lie in a private area (a car park, a
            site) off the public road: every one (``yes``), none (``no``),
            or either.
        crosswalk: Whether a crosswalk crosses it between its start and its
            end, away from the junctions it meets: not within
            :data:`~.geometry.CROSSWALK_WINDOW_M` of one, where a crosswalk
            crosses the junction's leg (a junction segment's
            ``crosswalk_entry`` / ``crosswalk_exit``)
            (:meth:`~.geometry.MapFeatures.lane_crosswalks`).  A mid-block
            crosswalk; ``crosswalk segment=K`` places on it and
            ``segment:K:crosswalk`` measures from it.
        speed_limit: The speed limit (km/h, Lanelet2's ``speed_limit``) of
            every lanelet of the segment that has one: a road an ego can be
            put on at a given speed without braking at once to its limit.
            A lanelet without one holds any range.
    """

    length: Range = field(default_factory=Range)
    lanes_left: Range = field(default_factory=Range)
    lanes_right: Range = field(default_factory=Range)
    lanes_kerb: Range = field(default_factory=Range)
    lanes_offside: Range = field(default_factory=Range)
    opposite_lane: str = "any"
    opposite_lane_gap: Range = field(default_factory=Range)
    shape: str = "any"
    stop_line: str = "any"
    traffic_light_stop_line: str = "any"
    private: str = "any"
    speed_limit: Range = field(default_factory=Range)
    crosswalk: str = "any"
    kind: str = "lane"

    @property
    def max_length(self) -> float:
        """The longest the segment is grown to (m)."""
        return DEFAULT_SEGMENT_MAX_M if self.length.max is None else self.length.max


@dataclass(frozen=True)
class JunctionPathSpec:
    """Another path through the ego's junction that a match must have.

    A path entering the junction from *approach* (seen from the ego coming
    in; ``same`` is another lane of the ego's own approach) that turns
    *turn*: what a ``RouteCrossingPose`` with that approach and turn is
    placed on.  It need not cross the ego's way.  Of several, the one a
    crossing pose takes (conflicting first, then the lowest id) has the
    *before* and *after* reach (:meth:`~.geometry.MapFeatures.path_reach`).

    Attributes:
        approach: One of :data:`PATH_APPROACHES` (``kerb`` and ``offside``
            named by the traffic, :data:`TRAFFIC_NAMES`).
        turn: One of :data:`PATH_TURNS`.  ``u_turn`` is a path the map
            has that turns round: its heading changes by at least
            ``U_TURN_MIN_DEG`` along it, summed and net, whichever road it
            leads onto (:meth:`~.geometry.MapFeatures.u_turn_exit`), whatever
            its ``turn_direction`` tags say: such a path is not ``left`` or
            ``right``.  A loop (a 270 or 360 degree one, whose net change is
            under 150) is no ``u_turn``: it is classed by its tags.
        before: Metres of road before the path enters the junction, back to
            the junction before it or a dead end (straightest predecessors).
        after: Metres of road after it leaves the junction, on to the next
            junction or a dead end (straightest successors).
        path: Which of such paths, from the left as they enter the junction
            (:func:`~.geometry.paths_from_left`): the match has at least this
            many, and *before* and *after* bound that one's reach -- what a
            crossing pose naming it (its ``path``) is placed on.  ``None``:
            the one a crossing pose naming none takes.
        crosses: One of :data:`TRISTATE`: whether the centreline of that one
            path (the one *before* and *after* bound) crosses the ego's way
            through the junction -- the centrelines of its junction lanelets
            and of the lanelets it enters from and leaves onto -- so a
            crossing pose with ``origin=cross`` or a ``cross:`` anchor on it
            resolves (``yes``), or does not (``no``).
        private: One of :data:`TRISTATE`: whether the path enters the
            junction from a private area (its first junction lanelet lies in
            one, :meth:`~.geometry.MapFeatures.is_private`): a car park's or
            a site's exit onto the road.  Only such paths count as the path.
        width_m: The width (m) of the widest road user the scenario drives
            along that one path (the one a crossing pose takes): the most a
            ``size.width`` range lets it be, or its width.  A match on which
            that road user does not fit cannot place it
            (:func:`~.frame.road_users_fit`): a lane of the path, outside the
            junction, narrower than this, or, with the route's
            ``ego_width_m``, a stretch where the path runs abreast of the
            ego's way nearer it than half the two widths.  ``None`` checks
            no width.
    """

    approach: str = "left"
    turn: str = "straight"
    before: Range = field(default_factory=Range)
    after: Range = field(default_factory=Range)
    path: Optional[int] = None
    crosses: str = "any"
    private: str = "any"
    width_m: Optional[float] = None


@dataclass(frozen=True)
class JunctionSegmentSpec:
    """The ego's way through a junction (consecutive junction lanelets:
    ``turn_direction`` tagged, no approach lane,
    :func:`~..lanelet_junction.is_junction_lanelet`).

    Attributes:
        turn: ``left``, ``right``, ``straight`` -- the lanelets'
            ``turn_direction`` -- or ``any``.
        traffic_light: Whether the junction is signalised for the ego: the
            light whose stop line the lane entering it ends at (as a lane
            segment's ``traffic_light_stop_line`` reads it), or a light with
            no stop line regulating one of its junction lanelets.
        traffic_light_arrow: Whether such a traffic light has an arrow bulb
            for the ego's turn (``left``, ``right``, or ``up`` going
            straight).  Both ``yes`` and ``no`` ask for a signalised
            junction (as ``traffic_light: yes``); only ``any`` matches an
            unsignalised one, so with ``traffic_light: no``, ``yes`` and
            ``no`` match nothing.
        crossing_from_left / crossing_from_right / crossing_from_opposite:
            Whether a lanelet entering the same junction from that approach
            conflicts with the ego's way through it.
        approach_from_left / approach_from_right / approach_from_opposite:
            Whether a path through the same junction enters it from that
            approach at all, conflicting with the ego's way or not.
        form: One of :data:`FORMS`: the junction's shape by its arms
            (:func:`~.geometry.junction_form`).
        crosswalk_entry / crosswalk_exit: Whether a crosswalk crosses the
            ego's path on the way into (out of) the junction.
        paths: Other paths through the junction it must have
            (:class:`JunctionPathSpec`), each by where it enters and how it
            turns.
        length: The length of the ego's way through it (m): its junction
            lanelets' centrelines.
        private: Whether its junction lanelets lie in a private area, as a
            lane segment's ``private``.
        sight_left / sight_right / sight_opposite: The sight distance (m) on
            that side (:func:`~.sight.junction_sight`).  A blind corner is a
            short one.  Set (a range holding every sight distance is
            parsed as unset, :func:`sight_bounds`), the side must have an
            approach, and the map a static background
            (:func:`~.sight.require_background`).

    The left and the right of ``turn`` and of the ``*_left`` / ``*_right``
    keys may be named by the traffic instead (:data:`TRAFFIC_NAMES`; which
    keys: docs/logical_scenarios.md, "Sides named by the traffic"), one way
    or the other per pair; :meth:`RouteSearchSpec.by_traffic` turns them
    into the left and the right on a map.
    """

    turn: str = "any"
    traffic_light: str = "any"
    traffic_light_arrow: str = "any"
    crossing_from_left: str = "any"
    crossing_from_right: str = "any"
    crossing_from_opposite: str = "any"
    approach_from_left: str = "any"
    approach_from_right: str = "any"
    approach_from_opposite: str = "any"
    crossing_from_kerb: str = "any"
    crossing_from_offside: str = "any"
    approach_from_kerb: str = "any"
    approach_from_offside: str = "any"
    form: str = "any"
    crosswalk_entry: str = "any"
    crosswalk_exit: str = "any"
    paths: tuple[JunctionPathSpec, ...] = ()
    length: Range = field(default_factory=Range)
    private: str = "any"
    sight_left: Range = field(default_factory=Range)
    sight_right: Range = field(default_factory=Range)
    sight_opposite: Range = field(default_factory=Range)
    sight_kerb: Range = field(default_factory=Range)
    sight_offside: Range = field(default_factory=Range)
    kind: str = "junction"

    def sight(self, side: str) -> Range:
        """The wanted sight distance on *side* (one of :data:`SIGHT_SIDES`
        or :data:`TRAFFIC_NAMES`)."""
        return getattr(self, f"sight_{side}")  # type: ignore[no-any-return]

    @cached_property
    def sights(self) -> tuple[tuple[str, Range], ...]:
        """``(side, wanted)`` for each of :data:`SIGHT_SIDES` the segment
        asks a sight distance on: what a search, given the segment named by
        direction (:meth:`RouteSearchSpec.by_traffic`), checks a junction
        against."""
        return tuple(
            (side, self.sight(side)) for side in SIGHT_SIDES if self.sight(side).is_set
        )

    @property
    def needs_sight(self) -> bool:
        """Whether the segment asks for a sight distance: the search needs
        the map's point cloud map."""
        return any(self.sight(side).is_set for side in (*SIGHT_SIDES, *TRAFFIC_NAMES))

    def crossing(self, approach: str) -> str:
        """The wanted :data:`TRISTATE` for crossing traffic from *approach*."""
        # Any other approach still reaches getattr(), and raises as it did.
        if approach == "left":
            return str(self.crossing_from_left)
        if approach == "right":
            return str(self.crossing_from_right)
        if approach == "opposite":
            return str(self.crossing_from_opposite)
        return str(getattr(self, f"crossing_from_{approach}"))

    def approach(self, approach: str) -> str:
        """The wanted :data:`TRISTATE` for a way in from *approach*."""
        # As crossing(): any other approach reaches getattr(), and raises.
        if approach == "left":
            return str(self.approach_from_left)
        if approach == "right":
            return str(self.approach_from_right)
        if approach == "opposite":
            return str(self.approach_from_opposite)
        return str(getattr(self, f"approach_from_{approach}"))


_LANE_KEYS = {
    "kind",
    "length",
    "lanes_left",
    "lanes_right",
    "lanes_kerb",
    "lanes_offside",
    "opposite_lane",
    "opposite_lane_gap",
    "shape",
    "stop_line",
    "traffic_light_stop_line",
    "private",
    "speed_limit",
    "crosswalk",
}
_JUNCTION_KEYS = {
    "kind",
    "turn",
    "traffic_light",
    "traffic_light_arrow",
    "crossing_from_left",
    "crossing_from_right",
    "crossing_from_opposite",
    "approach_from_left",
    "approach_from_right",
    "approach_from_opposite",
    "crossing_from_kerb",
    "crossing_from_offside",
    "approach_from_kerb",
    "approach_from_offside",
    "form",
    "crosswalk_entry",
    "crosswalk_exit",
    "paths",
    "length",
    "private",
}
#: The junction keys that are a sight distance.
SIGHT_KEYS: tuple[str, ...] = tuple(
    f"sight_{side}" for side in (*SIGHT_SIDES, *TRAFFIC_NAMES)
)
_JUNCTION_KEYS.update(SIGHT_KEYS)
#: The keys of a route segment that are a range of metres, whose bounds may
#: be expressions over a document's parameters.
SEGMENT_LENGTH_KEYS: tuple[str, ...] = ("length", *SIGHT_KEYS)


def _parse_paths(where: str, raw: Any) -> tuple[JunctionPathSpec, ...]:
    """A junction segment's ``paths``: a list of ``{approach, turn[, before,
    after, path, crosses, private]}``."""
    if raw is None:
        return ()
    if not isinstance(raw, Sequence) or isinstance(raw, str):
        raise ValueError(f"{where} must be a list, got {raw!r}")
    out: list[JunctionPathSpec] = []
    for i, item in enumerate(raw):
        at = f"{where}[{i}]"
        if not isinstance(item, Mapping):
            raise ValueError(f"{at} must be a mapping, got {item!r}")
        unknown = sorted(
            set(item)
            - {
                "approach",
                "turn",
                "before",
                "after",
                "path",
                "crosses",
                "private",
                "width_m",
            }
        )
        if unknown:
            raise ValueError(f"{at}: a path does not take {unknown}")
        approach = _choice(
            f"{at}.approach", item.get("approach"), PATH_APPROACHES, None
        )
        turn = _choice(f"{at}.turn", item.get("turn"), PATH_TURNS, None)
        before = Range.parse(f"{at}.before", item.get("before"))
        after = Range.parse(f"{at}.after", item.get("after"))
        raw_path = item.get("path")
        which: Optional[int] = None
        if raw_path is not None:
            if (
                isinstance(raw_path, bool)
                or not isinstance(raw_path, int)
                or raw_path < 1
            ):
                raise ValueError(f"{at}.path counts paths from 1, got {raw_path!r}")
            which = int(raw_path)
        out.append(
            JunctionPathSpec(
                approach=approach,
                turn=turn,
                before=before,
                after=after,
                path=which,
                crosses=_tristate(f"{at}.crosses", item.get("crosses")),
                private=_tristate(f"{at}.private", item.get("private")),
                width_m=_width(f"{at}.width_m", item.get("width_m")),
            )
        )
    return tuple(out)


def _parse_segment(index: int, raw: Any) -> "LaneSegmentSpec | JunctionSegmentSpec":
    where = f"segments[{index}]"
    if not isinstance(raw, Mapping):
        raise ValueError(f"{where} must be a mapping, got {raw!r}")
    kind_value = raw.get("kind")
    kind = kind_value.strip() if isinstance(kind_value, str) else None
    if kind == "lane":
        unknown = sorted(set(raw) - _LANE_KEYS)
        if unknown:
            raise ValueError(f"{where}: a lane segment does not take {unknown}")
        shape = _choice(f"{where}.shape", raw.get("shape"), SHAPES, "any")
        length = Range.parse(f"{where}.length", raw.get("length"))
        if (length.min or 0.0) < 0.0:
            raise ValueError(f"{where}.length.min must not be negative")
        if length.max is not None and length.max <= 0.0:
            raise ValueError(f"{where}.length.max must be positive")
        if (
            length.max is None
            and length.min is not None
            and length.min > DEFAULT_SEGMENT_MAX_M
        ):
            # With no max the segment is grown to DEFAULT_SEGMENT_MAX_M at
            # most, so a longer min could never be met (#2551).
            raise ValueError(
                f"{where}.length.min {length.min:g} m is above the"
                f" {DEFAULT_SEGMENT_MAX_M:g} m a lane segment with no max is"
                " grown to; set length.max too"
            )

        def lanes(key: str) -> Range:
            return Range.parse(f"{where}.{key}", raw.get(key), whole=True)

        speed_limit = Range.parse(f"{where}.speed_limit", raw.get("speed_limit"))
        if (speed_limit.min or 0.0) < 0.0 or (
            speed_limit.max is not None and speed_limit.max < 0.0
        ):
            raise ValueError(f"{where}.speed_limit must not be negative")
        opposite_lane = _tristate(f"{where}.opposite_lane", raw.get("opposite_lane"))
        gap = Range.parse(f"{where}.opposite_lane_gap", raw.get("opposite_lane_gap"))
        if (gap.min or 0.0) < 0.0 or (gap.max is not None and gap.max < 0.0):
            raise ValueError(f"{where}.opposite_lane_gap must not be negative")
        if gap.is_set and opposite_lane == "no":
            # A gap is measured to an opposite lane, so a lanelet without
            # one holds no range: the segment could never match.
            raise ValueError(
                f"{where}: opposite_lane_gap measures the way to an opposite"
                ' lane, so it cannot go with opposite_lane: "no"'
            )

        return _one_naming(
            where,
            LaneSegmentSpec(
                length=length,
                lanes_left=lanes("lanes_left"),
                lanes_right=lanes("lanes_right"),
                lanes_kerb=lanes("lanes_kerb"),
                lanes_offside=lanes("lanes_offside"),
                opposite_lane=opposite_lane,
                opposite_lane_gap=gap,
                shape=shape,
                stop_line=_tristate(f"{where}.stop_line", raw.get("stop_line")),
                traffic_light_stop_line=_tristate(
                    f"{where}.traffic_light_stop_line",
                    raw.get("traffic_light_stop_line"),
                ),
                private=_tristate(f"{where}.private", raw.get("private")),
                speed_limit=speed_limit,
                crosswalk=_tristate(f"{where}.crosswalk", raw.get("crosswalk")),
            ),
        )
    if kind == "junction":
        unknown = sorted(set(raw) - _JUNCTION_KEYS)
        if unknown:
            raise ValueError(f"{where}: a junction segment does not take {unknown}")
        if raw.get("turn") == U_TURN:
            raise ValueError(
                f"{where}.turn: the ego does not make a U-turn; u_turn is for "
                "another vehicle's path through the junction (paths: "
                "[{approach: ..., turn: u_turn}])"
            )
        turn = _choice(f"{where}.turn", raw.get("turn"), TURNS, "any")
        form = _choice(f"{where}.form", raw.get("form"), FORMS, "any")
        values: dict[str, Any] = {
            key: _tristate(f"{where}.{key}", raw.get(key))
            for key in _JUNCTION_KEYS
            - {"kind", "turn", "form", "paths", "length", *SIGHT_KEYS}
        }
        for key in SIGHT_KEYS:
            sight = Range.parse(f"{where}.{key}", raw.get(key))
            if (sight.min or 0.0) < 0.0:
                raise ValueError(f"{where}.{key}.min must not be negative")
            # A sight distance is measured SIGHT_MAX_M down an approach at
            # most (lane_sight), so a min above it, or a max below 0, could
            # never be met -- and the search would measure every junction
            # for no match (#3730).  A bare number is that min and max.
            if sight.min is not None and sight.min > SIGHT_MAX_M:
                raise ValueError(
                    f"{where}.{key}.min {sight.min:g} m is above the"
                    f" {SIGHT_MAX_M:g} m a sight distance is measured to"
                )
            if sight.max is not None and sight.max < 0.0:
                raise ValueError(f"{where}.{key}.max must not be negative")
            values[key] = Range(*sight_bounds(sight.min, sight.max))
        length = Range.parse(f"{where}.length", raw.get("length"))
        if (length.min or 0.0) < 0.0:
            raise ValueError(f"{where}.length.min must not be negative")
        if length.max is not None and length.max <= 0.0:
            raise ValueError(f"{where}.length.max must be positive")
        return _one_naming(
            where,
            JunctionSegmentSpec(
                turn=turn,
                form=form,
                paths=_parse_paths(f"{where}.paths", raw.get("paths")),
                length=length,
                **values,
            ),
        )
    raise ValueError(f"{where}.kind must be 'lane' or 'junction', got {kind_value!r}")


#: How far (m) from a stop the ego may stand and still be at it.
EGO_STOP_REACH_M = 5.0


def ego_stop_depart_id(index: int) -> str:
    """The action id of the ego's departure from stop *index* (from 0).

    The :class:`~autoware_carla_scenario.actions.RoutingAction` that sends
    the ego on from ``route.ego_stops[index]`` once it has stood there its
    dwell: an ``action_state`` condition names it by this id, and no
    document action may have it (docs/logical_scenarios.md, #4138).
    """
    return f"ego_stop_{index}_depart"


@dataclass(frozen=True)
class EgoStopSpec:
    """A place along the route where the ego stops, and for how long.

    The ego is routed to it first; once it has stood still within
    :data:`EGO_STOP_REACH_M` of it (along the route) for ``dwell_s``, it is
    routed on, to the next stop or its goal: a route bus at a bus stop.

    Attributes:
        anchor: The named point ``ds`` counts from (see
            :func:`parse_anchor`); ``None`` the route's start.
        ds: Metres along the route from the anchor.
        offset: Metres off the lane's centreline, positive towards *side*:
            a stop towards the kerb.
        side: The side a positive *offset* is towards, one of
            :data:`PLACEMENT_SIDES` (``kerb`` in left- and right-hand
            traffic alike), as a ``lane`` route vertex's ``side``.
        dwell_s: Seconds the ego stands there.
    """

    anchor: Optional[str] = None
    ds: float = 0.0
    offset: float = 0.0
    side: str = "left"
    dwell_s: float = 10.0


_STOP_KEYS = {"anchor", "ds", "offset", "side", "dwell_s"}


def _finite(name: str, value: Any, default: float) -> float:
    """A finite number under *name*; null is *default*."""
    if value is None:
        return default
    if isinstance(value, bool) or (isinstance(value, str) and not value.strip()):
        raise ValueError(f"{name} must be a number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number, got {value!r}") from exc
    except OverflowError:
        raise ValueError(f"{name} must be finite, got {shown(value)}") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {shown(value)}")
    return number


def _placement_side(name: str, value: Any) -> str:
    """A placement's side a route search sets under *name*
    (:func:`parse_placement_side`); null is ``left``."""
    return "left" if value is None else parse_placement_side(name, value)


def _parse_ego_stops(raw: Any) -> tuple[EgoStopSpec, ...]:
    """The ``ego_stops`` of a route search, in the order the ego makes them."""
    if raw is None:
        return ()
    if not isinstance(raw, Sequence) or isinstance(raw, str):
        raise ValueError(f"ego_stops must be a list, got {raw!r}")
    stops = []
    for index, item in enumerate(raw):
        where = f"ego_stops[{index}]"
        if not isinstance(item, Mapping):
            raise ValueError(f"{where} must be a mapping, got {item!r}")
        unknown = sorted(set(item) - _STOP_KEYS)
        if unknown:
            raise ValueError(f"{where} does not take {unknown}")
        anchor = item.get("anchor")
        if anchor is not None:
            anchor = str(anchor).strip() or None
        if anchor is not None:
            parse_anchor(anchor)
        dwell = _finite(f"{where}.dwell_s", item.get("dwell_s"), 10.0)
        if dwell <= 0.0:
            raise ValueError(f"{where}.dwell_s must be positive, got {shown(dwell)}")
        stops.append(
            EgoStopSpec(
                anchor=anchor,
                ds=_finite(f"{where}.ds", item.get("ds"), 0.0),
                offset=_finite(f"{where}.offset", item.get("offset"), 0.0),
                side=_placement_side(f"{where}.side", item.get("side")),
                dwell_s=dwell,
            )
        )
    return tuple(stops)


#: What a route search's ``timeout`` takes (:class:`RouteTimeoutSpec`).
_TIMEOUT_KEYS = {"lane_speed_mps", "junction_speed_mps", "margin_s"}


@dataclass(frozen=True)
class RouteTimeoutSpec:
    """How long a case of a route search may run: worked out from its match.

    A fixed ``timeout_seconds`` is the time of the longest route the search
    can match, at the speed the ego drives it slowest -- or too short for a
    long junction crossed at a turn's speed, which times out a run that was
    on its way.  With a ``timeout``, the expansion writes each case's own
    ``scenario.timeout_seconds``: *margin_s*, plus the time to drive the
    match from the ego's spawn to its goal at *lane_speed_mps* along its lane
    segments and *junction_speed_mps* through its junctions, plus every ego
    stop's ``dwell_s``.

    Attributes:
        lane_speed_mps: The speed a lane segment is driven at, at least (m/s).
        junction_speed_mps: The speed a junction is crossed at, at least (m/s).
        margin_s: Seconds added for what the speeds leave out: starting off,
            slowing down to the goal, waiting at a light.
    """

    lane_speed_mps: float
    junction_speed_mps: float
    margin_s: float = 0.0

    def seconds(
        self,
        segments: Sequence["RouteSegmentMatch"],
        start: float,
        end: float,
        dwell_s: float = 0.0,
    ) -> float:
        """The timeout of a match of *segments* driven from route s *start*
        to *end*, with *dwell_s* seconds of stops on the way.

        Raises:
            ValueError: If the timeout is not finite: each setting is, but a
                huge ``margin_s`` or a tiny speed can still make the sum (or a
                segment's length over its speed) overflow to infinity (#4608).
        """
        seconds = self.margin_s + dwell_s
        for segment in segments:
            length = max(0.0, min(segment.end, end) - max(segment.start, start))
            speed = (
                self.junction_speed_mps
                if segment.kind == "junction"
                else self.lane_speed_mps
            )
            seconds += length / speed
        if not math.isfinite(seconds):
            raise ValueError(
                "sweep.route.timeout gives a match a timeout that is not "
                f"finite ({shown(seconds)} s); lower timeout.margin_s or raise "
                "timeout.lane_speed_mps and timeout.junction_speed_mps"
            )
        return seconds


def _parse_route_timeout(raw: Any) -> Optional[RouteTimeoutSpec]:
    """A route search's ``timeout``; ``None`` (the document's own timeout)
    when it is missing or null."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(f"timeout must be a mapping, got {raw!r}")
    unknown = sorted(set(raw) - _TIMEOUT_KEYS)
    if unknown:
        raise ValueError(f"timeout does not take {unknown}")

    def speed(name: str) -> float:
        if raw.get(name) is None:
            raise ValueError(f"timeout.{name} is required")
        value = _finite(f"timeout.{name}", raw.get(name), 0.0)
        if value <= 0.0:
            raise ValueError(f"timeout.{name} must be positive, got {shown(value)}")
        return value

    return RouteTimeoutSpec(
        lane_speed_mps=speed("lane_speed_mps"),
        junction_speed_mps=speed("junction_speed_mps"),
        margin_s=_distance("timeout.margin_s", raw.get("margin_s")),
    )


#: The ``offset`` of a ``lane`` or ``crossing`` route pose that rides its road
#: user in the middle of the room the ego leaves on the kerb side
#: (:attr:`RouteSearchSpec.kerb_pass`).
KERB_PASS = "kerb_pass"

#: The case key a route search with ``kerb_offset`` gives each case of a
#: match the kerb's largest distance from the route's centreline under
#: (:attr:`RouteSearchSpec.kerb_offset`).
KERB_OFFSET_KEY = "scenario.route.kerb_offset_m"

#: The case key a route search with ``speed_limit`` gives each case of a
#: match the lowest posted speed limit (km/h) of the road the ego starts on
#: under (:attr:`RouteSearchSpec.speed_limit`).
SPEED_LIMIT_KEY = "scenario.route.speed_limit_kmh"

#: The case key a route match gives each case where each of its segments
#: ends, metres from the route's start (:meth:`RouteMatch.to_config`): a
#: relation reads one element, ``scenario.route.segment_ends[i]`` (#4551).
SEGMENT_ENDS_KEY = "scenario.route.segment_ends"


@dataclass(frozen=True)
class KerbPassSpec:
    """A road user that passes the ego on its kerb side, and the room it needs.

    A cyclist overtaking the ego from behind on the kerb side (the left
    hook at a junction, a bus at its stop) keeps *clearance_m* from the
    ego, box to box.  With the ego *ego_offset_m* from its lane's
    centreline towards the kerb, the room the pair need on the kerb side of
    the centreline is ``ego_offset_m + ego_width_m / 2 + clearance_m +
    width_m`` (:attr:`need_m`): a match whose drivable room
    there (:func:`~.frame.kerb_room`) is less, on the ego's lanes from
    *from_anchor* to *to_anchor* outside junctions, is skipped
    (:func:`~.frame.kerb_pass_fits`).  A ``lane`` or ``crossing`` route
    pose with ``offset=kerb_pass`` rides the road user in the middle of the
    room that leaves it (:meth:`offset_m`).

    Attributes:
        width_m: The road user's width (m): the most its ``size.width``
            range lets it be.
        clearance_m: The gap (m) it keeps from the ego, box to box.
        ego_width_m: The ego's width (m): the route search's
            ``ego_width_m``.
        ego_offset_m: How far (m) the ego is from its lane's centreline
            towards *side* while it is passed: a bus pulled in at its
            stop (``ego_stops``' ``offset`` with ``side: kerb``), passed on
            the kerb side.  0 by default: on the centreline.
        from_anchor: Where along the route the pass may start (an anchor,
            :func:`parse_anchor`); ``None``: the ego's spawn.  Held to the
            spawn when it is before it.
        to_anchor: Where it ends; ``None``: the ego's goal (the route's
            end without one).  Held to the goal when it is past it.
        from_ds: Metres along the route from *from_anchor* the stretch
            starts at (negative: back from it), as an ego stop's ``ds``
            counts from its anchor; needs *from_anchor*.
        to_ds: Likewise from *to_anchor*.
        side: The side of the ego it passes on: ``kerb`` (default), or
            ``opposite`` -- one overtaking a bus that pulls out of its stop
            -- as the map names them by its traffic
            (:data:`PASS_SIDES`).  *ego_offset_m* is towards this side.
    """

    width_m: float
    clearance_m: float
    ego_width_m: float
    from_anchor: Optional[str] = None
    to_anchor: Optional[str] = None
    ego_offset_m: float = 0.0
    from_ds: float = 0.0
    to_ds: float = 0.0
    side: str = "kerb"

    @property
    def need_m(self) -> float:
        """The room (m) the ego and the road user need on the kerb side of
        the lane's centreline."""
        return self._inner_m + self.width_m

    @property
    def _inner_m(self) -> float:
        """How far (m) from the lane's centreline the road user's room
        starts: the ego's kerb-side side, plus the clearance."""
        return self.ego_offset_m + 0.5 * self.ego_width_m + self.clearance_m

    def offset_m(self, room_m: Optional[float]) -> float:
        """The road user's offset (m) from the lane's centreline, kerb-wards:
        the middle of the free room, from the ego's side plus the clearance
        (``ego_offset_m + ego_width_m / 2 + clearance_m``) out to *room_m*.
        Never nearer the ego than that plus ``width_m / 2``, the
        middle at the least room (:attr:`need_m`), which is also what a room
        the map does not bound (``None``: in a junction) takes."""
        inner = self._inner_m
        least = inner + 0.5 * self.width_m
        if room_m is None:
            return least
        return max(least, 0.5 * (inner + room_m))


_KERB_PASS_KEYS = {
    "width_m",
    "clearance_m",
    "ego_offset_m",
    "from_anchor",
    "from_ds",
    "to_anchor",
    "to_ds",
    "side",
}

#: The sides a kerb pass is on (:attr:`KerbPassSpec.side`), named by the
#: traffic.
PASS_SIDES: tuple[str, ...] = ("kerb", "opposite")


def _parse_kerb_pass(raw: Any, ego_width_m: Optional[float]) -> Optional[KerbPassSpec]:
    """A route search's ``kerb_pass`` (:class:`KerbPassSpec`); ``None`` when
    missing or null.

    Raises:
        ValueError: On one that is not a mapping, with an unknown key, a
            missing or bad width or clearance, an anchor that is none, or
            no ``ego_width_m`` to measure it from.
    """
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(f"kerb_pass must be a mapping, got {raw!r}")
    unknown = sorted(set(raw) - _KERB_PASS_KEYS)
    if unknown:
        raise ValueError(f"kerb_pass does not take {unknown}")
    width = _width("kerb_pass.width_m", raw.get("width_m"))
    if width is None:
        raise ValueError("kerb_pass.width_m is required")
    if raw.get("clearance_m") is None:
        raise ValueError("kerb_pass.clearance_m is required")
    clearance = _distance("kerb_pass.clearance_m", raw.get("clearance_m"))
    ego_offset = _distance("kerb_pass.ego_offset_m", raw.get("ego_offset_m"))
    anchors: list[Optional[str]] = []
    offsets: list[float] = []
    for end in ("from", "to"):
        key = f"{end}_anchor"
        anchor = raw.get(key)
        if anchor is not None:
            anchor = str(anchor).strip() or None
        if anchor is not None:
            try:
                parse_anchor(anchor)
            except ValueError as exc:
                raise ValueError(f"kerb_pass.{key}: {exc}") from None
        ds = _finite(f"kerb_pass.{end}_ds", raw.get(f"{end}_ds"), 0.0)
        if ds and anchor is None:
            # Without an anchor the end is the spawn (the goal), not a point
            # a distance counts from.
            raise ValueError(f"kerb_pass.{end}_ds needs kerb_pass.{key}")
        anchors.append(anchor)
        offsets.append(ds)
    side = _placement_side("kerb_pass.side", raw.get("side") or "kerb")
    if side not in PASS_SIDES:
        raise ValueError(
            f"kerb_pass.side must be one of {list(PASS_SIDES)}, got {raw.get('side')!r}"
        )
    if ego_width_m is None:
        raise ValueError(
            "kerb_pass needs ego_width_m: the room on the kerb side is the "
            "ego's half width, the clearance and the road user's width"
        )
    return KerbPassSpec(
        width_m=width,
        clearance_m=clearance,
        ego_width_m=ego_width_m,
        from_anchor=anchors[0],
        to_anchor=anchors[1],
        ego_offset_m=ego_offset,
        from_ds=offsets[0],
        to_ds=offsets[1],
        side=side,
    )


@dataclass(frozen=True)
class RouteSearchSpec:
    """A route search: the segment pattern, and how the ego is put on a match.

    Attributes:
        segments: The pattern, in driving order.
        ego_spawn_s: Where the ego spawns, in metres along the route from its
            start.
        ego_spawn_d_lane: How many same-direction lanes across from the route
            the ego spawns (``+1`` one towards *ego_spawn_side*, ``-1`` one
            away; ``0`` on the route), as a ``lane`` route vertex's
            ``d_lane``: an ego that must change lanes to follow the route to
            its goal.
        ego_spawn_side: The side a positive *ego_spawn_d_lane* is towards,
            one of :data:`PLACEMENT_SIDES` (``kerb`` in left- and right-hand
            traffic alike), as a ``lane`` route vertex's ``side``.
        ego_goal: Whether the ego's goal is the route's end.
        ego_goal_margin: How far before the route's end the goal is (m).
        match_index: Which match a run that was not expanded takes.
        max_matches: How many matches the search returns at most; with
            an ``accept`` (the matches a case is made of), how many it
            accepts (:func:`~.search.find_route_matches`).
        seed: ``None`` keeps the matches in their sorted order; a number
            shuffles them with it (deterministically) before ``max_matches``
            cuts the list, for a sample spread over the map.
        ego_stops: Where along the route the ego stops on its way to its
            goal, in order, ahead of its spawn (:class:`EgoStopSpec`).
        timeout: How each case's ``scenario.timeout_seconds`` is worked out
            from its match (:class:`RouteTimeoutSpec`); ``None`` leaves the
            document's own.
        ego_width_m: The width (m) of the ego the route has to hold: a
            specified ego's, or the box of the vehicle the ego is driven as
            (#4295, #4306).  A match on which a lane the ego drives in
            between its spawn and its goal, outside junctions, is narrower
            than this cannot place the ego (:func:`~.frame.ego_placement`): no
            vehicle that wide is driven inside its lane there.  ``None``
            checks no width.
        road_user_width_m: The width (m) of the widest road user the
            scenario drives along the ego's own lanes (a vehicle ahead of it
            or behind): the most a ``size.width`` range lets it be, or its
            width.  A match on which a lane of the route between the ego's
            spawn and its goal, outside junctions, is narrower than this
            cannot place that road user (:func:`~.frame.road_users_fit`).
            ``None`` checks no width.
        ego_length_m: The length (m) of the ego the route has to stop: a
            specified ego's, or the box of the vehicle the ego is driven as,
            set the same way.  The route's end and the ego's goal are kept
            half of it, plus the gap the driver may settle short of its stop,
            short of where the ego stops for a traffic light
            (:func:`~.stop_index.light_clearance_m`): where its origin, which
            the route's checks measure, comes to rest with its front at the
            line.  ``None`` takes the driver's nominal 4.7 m car.
        kerb_pass: A road user passing the ego on its kerb side, and the
            room a match must have for it (:class:`KerbPassSpec`); ``None``
            checks no room.  Needs *ego_width_m*.
        ego_minimum_turning_radius_m: How tight the ego turns (m): the
            circle its outer front wheel's centre draws at full lock, as a
            specified ego's ``minimum_turning_radius_m`` gives it.  A match
            whose route bends tighter, between the ego's spawn and its goal,
            junctions included, than the ego's rear axle's centre can follow
            (:attr:`ego_path_radius_m`) cannot place the ego
            (:func:`~.frame.ego_placement`): the driver finds no plan it can
            drive there.  ``None`` checks no bend.
        ego_wheelbase_m: The ego's wheelbase (m), with *ego_wheel_tread_m*
            turning *ego_minimum_turning_radius_m* into the rear axle's
            circle; ``None`` gives none.
        ego_wheel_tread_m: The ego's front track (m), centre to centre;
            given with *ego_wheelbase_m* or not at all.
        kerb_offset: Whether each case of a match is given how far the kerb
            is from the route's centreline, at most, over the route's first
            segment from the ego's spawn to the segment's end
            (:func:`~.positions.kerb_offset_m`), as
            ``scenario.route.kerb_offset_m`` (:data:`KERB_OFFSET_KEY`): a
            value ``sweep.relations`` can read, such as how far across the
            ego has to move to pass a vehicle stopped at the kerb.
        speed_limit: Whether each case of a match is given the lowest
            posted speed limit (km/h) of the road the ego starts on, from its
            spawn along the route's first segment to the first junction or
            the segment's end (:func:`~.positions.start_speed_limit_kmh`),
            as ``scenario.route.speed_limit_kmh`` (:data:`SPEED_LIMIT_KEY`):
            what ``sweep.relations`` bound the ego's initial speed by, in
            place of a first segment's ``speed_limit`` range that drops
            every slower road.  A match with no posted limit there is
            skipped.
        anchors: The anchors whose route s needs the map
            (:func:`anchor_needs_map`) that the scenario's actions,
            conditions and assertions read
            (:meth:`~autoware_carla_scenario.authoring.models.ScenarioDocument.route_search_dict`).
            A match on which one of them does not resolve
            (:func:`~.positions.route_anchor_s`) cannot run the scenario, and
            is skipped as one the ego cannot be placed on is
            (:func:`~autoware_carla_scenario.sweeper.expand.find_placed_route_matches`).
    """

    segments: tuple["LaneSegmentSpec | JunctionSegmentSpec", ...]
    ego_spawn_s: float = 0.0
    ego_spawn_d_lane: int = 0
    ego_spawn_side: str = "left"
    ego_goal: bool = True
    ego_goal_margin: float = 0.0
    match_index: int = 0
    max_matches: int = DEFAULT_MAX_MATCHES
    seed: Optional[int] = None
    ego_stops: tuple[EgoStopSpec, ...] = ()
    timeout: Optional[RouteTimeoutSpec] = None
    ego_width_m: Optional[float] = None
    road_user_width_m: Optional[float] = None
    ego_length_m: Optional[float] = None
    kerb_pass: Optional[KerbPassSpec] = None
    ego_minimum_turning_radius_m: Optional[float] = None
    ego_wheelbase_m: Optional[float] = None
    ego_wheel_tread_m: Optional[float] = None
    kerb_offset: bool = False
    speed_limit: bool = False
    anchors: tuple[str, ...] = ()

    @property
    def ego_path_radius_m(self) -> Optional[float]:
        """The tightest circle (m) the ego's rear axle's centre draws -- the
        path the STL driver bounds (``limits.max_curvature_per_m``), worked
        out as a preview gives it the driver (:func:`rear_axle_radius_m`):
        what a route must bend no tighter than.  ``None`` without
        :attr:`ego_minimum_turning_radius_m`."""
        if self.ego_minimum_turning_radius_m is None:
            return None
        return rear_axle_radius_m(
            self.ego_minimum_turning_radius_m,
            self.ego_wheelbase_m,
            self.ego_wheel_tread_m,
        )

    def timeout_seconds(self, match: "RouteMatch") -> Optional[float]:
        """The timeout of a case on *match* (:attr:`timeout`), from the
        ego's spawn to its goal (the route's end less ``ego_goal_margin``,
        or the route's end without a goal); ``None`` without a ``timeout``."""
        if self.timeout is None or not match.segments:
            return None
        end = match.segments[-1].end
        if self.ego_goal:
            end = max(0.0, end - self.ego_goal_margin)
        dwell = sum(stop.dwell_s for stop in self.ego_stops)
        return self.timeout.seconds(match.segments, self.ego_spawn_s, end, dwell)

    @property
    def needs_sight(self) -> bool:
        """Whether a junction segment asks for a sight distance."""
        return any(
            isinstance(s, JunctionSegmentSpec) and s.needs_sight for s in self.segments
        )

    @property
    def junction_count(self) -> int:
        """How many junction segments the pattern has."""
        return sum(1 for s in self.segments if s.kind == "junction")

    def by_traffic(
        self, traffic_side: Callable[[], Optional[str]]
    ) -> "RouteSearchSpec":
        """This search with every side its segments name by the traffic
        (:data:`TRAFFIC_NAMES`) named by the left and the right, where
        opposite traffic keeps to the side *traffic_side* returns
        (:meth:`~.geometry.MapFeatures.traffic_side`), asked only when a
        segment names one: what the search matches on a map.  The search
        itself when none does.

        Raises:
            ValueError: A segment names a side by the traffic and
                *traffic_side* returns ``None``.
        """
        segments = tuple(
            _named_by_direction(s, traffic_side, f"segments[{i}]")
            for i, s in enumerate(self.segments)
        )
        if all(new is old for new, old in zip(segments, self.segments)):
            return self
        return replace(self, segments=segments)


_SEARCH_KEYS = {
    "segments",
    "ego_spawn_s",
    "ego_spawn_d_lane",
    "ego_spawn_side",
    "ego_goal",
    "ego_goal_margin",
    "match_index",
    "max_matches",
    "seed",
    "ego_stops",
    "timeout",
    "ego_width_m",
    "road_user_width_m",
    "ego_length_m",
    "kerb_pass",
    "ego_minimum_turning_radius_m",
    "ego_wheelbase_m",
    "ego_wheel_tread_m",
    "kerb_offset",
    "speed_limit",
    "anchors",
}


def parse_route_search(raw: Mapping[str, Any]) -> RouteSearchSpec:
    """Read a route search from its ``sweep.route`` mapping.

    Raises:
        ValueError: On anything that is not a well-formed search, saying what.
    """
    if not isinstance(raw, Mapping):
        raise ValueError(f"a route search must be a mapping, got {raw!r}")
    unknown = sorted(set(raw) - _SEARCH_KEYS)
    if unknown:
        raise ValueError(f"a route search does not take {unknown}")
    # Only a missing key or null has no segments: false or 0 is not a list
    # (#2134).
    segments_raw = raw.get("segments")
    if segments_raw is None:
        segments_raw = []
    if not isinstance(segments_raw, Sequence) or isinstance(segments_raw, str):
        raise ValueError("route segments must be a list")
    if not segments_raw:
        raise ValueError("a route search needs at least one segment")
    segments = tuple(_parse_segment(i, s) for i, s in enumerate(segments_raw))
    spawn_s = _distance("ego_spawn_s", raw.get("ego_spawn_s"))
    margin = _distance("ego_goal_margin", raw.get("ego_goal_margin"))
    match_index = _search_number("match_index", raw.get("match_index"))
    if match_index is None:
        match_index = 0
    if match_index < 0:
        raise ValueError("match_index must not be negative")
    max_matches = _search_number("max_matches", raw.get("max_matches"))
    if max_matches is None:
        max_matches = DEFAULT_MAX_MATCHES
    if not 1 <= max_matches <= MAX_MATCHES_LIMIT:
        raise ValueError(f"max_matches must be between 1 and {MAX_MATCHES_LIMIT}")
    goal = raw.get("ego_goal")
    ego_width = _ego_width(raw.get("ego_width_m"))
    turning = _ego_turning(raw)
    kerb_offset = raw.get("kerb_offset")
    speed_limit = raw.get("speed_limit")
    return RouteSearchSpec(
        segments=segments,
        ego_spawn_s=spawn_s,
        ego_spawn_d_lane=_search_number("ego_spawn_d_lane", raw.get("ego_spawn_d_lane"))
        or 0,
        ego_spawn_side=_placement_side("ego_spawn_side", raw.get("ego_spawn_side")),
        # Strictly: "false" hands over no goal, "ture" is refused (#1756).
        ego_goal=True if goal is None else check_flag("ego_goal", goal),
        ego_goal_margin=margin,
        match_index=match_index,
        max_matches=max_matches,
        seed=_search_number("seed", raw.get("seed")),
        ego_stops=_parse_ego_stops(raw.get("ego_stops")),
        timeout=_parse_route_timeout(raw.get("timeout")),
        ego_width_m=ego_width,
        road_user_width_m=_width("road_user_width_m", raw.get("road_user_width_m")),
        ego_length_m=_width("ego_length_m", raw.get("ego_length_m")),
        kerb_pass=_parse_kerb_pass(raw.get("kerb_pass"), ego_width),
        ego_minimum_turning_radius_m=turning[0],
        ego_wheelbase_m=turning[1],
        ego_wheel_tread_m=turning[2],
        kerb_offset=False
        if kerb_offset is None
        else check_flag("kerb_offset", kerb_offset),
        speed_limit=False
        if speed_limit is None
        else check_flag("speed_limit", speed_limit),
        anchors=_parse_search_anchors(raw.get("anchors")),
    )


def _parse_search_anchors(raw: Any) -> tuple[str, ...]:
    """The ``anchors`` of a route search: a list of anchors
    (:func:`parse_anchor`), each kept once, in order; null is none."""
    if raw is None:
        return ()
    if not isinstance(raw, Sequence) or isinstance(raw, str):
        raise ValueError(f"anchors must be a list, got {raw!r}")
    anchors: list[str] = []
    for index, item in enumerate(raw):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"anchors[{index}] must be an anchor, got {item!r}")
        anchor = item.strip()
        parse_anchor(anchor)
        if anchor not in anchors:
            anchors.append(anchor)
    return tuple(anchors)


def rear_axle_radius_m(
    radius_m: float,
    wheelbase_m: Optional[float] = None,
    wheel_tread_m: Optional[float] = None,
) -> float:
    """The circle (m) a vehicle's rear axle's centre draws at full lock,
    from its *radius_m*, the outer front wheel's centre's.

    With the wheelbase *L* and the front track *T*, ``sqrt(R^2 - L^2) -
    T / 2``: the rear axle's centre is on the circle the front wheel's is a
    wheelbase ahead of, half the track in.  Without either (or with a radius
    no longer than the wheelbase, which no vehicle turns), *radius_m* itself:
    the larger circle, so a vehicle held to it is held no tighter than it
    can turn.  As a preview gives the STL driver its bound
    (``authoring.preview.preview_policy_settings``).

    Raises:
        ValueError: The three leave the rear axle's centre no circle.
    """
    if wheelbase_m is None or wheel_tread_m is None or radius_m <= wheelbase_m:
        return radius_m
    rear = math.sqrt(radius_m * radius_m - wheelbase_m * wheelbase_m)
    rear -= wheel_tread_m / 2.0
    if rear <= 0.0:
        raise ValueError(
            f"a {radius_m:g} m turning radius for a {wheelbase_m:g} m wheelbase "
            f"and a {wheel_tread_m:g} m track turns no circle: it leaves the "
            "rear axle's centre none"
        )
    return rear


def _ego_turning(
    raw: Mapping[str, Any],
) -> tuple[Optional[float], Optional[float], Optional[float]]:
    """``(ego_minimum_turning_radius_m, ego_wheelbase_m, ego_wheel_tread_m)``
    of a route search: each ``None`` or finite and above 0; the wheelbase and
    the track together or neither, and only with the radius, which must be
    longer than the wheelbase and leave the rear axle a circle
    (:func:`rear_axle_radius_m`)."""
    radius = _width(
        "ego_minimum_turning_radius_m", raw.get("ego_minimum_turning_radius_m")
    )
    wheelbase = _width("ego_wheelbase_m", raw.get("ego_wheelbase_m"))
    tread = _width("ego_wheel_tread_m", raw.get("ego_wheel_tread_m"))
    if (wheelbase is None) != (tread is None):
        raise ValueError(
            "ego_wheelbase_m and ego_wheel_tread_m go together: the rear "
            "axle's circle needs both"
        )
    if wheelbase is None:
        return radius, None, None
    if radius is None:
        raise ValueError(
            "ego_wheelbase_m and ego_wheel_tread_m need "
            "ego_minimum_turning_radius_m: they say how tight the ego turns "
            "only with it"
        )
    assert tread is not None
    if radius <= wheelbase:
        raise ValueError(
            f"ego_minimum_turning_radius_m ({radius:g} m) must be longer than "
            f"ego_wheelbase_m ({wheelbase:g} m): the outer front wheel is a "
            "wheelbase ahead of the rear axle"
        )
    try:
        rear_axle_radius_m(radius, wheelbase, tread)
    except ValueError as error:
        raise ValueError(f"ego_minimum_turning_radius_m: {error}") from None
    return radius, wheelbase, tread


def _ego_width(value: Any) -> Optional[float]:
    """The ego's width (m) a route search reads: ``None`` when missing or
    null; else finite and above 0 (no boolean, no blank)."""
    return _width("ego_width_m", value)


def _width(name: str, value: Any) -> Optional[float]:
    """A width (m) a route search reads under *name*: ``None`` when missing
    or null; else finite and above 0 (no boolean, no blank)."""
    if value is None:
        return None
    if isinstance(value, bool) or (isinstance(value, str) and not value.strip()):
        raise ValueError(f"{name} must be a number, got {value!r}")
    try:
        size = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {value!r}") from None
    if not math.isfinite(size) or size <= 0.0:
        raise ValueError(f"{name} must be finite and above 0, got {value!r}")
    return size


def _search_number(name: str, value: Any) -> Optional[int]:
    """A whole number a route search sets under *name*; ``None`` (the
    default) only when it is missing or null.

    A blank string is refused, as ``odd.sampler.whole_number_setting``
    refuses it: a Hydra override such as ``sweep.route.max_matches=`` must not
    silently leave the default in place (#2266).
    """
    if value is None:
        return None
    number = _whole_number(name, value)
    if number is None:  # A blank string, which no whole number is.
        raise ValueError(f"{name} must be a whole number, got {shown(value)}")
    return number


def _blank(value: Any) -> bool:
    """Whether a route search left *value* unset (``None`` or a blank string)."""
    return value is None or (isinstance(value, str) and not value.strip())


def _distance(name: str, value: Any) -> float:
    """A finite, non-negative distance (m) the search reads; null is ``0``.

    ``float()`` alone lets a NaN through (every comparison with it is false)
    and an infinity, so both are refused here, with the field's name, as the
    authoring model refuses them. Only null is the default: ``float()`` also
    reads ``true`` as 1 m, so a YAML boolean is refused, and so is a blank
    (#2143).
    """
    if value is None:
        return 0.0
    if isinstance(value, bool) or (isinstance(value, str) and not value.strip()):
        raise ValueError(f"{name} must be a number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number, got {value!r}") from exc
    except OverflowError:
        # An int too big for a float (10**400): not finite (#1652).
        raise ValueError(f"{name} must be finite, got {shown(value)}") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if number < 0.0:
        raise ValueError(f"{name} must not be negative, got {value!r}")
    return number


#: What reading a value as a number, or comparing it with one, raises when
#: the value is no such number: no such method (TypeError), a value it
#: refuses (ValueError), or one out of range (ArithmeticError: OverflowError,
#: and decimal's InvalidOperation).  Anything else is a bug, and propagates.
_NOT_A_NUMBER = (TypeError, ValueError, ArithmeticError)


def _whole_number(name: str, value: Any) -> Optional[int]:
    """A whole number the search reads (``2`` or ``2.0``); unset is ``None``.

    ``int()`` alone truncates ``2.7`` to ``2`` and reads ``True`` as ``1``;
    both are refused here, as the authoring model refuses them.  A whole
    number is returned exact -- an integer (numpy's, a 0-d integer array,
    anything with ``__index__``), a ``Decimal``, a ``Fraction``, or text
    (bytes read as ASCII text) such as ``"9007199254740993.0"`` -- not
    rounded through a float, which holds integers exactly only up to 2**53
    (#4097).
    """
    original = value

    def refused() -> ValueError:
        return ValueError(f"{name} must be a whole number, got {shown(original)}")

    if _blank(value):
        return None
    if isinstance(value, bool):
        raise refused()
    if isinstance(value, int):
        return value
    if isinstance(value, (bytes, bytearray)):
        # float() and int() read ASCII bytes as their text: so does this.
        try:
            value = bytes(value).decode("ascii")
        except UnicodeDecodeError:
            raise refused() from None
    if getattr(getattr(value, "dtype", None), "kind", None) == "b" or (
        # numpy's ndim is an int; a stand-in's (a mock's) is not (#1906).
        isinstance(getattr(value, "ndim", 0), int) and getattr(value, "ndim", 0) != 0
    ):
        # numpy's bool_ (or a 0-d bool array), which float() takes as 0 or
        # 1 (#1902); and an array of one element, which the numpy on Python
        # 3.10 (2.2) still converts (#1904).
        raise refused()
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            pass
    else:
        # An integer by __index__ -- numpy's, a 0-d integer array -- taken
        # exactly.  Every bool is refused above, so True never gets here.
        try:
            return operator.index(value)
        except _NOT_A_NUMBER:
            pass
    try:
        # Refuses an object with only __int__, as master did.
        number = float(value)
    except _NOT_A_NUMBER:
        # OverflowError: too big for a float, but no int (Fraction(10**400))
        # (#1652).
        raise refused() from None
    if not math.isfinite(number) or not number.is_integer():
        raise refused()
    whole = _exact_whole(value, number)
    if whole is None:
        raise refused()
    return whole


def _exact_whole(value: Any, number: float) -> Optional[int]:
    """*value*, which ``float()`` read as the finite whole *number*, as the
    int it is exactly; ``None`` when it is no whole number after all (#4097).

    Text is read again as a ``Decimal`` (``"460.0"``, ``"4.6e2"``,
    ``"1_000.0"``): one with a fraction the float rounded away
    (``"9007199254740992.5"``), or that ``Decimal`` cannot read
    (``"1e-9999999999999999999"``, which the float rounded to 0), is
    ``None``.  Anything else is its own ``int()``, unless its own ``__eq__``
    says that is not the value.
    """
    if isinstance(value, str):
        try:
            exact = decimal.Decimal(value.strip())
        except _NOT_A_NUMBER:
            return None
        if exact != exact.to_integral_value():
            return None
        return int(exact)
    try:
        whole = int(value)
    except _NOT_A_NUMBER:
        # The one way to the float: reached only for a value float() reads
        # and int() does not (one with __float__ alone), which says no more.
        return int(number)
    # The value's own __eq__, not ==: int's NotImplemented would fall back
    # to identity, a False that says nothing.
    equals: Any = type(value).__eq__
    try:
        same = equals(value, whole)
    except _NOT_A_NUMBER:
        return whole  # A comparison that fails says nothing against int().
    if getattr(getattr(same, "dtype", None), "kind", None) == "b" and (
        getattr(same, "ndim", None) == 0
    ):
        same = bool(same)  # numpy's bool_, from a 0-d array or a numpy float
    # False: a fraction the float rounded away (Decimal("9007199254740992.5"));
    # NotImplemented (no __eq__ of its own) says nothing against int().
    return None if same is False else whole


# ---------------------------------------------------------------------------
# A match
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RouteSegmentMatch:
    """Where one segment of the pattern lies on a match.

    Attributes:
        kind: ``lane`` or ``junction``.
        start: Route s it starts at (m).
        end: Route s it ends at (m).
        lanelet_ids: The lanelets it covers, in driving order.
        turn: A junction segment's ``turn_direction``; empty for a lane.
    """

    kind: str
    start: float
    end: float
    lanelet_ids: tuple[int, ...]
    turn: str = ""

    @property
    def length(self) -> float:
        """Its length along the route (m)."""
        return self.end - self.start


@dataclass(frozen=True)
class RouteMatch:
    """A concrete route on one map: the answer to a :class:`RouteSearchSpec`.

    Attributes:
        lanelet_ids: Consecutive lanelets (each follows the one before in the
            routing graph), in driving order.
        start_s: Where on the first lanelet the route starts (m along it).
        end_s: Where on the last lanelet it ends (m along it).
        segments: Each segment of the pattern, in order; together they cover
            the route.
        index: Which match of its search this is (informational).
    """

    lanelet_ids: tuple[int, ...]
    start_s: float
    end_s: float
    segments: tuple[RouteSegmentMatch, ...]
    index: int = 0

    @property
    def length(self) -> float:
        """The route's length (m): where its last segment ends."""
        return self.segments[-1].end if self.segments else 0.0

    @property
    def junctions(self) -> tuple[RouteSegmentMatch, ...]:
        """The junction segments, in order: what ``junction:K`` counts."""
        return tuple(s for s in self.segments if s.kind == "junction")

    def junction(self, index: int) -> RouteSegmentMatch:
        """Junction segment *index* (from 0).

        Raises:
            ValueError: If the route has no such junction.
        """
        junctions = self.junctions
        if not 0 <= index < len(junctions):
            raise ValueError(
                f"the route has {len(junctions)} junction(s); there is no junction "
                f"{index}"
            )
        return junctions[index]

    def anchor_s(self, anchor: Optional[str]) -> float:
        """Route s of a named point (:func:`parse_anchor`); ``None`` is ``start``.

        Raises:
            ValueError: On an anchor that names something the route lacks.
        """
        kind, index, end = parse_anchor(anchor or "start")
        if kind == "cross" or end in _MAP_ANCHORS:
            raise ValueError(
                f"anchor {anchor!r} is placed on the map, not by the route's "
                "segments alone: resolve it on the route's frame "
                "(route.positions.route_anchor_s)"
            )
        if kind == "start":
            return 0.0
        if kind == "end":
            return self.length
        if kind == "segment":
            if not 0 <= index < len(self.segments):
                raise ValueError(
                    f"anchor {anchor!r}: the route has {len(self.segments)} segment(s)"
                )
            segment = self.segments[index]
        else:
            segment = self.junction(index)
        return segment.start if end in ("start", "entry") else segment.end

    # -- carried through Hydra ---------------------------------------------

    def to_config(self) -> dict[str, Any]:
        """The match as the ``scenario.route`` keys an expanded run is given."""
        return {
            "index": self.index,
            "lanelet_ids": list(self.lanelet_ids),
            "start_s": round(self.start_s, 4),
            "end_s": round(self.end_s, 4),
            "segment_kinds": [s.kind for s in self.segments],
            "segment_ends": [round(s.end, 4) for s in self.segments],
            "segment_lanelet_counts": [len(s.lanelet_ids) for s in self.segments],
            "junction_turns": [s.turn for s in self.segments if s.kind == "junction"],
        }

    @classmethod
    def from_config(cls, raw: Mapping[str, Any]) -> Optional["RouteMatch"]:
        """The match ``scenario.route`` holds, or ``None`` when it holds none.

        Only an absent or null key is its default (no lanelets, ``0``): a
        whole number is ``2``, ``2.0`` or ``"2"`` -- not ``2.5``, which
        ``int()`` truncated, a boolean or a blank, as every whole-number
        setting a run reads (:func:`_whole_number`) -- and a list key is a
        list, not a string, which would be read a character at a time
        (#2143).

        A segment kind is ``lane`` or ``junction``, and each segment ends no
        earlier than it starts (where the one before ends, the first at 0):
        what :meth:`to_config` writes (#2266).  A number is finite, and
        ``start_s`` and ``end_s``, metres along their lanelets, are not
        negative (#2551).

        Raises:
            ValueError: On keys that do not describe one route, naming the
                key of a value that is not a number, not finite, not a whole
                number or not a list, of a segment kind that is none, of a
                segment end below its start, and of a negative ``start_s``
                or ``end_s``.
        """

        def whole(key: str, value: Any) -> int:
            # The rule of every whole-number setting (_whole_number): no
            # truncated 2.5, boolean or blank; refused by its key (#1660,
            # #2143).
            number: Optional[int] = None
            try:
                number = _whole_number(key, value)
            except ValueError:
                number = None
            if number is None:
                raise ValueError(
                    f"scenario.route.{key}: {shown(value)} is not a whole number"
                )
            return number

        def items(key: str) -> list[Any]:
            # A list key's items; absent or null is none (#2143).
            value = raw.get(key)
            if value is None:
                return []
            if isinstance(value, (str, bytes)) or isinstance(value, Mapping):
                raise ValueError(f"scenario.route.{key}: {shown(value)} is not a list")
            try:
                return list(value)
            except TypeError:
                raise ValueError(
                    f"scenario.route.{key}: {shown(value)} is not a list"
                ) from None

        def given(key: str, default: Any) -> Any:
            # The key's value; *default* only when absent or null (#2143).
            value = raw.get(key)
            return default if value is None else value

        def number(key: str, value: Any) -> float:
            # float() as before; what it cannot read, refused by its key
            # (#1660), and a boolean, which it read as 0 or 1 (#2143).
            if isinstance(value, bool):
                raise ValueError(
                    f"scenario.route.{key}: {shown(value)} is not a number"
                )
            result = 0.0
            try:
                result = float(value)
            except (TypeError, ValueError):
                raise ValueError(
                    f"scenario.route.{key}: {shown(value)} is not a number"
                ) from None
            except OverflowError:
                raise ValueError(
                    f"scenario.route.{key}: {shown(value)} is not finite"
                ) from None
            # nan and inf read as floats but are no distance: nan passes
            # every comparison below (#2551).
            if not math.isfinite(result):
                raise ValueError(f"scenario.route.{key}: {shown(value)} is not finite")
            return result

        def distance(key: str) -> float:
            # Where on its lanelet the route starts or ends: metres along it,
            # never before its start (#2551).
            value = number(key, given(key, 0.0))
            if value < 0.0:
                raise ValueError(
                    f"scenario.route.{key}: {shown(value)} is negative; it is "
                    "metres along the lanelet"
                )
            return value

        lanelet_ids = [whole("lanelet_ids", v) for v in items("lanelet_ids")]
        if not lanelet_ids:
            return None
        kinds: list[str] = []
        for i, v in enumerate(items("segment_kinds")):
            # Only what a match's segments are: "Junction" would leave the
            # route with no junctions (#2266).
            if str(v) not in ("lane", "junction"):
                raise ValueError(
                    f"scenario.route.segment_kinds[{i}]: {shown(v)} is not "
                    "'lane' or 'junction'"
                )
            kinds.append(str(v))
        ends = [number("segment_ends", v) for v in items("segment_ends")]
        for i, end in enumerate(ends):
            # Each segment starts where the one before ends, the first at 0:
            # an end below that would be a segment of negative length (#2266).
            begin = ends[i - 1] if i else 0.0
            if end < begin:
                raise ValueError(
                    f"scenario.route.segment_ends[{i}]: {shown(end)} is below "
                    f"the segment's start, {shown(begin)}"
                )
        counts = [
            whole("segment_lanelet_counts", v) for v in items("segment_lanelet_counts")
        ]
        turns = [str(v) for v in items("junction_turns")]
        if not (len(kinds) == len(ends) == len(counts)) or not kinds:
            raise ValueError(
                "scenario.route: segment_kinds, segment_ends and "
                "segment_lanelet_counts must be lists of one length"
            )
        if sum(counts) != len(lanelet_ids):
            raise ValueError(
                "scenario.route: segment_lanelet_counts must add up to the "
                f"{len(lanelet_ids)} lanelets of the route"
            )
        if len(turns) != kinds.count("junction"):
            raise ValueError("scenario.route: one junction_turns entry per junction")
        segments: list[RouteSegmentMatch] = []
        start, first, turn_iter = 0.0, 0, iter(turns)
        for kind, end, count in zip(kinds, ends, counts):
            segments.append(
                RouteSegmentMatch(
                    kind=kind,
                    start=start,
                    end=end,
                    lanelet_ids=tuple(lanelet_ids[first : first + count]),
                    turn=next(turn_iter) if kind == "junction" else "",
                )
            )
            start, first = end, first + count
        return cls(
            lanelet_ids=tuple(lanelet_ids),
            start_s=distance("start_s"),
            end_s=distance("end_s"),
            segments=tuple(segments),
            index=whole("index", given("index", 0)),
        )


# ---------------------------------------------------------------------------
# Anchors
# ---------------------------------------------------------------------------

#: ``start``, ``end``, ``segment:K:start|end``, ``junction:K:entry|exit|centre|stop``,
#: ``segment:K:crosswalk``
#: or ``cross:K:<approach>[:<turn>[:<path>]]`` (a path only after a turn
#: other than ``any``: :func:`parse_anchor` refuses ``any:<path>``).
ANCHOR_PATTERN = re.compile(
    r"^(?:(start|end)|(segment):(\d+):(start|end|crosswalk)"
    r"|(junction):(\d+):(entry|exit|centre|stop)"
    rf"|(cross):(\d+):((?:{'|'.join(PATH_APPROACHES)})"
    rf"(?::(?:{'|'.join((*PATH_TURNS, 'any'))})(?::[1-9]\d*)?)?))$"
)

#: The anchors whose route s needs the map, not only the match: where another
#: path crosses the route, the junction's centre, the stop line the route
#: stops at going into it, a lane segment's crosswalk (:func:`anchor_needs_map`).
_MAP_ANCHORS = ("cross", "centre", "stop", "crosswalk")


def parse_anchor(anchor: str) -> tuple[str, int, str]:
    """``(kind, index, end)`` of an anchor; ``start``/``end`` give index ``-1``.

    ``cross:K:<approach>[:<turn>[:<path>]]`` gives ``("cross", K,
    "<approach>[:<turn>[:<path>]]")`` (:func:`parse_cross`), and
    ``junction:K:centre`` ``("junction", K, "centre")`` (and ``junction:K:stop``
    ``("junction", K, "stop")``).

    Raises:
        ValueError: On text that is not an anchor, and on a ``cross`` anchor
            counting a path with no turn (``cross:K:<approach>:any:<path>``).
    """
    match = ANCHOR_PATTERN.match(str(anchor).strip())
    if match is None:
        raise ValueError(
            f"{anchor!r} is not a route anchor: write start, end, "
            "segment:K:start, segment:K:end, segment:K:crosswalk, junction:K:entry, junction:K:exit, "
            "junction:K:centre, junction:K:stop or cross:K:<approach>[:<turn>[:<path>]]"
        )
    # These groups always matched.
    if match.group(1):
        return str(match.group(1)), -1, ""
    if match.group(2):
        return "segment", int(match.group(3)), str(match.group(4))
    if match.group(5):
        return "junction", int(match.group(6)), str(match.group(7))
    end = str(match.group(10))
    _check_cross_path(f"anchor {anchor!r}", end)
    return "cross", int(match.group(9)), end


def _check_cross_path(where: str, end: str) -> None:
    """Refuse a ``cross`` anchor's *end* counting a path with no turn
    (``<approach>:any:<path>``): the paths through a junction are counted
    within one turn, as :class:`~autoware_carla_scenario.trajectory.RouteCrossingPose`
    refuses a path without a turn."""
    parts = end.split(":")
    if len(parts) > 2 and parts[1] == "any":
        raise ValueError(
            f"{where}: a path through a junction is counted within a turn; "
            f"name the turn ({', '.join(PATH_TURNS)}) before path {parts[2]}, "
            "or leave the path out"
        )


def parse_cross(end: str) -> tuple[str, Optional[str], Optional[int]]:
    """``(approach, turn, path)`` of a ``cross`` anchor's *end*
    (``"<approach>[:<turn>[:<path>]]"``, :func:`parse_anchor`): the turn
    ``None`` for any (left out, or ``any``), the path ``None`` when left out
    -- as a :class:`~autoware_carla_scenario.trajectory.RouteCrossingPose`
    with that approach, turn and path picks its path.

    Raises:
        ValueError: On a path with no turn (``"<approach>:any:<path>"``).
    """
    _check_cross_path(f"cross anchor end {end!r}", end)
    parts = end.split(":")
    approach = parts[0]
    turn: Optional[str] = None
    if len(parts) > 1 and parts[1] != "any":
        turn = parts[1]
    path: Optional[int] = None
    if len(parts) > 2:
        path = int(parts[2])
    return approach, turn, path


def anchor_needs_map(anchor: Optional[str]) -> bool:
    """Whether *anchor*'s route s needs the map's geometry
    (``cross:...``, ``junction:K:centre``, ``junction:K:stop``,
    ``segment:K:crosswalk``), not only the
    match's segments:
    resolved by :func:`~autoware_carla_scenario.route.positions.route_anchor_s`.
    """
    if anchor is None or not str(anchor).strip():
        return False
    kind, _index, end = parse_anchor(anchor)
    return kind in _MAP_ANCHORS or end in _MAP_ANCHORS


def anchor_problem(
    anchor: Optional[str],
    segment_count: int,
    junction_count: int,
    segment_kinds: Optional[Sequence[str]] = None,
) -> Optional[str]:
    """Why *anchor* names nothing on a pattern of that shape, or ``None``.

    Given the pattern's *segment_kinds* (``"lane"`` / ``"junction"``, every
    segment in order), a ``segment:K:crosswalk`` anchor is also refused when
    segment ``K`` is no lane segment: only a lane segment has a crosswalk of
    its own (:meth:`~.frame.RouteFrame.lane_crosswalks`), as a
    ``crosswalk segment=K`` vertex needs one (#4292).
    """
    if anchor is None or not str(anchor).strip():
        return None
    try:
        kind, index, end = parse_anchor(anchor)
    except ValueError as exc:
        return str(exc)
    if kind == "segment" and index >= segment_count:
        return f"anchor {anchor!r}: the route has {segment_count} segment(s)"
    if (
        kind == "segment"
        and end == "crosswalk"
        and segment_kinds is not None
        and index < len(segment_kinds)
        and segment_kinds[index] != "lane"
    ):
        return (
            f"anchor {anchor!r}: the route search's segment {index} is no "
            "lane segment"
        )
    if kind in ("junction", "cross") and index >= junction_count:
        return f"anchor {anchor!r}: the route has {junction_count} junction(s)"
    return None
