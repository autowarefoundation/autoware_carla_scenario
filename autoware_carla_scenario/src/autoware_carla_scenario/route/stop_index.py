"""The stop lines of a map, read once: one model every consumer asks (#3776).

A :class:`StopLineIndex` holds a :class:`StopLineRecord` per stop line and
lanelet it lies across, and answers one question,
:meth:`StopLineIndex.next_stop_line`: how far ahead of a point on a lane is
the next stop line of some kinds, along a given way or any way on.  Route
search (a lane segment's ``stop_line`` / ``traffic_light_stop_line``, a
junction's ``traffic_light``), goal placement, the sweeper's
``stop_line_offset`` binding and the stop-line measures all ask it, so they
cannot disagree about where a lane's stop line is.

What a record is:

* **kind**: :data:`TRAFFIC_LIGHT` (an element :meth:`~.geometry.MapFeatures.is_traffic_light`
  names), :data:`STOP_SIGN` (a ``traffic_sign`` whose sign type is one of
  :data:`STOP_SIGN_TYPES`; any other sign is no stop line), :data:`ROAD_MARKING`
  (a ``road_marking`` referring to a ``stop_line``) or :data:`DETECTION_AREA`.
  Every line of the element counts, not its first only.  A ``stop_line``
  line string no element refers to is none: Autoware does not stop there.
* **where**: the lanelet the line lies across and how far along it.  An
  element names the lanelets it regulates, which are not always the ones
  its line lies on: a line before the start of the lanelet owning it is
  read on the lanelet before (where the lane leading in ends), one past its
  end on the lanelet after.
* **at the junction entry** (:attr:`StopLineRecord.entry_m` set): a line on
  a junction lanelet (``turn_direction`` tagged, no approach lane:
  :func:`~..lanelet_junction.is_junction_lanelet`) is the stop line of the
  lane leading into the junction when it
  lies before the first point where the way through the junction meets a
  lanelet of another approach (anywhere along a way that meets none; and
  always within :data:`ENTRY_FALLBACK_M` of the junction's start).  The way
  is read over all its junction lanelets, so a line at the entry of a
  second, short one counts too.  A line further in belongs to the junction
  itself (:attr:`StopLineRecord.inside_junction`), and no consumer here
  reads it.

Where a lane segment ends at a stop line (:meth:`StopLineIndex.ending_at`)
is read from the map's association, not by a distance: a line tied to the
way into the junction the segment leads into (a junction entry line, or a
line on the lane leading in whose element that lane or the junction's first
lanelet holds) wherever it lies along that lane -- the junction's first
lanelet read with its twins (:meth:`StopLineIndex.twins`: the other junction
lanelets leaving that lane that turn the same way, of which a map may have
only one hold the light); any other line only between
the place an ego stopping at it rests (:func:`light_clearance_m`) short of
the segment's end and that end.

The index also holds each lanelet's traffic lights that have no stop line at
all (:meth:`StopLineIndex.lights_without_line`): a vehicle stops for one at
the end of the lanelet it regulates.
"""

from __future__ import annotations

import heapq
import itertools
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable, Iterator, Optional, Sequence, Union

from ..trajectory.relative_lane import _centreline, _start_heading
from ..utils.stop_line import attr_get

if TYPE_CHECKING:
    from lanelet2.core import ConstLanelet, RegulatoryElement

    from .geometry import MapFeatures

__all__ = [
    "DETECTION_AREA",
    "ENTRY_FALLBACK_M",
    "ROAD_MARKING",
    "STOP_KINDS",
    "STOP_LINE_KINDS",
    "NOMINAL_EGO_LENGTH_M",
    "STOP_GAP_M",
    "STOP_SIGN",
    "STOP_SIGN_TYPES",
    "TRAFFIC_LIGHT",
    "UNSIGNALISED_KINDS",
    "StopLineAhead",
    "StopLineIndex",
    "StopLineRecord",
    "light_clearance_m",
    "stop_line_kind",
]

TRAFFIC_LIGHT = "traffic_light"
STOP_SIGN = "stop_sign"
ROAD_MARKING = "road_marking"
DETECTION_AREA = "detection_area"
#: Every kind of stop line a record can be.
STOP_LINE_KINDS = frozenset({TRAFFIC_LIGHT, STOP_SIGN, ROAD_MARKING, DETECTION_AREA})
#: The stop lines a vehicle stops at: a detection area's is not one -- the
#: vehicle stops there only for an obstacle in the area, which this model
#: does not see.
STOP_KINDS = frozenset({TRAFFIC_LIGHT, STOP_SIGN, ROAD_MARKING})
#: Which kind a line two elements share is read as: the first of these.
_RANK = {TRAFFIC_LIGHT: 0, STOP_SIGN: 1, ROAD_MARKING: 2, DETECTION_AREA: 3}
#: The stop lines no traffic light governs that a vehicle stops at.
UNSIGNALISED_KINDS = frozenset({STOP_SIGN, ROAD_MARKING})

#: The sign types (a ``traffic_sign`` element's ``sign_type``, else the
#: ``subtype`` of the sign it refers to) of a stop sign: Autoware's, and
#: Lanelet2's German one.  An unknown type is no stop sign.
STOP_SIGN_TYPES = frozenset({"stop_sign", "stop", "de206"})

#: How far (m) short of the stop it plans a vehicle may come to rest for a
#: red light: stl_driver's default ``liveness_stop_gap_m``, which the
#: framework cannot import (it does not depend on the driver); a test checks
#: the two agree.  The driver stops the front bumper at the line, so the
#: front rests between this short of the line and the line.
STOP_GAP_M = 1.0
#: The length (m) of the ego when a route search names none
#: (``route.ego_length_m``): stl_driver's nominal ego (``ego_length_m``), the
#: car it drives when the session declares no box; a test checks the two
#: agree.
NOMINAL_EGO_LENGTH_M = 4.7
#: How far (m) into a junction a line lies at its entry, whatever the way
#: through it meets.
ENTRY_FALLBACK_M = 2.0
#: How far apart (m) two junction lanelets may start, heading the same way
#: (:func:`~.geometry.approach_of`), and be ways in from one approach: a few
#: lane widths.
_ABREAST_M = 12.0
#: How near (m) its own end another way through a junction may cross a
#: junction lanelet and be leaving there rather than crossing it.
_LEAVING_M = 3.0
#: Floating-point slack (m) on where a line lies against a lanelet's ends.
_ON_LINE_M = 0.1
#: The most lanelets :meth:`StopLineIndex.next_stop_line` walks along any
#: way on, so a dense map ends the walk.
_MAX_WALK = 64


@dataclass(frozen=True)
class StopLineRecord:
    """A stop line, on one lanelet it lies across."""

    kind: str
    """One of :data:`STOP_LINE_KINDS`."""
    element_id: int
    """The regulatory element it is the stop line of."""
    line_id: int
    """Its line string."""
    lanelet_id: int
    """The lanelet it lies across."""
    s: float
    """How far along that lanelet (m), where its middle projects."""
    inside_junction: bool
    """On a junction lanelet, past its entry: the junction's own line."""
    entry_m: Optional[float]
    """At a junction's entry -- on a junction lanelet, before the way
    through the junction meets a conflicting lanelet: the stop line of the
    lane leading in -- how far into the junction it lies (m, along its
    way); ``None`` anywhere else."""
    points: tuple[tuple[float, float], ...]
    """Its points, in the Lanelet2 map's frame."""


@dataclass(frozen=True)
class StopLineAhead:
    """The answer of :meth:`StopLineIndex.next_stop_line`."""

    distance: float
    """How far (m) from where the search started to the line (to the
    junction's entry for an entry line, when asked ``boundary``)."""
    record: StopLineRecord
    way: tuple[int, ...]
    """The lanelets walked, from the first to the record's."""


#: Where a line was read: the index of a lanelet of the way asked about, or
#: the lanelet ids walked to it past the way's end.
_Where = Union[int, tuple[int, ...]]
#: A line held as the nearest of its kind: how far ahead, the order it was
#: read in (the first of two as near wins), its record, where.
_Candidate = tuple[float, int, StopLineRecord, _Where]


def light_clearance_m(ego_length_m: Optional[float] = None) -> float:
    """How far (m) before where a vehicle stops for a traffic light an ego
    *ego_length_m* long (:data:`NOMINAL_EGO_LENGTH_M` for ``None``) is still
    sure to come: how far a route's end, or its goal, is kept short of that
    place (:meth:`StopLineIndex.clear_of_lights`).

    What a route is checked against is the ego's actor origin
    (``route_progress`` projects ``actor.get_transform().location`` onto the
    route; ``entity_position_distance`` measures from ``get_location()``),
    and a CARLA vehicle's origin is at its box's centre, to within a few
    centimetres (a vehicle.mini.cooper's box centre is 0.046 m behind it).
    Stopping for a red light, the driver stops its front at the line and may
    settle up to :data:`STOP_GAP_M` short of that, so the origin comes to
    rest no further short of the line than half the ego's length plus that
    gap: 3.35 m for the nominal 4.7 m car, 5.09 m for a 8.184 m
    vehicle.fuso.mitsubishi.
    """
    length = NOMINAL_EGO_LENGTH_M if ego_length_m is None else ego_length_m
    return 0.5 * length + STOP_GAP_M


def _attribute(item: object, key: str) -> str:
    return attr_get(getattr(item, "attributes", None), key) or ""


def _sign_type(element: RegulatoryElement) -> str:
    """A ``traffic_sign`` element's sign type: its ``sign_type`` attribute,
    else the ``subtype`` of the first sign it refers to."""
    found = _attribute(element, "sign_type")
    if found:
        return found
    try:
        parameters = element.parameters
        if "refers" in parameters:
            for sign in parameters["refers"]:
                subtype = _attribute(sign, "subtype")
                if subtype:
                    return subtype
    except Exception:  # noqa: BLE001 -- lanelet2 raises its own
        pass
    return ""


def stop_line_kind(element: RegulatoryElement) -> Optional[str]:
    """The kind of stop line *element*'s lines are, or ``None`` for an
    element whose lines are no stop line (another sign, a crosswalk...)."""
    from .geometry import MapFeatures  # noqa: PLC0415 -- geometry imports this

    if MapFeatures.is_traffic_light(element):
        return TRAFFIC_LIGHT
    subtype = _attribute(element, "subtype")
    if subtype == "traffic_sign":
        return STOP_SIGN if _sign_type(element) in STOP_SIGN_TYPES else None
    if subtype == ROAD_MARKING:
        return ROAD_MARKING
    if subtype == DETECTION_AREA:
        return DETECTION_AREA
    return None


class StopLineIndex:
    """The stop lines of one map (:attr:`~.geometry.MapFeatures.stop_lines`),
    by the lanelet each lies across, sorted along it."""

    features: MapFeatures
    _on: dict[int, list[StopLineRecord]]
    _unlined: dict[int, list[RegulatoryElement]]
    _conflict_s: dict[int, Optional[float]]
    _entry_start: dict[int, Optional[float]]
    _elements: dict[int, RegulatoryElement]
    _held: dict[int, frozenset[int]]

    def __init__(self, features: MapFeatures) -> None:
        self.features = features
        self._conflict_s = {}
        self._entry_start = {}
        self._on = {}
        self._unlined = {}
        self._elements = {}
        self._held = {}
        self._build()

    # -- building ------------------------------------------------------------

    def _build(self) -> None:
        from ..utils.stop_line import regulatory_element_stop_lines  # noqa: PLC0415
        from .geometry import _line_s  # noqa: PLC0415 -- geometry imports this

        f = self.features
        placed: dict[tuple[int, int], tuple[str, int, int, int, float, tuple]] = {}
        for lanelet in sorted(f.map.laneletLayer, key=lambda ll: int(ll.id)):
            for element in lanelet.regulatoryElements:
                kind = stop_line_kind(element)
                if kind is None:
                    continue
                self._elements.setdefault(int(element.id), element)
                lines = regulatory_element_stop_lines(element, set())
                if not lines and kind == TRAFFIC_LIGHT:
                    self._unlined.setdefault(int(lanelet.id), []).append(element)
                for line in lines:
                    points = tuple((float(p.x), float(p.y)) for p in line)
                    if len(points) < 2:
                        continue
                    s = _line_s(lanelet, points, f.length(lanelet))
                    if math.isfinite(s):
                        across = [(lanelet, s)]
                    else:
                        # Before its start: on the lane leading in; past its
                        # end: on the one after.
                        others = f.previous(lanelet) if s < 0 else f.following(lanelet)
                        across = [
                            (other, _line_s(other, points, f.length(other)))
                            for other in others
                        ]
                    for where, at in across:
                        if not math.isfinite(at):
                            continue
                        key = (int(line.id), int(where.id))
                        held = placed.get(key)
                        if held is None or _RANK[kind] < _RANK[held[0]]:
                            placed[key] = (
                                kind,
                                int(element.id),
                                int(line.id),
                                int(where.id),
                                min(max(at, 0.0), f.length(where)),
                                points,
                            )
        on: dict[int, list[StopLineRecord]] = {}
        for kind, element_id, line_id, lanelet_id, s, points in placed.values():
            # A Lanelet, held as the routing graph's ConstLanelets are.
            crossed: ConstLanelet = f.map.laneletLayer[lanelet_id]
            entry_m: Optional[float] = None
            inside = False
            if f.is_junction(crossed):
                into = self._entry_m(crossed, s)
                inside = not math.isfinite(into)
                entry_m = None if inside else into
            on.setdefault(lanelet_id, []).append(
                StopLineRecord(
                    kind=kind,
                    element_id=element_id,
                    line_id=line_id,
                    lanelet_id=lanelet_id,
                    s=s,
                    inside_junction=inside,
                    entry_m=entry_m,
                    points=points,
                )
            )
        for records in on.values():
            records.sort(key=lambda r: (r.s, r.line_id))
        self._on = on

    def _entry_m(self, lanelet: ConstLanelet, s: float) -> float:
        """How far into its junction a line *s* along junction *lanelet*
        lies, when it is at the junction's entry; infinity when it is not."""
        start = self._entry_start_of(lanelet, set())
        if start is None:
            return math.inf
        into = start + s
        if into <= ENTRY_FALLBACK_M + _ON_LINE_M:
            return into
        conflict = self._first_conflict(lanelet)
        if conflict is None or s < conflict:
            return into
        return math.inf

    def _entry_start_of(self, lanelet: ConstLanelet, seen: set[int]) -> Optional[float]:
        """How far (m) along the way through its junction junction *lanelet*
        starts, the way meeting no conflicting lanelet before it; ``None``
        where every way in meets one first."""
        key = int(lanelet.id)
        if key in self._entry_start:
            return self._entry_start[key]
        if key in seen:
            return None
        seen.add(key)
        f = self.features
        before = f.previous(lanelet)
        found: Optional[float]
        if not before or any(not f.is_junction(p) for p in before):
            found = 0.0
        else:
            starts = []
            for previous in before:
                start = self._entry_start_of(previous, seen)
                if start is None:
                    continue
                conflict = self._first_conflict(previous)
                if conflict is None or conflict >= f.length(previous) - _ON_LINE_M:
                    starts.append(start + f.length(previous))
            found = min(starts) if starts else None
        self._entry_start[key] = found
        return found

    def _first_conflict(self, lanelet: ConstLanelet) -> Optional[float]:
        """How far (m) along junction *lanelet* its centreline first meets
        that of another way through the junction (a junction lanelet the
        routing graph says conflicts with it); ``None`` where it meets none.

        Left out: a way of the same approach -- forking off the same lane,
        or starting abreast of it heading the same way -- since the ways in
        from one approach start side by side at its stop line and may cross
        right past it; and a way met within :data:`_LEAVING_M` of its own
        end, which is leaving its junction there (where two junctions abut,
        one's exit is the other's mouth).
        """
        from .geometry import polyline_crossings, polyline_stations  # noqa: PLC0415

        key = int(lanelet.id)
        if key in self._conflict_s:
            return self._conflict_s[key]
        f = self.features
        siblings = {
            int(other.id) for p in f.previous(lanelet) for other in f.following(p)
        }
        own = _centreline(lanelet)
        stations = polyline_stations(own)
        first: Optional[float] = None
        for other in f.conflicting(lanelet):
            if (
                int(other.id) in siblings
                or not f.is_road(other)
                or not f.is_junction(other)
                or self._same_approach(lanelet, other)
            ):
                continue
            theirs = _centreline(other)
            along = polyline_stations(theirs)
            for i, fa, j, fb in polyline_crossings(own, theirs):
                if first is not None and stations[i] >= first:
                    break
                there = along[j] + fb * (along[j + 1] - along[j])
                if there >= along[-1] - _LEAVING_M:
                    continue
                at = stations[i] + fa * (stations[i + 1] - stations[i])
                if first is None or at < first:
                    first = at
        self._conflict_s[key] = first
        return first

    @staticmethod
    def _same_approach(lanelet: ConstLanelet, other: ConstLanelet) -> bool:
        """Whether *other* starts abreast of *lanelet* (within
        :data:`_ABREAST_M`), from the same approach
        (:func:`~.geometry.approach_of`)."""
        from .geometry import approach_of  # noqa: PLC0415

        a, b = _centreline(lanelet)[0], _centreline(other)[0]
        if math.hypot(a[0] - b[0], a[1] - b[1]) > _ABREAST_M:
            return False
        return approach_of(_start_heading(lanelet), _start_heading(other)) == "same"

    # -- reading -------------------------------------------------------------

    def on(
        self,
        lanelet_id: int,
        kinds: Optional[Iterable[str]] = STOP_KINDS,
        *,
        inside_junction: bool = False,
    ) -> list[StopLineRecord]:
        """The records of the lines of *kinds* (any kind: ``None``) lying
        across lanelet *lanelet_id*, along it: by default the lines a
        vehicle stops at.  A junction's own lines, past its entry, only
        with *inside_junction*."""
        wanted = None if kinds is None else frozenset(kinds)
        return [
            record
            for record in self._on.get(int(lanelet_id), ())
            if (wanted is None or record.kind in wanted)
            and (inside_junction or not record.inside_junction)
        ]

    def records(
        self,
        kinds: Optional[Iterable[str]] = STOP_KINDS,
        *,
        inside_junction: bool = False,
    ) -> list[StopLineRecord]:
        """Every record :meth:`on` gives, by lanelet id and then along it."""
        return [
            record
            for key in sorted(self._on)
            for record in self.on(key, kinds, inside_junction=inside_junction)
        ]

    def element(self, element_id: int) -> RegulatoryElement:
        """The regulatory element of the records with *element_id*."""
        return self._elements[int(element_id)]

    def lights_without_line(self, lanelet_id: int) -> list[RegulatoryElement]:
        """The traffic lights lanelet *lanelet_id* names that have no stop
        line at all: a vehicle stops for one at the lanelet's end."""
        return self._unlined.get(int(lanelet_id), [])

    def next_stop_line(
        self,
        way: Sequence[ConstLanelet],
        from_s: float = 0.0,
        *,
        kinds: Iterable[str] = STOP_KINDS,
        horizon: float = math.inf,
        then_any: bool = False,
        boundary: bool = False,
        reach: float = math.inf,
    ) -> Optional[StopLineAhead]:
        """The nearest stop line of *kinds* at or past *from_s* (m along
        *way*, from its first lanelet's start), no more than *horizon*
        beyond it, or ``None``.

        Along *way* and, with *then_any*, past its end along any way on (the
        nearest over every branch).  A line inside a junction, past its
        entry, is never one.  With *boundary* a line at a junction's entry
        is read where it governs, at the junction's entry: where the lane it
        ends meets the junction.  Past *way*, a lanelet starting more than
        *reach* beyond *from_s* is not read.
        """
        found = self._nearest(
            way, from_s, frozenset(kinds), horizon, then_any, boundary, reach
        )
        if not found:
            return None
        distance, _order, record, where = min(found.values(), key=lambda c: c[:2])
        return StopLineAhead(distance, record, self._way_to(way, where))

    def ending_at(
        self,
        lane: Sequence[ConstLanelet],
        end: float,
        clearance: float,
        *,
        into: Sequence[ConstLanelet] = (),
        then_any: bool = False,
        kinds: Iterable[str] = STOP_KINDS,
    ) -> dict[str, tuple[float, StopLineRecord]]:
        """The stop lines of *kinds* a lane segment over *lane*, ending *end*
        (m along it, from its first lanelet's start), ends at, going on along
        *into* (then, with *then_any*, any way on): by kind, the line nearest
        its end, with how far short of the end it is read (m, ``>= 0``).

        A segment ends at a line in two ways, neither a distance on the map:

        * **The line of the way in.**  Where the segment ends at the end of
          its last lanelet and that lanelet leads into a junction (the first
          lanelet of *into* is a junction lanelet; with no *into* and
          *then_any*, any junction lanelet following it): a junction entry
          line (:attr:`StopLineRecord.entry_m`, read at the junction's
          entry, the segment's end), and a line lying across the last
          lanelet whose element that lanelet or that junction lanelet holds
          -- the lane's own stop line, or the junction's drawn before its
          start (:meth:`_build` places a line before the start of the
          lanelet holding it on the lane leading in).  Such a line counts
          wherever along the last lanelet it lies.  With *into*, the
          junction lanelet's twins (:meth:`twins`: the others leaving the
          last lanelet that turn the same way) count as that junction
          lanelet: a line an element of one of them holds, across the last
          lanelet or at the twin's entry, is the line of this way in too.  A line an earlier
          lanelet's element spills onto it (drawn past that lanelet's end)
          is not tied to this way in.
        * **Any other line** counts lying no more than *clearance* short of
          the end (:func:`light_clearance_m`: how far short of a line the
          ego stopping at it comes to rest) and not past it.
        """
        wanted = frozenset(kinds)
        f = self.features
        start = max(0.0, end - clearance)
        best = {
            kind: (max(end - start - ahead.distance, 0.0), ahead.record)
            for kind, ahead in self.nearest_by_kind(
                [*lane, *into],
                start,
                kinds=wanted,
                horizon=end - start,
                then_any=then_any,
                boundary=True,
                reach=end - start,
            ).items()
        }
        if not lane:
            return best
        last = lane[-1]
        offset = math.fsum(f.length(ll) for ll in lane[:-1])
        if end < offset + f.length(last) - 1e-9:
            return best
        twins: list[ConstLanelet] = []
        if into:
            junction = [into[0]] if f.is_junction(into[0]) else []
            if junction:
                twins = self.twins(last, into[0])
                junction.extend(twins)
        elif then_any:
            junction = [ll for ll in f.following(last) if f.is_junction(ll)]
        else:
            junction = []
        if not junction:
            return best
        holders = self._held_by(last).union(*(self._held_by(j) for j in junction))
        for record in self.on(int(last.id), wanted):
            if record.element_id not in holders:
                continue
            short = end - (offset + record.s)
            held = best.get(record.kind)
            if held is None or short < held[0]:
                best[record.kind] = (max(short, 0.0), record)
        # A twin's line at the junction entry is read there: at the end.
        for twin in twins:
            for record in self.on(int(twin.id), wanted):
                if record.entry_m is None or record.element_id not in holders:
                    continue
                held = best.get(record.kind)
                if held is None or held[0] > 0.0:
                    best[record.kind] = (0.0, record)
        return best

    def twins(self, entry: ConstLanelet, junction: ConstLanelet) -> list[ConstLanelet]:
        """The other junction lanelets leaving *entry* that turn the way
        junction lanelet *junction* does (the same ``turn_direction``), by
        id: ways in alike, for the stop lines of the way in
        (:meth:`ending_at`).

        A Lanelet2 map may draw one movement as several near-identical
        junction lanelets from the same lane, only one of which holds the
        traffic light (or sign) whose stop line lies across that lane's end;
        a vehicle taking any of them stops at that line.  A junction lanelet
        turning another way is no twin: its light may be another's (an arrow
        for one turn only), and a lane may fork off to an unregulated turn.
        """
        f = self.features
        turn = f.turn(junction)
        key = int(junction.id)
        return sorted(
            (
                ll
                for ll in f.following(entry)
                if int(ll.id) != key and f.is_junction(ll) and f.turn(ll) == turn
            ),
            key=lambda ll: int(ll.id),
        )

    def _held_by(self, lanelet: ConstLanelet) -> frozenset[int]:
        """The ids of the regulatory elements *lanelet* holds."""
        key = int(lanelet.id)
        if key not in self._held:
            self._held[key] = frozenset(
                int(element.id) for element in lanelet.regulatoryElements
            )
        return self._held[key]

    def next_light_stop(
        self,
        way: Sequence[ConstLanelet],
        from_s: float = 0.0,
        *,
        horizon: float = math.inf,
    ) -> Optional[float]:
        """How far (m) past *from_s* (along *way*, as :meth:`next_stop_line`
        has it) a vehicle stops for a traffic light, along *way* and then any
        way on, no more than *horizon* beyond it; ``None`` for none.

        A light's stop line is read where it governs (*boundary*: a line at
        a junction's entry at that entry), and from past that entry where it
        lies.  A light with no stop line at all
        (:meth:`lights_without_line`) is stopped for where the lanelet it
        regulates is entered from the lane leading in: at the end of a lane's
        lanelet, at the entry of the junction a junction lanelet is in.
        """
        best = math.inf
        # Read at the entry it governs, else -- from past that entry -- where
        # it lies.
        for boundary in (True, False):
            found = self.next_stop_line(
                way,
                from_s,
                kinds=(TRAFFIC_LIGHT,),
                horizon=horizon,
                then_any=True,
                boundary=boundary,
            )
            if found is not None:
                best = min(best, found.distance)
        limit = from_s + horizon
        for lanelet, start, junction_from in self._lanelets_on(way, limit):
            if not self._unlined.get(int(lanelet.id)):
                continue
            if self.features.is_junction(lanelet):
                at = start if junction_from is None else junction_from
            else:
                at = start + self.features.length(lanelet)
            if from_s - 1e-9 <= at <= limit + 1e-9:
                best = min(best, at - from_s)
        return None if math.isinf(best) else best

    def clear_of_lights(
        self, way: Sequence[ConstLanelet], at: float, clearance: float
    ) -> float:
        """*at* (m along *way*), or as far back from it as keeps every place a
        vehicle stops for a traffic light ahead (:meth:`next_light_stop`) at
        least *clearance* beyond it (:func:`light_clearance_m`): as near the
        end of a route, or its goal, as a vehicle stopping for a red light
        still reaches.  May be negative: *way* holds no such place."""
        for _ in range(_MAX_WALK):
            distance = self.next_light_stop(way, max(at, 0.0), horizon=clearance)
            if distance is None or distance >= clearance - 1e-9:
                return at
            at = max(at, 0.0) + distance - clearance
            if at < 0.0:
                return at
        return at

    def _lanelets_on(
        self, way: Sequence[ConstLanelet], limit: float
    ) -> Iterator[tuple[ConstLanelet, float, Optional[float]]]:
        """Each lanelet of *way*, then of any way on starting no further than
        *limit* along it (at most :data:`_MAX_WALK` of them), as ``(lanelet,
        where it starts, where the junction it is in started)``."""
        f = self.features
        offset = 0.0
        junction_from: Optional[float] = None
        for lanelet in way:
            junction_from = self._junction_from(lanelet, offset, junction_from)
            yield lanelet, offset, junction_from
            offset += f.length(lanelet)
        if not way:
            return
        ids = tuple(int(lanelet.id) for lanelet in way)
        frontier = [(offset, 0, way[-1], ids, junction_from)]
        walked = 0
        while frontier and walked < _MAX_WALK:
            end, _, current, path, junction = heapq.heappop(frontier)
            for nxt in f.following(current):
                key = int(nxt.id)
                if key in path or not f.is_road(nxt) or end > limit + 1e-9:
                    continue
                walked += 1
                into = self._junction_from(nxt, end, junction)
                yield nxt, end, into
                heapq.heappush(
                    frontier, (end + f.length(nxt), walked, nxt, (*path, key), into)
                )

    def nearest_by_kind(
        self,
        way: Sequence[ConstLanelet],
        from_s: float = 0.0,
        *,
        kinds: Iterable[str] = STOP_KINDS,
        horizon: float = math.inf,
        then_any: bool = False,
        boundary: bool = False,
        reach: float = math.inf,
    ) -> dict[str, StopLineAhead]:
        """:meth:`next_stop_line` of each of *kinds* at once, in one walk:
        the nearest line of each kind found, by kind (a kind none is found
        of is left out)."""
        found = self._nearest(
            way, from_s, frozenset(kinds), horizon, then_any, boundary, reach
        )
        return {
            kind: StopLineAhead(distance, record, self._way_to(way, where))
            for kind, (distance, _order, record, where) in found.items()
        }

    def _nearest(
        self,
        way: Sequence[ConstLanelet],
        from_s: float,
        wanted: frozenset[str],
        horizon: float,
        then_any: bool,
        boundary: bool,
        reach: float,
    ) -> dict[str, _Candidate]:
        """The nearest line of each of *wanted* (:meth:`next_stop_line`)."""
        best: dict[str, _Candidate] = {}
        if not way:
            return best
        order = itertools.count()
        limit = from_s + horizon
        f = self.features
        offset = 0.0
        # Where the junction being walked through started, for *boundary*.
        junction_from: Optional[float] = None
        for i, lanelet in enumerate(way):
            junction_from = self._junction_from(lanelet, offset, junction_from)
            length = f.length(lanelet)
            # A lanelet ending before *from_s* holds no line at or past it.
            if offset + length >= from_s - 1e-9:
                self._read(
                    int(lanelet.id),
                    offset,
                    wanted,
                    from_s,
                    limit,
                    boundary,
                    best,
                    i,
                    order,
                )
            offset += length
        if then_any:
            self._walk_on(
                way,
                offset,
                junction_from,
                wanted,
                from_s,
                limit,
                min(limit, from_s + reach),
                boundary,
                best,
                order,
            )
        return best

    def _read(
        self,
        lanelet_id: int,
        offset: float,
        wanted: frozenset[str],
        from_s: float,
        limit: float,
        boundary: bool,
        best: dict[str, _Candidate],
        where: _Where,
        order: Iterator[int],
    ) -> None:
        """Keep, in *best*, each line of *wanted* on lanelet *lanelet_id*
        (starting *offset* along the way, reached by *where*) between
        *from_s* and *limit* that is nearer than the one of its kind held."""
        for record in self._on.get(lanelet_id, ()):
            if record.kind not in wanted or record.inside_junction:
                continue
            at = offset + record.s
            if boundary and record.entry_m is not None:
                at -= record.entry_m
            if at < from_s - 1e-9 or at > limit + 1e-9:
                continue
            held = best.get(record.kind)
            if held is None or at - from_s < held[0]:
                best[record.kind] = (at - from_s, next(order), record, where)

    @staticmethod
    def _way_to(way: Sequence[ConstLanelet], where: _Where) -> tuple[int, ...]:
        """The lanelet ids walked to a line read on *way*'s lanelet
        *where* (an index), or along the way on *where* (the ids)."""
        if isinstance(where, int):
            return tuple(int(lanelet.id) for lanelet in way[: where + 1])
        return where

    def _junction_from(
        self, lanelet: ConstLanelet, offset: float, before: Optional[float]
    ) -> Optional[float]:
        if not self.features.is_junction(lanelet):
            return None
        return offset if before is None else before

    def _walk_on(
        self,
        way: Sequence[ConstLanelet],
        offset: float,
        junction_from: Optional[float],
        wanted: frozenset[str],
        from_s: float,
        limit: float,
        reach: float,
        boundary: bool,
        best: dict[str, _Candidate],
        order: Iterator[int],
    ) -> None:
        """Read every lanelet past *way*'s last (whose end is *offset* along
        it) that can hold a line within *reach*, nearest first; at most
        :data:`_MAX_WALK` of them."""
        f = self.features
        # (where the lanelet ends along the way, order pushed, lanelet, the
        # way to it, where the junction it is in started).
        ids = tuple(int(lanelet.id) for lanelet in way)
        frontier = [(offset, 0, way[-1], ids, junction_from)]
        walked = 0
        while frontier and walked < _MAX_WALK:
            end, _, current, path, junction = heapq.heappop(frontier)
            for nxt in f.following(current):
                key = int(nxt.id)
                if key in path or not f.is_road(nxt):
                    continue
                into = self._junction_from(nxt, end, junction)
                first = end if not boundary or into is None else min(end, into)
                if first > reach + 1e-9:
                    continue
                walked += 1
                reached = (*path, key)
                self._read(
                    key, end, wanted, from_s, limit, boundary, best, reached, order
                )
                heapq.heappush(
                    frontier, (end + f.length(nxt), walked, nxt, reached, into)
                )

    def steps_from(
        self, lanelet: ConstLanelet, depth: int, kinds: Iterable[str] = STOP_KINDS
    ) -> list[StopLineRecord]:
        """The lines of *kinds* on *lanelet*, else on the first step of its
        successors (up to *depth* steps on) that has any; none inside a
        junction."""
        f = self.features
        frontier = [lanelet]
        visited = {int(lanelet.id)}
        for step in range(depth + 1):
            found = [
                record for current in frontier for record in self.on(current.id, kinds)
            ]
            if found or step == depth:
                return found
            following: list[ConstLanelet] = []
            for current in frontier:
                for nxt in f.following(current):
                    if int(nxt.id) not in visited:
                        visited.add(int(nxt.id))
                        following.append(nxt)
            frontier = following
            if not frontier:
                break
        return []
