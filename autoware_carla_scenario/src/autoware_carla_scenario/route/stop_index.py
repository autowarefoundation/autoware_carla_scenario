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
* **at the junction entry**: a line on a junction lanelet (``turn_direction``
  tagged) is the stop line of the lane leading into the junction when it
  lies before the first point where the way through the junction meets a
  lanelet of another approach (anywhere along a way that meets none; and
  always within :data:`ENTRY_FALLBACK_M` of the junction's start).  The way
  is read over all its junction lanelets, so a line at the entry of a
  second, short one counts too.  A line further in belongs to the junction
  itself, and no consumer here reads it.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable, Optional, Sequence

from ..lanelet_junction import is_junction_lanelet
from ..kinematics.angle import normalize_angle_rad
from ..trajectory.relative_lane import _centreline, _start_heading

if TYPE_CHECKING:
    from lanelet2.core import ConstLanelet, RegulatoryElement

    from .geometry import MapFeatures

__all__ = [
    "DETECTION_AREA",
    "ENTRY_FALLBACK_M",
    "ROAD_MARKING",
    "STOP_KINDS",
    "STOP_LINE_KINDS",
    "STOP_LINE_WINDOW_M",
    "STOP_MARGIN_M",
    "STOP_SIGN",
    "STOP_SIGN_TYPES",
    "TRAFFIC_LIGHT",
    "UNSIGNALISED_KINDS",
    "StopLineAhead",
    "StopLineIndex",
    "StopLineRecord",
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

#: How far (m) short of a stop line a vehicle stops: its rear axle, where
#: its pose is, is about this far behind its front bumper (stl_driver's
#: ``stop_line_margin_m``).
STOP_MARGIN_M = 4.0
#: How near (m) a stop line must be to a point for the point to be at it:
#: the stop margin, and a metre more.  A route's goal nearer a red light's
#: line than this is short of where the vehicle stops, and a lane segment
#: ending within it of a stop line ends at that stop line.
STOP_LINE_WINDOW_M = STOP_MARGIN_M + 1.0
#: How far (m) into a junction a line lies at its entry, whatever the way
#: through it meets.
ENTRY_FALLBACK_M = 2.0
#: How far apart (m) two junction lanelets may start, heading within
#: :data:`_SAME_APPROACH_DEG` of each other, and be ways in from one
#: approach: a few lane widths.
_ABREAST_M = 12.0
_SAME_APPROACH_DEG = 45.0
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
    at_junction_entry: bool
    """On a junction lanelet, before the way through the junction meets a
    conflicting lanelet: the stop line of the lane leading in."""
    inside_junction: bool
    """On a junction lanelet, past its entry: the junction's own line."""
    entry_m: float
    """At a junction's entry, how far into the junction it lies (m, along
    its way); 0 otherwise."""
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
    offset: float
    """How far (m) along the way the record's lanelet starts, from the
    first lanelet's start."""


def _attribute(item: object, key: str) -> str:
    attributes = getattr(item, "attributes", None)
    if attributes is None:
        return ""
    try:
        return str(attributes[key]) if key in attributes else ""
    except Exception:  # noqa: BLE001 -- lanelet2's AttributeMap
        return ""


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


def _stations(points: Sequence[tuple[float, float]]) -> list[float]:
    """How far along the polyline *points* each point is (m)."""
    stations = [0.0]
    for a, b in zip(points, points[1:]):
        stations.append(stations[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    return stations


class StopLineIndex:
    """The stop lines of one map (:attr:`~.geometry.MapFeatures.stop_lines`),
    by the lanelet each lies across, sorted along it."""

    features: MapFeatures
    _on: dict[int, list[StopLineRecord]]
    _conflict_s: dict[int, Optional[float]]
    _entry_start: dict[int, Optional[float]]
    _elements: dict[int, RegulatoryElement]

    def __init__(self, features: MapFeatures) -> None:
        self.features = features
        self._conflict_s = {}
        self._entry_start = {}
        self._on = {}
        self._elements = {}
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
                for line in regulatory_element_stop_lines(element, set()):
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
            entry, inside, entry_m = False, False, 0.0
            if is_junction_lanelet(crossed):
                entry_m = self._entry_m(crossed, s)
                entry = math.isfinite(entry_m)
                inside = not entry
                if inside:
                    entry_m = 0.0
            on.setdefault(lanelet_id, []).append(
                StopLineRecord(
                    kind=kind,
                    element_id=element_id,
                    line_id=line_id,
                    lanelet_id=lanelet_id,
                    s=s,
                    at_junction_entry=entry,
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
        if not before or any(not is_junction_lanelet(p) for p in before):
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
        from .geometry import _segment_intersection  # noqa: PLC0415

        key = int(lanelet.id)
        if key in self._conflict_s:
            return self._conflict_s[key]
        f = self.features
        siblings = {
            int(other.id) for p in f.previous(lanelet) for other in f.following(p)
        }
        own = _centreline(lanelet)
        stations = _stations(own)
        first: Optional[float] = None
        for other in f.conflicting(lanelet):
            if (
                int(other.id) in siblings
                or not f.is_road(other)
                or not is_junction_lanelet(other)
                or self._same_approach(lanelet, other)
            ):
                continue
            theirs = _centreline(other)
            along = _stations(theirs)
            for i in range(len(own) - 1):
                if first is not None and stations[i] >= first:
                    break
                for j in range(len(theirs) - 1):
                    hit = _segment_intersection(
                        own[i], own[i + 1], theirs[j], theirs[j + 1]
                    )
                    if hit is None:
                        continue
                    there = along[j] + hit[1] * (along[j + 1] - along[j])
                    if there >= along[-1] - _LEAVING_M:
                        continue
                    at = stations[i] + hit[0] * (stations[i + 1] - stations[i])
                    if first is None or at < first:
                        first = at
        self._conflict_s[key] = first
        return first

    @staticmethod
    def _same_approach(lanelet: ConstLanelet, other: ConstLanelet) -> bool:
        """Whether *other* starts abreast of *lanelet* (within
        :data:`_ABREAST_M`), heading within :data:`_SAME_APPROACH_DEG` of it."""
        a, b = _centreline(lanelet)[0], _centreline(other)[0]
        if math.hypot(a[0] - b[0], a[1] - b[1]) > _ABREAST_M:
            return False
        turn = normalize_angle_rad(_start_heading(lanelet) - _start_heading(other))
        return abs(math.degrees(turn)) <= _SAME_APPROACH_DEG

    # -- reading -------------------------------------------------------------

    def on(self, lanelet_id: int) -> list[StopLineRecord]:
        """The records of the lines lying across lanelet *lanelet_id*, along it."""
        return self._on.get(int(lanelet_id), [])

    def element(self, element_id: int) -> RegulatoryElement:
        """The regulatory element of the records with *element_id*."""
        return self._elements[int(element_id)]

    def records(self) -> list[StopLineRecord]:
        """Every record, by lanelet id and then along it."""
        return [r for key in sorted(self._on) for r in self._on[key]]

    def lines(self, kinds: Iterable[str] = STOP_KINDS) -> list[StopLineRecord]:
        """One record per line of *kinds* that some consumer reads (none
        inside a junction), the first by lanelet id where a line lies
        across several."""
        wanted = frozenset(kinds)
        seen: set[int] = set()
        found: list[StopLineRecord] = []
        for record in self.records():
            if (
                record.kind in wanted
                and not record.inside_junction
                and record.line_id not in seen
            ):
                seen.add(record.line_id)
                found.append(record)
        return found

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
        if not way:
            return None
        wanted = frozenset(kinds)
        best: list[Optional[StopLineAhead]] = [None]
        limit = from_s + horizon

        def read(lanelet: ConstLanelet, offset: float, ids: tuple[int, ...]) -> None:
            for record in self.on(int(lanelet.id)):
                if record.kind not in wanted or record.inside_junction:
                    continue
                at = offset + record.s - (record.entry_m if boundary else 0.0)
                if at < from_s - 1e-9 or at > limit + 1e-9:
                    continue
                found = best[0]
                if found is None or at - from_s < found.distance:
                    best[0] = StopLineAhead(at - from_s, record, ids, offset)

        offset = 0.0
        ids: tuple[int, ...] = ()
        f = self.features
        # Where the junction being walked through started, for *boundary*.
        junction_from: Optional[float] = None
        for lanelet in way:
            ids = (*ids, int(lanelet.id))
            junction_from = self._junction_from(lanelet, offset, junction_from)
            read(lanelet, offset, ids)
            offset += f.length(lanelet)
        if then_any:
            self._walk_on(
                way[-1],
                offset,
                ids,
                junction_from,
                read,
                min(limit, from_s + reach),
                boundary,
            )
        return best[0]

    def _junction_from(
        self, lanelet: ConstLanelet, offset: float, before: Optional[float]
    ) -> Optional[float]:
        if not is_junction_lanelet(lanelet):
            return None
        return offset if before is None else before

    def _walk_on(
        self,
        last: ConstLanelet,
        offset: float,
        ids: tuple[int, ...],
        junction_from: Optional[float],
        read,  # noqa: ANN001 -- the closure of next_stop_line
        limit: float,
        boundary: bool,
    ) -> None:
        """Read every lanelet past *last* (whose end is *offset* along the
        way) that can hold a line within *limit*, nearest first; at most
        :data:`_MAX_WALK` of them."""
        f = self.features
        # (where the lanelet ends along the way, order pushed, lanelet, the
        # way to it, where the junction it is in started).
        frontier = [(offset, 0, last, ids, junction_from)]
        walked = 0
        while frontier and walked < _MAX_WALK:
            end, _, current, path, junction = heapq.heappop(frontier)
            for nxt in f.following(current):
                key = int(nxt.id)
                if key in path or not f.is_road(nxt):
                    continue
                into = self._junction_from(nxt, end, junction)
                first = end if not boundary or into is None else min(end, into)
                if first > limit + 1e-9:
                    continue
                walked += 1
                read(nxt, end, (*path, key))
                heapq.heappush(
                    frontier, (end + f.length(nxt), walked, nxt, (*path, key), into)
                )

    def steps_from(
        self, lanelet: ConstLanelet, depth: int, kinds: Iterable[str] = STOP_KINDS
    ) -> list[StopLineRecord]:
        """The lines of *kinds* on *lanelet*, else on the first step of its
        successors (up to *depth* steps on) that has any; none inside a
        junction."""
        wanted = frozenset(kinds)
        f = self.features
        frontier = [lanelet]
        visited = {int(lanelet.id)}
        for step in range(depth + 1):
            found = [
                record
                for current in frontier
                for record in self.on(int(current.id))
                if record.kind in wanted and not record.inside_junction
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
