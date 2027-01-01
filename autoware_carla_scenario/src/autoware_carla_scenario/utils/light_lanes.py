"""Which traffic light regulatory elements a CARLA light shows, on the Lanelet2 map.

CARLA puts a light's stop waypoints where its own junction starts, which is
not where a Lanelet2 map draws the stop line: on Town10HD_Opt's
carla-ue5-maps map, 0.7 m to 6.7 m before it.  So a light is not matched to
an element by how near its waypoint is to the element's stop line.  The
match goes by the lanes instead: the lanelets the waypoint is on, then the
lanelets ahead of them, up to the first that carry a traffic light element
(:func:`elements_ahead`).  This follows how ``carla_driver_interface.hdmap``
finds a light on a Lanelet2 map (``rules_ahead``), except that each lanelet
ahead is reached by its shortest path, where ``rules_ahead`` keeps the first
path it walks (#2266).

Both readers of lights match the same way: a run's T4Scene
(:mod:`..t4_scene.convert`), and the action, the condition and the signal
controllers (:func:`lights_of_element`, through
:func:`~..coordinate.traffic_light.find_traffic_lights_for_lanelet2_id`).
A lit lanelet in a scene is therefore the light a scenario sets.

Where the OpenDRIVE file says which lanes a light stops (its ``<signal>`` and
``<signalReference>``s: road, ``s`` and ``<validity>``), the light is looked
up from there (:func:`signal_stops`), as CARLA builds the trigger boxes the
traffic stops at -- not from the simulator's stop waypoints, which need not
lie on those lanes: mini-carla before 1.7.1 put a far-side head's on the
lane nearest the head (a roadgen map's ``<positionInertial>``), so a light
the traffic obeys went unset and stayed red (#4260).
"""

from __future__ import annotations

import heapq
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, NamedTuple, Optional

import numpy as np
import numpy.typing as npt

from ..traffic_side import TrafficSide
from .traffic_light import owned_by_another_element, signal_elements

if TYPE_CHECKING:
    import lanelet2
    import typesafe_carla.carla as carla

    from ..maps.road_network import OpenDriveLane, OpenDriveNetwork, OpenDriveRoad

__all__ = [
    "JOIN_M",
    "LIGHT_SEARCH_M",
    "STOP_BOX_BEFORE_M",
    "LightLanes",
    "elements_ahead",
    "light_lanes",
    "lights_of_element",
    "signal_stop_lanes",
    "signal_stop_lanes_of",
    "signal_stops",
]

#: How far (m) of lanelets past the one a light's stop waypoint is on its
#: traffic light regulatory elements are looked for; and how near (m) a
#: lanelet's start is to another's end to follow it.  The values
#: ``carla_driver_interface.hdmap`` finds a light on a Lanelet2 map with, so a
#: policy that took its lights from there is shown the same lanelets lit --
#: but where its ``rules_ahead`` keeps a longer path to a lanelet than the
#: shortest :func:`elements_ahead` follows (#2266).
LIGHT_SEARCH_M = 50.0
JOIN_M = 0.3

#: How far (m) before a signal's ``s``, against its lane's travel, CARLA
#: centres the trigger box a light stops that lane with: the box's length
#: (1.5 m) and the distance it is kept off the junction (1.5 m) --
#: ``UTrafficLightComponent::InitializeSign`` (``BoxLength`` +
#: ``AdditionalDistance``), CARLA 0.9.15.
STOP_BOX_BEFORE_M = 3.0


class LightLanes(NamedTuple):
    """A Lanelet2 map's lanelets, as far as finding a light's lanelets takes:
    each one's outline, length, traffic light regulatory elements and the
    lanelets that start where it ends.  Map frame."""

    ids: tuple[int, ...]
    outlines: tuple[npt.NDArray[np.float64], ...]
    #: ``(L, 4)``: each outline's min x, min y, max x, max y.
    boxes: npt.NDArray[np.float64]
    lengths: Mapping[int, float]
    elements: Mapping[int, tuple[int, ...]]
    successors: Mapping[int, tuple[int, ...]]


def light_lanes(lanelet_map: lanelet2.core.LaneletMap) -> LightLanes:
    """The lanelets of *lanelet_map*, read for :func:`elements_ahead`."""
    ids: list[int] = []
    outlines: list[npt.NDArray[np.float64]] = []
    lengths: dict[int, float] = {}
    elements: dict[int, tuple[int, ...]] = {}
    starts: dict[int, npt.NDArray[np.float64]] = {}
    ends: dict[int, npt.NDArray[np.float64]] = {}
    for lanelet in lanelet_map.laneletLayer:
        left = np.array([(p.x, p.y) for p in lanelet.leftBound], dtype=np.float64)
        right = np.array([(p.x, p.y) for p in lanelet.rightBound], dtype=np.float64)
        if len(left) < 2 or len(right) < 2:
            continue
        ids.append(int(lanelet.id))
        outlines.append(np.vstack([left, right[::-1]]))
        lengths[ids[-1]] = 0.5 * float(
            np.linalg.norm(np.diff(left, axis=0), axis=1).sum()
            + np.linalg.norm(np.diff(right, axis=0), axis=1).sum()
        )
        elements[ids[-1]] = tuple(
            int(element.id)
            for element in lanelet.regulatoryElements
            if "subtype" in element.attributes
            and element.attributes["subtype"] == "traffic_light"
        )
        starts[ids[-1]] = (left[0] + right[0]) / 2
        ends[ids[-1]] = (left[-1] + right[-1]) / 2
    start_ids = list(starts)
    start_points = np.array([starts[i] for i in start_ids]).reshape(-1, 2)
    successors = {
        lanelet_id: tuple(
            start_ids[k]
            for k in np.flatnonzero(
                np.hypot(start_points[:, 0] - end[0], start_points[:, 1] - end[1])
                < JOIN_M
            )
            if start_ids[k] != lanelet_id
        )
        for lanelet_id, end in ends.items()
    }
    boxes = np.array(
        [[*o.min(axis=0), *o.max(axis=0)] for o in outlines], dtype=np.float64
    ).reshape(-1, 4)
    return LightLanes(tuple(ids), tuple(outlines), boxes, lengths, elements, successors)


def _inside(
    point: npt.NDArray[np.float64],
    outline: npt.NDArray[np.float64],
) -> bool:
    """Whether *point* is inside the polygon *outline* (even-odd rule)."""
    # Not polygon.point_in_polygon: on an ndarray, and no 1e-9 on-edge rule.
    x, y = float(point[0]), float(point[1])
    xs, ys = outline[:, 0], outline[:, 1]
    xs2, ys2 = np.roll(xs, -1), np.roll(ys, -1)
    crosses = (ys > y) != (ys2 > y)
    # Only an edge that crosses the point's y counts, and its ends differ in y:
    # the others divide by 1 instead of 0 (no warning to silence).
    at = xs + (y - ys) * (xs2 - xs) / np.where(crosses, ys2 - ys, 1.0)
    return bool(np.count_nonzero(crosses & (x < at)) % 2)


def elements_ahead(lanes: LightLanes, point: npt.NDArray[np.float64]) -> list[int]:
    """The traffic light regulatory elements of the first lanelets on or ahead
    of the lanelets *point* (map frame) is on that carry one: each branch
    stops at its first such lanelet, or once :data:`LIGHT_SEARCH_M` of
    lanelets lie behind it.

    Each lanelet is reached by its shortest path from the lanelets *point*
    is on (the lengths of the lanelets between), whatever order the map lists
    successors in: a light just past a merge is found when its short branch is
    within reach, even if a long branch reaches it first (#2266).  So it
    differs from ``carla_driver_interface.hdmap``'s ``rules_ahead``, which
    keeps the first path it walks.  The elements come nearest lanelet first,
    a tie by the lower lanelet id, each lanelet's in the map's order."""
    b = lanes.boxes
    near = np.flatnonzero(
        (b[:, 0] <= point[0])
        & (point[0] <= b[:, 2])
        & (b[:, 1] <= point[1])
        & (point[1] <= b[:, 3])
    )
    start = {lanes.ids[i] for i in near if _inside(point, lanes.outlines[i])}
    found: dict[int, None] = {}
    # Dijkstra: (distance to the lanelet's start, lanelet id), nearest first.
    queue: list[tuple[float, int]] = [(0.0, lanelet_id) for lanelet_id in sorted(start)]
    heapq.heapify(queue)
    seen: set[int] = set()
    while queue:
        travelled, lanelet_id = heapq.heappop(queue)
        if lanelet_id in seen:
            continue
        seen.add(lanelet_id)
        if lanes.elements[lanelet_id]:
            for element in lanes.elements[lanelet_id]:
                found[element] = None
            continue
        ahead = (
            travelled if lanelet_id in start else travelled + lanes.lengths[lanelet_id]
        )
        if ahead <= LIGHT_SEARCH_M:
            for nxt in lanes.successors[lanelet_id]:
                if nxt not in seen:
                    heapq.heappush(queue, (ahead, nxt))
    return list(found)


#: The lanes read of a Lanelet2 map, with the map they were read from
#: (:func:`_lanes_of`): one map at a time, the run's.  The map is held and
#: compared with ``is``, as :func:`..coordinate.transform._ref_lines` does:
#: keyed by its ``id`` alone, a new map allocated at a freed one's address
#: (a scenario queue reloads the map at each start) would be handed the old
#: map's lanes.
_LANES: "Optional[tuple[lanelet2.core.LaneletMap, LightLanes]]" = None


def _lanes_of(lanelet_map: lanelet2.core.LaneletMap) -> LightLanes:
    """:func:`light_lanes` of *lanelet_map*, read once."""
    global _LANES

    kept = _LANES
    if kept is not None and kept[0] is lanelet_map:
        return kept[1]
    lanes = light_lanes(lanelet_map)
    _LANES = (lanelet_map, lanes)
    return lanes


def _validities(element: Any) -> list[tuple[int, int]]:
    """``(fromLane, toLane)`` of each ``<validity>`` of a ``<signal>`` or
    ``<signalReference>``, low to high."""
    found: list[tuple[int, int]] = []
    for validity in element.findall("validity"):
        try:
            low, high = int(validity.get("fromLane")), int(validity.get("toLane"))
        except (TypeError, ValueError):
            continue
        found.append((min(low, high), max(low, high)))
    return found


def _lane(road: OpenDriveRoad, s: float, lane_id: int) -> Optional[OpenDriveLane]:
    """Lane *lane_id* of the lane section of *road* in force at *s*."""
    section = road.lane_section_at(s)
    if section is None:
        return None
    for lane in section.left_lanes if lane_id > 0 else section.right_lanes:
        if lane.id == lane_id:
            return lane
    return None


def _forward(road: OpenDriveRoad, lane_id: int) -> bool:
    """Whether lane *lane_id* of *road* is driven along ``s``: the right
    (negative) lanes in right-hand traffic, the left in left-hand
    (:func:`~..coordinate.transform.road_traffic_rule`).  Any rule but
    ``LHT`` reads as right-hand traffic
    (:meth:`~..traffic_side.TrafficSide.from_opendrive_rule_lenient`)."""
    traffic = TrafficSide.from_opendrive_rule_lenient(road.xml.get("rule"))
    return lane_id > 0 if traffic is TrafficSide.RIGHT else lane_id < 0


def _out_of_junction(
    network: OpenDriveNetwork, road_id: str, lane_id: int, s: float
) -> tuple[str, int, float]:
    """Where a junction road's lane comes from: the end of its lane on the
    road before it, along its travel, when that road is no junction's --
    as CARLA moves a box it would build inside a junction; else as given."""
    road = network.roads[road_id]
    if road.xml.get("junction", "-1") == "-1":
        return road_id, lane_id, s
    lane = _lane(road, s, lane_id)
    which = "predecessor" if _forward(road, lane_id) else "successor"
    link = next((k for k in road.links if k.direction == which), None)
    if lane is None or link is None or link.element_type != "road":
        return road_id, lane_id, s
    before = network.roads.get(str(link.element_id))
    lane_link = lane.xml.find(f"link/{which}")
    if before is None or lane_link is None or before.xml.get("junction", "-1") != "-1":
        return road_id, lane_id, s
    at = 0.0 if network.linked_end(road_id, link) == "start" else before.length
    return str(link.element_id), int(lane_link.get("id")), at


def _centre(
    road: OpenDriveRoad, s: float, lane_id: int
) -> Optional[tuple[float, float, float]]:
    """``(x, y, z)`` of lane *lane_id*'s centre at *s* (OpenDRIVE frame)."""
    edges = road.lane_edges(s, lane_id > 0)
    inner = 0.0
    for edge_id, outer in edges:
        if edge_id == lane_id:
            middle = (inner + outer) / 2
            t = road.lane_offset_at(s) + (middle if lane_id > 0 else -middle)
            x, y, z, _heading = road.position(s, t)
            return x, y, z
        inner = outer
    return None


def signal_stop_lanes(
    network: OpenDriveNetwork,
) -> dict[str, tuple[tuple[str, int, float], ...]]:
    """Which lanes each OpenDRIVE signal of *network* stops, and where:
    ``(road_id, lane_id, s)`` of the centre of the trigger box CARLA builds
    for it on each lane of each ``<validity>``, of the ``<signal>`` and of
    every ``<signalReference>`` to it (``UTrafficLightComponent::InitializeSign``):

    - at the lane's ``s``, a junction road's lane taken back to the end of the
      lane before it (:func:`_out_of_junction`);
    - only a ``driving`` lane;
    - :data:`STOP_BOX_BEFORE_M` before ``s``, against the lane's travel,
      kept within its lane section.

    CARLA takes a lane to be driven along ``s`` if its id is negative, whatever
    the road's ``rule``; this takes the rule (:func:`_forward`), as the
    simulator's traffic stops on a left-hand map.  A signal no ``<validity>``
    names lanes for has none here."""
    references: dict[str, list[tuple[str, float, list[tuple[int, int]]]]] = {}
    for road in network.root.iterchildren("road"):
        signals = road.find("signals")
        if signals is None:
            continue
        for element in signals:
            if (
                element.tag not in ("signal", "signalReference")
                or element.get("id") is None
            ):
                continue
            validities = _validities(element)
            if validities:
                references.setdefault(str(element.get("id")), []).append(
                    (str(road.get("id")), float(element.get("s", "0")), validities)
                )
    stops: dict[str, tuple[tuple[str, int, float], ...]] = {}
    for signal_id, refs in references.items():
        lanes: list[tuple[str, int, float]] = []
        for road_id, s, validities in refs:
            if road_id not in network.roads:
                continue
            for low, high in validities:
                for lane_id in range(low, high + 1):
                    if (
                        lane_id == 0
                        or _lane(network.roads[road_id], s, lane_id) is None
                    ):
                        continue
                    at_road, at_lane, at_s = _out_of_junction(
                        network, road_id, lane_id, s
                    )
                    road = network.roads[at_road]
                    lane = _lane(road, at_s, at_lane)
                    if lane is None or lane.xml.get("type") != "driving":
                        continue
                    section = road.lane_section_at(at_s)
                    sections = road.lane_sections
                    start = section.s if section is not None else 0.0
                    later = [x.s for x in sections if x.s > start]
                    end = min(later) if later else road.length
                    step = (
                        -STOP_BOX_BEFORE_M
                        if _forward(road, at_lane)
                        else STOP_BOX_BEFORE_M
                    )
                    lanes.append((at_road, at_lane, min(max(at_s + step, start), end)))
        if lanes:
            stops[signal_id] = tuple(lanes)
    return stops


def signal_stops(
    network: OpenDriveNetwork,
) -> dict[str, tuple[tuple[float, float, float], ...]]:
    """Where each OpenDRIVE signal of *network* stops its lanes: CARLA-frame
    ``(x, y, z)`` of the centre of each of its lanes at the ``s``
    :func:`signal_stop_lanes` gives -- the centres of the trigger boxes CARLA
    builds for it.  A signal no ``<validity>`` names lanes for has none here."""
    stops: dict[str, tuple[tuple[float, float, float], ...]] = {}
    for signal_id, lanes in signal_stop_lanes(network).items():
        points: list[tuple[float, float, float]] = []
        for road_id, lane_id, s in lanes:
            centre = _centre(network.roads[road_id], s, lane_id)
            if centre is not None:
                # OpenDRIVE's frame into CARLA's: y mirrored.
                points.append((centre[0], -centre[1], centre[2]))
        if points:
            stops[signal_id] = tuple(points)
    return stops


#: :func:`signal_stop_lanes` of the run's road network, with the network it
#: was read from (compared with ``is``, as :data:`_LANES`).
_STOP_LANES: "Optional[tuple[OpenDriveNetwork, dict[str, tuple[tuple[str, int, float], ...]]]]" = None


def signal_stop_lanes_of(
    network: OpenDriveNetwork,
) -> dict[str, tuple[tuple[str, int, float], ...]]:
    """:func:`signal_stop_lanes` of *network*, read once: the driver's stop
    lines (:class:`~..driver.stop_lines.StopLines`) ask at every run."""
    global _STOP_LANES

    kept = _STOP_LANES
    if kept is not None and kept[0] is network:
        return kept[1]
    lanes = signal_stop_lanes(network)
    _STOP_LANES = (network, lanes)
    return lanes


#: :func:`signal_stops` of the run's road network, with the network it was
#: read from (compared with ``is``, as :data:`_LANES`).
_STOPS: "Optional[tuple[OpenDriveNetwork, dict[str, tuple[tuple[float, float, float], ...]]]]" = None


def _stops_of(
    network: OpenDriveNetwork,
) -> dict[str, tuple[tuple[float, float, float], ...]]:
    """:func:`signal_stops` of *network*, read once."""
    global _STOPS

    kept = _STOPS
    if kept is not None and kept[0] is network:
        return kept[1]
    stops = signal_stops(network)
    _STOPS = (network, stops)
    return stops


#: :func:`~.traffic_light.signal_elements` of the run's road network, with
#: the network it was read from (compared with ``is``, as :data:`_LANES`).
_ELEMENTS: "Optional[tuple[OpenDriveNetwork, dict[str, frozenset[str]]]]" = None


def _elements_of(network: OpenDriveNetwork) -> dict[str, frozenset[str]]:
    """:func:`~.traffic_light.signal_elements` of *network*, read once."""
    global _ELEMENTS

    kept = _ELEMENTS
    if kept is not None and kept[0] is network:
        return kept[1]
    elements = signal_elements(network)
    _ELEMENTS = (network, elements)
    return elements


def lights_of_element(
    world: carla.World,
    lanelet_map: lanelet2.core.LaneletMap,
    offset: tuple[float, float],
    lanelet2_tl_id: int,
    network: Optional[OpenDriveNetwork] = None,
) -> list[carla.Actor]:
    """The CARLA lights of *world* that show the traffic light regulatory
    element *lanelet2_tl_id* of *lanelet_map*: those that stop a lanelet it
    governs, or one before it (:func:`elements_ahead`).  A light stops the
    lanes its signal names in the OpenDRIVE *network*
    (:func:`signal_stops`); one *network* names none for, those of its stop
    waypoints.  A light whose signal another element's controller controls
    (``Controller_TL_{id}``, not *lanelet2_tl_id*'s) is left out
    (:func:`~.traffic_light.owned_by_another_element`, #4346): it is that
    element's, even where its lanes lead to this one.  *offset* is the map's
    from CARLA's frame (the projector's)."""
    lanes = _lanes_of(lanelet_map)
    by_signal = _stops_of(network) if network is not None else {}
    owners = _elements_of(network) if network is not None else {}
    offset_x, offset_y = offset
    found: list[carla.Actor] = []
    for actor in world.get_actors().filter("traffic.traffic_light*"):
        signal_id = actor.get_opendrive_id()
        if owned_by_another_element(owners, signal_id, lanelet2_tl_id):
            continue
        stops = by_signal.get(str(signal_id))
        if stops is None:
            stops = tuple(
                (w.transform.location.x, w.transform.location.y, w.transform.location.z)
                for w in actor.get_stop_waypoints()
            )
        for x, y, _z in stops:
            # CARLA's frame into the map's: the inverse of map_pose_to_carla.
            point = np.array([x + offset_x, offset_y - y])
            if lanelet2_tl_id in elements_ahead(lanes, point):
                found.append(actor)
                break
    return found
