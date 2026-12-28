"""The map's stop-line index (route/stop_index.py, #3776): which lines are
stop lines, which lanelet each lies on, which are a junction's entry line,
and the one question every consumer asks of it, the next stop line ahead."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("lanelet2")

# autoware_lanelet2_extension_python must be imported before lanelet2.
import autoware_lanelet2_extension_python.projection  # noqa: E402,F401
from lanelet2.core import (  # noqa: E402
    AttributeMap,
    Lanelet,
    LaneletMap,
    LineString3d,
    Point3d,
    TrafficLight,
    getId,
)

from autoware_carla_scenario.route.frame import RouteFrame, ego_placement  # noqa: E402
from autoware_carla_scenario.route.geometry import MapFeatures  # noqa: E402
from autoware_carla_scenario.route.model import (  # noqa: E402
    RouteMatch,
    RouteSegmentMatch,
    parse_route_search,
)
from autoware_carla_scenario.route.search import find_route_matches  # noqa: E402
from autoware_carla_scenario.route.stop_index import (  # noqa: E402
    NOMINAL_EGO_LENGTH_M,
    ROAD_MARKING,
    STOP_GAP_M,
    STOP_SIGN,
    TRAFFIC_LIGHT,
    light_clearance_m,
    stop_line_kind,
)
from autoware_carla_scenario.sweeper.constraints import (  # noqa: E402
    create_routing_graph,
)


_POINTS: dict[tuple[float, float], Any] = {}


def _point(x: float, y: float) -> Any:
    """The point at ``(x, y)``, one per place: lanelets that meet share their
    end points, so the routing graph joins them."""
    key = (round(x, 6), round(y, 6))
    if key not in _POINTS:
        _POINTS[key] = Point3d(getId(), x, y, 0.0)
    return _POINTS[key]


def _lanelet(
    a: tuple[float, float], b: tuple[float, float], turn: str | None = None
) -> Any:
    """A straight lanelet 3 m wide from *a* to *b*."""
    (ax, ay), (bx, by) = a, b
    length = ((bx - ax) ** 2 + (by - ay) ** 2) ** 0.5
    nx, ny = -(by - ay) / length * 1.5, (bx - ax) / length * 1.5
    attributes = {"type": "lanelet", "subtype": "road", "one_way": "yes"}
    if turn is not None:
        attributes["turn_direction"] = turn
    kind = AttributeMap({"type": "line_thin"})
    return Lanelet(
        getId(),
        LineString3d(
            getId(), [_point(ax + nx, ay + ny), _point(bx + nx, by + ny)], kind
        ),
        LineString3d(
            getId(), [_point(ax - nx, ay - ny), _point(bx - nx, by - ny)], kind
        ),
        AttributeMap(attributes),
    )


def _across(x: float, kind: str = "stop_line") -> Any:
    return LineString3d(
        getId(),
        [Point3d(getId(), x, 1.5, 0.0), Point3d(getId(), x, -1.5, 0.0)],
        AttributeMap({"type": kind}),
    )


def _sign(sign_type: str, line: Any) -> Any:
    face = LineString3d(
        getId(),
        [Point3d(getId(), 0, 5, 2), Point3d(getId(), 0.5, 5, 2)],
        AttributeMap({"type": "traffic_sign", "subtype": sign_type}),
    )
    return _traffic_sign(face, line)


def _traffic_sign(face: Any, line: Any) -> Any:
    import lanelet2.core

    return lanelet2.core.TrafficSign(
        getId(),
        AttributeMap({"type": "regulatory_element", "subtype": "traffic_sign"}),
        lanelet2.core.TrafficSignsWithType([face]),
        lanelet2.core.TrafficSignsWithType([]),
        [line],
        [],
    )


@pytest.fixture(scope="module")
def road() -> dict[str, Any]:
    """Along x: the road A (0..30), a junction way of two lanelets -- J1
    (30..33, short) and J2 (33..60) -- then the road B (60..90).  C crosses
    the junction north-south at x = 45, so J2 first meets another way 12 m in
    (15 m into the junction).

    * a traffic light, regulating J2, its line at x = 38 (8 m into the
      junction, before the crossing): the entry line of the way in from A;
    * a stop sign, regulating J2, its line at x = 50: past the crossing, the
      junction's own line;
    * a road marking regulating J1, its line at x = 29, before J1's start:
      it lies on A;
    * a traffic sign of an unknown type on A, with a line at x = 20: no stop
      line.
    """
    lanes = {
        "A": _lanelet((0, 0), (30, 0)),
        "J1": _lanelet((30, 0), (33, 0), "straight"),
        "J2": _lanelet((33, 0), (60, 0), "straight"),
        "B": _lanelet((60, 0), (90, 0)),
        "C": _lanelet((45, -20), (45, 20), "straight"),
    }
    light = LineString3d(
        getId(),
        [Point3d(getId(), 39, 3, 5), Point3d(getId(), 40, 3, 5)],
        AttributeMap({"type": "traffic_light"}),
    )
    signal = TrafficLight(
        getId(),
        AttributeMap({"type": "regulatory_element", "subtype": "traffic_light"}),
        [light],
        _across(38.0),
    )
    lanes["J2"].addRegulatoryElement(signal)
    lanes["J2"].addRegulatoryElement(_sign("stop_sign", _across(50.0)))
    lanes["A"].addRegulatoryElement(_sign("unknown", _across(20.0)))
    marking_line = _across(29.0)
    lanes["J1"].addRegulatoryElement(_road_marking(marking_line))
    lanelet_map = LaneletMap()
    for each in lanes.values():
        lanelet_map.add(each)
    features = MapFeatures(lanelet_map, create_routing_graph(lanelet_map))
    return {"features": features, "map": lanelet_map, **lanes}


def _road_marking(line: Any) -> Any:
    from autoware_lanelet2_extension_python.regulatory_elements import RoadMarking

    return RoadMarking(
        getId(),
        AttributeMap({"type": "regulatory_element", "subtype": "road_marking"}),
        line,
    )


def _kinds(road: dict[str, Any], name: str) -> list[tuple[str, float, bool, bool]]:
    return [
        (r.kind, round(r.s, 3), r.entry_m is not None, r.inside_junction)
        for r in road["features"].stop_lines.on(
            road[name].id, None, inside_junction=True
        )
    ]


def test_a_stop_sign_is_told_by_its_sign_type(road: dict[str, Any]) -> None:
    signs = [
        element
        for name in ("A", "J2")
        for element in road[name].regulatoryElements
        if "subtype" in element.attributes
        and str(element.attributes["subtype"]) == "traffic_sign"
    ]
    assert sorted(str(stop_line_kind(e)) for e in signs) == ["None", STOP_SIGN]


def test_a_line_before_its_lanelet_s_start_lies_on_the_lane_before(
    road: dict[str, Any],
) -> None:
    # The road marking J1 names, at x = 29: on A, 29 m along it.  The
    # unknown sign's line on A is none.
    assert _kinds(road, "A") == [(ROAD_MARKING, 29.0, False, False)]
    assert _kinds(road, "J1") == []


def test_a_line_before_the_way_meets_another_is_the_junction_s_entry(
    road: dict[str, Any],
) -> None:
    """The light's line is 5 m into J2, the second junction lanelet, 8 m into
    the junction, before C crosses: the entry line.  The stop sign's, past
    C, is the junction's own."""
    assert _kinds(road, "J2") == [
        (TRAFFIC_LIGHT, 5.0, True, False),
        (STOP_SIGN, 17.0, False, True),
    ]
    index = road["features"].stop_lines
    (light, _sign_record) = index.on(road["J2"].id, None, inside_junction=True)
    assert light.entry_m == pytest.approx(8.0)
    # By default, the lines a vehicle stops at: the junction's own is none.
    assert index.on(road["J2"].id) == [light]
    assert index.on(road["J2"].id, (STOP_SIGN,)) == []


def test_the_next_stop_line_ahead(road: dict[str, Any]) -> None:
    index = road["features"].stop_lines
    a = road["A"]
    found = index.next_stop_line([a], 0.0)
    assert found is not None and found.record.kind == ROAD_MARKING
    assert found.distance == pytest.approx(29.0)
    light = index.next_stop_line([a], 0.0, kinds=(TRAFFIC_LIGHT,), then_any=True)
    assert light is not None and light.distance == pytest.approx(38.0)
    assert light.way == (a.id, road["J1"].id, road["J2"].id)
    # Where it governs: at the junction's entry, A's end.
    at_entry = index.next_stop_line(
        [a], 0.0, kinds=(TRAFFIC_LIGHT,), then_any=True, boundary=True
    )
    assert at_entry is not None and at_entry.distance == pytest.approx(30.0)
    # Not along the given way alone, nor past the horizon.
    assert index.next_stop_line([a], 0.0, kinds=(TRAFFIC_LIGHT,)) is None
    assert (
        index.next_stop_line(
            [a], 0.0, kinds=(TRAFFIC_LIGHT,), then_any=True, horizon=37.0
        )
        is None
    )
    # The junction's own line is none.
    assert index.next_stop_line([road["J2"]], 6.0, kinds=(STOP_SIGN,)) is None


def test_a_lane_ends_at_the_lines_tied_to_its_way_in(road: dict[str, Any]) -> None:
    """A lane ending at A's end leads into the junction at J1: it ends at
    the light's entry line (read at the junction's entry) and at the road
    marking J1 holds, drawn on A 1 m before J1's start, by the map's
    association and no distance.  Ended short of A's end, a line counts only
    lying no more than the clearance short of where it ends, none past it;
    with no way on asked, the junction it leads into is not known."""
    index = road["features"].stop_lines
    a = road["A"]

    def kinds(end: float, clearance: float, **way: Any) -> dict[str, float]:
        return {
            kind: round(short, 6)
            for kind, (short, _record) in index.ending_at(
                [a], end, clearance, **way
            ).items()
        }

    assert kinds(30.0, 0.0, then_any=True) == {TRAFFIC_LIGHT: 0.0, ROAD_MARKING: 1.0}
    assert kinds(30.0, 0.0, into=[road["J1"], road["J2"]]) == {
        TRAFFIC_LIGHT: 0.0,
        ROAD_MARKING: 1.0,
    }
    assert kinds(30.0, 0.0) == {}
    assert kinds(29.5, 0.0, then_any=True) == {}
    assert kinds(29.5, 1.0, then_any=True) == {ROAD_MARKING: 0.5}
    assert kinds(28.0, 5.0, then_any=True) == {}


def _find(road: dict[str, Any], **lane: Any) -> list[tuple[int, ...]]:
    search = parse_route_search(
        {
            "segments": [
                {"kind": "lane", **lane},
                {"kind": "junction", "traffic_light": "yes"},
            ]
        }
    )
    features = road["features"]
    return [
        m.lanelet_ids
        for m in find_route_matches(
            search, road["map"], features.graph, features=features
        )
    ]


def test_a_lane_ends_at_the_entry_line_of_a_second_junction_lanelet(
    road: dict[str, Any],
) -> None:
    way = (road["A"].id, road["J1"].id, road["J2"].id)
    assert _find(road, traffic_light_stop_line="yes") == [way]
    assert _find(road, traffic_light_stop_line="no") == []
    # The road marking 1 m before A's end is a stop line no light governs.
    assert _find(road, stop_line="yes") == [way]


def test_the_goal_is_kept_clear_of_a_light_s_line(road: dict[str, Any]) -> None:
    """A route ending 36 m along, 2 m short of the light's line: the ego's
    origin, resting up to half its length plus 1 m short of the line, never
    reaches it, so the goal is put light_clearance_m() before the line."""
    ids = (road["A"].id, road["J1"].id, road["J2"].id)
    match = RouteMatch(ids, 0.0, 3.0, (RouteSegmentMatch("lane", 0.0, 36.0, ids),))
    features = road["features"]
    frame = RouteFrame(match, road["map"], features.graph, features=features)
    _spawn, goal = ego_placement(frame, 5.0, True, 0.0)
    clearance = light_clearance_m()
    assert goal == frame.locate(38.0 - clearance)
    # The light governs at the junction's entry, x = 30, where its line is
    # read from before it: a goal 2 m short of that entry is put
    # light_clearance_m() short of it.
    _spawn, goal = ego_placement(frame, 5.0, True, 8.0)
    assert goal == (road["A"].id, pytest.approx(30.0 - clearance))
    # Far enough short of it, the goal stays where the margin puts it.
    _spawn, goal = ego_placement(frame, 5.0, True, 12.0)
    assert goal == (road["A"].id, pytest.approx(24.0))
    # A bus (8.184 m) rests further short: its goal is put 5.092 m short.
    _spawn, goal = ego_placement(frame, 5.0, True, 10.0, ego_length_m=8.184)
    assert goal == (road["A"].id, pytest.approx(30.0 - 5.092))
    _spawn, goal = ego_placement(frame, 5.0, True, 10.0)
    assert goal == (road["A"].id, pytest.approx(26.0))


def test_each_kind_s_nearest_is_read_in_one_walk(road: dict[str, Any]) -> None:
    index = road["features"].stop_lines
    a = road["A"]
    found = index.nearest_by_kind([a], 0.0, then_any=True)
    assert sorted(found) == [ROAD_MARKING, TRAFFIC_LIGHT]
    assert found[ROAD_MARKING].distance == pytest.approx(29.0)
    assert found[TRAFFIC_LIGHT].distance == pytest.approx(38.0)
    nearest = index.next_stop_line([a], 0.0, then_any=True)
    assert nearest is not None and nearest.record == found[ROAD_MARKING].record
    assert found[ROAD_MARKING].way == (a.id,)


def test_the_stop_line_constraints_read_the_index(road: dict[str, Any]) -> None:
    """``has_stop_line`` matches the lanelets a line a vehicle stops at lies
    across: A (the road marking J1 names lies on A) and J2 (the light's
    entry line); not J1, whose element's line lies before it, nor the
    unknown sign's lanelet for that sign.  ``has_traffic_light_stop_line``
    matches J2 alone."""
    from autoware_carla_scenario.sweeper.constraints import (
        HasStopLineConstraint,
        HasTrafficLightStopLineConstraint,
        find_matching_lanelets,
    )

    lanelet_map, graph = road["map"], road["features"].graph
    names = {road[name].id: name for name in ("A", "J1", "J2", "B", "C")}
    stop = find_matching_lanelets([HasStopLineConstraint()], lanelet_map, graph)
    light = find_matching_lanelets(
        [HasTrafficLightStopLineConstraint()], lanelet_map, graph
    )
    assert sorted(names[i] for i in stop) == ["A", "J2"]
    assert [names[i] for i in light] == ["J2"]


def test_an_unbound_stop_line_constraint_says_so(road: dict[str, Any]) -> None:
    from autoware_carla_scenario.sweeper.constraints import HasStopLineConstraint

    with pytest.raises(RuntimeError, match="bind it to the map first"):
        HasStopLineConstraint().evaluate(road["A"])


def _unlined_light() -> Any:
    """A traffic light with no stop line."""
    bulb = LineString3d(
        getId(),
        [Point3d(getId(), 0, 3, 5), Point3d(getId(), 1, 3, 5)],
        AttributeMap({"type": "traffic_light"}),
    )
    return TrafficLight(
        getId(),
        AttributeMap({"type": "regulatory_element", "subtype": "traffic_light"}),
        [bulb],
    )


@pytest.fixture(scope="module")
def unlined() -> dict[str, Any]:
    """Along y = 100: the road P (0..30), the junction lanelet Q (30..50),
    the road R (50..80) and S (80..110).  Q's light and R's have no stop
    line: the one is stopped for at Q's junction's entry, x = 30, the other
    at R's end, x = 80."""
    lanes = {
        "P": _lanelet((0, 100), (30, 100)),
        "Q": _lanelet((30, 100), (50, 100), "straight"),
        "R": _lanelet((50, 100), (80, 100)),
        "S": _lanelet((80, 100), (110, 100)),
    }
    lanes["Q"].addRegulatoryElement(_unlined_light())
    lanes["R"].addRegulatoryElement(_unlined_light())
    lanelet_map = LaneletMap()
    for each in lanes.values():
        lanelet_map.add(each)
    features = MapFeatures(lanelet_map, create_routing_graph(lanelet_map))
    return {"features": features, "map": lanelet_map, **lanes}


def test_a_light_without_a_line_is_stopped_for_where_its_lanelet_is_entered(
    unlined: dict[str, Any],
) -> None:
    index = unlined["features"].stop_lines
    p, q, r = unlined["P"], unlined["Q"], unlined["R"]
    assert len(index.lights_without_line(q.id)) == 1
    # From P, along P only and on: Q's light, at its junction's entry.
    assert index.next_light_stop([p], 10.0) == pytest.approx(20.0)
    # From inside the junction, past its entry: R's, at R's end.
    assert index.next_light_stop([p, q], 40.0) == pytest.approx(40.0)
    assert index.next_light_stop([p, q, r], 70.0, horizon=5.0) is None
    # A route ending at Q's entry is ended the clearance short of it; one
    # past R's end is clear.
    clearance = light_clearance_m()
    assert index.clear_of_lights([p], 30.0, clearance) == pytest.approx(
        30.0 - clearance
    )
    assert index.clear_of_lights([p, q, r], 78.0, clearance) == pytest.approx(
        80.0 - clearance
    )
    assert index.clear_of_lights([p, q, r, unlined["S"]], 85.0, clearance) == 85.0


def test_a_route_ending_at_a_light_is_ended_short_of_it(
    unlined: dict[str, Any],
) -> None:
    """A lone lane segment run to the junction after P ends where the
    vehicle stopping for Q's light still reaches its end (#3776)."""
    spec = parse_route_search(
        {"segments": [{"kind": "lane", "length": {"max": 100.0}}], "max_matches": 50}
    )
    graph = unlined["features"].graph
    matches = find_route_matches(spec, unlined["map"], graph)
    ends = {(m.lanelet_ids, round(m.end_s, 6)) for m in matches}
    assert ((unlined["P"].id,), round(30.0 - light_clearance_m(), 6)) in ends
    assert ((unlined["P"].id,), 30.0) not in ends
    # Run on past R's light to the road's end, it is clear of it.
    assert ((unlined["R"].id, unlined["S"].id), 30.0) in ends


def test_the_clearance_is_where_the_driver_s_ego_comes_to_rest() -> None:
    """stl_driver stops a red light's line less ``ego_front_m`` (its rear axle
    to its front bumper: the front at the line), and lets the ego settle up to
    ``liveness_stop_gap_m`` short of that stop.  Its origin, at its box's
    centre, rests then no further short of the line than half its length plus
    that gap: light_clearance_m.  STOP_GAP_M and NOMINAL_EGO_LENGTH_M are the
    driver's defaults, which the framework cannot import."""
    config = pytest.importorskip("stl_driver.config")
    limits = config.Limits()
    assert STOP_GAP_M == limits.liveness_stop_gap_m
    assert NOMINAL_EGO_LENGTH_M == limits.ego_length_m
    for length, centre in ((4.7, 1.4), (3.8, 1.58), (8.184, 1.711)):
        ego = config.Limits(ego_length_m=length, ego_rear_axle_to_centre_m=centre)
        # The stop, from the rear axle; the origin is `centre` ahead of it.
        rest = ego.ego_front_m() + ego.liveness_stop_gap_m - centre
        assert light_clearance_m(length) == pytest.approx(rest)
    assert light_clearance_m() == pytest.approx(3.35)
    assert light_clearance_m(8.184) == pytest.approx(5.092)
