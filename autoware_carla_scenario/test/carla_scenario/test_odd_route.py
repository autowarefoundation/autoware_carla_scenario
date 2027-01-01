"""A scenario's planned route checked against an ODD, on the Lanelet2 map alone.

Routed for real on the nishishinjuku fixture map, loaded once for the module
(the routing graph takes a couple of seconds to build).
"""

from __future__ import annotations

import enum
import json
import logging
import math
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import numpy as np
import pytest
import yaml

import lanelet2.geometry
import lanelet2.traffic_rules

from autoware_carla_scenario.constants import EGO_ROLE_NAME
from autoware_carla_scenario.coordinate.map_manager import MapManager
from autoware_carla_scenario.coordinate.poses import Lanelet2Pose
from autoware_carla_scenario.odd import (
    UNDECIDED,
    OddAttribute,
    OddDefinition,
    OddModule,
    PlannedRoute,
    RouteError,
    combine_route_coverage,
    default_odd,
    plan_route,
    plan_route_coverage,
    probes,
    register_odd,
    resolve_odd,
)
import openodd
from autoware_carla_scenario.odd.cli import main as odd_main
from autoware_carla_scenario.odd.openodd import _missing
from autoware_carla_scenario.odd.route import (
    MISSING_BUCKET,
    UNDECIDED_BUCKET,
    RouteCoverage,
    RouteLanelet,
    _route_of,
    lanelet_readings,
)
from autoware_carla_scenario.odd.route_plan import _lanelet
from autoware_carla_scenario.scenario_runner import ScenarioRunner
from autoware_carla_scenario.sweeper.constraints import create_routing_graph
from autoware_carla_scenario.sweeper.map_loader import load_lanelet2_map

from ._fake_world import ActorsById, FakeActorList

DATA = Path(__file__).resolve().parents[3] / "data"
OSM_PATH = DATA / "nishishinjuku.osm"
XODR_PATH = DATA / "nishishinjuku_carla.xodr"

#: The left turn of intersection_passing/left_turn: 203 (60 km/h), the
#: junction lanelet 411 (50 km/h), then 207 (50 km/h).
LEFT_TURN = PlannedRoute(
    start=Lanelet2Pose(lanelet_id=203, s=25.0),
    goal=Lanelet2Pose(lanelet_id=207, s=10.0),
    name="left_turn",
)


@pytest.fixture(scope="module")
def nishishinjuku() -> tuple[Any, Any]:
    lanelet_map = load_lanelet2_map(OSM_PATH, XODR_PATH)
    return lanelet_map, create_routing_graph(lanelet_map)


def _cover(odd: Any, route: Any, nishishinjuku: tuple[Any, Any]) -> Any:
    lanelet_map, graph = nishishinjuku
    return plan_route_coverage(odd, route, lanelet_map=lanelet_map, routing_graph=graph)


def _length(nishishinjuku: tuple[Any, Any], lanelet_id: int) -> float:
    return float(lanelet2.geometry.length2d(nishishinjuku[0].laneletLayer[lanelet_id]))


def _abreast_of(
    nishishinjuku: tuple[Any, Any], lanelet_id: int, s: float, beside_id: int
) -> float:
    """``s`` on *beside_id* abreast of ``s`` on *lanelet_id*."""
    from autoware_carla_scenario.trajectory.relative_lane import (
        _arc,
        _centreline,
        _point_at,
    )

    layer = nishishinjuku[0].laneletLayer
    x, y = _point_at(_centreline(layer[lanelet_id]), s)
    return _arc(layer[beside_id], x, y)[0]


def _forward(nishishinjuku: tuple[Any, Any], origin: Any, pose: Any) -> float:
    """How far *pose* is ahead of *origin*, along *origin*'s heading (m)."""
    from autoware_carla_scenario.trajectory.relative_lane import (
        _centreline,
        _heading_at,
        _point_at,
    )

    layer = nishishinjuku[0].laneletLayer
    centreline = _centreline(layer[origin.lanelet_id])
    heading = _heading_at(centreline, origin.s)
    x0, y0 = _point_at(centreline, origin.s)
    x, y = _point_at(_centreline(layer[pose.lanelet_id]), pose.s)
    return (x - x0) * math.cos(heading) + (y - y0) * math.sin(heading)


_SE = "scenery_elements.scenery_elements.scenery_element"
SPEED_LIMIT = f"{_SE}.road_infrastructure.speed_limit"
# tier4/taxonomy's junction type: intersection inside a junction, nothing outside.
JUNCTION_TYPE = f"{_SE}.drivable_area_geometry.junctions.intersection.junction_type"
LANE_COUNT = (
    f"{_SE}.lane_infrastructure.detailed_lane_structure.through_lanes.lane_count"
)
TIME_OF_DAY = "environment_conditions.environment_conditions.illumination.time_of_day"


def _map_odd(
    *modules: OddModule, extra: tuple[OddAttribute, ...] = ()
) -> OddDefinition:
    """The default ODD's map attributes, plus *extra*, under *modules*."""
    attributes = [
        a
        for a in default_odd().attributes
        if a.name.startswith(("scenery.", "scenery_elements."))
    ]
    return OddDefinition("t", [*attributes, *extra], list(modules))


def _attribute(odd: OddDefinition, name: str) -> OddAttribute:
    return next(a for a in odd.attributes if a.name == name)


# ---------------------------------------------------------------------------
# Probes on a lanelet
# ---------------------------------------------------------------------------


def _fake_lanelet(**tags: str) -> Any:
    return SimpleNamespace(id=1, attributes=dict(tags))


def _lanelet2_lanelet(**tags: str) -> Any:
    """A Lanelet2 urban road lanelet tagged *tags*."""
    from lanelet2.core import AttributeMap, Lanelet, LineString3d, Point3d, getId

    def line(y: float) -> Any:
        return LineString3d(
            getId(), [Point3d(getId(), 0.0, y, 0.0), Point3d(getId(), 10.0, y, 0.0)]
        )

    attributes = AttributeMap({"subtype": "road", "location": "urban", **tags})
    return Lanelet(getId(), line(0.0), line(3.0), attributes)


#: ``speed_limit`` tags Lanelet2's traffic rules read a velocity off, as
#: lanelet2_core and simple-lanelet2 alike do: no unit is km/h; km/h, kmh,
#: m/s, mps, m/h and mph, with or without blanks before them, are converted.
_LANELET2_SPEED_LIMITS = [
    "50",
    "50 km/h",
    "50km/h",
    "50kmh",
    "50 kmh",
    "50  km/h",
    "50\tkm/h",
    "50km/hour",
    "50 km/h ",
    "  50  km/h  ",
    "30 mph",
    "30mph",
    "30 m/h",
    "10 m/s",
    "10m/s",
    "10 mps",
    "10mps",
    "50.5 km/h",
    "+50 km/h",
    "0050 km/h",
    ".5e1mps",
    "5.e1 mps",
    "1e5mph",
    "5E1",
    " 50",
    "\t50",
    "0.0001 mps",
    "50 kmh mph",
]


class _Graph:
    """Lanes 1..n side by side, left to right, in one direction.

    *solid* lists the lane ids a lane change may not cross into from the
    neighbour: they are reached through adjacentLeft/adjacentRight only.
    """

    def __init__(self, lanes: int, solid: tuple[int, ...] = ()) -> None:
        self.lanes = lanes
        self.solid = set(solid)

    def _lane(self, lane_id: int, changeable: bool) -> Any:
        if not 1 <= lane_id <= self.lanes:
            return None
        if (lane_id in self.solid) == changeable:
            return None
        return SimpleNamespace(id=lane_id, attributes={})

    def left(self, lanelet: Any) -> Any:
        return self._lane(lanelet.id - 1, True)

    def adjacentLeft(self, lanelet: Any) -> Any:  # noqa: N802 - Lanelet2's name
        return self._lane(lanelet.id - 1, False)

    def right(self, lanelet: Any) -> Any:
        return self._lane(lanelet.id + 1, True)

    def adjacentRight(self, lanelet: Any) -> Any:  # noqa: N802 - Lanelet2's name
        return self._lane(lanelet.id + 1, False)

    def following(self, lanelet: Any) -> list[Any]:
        return []

    def previous(self, lanelet: Any) -> list[Any]:
        return []


class TestOnLanelet:
    def test_location_and_subtype_are_the_tags(self) -> None:
        lanelet = _fake_lanelet(location="nonurban", subtype="highway")
        assert probes.lanelet_location.on_lanelet(lanelet, None, None) == "nonurban"  # type: ignore[attr-defined]
        assert probes.lanelet_subtype.on_lanelet(lanelet, None, None) == "highway"  # type: ignore[attr-defined]

    def test_an_untagged_lanelet_reads_nothing(self) -> None:
        lanelet = _fake_lanelet()
        assert probes.lanelet_location.on_lanelet(lanelet, None, None) is None  # type: ignore[attr-defined]
        assert probes.lanelet_subtype.on_lanelet(lanelet, None, None) is None  # type: ignore[attr-defined]
        assert probes.lanelet_speed_limit_kph.on_lanelet(lanelet, None, None) is None  # type: ignore[attr-defined]

    def test_the_speed_limit_is_the_tag(self) -> None:
        lanelet = _fake_lanelet(speed_limit="40")
        assert probes.speed_limit_kph.on_lanelet(lanelet, None, None) == 40.0  # type: ignore[attr-defined]
        assert probes.lanelet_speed_limit_kph.on_lanelet(lanelet, None, None) == 40.0  # type: ignore[attr-defined]

    def test_without_the_tag_the_run_reads_carlas_limit(self) -> None:
        # speed_limit_kph falls back to CARLA at run time: the map cannot tell.
        on = probes.speed_limit_kph.on_lanelet  # type: ignore[attr-defined]
        assert on(_fake_lanelet(), None, None) is UNDECIDED

    def test_a_speed_limit_that_is_not_a_number(self) -> None:
        # The run falls back to CARLA's limit (speed_limit_kph) or reads
        # nothing (lanelet_speed_limit_kph).
        lanelet = _fake_lanelet(speed_limit="fast")
        on = probes.speed_limit_kph.on_lanelet  # type: ignore[attr-defined]
        assert on(lanelet, None, None) is UNDECIDED
        assert probes.lanelet_speed_limit_kph.on_lanelet(lanelet, None, None) is None  # type: ignore[attr-defined]

    @pytest.mark.parametrize("tag", ["nan", "inf", "-inf", "0", "-5"])
    def test_a_speed_limit_that_is_not_finite_and_positive(self, tag: str) -> None:
        # A bad tag reads as a missing one (#1798): undecided on the map, as
        # the run falls back to CARLA's limit, not a bogus bucket or NaN.
        lanelet = _fake_lanelet(speed_limit=tag)
        on = probes.speed_limit_kph.on_lanelet  # type: ignore[attr-defined]
        assert on(lanelet, None, None) is UNDECIDED
        assert probes.lanelet_speed_limit_kph.on_lanelet(lanelet, None, None) is None  # type: ignore[attr-defined]
        assert probes.lanelet_speed_limit(lanelet) is None

    @pytest.mark.parametrize("tag", ["nan", "inf", "0", "-5"])
    def test_a_bad_speed_limit_leaves_the_route_undecided(
        self, tag: str, nishishinjuku: tuple[Any, Any]
    ) -> None:
        # Every lanelet of the route read as if tagged *tag*: its metres are
        # undecided, under no bucket, and no NaN reaches the output.
        def limit(world: Any) -> Any:
            return None

        bad = _fake_lanelet(speed_limit=tag)
        limit.on_lanelet = lambda ll, m, g: probes.speed_limit_kph.on_lanelet(  # type: ignore[attr-defined]
            bad, m, g
        )
        x = OddAttribute("x", limit, unit="km/h", buckets=[0, 30, 60, 120])
        odd = OddDefinition("t", [x])
        route = _cover(odd, LEFT_TURN, nishishinjuku)
        assert route.expected_m["x"] == {
            UNDECIDED_BUCKET: pytest.approx(route.length_m)
        }
        summary = combine_route_coverage(odd, [route])
        assert summary.undetermined == ["x"]
        json.dumps(route.describe(), allow_nan=False)
        json.dumps(summary.describe(), allow_nan=False)

    @pytest.mark.parametrize("tag", _LANELET2_SPEED_LIMITS)
    def test_a_speed_limit_reads_as_lanelet2_reads_it(self, tag: str) -> None:
        # A unit after the number is Lanelet2's too (#4095): the km/h equal
        # its traffic rules' (Attribute::asVelocity), not a missing tag.
        lanelet = _lanelet2_lanelet(speed_limit=tag)
        rules = lanelet2.traffic_rules.create(
            lanelet2.traffic_rules.Locations.Germany,
            lanelet2.traffic_rules.Participants.Vehicle,
        )
        expected = rules.speedLimit(lanelet).speedLimit
        assert expected > 0.0
        assert probes.lanelet_speed_limit(lanelet) == pytest.approx(expected, rel=1e-12)
        on = probes.speed_limit_kph.on_lanelet  # type: ignore[attr-defined]
        assert on(lanelet, None, None) == pytest.approx(expected, rel=1e-12)
        assert probes._speed_limit_tag(tag) == pytest.approx(expected, rel=1e-12)

    @pytest.mark.parametrize(
        ("tag", "kph"),
        [
            # Lanelet2 searches the whole rest for the unit, m/s first.
            ("50 foo m/s", 180.0),
            ("50 mph m/s", 180.0),
            ("50e km/h", 50.0),
            ("50.5.5 km/h", 50.5),
            # std::stod reads hexadecimal numbers and signed exponents.
            ("0x10", 16.0),
            ("0x10 km/h", 16.0),
            ("5e-1 m/s", 1.8),
            # Something after the number that is no unit: no velocity.
            ("50 kph", None),
        ],
    )
    def test_a_speed_limit_reads_as_lanelet2_core_reads_it(
        self, tag: str, kph: Any
    ) -> None:
        # Where simple-lanelet2's traffic rules part from lanelet2_core's
        # Attribute::asVelocity (src/Attribute.cpp), which Autoware runs on,
        # a tag float() refuses reads as lanelet2_core reads it.
        expected = None if kph is None else pytest.approx(kph, rel=1e-12)
        assert probes._speed_limit_tag(tag) == expected

    @pytest.mark.parametrize(
        ("tag", "kph"),
        [
            # lanelet2_core reads no velocity off these (stod leaves blanks,
            # "_000" or non-ASCII digits behind), simple-lanelet2 not off all
            # of them; float() reads them, as master did, and wins.
            ("50 ", 50.0),
            ("50\t", 50.0),
            (" 50 ", 50.0),
            ("50\u00a0", 50.0),
            ("1_000", 1000.0),
            ("+5_0.5", 50.5),
            ("\u0661\u0662", 12.0),
            ("\uff15\uff10", 50.0),
            (" 1e-310", 1e-310),
            # ... and its infinities and NaNs are still refused.
            ("infinity", None),
            ("-Infinity", None),
            (" nan ", None),
        ],
    )
    def test_a_number_float_reads_is_read_as_before(self, tag: str, kph: Any) -> None:
        # No tag master read as a finite number above 0 reads otherwise now.
        if kph is not None:
            assert float(tag) == kph
        assert probes._speed_limit_tag(tag) == kph
        assert probes.lanelet_speed_limit(_fake_lanelet(speed_limit=tag)) == kph

    @pytest.mark.parametrize(
        "tag",
        ["50 kph", "50 KM/H", "50 Kmh", "50 mi/h", "50 knots", "50 km", "50 m / s"],
    )
    def test_a_speed_limit_in_an_unknown_unit_reads_as_no_tag(self, tag: str) -> None:
        # Lanelet2 reads no velocity off it (its traffic rules: 0 km/h), so
        # it reads as a missing tag: undecided on the map, CARLA's at run time.
        lanelet = _lanelet2_lanelet(speed_limit=tag)
        rules = lanelet2.traffic_rules.create(
            lanelet2.traffic_rules.Locations.Germany,
            lanelet2.traffic_rules.Participants.Vehicle,
        )
        assert rules.speedLimit(lanelet).speedLimit == 0.0
        assert probes.lanelet_speed_limit(lanelet) is None
        on = probes.speed_limit_kph.on_lanelet  # type: ignore[attr-defined]
        assert on(lanelet, None, None) is UNDECIDED

    @pytest.mark.parametrize(
        "tag",
        [
            "nan",
            "inf",
            "-inf",
            "0",
            "-5",
            "nan km/h",
            "inf mph",
            "0 km/h",
            "-0",
            "-30 mph",
            "-10 m/s",
            "1e999",
            "1e-310 km/h",
        ],
    )
    def test_a_speed_limit_with_a_unit_that_is_not_finite_and_positive(
        self, tag: str
    ) -> None:
        # A unit does not lift #1798's refusal of a bad number.
        lanelet = _lanelet2_lanelet(speed_limit=tag)
        assert probes.lanelet_speed_limit(lanelet) is None
        assert probes._speed_limit_tag(tag) is None

    @pytest.mark.parametrize(
        ("tag", "kph"), [("50", 50.0), ("40", 40.0), ("12.5", 12.5), ("1e2", 100.0)]
    )
    def test_a_plain_number_is_km_h(self, tag: str, kph: float) -> None:
        assert probes._speed_limit_tag(tag) == kph
        assert probes.lanelet_speed_limit(_fake_lanelet(speed_limit=tag)) == kph

    def test_a_junction_lanelet_has_a_turn_direction(self) -> None:
        on = probes.in_junction.on_lanelet  # type: ignore[attr-defined]
        assert on(_fake_lanelet(turn_direction="left"), None, _Graph(1)) is True
        assert on(_fake_lanelet(), None, _Graph(1)) is False
        # Beside an untagged lane, a tagged one is a turn pocket before the
        # junction (#3083).
        assert on(_fake_lanelet(turn_direction="left"), None, _Graph(2)) is False

    def test_lane_count_is_every_lane_beside_and_nothing_in_a_junction(self) -> None:
        on = probes.lane_count.on_lanelet  # type: ignore[attr-defined]
        assert on(_fake_lanelet(), None, _Graph(3)) == 3  # lane 1 of 3
        # Lanes behind a solid line count too.
        assert on(_fake_lanelet(), None, _Graph(4, solid=(2, 4))) == 4
        assert on(_fake_lanelet(turn_direction="straight"), None, _Graph(1)) is None
        # A turn pocket beside untagged lanes counts them, as they count it
        # (#3083).
        assert on(_fake_lanelet(turn_direction="right"), None, _Graph(3)) == 3

    def test_lane_count_counts_lanes_behind_a_solid_line_on_the_map(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        lanelet_map, graph = nishishinjuku
        on = probes.lane_count.on_lanelet  # type: ignore[attr-defined]
        # 9 has no lane-changeable neighbour, but three lanes to its right.
        assert [x.id for x in graph.besides(lanelet_map.laneletLayer[9])] == [9]
        assert on(lanelet_map.laneletLayer[9], lanelet_map, graph) == 4
        # intersection_passing's approaches: 242 and 243 lie side by side.
        assert on(lanelet_map.laneletLayer[242], lanelet_map, graph) > 1
        assert on(lanelet_map.laneletLayer[243], lanelet_map, graph) == on(
            lanelet_map.laneletLayer[242], lanelet_map, graph
        )

    def test_on_the_fixture_map(self, nishishinjuku: tuple[Any, Any]) -> None:
        lanelet_map, graph = nishishinjuku
        straight, junction = (
            lanelet_map.laneletLayer[183],
            lanelet_map.laneletLayer[411],
        )

        def read(probe: Any, lanelet: Any) -> Any:
            return probe.on_lanelet(lanelet, lanelet_map, graph)

        assert read(probes.lanelet_location, straight) == "urban"
        assert read(probes.lanelet_subtype, straight) == "road"
        assert read(probes.speed_limit_kph, straight) == 60.0
        assert read(probes.in_junction, straight) is False
        assert read(probes.lane_count, straight) == 3  # 182, 183, 184
        assert read(probes.in_junction, junction) is True
        assert read(probes.lane_count, junction) is None

    def test_what_only_the_run_knows_has_no_lanelet_form(self) -> None:
        for probe in (
            probes.ego_speed_kph,
            probes.rain,
            probes.fog,
            probes.illumination,
            probes.traffic_density,
            probes.pedestrian_nearby,
        ):
            assert not hasattr(probe, "on_lanelet"), probe

    def test_a_concept_nothing_measures_is_missing_on_a_route_too(self) -> None:
        assert _missing.on_lanelet(_fake_lanelet(), None, None) is None  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------


class TestPlanRoute:
    def test_the_shortest_path_from_start_to_goal(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        planned = plan_route(LEFT_TURN, *nishishinjuku)
        assert [i for i, _ in planned] == [203, 411, 207]
        metres = dict(planned)
        assert metres[203] == pytest.approx(_length(nishishinjuku, 203) - 25.0)
        assert metres[411] == pytest.approx(_length(nishishinjuku, 411))
        assert metres[207] == pytest.approx(10.0)

    def test_through_the_waypoints_in_order(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        detour = PlannedRoute(
            start=LEFT_TURN.start,
            goal=LEFT_TURN.goal,
            via=(Lanelet2Pose(lanelet_id=415, s=0.0),),
        )
        ids = [i for i, _ in plan_route(detour, *nishishinjuku)]
        assert ids[:2] == [203, 415]  # straight on, not the left turn
        assert ids[-1] == 207
        assert len(ids) == len(set(ids))

    def test_a_waypoint_on_the_start_lanelet_adds_nothing(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        route = PlannedRoute(
            start=LEFT_TURN.start,
            goal=LEFT_TURN.goal,
            via=(Lanelet2Pose(lanelet_id=203, s=30.0), Lanelet2Pose(411, 0.0)),
        )
        assert [i for i, _ in plan_route(route, *nishishinjuku)] == [203, 411, 207]

    def test_a_lane_change_splits_the_length(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        lanelet_map, graph = nishishinjuku
        after = graph.following(lanelet_map.laneletLayer[184])[0].id
        route = PlannedRoute(
            start=Lanelet2Pose(lanelet_id=183, s=0.0),
            goal=Lanelet2Pose(lanelet_id=after, s=5.0),
        )
        planned = plan_route(route, lanelet_map, graph)
        assert [i for i, _ in planned] == [183, 184, after]
        metres = dict(planned)
        assert metres[183] == pytest.approx(_length(nishishinjuku, 183) / 2)
        # From abreast of 183's middle: about half of 184, not exactly.
        middle = _length(nishishinjuku, 183) / 2
        assert metres[184] == pytest.approx(
            _length(nishishinjuku, 184) - _abreast_of(nishishinjuku, 183, middle, 184)
        )
        assert metres[184] == pytest.approx(_length(nishishinjuku, 184) / 2, abs=0.1)

    def test_a_lane_change_past_the_middle_crosses_at_the_start(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        # 157 and 158 run side by side; the start is past 157's middle (#958).
        start = 0.8 * _length(nishishinjuku, 157)
        goal = 0.95 * _length(nishishinjuku, 158)
        route = PlannedRoute(
            start=Lanelet2Pose(157, start), goal=Lanelet2Pose(158, goal)
        )
        planned = plan_route(route, *nishishinjuku)
        assert [i for i, _ in planned] == [157, 158]
        assert planned[0][1] == pytest.approx(0.0)
        assert planned[1][1] == pytest.approx(
            goal - _abreast_of(nishishinjuku, 157, start, 158)
        )

    def test_a_goal_before_the_middle_beside_crosses_abreast_of_it(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        start = 0.1 * _length(nishishinjuku, 157)
        goal = 0.3 * _length(nishishinjuku, 158)
        route = PlannedRoute(
            start=Lanelet2Pose(157, start), goal=Lanelet2Pose(158, goal)
        )
        planned = plan_route(route, *nishishinjuku)
        assert [i for i, _ in planned] == [157, 158]
        cross = _abreast_of(nishishinjuku, 158, goal, 157)
        assert planned[0][1] == pytest.approx(cross - start)
        # From abreast of the crossing to the goal: next to nothing, though
        # not exactly nothing, the lanes not quite parallel.
        assert planned[1][1] == pytest.approx(
            goal - _abreast_of(nishishinjuku, 157, cross, 158)
        )
        assert 0.0 <= planned[1][1] < 0.1

    def test_no_goal(self, nishishinjuku: tuple[Any, Any]) -> None:
        with pytest.raises(RouteError, match="no goal"):
            plan_route(PlannedRoute(start=LEFT_TURN.start), *nishishinjuku)

    def test_a_lanelet_the_map_does_not_have(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        route = PlannedRoute(start=LEFT_TURN.start, goal=Lanelet2Pose(999999999, 0.0))
        with pytest.raises(RouteError, match="999999999"):
            plan_route(route, *nishishinjuku)

    def test_no_path(self, nishishinjuku: tuple[Any, Any]) -> None:
        # 411 turns into 207 and nowhere else: 203, before it, is behind it.
        route = PlannedRoute(start=Lanelet2Pose(411, 0.0), goal=Lanelet2Pose(203, 0.0))
        lanelet_map, graph = nishishinjuku
        if graph.shortestPath(
            lanelet_map.laneletLayer[411], lanelet_map.laneletLayer[203]
        ):
            pytest.skip("the fixture map routes round the block")
        with pytest.raises(RouteError, match="no route"):
            plan_route(route, lanelet_map, graph)

    def test_no_map_loaded(self) -> None:
        saved = MapManager._instance
        MapManager.reset()
        try:
            with pytest.raises(RouteError, match="no Lanelet2 map"):
                plan_route_coverage(default_odd(), LEFT_TURN)
        finally:
            MapManager._instance = saved

    def test_a_scenario_is_read_for_its_spawn_waypoints_and_goal(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        scenario = SimpleNamespace(
            ego_config=object(),
            _spawn_pose=LEFT_TURN.start,
            goal_pose=LEFT_TURN.goal,
            waypoint_poses=[],
        )
        coverage = _cover(default_odd(), scenario, nishishinjuku)
        assert coverage.lanelet_ids == [203, 411, 207]
        scenario._spawn_pose = None
        with pytest.raises(RouteError, match="spawn"):
            _cover(default_odd(), scenario, nishishinjuku)


#: 285 is on a block the fixture map routes round: 285, 299, 130, a lane
#: change to 131, 305, and 285 again.
LOOP = [285, 299, 130, 131, 305, 285]


class TestALegBehindItsStart:
    """A stop behind the one before it on the same lanelet is reached round a
    loop, not by driving backwards along it (#917)."""

    def test_no_loop_back_is_no_path(self, nishishinjuku: tuple[Any, Any]) -> None:
        # 203's followers, 411 and 415, have no path back to it.
        route = PlannedRoute(start=Lanelet2Pose(203, 25.0), goal=Lanelet2Pose(203, 5.0))
        from autoware_carla_scenario.odd.route_plan import route_lanelets, route_poses

        with pytest.raises(RouteError, match="no route from lanelet 203"):
            plan_route(route, *nishishinjuku)
        with pytest.raises(RouteError):
            route_lanelets(route, *nishishinjuku)
        with pytest.raises(RouteError):
            route_poses(route, *nishishinjuku, 5.0)

    def test_straight_legs_go_straight_to_it(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        from autoware_carla_scenario.odd.route_plan import route_poses

        route = PlannedRoute(start=Lanelet2Pose(203, 25.0), goal=Lanelet2Pose(203, 5.0))
        poses = route_poses(route, *nishishinjuku, 5.0, straight_legs=True)
        assert poses == [Lanelet2Pose(203, 5.0)]

    def test_round_the_loop(self, nishishinjuku: tuple[Any, Any]) -> None:
        from autoware_carla_scenario.odd.route_plan import route_lanelets, route_poses

        route = PlannedRoute(
            start=Lanelet2Pose(285, 40.0), goal=Lanelet2Pose(285, 10.0)
        )
        assert [int(ll.id) for ll in route_lanelets(route, *nishishinjuku)] == LOOP
        planned = plan_route(route, *nishishinjuku)
        assert [i for i, _ in planned] == LOOP
        # The first time from the start to the end of 285, the last from its
        # beginning to the goal.
        assert planned[0][1] == pytest.approx(_length(nishishinjuku, 285) - 40.0)
        assert planned[-1][1] == pytest.approx(10.0)
        assert planned[1][1] == pytest.approx(_length(nishishinjuku, 299))

        poses = route_poses(route, *nishishinjuku, 5.0)
        assert poses[0] == Lanelet2Pose(285, 40.0)
        assert poses[-1] == Lanelet2Pose(285, 10.0)
        ids = [p.lanelet_id for p in poses]
        assert [i for n, i in enumerate(ids) if n == 0 or ids[n - 1] != i] == LOOP
        first = [p.s for p in poses[: ids.index(299)]]
        last = [p.s for p in poses[len(ids) - ids[::-1].index(305) :]]
        assert first[0] == 40.0 and first == sorted(first)
        assert last[0] == 0.0 and last[-1] == 10.0 and last == sorted(last)

    def test_the_loop_may_start_with_a_lane_change(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        from autoware_carla_scenario.odd.route_plan import route_lanelets

        # None of 157's own followers leads back to it; the lane beside it,
        # 158, does, as any other leg could change to it.
        lanelet_map, graph = nishishinjuku
        lanelet = lanelet_map.laneletLayer[157]
        assert 158 not in [int(ll.id) for ll in graph.following(lanelet)]
        length = _length(nishishinjuku, 157)
        route = PlannedRoute(
            start=Lanelet2Pose(157, 0.8 * length),
            goal=Lanelet2Pose(157, 0.2 * length),
        )
        ids = [int(ll.id) for ll in route_lanelets(route, *nishishinjuku)]
        assert ids[:2] == [157, 158] and ids[-1] == 157 and ids.count(157) == 2
        planned = plan_route(route, *nishishinjuku)
        # Left by a lane change past its middle: right at the start, so none
        # of it, then 158 from abreast of the start on (#958), and 157 to
        # the goal on its way back round.
        assert planned[0][1] == pytest.approx(0.0)
        assert planned[1][1] == pytest.approx(
            _length(nishishinjuku, 158)
            - _abreast_of(nishishinjuku, 157, 0.8 * length, 158)
        )
        assert planned[-1][1] == pytest.approx(0.2 * length)

    def test_a_waypoint_behind_the_one_before(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        from autoware_carla_scenario.odd.route_plan import route_poses

        route = PlannedRoute(
            start=Lanelet2Pose(285, 10.0),
            via=(Lanelet2Pose(285, 40.0),),
            goal=Lanelet2Pose(285, 30.0),
        )
        planned = plan_route(route, *nishishinjuku)
        assert [i for i, _ in planned] == LOOP
        assert planned[0][1] == pytest.approx(_length(nishishinjuku, 285) - 10.0)
        assert planned[-1][1] == pytest.approx(30.0)
        poses = route_poses(route, *nishishinjuku, 5.0)
        assert Lanelet2Pose(285, 40.0) in poses
        assert poses[0] == Lanelet2Pose(285, 10.0)
        assert poses[-1] == Lanelet2Pose(285, 30.0)

    def test_ahead_on_the_lanelet_is_along_it(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        route = PlannedRoute(
            start=Lanelet2Pose(285, 10.0), goal=Lanelet2Pose(285, 40.0)
        )
        assert plan_route(route, *nishishinjuku) == [(285, pytest.approx(30.0))]

    def test_the_goal_at_the_start_is_no_way(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        route = PlannedRoute(
            start=Lanelet2Pose(285, 10.0), goal=Lanelet2Pose(285, 10.0)
        )
        assert plan_route(route, *nishishinjuku) == [(285, 0.0)]

    def test_a_walker_turns_round_on_the_lanelet(self) -> None:
        from autoware_carla_scenario.odd.route_plan import route_poses

        lanelet_map, graph = _walkway_pair()
        route = PlannedRoute(start=Lanelet2Pose(1, 8.0), goal=Lanelet2Pose(1, 2.0))
        poses = route_poses(route, lanelet_map, graph, 2.0, bidirectional=True)
        assert [p.s for p in poses] == [8.0, 6.0, 4.0, 2.0]


class TestALegBehindItsStartOnTheLaneBeside:
    """A stop behind the one before it on a lane beside it is not reached by
    changing lanes there and driving backwards (#2807): round a loop, as on
    the same lanelet, or no route at all."""

    def test_round_the_loop(self, nishishinjuku: tuple[Any, Any]) -> None:
        from autoware_carla_scenario.odd.route_plan import route_lanelets, route_poses

        # 130 and 131 run side by side on the block LOOP goes round.
        lanelet_map, graph = nishishinjuku
        assert graph.right(lanelet_map.laneletLayer[130]).id == 131
        start = Lanelet2Pose(130, 0.8 * _length(nishishinjuku, 130))
        goal = Lanelet2Pose(131, 0.2 * _length(nishishinjuku, 131))
        route = PlannedRoute(start=start, goal=goal)
        ids = [int(ll.id) for ll in route_lanelets(route, *nishishinjuku)]
        assert ids == [130, 131, 305, 285, 299, 130, 131]
        planned = plan_route(route, *nishishinjuku)
        assert [i for i, _ in planned] == ids
        # Round the block, not 0 m.
        assert sum(m for _, m in planned) > 100.0
        poses = route_poses(route, *nishishinjuku, 5.0)
        assert poses[0] == start and poses[-1] == goal
        # Never back along 131 from where the lane change joins it.
        first = [p.s for p in poses[: [p.lanelet_id for p in poses].index(305)]]
        on_131 = first[1:]
        assert on_131 == sorted(on_131)
        assert on_131[0] >= _abreast_of(nishishinjuku, 130, start.s, 131) - 1e-6

    def test_no_loop_back_is_no_path(self, nishishinjuku: tuple[Any, Any]) -> None:
        from autoware_carla_scenario.odd.route_plan import route_lanelets, route_poses

        lanelet_map, graph = nishishinjuku
        assert graph.left(lanelet_map.laneletLayer[4]).id == 3
        route = PlannedRoute(start=Lanelet2Pose(4, 50.0), goal=Lanelet2Pose(3, 10.0))
        # As on the lanelet itself: 4 has no loop back round.
        with pytest.raises(RouteError, match="no route from lanelet 4 back round"):
            plan_route(
                PlannedRoute(start=route.start, goal=Lanelet2Pose(4, 10.0)),
                *nishishinjuku,
            )
        with pytest.raises(RouteError, match=r"lanelet 3 \(goal is behind"):
            plan_route(route, *nishishinjuku)
        with pytest.raises(RouteError):
            route_lanelets(route, *nishishinjuku)
        with pytest.raises(RouteError):
            route_poses(route, *nishishinjuku, 5.0)
        # Straight there, for whatever follows the poses.
        assert route_poses(route, *nishishinjuku, 5.0, straight_legs=True) == [
            Lanelet2Pose(3, 10.0)
        ]

    def test_a_waypoint_behind_on_the_lane_beside(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        with pytest.raises(RouteError, match="waypoint 1 is behind"):
            plan_route(
                PlannedRoute(
                    start=Lanelet2Pose(4, 50.0),
                    via=(Lanelet2Pose(3, 10.0),),
                    goal=Lanelet2Pose(3, 60.0),
                ),
                *nishishinjuku,
            )

    @pytest.mark.parametrize(
        ("start", "goal"),
        [(0.2, 0.8), (0.5, 0.5), (0.8, 0.95)],
        ids=["ahead", "abreast", "ahead-past-the-middle"],
    )
    def test_ahead_on_the_lane_beside_is_a_lane_change(
        self, nishishinjuku: tuple[Any, Any], start: float, goal: float
    ) -> None:
        route = PlannedRoute(
            start=Lanelet2Pose(130, start * _length(nishishinjuku, 130)),
            goal=Lanelet2Pose(131, goal * _length(nishishinjuku, 131)),
        )
        assert [i for i, _ in plan_route(route, *nishishinjuku)] == [130, 131]

    def test_two_lane_changes_to_behind(self, nishishinjuku: tuple[Any, Any]) -> None:
        """3, 4 and 98 side by side, left to right: across both to behind."""
        from autoware_carla_scenario.odd.route_plan import route_lanelets

        lanelet_map, graph = nishishinjuku
        layer = lanelet_map.laneletLayer
        assert graph.right(layer[3]).id == 4 and graph.right(layer[4]).id == 98
        ahead = PlannedRoute(
            start=Lanelet2Pose(3, 0.2 * _length(nishishinjuku, 3)),
            goal=Lanelet2Pose(98, 0.8 * _length(nishishinjuku, 98)),
        )
        assert [int(ll.id) for ll in route_lanelets(ahead, *nishishinjuku)] == [
            3,
            4,
            98,
        ]
        behind = PlannedRoute(
            start=Lanelet2Pose(3, 0.8 * _length(nishishinjuku, 3)),
            goal=Lanelet2Pose(98, 0.2 * _length(nishishinjuku, 98)),
        )
        with pytest.raises(RouteError, match=r"lanelet 98 \(goal is behind"):
            route_lanelets(behind, *nishishinjuku)

    def test_a_staggered_lane_beside_is_measured_on_itself(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        """115 starts about 10 m before 114, beside it: a goal on 115 before
        114's start is behind a leg that follows on to 114 and changes lanes,
        though abreast on 114 it would clamp to its start."""
        from autoware_carla_scenario.odd.route_plan import _runs_back

        lanelet_map, graph = nishishinjuku
        layer = lanelet_map.laneletLayer
        assert graph.right(layer[114]).id == 115
        before = graph.previous(layer[114])[0]
        path = [before, layer[114], layer[115]]
        begin = Lanelet2Pose(int(before.id), 0.0)
        assert _runs_back(path, begin, Lanelet2Pose(115, 2.0), graph)
        assert not _runs_back(path, begin, Lanelet2Pose(115, 20.0), graph)

    @pytest.mark.parametrize(
        ("start", "goal", "path"),
        [
            (Lanelet2Pose(112, 9.84), Lanelet2Pose(113, 1.33), [112, 113]),
            (Lanelet2Pose(140, 88.94), Lanelet2Pose(143, 76.42), [140, 141, 142, 143]),
        ],
        ids=["112-113", "140-143"],
    )
    def test_past_the_end_of_a_shorter_lane_beside(
        self,
        nishishinjuku: tuple[Any, Any],
        start: Lanelet2Pose,
        goal: Lanelet2Pose,
        path: list[int],
    ) -> None:
        """The start is abreast past the end of a shorter lane of the run
        (113, 1.5 m; 142 and 143), where carried forward clamps: the goal,
        8.6 m and 12.3 m behind, is found behind carried back (#2807)."""
        from autoware_carla_scenario.odd.route_plan import _runs_back, route_lanelets

        lanelet_map, graph = nishishinjuku
        layer = lanelet_map.laneletLayer
        assert _runs_back([layer[i] for i in path], start, goal, graph)
        ids = [
            int(ll.id)
            for ll in route_lanelets(
                PlannedRoute(start=start, goal=goal), lanelet_map, graph
            )
        ]
        # Round the block, not the lane changes alone.
        assert ids[0] == path[0] and ids[-1] == path[-1]
        assert len(ids) > len(path) + 10

    def test_a_two_way_road_is_driven_the_other_way_round(self) -> None:
        """On a *bidirectional* graph the leg takes the lanes against their
        direction rather than change lanes to behind (#2807)."""
        from autoware_carla_scenario.odd.route_plan import route_lanelets, route_poses

        lanelet_map, graph = _two_way_lanes()
        route = PlannedRoute(start=Lanelet2Pose(1, 8.0), goal=Lanelet2Pose(2, 2.0))
        path = route_lanelets(route, lanelet_map, graph, bidirectional=True)
        assert [(int(ll.id), ll.inverted()) for ll in path] == [(1, True), (2, True)]
        poses = route_poses(route, lanelet_map, graph, 2.0, bidirectional=True)
        assert poses[0] == route.start and poses[-1] == route.goal
        assert [p.s for p in poses] == sorted((p.s for p in poses), reverse=True)
        with pytest.raises(RouteError, match="goal is behind, beside it"):
            route_lanelets(route, lanelet_map, graph)

    def test_a_lane_change_after_another_lanelet_is_from_its_start(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        """Only the first lanelet is entered part-way: a lane change from a
        lanelet the leg follows on to starts where that lanelet does."""
        route = PlannedRoute(start=Lanelet2Pose(299, 5.0), goal=Lanelet2Pose(131, 0.0))
        assert [i for i, _ in plan_route(route, *nishishinjuku)] == [299, 130, 131]


# ---------------------------------------------------------------------------
# The verdict
# ---------------------------------------------------------------------------


class TestVerdict:
    def test_an_odd_without_modules_holds_everywhere(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        coverage = _cover(default_odd(), LEFT_TURN, nishishinjuku)
        assert coverage.inside_m == pytest.approx(coverage.length_m)
        assert not coverage.leaves_odd

    def test_a_lanelet_ruled_out_by_the_map_is_outside(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        odd = _map_odd()
        limit = _attribute(odd, SPEED_LIMIT)
        odd = _map_odd(OddModule("slow_roads", include_and=[limit.at_most(50)]))
        coverage = _cover(odd, LEFT_TURN, nishishinjuku)
        assert coverage.leaves_odd
        [outside] = coverage.outside()
        assert outside.lanelet_id == 203  # the 60 km/h approach
        assert outside.failing_modules == ["slow_roads"]
        assert coverage.outside_m == pytest.approx(outside.length_m)
        assert coverage.inside_m == pytest.approx(coverage.length_m - outside.length_m)

    def test_a_situation_not_driven_is_no_reason_to_be_outside(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        limit = _attribute(_map_odd(), SPEED_LIMIT)
        odd = _map_odd(
            OddModule("roads", include_and=[limit.at_most(100)]),
            OddModule("crawl", include_and=[limit.at_most(10)], situation=True),
        )
        coverage = _cover(odd, LEFT_TURN, nishishinjuku)
        assert not coverage.leaves_odd
        assert all(not ll.failing_modules for ll in coverage.lanelets)

    def test_what_the_map_cannot_tell_leaves_it_undecided(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        rain = OddAttribute("environment.rain", probes.rain, values=["none", "heavy"])
        odd = _map_odd(extra=(rain,))
        location = _attribute(odd, "scenery.location")
        odd = _map_odd(
            OddModule(
                "dry_city",
                include_and=[location.is_in(["urban"]), rain.is_in(["none"])],
            ),
            extra=(rain,),
        )
        coverage = _cover(odd, LEFT_TURN, nishishinjuku)
        assert not coverage.leaves_odd
        assert coverage.undecided_m == pytest.approx(coverage.length_m)
        assert all(
            ll.values["environment.rain"] is UNDECIDED for ll in coverage.lanelets
        )
        assert coverage.describe()["lanelets"][0]["values"]["environment.rain"] == (
            "undecided"
        )

    def test_an_open_attribute_does_not_save_a_lanelet_the_map_rules_out(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        rain = OddAttribute("environment.rain", probes.rain, values=["none", "heavy"])
        odd = _map_odd(extra=(rain,))
        location = _attribute(odd, "scenery.location")
        odd = _map_odd(
            OddModule(
                "dry_countryside",
                include_and=[location.is_in(["nonurban"]), rain.is_in(["none"])],
            ),
            extra=(rain,),
        )
        coverage = _cover(odd, LEFT_TURN, nishishinjuku)
        assert [ll.verdict for ll in coverage.lanelets] == ["outside"] * 3

    def test_a_derived_attribute_follows_its_sources(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        odd = _map_odd()
        limit = _attribute(odd, SPEED_LIMIT)
        rain = OddAttribute("environment.rain", probes.rain, values=["none", "heavy"])

        class Derived:
            def __init__(
                self, rules: list[tuple[str, Any]], sources: list[Any]
            ) -> None:
                self.rules = rules
                self.sources = sources

            def from_values(self, values: dict[str, Any]) -> Any:
                for literal, condition in self.rules:
                    verdict = condition.evaluate(values, {})
                    if verdict is None:
                        return None
                    if verdict:
                        return literal
                return None

            def __call__(self, world: Any) -> Any:
                return None

        fast = OddAttribute(
            "road_class",
            Derived(
                [("fast", limit.at_least(60)), ("slow", limit.less_than(60))], [limit]
            ),
            values=["fast", "slow"],
        )
        wet = OddAttribute(
            "wet",
            Derived(
                [("wet", rain.is_in(["heavy"])), ("dry", rain.is_in(["none"]))], [rain]
            ),
            values=["wet", "dry"],
        )
        odd = OddDefinition(
            "t",
            [*odd.attributes, rain, fast, wet],
            [OddModule("no_fast_roads", exclude_or=[fast.equals("fast")])],
        )
        coverage = _cover(odd, LEFT_TURN, nishishinjuku)
        assert [ll.values["road_class"] for ll in coverage.lanelets] == [
            "fast",
            "slow",
            "slow",
        ]
        assert all(ll.values["wet"] is UNDECIDED for ll in coverage.lanelets)
        assert [ll.verdict for ll in coverage.lanelets] == [
            "outside",
            "inside",
            "inside",
        ]
        assert "road_class" in coverage.map_attributes
        assert "wet" not in coverage.map_attributes

    def test_an_attribute_derived_by_expressions_is_decided_by_the_map(
        self, nishishinjuku: tuple[Any, Any], tmp_path: Path
    ) -> None:
        # #2577: openodd leaves derived_from empty for an attribute defined
        # by expressions, which was never counted as decided by the map.
        odd = _expression_derived_odd(tmp_path)
        assert _attribute(odd, "road.speed_class").derived_from == []
        coverage = _cover(odd, LEFT_TURN, nishishinjuku)
        assert coverage.map_attributes == ["road.speed_limit", "road.speed_class"]
        assert [ll.values["road.speed_class"] for ll in coverage.lanelets] == [
            "slow_road"
        ] * 3
        assert coverage.expected_m["road.speed_class"] == {
            "slow_road": pytest.approx(coverage.length_m)
        }
        summary = combine_route_coverage(odd, [coverage])
        assert summary.unreached["road.speed_class"] == ["fast_road"]
        lanelet_map, graph = nishishinjuku
        readings = lanelet_readings(
            odd, lanelet_map.laneletLayer[203], lanelet_map, graph
        )
        assert readings["road.speed_class"] == ("slow_road", "slow_road")

    def test_an_attribute_derived_by_expressions_from_the_run_is_not(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        rain = next(
            a
            for a in default_odd().attributes
            if a.derived and not a.derived_from and "rain" in a.name
        )
        coverage = _cover(default_odd(), LEFT_TURN, nishishinjuku)
        assert all(ll.values[rain.name] is UNDECIDED for ll in coverage.lanelets)
        assert rain.name not in coverage.map_attributes
        summary = combine_route_coverage(default_odd(), [coverage])
        assert rain.name not in summary.unreached
        assert rain.name not in summary.undetermined

    def test_an_attribute_derived_by_expressions_open_on_a_lanelet_is_undetermined(
        self,
        nishishinjuku: tuple[Any, Any],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        odd = _expression_derived_odd(tmp_path)
        lanelet_map, graph = nishishinjuku
        # Without a speed_limit tag the run reads CARLA's limit: the class is
        # open there.
        assert lanelet_readings(odd, _fake_lanelet(), lanelet_map, graph) == {}
        # 203 read as 70 km/h, 411 as untagged.
        probe = _attribute(odd, "road.speed_limit").probe
        monkeypatch.setattr(
            probe, "on_lanelet", lambda ll, m, g: 70.0 if ll.id == 203 else UNDECIDED
        )
        coverage = _cover(odd, [203, 411], nishishinjuku)
        assert [ll.values["road.speed_class"] for ll in coverage.lanelets] == [
            "fast_road",
            UNDECIDED,
        ]
        assert "road.speed_class" in coverage.map_attributes
        summary = combine_route_coverage(odd, [coverage])
        assert "road.speed_class" in summary.undetermined
        assert "road.speed_class" not in summary.unreached

    def test_a_goal_at_the_start_of_an_outside_lanelet_does_not_leave(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        odd = _map_odd()
        junction = _attribute(odd, JUNCTION_TYPE)
        odd = _map_odd(
            OddModule("no_junctions", exclude_and=[junction.equals("intersection")])
        )
        touching = PlannedRoute(start=LEFT_TURN.start, goal=Lanelet2Pose(411, 0.0))
        coverage = _cover(odd, touching, nishishinjuku)
        assert coverage.lanelets[-1].verdict == "outside"
        assert not coverage.leaves_odd
        driving = _cover(odd, LEFT_TURN, nishishinjuku)
        assert [ll.lanelet_id for ll in driving.outside()] == [411]

    def test_a_probe_that_raises_on_a_lanelet_reads_nothing(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        def broken(world: Any) -> Any:
            return None

        def boom(lanelet: Any, lanelet_map: Any, graph: Any) -> Any:
            raise RuntimeError("boom")

        broken.on_lanelet = boom  # type: ignore[attr-defined]
        x = OddAttribute("x", broken, values=[1, 2])
        odd = OddDefinition(
            "t", [x], [OddModule("needs_x", exclude_or=[x.is_unknown()])]
        )
        coverage = _cover(odd, [203], nishishinjuku)
        assert coverage.lanelets[0].values["x"] is None
        assert coverage.leaves_odd  # missing, and the ODD requires it
        assert coverage.expected_m["x"] == {
            MISSING_BUCKET: pytest.approx(_length(nishishinjuku, 203))
        }


def _expression_derived_odd(tmp_path: Path) -> OddDefinition:
    """A speed class derived by expressions from the lanelet's speed limit."""
    (tmp_path / "odd.yaml").write_text(
        "TAXONOMY:\n"
        "  road:\n"
        "    speed_limit: float speed_km_per_h\n"
        "    speed_class:\n"
        "      slow_road:\n"
        '        speed_limit: "< 65 km/h"\n'
        "      fast_road:\n"
        '        speed_limit: ">= 65 km/h"\n'
    )
    binding = tmp_path / "binding.yaml"
    binding.write_text(
        "openodd: [odd.yaml]\n"
        "name: derived\n"
        "probes:\n"
        "  road.speed_limit:\n"
        "    probe: speed_limit_kph\n"
        "    buckets: [0, 65, 130]\n"
    )
    return resolve_odd(str(binding))


# ---------------------------------------------------------------------------
# Expected coverage
# ---------------------------------------------------------------------------


class TestExpectedCoverage:
    def test_a_lanelet_only_touched_is_not_undecided(self) -> None:
        # #2577: outside() dropped a lanelet the route only touches (a goal
        # at s=0), undecided() did not.
        coverage = RouteCoverage(
            odd="t",
            name="r",
            lanelets=[
                RouteLanelet(1, 5.0, "undecided"),
                RouteLanelet(2, 0.0, "undecided"),
                RouteLanelet(3, 0.0, "outside"),
            ],
            expected_m={},
            map_attributes=[],
        )
        assert [ll.lanelet_id for ll in coverage.undecided()] == [1]
        assert coverage.outside() == []

    def test_metres_per_bucket(self, nishishinjuku: tuple[Any, Any]) -> None:
        coverage = _cover(default_odd(), LEFT_TURN, nishishinjuku)
        metres = dict(plan_route(LEFT_TURN, *nishishinjuku))
        speed = coverage.expected_m[SPEED_LIMIT]
        assert speed == {
            "[50, 60)": pytest.approx(metres[411] + metres[207]),
            "[60, 80)": pytest.approx(metres[203]),
        }
        assert list(speed) == ["[50, 60)", "[60, 80)"]  # in bucket order
        # Outside a junction there is no junction type: those metres are missing.
        assert coverage.expected_m[JUNCTION_TYPE] == {
            "intersection": pytest.approx(metres[411]),
            MISSING_BUCKET: pytest.approx(metres[203] + metres[207]),
        }
        # No lane count inside a junction, as at run time.
        assert coverage.expected_m[LANE_COUNT][MISSING_BUCKET] == pytest.approx(
            metres[411]
        )
        # What only the run can tell is not expected in any bucket.
        assert coverage.expected_m[TIME_OF_DAY] == {
            UNDECIDED_BUCKET: pytest.approx(coverage.length_m)
        }

    def test_a_route_given_as_lanelets_is_taken_whole(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        coverage = _cover(default_odd(), [203, 411], nishishinjuku)
        assert coverage.length_m == pytest.approx(
            _length(nishishinjuku, 203) + _length(nishishinjuku, 411)
        )

    @pytest.mark.parametrize(
        "route",
        [
            [203.0, 411.0],  # whole floats, as map_fit takes them (#2089)
            [np.int64(203), np.int32(411)],
            [np.float64(203.0), 411],
            ["203", 411],  # text, as int() read it before (#4097)
            (i for i in (203, 411)),
        ],
    )
    def test_lanelet_ids_that_are_whole_numbers(
        self, route: Any, nishishinjuku: tuple[Any, Any]
    ) -> None:
        coverage = _cover(default_odd(), route, nishishinjuku)
        assert coverage.lanelet_ids == [203, 411]
        assert all(type(i) is int for i in coverage.lanelet_ids)

    @pytest.mark.parametrize(
        ("route", "shown"),
        [
            ([203.5, 411], "203.5"),  # int() alone read it as 203 (#4097)
            ([203, 411.9], "411.9"),
            ([np.float32(203.25)], "203.25"),
            ([True], "True"),  # int() alone read it as lanelet 1
            ([203, False], "False"),
            ([np.bool_(True)], "True"),
            ([math.nan], "nan"),
            ([math.inf], "inf"),
            ([203, -math.inf], "inf"),
            ([None], "None"),
            (["abc"], "abc"),
        ],
    )
    def test_lanelet_ids_that_are_no_whole_numbers(
        self, route: Any, shown: str, nishishinjuku: tuple[Any, Any]
    ) -> None:
        with pytest.raises(TypeError, match=r"route lanelet id \d") as caught:
            _cover(default_odd(), route, nishishinjuku)
        assert shown in str(caught.value)

    @pytest.mark.parametrize(
        "value",
        [
            np.int64(2**53 + 1),
            np.int64(2**62 + 1),
            np.uint64(2**64 - 1),
            np.array(2**53 + 1),
            Decimal(2**53 + 1),
            "9007199254740993.0",
            b"9007199254740993",
        ],
    )
    def test_a_numpy_id_too_big_for_a_float_stays_exact(self, value: Any) -> None:
        # float() rounded np.int64(2**53 + 1) to lanelet 2**53 (#4097).
        text = value.decode() if isinstance(value, bytes) else str(value)
        exact = int(Decimal(text))
        assert _route_of([value]) == [exact]
        asked: list[Any] = []

        def exists(lanelet_id: Any) -> bool:
            asked.append(lanelet_id)
            return False

        lanelet_map: Any = SimpleNamespace(laneletLayer=SimpleNamespace(exists=exists))
        with pytest.raises(RouteError, match=f"names lanelet {exact}, not in"):
            _lanelet(lanelet_map, value, "start")
        assert asked == [exact]
        assert type(asked[0]) is int

    def test_an_int_subclass_id_is_a_plain_int(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        # Master's int() gave a plain int, which a report dumps as YAML and
        # prints as a number; an IntEnum or int subclass would not (#4097).
        class Lanelets(enum.IntEnum):
            START = 203
            TURN = 411

        class Id(int):
            pass

        ids = _route_of([Lanelets.START, Id(411)])
        assert ids == [203, 411]
        assert [type(i) for i in ids] == [int, int]
        coverage = _cover(default_odd(), [Lanelets.START, Id(411)], nishishinjuku)
        assert [type(i) for i in coverage.lanelet_ids] == [int, int]
        yaml.safe_dump(coverage.describe())  # a subclass is no YAML int
        asked: list[Any] = []

        def exists(lanelet_id: Any) -> bool:
            asked.append(lanelet_id)
            return False

        lanelet_map: Any = SimpleNamespace(laneletLayer=SimpleNamespace(exists=exists))
        for value in (Lanelets.TURN, Id(411)):
            with pytest.raises(RouteError, match="names lanelet 411, not in"):
                _lanelet(lanelet_map, value, "start")
        assert asked == [411, 411]
        assert [type(i) for i in asked] == [int, int]

    @pytest.mark.parametrize("route", [203, "203", b"203", object()])
    def test_a_route_that_is_no_list_of_ids(
        self, route: Any, nishishinjuku: tuple[Any, Any]
    ) -> None:
        with pytest.raises(TypeError, match="a route is a PlannedRoute"):
            _cover(default_odd(), route, nishishinjuku)

    @pytest.mark.parametrize("lanelet_id", [203.5, True, math.nan])
    def test_a_pose_on_no_whole_lanelet_id(
        self, lanelet_id: Any, nishishinjuku: tuple[Any, Any]
    ) -> None:
        route = PlannedRoute(
            start=Lanelet2Pose(lanelet_id=lanelet_id, s=25.0),
            goal=Lanelet2Pose(lanelet_id=207, s=10.0),
        )
        with pytest.raises(RouteError, match="the start's lanelet id"):
            plan_route(route, *nishishinjuku)
        with pytest.raises(RouteError, match="the start's lanelet id"):
            _cover(default_odd(), route, nishishinjuku)

    def test_a_pose_on_a_whole_float_lanelet_id(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        route = PlannedRoute(
            start=Lanelet2Pose(lanelet_id=203.0, s=25.0),  # type: ignore[arg-type]
            goal=Lanelet2Pose(lanelet_id=np.int64(207), s=10.0),  # type: ignore[arg-type]
        )
        assert [i for i, _ in plan_route(route, *nishishinjuku)] == [
            i for i, _ in plan_route(LEFT_TURN, *nishishinjuku)
        ]

    def test_a_batch_names_the_buckets_no_route_reaches(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        odd = _map_odd()
        location = _attribute(odd, "scenery.location")
        odd = _map_odd(
            OddModule("no_private", exclude_or=[location.is_in(["private"])])
        )
        routes = [
            _cover(odd, LEFT_TURN, nishishinjuku),
            _cover(odd, [183, 187], nishishinjuku),
        ]
        summary = combine_route_coverage(odd, routes)
        assert summary.expected_m["scenery.location"] == {
            "urban": pytest.approx(sum(r.length_m for r in routes))
        }
        # "private" is outside the ODD: not a target, so not unreached.
        assert summary.unreached["scenery.location"] == ["nonurban"]
        assert "[60, 80)" not in summary.unreached[SPEED_LIMIT]
        assert "[0, 30)" in summary.unreached[SPEED_LIMIT]
        assert summary.leaving == []
        json.dumps(summary.describe())

    def test_an_attribute_undecided_on_a_route_is_undetermined(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        lanelet_map, graph = nishishinjuku

        def lanes(world: Any) -> Any:
            return None

        # Decided on 203 only; undecided on the rest of the left turn.
        lanes.on_lanelet = lambda ll, m, g: 1 if ll.id == 203 else UNDECIDED  # type: ignore[attr-defined]
        x = OddAttribute("x", lanes, values=[1, 2, 3])
        y = OddAttribute("y", probes.lanelet_location, values=["urban", "nonurban"])
        odd = OddDefinition("t", [x, y])
        route = _cover(odd, LEFT_TURN, nishishinjuku)
        assert route.expected_m["x"][UNDECIDED_BUCKET] > 0
        summary = combine_route_coverage(odd, [route])
        assert summary.undetermined == ["x"]
        assert "x" not in summary.unreached
        assert summary.unreached == {"y": ["nonurban"]}
        assert summary.describe()["undetermined"] == ["x"]

    def test_attributes_only_the_run_reads_are_never_unreached(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        summary = combine_route_coverage(
            default_odd(), [_cover(default_odd(), LEFT_TURN, nishishinjuku)]
        )
        assert TIME_OF_DAY not in summary.unreached
        assert "ego_vehicle.ego_vehicle.velocity" not in summary.unreached


# ---------------------------------------------------------------------------
# scenario-odd route
# ---------------------------------------------------------------------------


def _speed_odd() -> OddDefinition:
    odd = _map_odd()
    limit = _attribute(odd, SPEED_LIMIT)
    return _map_odd(OddModule("slow_roads", include_and=[limit.at_most(50)]))


class TestCli:
    @pytest.fixture(autouse=True)
    def _fixture_map(
        self, nishishinjuku: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
    ) -> Iterator[None]:
        # The map is loaded once for the module, not once per command.
        import autoware_carla_scenario.sweeper.constraints as constraints
        import autoware_carla_scenario.sweeper.map_loader as map_loader

        monkeypatch.setattr(map_loader, "load_map", lambda paths: nishishinjuku[0])
        monkeypatch.setattr(
            constraints, "create_routing_graph", lambda m: nishishinjuku[1]
        )
        register_odd("route_test_slow_roads", _speed_odd)
        yield
        openodd.unregister_odd("route_test_slow_roads")

    MAP = [f"map.lanelet2_path={OSM_PATH}", f"map.xodr_path={XODR_PATH}"]

    def test_routes_inside_the_odd(self, capsys: Any) -> None:
        assert odd_main(["route", "default", "lane_change/left", *self.MAP]) == 0
        out = capsys.readouterr().out
        assert "lane_change/left: lanelets 183 -> 187 -> 348 -> 141" in out
        assert "unreached scenery.location: nonurban, private" in out

    def test_a_route_leaving_the_odd(self, capsys: Any) -> None:
        argv = [
            "route",
            "route_test_slow_roads",
            "scenario=lane_change/left",
            *self.MAP,
        ]
        assert odd_main(argv) == 1
        assert "OUTSIDE lanelet 183" in capsys.readouterr().out

    def test_json(self, capsys: Any) -> None:
        argv = [
            "route",
            "default",
            "intersection_passing/left_turn",
            "--json",
            *self.MAP,
        ]
        assert odd_main(argv) == 0
        out = json.loads(capsys.readouterr().out)
        # The goal intersection_passing derives from its expected route.
        assert out["routes"][0]["lanelet_ids"] == [203, 411, 207]
        assert out["not_planned"] == {}

    def test_a_route_that_cannot_be_planned(self, capsys: Any) -> None:
        argv = [
            "route",
            "default",
            "pedestrian_dart_out/pedestrian_dart_out",
            *self.MAP,
        ]
        assert odd_main(argv) == 2
        assert "NOT PLANNED: no goal" in capsys.readouterr().out

    @pytest.mark.parametrize("value", ["null", "[]", "460", "abc"])
    def test_scenario_settings_a_run_refuses_are_not_planned(
        self, value: str, capsys: Any
    ) -> None:
        # The run's own check refuses them before it starts (#3885): the
        # route is not planned, with the run's message rather than a
        # "no goal" or a bare error of its own.
        from autoware_carla_scenario.examples import run

        name = "intersection_passing/straight"
        overrides = [f"scenario.expected_route_lanelet_ids={value}", *self.MAP]
        with pytest.raises(ValueError) as refused:
            run._check_scenario_config(run._compose_config(name, overrides))
        assert odd_main(["route", "default", name, *overrides]) == 2
        out = capsys.readouterr().out
        assert f"{name}: NOT PLANNED: {refused.value}" in out
        assert "lanelets" not in out

    def test_scenario_settings_a_run_refuses_in_json(self, capsys: Any) -> None:
        name = "intersection_passing/straight"
        argv = [
            "route",
            "default",
            name,
            "scenario.expected_route_lanelet_ids=[]",
            "--json",
            *self.MAP,
        ]
        assert odd_main(argv) == 2
        out = json.loads(capsys.readouterr().out)
        assert out["routes"] == []
        assert "must name at least one lanelet" in out["not_planned"][name]

    def test_valid_scenario_settings_are_planned(self, capsys: Any) -> None:
        argv = [
            "route",
            "default",
            "intersection_passing/left_turn",
            "scenario.expected_route_lanelet_ids=[203,411,207]",
            "--json",
            *self.MAP,
        ]
        assert odd_main(argv) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["routes"][0]["lanelet_ids"] == [203, 411, 207]
        assert out["not_planned"] == {}

    def test_json_claims_no_unreached_bucket_when_nothing_was_planned(
        self, capsys: Any
    ) -> None:
        argv = [
            "route",
            "default",
            "pedestrian_dart_out/pedestrian_dart_out",
            "--json",
            *self.MAP,
        ]
        assert odd_main(argv) == 2
        out = json.loads(capsys.readouterr().out)
        assert out["routes"] == []
        assert "pedestrian_dart_out/pedestrian_dart_out" in out["not_planned"]
        assert out["unreached"] == {}

    def test_leaving_outranks_not_planned(self, capsys: Any) -> None:
        argv = [
            "route",
            "route_test_slow_roads",
            "lane_change/left",
            "pedestrian_dart_out/pedestrian_dart_out",
            *self.MAP,
        ]
        assert odd_main(argv) == 1

    def test_an_odd_that_cannot_be_read(self, capsys: Any) -> None:
        assert odd_main(["route", "no_such_odd", "lane_change/left"]) == 2
        assert "no_such_odd" in capsys.readouterr().err

    def test_an_unknown_option_is_not_a_scenario_config(self, capsys: Any) -> None:
        with pytest.raises(SystemExit) as exc:
            odd_main(["route", "default", "lane_change/left", "--jsn", *self.MAP])
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert "usage:" in err and "--jsn" in err

    def test_a_glob_matching_nothing(self, capsys: Any) -> None:
        assert odd_main(["route", "default", "no_such_scenario/*"]) == 2


# ---------------------------------------------------------------------------
# The runner's warning
# ---------------------------------------------------------------------------


class TestRunnerWarning:
    def _runner(self, odd: OddDefinition) -> Any:
        return SimpleNamespace(odd=odd)

    def _scenario(self) -> Any:
        return SimpleNamespace(
            ego_config=object(),
            _spawn_pose=LEFT_TURN.start,
            goal_pose=LEFT_TURN.goal,
            waypoint_poses=[],
        )

    def test_it_warns_when_the_route_leaves(
        self, nishishinjuku: tuple[Any, Any], caplog: Any
    ) -> None:
        saved = MapManager._instance
        MapManager.reset()
        manager = MapManager.get_instance()
        manager._lanelet_map, manager._routing_graph = nishishinjuku
        try:
            with caplog.at_level(logging.WARNING):
                ScenarioRunner._warn_if_route_leaves_odd(
                    self._runner(_speed_odd()), "s", self._scenario()
                )
        finally:
            MapManager._instance = saved
        assert "leaves ODD t" in caplog.text
        assert "203" in caplog.text

    def test_it_never_fails_the_run(self, caplog: Any) -> None:
        saved = MapManager._instance
        MapManager.reset()  # no map: the route cannot be planned
        try:
            with caplog.at_level(logging.WARNING):
                ScenarioRunner._warn_if_route_leaves_odd(
                    self._runner(_speed_odd()), "s", self._scenario()
                )
                ScenarioRunner._warn_if_route_leaves_odd(
                    SimpleNamespace(),  # type: ignore[arg-type]
                    "s",
                    self._scenario(),
                )
        finally:
            MapManager._instance = saved
        assert caplog.text == ""


class TestRoutePoses:
    """The route a backend-driven ego is handed, a pose every few metres."""

    def test_from_the_start_pose_to_the_goal_pose(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        from autoware_carla_scenario.odd.route_plan import route_poses

        poses = route_poses(LEFT_TURN, *nishishinjuku, 5.0)
        assert poses[0] == Lanelet2Pose(lanelet_id=203, s=25.0)
        assert poses[-1] == Lanelet2Pose(lanelet_id=207, s=10.0)
        assert list(dict.fromkeys(p.lanelet_id for p in poses)) == [203, 411, 207]

    def test_a_pose_every_step_along_each_lanelet(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        from autoware_carla_scenario.odd.route_plan import route_poses

        poses = route_poses(LEFT_TURN, *nishishinjuku, 5.0)
        on_203 = [p.s for p in poses if p.lanelet_id == 203]
        assert on_203[0] == 25.0
        assert all(b - a == pytest.approx(5.0) for a, b in zip(on_203, on_203[1:]))
        assert on_203[-1] > _length(nishishinjuku, 203) - 5.0

    def test_a_lane_change_crosses_at_the_middle(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        """Not the length of both lanelets: the path would double back."""
        from autoware_carla_scenario.odd.route_plan import route_poses

        lanelet_map, graph = nishishinjuku
        after = graph.following(lanelet_map.laneletLayer[184])[0].id
        route = PlannedRoute(
            start=Lanelet2Pose(lanelet_id=183, s=0.0),
            goal=Lanelet2Pose(lanelet_id=after, s=5.0),
        )
        poses = route_poses(route, lanelet_map, graph, 2.0)
        assert (
            max(p.s for p in poses if p.lanelet_id == 183)
            < _length(nishishinjuku, 183) / 2
        )
        assert min(p.s for p in poses if p.lanelet_id == 184) == pytest.approx(
            _abreast_of(nishishinjuku, 183, _length(nishishinjuku, 183) / 2, 184)
        )

    def test_a_lane_change_joins_abreast_not_at_half_the_other_length(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        """146 (18 m) and 147 (29 m) side by side: half of 147 is 5.5 m behind
        abreast of half of 146, so joining there would run back."""
        from autoware_carla_scenario.odd.route_plan import route_poses

        lanelet_map, graph = nishishinjuku
        assert graph.right(lanelet_map.laneletLayer[146]).id == 147
        first = Lanelet2Pose(146, 0.0)
        last = Lanelet2Pose(147, _length(nishishinjuku, 147))
        poses = route_poses(PlannedRoute(start=first, goal=last), *nishishinjuku, 2.0)
        assert poses[0] == first and poses[-1] == last
        middle = _length(nishishinjuku, 146) / 2
        assert max(p.s for p in poses if p.lanelet_id == 146) <= middle
        join = _abreast_of(nishishinjuku, 146, middle, 147)
        assert join > _length(nishishinjuku, 147) / 2 + 5.0
        assert min(p.s for p in poses if p.lanelet_id == 147) == pytest.approx(join)

    @pytest.mark.parametrize(
        ("start", "goal"),
        [(0.8, 0.95), (0.1, 0.3)],
        ids=["start-past-the-middle", "goal-before-the-middle"],
    )
    def test_a_lane_change_never_runs_back(
        self, nishishinjuku: tuple[Any, Any], start: float, goal: float
    ) -> None:
        """157 and 158 run side by side: the poses go forward from the start,
        not from either lanelet's middle (#958)."""
        from autoware_carla_scenario.odd.route_plan import route_poses

        first = Lanelet2Pose(157, start * _length(nishishinjuku, 157))
        last = Lanelet2Pose(158, goal * _length(nishishinjuku, 158))
        poses = route_poses(PlannedRoute(start=first, goal=last), *nishishinjuku, 5.0)
        assert poses[0] == first
        assert poses[-1] == last
        # Each pose's s projected onto 158: never decreasing, none behind the start.
        along = [
            p.s if p.lanelet_id == 158 else _abreast_of(nishishinjuku, 157, p.s, 158)
            for p in poses
        ]
        assert all(b >= a - 1e-6 for a, b in zip(along, along[1:]))
        assert min(along) >= along[0] - 1e-6

    @pytest.mark.parametrize(
        ("start", "goal", "lanelets", "join"),
        [
            (Lanelet2Pose(142, 85.0), Lanelet2Pose(148, 20.0), [142, 143, 148], 8.3),
            (Lanelet2Pose(112, 6.6), Lanelet2Pose(116, 10.0), [112, 113, 116], 5.1),
        ],
        ids=["142-143-148", "112-113-116"],
    )
    def test_a_lane_change_past_the_end_of_the_lane_beside_joins_on(
        self,
        nishishinjuku: tuple[Any, Any],
        start: Lanelet2Pose,
        goal: Lanelet2Pose,
        lanelets: list[int],
        join: float,
    ) -> None:
        """The start is past where the lane beside ends: the poses join the
        lanelet after it abreast of the start, not at its beginning, behind
        (#4407)."""
        from autoware_carla_scenario.odd.route_plan import route_lanelets, route_poses

        route = PlannedRoute(start=start, goal=goal)
        assert [int(ll.id) for ll in route_lanelets(route, *nishishinjuku)] == lanelets
        poses = route_poses(route, *nishishinjuku, 5.0)
        assert poses[0] == start and poses[-1] == goal
        # The lane changed to lies wholly behind: no pose on it.
        assert lanelets[1] not in {p.lanelet_id for p in poses}
        assert poses[1].lanelet_id == lanelets[2]
        assert poses[1].s == pytest.approx(join, abs=0.1)
        ahead = [_forward(nishishinjuku, start, p) for p in poses]
        assert all(b >= a - 0.5 for a, b in zip(ahead, ahead[1:]))
        assert min(ahead) >= -0.5

    def test_a_lane_change_past_the_end_of_the_lane_beside_metres(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        """Only the 148 driven from abreast of the start is counted (#4407)."""
        route = PlannedRoute(
            start=Lanelet2Pose(142, 85.0), goal=Lanelet2Pose(148, 20.0)
        )
        planned = plan_route(route, *nishishinjuku)
        assert [i for i, _ in planned] == [142, 143, 148]
        assert planned[0][1] == pytest.approx(0.0)
        assert planned[1][1] == pytest.approx(0.0)
        join = _abreast_of(nishishinjuku, 142, 85.0, 148)
        assert planned[2][1] == pytest.approx(20.0 - join)
        assert planned[2][1] == pytest.approx(11.7, abs=0.1)

    def test_lane_changes_near_a_lanelets_end_never_run_back(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        """Every lane change from near a lanelet's end to a lanelet after the
        lane beside: each pose is ahead of the one before (#4407).  Goals
        abreast of or behind the start are left out: a leg changing lanes
        and then following on to such a goal is not refused (``_runs_back``
        looks only at lane changes onto the goal's lanelet)."""
        from autoware_carla_scenario.odd.route_plan import route_poses

        lanelet_map, graph = nishishinjuku
        checked = 0
        failures = []
        for lanelet in lanelet_map.laneletLayer:
            if lanelet.inverted():
                continue
            length = _length(nishishinjuku, int(lanelet.id))
            for beside in (graph.left(lanelet), graph.right(lanelet)):
                if beside is None:
                    continue
                for after in graph.following(beside):
                    for fraction in (0.8, 0.9, 0.97):
                        start = Lanelet2Pose(int(lanelet.id), fraction * length)
                        for s in (10.0, 20.0):
                            if s >= _length(nishishinjuku, int(after.id)):
                                continue
                            goal = Lanelet2Pose(int(after.id), s)
                            if _forward(nishishinjuku, start, goal) < 1.0:
                                continue
                            route = PlannedRoute(start=start, goal=goal)
                            poses = route_poses(route, lanelet_map, graph, 5.0)
                            checked += 1
                            back = min(
                                _forward(nishishinjuku, a, b)
                                for a, b in zip(poses, poses[1:])
                            )
                            if back < -0.5:
                                failures.append((start, goal, back))
        assert checked > 500
        assert failures == []

    def test_the_lanelets_are_plan_routes(self, nishishinjuku: tuple[Any, Any]) -> None:
        from autoware_carla_scenario.odd.route_plan import route_lanelets

        assert [int(ll.id) for ll in route_lanelets(LEFT_TURN, *nishishinjuku)] == [
            i for i, _ in plan_route(LEFT_TURN, *nishishinjuku)
        ]


def _two_way_lanes() -> tuple[Any, Any]:
    """Two two-way lanes side by side along x, 0..10: 1 below y = 0, 2 above,
    a lane change apart."""
    import lanelet2.routing
    import lanelet2.traffic_rules
    from lanelet2.core import AttributeMap, Lanelet, LaneletMap, LineString3d, Point3d

    ids = iter(range(100, 1000))

    def line(y: float) -> Any:
        return LineString3d(
            next(ids),
            [Point3d(next(ids), x, y, 0.0) for x in (0.0, 10.0)],
            AttributeMap({"type": "line_thin", "subtype": "dashed"}),
        )

    lanelet_map = LaneletMap()
    low, middle, high = line(-2.0), line(0.0), line(2.0)
    for lanelet_id, (left, right) in ((1, (middle, low)), (2, (high, middle))):
        lanelet_map.add(
            Lanelet(
                lanelet_id,
                left,
                right,
                AttributeMap({"type": "lanelet", "subtype": "road", "one_way": "no"}),
            )
        )
    rules = lanelet2.traffic_rules.create(
        lanelet2.traffic_rules.Locations.Germany,
        lanelet2.traffic_rules.Participants.Vehicle,
    )
    return lanelet_map, lanelet2.routing.RoutingGraph(lanelet_map, rules)


def _walkway_pair() -> tuple[Any, Any]:
    """Two walkways in a row along x, 0..10 and 10..20, walkable both ways."""
    import lanelet2.core
    import lanelet2.routing
    import lanelet2.traffic_rules
    from lanelet2.core import AttributeMap, Lanelet, LaneletMap, LineString3d, Point3d

    ids = iter(range(100, 1000))

    def line(y: float, xs: tuple[float, ...]) -> Any:
        return LineString3d(next(ids), [Point3d(next(ids), x, y, 0.0) for x in xs])

    lanelet_map = LaneletMap()
    left = [line(1.0, (0.0, 10.0)), line(1.0, (10.0, 20.0))]
    right = [line(-1.0, (0.0, 10.0)), line(-1.0, (10.0, 20.0))]
    # The second starts where the first ends: the same points.
    left[1] = LineString3d(next(ids), [left[0][1], Point3d(next(ids), 20.0, 1.0, 0.0)])
    right[1] = LineString3d(
        next(ids), [right[0][1], Point3d(next(ids), 20.0, -1.0, 0.0)]
    )
    for lanelet_id, (left_bound, right_bound) in zip((1, 2), zip(left, right)):
        lanelet_map.add(
            Lanelet(
                lanelet_id,
                left_bound,
                right_bound,
                AttributeMap(
                    {"type": "lanelet", "subtype": "walkway", "one_way": "no"}
                ),
            )
        )
    rules = lanelet2.traffic_rules.create(
        lanelet2.traffic_rules.Locations.Germany,
        lanelet2.traffic_rules.Participants.Pedestrian,
    )
    return lanelet_map, lanelet2.routing.RoutingGraph(lanelet_map, rules)


class TestAWalkAgainstTheLanelets:
    def test_s_runs_down_a_lanelet_walked_backwards(self) -> None:
        from autoware_carla_scenario.odd.route_plan import route_poses

        lanelet_map, graph = _walkway_pair()
        route = PlannedRoute(
            start=Lanelet2Pose(lanelet_id=2, s=7.0),
            goal=Lanelet2Pose(lanelet_id=1, s=2.0),
        )
        poses = route_poses(route, lanelet_map, graph, 2.0, bidirectional=True)

        assert poses[0] == Lanelet2Pose(lanelet_id=2, s=7.0)
        assert poses[-1] == Lanelet2Pose(lanelet_id=1, s=2.0)
        assert [p.lanelet_id for p in poses] == [2] * 4 + [1] * 5
        # x along the walk: 17, 15, 13, 11, then 10, 8, 6, 4, 2 -- always down.
        x = [p.s + (10.0 if p.lanelet_id == 2 else 0.0) for p in poses]
        assert all(b < a for a, b in zip(x, x[1:]))


def _three_lanes() -> tuple[Any, Any]:
    """Three straight 30 m lanes side by side along x, 1 to 3 leftwards, with
    dashed lines between them to change lanes across."""
    import lanelet2.routing
    import lanelet2.traffic_rules
    from lanelet2.core import AttributeMap, Lanelet, LaneletMap, LineString3d, Point3d

    ids = iter(range(100, 1000))

    def line(y: float) -> Any:
        return LineString3d(
            next(ids),
            [Point3d(next(ids), 0.0, y, 0.0), Point3d(next(ids), 30.0, y, 0.0)],
            AttributeMap({"type": "line_thin", "subtype": "dashed"}),
        )

    lines = [line(y) for y in (0.0, 3.0, 6.0, 9.0)]
    lanelet_map = LaneletMap()
    for k in range(3):
        lanelet_map.add(
            Lanelet(
                k + 1,
                lines[k + 1],
                lines[k],
                AttributeMap(
                    {"type": "lanelet", "subtype": "road", "location": "urban"}
                ),
            )
        )
    rules = lanelet2.traffic_rules.create(
        lanelet2.traffic_rules.Locations.Germany,
        lanelet2.traffic_rules.Participants.Vehicle,
    )
    return lanelet_map, lanelet2.routing.RoutingGraph(lanelet_map, rules)


class TestSuccessiveLaneChanges:
    """Two lane changes in a row, from lane 1 across 2 to 3 (#958)."""

    @pytest.mark.parametrize(
        ("start", "goal", "metres"),
        [
            # Middle to middle: lane 2 is crossed straight over.
            (2.0, 28.0, [13.0, 0.0, 13.0]),
            # Past the middle: across at the start.
            (20.0, 28.0, [0.0, 0.0, 8.0]),
            # The goal before the middle: across abreast of it.
            (2.0, 5.0, [3.0, 0.0, 0.0]),
        ],
    )
    def test_x_never_runs_back(
        self, start: float, goal: float, metres: list[float]
    ) -> None:
        from autoware_carla_scenario.odd.route_plan import route_poses

        lanelet_map, graph = _three_lanes()
        route = PlannedRoute(start=Lanelet2Pose(1, start), goal=Lanelet2Pose(3, goal))
        poses = route_poses(route, lanelet_map, graph, 2.0)
        assert poses[0] == route.start
        assert poses[-1] == route.goal
        # Straight lanes from x = 0: s is x.
        assert all(b.s >= a.s for a, b in zip(poses, poses[1:]))
        planned = plan_route(route, lanelet_map, graph)
        assert [i for i, _ in planned] == [1, 2, 3]
        assert [m for _, m in planned] == pytest.approx(metres)

    def test_inverted_lanelets_are_measured_the_way_they_are_travelled(
        self,
    ) -> None:
        from autoware_carla_scenario.odd.route_plan import _driven, _lengths, _Leg

        lanelet_map, graph = _three_lanes()
        lanelets = [lanelet_map.laneletLayer[i].invert() for i in (3, 2, 1)]
        # Not one another's followers: each step is a lane change.  From x =
        # 25 down to x = 3, metres counted from x = 30.
        leg = _Leg(Lanelet2Pose(3, 25.0), Lanelet2Pose(1, 3.0), lanelets)
        assert _driven(leg, _lengths(lanelets), graph) == pytest.approx(
            [(5.0, 15.0), (15.0, 15.0), (15.0, 27.0)]
        )


# ---------------------------------------------------------------------------
# The run reads the map-decided probes as the route check does
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def loaded_map_manager() -> Iterator[MapManager]:
    """The nishishinjuku fixture map, loaded into the MapManager as a run loads it."""
    saved = MapManager._instance
    MapManager.reset()
    manager = MapManager.get_instance()
    manager.initialize(XODR_PATH, OSM_PATH)
    yield manager
    manager._lanelet_map = None
    manager._routing_graph = None
    manager._road_network = None
    MapManager._instance = saved


class _Ego:
    """The ego, standing at a CARLA transform."""

    def __init__(self, transform: Any) -> None:
        self.id = 1
        self.is_alive = True
        self.type_id = "vehicle.ego"
        self.attributes = {"role_name": str(EGO_ROLE_NAME)}
        self._transform = transform

    def get_transform(self) -> Any:
        return self._transform

    def get_location(self) -> Any:
        return self._transform.location


class _RunWorld(ActorsById):
    """A world with the ego on a lanelet, and a CARLA waypoint that says
    otherwise: one lane on its OpenDRIVE road, not a junction."""

    def __init__(self, ego: _Ego) -> None:
        self._ego = ego
        self.frame = 1
        self.waypoint = SimpleNamespace(
            road_id=1,
            section_id=0,
            lane_id=-1,
            lane_type=2,
            is_junction=False,
            get_left_lane=lambda: None,
            get_right_lane=lambda: None,
        )

    def get_snapshot(self) -> Any:
        return SimpleNamespace(frame=self.frame)

    def get_actors(self) -> FakeActorList:
        return FakeActorList([self._ego])

    def get_map(self) -> Any:
        return SimpleNamespace(get_waypoint=lambda location: self.waypoint)


class TestTheRunReadsTheLaneletMap:
    """``in_junction`` and ``lane_count`` read at run time what the route
    check reads off the ego's lanelet, not the CARLA waypoint (#1108)."""

    @pytest.fixture(autouse=True)
    def _fresh(self) -> Iterator[None]:
        probes.reset_probes()
        yield
        probes.reset_probes()

    def _world_on(self, manager: MapManager, lanelet_id: int) -> _RunWorld:
        from autoware_carla_scenario.coordinate import to_carla_world
        from autoware_carla_scenario.coordinate.transform import lanelet_length

        pose = Lanelet2Pose(lanelet_id=lanelet_id, s=lanelet_length(lanelet_id) / 2)
        return _RunWorld(_Ego(to_carla_world(pose).to_carla_transform()))

    def _route_check(self, manager: MapManager, probe: Any, lanelet_id: int) -> Any:
        lanelet = manager.lanelet_map.laneletLayer[lanelet_id]
        return probe.on_lanelet(lanelet, manager.lanelet_map, manager.routing_graph)

    @pytest.mark.parametrize("lanelet_id", [37, 38])
    def test_lane_change_neighbours_on_two_opendrive_roads(
        self, loaded_map_manager: MapManager, lanelet_id: int
    ) -> None:
        # 37 and 38 are lane-change neighbours on the Lanelet2 map, but each
        # is the one lane of its own OpenDRIVE road (16 and 17).
        manager = loaded_map_manager
        assert (
            manager.routing_graph.right(manager.lanelet_map.laneletLayer[37]).id == 38
        )
        world = self._world_on(manager, lanelet_id)
        assert self._route_check(manager, probes.lane_count, lanelet_id) == 2
        assert probes.lane_count(world) == 2
        assert probes.in_junction(world) is False

    def test_a_turn_direction_lanelet_is_a_junction_on_any_road(
        self, loaded_map_manager: MapManager
    ) -> None:
        # 3002061 is tagged turn_direction=right, with no untagged lane
        # beside it: a junction lanelet.
        manager = loaded_map_manager
        lanelet = manager.lanelet_map.laneletLayer[3002061]
        assert lanelet.attributes["turn_direction"] == "right"
        world = self._world_on(manager, 3002061)
        assert self._route_check(manager, probes.in_junction, 3002061) is True
        assert probes.in_junction(world) is True
        assert probes.lane_count(world) is None

    def test_a_turn_pocket_is_before_the_junction_at_run_time(
        self, loaded_map_manager: MapManager
    ) -> None:
        # 554 is tagged turn_direction=left, but beside an untagged lane: a
        # turn pocket before the junction, read as the route check reads it
        # (#3083).
        manager = loaded_map_manager
        lanelet = manager.lanelet_map.laneletLayer[554]
        assert lanelet.attributes["turn_direction"] == "left"
        world = self._world_on(manager, 554)
        assert self._route_check(manager, probes.in_junction, 554) is False
        assert probes.in_junction(world) is False
        assert self._route_check(manager, probes.lane_count, 554) == 2
        assert probes.lane_count(world) == 2

    def test_the_lane_count_is_worked_out_once_per_lanelet(
        self, loaded_map_manager: MapManager, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        world = self._world_on(loaded_map_manager, 37)
        counted: list[int] = []
        count_on_lanelet = probes._lane_count_on_lanelet

        def counting(lanelet: Any, lanelet_map: Any, graph: Any) -> Any:
            counted.append(lanelet.id)
            return count_on_lanelet(lanelet, lanelet_map, graph)

        monkeypatch.setattr(probes, "_lane_count_on_lanelet", counting)
        for frame in range(3):
            world.frame = frame
            assert probes.lane_count(world) == 2
        assert counted == [37]

    def test_without_a_lanelet2_map_the_waypoint_decides(self) -> None:
        saved = MapManager._instance
        MapManager.reset()
        try:
            transform = SimpleNamespace(location=SimpleNamespace(x=0.0, y=0.0, z=0.0))
            world = _RunWorld(_Ego(transform))
            assert probes.lane_count(world) == 1
            assert probes.in_junction(world) is False
            world.frame = 2
            world.waypoint.is_junction = True
            assert probes.in_junction(world) is True
            assert probes.lane_count(world) is None
        finally:
            MapManager._instance = saved
