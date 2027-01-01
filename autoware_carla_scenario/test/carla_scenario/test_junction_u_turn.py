"""A junction U-turn for another vehicle: ``turn: u_turn`` and the Turn at
Junction card's ``direction: u_turn`` (#3608).

The map is a synthetic one of four roads along the map's x axis, each a
40 m approach lane into a junction 20 m long (x 40 to 60), in right-hand
traffic:

* road **A** (y = 0): an eastbound lane ``E`` and a westbound one ``W``
  sharing their bound, the junction's two straight lanelets ``JS`` (east)
  and ``JW`` (into ``W``), and no U-turn lanelet: the turn is laid;
* road **B** (y = -100): the two directions parted by a 3 m median, and a
  **U-turn lanelet** ``U`` from the eastbound lane's end round onto the
  westbound one, beside the straight ``JS_B``;
* road **C** (y = -200): **one way**, eastbound only;
* road **D** (y = -300): two-way, but the junction has only the eastbound
  straight lanelet, so a turn round ahead of the westbound lane leaves the
  road.

No CARLA server.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

import pytest

# autoware_lanelet2_extension_python must be imported before lanelet2.
import autoware_lanelet2_extension_python.projection  # noqa: F401
import lanelet2.core
import lanelet2.geometry
import lanelet2.routing
import lanelet2.traffic_rules
import typesafe_carla.carla as carla

from autoware_carla_scenario import JunctionUTurnAction, TurnAction, TurnDirection
from autoware_carla_scenario.action_state import ActionState
from autoware_carla_scenario.actions.junction_u_turn import junction_u_turn_plan
from autoware_carla_scenario.actions.u_turn import OFF_ROAD_TOLERANCE_M
from autoware_carla_scenario.authoring import registry
from autoware_carla_scenario.authoring.builders import instantiate_action
from autoware_carla_scenario.authoring.compiler import BuildContext, compile_document
from autoware_carla_scenario.authoring.models import (
    JunctionPath,
    JunctionSegment,
    ScenarioDocument,
    read_document,
)
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.coordinate.map_manager import MapManager
from autoware_carla_scenario.entity.registry import register_entity, unregister_entity
from autoware_carla_scenario.route.geometry import MapFeatures
from autoware_carla_scenario.route.model import PATH_TURNS, parse_route_search
from autoware_carla_scenario.route.search import find_route_matches
from autoware_carla_scenario.traffic.driven import BackendDriven

from .test_reverse_action import _LitActor, _LitEntity
from .test_routing_trajectory_action import _run

E, W, JS, JW, E2, W2 = 201, 211, 221, 222, 231, 232
E_B, W_B, JS_B, U, E2_B = 301, 311, 321, 325, 331
E_C, JS_C, E2_C = 401, 421, 431
E_D, W_D, JS_D, E2_D = 501, 511, 521, 531

_LANE = {"type": "lanelet", "subtype": "road", "location": "urban", "one_way": "yes"}


def _map() -> Any:
    """The four roads of the module docstring."""
    from lanelet2.core import AttributeMap, Lanelet, LaneletMap, LineString3d, Point3d

    next_id = iter(range(10000, 1000000))
    points: dict[tuple[float, float], Any] = {}

    def point(x: float, y: float) -> Any:
        key = (round(x, 6), round(y, 6))
        if key not in points:
            points[key] = Point3d(next(next_id), x, y, 0.0)
        return points[key]

    def line(xy: list[tuple[float, float]], kind: str = "line_thin") -> Any:
        return LineString3d(
            next(next_id),
            [point(x, y) for x, y in xy],
            AttributeMap({"type": kind, "subtype": "solid"}),
        )

    def straight(y: float, x0: float, x1: float) -> list[tuple[float, float]]:
        return [(x0, y), (x1, y)]

    def lane(lanelet_id: int, left: Any, right: Any, **tags: str) -> Any:
        return Lanelet(lanelet_id, left, right, AttributeMap({**_LANE, **tags}))

    def arc(cx: float, cy: float, r: float) -> list[tuple[float, float]]:
        # Anticlockwise from straight below the centre to straight above it,
        # through its east: a left U-turn heading east, then west.
        return [
            (cx + r * math.sin(a), cy - r * math.cos(a))
            for a in (math.pi * k / 24 for k in range(25))
        ]

    lanelet_map = LaneletMap()

    def road(
        base: float,
        east: tuple[int, int, int],
        west: tuple[int, int, int] | None,
        gap: float = 0.0,
        straight_west: bool = True,
    ) -> None:
        """Eastbound lanes (approach, junction, exit) south of *base* + 1.75,
        westbound ones (exit, junction, approach) north of it + *gap*."""
        south, middle = base - 1.75, base + 1.75
        inner, north = middle + gap, middle + gap + 3.5
        border = "road_border"
        for lanelet_id, (x0, x1), tags in (
            (east[0], (0.0, 40.0), {}),
            (east[1], (40.0, 60.0), {"turn_direction": "straight"}),
            (east[2], (60.0, 100.0), {}),
        ):
            lanelet_map.add(
                lane(
                    lanelet_id,
                    line(straight(middle, x0, x1)),
                    line(straight(south, x0, x1), border),
                    **tags,
                )
            )
        if west is None:
            return
        spans: list[tuple[int, tuple[float, float], dict[str, str]]] = [
            (west[0], (40.0, 0.0), {}),
            (west[2], (100.0, 60.0), {}),
        ]
        if straight_west:
            spans.append((west[1], (60.0, 40.0), {"turn_direction": "straight"}))
        for lanelet_id, (x0, x1), tags in spans:
            lanelet_map.add(
                lane(
                    lanelet_id,
                    line(straight(inner, x0, x1)),
                    line(straight(north, x0, x1), border),
                    **tags,
                )
            )

    road(0.0, (E, JS, E2), (W, JW, W2))
    road(-100.0, (E_B, JS_B, E2_B), (W_B, 312, 313), gap=3.0)
    # The U-turn lanelet round the median's end, about its middle.
    centre = -100.0 + 1.75 + 1.5
    lanelet_map.add(
        lane(
            U,
            line(arc(40.0, centre, 1.5)),
            line(arc(40.0, centre, 5.0)),
            turn_direction="left",
        )
    )
    road(-200.0, (E_C, JS_C, E2_C), None)
    road(-300.0, (E_D, JS_D, E2_D), (W_D, 512, 513), straight_west=False)
    return lanelet_map


@pytest.fixture
def loaded() -> Iterator[MapManager]:
    lanelet_map = _map()
    rules = lanelet2.traffic_rules.create(
        lanelet2.traffic_rules.Locations.Germany,
        lanelet2.traffic_rules.Participants.Vehicle,
    )
    saved = MapManager._instance
    MapManager.reset()
    manager = MapManager.get_instance()
    manager._lanelet_map = lanelet_map
    manager._routing_graph = lanelet2.routing.RoutingGraph(lanelet_map, rules)
    manager._mgrs_offset = (0.0, 0.0)
    manager._z_offset = 0.0
    yield manager
    MapManager._instance = saved


def _features(manager: MapManager) -> MapFeatures:
    return manager.features


def _lanelet(manager: MapManager, lanelet_id: int) -> Any:
    return manager.lanelet_map.laneletLayer[lanelet_id]


def _vehicle(x: float, map_y: float, yaw: float = 0.0) -> Iterator[_LitEntity]:
    """A vehicle at map ``(x, map_y)`` (CARLA y is its negative)."""
    registered = _LitEntity(_LitActor(x=x, y=-map_y, yaw=yaw))
    register_entity("npc1", registered)
    yield registered
    unregister_entity("npc1")


@pytest.fixture
def on_a(loaded: MapManager) -> Iterator[_LitEntity]:
    """A vehicle 30 m along road A's eastbound lane, 10 m before the junction."""
    yield from _vehicle(30.0, 0.0)


@pytest.fixture
def on_b(loaded: MapManager) -> Iterator[_LitEntity]:
    """A vehicle 30 m along road B's eastbound lane."""
    yield from _vehicle(30.0, -100.0)


def _on_road(manager: MapManager, x: float, y: float) -> float:
    """How far (m) ``(x, y)`` lies off every road lanelet of the map."""
    point = lanelet2.core.BasicPoint2d(x, y)
    return min(
        float(lanelet2.geometry.distance(each, point))
        for each in manager.lanelet_map.laneletLayer
    )


# ---------------------------------------------------------------------------
# The map's U-turn lanelets
# ---------------------------------------------------------------------------


class TestMappedUTurn:
    def test_the_u_turn_lanelet_is_found_with_the_lane_it_turns_onto(
        self, loaded: MapManager
    ) -> None:
        features = _features(loaded)
        found = features.u_turn_paths(_lanelet(loaded, E_B))
        assert [
            ([int(ll.id) for ll in path], int(leaving.id)) for path, leaving in found
        ] == [([U], W_B)]

    def test_a_straight_path_is_no_u_turn(self, loaded: MapManager) -> None:
        features = _features(loaded)
        assert features.u_turn_exit([_lanelet(loaded, JS_B)]) is None
        assert features.u_turn_paths(_lanelet(loaded, E)) == []

    def test_a_junction_member_turning_round_is_a_u_turn(
        self, loaded: MapManager
    ) -> None:
        members = _features(loaded).junction_members([_lanelet(loaded, JS_B)])
        turns = {int(m.lanelet.id): (m.approach, m.turn) for m in members}
        # Tagged left, but it turns round: no left turn.
        assert turns[U] == ("same", "u_turn")

    def test_the_route_search_requires_a_mapped_u_turn(
        self, loaded: MapManager
    ) -> None:
        spec = parse_route_search(
            {
                "segments": [
                    {"kind": "lane"},
                    {
                        "kind": "junction",
                        "paths": [{"approach": "same", "turn": "u_turn"}],
                    },
                    {"kind": "lane"},
                ]
            }
        )
        matches = find_route_matches(
            spec, loaded.lanelet_map, loaded.routing_graph, features=loaded.features
        )
        assert matches
        # Only road B's junction has one: road A's turn would be laid.
        assert {m.lanelet_ids[:2] for m in matches} == {(E_B, JS_B)}

    def test_the_ego_never_takes_the_u_turn_lanelet(self, loaded: MapManager) -> None:
        spec = parse_route_search(
            {"segments": [{"kind": "lane"}, {"kind": "junction", "turn": "left"}]}
        )
        matches = find_route_matches(
            spec, loaded.lanelet_map, loaded.routing_graph, features=loaded.features
        )
        assert all(U not in m.lanelet_ids for m in matches)

    def test_the_plan_takes_the_lanelets(self, loaded: MapManager) -> None:
        plan = junction_u_turn_plan(
            _features(loaded), _lanelet(loaded, E_B), 30.0, -100.0, width=1.8
        )
        assert plan.mapped
        assert (plan.approach_id, plan.junction_ids, plan.exit_id) == (
            E_B,
            (U,),
            W_B,
        )
        assert plan.side == "left"
        assert plan.turn is None
        x, y, yaw = plan.points[-1]
        assert (x, y) == (pytest.approx(40.0), pytest.approx(-93.5))
        assert math.cos(yaw) == pytest.approx(-1.0, abs=1e-6)


# ---------------------------------------------------------------------------
# A turn laid where the map has none
# ---------------------------------------------------------------------------


class TestLaidUTurn:
    def test_it_runs_from_the_approach_end_to_the_opposite_lane(
        self, loaded: MapManager
    ) -> None:
        plan = junction_u_turn_plan(
            _features(loaded), _lanelet(loaded, E), 30.0, 0.0, width=1.8
        )
        assert not plan.mapped
        assert (plan.approach_id, plan.exit_id, plan.side) == (E, W, "left")
        assert plan.turn is not None
        assert plan.turn.radius == pytest.approx(1.75, abs=1e-3)
        # Starts at the end of the approach lane (D4), ends on W's
        # centreline abreast of it, facing back.
        assert plan.points[0] == pytest.approx((40.0, 0.0, 0.0))
        x, y, yaw = plan.points[-1]
        assert (x, y) == (pytest.approx(40.0), pytest.approx(3.5))
        assert math.cos(yaw) == pytest.approx(-1.0, abs=1e-6)

    def test_it_stays_on_the_drivable_lanelets(self, loaded: MapManager) -> None:
        plan = junction_u_turn_plan(
            _features(loaded), _lanelet(loaded, E), 30.0, 0.0, width=1.8
        )
        assert max(_on_road(loaded, x, y) for x, y, _yaw in plan.points) <= (
            OFF_ROAD_TOLERANCE_M
        )
        # All of it in the junction, ahead of the approach lane's end.
        assert min(x for x, _y, _yaw in plan.points) >= 40.0 - 1e-6

    @pytest.mark.parametrize(
        "x, y, lanelet_id, kwargs, match",
        [
            (
                30.0,
                -200.0,
                E_C,
                {},
                r"no lane running the other way.*one-way.*no U-turn lanelet",
            ),
            (30.0, -300.0, E_D, {}, r"would leave the road"),
            (30.0, 0.0, E, {"radius": 5.0}, r"radius_m=5\.000 does not fit"),
            (30.0, 0.0, E, {"width": 4.0}, r"no room to turn round.*4\.000 m"),
            (
                10.0,
                0.0,
                E,
                {"search_distance": 20.0},
                r"no junction within search_distance=20 m",
            ),
            (50.0, 0.0, JS, {}, r"is in a junction already"),
        ],
    )
    def test_where_it_cannot_turn_round_it_says_why(
        self,
        loaded: MapManager,
        x: float,
        y: float,
        lanelet_id: int,
        kwargs: dict[str, Any],
        match: str,
    ) -> None:
        arguments: dict[str, Any] = {"width": 1.8, **kwargs}
        with pytest.raises(ValueError, match=match):
            junction_u_turn_plan(
                _features(loaded), _lanelet(loaded, lanelet_id), x, y, **arguments
            )


# ---------------------------------------------------------------------------
# A divided road: a median of any width
# ---------------------------------------------------------------------------

#: The divided road: eastbound 1, junction 2, then 3; westbound 13, 12, then
#: 11; the U-turn lanelet 20 from the end of 1 round the median onto 11.
D_E, D_JE, D_E2, D_W, D_JW, D_W2, D_U = 1, 2, 3, 11, 12, 13, 20


def _divided(gap: float, u_turn: bool = True) -> Any:
    """The divided road, its median *gap* m wide, with (*u_turn*) the U-turn
    lanelet 20, tagged ``left``, or without."""
    from lanelet2.core import AttributeMap, Lanelet, LaneletMap, LineString3d, Point3d

    next_id = iter(range(10000, 1000000))
    points: dict[tuple[float, float], Any] = {}

    def point(x: float, y: float) -> Any:
        key = (round(x, 6), round(y, 6))
        if key not in points:
            points[key] = Point3d(next(next_id), x, y, 0.0)
        return points[key]

    def line(xy: list[tuple[float, float]], kind: str = "line_thin") -> Any:
        return LineString3d(
            next(next_id),
            [point(x, y) for x, y in xy],
            AttributeMap({"type": kind, "subtype": "solid"}),
        )

    def lane(lanelet_id: int, left: Any, right: Any, **tags: str) -> Any:
        return Lanelet(lanelet_id, left, right, AttributeMap({**_LANE, **tags}))

    lanelet_map = LaneletMap()
    south, middle = -1.75, 1.75
    inner, north = middle + gap, middle + gap + 3.5
    for lanelet_id, (x0, x1), tags in (
        (D_E, (0.0, 40.0), {}),
        (D_JE, (40.0, 60.0), {"turn_direction": "straight"}),
        (D_E2, (60.0, 100.0), {}),
    ):
        lanelet_map.add(
            lane(
                lanelet_id,
                line([(x0, middle), (x1, middle)]),
                line([(x0, south), (x1, south)], "road_border"),
                **tags,
            )
        )
    for lanelet_id, (x0, x1), tags in (
        (D_W, (40.0, 0.0), {}),
        (D_JW, (60.0, 40.0), {"turn_direction": "straight"}),
        (D_W2, (100.0, 60.0), {}),
    ):
        lanelet_map.add(
            lane(
                lanelet_id,
                line([(x0, inner), (x1, inner)]),
                line([(x0, north), (x1, north)], "road_border"),
                **tags,
            )
        )
    if u_turn:
        # Round the median's end: centreline from (40, 0) to (40, 3.5 + gap).
        radius = (3.5 + gap) / 2.0
        centre = radius

        def arc(r: float) -> list[tuple[float, float]]:
            return [
                (40.0 + r * math.sin(a), centre - r * math.cos(a))
                for a in (math.pi * k / 24 for k in range(25))
            ]

        lanelet_map.add(
            lane(
                D_U,
                line(arc(radius - 1.75)),
                line(arc(radius + 1.75)),
                turn_direction="left",
            )
        )
    return lanelet_map


@pytest.fixture
def divided() -> Iterator[Any]:
    """A loader of the divided road into the MapManager, undone after."""
    saved = MapManager._instance
    rules = lanelet2.traffic_rules.create(
        lanelet2.traffic_rules.Locations.Germany,
        lanelet2.traffic_rules.Participants.Vehicle,
    )

    def load(gap: float, u_turn: bool = True) -> MapManager:
        lanelet_map = _divided(gap, u_turn)
        MapManager.reset()
        manager = MapManager.get_instance()
        manager._lanelet_map = lanelet_map
        manager._routing_graph = lanelet2.routing.RoutingGraph(lanelet_map, rules)
        manager._mgrs_offset = (0.0, 0.0)
        manager._z_offset = 0.0
        return manager

    yield load
    MapManager._instance = saved


_MEDIANS = [0.5, 3.0, 6.0, 8.0, 12.0, 20.0, 26.0]


class TestDividedRoad:
    """However wide the median, the map's U-turn lanelet is a U-turn: the
    opposite lane search, which reaches a few metres across, is not what
    tells it from a left turn."""

    @pytest.mark.parametrize("gap", _MEDIANS)
    def test_the_u_turn_lanelet_is_found(self, divided: Any, gap: float) -> None:
        manager = divided(gap)
        found = manager.features.u_turn_paths(_lanelet(manager, D_E))
        assert [
            ([int(ll.id) for ll in path], int(leaving.id)) for path, leaving in found
        ] == [([D_U], D_W)]

    @pytest.mark.parametrize("gap", _MEDIANS)
    def test_it_is_classed_u_turn_not_left(self, divided: Any, gap: float) -> None:
        manager = divided(gap)
        members = manager.features.junction_members([_lanelet(manager, D_JE)])
        turns = {int(m.lanelet.id): (m.approach, m.turn) for m in members}
        assert turns[D_U] == ("same", "u_turn")

    @pytest.mark.parametrize("gap", _MEDIANS)
    def test_the_paths_search_matches_it(self, divided: Any, gap: float) -> None:
        manager = divided(gap)
        spec = parse_route_search(
            {
                "segments": [
                    {"kind": "lane"},
                    {
                        "kind": "junction",
                        "paths": [{"approach": "same", "turn": "u_turn"}],
                    },
                    {"kind": "lane"},
                ]
            }
        )
        matches = find_route_matches(
            spec, manager.lanelet_map, manager.routing_graph, features=manager.features
        )
        assert {m.lanelet_ids[:2] for m in matches} == {(D_E, D_JE)}

    @pytest.mark.parametrize("gap", _MEDIANS)
    def test_the_egos_left_turn_never_takes_it(self, divided: Any, gap: float) -> None:
        manager = divided(gap)
        for turn in ("left", "any"):
            spec = parse_route_search(
                {"segments": [{"kind": "lane"}, {"kind": "junction", "turn": turn}]}
            )
            matches = find_route_matches(
                spec,
                manager.lanelet_map,
                manager.routing_graph,
                features=manager.features,
            )
            assert all(D_U not in m.lanelet_ids for m in matches), turn
        left = parse_route_search(
            {"segments": [{"kind": "lane"}, {"kind": "junction", "turn": "left"}]}
        )
        assert not find_route_matches(
            left, manager.lanelet_map, manager.routing_graph, features=manager.features
        )

    @pytest.mark.parametrize("gap", _MEDIANS)
    def test_the_plan_takes_the_lanelet(self, divided: Any, gap: float) -> None:
        manager = divided(gap)
        plan = junction_u_turn_plan(
            manager.features, _lanelet(manager, D_E), 30.0, 0.0, width=1.8
        )
        assert plan.mapped
        assert (plan.junction_ids, plan.exit_id, plan.side) == ((D_U,), D_W, "left")
        x, y, yaw = plan.points[-1]
        assert (x, y) == (pytest.approx(40.0), pytest.approx(3.5 + gap))
        assert math.cos(yaw) == pytest.approx(-1.0, abs=1e-6)

    def test_without_the_lanelet_a_wide_median_is_not_one_way(
        self, divided: Any
    ) -> None:
        manager = divided(12.0, u_turn=False)
        with pytest.raises(ValueError, match=r"beyond a median") as raised:
            junction_u_turn_plan(
                manager.features, _lanelet(manager, D_E), 30.0, 0.0, width=1.8
            )
        assert "one-way" not in str(raised.value)
        assert f"lanelet {D_W}" in str(raised.value)

    def test_a_road_across_the_way_is_no_u_turn_exit(self, divided: Any) -> None:
        # The eastbound exit 3 runs the approach's way: no lane back beside.
        manager = divided(12.0)
        features = manager.features
        entry = _lanelet(manager, D_E)
        assert not features.runs_back_beside(entry, _lanelet(manager, D_E2), "left")
        assert features.runs_back_beside(entry, _lanelet(manager, D_W), "left")
        assert not features.runs_back_beside(entry, _lanelet(manager, D_W), "right")


# ---------------------------------------------------------------------------
# A road forking back, and a hairpin onto a frontage road
# ---------------------------------------------------------------------------

#: Eastbound 1, junction 2, then 3; westbound 13, junction 12, then 11 (or
#: none: one way); junction lanelet 30, tagged left, from the end of 1 to J,
#: and lane 31 on from J.
F_E, F_JE, F_E2, F_W, F_JW, F_W2, F_TURN, F_ON = 1, 2, 3, 11, 12, 13, 30, 31


def _bent(
    start: tuple[float, float, float], end: tuple[float, float, float]
) -> list[tuple[float, float, float]]:
    """``(x, y, heading)`` along a cubic Hermite curve from *start* to *end*
    (each ``(x, y, heading)``), its tangents the chord's length."""
    (x0, y0, h0), (x1, y1, h1) = start, end
    size = math.hypot(x1 - x0, y1 - y0)
    m0 = (size * math.cos(h0), size * math.sin(h0))
    m1 = (size * math.cos(h1), size * math.sin(h1))
    out = []
    for k in range(25):
        t = k / 24
        h00, h10 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t
        h01, h11 = -2 * t**3 + 3 * t**2, t**3 - t**2
        x = h00 * x0 + h10 * m0[0] + h01 * x1 + h11 * m1[0]
        y = h00 * y0 + h10 * m0[1] + h01 * y1 + h11 * m1[1]
        d00, d10 = 6 * t**2 - 6 * t, 3 * t**2 - 4 * t + 1
        d01, d11 = -6 * t**2 + 6 * t, 3 * t**2 - 2 * t
        dx = d00 * x0 + d10 * m0[0] + d01 * x1 + d11 * m1[0]
        dy = d00 * y0 + d10 * m0[1] + d01 * y1 + d11 * m1[1]
        heading = math.atan2(dy, dx)
        if k == 0:
            heading = h0
        elif k == 24:
            heading = h1
        out.append((x, y, heading))
    return out


def _forked(
    end: tuple[float, float, float],
    *,
    two_way: bool = True,
    onward: float = 40.0,
    frontage: bool = False,
) -> Any:
    """The fork map: junction lanelet 30 from (40, 0) heading east to *end*
    (``(x, y, heading)``), lane 31 on from it for *onward* m -- straight on,
    or (*frontage*) west along ``y = end[1]`` to x = 0, a one-way frontage
    road -- and the road's westbound lanes when *two_way*."""
    from lanelet2.core import AttributeMap, Lanelet, LaneletMap, LineString3d, Point3d

    next_id = iter(range(10000, 1000000))
    points: dict[tuple[float, float], Any] = {}

    def point(x: float, y: float) -> Any:
        key = (round(x, 6), round(y, 6))
        if key not in points:
            points[key] = Point3d(next(next_id), x, y, 0.0)
        return points[key]

    def line(xy: list[tuple[float, float]], kind: str = "line_thin") -> Any:
        return LineString3d(
            next(next_id),
            [point(x, y) for x, y in xy],
            AttributeMap({"type": kind, "subtype": "solid"}),
        )

    def lane(
        centre: list[tuple[float, float, float]], lanelet_id: int, **tags: str
    ) -> Any:
        left = [(x - 1.75 * math.sin(h), y + 1.75 * math.cos(h)) for x, y, h in centre]
        right = [(x + 1.75 * math.sin(h), y - 1.75 * math.cos(h)) for x, y, h in centre]
        return Lanelet(
            lanelet_id, line(left), line(right), AttributeMap({**_LANE, **tags})
        )

    def straight(
        x0: float, y0: float, heading: float, length: float
    ) -> list[tuple[float, float, float]]:
        return [
            (
                x0 + length * k / 4 * math.cos(heading),
                y0 + length * k / 4 * math.sin(heading),
                heading,
            )
            for k in range(5)
        ]

    lanelet_map = LaneletMap()
    lanelet_map.add(lane(straight(0.0, 0.0, 0.0, 40.0), F_E))
    lanelet_map.add(
        lane(straight(40.0, 0.0, 0.0, 20.0), F_JE, turn_direction="straight")
    )
    lanelet_map.add(lane(straight(60.0, 0.0, 0.0, 40.0), F_E2))
    if two_way:
        lanelet_map.add(lane(straight(100.0, 3.5, math.pi, 40.0), F_W2))
        lanelet_map.add(
            lane(straight(60.0, 3.5, math.pi, 20.0), F_JW, turn_direction="straight")
        )
        lanelet_map.add(lane(straight(40.0, 3.5, math.pi, 40.0), F_W))
    lanelet_map.add(lane(_bent((40.0, 0.0, 0.0), end), F_TURN, turn_direction="left"))
    x, y, heading = end
    if frontage:
        lanelet_map.add(lane(straight(x, y, math.pi, x), F_ON))
    else:
        lanelet_map.add(lane(straight(x, y, heading, onward), F_ON))
    return lanelet_map


@pytest.fixture
def forked() -> Iterator[Any]:
    """A loader of a fork map (:func:`_forked`) into the MapManager."""
    saved = MapManager._instance
    rules = lanelet2.traffic_rules.create(
        lanelet2.traffic_rules.Locations.Germany,
        lanelet2.traffic_rules.Participants.Vehicle,
    )

    def load(end: tuple[float, float, float], **kwargs: Any) -> MapManager:
        lanelet_map = _forked(end, **kwargs)
        MapManager.reset()
        manager = MapManager.get_instance()
        manager._lanelet_map = lanelet_map
        manager._routing_graph = lanelet2.routing.RoutingGraph(lanelet_map, rules)
        manager._mgrs_offset = (0.0, 0.0)
        manager._z_offset = 0.0
        return manager

    yield load
    MapManager._instance = saved


_FORK_ANGLES = [140.0, 145.0, 150.0, 155.0, 160.0, 170.0]
_FORK_ENDS = [(43.0, 8.0), (42.0, 6.5)]


class TestForkingBack:
    """A side road forking back at an acute angle is a left turn, not a
    U-turn, however sharp: it draws away from the approach road."""

    @pytest.mark.parametrize("two_way", [True, False])
    @pytest.mark.parametrize("end", _FORK_ENDS)
    @pytest.mark.parametrize("angle", _FORK_ANGLES)
    def test_it_is_a_left_turn(
        self, forked: Any, angle: float, end: tuple[float, float], two_way: bool
    ) -> None:
        manager = forked((*end, math.radians(angle)), two_way=two_way)
        features = manager.features
        assert features.u_turn_exit([_lanelet(manager, F_TURN)]) is None
        assert features.u_turn_paths(_lanelet(manager, F_E)) == []
        members = features.junction_members([_lanelet(manager, F_JE)])
        turns = {int(m.lanelet.id): m.turn for m in members}
        assert turns.get(F_TURN, "left") == "left"

    @pytest.mark.parametrize("two_way", [True, False])
    @pytest.mark.parametrize("end", _FORK_ENDS)
    @pytest.mark.parametrize("angle", _FORK_ANGLES)
    def test_the_ego_routes_through_it(
        self, forked: Any, angle: float, end: tuple[float, float], two_way: bool
    ) -> None:
        manager = forked((*end, math.radians(angle)), two_way=two_way)
        for turn in ("left", "any"):
            spec = parse_route_search(
                {"segments": [{"kind": "lane"}, {"kind": "junction", "turn": turn}]}
            )
            matches = find_route_matches(
                spec,
                manager.lanelet_map,
                manager.routing_graph,
                features=manager.features,
            )
            assert any(F_TURN in m.lanelet_ids for m in matches), (turn, matches)

    @pytest.mark.parametrize("two_way", [True, False])
    @pytest.mark.parametrize("end", _FORK_ENDS)
    @pytest.mark.parametrize("angle", _FORK_ANGLES)
    def test_the_plan_does_not_take_the_side_road(
        self, forked: Any, angle: float, end: tuple[float, float], two_way: bool
    ) -> None:
        manager = forked((*end, math.radians(angle)), two_way=two_way)
        features = manager.features
        approach = _lanelet(manager, F_E)
        if two_way:
            plan = junction_u_turn_plan(features, approach, 30.0, 0.0, width=1.8)
            assert not plan.mapped
            assert plan.exit_id == F_W
            return
        # One way: refused, not laid (or taken) onto the side road.
        with pytest.raises(ValueError, match="u_turn") as raised:
            junction_u_turn_plan(features, approach, 30.0, 0.0, width=1.8)
        message = str(raised.value)
        assert "a one-way road" in message or "does not run back beside" in message

    def test_the_refusal_names_the_lanelet_that_turns_back(self, forked: Any) -> None:
        manager = forked((43.0, 8.0, math.radians(170.0)), two_way=False)
        with pytest.raises(ValueError) as raised:
            junction_u_turn_plan(
                manager.features, _lanelet(manager, F_E), 30.0, 0.0, width=1.8
            )
        message = str(raised.value)
        assert f"lanelet {F_TURN} turns back, but onto no lane running back" in message
        assert "a one-way road" in message

    @pytest.mark.parametrize("y", [10.0, 20.0, 29.0])
    def test_a_hairpin_onto_a_frontage_road_turns_round(
        self, forked: Any, y: float
    ) -> None:
        # Geometrically the far side of a median: the vehicle turns round.
        manager = forked((45.0, y, math.pi), two_way=False, frontage=True)
        features = manager.features
        found = features.u_turn_paths(_lanelet(manager, F_E))
        assert [
            ([int(ll.id) for ll in path], int(leaving.id)) for path, leaving in found
        ] == [([F_TURN], F_ON)]

    def test_a_lane_further_across_is_not_recognised(self, forked: Any) -> None:
        manager = forked((45.0, 40.0, math.pi), two_way=False, frontage=True)
        features = manager.features
        assert features.u_turn_paths(_lanelet(manager, F_E)) == []
        with pytest.raises(ValueError) as raised:
            junction_u_turn_plan(features, _lanelet(manager, F_E), 30.0, 0.0, width=1.8)
        message = str(raised.value)
        assert "no lane running back beside it within 30 m" in message
        assert f"lanelet {F_ON}, is 40.0 m across" in message
        assert "one-way" not in message


# ---------------------------------------------------------------------------
# The action
# ---------------------------------------------------------------------------


class TestAction:
    def test_a_u_turn_direction_makes_the_junction_u_turn(self) -> None:
        action = TurnAction("npc1", TurnDirection.U_TURN, speed=2.0)
        assert isinstance(action, JunctionUTurnAction)
        assert isinstance(action, TurnAction)
        assert action.speed == 2.0
        # Its name, as a document gives it, too.
        by_name = TurnAction("npc1", "u_turn")  # type: ignore[arg-type]
        assert type(by_name) is JunctionUTurnAction
        assert type(TurnAction("npc1", TurnDirection.LEFT)) is TurnAction

    @pytest.mark.parametrize("name", ["Ego", "ego", "hero"])
    def test_the_ego_is_refused(self, name: str) -> None:
        with pytest.raises(ValueError, match="is the ego; a U-turn at a junction"):
            TurnAction(name, TurnDirection.U_TURN)

    def test_no_backend_is_asked_to_turn_round(self) -> None:
        class _Driven(BackendDriven):
            def __init__(self) -> None:
                pass

        with pytest.raises(ValueError, match="not a traffic backend's"):
            _Driven().turn_at_junction(None, TurnDirection.U_TURN)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "module, name",
        [
            (
                "autoware_carla_scenario.traffic.traffic_manager",
                "TrafficManagerBackend",
            ),
            ("autoware_carla_scenario.traffic.sumo.backend", "SumoTrafficBackend"),
            ("autoware_carla_scenario.traffic.base", "NullTrafficBackend"),
        ],
    )
    def test_each_backend_refuses_a_u_turn_clearly(
        self, module: str, name: str
    ) -> None:
        import importlib

        backend_class = getattr(importlib.import_module(module), name)
        backend = object.__new__(backend_class)
        with pytest.raises(
            ValueError, match=rf"{name}: turn_at_junction cannot make a U-turn"
        ):
            backend.turn_at_junction(None, None, TurnDirection.U_TURN)

    def test_the_branch_picker_refuses_a_u_turn(self) -> None:
        from types import SimpleNamespace

        from autoware_carla_scenario.traffic.traffic_manager import _pick_branch

        waypoint = SimpleNamespace(
            transform=SimpleNamespace(rotation=SimpleNamespace(yaw=0.0))
        )
        with pytest.raises(ValueError, match="cannot make a U-turn"):
            _pick_branch(waypoint, [], TurnDirection.U_TURN)  # type: ignore[arg-type]

    def test_it_turns_round_through_the_laid_turn(self, on_a: _LitEntity) -> None:
        actor = on_a.actor
        action = TurnAction("npc1", TurnDirection.U_TURN, speed=2.0, distance_after=5.0)
        assert isinstance(action, JunctionUTurnAction)
        _run(action, actor, 0.1)
        assert action.state is ActionState.RUNNING
        assert actor.lights & int(carla.VehicleLightState.LeftBlinker)
        _run(action, actor, 20.0)
        assert action.state is ActionState.COMPLETE
        # 5 m on along W from abreast of the approach end: map (35, 3.5),
        # facing west.
        assert (actor.x, actor.y) == (
            pytest.approx(35.0, abs=1e-3),
            pytest.approx(-3.5, abs=1e-3),
        )
        assert abs(actor.yaw) == pytest.approx(180.0, abs=1e-3)
        plan = action.junction_plan
        assert plan is not None and not plan.mapped

    def test_it_turns_round_through_the_mapped_lanelet(self, on_b: _LitEntity) -> None:
        actor = on_b.actor
        action = TurnAction("npc1", TurnDirection.U_TURN, speed=3.0, distance_after=0.0)
        assert isinstance(action, JunctionUTurnAction)
        _run(action, actor, 30.0)
        assert action.state is ActionState.COMPLETE
        assert (actor.x, actor.y) == (
            pytest.approx(40.0, abs=1e-3),
            pytest.approx(93.5, abs=1e-3),
        )
        assert abs(actor.yaw) == pytest.approx(180.0, abs=1e-3)
        assert action.junction_plan is not None and action.junction_plan.mapped


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------


def _document(params: dict[str, Any], actor: str = "car") -> ScenarioDocument:
    return read_document(
        {
            "entities": [
                {"id": "ego", "kind": "ego", "spawn": {"lanelet_id": 242}},
                {"id": "car", "kind": "vehicle", "spawn": {"lanelet_id": 243}},
            ],
            "actions": [
                {
                    "id": "car_turns_round",
                    "type": "turn",
                    "actor": actor,
                    "params": params,
                    "trigger": {
                        "type": "entity_distance",
                        "params": {"source": "car", "target": "ego", "distance": 30.0},
                    },
                }
            ],
            "assertions": {
                "pass": [{"type": "elapsed_time", "params": {"duration_seconds": 5}}],
                "fail": [{"type": "timeout", "params": {"timeout_seconds": 30}}],
            },
        }
    )


def _errors(document: ScenarioDocument) -> list[str]:
    return [f"{i.path}: {i.message}" for i in validate_document(document).errors]


class TestDocument:
    def test_the_card_builds_the_junction_u_turn(self) -> None:
        document = _document(
            {
                "direction": "u_turn",
                "speed_ms": 2.5,
                "radius_m": 2.0,
                "distance_after_m": 4.0,
                "search_distance": 80.0,
            }
        )
        assert _errors(document) == []
        action = instantiate_action(
            compile_document(document).actions[0], BuildContext(scenario=None)
        )
        assert isinstance(action, JunctionUTurnAction)
        assert (action.speed, action.radius, action.distance_after) == (2.5, 2.0, 4.0)
        assert action._search_distance == 80.0

    def test_a_left_turn_is_still_the_backends(self) -> None:
        action = instantiate_action(
            compile_document(_document({"direction": "left"})).actions[0],
            BuildContext(scenario=None),
        )
        assert type(action) is TurnAction

    def test_the_ego_may_not_make_a_u_turn(self) -> None:
        errors = _errors(_document({"direction": "u_turn"}, actor="ego"))
        assert any(
            "direction" in error and "the ego does not make a U-turn" in error
            for error in errors
        ), errors
        assert _errors(_document({"direction": "left"}, actor="ego")) == []

    @pytest.mark.parametrize("direction", ["left", "right", "straight"])
    def test_another_turn_ignores_the_u_turn_fields(self, direction: str) -> None:
        params = {
            "direction": direction,
            "speed_ms": 0.0,
            "radius_m": 0.2,
            "distance_after_m": -1.0,
        }
        assert _errors(_document(params)) == []
        action = instantiate_action(
            compile_document(_document(params)).actions[0],
            BuildContext(scenario=None),
        )
        assert type(action) is TurnAction

    @pytest.mark.parametrize(
        "field, value, match",
        [
            ("speed_ms", 0.0, "U-turn speed"),
            ("radius_m", 0.2, "U-turn radius"),
            ("distance_after_m", -1.0, "Distance after U-turn"),
        ],
    )
    def test_a_u_turn_holds_its_fields_to_their_bounds(
        self, field: str, value: float, match: str
    ) -> None:
        errors = _errors(_document({"direction": "u_turn", field: value}))
        assert any(match in error for error in errors), errors

    def test_a_u_turn_field_must_still_be_a_number(self) -> None:
        errors = _errors(_document({"direction": "left", "radius_m": "wide"}))
        assert any("U-turn radius" in error for error in errors), errors

    def test_a_junction_path_takes_u_turn(self) -> None:
        assert "u_turn" in PATH_TURNS
        assert JunctionPath(approach="opposite", turn="u_turn").turn == "u_turn"

    def test_the_egos_own_junction_refuses_u_turn(self) -> None:
        with pytest.raises(ValueError, match="the ego does not make a U-turn"):
            JunctionSegment.model_validate({"turn": "u_turn"})
        with pytest.raises(ValueError, match="the ego does not make a U-turn"):
            parse_route_search(
                {"segments": [{"kind": "lane"}, {"kind": "junction", "turn": "u_turn"}]}
            )

    def test_the_editor_schema_offers_it(self) -> None:
        from autoware_carla_scenario.authoring.editor_schema import (  # noqa: PLC0415
            editor_schema,
        )

        spec = registry.get_action_spec("turn")
        assert spec is not None
        schema = editor_schema()
        cards = {card["type_id"]: card for card in schema["actions"]}
        fields = {field["name"]: field for field in cards["turn"]["fields"]}
        assert "u_turn" in [
            option["value"] for option in fields["direction"]["options"]
        ]
        assert fields["speed_ms"]["exclusive_minimum"] == 0.0
        assert fields["radius_m"]["minimum"] == 1.0
        assert fields["distance_after_m"]["minimum"] == 0.0
        assert "u_turn" in str(schema)
