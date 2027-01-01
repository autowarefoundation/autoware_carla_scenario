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
from types import SimpleNamespace
from typing import Any, Optional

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
from autoware_carla_scenario.route.geometry import (
    U_TURN_MIN_DEG,
    U_TURN_NET_TOLERANCE_DEG,
    MapFeatures,
    path_heading_change,
    path_net_heading_change,
    turns_round,
)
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
# Synthetic roads for the U-turn rule
# ---------------------------------------------------------------------------

#: Lanelets of the synthetic roads below: eastbound 5 (before 1, when the
#: approach is split), 1 (the approach), junction 2, then 3; westbound 13,
#: junction 12, then 11; the U-turn lanelet 20 (a divided road) or the
#: junction lanelet 30 and lane 31 on from it (a fork).
D_E0, D_E, D_JE, D_E2, D_W, D_JW, D_W2, D_U = 5, 1, 2, 3, 11, 12, 13, 20
F_E0, F_E, F_JE, F_E2, F_W, F_JW, F_W2, F_TURN, F_ON = 5, 1, 2, 3, 11, 12, 13, 30, 31

Pose = tuple[float, float, float]


def _straight(x: float, y: float, heading: float, length: float) -> list[Pose]:
    """``(x, y, heading)`` along a straight of *length* m."""
    return [
        (
            x + length * k / 4 * math.cos(heading),
            y + length * k / 4 * math.sin(heading),
            heading,
        )
        for k in range(5)
    ]


def _bent(start: Pose, end: Pose) -> list[Pose]:
    """``(x, y, heading)`` along a cubic Hermite curve from *start* to *end*,
    its tangents the chord's length, the headings at its ends theirs."""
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
        heading = h0 if k == 0 else h1 if k == 24 else math.atan2(dy, dx)
        out.append((x, y, heading))
    return out


def _round_left(x: float, y: float, radius: float) -> list[Pose]:
    """A half circle to the left from ``(x, y)`` heading east, to
    ``(x, y + 2 radius)`` heading west."""
    return [
        (x + radius * math.sin(a), y + radius - radius * math.cos(a), a)
        for a in (math.pi * k / 24 for k in range(25))
    ]


def _joined(*parts: list[Pose]) -> list[Pose]:
    out = list(parts[0])
    for part in parts[1:]:
        out.extend(part[1:])
    return out


def _road_map(lanes: list[tuple[int, list[Pose], dict[str, str]]]) -> Any:
    """Lanelets 3.5 m wide along the centrelines of *lanes*; where two meet
    with the same pose they share their bounds' end points (and connect)."""
    from lanelet2.core import AttributeMap, Lanelet, LaneletMap, LineString3d, Point3d

    next_id = iter(range(10000, 1000000))
    points: dict[tuple[float, float], Any] = {}

    def point(x: float, y: float) -> Any:
        key = (round(x, 6), round(y, 6))
        if key not in points:
            points[key] = Point3d(next(next_id), x, y, 0.0)
        return points[key]

    def line(xy: list[tuple[float, float]]) -> Any:
        return LineString3d(
            next(next_id),
            [point(x, y) for x, y in xy],
            AttributeMap({"type": "line_thin", "subtype": "solid"}),
        )

    lanelet_map = LaneletMap()
    for lanelet_id, centre, tags in lanes:
        left = [(x - 1.75 * math.sin(h), y + 1.75 * math.cos(h)) for x, y, h in centre]
        right = [(x + 1.75 * math.sin(h), y - 1.75 * math.cos(h)) for x, y, h in centre]
        lanelet_map.add(
            Lanelet(
                lanelet_id, line(left), line(right), AttributeMap({**_LANE, **tags})
            )
        )
    return lanelet_map


def _approach(
    y_end: float, length: float = 40.0, pocket: float = 0.0
) -> list[tuple[int, list[Pose], dict[str, str]]]:
    """The eastbound approach from x = 0 to (40, *y_end*): lanelet 1 its last
    *length* m (5 before it when shorter than 40), its first part bending
    across *pocket* m (from y = *y_end* - *pocket*) before x = 35."""
    y0 = y_end - pocket
    centre = _joined(
        _straight(0.0, y0, 0.0, 20.0),
        _bent((20.0, y0, 0.0), (35.0, y_end, 0.0)),
        _straight(35.0, y_end, 0.0, 5.0),
    )
    if length >= 40.0:
        return [(D_E, centre, {})]
    split = 40.0 - length
    before = [p for p in centre if p[0] < split - 1e-9]
    after = [p for p in centre if p[0] > split + 1e-9]
    cut: Pose = (split, _y_at(centre, split), _h_at(centre, split))
    return [(D_E0, [*before, cut], {}), (D_E, [cut, *after], {})]


def _y_at(centre: list[Pose], x: float) -> float:
    for (x0, y0, _h0), (x1, y1, _h1) in zip(centre, centre[1:]):
        if x0 <= x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    raise AssertionError(x)


def _h_at(centre: list[Pose], x: float) -> float:
    for (x0, y0, _h0), (x1, y1, _h1) in zip(centre, centre[1:]):
        if x0 <= x <= x1:
            return math.atan2(y1 - y0, x1 - x0)
    raise AssertionError(x)


def _divided(
    gap: float,
    *,
    u_turn: bool = True,
    stagger: float = 40.0,
    pocket: float = 0.0,
    narrowing: float = 0.0,
    fork_back: Optional[Pose] = None,
) -> Any:
    """A divided road, its median *gap* m wide at the junction: the U-turn
    lanelet 20 (tagged ``left``) round its end onto the westbound 11, which
    starts at x = *stagger* (the U-turn running straight on to it), and
    whose median widens by *narrowing* m over the 30 m behind the junction;
    the approach's last part shifts across by *pocket* m.  With *fork_back*,
    a side road forks back to the right too: junction lanelet 30 (tagged
    ``right``) from (40, 0) heading east to *fork_back*, and lane 31 on from
    it for 40 m."""
    radius = (3.5 + gap) / 2.0
    y_west = 2.0 * radius
    lanes = _approach(0.0, pocket=pocket)
    lanes += [
        (D_JE, _straight(40.0, 0.0, 0.0, 20.0), {"turn_direction": "straight"}),
        (D_E2, _straight(60.0, 0.0, 0.0, 40.0), {}),
        (D_W2, _straight(100.0, y_west, math.pi, 40.0), {}),
        (
            D_JW,
            _straight(60.0, y_west, math.pi, 60.0 - stagger),
            {"turn_direction": "straight"},
        ),
    ]
    west = _joined(
        _straight(stagger, y_west, math.pi, 5.0),
        _bent(
            (stagger - 5.0, y_west, math.pi),
            (stagger - 30.0, y_west + narrowing, math.pi),
        ),
        _straight(stagger - 30.0, y_west + narrowing, math.pi, stagger - 30.0),
    )
    lanes.append((D_W, west, {}))
    if u_turn:
        turn = _round_left(40.0, 0.0, radius)
        if stagger < 40.0:
            turn = _joined(turn, _straight(40.0, y_west, math.pi, 40.0 - stagger))
        lanes.append((D_U, turn, {"turn_direction": "left"}))
    if fork_back is not None:
        x, y, heading = fork_back
        lanes += [
            (F_TURN, _bent((40.0, 0.0, 0.0), fork_back), {"turn_direction": "right"}),
            (F_ON, _straight(x, y, heading, 40.0), {}),
        ]
    return _road_map(lanes)


def _forked(
    end: Pose,
    *,
    two_way: bool = True,
    approach: float = 40.0,
    frontage: bool = False,
) -> Any:
    """The fork: junction lanelet 30 (tagged ``left``) from (40, 0) heading
    east to *end*, lane 31 on from it for 40 m -- straight on, or
    (*frontage*) west along ``y = end[1]`` to x = 0, a one-way frontage
    road -- the approach's last lanelet *approach* m long, and the road's
    westbound lanes at y = 3.5 when *two_way*."""
    lanes = _approach(0.0, length=approach)
    lanes += [
        (F_JE, _straight(40.0, 0.0, 0.0, 20.0), {"turn_direction": "straight"}),
        (F_E2, _straight(60.0, 0.0, 0.0, 40.0), {}),
        (F_TURN, _bent((40.0, 0.0, 0.0), end), {"turn_direction": "left"}),
    ]
    if two_way:
        lanes += [
            (F_W2, _straight(100.0, 3.5, math.pi, 40.0), {}),
            (F_JW, _straight(60.0, 3.5, math.pi, 20.0), {"turn_direction": "straight"}),
            (F_W, _straight(40.0, 3.5, math.pi, 40.0), {}),
        ]
    x, y, heading = end
    if frontage:
        lanes.append((F_ON, _straight(x, y, math.pi, x), {}))
    else:
        lanes.append((F_ON, _straight(x, y, heading, 40.0), {}))
    return _road_map(lanes)


@pytest.fixture
def load_map() -> Iterator[Any]:
    """A loader of a lanelet map into the MapManager, undone after."""
    saved = MapManager._instance
    rules = lanelet2.traffic_rules.create(
        lanelet2.traffic_rules.Locations.Germany,
        lanelet2.traffic_rules.Participants.Vehicle,
    )

    def load(lanelet_map: Any) -> MapManager:
        MapManager.reset()
        manager = MapManager.get_instance()
        manager._lanelet_map = lanelet_map
        manager._routing_graph = lanelet2.routing.RoutingGraph(lanelet_map, rules)
        manager._mgrs_offset = (0.0, 0.0)
        manager._z_offset = 0.0
        return manager

    yield load
    MapManager._instance = saved


def _turn_of(manager: MapManager, lanelet_id: int) -> str:
    """How the junction members of the eastbound way class *lanelet_id*."""
    members = manager.features.junction_members([_lanelet(manager, D_JE)])
    turns = {int(m.lanelet.id): m.turn for m in members}
    return turns[lanelet_id]


def _ego_ways(manager: MapManager, turn: str) -> list[tuple[int, ...]]:
    spec = parse_route_search(
        {"segments": [{"kind": "lane"}, {"kind": "junction", "turn": turn}]}
    )
    return [
        tuple(m.lanelet_ids)
        for m in find_route_matches(
            spec, manager.lanelet_map, manager.routing_graph, features=manager.features
        )
    ]


def _plan_from(manager: MapManager) -> Any:
    """The junction U-turn plan of a vehicle 10 m before the approach's end."""
    lanelet_id = D_E if manager.features.length(_lanelet(manager, D_E)) > 10.0 else D_E0
    return junction_u_turn_plan(
        manager.features, _lanelet(manager, lanelet_id), 30.0, 0.0, width=1.8
    )


def _assert_mapped_u_turn(manager: MapManager, turn_id: int, exit_id: int) -> None:
    features = manager.features
    assert _turn_of(manager, turn_id) == "u_turn"
    found = features.u_turn_paths(_lanelet(manager, D_E))
    assert [
        ([int(ll.id) for ll in path], int(leaving.id)) for path, leaving in found
    ] == [([turn_id], exit_id)]
    for turn in ("left", "any"):
        assert all(turn_id not in way for way in _ego_ways(manager, turn)), turn
    plan = _plan_from(manager)
    assert plan.mapped
    assert (plan.junction_ids, plan.exit_id) == ((turn_id,), exit_id)


_MEDIANS = [0.5, 3.0, 6.0, 8.0, 12.0, 20.0, 26.0, 35.0, 50.0]


class TestTurningRound:
    """A path through a junction whose heading turns round (at least
    ``U_TURN_MIN_DEG``) is a U-turn, whatever is beside it: however wide the
    median, however staggered the lane it turns onto, however the approach
    shifts or the median narrows."""

    def test_the_threshold(self) -> None:
        assert U_TURN_MIN_DEG == 165.0

    @pytest.mark.parametrize("gap", _MEDIANS)
    def test_across_a_median(self, load_map: Any, gap: float) -> None:
        manager = load_map(_divided(gap))
        _assert_mapped_u_turn(manager, D_U, D_W)
        x, y, yaw = _plan_from(manager).points[-1]
        assert (x, y) == (pytest.approx(40.0), pytest.approx(3.5 + gap))
        assert math.cos(yaw) == pytest.approx(-1.0, abs=1e-6)

    @pytest.mark.parametrize("stagger", [39.0, 38.5, 38.0, 37.0, 35.0])
    def test_onto_a_staggered_lane(self, load_map: Any, stagger: float) -> None:
        _assert_mapped_u_turn(load_map(_divided(3.0, stagger=stagger)), D_U, D_W)

    @pytest.mark.parametrize("pocket", [0.5, 1.0, 1.5, 2.0])
    def test_from_a_shifted_approach(self, load_map: Any, pocket: float) -> None:
        _assert_mapped_u_turn(load_map(_divided(3.0, pocket=pocket)), D_U, D_W)

    @pytest.mark.parametrize("narrowing", [1.0, 2.0, 3.0])
    def test_at_a_narrowing_median(self, load_map: Any, narrowing: float) -> None:
        _assert_mapped_u_turn(load_map(_divided(3.0, narrowing=narrowing)), D_U, D_W)

    @pytest.mark.parametrize("y", [10.0, 20.0, 29.0, 40.0])
    def test_a_hairpin_onto_a_frontage_road(self, load_map: Any, y: float) -> None:
        # Whichever road it leads onto: the vehicle turns round.
        manager = load_map(_forked((45.0, y, math.pi), two_way=False, frontage=True))
        _assert_mapped_u_turn(manager, F_TURN, F_ON)

    def test_the_heading_change_is_the_paths_own(self, load_map: Any) -> None:
        manager = load_map(_divided(3.0))
        features = manager.features
        turn = [_lanelet(manager, D_U)]
        entry, leaving = _lanelet(manager, D_E), _lanelet(manager, D_W)
        assert path_heading_change(turn, entry, leaving) == pytest.approx(180.0)
        # The chords alone miss half of the first and the last one's turn.
        assert path_heading_change(turn) == pytest.approx(172.5)
        assert features.u_turn_exit(turn) is not None


#: The loop lanelet of :func:`_looped` and the lane on from it.
L_TURN, L_ON = 40, 41


def _arc_left(start: Pose, radius: float, degrees: float) -> list[Pose]:
    """``(x, y, heading)`` along an arc turning left by *degrees* from
    *start*, of *radius*."""
    x, y, heading = start
    cx, cy = x - radius * math.sin(heading), y + radius * math.cos(heading)
    count = max(2, int(abs(degrees) / 7.5) + 1)
    out = []
    for k in range(count):
        h = heading + math.radians(degrees) * k / (count - 1)
        out.append((cx + radius * math.sin(h), cy - radius * math.cos(h), h))
    return out


def _looped(centre: list[Pose], tag: str, onward: float, *, two_way: bool) -> Any:
    """The approach, the straight junction lanelet 2 and lane 3 on from it,
    junction lanelet 40 (tagged *tag*) along *centre* from the approach's
    end, lane 41 on from it for *onward* m, and the road's westbound lanes
    at y = 3.5 when *two_way*."""
    lanes = _approach(0.0)
    lanes += [
        (D_JE, _straight(40.0, 0.0, 0.0, 20.0), {"turn_direction": "straight"}),
        (D_E2, _straight(60.0, 0.0, 0.0, 40.0), {}),
        (L_TURN, centre, {"turn_direction": tag}),
    ]
    if two_way:
        lanes += [
            (F_W2, _straight(100.0, 3.5, math.pi, 40.0), {}),
            (F_JW, _straight(60.0, 3.5, math.pi, 20.0), {"turn_direction": "straight"}),
            (F_W, _straight(40.0, 3.5, math.pi, 40.0), {}),
        ]
    x, y, heading = centre[-1]
    lanes.append((L_ON, _straight(x, y, heading, onward), {}))
    return _road_map(lanes)


#: A loop's centreline from the approach's end, its tag and how far the
#: lane on from it runs: a cloverleaf ramp looping 270 degrees left to turn
#: right, and a whole turn (two half circles, onto a lane parallel to the
#: approach).
_LOOPS = {
    "270": (_arc_left((40.0, 0.0, 0.0), 8.0, 270.0), "right", 5.0),
    "360": (
        _joined(
            _arc_left((40.0, 0.0, 0.0), 8.0, 180.0),
            _arc_left((40.0, 16.0, math.pi), 4.0, 180.0),
        ),
        "left",
        20.0,
    ),
}


class TestLoops:
    """A path turns round only when its heading changes by at least
    ``U_TURN_MIN_DEG`` both summed along it and net (within
    ``U_TURN_NET_TOLERANCE_DEG``): a loop of 270 degrees or more, or a
    centreline backtracking along itself, is no U-turn, whatever its sum.
    It is classed by its tags, as any path that does not turn round."""

    def test_the_tolerance(self) -> None:
        assert U_TURN_NET_TOLERANCE_DEG == 15.0

    @pytest.mark.parametrize("loop", sorted(_LOOPS))
    def test_a_loop_is_no_u_turn(self, load_map: Any, loop: str) -> None:
        centre, tag, onward = _LOOPS[loop]
        manager = load_map(_looped(centre, tag, onward, two_way=False))
        features = manager.features
        turn = [_lanelet(manager, L_TURN)]
        entry, leaving = _lanelet(manager, D_E), _lanelet(manager, L_ON)
        summed = path_heading_change(turn, entry, leaving)
        assert summed == pytest.approx(float(loop), abs=1.0)
        assert path_net_heading_change(turn, entry, leaving) == pytest.approx(
            float(loop) - 360.0, abs=1.0
        )
        assert not turns_round(turn, entry, leaving)
        assert features.u_turn_exit(turn) is None
        assert features.u_turn_paths(entry) == []
        # Classed by its tags, as before U-turns were told apart (#4692).
        assert _turn_of(manager, L_TURN) == tag
        assert any(L_TURN in way for way in _ego_ways(manager, tag))
        assert any(L_TURN in way for way in _ego_ways(manager, "any"))
        # With no lane the other way either, the refusal names the loop.
        with pytest.raises(ValueError) as raised:
            _plan_from(manager)
        assert (
            f"its lanelet {L_TURN} turns by {abs(summed):.0f} degrees, a loop"
            in str(raised.value)
        )

    def test_the_plan_lays_a_turn_rather_than_take_a_loop(self, load_map: Any) -> None:
        centre, tag, onward = _LOOPS["270"]
        manager = load_map(_looped(centre, tag, onward, two_way=True))
        plan = _plan_from(manager)
        assert not plan.mapped
        assert plan.exit_id == F_W

    @pytest.mark.parametrize(
        "degrees, onward, u_turn",
        [(180.0, 10.0, True), (200.0, 10.0, True), (215.0, 5.0, False)],
    )
    def test_how_far_past_antiparallel(
        self, load_map: Any, degrees: float, onward: float, u_turn: bool
    ) -> None:
        # A turn curling back in ends within 30 degrees of antiparallel
        # (net at least U_TURN_MIN_DEG - U_TURN_NET_TOLERANCE_DEG) to turn
        # round: up to a summed 210 degrees.
        centre = _arc_left((40.0, 0.0, 0.0), 4.0, degrees)
        manager = load_map(_looped(centre, "left", onward, two_way=False))
        assert _turn_of(manager, L_TURN) == ("u_turn" if u_turn else "left")
        turn = [_lanelet(manager, L_TURN)]
        entry, leaving = _lanelet(manager, D_E), _lanelet(manager, L_ON)
        assert path_heading_change(turn, entry, leaving) == pytest.approx(degrees)
        assert turns_round(turn, entry, leaving) is u_turn

    def test_a_centreline_backtracking_along_itself(self) -> None:
        # Out, back and out again along one line, each reversal to the left:
        # it reads a whole turn summed, none net.
        def lane(*points: tuple[float, float]) -> Any:
            return SimpleNamespace(
                centerline=[SimpleNamespace(x=x, y=y) for x, y in points]
            )

        entry = lane((-10.0, 0.0), (0.0, 0.0))
        path = [lane((0.0, 0.0), (10.0, 0.0), (0.0, 0.01), (10.0, -0.01))]
        leaving = lane((10.0, -0.01), (20.0, -0.01))
        assert path_heading_change(path, entry, leaving) == pytest.approx(360.0)
        assert path_net_heading_change(path, entry, leaving) == pytest.approx(0.0)
        assert not turns_round(path, entry, leaving)


class TestTheExitTaken:
    """The ego's way through a junction is refused as a U-turn only when it
    turns round onto the exit the route takes, not onto another successor."""

    def test_a_way_turning_round_onto_another_lane_is_still_routed(
        self, load_map: Any
    ) -> None:
        # Junction lanelet 40 bends back by 170 degrees; lane 41 carries on
        # that way (a U-turn), lane 42 bends away to 120 (none).
        end: Pose = (43.0, 8.0, math.radians(170.0))
        away = math.radians(120.0)
        lanes = _approach(0.0)
        lanes += [
            (D_JE, _straight(40.0, 0.0, 0.0, 20.0), {"turn_direction": "straight"}),
            (D_E2, _straight(60.0, 0.0, 0.0, 40.0), {}),
            (L_TURN, _bent((40.0, 0.0, 0.0), end), {"turn_direction": "left"}),
            (L_ON, _straight(*end, 40.0), {}),
            (
                42,
                [end]
                + [
                    (43.0 + d * math.cos(away), 8.0 + d * math.sin(away), away)
                    for d in (2.0, 12.0, 22.0, 32.0)
                ],
                {},
            ),
        ]
        manager = load_map(_road_map(lanes))
        features = manager.features
        turn = [_lanelet(manager, L_TURN)]
        entry = _lanelet(manager, D_E)
        assert {int(ll.id) for ll in features.following(turn[0])} == {L_ON, 42}
        assert features.turns_round_onto(turn, entry, _lanelet(manager, L_ON))
        assert not features.turns_round_onto(turn, entry, _lanelet(manager, 42))
        # As another vehicle's path it turns round (onto 41).
        assert _turn_of(manager, L_TURN) == "u_turn"
        spec = parse_route_search(
            {
                "segments": [
                    {"kind": "lane"},
                    {"kind": "junction", "turn": "left"},
                    {"kind": "lane", "length": {"max": 10.0}},
                ]
            }
        )
        ways = [
            tuple(m.lanelet_ids)
            for m in find_route_matches(
                spec, manager.lanelet_map, manager.routing_graph, features=features
            )
        ]
        assert (D_E, L_TURN, 42) in ways
        assert all(L_ON not in way for way in ways)
        # A route ending in the junction takes no exit: it might turn round.
        assert all(L_TURN not in way for way in _ego_ways(manager, "left"))


class TestTheRoadsOwnOtherWay:
    """Of the paths that turn round, the plan takes one onto the road's own
    other way -- a lane running back beside the approach lane, on the side
    its opposite traffic keeps to -- before a side road forking back that
    sharply, however much shorter or nearer that is; the shortest only when
    none runs back beside it."""

    @pytest.mark.parametrize("end", [(41.0, -5.0), (42.0, -6.5)])
    def test_over_a_shorter_fork(self, load_map: Any, end: tuple[float, float]) -> None:
        manager = load_map(_divided(3.0, fork_back=(*end, math.radians(-170.0))))
        features = manager.features
        approach = _lanelet(manager, D_E)
        found = features.u_turn_paths(approach)
        # Both turn round, and the fork is the shorter.
        assert [([int(ll.id) for ll in p], int(x.id)) for p, x in found] == [
            ([F_TURN], F_ON),
            ([D_U], D_W),
        ]
        assert _turn_of(manager, F_TURN) == _turn_of(manager, D_U) == "u_turn"
        # Both run back beside the approach lane, the fork on the kerb side.
        assert features.across_back_beside(approach, _lanelet(manager, D_W)) > 0.0
        assert features.across_back_beside(approach, _lanelet(manager, F_ON)) < 0.0
        plan = _plan_from(manager)
        assert plan.mapped
        assert (plan.junction_ids, plan.exit_id) == ((D_U,), D_W)

    def test_the_shortest_when_none_runs_back_beside(self, load_map: Any) -> None:
        # A U-turn across a median past U_TURN_ACROSS_MAX_M, and a fork on
        # the kerb side: neither is the road's own other way abreast.
        manager = load_map(_divided(35.0, fork_back=(41.0, -5.0, math.radians(-170.0))))
        plan = _plan_from(manager)
        assert plan.mapped
        assert (plan.junction_ids, plan.exit_id) == ((F_TURN,), F_ON)


_FORK_ANGLES = [140.0, 145.0, 150.0, 155.0, 160.0]
_SHARP_FORK_ANGLES = [165.0, 170.0]
_FORK_ENDS = [(43.0, 8.0), (42.0, 6.5)]
_APPROACHES = [40.0, 8.0, 5.0, 3.0, 2.0, 1.5]


class TestForkingBack:
    """A side road forking back turns short of ``U_TURN_MIN_DEG``: a left
    turn, however long the approach lanelet, and the ego routes through it;
    one forking back that sharply turns round, and is a U-turn."""

    @pytest.mark.parametrize("approach", _APPROACHES)
    @pytest.mark.parametrize("two_way", [True, False])
    @pytest.mark.parametrize("end", _FORK_ENDS)
    @pytest.mark.parametrize("angle", _FORK_ANGLES)
    def test_it_is_a_left_turn(
        self,
        load_map: Any,
        angle: float,
        end: tuple[float, float],
        two_way: bool,
        approach: float,
    ) -> None:
        manager = load_map(
            _forked((*end, math.radians(angle)), two_way=two_way, approach=approach)
        )
        features = manager.features
        assert features.u_turn_exit([_lanelet(manager, F_TURN)]) is None
        assert features.u_turn_paths(_lanelet(manager, F_E)) == []
        assert _turn_of(manager, F_TURN) == "left"
        for turn in ("left", "any"):
            assert any(F_TURN in way for way in _ego_ways(manager, turn)), turn
        if two_way:
            plan = _plan_from(manager)
            assert not plan.mapped
            assert plan.exit_id == F_W
        else:
            with pytest.raises(ValueError, match="u_turn"):
                _plan_from(manager)

    @pytest.mark.parametrize("approach", _APPROACHES)
    @pytest.mark.parametrize("two_way", [True, False])
    @pytest.mark.parametrize("end", _FORK_ENDS)
    @pytest.mark.parametrize("angle", _SHARP_FORK_ANGLES)
    def test_forking_back_that_sharply_turns_round(
        self,
        load_map: Any,
        angle: float,
        end: tuple[float, float],
        two_way: bool,
        approach: float,
    ) -> None:
        # The vehicle does turn round: the plan takes the side road, and the
        # ego is kept off it.
        manager = load_map(
            _forked((*end, math.radians(angle)), two_way=two_way, approach=approach)
        )
        _assert_mapped_u_turn(manager, F_TURN, F_ON)

    def test_the_refusal_names_the_lanelet_that_turns_back(self, load_map: Any) -> None:
        manager = load_map(_forked((43.0, 8.0, math.radians(160.0)), two_way=False))
        with pytest.raises(ValueError) as raised:
            _plan_from(manager)
        message = str(raised.value)
        assert (
            f"lanelet {F_TURN} turns back by 160 degrees, short of the 165" in message
        )


class TestLaidTurnChecks:
    """Where the map has no U-turn path, the lane a turn is laid onto must
    run back beside the approach lane; each check that fails says so."""

    def test_a_wide_median_is_not_one_way(self, load_map: Any) -> None:
        manager = load_map(_divided(12.0, u_turn=False))
        with pytest.raises(ValueError, match=r"beyond a median") as raised:
            _plan_from(manager)
        assert "one-way" not in str(raised.value)
        assert f"lanelet {D_W}" in str(raised.value)

    def test_a_median_past_the_reach_is_named(self, load_map: Any) -> None:
        manager = load_map(_divided(35.0, u_turn=False))
        with pytest.raises(ValueError) as raised:
            _plan_from(manager)
        message = str(raised.value)
        assert "no lane running back beside it within 30 m" in message
        assert f"lanelet {D_W}, is 38.5 m across" in message
        assert "one-way" not in message

    def test_a_staggered_lane_is_named(self, load_map: Any) -> None:
        manager = load_map(_divided(0.5, u_turn=False, stagger=35.0))
        with pytest.raises(ValueError) as raised:
            _plan_from(manager)
        message = str(raised.value)
        assert (
            f"u_turn: lanelet {D_W}, the lane beside the end of the approach "
            f"lane (lanelet {D_E}), does not reach abreast"
        ) in message
        assert "staggered" in message
        assert "one-way" not in message

    def test_each_check(self, load_map: Any) -> None:
        manager = load_map(_divided(3.0))
        features = manager.features
        entry = _lanelet(manager, D_E)
        assert features.back_beside_problem(entry, _lanelet(manager, D_W)) == ""
        beside = load_map(
            _road_map(
                [
                    (1, _straight(0.0, 0.0, 0.0, 40.0), {}),
                    (7, _straight(0.0, -3.5, 0.0, 40.0), {}),
                    (8, _straight(40.0, 0.5, math.pi, 40.0), {}),
                    (9, _straight(45.0, -3.0, math.radians(150.0), 40.0), {}),
                ]
            )
        )
        lane = _lanelet(beside, 1)
        same_way = beside.features.back_beside_problem(lane, _lanelet(beside, 7))
        assert "is not antiparallel to it (0 degrees" in same_way
        # A road forking back only when it does turn back.
        assert "forking" not in same_way
        assert "(150 degrees off its heading, under 165: a road forking back)" in (
            beside.features.back_beside_problem(lane, _lanelet(beside, 9))
        )
        assert "overlaps it (0.50 m across" in (
            beside.features.back_beside_problem(lane, _lanelet(beside, 8))
        )
        far = load_map(_divided(35.0))
        assert "is too far across (38.5 m" in far.features.back_beside_problem(
            _lanelet(far, D_E), _lanelet(far, D_W)
        )

    def test_the_other_way_is_measured_as_back_beside_measures_it(
        self, load_map: Any
    ) -> None:
        # The lane running the other way, named by nearest_other_way, is
        # judged against the same lane chain and heading _back_beside uses.
        manager = load_map(
            _road_map(
                [
                    (1, _straight(0.0, 0.0, 0.0, 40.0), {}),
                    (9, _straight(45.0, -3.0, math.radians(150.0), 40.0), {}),
                ]
            )
        )
        features = manager.features
        lane = _lanelet(manager, 1)
        found = features.nearest_other_way(lane)
        assert found is not None
        other, why = found
        assert int(other.id) == 9
        assert why == features.back_beside_problem(lane, other)
        assert "150 degrees off its heading" in why

    def test_a_short_approach_probes_the_lanes_before_it(self, load_map: Any) -> None:
        manager = load_map(_forked((43.0, 8.0, math.radians(150.0)), approach=1.5))
        features = manager.features
        probes = features._probes_back(_lanelet(manager, F_E))
        assert [round(x, 6) for x, _y, _h in probes] == [39.0, 36.0, 33.0, 30.0]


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
