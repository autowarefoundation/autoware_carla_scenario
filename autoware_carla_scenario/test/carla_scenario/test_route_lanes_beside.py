"""Lanes beside a lane that the routing graph does not relate to it (#2641).

On the nishishinjuku fixture the four southbound lanes of one road are
lanelets 3, 4, 98 and 99: 3, 4 and 98 share their bounds, and so are routing-
graph neighbours, but 99 has bounds of its own (364/365 beside 98's 363), so
the graph relates it to none of them.  Its opposite road (107) is beyond 99.
A walk outwards through the graph alone stopped at 98: 3, 4 and 98 read as a
three-lane road with no opposite lane, and a roadside pose on 98's right
landed in 99.  A synthetic road shows the same with and without shared bounds,
and a lanelet the traffic rules refuse is no route of its own.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

# autoware_lanelet2_extension_python must be imported before lanelet2.
from autoware_lanelet2_extension_python.projection import MGRSProjector as _  # noqa: F401
import lanelet2.core
import lanelet2.geometry
import pytest

from autoware_carla_scenario import RouteLanePose, RouteOppositePose, RouteRoadsidePose
from autoware_carla_scenario.route import (
    RouteMatch,
    RouteSegmentMatch,
    parse_route_search,
)
from autoware_carla_scenario.route.frame import RouteFrame
from autoware_carla_scenario.route.geometry import MapFeatures, _centreline, _point_at
from autoware_carla_scenario.route.positions import resolve_route_pose
from autoware_carla_scenario.route.search import find_route_matches

from . import _route_maps as rm

_DATA = Path(__file__).resolve().parents[3] / "data"
_LONE_LANE = {"segments": [{"kind": "lane", "length": {"min": 40, "max": 60}}]}


@pytest.fixture(scope="module")
def nishishinjuku() -> tuple[Any, Any]:
    from autoware_carla_scenario.sweeper.constraints import create_routing_graph
    from autoware_carla_scenario.sweeper.map_loader import load_lanelet2_map

    lanelet_map = load_lanelet2_map(
        _DATA / "nishishinjuku.osm", _DATA / "nishishinjuku_carla.xodr"
    )
    return lanelet_map, create_routing_graph(lanelet_map)


def _road_lanelets_at(
    lanelet_map: Any, x: float, y: float, z: float | None = None
) -> list[int]:
    """The road lanelets ``(x, y)`` is on in plan; at height *z* only, when
    given -- not a deck over the point or a road under it (#4322)."""
    features = MapFeatures(lanelet_map, None)  # type: ignore[arg-type]
    return [
        int(lanelet.id)
        for distance, lanelet in lanelet2.geometry.findNearest(
            lanelet_map.laneletLayer, lanelet2.core.BasicPoint2d(x, y), 8
        )
        if float(distance) == 0.0
        and features.is_road(lanelet)
        and (z is None or abs(_height(lanelet, x, y) - z) <= 1.0)
    ]


class TestNishishinjuku:
    def test_99_is_beside_98_though_the_graph_does_not_say_so(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        features: Any = MapFeatures(*nishishinjuku)
        assert features.neighbour(features.lanelet(98), "right") is None
        assert features.neighbour(features.lanelet(99), "left") is None
        assert features.lanes_beside(features.lanelet(98), "right") == 1
        assert features.lanes_beside(features.lanelet(99), "left") == 3

    @pytest.mark.parametrize("lanelet_id", [3, 4, 98, 99])
    def test_every_lane_of_the_road_finds_the_opposite_road(
        self, nishishinjuku: tuple[Any, Any], lanelet_id: int
    ) -> None:
        features: Any = MapFeatures(*nishishinjuku)
        lanelet = features.lanelet(lanelet_id)
        found = features.opposite(lanelet)
        assert found is not None
        assert (int(found[0].id), found[1]) == (107, "right")
        # Four lanes: three beside each.
        beside = features.lanes_beside(lanelet, "left") + features.lanes_beside(
            lanelet, "right"
        )
        assert beside == 3

    @pytest.mark.parametrize("lanelet_id", [3, 98, 99])
    def test_the_lanes_across_the_road_are_every_lane_both_ways(
        self, nishishinjuku: tuple[Any, Any], lanelet_id: int
    ) -> None:
        """From any of its four southbound lanes, the road across is those
        four, 99 among them though the graph relates it to none, and the
        opposite road beyond them, which runs the other way."""
        features: Any = MapFeatures(*nishishinjuku)
        lanelet = features.lanelet(lanelet_id)
        x, y = _point_at(_centreline(lanelet), features.length(lanelet) / 2.0)
        across = features.lanes_across(lanelet, x, y)
        assert int(across[0][0].id) == lanelet_id and across[0][1]
        same = {int(each.id) for each, along in across if along}
        assert same == {3, 4, 98, 99}
        other = [int(each.id) for each, along in across if not along]
        assert 107 in other
        opposite = features.opposite(lanelet)
        assert len(other) == 1 + features.lanes_beside(
            opposite[0], "left"
        ) + features.lanes_beside(opposite[0], "right")

    def test_opposite_lane_yes_matches_the_inner_lanes(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        spec = parse_route_search(
            {
                "segments": [{"kind": "lane", "opposite_lane": "yes"}],
                "max_matches": 1000,
            }
        )
        starts = {m.lanelet_ids[0] for m in find_route_matches(spec, *nishishinjuku)}
        assert {3, 4, 98, 99} <= starts

    def test_the_opposite_pose_of_an_inner_lane_resolves(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        frame = self._frame(nishishinjuku, (98,))
        pose: Any = resolve_route_pose(
            RouteOppositePose(ds=10.0, anchor="start"), frame
        )
        assert pose.lanelet_id == 107

    @pytest.mark.parametrize("ds", [0.0, 20.0])
    def test_the_roadside_of_98_on_the_right_is_off_the_road(
        self, nishishinjuku: tuple[Any, Any], ds: float
    ) -> None:
        frame = self._frame(nishishinjuku, (98,))
        pose: Any = resolve_route_pose(
            RouteRoadsidePose(ds=ds, side="right", kerb_distance=0.5, anchor="start"),
            frame,
        )
        assert _road_lanelets_at(nishishinjuku[0], pose.x, pose.y) == []

    def test_no_roadside_pose_of_a_lone_lane_is_on_a_road_lanelet(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        spec = parse_route_search({**_LONE_LANE, "max_matches": 1000})
        on_road = []
        for match in find_route_matches(spec, *nishishinjuku):
            frame = RouteFrame(match, *nishishinjuku)
            # The roadside is on the route's level: a deck over it, or a road
            # under it, is no road it is on (#4322).
            lanelet_id, along = frame.locate(10.0)
            route = nishishinjuku[0].laneletLayer[lanelet_id]
            level = _height(route, *_point_at(_centreline(route), along))
            for side in ("left", "right"):
                pose: Any = resolve_route_pose(
                    RouteRoadsidePose(ds=10.0, side=side, anchor="start"), frame
                )
                if _road_lanelets_at(nishishinjuku[0], pose.x, pose.y, level):
                    on_road.append((match.lanelet_ids, side))
        assert on_road == []

    def test_a_lane_across_a_road_border_is_not_beside(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        """558's right bound is a painted line, but a road border (2775)
        runs in the gap to 124419, a private road beyond the kerb."""
        features: Any = MapFeatures(*nishishinjuku)
        assert features.neighbour(features.lanelet(558), "right") is None
        assert features.lanes_beside(features.lanelet(558), "right") == 0
        assert features.lanes_beside(features.lanelet(124419), "left") == 0

    @pytest.mark.parametrize(
        ("lanelet_id", "ds", "side"),
        [(133, -5.0, "right"), (132, -5.0, "right"), (225, 0.0, "right")],
    )
    def test_a_roadside_pose_at_a_junction_mouth_stays_near_the_route(
        self, nishishinjuku: tuple[Any, Any], lanelet_id: int, ds: float, side: str
    ) -> None:
        """Abreast of a junction's mouth the line out of the route runs
        along the crossing road: the kerb does not step down it."""
        frame = self._frame(nishishinjuku, (lanelet_id,))
        base: Any = resolve_route_pose(RouteLanePose(ds=ds, anchor="end"), frame)
        lanelet = nishishinjuku[0].laneletLayer[base.lanelet_id]
        x, y = _point_at(_centreline(lanelet), base.s)
        pose: Any = resolve_route_pose(
            RouteRoadsidePose(ds=ds, side=side, anchor="end"), frame
        )
        assert math.hypot(pose.x - x, pose.y - y) < 30.0

    @pytest.mark.parametrize(
        ("route", "d_lane", "lanelet_id"), [((98,), -1, 99), ((99,), 3, 3)]
    )
    def test_d_lane_reaches_the_lane_the_graph_does_not_relate(
        self,
        nishishinjuku: tuple[Any, Any],
        route: tuple[int, ...],
        d_lane: int,
        lanelet_id: int,
    ) -> None:
        frame = self._frame(nishishinjuku, route)
        pose: Any = resolve_route_pose(
            RouteLanePose(ds=10.0, d_lane=d_lane, anchor="start"), frame
        )
        assert pose.lanelet_id == lanelet_id

    @pytest.mark.parametrize("side", ["left", "right"])
    def test_a_lanes_beside_count_promises_its_d_lane(
        self, nishishinjuku: tuple[Any, Any], side: str
    ) -> None:
        """Where a lone lane segment has a lane on *side*, ``d_lane`` reaches
        it abreast of the segment's middle, on every match."""
        spec = parse_route_search(
            {
                "segments": [
                    {"kind": "lane", f"lanes_{side}": {"min": 1}, "length": {}}
                ],
                "max_matches": 1000,
            }
        )
        matches = find_route_matches(spec, *nishishinjuku)
        assert matches
        failures = []
        for match in matches:
            frame = RouteFrame(match, *nishishinjuku)
            middle = match.segments[0].end / 2.0
            lane = RouteLanePose(
                ds=middle, d_lane=1 if side == "left" else -1, anchor="start"
            )
            try:
                resolve_route_pose(lane, frame)
            except ValueError as exc:
                failures.append((match.lanelet_ids, str(exc)))
        assert failures == []

    @staticmethod
    def _frame(nishishinjuku: tuple[Any, Any], lanelet_ids: tuple[int, ...]) -> Any:
        spec = parse_route_search({**_LONE_LANE, "max_matches": 1000})
        (match,) = [
            m
            for m in find_route_matches(spec, *nishishinjuku)
            if m.lanelet_ids == lanelet_ids
        ]
        return RouteFrame(match, *nishishinjuku)


def _road(spacing: float) -> tuple[Any, Any]:
    """Three eastbound lanes (ids 1-3, left to right) and a westbound one (9)
    on their left, their centrelines *spacing* metres apart: 3.5 m shares
    the bounds, more leaves a gap between them."""
    builder = rm._Builder()
    for lanelet_id, y in ((1, 0.0), (2, -spacing), (3, -2.0 * spacing)):
        builder.lanelet(lanelet_id, rm._line((0.0, y), (100.0, y)))
    builder.lanelet(9, rm._line((100.0, spacing), (0.0, spacing)))
    return builder.map, rm.routing_graph(builder.map)


def _road_with_a_barrier(gap: float, where: str) -> tuple[Any, Any]:
    """:func:`_road` with *gap* metres between lane 1 and the opposite lane
    (9), and a road border in it: across the middle of the gap
    (``"across"``, a kerbed median island), or as the opposite lane's bound
    facing the gap (``"bound"``)."""
    builder = rm._Builder()
    spacing = 2.0 * rm._HALF + gap
    for lanelet_id, y in ((1, 0.0), (2, -spacing), (3, -2.0 * spacing)):
        builder.lanelet(lanelet_id, rm._line((0.0, y), (100.0, y)))
    opposite = builder.lanelet(9, rm._line((100.0, spacing), (0.0, spacing)))
    if where == "across":
        y = rm._HALF + gap / 2.0
        border = lanelet2.core.LineString3d(
            90_000,
            [builder.point(x, y) for x in (0.0, 50.0, 100.0)],
            lanelet2.core.AttributeMap({"type": "road_border"}),
        )
        builder.map.add(border)
    else:
        # 9 runs westbound: its left bound faces lane 1, south of it.
        opposite.leftBound.attributes["type"] = "road_border"
    return builder.map, rm.routing_graph(builder.map)


class TestASyntheticRoad:
    @pytest.mark.parametrize("spacing", [2.0 * rm._HALF, 2.0 * rm._HALF + 0.2])
    def test_lanes_and_the_opposite_lane_are_found_either_way(
        self, spacing: float
    ) -> None:
        features: Any = MapFeatures(*_road(spacing))
        counts = {
            lanelet_id: (
                features.lanes_beside(features.lanelet(lanelet_id), "left"),
                features.lanes_beside(features.lanelet(lanelet_id), "right"),
            )
            for lanelet_id in (1, 2, 3)
        }
        assert counts == {1: (0, 2), 2: (1, 1), 3: (2, 0)}
        for lanelet_id in (1, 2, 3):
            found = features.opposite(features.lanelet(lanelet_id))
            assert found is not None
            assert (int(found[0].id), found[1]) == (9, "left")

    @pytest.mark.parametrize("spacing", [2.0 * rm._HALF, 2.0 * rm._HALF + 0.2])
    def test_d_lane_steps_across_either_way(self, spacing: float) -> None:
        lanelet_map, graph = _road(spacing)
        spec = parse_route_search({"segments": [{"kind": "lane"}]})
        (match,) = [
            m
            for m in find_route_matches(spec, lanelet_map, graph)
            if m.lanelet_ids == (1,)
        ]
        frame = RouteFrame(match, lanelet_map, graph)
        for d_lane, lanelet_id in ((-1, 2), (-2, 3)):
            pose: Any = resolve_route_pose(
                RouteLanePose(ds=40.0, d_lane=d_lane, anchor="start"), frame
            )
            assert pose.lanelet_id == lanelet_id
            assert pose.s == pytest.approx(40.0, abs=0.01)
        with pytest.raises(ValueError, match="no lane to its right"):
            resolve_route_pose(RouteLanePose(ds=40.0, d_lane=-3, anchor="start"), frame)
        # The westbound lane on the left is the opposite road, not a lane.
        with pytest.raises(ValueError, match="no lane to its left"):
            resolve_route_pose(RouteLanePose(ds=40.0, d_lane=1, anchor="start"), frame)

    def test_a_road_whose_lanes_share_bounds_walks_the_graph_alone(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Where the graph relates the lanes, no step is taken by position."""
        features: Any = MapFeatures(*_road(2.0 * rm._HALF))
        assert features.neighbour(features.lanelet(1), "right") is not None
        stepped: list[int] = []
        by_position = MapFeatures.beside_by_position

        def spy(self: MapFeatures, lanelet: Any, side: str, x: float, y: float) -> Any:
            found = by_position(self, lanelet, side, x, y)
            if found is not None:
                stepped.append(int(found.id))
            return found

        monkeypatch.setattr(MapFeatures, "beside_by_position", spy)
        for lanelet_id in (1, 2, 3):
            lanelet = features.lanelet(lanelet_id)
            for side in ("left", "right"):
                features.lanes_beside(lanelet, side)
            features.opposite(lanelet)
        assert stepped == []

    @pytest.mark.parametrize("gap", [0.0, 0.2, 2.9])
    def test_the_gap_to_the_opposite_lane_is_measured(self, gap: float) -> None:
        """From the outer bound of the outermost lane (1) to the opposite
        lane (9), whichever lane of the road it is asked of."""
        features: Any = MapFeatures(*_road(2.0 * rm._HALF + gap))
        for lanelet_id in (1, 2, 3):
            measured = features.opposite_gap(features.lanelet(lanelet_id))
            assert measured == pytest.approx(gap, abs=1e-6)

    def test_a_one_way_road_has_no_gap(self) -> None:
        builder = rm._Builder()
        builder.lanelet(1, rm._line((0.0, 0.0), (100.0, 0.0)))
        features: Any = MapFeatures(builder.map, rm.routing_graph(builder.map))
        assert features.opposite_gap(features.lanelet(1)) is None

    @pytest.mark.parametrize(
        ("gap", "kept", "dropped"),
        [
            ({"max": 2.5}, [0.0, 0.2], [2.9]),
            ({"min": 1.0}, [2.9], [0.0, 0.2]),
            ({"max": 0}, [0.0], [0.2, 2.9]),
        ],
    )
    def test_opposite_lane_gap_keeps_the_roads_in_its_range(
        self, gap: dict[str, float], kept: list[float], dropped: list[float]
    ) -> None:
        spec = parse_route_search(
            {"segments": [{"kind": "lane", "opposite_lane_gap": gap}]}
        )
        for each in kept + dropped:
            matches = find_route_matches(spec, *_road(2.0 * rm._HALF + each))
            # 9 is measured to 1 across the same gap.
            starts = {m.lanelet_ids[0] for m in matches}
            assert starts == ({1, 2, 3, 9} if each in kept else set()), each

    @pytest.mark.parametrize("where", ["across", "bound"])
    def test_a_gap_a_barrier_crosses_is_no_gap(self, where: str) -> None:
        """A kerbed median island between the road and the opposite lane is
        no way into it (the driver does not carry the road across it), so
        the gap measures nothing and ``opposite_lane_gap`` keeps no road."""
        road = _road_with_a_barrier(2.0, where)
        features: Any = MapFeatures(*road)
        for lanelet_id in (1, 2, 3):
            lanelet = features.lanelet(lanelet_id)
            assert features.opposite(lanelet) is not None
            assert features.opposite_gap(lanelet) is None
        spec = parse_route_search(
            {"segments": [{"kind": "lane", "opposite_lane_gap": {"max": 2.5}}]}
        )
        assert find_route_matches(spec, *road) == []

    def test_opposite_lane_gap_asks_for_an_opposite_lane(self) -> None:
        builder = rm._Builder()
        builder.lanelet(1, rm._line((0.0, 0.0), (100.0, 0.0)))
        spec = parse_route_search(
            {"segments": [{"kind": "lane", "opposite_lane_gap": {"min": 0}}]}
        )
        road = (builder.map, rm.routing_graph(builder.map))
        assert find_route_matches(spec, *road) == []

    def test_the_opposite_road_is_not_a_lane_beside(self) -> None:
        features: Any = MapFeatures(*_road(2.0 * rm._HALF + 0.2))
        lanelet = features.lanelet(1)
        assert features.beside_by_position(lanelet, "left", 50.0, 0.0) is None
        assert features.lanes_beside(lanelet, "left") == 0


class TestARefusedLanelet:
    def _map(self) -> tuple[Any, Any]:
        builder = rm._Builder()
        builder.lanelet(1, rm._line((0.0, 0.0), (100.0, 0.0)))
        builder.lanelet(
            2,
            rm._line((0.0, 50.0), (100.0, 50.0)),
            {"participant:vehicle": "no"},
        )
        return builder.map, rm.routing_graph(builder.map)

    def test_it_is_not_in_the_routing_graph(self) -> None:
        features: Any = MapFeatures(*self._map())
        assert features.routable(features.lanelet(1))
        assert not features.routable(features.lanelet(2))

    def test_it_is_no_lone_match(self) -> None:
        spec = parse_route_search({"segments": [{"kind": "lane"}]})
        matches = find_route_matches(spec, *self._map())
        assert [m.lanelet_ids for m in matches] == [(1,)]


def _along(lanelet_map: Any, graph: Any, lanelet_ids: tuple[int, ...]) -> RouteFrame:
    """A route over the whole of *lanelet_ids*, one lane segment."""
    lengths = [
        lanelet2.geometry.length2d(lanelet_map.laneletLayer[i]) for i in lanelet_ids
    ]
    segment = RouteSegmentMatch("lane", 0.0, sum(lengths), lanelet_ids)
    return RouteFrame(
        RouteMatch(lanelet_ids, 0.0, lengths[-1], (segment,)), lanelet_map, graph
    )


class TestAbreastWhereLanesAreCutElsewhere:
    """right(141) is 142, 11 m shorter; 146 follows it.  A lane shift goes on
    along the neighbour's lane to its lanelet abreast of the point (#3430)."""

    def test_past_the_neighbour_s_end(self, nishishinjuku: tuple[Any, Any]) -> None:
        frame = _along(*nishishinjuku, (141, 145))
        pose = resolve_route_pose(
            RouteLanePose(ds=95.0, d_lane=-1, anchor="start"), frame
        )
        assert pose.lanelet_id == 146  # type: ignore[union-attr]
        assert pose.s == pytest.approx(7.31, abs=0.01)  # type: ignore[union-attr]

    def test_before_the_neighbour_s_start(self, nishishinjuku: tuple[Any, Any]) -> None:
        frame = _along(*nishishinjuku, (142, 146))
        ds = lanelet2.geometry.length2d(nishishinjuku[0].laneletLayer[142]) + 2.0
        pose = resolve_route_pose(RouteLanePose(ds=ds, d_lane=1, anchor="start"), frame)
        assert pose.lanelet_id == 141  # type: ignore[union-attr]
        assert pose.s == pytest.approx(89.67, abs=0.01)  # type: ignore[union-attr]

    def test_two_lanes_from_a_seam(self, nishishinjuku: tuple[Any, Any]) -> None:
        """At 3002149's start the lanes beside are at their seams too: the
        shift must not walk off them and lose the lane two over."""
        frame = _along(*nishishinjuku, (3002149,))
        pose = resolve_route_pose(RouteLanePose(d_lane=2, anchor="start"), frame)
        assert pose.lanelet_id == 3002147  # type: ignore[union-attr]


def _height(lanelet: Any, x: float, y: float) -> float:
    """*lanelet*'s centreline height at the arc position nearest ``(x, y)``."""
    from autoware_carla_scenario.coordinate.stacked import height_at
    from autoware_carla_scenario.trajectory.relative_lane import _arc

    s, _t = _arc(lanelet, x, y)
    return height_at([(p.x, p.y, p.z) for p in lanelet.centerline], s)


class TestAnotherLevel:
    """A road over or under a lane is neither its opposite lane nor a lane
    beside it (#4322).

    On the nishishinjuku fixture lanelets 3002103-3002105 run along a road
    at z ~ 39.4 m with no opposite lane on their level; 3012620, running the
    other way 8.8 m off in plan, is 6.8 m lower.  3002097-3002099 run on the
    same level as 3012964, the other way, and over 3002002 and 3002018, ~7 m
    lower.
    """

    @pytest.mark.parametrize("lanelet_id", [3002103, 3002104, 3002105])
    def test_a_road_beneath_is_no_opposite_lane(
        self, nishishinjuku: tuple[Any, Any], lanelet_id: int
    ) -> None:
        features: Any = MapFeatures(*nishishinjuku)
        lanelet = features.lanelet(lanelet_id)
        x, y = _point_at(_centreline(lanelet), features.length(lanelet) / 2.0)
        assert features.opposite_abreast(lanelet, x, y) is None
        assert features.opposite(lanelet) is None

    def test_the_opposite_pose_over_a_road_beneath_does_not_resolve(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        lanelet_map, graph = nishishinjuku
        frame = _along(lanelet_map, graph, (3002104,))
        middle = lanelet2.geometry.length2d(lanelet_map.laneletLayer[3002104]) / 2.0
        with pytest.raises(ValueError, match="no opposite-direction lane abreast"):
            resolve_route_pose(RouteOppositePose(ds=middle, anchor="start"), frame)

    def test_a_road_beneath_is_no_lane_beside(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        features: Any = MapFeatures(*nishishinjuku)
        lanelet = features.lanelet(3002099)
        x, y = _point_at(_centreline(lanelet), features.length(lanelet) / 2.0)
        found = features.beside_by_position(lanelet, "left", x, y)
        assert found is not None and int(found.id) == 3002098
        assert features.beside_by_position(lanelet, "right", x, y) is None
        assert features.lanes_beside(lanelet, "right") == 0

    @pytest.mark.parametrize("lanelet_id", [3002097, 3002098, 3002099])
    def test_the_opposite_lane_on_the_same_level_is_found(
        self, nishishinjuku: tuple[Any, Any], lanelet_id: int
    ) -> None:
        features: Any = MapFeatures(*nishishinjuku)
        lanelet = features.lanelet(lanelet_id)
        found = features.opposite(lanelet)
        assert found is not None
        assert (int(found[0].id), found[1]) == (3012964, "right")
        x, y = _point_at(_centreline(lanelet), features.length(lanelet) / 2.0)
        assert abs(_height(found[0], x, y) - _height(lanelet, x, y)) < 1.0

    def test_no_opposite_or_beside_lane_is_on_another_level(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        from autoware_carla_scenario.coordinate.stacked import (
            STACKED_HEIGHT_TOLERANCE_M,
        )

        lanelet_map, _graph = nishishinjuku
        features: Any = MapFeatures(*nishishinjuku)
        off_level = []
        # Every road lanelet, junction lanelets too, at its ends and middle.
        for each in sorted(lanelet_map.laneletLayer, key=lambda ll: int(ll.id)):
            if not features.is_road(each):
                continue
            length = features.length(each)
            for at in (0.0, length / 2.0, length):
                x, y = _point_at(_centreline(each), at)
                level = _height(each, x, y)
                found = [features.opposite_abreast(each, x, y)]
                found += [
                    (beside, side)
                    for side in ("left", "right")
                    for beside in [features.beside_by_position(each, side, x, y)]
                    if beside is not None
                ]
                for hit in found:
                    if hit is None:
                        continue
                    other = hit[0]
                    # The opposite lane abreast of the point, or the lane
                    # beside: its height where it is nearest the point.
                    dz = _height(other, x, y) - level
                    if abs(dz) > STACKED_HEIGHT_TOLERANCE_M:
                        off_level.append((int(each.id), at, hit[1], int(other.id)))
        assert off_level == []

    @pytest.mark.parametrize("lanelet_id", [3002060, 3002061, 3002062])
    def test_a_lanelet_sharing_a_regulatory_element_s_id_is_no_opposite_lane(
        self, nishishinjuku: tuple[Any, Any], lanelet_id: int
    ) -> None:
        """``findUsages`` of these deck junction lanelets' bounds also returns
        a lanelet hundreds of metres off (3002013, 3002014, 3002016) that
        references a regulatory element with the bound's id: it is no lane
        sharing the bound, so no opposite lane, and the walk from it along
        its lane no way down to the road ~7 m beneath."""
        features: Any = MapFeatures(*nishishinjuku)
        lanelet = features.lanelet(lanelet_id)
        length = features.length(lanelet)
        for step in range(11):
            x, y = _point_at(_centreline(lanelet), length * step / 10.0)
            found = features.opposite_abreast(lanelet, x, y)
            if found is not None:
                dz = _height(found[0], x, y) - _height(lanelet, x, y)
                assert abs(dz) <= 1.0, (step, int(found[0].id), dz)

    def test_the_opposite_pose_on_a_deck_junction_lanelet_stays_on_it(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        lanelet_map, graph = nishishinjuku
        lanelet = lanelet_map.laneletLayer[3002062]
        frame = _along(lanelet_map, graph, (3002062,))
        middle = lanelet2.geometry.length2d(lanelet) / 2.0
        with pytest.raises(ValueError, match="no opposite-direction lane abreast"):
            resolve_route_pose(RouteOppositePose(ds=middle, anchor="start"), frame)

    @pytest.mark.parametrize(
        ("lanelet_id", "at", "opposite_id"),
        [
            (3002097, 0.0, 3012964),
            (3002101, None, 3012964),
            (3012964, 0.0, 3002102),
            (3012964, None, 3002099),
        ],
    )
    def test_roads_beneath_do_not_crowd_out_the_opposite_lane(
        self,
        nishishinjuku: tuple[Any, Any],
        lanelet_id: int,
        at: float | None,
        opposite_id: int,
    ) -> None:
        """At these lanelets' ends the lanelets nearest the probe are on the
        road beneath: they take no place among those weighed, so the
        opposite lane on the deck is still found (``None``: the end)."""
        features: Any = MapFeatures(*nishishinjuku)
        lanelet = features.lanelet(lanelet_id)
        s = features.length(lanelet) if at is None else at
        x, y = _point_at(_centreline(lanelet), s)
        found = features.opposite_abreast(lanelet, x, y)
        assert found is not None
        assert (int(found[0].id), found[1]) == (opposite_id, "right")


def _raise(lanelet: Any, z: float) -> None:
    """Puts *lanelet*'s bounds at height *z* (before its centreline is
    read: lanelet2 caches it)."""
    for bound in (lanelet.leftBound, lanelet.rightBound):
        for point in bound:
            point.z = z


class TestASyntheticRoadUnderADeck:
    """Lane 1 runs east at z = 0; a westbound lane (9) just past its left
    bound and an eastbound lane (2) just past its right bound, with bounds of
    their own, are at *z*: on lane 1's level they are its opposite lane and
    a lane beside it, a deck's height over it they are neither (#4322)."""

    @staticmethod
    def _road(z: float) -> tuple[Any, Any]:
        builder = rm._Builder()
        spacing = 2.0 * rm._HALF + 0.2
        builder.lanelet(1, rm._line((0.0, 0.0), (100.0, 0.0)))
        _raise(builder.lanelet(2, rm._line((0.0, -spacing), (100.0, -spacing))), z)
        _raise(builder.lanelet(9, rm._line((100.0, spacing), (0.0, spacing))), z)
        return builder.map, rm.routing_graph(builder.map)

    @pytest.mark.parametrize(("z", "found"), [(0.5, True), (7.0, False)])
    def test_the_opposite_lane_is_on_its_level(self, z: float, found: bool) -> None:
        features: Any = MapFeatures(*self._road(z))
        lanelet = features.lanelet(1)
        opposite = features.opposite(lanelet)
        assert (opposite is not None) == found
        if found:
            assert (int(opposite[0].id), opposite[1]) == (9, "left")

    @pytest.mark.parametrize(("z", "found"), [(0.5, True), (7.0, False)])
    def test_the_lane_beside_is_on_its_level(self, z: float, found: bool) -> None:
        features: Any = MapFeatures(*self._road(z))
        lanelet = features.lanelet(1)
        beside = features.beside_by_position(lanelet, "right", 50.0, 0.0)
        assert (beside is not None) == found
        assert features.lanes_beside(lanelet, "right") == (1 if found else 0)

    @pytest.mark.parametrize(("z", "stepped"), [(0.0, True), (7.0, False)])
    def test_the_kerb_does_not_step_past_a_deck_over_it(
        self, z: float, stepped: bool
    ) -> None:
        """Past lane 1's right bound, a road border, a road lanelet running
        along it overlaps it in plan: on its level the kerb steps past it,
        a deck's height over it the kerb stays at lane 1's bound."""
        builder = rm._Builder()
        lane = builder.lanelet(1, rm._line((0.0, 0.0), (100.0, 0.0)))
        lane.rightBound.attributes["type"] = "road_border"
        # Its left bound 5 cm inside lane 1's right one.
        centre = -2.0 * rm._HALF + 0.05
        _raise(builder.lanelet(5, rm._line((0.0, centre), (100.0, centre))), z)
        lanelet_map = builder.map
        frame = _along(lanelet_map, rm.routing_graph(lanelet_map), (1,))
        pose: Any = resolve_route_pose(
            RouteRoadsidePose(ds=50.0, side="right", kerb_distance=0.5, anchor="start"),
            frame,
        )
        if stepped:
            assert pose.y == pytest.approx(centre - rm._HALF - 0.5, abs=0.01)
        else:
            assert pose.y == pytest.approx(-rm._HALF - 0.5, abs=0.01)
