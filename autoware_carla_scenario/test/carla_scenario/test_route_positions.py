"""Poses and progress measured along a logical scenario's route.

On the synthetic crossroads of :mod:`._route_maps`, the route used throughout
is the W approach straight through the junction:

* ``W_IN1 W_IN2 J(W->E) E_OUT1``, starting 40 m into ``W_IN1`` (x = -70) --
  route s 0 -- entering the junction at route s 60 (x = -10), leaving it at 80
  (x = 10), and ending at 130 (x = 60);
* the lane on its right (y = -5.25) is ``W_OUT_LANE*``, the opposite road on
  its left (y = +1.75) ``W_BACK*``; the W leg's crosswalk is at x = -15 and
  the E leg's at x = 15.

The map is loaded as the :class:`MapManager`'s, with the Lanelet2 and CARLA
frames aligned except for CARLA's flipped y.
"""

from __future__ import annotations

import math
from pathlib import Path
from collections.abc import Iterator
from typing import Any, Optional

import pytest

from autoware_carla_scenario import (
    CarlaWorldPose,
    ComparisonRule,
    RoutingMode,
    Lanelet2Pose,
    MapPose,
    RouteCrossingPose,
    RouteCrosswalkPose,
    RouteLanePose,
    RouteOppositePose,
    RouteArrivalTimeCondition,
    RouteProgressCondition,
    RouteRoadsidePose,
    RoutingAction,
    Trajectory,
    TrajectoryVertex,
)
from autoware_carla_scenario.conditions.route_arrival_time import (
    earliest_arrival_time,
)
from autoware_carla_scenario.coordinate.map_manager import MapManager
from autoware_carla_scenario.entity.registry import register_entity, unregister_entity
from autoware_carla_scenario.route import (
    RouteMatch,
    RouteSegmentMatch,
    clear_scenario_route,
    parse_route_search,
    set_scenario_route,
)
from autoware_carla_scenario.route.frame import RouteFrame, ego_placement
from autoware_carla_scenario.route.model import anchor_needs_map
from autoware_carla_scenario.route.positions import (
    junction_centre,
    resolve_route_pose,
    route_anchor_s,
)
from autoware_carla_scenario.route.search import find_route_matches
from autoware_carla_scenario.trajectory.relative_lane import _point_at
from autoware_carla_scenario.trajectory.resolve import resolve_trajectory

from . import _route_maps as rm
from ._fake_world import ActorsById
from .test_routing_trajectory_action import _Actor, _Entity, _run, _World, _route

_STRAIGHT = {
    "segments": [
        {"kind": "lane", "length": {"max": 60}},
        {"kind": "junction", "turn": "straight", "traffic_light": "yes"},
        {"kind": "lane", "length": {"max": 50}},
    ]
}


def _segment_gap(
    x: float, y: float, a: tuple[float, float], b: tuple[float, float]
) -> float:
    """How far (m) ``(x, y)`` is from the segment *a* -- *b*."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    span = dx * dx + dy * dy
    f = (
        0.0
        if span == 0.0
        else max(0.0, min(1.0, ((x - a[0]) * dx + (y - a[1]) * dy) / span))
    )
    return math.hypot(x - (a[0] + f * dx), y - (a[1] + f * dy))


def _approx_pose(
    lanelet_id: int, s: float, t: float = 0.0, heading: float = 0.0
) -> Any:
    """A Lanelet2 pose compared with its s approximately."""
    return Lanelet2Pose(lanelet_id, pytest.approx(s), t, heading)  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def road() -> tuple[Any, Any]:
    lanelet_map = rm.crossroads()
    return lanelet_map, rm.routing_graph(lanelet_map)


@pytest.fixture(scope="module")
def straight(road: tuple[Any, Any]) -> RouteMatch:
    (match,) = find_route_matches(parse_route_search(_STRAIGHT), *road)
    return match


@pytest.fixture
def frame(road: tuple[Any, Any], straight: RouteMatch) -> RouteFrame:
    return RouteFrame(straight, *road)


@pytest.fixture
def loaded(road: tuple[Any, Any], straight: RouteMatch) -> Iterator[None]:
    """The crossroads as the loaded map, and the straight route as the scenario's."""
    saved = MapManager._instance
    MapManager.reset()
    manager = MapManager.get_instance()
    manager._lanelet_map, manager._routing_graph = road
    manager._mgrs_offset = (0.0, 0.0)
    manager._z_offset = 0.0
    set_scenario_route(straight, *road)
    yield
    clear_scenario_route()
    MapManager._instance = saved


def _one_way(road: tuple[Any, Any]) -> RouteFrame:
    match = RouteMatch(
        (rm.ONE_WAY1, rm.ONE_WAY2),
        0.0,
        60.0,
        (RouteSegmentMatch("lane", 0.0, 120.0, (rm.ONE_WAY1, rm.ONE_WAY2)),),
    )
    return RouteFrame(match, *road)


# ---------------------------------------------------------------------------
# The frame
# ---------------------------------------------------------------------------


class TestTheFrame:
    def test_route_s_is_metres_from_where_the_route_starts(
        self, frame: RouteFrame
    ) -> None:
        assert frame.length == pytest.approx(130.0)
        assert frame.locate(0.0) == (rm.W_IN1, pytest.approx(40.0))
        assert frame.locate(65.0) == (rm.J[("W", "E")], pytest.approx(5.0))
        x, y, heading = frame.point(65.0)
        assert (x, y, heading) == pytest.approx((-5.0, -1.75, 0.0), abs=1e-6)

    def test_before_its_start_and_past_its_end_the_lane_goes_on(
        self, frame: RouteFrame
    ) -> None:
        assert frame.locate(-30.0) == (rm.W_IN1, pytest.approx(10.0))
        assert frame.locate(150.0) == (rm.E_OUT2, pytest.approx(20.0))
        with pytest.raises(ValueError, match="no lanelet precedes"):
            frame.locate(-50.0)

    def test_projection_is_abreast_whichever_lane(self, frame: RouteFrame) -> None:
        assert frame.project(-30.0, -1.75)[0] == pytest.approx(40.0)
        # On the lane beside the route: the same route s.
        s, gap = frame.project(-30.0, -5.25)
        assert s == pytest.approx(40.0) and gap == pytest.approx(3.5)

    def test_ego_placement(self, frame: RouteFrame) -> None:
        spawn, goal = ego_placement(frame, 5.0, True, 10.0)
        assert spawn == (rm.W_IN1, pytest.approx(45.0))
        assert goal == (rm.E_OUT1, pytest.approx(40.0))
        with pytest.raises(ValueError, match="past the end"):
            ego_placement(frame, 200.0, False, 0.0)
        with pytest.raises(ValueError, match="not ahead of the spawn"):
            ego_placement(frame, 125.0, True, 10.0)

    def test_ego_placement_lanes_across(self, frame: RouteFrame) -> None:
        """#3515: the ego spawns beside the route and changes lanes to its goal."""
        spawn, goal = ego_placement(frame, 5.0, True, 10.0, d_lane=-1)
        # Abreast of route s 5 (W_IN1 at 45 m), on the lane to its right.
        assert spawn == (rm.W_OUT_LANE1, pytest.approx(45.0))
        assert goal == (rm.E_OUT1, pytest.approx(40.0))
        # Without a goal, only the spawn moves.
        assert ego_placement(frame, 5.0, False, 0.0, d_lane=-1)[0] == spawn
        with pytest.raises(ValueError, match="no lane to its left"):
            ego_placement(frame, 5.0, True, 10.0, d_lane=1)

    def test_an_ego_spawned_beside_the_route_has_no_waypoint_behind_it(
        self, frame: RouteFrame, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """#3520: the route lanelet abreast of the spawn starts behind it."""
        from types import SimpleNamespace

        from autoware_carla_scenario.coordinate import Lanelet2Pose
        from autoware_carla_scenario.declarative import DeclarativeScenario
        from autoware_carla_scenario.route import active

        monkeypatch.setattr(active, "scenario_route_frame", lambda: frame)
        (spawn_id, spawn_s), goal = ego_placement(frame, 5.0, True, 10.0, d_lane=-1)
        assert goal is not None
        stub: Any = SimpleNamespace(
            ego_requires_goal=True,
            goal_pose=Lanelet2Pose(lanelet_id=goal[0], s=goal[1]),
            waypoint_poses=[],
            _spawn_pose=Lanelet2Pose(lanelet_id=spawn_id, s=spawn_s),
        )
        stub._spawn_route_s = lambda: DeclarativeScenario._spawn_route_s(stub)
        stub._abreast_of_spawn = lambda ids: DeclarativeScenario._abreast_of_spawn(
            stub, ids
        )
        DeclarativeScenario._send_ego_along(stub, frame.match)
        ids = list(frame.match.lanelet_ids)
        abreast = frame.locate(5.0)[0]
        assert abreast == ids[0]
        assert [p.lanelet_id for p in stub.waypoint_poses] == ids[
            1 : ids.index(goal[0])
        ]

    def test_ego_placement_needs_a_route_to_the_goal(
        self, frame: RouteFrame, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A lane the ego cannot change out of (a solid line) is no spawn."""

        class NoRoute:
            def __init__(self, graph: Any) -> None:
                self._graph = graph

            def __getattr__(self, name: str) -> Any:
                return getattr(self._graph, name)

            def getRoute(self, *args: Any) -> None:  # noqa: N802 -- lanelet2's name
                return None

        monkeypatch.setattr(frame, "graph", NoRoute(frame.graph))
        with pytest.raises(ValueError, match="has no route to the goal"):
            ego_placement(frame, 5.0, True, 10.0, d_lane=-1)
        # On the route the graph is not asked.
        assert ego_placement(frame, 5.0, True, 10.0)[0] == (
            rm.W_IN1,
            pytest.approx(45.0),
        )

    def test_the_driver_is_routed_across_at_once(self, frame: RouteFrame) -> None:
        """#4166: a driven ego spawned beside its route is routed onto the
        route's lane from its spawn, not wherever the shortest path changes
        lanes -- the road ahead then starts on the route's lane, and the
        policy signals the move across."""
        from types import SimpleNamespace

        from autoware_carla_scenario.coordinate import Lanelet2Pose
        from autoware_carla_scenario.entity.carla_driver_entity import (
            _across_at_once,
        )

        (spawn_id, spawn_s), goal = ego_placement(frame, 5.0, True, 10.0, d_lane=-1)
        assert goal is not None
        mm: Any = SimpleNamespace(lanelet_map=frame.map, routing_graph=frame.graph)
        origin = Lanelet2Pose(lanelet_id=spawn_id, s=spawn_s)
        ids = list(frame.match.lanelet_ids)
        abreast = frame.locate(5.0)[0]
        stop = Lanelet2Pose(lanelet_id=ids[ids.index(abreast) + 1], s=0.0)
        across = _across_at_once(origin, stop, mm)
        assert across is not None
        assert across.lanelet_id == abreast
        assert across.s == pytest.approx(spawn_s + 1.0, abs=0.05)
        # On the route's own lane, nothing is added.
        on_route = Lanelet2Pose(lanelet_id=abreast, s=spawn_s)
        assert _across_at_once(on_route, stop, mm) is None

    def test_ego_placement_refuses_a_route_round_the_block(
        self, frame: RouteFrame, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """#4166: where the map allows no lane change onto the route, the
        route from a spawn beside it goes round, off the route's lanes."""
        layer = frame.map.laneletLayer
        ids = list(frame.match.lanelet_ids)
        graph = frame.graph
        beside = {
            int(b.id)
            for i in ids
            for way in ("left", "right", "adjacentLeft", "adjacentRight")
            if (b := getattr(graph, way)(layer[i])) is not None
        }
        off = next(int(ll.id) for ll in layer if int(ll.id) not in {*ids, *beside})

        from autoware_carla_scenario.odd import route_plan

        # The lane route a run plans moves across onto the route.
        ego_placement(frame, 5.0, True, 10.0, d_lane=-1)
        planned = route_plan.route_lanelets

        def round_about(route: Any, *args: Any, **kwargs: Any) -> Any:
            path = planned(route, *args, **kwargs)
            return [path[0], layer[off], *path[1:]]

        monkeypatch.setattr(route_plan, "route_lanelets", round_about)
        with pytest.raises(
            ValueError, match=f"only by going round, through lanelet {off}"
        ):
            ego_placement(frame, 5.0, True, 10.0, d_lane=-1)
        # On the route the graph is not asked.
        assert ego_placement(frame, 5.0, True, 10.0)[0][0] == rm.W_IN1

    @pytest.mark.parametrize("bad", [math.nan, math.inf, -1.0])
    def test_ego_placement_refuses_a_spawn_off_the_route(
        self, frame: RouteFrame, bad: float
    ) -> None:
        """A NaN fails every comparison, so it once landed on the last lanelet."""
        for goal in (True, False):
            with pytest.raises(ValueError, match="ego_spawn_s must be finite"):
                ego_placement(frame, bad, goal, 0.0)
        with pytest.raises(ValueError, match="ego_goal_margin must be finite"):
            ego_placement(frame, 5.0, True, bad)

    def test_a_lanelet_the_map_lacks(self, road: tuple[Any, Any]) -> None:
        match = RouteMatch(
            (999999,), 0.0, 1.0, (RouteSegmentMatch("lane", 0, 1, (999999,)),)
        )
        with pytest.raises(ValueError, match="does not have"):
            RouteFrame(match, *road)


# ---------------------------------------------------------------------------
# Each route pose
# ---------------------------------------------------------------------------


class TestTheScenarioRoutesFrame:
    """#2266: a frame already built for the match is the route's, not built
    again."""

    def test_a_given_frame_is_the_scenarios(
        self, road: tuple[Any, Any], frame: RouteFrame, straight: RouteMatch
    ) -> None:
        from autoware_carla_scenario.route import scenario_route_frame

        try:
            set_scenario_route(straight, *road, frame=frame)
            assert scenario_route_frame() is frame
            set_scenario_route(straight, *road)
            built = scenario_route_frame()
            assert built is not frame and built.match is straight
        finally:
            clear_scenario_route()

    def test_a_frame_of_another_match_is_refused(
        self, road: tuple[Any, Any], straight: RouteMatch
    ) -> None:
        with pytest.raises(ValueError, match="another route match"):
            set_scenario_route(straight, *road, frame=_one_way(road))


class TestRouteLanePose:
    def test_from_an_anchor(self, frame: RouteFrame) -> None:
        pose = resolve_route_pose(
            RouteLanePose(ds=-15.0, anchor="junction:0:entry"), frame
        )
        assert pose == _approx_pose(rm.W_IN2, 35.0, 0.0, 0.0)

    def test_from_the_ego(self, frame: RouteFrame) -> None:
        pose = resolve_route_pose(
            RouteLanePose(ds=5.0, offset=0.5, yaw=0.1), frame, 20.0
        )
        assert pose == _approx_pose(rm.W_IN2, 15.0, 0.5, 0.1)

    def test_across_lanes(self, frame: RouteFrame) -> None:
        pose = resolve_route_pose(
            RouteLanePose(ds=10.0, d_lane=-1, anchor="start"), frame
        )
        assert isinstance(pose, Lanelet2Pose)
        assert pose.lanelet_id == rm.W_OUT_LANE2 and pose.s == pytest.approx(0.0)
        with pytest.raises(ValueError, match="no lane to its left"):
            resolve_route_pose(RouteLanePose(d_lane=1, anchor="start"), frame)

    def test_without_an_anchor_it_needs_the_ego(self, frame: RouteFrame) -> None:
        with pytest.raises(ValueError, match="measured from the ego"):
            resolve_route_pose(RouteLanePose(ds=1.0), frame)

    def test_an_anchor_the_route_lacks(self, frame: RouteFrame) -> None:
        with pytest.raises(ValueError, match="no junction 1"):
            resolve_route_pose(RouteLanePose(anchor="junction:1:entry"), frame)

    def test_past_the_end_it_follows_the_one_way_the_lane_goes_on(
        self, frame: RouteFrame
    ) -> None:
        # The route ends at x = 60 on E_OUT1, which E_OUT2 alone follows.
        pose = resolve_route_pose(RouteLanePose(ds=5.0, anchor="end"), frame)
        assert isinstance(pose, Lanelet2Pose)
        assert pose.lanelet_id == rm.E_OUT2 and pose.s == pytest.approx(5.0)

    def test_past_the_end_at_a_junctions_entry_it_is_refused(
        self, road: tuple[Any, Any]
    ) -> None:
        # Ending where W_IN2 meets the junction, whose straight, left and
        # right lanelets all follow it: which one the lane goes on along is
        # not known, and the straightest start may be a turn's.
        match = RouteMatch(
            (rm.W_IN1, rm.W_IN2),
            40.0,
            50.0,
            (RouteSegmentMatch("lane", 0.0, 60.0, (rm.W_IN1, rm.W_IN2)),),
        )
        frame = RouteFrame(match, *road)
        assert frame.length == pytest.approx(60.0)
        for pose in (
            RouteLanePose(ds=5.0, anchor="end"),
            RouteOppositePose(ds=5.0, anchor="end"),
            RouteRoadsidePose(ds=5.0, anchor="end"),
        ):
            with pytest.raises(ValueError, match="5.00 m past the route's end"):
                resolve_route_pose(pose, frame)
        # At the end itself, and before it, the pose is on the route.
        at_end = resolve_route_pose(RouteLanePose(anchor="end"), frame)
        assert isinstance(at_end, Lanelet2Pose) and at_end.lanelet_id == rm.W_IN2

    def test_the_pose_refuses_a_bad_value(self) -> None:
        with pytest.raises(ValueError, match="whole number"):
            RouteLanePose(d_lane=1.5)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="not a route anchor"):
            RouteLanePose(anchor="middle")


class TestRouteOppositePose:
    def test_the_lane_abreast_facing_its_own_way(self, frame: RouteFrame) -> None:
        pose = resolve_route_pose(RouteOppositePose(ds=0.0, anchor="start"), frame)
        # Route s 0 is x = -70: W_BACK1 runs x -60 -> -110.
        assert pose == _approx_pose(rm.W_BACK1, 10.0, 0.0, 0.0)

    def test_a_lane_the_opposite_road_lacks(self, frame: RouteFrame) -> None:
        with pytest.raises(ValueError, match="has 1 lane"):
            resolve_route_pose(RouteOppositePose(lane=2, anchor="start"), frame)

    def test_a_one_way_road(self, road: tuple[Any, Any]) -> None:
        with pytest.raises(ValueError, match="no opposite-direction lane"):
            resolve_route_pose(RouteOppositePose(anchor="start"), _one_way(road))


class TestRouteCrossingPose:
    def test_traffic_that_crosses_first(self, frame: RouteFrame) -> None:
        # From the ego's left: the N road, whose straight way crosses it.
        pose = resolve_route_pose(
            RouteCrossingPose(junction=0, approach="left", distance=-20.0), frame
        )
        assert pose == _approx_pose(rm.N_IN, 80.0, 0.0, 0.0)

    def test_by_turn(self, frame: RouteFrame) -> None:
        pose = resolve_route_pose(
            RouteCrossingPose(approach="opposite", turn="left", distance=3.0), frame
        )
        assert pose == _approx_pose(rm.J[("E", "S")], 3.0)
        right = resolve_route_pose(
            RouteCrossingPose(approach="right", turn="right", distance=0.0), frame
        )
        assert right.lanelet_id == rm.J[("S", "E")]  # type: ignore[union-attr]

    def test_a_junction_the_route_lacks(self, frame: RouteFrame) -> None:
        with pytest.raises(ValueError, match="no junction 1"):
            resolve_route_pose(RouteCrossingPose(junction=1), frame)

    def test_a_bad_approach(self) -> None:
        with pytest.raises(ValueError, match="approach"):
            RouteCrossingPose(approach="behind")


class TestRouteCrosswalkPose:
    def test_at_the_kerb_on_the_right_facing_across(self, frame: RouteFrame) -> None:
        pose = resolve_route_pose(
            RouteCrosswalkPose(junction=0, leg="entry", side="right", yaw=0.0), frame
        )
        assert isinstance(pose, MapPose)
        assert (pose.x, pose.y) == pytest.approx((-15.0, -7.0))
        assert pose.yaw == pytest.approx(math.pi / 2)

    def test_on_the_pavement_and_part_way_across(self, frame: RouteFrame) -> None:
        behind = resolve_route_pose(
            RouteCrosswalkPose(leg="entry", side="right", along=-2.0), frame
        )
        assert (behind.x, behind.y) == pytest.approx((-15.0, -9.0))  # type: ignore[union-attr]
        across = resolve_route_pose(
            RouteCrosswalkPose(leg="exit", side="left", along=3.0), frame
        )
        assert (across.x, across.y) == pytest.approx((15.0, 4.0))  # type: ignore[union-attr]
        assert across.yaw is None  # type: ignore[union-attr]

    def test_a_leg_with_no_crosswalk(self, road: tuple[Any, Any]) -> None:
        (right,) = find_route_matches(
            parse_route_search(
                {
                    "segments": [
                        {"kind": "lane", "length": {"max": 60}},
                        {"kind": "junction", "turn": "right", "traffic_light": "yes"},
                        {"kind": "lane", "length": {"max": 20}},
                    ]
                }
            ),
            *road,
        )
        with pytest.raises(ValueError, match="no crosswalk across its exit leg"):
            resolve_route_pose(RouteCrosswalkPose(leg="exit"), RouteFrame(right, *road))


class TestRouteRoadsidePose:
    def test_beyond_every_lane_on_that_side(self, frame: RouteFrame) -> None:
        right = resolve_route_pose(
            RouteRoadsidePose(ds=10.0, side="right", kerb_distance=1.0, anchor="start"),
            frame,
        )
        # Past the lane beside the route, whose outer edge is y = -7.
        assert (right.x, right.y) == pytest.approx((-60.0, -8.0))  # type: ignore[union-attr]
        left = resolve_route_pose(
            RouteRoadsidePose(ds=10.0, side="left", kerb_distance=1.0, anchor="start"),
            frame,
        )
        # Past the opposite road, whose outer edge is y = 3.5.
        assert (left.x, left.y) == pytest.approx((-60.0, 4.5))  # type: ignore[union-attr]

    def test_on_the_road_with_a_negative_distance(self, frame: RouteFrame) -> None:
        pose = resolve_route_pose(
            RouteRoadsidePose(
                side="right", kerb_distance=-0.5, anchor="start", yaw=0.0
            ),
            frame,
        )
        assert (pose.x, pose.y) == pytest.approx((-70.0, -6.5))  # type: ignore[union-attr]
        assert pose.yaw == pytest.approx(0.0)  # type: ignore[union-attr]


def _box_hides(
    centre: tuple[float, float],
    length: float,
    width: float,
    a: tuple[float, float],
    b: tuple[float, float],
) -> bool:
    """Whether the sight line *a* -- *b* runs through an axis-aligned box
    *length* along x and *width* along y about *centre*."""
    steps = 1000
    return any(
        abs(a[0] + (b[0] - a[0]) * k / steps - centre[0]) <= length / 2
        and abs(a[1] + (b[1] - a[1]) * k / steps - centre[1]) <= width / 2
        for k in range(steps + 1)
    )


class TestABlindCorner:
    """#3518: an obstruction placed at the corner by a roadside vertex counted
    back from the junction entry hides a road user on the road from that side
    (docs/logical_scenarios.md, "Blind corners")."""

    def test_it_hides_the_road_from_the_left_close_to_the_junction(
        self, frame: RouteFrame
    ) -> None:
        from autoware_carla_scenario.route.positions import (
            crossing_path,
            route_anchor_s,
        )

        corner = resolve_route_pose(
            RouteRoadsidePose(
                ds=-6.0,
                side="left",
                kerb_distance=1.5,
                anchor="junction:0:entry",
                yaw=0.0,
            ),
            frame,
        )
        assert isinstance(corner, MapPose)
        # Off the road: beyond the opposite lane's outer edge (y = 3.5).
        centre = (corner.x, corner.y)
        assert centre == pytest.approx((-16.0, 5.0))
        # A road user 15 m up the road from the left, on its centreline.
        _, line, entry = crossing_path(frame, 0, "left", "straight", None)
        (x0, y0), (x1, y1) = line[0], line[-1]
        run = math.hypot(x1 - x0, y1 - y0)
        f = (entry - 15.0) / run
        other = (x0 + (x1 - x0) * f, y0 + (y1 - y0) * f)
        entry_s = route_anchor_s(frame, "junction:0:entry")
        near = frame.point(entry_s - 10.0)[:2]
        far = frame.point(entry_s - 40.0)[:2]
        assert _box_hides(centre, 10.0, 2.5, near, other)
        assert not _box_hides(centre, 10.0, 2.5, far, other)


def test_the_documented_blind_corner_is_a_valid_document() -> None:
    import yaml

    from autoware_carla_scenario.authoring.compiler import compile_document
    from autoware_carla_scenario.authoring.models import ScenarioDocument
    from autoware_carla_scenario.authoring.validator import validate_document

    docs = Path(__file__).resolve().parents[2] / "docs" / "logical_scenarios.md"
    section = docs.read_text(encoding="utf-8").split("### Blind corners", 1)[1]
    block = section.split("```yaml\n", 1)[1].split("```", 1)[0]
    document = ScenarioDocument.model_validate(yaml.safe_load(block))
    report = validate_document(document)
    assert report.ok, report.errors
    assert not report.warnings, report.warnings
    compile_document(document)


# ---------------------------------------------------------------------------
# Progress, and trajectories placed when the action starts
# ---------------------------------------------------------------------------


class _Ego(_Actor):
    def __init__(self, x: float, y: float) -> None:
        super().__init__(x=x, y=-y)  # CARLA's y is South
        self.attributes = {"role_name": "Ego"}

    def move(self, x: float, y: float) -> None:
        self.x, self.y = x, -y


class _RouteWorld(ActorsById, _World):
    def __init__(self, *actors: Any) -> None:
        self.actors = list(actors)

    def get_actors(self) -> list[Any]:
        return self.actors


class TestRouteProgress:
    def test_progress_across_a_lane_change(self, loaded: None) -> None:
        ego = _Ego(-30.0, -1.75)
        world = _RouteWorld(ego)
        condition = RouteProgressCondition(
            value=-15.0, anchor="junction:0:entry", label="near_junction"
        )
        assert condition.check(world, 0.0) is None
        assert condition.progress == pytest.approx(40.0)
        # Onto the lane beside the route, and 10 m on.
        ego.move(-20.0, -5.25)
        result = condition.check(world, 1.0)
        assert result is not None and result.passed
        assert condition.progress == pytest.approx(50.0)

    def test_rules_and_entities(self, loaded: None) -> None:
        ego = _Ego(-30.0, -1.75)
        npc = _Actor(x=0.0, y=1.75)  # in the junction, westbound
        world = _RouteWorld(ego, npc)
        assert (
            RouteProgressCondition(
                value=50.0, rule=ComparisonRule.LESS_THAN, label="x"
            ).check(world, 0.0)
            is not None
        )
        assert (
            RouteProgressCondition("npc1", value=69.0, label="npc").check(world, 0.0)
            is not None
        )
        assert RouteProgressCondition("npc9", label="missing").check(world, 0.0) is None

    def test_without_a_route(self) -> None:
        clear_scenario_route()
        with pytest.raises(ValueError, match="has none"):
            RouteProgressCondition(label="x").check(_RouteWorld(), 0.0)

    def test_a_bad_anchor_is_refused_up_front(self) -> None:
        with pytest.raises(ValueError, match="not a route anchor"):
            RouteProgressCondition(anchor="junction:0", label="x")


class TestRouteArrivalTime:
    """The ego's time to a route point at its present speed (#4204)."""

    @staticmethod
    def _moving(x: float, y: float, speed: float) -> _Ego:
        ego = _Ego(x, y)
        ego.vx, ego.vy = speed, 0.0  # eastbound, along the straight route
        return ego

    def test_distance_to_go_over_the_speed(self, loaded: None) -> None:
        # 40 m along the route, the junction entry at 60 m: 20 m to go at 5 m/s.
        ego = self._moving(-30.0, -1.75, 5.0)
        world = _RouteWorld(ego)
        soon = RouteArrivalTimeCondition(
            seconds=3.5, anchor="junction:0:entry", label="soon"
        )
        assert soon.check(world, 0.0) is None
        assert soon.time_to_arrival == pytest.approx(4.0)
        later = RouteArrivalTimeCondition(
            seconds=4.5, anchor="junction:0:entry", label="later"
        )
        result = later.check(world, 0.0)
        assert result is not None and result.passed
        # The point 5 m before the anchor: 15 m to go.
        before = RouteArrivalTimeCondition(
            seconds=3.0, anchor="junction:0:entry", value=-5.0, label="before"
        )
        assert before.check(world, 0.0) is not None
        assert before.time_to_arrival == pytest.approx(3.0)

    def test_a_standing_entity_is_not_arriving(self, loaded: None) -> None:
        world = _RouteWorld(self._moving(-30.0, -1.75, 0.0))
        within = RouteArrivalTimeCondition(
            seconds=1000.0, anchor="junction:0:entry", label="within"
        )
        assert within.check(world, 0.0) is None
        assert within.time_to_arrival == math.inf
        beyond = RouteArrivalTimeCondition(
            seconds=1000.0,
            rule=ComparisonRule.GREATER_THAN,
            anchor="junction:0:entry",
            label="beyond",
        )
        assert beyond.check(world, 0.0) is not None

    def test_at_or_past_the_point_it_has_arrived(self, loaded: None) -> None:
        world = _RouteWorld(self._moving(-30.0, -1.75, 0.0))
        past = RouteArrivalTimeCondition(
            seconds=0.0, anchor="junction:0:entry", value=-20.0, label="past"
        )
        assert past.check(world, 0.0) is not None
        assert past.time_to_arrival == 0.0

    def test_an_entity_not_in_the_world_has_no_time(self, loaded: None) -> None:
        condition = RouteArrivalTimeCondition("npc9", seconds=5.0, label="missing")
        assert condition.check(_RouteWorld(), 0.0) is None
        assert condition.time_to_arrival is None

    def test_without_a_route(self) -> None:
        clear_scenario_route()
        with pytest.raises(ValueError, match="has none"):
            RouteArrivalTimeCondition(label="x").check(_RouteWorld(), 0.0)

    @pytest.mark.parametrize("seconds", [-1.0, math.inf, math.nan])
    def test_refuses_seconds_out_of_range(self, seconds: float) -> None:
        with pytest.raises(ValueError, match="seconds must be"):
            RouteArrivalTimeCondition(seconds=seconds, label="x")

    def test_a_bad_anchor_is_refused_up_front(self) -> None:
        with pytest.raises(ValueError, match="not a route anchor"):
            RouteArrivalTimeCondition(anchor="junction:0", label="x")

    def test_against_a_partner_crossing_the_route(self, loaded: None) -> None:
        # The partner stands 4 m off the route's line, abreast of route s 55:
        # the ego (s 40, 5 m/s) is due there in 3 s, the partner at 2 m/s
        # would reach the route in 2 s, so the ego is 1 s after it.
        ego = self._moving(-30.0, -1.75, 5.0)
        npc = _Actor(x=-15.0, y=5.75)
        world = _RouteWorld(ego, npc)
        after = RouteArrivalTimeCondition(
            seconds=1.0, partner="npc1", partner_speed_ms=2.0, label="after"
        )
        result = after.check(world, 0.0)
        assert result is not None and result.passed
        assert after.time_to_arrival == pytest.approx(1.0)
        assert "npc1" in result.message
        sooner = RouteArrivalTimeCondition(
            seconds=0.9, partner="npc1", partner_speed_ms=2.0, label="sooner"
        )
        assert sooner.check(world, 0.0) is None
        # The ego's front 2.5 m ahead of its origin: 0.5 s less.
        front = RouteArrivalTimeCondition(
            seconds=0.5,
            partner="npc1",
            partner_speed_ms=2.0,
            value=-2.5,
            label="front",
        )
        assert front.check(world, 0.0) is not None
        assert front.time_to_arrival == pytest.approx(0.5)

    def test_a_partner_not_in_the_world_gives_no_time(self, loaded: None) -> None:
        world = _RouteWorld(self._moving(-30.0, -1.75, 5.0))
        condition = RouteArrivalTimeCondition(
            seconds=100.0, partner="npc1", partner_speed_ms=2.0, label="x"
        )
        assert condition.check(world, 0.0) is None
        assert condition.time_to_arrival is None

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"partner_speed_ms": 2.0}, "needs a partner"),
            ({"partner": "npc1"}, "positive and finite"),
            ({"partner": "npc1", "partner_speed_ms": 0.0}, "positive and finite"),
            ({"partner": "npc1", "partner_speed_ms": math.inf}, "positive and finite"),
            (
                {"partner": "npc1", "partner_speed_ms": 2.0, "anchor": "end"},
                "no anchor",
            ),
        ],
    )
    def test_refuses_a_partner_half_given(self, kwargs: Any, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            RouteArrivalTimeCondition(label="x", **kwargs)


class TestEarliestArrivalTime:
    """The earliest time to a point speeding up to a top speed."""

    @pytest.mark.parametrize(
        ("distance", "speed", "acceleration", "top", "expected"),
        [
            # Short of the top speed at the point: d = v t + a t² / 2.
            pytest.param(20.0, 5.0, 1.0, 10.0, -5.0 + math.sqrt(65.0), id="below"),
            # 5 s (37.5 m) to reach 10 m/s, then 62.5 m at it.
            pytest.param(100.0, 5.0, 1.0, 10.0, 5.0 + 6.25, id="reaches-top"),
            # Exactly at the top speed as it gets there.
            pytest.param(37.5, 5.0, 1.0, 10.0, 5.0, id="top-at-the-point"),
            # Faster than the top speed: it keeps its own.
            pytest.param(24.0, 12.0, 1.0, 10.0, 2.0, id="faster"),
            pytest.param(20.0, 10.0, 1.0, 10.0, 2.0, id="at-top"),
            # From rest: d = a t² / 2.
            pytest.param(16.0, 0.0, 2.0, 20.0, 4.0, id="from-rest"),
            # From rest past the top speed: 5 s (25 m), then 75 m at 10 m/s.
            pytest.param(100.0, 0.0, 2.0, 10.0, 5.0 + 7.5, id="from-rest-top"),
            pytest.param(0.0, 0.0, 1.0, 10.0, 0.0, id="there"),
            pytest.param(-3.0, 5.0, 1.0, 10.0, 0.0, id="past"),
        ],
    )
    def test_the_closed_form(
        self,
        distance: float,
        speed: float,
        acceleration: float,
        top: float,
        expected: float,
    ) -> None:
        assert earliest_arrival_time(
            distance, speed, acceleration, top
        ) == pytest.approx(expected)

    @pytest.mark.parametrize("speed", [0.0, 1.5, 5.0, 9.9])
    def test_never_later_than_at_the_present_speed(self, speed: float) -> None:
        t = earliest_arrival_time(30.0, speed, 1.0, 10.0)
        assert t <= (30.0 / speed if speed else math.inf)
        # And never sooner than at the top speed throughout.
        assert t >= 30.0 / 10.0


class TestRouteArrivalTimeSpeedingUp:
    """The earliest arrival of an entity speeding up to a top speed."""

    _moving = staticmethod(TestRouteArrivalTime._moving)

    def test_a_slow_ego_is_nearer_in_time(self, loaded: None) -> None:
        # 20 m to go at 5 m/s: 4 s at that speed, -5 + sqrt(65) speeding up
        # at 1 m/s² (short of 10 m/s by the point).
        world = _RouteWorld(self._moving(-30.0, -1.75, 5.0))
        steady = RouteArrivalTimeCondition(
            seconds=3.5, anchor="junction:0:entry", label="steady"
        )
        assert steady.check(world, 0.0) is None
        assert steady.time_to_arrival == pytest.approx(4.0)
        speeding = RouteArrivalTimeCondition(
            seconds=3.5,
            anchor="junction:0:entry",
            acceleration_mps2=1.0,
            max_speed_ms=10.0,
            label="speeding",
        )
        result = speeding.check(world, 0.0)
        assert result is not None and result.passed
        assert speeding.time_to_arrival == pytest.approx(-5.0 + math.sqrt(65.0))
        assert "speeding up at 1 m/s² to 10 m/s" in result.message
        details = speeding.get_details()
        assert (details["acceleration_mps2"], details["max_speed_ms"]) == (1.0, 10.0)

    def test_an_ego_at_its_top_speed_keeps_the_present_speed_time(
        self, loaded: None
    ) -> None:
        for speed in (5.0, 8.0):
            world = _RouteWorld(self._moving(-30.0, -1.75, speed))
            condition = RouteArrivalTimeCondition(
                anchor="junction:0:entry",
                acceleration_mps2=1.0,
                max_speed_ms=5.0,
                label="top",
            )
            condition.check(world, 0.0)
            assert condition.time_to_arrival == pytest.approx(20.0 / speed)

    def test_a_standing_ego_has_its_time_from_rest(self, loaded: None) -> None:
        # 20 m from rest at 2 m/s² (short of 10 m/s): sqrt(20) s, not infinite.
        world = _RouteWorld(self._moving(-30.0, -1.75, 0.0))
        condition = RouteArrivalTimeCondition(
            seconds=5.0,
            anchor="junction:0:entry",
            acceleration_mps2=2.0,
            max_speed_ms=10.0,
            label="rest",
        )
        assert condition.check(world, 0.0) is not None
        assert condition.time_to_arrival == pytest.approx(math.sqrt(20.0))
        sooner = RouteArrivalTimeCondition(
            seconds=4.0,
            anchor="junction:0:entry",
            acceleration_mps2=2.0,
            max_speed_ms=10.0,
            label="sooner",
        )
        assert sooner.check(world, 0.0) is None

    def test_at_or_past_the_point_it_has_arrived(self, loaded: None) -> None:
        world = _RouteWorld(self._moving(-30.0, -1.75, 0.0))
        past = RouteArrivalTimeCondition(
            seconds=0.0,
            anchor="junction:0:entry",
            value=-20.0,
            acceleration_mps2=1.0,
            max_speed_ms=10.0,
            label="past",
        )
        assert past.check(world, 0.0) is not None
        assert past.time_to_arrival == 0.0

    def test_against_a_partner(self, loaded: None) -> None:
        # As TestRouteArrivalTime's partner: 15 m to the partner's crossing at
        # 5 m/s, the partner 2 s from the route.  Speeding up at 1 m/s², the
        # ego could be there in -5 + sqrt(55) s: that less the partner's 2 s.
        world = _RouteWorld(self._moving(-30.0, -1.75, 5.0), _Actor(x=-15.0, y=5.75))
        earliest = -5.0 + math.sqrt(55.0) - 2.0
        gap = RouteArrivalTimeCondition(
            seconds=0.5,
            partner="npc1",
            partner_speed_ms=2.0,
            acceleration_mps2=1.0,
            max_speed_ms=10.0,
            label="gap",
        )
        result = gap.check(world, 0.0)
        assert result is not None and result.passed
        assert gap.time_to_arrival == pytest.approx(earliest)
        tighter = RouteArrivalTimeCondition(
            seconds=0.4,
            partner="npc1",
            partner_speed_ms=2.0,
            acceleration_mps2=1.0,
            max_speed_ms=10.0,
            label="tighter",
        )
        assert tighter.check(world, 0.0) is None

    @pytest.mark.parametrize("speed", [0.0, 2.0, 5.0])
    def test_without_them_the_time_is_the_present_speed_one(
        self, loaded: None, speed: float
    ) -> None:
        world = _RouteWorld(self._moving(-30.0, -1.75, speed))
        plain = RouteArrivalTimeCondition(anchor="junction:0:entry", label="plain")
        none = RouteArrivalTimeCondition(
            anchor="junction:0:entry",
            acceleration_mps2=None,
            max_speed_ms=None,
            label="none",
        )
        plain.check(world, 0.0)
        none.check(world, 0.0)
        assert plain.time_to_arrival == none.time_to_arrival
        assert plain.time_to_arrival == (20.0 / speed if speed else math.inf)
        assert plain.get_details()["acceleration_mps2"] is None

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"acceleration_mps2": 1.0}, "given together"),
            ({"max_speed_ms": 10.0}, "given together"),
            ({"acceleration_mps2": 0.0, "max_speed_ms": 10.0}, "acceleration_mps2"),
            ({"acceleration_mps2": -1.0, "max_speed_ms": 10.0}, "acceleration_mps2"),
            (
                {"acceleration_mps2": math.inf, "max_speed_ms": 10.0},
                "acceleration_mps2",
            ),
            (
                {"acceleration_mps2": math.nan, "max_speed_ms": 10.0},
                "acceleration_mps2",
            ),
            ({"acceleration_mps2": True, "max_speed_ms": 10.0}, "acceleration_mps2"),
            ({"acceleration_mps2": 1.0, "max_speed_ms": 0.0}, "max_speed_ms"),
            ({"acceleration_mps2": 1.0, "max_speed_ms": math.inf}, "max_speed_ms"),
        ],
    )
    def test_refuses_a_bound_half_given_or_out_of_range(
        self, kwargs: Any, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            RouteArrivalTimeCondition(label="x", **kwargs)


class TestTrajectoriesOnTheRoute:
    def test_vertices_placed_against_the_ego(self, loaded: None) -> None:
        path = Trajectory(
            "cut_in",
            [
                TrajectoryVertex(RouteLanePose(ds=10.0, d_lane=-1)),
                TrajectoryVertex(RouteLanePose(ds=30.0)),
                TrajectoryVertex(RouteCrossingPose(approach="left", distance=-5.0)),
            ],
        )
        assert path.is_relative
        ego = CarlaWorldPose(-30.0, 1.75, 0.0, 0.0)
        resolved = resolve_trajectory(path, reference=lambda ref: ego)
        assert (resolved.xs[0], resolved.ys[0]) == pytest.approx((-20.0, 5.25))
        assert (resolved.xs[1], resolved.ys[1]) == pytest.approx((0.0, 1.75))
        assert (resolved.xs[2], resolved.ys[2]) == pytest.approx((-1.75, -15.0))

    def test_a_stretch_follows_a_curved_lane(self, loaded: None) -> None:
        # From 10 m before the route's end (x = 50, on E_OUT1) to 30 m past
        # it, round E_OUT2's 45 deg arc (centre (60, 40), radius 41.75 in
        # the map frame; CARLA's y is flipped): every point between is on
        # the arc or the straight before it, none on the chord.
        path = Trajectory(
            "curve",
            [
                TrajectoryVertex(RouteLanePose(ds=-10.0, anchor="end")),
                TrajectoryVertex(RouteLanePose(ds=30.0, anchor="end", offset=1.0)),
            ],
        )
        resolved = resolve_trajectory(path)
        assert len(resolved.xs) == 2 + 19  # every 2 m of the 40 m between
        assert (resolved.xs[0], resolved.ys[0]) == pytest.approx((50.0, 1.75))
        for k in range(1, len(resolved.xs) - 1):
            x, y = resolved.xs[k], -resolved.ys[k]
            share = (2.0 * k) / 40.0
            t = 1.0 * share  # the offset moves evenly to the last vertex's
            if x <= 60.0:
                assert y == pytest.approx(-1.75 + t, abs=1e-6)
            else:
                assert math.hypot(x - 60.0, y - 40.0) == pytest.approx(
                    41.75 - t, abs=0.05
                )
        # The chord from the first vertex to the last would be 1.5 m and
        # more inside the arc half way.
        x, y = resolved.xs[-1], -resolved.ys[-1]
        assert math.hypot(x - 60.0, y - 40.0) == pytest.approx(40.75, abs=0.05)

    def test_a_turn_through_the_junction_follows_its_lanelet(
        self, loaded: None
    ) -> None:
        # From the S road (approach right) left onto the W road: J(S->W).
        path = Trajectory(
            "turn",
            [
                TrajectoryVertex(
                    RouteCrossingPose(approach="right", turn="left", distance=-10.0)
                ),
                TrajectoryVertex(
                    RouteCrossingPose(approach="right", turn="left", distance=40.0)
                ),
            ],
        )
        resolved = resolve_trajectory(path)
        layer = rm.crossroads().laneletLayer
        turn = [(p.x, p.y) for p in layer[rm.J[("S", "W")]].centerline]
        inside = 0
        for k in range(1, len(resolved.xs) - 1):
            x, y = resolved.xs[k], -resolved.ys[k]
            if -10.0 < x < 10.0 and -10.0 < y < 10.0:
                inside += 1
                gap = min(_segment_gap(x, y, a, b) for a, b in zip(turn, turn[1:]))
                assert gap < 0.05
        assert inside >= 5

    def test_a_trajectory_with_waypoint_conditions_keeps_its_vertices(
        self, loaded: None
    ) -> None:
        from autoware_carla_scenario.conditions import TrajectoryTimeCondition

        path = Trajectory(
            "timed",
            [
                TrajectoryVertex(
                    RouteLanePose(ds=-10.0, anchor="end"),
                    advance=TrajectoryTimeCondition(0.0),
                ),
                TrajectoryVertex(
                    RouteLanePose(ds=30.0, anchor="end"),
                    advance=TrajectoryTimeCondition(4.0),
                ),
            ],
        )
        assert len(resolve_trajectory(path).xs) == 2

    def test_a_vertex_the_map_cannot_give_names_itself(self, loaded: None) -> None:
        path = Trajectory(
            "p",
            [
                TrajectoryVertex(RouteLanePose(anchor="start")),
                TrajectoryVertex(RouteOppositePose(lane=3, anchor="start")),
            ],
        )
        with pytest.raises(ValueError, match="vertex 1: .*no lane 3"):
            resolve_trajectory(path, reference=lambda ref: CarlaWorldPose(0, 0, 0, 0))


class TestTheWrittenVerticesOfALaneFollowingPath:
    """A path between route poses on lanes holds the points that follow the
    lanes between its vertices, yet is indexed by its vertices as written
    (#2860): from 10 m to 40 m into the route, on W_IN1 then W_IN2."""

    @staticmethod
    def _path(second: float = 40.0) -> Trajectory:
        return Trajectory(
            "route",
            [
                TrajectoryVertex(RouteLanePose(ds=10.0, anchor="start")),
                TrajectoryVertex(RouteLanePose(ds=second, anchor="start")),
            ],
        )

    def test_the_written_vertices_are_found_among_the_points(
        self, loaded: None
    ) -> None:
        resolved = resolve_trajectory(self._path())
        assert len(resolved.xs) == 2 + 14  # every 2 m of the 30 m between
        assert resolved.vertex_points == [0, 15]
        assert resolved.vertex_distance(0) == pytest.approx(0.0)
        assert resolved.vertex_distance(1) == pytest.approx(30.0)
        assert resolved.point_distance(1) == pytest.approx(2.0)
        end = resolved.at_vertex(1)
        assert (end.x, end.y) == pytest.approx((-30.0, 1.75))
        assert resolved.at_vertex(-1) == resolved.at_vertex(1)

    def test_the_driver_is_sent_to_the_written_goal(self, loaded: None) -> None:
        action = RoutingAction("npc", trajectory=self._path())
        action._resolved = resolve_trajectory(self._path())
        stops = action._stops(False)
        assert stops[-1] == _approx_pose(rm.W_IN2, 30.0)
        assert action._stop_vertices == [0, 1]
        ((_, x0, y0), (_, x1, y1)) = action._mark_points
        assert (x0, y0, x1, y1) == pytest.approx((-60.0, 1.75, -30.0, 1.75))

    def test_the_pace_marks_are_at_the_written_vertices(self, loaded: None) -> None:
        action = RoutingAction("npc", trajectory=self._path(), mode=RoutingMode.FOLLOW)
        action._resolved = resolve_trajectory(self._path())
        action._begun = True
        action._observe_run()  # no actor: the marks are laid out all the same
        assert action._pacer is not None
        marks = action._pacer._marks
        assert [mark.vertex for mark in marks] == [0, 1]
        assert [mark.distance for mark in marks] == pytest.approx([0.0, 30.0])

    def test_a_walk_as_written_goes_to_the_written_vertices(self, loaded: None) -> None:
        # 6 m apart: near enough to walk as written, with two points between.
        path = self._path(16.0)
        action = RoutingAction("npc", trajectory=path)
        action._resolved = resolve_trajectory(path)
        assert len(action._resolved.xs) == 4
        action._start_pose = CarlaWorldPose(-60.0, 1.75, 0.0, 0.0)
        action._stops(True)
        track = action._walked_track()
        assert track is not None
        assert (track.xs[-1], track.ys[-1]) == pytest.approx((-54.0, 1.75))
        assert track.length == pytest.approx(6.0)


class TestSpawnThenRoute:
    """A hidden entity is brought in by a SpawnAction, then routed from where
    it stands (RoutingAction does no appearing of its own)."""

    @staticmethod
    def _path() -> Trajectory:
        return Trajectory(
            "enter",
            [
                TrajectoryVertex(RouteLanePose(ds=-40.0, anchor="junction:0:entry")),
                TrajectoryVertex(
                    RouteLanePose(ds=-20.0, anchor="junction:0:entry"),
                    RouteProgressCondition(value=30.0, label="ego_at_30"),
                ),
                TrajectoryVertex(RouteLanePose(ds=10.0, anchor="junction:0:entry")),
            ],
        )

    def test_a_vehicle_spawns_moving_then_follows(self, loaded: None) -> None:
        from autoware_carla_scenario.actions import SpawnAction

        actor = _Actor(x=0.0, y=0.0)
        actor.z = -500.0
        actor.physics = False
        entity = _Entity(actor)
        register_entity("npc1", entity)
        ego = _Ego(-60.0, -1.75)  # route s 10
        try:
            world = _RouteWorld(ego, actor)
            spawn = SpawnAction(
                "npc1",
                position=RouteLanePose(ds=-40.0, anchor="junction:0:entry"),
                speed=5.0,
            )
            spawn.tick(world, 0.0)
            assert actor.physics is True
            # The first vertex: 40 m before the junction, x = -50, facing East.
            assert (actor.x, actor.y) == pytest.approx((-50.0, 1.75))
            assert actor.yaw == pytest.approx(0.0)
            assert actor.speed == pytest.approx(5.0)
            action = _route("npc1", self._path(), mode=RoutingMode.FOLLOW, speed=5.0)
            # It drives to the second vertex and waits for the ego there.
            elapsed = 0.05
            for _ in range(200):
                action.tick(world, elapsed)
                actor.step(0.05, driven=True)
                elapsed += 0.05
            assert action.held_vertex == 1
            assert actor.x == pytest.approx(-30.0, abs=1.5)
            ego.move(-40.0, -1.75)  # route s 30: the vertex is departed
            for _ in range(200):
                action.tick(world, elapsed)
                actor.step(0.05, driven=True)
                elapsed += 0.05
            assert action.held_vertex is None
            assert actor.x > -5.0
        finally:
            unregister_entity("npc1")

    def test_a_walker_spawns_walking(self, loaded: None) -> None:
        from autoware_carla_scenario.actions import SpawnAction

        walker = _Actor(type_id="walker.pedestrian.0015")
        walker.physics = False
        register_entity("walker1", _Entity(walker))
        try:
            spawn = SpawnAction(
                "walker1",
                position=RouteCrosswalkPose(leg="exit", side="right"),
                speed=1.2,
            )
            spawn.tick(_RouteWorld(walker), 0.0)
            assert walker.physics is True
            # The E crosswalk's end on the ego's right, raised by half a height.
            assert (walker.x, walker.y, walker.z) == pytest.approx((15.0, 7.0, 0.9))
            assert walker.walker_controls and walker.walker_controls[0].speed > 0.0
        finally:
            unregister_entity("walker1")


def test_the_simulated_vehicle_helpers_are_shared() -> None:
    """The action tests above drive the same fake as test_routing_trajectory_action."""
    assert callable(_run)


# ---------------------------------------------------------------------------
# Review fixes
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def staggered() -> tuple[Any, Any, RouteFrame]:
    """One lanelet eastbound x 0..100, the other way split at x 120 and 40."""
    builder = rm._Builder()
    half = rm._HALF
    builder.lanelet(1, rm._line((0.0, -half), (100.0, -half)))
    builder.lanelet(2, rm._line((100.0, -half), (200.0, -half)))
    builder.lanelet(11, rm._line((200.0, half), (120.0, half)))
    builder.lanelet(12, rm._line((120.0, half), (40.0, half)))
    builder.lanelet(13, rm._line((40.0, half), (-60.0, half)))
    lanelet_map = builder.map
    graph = rm.routing_graph(lanelet_map)
    (match,) = find_route_matches(
        parse_route_search({"segments": [{"kind": "lane", "opposite_lane": "yes"}]}),
        lanelet_map,
        graph,
    )
    return lanelet_map, graph, RouteFrame(match, lanelet_map, graph)


class TestOppositeLaneletsSplitElsewhere:
    @pytest.mark.parametrize(
        ("ds", "lanelet_id", "s"),
        [(10.0, 13, 30.0), (50.0, 12, 70.0), (150.0, 11, 50.0)],
    )
    def test_the_opposite_pose_is_abreast(
        self,
        staggered: tuple[Any, Any, RouteFrame],
        ds: float,
        lanelet_id: int,
        s: float,
    ) -> None:
        pose = resolve_route_pose(
            RouteOppositePose(ds=ds, anchor="start"), staggered[2]
        )
        assert pose == _approx_pose(lanelet_id, s)

    def test_the_roadside_is_abreast(
        self, staggered: tuple[Any, Any, RouteFrame]
    ) -> None:
        pose = resolve_route_pose(
            RouteRoadsidePose(ds=10.0, side="left", kerb_distance=1.0, anchor="start"),
            staggered[2],
        )
        assert (pose.x, pose.y) == pytest.approx((10.0, 4.5))  # type: ignore[union-attr]


class TestProgressIsNotStale:
    def test_a_teleported_entity_is_found_at_once(self, loaded: None) -> None:
        ego = _Ego(-60.0, -1.75)  # route s 10
        world = _RouteWorld(ego)
        condition = RouteProgressCondition(value=1000.0, label="far")
        condition.check(world, 0.0)
        assert condition.progress == pytest.approx(10.0)
        ego.move(50.0, -1.75)  # route s 120, in one tick
        condition.check(world, 0.1)
        assert condition.progress == pytest.approx(120.0)

    def test_a_hidden_entity_has_no_progress(self, loaded: None) -> None:
        npc = _Actor(x=50.0, y=1.75)  # route s 120 ...
        world = _RouteWorld(npc)
        condition = RouteProgressCondition("npc1", value=0.0, label="npc")
        assert condition.check(world, 0.0) is not None
        npc.z = -500.0  # ... parked under the map
        assert condition.check(world, 0.1) is None
        assert condition.progress is None


def test_a_windowed_projection_answers_as_a_scan_of_every_segment(
    frame: RouteFrame,
) -> None:
    """The window is found by bisection rather than by testing each segment;
    the answer is the one a test of each segment gives."""
    import math
    import random

    from autoware_carla_scenario.route.frame import PROJECT_WINDOW_M

    def scanned(x: float, y: float, near: float) -> tuple[float, float]:
        best = (math.inf, 0.0)
        arc, xs, ys = frame._arc, frame._xs, frame._ys
        for i in range(len(arc) - 1):
            if arc[i + 1] < near - PROJECT_WINDOW_M or arc[i] > near + PROJECT_WINDOW_M:
                continue
            dx, dy = xs[i + 1] - xs[i], ys[i + 1] - ys[i]
            squared = dx * dx + dy * dy
            f = (
                0.0
                if squared < 1e-12
                else ((x - xs[i]) * dx + (y - ys[i]) * dy) / squared
            )
            f = min(max(f, 0.0), 1.0)
            gap = math.hypot(xs[i] + f * dx - x, ys[i] + f * dy - y)
            if gap < best[0]:
                best = (gap, arc[i] + f * (arc[i + 1] - arc[i]))
        return best

    rng = random.Random(11)
    nears = [*frame._arc, -100.0, frame.length + 100.0]
    nears += [a + PROJECT_WINDOW_M for a in frame._arc]
    for near in nears:
        x = rng.uniform(min(frame._xs) - 20.0, max(frame._xs) + 20.0)
        y = rng.uniform(min(frame._ys) - 20.0, max(frame._ys) + 20.0)
        window = (near - PROJECT_WINDOW_M, near + PROJECT_WINDOW_M)
        assert frame._nearest(x, y, window) == scanned(x, y, near), near


class TestReference:
    """RouteFrame.reference: the reference line's point, without the lanelets."""

    def test_it_agrees_with_point(self, frame: RouteFrame) -> None:
        for s in (0.0, 3.3, frame.length / 2, frame.length):
            x, y, heading = frame.reference(s)
            px, py, pheading = frame.point(s)
            assert (x, y) == pytest.approx((px, py), abs=1e-6)
            assert math.cos(heading - pheading) == pytest.approx(1.0, abs=1e-6)

    def test_it_follows_a_turn(self, road: tuple[Any, Any]) -> None:
        turning = _one_way(road)
        for s in (1.0, turning.length / 2, turning.length - 1.0):
            x, y, _ = turning.reference(s)
            px, py, _ = turning.point(s)
            assert math.hypot(x - px, y - py) < 0.05


class TestLanePlace:
    """route.active.lane_place: the lane a spawn shifts along (#2151)."""

    def test_a_lanelet2_pose_is_its_own_place(self) -> None:
        from autoware_carla_scenario.route.active import lane_place

        given = Lanelet2Pose(rm.W_IN2, 3.0)
        assert lane_place(given) is given

    @pytest.mark.parametrize(
        "position",
        [
            RouteLanePose(ds=-15.0, anchor="junction:0:entry"),
            RouteOppositePose(ds=0.0, anchor="start"),
            RouteCrossingPose(junction=0, approach="left", distance=-20.0),
        ],
    )
    def test_a_route_pose_on_a_lane_is_where_the_route_places_it(
        self, loaded: None, position: Any
    ) -> None:
        from autoware_carla_scenario.route.active import (
            lane_place,
            scenario_route_frame,
        )

        placed = lane_place(position)
        assert isinstance(placed, Lanelet2Pose)
        assert placed == resolve_route_pose(position, scenario_route_frame())

    @pytest.mark.parametrize(
        "position",
        [
            RouteLanePose(ds=1.0),  # counted from the ego: no ego here
            RouteLanePose(anchor="junction:1:entry"),  # a junction it lacks
            RouteCrosswalkPose(junction=0),  # on no lane
            CarlaWorldPose(0.0, 0.0, 0.0),
        ],
    )
    def test_anything_else_has_no_lane_place(self, loaded: None, position: Any) -> None:
        from autoware_carla_scenario.route.active import lane_place

        assert lane_place(position) is None

    def test_without_a_route_there_is_none(self) -> None:
        from autoware_carla_scenario.route.active import lane_place

        clear_scenario_route()
        assert lane_place(RouteLanePose(anchor="start")) is None


# ---------------------------------------------------------------------------
# Anchors placed on the map: where a path crosses the route, the centre
# ---------------------------------------------------------------------------

_LEFT = {
    "segments": [
        {"kind": "lane", "length": {"max": 60}},
        {"kind": "junction", "turn": "left"},
        {"kind": "lane", "length": {"max": 50}},
    ]
}


def _left_turn(road: tuple[Any, Any]) -> RouteFrame:
    """The W approach turning left (``W_IN1 W_IN2 J(W->N) N_OUT``)."""
    (match,) = [
        m
        for m in find_route_matches(parse_route_search(_LEFT), *road)
        if m.lanelet_ids[0] == rm.W_IN1
    ]
    return RouteFrame(match, *road)


def _crossing_y(points: list[tuple[float, float]], y: float) -> tuple[float, float]:
    """``(distance along points, x)`` where the polyline *points* reaches *y*."""
    travelled = 0.0
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        span = math.hypot(x1 - x0, y1 - y0)
        if (y0 - y) * (y1 - y) <= 0.0 and y1 != y0:
            f = (y - y0) / (y1 - y0)
            return travelled + f * span, x0 + f * (x1 - x0)
        travelled += span
    raise AssertionError("no crossing")


class TestMapAnchors:
    @pytest.mark.parametrize(
        ("anchor", "s"),
        [
            # The N road's straight path (x = -1.75) and the S road's
            # (x = +1.75) cross the route (entering the junction at s 60,
            # x = -10); any turn from the left: the one crossing first.
            ("cross:0:left:straight", 70.0 - 1.75),
            ("cross:0:right:straight", 70.0 + 1.75),
            ("cross:0:left", 70.0 - 1.75),
            ("cross:0:left:any", 70.0 - 1.75),
            # The junction box is symmetric about the origin: route s 70.
            ("junction:0:centre", 70.0),
            ("junction:0:entry", 60.0),
            # The W approach's light, its line 2 m before the junction.
            ("junction:0:stop", 58.0),
        ],
    )
    def test_on_the_straight_route(
        self, frame: RouteFrame, anchor: str, s: float
    ) -> None:
        assert route_anchor_s(frame, anchor) == pytest.approx(s, abs=1e-6)
        # Kept once found.
        if anchor_needs_map(anchor):
            assert frame.anchors[anchor] == pytest.approx(s, abs=1e-6)

    @pytest.mark.parametrize(
        ("stop_x", "s"),
        [(-12.0, 58.0), (-10.0, 60.0), (-5.0, 65.0), (-1.0, None)],
    )
    def test_the_stop_line_going_in_is_where_the_map_paints_it(
        self, stop_x: float, s: float | None
    ) -> None:
        """``junction:K:stop`` is where the route crosses the line a lane
        segment ending at the junction reads (the W light's, its line at
        x = *stop_x*; the junction starts at x = -10, route s 60): before
        the junction's start, or on its lanelet ahead of the first conflict
        (x = -1.75) however far in -- where the vehicle stops, which
        ``junction:K:entry`` is not.  Past the conflict it is the junction's
        own line, and the route stops at none going in."""
        lanelet_map = rm.crossroads(junction_stop_x=stop_x)
        road = (lanelet_map, rm.routing_graph(lanelet_map))
        # Lit or not: past the conflict the light lights no way in.
        search = {
            "segments": [
                {"kind": "lane", "length": {"max": 60}},
                {"kind": "junction", "turn": "straight"},
                {"kind": "lane", "length": {"max": 50}},
            ]
        }
        (match,) = [
            m
            for m in find_route_matches(parse_route_search(search), *road)
            if rm.J[("W", "E")] in m.lanelet_ids
        ]
        frame = RouteFrame(match, *road)
        assert route_anchor_s(frame, "junction:0:entry") == pytest.approx(60.0)
        if s is None:
            with pytest.raises(ValueError, match="no stop line"):
                route_anchor_s(frame, "junction:0:stop")
        else:
            assert route_anchor_s(frame, "junction:0:stop") == pytest.approx(
                s, abs=1e-6
            )

    def test_the_centre_of_a_symmetric_crossroads(self, frame: RouteFrame) -> None:
        assert junction_centre(frame, 0) == pytest.approx((0.0, 0.0), abs=1e-6)

    def test_a_left_turn_crossing_the_opposite_straight(
        self, road: tuple[Any, Any]
    ) -> None:
        # The route turns left on J(W->N), crossing the E road's straight
        # path westbound at y = +1.75.
        turning = _left_turn(road)
        lanelet_map, _graph = road
        bend = [
            (float(p.x), float(p.y))
            for p in lanelet_map.laneletLayer[rm.J[("W", "N")]].centerline
        ]
        along, x = _crossing_y(bend, 1.75)
        assert route_anchor_s(turning, "cross:0:opposite:straight") == pytest.approx(
            60.0 + along, abs=1e-6
        )
        # The crossing pose from there is on the route's path.
        pose = resolve_route_pose(
            RouteCrossingPose(approach="opposite", turn="straight", origin="cross"),
            turning,
        )
        assert pose == _approx_pose(rm.J[("E", "W")], 10.0 - x)

    @pytest.mark.parametrize(
        ("origin", "distance", "s"),
        [
            ("entry", 0.0, 0.0),
            # The N straight path enters at y = 10 and crosses the route at
            # y = -1.75, passing nearest the centre at y = 0.
            ("cross", 0.0, 11.75),
            ("cross", -5.0, 6.75),
            ("centre", 0.0, 10.0),
            ("centre", 2.0, 12.0),
        ],
    )
    def test_a_crossing_pose_counted_from_its_origin(
        self, frame: RouteFrame, origin: str, distance: float, s: float
    ) -> None:
        pose = resolve_route_pose(
            RouteCrossingPose(
                approach="left", turn="straight", distance=distance, origin=origin
            ),
            frame,
        )
        assert pose == _approx_pose(rm.J[("N", "S")], s)

    def test_before_the_junction_from_where_it_crosses(self, frame: RouteFrame) -> None:
        # 20 m before the crossing: 8.25 m up the N road from its junction
        # end, back on N_IN (100 m long, ending at y = 10).
        pose = resolve_route_pose(
            RouteCrossingPose(
                approach="left", turn="straight", distance=-20.0, origin="cross"
            ),
            frame,
        )
        assert pose == _approx_pose(rm.N_IN, 100.0 - 8.25)

    def test_what_the_map_cannot_give(self, frame: RouteFrame) -> None:
        with pytest.raises(ValueError, match="no junction 1"):
            route_anchor_s(frame, "cross:1:left")
        with pytest.raises(ValueError, match="no lanelet entering it from the same"):
            route_anchor_s(frame, "cross:0:same:straight")
        assert frame.crossing_with([(500.0, 500.0), (600.0, 500.0)]) is None
        with pytest.raises(ValueError, match="origin"):
            RouteCrossingPose(origin="middle")

    def test_progress_from_a_crossing(self, loaded: None) -> None:
        from autoware_carla_scenario.route.active import scenario_anchor_s

        assert scenario_anchor_s("cross:0:right:straight") == pytest.approx(71.75)
        assert scenario_anchor_s("junction:0:exit") == pytest.approx(80.0)

    def test_the_text_form(self) -> None:
        from autoware_carla_scenario.trajectory.authoring import (
            format_route_vertices,
            parse_route_vertices,
        )

        text = (
            "crossing junction=0 approach=left distance=-2 turn=straight origin=cross"
        )
        (row,) = parse_route_vertices(text)
        assert row["origin"] == "cross"
        assert format_route_vertices([row]) == text
        (plain,) = parse_route_vertices("crossing junction=0 approach=left")
        assert plain["origin"] == "entry"
        assert "origin" not in format_route_vertices([plain])
        with pytest.raises(ValueError, match="origin"):
            parse_route_vertices("crossing junction=0 approach=left origin=middle")
        (out,) = parse_route_vertices("crossing junction=0 approach=left private=yes")
        assert out["private"] == "yes"
        assert format_route_vertices([out]).endswith("private=yes")
        with pytest.raises(ValueError, match="private"):
            parse_route_vertices("crossing junction=0 approach=left private=maybe")

    def test_a_route_back_through_the_same_junction(self) -> None:
        # A loop road from the end of S_OUT (southbound) back to the start of
        # W_IN1 (eastbound): the route turns right into the S road, loops and
        # comes back through the same crossroads straight on.  Each junction's
        # anchors are on its own pass, not the other one.
        lanelet_map = rm.crossroads(side_turn=True)
        half = rm._HALF
        builder = rm._Builder()
        builder.map = lanelet_map
        for lanelet in lanelet_map.laneletLayer:
            for bound in (lanelet.leftBound, lanelet.rightBound):
                for p in bound:
                    builder._points[(round(p.x * 100), round(p.y * 100))] = p
        builder._next = iter(range(5_000_000, 6_000_000))
        loop = rm._bezier((-half, -110.0), -math.pi / 2, (-110.0, -half), 0.0, n=24)
        builder.lanelet(801, loop, ends=(-math.pi / 2, 0.0))
        graph = rm.routing_graph(lanelet_map)
        spec = parse_route_search(
            {
                "segments": [
                    {"kind": "lane", "length": {"max": 30}},
                    {"kind": "junction", "turn": "right"},
                    {"kind": "lane", "length": {"max": 1000}},
                    {"kind": "junction", "turn": "straight"},
                    {"kind": "lane", "length": {"max": 30}},
                ]
            }
        )
        match = next(
            m
            for m in find_route_matches(spec, lanelet_map, graph)
            if rm.SIDE_RIGHT in m.lanelet_ids and 801 in m.lanelet_ids
        )
        frame = RouteFrame(match, lanelet_map, graph)
        for k in (0, 1):
            segment = match.junction(k)
            centre = route_anchor_s(frame, f"junction:{k}:centre")
            assert segment.start <= centre <= segment.end
        segment = match.junction(1)
        crossing = route_anchor_s(frame, "cross:1:left")
        assert segment.start <= crossing <= segment.end
        # The crossing pose stands on the route where it crosses, this pass.
        pose = resolve_route_pose(
            RouteCrossingPose(junction=1, approach="left", origin="cross"), frame
        )
        assert isinstance(pose, Lanelet2Pose)
        points = [
            (float(p.x), float(p.y))
            for p in lanelet_map.laneletLayer[pose.lanelet_id].centerline
        ]
        x, y, _heading = frame.reference(crossing)
        assert _point_at(points, pose.s) == pytest.approx((x, y), abs=1e-6)


def test_the_ego_s_stops_are_known_until_the_route_is_cleared() -> None:
    """``route.ego_stops`` (#3528): a goal at one of them is a place to stop,
    which a driver shown the road ahead is shown it ending at."""
    from autoware_carla_scenario.coordinate import Lanelet2Pose
    from autoware_carla_scenario.route.active import (
        clear_scenario_route,
        is_ego_stop,
        set_ego_stops,
    )

    set_ego_stops([Lanelet2Pose(lanelet_id=7, s=12.0)])
    try:
        assert is_ego_stop(Lanelet2Pose(lanelet_id=7, s=12.2))
        assert not is_ego_stop(Lanelet2Pose(lanelet_id=7, s=20.0))
        assert not is_ego_stop(Lanelet2Pose(lanelet_id=8, s=12.0))
    finally:
        clear_scenario_route()
    assert not is_ego_stop(Lanelet2Pose(lanelet_id=7, s=12.0))


class TestALaneThatMergesIntoTheRoute:
    """#4272: a spawn beside the route whose own lane runs into the route's
    asks for a lane change there is none of."""

    @staticmethod
    def _frame(path: Optional[list[int]], junctions: set[int]) -> Any:
        from types import SimpleNamespace

        lanelets = {i: SimpleNamespace(id=i) for i in [*(path or []), 1, 2, 3, 11]}
        graph = SimpleNamespace(
            shortestPath=lambda a, b, withLaneChanges=True: (
                None if path is None else [lanelets[i] for i in path]
            )
        )
        return SimpleNamespace(
            map=SimpleNamespace(laneletLayer=lanelets),
            graph=graph,
            match=SimpleNamespace(lanelet_ids=(1, 2, 3)),
            features=SimpleNamespace(is_junction=lambda ll: int(ll.id) in junctions),
        )

    def test_a_lane_that_runs_into_the_route_merges(self) -> None:
        from autoware_carla_scenario.route.frame import _merges_into_the_route

        assert _merges_into_the_route(
            self._frame([11, 12, 2, 3], set()), (11, 0.0), (3, 0.0)
        )

    def test_a_way_round_the_block_is_not_a_merge(self) -> None:
        from autoware_carla_scenario.route.frame import _merges_into_the_route

        frame = self._frame([11, 20, 21, 2, 3], {20})
        assert not _merges_into_the_route(frame, (11, 0.0), (3, 0.0))

    def test_no_way_without_a_lane_change_is_not_a_merge(self) -> None:
        from autoware_carla_scenario.route.frame import _merges_into_the_route

        assert not _merges_into_the_route(self._frame(None, set()), (11, 0.0), (3, 0.0))


class TestMidBlockCrosswalk:
    """A crosswalk across a lane segment, away from the junctions it meets
    (a lane segment's ``crosswalk``): ``crosswalk segment=K`` places on it,
    ``segment:K:crosswalk`` measures from it."""

    @pytest.fixture
    def mid(self) -> RouteFrame:
        # The W road's crosswalk at x = -40; the route starts at x = -70.
        lanelet_map = rm.crossroads(mid_crosswalk_x=-40.0)
        road = (lanelet_map, rm.routing_graph(lanelet_map))
        search = {
            "segments": [
                {"kind": "lane", "length": {"max": 60}, "crosswalk": "yes"},
                {"kind": "junction", "turn": "straight", "traffic_light": "yes"},
                {"kind": "lane", "length": {"max": 50}},
            ]
        }
        (match,) = find_route_matches(parse_route_search(search), *road)
        return RouteFrame(match, *road)

    def test_the_anchor_is_where_the_route_crosses_it(self, mid: RouteFrame) -> None:
        assert route_anchor_s(mid, "segment:0:crosswalk") == pytest.approx(30.0)
        assert anchor_needs_map("segment:0:crosswalk")

    def test_a_pose_on_it_reads_the_kerb_on_the_route_s_lane(
        self, mid: RouteFrame
    ) -> None:
        pose = resolve_route_pose(
            RouteCrosswalkPose(segment=0, side="right", along=-1.5, yaw=0.0), mid
        )
        assert isinstance(pose, MapPose)
        assert (pose.x, pose.y) == pytest.approx((-40.0, -8.5))
        assert pose.yaw == pytest.approx(math.pi / 2)

    def test_a_leg_s_crosswalk_is_not_the_lane_s(self, frame: RouteFrame) -> None:
        """The W leg's crosswalk (x = -15) is 5 m before the junction: it
        crosses the junction's leg, not the lane segment."""
        assert frame.lane_crosswalks(0) == []
        with pytest.raises(ValueError, match="no crosswalk crosses lane segment 0"):
            route_anchor_s(frame, "segment:0:crosswalk")
        with pytest.raises(ValueError, match="no lane segment 1"):
            frame.lane_crosswalks(1)
