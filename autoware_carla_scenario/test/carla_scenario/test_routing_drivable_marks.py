"""RoutingAction's ``_drivable``: a waypoint left out as on no lane route
takes its time and condition with it (#2532).

On a fake routing graph: lanelet 99 is reachable from nowhere, so the
waypoint placed on it is left out, and its gate must not reach the pacer.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional
from unittest import mock

import pytest

import autoware_carla_scenario.coordinate.map_manager as map_manager
import autoware_carla_scenario.trajectory.relative_lane as relative_lane
from autoware_carla_scenario.actions.routing import RoutingAction, RoutingMode
from autoware_carla_scenario.conditions.always_true import AlwaysTrueCondition
from autoware_carla_scenario.coordinate.poses import CarlaWorldPose, Lanelet2Pose
from autoware_carla_scenario.trajectory.model import (
    ResolvedTrajectory,
    Trajectory,
    TrajectoryVertex,
)

_UNREACHABLE = 99


class _Graph:
    def shortestPath(self, start: Any, goal: Any) -> Optional[object]:  # noqa: N802
        return None if goal == _UNREACHABLE else object()


class _Layer(dict):  # type: ignore[type-arg]
    def __getitem__(self, key: Any) -> Any:
        return key


def _action() -> RoutingAction:
    trajectory = Trajectory(
        "t",
        [
            TrajectoryVertex(CarlaWorldPose(0.0, 0.0, 0.0, yaw=0.0)),
            TrajectoryVertex(
                CarlaWorldPose(10.0, 0.0, 0.0, yaw=0.0), AlwaysTrueCondition()
            ),
            TrajectoryVertex(CarlaWorldPose(20.0, 0.0, 0.0, yaw=0.0)),
        ],
    )
    action = RoutingAction("npc1", trajectory=trajectory, mode=RoutingMode.DRIVER)
    action._start_pose = CarlaWorldPose(0.0, 0.0, 0.0, yaw=0.0)
    return action


def _drivable(action: RoutingAction, stops: list[Lanelet2Pose]) -> list[Lanelet2Pose]:
    fake = SimpleNamespace(
        lanelet_map=SimpleNamespace(laneletLayer=_Layer()), routing_graph=_Graph()
    )
    with (
        mock.patch.object(map_manager.MapManager, "get_instance", return_value=fake),
        mock.patch.object(
            relative_lane,
            "reference_lane_pose_of",
            return_value=Lanelet2Pose(lanelet_id=1, s=0.0),
        ),
    ):
        return action._drivable(stops)


def _pace(action: RoutingAction) -> list[tuple[int, float, bool]]:
    path = ResolvedTrajectory([0.0, 20.0], [0.0, 0.0], [0.0, 0.0], [None, None])
    actor: Any = SimpleNamespace(get_velocity=lambda: SimpleNamespace(x=0.0, y=0.0))
    action._start_pacing(path, actor, 1.0)
    assert action._pacer is not None
    return [(m.vertex, m.distance, m.gate is not None) for m in action._pacer.marks]


def test_a_waypoint_left_out_is_not_paced_to_nor_waited_at() -> None:
    action = _action()
    action._mark_points = [(1, 10.0, 0.0), (2, 20.0, 0.0)]
    action._stop_vertices = [1, 2]
    stops = [
        Lanelet2Pose(lanelet_id=_UNREACHABLE, s=5.0),
        Lanelet2Pose(lanelet_id=1, s=20.0),
    ]
    kept = _drivable(action, stops)
    assert [(s.lanelet_id, s.s) for s in kept] == [(1, 20.0)]
    assert action._stop_vertices == [2]
    assert action._mark_points == [(2, 20.0, 0.0)]
    # The gated vertex 1 is gone: nothing waits for its condition.
    assert _pace(action) == [(2, 20.0, False)]
    pacer = action._pacer
    assert pacer is not None
    # Nor is an arrival logged for it, even with its condition held.
    pacer.note_open(1, 1.0)
    pacer.observe(20.0, 3.0)
    assert pacer.take_arrivals() == []


def test_a_lanelet2_waypoint_left_out_leaves_the_lane_marks_too() -> None:
    action = _action()
    unreachable = Lanelet2Pose(lanelet_id=_UNREACHABLE, s=5.0)
    goal = Lanelet2Pose(lanelet_id=1, s=20.0)
    action._mark_lanes = [(1, unreachable), (2, goal)]
    action._stop_vertices = [1, 2]
    _drivable(action, [unreachable, goal])
    assert action._mark_lanes == [(2, goal)]


def test_every_waypoint_reachable_keeps_every_mark() -> None:
    action = _action()
    action._mark_points = [(1, 10.0, 0.0), (2, 20.0, 0.0)]
    action._stop_vertices = [1, 2]
    stops = [Lanelet2Pose(lanelet_id=1, s=10.0), Lanelet2Pose(lanelet_id=1, s=20.0)]
    assert _drivable(action, stops) == stops
    assert action._stop_vertices == [1, 2]
    assert _pace(action) == [(1, 10.0, True), (2, 20.0, False)]


# ---------------------------------------------------------------------------
# Behind the stop before, on a lane beside it (#2807)
# ---------------------------------------------------------------------------

_DATA = Path(__file__).resolve().parents[3] / "data"


@pytest.fixture(scope="module")
def nishishinjuku() -> tuple[Any, Any]:
    from autoware_carla_scenario.sweeper.constraints import create_routing_graph
    from autoware_carla_scenario.sweeper.map_loader import load_lanelet2_map

    lanelet_map = load_lanelet2_map(
        _DATA / "nishishinjuku.osm", _DATA / "nishishinjuku_carla.xodr"
    )
    return lanelet_map, create_routing_graph(lanelet_map)


def _drivable_on(
    nishishinjuku: tuple[Any, Any], start: Lanelet2Pose, stops: list[Lanelet2Pose]
) -> list[Lanelet2Pose]:
    action = _action()
    action._stop_vertices = list(range(1, len(stops) + 1))
    fake = SimpleNamespace(lanelet_map=nishishinjuku[0], routing_graph=nishishinjuku[1])
    with (
        mock.patch.object(map_manager.MapManager, "get_instance", return_value=fake),
        mock.patch.object(relative_lane, "reference_lane_pose_of", return_value=start),
    ):
        return action._drivable(stops)


def test_a_waypoint_behind_on_the_lane_beside_is_left_out(
    nishishinjuku: tuple[Any, Any],
) -> None:
    """Lanelet 3 is the left neighbour of 4 (no loop back round): a stop on
    it 40 m behind is left out, as one behind on 4 itself is, rather than
    lose the whole route to a RouteError."""
    graph = nishishinjuku[1]
    assert graph.left(nishishinjuku[0].laneletLayer[4]).id == 3
    start = Lanelet2Pose(lanelet_id=4, s=50.0)
    behind = Lanelet2Pose(lanelet_id=3, s=10.0)
    ahead = Lanelet2Pose(lanelet_id=3, s=100.0)
    assert _drivable_on(nishishinjuku, start, [behind, ahead]) == [ahead]
    assert _drivable_on(nishishinjuku, start, [Lanelet2Pose(4, 10.0), ahead]) == [ahead]


def test_a_waypoint_ahead_on_the_lane_beside_is_kept(
    nishishinjuku: tuple[Any, Any],
) -> None:
    start = Lanelet2Pose(lanelet_id=4, s=50.0)
    stops = [Lanelet2Pose(lanelet_id=3, s=60.0), Lanelet2Pose(lanelet_id=3, s=100.0)]
    assert _drivable_on(nishishinjuku, start, stops) == stops


def test_a_waypoint_behind_past_a_shorter_lane_is_left_out(
    nishishinjuku: tuple[Any, Any],
) -> None:
    """113@1.33 is 8.6 m behind 112@9.84, which is abreast past the end of
    113 (1.5 m long): a lane change there would run back."""
    layer = nishishinjuku[0].laneletLayer
    assert nishishinjuku[1].shortestPath(layer[112], layer[113]) is not None
    start = Lanelet2Pose(lanelet_id=112, s=9.84)
    assert _drivable_on(nishishinjuku, start, [Lanelet2Pose(113, 1.33)]) == []
