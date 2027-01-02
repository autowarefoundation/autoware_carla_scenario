"""Lane-frame conditions measured along the route assigned to their subject.

OpenSCENARIO's helping route (``routingAlgorithm: assignedRoute``): where the
chain of lanes between two entities is ambiguous or missing -- a junction,
whose connecting lanes overlap, or a target on a lane crossing the subject's
-- the distance runs along the route the subject was given
(``coordinate.assigned_route``).  No map is loaded here, so the lane chain
measures nothing, and every reading below is the route's.
"""

from __future__ import annotations

import math
import re
from unittest.mock import MagicMock

import pytest
import typesafe_carla.carla as carla

from autoware_carla_scenario import (
    ComparisonRule,
    EntityDistanceCondition,
    TimeHeadwayCondition,
    TimeToCollisionCondition,
)
from autoware_carla_scenario.conditions.composition.base import (
    DistanceCoordinateSystem,
)
from autoware_carla_scenario.conditions.composition.distance_measure import (
    RelativeDistanceType,
)
from autoware_carla_scenario.coordinate.assigned_route import (
    along_assigned_route,
    assign_route,
    assigned_route,
    clear_assigned_routes,
    release_route,
)
from autoware_carla_scenario.actions._trajectory_run import _assign
from autoware_carla_scenario.route.active import clear_scenario_route
from autoware_carla_scenario.trajectory.model import ResolvedTrajectory

_DT = 0.05


def _world(*actors: MagicMock) -> MagicMock:
    world = MagicMock()
    world.get_actors.return_value = list(actors)
    world.get_snapshot.return_value.timestamp.delta_seconds = _DT
    return world


def _actor(
    role: str,
    actor_id: int,
    position: tuple[float, float],
    yaw: float,
    speed: float = 0.0,
    extent: tuple[float, float, float] = (2.5, 1.0, 0.75),
) -> MagicMock:
    heading = math.radians(yaw)
    actor = MagicMock()
    actor.id = actor_id
    actor.attributes = {"role_name": role}
    actor.get_location.return_value = carla.Location(position[0], position[1], 0.0)
    actor.get_velocity.return_value = carla.Vector3D(
        speed * math.cos(heading), speed * math.sin(heading), 0.0
    )
    transform = MagicMock()
    transform.get_forward_vector.return_value = carla.Vector3D(
        math.cos(heading), math.sin(heading), 0.0
    )
    transform.rotation = carla.Rotation(yaw=yaw)
    actor.get_transform.return_value = transform
    box = MagicMock()
    box.extent = carla.Vector3D(*extent)
    box.location = carla.Location(0.0, 0.0, 0.0)
    box.rotation = carla.Rotation()
    actor.bounding_box = box
    return actor


def _path(points: list[tuple[float, float]]) -> ResolvedTrajectory:
    return ResolvedTrajectory(
        xs=[p[0] for p in points],
        ys=[p[1] for p in points],
        zs=[0.0] * len(points),
        yaws=[None] * len(points),
    )


def _straight(length: float = 100.0) -> ResolvedTrajectory:
    """Along +x from the origin, a point every metre."""
    return _path([(float(i), 0.0) for i in range(int(length) + 1)])


def _turning(radius: float = 15.0) -> ResolvedTrajectory:
    """20 m along +x, a quarter turn of *radius* to +y (CARLA's right), and
    20 m on: a right turn through a junction, drawn densely."""
    points = [(float(i) - 20.0, 0.0) for i in range(21)]
    for k in range(1, 91):
        a = math.radians(k)
        points.append((radius * math.sin(a), radius * (1.0 - math.cos(a))))
    points += [(radius, radius + float(i)) for i in range(1, 21)]
    return _path(points)


def _value(message: str, unit: str) -> float:
    match = re.search(rf"\(([-0-9.]+) {unit}\)", message)
    assert match is not None, message
    return float(match.group(1))


def _ttc(world: MagicMock, **kwargs: object) -> float | None:
    condition = TimeToCollisionCondition(
        source="npc1",
        target="ego",
        value=1e9,
        rule=ComparisonRule.LESS_THAN,
        coordinate_system=DistanceCoordinateSystem.LANE,
        label="ttc",
        **kwargs,  # type: ignore[arg-type]
    )
    result = condition.check(world, 0.0)
    return None if result is None else _value(result.message, "s")


def _distance(world: MagicMock, **kwargs: object) -> float | None:
    condition = EntityDistanceCondition(
        source="npc1",
        target="ego",
        value=1e9,
        rule=ComparisonRule.LESS_THAN,
        coordinate_system=DistanceCoordinateSystem.LANE,
        label="distance",
        **kwargs,  # type: ignore[arg-type]
    )
    result = condition.check(world, 0.0)
    return None if result is None else _value(result.message, "m")


class TestTheRegistry:
    def test_a_route_is_its_actors_only(self) -> None:
        path = _straight()
        assign_route("npc1", 7, path, owner=self)
        assert assigned_route("npc1", 7) is path
        assert assigned_route("npc1", 8) is None  # spawned again
        assert assigned_route("npc1", None) is None
        assert assigned_route("npc2", 7) is None

    def test_only_its_owner_releases_it(self) -> None:
        path, other = _straight(), _straight()
        assign_route("npc1", 7, path, owner="first")
        assign_route("npc1", 7, other, owner="second")
        release_route("npc1", "first")
        assert assigned_route("npc1", 7) is other
        release_route("npc1", "second")
        assert assigned_route("npc1", 7) is None

    def test_a_scenario_start_forgets_them(self) -> None:
        assign_route("npc1", 7, _straight(), owner=self)
        clear_scenario_route()
        assert assigned_route("npc1", 7) is None
        assign_route("npc1", 7, _straight(), owner=self)
        clear_assigned_routes()
        assert assigned_route("npc1", 7) is None

    def test_a_trajectory_run_assigns_its_path_to_its_actor(self) -> None:
        owner = MagicMock()
        owner._entity_name = "npc1"
        path = _straight()
        _assign(owner, _actor("npc1", 7, (0.0, 0.0), 0.0), path)
        assert assigned_route("npc1", 7) is path

    def test_an_actor_with_no_id_is_assigned_nothing(self) -> None:
        owner = MagicMock()
        owner._entity_name = "npc1"
        actor = MagicMock()  # its id a mock, not a number
        _assign(owner, actor, _straight())
        assert not any(assigned_route("npc1", i) for i in range(10))


class TestAlongTheRoute:
    def test_along_and_across_a_straight_route(self) -> None:
        assign_route("npc1", 1, _straight(), owner=self)
        along = along_assigned_route("npc1", 1, (10.0, 0.5), (30.0, -3.0))
        assert along is not None
        assert along.gap == pytest.approx(20.0)
        # CARLA's y is to the right: -3 is 3 m left of a route along +x.
        assert along.offset == pytest.approx(3.5)
        assert along.source.left == pytest.approx((0.0, -1.0))

    def test_through_a_turn_it_is_the_arc(self) -> None:
        radius = 15.0
        assign_route("npc1", 1, _turning(radius), owner=self)
        # The source 10 m before the turn, the target half way round it.
        half = math.radians(45.0)
        target = (radius * math.sin(half), radius * (1.0 - math.cos(half)))
        along = along_assigned_route("npc1", 1, (-10.0, 0.0), target)
        assert along is not None
        assert along.gap == pytest.approx(10.0 + radius * half, abs=0.01)
        assert along.offset == pytest.approx(0.0, abs=0.01)

    def test_past_an_end_of_the_route_there_is_no_reading(self) -> None:
        assign_route("npc1", 1, _straight(), owner=self)
        assert along_assigned_route("npc1", 1, (10.0, 0.0), (103.0, 0.0)) is None
        assert along_assigned_route("npc1", 1, (-3.0, 0.0), (10.0, 0.0)) is None
        # Level with an end is still on it.
        assert along_assigned_route("npc1", 1, (10.0, 0.0), (100.2, 2.0)) is not None

    def test_inside_a_bend_the_foot_runs_faster(self) -> None:
        """The rate along the route is how fast the foot moves, so a target
        3 m inside a 15 m bend, driving along it, covers route at
        15 / 12 of its speed."""
        radius, inside = 15.0, 3.0
        assign_route("npc1", 1, _turning(radius), owner=self)
        a = math.radians(45.0)
        r = radius - inside
        x, y = r * math.sin(a), radius - r * math.cos(a)
        along = along_assigned_route("npc1", 1, (-10.0, 0.0), (x, y))
        assert along is not None
        speed = 6.0
        vx, vy = speed * math.cos(a), speed * math.sin(a)
        rate = along.rate(along.target, vx, vy)
        assert rate == pytest.approx(speed * radius / r, rel=0.01)


class TestTimeToCollisionAlongTheRoute:
    """An oncoming road user's route through a junction, and the ego crept
    into its turn beside it: no chain of lanes joins the two, and the
    route says which way the road user goes."""

    def _oncoming(self, ego_speed: float = 0.0) -> MagicMock:
        assign_route("npc1", 1, _straight(), owner=self)
        npc = _actor("npc1", 1, (20.0, 0.0), 0.0, speed=10.0)
        # 3 m to its right, facing it, 20 m ahead along its route.
        ego = _actor("ego", 2, (40.0, 3.0), 180.0, speed=ego_speed)
        return _world(npc, ego)

    def test_without_a_route_there_is_none(self) -> None:
        world = self._oncoming()
        clear_assigned_routes()
        assert _ttc(world) is None

    def test_the_gap_along_the_route_over_the_closing_rate(self) -> None:
        assert _ttc(self._oncoming()) == pytest.approx(2.0, abs=0.01)
        assert _ttc(self._oncoming(ego_speed=5.0)) == pytest.approx(
            20.0 / 15.0, abs=0.01
        )

    def test_between_the_boxes(self) -> None:
        """Each box's half length off the gap: 15 m at 10 m/s."""
        assert _ttc(self._oncoming(), edge_to_edge=True) == pytest.approx(1.5, abs=0.01)

    def test_once_past_there_is_none(self) -> None:
        assign_route("npc1", 1, _straight(), owner=self)
        npc = _actor("npc1", 1, (50.0, 0.0), 0.0, speed=10.0)
        ego = _actor("ego", 2, (40.0, 3.0), 180.0)
        assert _ttc(_world(npc, ego)) is None

    def test_another_actor_under_the_role_is_not_on_it(self) -> None:
        assign_route("npc1", 99, _straight(), owner=self)
        npc = _actor("npc1", 1, (20.0, 0.0), 0.0, speed=10.0)
        ego = _actor("ego", 2, (40.0, 3.0), 180.0)
        assert _ttc(_world(npc, ego)) is None


class TestEntityDistanceAlongTheRoute:
    def _beside(self) -> MagicMock:
        """The ego in the lane beside the road user's route, the other way,
        level with a point 12 m ahead of it."""
        assign_route("npc1", 1, _straight(), owner=self)
        npc = _actor("npc1", 1, (20.0, 0.0), 0.0, speed=10.0)
        ego = _actor("ego", 2, (32.0, 3.2), 180.0)
        return _world(npc, ego)

    def test_across_the_route(self) -> None:
        world = self._beside()
        assert _distance(world, distance_type=RelativeDistanceType.LATERAL) == (
            pytest.approx(3.2, abs=0.01)
        )
        assert _distance(
            world, distance_type=RelativeDistanceType.LATERAL, signed=True
        ) == pytest.approx(-3.2, abs=0.01)
        # Less the two half widths.
        assert _distance(
            world, distance_type=RelativeDistanceType.LATERAL, edge_to_edge=True
        ) == pytest.approx(1.2, abs=0.01)

    def test_along_the_route(self) -> None:
        world = self._beside()
        assert _distance(world) == pytest.approx(12.0, abs=0.01)
        assert _distance(world, edge_to_edge=True) == pytest.approx(7.0, abs=0.01)

    def test_in_its_lane_asks_about_the_lane_not_the_route(self) -> None:
        """``in_its_lane`` is about the subject's lane itself: the route does
        not stand for it (and with no map, nothing is measured)."""
        world = self._beside()
        assert (
            _distance(
                world, distance_type=RelativeDistanceType.LATERAL, in_its_lane=True
            )
            is None
        )


class TestHeadwayAlongTheRoute:
    def test_the_gap_ahead_over_the_followers_rate(self) -> None:
        assign_route("npc1", 1, _turning(), owner=self)
        npc = _actor("npc1", 1, (-10.0, 0.0), 0.0, speed=5.0)
        radius, a = 15.0, math.radians(45.0)
        ego = _actor(
            "ego", 2, (radius * math.sin(a), radius * (1.0 - math.cos(a))), 45.0
        )
        condition = TimeHeadwayCondition(
            source="npc1",
            target="ego",
            value=1e9,
            rule=ComparisonRule.LESS_THAN,
            coordinate_system=DistanceCoordinateSystem.LANE,
            label="headway",
        )
        result = condition.check(_world(npc, ego), 0.0)
        assert result is not None
        assert _value(result.message, "s") == pytest.approx(
            (10.0 + radius * a) / 5.0, abs=0.01
        )
