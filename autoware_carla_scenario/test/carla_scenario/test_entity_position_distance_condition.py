"""Distance from an entity to a fixed place on the map.

A `CarlaWorldPose` is used throughout so the condition can be built without a
live map; the Lanelet2 path it also accepts is the same call
(`to_carla_location`) that `EntityLanePositionCondition` already relies on.
"""

from __future__ import annotations

import math
from unittest.mock import MagicMock

import typesafe_carla.carla as carla
import pytest

from autoware_carla_scenario import (
    CarlaWorldPose,
    ComparisonRule,
    EntityPositionDistanceCondition,
    RelativeDistanceType,
)


def _actor(role: str, position: tuple[float, float, float]) -> MagicMock:
    actor = MagicMock()
    actor.attributes = {"role_name": role}
    actor.get_location.return_value = carla.Location(*position)
    return actor


def _world(*actors: MagicMock) -> MagicMock:
    world = MagicMock()
    world.get_actors.return_value = list(actors)
    return world


_STOP_LINE = CarlaWorldPose(x=100.0, y=0.0, z=0.0)


class TestMeasurement:
    def test_fires_once_the_entity_is_inside_the_threshold(self) -> None:
        condition = EntityPositionDistanceCondition(
            entity_name="Ego",
            position=_STOP_LINE,
            value=10.0,
            rule=ComparisonRule.LESS_THAN,
            label="near_stop_line",
        )
        assert condition.check(_world(_actor("Ego", (85, 0, 0))), 1.0) is None

        result = condition.check(_world(_actor("Ego", (95, 0, 0))), 2.0)
        assert result is not None
        assert result.passed
        assert "5.00 m" in result.message

    def test_the_place_does_not_move_with_the_entity(self) -> None:
        """Measuring to a fixed point, not to another actor: approach shortens it."""
        condition = EntityPositionDistanceCondition(
            entity_name="Ego",
            position=_STOP_LINE,
            value=1000.0,
            rule=ComparisonRule.LESS_THAN,
            label="distance",
        )
        far = condition.check(_world(_actor("Ego", (0, 0, 0))), 0.0)
        near = condition.check(_world(_actor("Ego", (90, 0, 0))), 1.0)
        assert far is not None and near is not None
        assert "100.00 m" in far.message
        assert "10.00 m" in near.message

    def test_a_greater_than_rule_reads_as_being_far_enough_away(self) -> None:
        condition = EntityPositionDistanceCondition(
            entity_name="Ego",
            position=_STOP_LINE,
            value=50.0,
            rule=ComparisonRule.GREATER_THAN,
            label="clear_of_the_junction",
        )
        assert condition.check(_world(_actor("Ego", (80, 0, 0))), 0.0) is None
        assert condition.check(_world(_actor("Ego", (20, 0, 0))), 0.0) is not None


def _boxed(
    role: str, origin_z: float, centre_z: float, half_height: float
) -> MagicMock:
    """An actor at (10, 0, *origin_z*) whose box is centred *centre_z* above
    its origin."""
    actor = _actor(role, (10.0, 0.0, origin_z))
    actor.bounding_box = carla.BoundingBox(
        carla.Location(0.0, 0.0, centre_z), carla.Vector3D(0.3, 0.3, half_height)
    )
    return actor


class TestHeight:
    def test_height_is_ignored_by_default(self) -> None:
        """A place on an overpass is not far away from the road beneath it."""
        condition = EntityPositionDistanceCondition(
            entity_name="Ego",
            position=CarlaWorldPose(x=0.0, y=0.0, z=100.0),
            value=5.0,
            rule=ComparisonRule.LESS_THAN,
            label="flat",
        )
        assert condition.check(_world(_actor("Ego", (3, 0, 0))), 0.0) is not None

    def test_height_counts_when_asked_for(self) -> None:
        condition = EntityPositionDistanceCondition(
            entity_name="Ego",
            position=CarlaWorldPose(x=0.0, y=0.0, z=100.0),
            value=5.0,
            rule=ComparisonRule.LESS_THAN,
            vertical=True,
            label="vertical",
        )
        assert condition.check(_world(_actor("Ego", (3, 0, 0))), 0.0) is None

    # With *vertical*, the height is the bottom of the entity's box, where it
    # stands -- not its origin, which for a CARLA walker is mid-body (#4331).
    # ``carla.Location`` holds float32, hence the tolerances.

    #: A walker's half height: CARLA's adult pedestrians are some 1.86 m tall.
    _HALF = 0.93

    @staticmethod
    def _condition() -> EntityPositionDistanceCondition:
        return EntityPositionDistanceCondition(
            entity_name="Ped",
            position=CarlaWorldPose(x=10.0, y=0.0, z=0.0),
            value=0.5,
            rule=ComparisonRule.LESS_THAN,
            vertical=True,
            label="reached",
        )

    def _walker(self, feet_z: float) -> MagicMock:
        # The framework puts a walker's origin half its height above where
        # it stands, its box centred on the origin.
        return _boxed("Ped", feet_z + self._HALF, 0.0, self._HALF)

    def test_a_walker_standing_on_the_place_is_at_it(self) -> None:
        condition = self._condition()
        world = _world(self._walker(0.0))
        distance = condition._measure(world)
        assert distance is not None and math.isclose(distance, 0.0, abs_tol=1e-9)
        assert condition.check(world, 0.0) is not None

    def test_a_walker_a_metre_above_the_place_is_a_metre_away(self) -> None:
        distance = self._condition()._measure(_world(self._walker(1.0)))
        assert distance is not None and math.isclose(distance, 1.0, abs_tol=1e-6)

    def test_a_vehicle_is_measured_from_its_origin_as_before(self) -> None:
        """A vehicle's box stands on its origin: its bottom is the origin."""
        condition = self._condition()
        on_it = _world(_boxed("Ped", 0.0, 0.75, 0.75))
        distance = condition._measure(on_it)
        assert distance is not None and math.isclose(distance, 0.0, abs_tol=1e-9)
        above = condition._measure(_world(_boxed("Ped", 2.0, 0.75, 0.75)))
        assert above is not None and math.isclose(above, 2.0, abs_tol=1e-6)
        below = condition._measure(_world(_boxed("Ped", -3.0, 0.75, 0.75)))
        assert below is not None and math.isclose(below, 3.0, abs_tol=1e-6)

    def test_the_bottom_is_kept_with_the_place_above_the_entity(self) -> None:
        """A place within the walker's height is still the height to its feet."""
        distance = self._condition()._measure(_world(self._walker(-0.8)))
        assert distance is not None and math.isclose(distance, 0.8, abs_tol=1e-6)

    def test_an_entity_without_a_box_is_measured_from_its_origin(self) -> None:
        from types import SimpleNamespace

        unreadable = SimpleNamespace(
            location=SimpleNamespace(z=None), extent=SimpleNamespace(z=None)
        )
        not_finite = SimpleNamespace(
            location=SimpleNamespace(z=0.0), extent=SimpleNamespace(z=math.nan)
        )
        for box in (None, unreadable, not_finite):
            actor = _actor("Ped", (10.0, 0.0, 0.93))
            actor.bounding_box = box
            distance = self._condition()._measure(_world(actor))
            assert distance is not None and math.isclose(distance, 0.93, abs_tol=1e-6)
        absent = _actor("Ped", (10.0, 0.0, 0.93))
        del absent.bounding_box
        distance = self._condition()._measure(_world(absent))
        assert distance is not None and math.isclose(distance, 0.93, abs_tol=1e-6)

    def test_the_height_is_still_ignored_without_vertical(self) -> None:
        condition = EntityPositionDistanceCondition(
            entity_name="Ped",
            position=CarlaWorldPose(x=10.0, y=0.0, z=0.0),
            value=0.5,
            label="flat",
        )
        distance = condition._measure(_world(self._walker(1.0)))
        assert distance is not None and math.isclose(distance, 0.0, abs_tol=1e-9)


class TestGuards:
    def test_an_absent_entity_yields_no_verdict(self) -> None:
        condition = EntityPositionDistanceCondition(
            entity_name="Ego", position=_STOP_LINE, value=10.0, label="a"
        )
        assert condition.check(_world(), 0.0) is None

    def test_a_negative_tolerance_is_refused_at_construction(self) -> None:
        with pytest.raises(ValueError, match="tolerance"):
            EntityPositionDistanceCondition(
                entity_name="Ego",
                position=_STOP_LINE,
                value=10.0,
                tolerance=-1.0,
                label="a",
            )


class TestDetails:
    def test_details_report_the_resolved_place(self) -> None:
        """The resolved world point, because that is what was measured to."""
        condition = EntityPositionDistanceCondition(
            entity_name="Ego",
            position=_STOP_LINE,
            value=10.0,
            rule=ComparisonRule.LESS_THAN,
            label="near_stop_line",
        )
        details = condition.get_details()
        assert details["entity_name"] == "Ego"
        assert math.isclose(details["target_x"], 100.0)
        assert math.isclose(details["target_y"], 0.0)
        assert details["rule"] == "LESS_THAN"
        assert details["vertical"] is False


class TestARoutePose:
    """A route pose is placed on the scenario's route when first measured to."""

    @staticmethod
    def _pose():
        from autoware_carla_scenario.trajectory.model import RouteLanePose

        return RouteLanePose(anchor="junction:0:entry", ds=-10.0)

    def test_it_is_placed_once_when_first_measured_to(self) -> None:
        from unittest.mock import patch

        condition = EntityPositionDistanceCondition(
            entity_name="Ego", position=self._pose(), value=10.0, label="near"
        )
        assert condition.get_details()["position"] == "RouteLanePose"
        with patch(
            "autoware_carla_scenario.trajectory.resolve.resolve_position",
            return_value=(100.0, 0.0, None, None),
        ) as resolve:
            assert condition.check(_world(_actor("Ego", (85, 0, 0))), 1.0) is None
            result = condition.check(_world(_actor("Ego", (95, 0, 0))), 2.0)
        assert result is not None and result.passed
        assert resolve.call_count == 1
        assert math.isclose(condition.get_details()["target_x"], 100.0)

    def test_one_it_cannot_place_holds_nothing(self) -> None:
        from unittest.mock import patch

        condition = EntityPositionDistanceCondition(
            entity_name="Ego", position=self._pose(), value=10.0, label="near"
        )
        with patch(
            "autoware_carla_scenario.trajectory.resolve.resolve_position",
            side_effect=ValueError("no route"),
        ) as resolve:
            assert condition.check(_world(_actor("Ego", (99, 0, 0))), 1.0) is None
            assert condition.check(_world(_actor("Ego", (99, 0, 0))), 2.0) is None
        assert resolve.call_count == 1


class TestAPlaceWithoutHeight:
    """A place with no z stands on the road under it, not at CARLA z = 0 (#1030)."""

    @staticmethod
    def _condition(vertical: bool = True) -> EntityPositionDistanceCondition:
        from autoware_carla_scenario.trajectory.model import MapPose

        return EntityPositionDistanceCondition(
            entity_name="Ego",
            position=MapPose(x=5.0, y=-5.0),
            value=1.0,
            vertical=vertical,
            label="at_place",
        )

    @staticmethod
    def _measure(condition, road, at=(5.0, -5.0, -10.0)):
        from unittest.mock import patch

        reads: list[tuple[float, float, float]] = []

        def ground(_carla_map):
            def height(x: float, y: float, z_hint: float = 0.0):
                reads.append((x, y, z_hint))
                return road

            return height

        with (
            patch(
                "autoware_carla_scenario.trajectory.resolve.resolve_position",
                return_value=(5.0, -5.0, None, None),
            ),
            patch("autoware_carla_scenario.trajectory.resolve.road_height", ground),
        ):
            first = condition._measure(_world(_actor("Ego", at)))
            second = condition._measure(_world(_actor("Ego", at)))
        return first, second, reads

    def test_the_height_is_measured_from_the_road_surface(self) -> None:
        condition = self._condition()
        first, second, reads = self._measure(condition, road=-10.0)
        assert first is not None and math.isclose(first, 0.0, abs_tol=1e-9)
        assert second is not None and math.isclose(second, 0.0, abs_tol=1e-9)
        # Read once, then cached; near the entity's height, so that where
        # roads are stacked it is the road the entity is on (#1585).
        assert reads == [(5.0, -5.0, -10.0)]
        assert math.isclose(condition.get_details()["target_z"], -10.0)

    def test_the_height_above_the_road_still_counts(self) -> None:
        condition = self._condition()
        first, _, _ = self._measure(condition, road=-10.0, at=(5.0, -5.0, -7.0))
        assert first is not None and math.isclose(first, 3.0)

    def test_an_unreadable_road_leaves_the_height_out(self) -> None:
        condition = self._condition()
        first, _, reads = self._measure(condition, road=None)
        assert first is not None and math.isclose(first, 0.0, abs_tol=1e-9)
        assert len(reads) == 1
        assert "target_z" not in condition.get_details()

    def test_a_reset_reads_the_road_afresh(self) -> None:
        condition = self._condition()
        self._measure(condition, road=None)
        condition.reset()
        first, _, reads = self._measure(condition, road=-10.0, at=(5.0, -5.0, -8.0))
        assert first is not None and math.isclose(first, 2.0)
        assert len(reads) == 1

    def test_a_walker_reads_the_road_under_its_feet(self) -> None:
        """Near where it stands, not its mid-body origin (#4331)."""
        from unittest.mock import patch

        condition = self._condition()
        walker = _actor("Ego", (5.0, -5.0, -9.07))
        walker.bounding_box = carla.BoundingBox(
            carla.Location(0.0, 0.0, 0.0), carla.Vector3D(0.3, 0.3, 0.93)
        )
        reads: list[float] = []

        def ground(_carla_map):
            def height(x: float, y: float, z_hint: float = 0.0):
                reads.append(z_hint)
                return -10.0

            return height

        with (
            patch(
                "autoware_carla_scenario.trajectory.resolve.resolve_position",
                return_value=(5.0, -5.0, None, None),
            ),
            patch("autoware_carla_scenario.trajectory.resolve.road_height", ground),
        ):
            distance = condition._measure(_world(walker))
        assert distance is not None and math.isclose(distance, 0.0, abs_tol=1e-5)
        assert len(reads) == 1 and math.isclose(reads[0], -10.0, abs_tol=1e-5)

    def test_an_explicit_height_is_kept(self) -> None:
        from unittest.mock import patch

        condition = EntityPositionDistanceCondition(
            entity_name="Ego",
            position=CarlaWorldPose(x=0.0, y=0.0, z=0.0),
            value=1.0,
            vertical=True,
            label="explicit",
        )
        with patch("autoware_carla_scenario.trajectory.resolve.road_height") as ground:
            distance = condition._measure(_world(_actor("Ego", (0, 0, -10.0))))
        assert distance is not None and math.isclose(distance, 10.0)
        ground.assert_not_called()


class TestComponent:
    """``distance_type``: along or across the way the place's lane runs."""

    # A place on a lane running along +y (CARLA yaw 90 degrees).
    _ON_A_LANE = CarlaWorldPose(x=10.0, y=50.0, z=0.0, yaw=90.0)

    def _condition(
        self, distance_type: RelativeDistanceType
    ) -> EntityPositionDistanceCondition:
        return EntityPositionDistanceCondition(
            entity_name="Ego",
            position=self._ON_A_LANE,
            value=1000.0,
            rule=ComparisonRule.LESS_THAN,
            distance_type=distance_type,
            label="from_the_lane",
        )

    def test_across_reads_the_offset_from_the_lane_whatever_the_place_s(self) -> None:
        """An entity 0.3 m beside the lane and 0.75 m short of the place is
        0.3 m from the lane: a route pose on a lane that does not run as the
        route does falls ahead of or behind the entity (#4272)."""
        result = self._condition(RelativeDistanceType.LATERAL).check(
            _world(_actor("Ego", (10.3, 49.25, 0.0))), 0.0
        )
        assert result is not None
        assert "0.30 m from the position [lateral]" in result.message

    def test_along_reads_how_far_ahead_or_behind_the_place_is(self) -> None:
        result = self._condition(RelativeDistanceType.LONGITUDINAL).check(
            _world(_actor("Ego", (10.3, 49.25, 0.0))), 0.0
        )
        assert result is not None
        assert "0.75 m from the position [longitudinal]" in result.message

    @pytest.mark.parametrize(("y", "ahead"), [(49.25, 0.75), (52.0, -2.0)])
    def test_signed_along_is_ahead_positive_and_past_negative(
        self, y: float, ahead: float
    ) -> None:
        condition = EntityPositionDistanceCondition(
            entity_name="Ego",
            position=self._ON_A_LANE,
            value=-1000.0,
            rule=ComparisonRule.GREATER_THAN,
            distance_type=RelativeDistanceType.LONGITUDINAL,
            signed=True,
            label="not_past",
        )
        result = condition.check(_world(_actor("Ego", (10.3, y, 0.0))), 0.0)
        assert result is not None
        assert f"{ahead:.2f} m from the position [longitudinal]" in result.message

    def test_signed_is_only_along_the_lane(self) -> None:
        with pytest.raises(ValueError, match="signed"):
            EntityPositionDistanceCondition(
                entity_name="Ego",
                position=self._ON_A_LANE,
                value=0.0,
                signed=True,
                label="signed_straight",
            )

    def test_the_straight_line_is_the_default(self) -> None:
        condition = EntityPositionDistanceCondition(
            entity_name="Ego",
            position=self._ON_A_LANE,
            value=1000.0,
            rule=ComparisonRule.LESS_THAN,
            label="from_the_place",
        )
        result = condition.check(_world(_actor("Ego", (10.3, 49.25, 0.0))), 0.0)
        assert result is not None
        assert f"{math.hypot(0.3, 0.75):.2f} m from the position," in result.message


class TestACrossingPlace:
    """A crossing place without a yaw is measured along and across the lane
    it is on, as a spawn there faces it (heading_without_yaw), not never
    (#4403).  The faked route puts it on a lane at (10, 0) running along +y
    (CARLA yaw 90 degrees); the ego is 5 m along that lane from it."""

    _EGO = (10.0, 5.0, 0.0)

    @staticmethod
    def _crossing():
        from autoware_carla_scenario.trajectory.model import RouteCrossingPose

        return RouteCrossingPose(junction=0, approach="left", distance=-5.0)

    @staticmethod
    def _lane():
        from autoware_carla_scenario.trajectory.model import RouteLanePose

        return RouteLanePose(anchor="junction:0:entry", ds=-10.0)

    def _measure(
        self, position, distance_type: RelativeDistanceType
    ) -> tuple[list, list]:
        from unittest.mock import patch

        from autoware_carla_scenario.coordinate.poses import Lanelet2Pose
        from autoware_carla_scenario.trajectory.model import (
            RouteCrossingPose,
            RouteLanePose,
        )

        # Where the route places the crossing place: on a lane.
        on_the_lane = Lanelet2Pose(lanelet_id=1, s=5.0)
        lookups: list = []

        def resolve(pose, reference=None):
            if pose is on_the_lane:
                return (10.0, 0.0, 0.0, 90.0)
            # A route pose without a yaw resolves to none.
            return (10.0, 0.0, 0.0, None)

        def along(pose, reference=None):
            # resolve_along_lane fills in a lane pose's heading, not a
            # crossing pose's (#4403).
            if isinstance(pose, RouteLanePose):
                return (10.0, 0.0, 0.0, 90.0)
            return resolve(pose, reference)

        def lane_place(pose):
            lookups.append(pose)
            return on_the_lane if isinstance(pose, RouteCrossingPose) else None

        condition = EntityPositionDistanceCondition(
            entity_name="Ego",
            position=position,
            value=1000.0,
            distance_type=distance_type,
            label="from_the_place",
        )
        with (
            patch(
                "autoware_carla_scenario.trajectory.resolve.resolve_position",
                side_effect=resolve,
            ),
            patch(
                "autoware_carla_scenario.trajectory.resolve.resolve_along_lane",
                side_effect=along,
            ),
            patch("autoware_carla_scenario.route.active.lane_place", lane_place),
        ):
            readings = [
                condition._measure(_world(_actor("Ego", self._EGO))) for _ in range(3)
            ]
        return readings, lookups

    def test_along_reads_the_distance_along_the_lane(self) -> None:
        readings, lookups = self._measure(
            self._crossing(), RelativeDistanceType.LONGITUDINAL
        )
        assert readings == [pytest.approx(5.0)] * 3
        # The heading is looked up once, with the place: not on every tick.
        assert len(lookups) == 1

    def test_across_reads_the_distance_across_the_lane(self) -> None:
        readings, _ = self._measure(self._crossing(), RelativeDistanceType.LATERAL)
        assert readings == [pytest.approx(0.0, abs=1e-9)] * 3

    def test_the_straight_line_is_unchanged(self) -> None:
        readings, lookups = self._measure(
            self._crossing(), RelativeDistanceType.EUCLIDEAN
        )
        assert readings == [pytest.approx(5.0)] * 3
        assert lookups == []

    @pytest.mark.parametrize(
        ("distance_type", "expected"),
        [
            (RelativeDistanceType.EUCLIDEAN, 5.0),
            (RelativeDistanceType.LONGITUDINAL, 5.0),
            (RelativeDistanceType.LATERAL, 0.0),
        ],
    )
    def test_a_lane_pose_is_unchanged(
        self, distance_type: RelativeDistanceType, expected: float
    ) -> None:
        readings, lookups = self._measure(self._lane(), distance_type)
        assert readings == [pytest.approx(expected, abs=1e-9)] * 3
        # resolve_along_lane gave it a heading: none is looked up.
        assert lookups == []


def _car(x: float, y: float) -> MagicMock:
    """A car at (*x*, *y*) heading along +x, its box 5 m long and 2 m wide
    centred on its origin."""
    actor = _actor("Car", (x, y, 0.0))
    actor.get_transform.return_value = carla.Transform(
        carla.Location(x, y, 0.0), carla.Rotation(yaw=0.0)
    )
    actor.bounding_box = carla.BoundingBox(
        carla.Location(0.0, 0.0, 0.75), carla.Vector3D(2.5, 1.0, 0.75)
    )
    return actor


class TestEdgeToEdge:
    """OpenSCENARIO's freespace: measured from the entity's bounding box."""

    @staticmethod
    def _reading(
        place: CarlaWorldPose,
        car: MagicMock,
        distance_type: RelativeDistanceType = RelativeDistanceType.EUCLIDEAN,
        signed: bool = False,
        edge_to_edge: bool = True,
    ) -> str:
        condition = EntityPositionDistanceCondition(
            entity_name="Car",
            position=place,
            value=1000.0,
            rule=ComparisonRule.LESS_THAN,
            distance_type=distance_type,
            signed=signed,
            edge_to_edge=edge_to_edge,
            label="free",
        )
        result = condition.check(_world(car), 0.0)
        assert result is not None
        return result.message

    def test_the_straight_line_runs_from_the_box(self) -> None:
        place = CarlaWorldPose(x=100.0, y=0.0, z=0.0)
        assert "10.00 m" in self._reading(place, _car(90.0, 0.0), edge_to_edge=False)
        assert "7.50 m" in self._reading(place, _car(90.0, 0.0))
        # Off a corner: from (92.5, 1.0) to (95.5, 5.0).
        corner = CarlaWorldPose(x=95.5, y=5.0, z=0.0)
        assert "5.00 m" in self._reading(corner, _car(90.0, 0.0))

    def test_a_place_inside_the_box_is_no_distance_away(self) -> None:
        place = CarlaWorldPose(x=91.0, y=0.5, z=0.0)
        assert "0.00 m" in self._reading(place, _car(90.0, 0.0))

    def test_along_the_lane_the_front_reaches_a_place_ahead(self) -> None:
        place = CarlaWorldPose(x=100.0, y=3.0, z=0.0, yaw=0.0)
        ahead = self._reading(
            place, _car(90.0, 0.0), RelativeDistanceType.LONGITUDINAL, signed=True
        )
        assert "7.50 m" in ahead
        past = self._reading(
            place, _car(110.0, 0.0), RelativeDistanceType.LONGITUDINAL, signed=True
        )
        assert "-7.50 m" in past
        # The front past the place, the origin not yet: negative, as ssv2
        # reads it, not 0 until the rear has gone by.
        passing = self._reading(
            place, _car(99.0, 0.0), RelativeDistanceType.LONGITUDINAL, signed=True
        )
        assert "-1.50 m" in passing

    def test_across_the_lane_the_side_reaches_it(self) -> None:
        place = CarlaWorldPose(x=100.0, y=3.0, z=0.0, yaw=0.0)
        assert "2.00 m" in self._reading(
            place, _car(90.0, 0.0), RelativeDistanceType.LATERAL
        )
