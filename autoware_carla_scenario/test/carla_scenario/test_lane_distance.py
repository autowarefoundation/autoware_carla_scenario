"""Distance along the road: the measurement OpenSCENARIO calls `lane`.

Driven against the converter's own nishishinjuku fixture rather than a
synthetic straight line, because a straight line is exactly the case where the
lane frame and the entity frame agree -- it would pass without measuring
anything the entity frame gets wrong.

Every expected value is built by placing a pose at a known ``s`` on a real road
and converting it out to CARLA world coordinates, so the assertion is a
round trip through the same projection the runtime uses.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any, Callable, Iterator, Optional
from unittest.mock import MagicMock

import typesafe_carla.carla as carla
import pytest

from autoware_carla_scenario import (
    ComparisonRule,
    DistanceCoordinateSystem,
    EntityDistanceCondition,
    RelativeDistanceType,
    TimeHeadwayCondition,
    TimeToCollisionCondition,
)

from autoware_carla_scenario.coordinate import lane_distance
from autoware_carla_scenario.coordinate.lane_distance import (
    lane_closing_speed,
    lane_gap,
    lane_offset,
    lane_separation,
)
from autoware_carla_scenario.lanelet_junction import TURN_DIRECTION_TAG
from autoware_carla_scenario.coordinate.map_manager import MapManager
from autoware_carla_scenario.coordinate.poses import (
    CarlaWorldPose,
    Lanelet2Pose,
    OpenDrivePose,
)
from autoware_carla_scenario.coordinate.transform import (
    lanelet_length,
    project_onto_lanelet,
    roads_holding,
    to_carla_world,
    to_lanelet2,
    to_opendrive,
)
from autoware_carla_scenario.maps.road_network import OpenDriveNetwork

#: The nishishinjuku fixture map, kept at the repository root.
_CONVERTER_TEST_DATA = Path(__file__).resolve().parents[3] / "data"
XODR_PATH = _CONVERTER_TEST_DATA / "nishishinjuku_carla.xodr"
OSM_PATH = _CONVERTER_TEST_DATA / "nishishinjuku.osm"

#: A road long enough to put two vehicles far apart on, and curved enough that
#: the along-road distance and the straight line are not the same number.
ROAD = "144"


@pytest.fixture(scope="module")
def loaded_map() -> Iterator[MapManager]:
    """Load the fixture map once for this module."""
    saved = MapManager._instance
    MapManager.reset()
    manager = MapManager.get_instance()
    manager.initialize(XODR_PATH, OSM_PATH)
    yield manager
    MapManager._instance = saved


def _at(s: float, *, road: str = ROAD) -> CarlaWorldPose:
    """Return the CARLA world pose of the road centre at arc length *s*."""
    return to_carla_world(OpenDrivePose(road_id=road, lane_id=-1, s=s, t=0.0))


def _towards(a: CarlaWorldPose, b: CarlaWorldPose) -> tuple[float, float]:
    """Return a velocity pointing from *a* to *b* (1 m/s)."""
    dx, dy = b.x - a.x, b.y - a.y
    length = math.hypot(dx, dy)
    return dx / length, dy / length


def _road_direction(s: float, *, road: str = ROAD) -> tuple[float, float]:
    """Return the road's own unit direction at arc length *s*.

    A vehicle's velocity has to be built from the tangent **at its own
    position**.  On a sharp bend that matters a great deal: road 286's
    tangents at ``s = 1.5`` and ``s = 12.5`` are about 155 degrees apart, so borrowing one end's
    tangent for a car at the other end describes a car driving across the road
    rather than along it -- and then a test proves nothing about the thing it
    names.
    """
    return _towards(_at(s, road=road), _at(s + 1.0, road=road))


class TestSeparation:
    def test_it_is_the_arc_length_between_them(self, loaded_map: MapManager) -> None:
        behind, ahead = _at(10.0), _at(30.0)

        assert lane_separation(behind, ahead) == pytest.approx(20.0, abs=0.05)

    def test_it_is_unsigned_and_so_the_same_either_way(
        self, loaded_map: MapManager
    ) -> None:
        behind, ahead = _at(10.0), _at(30.0)

        assert lane_separation(ahead, behind) == pytest.approx(
            lane_separation(behind, ahead)
        )

    def test_neither_has_to_be_moving(self, loaded_map: MapManager) -> None:
        """A separation has no direction, so it needs no velocity to exist.

        This is the difference from a headway, and it is why the three
        conditions do not share one function.
        """
        assert lane_separation(_at(10.0), _at(30.0)) is not None

    def test_it_is_longer_than_the_straight_line_on_a_curve(
        self, loaded_map: MapManager
    ) -> None:
        """The whole reason the lane frame exists, on real road geometry.

        A chord is shorter than the arc it subtends, so a straight line between
        two vehicles on a curve under-reads the gap between them.  Measured
        over a long stretch of a real road so the difference is unmistakable
        rather than a rounding artifact.
        """
        behind, ahead = _at(0.0), _at(300.0)
        straight_line = math.hypot(ahead.x - behind.x, ahead.y - behind.y)

        along_road = lane_separation(behind, ahead)

        assert along_road is not None
        assert along_road == pytest.approx(300.0, abs=0.5)
        assert straight_line < along_road - 1.0


class TestGap:
    def test_a_target_ahead_reads_positive(self, loaded_map: MapManager) -> None:
        behind, ahead = _at(10.0), _at(30.0)
        vx, vy = _towards(behind, ahead)

        assert lane_gap(behind, vx, vy, ahead) == pytest.approx(20.0, abs=0.05)

    def test_a_target_behind_reads_negative(self, loaded_map: MapManager) -> None:
        """The sign is what lets a headway refuse a vehicle already overtaken.

        The overtaker is the one at ``s = 30`` still going the same way; the
        vehicle it passed is back at ``s = 10``.
        """
        passed, overtaker = _at(10.0), _at(30.0)
        vx, vy = _towards(passed, overtaker)

        assert lane_gap(overtaker, vx, vy, passed) == pytest.approx(-20.0, abs=0.05)

    def test_the_sign_follows_travel_and_not_the_map(
        self, loaded_map: MapManager
    ) -> None:
        """Driving the other way flips it, with nothing else changed.

        The direction along `s` is read from the vehicle's own motion rather
        than from `lane_id`, whose sign says which side of the reference line a
        lane is on -- a relationship to the direction of travel that is a
        convention, and one left-hand traffic inverts.  Japan is left-hand
        traffic, and this fixture is Nishi-Shinjuku.
        """
        behind, ahead = _at(10.0), _at(30.0)
        forward_x, forward_y = _towards(behind, ahead)

        forward = lane_gap(behind, forward_x, forward_y, ahead)
        reversed_ = lane_gap(behind, -forward_x, -forward_y, ahead)

        assert forward == pytest.approx(20.0, abs=0.05)
        assert reversed_ == pytest.approx(-20.0, abs=0.05)

    def test_a_vehicle_at_the_start_of_its_road_still_measures(
        self, loaded_map: MapManager
    ) -> None:
        """Regression: an earlier version sampled a point 2 m along the
        velocity and compared ``s``, which fell onto the neighbouring road for
        any vehicle within a probe's length of where its own road began --
        refusing to measure exactly where a junction approach is interesting.
        Reading the angle off the projection has nothing to fall off.
        """
        start, ahead = _at(0.5), _at(20.0)
        forward_x, forward_y = _towards(start, ahead)

        assert lane_gap(start, -forward_x, -forward_y, ahead) == pytest.approx(
            -19.5, abs=0.1
        )

    def test_a_stationary_source_has_no_gap(self, loaded_map: MapManager) -> None:
        assert lane_gap(_at(10.0), 0.0, 0.0, _at(30.0)) is None


class TestClosingSpeed:
    def test_a_still_target_closes_at_the_source_speed_along_the_road(
        self, loaded_map: MapManager
    ) -> None:
        behind, ahead = _at(10.0), _at(30.0)
        vx, vy = _towards(behind, ahead)

        closing = lane_closing_speed(behind, vx * 10.0, vy * 10.0, ahead, 0.0, 0.0)

        # Resolved onto the road, so it is the speed times the cosine between
        # the two -- at most the speed itself, and short of it by however much
        # the vehicle is cutting across the curve.
        assert closing is not None
        assert 0.0 < closing <= 10.0

    def test_a_target_keeping_pace_is_barely_closing(
        self, loaded_map: MapManager
    ) -> None:
        behind, ahead = _at(10.0), _at(30.0)
        vx, vy = _towards(behind, ahead)

        closing = lane_closing_speed(
            behind, vx * 10.0, vy * 10.0, ahead, vx * 10.0, vy * 10.0
        )

        assert closing == pytest.approx(0.0, abs=1.0)

    def test_a_still_source_is_closed_on_by_a_moving_target(
        self, loaded_map: MapManager
    ) -> None:
        """A parked car has a closing speed; what it does not have is a headway.

        Which way is "towards" comes from where the two are along the road, not
        from how the source is driving -- so a stationary source is not an
        unanswerable one, and the pair has a finite time to collision.
        """
        parked, approaching = _at(10.0), _at(30.0)
        # Driving back down the road, towards the parked car.
        vx, vy = _towards(approaching, parked)

        closing = lane_closing_speed(
            parked, 0.0, 0.0, approaching, vx * 10.0, vy * 10.0
        )

        assert closing is not None
        assert 0.0 < closing <= 10.0

    def test_a_faster_target_behind_is_closing_not_receding(
        self, loaded_map: MapManager
    ) -> None:
        """A rear-end collision closes just as surely as one in front."""
        overtaken, catching_up = _at(30.0), _at(10.0)
        forward_x, forward_y = _towards(catching_up, overtaken)

        closing = lane_closing_speed(
            overtaken,
            forward_x * 5.0,
            forward_y * 5.0,
            catching_up,
            forward_x * 15.0,
            forward_y * 15.0,
        )

        assert closing is not None
        assert closing > 0.0

    def test_two_level_along_the_road_have_no_direction_to_close_along(
        self, loaded_map: MapManager
    ) -> None:
        here = _at(10.0)
        vx, vy = _towards(here, _at(30.0))

        assert lane_closing_speed(here, vx, vy, here, 0.0, 0.0) is None

    def test_a_faster_target_is_opening_the_gap(self, loaded_map: MapManager) -> None:
        behind, ahead = _at(10.0), _at(30.0)
        vx, vy = _towards(behind, ahead)

        closing = lane_closing_speed(
            behind, vx * 5.0, vy * 5.0, ahead, vx * 15.0, vy * 15.0
        )

        assert closing is not None
        assert closing < 0.0


class TestWhenThereIsNoAnswer:
    def test_roads_no_chain_joins_are_refused_rather_than_approximated(
        self, loaded_map: MapManager
    ) -> None:
        """Two roads with no chain of links between them, 10 m apart on the map.

        Not the distance cap doing the refusing -- these two are well inside it,
        which is the point: the straight line would happily answer here, and
        falling back to it would be the silent swap of one measure for another
        that the whole lane frame exists to remove.  A scenario would pass, and
        nothing would say which measure it passed on.

        Nor is it a junction doing the refusing: a junction *is* measured, and
        says so -- see :class:`TestThroughAJunction`.
        """
        here = _at(10.0)
        elsewhere = _at(10.0, road="674")
        assert math.hypot(here.x - elsewhere.x, here.y - elsewhere.y) < 20.0

        assert lane_separation(here, elsewhere) is None

    def test_without_a_map_it_says_so_once_rather_than_every_tick(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A misconfiguration, not a fact about the scenario -- so it is logged.

        Logged *once*: a condition is evaluated every tick, so an unguarded
        warning would print at the tick rate for the whole run and bury
        everything else, while saying nothing new each time.
        """
        saved_instance = MapManager._instance
        saved_flag = lane_distance._warned_without_map
        MapManager._instance = None
        lane_distance._warned_without_map = False
        try:
            with caplog.at_level("WARNING"):
                for _ in range(5):
                    result = lane_separation(
                        CarlaWorldPose(x=0.0, y=0.0, z=0.0, yaw=0.0),
                        CarlaWorldPose(x=20.0, y=0.0, z=0.0, yaw=0.0),
                    )
        finally:
            MapManager._instance = saved_instance
            lane_distance._warned_without_map = saved_flag

        assert result is None
        assert caplog.text.count("needs a loaded map") == 1


# ---------------------------------------------------------------------------
# The three conditions, end to end
# ---------------------------------------------------------------------------

#: A tight bend in the fixture map, and what makes it worth naming: a leader
#: 11 m ahead **along the lane** from ``s = 1.5`` reads 1.8 m in the entity
#: frame, because at that curvature the chord to it is nearly square to the
#: direction of travel.  (The road is a U-turn whose reference line cuts
#: across it; further up the lane, a point lies over road 290 and is placed
#: there, so the gap stays short of that.)  Same geometry, same threshold, opposite answers.
BEND = "286"
BEND_START = 1.5
BEND_GAP = 11.0


def _actor(
    role: str,
    pose: CarlaWorldPose,
    velocity: tuple[float, float] = (0.0, 0.0),
) -> MagicMock:
    actor = MagicMock()
    actor.attributes = {"role_name": role}
    actor.get_location.return_value = carla.Location(pose.x, pose.y, pose.z)
    actor.get_velocity.return_value = carla.Vector3D(velocity[0], velocity[1], 0.0)
    return actor


def _world(*actors: MagicMock) -> MagicMock:
    world = MagicMock()
    world.get_actors.return_value = list(actors)
    return world


def _on_the_bend(speed: float = 10.0) -> "tuple[MagicMock, float, float]":
    """Return a world with a follower on the bend and a leader 11 m up the lane.

    Also returns the follower's velocity, so a caller can reason about what the
    two frames should each make of it.
    """
    follower = _at(BEND_START, road=BEND)
    leader = _at(BEND_START + BEND_GAP, road=BEND)
    tangent = _at(BEND_START + 1.0, road=BEND)
    ux, uy = _towards(follower, tangent)
    return (
        _world(
            _actor("Ego", follower, velocity=(ux * speed, uy * speed)),
            _actor("npc1", leader),
        ),
        ux * speed,
        uy * speed,
    )


class TestTheConditionsInLaneFrame:
    """The parameter is wired through, and it changes the answer where it must.

    Each of these runs the same geometry through both frames.  A test that only
    checked the lane frame would pass just as well if the entity frame had
    quietly been giving the same number all along, which is the thing worth
    ruling out.
    """

    def test_headway_disagrees_with_the_entity_frame_on_a_bend(
        self, loaded_map: MapManager
    ) -> None:
        """The failure the whole issue is about, on real road geometry.

        The leader is 11 m up the lane, which at 10 m/s is a headway of about
        1.1 s -- a safe following distance.  The entity frame measures the
        chord to it as 1.8 m and calls that 0.18 s, so a "closer
        than 1 s" tailgating rule fires on a vehicle that is nowhere near
        tailgating.
        """
        world, _, _ = _on_the_bend(speed=10.0)

        entity_frame = TimeHeadwayCondition(
            source="Ego",
            target="npc1",
            value=1.0,
            rule=ComparisonRule.LESS_THAN,
            label="entity",
        )
        lane_frame = TimeHeadwayCondition(
            source="Ego",
            target="npc1",
            value=1.0,
            rule=ComparisonRule.LESS_THAN,
            coordinate_system=DistanceCoordinateSystem.LANE,
            label="lane",
        )

        assert entity_frame.check(world, 1.0) is not None, (
            "the entity frame is expected to be wrong here -- if it is not, "
            "this bend is no longer a bend and the test proves nothing"
        )
        assert lane_frame.check(world, 1.0) is None

    def test_distance_measures_along_the_road(self, loaded_map: MapManager) -> None:
        world, _, _ = _on_the_bend()

        condition = EntityDistanceCondition(
            source="Ego",
            target="npc1",
            value=BEND_GAP - 0.5,
            rule=ComparisonRule.GREATER_THAN,
            coordinate_system=DistanceCoordinateSystem.LANE,
            label="along",
        )

        assert condition.check(world, 1.0) is not None

    def test_ttc_resolves_both_halves_onto_the_road(
        self, loaded_map: MapManager
    ) -> None:
        """Gap and closing speed change frame together, or neither does.

        A lane-measured gap over a straight-line closing speed would count the
        follower's cornering as approach and make the TTC short for a reason
        that has nothing to do with the road.  11 m of lane at ~10 m/s is about
        1.1 s, so a "< 1 s" rule must stay quiet and a "< 5 s" rule must fire.
        """
        world, _, _ = _on_the_bend(speed=10.0)

        def ttc(threshold: float) -> TimeToCollisionCondition:
            return TimeToCollisionCondition(
                source="Ego",
                target="npc1",
                value=threshold,
                rule=ComparisonRule.LESS_THAN,
                coordinate_system=DistanceCoordinateSystem.LANE,
                label=f"ttc_{threshold}",
            )

        assert ttc(1.0).check(world, 1.0) is None
        assert ttc(5.0).check(world, 1.0) is not None

    def test_lane_headway_fires_on_the_lane_gap(self, loaded_map: MapManager) -> None:
        """The lane frame does fire, and on the gap along the lane.

        11 m of lane at 10 m/s is about 1.1 s of headway: a "< 3 s" rule must
        fire and a "< 1 s" one stay quiet.  Without the first half a lane
        frame that never measured anything would pass every test here.
        """
        world, _, _ = _on_the_bend(speed=10.0)

        def headway(threshold: float) -> TimeHeadwayCondition:
            return TimeHeadwayCondition(
                source="Ego",
                target="npc1",
                value=threshold,
                rule=ComparisonRule.LESS_THAN,
                coordinate_system=DistanceCoordinateSystem.LANE,
                label=f"headway_{threshold}",
            )

        assert headway(3.0).check(world, 1.0) is not None
        assert headway(1.0).check(world, 1.0) is None

    def test_lane_ttc_answers_for_the_same_pairs_as_the_entity_frame(
        self, loaded_map: MapManager
    ) -> None:
        """Regression for two pairs the lane frame used to go quiet on.

        The first version took the gap from `lane_gap`, which needs a moving
        source and signs by its travel.  That returned `None` for a stationary
        source being bore down on, and for a faster target closing from behind
        -- both of them collisions, and both of them the silent never-fires
        this coordinate system exists to remove.  Neither frame may refuse a
        pair the other answers for.

        Run on the gentle road rather than on the bend, because the claim is
        that the lane frame answers wherever the entity frame does -- which
        needs a stretch where the entity frame is itself trustworthy.  The bend
        is where the two are *supposed* to differ, and the test above covers
        that.  Each velocity still comes from the road's direction at that
        vehicle's own position.
        """
        behind, ahead = _at(10.0), _at(30.0)
        at_behind = _road_direction(10.0)
        at_ahead = _road_direction(30.0)

        def ttc_fires(world: MagicMock, system: DistanceCoordinateSystem) -> bool:
            condition = TimeToCollisionCondition(
                source="Ego",
                target="npc1",
                value=60.0,
                rule=ComparisonRule.LESS_THAN,
                coordinate_system=system,
                label="ttc",
            )
            return condition.check(world, 1.0) is not None

        # Parked, with a vehicle coming back down the road at it.
        stationary_source = _world(
            _actor("Ego", behind),
            _actor("npc1", ahead, velocity=(-at_ahead[0] * 10.0, -at_ahead[1] * 10.0)),
        )
        # Both going the same way, the one behind going three times faster.
        target_behind = _world(
            _actor("Ego", ahead, velocity=(at_ahead[0] * 5.0, at_ahead[1] * 5.0)),
            _actor("npc1", behind, velocity=(at_behind[0] * 15.0, at_behind[1] * 15.0)),
        )

        for name, world in (
            ("a stationary source being closed on", stationary_source),
            ("a faster target behind", target_behind),
        ):
            assert ttc_fires(
                world, DistanceCoordinateSystem.ENTITY
            ), f"{name}: the entity frame is expected to answer here"
            assert ttc_fires(world, DistanceCoordinateSystem.LANE), (
                f"{name}: the lane frame went quiet on a pair the entity "
                f"frame answers for"
            )

    def test_the_entity_frame_is_still_the_default(
        self, loaded_map: MapManager
    ) -> None:
        """A document written before this existed keeps the meaning it had."""
        for condition in (
            TimeHeadwayCondition(source="a", target="b", value=1.0, label="h"),
            EntityDistanceCondition(source="a", target="b", value=1.0, label="d"),
            TimeToCollisionCondition(source="a", target="b", value=1.0, label="t"),
        ):
            assert condition.get_details()["coordinate_system"] == "ENTITY"

    def test_ttc_to_a_place_measures_along_the_road(
        self, loaded_map: MapManager
    ) -> None:
        """A stop line on a bend, which is where the frame changes the answer.

        The place is 11 m up the lane at 10 m/s, so about 1.1 s away along the
        road.  The entity frame reads about **4.3 s**: the chord to the stop
        line is nearly square to the direction of travel on this bend, so the
        component of the speed along it is a fifth of the speed and the
        quotient is four times too long.  A "TTC to the stop line under 4 s"
        rule therefore does not fire there, on an approach that is 1.1 seconds
        out.

        A place does not move, so in the lane frame the closing speed reduces
        to the subject's own speed along the road -- which is what "time to the
        stop line" means.
        """
        world, _, _ = _on_the_bend(speed=10.0)
        stop_line = OpenDrivePose(
            road_id=BEND, lane_id=-1, s=BEND_START + BEND_GAP, t=0.0
        )

        lane_frame = TimeToCollisionCondition(
            source="Ego",
            position=stop_line,
            value=4.0,
            rule=ComparisonRule.LESS_THAN,
            coordinate_system=DistanceCoordinateSystem.LANE,
            label="lane",
        )
        entity_frame = TimeToCollisionCondition(
            source="Ego",
            position=stop_line,
            value=4.0,
            rule=ComparisonRule.LESS_THAN,
            label="entity",
        )

        assert lane_frame.check(world, 1.0) is not None
        assert entity_frame.check(world, 1.0) is None, (
            "the entity frame is expected to be wrong here -- if it is not, "
            "this bend is no longer a bend and the test proves nothing"
        )


class TestRefusedCombinations:
    def test_a_lane_distance_cannot_also_be_vertical(self) -> None:
        """A length along the road is one-dimensional; there is no z to add.

        Refused rather than resolved, because either reading loses something
        the author may have meant.
        """
        with pytest.raises(ValueError, match="no vertical component"):
            EntityDistanceCondition(
                source="a",
                target="b",
                value=1.0,
                vertical=True,
                coordinate_system=DistanceCoordinateSystem.LANE,
                label="both",
            )

    def test_a_vertical_entity_distance_is_still_fine(self) -> None:
        condition = EntityDistanceCondition(
            source="a", target="b", value=1.0, vertical=True, label="v"
        )

        assert condition.get_details()["vertical"] is True

    def test_a_lateral_lane_distance_is_accepted(self) -> None:
        """Across the source's lane (#4524), where it used to be refused."""
        condition = EntityDistanceCondition(
            source="a",
            target="b",
            value=1.0,
            distance_type=RelativeDistanceType.LATERAL,
            coordinate_system=DistanceCoordinateSystem.LANE,
            label="across",
        )

        assert condition.get_details()["distance_type"] == "LATERAL"
        assert condition.get_details()["coordinate_system"] == "LANE"

    def test_only_in_its_lane_is_accepted_across_the_lane(self) -> None:
        """As ssv2 reads a lateral distance by its default routing (#4686's
        in_its_lane): in the source's lane only."""
        condition = EntityDistanceCondition(
            source="a",
            target="b",
            value=1.0,
            distance_type=RelativeDistanceType.LATERAL,
            coordinate_system=DistanceCoordinateSystem.LANE,
            in_its_lane=True,
            label="across",
        )

        assert condition.get_details()["in_its_lane"] is True

    def test_the_validator_accepts_in_its_lane_across_the_lane(self) -> None:
        from autoware_carla_scenario.authoring.models import ConditionNode
        from autoware_carla_scenario.authoring.validator import (
            _check_condition_frame,
            _Collector,
        )

        out = _Collector()
        _check_condition_frame(
            out,
            "assertions.fail[0]",
            ConditionNode(
                id="d",
                type="entity_distance",
                params={
                    "source": "ego",
                    "target": "npc",
                    "distance": 0.0,
                    "measure": "lane",
                    "distance_type": "LATERAL",
                    "in_its_lane": True,
                },
            ),
        )

        assert [i.path for i in out.issues if i.severity == "error"] == []

    def test_across_the_lane_the_routing_graph_is_built_before_the_run(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """lane_lateral walks the routing graph, as in_its_lane does."""
        built: "list[bool]" = []

        class _Manager:
            @property
            def routing_graph(self) -> object:
                built.append(True)
                return object()

        monkeypatch.setattr(
            MapManager, "get_instance", classmethod(lambda cls: _Manager())
        )
        condition = EntityDistanceCondition(
            source="a",
            target="b",
            value=1.0,
            distance_type=RelativeDistanceType.LATERAL,
            coordinate_system=DistanceCoordinateSystem.LANE,
            label="across",
        )
        condition.prepare(object())  # type: ignore[arg-type]

        assert built == [True]

    def test_a_longitudinal_lane_distance_is_accepted(self) -> None:
        """Saying it twice is redundant, not contradictory."""
        condition = EntityDistanceCondition(
            source="a",
            target="b",
            value=1.0,
            distance_type=RelativeDistanceType.LONGITUDINAL,
            coordinate_system=DistanceCoordinateSystem.LANE,
            label="along",
        )

        assert condition.get_details()["coordinate_system"] == "LANE"

    def test_a_lane_frame_ttc_may_be_edge_to_edge(self) -> None:
        """Between the boxes along the road is measured (#4665), as an entity
        distance's is (#4661)."""
        condition = TimeToCollisionCondition(
            source="a",
            target="b",
            value=4.0,
            edge_to_edge=True,
            coordinate_system=DistanceCoordinateSystem.LANE,
            label="both",
        )

        assert condition.get_details()["edge_to_edge"] is True

    def test_an_entity_frame_ttc_may_still_be_edge_to_edge(self) -> None:
        condition = TimeToCollisionCondition(
            source="a", target="b", value=4.0, edge_to_edge=True, label="boxes"
        )

        assert condition.get_details()["edge_to_edge"] is True

    def test_a_lane_distance_may_be_edge_to_edge(self) -> None:
        """Between the boxes along the road is measured (#4661), as
        RelativeClearanceCondition's free space is."""
        condition = EntityDistanceCondition(
            source="a",
            target="b",
            value=1.0,
            edge_to_edge=True,
            coordinate_system=DistanceCoordinateSystem.LANE,
            label="both",
        )

        assert condition.get_details()["edge_to_edge"] is True


def _boxed(role: str, s: float, half_length: float = 2.0) -> MagicMock:
    """A vehicle on :data:`ROAD`'s centre at *s*, facing along it, with a box
    *half_length* m long either way of its middle and 1 m wide."""
    pose = _at(s)
    dx, dy = _road_direction(s)
    actor = _actor(role, pose)
    actor.get_transform.return_value = carla.Transform(
        carla.Location(pose.x, pose.y, pose.z),
        carla.Rotation(yaw=math.degrees(math.atan2(dy, dx))),
    )
    actor.bounding_box = carla.BoundingBox(
        carla.Location(0.0, 0.0, 0.0), carla.Vector3D(half_length, 1.0, 0.75)
    )
    return actor


class TestBetweenTheBoxesAlongTheRoad:
    """#4661: an ssv2 ``freespace`` distance in the lane frame."""

    @staticmethod
    def _distance(world: MagicMock, **kwargs: object) -> float:
        condition = EntityDistanceCondition(
            source="Ego",
            target="npc1",
            value=0.0,
            coordinate_system=DistanceCoordinateSystem.LANE,
            label="boxes",
            **kwargs,  # type: ignore[arg-type]
        )
        measured = condition._measure(world)
        assert measured is not None
        return measured

    @staticmethod
    def _reach(source: MagicMock, target: MagicMock, half_length: float) -> float:
        """How far the two boxes reach along the way *source* faces: its half
        length, and *target*'s box turned by the bend between them."""
        turn = math.radians(
            target.get_transform().rotation.yaw - source.get_transform().rotation.yaw
        )
        return 2.0 + half_length * abs(math.cos(turn)) + abs(math.sin(turn))

    def test_each_box_s_reach_comes_off(self, loaded_map: MapManager) -> None:
        source, target = _boxed("Ego", 10.0), _boxed("npc1", 30.0, half_length=2.5)
        world = _world(source, target)

        centres = self._distance(world)
        boxes = self._distance(world, edge_to_edge=True)

        assert centres == pytest.approx(20.0, abs=0.05)
        # About a half length each: road 144 bends a little between them.
        assert boxes == pytest.approx(centres - self._reach(source, target, 2.5))
        assert boxes == pytest.approx(20.0 - 2.0 - 2.5, abs=0.3)

    def test_signed_it_keeps_its_side(self, loaded_map: MapManager) -> None:
        source, target = _boxed("Ego", 30.0), _boxed("npc1", 10.0)
        world = _world(source, target)

        behind = self._distance(world, signed=True)
        boxes = self._distance(world, edge_to_edge=True, signed=True)

        assert behind < 0
        assert boxes == pytest.approx(behind + self._reach(source, target, 2.0))

    def test_overlapping_boxes_are_nothing_apart(self, loaded_map: MapManager) -> None:
        world = _world(_boxed("Ego", 10.0), _boxed("npc1", 13.0))

        assert self._distance(world, edge_to_edge=True) == 0.0


class TestTimeToCollisionBetweenTheBoxesAlongTheRoad:
    """#4665: an ssv2 ``freespace`` time to collision in the lane frame: the
    gap between the boxes along the road over the closing speed along it."""

    @staticmethod
    def _moving(role: str, s: float, speed: float, **kwargs: float) -> MagicMock:
        actor = _boxed(role, s, **kwargs)
        dx, dy = _road_direction(s)
        actor.get_velocity.return_value = carla.Vector3D(dx * speed, dy * speed, 0.0)
        return actor

    @staticmethod
    def _ttc(world: MagicMock, **kwargs: object) -> Optional[float]:
        condition = TimeToCollisionCondition(
            source="Ego",
            value=0.0,
            coordinate_system=DistanceCoordinateSystem.LANE,
            label="boxes",
            **kwargs,  # type: ignore[arg-type]
        )
        return condition._measure(world, 1.0)

    def test_the_gap_between_the_boxes_over_the_closing_speed(
        self, loaded_map: MapManager
    ) -> None:
        world = _world(
            self._moving("Ego", 10.0, 10.0), _boxed("npc1", 30.0, half_length=2.5)
        )

        centres = self._ttc(world, target="npc1")
        boxes = self._ttc(world, target="npc1", edge_to_edge=True)
        gap = TestBetweenTheBoxesAlongTheRoad._distance(world, edge_to_edge=True)
        apart = TestBetweenTheBoxesAlongTheRoad._distance(world)

        assert centres is not None and boxes is not None
        # The closing speed is the one along the road either way.
        assert boxes == pytest.approx(centres * gap / apart)
        assert boxes == pytest.approx((20.0 - 2.0 - 2.5) / 10.0, abs=0.05)

    def test_a_faster_target_behind_still_closes(self, loaded_map: MapManager) -> None:
        """The lane frame's rear-end case keeps its answer between the boxes."""
        world = _world(_boxed("Ego", 30.0), self._moving("npc1", 10.0, 5.0))

        boxes = self._ttc(world, target="npc1", edge_to_edge=True)

        assert boxes == pytest.approx((20.0 - 2.0 - 2.0) / 5.0, abs=0.1)

    def test_a_receding_target_has_none(self, loaded_map: MapManager) -> None:
        world = _world(_boxed("Ego", 10.0), self._moving("npc1", 30.0, 5.0))

        assert self._ttc(world, target="npc1", edge_to_edge=True) is None

    def test_overlapping_boxes_closing_are_a_collision(
        self, loaded_map: MapManager
    ) -> None:
        world = _world(self._moving("Ego", 10.0, 5.0), _boxed("npc1", 13.0))

        assert self._ttc(world, target="npc1", edge_to_edge=True) == 0.0

    def test_a_place_has_no_box(self, loaded_map: MapManager) -> None:
        """Only the source's reach comes off the distance to a place."""
        world = _world(self._moving("Ego", 10.0, 10.0))
        place = OpenDrivePose(road_id=ROAD, lane_id=-1, s=30.0, t=0.0)

        centres = self._ttc(world, position=place)
        boxes = self._ttc(world, position=place, edge_to_edge=True)

        assert centres is not None and boxes is not None
        assert centres - boxes == pytest.approx(2.0 / 10.0, abs=0.01)


# ---------------------------------------------------------------------------
# Across the source's lane
# ---------------------------------------------------------------------------

#: A lanelet of the fixture with the lane to its left running the same way
#: (both 128 m long), and the lanelets each continues onto.  The lanes to its
#: right, 28 and 27, run the other way: the fixture drives on the left.
LANE, LANE_LEFT = 20, 19
LANE_NEXT, LANE_LEFT_NEXT = 22, 21
ONCOMING = 28

#: A lanelet that turns 90 degrees over its 42 m, a junction's right turn no
#: other lanelet overlaps.
TURN = 3002083

#: A junction the fixture's lanelet 2 (a crossing road) ends at: it turns
#: right into 19 (by 394) and into 20 (by 485), and left by 467 and 551.
#: Lanelet 20 is entered straight on from 396, beside 395 into 19, and by
#: 485's right turn; 124322 turns left into 2.
CROSSING = 2
RIGHT_INTO_LANE_LEFT, RIGHT_INTO_LANE = 394, 485
STRAIGHT_INTO_LANE_LEFT = 395
LEFT_INTO_CROSSING = 124322


def _on_lanelet(
    role: str,
    lanelet_id: int,
    s: float,
    t: float = 0.0,
    *,
    half_width: "float | None" = None,
    yaw: float = 0.0,
) -> MagicMock:
    """A vehicle *t* m left of *lanelet_id*'s centreline at *s*, facing the
    way the lanelet runs (turned *yaw* degrees from it, CARLA's way), with a
    box 4 m long and *half_width* m either side of its middle (no box
    without one)."""
    pose = to_carla_world(Lanelet2Pose(lanelet_id=lanelet_id, s=s, t=t))
    if yaw:
        pose = dataclasses.replace(pose, yaw=pose.yaw + yaw)
    actor = _actor(role, pose)
    actor.get_transform.return_value = carla.Transform(
        carla.Location(pose.x, pose.y, pose.z), carla.Rotation(yaw=pose.yaw)
    )
    if half_width is None:
        actor.bounding_box = None
    else:
        actor.bounding_box = carla.BoundingBox(
            carla.Location(0.0, 0.0, 0.0), carla.Vector3D(2.0, half_width, 0.75)
        )
    return actor


def _ambiguous(actor: MagicMock) -> bool:
    """Whether more than one lanelet may hold *actor* where it is, facing the
    way it does (:func:`lane_distance._candidates`)."""
    location = actor.get_location()
    yaw = actor.get_transform().rotation.yaw
    placed = to_lanelet2(
        CarlaWorldPose(x=location.x, y=location.y, z=location.z, yaw=yaw)
    )
    xy = lane_distance.carla_xy_to_map(
        location.x, location.y, MapManager.get_instance().mgrs_offset
    )
    found = lane_distance._candidates(*xy, -math.radians(yaw), int(placed.lanelet_id))
    return len(found) > 1


def _held_by(actor: MagicMock, lanelet_id: int) -> bool:
    """Whether *actor* stands inside *lanelet_id*'s outline."""
    import lanelet2.core
    import lanelet2.geometry

    location = actor.get_location()
    x, y = lane_distance.carla_xy_to_map(
        location.x, location.y, MapManager.get_instance().mgrs_offset
    )
    lanelet = MapManager.get_instance().lanelet_map.laneletLayer[lanelet_id]
    return bool(lanelet2.geometry.inside(lanelet, lanelet2.core.BasicPoint2d(x, y)))


def _facing(lanelet_id: int, s: float, yaw: float = 0.0) -> CarlaWorldPose:
    """The pose on *lanelet_id*'s centreline at *s*, turned *yaw* degrees
    from the way it runs."""
    pose = to_carla_world(Lanelet2Pose(lanelet_id=lanelet_id, s=s))
    return dataclasses.replace(pose, yaw=pose.yaw + yaw)


def _t_on(actor: MagicMock, lanelet_id: int) -> float:
    """*actor*'s offset from *lanelet_id*'s centreline, as the map reads it."""
    location = actor.get_location()
    return project_onto_lanelet(
        CarlaWorldPose(x=location.x, y=location.y, z=location.z), lanelet_id
    ).t


class TestAcrossTheLane:
    """#4524: an ssv2 lateral distance in the ``lane`` coordinate system.

    To a millimetre: a CARLA location is single precision."""

    @staticmethod
    def _condition(value: float = 0.0, **kwargs: Any) -> EntityDistanceCondition:
        return EntityDistanceCondition(
            source="Ego",
            target="npc1",
            value=value,
            distance_type=RelativeDistanceType.LATERAL,
            coordinate_system=DistanceCoordinateSystem.LANE,
            label="across",
            **kwargs,
        )

    def _distance(self, world: MagicMock, **kwargs: Any) -> "float | None":
        return self._condition(**kwargs)._measure(world)

    def test_a_vehicle_abreast_in_the_lane_beside_is_a_lane_width_across(
        self, loaded_map: MapManager
    ) -> None:
        source = _on_lanelet("Ego", LANE, 50.0)
        target = _on_lanelet("npc1", LANE_LEFT, 50.0)
        world = _world(source, target)

        across = self._distance(world)

        assert across == pytest.approx(_t_on(target, LANE), abs=1e-3)
        assert across == pytest.approx(3.0, abs=0.1)

    def test_it_is_the_difference_of_the_two_offsets(
        self, loaded_map: MapManager
    ) -> None:
        world = _world(
            _on_lanelet("Ego", LANE, 50.0, t=-0.3),
            _on_lanelet("npc1", LANE, 80.0, t=0.5),
        )

        assert self._distance(world) == pytest.approx(0.8, abs=1e-3)
        assert self._distance(world, signed=True) == pytest.approx(0.8, abs=1e-3)

    def test_signed_the_lane_s_left_is_positive(self, loaded_map: MapManager) -> None:
        left = _world(
            _on_lanelet("Ego", LANE, 50.0), _on_lanelet("npc1", LANE_LEFT, 50.0)
        )
        right = _world(
            _on_lanelet("Ego", LANE_LEFT, 50.0), _on_lanelet("npc1", LANE, 50.0)
        )

        to_the_left = self._distance(left, signed=True)
        to_the_right = self._distance(right, signed=True)

        assert to_the_left is not None and to_the_left > 2.5
        assert to_the_right == pytest.approx(-to_the_left, abs=1e-3)
        assert self._distance(right) == pytest.approx(to_the_left, abs=1e-3)

    def test_a_target_on_the_next_lanelet_is_projected_onto_the_lane(
        self, loaded_map: MapManager
    ) -> None:
        """Ahead of the source's lanelet, the target is read against the
        lanelet its lane continues onto, not the end of the source's."""
        ahead = _world(
            _on_lanelet("Ego", LANE, 100.0), _on_lanelet("npc1", LANE_NEXT, 10.0)
        )
        beside_ahead = _world(
            _on_lanelet("Ego", LANE, 100.0),
            target := _on_lanelet("npc1", LANE_LEFT_NEXT, 10.0),
        )

        assert self._distance(ahead) == pytest.approx(0.0, abs=1e-3)
        assert self._distance(beside_ahead) == pytest.approx(
            _t_on(target, LANE_NEXT), abs=1e-3
        )

    def test_it_follows_a_turn_where_the_entity_frame_does_not(
        self, loaded_map: MapManager
    ) -> None:
        """Two in one lane round a bend are nothing apart across it, and far
        apart across the source's heading."""
        world = _world(
            _on_lanelet("Ego", TURN, 5.0),
            _on_lanelet("npc1", TURN, lanelet_length(TURN) - 5.0),
        )
        entity_frame = EntityDistanceCondition(
            source="Ego",
            target="npc1",
            value=0.0,
            distance_type=RelativeDistanceType.LATERAL,
            label="entity",
        )

        assert self._distance(world) == pytest.approx(0.0, abs=1e-3)
        entity = entity_frame._measure(world)
        assert entity is not None and entity > 10.0

    def test_between_the_boxes_each_half_width_comes_off(
        self, loaded_map: MapManager
    ) -> None:
        world = _world(
            _on_lanelet("Ego", LANE, 50.0, half_width=1.0),
            _on_lanelet("npc1", LANE_LEFT, 50.0, half_width=0.9),
        )

        centres = self._distance(world)
        boxes = self._distance(world, edge_to_edge=True)
        signed = self._distance(
            _world(
                _on_lanelet("Ego", LANE_LEFT, 50.0, half_width=1.0),
                _on_lanelet("npc1", LANE, 50.0, half_width=0.9),
            ),
            edge_to_edge=True,
            signed=True,
        )

        assert centres is not None and boxes is not None
        assert boxes == pytest.approx(centres - 1.9, abs=1e-3)
        assert signed == pytest.approx(-boxes, abs=1e-3)

    def test_overlapping_boxes_are_nothing_apart(self, loaded_map: MapManager) -> None:
        world = _world(
            _on_lanelet("Ego", LANE, 50.0, half_width=1.0),
            _on_lanelet("npc1", LANE, 60.0, t=1.5, half_width=1.0),
        )

        assert self._distance(world, edge_to_edge=True) == 0.0

    def test_the_condition_fires_on_it(self, loaded_map: MapManager) -> None:
        """ "Beside, within half a lane": the issue's example."""
        beside = _world(
            _on_lanelet("Ego", LANE, 50.0), _on_lanelet("npc1", LANE, 55.0, t=1.0)
        )
        a_lane_over = _world(
            _on_lanelet("Ego", LANE, 50.0), _on_lanelet("npc1", LANE_LEFT, 50.0)
        )
        condition = self._condition(value=1.75, rule=ComparisonRule.LESS_THAN)

        result = condition.check(beside, 1.0)

        assert result is not None and result.passed
        assert "across lane" in result.message
        assert self._condition(value=1.75).check(a_lane_over, 1.0) is None

    def test_the_lane_goes_on_along_one_branch_of_a_fork(
        self, loaded_map: MapManager
    ) -> None:
        """Lanelet 2 has no way straight on: its lane goes on along the turn
        that turns least (551), and on onto 26, where a target is in it, and
        not round the right turns into 19 and 20, where a target read -26 m
        and -28 m against a sibling turn passing nearer.  All along 551 the
        other left turns, 467 and 392, overlap it, running its way 1.5 m off:
        a target there may be on any, and is not measured."""
        on_it = _world(
            _on_lanelet("Ego", CROSSING, 10.0), _on_lanelet("npc1", 26, 10.0)
        )
        on_either = _world(
            _on_lanelet("Ego", CROSSING, 10.0), _on_lanelet("npc1", 551, 10.0)
        )

        assert self._distance(on_it) == pytest.approx(0.0, abs=1e-3)
        assert self._distance(on_either) is None
        for lanelet_id in (LANE_LEFT, LANE):
            turned = _world(
                _on_lanelet("Ego", CROSSING, 10.0),
                _on_lanelet("npc1", lanelet_id, 10.0),
            )
            assert self._distance(turned) is None

    def test_a_target_beside_is_read_against_the_lanelet_it_lies_beside(
        self, loaded_map: MapManager
    ) -> None:
        """In the junction behind the source, beside the lanelet its lane
        runs back along straight, not beside the right turn that also leads
        into it (it read 3.71 m).  Further on, where that turn overlaps it,
        the target may be on either, and is not measured."""
        world = _world(
            _on_lanelet("Ego", LANE, 5.0),
            target := _on_lanelet("npc1", STRAIGHT_INTO_LANE_LEFT, 10.0),
        )
        on_either = _world(
            _on_lanelet("Ego", LANE, 5.0),
            _on_lanelet("npc1", STRAIGHT_INTO_LANE_LEFT, 15.0),
        )

        assert self._distance(world) == pytest.approx(_t_on(target, 396), abs=1e-3)
        assert self._distance(world) == pytest.approx(3.0, abs=0.1)
        assert self._distance(on_either) is None

    @pytest.mark.parametrize(
        ("lanelet_id", "s"),
        [
            pytest.param(CROSSING, 2.0, id="the-crossing-road-near"),
            pytest.param(CROSSING, 8.0, id="the-crossing-road"),
            pytest.param(CROSSING, 14.0, id="the-crossing-road-far"),
            pytest.param(RIGHT_INTO_LANE, 10.0, id="a-turn-in-from-it"),
            pytest.param(LEFT_INTO_CROSSING, 3.0, id="the-road-before-it"),
        ],
    )
    def test_a_road_user_on_the_crossing_road_is_not_in_the_lane(
        self, loaded_map: MapManager, lanelet_id: int, s: float
    ) -> None:
        """Behind the source the lane runs back straight on, not down every
        road that turns into it: these read 0 m."""
        world = _world(
            _on_lanelet("Ego", LANE, 5.0), _on_lanelet("npc1", lanelet_id, s)
        )

        assert self._distance(world) is None

    def test_another_branch_after_a_fork_is_not_in_the_lane(
        self, loaded_map: MapManager
    ) -> None:
        """On a left turn off the crossing road, a right turn off it is
        neither ahead, behind nor beside.  (The two right turns, 394 and 485,
        run side by side and overlap: which either is on is not known, so
        neither is measured from the other.)"""
        world = _world(
            _on_lanelet("Ego", 467, 15.0),
            _on_lanelet("npc1", RIGHT_INTO_LANE, 15.0),
        )
        side_by_side = _world(
            _on_lanelet("Ego", RIGHT_INTO_LANE_LEFT, 15.0),
            _on_lanelet("npc1", RIGHT_INTO_LANE, 15.0),
        )

        assert self._distance(world) is None
        assert self._distance(side_by_side) is None

    @pytest.mark.parametrize(
        "walking", [pytest.param(0.0, id="along"), pytest.param(180.0, id="against")]
    )
    @pytest.mark.parametrize(
        ("source", "crosswalk"),
        [
            # Crosswalk 606 crosses lanelet 340 34 m along it.
            pytest.param((340, 32.0), (606, None), id="340-606"),
            pytest.param((249, 91.19), (590, 3.0), id="249-590"),
            # Walkway 610 lies over a right turn, 568, that runs its way.
            pytest.param((568, 13.29), (610, 4.05), id="568-610"),
        ],
    )
    def test_a_pedestrian_on_a_crosswalk_is_not_in_the_lane(
        self,
        loaded_map: MapManager,
        source: "tuple[int, float]",
        crosswalk: "tuple[int, float | None]",
        walking: float,
    ) -> None:
        """Whichever way the pedestrian walks over it.  Against the way the
        crosswalk is drawn, it ran along no lanelet holding it, and was read
        against the road it is placed on (-0.53 m from 249); or along the
        turn under the walkway, and was read on that (-0.43 m from 568)."""
        crosswalk_id, s = crosswalk
        world = _world(
            _on_lanelet("Ego", *source),
            _on_lanelet(
                "npc1",
                crosswalk_id,
                lanelet_length(crosswalk_id) / 2.0 if s is None else s,
                yaw=walking,
            ),
        )

        assert self._distance(world) is None

    def test_a_target_across_its_lane_is_not_measured(
        self, loaded_map: MapManager
    ) -> None:
        """Facing along no lanelet holding it, a target is in no lane: not
        read against the lanelet it is placed on, whichever way that runs."""
        source = _on_lanelet("Ego", LANE, 50.0)
        along = _on_lanelet("npc1", LANE, 80.0, yaw=15.0)
        across = _on_lanelet("npc1", LANE, 80.0, yaw=90.0)

        assert self._distance(_world(source, along)) == pytest.approx(0.0, abs=1e-3)
        assert self._distance(_world(source, across)) is None

    @pytest.mark.parametrize(
        ("source", "target"),
        [
            pytest.param((1, 9.0), (568, 20.3, 0.6), id="1-568"),
            pytest.param((3013180, 3.0), (301034, 20.59, -0.6), id="3013180-301034"),
            pytest.param((67, 24.23), (466, 10.5, 0.6), id="67-466"),
            pytest.param((3001041, 18.0), (302, 3.04, 0.6), id="3001041-302"),
            pytest.param((3001062, 9.0), (301027, 4.5, 0.6), id="3001062-301027"),
        ],
    )
    def test_off_a_coarse_turn_s_centreline_the_overlap_is_still_seen(
        self,
        loaded_map: MapManager,
        source: "tuple[int, float]",
        target: "tuple[int, float, float]",
    ) -> None:
        """At a junction's exit or a fork's start, 0.6 m off a turn drawn in
        few segments, the target projects onto the neighbour of the segment
        it is beside, 23 to 29 degrees round: its own lanelet was dropped,
        and the one it overlaps read it (0.21 m to 1.1 m), as on the
        centreline it does not."""
        target_id, s, t = target
        on_centreline = _world(
            _on_lanelet("Ego", *source), _on_lanelet("npc1", target_id, s)
        )
        off_it = _world(
            _on_lanelet("Ego", *source), _on_lanelet("npc1", target_id, s, t)
        )

        assert self._distance(on_centreline) is None
        assert self._distance(off_it) is None

    @pytest.mark.parametrize(
        ("source", "target"),
        [
            pytest.param((1, 9.0), (568, 20.3), id="1-568"),
            pytest.param((3013180, 3.0), (301034, 20.59), id="3013180-301034"),
            pytest.param((67, 24.23), (466, 10.5), id="67-466"),
            pytest.param((3001041, 18.0), (302, 3.04), id="3001041-302"),
            pytest.param((3001062, 9.0), (301027, 4.5), id="3001062-301027"),
        ],
    )
    def test_further_off_the_turn_s_centreline_the_overlap_is_still_seen(
        self,
        loaded_map: MapManager,
        source: "tuple[int, float]",
        target: "tuple[int, float]",
    ) -> None:
        """From 0.6 m to 2.2 m off it, either side, wherever the target's own
        lanelet still holds it: past 1 m from the centreline it was dropped
        for being further off than the lanelet it overlaps, which read it
        (0.64 m from 1 at 1.1 m off 568, -0.17 m from 3013180)."""
        target_id, s = target
        read = []
        for tenth in range(6, 23):
            for t in (tenth / 10.0, -tenth / 10.0):
                npc = _on_lanelet("npc1", target_id, s, t)
                if not _held_by(npc, target_id):
                    continue
                across = self._distance(_world(_on_lanelet("Ego", *source), npc))
                if across is not None:
                    read.append((t, across))

        assert read == []

    @pytest.mark.parametrize(
        ("source", "target"),
        [
            pytest.param((302, 6.907), (300, 4.427, 1.05), id="302-300"),
            pytest.param(
                (3013054, 5.245), (3011988, 4.798, -1.2), id="3013054-3011988"
            ),
            pytest.param(
                (124358, 1.953), (124461, 2.687, 1.007, 0.36), id="124358-124461"
            ),
            pytest.param(
                (314, 8.785, 0.43, 2.8), (312, 16.162, 1.077, -7.02), id="314-312"
            ),
            pytest.param(
                (3001271, 32.317), (3001157, 6.942, 1.331, 3.88), id="3001271-3001157"
            ),
            pytest.param((3001307, 5.749), (564, 7.441, 1.232, -6.8), id="3001307-564"),
            pytest.param((3001312, 2.623), (564, 6.651, 1.125), id="3001312-564"),
            pytest.param((124214, 1.369), (124253, 8.586, 1.757), id="124214-124253"),
        ],
    )
    def test_a_target_straddling_an_overlap_is_not_read_on_the_other_lanelet(
        self,
        loaded_map: MapManager,
        source: "tuple[float, ...]",
        target: "tuple[float, ...]",
    ) -> None:
        """1 m to 1.8 m off its own centreline, where another lanelet
        overlaps its own: the target's lanelet is in no lane of the source's,
        but it was dropped for being over 1 m off, and the overlapping one
        read it (-0.93 m to 0.89 m)."""

        def placed(role: str, where: "tuple[float, ...]") -> MagicMock:
            lanelet_id, s, *rest = where
            t, yaw = (list(rest) + [0.0, 0.0])[:2]
            return _on_lanelet(role, int(lanelet_id), s, t, yaw=yaw)

        world = _world(placed("Ego", source), placed("npc1", target))

        assert self._distance(world) is None

    @pytest.mark.parametrize(
        ("source", "target"),
        [
            pytest.param((131, 7.85), (130, 7.85), id="131-130"),
            pytest.param((474, 6.0), (579, 6.0), id="474-579"),
            pytest.param((558, 2.7), (554, 2.7), id="558-554"),
            pytest.param((582, None), (584, None), id="582-584"),
            # Not its middle, where 124253 overlaps it, 1.4 m off.
            pytest.param((124214, 1.0), (124219, 1.05), id="124214-124219"),
            pytest.param((124229, None), (124224, None), id="124229-124224"),
        ],
    )
    def test_the_lane_ahead_does_not_come_back_round_beside_it(
        self,
        loaded_map: MapManager,
        source: "tuple[int, float | None]",
        target: "tuple[int, float | None]",
    ) -> None:
        """Followed down every branch, a lane came back round a block or a
        U-turn into the one beside it, and a target there read 0 m: a
        ``less_than 1.75`` fired for a car a lane over."""
        (source_id, source_s), (target_id, target_s) = source, target
        world = _world(
            _on_lanelet(
                "Ego",
                source_id,
                lanelet_length(source_id) / 2.0 if source_s is None else source_s,
            ),
            npc := _on_lanelet(
                "npc1",
                target_id,
                lanelet_length(target_id) / 2.0 if target_s is None else target_s,
            ),
        )

        across = self._distance(world)

        assert across is not None and across > 2.0
        assert across == pytest.approx(abs(_t_on(npc, source_id)), abs=0.05)
        assert (
            self._condition(value=1.75, rule=ComparisonRule.LESS_THAN).check(world, 1.0)
            is None
        )

    @pytest.mark.parametrize(
        ("source", "target"),
        [
            pytest.param((22, 10.5), (ONCOMING, 3.1), id="22-28"),
            pytest.param((563, 7.3), (3001276, 0.0), id="563-3001276"),
            # 311 merges into 306's lane with no neighbour relation.
            pytest.param((306, 7.2), (311, 18.6), id="306-311"),
        ],
    )
    def test_the_lane_the_other_way_is_not_read_as_on_it(
        self,
        loaded_map: MapManager,
        source: "tuple[int, float]",
        target: "tuple[int, float]",
    ) -> None:
        """These read 0 m, round the lane's wrap."""
        world = _world(_on_lanelet("Ego", *source), _on_lanelet("npc1", *target))

        assert self._distance(world) is None

    @pytest.mark.parametrize(
        ("source", "target", "across"),
        [
            pytest.param((145, 3.45), (146, 2.0), -3.0, id="145-146-2"),
            pytest.param((145, 3.45), (146, 5.0), -3.0, id="145-146-5"),
            pytest.param((145, 3.45), (146, 9.0), -3.0, id="145-146-9"),
            pytest.param((145, 3.45), (146, 12.0), -3.0, id="145-146-12"),
            pytest.param((141, None), (146, 2.0), -3.0, id="141-end-146"),
            # The two lanes draw apart there.
            pytest.param((113, 0.75), (112, 2.0), 4.0, id="113-112-2"),
            pytest.param((113, 0.75), (112, 5.0), 3.9, id="113-112-5"),
            pytest.param((113, 0.75), (112, 8.0), 3.7, id="113-112-8"),
        ],
    )
    def test_lanes_beside_cut_at_different_places_are_read(
        self,
        loaded_map: MapManager,
        source: "tuple[int, float | None]",
        target: "tuple[int, float]",
        across: float,
    ) -> None:
        """A car right beside, on a lanelet that is not beside the source's
        but beside the one before or after it: these read no measurement."""
        source_id, source_s = source
        world = _world(
            _on_lanelet(
                "Ego",
                source_id,
                lanelet_length(source_id) if source_s is None else source_s,
            ),
            _on_lanelet("npc1", *target),
        )

        assert self._distance(world, signed=True) == pytest.approx(across, abs=0.15)

    @pytest.mark.parametrize(
        ("source", "target"),
        [
            # 485 turns right off 2: 2 is its lane behind it.  (At 15 m its
            # sibling 394 overlaps it, 1.5 m off.)
            pytest.param((RIGHT_INTO_LANE, 16.0), (CROSSING, 10.0), id="behind"),
        ],
    )
    def test_a_vehicle_behind_on_a_turn_is_in_the_lane(
        self,
        loaded_map: MapManager,
        source: "tuple[int, float]",
        target: "tuple[int, float]",
    ) -> None:
        """Where no other lanelet could hold either, the lane behind a turn
        is the road it turns off."""
        world = _world(_on_lanelet("Ego", *source), _on_lanelet("npc1", *target))

        assert self._distance(world) == pytest.approx(0.0, abs=0.05)

    @pytest.mark.parametrize(
        ("source", "target"),
        [
            # The source placed on 396, which 485 overlaps as it ends.
            pytest.param(
                (RIGHT_INTO_LANE, 23.8), (RIGHT_INTO_LANE, 15.0), id="overlap"
            ),
            # The target placed on 394, which 485 overlaps as it starts.
            pytest.param((RIGHT_INTO_LANE, 13.4), (RIGHT_INTO_LANE, 3.0), id="same"),
        ],
    )
    def test_on_overlapping_lanelets_of_a_turn_nothing_is_measured(
        self,
        loaded_map: MapManager,
        source: "tuple[int, float]",
        target: "tuple[int, float]",
    ) -> None:
        """Where the lanelets of a turn overlap, either may be on either: the
        lanes built from them do not all read the target, and it is not
        measured (they read 0 m, chosen between)."""
        world = _world(_on_lanelet("Ego", *source), _on_lanelet("npc1", *target))

        assert self._distance(world) is None

    @pytest.mark.parametrize(
        ("source", "target"),
        [
            # Each source is on the straight lanelet a turn overlaps as it
            # ends; the target on the road the turn comes from.
            pytest.param((320, 38.0), (127, 14.75), id="320-127"),
            pytest.param((424, 49.0), (44, 20.0), id="424-44"),
            pytest.param((575, 24.8), (85, 10.0), id="575-85"),
            pytest.param((502, 52.8), (178, 15.1), id="502-178"),
            # Here the source is on the turn, 485, but where it overlaps 396
            # nothing says so: behind it is as ambiguous, and not measured.
            pytest.param((RIGHT_INTO_LANE, 23.8), (CROSSING, 10.0), id="485-overlap-2"),
            # The source near a junction's exit; the target at the start of
            # a turn that merges into the same exit (they read about 0 m).
            pytest.param((343, 29.6), (483, 2.0), id="343-483"),
            pytest.param((483, 34.4), (343, 2.0), id="483-343"),
            pytest.param((344, 30.2), (484, 2.0), id="344-484"),
            pytest.param((439, 36.8), (430, 2.0), id="439-430"),
            pytest.param((430, 29.0), (439, 2.0), id="430-439"),
            pytest.param((124424, 10.8), (568, 2.0), id="124424-568"),
            pytest.param((441, 17.67), (377, 2.11), id="441-377"),
            pytest.param((457, 20.8), (461, 2.05), id="457-461"),
            pytest.param((574, 25.32), (363, 2.1), id="574-363"),
            pytest.param((426, 27.79), (424, 2.09), id="426-424"),
            pytest.param((462, 36.54), (455, 2.18), id="462-455"),
        ],
    )
    def test_at_a_junction_exit_the_road_a_turn_comes_from_is_not_in_the_lane(
        self,
        loaded_map: MapManager,
        source: "tuple[int, float]",
        target: "tuple[int, float]",
    ) -> None:
        """Through the turn overlapping the source, a car on the crossing
        approach, or at the start of a turn merging into the same exit, read
        0 m: one of the lanelets holding the source was chosen."""
        world = _world(_on_lanelet("Ego", *source), _on_lanelet("npc1", *target))

        across = self._distance(world)

        assert across is None or across > 1.75
        assert (
            self._condition(value=1.75, rule=ComparisonRule.LESS_THAN).check(world, 1.0)
            is None
        )

    @pytest.mark.parametrize(
        ("source", "target"),
        [
            # The source placed on the sibling branch, 341.
            pytest.param((342, 0.7), (342, 17.5), id="342"),
            # The source placed on 312.
            pytest.param((314, 25.4), (314, 14.0), id="314"),
            # Read through the sibling branch, 3002199.
            pytest.param((3012728, 0.0), (3012728, None), id="3012728"),
        ],
    )
    def test_at_a_fork_s_start_where_the_branches_overlap_nothing_is_measured(
        self,
        loaded_map: MapManager,
        source: "tuple[int, float]",
        target: "tuple[int, float | None]",
    ) -> None:
        """Where a fork's branches overlap, the source was read against the
        branch it is placed on, and a target on its own lanelet a lane over
        (2.3 m, 0.7 m, -2.9 m).  Which branch it is on is not known there."""
        target_id, target_s = target
        world = _world(
            _on_lanelet("Ego", *source),
            _on_lanelet(
                "npc1",
                target_id,
                lanelet_length(target_id) * 0.94 if target_s is None else target_s,
            ),
        )

        assert self._distance(world) is None

    @pytest.mark.parametrize(
        ("source", "target", "yaw"),
        [
            pytest.param((172, 10.0), (178, 7.8), 4.0, id="172-178"),
            pytest.param((172, 10.0), (177, 7.8), 4.0, id="172-177"),
            pytest.param((240, 6.8), (244, 12.0), 2.0, id="240-244"),
            pytest.param((116, 5.8), (118, 20.0), -4.0, id="116-118"),
        ],
    )
    def test_at_a_fork_a_few_degrees_of_yaw_do_not_choose_the_branch(
        self,
        loaded_map: MapManager,
        source: "tuple[int, float]",
        target: "tuple[int, float]",
        yaw: float,
    ) -> None:
        """The branch the source faces most nearly was its lane: 2 to 4
        degrees of yaw read a car on the other branch's way on as in it."""
        world = _world(
            _on_lanelet("Ego", *source, yaw=yaw), _on_lanelet("npc1", *target)
        )

        across = self._distance(world)

        assert across is None or across > 1.75

    @pytest.mark.parametrize("source_s", [2.7, 4.0, 5.5, 6.8, 8.1])
    def test_at_a_fork_s_start_the_lane_beside_a_sibling_branch_is_not_read(
        self, loaded_map: MapManager, source_s: float
    ) -> None:
        """On 485 where it leaves the crossing road with its siblings, a car
        in 19 read 0 m; and on 299, a car on 125 or 124, up to 150 m on."""
        for target in ((LANE_LEFT, 2.0), (LANE_LEFT, 10.0)):
            world = _world(
                _on_lanelet("Ego", RIGHT_INTO_LANE, source_s),
                _on_lanelet("npc1", *target),
            )
            across = self._distance(world)
            assert across is None or across > 1.75
        for target_id in (125, 124):
            for fraction in (0.05, 0.25, 0.5):
                world = _world(
                    _on_lanelet("Ego", 299, source_s - 2.0),
                    _on_lanelet(
                        "npc1", target_id, lanelet_length(target_id) * fraction
                    ),
                )
                across = self._distance(world)
                assert across is None or across > 1.75

    @pytest.mark.parametrize("target", [276, 277])
    def test_the_lane_is_cut_where_it_has_turned_back_from_the_source(
        self, loaded_map: MapManager, target: int
    ) -> None:
        """290 is a turn: cut where the lane turned 135 degrees from its
        middle, the lane ahead ran on round the U-turn and read the lanes
        beside the source (0 m and 3.2 m).  The turning is from the way the
        source faces."""
        world = _world(_on_lanelet("Ego", 290, 10.0), _on_lanelet("npc1", target, 22.7))

        assert self._distance(world) is None

    def test_no_road_a_junction_exit_s_turns_come_from_is_in_its_lane(
        self, loaded_map: MapManager
    ) -> None:
        """At 90 % of each straight lanelet a left or right turn overlaps, a
        target in the middle of the turn's lanelet behind is not in the lane
        -- unless that is the lane behind the source, or one beside it."""
        graph = loaded_map.routing_graph
        layer = loaded_map.lanelet_map.laneletLayer

        def turn_of(lanelet: Any) -> str:
            attributes = lanelet.attributes
            if TURN_DIRECTION_TAG not in attributes:
                return ""
            return str(attributes[TURN_DIRECTION_TAG])

        wrong = []
        pairs = 0
        for lanelet in layer:
            if turn_of(lanelet) != "straight":
                continue
            source_id = int(lanelet.id)
            source = to_carla_world(
                Lanelet2Pose(lanelet_id=source_id, s=lanelet_length(source_id) * 0.9)
            )
            behind: "set[int]" = set()
            for previous in graph.previous(lanelet, False):
                behind |= lane_distance._beside(int(previous.id))
            here = lane_distance.carla_xy_to_map(
                source.x, source.y, loaded_map.mgrs_offset
            )
            for holding in lane_distance._holding(*here, source_id):
                if holding == source_id or turn_of(layer[holding]) not in (
                    "left",
                    "right",
                ):
                    continue
                for previous in graph.previous(layer[holding], False):
                    target_id = int(previous.id)
                    if target_id in behind:
                        continue
                    pairs += 1
                    target = to_carla_world(
                        Lanelet2Pose(
                            lanelet_id=target_id, s=lanelet_length(target_id) / 2.0
                        )
                    )
                    across = lane_distance.lane_lateral(source, target)
                    if across is not None and abs(across.offset) <= 1.75:
                        wrong.append((source_id, holding, target_id, across.offset))

        assert pairs > 100
        assert wrong == []

    def test_a_target_on_a_lanelet_after_a_fork_is_never_a_lane_over(
        self, loaded_map: MapManager
    ) -> None:
        """On every lanelet that starts a branch of a fork, where the
        branches overlap: a target further along the same lanelet is in the
        source's lane, or not measured -- never a lane over."""
        graph = loaded_map.routing_graph
        wrong = []
        pairs = 0
        for lanelet in loaded_map.lanelet_map.laneletLayer:
            if not any(
                len(graph.following(previous, False)) > 1
                for previous in graph.previous(lanelet, False)
            ):
                continue
            lanelet_id = int(lanelet.id)
            length = lanelet_length(lanelet_id)
            if length < 4.0:
                continue
            source = to_carla_world(
                Lanelet2Pose(lanelet_id=lanelet_id, s=min(0.5, length * 0.05))
            )
            for fraction in (0.5, 0.94):
                target = to_carla_world(
                    Lanelet2Pose(lanelet_id=lanelet_id, s=length * fraction)
                )
                pairs += 1
                across = lane_distance.lane_lateral(source, target)
                if across is not None and abs(across.offset) > 0.05:
                    wrong.append((lanelet_id, fraction, across.offset))

        assert pairs > 500
        assert wrong == []

    def test_no_turn_merging_into_a_junction_s_exit_is_in_the_lane(
        self, loaded_map: MapManager
    ) -> None:
        """Near the end of each lanelet that merges with another into a
        junction's exit, a target at the start of the other -- not a lane
        beside -- is not in the source's lane."""
        graph = loaded_map.routing_graph
        wrong = []
        pairs = 0
        for lanelet in loaded_map.lanelet_map.laneletLayer:
            merging = [int(previous.id) for previous in graph.previous(lanelet, False)]
            for source_id in merging:
                source = to_carla_world(
                    Lanelet2Pose(
                        lanelet_id=source_id, s=lanelet_length(source_id) * 0.9
                    )
                )
                for target_id in merging:
                    if target_id == source_id or target_id in lane_distance._beside(
                        source_id
                    ):
                        continue
                    for start in (1.0, 2.0):
                        pairs += 1
                        target = to_carla_world(
                            Lanelet2Pose(
                                lanelet_id=target_id,
                                s=min(start, lanelet_length(target_id) / 2.0),
                            )
                        )
                        across = lane_distance.lane_lateral(source, target)
                        if across is not None and abs(across.offset) <= 1.75:
                            wrong.append((source_id, target_id, start, across.offset))

        assert pairs > 500
        assert wrong == []

    def test_no_few_degrees_of_yaw_put_a_fork_s_other_way_on_in_the_lane(
        self, loaded_map: MapManager
    ) -> None:
        """On each branch of a fork, facing 2 or 4 degrees either way of it:
        a target on the way on from another branch, not the source's lane or
        a lane beside it, is not in the lane."""
        graph = loaded_map.routing_graph
        layer = loaded_map.lanelet_map.laneletLayer
        wrong = []
        pairs = 0
        for fork in layer:
            branches = [int(branch.id) for branch in graph.following(fork, False)]
            if len(branches) < 2:
                continue
            for source_id in branches:
                lane: "set[int]" = set()
                for lanelet_id in lane_distance._chain(source_id).ids:
                    lane |= lane_distance._beside(lanelet_id)
                for other in branches:
                    if other == source_id:
                        continue
                    for way_on in graph.following(layer[other], False):
                        target_id = int(way_on.id)
                        if target_id in lane:
                            continue
                        target = _facing(
                            target_id, min(7.8, lanelet_length(target_id) / 2.0)
                        )
                        for s in (2.0, 8.0):
                            if s > lanelet_length(source_id):
                                continue
                            for yaw in (-4.0, -2.0, 2.0, 4.0):
                                pairs += 1
                                across = lane_distance.lane_lateral(
                                    _facing(source_id, s, yaw), target
                                )
                                if across is not None and abs(across.offset) <= 1.75:
                                    wrong.append(
                                        (source_id, target_id, s, yaw, across.offset)
                                    )

        assert pairs > 1000
        assert wrong == []

    def test_a_few_degrees_of_yaw_do_not_move_a_target_in_the_lane(
        self, loaded_map: MapManager
    ) -> None:
        """Facing 4 degrees either way of its lanelet, a target on the same
        lanelet, or on its only way on, is in the lane or not measured --
        never read off it."""
        graph = loaded_map.routing_graph
        wrong = []
        pairs = 0
        for lanelet in loaded_map.lanelet_map.laneletLayer:
            lanelet_id = int(lanelet.id)
            length = lanelet_length(lanelet_id)
            if length < 4.0:
                continue
            ways_on = list(graph.following(lanelet, False))
            targets = [(lanelet_id, length * 0.9)]
            if len(ways_on) == 1:
                way_on = int(ways_on[0].id)
                targets.append((way_on, min(3.0, lanelet_length(way_on) / 2.0)))
            for yaw in (-4.0, 4.0):
                source = _facing(lanelet_id, length * 0.1, yaw)
                for target_id, s in targets:
                    pairs += 1
                    across = lane_distance.lane_lateral(source, _facing(target_id, s))
                    if across is not None and abs(across.offset) > 0.3:
                        wrong.append((lanelet_id, target_id, yaw, across.offset))

        assert pairs > 2000
        assert wrong == []

    @pytest.mark.parametrize("fraction", [0.25, 0.5])
    def test_every_lane_beside_reads_its_offset(
        self, loaded_map: MapManager, fraction: float
    ) -> None:
        """Over every pair of lanelets the routing graph puts side by side: a
        target abreast of the source reads its offset from the source's
        lanelet, about a lane's width -- or, where another lanelet overlaps
        either there (a fork's start, a merge), nothing."""
        graph = loaded_map.routing_graph
        wrong = []
        pairs = 0
        unknown = 0
        for lanelet in loaded_map.lanelet_map.laneletLayer:
            for beside in (
                graph.left(lanelet),
                graph.right(lanelet),
                graph.adjacentLeft(lanelet),
                graph.adjacentRight(lanelet),
            ):
                if beside is None:
                    continue
                source_id, target_id = int(lanelet.id), int(beside.id)
                source = _on_lanelet(
                    "Ego", source_id, lanelet_length(source_id) * fraction
                )
                location = source.get_location()
                abreast = project_onto_lanelet(
                    CarlaWorldPose(x=location.x, y=location.y, z=location.z),
                    target_id,
                ).s
                target = _on_lanelet("npc1", target_id, abreast)
                pairs += 1
                across = self._distance(_world(source, target), signed=True)
                expected = _t_on(target, source_id)
                if across is None and (_ambiguous(source) or _ambiguous(target)):
                    unknown += 1
                elif across is None or abs(across - expected) > 0.05:
                    wrong.append((source_id, target_id, across, expected))

        assert pairs > 500
        assert wrong == []
        # Under an eighth: a lanelet overlapping either, running its way,
        # may be the one it is on however far off its centreline.
        assert unknown < pairs // 8

    @pytest.mark.parametrize(
        "where",
        [
            pytest.param((ONCOMING, 30.0), id="the-lane-the-other-way"),
            pytest.param((36, 100.0), id="another-road"),
            pytest.param((4, 100.0), id="far-away"),
        ],
    )
    def test_a_target_in_no_lane_beside_is_not_measured(
        self, loaded_map: MapManager, where: "tuple[int, float]"
    ) -> None:
        """As along the road for two no chain of roads joins: no answer, so
        the condition does not hold, rather than a number from elsewhere."""
        lanelet_id, s = where
        world = _world(
            _on_lanelet("Ego", LANE, 50.0), _on_lanelet("npc1", lanelet_id, s)
        )

        assert self._distance(world) is None
        assert (
            self._condition(value=1000.0, rule=ComparisonRule.LESS_THAN).check(
                world, 1.0
            )
            is None
        )

    def test_without_a_map_it_says_so_once(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        saved_instance = MapManager._instance
        saved_flag = lane_distance._warned_without_map
        MapManager._instance = None
        lane_distance._warned_without_map = False
        try:
            with caplog.at_level("WARNING"):
                for _ in range(3):
                    result = lane_distance.lane_lateral(
                        CarlaWorldPose(x=0.0, y=0.0, z=0.0, yaw=0.0),
                        CarlaWorldPose(x=20.0, y=0.0, z=0.0, yaw=0.0),
                    )
        finally:
            MapManager._instance = saved_instance
            lane_distance._warned_without_map = saved_flag

        assert result is None
        assert caplog.text.count("needs a loaded map") == 1

    def test_another_runtime_error_is_not_taken_for_no_map(
        self,
        loaded_map: MapManager,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """With a map loaded, a ``RuntimeError`` from reading it is a pose
        that could not be located, not a map that is missing."""

        def fail(*_args: object) -> "list[int]":
            raise RuntimeError("not about the map")

        monkeypatch.setattr(lane_distance, "_candidates", fail)
        monkeypatch.setattr(lane_distance, "_warned_without_map", False)
        with caplog.at_level("WARNING"):
            result = lane_distance.lane_lateral(
                _facing(LANE, 50.0), _facing(LANE, 80.0)
            )

        assert result is None
        assert "needs a loaded map" not in caplog.text
        assert lane_distance._warned_without_map is False

    @pytest.mark.parametrize(
        ("source", "target", "across"),
        [
            pytest.param((LANE, 50.0, -0.3), (LANE, 80.0, 0.5), 0.8, id="ahead"),
            pytest.param((LANE, 80.0, -0.3), (LANE, 50.0, 0.5), 0.8, id="behind"),
            pytest.param((LANE, 100.0), (LANE_NEXT, 10.0, 0.4), 0.4, id="next"),
            pytest.param((LANE, 50.0), (LANE_LEFT, 50.0), None, id="left"),
            pytest.param((LANE_LEFT, 50.0), (LANE, 50.0), None, id="right"),
            pytest.param((LANE, 100.0), (LANE_LEFT_NEXT, 10.0), None, id="left-next"),
            pytest.param((145, 3.45), (146, 5.0), None, id="145-146"),
        ],
    )
    def test_only_in_its_lane_a_lane_beside_is_not_measured(
        self,
        loaded_map: MapManager,
        source: "tuple[Any, ...]",
        target: "tuple[Any, ...]",
        across: "float | None",
    ) -> None:
        """What ssv2 reads by its default routing, which changes no lanes: a
        target in the source's lane, ahead or behind, is measured; one a
        lane over has no route to it, and is not (145 -> 146 read -2.99 m,
        and "lessThan 1.75" fired at once)."""
        world = _world(_on_lanelet("Ego", *source), _on_lanelet("npc1", *target))

        reading = self._distance(world, signed=True, in_its_lane=True)

        if across is None:
            assert reading is None
            assert (
                self._condition(
                    value=1.75,
                    rule=ComparisonRule.LESS_THAN,
                    signed=True,
                    in_its_lane=True,
                ).check(world, 1.0)
                is None
            )
        else:
            assert reading == pytest.approx(across, abs=1e-3)
        assert self._distance(world, signed=True) is not None

    def test_past_where_the_lane_is_followed_is_not_measured(
        self, loaded_map: MapManager, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A target in the lane further ahead than a lane is followed is not
        read against the end of the last lanelet reached."""
        source = to_carla_world(Lanelet2Pose(lanelet_id=LANE, s=100.0))
        target = to_carla_world(Lanelet2Pose(lanelet_id=LANE_NEXT, s=10.0))
        assert lane_distance.lane_lateral(source, target) is not None

        monkeypatch.setattr(lane_distance, "_MAX_CHAIN_METRES", 0.0)
        monkeypatch.setattr(lane_distance, "_lanelet_caches_for", None)

        assert lane_distance.lane_lateral(source, target) is None


# ---------------------------------------------------------------------------
# Across connected roads
# ---------------------------------------------------------------------------

#: A chain of three roads the fixture joins end to end, and their lengths.
#: The middle one is 23 m long, which is the point: an OpenDRIVE map is cut
#: into roads far shorter than a following distance, so a leader 20 m ahead is
#: routinely on the next road rather than this one.
CHAIN = ("151", "153", "152")


#: An ordinary road and a connecting road linked from one side only: road 127
#: names junction 1000 as its successor, and only 416, a connecting road of
#: that junction, names the other as a road (127, at its end).
ONE_SIDED = ("127", "416")


def _chain_lengths() -> "tuple[float, float, float]":
    lengths = tuple(lane_distance._road_length(road) for road in CHAIN)
    assert all(length is not None for length in lengths), CHAIN
    return lengths  # type: ignore[return-value]


class TestAcrossConnectedRoads:
    """The case measuring within one road answers ``None`` to.

    Not an edge case: on this fixture the median road is about 30 m and
    three quarters are under 50 m, so this is where most following scenarios live.
    """

    def test_the_next_road_along_is_measured_not_refused(
        self, loaded_map: MapManager
    ) -> None:
        first, _, _ = CHAIN
        length, _, _ = _chain_lengths()
        behind = _at(length - 5.0, road=first)
        ahead = _at(7.0, road=CHAIN[1])

        assert lane_separation(behind, ahead) == pytest.approx(12.0, abs=0.1)

    def test_the_walk_carries_on_over_several_roads(
        self, loaded_map: MapManager
    ) -> None:
        first, middle, last = CHAIN
        first_length, middle_length, _ = _chain_lengths()
        behind = _at(first_length - 5.0, road=first)
        ahead = _at(3.0, road=last)

        assert lane_separation(behind, ahead) == pytest.approx(
            5.0 + middle_length + 3.0, abs=0.1
        )

    def test_a_separation_reads_the_same_from_either_end(
        self, loaded_map: MapManager
    ) -> None:
        """Which vehicle is asked must not change the answer.

        Worth pinning rather than assuming: a road-to-road link is usually
        written from one side only, because OpenDRIVE has a road adjoining a
        junction name the junction rather than the road beyond it.  On this
        fixture about four in five road-to-road successors have no matching
        road predecessor, so a walk that trusted each road's own
        ``predecessor`` would measure one way and refuse the other.

        Both kinds of link are read: :data:`ONE_SIDED`, which only the
        connecting road writes, and the chain, which the fixture links from
        both sides.
        """
        road, connecting = ONE_SIDED
        roads = loaded_map.road_network.roads
        # The pair still has to be the case this test is about.
        road_link = roads[road].xml.find("link/successor")
        connecting_link = roads[connecting].xml.find("link/predecessor")
        assert road_link is not None and connecting_link is not None
        assert road_link.attrib["elementType"] == "junction"
        assert road_link.attrib["elementId"] == roads[connecting].xml.get("junction")
        assert connecting_link.attrib["elementType"] == "road"
        assert connecting_link.attrib["elementId"] == road

        first, middle, _ = CHAIN
        first_length, _, _ = _chain_lengths()
        road_length = lane_distance._road_length(road)
        assert road_length is not None
        for behind, ahead in (
            (_at(road_length - 5.0, road=road), _at(4.0, road=connecting)),
            (_at(first_length - 5.0, road=first), _at(7.0, road=middle)),
        ):
            there = lane_separation(behind, ahead)
            back = lane_separation(ahead, behind)
            assert there is not None and back is not None
            assert there == pytest.approx(back)

    def test_a_gap_over_the_join_keeps_its_sign(self, loaded_map: MapManager) -> None:
        first, middle, _ = CHAIN
        first_length, _, _ = _chain_lengths()
        behind = _at(first_length - 5.0, road=first)
        ahead = _at(7.0, road=middle)
        ux, uy = _towards(behind, _at(first_length - 4.0, road=first))

        assert lane_gap(behind, ux * 10, uy * 10, ahead) == pytest.approx(12.0, abs=0.1)
        # Same pair, driving the other way: the leader is now behind.
        assert lane_gap(behind, -ux * 10, -uy * 10, ahead) == pytest.approx(
            -12.0, abs=0.1
        )

    def test_a_closing_speed_over_the_join_is_the_along_road_difference(
        self, loaded_map: MapManager
    ) -> None:
        """Each road numbers ``s`` its own way, so the two speeds are put on
        the axis running from the source to the target before subtracting."""
        first, middle, _ = CHAIN
        first_length, _, _ = _chain_lengths()
        behind = _at(first_length - 5.0, road=first)
        ahead = _at(7.0, road=middle)
        ux, uy = _towards(behind, _at(first_length - 4.0, road=first))
        tx, ty = _towards(ahead, _at(8.0, road=middle))

        # Closing on a parked car at the follower's own along-road speed.
        assert lane_closing_speed(
            behind, ux * 10, uy * 10, ahead, 0.0, 0.0
        ) == pytest.approx(10.0, abs=0.1)
        # Keeping pace over the join: barely closing at all.
        assert lane_closing_speed(
            behind, ux * 10, uy * 10, ahead, tx * 10, ty * 10
        ) == pytest.approx(0.0, abs=0.1)

    def test_a_pair_further_apart_than_a_scenario_asks_about_is_refused(
        self, loaded_map: MapManager
    ) -> None:
        """The walk is bounded, so a map cannot be searched indefinitely."""
        first, _, _ = CHAIN
        assert lane_separation(_at(0.0, road=first), _at(200.0, road="2")) is None


# ---------------------------------------------------------------------------
# Junctions
# ---------------------------------------------------------------------------

#: An ordinary road, and the connecting road inside a junction it leads onto.
#: `127` leaves by its `end` into `416`, which belongs to junction `1000`.
APPROACH, CONNECTING, JUNCTION_OF_CONNECTING = "127", "416", "1000"

#: A road whose `end` two roads claim: two connecting roads of the junction it
#: leads into, one per way out.  Which of them a single-edge graph kept was the
#: order they happened to appear in the file.
FORK = "100"
FORK_ONE_WAY = "545"
FORK_OTHER_WAY = "546"


class TestThroughAJunction:
    """A junction is measured, and every measurement says whether it crossed one.

    A connecting road is an ordinary ``<road>`` carrying ``junction="<id>"`` --
    504 of this fixture's 801 -- and it names its incoming and outgoing roads as
    roads, so a chain reaches it like any other.  Refusing there would refuse
    the measurement inside an intersection, which is one a scenario legitimately
    wants.

    What a junction cannot settle is which way out a vehicle takes, so that is
    reported rather than hidden: the shortest chain answers, and
    ``across_junctions=False`` is how a caller that must not have a turn chosen
    for it declines.
    """

    def _road_length(self, loaded_map: MapManager, road: str) -> float:
        return float(loaded_map.road_network.roads[road].xml.attrib["length"])

    def test_a_connecting_road_is_reached_and_not_refused(
        self, loaded_map: MapManager
    ) -> None:
        approach_length = self._road_length(loaded_map, APPROACH)
        before = _at(approach_length - 3.0, road=APPROACH)
        inside = _at(3.0, road=CONNECTING)

        assert lane_separation(before, inside) == pytest.approx(6.0, abs=0.5)

    def test_it_reports_having_crossed_one(self, loaded_map: MapManager) -> None:
        approach_length = self._road_length(loaded_map, APPROACH)
        reach = lane_distance._reach(
            OpenDrivePose(road_id=APPROACH, lane_id=-1, s=approach_length - 3.0, t=0.0),
            OpenDrivePose(road_id=CONNECTING, lane_id=-1, s=3.0, t=0.0),
        )

        assert reach is not None
        assert reach.through_junction is True

    def test_a_caller_that_must_not_have_a_turn_chosen_can_refuse(
        self, loaded_map: MapManager
    ) -> None:
        approach_length = self._road_length(loaded_map, APPROACH)
        before = _at(approach_length - 3.0, road=APPROACH)
        inside = _at(3.0, road=CONNECTING)

        assert lane_separation(before, inside) is not None
        assert lane_separation(before, inside, across_junctions=False) is None

    def test_two_on_one_connecting_road_cross_nothing_and_always_measure(
        self, loaded_map: MapManager
    ) -> None:
        """Being *inside* a junction is not an approximation: no turn was taken.

        So refusing junction crossings must not refuse this, which is exactly
        the measurement an intersection scenario is about.
        """
        length = self._road_length(loaded_map, CONNECTING)
        near, far = _at(1.0, road=CONNECTING), _at(length - 1.0, road=CONNECTING)

        both_ways = (
            lane_separation(near, far),
            lane_separation(near, far, across_junctions=False),
        )

        assert both_ways[0] == pytest.approx(length - 2.0, abs=0.5)
        assert both_ways[1] == both_ways[0]

    def test_an_ordinary_chain_does_not_claim_to_have_crossed_one(
        self, loaded_map: MapManager
    ) -> None:
        first, middle, _ = CHAIN
        first_length, _, _ = _chain_lengths()
        reach = lane_distance._reach(
            OpenDrivePose(road_id=first, lane_id=-1, s=first_length - 5.0, t=0.0),
            OpenDrivePose(road_id=middle, lane_id=-1, s=7.0, t=0.0),
        )

        assert reach is not None
        assert reach.through_junction is False


class TestEveryWayOnIsWalked:
    """A fork offers more than one road, and all of them must be reachable.

    Regression: the graph held one road per ``(road, end)`` and kept whichever
    the file listed first, which left about one in four of the ways on this
    fixture unreachable.
    A vehicle straight ahead was measured and one through the junction was not,
    an asymmetry no scenario author could see or control.
    """

    def test_both_branches_of_a_fork_are_reachable(
        self, loaded_map: MapManager
    ) -> None:
        """Asked of the walk directly: whether the walk *reaches* a road is the
        walk's own property, and that is what the single-edge graph got wrong.
        """

        def reaches(target: str) -> bool:
            length = float(loaded_map.road_network.roads[target].xml.attrib["length"])
            return (
                lane_distance._reach(
                    OpenDrivePose(road_id=FORK, lane_id=-1, s=3.0, t=0.0),
                    OpenDrivePose(
                        road_id=target, lane_id=-1, s=min(3.0, length / 2), t=0.0
                    ),
                )
                is not None
            )

        assert reaches(FORK_ONE_WAY)
        assert reaches(FORK_OTHER_WAY)

    def test_a_node_with_two_ways_on_keeps_both(self, loaded_map: MapManager) -> None:
        ways = lane_distance._link_graph()[(FORK, "end")]

        assert {road for road, _ in ways} >= {FORK_ONE_WAY, FORK_OTHER_WAY}


class TestTheShortestChainAnswers:
    """Where two chains reach the target, distance decides -- not file order.

    Driven against a hand-built graph rather than the fixture: the property is
    about the search, and a fixture that happens to have a diamond in it would
    pin the fixture as much as the search.
    """

    @pytest.fixture
    def _diamond(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """``A`` forks onto a long way and a short way, both reaching ``Z``.

        The long way is listed first, so a search that took the first branch it
        was offered would answer with it.
        """
        graph = {
            ("A", "end"): (("LONG", "start"), ("SHORT", "start")),
            ("LONG", "end"): (("Z", "start"),),
            ("SHORT", "end"): (("Z", "start"),),
        }
        lengths = {"A": 10.0, "LONG": 100.0, "SHORT": 5.0, "Z": 50.0}
        monkeypatch.setattr(lane_distance, "_link_graph", lambda: graph)
        monkeypatch.setattr(lane_distance, "_junction_roads", frozenset)
        monkeypatch.setattr(
            lane_distance, "_road_length", lambda road_id: lengths.get(str(road_id))
        )

    def test_the_short_way_round_is_the_answer(self, _diamond: None) -> None:
        reach = lane_distance._reach(
            OpenDrivePose(road_id="A", lane_id=-1, s=4.0, t=0.0),
            OpenDrivePose(road_id="Z", lane_id=-1, s=8.0, t=0.0),
        )

        assert reach is not None
        # 6 m to the end of A, 5 m over SHORT, 8 m into Z.
        assert reach.distance == pytest.approx(19.0)

    def test_a_junction_on_the_short_way_is_reported(
        self, _diamond: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            lane_distance, "_junction_roads", lambda: frozenset({"SHORT"})
        )

        reach = lane_distance._reach(
            OpenDrivePose(road_id="A", lane_id=-1, s=4.0, t=0.0),
            OpenDrivePose(road_id="Z", lane_id=-1, s=8.0, t=0.0),
        )

        assert reach is not None
        assert reach.distance == pytest.approx(19.0)
        assert reach.through_junction is True


def _xodr_network(xml: str) -> OpenDriveNetwork:
    """The road network of *xml*, each road's reference line a stand-in."""
    import numpy as np
    from lxml import etree

    from autoware_carla_scenario.maps.road_network import OpenDriveRoad, ReferenceLine

    root = etree.fromstring(xml)
    line = ReferenceLine(np.array([[0.0, 0.0], [1.0, 0.0]]), np.zeros(2))
    return OpenDriveNetwork(
        root, {road.get("id"): OpenDriveRoad(road, line) for road in root.iter("road")}
    )


_MAP_A = """<OpenDRIVE>
  <road id="1"><link><successor elementType="road" elementId="2"/></link></road>
  <road id="2" junction="-1"/>
</OpenDRIVE>"""
_MAP_B = """<OpenDRIVE>
  <road id="1"><link><successor elementType="road" elementId="7"/></link></road>
  <road id="7" junction="5"/>
</OpenDRIVE>"""


class TestCachesFollowTheLoadedNetwork:
    """A new road network gets its own link graph and junction roads, even
    one that takes the old network's ``id`` once that is freed (#670)."""

    @pytest.fixture
    def holder(self, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
        holder = MagicMock()
        monkeypatch.setattr(MapManager, "get_instance", classmethod(lambda cls: holder))
        monkeypatch.setattr(lane_distance, "_links_for", None)
        monkeypatch.setattr(lane_distance, "_junction_roads_for", None)
        # Every network has the same id, as one allocated at a freed
        # network's address does: only identity tells them apart.
        monkeypatch.setattr(lane_distance, "id", lambda _obj: 1, raising=False)
        return holder

    def test_the_link_graph_is_rebuilt_for_a_new_network(
        self, holder: MagicMock
    ) -> None:
        holder.road_network = _xodr_network(_MAP_A)
        assert lane_distance._link_graph()[("1", "end")] == [("2", "start")]

        holder.road_network = _xodr_network(_MAP_B)
        assert lane_distance._link_graph()[("1", "end")] == [("7", "start")]

    def test_the_junction_roads_are_reread_for_a_new_network(
        self, holder: MagicMock
    ) -> None:
        holder.road_network = _xodr_network(_MAP_A)
        assert lane_distance._junction_roads() == set()

        holder.road_network = _xodr_network(_MAP_B)
        assert lane_distance._junction_roads() == {"7"}

    def test_the_same_network_reuses_its_link_graph(self, holder: MagicMock) -> None:
        holder.road_network = _xodr_network(_MAP_A)
        assert lane_distance._link_graph() is lane_distance._link_graph()


class TestRoadLengthIsTheSampledLines:
    """``s`` is measured along the sampled reference line, so a chain sums
    that line's length, not the XML ``length`` (#2545)."""

    def test_it_is_the_reference_lines_arc_length(self, loaded_map: MapManager) -> None:
        for road in ("85", "144", "586"):
            line = loaded_map.road_network.roads[road].reference_line
            expected = float(line.s[-1])
            assert lane_distance._road_length(road) == pytest.approx(expected)

    def test_a_road_too_short_to_sample_keeps_its_xml_length(
        self, loaded_map: MapManager
    ) -> None:
        xml = float(loaded_map.road_network.roads["337"].xml.attrib["length"])
        assert lane_distance._road_length("337") == pytest.approx(xml)


#: A lanelet that runs about 6 m to the left of its road's reference line
#: round a right-hand bend (road 153), and the stretch of it measured: there
#: the reference line bends at about 0.3 /m, so a point on the lane covers
#: ``s`` at little over a third of its own speed.
_OFFSET_LANELET = 468
_OFFSET_FROM_M = 2.0
_OFFSET_TO_M = 5.0


class TestTheClosingSpeedIsTheRateOfS:
    """The closing speed is in the measure the separation is in: metres of
    reference-line ``s`` per second.

    Both entities here sit on a lane offset from a curved reference line, where
    the speed along the road's tangent and the rate ``s`` changes differ by
    ``1 - curvature * t``.  Dividing an ``s`` separation by the tangent speed
    gave a time to collision a third of the real one on this stretch.
    """

    @staticmethod
    def _on_lane(s: float) -> CarlaWorldPose:
        from autoware_carla_scenario.coordinate.poses import Lanelet2Pose

        return to_carla_world(Lanelet2Pose(lanelet_id=_OFFSET_LANELET, s=s))

    def _along_lane(self, s: float, speed: float) -> tuple[float, float]:
        """Return a velocity of *speed* along the lane at *s*."""
        here, ahead = self._on_lane(s), self._on_lane(s + 0.1)
        length = math.hypot(ahead.x - here.x, ahead.y - here.y)
        return (ahead.x - here.x) / length * speed, (ahead.y - here.y) / length * speed

    def test_the_lane_ttc_is_the_time_to_reach_the_target(
        self, loaded_map: MapManager
    ) -> None:
        from autoware_carla_scenario.coordinate.transform import to_opendrive

        speed = 10.0
        source = self._on_lane(_OFFSET_FROM_M)
        target = self._on_lane(_OFFSET_TO_M)
        vx, vy = self._along_lane(_OFFSET_FROM_M, speed)

        # How long the source, driving the lane's centreline at `speed`, takes
        # to draw level with the target along the road: where along the lane
        # its `s` reaches the target's, found by bisection.
        target_s = to_opendrive(target).s
        short, long = 0.0, _OFFSET_TO_M - _OFFSET_FROM_M + 1.0
        while long - short > 1e-3:
            middle = 0.5 * (short + long)
            if to_opendrive(self._on_lane(_OFFSET_FROM_M + middle)).s < target_s:
                short = middle
            else:
                long = middle
        expected = long / speed

        separation = lane_separation(source, target)
        closing = lane_closing_speed(source, vx, vy, target, 0.0, 0.0)

        assert separation is not None and closing is not None
        assert to_opendrive(source).t > 5.0  # well off the reference line
        # Not exact: a TTC holds today's rate of `s` for the whole approach,
        # and the bend tightens and eases over these 3 m.  Over the tangent
        # speed it read 0.104 s against about 0.28 s.
        assert separation / closing == pytest.approx(expected, rel=0.1)

    def test_the_lane_headway_is_the_time_to_reach_the_target(
        self, loaded_map: MapManager
    ) -> None:
        """A headway divides the same ``s`` gap, so by the same rate of ``s``.

        Over the follower's speed it read 0.100 s here against about 0.28 s:
        a "< 0.2 s" tailgating rule fired on a follower that is not that close.
        """
        speed = 10.0
        vx, vy = self._along_lane(_OFFSET_FROM_M, speed)
        ego = _actor("Ego", self._on_lane(_OFFSET_FROM_M), velocity=(vx, vy))
        npc = _actor("npc1", self._on_lane(_OFFSET_TO_M))
        world = _world(ego, npc)
        # Where the condition reads them: a carla.Location holds float32s.
        source, target = (
            CarlaWorldPose(x=float(at.x), y=float(at.y), z=float(at.z), yaw=0.0)
            for at in (ego.get_location(), npc.get_location())
        )

        def headway(threshold: float) -> TimeHeadwayCondition:
            return TimeHeadwayCondition(
                source="Ego",
                target="npc1",
                value=threshold,
                rule=ComparisonRule.LESS_THAN,
                coordinate_system=DistanceCoordinateSystem.LANE,
                label=f"headway_{threshold}",
            )

        measured = headway(1.0)._measure(world, 1.0)
        separation = lane_separation(source, target)
        closing = lane_closing_speed(source, vx, vy, target, 0.0, 0.0)
        assert measured is not None and separation is not None
        assert closing is not None
        # Toward a standing target, headway and TTC are the same question.
        assert measured == pytest.approx(separation / closing)
        assert measured == pytest.approx(0.28, rel=0.1)
        assert headway(0.2).check(world, 1.0) is None
        assert headway(0.4).check(world, 1.0) is not None

    def test_near_the_centre_of_curvature_there_is_no_headway(
        self, loaded_map: MapManager, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """As for the closing speed: no rate of ``s``, no headway."""
        source = self._on_lane(_OFFSET_FROM_M)
        t = lane_distance.to_opendrive(source).t
        monkeypatch.setattr(lane_distance, "_curvature_at", lambda _road, _s: 1.0 / t)
        vx, vy = self._along_lane(_OFFSET_FROM_M, 10.0)
        world = _world(
            _actor("Ego", source, velocity=(vx, vy)),
            _actor("npc1", self._on_lane(_OFFSET_TO_M)),
        )

        condition = TimeHeadwayCondition(
            source="Ego",
            target="npc1",
            value=100.0,
            rule=ComparisonRule.LESS_THAN,
            coordinate_system=DistanceCoordinateSystem.LANE,
            label="headway",
        )

        assert condition._measure(world, 1.0) is None

    def test_on_the_reference_line_it_is_the_tangent_speed(
        self, loaded_map: MapManager
    ) -> None:
        """With no offset there is nothing to correct: ``1 - curvature * 0``."""
        behind, ahead = _at(10.0), _at(30.0)
        vx, vy = _road_direction(10.0)

        closing = lane_closing_speed(behind, vx * 10.0, vy * 10.0, ahead, 0.0, 0.0)

        assert closing == pytest.approx(10.0, abs=0.05)

    def test_at_the_centre_of_curvature_there_is_no_rate(
        self, loaded_map: MapManager, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Where ``1 - curvature * t`` reaches zero every ``s`` is as near, and
        no rate of it can be read: no measurement, not an unbounded number."""
        source = self._on_lane(_OFFSET_FROM_M)
        t = lane_distance.to_opendrive(source).t
        monkeypatch.setattr(lane_distance, "_curvature_at", lambda _road, _s: 1.0 / t)

        vx, vy = self._along_lane(_OFFSET_FROM_M, 10.0)

        assert lane_distance._speed_along_s(source, vx, vy) is None
        # The direction of travel still stands, so a gap is still measured.
        assert lane_gap(source, vx, vy, self._on_lane(_OFFSET_TO_M)) is not None


#: One lane either side, 3.5 m wide, for the hand-written maps below.
_TWO_LANES = (
    '<lanes><laneSection s="0">'
    '<left><lane id="1" type="driving"><width sOffset="0" a="3.5" b="0" c="0" d="0"/>'
    "</lane></left>"
    '<center><lane id="0" type="none"/></center>'
    '<right><lane id="-1" type="driving"><width sOffset="0" a="3.5" b="0" c="0" d="0"/>'
    "</lane></right>"
    "</laneSection></lanes>"
)


def _straight_road(road_id: str, x: float, hdg: float, link: str = "") -> str:
    """A 10 m straight road from ``(x, 0)`` heading *hdg*, with *link* as its
    ``<link>``'s content."""
    links = f"<link>{link}</link>" if link else ""
    return (
        f'<road id="{road_id}" length="10" junction="-1">{links}'
        f'<planView><geometry s="0" x="{x}" y="0" hdg="{hdg}" length="10">'
        f"<line/></geometry></planView>{_TWO_LANES}</road>"
    )


class TestALinkWithoutAContactPoint:
    """A road link that leaves out ``contactPoint`` joins the ends of the two
    roads that lie together, not both roads' starts (#4595).

    Road 1 runs x 0 -> 10; road 2 continues it to x 20, drawn either way.
    ``a`` is 5 m along road 1 and ``b`` 15 m, both facing +x, so ``b`` is
    10 m ahead of ``a`` and ``a`` 10 m behind ``b`` -- whichever road's link
    says so, and whichever way road 2's reference line runs.
    """

    A = CarlaWorldPose(x=5.0, y=1.75, z=0.0, yaw=0.0)
    B = CarlaWorldPose(x=15.0, y=1.75, z=0.0, yaw=0.0)

    @pytest.fixture
    def load(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> Iterator["Callable[[str, str], None]"]:
        from autoware_carla_scenario.maps.road_network import open_road_network

        saved = MapManager._instance
        MapManager.reset()
        monkeypatch.setattr(lane_distance, "_links_for", None)
        monkeypatch.setattr(lane_distance, "_junction_roads_for", None)

        def load(road_1: str, road_2: str) -> None:
            path = tmp_path / "two_roads.xodr"
            path.write_text(f"<OpenDRIVE><header/>{road_1}{road_2}</OpenDRIVE>")
            MapManager.get_instance()._road_network = open_road_network(path)

        yield load
        MapManager._instance = saved

    def _assert_b_is_10_m_ahead(self) -> None:
        assert lane_distance.lane_offset(self.A, self.B) == pytest.approx(10.0)
        assert lane_distance.lane_offset(self.B, self.A) == pytest.approx(-10.0)

    def test_a_predecessor_is_joined_at_its_end(
        self, load: "Callable[[str, str], None]"
    ) -> None:
        load(
            _straight_road("1", 0.0, 0.0),
            _straight_road(
                "2", 10.0, 0.0, '<predecessor elementType="road" elementId="1"/>'
            ),
        )

        assert lane_distance._link_graph()[("2", "start")] == [("1", "end")]
        self._assert_b_is_10_m_ahead()

    def test_a_successor_is_joined_at_its_start(
        self, load: "Callable[[str, str], None]"
    ) -> None:
        load(
            _straight_road(
                "1", 0.0, 0.0, '<successor elementType="road" elementId="2"/>'
            ),
            _straight_road("2", 10.0, 0.0),
        )

        assert lane_distance._link_graph()[("1", "end")] == [("2", "start")]
        self._assert_b_is_10_m_ahead()

    def test_a_reversed_successor_is_joined_at_the_end_that_touches(
        self, load: "Callable[[str, str], None]"
    ) -> None:
        # Road 2 drawn x 20 -> 10: its end, not its start, meets road 1's end.
        load(
            _straight_road(
                "1", 0.0, 0.0, '<successor elementType="road" elementId="2"/>'
            ),
            _straight_road("2", 20.0, math.pi),
        )

        assert lane_distance._link_graph()[("1", "end")] == [("2", "end")]
        self._assert_b_is_10_m_ahead()

    def test_a_reversed_road_naming_its_neighbour_as_successor(
        self, load: "Callable[[str, str], None]"
    ) -> None:
        # The same join written from road 2's side: its successor is road 1,
        # whose end (not start, as a successor usually is) touches.
        load(
            _straight_road("1", 0.0, 0.0),
            _straight_road(
                "2", 20.0, math.pi, '<successor elementType="road" elementId="1"/>'
            ),
        )

        assert lane_distance._link_graph()[("2", "end")] == [("1", "end")]
        self._assert_b_is_10_m_ahead()


def _midpoint(lanelet_id: int) -> CarlaWorldPose:
    """Return the CARLA world pose halfway along a lanelet of the fixture."""
    return to_carla_world(
        Lanelet2Pose(lanelet_id=lanelet_id, s=lanelet_length(lanelet_id) / 2)
    )


class TestTheRoadsAreChosenTogether:
    """Where connecting roads overlap, the link graph picks the roads (#2908).

    Inside a junction a point lies on several connecting roads, and the nearest
    of them may cross the vehicle's way: placed on it, the two entities are
    joined by no chain, or only the long way round.  The two roads are chosen
    together instead -- the pair the shortest chain joins, a road other than
    the nearest costing ``_PLACEMENT_COST_M`` -- so the measurement follows the
    route the two are on.  Each case is a lanelet and the one after it, both
    at their midpoints, on the fixture.
    """

    @pytest.mark.parametrize(
        ("follower", "leader", "expected"),
        [
            # The issue's own cases: each of them read no distance.
            (301035, 3001067, 13.94),
            (401, 195, 78.49),
            (517, 121, 127.85),
            (412, 180, 40.40),
            (124204, 124209, 6.11),
        ],
    )
    def test_a_leader_beyond_overlapping_roads_is_measured(
        self, loaded_map: MapManager, follower: int, leader: int, expected: float
    ) -> None:
        source, target = _midpoint(follower), _midpoint(leader)

        assert lane_offset(source, target) == pytest.approx(expected, abs=0.05)
        assert lane_offset(target, source) == pytest.approx(-expected, abs=0.05)

    @pytest.mark.parametrize(
        ("follower", "leader", "expected"),
        [
            # Read 139 m: the nearest roads are joined only around the block.
            (583, 124199, 2.01),
            # Read 122 m *behind*: back through the junction.
            (581, 558, 15.32),
        ],
    )
    def test_a_chain_the_long_way_round_does_not_answer(
        self, loaded_map: MapManager, follower: int, leader: int, expected: float
    ) -> None:
        source, target = _midpoint(follower), _midpoint(leader)

        assert lane_offset(source, target) == pytest.approx(expected, abs=0.05)
        assert lane_separation(source, target) == pytest.approx(expected, abs=0.05)

    def test_the_closing_speed_is_read_on_the_roads_chosen(
        self, loaded_map: MapManager
    ) -> None:
        """A follower driving faster than its leader closes on it.

        Measured between the nearest roads, back through the junction, the
        leader read as behind, and the closing speed as opening.
        """
        source, target = _midpoint(581), _midpoint(558)
        heading, leader_heading = math.radians(source.yaw), math.radians(target.yaw)

        closing = lane_closing_speed(
            source,
            10.0 * math.cos(heading),
            10.0 * math.sin(heading),
            target,
            5.0 * math.cos(leader_heading),
            5.0 * math.sin(leader_heading),
        )

        assert closing is not None and closing > 0.0

    @pytest.mark.parametrize(
        ("follower", "leader", "expected"),
        [
            # A U-turn road overlapping the follower is 5.7 m.
            (3001133, 3001150, 13.05),
            # The reversed roads overlapping both are 14.5 m.
            (1, 124398, 16.85),
        ],
    )
    def test_the_nearest_roads_keep_an_answer_a_corner_cut_would_shorten(
        self, loaded_map: MapManager, follower: int, leader: int, expected: float
    ) -> None:
        source, target = _midpoint(follower), _midpoint(leader)
        # Otherwise this proves nothing: there is another road to choose.
        assert len(lane_distance._placements(source)) > 1

        assert lane_offset(source, target) == pytest.approx(expected, abs=0.05)

    def test_the_nearest_road_is_still_the_one_to_opendrive_names(
        self, loaded_map: MapManager
    ) -> None:
        """Nothing changed outside the measurement: ``to_opendrive`` still
        picks one road on its own, and the others are only listed."""
        point = _midpoint(301035)

        assert to_opendrive(point).road_id == "657"
        assert set(roads_holding(point)) == {"655", "656", "657"}

    @staticmethod
    def _driving(
        lanelet_id: int, speed: float
    ) -> "tuple[CarlaWorldPose, float, float]":
        """Return a lanelet's midpoint and a velocity along the lanelet."""
        at = _midpoint(lanelet_id)
        heading = math.radians(at.yaw)
        return at, speed * math.cos(heading), speed * math.sin(heading)

    @pytest.mark.parametrize(
        ("follower", "leader", "expected"),
        [
            # Read 194 s and 181 s when the rate was read on the nearest road,
            # which crosses the follower's way, and the gap on the other.
            (412, 180, 4.04),
            (401, 195, 7.85),
        ],
    )
    def test_a_headway_covers_the_gap_at_the_rate_on_the_road_chosen(
        self, loaded_map: MapManager, follower: int, leader: int, expected: float
    ) -> None:
        at, vx, vy = self._driving(follower, 10.0)
        world = _world(
            _actor("Ego", at, velocity=(vx, vy)), _actor("npc1", _midpoint(leader))
        )
        headway = TimeHeadwayCondition(
            source="Ego",
            target="npc1",
            value=1.0,
            rule=ComparisonRule.LESS_THAN,
            coordinate_system=DistanceCoordinateSystem.LANE,
            label="lane",
        )

        assert headway._measure(world, 1.0) == pytest.approx(expected, abs=0.05)

    def test_a_pedestrian_s_threat_is_measured_on_the_roads_chosen(
        self, loaded_map: MapManager
    ) -> None:
        """``road_threat`` answers as ``lane_separation`` and
        ``lane_closing_speed`` do: on the nearest roads, a vehicle inside the
        junction and a pedestrian beyond it were joined by no chain."""
        from autoware_carla_scenario.actions._road_threat import road_threat

        at, vx, vy = self._driving(412, 10.0)
        walker = _midpoint(180)
        vehicle = MagicMock()
        vehicle.id = 7
        vehicle.get_location.return_value = carla.Location(at.x, at.y, at.z)
        vehicle.get_velocity.return_value = carla.Vector3D(vx, vy, 0.0)
        world = MagicMock()
        world.get_actors.return_value.filter.side_effect = (
            lambda pattern: [vehicle] if pattern == "vehicle.*" else []
        )
        location = carla.Location(walker.x, walker.y, walker.z)
        source = CarlaWorldPose(x=at.x, y=at.y, z=at.z, yaw=0.0)
        target = CarlaWorldPose(x=walker.x, y=walker.y, z=walker.z, yaw=0.0)
        separation = lane_separation(source, target)
        closing = lane_closing_speed(source, vx, vy, target, 0.0, 0.0)
        assert separation is not None and closing is not None
        assert separation == pytest.approx(40.40, abs=0.05)
        assert closing > 0.0

        assert road_threat(world, location, 0.0, 0.0, 45.0, None) == (
            f"vehicle 7 {separation:.1f} m away along the road"
        )
        assert road_threat(world, location, 0.0, 0.0, 10.0, 5.0) == (
            f"vehicle 7 {separation / closing:.1f} s away along the road"
        )

    @pytest.mark.parametrize(("follower", "leader"), [(302, 299), (305, 294)])
    def test_pairs_that_disagree_which_way_the_leader_lies_do_not_measure(
        self, loaded_map: MapManager, follower: int, leader: int
    ) -> None:
        """The best pair ran backwards through the junction, and read the
        leader as about 40 m behind; a pair about as good reads it ahead.
        Which is right the points cannot say, so neither answers."""
        source, target = _midpoint(follower), _midpoint(leader)

        assert lane_offset(source, target) is None
        assert lane_offset(target, source) is None

    def test_a_refused_junction_crossing_leaves_the_pairs_that_cross_none(
        self, loaded_map: MapManager
    ) -> None:
        """With ``across_junctions=False`` the pair is chosen among those
        whose chain crosses no junction, not refused because a pair that
        does was shorter."""
        source, target = _midpoint(564), _midpoint(3001276)
        placed = lane_distance._placed(source, target)
        # The best pair of all crosses a junction.
        assert placed is not None and placed[2].through_junction
        sources = lane_distance._placements(source)
        targets = lane_distance._placements(target)
        crossing_none = [
            found.distance
            for s in sources
            for t in targets
            for found in [lane_distance._reach(s, t)]
            if found is not None and not found.through_junction
        ]
        # Otherwise this proves nothing.
        assert crossing_none

        assert lane_separation(source, target, across_junctions=False) == (
            pytest.approx(min(crossing_none), abs=1e-6)
        )
