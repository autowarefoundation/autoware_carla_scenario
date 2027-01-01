"""Unit tests for composition conditions (PersistentCondition, TemporaryStopCondition).

StandstillCondition is tested in test_conditions.py.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Generator
from pathlib import Path
from typing import Optional
from unittest.mock import MagicMock, patch

import pytest

from autoware_carla_scenario import (
    AndCondition,
    BaseCondition,
    EntityLanePositionCondition,
    OrCondition,
    PersistentCondition,
    ScenarioResult,
    TemporaryStopCondition,
)
from autoware_carla_scenario.conditions.comparison import (
    ComparisonRule,
    ScalarComparisonRule,
)
from autoware_carla_scenario.coordinate.map_manager import MapManager
from autoware_carla_scenario.coordinate.poses import (
    CarlaWorldPose,
    Lanelet2Pose,
    OpenDrivePose,
)

#: The nishishinjuku fixture map, kept at the repository root.
_CONVERTER_TEST_DATA = Path(__file__).resolve().parents[3] / "data"
XODR_PATH = _CONVERTER_TEST_DATA / "nishishinjuku_carla.xodr"
OSM_PATH = _CONVERTER_TEST_DATA / "nishishinjuku.osm"


@pytest.fixture
def without_a_map() -> Generator[None, None, None]:
    """Run a test with no MapManager, and give back the one that was there.

    Resolving an address with no map raises, which is what makes "no map was
    consulted" assertable.  The instance is restored afterwards because tests
    are handed to xdist workers individually: a worker may be holding a map
    another module's fixture loaded, and that fixture will not run again.
    """
    saved = MapManager._instance
    MapManager._instance = None
    yield
    MapManager._instance = saved


def _road_ids_of(condition: BaseCondition) -> list[str]:
    """Return the roads a condition tree ended up watching.

    Read off the summary the conditions publish themselves, so this does not
    have to know how the tree is nested.
    """

    def walk(node: object) -> Generator[str, None, None]:
        if isinstance(node, dict):
            if "road_id" in node:
                yield str(node["road_id"])
            for value in node.values():
                yield from walk(value)
        elif isinstance(node, list):
            for item in node:
                yield from walk(item)

    return list(walk(condition.to_summary_dict()))


# ---------------------------------------------------------------------------
# Test helper conditions
# ---------------------------------------------------------------------------


class AlwaysPassCondition(BaseCondition):
    """Test helper: always returns a passing result."""

    def __init__(self) -> None:
        super().__init__(label="always_pass")

    def check(self, world: object, elapsed: float) -> Optional[ScenarioResult]:
        return ScenarioResult(
            passed=True, message="Always passes", elapsed_seconds=elapsed
        )


class AlwaysNoneCondition(BaseCondition):
    """Test helper: never triggers."""

    def __init__(self) -> None:
        super().__init__(label="always_none")

    def check(self, world: object, elapsed: float) -> Optional[ScenarioResult]:
        return None


class AlwaysFailCondition(BaseCondition):
    """Test helper: always returns a failing result."""

    def __init__(self) -> None:
        super().__init__(label="always_fail")

    def check(self, world: object, elapsed: float) -> Optional[ScenarioResult]:
        return ScenarioResult(
            passed=False, message="Always fails", elapsed_seconds=elapsed
        )


class ToggleCondition(BaseCondition):
    """Test helper: alternates between pass and None based on a sequence."""

    def __init__(self, results: list[Optional[bool]]) -> None:
        super().__init__(label="toggle")
        self._results = results
        self._index = 0

    def check(self, world: object, elapsed: float) -> Optional[ScenarioResult]:
        if self._index >= len(self._results):
            return None
        val = self._results[self._index]
        self._index += 1
        if val is None:
            return None
        return ScenarioResult(
            passed=val, message=f"Toggle: {val}", elapsed_seconds=elapsed
        )


def _make_world_with_actor(
    role_name: str,
    x: float,
    y: float,
    z: float = 0.0,
    *,
    vx: float | None = None,
    vy: float | None = None,
    vz: float | None = None,
) -> MagicMock:
    """Return a MagicMock CARLA world that contains a single actor."""
    location = MagicMock()
    location.x = x
    location.y = y
    location.z = z

    actor = MagicMock()
    actor.attributes = {"role_name": role_name}
    actor.get_location.return_value = location

    if vx is not None:
        velocity = MagicMock()
        velocity.x = vx
        velocity.y = vy if vy is not None else 0.0
        velocity.z = vz if vz is not None else 0.0
        actor.get_velocity.return_value = velocity

    world = MagicMock()
    world.get_actors.return_value = [actor]
    return world


# ---------------------------------------------------------------------------
# PersistentCondition – unit tests
# ---------------------------------------------------------------------------


class TestPersistentCondition:
    def test_returns_none_before_duration(self) -> None:
        cond = PersistentCondition(AlwaysPassCondition(), duration=3.0)
        world = MagicMock()
        assert cond.check(world, elapsed=0.0) is None
        assert cond.check(world, elapsed=2.9) is None

    def test_returns_pass_at_duration(self) -> None:
        cond = PersistentCondition(AlwaysPassCondition(), duration=3.0)
        world = MagicMock()
        cond.check(world, elapsed=0.0)
        result = cond.check(world, elapsed=3.0)
        assert result is not None
        assert result.passed is True
        assert result.elapsed_seconds == pytest.approx(3.0)

    def test_returns_pass_beyond_duration(self) -> None:
        cond = PersistentCondition(AlwaysPassCondition(), duration=2.0)
        world = MagicMock()
        cond.check(world, elapsed=0.0)
        result = cond.check(world, elapsed=5.0)
        assert result is not None
        assert result.passed is True

    def test_timer_resets_on_none(self) -> None:
        """Timer resets when child returns None."""
        # Pass, Pass, None, Pass, Pass → needs restart
        toggle = ToggleCondition([True, True, None, True, True])
        cond = PersistentCondition(toggle, duration=1.5)
        world = MagicMock()

        cond.check(world, elapsed=0.0)  # True → start timer
        assert cond.check(world, elapsed=1.0) is None  # True, 1.0s < 1.5s
        cond.check(world, elapsed=1.2)  # None → reset
        cond.check(world, elapsed=2.0)  # True → restart timer
        assert cond.check(world, elapsed=3.0) is None  # True, but only 1.0s

    def test_timer_resets_on_fail(self) -> None:
        """Timer resets when child returns passed=False."""
        toggle = ToggleCondition([True, False, True, True])
        cond = PersistentCondition(toggle, duration=1.0)
        world = MagicMock()

        cond.check(world, elapsed=0.0)  # True → start
        cond.check(world, elapsed=0.5)  # False → reset
        cond.check(world, elapsed=1.0)  # True → restart
        assert cond.check(world, elapsed=1.5) is None  # True, only 0.5s since restart

    def test_invalid_duration_raises(self) -> None:
        with pytest.raises(ValueError, match="duration must be positive"):
            PersistentCondition(AlwaysPassCondition(), duration=0.0)
        with pytest.raises(ValueError, match="duration must be positive"):
            PersistentCondition(AlwaysPassCondition(), duration=-1.0)

    @pytest.mark.parametrize("duration", [float("nan"), float("inf"), float("-inf")])
    def test_refuses_a_duration_that_is_not_finite(self, duration: float) -> None:
        """A NaN duration fails every comparison, so it would never fire (#1109)."""
        with pytest.raises(ValueError, match="positive and finite"):
            PersistentCondition(AlwaysPassCondition(), duration=duration)

    def test_child_always_none(self) -> None:
        """Always returns None when child never triggers."""
        cond = PersistentCondition(AlwaysNoneCondition(), duration=1.0)
        world = MagicMock()
        assert cond.check(world, elapsed=0.0) is None
        assert cond.check(world, elapsed=100.0) is None

    def test_child_always_fails(self) -> None:
        """Always returns None when child always fails."""
        cond = PersistentCondition(AlwaysFailCondition(), duration=1.0)
        world = MagicMock()
        assert cond.check(world, elapsed=0.0) is None
        assert cond.check(world, elapsed=100.0) is None

    def test_message_contains_duration_info(self) -> None:
        cond = PersistentCondition(AlwaysPassCondition(), duration=2.0)
        world = MagicMock()
        cond.check(world, elapsed=0.0)
        result = cond.check(world, elapsed=2.0)
        assert result is not None
        assert "2.00s" in result.message

    def test_wraps_and_condition(self) -> None:
        """PersistentCondition can wrap a composite condition."""
        inner = AndCondition([AlwaysPassCondition(), AlwaysPassCondition()])
        cond = PersistentCondition(inner, duration=1.0)
        world = MagicMock()
        cond.check(world, elapsed=0.0)
        result = cond.check(world, elapsed=1.0)
        assert result is not None
        assert result.passed is True


# ---------------------------------------------------------------------------
# TemporaryStopCondition – unit tests
# ---------------------------------------------------------------------------


class TestTemporaryStopCondition:
    """Tests for TemporaryStopCondition.

    Uses mocked coordinate transforms and entity lookups.
    """

    @pytest.fixture(autouse=True)
    def _mock_road_helpers(self) -> Generator[None, None, None]:
        """Mock road helpers to avoid MapManager dependency in unit tests."""
        with (
            patch.object(
                TemporaryStopCondition, "_get_road_length", return_value=100.0
            ),
            patch.object(TemporaryStopCondition, "_find_linked_roads", return_value=[]),
        ):
            yield

    def test_validation_empty_positions(self) -> None:
        with pytest.raises(ValueError, match="stop_positions must not be empty"):
            TemporaryStopCondition("ego", stop_positions=[], label="test_temp_stop")

    def test_validation_s_margin(self) -> None:
        od = OpenDrivePose(road_id="1", lane_id=-1, s=50.0)
        with pytest.raises(ValueError, match="s_margin must be positive"):
            TemporaryStopCondition(
                "ego", stop_positions=[od], s_margin=0.0, label="test_temp_stop"
            )
        with pytest.raises(ValueError, match="s_margin must be positive"):
            TemporaryStopCondition(
                "ego", stop_positions=[od], s_margin=-1.0, label="test_temp_stop"
            )

    def test_validation_speed_threshold(self) -> None:
        od = OpenDrivePose(road_id="1", lane_id=-1, s=50.0)
        with pytest.raises(ValueError, match="speed_threshold must be non-negative"):
            TemporaryStopCondition(
                "ego", stop_positions=[od], speed_threshold=-0.1, label="test_temp_stop"
            )

    def test_validation_stop_duration(self) -> None:
        od = OpenDrivePose(road_id="1", lane_id=-1, s=50.0)
        with pytest.raises(ValueError, match="stop_duration must be positive"):
            TemporaryStopCondition(
                "ego", stop_positions=[od], stop_duration=0.0, label="test_temp_stop"
            )

    @pytest.mark.parametrize(
        "stop_duration", [float("nan"), float("inf"), float("-inf")]
    )
    def test_refuses_a_stop_duration_that_is_not_finite(
        self, stop_duration: float
    ) -> None:
        """A NaN duration fails every comparison, so it would never fire (#1109)."""
        od = OpenDrivePose(road_id="1", lane_id=-1, s=50.0)
        with pytest.raises(
            ValueError, match="stop_duration must be positive and finite"
        ):
            TemporaryStopCondition(
                "ego",
                stop_positions=[od],
                stop_duration=stop_duration,
                label="test_temp_stop",
            )

    def test_single_opendrive_pose(self) -> None:
        """Single OpenDrivePose creates a PersistentCondition (not OrCondition)."""
        od = OpenDrivePose(road_id="1", lane_id=-1, s=50.0)
        cond = TemporaryStopCondition(
            "ego", stop_positions=[od], label="test_temp_stop"
        )
        assert isinstance(cond._child, PersistentCondition)

    def test_multiple_opendrive_poses(self) -> None:
        """Multiple poses creates an OrCondition wrapping PersistentConditions."""
        od1 = OpenDrivePose(road_id="1", lane_id=-1, s=50.0)
        od2 = OpenDrivePose(road_id="2", lane_id=-1, s=100.0)
        cond = TemporaryStopCondition(
            "ego", stop_positions=[od1, od2], label="test_temp_stop"
        )
        assert isinstance(cond._child, OrCondition)

    @patch("autoware_carla_scenario.conditions.composition.temporary_stop.to_opendrive")
    def test_lanelet2_pose_stays_in_its_own_frame(self, mock_to_od: MagicMock) -> None:
        """A Lanelet2Pose is matched on its lanelet, not converted to a road.

        Its s is the lanelet's own, which on a lane against the road's reference
        line runs the other way from the road's -- so converting it to a road
        and taking a window of road s put the window at the wrong end.
        """
        ll2 = Lanelet2Pose(lanelet_id=100, s=10.0, t=0.0)
        segment = EntityLanePositionCondition(
            "ego", OpenDrivePose(road_id="5", lane_id=-1, s=0.0), label="seg"
        )
        with patch.object(
            TemporaryStopCondition, "_build_lanelet_conditions", return_value=[segment]
        ) as build:
            cond = TemporaryStopCondition(
                "ego", stop_positions=[ll2], s_margin=3.0, label="test_temp_stop"
            )
        build.assert_called_once_with("ego", ll2, 3.0, label="test_temp_stop")
        mock_to_od.assert_not_called()
        assert isinstance(cond._child, PersistentCondition)

    @patch("autoware_carla_scenario.conditions.composition.temporary_stop.to_opendrive")
    def test_carla_world_pose_converted(self, mock_to_od: MagicMock) -> None:
        """CarlaWorldPose is converted via to_opendrive()."""
        mock_to_od.return_value = OpenDrivePose(road_id="7", lane_id=-1, s=40.0)
        cwp = CarlaWorldPose(x=10.0, y=20.0, z=0.0)
        cond = TemporaryStopCondition(
            "ego", stop_positions=[cwp], label="test_temp_stop"
        )
        mock_to_od.assert_called_once_with(cwp)
        assert isinstance(cond._child, PersistentCondition)

    def test_opendrive_pose_not_converted(self, without_a_map: None) -> None:
        """An OpenDrivePose reaches the road unchanged, consulting no map.

        This used to be asserted as "to_opendrive is never called", back when
        the identity case was a local short-circuit here.  It now lives inside
        `to_opendrive` itself, so the call happens and returns the pose as it
        stands.  With no map loaded, any real resolution would raise -- so
        reaching the right road is the guarantee, and it is asserted rather
        than the child's type, which the test above already covers.
        """
        od = OpenDrivePose(road_id="1", lane_id=-1, s=50.0)

        cond = TemporaryStopCondition(
            "ego", stop_positions=[od], label="test_temp_stop"
        )

        assert _road_ids_of(cond) == ["1"]

    def test_reference_point_reaches_every_stretch(self) -> None:
        """Each stretch, the roads the margin spills onto included, matches the
        point asked for."""
        od = OpenDrivePose(road_id="1", lane_id=-1, s=2.0)
        with patch.object(
            TemporaryStopCondition, "_find_linked_roads", return_value=[("2", "end")]
        ):
            cond = TemporaryStopCondition(
                "ego",
                stop_positions=[od],
                reference_point="front_bumper",
                label="test_temp_stop",
            )
        points = _reference_points_of(cond)
        assert len(points) == 2
        assert set(points) == {"front_bumper"}

    def test_reference_point_defaults_to_the_origin(self) -> None:
        od = OpenDrivePose(road_id="1", lane_id=-1, s=50.0)
        cond = TemporaryStopCondition(
            "ego", stop_positions=[od], label="test_temp_stop"
        )
        assert _reference_points_of(cond) == ["origin"]

    def test_refuses_an_unknown_reference_point(self) -> None:
        od = OpenDrivePose(road_id="1", lane_id=-1, s=50.0)
        with pytest.raises(ValueError, match="reference_point must be one of"):
            TemporaryStopCondition(
                "ego",
                stop_positions=[od],
                reference_point="rear_bumper",
                label="test_temp_stop",
            )

    def test_refuses_an_unknown_reference_point_before_building_a_stretch(
        self, without_a_map: None
    ) -> None:
        """The point is refused up front, before any stretch is built or the
        map is asked, whatever frame the positions are in (#2988)."""
        module = "autoware_carla_scenario.conditions.composition.temporary_stop"
        untouched = AssertionError("a stretch was built")
        positions: list[Lanelet2Pose | OpenDrivePose | CarlaWorldPose] = [
            Lanelet2Pose(lanelet_id=100, s=10.0, t=0.0),
            OpenDrivePose(road_id="1", lane_id=-1, s=50.0),
            CarlaWorldPose(x=10.0, y=20.0, z=0.0),
        ]
        with (
            patch(f"{module}.to_opendrive", side_effect=untouched),
            patch.object(
                TemporaryStopCondition,
                "_build_lanelet_conditions",
                side_effect=untouched,
            ),
            patch.object(
                TemporaryStopCondition,
                "_build_position_conditions",
                side_effect=untouched,
            ),
            patch.object(
                TemporaryStopCondition, "_find_linked_roads", side_effect=untouched
            ),
            pytest.raises(
                ValueError,
                match=r"reference_point must be one of .*, got 'rear_bumper'",
            ),
        ):
            TemporaryStopCondition(
                "ego",
                stop_positions=positions,
                reference_point="rear_bumper",
                label="test_temp_stop",
            )

    @pytest.mark.parametrize("point", ["origin", "front_bumper"])
    def test_details_report_the_reference_point(self, point: str) -> None:
        od = OpenDrivePose(road_id="1", lane_id=-1, s=50.0)
        cond = TemporaryStopCondition(
            "ego", stop_positions=[od], reference_point=point, label="test_temp_stop"
        )
        details = cond.get_details()
        assert details["reference_point"] == point
        assert details["entity_name"] == "ego"
        assert "child" in details

    def test_details_report_the_origin_by_default(self) -> None:
        od = OpenDrivePose(road_id="1", lane_id=-1, s=50.0)
        cond = TemporaryStopCondition(
            "ego", stop_positions=[od], label="test_temp_stop"
        )
        assert cond.to_summary_dict()["reference_point"] == "origin"


def _reference_points_of(condition: BaseCondition) -> list[str]:
    """The points of the entity each position condition of a tree matches.

    Read below the top of the tree: a :class:`TemporaryStopCondition` reports
    its own ``reference_point`` too, which is no position condition's.
    """

    def walk(node: object) -> Generator[str, None, None]:
        if isinstance(node, dict):
            if "reference_point" in node:
                yield str(node["reference_point"])
            for value in node.values():
                yield from walk(value)
        elif isinstance(node, list):
            for item in node:
                yield from walk(item)

    return list(walk(condition.to_summary_dict()["child"]))


class TestEntityLanePositionReferencePoint:
    """``reference_point="front_bumper"`` reads the point ahead of the actor's
    origin by the front of its bounding box, along its heading."""

    @staticmethod
    def _world(yaw: float, box_x: float, extent_x: float) -> MagicMock:
        world = _make_world_with_actor("ego", 10.0, 20.0, 1.0)
        actor = world.get_actors.return_value[0]
        actor.get_transform.return_value.rotation.yaw = yaw
        actor.bounding_box.location.x = box_x
        actor.bounding_box.extent.x = extent_x
        return world

    @pytest.mark.parametrize(
        ("point", "yaw", "expected"),
        [
            ("origin", 0.0, (10.0, 20.0)),
            ("front_bumper", 0.0, (12.5, 20.0)),
            # CARLA's yaw turns clockwise seen from above, y pointing south.
            ("front_bumper", 90.0, (10.0, 22.5)),
            ("front_bumper", 180.0, (7.5, 20.0)),
        ],
    )
    def test_reads_the_point_asked_for(
        self, point: str, yaw: float, expected: tuple[float, float]
    ) -> None:
        cond = EntityLanePositionCondition(
            "ego",
            OpenDrivePose(road_id="1", lane_id=-1, s=0.0),
            reference_point=point,
            label="at",
        )
        seen: list[CarlaWorldPose] = []

        def to_od(pose: CarlaWorldPose) -> OpenDrivePose:
            seen.append(pose)
            return OpenDrivePose(road_id="1", lane_id=-1, s=0.0)

        module = "autoware_carla_scenario.conditions.composition.entity_lane_position"
        with (
            patch(f"{module}._on_a_driving_lane", return_value=True),
            patch(f"{module}.to_opendrive", side_effect=to_od),
        ):
            result = cond.check(self._world(yaw, 0.3, 2.2), elapsed=0.0)
        assert result is not None and result.passed
        assert (seen[0].x, seen[0].y) == (
            pytest.approx(expected[0]),
            pytest.approx(expected[1]),
        )
        assert seen[0].z == pytest.approx(1.0)

    def test_refuses_an_unknown_reference_point(self) -> None:
        with pytest.raises(ValueError, match="reference_point must be one of"):
            EntityLanePositionCondition.anywhere_on_road(
                "ego", "1", reference_point="centre", label="at"
            )

    _MODULE = "autoware_carla_scenario.conditions.composition.entity_lane_position"

    @pytest.mark.parametrize(
        ("point", "subject", "logged"),
        [
            ("origin", "Entity 'ego'", "'ego'"),
            ("front_bumper", "front bumper of Entity 'ego'", "front bumper of 'ego'"),
        ],
    )
    def test_messages_name_the_point_on_a_road(
        self,
        point: str,
        subject: str,
        logged: str,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """The origin's messages read as they always have; any other point's
        say which point was judged (#2988)."""
        cond = EntityLanePositionCondition(
            "ego",
            OpenDrivePose(road_id="1", lane_id=-1, s=0.0),
            reference_point=point,
            label="at",
        )
        with (
            patch(f"{self._MODULE}._on_a_driving_lane", return_value=True),
            patch(
                f"{self._MODULE}.to_opendrive",
                return_value=OpenDrivePose(road_id="1", lane_id=-1, s=4.0, t=0.5),
            ),
            caplog.at_level(logging.INFO, logger=self._MODULE),
        ):
            result = cond.check(self._world(0.0, 0.3, 2.2), elapsed=1.0)
        assert result is not None and result.passed
        assert result.message == (
            f"{subject} is on road '1' lane -1 (s=4.00, t=0.50) at 1.00s"
        )
        assert [r.getMessage() for r in caplog.records] == [
            "EntityLanePositionCondition: MATCHED — "
            f"{logged} on road='1' lane -1 (s=4.00, t=0.50)"
        ]

    @pytest.mark.parametrize(
        ("point", "subject", "logged"),
        [
            ("origin", "Entity 'ego'", "'ego'"),
            ("front_bumper", "front bumper of Entity 'ego'", "front bumper of 'ego'"),
        ],
    )
    def test_messages_name_the_point_on_a_lanelet(
        self,
        point: str,
        subject: str,
        logged: str,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        with patch(
            f"{self._MODULE}.to_opendrive",
            return_value=OpenDrivePose(road_id="1", lane_id=-1, s=0.0),
        ):
            cond = EntityLanePositionCondition(
                "ego",
                Lanelet2Pose(lanelet_id=183, s=0.0, t=0.0),
                reference_point=point,
                label="at",
            )
        with (
            patch(f"{self._MODULE}.on_lanelet", return_value=True),
            patch(
                f"{self._MODULE}.project_onto_lanelet",
                return_value=Lanelet2Pose(lanelet_id=183, s=7.25, t=-0.5),
            ),
            caplog.at_level(logging.INFO, logger=self._MODULE),
        ):
            result = cond.check(self._world(0.0, 0.3, 2.2), elapsed=2.0)
        assert result is not None and result.passed
        assert result.message == (
            f"{subject} is on lanelet 183 (s=7.25, t=-0.50) at 2.00s"
        )
        assert [r.getMessage() for r in caplog.records] == [
            "EntityLanePositionCondition: MATCHED — "
            f"{logged} on lanelet 183 (s=7.25, t=-0.50)"
        ]


# ---------------------------------------------------------------------------
# TestEntityLanePositionAddress – a lanelet names a lane, not a road
# ---------------------------------------------------------------------------


class TestEntityLanePositionAddress:
    """The address an author writes must survive the trip into the runtime.

    An OpenDRIVE road is not a lane.  On this map lanelets 183 and 184 are lanes
    2 and 1 of the same road 83, so a resolution that kept only the road turned
    "the entity is on lanelet 183" into "the entity is anywhere on road 83" --
    true as well while it sits in the neighbouring lane, which let a cut-in
    scenario pass without the cut-in.
    """

    @pytest.fixture(scope="class")
    def loaded_map(self) -> Generator[None, None, None]:
        MapManager.reset()
        mm = MapManager.get_instance()
        mm.initialize(XODR_PATH, OSM_PATH)
        yield
        # Release lanelet2 objects explicitly during teardown so they are
        # destroyed while the C++ runtime is still in a valid state, not during
        # Python interpreter shutdown (which can trigger std::terminate).
        mm._routing_graph = None
        mm._lanelet_map = None
        mm._road_network = None
        mm._geo_origin = None
        mm._mgrs_offset = None
        MapManager.reset()

    def test_neighbouring_lanelets_keep_their_own_lanes(self, loaded_map: None) -> None:
        # Both lanelets in one test rather than one each: what is being pinned
        # is that they *differ* while sharing a road, and loading the map costs
        # about two seconds -- which xdist would pay once per parametrised case,
        # since it hands them to different workers.
        addresses = {
            lanelet_id: EntityLanePositionCondition(
                "ego", Lanelet2Pose(lanelet_id=lanelet_id, s=1.0), label="ego_lane"
            ).get_details()
            for lanelet_id in (183, 184)
        }

        # s = 1 rather than 0: both lanelets start where roads 81 and 82 end and
        # road 83 begins, so their first point is on that seam.
        assert addresses[183]["road_id"] == addresses[184]["road_id"] == "83"
        assert addresses[183]["lane_id"] == 2
        assert addresses[184]["lane_id"] == 1

    def test_anywhere_on_road_names_no_lane(self) -> None:
        """The road-only case says so by name, rather than by omitting a lane."""
        condition = EntityLanePositionCondition.anywhere_on_road(
            "ego", "83", label="ego_road"
        )

        details = condition.get_details()
        assert details["road_id"] == "83"
        assert details["lane_id"] is None


#: A straight 100 m street, one lane each way, generated with roadgen (see its
#: generate.py): the backward lane runs against the road's reference line.
TWO_WAY = Path(__file__).resolve().parents[1] / "data" / "two_way_street"


def _load_map(xodr: Path, osm: Path) -> Generator[None, None, None]:
    MapManager.reset()
    mm = MapManager.get_instance()
    mm.initialize(xodr, osm)
    yield
    # Release lanelet2 objects while the C++ runtime is still valid.
    mm._routing_graph = None
    mm._lanelet_map = None
    mm._road_network = None
    mm._geo_origin = None
    mm._mgrs_offset = None
    MapManager.reset()


def _within(field: str, lo: float, hi: float) -> list[ScalarComparisonRule]:
    return [
        ScalarComparisonRule(
            field=field, rule=ComparisonRule.GREATER_THAN_OR_EQUAL, value=lo
        ),
        ScalarComparisonRule(
            field=field, rule=ComparisonRule.LESS_THAN_OR_EQUAL, value=hi
        ),
    ]


def _world_at(pose: Lanelet2Pose, *, speed: float | None = None) -> MagicMock:
    from autoware_carla_scenario.coordinate import to_carla_world

    where = to_carla_world(pose)
    kwargs = {} if speed is None else {"vx": speed}
    return _make_world_with_actor("ego", where.x, where.y, where.z, **kwargs)


class TestPositionIsJudgedInTheFrameItWasGivenIn:
    """A lanelet's s and t are the lanelet's; a road's are the road's.

    On the two-way street the backward lanelet runs against the road's
    reference line: 10 m into the lanelet is road s 90.  A stretch written in
    lanelet s used to be compared with road s, so it matched at the other end
    of the lane -- which is how a scenario "stopped at the goal" 60 m short.
    """

    FORWARD = 1001003  # road 0, lane -1: along the reference line
    BACKWARD = 1001005  # road 0, lane 1: against it

    @pytest.fixture(scope="class")
    def loaded_map(self) -> Generator[None, None, None]:
        yield from _load_map(
            TWO_WAY / "two_way_street.xodr", TWO_WAY / "lanelet2_map.osm"
        )

    def test_each_lanelet_is_addressed_as_its_own_lane(self, loaded_map: None) -> None:
        """Each side of a two-way road lands on its own lane of the road."""
        from autoware_carla_scenario.coordinate import to_opendrive

        for lanelet_id, lane in ((self.FORWARD, (0, -1)), (self.BACKWARD, (0, 1))):
            pose = to_opendrive(Lanelet2Pose(lanelet_id=lanelet_id, s=50.0))
            assert (int(pose.road_id), pose.lane_id) == lane

    def test_a_lanelet_stretch_is_read_in_lanelet_s(self, loaded_map: None) -> None:
        from autoware_carla_scenario.coordinate import to_carla_world, to_opendrive

        near_start = Lanelet2Pose(lanelet_id=self.BACKWARD, s=10.0)
        # The premise: the lanelet runs against the road, so its start is the
        # road's far end.
        assert to_opendrive(to_carla_world(near_start)).s == pytest.approx(
            90.0, abs=0.5
        )

        condition = EntityLanePositionCondition(
            "ego",
            Lanelet2Pose(lanelet_id=self.BACKWARD, s=0.0),
            _within("s", 5.0, 15.0),
            label="near_start",
        )
        assert condition.get_details()["frame"] == "lanelet2"
        result = condition.check(_world_at(near_start), elapsed=1.0)
        assert result is not None and result.passed
        assert f"lanelet {self.BACKWARD}" in result.message
        # Road s 5-15 is lanelet s 85-95: the other end of the lane, where the
        # stretch used to be found.
        far_end = Lanelet2Pose(lanelet_id=self.BACKWARD, s=90.0)
        assert condition.check(_world_at(far_end), elapsed=1.0) is None

    def test_the_lane_beside_it_is_not_the_lanelet(self, loaded_map: None) -> None:
        condition = EntityLanePositionCondition(
            "ego", Lanelet2Pose(lanelet_id=self.BACKWARD, s=0.0), label="lane"
        )
        beside = Lanelet2Pose(lanelet_id=self.FORWARD, s=50.0)
        assert condition.check(_world_at(beside), elapsed=1.0) is None
        here = Lanelet2Pose(lanelet_id=self.BACKWARD, s=50.0)
        assert condition.check(_world_at(here), elapsed=1.0) is not None

    def test_lanelet_t_is_left_of_the_lanelets_direction(
        self, loaded_map: None
    ) -> None:
        condition = EntityLanePositionCondition(
            "ego",
            Lanelet2Pose(lanelet_id=self.BACKWARD, s=0.0),
            _within("t", 0.5, 1.5),
            label="left",
        )
        left = Lanelet2Pose(lanelet_id=self.BACKWARD, s=30.0, t=1.0)
        right = Lanelet2Pose(lanelet_id=self.BACKWARD, s=30.0, t=-1.0)
        assert condition.check(_world_at(left), elapsed=1.0) is not None
        assert condition.check(_world_at(right), elapsed=1.0) is None

    def test_a_road_stretch_is_still_read_in_road_s(self, loaded_map: None) -> None:
        # The same place, addressed by road and lane: road s 90 is in [85, 95].
        condition = EntityLanePositionCondition(
            "ego",
            OpenDrivePose(road_id="0", lane_id=1, s=0.0),
            _within("s", 85.0, 95.0),
            label="road",
        )
        assert condition.get_details()["frame"] == "opendrive"
        near_start = Lanelet2Pose(lanelet_id=self.BACKWARD, s=10.0)
        result = condition.check(_world_at(near_start), elapsed=1.0)
        assert result is not None and "road '0'" in result.message

    def test_a_stop_on_a_lanelet_is_found_in_lanelet_s(self, loaded_map: None) -> None:
        condition = TemporaryStopCondition(
            "ego",
            stop_positions=[Lanelet2Pose(lanelet_id=self.BACKWARD, s=10.0)],
            s_margin=5.0,
            stop_duration=1.0,
            label="stop",
        )
        # Standing still 10 m into the lanelet, for longer than the duration.
        there = _world_at(Lanelet2Pose(lanelet_id=self.BACKWARD, s=10.0), speed=0.0)
        condition.check(there, elapsed=0.0)
        result = condition.check(there, elapsed=1.5)
        assert result is not None and result.passed
        # Standing still at road s 10 -- lanelet s 90 -- is not the stop.
        elsewhere = TemporaryStopCondition(
            "ego",
            stop_positions=[Lanelet2Pose(lanelet_id=self.BACKWARD, s=10.0)],
            s_margin=5.0,
            stop_duration=1.0,
            label="stop",
        )
        wrong = _world_at(Lanelet2Pose(lanelet_id=self.BACKWARD, s=90.0), speed=0.0)
        elsewhere.check(wrong, elapsed=0.0)
        assert elsewhere.check(wrong, elapsed=1.5) is None


class TestAStopMarginReachesAsFarAsItReaches:
    """A margin longer than the next lanelet carries on into the ones after it."""

    def test_the_margin_walks_on_through_short_lanelets(self) -> None:
        # 1 -> 2 (3 m) -> 3 (3 m) -> 4, and 1 <- 0 (10 m); 3 also loops back to 2.
        lengths = {0: 10.0, 1: 20.0, 2: 3.0, 3: 3.0, 4: 50.0}
        following = {1: [2], 2: [3], 3: [4, 2], 4: []}
        previous = {1: [0], 0: []}
        stretches: list[tuple[int, float, float]] = []

        def record(entity, lanelet_id, lo, hi, *, label):  # type: ignore[no-untyped-def]
            stretches.append((lanelet_id, lo, hi))
            return EntityLanePositionCondition(
                entity, OpenDrivePose(road_id="0", lane_id=-1, s=0.0), label=label
            )

        with (
            patch.object(
                TemporaryStopCondition,
                "_get_lanelet_length",
                side_effect=lengths.__getitem__,
            ),
            patch.object(
                TemporaryStopCondition,
                "_find_linked_lanelets",
                side_effect=lambda lid, d: (
                    following if d == "following" else previous
                )[lid],
            ),
            patch.object(
                TemporaryStopCondition,
                "_make_lanelet_segment_condition",
                side_effect=record,
            ),
        ):
            TemporaryStopCondition(
                "ego",
                stop_positions=[Lanelet2Pose(lanelet_id=1, s=18.0)],
                s_margin=10.0,
                label="stop",
            )
        # Past the end: 8 m, of which lanelet 2 holds 3, lanelet 3 the next 3
        # and lanelet 4 the last 2 -- and the loop back to 2 is not walked again.
        # Before the start nothing runs over: 18 - 10 is still on lanelet 1.
        assert stretches == [
            (1, 8.0, 20.0),
            (2, 0.0, 3.0),
            (3, 0.0, 3.0),
            (4, 0.0, 2.0),
        ]

    def test_a_ring_of_lanelets_reached_from_both_ends_ends(self) -> None:
        # #2219: lanelet 1 (4 m) and 2 (5 m) form a ring; the margin runs off
        # both ends of 1 into 2.  One visited set for both directions left
        # the second stretch out.
        lengths = {1: 4.0, 2: 5.0}
        links = {1: [2], 2: [1]}
        stretches: list[tuple[int, float, float]] = []

        def record(entity, lanelet_id, lo, hi, *, label):  # type: ignore[no-untyped-def]
            stretches.append((lanelet_id, lo, hi))
            return EntityLanePositionCondition(
                entity, OpenDrivePose(road_id="0", lane_id=-1, s=0.0), label=label
            )

        with (
            patch.object(
                TemporaryStopCondition,
                "_get_lanelet_length",
                side_effect=lengths.__getitem__,
            ),
            patch.object(
                TemporaryStopCondition,
                "_find_linked_lanelets",
                side_effect=lambda lid, d: links[lid],
            ),
            patch.object(
                TemporaryStopCondition,
                "_make_lanelet_segment_condition",
                side_effect=record,
            ),
        ):
            TemporaryStopCondition(
                "ego",
                stop_positions=[Lanelet2Pose(lanelet_id=1, s=2.0)],
                s_margin=10.0,
                label="stop",
            )
        assert stretches == [(1, 0.0, 4.0), (2, 0.0, 5.0), (2, 0.0, 5.0)]

    @pytest.mark.parametrize(
        ("predecessors", "expected"),
        [
            (
                [2, 1],
                [(10, 0.0, 10.0), (2, 0.0, 10.0), (1, 0.0, 1.0), (3, 87.0, 100.0)],
            ),
            (
                [1, 2],
                [(10, 0.0, 10.0), (1, 0.0, 1.0), (2, 0.0, 10.0), (3, 87.0, 100.0)],
            ),
        ],
    )
    def test_a_lanelet_reached_two_ways_gets_the_longer_stretch(
        self, predecessors: list[int], expected: list[tuple[int, float, float]]
    ) -> None:
        # #2367: 14 m run off the start of lanelet 10 into 2 (10 m) and 1
        # (1 m), both preceded by 3 (100 m).  Through 2, 4 m reach 3; through
        # 1, 13 m do -- whichever order the routing graph lists them in, 3 is
        # covered over [87, 100], once.
        lengths = {10: 10.0, 2: 10.0, 1: 1.0, 3: 100.0}
        previous = {10: predecessors, 2: [3], 1: [3], 3: []}
        stretches: list[tuple[int, float, float]] = []

        def record(entity, lanelet_id, lo, hi, *, label):  # type: ignore[no-untyped-def]
            stretches.append((lanelet_id, lo, hi))
            return EntityLanePositionCondition(
                entity, OpenDrivePose(road_id="0", lane_id=-1, s=0.0), label=label
            )

        with (
            patch.object(
                TemporaryStopCondition,
                "_get_lanelet_length",
                side_effect=lengths.__getitem__,
            ),
            patch.object(
                TemporaryStopCondition,
                "_find_linked_lanelets",
                side_effect=lambda lid, d: previous[lid] if d == "previous" else [],
            ),
            patch.object(
                TemporaryStopCondition,
                "_make_lanelet_segment_condition",
                side_effect=record,
            ),
        ):
            TemporaryStopCondition(
                "ego",
                stop_positions=[Lanelet2Pose(lanelet_id=10, s=1.0)],
                s_margin=15.0,
                label="stop",
            )
        assert stretches == expected

    def test_each_lanelet_is_walked_on_once_across_many_forks(self) -> None:
        # A chain of 16 forks that join again, the first branch listed always
        # the longer, and the gap narrowing down the chain: walked
        # depth-first, and again whenever a branch brings more, each fork
        # would double the walks of the forks after it (2**18 queries).
        lengths: dict[int, float] = {0: 10.0}
        following: dict[int, list[int]] = {0: []}
        join = 0
        for i in range(16):
            long, short, after = 3 * i + 1, 3 * i + 2, 3 * i + 3
            lengths.update({long: 1.0 + 0.5**i, short: 1.0, after: 0.001})
            following.update({join: [long, short], long: [after], short: [after]})
            following[after] = []
            join = after
        queried: list[int] = []

        def linked(lanelet_id: int, direction: str) -> list[int]:
            queried.append(lanelet_id)
            return following[lanelet_id] if direction == "following" else []

        reach: dict[int, float] = {0: math.inf}
        order: list[int] = []
        with (
            patch.object(
                TemporaryStopCondition,
                "_get_lanelet_length",
                side_effect=lengths.__getitem__,
            ),
            patch.object(
                TemporaryStopCondition, "_find_linked_lanelets", side_effect=linked
            ),
        ):
            TemporaryStopCondition._reach_lanelets(0, 1000.0, "following", reach, order)
        assert sorted(queried) == sorted(lengths)
        assert sorted(order) == sorted(set(lengths) - {0})
        # Every join gets what the short branches leave.
        assert reach[48] == pytest.approx(1000.0 - 16 * 1.001 + 0.001)


class TestAStopMarginReachesAcrossShortRoads:
    """A margin longer than the next road carries on into the roads beyond it.

    A map converted from Lanelet2 has roads as short as lanelets, so a 5 m
    margin often runs through a whole road and on into the next (#837).
    """

    @staticmethod
    def _stretches(
        lengths: dict[str, float],
        links: dict[tuple[str, str], list[tuple[str, str]]],
        pose: OpenDrivePose,
        s_margin: float,
    ) -> list[tuple[str, float, float]]:
        """The (road, lo, hi) stretches a stop at *pose* is matched on."""
        stretches: list[tuple[str, float, float]] = []

        def record(entity, road_id, lo, hi, *, label):  # type: ignore[no-untyped-def]
            stretches.append((road_id, lo, hi))
            return EntityLanePositionCondition(
                entity, OpenDrivePose(road_id=road_id, lane_id=-1, s=0.0), label=label
            )

        with (
            patch.object(
                TemporaryStopCondition,
                "_get_road_length",
                side_effect=lengths.__getitem__,
            ),
            patch.object(
                TemporaryStopCondition,
                "_find_linked_roads",
                side_effect=lambda rid, d: links.get((rid, d), []),
            ),
            patch.object(
                TemporaryStopCondition,
                "_make_road_segment_condition",
                side_effect=record,
            ),
        ):
            TemporaryStopCondition._build_position_conditions(
                "ego", pose, s_margin, label="stop"
            )
        return stretches

    def test_the_margin_walks_on_past_a_short_predecessor(self) -> None:
        # 0 (50 m) -> J (2 m) -> 1 (100 m), each joined at the end of the one
        # before: the 4 m before road 1 is 2 m of J and then 2 m of road 0.
        stretches = self._stretches(
            {"1": 100.0, "J": 2.0, "0": 50.0},
            {
                ("1", "predecessor"): [("J", "end")],
                ("J", "predecessor"): [("0", "end")],
            },
            OpenDrivePose("1", -1, s=1.0),
            5.0,
        )
        assert stretches == [("1", 0.0, 6.0), ("J", 0.0, 2.0), ("0", 48.0, 50.0)]

    def test_the_margin_walks_on_past_short_successors(self) -> None:
        # 8 m past the end of road 1: A (3 m, entered at its start), then B
        # (2 m) entered at its end -- so it is left through its start, into
        # B's predecessor C, entered at C's start, which takes the last 3 m.
        stretches = self._stretches(
            {"1": 100.0, "A": 3.0, "B": 2.0, "C": 50.0},
            {
                ("1", "successor"): [("A", "start")],
                ("A", "successor"): [("B", "end")],
                ("B", "predecessor"): [("C", "start")],
                # Not the way out of B: it was entered at its end.
                ("B", "successor"): [("X", "start")],
            },
            OpenDrivePose("1", -1, s=98.0),
            10.0,
        )
        assert stretches == [
            ("1", 88.0, 100.0),
            ("A", 0.0, 3.0),
            ("B", 0.0, 2.0),
            ("C", 0.0, 3.0),
        ]

    def test_a_predecessor_entered_at_its_start_is_left_through_its_end(
        self,
    ) -> None:
        # 4 m before road 1: K (1.5 m) meets road 1 with its own start, so the
        # remaining 2.5 m are at the end of K's successor L.
        stretches = self._stretches(
            {"1": 100.0, "K": 1.5, "L": 40.0},
            {
                ("1", "predecessor"): [("K", "start")],
                ("K", "successor"): [("L", "end")],
                ("K", "predecessor"): [("X", "end")],
            },
            OpenDrivePose("1", -1, s=1.0),
            5.0,
        )
        assert stretches == [("1", 0.0, 6.0), ("K", 0.0, 1.5), ("L", 37.5, 40.0)]

    def test_a_loop_of_short_roads_is_walked_once(self) -> None:
        # 1 -> A (3 m) -> B (3 m) -> {A, 1, C (5 m)}: the way back to A and to
        # road 1 is not walked again, and C takes 5 of the 12 m left.
        stretches = self._stretches(
            {"1": 100.0, "A": 3.0, "B": 3.0, "C": 5.0},
            {
                ("1", "successor"): [("A", "start")],
                ("A", "successor"): [("B", "start")],
                ("B", "successor"): [("A", "start"), ("1", "start"), ("C", "start")],
            },
            OpenDrivePose("1", -1, s=98.0),
            20.0,
        )
        assert stretches == [
            ("1", 78.0, 100.0),
            ("A", 0.0, 3.0),
            ("B", 0.0, 3.0),
            ("C", 0.0, 5.0),
        ]

    def test_a_ring_reached_from_both_ends_ends(self) -> None:
        # Road 1 (4 m) and R (5 m) form a ring; the margin runs off both ends
        # of road 1 into R, and neither side walks round the ring again.
        stretches = self._stretches(
            {"1": 4.0, "R": 5.0},
            {
                ("1", "predecessor"): [("R", "end")],
                ("1", "successor"): [("R", "start")],
                ("R", "predecessor"): [("1", "end")],
                ("R", "successor"): [("1", "start")],
            },
            OpenDrivePose("1", -1, s=2.0),
            10.0,
        )
        assert stretches == [("1", 0.0, 4.0), ("R", 0.0, 5.0), ("R", 0.0, 5.0)]

    def test_a_margin_that_ends_on_the_linked_road_goes_no_further(self) -> None:
        stretches = self._stretches(
            {"1": 100.0, "A": 3.0, "B": 50.0},
            {
                ("1", "successor"): [("A", "start")],
                ("A", "successor"): [("B", "start")],
            },
            OpenDrivePose("1", -1, s=97.0),
            6.0,
        )
        assert stretches == [("1", 91.0, 100.0), ("A", 0.0, 3.0)]

    @pytest.mark.parametrize("first", ["2", "1"])
    def test_a_road_reached_two_ways_gets_the_longer_stretch(self, first: str) -> None:
        # #2367, on roads: 14 m before road 10 run into 2 (10 m) and 1 (1 m),
        # both entered at their ends and both preceded by 3 (100 m).  Through
        # 1, 13 m reach 3 -- whichever is listed first.
        second = "1" if first == "2" else "2"
        stretches = self._stretches(
            {"10": 10.0, "2": 10.0, "1": 1.0, "3": 100.0},
            {
                ("10", "predecessor"): [(first, "end"), (second, "end")],
                ("2", "predecessor"): [("3", "end")],
                ("1", "predecessor"): [("3", "end")],
            },
            OpenDrivePose("10", -1, s=1.0),
            15.0,
        )
        spans = {"2": ("2", 0.0, 10.0), "1": ("1", 0.0, 1.0)}
        assert stretches == [
            ("10", 0.0, 10.0),
            spans[first],
            spans[second],
            ("3", 87.0, 100.0),
        ]


class TestAStopOnALaneletSpillsOntoTheLaneletsAroundIt:
    """What runs past a lanelet's end is taken from the lanelet after it."""

    @pytest.fixture(scope="class")
    def loaded_map(self) -> Generator[None, None, None]:
        yield from _load_map(XODR_PATH, OSM_PATH)

    def test_past_the_end_is_the_following_lanelet(self, loaded_map: None) -> None:
        from autoware_carla_scenario.coordinate import lanelet_length

        # On this map lanelet 183 is followed by 187.
        condition = TemporaryStopCondition(
            "ego",
            stop_positions=[Lanelet2Pose(lanelet_id=183, s=lanelet_length(183))],
            s_margin=5.0,
            label="stop",
        )
        watched: list[tuple[object, object]] = []

        def walk(node: object) -> None:
            if isinstance(node, dict):
                if "frame" in node:
                    watched.append((node["frame"], node["lanelet_id"]))
                for value in node.values():
                    walk(value)
            elif isinstance(node, list):
                for item in node:
                    walk(item)

        walk(condition.to_summary_dict())
        assert sorted(watched) == [("lanelet2", 183), ("lanelet2", 187)]


def _junction_network(
    xml: str, lines: dict[str, list[tuple[float, float]]]
) -> MagicMock:
    """A MapManager whose road network is the roads and junctions of *xml*,
    each road's reference line running through its *lines* points."""
    import numpy as np  # noqa: PLC0415
    from lxml import etree  # noqa: PLC0415

    from autoware_carla_scenario.maps.road_network import (  # noqa: PLC0415
        OpenDriveNetwork,
        OpenDriveRoad,
        ReferenceLine,
    )

    root = etree.fromstring(xml)
    roads = {}
    for road in root.findall("road"):
        line = np.array(lines[road.attrib["id"]])
        roads[road.attrib["id"]] = OpenDriveRoad(
            road, ReferenceLine(line, np.zeros(len(line)))
        )
    manager = MagicMock()
    manager.road_network = OpenDriveNetwork(root, roads)
    return manager


#: #2833's repro: road 1 runs from (0, 0) to (10, 0), both ends in junction
#: 9.  Connecting road 2 names road 1's end and leads on to road 3; road 5
#: leads from road 4 into road 1's start; road 10 names road 1 with no
#: contact point, and ends at its start.  Roads 7 and 6 name nothing and are
#: listed under road 1 as their connections' incoming road, as a converted
#: map lists a chain of connecting roads: 7 starts at road 1's end, 6 (the
#: next piece of the chain) 20 m on.
_JUNCTION_XML = """
<OpenDRIVE>
  <road id="1" junction="-1">
    <link>
      <predecessor elementType="junction" elementId="9"/>
      <successor elementType="junction" elementId="9"/>
    </link>
  </road>
  <road id="2" junction="9">
    <link>
      <predecessor elementType="road" elementId="1" contactPoint="end"/>
      <successor elementType="road" elementId="3" contactPoint="start"/>
    </link>
  </road>
  <road id="3" junction="-1"/>
  <road id="5" junction="9">
    <link>
      <predecessor elementType="road" elementId="4" contactPoint="end"/>
      <successor elementType="road" elementId="1" contactPoint="start"/>
    </link>
  </road>
  <road id="6" junction="9"/>
  <road id="7" junction="9"/>
  <road id="10" junction="9">
    <link>
      <successor elementType="road" elementId="1"/>
    </link>
  </road>
  <junction id="9">
    <connection id="0" incomingRoad="1" connectingRoad="2" contactPoint="start"/>
    <connection id="1" incomingRoad="4" connectingRoad="5" contactPoint="start"/>
    <connection id="2" incomingRoad="1" connectingRoad="7" contactPoint="start"/>
    <connection id="3" incomingRoad="1" connectingRoad="6" contactPoint="start"/>
    <connection id="4" incomingRoad="11" connectingRoad="10" contactPoint="start"/>
  </junction>
</OpenDRIVE>
"""

_JUNCTION_LINES: dict[str, list[tuple[float, float]]] = {
    "1": [(0.0, 0.0), (10.0, 0.0)],
    "2": [(10.0, 0.0), (20.0, 0.0)],
    "3": [(20.0, 0.0), (70.0, 0.0)],
    "5": [(-10.0, 0.0), (0.0, 0.0)],
    "6": [(30.0, 0.0), (40.0, 0.0)],
    "7": [(10.0, 0.0), (10.0, 10.0)],
    "10": [(0.0, -10.0), (0.0, 0.0)],
}


class TestALinkWithoutAContactPointJoinsTheEndsThatTouch:
    """A road link that leaves out ``contactPoint`` reaches the far road by
    the end that lies at this road's end, even where the far road is drawn
    the other way (#4595)."""

    def test_a_reversed_successor_is_entered_at_its_end(self) -> None:
        xml = """
<OpenDRIVE>
  <road id="1" junction="-1">
    <link><successor elementType="road" elementId="2"/></link>
  </road>
  <road id="2" junction="-1"/>
</OpenDRIVE>
"""
        # Road 2 runs x 20 -> 10: its end meets road 1's end.
        lines = {"1": [(0.0, 0.0), (10.0, 0.0)], "2": [(20.0, 0.0), (10.0, 0.0)]}
        with patch.object(
            MapManager, "get_instance", return_value=_junction_network(xml, lines)
        ):
            assert TemporaryStopCondition._find_linked_roads("1", "successor") == [
                ("2", "end")
            ]


class TestAStopMarginSpillsIntoAJunction:
    """A margin past a road's end into a junction is matched on the
    junction's connecting roads, as a Lanelet2 stop's is on its lanelets
    (#2833)."""

    @pytest.fixture
    def network(self) -> Generator[None, None, None]:
        with patch.object(
            MapManager,
            "get_instance",
            return_value=_junction_network(_JUNCTION_XML, _JUNCTION_LINES),
        ):
            yield

    def test_the_connecting_roads_at_that_end(self, network: None) -> None:
        # Past road 1's end: road 2 (it names road 1's end) and road 7 (no
        # link of its own, but it starts there) -- not road 5 or 10, which
        # join road 1's start, nor road 6, a piece deep in the junction.
        assert TemporaryStopCondition._find_linked_roads("1", "successor") == [
            ("2", "start"),
            ("7", "start"),
        ]
        # Before road 1's start: road 5, which leads into it, entered at its
        # end, and road 10, whose link has no contact point but which ends
        # there -- not road 7, which touches road 1's end only.
        assert TemporaryStopCondition._find_linked_roads("1", "predecessor") == [
            ("5", "end"),
            ("10", "end"),
        ]

    def test_the_overflow_is_matched_in_the_junction(self, network: None) -> None:
        stretches: list[tuple[str, float, float]] = []

        def record(entity, road_id, lo, hi, *, label):  # type: ignore[no-untyped-def]
            stretches.append((road_id, lo, hi))
            return EntityLanePositionCondition(
                entity, OpenDrivePose(road_id=road_id, lane_id=-1, s=0.0), label=label
            )

        lengths = {"1": 10.0, "2": 10.0, "3": 50.0, "5": 10.0, "7": 10.0, "10": 10.0}
        with (
            patch.object(
                TemporaryStopCondition,
                "_get_road_length",
                side_effect=lengths.__getitem__,
            ),
            patch.object(
                TemporaryStopCondition,
                "_make_road_segment_condition",
                side_effect=record,
            ),
        ):
            TemporaryStopCondition._build_position_conditions(
                "ego", OpenDrivePose("1", -1, s=9.0), 5.0, label="stop"
            )
        # [4, 14] around s=9: the 4 m past road 1's end are in the junction.
        assert stretches == [("1", 4.0, 10.0), ("2", 0.0, 4.0), ("7", 0.0, 4.0)]


class TestAStopBeforeAJunctionOnTheFixtureMap:
    """On the nishishinjuku map road 127 runs into junction 1000, where
    connecting road 416 takes it on to road 128."""

    @pytest.fixture(scope="class")
    def loaded_map(self) -> Generator[None, None, None]:
        yield from _load_map(XODR_PATH, OSM_PATH)

    def test_the_margin_reaches_the_connecting_road(self, loaded_map: None) -> None:
        length = TemporaryStopCondition._get_road_length("127")
        past_end = [
            (road_id, round(lo, 3), round(hi, 3))
            for road_id, lo, hi in _road_stretches(
                OpenDrivePose("127", -1, s=length - 1.0), 5.0
            )
        ]
        assert past_end[0][0] == "127"
        assert ("416", 0.0, 4.0) in past_end
        # And back from road 128, into 416 and 417, which lead into it.
        before_start = _road_stretches(OpenDrivePose("128", -1, s=1.0), 3.0)
        assert sorted(road_id for road_id, _, _ in before_start) == [
            "128",
            "416",
            "417",
        ]

    def test_a_chain_s_later_pieces_are_not_at_the_road_s_end(
        self, loaded_map: None
    ) -> None:
        # The junction after road 252 lists 722-725 under it too, though they
        # start 36-66 m on (722 after 731, 723-725 after 722): a stop at its
        # end must not pass with the ego halted that deep in the junction.
        length = TemporaryStopCondition._get_road_length("252")
        past_end = {
            road_id
            for road_id, _, _ in _road_stretches(
                OpenDrivePose("252", -1, s=length - 1.0), 5.0
            )
        }
        assert {"729", "730", "731"} <= past_end
        assert not past_end & {"722", "723", "724", "725"}
        # Road 222: 684 starts at its end; 670, 674 and 675 28.5 m after it.
        assert TemporaryStopCondition._find_linked_roads("222", "successor") == [
            ("684", "start")
        ]

    def test_a_road_with_both_ends_in_one_junction(self, loaded_map: None) -> None:
        # Road 221's connection to 668 starts 23 m from its start and 26 m
        # from its end (668 follows 664): at neither end.
        for direction in ("successor", "predecessor"):
            linked = TemporaryStopCondition._find_linked_roads("221", direction)
            assert "668" not in {road_id for road_id, _ in linked}

    def test_a_connecting_road_at_the_end_is_kept(self, loaded_map: None) -> None:
        # 434 links only to 133 at its start, but starts where road 135 ends.
        linked = TemporaryStopCondition._find_linked_roads("135", "successor")
        assert {"434", "436", "439"} <= {road_id for road_id, _ in linked}


def _road_stretches(
    pose: OpenDrivePose, s_margin: float
) -> list[tuple[str, float, float]]:
    """The (road, lo, hi) stretches a stop at *pose* is matched on."""
    found: list[tuple[str, float, float]] = []
    original = TemporaryStopCondition._make_road_segment_condition

    def record(entity, road_id, lo, hi, *, label):  # type: ignore[no-untyped-def]
        found.append((road_id, lo, hi))
        return original(entity, road_id, lo, hi, label=label)

    with patch.object(
        TemporaryStopCondition, "_make_road_segment_condition", side_effect=record
    ):
        TemporaryStopCondition(
            "ego", stop_positions=[pose], s_margin=s_margin, label="stop"
        )
    return found


class TestAnOpenDriveAddressNeedsNoMap:
    """An address already in the runtime's frame is passed straight through.

    This is what keeps the constructor usable without a loaded map, which the
    unit tests above and every hand-written scenario written in OpenDRIVE rely
    on: only a Lanelet2 or CARLA address has to be resolved against a map.
    """

    def test_no_map_is_consulted(self, without_a_map: None) -> None:
        condition = EntityLanePositionCondition(
            "ego", OpenDrivePose(road_id="80", lane_id=2, s=0.0), label="ego_lane"
        )

        details = condition.get_details()
        assert details["road_id"] == "80"
        assert details["lane_id"] == 2


class _StraightLaneMap:
    """A CARLA map of one straight driving lane along +x, 3.5 m wide and
    centred on y = 0: road 80, lane -1.

    ``get_waypoint(project_to_road=False)`` finds the lane only under it, as
    CARLA's does; with the default ``project_to_road=True`` it snaps any point
    onto the lane's centre, however far off it is.
    """

    WIDTH = 3.5

    def __init__(self) -> None:
        self.queries: list[bool] = []

    def get_waypoint(
        self, location: object, project_to_road: bool = True, lane_type: int = 0
    ) -> object:
        import typesafe_carla.carla as carla

        self.queries.append(project_to_road)
        x, y = float(location.x), float(location.y)  # type: ignore[attr-defined]
        if not project_to_road and abs(y) > self.WIDTH / 2.0:
            return None
        from types import SimpleNamespace

        return SimpleNamespace(
            road_id=80,
            lane_id=-1,
            lane_type=int(carla.LaneType.Driving),
            lane_width=self.WIDTH,
            transform=SimpleNamespace(
                location=SimpleNamespace(x=x, y=0.0, z=0.0),
                rotation=SimpleNamespace(yaw=0.0),
            ),
            get_left_lane=lambda: None,
            get_right_lane=lambda: None,
        )


class TestAnOpenDriveLaneIsOnlyMatchedOnTheLane:
    """The OpenDRIVE conversion snaps to the nearest driving lane at any
    distance, so the condition asks first whether the entity is on one: a
    walker on the sidewalk beside road 80 is not on road 80, lane -1 (#2528)."""

    @pytest.fixture
    def lane_map(self) -> Generator[_StraightLaneMap, None, None]:
        saved = MapManager._instance
        MapManager._instance = None
        fake = _StraightLaneMap()
        MapManager.get_instance()._carla_map = fake  # type: ignore[assignment]
        # What the conversion reports for every point: the snapped lane.
        with patch(
            "autoware_carla_scenario.conditions.composition.entity_lane_position.to_opendrive",
            return_value=OpenDrivePose(road_id="80", lane_id=-1, s=10.0, t=0.0),
        ):
            yield fake
        MapManager._instance = saved

    def _condition(self) -> EntityLanePositionCondition:
        return EntityLanePositionCondition(
            "ego", OpenDrivePose(road_id="80", lane_id=-1, s=0.0), label="on_lane"
        )

    def test_an_entity_on_the_lane_matches(self, lane_map: _StraightLaneMap) -> None:
        result = self._condition().check(
            _make_world_with_actor("ego", 10.0, 1.0), elapsed=1.0
        )
        assert result is not None and result.passed
        assert False in lane_map.queries  # asked without projecting

    def test_an_entity_beside_the_road_does_not(
        self, lane_map: _StraightLaneMap
    ) -> None:
        """5 m from the lane's centre: on the sidewalk, not on lane -1."""
        world = _make_world_with_actor("ego", 10.0, 5.0)
        assert self._condition().check(world, elapsed=1.0) is None

    def test_nor_for_a_condition_on_any_lane_of_the_road(
        self, lane_map: _StraightLaneMap
    ) -> None:
        condition = EntityLanePositionCondition.anywhere_on_road(
            "ego", "80", label="on_road"
        )
        assert condition.check(_make_world_with_actor("ego", 10.0, 30.0), 1.0) is None
        assert condition.check(_make_world_with_actor("ego", 10.0, 0.0), 1.0)

    def test_without_a_carla_map_it_matches_as_before(self) -> None:
        """The brute-force conversion then used cannot tell; nothing to ask."""
        saved = MapManager._instance
        MapManager._instance = None
        try:
            with patch(
                "autoware_carla_scenario.conditions.composition.entity_lane_position.to_opendrive",
                return_value=OpenDrivePose(road_id="80", lane_id=-1, s=10.0, t=0.0),
            ):
                result = self._condition().check(
                    _make_world_with_actor("ego", 10.0, 5.0), elapsed=1.0
                )
        finally:
            MapManager._instance = saved
        assert result is not None and result.passed


def test_a_guard_reads_a_gone_entity_quietly(caplog: pytest.LogCaptureFixture) -> None:
    """A composition condition's guard on an entity that is gone (despawned)
    is nothing to check, not an error each tick; the ego's own existence
    condition still says it."""
    import logging as _logging

    from autoware_carla_scenario.conditions import EntityExistenceCondition

    class _Empty:
        id = 4242

        def get_actors(self) -> list:
            return []

        def get_actor(self, actor_id: int) -> None:
            return None

    world = _Empty()
    guard = EntityExistenceCondition("npc9", label="g", quiet=True)
    loud = EntityExistenceCondition("ego", label="e")
    with caplog.at_level(_logging.DEBUG):
        for t in range(5):
            assert guard.check(world, float(t)) is not None  # type: ignore[arg-type]
        assert [r.levelno for r in caplog.records] == [_logging.DEBUG]
        caplog.clear()
        loud.check(world, 0.0)  # type: ignore[arg-type]
        assert [r.levelno for r in caplog.records] == [_logging.ERROR]


def test_a_guard_reads_an_entity_parked_under_the_map_as_not_there() -> None:
    """Not yet brought in: a despawn trigger's standstill and distance say
    nothing of it (it was despawned before it ever appeared)."""
    from types import SimpleNamespace as _NS

    from autoware_carla_scenario.conditions import EntityExistenceCondition
    from autoware_carla_scenario.conditions import base as base_module

    where = _NS(x=415.0, y=57.0, z=-499.7)
    actor = _NS(get_location=lambda: where)
    original = base_module.find_actor_in_world
    base_module.find_actor_in_world = lambda world, name: actor  # type: ignore[assignment]
    try:
        guard = EntityExistenceCondition("npc9", label="g", quiet=True)
        assert guard.check(None, 1.0) is not None  # type: ignore[arg-type]
        assert EntityExistenceCondition("npc9", label="e").check(None, 1.0) is None  # type: ignore[arg-type]
        where.z = 0.9
        assert guard.check(None, 2.0) is None  # type: ignore[arg-type]
    finally:
        base_module.find_actor_in_world = original  # type: ignore[assignment]
