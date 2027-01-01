"""Unit tests for the CARLA -> alpasim observation bridge.

The handedness flip is the subtle part: CARLA's world is left-handed (y = South,
yaw clockwise) while the driver contract is right-handed.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import MagicMock

from typing import Optional

import numpy as np
import pytest

from autoware_carla_scenario.driver.base import EgoObservation
from autoware_carla_scenario.driver.geometry import Pose
from autoware_carla_scenario.driver.observation import (
    RouteLine,
    AccelerationEstimate,
    camera_extrinsics_to_rig,
    ego_observation,
    ego_observations,
    encode_frame_jpeg,
    rear_axle_offset,
    route_reference_trajectory,
    route_waypoints_in_rig,
    to_local_pose,
    to_local_pose_3d,
    to_local_vector,
    _walked_on,
)


def _transform(x=0.0, y=0.0, z=0.0, yaw=0.0) -> SimpleNamespace:
    return SimpleNamespace(
        location=SimpleNamespace(x=x, y=y, z=z),
        rotation=SimpleNamespace(roll=0.0, pitch=0.0, yaw=yaw),
    )


def _actor(transform: SimpleNamespace, **kinematics) -> MagicMock:
    actor = MagicMock()
    actor.get_transform.return_value = transform
    actor.get_location.return_value = transform.location
    actor.get_velocity.return_value = SimpleNamespace(
        **kinematics.get("velocity", {"x": 0.0, "y": 0.0, "z": 0.0})
    )
    actor.get_acceleration.return_value = SimpleNamespace(
        **kinematics.get("acceleration", {"x": 0.0, "y": 0.0, "z": 0.0})
    )
    actor.get_angular_velocity.return_value = SimpleNamespace(
        **kinematics.get("angular_velocity", {"x": 0.0, "y": 0.0, "z": 0.0})
    )
    return actor


# ---------------------------------------------------------------------------
# Handedness
# ---------------------------------------------------------------------------


def test_local_pose_flips_y_and_yaw() -> None:
    pose = to_local_pose(_transform(x=10.0, y=20.0, z=1.0, yaw=90.0))
    assert np.allclose(pose.position, [10.0, -20.0, 1.0])
    assert pose.yaw == pytest.approx(math.radians(-90.0))


def test_rear_axle_offset_shifts_backwards_along_heading() -> None:
    """A vehicle facing CARLA +x has its rig origin 1.4 m behind the actor origin."""
    pose = to_local_pose(_transform(x=10.0, y=0.0, yaw=0.0), rear_axle_offset_m=-1.4)
    assert np.allclose(pose.position, [8.6, 0.0, 0.0], atol=1e-6)


def test_rear_axle_offset_follows_the_vehicle_heading() -> None:
    """Facing CARLA +y (south), the shift must go along the local -y axis."""
    pose = to_local_pose(_transform(x=0.0, y=0.0, yaw=90.0), rear_axle_offset_m=-1.4)
    assert np.allclose(pose.position, [0.0, 1.4, 0.0], atol=1e-6)


def test_velocity_is_reported_in_the_rig_frame() -> None:
    """A vehicle facing CARLA +y moving along CARLA +y is moving straight ahead."""
    actor = _actor(_transform(yaw=90.0), velocity={"x": 0.0, "y": 5.0, "z": 0.0})
    observation = ego_observation(actor, timestamp_us=1_000)
    assert np.allclose(observation.linear_velocity, [5.0, 0.0, 0.0], atol=1e-6)
    assert observation.speed_mps == pytest.approx(5.0)


def test_angular_velocity_flips_sign_with_the_handedness() -> None:
    """Yaw rate is a pseudovector: the reflection adds a sign flip."""
    actor = _actor(_transform(), angular_velocity={"x": 0.0, "y": 0.0, "z": 90.0})
    observation = ego_observation(actor, timestamp_us=0)
    assert observation.angular_velocity[2] == pytest.approx(
        -math.radians(90.0), abs=1e-9
    )


def test_acceleration_is_rotated_into_the_rig_frame() -> None:
    actor = _actor(_transform(yaw=180.0), acceleration={"x": -2.0, "y": 0.0, "z": 0.0})
    observation = ego_observation(actor, timestamp_us=0)
    assert np.allclose(observation.linear_acceleration, [2.0, 0.0, 0.0], atol=1e-6)


def test_observation_carries_its_timestamp() -> None:
    observation = ego_observation(_actor(_transform()), timestamp_us=123_456)
    assert observation.timestamp_us == 123_456


# ---------------------------------------------------------------------------
# Velocity at the rig origin (base_link), not the actor origin (#878)
# ---------------------------------------------------------------------------


def _bicycle_actor(
    yaw_deg: float, speed_mps: float, yaw_rate_rps: float, offset_m: float
) -> MagicMock:
    """An actor in kinematic-bicycle motion: its rear axle, *offset_m* along its x
    axis from the actor origin, moves at *speed_mps* straight along the heading,
    turning at *yaw_rate_rps* (local frame, positive left).  CARLA reports the
    actor origin's velocity, which is that plus ``w x (r_origin - r_axle)``."""
    heading = -math.radians(yaw_deg)
    forward = np.array([math.cos(heading), math.sin(heading)])
    left = np.array([-math.sin(heading), math.cos(heading)])
    origin = speed_mps * forward - yaw_rate_rps * offset_m * left
    return _actor(
        _transform(yaw=yaw_deg),
        velocity={"x": origin[0], "y": -origin[1], "z": 0.0},
        angular_velocity={"x": 0.0, "y": 0.0, "z": -math.degrees(yaw_rate_rps)},
    )


@pytest.mark.parametrize(
    ("speed_mps", "yaw_rate_rps"),
    [
        (5.0, 0.0),  # straight
        (5.0, 0.33),  # turning left
        (5.0, -0.33),  # turning right
        (-2.0, 0.2),  # reversing while turning
        (-2.0, -0.2),
    ],
)
@pytest.mark.parametrize("yaw_deg", [0.0, 37.0, -120.0])
def test_base_link_velocity_has_no_lateral_slip(
    speed_mps: float, yaw_rate_rps: float, yaw_deg: float
) -> None:
    """The issue's case: a rear axle 1.4 m behind the actor origin, moving 5 m/s
    and turning at 0.33 rad/s, reported [5, 0.462, 0] instead of [5, 0, 0]."""
    actor = _bicycle_actor(yaw_deg, speed_mps, yaw_rate_rps, offset_m=-1.4)
    observation = ego_observation(actor, timestamp_us=0, rear_axle_offset_m=-1.4)
    assert np.allclose(observation.linear_velocity, [speed_mps, 0.0, 0.0], atol=1e-9)
    assert observation.angular_velocity[2] == pytest.approx(yaw_rate_rps)
    assert observation.speed_mps == pytest.approx(abs(speed_mps))


def test_issue_878_reproduction() -> None:
    actor = _actor(
        _transform(),
        velocity={"x": 5.0, "y": -0.33 * 1.4, "z": 0.0},
        angular_velocity={"x": 0.0, "y": 0.0, "z": -math.degrees(0.33)},
    )
    observation = ego_observation(actor, timestamp_us=0, rear_axle_offset_m=-1.4)
    assert np.allclose(observation.linear_velocity, [5.0, 0.0, 0.0], atol=1e-9)
    assert observation.speed_mps == pytest.approx(5.0)


def test_without_yaw_rate_the_velocity_is_the_actor_origin_s() -> None:
    velocity = {"x": 3.0, "y": -1.0, "z": 0.5}
    actor = _actor(_transform(yaw=30.0), velocity=velocity)
    shifted = ego_observation(actor, timestamp_us=0, rear_axle_offset_m=-1.4)
    unshifted = ego_observation(actor, timestamp_us=0)
    assert np.allclose(shifted.linear_velocity, unshifted.linear_velocity)
    assert shifted.speed_mps == pytest.approx(unshifted.speed_mps)
    assert shifted.speed_mps == pytest.approx(math.sqrt(9.0 + 1.0 + 0.25))


def test_pitch_rate_moves_the_rear_axle_vertically() -> None:
    """``w x r`` in full: pitching nose-down (local +y rate) about the actor
    origin lifts the rear axle behind it."""
    # CARLA's y rate is local -(-y) = +y after the axial flip: positive pitch-down.
    actor = _actor(
        _transform(), angular_velocity={"x": 0.0, "y": math.degrees(0.5), "z": 0.0}
    )
    observation = ego_observation(actor, timestamp_us=0, rear_axle_offset_m=-2.0)
    assert observation.angular_velocity[1] == pytest.approx(0.5)
    assert np.allclose(observation.linear_velocity, [0.0, 0.0, 1.0], atol=1e-9)


# ---------------------------------------------------------------------------
# Rear-axle offset derivation
# ---------------------------------------------------------------------------


def test_explicit_override_wins() -> None:
    assert rear_axle_offset(MagicMock(), override=-1.25) == pytest.approx(-1.25)


def test_falls_back_to_the_bounding_box() -> None:
    """Without usable wheel physics, a quarter of the box length is the estimate."""
    actor = MagicMock()
    actor.get_physics_control.side_effect = RuntimeError("no physics")
    actor.bounding_box.extent.x = 2.4
    assert rear_axle_offset(actor) == pytest.approx(-1.2)


def test_implausible_wheel_positions_fall_back(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """CARLA 0.9.x reports wheels in world centimetres, which lands far off."""
    actor = _actor(_transform())
    wheel = SimpleNamespace(position=SimpleNamespace(x=50_000.0, y=0.0, z=0.0))
    actor.get_physics_control.return_value = SimpleNamespace(wheels=[wheel] * 4)
    actor.bounding_box.extent.x = 2.4

    with caplog.at_level("WARNING"):
        offset = rear_axle_offset(actor)

    assert offset == pytest.approx(-1.2)
    assert "implausible" in caplog.text


def test_carla_0_10_wheels_fall_back_to_the_bounding_box() -> None:
    """CARLA 0.10 calls the wheel position ``location`` and leaves it at zero."""
    actor = _actor(_transform())
    wheel = SimpleNamespace(location=SimpleNamespace(x=0.0, y=0.0, z=0.0))
    actor.get_physics_control.return_value = SimpleNamespace(wheels=[wheel] * 4)
    actor.bounding_box.extent.x = 2.446

    assert rear_axle_offset(actor) == pytest.approx(-1.223)


def test_unreadable_geometry_yields_zero() -> None:
    actor = MagicMock()
    actor.get_physics_control.side_effect = RuntimeError("no physics")
    type(actor).bounding_box = property(
        lambda self: (_ for _ in ()).throw(RuntimeError("no bbox"))
    )
    assert rear_axle_offset(actor) == pytest.approx(0.0)


def _rear_wheels(**rear: object) -> list[SimpleNamespace]:
    front = SimpleNamespace(position=SimpleNamespace(x=1.0, y=1.0, z=1.0))
    return [front, front, SimpleNamespace(**rear), SimpleNamespace(**rear)]


def test_carla_0_9_wheel_positions_give_the_offset() -> None:
    """World centimetres, brought into the rig frame of the actor."""
    actor = _actor(_transform(x=10.0))
    actor.get_physics_control.return_value = SimpleNamespace(
        wheels=_rear_wheels(position=SimpleNamespace(x=850.0, y=0.0, z=30.0))
    )
    assert rear_axle_offset(actor) == pytest.approx(-1.5)


def test_carla_1_0_wheel_locations_in_metres_give_the_offset() -> None:
    """CARLA 1.0 names it ``location`` and reports world metres: a
    vehicle.mini.cooper at x = 590 has its rear wheels 1.626 m behind it,
    where read as centimetres they were 584 m off and the box (1.138 m)
    stood in for them."""
    actor = _actor(_transform(x=590.0))
    actor.get_physics_control.return_value = SimpleNamespace(
        wheels=_rear_wheels(
            position=None, location=SimpleNamespace(x=588.374, y=0.913, z=0.3)
        )
    )
    actor.bounding_box.extent.x = 2.276
    assert rear_axle_offset(actor) == pytest.approx(-1.626)


@pytest.mark.parametrize("y", [0.0, 300.0])
@pytest.mark.parametrize("x", [1.47, 1.53])
def test_centimetres_in_the_band_are_not_read_as_metres(x: float, y: float) -> None:
    """A centimetre server (CARLA 0.9.x) with the car about 1.5 m
    from the world origin along its heading: read as metres, the rear wheels'
    mean forward offset (x - 1.5 m, in centimetres, less x) still lands within
    5 m of the car (-4.47 m and +1.47 m), but each wheel lands tens of metres
    or more to its side, so centimetres are taken and the axle is 1.5 m
    behind (#3043)."""
    actor = _actor(_transform(x=x, y=y))
    rear_x_cm = (x - 1.5) * 100.0
    actor.get_physics_control.return_value = SimpleNamespace(
        wheels=[
            SimpleNamespace(position=SimpleNamespace(x=1.0, y=1.0, z=1.0)),
            SimpleNamespace(position=SimpleNamespace(x=1.0, y=1.0, z=1.0)),
            SimpleNamespace(
                position=None,
                location=SimpleNamespace(x=rear_x_cm, y=y * 100.0 - 80.0, z=30.0),
            ),
            SimpleNamespace(
                position=None,
                location=SimpleNamespace(x=rear_x_cm, y=y * 100.0 + 80.0, z=30.0),
            ),
        ]
    )
    actor.bounding_box.extent.x = 2.3
    actor.bounding_box.extent.y = 0.9
    assert rear_axle_offset(actor) == pytest.approx(-1.5)


def test_the_wheelbase_is_between_the_axles_in_either_unit() -> None:
    """vehicle.mini.cooper on CARLA 1.0: front axle 1.37 m ahead, rear 1.626
    m behind, in world metres -- or the same in CARLA 0.9.x's centimetres."""
    from autoware_carla_scenario.driver.observation import wheelbase

    def car(scale: float) -> MagicMock:
        actor = _actor(_transform(x=590.0))
        front = SimpleNamespace(
            location=SimpleNamespace(x=591.37 * scale, y=0.9 * scale, z=0.3 * scale)
        )
        rear = SimpleNamespace(
            location=SimpleNamespace(x=588.374 * scale, y=0.9 * scale, z=0.3 * scale)
        )
        actor.get_physics_control.return_value = SimpleNamespace(
            wheels=[front, front, rear, rear]
        )
        return actor

    assert wheelbase(car(1.0)) == pytest.approx(2.996)
    assert wheelbase(car(100.0)) == pytest.approx(2.996)


def test_zero_wheel_locations_give_no_wheelbase() -> None:
    from autoware_carla_scenario.driver.observation import wheelbase

    actor = _actor(_transform())
    wheel = SimpleNamespace(location=SimpleNamespace(x=0.0, y=0.0, z=0.0))
    actor.get_physics_control.return_value = SimpleNamespace(wheels=[wheel] * 4)
    assert wheelbase(actor) is None


def test_a_wheel_without_a_position_reads_its_location() -> None:
    actor = _actor(_transform(x=10.0))
    actor.get_physics_control.return_value = SimpleNamespace(
        wheels=_rear_wheels(
            position=None, location=SimpleNamespace(x=850.0, y=0.0, z=30.0)
        )
    )
    assert rear_axle_offset(actor) == pytest.approx(-1.5)


class _FalsePoint:
    x = y = z = 850.0

    def __bool__(self) -> bool:
        return False


def test_a_false_position_without_a_location_is_no_point() -> None:
    # `getattr(w, "position", None) or getattr(w, "location", None)`: None.
    actor = _actor(_transform(x=10.0))
    actor.get_physics_control.return_value = SimpleNamespace(
        wheels=_rear_wheels(position=_FalsePoint())
    )
    actor.bounding_box.extent.x = 2.4
    assert rear_axle_offset(actor) == pytest.approx(-1.2)


@pytest.mark.parametrize("error", [AttributeError, RuntimeError, TypeError])
def test_each_physics_error_falls_back_and_each_bbox_error_yields_zero(
    error: type[Exception], caplog: pytest.LogCaptureFixture
) -> None:
    # Not a MagicMock, which answers a property's AttributeError with a mock.
    class Actor:
        def get_physics_control(self) -> None:
            raise error("no physics")

        @property
        def bounding_box(self) -> None:
            raise error("no bbox")

    actor = Actor()
    with caplog.at_level("WARNING"):
        assert rear_axle_offset(actor) == pytest.approx(0.0)
    assert "Could not determine the rear-axle offset" in caplog.text


@pytest.mark.parametrize("length", [math.nan, math.inf, -math.inf])
def test_a_box_of_no_finite_length_yields_zero(
    length: float, caplog: pytest.LogCaptureFixture
) -> None:
    """A NaN or infinite box locates no axle: the actor origin, with a warning."""
    actor = MagicMock()
    actor.get_physics_control.side_effect = RuntimeError("no physics")
    actor.bounding_box.extent.x = length
    with caplog.at_level("WARNING"):
        assert rear_axle_offset(actor) == 0.0
    assert "Could not determine the rear-axle offset" in caplog.text


def test_another_physics_error_propagates() -> None:
    actor = MagicMock()
    actor.get_physics_control.side_effect = ValueError("not ours")
    with pytest.raises(ValueError):
        rear_axle_offset(actor)


# ---------------------------------------------------------------------------
# Route
# ---------------------------------------------------------------------------


def _map_along_x() -> MagicMock:
    carla_map = MagicMock()

    def _waypoint_at(distance: float) -> MagicMock:
        waypoint = MagicMock()
        waypoint.transform.location = SimpleNamespace(x=distance, y=0.0, z=0.0)
        waypoint.next.side_effect = lambda step: [_waypoint_at(distance + step)]
        return waypoint

    carla_map.get_waypoint.return_value = _waypoint_at(0.0)
    return carla_map


def test_route_is_walked_at_the_requested_resolution() -> None:
    """Out to and including the horizon, as along a route line (#3092): the
    lane walk stopped a step short, at 8 m of 10."""
    actor = _actor(_transform())
    pose = to_local_pose(actor.get_transform())
    route = route_waypoints_in_rig(
        _map_along_x(), actor, pose, horizon_m=10.0, resolution_m=2.0
    )
    assert route.shape == (6, 3)
    assert np.allclose(route[:, 0], [0.0, 2.0, 4.0, 6.0, 8.0, 10.0], atol=1e-6)


def test_route_stops_when_the_road_ends() -> None:
    carla_map = MagicMock()
    waypoint = MagicMock()
    waypoint.transform.location = SimpleNamespace(x=0.0, y=0.0, z=0.0)
    waypoint.next.return_value = []
    carla_map.get_waypoint.return_value = waypoint

    actor = _actor(_transform())
    route = route_waypoints_in_rig(
        carla_map, actor, to_local_pose(actor.get_transform())
    )
    assert route.shape == (1, 3)


class _LaneWaypoint:
    """A waypoint on a straight lane along CARLA's ``heading_deg``, at
    *station* metres from the lane's start (``start``), which has no
    predecessor; past it, *ways_in* lanes lead in (as at a merge), the extra
    ones offset sideways by 3 m in CARLA's +y."""

    def __init__(
        self, station: float, heading_deg: float = 0.0, ways_in: int = 1, lane: int = 0
    ) -> None:
        self.station = station
        self.heading_deg = heading_deg
        self.ways_in = ways_in
        self.lane = lane
        yaw = math.radians(heading_deg)
        side = 3.0 * lane
        self.transform = SimpleNamespace(
            location=SimpleNamespace(
                x=station * math.cos(yaw) - side * math.sin(yaw),
                y=station * math.sin(yaw) + side * math.cos(yaw),
                z=0.0,
            )
        )

    def next(self, step: float) -> list:
        return [_LaneWaypoint(self.station + step, self.heading_deg, self.ways_in)]

    def previous(self, step: float) -> list:
        station = self.station - step
        if station < 0.0:
            return []
        # The lane nearest the rig listed last, so taking the first one fails.
        return [
            _LaneWaypoint(station, self.heading_deg, self.ways_in, lane)
            for lane in reversed(range(self.ways_in))
        ]


class _LaneMap:
    """``get_waypoint`` projects onto the lane exactly, as CARLA's does."""

    def __init__(self, heading_deg: float = 0.0, ways_in: int = 1) -> None:
        self.heading_deg = heading_deg
        self.ways_in = ways_in

    def get_waypoint(self, location: SimpleNamespace) -> _LaneWaypoint:
        yaw = math.radians(self.heading_deg)
        station = location.x * math.cos(yaw) + location.y * math.sin(yaw)
        return _LaneWaypoint(station, self.heading_deg, self.ways_in)


@pytest.mark.parametrize("heading_deg", [0.0, 90.0, -135.0])
def test_the_route_starts_level_with_the_rig_not_the_actor_origin(
    heading_deg: float,
) -> None:
    """The rig is the rear axle, 1.4 m behind the actor origin ``get_waypoint``
    is asked about: the route must begin there, not 1.4 m ahead (#1141)."""
    yaw = math.radians(heading_deg)
    transform = _transform(
        x=100.0 * math.cos(yaw), y=100.0 * math.sin(yaw), yaw=heading_deg
    )
    actor = _actor(transform)
    rig = to_local_pose(transform, rear_axle_offset_m=-1.4)

    route = route_waypoints_in_rig(
        _LaneMap(heading_deg), actor, rig, horizon_m=10.0, resolution_m=2.0
    )

    assert np.allclose(route[0], [0.0, 0.0, 0.0], atol=1e-6)
    assert np.allclose(route[:, 0], [0.0, 2.0, 4.0, 6.0, 8.0, 10.0], atol=1e-6)
    assert np.allclose(route[:, 1], 0.0, atol=1e-6)


def test_of_lanes_leading_in_the_route_starts_on_the_one_the_rig_is_on() -> None:
    transform = _transform(x=100.0)
    route = route_waypoints_in_rig(
        _LaneMap(ways_in=3),
        _actor(transform),
        to_local_pose(transform, rear_axle_offset_m=-1.4),
        horizon_m=4.0,
        resolution_m=2.0,
    )

    assert np.allclose(route[0], [0.0, 0.0, 0.0], atol=1e-6)


def test_at_the_start_of_the_road_the_route_starts_where_it_can() -> None:
    """Nothing leads in: the actor's own waypoint is the first there is."""
    transform = _transform(x=1.0)
    route = route_waypoints_in_rig(
        _LaneMap(),
        _actor(transform),
        to_local_pose(transform, rear_axle_offset_m=-1.4),
        horizon_m=4.0,
        resolution_m=2.0,
    )

    assert np.allclose(route[0], [1.4, 0.0, 0.0], atol=1e-6)


class _SplitWaypoint:
    """Road 1 along CARLA's +x; at x = 10 road 2 splits off it, heading 30
    degrees towards CARLA's +y. *station* is along the waypoint's own road."""

    _SPLIT = 10.0
    _YAW = math.radians(30.0)

    def __init__(self, road: int, station: float) -> None:
        self.road_id = road
        self.is_junction = False
        self.station = station
        if road == 1:
            x, y = station, 0.0
        else:
            x = self._SPLIT + station * math.cos(self._YAW)
            y = station * math.sin(self._YAW)
        self.transform = SimpleNamespace(location=SimpleNamespace(x=x, y=y, z=0.0))

    def next(self, step: float) -> list:
        ahead = self.station + step
        if self.road_id == 1 and self.station < self._SPLIT <= ahead:
            # Road 1 listed first, so taking the first way fails.
            return [_SplitWaypoint(1, ahead), _SplitWaypoint(2, ahead - self._SPLIT)]
        return [_SplitWaypoint(self.road_id, ahead)]

    def previous(self, step: float) -> list:
        behind = self.station - step
        if self.road_id == 2 and behind < 0.0:
            return [_SplitWaypoint(1, self._SPLIT + behind)]
        return [_SplitWaypoint(self.road_id, behind)]


@pytest.mark.parametrize("roads", [None, {"1", "2"}], ids=["no route", "both roads"])
def test_stepped_back_over_a_fork_the_route_stays_on_the_egos_lane(
    roads: Optional[set[str]],
) -> None:
    """The actor is 1 m onto road 2, the rig still 0.4 m short of the split:
    walking on from the rig, the route must take road 2 again, the lane
    ``get_waypoint`` put the ego on, not the first way at the fork."""
    on_lane = _SplitWaypoint(2, 1.0)
    location = on_lane.transform.location
    transform = _transform(x=location.x, y=location.y, yaw=30.0)
    carla_map = MagicMock()
    carla_map.get_waypoint.return_value = on_lane
    rig = to_local_pose(transform, rear_axle_offset_m=-1.4)

    route = route_waypoints_in_rig(
        carla_map,
        _actor(transform),
        rig,
        horizon_m=8.0,
        resolution_m=2.0,
        route_roads=roads,
    )

    expected = [_SplitWaypoint(1, 9.6)] + [
        _SplitWaypoint(2, 1.6 + 2.0 * index) for index in range(4)
    ]  # out to and including the 8 m horizon (#3092)
    expected_in_rig = rig.inverse().transform_points(
        np.stack(
            [
                to_local_vector(
                    way.transform.location.x,
                    way.transform.location.y,
                    way.transform.location.z,
                )
                for way in expected
            ]
        )
    )
    assert np.allclose(route, expected_in_rig, atol=1e-6)


def _map_with_a_fork() -> MagicMock:
    """Road 1 along +x; 4 m on, road 1 goes on and road 2 turns off along +y."""
    carla_map = MagicMock()

    def _waypoint(road: int, x: float, y: float) -> MagicMock:
        waypoint = MagicMock()
        waypoint.road_id = road
        waypoint.is_junction = False
        waypoint.transform.location = SimpleNamespace(x=x, y=y, z=0.0)
        if road == 2:
            waypoint.next.side_effect = lambda step: [_waypoint(2, x, y + step)]
        elif x + 2.0 >= 4.0 and x < 4.0:
            waypoint.next.side_effect = lambda step: [
                _waypoint(1, x + step, 0.0),
                _waypoint(2, x, step),
            ]
        else:
            waypoint.next.side_effect = lambda step: [_waypoint(1, x + step, 0.0)]
        return waypoint

    carla_map.get_waypoint.return_value = _waypoint(1, 0.0, 0.0)
    return carla_map


@pytest.mark.parametrize(
    "roads, turns",
    [(None, False), ({"2"}, True), ({"7"}, False), ({"1"}, False)],
    ids=["no route", "the route turns", "a route elsewhere", "the route goes on"],
)
def test_at_a_fork_the_route_takes_the_way_onto_its_roads(
    roads: Optional[set[str]], turns: bool
) -> None:
    actor = _actor(_transform())
    route = route_waypoints_in_rig(
        _map_with_a_fork(),
        actor,
        to_local_pose(actor.get_transform()),
        horizon_m=10.0,
        resolution_m=2.0,
        route_roads=roads,
    )
    # CARLA's +y is the local frame's -y.
    last_x, last_y = route[-1, 0], route[-1, 1]
    if turns:
        assert last_x == pytest.approx(2.0) and last_y < -1.0
    else:
        # The 10 m horizon is the last point's (#3092).
        assert last_x == pytest.approx(10.0) and last_y == pytest.approx(0.0)


def _map_with_a_junction() -> MagicMock:
    """Road 1 along +x into a junction 4 m on: its lane 3 goes straight on to
    road 5, its lane 4 turns off along +y to road 6, each 4 m long."""
    carla_map = MagicMock()

    def _waypoint(road: int, x: float, y: float, walked: float = 0.0) -> MagicMock:
        waypoint = MagicMock()
        waypoint.road_id = road
        waypoint.is_junction = road in (3, 4)
        waypoint.transform.location = SimpleNamespace(x=x, y=y, z=0.0)
        if road == 1 and x + 2.0 >= 4.0:
            waypoint.next.side_effect = lambda step: [
                _waypoint(3, x + step, 0.0, step),
                _waypoint(4, x, step, step),
            ]
        elif road in (3, 4):
            exit_road = 5 if road == 3 else 6
            dx, dy = (1.0, 0.0) if road == 3 else (0.0, 1.0)

            def ahead(step: float) -> list:
                done = walked + step >= 4.0
                return [
                    _waypoint(
                        exit_road if done else road,
                        x + dx * step,
                        y + dy * step,
                        walked + step,
                    )
                ]

            waypoint.next.side_effect = ahead
        elif road == 6:
            waypoint.next.side_effect = lambda step: [_waypoint(6, x, y + step)]
        else:
            waypoint.next.side_effect = lambda step: [_waypoint(road, x + step, y)]
        return waypoint

    carla_map.get_waypoint.return_value = _waypoint(1, 0.0, 0.0)
    return carla_map


@pytest.mark.parametrize(
    "roads, turns",
    [({"1", "6"}, True), ({"1", "5"}, False), ({"1"}, False)],
    ids=["the route turns", "the route goes on", "the route ends at the junction"],
)
def test_into_a_junction_the_route_takes_the_lane_that_comes_out_on_its_roads(
    roads: set[str], turns: bool
) -> None:
    actor = _actor(_transform())
    route = route_waypoints_in_rig(
        _map_with_a_junction(),
        actor,
        to_local_pose(actor.get_transform()),
        horizon_m=12.0,
        resolution_m=2.0,
        route_roads=roads,
    )
    # CARLA's +y is the local frame's -y.
    last_x, last_y = route[-1, 0], route[-1, 1]
    if turns:
        assert last_x == pytest.approx(2.0) and last_y < -1.0
    else:
        assert last_y == pytest.approx(0.0) and last_x > 4.0


class _JunctionLane:
    """A lane through a junction, on junction road *road*, coming out on
    *exit_road*: *shape* maps the metres along it to CARLA ``(x, y, yaw)``,
    and past *length* the exit road runs on straight."""

    def __init__(self, road: int, exit_road: int, length: float, shape) -> None:
        self.road = road
        self.exit_road = exit_road
        self.length = length
        self.shape = shape

    def at(self, station: float) -> "_JunctionWaypoint":
        return _JunctionWaypoint(self, station)


class _JunctionWaypoint:
    """A point of a :class:`_JunctionLane`, as much of ``carla.Waypoint`` as
    the road-ahead walk reads."""

    lane_type = "Driving"

    def __init__(self, lane: _JunctionLane, station: float) -> None:
        self.lane = lane
        self.station = station
        self.is_junction = station < lane.length
        self.road_id = lane.road if self.is_junction else lane.exit_road
        if self.is_junction:
            x, y, yaw = lane.shape(station)
        else:
            x, y, yaw = lane.shape(lane.length)
            past = station - lane.length
            x += past * math.cos(math.radians(yaw))
            y += past * math.sin(math.radians(yaw))
        self.transform = _transform(x, y, 0.0, yaw)
        self.junction: Optional[MagicMock] = None

    def next(self, step: float) -> list:
        return [self._moved(self.station + step)]

    def previous(self, step: float) -> list:
        return [self._moved(max(self.station - step, 0.0))]

    def _moved(self, station: float) -> "_JunctionWaypoint":
        moved = _JunctionWaypoint(self.lane, station)
        moved.junction = self.junction
        return moved

    def get_junction(self) -> MagicMock:
        assert self.junction is not None
        return self.junction


def _straight(station: float) -> tuple:
    return (station, 0.0, 0.0)


def _turning_right(station: float) -> tuple:
    """2 m on along +x from the mouth, then a quarter circle of 8 m onto +y
    (CARLA's right)."""
    if station <= 2.0:
        return (station, 0.0, 0.0)
    angle = (station - 2.0) / 8.0
    return (
        2.0 + 8.0 * math.sin(angle),
        8.0 - 8.0 * math.cos(angle),
        math.degrees(angle),
    )


_STRAIGHT_ON = _JunctionLane(3, 5, 10.0, _straight)
_RIGHT = _JunctionLane(4, 6, 2.0 + 8.0 * math.pi / 2, _turning_right)
#: Back along -x a metre to the side of the ego, onto road 8.
_THE_WAY_BACK = _JunctionLane(7, 8, 10.0, lambda s: (10.0 - s, 1.0, 180.0))


def _in_a_junction(
    lanes=(_STRAIGHT_ON, _RIGHT, _THE_WAY_BACK), junction_error: bool = False
) -> MagicMock:
    """A map whose ``get_waypoint`` puts the ego on the straight-on lane, a
    metre into a junction whose lanes are *lanes*."""
    junction = MagicMock()
    if junction_error:
        junction.get_waypoints.side_effect = RuntimeError("no junction")
    else:
        junction.get_waypoints.return_value = [
            (lane.at(0.0), lane.at(lane.length)) for lane in lanes
        ]
    picked = _STRAIGHT_ON.at(1.0)
    picked.junction = junction
    carla_map = MagicMock()
    carla_map.get_waypoint.return_value = picked
    return carla_map


def _road_ahead_from_a_junction(
    carla_map: MagicMock, roads: Optional[set[str]], ego_y: float = 0.0
) -> np.ndarray:
    actor = _actor(_transform(x=1.0, y=ego_y))
    return route_waypoints_in_rig(
        carla_map,
        actor,
        to_local_pose(actor.get_transform()),
        horizon_m=30.0,
        resolution_m=1.0,
        route_roads=roads,
    )


def test_in_a_junction_the_road_ahead_is_the_lane_onto_the_route_not_the_nearest() -> (
    None
):
    route = _road_ahead_from_a_junction(_in_a_junction(), {"1", "6"})
    # CARLA's +y is the local frame's -y: the road ahead turns right.
    assert route[-1, 1] < -10.0


def test_in_a_junction_the_nearest_lane_is_kept_when_it_is_the_route_s() -> None:
    route = _road_ahead_from_a_junction(_in_a_junction(), {"1", "5"})
    assert route[-1, 1] == pytest.approx(0.0) and route[-1, 0] > 20.0


@pytest.mark.parametrize(
    "roads, ego_y, lanes",
    [
        ({"1", "6"}, -3.0, (_STRAIGHT_ON, _RIGHT)),
        ({"1", "8"}, 0.0, (_STRAIGHT_ON, _THE_WAY_BACK)),
        ({"1", "9"}, 0.0, (_STRAIGHT_ON, _RIGHT, _THE_WAY_BACK)),
    ],
    ids=["too far from the ego", "heading the other way", "no lane onto the route"],
)
def test_in_a_junction_a_lane_not_the_ego_s_is_not_taken(
    roads: set[str], ego_y: float, lanes: tuple
) -> None:
    route = _road_ahead_from_a_junction(_in_a_junction(lanes), roads, ego_y)
    # The straight-on lane, as get_waypoint found it: on along x, not turning.
    assert route[-1, 0] > 20.0 and abs(route[-1, 1] - route[0, 1]) < 1e-6


def test_in_a_junction_without_its_lanes_the_nearest_is_kept() -> None:
    route = _road_ahead_from_a_junction(_in_a_junction(junction_error=True), {"1", "6"})
    assert abs(route[-1, 1] - route[0, 1]) < 1e-6 and route[-1, 0] > 20.0


def test_in_a_junction_without_a_route_the_junction_is_not_read() -> None:
    carla_map = _in_a_junction()
    route = _road_ahead_from_a_junction(carla_map, None)
    assert route[-1, 1] == pytest.approx(0.0)
    carla_map.get_waypoint.return_value.junction.get_waypoints.assert_not_called()


def _right_turn_line() -> RouteLine:
    """A route along the local +x for 10 m, then a quarter circle of 10 m
    radius to the right (local -y), then 20 m on along -y."""
    points = [(x, 0.0, 0.0) for x in np.arange(0.0, 10.0, 1.0)]
    for angle in np.linspace(0.0, math.pi / 2, 16):
        points.append(
            (10.0 + 10.0 * math.sin(angle), -10.0 + 10.0 * math.cos(angle), 0.0)
        )
    points += [(20.0, -10.0 - d, 0.0) for d in np.arange(1.0, 21.0, 1.0)]
    return RouteLine([(float(x), float(y), float(z)) for x, y, z in points])


def test_a_route_line_drops_the_point_where_one_lanelet_ends_and_the_next_begins() -> (
    None
):
    line = RouteLine(
        [(0.0, 0.0, 0.0), (5.0, 0.0, 0.0), (5.0, 0.0, 0.0), (9.0, 0.0, 0.0)]
    )
    assert len(line.points) == 3 and line.length_m == pytest.approx(9.0)


def test_the_ego_is_located_along_the_route_line_however_far_off_it() -> None:
    line = _right_turn_line()
    # Wide of the turn, 4 m outside the arc at its middle.
    angle = math.pi / 4
    radius = 14.0
    here = line.locate(
        10.0 + radius * math.sin(angle), -10.0 + radius * math.cos(angle)
    )
    assert here == pytest.approx(10.0 + 10.0 * angle, abs=0.2)


def test_the_ego_is_not_located_back_along_the_route_line() -> None:
    # A line that comes back past where it began, as a route round a block does.
    line = RouteLine(
        [(0.0, 0.0, 0.0), (20.0, 0.0, 0.0), (20.0, 4.0, 0.0), (0.0, 4.0, 0.0)]
    )
    line.locate(19.0, 3.0)
    # Nearer the start than the way back, but the ego has gone past it.
    assert line.locate(2.0, 1.5) > 20.0


def _road_ahead_along(
    line: RouteLine, x: float, y: float, yaw: float = 0.0
) -> np.ndarray:
    actor = _actor(_transform(x=x, y=-y, yaw=-yaw))
    carla_map = MagicMock()
    route = route_waypoints_in_rig(
        carla_map,
        actor,
        to_local_pose(actor.get_transform()),
        horizon_m=15.0,
        resolution_m=1.0,
        route_line=line,
    )
    carla_map.get_waypoint.assert_not_called()
    return route


def test_with_a_route_line_the_road_ahead_is_the_route_wherever_the_ego_is() -> None:
    # 3 m wide of the turn's start, nearer a lane straight on: still the turn.
    route = _road_ahead_along(_right_turn_line(), 10.0, 3.0)
    assert route[0, 0] == pytest.approx(0.0, abs=0.5)
    assert route[-1, 1] < -5.0 and len(route) == 16


class _OnFrom:
    """A lane point at CARLA ``(x, y)`` on a lane along CARLA's +y."""

    def __init__(self, x: float, y: float) -> None:
        self.x, self.y = x, y
        self.transform = SimpleNamespace(location=SimpleNamespace(x=x, y=y, z=0.0))

    def next(self, step: float) -> list:
        return [_OnFrom(self.x, self.y + step)]


def test_past_the_route_line_s_end_the_road_ahead_is_walked_on() -> None:
    line = _right_turn_line()
    line.end = _OnFrom(20.0, 30.0)  # the line's end, CARLA's +y the local -y
    route = _road_ahead_along(line, 20.0, -25.0, yaw=-90.0)
    # 5 m left of the line, then the rest of the 15 m walked on from its end.
    assert len(route) > 6 and route[-1, 0] > 10.0


class _AlongX:
    """A lane point at CARLA ``(x, 0)`` on a lane along CARLA's +x."""

    def __init__(self, x: float) -> None:
        self.x = x
        self.transform = SimpleNamespace(location=SimpleNamespace(x=x, y=0.0, z=0.0))

    def next(self, step: float) -> list:
        return [_AlongX(self.x + step)]


@pytest.mark.parametrize("ego_x", [99.0, 120.0, 150.0, 185.0, 400.0])
def test_past_the_route_line_s_end_the_road_ahead_rolls_on_with_the_ego(
    ego_x: float,
) -> None:
    """#2744: past a route line's end the road ahead starts at the rig and runs
    the horizon, however far past the ego is, rather than ending where the
    route's end plus the horizon is."""
    line = RouteLine(
        [(float(x), 0.0, 0.0) for x in range(0, 101, 5)], end=_AlongX(99.5)
    )
    carla_map = MagicMock()
    for x in (50.0, ego_x - 30.0, ego_x):  # the ego drives on past the end
        route = route_waypoints_in_rig(
            carla_map,
            None,
            Pose.from_xyz_yaw(x, 0.0, 0.0, 0.0),
            horizon_m=80.0,
            resolution_m=2.0,
            route_line=line,
        )
    carla_map.get_waypoint.assert_not_called()
    assert route[0, 0] == pytest.approx(0.0, abs=0.6)
    assert route[-1, 0] == pytest.approx(80.0, abs=2.0)
    assert np.all(np.diff(route[:, 0]) > 0.0)


def _road_ahead_of_a_line_along_x(
    length_m: float,
    ego_x: float,
    end_back_m: float = 0.0,
    *,
    horizon_m: float = 80.0,
    step_m: float = 2.0,
) -> np.ndarray:
    """The road ahead of an ego at *ego_x* on a straight line of *length_m*,
    whose end's lane point is *end_back_m* before its end (negative: past
    it), as the route's is half a metre before its last lanelet's end."""
    line = RouteLine(
        [(0.0, 0.0, 0.0), (length_m, 0.0, 0.0)], end=_AlongX(length_m - end_back_m)
    )
    return route_waypoints_in_rig(
        MagicMock(),
        None,
        Pose.from_xyz_yaw(ego_x, 0.0, 0.0, 0.0),
        horizon_m=horizon_m,
        resolution_m=step_m,
        route_line=line,
    )


@pytest.mark.parametrize("end_back_m", [0.0, 0.5, 1.3])
@pytest.mark.parametrize("length_m", [66.85, 75.0, 75.5, 79.0, 80.0, 80.5])
@pytest.mark.parametrize("ego_x", [0.0, 0.7, 3.0, 8.79, 10.3])
def test_walked_on_from_a_route_line_s_end_the_spacing_stays_uniform(
    length_m: float, ego_x: float, end_back_m: float
) -> None:
    """#3092: a route line ending inside the horizon is walked on from the last
    point sent, not from the line's end, so no gap across the seam is wider
    than a step and the reach does not depend on the line's length.  An ego
    off the step grid (8.79 on a 66.85 m line) left a hair over a step
    multiple of the horizon, and the walk took one step too many.  The end's
    lane point is where the walk starts, wherever along the line it lies: the
    route's is 0.5 m before the line's end, which put every seam 0.5 m off."""
    route = _road_ahead_of_a_line_along_x(length_m, ego_x, end_back_m)
    assert np.diff(route[:, 0]) == pytest.approx(np.full(len(route) - 1, 2.0))
    assert len(route) == 41
    assert route[0, 0] == pytest.approx(0.0)
    assert route[-1, 0] == pytest.approx(80.0)


@pytest.mark.parametrize(
    ("step_m", "horizon_m"),
    [(2.0, 80.0), (0.5, 80.0), (0.3, 78.0), (2.0, 81.0), (0.7, 80.0)],
)
def test_walked_on_from_a_route_line_s_end_the_road_ahead_never_overshoots(
    step_m: float, horizon_m: float
) -> None:
    """#3092: whatever the line's length, the ego's place on it and where its
    end's lane point lies, no more points than one every step out to a
    horizon, none past it -- a horizon that is not a whole number of steps
    too, which the walk on once overshot by up to a step -- and none back or
    on another."""
    most = math.floor(horizon_m / step_m + 1e-9) + 1
    rng = np.random.default_rng(3092)
    for _ in range(300):
        ego_x = float(rng.uniform(0.0, 60.0))
        length_m = float(rng.uniform(ego_x + 2.5, ego_x + horizon_m + 5.0))
        end_back_m = float(rng.choice([0.0, 0.5, 1.3, float(rng.uniform(0.0, 2.0))]))
        case = (ego_x, length_m, end_back_m)
        route = _road_ahead_of_a_line_along_x(
            length_m, ego_x, end_back_m, horizon_m=horizon_m, step_m=step_m
        )
        assert len(route) <= most, case
        assert route[-1, 0] <= horizon_m + 1e-6, case
        assert np.diff(route[:, 0]) == pytest.approx(
            np.full(len(route) - 1, step_m)
        ), case


def _road_ahead_by(
    path: str, length_m: float, horizon_m: float, step_m: float
) -> np.ndarray:
    """The road ahead of an ego heading along CARLA's +x on a straight lane,
    by each of the ways it is made: the plain walk along the ego's lane; a
    route line of *length_m* from the ego at its start (walked on from its
    end when it ends inside the horizon); the ego within the last step before
    that line's end, the end still ahead of the rig; the ego at the start of
    a line shorter than a step; and rolled on, the ego *length_m* past the
    end of a 50 m line."""
    if path == "lane walk":
        actor = _actor(_transform())
        return route_waypoints_in_rig(
            _LaneMap(),
            actor,
            Pose.from_xyz_yaw(0.0, 0.0, 0.0, 0.0),
            horizon_m=horizon_m,
            resolution_m=step_m,
        )
    if path == "route line":
        return _road_ahead_of_a_line_along_x(
            length_m, 0.0, horizon_m=horizon_m, step_m=step_m
        )
    if path == "within the last step":
        return _road_ahead_of_a_line_along_x(
            length_m, length_m - step_m / 2.0, horizon_m=horizon_m, step_m=step_m
        )
    if path == "shorter than a step":
        return _road_ahead_of_a_line_along_x(
            step_m / 2.0, 0.0, horizon_m=horizon_m, step_m=step_m
        )
    line = RouteLine([(0.0, 0.0, 0.0), (50.0, 0.0, 0.0)], end=_AlongX(50.0))
    return route_waypoints_in_rig(
        MagicMock(),
        None,
        Pose.from_xyz_yaw(50.0 + length_m, 0.0, 0.0, 0.0),
        horizon_m=horizon_m,
        resolution_m=step_m,
        route_line=line,
    )


def _assert_out_to_the_horizon(
    route: np.ndarray, horizon_m: float, step_m: float, case: object = None
) -> None:
    """A point every *step_m* from the rig out to and including *horizon_m*."""
    count = math.floor(horizon_m / step_m + 1e-9) + 1
    assert len(route) == count, case
    assert route[0, 0] == pytest.approx(0.0, abs=2e-3), case
    assert route[-1, 0] == pytest.approx((count - 1) * step_m, abs=2e-3), case
    assert route[-1, 0] <= horizon_m + 2e-3, case
    assert np.diff(route[:, 0]) == pytest.approx(
        np.full(count - 1, step_m), abs=2e-3
    ), case
    assert np.allclose(route[:, 1], 0.0, atol=1e-6), case


_PATHS = [
    "lane walk",
    "route line",
    "within the last step",
    "shorter than a step",
    "rolled on",
]


@pytest.mark.parametrize(
    ("horizon_m", "step_m"), [(80.0, 2.0), (81.0, 2.0), (10.0, 0.5), (7.0, 3.0)]
)
@pytest.mark.parametrize("length_m", [75.0, 79.0, 80.0, 80.5, 200.0])
@pytest.mark.parametrize("path", _PATHS)
def test_every_way_the_road_ahead_is_made_gives_the_same_count_and_reach(
    path: str, length_m: float, horizon_m: float, step_m: float
) -> None:
    """#3092: a point every step from the rig out to and including the
    horizon, whether or not the scenario has a route line, whatever its
    length and wherever the ego is on it.  The lane walk stopped a step short
    (40 points to 78 m of 80); past a horizon that is not a whole number of
    steps, the walk on from a route line's end went a step past it (82 m of
    81); and with the line's end still ahead of the rig but within a step of
    it, the end was sent as a point of its own and the horizon walked from it
    (42 points to 81 m of 80)."""
    route = _road_ahead_by(path, length_m, horizon_m, step_m)
    _assert_out_to_the_horizon(route, horizon_m, step_m)


def test_the_road_ahead_reaches_the_horizon_in_whole_steps_however_it_is_made() -> None:
    """#3092, fuzzed: the ego anywhere on or past a route line of any length
    whose end's lane point is at or a little before its end, any step and
    horizon -- the same count, reach and spacing as the lane walk's."""
    rng = np.random.default_rng(30920)
    for _ in range(400):
        step_m = float(rng.choice([0.5, 1.0, 2.0, 3.0, float(rng.uniform(0.3, 3.0))]))
        horizon_m = float(rng.uniform(step_m, 100.0))
        length_m = float(rng.uniform(0.2, 150.0))
        end_back_m = float(
            rng.choice([0.0, 0.5, float(rng.uniform(0.0, min(1.3, length_m)))])
        )
        ego_x = float(
            rng.choice(
                [
                    float(rng.uniform(0.0, length_m)),
                    float(rng.uniform(max(length_m - step_m, 0.0), length_m)),
                    float(rng.uniform(length_m, length_m + 60.0)),
                ]
            )
        )
        case = (ego_x, length_m, end_back_m, step_m, horizon_m)
        route = _road_ahead_of_a_line_along_x(
            length_m, ego_x, end_back_m, horizon_m=horizon_m, step_m=step_m
        )
        _assert_out_to_the_horizon(route, horizon_m, step_m, case)
        actor = _actor(_transform(x=ego_x))
        lane = route_waypoints_in_rig(
            _LaneMap(),
            actor,
            Pose.from_xyz_yaw(ego_x, 0.0, 0.0, 0.0),
            horizon_m=horizon_m,
            resolution_m=step_m,
        )
        _assert_out_to_the_horizon(lane, horizon_m, step_m, ("lane walk", case))


@pytest.mark.parametrize("end_back_m", [-0.7, -2.5])
def test_an_end_past_the_route_line_s_end_is_walked_on_in_whole_steps(
    end_back_m: float,
) -> None:
    """An end's lane point past the line's end: the walk starts at the first
    whole step past the last point sent that it reaches, never back or on a
    point sent, nor past the horizon."""
    for ego_x in (0.0, 0.7, 8.79):
        route = _road_ahead_of_a_line_along_x(75.0, ego_x, end_back_m)
        gaps = np.diff(route[:, 0])
        assert np.all(gaps > 1e-6)
        assert np.allclose(gaps / 2.0, np.round(gaps / 2.0))
        assert len(route) <= 41 and route[-1, 0] <= 80.0 + 1e-6


@pytest.mark.parametrize(
    ("length_m", "step_m", "expected"), [(14.5, 2.9, 5), (0.6, 0.3, 2)]
)
def test_the_road_walked_on_by_default_adds_up_its_steps_as_before(
    length_m: float, step_m: float, expected: int
) -> None:
    """The walk on from a lane point (``_rolled_on``'s) counts what it has
    walked from 0 up: 14.5 m is five steps of 2.9 m, not six, though
    ``fl(fl(t + step) - step)`` is not ``t`` (#3092)."""
    assert len(_walked_on(_AlongX(0.0), length_m, step_m, None)) == expected


class _CountedLane:
    """A lane point at CARLA ``(x, 0)`` on a lane along CARLA's +x, counting
    the ``next()`` calls; at *fork* it forks into two junction lanes."""

    calls = 0

    def __init__(self, x: float, *, fork: bool = False, junction: bool = False):
        self.x, self.fork, self.is_junction = x, fork, junction
        self.road_id = 7 if junction else 1
        self.transform = SimpleNamespace(location=SimpleNamespace(x=x, y=0.0, z=0.0))

    def next(self, step: float) -> list:
        _CountedLane.calls += 1
        if self.fork:
            return [_CountedLane(self.x + step, junction=True) for _ in range(2)]
        return [_CountedLane(self.x + step, junction=self.is_junction)]


def test_a_short_first_step_onto_a_fork_looks_where_it_goes_in_whole_steps() -> None:
    """The walk's first stride from the end can be a hair: where the ways
    lead is looked at every step, not every hair (2 m in 1e-4 m strides was
    40 000 ``next()`` calls)."""
    length_m = 79.9999  # the last point sent at 78 m, the next 1e-4 m on
    line = RouteLine(
        [(0.0, 0.0, 0.0), (length_m, 0.0, 0.0)], end=_CountedLane(length_m, fork=True)
    )
    _CountedLane.calls = 0
    route = route_waypoints_in_rig(
        MagicMock(),
        None,
        Pose.from_xyz_yaw(0.0, 0.0, 0.0, 0.0),
        horizon_m=80.0,
        resolution_m=2.0,
        route_roads={"3"},
        route_line=line,
    )
    assert route[-1, 0] == pytest.approx(80.0)
    assert _CountedLane.calls < 20


def test_a_route_line_s_road_ahead_is_walked_from_its_end_again_when_the_ego_backs() -> (
    None
):
    line = RouteLine(
        [(float(x), 0.0, 0.0) for x in range(0, 101, 5)], end=_AlongX(99.5)
    )
    for x in (150.0, 110.0):
        route = route_waypoints_in_rig(
            None,
            None,
            Pose.from_xyz_yaw(x, 0.0, 0.0, 0.0),
            horizon_m=20.0,
            resolution_m=2.0,
            route_line=line,
        )
    assert route[0, 0] == pytest.approx(0.0, abs=0.6)
    assert route[-1, 0] == pytest.approx(20.0, abs=2.0)


_FORK_AT_M = 110.0
_FORK_ANGLE = math.radians(20.0)


def _forked(s: float, branch: int) -> tuple:
    """Local ``(x, y, yaw)`` *s* along a lane along +x that forks at
    ``_FORK_AT_M``: branch 0 straight on, branch 1 off to the left."""
    if s <= _FORK_AT_M or branch == 0:
        return s, 0.0, 0.0
    d = s - _FORK_AT_M
    return (
        _FORK_AT_M + d * math.cos(_FORK_ANGLE),
        d * math.sin(_FORK_ANGLE),
        _FORK_ANGLE,
    )


class _Forking:
    """A lane point *s* along :func:`_forked`'s lane, on *branch*."""

    def __init__(self, s: float, branch: int) -> None:
        self.s, self.branch = s, branch
        x, y, _ = _forked(s, branch)
        # CARLA's y is the local frame's flipped.
        self.transform = SimpleNamespace(location=SimpleNamespace(x=x, y=-y, z=0.0))

    def next(self, step: float) -> list:
        if self.s <= _FORK_AT_M < self.s + step:
            return [_Forking(self.s + step, 0), _Forking(self.s + step, 1)]
        return [_Forking(self.s + step, self.branch)]


def test_past_the_route_line_s_end_the_road_ahead_keeps_to_the_ego_s_branch() -> None:
    """Past the route's end its roads cannot choose the way at a fork: the road
    ahead is the branch the ego took, not the first."""
    line = RouteLine(
        [(float(x), 0.0, 0.0) for x in range(0, 101, 5)], end=_Forking(99.5, 0)
    )
    for s in (100.0, 105.0, 112.0, 120.0, 140.0, 160.0):
        x, y, yaw = _forked(s, 1)
        route = route_waypoints_in_rig(
            None,
            None,
            Pose.from_xyz_yaw(x, y, 0.0, yaw),
            horizon_m=40.0,
            resolution_m=2.0,
            route_line=line,
        )
        assert route[0] == pytest.approx([0.0, 0.0, 0.0], abs=0.6)
        if s > _FORK_AT_M:
            assert route[-1] == pytest.approx([40.0, 0.0, 0.0], abs=2.0)


def test_off_road_ego_yields_an_empty_route(caplog: pytest.LogCaptureFixture) -> None:
    carla_map = MagicMock()
    carla_map.get_waypoint.return_value = None
    actor = _actor(_transform())

    with caplog.at_level("WARNING"):
        route = route_waypoints_in_rig(carla_map, actor, to_local_pose(_transform()))

    assert route.shape == (0, 3)
    assert "not on a drivable waypoint" in caplog.text


# ---------------------------------------------------------------------------
# Frame encoding
# ---------------------------------------------------------------------------


def test_encode_frame_produces_jpeg_bytes() -> None:
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    encoded = encode_frame_jpeg(frame)
    assert encoded is not None
    assert encoded.startswith(b"\xff\xd8")  # JPEG SOI marker
    assert encoded.endswith(b"\xff\xd9")  # JPEG EOI marker


def test_encode_frame_honours_quality() -> None:
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    low, high = (
        encode_frame_jpeg(frame, quality=10),
        encode_frame_jpeg(frame, quality=95),
    )
    assert low is not None and high is not None
    assert len(low) < len(high)


# ---------------------------------------------------------------------------
# Camera extrinsics
# ---------------------------------------------------------------------------


def test_camera_extrinsics_flip_the_translation_into_the_rig_frame() -> None:
    """The default front mount at CARLA (1.5, 0, 1.6) keeps x and z, flips y."""
    pose = camera_extrinsics_to_rig(1.5, 2.0, 1.6, 0.0, 0.0, 0.0)
    assert np.allclose(pose.position, [1.5, -2.0, 1.6])
    # No rotation configured -> identity orientation.
    assert np.allclose(pose.rotation_matrix, np.eye(3), atol=1e-9)


def test_camera_extrinsics_negate_the_yaw_like_the_rest_of_the_bridge() -> None:
    """Yaw-only extrinsics must match the ``to_local_pose`` handedness rule."""
    pose = camera_extrinsics_to_rig(0.0, 0.0, 0.0, 0.0, 0.0, 30.0)
    reference = to_local_pose(_transform(yaw=30.0))
    assert pose.yaw == pytest.approx(reference.yaw, abs=1e-9)
    assert pose.yaw == pytest.approx(math.radians(-30.0), abs=1e-9)


def test_camera_extrinsics_keep_a_downward_pitch_downward() -> None:
    """A CARLA nose-up pitch survives the flip unchanged (pitch is about y)."""
    pose = camera_extrinsics_to_rig(0.0, 0.0, 0.0, 0.0, 10.0, 0.0)
    forward = pose.rotation_matrix @ np.array([1.0, 0.0, 0.0])
    assert forward[2] == pytest.approx(math.sin(math.radians(10.0)), abs=1e-9)


def test_camera_extrinsics_are_an_orthonormal_rotation() -> None:
    """A combined roll/pitch/yaw must still yield a valid rotation matrix."""
    pose = camera_extrinsics_to_rig(0.5, -0.3, 1.2, 5.0, -12.0, 40.0)
    rotation = pose.rotation_matrix
    assert np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-9)
    assert float(np.linalg.det(rotation)) == pytest.approx(1.0, abs=1e-9)
    # The reflection is applied to both the rotation and the translation.
    assert isinstance(pose, Pose)


# ---------------------------------------------------------------------------
# Reference trajectory
# ---------------------------------------------------------------------------


def test_the_reference_trajectory_heads_along_the_route() -> None:
    waypoints = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0]])

    reference = route_reference_trajectory(waypoints, 1_000, 100_000)

    assert reference.timestamps_us == [1_000, 101_000, 201_000]
    assert np.allclose(reference.positions, waypoints)
    yaws = [pose.yaw for pose in reference.poses]
    # The last pose keeps the heading of the segment leading into it.
    assert yaws == pytest.approx([0.0, math.pi / 2, math.pi / 2])


def test_a_single_waypoint_faces_forward() -> None:
    reference = route_reference_trajectory(np.array([[1.0, 2.0, 0.0]]), 0, 100_000)

    assert len(reference) == 1
    assert reference.poses[0].yaw == pytest.approx(0.0)


def test_an_empty_route_gives_an_empty_reference() -> None:
    assert len(route_reference_trajectory(np.zeros((0, 3)), 0, 100_000)) == 0


def _moving(timestamp_us: int, speed_mps: float) -> EgoObservation:
    return EgoObservation(
        timestamp_us=timestamp_us,
        pose=Pose.identity(),
        linear_velocity=np.array([speed_mps, 0.0, 0.0]),
        angular_velocity=np.zeros(3),
        linear_acceleration=np.array([-6.0, 0.0, 0.0]),
        speed_mps=speed_mps,
    )


def test_acceleration_is_the_filtered_derivative_of_the_velocity() -> None:
    """Not CARLA's own reading: a steady 1 m/s² converges on 1 m/s², whatever the
    observation says."""
    estimate = AccelerationEstimate()
    for tick in range(60):
        observed = estimate(_moving(tick * 50_000, 8.0 + tick * 0.05))
    assert observed.linear_acceleration[0] == pytest.approx(1.0, abs=1e-3)


def test_a_one_tick_jolt_reads_as_a_fraction_of_itself() -> None:
    """A seam taking 0.1 m/s off in one tick (-2 m/s²) is about a quarter of that
    at once, as Autoware's 0.9 gain at 50 Hz makes it over 50 ms."""
    estimate = AccelerationEstimate()
    estimate(_moving(0, 8.3))
    jolt = estimate(_moving(50_000, 8.2)).linear_acceleration[0]
    assert jolt == pytest.approx(-2.0 * (1.0 - 0.9**2.5), rel=1e-6)


def test_the_same_instant_gets_the_same_estimate() -> None:
    estimate = AccelerationEstimate()
    estimate(_moving(0, 8.0))
    first = estimate(_moving(50_000, 9.0)).linear_acceleration
    again = estimate(_moving(50_000, 9.0)).linear_acceleration
    np.testing.assert_allclose(first, again)


def test_reset_starts_the_estimate_from_rest() -> None:
    estimate = AccelerationEstimate()
    estimate(_moving(0, 0.0))
    estimate(_moving(50_000, 5.0))
    estimate.reset()
    assert estimate(_moving(100_000, 5.0)).linear_acceleration[0] == 0.0


# ---------------------------------------------------------------------------
# Full-3D base_link (#2829): the ROS 2 entity's odometry
# ---------------------------------------------------------------------------


def _carla_matrix(x, y, z, roll, pitch, yaw) -> np.ndarray:
    """CARLA's ``Transform.get_matrix()`` (left-handed, degrees)."""
    cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    cr, sr = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    return np.array(
        [
            [cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr, x],
            [cp * sy, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr, y],
            [sp, -cp * sr, cp * cr, z],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


_FLIP = np.diag([1.0, -1.0, 1.0])


def _tilted_actor(rng: np.random.Generator):
    x, y, z = rng.uniform(-50.0, 50.0, 3)
    roll, pitch = rng.uniform(-35.0, 35.0, 2)
    yaw = rng.uniform(-180.0, 180.0)
    matrix = _carla_matrix(x, y, z, roll, pitch, yaw)
    body_v = rng.uniform(-12.0, 12.0, 3)
    body_w_deg = rng.uniform(-45.0, 45.0, 3)
    body_a = rng.uniform(-4.0, 4.0, 3)
    world_v, world_w, world_a = (
        matrix[:3, :3] @ v for v in (body_v, body_w_deg, body_a)
    )
    actor = MagicMock()
    actor.get_transform.return_value = SimpleNamespace(
        location=SimpleNamespace(x=x, y=y, z=z),
        rotation=SimpleNamespace(roll=roll, pitch=pitch, yaw=yaw),
    )
    actor.get_velocity.return_value = SimpleNamespace(
        x=world_v[0], y=world_v[1], z=world_v[2]
    )
    actor.get_acceleration.return_value = SimpleNamespace(
        x=world_a[0], y=world_a[1], z=world_a[2]
    )
    actor.get_angular_velocity.return_value = SimpleNamespace(
        x=world_w[0], y=world_w[1], z=world_w[2]
    )
    return actor, matrix, body_v, np.radians(body_w_deg), body_a


def test_to_local_pose_3d_matches_carlas_transform_matrix() -> None:
    rng = np.random.default_rng(28291)
    for _ in range(200):
        actor, matrix, *_ = _tilted_actor(rng)
        offset = float(rng.uniform(-2.5, 0.5))
        pose = to_local_pose_3d(actor.get_transform(), offset)
        np.testing.assert_allclose(
            pose.rotation_matrix, _FLIP @ matrix[:3, :3] @ _FLIP, atol=1e-12
        )
        # The rear-axle offset along CARLA's own (pitched, rolled) body x.
        rear = (matrix @ np.array([offset, 0.0, 0.0, 1.0]))[:3]
        np.testing.assert_allclose(pose.position, _FLIP @ rear, atol=1e-9)


def test_to_local_pose_3d_is_to_local_pose_on_level_ground() -> None:
    transform = _transform(x=3.0, y=-4.0, z=1.0, yaw=37.0)
    flat, full = to_local_pose(transform, -1.4), to_local_pose_3d(transform, -1.4)
    np.testing.assert_allclose(full.position, flat.position, atol=1e-12)
    np.testing.assert_allclose(full.rotation_matrix, flat.rotation_matrix, atol=1e-12)


def test_ego_observations_base_link_is_the_full_3d_body_frame() -> None:
    rng = np.random.default_rng(28292)
    for _ in range(200):
        actor, matrix, body_v, body_w, body_a = _tilted_actor(rng)
        offset = float(rng.uniform(-2.5, 0.5))
        _, base_link = ego_observations(actor, 7, offset)
        lever = np.cross(body_w, [offset, 0.0, 0.0])
        np.testing.assert_allclose(
            base_link.linear_velocity, _FLIP @ (body_v + lever), atol=1e-9
        )
        # Angular velocity is a pseudovector: the mirror flips its sign too.
        np.testing.assert_allclose(
            base_link.angular_velocity, -_FLIP @ body_w, atol=1e-12
        )
        np.testing.assert_allclose(
            base_link.linear_acceleration, _FLIP @ body_a, atol=1e-9
        )
        assert base_link.timestamp_us == 7
        assert base_link.speed_mps == pytest.approx(
            float(np.linalg.norm(body_v + lever))
        )


def test_ego_observations_first_is_ego_observation_exactly() -> None:
    """The driver contract's yaw-only observation is unchanged, bit for bit."""
    rng = np.random.default_rng(28293)
    for _ in range(50):
        actor, *_ = _tilted_actor(rng)
        offset = float(rng.uniform(-2.5, 0.5))
        flat, _ = ego_observations(actor, 11, offset)
        expected = ego_observation(actor, 11, offset)
        for name in ("linear_velocity", "angular_velocity", "linear_acceleration"):
            assert np.array_equal(getattr(flat, name), getattr(expected, name))
        assert np.array_equal(flat.pose.position, expected.pose.position)
        assert np.array_equal(flat.pose.quat_xyzw, expected.pose.quat_xyzw)
        assert flat.speed_mps == expected.speed_mps
        assert flat.timestamp_us == expected.timestamp_us


def test_ego_observation_stays_yaw_only_on_a_grade() -> None:
    """The driver contract's rig sits on the ground: a pitched, rolled actor
    still gets a yaw-only pose (the issue #2829 repro, on the driver side)."""
    matrix = _carla_matrix(0.0, 0.0, 0.0, 5.0, 10.0, 0.0)
    velocity = matrix[:3, :3] @ np.array([10.0, 0.0, 0.0])
    actor = MagicMock()
    actor.get_transform.return_value = SimpleNamespace(
        location=SimpleNamespace(x=0.0, y=0.0, z=0.0),
        rotation=SimpleNamespace(roll=5.0, pitch=10.0, yaw=0.0),
    )
    actor.get_velocity.return_value = SimpleNamespace(
        x=velocity[0], y=velocity[1], z=velocity[2]
    )
    actor.get_acceleration.return_value = SimpleNamespace(x=0.0, y=0.0, z=0.0)
    actor.get_angular_velocity.return_value = SimpleNamespace(x=0.0, y=0.0, z=0.0)
    flat = ego_observation(actor, 0, -1.4)
    np.testing.assert_allclose(flat.pose.quat_xyzw, [0.0, 0.0, 0.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(flat.pose.position, [-1.4, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(
        flat.linear_velocity,
        [10.0 * math.cos(math.radians(10)), 0.0, 10.0 * math.sin(math.radians(10))],
        atol=1e-9,
    )


def test_a_route_line_cut_at_a_stop_ends_there() -> None:
    """`RouteLine.cut_at`: the line ends at the station, a point put there."""
    line = RouteLine([(float(x), 0.0, 0.0) for x in range(0, 101, 5)])
    line.cut_at(42.0)
    assert line.length_m == pytest.approx(42.0)
    assert line.points[-1][0] == pytest.approx(42.0)
    assert line.at(60.0)[0] == pytest.approx(42.0)


@pytest.mark.parametrize("offset", [1.0, -0.8])
def test_a_route_line_eased_off_ends_at_the_offset_running_parallel(
    offset: float,
) -> None:
    """`RouteLine.eased_off`: a stop off the centreline (``route.ego_stops``'
    ``offset``, #3564) moves the line's end that far to its left (negative:
    right), eased in over the lead-in, the line unchanged before it."""
    line = RouteLine([(float(x), 0.0, 0.5) for x in range(0, 101, 10)])
    line.cut_at(65.0)
    eased = line.eased_off(offset, 20.0)
    assert eased is not line and line.points[-1] == (65.0, 0.0, 0.5)
    assert eased.points[-1] == pytest.approx((65.0, offset, 0.5))
    # Before the lead-in: the centre line itself, point for point.
    assert [p for p in eased.points if p[0] < 45.0] == line.points[:5]
    ys = [p[1] for p in eased.points if p[0] >= 45.0]
    assert ys[0] == pytest.approx(0.0)
    assert all(abs(b) >= abs(a) - 1e-12 for a, b in zip(ys, ys[1:]))
    # Halfway along it, halfway over; and at either end it runs parallel.
    assert eased.at(eased.length_m - 10.0)[1] == pytest.approx(offset / 2, abs=0.02)
    assert abs(ys[1] - ys[0]) < 0.01 and abs(ys[-1] - ys[-2]) < 0.01
    # The road ahead of an ego level with the stop ends there.
    route = route_waypoints_in_rig(
        MagicMock(),
        None,
        Pose.from_xyz_yaw(64.0, offset, 0.0, 0.0),
        horizon_m=80.0,
        resolution_m=2.0,
        route_line=eased,
    )
    assert route[-1] == pytest.approx([1.0, 0.0, 0.5], abs=0.05)


def test_a_route_line_eased_off_follows_a_bend_and_a_short_line() -> None:
    """Off a bend the offset is across the line, not along a fixed axis; a
    line shorter than the lead-in eases over along all of it; no offset is
    the line itself."""
    bend = RouteLine([(0.0, 0.0, 0.0), (30.0, 0.0, 0.0), (30.0, 30.0, 0.0)])
    eased = bend.eased_off(1.0, 20.0)
    assert eased.points[-1] == pytest.approx((29.0, 30.0, 0.0))
    short = RouteLine([(0.0, 0.0, 0.0), (8.0, 0.0, 0.0)]).eased_off(-1.0, 20.0)
    assert short.points[0] == pytest.approx((0.0, 0.0, 0.0))
    assert short.points[-1] == pytest.approx((8.0, -1.0, 0.0))
    assert bend.eased_off(0.0, 20.0) is bend


@pytest.mark.parametrize("ego_x", [10.0, 30.0, 39.0, 41.0])
def test_a_route_line_with_nowhere_to_walk_on_ends_where_it_ends(ego_x: float) -> None:
    """A route line ending at a place to stop (``route.ego_stops``) has no lane
    point to walk on from: the road ahead ends at its end, and once the ego is
    there it is still two points or more, the first behind the rig."""
    line = RouteLine([(float(x), 0.0, 0.0) for x in range(0, 101, 5)])
    line.cut_at(40.0)
    route = route_waypoints_in_rig(
        MagicMock(),
        None,
        Pose.from_xyz_yaw(ego_x, 0.0, 0.0, 0.0),
        horizon_m=80.0,
        resolution_m=2.0,
        route_line=line,
    )
    assert len(route) >= 2
    assert route[-1, 0] == pytest.approx(40.0 - ego_x, abs=2.1)
    assert np.all(np.diff(route[:, 0]) > 0.0)


def test_the_ego_box_centre_is_placed_ahead_of_the_rear_axle() -> None:
    """A vehicle.mini.cooper: rear axle 1.626 m behind the actor origin, box
    centre 0.046 m behind it, so the centre is 1.58 m ahead of the rig; CARLA's
    y (right) becomes the rig's -y (left)."""
    from autoware_carla_scenario.driver.observation import ego_box

    actor = SimpleNamespace(
        bounding_box=SimpleNamespace(
            extent=SimpleNamespace(x=1.9, y=0.985, z=0.75),
            location=SimpleNamespace(x=-0.046, y=0.01, z=0.75),
            rotation=SimpleNamespace(roll=0.0, pitch=0.0, yaw=0.0),
        )
    )
    box = ego_box(actor, -1.626)
    assert box is not None
    assert box.size_m == pytest.approx((3.8, 1.97, 1.5))
    np.testing.assert_allclose(box.rig_to_box.position, [1.58, -0.01, 0.75])
    np.testing.assert_allclose(box.rig_to_box.quat_xyzw, [0.0, 0.0, 0.0, 1.0])


@pytest.mark.parametrize(
    "extent",
    [
        SimpleNamespace(x=math.nan, y=1.0, z=0.7),
        SimpleNamespace(x=0.0, y=1.0, z=0.7),
    ],
)
def test_no_ego_box_is_declared_where_there_is_none(extent: SimpleNamespace) -> None:
    from autoware_carla_scenario.driver.observation import ego_box

    located = SimpleNamespace(
        bounding_box=SimpleNamespace(
            extent=extent, location=SimpleNamespace(x=0.0, y=0.0, z=0.7)
        )
    )
    assert ego_box(located, -1.4) is None
    assert ego_box(SimpleNamespace(), -1.4) is None
