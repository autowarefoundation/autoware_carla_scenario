"""Unit tests for the ego entity driven by ROS 2 nodes over DDS.

The CARLA world and the ego actor are mocked and the DDS transport is the
in-memory fake, so the loop -- publish, take commands, arbitrate, apply -- runs
without a simulator or a DDS domain.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import List
from unittest.mock import MagicMock

import numpy as np
import pytest

from autoware_carla_scenario.driver.control import ControlConfig
from autoware_carla_scenario.ego_plan import PlanMarkers
from autoware_carla_scenario.driver.geometry import Pose
from autoware_carla_scenario.entity.ros2_entity import (
    Ros2EgoEntity,
    plan_from_trajectory,
)
from autoware_carla_scenario.ros2 import (
    CommandSourceConfig,
    Ros2CameraConfig,
    ControlCommand,
    FakeRos2Transport,
    Ros2EgoConfig,
    SteerAccelCommand,
    TrajectoryCommand,
    TrajectoryCommandPoint,
)
from autoware_carla_scenario.ros2.config import FLOAT32_MAX

from ._sticky_vehicle import StickyControlVehicle
from ._vehicle_physics import mkz_physics

_TICK_S = 0.05

_SOURCES = (
    CommandSourceConfig(
        name="vp",
        kind="steer_accel",
        steering_topic="/vehicle/steering_cmd",
        acceleration_topic="/vehicle/throttle_cmd",
        priority=0,
        stale_s=0.3,
    ),
    CommandSourceConfig(
        name="si",
        kind="control",
        topic="/control/trajectory_follower/control_cmd",
        priority=10,
        stale_s=0.3,
    ),
    CommandSourceConfig(
        name="planner",
        kind="trajectory",
        topic="/planning/scenario_planning/trajectory",
        priority=-1,
        stale_s=0.3,
    ),
)


class _Clock:
    """A world whose snapshot reports a settable simulation time."""

    def __init__(self) -> None:
        self.now_s = 0.0
        self.world = MagicMock()
        self.world.get_snapshot.side_effect = lambda: SimpleNamespace(
            timestamp=SimpleNamespace(elapsed_seconds=self.now_s)
        )

    def advance(self) -> None:
        self.now_s += _TICK_S


def _actor(speed_mps: float = 5.0, wheel_deg: float = 0.0) -> MagicMock:
    """A mock ego vehicle heading +x in CARLA's world at *speed_mps*."""
    actor = MagicMock()
    actor.get_transform.return_value = SimpleNamespace(
        location=SimpleNamespace(x=10.0, y=-2.0, z=0.0),
        rotation=SimpleNamespace(roll=0.0, pitch=0.0, yaw=0.0),
    )
    actor.get_velocity.return_value = SimpleNamespace(x=speed_mps, y=0.0, z=0.0)
    actor.get_acceleration.return_value = SimpleNamespace(x=0.0, y=0.0, z=0.0)
    actor.get_angular_velocity.return_value = SimpleNamespace(x=0.0, y=0.0, z=0.0)
    actor.get_physics_control.return_value = mkz_physics()
    actor.get_control.return_value = SimpleNamespace(gear=1)
    actor.get_wheel_steer_angle.return_value = wheel_deg
    return actor


def _started(
    *,
    on_stale: str = "hold",
    actor: MagicMock | None = None,
    cameras: tuple[Ros2CameraConfig, ...] = (),
    control_config: ControlConfig | None = None,
    server_backend: str | None = None,
) -> tuple[Ros2EgoEntity, FakeRos2Transport, MagicMock, _Clock]:
    config = Ros2EgoConfig(
        sources=_SOURCES, on_stale=on_stale, rear_axle_offset_m=-1.4, cameras=cameras
    )
    transport = FakeRos2Transport(config)
    entity = (
        Ros2EgoEntity(config, control_config, transport=transport)
        if server_backend is None
        else Ros2EgoEntity(
            config, control_config, transport=transport, server_backend=server_backend
        )
    )
    actor = actor if actor is not None else _actor()
    entity._vehicle = actor
    clock = _Clock()
    entity.on_scenario_start(clock.world)
    return entity, transport, actor, clock


def _tick(entity: Ros2EgoEntity, clock: _Clock) -> None:
    clock.advance()
    entity.on_tick(clock.world, clock.now_s)


def _last_ackermann(actor: MagicMock):
    return actor.apply_ackermann_control.call_args.args[0]


def _last_control(actor: MagicMock):
    return actor.apply_control.call_args.args[0]


# ---------------------------------------------------------------------------
# Lifecycle and state
# ---------------------------------------------------------------------------


def test_start_opens_the_transport_and_publishes_the_first_state() -> None:
    entity, transport, _, _ = _started()
    assert transport.opened == 1
    assert len(transport.published) == 1
    assert entity.use_autopilot is False


def test_start_before_spawn_is_an_error() -> None:
    entity = Ros2EgoEntity(transport=FakeRos2Transport(Ros2EgoConfig()))
    with pytest.raises(RuntimeError, match="before spawn"):
        entity.on_scenario_start(_Clock().world)


def test_every_tick_publishes_the_state_in_the_local_frame() -> None:
    entity, transport, _, clock = _started(actor=_actor(speed_mps=5.0, wheel_deg=10.0))
    _tick(entity, clock)
    state = transport.published[-1]
    assert state.stamp_us == 50_000
    # CARLA's y=-2 is y=+2 right-handed, and base_link sits 1.4 m behind the
    # actor origin.
    assert state.pose.position[0] == pytest.approx(8.6)
    assert state.pose.position[1] == pytest.approx(2.0)
    assert state.speed_mps == pytest.approx(5.0)
    assert state.linear_velocity[0] == pytest.approx(5.0)
    # CARLA's wheels at +10 deg (right) are Autoware's -10 deg.
    assert state.steering_tire_angle_rad == pytest.approx(-math.radians(10.0))


def _carla_rotation(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """CARLA's ``Transform.get_matrix()`` rotation (left-handed, degrees)."""
    cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    cr, sr = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    return np.array(
        [
            [cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr],
            [cp * sy, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr],
            [sp, -cp * sr, cp * cr],
        ]
    )


def test_the_odometry_carries_roll_and_pitch_and_a_base_link_twist() -> None:
    """#2829: on a 10 deg grade banked 5 deg, at 10 m/s along the nose, the
    published orientation has the pitch and the roll, the twist is all along
    base_link's x, and base_link is 1.4 m back along the pitched body x."""
    rotation = _carla_rotation(5.0, 10.0, 0.0)
    velocity = rotation @ np.array([10.0, 0.0, 0.0])
    actor = _actor()
    actor.get_transform.return_value = SimpleNamespace(
        location=SimpleNamespace(x=10.0, y=-2.0, z=0.0),
        rotation=SimpleNamespace(roll=5.0, pitch=10.0, yaw=0.0),
    )
    actor.get_velocity.return_value = SimpleNamespace(
        x=velocity[0], y=velocity[1], z=velocity[2]
    )
    _, transport, _, _ = _started(actor=actor)
    state = transport.published[-1]
    flip = np.diag([1.0, -1.0, 1.0])
    np.testing.assert_allclose(
        state.pose.rotation_matrix, flip @ rotation @ flip, atol=1e-12
    )
    np.testing.assert_allclose(state.linear_velocity, [10.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(
        state.pose.position,
        flip @ (np.array([10.0, -2.0, 0.0]) + rotation @ np.array([-1.4, 0.0, 0.0])),
        atol=1e-12,
    )
    assert state.pose.position[2] == pytest.approx(-1.4 * math.sin(math.radians(10)))


def test_the_odometry_twist_is_rotated_by_the_full_rotation() -> None:
    """#2829: random attitudes and rates; the twist is base_link's, CARLA's
    body-frame values with y mirrored (angular: the pseudovector's sign)."""
    rng = np.random.default_rng(2829)
    flip = np.diag([1.0, -1.0, 1.0])
    for _ in range(20):
        roll, pitch = rng.uniform(-30.0, 30.0, 2)
        yaw = rng.uniform(-180.0, 180.0)
        body_v = rng.uniform(-10.0, 10.0, 3)
        body_w_deg = rng.uniform(-40.0, 40.0, 3)
        rotation = _carla_rotation(roll, pitch, yaw)
        world_v, world_w = rotation @ body_v, rotation @ body_w_deg
        actor = _actor()
        actor.get_transform.return_value = SimpleNamespace(
            location=SimpleNamespace(x=1.0, y=2.0, z=3.0),
            rotation=SimpleNamespace(roll=roll, pitch=pitch, yaw=yaw),
        )
        actor.get_velocity.return_value = SimpleNamespace(
            x=world_v[0], y=world_v[1], z=world_v[2]
        )
        actor.get_angular_velocity.return_value = SimpleNamespace(
            x=world_w[0], y=world_w[1], z=world_w[2]
        )
        _, transport, _, _ = _started(actor=actor)
        state = transport.published[-1]
        body_w = np.radians(body_w_deg)
        lever = np.cross(body_w, [-1.4, 0.0, 0.0])
        np.testing.assert_allclose(
            state.linear_velocity, flip @ (body_v + lever), atol=1e-9
        )
        np.testing.assert_allclose(state.angular_velocity, -flip @ body_w, atol=1e-12)
        np.testing.assert_allclose(
            state.pose.rotation_matrix, flip @ rotation @ flip, atol=1e-12
        )


def test_end_closes_the_transport_once() -> None:
    entity, transport, _, clock = _started()
    entity.on_scenario_end(clock.world)
    entity.on_scenario_end(clock.world)
    assert transport.closed == 1
    # A tick after the end is ignored.
    published = len(transport.published)
    _tick(entity, clock)
    assert len(transport.published) == published


def test_a_failing_close_does_not_raise() -> None:
    entity, transport, _, clock = _started()
    transport.close = MagicMock(side_effect=RuntimeError("boom"))  # type: ignore[method-assign]
    entity.on_scenario_end(clock.world)


def test_a_failed_open_is_closed_and_a_later_start_opens_again() -> None:
    """A transport whose open() fails half-way is not leaked (#1870)."""
    config = Ros2EgoConfig(sources=_SOURCES, rear_axle_offset_m=-1.4)
    transport = FakeRos2Transport(config)
    real_open = transport.open
    transport.open = MagicMock(  # type: ignore[method-assign]
        side_effect=[RuntimeError("bad topic"), None]
    )
    entity = Ros2EgoEntity(config, transport=transport)
    entity._vehicle = _actor()
    clock = _Clock()
    with pytest.raises(RuntimeError, match="bad topic"):
        entity.on_scenario_start(clock.world)
    assert transport.closed == 1
    assert entity._open is False
    # The end of the failed attempt does not close it a second time.
    entity.on_scenario_end(clock.world)
    assert transport.closed == 1

    transport.open = real_open  # type: ignore[method-assign]
    entity.on_scenario_start(clock.world)
    assert transport.opened == 1
    assert entity._open is True
    _tick(entity, clock)
    assert len(transport.published) == 2
    entity.on_scenario_end(clock.world)
    assert transport.closed == 2


def test_a_failing_close_after_a_failed_open_raises_the_open_s_error() -> None:
    config = Ros2EgoConfig(sources=_SOURCES, rear_axle_offset_m=-1.4)
    transport = FakeRos2Transport(config)
    transport.open = MagicMock(side_effect=RuntimeError("bad topic"))  # type: ignore[method-assign]
    transport.close = MagicMock(side_effect=OSError("close"))  # type: ignore[method-assign]
    entity = Ros2EgoEntity(config, transport=transport)
    entity._vehicle = _actor()
    with pytest.raises(RuntimeError, match="bad topic"):
        entity.on_scenario_start(_Clock().world)
    transport.close.assert_called_once_with()
    assert entity._open is False


# ---------------------------------------------------------------------------
# Applying commands
# ---------------------------------------------------------------------------


def test_the_ego_brakes_before_any_command() -> None:
    entity, _, actor, clock = _started()
    _tick(entity, clock)
    assert entity.active_source is None
    assert _last_control(actor).brake == pytest.approx(1.0)
    actor.apply_ackermann_control.assert_not_called()


def test_steer_accel_goes_to_the_ackermann_controller_as_visionpilot_hands_it() -> None:
    entity, transport, actor, clock = _started(actor=_actor(speed_mps=5.0))
    transport.deliver("vp", SteerAccelCommand(steering_rad=0.1, acceleration_mps2=0.5))
    _tick(entity, clock)
    assert entity.active_source == "vp"
    control = _last_ackermann(actor)
    # carla_control_publisher: steer as is, speed = v + a * 2.0.
    assert control.steer == pytest.approx(0.1)
    assert control.speed == pytest.approx(6.0)
    assert control.acceleration == pytest.approx(0.5)
    assert control.jerk == pytest.approx(10.0)


def _set_speed(actor: MagicMock, speed_mps: float) -> None:
    actor.get_velocity.return_value = SimpleNamespace(x=speed_mps, y=0.0, z=0.0)


def test_a_steer_accel_target_is_computed_once_per_command() -> None:
    # carla_control_publisher turns each message into v + a * h once and CARLA
    # holds it (#1871): re-applying the command on later ticks, fresh or held,
    # must not climb with the ego's own speed.
    entity, transport, actor, clock = _started(actor=_actor(speed_mps=5.0))
    transport.deliver("vp", SteerAccelCommand(steering_rad=0.0, acceleration_mps2=2.0))
    _tick(entity, clock)
    assert _last_ackermann(actor).speed == pytest.approx(9.0)

    speed = 5.0
    for _ in range(3):  # still fresh
        speed += 1.0
        _set_speed(actor, speed)
        _tick(entity, clock)
        assert entity.active_source == "vp"
        assert _last_ackermann(actor).speed == pytest.approx(9.0)

    for _ in range(10):  # stale, held
        speed += 1.0
        _set_speed(actor, speed)
        _tick(entity, clock)
    assert entity.active_source == "vp"
    actor.apply_control.assert_not_called()
    assert _last_ackermann(actor).speed == pytest.approx(9.0)
    assert _last_ackermann(actor).acceleration == pytest.approx(2.0)


def test_a_new_steer_accel_command_with_the_same_values_recomputes() -> None:
    entity, transport, actor, clock = _started(actor=_actor(speed_mps=5.0))
    transport.deliver("vp", SteerAccelCommand(0.0, 2.0))
    _tick(entity, clock)
    assert _last_ackermann(actor).speed == pytest.approx(9.0)

    _set_speed(actor, 8.0)
    transport.deliver("vp", SteerAccelCommand(0.0, 2.0))
    _tick(entity, clock)
    assert _last_ackermann(actor).speed == pytest.approx(12.0)

    _set_speed(actor, 10.0)
    _tick(entity, clock)
    assert _last_ackermann(actor).speed == pytest.approx(12.0)


def test_a_negative_steer_accel_target_speed_is_clamped_to_zero() -> None:
    """A deceleration past standstill is a stop, not a reverse."""
    entity, transport, actor, clock = _started(actor=_actor(speed_mps=1.0))
    transport.deliver("vp", SteerAccelCommand(0.0, -3.0))
    _tick(entity, clock)
    assert _last_ackermann(actor).speed == pytest.approx(0.0)


def test_a_control_command_is_steered_in_carlas_sense() -> None:
    entity, transport, actor, clock = _started()
    transport.deliver("si", ControlCommand(0.2, 4.0, -3.0, jerk_mps3=None))
    _tick(entity, clock)
    control = _last_ackermann(actor)
    assert control.steer == pytest.approx(-0.2)
    assert control.speed == pytest.approx(4.0)
    assert control.acceleration == pytest.approx(-3.0)
    assert control.jerk == pytest.approx(10.0)


#: Each configured server.backend and the sign of its Ackermann steer, from
#: positive right: UE CARLA's, or mini-carla's positive left (#4120).
_BACKEND_SIGNS = [("carla", 1), ("mini_carla", -1), ("in_process", -1)]


@pytest.mark.parametrize(("backend", "sign"), _BACKEND_SIGNS)
def test_a_control_command_is_steered_in_the_configured_servers_sense(
    backend: str, sign: int
) -> None:
    entity, transport, actor, clock = _started(server_backend=backend)
    transport.deliver("si", ControlCommand(0.25, 4.0, 1.0))
    _tick(entity, clock)
    assert _last_ackermann(actor).steer == pytest.approx(-sign * 0.25)


@pytest.mark.parametrize(("backend", "sign"), _BACKEND_SIGNS)
def test_a_steer_accel_command_is_steered_in_the_configured_servers_sense(
    backend: str, sign: int
) -> None:
    entity, transport, actor, clock = _started(server_backend=backend)
    transport.deliver("vp", SteerAccelCommand(steering_rad=0.1, acceleration_mps2=0.5))
    _tick(entity, clock)
    assert _last_ackermann(actor).steer == pytest.approx(sign * 0.1)


@pytest.mark.parametrize("kind", ["control", "steer_accel"])
def test_steering_follows_the_connected_server_over_the_configured_one(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autoware_carla_scenario import carla_release

    entity, transport, actor, clock = _started()
    monkeypatch.setattr(carla_release, "_server_version", None)
    carla_release.note_server_version(carla_release.MINI_CARLA_VERSION_TAG)
    if kind == "control":
        transport.deliver("si", ControlCommand(0.25, 4.0, 1.0))
        expected = 0.25
    else:
        transport.deliver("vp", SteerAccelCommand(0.1, 0.5))
        expected = -0.1
    _tick(entity, clock)
    assert _last_ackermann(actor).steer == pytest.approx(expected)


def test_an_unknown_server_backend_is_refused() -> None:
    with pytest.raises(ValueError):
        Ros2EgoEntity(server_backend="unreal")


def test_a_control_command_s_negative_velocity_reverses() -> None:
    """Autoware's velocity is negative when it reverses (parking); CARLA's
    Ackermann controller takes the sign and engages reverse itself."""
    entity, transport, actor, clock = _started(actor=_actor(speed_mps=0.0))
    transport.deliver("si", ControlCommand(0.0, -1.5, 0.5))
    _tick(entity, clock)
    assert _last_ackermann(actor).speed == pytest.approx(-1.5)


def test_a_control_command_keeps_its_own_jerk_when_it_defines_one() -> None:
    entity, transport, actor, clock = _started()
    transport.deliver("si", ControlCommand(0.2, 4.0, -3.0, jerk_mps3=2.5))
    _tick(entity, clock)
    assert _last_ackermann(actor).jerk == pytest.approx(2.5)


def test_a_control_command_s_negative_jerk_reaches_carla_as_given(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """#2505: CARLA's Ackermann controller stores the jerk's magnitude and
    never reads it, so the entity hands Autoware's signed jerk over unchanged
    and logs nothing about it (#1804 used to negate it, a no-op)."""
    entity, transport, actor, clock = _started()
    with caplog.at_level("INFO", logger="autoware_carla_scenario.entity.ros2_entity"):
        transport.deliver("si", ControlCommand(0.2, 4.0, -3.0, jerk_mps3=-2.5))
        _tick(entity, clock)
    assert _last_ackermann(actor).jerk == pytest.approx(-2.5)
    assert not [r for r in caplog.records if "jerk" in r.getMessage()]


def test_the_safety_island_overrides_visionpilot_while_fresh() -> None:
    entity, transport, actor, clock = _started()
    transport.deliver("vp", SteerAccelCommand(0.1, 0.5))
    _tick(entity, clock)
    assert entity.active_source == "vp"

    transport.deliver("vp", SteerAccelCommand(0.1, 0.5))
    transport.deliver("si", ControlCommand(0.0, 3.0, -3.0))
    _tick(entity, clock)
    assert entity.active_source == "si"

    # VisionPilot keeps talking, the CR52 falls silent: after its stale_s
    # VisionPilot drives again.
    for _ in range(7):
        transport.deliver("vp", SteerAccelCommand(0.1, 0.5))
        _tick(entity, clock)
    assert entity.active_source == "vp"
    assert _last_ackermann(actor).steer == pytest.approx(0.1)


def test_a_stale_source_is_held_by_default() -> None:
    entity, transport, actor, clock = _started()
    transport.deliver("si", ControlCommand(0.0, 3.0, -3.0))
    _tick(entity, clock)
    for _ in range(10):
        _tick(entity, clock)
    assert entity.active_source == "si"
    assert _last_ackermann(actor).speed == pytest.approx(3.0)
    actor.apply_control.assert_not_called()


def test_a_stale_source_brakes_when_asked_to() -> None:
    entity, transport, actor, clock = _started(on_stale="brake")
    transport.deliver("si", ControlCommand(0.0, 3.0, -3.0))
    _tick(entity, clock)
    for _ in range(10):
        _tick(entity, clock)
    assert _last_control(actor).brake == pytest.approx(1.0)


def _drive_then_go_stale(
    entity: Ros2EgoEntity,
    transport: FakeRos2Transport,
    clock: _Clock,
    vehicle: StickyControlVehicle,
) -> None:
    for _ in range(3):
        transport.deliver("si", ControlCommand(0.0, 10.0, 1.0))
        _tick(entity, clock)
    assert vehicle.ackermann_active
    for _ in range(10):
        _tick(entity, clock)


def test_a_stale_brake_after_ackermann_driving_reaches_carla() -> None:
    # CARLA's client drops a vehicle control equal to the last one it sent
    # through the handle, and an Ackermann control does not change what it
    # sent: the stale brake equals the brake before the first command (#3868).
    actor = _actor()
    vehicle = StickyControlVehicle().attach(actor)
    entity, transport, _, clock = _started(on_stale="brake", actor=actor)
    _tick(entity, clock)
    assert vehicle.braking()
    _drive_then_go_stale(entity, transport, clock, vehicle)
    assert vehicle.braking()


def test_a_second_stale_episode_brakes_too() -> None:
    actor = _actor()
    vehicle = StickyControlVehicle().attach(actor)
    entity, transport, _, clock = _started(on_stale="brake", actor=actor)
    _tick(entity, clock)
    _drive_then_go_stale(entity, transport, clock, vehicle)
    assert vehicle.braking()
    _drive_then_go_stale(entity, transport, clock, vehicle)
    assert vehicle.braking()


def test_a_retry_does_not_drive_on_the_previous_attempt_s_command() -> None:
    # A retried scenario reuses the entity (#672): until a source speaks in
    # the new attempt, the ego brakes, as it did on the first one.
    entity, transport, actor, clock = _started()
    transport.deliver("si", ControlCommand(0.0, 3.0, -3.0))
    _tick(entity, clock)
    assert entity.active_source == "si"
    entity.on_scenario_end(clock.world)

    actor.reset_mock()
    entity.on_scenario_start(clock.world)
    _tick(entity, clock)

    assert entity.active_source is None
    assert _last_control(actor).brake == pytest.approx(1.0)
    actor.apply_ackermann_control.assert_not_called()


def test_a_trajectory_is_tracked_by_the_framework_follower() -> None:
    entity, transport, actor, clock = _started(actor=_actor(speed_mps=0.0))
    # Straight ahead along the ego's heading, in the local frame, at 5 m/s.
    points: List[TrajectoryCommandPoint] = [
        TrajectoryCommandPoint(
            200_000 * i, Pose.from_xyz_yaw(8.6 + 1.0 * i, 2.0, 0.0, 0.0), 5.0
        )
        for i in range(30)
    ]
    command = TrajectoryCommand(stamp_us=0, points=tuple(points))
    transport.deliver("planner", command)
    _tick(entity, clock)
    assert entity.active_source == "planner"
    # Autoware's controller departs from STOPPED a tick after the plan comes, and
    # its first DRIVE command rises from STOPPED's brake.
    for _ in range(2):
        transport.deliver("planner", command)
        _tick(entity, clock)
    control = _last_control(actor)
    assert control.throttle > 0.0
    assert control.brake == pytest.approx(0.0)
    assert abs(control.steer) < 0.05
    actor.apply_ackermann_control.assert_not_called()


def _untimed(velocities: List[float]) -> TrajectoryCommand:
    """Straight ahead from the ego, a metre a point, ``time_from_start`` all zero."""
    return TrajectoryCommand(
        stamp_us=0,
        points=tuple(
            TrajectoryCommandPoint(0, Pose.from_xyz_yaw(8.6 + i, 2.0, 0.0, 0.0), v)
            for i, v in enumerate(velocities)
        ),
    )


def test_an_untimed_trajectory_keeps_its_stop_for_autowares_controller() -> None:
    """Timed from its speeds, a trajectory is not cut where it stops: the stop is
    what Autoware's controller brakes for, 5 m on.  (The time_indexed follower,
    which reads the plan in time, still has it cut there.)"""
    entity, transport, actor, clock = _started(actor=_actor(speed_mps=5.0))
    command = _untimed([3.0] * 5 + [0.0] * 5)
    transport.deliver("planner", command)
    _tick(entity, clock)
    planned = entity._planned
    assert planned is not None and len(planned[1]) == 10
    assert entity._follower.stop_distance_m == pytest.approx(5.0)
    assert len(plan_from_trajectory(command, 0)) == 6


def test_a_single_point_trajectory_leaves_the_last_one_tracked() -> None:
    """Autoware's setTrajectory ignores a trajectory of fewer than two points."""
    entity, transport, actor, clock = _started(actor=_actor(speed_mps=5.0))
    transport.deliver("planner", _untimed([5.0] * 30))
    _tick(entity, clock)
    last = entity._follower._last_plan
    assert last is not None and len(last) == 30
    transport.deliver("planner", _untimed([0.0]))
    _tick(entity, clock)
    assert entity._follower._last_plan is last
    control = _last_control(actor)
    assert control.brake == pytest.approx(0.0)


def test_the_plan_of_a_trajectory_is_built_once() -> None:
    entity, transport, _, clock = _started()
    command = TrajectoryCommand(
        stamp_us=0,
        points=tuple(
            TrajectoryCommandPoint(
                100_000 * i, Pose.from_xyz_yaw(8.6 + 0.5 * i, 2.0, 0.0, 0.0), 5.0
            )
            for i in range(10)
        ),
    )
    transport.deliver("planner", command)
    _tick(entity, clock)
    planned = entity._planned
    assert planned is not None and planned[0] is command
    _tick(entity, clock)
    assert entity._planned is planned


def test_the_tracked_trajectory_is_shown_as_the_ego_s_debug_markers() -> None:
    entity, transport, _, clock = _started()
    assert not entity.debug_markers()
    command = TrajectoryCommand(
        stamp_us=0,
        points=tuple(
            TrajectoryCommandPoint(
                100_000 * i, Pose.from_xyz_yaw(8.6 + 0.5 * i, 2.0, 0.0, 0.0), 5.0
            )
            for i in range(4)
        ),
    )
    transport.deliver("planner", command)
    _tick(entity, clock)

    markers = entity.debug_markers()
    assert len(markers.polylines) == 1
    _tick(entity, clock)
    assert entity.debug_markers() is markers
    # In CARLA's world, y flipped back from the local frame.
    assert [(x, y) for x, y, _ in markers.polylines[0].points] == pytest.approx(
        [(8.6, -2.0), (9.1, -2.0), (9.6, -2.0), (10.1, -2.0)]
    )
    # They carry the plan, timed from its anchor: the trajectory log's record.
    assert isinstance(markers, PlanMarkers)
    assert markers.plan.step == 1
    dts = [p[0] for p in markers.plan.points]
    assert [b - a for a, b in zip(dts, dts[1:])] == pytest.approx([0.1, 0.1, 0.1])

    # Once another kind of command drives, there is no trajectory to show.
    transport.deliver("si", ControlCommand(0.0, 3.0, -3.0))
    _tick(entity, clock)
    assert entity.active_source == "si"
    assert not entity.debug_markers()


# ---------------------------------------------------------------------------
# Non-finite commands (#916)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        ControlCommand(math.nan, 4.0, -3.0),
        ControlCommand(0.2, math.inf, -3.0),
        ControlCommand(0.2, 4.0, math.nan),
        ControlCommand(0.2, 4.0, -3.0, jerk_mps3=math.nan),
    ],
)
def test_a_non_finite_control_command_keeps_the_last_one(
    bad: ControlCommand, caplog: pytest.LogCaptureFixture
) -> None:
    """NaN steering used to reach CARLA's Ackermann controller as is, and a NaN
    speed was read as 0 m/s (max(0.0, nan) is 0.0)."""
    entity, transport, actor, clock = _started()
    transport.deliver("si", ControlCommand(0.2, 4.0, -3.0, jerk_mps3=2.5))
    _tick(entity, clock)
    good = _last_ackermann(actor)
    with caplog.at_level(
        "WARNING", logger="autoware_carla_scenario.entity.ros2_entity"
    ):
        transport.deliver("si", bad)
        _tick(entity, clock)
    control = _last_ackermann(actor)
    assert (control.steer, control.speed, control.acceleration, control.jerk) == (
        good.steer,
        good.speed,
        good.acceleration,
        good.jerk,
    )
    assert [record.getMessage() for record in caplog.records] == [_REFUSED_SI]
    # A good command drives again.
    transport.deliver("si", ControlCommand(-0.1, 2.0, -1.0))
    _tick(entity, clock)
    assert _last_ackermann(actor).steer == pytest.approx(0.1)
    assert _last_ackermann(actor).speed == pytest.approx(2.0)


@pytest.mark.parametrize(
    "bad", [SteerAccelCommand(math.nan, 0.5), SteerAccelCommand(0.1, math.inf)]
)
def test_a_first_non_finite_steer_accel_command_brakes(bad: SteerAccelCommand) -> None:
    entity, transport, actor, clock = _started()
    transport.deliver("vp", bad)
    _tick(entity, clock)
    # Refused before arbitration: the source has not spoken.
    assert entity.active_source is None
    assert _last_control(actor).brake == pytest.approx(1.0)
    actor.apply_ackermann_control.assert_not_called()


@pytest.mark.parametrize(
    "acceleration",
    [
        1e308,  # overflows the double target speed (#2435)
        1e39,  # finite as a double, an infinity as CARLA's float32 (#2505)
    ],
)
def test_a_first_steer_accel_command_overflowing_its_target_brakes(
    acceleration: float,
) -> None:
    """A finite acceleration can still overflow ``speed + acceleration *
    speed_horizon_s``: refused before arbitration, so the source has not
    spoken and the ego stays on its brakes."""
    entity, transport, actor, clock = _started(actor=_actor(speed_mps=5.0))
    transport.deliver("vp", SteerAccelCommand(0.1, acceleration))
    _tick(entity, clock)
    assert entity.active_source is None
    assert _last_control(actor).brake == pytest.approx(1.0)
    actor.apply_ackermann_control.assert_not_called()


_REFUSED_VP = (
    "Command source 'vp' sent a non-finite command (NaN, infinite, or out of "
    "float32's range where it reaches CARLA): refused, and it does not keep the "
    "source fresh; its last good command drives on until the source goes stale "
    "(logged once per source)"
)


@pytest.mark.parametrize("acceleration", [1e308, 1e39])
@pytest.mark.parametrize("on_stale", ["hold", "brake"])
def test_an_overflowing_steer_accel_command_is_never_selected(
    acceleration: float, on_stale: str, caplog: pytest.LogCaptureFixture
) -> None:
    """#2505: the overflowing command used to be selected, keep its source
    fresh, and be held once stale, so the ego braked (or, past float32's
    range, drove at full throttle) for the rest of the run.  Now the last good
    command drives on until the source goes stale, and then on_stale applies."""
    entity, transport, actor, clock = _started(on_stale=on_stale)
    transport.deliver("vp", SteerAccelCommand(0.1, 1.0))
    _tick(entity, clock)
    good = _last_ackermann(actor)
    assert good.speed == pytest.approx(5.0 + 1.0 * 2.0)
    active = []
    with caplog.at_level(
        "WARNING", logger="autoware_carla_scenario.entity.ros2_entity"
    ):
        for _ in range(10):
            transport.deliver("vp", SteerAccelCommand(0.1, acceleration))
            _tick(entity, clock)
            active.append(entity.active_source)
    # Every Ackermann control handed over is the good command's, finite.
    for call in actor.apply_ackermann_control.call_args_list:
        control = call.args[0]
        assert (control.steer, control.speed, control.acceleration) == (
            good.steer,
            good.speed,
            good.acceleration,
        )
        assert math.isfinite(control.speed) and math.isfinite(control.acceleration)
    # Within stale_s (0.3 s, six ticks) the good command drove on; the source is
    # stale from the seventh, and on_stale applies.
    assert active == ["vp"] * 10
    assert not entity._active_fresh
    if on_stale == "hold":
        assert actor.apply_ackermann_control.call_count == 11
        actor.apply_control.assert_not_called()
    else:
        assert actor.apply_ackermann_control.call_count == 1 + 6
        assert _last_control(actor).brake == pytest.approx(1.0)
    messages = [record.getMessage() for record in caplog.records]
    assert messages[0] == _REFUSED_VP
    # The refusal is logged once; nothing says the ego braked for the command.
    assert messages.count(_REFUSED_VP) == 1
    assert not [m for m in messages if "brakes on each tick" in m]


def test_a_target_out_of_float32_s_range_at_apply_time_brakes(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Defence in depth: a step that fits a float32 is accepted, but were the
    ego's speed to push the target past float32's range, the ego brakes
    rather than hand CARLA an infinity, and says so."""
    entity, transport, actor, clock = _started(actor=_actor(speed_mps=1e23))
    with caplog.at_level(
        "WARNING", logger="autoware_carla_scenario.entity.ros2_entity"
    ):
        for _ in range(2):
            # The step, twice it, is float32's largest value.
            transport.deliver("vp", SteerAccelCommand(0.1, FLOAT32_MAX / 2.0))
            _tick(entity, clock)
    assert entity.active_source == "vp"
    assert _last_control(actor).brake == pytest.approx(1.0)
    actor.apply_ackermann_control.assert_not_called()
    assert [record.getMessage() for record in caplog.records] == [
        "Command source 'vp' drives with an Ackermann target out of float32's "
        "range, which CARLA would take as infinite: the ego brakes on each tick "
        "this command drives (logged once per source)"
    ]


def test_a_refused_command_does_not_take_over_from_a_lower_priority_source() -> None:
    entity, transport, actor, clock = _started()
    transport.deliver("vp", SteerAccelCommand(0.1, 0.5))
    _tick(entity, clock)
    transport.deliver("si", ControlCommand(math.nan, 4.0, -3.0))
    transport.deliver("vp", SteerAccelCommand(0.1, 0.5))
    _tick(entity, clock)
    assert entity.active_source == "vp"
    assert _last_ackermann(actor).steer == pytest.approx(0.1)


def test_a_source_sending_only_non_finite_commands_goes_stale(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """#2434: a higher-priority source publishing NaN every cycle used to count
    as fresh forever, its last good command driving on and no lower priority
    taking over."""
    entity, transport, actor, clock = _started()
    transport.deliver("si", ControlCommand(0.2, 4.0, -3.0))
    transport.deliver("vp", SteerAccelCommand(0.1, 0.5))
    _tick(entity, clock)
    assert entity.active_source == "si"
    active = []
    with caplog.at_level(
        "WARNING", logger="autoware_carla_scenario.entity.ros2_entity"
    ):
        for _ in range(10):
            transport.deliver("si", ControlCommand(math.nan, 4.0, -3.0))
            transport.deliver("vp", SteerAccelCommand(0.1, 0.5))
            _tick(entity, clock)
            active.append(entity.active_source)
    # Its last good command drives on within stale_s (0.3 s, six ticks), then
    # the lower priority takes over.
    assert active == ["si"] * 6 + ["vp"] * 4
    assert _last_ackermann(actor).steer == pytest.approx(0.1)
    # Logged once for the source, not once a cycle.
    assert [record.getMessage() for record in caplog.records] == [_REFUSED_SI]


def test_a_source_sending_only_non_finite_commands_brakes_once_stale() -> None:
    entity, transport, actor, clock = _started(on_stale="brake")
    transport.deliver("si", ControlCommand(0.2, 4.0, -3.0))
    _tick(entity, clock)
    for _ in range(6):
        transport.deliver("si", ControlCommand(math.nan, 4.0, -3.0))
        _tick(entity, clock)
    # Within stale_s, the last good command drove on.
    actor.apply_control.assert_not_called()
    transport.deliver("si", ControlCommand(math.nan, 4.0, -3.0))
    _tick(entity, clock)
    assert _last_control(actor).brake == pytest.approx(1.0)


_REFUSED_SI = _REFUSED_VP.replace("'vp'", "'si'")


def _untimed_far() -> TrajectoryCommand:
    """:func:`_untimed` at 5 m/s, its last point at ``x = 1e303`` (#4088)."""
    command = _untimed([5.0] * 30)
    last = command.points[-1]
    far = TrajectoryCommandPoint(0, Pose.from_xyz_yaw(1e303, 2.0, 0.0, 0.0), 5.0)
    assert last.time_from_start_us == 0
    return TrajectoryCommand(stamp_us=0, points=(*command.points[:-1], far))


@pytest.mark.parametrize("controller", ["pid", "time_indexed"])
@pytest.mark.parametrize("timed", [True, False])
def test_a_first_trajectory_beyond_any_map_brakes(
    controller: str, timed: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """#4088: refused before arbitration, as a NaN one is: logged, the source
    has not spoken, and the ego stays on its brakes -- where the trajectory
    used to end the run with an ``OverflowError``."""
    entity, transport, actor, clock = _started(
        actor=_actor(speed_mps=5.0),
        control_config=ControlConfig(longitudinal_controller=controller),
    )
    bad = _straight_command(y_m=1e303) if timed else _untimed_far()
    with caplog.at_level(
        "WARNING", logger="autoware_carla_scenario.entity.ros2_entity"
    ):
        for _ in range(3):
            transport.deliver("planner", bad)
            _tick(entity, clock)
    assert entity.active_source is None
    assert _last_control(actor).brake == pytest.approx(1.0)
    assert [record.getMessage() for record in caplog.records] == [
        _REFUSED_VP.replace("'vp'", "'planner'").replace(
            "out of float32's range where it reaches CARLA",
            "a position beyond any map",
        )
    ]


def _straight_command(y_m: float = 2.0, velocity_mps: float = 5.0) -> TrajectoryCommand:
    return TrajectoryCommand(
        stamp_us=0,
        points=tuple(
            TrajectoryCommandPoint(
                200_000 * i,
                Pose(
                    np.array([8.6 + 1.0 * i, y_m, 0.0]),
                    np.array([0.0, 0.0, 0.0, 1.0]),
                ),
                velocity_mps,
            )
            for i in range(30)
        ),
    )


@pytest.mark.parametrize(
    "bad",
    [
        _straight_command(y_m=math.nan),
        _straight_command(velocity_mps=math.nan),
        _straight_command(velocity_mps=math.inf),
        _untimed([math.nan] * 30),
        # #4088: finite, but beyond any map.  Timed, it used to end the run in
        # the pid follower's nearest-point search; untimed, in its timing.
        _straight_command(y_m=1e303),
        _straight_command(y_m=-1e160),
        _untimed_far(),
    ],
)
def test_a_non_finite_trajectory_keeps_the_last_one_tracked(
    bad: TrajectoryCommand,
) -> None:
    entity, transport, actor, clock = _started(actor=_actor(speed_mps=5.0))
    good = _straight_command()
    for _ in range(3):
        transport.deliver("planner", good)
        _tick(entity, clock)
    for _ in range(20):
        transport.deliver("planner", bad)
        _tick(entity, clock)
        control = _last_control(actor)
        assert math.isfinite(control.throttle)
        assert abs(control.steer) < 0.05
    planned = entity._planned
    assert planned is not None and planned[0] is good
    assert control.brake == pytest.approx(0.0)


def _track_until_stale_and_back(on_stale: str) -> tuple[Ros2EgoEntity, MagicMock]:
    """Track a trajectory, let its source go stale, and send it again; the
    follower's reset, spied on from the start."""
    entity, transport, _, clock = _started(
        on_stale=on_stale, actor=_actor(speed_mps=5.0)
    )
    reset = MagicMock(wraps=entity._follower.reset)
    entity._follower.reset = reset  # type: ignore[method-assign]
    good = _straight_command()
    for _ in range(3):
        transport.deliver("planner", good)
        _tick(entity, clock)
    for _ in range(10):
        _tick(entity, clock)
    assert not entity._active_fresh
    reset.reset_mock()
    transport.deliver("planner", _straight_command())
    _tick(entity, clock)
    assert entity._active_fresh
    return entity, reset


def test_the_follower_restarts_when_a_braked_stale_source_comes_back() -> None:
    """#2434: braked while stale, the ego was not tracked: the follower's
    integrators and state are not carried over the gap."""
    entity, reset = _track_until_stale_and_back("brake")
    reset.assert_called_once_with()
    assert entity.active_source == "planner"


def test_the_follower_carries_on_when_a_held_stale_source_comes_back() -> None:
    """Held, the follower tracked the last trajectory through the gap."""
    _, reset = _track_until_stale_and_back("hold")
    reset.assert_not_called()


def test_a_first_non_finite_trajectory_brakes() -> None:
    entity, transport, actor, clock = _started()
    transport.deliver("planner", _untimed([math.nan] * 30))
    _tick(entity, clock)
    assert _last_control(actor).brake == pytest.approx(1.0)
    assert entity._planned is None


# ---------------------------------------------------------------------------
# Published cameras
# ---------------------------------------------------------------------------

_CAMERA = Ros2CameraConfig(
    logical_id="main_cam",
    topic="/carla/hero/main_cam/image",
    image_width=4,
    image_height=2,
    fov=60.0,
    fps=10.0,
    position_x=1.25,
    position_z=1.58,
)


def _image(timestamp_s: float) -> SimpleNamespace:
    return SimpleNamespace(
        timestamp=timestamp_s, width=4, height=2, raw_data=bytes(range(32))
    )


def test_no_camera_is_spawned_unless_one_is_configured() -> None:
    _, _, _, clock = _started()
    clock.world.spawn_actor.assert_not_called()


def test_a_configured_camera_is_mounted_on_the_ego() -> None:
    _, _, actor, clock = _started(cameras=(_CAMERA,))
    blueprint = clock.world.get_blueprint_library.return_value.find.return_value
    blueprint.set_attribute.assert_any_call("image_size_x", "4")
    blueprint.set_attribute.assert_any_call("fov", "60.0")
    # Just under the 0.1 s interval, so two ticks' float deltas reach it.
    blueprint.set_attribute.assert_any_call("sensor_tick", "0.099999")
    (_, transform), kwargs = clock.world.spawn_actor.call_args
    assert kwargs["attach_to"] is actor
    assert transform.location.x == pytest.approx(1.25)
    assert transform.location.z == pytest.approx(1.58)


def test_each_frame_is_published_as_it_arrives() -> None:
    _, transport, _, clock = _started(cameras=(_CAMERA,))
    sensor = clock.world.spawn_actor.return_value
    (listener,) = sensor.listen.call_args.args
    listener(_image(1.25))
    listener(_image(1.35))
    assert [frame.stamp_us for frame in transport.images] == [1_250_000, 1_350_000]
    frame = transport.images[0]
    assert (frame.camera, frame.width, frame.height) == (0, 4, 2)
    assert frame.bgra == bytes(range(32))


def test_the_cameras_go_before_the_transport_closes() -> None:
    entity, transport, _, clock = _started(cameras=(_CAMERA,))
    sensor = clock.world.spawn_actor.return_value
    (listener,) = sensor.listen.call_args.args
    entity.on_scenario_end(clock.world)
    sensor.stop.assert_called_once()
    sensor.destroy.assert_called_once()
    assert transport.closed == 1
    # A frame still in flight after the end is dropped.
    listener(_image(2.0))
    assert transport.images == []


# ---------------------------------------------------------------------------
# Turn indicators
# ---------------------------------------------------------------------------

# CARLA's VehicleLightState bits.
_LOW_BEAM, _RIGHT_BLINKER, _LEFT_BLINKER = 0x2, 0x10, 0x20


def _lights(actor: MagicMock, initial: int) -> List[int]:
    """Have *actor* keep its light state as CARLA does; the states it was set to."""
    state = [initial]
    set_to: List[int] = []

    def _set(value: int) -> None:
        state[0] = int(value)
        set_to.append(int(value))

    actor.get_light_state.side_effect = lambda: state[0]
    actor.set_light_state.side_effect = _set
    return set_to


def test_autoware_s_turn_indicators_command_lights_the_ego() -> None:
    actor = _actor()
    set_to = _lights(actor, _LOW_BEAM)
    entity, transport, _, clock = _started(actor=actor)

    transport.deliver_turn_indicators(2)  # ENABLE_LEFT
    _tick(entity, clock)
    transport.deliver_turn_indicators(2)  # the same, again: nothing to set
    _tick(entity, clock)
    transport.deliver_turn_indicators(0)  # NO_COMMAND changes nothing
    _tick(entity, clock)
    transport.deliver_turn_indicators(1)  # DISABLE
    _tick(entity, clock)

    assert set_to == [_LOW_BEAM | _LEFT_BLINKER, _LOW_BEAM]


def test_the_state_reports_the_indicators_the_ego_shows() -> None:
    actor = _actor()
    _lights(actor, _RIGHT_BLINKER)
    entity, transport, _, clock = _started(actor=actor)
    _tick(entity, clock)
    assert transport.published[-1].turn_indicators == 3  # ENABLE_RIGHT


def test_an_unknown_turn_indicators_command_is_ignored() -> None:
    actor = _actor()
    set_to = _lights(actor, 0)
    entity, transport, _, clock = _started(actor=actor)
    transport.deliver_turn_indicators(9)
    _tick(entity, clock)
    assert set_to == []


def test_a_repeated_command_leaves_what_a_scenario_set() -> None:
    """Autoware sends DISABLE every cycle; the scenario's hazard lights stay."""
    actor = _actor()
    set_to = _lights(actor, 0)
    entity, transport, _, clock = _started(actor=actor)
    transport.deliver_turn_indicators(1)  # DISABLE: already off, nothing to set
    _tick(entity, clock)
    actor.set_light_state(_LEFT_BLINKER | _RIGHT_BLINKER)  # a TurnIndicatorAction
    transport.deliver_turn_indicators(1)  # DISABLE again: no change, not applied
    _tick(entity, clock)
    assert set_to == [_LEFT_BLINKER | _RIGHT_BLINKER]


def test_the_report_carries_this_tick_s_command() -> None:
    actor = _actor()
    _lights(actor, 0)
    entity, transport, _, clock = _started(actor=actor)
    transport.deliver_turn_indicators(2)
    _tick(entity, clock)
    assert transport.published[-1].turn_indicators == 2
