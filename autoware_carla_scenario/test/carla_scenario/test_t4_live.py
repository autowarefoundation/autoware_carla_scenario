"""LiveT4Scene: the rollout so far as a T4Scene, from the trajectory recorder's records."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from t4scene.protobuf import common_pb2 as common
from t4scene.protobuf import from_proto
from t4scene.protobuf import t4_scene_pb2 as pb

from autoware_carla_scenario.t4_scene.convert import (
    _array,
    _Log,
    log_to_scene,
    trajectory_log_to_t4_scene,
)
from autoware_carla_scenario.t4_scene.live import (
    CameraImage,
    EgoExtras,
    LiveT4Scene,
    _t4_points,
)
from autoware_carla_scenario.t4_scene.route import RouteGraph, _resample
from autoware_carla_scenario.t4_scene.sensors import driver_camera_model
from autoware_carla_scenario.trajectory_recorder import TrajectoryRecorder


def _vec(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> SimpleNamespace:
    return SimpleNamespace(x=x, y=y, z=z)


class _Actor:
    def __init__(self, actor_id: int, type_id: str, role: str = "") -> None:
        self.id = actor_id
        self.type_id = type_id
        self.attributes = {"role_name": role}
        self.bounding_box = SimpleNamespace(
            extent=_vec(2.45, 1.07, 0.77), location=_vec(0.0, 0.0, 0.7)
        )

    def get_control(self) -> SimpleNamespace:
        return SimpleNamespace(throttle=0.5, steer=0.0, brake=0.0, gear=1)


class _ActorSnapshot:
    """An actor's state on one tick, facing CARLA's +y (yaw 90)."""

    def __init__(
        self, actor_id: int, x: float, vx: float, wz: float = 0.0, z: float = 0.0
    ) -> None:
        self.id = actor_id
        self._x, self._vx, self._wz, self._z = x, vx, wz, z

    def get_transform(self) -> SimpleNamespace:
        return SimpleNamespace(
            location=_vec(self._x, 1.0, self._z),
            rotation=SimpleNamespace(roll=0.0, pitch=0.0, yaw=90.0),
        )

    def get_velocity(self) -> SimpleNamespace:
        return _vec(self._vx)

    def get_angular_velocity(self) -> SimpleNamespace:
        return _vec(0.0, 0.0, self._wz)

    def get_acceleration(self) -> SimpleNamespace:
        return _vec(0.0)


class _World:
    """A world with the ego, no traffic light and no map files."""

    def __init__(self) -> None:
        self.id = 7
        self.actors = {1: _Actor(1, "vehicle.lincoln.mkz", "Ego")}
        self.snapshot: list[_ActorSnapshot] = []
        self.frame = 100

    def get_vehicles_light_states(self) -> dict[int, int]:
        return {}

    def get_map(self) -> SimpleNamespace:
        return SimpleNamespace(name="Carla/Maps/Town10HD_Opt")

    def get_actors(self, ids: list[int] | None = None):
        if ids is None:
            actors = MagicMock()
            actors.filter.return_value = []
            return actors
        return [self.actors[i] for i in ids if i in self.actors]

    def get_snapshot(self) -> SimpleNamespace:
        actors = self.snapshot
        snapshot = MagicMock()
        snapshot.frame = self.frame
        snapshot.__iter__.side_effect = lambda: iter(actors)
        return snapshot


def _numeric(array: common.NumericArray) -> np.ndarray:
    dtype = {
        common.NumericArray.BOOL: "?",
        common.NumericArray.UINT8: "u1",
        common.NumericArray.INT64: "<i8",
        common.NumericArray.FLOAT32: "<f4",
        common.NumericArray.FLOAT64: "<f8",
    }[array.dtype]
    return np.frombuffer(array.data, dtype=dtype).reshape(tuple(array.shape))


def _planar_x(ego: pb.EgoSequence) -> np.ndarray:
    """The ego's x on each row, from its ``poses_3d``."""
    return _numeric(ego.poses_3d)[:, 0, 3]


def _run(
    ticks: int,
    history_rows: int = 3,
    extras: bool = True,
    wz: float = 0.0,
    z: float = 0.0,
) -> LiveT4Scene:
    """The ego driving +x at 10 m/s, a tick (0.05 s) at a time, turning at
    *wz* (CARLA's deg/s), its origin *z* metres up."""
    world = _World()
    live = LiveT4Scene(history_rows, wheel_base_m=2.85)
    live.start(world)
    for tick in range(ticks):
        world.frame = 100 + tick
        world.snapshot = [_ActorSnapshot(1, 0.5 * tick, 10.0, wz, z)]
        live.record(
            world,
            0.05 * tick,
            EgoExtras(
                acceleration_rig=np.array([1.0, 0.0]),
                angular_velocity=np.array([0.0, 0.0, 0.1]),
                tire_steering_angle=0.02,
                velocity_rig=np.array([9.5, 0.25]),
            )
            if extras
            else None,
        )
    return live


def test_the_scene_is_the_last_rows_on_the_grid_the_current_one_last() -> None:
    live = _run(ticks=9)  # frames 100..108; the grid every other frame
    assert live.frames() == [104, 106, 108]
    scene = live.scene("run")
    assert scene is not None
    assert scene.current_index == 2
    assert list(_numeric(scene.frame_indices)) == [104, 106, 108]
    # On the run's clock: nanoseconds since its first tick.
    assert list(_numeric(scene.timestamps_ns)) == [
        200_000_000,
        300_000_000,
        400_000_000,
    ]
    assert list(_numeric(scene.ego.available)) == [True, True, True]


def test_sdk_reads_the_live_scene_and_control_feedback() -> None:
    message = _run(ticks=9).scene("run")
    assert message is not None
    scene = from_proto(message)
    assert scene.ego is not None
    assert scene.timestamps_ns[scene.current_index] == 400_000_000
    assert scene.ego.tire_steering_angles is not None
    assert scene.ego.tire_steering_angles[scene.current_index] == pytest.approx(0.02)


def test_a_tick_between_grid_rows_is_the_current_row() -> None:
    live = _run(ticks=10)  # frames 100..109; 109 is off the run's grid
    assert live.frames() == [105, 107, 109]
    scene = live.scene("run")
    assert scene is not None
    assert list(_numeric(scene.frame_indices)) == [105, 107, 109]
    assert list(_numeric(scene.timestamps_ns)) == [
        250_000_000,
        350_000_000,
        450_000_000,
    ]
    assert list(_numeric(scene.ego.available)) == [True, True, True]


def test_the_next_tick_still_has_every_row_it_shows() -> None:
    live = _run(ticks=11)  # an off-grid tick kept what the next one shows
    assert live.frames() == [106, 108, 110]
    scene = live.scene("run")
    assert scene is not None
    assert list(_numeric(scene.ego.available)) == [True, True, True]
    assert not np.frombuffer(scene.ego.accelerations_3d.mask, dtype="?").any()


def test_a_short_run_has_the_rows_it_has() -> None:
    assert _run(ticks=1).frames() == [100]
    assert _run(ticks=4).frames() == [101, 103]
    assert _run(ticks=0).scene("run") is None


def test_the_ego_carries_what_the_policy_was_told() -> None:
    scene = _run(ticks=9).scene("run")
    assert scene is not None
    ego = scene.ego
    # The fake ego faces CARLA's +y (yaw 90), the map's -y: its rig's +x
    # acceleration points along the map's -y.
    np.testing.assert_allclose(
        _numeric(ego.accelerations_3d)[-1], [0.0, -1.0, 0.0], atol=1e-9
    )
    # The velocity the policy was told (base_link's), not the actor's origin's.
    np.testing.assert_allclose(
        _numeric(ego.velocities_3d)[-1, :2], [0.25, -9.5], atol=1e-9
    )
    # In the scene's axes; about z, which the yaw does not turn.
    np.testing.assert_allclose(
        _numeric(ego.angular_velocities_3d)[-1], [0.0, 0.0, 0.1], atol=1e-12
    )
    np.testing.assert_allclose(_numeric(ego.tire_steering_angles), 0.02)
    for timestamps in (
        ego.odometry_timestamps_ns,
        ego.acceleration_timestamps_ns,
        ego.tire_steering_timestamps_ns,
    ):
        assert list(_numeric(timestamps)) == list(_numeric(scene.timestamps_ns))
        assert not np.frombuffer(timestamps.mask, dtype="?").any()
    assert ego.shape.wheel_base == pytest.approx(2.85)


class _TiltedSnapshot(_ActorSnapshot):
    """The ego on a grade and a banked road: its whole CARLA transform and
    world vectors as given."""

    def __init__(
        self,
        x: float,
        rotation: SimpleNamespace,
        velocity: SimpleNamespace,
        angular: SimpleNamespace,
    ) -> None:
        super().__init__(1, x, velocity.x)
        self._transform = SimpleNamespace(location=_vec(x, 1.0, 2.0), rotation=rotation)
        self._velocity, self._angular = velocity, angular

    def get_transform(self) -> SimpleNamespace:
        return self._transform

    def get_velocity(self) -> SimpleNamespace:
        return self._velocity

    def get_angular_velocity(self) -> SimpleNamespace:
        return self._angular


def _body_to_map(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """The map frame's ZYX rotation of map-frame roll, pitch and yaw (rad)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cw, sw = math.cos(yaw), math.sin(yaw)
    rz = np.array([[cw, -sw, 0.0], [sw, cw, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return rz @ ry @ rx


def test_the_level_rig_s_vectors_turn_by_the_yaw_alone_on_a_tilted_road() -> None:
    """On a grade and a banked road the policy's vectors are in its level rig
    (the yaw alone): the scene's map-frame velocity, acceleration and angular
    velocity are the true ones, not turned by a pitch and a roll they never
    had (#2864)."""
    from autoware_carla_scenario.driver.observation import (
        _observation_at,
        to_local_pose,
    )

    # CARLA's angles, degrees: a 5.7 degree grade, a 4 degree bank, heading
    # 30 degrees (clockwise); the map frame's are the roll, -pitch and -yaw.
    rotation = SimpleNamespace(roll=4.0, pitch=5.7, yaw=30.0)
    body = _body_to_map(math.radians(4.0), -math.radians(5.7), -math.radians(30.0))
    # 15 m/s along the body's x, turning at 20 deg/s about its z; a
    # horizontal acceleration.
    velocity = body @ np.array([15.0, 0.0, 0.0])
    angular = body @ np.array([0.0, 0.0, math.radians(20.0)])
    acceleration = np.array([0.4, -0.8, 0.0])
    # The map frame to CARLA's: y flips; an axial vector's x and z flip
    # instead, in degrees per second.
    carla_velocity = _vec(velocity[0], -velocity[1], velocity[2])
    carla_angular = _vec(*np.degrees(angular * np.array([-1.0, 1.0, -1.0])))
    carla_acceleration = _vec(acceleration[0], -acceleration[1], acceleration[2])

    world = _World()
    live = LiveT4Scene(3, rear_axle_offset_m=0.0)
    live.start(world)
    for tick in range(5):
        world.frame = 100 + tick
        snapshot = _TiltedSnapshot(0.5 * tick, rotation, carla_velocity, carla_angular)
        world.snapshot = [snapshot]
        # What the driver entity records (_record_t4): ego_observation's.
        told = _observation_at(
            to_local_pose(snapshot.get_transform()),
            carla_velocity,
            carla_acceleration,
            carla_angular,
            0,
            0.0,
        )
        live.record(
            world,
            0.05 * tick,
            EgoExtras(
                acceleration_rig=told.linear_acceleration[:2],
                angular_velocity=told.angular_velocity[:3],
                velocity_rig=told.linear_velocity[:2],
            ),
        )
    scene = live.scene("run")
    assert scene is not None
    ego = scene.ego
    np.testing.assert_allclose(_numeric(ego.poses_3d)[-1, :3, :3], body, atol=1e-9)
    np.testing.assert_allclose(_numeric(ego.velocities_3d)[-1], velocity, atol=1e-9)
    np.testing.assert_allclose(
        _numeric(ego.accelerations_3d)[-1], acceleration, atol=1e-9
    )
    np.testing.assert_allclose(
        _numeric(ego.angular_velocities_3d)[-1], angular, atol=1e-9
    )


def test_without_extras_they_are_masked_not_zero() -> None:
    scene = _run(ticks=5, extras=False).scene("run")
    assert scene is not None
    for array in (
        scene.ego.accelerations_3d,
        scene.ego.tire_steering_angles,
        scene.ego.acceleration_timestamps_ns,
        scene.ego.tire_steering_timestamps_ns,
    ):
        assert array.HasField("mask")
        assert np.frombuffer(array.mask, dtype="?").all()


def test_the_odometry_times_are_masked_where_the_ego_is_unavailable() -> None:
    """A row the ego is not on has no odometry: its time is masked, as the
    contract's masks mark unknown values, not left a valid-looking stamp
    (#2352)."""
    world, live, _ = _with_a_car()
    for tick in range(9):  # frames 100..108; the ego gone on frame 106
        world.frame = 100 + tick
        world.snapshot = [_ActorSnapshot(2, 20.0 + 0.25 * tick, 5.0)]
        if tick != 6:
            world.snapshot.insert(0, _ActorSnapshot(1, 0.5 * tick, 10.0))
        live.record(world, 0.05 * tick)
    scene = live.scene("run")
    assert scene is not None
    assert list(_numeric(scene.frame_indices)) == [104, 106, 108]
    assert list(_numeric(scene.ego.available)) == [True, False, True]
    odometry = scene.ego.odometry_timestamps_ns
    assert odometry.HasField("mask")
    assert list(np.frombuffer(odometry.mask, dtype="?")) == [False, True, False]
    assert list(_numeric(odometry)) == [200_000_000, 0, 400_000_000]


def test_without_extras_the_angular_velocity_is_the_logs() -> None:
    scene = _run(ticks=5, extras=False, wz=-math.degrees(0.2)).scene("run")
    assert scene is not None
    array = scene.ego.angular_velocities_3d
    assert not np.frombuffer(array.mask, dtype="?").any()
    # CARLA's clockwise -z is the right-handed frame's counter-clockwise +z.
    np.testing.assert_allclose(_numeric(array), [[0.0, 0.0, 0.2]] * 3, atol=1e-3)


def test_the_current_sweep_route_and_goal_ride_along() -> None:
    live = _run(ticks=5)
    points = np.array([[1.0, 2.0, 3.0, 0.5]], dtype=np.float32)
    scene = live.scene(
        "run",
        lidar_points=points,
        lidar_age_ns=50_000_000,
        route_lanelet_ids=[11, 12],
        goal_pose=(10.0, 20.0, math.pi / 2),
    )
    assert scene is not None
    rows = len(live.frames())
    assert [row.HasField("value") for row in scene.lidar.rows] == [False] * (
        rows - 1
    ) + [True]
    sweep = scene.lidar.rows[-1].value
    np.testing.assert_allclose(_numeric(sweep.lidar_pc), [[1.0, 2.0, 3.0, 127.5, 0.0]])
    # Taken a tick before the current row (frame 104, 0.2 s into the run).
    assert sweep.timestamp_ns == 150_000_000
    assert [
        [list(seg.lane_ids) for seg in route.segments] for route in scene.routes.rows
    ] == [[[11], [12]]]
    assert [s.preferred_lane_id for s in scene.routes.rows[0].segments] == [11, 12]
    np.testing.assert_array_equal(_numeric(scene.routes.indices), [0] * rows)
    # The goal (10, 20) at a yaw of pi/2, as a goal-to-scene transform.
    np.testing.assert_allclose(
        _numeric(scene.goal_poses_3d)[-1],
        [
            [0.0, -1.0, 0.0, 10.0],
            [1.0, 0.0, 0.0, 20.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        atol=1e-12,
    )


def test_the_current_images_ride_along_as_rendered() -> None:
    """On the current row alone, RGB, each at its own time; a camera without
    one is there with its calibration."""
    from autoware_carla_scenario.driver.base import DriverCameraConfig

    live = _run(5)
    scene = live.scene("run")
    assert scene is not None and not scene.HasField("cameras")
    live.cameras = tuple(
        driver_camera_model(
            DriverCameraConfig(logical_id=name, image_width=4, image_height=2), -1.4
        )
        for name in ("front", "rear")
    )
    bgr = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
    scene = live.scene(
        "run", camera_images=[CameraImage("REAR", bgr, age_ns=50_000_000)]
    )
    assert scene is not None
    rows = scene.cameras.rows
    assert len(rows) == len(scene.frame_indices.data) // 8
    assert [row.HasField("value") for row in rows] == [False] * (len(rows) - 1) + [True]
    front, rear = rows[-1].value.cameras
    assert (front.name, rear.name) == ("FRONT", "REAR")
    assert not front.HasField("image") and front.HasField("intrinsics")
    np.testing.assert_array_equal(_numeric(rear.image), bgr[:, :, ::-1])
    # Rendered a tick before the current one, 0.2 s into the run.
    assert rear.timestamp_ns == 150_000_000
    # A drive on which no camera has a new image has none.
    scene = live.scene("run")
    assert scene is not None and not scene.HasField("cameras")


def test_the_goal_is_at_the_egos_elevation_on_an_elevated_road() -> None:
    """A planar goal (the far end of the road ahead) is put where the ego's
    road is, not at z 0 metres below it (#2695)."""
    scene = _run(ticks=5, z=10.5).scene("run", goal_pose=(10.0, 20.0, 0.0))
    assert scene is not None
    ego_z = _numeric(scene.ego.poses_3d)[:, 2, 3]
    assert ego_z[-1] == pytest.approx(10.5, abs=0.5)
    goals = _numeric(scene.goal_poses_3d)
    np.testing.assert_allclose(goals[:, 2, 3], ego_z[-1], atol=1e-12)
    # Moved into the ego's frame, the goal is level with it.
    in_ego = np.linalg.inv(_numeric(scene.ego.poses_3d)[-1]) @ goals[-1]
    assert in_ego[2, 3] == pytest.approx(0.0, abs=1e-9)


def test_a_goal_with_its_own_elevation_keeps_it() -> None:
    """A goal on a lanelet (``(x, y, yaw, z)``, the scenario's) is at that
    lanelet's elevation, whatever the ego's."""
    scene = _run(ticks=5, z=10.5).scene("run", goal_pose=(10.0, 20.0, 0.0, 14.25))
    assert scene is not None
    np.testing.assert_allclose(
        _numeric(scene.goal_poses_3d)[:, :3, 3], [[10.0, 20.0, 14.25]] * 3
    )


def test_the_goal_takes_the_latest_row_the_ego_is_on() -> None:
    """With the ego unavailable on the current row, the goal is at its
    elevation on the latest row it is on, not at the masked row's zero."""
    from autoware_carla_scenario.t4_scene.live import _ego_z

    ego = pb.EgoSequence()
    poses = np.tile(np.eye(4), (3, 1, 1))
    poses[:, 2, 3] = (3.0, 4.0, 0.0)
    ego.poses_3d.CopyFrom(_array(poses, "f8"))
    ego.available.CopyFrom(_array([True, True, False], "?"))
    assert _ego_z(ego) == 4.0
    ego.available.CopyFrom(_array([False] * 3, "?"))
    assert _ego_z(ego) == 0.0
    assert _ego_z(pb.EgoSequence()) == 0.0


def _drives(
    policy_timestep_s: float, ticks: int, history_rows: int = 3
) -> list[tuple[int, float, pb.T4Scene]]:
    """Each drive's frame, x and scene, the ego driving +x at 10 m/s with a
    policy stepping every *policy_timestep_s*, as ``CarlaDriverEntity`` does:
    every tick recorded, a scene on each policy step with the sweep taken on
    that tick."""
    world = _World()
    live = LiveT4Scene(history_rows)
    live.start(world)
    interval_us = int(round(policy_timestep_s * 1e6))
    sim_time_us = 0
    last_policy_us: int | None = None
    drives = []
    for tick in range(ticks):
        world.frame = 100 + tick
        x = 0.5 * tick
        world.snapshot = [_ActorSnapshot(1, x, 10.0)]
        sim_time_us += 50_000
        live.record(
            world,
            0.05 * tick,
            EgoExtras(
                acceleration_rig=np.array([1.0, 0.0]),
                angular_velocity=np.array([0.0, 0.0, 0.1]),
            ),
        )
        if last_policy_us is None or sim_time_us - last_policy_us >= interval_us:
            last_policy_us = sim_time_us
            scene = live.scene(
                "run",
                lidar_points=np.zeros((1, 4), dtype=np.float32),
                lidar_age_ns=0,
            )
            assert scene is not None
            drives.append((world.frame, x, scene))
    return drives


@pytest.mark.parametrize("policy_timestep_s", [0.05, 0.15, 0.25])
def test_a_drive_off_the_grid_is_the_current_row(policy_timestep_s: float) -> None:
    drives = _drives(policy_timestep_s, ticks=20)
    assert any((frame - 100) % 2 for frame, _, _ in drives)
    for frame, x, scene in drives:
        frames = list(_numeric(scene.frame_indices))
        stamps = list(_numeric(scene.timestamps_ns))
        assert frames[-1] == frame
        assert scene.current_index == len(frames) - 1
        assert frames == list(range(frame - 2 * (len(frames) - 1), frame + 1, 2))
        now_ns = (frame - 100) * 50_000_000
        assert stamps[-1] == now_ns
        assert list(_numeric(scene.ego.odometry_timestamps_ns)) == stamps
        assert list(_numeric(scene.ego.acceleration_timestamps_ns)) == stamps
        # Drives in this fixture lack tire steering, despite having acceleration.
        assert np.frombuffer(
            scene.ego.tire_steering_timestamps_ns.mask, dtype="?"
        ).all()
        # The ego's state is the drive's tick's, not one 50 ms old.
        assert _planar_x(scene.ego)[-1] == pytest.approx(x, abs=1e-6)
        assert list(_numeric(scene.ego.available)) == [True] * len(frames)
        assert not np.frombuffer(scene.ego.accelerations_3d.mask, dtype="?").any()
        # The sweep taken on the drive's tick is on its row, at its time.
        assert [row.HasField("value") for row in scene.lidar.rows] == [False] * (
            len(frames) - 1
        ) + [True]
        assert scene.lidar.rows[-1].value.timestamp_ns == now_ns


def test_the_issue_repro_a_drive_on_frame_103() -> None:
    drives = {frame: scene for frame, _, scene in _drives(0.15, ticks=4)}
    scene = drives[103]
    # Not [100, 102] with the sweep stamped 100 ms on a row 50 ms old.
    assert list(_numeric(scene.frame_indices)) == [101, 103]
    assert list(_numeric(scene.timestamps_ns)) == [50_000_000, 150_000_000]
    assert scene.lidar.rows[-1].value.timestamp_ns == 150_000_000


def test_a_policy_on_the_grid_keeps_the_grid() -> None:
    for frame, _, scene in _drives(0.1, ticks=20):
        assert (frame - 100) % 2 == 0
        frames = list(_numeric(scene.frame_indices))
        assert frames[-1] == frame
        assert all((f - 100) % 2 == 0 for f in frames)
        assert scene.lidar.rows[-1].value.timestamp_ns == (frame - 100) * 50_000_000


def _with_a_car(history_rows: int = 3) -> tuple[_World, LiveT4Scene, _Log]:
    """A run with a second car, and the log the offline converter would
    read of the same records: only the ticks on its 0.1 s grid."""
    world = _World()
    world.actors[2] = _Actor(2, "vehicle.audi.tt")
    live = LiveT4Scene(history_rows)
    live.start(world)
    grid = _Log(step_frames=2)
    feed = live._log.feed

    def both(record: Mapping[str, Any]) -> None:
        feed(record)
        grid.feed(record)

    live._log.feed = both  # type: ignore[method-assign]
    return world, live, grid


def _tick(world: _World, live: LiveT4Scene, tick: int) -> None:
    world.frame = 100 + tick
    world.snapshot = [
        _ActorSnapshot(1, 0.5 * tick, 10.0),
        _ActorSnapshot(2, 20.0 + 0.25 * tick, 5.0),
    ]
    live.record(world, 0.05 * tick)


def test_a_drive_off_the_grid_has_the_road_users_of_its_rows() -> None:
    world, live, _ = _with_a_car()
    for tick in range(10):
        _tick(world, live, tick)
    scene = live.scene("run")
    assert scene is not None
    assert list(_numeric(scene.frame_indices)) == [105, 107, 109]
    annotations = scene.annotations
    assert list(_numeric(annotations.available)) == [True, True, True]
    assert list(_numeric(annotations.box_offsets)) == [0, 1, 2, 3]
    boxes = annotations.values.boxes
    assert [v.value for v in boxes.track_ids.values] == ["2", "2", "2"]
    # Where the car was on each (off-grid) tick: CARLA's x is the map's x.
    np.testing.assert_allclose(
        _numeric(boxes.positions)[:, 0],
        [20.0 + 0.25 * tick for tick in (5, 7, 9)],
        atol=1e-6,
    )


def test_a_drive_on_the_grid_is_what_the_log_converts_to() -> None:
    world, live, grid = _with_a_car(history_rows=4)
    for tick in range(15):
        _tick(world, live, tick)
        if tick % 2:
            continue
        scene = live.scene("run")
        assert scene is not None
        frames = live.frames()
        converted = log_to_scene(grid, frames, len(frames) - 1, "run", None)
        for field in ("timestamps_ns", "frame_indices", "annotations"):
            assert getattr(scene, field) == getattr(converted, field), field
        assert scene.ego.poses_3d == converted.ego.poses_3d
        assert scene.ego.available == converted.ego.available


def test_live_and_exported_scenes_use_the_recorded_physics_tick(tmp_path: Path) -> None:
    world = _World()
    live = LiveT4Scene(3, tick_s=0.01)
    live.start(world)
    recorder = TrajectoryRecorder(
        tmp_path / "run.trajectory.jsonl", fixed_delta_seconds=0.01
    )
    recorder.start(world)
    for tick in range(21):
        world.frame = 100 + tick
        world.snapshot = [_ActorSnapshot(1, 0.1 * tick, 10.0)]
        live.record(world, 0.01 * tick)
        recorder.record(world, 0.01 * tick)
    recorder.close()
    scene = live.scene("run")
    assert scene is not None
    offline = trajectory_log_to_t4_scene(recorder.path, with_map=False).scene
    assert list(_numeric(scene.timestamps_ns)) == [0, 100_000_000, 200_000_000]
    assert scene.timestamps_ns == offline.timestamps_ns
    assert list(_numeric(offline.frame_indices)) == [100, 110, 120]


def _runners_order(
    tmp_path: Path, ticks: int, first_drive: int, history_rows: int = 4
) -> tuple[dict[int, pb.T4Scene], pb.T4Scene]:
    """A run in the runner's order: its trajectory log records the clock's
    start frame (100) before the loop, and the ego -- the live scene -- is
    first told of the tick after it, each at the clock's reading.  A policy
    on the default 0.1 s step drives every 2 ticks from *first_drive*.
    Each drive's scene by frame, and the scene exported from the log."""
    from autoware_carla_scenario.t4_scene.convert import trajectory_log_to_t4_scene
    from autoware_carla_scenario.trajectory_recorder import TrajectoryRecorder

    world = _World()
    world.actors[2] = _Actor(2, "vehicle.audi.tt")
    path = tmp_path / "run.trajectory.jsonl"
    trajectory = TrajectoryRecorder(path)
    trajectory.start(world)
    live = LiveT4Scene(history_rows)
    live.start(world)
    drives: dict[int, pb.T4Scene] = {}
    for tick in range(ticks):
        world.frame = 100 + tick
        world.snapshot = [
            _ActorSnapshot(1, 0.5 * tick, 10.0),
            _ActorSnapshot(2, 20.0 + 0.25 * tick, 5.0),
        ]
        elapsed = 0.05 * tick
        trajectory.record(world, elapsed)
        if tick == 0:
            continue  # recorded before the loop: no ego tick on it
        live.record(world, elapsed)
        if world.frame >= first_drive and (world.frame - first_drive) % 2 == 0:
            scene = live.scene("run", lidar_points=np.zeros((1, 4), dtype=np.float32))
            assert scene is not None
            drives[world.frame] = scene
    trajectory.close()
    exported = trajectory_log_to_t4_scene(path, with_map=False).scene
    return drives, exported


def test_a_frame_has_the_runs_time_in_the_runners_order(tmp_path: Path) -> None:
    """The live scene starts a tick after the run's log, as the runner feeds
    it: a frame still has the time the log and its export give it, not one
    a tick earlier (#3537)."""
    drives, exported = _runners_order(tmp_path, ticks=11, first_drive=101)
    export_times = dict(
        zip(_numeric(exported.frame_indices), _numeric(exported.timestamps_ns))
    )
    assert export_times[100] == 0 and export_times[108] == 400_000_000
    assert sorted(drives) == [101, 103, 105, 107, 109]
    for frame, scene in drives.items():
        frames = list(_numeric(scene.frame_indices))
        stamps = list(_numeric(scene.timestamps_ns))
        assert frames[-1] == frame
        assert stamps == [(f - 100) * 50_000_000 for f in frames]
        assert list(_numeric(scene.ego.odometry_timestamps_ns)) == stamps
        assert scene.lidar.rows[-1].value.timestamp_ns == stamps[-1]
    # The rows go back to the first tick the ego was told of, not before.
    assert list(_numeric(drives[103].frame_indices)) == [101, 103]


def test_a_drive_on_the_runs_grid_has_the_exported_rows(tmp_path: Path) -> None:
    """With the drives a whole 0.1 s into the run, the live rows are the
    exported scene's, at its times, though the live scene has no row on the
    run's first frame."""
    drives, exported = _runners_order(tmp_path, ticks=11, first_drive=102)
    export_frames = list(_numeric(exported.frame_indices))
    export_times = list(_numeric(exported.timestamps_ns))
    for frame, scene in drives.items():
        frames = list(_numeric(scene.frame_indices))
        assert frames[-1] == frame
        assert set(frames) <= set(export_frames)
        start = export_frames.index(frames[0])
        assert (
            list(_numeric(scene.timestamps_ns))
            == export_times[start : start + len(frames)]
        )
    assert list(_numeric(drives[108].frame_indices)) == [102, 104, 106, 108]


def test_a_run_ups_rows_are_before_the_runs_first_tick() -> None:
    """A run-up's ticks, before the clock starts, are all told time 0: their
    scenes count from the first tick, one clock, so a frame keeps its time
    from scene to scene.  Once the clock starts, the scenes move to it, once:
    a frame's time is the run's clock's, the run-up's rows before 0, the
    ticks between (the runner's own, the ego not told of them) without a row."""
    world = _World()
    live = LiveT4Scene(history_rows=31)
    live.start(world)

    def tick(frame: int, elapsed: float) -> dict[int, int]:
        world.frame = frame
        world.snapshot = [_ActorSnapshot(1, 0.5 * (frame - 90), 10.0)]
        live.record(world, elapsed)
        scene = live.scene("run")
        assert scene is not None
        return dict(
            zip(
                _numeric(scene.frame_indices).tolist(),
                _numeric(scene.timestamps_ns).tolist(),
            )
        )

    seen: dict[int, int] = {}
    for frame in range(90, 95):  # the run-up; float noise is not the clock
        times = tick(frame, 1e-9 if frame == 92 else 0.0)
        assert times == {f: (f - 90) * 50_000_000 for f in times}
        # The same frame, the same time, in every run-up scene.
        assert all(seen.get(f, t) == t for f, t in times.items())
        seen.update(times)
    for frame in range(101, 106):  # the clock started on frame 100
        times = tick(frame, 0.05 * (frame - 100))
        assert times == {f: (f - 100) * 50_000_000 for f in times}
    assert list(times) == list(range(91, 106, 2))
    scene = live.scene("run")
    assert scene is not None
    assert list(_numeric(scene.ego.available)) == [f <= 94 or f >= 101 for f in times]


def test_a_long_run_keeps_a_bounded_window() -> None:
    live = _run(ticks=500, history_rows=31)
    # A full history back from the last tick, every tick of it.
    assert sorted(live._log.rows) == list(range(539, 600))
    assert sorted(live._extras) == list(range(539, 600))
    assert live.frames() == list(range(539, 600, 2))


def test_t4_points_scale_the_intensity_and_zero_the_fifth_column() -> None:
    out = _t4_points(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32))
    assert out.shape == (1, 5) and out[0, 3] == 255.0 and out[0, 4] == 0.0


def test_t4_points_scale_as_the_t4_datasets_sweeps() -> None:
    from autoware_carla_scenario.t4_settings import t4_lidar_points

    points = np.array([[1.0, 2.0, 3.0, 0.3], [4.0, 5.0, 6.0, 0.7]], dtype=np.float32)
    np.testing.assert_array_equal(_t4_points(points)[:, :4], t4_lidar_points(points))


def test_a_stopped_recorder_stops_the_scenes_and_freezes_nothing_more(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Once the recorder fails (and closes), a tick no longer overwrites the
    frozen last row's extras, and no scene shows that history as now: the
    scene is None, as before the first tick, said once (#2237)."""
    live = _run(ticks=5)
    frozen = dict(live._extras)
    assert live.scene("run") is not None and not live.stopped
    world = _World()
    world.get_snapshot = MagicMock(side_effect=RuntimeError("gone"))  # type: ignore[method-assign]
    late = EgoExtras(
        acceleration_rig=np.array([9.0, 9.0]),
        angular_velocity=np.array([0.0, 0.0, 9.0]),
    )
    with caplog.at_level("WARNING"):
        for tick in range(5, 8):
            live.record(world, 0.05 * tick, late)
    assert live.stopped
    assert live._extras == frozen
    assert live.scene("run") is None
    assert caplog.text.count("Live T4Scenes stopped") == 1


class _NoLightsWorld(_World):
    """A world whose server times out listing its traffic lights."""

    def get_actors(self, ids: list[int] | None = None):
        if ids is None:
            raise RuntimeError("time-out of 10000ms while waiting for the simulator")
        return super().get_actors(ids)


def test_a_live_recorder_that_cannot_start_never_removes_dev_null(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The live recorder is built on os.devnull and writes nowhere; a failing
    # start removed the file it was built on -- /dev/null, as root for real
    # (#2762).  Path.unlink is spied, never called: nothing is removed here.
    unlinked: list[str] = []

    def spy(self: Path, missing_ok: bool = False) -> None:
        unlinked.append(str(self))

    monkeypatch.setattr(Path, "unlink", spy)
    live = LiveT4Scene(1)
    live.start(_NoLightsWorld())

    assert unlinked == []


# -- the road ahead on the lanelets ---------------------------------------------


def test_a_scene_keeps_the_poses_unrounded() -> None:
    # The log keeps millimetres; a scene keeps what the policy is told.
    world = _World()
    live = LiveT4Scene(1)
    live.start(world)
    world.snapshot = [_ActorSnapshot(1, 0.1234567, 10.0)]
    live.record(world, 0.0)
    scene = live.scene("run")
    assert scene is not None
    # Facing the map's -y, base_link is behind the origin along y, not x.
    assert _planar_x(scene.ego)[-1] == pytest.approx(0.1234567, abs=1e-12)


def _straight(*ids: int) -> RouteGraph:
    """Lanelets *ids*, 10 m each along y = 0 from x = 0, one after another."""
    centres = np.stack(
        [
            _resample(np.array([[10.0 * k, 0.0], [10.0 * k + 10.0, 0.0]]))
            for k in range(len(ids))
        ]
    )
    successors = {a: (b,) for a, b in zip(ids, ids[1:])}
    return RouteGraph(ids, centres, successors, {})


def test_the_route_keeps_the_lanelets_just_passed() -> None:
    graph = _straight(1, 2, 3, 4, 5, 6, 7, 8)
    live = LiveT4Scene(history_rows=1)
    road = np.array([[x, 0.0] for x in np.arange(0.0, 80.0, 2.0)])
    assert live._route_along(graph, road, np.array([1.0, 0.0])) == [
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
    ]  # noqa: SLF001
    ahead = np.array([[x, 0.0] for x in np.arange(61.0, 80.0, 2.0)])
    assert live._route_along(graph, ahead, np.array([61.0, 0.0])) == [3, 4, 5, 6, 7, 8]  # noqa: SLF001


_OSM = Path(__file__).resolve().parents[3] / "data" / "nishishinjuku.osm"


def test_a_map_set_s_lanelet2_is_read_in_its_local_frame() -> None:
    """The resource, the lanes and the route graph all in the frame of the
    file's ``local_x``/``local_y`` tags, not a projection of its lat/lon
    (#2573)."""
    import xml.etree.ElementTree as ET

    tags = [
        (float(x.attrib["v"]), float(y.attrib["v"]))
        for node in ET.parse(_OSM).getroot().iter("node")
        if (x := node.find("tag[@k='local_x']")) is not None
        and (y := node.find("tag[@k='local_y']")) is not None
    ]
    low, high = np.min(tags, axis=0), np.max(tags, axis=0)

    live = _run(2)
    live.use_map(_OSM)
    loaded = live._loaded_map()  # noqa: SLF001
    assert loaded is not None and loaded.route is not None
    assert live.map_resource is loaded.resource

    def inside(points: np.ndarray) -> bool:
        return bool(np.all((points >= low - 1.0) & (points <= high + 1.0)))

    resource = ET.fromstring(loaded.resource.data)
    resource_xy = np.array(
        [
            (
                float(node.find("tag[@k='local_x']").attrib["v"]),  # type: ignore[union-attr]
                float(node.find("tag[@k='local_y']").attrib["v"]),  # type: ignore[union-attr]
            )
            for node in resource.iter("node")
        ]
    )
    assert inside(resource_xy)
    assert inside(np.concatenate(loaded.binding.lanes.outlines))
    assert inside(loaded.route._centres.reshape(-1, 2))  # noqa: SLF001
    # The resource keeps each node where its tags put it.
    assert np.allclose(np.sort(resource_xy, axis=0), np.sort(tags, axis=0))


@pytest.mark.parametrize("relocation", ["same", "reencoded", "missing"])
def test_recording_starts_between_planning_and_control_decisions(
    tmp_path: Path, relocation: str, caplog: pytest.LogCaptureFixture
) -> None:
    """Keep the plan held at startup once and replay the policy's local map."""
    from t4scene import PlanningOutput

    from autoware_carla_scenario.t4_scene.decisions import DriverSample, scene_anchor_ns

    world = _World()
    live = LiveT4Scene(3)
    live.start(world)
    live.use_map(_OSM)
    ego = MagicMock()
    recorder = TrajectoryRecorder(tmp_path / "run.trajectory.jsonl")
    held = None
    for tick in range(4):
        world.frame = 100 + tick
        world.snapshot = [_ActorSnapshot(1, 0.5 * tick, 10.0)]
        live.record(world, tick * 0.05)
        scene = live.scene("driver")
        assert scene is not None
        if tick == 0:
            plan = PlanningOutput(
                scene_anchor_ns(scene), 100_000_000, np.ones((1, 3, 3))
            )
            held = DriverSample(
                scene, plan.to_proto().SerializeToString(), live.local_map
            )
            continue
        ego.driver_samples.return_value = (
            held,
            DriverSample(scene, b"", live.local_map),
        )
        if tick == 1:
            recorder.start(world)
        recorder.record(world, (tick - 1) * 0.05)
        recorder.record_driver_scene(ego)
        recorder.record_driver_scene(ego)
    recorder.close()
    assert scene is not None and scene.map.sha256
    if relocation == "missing":
        assert live.local_map is not None
        recorder.path.write_text(
            recorder.path.read_text().replace(
                str(live.local_map), str(tmp_path / "missing.osm")
            )
        )
    elif relocation == "reencoded":
        recorder.path.write_text(
            recorder.path.read_text().replace(scene.map.sha256, "f" * 64)
        )
    result = trajectory_log_to_t4_scene(recorder.path)
    if relocation == "missing":
        assert not result.scene.HasField("map")
        assert "without a map" in caplog.text
    else:
        assert result.scene.map.sha256 == scene.map.sha256
        if relocation == "reencoded":
            assert caplog.text.count("map encodings differ") == 1
    assert result.planning_outputs is not None
    assert [p.timestamp_ns for p in result.planning_outputs.outputs] == [0]
    assert recorder.path.read_text().count('"driver_scene"') == 4
    assert list(_numeric(result.scene.timestamps_ns)) == [50_000_000, 150_000_000]
