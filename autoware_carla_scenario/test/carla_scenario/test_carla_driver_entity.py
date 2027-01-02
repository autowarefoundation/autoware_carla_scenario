"""Unit tests for the ego entity driven by an external policy.

The CARLA world and the ego actor are mocked, and the driver client is replaced by a
recording fake, so the whole driver loop is exercised without a simulator or a policy
server.
"""

from __future__ import annotations

import logging
import math
from concurrent import futures
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Optional, Sequence, Tuple
from unittest.mock import MagicMock

import grpc
import numpy as np
import pytest
from carla_driver_interface.driver import (
    BaseDriver,
    DriveContext,
    DriveResult,
    TurnIndicator,
)
from carla_driver_interface.protocol import (
    add_CarlaVehicleServiceServicer_to_server,
    add_EgodriverServiceServicer_to_server,
    carla_driver_pb2,
)
from carla_driver_interface.server import serving
from carla_driver_interface.service import EgodriverServicer
from t4scene import ControlOutput

from autoware_carla_scenario.autoware_bridge import (
    AutowareBridgeConfig,
    BridgePose,
    FakeAutowareBridge,
)
from autoware_carla_scenario.driver.base import (
    BaseEgoDriverClient,
    DriveOutcome,
    DriverCameraConfig,
    DriverClientConfig,
    EgoObservation,
)
from autoware_carla_scenario.driver.geometry import Pose, Trajectory
from autoware_carla_scenario.ego_plan import PlanMarkers
from autoware_carla_scenario.entity.carla_driver_entity import CarlaDriverEntity
from autoware_carla_scenario.t4 import withdraw_driver_sensors
from autoware_carla_scenario.utils.powertrain import ChaosPowertrain

from ._vehicle_physics import mkz_physics


@pytest.fixture(autouse=True)
def _withdraw_driver_sensors():
    """Most tests here start an entity and never end it; its offer of sensors to
    a T4 dataset is process-global and must not reach another test's recording."""
    yield
    withdraw_driver_sensors()


_TICK_S = 0.05


class _FakeDriverClient(BaseEgoDriverClient):
    """Records every call and answers ``drive`` with a straight-ahead plan."""

    def __init__(
        self,
        config: DriverClientConfig,
        *,
        terminate_after: Optional[int] = None,
        turn_indicators: Sequence[int] = (),
        control_outputs: Sequence[Optional[ControlOutput]] = (),
    ) -> None:
        super().__init__(config)
        self.started: List[Tuple[str, str]] = []
        self.routes: List[np.ndarray] = []
        self.images: List[Tuple[str, bytes]] = []
        #: Each image's ``(logical_id, frame_start_us, frame_end_us)``.
        self.image_stamps: List[Tuple[str, int, int]] = []
        self.egomotion: List[List[EgoObservation]] = []
        self.ground_truths: List[Tuple[int, Trajectory]] = []
        self.drives: List[Tuple[int, int]] = []
        self.renderer_payloads: List[bytes] = []
        self.closed = 0
        #: The rear-axle offset each start_session was given.
        self.rear_axle_offsets: List[float] = []
        #: The ego box each start_session was given.
        self.boxes: List[object] = []
        #: The ego blueprint lent for each session (``lend_vehicle_type``).
        self.vehicle_types: List[Tuple[str, str]] = []
        #: The session timing lent (``lend_session_timing``).
        self.timings: List[Tuple[str, float, float]] = []
        #: The actor range lent (``lend_actor_range``).
        self.actor_ranges: List[Tuple[str, float]] = []
        #: The ego steering each start_session was given.
        self.steerings: List[object] = []
        self._terminate_after = terminate_after
        #: The turn indicator each drive answers, in order; then none.
        self._turn_indicators = list(turn_indicators)
        self._control_outputs = list(control_outputs)

    def lend_vehicle_type(self, session_uuid: str, vehicle_type: str) -> None:
        self.vehicle_types.append((session_uuid, vehicle_type))

    def lend_session_timing(
        self, session_uuid: str, replan_period_s: float, tick_s: float
    ) -> None:
        self.timings.append((session_uuid, replan_period_s, tick_s))

    def lend_actor_range(self, session_uuid: str, range_m: float) -> None:
        self.actor_ranges.append((session_uuid, range_m))

    def start_session(
        self,
        session_uuid: str,
        scene_id: str,
        *,
        rear_axle_offset_m: float = 0.0,
        box=None,  # noqa: ANN001
        steering=None,  # noqa: ANN001
    ) -> None:
        self.started.append((session_uuid, scene_id))
        self.steerings.append(steering)
        self.rear_axle_offsets.append(rear_axle_offset_m)
        self.boxes.append(box)

    def submit_route(self, timestamp_us: int, waypoints_in_rig) -> None:
        self.routes.append(np.asarray(waypoints_in_rig))

    def submit_image_observation(
        self,
        logical_id: str,
        frame_start_us: int,
        frame_end_us: int,
        image_bytes: bytes,
    ) -> None:
        self.images.append((logical_id, image_bytes))
        self.image_stamps.append((logical_id, frame_start_us, frame_end_us))

    def submit_egomotion_observation(
        self, observations: Sequence[EgoObservation]
    ) -> None:
        self.egomotion.append(list(observations))

    def submit_recording_ground_truth(
        self, timestamp_us: int, trajectory_in_rig: Trajectory
    ) -> None:
        self.ground_truths.append((timestamp_us, trajectory_in_rig))

    def drive(
        self,
        time_now_us: int,
        time_query_us: int,
        renderer_data: bytes = b"",
    ) -> DriveOutcome:
        self.drives.append((time_now_us, time_query_us))
        self.renderer_payloads.append(renderer_data)
        plan = Trajectory.empty()
        for index in range(1, 5):
            plan.append(
                time_now_us + index * 100_000,
                Pose.from_xyz_yaw(index * 0.8, 0.0, 0.0, 0.0),
            )
        terminate = (
            self._terminate_after is not None
            and len(self.drives) >= self._terminate_after
        )
        step = len(self.drives) - 1
        return DriveOutcome(
            trajectory=plan,
            terminate_session=terminate,
            turn_indicator=(
                self._turn_indicators[step] if step < len(self._turn_indicators) else 0
            ),
            control_output=(
                self._control_outputs[step]
                if step < len(self._control_outputs)
                else None
            ),
        )

    def close_session(self) -> None:
        self.closed += 1


class _EmptyActors(list):
    """Stands in for CARLA's ActorList when the world holds only the ego."""

    def filter(self, pattern: str) -> List[MagicMock]:
        return []


def _actor(x: float = 0.0, y: float = 0.0, yaw_deg: float = 0.0) -> MagicMock:
    """Return a mock CARLA vehicle actor with usable kinematics."""
    actor = MagicMock()
    actor.get_transform.return_value = SimpleNamespace(
        location=SimpleNamespace(x=x, y=y, z=0.0),
        rotation=SimpleNamespace(roll=0.0, pitch=0.0, yaw=yaw_deg),
    )
    actor.get_location.return_value = SimpleNamespace(x=x, y=y, z=0.0)
    actor.get_velocity.return_value = SimpleNamespace(x=0.0, y=0.0, z=0.0)
    actor.get_acceleration.return_value = SimpleNamespace(x=0.0, y=0.0, z=0.0)
    actor.get_angular_velocity.return_value = SimpleNamespace(x=0.0, y=0.0, z=0.0)
    actor.get_physics_control.return_value = mkz_physics()
    actor.get_control.return_value = SimpleNamespace(gear=1)
    return actor


def _world_with_route() -> MagicMock:
    """Return a mock world whose road graph walks straight along +x."""
    world = MagicMock()

    def _waypoint_at(distance: float) -> MagicMock:
        waypoint = MagicMock()
        waypoint.transform.location = SimpleNamespace(x=distance, y=0.0, z=0.0)
        waypoint.next.side_effect = lambda step: [_waypoint_at(distance + step)]
        return waypoint

    world.get_map.return_value.get_waypoint.return_value = _waypoint_at(0.0)
    world.get_map.return_value.name = "Town10HD_Opt"
    return world


def _entity(
    *,
    cameras: Tuple[DriverCameraConfig, ...] = (),
    terminate_after: Optional[int] = None,
    turn_indicators: Sequence[int] = (),
    control_outputs: Sequence[Optional[ControlOutput]] = (),
    server_backend: str = "carla",
    **config_overrides,
) -> Tuple[CarlaDriverEntity, _FakeDriverClient]:
    """Return an entity wired to a fake client, with the ego actor already 'spawned'."""
    config_overrides.setdefault("send_renderer_data", False)
    # The fake world's OpenDRIVE is no map to write.
    config_overrides.setdefault("map_dir", False)
    config = DriverClientConfig(
        cameras=cameras, rear_axle_offset_m=-1.4, **config_overrides
    )
    client = _FakeDriverClient(
        config,
        terminate_after=terminate_after,
        turn_indicators=turn_indicators,
        control_outputs=control_outputs,
    )
    entity = CarlaDriverEntity(config, client=client, server_backend=server_backend)
    entity._vehicle = _actor()  # noqa: SLF001 - stands in for spawn()
    return entity, client


# ---------------------------------------------------------------------------
# Policy flags
# ---------------------------------------------------------------------------


def test_traffic_manager_is_disabled() -> None:
    """ScenarioRunner reads this flag to skip set_autopilot on the ego."""
    assert CarlaDriverEntity.use_autopilot is False


# ---------------------------------------------------------------------------
# Session start
# ---------------------------------------------------------------------------


def test_the_map_is_fetched_once() -> None:
    """CARLA rebuilds the map on every get_map() call; the walk must not pay that."""
    entity, _ = _entity(policy_timestep_s=0.05)
    world = _world_with_route()
    entity.on_scenario_start(world)
    for tick in range(4):
        entity.on_tick(world, tick * _TICK_S)

    assert world.get_map.call_count == 1


def test_the_route_rolls_forward_with_the_ego() -> None:
    """Re-sending the route each policy step keeps the horizon ahead of the vehicle."""
    entity, client = _entity(policy_timestep_s=0.05)
    world = _world_with_route()
    entity.on_scenario_start(world)

    for tick in range(3):
        entity.on_tick(world, tick * _TICK_S)

    # One at session start plus one per policy step.
    assert len(client.routes) == 4


def test_start_opens_a_session_and_sends_a_route() -> None:
    entity, client = _entity()
    world = _world_with_route()

    entity.on_scenario_start(world)

    assert len(client.started) == 1
    session_uuid, scene_id = client.started[0]
    assert session_uuid
    assert scene_id == "Town10HD_Opt"
    # The cameras are declared in the rig, off the rear axle the entity found.
    assert client.rear_axle_offsets == [pytest.approx(-1.4)]
    # The ego's blueprint is lent for the session before it opens.
    assert [uuid for uuid, _ in client.vehicle_types] == [session_uuid]
    assert all(isinstance(kind, str) for _, kind in client.vehicle_types)
    # And its timing: the policy's period and the simulation's tick.
    config = entity._config
    assert client.timings == [
        (
            session_uuid,
            pytest.approx(config.planning_timestep_s or config.policy_timestep_s),
            pytest.approx(config.simulation_timestep_s),
        )
    ]

    assert len(client.routes) == 1
    route = client.routes[0]
    assert route.shape[1] == 3
    # Waypoints are in the rig frame, so they start just ahead of the rear-axle origin.
    assert route[0][0] == pytest.approx(1.4, abs=1e-6)
    assert np.allclose(route[:, 1], 0.0, atol=1e-6)


def test_the_actor_range_is_lent_before_the_session_opens() -> None:
    """How far ahead road users are reported (``actor_range_m``) is lent
    for the session, as its timing is (#3721); a run that sends the policy
    no report of the world lends none."""
    entity, client = _entity(
        send_renderer_data=True, policy_timestep_s=0.05, actor_horizon_m=180.0
    )
    world = _world_with_route()
    world.get_actors.return_value = _EmptyActors()
    world.get_snapshot.return_value.frame = 1
    world.get_weather.return_value = SimpleNamespace(cloudiness=0.0)
    entity.on_scenario_start(world)
    session_uuid, _ = client.started[0]
    assert client.actor_ranges == [(session_uuid, 180.0)]

    entity, client = _entity()
    entity.on_scenario_start(_world_with_route())
    assert client.started and client.actor_ranges == []


def test_ground_truth_reaches_the_policy() -> None:
    """The payload carries traffic lights and other vehicles; the contract does not."""
    entity, client = _entity(send_renderer_data=True, policy_timestep_s=0.05)
    world = _world_with_route()
    world.get_actors.return_value = _EmptyActors()
    world.get_snapshot.return_value.frame = 1
    world.get_weather.return_value = SimpleNamespace(cloudiness=0.0)

    entity.on_scenario_start(world)
    entity.on_tick(world, 0.0)

    assert client.renderer_payloads
    payload = carla_driver_pb2.CarlaRendererData()
    payload.ParseFromString(client.renderer_payloads[0])
    assert payload.snapshot_timestamp_us == 50_000
    assert payload.map_name == "Town10HD_Opt"


def test_the_end_of_a_run_forgets_where_walkers_stood() -> None:
    """#1252: walkers' velocities are measured between policy steps; none is
    measured across runs."""
    entity, client = _entity(send_renderer_data=True, policy_timestep_s=0.05)
    world = _world_with_route()
    world.get_actors.return_value = _EmptyActors()
    world.get_snapshot.return_value.frame = 1
    world.get_weather.return_value = SimpleNamespace(cloudiness=0.0)
    entity.on_scenario_start(world)
    renderer = entity._renderer
    assert renderer is not None
    entity.on_tick(world, 0.0)
    assert renderer._walkers._placed == {} and renderer._walker_ids == set()
    renderer._walkers._placed[9] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False)
    renderer._walker_ids.add(9)

    entity.on_scenario_end(world)

    assert entity._renderer is None
    assert renderer._walkers._placed == {} and renderer._walker_ids == set()


def test_ground_truth_can_be_switched_off() -> None:
    """Off is indistinguishable from 'nothing to report' on the policy side."""
    entity, client = _entity(send_renderer_data=False, policy_timestep_s=0.05)
    world = _world_with_route()
    entity.on_scenario_start(world)
    entity.on_tick(world, 0.0)

    assert client.renderer_payloads == [b""]


def test_start_before_spawn_raises() -> None:
    config = DriverClientConfig(cameras=())
    entity = CarlaDriverEntity(config, client=_FakeDriverClient(config))
    with pytest.raises(RuntimeError, match="before spawn"):
        entity.on_scenario_start(_world_with_route())


def test_a_session_that_fails_to_start_leaves_no_sensors_on_offer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autoware_carla_scenario import t4

    entity, client = _entity()

    def _refuse(
        session_uuid: str,
        scene_id: str,
        *,
        rear_axle_offset_m: float = 0.0,
        box=None,  # noqa: ANN001
        steering=None,  # noqa: ANN001
    ) -> None:
        raise ConnectionError("policy unreachable")

    monkeypatch.setattr(client, "start_session", _refuse)
    with pytest.raises(ConnectionError, match="policy unreachable"):
        entity.on_scenario_start(_world_with_route())

    assert t4._driver_rear_axle is None


def test_cameras_are_attached_and_streamed(monkeypatch: pytest.MonkeyPatch) -> None:
    from autoware_carla_scenario.sensor.carla_camera import CarlaCameraSensor

    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    monkeypatch.setattr(CarlaCameraSensor, "latest_image", lambda self, at: (at, frame))

    entity, client = _entity(cameras=(DriverCameraConfig(logical_id="front"),))
    world = _world_with_route()

    entity.on_scenario_start(world)
    assert world.spawn_actor.call_count == 1

    entity.on_tick(world, 0.0)
    assert [logical_id for logical_id, _ in client.images] == ["front"]
    # The frame is JPEG encoded on the way out.
    assert client.images[0][1].startswith(b"\xff\xd8")


def test_a_lens_camera_is_mounted_without_a_pinhole() -> None:
    """An F-theta lens's frames are no pinhole of its ``fov``: its mount, for
    Rerun, says so, and a pinhole camera's keeps its pinhole."""
    from ._ftheta_lens import COSMOS3_FRONT_WIDE

    config = DriverClientConfig.from_mapping(
        {
            "cameras": [
                {
                    "logical_id": "wide",
                    "image_width": 832,
                    "image_height": 480,
                    "lens": COSMOS3_FRONT_WIDE,
                },
                {"logical_id": "front"},
            ]
        }
    )
    entity, _ = _entity(cameras=config.cameras)
    entity._attach_cameras(MagicMock(), MagicMock())  # noqa: SLF001
    mounts = entity._camera_mounts  # noqa: SLF001
    assert not mounts["wide"].pinhole
    assert mounts["front"].pinhole


def test_a_camera_with_no_frame_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    from autoware_carla_scenario.sensor.carla_camera import CarlaCameraSensor

    monkeypatch.setattr(CarlaCameraSensor, "latest_image", lambda self, at: None)

    entity, client = _entity(cameras=(DriverCameraConfig(logical_id="front"),))
    world = _world_with_route()
    entity.on_scenario_start(world)
    entity.on_tick(world, 0.0)

    assert client.images == []
    # The policy is still asked to plan.
    assert len(client.drives) == 1


class _FakeDataset:
    """What a T4 recording is fed, by frame."""

    def __init__(self) -> None:
        #: ``(fed on, rendered on, logical_id)`` per frame.
        self.cameras: List[Tuple[int, int, str]] = []

    def feed_camera_jpeg(
        self, frame: int, logical_id: str, jpeg: bytes, *, taken_on: int
    ) -> None:
        self.cameras.append((frame, taken_on, logical_id))


class _FakeRecorder:
    """What a Rerun recording is handed, by frame."""

    records_cameras = True

    def __init__(self) -> None:
        self.cameras: List[Tuple[str, int]] = []

    def log_camera_frame(
        self, camera_id: str, frame: int, jpeg: bytes, mount: object
    ) -> bool:
        self.cameras.append((camera_id, frame))
        return True


def _run_camera(
    monkeypatch: pytest.MonkeyPatch,
    render_ticks: Sequence[int],
    fps: float = 10.0,
    ticks: int = 8,
) -> Tuple[_FakeDriverClient, _FakeDataset, _FakeRecorder, dict]:
    """A camera at *fps* under the 10 Hz policy (steps on ticks 1, 3, 5, ...),
    rendering on *render_ticks*; the world's frame is ``100 + tick``.  No step
    may wait for a frame: every one due has come.  Returns
    the client, the dataset, the recording, and the simulation time of each
    tick, by frame."""
    from autoware_carla_scenario.entity import carla_driver_entity
    from autoware_carla_scenario.sensor import carla_camera

    # A frame waited for would fail the test rather than slow it.
    monkeypatch.setattr(carla_camera, "_FRAME_TIMEOUT", 0.0)

    dataset, recorder = _FakeDataset(), _FakeRecorder()
    monkeypatch.setattr(carla_driver_entity, "active_recording", lambda: dataset)
    monkeypatch.setattr(carla_driver_entity, "active_recorder", lambda: recorder)
    entity, client = _entity(
        cameras=(DriverCameraConfig(logical_id="front", fps=fps),),
        policy_timestep_s=0.1,
    )
    world = _world_with_route()
    entity.on_scenario_start(world)
    ((_, camera),) = entity._cameras
    sim_time_us = {}
    for tick in range(1, ticks + 1):
        frame = 100 + tick
        world.get_snapshot.return_value.frame = frame
        if tick in render_ticks:
            camera._on_sensor_data(
                SimpleNamespace(frame=frame, width=4, height=2, raw_data=bytes(32))
            )
        entity.on_tick(world, tick * _TICK_S)
        sim_time_us[frame] = entity._sim_time_us
    return client, dataset, recorder, sim_time_us


def test_a_frame_from_an_earlier_tick_carries_that_ticks_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Frames on the other parity of ticks from the policy steps: each one is
    stamped, recorded and fed to the dataset as of the tick it was rendered on
    (#951)."""
    client, dataset, recorder, sim_time_us = _run_camera(
        monkeypatch, render_ticks=(2, 4, 6)
    )
    # Steps on ticks 3, 5, 7 send the frames of ticks 2, 4, 6.
    rendered = [102, 104, 106]
    assert client.image_stamps == [
        ("front", sim_time_us[f], sim_time_us[f]) for f in rendered
    ]
    assert all(
        sim_time_us[f] == sim_time_us[f + 1] - int(_TICK_S * 1e6) for f in rendered
    )
    assert recorder.cameras == [("front", f) for f in rendered]
    assert dataset.cameras == [(f + 1, f, "front") for f in rendered]


def test_a_frame_of_the_steps_own_tick_is_stamped_as_before(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, dataset, recorder, sim_time_us = _run_camera(
        monkeypatch, render_ticks=(1, 3, 5, 7)
    )
    rendered = [101, 103, 105, 107]
    assert client.image_stamps == [
        ("front", sim_time_us[f], sim_time_us[f]) for f in rendered
    ]
    assert recorder.cameras == [("front", f) for f in rendered]
    assert dataset.cameras == [(f, f, "front") for f in rendered]


def test_a_frame_already_sent_is_not_sent_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 5 fps camera under the 10 Hz policy: a new frame every other step,
    and the steps between send nothing rather than the same frame twice."""
    client, _, _, sim_time_us = _run_camera(monkeypatch, render_ticks=(2, 6), fps=5.0)
    assert client.image_stamps == [
        ("front", sim_time_us[102], sim_time_us[102]),
        ("front", sim_time_us[106], sim_time_us[106]),
    ]


# ---------------------------------------------------------------------------
# Tick loop
# ---------------------------------------------------------------------------


def test_control_is_applied_every_tick() -> None:
    entity, _ = _entity()
    world = _world_with_route()
    entity.on_scenario_start(world)

    actor = entity.actor
    assert actor is not None
    for tick in range(6):
        entity.on_tick(world, tick * _TICK_S)

    assert actor.apply_control.call_count == 6


def test_the_policy_is_queried_at_the_configured_cadence() -> None:
    """0.1 s of policy timestep over a 0.05 s tick means every other tick."""
    entity, client = _entity(policy_timestep_s=0.1)
    world = _world_with_route()
    entity.on_scenario_start(world)

    for tick in range(6):
        entity.on_tick(world, tick * _TICK_S)

    assert len(client.drives) == 3
    assert [now for now, _ in client.drives] == [50_000, 150_000, 250_000]
    # Each request tells the policy where the runtime is heading next.
    assert [query for _, query in client.drives] == [150_000, 250_000, 350_000]


@pytest.mark.parametrize(
    ("backend", "sign"), [("carla", -1), ("mini_carla", 1), ("in_process", 1)]
)
def test_policy_controls_are_held_between_steps_without_tracking_the_plan(
    backend: str, sign: int
) -> None:
    first = ControlOutput(50_000_000, 0.25, -3.0, -2.0, -0.2, -0.1)
    second = ControlOutput(150_000_000, -0.1, 4.0)
    entity, client = _entity(
        output_mode="control", control_outputs=(first, second), server_backend=backend
    )
    actor = entity.actor
    assert isinstance(actor, MagicMock)
    world = _world_with_route()
    entity.on_scenario_start(world)
    for tick in range(4):
        entity.on_tick(world, tick * _TICK_S)
        if tick == 0:
            first.velocity_mps = 99.0
    actor.apply_control.assert_not_called()
    assert len(client.drives) == 2
    controls = [call.args[0] for call in actor.apply_ackermann_control.call_args_list]
    assert [control.steer for control in controls] == pytest.approx(
        [sign * 0.25, sign * 0.25, -sign * 0.1, -sign * 0.1]
    )
    assert [control.speed for control in controls] == pytest.approx(
        [-3.0, -3.0, 4.0, 4.0]
    )
    assert [control.steer_speed for control in controls] == pytest.approx(
        [0.2, 0.2, 0, 0]
    )
    assert [control.acceleration for control in controls] == pytest.approx(
        [2.0, 2.0, 0, 0]
    )
    assert [control.jerk for control in controls] == pytest.approx([0.1, 0.1, 0, 0])
    markers = entity.debug_markers()
    assert isinstance(markers, PlanMarkers)
    target = entity.debug_control_output()
    assert target is not None and target.velocity_mps == 4.0


def test_control_mode_refuses_a_missing_command_instead_of_reusing_the_last() -> None:
    control = ControlOutput(50_000_000, 0.0, 0.0)
    entity, _ = _entity(
        output_mode="control", policy_timestep_s=_TICK_S, control_outputs=(control,)
    )
    actor = entity.actor
    assert isinstance(actor, MagicMock)
    world = _world_with_route()
    entity.on_scenario_start(world)
    entity.on_tick(world, 0.0)
    with pytest.raises(RuntimeError, match="fresh ControlOutput"):
        entity.on_tick(world, _TICK_S)
    actor.apply_ackermann_control.assert_called_once()
    actor.apply_control.assert_not_called()


def _single_pose_plan(timestamp_ns: int) -> bytes:
    from t4scene.protobuf import common_pb2, planning_output_pb2

    return planning_output_pb2.PlanningOutput(
        timestamp_ns=timestamp_ns,
        interval_ns=100_000_000,
        poses=common_pb2.NumericArray(
            shape=[1, 1, 3],
            dtype=common_pb2.NumericArray.FLOAT64,
            data=np.array([1.0, 0.0, 0.0], dtype="<f8").tobytes(),
        ),
    ).SerializeToString()


@pytest.mark.parametrize("speed", [float("nan"), 1e100])
def test_control_mode_validates_commands_from_in_process_clients(speed: float) -> None:
    entity, _ = _entity(
        output_mode="control", control_outputs=(ControlOutput(50_000_000, 0.0, speed),)
    )
    world = _world_with_route()
    entity.on_scenario_start(world)
    with pytest.raises(ValueError, match="velocity_mps"):
        entity.on_tick(world, 0.0)


def test_control_and_planning_share_one_clock_at_independent_rates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    entity, client = _entity(
        output_mode="control",
        t4_scene=True,
        send_renderer_data=True,
        map_dir=str(tmp_path),
        simulation_timestep_s=0.01,
        policy_timestep_s=0.03,
        planning_timestep_s=0.10,
    )
    actor = entity.actor
    assert isinstance(actor, MagicMock)
    world = _world_with_route()
    monkeypatch.setattr(entity, "_write_map", lambda: None)
    entity.on_scenario_start(world)
    monkeypatch.setattr(
        entity,
        "_renderer_data",
        lambda observation, step: (
            bytes([step.plan, step.control]),
            observation.timestamp_us * 1000,
            None,
        ),
    )
    requests = []

    def decide(now_us: int, query_us: int, renderer_data: bytes) -> DriveOutcome:
        assert renderer_data == bytes([now_us % 100_000 == 0, now_us % 30_000 == 0])
        requests.append((now_us, query_us))
        plan = b""
        if now_us % 100_000 == 0:
            plan = _single_pose_plan(now_us * 1000)
        control = None
        if now_us % 30_000 == 0:
            control = ControlOutput(now_us * 1000, 0.0, now_us / 30_000)
        return DriveOutcome(
            Trajectory.empty(), planning_output=plan, control_output=control
        )

    monkeypatch.setattr(client, "drive", decide)
    last_markers = None
    published = []
    for tick in range(31):
        entity.on_tick(world, tick * 0.01)
        markers = entity.debug_markers()
        if markers is not last_markers:
            assert isinstance(markers, PlanMarkers)
            published.append((markers.plan.step, markers.plan.planned_at_us))
        last_markers = markers
        assert entity.debug_state()["plan_length"] == 2
        assert actor.apply_ackermann_control.call_args.args[0].speed == tick // 3

    assert requests == [
        (0, 30_000),
        (30_000, 60_000),
        (60_000, 90_000),
        (90_000, 100_000),
        (100_000, 120_000),
        (120_000, 150_000),
        (150_000, 180_000),
        (180_000, 200_000),
        (200_000, 210_000),
        (210_000, 240_000),
        (240_000, 270_000),
        (270_000, 300_000),
        (300_000, 330_000),
    ]
    assert [row.timestamp_us for row in client.egomotion[0]] == [0]
    assert len(client.routes) == len(requests)
    assert published == [(1, 0), (2, 100_000), (3, 200_000), (4, 300_000)]


def test_control_uses_the_connected_server_steering_convention(monkeypatch) -> None:
    from autoware_carla_scenario import carla_release

    entity, _ = _entity(
        output_mode="control", control_outputs=(ControlOutput(50_000_000, 0.25, 4.0),)
    )
    actor = entity.actor
    assert isinstance(actor, MagicMock)
    monkeypatch.setattr(carla_release, "_server_version", None)
    carla_release.note_server_version(carla_release.MINI_CARLA_VERSION_TAG)
    world = _world_with_route()
    entity.on_scenario_start(world)
    entity.on_tick(world, 0.0)
    assert actor.apply_ackermann_control.call_args.args[0].steer == pytest.approx(0.25)


def test_terminal_control_is_recorded_but_never_applied() -> None:
    command = ControlOutput(50_000_000, 0.25, 4.0)
    entity, _ = _entity(
        output_mode="control", terminate_after=1, control_outputs=(command,)
    )
    actor = entity.actor
    assert isinstance(actor, MagicMock)
    world = _world_with_route()
    entity.on_scenario_start(world)
    entity.on_tick(world, 0.0)
    assert entity.termination_requested
    assert entity.debug_control_output() == command
    actor.apply_ackermann_control.assert_not_called()


def test_control_mode_allows_policy_termination_without_another_command() -> None:
    entity, _ = _entity(output_mode="control", terminate_after=1)
    actor = entity.actor
    assert isinstance(actor, MagicMock)
    world = _world_with_route()
    entity.on_scenario_start(world)
    entity.on_tick(world, 0.0)
    assert entity.termination_requested
    actor.apply_ackermann_control.assert_not_called()


def test_control_output_must_match_the_live_scene_anchor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entity, _ = _entity(
        output_mode="control", control_outputs=(ControlOutput(9, 0, 2),)
    )
    monkeypatch.setattr(
        entity, "_renderer_data", lambda observation, step: (b"scene", 10, None)
    )
    actor = entity.actor
    assert isinstance(actor, MagicMock)
    world = _world_with_route()
    entity.on_scenario_start(world)
    with pytest.raises(RuntimeError, match="current T4Scene anchor 10 ns"):
        entity.on_tick(world, 0.0)
    actor.apply_ackermann_control.assert_not_called()


def test_every_tick_queries_when_the_timestep_matches_the_tick() -> None:
    entity, client = _entity(policy_timestep_s=0.05)
    world = _world_with_route()
    entity.on_scenario_start(world)

    for tick in range(4):
        entity.on_tick(world, tick * _TICK_S)

    assert len(client.drives) == 4


def test_observations_accompany_every_policy_step() -> None:
    entity, client = _entity(policy_timestep_s=0.1)
    world = _world_with_route()
    entity.on_scenario_start(world)

    for tick in range(4):
        entity.on_tick(world, tick * _TICK_S)

    assert len(client.egomotion) == len(client.drives) == 2
    assert client.egomotion[0][-1].timestamp_us == 50_000


def test_egomotion_carries_every_tick_since_the_last_step() -> None:
    """Like the upstream runtime, the history holds the ticks between policy steps."""
    entity, client = _entity(policy_timestep_s=0.1)
    world = _world_with_route()
    entity.on_scenario_start(world)

    for tick in range(4):
        entity.on_tick(world, tick * _TICK_S)

    timestamps = [
        [observation.timestamp_us for observation in batch]
        for batch in client.egomotion
    ]
    # The first step also carries the state at session start; each later one starts
    # right after the previous step, so no tick is sent twice or skipped.
    assert timestamps == [[0, 50_000], [100_000, 150_000]]


def test_the_reference_trajectory_is_off_by_default() -> None:
    entity, client = _entity(policy_timestep_s=0.05)
    world = _world_with_route()
    entity.on_scenario_start(world)
    entity.on_tick(world, 0.0)

    assert client.ground_truths == []


def test_the_route_goes_out_as_the_reference_trajectory() -> None:
    entity, client = _entity(send_ground_truth=True, policy_timestep_s=0.05)
    world = _world_with_route()
    entity.on_scenario_start(world)
    entity.on_tick(world, 0.0)

    # Sent alongside every route: once at session start, once per policy step.
    assert len(client.ground_truths) == len(client.routes) == 2
    timestamp_us, reference = client.ground_truths[-1]
    assert timestamp_us == 50_000
    assert np.allclose(reference.positions, client.routes[-1])
    assert reference.timestamps_us[:3] == [50_000, 100_000, 150_000]
    # The route runs straight ahead, so every pose faces forward.
    assert all(pose.yaw == pytest.approx(0.0, abs=1e-9) for pose in reference.poses)


def test_ticks_before_the_session_opens_do_nothing() -> None:
    entity, client = _entity()
    world = _world_with_route()
    actor = entity.actor
    assert actor is not None

    entity.on_tick(world, 0.0)

    assert client.drives == []
    assert actor.apply_control.call_count == 0


# ---------------------------------------------------------------------------
# Termination
# ---------------------------------------------------------------------------


def test_policy_termination_is_reported() -> None:
    entity, _ = _entity(terminate_after=2, policy_timestep_s=0.05)
    world = _world_with_route()
    entity.on_scenario_start(world)

    entity.on_tick(world, 0.0)
    assert entity.termination_requested is False

    entity.on_tick(world, _TICK_S)
    assert entity.termination_requested is True


# CARLA's VehicleLightState bits.
_LOW_BEAM, _RIGHT_BLINKER, _LEFT_BLINKER = 0x2, 0x10, 0x20


def _light_states(actor: MagicMock, initial: int) -> List[int]:
    """Have *actor* keep its light state as CARLA does; the states it was set to."""
    state = [initial]
    set_to: List[int] = []

    def _set(value: int) -> None:
        state[0] = int(value)
        set_to.append(int(value))

    actor.get_light_state.side_effect = lambda: state[0]
    actor.set_light_state.side_effect = _set
    return set_to


def test_the_policy_s_turn_indicator_lights_the_ego() -> None:
    entity, _ = _entity(
        policy_timestep_s=0.05,
        turn_indicators=(
            TurnIndicator.ENABLE_LEFT,
            TurnIndicator.ENABLE_LEFT,
            TurnIndicator.NO_COMMAND,
            TurnIndicator.ENABLE_RIGHT,
            TurnIndicator.DISABLE,
        ),
    )
    actor = entity.actor
    assert actor is not None
    set_to = _light_states(actor, _LOW_BEAM)
    world = _world_with_route()
    entity.on_scenario_start(world)

    shown = []
    for tick in range(5):
        entity.on_tick(world, tick * _TICK_S)
        shown.append(entity.turn_indicator)

    # Held until the policy asks for another; the headlights stay on throughout.
    assert shown == [
        TurnIndicator.ENABLE_LEFT,
        TurnIndicator.ENABLE_LEFT,
        TurnIndicator.ENABLE_LEFT,
        TurnIndicator.ENABLE_RIGHT,
        TurnIndicator.DISABLE,
    ]
    assert set_to == [
        _LOW_BEAM | _LEFT_BLINKER,
        _LOW_BEAM | _RIGHT_BLINKER,
        _LOW_BEAM,
    ]


def test_the_policy_s_next_command_puts_back_what_a_scenario_changed() -> None:
    """As docs/driver_interface.md says: an action on the ego holds until then."""
    entity, _ = _entity(
        policy_timestep_s=0.05,
        turn_indicators=(TurnIndicator.ENABLE_LEFT, TurnIndicator.ENABLE_LEFT),
    )
    actor = entity.actor
    assert actor is not None
    set_to = _light_states(actor, 0)
    world = _world_with_route()
    entity.on_scenario_start(world)

    entity.on_tick(world, 0.0)
    actor.set_light_state(_RIGHT_BLINKER)  # a TurnIndicatorAction on the ego
    entity.on_tick(world, _TICK_S)

    assert set_to == [_LEFT_BLINKER, _RIGHT_BLINKER, _LEFT_BLINKER]


def test_a_policy_that_never_signals_leaves_the_lights_alone() -> None:
    entity, _ = _entity(policy_timestep_s=0.05)
    world = _world_with_route()
    entity.on_scenario_start(world)
    for tick in range(3):
        entity.on_tick(world, tick * _TICK_S)

    actor = entity.actor
    assert actor is not None
    actor.set_light_state.assert_not_called()
    assert entity.turn_indicator == TurnIndicator.NO_COMMAND


def test_an_unknown_turn_indicator_is_ignored() -> None:
    entity, _ = _entity(policy_timestep_s=0.05, turn_indicators=(7,))
    world = _world_with_route()
    entity.on_scenario_start(world)
    entity.on_tick(world, 0.0)

    actor = entity.actor
    assert actor is not None
    actor.set_light_state.assert_not_called()
    assert entity.turn_indicator == TurnIndicator.NO_COMMAND


class _SignalsLeft(BaseDriver):
    name = "signals_left"

    def drive(self, ctx: DriveContext) -> DriveResult:
        return DriveResult(
            trajectory_in_rig=Trajectory.empty(),
            turn_indicator=TurnIndicator.ENABLE_LEFT,
        )


def test_the_turn_indicator_arrives_over_the_wire() -> None:
    with serving(_SignalsLeft(), port=0, host="127.0.0.1") as port:
        config = DriverClientConfig(
            address=f"127.0.0.1:{port}",
            cameras=(),
            rear_axle_offset_m=-1.4,
            send_renderer_data=False,
            policy_timestep_s=0.05,
            timeout_s=10.0,
        )
        entity = CarlaDriverEntity(config)
        entity._vehicle = _actor()  # noqa: SLF001 - stands in for spawn()
        set_to = _light_states(entity._vehicle, 0)  # noqa: SLF001
        world = _world_with_route()
        entity.on_scenario_start(world)
        entity.on_tick(world, 0.0)
        entity.on_scenario_end(world)

    assert entity.turn_indicator == TurnIndicator.ENABLE_LEFT
    assert set_to == [_LEFT_BLINKER]


def test_a_policy_without_the_vehicle_service_commands_nothing() -> None:
    """A policy server older than CarlaVehicleService still drives; it signals nothing."""
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    add_EgodriverServiceServicer_to_server(EgodriverServicer(_SignalsLeft()), server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    try:
        config = DriverClientConfig(
            address=f"127.0.0.1:{port}",
            cameras=(),
            rear_axle_offset_m=-1.4,
            send_renderer_data=False,
            policy_timestep_s=0.05,
            timeout_s=10.0,
        )
        entity = CarlaDriverEntity(config)
        entity._vehicle = _actor()  # noqa: SLF001 - stands in for spawn()
        world = _world_with_route()
        entity.on_scenario_start(world)
        for tick in range(2):
            entity.on_tick(world, tick * _TICK_S)
        entity.on_scenario_end(world)
    finally:
        server.stop(grace=None)

    assert entity.drive_count == 2
    assert entity.turn_indicator == TurnIndicator.NO_COMMAND
    entity._vehicle.set_light_state.assert_not_called()  # noqa: SLF001


class _VehicleServiceDown(EgodriverServicer):
    """Plans, but its CarlaVehicleService fails."""

    def get_vehicle_command(self, request, context):  # type: ignore[no-untyped-def]
        context.abort(grpc.StatusCode.INTERNAL, "indicator head crashed")


def test_a_failing_vehicle_command_keeps_the_plan() -> None:
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    servicer = _VehicleServiceDown(_SignalsLeft())
    add_EgodriverServiceServicer_to_server(servicer, server)
    add_CarlaVehicleServiceServicer_to_server(servicer, server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    try:
        config = DriverClientConfig(
            address=f"127.0.0.1:{port}",
            cameras=(),
            rear_axle_offset_m=-1.4,
            send_renderer_data=False,
            policy_timestep_s=0.05,
            timeout_s=10.0,
        )
        entity = CarlaDriverEntity(config)
        entity._vehicle = _actor()  # noqa: SLF001 - stands in for spawn()
        world = _world_with_route()
        entity.on_scenario_start(world)
        for tick in range(2):
            entity.on_tick(world, tick * _TICK_S)
        entity.on_scenario_end(world)
    finally:
        server.stop(grace=None)

    assert entity.drive_count == 2
    assert entity.turn_indicator == TurnIndicator.NO_COMMAND


def test_a_plain_ego_never_requests_termination() -> None:
    from autoware_carla_scenario.entity.ego import EgoVehicle

    assert EgoVehicle().termination_requested is False


# ---------------------------------------------------------------------------
# Teardown
# ---------------------------------------------------------------------------


def test_teardown_closes_the_session_and_destroys_cameras(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autoware_carla_scenario.sensor.carla_camera import CarlaCameraSensor

    destroyed: List[int] = []
    monkeypatch.setattr(CarlaCameraSensor, "latest_image", lambda self, at: None)
    monkeypatch.setattr(
        CarlaCameraSensor, "destroy", lambda self: destroyed.append(id(self))
    )

    entity, client = _entity(cameras=(DriverCameraConfig(logical_id="front"),))
    world = _world_with_route()
    entity.on_scenario_start(world)
    entity.on_scenario_end(world)

    assert client.closed == 1
    assert len(destroyed) == 1


def test_teardown_is_safe_when_the_policy_is_gone() -> None:
    """A dead policy must not abort the rest of the scenario cleanup."""
    entity, client = _entity()
    world = _world_with_route()
    entity.on_scenario_start(world)

    def _boom() -> None:
        raise ConnectionError("policy vanished")

    client.close_session = _boom  # type: ignore[method-assign]

    entity.on_scenario_end(world)  # must not raise


def test_a_session_that_fails_to_open_still_closes_the_client() -> None:
    """What the lending claimed for the session (the policy the run serves)
    is let go though no session opened, for the next case to stop."""
    entity, client = _entity()

    def _refused(*args: object, **kwargs: object) -> None:
        raise RuntimeError("the policy refused the ego")

    client.lend_session_timing = _refused  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="refused the ego"):
        entity.on_scenario_start(_world_with_route())
    assert client.closed == 1
    entity.on_scenario_end(_world_with_route())
    assert client.closed == 1


def test_teardown_without_a_session_is_a_noop() -> None:
    entity, client = _entity()
    entity.on_scenario_end(_world_with_route())
    assert client.closed == 0


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


def test_debug_state_reports_loop_progress() -> None:
    entity, _ = _entity(policy_timestep_s=0.05)
    world = _world_with_route()
    entity.on_scenario_start(world)
    entity.on_tick(world, 0.0)

    state = entity.debug_state()
    assert state["drive_count"] == 1.0
    assert state["plan_length"] == 4.0
    assert state["sim_time_us"] == pytest.approx(50_000.0)
    assert state["rear_axle_offset_m"] == pytest.approx(-1.4)


def test_yawed_ego_reports_a_rig_frame_route() -> None:
    """The route is expressed in the rig frame, so a yawed ego still sees it ahead."""
    entity, client = _entity()
    entity._vehicle = _actor(x=5.0, y=-5.0, yaw_deg=-90.0)  # noqa: SLF001
    world = _world_with_route()

    entity.on_scenario_start(world)

    route = client.routes[0]
    # CARLA yaw -90 deg is +90 deg in the right-handed frame: the ego faces +y, while
    # the road runs along +x, so the road is off to the ego's right (negative y in rig).
    assert route[-1][1] < 0.0
    assert math.isfinite(float(route[-1][0]))


# ---------------------------------------------------------------------------
# Warm-up run onto the spawn pose
# ---------------------------------------------------------------------------


class _Lane:
    """A straight lane along +x; ``previous`` walks back down it."""

    @staticmethod
    def waypoint_at(x: float) -> MagicMock:
        waypoint = MagicMock()
        waypoint.transform = SimpleNamespace(
            location=SimpleNamespace(x=x, y=0.0, z=0.0),
            rotation=SimpleNamespace(roll=0.0, pitch=0.0, yaw=0.0),
        )
        waypoint.next.side_effect = lambda step: [_Lane.waypoint_at(x + step)]
        waypoint.previous.side_effect = lambda step: [_Lane.waypoint_at(x - step)]
        return waypoint


class _Actors(list):
    def filter(self, pattern: str) -> list:
        prefix = pattern.rstrip("*")
        return [actor for actor in self if actor.type_id.startswith(prefix)]


def _placed(actor: MagicMock, grip: float = 1.0) -> None:
    """Make the actor go where it is placed, and move by the velocity it is set,
    one tick's worth (the run-up reads its pose back on the next tick), which it
    then reports.  With ``grip`` below one it gets only that share of it, as a
    car does on a bend too tight for the speed it is pushed at."""

    def _set(transform) -> None:  # noqa: ANN001
        actor.get_transform.return_value = transform
        actor.get_location.return_value = transform.location

    def _move(velocity) -> None:  # noqa: ANN001
        velocity = SimpleNamespace(
            x=velocity.x * grip, y=velocity.y * grip, z=velocity.z * grip
        )
        actor.get_velocity.return_value = velocity
        at = actor.get_transform.return_value
        _set(
            SimpleNamespace(
                location=SimpleNamespace(
                    x=at.location.x + velocity.x * _TICK_S,
                    y=at.location.y + velocity.y * _TICK_S,
                    z=at.location.z,
                ),
                rotation=at.rotation,
            )
        )

    actor.set_transform.side_effect = _set
    actor.set_target_velocity.side_effect = _move
    actor.get_velocity.return_value = SimpleNamespace(x=0.0, y=0.0, z=0.0)
    actor.get_angular_velocity.return_value = SimpleNamespace(x=0.0, y=0.0, z=0.0)
    actor.get_physics_control.return_value = mkz_physics()
    actor.get_control.return_value = SimpleNamespace(gear=1)


def _warmup_world(others: Sequence[MagicMock] = ()) -> Tuple[MagicMock, MagicMock]:
    world = MagicMock()
    world.get_map.return_value.get_waypoint.side_effect = (
        lambda location, **_: _Lane.waypoint_at(location.x)
    )
    world.get_map.return_value.name = "Town10HD_Opt"
    light = MagicMock(type_id="traffic.traffic_light", id=99)
    light.is_frozen.return_value = False
    world.get_actors.return_value = _Actors([*others, light])
    return world, light


def _warming_entity(  # noqa: ANN202
    speed_mps: float = 5.0, warmup_s: float = 1.0, grip: float = 1.0
):
    entity, client = _entity(warmup_s=warmup_s, policy_timestep_s=0.1)
    actor = entity.actor
    assert actor is not None
    actor.id, actor.type_id = 1, "vehicle.lincoln.mkz"
    _placed(actor, grip)
    entity.set_initial_speeds({1: speed_mps})
    return entity, client, actor


def test_a_warm_up_carries_the_ego_onto_its_spawn_pose() -> None:
    entity, client, actor = _warming_entity(speed_mps=5.0, warmup_s=1.0)
    world, _ = _warmup_world()
    entity.on_scenario_start(world)

    xs = [actor.set_transform.call_args.args[0].location.x]
    ticks = 0
    while not entity.is_initialized:
        entity.on_tick(world, 0.0)
        ticks += 1

    assert ticks == 20
    # Placed once, at the start of the run-up; moved by its velocity after that,
    # aimed each tick a quarter metre on and, at the end, at the spawn pose.
    assert xs[0] == pytest.approx(-5.0)
    assert actor.get_transform().location.x == pytest.approx(
        0.25
    )  # spawn pose + a tick
    actor.set_transform.assert_called_once()
    aims = [call.args[0] for call in actor.set_target_velocity.call_args_list]
    assert [v.x for v in aims[:-1]] == pytest.approx([5.0] * 20)
    assert (aims[-1].x, aims[-1].y) == pytest.approx((5.0, 0.0))
    # The policy planned all the way, but the run-up drove.
    assert len(client.drives) == 10
    # Released onto the throttle that holds 5 m/s in gear, never the follower's;
    # physics never switched off.  The entity's powertrain is read off the actor,
    # its body damped as the tests' server family damps it.
    hold, _ = ChaosPowertrain.from_physics_control(mkz_physics()).pedals(0.0, 5.0, 1)
    controls = [call.args[0] for call in actor.apply_control.call_args_list]
    assert all(control.throttle == pytest.approx(hold) for control in controls)
    assert controls[-1].brake == 0.0 and not controls[-1].hand_brake
    actor.set_simulate_physics.assert_not_called()


def test_the_policy_sees_the_ego_moving_through_the_run_up() -> None:
    entity, client, _ = _warming_entity(speed_mps=5.0, warmup_s=0.5)
    world, _ = _warmup_world()
    entity.on_scenario_start(world)
    while not entity.is_initialized:
        entity.on_tick(world, 0.0)

    observations = [obs for batch in client.egomotion for obs in batch]
    assert observations
    assert all(obs.speed_mps == pytest.approx(5.0) for obs in observations)


def test_control_mode_allows_no_command_during_warmup_and_refreshes_on_release() -> (
    None
):
    entity, client = _entity(
        output_mode="control",
        warmup_s=0.05,
        policy_timestep_s=0.1,
        control_outputs=(None, ControlOutput(100_000_000, 0.0, 2.0)),
    )
    actor = entity.actor
    assert isinstance(actor, MagicMock)
    actor.id, actor.type_id = 1, "vehicle.lincoln.mkz"
    _placed(actor)
    entity.set_initial_speeds({1: 2.0})
    world, _ = _warmup_world()
    entity.on_scenario_start(world)
    entity.on_tick(world, 0.0)
    assert entity.is_initialized
    actor.apply_ackermann_control.assert_not_called()
    entity.on_tick(world, _TICK_S)
    assert [now for now, _ in client.drives] == [50_000, 100_000]
    assert actor.apply_ackermann_control.call_args.args[0].speed == pytest.approx(2.0)


def test_trajectory_records_brake_release_without_requesting_plans(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    entity, client = _entity(
        carla_protocol=True,
        t4_scene=True,
        send_renderer_data=True,
        map_dir=str(tmp_path),
    )
    actor = entity.actor
    assert isinstance(actor, MagicMock)
    world = _world_with_route()
    monkeypatch.setattr(entity, "_write_map", lambda: None)
    entity.on_scenario_start(world)
    live = MagicMock()
    entity._t4 = live  # noqa: SLF001 - stand in for the real tick recorder
    entity.on_brake_release_tick(world)
    entity.on_brake_release_tick(world)
    assert live.record.call_count == 2
    assert not client.drives
    actor.apply_control.assert_not_called()


def test_live_control_requests_continue_through_brake_release_without_actuating() -> (
    None
):
    entity, client = _entity(
        output_mode="control",
        warmup_s=_TICK_S,
        policy_timestep_s=_TICK_S,
        control_outputs=tuple(
            ControlOutput(i * 50_000_000, 0.0, 2.0) for i in range(1, 5)
        ),
    )
    actor = entity.actor
    assert isinstance(actor, MagicMock)
    actor.id, actor.type_id = 1, "vehicle.lincoln.mkz"
    _placed(actor)
    entity.set_initial_speeds({1: 2.0})
    world, _ = _warmup_world()
    entity.on_scenario_start(world)
    live = MagicMock()
    entity._t4 = live  # noqa: SLF001 - stand in for the real tick recorder

    entity.on_tick(world, 0.0)
    assert entity.is_initialized
    entity.on_brake_release_tick(world)
    entity.on_brake_release_tick(world)
    actor.apply_ackermann_control.assert_not_called()
    entity.on_tick(world, _TICK_S)

    assert [now for now, _ in client.drives] == [50_000, 100_000, 150_000, 200_000]
    assert live.record.call_count == 4
    actor.apply_ackermann_control.assert_called_once()


def test_a_car_behind_its_run_up_reports_the_speed_it_really_has() -> None:
    """Pushed at 5 m/s, a car that only makes 60 % of it -- a bend too tight for
    the speed -- reports the speed it moves at, not its path's: the speed agrees
    with the poses the policy gets."""
    entity, client, actor = _warming_entity(speed_mps=5.0, warmup_s=0.5, grip=0.6)
    world, _ = _warmup_world()
    entity.on_scenario_start(world)
    while not entity.is_initialized:
        entity.on_tick(world, 0.0)

    observations = [obs for batch in client.egomotion for obs in batch]
    assert len(observations) > 2
    for before, after in zip(observations, observations[1:]):
        moved = float(np.hypot(*(after.pose.position[:2] - before.pose.position[:2])))
        dt_s = (after.timestamp_us - before.timestamp_us) * 1e-6
        assert after.speed_mps == pytest.approx(moved / dt_s, rel=1e-4)
    assert max(obs.speed_mps for obs in observations) < 5.0


def _other(type_id: str, actor_id: int, x: float, y: float = 0.0) -> MagicMock:
    import typesafe_carla.carla as carla  # noqa: PLC0415

    other = MagicMock(type_id=type_id, id=actor_id)
    other.get_transform.return_value = carla.Transform(
        carla.Location(x=x, y=y, z=0.0), carla.Rotation()
    )
    _placed(other)
    return other


def test_traffic_runs_up_onto_the_first_frame_with_the_ego() -> None:
    """A moving vehicle runs up along its lane, a walking pedestrian in a straight
    line, and a parked vehicle stays put; each arrives on its first-frame pose."""
    car = _other("vehicle.audi.tt", 2, x=30.0, y=3.5)
    parked = _other("vehicle.audi.tt", 3, x=50.0)
    walker = _other("walker.pedestrian.0001", 4, x=20.0, y=6.0)
    entity, _, _ = _warming_entity(speed_mps=5.0, warmup_s=1.0)
    entity.set_initial_speeds({1: 5.0, 2: 8.0, 4: 1.5})
    world, light = _warmup_world([car, parked, walker])
    entity.on_scenario_start(world)

    start = car.set_transform.call_args.args[0]
    assert (start.location.x, start.location.y) == pytest.approx((22.0, 3.5))
    first_step = walker.set_transform.call_args.args[0]
    assert (first_step.location.x, first_step.location.y) == pytest.approx((18.5, 6.0))
    parked.set_transform.assert_not_called()
    assert entity.carried_actor_ids == {1, 2}
    light.freeze.assert_called_once_with(True)

    while not entity.is_initialized:
        entity.on_tick(world, 0.0)

    arrived = walker.set_transform.call_args.args[0]
    assert (arrived.location.x, arrived.location.y) == pytest.approx((20.0, 6.0))
    assert car.get_transform().location.x == pytest.approx(30.0 + 8.0 * _TICK_S)
    final = car.set_target_velocity.call_args.args[0]
    assert (final.x, final.y) == pytest.approx((8.0, 0.0))
    light.freeze.assert_called_with(False)
    assert entity.carried_actor_ids == frozenset()


def test_a_failed_light_thaw_does_not_skip_the_rest_of_teardown(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A dead server times out every ``freeze`` RPC (#2426): the session still
    closes, and the next attempt does not thaw the lights again."""
    entity, client, _ = _warming_entity(speed_mps=5.0, warmup_s=1.0)
    world, light = _warmup_world()
    entity.on_scenario_start(world)
    entity.on_tick(world, 0.0)
    assert not entity.is_initialized  # still running up
    light.freeze.side_effect = RuntimeError("time-out of 5000ms while waiting")

    with caplog.at_level(logging.WARNING):
        entity.on_scenario_end(world)  # must not raise

    assert client.closed == 1
    assert entity._warmup is None  # noqa: SLF001 - cleared despite the failure
    assert "Failed to thaw the lights" in caplog.text


def test_without_a_warm_up_the_ego_is_ready_at_once() -> None:
    entity, client = _entity()
    entity.on_scenario_start(_world_with_route())
    assert entity.is_initialized


def test_the_run_up_keeps_the_spawn_pose_s_offset_from_its_lane() -> None:
    """Spawned 0.8 m to the side of the centre line, the ego runs up 0.8 m to the side."""
    import typesafe_carla.carla as carla  # noqa: PLC0415

    entity, _, actor = _warming_entity(speed_mps=5.0, warmup_s=1.0)
    actor.get_transform.return_value = carla.Transform(
        carla.Location(x=0.0, y=0.8, z=0.0), carla.Rotation()
    )
    world, _ = _warmup_world()
    entity.on_scenario_start(world)

    first = actor.set_transform.call_args.args[0]
    assert (first.location.x, first.location.y) == pytest.approx((-5.0, 0.8))


def _pedals_with_the_mpc(speed_mps: float, ticks: int = 5) -> List[Tuple[float, float]]:
    """``(throttle, brake)`` per tick of an ego at *speed_mps*, steered by Autoware's
    lateral chain, with no warm-up."""
    from autoware_carla_scenario.driver.autoware_lateral import (  # noqa: PLC0415
        LateralChainConfig,
    )

    config = DriverClientConfig(send_renderer_data=False, rear_axle_offset_m=-1.4)
    entity = CarlaDriverEntity(
        config,
        client=_FakeDriverClient(config),
        lateral_config=LateralChainConfig(controller="mpc"),
    )
    actor = _actor()
    actor.get_velocity.return_value = SimpleNamespace(x=speed_mps, y=0.0, z=0.0)
    entity._vehicle = actor  # noqa: SLF001 - stands in for spawn()
    world = _world_with_route()
    entity.on_scenario_start(world)
    for tick in range(ticks):
        entity.on_tick(world, tick * _TICK_S)
    return [
        (call.args[0].throttle, call.args[0].brake)
        for call in actor.apply_control.call_args_list
    ]


def test_a_moving_ego_is_not_braked_before_the_mpc_s_first_plan() -> None:
    """The chain's first plan is visible on the third tick (#2635); spawned at speed,
    the ego tracks the policy's own plan until then instead of the stop brake."""
    pedals = _pedals_with_the_mpc(8.0)
    assert len(pedals) == 5
    assert all(brake == 0.0 for _, brake in pedals)
    assert all(throttle > 0.0 for throttle, _ in pedals[:2])


def test_an_ego_at_rest_is_held_until_the_mpc_s_first_plan() -> None:
    pedals = _pedals_with_the_mpc(0.0)
    assert pedals[:2] == [(0.0, pytest.approx(0.6)), (0.0, pytest.approx(0.6))]


def test_a_reused_entity_draws_its_route_line_again_each_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second run without a new route_to still runs along the route: its line
    is drawn again, from the route's lanelets, on that run's map."""
    from autoware_carla_scenario.coordinate import Lanelet2Pose  # noqa: PLC0415
    from autoware_carla_scenario.entity import (  # noqa: PLC0415
        carla_driver_entity as module,
    )

    drawn: List[Any] = []

    def draw(carla_map: Any, ids: List[int], **_: Any) -> Any:
        line = SimpleNamespace(ids=list(ids), points=())
        drawn.append(line)
        return line

    sent: List[Any] = []

    def road_ahead(*args: Any, **kwargs: Any) -> np.ndarray:
        sent.append(kwargs["route_line"])
        return np.zeros((0, 3))

    monkeypatch.setattr(module, "_route_lanelets", lambda start, stops: [10, 11, 12])
    monkeypatch.setattr(module, "_roads_of", lambda ids: {"r"})
    monkeypatch.setattr(module, "_route_line", draw)
    monkeypatch.setattr(module, "route_waypoints_in_rig", road_ahead)
    entity, _ = _entity()
    world = _world_with_route()
    entity.route_to(world, Lanelet2Pose(lanelet_id=12, s=0.0))
    runs: List[List[Any]] = []
    for _run in range(2):
        sent.clear()
        entity.on_scenario_start(world)  # sends the first road ahead itself
        entity._submit_route(entity.actor, MagicMock())  # noqa: SLF001
        entity._submit_route(entity.actor, MagicMock())  # noqa: SLF001
        runs.append(list(sent))
    # Drawn once a run, not once a step, and fresh for the second run.
    assert len(drawn) == 2 and drawn[0] is not drawn[1]
    assert all(line is drawn[0] for line in runs[0]) and len(runs[0]) >= 2
    assert all(line is drawn[1] for line in runs[1]) and len(runs[1]) >= 2
    assert drawn[1].ids == [10, 11, 12]


def test_a_non_finite_mpc_angle_is_logged_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """#2744: the entity steers by pure pursuit when the MPC's angle is not
    finite, and says so, once a run."""
    from autoware_carla_scenario.driver.autoware_lateral import (  # noqa: PLC0415
        LateralChainConfig,
    )

    config = DriverClientConfig(send_renderer_data=False, rear_axle_offset_m=-1.4)
    entity = CarlaDriverEntity(
        config,
        client=_FakeDriverClient(config),
        lateral_config=LateralChainConfig(controller="mpc"),
    )
    actor = _actor()
    actor.get_velocity.return_value = SimpleNamespace(x=8.0, y=0.0, z=0.0)
    entity._vehicle = actor  # noqa: SLF001 - stands in for spawn()
    world = _world_with_route()
    entity.on_scenario_start(world)
    chain = entity._lateral  # noqa: SLF001 - the chain the entity steers by
    assert chain is not None
    chain.step = lambda *args, **kwargs: math.nan  # type: ignore[method-assign]
    with caplog.at_level("WARNING"):
        for tick in range(4):
            entity.on_tick(world, tick * _TICK_S)
    assert caplog.text.count("steering angle") == 1
    assert all(
        math.isfinite(call.args[0].steer) for call in actor.apply_control.call_args_list
    )


# ---------------------------------------------------------------------------
# A policy served by the scenario itself
# ---------------------------------------------------------------------------


def _served_plans(transport: str) -> list:
    config = DriverClientConfig(
        address="nowhere.invalid:1",  # not dialled: the run serves its own policy
        policy="constant_speed",
        transport=transport,
        cameras=(),
        rear_axle_offset_m=-1.4,
        send_renderer_data=False,
        policy_timestep_s=0.05,
        timeout_s=10.0,
    )
    plans = []
    for _ in range(2):  # a second scenario reuses the policy the first started
        entity = CarlaDriverEntity(config)
        entity._vehicle = _actor()  # noqa: SLF001 - stands in for spawn()
        world = _world_with_route()
        entity.on_scenario_start(world)
        entity.on_tick(world, 0.0)
        assert len(entity._plan) > 0  # noqa: SLF001 - the served policy planned
        plans.append(entity._plan.to_proto().SerializeToString())  # noqa: SLF001
        entity.on_scenario_end(world)
    return plans


@pytest.mark.parametrize(
    "transport",
    [
        "tcp",
        "unix",
        "direct",
    ],
)
def test_a_named_policy_is_served_by_the_run(transport: str) -> None:
    """driver.policy serves the policy in this process; nothing else has to run.

    However the run reaches it (driver.transport), it plans the same.
    """
    assert _served_plans(transport) == _served_plans("tcp")


# ---------------------------------------------------------------------------
# A stack serving the policy's world, over the bridge
# ---------------------------------------------------------------------------

_GOAL = BridgePose.from_yaw(x=40.0, y=0.0, z=0.0, yaw=0.0)


@pytest.fixture
def _map_frame_without_a_map(monkeypatch: pytest.MonkeyPatch) -> None:
    """Convert CARLA poses to the map frame without a loaded map (see the Autoware tests)."""

    def _flip_y(pose):
        return BridgePose.from_yaw(
            x=pose.x, y=-pose.y, z=pose.z, yaw=math.radians(-pose.yaw)
        )

    monkeypatch.setattr(
        "autoware_carla_scenario.entity.bridged_ego.to_map_frame", _flip_y
    )


def _bridged_entity(
    bridge: FakeAutowareBridge,
    *,
    goal: Optional[BridgePose] = _GOAL,
    cameras: Tuple[DriverCameraConfig, ...] = (),
    **bridge_config,
) -> Tuple[CarlaDriverEntity, _FakeDriverClient]:
    """An entity wired to a fake client and *bridge*, its mission set."""
    config = DriverClientConfig(
        cameras=cameras,
        rear_axle_offset_m=-1.4,
        send_renderer_data=False,
        policy_timestep_s=0.05,
    )
    client = _FakeDriverClient(config)
    bridge_config.setdefault("base_link_offset_m", -1.4)
    entity = CarlaDriverEntity(
        config,
        client=client,
        bridge=bridge,
        bridge_config=AutowareBridgeConfig(**bridge_config),
    )
    entity._vehicle = _actor()  # noqa: SLF001 - stands in for spawn()
    if goal is not None:
        assert entity.handshake is not None
        entity.handshake.set_mission(None, goal)
    return entity, client


def test_without_a_bridge_the_policy_needs_no_goal() -> None:
    entity, _ = _entity()
    assert entity.handshake is None
    assert entity.requires_goal is False


def test_a_bridge_makes_the_goal_required() -> None:
    entity, _ = _bridged_entity(FakeAutowareBridge())
    assert entity.requires_goal is True
    # Only this instance: the class still runs a policy alone.
    assert CarlaDriverEntity.requires_goal is False


def test_a_launcher_needs_a_bridge() -> None:
    with pytest.raises(ValueError, match="needs a bridge"):
        CarlaDriverEntity(
            DriverClientConfig(cameras=()),
            client=MagicMock(),
            launcher=MagicMock(),
        )


@pytest.mark.usefixtures("_map_frame_without_a_map")
def test_a_bridged_ego_without_a_goal_is_refused() -> None:
    entity, _ = _bridged_entity(FakeAutowareBridge(), goal=None)
    with pytest.raises(ValueError, match="has no goal"):
        entity.on_scenario_start(_world_with_route())


@pytest.mark.usefixtures("_map_frame_without_a_map")
def test_the_policy_waits_for_the_bridged_stack() -> None:
    bridge = FakeAutowareBridge(ready_after=3)
    entity, client = _bridged_entity(bridge)
    world = _world_with_route()

    entity.on_scenario_start(world)
    # The mission is handed over at once; the policy has not started.
    assert bridge.configured_goal is not None
    assert bridge.configured_initial_pose is not None
    assert client.routes == []
    assert not entity.is_initialized

    for tick in range(3):
        entity.on_tick(world, tick * _TICK_S)
        assert not entity.is_initialized
        assert client.drives == []

    # The tick the stack turns ready starts the policy; it drives from the next.
    entity.on_tick(world, 3 * _TICK_S)
    assert entity.is_initialized
    assert len(client.routes) == 1
    assert client.drives == []

    entity.on_tick(world, 4 * _TICK_S)
    assert len(client.drives) == 1


@pytest.mark.usefixtures("_map_frame_without_a_map")
def test_a_frame_rendered_while_the_stack_was_awaited_is_not_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#2477: the policy's clock stands at 0 while the bridged stack comes up,
    and a slow camera's frame from then would be stamped before it (a
    negative time, which the fixed64 field refuses).  The first step sends no
    image, as for a camera with no frame yet; the next frame is stamped with
    its own tick's time."""
    from autoware_carla_scenario.entity import carla_driver_entity
    from autoware_carla_scenario.sensor import carla_camera

    monkeypatch.setattr(carla_camera, "_FRAME_TIMEOUT", 0.0)
    monkeypatch.setattr(carla_driver_entity, "active_recording", lambda: None)
    monkeypatch.setattr(carla_driver_entity, "active_recorder", lambda: None)
    entity, client = _bridged_entity(
        FakeAutowareBridge(ready_after=3),
        cameras=(DriverCameraConfig(logical_id="front", fps=5.0),),
    )
    world = _world_with_route()
    world.get_snapshot.return_value.frame = 100
    entity.on_scenario_start(world)
    ((_, camera),) = entity._cameras
    sim_time_us = {}
    for tick in range(1, 8):
        frame = 100 + tick
        world.get_snapshot.return_value.frame = frame
        if frame in (102, 106):
            camera._on_sensor_data(
                SimpleNamespace(frame=frame, width=4, height=2, raw_data=bytes(32))
            )
        entity.on_tick(world, tick * _TICK_S)
        sim_time_us[frame] = entity._sim_time_us
    # Ready on frame 104 (time 0); the step on 105 has only frame 102's image.
    assert entity._session_start_frame == 104
    assert sim_time_us[104] == 0 and sim_time_us[105] == 50_000
    assert len(client.drives) == 3
    assert client.image_stamps == [("front", sim_time_us[106], sim_time_us[106])]


def _render(camera, frame: int) -> None:  # noqa: ANN001
    """Hand *camera* a frame rendered on *frame*."""
    camera._on_sensor_data(  # noqa: SLF001
        SimpleNamespace(frame=frame, width=4, height=2, raw_data=bytes(32))
    )


def _without_recordings(monkeypatch: pytest.MonkeyPatch) -> None:
    from autoware_carla_scenario.entity import carla_driver_entity
    from autoware_carla_scenario.sensor import carla_camera

    monkeypatch.setattr(carla_camera, "_FRAME_TIMEOUT", 0.0)
    monkeypatch.setattr(carla_driver_entity, "active_recording", lambda: None)
    monkeypatch.setattr(carla_driver_entity, "active_recorder", lambda: None)


@pytest.mark.usefixtures("_map_frame_without_a_map")
def test_ticks_the_entity_does_not_see_still_move_its_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#3414: between the wait for the stack and the scenario's first tick the
    runner ticks the world to release the brakes, without ``on_tick``.  The
    policy's clock must still read the frames' time: a frame rendered on the
    tick the stack turned ready is stamped 0, not 0.1 s before it."""
    _without_recordings(monkeypatch)
    entity, client = _bridged_entity(
        FakeAutowareBridge(ready_after=3),
        cameras=(DriverCameraConfig(logical_id="front", fps=5.0),),
    )
    world = _world_with_route()
    world.get_snapshot.return_value.frame = 100
    entity.on_scenario_start(world)
    ((_, camera),) = entity._cameras
    # _wait_for_ego: ticks with on_tick until the stack is ready, on frame 104.
    for frame in range(101, 105):
        world.get_snapshot.return_value.frame = frame
        if frame == 104:
            _render(camera, frame)
        entity.on_tick(world, 0.0)
    assert entity.is_initialized
    assert entity._session_start_frame == 104
    # The brake release: two ticks the entity is not told of.
    world.get_snapshot.return_value.frame = 106
    # The scenario's first tick.
    world.get_snapshot.return_value.frame = 107
    entity.on_tick(world, 0.0)

    tick_us = int(round(_TICK_S * 1_000_000))
    assert entity._sim_time_us == 3 * tick_us
    assert client.image_stamps == [("front", 0, 0)]
    # The egomotion since the route (time 0) spans the three ticks it took.
    (history,) = client.egomotion
    assert [obs.timestamp_us for obs in history] == [0, 3 * tick_us]
    # From there the clock goes on a tick at a time.
    world.get_snapshot.return_value.frame = 108
    entity.on_tick(world, 0.0)
    assert entity._sim_time_us == 4 * tick_us


def test_the_clock_follows_the_frames_across_the_brake_release_after_a_run_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#3414, with a run-up: across the brake-release ticks the entity does not
    see, the policy's clock keeps reading the world's frames, and every image is
    stamped with its own rendered frame's time (the old clock lagged 0.1 s, so
    a frame rendered on a release tick went out 0.1 s early, behind frames
    already sent).  The stamps therefore only move forward."""
    _without_recordings(monkeypatch)
    entity, client = _entity(
        warmup_s=0.5,
        policy_timestep_s=0.1,
        cameras=(DriverCameraConfig(logical_id="front", fps=5.0),),
    )
    actor = entity.actor
    assert actor is not None
    actor.id, actor.type_id = 1, "vehicle.lincoln.mkz"
    _placed(actor)
    entity.set_initial_speeds({1: 5.0})
    world, _ = _warmup_world()
    world.get_snapshot.return_value.frame = 100
    entity.on_scenario_start(world)
    ((_, camera),) = entity._cameras
    start = entity._session_start_frame
    assert start == 100
    rendered = []
    unseen = []
    frame = 100

    def tick(*, seen: bool) -> None:
        nonlocal frame
        frame += 1
        world.get_snapshot.return_value.frame = frame
        if frame % 4 == 3:
            _render(camera, frame)
            rendered.append(frame)
        if seen:
            entity.on_tick(world, 0.0)
        else:
            unseen.append(frame)

    while not entity.is_initialized:
        tick(seen=True)
    for _ in range(2):  # the brake release
        tick(seen=False)
    for _ in range(8):
        tick(seen=True)

    tick_us = int(round(_TICK_S * 1_000_000))
    assert entity._sim_time_us == (frame - start) * tick_us
    stamps = [stamp for _, stamp, _ in client.image_stamps]
    assert stamps == sorted(stamps) and len(set(stamps)) == len(stamps)
    assert set(stamps) <= {(r - start) * tick_us for r in rendered}
    # A frame rendered on a brake-release tick is sent under its own time.
    (on_release,) = set(rendered) & set(unseen)
    assert (on_release - start) * tick_us in stamps
    times = [obs.timestamp_us for batch in client.egomotion for obs in batch]
    assert times == sorted(times) and min(times) >= 0


def test_the_initial_speed_set_after_the_session_opens_is_no_acceleration() -> None:
    """The session opens on the ego standing still, and the runner then sets
    it going at its initial speed (#2927). Differenced into the acceleration
    estimate, that jump read as the envelope's full acceleration on the first
    plan, and a bus 43 m short of a stop at 10.9 m/s braked at 4 m/s^2 on it.
    The estimate starts at the first observation at speed instead; the ego's
    own acceleration after it still counts."""
    entity, client = _entity()
    actor = entity.actor
    assert isinstance(actor, MagicMock)
    actor.id = 1
    entity.set_initial_speeds({1: 10.0})
    world = _world_with_route()
    entity.on_scenario_start(world)
    actor.get_velocity.return_value = SimpleNamespace(x=10.0, y=0.0, z=0.0)
    for tick in range(3):
        entity.on_tick(world, tick * _TICK_S)
    observations = [obs for batch in client.egomotion for obs in batch]
    at_speed = [obs for obs in observations if obs.speed_mps > 0.0]
    assert at_speed
    assert all(obs.linear_acceleration[0] == pytest.approx(0.0) for obs in at_speed)
    actor.get_velocity.return_value = SimpleNamespace(x=10.5, y=0.0, z=0.0)
    entity.on_tick(world, 3 * _TICK_S)
    latest = entity._ego_observation(actor)  # noqa: SLF001 - the estimate the policy is sent
    assert latest.linear_acceleration[0] > 0.0


@pytest.mark.usefixtures("_map_frame_without_a_map")
def test_a_stack_that_never_comes_up_ends_the_run() -> None:
    entity, client = _bridged_entity(
        FakeAutowareBridge(ready_after=100), ready_timeout_ticks=2
    )
    world = _world_with_route()
    entity.on_scenario_start(world)
    for tick in range(4):
        entity.on_tick(world, tick * _TICK_S)

    assert entity.termination_requested
    assert entity.termination_reason == (
        "The driver policy stack not ready after 2 ticks"
    )
    assert client.drives == []


@pytest.mark.usefixtures("_map_frame_without_a_map")
def test_teardown_closes_the_bridge() -> None:
    bridge = FakeAutowareBridge()
    entity, client = _bridged_entity(bridge)
    world = _world_with_route()
    entity.on_scenario_start(world)
    entity.on_scenario_end(world)

    assert bridge.closed
    assert client.closed == 1


@pytest.mark.usefixtures("_map_frame_without_a_map")
def test_a_retry_waits_for_the_stack_again() -> None:
    bridge = FakeAutowareBridge()
    entity, _ = _bridged_entity(bridge)
    world = _world_with_route()
    entity.on_scenario_start(world)
    entity.on_tick(world, 0.0)
    assert entity.is_initialized
    entity.on_scenario_end(world)

    entity.on_scenario_start(world)
    assert not entity.is_initialized


def _run_attempt(entity: CarlaDriverEntity, world: MagicMock, ticks: int) -> None:
    """One attempt of a scenario: start, *ticks* ticks, end."""
    entity.on_scenario_start(world)
    for tick in range(ticks):
        entity.on_tick(world, tick * _TICK_S)
    entity.on_scenario_end(world)


def test_a_retry_starts_its_session_clock_at_zero() -> None:
    # A retried scenario reuses the entity (#672): its new session must see
    # the clock and the policy steps the first attempt saw, not continue them.
    entity, client = _entity(policy_timestep_s=0.1)
    world = _world_with_route()

    _run_attempt(entity, world, 40)
    first = list(client.drives)
    first_count = entity.drive_count
    client.drives.clear()

    _run_attempt(entity, world, 40)

    assert client.drives == first
    assert entity.drive_count == first_count


def test_a_retry_shows_no_plan_before_its_first_policy_step() -> None:
    entity, _ = _entity()
    world = _world_with_route()
    _run_attempt(entity, world, 3)

    entity.on_scenario_start(world)

    assert not entity.debug_markers()


def _composed(overrides: List[str]):
    from pathlib import Path

    from hydra import compose, initialize_config_dir

    conf = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "autoware_carla_scenario"
        / "examples"
        / "conf"
    )
    with initialize_config_dir(config_dir=str(conf), version_base=None):
        return compose(config_name="config", overrides=overrides)


def test_run_builds_a_policy_ego_without_a_bridge_by_default() -> None:
    from autoware_carla_scenario.examples.run import build_ego_entity

    entity = build_ego_entity(_composed(["ego.entity=carla_driver"]))
    assert isinstance(entity, CarlaDriverEntity)
    assert entity.handshake is None


def test_run_gives_the_policy_ego_a_bridge_from_its_config() -> None:
    from autoware_carla_scenario.autoware_bridge import GrpcAutowareBridgeServer
    from autoware_carla_scenario.examples.run import build_ego_entity

    entity = build_ego_entity(
        _composed(
            [
                "ego.entity=carla_driver",
                "driver.bridge={address:'localhost:50099',ready_timeout_ticks:40}",
            ]
        )
    )
    assert isinstance(entity, CarlaDriverEntity)
    assert entity.handshake is not None
    assert isinstance(entity.handshake.bridge, GrpcAutowareBridgeServer)
    assert entity.handshake.config.address == "localhost:50099"
    assert entity.handshake.config.ready_timeout_ticks == 40
    assert entity.requires_goal is True


def test_run_draws_the_lidars_fog_with_the_servers_scale() -> None:
    from autoware_carla_scenario.examples.run import build_ego_entity, server_extra_args

    lidars = "driver.lidars=[{logical_id:top},{logical_id:rear,fog_density_scale:0.05}]"
    cfg = _composed(
        ["ego.entity=carla_driver", lidars, "server.fog_density_scale=0.01"]
    )
    entity = build_ego_entity(cfg)
    assert isinstance(entity, CarlaDriverEntity)
    # A LiDAR setting its own scale keeps it.
    assert [lidar.fog_density_scale for lidar in entity.config.lidars] == [0.01, 0.05]
    assert server_extra_args(cfg) == ["-ExecCmds=carla.Weather.FogDensityScale 0.01"]

    cfg = _composed(["ego.entity=carla_driver", lidars])
    entity = build_ego_entity(cfg)
    assert isinstance(entity, CarlaDriverEntity)
    # Unset: the server's own scale, and nothing passed to the server.
    assert [lidar.fog_density_scale for lidar in entity.config.lidars] == [0.001, 0.05]
    assert server_extra_args(cfg) == []


def test_run_refuses_an_unknown_bridge_setting() -> None:
    from autoware_carla_scenario.examples.run import build_ego_entity

    with pytest.raises(ValueError, match=r"^driver\.bridge: .*adress"):
        build_ego_entity(
            _composed(["ego.entity=carla_driver", "driver.bridge={adress:'x'}"])
        )


def test_the_plan_is_shown_as_the_ego_s_debug_markers() -> None:
    entity, _ = _entity()
    world = _world_with_route()
    entity.on_scenario_start(world)
    assert not entity.debug_markers()

    entity.on_tick(world, _TICK_S)

    markers = entity.debug_markers()
    assert len(markers.polylines) == 1
    # The fake policy plans 0.8 m steps straight along +x.
    xs = [x for x, _, _ in markers.polylines[0].points]
    assert xs == pytest.approx([0.8, 1.6, 2.4, 3.2])
    # Until the policy plans again, the same markers: one per plan, not tick.
    assert entity.debug_markers() is markers


def test_the_markers_carry_the_plan_timed_in_the_world() -> None:
    entity, _ = _entity(turn_indicators=(2,))
    world = _world_with_route()
    entity.on_scenario_start(world)

    entity.on_tick(world, _TICK_S)

    markers = entity.debug_markers()
    assert isinstance(markers, PlanMarkers)
    plan = markers.plan
    assert plan.step == 1
    # Planned on the first tick; the fake policy times its points 0.1 s apart.
    assert plan.planned_at_us == int(round(_TICK_S * 1_000_000))
    assert [p[0] for p in plan.points] == pytest.approx([0.1, 0.2, 0.3, 0.4])
    assert [p[1] for p in plan.points] == pytest.approx([0.8, 1.6, 2.4, 3.2])
    assert plan.turn_indicator == 2


# ---------------------------------------------------------------------------
# The road ahead, routed to the goal
# ---------------------------------------------------------------------------


@pytest.fixture
def _lane_routes(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Lanelets 10 -> 11 -> 12 (the turn) -> 13, and 20 nowhere near them; each
    lanelet on the OpenDRIVE road ``r<id>``."""
    import autoware_carla_scenario.coordinate as coordinate
    from autoware_carla_scenario.coordinate.map_manager import MapManager
    from autoware_carla_scenario.odd import route_plan

    class _Layer(dict):
        def exists(self, lanelet_id: int) -> bool:
            return lanelet_id in self

    layer = _Layer({i: SimpleNamespace(id=i) for i in (10, 11, 12, 13, 20)})
    chain = [10, 11, 12, 13]

    def shortest(a: SimpleNamespace, b: SimpleNamespace) -> Optional[list]:
        if a.id in chain and b.id in chain and chain.index(a.id) < chain.index(b.id):
            return [layer[i] for i in chain[chain.index(a.id) : chain.index(b.id) + 1]]
        return None

    def following(lanelet: SimpleNamespace) -> list:
        # Whether a leg changes lanes is asked of what follows (#2807).
        at = chain.index(lanelet.id) if lanelet.id in chain else len(chain)
        return [layer[i] for i in chain[at + 1 : at + 2]]

    mm = SimpleNamespace(
        lanelet_map=SimpleNamespace(laneletLayer=layer),
        routing_graph=SimpleNamespace(shortestPath=shortest, following=following),
        # No CARLA map held: the run reads the world's.
        carla_map=None,
    )
    monkeypatch.setattr(MapManager, "get_instance", classmethod(lambda cls: mm))
    monkeypatch.setattr(
        coordinate, "to_lanelet2", lambda pose: SimpleNamespace(lanelet_id=10)
    )
    monkeypatch.setattr(
        coordinate, "route_road_ids", lambda ids: [f"r{i}" for i in ids]
    )
    monkeypatch.setattr(
        route_plan, "_lengths", lambda lanelets: [20.0 for _ in lanelets]
    )
    return layer


def test_the_road_ahead_turns_where_the_route_to_the_goal_does(
    _lane_routes: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autoware_carla_scenario.coordinate import Lanelet2Pose
    from autoware_carla_scenario.entity import carla_driver_entity as module

    walked: list = []
    real = module.route_waypoints_in_rig

    def walk(*args, **kwargs):
        walked.append(kwargs.get("route_roads"))
        return real(*args, **kwargs)

    monkeypatch.setattr(module, "route_waypoints_in_rig", walk)
    entity, _ = _entity()
    world = _world_with_route()
    entity.route_to(world, Lanelet2Pose(lanelet_id=13, s=0.0))
    entity.on_scenario_start(world)

    assert walked == [{"r10", "r11", "r12", "r13"}]


def test_the_route_runs_through_the_waypoints(_lane_routes: dict) -> None:
    from autoware_carla_scenario.coordinate import Lanelet2Pose

    entity, _ = _entity()
    entity.route_to(
        _world_with_route(),
        Lanelet2Pose(lanelet_id=13, s=0.0),
        waypoints=[Lanelet2Pose(lanelet_id=12, s=5.0)],
    )

    assert entity._route_roads == {"r10", "r11", "r12", "r13"}  # noqa: SLF001


def test_a_goal_no_lane_reaches_leaves_the_first_way(
    _lane_routes: dict, caplog: pytest.LogCaptureFixture
) -> None:
    from autoware_carla_scenario.coordinate import Lanelet2Pose

    entity, _ = _entity()
    with caplog.at_level("WARNING"):
        entity.route_to(_world_with_route(), Lanelet2Pose(lanelet_id=20, s=0.0))

    assert entity._route_roads is None  # noqa: SLF001
    assert "no route from lanelet 10 to lanelet 20" in caplog.text


def test_without_a_goal_the_road_ahead_takes_the_first_way() -> None:
    entity, _ = _entity()

    assert entity._route_roads is None  # noqa: SLF001


# ---------------------------------------------------------------------------
# T4Scenes (driver.t4_scene)
# ---------------------------------------------------------------------------


class _FakeLiveScene:
    """What the entity asks of its LiveT4Scene, recorded."""

    def __init__(self) -> None:
        self.started = 0
        self.ticks: list = []
        self.asked: list = []
        self.unseen: list = []
        self.map_resource = None
        self.max_distance_m = 100.0

    def start(self, world) -> None:
        self.started += 1

    def record(self, world, elapsed, extras, *, unseen=()) -> None:
        self.ticks.append((elapsed, extras))
        self.unseen.append(unseen)

    def scene(self, stem, **kwargs):
        from t4scene.protobuf import t4_scene_pb2

        self.asked.append(kwargs)
        return t4_scene_pb2.T4Scene(current_index=len(self.ticks) - 1)


class _FakeRenderer:
    def __init__(self, *args, **kwargs) -> None:
        self.asked_unseen: list = []

    def build(
        self,
        timestamp_us,
        pose,
        lidar=(),
        t4_scene=b"",
        velocity_limit_mps=None,
        lateral_offset_m=0.0,
        decisions=None,
    ) -> bytes:
        data = carla_driver_pb2.CarlaRendererData(snapshot_timestamp_us=timestamp_us)
        data.t4_scene = t4_scene
        return data.SerializeToString()

    def reset(self) -> None:
        pass

    def unseen_actor_ids(self, pose, reach_m=None) -> frozenset:
        self.asked_unseen.append((pose, reach_m))
        return frozenset({7})


def test_every_drive_carries_the_run_so_far_as_a_t4_scene(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from t4scene.protobuf import t4_scene_pb2

    from autoware_carla_scenario.entity import carla_driver_entity as module

    live = _FakeLiveScene()
    monkeypatch.setattr(module, "_live_t4_scene", lambda config, offset: live)
    monkeypatch.setattr(module, "RendererDataBuilder", _FakeRenderer)
    monkeypatch.setattr(CarlaDriverEntity, "_write_map", lambda self: "town-1")
    monkeypatch.setattr(module, "_tire_steering_angle", lambda actor: 0.02)
    observed: list = []
    observe = CarlaDriverEntity._ego_observation

    def ego_observation(self: CarlaDriverEntity, actor: Any) -> Any:
        observed.append(observe(self, actor))
        return observed[-1]

    monkeypatch.setattr(CarlaDriverEntity, "_ego_observation", ego_observation)
    sent: list = []

    def road_ahead_in_map(self: CarlaDriverEntity) -> Any:
        sent.append(self._road_ahead)  # noqa: SLF001
        return "the road ahead", "where the ego was"

    monkeypatch.setattr(CarlaDriverEntity, "_road_ahead_in_map", road_ahead_in_map)
    entity, client = _entity(
        policy_timestep_s=0.1,
        send_renderer_data=True,
        map_dir="/maps",
        t4_scene=True,
    )
    entity._goal_in_map = (1.0, 2.0, 0.5, 7.0)  # noqa: SLF001
    world = _world_with_route()
    entity.on_scenario_start(world)
    for tick in range(3):
        entity.on_tick(world, (tick + 1) * _TICK_S)

    assert live.started == 1
    # Every tick, with what the policy is told of the ego.
    assert len(live.ticks) == 3
    assert live.ticks[-1][1].tire_steering_angle == 0.02
    # Without the road users the actor sensors miss then (#3534).
    assert live.unseen == [frozenset({7})] * 3
    # Of the tick's observed pose, out to the scene's reach.
    renderer: Any = entity._renderer  # noqa: SLF001
    assert [reach for _, reach in renderer.asked_unseen] == [100.0] * 3
    poses = [pose for pose, _ in renderer.asked_unseen]
    assert all(any(pose is o.pose for o in observed) for pose in poses)
    # Every drive (ticks 1 and 3 at 0.1 s), with the route and goal.
    assert len(client.renderer_payloads) == 2
    for payload, ticks in zip(client.renderer_payloads, (1, 3)):
        data = carla_driver_pb2.CarlaRendererData.FromString(payload)
        scene = t4_scene_pb2.T4Scene.FromString(data.t4_scene)
        assert scene.current_index == ticks - 1
    # The road ahead the policy was sent this step, on the scene's lanelets.
    assert live.asked[-1]["road_ahead"] == "the road ahead"
    assert live.asked[-1]["road_ahead_origin"] == "where the ego was"
    assert all(road is not None and len(road[1]) for road in sent)
    assert live.asked[-1]["goal_pose"] == (1.0, 2.0, 0.5, 7.0)
    entity.on_scenario_end(world)
    assert entity._t4 is None  # noqa: SLF001


@pytest.mark.parametrize("carla_protocol", [False, True])
def test_scene_clock_through_run_up_and_active_ticks(
    monkeypatch: pytest.MonkeyPatch,
    carla_protocol: bool,
) -> None:
    """Through ``on_tick`` with the elapsed times the runner passes -- 0 on a
    run-up's ticks, the clock's after it starts on frame 100, the first tick
    the ego is told of 101 -- a frame keeps one time across the run-up's
    scenes. Legacy scenes follow the run clock (#3537), while drive_carla
    decisions stay on the session clock."""
    from autoware_carla_scenario.entity import carla_driver_entity as module
    from t4scene.protobuf import t4_scene_pb2
    from autoware_carla_scenario.t4_scene.live import LiveT4Scene

    monkeypatch.setattr(
        module, "_live_t4_scene", lambda config, offset: LiveT4Scene(31)
    )
    monkeypatch.setattr(module, "RendererDataBuilder", _FakeRenderer)
    monkeypatch.setattr(CarlaDriverEntity, "_write_map", lambda self: "town-1")
    monkeypatch.setattr(CarlaDriverEntity, "_road_ahead_in_map", lambda self: None)
    entity, client = _entity(
        policy_timestep_s=0.1,
        send_renderer_data=True,
        map_dir="/maps",
        t4_scene=True,
        carla_protocol=carla_protocol,
    )
    ego = SimpleNamespace(
        id=1,
        type_id="vehicle.lincoln.mkz",
        attributes={"role_name": "ego"},
        bounding_box=SimpleNamespace(
            extent=SimpleNamespace(x=2.45, y=1.07, z=0.77),
            location=SimpleNamespace(x=0.0, y=0.0, z=0.7),
        ),
        get_control=lambda: SimpleNamespace(throttle=0.0, steer=0.0, brake=0.0, gear=1),
    )
    world = _world_with_route()
    world.get_actors.side_effect = lambda ids=None: (
        MagicMock() if ids is None else [ego]
    )
    world.get_vehicles_light_states.return_value = {}
    frame = [90]

    def snapshot() -> MagicMock:
        taken = MagicMock()
        taken.frame = frame[0]
        taken.timestamp.elapsed_seconds = frame[0] * _TICK_S
        state = SimpleNamespace(
            id=1,
            get_transform=lambda: SimpleNamespace(
                location=SimpleNamespace(x=0.5 * frame[0], y=0.0, z=0.0),
                rotation=SimpleNamespace(roll=0.0, pitch=0.0, yaw=0.0),
            ),
            get_velocity=lambda: SimpleNamespace(x=10.0, y=0.0, z=0.0),
            get_angular_velocity=lambda: SimpleNamespace(x=0.0, y=0.0, z=0.0),
            get_acceleration=lambda: SimpleNamespace(x=0.0, y=0.0, z=0.0),
        )
        taken.__iter__.side_effect = lambda: iter([state])
        return taken

    world.get_snapshot.side_effect = snapshot
    frame[0] = 89
    entity.on_scenario_start(world)

    def scenes() -> list[Any]:
        found = []
        for payload in client.renderer_payloads:
            data = carla_driver_pb2.CarlaRendererData.FromString(payload)
            scene = t4_scene_pb2.T4Scene.FromString(data.t4_scene)
            frames = np.frombuffer(scene.frame_indices.data, dtype="<i8")
            stamps = np.frombuffer(scene.timestamps_ns.data, dtype="<i8")
            found.append(dict(zip(frames.tolist(), stamps.tolist())))
        return found

    for frame[0] in range(90, 96):  # a run-up: the ego is told 0
        entity.on_tick(world, 0.0)
    run_up = scenes()
    # Drives on 90, 92 and 94, a row every 0.1 s back to the first tick.
    origin = 89 if carla_protocol else 90
    assert run_up == [
        {f: (f - origin) * 50_000_000 for f in range(first, last + 1, 2)}
        for first, last in ((90, 90), (90, 92), (90, 94))
    ]
    # The runner's own ticks (96..99), then the clock's first frame (100),
    # which the ego is not told of.
    for frame[0] in range(101, 108):
        entity.on_tick(world, (frame[0] - 100) * _TICK_S)
    run = scenes()[len(run_up) :]
    # Drives on 101, 103, 105 and 107, back to the run-up's rows (before 0;
    # the runner's ticks between are rows the ego is not on).
    origin = 89 if carla_protocol else 100
    assert run == [
        {
            f: (f - origin) * 50_000_000
            for f in range(last - 2 * ((last - 90) // 2), last + 1, 2)
        }
        for last in (101, 103, 105, 107)
    ]
    entity.on_scenario_end(world)


def test_the_scene_carries_the_first_lidars_sweep_or_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first LiDAR's sweep by its id: one with no sweep this step is
    left out of the sweeps, and the next LiDAR's is not taken for it (#2593)."""
    from carla_driver_interface.protocol import common_pb2, pack_lidar_sweep

    monkeypatch.setattr(CarlaDriverEntity, "_road_ahead_in_map", lambda self: None)
    entity, _ = _entity()
    live: Any = _FakeLiveScene()
    live.ticks.append((0.0, None))  # a tick recorded: a scene to ask for
    entity._t4 = live  # noqa: SLF001
    entity._lidars = [("top", None, None), ("rear", None, None)]  # type: ignore[list-item]  # noqa: SLF001

    def sweep(logical_id: str, n: int) -> Any:
        points = np.zeros((n, 4), dtype=np.float32)
        return pack_lidar_sweep(logical_id, 0, points, common_pb2.Pose())

    entity._t4_scene([sweep("rear", 3)])  # noqa: SLF001
    assert live.asked[-1]["lidar_points"] is None
    entity._t4_scene([sweep("rear", 3), sweep("top", 5)])  # noqa: SLF001
    points: Any = live.asked[-1]["lidar_points"]
    assert points.shape == (5, 4)


@pytest.mark.parametrize("asked", [True, False])
def test_the_scene_carries_the_steps_new_images_as_rendered(
    monkeypatch: pytest.MonkeyPatch, asked: bool
) -> None:
    """The pixels before the JPEG, each once, with how old it is -- and none
    without ``driver.t4_scene_cameras``."""
    from autoware_carla_scenario.entity.carla_driver_entity import _live_t4_scene
    from autoware_carla_scenario.sensor.carla_camera import CarlaCameraSensor

    frame = np.arange(192, dtype=np.uint8).reshape(8, 8, 3)
    monkeypatch.setattr(CarlaDriverEntity, "_road_ahead_in_map", lambda self: None)
    monkeypatch.setattr(CarlaCameraSensor, "latest_image", lambda self, at: (99, frame))
    entity, client = _entity(
        cameras=(DriverCameraConfig(logical_id="front"),),
        send_renderer_data=True,
        map_dir="/maps",
        t4_scene=True,
        t4_scene_cameras=asked,
    )
    live: Any = _FakeLiveScene()
    live.ticks.append((0.0, None))
    entity._t4 = live  # noqa: SLF001
    world = MagicMock()
    world.get_snapshot.return_value.frame = 100
    entity._world = world  # noqa: SLF001
    entity._attach_cameras(world, MagicMock())  # noqa: SLF001

    entity._submit_camera_frames()  # noqa: SLF001
    entity._t4_scene([])  # noqa: SLF001
    images = live.asked[-1]["camera_images"]
    if asked:
        (image,) = images
        assert (image.name, image.age_ns) == ("FRONT", 50_000_000)
        np.testing.assert_array_equal(image.image_bgr, frame)
    else:
        assert images == []
    models = _live_t4_scene(entity._config, -1.4).cameras  # noqa: SLF001
    assert [model.name for model in models] == (["FRONT"] if asked else [])

    # The same render again: nothing new on the next drive.
    entity._submit_camera_frames()  # noqa: SLF001
    entity._t4_scene([])  # noqa: SLF001
    assert live.asked[-1]["camera_images"] == []
    assert len(client.images) == 1


def test_route_to_keeps_the_routes_roads_and_the_goal_for_the_scenes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autoware_carla_scenario.coordinate import Lanelet2Pose
    from autoware_carla_scenario.entity import carla_driver_entity as module

    monkeypatch.setattr(module, "_route_lanelets", lambda start, stops: [10, 11, 12])
    monkeypatch.setattr(module, "_roads_of", lambda ids: {f"r{i}" for i in ids})
    monkeypatch.setattr(module, "_in_map_frame", lambda pose: (5.0, 6.0, 0.25, 7.0))
    entity, _ = _entity()
    entity.route_to(_world_with_route(), Lanelet2Pose(lanelet_id=12, s=0.0))

    assert entity._route_roads == {"r10", "r11", "r12"}  # noqa: SLF001
    assert entity._goal_in_map == (5.0, 6.0, 0.25, 7.0)  # noqa: SLF001


def test_the_scenarios_goal_keeps_its_lanelets_elevation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The goal's map-frame z rides along, so a scene does not put it at z 0
    below an elevated road (#2695)."""
    from autoware_carla_scenario import coordinate
    from autoware_carla_scenario.autoware_bridge.base import BridgePose
    from autoware_carla_scenario.coordinate import Lanelet2Pose
    from autoware_carla_scenario.entity import carla_driver_entity as module

    placed = BridgePose.from_rpy(x=5.0, y=6.0, z=42.5, roll=0.0, pitch=0.0, yaw=0.25)
    monkeypatch.setattr(coordinate, "to_map_frame", lambda pose: placed)
    goal = module._in_map_frame(Lanelet2Pose(lanelet_id=12, s=0.0))  # noqa: SLF001
    assert goal == pytest.approx((5.0, 6.0, 0.25, 42.5))


def test_the_route_line_is_made_once_and_anew_when_the_goal_is_routed_to_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autoware_carla_scenario.coordinate import Lanelet2Pose
    from autoware_carla_scenario.entity import carla_driver_entity as module

    routes = iter([[10, 11, 12], [10, 20, 21]])
    monkeypatch.setattr(module, "_route_lanelets", lambda start, stops: next(routes))
    monkeypatch.setattr(module, "_roads_of", lambda ids: {f"r{i}" for i in ids})
    made: list = []

    def route_line(carla_map: Any, ids: list, **_: Any) -> str:
        made.append(ids)
        return f"line{ids}"

    sent: list = []

    def road_ahead(*args: Any, **kwargs: Any) -> np.ndarray:
        sent.append(kwargs["route_line"])
        return np.zeros((0, 3))

    monkeypatch.setattr(module, "_route_line", route_line)
    monkeypatch.setattr(module, "_mission_route", lambda ids, line: None)
    monkeypatch.setattr(module, "route_waypoints_in_rig", road_ahead)
    entity, _ = _entity()
    world = _world_with_route()
    entity.route_to(world, Lanelet2Pose(lanelet_id=12, s=0.0))
    entity.on_scenario_start(world)
    entity._submit_route(entity.actor, MagicMock())  # noqa: SLF001
    # The goal overridden: the route is made again, from the ego's pose now.
    entity.route_to(world, Lanelet2Pose(lanelet_id=21, s=0.0))
    entity._submit_route(entity.actor, MagicMock())  # noqa: SLF001

    assert made == [[10, 11, 12], [10, 20, 21]]
    assert sent[-1] == "line[10, 20, 21]" and sent[-2] == "line[10, 11, 12]"


def test_the_mission_route_is_the_route_line_in_carlas_frame_made_anew_per_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autoware_carla_scenario.coordinate import Lanelet2Pose
    from autoware_carla_scenario.driver.observation import RouteLine
    from autoware_carla_scenario.entity import carla_driver_entity as module

    routes = iter([[10, 11], [10, 20], None])
    monkeypatch.setattr(module, "_route_lanelets", lambda start, stops: next(routes))
    monkeypatch.setattr(module, "_roads_of", lambda ids: {f"r{i}" for i in ids})
    lines = iter([RouteLine([(0.0, 1.0, 0.5), (4.0, 2.0, 0.5)]), None])
    monkeypatch.setattr(module, "_route_line", lambda carla_map, ids, **_: next(lines))
    monkeypatch.setattr(
        module, "route_waypoints_in_rig", lambda *a, **k: np.zeros((0, 3))
    )
    entity, _ = _entity()
    world = _world_with_route()
    entity.route_to(world, Lanelet2Pose(lanelet_id=11, s=0.0))
    assert entity.mission_route() is None
    # Made with the route line, the first time the road ahead is sent.
    entity.on_scenario_start(world)
    first = entity.mission_route()
    assert first is not None and first.lanelet_ids == (10, 11)
    # The local frame is CARLA's with y flipped: the log's is CARLA's.
    assert first.points == ((0.0, -1.0, 0.5), (4.0, -2.0, 0.5))
    entity._submit_route(entity.actor, MagicMock())  # noqa: SLF001
    assert entity.mission_route() is first
    # Routed anew: one the map cannot draw is still its lanelets.
    entity.route_to(world, Lanelet2Pose(lanelet_id=20, s=0.0))
    entity._submit_route(entity.actor, MagicMock())  # noqa: SLF001
    second = entity.mission_route()
    assert second is not None and second.lanelet_ids == (10, 20)
    assert second.points == ()
    # And no route to the next goal: none at all.
    entity.route_to(world, Lanelet2Pose(lanelet_id=30, s=0.0))
    assert entity.mission_route() is None


@pytest.mark.parametrize("offset", [1.0, 0.0])
def test_the_road_ahead_to_a_stop_off_the_centreline_ends_at_its_offset(
    monkeypatch: pytest.MonkeyPatch, offset: float
) -> None:
    """Routed to an ego stop ``offset`` m off the centreline, the policy is
    shown the road ahead ending there, not on the centreline (#3564); the run
    still records the route's lanes' centre line.  Without an offset the
    road ahead is the centre line itself."""
    from autoware_carla_scenario.coordinate import Lanelet2Pose
    from autoware_carla_scenario.driver.observation import RouteLine
    from autoware_carla_scenario.entity import carla_driver_entity as module
    from autoware_carla_scenario.route import active

    stop = Lanelet2Pose(lanelet_id=11, s=40.0, t=offset)
    monkeypatch.setattr(active, "_EGO_STOPS", (stop,))
    monkeypatch.setattr(module, "_route_lanelets", lambda start, stops: [10, 11])
    monkeypatch.setattr(module, "_roads_of", lambda ids: {f"r{i}" for i in ids})
    centre = RouteLine([(float(x), 0.0, 0.0) for x in range(0, 61, 10)])
    stops: list = []

    def route_line(carla_map: Any, ids: list, *, stop_s: Optional[float]) -> Any:
        stops.append(stop_s)
        return centre

    sent: list = []

    def road_ahead(*args: Any, **kwargs: Any) -> np.ndarray:
        sent.append(kwargs["route_line"])
        return np.zeros((0, 3))

    monkeypatch.setattr(module, "_route_line", route_line)
    monkeypatch.setattr(module, "route_waypoints_in_rig", road_ahead)
    entity, _ = _entity()
    world = _world_with_route()
    entity.route_to(world, stop)
    entity.on_scenario_start(world)
    entity._submit_route(entity.actor, MagicMock())  # noqa: SLF001

    assert stops == [40.0]
    line = sent[-1]
    if offset == 0.0:
        assert line is centre
    else:
        # The local frame's y is to the left.
        assert line.points[-1] == pytest.approx((60.0, offset, 0.0))
        assert line.at(30.0) == pytest.approx((30.0, 0.0, 0.0))
    route = entity.mission_route()
    assert route is not None
    assert route.points == tuple((x, -y, z) for x, y, z in centre.points)


def test_the_road_ahead_to_an_offset_stop_on_the_fixture_map_ends_at_it() -> None:
    """On the fixture map the road ahead to a stop 1 m off its lanelet's
    centreline ends where the stop's lane pose is in CARLA's world (#3564)."""
    from autoware_carla_scenario.coordinate import Lanelet2Pose, to_carla_location
    from autoware_carla_scenario.coordinate.map_manager import MapManager
    from autoware_carla_scenario.entity import carla_driver_entity as module

    data = Path(__file__).resolve().parents[3] / "data"
    MapManager._instance = None  # put back by _map_manager_left_as_found
    mm = MapManager()
    mm.initialize(data / "nishishinjuku_carla.xodr", data / "nishishinjuku.osm")
    graph = mm.routing_graph
    checked = 0
    for first in sorted(mm.lanelet_map.laneletLayer, key=lambda la: la.id):
        nxt = graph.following(first)
        if not nxt:
            continue
        last = sorted(nxt, key=lambda la: la.id)[0]
        length = module._lanelet_length(last)  # noqa: SLF001
        if length < 30.0:
            continue
        ids = [int(first.id), int(last.id)]
        stop_s = length / 2
        centre = module._route_line(MagicMock(), ids, stop_s=stop_s)  # noqa: SLF001
        assert centre is not None
        for offset in (1.0, -1.0):
            line = module._road_ahead_line(centre, offset)  # noqa: SLF001
            assert line is not None
            at = to_carla_location(Lanelet2Pose(ids[-1], stop_s, t=offset))
            x, y, _z = line.points[-1]
            assert math.hypot(x - at.x, -y - at.y) < 0.1
            # A good way back, before the lead-in, still the centre line.
            back = centre.length_m - 30.0
            assert line.at(back) == pytest.approx(centre.at(back))
        checked += 1
        if checked == 5:
            break
    assert checked == 5


def test_the_road_aheads_far_end_heads_along_its_last_half_metre() -> None:
    from autoware_carla_scenario.entity.carla_driver_entity import _far_end

    road = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [10.0, 10.1]])
    end = _far_end(road)
    assert end is not None
    x, y, yaw = end
    assert (x, y) == (10.0, 10.1) and yaw == pytest.approx(math.pi / 2)
    assert _far_end(np.array([[0.0, 0.0], [0.1, 0.0]])) is None
    assert _far_end(None) is None


def test_the_road_ahead_is_put_on_the_map_as_the_policy_was_told_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autoware_carla_scenario.coordinate.map_manager import MapManager

    mm = SimpleNamespace(mgrs_offset=(100.0, 200.0))
    monkeypatch.setattr(MapManager, "get_instance", classmethod(lambda cls: mm))
    entity, _ = _entity()
    pose = Pose.from_xyz_yaw(109.887769185, 0.810520982, 0.0, math.pi / 2)
    entity._road_ahead = (pose, np.array([[1.4000001, 0.0, 0.0]]))  # noqa: SLF001
    points, origin = entity._road_ahead_in_map()  # noqa: SLF001
    # Single precision, as the egodriver observations carry them.
    x32, y32 = float(np.float32(109.887769185)), float(np.float32(0.810520982))
    np.testing.assert_allclose(origin, [x32 + 100.0, y32 + 200.0], rtol=0, atol=1e-9)
    assert origin[0] != 109.887769185 + 100.0
    np.testing.assert_allclose(
        points,
        [[x32 + 100.0, y32 + float(np.float32(1.4000001)) + 200.0]],
        rtol=0,
        atol=1e-6,
    )


@pytest.mark.skipif(
    "HAZARD" not in TurnIndicator.__members__, reason="requires CDI hazard lights"
)
def test_hazard_switches_on_both_indicators() -> None:
    entity, _ = _entity(turn_indicators=(TurnIndicator["HAZARD"],))
    actor = entity.actor
    assert actor is not None
    set_to = _light_states(actor, _LOW_BEAM)
    world = _world_with_route()
    entity.on_scenario_start(world)
    entity.on_tick(world, 0.0)
    assert set_to == [_LOW_BEAM | _LEFT_BLINKER | _RIGHT_BLINKER]


def test_trajectory_mode_rejects_a_single_future_pose(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    entity, client = _entity(
        carla_protocol=True,
        t4_scene=True,
        send_renderer_data=True,
        map_dir=str(tmp_path),
    )
    world = _world_with_route()
    monkeypatch.setattr(entity, "_write_map", lambda: None)
    entity.on_scenario_start(world)
    monkeypatch.setattr(
        entity, "_renderer_data", lambda observation, step: (b"scene", 10, None)
    )
    payload = _single_pose_plan(10)
    monkeypatch.setattr(
        client,
        "drive",
        lambda *_: DriveOutcome(Trajectory.empty(), planning_output=payload),
    )
    with pytest.raises(ValueError, match="at least two future poses"):
        entity.on_tick(world, 0.0)


@pytest.mark.parametrize("stamp", [50_000_000, 49_000_000])
def test_plan_and_control_use_the_request_clock_without_a_scene(
    monkeypatch: pytest.MonkeyPatch, stamp: int
) -> None:
    entity, client = _entity(output_mode="control", t4_scene=False)
    world = _world_with_route()
    entity.on_scenario_start(world)
    monkeypatch.setattr(
        client,
        "drive",
        lambda *_: DriveOutcome(
            Trajectory.empty(),
            planning_output=_single_pose_plan(stamp),
            control_output=ControlOutput(50_000_000, 0.0, 2.0),
        ),
    )
    if stamp != 50_000_000:
        with pytest.raises(ValueError, match="PlanningOutput timestamp"):
            entity.on_tick(world, 0.0)
        return
    entity.on_tick(world, 0.0)
    assert entity.debug_control_output() is not None
    assert entity.debug_markers() is not None


@pytest.mark.parametrize("override", [0, 1, 3])
def test_held_plan_lights_are_applied_on_the_first_active_control_tick(
    monkeypatch: pytest.MonkeyPatch, override: int, tmp_path: Path
) -> None:
    from t4scene.protobuf import planning_output_pb2

    entity, client = _entity(
        output_mode="control",
        warmup_s=0.05,
        policy_timestep_s=0.05,
        planning_timestep_s=0.1,
        send_renderer_data=True,
        t4_scene=True,
        map_dir=str(tmp_path),
    )
    actor = entity.actor
    assert isinstance(actor, MagicMock)
    actor.id, actor.type_id = 1, "vehicle.lincoln.mkz"
    _placed(actor)
    entity.set_initial_speeds({1: 2.0})
    world, _ = _warmup_world()
    monkeypatch.setattr(entity, "_write_map", lambda: None)
    entity.on_scenario_start(world)
    monkeypatch.setattr(
        entity,
        "_renderer_data",
        lambda obs, _: (b"scene", obs.timestamp_us * 1000, None),
    )
    plan = planning_output_pb2.PlanningOutput.FromString(_single_pose_plan(0))
    plan.turn_indicator = 2

    def decide(now: int, *args: Any) -> DriveOutcome:
        return DriveOutcome(
            Trajectory.empty(),
            planning_output=plan.SerializeToString() if now == 0 else b"",
            turn_indicator=override if now else 0,
            control_output=ControlOutput(now * 1000, 0.0, 2.0),
        )

    monkeypatch.setattr(client, "drive", decide)
    entity.on_tick(world, 0.0)
    assert entity.turn_indicator == TurnIndicator.NO_COMMAND
    entity.on_tick(world, _TICK_S)
    assert entity.turn_indicator == (override or TurnIndicator.ENABLE_LEFT)


def test_no_scene_command_must_match_the_request_clock() -> None:
    entity, _ = _entity(
        output_mode="control", control_outputs=(ControlOutput(0, 0, 2),)
    )
    world = _world_with_route()
    entity.on_scenario_start(world)
    with pytest.raises(RuntimeError, match="request time 50000000 ns"):
        entity.on_tick(world, 0.0)
    actor = entity.actor
    assert isinstance(actor, MagicMock)
    actor.apply_ackermann_control.assert_not_called()


@pytest.mark.parametrize("indicator", [0, 1, 2, 3, 4])
def test_plan_turn_indicator_and_carla_command(
    monkeypatch: pytest.MonkeyPatch, indicator: int
) -> None:
    from t4scene.protobuf import planning_output_pb2

    entity, client = _entity(output_mode="control")
    world = _world_with_route()
    entity.on_scenario_start(world)
    monkeypatch.setattr(entity, "_renderer_data", lambda *_: (b"scene", 10, None))
    plan = planning_output_pb2.PlanningOutput.FromString(_single_pose_plan(10))
    plan.turn_indicator = 2
    monkeypatch.setattr(
        client,
        "drive",
        lambda *_: DriveOutcome(
            Trajectory.empty(),
            planning_output=plan.SerializeToString(),
            turn_indicator=indicator,
            control_output=ControlOutput(10, 0.0, 2.0),
        ),
    )
    entity.on_tick(world, 0.0)
    assert entity.turn_indicator == (indicator or TurnIndicator.ENABLE_LEFT)


def _straight_lanelet(
    lanelet_id: int, x0: float, x1: float, y: float
) -> SimpleNamespace:
    points = [SimpleNamespace(x=x0 + (x1 - x0) * k / 8, y=y, z=0.0) for k in range(9)]
    return SimpleNamespace(id=lanelet_id, centerline=points)


def _lane_change_map() -> Tuple[SimpleNamespace, SimpleNamespace]:
    """Lanelets 1 and 2 side by side (0 to 40 m, y 0 and 3.5); 3 follows 2."""
    layer = {
        1: _straight_lanelet(1, 0.0, 40.0, 0.0),
        2: _straight_lanelet(2, 0.0, 40.0, 3.5),
        3: _straight_lanelet(3, 40.0, 80.0, 3.5),
    }
    follows = {1: [], 2: [layer[3]], 3: []}
    graph = SimpleNamespace(following=lambda lanelet: follows[lanelet.id])
    return SimpleNamespace(laneletLayer=layer), graph


def test_a_route_with_a_lane_change_is_grouped_by_the_lanes_side_by_side() -> None:
    from autoware_carla_scenario.entity.carla_driver_entity import _abreast_groups

    lanelet_map, graph = _lane_change_map()
    assert _abreast_groups([1, 2, 3], graph, lanelet_map) == [[1, 2], [3]]
    assert _abreast_groups([2, 3], graph, lanelet_map) == [[2], [3]]


def test_a_lane_change_at_the_start_of_the_route_starts_on_the_route_lane() -> None:
    from autoware_carla_scenario.entity.carla_driver_entity import _from_the_route_lane

    # The ego starts on 1, beside its route's 2: the road ahead is 2's lane,
    # so the policy sees itself a lane off its route and changes lanes itself.
    assert _from_the_route_lane([[1, 2], [3]]) == [[2], [3]]
    # A lane change further on still moves across.
    assert _from_the_route_lane([[4], [1, 2], [3]]) == [[4], [1, 2], [3]]
    assert _from_the_route_lane([]) == []


def test_the_route_line_moves_across_a_lane_change_rather_than_jumping_back() -> None:
    from autoware_carla_scenario.entity.carla_driver_entity import _across

    lanelet_map, _graph = _lane_change_map()
    line = _across([1, 2], lanelet_map)
    xs = [p[0] for p in line]
    ys = [p[1] for p in line]
    # Forward all the way: no jump back to where lanelet 2 starts.
    assert all(b >= a for a, b in zip(xs, xs[1:]))
    assert xs[0] == pytest.approx(0.0) and xs[-1] == pytest.approx(40.0)
    # On lanelet 1 at the start, on lanelet 2 at the end, moving over in between.
    assert ys[0] == pytest.approx(0.0) and ys[-1] == pytest.approx(3.5)
    assert all(b >= a - 1e-9 for a, b in zip(ys, ys[1:]))
    assert 0.0 < ys[len(ys) // 2] < 3.5
    # A lanelet on its own is its centreline.
    assert _across([3], lanelet_map) == [(40.0 + 5.0 * k, 3.5, 0.0) for k in range(9)]


def test_a_lane_change_is_always_taken_up() -> None:
    """The policy is asked for an offset, so the request is never refused
    (``change_lane`` answers ``True``) and the action waits on it (#2898)."""
    from autoware_carla_scenario.traffic import LaneChangeDirection

    entity, _client = _entity()
    assert entity.change_lane(None, LaneChangeDirection.LEFT) is True  # type: ignore[arg-type]


def test_a_velocity_limit_set_in_the_init_phase_reaches_the_session() -> None:
    # The runner runs the init actions before on_scenario_start: a set_speed
    # there is the limit the policy drives under from its first step.
    entity, _ = _entity()
    world = _world_with_route()
    entity.set_desired_speed(world, 36.0)
    entity.on_scenario_start(world)
    assert entity._velocity_limit_mps == pytest.approx(10.0)


def test_a_retry_drops_the_last_attempt_s_velocity_limit() -> None:
    entity, _ = _entity()
    world = _world_with_route()
    entity.on_scenario_start(world)
    entity.set_desired_speed(world, 36.0)
    entity.on_scenario_end(world)
    entity.on_scenario_start(world)
    assert entity._velocity_limit_mps is None


def _drive_m(entity: CarlaDriverEntity, metres: float, speed_mps: float = 10.0) -> None:
    """Count *metres* of driving at *speed_mps* on the entity's odometer."""
    actor = entity._vehicle
    assert actor is not None
    actor.get_velocity.return_value = SimpleNamespace(x=speed_mps, y=0.0, z=0.0)
    step_m = speed_mps * entity._config.simulation_timestep_s
    for _ in range(int(round(metres / step_m))):
        entity._advance_shift(actor)


def _init_phase_lane_change(
    entity: CarlaDriverEntity, world: MagicMock, start_after_m: float
) -> None:
    """One attempt's init phase asking for a lane change, then its start."""
    from autoware_carla_scenario.traffic import LaneChangeDirection

    entity.change_lane(world, LaneChangeDirection.LEFT, start_after_m, 30.0)
    entity.on_scenario_start(world)


@pytest.mark.parametrize("start_after_m", [0.0, 20.0])
def test_an_init_phase_lane_change_counts_from_the_scenario_start(
    start_after_m: float,
) -> None:
    # The init phase runs before on_scenario_start and drives nothing the
    # odometer counts: its lane change starts start_after_m into the run.
    entity, _ = _entity()
    world = _world_with_route()
    _init_phase_lane_change(entity, world, start_after_m)
    assert entity._shift is not None
    assert entity._shift.start_m == pytest.approx(start_after_m)
    _drive_m(entity, start_after_m - 1.0 if start_after_m else 0.0)
    assert entity._lateral_offset_m == 0.0
    _drive_m(entity, 5.0 if start_after_m else 15.0)
    assert entity._lateral_offset_m > 0.0


@pytest.mark.parametrize("start_after_m", [0.0, 20.0])
def test_a_retry_s_init_phase_lane_change_counts_from_its_own_start(
    start_after_m: float,
) -> None:
    # The last attempt's driving is no distance towards this one's lane
    # change (#4611): it starts start_after_m into the retry, as the first
    # attempt's did.
    entity, _ = _entity()
    world = _world_with_route()
    _init_phase_lane_change(entity, world, start_after_m)
    _drive_m(entity, 500.0)
    assert entity._shift is None
    entity.on_scenario_end(world)

    _init_phase_lane_change(entity, world, start_after_m)
    assert entity._odometer_m == 0.0
    assert entity._shift is not None
    assert entity._shift.start_m == pytest.approx(start_after_m)
    _drive_m(entity, start_after_m - 1.0 if start_after_m else 0.0)
    assert entity._lateral_offset_m == 0.0
    _drive_m(entity, 5.0 if start_after_m else 15.0)
    assert entity._lateral_offset_m > 0.0


@pytest.mark.parametrize(
    ("offset", "side"),
    [(1.0, TurnIndicator.ENABLE_LEFT), (-1.0, TurnIndicator.ENABLE_RIGHT)],
)
def test_pulling_in_to_a_stop_off_the_centre_is_signalled(
    offset: float, side: TurnIndicator
) -> None:
    """A place to stop off the centreline is eased over to, no lane change for
    the policy to signal: the entity lights that side's indicator from a
    little before it, and puts it out once the ego is there."""
    from autoware_carla_scenario.entity import carla_driver_entity as module

    entity, _ = _entity()
    entity._route_stop_offset_m = offset  # noqa: SLF001
    seen = []
    for to_stop in (80.0, module._PULL_IN_SIGNAL_M - 1.0, 15.0, 5.0, 2.0, 0.5):
        entity._to_stop_m = to_stop  # noqa: SLF001
        command = entity._pull_in_indicator()  # noqa: SLF001
        if command != TurnIndicator.NO_COMMAND:
            # As the ego shows it, once lit.
            entity._turn_indicator = command  # noqa: SLF001
        seen.append(command)
    assert seen == [
        TurnIndicator.NO_COMMAND,
        side,
        TurnIndicator.NO_COMMAND,
        TurnIndicator.NO_COMMAND,
        TurnIndicator.DISABLE,
        TurnIndicator.NO_COMMAND,
    ]


def test_a_stop_on_the_centre_or_no_stop_is_not_signalled() -> None:
    entity, _ = _entity()
    entity._to_stop_m = None  # noqa: SLF001
    assert entity._pull_in_indicator() == TurnIndicator.NO_COMMAND  # noqa: SLF001


def test_a_pull_in_signal_put_out_by_the_policy_is_lit_again() -> None:
    """The policy's own commands win the step they are given; the pull-in
    signal is lit again the next step it asks for none."""
    entity, _ = _entity()
    entity._route_stop_offset_m = 1.0  # noqa: SLF001
    entity._to_stop_m = 10.0  # noqa: SLF001
    assert entity._pull_in_indicator() == TurnIndicator.ENABLE_LEFT  # noqa: SLF001
    entity._turn_indicator = TurnIndicator.DISABLE  # noqa: SLF001
    assert entity._pull_in_indicator() == TurnIndicator.ENABLE_LEFT  # noqa: SLF001


def test_a_pull_in_does_not_signal_over_an_indicator_the_policy_keeps() -> None:
    """A policy's NO_COMMAND keeps what it lit: a right turn under way near a
    stop off to the left is not signalled over, and once the policy puts it
    out the pull-in is signalled."""
    entity, _ = _entity()
    entity._route_stop_offset_m = 1.0  # noqa: SLF001
    entity._to_stop_m = 10.0  # noqa: SLF001
    entity._turn_indicator = TurnIndicator.ENABLE_RIGHT  # noqa: SLF001
    assert entity._pull_in_indicator() == TurnIndicator.NO_COMMAND  # noqa: SLF001
    entity._turn_indicator = TurnIndicator.DISABLE  # noqa: SLF001
    assert entity._pull_in_indicator() == TurnIndicator.ENABLE_LEFT  # noqa: SLF001


def test_a_pull_in_signal_is_put_out_when_routed_on_before_the_stop(
    _lane_routes: dict,
) -> None:
    """An ego held short of its stop and routed on from there does not leave
    with the pull-in signal on."""
    from autoware_carla_scenario.coordinate import Lanelet2Pose

    entity, _ = _entity()
    entity._route_stop_offset_m = 1.0  # noqa: SLF001
    entity._to_stop_m = 5.0  # noqa: SLF001
    assert entity._pull_in_indicator() == TurnIndicator.ENABLE_LEFT  # noqa: SLF001
    entity._turn_indicator = TurnIndicator.ENABLE_LEFT  # noqa: SLF001
    entity.route_to(_world_with_route(), Lanelet2Pose(lanelet_id=12, s=0.0))
    assert entity._pending_indicator is not None  # noqa: SLF001
    assert entity._pending_indicator[0] == TurnIndicator.DISABLE  # noqa: SLF001
    assert entity._pull_in_indicator() == TurnIndicator.NO_COMMAND  # noqa: SLF001
