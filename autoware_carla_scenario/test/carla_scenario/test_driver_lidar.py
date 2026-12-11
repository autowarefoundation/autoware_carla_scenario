"""LiDAR for a driver policy: the sensor, the rig frame, and the payload it rides in."""

from __future__ import annotations

import logging
import threading
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from carla_driver_interface.protocol import carla_driver_pb2, pack_lidar_sweep
from autoware_carla_scenario.driver.base import DriverClientConfig, DriverLidarConfig
from autoware_carla_scenario.driver.geometry import Pose
from autoware_carla_scenario.driver.observation import (
    lidar_points_to_rig,
    sensor_pose_in_rig,
)
from autoware_carla_scenario.driver.renderer import RendererDataBuilder
from autoware_carla_scenario.sensor import carla_lidar
from autoware_carla_scenario.sensor.carla_lidar import CarlaLidarSensor
from autoware_carla_scenario.sensor.lidar_weather import (
    FOG_REFERENCE_SCALE,
    LidarWeather,
    apply_weather,
)

from .test_driver_renderer import _ego, _world

# ---------------------------------------------------------------------------
# Rig frame
# ---------------------------------------------------------------------------


def test_a_level_mount_mirrors_y_and_lifts_by_the_mount_height() -> None:
    pose = sensor_pose_in_rig(0.5, 0.0, 2.0, 0.0, 0.0, 0.0, rear_axle_offset_m=-1.5)
    raw = np.array([[10.0, 3.0, -1.0, 0.25]], dtype=np.float32)  # CARLA: y right

    rig = lidar_points_to_rig(raw, pose)

    # x shifts by the mount and the actor->rig offset; y flips; z lifts.
    np.testing.assert_allclose(rig[0], [10.0 + 0.5 + 1.5, -3.0, 1.0, 0.25], atol=1e-6)
    assert rig.dtype == np.float32


def test_a_yawed_mount_rotates_the_sweep_the_way_carla_would() -> None:
    # CARLA yaw +90 degrees turns the sensor to the vehicle's right, so a point
    # straight ahead of the sensor lies on the rig's right: -y.
    pose = sensor_pose_in_rig(0.0, 0.0, 0.0, 0.0, 0.0, 90.0, rear_axle_offset_m=0.0)
    rig = lidar_points_to_rig(np.array([[5.0, 0.0, 0.0, 1.0]], dtype=np.float32), pose)
    np.testing.assert_allclose(rig[0, :3], [0.0, -5.0, 0.0], atol=1e-5)


def test_a_rolled_mount_puts_a_point_below_the_sensor_on_the_ground() -> None:
    # Rolled 180 degrees (mounted upside down), the sensor's "up" is the ground.
    pose = sensor_pose_in_rig(0.0, 0.0, 2.0, 180.0, 0.0, 0.0, rear_axle_offset_m=0.0)
    rig = lidar_points_to_rig(np.array([[0.0, 0.0, 2.0, 1.0]], dtype=np.float32), pose)
    np.testing.assert_allclose(rig[0, :3], [0.0, 0.0, 0.0], atol=1e-5)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_lidar_config_rejects_an_inverted_field_of_view() -> None:
    with pytest.raises(ValueError, match="lower_fov_deg"):
        DriverLidarConfig(upper_fov_deg=-30.0, lower_fov_deg=10.0)


@pytest.mark.parametrize(
    "field",
    [
        "channels",
        "points_per_second",
        "noise_seed",
        "range_m",
        "upper_fov_deg",
        "lower_fov_deg",
        "dropoff_general_rate",
        "weather_noise",
        "fog_density_scale",
        "position_x",
        "position_y",
        "position_z",
        "roll",
        "pitch",
        "yaw",
    ],
)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_lidar_config_rejects_non_finite_numbers(field: str, value: float) -> None:
    """A NaN fails every comparison, so ``range_m=nan`` used to pass (#1391)."""
    changes: dict[str, Any] = {field: value}
    with pytest.raises(ValueError, match=f"LiDAR {field} must be finite"):
        DriverLidarConfig(**changes)


@pytest.mark.parametrize("rate", [45, 45.0, -0.1, 1.01])
def test_a_dropoff_rate_that_is_no_fraction_is_refused(rate: float) -> None:
    """CARLA drops that fraction of points: 45 emptied every sweep and a
    negative rate dropped none, both silently (#1767)."""
    match = r"LiDAR dropoff_general_rate must be in \[0, 1\], got "
    with pytest.raises(ValueError, match=f"^{match}"):
        DriverLidarConfig(dropoff_general_rate=rate)
    # Read from the driver, the entry is named (#2228).
    with pytest.raises(
        ValueError, match=rf"^driver\.lidars\[0\] \('lidar_top'\): {match}"
    ):
        DriverClientConfig.from_mapping({"lidars": [{"dropoff_general_rate": rate}]})


@pytest.mark.parametrize("rate", [0, 0.0, 0.45, 1, 1.0])
def test_a_dropoff_rate_from_0_to_1_is_accepted(rate: float) -> None:
    assert DriverLidarConfig(dropoff_general_rate=rate).dropoff_general_rate == rate
    config = DriverClientConfig.from_mapping(
        {"lidars": [{"dropoff_general_rate": rate}]}
    )
    assert config.lidars[0].dropoff_general_rate == rate


@pytest.mark.parametrize("field", ["channels", "points_per_second", "noise_seed"])
def test_a_nan_from_yaml_in_an_int_field_is_refused(field: str) -> None:
    """``checked_options`` does not coerce, so ``channels: .nan`` arrives a float."""
    with pytest.raises(ValueError, match=f"LiDAR {field} must be finite"):
        DriverClientConfig.from_mapping({"lidars": [{field: float("nan")}]})


@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [
        ("channels", 64.0, 64),
        ("channels", np.int64(32), 32),
        # YAML reads 1.2e6 as a float.
        ("points_per_second", 1.2e6, 1_200_000),
        ("points_per_second", np.int32(600_000), 600_000),
        ("noise_seed", 3.0, 3),
    ],
)
def test_a_whole_number_count_is_kept_as_an_int(
    field: str, value: Any, expected: int
) -> None:
    """CARLA's int attributes take "64.0" (atoi), so 64.0 worked: it still
    does, and CARLA is handed "64" (#1472)."""
    for config in (
        DriverLidarConfig(**{field: value}),
        DriverClientConfig.from_mapping({"lidars": [{field: value}]}).lidars[0],
    ):
        assert type(getattr(config, field)) is int
        assert getattr(config, field) == expected


@pytest.mark.parametrize("field", ["channels", "points_per_second"])
@pytest.mark.parametrize("value", [64.5, True, "64", None])
def test_a_count_that_is_no_whole_number_is_refused(field: str, value: Any) -> None:
    """Not truncated to 64 or 1 (#1472)."""
    with pytest.raises(ValueError, match=f"^LiDAR {field} must be a whole number"):
        DriverLidarConfig(**{field: value})
    if value is None:
        # From a mapping, null is the default (#2228).
        config = DriverClientConfig.from_mapping({"lidars": [{field: value}]})
        assert getattr(config.lidars[0], field) == getattr(DriverLidarConfig(), field)
        return
    with pytest.raises(
        ValueError,
        match=rf"^driver\.lidars\[0\] \('lidar_top'\): LiDAR {field} must be a whole",
    ):
        DriverClientConfig.from_mapping({"lidars": [{field: value}]})


@pytest.mark.parametrize("seed", [1.9, 0.5, True, False, "3"])
def test_a_noise_seed_that_is_no_whole_number_is_refused(seed: Any) -> None:
    """Only finite and not negative was checked, so 1.9 and True seeded the
    noise as 1 (#1445)."""
    with pytest.raises(ValueError, match="^LiDAR noise_seed must be a whole number"):
        DriverLidarConfig(noise_seed=seed)
    with pytest.raises(
        ValueError, match=r"^driver\.lidars\[0\] .*: LiDAR noise_seed must be a whole"
    ):
        DriverClientConfig.from_mapping({"lidars": [{"noise_seed": seed}]})


def test_a_whole_float_noise_seed_is_that_seed() -> None:
    from autoware_carla_scenario.seed import resolve_seed

    assert resolve_seed(DriverLidarConfig(noise_seed=3.0).noise_seed) == 3  # type: ignore[arg-type]


def test_lidar_logical_ids_must_be_unique() -> None:
    with pytest.raises(ValueError, match="unique"):
        DriverClientConfig(lidars=(DriverLidarConfig(), DriverLidarConfig()))


def test_lidars_and_map_build_from_a_mapping() -> None:
    config = DriverClientConfig.from_mapping(
        {
            "lidars": [{"logical_id": "lidar_top", "channels": 32, "position_z": 1.9}],
            "map_dir": "/maps",
            "map_formats": ["lanelet2", "opendrive"],
        }
    )
    assert config.lidars == (
        DriverLidarConfig(logical_id="lidar_top", channels=32, position_z=1.9),
    )
    assert config.map_dir == "/maps"
    assert config.map_formats == ("lanelet2", "opendrive")
    with pytest.raises(ValueError, match="Unknown DriverLidarConfig"):
        DriverClientConfig.from_mapping({"lidars": [{"rotation_frequency": 10.0}]})


# ---------------------------------------------------------------------------
# Sensor
# ---------------------------------------------------------------------------


def _measurement(frame: int, n: int = 3) -> SimpleNamespace:
    points = np.full((n, 4), float(frame), dtype=np.float32)
    return SimpleNamespace(frame=frame, raw_data=points.tobytes())


def test_the_sweep_of_the_frame_asked_for_is_taken_and_the_backlog_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(carla_lidar, "_SWEEP_TIMEOUT", 0.05)
    lidar = CarlaLidarSensor(DriverLidarConfig())
    for frame in (10, 11):
        lidar._receive(_measurement(frame))  # noqa: SLF001

    sweep = lidar.get_sweep(11)
    assert sweep is not None and sweep.shape == (3, 4) and sweep[0, 0] == 11.0
    # Nothing for frame 12 arrives: told nothing rather than the past.
    assert lidar.get_sweep(12) is None
    # A newer sweep than asked for is still this tick's best answer.
    lidar._receive(_measurement(14))  # noqa: SLF001
    sweep = lidar.get_sweep(13)
    assert sweep is not None and sweep[0, 0] == 14.0


def test_between_sweeps_the_newest_is_taken_with_its_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(carla_lidar, "_SWEEP_TIMEOUT", 0.05)
    lidar = CarlaLidarSensor(DriverLidarConfig(), sweep_interval_s=0.1)
    assert lidar.sweep_interval_ticks == 2
    lidar._receive(_measurement(10))  # noqa: SLF001
    sweep = lidar.latest_sweep(10)
    assert sweep is not None and sweep[0] == 10
    # The tick after: no sweep is due, the one of frame 10 is the newest.
    sweep = lidar.latest_sweep(11)
    assert sweep is not None and sweep[0] == 10 and sweep[1][0, 0] == 10.0
    # Two ticks on, one is due and waited for.
    lidar._receive(_measurement(12))  # noqa: SLF001
    sweep = lidar.latest_sweep(12)
    assert sweep is not None and sweep[0] == 12


def test_a_sweep_a_tick_off_the_policy_is_still_this_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(carla_lidar, "_SWEEP_TIMEOUT", 0.05)
    lidar = CarlaLidarSensor(DriverLidarConfig(), sweep_interval_s=0.1)
    for frame in (10, 12):
        lidar._receive(_measurement(frame))  # noqa: SLF001
    sweep = lidar.latest_sweep(13)
    assert sweep is not None and sweep[0] == 12
    # Nothing comes for frame 14: by 15 the sweep of 12 is an interval old.
    assert lidar.latest_sweep(15) is None


def test_the_sweep_interval_is_whole_ticks() -> None:
    with pytest.raises(ValueError, match="sweep_interval_s"):
        CarlaLidarSensor(DriverLidarConfig(), sweep_interval_s=0.07)
    with pytest.raises(ValueError, match="sweep_interval_s"):
        CarlaLidarSensor(DriverLidarConfig(), sweep_interval_s=0.0)


def test_the_listener_hands_the_measurement_to_receive() -> None:
    lidar = CarlaLidarSensor(DriverLidarConfig())
    lidar._on_sensor_data(_measurement(7))  # type: ignore[arg-type]  # noqa: SLF001
    assert lidar._sweeps.get_nowait()[0] == 7  # noqa: SLF001


def test_sweeps_nobody_reads_stay_bounded_and_the_newest_is_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sweeps arriving before the first read drop the oldest, never the newest (#983)."""
    monkeypatch.setattr(carla_lidar, "_SWEEP_TIMEOUT", 0.05)
    lidar = CarlaLidarSensor(DriverLidarConfig())
    for frame in range(1, 101):
        lidar._receive(_measurement(frame))  # noqa: SLF001
        assert 0 < lidar._sweeps.qsize() <= lidar._sweeps.maxsize  # noqa: SLF001
    sweep = lidar.latest_sweep(100)
    assert sweep is not None and sweep[0] == 100 and sweep[1][0, 0] == 100.0


def test_a_sweep_due_survives_sweeps_faster_than_the_policy_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a sweep every tick read every fourth tick, each read gets the newest."""
    monkeypatch.setattr(carla_lidar, "_SWEEP_TIMEOUT", 0.05)
    lidar = CarlaLidarSensor(DriverLidarConfig())
    for step in range(5):
        for frame in range(4 * step + 1, 4 * step + 5):
            lidar._receive(_measurement(frame))  # noqa: SLF001
        sweep = lidar.latest_sweep(4 * step + 4)
        assert sweep is not None and sweep[0] == 4 * step + 4


def test_a_sweep_delivered_late_does_not_push_out_the_newest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(carla_lidar, "_SWEEP_TIMEOUT", 0.05)
    lidar = CarlaLidarSensor(DriverLidarConfig())
    for frame in (10, 12, 11):
        lidar._receive(_measurement(frame))  # noqa: SLF001
    sweep = lidar.latest_sweep(12)
    assert sweep is not None and sweep[0] == 12


def test_a_due_sweep_that_never_comes_costs_one_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A LiDAR that stops delivering waited the whole timeout on every read (#2018)."""
    monkeypatch.setattr(carla_lidar, "_SWEEP_TIMEOUT", 0.01)
    lidar = CarlaLidarSensor(DriverLidarConfig())
    lidar._receive(_measurement(10))  # noqa: SLF001
    assert lidar.latest_sweep(10) is not None
    # Nothing on 11: one wait, then the stale sweep is not handed out ...
    assert lidar.latest_sweep(11) is None
    # ... and the reads after do not wait for one again, even a sweep a tick.
    monkeypatch.setattr(carla_lidar, "_SWEEP_TIMEOUT", 60.0)
    started = time.monotonic()
    for frame in (12, 13, 14):
        assert lidar.latest_sweep(frame) is None
    assert time.monotonic() - started < 0.5
    # Once a sweep comes, it is taken, and the next one due is waited for.
    lidar._receive(_measurement(15))  # noqa: SLF001
    sweep = lidar.latest_sweep(15)
    assert sweep is not None and sweep[0] == 15
    monkeypatch.setattr(carla_lidar, "_SWEEP_TIMEOUT", 0.05)
    started = time.monotonic()
    assert lidar.latest_sweep(16) is None
    assert time.monotonic() - started >= 0.04


def test_the_first_read_waits_for_no_sweep_carla_cannot_have_taken(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A LiDAR sweeping every other tick waited 1 s on its first read and warned
    of a sweep skipped (#2228): attached on frame 100, CARLA first sweeps on
    102, an interval later, so the first read, on 101, has nothing due."""
    monkeypatch.setattr(carla_lidar, "_SWEEP_TIMEOUT", 5.0)
    lidar = CarlaLidarSensor(DriverLidarConfig(), sweep_interval_s=0.1)
    with caplog.at_level("WARNING", logger=carla_lidar.__name__):
        started = time.monotonic()
        assert lidar.latest_sweep(101) is None
        assert time.monotonic() - started < 0.5
    assert "skipped" not in caplog.text
    # The first sweep, on 102, is due: waited for while it is on its way.
    timer = threading.Timer(0.05, lidar._receive, (_measurement(102),))  # noqa: SLF001
    timer.start()
    try:
        sweep = lidar.latest_sweep(102)
    finally:
        timer.join()
    assert sweep is not None and sweep[0] == 102
    # Once sweeps flow, a sweep is due an interval after the newest, as before.
    lidar._receive(_measurement(104))  # noqa: SLF001
    sweep = lidar.latest_sweep(104)
    assert sweep is not None and sweep[0] == 104


def test_a_lidar_sweeping_every_tick_waits_for_its_first_sweep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a sweep every tick, CARLA sweeps on the tick after the attach, the
    first read's: that sweep is waited for, as before #2228, not answered None
    (the ROS 2 LiDAR, the T4 recorder, a driver stepping every tick)."""
    monkeypatch.setattr(carla_lidar, "_SWEEP_TIMEOUT", 5.0)
    lidar = CarlaLidarSensor(DriverLidarConfig())
    assert lidar.sweep_interval_ticks == 1
    timer = threading.Timer(0.05, lidar._receive, (_measurement(101),))  # noqa: SLF001
    timer.start()
    try:
        sweep = lidar.latest_sweep(101)
    finally:
        timer.join()
    assert sweep is not None and sweep[0] == 101


def test_a_first_sweep_due_that_never_comes_warns(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(carla_lidar, "_SWEEP_TIMEOUT", 0.05)
    lidar = CarlaLidarSensor(DriverLidarConfig())
    with caplog.at_level("WARNING", logger=carla_lidar.__name__):
        started = time.monotonic()
        assert lidar.latest_sweep(101) is None
        assert time.monotonic() - started >= 0.04
    assert "no LiDAR sweep for frame 101 in time; skipped" in caplog.text


def test_a_sweep_missing_an_interval_after_the_first_read_still_warns(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(carla_lidar, "_SWEEP_TIMEOUT", 0.05)
    lidar = CarlaLidarSensor(DriverLidarConfig(), sweep_interval_s=0.1)
    assert lidar.latest_sweep(101) is None
    with caplog.at_level("WARNING", logger=carla_lidar.__name__):
        started = time.monotonic()
        assert lidar.latest_sweep(103) is None
        assert time.monotonic() - started >= 0.04
    assert "no LiDAR sweep for frame 103 in time; skipped" in caplog.text


def test_a_sweep_missing_once_sweeps_flow_still_warns(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(carla_lidar, "_SWEEP_TIMEOUT", 0.05)
    lidar = CarlaLidarSensor(DriverLidarConfig(), sweep_interval_s=0.1)
    assert lidar.latest_sweep(101) is None
    lidar._receive(_measurement(102))  # noqa: SLF001
    assert lidar.latest_sweep(103) is not None
    with caplog.at_level("WARNING", logger=carla_lidar.__name__):
        assert lidar.latest_sweep(104) is None
    assert "no LiDAR sweep for frame 104 in time; skipped" in caplog.text


def test_attached_again_the_first_read_waits_for_no_sweep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """destroy() starts the sensor over: the next attach's first read is a first
    read again, and the old actor's sweep is not taken for the new one's."""
    monkeypatch.setattr(carla_lidar, "_SWEEP_TIMEOUT", 0.05)
    weather = SimpleNamespace(precipitation=0.0, fog_density=0.0, fog_distance=0.0)
    lidar = CarlaLidarSensor(DriverLidarConfig(), sweep_interval_s=0.1)
    _attached(lidar, weather)
    lidar._receive(_measurement(10))  # noqa: SLF001
    assert lidar.latest_sweep(10) is not None
    assert lidar.latest_sweep(12) is None  # missed: the sensor stopped
    lidar.destroy()
    assert lidar._newest is None and lidar._schedule.missed == -1  # noqa: SLF001
    _attached(lidar, weather)
    monkeypatch.setattr(carla_lidar, "_SWEEP_TIMEOUT", 5.0)
    started = time.monotonic()
    assert lidar.latest_sweep(500) is None
    assert time.monotonic() - started < 0.5
    # A missing sweep of the new actor is waited for, and warned of, again.
    monkeypatch.setattr(carla_lidar, "_SWEEP_TIMEOUT", 0.05)
    started = time.monotonic()
    assert lidar.latest_sweep(502) is None
    assert time.monotonic() - started >= 0.04


def test_destroy_drops_the_sweeps_still_queued(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sweep the old actor queued and nobody read is not taken for one of
    the actor attached next (#2265): its first read on a LiDAR sweeping every
    tick waits for the new actor's sweep."""
    monkeypatch.setattr(carla_lidar, "_SWEEP_TIMEOUT", 0.05)
    weather = SimpleNamespace(precipitation=0.0, fog_density=0.0, fog_distance=0.0)
    lidar = CarlaLidarSensor(DriverLidarConfig(), sweep_interval_s=0.05)
    _attached(lidar, weather)
    lidar._receive(_measurement(10))  # noqa: SLF001
    lidar.destroy()
    assert lidar._sweeps.empty()  # noqa: SLF001
    _attached(lidar, weather)
    assert lidar.latest_sweep(10) is None
    lidar._receive(_measurement(11))  # noqa: SLF001
    latest = lidar.latest_sweep(11)
    assert latest is not None and latest[0] == 11


def _attached_listener(lidar: CarlaLidarSensor) -> Any:
    """Attach *lidar* to a fake world; the listener it handed the sensor."""
    listeners: list[Any] = []
    blueprint = SimpleNamespace(
        set_attribute=lambda name, value: None, has_attribute=lambda name: True
    )
    world = SimpleNamespace(
        get_blueprint_library=lambda: SimpleNamespace(find=lambda name: blueprint),
        spawn_actor=lambda bp, transform, attach_to: SimpleNamespace(
            listen=listeners.append, stop=lambda: None, destroy=lambda: None
        ),
        get_weather=lambda: SimpleNamespace(
            precipitation=0.0, fog_density=0.0, fog_distance=0.0
        ),
    )
    lidar.attach(world, SimpleNamespace(type_id="vehicle.lincoln.mkz"))
    (listener,) = listeners
    return listener


def test_a_sweep_in_flight_after_destroy_is_not_queued() -> None:
    """#2323: CARLA may still be inside the callback when stop() returns; a
    sweep it queued after destroy() drained the queue was taken for one of
    the actor attached next."""
    lidar = CarlaLidarSensor(DriverLidarConfig(), sweep_interval_s=0.05)
    old = _attached_listener(lidar)
    lidar.destroy()
    old(_measurement(10))
    assert lidar._sweeps.empty()  # noqa: SLF001
    new = _attached_listener(lidar)
    old(_measurement(11))
    assert lidar._sweeps.empty()  # noqa: SLF001
    new(_measurement(12))
    latest = lidar.latest_sweep(12)
    assert latest is not None and latest[0] == 12


def test_sweeps_stay_bounded_while_the_bridged_stack_boots() -> None:
    """The driver entity attaches its LiDARs, then waits for the stack's handshake
    without reading them; the sweeps of that wait must not pile up (#983)."""
    import autoware_carla_scenario.entity.carla_driver_entity as cde  # noqa: PLC0415

    lidar_cfg = DriverLidarConfig()
    entity = cde.CarlaDriverEntity(
        DriverClientConfig(send_renderer_data=True, lidars=(lidar_cfg,)),
        client=SimpleNamespace(),  # type: ignore[arg-type]
    )
    lidar = CarlaLidarSensor(lidar_cfg, sweep_interval_s=0.1)
    mount = sensor_pose_in_rig(0, 0, 0, 0, 0, 0, rear_axle_offset_m=0.0)
    entity._lidars = [(lidar_cfg.logical_id, lidar, mount)]
    # The handshake is not ready yet and reports no failure.
    entity._handshake = SimpleNamespace(ready=False, poll=lambda: None)  # type: ignore[assignment]
    entity._session_open = True
    entity._vehicle = SimpleNamespace(id=1)  # type: ignore[assignment]
    world = SimpleNamespace(frame=100)
    world.get_snapshot = lambda: SimpleNamespace(frame=world.frame)
    for tick in range(200):
        world.frame += 1
        if tick % 2 == 0:
            lidar._receive(_measurement(world.frame, n=1000))  # noqa: SLF001
        entity.on_tick(world, 0.0)  # type: ignore[arg-type]
        assert 0 < lidar._sweeps.qsize() <= lidar._sweeps.maxsize  # noqa: SLF001
    assert entity._handshake is not None and not entity._handshake.ready
    newest = max(frame for frame, _ in list(lidar._sweeps.queue))  # noqa: SLF001
    assert newest == world.frame - 1


def test_attach_hands_carla_whole_number_counts_as_ints() -> None:
    blueprint = SimpleNamespace(attributes={}, has_attribute=lambda name: True)
    blueprint.set_attribute = blueprint.attributes.__setitem__
    world = SimpleNamespace(
        get_blueprint_library=lambda: SimpleNamespace(find=lambda name: blueprint),
        spawn_actor=lambda bp, transform, attach_to: SimpleNamespace(
            listen=lambda cb: None
        ),
    )
    config = DriverClientConfig.from_mapping(
        {"lidars": [{"channels": 32.0, "points_per_second": 1.2e6}]}
    ).lidars[0]
    CarlaLidarSensor(config).attach(
        world, SimpleNamespace(type_id="vehicle.lincoln.mkz")
    )
    assert blueprint.attributes["channels"] == "32"
    assert blueprint.attributes["points_per_second"] == "1200000"


def test_attach_pins_one_revolution_per_tick() -> None:
    blueprint = SimpleNamespace(attributes={}, has_attribute=lambda name: True)
    blueprint.set_attribute = blueprint.attributes.__setitem__
    world = SimpleNamespace(
        get_blueprint_library=lambda: SimpleNamespace(find=lambda name: blueprint),
        spawn_actor=lambda bp, transform, attach_to: SimpleNamespace(
            listen=lambda cb: None
        ),
    )
    CarlaLidarSensor(DriverLidarConfig(channels=32)).attach(
        world, SimpleNamespace(type_id="vehicle.lincoln.mkz")
    )
    assert blueprint.attributes["rotation_frequency"] == "20.0"
    assert blueprint.attributes["channels"] == "32"
    assert blueprint.attributes["dropoff_general_rate"] == "0.0"
    # Every tick: CARLA's default sensor_tick is left alone.
    assert "sensor_tick" not in blueprint.attributes


def test_attach_sweeps_once_an_interval_still_a_revolution_a_sweep() -> None:
    blueprint = SimpleNamespace(attributes={}, has_attribute=lambda name: True)
    blueprint.set_attribute = blueprint.attributes.__setitem__
    world = SimpleNamespace(
        get_blueprint_library=lambda: SimpleNamespace(find=lambda name: blueprint),
        spawn_actor=lambda bp, transform, attach_to: SimpleNamespace(
            listen=lambda cb: None
        ),
    )
    CarlaLidarSensor(DriverLidarConfig(), sweep_interval_s=0.1).attach(
        world, SimpleNamespace(type_id="vehicle.lincoln.mkz")
    )
    assert blueprint.attributes["rotation_frequency"] == "20.0"
    # Just under the interval, so two ticks' float deltas reach it.
    assert 0.0999 < float(blueprint.attributes["sensor_tick"]) < 0.1


@pytest.mark.parametrize(
    ("channels", "points_per_second", "points"),
    [
        # 0.547 points a laser a tick: CARLA casts 1 a laser, not 35 in all.
        (64, 700, 64),
        (64, 2000, 128),
        # 937.5 a laser rounds half away from zero, to 938.
        (64, 1_200_000, 60032),
        (16, 300_000, 15008),
        (32, 64_000, 3200),
    ],
)
def test_the_attach_log_gives_the_points_carla_casts_a_sweep(
    channels: int,
    points_per_second: int,
    points: int,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """CARLA casts ``round(points_per_second * tick / channels)`` points a
    laser, so the points a sweep the log names (#2499) are that times the
    lasers, not ``points_per_second * tick``."""
    blueprint = SimpleNamespace(
        set_attribute=lambda name, value: None, has_attribute=lambda name: True
    )
    world = SimpleNamespace(
        get_blueprint_library=lambda: SimpleNamespace(find=lambda name: blueprint),
        spawn_actor=lambda bp, transform, attach_to: SimpleNamespace(
            listen=lambda cb: None
        ),
    )
    config = DriverLidarConfig(channels=channels, points_per_second=points_per_second)
    with caplog.at_level(logging.INFO, logger=carla_lidar.__name__):
        CarlaLidarSensor(config).attach(
            world, SimpleNamespace(type_id="vehicle.lincoln.mkz")
        )
    [message] = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("CarlaLidarSensor attached")
    ]
    assert f"({points} pts a sweep: one revolution a tick)" in message


# ---------------------------------------------------------------------------
# Weather
# ---------------------------------------------------------------------------


def _ring(range_m: float, n: int = 2000) -> np.ndarray:
    """*n* returns at *range_m* all around the sensor, at intensity 1."""
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    points = np.zeros((n, 4), dtype=np.float32)
    points[:, 0] = range_m * np.cos(angles)
    points[:, 1] = range_m * np.sin(angles)
    points[:, 3] = 1.0
    return points


def test_clear_weather_and_no_gain_leave_a_sweep_untouched() -> None:
    raw = _ring(50.0)
    assert apply_weather(raw, LidarWeather(), 1.0, 0, 0) is raw
    assert apply_weather(raw, LidarWeather(precipitation=100.0), 0.0, 0, 0) is raw


def test_fog_thins_far_returns_first_and_dims_them() -> None:
    fog = LidarWeather(fog_density=100.0, fog_density_scale=FOG_REFERENCE_SCALE)
    near = apply_weather(_ring(5.0), fog, 1.0, 0, 0)
    far = apply_weather(_ring(40.0), fog, 1.0, 0, 0)
    assert len(far) < len(near) < 2000
    far_ranges = np.linalg.norm(far[:, :3], axis=1)
    survivors = far[far_ranges > 30.0]
    assert survivors.size and float(survivors[:, 3].max()) < 0.01
    # The ones that came back early lie between the sensor and the ring.
    assert np.any(far_ranges < 30.0)


def test_fog_only_scatters_beyond_where_it_starts() -> None:
    raw = _ring(20.0)
    sweep = apply_weather(
        raw,
        LidarWeather(
            fog_density=100.0, fog_distance=30.0, fog_density_scale=FOG_REFERENCE_SCALE
        ),
        1.0,
        0,
        0,
    )
    np.testing.assert_allclose(sweep, raw)


def test_rain_moves_returns_along_their_rays() -> None:
    sweep = apply_weather(_ring(80.0), LidarWeather(precipitation=100.0), 1.0, 0, 0)
    ranges = np.linalg.norm(sweep[:, :3], axis=1)
    kept = ranges[ranges > 60.0]
    assert 0.0 < float(np.std(kept)) < 2.0
    assert len(sweep) < 2000


def test_the_fog_follows_the_servers_fog_density_scale() -> None:
    thin = apply_weather(_ring(40.0), LidarWeather(fog_density=100.0), 1.0, 0, 0)
    thick_fog = LidarWeather(fog_density=100.0, fog_density_scale=0.01)
    thick = apply_weather(_ring(40.0), thick_fog, 1.0, 0, 0)
    # CARLA's default draws a tenth of the fog the tuned scale does.
    assert len(thick) < len(thin)


def test_lidar_config_rejects_a_non_positive_fog_density_scale() -> None:
    with pytest.raises(ValueError, match="fog_density_scale"):
        DriverLidarConfig(fog_density_scale=0.0)


def test_weather_noise_scales_the_effect() -> None:
    fog = LidarWeather(fog_density=50.0)
    mild = apply_weather(_ring(40.0), fog, 0.5, 0, 0)
    strong = apply_weather(_ring(40.0), fog, 2.0, 0, 0)
    assert len(strong) < len(mild)


def test_lidar_config_rejects_negative_weather_noise_and_seed() -> None:
    with pytest.raises(ValueError, match="weather_noise"):
        DriverLidarConfig(weather_noise=-1.0)
    with pytest.raises(ValueError, match="noise_seed"):
        DriverLidarConfig(noise_seed=-1)


def _attached(lidar: CarlaLidarSensor, weather: SimpleNamespace) -> None:
    blueprint = SimpleNamespace(
        set_attribute=lambda name, value: None, has_attribute=lambda name: True
    )
    world = SimpleNamespace(
        get_blueprint_library=lambda: SimpleNamespace(find=lambda name: blueprint),
        spawn_actor=lambda bp, transform, attach_to: SimpleNamespace(
            listen=lambda cb: None, stop=lambda: None, destroy=lambda: None
        ),
        get_weather=lambda: weather,
    )
    lidar.attach(world, SimpleNamespace(type_id="vehicle.lincoln.mkz"))


def _ring_measurement(frame: int) -> SimpleNamespace:
    return SimpleNamespace(frame=frame, raw_data=_ring(40.0).tobytes())


def test_the_sensor_puts_the_worlds_weather_on_its_sweeps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(carla_lidar, "_SWEEP_TIMEOUT", 0.05)
    weather = SimpleNamespace(precipitation=0.0, fog_density=80.0, fog_distance=0.0)
    lidar = CarlaLidarSensor(DriverLidarConfig())
    _attached(lidar, weather)
    lidar._receive(_ring_measurement(10))  # noqa: SLF001
    first = lidar.get_sweep(10)
    assert first is not None and len(first) < 2000
    # Asked again for the same sweep, the same noise.
    again = lidar.get_sweep(10)
    assert again is not None and np.array_equal(first, again)
    # The weather clears mid-run: the next sweep is CARLA's own.
    weather.fog_density = 0.0
    lidar._receive(_ring_measurement(11))  # noqa: SLF001
    clear = lidar.get_sweep(11)
    assert clear is not None and len(clear) == 2000


def test_a_failed_weather_read_is_retried_on_the_next_read_of_the_sweep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A weather read that fails once leaves the sweep as it came, and the next
    read of the same sweep reads the weather again and puts it on: the sweep
    is not left unweathered for good (#2452)."""
    monkeypatch.setattr(carla_lidar, "_SWEEP_TIMEOUT", 0.05)
    weather = SimpleNamespace(precipitation=0.0, fog_density=80.0, fog_distance=0.0)
    lidar = CarlaLidarSensor(DriverLidarConfig())
    _attached(lidar, weather)
    reads = []

    def get_weather() -> SimpleNamespace:
        reads.append(1)
        if len(reads) == 1:
            raise RuntimeError("CARLA hiccup")
        return weather

    lidar._world.get_weather = get_weather  # type: ignore[union-attr]  # noqa: SLF001
    lidar._receive(_ring_measurement(10))  # noqa: SLF001
    unweathered = lidar.get_sweep(10)
    assert unweathered is not None and len(unweathered) == 2000
    weathered = lidar.get_sweep(10)
    assert weathered is not None and len(weathered) < 2000
    # Put on once: a third read neither reads the weather nor adds noise.
    again = lidar.get_sweep(10)
    assert again is not None and np.array_equal(weathered, again)
    assert len(reads) == 2


def test_the_weather_noise_repeats_with_its_seed_and_can_be_turned_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(carla_lidar, "_SWEEP_TIMEOUT", 0.05)
    weather = SimpleNamespace(precipitation=100.0, fog_density=0.0, fog_distance=0.0)
    sweeps = []
    for config in (
        DriverLidarConfig(noise_seed=3),
        DriverLidarConfig(noise_seed=3),
        DriverLidarConfig(noise_seed=4),
        DriverLidarConfig(weather_noise=0.0),
    ):
        lidar = CarlaLidarSensor(config)
        _attached(lidar, weather)
        lidar._receive(_ring_measurement(10))  # noqa: SLF001
        sweep = lidar.get_sweep(10)
        assert sweep is not None
        sweeps.append(sweep)
    assert np.array_equal(sweeps[0], sweeps[1])
    assert not np.array_equal(sweeps[0], sweeps[2])
    np.testing.assert_array_equal(sweeps[3], _ring(40.0))


def _rainy_sweep(lidar: CarlaLidarSensor, frame: int = 10) -> np.ndarray:
    weather = SimpleNamespace(precipitation=100.0, fog_density=0.0, fog_distance=0.0)
    _attached(lidar, weather)
    lidar._receive(_ring_measurement(frame))  # noqa: SLF001
    sweep = lidar.get_sweep(frame)
    assert sweep is not None
    return sweep


def test_lidars_left_to_the_runs_seed_draw_their_own_noise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every LiDAR without a noise_seed drew the run's noise stream (#2018)."""
    from autoware_carla_scenario.seed import set_run_seed  # noqa: PLC0415

    monkeypatch.setattr(carla_lidar, "_SWEEP_TIMEOUT", 0.05)
    previous = set_run_seed(7)
    try:
        config = DriverLidarConfig()
        top = _rainy_sweep(CarlaLidarSensor(config, sensor_id="lidar_top"))
        rear = _rainy_sweep(CarlaLidarSensor(config, sensor_id="lidar_rear"))
        assert not np.array_equal(top, rear)
        # The same LiDAR draws the same noise again, as in every run of the seed.
        again = _rainy_sweep(CarlaLidarSensor(config, sensor_id="lidar_top"))
        np.testing.assert_array_equal(top, again)
        # Without an id, LiDARs on different mounts draw apart too.
        left = _rainy_sweep(CarlaLidarSensor(DriverLidarConfig(position_y=-1.0)))
        right = _rainy_sweep(CarlaLidarSensor(DriverLidarConfig(position_y=1.0)))
        assert not np.array_equal(left, right)
        # Another run's seed, other noise.
        set_run_seed(8)
        other = _rainy_sweep(CarlaLidarSensor(config, sensor_id="lidar_top"))
        assert not np.array_equal(top, other)
    finally:
        set_run_seed(previous)


def test_a_noise_seed_given_is_the_noise_of_every_lidar_given_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(carla_lidar, "_SWEEP_TIMEOUT", 0.05)
    config = DriverLidarConfig(noise_seed=3)
    top = _rainy_sweep(CarlaLidarSensor(config, sensor_id="lidar_top"))
    rear = _rainy_sweep(CarlaLidarSensor(config, sensor_id="lidar_rear"))
    np.testing.assert_array_equal(top, rear)
    weather = LidarWeather(precipitation=100.0, fog_density=0.0, fog_distance=0.0)
    # The sweep of frame 10, read first on frame 10, is drawn for frame 1: counted
    # from the first read, an interval on (#2499).
    np.testing.assert_array_equal(top, apply_weather(_ring(40.0), weather, 1.0, 3, 1))


def test_the_driver_entity_and_the_t4_recorder_name_their_lidars_by_logical_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both callers hand the sensor the LiDAR's logical id, its noise stream (#2018)."""
    import autoware_carla_scenario.entity.carla_driver_entity as cde  # noqa: PLC0415
    from autoware_carla_scenario import t4  # noqa: PLC0415
    from autoware_carla_scenario.t4_settings import T4Settings  # noqa: PLC0415

    built: list[str] = []

    class _Lidar(CarlaLidarSensor):
        def __init__(self, config: Any, **kwargs: Any) -> None:
            super().__init__(config, **kwargs)
            built.append(kwargs["sensor_id"])

        def attach(self, world: Any, actor: Any) -> None:
            pass

    monkeypatch.setattr(carla_lidar, "CarlaLidarSensor", _Lidar)
    monkeypatch.setattr(t4, "CarlaLidarSensor", _Lidar)
    lidars = (
        DriverLidarConfig(logical_id="lidar_top"),
        DriverLidarConfig(logical_id="lidar_rear"),
    )
    entity = cde.CarlaDriverEntity(
        DriverClientConfig(lidars=lidars),
        client=SimpleNamespace(),  # type: ignore[arg-type]
    )
    entity._attach_lidars(SimpleNamespace(), SimpleNamespace())  # type: ignore[arg-type]  # noqa: SLF001
    recording = object.__new__(t4.T4Recording)
    recording._settings = T4Settings(lidars=lidars)  # noqa: SLF001
    recording._rear_axle = 0.0  # noqa: SLF001
    recording._lidars = []  # noqa: SLF001
    recording._cameras = []  # noqa: SLF001
    recording._attach_sensors(SimpleNamespace(), SimpleNamespace())  # type: ignore[arg-type]  # noqa: SLF001
    assert built == ["lidar_top", "lidar_rear"] * 2


# ---------------------------------------------------------------------------
# Payload
# ---------------------------------------------------------------------------


def _sweep() -> carla_driver_pb2.LidarSweep:
    return pack_lidar_sweep(
        "lidar_top", 1_000, np.ones((5, 4)), Pose.identity().to_proto()
    )


def test_sweeps_ride_in_the_renderer_payload() -> None:
    builder = RendererDataBuilder(_world(), _ego(), DriverClientConfig())
    message = carla_driver_pb2.CarlaRendererData()
    message.ParseFromString(builder.build(1_000, Pose.identity(), lidar=[_sweep()]))
    assert [sweep.logical_id for sweep in message.lidar] == ["lidar_top"]
    assert message.map_name == "Town10HD_Opt"


def test_a_ground_truth_failure_does_not_cost_the_sweep() -> None:
    world = _world()
    world.get_weather.side_effect = RuntimeError("CARLA hiccup")
    builder = RendererDataBuilder(world, _ego(), DriverClientConfig())
    assert builder.build(1_000, Pose.identity()) == b""
    message = carla_driver_pb2.CarlaRendererData()
    message.ParseFromString(builder.build(1_000, Pose.identity(), lidar=[_sweep()]))
    assert len(message.lidar) == 1 and message.snapshot_timestamp_us == 1_000


# ---------------------------------------------------------------------------
# A sweep taken before the policy step (#950)
# ---------------------------------------------------------------------------

_TICK_US = 50_000


class _AgedLidar:
    """A LiDAR whose newest sweep is from *taken_on*: one point 10 m ahead."""

    sweep_interval_ticks = 2

    def __init__(self, taken_on: int) -> None:
        self.taken_on = taken_on

    def latest_sweep(self, frame: int) -> tuple[int, np.ndarray]:
        return self.taken_on, np.array([[10.0, 0.0, 0.0, 1.0]], dtype=np.float32)


def _pose_at(frame: int) -> Pose:
    """The ego driving along +x at 15 m/s."""
    return Pose.from_xyz_yaw(15.0 * 0.05 * frame, 0.0, 0.0, 0.0)


def _aged_sweep(
    monkeypatch: pytest.MonkeyPatch, taken_on: int, now: int, history: range
) -> tuple[list[tuple[int, np.ndarray]], list[tuple[int, int]]]:
    """Run the driver entity's LiDAR read on frame *now*, its poses kept on the
    frames of *history*; what the Rerun recorder logged (frame, world point)
    and what the T4 dataset was fed (frame fed on, frame taken on)."""
    import autoware_carla_scenario.entity.carla_driver_entity as cde  # noqa: PLC0415

    logged: list[tuple[int, np.ndarray]] = []
    fed: list[tuple[int, int]] = []
    recorder = SimpleNamespace(
        records_lidar=True,
        log_sweep=lambda _id, frame, points, rotation, position: logged.append(
            (frame, (points[:, :3] @ np.asarray(rotation).T + position)[0])
        ),
    )
    dataset = SimpleNamespace(
        feed_lidar=lambda frame, points, *, taken_on: fed.append((frame, taken_on))
    )
    monkeypatch.setattr(cde, "active_recorder", lambda: recorder)
    monkeypatch.setattr(cde, "active_recording", lambda: dataset)

    entity = cde.CarlaDriverEntity(DriverClientConfig(), client=SimpleNamespace())  # type: ignore[arg-type]
    mount = sensor_pose_in_rig(0, 0, 0, 0, 0, 0, rear_axle_offset_m=0.0)
    entity._lidars = [("lidar_top", _AgedLidar(taken_on), mount)]  # type: ignore[list-item]
    world = SimpleNamespace(frame=0)
    world.get_snapshot = lambda: SimpleNamespace(frame=world.frame)
    entity._world = world  # type: ignore[assignment]
    for frame in history:
        world.frame = frame
        entity._remember_pose(world, _pose_at(frame))  # type: ignore[arg-type]
    world.frame = now
    entity._sim_time_us = now * _TICK_US
    (sweep,) = entity._lidar_sweeps(_pose_at(now))
    assert sweep.timestamp_us == taken_on * _TICK_US
    return logged, fed


def test_a_sweep_from_the_tick_before_is_recorded_on_that_ticks_pose(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logged, fed = _aged_sweep(monkeypatch, 100, 101, range(90, 102))
    ((frame, point),) = logged
    assert frame == 100
    expected = _pose_at(100).transform_points(np.array([[10.0, 0.0, 0.0]]))[0]
    np.testing.assert_allclose(point, expected, atol=1e-5)
    np.testing.assert_allclose(point, [85.0, 0.0, 0.0], atol=1e-5)
    assert fed == [(101, 100)]


def test_a_sweep_of_the_policy_step_is_recorded_on_its_pose(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logged, fed = _aged_sweep(monkeypatch, 101, 101, range(90, 102))
    ((frame, point),) = logged
    assert frame == 101
    np.testing.assert_allclose(point, [85.75, 0.0, 0.0], atol=1e-5)
    assert fed == [(101, 101)]


def test_a_sweep_is_recorded_with_the_egos_pitch_and_roll(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The policy's pose has the ego's yaw alone; the recording places a
    sweep with its pitch and roll too, turned about the actor's origin
    (#2485)."""
    import autoware_carla_scenario.entity.carla_driver_entity as cde  # noqa: PLC0415

    logged: list[np.ndarray] = []
    recorder = SimpleNamespace(
        records_lidar=True,
        log_sweep=lambda _id, frame, points, rotation, position: logged.append(
            (points[:, :3] @ np.asarray(rotation).T + position)[0]
        ),
    )
    monkeypatch.setattr(cde, "active_recorder", lambda: recorder)
    monkeypatch.setattr(cde, "active_recording", lambda: None)
    entity = cde.CarlaDriverEntity(DriverClientConfig(), client=SimpleNamespace())  # type: ignore[arg-type]
    entity._rear_axle_offset_m = -1.5
    mount = sensor_pose_in_rig(0, 0, 0, 0, 0, 0, rear_axle_offset_m=0.0)
    entity._lidars = [("lidar_top", _AgedLidar(100), mount)]  # type: ignore[list-item]
    world = SimpleNamespace(get_snapshot=lambda: SimpleNamespace(frame=100))
    entity._world = world  # type: ignore[assignment]
    # The actor's origin at x = 10 m, its nose pitched 30 degrees up (CARLA's
    # positive pitch); the policy's pose is the rear axle's, 1.5 m behind,
    # level.
    actor = SimpleNamespace(
        get_transform=lambda: SimpleNamespace(
            rotation=SimpleNamespace(roll=0.0, pitch=30.0, yaw=0.0)
        )
    )
    level = Pose.from_xyz_yaw(8.5, 0.0, 0.0, 0.0)
    entity._remember_pose(world, level, actor)  # type: ignore[arg-type]
    entity._sim_time_us = 100 * _TICK_US
    entity._lidar_sweeps(level)

    # The point 10 m ahead of the rear axle, which sits 1.5 m behind the
    # origin along the pitched body: 8.5 m ahead of the origin, up the slope.
    c, s = np.cos(np.radians(30.0)), np.sin(np.radians(30.0))
    (point,) = logged
    np.testing.assert_allclose(point, [10.0 + 8.5 * c, 0.0, 8.5 * s], atol=1e-6)


def test_the_egos_pitch_and_roll_are_recorded_for_its_cameras(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each tick, when the cameras are recorded: their parent in the
    recording carries the ego's pitch and roll (#2485)."""
    import autoware_carla_scenario.entity.carla_driver_entity as cde  # noqa: PLC0415

    tilts: list[tuple[int, float, float]] = []
    recorder = SimpleNamespace(
        records_cameras=True,
        log_ego_tilt=lambda frame, roll, pitch: tilts.append((frame, roll, pitch)),
    )
    monkeypatch.setattr(cde, "active_recorder", lambda: recorder)
    entity = cde.CarlaDriverEntity(DriverClientConfig(), client=SimpleNamespace())  # type: ignore[arg-type]
    world = SimpleNamespace(get_snapshot=lambda: SimpleNamespace(frame=7))
    actor = SimpleNamespace(
        get_transform=lambda: SimpleNamespace(
            rotation=SimpleNamespace(roll=1.0, pitch=-4.0, yaw=90.0)
        )
    )
    entity._record_tilt(world, actor)  # type: ignore[arg-type]
    assert tilts == []  # no cameras
    entity._cameras = [("front", SimpleNamespace())]  # type: ignore[list-item]
    entity._record_tilt(world, actor)  # type: ignore[arg-type]
    assert tilts == [(7, 1.0, -4.0)]
    recorder.records_cameras = False
    entity._record_tilt(world, actor)  # type: ignore[arg-type]
    assert tilts == [(7, 1.0, -4.0)]


def test_the_pose_history_reaches_back_one_sweep_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import autoware_carla_scenario.entity.carla_driver_entity as cde  # noqa: PLC0415

    entity = cde.CarlaDriverEntity(DriverClientConfig(), client=SimpleNamespace())  # type: ignore[arg-type]
    mount = sensor_pose_in_rig(0, 0, 0, 0, 0, 0, rear_axle_offset_m=0.0)
    entity._lidars = [("lidar_top", _AgedLidar(0), mount)]  # type: ignore[list-item]
    for frame in range(100, 110):
        world = SimpleNamespace(get_snapshot=lambda f=frame: SimpleNamespace(frame=f))
        entity._remember_pose(world, _pose_at(frame))  # type: ignore[arg-type]
    assert sorted(entity._pose_history) == [107, 108, 109]


def test_a_sweep_older_than_the_poses_kept_is_not_recorded(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The policy still gets it, stamped with its own time; the recording does
    not place it on a pose it does not have, and the T4 dataset is told when it
    was taken (and drops it there)."""
    with caplog.at_level("DEBUG"):
        logged, fed = _aged_sweep(monkeypatch, 90, 101, range(99, 102))
    assert logged == []
    assert fed == [(101, 90)]
    assert "no ego pose of frame 90" in caplog.text


def test_a_sweep_from_before_the_session_is_not_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#2477: a sweep taken while a bridged stack was awaited -- before the
    policy's clock started -- would carry a negative time; it is left out, as
    when the LiDAR has none yet, and recorded nowhere."""
    import autoware_carla_scenario.entity.carla_driver_entity as cde  # noqa: PLC0415

    recorder = SimpleNamespace(records_lidar=True, log_sweep=pytest.fail)
    dataset = SimpleNamespace(feed_lidar=pytest.fail)
    monkeypatch.setattr(cde, "active_recorder", lambda: recorder)
    monkeypatch.setattr(cde, "active_recording", lambda: dataset)
    entity = cde.CarlaDriverEntity(DriverClientConfig(), client=SimpleNamespace())  # type: ignore[arg-type]
    mount = sensor_pose_in_rig(0, 0, 0, 0, 0, 0, rear_axle_offset_m=0.0)
    lidar = _AgedLidar(97)
    entity._lidars = [("lidar_top", lidar, mount)]  # type: ignore[list-item]
    entity._world = SimpleNamespace(get_snapshot=lambda: SimpleNamespace(frame=100))  # type: ignore[assignment]
    # The policy's clock read 0 on frame 99; frame 100 is its first step.
    entity._session_start_frame = 99
    entity._sim_time_us = _TICK_US
    assert entity._lidar_sweeps(_pose_at(100)) == []

    # One taken on the session's first frame is stamped 0.
    lidar.taken_on = 99
    monkeypatch.setattr(cde, "active_recorder", lambda: None)
    monkeypatch.setattr(cde, "active_recording", lambda: None)
    (sweep,) = entity._lidar_sweeps(_pose_at(100))
    assert sweep.timestamp_us == 0


@pytest.mark.parametrize("field", ["range_m", "weather_noise", "position_x", "yaw"])
def test_an_integer_too_big_for_a_float_is_refused_naming_the_field(
    field: str,
) -> None:
    """``float(10**400)`` raised a bare ``OverflowError``, which the driver
    did not prefix with the entry's location either (#3307)."""
    changes: dict[str, Any] = {field: 10**400}
    with pytest.raises(ValueError, match=f"^LiDAR {field} must be finite"):
        DriverLidarConfig(**changes)
    with pytest.raises(
        ValueError,
        match=rf"^driver\.lidars\[0\] \('lidar_top'\): LiDAR {field} must be finite",
    ):
        DriverClientConfig.from_mapping({"lidars": [{field: 10**400}]})
