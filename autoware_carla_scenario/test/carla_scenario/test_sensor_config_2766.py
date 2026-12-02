"""The sensor configs refuse what CARLA would render empty or as garbage (#2766).

A LiDAR with fewer than half a point per laser per tick is swept empty for the
whole run, and one whose field of view passes the vertical folds back over
it; a camera config built by hand (the top-level ``CameraSensorConfig`` and
``CarlaCameraSensorConfig``) took any size, fps and fov, giving garbage
intrinsics or a ``ZeroDivisionError``.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from autoware_carla_scenario.constants import FIXED_DELTA_SECONDS
from autoware_carla_scenario.driver.base import DriverClientConfig, DriverLidarConfig
from autoware_carla_scenario.scenario_config import DriverLidarSpec
from autoware_carla_scenario.sensor import (
    CameraSensorConfig,
    CarlaCameraSensorConfig,
    CarlaLidarSensorConfig,
)

# ---------------------------------------------------------------------------
# LiDAR: points per laser per tick
# ---------------------------------------------------------------------------


def _fewest(channels: int) -> int:
    """The fewest points_per_second CARLA casts a point a laser a tick with:
    it rounds ``points_per_second * tick / channels`` half away from zero."""
    return math.ceil(0.5 * channels / FIXED_DELTA_SECONDS - 1e-9)


@pytest.mark.parametrize("config", [CarlaLidarSensorConfig, DriverLidarConfig])
@pytest.mark.parametrize("channels", [1, 32, 64, 128])
def test_a_lidar_refuses_fewer_than_half_a_point_per_laser_per_tick(
    config: Any, channels: int
) -> None:
    fewest = _fewest(channels)
    with pytest.raises(ValueError) as refused:
        config(channels=channels, points_per_second=fewest - 1)
    message = str(refused.value)
    assert f"points_per_second={fewest - 1}" in message
    assert f"channels={channels}" in message
    assert f"at least {fewest} " in message
    # Half a point a laser rounds up to one, so the minimum itself sweeps.
    accepted = config(channels=channels, points_per_second=fewest)
    assert accepted.points_per_second * FIXED_DELTA_SECONDS / channels >= 0.5 - 1e-9


def test_the_minimum_for_64_channels_is_640_points_a_second() -> None:
    with pytest.raises(ValueError, match="must be at least 640 for 64 channels"):
        CarlaLidarSensorConfig(channels=64, points_per_second=600)
    CarlaLidarSensorConfig(channels=64, points_per_second=640)


def test_a_driver_lidar_from_a_mapping_refuses_an_empty_sweep() -> None:
    with pytest.raises(
        ValueError, match=r"^driver\.lidars\[0\] .*points_per_second=100 over"
    ):
        DriverClientConfig.from_mapping(
            {"lidars": [{"channels": 64, "points_per_second": 100}]}
        )


# ---------------------------------------------------------------------------
# LiDAR: field of view
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("config", [CarlaLidarSensorConfig, DriverLidarConfig])
@pytest.mark.parametrize(
    ("upper", "lower"),
    [(135.0, -120.0), (90.5, -25.0), (15.0, -90.5), (95.0, 91.0), (-91.0, -95.0)],
)
def test_a_lidar_refuses_a_fov_past_the_vertical(
    config: Any, upper: float, lower: float
) -> None:
    with pytest.raises(ValueError, match=r"both in \[-90, 90\] degrees"):
        config(upper_fov_deg=upper, lower_fov_deg=lower)


@pytest.mark.parametrize(("upper", "lower"), [(90.0, -90.0), (0.0, -90.0), (90, 89)])
def test_a_lidar_takes_a_fov_up_to_the_vertical(upper: float, lower: float) -> None:
    config = CarlaLidarSensorConfig(upper_fov_deg=upper, lower_fov_deg=lower)
    assert (config.upper_fov_deg, config.lower_fov_deg) == (upper, lower)


def test_the_shipped_lidar_defaults_pass() -> None:
    spec = DriverLidarSpec()
    CarlaLidarSensorConfig()
    DriverLidarConfig()
    DriverLidarConfig(
        channels=spec.channels,
        points_per_second=spec.points_per_second,
        upper_fov_deg=spec.upper_fov_deg,
        lower_fov_deg=spec.lower_fov_deg,
    )


# ---------------------------------------------------------------------------
# Camera sensor configs
# ---------------------------------------------------------------------------

_CAMERAS = [CameraSensorConfig, CarlaCameraSensorConfig]


@pytest.mark.parametrize("config", _CAMERAS)
@pytest.mark.parametrize(
    ("values", "match"),
    [
        ({"fov": 180.0}, r"^camera: fov must be in \(0, 180\) degrees, got 180\.0$"),
        ({"fov": 0.0}, r"^camera: fov must be in \(0, 180\) degrees"),
        ({"fov": -30.0}, r"^camera: fov must be in \(0, 180\) degrees"),
        ({"fov": math.nan}, r"^camera: fov must be in \(0, 180\) degrees"),
        ({"fov": True}, r"^camera: fov must be a number, got True$"),
        ({"fps": 0.0}, r"^camera: image size and fps must be positive and finite"),
        ({"fps": -5.0}, r"^camera: image size and fps must be positive and finite"),
        ({"fps": math.nan}, r"^camera: image size and fps must be positive"),
        ({"fps": math.inf}, r"^camera: image size and fps must be positive"),
        ({"fps": "20"}, r"^camera: fps must be a number"),
        ({"image_width": -5}, r"^camera: image size and fps must be positive"),
        ({"image_height": 0}, r"^camera: image size and fps must be positive"),
        ({"image_width": 960.5}, r"^camera: image_width must be a whole number"),
        ({"image_height": True}, r"^camera: image_height must be a whole number"),
        ({"image_width": math.nan}, r"^camera: image_width must be finite"),
        ({"position_x": math.nan}, r"^camera: position_x must be finite, got nan$"),
        ({"yaw": math.inf}, r"^camera: yaw must be finite, got inf$"),
        ({"pitch": "0"}, r"^camera: pitch must be a number"),
    ],
)
def test_a_camera_sensor_config_refuses_what_a_driver_camera_refuses(
    config: Any, values: dict, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        config(**values)


@pytest.mark.parametrize("config", _CAMERAS)
def test_a_camera_sensor_config_keeps_a_whole_number_size_as_an_int(
    config: Any,
) -> None:
    camera = config(image_width=960.0, image_height=6.04e2)
    assert (camera.image_width, camera.image_height) == (960, 604)
    assert type(camera.image_width) is int
    assert type(camera.image_height) is int


@pytest.mark.parametrize("fov", [0.001, 90.0, 179.9])
def test_a_camera_sensor_config_gives_a_positive_focal_length(fov: float) -> None:
    camera = CarlaCameraSensorConfig(image_width=960, fov=fov)
    assert math.isfinite(camera.fx)
    assert camera.fx > 0.0


def test_the_driver_and_ros2_cameras_build_valid_sensor_configs() -> None:
    from autoware_carla_scenario.driver.base import DriverCameraConfig  # noqa: PLC0415
    from autoware_carla_scenario.ros2.config import Ros2CameraConfig  # noqa: PLC0415

    for camera in (
        DriverCameraConfig(),
        Ros2CameraConfig(topic="/carla/hero/cam/image"),
    ):
        sensor = camera.to_sensor_config()
        assert isinstance(sensor, CarlaCameraSensorConfig)
        assert (sensor.image_width, sensor.fov) == (camera.image_width, camera.fov)
