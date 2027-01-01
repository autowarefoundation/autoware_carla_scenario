"""A setting outside the actions, the conditions and the entities -- a ray's
range, a LiDAR's, the HILS LiDAR's revolution, a route's range, a road user's
spread, a tick multiple, the trajectory follower's pursuit origin -- refuses an
int too large for a float (``10**400``) with the ``ValueError`` it gives an
infinity (#4576): ``math.isfinite`` or a division raised a bare
``OverflowError``, naming no setting.
"""

from __future__ import annotations

import math
import re
from typing import Any, Callable

import pytest

from autoware_carla_scenario.constants import tick_multiple
from autoware_carla_scenario.coordinate.snap import (
    GroundProjectionConfig,
    check_ray_distances,
)
from autoware_carla_scenario.driver.base import DriverLidarConfig
from autoware_carla_scenario.driver.control import TrajectoryFollower
from autoware_carla_scenario.hils.lidar_revolution import LidarRevolution
from autoware_carla_scenario.route.model import Range
from autoware_carla_scenario.sensor.carla_lidar import (
    CarlaLidarSensor,
    CarlaLidarSensorConfig,
)
from autoware_carla_scenario.traffic.parameters import Spread
from autoware_carla_scenario.value_text import shown

HUGE = [10**400, -(10**400), 10**5000]
HUGE_IDS = ["huge", "-huge", "unshowable"]

#: Each setting built with the number under test, and what its refusal names.
_BUILDS: dict[str, tuple[Callable[[Any], object], str]] = {
    "snap.check_ray_distances.upper": (
        lambda v: check_ray_distances(v, 5.0, "upper_m", "lower_m"),
        "upper_m",
    ),
    "snap.check_ray_distances.lower": (
        lambda v: check_ray_distances(5.0, v, "upper_m", "lower_m"),
        "lower_m",
    ),
    "snap.GroundProjectionConfig.ray_distance_upper": (
        lambda v: GroundProjectionConfig(ray_distance_upper=v),
        "ray_distance_upper",
    ),
    "snap.GroundProjectionConfig.ray_distance_lower": (
        lambda v: GroundProjectionConfig(ray_distance_lower=v),
        "ray_distance_lower",
    ),
    "carla_lidar.CarlaLidarSensorConfig.channels": (
        lambda v: CarlaLidarSensorConfig(channels=v),
        "LiDAR channels",
    ),
    "driver.DriverLidarConfig.channels": (
        lambda v: DriverLidarConfig(channels=v),
        "LiDAR channels",
    ),
    "carla_lidar.CarlaLidarSensor.sweep_interval_s": (
        lambda v: CarlaLidarSensor(CarlaLidarSensorConfig(), sweep_interval_s=v),
        "LiDAR sweep_interval_s",
    ),
    "lidar_revolution.rotation_frequency": (
        lambda v: LidarRevolution(v, 0.05),
        "rotation_frequency",
    ),
    "lidar_revolution.first_dt": (
        lambda v: LidarRevolution(10.0, v),
        "first_dt",
    ),
    "lidar_revolution.start_angle": (
        lambda v: LidarRevolution(10.0, 0.05, start_angle=v),
        "start_angle",
    ),
    "route.Range.min": (lambda v: Range(min=v), "range bound"),
    "route.Range.max": (lambda v: Range(max=v), "range bound"),
    "traffic.Spread.std": (lambda v: Spread(mean=1.0, std=v), "std"),
    "control.TrajectoryFollower.pursuit_origin_m": (
        lambda v: TrajectoryFollower(pursuit_origin_m=v),
        "pursuit_origin_m",
    ),
    "constants.tick_multiple.seconds": (
        lambda v: tick_multiple(v, "driver.policy_timestep_s"),
        "driver.policy_timestep_s",
    ),
    "constants.tick_multiple.tick_s": (
        lambda v: tick_multiple(0.1, "driver.policy_timestep_s", v),
        "simulation tick",
    ),
}


def _message(build: Callable[[Any], object], value: Any) -> str:
    with pytest.raises(ValueError) as raised:
        build(value)
    return str(raised.value)


def _blanked(message: str, text: str) -> str:
    """*message* with the value's text, *text*, blanked out."""
    return re.sub(rf"(?<![\w-]){re.escape(text)}(?!\w)", "<value>", message)


@pytest.mark.parametrize("huge", HUGE, ids=HUGE_IDS)
@pytest.mark.parametrize("name", sorted(_BUILDS))
def test_a_huge_int_setting_is_refused_as_infinity_is(name: str, huge: int) -> None:
    build, key = _BUILDS[name]
    infinity = math.inf if huge > 0 else -math.inf
    expected = _blanked(_message(build, infinity), repr(infinity))
    # The setting's own refusal, not another the build hit first.
    assert key in expected, expected
    assert _blanked(_message(build, huge), shown(huge)) == expected
