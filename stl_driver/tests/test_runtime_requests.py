# SPDX-License-Identifier: Apache-2.0
"""What the runtime asks of the ego besides its route: a velocity limit and a
lateral offset (``CarlaRendererData.velocity_limit_mps`` / ``lateral_offset_m``)."""

from __future__ import annotations

import numpy as np
import pytest
from carla_driver_interface.protocol import CarlaRendererData

from stl_driver.config import STLDriverConfig
from stl_driver.frenet import shift_route
from stl_driver.perception import lateral_offset_m, velocity_limit_mps
from tests.fake_world import FakeWorld
from tests.test_closed_loop import shared_policy

#: The two request fields arrived in carla_driver_interface 2.7; an older one
#: has nowhere to carry them (and the policy reads neither).
needs_request_fields = pytest.mark.skipif(
    "velocity_limit_mps" not in CarlaRendererData.DESCRIPTOR.fields_by_name,
    reason="carla_driver_interface < 2.7: no velocity_limit_mps / lateral_offset_m",
)


def test_a_velocity_limit_replaces_the_cruise_speed_and_the_posted_limit():
    config = STLDriverConfig()
    assert config.target_speed_mps(8.33) == pytest.approx(min(config.cruise_speed_mps, 8.33))
    assert config.target_speed_mps(8.33, 19.44) == pytest.approx(19.44)
    assert config.target_speed_mps(0.0, 19.44) == pytest.approx(19.44)
    assert config.target_speed_mps(8.33, 0.0) == 0.0


def test_the_route_and_the_reach_cover_a_velocity_limit_above_the_cruise():
    config = STLDriverConfig()
    assert config.route_table_length_m(25.0) == pytest.approx(
        25.0 * config.horizon.duration_s + config.route_table_margin_m
    )
    assert config.route_table_length_m(1.0) == config.route_table_length_m()
    assert config.actor_reach_m(25.0) > config.actor_reach_m()


def test_the_paced_progress_target_holds_the_speed_and_ramps_from_rest():
    config = STLDriverConfig()
    limits = config.limits
    duration = config.horizon.duration_s
    at_speed = config.paced_progress_target_m(19.44, 19.44)
    assert at_speed == pytest.approx(limits.pace_fraction * 19.44 * duration)
    from_rest = config.paced_progress_target_m(19.44, 0.0)
    assert from_rest == pytest.approx(
        limits.pace_fraction * 0.5 * limits.pace_accel_mps2 * duration**2
    )
    # Slowing to a lower limit asks for no more than the slowing covers.
    slowing = config.paced_progress_target_m(5.0, 10.0)
    assert slowing < limits.pace_fraction * 10.0 * duration


@needs_request_fields
def test_the_requests_are_read_by_presence():
    data = CarlaRendererData()
    assert velocity_limit_mps(None) is None
    assert velocity_limit_mps(data) is None
    data.velocity_limit_mps = 0.0
    assert velocity_limit_mps(data) == 0.0
    assert lateral_offset_m(data) == 0.0
    data.lateral_offset_m = -1.5
    assert lateral_offset_m(data) == pytest.approx(-1.5)


def test_a_shifted_route_moves_to_the_left_of_travel():
    route = np.array([[0.0, 0.0, 0.5], [10.0, 0.0, 0.5], [20.0, 0.0, 0.5]])
    shifted = shift_route(route, 1.5)
    assert np.allclose(shifted[:, 1], 1.5)
    assert np.allclose(shifted[:, 0], route[:, 0])
    assert np.allclose(shifted[:, 2], 0.5)
    assert np.allclose(shift_route(route, 0.0), route)


class _Requesting(FakeWorld):
    def __init__(self, *args, velocity_limit: float, offset: float = 0.0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.velocity_limit = velocity_limit
        self.offset = offset

    def environment(self, pose, now_us):
        data = super().environment(pose, now_us)
        data.velocity_limit_mps = self.velocity_limit
        data.lateral_offset_m = self.offset
        return data


def _straight(length_m: float = 1500.0) -> np.ndarray:
    xs = np.arange(0.0, length_m, 2.0)
    return np.stack([xs, np.zeros_like(xs), np.zeros_like(xs)], axis=1)


@pytest.mark.slow
@needs_request_fields
def test_it_drives_to_a_velocity_limit_above_its_cruise_and_holds_it():
    world = _Requesting(_straight(), speed_limit_mps=8.33, horizon_m=200.0, velocity_limit=19.44)
    rollout = world.run(shared_policy(), 150)
    held = np.asarray(rollout.speeds_mps[100:])
    assert held.min() > 0.97 * 19.44
    assert held.max() < 19.44 + 0.5


@pytest.mark.slow
@needs_request_fields
def test_it_drives_the_lateral_offset_asked_for():
    world = _Requesting(
        _straight(), speed_limit_mps=8.33, horizon_m=200.0, velocity_limit=10.0, offset=1.5
    )
    rollout = world.run(shared_policy(), 120)
    assert np.asarray(rollout.route_errors_m[-20:]) == pytest.approx(1.5, abs=0.1)
