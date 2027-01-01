# SPDX-License-Identifier: Apache-2.0
"""What the runtime asks of the ego besides its route: a velocity limit and a
lateral offset (``CarlaRendererData.velocity_limit_mps`` / ``lateral_offset_m``)."""

from __future__ import annotations

import numpy as np
import pytest
from carla_driver_interface.protocol import CarlaRendererData

from stl_driver.config import STLDriverConfig
from stl_driver.policy import _velocity_limit_mps
from tests.fake_world import FakeWorld
from tests.test_closed_loop import shared_policy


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
    # Above a lower limit it asks for no more than the limit allows: the
    # distance of a slow-down from the current speed lies over the limit, and
    # demanding it drove a stop request through (#3625).
    for target, speed in [(5.0, 10.0), (2.0, 12.0), (0.0, 12.0)]:
        assert config.paced_progress_target_m(target, speed) == pytest.approx(
            limits.pace_fraction * target * duration
        )


def test_the_progress_target_never_asks_for_more_than_the_target_allows():
    config = STLDriverConfig()
    scale = config.limits.progress_fraction * config.horizon.duration_s
    for target, speed in [(0.0, 12.0), (5.0, 12.0), (5.0, 5.0)]:
        assert config.progress_target_m(target, speed) == pytest.approx(scale * target)
    assert config.progress_target_m(8.0, 2.0) == pytest.approx(scale * 5.0)


def test_the_requests_are_read_by_presence():
    """0 is a velocity limit (stand still); unset is none."""
    data = CarlaRendererData()
    assert _velocity_limit_mps(data) is None
    data.velocity_limit_mps = 0.0
    assert _velocity_limit_mps(data) == 0.0
    data.velocity_limit_mps = float("inf")
    assert _velocity_limit_mps(data) is None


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
def test_it_drives_to_a_velocity_limit_above_its_cruise_and_holds_it():
    world = _Requesting(_straight(), speed_limit_mps=8.33, horizon_m=200.0, velocity_limit=19.44)
    rollout = world.run(shared_policy(), 150)
    # From rest at the envelope's 1.96 m/s^2, ramped in and out at the jerk
    # limit (3.92 m/s^3): 19.44 / 1.96 + 1.96 / 3.92 = 10.4 s to reach the
    # limit. Held from 10 s, the ego was judged before it got there; that
    # passed only while the plan's stations ran `accel * dt^2 / 2` a step
    # ahead of its speeds and the ego, on its positions, sped up faster than
    # the plan.
    held = np.asarray(rollout.speeds_mps[110:])
    assert held.min() > 0.97 * 19.44
    assert held.max() < 19.44 + 0.5


@pytest.mark.slow
def test_it_drives_the_lateral_offset_asked_for():
    world = _Requesting(
        _straight(), speed_limit_mps=8.33, horizon_m=200.0, velocity_limit=10.0, offset=1.5
    )
    rollout = world.run(shared_policy(), 120)
    assert np.asarray(rollout.route_errors_m[-20:]) == pytest.approx(1.5, abs=0.1)


class _Dropping(FakeWorld):
    """Publishes ``before`` in ``field`` until ``drop_s``, then ``after``."""

    def __init__(self, *args, field: str, before: float, after: float, drop_s: float, **kwargs):
        super().__init__(*args, **kwargs)
        self.field = field
        self.before = before
        self.after = after
        self.drop_us = drop_s * 1e6

    def environment(self, pose, now_us):
        data = super().environment(pose, now_us)
        setattr(data, self.field, self.after if now_us >= self.drop_us else self.before)
        return data


@pytest.mark.slow
@pytest.mark.parametrize("limit", [0.0, 2.0])
def test_a_velocity_limit_dropped_below_the_speed_slows_the_ego(limit):
    """From 12 m/s, a velocity limit of 2 or a stop request (0) slows it (#3625).

    It used to speed up instead: the saturated `speed_limit` stopped pulling a
    couple of m/s over, while `makes_progress` still paid for distance.
    """
    world = _Dropping(
        _straight(2000.0),
        speed_limit_mps=20.0,
        horizon_m=200.0,
        field="velocity_limit_mps",
        before=12.0,
        after=limit,
        drop_s=10.0,
    )
    speeds = world.run(shared_policy(), 250).speeds
    at_drop = speeds[100]
    assert at_drop > 11.0
    assert speeds[100:].max() < at_drop + 0.1
    # A plan brakes no harder than the speed reference asks for (stl_driver
    # `braking_need_mps2`): to a stop request at three fifths of the
    # envelope's braking (2.35 m/s^2), eased off at half the jerk limit,
    # which stops from 12 m/s in 5.7 s; to a lower limit at
    # `pace_decel_mps2` (1.5 m/s^2), which takes 12 m/s to 4 in 5.5 s. Six
    # seconds on, a step of it the ego's lag behind the plan, it is there.
    # (Within five seconds, as this asked before, needed braking harder than
    # either.)
    if limit == 0.0:
        # Stopped, and held there: a stop request tolerates no speed, and
        # pays for no distance.
        assert speeds[160:].max() <= 0.05
    else:
        # Slowing down to 2 takes longer: about 7 s at the pace, the ramps
        # in. Settled, it holds within the tolerance: `makes_progress` pays
        # for no distance past what the limit allows, so nothing buys the
        # speed over it (#3631; the core's
        # `a_low_velocity_limit_holds_from_above_and_from_below`).
        assert speeds[160:].max() < limit + 2.0
        assert speeds[200:].max() < limit + STLDriverConfig().limits.speed_tolerance_mps


@pytest.mark.slow
def test_a_stop_request_brakes_without_an_abrupt_stop():
    """A stop request at 12 m/s eases into the stop rather than braking hard
    all the way down to it (#3625).

    Judged against the slowest plan the model could make, `speed_limit`
    asked for near-hardest braking right to the limit, and the ego stopped
    abruptly: about 37 m/s^3 of closed-loop jerk. The bound is the level of
    the first fix, about 10.
    """
    world = _Dropping(
        _straight(2000.0),
        speed_limit_mps=20.0,
        horizon_m=200.0,
        field="velocity_limit_mps",
        before=12.0,
        after=0.0,
        drop_s=10.0,
    )
    speeds = np.asarray(world.run(shared_policy(), 200).speeds)
    accel = np.diff(speeds) / 0.1
    jerk = np.diff(accel) / 0.1
    # Stopped in the 5.7 s the speed reference takes, a step behind it (as
    # in `test_a_velocity_limit_dropped_below_the_speed_slows_the_ego`).
    assert speeds[160:].max() <= 0.05
    assert np.abs(jerk[95:]).max() < 10.5


@pytest.mark.slow
def test_a_posted_limit_dropped_below_the_speed_slows_the_ego():
    world = _Dropping(
        _straight(2000.0),
        speed_limit_mps=13.9,
        horizon_m=200.0,
        field="speed_limit_mps",
        before=13.9,
        after=4.0,
        drop_s=10.0,
    )
    speeds = world.run(shared_policy(), 200).speeds
    at_drop = speeds[100]
    assert at_drop > 6.0
    assert speeds[100:].max() < at_drop + 0.1
    assert speeds[150:].max() < 4.0 + STLDriverConfig().limits.speed_tolerance_mps
