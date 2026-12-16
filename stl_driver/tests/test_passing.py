# SPDX-License-Identifier: Apache-2.0
"""Passing a stopped vehicle: when the passing rules go round one, and when not."""

from __future__ import annotations

import math

import numpy as np
import pytest
from carla_driver_interface.protocol import (
    AABB,
    CarlaActorState,
    CarlaRendererData,
    DynamicState,
    TrafficLightState,
    Vec3,
)
from carla_driver_interface.protocol import Pose as PoseProto
from carla_driver_interface.protocol import Quat as QuatProto

from stl_driver.config import STLDriverConfig
from stl_driver.frenet import build_route_table
from stl_driver.passing import (
    Obstacle,
    Passing,
    find_stopped_obstacle,
    is_parked,
    pass_offsets,
)
from stl_driver.policy import EgoPolicy
from tests.conftest import straight_route
from tests.test_policy import TIME_NOW_US, context

CONFIG = STLDriverConfig()
LIMITS = CONFIG.limits
PASSING = CONFIG.passing
STEP_US = 100_000


def stopped_car(
    x_m: float, y_m: float, *, red: bool = False, speed: float = 0.0, yaw_deg: float = 0.0
):
    light = (
        TrafficLightState.TRAFFIC_LIGHT_STATE_RED
        if red
        else TrafficLightState.TRAFFIC_LIGHT_STATE_NONE
    )
    return CarlaRendererData(
        ego_traffic_light=light,
        ego_traffic_light_distance_m=30.0 if red else -1.0,
        speed_limit_mps=13.9,
        actors=[
            CarlaActorState(
                track_id="parked",
                type_id="vehicle.mini.cooper",
                pose_local_to_aabb=PoseProto(
                    vec=Vec3(x=x_m, y=y_m, z=0.0),
                    quat=QuatProto(
                        w=math.cos(math.radians(yaw_deg) / 2.0),
                        x=0.0,
                        y=0.0,
                        z=math.sin(math.radians(yaw_deg) / 2.0),
                    ),
                ),
                aabb=AABB(size_x=3.9, size_y=1.8, size_z=1.5),
                dynamic_state=DynamicState(linear_velocity=Vec3(x=speed, y=0.0, z=0.0)),
            )
        ],
    )


def drive_for(policy: EgoPolicy, data: CarlaRendererData, seconds: float, uuid: str):
    """Drive standing still behind ``data``'s car for ``seconds``; the last result."""
    route = straight_route()
    result = None
    for step in range(int(round(seconds / 0.1)) + 1):
        result = policy.drive(
            context(
                route=route,
                speed_mps=0.0,
                renderer_data=data,
                time_now_us=TIME_NOW_US + step * STEP_US,
                uuid=uuid,
            )
        )
    assert result is not None
    return result


@pytest.fixture(scope="module")
def policy() -> EgoPolicy:
    return EgoPolicy()


def test_a_parked_car_is_passed_after_the_wait_on_its_free_side(policy):
    # Parked to the left of the lane's centre, 4 m beyond the ego's front.
    data = stopped_car(LIMITS.ego_front_m() + 4.0 + 1.95, 0.9)
    before = drive_for(policy, data, PASSING.wait_s - 0.5, "early")
    assert before.debug_scalars["passing"] == 0.0

    after = drive_for(policy, data, PASSING.wait_s + 0.3, "late")
    assert after.debug_scalars["passing"] == 1.0
    assert after.debug_scalars["pass_shift_m"] < 0.0  # to the right
    assert after.debug_scalars["stl_pass_go"] > after.debug_scalars["stl_pass_stay"]


def test_a_car_queued_in_the_middle_of_the_lane_is_not_passed(policy):
    data = stopped_car(LIMITS.ego_front_m() + 4.0 + 1.95, 0.0)
    result = drive_for(policy, data, PASSING.wait_s + 1.0, "queued")
    assert result.debug_scalars["passing"] == 0.0


def test_a_car_waiting_at_a_red_light_is_not_passed(policy):
    data = stopped_car(LIMITS.ego_front_m() + 4.0 + 1.95, 0.9, red=True)
    result = drive_for(policy, data, PASSING.wait_s + 1.0, "red")
    assert result.debug_scalars["passing"] == 0.0


def test_a_car_stopped_across_our_path_is_not_passed(policy):
    # Off centre like a parked car, but turned across the lane: one waiting
    # in a junction, which is traffic to give way to, not to go round.
    data = stopped_car(LIMITS.ego_front_m() + 4.0 + 1.95, 0.9, yaw_deg=70.0)
    result = drive_for(policy, data, PASSING.wait_s + 1.0, "across")
    assert result.debug_scalars["passing"] == 0.0


def test_parked_means_off_centre_along_the_lane_and_passable():
    def parked(**kwargs) -> bool:
        obstacle = Obstacle(
            **{"rear_m": 10.0, "front_m": 14.0, "offset_m": 0.9, "half_width_m": 0.9, **kwargs}
        )
        return is_parked(obstacle, ego_half_width_m=1.0, passing=PASSING)

    assert parked()
    assert parked(alignment=-1.0)  # facing us, still along the lane
    assert not parked(offset_m=0.1)  # queued in the middle
    assert not parked(alignment=math.cos(math.radians(60.0)))  # across the lane
    assert not parked(offset_m=0.5, half_width_m=2.5)  # too wide to go round


def test_a_moving_car_is_not_an_obstacle():
    table = build_route_table(straight_route(), ds=1.0, length_m=120.0)
    moving = [(np.array([12.0, 0.9]), np.array([1.0, 0.0]), 3.0, 3.9, 1.8)]
    stopped = [(np.array([12.0, 0.9]), np.array([1.0, 0.0]), 0.0, 3.9, 1.8)]
    kwargs = dict(
        ego_front_m=LIMITS.ego_front_m(),
        ego_rear_m=1.0,
        ego_half_width_m=1.0,
        passing=PASSING,
    )
    assert find_stopped_obstacle(moving, table, 0.0, **kwargs) is None
    found = find_stopped_obstacle(stopped, table, 0.0, **kwargs)
    assert found is not None and found.offset_m == pytest.approx(0.9)


def test_a_car_beside_the_lane_is_not_an_obstacle():
    table = build_route_table(straight_route(), ds=1.0, length_m=120.0)
    beside = [(np.array([12.0, 3.2]), np.array([1.0, 0.0]), 0.0, 3.9, 1.8)]
    assert (
        find_stopped_obstacle(
            beside,
            table,
            0.0,
            ego_front_m=LIMITS.ego_front_m(),
            ego_rear_m=1.0,
            ego_half_width_m=1.0,
            passing=PASSING,
        )
        is None
    )


def test_the_shift_ramps_on_holds_alongside_and_ramps_off():
    obstacle = Obstacle(rear_m=30.0, front_m=34.0, offset_m=0.9, half_width_m=0.9)
    stations = np.arange(0.0, 80.0, 1.0)
    offsets = pass_offsets(
        stations,
        0.0,
        obstacle,
        ego_half_width_m=1.0,
        ego_front_m=3.75,
        ego_rear_m=1.0,
        passing=PASSING,
    )
    shift = 0.9 - 0.9 - (1.0 + PASSING.side_margin_m)
    assert offsets[0] == pytest.approx(0.0)
    assert offsets[30] == pytest.approx(shift)  # alongside
    assert offsets[34] == pytest.approx(shift)
    assert offsets[-1] == pytest.approx(0.0)  # given back
    assert np.all(np.diff(offsets[:27]) <= 1e-9)  # taken on monotonically


@pytest.mark.parametrize(
    "kwargs",
    [{"wait_s": 0.0}, {"aside_m": -0.1}, {"taper_m": float("nan")}, {"aligned_deg": 120.0}],
)
def test_inconsistent_passing_constants_are_refused(kwargs):
    with pytest.raises(ValueError):
        Passing(**kwargs)


def test_something_standing_off_our_path_is_no_reason_to_wait(policy):
    table = build_route_table(straight_route(), ds=1.0, length_m=120.0)
    n_steps = CONFIG.horizon.n_steps
    beside = np.tile(np.array([[6.0, 3.4]]), (n_steps, 1))  # the next lane, standing
    ahead = np.tile(np.array([[12.0, 0.0]]), (n_steps, 1))  # on our path, standing
    # the next lane, moving
    moving = np.stack([np.array([6.0 + 0.5 * k, 3.4]) for k in range(n_steps)])
    centres = np.stack([beside, ahead, moving], axis=1)
    radii = np.array([1.0, 1.0, 1.0])
    excused = policy._standing_aside(centres, radii, table, 0.0)
    assert excused.tolist() == [1.0, 0.0, 0.0]


def test_the_ego_pulls_away_from_beside_a_vehicle_stopped_in_the_next_lane(policy):
    data = stopped_car(LIMITS.ego_front_m() - 1.0, 2.6)
    result = drive_for(policy, data, 0.5, "beside")
    assert result.debug_scalars["plan_mean_speed_mps"] > 0.5
