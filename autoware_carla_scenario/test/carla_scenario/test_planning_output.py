"""Decode the official T4Scene planning payload at the CARLA runtime boundary."""

import math

import numpy as np
import pytest
from t4scene.protobuf import common_pb2, planning_output_pb2

from autoware_carla_scenario.driver.geometry import Pose
from autoware_carla_scenario.driver.planning_output import (
    decode_planning_output,
    planning_output_to_local,
)


def _plan() -> planning_output_pb2.PlanningOutput:
    poses = np.array(
        [[[3.0, 1.0, 0.2], [4.0, 2.0, 0.3]], [[99.0, 99.0, 0], [98.0, 98.0, 0]]],
        dtype="<f8",
    )
    return planning_output_pb2.PlanningOutput(
        timestamp_ns=8_000_000_000,
        interval_ns=1_500,
        poses=common_pb2.NumericArray(
            dtype=common_pb2.NumericArray.FLOAT64,
            shape=poses.shape,
            data=poses.tobytes(),
        ),
    )


@pytest.mark.parametrize("include_motion", [False, True])
def test_selected_plan_uses_the_observed_rig_and_cumulative_time_offsets(
    include_motion: bool,
) -> None:
    plan = _plan()
    if include_motion:
        for field, value in (
            (plan.longitudinal_velocity_mps, 2.0),
            (plan.acceleration_mps2, 0.0),
            (plan.front_wheel_angle_rad, -0.1),
        ):
            field.dtype = common_pb2.NumericArray.FLOAT64
            field.shape.extend(plan.poses.shape[:2])
            field.data = np.full(field.shape, value, dtype="<f8").tobytes()
    trajectory = planning_output_to_local(
        decode_planning_output(plan.SerializeToString()),
        scene_anchor_ns=8_000_000_000,
        time_now_us=100_000,
        anchor=Pose.from_xyz_yaw(10.0, 5.0, 2.0, math.pi / 2),
    )
    assert list(trajectory.timestamps_us) == [100_000, 100_001, 100_003]
    assert len(trajectory.poses) == 3
    for pose, expected_xy, expected_yaw in zip(
        trajectory.poses,
        [(10, 5), (9, 8), (8, 9)],
        [math.pi / 2, math.pi / 2 + 0.2, math.pi / 2 + 0.3],
        strict=True,
    ):
        assert pose.position == pytest.approx((*expected_xy, 2.0))
        assert pose.yaw == pytest.approx(expected_yaw)


def test_rejects_a_plan_from_another_scene_tick() -> None:
    with pytest.raises(ValueError, match="current T4Scene anchor"):
        planning_output_to_local(
            decode_planning_output(_plan().SerializeToString()),
            scene_anchor_ns=8_050_000_000,
            time_now_us=100_000,
            anchor=Pose.from_xyz_yaw(0.0, 0.0, 0.0, 0.0),
        )


def test_direct_driver_cannot_bypass_optional_motion_validation() -> None:
    plan = decode_planning_output(_plan().SerializeToString())
    plan.front_wheel_angle_rad = np.zeros((1, 1))
    with pytest.raises(ValueError, match="front_wheel_angle_rad"):
        planning_output_to_local(
            plan,
            scene_anchor_ns=plan.timestamp_ns,
            time_now_us=0,
            anchor=Pose.identity(),
        )
