"""Adapt the selected T4Scene plan to the ACS trajectory follower."""

from __future__ import annotations

from typing import Optional

from google.protobuf.message import DecodeError
from t4scene import PlanningOutput
from t4scene.protobuf import planning_output_pb2

from .geometry import Pose, Trajectory

_NS_PER_US = 1_000


def decode_planning_output(payload: bytes) -> PlanningOutput:
    """Validate the complete plan once at the CDI boundary."""
    try:
        return PlanningOutput.from_proto(
            planning_output_pb2.PlanningOutput.FromString(payload)
        )
    except DecodeError as exc:
        raise ValueError("invalid T4Scene PlanningOutput protobuf") from exc


def planning_output_to_local(
    plan: PlanningOutput,
    *,
    scene_anchor_ns: Optional[int],
    time_now_us: int,
    anchor: Pose,
) -> Trajectory:
    """Bind candidate zero to the observation for markers and pedal tracking."""
    plan.validate()
    if scene_anchor_ns is None or plan.timestamp_ns != scene_anchor_ns:
        raise ValueError(
            f"PlanningOutput timestamp {plan.timestamp_ns} ns does not match "
            f"the current T4Scene anchor {scene_anchor_ns} ns"
        )
    if plan.interval_ns < _NS_PER_US:
        raise ValueError("CARLA plan interval must be at least one microsecond")

    trajectory = Trajectory([time_now_us], [anchor])
    for step, (x, y, yaw) in enumerate(plan.poses[0], start=1):
        time_us = time_now_us + step * plan.interval_ns // _NS_PER_US
        trajectory.append(time_us, anchor @ Pose.from_xyz_yaw(x, y, 0.0, yaw))
    return trajectory
