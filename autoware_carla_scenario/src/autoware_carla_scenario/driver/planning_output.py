"""Adapt the selected T4Scene plan to the ACS trajectory follower."""

from __future__ import annotations

from typing import Optional

import numpy as np
from google.protobuf.message import DecodeError

from .geometry import Pose, Trajectory

_NS_PER_US = 1_000


def planning_output_to_local(
    payload: bytes,
    *,
    scene_anchor_ns: Optional[int],
    time_now_us: int,
    anchor: Pose,
) -> Trajectory:
    """Decode candidate zero, using the same anchor and time grid as egodriver."""
    from ..t4_scene._proto import common_pb2, planning_output_pb2  # noqa: PLC0415

    try:
        plan = planning_output_pb2.PlanningOutput.FromString(payload)
    except DecodeError as exc:
        raise ValueError("invalid T4Scene PlanningOutput protobuf") from exc
    if not plan.HasField("timestamp_ns"):
        raise ValueError("T4Scene PlanningOutput has no timestamp_ns")
    if scene_anchor_ns is None or plan.timestamp_ns != scene_anchor_ns:
        raise ValueError(
            f"PlanningOutput timestamp {plan.timestamp_ns} ns does not match "
            f"the current T4Scene anchor {scene_anchor_ns} ns"
        )
    if plan.interval_ns < _NS_PER_US:
        raise ValueError("CARLA plan interval must be at least one microsecond")

    poses = plan.poses
    shape = tuple(poses.shape)
    if (
        len(shape) != 3
        or shape[0] < 1
        or shape[1] < 1
        or shape[2] != 3
        or poses.dtype != common_pb2.NumericArray.FLOAT64
    ):
        raise ValueError("PlanningOutput poses must be a float64 [K,N,3] array")
    elements = shape[0] * shape[1] * 3
    if len(poses.data) != elements * 8 or (
        poses.HasField("mask") and (len(poses.mask) != elements or any(poses.mask))
    ):
        raise ValueError(
            "PlanningOutput pose data must match its shape and be unmasked"
        )
    if plan.timestamp_ns + shape[1] * plan.interval_ns >= 2**63:
        raise ValueError("PlanningOutput pose times must fit in int64")
    selected = np.frombuffer(poses.data, dtype="<f8", count=shape[1] * 3).reshape(-1, 3)
    if not np.isfinite(selected).all():
        raise ValueError("PlanningOutput candidate zero must be finite")

    trajectory = Trajectory([time_now_us], [anchor])
    for step, (x, y, yaw) in enumerate(selected, start=1):
        time_us = time_now_us + step * plan.interval_ns // _NS_PER_US
        trajectory.append(time_us, anchor @ Pose.from_xyz_yaw(x, y, 0.0, yaw))
    return trajectory
