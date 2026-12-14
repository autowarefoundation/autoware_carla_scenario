"""Anchor a T4Scene plan once and publish it on its original time grid."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, sin

import numpy as np
from autoware_planning_msgs.msg import Trajectory
from t4scene import PlanningOutput, T4Scene
from t4scene.data.array_ops import to_numpy
from t4scene_ros import trajectory


def world_pose(scene: T4Scene) -> np.ndarray:
    """Compose the Scene and current ego planar poses into map-frame [x, y, yaw]."""
    ego = scene.current_frame.ego_status
    pose = None if ego is None else ego.ego_pose
    origin = scene.global_origin
    if pose is None or origin is None:
        raise ValueError("control requires the Scene world origin and ego pose")
    origin, pose = to_numpy((origin, pose), detach=True, copy_arrays=False)
    if np.ma.is_masked(origin) or np.ma.is_masked(pose):
        raise ValueError("control requires known ego and world poses")
    x, y, yaw = np.asarray(origin, dtype=np.float64)
    dx, dy, heading = np.asarray(pose, dtype=np.float64)
    c, s = cos(yaw), sin(yaw)
    angle = yaw + heading
    world = np.array(
        [x + c * dx - s * dy, y + s * dx + c * dy, atan2(sin(angle), cos(angle))]
    )
    if not np.isfinite(world).all():
        raise ValueError("control requires finite ego and world poses")
    return world


@dataclass(frozen=True, eq=False)
class Reference:
    """A plan together with the fixed map pose of its local coordinate frame."""

    plan: PlanningOutput
    world_from_ego: np.ndarray

    @classmethod
    def from_scene(cls, scene: T4Scene, plan: PlanningOutput) -> Reference:
        """Keep the planning anchor even when the next control tick has a newer Scene."""
        if plan.timestamp_ns != int(scene.timestamps_ns[scene.current_index]):
            raise ValueError(
                "control reference timestamp must match its source Scene anchor"
            )
        return cls(plan, world_pose(scene))


def reference_trajectory(reference: Reference) -> Trajectory:
    """Publish candidate zero, filling only absent motion fields and the implicit origin."""
    plan = to_numpy(reference.plan, detach=True, copy_arrays=False)
    plan.validate()
    poses = np.asarray(plan.poses)[0]
    poses = poses.astype(np.result_type(poses, np.float32), copy=False)
    dt = plan.interval_ns / 1_000_000_000
    delta = np.diff(poses[:, :2], axis=0, prepend=np.zeros_like(poses[:1, :2]))
    yaw = np.concatenate((np.zeros(1, dtype=poses.dtype), poses[:-1, 2]))
    advance = delta[:, 0] * np.cos(yaw) + delta[:, 1] * np.sin(yaw)
    if plan.longitudinal_velocity_mps is None:
        speed = np.linalg.norm(delta, axis=1) / dt
    else:
        speed = np.asarray(plan.longitudinal_velocity_mps)[0]
        speed = speed.astype(np.result_type(speed, np.float32), copy=False)
    if (advance < -1e-6).any() or (speed < 0).any():
        raise ValueError("T4SceneController only supports forward trajectories")

    if plan.acceleration_mps2 is None:
        acceleration = np.diff(speed, append=speed[-1:]) / dt
    else:
        acceleration = plan.acceleration_mps2[0]
    wheel = (
        np.zeros_like(speed)
        if plan.front_wheel_angle_rad is None
        else plan.front_wheel_angle_rad[0]
    )
    target = PlanningOutput(
        plan.timestamp_ns,
        plan.interval_ns,
        poses[None],
        turn_indicator=plan.turn_indicator,
        longitudinal_velocity_mps=speed[None],
        acceleration_mps2=acceleration[None],
        front_wheel_angle_rad=wheel[None],
    )
    return trajectory(
        target,
        reference.world_from_ego,
        initial_motion=(speed[0], acceleration[0], wheel[0]),
    )
