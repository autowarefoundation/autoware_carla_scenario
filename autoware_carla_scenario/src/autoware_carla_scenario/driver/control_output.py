"""Adapt the official T4Scene command to CARLA's Ackermann controller."""

from __future__ import annotations

from dataclasses import fields, replace
from typing import TYPE_CHECKING

import numpy as np
from google.protobuf.message import DecodeError
from t4scene import ControlOutput
from t4scene.protobuf import control_output_pb2

if TYPE_CHECKING:
    import typesafe_carla.carla as carla


_FLOAT32_MAX = float(np.finfo(np.float32).max)


def decode_control_output(payload: bytes) -> ControlOutput:
    """Validate at the SDK boundary before narrowing targets for CARLA."""
    try:
        message = control_output_pb2.ControlOutput.FromString(payload)
    except DecodeError as exc:
        raise ValueError("invalid T4Scene ControlOutput protobuf") from exc
    target = ControlOutput.from_proto(message)
    _check_range(target)
    return target


def _check_range(target: ControlOutput) -> None:
    for field in fields(target):
        value = getattr(target, field.name)
        if value is not None and abs(value) > _FLOAT32_MAX:
            raise ValueError(f"ControlOutput.{field.name} must fit a finite float32")


def snapshot_control_output(target: ControlOutput) -> ControlOutput:
    """Validate and hold a private copy even when an in-process client reuses its command."""
    target.validate()
    _check_range(target)
    return replace(target)


def apply_control_output(
    target: ControlOutput, vehicle: carla.Actor, *, positive_left: bool
) -> None:
    """Apply one SDK command without the ACS trajectory follower or ROS 2."""
    import typesafe_carla.carla as carla  # noqa: PLC0415

    vehicle.apply_ackermann_control(
        carla.VehicleAckermannControl(
            # UE passes the Ackermann angle through. mini-carla negates it internally.
            steer=target.steering_tire_angle_rad
            if positive_left
            else -target.steering_tire_angle_rad,
            steer_speed=abs(target.steering_tire_rotation_rate_radps or 0.0),
            speed=target.velocity_mps,
            acceleration=abs(target.acceleration_mps2 or 0.0),
            jerk=abs(target.jerk_mps3 or 0.0),
        )
    )
