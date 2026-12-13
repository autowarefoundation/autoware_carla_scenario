"""Decode a policy's T4Scene control and hand it to CARLA's Ackermann controller."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import numpy as np
from google.protobuf.message import DecodeError

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

_FLOAT32_MAX = float(np.finfo(np.float32).max)


@dataclass(frozen=True)
class ControlOutput:
    """One target in the policy's right-handed frame, on its scene clock."""

    timestamp_ns: int
    steering_tire_angle_rad: float
    velocity_mps: float
    acceleration_mps2: Optional[float] = None
    steering_tire_rotation_rate_radps: Optional[float] = None
    jerk_mps3: Optional[float] = None

    def __post_init__(self) -> None:
        """Refuse non-finite or overflowing values before a CARLA call."""
        for key, value in (
            ("steering_tire_angle_rad", self.steering_tire_angle_rad),
            ("velocity_mps", self.velocity_mps),
            ("acceleration_mps2", self.acceleration_mps2),
            (
                "steering_tire_rotation_rate_radps",
                self.steering_tire_rotation_rate_radps,
            ),
            ("jerk_mps3", self.jerk_mps3),
        ):
            if value is not None and (
                not math.isfinite(value) or abs(value) > _FLOAT32_MAX
            ):
                raise ValueError(f"ControlOutput.{key} must fit a finite float32")

    @classmethod
    def from_bytes(cls, payload: bytes) -> ControlOutput:
        """Decode the official T4Scene wire message, checking required presence."""
        from ..t4_scene._proto import control_output_pb2  # noqa: PLC0415

        try:
            message = control_output_pb2.ControlOutput.FromString(payload)
        except DecodeError as exc:
            raise ValueError("invalid T4Scene ControlOutput protobuf") from exc
        for key in ("timestamp_ns", "steering_tire_angle_rad", "velocity_mps"):
            if not message.HasField(key):
                raise ValueError(f"ControlOutput.{key} is missing")
        return cls(
            timestamp_ns=message.timestamp_ns,
            steering_tire_angle_rad=message.steering_tire_angle_rad,
            velocity_mps=message.velocity_mps,
            acceleration_mps2=(
                message.acceleration_mps2
                if message.HasField("acceleration_mps2")
                else None
            ),
            steering_tire_rotation_rate_radps=(
                message.steering_tire_rotation_rate_radps
                if message.HasField("steering_tire_rotation_rate_radps")
                else None
            ),
            jerk_mps3=message.jerk_mps3 if message.HasField("jerk_mps3") else None,
        )

    def apply(self, vehicle: carla.Actor, *, positive_left: bool) -> None:
        """Apply this target, without the ACS trajectory follower or ROS 2."""
        import typesafe_carla.carla as carla  # noqa: PLC0415

        vehicle.apply_ackermann_control(
            carla.VehicleAckermannControl(
                # UE passes the Ackermann angle through (positive right).
                # mini-carla 0.15.1 negates it in world.rs (positive left).
                steer=self.steering_tire_angle_rad
                if positive_left
                else -self.steering_tire_angle_rad,
                steer_speed=abs(self.steering_tire_rotation_rate_radps or 0.0),
                speed=self.velocity_mps,
                acceleration=abs(self.acceleration_mps2 or 0.0),
                jerk=abs(self.jerk_mps3 or 0.0),
            )
        )
