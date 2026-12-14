"""Adapt the official T4Scene command to CARLA's Ackermann controller."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Optional, Protocol

import numpy as np
from google.protobuf.message import DecodeError
from t4scene import ControlOutput
from t4scene.protobuf import control_output_pb2

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

    from .base import DriverClientConfig

_FLOAT32_MAX = float(np.finfo(np.float32).max)


class TrajectoryController(Protocol):
    """One scenario's local controller. All messages are serialized T4Scene protos."""

    period_ns: int

    def step(
        self, scene: bytes, plan: Optional[bytes], *, control: bool
    ) -> Optional[bytes]:
        """Ingest a fresh plan when available and emit ControlOutput when due."""
        ...

    def close(self) -> None:
        """Release all scenario state."""
        ...


def open_trajectory_controller(
    config: DriverClientConfig, period_us: int
) -> Optional[TrajectoryController]:
    """Load the trusted factory without requiring ROS in a default ACS install."""
    if config.trajectory_controller is None:
        return None
    module, name = config.trajectory_controller.split(":")
    factory = getattr(import_module(module), name)
    controller: TrajectoryController = factory(config.trajectory_controller_config)
    try:
        if controller.period_ns != period_us * 1_000:
            raise ValueError(
                f"trajectory_controller period {controller.period_ns} ns does not "
                f"match driver.policy_timestep_s={config.policy_timestep_s}"
            )
    except BaseException:
        controller.close()
        raise
    return controller


def decode_control_output(payload: bytes) -> ControlOutput:
    """Validate at the SDK boundary before narrowing targets for CARLA."""
    try:
        message = control_output_pb2.ControlOutput.FromString(payload)
    except DecodeError as exc:
        raise ValueError("invalid T4Scene ControlOutput protobuf") from exc
    target = ControlOutput.from_proto(message)
    for field, value in message.ListFields():
        if field.type == field.TYPE_DOUBLE and abs(value) > _FLOAT32_MAX:
            raise ValueError(f"ControlOutput.{field.name} must fit a finite float32")
    return target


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
