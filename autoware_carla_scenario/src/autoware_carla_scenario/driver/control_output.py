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


class AckermannActuator:
    """Latch fresh targets from either controller and apply them on physics ticks."""

    def __init__(self, *, positive_left: bool) -> None:
        self._positive_left = positive_left
        self.target: ControlOutput | None = None

    def reset(self) -> None:
        """Release the previous command on termination, restart or a new decision."""
        self.target = None

    def update(
        self, target: ControlOutput | None, *, due: bool, anchor_ns: int | None
    ) -> None:
        """A plan-only tick retains the previous target. A missed control tick never does."""
        if due:
            self.reset()
        if target is None:
            return
        if not due:
            raise RuntimeError(
                "received ControlOutput outside a scheduled control step"
            )
        if anchor_ns is not None and target.timestamp_ns != anchor_ns:
            raise RuntimeError(
                f"ControlOutput timestamp {target.timestamp_ns} ns does not match "
                f"the current T4Scene anchor {anchor_ns} ns"
            )
        target.validate()
        _check_range(target)
        # A local follower can reuse its mutable SDK object on the next tick.
        self.target = replace(target)

    def apply(self, vehicle: carla.Actor, *, required: bool) -> None:
        """A split clock may have no target yet before its first control tick."""
        target = self.target
        if target is None:
            if required:
                raise RuntimeError(
                    "Ackermann control requires a fresh ControlOutput "
                    "on each control step after warm-up"
                )
            return
        import typesafe_carla.carla as carla  # noqa: PLC0415

        vehicle.apply_ackermann_control(
            carla.VehicleAckermannControl(
                # UE passes the Ackermann angle through. mini-carla negates it internally.
                steer=target.steering_tire_angle_rad
                if self._positive_left
                else -target.steering_tire_angle_rad,
                steer_speed=abs(target.steering_tire_rotation_rate_radps or 0.0),
                speed=target.velocity_mps,
                acceleration=abs(target.acceleration_mps2 or 0.0),
                jerk=abs(target.jerk_mps3 or 0.0),
            )
        )
