"""How tight a vehicle turns, from an Autoware ``vehicle_info``.

An Autoware vehicle description (``vehicle_info.param.yaml``) gives a
vehicle's ``wheel_base``, ``wheel_tread`` and ``max_steer_angle``.  The
steering angle is the bicycle model's: at full lock the rear axle's centre
draws a circle of ``wheel_base / tan(max_steer_angle)``.  A
:class:`~.models.SpecifiedVehicle` keeps how tight it turns as the circle
of the outer front wheel's centre (``minimum_turning_radius_m``), which
:func:`turning_radius_m` works out from the three, as the starter's vehicle
has it; a preview turns it back into the rear axle's circle.

The ssv2 import (its ``vehicle_info`` option) and ``import-t4scene``
(``--vehicle-info``) read one with :func:`read_vehicle_info`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Union

import yaml

__all__ = [
    "VehicleInfo",
    "load_vehicle_info",
    "read_vehicle_info",
    "turning_radius_m",
    "vehicle_info_axles",
]


@dataclass(frozen=True)
class VehicleInfo:
    """What of an Autoware ``vehicle_info`` says how the vehicle turns.

    Attributes:
        wheelbase_m: ``wheel_base``, front axle to rear axle.
        wheel_tread_m: ``wheel_tread``, the front wheels' track.
        max_steer_angle_rad: ``max_steer_angle``, the bicycle model's.
    """

    wheelbase_m: float
    wheel_tread_m: float
    max_steer_angle_rad: float


def turning_radius_m(
    wheelbase_m: float, wheel_tread_m: float, max_steer_angle_rad: float
) -> float:
    """The circle the outer front wheel's centre draws at full lock (m), for
    a bicycle-model steering angle: the rear axle's centre is on one of
    ``wheelbase / tan(angle)``, the outer wheel half the track further out
    and a wheelbase ahead."""
    rear_axle_m = wheelbase_m / math.tan(max_steer_angle_rad)
    return math.hypot(wheelbase_m, rear_axle_m + wheel_tread_m / 2.0)


def load_vehicle_info(path: Union[str, Path]) -> Mapping[str, Any]:
    """The parameters of the ``vehicle_info.param.yaml`` at *path*, checked
    (:func:`read_vehicle_info`).

    Raises:
        ValueError: It is not YAML, or does not say how the vehicle turns.
        OSError: It cannot be read.
    """
    try:
        loaded = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"{path}: not a vehicle_info: {error}") from None
    info = loaded if isinstance(loaded, Mapping) else {}
    try:
        read_vehicle_info(info)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from None
    return info


def read_vehicle_info(info: Union[str, Path, Mapping[str, Any]]) -> VehicleInfo:
    """How the vehicle an Autoware ``vehicle_info`` (a
    ``vehicle_info.param.yaml``, or its parameters) describes turns.

    Raises:
        ValueError: It is not YAML, or lacks a finite ``wheel_base``,
            ``wheel_tread`` or ``max_steer_angle``, or one is out of range.
        OSError: *info* is a path that cannot be read.
    """
    if not isinstance(info, Mapping):
        info = load_vehicle_info(info)
    params: Mapping[str, Any] = info
    # A ROS 2 parameter file nests them under a node pattern.
    for node in info.values() if "wheel_base" not in info else ():
        if isinstance(node, Mapping) and isinstance(
            node.get("ros__parameters"), Mapping
        ):
            params = node["ros__parameters"]
            break
    values: list[float] = []
    for key in ("wheel_base", "wheel_tread", "max_steer_angle"):
        value = params.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                "the vehicle_info has no usable wheel_base, wheel_tread and "
                f"max_steer_angle: {key} is {value!r}"
            )
        values.append(float(value))
    wheelbase, tread, steering = values
    if not (
        all(math.isfinite(v) for v in values)
        and wheelbase > 0
        and tread > 0
        and 0 < steering < math.pi / 2
    ):
        raise ValueError(
            "the vehicle_info's wheel_base, wheel_tread or max_steer_angle is out of range"
        )
    return VehicleInfo(wheelbase, tread, steering)


def vehicle_info_axles(info: Union[str, Path, Mapping[str, Any]]) -> dict[str, float]:
    """The wheelbase, track and turning radius an Autoware ``vehicle_info``
    gives, as :class:`~.models.SpecifiedVehicle` fields.

    Raises:
        ValueError: As :func:`read_vehicle_info`.
        OSError: *info* is a path that cannot be read.
    """
    vehicle = read_vehicle_info(info)
    return {
        "wheelbase_m": vehicle.wheelbase_m,
        "wheel_tread_m": vehicle.wheel_tread_m,
        "minimum_turning_radius_m": round(
            turning_radius_m(
                vehicle.wheelbase_m, vehicle.wheel_tread_m, vehicle.max_steer_angle_rad
            ),
            3,
        ),
    }
