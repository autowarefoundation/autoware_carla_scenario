"""How tight a vehicle turns, from an Autoware ``vehicle_info``.

An Autoware vehicle description (``vehicle_info.param.yaml``) gives a
vehicle's ``wheel_base``, ``wheel_tread`` and ``max_steer_angle``; together
they say the circle its outer front wheel draws at full lock, which a
:class:`~.models.SpecifiedVehicle` keeps as ``minimum_turning_radius_m``.
The ssv2 import (its ``vehicle_info`` option) and ``import-t4scene``
(``--vehicle-info``) read one with :func:`vehicle_info_axles`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Union

import yaml

__all__ = ["vehicle_info_axles"]


def vehicle_info_axles(info: Union[str, Path, Mapping[str, Any]]) -> dict[str, float]:
    """The wheelbase, track and turning radius an Autoware ``vehicle_info``
    (a ``vehicle_info.param.yaml``, or its parameters) gives, as
    :class:`~.models.SpecifiedVehicle` fields.

    Raises:
        ValueError: It lacks ``wheel_base``, ``wheel_tread`` or
            ``max_steer_angle``, or one is out of range.
        OSError: *info* is a path that cannot be read.
    """
    if not isinstance(info, Mapping):
        loaded = yaml.safe_load(Path(info).read_text(encoding="utf-8"))
        info = loaded if isinstance(loaded, Mapping) else {}
    params: Mapping[str, Any] = info
    # A ROS 2 parameter file nests them under a node pattern.
    for node in info.values() if "wheel_base" not in info else ():
        if isinstance(node, Mapping) and isinstance(
            node.get("ros__parameters"), Mapping
        ):
            params = node["ros__parameters"]
            break
    try:
        wheelbase = float(params["wheel_base"])
        tread = float(params["wheel_tread"])
        steering = float(params["max_steer_angle"])
    except (KeyError, TypeError, ValueError) as why:
        raise ValueError(
            f"the vehicle_info has no usable wheel_base, wheel_tread and max_steer_angle: {why}"
        ) from None
    if not (wheelbase > 0 and tread > 0 and 0 < steering < math.pi / 2):
        raise ValueError(
            "the vehicle_info's wheel_base, wheel_tread or max_steer_angle is out of range"
        )
    return {
        "wheelbase_m": wheelbase,
        "wheel_tread_m": tread,
        # The outer front wheel's centre, at full lock, as from the axles.
        "minimum_turning_radius_m": round(wheelbase / math.sin(steering), 3),
    }
