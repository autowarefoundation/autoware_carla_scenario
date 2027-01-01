"""The T4Scene contract's codes the converter writes, and how it reads a
logged number that may be null (docs/t4_scene.md).

A road user's object category (:func:`object_label`), a traffic light's bulb
colour, shape and status, and the ego's turn indicator, each as the contract
numbers it, and a logged value that may be null (an unknown, non-finite
value) as a float (:func:`nullable_float`, :func:`nullable_xyz`).
t4_scene.convert, which reads the log's mixed-type records and builds the
protobuf messages, re-exports them; this module needs neither.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Optional

from t4scene.data.ego import TurnIndicator
from t4scene.data.traffic_light import SignalShape, SignalState, SignalStatus
from t4scene.taxonomy import PerceptionLabelV1

from ..constants import CARLA_BICYCLE_BLUEPRINTS

__all__ = [
    "ARROW_COLOR",
    "ARROW_SHAPES",
    "BICYCLE",
    "CIRCLE",
    "COLORS",
    "PEDESTRIAN",
    "STATUSES",
    "STATUS_OFF",
    "STATUS_ON",
    "STATUS_UNKNOWN",
    "TURN_INDICATORS",
    "VEHICLE",
    "nullable_float",
    "nullable_xyz",
    "object_label",
]

#: The contract's object categories the converter writes (``BoxObjects.labels``).
VEHICLE = PerceptionLabelV1.VEHICLE.value
BICYCLE = PerceptionLabelV1.BICYCLE.value
PEDESTRIAN = PerceptionLabelV1.PEDESTRIAN.value
#: The contract's bulb colours (``TrafficLights.element_colors``) of CARLA's
#: light states; any other (``Off``, ``Unknown``) is UNKNOWN, 0.
COLORS: dict[str, int] = {
    "red": SignalState.RED.value,
    "yellow": SignalState.YELLOW.value,
    "green": SignalState.GREEN.value,
}
#: ``TrafficLights.element_shapes``: CARLA's lamp is one round bulb.
CIRCLE = SignalShape.CIRCLE.value
#: The arrow lamps the runtime lights beside it
#: (:mod:`~autoware_carla_scenario.coordinate.traffic_light_arrows`), by name.
ARROW_SHAPES: dict[str, int] = {
    "left": SignalShape.LEFT_ARROW.value,
    "right": SignalShape.RIGHT_ARROW.value,
    "straight": SignalShape.UP_ARROW.value,
}
#: The colour an arrow lamp is lit in.
ARROW_COLOR = SignalState.GREEN.value
#: ``TrafficLights.element_statuses``.
STATUS_UNKNOWN = SignalStatus.UNKNOWN.value
STATUS_OFF = SignalStatus.OFF.value
STATUS_ON = SignalStatus.ON.value
#: Each colour of :data:`COLORS` is on; ``off`` is off.
STATUSES: dict[str, int] = {color: STATUS_ON for color in COLORS}
STATUSES["off"] = STATUS_OFF
#: The contract's turn indicators (``EgoSequence.turn_indicators``) of the
#: log's ``turn_indicators`` states.
TURN_INDICATORS: dict[str, int] = {
    "off": TurnIndicator.DISABLED.value,
    "left": TurnIndicator.LEFT.value,
    "right": TurnIndicator.RIGHT.value,
    "hazard": TurnIndicator.HAZARD.value,
}


def nullable_xyz(values: Sequence[Optional[float]]) -> tuple[float, float, float]:
    """The first three of *values* as floats, null (an unknown value: the
    log writes a non-finite one as null) as NaN."""
    return (
        nullable_float(values[0]),
        nullable_float(values[1]),
        nullable_float(values[2]),
    )


def nullable_float(value: Optional[float]) -> float:
    """*value* as a float, null as NaN."""
    return float("nan") if value is None else float(value)


def object_label(type_id: str) -> int:
    """The contract's category of a road user of blueprint *type_id*: a
    walker a pedestrian, one of CARLA's bicycles a bicycle (as WOSAC tells a
    cyclist, ``CARLA_BICYCLE_BLUEPRINTS``), any other vehicle a vehicle."""
    if type_id.startswith("walker."):
        return PEDESTRIAN
    if type_id in CARLA_BICYCLE_BLUEPRINTS:
        return BICYCLE
    return VEHICLE
