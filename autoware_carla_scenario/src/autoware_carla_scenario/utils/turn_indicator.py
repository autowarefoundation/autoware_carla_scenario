"""A vehicle's turn indicators, as the blinker bits of its CARLA light state.

The one place that knows which ``carla.VehicleLightState`` bits are the turn
indicators: :class:`~autoware_carla_scenario.conditions.TurnIndicatorCondition`
reads them; :class:`~autoware_carla_scenario.actions.TurnIndicatorAction`, a
driver policy's command (``ego.entity=carla_driver``) and Autoware's
``TurnIndicatorsCommand`` (``ego.entity=autoware`` and ``ros2``) set them.
Setting them leaves every other light as it is.
"""

from __future__ import annotations

from enum import Enum, auto
from typing import TYPE_CHECKING, Callable, Optional, Union

from ..enum_settings import enum_setting
from ..traffic_side import SideByTraffic
from .vehicles import as_vehicle

if TYPE_CHECKING:
    import typesafe_carla.carla as carla


class TurnIndicatorState(Enum):
    """Which turn indicators a vehicle shows.

    Attributes:
        OFF: Neither.
        LEFT: The left one only.
        RIGHT: The right one only.
        HAZARD: Both, as hazard lights show them.
    """

    OFF = auto()
    LEFT = auto()
    RIGHT = auto()
    HAZARD = auto()


class RequestedIndicator(Enum):
    """Which turn indicators a scenario expects or lights: a
    :class:`TurnIndicatorState`, or ``KERB`` / ``OFFSIDE`` named by the
    traffic, which :func:`on_map` reads as one."""

    OFF = auto()
    LEFT = auto()
    RIGHT = auto()
    HAZARD = auto()
    KERB = auto()
    OFFSIDE = auto()


def requested_indicator(
    value: Union[RequestedIndicator, TurnIndicatorState, str],
) -> RequestedIndicator:
    """*value*, the ``state`` a turn indicator condition or action is given,
    as a :class:`RequestedIndicator`: a :class:`TurnIndicatorState` as the
    member of its name, a name in any case as that member (#3292).

    Raises:
        ValueError: *value* names no member.
    """
    if isinstance(value, TurnIndicatorState):
        return _ASKED_AS_SHOWN[value]
    return enum_setting("state", RequestedIndicator, value)


#: The :class:`RequestedIndicator` members a vehicle shows as they are, each
#: the :class:`TurnIndicatorState` it is.
_SHOWN_AS_ASKED: dict[RequestedIndicator, TurnIndicatorState] = {
    RequestedIndicator.OFF: TurnIndicatorState.OFF,
    RequestedIndicator.LEFT: TurnIndicatorState.LEFT,
    RequestedIndicator.RIGHT: TurnIndicatorState.RIGHT,
    RequestedIndicator.HAZARD: TurnIndicatorState.HAZARD,
}
#: Each :class:`TurnIndicatorState` as the member that asks for it.
_ASKED_AS_SHOWN: dict[TurnIndicatorState, RequestedIndicator] = {
    shown: asked for asked, shown in _SHOWN_AS_ASKED.items()
}
#: The members named by the traffic, each the side of the road it is
#: (:class:`~autoware_carla_scenario.traffic_side.SideByTraffic`).
_BY_TRAFFIC: dict[RequestedIndicator, SideByTraffic] = {
    RequestedIndicator.KERB: SideByTraffic.KERB,
    RequestedIndicator.OFFSIDE: SideByTraffic.OFFSIDE,
}
#: The indicator towards each side of the road.
_TOWARDS: dict[str, TurnIndicatorState] = {
    "left": TurnIndicatorState.LEFT,
    "right": TurnIndicatorState.RIGHT,
}


def shown_as_asked(requested: RequestedIndicator) -> Optional[TurnIndicatorState]:
    """The indicators *requested* shows wherever it is asked for, or
    ``None`` for ``KERB`` and ``OFFSIDE``, which only the map reads
    (:func:`on_map`)."""
    return _SHOWN_AS_ASKED.get(requested)


def on_map(
    requested: RequestedIndicator,
    traffic_side: Callable[[], Optional[str]],
) -> TurnIndicatorState:
    """The indicators *requested* shows where opposite traffic keeps to the
    side *traffic_side* returns, asked only for ``KERB`` and ``OFFSIDE``
    (:meth:`~autoware_carla_scenario.traffic_side.SideByTraffic.on_map`;
    docs/logical_scenarios.md, "Sides named by the traffic").

    Raises:
        ValueError: *requested* is named by the traffic and *traffic_side*
            returns ``None``.
    """
    shown = _SHOWN_AS_ASKED.get(requested)
    if shown is not None:
        return shown
    side = _BY_TRAFFIC[requested].on_map(
        traffic_side, f"turn indicator state {requested.name}"
    )
    return _TOWARDS[side]


def _blinker_bits() -> tuple[int, int]:
    """CARLA's ``(LeftBlinker, RightBlinker)`` light bits."""
    import typesafe_carla.carla as carla  # noqa: PLC0415

    return (
        int(carla.VehicleLightState.LeftBlinker),
        int(carla.VehicleLightState.RightBlinker),
    )


def turn_indicator_state(light_state: int) -> TurnIndicatorState:
    """The turn indicators a ``carla.VehicleLightState`` bit set shows."""
    left_bit, right_bit = _blinker_bits()
    left = (light_state & left_bit) != 0
    right = (light_state & right_bit) != 0
    if left and right:
        return TurnIndicatorState.HAZARD
    if left:
        return TurnIndicatorState.LEFT
    if right:
        return TurnIndicatorState.RIGHT
    return TurnIndicatorState.OFF


def with_turn_indicators(light_state: int, state: TurnIndicatorState) -> int:
    """*light_state* with its blinker bits showing *state*, every other bit kept."""
    left_bit, right_bit = _blinker_bits()
    others = light_state & ~(left_bit | right_bit)
    if state == TurnIndicatorState.LEFT:
        return others | left_bit
    if state == TurnIndicatorState.RIGHT:
        return others | right_bit
    if state == TurnIndicatorState.HAZARD:
        return others | left_bit | right_bit
    return others


#: ``autoware_vehicle_msgs/msg/TurnIndicatorsCommand`` values, which
#: ``TurnIndicatorsReport`` shares (it has no NO_COMMAND) and carla-driver-interface's
#: ``TurnIndicator`` too.
AUTOWARE_NO_COMMAND: int = 0
AUTOWARE_DISABLE: int = 1
AUTOWARE_ENABLE_LEFT: int = 2
AUTOWARE_ENABLE_RIGHT: int = 3


def from_autoware_command(command: int) -> Optional[TurnIndicatorState]:
    """The indicators an Autoware ``TurnIndicatorsCommand`` value asks for.

    ``None`` for ``NO_COMMAND``, which leaves the indicators as they are.

    Raises:
        ValueError: If *command* is none of the message's values.
    """
    if command == AUTOWARE_NO_COMMAND:
        return None
    if command == AUTOWARE_DISABLE:
        return TurnIndicatorState.OFF
    if command == AUTOWARE_ENABLE_LEFT:
        return TurnIndicatorState.LEFT
    if command == AUTOWARE_ENABLE_RIGHT:
        return TurnIndicatorState.RIGHT
    raise ValueError(f"{command} is not a TurnIndicatorsCommand value")


def autoware_report(state: TurnIndicatorState) -> int:
    """The ``TurnIndicatorsReport`` value of *state*.

    The report has no hazard: Autoware reports hazard lights on their own
    message, so both indicators lit report as ``DISABLE``, as a vehicle
    interface reports them.
    """
    if state == TurnIndicatorState.LEFT:
        return AUTOWARE_ENABLE_LEFT
    if state == TurnIndicatorState.RIGHT:
        return AUTOWARE_ENABLE_RIGHT
    return AUTOWARE_DISABLE


def is_vehicle(actor: "carla.Actor") -> bool:
    """Whether *actor* is a vehicle, the one kind of actor with turn indicators."""
    return str(actor.type_id).startswith("vehicle.")


def turn_indicators_of(actor: "carla.Actor") -> TurnIndicatorState:
    """The turn indicators vehicle *actor* shows."""
    return turn_indicator_state(int(as_vehicle(actor).get_light_state()))


def set_turn_indicators(actor: "carla.Actor", state: TurnIndicatorState) -> None:
    """Show *state* on vehicle *actor*'s turn indicators, its other lights as they are."""
    vehicle = as_vehicle(actor)
    vehicle.set_light_state(with_turn_indicators(int(vehicle.get_light_state()), state))


def show_autoware_command(actor: "carla.Actor", command: int) -> bool:
    """Light vehicle *actor*'s indicators as an Autoware ``TurnIndicatorsCommand`` asks.

    ``NO_COMMAND``, or the indicators already shown, changes nothing; only the
    blinker bits are set.  Returns whether the indicators changed.

    Raises:
        ValueError: If *command* is none of the message's values.
    """
    state = from_autoware_command(command)
    if state is None:
        return False
    wanted: TurnIndicatorState = state
    if turn_indicators_of(actor) == wanted:
        return False
    set_turn_indicators(actor, wanted)
    return True
