"""Traffic light lookups in an OpenDRIVE road network.

Pure XML reading: the caller supplies the ``OpenDriveNetwork``.  Reaching
:class:`~..coordinate.map_manager.MapManager` for it instead would put this
module on top of ``coordinate``, which is the package that owns the singleton
and the CARLA conversions -- and ``coordinate`` imports this one.

:mod:`..coordinate.traffic_light` wraps these for the ambient run, where the
network is the singleton's.
"""

from __future__ import annotations

import functools
import operator
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Optional, Union

from ..enum_settings import enum_setting
from ..value_text import shown

if TYPE_CHECKING:
    import typesafe_carla.carla as carla
    from ..maps.road_network import OpenDriveNetwork


#: The ``code`` of the ``<userData>`` of a ``<signal>`` whose ``value`` is a
#: Lanelet2 traffic light regulatory element the signal shows, as
#: :mod:`~..maps.derived_opendrive` writes them: one for each element.
LANELET2_ELEMENT_CODE = "lanelet2_regulatory_element"


def traffic_light_state_name(state: Union[carla.TrafficLightState, int]) -> str:
    """Return the member name ("Red", "Green", ...) of a traffic light state.

    typesafe_carla's ``TrafficLight.get_state()`` and ``.state`` give a plain
    int, whose ``str()`` is its value ("2"), so the name is looked up from the
    value; an enum member (``carla.TrafficLightState.Green``) works too.
    Anything else is ``"Unknown"``.
    """
    import typesafe_carla.carla as carla  # noqa: PLC0415 -- this helper is CARLA-side by definition

    try:
        value = int(state)
    except TypeError:
        return "Unknown"
    except ValueError:
        return "Unknown"
    # The member of that value, by name: ``TrafficLightState(value).name``
    # without calling the enumeration.
    for name, member in carla.TrafficLightState.names.items():
        if int(member) == value:
            return name
    return "Unknown"


def traffic_light_state_setting(key: str, value: Any) -> carla.TrafficLightState:
    """*value* of the parameter *key* as a :class:`carla.TrafficLightState`:
    a member, a member's name in any case (``"Green"``, ``"GREEN"``), or a
    member's value as the plain int typesafe_carla's ``get_state()`` gives.

    A name compared unequal to every state, so a condition on it never fired,
    and an action passed it to ``set_state`` mid-run, which raised (#3791).

    Raises:
        ValueError: naming *key*, for anything else (a boolean, an int that
            is no state's value, an unknown name).
    """
    import typesafe_carla.carla as carla  # noqa: PLC0415 -- this helper is CARLA-side by definition

    kind = carla.TrafficLightState
    if isinstance(value, kind):
        return value
    if not isinstance(value, (bool, str)):
        try:
            # get_state()'s plain int, or a numpy integer.
            index = operator.index(value)
        except TypeError:
            pass
        else:
            for member in kind.names.values():
                if int(member) == index:
                    return member
    try:
        # A name in any case is that member.
        return enum_setting(key, kind, value)
    except ValueError:
        names = ", ".join(kind.names)
        raise ValueError(
            f"{key} must be one of TrafficLightState's members ({names}), a "
            f"member's name or its int value, not {shown(value)}"
        ) from None


def lanelet2_traffic_light_id_to_opendrive_controller_id(
    road_network: "OpenDriveNetwork",
    lanelet2_tl_id: int,
) -> Optional[int]:
    """Return the OpenDRIVE controller ID for a Lanelet2 traffic light ID.

    The mapping is derived from the ``<controller name="Controller_TL_{lanelet2_id}">``
    naming convention used during Lanelet2-to-OpenDRIVE conversion.

    Args:
        road_network: The loaded OpenDRIVE road network to read.
        lanelet2_tl_id: Lanelet2 regulatory element ID of the traffic light.

    Returns:
        OpenDRIVE controller ID, or ``None`` if no matching controller is found.
    """
    root = road_network.root
    expected_name = f"Controller_TL_{lanelet2_tl_id}"

    for ctrl_elem in root.iter("controller"):
        if ctrl_elem.get("name") == expected_name:
            return int(ctrl_elem.get("id"))
    return None


def get_signal_ids_for_controller(
    road_network: "OpenDriveNetwork", controller_id: int
) -> list[str]:
    """Return the signal IDs controlled by an OpenDRIVE controller.

    Parses ``<control signalId="...">`` children of the ``<controller>``
    element whose ``id`` matches *controller_id*.

    Args:
        road_network: The loaded OpenDRIVE road network to read.
        controller_id: The OpenDRIVE controller ID to look up.
    """
    root = road_network.root
    for ctrl_elem in root.iter("controller"):
        if ctrl_elem.get("id") == str(controller_id):
            signal_ids: list[str] = []
            for c in ctrl_elem.iter("control"):
                signal_id = c.get("signalId")
                if signal_id is not None:
                    signal_ids.append(signal_id)
            return signal_ids
    return []


@functools.lru_cache(maxsize=2)
def _signals_of_elements(
    road_network: "OpenDriveNetwork",
) -> Mapping[int, tuple[str, ...]]:
    """The signals that name each Lanelet2 regulatory element
    (:data:`LANELET2_ELEMENT_CODE`), read once for a network: a condition asks at
    every tick."""
    found: dict[int, list[str]] = {}
    for data in road_network.root.iterfind(".//signal/userData"):
        if data.get("code") != LANELET2_ELEMENT_CODE:
            continue
        signal = data.getparent()
        element, signal_id = data.get("value"), signal.get("id")
        if element is not None and signal_id is not None:
            found.setdefault(int(element), []).append(signal_id)
    return {element: tuple(signals) for element, signals in found.items()}


def signals_of_lanelet2_element(
    road_network: "OpenDriveNetwork", lanelet2_tl_id: int
) -> Optional[tuple[str, ...]]:
    """The OpenDRIVE signals that show a Lanelet2 traffic light regulatory
    element, as the road network itself says.

    By the controller named after the element (``Controller_TL_{id}``), or by the
    signals that name it (:data:`LANELET2_ELEMENT_CODE`), as those of a map
    converted from a Lanelet2-only one do.

    Returns:
        The signal ids.  Empty when the network names elements on its signals
        and this is none of them (a crosswalk's light, which such a map does not
        have); ``None`` when the network says nothing about elements, so a
        caller may look for the light another way.
    """
    controller = lanelet2_traffic_light_id_to_opendrive_controller_id(
        road_network, lanelet2_tl_id
    )
    if controller is not None:
        return tuple(get_signal_ids_for_controller(road_network, controller))
    signals = _signals_of_elements(road_network)
    return signals.get(lanelet2_tl_id, ()) if signals else None
