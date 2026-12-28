"""Traffic light lookups in an OpenDRIVE road network.

Pure XML reading: the caller supplies the ``OpenDriveNetwork``.  Reaching
:class:`~..coordinate.map_manager.MapManager` for it instead would put this
module on top of ``coordinate``, which is the package that owns the singleton
and the CARLA conversions -- and ``coordinate`` imports this one.

:mod:`..coordinate.traffic_light` wraps these for the ambient run, where the
network is the singleton's.
"""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING, Any, Optional, Union

from ..enum_settings import enum_setting
from ..value_text import shown

if TYPE_CHECKING:
    from collections.abc import Mapping

    import typesafe_carla.carla as carla
    from ..maps.road_network import OpenDriveNetwork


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


#: The name an OpenDRIVE controller named after a Lanelet2 traffic light
#: regulatory element starts with, the element's id following it
#: (:func:`lanelet2_traffic_light_id_to_opendrive_controller_id`).
ELEMENT_CONTROLLER_PREFIX = "Controller_TL_"


def signal_elements(road_network: "OpenDriveNetwork") -> dict[str, frozenset[str]]:
    """The elements whose controllers control each signal of *road_network*.

    Each signal a ``<control signalId>`` of a ``Controller_TL_{id}``
    controller names, with the ``{id}`` of every such controller that names
    it, as the name writes it. A signal that no such controller names is left
    out, and so is every signal of a map that has none (a roadgen map).
    """
    elements: dict[str, set[str]] = {}
    for ctrl_elem in road_network.root.iter("controller"):
        name = ctrl_elem.get("name") or ""
        if not name.startswith(ELEMENT_CONTROLLER_PREFIX):
            continue
        element = name[len(ELEMENT_CONTROLLER_PREFIX) :]
        for c in ctrl_elem.iter("control"):
            signal_id = c.get("signalId")
            if signal_id is not None:
                elements.setdefault(signal_id, set()).add(element)
    return {signal_id: frozenset(ids) for signal_id, ids in elements.items()}


def owned_by_another_element(
    elements: "Mapping[str, frozenset[str]]",
    signal_id: object,
    lanelet2_tl_id: int,
) -> bool:
    """Whether the signal *signal_id* belongs to another element than
    *lanelet2_tl_id*: some controller named after an element controls it
    (*elements*, :func:`signal_elements`), and the one named after
    *lanelet2_tl_id* does not.

    The lane match leaves such a light out. It looks for an element's lights
    by the lanes they stop, and on a map with controllers it is the fallback
    for an element with no controller of its own. Without this rule, an
    element on a lane before another element's junction would take that
    junction's lights (#4346). A signal that no controller names, or one
    that the element's own controller names, stays eligible.
    """
    named = elements.get(str(signal_id), frozenset())
    return bool(named) and str(lanelet2_tl_id) not in named
