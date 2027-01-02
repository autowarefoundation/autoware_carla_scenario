"""Which traffic light regulatory elements each CARLA light shows: one table a map.

A CARLA light is an OpenDRIVE signal (``TrafficLight.get_opendrive_id()``);
a scenario names a light by a Lanelet2 traffic light regulatory element.  The
table binds the two once a map, by what is known of it, best first:

1. roadgen's trace, where roadgen wrote one map from the other
   (:func:`~..maps.trace.map_trace`): a signal is the traffic light linestring
   it became, and shows the elements that refer to that linestring;
2. the ``Controller_TL_<id>`` controllers of an OpenDRIVE converted with that
   convention: element ``<id>`` shows the signals its controller controls
   (:func:`~.traffic_light.signal_elements`);
3. the lanes (:func:`~.light_lanes.elements_ahead`): a light shows the first
   elements on or ahead of the lanelets it stops -- never an element the
   trace gives the light not to, nor one another element's controller
   controls it for (#4346).

:meth:`LightBinding.signals_of` answers by the first two, and
:meth:`LightBinding.lane_elements` by the third; every reader of lights
(:func:`~..coordinate.traffic_light.find_traffic_lights_for_lanelet2_id`,
a run's T4Scene) asks both the same way, so a light one of them sets is the
light the others read.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
import numpy.typing as npt

from . import light_lanes as _light_lanes
from .light_lanes import LightLanes, elements_ahead, signal_stops
from .traffic_light import (
    ELEMENT_CONTROLLER_PREFIX,
    get_signal_ids_for_controller,
    lanelet2_traffic_light_id_to_opendrive_controller_id,
    owned_by_another_element,
    signal_elements,
)

if TYPE_CHECKING:
    import lanelet2

    from ..maps.road_network import OpenDriveNetwork

__all__ = ["LightBinding", "light_binding", "traced_elements"]


def _traffic_light_elements(
    lanelet_map: lanelet2.core.LaneletMap,
) -> tuple[frozenset[int], dict[int, set[int]]]:
    """The traffic light regulatory elements of *lanelet_map*, and the ones
    that refer to each traffic light linestring."""
    elements: set[int] = set()
    by_linestring: dict[int, set[int]] = {}
    for element in lanelet_map.regulatoryElementLayer:
        if (
            "subtype" not in element.attributes
            or element.attributes["subtype"] != "traffic_light"
        ):
            continue
        elements.add(int(element.id))
        for light in element.trafficLights:
            by_linestring.setdefault(int(light.id), set()).add(int(element.id))
    return frozenset(elements), by_linestring


def traced_elements(
    trace: Any,
    lanelet_map: lanelet2.core.LaneletMap,
    signal_ids: Iterable[str],
) -> dict[str, frozenset[int]]:
    """The traffic light regulatory elements of *lanelet_map* each of
    *signal_ids* shows by the roadgen *trace* (a ``roadgen.Trace``): those
    referring to the linestring the signal became, and an element the signal
    itself became.  A signal the trace has nothing for is left out; one it
    has only other things for (a sign's) is there with no elements.  Only
    what the signal itself became counts, never a neighbour's (``via``)."""
    lights, by_linestring = _traffic_light_elements(lanelet_map)
    traced: dict[str, frozenset[int]] = {}
    for signal_id in signal_ids:
        try:
            answers = trace.translate("opendrive", f"signal:{signal_id}", to="lanelet2")
        except ValueError:  # an id roadgen cannot read
            continue
        found: set[int] = set()
        known = False
        for answer in answers:
            if answer.get("via") is not None:
                continue
            kind, _, number = str(answer["ref"]).partition(":")
            if not number.lstrip("-").isdigit():
                continue
            known = True
            if kind == "linestring":
                found |= by_linestring.get(int(number), set())
            elif kind == "regulatory_element" and int(number) in lights:
                found.add(int(number))
        if known:
            traced[str(signal_id)] = frozenset(found)
    return traced


def _by_element(traced: Mapping[str, frozenset[int]]) -> dict[int, tuple[str, ...]]:
    found: dict[int, list[str]] = {}
    for signal_id, elements in traced.items():
        for element in sorted(elements):
            found.setdefault(element, []).append(signal_id)
    return {element: tuple(signals) for element, signals in found.items()}


@dataclass(frozen=True)
class LightBinding:
    """The lights each traffic light regulatory element of a Lanelet2 map
    shows (the module docstring).  Signals by their OpenDRIVE id, as text."""

    lanes: LightLanes
    #: Each signal the trace knows, with the elements it shows by it.
    traced: Mapping[str, frozenset[int]] = field(default_factory=dict)
    #: Each element a ``Controller_TL_<id>`` controller is named after, with
    #: the signals it controls.
    named: Mapping[int, tuple[str, ...]] = field(default_factory=dict)
    #: Each signal a named controller controls, with the elements (as the
    #: names write them) whose controllers do.
    owners: Mapping[str, frozenset[str]] = field(default_factory=dict)
    #: Where each OpenDRIVE signal stops its lanes, CARLA's frame
    #: (:func:`~.light_lanes.signal_stops`): a light is matched by these
    #: before its stop waypoints.
    stops: Mapping[str, tuple[tuple[float, float, float], ...]] = field(
        default_factory=dict
    )
    #: The elements :attr:`traced` gives signals to, each with them.
    by_trace: Mapping[int, tuple[str, ...]] = field(default_factory=dict)

    def signals_of(self, element: int) -> Optional[tuple[str, ...]]:
        """The signals *element* shows by the trace, else by its controller;
        ``None`` when neither binds it (the lanes then may,
        :meth:`lane_elements`)."""
        if element in self.by_trace:
            return self.by_trace[element]
        return self.named.get(element)

    def eligible(self, signal_id: object, element: int) -> bool:
        """Whether the lanes may give the light *signal_id* to *element*: not
        when the trace gives the light to other elements, nor when another
        element's controller controls it (#4346)."""
        traced = self.traced.get(str(signal_id))
        if traced is not None:
            return element in traced
        return not owned_by_another_element(self.owners, signal_id, element)

    def lane_elements(
        self, signal_id: object, point: npt.NDArray[np.float64]
    ) -> list[int]:
        """The elements the light *signal_id* that stops the map-frame
        *point* shows by the lanes (:func:`~.light_lanes.elements_ahead`),
        less those it may not (:meth:`eligible`; all, for a light with no
        signal id).  Nearest first."""
        return [
            element
            for element in elements_ahead(self.lanes, point)
            if signal_id is None or self.eligible(signal_id, element)
        ]


def light_binding(
    lanelet_map: lanelet2.core.LaneletMap,
    network: Optional[OpenDriveNetwork] = None,
    trace: Optional[Any] = None,
    lanes: Optional[LightLanes] = None,
) -> LightBinding:
    """The :class:`LightBinding` of *lanelet_map*: by the roadgen *trace*
    (:func:`~..maps.trace.map_trace`), the controllers and the signals of the
    OpenDRIVE *network*, where given.  *lanes* are the map's, when already
    read (:func:`~.light_lanes.light_lanes`); else read once a map."""
    if lanes is None:
        # Looked up when called: the lanes of the run's map are read once.
        lanes = _light_lanes._lanes_of(lanelet_map)
    if network is None:
        return LightBinding(lanes)
    named: dict[int, tuple[str, ...]] = {}
    # Every element a controller is named after, as the names write it: an
    # element need not govern a lanelet to be set.
    for controller in network.root.iter("controller"):
        name = controller.get("name") or ""
        number = name[len(ELEMENT_CONTROLLER_PREFIX) :]
        if not name.startswith(ELEMENT_CONTROLLER_PREFIX) or not number.isdigit():
            continue
        element = int(number)
        if str(element) != number or element in named:
            continue
        found = lanelet2_traffic_light_id_to_opendrive_controller_id(network, element)
        if found is not None:
            named[element] = tuple(get_signal_ids_for_controller(network, found))
    traced: dict[str, frozenset[int]] = {}
    if trace is not None:
        traced = traced_elements(
            trace,
            lanelet_map,
            (str(signal.get("id")) for signal in network.root.iter("signal")),
        )
    return LightBinding(
        lanes,
        traced,
        named,
        signal_elements(network),
        signal_stops(network),
        _by_element(traced),
    )
