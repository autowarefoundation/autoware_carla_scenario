"""Traffic lights, placed and looked up in the ambient run.

Two things live here that :mod:`..utils.traffic_light` cannot hold.

``find_nearest_traffic_light`` converts whatever pose it is given into a CARLA
location, which is this package's job; it was in ``utils`` only by accident of
naming, and dragged the whole of ``coordinate`` up behind it.

The rest supply the road network a run happens to have loaded, because
:class:`MapManager` is this package's singleton. The reading itself stays in
``utils``, where it needs nothing but an XML root.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional, Tuple, Union

from ..utils.traffic_light import (
    get_signal_ids_for_controller as _signal_ids_of,
    lanelet2_traffic_light_id_to_opendrive_controller_id as _controller_id_of,
)
from ..utils.light_binding import LightBinding, light_binding
from ..utils.light_lanes import lights_of_element
from .map_manager import MapManager
from .poses import CarlaWorldPose, Lanelet2Pose, OpenDrivePose
from .transform import to_carla_location

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from pathlib import Path

    import lanelet2
    import typesafe_carla.carla as carla

    from ..maps.road_network import OpenDriveNetwork


def find_nearest_traffic_light(
    world: "carla.World",
    location: Union[Lanelet2Pose, OpenDrivePose, CarlaWorldPose, "carla.Location"],
    max_distance: float = 150.0,
) -> Tuple[Optional["carla.Actor"], float]:
    """Return the nearest traffic light to *location* within *max_distance*.

    All ``traffic.traffic_light`` actors are retrieved from *world*
    automatically.

    Args:
        world: The CARLA world instance used to enumerate traffic lights.
        location: The reference position to measure distances from.
            Accepts any pose type (``Lanelet2Pose``, ``OpenDrivePose``,
            ``CarlaWorldPose``) or a raw ``carla.Location``.
        max_distance: Maximum search radius in metres.  Traffic lights
            farther than this are ignored.

    Returns:
        A ``(traffic_light, distance)`` tuple, the light being the
        ``carla.Actor`` ``world.get_actors()`` lists (its
        ``as_traffic_light()`` is the ``carla.TrafficLight``).  If no traffic
        light is found within *max_distance*, returns ``(None, float('inf'))``.
    """
    loc = to_carla_location(location)
    nearest: Optional["carla.Actor"] = None
    nearest_dist = float("inf")

    for actor in world.get_actors():
        if not actor.type_id.startswith("traffic.traffic_light"):
            continue
        dist: float = actor.get_transform().location.distance(loc)
        if dist < nearest_dist and dist < max_distance:
            nearest = actor
            nearest_dist = dist

    return nearest, nearest_dist


def lanelet2_traffic_light_id_to_opendrive_controller_id(
    lanelet2_tl_id: int,
) -> Optional[int]:
    """Return the OpenDRIVE controller ID for a Lanelet2 traffic light ID.

    Reads the road network :class:`MapManager` has loaded.  Pass one explicitly
    to :func:`..utils.traffic_light.lanelet2_traffic_light_id_to_opendrive_controller_id`
    to avoid requiring the singleton.
    """
    return _controller_id_of(MapManager.get_instance().road_network, lanelet2_tl_id)


def get_signal_ids_for_controller(controller_id: int) -> list[str]:
    """Return the signal IDs controlled by an OpenDRIVE controller.

    Reads the road network :class:`MapManager` has loaded.
    """
    return _signal_ids_of(MapManager.get_instance().road_network, controller_id)


def _loaded_map() -> "Optional[tuple[lanelet2.core.LaneletMap, tuple[float, float]]]":
    """The Lanelet2 map the run loaded, and its offset from CARLA's frame;
    ``None`` when none is loaded."""
    try:
        manager = MapManager.get_instance()
        lanelet_map = manager.lanelet_map
        offset = manager.mgrs_offset
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
        return None
    if lanelet_map is None:
        return None
    return lanelet_map, (float(offset[0]), float(offset[1]))


def _road_network() -> "Optional[OpenDriveNetwork]":
    """The OpenDRIVE road network the run loaded; ``None`` when none is."""
    try:
        return MapManager.get_instance().road_network
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
        return None


#: The light binding of the run's maps (:func:`light_binding_of`), with the
#: Lanelet2 map and road network it was read from (compared with ``is``: a
#: scenario queue loads the maps again at each start).
_BINDING: "Optional[tuple[lanelet2.core.LaneletMap, Optional[OpenDriveNetwork], LightBinding]]" = None


def light_binding_of(
    lanelet_map: "lanelet2.core.LaneletMap",
    network: "Optional[OpenDriveNetwork]",
    paths: "Optional[tuple[Path, Path]]" = None,
) -> LightBinding:
    """The :class:`~..utils.light_binding.LightBinding` of the run's maps, read
    once: by roadgen's trace between the Lanelet2 map and the OpenDRIVE at
    *paths* (``(lanelet2_path, xodr_path)``, :func:`~..maps.trace.map_trace`),
    the OpenDRIVE *network*'s controllers and its signals' lanes."""
    global _BINDING

    kept = _BINDING
    if kept is not None and kept[0] is lanelet_map and kept[1] is network:
        return kept[2]
    trace = None
    if network is not None and paths is not None:
        from ..maps.trace import map_trace  # noqa: PLC0415

        trace = map_trace(*paths)
    binding = light_binding(lanelet_map, network, trace)
    if trace is not None:
        logger.info(
            "Traffic lights bound to %d regulatory elements by roadgen's trace",
            len(binding.by_trace),
        )
    _BINDING = (lanelet_map, network, binding)
    return binding


def _map_paths() -> "Optional[tuple[Path, Path]]":
    """The Lanelet2 and OpenDRIVE files the run loaded; ``None`` when not known."""
    try:
        manager = MapManager.get_instance()
        return manager.lanelet2_path, manager.xodr_path
    except (AttributeError, RuntimeError):
        return None


def find_traffic_lights_for_lanelet2_id(
    world: "carla.World", lanelet2_tl_id: int
) -> "list[carla.Actor]":
    """Return the CARLA traffic lights a Lanelet2 regulatory element names.

    The lights the element shows by roadgen's trace, where roadgen wrote one
    of the run's maps from the other, else by the OpenDRIVE controller named
    after it (``Controller_TL_{id}``) and the signal ids it drives
    (:meth:`~..utils.light_binding.LightBinding.signals_of`).  A light
    neither binds (a carla-ue5-maps map; a few elements of a map with
    controllers) is found by its lanes instead
    (:func:`~..utils.light_lanes.lights_of_element`), as a run's T4Scene
    finds it -- never a light the trace gives to another element, or whose
    signal another element's controller controls (#4346).  This is the one
    resolution
    :class:`~autoware_carla_scenario.actions.TrafficSignalAction`,
    :class:`~autoware_carla_scenario.conditions.TrafficSignalCondition` and
    the signal controllers all make, so that a light one of them sets is the
    light the others read and drive.

    Args:
        world: The CARLA world.
        lanelet2_tl_id: Lanelet2 regulatory element id.

    Returns:
        The matching light actors, empty when the id resolves to nothing.
    """
    network = _road_network()
    binding: "Optional[LightBinding]" = None
    if network is not None:
        # The trace first, which needs the Lanelet2 map; without a road
        # network there is neither a trace nor a controller to read.
        loaded = _loaded_map()
        if loaded is not None:
            binding = light_binding_of(loaded[0], network, _map_paths())
    signals: "Optional[tuple[str, ...]]" = (
        None if binding is None else binding.by_trace.get(lanelet2_tl_id)
    )
    if signals is None:
        controller_id = lanelet2_traffic_light_id_to_opendrive_controller_id(
            lanelet2_tl_id
        )
        if controller_id is None:
            loaded = _loaded_map()
            if loaded is None:
                return []
            lanelet_map, offset = loaded
            return lights_of_element(
                world, lanelet_map, offset, lanelet2_tl_id, network, binding
            )
        signals = tuple(get_signal_ids_for_controller(controller_id))
    signal_ids = set(signals)
    if not signal_ids:
        return []
    return [
        actor
        for actor in world.get_actors().filter("traffic.traffic_light*")
        if actor.get_opendrive_id() in signal_ids
    ]
