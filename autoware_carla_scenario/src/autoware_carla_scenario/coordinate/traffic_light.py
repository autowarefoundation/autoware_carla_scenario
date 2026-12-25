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

from typing import TYPE_CHECKING, Optional, Tuple, Union

from ..utils.traffic_light import (
    get_signal_ids_for_controller as _signal_ids_of,
    lanelet2_traffic_light_id_to_opendrive_controller_id as _controller_id_of,
    signals_of_lanelet2_element,
)
from ..utils.light_lanes import lights_of_element
from .map_manager import MapManager
from .poses import CarlaWorldPose, Lanelet2Pose, OpenDrivePose
from .transform import to_carla_location

if TYPE_CHECKING:
    import lanelet2
    import typesafe_carla.carla as carla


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


def _named_signals(lanelet2_tl_id: int) -> Optional[Tuple[str, ...]]:
    """:func:`~..utils.traffic_light.signals_of_lanelet2_element` of the road
    network the run loaded; ``None`` when none is."""
    try:
        network = MapManager.get_instance().road_network
    except RuntimeError:
        return None
    return signals_of_lanelet2_element(network, lanelet2_tl_id)


def find_traffic_lights_for_lanelet2_id(
    world: "carla.World", lanelet2_tl_id: int
) -> "list[carla.Actor]":
    """Return the CARLA traffic lights a Lanelet2 regulatory element names.

    The Lanelet2 id resolves to the OpenDRIVE signals that show it: those of
    the controller named after it, or those that name it, on a map converted
    from a Lanelet2-only one
    (:func:`~..utils.traffic_light.signals_of_lanelet2_element`).  On a map
    that says neither (a roadgen map, #659 and #901; a carla-ue5-maps map) it is found by its
    lanes instead (:func:`~..utils.light_lanes.lights_of_element`), as a
    run's T4Scene finds it.  This is the one resolution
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
    controller_id = lanelet2_traffic_light_id_to_opendrive_controller_id(lanelet2_tl_id)
    if controller_id is not None:
        controller: int = controller_id
        signal_ids = set(get_signal_ids_for_controller(controller))
    else:
        loaded = _loaded_map()
        if loaded is None:
            return []
        named = _named_signals(lanelet2_tl_id)
        if named is None:
            lanelet_map, offset = loaded
            return lights_of_element(world, lanelet_map, offset, lanelet2_tl_id)
        signal_ids = set(named)
    if not signal_ids:
        return []
    return [
        actor
        for actor in world.get_actors().filter("traffic.traffic_light*")
        if actor.get_opendrive_id() in signal_ids
    ]
