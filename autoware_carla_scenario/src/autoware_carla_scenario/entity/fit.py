"""The vehicle blueprint nearest a size, chosen on the server the run is on.

An entity with ``vehicle_type: auto`` and a ``size`` (a recorded box, say) is
played by the vehicle of the running CARLA whose bounding box is nearest that
size (:func:`fitted_vehicle`).  A blueprint's box is not among its attributes
and an actor cannot be scaled, so each candidate is spawned once, out of
sight, to read its box, then destroyed after one tick; the boxes are kept
for the world (:func:`vehicle_sizes`).  The choice is made against whatever the server
has -- its version, its assets -- rather than a table written for one.

Candidates are the blueprints whose ``base_type`` is a car, a van, a truck
or a bus (no bicycles or motorcycles), less the emergency vehicles
(:func:`~autoware_carla_scenario.utils.vehicles.is_emergency_vehicle_type`:
their ``special_type``, or their id on CARLA 0.10, which gives them none).
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Optional

from ..utils.vehicles import is_emergency_vehicle_type

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

__all__ = [
    "FIT_BASE_TYPES",
    "FIT_EXCLUDED",
    "blueprint_sizes",
    "fitted_vehicle",
    "vehicle_sizes",
]

logger = logging.getLogger(__name__)

#: The blueprints' ``base_type`` a fitted vehicle may have.
FIT_BASE_TYPES = ("car", "van", "truck", "bus")
#: The emergency vehicles' blueprint ids, as glob patterns: the words of
#: :data:`~autoware_carla_scenario.utils.vehicles.EMERGENCY_BLUEPRINT_WORDS`
#: (a test keeps the two in step).  Which vehicles are never chosen is
#: decided by ``is_emergency_vehicle_type`` over those words and the
#: ``special_type``; this is their glob spelling, for callers that match ids.
FIT_EXCLUDED = ("*firetruck*", "*ambulance*", "*cop*", "*police*")
#: Where a candidate is spawned to read its box: far below any map.
_OUT_OF_SIGHT = (0.0, 0.0, -2000.0)

#: The boxes read, by the world's id: ``{blueprint: (length, width)}``.
_SIZES: dict[int, dict[str, tuple[float, float]]] = {}
#: The boxes :func:`blueprint_sizes` read, by the world's id, any blueprint.
_READ: dict[int, dict[str, tuple[float, float]]] = {}


def _candidate(blueprint: carla.ActorBlueprint) -> bool:
    special_type = ""
    if blueprint.has_attribute("special_type"):
        special_type = blueprint.get_attribute("special_type").as_str()
    if is_emergency_vehicle_type(str(blueprint.id), special_type):
        return False
    if not blueprint.has_attribute("base_type"):
        return True  # an older server: no base type to go by
    return blueprint.get_attribute("base_type").as_str() in FIT_BASE_TYPES


def vehicle_sizes(world: carla.World) -> dict[str, tuple[float, float]]:
    """``{blueprint: (length, width)}`` (m) of every candidate vehicle of
    *world*, read once per world by spawning each out of sight.

    Every candidate is spawned and its box read, then the world is ticked
    once and every probe destroyed: CARLA's client does not know an actor
    that has not been ticked since it was spawned, and ``destroy()`` does
    nothing to it (``placement._destroy_probes``, #231).  A probe left in the
    world is a vehicle the TrafficManager is later given, and the next
    synchronous tick never returns (#940).  The probes carry
    :data:`~autoware_carla_scenario.constants.BUMPER_PROBE_ROLE_NAME`, which
    the vehicle-ahead measures skip, as they skip a vehicle that far below
    the ego.  In synchronous mode the tick is this client's: call this where
    the caller owns the ticking, as a scenario's ``setup()`` does.

    Raises:
        RuntimeError: When a probe cannot be destroyed even after the tick.
    """
    key = int(world.id)
    known = _SIZES.get(key)
    if known is not None:
        return known
    import typesafe_carla.carla as carla  # noqa: PLC0415

    from ..constants import BUMPER_PROBE_ROLE_NAME  # noqa: PLC0415
    from ..placement import _destroy_probes  # noqa: PLC0415

    sizes: dict[str, tuple[float, float]] = {}
    probes: list[carla.Actor] = []
    x, y, z = _OUT_OF_SIGHT
    try:
        for n, blueprint in enumerate(
            world.get_blueprint_library().filter("vehicle.*")
        ):
            if not _candidate(blueprint):
                continue
            if blueprint.has_attribute("role_name"):
                blueprint.set_attribute("role_name", BUMPER_PROBE_ROLE_NAME)
            spot = carla.Transform(carla.Location(x=x + 20.0 * n, y=y, z=z))
            actor = world.try_spawn_actor(blueprint, spot)
            if actor is None:
                logger.warning(
                    "vehicle sizes: could not spawn %s to read its box", blueprint.id
                )
                continue
            probe: carla.Actor = actor
            probes.append(probe)
            extent = probe.bounding_box.extent
            sizes[blueprint.id] = (2.0 * float(extent.x), 2.0 * float(extent.y))
    except Exception:
        # The error being raised is the one to report; the probes spawned so
        # far are destroyed as far as they can be.
        try:
            _destroy_probes(world, probes, "vehicle_sizes()")
        except Exception:
            pass
        raise
    # Kept before the probes go: a probe left behind fails this setup, and
    # the next one does not spawn them all again.
    _SIZES[key] = sizes
    logger.info("vehicle sizes: read the boxes of %d vehicles", len(sizes))
    _destroy_probes(world, probes, "vehicle_sizes()")
    return sizes


def blueprint_sizes(
    world: carla.World, blueprint_ids: "list[str]"
) -> dict[str, tuple[float, float]]:
    """``{blueprint: (length, width)}`` (m) of each of *blueprint_ids* (a
    vehicle's or a walker's), read as :func:`vehicle_sizes` reads them: each
    spawned out of sight, the world ticked once and each destroyed.  Kept
    for the world, so a blueprint is read once; one *world* does not have,
    or that cannot be spawned, is left out (said).

    For an entity declared but not spawned yet (``spawn.hidden``), whose
    place is cleared for its box when a spawn brings it in mid-run, where
    the world can no longer be ticked to read one.  Ticks *world* when there
    is anything to read: call this where the caller owns the ticking, as a
    scenario's ``setup()`` does.

    Raises:
        RuntimeError: When a probe cannot be destroyed even after the tick.
    """
    key = int(world.id)
    known = _READ.setdefault(key, {})
    measured = _SIZES.get(key, {})
    for name in blueprint_ids:
        if name not in known and name in measured:
            known[name] = measured[name]
    wanted = sorted({name for name in blueprint_ids if name not in known})
    if len(wanted) == 0:
        return {name: known[name] for name in blueprint_ids if name in known}
    import typesafe_carla.carla as carla  # noqa: PLC0415

    from ..constants import BUMPER_PROBE_ROLE_NAME  # noqa: PLC0415
    from ..placement import _destroy_probes  # noqa: PLC0415

    library = world.get_blueprint_library()
    probes: list[carla.Actor] = []
    x, y, z = _OUT_OF_SIGHT
    try:
        for n, name in enumerate(wanted):
            try:
                blueprint = library.find(name)
            except (IndexError, RuntimeError):
                logger.warning("blueprint sizes: this server has no %s", name)
                continue
            if blueprint.has_attribute("role_name"):
                blueprint.set_attribute("role_name", BUMPER_PROBE_ROLE_NAME)
            # Clear of vehicle_sizes()'s row, should both run on one tick.
            spot = carla.Transform(carla.Location(x=x + 20.0 * n, y=y + 50.0, z=z))
            actor = world.try_spawn_actor(blueprint, spot)
            if actor is None:
                logger.warning(
                    "blueprint sizes: could not spawn %s to read its box", name
                )
                continue
            probe: carla.Actor = actor
            probes.append(probe)
            extent = probe.bounding_box.extent
            known[name] = (2.0 * float(extent.x), 2.0 * float(extent.y))
    except Exception:
        try:
            _destroy_probes(world, probes, "blueprint_sizes()")
        except Exception:
            pass
        raise
    _destroy_probes(world, probes, "blueprint_sizes()")
    return {name: known[name] for name in blueprint_ids if name in known}


def fitted_vehicle(world: carla.World, length: float, width: float) -> Optional[str]:
    """The candidate vehicle of *world* whose box is nearest *length* x
    *width* (m): the least sum of the squared relative differences of the
    two.  ``None`` when *world* has none, or the size is not one: a length
    and a width each finite and above 0 (a NaN would make every gap NaN, and
    ``min`` pick the first vehicle, #2761)."""
    if not (math.isfinite(length) and length > 0.0):
        return None
    if not (math.isfinite(width) and width > 0.0):
        return None
    sizes = vehicle_sizes(world)
    if len(sizes) == 0:
        return None

    def gap(name: str) -> float:
        size_l, size_w = sizes[name]
        return ((size_l - length) / length) ** 2 + ((size_w - width) / width) ** 2

    return min(sorted(sizes), key=gap)
