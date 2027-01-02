"""The vehicle blueprint nearest a size, chosen on the server the run is on.

An entity with ``vehicle_type: auto`` and a ``size`` (a recorded box, say) is
played by the vehicle of the running CARLA whose bounding box is nearest that
size (:func:`fitted_vehicle`).  A blueprint's box is not among its attributes
and an actor cannot be scaled, so each candidate is spawned once, out of
sight, to read its box, then destroyed after one tick; the boxes are kept
for the world (:func:`vehicle_sizes`).  The choice is made against whatever the server
has -- its version, its assets -- rather than a table written for one.

A queue tells which server its worlds are on (:func:`use_server`): what
decides the boxes there, its version and the content packs mounted on it.
The boxes are then kept for every world of that server with the same
blueprints, not one world: a queue loads the map again before each case,
and a multirun starts a server per case, but the packs are not mounted or
unmounted while its scenarios run, so a blueprint's box is read once a
process.

Candidates are the blueprints whose ``base_type`` is a car, a van, a truck
or a bus (no bicycles or motorcycles), less the emergency vehicles
(:func:`~autoware_carla_scenario.utils.vehicles.is_emergency_vehicle_type`:
their ``special_type``, or their id on CARLA 0.10, which gives them none).
A motorcycle or a bicycle is chosen among the blueprints of its own
``base_type`` instead (*base_type* of :func:`fitted_vehicle` and
:func:`bounded_vehicle`; :func:`base_type_sizes`).
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any, Callable, Hashable, Optional

from ..utils.vehicles import is_emergency_vehicle_type

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

__all__ = [
    "FIT_BASE_TYPES",
    "FIT_EXCLUDED",
    "base_type_sizes",
    "blueprint_centres",
    "blueprint_sizes",
    "bounded_vehicle",
    "bounded_vehicles",
    "fitted_vehicle",
    "server_key",
    "use_server",
    "vehicle_heights",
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

#: The candidates' boxes, by where they were read (:func:`_scope`):
#: ``{blueprint: (length, width)}``.
_SIZES: dict[Hashable, dict[str, tuple[float, float]]] = {}
#: The boxes of the blueprints of one ``base_type`` (:func:`base_type_sizes`),
#: by where they were read and the base type.
_BASE_TYPE_SIZES: dict[tuple[Hashable, str], dict[str, tuple[float, float]]] = {}
#: Every box read (:func:`vehicle_sizes`, :func:`blueprint_sizes`), by where
#: it was read, any blueprint.
_BOXES: dict[Hashable, dict[str, tuple[float, float]]] = {}
#: Where the centre of every box read is off its actor's origin, ``(x, y)``
#: (m, the actor's own frame: ``bounding_box.location``), as :data:`_BOXES`.
_CENTRES: dict[Hashable, dict[str, tuple[float, float]]] = {}
#: The height (m) of every box read, as :data:`_BOXES`.
_HEIGHTS: dict[Hashable, dict[str, float]] = {}
#: What decides the boxes on the server the worlds are on (:func:`use_server`),
#: or ``None``: then each world's are its own.
_SERVER: Optional[Hashable] = None
#: Where each world's boxes are kept (:func:`_scope`), by the world's id.
_SCOPES: dict[int, Hashable] = {}

#: ``(target, low, high)`` of one dimension, as
#: :class:`~..authoring.models.SizeBounds` holds it.
Dimension = tuple[Optional[float], Optional[float], Optional[float]]


def server_key(client: Any) -> Hashable:
    """What decides the boxes of the vehicles on *client*'s server: its
    version, and each content pack mounted on it -- its name, version, base
    release and path, and the digest of its ``carla-pack.json`` (the
    pack's files' digests) when that is a file on this host.  ``None`` for
    the packs of a server that cannot list them (one that predates them),
    whose blueprints are its build's.

    Raises:
        RuntimeError: If the server cannot be asked its version.
    """
    import hashlib  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    version = str(client.get_server_version())
    try:
        listed = list(client.get_content_packs())
    except Exception:  # noqa: BLE001 -- a server without content packs
        return (version, None)
    packs: list[tuple[str, str, str, str, Optional[str]]] = []
    for info in listed:
        if not getattr(info, "mounted", False):
            continue
        path = str(getattr(info, "path", ""))
        digest: Optional[str] = None
        try:
            manifest = (Path(path) / "carla-pack.json").read_bytes()
        except (OSError, ValueError):  # not on this host, or none
            pass
        else:
            digest = hashlib.sha256(manifest).hexdigest()
        packs.append(
            (
                str(getattr(info, "name", "")),
                str(getattr(info, "version", "")),
                str(getattr(info, "base_release", "")),
                path,
                digest,
            )
        )
    return (version, tuple(sorted(packs, key=repr)))


def use_server(key: Optional[Hashable]) -> None:
    """Keep the boxes read from now on for every world of a server whose
    :func:`server_key` is *key* and whose blueprints are the same, rather
    than for one world; ``None`` goes back to one world's.

    A queue calls it each time it starts its server (with the key), and
    when it stops (``None``).  The boxes read under a key are kept for the
    process: a server started again with the same version and packs has the
    same blueprints, and their boxes are not read again.
    """
    global _SERVER
    _SERVER = key
    _SCOPES.clear()


def _scope(world: carla.World) -> Hashable:
    """Where *world*'s boxes are kept: its id, or with a server in use
    (:func:`use_server`) that server's key and the ids of *world*'s
    blueprints, asked once a world."""
    world_id = int(world.id)
    if _SERVER is None:
        return world_id
    known = _SCOPES.get(world_id)
    if known is None:
        blueprints = tuple(
            sorted(str(blueprint.id) for blueprint in world.get_blueprint_library())
        )
        known = ("server", _SERVER, blueprints)
        _SCOPES[world_id] = known
    return known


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
    *world*, read once per world by spawning each out of sight -- once per
    server, with the server in use (:func:`use_server`).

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
    key = _scope(world)
    known = _SIZES.get(key)
    if known is not None:
        return known
    candidates = [
        blueprint
        for blueprint in world.get_blueprint_library().filter("vehicle.*")
        if _candidate(blueprint)
    ]

    def keep(sizes: dict[str, tuple[float, float]]) -> None:
        _SIZES[key] = sizes
        logger.info("vehicle sizes: read the boxes of %d vehicles", len(sizes))

    return _probe_boxes(world, candidates, 0.0, "vehicle_sizes()", keep)


def base_type_sizes(
    world: carla.World, base_type: str
) -> dict[str, tuple[float, float]]:
    """``{blueprint: (length, width)}`` (m) of every vehicle blueprint of
    *world* whose ``base_type`` is *base_type* (``motorcycle``,
    ``bicycle``; any case), read once per world as :func:`vehicle_sizes`
    reads its candidates' (each spawned out of sight, the world ticked once,
    each destroyed).  Emergency vehicles are none of them.

    Raises:
        RuntimeError: When a probe cannot be destroyed even after the tick.
    """
    key = (_scope(world), base_type.lower())
    known = _BASE_TYPE_SIZES.get(key)
    if known is not None:
        return known
    blueprints = [
        blueprint
        for blueprint in world.get_blueprint_library().filter("vehicle.*")
        if blueprint.has_attribute("base_type")
        and blueprint.get_attribute("base_type").as_str().lower() == key[1]
    ]

    def keep(sizes: dict[str, tuple[float, float]]) -> None:
        _BASE_TYPE_SIZES[key] = sizes
        logger.info("%s sizes: read the boxes of %d", key[1], len(sizes))

    # A row clear of vehicle_sizes()'s and blueprint_sizes()'s.
    return _probe_boxes(world, blueprints, 100.0, "base_type_sizes()", keep)


def _sizes_and_heights(
    world: carla.World, base_type: Optional[str]
) -> tuple[dict[str, tuple[float, float]], dict[str, float]]:
    """The boxes (and their heights) a size is chosen among: the candidate
    vehicles' (:func:`vehicle_sizes`), or with *base_type* the blueprints of
    that base type (:func:`base_type_sizes`)."""
    if base_type is None:
        return vehicle_sizes(world), vehicle_heights(world)
    sizes = base_type_sizes(world, base_type)
    known = _HEIGHTS.get(_scope(world), {})
    return sizes, {name: known[name] for name in sizes if name in known}


def blueprint_sizes(
    world: carla.World, blueprint_ids: list[str]
) -> dict[str, tuple[float, float]]:
    """``{blueprint: (length, width)}`` (m) of each of *blueprint_ids* (a
    vehicle's or a walker's), read as :func:`vehicle_sizes` reads them: each
    spawned out of sight, the world ticked once and each destroyed.  Kept
    as :func:`vehicle_sizes` keeps them, so a blueprint is read once; one
    *world* does not have, or that cannot be spawned, is left out (said).

    For an entity declared but not spawned yet (``spawn.hidden``), whose
    place is cleared for its box when a spawn brings it in mid-run, where
    the world can no longer be ticked to read one.  Ticks *world* when there
    is anything to read: call this where the caller owns the ticking, as a
    scenario's ``setup()`` does.

    Raises:
        RuntimeError: When a probe cannot be destroyed even after the tick.
    """
    known = _BOXES.get(_scope(world), {})
    wanted = sorted({name for name in blueprint_ids if name not in known})
    if len(wanted) > 0:
        library = world.get_blueprint_library()
        blueprints = []
        for name in wanted:
            try:
                blueprints.append(library.find(name))
            except (IndexError, RuntimeError):
                logger.warning("blueprint sizes: this server has no %s", name)
        # A row clear of vehicle_sizes()'s.
        _probe_boxes(world, blueprints, 50.0, "blueprint_sizes()", lambda _: None)
        known = _BOXES.get(_scope(world), {})
    return {name: known[name] for name in blueprint_ids if name in known}


def blueprint_centres(
    world: carla.World, blueprint_ids: list[str]
) -> dict[str, tuple[float, float]]:
    """``{blueprint: (x, y)}`` (m) of each of *blueprint_ids* whose box has
    been read (:func:`blueprint_sizes`, :func:`vehicle_sizes`): where its
    box's centre is off its origin.  Reads nothing itself."""
    known = _CENTRES.get(_scope(world), {})
    return {name: known[name] for name in blueprint_ids if name in known}


def _probe_boxes(
    world: carla.World,
    blueprints: list[carla.ActorBlueprint],
    row_y: float,
    what: str,
    keep: Callable[[dict[str, tuple[float, float]]], None],
) -> dict[str, tuple[float, float]]:
    """``{blueprint: (length, width)}`` of *blueprints*, each spawned out of
    sight in a row at *row_y* to read its box (noted in :data:`_BOXES`),
    handed to *keep* before the world is ticked once and every probe
    destroyed (:func:`vehicle_sizes`); *what* names the caller.

    Raises:
        RuntimeError: When a probe cannot be destroyed even after the tick.
    """
    import typesafe_carla.carla as carla  # noqa: PLC0415

    from ..constants import BUMPER_PROBE_ROLE_NAME  # noqa: PLC0415
    from ..placement import _destroy_probes  # noqa: PLC0415

    sizes: dict[str, tuple[float, float]] = {}
    centres: dict[str, tuple[float, float]] = {}
    heights: dict[str, float] = {}
    probes: list[carla.Actor] = []
    x, y, z = _OUT_OF_SIGHT
    try:
        for n, blueprint in enumerate(blueprints):
            if blueprint.has_attribute("role_name"):
                blueprint.set_attribute("role_name", BUMPER_PROBE_ROLE_NAME)
            spot = carla.Transform(carla.Location(x=x + 20.0 * n, y=y + row_y, z=z))
            actor = world.try_spawn_actor(blueprint, spot)
            if actor is None:
                logger.warning(
                    "%s: could not spawn %s to read its box", what, blueprint.id
                )
                continue
            probe: carla.Actor = actor
            probes.append(probe)
            extent = probe.bounding_box.extent
            sizes[blueprint.id] = (2.0 * float(extent.x), 2.0 * float(extent.y))
            centre = probe.bounding_box.location
            centres[blueprint.id] = (float(centre.x), float(centre.y))
            heights[blueprint.id] = 2.0 * float(extent.z)
    except Exception:
        # The error being raised is the one to report; the probes spawned so
        # far are destroyed as far as they can be.
        try:
            _destroy_probes(world, probes, what)
        except Exception:
            pass
        raise
    # Kept before the probes go: a probe left behind fails this setup, and
    # the next one does not spawn them all again.
    _BOXES.setdefault(_scope(world), {}).update(sizes)
    _CENTRES.setdefault(_scope(world), {}).update(centres)
    _HEIGHTS.setdefault(_scope(world), {}).update(heights)
    keep(sizes)
    _destroy_probes(world, probes, what)
    return sizes


def fitted_vehicle(
    world: carla.World,
    length: float,
    width: float,
    *,
    base_type: Optional[str] = None,
    height: Optional[float] = None,
) -> Optional[str]:
    """The candidate vehicle of *world* whose box is nearest *length* x
    *width* (m): the least sum of the squared relative differences of the
    two.  ``None`` when *world* has none, or the size is not one: a length
    and a width each finite and above 0 (a NaN would make every gap NaN, and
    ``min`` pick the first vehicle, #2761).  With *base_type*, among that
    base type's blueprints (:func:`base_type_sizes`): a motorcycle's or a
    bicycle's.

    With a *height* (finite and above 0; any other is as none), its squared
    relative difference is added to the gap of each vehicle whose height is
    known, so that a tall van is not taken for a car of its footprint.  A
    vehicle whose height is unknown is fitted by its length and width alone,
    as :func:`bounded_vehicles` fits one to a height that is no range."""
    if not (math.isfinite(length) and length > 0.0):
        return None
    if not (math.isfinite(width) and width > 0.0):
        return None
    sizes, heights = _sizes_and_heights(world, base_type)
    if len(sizes) == 0:
        return None
    if height is not None and not (math.isfinite(height) and height > 0.0):
        height = None

    def gap(name: str) -> float:
        size_l, size_w = sizes[name]
        value = ((size_l - length) / length) ** 2 + ((size_w - width) / width) ** 2
        size_h = heights.get(name)
        if height is not None and size_h is not None:
            value += ((size_h - height) / height) ** 2
        return value

    return min(sorted(sizes), key=gap)


def vehicle_heights(world: carla.World) -> dict[str, float]:
    """``{blueprint: height}`` (m) of every candidate vehicle of *world*,
    read with their boxes (:func:`vehicle_sizes`)."""
    sizes = vehicle_sizes(world)
    known = _HEIGHTS.get(_scope(world), {})
    return {name: known[name] for name in sizes if name in known}


def _within(value: float, low: Optional[float], high: Optional[float]) -> bool:
    return (low is None or value >= low) and (high is None or value <= high)


def bounded_vehicles(
    sizes: dict[str, tuple[float, float]],
    heights: dict[str, float],
    length: Dimension,
    width: Dimension,
    height: Dimension,
) -> list[str]:
    """The vehicles of *sizes* (and *heights*) whose box lies in each
    dimension's range, nearest first: the least sum of the squared relative
    differences from each dimension's target (ties by name).  A ranged
    height leaves out a vehicle whose height is unknown."""
    kept: list[tuple[float, str]] = []
    for name in sorted(sizes):
        size_l, size_w = sizes[name]
        size_h = heights.get(name)
        if not _within(size_l, length[1], length[2]):
            continue
        if not _within(size_w, width[1], width[2]):
            continue
        if height[1] is not None or height[2] is not None:
            if size_h is None or not _within(size_h, height[1], height[2]):
                continue
        gap = 0.0
        for value, (target, _low, _high) in (
            (size_l, length),
            (size_w, width),
            (size_h, height),
        ):
            if target is not None and value is not None:
                gap += ((value - target) / target) ** 2
        kept.append((gap, name))
    return [name for _gap, name in sorted(kept)]


def bounded_vehicle(
    world: carla.World,
    length: Dimension,
    width: Dimension,
    height: Dimension,
    *,
    base_type: Optional[str] = None,
) -> Optional[str]:
    """The candidate vehicle of *world* whose box lies in every range of
    *length*, *width* and *height* and is nearest their targets
    (:func:`bounded_vehicles`); ``None`` when none does.  With *base_type*,
    among that base type's blueprints, as :func:`fitted_vehicle`."""
    sizes, heights = _sizes_and_heights(world, base_type)
    found = bounded_vehicles(sizes, heights, length, width, height)
    return found[0] if found else None
