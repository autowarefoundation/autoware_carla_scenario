"""Shared spawn helpers for vehicle entities."""

from __future__ import annotations

import itertools
import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Union

from ..coordinate.map_manager import run_carla_map
from ..seed import check_whole_number

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

    from ..coordinate.poses import OpenDrivePose
    from ..coordinate.snap import GroundProjectionConfig

logger = logging.getLogger(__name__)

#: The blueprint attribute that registers a vehicle with CARLA's native
#: Autoware interface (CARLA 1.0, a server started with ``-ros2``): the server
#: then applies ``/control/command/control_cmd`` to it and publishes its
#: ``/vehicle/status/*`` itself.  It has to be set before the vehicle spawns.
ROS2_AUTOWARE_CONTROL_ATTRIBUTE: str = "ros2_autoware_control"

#: The blueprint attribute a vehicle's paint is set by, ``"R,G,B"``.
COLOR_ATTRIBUTE: str = "color"

#: The blueprints already warned of having no :data:`COLOR_ATTRIBUTE`: said
#: once per blueprint, not once per vehicle spawned from it.
_colorless_blueprints: set[str] = set()


def _apply_color(
    vehicle_bp: "carla.ActorBlueprint", vehicle_type: str, color: str
) -> None:
    """Paint *vehicle_bp* *color* (``"R,G,B"``), if it has a colour to set.

    The value is set directly, whatever the blueprint's recommended colours
    are.  A blueprint without :data:`COLOR_ATTRIBUTE` (a walker's, some
    trucks') spawns in its own colour, said once per blueprint.
    """
    if vehicle_bp.has_attribute(COLOR_ATTRIBUTE):
        vehicle_bp.set_attribute(COLOR_ATTRIBUTE, color)
        return
    if vehicle_type not in _colorless_blueprints:
        _colorless_blueprints.add(vehicle_type)
        logger.warning(
            "Blueprint %r has no %r attribute: it spawns in its own colour, not %s",
            vehicle_type,
            COLOR_ATTRIBUTE,
            color,
        )


@dataclass(frozen=True)
class SpawnTransform:
    """Spawn at an explicit :class:`carla.Transform`.

    Its location and rotation are refused unless finite numbers when the
    spawn location is built: a NaN or infinite location would be sent to
    CARLA as it is, and a NaN yaw makes every spawn retry's offset NaN
    (#2761).

    Raises:
        ValueError: naming the coordinate.
    """

    value: "carla.Transform"

    def __post_init__(self) -> None:
        location = self.value.location
        rotation = self.value.rotation
        _check_coordinate("location.x", location.x)
        _check_coordinate("location.y", location.y)
        _check_coordinate("location.z", location.z)
        _check_coordinate("rotation.pitch", rotation.pitch)
        _check_coordinate("rotation.yaw", rotation.yaw)
        _check_coordinate("rotation.roll", rotation.roll)


def _check_coordinate(name: str, value: float) -> None:
    """Refuse *value*, the :class:`SpawnTransform` coordinate *name*, unless a
    finite number: not ``None`` or a string, which ``float()`` refuses with a
    ``TypeError`` or a ``ValueError`` naming no coordinate, nor a NaN or an
    infinity.

    Raises:
        ValueError: naming the coordinate.
    """
    try:
        number = float(value)
    except TypeError:
        raise ValueError(
            f"SpawnTransform {name} must be a number, got {value!r}"
        ) from None
    except ValueError:
        raise ValueError(
            f"SpawnTransform {name} must be a number, got {value!r}"
        ) from None
    if not math.isfinite(number):
        raise ValueError(f"SpawnTransform {name} must be finite, got {number}")


@dataclass(frozen=True)
class SpawnPointIndex:
    """Spawn at a map spawn-point by index.

    *value* is a whole number, not negative: ``3``, or ``3.0`` (as YAML may
    read it), kept as the int ``3``.  A boolean, a string, a fraction or a
    negative index is refused when the index is built, as Python's negative
    indexing would otherwise spawn ``-1`` at the last spawn point and read
    ``True`` as 1 (#1491).  Whether the index is below the map's number of
    spawn points is checked when the vehicle spawns.

    Raises:
        ValueError: naming the index.
    """

    value: int

    def __post_init__(self) -> None:
        index = check_whole_number("SpawnPointIndex value", self.value)
        if index < 0:
            raise ValueError(
                f"SpawnPointIndex value must not be negative, got {self.value!r}"
            )
        object.__setattr__(self, "value", index)


SpawnLocation = Union[SpawnTransform, SpawnPointIndex]
"""Where to place a vehicle.  Exactly one variant must be chosen."""


def check_vehicle_blueprint(
    blueprint_library: "carla.BlueprintLibrary", vehicle_type: str
) -> None:
    """Refuse *vehicle_type* unless *blueprint_library* has a vehicle
    blueprint of that id.

    What :func:`spawn_vehicle_actor` checks before it spawns, and what a
    hidden NPC checks when it is declared
    (:meth:`~._deferred.Deferrable.defer`), so that one whose blueprint the
    server lacks is refused at setup, as a visible one is, not when its
    Spawn card fires (#4297).

    Raises:
        ValueError: If the library has no ``vehicle.*`` blueprint of that id.
    """
    # find() raises an opaque C++ exception when the ID does not exist, so
    # pre-check with a set (O(n), no sort).
    vehicle_ids = {bp.id for bp in blueprint_library.filter("vehicle.*")}
    if vehicle_type not in vehicle_ids:
        raise ValueError(
            f"Vehicle blueprint {vehicle_type!r} is not available. "
            f"Available vehicles: {sorted(vehicle_ids)}"
        )


def spawn_vehicle_actor(
    world: "carla.World",
    vehicle_type: str,
    role_name: str,
    spawn_location: Union[SpawnTransform, SpawnPointIndex],
    *,
    od_pose: Optional["OpenDrivePose"] = None,
    spawn_retry_max_count: int = 0,
    spawn_retry_t_step: float = 0.1,
    spawn_retry_z_step: float = 0.5,
    ground_projection: Optional["GroundProjectionConfig"] = None,
    ros2_autoware_role_name: Optional[str] = None,
    color: Optional[str] = None,
) -> "carla.Actor":
    """Spawn a vehicle actor in the CARLA world.

    This is the shared implementation used by both :class:`EgoVehicle` and
    :class:`VehicleEntity`.

    When the initial spawn at a :class:`SpawnTransform` fails and
    *spawn_retry_max_count* > 0, the function retries by shifting the spawn
    transform across its own heading in increments of *spawn_retry_t_step*
    metres (and up and down by *spawn_retry_z_step*): each attempt tries the
    level shifts first, then the upward ones, then the downward ones (within
    the attempt only: its downward shifts still come before the next
    attempt's upward ones).  A map spawn point
    (:class:`SpawnPointIndex`) is tried once: it is the map's own placement.

    Args:
        world: The CARLA world instance.
        vehicle_type: CARLA blueprint ID (e.g. ``"vehicle.tesla.model3"``).
        role_name: Value for the ``role_name`` actor attribute.
        spawn_location: Where to place the vehicle \u2014 either an explicit
            :class:`SpawnTransform` or a :class:`SpawnPointIndex`.
        od_pose: Accepted for compatibility; unused.  It used to be what
            enabled the retries, which now run for every
            :class:`SpawnTransform` (#2469) and offset the spawn transform
            itself, never this pose.
        spawn_retry_max_count: Maximum number of lateral-shift retries
            when the initial spawn at a :class:`SpawnTransform` fails.  0
            disables retries.
        spawn_retry_t_step: Lateral shift (metres) per retry attempt, across
            the resolved spawn transform's heading in the ground plane (each
            attempt tries both sides), not along the road's OpenDRIVE *t*.
        spawn_retry_z_step: Vertical shift (metres) per retry attempt.
        ground_projection: Accepted for compatibility; unused now that the
            retries offset the resolved spawn transform instead of re-snapping.
        ros2_autoware_role_name: Register the vehicle with CARLA's native
            Autoware interface, under this role name (one the interface
            serves: ``ego`` or ``hero``).  When the server's blueprint has
            :data:`ROS2_AUTOWARE_CONTROL_ATTRIBUTE`, it is set to ``true`` and
            the vehicle spawns under this role name instead of *role_name*;
            when it has not (a server older than CARLA 1.0), a warning says so
            and the vehicle spawns as it would without it.  ``None`` (the
            default) does neither.
        color: The vehicle's paint, ``"R,G,B"`` (0-255), set as the
            blueprint's :data:`COLOR_ATTRIBUTE` when it has one -- whatever
            colours it recommends -- and warned of once per blueprint when
            it has not.  ``None`` (the default) leaves the blueprint's own.

    Returns:
        The spawned vehicle actor.

    Raises:
        ValueError: If the blueprint is unavailable or the spawn index is
            out of range.
        RuntimeError: If the actor could not be placed at the location
            even after all retry attempts.
    """
    import typesafe_carla.carla as carla  # noqa: PLC0415

    bp_lib = world.get_blueprint_library()
    check_vehicle_blueprint(bp_lib, vehicle_type)

    # Resolve spawn transform.  Only fetch spawn points when needed so that
    # the explicit-transform path avoids the get_map() RPC call.
    spawn_points: Optional[list[carla.Transform]] = None
    if isinstance(spawn_location, SpawnPointIndex):
        # The run's map: get_map() builds a whole new one on every call.
        spawn_points = run_carla_map(world).get_spawn_points()
        index = spawn_location.value
        # SpawnPointIndex refuses a negative index when it is built; this is
        # the backstop for the upper bound, which depends on the map, and
        # keeps a negative index from counting from the end (#1491).
        if not 0 <= index < len(spawn_points):
            raise ValueError(
                f"Spawn index {index} is out of range. "
                f"The map has {len(spawn_points)} spawn points "
                f"(valid indices: 0\u2013{len(spawn_points) - 1})."
            )
        resolved_transform = spawn_points[index]
    else:
        resolved_transform = spawn_location.value

    # Known to be there (checked above): find() raises rather than return None.
    vehicle_bp = bp_lib.find(vehicle_type)
    if ros2_autoware_role_name is not None:
        native_role: str = ros2_autoware_role_name
        if vehicle_bp.has_attribute(ROS2_AUTOWARE_CONTROL_ATTRIBUTE):
            vehicle_bp.set_attribute(ROS2_AUTOWARE_CONTROL_ATTRIBUTE, "true")
            role_name = native_role
            logger.info(
                "Registering '%s' with CARLA's native Autoware interface (%s=true)",
                role_name,
                ROS2_AUTOWARE_CONTROL_ATTRIBUTE,
            )
        else:
            logger.warning(
                "Blueprint %r has no %r attribute: the server has no native "
                "Autoware interface (CARLA 1.0 started with -ros2), so '%s' "
                "spawns without it",
                vehicle_type,
                ROS2_AUTOWARE_CONTROL_ATTRIBUTE,
                role_name,
            )
    vehicle_bp.set_attribute("role_name", role_name)
    if color is not None:
        _apply_color(vehicle_bp, vehicle_type, color)

    # try_spawn_actor returns None on collision / out-of-bounds instead of
    # raising an opaque std::exception like spawn_actor does.
    logger.info(
        "Spawning '%s' at x=%.3f, y=%.3f, z=%.3f",
        role_name,
        resolved_transform.location.x,
        resolved_transform.location.y,
        resolved_transform.location.z,
    )
    actor = world.try_spawn_actor(vehicle_bp, resolved_transform)

    # Retry by shifting laterally (t) and vertically (z) from the position the
    # first attempt was made at.  That transform is already the resolved
    # placement; re-snapping ``od_pose`` instead would, on a map where the
    # Lanelet2 and OpenDRIVE geometries disagree, move the retries back to the
    # OpenDRIVE lane -- possibly the opposing one -- before offsetting them.
    # Whether an ``od_pose`` was given does not matter: it used to be what
    # turned the retries on, so a transform without one failed on its first
    # attempt whatever spawn_retry_max_count said (#2469).
    if (
        actor is None
        and spawn_retry_max_count > 0
        and isinstance(spawn_location, SpawnTransform)
    ):
        base_transform = resolved_transform
        yaw_rad = math.radians(base_transform.rotation.yaw)
        sin_yaw = math.sin(yaw_rad)
        cos_yaw = math.cos(yaw_rad)
        base_x = base_transform.location.x
        base_y = base_transform.location.y
        base_z = base_transform.location.z

        logger.info(
            "Spawn failed for '%s', starting retry "
            "(max_count=%d, t_step=%.3f, z_step=%.3f, "
            "base=%.3f, %.3f, %.3f)",
            role_name,
            spawn_retry_max_count,
            spawn_retry_t_step,
            spawn_retry_z_step,
            base_x,
            base_y,
            base_z,
        )

        # Signs to try per axis: 0 keeps the base value, ±1 shifts.  Within
        # an attempt, level first, then up, then down, so when several shifts
        # of one attempt would clear, the level or upward one wins (#2761).
        # The order is within an attempt only: attempt n's downward shifts
        # are still tried before attempt n+1's upward ones.
        _T_SIGNS = ((-1, "-"), (0, "0"), (+1, "+"))
        _Z_SIGNS = ((0, "0"), (+1, "+"), (-1, "-"))

        for attempt in range(1, spawn_retry_max_count + 1):
            t_delta = spawn_retry_t_step * attempt
            z_delta = spawn_retry_z_step * attempt
            # The offsets this attempt has tried, the base one included: with
            # a step of 0 ("0 keeps that axis") the shifts along it coincide,
            # and each transform is tried once per attempt, in order (#2534).
            tried: list[tuple[float, float]] = [(0.0, 0.0)]

            for (z_sign, z_label), (t_sign, t_label) in itertools.product(
                _Z_SIGNS, _T_SIGNS
            ):
                t_offset = t_sign * t_delta
                z_offset = z_sign * z_delta
                # (0, 0) is the original position already tried.
                if (t_offset, z_offset) in tried:
                    continue
                tried.append((t_offset, z_offset))
                retry_transform = carla.Transform(
                    carla.Location(
                        x=base_x + sin_yaw * t_offset,
                        y=base_y - cos_yaw * t_offset,
                        z=base_z + z_offset,
                    ),
                    base_transform.rotation,
                )
                logger.info(
                    "Spawn retry %d/%d (%st,%sz) for '%s': "
                    "t=%.3f z=%.3f (x=%.3f, y=%.3f, z=%.3f)",
                    attempt,
                    spawn_retry_max_count,
                    t_label,
                    z_label,
                    role_name,
                    t_offset,
                    z_offset,
                    retry_transform.location.x,
                    retry_transform.location.y,
                    retry_transform.location.z,
                )
                actor = world.try_spawn_actor(vehicle_bp, retry_transform)
                if actor is not None:
                    logger.info(
                        "Spawn succeeded on retry %d (%st,%sz) for '%s' "
                        "(x=%.3f, y=%.3f, z=%.3f)",
                        attempt,
                        t_label,
                        z_label,
                        role_name,
                        retry_transform.location.x,
                        retry_transform.location.y,
                        retry_transform.location.z,
                    )
                    break
            if actor is not None:
                break

    if actor is None:
        if spawn_points is None:
            spawn_points = run_carla_map(world).get_spawn_points()
        known_points: list[carla.Transform] = spawn_points
        suggestions = "\n".join(
            f"  [{i}] x={sp.location.x:.1f}, y={sp.location.y:.1f}, "
            f"z={sp.location.z:.1f}"
            for i, sp in enumerate(known_points[:5])
        )
        raise RuntimeError(
            f"Failed to spawn vehicle '{role_name}' at "
            f"x={resolved_transform.location.x}, "
            f"y={resolved_transform.location.y}, "
            f"z={resolved_transform.location.z}. "
            "The location may be occupied or out of map bounds. "
            f"Try one of these spawn points:\n{suggestions}"
        )

    return actor
