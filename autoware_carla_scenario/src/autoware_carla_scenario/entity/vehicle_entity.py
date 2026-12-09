"""NPC vehicle entity for CARLA scenarios."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

    from ..coordinate.poses import OpenDrivePose
    from ..coordinate.snap import GroundProjectionConfig

from ..entity_role import _refuse_ego_role_name
from ..number_settings import number_setting
from ..perception_fault import move_perception_fault
from ..seed import check_whole_number
from ..traffic.base import DrivenEntity
from ..traffic.driven import BackendDriven
from ..utils.vehicles import is_emergency_vehicle_type, set_siren_lights
from ._spawn import SpawnLocation, SpawnPointIndex, SpawnTransform, spawn_vehicle_actor

#: Module-level flag set by :class:`~autoware_carla_scenario.scenario_runner.ScenarioRunner`
#: after warm-up ticks complete.  When ``True``, :meth:`VehicleEntity.spawn`
#: raises :class:`RuntimeError` to prevent spawning NPCs too late.
_warmup_done: bool = False


def _set_warmup_done(done: bool) -> None:
    """Set :data:`_warmup_done`, for the runner."""
    global _warmup_done
    _warmup_done = done


def warmup_done() -> bool:
    """Whether the clock has started (:data:`_warmup_done`)."""
    return _warmup_done


#: The speeds (m/s, by actor id) of the vehicles a spawn card brought in
#: before the clock started -- in the init phase, which holds every vehicle
#: still: the runner gives them these with the initial speeds.
_entry_speeds: dict[int, float] = {}


def hold_entry_speed(actor_id: int, speed: float) -> None:
    """Have the vehicle *actor_id*, brought in before the clock started,
    start the run at *speed* (m/s)."""
    _entry_speeds[actor_id] = speed


def entry_speeds() -> dict[int, float]:
    """:data:`_entry_speeds`, a copy."""
    return dict(_entry_speeds)


def _clear_entry_speeds() -> None:
    """Forget the entry speeds, for the runner at the start and end of a run."""
    _entry_speeds.clear()


@dataclass
class VehicleEntityConfig:
    """Configuration for spawning a vehicle entity (ego or NPC).

    *spawn_location* determines where the vehicle is placed — either an
    explicit :class:`SpawnTransform` or a :class:`SpawnPointIndex`.
    """

    #: CARLA's ``role_name`` string.  An :class:`EntityRole` is accepted and
    #: stored as its string (:meth:`__post_init__`), so the config holds one
    #: type whatever it was built with.
    role_name: str
    spawn_location: SpawnLocation
    vehicle_type: str = "vehicle.mini.cooper"
    initial_speed_kmh: float = 0.0
    spawn_retry_max_count: int = 0
    #: Lateral shift (m) per spawn retry, across the spawn heading (both
    #: sides; :func:`~._spawn.spawn_vehicle_actor`).
    spawn_retry_t_step: float = 0.1
    spawn_retry_z_step: float = 0.5
    #: Accepted for compatibility and unused: it used to be what turned the
    #: spawn retries on, which now run for every :class:`SpawnTransform`
    #: (#2469).
    od_pose: Optional["OpenDrivePose"] = None
    #: Accepted for compatibility and unused: the spawn retries shift the
    #: resolved spawn transform rather than re-snapping it to the ground.
    ground_projection: Optional["GroundProjectionConfig"] = None
    #: The vehicle's paint, ``"R,G,B"`` (0-255), set as its blueprint's
    #: ``color`` attribute when it spawns (:func:`~._spawn.spawn_vehicle_actor`);
    #: ``None`` leaves the blueprint's own.
    color: Optional[str] = None

    def __post_init__(self) -> None:
        # Stored as a string: CARLA's role_name is one, every reader converts
        # it to one anyway, and the static check (docs/typecheck.md) needs an
        # attribute of one type.
        self.role_name = str(self.role_name)
        # An NPC named ``ego`` or ``hero`` would be read as the ego (#2046);
        # ``Ego`` itself is the ego's own (EgoConfig builds on this config).
        _refuse_ego_role_name(self.role_name, "a vehicle", allow_ego=True)
        # A speed is never below zero: a negative or NaN one is skipped by the
        # runner's `> 0.0` and the vehicle starts still with no error, an
        # infinite one breaks the actor's physics.  A retry step is shifted by
        # on both sides, so a negative one means nothing; 0 keeps that axis
        # (#1809).
        _check_non_negative_finite("initial_speed_kmh", self.initial_speed_kmh)
        _check_non_negative_finite("spawn_retry_t_step", self.spawn_retry_t_step)
        _check_non_negative_finite("spawn_retry_z_step", self.spawn_retry_z_step)
        # A whole number, 0 or more, as the Hydra path checks it: 2.5 would
        # break the retry loop after a first failed spawn, True would be one
        # retry and -1 none (#2593).
        count = check_whole_number("spawn_retry_max_count", self.spawn_retry_max_count)
        if count < 0:
            raise ValueError(f"spawn_retry_max_count must be at least 0, got {count}")
        self.spawn_retry_max_count = count


def _same_vehicle_config(a: VehicleEntityConfig, b: VehicleEntityConfig) -> bool:
    """Whether *a* and *b* hold the same :class:`VehicleEntityConfig` fields,
    compared in order as the dataclass's ``__eq__`` compares them.

    For a subclass that adds state of its own and is not a dataclass itself
    (:class:`EmergencyVehicleEntityConfig`, ``EgoConfig``): its ``__eq__``
    compares these and then its own (#2534).  A field added here is copied
    by scenario_base's ``_own_ego_config`` too (#2747).
    """
    return (
        a.role_name == b.role_name
        and a.spawn_location == b.spawn_location
        and a.vehicle_type == b.vehicle_type
        and a.initial_speed_kmh == b.initial_speed_kmh
        and a.spawn_retry_max_count == b.spawn_retry_max_count
        and a.spawn_retry_t_step == b.spawn_retry_t_step
        and a.spawn_retry_z_step == b.spawn_retry_z_step
        and a.od_pose == b.od_pose
        and a.ground_projection == b.ground_projection
        and a.color == b.color
    )


def _spawn_location_repr(location: SpawnLocation) -> str:
    """``repr()`` of a spawn location, one variant at a time (#2536)."""
    if isinstance(location, SpawnPointIndex):
        index: SpawnPointIndex = location
        return repr(index)
    transform: SpawnTransform = location
    return repr(transform)


def _vehicle_config_repr_fields(config: VehicleEntityConfig) -> str:
    """The :class:`VehicleEntityConfig` fields of *config* as the dataclass's
    ``__repr__`` writes them (``role_name='npc1', spawn_location=...``), for a
    subclass's own ``__repr__`` to add its state to (#2534)."""
    return (
        f"role_name={config.role_name!r}, "
        f"spawn_location={_spawn_location_repr(config.spawn_location)}, "
        f"vehicle_type={config.vehicle_type!r}, "
        f"initial_speed_kmh={config.initial_speed_kmh!r}, "
        f"spawn_retry_max_count={config.spawn_retry_max_count!r}, "
        f"spawn_retry_t_step={config.spawn_retry_t_step!r}, "
        f"spawn_retry_z_step={config.spawn_retry_z_step!r}, "
        f"od_pose={config.od_pose!r}, "
        f"ground_projection={config.ground_projection!r}, "
        f"color={config.color!r}"
    )


def _check_non_negative_finite(name: str, value: float) -> None:
    """Refuse *value* of the config field *name* unless a number, finite and
    at least 0.  A boolean is no number (``True`` is not 1), nor is a string,
    as the Hydra path reads them
    (:func:`~autoware_carla_scenario.number_settings.number_setting`, #2761).

    Raises:
        ValueError: naming the field.
    """
    number = number_setting(name, value)
    # NaN fails `number >= 0.0` as well.
    if not (math.isfinite(number) and number >= 0.0):
        raise ValueError(f"{name} must be finite and at least 0, got {value}")


class VehicleEntity(BackendDriven):
    """Manages the lifecycle of an NPC vehicle actor in CARLA.

    This class handles spawning, destroying, and providing access to an NPC
    vehicle actor.  It mirrors the :class:`EgoVehicle` API but is intended
    for non-ego vehicles that participate in a scenario.

    Raises:
        ValueError: If *config* names the ego (``"Ego"``, ``"ego"``,
            ``"hero"``, in any case): the ego is an :class:`EgoVehicle`, and
            an NPC under its name would replace it in the entity registry.
    """

    # Declared for the static check (docs/typecheck.md); to Python it is a
    # bare annotation.
    _config: VehicleEntityConfig
    _vehicle: Optional["carla.Actor"]
    _left_as: Optional[int]

    def __init__(self, config: VehicleEntityConfig) -> None:
        # The config lets "Ego" through because EgoConfig builds on it, but an
        # NPC named so would replace the ego in the entity registry (#2271):
        # the ego is an EgoVehicle, never a VehicleEntity.
        _refuse_ego_role_name(config.role_name, "an NPC vehicle entity")
        self._config = config
        self._vehicle: Optional["carla.Actor"] = None
        #: The id of the actor a traffic backend took out of the world, until
        #: it brings the vehicle back (:meth:`_replace_actor`).
        self._left_as: Optional[int] = None
        #: Declared but not spawned yet, until :meth:`spawn_deferred`.
        self._pending = False
        #: Where :meth:`spawn_deferred` is spawning it, while it does.
        self._late_at: Optional["carla.Transform"] = None
        #: Its box's ``(length, width)`` (m) while pending, read before the
        #: clock started (:func:`~.fit.blueprint_sizes`); ``None`` unknown.
        self.deferred_size: Optional[tuple[float, float]] = None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def role_name(self) -> str:
        """Return the role name that identifies this entity."""
        return self._config.role_name

    @property
    def vehicle_type(self) -> str:
        """Return the CARLA blueprint ID for this vehicle."""
        return self._config.vehicle_type

    @property
    def initial_speed_kmh(self) -> float:
        """Return the configured initial speed in km/h."""
        return self._config.initial_speed_kmh

    @property
    def actor(self) -> Optional["carla.Actor"]:
        """Return the underlying CARLA actor, or ``None`` if not spawned."""
        return self._vehicle

    @property
    def pending(self) -> bool:
        """Whether it is declared but not spawned yet (:meth:`defer`): in
        the scenario, with no place and no actor in CARLA until a spawn
        brings it in (:meth:`spawn_deferred`)."""
        return self._pending and self._vehicle is None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _resolve_type(self, world: "carla.World") -> str:
        """The blueprint it spawns as on *world* (a subclass picks one for a
        config that names none), kept in its config from then on."""
        return self._config.vehicle_type

    def defer(self, world: "carla.World") -> str:
        """Declare it without spawning it: it has no place and no actor
        until :meth:`spawn_deferred` (a spawn action) puts one in the world,
        which it may do after the warm-up.  An actor it holds is destroyed.

        Returns:
            The blueprint it will spawn as, chosen now, so its box can be
            read before the clock starts (:func:`~.fit.blueprint_sizes`).

        Raises:
            ValueError: If the world has no blueprint of its kind.
        """
        if self._vehicle is not None:
            self.destroy()
        self._config.vehicle_type = self._resolve_type(world)
        self._pending = True
        return self._config.vehicle_type

    def spawn_deferred(
        self, world: "carla.World", transform: "carla.Transform"
    ) -> Optional["carla.Actor"]:
        """Spawn a pending entity (:meth:`defer`) at *transform*, now --
        after the warm-up too -- as :meth:`spawn` spawns it, with no retry;
        ``None`` when CARLA refuses the place (it stays pending)."""
        self._late_at = transform
        try:
            return self.spawn(world)
        except RuntimeError:
            return None
        finally:
            self._late_at = None

    def spawn(self, world: "carla.World") -> "carla.Actor":
        """Spawn the NPC vehicle in the CARLA world.

        Must be called during :meth:`BaseScenario.setup`, **before** the
        warm-up ticks run.  Spawning after warm-up raises :class:`RuntimeError`.
        An actor this entity still holds -- a spawn called again, or a
        retried ``setup()`` of the same scenario -- is destroyed first
        (:meth:`destroy`), so it is not left in the world (#2761).

        Args:
            world: The CARLA world instance.

        Returns:
            The spawned vehicle actor.

        Raises:
            RuntimeError: If called after the warm-up phase has completed.
            ValueError: If the vehicle blueprint is not available or the
                spawn index is out of range.
            RuntimeError: If the vehicle could not be spawned at the
                requested location.
        """
        late = self._late_at
        if _warmup_done and late is None:
            raise RuntimeError(
                "CARLA NPCs require ~5 ticks to stabilise after spawning. "
                "Spawn operations must be performed in setup() before "
                "the warm-up phase."
            )
        # The handle is about to be replaced: the actor it holds would be
        # left behind, and destroy() would remove only the new one (#2761).
        if self._vehicle is not None:
            self.destroy()

        location: SpawnLocation = self._config.spawn_location
        retries = self._config.spawn_retry_max_count
        if late is not None:
            at: "carla.Transform" = late
            location = SpawnTransform(at)
            retries = 0
        self._vehicle = spawn_vehicle_actor(
            world,
            self._config.vehicle_type,
            self._config.role_name,
            location,
            od_pose=None if late is not None else self._config.od_pose,
            spawn_retry_max_count=retries,
            spawn_retry_t_step=self._config.spawn_retry_t_step,
            spawn_retry_z_step=self._config.spawn_retry_z_step,
            ground_projection=self._config.ground_projection,
            color=self._config.color,
        )
        self._pending = False
        return self._vehicle

    def _replace_actor(self, actor: Optional["carla.Actor"]) -> bool:
        """Accept a traffic backend taking this NPC out of the world while it
        simulates it mesoscopically, and the actor it spawns when it brings it
        back (:class:`~autoware_carla_scenario.traffic.SimulationFidelity`).

        An NPC is the scenario's only by role name, which the backend gives the
        new actor too, so nothing the scenario holds goes stale -- except the
        lane change in progress, which was the old actor's -- and the
        perception fault set on it, which the new actor takes over
        (:func:`~autoware_carla_scenario.perception_fault.move_perception_fault`).
        """
        self.forget_lane_change()
        old = self._vehicle
        if old is not None:
            leaving: "carla.Actor" = old
            self._left_as = int(leaving.id)
        if actor is not None:
            left = self._left_as
            if left is not None:
                back: "carla.Actor" = actor
                move_perception_fault(int(left), int(back.id))
                self._left_as = None
        self._vehicle = actor
        return True

    def destroy(self) -> None:
        """Destroy the vehicle actor and release resources."""
        self.forget_lane_change()
        self._left_as = None
        # Forgotten before the RPC: a destroy that raises (the server gone)
        # must not leave a dead handle for the next spawn() to trip on (#3119).
        vehicle = self._vehicle
        self._vehicle = None
        if vehicle is not None:
            vehicle.destroy()


#: The ``base_type`` CARLA gives a motorcycle's blueprint
#: (``vehicle.yamaha.yzf``, ``vehicle.kawasaki.ninja``, ...).
MOTORCYCLE_BASE_TYPE: str = "motorcycle"
#: :class:`MotorcycleEntityConfig`'s ``vehicle_type`` when it names no
#: blueprint: the first motorcycle, by blueprint id, of the server the run is
#: on -- which motorcycles a CARLA build has differs between builds.
ANY_MOTORCYCLE: str = ""


def _has_base_type(blueprint: "carla.ActorBlueprint", base_type: str) -> bool:
    """Whether *blueprint*'s ``base_type`` attribute is *base_type* (lower
    case), whatever its case."""
    if not blueprint.has_attribute("base_type"):
        return False
    return blueprint.get_attribute("base_type").as_str().lower() == base_type


def _blueprints_of_base_type(world: "carla.World", base_type: str) -> list[str]:
    """The ids of *world*'s vehicle blueprints of *base_type*
    (:func:`_has_base_type`), sorted."""
    found: list[str] = []
    for blueprint in world.get_blueprint_library().filter("vehicle.*"):
        if _has_base_type(blueprint, base_type):
            found.append(str(blueprint.id))
    return sorted(found)


def is_motorcycle_blueprint(blueprint: "carla.ActorBlueprint") -> bool:
    """Whether *blueprint* is a motorcycle's: its ``base_type`` says so."""
    return _has_base_type(blueprint, MOTORCYCLE_BASE_TYPE)


def motorcycle_blueprints(world: "carla.World") -> list[str]:
    """The ids of *world*'s motorcycle blueprints, sorted."""
    return _blueprints_of_base_type(world, MOTORCYCLE_BASE_TYPE)


def resolve_motorcycle_type(world: "carla.World", vehicle_type: str) -> str:
    """The motorcycle blueprint a :class:`MotorcycleEntity` of
    *vehicle_type* is spawned as on *world*.

    :data:`ANY_MOTORCYCLE` (empty) is the first of
    :func:`motorcycle_blueprints`; a blueprint named is checked to be one.

    Raises:
        ValueError: If *world* has no motorcycle, or *vehicle_type* names a
            blueprint that is not one of its motorcycles.
    """
    return _resolve_among(
        motorcycle_blueprints(world),
        vehicle_type,
        "a motorcycle",
        "motorcycles",
        "This CARLA server has no motorcycle blueprint (no vehicle blueprint "
        f"has base_type {MOTORCYCLE_BASE_TYPE!r})",
    )


def _resolve_among(
    found: list[str], vehicle_type: str, kind: str, kinds: str, none_found: str
) -> str:
    """*vehicle_type* if it is one of the blueprints *found* (each *kind*),
    or the first of them for an empty one (``ANY_*``).

    Raises:
        ValueError: *none_found* if there is none, or *vehicle_type* is not
            one of them.
    """
    if not vehicle_type:
        if not found:
            raise ValueError(none_found)
        return found[0]
    if vehicle_type not in found:
        raise ValueError(
            f"Vehicle blueprint {vehicle_type!r} is not {kind} of this CARLA "
            f"server. Available {kinds}: {found}"
        )
    return vehicle_type


class MotorcycleEntityConfig(VehicleEntityConfig):
    """Configuration for spawning a :class:`MotorcycleEntity`.

    A :class:`VehicleEntityConfig` whose ``vehicle_type`` must be a
    motorcycle's blueprint (:func:`is_motorcycle_blueprint`), and is by
    default :data:`ANY_MOTORCYCLE`: whichever motorcycle the server has.
    """

    def __init__(
        self,
        role_name: str,
        spawn_location: SpawnLocation,
        vehicle_type: str = ANY_MOTORCYCLE,
        initial_speed_kmh: float = 0.0,
        spawn_retry_max_count: int = 0,
        spawn_retry_t_step: float = 0.1,
        spawn_retry_z_step: float = 0.5,
        od_pose: Optional["OpenDrivePose"] = None,
        ground_projection: Optional["GroundProjectionConfig"] = None,
        color: Optional[str] = None,
    ) -> None:
        super().__init__(
            role_name=role_name,
            spawn_location=spawn_location,
            vehicle_type=vehicle_type,
            initial_speed_kmh=initial_speed_kmh,
            spawn_retry_max_count=spawn_retry_max_count,
            spawn_retry_t_step=spawn_retry_t_step,
            spawn_retry_z_step=spawn_retry_z_step,
            od_pose=od_pose,
            ground_projection=ground_projection,
            color=color,
        )
        # Never the ego, so not ``Ego`` either (#2046).
        _refuse_ego_role_name(self.role_name, "a motorcycle")


class MotorcycleEntity(VehicleEntity):
    """An NPC motorcycle: a :class:`VehicleEntity` ridden on a motorcycle's
    blueprint.

    It is driven as every NPC vehicle is, by the run's traffic backend: the
    TrafficManager puts it on autopilot like any other vehicle, and SUMO
    takes it on as a vehicle of its ``motorcycle`` class rather than a
    passenger car (docs/traffic_backends.md).  :meth:`spawn` refuses a
    blueprint that is not a motorcycle's, and picks one when the config names
    none (:data:`ANY_MOTORCYCLE`); :attr:`vehicle_type` is the one spawned
    from then on.
    """

    def _resolve_type(self, world: "carla.World") -> str:
        """The motorcycle it spawns as (:func:`resolve_motorcycle_type`)."""
        return resolve_motorcycle_type(world, self._config.vehicle_type)

    def spawn(self, world: "carla.World") -> "carla.Actor":
        """Spawn the motorcycle in the CARLA world, as
        :meth:`VehicleEntity.spawn` spawns a vehicle.

        Raises:
            ValueError: If the world has no motorcycle, or the configured
                blueprint is not one (:func:`resolve_motorcycle_type`).
        """
        self._config.vehicle_type = self._resolve_type(world)
        return super().spawn(world)


#: The ``base_type`` CARLA gives a bicycle's blueprint
#: (``vehicle.gazelle.omafiets``, ``vehicle.bh.crossbike``,
#: ``vehicle.diamondback.century``, ...).
BICYCLE_BASE_TYPE: str = "bicycle"
#: :class:`BicycleEntityConfig`'s ``vehicle_type`` when it names no
#: blueprint: the first bicycle, by blueprint id, of the server the run is
#: on -- which bicycles a CARLA build has differs between builds.
ANY_BICYCLE: str = ""


def is_bicycle_blueprint(blueprint: "carla.ActorBlueprint") -> bool:
    """Whether *blueprint* is a bicycle's: its ``base_type`` says so."""
    return _has_base_type(blueprint, BICYCLE_BASE_TYPE)


def bicycle_blueprints(world: "carla.World") -> list[str]:
    """The ids of *world*'s bicycle blueprints, sorted."""
    return _blueprints_of_base_type(world, BICYCLE_BASE_TYPE)


def resolve_bicycle_type(world: "carla.World", vehicle_type: str) -> str:
    """The bicycle blueprint a :class:`BicycleEntity` of *vehicle_type* is
    spawned as on *world*.

    :data:`ANY_BICYCLE` (empty) is the first of :func:`bicycle_blueprints`;
    a blueprint named is checked to be one.

    Raises:
        ValueError: If *world* has no bicycle, or *vehicle_type* names a
            blueprint that is not one of its bicycles.
    """
    return _resolve_among(
        bicycle_blueprints(world),
        vehicle_type,
        "a bicycle",
        "bicycles",
        "This CARLA server has no bicycle blueprint (no vehicle blueprint "
        f"has base_type {BICYCLE_BASE_TYPE!r})",
    )


class BicycleEntityConfig(VehicleEntityConfig):
    """Configuration for spawning a :class:`BicycleEntity`.

    A :class:`VehicleEntityConfig` whose ``vehicle_type`` must be a
    bicycle's blueprint (:func:`is_bicycle_blueprint`), and is by default
    :data:`ANY_BICYCLE`: whichever bicycle the server has.
    """

    def __init__(
        self,
        role_name: str,
        spawn_location: SpawnLocation,
        vehicle_type: str = ANY_BICYCLE,
        initial_speed_kmh: float = 0.0,
        spawn_retry_max_count: int = 0,
        spawn_retry_t_step: float = 0.1,
        spawn_retry_z_step: float = 0.5,
        od_pose: Optional["OpenDrivePose"] = None,
        ground_projection: Optional["GroundProjectionConfig"] = None,
        color: Optional[str] = None,
    ) -> None:
        super().__init__(
            role_name=role_name,
            spawn_location=spawn_location,
            vehicle_type=vehicle_type,
            initial_speed_kmh=initial_speed_kmh,
            spawn_retry_max_count=spawn_retry_max_count,
            spawn_retry_t_step=spawn_retry_t_step,
            spawn_retry_z_step=spawn_retry_z_step,
            od_pose=od_pose,
            ground_projection=ground_projection,
            color=color,
        )
        # Never the ego, so not ``Ego`` either (#2046).
        _refuse_ego_role_name(self.role_name, "a bicycle")


class BicycleEntity(VehicleEntity):
    """An NPC bicycle: a :class:`VehicleEntity` ridden on a bicycle's
    blueprint -- CARLA's bicycles are vehicles, with a rider, pedalled by
    the vehicle physics.

    It is driven as every NPC vehicle is, by the run's traffic backend (or
    along a route, a trajectory, ...): the TrafficManager puts it on
    autopilot like any other vehicle, and SUMO takes it on as a vehicle of
    its ``bicycle`` class rather than a passenger car
    (docs/traffic_backends.md).  :meth:`spawn` refuses a blueprint that is
    not a bicycle's, and picks one when the config names none
    (:data:`ANY_BICYCLE`); :attr:`vehicle_type` is the one spawned from
    then on.
    """

    def _resolve_type(self, world: "carla.World") -> str:
        """The bicycle it spawns as (:func:`resolve_bicycle_type`)."""
        return resolve_bicycle_type(world, self._config.vehicle_type)

    def spawn(self, world: "carla.World") -> "carla.Actor":
        """Spawn the bicycle in the CARLA world, as
        :meth:`VehicleEntity.spawn` spawns a vehicle.

        Raises:
            ValueError: If the world has no bicycle, or the configured
                blueprint is not one (:func:`resolve_bicycle_type`).
        """
        self._config.vehicle_type = self._resolve_type(world)
        return super().spawn(world)


#: :class:`EmergencyVehicleEntityConfig`'s ``vehicle_type`` when it names no
#: blueprint: the first emergency vehicle, by blueprint id, of the server the
#: run is on -- which ones a CARLA build has differs between builds.
ANY_EMERGENCY_VEHICLE: str = ""


def is_emergency_vehicle_blueprint(blueprint: "carla.ActorBlueprint") -> bool:
    """Whether *blueprint* is an emergency vehicle's: its ``special_type``
    says so (CARLA 0.9), or, with none, its id (CARLA 0.10;
    :func:`~autoware_carla_scenario.utils.vehicles.is_emergency_vehicle_type`)."""
    special_type = ""
    if blueprint.has_attribute("special_type"):
        special_type = blueprint.get_attribute("special_type").as_str()
    return is_emergency_vehicle_type(str(blueprint.id), special_type)


def emergency_vehicle_blueprints(world: "carla.World") -> list[str]:
    """The ids of *world*'s emergency vehicle blueprints, sorted."""
    found: list[str] = []
    for blueprint in world.get_blueprint_library().filter("vehicle.*"):
        if is_emergency_vehicle_blueprint(blueprint):
            found.append(str(blueprint.id))
    return sorted(found)


def resolve_emergency_vehicle_type(world: "carla.World", vehicle_type: str) -> str:
    """The emergency vehicle blueprint an :class:`EmergencyVehicleEntity` of
    *vehicle_type* is spawned as on *world*.

    :data:`ANY_EMERGENCY_VEHICLE` (empty) is the first of
    :func:`emergency_vehicle_blueprints`; a blueprint named is checked to be
    one.

    Raises:
        ValueError: If *world* has no emergency vehicle, or *vehicle_type*
            names a blueprint that is not one of its emergency vehicles.
    """
    return _resolve_among(
        emergency_vehicle_blueprints(world),
        vehicle_type,
        "an emergency vehicle",
        "emergency vehicles",
        "This CARLA server has no emergency vehicle blueprint (none has "
        "special_type 'emergency', nor a police car's, an ambulance's or a "
        "fire engine's id)",
    )


class EmergencyVehicleEntityConfig(VehicleEntityConfig):
    """Configuration for spawning an :class:`EmergencyVehicleEntity`.

    A :class:`VehicleEntityConfig` whose ``vehicle_type`` must be an emergency
    vehicle's blueprint (:func:`is_emergency_vehicle_blueprint`), and is by
    default :data:`ANY_EMERGENCY_VEHICLE`: whichever one the server has.
    *emergency* puts it on a call from its spawn: its siren lights on, and
    driven as :meth:`EmergencyVehicleEntity.set_emergency` drives it.
    """

    # Declared for the static check (docs/typecheck.md).
    emergency: bool

    def __init__(
        self,
        role_name: str,
        spawn_location: SpawnLocation,
        vehicle_type: str = ANY_EMERGENCY_VEHICLE,
        initial_speed_kmh: float = 0.0,
        spawn_retry_max_count: int = 0,
        spawn_retry_t_step: float = 0.1,
        spawn_retry_z_step: float = 0.5,
        od_pose: Optional["OpenDrivePose"] = None,
        ground_projection: Optional["GroundProjectionConfig"] = None,
        emergency: bool = False,
        color: Optional[str] = None,
    ) -> None:
        super().__init__(
            role_name=role_name,
            spawn_location=spawn_location,
            vehicle_type=vehicle_type,
            initial_speed_kmh=initial_speed_kmh,
            spawn_retry_max_count=spawn_retry_max_count,
            spawn_retry_t_step=spawn_retry_t_step,
            spawn_retry_z_step=spawn_retry_z_step,
            od_pose=od_pose,
            ground_projection=ground_projection,
            color=color,
        )
        # Never the ego, so not ``Ego`` either (#2046).
        _refuse_ego_role_name(self.role_name, "an emergency vehicle")
        # A bool, not anything truthy: "false" would put it on a call (#2761).
        if not isinstance(emergency, bool):
            raise ValueError(f"emergency must be a bool, got {emergency!r}")
        self.emergency = emergency

    # Not a dataclass itself (its constructor is its own), so the dataclass's
    # __eq__ and __repr__ would leave *emergency* out (#2534).  __hash__ stays
    # None, as the dataclass's is.
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, EmergencyVehicleEntityConfig):
            return NotImplemented
        return _same_vehicle_config(self, other) and self.emergency == other.emergency

    def __repr__(self) -> str:
        return (
            f"EmergencyVehicleEntityConfig({_vehicle_config_repr_fields(self)}, "
            f"emergency={self.emergency!r})"
        )


class EmergencyVehicleEntity(VehicleEntity):
    """An NPC emergency vehicle -- a police car, an ambulance, a fire engine:
    a :class:`VehicleEntity` on an emergency vehicle's blueprint, which can be
    put on a call (:meth:`set_emergency`).

    On a call its siren lights (CARLA's ``VehicleLightState.Special1``, the
    light bar) flash, and the run's traffic backend drives it as one
    (:meth:`~autoware_carla_scenario.traffic.base.TrafficBackend.set_emergency`):
    the TrafficManager has it run red lights and stop signs, and SUMO, which
    takes it on as a vehicle of its ``emergency`` class with a bluelight
    device, has its own vehicles make way for it too (docs/traffic_backends.md).
    Off duty it is lit and driven as any other vehicle.

    :meth:`spawn` refuses a blueprint that is not an emergency vehicle's, and
    picks one when the config names none (:data:`ANY_EMERGENCY_VEHICLE`);
    :attr:`vehicle_type` is the one spawned from then on.
    """

    # Declared for the static check (docs/typecheck.md).
    _emergency: bool

    def __init__(self, config: EmergencyVehicleEntityConfig) -> None:
        super().__init__(config)
        self._emergency = config.emergency

    @property
    def in_emergency(self) -> bool:
        """Whether it is on a call: its siren lights on, driven as one."""
        return self._emergency

    def _resolve_type(self, world: "carla.World") -> str:
        """The emergency vehicle it spawns as (:func:`resolve_emergency_vehicle_type`)."""
        return resolve_emergency_vehicle_type(world, self._config.vehicle_type)

    def spawn(self, world: "carla.World") -> "carla.Actor":
        """Spawn the emergency vehicle in the CARLA world, as
        :meth:`VehicleEntity.spawn` spawns a vehicle, with its siren lights
        on if it is on a call (:attr:`in_emergency`).

        Raises:
            ValueError: If the world has no emergency vehicle, or the
                configured blueprint is not one
                (:func:`resolve_emergency_vehicle_type`).
        """
        self._config.vehicle_type = self._resolve_type(world)
        actor = super().spawn(world)
        if self._emergency:
            set_siren_lights(actor, True)
            self._tell_backend()
        return actor

    def set_emergency(self, active: bool) -> bool:
        """Put it on a call (*active*) or off duty, from now on.

        Switches its siren lights, keeping its other lights as they are, and
        has the run's traffic backend drive it as an emergency vehicle on a
        call or as any other vehicle
        (:meth:`~autoware_carla_scenario.traffic.base.TrafficBackend.set_emergency`).
        Before :meth:`spawn` it only sets the state it spawns in.

        Returns:
            ``True``: an emergency vehicle always takes the state
            (:meth:`BackendDriven.set_emergency`).
        """
        self._emergency = active
        actor = self._vehicle
        if actor is None:
            return True
        vehicle: "carla.Actor" = actor
        set_siren_lights(vehicle, active)
        self._tell_backend()
        return True

    def _replace_actor(self, actor: Optional["carla.Actor"]) -> bool:
        """Accept the actor a traffic backend brings it back as
        (:meth:`VehicleEntity._replace_actor`), lit and driven as it was."""
        accepted = super()._replace_actor(actor)
        if actor is not None and self._emergency:
            vehicle: "carla.Actor" = actor
            set_siren_lights(vehicle, True)
            self._tell_backend()
        return accepted

    def _tell_backend(self) -> None:
        """Have the backend drive it as :attr:`in_emergency` says; none is
        told before one is given (:meth:`set_traffic_backend`,
        :meth:`set_client`), nor before the actor exists.  A backend given
        it later reads :attr:`in_emergency` when it adopts it
        (:meth:`~autoware_carla_scenario.traffic.base.TrafficBackend.adopt`):
        it overrides no method of the mixin."""
        if self._vehicle is None:
            return
        if self._traffic_backend is None and self._fallback_backend is None:
            return
        entity: DrivenEntity = self
        self._resolve_backend().set_emergency(entity, self._emergency)
