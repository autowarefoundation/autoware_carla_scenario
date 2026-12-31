"""Ego vehicle spawning."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, FrozenSet, List, Mapping, Optional, Sequence

if TYPE_CHECKING:
    import typesafe_carla.carla as carla
    from t4scene import ControlOutput
    from ..t4_scene.decisions import DriverSample

from ..constants import EGO_ROLE_NAME
from ..coordinate import Lanelet2Pose
from ..debug_markers import DebugMarkers
from ..ego_route import EgoRoute
from ..traffic.driven import BackendDriven
from ._spawn import SpawnLocation, spawn_vehicle_actor
from .vehicle_entity import (
    VehicleEntityConfig,
    _same_vehicle_config,
    _vehicle_config_repr_fields,
)


class EgoConfig(VehicleEntityConfig):
    """Configuration for the ego vehicle.

    Inherits all fields from :class:`VehicleEntityConfig` (``vehicle_type``,
    ``initial_speed_kmh``, etc.).  The ``role_name`` is automatically set to
    :data:`~autoware_carla_scenario.constants.EGO_ROLE_NAME`.

    Both ends of the ego's run live here: *spawn_location* is where it starts
    and *goal_pose* is where it is being sent.  Every scenario needs a goal --
    an ego that plans its own route will not move without one, and one that is
    driven for it still had a destination the run was aiming at -- but the
    config is not always where it comes from: a scenario may derive it in
    ``setup()`` from what it knows.  ``None`` therefore means "not named yet",
    and :meth:`BaseScenario.register_route_to_goal` is where an ego that still
    has none is refused.
    """

    #: Lanelet2 pose the ego is routed to, or ``None`` until something names it.
    goal_pose: Optional[Lanelet2Pose]

    #: Lanelet2 poses the route must pass through, in order.  Empty leaves the
    #: way to the goal to whatever plans the route, which is right when any way
    #: there will do and wrong when the run *is* a particular drive.
    waypoint_poses: List[Lanelet2Pose]

    def __init__(
        self,
        spawn_location: SpawnLocation,
        vehicle_type: str = "vehicle.mini.cooper",
        initial_speed_kmh: float = 0.0,
        spawn_retry_max_count: int = 0,
        spawn_retry_t_step: float = 0.1,
        spawn_retry_z_step: float = 0.5,
        *,
        goal_pose: Optional[Lanelet2Pose] = None,
        waypoint_poses: Optional[Sequence[Lanelet2Pose]] = None,
    ) -> None:
        super().__init__(
            role_name=str(EGO_ROLE_NAME),
            spawn_location=spawn_location,
            vehicle_type=vehicle_type,
            initial_speed_kmh=initial_speed_kmh,
            spawn_retry_max_count=spawn_retry_max_count,
            spawn_retry_t_step=spawn_retry_t_step,
            spawn_retry_z_step=spawn_retry_z_step,
        )
        self.goal_pose = goal_pose
        poses: List[Lanelet2Pose] = []
        if waypoint_poses:
            poses = list(waypoint_poses)
        self.waypoint_poses = poses

    # Not a dataclass itself (its constructor is its own), so the dataclass's
    # __eq__ and __repr__ would leave the goal and the waypoints out (#2534).
    # __hash__ stays None, as the dataclass's is.
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, EgoConfig):
            return NotImplemented
        return (
            _same_vehicle_config(self, other)
            and self.goal_pose == other.goal_pose
            and self.waypoint_poses == other.waypoint_poses
        )

    def __repr__(self) -> str:
        return (
            f"EgoConfig({_vehicle_config_repr_fields(self)}, "
            f"goal_pose={self.goal_pose!r}, "
            f"waypoint_poses={self.waypoint_poses!r})"
        )


class EgoVehicle(BackendDriven):
    """Manages the ego vehicle actor.

    Beyond spawning and destroying the actor, this class defines the lifecycle hooks
    :class:`ScenarioRunner` calls on the ego: :meth:`on_scenario_start` after warm-up,
    :meth:`on_tick` on every simulation tick, and :meth:`on_scenario_end` during
    teardown.  They are no-ops here so that TrafficManager-driven egos cost nothing;
    subclasses that drive the vehicle themselves (see
    :class:`~autoware_carla_scenario.entity.carla_driver_entity.CarlaDriverEntity`)
    override them.
    """

    #: When ``True`` (default), :class:`ScenarioRunner` enables
    #: TrafficManager autopilot on this actor after warm-up.
    use_autopilot: bool = True

    #: Whether this entity cannot start without a goal.  An ego that plans its
    #: own route -- see
    #: :class:`~autoware_carla_scenario.entity.autoware_entity.AutowareEgoEntity`
    #: -- has nowhere to go without one and never reports ready, so a scenario
    #: that names none is refused.  One that is driven for it (TrafficManager,
    #: an external driver policy) reads no goal, and a scenario is free to leave
    #: it unsaid.
    requires_goal: bool = False

    #: When ``True``, the actor is not this entity's to create or destroy: it
    #: belongs to something outside the scenario (an ``autoware_carla_interface``
    #: node, say) and :meth:`spawn` only attaches to it.  :class:`ScenarioRunner`
    #: reads this to leave that actor out of the cleanup it does before a run.
    attaches_to_existing_actor: bool = False

    # Declared for the static check (docs/typecheck.md); to Python it is a
    # bare annotation.
    _vehicle: Optional["carla.Actor"]

    def __init__(self) -> None:
        self._vehicle: Optional["carla.Actor"] = None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def actor(self) -> Optional["carla.Actor"]:
        """Return the spawned CARLA actor, or ``None`` before :meth:`spawn`."""
        return self._vehicle

    @property
    def is_initialized(self) -> bool:
        """Whether the entity is ready for the scenario to be judged.

        An entity that needs a stack to come up first -- localization, routing
        and engagement, minutes of it -- returns ``False`` until it has, and
        :class:`ScenarioRunner` holds the scenario clock and its conditions
        until then.  An entity that is ready the moment its actor exists (the
        default) says so.
        """
        return True

    @property
    def carried_actor_ids(self) -> FrozenSet[int]:
        """The vehicles the entity itself moves while it is not yet initialized.

        :class:`ScenarioRunner` holds every vehicle on its brakes through the wait
        for :attr:`is_initialized`; an entity that carries vehicles somewhere in
        that time (a run-up onto the first frame) names them, and the hold
        spares them.
        """
        return frozenset()

    def set_initial_speeds(self, speeds_mps: Mapping[int, float]) -> None:
        """Be told the speed each vehicle starts the scenario at, by actor id.

        Called by :class:`ScenarioRunner` just before :meth:`on_scenario_start`.
        Ignored here; an entity that plays the run-up to the first frame reads it.
        """

    @property
    def termination_requested(self) -> bool:
        """Whether this entity has asked to end the scenario early.

        :class:`ScenarioRunner` checks this after the pass and fail conditions, so a
        condition that fires on the same tick still decides the outcome.
        """
        return False

    @property
    def termination_reason(self) -> Optional[str]:
        """Why this entity asked to end the scenario, when it says.

        Part of the result's message when :attr:`termination_requested` ends a
        run; ``None`` leaves the message generic.
        """
        return None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def spawn(self, world: "carla.World", config: EgoConfig) -> "carla.Actor":
        """Spawn the ego vehicle.

        An actor this entity still holds is let go of first (:meth:`destroy`:
        destroyed, unless :attr:`attaches_to_existing_actor`), so a spawn
        called again does not leave it in the world (#2761).

        Args:
            world: The CARLA world instance.
            config: Ego vehicle spawn configuration.

        Returns:
            The spawned vehicle actor.

        Raises:
            ValueError: If the vehicle blueprint is not found or spawn index
                is out of range.
            RuntimeError: If the vehicle could not be spawned at the
                requested location.
        """
        # The handle is about to be replaced: the actor it holds would be
        # left behind, and destroy() would remove only the new one (#2761).
        if self._vehicle is not None:
            self.destroy()
        self._vehicle = spawn_vehicle_actor(
            world,
            config.vehicle_type,
            str(EGO_ROLE_NAME),
            config.spawn_location,
            od_pose=config.od_pose,
            spawn_retry_max_count=config.spawn_retry_max_count,
            spawn_retry_t_step=config.spawn_retry_t_step,
            spawn_retry_z_step=config.spawn_retry_z_step,
            ground_projection=config.ground_projection,
            ros2_autoware_role_name=self._ros2_autoware_role_name(),
            color=config.color,
        )
        return self._vehicle

    def set_output_stem(self, stem: Path) -> None:
        """Told before :meth:`spawn` what the run's files are named after
        (``DIR/STEM``), for an entity that writes one of its own
        (:mod:`~autoware_carla_scenario.run_outputs` lists them).  The default
        implementation does nothing."""

    def _ros2_autoware_role_name(self) -> Optional[str]:
        """The role name to register the ego with CARLA's native Autoware
        interface under, or ``None`` not to register it (the default).

        See :func:`~autoware_carla_scenario.entity._spawn.spawn_vehicle_actor`.
        """
        return None

    # ------------------------------------------------------------------
    # Lifecycle hooks (no-ops by default)
    # ------------------------------------------------------------------

    def on_scenario_start(self, world: "carla.World") -> None:
        """Called once after the warm-up ticks and the init phase, before the
        initial speeds are applied: they are handed over beforehand
        (:meth:`set_initial_speeds`), and the actor still stands still (#2927).

        Args:
            world: The CARLA world instance.
        """

    def on_brake_release_tick(self, world: "carla.World") -> None:
        """Observe a transition tick after readiness, before the run begins.

        An ego may keep its observation history or policy clock current here,
        but must not drive the actor while the runner is releasing its brakes.
        """

    def on_tick(self, world: "carla.World", elapsed: float) -> None:
        """Called on every simulation tick, right after ``world.tick()``.

        Args:
            world: The CARLA world instance.
            elapsed: Simulated seconds since the run began.
        """

    def debug_markers(self) -> DebugMarkers:
        """What this entity shows on the current tick: the plan it follows.

        :class:`ScenarioRunner` asks after every tick of the scenario and
        writes the answer into the run's trajectory log when it changes (a
        ``markers`` record, docs/trajectory_log.md), where a viewer of the run
        draws it (:mod:`autoware_carla_scenario.debug_markers`).  Nothing here;
        an entity that follows a plan of its own shows it.
        """
        return DebugMarkers()

    def mission_route(self) -> Optional[EgoRoute]:
        """The route this entity drives to its goal, as it stands now.

        :class:`ScenarioRunner` asks after every tick of the scenario, as it
        asks for :meth:`debug_markers`, and writes the answer into the run's
        trajectory log when it changes (a ``route`` record,
        docs/trajectory_log.md).  Nothing here; an entity that drives along a
        route of its own says which.
        """
        return None

    def driver_samples(self) -> tuple[DriverSample, ...]:
        """Latest plan-bearing input and current observation, in time order."""
        return ()

    def debug_control_output(self) -> Optional[ControlOutput]:
        """The latest control target supplied by a driver."""
        return None

    def on_scenario_end(self, world: "carla.World") -> None:
        """Called during teardown, before the actor is destroyed.

        Args:
            world: The CARLA world instance.
        """

    def destroy(self) -> None:
        """Destroy the vehicle actor -- or, when it is not this entity's
        (:attr:`attaches_to_existing_actor`), only let go of it."""
        # Forgotten before the RPC: a destroy that raises (the server gone)
        # must not leave a dead handle for the next spawn() to trip on (#3119).
        vehicle = self._vehicle
        self._vehicle = None
        if vehicle is not None and not self.attaches_to_existing_actor:
            vehicle.destroy()
