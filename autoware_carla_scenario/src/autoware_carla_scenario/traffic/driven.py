"""The vehicle side of the traffic seam.

A manoeuvre asked of a vehicle is an *intent*: "change lane", "turn at the next
junction".  What the intent becomes depends entirely on what is driving --
``tm.set_path`` is TrafficManager vocabulary, a SUMO vehicle takes a new route,
an Autoware ego takes a goal and a policy-driven ego takes none of the three.

So the intent stops here.  The entity carries it to the
:class:`~autoware_carla_scenario.traffic.base.TrafficBackend` that drives it, and
the backend is the only place that knows a simulator API.  An action that reached
for the TrafficManager itself would work for exactly one kind of vehicle while
looking as though it worked for all of them.

This module lives beside :mod:`~autoware_carla_scenario.traffic.base` rather than
in :mod:`~autoware_carla_scenario.entity` because a seam has two halves and they
are one design: ``TrafficBackend`` is what a traffic model must provide,
:class:`BackendDriven` is what a vehicle must offer for one to drive it, and the
two are only meaningful together.  It is mixed into entities, but it is not an
entity -- it holds no actor, spawns nothing, and names no CARLA type.

Entities that are *not* backend-driven
(:class:`~autoware_carla_scenario.entity.autoware_entity.AutowareEgoEntity`,
:class:`~autoware_carla_scenario.entity.carla_driver_entity.CarlaDriverEntity`)
override these and say so rather than inheriting a call that would be sent to
something which is not driving them.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, List, Optional, Sequence, cast

from ..constants import DEFAULT_TM_PORT
from .base import DrivenEntity, LaneChangeDirection, TrafficBackend, TurnDirection

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

    from ..coordinate import CarlaWorldPose, GroundProjectionConfig, Lanelet2Pose

logger = logging.getLogger(__name__)

__all__ = ["BackendDriven"]

#: The TrafficManager an entity with no client at all is driven by: it can
#: answer the questions that need no CARLA call and reports the missing client
#: for the rest.  Shared because it holds no per-vehicle state -- a manoeuvre's
#: bookkeeping lives on the entity -- and built once, on first use, so importing
#: this module stays free.
_CLIENTLESS_BACKEND: Optional[TrafficBackend] = None


def _clientless() -> TrafficBackend:
    """Return the shared client-less TrafficManager backend."""
    global _CLIENTLESS_BACKEND
    if _CLIENTLESS_BACKEND is None:
        from .traffic_manager import TrafficManagerBackend  # noqa: PLC0415

        backend: TrafficBackend = TrafficManagerBackend()
        _CLIENTLESS_BACKEND = backend
    return _CLIENTLESS_BACKEND


class BackendDriven(DrivenEntity):
    """Manoeuvres for a vehicle a traffic backend steers.

    Mixed into :class:`~autoware_carla_scenario.entity.ego.EgoVehicle` and
    :class:`~autoware_carla_scenario.entity.vehicle_entity.VehicleEntity`, the
    two entities the run's traffic model drives.  Both already own an ``actor``;
    this adds the backend the manoeuvres are delegated to.

    :meth:`set_traffic_backend` is the whole of the live injection:
    :class:`~autoware_carla_scenario.ScenarioRunner` calls it on the ego and
    :meth:`~autoware_carla_scenario.scenario_base.BaseScenario.register_entity`
    on each NPC, and nothing inside a run names a traffic model here.

    :meth:`set_client` is the compatibility entry point beside it, and the one
    thing on this class that names a particular traffic model.  It is kept
    because external scenario packages call it and because it is still the whole
    truth for an entity built outside a run -- "a TrafficManager on this client
    drives me" is what such a call always meant.  No code in this package calls
    it on the live path any more; a scenario that has no backend is the only
    caller left (see
    :meth:`~autoware_carla_scenario.scenario_base.BaseScenario.register_entity`).
    """

    #: Set by :meth:`set_traffic_backend`; ``None`` until then.
    _traffic_backend: Optional[TrafficBackend] = None
    #: Set by :meth:`set_client`; ``None`` until then.  Kept because external
    #: scenario packages and the tests read them.
    _tm_client: Optional["carla.Client"] = None
    _tm_port: int = DEFAULT_TM_PORT
    #: The TrafficManager backend :meth:`set_client` stands for, built there
    #: because that call is the only thing that ever supplies its ingredient.
    _fallback_backend: Optional[TrafficBackend] = None

    def set_traffic_backend(self, backend: TrafficBackend) -> None:
        """Inject the backend that drives this entity.

        Takes precedence over :meth:`set_client` whichever order the two arrive
        in: a run that selected a traffic model means that model to drive, and
        the client is only ever the fallback's ingredient.
        """
        self._traffic_backend = backend

    def set_client(
        self, client: "carla.Client", tm_port: int = DEFAULT_TM_PORT
    ) -> None:
        """Say that a TrafficManager on *client* drives this entity.

        Deprecated sugar, kept for the callers that predate the traffic seam.
        It is exactly::

            entity.set_traffic_backend(
                TrafficManagerBackend(
                    TrafficManagerBackendConfig(port=tm_port), client=client
                )
            )

        except that it fills the *fallback* slot rather than the injected one,
        so a backend the run selected is never displaced by a late call to this
        -- which would put a vehicle back under the TrafficManager without
        saying so.  New code names the backend it means.

        The backend is built here rather than per manoeuvre, because this call
        is the only thing that ever supplies its ingredient.
        """
        from .config import TrafficManagerBackendConfig  # noqa: PLC0415
        from .traffic_manager import TrafficManagerBackend  # noqa: PLC0415

        self._tm_client = client
        self._tm_port = tm_port
        fallback: TrafficBackend = TrafficManagerBackend(
            TrafficManagerBackendConfig(port=tm_port), client=client
        )
        self._fallback_backend = fallback

    # ------------------------------------------------------------------
    # Manoeuvres -- delegated, every one of them
    # ------------------------------------------------------------------

    def change_lane(
        self,
        world: "carla.World",
        direction: LaneChangeDirection,
        start_after_m: float = 0.0,
        lane_change_length_m: float = 0.0,
    ) -> bool:
        """Move one lane in *direction*; whether the backend took the request
        up (:meth:`TrafficBackend.change_lane`)."""
        entity: DrivenEntity = self
        return self._resolve_backend().change_lane(
            entity, world, direction, start_after_m, lane_change_length_m
        )

    def lane_change_finished(self, world: "carla.World") -> bool:
        """Whether the manoeuvre has settled."""
        entity: DrivenEntity = self
        return self._resolve_backend().lane_change_finished(entity, world)

    def lane_change_dropped(self, world: "carla.World") -> bool:
        """Whether the backend dropped the lane change it took up
        (:meth:`TrafficBackend.lane_change_dropped`)."""
        entity: DrivenEntity = self
        return self._resolve_backend().lane_change_dropped(entity, world)

    def cancel_lane_change(self, world: "carla.World") -> None:
        """Drop a lane change :meth:`change_lane` asked for that is still
        being carried out (:meth:`TrafficBackend.cancel_lane_change`)."""
        entity: DrivenEntity = self
        self._resolve_backend().cancel_lane_change(entity, world)

    def set_desired_speed(self, world: "carla.World", speed_kmh: float) -> None:
        """Aim for *speed_kmh* from now on."""
        entity: DrivenEntity = self
        self._resolve_backend().set_desired_speed(entity, world, speed_kmh)

    def following_reach_m(self, speed_mps: float) -> Optional[float]:
        """How far ahead of its front this vehicle's driver takes over to
        follow a slower vehicle, at *speed_mps*
        (:meth:`TrafficBackend.following_reach_m`)."""
        entity: DrivenEntity = self
        return self._resolve_backend().following_reach_m(entity, speed_mps)

    def turn_at_junction(
        self, world: "carla.World", direction: TurnDirection, **kwargs: Any
    ) -> None:
        """Go *direction* at the next junction ahead.

        Raises:
            ValueError: For :attr:`TurnDirection.U_TURN`, which no backend
                drives: the Turn at Junction action lays a U-turn's path
                itself (:class:`~..actions.junction_u_turn.JunctionUTurnAction`).
        """
        if direction is TurnDirection.U_TURN:
            raise ValueError(
                "turn_at_junction: a U-turn is not a traffic backend's; "
                "TurnAction(direction=U_TURN) lays its path itself"
            )
        self._resolve_backend().turn_at_junction(self, world, direction, **kwargs)

    def follow_route(self, world: "carla.World", stops: List["Lanelet2Pose"]) -> None:
        """Drive along the route through *stops* (where it is, waypoints, goal)."""
        entity: DrivenEntity = self
        self._resolve_backend().follow_route(entity, world, stops)

    def set_lane_offset(
        self,
        world: "carla.World",
        offset_m: float,
        *,
        ending_lane_change: bool = False,
    ) -> None:
        """Keep *offset_m* metres left of the lane's centre from now on
        (:meth:`TrafficBackend.set_lane_offset`)."""
        entity: DrivenEntity = self
        self._resolve_backend().set_lane_offset(
            entity, world, offset_m, ending_lane_change=ending_lane_change
        )

    def end_route(self, world: "carla.World") -> None:
        """The route :meth:`follow_route` gave is over: back to driving as the
        run's settings say (:meth:`TrafficBackend.end_route`)."""
        entity: DrivenEntity = self
        self._resolve_backend().end_route(entity, world)

    def finish_at(self, world: "carla.World", points: List["carla.Location"]) -> bool:
        """Drive the rest of the route along *points* and stop on the last,
        if the backend can (:meth:`TrafficBackend.finish_at`)."""
        entity: DrivenEntity = self
        return self._resolve_backend().finish_at(entity, world, points)

    def route_to(
        self,
        world: "carla.World",
        goal: "Lanelet2Pose",
        *,
        initial_pose: "Optional[CarlaWorldPose]" = None,
        ground_projection: "Optional[GroundProjectionConfig]" = None,
        waypoints: "Sequence[Lanelet2Pose]" = (),
    ) -> None:
        """Have the backend drive this vehicle from where it is (*initial_pose*,
        else its actor) through *waypoints* to *goal* (:meth:`follow_route`);
        see ``docs/traffic_backends.md``.  *ground_projection* is not used."""
        from ..coordinate.poses import CarlaWorldPose  # noqa: PLC0415
        from ..trajectory.relative_lane import reference_lane_pose_of  # noqa: PLC0415

        start = initial_pose
        if start is None:
            # The mixin itself declares no actor; the entities do.
            actor: Optional["carla.Actor"] = cast(
                "Optional[carla.Actor]", getattr(self, "actor", None)
            )
            if actor is None:
                logger.warning(
                    "%s: a route was asked for before the actor exists",
                    type(self).__name__,
                )
                return
            vehicle: "carla.Actor" = actor
            start = CarlaWorldPose.from_carla_transform(vehicle.get_transform())
        here: CarlaWorldPose = start
        stops: List[Lanelet2Pose] = [reference_lane_pose_of(here)]
        stops.extend(waypoints)
        stops.append(goal)
        driven: BackendDriven = self
        driven.follow_route(world, stops)

    def set_emergency(self, active: bool) -> bool:
        """Put this vehicle on a call as an emergency vehicle (*active*) or
        off duty.  Only an
        :class:`~autoware_carla_scenario.entity.EmergencyVehicleEntity` can:
        any other vehicle is left as it is, with a warning.

        Returns:
            Whether the vehicle is now as asked: ``False`` when it was asked
            to go on a call and cannot (#2191), ``True`` when asked to go off
            duty, which it already is.
        """
        if active:
            logger.warning(
                "%s is not an emergency vehicle (EmergencyVehicleEntity); it "
                "drives as before",
                type(self).__name__,
            )
            return False
        return True

    def take_lights(self, bits: int = 0) -> None:
        """The scenario switches this vehicle's lights itself from now on,
        the light state *bits* first: the backend stops lighting it
        (:meth:`TrafficBackend.take_lights`).  Nothing for one declared but
        not spawned yet (``pending``): it has no lights to take."""
        if getattr(self, "pending", False):
            return
        entity: DrivenEntity = self
        self._resolve_backend().take_lights(entity, bits)

    def release_from_traffic(self, world: "carla.World") -> None:
        """Stop the backend driving this vehicle; the caller drives it now.
        Nothing for one declared but not spawned yet (``pending``): no
        backend has it until it enters (:meth:`enter_traffic`)."""
        if getattr(self, "pending", False):
            return
        entity: DrivenEntity = self
        self._resolve_backend().release(entity, world)

    def enter_traffic(self, world: "carla.World") -> None:
        """Hand this vehicle, declared but not spawned until now
        (``pending``), to the backend now that it has its actor: adopted
        (:meth:`~autoware_carla_scenario.traffic.base.TrafficBackend.adopt`),
        kept off autopilot as one spawned hidden is (:meth:`release_from_traffic`),
        and told it is there
        (:meth:`~autoware_carla_scenario.traffic.base.TrafficBackend.entered`)."""
        entity: DrivenEntity = self
        backend = self._resolve_backend()
        backend.adopt(entity)
        backend.release(entity, world)
        backend.entered(entity, world)

    def resume_traffic(self, world: "carla.World") -> None:
        """Hand this vehicle back to the backend (:meth:`release_from_traffic`'s inverse)."""
        entity: DrivenEntity = self
        self._resolve_backend().resume(entity, world)

    def require_microscopic(self, world: "carla.World") -> bool:
        """Have the backend put this vehicle back in the world if it took it
        out (:class:`~autoware_carla_scenario.traffic.SimulationFidelity`);
        whether it is in the world afterwards."""
        entity: DrivenEntity = self
        return self._resolve_backend().require_microscopic(entity, world)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _resolve_backend(self) -> TrafficBackend:
        """Return the backend this entity's manoeuvres go to.

        An injected backend wins whichever order it and :meth:`set_client`
        arrive in.  Next is the TrafficManager that call stands for.  An entity
        given neither still resolves -- to a TrafficManager with no client,
        shared and stateless, which answers what needs no CARLA call (whether a
        lane change has settled is arithmetic on this entity's own state) and
        reports the missing client for what does.  That is what such an entity
        did before the backend seam existed, and there is nothing else it could
        honestly mean.

        Each step tests for ``None`` rather than truthiness: a backend is a
        third party's object and may define ``__bool__`` or ``__len__``, and one
        that was injected must receive the intent whatever it reports.
        """
        if self._traffic_backend is not None:
            return self._traffic_backend
        if self._fallback_backend is not None:
            return self._fallback_backend
        return _clientless()
