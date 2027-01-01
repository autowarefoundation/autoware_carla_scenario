"""What drives the traffic of a run, and the vocabulary it answers.

A scenario has three kinds of vehicle in it, and only the first two are the
scenario's own:

* the **ego**, driven by its entity (TrafficManager, Autoware, a driver policy),
* the **authored NPCs** a scenario spawns in :meth:`BaseScenario.setup`,
* the **ambient traffic** that fills the rest of the road network.

A *traffic backend* owns the third kind outright and answers manoeuvre intents
asked of the second.  CARLA's TrafficManager is one such backend, and until this
module existed it was the only one -- reached directly from
:class:`~autoware_carla_scenario.ScenarioRunner` and from the entity mixin, which
is what made a microscopic traffic simulator (SUMO and the like) impossible to
put in its place.

The seam is the same one the package already uses for scenarios
(:mod:`autoware_carla_scenario.registry`) and for the ego
(``ego.entity``): a name, a factory, and a small interface whose methods the
runner calls at fixed points of the run.  Nothing here imports CARLA or any
traffic simulator, so the config layer and the editor can import it as cheaply as
they import :mod:`autoware_carla_scenario.scenario_config`.

Two rules keep the design honest, and both are enforced rather than hoped for:

**One authority per vehicle.**  A vehicle a backend owns is not autopiloted by
another, which is why :meth:`TrafficBackend.start` takes the actors it must keep
its hands off.

**An intent is not a mechanism.**  ``change_lane`` is what the *scenario* means;
``tm.force_lane_change`` and ``traci.vehicle.changeLane`` are what two backends
do about it.  Entities ask for the first and never name the second.
"""

from __future__ import annotations

import enum
import logging
import math
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Collection,
    List,
    Optional,
    Protocol,
    Tuple,
    runtime_checkable,
)

from ..constants import MIN_BACKGROUND_SPEED_KMH
from ..number_settings import finite_number_setting
from ..value_text import shown
from .context import TrafficContext
from .parameters import (
    BICYCLE_PARAMETER_BACKENDS,
    PEDESTRIAN_PARAMETER_BACKENDS,
    VEHICLE_PARAMETER_BACKENDS,
    BicycleParameters,
    PedestrianParameters,
    VehicleParameters,
)

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

    from ..coordinate.poses import Lanelet2Pose

logger = logging.getLogger(__name__)

#: The parameters of a backend that was given none: every field unset.
_NO_VEHICLE_PARAMETERS = VehicleParameters()
_NO_PEDESTRIAN_PARAMETERS = PedestrianParameters()
_NO_BICYCLE_PARAMETERS = BicycleParameters()

__all__ = [
    "refuse_u_turn",
    "LaneChangeDirection",
    "SimulationFidelity",
    "TurnDirection",
    "LaneChanging",
    "SettingSpeed",
    "TurningAtJunctions",
    "TrafficBackend",
    "warn_if_mesoscopic",
    "TrafficBackendError",
    "TrafficBackendUnavailable",
    "TrafficContext",
    "DrivenEntity",
    "WalkedEntity",
    "NullTrafficBackend",
]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class TrafficBackendError(RuntimeError):
    """A traffic backend could not do what the run needs of it."""

    def __init__(self, message: str) -> None:
        super().__init__(message)


class TrafficBackendUnavailable(TrafficBackendError):
    """A backend was selected that this installation cannot provide.

    Raised when the simulator behind a backend is not installed, so the message
    can name the extra that installs it.  Distinct from
    :class:`TrafficBackendError` because it is a setup problem, not a run
    problem, and it is raised before anything is spawned.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message)


# ---------------------------------------------------------------------------
# Background traffic: what every backend's spawn_background agrees on (#967)
# ---------------------------------------------------------------------------


#: How far, horizontally, from the centre of a driving lane a background
#: vehicle may be asked for and still be put on it, m; farther (a crosswalk, a
#: footway, a plaza) it is refused.  Every backend snaps the spot to its
#: nearest lane and measures it against this one value (#976).
BACKGROUND_MAX_OFFSET_M: float = 5.0


def check_background_speed(speed_kmh: float) -> float:
    """*speed_kmh* as a background vehicle's speed cap, in km/h.

    Raises:
        ValueError: If it is not a finite number (a bool or a string is
            none, #3290) or is below
            :data:`~autoware_carla_scenario.constants.MIN_BACKGROUND_SPEED_KMH`.
    """
    try:
        speed = finite_number_setting("speed_kmh", speed_kmh)
    except ValueError:
        speed = math.nan
    if not math.isfinite(speed) or speed < MIN_BACKGROUND_SPEED_KMH:
        raise ValueError(
            f"speed_kmh must be a finite speed of at least "
            f"{MIN_BACKGROUND_SPEED_KMH:g} km/h, not {shown(speed_kmh)}: it is the "
            "most a background vehicle drives at"
        )
    return speed


# ---------------------------------------------------------------------------
# The vocabulary
# ---------------------------------------------------------------------------


class LaneChangeDirection(enum.Enum):
    """Direction of a lane change.

    Defined with the traffic seam rather than in the action that asks for one:
    the action names an intent, and a backend is what knows what the intent
    means to whatever is driving.  The ``traffic`` package re-exports it, which is
    where the actions, scenario authors and the editor reach it.
    """

    LEFT = "left"
    RIGHT = "right"

    def to_carla_bool(self) -> bool:
        """Convert to the boolean expected by ``TrafficManager.force_lane_change``.

        CARLA convention: ``True`` -> right, ``False`` -> left.
        """
        return self is LaneChangeDirection.RIGHT


class TurnDirection(enum.Enum):
    """Direction of a turn at a junction."""

    LEFT = "left"
    RIGHT = "right"
    #: Straight on through the junction: what a vehicle left to choose for
    #: itself (the TrafficManager's autopilot) may not do.
    STRAIGHT = "straight"
    #: Turn round in the junction (#3608): through a path whose heading turns
    #: by at least ``U_TURN_MIN_DEG`` (165 degrees) along it, summed and net
    #: (a loop does not), whichever road it leads onto -- the map's, else one
    #: laid onto the lane running back beside the approach lane.  Not a backend's: :class:`~..actions.turn.TurnAction` lays the
    #: path itself (:class:`~..actions.junction_u_turn.JunctionUTurnAction`),
    #: so no backend's ``turn_at_junction`` is asked for it.
    U_TURN = "u_turn"


def refuse_u_turn(direction: TurnDirection, backend: str) -> None:
    """Refuse :attr:`TurnDirection.U_TURN` in *backend*'s ``turn_at_junction``.

    Raises:
        ValueError: For a U-turn: no traffic backend turns a vehicle round;
            :class:`~..actions.turn.TurnAction` does, laying the path itself
            (#3608).
    """
    if direction is TurnDirection.U_TURN:
        raise ValueError(
            f"{backend}: turn_at_junction cannot make a U-turn; no traffic "
            "backend turns a vehicle round -- TurnAction(direction=U_TURN) "
            "lays the path itself (JunctionUTurnAction)"
        )


class SimulationFidelity(enum.Enum):
    """How finely a traffic backend simulates a vehicle at the moment.

    A backend may simulate the traffic far from anything that matters at a
    coarser level than the traffic near it, because nobody there can see the
    difference and the run is cheaper for it.  Two levels, named as traffic
    engineering names them:

    * **Microscopic** -- each vehicle on its own lane, following its leader and
      changing lanes, and present in CARLA as an actor.  Every vehicle is this
      under a backend with one level, which is all of them but one.
    * **Mesoscopic** -- the vehicle is a place in a queue on a road: when it
      reaches the end of the road is modelled, where on it is not, and it is
      *not* in the CARLA world.  An entity that is mesoscopic has no actor
      (``entity.actor`` is ``None``) until its backend makes it microscopic
      again.
    """

    MICROSCOPIC = "microscopic"
    MESOSCOPIC = "mesoscopic"


#: Role names of the entities a traffic backend simulates mesoscopically now
#: (kept by :meth:`TrafficBackend._mark_fidelity`), and those a lookup of their
#: actor has been warned about since they became mesoscopic.
_MESOSCOPIC_ROLES: set[str] = set()
_WARNED_ROLES: set[str] = set()


def warn_if_mesoscopic(role_name: str) -> bool:
    """Whether *role_name* names an entity a backend simulates mesoscopically.

    Called by a lookup that found no actor for *role_name*: such an entity has
    none while it is far, which is not the entity being gone, and a condition
    that reads it reads nothing.  Says so in a warning, the first time after
    the entity became mesoscopic.
    """
    if role_name not in _MESOSCOPIC_ROLES:
        return False
    if role_name not in _WARNED_ROLES:
        _WARNED_ROLES.add(role_name)
        logger.warning(
            "%s has no actor: its traffic backend simulates it mesoscopically "
            "while it is far, out of CARLA. A condition reading it reads "
            "nothing meanwhile; check entity.simulation_fidelity, or call "
            "entity.require_microscopic(world) to bring it back.",
            role_name,
        )
    return True


#: Deceleration a crossing vehicle plans to slow at for what is in its way, m/s².
CROSSING_DECEL_MPS2 = 3.0
#: Gap kept to what is in the way of a crossing, bumper to bumper, m.
CROSSING_GAP_M = 3.0
#: Clearance beyond the two vehicles' widths for one to count as in the way, m.
CROSSING_LATERAL_MARGIN_M = 0.3


def crossing_safe_speed(
    ahead_m: float,
    beside_m: float,
    offset_m: float,
    half_length_m: float,
    half_width_m: float,
    other_half_length_m: float,
    other_half_width_m: float,
    other_speed_mps: float,
) -> float:
    """The speed (m/s) a vehicle crossing to the next lane can slow from to that
    of another vehicle, at :data:`CROSSING_DECEL_MPS2`; negative when the other
    is not in the way of the crossing.

    Neither simulator's following looks along the way a stretched crossing goes:
    the TrafficManager's looks along the lane it goes to, SUMO's along the width
    the vehicle takes up now.  What is in the way is what is ahead and overlaps
    the band between the vehicle and the centre of the lane it goes to.

    Args:
        ahead_m: From the vehicle's centre to the other's, along the lane.
        beside_m: From the vehicle's centre to the other's, across the lane,
            positive to the right.
        offset_m: How far the vehicle is to the right of the centre of the lane
            it goes to.
        half_length_m: The vehicle's half length.
        half_width_m: The vehicle's half width.
        other_half_length_m: The other's half length.
        other_half_width_m: The other's half width.
        other_speed_mps: The other's speed along the lane.
    """
    if ahead_m <= 0.0:
        return -1.0
    band_left = min(0.0, -offset_m) - half_width_m - CROSSING_LATERAL_MARGIN_M
    band_right = max(0.0, -offset_m) + half_width_m + CROSSING_LATERAL_MARGIN_M
    if (
        beside_m + other_half_width_m < band_left
        or beside_m - other_half_width_m > band_right
    ):
        return -1.0
    gap = max(ahead_m - half_length_m - other_half_length_m - CROSSING_GAP_M, 0.0)
    return math.sqrt(max(other_speed_mps, 0.0) ** 2 + 2.0 * CROSSING_DECEL_MPS2 * gap)


@runtime_checkable
class LaneChanging(Protocol):
    """What :class:`~autoware_carla_scenario.actions.lane_change.LaneChangeAction`
    needs of an entity.

    Stated as a protocol rather than a base class because the action does not
    care what performs the manoeuvre -- only that something can be asked for one
    and asked whether it is done.
    """

    def change_lane(
        self,
        world: "carla.World",
        direction: "LaneChangeDirection",
        start_after_m: float = 0.0,
        lane_change_length_m: float = 0.0,
    ) -> bool:
        """Move one lane in *direction*; whether the request was taken up
        (:meth:`TrafficBackend.change_lane`)."""
        ...

    def lane_change_finished(self, world: "carla.World") -> bool:
        """Whether the manoeuvre has settled."""
        ...

    def cancel_lane_change(self, world: "carla.World") -> None:
        """Drop the manoeuvre if it is still to be carried out."""
        ...


@runtime_checkable
class SettingSpeed(Protocol):
    """What :class:`~autoware_carla_scenario.actions.set_speed.SetSpeedAction`
    needs of an entity.

    One call, and a target rather than a transition.  A rate-limited change is
    the action walking that target towards its goal a tick at a time, so a
    traffic model which is not the TrafficManager needs to understand only
    "drive at this speed" and never a transition model of its own.

    The corollary is that this seam carries no rate, so a backend cannot honour
    one natively however it drives: a rate is always walked by the action, and
    therefore always reissued.  What *is* this backend's business is whether an
    immediate target survives being sent once -- ``set_desired_speed`` holds the
    last value it was given, and a backend that keeps nothing says so through
    the action's *reissue* argument rather than here.
    """

    def set_desired_speed(self, world: "carla.World", speed_kmh: float) -> None:
        """Aim for *speed_kmh* from now on."""
        ...


@runtime_checkable
class TurningAtJunctions(Protocol):
    """What :class:`~autoware_carla_scenario.actions.turn.TurnAction` needs."""

    def turn_at_junction(
        self, world: "carla.World", direction: "TurnDirection", **kwargs: object
    ) -> None:
        """Go *direction* at the next junction ahead."""
        ...


class DrivenEntity:
    """What a backend's manoeuvres take as the *entity* they steer.

    The base of :class:`~autoware_carla_scenario.traffic.driven.BackendDriven`,
    which the entities mix in, and defined here rather than there because the
    interface below names it: it is the type of every *entity* parameter of
    :class:`TrafficBackend`.  It holds the one thing a backend keeps on a
    vehicle: the state of that vehicle's lane change.

    A backend reads the vehicle's ``actor`` and ``role_name`` where the entity
    has them (the entities define both) and tests for them with ``hasattr``,
    so a stand-in that lacks one is answered as a vehicle with no actor yet.
    """

    #: The lane a backend aimed this vehicle at, and the map it was read from.
    #: Written by whichever backend performs the lane change and read by
    #: whichever one judges it finished -- state of *this vehicle's* manoeuvre,
    #: so it lives on the vehicle: a backend is shared by the whole run, and the
    #: entity is the one thing there is exactly one of per manoeuvre.
    _lane_change_target: Optional[Tuple[int, int]] = None
    _lane_change_map: Optional["carla.Map"] = None
    #: The waypoint of that lane beside where the change was asked for, and
    #: the ``(road_id, lane_id)`` of every lane its successors reach within
    #: ``_lane_change_horizon_m``: lane ids are scoped to a road, so a vehicle
    #: that settles after the target lane has run onto the next road is on
    #: one of these, not on ``_lane_change_target``.  The keys are walked
    #: when first needed and again only when the vehicle is further on.
    _lane_change_waypoint: Optional["carla.Waypoint"] = None
    _lane_change_ahead: Optional[set[Tuple[int, int]]] = None
    _lane_change_horizon_m: float = 0.0
    #: The same for the lane the vehicle was on when the change was asked
    #: for: a lane both lead to (where they merge, or past a junction) is no
    #: sign the vehicle changed lane, so it counts only once the vehicle has
    #: been seen on a lane only the target leads to (``_lane_change_crossed``).
    _lane_change_origin: Optional["carla.Waypoint"] = None
    _lane_change_origin_ahead: Optional[set[Tuple[int, int]]] = None
    _lane_change_crossed: bool = False
    #: Whether the backend dropped the lane change it took up: one asked for
    #: after some driving that found no lane that way when it was to start
    #: (:meth:`TrafficBackend.lane_change_dropped`).  Cleared by the next
    #: request.
    _lane_change_dropped: bool = False

    #: How the backend driving this vehicle simulates it now
    #: (:class:`SimulationFidelity`).  Written by that backend alone, through
    #: :meth:`TrafficBackend._mark_fidelity`, and only once a change of level
    #: is complete: a vehicle reading ``MESOSCOPIC`` has no actor in the world,
    #: one reading ``MICROSCOPIC`` has one.  Read by anyone -- a condition about
    #: a vehicle that may leave the world asks this before its actor.
    simulation_fidelity: SimulationFidelity = SimulationFidelity.MICROSCOPIC

    def forget_lane_change(self) -> None:
        """Drop the lane change state, and the map it holds: a finished run's
        scenarios stay in the queue, and their entities with them."""
        self._lane_change_target = None
        self._lane_change_map = None
        self._lane_change_waypoint = None
        self._lane_change_ahead = None
        self._lane_change_horizon_m = 0.0
        self._lane_change_origin = None
        self._lane_change_origin_ahead = None
        self._lane_change_crossed = False
        self._lane_change_dropped = False

    def _replace_actor(self, actor: Optional["carla.Actor"]) -> bool:
        """Let a backend take this vehicle's actor out of the world, or give it
        a new one: *actor* is ``None`` when the vehicle becomes mesoscopic.

        Answers whether the entity accepted.  The base does not -- an entity
        that owns its actor in a way a backend cannot see (an ego with a
        bridge, a vehicle under a driver policy) must stay in the world -- so a
        backend keeps a vehicle microscopic unless its entity says otherwise.
        The entity only swaps the reference; spawning and destroying the actor
        is the backend's, which knows where the vehicle is.
        """
        return False


class WalkedEntity:
    """What a backend's pedestrian calls take as the *entity* they walk.

    The base of :class:`~autoware_carla_scenario.entity.pedestrian_entity.PedestrianEntity`,
    as :class:`DrivenEntity` is of the vehicles: the type of every *entity*
    parameter of :class:`TrafficBackend`'s pedestrian calls
    (:meth:`TrafficBackend.adopt_pedestrian`, :meth:`TrafficBackend.walk_straight`,
    :meth:`TrafficBackend.release_pedestrian`).  A backend keeps nothing on a
    pedestrian, so it holds nothing; it reads the walker's ``actor`` and
    ``role_name`` where the entity has them, as it reads a vehicle's.
    """


# ---------------------------------------------------------------------------
# The interface
# ---------------------------------------------------------------------------


class TrafficBackend:
    """Base class for whatever drives a run's traffic.

    Every method has a working default, so a backend implements only what it
    actually does: the lifecycle hooks are no-ops, and the manoeuvres report
    that they are not available.  That is deliberate -- a backend which cannot
    force a lane change should say so once, in a log line naming itself, rather
    than force every subclass to write the same refusal.

    The lifecycle mirrors the ego entity's hooks
    (:class:`~autoware_carla_scenario.entity.ego.EgoVehicle`), because the runner
    calls them side by side and one reading order is easier to follow than two:

    ===================== ==================================================
    ``prepare(context)``  Before ``setup()``; nothing is spawned yet.
    ``adopt(entity)``     As the ego and each authored NPC join the run.
    ``start(world)``      After warm-up, before the scenario clock starts.
    ``tick(world, t)``    Once per ``world.tick()``, beside ``ego.on_tick``.
    ``close()``           During teardown, while the world is still alive.
    ===================== ==================================================

    Implementations must not raise out of :meth:`tick` or out of any manoeuvre:
    a traffic model that cannot do something is a warning, while an exception
    there would end a scenario that is otherwise perfectly valid.  :meth:`prepare`
    is the opposite -- it is the place to refuse loudly, before the run has cost
    anything.

    **One backend serves a whole queue.**  :class:`~autoware_carla_scenario.ScenarioQueue`
    builds one runner, so the real sequence over a batch is ``prepare ... close,
    prepare ... close``, with a different scenario -- and possibly a different
    map -- each time.  :meth:`close` is therefore the end of a *run*, not the end
    of the object: it must forget every vehicle the backend created and every
    entity it adopted, and leave the backend able to :meth:`prepare` again.

    **Level of detail is the backend's.**  A backend may simulate the vehicles
    far from what matters mesoscopically (:class:`SimulationFidelity`) and
    only those near it microscopically, as actors in CARLA.  The policy --
    which vehicles, how far -- is
    :class:`~autoware_carla_scenario.traffic.fidelity.MesoscopicConfig`, and a
    queue model any backend can run its far traffic on is
    :class:`~autoware_carla_scenario.traffic.mesoscopic.MesoscopicTraffic`;
    what the seam fixes is the entity's side: its flag says which level it is
    at, only the backend writes it (:meth:`_mark_fidelity`), and an entity
    leaves the world only if it agrees to (:meth:`DrivenEntity._replace_actor`).
    """

    #: The name this backend is selected by, and how it names itself in logs and
    #: in a run's result record.  Subclasses must set it.
    name: ClassVar[str] = "unnamed"
    #: Whether :meth:`close_lane` has said this backend cannot close a lane.
    _warned_lane_closure: bool = False
    #: Whether :meth:`set_lane_offset` has said this backend cannot keep one.
    _warned_lane_offset: bool = False
    #: What :meth:`set_vehicle_parameters` was given; ``None``: every default.
    _vehicle_parameters: Optional[VehicleParameters] = None
    #: What :meth:`set_pedestrian_parameters` was given; ``None``: every default.
    _pedestrian_parameters: Optional[PedestrianParameters] = None
    #: What :meth:`set_bicycle_parameters` was given; ``None``: every default.
    _bicycle_parameters: Optional[BicycleParameters] = None
    #: The parameters the run started with, while an override changed them;
    #: :meth:`_restore_parameters` puts them back when the run closes.
    _configured_vehicles: Optional[VehicleParameters] = None
    _configured_pedestrians: Optional[PedestrianParameters] = None
    _configured_bicycles: Optional[BicycleParameters] = None
    _overridden: bool = False

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------

    def supported_vehicle_parameters(self) -> set[str]:
        """The :class:`~autoware_carla_scenario.traffic.parameters.VehicleParameters`
        fields this backend honours.

        What :data:`~autoware_carla_scenario.traffic.parameters.VEHICLE_PARAMETER_BACKENDS`
        says of this backend's :attr:`name`: none for a backend it does not
        name, which refuses every one set rather than run as if it had.  A
        backend from another package overrides this with the fields it applies.
        """
        return {
            field
            for field, backends in VEHICLE_PARAMETER_BACKENDS.items()
            if self.name in backends
        }

    def supported_pedestrian_parameters(self) -> set[str]:
        """The :class:`~autoware_carla_scenario.traffic.parameters.PedestrianParameters`
        fields this backend honours, as :meth:`supported_vehicle_parameters`
        (:data:`~autoware_carla_scenario.traffic.parameters.PEDESTRIAN_PARAMETER_BACKENDS`).
        """
        return {
            field
            for field, backends in PEDESTRIAN_PARAMETER_BACKENDS.items()
            if self.name in backends
        }

    def supported_bicycle_parameters(self) -> set[str]:
        """The :class:`~autoware_carla_scenario.traffic.parameters.BicycleParameters`
        fields this backend honours, as :meth:`supported_vehicle_parameters`
        (:data:`~autoware_carla_scenario.traffic.parameters.BICYCLE_PARAMETER_BACKENDS`).
        """
        return {
            field
            for field, backends in BICYCLE_PARAMETER_BACKENDS.items()
            if self.name in backends
        }

    def parameter_requirements(self) -> dict[str, str]:
        """The vehicle parameters this backend leaves out of
        :meth:`supported_vehicle_parameters` only because one of its options
        is not set, each with what to set: what an error names instead of the
        other backends.  None by default."""
        return {}

    def set_vehicle_parameters(self, parameters: VehicleParameters) -> None:
        """Drive the vehicles with *parameters* from the next :meth:`prepare` on.

        :func:`~autoware_carla_scenario.traffic.registry.build_backend` calls
        this with the ``traffic.vehicles`` node; a backend built in Python
        takes them in its constructor or here.

        Raises:
            TrafficParameterError: If a field is set that this backend does not
                support (:meth:`supported_vehicle_parameters`), naming the
                backends that do.  Raised before the run, as :meth:`prepare`
                refuses.
        """
        parameters.check_supported(
            self.name,
            self.supported_vehicle_parameters(),
            self.parameter_requirements(),
        )
        self._vehicle_parameters = parameters

    def set_pedestrian_parameters(self, parameters: PedestrianParameters) -> None:
        """Have the pedestrians behave as *parameters* say, from the next
        :meth:`prepare` on (the ``traffic.pedestrians`` node).

        Raises:
            TrafficParameterError: As :meth:`set_vehicle_parameters`, for
                :meth:`supported_pedestrian_parameters`.
        """
        parameters.check_supported(self.name, self.supported_pedestrian_parameters())
        self._pedestrian_parameters = parameters

    def set_bicycle_parameters(self, parameters: BicycleParameters) -> None:
        """Have the bicycles ride as *parameters* say, from the next
        :meth:`prepare` on (the ``traffic.bicycles`` node).

        Raises:
            TrafficParameterError: As :meth:`set_vehicle_parameters`, for
                :meth:`supported_bicycle_parameters`.
        """
        parameters.check_supported(self.name, self.supported_bicycle_parameters())
        self._bicycle_parameters = parameters

    @property
    def vehicle_parameters(self) -> VehicleParameters:
        """The parameters this backend drives vehicles with (every field
        ``None`` when none were set)."""
        if self._vehicle_parameters is None:
            return _NO_VEHICLE_PARAMETERS
        return self._vehicle_parameters

    @property
    def pedestrian_parameters(self) -> PedestrianParameters:
        """The parameters of this backend's pedestrians (every field ``None``
        when none were set)."""
        if self._pedestrian_parameters is None:
            return _NO_PEDESTRIAN_PARAMETERS
        return self._pedestrian_parameters

    @property
    def bicycle_parameters(self) -> BicycleParameters:
        """The parameters of this backend's bicycles (every field ``None``
        when none were set)."""
        if self._bicycle_parameters is None:
            return _NO_BICYCLE_PARAMETERS
        return self._bicycle_parameters

    # ------------------------------------------------------------------
    # Parameters changed during a run
    # ------------------------------------------------------------------

    def _remember_parameters(self) -> None:
        """Keep the run's own parameters before an override changes them: one
        backend serves a whole queue, and the next run starts from its config,
        not from where this one's actions left it."""
        if not self._overridden:
            self._overridden = True
            self._configured_vehicles = self._vehicle_parameters
            self._configured_pedestrians = self._pedestrian_parameters
            self._configured_bicycles = self._bicycle_parameters

    def _restore_parameters(self) -> None:
        """Put back what :meth:`_remember_parameters` kept; :meth:`close` calls it."""
        if self._overridden:
            self._overridden = False
            self._vehicle_parameters = self._configured_vehicles
            self._pedestrian_parameters = self._configured_pedestrians
            self._bicycle_parameters = self._configured_bicycles

    def supported_vehicle_overrides(self) -> set[str]:
        """The vehicle parameters this backend can change during a run
        (:meth:`override_vehicle_parameters`).

        None by default: a backend that cannot refuses the
        :class:`~autoware_carla_scenario.TrafficParametersAction` that asks,
        when it is registered, rather than leave the run as it was.
        """
        return set()

    def supported_pedestrian_overrides(self) -> set[str]:
        """The pedestrian parameters this backend can change during a run
        (:meth:`override_pedestrian_parameters`); none by default."""
        return set()

    def supported_bicycle_overrides(self) -> set[str]:
        """The bicycle parameters this backend can change during a run
        (:meth:`override_bicycle_parameters`); none by default."""
        return set()

    def override_vehicle_parameters(
        self, world: "carla.World", overrides: VehicleParameters
    ) -> None:
        """Change the vehicles' parameters from now on: the fields *overrides*
        sets replace the ones the run had, and every vehicle draws its value
        of them again.

        Only the fields of :meth:`supported_vehicle_overrides` reach here; the
        action checked them when it was registered.
        """
        logger.warning("%s: cannot change vehicle parameters during a run", self.name)

    def override_entity_parameters(
        self, world: "carla.World", overrides: VehicleParameters, entity: DrivenEntity
    ) -> None:
        """Give *entity*'s vehicle alone a new draw of the fields *overrides*
        sets; the run's parameters stay as they were."""
        logger.warning(
            "%s: cannot change a vehicle's parameters during a run", self.name
        )

    def set_emergency(self, entity: DrivenEntity, active: bool) -> None:
        """Have *entity*'s vehicle drive as an emergency vehicle on a call
        (*active*: its siren on) or as one off duty, from now on.

        On a call it goes through red lights and past stop signs, and a
        backend whose own traffic can make way for it (SUMO's rescue lane)
        has that traffic make way; off duty it drives as the run's other
        vehicles do.  The entity switches the lights itself
        (:class:`~autoware_carla_scenario.entity.EmergencyVehicleEntity`);
        this is the driving.  May be called before the run starts, for a
        vehicle on a call from its spawn.

        Nothing by default, with a warning: a backend that cannot leaves the
        vehicle driving as it did.
        """
        if active:
            logger.warning(
                "%s: cannot drive %s as an emergency vehicle; it drives as before",
                self.name,
                _entity_name(entity),
            )

    def take_lights(self, entity: DrivenEntity, bits: int = 0) -> None:
        """The scenario switches *entity*'s vehicle's lights itself from now
        on, to the end of the run: a backend that lights the vehicles it
        drives (the TrafficManager's headlights at night) stops lighting this
        one, so it does not undo what the scenario set.  *bits* are the light
        state bits the scenario is about to set: a backend that switches off
        what it left on (a brake light, an indicator) leaves those to it.

        Called as an action takes the vehicle's lighting domain for lights a
        backend may switch (:func:`~autoware_carla_scenario.utils.vehicles.traffic_manager_light_bits`):
        a :class:`~autoware_carla_scenario.actions.VehicleLightsAction`, a
        :class:`~autoware_carla_scenario.actions.TurnIndicatorAction`.  Nothing
        by default: a backend that does not light its vehicles has nothing to
        give up.
        """

    def override_pedestrian_parameters(
        self, world: "carla.World", overrides: PedestrianParameters
    ) -> None:
        """Change the pedestrians' parameters from now on, as
        :meth:`override_vehicle_parameters` does the vehicles'."""
        logger.warning(
            "%s: cannot change pedestrian parameters during a run", self.name
        )

    def override_bicycle_parameters(
        self, world: "carla.World", overrides: BicycleParameters
    ) -> None:
        """Change the bicycles' parameters from now on, as
        :meth:`override_vehicle_parameters` does the vehicles'."""
        logger.warning("%s: cannot change bicycle parameters during a run", self.name)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def check_output_dir(self, output_dir: Path) -> None:
        """Refuse an output directory this backend cannot write its run
        outputs under, before anything starts.

        :class:`~autoware_carla_scenario.ScenarioQueue` calls it with its
        ``output_dir`` before it starts CARLA, so that a directory the backend
        could never use refuses the batch then, not once the world is loaded
        (the ``sumo`` backend refuses one with a comma, #3366).  The default
        accepts any.

        Args:
            output_dir: The directory each run's outputs are written under
                (:attr:`TrafficContext.output_dir`).

        Raises:
            ValueError: naming the directory and why it is refused.
        """

    def prepare(self, context: TrafficContext) -> None:
        """Get ready for the run described by *context*.

        Called before the scenario's ``setup()``, so a backend that cannot run
        -- a missing simulator, an unusable map -- raises
        :class:`TrafficBackendUnavailable` here and costs the run nothing.

        Args:
            context: The run this backend is joining.
        """

    def adopt(self, entity: DrivenEntity) -> None:
        """Take note of an entity the scenario owns.

        Called for the ego and for every entity registered with
        :meth:`~autoware_carla_scenario.scenario_base.BaseScenario.register_entity`.
        The vehicle stays the scenario's -- the backend does not spawn, drive or
        destroy it -- but a backend that simulates traffic elsewhere has to know
        it exists, because its own vehicles must react to it.

        Args:
            entity: The entity joining the run.
        """

    def entered(self, entity: Any, world: "carla.World") -> None:
        """Take note that *entity*, declared but not spawned until now
        (``pending``), has an actor: a spawn action brought it in, before
        :meth:`start` or after.  It was adopted (:meth:`adopt`,
        :meth:`adopt_pedestrian`) just before, with its actor, and a vehicle
        released (:meth:`release`), as one spawned hidden is kept off
        autopilot.  The base does nothing, which is right for a backend that
        reads the scenario's actors when it starts and never after.

        Args:
            entity: The vehicle or pedestrian entity now in the world.
            world: The CARLA world.
        """

    def start(
        self, world: "carla.World", *, skip_actor_ids: Collection[int] = ()
    ) -> None:
        """Begin driving traffic.

        Called after the warm-up ticks and the init phase, immediately before
        the scenario clock starts -- the point at which a vehicle is allowed to
        move for the first time.

        Args:
            world: The CARLA world.
            skip_actor_ids: Actors this backend must not touch, because
                something else drives them (an Autoware ego, a driver policy).
                This is the one-authority-per-vehicle rule, passed as data.
        """

    def tick(self, world: "carla.World", elapsed: float) -> None:
        """Advance the backend by one simulation step.

        Called once per ``world.tick()``, right after it. A backend that rides
        the CARLA tick (the TrafficManager does) has nothing to do here; one
        that drives a second simulator steps it exactly once, so the two clocks
        cannot drift.

        Args:
            world: The CARLA world.
            elapsed: Simulated seconds since the run began.
        """

    def close(self) -> None:
        """Release everything this backend created.

        Called during teardown while the world is still alive, and called even
        when the run failed, so it must be safe to call twice and safe to call
        after a failed :meth:`prepare`.
        """

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def describe(self) -> dict[str, Any]:
        """Return what drove this run, for the result record.

        Subclasses add their seed, their process version, whatever makes a run
        reproducible from its record alone.  The parameters that were set
        are there under ``vehicles``, ``pedestrians`` and ``bicycles``.
        """
        out: dict[str, Any] = {"backend": self.name}
        vehicles = self.vehicle_parameters.describe()
        if vehicles:
            out["vehicles"] = vehicles
        pedestrians = self.pedestrian_parameters.describe()
        if pedestrians:
            out["pedestrians"] = pedestrians
        bicycles = self.bicycle_parameters.describe()
        if bicycles:
            out["bicycles"] = bicycles
        return out

    # ------------------------------------------------------------------
    # Manoeuvres -- the intents entities delegate here
    # ------------------------------------------------------------------

    def change_lane(
        self,
        entity: DrivenEntity,
        world: "carla.World",
        direction: LaneChangeDirection,
        start_after_m: float = 0.0,
        lane_change_length_m: float = 0.0,
    ) -> bool:
        """Move *entity* one lane in *direction*.

        Returns ``False`` when the request is refused: nothing was asked of
        the vehicle, or what was asked will not happen (it has no lane that
        way), so no lane change will ever settle and
        :class:`~autoware_carla_scenario.actions.lane_change.LaneChangeAction`
        ends its run rather than hold the vehicle's lateral domain for the
        rest of the run (#2898).  ``True`` means the request was taken up,
        not that the lane change will be carried out: a backend may still
        not carry it out, and one asked for after some driving
        (*start_after_m*) is taken up before it is known whether there is a
        lane to change into then.

        Args:
            entity: The entity asking for the manoeuvre.
            world: The CARLA world.
            direction: Which way to go.
            start_after_m: How far to drive before starting to cross, m;
                ``0.0``: at once.
            lane_change_length_m: How far to drive while crossing, m; ``0.0``:
                as far as the backend takes.
        """
        self._unavailable("change_lane", entity)
        return False

    def lane_change_finished(self, entity: DrivenEntity, world: "carla.World") -> bool:
        """Whether *entity*'s lane change has settled.

        ``False`` from a backend that never starts one is the honest answer, and
        it is also OpenSCENARIO's behaviour: a manoeuvre that never completes
        never fires its reaction, and ending the run on a timer is the scenario
        timeout's job.
        """
        return False

    def lane_change_dropped(self, entity: DrivenEntity, world: "carla.World") -> bool:
        """Whether the backend dropped *entity*'s lane change after taking it
        up (:meth:`change_lane` answered ``True``): it will not be carried
        out, so it never settles, and
        :class:`~autoware_carla_scenario.actions.lane_change.LaneChangeAction`
        ends its run rather than hold the vehicle's lateral domain for the
        rest of the run, as it does for a refused one (#2898).  One asked
        for after some driving whose lane is not there when it is to start,
        for instance.

        ``False`` until the next :meth:`change_lane` for *entity* once it
        is ``True``.  The base drops nothing it took up.
        """
        return False

    def cancel_lane_change(self, entity: DrivenEntity, world: "carla.World") -> None:
        """Drop *entity*'s lane change that is still being carried out: the
        action that asked for it was stopped (#2430).

        A lane change asked for after some driving (``start_after_m``) or
        stretched over some (``lane_change_length_m``) is kept until it is
        done; without this, one whose action another overrode would still
        start later.  One that is done is left as it is, and so is a lane
        change the backend has already handed to whatever drives the vehicle.

        Must be safe to repeat, and to call for a vehicle with no lane change
        asked for.  The base does nothing, which is right for a backend that
        keeps no lane change to carry out later.
        """

    def set_desired_speed(
        self, entity: DrivenEntity, world: "carla.World", speed_kmh: float
    ) -> None:
        """Drive *entity* at *speed_kmh* from now on.

        The target only; a rate limit has already been applied by the caller,
        which walks the target from the vehicle's own speed and re-sends it,
        so a backend implements one call rather than a transition model of its
        own.

        Args:
            entity: The entity asking for the new speed.
            world: The CARLA world.
            speed_kmh: The speed to hold, in km/h.  Never negative.
        """
        self._unavailable("set_desired_speed", entity)

    def following_reach_m(
        self, entity: DrivenEntity, speed_mps: float
    ) -> Optional[float]:
        """How far ahead of *entity*'s front its driver takes over from the
        speed it was given, to follow a slower vehicle in its path, at
        *speed_mps*; ``None`` where no such distance applies.

        A driver that follows on its own terms brakes for the vehicle ahead
        however hard it takes once it is that close, whatever speed it was
        commanded, so a rate-limited change of speed
        (:class:`~autoware_carla_scenario.actions.set_speed.SetSpeedAction`)
        can only keep its rate in front of a slower vehicle if the change is
        done before then.  The base answers ``None``: a driver that keeps its
        own deceleration limits when it follows (SUMO's) needs no such help.
        """
        return None

    def turn_at_junction(
        self,
        entity: DrivenEntity,
        world: "carla.World",
        direction: TurnDirection,
        **kwargs: Any,
    ) -> None:
        """Send *entity* *direction* at the next junction ahead.

        Raises:
            ValueError: For :attr:`TurnDirection.U_TURN` (:func:`refuse_u_turn`).
        """
        refuse_u_turn(direction, type(self).__name__)
        self._unavailable("turn_at_junction", entity)

    def follow_route(
        self, entity: DrivenEntity, world: "carla.World", stops: List["Lanelet2Pose"]
    ) -> None:
        """Drive *entity* along the route through *stops* -- where it is, its
        waypoints, its goal, on the Lanelet2 map -- through every junction as
        planned; see ``docs/traffic_backends.md``."""
        self._unavailable("follow_route", entity)

    def set_lane_offset(
        self,
        entity: DrivenEntity,
        world: "carla.World",
        offset_m: float,
        *,
        ending_lane_change: bool = False,
    ) -> None:
        """Keep *entity* *offset_m* metres left of its lane's centre (acs's
        ``t``: positive left) from now on, along whatever route it drives,
        as a scenario_simulator_v2 NPC spawned with a lane offset does.
        *ending_lane_change*: the offset a lane change just asked for ends on
        (its ``target_lane_offset_m``), which a backend may hold until the
        crossing rather than move the vehicle there in its old lane first.

        Kept after a route ends, until the actor is gone or another offset is
        given.  The base cannot: it says so once, in a warning, and the
        vehicle drives on its lane's centre.
        """
        del ending_lane_change
        if not self._warned_lane_offset:
            self._warned_lane_offset = True
            logger.warning(
                "%s: %r cannot keep a vehicle off its lane's centre; %s drives "
                "on the centre",
                type(self).__name__,
                self.name,
                _entity_name(entity),
            )

    def end_route(self, entity: DrivenEntity, world: "carla.World") -> None:
        """*entity*'s route (:meth:`follow_route`) is over: it arrived, or the
        action that gave it was stopped.  Whatever the route changed in how
        the vehicle drives -- its own lane changes turned off -- goes back to
        the run's settings.

        Must be safe to repeat, and to call for a vehicle given no route.  The
        base does nothing, which is right for a backend whose routes change
        nothing else.
        """

    def finish_at(
        self,
        entity: DrivenEntity,
        world: "carla.World",
        points: List["carla.Location"],
    ) -> bool:
        """Drive *entity*'s vehicle along *points* -- the rest of its route, its
        last the exact place it is to stop -- itself, and stop it there.
        ``False`` (the default) when the backend cannot: the caller asks for
        no speed instead, and it stops where its driver puts it."""
        return False

    def release(self, entity: DrivenEntity, world: "carla.World") -> None:
        """Stop driving *entity*: something else has taken it over.

        Called when a scenario action drives the vehicle itself -- a
        :class:`~autoware_carla_scenario.actions.RoutingAction` puts it
        on a trajectory every tick, and a backend still steering it would undo
        that on every one.  The one-authority-per-vehicle rule that
        ``skip_actor_ids`` states at :meth:`start`, applied during the run.

        Must hold whether it arrives before or after :meth:`start`, and must be
        safe to repeat.  The base does nothing, which is right for a backend
        that never drives the scenario's vehicles.

        Args:
            entity: The entity being taken over.
            world: The CARLA world.
        """

    def resume(self, entity: DrivenEntity, world: "carla.World") -> None:
        """Drive *entity* again: what took it over (:meth:`release`) is done.

        Called when a scenario action that drove the vehicle itself hands it
        back -- an adversarial manoeuvre over, the vehicle rejoins traffic
        from wherever the action left it.  Undoes :meth:`release`, and like
        it must hold before or after :meth:`start` and be safe to repeat; an
        entity never released is left as it is.  The base does nothing, which
        is right for a backend that never drives the scenario's vehicles.

        Args:
            entity: The entity handed back.
            world: The CARLA world.
        """

    # ------------------------------------------------------------------
    # The scenario's pedestrians
    # ------------------------------------------------------------------

    def adopt_pedestrian(self, entity: WalkedEntity) -> None:
        """Take note of a pedestrian the scenario owns.

        Called for every pedestrian registered with
        :meth:`~autoware_carla_scenario.scenario_base.BaseScenario.register_pedestrian`,
        before :meth:`start`.  As with :meth:`adopt`, the walker stays the
        scenario's: the backend does not spawn or destroy it.  A backend that
        walks pedestrians (:meth:`walk_straight`) takes it on at :meth:`start`.

        Args:
            entity: The pedestrian joining the run.
        """

    def walk_straight(
        self, entity: WalkedEntity, speed_ms: float, yaw_deg: Optional[float] = None
    ) -> bool:
        """Walk *entity* on at *speed_ms* the way it faces -- or along
        *yaw_deg*, a CARLA yaw in degrees, when given -- if this backend walks
        it; *speed_ms* zero stops it where it is.

        Answers whether it did.  ``False`` leaves the walk to the entity, which
        walks its walker straight ahead itself (``carla.WalkerControl``): what
        the base answers, since a backend that walks no pedestrians -- the
        TrafficManager, which has none -- has nothing to send the walk to.

        Args:
            entity: The pedestrian a
                :class:`~autoware_carla_scenario.actions.WalkStraightAction`
                names.
            speed_ms: Walking speed in metres per second.
            yaw_deg: The way to walk; ``None`` is the way the walker faces.
        """
        del yaw_deg
        return False

    def release_pedestrian(self, entity: WalkedEntity, world: "carla.World") -> None:
        """Stop walking *entity*: a scenario action moves it itself.

        :meth:`release` for a pedestrian: a
        :class:`~autoware_carla_scenario.actions.RoutingAction` (an
        adversity among them) puts the walker on its path every tick.  Must
        hold before or after :meth:`start` and be safe to repeat.  The base does
        nothing, which is right for a backend that walks no pedestrians.

        Args:
            entity: The pedestrian being taken over.
            world: The CARLA world.
        """

    def remove_walker(self, world: "carla.World", actor: "carla.Actor") -> bool:
        """Let go of the walker *actor* for good: the caller destroys it next.

        For a walker no entity stands for (a fallen one,
        :class:`~autoware_carla_scenario.collision_events.CollisionEventMonitor`):
        a backend that put it in the world forgets it, and does not put it
        back.  Whether it was this backend's.  The base owns no walkers.

        Args:
            world: The CARLA world.
            actor: The walker leaving the world.
        """
        return False

    # ------------------------------------------------------------------
    # Level of detail -- microscopic near what matters, mesoscopic elsewhere
    # ------------------------------------------------------------------

    def require_microscopic(self, entity: DrivenEntity, world: "carla.World") -> bool:
        """Make *entity* microscopic now, for something that needs its actor.

        For an action that is about to drive the vehicle itself or read its
        actor: a mesoscopic vehicle has none.  Answers whether *entity* is
        microscopic afterwards.  The base has one level, so the answer is the
        entity's flag; a backend with two brings the vehicle back into the
        world here, where its mesoscopic model has it, and keeps it there for
        the rest of the run -- whatever needed the actor may hold on to it.

        Args:
            entity: The entity that must be in the world.
            world: The CARLA world.
        """
        return entity.simulation_fidelity is SimulationFidelity.MICROSCOPIC

    def fidelity_census(self) -> dict[str, int]:
        """How many vehicles this backend simulates at each level now.

        Keyed by :class:`SimulationFidelity` value, and counting every vehicle
        the backend simulates -- its own traffic as well as the scenario's.
        Empty from a backend that does not keep the count.
        """
        return {}

    def _mark_fidelity(
        self, entity: DrivenEntity, fidelity: SimulationFidelity
    ) -> None:
        """Record that *entity* is simulated at *fidelity* from now on.

        The one writer of :attr:`DrivenEntity.simulation_fidelity`.  Called by
        a backend once a change of level is complete -- the actor destroyed
        and the entity's reference dropped (:meth:`DrivenEntity._replace_actor`),
        or a new actor spawned and handed over -- never before, so the flag
        and ``entity.actor`` always agree.
        """
        entity.simulation_fidelity = fidelity
        # What a lookup of the entity's actor by role name asks
        # (warn_if_mesoscopic): kept here, the one writer of the flag.
        if hasattr(entity, "role_name"):
            role_name = entity.role_name
            if role_name is not None:
                name = str(role_name)
                if fidelity is SimulationFidelity.MESOSCOPIC:
                    _MESOSCOPIC_ROLES.add(name)
                else:
                    _MESOSCOPIC_ROLES.discard(name)
                    _WARNED_ROLES.discard(name)

    # ------------------------------------------------------------------
    # Background traffic -- vehicles no scenario entity stands for
    # ------------------------------------------------------------------

    def spawn_background(
        self,
        world: "carla.World",
        transform: "carla.Transform",
        *,
        speed_kmh: float,
        blueprint: Optional[str] = None,
    ) -> Optional[str]:
        """Put one background vehicle on the road and let this backend drive it.

        Background traffic is what :class:`~autoware_carla_scenario.TrafficSourceAction`
        asks for: vehicles no scenario entity stands for, driven by the traffic
        model like any other traffic.  May be called before :meth:`start` --
        during the scenario's initialization -- as well as during the run.

        Args:
            world: The CARLA world.
            transform: Where, as a ``carla.Transform`` on a driving lane.
                Each backend puts the vehicle on its nearest driving lane,
                facing along it, and refuses a spot farther than
                :data:`BACKGROUND_MAX_OFFSET_M` from one.
            speed_kmh: The speed it drives at, in km/h.  On the
                TrafficManager it is the vehicle's exact desired speed, which
                LibCarla does not cap by the road's speed limit; on SUMO it is
                a cap (``setMaxSpeed``), under the lane's limit times the
                vehicle's speed factor.  No draw of ``speed_factor`` lifts or
                replaces it on either.  It also enters at no more than this.
                Finite and at least
                :data:`~autoware_carla_scenario.constants.MIN_BACKGROUND_SPEED_KMH`
                (:func:`check_background_speed`).
            blueprint: A CARLA vehicle blueprint, or ``None`` (or ``""``) for
                the backend's own.

        Returns:
            A handle naming the vehicle for :meth:`remove_background`, or
            ``None`` when it could not be placed (no lane there, the spot is
            taken, the backend has no traffic model).

        Raises:
            ValueError: If *speed_kmh* is not a speed a vehicle can be capped
                at (:func:`check_background_speed`), on every backend alike.
        """
        check_background_speed(speed_kmh)
        logger.warning(
            "%s: %r cannot create background traffic", type(self).__name__, self.name
        )
        return None

    def background_vehicles(
        self, world: "carla.World"
    ) -> dict[str, tuple[float, float, Optional[float]]]:
        """Every live background vehicle, by handle, at its CARLA
        ``(x, y, z)``: the elevation tells the road under an overpass from
        the one over it (:func:`~autoware_carla_scenario.coordinate.on_lanelet`).
        ``z`` is ``None`` where the backend does not know it -- a vehicle the
        SUMO backend's queue model holds, on a lane's 2D shape -- and the
        vehicle is then placed in plan view alone.  A vehicle
        :meth:`spawn_background` added that waits to enter the road (the SUMO
        backend's, while its spot is taken) is one too, at the place it was
        asked for: a source's ``max_vehicles`` and ``min_gap_m`` count it
        (#2082)."""
        return {}

    def remove_background(self, world: "carla.World", handle: str) -> None:
        """Take the background vehicle *handle* off the road."""

    def released_background(self, world: "carla.World") -> set[str]:
        """The handles of the background vehicles an adversity drives now:
        released (:meth:`release_actor`) and not resumed yet.  A sink or a
        construction zone leaves them be, so the adversity is not left
        driving a destroyed actor (#3419).  None by default."""
        return set()

    def background_actors(self, world: "carla.World") -> dict[str, "carla.Actor"]:
        """The CARLA actor of every background vehicle this backend drives in
        the world now, by its ``role_name``: what an adversity may take over
        for a while, by its actor (:meth:`release_actor`, #417).  None by
        default."""
        return {}

    def release_actor(self, world: "carla.World", actor: "carla.Actor") -> None:
        """Stop driving the background vehicle *actor*; the caller drives it
        now (:meth:`release` for a vehicle no entity stands for)."""

    def resume_actor(self, world: "carla.World", actor: "carla.Actor") -> None:
        """Drive the background vehicle *actor* again, from where it is now."""

    # ------------------------------------------------------------------
    # Lane closures -- a construction zone (#402)
    # ------------------------------------------------------------------

    def close_lane(
        self, world: "carla.World", transform: "carla.Transform"
    ) -> Optional[str]:
        """Keep this backend's traffic off the lane at *transform* until
        :meth:`reopen_lane`; a handle naming the closure, or ``None`` when
        this backend cannot close a lane (the default, with a warning once).

        Each call that returns a handle needs its own :meth:`reopen_lane`,
        even when it returns the handle of a lane closed already (two zones
        on one lane): the lane opens again only once every closure of it is
        reopened, so one owner clearing away cannot open it under another."""
        if not self._warned_lane_closure:
            self._warned_lane_closure = True
            logger.warning(
                "%s: %r cannot close a lane; its traffic may drive into the "
                "zone (a TrafficSinkAction there takes it off the road)",
                type(self).__name__,
                self.name,
            )
        return None

    def reopen_lane(self, world: Optional["carla.World"], handle: str) -> None:
        """Undo one :meth:`close_lane` that returned *handle*: the lane opens
        again when no other closure of it is left.  Called for each
        :meth:`close_lane`, once; a handle not closed is ignored."""

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _unavailable(self, what: str, entity: DrivenEntity) -> None:
        """Report an intent this backend cannot carry out, without raising."""
        logger.warning(
            "%s: %r cannot %s for %s; the vehicle keeps doing what it was doing",
            type(self).__name__,
            self.name,
            what,
            _entity_name(entity),
        )


def _entity_name(entity: DrivenEntity) -> str:
    """Return the most identifying name an entity has, for a log line."""
    # DrivenEntity itself has no role_name.
    if hasattr(entity, "role_name"):
        role_name = entity.role_name
        if role_name is not None:
            return str(role_name)
    return type(entity).__name__


def actor_destroyed(actor: "carla.Actor") -> bool:
    """Whether *actor* has been destroyed, by whatever destroyed it.

    Read off ``is_alive``, not a ``RuntimeError``: in LibCarla only the
    handle whose ``destroy()`` was called raises one.  Another handle to an
    actor the TrafficManager (a vehicle it removes after it stood too long)
    or the server destroyed reads a default snapshot -- at the origin,
    standing -- and only ``is_alive`` says it is gone (#2245).  A handle that
    raises reading it is gone too.
    """
    try:
        return not actor.is_alive
    except RuntimeError:
        return True


def entity_actor_gone(entity: object) -> bool:
    """Whether *entity* had an actor that is no longer in the world
    (:func:`actor_destroyed`): its entity stays registered with the dead
    handle, whose reads fail or come back at the origin.

    An entity with no actor yet is not gone.  An action handed one that is
    treats it as having no vehicle to command (#4239, #4405).
    """
    # The entity mixins declare no actor; the entities they are mixed into do.
    actor: Optional["carla.Actor"] = getattr(entity, "actor", None)
    if actor is None:
        return False
    return actor_destroyed(actor)


class NullTrafficBackend(TrafficBackend):
    """A run with no traffic model at all.

    Nothing is driven and no ambient vehicle is created: the only vehicles that
    move are the ones something else drives -- an Autoware ego, an ego under a
    driver policy, a vehicle a scenario steers itself.  It is the honest option
    for a test about one vehicle on an empty road, and the smallest possible
    proof that the seam is really a seam: selecting it changes the run without
    changing a line of the runner.

    An ego that expects to be *driven for* (``ego.entity=autopilot``, the
    default) will not move under this backend, so :meth:`start` says as much
    rather than leaving the run to die on its timeout with nothing in the log.
    """

    name: ClassVar[str] = "none"

    def start(
        self, world: "carla.World", *, skip_actor_ids: Collection[int] = ()
    ) -> None:
        """Drive nothing, and name what is being left undriven.

        A vehicle nobody drives is the point of this backend for an NPC and a
        trap for an ego that opted into being driven, and the two are
        indistinguishable from here -- so the honest thing is to report the
        count and let the log say why nothing moved.
        """
        skip = set(skip_actor_ids)
        undriven = [
            actor
            for actor in world.get_actors().filter("vehicle.*")
            if actor.id not in skip
        ]
        if undriven:
            logger.warning(
                "traffic backend %r drives nothing: %d vehicle(s) are left "
                "standing. An ego with ego.entity=autopilot is driven by the "
                "traffic backend and will not move under this one.",
                self.name,
                len(undriven),
            )
