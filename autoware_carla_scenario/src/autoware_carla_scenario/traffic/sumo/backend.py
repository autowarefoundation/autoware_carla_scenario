"""SUMO as a traffic backend.

SUMO runs in-process (libsumo, or TraCI when libsumo is missing) on the road
network of the world the run is in (:mod:`.network`), one SUMO step per CARLA
tick, with the step length set to the world's ``fixed_delta_seconds`` (or
several shorter ones per tick, with ``step_length_s``).  The
coupling follows TeraSim's CARLA co-simulation
(https://github.com/autowarefoundation/TeraSim, Apache-2.0); its adversarial
behaviour generation is left out -- that is what scenarios are for.

Every vehicle in the run falls in one of three groups:

* **Published** -- vehicles CARLA's side drives: an Autoware or policy-driven
  ego (the runner's ``skip_actor_ids``) and, by default
  (``scenario_vehicles=traffic_manager``), the scenario's own vehicles, which
  the TrafficManager backend this one composes drives exactly as the
  ``traffic_manager`` backend would.  Each is added to SUMO with SUMO's speed
  and lane-change control switched off, and moved to its CARLA pose every
  tick, so SUMO traffic sees it and reacts to it.  The scenario owns what it
  authored.
* **Driven** -- with ``scenario_vehicles=sumo``, the scenario's vehicles (its
  authored NPCs and an ego with ``ego.entity=autopilot``) are driven by SUMO
  instead: each is added to SUMO where it stands when the run starts, its CARLA
  actor follows its SUMO vehicle every tick, and its manoeuvres become TraCI
  calls.
* **Ambient** -- SUMO's own traffic (``randomTrips.py`` demand).  Each is
  mirrored into CARLA while it is in SUMO (and, with
  ``spawn_radius_m``/``max_vehicles``, near the ego), and destroyed when it
  leaves.

Pedestrians go both ways too: CARLA's are published into SUMO as persons
(``publish_walkers``), and SUMO's own (``pedestrians``) are mirrored into
CARLA as walkers while they are near the ego or a vehicle CARLA drives.  The
scenario's own pedestrians are published, like its vehicles, unless
``scenario_pedestrians=sumo``: then each is a SUMO person its walker follows,
which a ``WalkStraightAction`` walks straight on through TraCI
(:meth:`SumoTrafficBackend.walk_straight`).

Bicycles are SUMO vehicles of the class ``bicycle``.  SUMO's own
(``bicycles``) ride the carriageway and, on a network built with
``cycle_on_sidewalks``, the sidewalks too, and are mirrored into CARLA as
bicycles near the ego, with limits of their own.  A scenario's own vehicle
whose blueprint is a bicycle joins SUMO as one, published or driven like the
rest, and SUMO routes it where bicycles may go.  How SUMO's bicycles ride is
``bicycles``' own, not the drivers' parameters.

Motorcycles are SUMO vehicles of the class ``motorcycle``.  A scenario's own
vehicle whose blueprint is a motorcycle (:func:`is_motorcycle`, a
:class:`~autoware_carla_scenario.entity.MotorcycleEntity`) joins SUMO as one
of the run's motorcycle type, which has SUMO's defaults for the class,
published or driven like the rest; it rides the carriageway, with the drivers'
parameters, as a car does.

Emergency vehicles are SUMO vehicles of the class ``emergency`` with a
bluelight device.  A scenario's own vehicle whose blueprint is an emergency
vehicle's (:func:`is_emergency`, an
:class:`~autoware_carla_scenario.entity.EmergencyVehicleEntity`) joins SUMO as
one of the run's emergency type, published or driven like the rest.  Its
device is silent until it is on a call (:meth:`SumoTrafficBackend.set_emergency`):
then SUMO's vehicles near it make way (a rescue lane), and, when SUMO drives
it, it goes through red lights, still giving way at the junction.

Nothing joins the run that the run did not ask for: SUMO's own vehicles
(``ambient``), pedestrians (``pedestrians``) and bicycles (``bicycles``) are
off by default, so the road holds the scenario's vehicles and pedestrians, and
the background vehicles its traffic sources add (``TrafficSourceAction``).

With ``mesoscopic.enabled``, a driven or ambient vehicle far from every
published one (the ego among them) leaves SUMO for a mesoscopic queue model
(:mod:`..mesoscopic`) and CARLA for good measure: SUMO steps only the traffic
near what CARLA drives, and CARLA holds an actor only for that.  It is put back
into SUMO, and into CARLA, where the queue model has it once it comes near
again.  A scenario's own vehicle does this only with
``mesoscopic.scenario_vehicles``, and its entity's ``simulation_fidelity`` says
which it is at (:class:`..base.SimulationFidelity`).

How an actor follows its SUMO vehicle differs from TeraSim, which moves
physics-off actors: CARLA reports no velocity for those, so every speed
condition, and anything else reading ``get_velocity()``, would see parked cars.
Here the actor keeps its physics; each tick it is put where its SUMO vehicle
was at the start of the step and given SUMO's speed as a constant velocity
(``enable_constant_velocity``), which carries it to where SUMO is at the end of
the step.  Height, pitch and roll stay CARLA's, so the car sits on CARLA's road.

How SUMO's drivers behave is the run's
:class:`~autoware_carla_scenario.traffic.parameters.VehicleParameters`
(those :data:`~autoware_carla_scenario.traffic.parameters.VEHICLE_PARAMETER_BACKENDS`
gives ``sumo``): each vehicle SUMO drives is given them as it
departs, and the TrafficManager driving the scenario's vehicles is given the
ones it shares.  How its pedestrians walk is the run's
:class:`~autoware_carla_scenario.traffic.parameters.PedestrianParameters`:
SUMO's default pedestrian type is a distribution of types, each its own draw
of them, which every pedestrian of SUMO's own demand is.  Every numeric
parameter is drawn per vehicle and per pedestrian from its spread.  SUMO's own traffic sees only as far as the run's weather lets
its drivers see (``follow_visibility``, on by default,
:mod:`autoware_carla_scenario.visibility`): night, rain and fog hold each
vehicle to the speed its driver keeps in that distance -- the weather rules'
``sight_speed``, which reads the visibility, at the driver's own quantile,
scaled to its ``reaction_time_s`` and ``decel`` and never above the speed it
can stop from within it.  The TrafficManager follows it too
with ``follow_visibility: true``.

The CARLA coupling is one step behind SUMO, as in TeraSim: SUMO steps after
the world has ticked, and its new state is applied to the actors for the next
tick.
"""

from __future__ import annotations

import heapq
import logging
import math
import random
import subprocess
from pathlib import Path
from typing import IO, Any, ClassVar, Collection, Iterator, Optional, Union

from ...constants import EGO_ROLE_NAME
from ...entity_role import canonical_role_name
from ...coordinate.map_manager import run_carla_map
from ...utils.clearance import HIDDEN_BELOW_M, actor_box_centre
from ...utils.traffic_light import traffic_light_state_name
from ...utils.turn_indicator import (
    TurnIndicatorState,
    set_turn_indicators,
    turn_indicators_of,
    with_turn_indicators,
)
from ...utils.vehicles import (
    apply_physics_control,
    is_emergency_vehicle_type,
    wheel_unit_scale,
)
from ...visibility import world_visibility
from ...seed import SUMO_PARAMETERS_STREAM, SUMO_ROUTES_STREAM, derived_seed
from ...world_reset import episode_of
from ..base import (
    crossing_safe_speed,
    LaneChangeDirection,
    SimulationFidelity,
    TrafficBackend,
    TrafficBackendError,
    TrafficBackendUnavailable,
    TrafficContext,
    BACKGROUND_MAX_OFFSET_M,
    TurnDirection,
    actor_destroyed,
    check_background_speed,
    refuse_u_turn,
)
from ..config import TrafficManagerBackendConfig
from ..fidelity import FidelityCandidate, MesoscopicConfig, plan_fidelity
from ..parameters import (
    BICYCLE_BOUNDS,
    PEDESTRIAN_BOUNDS,
    VEHICLE_BOUNDS,
    BicycleParameters,
    PedestrianParameters,
    VehicleParameters,
)
from ..mesoscopic_engines import (
    MesoscopicEngineRequest,
    MesoscopicModel,
    build_mesoscopic_engine,
)
from .mesosim import (
    MesoRoads,
    drop_traci_connection,
    start_sumo,
    stop_sumo,
)
from ..traffic_manager import TrafficManagerBackend
from .config import SumoBackendConfig, check_sumo_output_dir
from .geometry import (
    Pose2D,
    box_centre_to_origin,
    carla_to_sumo,
    carla_xy_to_sumo,
    crossing_back_angle,
    nearest_by_distance,
    nearest_cut,
    origin_to_box_centre,
    sumo_to_carla,
    sumo_xy_to_carla,
)

# Re-exported: the backend's pure helpers live in .geometry
# (#2306); hybrid and the tests import them from here.
from .geometry import (
    _lane_step as _lane_step,
    _safe_weights_prefix as _safe_weights_prefix,
    _sight_cap as _sight_cap,
    _sumo_velocity as _sumo_velocity,
    _wrap,
    world_opendrive as world_opendrive,
)

# Re-exported: the lane change a vehicle was asked for, and the lateral
# limits of a stretched crossing, are .lane_change's.
from .lane_change import (
    _CROSSING_LATERAL_ACCEL_MPS2 as _CROSSING_LATERAL_ACCEL_MPS2,
    _CROSSING_MAX_LATERAL_SPEED_MPS as _CROSSING_MAX_LATERAL_SPEED_MPS,
    _LaneChangeRequest as _LaneChangeRequest,
)
from .network import (
    SignalTable,
    SumoNetwork,
    build_network,
    crossing_edges,
    generate_rides,
    generate_trips,
    generate_walks,
    sumo_home,
)

# Re-exported: what the backend's callers and tests import from it lives in
# .options (#1633).
from .options import (
    EMERGENCY_TYPE as EMERGENCY_TYPE,
    LANE_CHANGE_DURATION_S as LANE_CHANGE_DURATION_S,
    LANE_CHANGE_SETTLED_M as LANE_CHANGE_SETTLED_M,
    MOTORCYCLE_TYPE as MOTORCYCLE_TYPE,
    OUTPUT_SUFFIX as OUTPUT_SUFFIX,
    _BICYCLE_TYPE as _BICYCLE_TYPE,
    _EMERGENCY as _EMERGENCY,
    _LANE_CHANGE_MODE_DEFAULT as _LANE_CHANGE_MODE_DEFAULT,
    _LANE_CHANGE_MODE_EXTERNAL as _LANE_CHANGE_MODE_EXTERNAL,
    _LANE_CHANGE_MODE_STRATEGIC as _LANE_CHANGE_MODE_STRATEGIC,
    _PASSENGER as _PASSENGER,
    _SPEED_MODE_DEFAULT as _SPEED_MODE_DEFAULT,
    _SPEED_MODE_EXTERNAL as _SPEED_MODE_EXTERNAL,
    _SPEED_MODE_RIGHT_OF_WAY as _SPEED_MODE_RIGHT_OF_WAY,
    _SPEED_MODE_THROUGH_JUNCTION as _SPEED_MODE_THROUGH_JUNCTION,
    _SUMO_CLASSES as _SUMO_CLASSES,
    _merge_file_options as _merge_file_options,
    _net_lefthand as _net_lefthand,
    _net_offset as _net_offset,
    _sets_option as _sets_option,
    _with_siren as _with_siren,
    _write_scenario_types as _write_scenario_types,
    _write_type_distribution as _write_type_distribution,
    run_output_dir as run_output_dir,
    sumo_class_of,
)
from .physics_control import (
    longitudinal,
    lookahead_distance,
    pursuit_curvature,
    steer_command,
    to_vehicle_frame,
)
from .signal_states import (
    DARK_SIGNAL_STATES,
    carla_light_state,
    crossing_links,
    first_lanes,
    green_together,
    lane_edge,
    leading_claims,
    link_states,
    movement_links,
    permissive_links,
    program_state,
    restrictive_state,
    sumo_step,
    unfollowed_links,
    vehicle_links,
)

logger = logging.getLogger(__name__)

#: How far above the road a SUMO vehicle is spawned into CARLA (m), tried in
#: turn: the lowest CARLA takes, so it does not drop onto the road (#1003).
_SPAWN_LIFTS_M = (0.05, 0.2, 0.5)

__all__ = [
    "OUTPUT_SUFFIX",
    "SumoTrafficBackend",
    "is_bicycle",
    "is_emergency",
    "is_motorcycle",
    "run_output_dir",
]

#: How many edges ahead a turn looks for a junction offering it.
TURN_SEARCH_EDGES: int = 8
#: The spacing (m) of the points a route is matched to SUMO's edges along.
_ROUTE_STEP_M = 2.0
#: How far (m) from a route's point a lane of SUMO's may be to carry it.
_ROUTE_LANE_RADIUS_M = 3.0
#: How far (degrees) a lane may turn from a route's heading to carry it.
_ROUTE_HEADING_DEG = 60.0
#: How far (degrees) a background vehicle's lane may run from the heading it
#: was asked for, as the TrafficManager backend allows: beyond, it would face
#: the lane's traffic (#3448).
_BACKGROUND_HEADING_DEG = 90.0
#: How long (s) a vehicle stopped at its goal (finish_at) stands there.
_STAND_S = 1.0e6
#: How near (m) a pedestrian crossing's middle a person is on it.
_CROSSING_NEAR_M = 2.5
#: The deceleration (m/s²) a car SUMO drives is held to stopping at by
#: what stands in its way in CARLA (_guard_speed).
_GUARD_DECEL = 3.5
#: The gap (m) it keeps to that, and how far (m) ahead it always looks.
_GUARD_GAP_M = 1.5
_GUARD_LOOK_M = 6.0
#: Its own outline is looked along this much wider each side (m).
_GUARD_SIDE_M = 0.2
#: The pieces (m) of its path it is looked along in.
_GUARD_PIECE_M = 2.0
#: How long (s) a vehicle SUMO drives stands giving way to scenario vehicles
#: standing in its junction before it goes on through (_unstick_junctions).
_JUNCTION_WAIT_S = 2.0
# How often (s) a vehicle standing that long asks SUMO what holds it.
_JUNCTION_FOES_EVERY_S = 1.0
#: The pedestrian parameters a run can change: the walking speed and the gap
#: are set on each person, but ``jmDriveAfterRedTime`` only on a type, and
#: the types are written before SUMO starts.
_PEDESTRIAN_OVERRIDES = ("walking_speed_mps", "min_gap_m")
#: Vehicle parameter -> the TraCI setter that gives a vehicle its draw.
_VEHICLE_SETTERS = {
    "speed_factor": "setSpeedFactor",
    "min_gap_m": "setMinGap",
    "accel": "setAccel",
    "decel": "setDecel",
    "reaction_time_s": "setTau",
    "imperfection": "setImperfection",
    "max_lateral_speed_mps": "setMaxSpeedLat",
}
#: Vehicle parameter -> the lane-change model parameter that gives a vehicle
#: its draw, for one with no setter of its own (``laneChangeModel.<name>``).
_LANE_CHANGE_MODEL_PARAMETERS = {"max_lateral_accel": "lcAccelLat"}
#: How many pedestrian types, each its own draw of the pedestrian
#: parameters, SUMO's default pedestrian type is a distribution of.
PEDESTRIAN_TYPES = 100
#: The same for SUMO's default bicycle type, and the vType attribute each
#: bicycle parameter (``traffic.bicycles``) sets.
BICYCLE_TYPES = 100
#: How far (m) SUMO's vehicles react to an emergency vehicle on a call
#: (its bluelight device's ``reactiondist``; SUMO's default).  Off duty, 0:
#: none does.
EMERGENCY_REACTION_DIST_M = 25.0
_BLUELIGHT_REACTION = "device.bluelight.reactiondist"
#: The bicycle parameters a run can change, each set on every bicycle; the
#: speed (desiredMaxSpeed) and the red light only on a type, before the run.
_BICYCLE_SETTERS = {
    "accel": "setAccel",
    "decel": "setDecel",
    "min_gap_m": "setMinGap",
    "reaction_time_s": "setTau",
    "imperfection": "setImperfection",
    "max_lateral_speed_mps": "setMaxSpeedLat",
}
_BICYCLE_ATTRIBUTES = {
    "max_speed_mps": "maxSpeed",
    "accel": "accel",
    "decel": "decel",
    "min_gap_m": "minGap",
    "reaction_time_s": "tau",
    "imperfection": "sigma",
    "max_lateral_speed_mps": "maxSpeedLat",
    "red_light_violation_s": "jmDriveAfterRedTime",
}
#: SUMO connection directions that count as each turn, by TurnDirection value.
_TURNS = {"left": ("l", "L"), "right": ("r", "R"), "straight": ("s",)}
#: How the run's own vehicles look in sumo-gui, apart from SUMO's traffic.
_PUBLISHED_COLOR = (220, 30, 40, 255)
#: The role name of an ambient SUMO vehicle's (or person's) CARLA mirror
#: begins with this, then its SUMO id.
_MIRROR_PREFIX = "sumo:"
_DRIVEN_COLOR = (30, 90, 220, 255)
#: TraCI's variable of a signal's state string (``TL_RED_YELLOW_GREEN_STATE``).
_TL_RED_YELLOW_GREEN_STATE = 0x20
#: How far a light's movement is followed through its junction (m), in steps of
#: :data:`_MOVEMENT_STEP_M`, to where it leaves it.
_MOVEMENT_LENGTH_M = 200.0
_MOVEMENT_STEP_M = 2.0
#: How far from the SUMO lane it leads onto a light's movement may leave its
#: junction (m) and still be matched to it (:func:`.signal_states.movement_links`).
_MOVEMENT_EXIT_M = 5.0
#: How much further from a link's lanes than the nearest one a light's movement
#: may leave its junction and still switch the link with it (m;
#: :func:`.signal_states.leading_claims`): the other heads of one movement,
#: whose stop waypoints are the same.
_MOVEMENT_SLACK_M = 0.01
#: moveToXY's keepRoute for a person: placed exactly where it is (2), on
#: whatever lane is there whoever may use it (4).  Without the 4 a pedestrian
#: crossing the road is put on the nearest footway, where no vehicle sees it.
_KEEP_ROUTE_ANYWHERE = 2 | 4
#: The length SUMO is told a background vehicle has (``setLength`` when it is
#: added; SUMO's own default is 5 m) until an actor of its blueprint has
#: stood in CARLA, whose length it is given from then on (#4423), m, and how
#: many junctions its route runs through.
_BACKGROUND_LENGTH_M = 4.6
#: How close a SUMO vehicle's length must be to its mirror's to count as
#: given it, m, and how far short of its lane's end its bumper is moved at
#: most to give it, m (:meth:`SumoTrafficBackend._take_mirror_length`).
_LENGTH_TOLERANCE_M = 1e-3
_LANE_END_MARGIN_M = 0.01
_BACKGROUND_ROUTE_EDGES = 40
#: How far from a pedestrian an edge to add its person on is looked for, m.
_PERSON_EDGE_RADIUS_M = 50.0
#: How far a pedestrian none was found near walks before one is looked for
#: again, m.
_PERSON_EDGE_RETRY_M = 1.0
#: The label of SUMO's TraCI connection: traci's own default, the one its
#: module-level functions use.
_TRACI_LABEL = "default"


def _is_gui(binary: str) -> bool:
    """Whether *binary* is sumo-gui (``sumo-gui``, ``sumo-gui.exe``, a path
    to either), which shows the run in a window."""
    return Path(binary).name.lower().startswith("sumo-gui")


def _headless(binary: str) -> str:
    """*binary*, or the plain ``sumo`` beside it when it is sumo-gui: what
    SUMO's mesoscopic model runs, which has no window to show (#2637)."""
    if not _is_gui(binary):
        return binary
    path = Path(binary)
    name = "sumo" + path.name[len("sumo-gui") :]
    if path.parent == Path("."):
        return name
    return str(path.with_name(name))


def _load_traci(use_libsumo: bool) -> Any:
    if use_libsumo:
        try:
            import libsumo  # noqa: PLC0415

            return libsumo
        except ImportError:
            logger.warning("libsumo is not installed; running SUMO through TraCI")
    try:
        import traci  # noqa: PLC0415

        return traci
    except ImportError as exc:
        raise TrafficBackendUnavailable(
            "SUMO's Python bindings are not installed: install the `sumo` extra "
            "(autoware-carla-scenario[sumo])"
        ) from exc


def _blueprint_attribute(actor: Any, name: str) -> str:
    """The CARLA vehicle *actor*'s blueprint attribute *name*, lower case;
    empty for an actor without one."""
    try:
        return str(actor.attributes.get(name, "")).lower()
    except Exception:  # noqa: BLE001 - an actor without attributes is a car
        return ""


def _base_type(actor: Any) -> str:
    """The CARLA vehicle *actor*'s blueprint ``base_type``, lower case."""
    return _blueprint_attribute(actor, "base_type")


def is_bicycle(actor: Any) -> bool:
    """Whether the CARLA vehicle *actor* is a bicycle: its blueprint's
    ``base_type`` says so, as CARLA's bicycles' do."""
    return _base_type(actor) == "bicycle"


def is_motorcycle(actor: Any) -> bool:
    """Whether the CARLA vehicle *actor* is a motorcycle: its blueprint's
    ``base_type`` says so, as CARLA's motorcycles' do."""
    return _base_type(actor) == "motorcycle"


def is_emergency(actor: Any) -> bool:
    """Whether the CARLA vehicle *actor* is an emergency vehicle: its
    blueprint's ``special_type`` says so (CARLA 0.9), or, with none, its id
    (CARLA 0.10; :func:`~autoware_carla_scenario.utils.vehicles.is_emergency_vehicle_type`)."""
    type_id = str(getattr(actor, "type_id", ""))
    return is_emergency_vehicle_type(
        type_id, _blueprint_attribute(actor, "special_type")
    )


def _turn_signal(signals: int) -> TurnIndicatorState:
    """The turn indicators of SUMO's ``vehicle.getSignals`` bits: 1 the right
    blinker, 2 the left, 4 the hazard lights."""
    right, left = bool(signals & 1), bool(signals & 2)
    if signals & 4 or (left and right):
        return TurnIndicatorState.HAZARD
    if left:
        return TurnIndicatorState.LEFT
    return TurnIndicatorState.RIGHT if right else TurnIndicatorState.OFF


def _sumo_class(actor: Any) -> tuple[str, str]:
    """The SUMO vehicle class and type the scenario's vehicle *actor* joins
    SUMO as: an emergency vehicle's whatever its body, else by its
    blueprint's ``base_type`` (:data:`_SUMO_CLASSES`)."""
    emergency = is_emergency(actor)
    return sumo_class_of(_base_type(actor), emergency)


def _parked(actor: Any) -> bool:
    """Whether *actor* is parked under the map, out of the world."""
    return float(actor.get_location().z) < HIDDEN_BELOW_M


def _runs_along(
    shape: Any, offset: float, heading: float, max_turn: float = _ROUTE_HEADING_DEG
) -> bool:
    """Whether the polyline *shape* runs within *max_turn* degrees of
    *heading* (degrees) at *offset* metres along it (its last segment past
    its end)."""
    from sumolib.geomhelper import polyLength, rotationAtShapeOffset  # noqa: PLC0415

    # Just short of the end: sumolib has no rotation at the end itself
    # (rotationAtShapeOffset answers None there), where a point past the
    # lane's last vertex projects.
    end = max(polyLength(shape) - 1e-6, 0.0)
    rotation = rotationAtShapeOffset(shape, min(max(offset, 0.0), end))
    if rotation is None:
        return False
    turn = _wrap(math.degrees(rotation) - heading)
    return abs(turn) <= max_turn


class SumoTrafficBackend(TrafficBackend):
    """Traffic driven by SUMO, co-simulated with the CARLA world."""

    name: ClassVar[str] = "sumo"

    def __init__(
        self,
        config: Optional[SumoBackendConfig] = None,
        *,
        vehicles: Optional[VehicleParameters] = None,
        pedestrians: Optional[PedestrianParameters] = None,
        bicycles: Optional[BicycleParameters] = None,
    ) -> None:
        """Create the backend.

        Args:
            config: Backend options; defaults are used when omitted.
            vehicles: How SUMO's drivers behave; SUMO's defaults (and
                ``follow_visibility``) when omitted.
            pedestrians: How SUMO's pedestrians walk; SUMO's defaults when
                omitted.
            bicycles: How SUMO's bicycles ride; SUMO's defaults when omitted.

        Raises:
            TrafficParameterError: If *vehicles*, *pedestrians* or *bicycles*
                sets a field SUMO does not support.
        """
        self._config = config or SumoBackendConfig()
        #: Drives the scenario's own vehicles with scenario_vehicles=traffic_manager.
        self._tm = TrafficManagerBackend(
            TrafficManagerBackendConfig(port=self._config.tm_port)
        )
        self._traci: Any = None
        self._context: Optional[TrafficContext] = None
        self._network: Optional[SumoNetwork] = None
        # The walker blueprint SUMO's persons are mirrored as, once resolved
        # against the CARLA build (_walker_blueprint).
        self._walker_type: Optional[str] = None
        self._net: Any = None  # sumolib's view of the network, for routes
        self._offset: tuple[float, float] = (0.0, 0.0)
        #: A left-hand-traffic network: SUMO counts its lanes from the left
        #: kerb, and a lateral position is positive to the right (#2637).
        self._lefthand = False
        self._rng = random.Random(0)
        self._draws = random.Random(1)
        self._entities: list[Any] = []
        #: ``id()`` of the entities taken back with release(): published, not driven.
        self._released: set[int] = set()
        #: ``id()`` of an entity released while SUMO drove it -> its SUMO id
        #: and the speed and lane-change modes resume() puts back.
        self._handed: dict[int, tuple[str, int, int]] = {}
        #: SUMO id -> the speed and lane-change modes of an ambient vehicle
        #: released to an adversity (#417); its actor is in ``_external``
        #: meanwhile.
        self._handed_ambient: dict[str, tuple[int, int]] = {}
        #: SUMO id of a released vehicle (an entity's or an ambient one's) ->
        #: the vehicle overrides given it while CARLA drove it, layered (the
        #: one given last wins): drawn for it when SUMO drives it again.
        self._released_overrides: dict[str, VehicleParameters] = {}
        #: SUMO id of a scenario's vehicle -> the vehicle overrides given it
        #: alone (override_entity_parameters), layered (the one given last
        #: wins): drawn for it, after the run's, when it departs into SUMO
        #: with no draws kept for it; back from the queue model, its kept
        #: draws (:attr:`_meso_draws`) carry them, so a round trip keeps
        #: them without drawing again (#2592, #3444).
        self._own_overrides: dict[str, VehicleParameters] = {}
        #: SUMO id -> the vehicle parameters drawn for it (field -> value,
        #: as :meth:`_draw_vehicle` drew it), while SUMO has it: what it
        #: keeps across a change of level (:attr:`_meso_draws`).  Those of a
        #: vehicle CARLA drives are recorded here without being sent.
        self._vehicle_draws: dict[str, dict[str, Union[float, bool]]] = {}
        #: SUMO id -> the speed (m/s) set_desired_speed() last held it at.
        self._commanded: dict[str, float] = {}
        #: SUMO id -> the entity SUMO drives.
        self._driven: dict[str, Any] = {}
        #: Vehicles parked under the map at the start, by actor id, with
        #: their entity (or None): each joins SUMO once it comes up.
        self._parked: dict[int, tuple[Any, Any]] = {}
        #: Routes (follow_route) and speeds given to a vehicle before it was
        #: in SUMO, by id(entity), for when SUMO drives it.
        self._waiting_routes: dict[int, list[Any]] = {}
        self._waiting_speeds: dict[int, float] = {}
        #: Vehicles SUMO drives, just added, to be put exactly where their
        #: car stands once they are on the road (:meth:`_place_driven`).
        self._unplaced: dict[str, Any] = {}
        #: Vehicles added mid-run, not on SUMO's road yet, with their actor
        #: and entity: nothing is asked of them until they are (libsumo can
        #: crash on a vehicle changed while it waits to be inserted).
        self._arriving: dict[str, tuple[Any, Any]] = {}
        #: start() has put the run's vehicles into SUMO.
        self._started = False
        #: Vehicles put where their car is on the last tick, not followed
        #: till SUMO has moved them, whose waiting speed and route are given
        #: them then.
        self._settling: set[str] = set()
        #: Vehicles driven to their goal in CARLA, published (finish_at).
        self._approaches: dict[str, Any] = {}
        #: Those of them warned of, on their way and stopped (_held_at_goal).
        self._goal_warned: set[tuple[str, bool]] = set()
        #: Vehicles put on their route's junction lane once (_onto_route_lane).
        self._rerouted: set[str] = set()
        #: Actors CARLA drives (skipped at start, or finished in CARLA): one
        #: of them coming back up is published, not driven.
        self._published_ids: set[int] = set()
        #: Since when (s) each vehicle SUMO drives has stood, and those going
        #: on through their junction with the speed mode they had.
        self._standing_since: dict[str, float] = {}
        self._foes_asked: dict[str, float] = {}
        self._unstuck: dict[str, int] = {}
        #: Vehicles SUMO drives held back for what stands in their car's way,
        #: and the actor that last stood there.
        self._held_back: set[str] = set()
        #: The shapes of the network's pedestrian crossings (_person_angle).
        # Each crossing's shape and its box widened by _CROSSING_NEAR_M.
        self._crossings: Optional[
            list[tuple[Any, tuple[float, float, float, float]]]
        ] = None
        #: SUMO id -> the actor CARLA's side drives, published into SUMO.
        self._external: dict[str, Any] = {}
        #: CARLA actor id -> the SUMO person standing for a CARLA pedestrian.
        self._walkers: dict[int, str] = {}
        #: CARLA pedestrians no edge was found near, so not yet in SUMO ->
        #: where (SUMO's frame) one was last looked for.
        self._walkers_off_network: dict[int, tuple[float, float]] = {}
        #: The scenario's pedestrians, adopted with adopt_pedestrian().
        self._pedestrian_entities: list[Any] = []
        #: ``id()`` of the scenario's pedestrians an action moves itself
        #: (release_pedestrian()): published, not walked.
        self._released_pedestrians: set[int] = set()
        #: SUMO person id -> the scenario's pedestrian SUMO walks
        #: (``scenario_pedestrians=sumo``).
        self._walked: dict[str, Any] = {}
        #: The persons of ``_walked`` out on a walk, whose walkers follow them:
        #: where each is (SUMO's frame), its heading and its speed (m/s).
        self._walking: dict[str, tuple[float, float, float, float]] = {}
        #: SUMO ids of the background vehicles spawn_background added.
        self._background: set[str] = set()
        #: SUMO id -> the CARLA ``(x, y, z)`` a background vehicle was last
        #: known at: the spot spawn_background asked for until SUMO inserts
        #: it, then where background_vehicles last read it.  Where
        #: background_vehicles gives one SUMO has not inserted yet, or one
        #: mid-jump in a jam teleport, which has no position: so that a
        #: source's ``max_vehicles`` and ``min_gap_m`` count it (#2082, #4010).
        self._background_last: dict[str, tuple[float, float, Optional[float]]] = {}
        #: SUMO ids of the background vehicles added since SUMO last stepped:
        #: SUMO lists one as pending only once a step has tried to insert it,
        #: so until then it is neither on the road nor pending, and must not be
        #: taken for one that left (a second source, or a sink, asking in the
        #: same tick).
        self._background_unstepped: set[str] = set()
        #: Lane id -> the vehicle classes it disallowed before its first
        #: close_lane() (its permissions, kept as what it disallows: see
        #: close_lane()), and how many close_lane() calls are not yet matched
        #: by a reopen_lane(): two zones on one lane share the closure, and
        #: the lane opens only once both are cleared (#1294).
        self._closed_lanes: dict[str, tuple[list[str], int]] = {}
        self._background_count = 0
        #: SUMO id -> the CARLA blueprint asked for its mirror.
        self._blueprints: dict[str, str] = {}
        #: A background vehicle's blueprint, as asked for (an id, a wildcard
        #: pattern or a tag), -> the id it resolved to (``None``: the world has
        #: none matching), resolved once a run (_background_blueprint).
        self._resolved_blueprints: dict[str, Optional[str]] = {}
        #: Blueprints a mirror was asked for that the world does not have;
        #: each is warned about once a run, and never looked up again.
        self._unknown_blueprints: set[str] = set()
        #: SUMO id -> the CARLA actor mirroring an ambient SUMO vehicle.
        self._ambient: dict[str, Any] = {}
        #: SUMO id -> its vehicle class, read once.
        self._vclasses: dict[str, str] = {}
        #: Entity ``id()`` -> the SUMO id of its emergency vehicle in SUMO.
        self._emergency_ids: dict[int, str] = {}
        #: The bicycle blueprints the world has, of ``bicycles.blueprints``;
        #: looked up on the first bicycle mirrored.
        self._bicycle_blueprints: Optional[list[str]] = None
        #: tls id -> each signal link of a bicycle ride CARLA's lights do not
        #: switch: its index, how it follows (``with`` its companion vehicle
        #: links, or ``clear`` of every vehicle link it never goes with in
        #: SUMO's program) and those links.
        self._bicycle_rides: dict[str, list[tuple[int, str, list[int]]]] = {}
        #: SUMO id -> lane index a lane change aims for.
        self._lane_targets: dict[str, int] = {}
        #: Lane changes asked for at a place or over a length, by vehicle.
        self._lane_change_requests: dict[str, _LaneChangeRequest] = {}
        #: The vehicles whose lane change, taken up, was dropped before it
        #: was carried out (:meth:`lane_change_dropped`), until they are
        #: asked for another.
        self._lane_changes_dropped: set[str] = set()
        #: (tls id, link index) -> the CARLA traffic lights claiming it,
        #: usually one; the one whose movement it is first.
        self._signals: dict[tuple[str, int], tuple[Any, ...]] = {}
        #: How many of a link's lights switch it, when not all of them do: the
        #: first, whose movement it is (:meth:`_claimed_signals`).
        self._signal_leads: dict[tuple[str, int], int] = {}
        #: The links whose lights have been said, once, to disagree.
        self._disagreeing: set[tuple[str, int]] = set()
        #: With ``traffic_light_authority=sumo``: id() of a matched light -> the
        #: state it was last set to (or found showing) from SUMO's, to tell a
        #: light something else switched since (#3451).
        self._light_states: dict[int, int] = {}
        #: id() of each matched light already frozen when SUMO took the lights
        #: over: held by the scenario (a ``TrafficSignalAction``, a signal
        #: controller), whose state SUMO's then replaces.
        self._held_lights: set[int] = set()
        #: id() of each light a warning already named as set back to SUMO's.
        self._overridden_lights: set[int] = set()
        #: tls id -> the indices of the links CARLA's lights switch that are a
        #: permissive green (``g``) in some phase of SUMO's own program: a CARLA
        #: Green sets them ``g``, the rest ``G``.  Read once, when the signals
        #: are matched, as the state SUMO shows later is the one set from CARLA.
        self._permissive_links: dict[str, set[int]] = {}
        #: tls id -> each pedestrian crossing link it controls, with the
        #: vehicle links into or out of a road the crossing crosses.
        self._crossing_links: dict[str, list[tuple[int, list[int]]]] = {}
        #: tls id -> SUMO's own program of a junction where CARLA's lights
        #: switch some links and leave others (each phase's state and
        #: duration, the phase it was in and when that ends), read before
        #: anything set its state: the links left run on it (program_state).
        self._own_programs: dict[str, tuple[list[tuple[str, float]], int, float]] = {}
        self._ego_actor: Any = None
        self._running = False
        #: SUMO was started and its connection is still open.  Unlike
        #: ``_running``, it stays set when the steps are given up on, so that
        #: ``close`` still closes the connection (#1216).  Not ``_started``,
        #: which says start() has put the run's vehicles into SUMO.
        self._connected = False
        #: SUMO's process and its standard error when it runs through TraCI
        #: (libsumo runs it in this process): started by _start_traci().
        self._sumo_process: Optional[subprocess.Popen[bytes]] = None
        self._sumo_stderr: Optional[IO[bytes]] = None
        #: Whether that SUMO is sumo-gui, which close() leaves open.
        self._sumo_gui = False
        self._failures = 0
        #: Simulated seconds at which tick gave up stepping SUMO, ``None``
        #: while it has not: the result records it (describe(), #2082).
        self._gave_up_at: Optional[float] = None
        #: With fcd_output: SUMO time, CARLA simulation time and frame per tick.
        self._clock_log: Any = None
        #: Actor id -> what the physics follower keeps between ticks.
        self._physics: dict[int, dict[str, Any]] = {}
        #: Commands for this tick, sent in one batch.
        self._commands: list[Any] = []
        #: Actor id -> the constant velocity (m/s) teleport mode last gave it.
        self._constant_speed: dict[int, float] = {}
        #: The turn signal of SUMO's each actor shows, by actor id; none for
        #: one that shows none.
        self._signalling: dict[int, TurnIndicatorState] = {}
        #: The entities whose lights the scenario took (:meth:`take_lights`).
        self._own_lights: list[Any] = []
        #: Actor id -> its bounding box's offset from its origin, forward and
        #: to the right (m): what turns the box centre SUMO's front bumper
        #: gives into the origin CARLA puts the actor at (#887).
        self._box_offsets: dict[int, tuple[float, float]] = {}
        #: Blueprint id -> the box offset the last actor spawned from it had:
        #: the guess the next one is spawned with (:meth:`_spawn_at_centre`).
        self._blueprint_offsets: dict[str, tuple[float, float]] = {}
        #: Blueprint id -> the length (m) the last actor spawned from it had:
        #: the length a background vehicle of it is added to SUMO with.
        self._blueprint_lengths: dict[str, float] = {}
        #: SUMO id -> the length (m) of its mirror, while SUMO's vehicle has
        #: not been given all of it yet (:meth:`_take_mirror_length`).
        self._mirror_lengths: dict[str, float] = {}
        #: How often a SUMO vehicle was moved to its car (physics feedback).
        self._feedback_count = 0
        #: With mesoscopic.enabled: the queue model far traffic runs in.
        self._meso: Optional[MesoscopicModel] = None
        #: SUMO id -> the scenario entity the queue model holds.
        self._meso_entities: dict[str, Any] = {}
        #: SUMO id -> the blueprint of a mesoscopic entity's actor, and the
        #: width of a mesoscopic vehicle, to bring it back as it was.
        self._meso_blueprints: dict[str, str] = {}
        self._meso_widths: dict[str, float] = {}
        #: SUMO id -> what the visibility held a vehicle in the queue model
        #: to it from (its own maximum speed, m/s, deceleration and tau, as
        #: _max_speeds keeps them): the queue model drives it at the capped
        #: speed while the fog lasts, and it gets its own back when the fog
        #: clears or it returns to SUMO.
        self._meso_held: dict[str, tuple[float, float, float]] = {}
        #: SUMO id -> the vehicle parameters last sent to a vehicle the
        #: queue model holds (never a bicycle: those stay in SUMO), or that
        #: was put back into SUMO and has not departed yet: sent again as it
        #: departs, drawing nothing new, so it keeps its draws and the
        #: vehicles after it draw what they would have had it never left
        #: (#3444).
        self._meso_draws: dict[str, dict[str, Union[float, bool]]] = {}
        #: SUMO time at which the next level decision is due.
        self._fidelity_due = -math.inf
        #: SUMO ids of driven vehicles that stay microscopic: their entity
        #: keeps its actor, or something asked for it (require_microscopic).
        self._stays_microscopic: set[str] = set()
        #: (from edge, to edge) -> the signal links of the move, and each
        #: signal's state this step (read once, for the queue model's gate).
        self._edge_signals: dict[tuple[str, str], list[tuple[str, int]]] = {}
        self._signal_states: dict[str, str] = {}
        #: Edge id -> the lane shape a mesoscopic vehicle on it is placed on.
        self._meso_roads: Optional[MesoRoads] = None
        #: Whether the signals' states are subscribed to, for the mesoscopic
        #: SUMO (:meth:`_micro_signal_states`).
        self._signals_subscribed = False
        self._route_count = 0
        #: How many vehicles became mesoscopic, and microscopic, this run.
        self._level_changes = [0, 0]
        #: SUMO person id -> the CARLA walker mirroring one of SUMO's own
        #: pedestrians.
        self._persons: dict[str, Any] = {}
        #: How far drivers see, m, as last applied; ``None``: as far as SUMO lets them.
        self._visibility: Optional[float] = None
        #: SUMO id -> its maximum speed (m/s) before the visibility held it
        #: down, its deceleration (m/s²) and its tau (s): read once.
        self._max_speeds: dict[str, tuple[float, float, float]] = {}
        #: SUMO steps per CARLA tick (``step_length_s``).
        self._substeps = 1
        #: The vehicles that departed in this step, read once per step.
        self._departed: Optional[list[str]] = None
        #: The pedestrian parameters changed during the run, which each
        #: person who departs from then on draws.
        self._pedestrian_overrides: Optional[PedestrianParameters] = None
        #: The same for the bicycles, which each bicycle that departs draws.
        self._bicycle_overrides: Optional[BicycleParameters] = None
        if vehicles is not None:
            self.set_vehicle_parameters(vehicles)
        if pedestrians is not None:
            self.set_pedestrian_parameters(pedestrians)
        if bicycles is not None:
            self.set_bicycle_parameters(bicycles)

    def set_vehicle_parameters(self, parameters: VehicleParameters) -> None:
        """Drive SUMO's vehicles with *parameters*, and the scenario's that
        the TrafficManager drives with the ones it shares: SUMO's own (a
        reaction time, a braking) have no TrafficManager counterpart, and the
        scenario's vehicles under ``scenario_vehicles=traffic_manager`` drive
        as they would under the ``traffic_manager`` backend."""
        super().set_vehicle_parameters(parameters)
        shared = parameters.restricted_to(self._tm.supported_vehicle_parameters())
        self._tm.set_vehicle_parameters(shared)
        dropped = sorted(set(parameters.set_fields()) - set(shared.set_fields()))
        if dropped and self._tm_drives_scenario:
            logger.info(
                "SUMO: %s apply to SUMO's vehicles only; the scenario's, which "
                "the TrafficManager drives, do without them",
                ", ".join(dropped),
            )

    def supported_vehicle_parameters(self) -> set[str]:
        """SUMO's, but those of :meth:`parameter_requirements`."""
        return super().supported_vehicle_parameters() - set(
            self.parameter_requirements()
        )

    def parameter_requirements(self) -> dict[str, str]:
        """A lateral acceleration only with the sublane model: SUMO's
        lane-based model has none."""
        if self._config.lateral_resolution_m is not None:
            return {}
        return {
            "max_lateral_accel": (
                "traffic.options.lateral_resolution_m (SUMO's sublane model, the "
                "only one with a lateral acceleration), which is null"
            )
        }

    def supported_vehicle_overrides(self) -> set[str]:
        """Every vehicle parameter it supports: each is set per vehicle."""
        return self.supported_vehicle_parameters()

    def supported_pedestrian_overrides(self) -> set[str]:
        """The walking speed and the gap; the red light only before the run."""
        return set(_PEDESTRIAN_OVERRIDES)

    def supported_bicycle_overrides(self) -> set[str]:
        """Each set per bicycle; the speed and the red light only before the
        run, on the type every bicycle is one of."""
        return set(_BICYCLE_SETTERS)

    def override_entity_parameters(
        self, world: Any, overrides: VehicleParameters, entity: Any
    ) -> None:
        """Give *entity*'s vehicle alone a new draw of the fields *overrides*
        sets: in SUMO when SUMO drives it, else through the TrafficManager."""
        sumo_id = self._id_of(entity)
        released = self._handed.get(id(entity))
        meso_id = self._meso_id_of(entity) if sumo_id is None else None
        if sumo_id is None and released is not None and self._running:
            # Released: CARLA drives it now; drawn for it at resume().
            self._keep_released_overrides(released[0], overrides)
            self._keep_own_overrides(released[0], overrides)
        elif meso_id is not None:
            # Mesoscopic: drawn now, where the stream is, as in SUMO, and
            # given it when it departs into SUMO again (#3444).
            self._keep_own_overrides(meso_id, overrides)
            kept = self._meso_draws.get(meso_id)
            if kept is not None:
                kept.update(self._vehicle_draw(overrides))
        elif sumo_id is not None:
            self._keep_own_overrides(sumo_id, overrides)
            if self._is_bicycle(sumo_id):
                logger.warning(
                    "SUMO: %s is a bicycle, which rides as traffic.bicycles "
                    "says; the vehicle parameters do not reach it",
                    sumo_id,
                )
            self._draw_vehicle(sumo_id, overrides)
        elif self._tm_drives_scenario:
            shared = overrides.restricted_to(self._tm.supported_vehicle_parameters())
            self._warn_dropped(overrides, shared)
            self._tm.override_entity_parameters(world, shared, entity)

    def set_emergency(self, entity: Any, active: bool) -> None:
        """Put *entity*'s emergency vehicle on a call (*active*) or off duty.

        On a call its bluelight device reaches
        :data:`EMERGENCY_REACTION_DIST_M`, so SUMO's vehicles near it make way
        (a rescue lane), and one SUMO drives goes through red lights, still
        giving way at the junction; off duty the device is silent and it
        brakes for red lights again.  The TrafficManager, when it drives the
        scenario's vehicles, is told too.  A vehicle not in SUMO yet joins
        as its entity's ``in_emergency`` says.  A vehicle whose blueprint is not
        an emergency vehicle's (:func:`is_emergency`) has no device: SUMO's
        vehicles do not make way for it.
        """
        if self._tm_drives_scenario:
            self._tm.set_emergency(entity, active)
        sumo_id = self._emergency_ids.get(id(entity))
        if sumo_id is not None and self._running:
            self._sound_siren(sumo_id, entity, active)

    def take_lights(self, entity: Any, bits: int = 0) -> None:
        """Leave *entity*'s vehicle's lights to the scenario
        (:meth:`TrafficBackend.take_lights`): the TrafficManager, when it
        drives the scenario's vehicles, lights them; else SUMO's turn signals
        are no longer shown on it.  An indicator they left on goes out, unless
        *bits*, which the scenario is about to set, hold it."""
        if self._tm_drives_scenario:
            self._tm.take_lights(entity, bits)
            return
        if any(own is entity for own in self._own_lights):
            return
        self._own_lights.append(entity)
        actor = getattr(entity, "actor", None)
        if actor is None:
            return
        if bits & with_turn_indicators(0, TurnIndicatorState.HAZARD):
            self._signalling.pop(actor.id, None)
        else:
            self._end_signal(actor)

    def _sound_siren(self, sumo_id: str, entity: Any, active: bool) -> None:
        """Switch the bluelight device of *entity*'s emergency vehicle
        *sumo_id* on (*active*) or off, and have SUMO drive it through red
        lights or not when SUMO drives it (now, past a junction it is
        unsticking from, or once a released one is resumed)."""
        tc = self._traci
        reach = EMERGENCY_REACTION_DIST_M if active else 0.0
        try:
            tc.vehicle.setParameter(sumo_id, _BLUELIGHT_REACTION, f"{reach:.2f}")
        except Exception as exc:  # noqa: BLE001 - gone from SUMO
            logger.debug("SUMO could not sound %s's siren: %s", sumo_id, exc)
            return
        handed = self._handed.get(id(entity))
        if handed is not None and handed[0] == sumo_id:
            # Released: its speed mode is the one resume() gives back.
            if handed[1] >= 0:
                self._handed[id(entity)] = (
                    sumo_id,
                    _with_siren(handed[1], active),
                    handed[2],
                )
        elif sumo_id in self._driven and sumo_id not in self._external:
            try:
                mode = int(tc.vehicle.getSpeedMode(sumo_id))
                tc.vehicle.setSpeedMode(sumo_id, _with_siren(mode, active))
            except Exception as exc:  # noqa: BLE001
                logger.debug("SUMO could not set %s's speed mode: %s", sumo_id, exc)
                return
            if sumo_id in self._unstuck:
                self._unstuck[sumo_id] = _with_siren(self._unstuck[sumo_id], active)
        logger.info(
            "SUMO: %s %s",
            sumo_id,
            "is on a call: SUMO's vehicles make way for it"
            if active
            else "is off duty",
        )

    def override_vehicle_parameters(
        self, world: Any, overrides: VehicleParameters
    ) -> None:
        """Give every vehicle SUMO drives (and the TrafficManager drives for
        the scenario) a new draw of the fields *overrides* sets, and the ones
        that depart later the new parameters."""
        shared = overrides.restricted_to(self._tm.supported_vehicle_parameters())
        self._remember_parameters()
        self._vehicle_parameters = self.vehicle_parameters.overridden_by(overrides)
        if self._tm_drives_scenario:
            self._warn_dropped(overrides, shared)
            self._tm.override_vehicle_parameters(world, shared)
        # The one given last wins: an entity's own override of a field this
        # sets is spent, not drawn over the run's again when it next departs
        # (_apply_parameters), as the TrafficManager backend spends its own.
        overridden = set(overrides.set_fields())
        for own_id in list(self._own_overrides):
            own = self._own_overrides[own_id]
            kept = set(own.set_fields()) - overridden
            if kept:
                self._own_overrides[own_id] = own.restricted_to(kept)
            else:
                del self._own_overrides[own_id]
        if not self._running:
            return
        for sumo_id, held in self._in_turn():
            if sumo_id in self._external:
                continue  # CARLA drives it
            if held is None:
                self._draw_vehicle(sumo_id, overrides)
            else:
                held.update(self._vehicle_draw(overrides))
        # The released ones draw them when SUMO drives them again.
        for handed in self._handed.values():
            self._keep_released_overrides(handed[0], overrides)
        for sumo_id in self._handed_ambient:
            self._keep_released_overrides(sumo_id, overrides)
        # The visibility is held anew, from the new draws (or not at all).
        # Only the held ones still in SUMO have anything to get back: one gone
        # some other way must not end the run (#4005).  Asked one by one, not
        # from getIDList, which leaves out a vehicle in a jam teleport.
        for sumo_id in list(self._max_speeds):
            try:
                self._hold_to_sight(sumo_id, None)
            except Exception as exc:  # noqa: BLE001 - gone from SUMO
                logger.debug("SUMO: restoring %s's max speed: %s", sumo_id, exc)
        self._max_speeds = {}
        self._visibility = None

    def override_pedestrian_parameters(
        self, world: Any, overrides: PedestrianParameters
    ) -> None:
        """Give every pedestrian of SUMO's own a new draw of the fields
        *overrides* sets, and those who depart later too."""
        del world
        self._remember_parameters()
        self._pedestrian_parameters = self.pedestrian_parameters.overridden_by(
            overrides
        )
        previous = self._pedestrian_overrides
        self._pedestrian_overrides = (
            overrides if previous is None else previous.overridden_by(overrides)
        )
        if not self._running:
            return
        for person in self._traci.person.getIDList():
            self._draw_person(person, overrides)

    def override_bicycle_parameters(
        self, world: Any, overrides: BicycleParameters
    ) -> None:
        """Give every bicycle SUMO drives a new draw of the fields *overrides*
        sets, and those that depart later too."""
        del world
        self._remember_parameters()
        self._bicycle_parameters = self.bicycle_parameters.overridden_by(overrides)
        previous = self._bicycle_overrides
        self._bicycle_overrides = (
            overrides if previous is None else previous.overridden_by(overrides)
        )
        if not self._running:
            return
        for sumo_id in self._known_vehicles():
            if sumo_id not in self._external and self._is_bicycle(sumo_id):
                self._draw_bicycle(sumo_id, overrides)

    def _in_turn(
        self,
    ) -> Iterator[tuple[str, Optional[dict[str, Union[float, bool]]]]]:
        """Every vehicle a run-wide override draws for, in its turn: SUMO's,
        with ``None``, and those the queue model holds (or that are back in
        SUMO and have not departed yet), with the draws kept for them, which
        the override's draw goes into for when they are back -- so the
        vehicles after them draw what they would have had they never left
        (#3444).

        SUMO lists its vehicles by id, whatever the order they were added
        in (``std::map``'s byte order, which is ``str``'s for UTF-8; seen
        with libsumo and TraCI alike, SUMO 1.27): the held ones are merged
        in where SUMO would list them, as are the ones in a jam teleport
        (:meth:`_known_vehicles`).
        """
        listed = self._known_vehicles()
        present = set(listed)
        held = sorted(i for i in self._meso_draws if i not in present)
        for sumo_id in heapq.merge(listed, held):
            if sumo_id in present:
                yield sumo_id, None
            else:
                yield sumo_id, self._meso_draws[sumo_id]

    def _known_vehicles(self) -> list[str]:
        """Every vehicle SUMO has, in its order: those on the road
        (``getIDList``) and those mid-jump in a jam teleport, which
        ``getIDList`` leaves out though SUMO still knows them: they are held
        to the visibility and drawn for like any other (#4008).  Only with
        ``--time-to-teleport`` set in ``sumo_args``."""
        vehicle = self._traci.vehicle
        jumping = vehicle.getTeleportingIDList()
        if not jumping:
            return list(vehicle.getIDList())
        return sorted({*vehicle.getIDList(), *jumping})

    def _keep_released_overrides(
        self, sumo_id: str, overrides: VehicleParameters
    ) -> None:
        """Keep *overrides*, given released *sumo_id*, over those it was
        given before, for when SUMO drives it again."""
        previous = self._released_overrides.get(sumo_id)
        self._released_overrides[sumo_id] = (
            overrides if previous is None else previous.overridden_by(overrides)
        )

    def _keep_own_overrides(self, sumo_id: str, overrides: VehicleParameters) -> None:
        """Keep *overrides*, given the scenario's vehicle *sumo_id* alone,
        over those it was given before, for each time it departs into SUMO
        (:meth:`_apply_parameters`)."""
        previous = self._own_overrides.get(sumo_id)
        self._own_overrides[sumo_id] = (
            overrides if previous is None else previous.overridden_by(overrides)
        )

    def _draw_released_overrides(self, sumo_id: str) -> None:
        """Give *sumo_id*, taken back, a draw of the overrides it was given
        while released: its lane-change rule replaces the one it had."""
        overrides = self._released_overrides.pop(sumo_id, None)
        if overrides is not None:
            self._draw_vehicle(sumo_id, overrides)

    @staticmethod
    def _warn_dropped(overrides: VehicleParameters, shared: VehicleParameters) -> None:
        dropped = sorted(set(overrides.set_fields()) - set(shared.set_fields()))
        if dropped:
            logger.warning(
                "SUMO: %s do not reach the scenario's vehicles the TrafficManager "
                "drives",
                ", ".join(dropped),
            )

    def _step_sumo(self, world: Any) -> None:
        """Advance SUMO by one CARLA tick: its steps, each giving the vehicles
        that departed in it their parameters and their sight."""
        for _ in range(self._substeps):
            self._traci.simulationStep()
            self._background_unstepped = set()
            self._departed = None
            self._forget_arrived()
            self._apply_parameters()
            self._follow_visibility(world)

    def _forget_arrived(self) -> None:
        """Drop the vehicle class and the parameters kept for those that
        left SUMO this step, and the blueprint drawn for a bicycle's mirror.

        Not the blueprint of one the mesoscopic model holds: taken out for
        it, a bicycle leaves SUMO too, and comes back as the bicycle it was.
        Nor its parameters, which :meth:`_to_mesoscopic` took out of
        :attr:`_vehicle_draws` into :attr:`_meso_draws`.
        """
        if not self._vclasses and not self._vehicle_draws:
            return
        for sumo_id in self._traci.simulation.getArrivedIDList():
            self._vehicle_draws.pop(sumo_id, None)
            if self._vclasses.pop(sumo_id, None) == "bicycle" and not (
                self._meso is not None and sumo_id in self._meso
            ):
                # Gone for good: the blueprint its mirror was drawn (#2734).
                self._blueprints.pop(sumo_id, None)

    def _departed_ids(self) -> list[str]:
        """The vehicles that departed in the step SUMO just made."""
        if self._departed is None:
            self._departed = list(self._traci.simulation.getDepartedIDList())
        return self._departed

    def _is_scenarios(self, sumo_id: str) -> bool:
        """Whether *sumo_id* is the scenario's own vehicle, driven by SUMO or
        not -- one just added mid-run (:attr:`_arriving`) among them: it
        departs in the step before :meth:`_arrive` files it (#3416)."""
        return (
            sumo_id in self._driven
            or sumo_id in self._external
            or sumo_id in self._arriving
        )

    def _published_here(self, sumo_id: str) -> bool:
        """Whether CARLA's side drives *sumo_id*: published, or just added
        mid-run to be published once on SUMO's road (:meth:`_join`), which
        it departs onto in the step before :meth:`_arrive` (#3416)."""
        if sumo_id in self._external:
            return True
        arriving = self._arriving.get(sumo_id)
        if arriving is None:
            return False
        actor, entity = arriving
        return self._publishes_on_join(
            entity, published=int(actor.id) in self._published_ids
        )

    def _publishes_outright(self, entity: Any, *, published: bool) -> bool:
        """Whether :meth:`_join` publishes a vehicle that came up for
        *entity* for good: *published* (driven elsewhere), not the
        scenario's, or one the TrafficManager drives."""
        return published or entity is None or self._tm_drives_scenario

    def _publishes_on_join(self, entity: Any, *, published: bool) -> bool:
        """Whether :meth:`_join` has CARLA's side drive a vehicle that came
        up for *entity*: published outright, or released -- published until
        resume() hands it to SUMO."""
        return (
            self._publishes_outright(entity, published=published)
            or id(entity) in self._released
        )

    @property
    def _follows_visibility(self) -> bool:
        """Whether SUMO's own traffic is held to what its drivers see."""
        follow = self.vehicle_parameters.follow_visibility
        return True if follow is None else follow

    @property
    def port(self) -> int:
        """The TrafficManager port the scenario's vehicles are driven through."""
        return self._config.tm_port

    @property
    def _tm_drives_scenario(self) -> bool:
        return self._config.scenario_vehicles == "traffic_manager"

    @property
    def _walks_scenario_pedestrians(self) -> bool:
        return self._config.scenario_pedestrians == "sumo"

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def check_output_dir(self, output_dir: Path) -> None:
        """Refuse *output_dir* when it holds a comma: SUMO writes its log
        there and reads the demand generated there, and splits every file
        option at a comma (:func:`~.config.check_sumo_output_dir`, #3366)."""
        check_sumo_output_dir(output_dir)

    def prepare(self, context: TrafficContext) -> None:
        """Build the network of the world, generate demand and start SUMO."""
        self.close()
        # Before anything is built: a step that does not fit is a config error.
        step_length, self._substeps = sumo_step(
            context.fixed_delta_seconds, self._config.step_length_s
        )
        # And a run directory SUMO cannot use, before SUMO's tools fail on it:
        # ScenarioQueue refuses the output directory before CARLA starts, but
        # not a runner of one's own, nor a file stem with a comma (#3366).
        check_sumo_output_dir(context.output_dir, context.file_stem)
        self._context = context
        self._traci = _load_traci(self._config.use_libsumo)
        # Streams of the run's seed of their own (derived_seed), not the
        # seed and its successor, which were the next run's (#2798).
        self._rng = random.Random(derived_seed(context.random_seed, SUMO_ROUTES_STREAM))
        # The road users' parameter draws, apart from the routes' stream so
        # that setting a parameter does not change where traffic goes.
        self._draws = random.Random(
            derived_seed(context.random_seed, SUMO_PARAMETERS_STREAM)
        )
        if self._config.net_path:
            net_file = Path(self._config.net_path).expanduser()
            if not net_file.is_file():
                raise TrafficBackendUnavailable(f"net_path {net_file} does not exist")
            self._network = SumoNetwork(net_file, _safe_weights_prefix(net_file))
        else:
            self._network = build_network(
                self._opendrive(context),
                self._config.resolved_cache_dir(),
                self._config.curve_lateral_acceleration,
                pedestrian_crossings=self._config.pedestrian_crossings,
                cycle_on_sidewalks=self._config.cycle_on_sidewalks,
            )
        self._offset = _net_offset(self._network.net_file)
        self._lefthand = _net_lefthand(self._network.net_file)
        try:
            import sumolib  # noqa: PLC0415
        except ImportError as exc:
            raise TrafficBackendUnavailable(
                "sumolib is not installed: install the `sumo` extra"
            ) from exc
        # With internal lanes: a look-ahead point inside a junction lies on one.
        self._net = sumolib.net.readNet(str(self._network.net_file), withInternal=True)

        out = run_output_dir(context)
        out.mkdir(parents=True, exist_ok=True)
        binary = self._config.binary
        if "/" not in binary:
            binary = str(sumo_home() / "bin" / binary)
        cmd = [
            binary,
            "-n",
            str(self._network.net_file),
            "--step-length",
            f"{step_length:g}",
            "--seed",
            str(context.random_seed),
            "--collision.action",
            "warn",
            "--no-step-log",
            "true",
            "--log",
            str(out / "sumo.log"),
        ]
        if self._config.lateral_resolution_m is not None:
            cmd += ["--lateral-resolution", f"{self._config.lateral_resolution_m:g}"]
        else:
            # Lane changes take time, as on the road (SUMO's default is one
            # step), so a scenario waiting for one sees it happen.
            duration = self._config.lane_change_duration_s
            cmd += [
                "--lanechange.duration",
                f"{LANE_CHANGE_DURATION_S if duration is None else duration:g}",
            ]
        routes = []
        ambient = self._config.ambient
        if ambient.generates():
            routes.append(
                generate_trips(
                    self._network,
                    out / "ambient.rou.xml",
                    seed=context.random_seed,
                    period=ambient.period(),
                    end=ambient.end_s,
                    safe_weights=ambient.use_safe_weights,
                    fringe_factor=ambient.fringe_factor,
                )
            )
        pedestrians = self._config.pedestrians
        if pedestrians.generates():
            routes.append(
                generate_walks(
                    self._network,
                    out / "pedestrians.rou.xml",
                    seed=context.random_seed,
                    period=pedestrians.period(),
                    end=pedestrians.end_s,
                    max_distance=pedestrians.max_distance_m,
                )
            )
        pedestrian_type = self._pedestrian_type(out)
        bicycle_type = self._bicycle_type(out)
        bicycles = self._config.bicycles
        if bicycles.generates():
            routes.append(
                generate_rides(
                    self._network,
                    out / "bicycles.rou.xml",
                    seed=context.random_seed,
                    period=bicycles.period(),
                    end=bicycles.end_s,
                    min_distance=bicycles.min_distance_m,
                    max_distance=bicycles.max_distance_m,
                    bicycle_type=bicycle_type,
                )
            )
        if self._config.route_path:
            routes.append(Path(self._config.route_path).expanduser())
        types = [
            str(path) for path in (pedestrian_type, bicycle_type) if path is not None
        ]
        # Always: a scenario's motorcycle or emergency vehicle may join at
        # any point of the run.
        types.append(str(_write_scenario_types(out / "scenario_types.add.xml")))
        if not _sets_option(self._config.sumo_args, "--time-to-teleport"):
            # Never SUMO's teleport of a vehicle that has waited 300 s: the
            # CARLA actor of one would jump down the road (#2637).
            cmd += ["--time-to-teleport", "-1"]
        # Before the demand: SUMO's default types are redefined only before
        # anything uses them.  sumo_args' own additional and route files join
        # these (SUMO refuses an option twice), after them.
        cmd += _merge_file_options(
            list(self._config.sumo_args), types, [str(r) for r in routes]
        )
        if self._config.fcd_output:
            cmd += ["--fcd-output", str(out / "fcd.xml"), "--fcd-output.geo", "false"]
            # How SUMO's clock maps onto CARLA's, to line the FCD up with
            # anything else recorded on CARLA's (camera frames, a rosbag).
            self._clock_log = (out / "clock.csv").open("w")
            self._clock_log.write("sumo_time,carla_elapsed_seconds,carla_frame\n")
        if self._traci.__name__ == "libsumo":
            try:
                self._traci.start(cmd)
            except Exception as exc:
                raise TrafficBackendError(f"SUMO did not start: {exc}") from exc
        else:
            self._start_traci(cmd)
        self._connected = True
        self._running = True
        logger.info("SUMO started on %s", self._network.net_file)
        if self._config.mesoscopic.enabled:
            # Once SUMO is up: SUMO's mesoscopic model is a SUMO of its own,
            # which copies this one's signals.
            self._meso = self._build_mesoscopic(
                binary=_headless(binary),
                step_length=step_length,
                types=types,
                out=out,
            )
        if self._tm_drives_scenario:
            self._tm.prepare(context)

    def _start_traci(self, cmd: list[str]) -> None:
        """Start SUMO (*cmd*) as a process and connect TraCI's module-level
        connection to it.

        Not ``traci.start``: that launches a new SUMO for each of its 60
        tries, leaves every one running when it fails, and keeps SUMO's
        standard error out of its message (#2321).  A failed try here leaves
        no connection registered under the label, and a failed start no SUMO.

        Raises:
            TrafficBackendError: If SUMO did not start, with the end of what it
                wrote to its standard error.
        """
        traci = self._traci
        try:
            traci.getConnection(_TRACI_LABEL)
        except Exception:  # noqa: BLE001 - none registered
            # A TraCIException, but not always traci.exceptions' class:
            # importing libsumo replaces that one with its own.
            pass
        else:
            raise TrafficBackendError(
                f"SUMO did not start: TraCI connection {_TRACI_LABEL!r} is already active"
            )

        def connect(port: int, process: subprocess.Popen[bytes]) -> None:
            try:
                # One try each: traci sleeps a second between its own.
                traci.init(port, numRetries=0, label=_TRACI_LABEL, proc=process)
            except BaseException:
                # A handshake that failed after connecting left the label
                # registered, and the next try (or start) refused.
                drop_traci_connection(traci, _TRACI_LABEL)
                raise

        # SUMO's standard output stays the run's, as with traci.start.
        _, self._sumo_process, self._sumo_stderr = start_sumo(cmd, connect, stdout=None)
        self._sumo_gui = _is_gui(cmd[0])

    def _stop_sumo_process(self) -> None:
        """Reap SUMO's process (killing it if it does not exit once its
        connection is closed) and close its standard error.

        Not a sumo-gui still open: without ``--quit-on-end`` it stays open
        after the run, for the user to look at the end of it, as it did when
        traci.start ran it; closing its window ends it.
        """
        process, self._sumo_process = self._sumo_process, None
        stderr, self._sumo_stderr = self._sumo_stderr, None
        if self._sumo_gui and process is not None and process.poll() is None:
            logger.info(
                "sumo-gui (pid %d) stays open after the run; close it to end it",
                process.pid,
            )
            process = None
        stop_sumo(process, stderr, kill=False)

    def adopt(self, entity: Any) -> None:
        """Remember *entity*; it joins SUMO when the run starts, an emergency
        vehicle on a call as one (:meth:`_join`)."""
        self._entities.append(entity)
        if self._tm_drives_scenario and getattr(entity, "in_emergency", False):
            self._tm.set_emergency(entity, True)

    def entered(self, entity: Any, world: Any) -> None:
        """A pending *entity* has its actor now: once the run has started,
        a vehicle joins SUMO where it stands, as one parked under the map
        does when it comes up (:meth:`_bring_in`), and a pedestrian SUMO
        walks is put into it (:meth:`_take_pedestrian`).  Before the start,
        :meth:`start` takes it as it takes any other."""
        if self._tm_drives_scenario:
            self._tm.entered(entity, world)
        if not self._started or not self._running:
            return
        actor = getattr(entity, "actor", None)
        if actor is None:
            return
        if any(walked is entity for walked in self._pedestrian_entities):
            if self._walks_scenario_pedestrians:
                self._take_pedestrian(entity)
            return
        self._parked[actor.id] = (actor, entity)

    def start(self, world: Any, *, skip_actor_ids: Collection[int] = ()) -> None:
        """Put the run's vehicles into SUMO, warm the traffic up and go."""
        if not self._running:
            return
        skip = set(skip_actor_ids)
        self._published_ids = {int(i) for i in skip}
        if self._tm_drives_scenario:
            # Before any ambient vehicle exists, so the TrafficManager takes
            # only the scenario's own.
            self._tm.start(world, skip_actor_ids=skip)
        by_actor = {
            entity.actor.id: entity
            for entity in self._entities
            if getattr(entity, "actor", None) is not None
        }
        for actor in world.get_actors().filter("vehicle.*"):
            entity = by_actor.get(actor.id)
            if actor.id not in skip and _parked(actor):
                # Out of the world until a spawn brings it up (_bring_in).
                self._parked[actor.id] = (actor, entity)
                continue
            sumo_id = self._sumo_id(actor, entity)
            if not self._add_vehicle(sumo_id, actor):
                continue
            if canonical_role_name(actor.attributes.get("role_name") or "") == str(
                EGO_ROLE_NAME
            ):
                self._ego_actor = actor
            self._join(sumo_id, actor, entity, published=actor.id in skip)
        logger.info(
            "SUMO drives %d of the scenario's vehicle(s); %d driven in CARLA are "
            "published into it",
            len(self._driven),
            len(self._external),
        )
        if self._walks_scenario_pedestrians:
            for entity in self._pedestrian_entities:
                self._take_pedestrian(entity)
            logger.info(
                "SUMO walks %d of the scenario's %d pedestrian(s)",
                len(self._walked),
                len(self._pedestrian_entities),
            )
        if self._config.traffic_light_authority != "none":
            self._signals = self._match_signals(world)
            if self._config.traffic_light_authority == "carla":
                self._permissive_links = self._match_permissive()
                self._crossing_links = self._match_crossings()
                if self._config.cycle_on_sidewalks or self._config.net_path:
                    # Only such a network has edges for bicycles alone.
                    self._bicycle_rides = self._match_bicycle_rides()
                self._own_programs = self._match_own_programs()
            if self._config.traffic_light_authority == "sumo":
                # Every light switching a link: SUMO drives them all.
                every = {id(tl): tl for tls in self._signals.values() for tl in tls}
                for light in every.values():
                    # Frozen already: the scenario holds it (its init actions ran
                    # and the world ticked since, so is_frozen() shows it).
                    if light.is_frozen():
                        self._held_lights.add(id(light))
                    light.freeze(True)
        self._warm_up(world)
        self._started = True
        self._place_driven(set(self._traci.vehicle.getIDList()))

    def _join(self, sumo_id: str, actor: Any, entity: Any, *, published: bool) -> None:
        """Have SUMO drive *sumo_id*, just added for *actor*, or publish it:
        one *published* (driven elsewhere), not the scenario's, or one the
        TrafficManager drives.  A released entity's is published for now,
        and driven by SUMO when resume() says so."""
        tc = self._traci
        if self._publishes_outright(entity, published=published):
            self._publish(sumo_id, actor)
        elif self._publishes_on_join(entity, published=published):  # released
            modes = self._hand_over(sumo_id, actor)
            if modes is None:
                modes = (_SPEED_MODE_DEFAULT, _LANE_CHANGE_MODE_DEFAULT)
            self._handed[id(entity)] = (sumo_id, modes[0], modes[1])
            # Put where its car is even if resume() hands it to SUMO before
            # it is ever published: it went in on a lane out of any junction.
            self._unplaced[sumo_id] = actor
        else:
            tc.vehicle.setColor(sumo_id, _DRIVEN_COLOR)
            self._driven[sumo_id] = entity
            self._unplaced[sumo_id] = actor
        if entity is not None and is_emergency(actor):
            self._emergency_ids[id(entity)] = sumo_id
            if getattr(entity, "in_emergency", False):
                self._sound_siren(sumo_id, entity, True)

    def _place_driven(self, on_the_road: Collection[str]) -> None:
        """Put each scenario vehicle that has just come on SUMO's road
        (*on_the_road*) where its car stands, at its speed -- it was added on
        the nearest lane outside any junction, which for a car in one is
        metres away, and the car would be put back there (_drive) -- then,
        one SUMO drives, give it the speed and route it was given before it
        was in SUMO.  Not followed while it settles (:attr:`_settling`): SUMO
        moves it with its next step."""
        # Placed on the last tick: SUMO has moved them with this step (and
        # given them a route of the lane they were put on), so the route they
        # were given before goes on now -- set with the move, it was lost.
        for sumo_id in list(self._settling):
            self._settling.discard(sumo_id)
            entity = self._driven.get(sumo_id)
            if entity is not None:
                self._drive_waiting(sumo_id, entity)
        for sumo_id, actor in list(self._unplaced.items()):
            if sumo_id not in on_the_road:
                continue
            del self._unplaced[sumo_id]
            if not self._put_at_car(sumo_id, actor):
                logger.warning("SUMO could not place %s", sumo_id)
            self._settling.add(sumo_id)

    def _put_at_car(self, sumo_id: str, actor: Any, speed: bool = True) -> bool:
        """Move SUMO's *sumo_id* where CARLA's *actor* stands (keepRoute 0:
        onto the nearest lane wherever it is), at its speed with *speed*;
        whether SUMO took it."""
        tc = self._traci
        try:
            pose = self._carla_pose_to_sumo(actor)
            tc.vehicle.moveToXY(sumo_id, "", -1, pose.x, pose.y, pose.heading_deg, 0)
            if speed:
                velocity = actor.get_velocity()
                tc.vehicle.setPreviousSpeed(sumo_id, math.hypot(velocity.x, velocity.y))
        except Exception as exc:  # noqa: BLE001 - one vehicle must not end the run
            logger.debug("SUMO could not put %s where its car is: %s", sumo_id, exc)
            return False
        return True

    def _bring_in(self) -> None:
        """Add to SUMO each parked vehicle a spawn has brought up, where it
        stands and at its speed; driven by SUMO from there, with the route and
        speed it was given while parked, or published (:meth:`_join`)."""
        for actor_id, (actor, entity) in list(self._parked.items()):
            # Destroyed while parked -- by whatever destroyed it: read at the
            # origin, it would come up there (actor_destroyed, #2245).
            if actor_destroyed(actor):
                del self._parked[actor_id]
                continue
            try:
                up = not _parked(actor)
            except RuntimeError:  # destroyed while parked
                del self._parked[actor_id]
                continue
            if not up:
                continue
            del self._parked[actor_id]
            sumo_id = self._sumo_id(actor, entity)
            velocity = actor.get_velocity()
            if not self._add_vehicle(
                sumo_id, actor, speed=math.hypot(velocity.x, velocity.y)
            ):
                continue
            # Where its car is, at once: inserted on its own a vehicle waits
            # while the lane's start is taken (a queue from a light), and its
            # car runs on uncontrolled meanwhile (vehicle_141).
            self._put_at_car(sumo_id, actor, speed=False)
            self._arriving[sumo_id] = (actor, entity)
            logger.info("SUMO: %s came up and joins SUMO", sumo_id)

    def _arrive(self, on_the_road: Collection[str]) -> None:
        """Drive or publish (:meth:`_join`) each vehicle added mid-run that
        SUMO has put on its road (*on_the_road*)."""
        for sumo_id, (actor, entity) in list(self._arriving.items()):
            if sumo_id in on_the_road:
                del self._arriving[sumo_id]
                self._join(
                    sumo_id,
                    actor,
                    entity,
                    published=int(actor.id) in self._published_ids,
                )

    def _drives_on_arrival(self, actor: Any, entity: Any) -> bool:
        """Whether :meth:`_arrive` would have SUMO drive *actor*, which came
        up for *entity* (:meth:`_bring_in`) -- now, or on resume() if it is
        released: :meth:`_join` publishes it otherwise."""
        return (
            entity is not None
            and not self._tm_drives_scenario
            and int(actor.id) not in self._published_ids
        )

    def _drive_approaches(self, elapsed: float) -> None:
        """One tick of each vehicle driven to its goal in CARLA (finish_at)."""
        if not self._approaches:
            return
        dt = self._context.fixed_delta_seconds if self._context is not None else 0.05
        for sumo_id, approach in list(self._approaches.items()):
            try:
                approach.step(dt, elapsed)
            except RuntimeError as exc:  # destroyed (a despawn), or refused
                logger.debug("SUMO: %s's approach ends: %s", sumo_id, exc)
                del self._approaches[sumo_id]

    def _published_id(self, actor: Any) -> Optional[str]:
        """The SUMO id *actor* is published under, or ``None``."""
        if actor is None:
            return None
        for sumo_id, published in self._external.items():
            if published is actor:
                return sumo_id
        return None

    def _approaching(self, entity: Any) -> bool:
        return self._published_id(getattr(entity, "actor", None)) in self._approaches

    def _held_at_goal(self, entity: Any, what: str, paced: bool = False) -> bool:
        """Whether *entity*'s vehicle is driven to its goal in CARLA and
        stopped there (:meth:`finish_at`), where nothing it is asked to do
        moves it again: SUMO no longer drives it.  *what* it was asked to do
        is warned of (once on its way, once stopped) rather than dropped
        silently (#3463); with *paced* (a speed), only once it has stopped:
        on its way there a speed is the route's own pacing, dropped quietly."""
        sumo_id = self._published_id(getattr(entity, "actor", None))
        if sumo_id is None or sumo_id not in self._approaches:
            return False
        stopped = bool(self._approaches[sumo_id].done)
        if (stopped or not paced) and (sumo_id, stopped) not in self._goal_warned:
            self._goal_warned.add((sumo_id, stopped))
            logger.warning(
                "SUMO: %s %s its goal (stop_at_goal), driven there in CARLA "
                "and no longer by SUMO; %s is not carried out, nor anything "
                "else that would move it",
                sumo_id,
                "stopped at" if stopped else "is stopping at",
                what,
            )
        return True

    def _forget_handed(self, sumo_id: str) -> None:
        """Drop what release() handed over of *sumo_id*: a resume() is not to
        take it back."""
        for entity_id, handed in list(self._handed.items()):
            if handed[0] == sumo_id:
                del self._handed[entity_id]
        self._released_overrides.pop(sumo_id, None)

    def _waits(self, entity: Any, *, settling: bool = True) -> bool:
        """Whether *entity*'s vehicle is not on SUMO's road yet -- the run
        has not started, it is parked under the map or not spawned yet, or it
        has just been added -- so what it is told waits for :meth:`_place_driven`."""
        if not self._started:
            return True
        if any(parked is entity for _actor, parked in self._parked.values()):
            return True
        if getattr(entity, "pending", False):
            # Declared, not spawned yet: comes up when it enters (entered()).
            return True
        if any(arriving is entity for _actor, arriving in self._arriving.values()):
            return True
        sumo_id = self._id_of(entity)
        if sumo_id is None:
            # Published until resume() -- placed or settling all the same.
            sumo_id = self._published_id(getattr(entity, "actor", None))
        return sumo_id is not None and (
            sumo_id in self._unplaced or (settling and sumo_id in self._settling)
        )

    def _drive_waiting(self, sumo_id: str, entity: Any) -> None:
        """Give *sumo_id*, which SUMO drives now, the speed and the route
        *entity* was given before it was in SUMO."""
        speed = self._waiting_speeds.pop(id(entity), None)
        if speed is not None:
            try:
                self._traci.vehicle.setSpeed(sumo_id, speed)
                self._commanded[sumo_id] = speed
            except Exception as exc:  # noqa: BLE001
                logger.warning("SUMO could not set the speed of %s: %s", sumo_id, exc)
        stops = self._waiting_routes.pop(id(entity), None)
        if stops is not None:
            self._set_route(sumo_id, stops)

    def tick(self, world: Any, elapsed: float) -> None:
        """Step SUMO once and bring CARLA's actors in line with it."""
        if self._tm_drives_scenario:
            self._tm.tick(world, elapsed)
        if not self._running:
            return
        try:
            if self._parked:
                self._bring_in()
            self._drive_approaches(elapsed)
            self._push_external()
            self._push_walkers(world)
            self._carry_out_lane_changes()
            if self._config.traffic_light_authority == "carla":
                self._signals_to_sumo()
            self._step_sumo(world)
            # On the road from this step: placed before SUMO's next.
            on_the_road = set(self._traci.vehicle.getIDList())
            self._arrive(on_the_road)
            self._place_driven(on_the_road)
            if self._clock_log is not None:
                stamp = world.get_snapshot().timestamp
                self._clock_log.write(
                    f"{self._traci.simulation.getTime():.3f},"
                    f"{stamp.elapsed_seconds:.3f},{stamp.frame}\n"
                )
            if self._meso is not None:
                self._step_mesoscopic(world, entities=True)
                # Vehicles left and joined SUMO with the change of level.
                on_the_road = set(self._traci.vehicle.getIDList())
            self._pull_driven(on_the_road)
            self._unstick_junctions(elapsed)
            self._sync_ambient(world)
            self._sync_persons(world)
            self._follow_walked()
            self._flush_commands()
            if self._config.traffic_light_authority == "sumo":
                self._signals_to_carla()
            self._failures = 0
        except Exception as exc:  # must not end the run
            # What this step queued is stale by the next one: not sent with it.
            self._commands = []
            self._failures += 1
            logger.warning("SUMO step failed (%d in a row): %s", self._failures, exc)
            if self._failures >= 20:
                self._give_up(elapsed)

    def _give_up(self, elapsed: float) -> None:
        """Stop stepping SUMO for the rest of the run, leaving no CARLA actor
        driving on without it (#2082): the mirrors of SUMO's own vehicles and
        pedestrians are destroyed, as :meth:`close` destroys them, and every
        vehicle SUMO drove (or drove the last of its way to its goal in
        CARLA, or was to drive once a step put it on its road) loses its
        constant velocity and brakes to a stop, every pedestrian it walked
        stands still.  The connection stays open
        for :meth:`close`; the run goes on, and its result records when this
        happened (``gave_up_at_s`` in :meth:`describe`)."""
        self._running = False
        self._gave_up_at = elapsed
        # The vehicles SUMO drove, those it drove the last of their way to
        # their goal in CARLA (finish_at), which no tick steps any more, and
        # those that came up (_bring_in) for SUMO to drive, which no step put
        # on its road (_arrive): a spawn in a failing tick leaves them so.
        actors = [getattr(entity, "actor", None) for entity in self._driven.values()]
        actors += [self._external.get(sumo_id) for sumo_id in self._approaches]
        actors += [
            actor
            for actor, entity in self._arriving.values()
            if id(entity) not in self._released
            and self._drives_on_arrival(actor, entity)
        ]
        logger.error(
            "SUMO failed %d steps in a row at %.2f s; traffic stops for this run: "
            "%d mirror(s) of SUMO's traffic destroyed, %d vehicle(s) SUMO drove "
            "brought to a stop, %d pedestrian(s) it walked halted",
            self._failures,
            elapsed,
            len(self._ambient) + len(self._persons),
            sum(actor is not None for actor in actors),
            len(self._walked),
        )
        self._destroy_mirrors()
        import typesafe_carla.carla as carla  # noqa: PLC0415

        self._approaches = {}
        for actor in actors:
            if actor is not None:
                self._stop_vehicle(actor)
        for entity in self._walked.values():
            actor = getattr(entity, "actor", None)
            if actor is None:
                continue
            try:
                actor.apply_control(carla.WalkerControl())  # speed 0
            except RuntimeError as exc:
                logger.debug("SUMO: halting %s: %s", actor.id, exc)
        self._walking = {}

    def _stop_vehicle(self, actor: Any) -> None:
        """Brake *actor*, which SUMO no longer drives, to a stop: off its
        constant velocity (``teleport``) and its last control (``physics``)."""
        import typesafe_carla.carla as carla  # noqa: PLC0415

        self._end_signal(actor)
        self._constant_speed.pop(actor.id, None)
        self._physics.pop(actor.id, None)
        try:
            actor.disable_constant_velocity()
            actor.apply_control(
                carla.VehicleControl(throttle=0.0, steer=0.0, brake=1.0)
            )
        except RuntimeError as exc:  # destroyed meanwhile
            logger.debug("SUMO: stopping %s: %s", actor.id, exc)

    def _destroy_mirrors(self) -> None:
        """Destroy the CARLA mirrors of SUMO's own vehicles and pedestrians."""
        for actor in [*self._ambient.values(), *self._persons.values()]:
            self._constant_speed.pop(actor.id, None)
            self._physics.pop(actor.id, None)
            try:
                actor.destroy()
            except RuntimeError:
                pass
        self._ambient = {}
        self._mirror_lengths = {}
        self._persons = {}

    def close(self) -> None:
        """Stop SUMO, destroy the ambient actors and forget the run.

        A step that fails is logged and the rest still runs: the parameters
        are put back and SUMO is always disconnected and stopped.
        """
        try:
            self._tm.close()
        except Exception:  # noqa: BLE001 - teardown must go on
            logger.warning("SUMO: closing the TrafficManager failed", exc_info=True)
        # The next run starts from its config, not from this one's overrides.
        try:
            self._restore_parameters()
        except Exception:  # noqa: BLE001 - teardown must go on
            logger.warning("SUMO: restoring the parameters failed", exc_info=True)
        self._pedestrian_overrides = None
        self._bicycle_overrides = None
        if self._clock_log is not None:
            try:
                self._clock_log.close()
            except Exception:  # noqa: BLE001 - teardown must go on
                logger.warning("SUMO: closing the clock log failed", exc_info=True)
            self._clock_log = None
        # Also after tick gave up stepping it: an open connection would leave
        # SUMO orphaned and the next start refused ("already active").
        if self._connected and self._traci is not None:
            try:
                if self._traci.__name__ == "libsumo":
                    self._traci.close()
                else:
                    # Without waiting: a sumo-gui left open (no --quit-on-end)
                    # would otherwise hold the run's teardown until it is closed.
                    self._traci.close(False)
            except Exception as exc:  # noqa: BLE001 - teardown must go on
                logger.debug("SUMO close: %s", exc)
        self._stop_sumo_process()
        self._connected = False
        self._running = False
        if self._meso is not None and self._level_changes != [0, 0]:
            logger.info(
                "SUMO: %d vehicle change(s) to mesoscopic, %d to microscopic this run",
                *self._level_changes,
            )
        for entity in self._meso_entities.values():
            # Out of the run, an entity without an actor is one not spawned.
            self._mark_fidelity(entity, SimulationFidelity.MICROSCOPIC)
        if self._meso is not None:
            self._meso.close()
        self._meso = None
        self._meso_entities = {}
        self._meso_blueprints = {}
        self._meso_widths = {}
        self._meso_held = {}
        self._meso_draws = {}
        self._vehicle_draws = {}
        self._fidelity_due = -math.inf
        self._stays_microscopic = set()
        self._edge_signals = {}
        self._signal_states = {}
        self._meso_roads = None
        self._signals_subscribed = False
        self._level_changes = [0, 0]
        handed_ambient = [
            self._external[sumo_id]
            for sumo_id in self._handed_ambient
            if sumo_id in self._external
        ]
        self._destroy_mirrors()
        for actor in handed_ambient:
            try:
                actor.destroy()
            except RuntimeError:
                pass
        self._handed_ambient = {}
        self._released_overrides = {}
        self._own_overrides = {}
        for entity in self._driven.values():
            actor = getattr(entity, "actor", None)
            if actor is not None:
                try:
                    actor.disable_constant_velocity()
                except RuntimeError:
                    pass
        self._entities = []
        self._released = set()
        self._handed = {}
        self._commanded = {}
        self._driven = {}
        self._parked = {}
        self._waiting_routes = {}
        self._waiting_speeds = {}
        self._unplaced = {}
        self._arriving = {}
        self._started = False
        self._crossings = None
        self._held_back = set()
        self._settling = set()
        self._approaches = {}
        self._goal_warned = set()
        self._rerouted = set()
        self._published_ids = set()
        self._standing_since = {}
        self._foes_asked = {}
        self._unstuck = {}
        self._external = {}
        self._walkers = {}
        self._walkers_off_network = {}
        self._pedestrian_entities = []
        self._released_pedestrians = set()
        self._walked = {}
        self._walking = {}
        self._background = set()
        self._background_last = {}
        self._background_unstepped = set()
        self._background_count = 0
        self._closed_lanes = {}
        self._blueprints = {}
        self._resolved_blueprints = {}
        self._unknown_blueprints = set()
        self._ambient = {}
        self._mirror_lengths = {}
        self._vclasses = {}
        self._emergency_ids = {}
        self._bicycle_blueprints = None
        self._lane_targets = {}
        self._lane_change_requests = {}
        self._lane_changes_dropped = set()
        self._signals = {}
        self._light_states = {}
        self._held_lights = set()
        self._overridden_lights = set()
        self._signal_leads = {}
        self._disagreeing = set()
        self._permissive_links = {}
        self._crossing_links = {}
        self._bicycle_rides = {}
        self._own_programs = {}
        self._ego_actor = None
        self._failures = 0
        self._gave_up_at = None
        if self._feedback_count:
            logger.info(
                "SUMO: moved SUMO vehicles to where CARLA had them %d time(s) this run",
                self._feedback_count,
            )
        self._physics = {}
        self._commands = []
        self._constant_speed = {}
        self._signalling = {}
        self._own_lights = []
        self._box_offsets = {}
        self._feedback_count = 0
        self._visibility = None
        self._max_speeds = {}

    def describe(self) -> dict[str, Any]:
        """The backend, its seed, network and demand, for the result record."""
        out = super().describe()
        if self._context is not None:
            out["random_seed"] = self._context.random_seed
        if self._network is not None:
            out["network"] = str(self._network.net_file)
        out["scenario_vehicles"] = self._config.scenario_vehicles
        out["scenario_pedestrians"] = self._config.scenario_pedestrians
        out["vehicle_control"] = self._config.vehicle_control
        out["publish_walkers"] = self._config.publish_walkers
        out["pedestrian_crossings"] = self._config.pedestrian_crossings
        out["cycle_on_sidewalks"] = self._config.cycle_on_sidewalks
        if self._config.vehicle_control == "physics":
            out["feedback_distance_m"] = self._config.feedback_distance_m
        # A demand that generates nothing (off, or at a rate of 0) has no
        # period to report (#4111).
        out["ambient_period_s"] = (
            self._config.ambient.period() if self._config.ambient.generates() else None
        )
        out["traffic_light_authority"] = self._config.traffic_light_authority
        if self._config.pedestrians.generates():
            out["pedestrians_period_s"] = self._config.pedestrians.period()
        bicycles = self._config.bicycles
        if bicycles.generates():
            out["bicycles_period_s"] = bicycles.period()
        if bicycles.enabled:
            out["bicycle_control"] = bicycles.vehicle_control
        meso = self._config.mesoscopic
        if meso.enabled:
            out["mesoscopic"] = {
                "engine": meso.engine,
                "micro_radius_m": meso.micro_radius_m,
                "meso_radius_m": meso.demote_radius_m,
                "scenario_vehicles": meso.scenario_vehicles,
                # So far this run: what a result read at its end records.
                "to_mesoscopic": self._level_changes[0],
                "to_microscopic": self._level_changes[1],
            }
        out["follow_visibility"] = self._follows_visibility
        out["visibility_m"] = self._visibility
        # When SUMO failed for good and traffic stopped (tick), else None.
        out["gave_up_at_s"] = self._gave_up_at
        return out

    def fidelity_census(self) -> dict[str, int]:
        """SUMO's vehicles are microscopic, the queue model's mesoscopic."""
        if not self._running:
            return {}
        return {
            SimulationFidelity.MICROSCOPIC.value: int(self._traci.vehicle.getIDCount()),
            SimulationFidelity.MESOSCOPIC.value: len(self._meso or ()),
        }

    def require_microscopic(self, entity: Any, world: Any) -> bool:
        """Bring a mesoscopic *entity* back into SUMO and CARLA now, and keep
        it there for the rest of the run."""
        sumo_id = self._meso_id_of(entity)
        if sumo_id is None:
            sumo_id = self._id_of(entity)
            if sumo_id is not None:
                self._stays_microscopic.add(sumo_id)
            return super().require_microscopic(entity, world)
        if not self._to_microscopic(world, sumo_id, self._now()):
            return False
        self._stays_microscopic.add(sumo_id)
        return True

    # ------------------------------------------------------------------
    # Manoeuvres
    # ------------------------------------------------------------------

    def change_lane(
        self,
        entity: Any,
        world: Any,
        direction: LaneChangeDirection,
        start_after_m: float = 0.0,
        lane_change_length_m: float = 0.0,
    ) -> bool:
        """Ask SUMO for a lane change one lane to *direction*.

        With *start_after_m*, it is asked only once the vehicle has driven that
        far.  With *lane_change_length_m*, the crossing is stretched over that
        much driving: a sublane model's vehicle is told each step how far across
        to be (``changeSublane``), with SUMO's own lane changes off, so standing
        stops the crossing too.  SUMO's following looks along the width the
        vehicle takes up, so the vehicle also slows for one ahead anywhere
        between it and the lane's centre.  Vehicles beside and behind it are not
        looked at, and a marking that forbids the change refuses it.

        Returns:
            Whether the request was taken up
            (:meth:`TrafficBackend.change_lane`): ``False`` for a vehicle held
            at its goal, one SUMO simulates mesoscopically or does not drive,
            one started at once with no lane that way (warned of), a stretched
            one the marking forbids, and one SUMO could not be asked for
            (#2898); one SUMO could not be asked for partway through starting
            a stretched crossing is dropped too, so nothing goes on steering
            the vehicle across.  One asked for after some driving is taken up,
            and so is one asked of SUMO at once (``changeLane``) across a
            marking that forbids it: SUMO keeps trying for the change's
            duration, and may not cross.  One taken up that is dropped
            before it is carried out (no lane that way when it is to start,
            its vehicle jumped in a jam teleport) reads as dropped
            (:meth:`lane_change_dropped`); one SUMO never makes across the
            marking does not, as SUMO does not tell.
        """
        if self._held_at_goal(entity, f"a lane change to the {direction.value}"):
            return False
        if self._id_of(entity) is None and self._tm_drives_scenario:
            return self._tm.change_lane(
                entity, world, direction, start_after_m, lane_change_length_m
            )
        if self._meso_id_of(entity) is not None:
            logger.warning(
                "SUMO: %s is simulated mesoscopically, which has no lanes; it "
                "does not change lane",
                self._meso_id_of(entity),
            )
            return False
        sumo_id = self._driven_id(entity, "change_lane")
        if sumo_id is None:
            return False
        self._lane_changes_dropped.discard(sumo_id)
        try:
            pending = self._lane_change_requests.pop(sumo_id, None)
            if pending is not None:
                self._end_lane_change_request(pending)
            if start_after_m <= 0.0 and lane_change_length_m <= 0.0:
                return self._ask_lane_change(sumo_id, direction)
            if lane_change_length_m > 0.0 and self._config.lateral_resolution_m is None:
                logger.warning(
                    "SUMO: lane_change_length_m needs "
                    "traffic.options.lateral_resolution_m (the sublane model), "
                    "which is null; %s makes its own lane change",
                    sumo_id,
                )
                lane_change_length_m = 0.0
                if start_after_m <= 0.0:
                    return self._ask_lane_change(sumo_id, direction)
            # Not aimed anywhere until the crossing starts
            # (_start_lane_change_request): the previous change's target would
            # read as settled before this one has begun, as the
            # TrafficManager's does not.
            self._lane_targets.pop(sumo_id, None)
            tc = self._traci
            request = _LaneChangeRequest(
                sumo_id,
                direction,
                start_after_m,
                lane_change_length_m,
                float(tc.vehicle.getDistance(sumo_id)),
                int(tc.vehicle.getLaneChangeMode(sumo_id)),
            )
            # Its own lane changes would have it cross elsewhere, or back.
            tc.vehicle.setLaneChangeMode(sumo_id, _LANE_CHANGE_MODE_EXTERNAL)
            self._lane_change_requests[sumo_id] = request
            if start_after_m <= 0.0:
                self._start_lane_change_request(request)
                # Dropped at once: no lane that way, or one it may not cross to.
                return sumo_id in self._lane_change_requests
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("SUMO could not change lane for %s: %s", sumo_id, exc)
            # Refused: a request left behind would keep steering the vehicle
            # across (changeSublane) under whatever takes its lane next.
            self._abandon_lane_change_request(sumo_id)
            return False

    def _abandon_lane_change_request(self, sumo_id: str) -> bool:
        """Drop *sumo_id*'s pending lane change, if any, giving the vehicle its
        own lane changes, lateral limits and speed back as far as SUMO lets.

        Returns:
            Whether there was one and SUMO gave all of that back; one SUMO
            could not give it back for (gone, or TraCI refused) is warned of
            and still dropped.
        """
        pending = self._lane_change_requests.pop(sumo_id, None)
        if pending is None:
            return False
        try:
            self._end_lane_change_request(pending)
        except Exception as exc:  # noqa: BLE001 - one must not end the run
            logger.warning(
                "SUMO could not give %s its own lane changes back: %s", sumo_id, exc
            )
            return False
        return True

    def cancel_lane_change(self, entity: Any, world: Any) -> None:
        """Drop *entity*'s lane change still waiting for its ``start_after_m``
        or still being stretched over its ``lane_change_length_m``
        (:meth:`TrafficBackend.cancel_lane_change`), and give the vehicle its
        own lane changes, lateral limits and speed back.  One SUMO was asked
        for at once (``changeLane``) is SUMO's; one the TrafficManager carries
        out for a vehicle SUMO leaves to it is dropped there.
        """
        sumo_id = self._id_of(entity)
        if sumo_id is None:
            if self._tm_drives_scenario:
                self._tm.cancel_lane_change(entity, world)
            return
        pending = self._lane_change_requests.get(sumo_id)
        if pending is None or not self._abandon_lane_change_request(sumo_id):
            return
        logger.info(
            "SUMO: the %s lane change asked of %s was cancelled",
            pending.direction.value,
            sumo_id,
        )

    def _ask_lane_change(self, sumo_id: str, direction: LaneChangeDirection) -> bool:
        """Ask SUMO for a lane change of its own one lane to *direction*;
        whether it was asked: not where there is no lane that way.  Across a
        marking that forbids it, it is asked all the same (warned of): SUMO
        keeps trying for the change's duration, and may not cross."""
        tc = self._traci
        lane = tc.vehicle.getLaneIndex(sumo_id)
        step = _lane_step(direction, self._lefthand)
        if not self._lane_exists(sumo_id, lane + step, direction, along_route=True):
            # Not aimed anywhere, as the TrafficManager's is not: an earlier
            # change's target would read as settled.
            self._lane_targets.pop(sumo_id, None)
            return False
        if not self._lane_change_allowed(sumo_id, step):
            # SUMO obeys the line (a solid one, as roadgen reads the map).
            # CARLA's TrafficManager is taken to obey it too (its
            # _lane_change_allowed; not checked against a CARLA here).
            logger.warning(
                "SUMO: the marking on %s forbids %s a lane change %s; SUMO "
                "keeps trying for the change's duration and may not cross",
                tc.vehicle.getLaneID(sumo_id),
                sumo_id,
                direction.value,
            )
        tc.vehicle.changeLane(sumo_id, lane + step, LANE_CHANGE_DURATION_S)
        self._lane_targets[sumo_id] = lane + step
        return True

    def _lane_exists(
        self,
        sumo_id: str,
        target_lane: int,
        direction: LaneChangeDirection,
        along_route: bool = False,
    ) -> bool:
        """Whether *sumo_id* has a lane *target_lane* to change into; warns,
        as the TrafficManager does, when it has not (#4265).

        SUMO takes a ``changeLane`` to a lane there is not and ignores it, and
        its change permissions of a lane there is not are every class's.  A
        stretched crossing is steered on the edge the vehicle is on, so the
        lane has to be there.

        A lane change asked of SUMO *along_route* (``changeLane``) is checked
        along the road ahead: SUMO compares the vehicle's lane index with the
        one asked for at each step of the lane change's duration, so a lane
        index past the edge's last lane, or -1, moves the vehicle over on any
        lane ahead with a lane beside it that way.  It is refused only when
        none of the lanes it can reach (:meth:`_reachable_lanes`) has one; else
        it is asked of SUMO as it always was, its target recorded as SUMO's
        lane index (one off the edge never reads as finished).
        """
        tc = self._traci
        here = str(tc.vehicle.getRoadID(sumo_id))
        lanes = int(tc.edge.getLaneNumber(here))
        if 0 <= target_lane < lanes:
            return True
        if along_route:
            try:
                reachable = self._reachable_lanes(sumo_id)
                for lane in reachable:
                    edge, index = lane_edge(lane), int(lane.rsplit("_", 1)[1])
                    if target_lane < 0 and index > 0:
                        return True
                    if target_lane >= 0 and index < (
                        int(tc.edge.getLaneNumber(edge)) - 1
                    ):
                        return True
            except Exception:  # noqa: BLE001 - when in doubt, SUMO decides
                return True
        logger.warning("SUMO: %s: no lane %s to change into", sumo_id, direction.value)
        return False

    def _reachable_lanes(self, sumo_id: str) -> set[str]:
        """The lanes *sumo_id* can drive onto from its own along what is left
        of its route without changing lane: its own, and those its lane's
        links lead to, edge after edge of the route, with the junctions'
        internal lanes between them.

        Only the lanes a link leads to, not every lane of the edges reached:
        with every lane of the edge it is on, a vehicle on the kerb lane of a
        two-lane road would always have a lane to the right (#4265).  A lane
        beside these is reached only by a lane change: the one asked for
        moves the vehicle there only from one of these that has a lane
        beside it that way, which is asked of SUMO anyway.  Where a
        lane change of SUMO's own would take it is not foreseen.
        """
        tc = self._traci
        route = [str(edge) for edge in tc.vehicle.getRoute(sumo_id)]
        here = int(tc.vehicle.getRouteIndex(sumo_id))
        lane = str(tc.vehicle.getLaneID(sumo_id))
        # An internal lane leads onto the route's next edge.
        waiting = [(lane, here + 1 if lane.startswith(":") else here)]
        seen: set[tuple[str, int]] = set()
        while waiting:
            lane, index = waiting.pop()
            if (lane, index) in seen or not 0 <= index < len(route):
                continue
            seen.add((lane, index))
            internal = lane.startswith(":")
            if not internal and lane_edge(lane) != route[index]:
                continue
            following = index if internal else index + 1
            if following >= len(route):
                continue
            for link in tc.lane.getLinks(lane):
                to, via = str(link[0]), str(link[4])
                if lane_edge(to) != route[following]:
                    continue
                waiting.append((via if via else to, following))
        return {lane for lane, _ in seen}

    def _lane_change_allowed(self, sumo_id: str, step: int) -> bool:
        """Whether the marking lets *sumo_id* cross *step* lanes from its own."""
        tc = self._traci
        allowed = tc.lane.getChangePermissions(tc.vehicle.getLaneID(sumo_id), step)
        return tc.vehicle.getVehicleClass(sumo_id) in allowed

    def _carry_out_lane_changes(self) -> None:
        """Start each asked-for lane change once its vehicle has driven far
        enough, and tell a started one how far across to be."""
        if len(self._lane_change_requests) == 0:
            return
        on_the_road = set(self._traci.vehicle.getIDList())
        for sumo_id, request in list(self._lane_change_requests.items()):
            if sumo_id not in on_the_road:
                del self._lane_change_requests[sumo_id]
                self._drop_lane_change_request(request)
                continue
            try:
                self._carry_out_lane_change(request, on_the_road)
            except Exception as exc:  # noqa: BLE001 - one must not end the run
                logger.warning("SUMO could not change lane for %s: %s", sumo_id, exc)
                # Dropped, the vehicle gets its own lane changes, lateral
                # limits and speed back: left in the crossing's, it would keep
                # SUMO's lane changes off for the rest of the run.
                self._abandon_lane_change_request(sumo_id)
                # Dropped, never settled: a crossing already past halfway
                # would read as finished on its target lane while it is
                # still crossing, with nothing steering it on (#2898).
                self._lane_targets.pop(sumo_id, None)
                self._lane_changes_dropped.add(sumo_id)

    def _drop_lane_change_request(self, request: "_LaneChangeRequest") -> None:
        """Drop the lane change of *request*'s vehicle, off SUMO's road: gone
        from SUMO, or mid-jump in a jam teleport (``--time-to-teleport`` in
        ``sumo_args``), which getIDList leaves out for the whole jump.  The
        one that jumps lands on another road, off the lane it was to cross
        from, and drives on: it gets its own lane changes, lateral limits and
        speed back, not SUMO's lane changes off for the rest of the run
        (#4010), and its lane change never reads as finished."""
        sumo_id = request.sumo_id
        self._lane_targets.pop(sumo_id, None)
        self._lane_changes_dropped.add(sumo_id)
        if sumo_id not in self._traci.vehicle.getTeleportingIDList():
            return  # Gone from SUMO: nothing to give back.
        try:
            self._end_lane_change_request(request)
        except Exception as exc:  # noqa: BLE001 - one must not end the run
            logger.warning("SUMO could not drop %s's lane change: %s", sumo_id, exc)
            return
        logger.warning(
            "SUMO: %s jumped in a jam teleport; the %s lane change asked of it "
            "will not happen",
            sumo_id,
            request.direction.value,
        )

    def _carry_out_lane_change(
        self, request: "_LaneChangeRequest", on_the_road: set[str]
    ) -> None:
        tc = self._traci
        sumo_id = request.sumo_id
        driven = float(tc.vehicle.getDistance(sumo_id)) - request.from_m
        if not request.started:
            if driven < request.start_after_m:
                return
            self._start_lane_change_request(request)
            if sumo_id not in self._lane_change_requests:
                return
            driven = 0.0
        progress = driven / request.length_m
        if progress >= 1.0:
            self._end_lane_change_request(request)
            del self._lane_change_requests[sumo_id]
            return
        lateral = float(tc.vehicle.getLateralLanePosition(sumo_id))
        # To the left of the centre of the lane it goes to: SUMO's lateral
        # position is of the lane it is on, which changes halfway across.
        if tc.vehicle.getLaneIndex(sumo_id) != request.target_lane:
            lateral -= request.across_m
        wanted = request.start_offset_m * 0.5 * (1.0 + math.cos(math.pi * progress))
        tc.vehicle.changeSublane(sumo_id, wanted - lateral)
        self._slow_for_way_ahead(request, lateral, on_the_road)

    def _start_lane_change_request(self, request: "_LaneChangeRequest") -> None:
        """Start the crossing, or hand it to SUMO without a length to it."""
        tc = self._traci
        sumo_id = request.sumo_id
        request.started = True
        request.from_m = float(tc.vehicle.getDistance(sumo_id))
        if request.length_m <= 0.0:
            if not self._ask_lane_change(sumo_id, request.direction):
                self._lane_changes_dropped.add(sumo_id)
            self._end_lane_change_request(request)
            self._lane_change_requests.pop(sumo_id, None)
            return
        step = _lane_step(request.direction, self._lefthand)
        lane = tc.vehicle.getLaneIndex(sumo_id)
        edge = tc.vehicle.getRoadID(sumo_id)
        if not edge.startswith(":") and not self._lane_exists(
            sumo_id, lane + step, request.direction
        ):
            self._end_lane_change_request(request)
            self._lane_change_requests.pop(sumo_id, None)
            self._lane_changes_dropped.add(sumo_id)
            return
        if edge.startswith(":") or not self._lane_change_allowed(sumo_id, step):
            logger.warning(
                "SUMO: a lane change %s is not allowed for %s on %s; it will not "
                "happen",
                request.direction.value,
                sumo_id,
                tc.vehicle.getLaneID(sumo_id),
            )
            self._end_lane_change_request(request)
            self._lane_change_requests.pop(sumo_id, None)
            self._lane_changes_dropped.add(sumo_id)
            return
        width = float(tc.lane.getWidth(tc.vehicle.getLaneID(sumo_id)))
        target_width = float(tc.lane.getWidth(f"{edge}_{lane + step}"))
        request.target_lane = lane + step
        request.across_m = step * 0.5 * (width + target_width)
        lateral = float(tc.vehicle.getLateralLanePosition(sumo_id))
        request.start_offset_m = lateral - request.across_m
        # What limits a crossing here is its length.  Standing still is not
        # let go of: _no_sidestep_standing.
        request.max_lateral_speed = float(tc.vehicle.getMaxSpeedLat(sumo_id))
        request.lateral_accel = tc.vehicle.getParameter(
            sumo_id, "laneChangeModel.lcAccelLat"
        )
        tc.vehicle.setMaxSpeedLat(sumo_id, _CROSSING_MAX_LATERAL_SPEED_MPS)
        tc.vehicle.setParameter(
            sumo_id, "laneChangeModel.lcAccelLat", f"{_CROSSING_LATERAL_ACCEL_MPS2:g}"
        )
        self._lane_targets[sumo_id] = lane + step

    def _end_lane_change_request(self, request: "_LaneChangeRequest") -> None:
        """Give the vehicle its own lane changes, lateral limits and speed back."""
        vehicle = self._traci.vehicle
        sumo_id = request.sumo_id
        vehicle.setLaneChangeMode(sumo_id, request.lane_change_mode)
        if request.max_lateral_speed >= 0.0:
            vehicle.setMaxSpeedLat(sumo_id, request.max_lateral_speed)
            request.max_lateral_speed = -1.0
        if request.lateral_accel:
            vehicle.setParameter(
                sumo_id, "laneChangeModel.lcAccelLat", request.lateral_accel
            )
            request.lateral_accel = ""
        if request.slowed:
            vehicle.setSpeed(sumo_id, self._commanded.get(sumo_id, -1.0))
            request.slowed = False

    def _slow_for_way_ahead(
        self, request: "_LaneChangeRequest", lateral: float, on_the_road: set[str]
    ) -> None:
        """Hold a crossing vehicle to the speed it can slow to the speed of what
        is ahead of it from, anywhere between it and the lane's centre.

        *lateral* is how far it is from that centre, as SUMO's lateral
        position: to the left, or to the right in a left-hand-traffic network.
        """
        vehicle = self._traci.vehicle
        sumo_id = request.sumo_id
        heading = math.radians(
            float(
                self._traci.lane.getAngle(
                    vehicle.getLaneID(sumo_id), vehicle.getLanePosition(sumo_id)
                )
            )
        )
        # SUMO's angles are a compass's: clockwise from north, y north.
        forward_x, forward_y = math.sin(heading), math.cos(heading)
        right_x, right_y = math.cos(heading), -math.sin(heading)
        x, y = vehicle.getPosition(sumo_id)
        length = float(vehicle.getLength(sumo_id))
        width = float(vehicle.getWidth(sumo_id))
        safest = -1.0
        for other in on_the_road:
            if other == sumo_id:
                continue
            other_x, other_y = vehicle.getPosition(other)
            other_length = float(vehicle.getLength(other))
            # A position is of the front bumper.
            ahead = (
                (other_x - x) * forward_x
                + (other_y - y) * forward_y
                + 0.5 * (length - other_length)
            )
            beside = (other_x - x) * right_x + (other_y - y) * right_y
            safe = crossing_safe_speed(
                ahead,
                beside,
                lateral if self._lefthand else -lateral,
                0.5 * length,
                0.5 * width,
                0.5 * other_length,
                0.5 * float(vehicle.getWidth(other)),
                float(vehicle.getSpeed(other)),
            )
            if safe >= 0.0 and (safest < 0.0 or safe < safest):
                safest = safe
        own = self._commanded.get(sumo_id, -1.0)
        if own < 0.0:
            own = float(vehicle.getAllowedSpeed(sumo_id))
        if 0.0 <= safest < own:
            vehicle.setSpeed(sumo_id, safest)
            request.slowed = True
        elif request.slowed:
            vehicle.setSpeed(sumo_id, self._commanded.get(sumo_id, -1.0))
            request.slowed = False

    def lane_change_finished(self, entity: Any, world: Any) -> bool:
        """Whether *entity* is on its target lane, near the centre."""
        sumo_id = self._id_of(entity)
        if sumo_id is None and self._tm_drives_scenario:
            return self._tm.lane_change_finished(entity, world)
        if sumo_id is None or sumo_id not in self._lane_targets:
            return False
        try:
            import sumolib  # noqa: PLC0415

            vehicle = self._traci.vehicle
            if vehicle.getLaneIndex(sumo_id) != self._lane_targets[sumo_id]:
                return False
            # Measured from where the vehicle is drawn: a continuous lane change
            # moves onto the new lane halfway across, and SUMO's own lateral
            # position says nothing of the rest of the way.
            shape = self._net.getLane(vehicle.getLaneID(sumo_id)).getShape()
            distance = sumolib.geomhelper.distancePointToPolygon(
                vehicle.getPosition(sumo_id), shape
            )
            return bool(distance < LANE_CHANGE_SETTLED_M)
        except Exception:  # noqa: BLE001
            return False

    def lane_change_dropped(self, entity: Any, world: Any) -> bool:
        """Whether *entity*'s lane change, taken up, was dropped before it
        was carried out (:meth:`TrafficBackend.lane_change_dropped`, #2898):
        one to start after some driving that found no lane that way, or one
        the marking forbids, when it was to start (warned of); one whose
        vehicle jumped in a jam teleport or left SUMO's road; one TraCI
        refused partway.  A ``changeLane`` SUMO never makes across a
        marking that forbids it is not: SUMO keeps trying for the change's
        duration, and does not say whether it gave up."""
        sumo_id = self._id_of(entity)
        if sumo_id is None and self._tm_drives_scenario:
            return self._tm.lane_change_dropped(entity, world)
        if sumo_id is None:
            sumo_id = self._meso_id_of(entity)
        return sumo_id is not None and sumo_id in self._lane_changes_dropped

    def set_desired_speed(self, entity: Any, world: Any, speed_kmh: float) -> None:
        """Hold *speed_kmh* (SUMO still keeps its distance to the leader)."""
        if self._id_of(entity) is None and self._tm_drives_scenario:
            self._tm.set_desired_speed(entity, world, speed_kmh)
            return
        speed = max(speed_kmh, 0.0) / 3.6
        meso_id = self._meso_id_of(entity)
        if meso_id is not None and self._meso is not None:
            self._meso.set_speed_cap(meso_id, speed, self._now())
            self._commanded[meso_id] = speed
            return
        if speed > 0.0:
            if self._held_at_goal(
                entity, f"a speed of {speed_kmh:.0f} km/h", paced=True
            ):
                return  # driven to its goal in CARLA, and stopped there
        elif self._approaching(entity):
            return  # driven to its goal in CARLA, and stopped there
        if self._waits(entity, settling=False):
            # Not on SUMO's road yet: held for when SUMO drives it.  (Moving
            # it there keeps its speed: no need to wait for the move.)
            self._waiting_speeds[id(entity)] = speed
            return
        sumo_id = self._driven_id(entity, "set_desired_speed")
        if sumo_id is None:
            return
        # Newer than one held for it before it was on SUMO's road.
        self._waiting_speeds.pop(id(entity), None)
        try:
            self._traci.vehicle.setSpeed(sumo_id, speed)
        except Exception as exc:  # noqa: BLE001
            logger.warning("SUMO could not set the speed of %s: %s", sumo_id, exc)
            return
        self._commanded[sumo_id] = speed

    def turn_at_junction(
        self, entity: Any, world: Any, direction: TurnDirection, **kwargs: Any
    ) -> None:
        """Route *entity* *direction* at the next junction offering that turn.

        Raises:
            ValueError: For :attr:`TurnDirection.U_TURN`, which no backend
                makes (:func:`~..base.refuse_u_turn`).
        """
        refuse_u_turn(direction, "SumoTrafficBackend")
        if self._held_at_goal(entity, f"a {direction.value} turn"):
            return
        if self._id_of(entity) is None and self._tm_drives_scenario:
            self._tm.turn_at_junction(entity, world, direction, **kwargs)
            return
        meso_id = self._meso_id_of(entity)
        if meso_id is not None and self._meso is not None:
            turn = self._turn_route(self._meso.vehicle(meso_id).link, direction)
            if turn is None:
                logger.warning("SUMO: no %s turn ahead of %s", direction.value, meso_id)
            else:
                self._meso.set_route(meso_id, turn)
            return
        sumo_id = self._driven_id(entity, "turn_at_junction")
        if sumo_id is None:
            return
        try:
            edge = self._traci.vehicle.getRoadID(sumo_id)
            route = self._turn_route(edge, direction, self._vclass(sumo_id))
            if route is None:
                logger.warning(
                    "SUMO: no %s turn within %d edges of %s for %s",
                    direction.value,
                    TURN_SEARCH_EDGES,
                    edge,
                    sumo_id,
                )
                return
            self._traci.vehicle.setRoute(sumo_id, route)
        except Exception as exc:  # noqa: BLE001
            logger.warning("SUMO could not turn %s: %s", sumo_id, exc)

    def follow_route(self, entity: Any, world: Any, stops: Any) -> None:
        """Route a vehicle SUMO drives through *stops* (Lanelet2 poses): the
        lanes along the route matched to SUMO's edges (:meth:`_set_route`).
        One not in SUMO yet -- before the run starts, or parked under the map
        -- is routed once SUMO drives it; one the TrafficManager drives is
        handed to it."""
        if self._id_of(entity) is None and self._tm_drives_scenario:
            self._tm.follow_route(entity, world, stops)
            return
        if self._approaching(entity):
            return  # driven to its goal in CARLA
        if self._waits(entity):
            self._waiting_routes[id(entity)] = list(stops)
            return
        sumo_id = self._id_of(entity)
        if sumo_id is None:
            self._unavailable("follow_route", entity)
            return
        self._set_route(sumo_id, list(stops))

    def end_route(self, entity: Any, world: Any) -> None:
        """A route SUMO drove changed nothing else (its lane-change mode is
        left as it was); one handed to the TrafficManager (:meth:`follow_route`)
        is ended there."""
        if self._tm_drives_scenario:
            self._tm.end_route(entity, world)

    def finish_at(self, entity: Any, world: Any, points: Any) -> bool:
        """Drive a vehicle SUMO drives the rest of the way along *points*
        itself, off SUMO and published into it, and stop it on the last
        (:class:`~..final_approach.FinalApproach`): SUMO stops a vehicle in
        its lane's middle, and one that stopped beside a lorry in the
        recording would stop on it (vehicle_134).  Where that cannot be, SUMO
        stops it on the lane of its route there (:meth:`_stop_on_lane`).
        ``False`` where neither can -- too near to stop, off its route."""
        del world
        actor = getattr(entity, "actor", None)
        sumo_id = self._id_of(entity)
        if sumo_id is None:
            # Not SUMO's to drive yet -- just come up, published till it is
            # placed -- and driven to its goal all the same, from where it
            # is (vehicle_96: otherwise SUMO drove its first metres down its
            # lane's middle, onto a bus's corner it was to pass).
            sumo_id = self._published_id(actor)
        if sumo_id is None or not self._running or len(points) == 0:
            return False
        if actor is not None:
            from ..final_approach import (  # noqa: PLC0415
                APPROACH_SPEED_MPS,
                FinalApproach,
            )

            try:
                velocity = actor.get_velocity()
                # At the speed it comes at: begun well before its goal (to
                # move over as the recording did), it is not held to a crawl.
                approach = FinalApproach(
                    actor,
                    actor.get_location(),
                    list(points),
                    stop=True,
                    speed=max(APPROACH_SPEED_MPS, math.hypot(velocity.x, velocity.y)),
                )
            except (AttributeError, RuntimeError) as exc:
                logger.debug("SUMO: %s drives on in SUMO: %s", sumo_id, exc)
            else:
                if sumo_id in self._driven:
                    del self._driven[sumo_id]
                    self._let_go(sumo_id)
                    # Published for good: no junction unstick to undo.
                    self._unstuck.pop(sumo_id, None)
                    self._standing_since.pop(sumo_id, None)
                    self._hand_over(sumo_id, actor)
                # Not taken back by a resume() to come, nor routed.
                self._forget_handed(sumo_id)
                self._unplaced.pop(sumo_id, None)
                self._settling.discard(sumo_id)
                self._approaches[sumo_id] = approach
                logger.info(
                    "SUMO: %s is driven the last %.0f m to its goal in CARLA, "
                    "published into SUMO",
                    sumo_id,
                    approach.length,
                )
                return True
        return self._stop_on_lane(sumo_id, points)

    def _stop_on_lane(self, sumo_id: str, points: Any) -> bool:
        """Stop *sumo_id* where *points* end, on the lane of its route there,
        and keep it standing; ``False`` where SUMO refuses."""
        tc = self._traci
        end = points[-1]
        before = points[-2] if len(points) > 1 else None
        heading = None
        if before is not None:
            # SUMO's y is CARLA's mirrored.
            heading = math.degrees(math.atan2(-(end.y - before.y), end.x - before.x))
        x, y = carla_xy_to_sumo(end.x, end.y, self._offset)
        try:
            route = list(tc.vehicle.getRoute(sumo_id))
            ahead = set(route[max(tc.vehicle.getRouteIndex(sumo_id), 0) :])
            place = self._lane_at(x, y, heading, self._vclass(sumo_id), ahead)
            if place is None:
                logger.warning("SUMO: %s has no lane of its route to stop on", sumo_id)
                return False
            lane, offset = place
            # SUMO stops the front bumper there; the point is the middle.
            length = float(tc.vehicle.getLength(sumo_id))
            pos = min(offset + length / 2.0, float(lane.getLength()) - 0.1)
            tc.vehicle.setStop(
                sumo_id,
                lane.getEdge().getID(),
                pos=pos,
                laneIndex=lane.getIndex(),
                duration=_STAND_S,
            )
        except Exception as exc:  # noqa: BLE001 - the caller stops it instead
            logger.warning("SUMO could not stop %s at its goal: %s", sumo_id, exc)
            return False
        logger.info(
            "SUMO: %s stops at its goal on %s_%d at %.1f m",
            sumo_id,
            lane.getEdge().getID(),
            lane.getIndex(),
            pos,
        )
        return True

    def _set_route(self, sumo_id: str, stops: list[Any]) -> None:
        """Route *sumo_id* along the Lanelet2 route through *stops*: the
        route's points every :data:`_ROUTE_STEP_M` metres, each on the SUMO
        lane nearest it that runs its way, the edges of those lanes joined by
        SUMO's shortest paths, from the edge the vehicle is on."""
        from ...coordinate.map_manager import MapManager  # noqa: PLC0415
        from ...coordinate.transform import to_carla_location  # noqa: PLC0415
        from ...odd.route_plan import (  # noqa: PLC0415
            PlannedRoute,
            RouteError,
            route_poses,
        )

        mm = MapManager.get_instance()
        route = PlannedRoute(start=stops[0], goal=stops[-1], via=tuple(stops[1:-1]))
        try:
            poses = route_poses(route, mm.lanelet_map, mm.routing_graph, _ROUTE_STEP_M)
        except RouteError as error:
            logger.warning("SUMO: no route for %s to follow: %s", sumo_id, error)
            return
        points = [to_carla_location(pose) for pose in poses]
        xy = [carla_xy_to_sumo(p.x, p.y, self._offset) for p in points]
        vclass = self._vclass(sumo_id)
        edges: list[str] = []
        for i, (x, y) in enumerate(xy):
            a, b = xy[max(i - 1, 0)], xy[min(i + 1, len(xy) - 1)]
            heading = (
                math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
                if (a, b) != ((x, y), (x, y))
                else None
            )
            place = self._lane_at(x, y, heading, vclass)
            if place is None:
                continue
            edge = place[0].getEdge().getID()
            if not edges or edges[-1] != edge:
                edges.append(edge)
        tc = self._traci
        try:
            route_now = list(tc.vehicle.getRoute(sumo_id))
            index = max(tc.vehicle.getRouteIndex(sumo_id), 0)
            here = route_now[index] if route_now else tc.vehicle.getRoadID(sumo_id)
            start = [here]
            lane = str(tc.vehicle.getLaneID(sumo_id))
            if lane.startswith(":"):
                # Inside a junction, on the lane to the edge it leaves by:
                # the route goes on from that edge.
                links = tc.lane.getLinks(lane)
                if links:
                    after = lane_edge(links[0][0])
                    if after != here:
                        start.append(after)
            if (
                len(start) > 1
                and start[-1] not in edges
                and here in edges
                and self._onto_route_lane(sumo_id, here, edges, stops)
            ):
                return  # routed once on the junction lane of its route
            if start[-1] in edges:
                edges = edges[edges.index(start[-1]) + 1 :]
            elif here in edges:
                edges = edges[edges.index(here) + 1 :]
            joined = self._join_edges([*start, *edges], vclass)
            tc.vehicle.setRoute(sumo_id, self._continue_route(joined, vclass=vclass))
        except Exception as exc:  # noqa: BLE001 - one vehicle must not end the run
            logger.warning("SUMO could not route %s: %s", sumo_id, exc)
            return
        logger.info(
            "SUMO: %s routed along %d edge(s): %s", sumo_id, len(joined), joined
        )

    def _onto_route_lane(
        self, sumo_id: str, here: str, edges: list[str], stops: list[Any]
    ) -> bool:
        """Put *sumo_id*, on a junction lane that leads off its route, on the
        junction lane from *here* to the route's next edge nearest its car,
        and route it once SUMO has moved it (:meth:`_place_driven`).  Placed
        by position, a car in a junction is put on whichever of the lanes
        across it is nearest -- straight on, for vehicle_40 turning left.
        ``False`` (it is routed from where it is) with no such lane, no car,
        or once tried already."""
        from sumolib.geomhelper import distancePointToPolygon  # noqa: PLC0415

        index = edges.index(here)
        entity = self._driven.get(sumo_id)
        actor = getattr(entity, "actor", None)
        if index + 1 >= len(edges) or actor is None or sumo_id in self._rerouted:
            return False
        try:
            conns = self._net.getEdge(here).getConnections(
                self._net.getEdge(edges[index + 1])
            )
        except Exception:  # noqa: BLE001 - an edge sumolib does not know
            return False
        pose = self._carla_pose_to_sumo(actor)
        vias = [c.getViaLaneID() for c in conns if c.getViaLaneID()]
        if not vias:
            return False
        via = min(
            vias,
            key=lambda lane: distancePointToPolygon(
                (pose.x, pose.y), self._net.getLane(lane).getShape()
            ),
        )
        edge_id, lane_index = via.rsplit("_", 1)
        try:
            self._traci.vehicle.moveToXY(
                sumo_id, edge_id, int(lane_index), pose.x, pose.y, pose.heading_deg, 0
            )
        except Exception as exc:  # noqa: BLE001 - routed from where it is
            logger.debug("SUMO could not move %s onto %s: %s", sumo_id, via, exc)
            return False
        self._rerouted.add(sumo_id)
        self._waiting_routes[id(entity)] = list(stops)
        self._settling.add(sumo_id)
        logger.info(
            "SUMO: %s is put on %s, the junction lane of its route", sumo_id, via
        )
        return True

    def _join_edges(self, edges: list[str], vclass: str) -> list[str]:
        """*edges* in order, each joined to the one before it by SUMO's
        shortest path where they do not meet; one no path reaches is left
        out."""
        joined = [edges[0]]
        for edge in edges[1:]:
            if edge == joined[-1]:
                continue
            last = self._net.getEdge(joined[-1])
            nxt = self._net.getEdge(edge)
            if nxt in last.getOutgoing():
                joined.append(edge)
                continue
            path, _cost = self._net.getShortestPath(last, nxt, vClass=vclass)
            if path is None:
                logger.debug("SUMO: no way from %s to %s", joined[-1], edge)
                continue
            joined.extend(e.getID() for e in path[1:])
        return joined

    def _lane_at(
        self,
        x: float,
        y: float,
        heading: Optional[float],
        vclass: str,
        edges: Optional[Collection[str]] = None,
        *,
        radius: float = _ROUTE_LANE_RADIUS_M,
        max_turn: float = _ROUTE_HEADING_DEG,
    ) -> Optional[tuple[Any, float]]:
        """The SUMO lane (sumolib's) within *radius* of the SUMO point (*x*,
        *y*), nearest it, that a *vclass* may use, runs within *max_turn*
        degrees of *heading* (degrees from SUMO's x axis) there and, given
        *edges*, is on one of them; with the distance along it of the point.
        Not a junction's."""
        from sumolib.geomhelper import (  # noqa: PLC0415
            polygonOffsetWithMinimumDistanceToPoint,
        )

        best: Optional[tuple[Any, float]] = None
        best_distance = math.inf
        for lane, distance in self._net.getNeighboringLanes(
            x, y, radius, includeJunctions=False
        ):
            if not lane.allows(vclass) or distance >= best_distance:
                continue
            if lane.getEdge().getID().startswith(":"):
                continue
            if edges is not None and lane.getEdge().getID() not in edges:
                continue
            shape = lane.getShape()
            offset = polygonOffsetWithMinimumDistanceToPoint((x, y), shape)
            if heading is not None and not _runs_along(
                shape, offset, heading, max_turn
            ):
                continue
            best, best_distance = (lane, offset), distance
        return best

    def release(self, entity: Any, world: Any) -> None:
        """Stop driving *entity* in SUMO and publish it there instead.

        The vehicle stays in SUMO -- SUMO's own traffic still has to see it --
        but as one CARLA drives, like the ego: its pose is pushed in every tick
        rather than pulled out.  A lane change it waits to start or is
        stretched over is dropped, as :meth:`cancel_lane_change` drops it.
        """
        if self._tm_drives_scenario:
            self._tm.release(entity, world)
            return
        self._released.add(id(entity))
        if self._meso_id_of(entity) is not None:
            # CARLA drives it from now on, which needs it in CARLA.
            self.require_microscopic(entity, world)
        sumo_id = self._id_of(entity)
        if sumo_id is None or not self._running:
            # Not in SUMO yet: start() publishes it rather than driving it.
            return
        self._driven.pop(sumo_id, None)
        # A lane change still waiting or being stretched is dropped, as
        # cancel_lane_change drops it: carried on, it would act on a vehicle
        # CARLA drives, and the lane-change mode saved below would be its
        # external one, SUMO's lane changes off after resume() (#4203).
        self._drop_released_lane_change(sumo_id)
        actor = getattr(entity, "actor", None)
        if actor is None:
            return
        # Going on through a junction (_unstick_junctions): the speed mode it
        # had before is the one resume() puts back.
        unstuck = self._unstuck.pop(sumo_id, None)
        self._standing_since.pop(sumo_id, None)
        modes = self._hand_over(sumo_id, actor)
        if modes is not None:
            speed_mode = modes[0] if unstuck is None else unstuck
            self._handed[id(entity)] = (sumo_id, speed_mode, modes[1])
        logger.info("SUMO: %s released; it is published from CARLA now", sumo_id)

    def _drop_released_lane_change(self, sumo_id: str) -> None:
        """Drop the lane change *sumo_id* waits to start or is stretched over,
        released mid-way, and give it its own lane changes, lateral limits and
        speed back; its lane change never reads as finished.  One SUMO was
        asked for at once (``changeLane``) is left as it is."""
        pending = self._lane_change_requests.pop(sumo_id, None)
        if pending is None:
            return
        self._lane_targets.pop(sumo_id, None)
        try:
            self._end_lane_change_request(pending)
        except Exception as exc:  # noqa: BLE001 - one must not end the run
            logger.warning(
                "SUMO could not drop the lane change of released %s: %s",
                sumo_id,
                exc,
            )
            return
        logger.info(
            "SUMO: %s released; the %s lane change asked of it will not happen",
            sumo_id,
            pending.direction.value,
        )

    def resume(self, entity: Any, world: Any) -> None:
        """Drive *entity* in SUMO again, from where CARLA has it now.

        While released its pose was pushed into SUMO every tick, so SUMO
        takes it over where the action left it, with the speed and
        lane-change modes it had and the speed set_desired_speed() last held
        it at; its pose is pulled out each tick again.
        """
        if self._tm_drives_scenario:
            self._tm.resume(entity, world)
            return
        self._released.discard(id(entity))
        handed = self._handed.pop(id(entity), None)
        actor = getattr(entity, "actor", None)
        if (
            self._gave_up_at is not None
            and actor is not None
            and (
                handed is not None
                or self._id_of(entity) is not None
                # Released as it came up, before a step put it on SUMO's road.
                or any(
                    arriving is entity
                    and self._drives_on_arrival(arriving_actor, entity)
                    for arriving_actor, arriving in self._arriving.values()
                )
            )
        ):
            # Handed back after SUMO failed for good (_give_up): nothing
            # drives it on, so it stops rather than keeping what the action
            # last gave it (#2082).
            self._stop_vehicle(actor)
            return
        if handed is None or not self._running:
            # Never released while SUMO drove it: start() drives it, or it
            # was never SUMO's to drive.
            return
        sumo_id, speed_mode, lane_change_mode = handed
        self._take_back(
            sumo_id,
            (speed_mode, lane_change_mode),
            self._commanded.get(sumo_id, -1.0),
            _DRIVEN_COLOR,
        )
        self._driven[sumo_id] = entity
        self._draw_released_overrides(sumo_id)
        logger.info("SUMO: %s resumed; SUMO drives it again", sumo_id)

    # ------------------------------------------------------------------
    # The scenario's pedestrians
    # ------------------------------------------------------------------

    def adopt_pedestrian(self, entity: Any) -> None:
        """Remember *entity*; with ``scenario_pedestrians=sumo`` SUMO walks it
        from when the run starts."""
        self._pedestrian_entities.append(entity)

    def walk_straight(
        self, entity: Any, speed_ms: float, yaw_deg: Optional[float] = None
    ) -> bool:
        """Walk a scenario pedestrian SUMO walks straight ahead at *speed_ms*,
        the way its walker faces (or along *yaw_deg*, a CARLA yaw); zero
        stands it where it is.

        The walk is TraCI's, not SUMO's pedestrian model: each step the person
        is moved on along the line (``person.moveToXY``, onto whatever lane is
        there, so SUMO's traffic sees it on the road), and its walker follows
        it -- off the kerb and across the road where it stands, as
        ``WalkStraightAction`` means, until it is stopped.
        """
        person = self._walked_id(entity)
        if person is None or not self._running:
            return False
        actor = getattr(entity, "actor", None)
        if actor is None:
            return False
        role = str(getattr(entity, "role_name", person))
        if speed_ms <= 0.0:
            # Where SUMO has it, facing the way it walked (or, never sent on
            # a walk, the way its walker faces): SUMO's own angle may be a
            # crossing's backward one (_person_angle()).
            walk = self._walking.pop(person, None)
            heading = (
                walk[2] if walk is not None else self._walker_pose(actor).heading_deg
            )
            self._walk(actor, self._person_carla_pose(person, heading), 0.0)
            logger.info("SUMO: pedestrian '%s' stands where it is", role)
            return True
        pose = self._walker_pose(actor, yaw_deg)
        self._walking[person] = (pose.x, pose.y, pose.heading_deg, float(speed_ms))
        logger.info(
            "SUMO walks pedestrian '%s' straight on at %.2f m/s", role, speed_ms
        )
        return True

    def release_pedestrian(self, entity: Any, world: Any) -> None:
        """Stop walking *entity* in SUMO and publish it there instead: an
        action moves its walker itself from now on."""
        del world
        self._released_pedestrians.add(id(entity))
        person = self._walked_id(entity)
        if person is None or not self._running:
            # Not in SUMO yet: start() leaves it to be published.
            return
        self._publish_walked(person)
        logger.info(
            "SUMO: pedestrian '%s' released; it is published from CARLA now",
            str(getattr(entity, "role_name", person)),
        )

    def _walked_id(self, entity: Any) -> Optional[str]:
        for person, walked in self._walked.items():
            if walked is entity:
                return person
        return None

    def _take_pedestrian(self, entity: Any) -> None:
        """Put the scenario's pedestrian *entity* into SUMO as a person SUMO
        walks.  Until it is sent on a walk it stands where its walker stands
        (:meth:`_push_walkers` puts it there every tick)."""
        actor = getattr(entity, "actor", None)
        if actor is None or id(entity) in self._released_pedestrians:
            return
        person = self._new_person(actor, self._walker_pose(actor))
        if person is None:
            # No footway near (warned): CARLA walks it, and SUMO cannot see it.
            return
        self._traci.person.setColor(person, _DRIVEN_COLOR)
        self._walked[person] = entity

    def _publish_walked(self, person: str) -> None:
        """Stop walking *person*: its walker is published into SUMO from now
        on, as any CARLA pedestrian is (or taken out, without
        ``publish_walkers``)."""
        entity = self._walked.pop(person)
        self._walking.pop(person, None)
        actor = getattr(entity, "actor", None)
        if actor is None or not self._config.publish_walkers:
            self._traci.person.remove(person)
            return
        self._traci.person.setColor(person, _PUBLISHED_COLOR)
        self._walkers[actor.id] = person

    def _walked_pose(self, person: str, actor: Any) -> Pose2D:
        """Where *person*, SUMO walks, is to be this step (SUMO's frame): on
        along its walk, or, standing, where its walker is."""
        walk = self._walking.get(person)
        if walk is None:
            return self._walker_pose(actor)
        x, y, heading_deg, speed = walk
        dt = self._context.fixed_delta_seconds if self._context is not None else 0.05
        # SUMO's angle turns clockwise from north.
        heading = math.radians(90.0 - heading_deg)
        x += speed * dt * math.cos(heading)
        y += speed * dt * math.sin(heading)
        self._walking[person] = (x, y, heading_deg, speed)
        return Pose2D(x, y, 0.0, heading_deg)

    def _follow_walked(self) -> None:
        """Walk the walkers of the scenario's pedestrians out on a walk to
        where SUMO has their persons, facing and walking the way the walk
        goes.

        Only the position is SUMO's: near a crossing the person is moved with
        the crossing's backward angle (_person_angle(), a SUMO 1.28 crash
        workaround), which the walker would otherwise face and be driven
        along -- backwards (#2448)."""
        for person, (_x, _y, heading, speed) in self._walking.items():
            entity = self._walked.get(person)
            actor = getattr(entity, "actor", None) if entity is not None else None
            if actor is not None:
                self._walk(actor, self._person_carla_pose(person, heading), speed)

    def background_actors(self, world: Any) -> dict[str, Any]:
        """The CARLA mirror of every ambient SUMO vehicle, by its role name
        (``sumo:<id>``): what an adversity may take over (#417)."""
        del world
        if not self._running:
            return {}
        return {
            f"{_MIRROR_PREFIX}{sumo_id}": actor
            for sumo_id, actor in self._ambient.items()
        }

    def _hand_over(self, sumo_id: str, actor: Any) -> Optional[tuple[int, int]]:
        """Have CARLA drive *sumo_id*'s *actor* from now on, published into
        SUMO; the speed and lane-change modes it had, or None when SUMO
        could not say (it is published all the same)."""
        self._end_signal(actor)
        self._constant_speed.pop(actor.id, None)
        try:
            actor.disable_constant_velocity()
        except RuntimeError:
            pass
        try:
            tc = self._traci
            modes = (
                int(tc.vehicle.getSpeedMode(sumo_id)),
                int(tc.vehicle.getLaneChangeMode(sumo_id)),
            )
            self._publish(sumo_id, actor)
        except Exception as exc:  # noqa: BLE001
            logger.warning("SUMO could not hand %s over: %s", sumo_id, exc)
            self._external[sumo_id] = actor
            return None
        return modes

    def _take_back(
        self,
        sumo_id: str,
        modes: tuple[int, int],
        speed: float,
        color: Optional[tuple[int, int, int, int]] = None,
    ) -> bool:
        """Have SUMO drive *sumo_id* again with *modes* (``-1`` keeps them)
        at *speed*; whether it could (the vehicle may have left SUMO)."""
        self._external.pop(sumo_id, None)
        try:
            tc = self._traci
            if modes[0] >= 0:
                tc.vehicle.setSpeedMode(sumo_id, modes[0])
                tc.vehicle.setLaneChangeMode(sumo_id, modes[1])
            tc.vehicle.setSpeed(sumo_id, speed)
            if color is not None:
                tc.vehicle.setColor(sumo_id, color)
        except Exception as exc:  # noqa: BLE001
            logger.warning("SUMO could not take %s back: %s", sumo_id, exc)
            return False
        return True

    def release_actor(self, world: Any, actor: Any) -> None:
        """Take an ambient vehicle's mirror over for CARLA (#417).  It stays
        in SUMO, published like a released entity, and is no longer followed
        nor removed by the ambient sync."""
        del world
        sumo_id = self._ambient_id_of(actor)
        if sumo_id is None:
            return
        self._ambient.pop(sumo_id)
        self._mirror_lengths.pop(sumo_id, None)
        self._physics.pop(actor.id, None)
        modes = self._hand_over(sumo_id, actor)
        self._handed_ambient[sumo_id] = (-1, -1) if modes is None else modes
        logger.info(
            "SUMO: ambient %s released; it is published from CARLA now", sumo_id
        )

    def resume_actor(self, world: Any, actor: Any) -> None:
        """Give a released ambient vehicle back to SUMO, which drives it on
        from where CARLA has it with its modes as they were; the ambient sync
        follows (or removes) its mirror again."""
        del world
        sumo_id = self._mirrored_id(actor)
        if sumo_id is None or sumo_id not in self._handed_ambient:
            return
        modes = self._handed_ambient.pop(sumo_id)
        overrides = self._released_overrides.pop(sumo_id, None)
        if self._gave_up_at is not None or not self._take_back(sumo_id, modes, -1.0):
            # Gone from SUMO while CARLA drove it (its route ended), or SUMO
            # failed for good meanwhile (_give_up destroyed the other
            # mirrors): the mirror has nothing left to follow.
            try:
                actor.destroy()
            except RuntimeError:
                pass
            return
        self._ambient[sumo_id] = actor
        if overrides is not None:
            self._draw_vehicle(sumo_id, overrides)
        logger.info("SUMO: ambient %s resumed; SUMO drives it again", sumo_id)

    def remove_walker(self, world: Any, actor: Any) -> bool:
        """Let go of a SUMO pedestrian's mirror the caller is destroying (a
        fallen one): its person leaves SUMO too, so the person sync does not
        follow a destroyed walker nor mirror the person again, standing."""
        del world
        person = self._mirrored_id(actor)
        if person is None or person not in self._persons:
            return False
        if int(self._persons[person].id) != int(actor.id):
            return False
        del self._persons[person]
        self._physics.pop(actor.id, None)
        self._constant_speed.pop(actor.id, None)
        self._box_offsets.pop(actor.id, None)
        try:
            self._traci.person.remove(person)
        except Exception as exc:  # noqa: BLE001 - gone from SUMO already
            logger.debug("SUMO could not remove person %s: %s", person, exc)
        logger.info("SUMO: pedestrian %s removed with its mirror", person)
        return True

    @staticmethod
    def _mirrored_id(actor: Any) -> Optional[str]:
        """The SUMO id a mirror's role name names, if it is one."""
        role = str(actor.attributes.get("role_name", ""))
        if not role.startswith(_MIRROR_PREFIX):
            return None
        return role[len(_MIRROR_PREFIX) :]

    def _ambient_id_of(self, actor: Any) -> Optional[str]:
        """*actor*'s SUMO id, if it is an ambient vehicle's mirror now."""
        sumo_id = self._mirrored_id(actor)
        if sumo_id is None or self._ambient.get(sumo_id) is not actor:
            return None
        return sumo_id

    def _publish(self, sumo_id: str, actor: Any) -> None:
        """Have SUMO stop driving *sumo_id*: CARLA's *actor* is pushed into it."""
        tc = self._traci
        tc.vehicle.setSpeedMode(sumo_id, _SPEED_MODE_EXTERNAL)
        tc.vehicle.setLaneChangeMode(sumo_id, _LANE_CHANGE_MODE_EXTERNAL)
        tc.vehicle.setColor(sumo_id, _PUBLISHED_COLOR)
        self._external[sumo_id] = actor

    # ------------------------------------------------------------------
    # Internals: the run's vehicles
    # ------------------------------------------------------------------

    def _opendrive(self, context: TrafficContext) -> str:
        return world_opendrive(context, "the SUMO backend")

    @staticmethod
    def _sumo_id(actor: Any, entity: Any) -> str:
        role = actor.attributes.get("role_name") or ""
        if entity is not None and getattr(entity, "role_name", None) is not None:
            role = str(entity.role_name)
        return f"{role or 'carla'}#{actor.id}"

    def _id_of(self, entity: Any) -> Optional[str]:
        actor = getattr(entity, "actor", None)
        for sumo_id, driven in self._driven.items():
            if driven is entity or (
                actor is not None and getattr(driven, "actor", None) is actor
            ):
                return sumo_id
        return None

    def _driven_id(self, entity: Any, what: str) -> Optional[str]:
        sumo_id = self._id_of(entity)
        if sumo_id is None or not self._running:
            self._unavailable(what, entity)
        return sumo_id

    def _length(self, actor: Any) -> float:
        return max(2.0 * float(actor.bounding_box.extent.x), 1.0)

    def _carla_pose_to_sumo(self, actor: Any) -> Pose2D:
        """Where *actor* is in SUMO's frame: its front bumper, half its
        length ahead of its bounding box's centre -- not of its origin."""
        tf = actor.get_transform()
        x, y = actor_box_centre(actor, tf)
        return carla_to_sumo(
            Pose2D(x, y, tf.location.z, tf.rotation.yaw),
            self._length(actor),
            self._offset,
        )

    def _box_offset(self, actor: Any) -> tuple[float, float]:
        """*actor*'s bounding box offset from its origin, forward and to the
        right (m, CARLA's ``bounding_box.location``), read once per actor;
        ``(0, 0)`` where it has none."""
        offset = self._box_offsets.get(actor.id)
        if offset is None:
            box = getattr(actor, "bounding_box", None)
            location = getattr(box, "location", None)
            offset = (
                (0.0, 0.0)
                if location is None
                else (float(location.x), float(location.y))
            )
            self._box_offsets[actor.id] = offset
        return offset

    def _carla_origin(self, actor: Any, centre: Pose2D) -> Pose2D:
        """Where to put *actor*'s origin for its bounding box to be centred
        at the CARLA *centre* (what :func:`sumo_to_carla` gives)."""
        return box_centre_to_origin(centre, self._box_offset(actor))

    def _road_position(
        self, pose: Pose2D, sumo_id: str, vclass: str = "passenger"
    ) -> Optional[tuple[str, float, int]]:
        """The (edge, position, lane index) a vehicle of *vclass* at SUMO
        *pose* starts from.

        ``None``, with a warning, where there is no road for it there.
        """
        tc = self._traci
        try:
            edge, pos, lane = tc.simulation.convertRoad(pose.x, pose.y, False, vclass)
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s is off the SUMO network: %s", sumo_id, exc)
            return None
        if edge.startswith(":"):
            # Inside a junction: a route has to start on a normal edge, so it
            # starts at the beginning of the lane the junction lane leads to
            # -- not lane 0, which is a footway on a road that has one.
            links = tc.lane.getLinks(f"{edge}_{lane}")
            if not links:
                logger.warning("%s is off the SUMO network", sumo_id)
                return None
            edge, index = links[0][0].rsplit("_", 1)
            pos, lane = 0.0, int(index)
        return edge, pos, lane

    def _new_route_id(self, sumo_id: str) -> str:
        """A route id for *sumo_id* that SUMO has not seen yet: a route added
        through TraCI stays for the rest of the run, and adding one under an
        id it has fails."""
        self._route_count += 1
        return f"route:{sumo_id}:{self._route_count}"

    def _add_vehicle(self, sumo_id: str, actor: Any, speed: float = 0.0) -> bool:
        """Add *actor* to SUMO where it stands, at *speed* (m/s, no faster
        than its lane allows); ``False`` if it is off the network.

        A bicycle (:func:`is_bicycle`) as one of SUMO's default bicycle type,
        on the nearest lane a bicycle may use -- a sidewalk's, when bicycles
        ride them; a motorcycle (:func:`is_motorcycle`) as one of
        :data:`MOTORCYCLE_TYPE`, on the nearest lane a motorcycle may use; an
        emergency vehicle (:func:`is_emergency`) as one of
        :data:`EMERGENCY_TYPE`, off duty (its bluelight device silent, braking
        for red lights) until it joins on a call (:meth:`_join`).
        """
        tc = self._traci
        vclass, type_id = _sumo_class(actor)
        place = self._road_position(self._carla_pose_to_sumo(actor), sumo_id, vclass)
        if place is None:
            return False
        edge, pos, lane = place
        # A route of its own each time: SUMO keeps a route added through TraCI
        # for the rest of the run, so a vehicle parked again and brought back
        # (_leave, _bring_in) could never be added under the same one (#1988).
        route_id = self._new_route_id(sumo_id)
        if pos <= 0.0:
            # Out of a junction, onto the start of the lane it leads to:
            # standing there (libsumo crashed inserting a vehicle there at
            # speed); it is put where it really is, at its speed, once on
            # the road (_place_driven, _push_external).
            speed = 0.0
        try:
            if speed > 0.0:
                speed = min(speed, float(tc.lane.getMaxSpeed(f"{edge}_{lane}")))
            route_edges = self._continue_route([edge], vclass=vclass)
            logger.debug(
                "SUMO: adds %s on %s_%d at %.2f m, %.2f m/s, route %s",
                sumo_id,
                edge,
                lane,
                pos,
                speed,
                route_edges,
            )
            tc.route.add(route_id, route_edges)
            tc.vehicle.add(
                sumo_id,
                route_id,
                typeID=type_id,
                departLane=str(lane),
                departPos=f"{pos:.2f}",
                departSpeed=f"{speed:.2f}",
            )
        except Exception as exc:  # noqa: BLE001 - one vehicle must not end the run
            logger.warning(
                "SUMO could not add %s on %s_%d: %s", sumo_id, edge, lane, exc
            )
            return False
        self._vclasses[sumo_id] = vclass
        if type_id == EMERGENCY_TYPE:
            # Off duty until a call: its device silent, and its speed mode
            # SUMO's own, not the 7 (through red lights and the right of way)
            # the device gives it.
            tc.vehicle.setParameter(sumo_id, _BLUELIGHT_REACTION, "0")
            tc.vehicle.setSpeedMode(sumo_id, _SPEED_MODE_DEFAULT)
        tc.vehicle.setLength(sumo_id, self._length(actor))
        tc.vehicle.setWidth(sumo_id, max(2.0 * float(actor.bounding_box.extent.y), 0.5))
        return True

    # ------------------------------------------------------------------
    # Background traffic
    # ------------------------------------------------------------------

    def spawn_background(
        self,
        world: Any,
        transform: Any,
        *,
        speed_kmh: float,
        blueprint: Optional[str] = None,
    ) -> Optional[str]:
        """Add a SUMO vehicle at *transform*; it is mirrored into CARLA like
        the rest of SUMO's traffic, and wanders the network until its route
        runs out.  Capped at exactly *speed_kmh*, as every backend caps it
        (:meth:`TrafficBackend.spawn_background`).

        *blueprint* is resolved as the TrafficManager backend resolves it: an
        id the world has, or else the first blueprint the library's
        ``filter`` matches (a wildcard pattern, a tag); one matching none is
        refused with a warning, ``None``, rather than failing every SUMO step
        its mirror would be spawned on (#4132)."""
        speed_kmh = check_background_speed(speed_kmh)
        if not self._running:
            return None
        if blueprint:
            blueprint = self._background_blueprint(world, blueprint)
            if blueprint is None:
                return None
        tc = self._traci
        self._background_count += 1
        sumo_id = f"bg{self._background_count}"
        location, rotation = transform.location, transform.rotation
        # *transform* is where the vehicle's origin goes, as the
        # TrafficManager backend spawns it and as background_vehicles gives
        # it back; SUMO's bumper is half a length ahead of the box centre,
        # which the blueprint's last mirror's box offset puts ahead (#887).
        # As long as the blueprint's last mirror was, where one has stood in
        # CARLA; else 4.6 m, until its mirror spawns (_sync_ambient).
        mirrored_as = blueprint or self._config.blueprint
        length = self._blueprint_lengths.get(mirrored_as, _BACKGROUND_LENGTH_M)
        centre = origin_to_box_centre(
            Pose2D(location.x, location.y, location.z, rotation.yaw),
            self._blueprint_offsets.get(mirrored_as, (0.0, 0.0)),
        )
        pose = carla_to_sumo(centre, length, self._offset)
        place = self._background_place(pose, sumo_id)
        if place is None:
            return None
        edge, pos, lane = place
        route_id = f"route:{sumo_id}"
        try:
            tc.route.add(route_id, self._wander(edge))
            tc.vehicle.add(
                sumo_id,
                route_id,
                typeID="DEFAULT_VEHTYPE",
                departLane=str(lane),
                departPos=f"{pos:.2f}",
                # The fastest it can safely enter at, under the cap set next
                # (SUMO inserts it on a later step): a fixed speed near a
                # junction is one SUMO refuses to insert the vehicle at.
                departSpeed="max",
            )
            # The length its bumper was put ahead by, so that its centre is
            # given back where it was asked for (background_vehicles).
            tc.vehicle.setLength(sumo_id, length)
            # Exactly the cap asked for, as the TrafficManager backend gives
            # it: no floor of SUMO's own (#967).
            tc.vehicle.setMaxSpeed(sumo_id, speed_kmh / 3.6)
        except Exception as exc:  # noqa: BLE001 - one vehicle must not end the run
            logger.warning(
                "SUMO could not add %s on %s_%d: %s", sumo_id, edge, lane, exc
            )
            return None
        self._background.add(sumo_id)
        # Pending until SUMO inserts it, which it does only once its spot is
        # clear: given at the spot asked for meanwhile (background_vehicles).
        self._background_last[sumo_id] = (location.x, location.y, location.z)
        self._background_unstepped.add(sumo_id)
        if blueprint:
            self._blueprints[sumo_id] = blueprint
        return sumo_id

    def _background_blueprint(self, world: Any, blueprint: str) -> Optional[str]:
        """The id of the blueprint *blueprint* asks for, as the TrafficManager
        backend picks it: *blueprint* itself where the world has it, else the
        first match of ``filter(blueprint)``, in the library's own order (no
        random draw, so the same world gives the same car); ``None``, said
        once a run, where nothing matches.  Kept for the run: the library does
        not change, and fetching it is an RPC for every actor definition."""
        if blueprint in self._resolved_blueprints:
            return self._resolved_blueprints[blueprint]
        resolved: Optional[str] = None
        library = world.get_blueprint_library()
        try:
            library.find(blueprint)
            resolved = blueprint
        except (IndexError, RuntimeError):
            found = library.filter(blueprint)
            if len(found) > 0:
                resolved = str(found[0].id)
        self._resolved_blueprints[blueprint] = resolved
        if resolved is None:
            logger.warning(
                "SUMO: no vehicle blueprint %r for background traffic; "
                "no background vehicle is added as one",
                blueprint,
            )
        elif resolved != blueprint:
            logger.info(
                "SUMO: background vehicles of blueprint %r are %r", blueprint, resolved
            )
        return resolved

    def _find_blueprint(
        self, library: Any, blueprint_id: str, fallback: Optional[str]
    ) -> Optional[tuple[Any, str]]:
        """*blueprint_id*'s blueprint from *library*, with the id it is,
        or -- where the world has no such blueprint -- *fallback*'s, or
        ``None`` where it has neither: a mirror the world cannot spawn is
        skipped, never a failed SUMO step (#4132).  Each unknown id is said
        once a run, and not looked up again."""
        for wanted in (blueprint_id, fallback):
            if not wanted or wanted in self._unknown_blueprints:
                continue
            try:
                return library.find(wanted), wanted
            except (IndexError, RuntimeError):
                self._unknown_blueprints.add(wanted)
                if wanted == self._config.blueprint:
                    logger.warning(
                        "SUMO: CARLA has no vehicle blueprint %r "
                        "(traffic.options.blueprint); SUMO's vehicles of it "
                        "drive in SUMO only, not mirrored into CARLA",
                        wanted,
                    )
                elif fallback and fallback != wanted:
                    logger.warning(
                        "SUMO: CARLA has no vehicle blueprint %r; its mirrors are "
                        "spawned as %r, or left out of CARLA if that is missing too",
                        wanted,
                        fallback,
                    )
                else:
                    logger.warning(
                        "SUMO: CARLA has no vehicle blueprint %r; its vehicles "
                        "drive in SUMO only, not mirrored into CARLA",
                        wanted,
                    )
        return None

    def _background_place(
        self, pose: Pose2D, sumo_id: str
    ) -> Optional[tuple[str, float, int]]:
        """The (edge, position, lane index) background vehicle *sumo_id*, at
        SUMO *pose*, starts from; ``None``, logged, where it has none.

        The nearest lane a car may use, as :meth:`_road_position` finds it --
        unless that runs more than :data:`_BACKGROUND_HEADING_DEG` from the
        pose's heading (a spot near a two-way road's centre line, or a network
        whose lanes run against the map's): then the nearest lane within
        :data:`~.base.BACKGROUND_MAX_OFFSET_M` that runs the pose's way, or
        none, as the TrafficManager backend refuses one (#3448).  A spot
        farther than that from its nearest lane is refused for that, first,
        measured to the lane it matched -- a junction's own, for a spot inside
        one, not the start of the lane it leads to, where the vehicle starts
        (which may be some way from the spot).
        """
        tc = self._traci
        vclass = "passenger"
        try:
            edge, pos, lane = tc.simulation.convertRoad(pose.x, pose.y, False, vclass)
            matched = self._net.getLane(f"{edge}_{lane}").getShape()
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s is off the SUMO network: %s", sumo_id, exc)
            return None
        # convertRoad answers with the nearest lane however far away it is;
        # a background vehicle goes only where there is one.
        from sumolib.geomhelper import distancePointToPolygon  # noqa: PLC0415

        offset = float(distancePointToPolygon((pose.x, pose.y), matched))
        if offset > BACKGROUND_MAX_OFFSET_M:
            # The same value, and the same report, as the TrafficManager's.
            logger.info(
                "Background vehicle %s refused: its nearest lane is %.1f m away "
                "(at most %.1f m)",
                sumo_id,
                offset,
                BACKGROUND_MAX_OFFSET_M,
            )
            return None
        # SUMO's angle is clockwise from north; sumolib's shapes, from x.
        heading = 90.0 - pose.heading_deg
        if not _runs_along(matched, pos, heading, _BACKGROUND_HEADING_DEG):
            along = self._lane_at(
                pose.x,
                pose.y,
                heading,
                vclass,
                radius=BACKGROUND_MAX_OFFSET_M,
                max_turn=_BACKGROUND_HEADING_DEG,
            )
            if along is None:
                # The same report as the TrafficManager's.
                logger.info(
                    "Background vehicle %s refused: its nearest lane runs the "
                    "other way",
                    sumo_id,
                )
                return None
            other, pos = along
            edge, lane = other.getEdge().getID(), int(other.getIndex())
            matched = other.getShape()
        if edge.startswith(":"):
            # Inside a junction: from the lane its junction lane leads to.
            links = tc.lane.getLinks(f"{edge}_{lane}")
            if not links:
                logger.warning("%s is off the SUMO network", sumo_id)
                return None
            edge, index = links[0][0].rsplit("_", 1)
            pos, lane = 0.0, int(index)
        return edge, pos, lane

    def close_lane(self, world: Any, transform: Any) -> Optional[str]:
        """Disallow every vehicle class on the SUMO lane at *transform*, as
        TeraSim's full-lane construction zone does (``setDisallowed``); the
        lane's id, or None off the network.

        Each call needs its own :meth:`reopen_lane`: a lane closed already
        returns the same id and counts one more closure, and stays closed
        until every one is reopened."""
        del world
        if not self._running:
            return None
        location, rotation = transform.location, transform.rotation
        pose = carla_to_sumo(
            Pose2D(location.x, location.y, location.z, rotation.yaw),
            0.0,
            self._offset,
        )
        tc = self._traci
        try:
            # Whatever the lane allows: one this zone (or another) closed
            # already is no passenger lane any more, and a passenger match
            # would close the lane beside it.
            edge, _pos, lane = tc.simulation.convertRoad(
                pose.x, pose.y, False, "ignoring"
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("A construction zone is off the SUMO network: %s", exc)
            return None
        lane_id = f"{edge}_{lane}"
        closure = self._closed_lanes.get(lane_id)
        if closure is not None:
            # Closed already (by another zone, or another span of this one):
            # one more owner, whose reopen_lane() the lane waits for too.
            disallowed, owners = closure
            self._closed_lanes[lane_id] = (disallowed, owners + 1)
            return lane_id
        try:
            # Kept as what the lane disallows, not what it allows: SUMO lists
            # no class as allowed on a lane open to every class (no allow or
            # disallow attribute, as netgenerate and most nets have), and
            # setAllowed(lane, []) closes it to everything (#1533). The
            # disallowed classes restore both that lane and one with an
            # allow list exactly, with libsumo and TraCI alike.
            disallowed = list(tc.lane.getDisallowed(lane_id))
            tc.lane.setDisallowed(lane_id, ["all"])
        except Exception as exc:  # noqa: BLE001 - a closure must not end the run
            logger.warning("SUMO could not close lane %s: %s", lane_id, exc)
            return None
        self._closed_lanes[lane_id] = (disallowed, 1)
        logger.info("SUMO: lane %s closed", lane_id)
        return lane_id

    def reopen_lane(self, world: Any, handle: str) -> None:
        """Allow on lane *handle* again what it allowed before it was closed,
        once every :meth:`close_lane` that returned *handle* is reopened; a
        handle not closed (any more) is ignored."""
        del world
        closure = self._closed_lanes.get(handle)
        if closure is None:
            return
        disallowed, owners = closure
        if owners > 1:
            # Another zone still stands on the lane: it stays closed.
            self._closed_lanes[handle] = (disallowed, owners - 1)
            return
        del self._closed_lanes[handle]
        if not self._running:
            return
        try:
            self._traci.lane.setDisallowed(handle, disallowed)
        except Exception as exc:  # noqa: BLE001
            logger.warning("SUMO could not reopen lane %s: %s", handle, exc)
            return
        logger.info("SUMO: lane %s reopened", handle)

    def background_vehicles(
        self, world: Any
    ) -> dict[str, tuple[float, float, Optional[float]]]:
        """Every background vehicle SUMO still has, at its CARLA ``(x, y, z)``.

        One the queue model holds has no height (``None``): the model places
        it on a lane's 2D shape.  One SUMO has not inserted yet -- it waits
        while its spot is taken, by a vehicle CARLA may not even mirror -- is
        at the spot spawn_background asked for: it is on the road as soon as
        the spot clears, so a source's ``max_vehicles`` and ``min_gap_m``
        count it (#2082).  One mid-jump in a jam teleport, which has no
        position, is where this method last read it (the spot asked for, if
        it never did): it lands and drives on, and a sink or a construction
        zone removes it as it does the others (#4010)."""
        del world
        if not self._running:
            return {}
        vehicle = self._traci.vehicle
        present = set(vehicle.getIDList())
        # A vehicle added this step is pending until SUMO inserts it (listed
        # as such only once SUMO has stepped since it was added); one that is
        # neither has reached the end of its route and left.
        pending = set(self._traci.simulation.getPendingVehicles())
        pending |= self._background_unstepped
        meso = self._meso if self._meso is not None else ()
        unseen = self._background - present - pending
        if unseen and meso:
            unseen = {i for i in unseen if i not in meso}
        jumping: set[str] = set()
        if unseen:
            # Or it is mid-jump in a jam teleport (``--time-to-teleport`` in
            # ``sumo_args``), which getIDList leaves out for the whole jump:
            # it lands and drives on, a background vehicle still (#4010).
            # Asked only when one would be forgotten.
            jumping = unseen.intersection(vehicle.getTeleportingIDList())
            for sumo_id in unseen - jumping:
                self._background.discard(sumo_id)
                self._background_last.pop(sumo_id, None)
        out: dict[str, tuple[float, float, Optional[float]]] = {}
        if self._meso is not None:
            now = self._now()
            for sumo_id in self._background:
                if sumo_id in self._meso:
                    pose = self._background_origin(
                        sumo_id, self._meso_carla_pose(sumo_id, now)
                    )
                    # Its lane's height where the network has one.
                    meso_z = pose.z if self._meso_has_height() else None
                    out[sumo_id] = self._background_last[sumo_id] = (
                        pose.x,
                        pose.y,
                        meso_z,
                    )
        for sumo_id in self._background & present:
            x, y, z = vehicle.getPosition3D(sumo_id)
            pose = self._background_origin(
                sumo_id,
                sumo_to_carla(
                    Pose2D(x, y, z, vehicle.getAngle(sumo_id)),
                    vehicle.getLength(sumo_id),
                    self._offset,
                ),
            )
            out[sumo_id] = self._background_last[sumo_id] = (pose.x, pose.y, pose.z)
        # One SUMO has not inserted yet is at the spot asked for; one mid-jump,
        # which has no position (getPosition3D gives SUMO's invalid one), where
        # it was last read: counted, and kept clear of, until it lands.
        for sumo_id in (self._background & pending) | jumping:
            last = self._background_last.get(sumo_id)
            if last is not None and sumo_id not in out:
                out[sumo_id] = last
        return out

    def _background_origin(self, sumo_id: str, centre: Pose2D) -> Pose2D:
        """The CARLA origin of background vehicle *sumo_id*, its box centred
        at *centre*: an actor's location, as the TrafficManager backend's
        background vehicles give theirs.  By its mirror's box when it has
        one, else by the box its blueprint's last actor had."""
        actor = self._ambient.get(sumo_id)
        if actor is not None:
            return self._carla_origin(actor, centre)
        blueprint = self._blueprints.get(sumo_id, self._config.blueprint)
        return box_centre_to_origin(
            centre, self._blueprint_offsets.get(blueprint, (0.0, 0.0))
        )

    def released_background(self, world: Any) -> set[str]:
        """The background vehicles whose mirror an adversity has taken over
        (:meth:`release_actor`) and not handed back yet."""
        del world
        return {
            sumo_id for sumo_id in self._handed_ambient if sumo_id in self._background
        }

    def remove_background(self, world: Any, handle: str) -> None:
        """Take a background vehicle out of SUMO; its CARLA mirror goes with it."""
        del world
        if handle not in self._background or not self._running:
            return
        self._background.discard(handle)
        self._background_last.pop(handle, None)
        self._background_unstepped.discard(handle)
        # Not held to the fog any more: SUMO reports the removal as arrived
        # at once, not after the next step _follow_visibility reads (#4005).
        self._max_speeds.pop(handle, None)
        if self._meso is not None and self._meso.remove(handle) is not None:
            self._blueprints.pop(handle, None)
            self._meso_widths.pop(handle, None)
            self._meso_held.pop(handle, None)
            self._meso_draws.pop(handle, None)
            return
        # Put back and not departed yet, it keeps its draws no longer; nor
        # one in SUMO, whose removal getArrivedIDList reports at once, not
        # after the next step (_forget_arrived).
        self._meso_draws.pop(handle, None)
        self._vehicle_draws.pop(handle, None)
        try:
            self._traci.vehicle.remove(handle)
        except Exception as exc:  # noqa: BLE001 - it may have left on its own
            logger.debug("SUMO: removing %s: %s", handle, exc)
        if self._handed_ambient.pop(handle, None) is not None:
            # Released to an adversity: the ambient sync no longer follows its
            # mirror, so it goes here, as the TrafficManager backend's does,
            # and a later resume_actor() finds nothing to take back (#3417).
            self._released_overrides.pop(handle, None)
            self._forget_actor(self._external.pop(handle, None))

    def _wander(self, edge: str, edges: int = _BACKGROUND_ROUTE_EDGES) -> list[str]:
        """A route from *edge* that takes a random way out at every junction."""
        route = [edge]
        for _ in range(edges):
            outgoing = [
                to_edge.getID()
                for to_edge in self._net.getEdge(route[-1]).getOutgoing()
                if to_edge.allows("passenger")
            ]
            if not outgoing:
                break
            route.append(self._rng.choice(sorted(outgoing)))
        return route

    def _continue_route(
        self, route: list[str], edges: int = 3, vclass: str = "passenger"
    ) -> list[str]:
        """*route* extended by up to *edges* edges a vehicle of *vclass* may
        use, straight on where possible."""
        route = list(route)
        for _ in range(edges):
            last = self._net.getEdge(route[-1])
            outgoing = [
                (to_edge, conns)
                for to_edge, conns in last.getOutgoing().items()
                if to_edge.allows(vclass)
            ]
            if not outgoing:
                break
            straight = [
                e
                for e, conns in outgoing
                if any(c.getDirection() == "s" for c in conns)
            ]
            nxt = straight[0] if straight else self._rng.choice(outgoing)[0]
            route.append(nxt.getID())
        return route

    def _turn_route(
        self, edge: str, direction: TurnDirection, vclass: str = "passenger"
    ) -> Optional[list[str]]:
        if edge.startswith(":"):
            return None
        route = [edge]
        for _ in range(TURN_SEARCH_EDGES):
            last = self._net.getEdge(route[-1])
            for to_edge, conns in last.getOutgoing().items():
                if not to_edge.allows(vclass):
                    continue
                if any(c.getDirection() in _TURNS[direction.value] for c in conns):
                    return self._continue_route(
                        [*route, to_edge.getID()], vclass=vclass
                    )
            ahead = self._continue_route(route, 1, vclass=vclass)
            if len(ahead) == len(route):
                return None
            route = ahead
        return None

    def _keep_route_ahead(
        self, sumo_id: str, *, hold_at_dead_end: bool = False
    ) -> None:
        """Give a vehicle that must not arrive more road before it runs out.

        Where there is none -- a dead end -- a vehicle SUMO drives
        (*hold_at_dead_end*) is stopped where its road ends and waits there,
        as the mesoscopic model holds one: arrived, SUMO would remove it and
        leave its CARLA actor driving on (#2637).
        """
        vehicle = self._traci.vehicle
        route = list(vehicle.getRoute(sumo_id))
        index = vehicle.getRouteIndex(sumo_id)
        if 0 <= index >= len(route) - 2:
            # From the edge it is on: SUMO refuses a route without it.
            ahead = self._continue_route(route[index:], vclass=self._vclass(sumo_id))
            vehicle.setRoute(sumo_id, ahead)
            if hold_at_dead_end and len(ahead) == len(route) - index:
                self._hold_at_dead_end(sumo_id, ahead[-1])

    def _hold_at_dead_end(self, sumo_id: str, edge_id: str) -> None:
        """Stop *sumo_id* at the end of *edge_id*, the last of its route, on
        the lane of it a vehicle of its class may use nearest its own; once:
        a stop it has (this one, or its goal's) is left as it is.  A new
        route drops the stop (SUMO's ``setRoute``)."""
        vehicle = self._traci.vehicle
        if len(vehicle.getStops(sumo_id)) > 0:
            return
        vclass = self._vclass(sumo_id)
        lanes = [
            lane
            for lane in self._net.getEdge(edge_id).getLanes()
            if lane.allows(vclass)
        ]
        if not lanes:
            return
        own = int(vehicle.getLaneIndex(sumo_id))
        lane = min(lanes, key=lambda candidate: abs(candidate.getIndex() - own))
        pos = max(float(lane.getLength()) - 0.1, 0.0)
        try:
            vehicle.setStop(
                sumo_id, edge_id, pos=pos, laneIndex=lane.getIndex(), duration=_STAND_S
            )
        except Exception as exc:  # noqa: BLE001 - SUMO arrives it, as before
            logger.warning(
                "SUMO could not hold %s at the dead end of %s: %s",
                sumo_id,
                edge_id,
                exc,
            )
            return
        logger.info(
            "SUMO: %s's road ends; it waits at the end of %s_%d",
            sumo_id,
            edge_id,
            lane.getIndex(),
        )

    def _push_external(self) -> None:
        for sumo_id, actor in list(self._external.items()):
            # Destroyed by whatever destroyed it (actor_destroyed): read at
            # the origin, it would be moved there in SUMO every step (#2245).
            gone = actor_destroyed(actor)
            if not gone:
                try:
                    gone = _parked(actor)
                except RuntimeError:  # destroyed: a despawn
                    gone = True
            if gone:
                # Out of the world (despawned, or parked again): out of SUMO,
                # where it would stand in the way.
                self._leave(sumo_id, actor)
                continue
            # keepRoute=0: onto the nearest lane wherever it is, so SUMO
            # traffic keeps yielding to it (TeraSim's finding: with 2 it can
            # end up off every lane and stop being seen).
            self._put_at_car(sumo_id, actor)

    def _leave(self, sumo_id: str, actor: Any) -> None:
        """Take published *sumo_id* out of SUMO: its *actor* left the world.
        Parked again, it is brought back in when it comes up."""
        self._external.pop(sumo_id, None)
        self._goal_warned.discard((sumo_id, False))
        self._goal_warned.discard((sumo_id, True))
        if self._approaches.pop(sumo_id, None) is not None:
            # Driven in CARLA: published again when it comes back up.
            self._published_ids.add(int(actor.id))
        try:
            self._traci.vehicle.remove(sumo_id)
        except Exception as exc:  # noqa: BLE001
            logger.debug("SUMO could not remove %s: %s", sumo_id, exc)
        self._vclasses.pop(sumo_id, None)
        self._vehicle_draws.pop(sumo_id, None)
        # A released ambient vehicle the fog held before (#4005).
        self._max_speeds.pop(sumo_id, None)
        self._forget_handed(sumo_id)
        try:
            alive = bool(actor.is_alive)
        except RuntimeError:
            alive = False
        if alive:
            entity = next(
                (e for e in self._entities if getattr(e, "actor", None) is actor),
                None,
            )
            self._parked[actor.id] = (actor, entity)
        logger.info("SUMO: %s left the world and SUMO", sumo_id)

    def _push_walkers(self, world: Any) -> None:
        """Put every CARLA pedestrian into SUMO where it stands, as a person,
        and each of the scenario's pedestrians SUMO walks where it is to be.

        Placed again each step -- a person SUMO is not moving any more would
        walk off on its own -- and removed once its actor is gone.
        """
        tc = self._traci
        present = {a.id: a for a in world.get_actors().filter("walker.pedestrian.*")}
        # The scenario's pedestrians SUMO walks leave SUMO with their walkers.
        for walked, entity in list(self._walked.items()):
            actor = getattr(entity, "actor", None)
            if actor is None or actor.id not in present:
                del self._walked[walked]
                self._walking.pop(walked, None)
                try:
                    tc.person.remove(walked)
                except Exception as exc:  # noqa: BLE001 - it may have left already
                    logger.debug("SUMO: removing a person: %s", exc)
                continue
            pose = self._walked_pose(walked, actor)
            tc.person.moveToXY(
                walked,
                "",
                pose.x,
                pose.y,
                self._person_angle(pose),
                _KEEP_ROUTE_ANYWHERE,
            )
        if not self._config.publish_walkers:
            return
        # Not the walkers mirroring SUMO's own pedestrians, nor the ones
        # following a person SUMO walks: those are in SUMO.
        mirrors = {actor.id for actor in self._persons.values()}
        mirrors.update(entity.actor.id for entity in self._walked.values())
        # Nor one parked under the map (spawned hidden): out of SUMO until it
        # comes up, rather than dragged across to where it appears (libsumo
        # crashed moving a person so).
        walkers = {
            actor_id: actor
            for actor_id, actor in present.items()
            if actor_id not in mirrors and not _parked(actor)
        }
        for actor_id in [i for i in self._walkers if i not in walkers]:
            try:
                tc.person.remove(self._walkers.pop(actor_id))
            except Exception as exc:  # noqa: BLE001 - it may have left already
                logger.debug("SUMO: removing a person: %s", exc)
        for actor_id, actor in walkers.items():
            pose = self._walker_pose(actor)
            person = self._walkers.get(actor_id) or self._add_person(actor, pose)
            if person is not None:
                tc.person.moveToXY(
                    person,
                    "",
                    pose.x,
                    pose.y,
                    self._person_angle(pose),
                    _KEEP_ROUTE_ANYWHERE,
                )

    def _person_angle(self, pose: Pose2D) -> float:
        """The angle a person moved to *pose* is given: its own, or on a
        pedestrian crossing the crossing's backward one.

        SUMO (1.28) crashes when a person put on a crossing by moveToXY --
        never having approached it -- walks off its forward end: it looks for
        the lane the person came from, which there is none of.  Facing back
        along the crossing, it is never walking forward on it.
        """
        from sumolib.geomhelper import (  # noqa: PLC0415
            polygonOffsetWithMinimumDistanceToPoint,
            positionAtShapeOffset,
        )

        if self._crossings is None:
            self._crossings = []
            for edge in self._net.getEdges(withInternal=True):
                if edge.getFunction() != "crossing":
                    continue
                for lane in edge.getLanes():
                    shape = lane.getShape()
                    xs = [x for x, _ in shape]
                    ys = [y for _, y in shape]
                    box = (
                        min(xs) - _CROSSING_NEAR_M,
                        min(ys) - _CROSSING_NEAR_M,
                        max(xs) + _CROSSING_NEAR_M,
                        max(ys) + _CROSSING_NEAR_M,
                    )
                    self._crossings.append((shape, box))
        for shape, (x0, y0, x1, y1) in self._crossings:
            if not (x0 <= pose.x <= x1 and y0 <= pose.y <= y1):
                continue
            offset = polygonOffsetWithMinimumDistanceToPoint((pose.x, pose.y), shape)
            near = positionAtShapeOffset(shape, offset)
            if math.hypot(near[0] - pose.x, near[1] - pose.y) > _CROSSING_NEAR_M:
                continue
            ahead = positionAtShapeOffset(shape, offset + 0.1)
            behind = positionAtShapeOffset(shape, max(offset - 0.1, 0.0))
            # SUMO's angle: clockwise from north; backwards along the crossing.
            angle = crossing_back_angle(ahead[0] - behind[0], ahead[1] - behind[1])
            if angle is None:
                continue
            return angle
        return pose.heading_deg

    def _walker_pose(self, actor: Any, yaw_deg: Optional[float] = None) -> Pose2D:
        """Where CARLA's walker *actor* is, in SUMO's frame; facing *yaw_deg*
        (CARLA's) when given, else the way it faces."""
        tf = actor.get_transform()
        yaw = tf.rotation.yaw if yaw_deg is None else yaw_deg
        return carla_to_sumo(
            Pose2D(tf.location.x, tf.location.y, tf.location.z, yaw),
            0.0,
            self._offset,
        )

    def _add_person(self, actor: Any, pose: Pose2D) -> Optional[str]:
        """Publish *actor* as a person on the nearest edge; ``None`` if none is near.

        Asked every step for an actor not in SUMO yet, so one no edge was near
        is looked up again only once it has moved: the edges do not.
        """
        looked = self._walkers_off_network.get(actor.id)
        if (
            looked is not None
            and math.dist(looked, (pose.x, pose.y)) < _PERSON_EDGE_RETRY_M
        ):
            return None
        person = self._new_person(actor, pose)
        if person is not None:
            self._traci.person.setColor(person, _PUBLISHED_COLOR)
            self._walkers[actor.id] = person
        return person

    def _new_person(self, actor: Any, pose: Pose2D) -> Optional[str]:
        """Add a person for *actor* on the nearest edge, standing; ``None`` if
        none is near."""
        edges = [
            (distance, edge)
            for edge, distance in self._net.getNeighboringEdges(
                pose.x, pose.y, _PERSON_EDGE_RADIUS_M
            )
            # A person has to start where people walk: SUMO stops the whole
            # simulation, not just the call, when it is moved off an edge with
            # no footway.  moveToXY then puts it on the road as well.
            if edge.getFunction() == "" and edge.allows("pedestrian")
        ]
        if not edges:
            if actor.id not in self._walkers_off_network:
                logger.warning(
                    "SUMO: no footway within %.0f m of pedestrian %d; SUMO traffic "
                    "will not see it",
                    _PERSON_EDGE_RADIUS_M,
                    actor.id,
                )
            self._walkers_off_network[actor.id] = (pose.x, pose.y)
            return None
        self._walkers_off_network.pop(actor.id, None)
        person = f"carla_walker{actor.id}"
        tc = self._traci
        tc.person.add(person, min(edges, key=lambda e: e[0])[1].getID(), 0.0)
        # Stands where it is put: a published person is moved every step, and
        # one SUMO walks stands until walk_straight() sends it on a walk.
        tc.person.appendWaitingStage(person, 1e7)
        extent = actor.bounding_box.extent
        tc.person.setLength(person, max(2.0 * float(extent.x), 0.2))
        tc.person.setWidth(person, max(2.0 * float(extent.y), 0.2))
        return person

    def _follow(self, actor: Any, sumo_id: str, length: float, control: str) -> None:
        """Carry *actor* towards where its SUMO vehicle is after this step,
        as *control* (``physics`` or ``teleport``) says."""
        if control == "physics":
            self._drive(actor, sumo_id, length)
        else:
            self._teleport(actor, sumo_id, length)
        self._show_signal(actor, sumo_id)

    def _show_signal(self, actor: Any, sumo_id: str) -> None:
        """Show on *actor* the turn signal its SUMO vehicle gives: as it
        changes, and not on a bicycle, which has no indicators."""
        shows = _turn_signal(int(self._traci.vehicle.getSignals(sumo_id)))
        if shows == self._signalling.get(actor.id, TurnIndicatorState.OFF):
            return
        if is_bicycle(actor) or any(
            getattr(getattr(own, "actor", None), "id", None) == actor.id
            for own in self._own_lights
        ):
            return
        if shows == TurnIndicatorState.OFF:
            del self._signalling[actor.id]
        else:
            self._signalling[actor.id] = shows
        set_turn_indicators(actor, shows)

    def _end_signal(self, actor: Any) -> None:
        """Put out the turn signal of SUMO's *actor* shows, if any: SUMO no
        longer drives it, and nothing else would.  One set since is left."""
        shown = self._signalling.pop(actor.id, None)
        if shown is None:
            return
        try:
            if turn_indicators_of(actor) == shown:
                set_turn_indicators(actor, TurnIndicatorState.OFF)
        except RuntimeError as exc:  # destroyed meanwhile
            logger.debug("SUMO: %s's indicators: %s", actor.id, exc)

    def _flush_commands(self) -> None:
        """Send this tick's physics commands in one batch."""
        if (
            self._commands
            and self._context is not None
            and self._context.client is not None
        ):
            self._context.client.apply_batch(self._commands)
        self._commands = []

    def _lookahead(
        self, sumo_id: str, distance: float
    ) -> Optional[tuple[float, float]]:
        """The point *distance* metres ahead of the vehicle along its lanes (SUMO xy).

        Walks the current lane's shape, then on through the junction lane and
        onto the next edge of the vehicle's route.  ``None`` when SUMO's lanes
        cannot be followed (the caller extrapolates along the heading).
        """
        return self._lookahead_points(sumo_id, [distance])[0]

    def _lookahead_points(
        self, sumo_id: str, distances: list[float]
    ) -> list[Optional[tuple[float, float]]]:
        """:meth:`_lookahead` for each of *distances*, SUMO asked once."""
        tc = self._traci
        try:
            start = self._net.getLane(tc.vehicle.getLaneID(sumo_id))
        except Exception:  # noqa: BLE001 - off every lane, or a lane sumolib lacks
            return [None] * len(distances)
        # Mid lane change, SUMO's vehicle is off its lane's centre by this much
        # (to the left when positive); the point aimed at is too, or the car
        # would cut the lane change short of where SUMO has it.  A
        # left-hand-traffic network's lateral position is positive to the
        # right (#2637).
        lateral = float(tc.vehicle.getLateralLanePosition(sumo_id))
        if self._lefthand:
            lateral = -lateral
        position = float(tc.vehicle.getLanePosition(sumo_id))
        route = list(tc.vehicle.getRoute(sumo_id))
        index = int(tc.vehicle.getRouteIndex(sumo_id))
        # In a junction SUMO's route index is still the edge before it; the
        # internal lane leads onto the route's next edge (as in
        # _reachable_lanes), from which the walk goes on (#4372).
        if start.getEdge().getFunction() == "internal" and 0 <= index < len(route) - 1:
            index += 1
        return [
            self._along_lanes(start, position + d, lateral, route, index)
            for d in distances
        ]

    def _along_lanes(
        self, lane: Any, offset: float, lateral: float, route: list[str], index: int
    ) -> Optional[tuple[float, float]]:
        """The point *offset* metres along from *lane*'s start, *lateral*
        to its left, on through the lanes of *route* (from *index*)."""
        import sumolib  # noqa: PLC0415

        def at(shape: Any, along: float) -> tuple[float, float]:
            x0, y0 = sumolib.geomhelper.positionAtShapeOffset(shape, along)
            x1, y1 = sumolib.geomhelper.positionAtShapeOffset(shape, along + 0.5)
            norm = math.hypot(x1 - x0, y1 - y0)
            if norm < 1e-6 or lateral == 0.0:
                return x0, y0
            # Left of the lane's direction, in SUMO's right-handed frame.
            return x0 - (y1 - y0) / norm * lateral, y0 + (x1 - x0) / norm * lateral

        for _ in range(4):
            if offset <= lane.getLength():
                return at(lane.getShape(), offset)
            offset -= lane.getLength()
            edge = lane.getEdge()
            if edge.getFunction() == "internal":
                successors = [c.getToLane() for c in lane.getOutgoing()]
            else:
                nxt = route[index + 1] if 0 <= index < len(route) - 1 else None
                index += 1
                conns = [
                    c
                    for c in lane.getOutgoing()
                    if nxt is None or c.getTo().getID() == nxt
                ]
                successors = [
                    self._net.getLane(c.getViaLaneID())
                    if c.getViaLaneID()
                    else c.getToLane()
                    for c in conns
                ]
            if not successors:
                return at(lane.getShape(), max(lane.getLength() - 0.5, 0.0))
            lane = successors[0]
        return None

    def _geometry(self, actor: Any) -> dict[str, Any]:
        """Wheelbase, rear-axle offset and steering range of *actor*, read once."""
        state = self._physics.get(actor.id)
        if state is not None:
            return state

        # From the bounding box unless CARLA reports the wheels: CARLA 0.10's
        # wheel locations read as zero.  A passenger car's wheelbase is about
        # 0.58 of its length (a Lincoln MKZ's: 2.85 m of 4.9 m).  The rear
        # axle's offset is from the actor's origin, as the wheels' is and as
        # pure pursuit takes it: half a wheelbase behind the box centre, which
        # sits bounding_box.location ahead of the origin (#887).
        length = 2.0 * float(actor.bounding_box.extent.x)
        wheel_base, max_steer = 0.58 * length, 70.0
        rear_offset = self._box_offset(actor)[0] - 0.29 * length
        try:
            import typesafe_carla.carla as carla  # noqa: PLC0415

            physics = actor.get_physics_control()
            wheels = physics.wheels
            tf = actor.get_transform()
            fwd = tf.get_forward_vector()

            # `location` on CARLA 1.0, 0.10 and mini_carla, `position` before;
            # world coordinates, in metres (CARLA 1.0, mini_carla) or
            # centimetres (CARLA 0.9.x), whichever puts every wheel where a
            # wheel can be.
            points = [
                getattr(w, "location", None) or getattr(w, "position")
                for w in (wheels[0], wheels[1], wheels[2], wheels[3])
            ]
            scale = wheel_unit_scale(
                [(float(p.x), float(p.y), float(p.z)) for p in points],
                (tf.location.x, tf.location.y, tf.location.z),
                tf.rotation.yaw,
                float(actor.bounding_box.extent.y),
            )

            def ahead(p: Any, scale: float) -> float:
                return (p.x * scale - tf.location.x) * fwd.x + (
                    p.y * scale - tf.location.y
                ) * fwd.y

            if scale is not None:
                front = (ahead(points[0], scale) + ahead(points[1], scale)) / 2.0
                rear = (ahead(points[2], scale) + ahead(points[3], scale)) / 2.0
                if 1.0 < front - rear < length:
                    wheel_base, rear_offset = front - rear, rear
            max_steer = float(wheels[0].max_steer_angle) or max_steer
            # CARLA 0.10 ships a corrupt speed-based steering curve that cuts the
            # steering angle at driving speeds (the Autoware interface flattens
            # it for its ego for the same reason); a flat one makes the steer
            # command map linearly onto the wheel's range, as the follower
            # assumes.
            physics.steering_curve = [
                carla.Vector2D(0.0, 1.0),
                carla.Vector2D(120.0, 1.0),
            ]
            # The torque curve goes back as it was read: without the keys
            # CARLA 0.10 would put in front of it a second time.
            apply_physics_control(actor, physics)
        except Exception as exc:  # noqa: BLE001 - keep the estimates
            logger.debug("SUMO: no physics control for %s: %s", actor.id, exc)
        state = {
            "wheel_base": wheel_base,
            "rear_offset": rear_offset,
            "max_steer_rad": math.radians(max_steer),
            "steer": None,
            "integral": 0.0,
            # Not yet moving at its SUMO vehicle's speed: SUMO inserts cars at
            # speed, and a velocity given at spawn does not survive CARLA
            # placing the car.
            "launched": False,
        }
        self._physics[actor.id] = state
        return state

    def _drive(self, actor: Any, sumo_id: str, length: float) -> None:
        """Steer and accelerate *actor* along its SUMO vehicle's trajectory.

        CARLA's physics moves the car; SUMO only says where it should be.  A car
        that has drifted further than ``resync_distance_m`` (a collision, a kerb)
        is put back on its SUMO vehicle.
        """
        import typesafe_carla.carla as carla  # noqa: PLC0415

        tc = self._traci
        state = self._geometry(actor)
        dt = self._context.fixed_delta_seconds if self._context is not None else 0.05
        target_speed = float(tc.vehicle.getSpeed(sumo_id))
        x, y, z = tc.vehicle.getPosition3D(sumo_id)
        angle = tc.vehicle.getAngle(sumo_id)
        # Origin to origin: SUMO's pose gives the box centre, the transform
        # the origin; the target is the origin that puts the box there.
        target = self._carla_origin(
            actor, sumo_to_carla(Pose2D(x, y, z, angle), length, self._offset)
        )
        ahead = lookahead_distance(target_speed)
        look = self._lookahead(sumo_id, ahead)
        if look is None:
            heading = math.radians(90.0 - angle)
            look = (x + math.cos(heading) * ahead, y + math.sin(heading) * ahead)
        look_x, look_y = sumo_xy_to_carla(look[0], look[1], self._offset)

        tf = actor.get_transform()
        velocity = actor.get_velocity()
        speed = math.hypot(velocity.x, velocity.y)
        long_error, side_error = to_vehicle_frame(
            tf.location.x, tf.location.y, tf.rotation.yaw, target.x, target.y
        )
        sumo_acceleration = float(tc.vehicle.getAcceleration(sumo_id))
        # Nothing to hold back when SUMO already has it stand.
        guard = (
            self._guard_speed(actor, sumo_id, tf, speed) if target_speed > 0.0 else None
        )
        guarded = guard is not None and guard[0] < target_speed
        if guard is not None and guarded:
            # Something stands in its way in CARLA that SUMO does not see
            # there (a car on another of a junction's lanes, say): it stops
            # for it, and SUMO's vehicle is held back with it.
            target_speed, blocker = guard
            long_error = min(long_error, 0.0)
            sumo_acceleration = -_GUARD_DECEL
            self._hold_back(sumo_id, target_speed, blocker)
        else:
            self._let_go(sumo_id)
        if (
            not guarded
            and math.hypot(long_error, side_error) > self._config.resync_distance_m
        ):
            logger.info(
                "SUMO: %s is %.1f m off its SUMO vehicle on %s (%.1f m along, %.1f m "
                "across, %.1f vs %.1f m/s); putting it back",
                sumo_id,
                math.hypot(long_error, side_error),
                tc.vehicle.getLaneID(sumo_id),
                long_error,
                side_error,
                speed,
                target_speed,
            )
            yaw = math.radians(target.heading_deg)
            self._commands += [
                carla.command.ApplyTransform(
                    actor.id,
                    carla.Transform(
                        carla.Location(target.x, target.y, tf.location.z + 0.2),
                        carla.Rotation(yaw=target.heading_deg),
                    ),
                ),
                carla.command.ApplyTargetVelocity(
                    actor.id,
                    carla.Vector3D(
                        math.cos(yaw) * target_speed, math.sin(yaw) * target_speed, 0.0
                    ),
                ),
            ]
            state["steer"], state["integral"], state["steer_integral"] = None, 0.0, 0.0
            return
        feedback = self._config.feedback_distance_m
        if feedback > 0 and math.hypot(long_error, side_error) > feedback:
            self._move_sumo_to_car(sumo_id, actor, tf, speed, length)
        curvature = pursuit_curvature(
            x=tf.location.x,
            y=tf.location.y,
            yaw_deg=tf.rotation.yaw,
            lookahead_x=look_x,
            lookahead_y=look_y,
            rear_axle_offset=state["rear_offset"],
        )
        # CARLA's yaw rate is degrees per second, positive turning right.
        yaw_rate = math.radians(actor.get_angular_velocity().z)
        steering = steer_command(
            curvature=curvature,
            actual_curvature=yaw_rate / speed if speed > 1.0 else curvature,
            wheel_base=state["wheel_base"],
            integral=state.get("steer_integral", 0.0),
            dt=dt,
        )
        state["steer_integral"] = steering.integral
        if not state["launched"]:
            state["launched"] = True
            yaw = math.radians(tf.rotation.yaw)
            self._commands.append(
                carla.command.ApplyTargetVelocity(
                    actor.id,
                    carla.Vector3D(
                        math.cos(yaw) * target_speed, math.sin(yaw) * target_speed, 0.0
                    ),
                )
            )
        drive = longitudinal(
            speed=speed,
            sumo_speed=target_speed,
            sumo_acceleration=sumo_acceleration,
            longitudinal_error=long_error,
            integral=state["integral"],
            dt=dt,
        )
        state["steer"], state["integral"] = steering.steer, drive.integral
        self._commands.append(
            carla.command.ApplyVehicleControl(
                actor.id,
                carla.VehicleControl(
                    throttle=drive.throttle,
                    brake=drive.brake,
                    steer=steering.steer,
                ),
            )
        )

    def _unstick_junctions(self, elapsed: float) -> None:
        """Let a vehicle SUMO drives that has stood in a junction for
        :data:`_JUNCTION_WAIT_S`, held only by scenario vehicles standing
        in it (published: SUMO does not move them), go on through it
        disregarding those: SUMO would hold it there for good (vehicle_40,
        turning left, gave way to vehicle_31 and vehicle_38 standing across
        its turn as in the recording).  Held either way: giving way to such a
        vehicle, or with the right of way over one that stands across its
        path, which SUMO holds it behind all the same (#2734).  Back to its own speed mode once out of
        the junction; what stands in its way in CARLA still stops it
        (:meth:`_guard_speed`)."""
        tc = self._traci
        for sumo_id in list(self._unstuck):
            if sumo_id in self._external:
                # Published: CARLA drives it, and its speed mode is release()'s.
                continue
            try:
                on_road = not str(tc.vehicle.getLaneID(sumo_id)).startswith(":")
            except Exception:  # noqa: BLE001 - gone from SUMO
                self._unstuck.pop(sumo_id, None)
                continue
            if on_road:
                try:
                    tc.vehicle.setSpeedMode(sumo_id, self._unstuck[sumo_id])
                except Exception as exc:  # noqa: BLE001
                    logger.debug("SUMO could not restore %s: %s", sumo_id, exc)
                del self._unstuck[sumo_id]
        for sumo_id in self._driven:
            if sumo_id in self._unstuck:
                continue
            try:
                standing = float(tc.vehicle.getSpeed(sumo_id)) < 0.1
            except Exception:  # noqa: BLE001 - not on the road
                self._standing_since.pop(sumo_id, None)
                continue
            if not standing:
                self._standing_since.pop(sumo_id, None)
                continue
            since = self._standing_since.setdefault(sumo_id, elapsed)
            if elapsed - since < _JUNCTION_WAIT_S:
                continue
            try:
                # In the junction: on one of its internal lanes (":..."),
                # not waiting at its stop line on the road (#2734).
                in_junction = str(tc.vehicle.getLaneID(sumo_id)).startswith(":")
            except Exception:  # noqa: BLE001 - not on the road
                continue
            if not in_junction:
                continue
            if (
                elapsed - self._foes_asked.get(sumo_id, -math.inf)
                < _JUNCTION_FOES_EVERY_S
            ):
                continue
            self._foes_asked[sumo_id] = elapsed
            try:
                foes = tc.vehicle.getJunctionFoes(sumo_id, 30.0)
            except Exception:  # noqa: BLE001 - an older SUMO
                continue
            # (foeId, egoDist, foeDist, egoExitDist, foeExitDist, egoLane,
            # foeLane, egoResponse, foeResponse): the foes it gives way to
            # (egoResponse) and those that give way to it (foeResponse) --
            # standing in the junction, SUMO holds it behind one with the
            # right of way too (#2734).
            held_by = [str(f[0]) for f in foes if f[-2] or f[-1]]
            if not held_by:
                continue
            if not all(
                foe in self._external and float(tc.vehicle.getSpeed(foe)) < 0.1
                for foe in held_by
            ):
                continue
            try:
                mode = int(tc.vehicle.getSpeedMode(sumo_id))
                tc.vehicle.setSpeedMode(
                    sumo_id,
                    (mode | _SPEED_MODE_THROUGH_JUNCTION) & ~_SPEED_MODE_RIGHT_OF_WAY,
                )
            except Exception as exc:  # noqa: BLE001
                logger.debug("SUMO could not unstick %s: %s", sumo_id, exc)
                continue
            self._unstuck[sumo_id] = mode
            logger.info(
                "SUMO: %s has stood %.0f s held by %s, standing in its "
                "junction; it goes on through",
                sumo_id,
                elapsed - since,
                ", ".join(held_by),
            )

    def _guard_speed(
        self, actor: Any, sumo_id: str, tf: Any, speed: float
    ) -> Optional[tuple[float, int]]:
        """The speed (m/s) *actor* can still stop at before the nearest
        vehicle or walker whose outline stands in its way -- along SUMO's
        path for it, in :data:`_GUARD_PIECE_M` pieces its own width, for the
        distance it takes to stop and :data:`_GUARD_GAP_M` -- with that
        actor's id, or ``None`` with nothing there.  Along the path, not
        straight ahead: turning, a car standing beside the curve is not in
        the way."""
        from ...utils.clearance import (  # noqa: PLC0415
            actor_box_centre,
            first_box_in_way,
        )

        extent = actor.bounding_box.extent
        half_length = float(extent.x)
        half_width = float(extent.y) + _GUARD_SIDE_M
        reach = (
            half_length
            + _GUARD_GAP_M
            + max(_GUARD_LOOK_M, speed * speed / (2.0 * _GUARD_DECEL) + speed)
        )
        # From its middle -- its bounding box's centre, ahead of its origin
        # on a car -- SUMO's points from its front bumper on.
        points = [actor_box_centre(actor, tf)]
        pieces = max(math.ceil((reach - half_length) / _GUARD_PIECE_M), 1)
        for point in self._lookahead_points(
            sumo_id, [_GUARD_PIECE_M * (k + 1) for k in range(pieces)]
        ):
            if point is None:
                break
            points.append(sumo_xy_to_carla(point[0], point[1], self._offset))
        if len(points) == 1:
            yaw = math.radians(tf.rotation.yaw)
            points.append(
                (
                    points[0][0] + math.cos(yaw) * reach,
                    points[0][1] + math.sin(yaw) * reach,
                )
            )
        try:
            world = actor.get_world()
        except (AttributeError, RuntimeError):  # no world to look in
            return None
        travelled = 0.0
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            span = math.hypot(x1 - x0, y1 - y0)
            if span < 0.05:
                continue
            heading = math.degrees(math.atan2(y1 - y0, x1 - x0))
            nearest: Optional[Any] = None
            for kind in ("vehicle", "walker"):
                try:
                    found = first_box_in_way(
                        world,
                        int(actor.id),
                        x0,
                        y0,
                        heading,
                        kind,
                        span,
                        half_width,
                        z=float(tf.location.z),
                        along=travelled,
                    )
                except (AttributeError, RuntimeError):
                    continue
                if found is None or (travelled == 0.0 and found.ahead <= 0.0):
                    continue
                if nearest is None or found.ahead < nearest.ahead:
                    nearest = found
            if nearest is not None:
                gap = (
                    travelled
                    + nearest.ahead
                    - half_length
                    - nearest.radius
                    - _GUARD_GAP_M
                )
                return math.sqrt(2.0 * _GUARD_DECEL * max(gap, 0.0)), int(nearest.id)
            travelled += span
            if travelled >= reach:
                break
        return None

    def _hold_back(self, sumo_id: str, speed: float, blocker: int) -> None:
        """Hold SUMO's *sumo_id* to *speed* while its car is held back (by
        CARLA's actor *blocker*)."""
        try:
            self._traci.vehicle.setSpeed(sumo_id, speed)
        except Exception as exc:  # noqa: BLE001
            logger.debug("SUMO could not hold %s back: %s", sumo_id, exc)
            return
        if sumo_id not in self._held_back:
            self._held_back.add(sumo_id)
            name: Any = blocker
            try:
                found = self._ego_actor.get_world().get_actor(blocker)
                name = found.attributes.get("role_name") or blocker
            except Exception:  # noqa: BLE001 - the name is for the log only
                pass
            logger.info(
                "SUMO: %s waits for %s, in its way in CARLA (%.1f m/s)",
                sumo_id,
                name,
                speed,
            )

    def _let_go(self, sumo_id: str) -> None:
        """Give SUMO's *sumo_id* back the speed it was set, once its car is
        no longer held back."""
        if sumo_id not in self._held_back:
            return
        self._held_back.discard(sumo_id)
        try:
            self._traci.vehicle.setSpeed(sumo_id, self._commanded.get(sumo_id, -1.0))
        except Exception as exc:  # noqa: BLE001
            logger.debug("SUMO could not let %s go: %s", sumo_id, exc)

    def _move_sumo_to_car(
        self, sumo_id: str, actor: Any, tf: Any, speed: float, length: float
    ) -> None:
        """Move a SUMO vehicle to where its car really is, keeping its speed.

        ``moveTo`` along a lane of the vehicle's route takes effect at once and
        SUMO plans the vehicle's next step from there.  Inside a junction, or
        off the route, nothing is corrected: ``moveToXY`` would re-route the
        vehicle every tick it fired, and SUMO's plan through the junction would
        come apart.
        """
        tc = self._traci
        # From its box centre, as SUMO's front bumper is half a length ahead.
        x, y = actor_box_centre(actor, tf)
        pose = carla_to_sumo(
            Pose2D(x, y, tf.location.z, tf.rotation.yaw), length, self._offset
        )
        try:
            # On a lane of its own class: a bicycle's may be a sidewalk's.
            edge, pos, lane = tc.simulation.convertRoad(
                pose.x, pose.y, False, self._vclass(sumo_id)
            )
            if edge.startswith(":") or edge not in tc.vehicle.getRoute(sumo_id):
                return
            tc.vehicle.moveTo(sumo_id, f"{edge}_{lane}", pos)
            tc.vehicle.setPreviousSpeed(sumo_id, speed)
        except Exception as exc:  # noqa: BLE001 - SUMO refused: leave it be
            logger.debug("SUMO: could not move %s to its car: %s", sumo_id, exc)
            return
        self._feedback_count += 1

    def _teleport(self, actor: Any, sumo_id: str, length: float) -> None:
        """Put *actor* where its SUMO vehicle was at the start of this step.

        With SUMO's speed as a constant velocity for the tick to come (see the
        module docstring for why not a physics-off actor).  The pose goes into
        this tick's batch; the velocity, which has no batch command, is sent
        only when it is not the one the actor already has -- it is kept in the
        actor's own frame, so the new pose does not change it.  That holds as
        long as only this backend turns it off (release(), close(),
        which forget it): whatever else disables an actor's constant velocity
        must forget its entry in _constant_speed too.
        """
        import typesafe_carla.carla as carla  # noqa: PLC0415

        tc = self._traci
        speed = float(tc.vehicle.getSpeed(sumo_id))
        x, y, z = tc.vehicle.getPosition3D(sumo_id)
        pose = self._carla_origin(
            actor,
            sumo_to_carla(
                Pose2D(x, y, z, tc.vehicle.getAngle(sumo_id)), length, self._offset
            ),
        )
        dt = self._context.fixed_delta_seconds if self._context is not None else 0.05
        yaw = math.radians(pose.heading_deg)
        now = actor.get_transform()
        transform = carla.Transform(
            carla.Location(
                pose.x - math.cos(yaw) * speed * dt,
                pose.y - math.sin(yaw) * speed * dt,
                now.location.z,
            ),
            carla.Rotation(
                pitch=now.rotation.pitch,
                yaw=pose.heading_deg,
                roll=now.rotation.roll,
            ),
        )
        if self._context is not None and self._context.client is not None:
            self._commands.append(carla.command.ApplyTransform(actor.id, transform))
        else:
            actor.set_transform(transform)
        if self._constant_speed.get(actor.id) != speed:
            actor.enable_constant_velocity(carla.Vector3D(speed, 0.0, 0.0))
            self._constant_speed[actor.id] = speed

    def _pull_driven(self, present: Collection[str]) -> None:
        for sumo_id, entity in self._driven.items():
            actor = getattr(entity, "actor", None)
            if actor is None or sumo_id not in present or sumo_id in self._settling:
                continue
            self._follow(actor, sumo_id, self._length(actor), self._control(sumo_id))
            self._keep_route_ahead(sumo_id, hold_at_dead_end=True)
        for sumo_id in self._external:
            if sumo_id in present:
                self._keep_route_ahead(sumo_id)

    def _ambient_ids(self) -> list[str]:
        """The ambient SUMO vehicles to mirror, nearest to the ego first.

        Cars within ``spawn_radius_m``, at most ``max_vehicles`` of them, and
        bicycles within ``bicycles.radius_m``, at most
        ``bicycles.max_bicycles``: each counts against its own limit.
        """
        own = set(self._driven) | set(self._external)
        cars: list[str] = []
        bikes: list[str] = []
        for sumo_id in self._traci.vehicle.getIDList():
            if sumo_id not in own:
                (bikes if self._is_bicycle(sumo_id) else cars).append(sumo_id)
        bicycles = self._config.bicycles
        radius = (
            self._config.spawn_radius_m
            if bicycles.radius_m is None
            else bicycles.radius_m
        )
        # Measured from one ego pose, read once.
        ego = (
            None
            if self._ego_actor is None
            else self._carla_pose_to_sumo(self._ego_actor)
        )
        return self._nearest(
            cars, ego, self._config.spawn_radius_m, self._config.max_vehicles
        ) + self._nearest(bikes, ego, radius, bicycles.max_bicycles)

    def _nearest(
        self,
        ids: list[str],
        ego: Optional[Pose2D],
        radius: Optional[float],
        limit: Optional[int],
    ) -> list[str]:
        """Those of *ids* within *radius* of the *ego* (SUMO's frame), at most
        *limit* of them, nearest first.

        ``None`` is no radius or no limit; a limit of ``0`` (or below) keeps
        none, and so does a radius of ``0`` (or below), as nothing is that
        close -- the config refuses both, but a limit is a limit.
        """
        cut = nearest_cut(ids, ego is not None, radius, limit)
        if cut is not None:
            return cut
        assert ego is not None
        tc = self._traci
        dist = {i: math.dist((ego.x, ego.y), tc.vehicle.getPosition(i)) for i in ids}
        return nearest_by_distance(ids, dist, radius, limit)

    def _vclass(self, sumo_id: str) -> str:
        """The vehicle class of *sumo_id*, read once; ``passenger`` if SUMO
        cannot say."""
        vclass = self._vclasses.get(sumo_id)
        if vclass is None:
            try:
                vclass = str(self._traci.vehicle.getVehicleClass(sumo_id))
            except Exception:  # noqa: BLE001 - gone, or never in
                return "passenger"
            self._vclasses[sumo_id] = vclass
        return vclass

    def _is_bicycle(self, sumo_id: str) -> bool:
        """Whether SUMO's vehicle *sumo_id* is a bicycle."""
        return self._vclass(sumo_id) == "bicycle"

    def _control(self, sumo_id: str) -> str:
        """How the CARLA actor of *sumo_id* follows it: ``bicycles``' way for
        a bicycle, ``vehicle_control`` for the rest."""
        if self._is_bicycle(sumo_id):
            return self._config.bicycles.vehicle_control
        return self._config.vehicle_control

    def _mirror_blueprint(self, library: Any, sumo_id: str) -> Optional[str]:
        """The blueprint *sumo_id*'s CARLA mirror is spawned as; ``None`` for
        a bicycle when the world has none of ``bicycles.blueprints``."""
        blueprint = self._blueprints.get(sumo_id)
        if blueprint is not None:
            return blueprint
        if not self._is_bicycle(sumo_id):
            return self._config.blueprint
        if self._bicycle_blueprints is None:
            self._bicycle_blueprints = []
            for name in self._config.bicycles.blueprints:
                try:
                    library.find(name)
                except (IndexError, RuntimeError):
                    continue
                self._bicycle_blueprints.append(name)
            if not self._bicycle_blueprints:
                logger.warning(
                    "SUMO: the world has none of the bicycle blueprints %s; "
                    "SUMO's bicycles ride in SUMO only",
                    ", ".join(self._config.bicycles.blueprints) or "(none given)",
                )
        if not self._bicycle_blueprints:
            return None
        # Kept, so a bicycle mirrored again comes back as the same bicycle.
        blueprint = self._blueprints[sumo_id] = self._rng.choice(
            self._bicycle_blueprints
        )
        return blueprint

    def _sync_ambient(self, world: Any) -> None:
        import typesafe_carla.carla as carla  # noqa: PLC0415

        tc = self._traci
        wanted = self._ambient_ids()
        wanted_set = set(wanted)
        for sumo_id in [i for i in self._ambient if i not in wanted_set]:
            gone = self._ambient.pop(sumo_id)
            self._mirror_lengths.pop(sumo_id, None)
            self._physics.pop(gone.id, None)
            self._constant_speed.pop(gone.id, None)
            self._signalling.pop(gone.id, None)
            self._box_offsets.pop(gone.id, None)
            try:
                gone.destroy()
            except RuntimeError:
                pass
        # The whole actor-definition list, over RPC: fetched on a tick that
        # spawns, not on every tick.
        library = None
        for sumo_id in wanted:
            length = tc.vehicle.getLength(sumo_id)
            control = self._control(sumo_id)
            actor = self._ambient.get(sumo_id)
            if actor is None:
                if library is None:
                    library = world.get_blueprint_library()
                blueprint_id = self._mirror_blueprint(library, sumo_id)
                if blueprint_id is None:
                    continue
                x, y, z = tc.vehicle.getPosition3D(sumo_id)
                pose = sumo_to_carla(
                    Pose2D(x, y, z, tc.vehicle.getAngle(sumo_id)), length, self._offset
                )
                # A bicycle's blueprint is one the world has
                # (_mirror_blueprint): no car stands in for it.
                found = self._find_blueprint(
                    library,
                    blueprint_id,
                    None if self._is_bicycle(sumo_id) else self._config.blueprint,
                )
                if found is None:
                    continue
                blueprint, used = found
                if used != blueprint_id:
                    # Mirrored again, it comes back as the same car.
                    self._blueprints[sumo_id] = used
                    blueprint_id = used
                if blueprint.has_attribute("role_name"):
                    blueprint.set_attribute("role_name", f"{_MIRROR_PREFIX}{sumo_id}")
                # Retried next tick if refused.
                actor = self._spawn_at_centre(world, blueprint, blueprint_id, pose)
                if actor is None:
                    continue
                self._ambient[sumo_id] = actor
                # Followed with the old length this tick: SUMO gives the
                # position it had at the start of the step until the next
                # one, moveTo or not -- its bumper with the old length, the
                # box centre the mirror was just spawned at.
                self._mirror_lengths[sumo_id] = self._length(actor)
                self._take_mirror_length(sumo_id, length)
                if control == "physics":
                    # Moving at SUMO's speed from its first tick; steered from
                    # the next, once CARLA has placed it.
                    yaw = math.radians(pose.heading_deg)
                    speed = tc.vehicle.getSpeed(sumo_id)
                    actor.set_target_velocity(
                        carla.Vector3D(
                            math.cos(yaw) * speed, math.sin(yaw) * speed, 0.0
                        )
                    )
                    continue
            elif sumo_id in self._mirror_lengths:
                # The rest of its mirror's length, as far as its lane has
                # room for now; followed with the old length, as on the
                # tick it spawned.
                self._take_mirror_length(sumo_id, length)
            self._follow(actor, sumo_id, length, control)

    def _take_mirror_length(self, sumo_id: str, length: float) -> None:
        """Give SUMO vehicle *sumo_id*, *length* m long in SUMO, as much of
        its mirror's length (:attr:`_mirror_lengths`) as its lane has room
        for, its box centre kept where it is.

        SUMO keeps its gaps by its own lengths, so a mirror longer than its
        vehicle -- a truck mirrored for a 4.6 m background vehicle or SUMO's
        5 m default type -- overlapped the vehicles queued round it in CARLA
        (#4423).  SUMO's position is the front bumper, and a new length
        stretches a vehicle backwards from it; the bumper is moved along its
        lane by half the difference (``moveTo``, on a junction's lane as on
        any other; it keeps the vehicle's speed), so that the box centre the
        mirror was spawned at stays where it is.  Where the lane ends closer
        ahead than that (a car first at a stop line), or starts closer behind
        for a shorter mirror, the vehicle grows or shrinks only by twice the
        room there is, and gets the rest on a later tick, once it has moved
        on: a mirror never jumps, and never sticks out further behind than
        it did with SUMO's own length.
        """
        target = self._mirror_lengths[sumo_id]
        if abs(target - length) < _LENGTH_TOLERANCE_M:
            self._mirror_lengths.pop(sumo_id, None)
            return
        tc = self._traci
        try:
            lane_id = str(tc.vehicle.getLaneID(sumo_id))
            pos = float(tc.vehicle.getLanePosition(sumo_id))
            # Never onto the lane's very end, which is its next lane's start.
            room = max(float(tc.lane.getLength(lane_id)) - _LANE_END_MARGIN_M, 0.0)
            shift = (target - length) / 2.0
            shift = min(shift, max(room - pos, 0.0)) if shift > 0 else max(shift, -pos)
            if abs(shift) < _LENGTH_TOLERANCE_M / 2.0:
                return
            tc.vehicle.setLength(sumo_id, length + 2.0 * shift)
            tc.vehicle.moveTo(sumo_id, lane_id, pos + shift)
        except Exception as exc:  # noqa: BLE001 - one vehicle must not end the run
            logger.debug(
                "SUMO: could not give %s its mirror's length: %s", sumo_id, exc
            )
            self._mirror_lengths.pop(sumo_id, None)
            return
        if abs(target - (length + 2.0 * shift)) < _LENGTH_TOLERANCE_M:
            self._mirror_lengths.pop(sumo_id, None)

    # ------------------------------------------------------------------
    # Internals: mesoscopic traffic
    # ------------------------------------------------------------------

    def _build_mesoscopic(
        self, *, binary: str, step_length: float, types: list[str], out: Path
    ) -> MesoscopicModel:
        """The mesoscopic model on every road of the network a car may drive:
        the engine ``mesoscopic.engine`` names -- SUMO's own (``sumo``, the
        default), the queue model (``queue``) or one another package
        registered (:mod:`..mesoscopic_engines`)."""
        roads = self._meso_roads = MesoRoads(self._net)
        signals: dict[tuple[str, str], list[tuple[str, int]]] = {}
        for edge in self._net.getEdges():
            if edge.getID() not in roads.links:
                continue
            for to_edge, conns in edge.getOutgoing().items():
                for conn in conns:
                    if conn.getTLSID():
                        signals.setdefault((edge.getID(), to_edge.getID()), []).append(
                            (conn.getTLSID(), int(conn.getTLLinkIndex()))
                        )
        self._edge_signals = signals
        assert self._network is not None and self._context is not None
        return build_mesoscopic_engine(
            MesoscopicEngineRequest(
                config=self._config.mesoscopic,
                links=roads.links,
                net_file=self._network.net_file,
                binary=binary,
                step_length=step_length,
                seed=self._context.random_seed,
                log_file=out / "sumo_meso.log",
                signal_states=self._micro_signal_states,
                gate=self._meso_gate,
                additional_files=tuple(types),
            )
        )

    def _micro_signal_states(self) -> dict[str, str]:
        """Every signal's state in this SUMO, for SUMO's mesoscopic one.

        Read from a subscription to each signal's state, made once: SUMO
        sends them with each step, rather than a call per signal per step.
        The mesoscopic model steps after this one, and nothing sets a signal
        in between, so the state a step sent is the one it would read.
        """
        tls = self._traci.trafficlight
        if not self._signals_subscribed:
            for signal in tls.getIDList():
                tls.subscribe(signal, (_TL_RED_YELLOW_GREEN_STATE,))
            self._signals_subscribed = True
        return {
            signal: str(values[_TL_RED_YELLOW_GREEN_STATE])
            for signal, values in tls.getAllSubscriptionResults().items()
            if _TL_RED_YELLOW_GREEN_STATE in values
        }

    def _meso_gate(self, from_edge: str, to_edge: str) -> bool:
        """Whether SUMO's signals let a vehicle from *from_edge* on to *to_edge*.

        Green (``G``, ``g``) or switched off (``o``, ``O``: a dark junction)
        on any lane of the move will do: the queue model has no lanes.  A
        signal switched off holds nobody: ``O`` has the right of way, and the
        ``o`` that a CARLA light switched off sets gives way to foe traffic,
        which the queue model has no model of to give way to -- holding it
        instead would hold it for as long as the junction stays dark.  Every
        other state (``r``, ``R``, ``u``, ``y``, ``Y``, ``s``) holds it.
        """
        links = self._edge_signals.get((from_edge, to_edge))
        if not links:
            return True
        for tls, index in links:
            state = self._signal_states.get(tls)
            if state is None:
                state = str(self._traci.trafficlight.getRedYellowGreenState(tls))
                self._signal_states[tls] = state
            if index < len(state) and (
                state[index] in "Gg" or state[index] in DARK_SIGNAL_STATES
            ):
                return True
        return False

    def _now(self) -> float:
        return float(self._traci.simulation.getTime()) if self._running else 0.0

    def _meso_id_of(self, entity: Any) -> Optional[str]:
        for sumo_id, held in self._meso_entities.items():
            if held is entity:
                return sumo_id
        return None

    def _step_mesoscopic(self, world: Any, *, entities: bool) -> None:
        """Step the queue model, and move vehicles between it and SUMO when due.

        Args:
            world: The CARLA world.
            entities: Whether the scenario's vehicles may change level now.
        """
        meso = self._meso
        if meso is None:
            return
        now = self._now()
        self._signal_states = {}
        for sumo_id in self._meso_entities:
            # A scenario's vehicle must not arrive, as in SUMO.
            vehicle = meso.vehicle(sumo_id)
            if vehicle.index >= len(vehicle.route) - 2:
                meso.set_route(sumo_id, self._continue_route(vehicle.remaining_route))
        for vehicle in meso.step(now):
            if vehicle.id in self._meso_entities:
                # A dead end: it waits where its road ends.
                meso.add(
                    vehicle.id,
                    [vehicle.link],
                    now=now,
                    offset_m=meso.link(vehicle.link).length,
                    max_speed=vehicle.max_speed,
                    length=vehicle.length,
                    type_id=vehicle.type_id,
                    speed_cap=0.0,
                )
                continue
            self._background.discard(vehicle.id)
            self._background_last.pop(vehicle.id, None)
            self._blueprints.pop(vehicle.id, None)
            self._commanded.pop(vehicle.id, None)
            self._meso_widths.pop(vehicle.id, None)
            self._meso_held.pop(vehicle.id, None)
            self._meso_draws.pop(vehicle.id, None)
        if now >= self._fidelity_due:
            self._fidelity_due = now + self._config.mesoscopic.update_interval_s
            self._rebalance_fidelity(world, now, entities=entities)

    def _rebalance_fidelity(self, world: Any, now: float, *, entities: bool) -> None:
        """Make the vehicles near a published one microscopic, the rest not.

        The focus points are the ego, whoever drives it, and every vehicle
        CARLA drives -- the scenario's vehicles the TrafficManager or an action
        drives: SUMO's traffic has to react to each of them, which takes lanes.
        """
        meso = self._meso
        if meso is None:
            return
        # Velocities only for a decision that looks ahead: two more calls a
        # vehicle otherwise spent on nothing.
        ahead = self._config.mesoscopic.horizon_s > 0.0
        focus, focus_velocities = self._focus(ahead)
        if not focus:
            return
        tc = self._traci
        candidates = []
        for sumo_id in tc.vehicle.getIDList():
            # A bicycle stays in SUMO: the queue model's roads are the
            # carriageways, and a bicycle rides the sidewalks too.
            if sumo_id in self._external or self._is_bicycle(sumo_id):
                continue
            if sumo_id in self._driven and not (
                entities and self._may_leave_world(sumo_id)
            ):
                continue
            x, y = tc.vehicle.getPosition(sumo_id)
            vx, vy = (
                _sumo_velocity(
                    float(tc.vehicle.getSpeed(sumo_id)),
                    float(tc.vehicle.getAngle(sumo_id)),
                )
                if ahead
                else (0.0, 0.0)
            )
            candidates.append(
                FidelityCandidate(sumo_id, SimulationFidelity.MICROSCOPIC, x, y, vx, vy)
            )
        for sumo_id in meso:
            if sumo_id in self._meso_entities and not entities:
                continue
            pose = self._meso_pose(sumo_id, now)
            vx, vy = (
                _sumo_velocity(meso.speed(sumo_id, now), pose.heading_deg)
                if ahead
                else (0.0, 0.0)
            )
            candidates.append(
                FidelityCandidate(
                    sumo_id, SimulationFidelity.MESOSCOPIC, pose.x, pose.y, vx, vy
                )
            )
        to_meso, to_micro = plan_fidelity(
            self._config.mesoscopic, candidates, focus, focus_velocities
        )
        for sumo_id in to_meso:
            self._to_mesoscopic(sumo_id, now)
        for sumo_id in to_micro:
            self._to_microscopic(world, sumo_id, now)

    def _focus_actors(self) -> list[Any]:
        """The ego, whoever drives it, and every vehicle CARLA drives."""
        actors = list(self._external.values())
        if self._ego_actor is not None and self._ego_actor not in actors:
            actors.append(self._ego_actor)  # an autopilot ego SUMO drives
        return actors

    def _focus_points(self) -> list[tuple[float, float]]:
        """Where traffic must be microscopic around, in SUMO's frame: the ego,
        whoever drives it, and every vehicle CARLA drives."""
        return self._focus(False)[0]

    def _focus(
        self, velocities: bool
    ) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        """:meth:`_focus_points`, and with *velocities* each one's velocity in
        the same order, in SUMO's frame (its y is CARLA's turned over); one
        destroyed under us is left out of both."""
        points: list[tuple[float, float]] = []
        moving: list[tuple[float, float]] = []
        for actor in self._focus_actors():
            if actor_destroyed(actor):
                continue  # read at the origin, it would be a focus there
            try:
                pose = self._carla_pose_to_sumo(actor)
                velocity = actor.get_velocity() if velocities else None
            except RuntimeError:  # destroyed under us
                continue
            points.append((pose.x, pose.y))
            if velocity is not None:
                moving.append((float(velocity.x), -float(velocity.y)))
        return points, moving

    def _may_leave_world(self, sumo_id: str) -> bool:
        """Whether the scenario's vehicle *sumo_id* may become mesoscopic."""
        return (
            self._config.mesoscopic.scenario_vehicles
            and sumo_id not in self._stays_microscopic
            and hasattr(self._driven[sumo_id], "_replace_actor")
        )

    def _to_mesoscopic(self, sumo_id: str, now: float) -> bool:
        """Move *sumo_id* from SUMO, and CARLA, into the mesoscopic model.

        Not from inside a junction -- the queue model's roads are SUMO's
        normal edges -- which leaves it for the next decision.  Answers
        whether it moved.
        """
        meso = self._meso
        if meso is None:
            return False
        tc = self._traci
        try:
            edge = str(tc.vehicle.getRoadID(sumo_id))
            if not meso.has_link(edge):
                return False
            route = list(tc.vehicle.getRoute(sumo_id))
            index = int(tc.vehicle.getRouteIndex(sumo_id))
            offset = float(tc.vehicle.getLanePosition(sumo_id))
            max_speed = float(tc.vehicle.getMaxSpeed(sumo_id))
            length = float(tc.vehicle.getLength(sumo_id))
            width = float(tc.vehicle.getWidth(sumo_id))
            # A vehicle given a length of its own has a type of its own
            # (`<type>@<id>`), which goes with it; its length and width are
            # put back when it returns.
            type_id = str(tc.vehicle.getTypeID(sumo_id)).split("@", 1)[0]
        except Exception as exc:  # noqa: BLE001 - one vehicle must not end the run
            logger.debug("SUMO: %s stays microscopic: %s", sumo_id, exc)
            return False
        if not (0 <= index < len(route) and route[index] == edge):
            route, index = [edge], 0
        # Held to the visibility, it keeps the capped speed in the
        # mesoscopic model, and what it was held from beside it: the cap is
        # lifted when the fog clears (_follow_visibility) or the vehicle
        # returns (_to_microscopic).  The capped speed alone would outlast
        # the fog (#1988).
        held = self._max_speeds.get(sumo_id)
        # Into the mesoscopic model first: one that refuses it (SUMO's
        # mesoscopic one may) leaves the vehicle where it is, in SUMO and
        # CARLA.
        try:
            meso.add(
                sumo_id,
                route[index:],
                now=now,
                offset_m=offset,
                max_speed=max_speed,
                length=length,
                type_id=type_id,
                speed_cap=self._commanded.get(sumo_id),
            )
        except ValueError as exc:
            logger.debug("SUMO: %s stays microscopic: %s", sumo_id, exc)
            return False
        entity = self._driven.get(sumo_id)
        if entity is not None:
            actor = getattr(entity, "actor", None)
            if not entity._replace_actor(None):
                meso.remove(sumo_id)
                self._stays_microscopic.add(sumo_id)
                return False
            del self._driven[sumo_id]
            self._lane_targets.pop(sumo_id, None)
            self._meso_entities[sumo_id] = entity
            self._meso_blueprints[sumo_id] = str(
                getattr(actor, "type_id", None) or self._config.blueprint
            )
            self._forget_actor(actor)
        else:
            self._forget_actor(self._ambient.pop(sumo_id, None))
        self._mirror_lengths.pop(sumo_id, None)
        try:
            tc.vehicle.remove(sumo_id)
        except Exception as exc:  # noqa: BLE001 - it may have left this step
            logger.debug("SUMO: removing %s: %s", sumo_id, exc)
        self._max_speeds.pop(sumo_id, None)
        self._meso_widths[sumo_id] = width
        if held is not None:
            self._meso_held[sumo_id] = held
        # Its draws go with it, given again when it is back (#3444).
        self._meso_draws[sumo_id] = self._vehicle_draws.pop(sumo_id, {})
        if entity is not None:
            self._mark_fidelity(entity, SimulationFidelity.MESOSCOPIC)
            logger.info("SUMO: %s is mesoscopic now; out of CARLA", sumo_id)
        self._level_changes[0] += 1
        return True

    def _to_microscopic(self, world: Any, sumo_id: str, now: float) -> bool:
        """Put *sumo_id* back into SUMO where the queue model has it.

        SUMO inserts it on the best lane for its route, at the fastest speed
        that is safe there, or holds it until it is; an ambient vehicle is
        mirrored into CARLA once it is in, like the rest of SUMO's traffic,
        while an entity gets its actor here, at once, so the scenario never
        holds an entity that is microscopic without one.  Answers whether it
        moved; one that did not (no room in CARLA, or SUMO refused it) stays
        mesoscopic until the next decision.
        """
        meso = self._meso
        if meso is None or sumo_id not in meso:
            return False
        vehicle = meso.vehicle(sumo_id)
        link, offset = meso.position(sumo_id, now)
        speed = meso.speed(sumo_id, now)
        if speed <= 0.1:
            depart_speed = "0"
        elif vehicle.speed_cap is not None:
            # At the speed it was told to keep, which SUMO's "max" knows nothing of.
            depart_speed = f"{speed:.2f}"
        else:
            depart_speed = "max"  # the fastest that is safe where it goes in
        entity = self._meso_entities.get(sumo_id)
        actor = None
        if entity is not None:
            actor = self._spawn_actor(
                world,
                self._meso_blueprints.get(sumo_id, self._config.blueprint),
                str(getattr(entity, "role_name", None) or sumo_id),
                self._meso_carla_pose(sumo_id, now, world),
            )
            if actor is None:
                return False
        tc = self._traci
        route_id = self._new_route_id(sumo_id)
        try:
            tc.route.add(route_id, vehicle.remaining_route)
            tc.vehicle.add(
                sumo_id,
                route_id,
                typeID=vehicle.type_id or "DEFAULT_VEHTYPE",
                departLane="best",
                departPos=f"{min(offset, max(meso.link(link).length - 0.1, 0.0)):.2f}",
                departSpeed=depart_speed,
            )
            # Its own, not a cap the visibility held it to: held anew as it
            # departs, if the fog is still there (_follow_visibility).
            held = self._meso_held.get(sumo_id)
            max_speed = held[0] if held is not None else vehicle.max_speed
            if math.isfinite(max_speed):
                tc.vehicle.setMaxSpeed(sumo_id, max_speed)
            tc.vehicle.setLength(sumo_id, vehicle.length)
            if sumo_id in self._meso_widths:
                tc.vehicle.setWidth(sumo_id, self._meso_widths[sumo_id])
            if vehicle.speed_cap is not None:
                tc.vehicle.setSpeed(sumo_id, vehicle.speed_cap)
            if vehicle.type_id == EMERGENCY_TYPE:
                # Off duty, as it first joined (_add_vehicle): re-added, its
                # device sounds and its speed mode is the device's 7 (#2592).
                tc.vehicle.setParameter(sumo_id, _BLUELIGHT_REACTION, "0")
                tc.vehicle.setSpeedMode(sumo_id, _SPEED_MODE_DEFAULT)
        except Exception as exc:  # noqa: BLE001 - one vehicle must not end the run
            # The scenario's own vehicle is worth a line; SUMO's traffic is not.
            log = logger.warning if entity is not None else logger.debug
            log("SUMO: %s stays mesoscopic: %s", sumo_id, exc)
            try:
                tc.vehicle.remove(sumo_id)
            except Exception:  # noqa: BLE001 - it was never added
                pass
            self._forget_actor(actor)
            return False
        meso.remove(sumo_id)
        self._meso_widths.pop(sumo_id, None)
        self._meso_held.pop(sumo_id, None)
        if entity is not None:
            del self._meso_entities[sumo_id]
            self._meso_blueprints.pop(sumo_id, None)
            entity._replace_actor(actor)
            if id(entity) in self._released:
                self._publish(sumo_id, actor)
            else:
                tc.vehicle.setColor(sumo_id, _DRIVEN_COLOR)
                self._driven[sumo_id] = entity
            # On a call, its siren sounded again, as when it joined (_join).
            if self._emergency_ids.get(id(entity)) == sumo_id and getattr(
                entity, "in_emergency", False
            ):
                self._sound_siren(sumo_id, entity, True)
            self._mark_fidelity(entity, SimulationFidelity.MICROSCOPIC)
            logger.info("SUMO: %s is microscopic again; back in CARLA", sumo_id)
        self._level_changes[1] += 1
        return True

    def _meso_has_height(self) -> bool:
        """Whether the mesoscopic roads put a vehicle at its lane's height."""
        return self._meso_roads is not None and self._meso_roads.has_elevation

    def _meso_pose(self, sumo_id: str, now: float) -> Pose2D:
        """Where the queue model has *sumo_id*, in SUMO's frame (front bumper).

        On the rightmost lane a car may use: the queue model has no lanes.
        """
        assert self._meso is not None and self._meso_roads is not None
        return self._meso_roads.pose(*self._meso.position(sumo_id, now))

    def _meso_carla_pose(self, sumo_id: str, now: float, world: Any = None) -> Pose2D:
        """Where the queue model has *sumo_id*, in CARLA's frame: its box
        centre (:meth:`_spawn_at_centre` puts an actor's there).

        At the height of its lane in SUMO's network, which keeps the
        OpenDRIVE's elevation; on a network that has none, and given the
        *world*, at the height of CARLA's driving lane there
        (:func:`_carla_road_height`), so an actor spawned there is not put
        at z = 0 on a map whose roads are not.
        """
        assert self._meso is not None and self._meso_roads is not None
        pose = sumo_to_carla(
            self._meso_pose(sumo_id, now),
            self._meso.vehicle(sumo_id).length,
            self._offset,
        )
        if world is not None and not self._meso_roads.has_elevation:
            z = _carla_road_height(world, pose.x, pose.y)
            if z is not None:
                pose = Pose2D(pose.x, pose.y, z, pose.heading_deg)
        return pose

    def _spawn_actor(
        self, world: Any, blueprint_id: str, role_name: str, pose: Pose2D
    ) -> Any:
        """Spawn *blueprint_id* as *role_name* with its box centred at the
        CARLA *pose*; ``None`` if the spot is taken, or if the world has
        neither *blueprint_id* nor the config's ``blueprint``."""
        found = self._find_blueprint(
            world.get_blueprint_library(), blueprint_id, self._config.blueprint
        )
        if found is None:
            return None
        blueprint, blueprint_id = found
        if blueprint.has_attribute("role_name"):
            blueprint.set_attribute("role_name", role_name)
        return self._spawn_at_centre(world, blueprint, blueprint_id, pose)

    def _spawn_at_centre(
        self, world: Any, blueprint: Any, blueprint_id: str, centre: Pose2D
    ) -> Any:
        """Spawn *blueprint* with its bounding box centred at the CARLA
        *centre* (what :func:`sumo_to_carla` gives); ``None`` if the spot is
        taken.

        A blueprint carries no bounding box -- CARLA knows an actor's box only
        once it stands in the world -- so the origin it is spawned at is a
        guess: the box offset the last actor of the same blueprint had, none
        for the first.  Where the actor's own offset differs, it is put where
        its box is centred at once (``set_transform``), before the first tick
        it is followed on.  As near the road as CARLA takes it
        (:data:`_SPAWN_LIFTS_M`): at road height the wheels touch the kerb and
        the spawn is refused, and one spawned higher falls onto the road,
        visibly (#1003).
        """
        import typesafe_carla.carla as carla  # noqa: PLC0415

        guess = self._blueprint_offsets.get(blueprint_id, (0.0, 0.0))

        def at(offset: tuple[float, float], lift: float) -> Any:
            origin = box_centre_to_origin(centre, offset)
            return carla.Transform(
                carla.Location(origin.x, origin.y, centre.z + lift),
                carla.Rotation(yaw=centre.heading_deg),
            )

        actor = None
        lift = _SPAWN_LIFTS_M[0]
        for lift in _SPAWN_LIFTS_M:
            actor = world.try_spawn_actor(blueprint, at(guess, lift))
            if actor is not None:
                break
        if actor is None:
            return None
        offset = self._box_offset(actor)
        self._blueprint_offsets[blueprint_id] = offset
        self._blueprint_lengths[blueprint_id] = self._length(actor)
        if offset != guess:
            actor.set_transform(at(offset, lift))
        return actor

    def _forget_actor(self, actor: Any) -> None:
        """Destroy *actor* and what the followers kept for it."""
        if actor is None:
            return
        self._physics.pop(actor.id, None)
        self._constant_speed.pop(actor.id, None)
        self._signalling.pop(actor.id, None)
        self._box_offsets.pop(actor.id, None)
        try:
            actor.destroy()
        except RuntimeError:
            pass

    # ------------------------------------------------------------------
    # Internals: SUMO's pedestrians in CARLA
    # ------------------------------------------------------------------

    def _person_policy(self) -> Optional[MesoscopicConfig]:
        """The radii a SUMO pedestrian is mirrored into CARLA within, or
        ``None`` to mirror every one."""
        pedestrians = self._config.pedestrians
        if pedestrians.radius_m is not None:
            return MesoscopicConfig(enabled=True, micro_radius_m=pedestrians.radius_m)
        if self._config.mesoscopic.enabled:
            return self._config.mesoscopic
        return None

    def _sync_persons(self, world: Any) -> None:
        """Mirror SUMO's own pedestrians near a focus point into CARLA.

        Like the traffic: one within the near radius gets a walker, one
        beyond the far radius loses it, and one between keeps what it has;
        the rest walk on in SUMO only.  At most ``pedestrians.max_persons``
        of them, the nearest first, with a radius or without (#3934).  A
        walker follows its person as an ambient car follows its vehicle under
        ``teleport``: put where the person was at the start of the step and
        walked at its speed, so CARLA animates it.
        """
        if not self._config.pedestrians.enabled:
            return
        tc = self._traci
        published = set(self._walkers.values()) | set(self._walked)
        policy = self._person_policy()
        limit = self._config.pedestrians.max_persons
        persons = [p for p in tc.person.getIDList() if p not in published]
        # Measured with a radius, and with a limit even without one: the
        # limit keeps the nearest, as the cars' does (#3934).
        focus = self._focus_points() if policy is not None or limit is not None else []
        if not focus:
            # Nothing to measure from, or nothing to measure for: the first
            # ones SUMO lists, up to the limit.
            wanted = nearest_cut(persons, False, None, limit) or []
        else:
            distance: dict[str, float] = {}
            for person in persons:
                x, y = tc.person.getPosition(person)
                d = min(math.hypot(x - fx, y - fy) for fx, fy in focus)
                current = (
                    SimulationFidelity.MICROSCOPIC
                    if person in self._persons
                    else SimulationFidelity.MESOSCOPIC
                )
                if (
                    policy is None
                    or policy.decide(current, d) is SimulationFidelity.MICROSCOPIC
                ):
                    distance[person] = d
            wanted = nearest_by_distance(list(distance), distance, None, limit)
        keep = set(wanted)
        for person in [p for p in self._persons if p not in keep]:
            self._forget_actor(self._persons.pop(person))
        library = None
        for person in wanted:
            pose = self._person_carla_pose(person)
            walker = self._persons.get(person)
            if walker is None:
                if library is None:
                    library = world.get_blueprint_library()
                walker = self._spawn_walker(world, library, person, pose)
                if walker is not None:
                    self._persons[person] = walker
                continue
            self._walk(walker, pose, float(tc.person.getSpeed(person)))

    def _person_carla_pose(self, person: str, angle: Optional[float] = None) -> Pose2D:
        """Where *person* is, in CARLA's frame, facing SUMO's *angle* when
        given (a walk's heading, in SUMO's frame), else its own."""
        tc = self._traci
        x, y, z = tc.person.getPosition3D(person)
        if angle is None:
            angle = tc.person.getAngle(person)
        return sumo_to_carla(Pose2D(x, y, z, angle), 0.0, self._offset)

    def _spawn_walker(self, world: Any, library: Any, person: str, pose: Pose2D) -> Any:
        """A walker for *person* at *pose*; ``None`` if the spot is taken
        (tried again next tick)."""
        import typesafe_carla.carla as carla  # noqa: PLC0415

        blueprint = library.find(self._walker_blueprint(library))
        if blueprint.has_attribute("role_name"):
            blueprint.set_attribute("role_name", f"{_MIRROR_PREFIX}{person}")
        if blueprint.has_attribute("is_invincible"):
            blueprint.set_attribute("is_invincible", "false")
        # A little above the footway, as CARLA's own walker spawns are.
        return world.try_spawn_actor(
            blueprint,
            carla.Transform(
                carla.Location(pose.x, pose.y, pose.z + 1.0),
                carla.Rotation(yaw=pose.heading_deg),
            ),
        )

    def _walker_blueprint(self, library: Any) -> str:
        """The configured walker blueprint, or -- when this CARLA build has no
        such blueprint (CARLA 0.10 has none of 0.9's ``walker.pedestrian.0001``
        ...) -- the first ``walker.pedestrian.*`` it has, said once."""
        if self._walker_type is not None:
            return self._walker_type
        wanted = self._config.pedestrians.blueprint
        try:
            library.find(wanted)
            self._walker_type = wanted
        except (IndexError, RuntimeError):
            found = sorted(str(b.id) for b in library.filter("walker.pedestrian.*"))
            if not found:
                raise RuntimeError(
                    f"SUMO's persons cannot be mirrored: CARLA has no {wanted!r} "
                    "and no walker.pedestrian.* blueprint at all"
                ) from None
            self._walker_type = found[0]
            logger.warning(
                "SUMO: CARLA has no walker blueprint %r; mirroring persons as %r "
                "(traffic.options.pedestrians.blueprint)",
                wanted,
                found[0],
            )
        return self._walker_type

    def _walk(self, walker: Any, pose: Pose2D, speed: float) -> None:
        """Put *walker* where its person was at the start of this step, facing
        and walking the way it goes."""
        import typesafe_carla.carla as carla  # noqa: PLC0415

        dt = self._context.fixed_delta_seconds if self._context is not None else 0.05
        yaw = math.radians(pose.heading_deg)
        now = walker.get_transform()
        transform = carla.Transform(
            carla.Location(
                pose.x - math.cos(yaw) * speed * dt,
                pose.y - math.sin(yaw) * speed * dt,
                now.location.z,
            ),
            carla.Rotation(yaw=pose.heading_deg),
        )
        from ...entity.pedestrian_entity import (  # noqa: PLC0415
            walker_control_speed,
        )

        # The command CARLA 0.10 walks it at *speed* with, capped at what it
        # can walk rather than warned about (it is sent every tick), and never
        # negative (#2170).
        control = carla.WalkerControl(
            direction=carla.Vector3D(math.cos(yaw), math.sin(yaw), 0.0),
            speed=walker_control_speed(speed),
        )
        if self._context is not None and self._context.client is not None:
            self._commands += [
                carla.command.ApplyTransform(walker.id, transform),
                carla.command.ApplyWalkerControl(walker.id, control),
            ]
        else:
            walker.set_transform(transform)
            walker.apply_control(control)

    # ------------------------------------------------------------------
    # Internals: how drivers drive, and pedestrians walk
    # ------------------------------------------------------------------

    def _pedestrian_type(self, out: Path) -> Optional[Path]:
        """Write SUMO's default pedestrian type as a distribution of
        :data:`PEDESTRIAN_TYPES` types, each with its own draw of the run's
        pedestrian parameters, into *out*; ``None`` when none are set.

        A type, not each person: SUMO reads the junction model's
        ``jmDriveAfterRedTime`` off the type alone, and TraCI cannot set it on
        a person.  SUMO gives each person one of the distribution's types as
        it is added, so each walks as its own draw says.  SUMO's own
        pedestrians (``pedestrians``, and a ``route_path`` demand's that names
        no type of its own) are of it.
        """
        parameters = self.pedestrian_parameters
        if not parameters.set_fields():
            return None
        members = []
        for _ in range(PEDESTRIAN_TYPES):
            attributes: dict[str, float] = {}
            walking = parameters.walking_speed_mps
            if walking is not None:
                attributes["maxSpeed"] = walking.draw(
                    self._draws, PEDESTRIAN_BOUNDS["walking_speed_mps"]
                )
                # The draw is the person's speed: no second spread of SUMO's.
                attributes["speedDev"] = 0.0
            gap = parameters.min_gap_m
            if gap is not None:
                attributes["minGap"] = gap.draw(
                    self._draws, PEDESTRIAN_BOUNDS["min_gap_m"]
                )
            red = parameters.red_light_violation_s
            if red is not None:
                attributes["jmDriveAfterRedTime"] = red.draw(
                    self._draws, PEDESTRIAN_BOUNDS["red_light_violation_s"]
                )
            members.append(attributes)
        return _write_type_distribution(
            out / "pedestrian_type.add.xml", "DEFAULT_PEDTYPE", "pedestrian", members
        )

    def _bicycle_type(self, out: Path) -> Optional[Path]:
        """Write SUMO's default bicycle type as a distribution of
        :data:`BICYCLE_TYPES` types, each with its own draw of the run's
        bicycle parameters, into *out*; ``None`` when none are set.

        As for pedestrians (:meth:`_pedestrian_type`): SUMO gives each bicycle
        one of the distribution's types as it is added, so each rides as its
        own draw says.  SUMO's own bicycles (``bicycles``), a ``route_path``
        demand's of SUMO's default bicycle type and the scenario's bicycles
        SUMO drives or is told of are all of it.
        """
        riding = self.bicycle_parameters.spreads()
        if not riding:
            return None
        members = []
        for _ in range(BICYCLE_TYPES):
            attributes = {
                _BICYCLE_ATTRIBUTES[name]: spread.draw(
                    self._draws, BICYCLE_BOUNDS[name]
                )
                for name, spread in riding.items()
            }
            if "max_speed_mps" in riding:
                # The speed it rides at is desiredMaxSpeed (SUMO's 20 km/h for
                # a bicycle), below a maxSpeed of 50 km/h: both are the draw,
                # with no second spread of SUMO's.
                attributes["desiredMaxSpeed"] = attributes["maxSpeed"]
                attributes["speedDev"] = 0.0
            members.append(attributes)
        return _write_type_distribution(
            out / "bicycle_type.add.xml", _BICYCLE_TYPE, "bicycle", members
        )

    def _apply_parameters(self) -> None:
        """Give each vehicle that has just departed, and that SUMO drives,
        its own draw of the run's parameters.

        On the vehicle, not its type: a demand file (``route_path``) brings
        types of its own, and its vehicles are SUMO's to drive all the same.
        Before :meth:`_follow_visibility` reads the vehicle's ``decel`` and
        ``tau``, so the sight speed is worked out from its draws.  Not a
        bicycle: a rider draws ``bicycles``' parameters, off its type.
        """
        parameters = self.vehicle_parameters
        draws = bool(parameters.set_fields())
        sublane = self._config.lateral_resolution_m is not None
        own = self._own_overrides
        returning = self._meso_draws
        if draws or sublane or own or returning:
            for sumo_id in self._departed_ids():
                kept = returning.pop(sumo_id, None)
                if self._published_here(sumo_id):  # CARLA's side drives those
                    if kept is not None:
                        # Sent nothing -- its lane-change mode is CARLA's
                        # (_publish) -- but still its own, for a later round
                        # trip to give it again and draw nothing new.
                        self._vehicle_draws.setdefault(sumo_id, {}).update(kept)
                    continue
                if sublane:
                    self._no_sidestep_standing(sumo_id)
                if kept is not None:
                    # Back from the queue model: the draws it had, its own
                    # overrides' among them, not new ones from the run's
                    # stream (#3444, #2592).
                    self._send_vehicle_draws(sumo_id, kept)
                    continue
                if draws:
                    self._draw_vehicle(sumo_id, parameters)
                if sumo_id in own:
                    # Its own over the run's, given it after the run's draw.
                    self._draw_vehicle(sumo_id, own[sumo_id])
        overrides = self._pedestrian_overrides
        if overrides is not None:
            for person in self._traci.simulation.getDepartedPersonIDList():
                self._draw_person(person, overrides)
        riders = self._bicycle_overrides
        if riders is not None:
            for sumo_id in self._departed_ids():
                if not self._published_here(sumo_id) and self._is_bicycle(sumo_id):
                    self._draw_bicycle(sumo_id, riders)

    def _no_sidestep_standing(self, sumo_id: str) -> None:
        """Keep *sumo_id* from moving sideways while it stands.

        The sublane model lets a standing vehicle crab sideways at its full
        lateral speed: held behind a pedestrian, it edges round them a hand's
        breadth away, and no car under CARLA's physics can follow that.
        """
        try:
            self._traci.vehicle.setParameter(
                sumo_id, "laneChangeModel.lcMaxSpeedLatStanding", "0"
            )
        except Exception as exc:  # noqa: BLE001 - one vehicle must not end the run
            logger.warning("SUMO could not hold %s sideways: %s", sumo_id, exc)

    def _draw_vehicle(self, sumo_id: str, parameters: VehicleParameters) -> None:
        """Give *sumo_id* its own draw of each field *parameters* sets; not a
        bicycle, whose rider draws ``bicycles``' parameters off its type."""
        if self._is_bicycle(sumo_id):
            return
        self._send_vehicle_draws(sumo_id, self._vehicle_draw(parameters))

    def _vehicle_draw(
        self, parameters: VehicleParameters
    ) -> dict[str, Union[float, bool]]:
        """One vehicle's draw of each field *parameters* sets, from the
        run's stream, in the order :meth:`_draw_vehicle` has always drawn
        them; ``lane_changes`` as is."""
        rng = self._draws
        values: dict[str, Union[float, bool]] = {}
        for name, value in (
            ("speed_factor", parameters.speed_factor),
            ("min_gap_m", parameters.min_gap_m),
            ("accel", parameters.accel),
            ("decel", parameters.decel),
            ("reaction_time_s", parameters.reaction_time_s),
            ("imperfection", parameters.imperfection),
            ("max_lateral_speed_mps", parameters.max_lateral_speed_mps),
            ("max_lateral_accel", parameters.max_lateral_accel),
        ):
            if value is not None:
                values[name] = value.draw(rng, VEHICLE_BOUNDS[name])
        if parameters.lane_changes is not None:
            # The one field that is no spread: a bool, sent as a
            # lane-change mode (_send_vehicle_draws), not a number.
            values["lane_changes"] = bool(parameters.lane_changes)
        return values

    def _send_vehicle_draws(
        self, sumo_id: str, values: dict[str, Union[float, bool]]
    ) -> None:
        """Give *sumo_id* *values* (:meth:`_vehicle_draw`'s), and keep each
        one sent as the vehicle's own (:attr:`_vehicle_draws`)."""
        pending = self._meso_draws.get(sumo_id)
        if pending is not None:
            # Put back and not departed yet: what it departs with (#3444).
            pending.update(values)
        vehicle = self._traci.vehicle
        sent = self._vehicle_draws.setdefault(sumo_id, {})
        try:
            for name, draw in values.items():
                if name == "lane_changes":
                    vehicle.setLaneChangeMode(
                        sumo_id,
                        _LANE_CHANGE_MODE_DEFAULT
                        if draw
                        else _LANE_CHANGE_MODE_STRATEGIC,
                    )
                elif name in _LANE_CHANGE_MODEL_PARAMETERS:
                    model = _LANE_CHANGE_MODEL_PARAMETERS[name]
                    vehicle.setParameter(
                        sumo_id, f"laneChangeModel.{model}", f"{draw:g}"
                    )
                else:
                    getattr(vehicle, _VEHICLE_SETTERS[name])(sumo_id, draw)
                sent[name] = draw
        except Exception as exc:  # noqa: BLE001 - one vehicle must not end the run
            logger.warning(
                "SUMO could not set the traffic parameters of %s: %s", sumo_id, exc
            )

    def _draw_bicycle(self, sumo_id: str, parameters: BicycleParameters) -> None:
        """Give the bicycle *sumo_id* its own draw of each field *parameters*
        sets that a bicycle can be given during a run."""
        vehicle = self._traci.vehicle
        try:
            for name, spread in parameters.spreads().items():
                setter = _BICYCLE_SETTERS.get(name)
                if setter is not None:
                    draw = spread.draw(self._draws, BICYCLE_BOUNDS[name])
                    getattr(vehicle, setter)(sumo_id, draw)
        except Exception as exc:  # noqa: BLE001 - one bicycle must not end the run
            logger.warning(
                "SUMO could not set the bicycle parameters of %s: %s", sumo_id, exc
            )

    def _draw_person(self, person: str, parameters: PedestrianParameters) -> None:
        """Give SUMO's pedestrian *person* its own draw of the fields
        *parameters* sets that a person can be given during a run."""
        if person in self._walkers.values():
            return  # one of CARLA's, placed in SUMO where it stands
        tc = self._traci
        try:
            walking = parameters.walking_speed_mps
            if walking is not None:
                tc.person.setMaxSpeed(
                    person,
                    walking.draw(self._draws, PEDESTRIAN_BOUNDS["walking_speed_mps"]),
                )
                tc.person.setSpeedFactor(person, 1.0)  # the draw is the speed
            gap = parameters.min_gap_m
            if gap is not None:
                tc.person.setMinGap(
                    person, gap.draw(self._draws, PEDESTRIAN_BOUNDS["min_gap_m"])
                )
        except Exception as exc:  # noqa: BLE001 - one person must not end the run
            logger.warning(
                "SUMO could not set the pedestrian parameters of %s: %s", person, exc
            )

    # ------------------------------------------------------------------
    # Internals: what drivers see
    # ------------------------------------------------------------------

    def _follow_visibility(self, world: Any) -> None:
        """Hold SUMO's own traffic to the speed it stops from within what its
        drivers see: every vehicle when the visibility changes, and the ones
        that have just departed otherwise."""
        if not self._follows_visibility:
            return
        seen = world_visibility(episode_of(world))
        if seen is None and self._visibility is None:
            return  # nothing set, nothing held: no TraCI call at all
        tc = self._traci
        changed = seen != self._visibility
        if self._max_speeds:
            for sumo_id in tc.simulation.getArrivedIDList():
                self._max_speeds.pop(sumo_id, None)
        if not changed:
            ids = self._departed_ids()
        elif seen is None:
            self._visibility = None
            logger.info("SUMO: drivers see as far as SUMO lets them again")
            # Only the held ones have anything to get back, if still there.
            present = set(self._known_vehicles())
            ids = [i for i in self._max_speeds if i in present]
            self._max_speeds = {i: self._max_speeds[i] for i in ids}
        else:
            self._visibility = seen
            logger.info("SUMO: drivers see %.0f m; traffic is held to it", seen)
            ids = self._known_vehicles()
        for sumo_id in ids:
            if not self._is_scenarios(sumo_id):
                self._hold_to_sight(sumo_id, seen)
        if changed:
            self._hold_meso_to_sight(seen)

    def _hold_meso_to_sight(self, seen: Optional[float]) -> None:
        """Hold the vehicles the queue model has, that the visibility held
        when they left SUMO, to *seen* metres; ``None`` gives them their own
        maximum speed back.

        One that went into the queue model before the fog has no deceleration
        or tau there to be held by: it keeps its own speed until it returns
        to SUMO, where the visibility holds it as it departs.
        """
        meso = self._meso
        if meso is None:
            self._meso_held = {}
            return
        now = self._now()
        for sumo_id, held in list(self._meso_held.items()):
            if sumo_id not in meso:
                del self._meso_held[sumo_id]
            elif seen is None:
                meso.set_max_speed(sumo_id, held[0], now)
                del self._meso_held[sumo_id]
            else:
                meso.set_max_speed(
                    sumo_id,
                    _sight_cap(sumo_id, seen, held, self._run_seed()),
                    now,
                )

    def _run_seed(self) -> int:
        """The run's seed (:class:`~..context.TrafficContext`'s), or its
        default before the backend is prepared."""
        if self._context is None:
            return TrafficContext().random_seed
        return self._context.random_seed

    def _hold_to_sight(self, sumo_id: str, seen: Optional[float]) -> None:
        """Cap *sumo_id*'s maximum speed at the one its driver keeps in
        *seen* metres -- the weather rules' ``sight_speed`` at the driver's
        own quantile, scaled to the vehicle's braking and reaction, never
        above the speed it stops from within them; ``None`` gives it its own
        back."""
        vehicle = self._traci.vehicle
        if seen is None:
            if sumo_id in self._max_speeds:
                vehicle.setMaxSpeed(sumo_id, self._max_speeds.pop(sumo_id)[0])
            return
        held = self._max_speeds.get(sumo_id)
        if held is None:
            # The vehicle's own: its draws of the parameters, when set.
            held = self._max_speeds[sumo_id] = (
                vehicle.getMaxSpeed(sumo_id),
                vehicle.getDecel(sumo_id),
                vehicle.getTau(sumo_id),
            )
        vehicle.setMaxSpeed(sumo_id, _sight_cap(sumo_id, seen, held, self._run_seed()))

    # ------------------------------------------------------------------
    # Internals: traffic lights
    # ------------------------------------------------------------------

    def _match_signals(self, world: Any) -> dict[tuple[str, int], tuple[Any, ...]]:
        """Each SUMO signal link, and the CARLA lights that switch it.

        Read off roadgen's traces when the network was built here: a CARLA light
        is the OpenDRIVE signal of its ``get_opendrive_id()``, and the traces
        follow that signal through the map to the SUMO links leaving the lane
        its movement starts from.  A network given as ``net_path`` has no
        traces, and is matched by where each light's lanes fall in it instead.
        Either way a light standing on a junction's connecting road keeps only
        the links of its own movement (:meth:`_movement_links`), and a link
        several lights still claim follows the one whose movement it is
        (:meth:`_claimed_signals`).
        """
        table = SignalTable.load(self._network) if self._network else None
        if table is None:
            logger.info(
                "No roadgen traces beside the SUMO network; matching CARLA lights "
                "to SUMO signal links by position"
            )
            return self._match_signals_by_position(world)
        claimed: dict[tuple[str, int], list[Any]] = {}
        exits: dict[int, list[tuple[float, float]]] = {}
        unmatched = []
        for light in world.get_actors().filter("traffic.traffic_light"):
            links = table.links(light.get_opendrive_id())
            if not links:
                unmatched.append(light.get_opendrive_id())
                continue
            exits[id(light)] = self._movement_exits(light)
            for link in self._movement_links(links, exits[id(light)]):
                claimed.setdefault(link, []).append(light)
        if unmatched:
            logger.warning(
                "No SUMO signal link for CARLA light(s) %s; SUMO keeps its own "
                "program there",
                ", ".join(sorted(unmatched)),
            )
        return self._claimed_signals(claimed, exits)

    def _match_signals_by_position(
        self, world: Any
    ) -> dict[tuple[str, int], tuple[Any, ...]]:
        """Each SUMO signal link the CARLA lights standing over its lane control."""
        tc = self._traci
        links: dict[str, list[tuple[str, int]]] = {}
        for tls in tc.trafficlight.getIDList():
            for index, controlled in enumerate(tc.trafficlight.getControlledLinks(tls)):
                for in_lane, _out, _via in controlled:
                    lane_links = links.setdefault(in_lane, [])
                    if (tls, index) not in lane_links:
                        lane_links.append((tls, index))
        claimed: dict[tuple[str, int], list[Any]] = {}
        exits: dict[int, list[tuple[float, float]]] = {}
        for light in world.get_actors().filter("traffic.traffic_light"):
            own: list[tuple[str, int]] = []
            for waypoint in light.get_affected_lane_waypoints():
                back = waypoint.previous(2.0)
                where = (back[0] if back else waypoint).transform.location
                sx, sy = carla_xy_to_sumo(where.x, where.y, self._offset)
                try:
                    edge, _pos, lane = tc.simulation.convertRoad(
                        sx, sy, False, "passenger"
                    )
                except Exception:  # noqa: BLE001
                    continue
                own += [li for li in links.get(f"{edge}_{lane}", []) if li not in own]
            if not own:
                continue
            exits[id(light)] = self._movement_exits(light)
            for link in self._movement_links(own, exits[id(light)]):
                claimed.setdefault(link, []).append(light)
        return self._claimed_signals(claimed, exits)

    def _claimed_signals(
        self,
        claimed: dict[tuple[str, int], list[Any]],
        exits: dict[int, list[tuple[float, float]]],
    ) -> dict[tuple[str, int], tuple[Any, ...]]:
        """*claimed*, each link's lights once each, the one whose movement it
        is first.

        Lights of movements SUMO does not tell apart can claim one link, and
        are rarely green together: the link follows the light whose movement
        leaves the junction nearest its outgoing lanes
        (:func:`.signal_states.leading_claims`; :attr:`_signal_leads` counts
        those leading where not all do), and all of them only when no light's
        movement is known -- then in the most restrictive state they show
        (:meth:`_signals_to_sumo`).  Under ``traffic_light_authority=sumo``
        every light claiming a link shows its state.
        """
        matched: dict[tuple[str, int], tuple[Any, ...]] = {}
        self._signal_leads = {}
        for link, claims in claimed.items():
            lights = list({id(light): light for light in claims}.values())
            if len(lights) > 1:
                outs = self._link_outs([link]).get(link, [])
                order, lead = leading_claims(
                    outs,
                    [exits.get(id(light), []) for light in lights],
                    _MOVEMENT_SLACK_M,
                )
                lights = [lights[i] for i in order]
                if lead < len(lights):
                    self._signal_leads[link] = lead
            matched[link] = tuple(lights)
        logger.info(
            "Matched %d SUMO signal link(s) to CARLA lights; %d claimed by "
            "several, %d of them followed by one",
            len(matched),
            sum(1 for lights in matched.values() if len(lights) > 1),
            sum(1 for lead in self._signal_leads.values() if lead == 1),
        )
        return matched

    def _link_outs(
        self, links: list[tuple[str, int]]
    ) -> dict[tuple[str, int], list[tuple[str, tuple[float, float]]]]:
        """Each of *links*' connections' outgoing lanes, as ``(edge, the lane's
        first point)`` in SUMO's coordinates; none for a link SUMO or
        sumolib cannot say."""
        outs: dict[tuple[str, int], list[tuple[str, tuple[float, float]]]] = {}
        controlled: dict[str, list[list[tuple[str, str, str]]]] = {}
        for tls, index in links:
            lanes: list[tuple[str, tuple[float, float]]] = []
            outs[(tls, index)] = lanes
            if tls not in controlled:
                try:
                    controlled[tls] = self._controlled_links(tls)
                except Exception as exc:  # noqa: BLE001 - no lanes to say
                    logger.debug("SUMO: reading %s's links: %s", tls, exc)
                    controlled[tls] = []
            connections = controlled[tls][index] if index < len(controlled[tls]) else []
            for _in, out_lane, _via in connections:
                try:
                    first = self._net.getLane(out_lane).getShape()[0]
                except Exception:  # noqa: BLE001 - a lane sumolib lacks
                    continue
                lanes.append((lane_edge(out_lane), (float(first[0]), float(first[1]))))
        return outs

    def _movement_links(
        self, links: list[tuple[str, int]], exits: list[tuple[float, float]]
    ) -> list[tuple[str, int]]:
        """Those of a light's *links* that make its own movement, which leaves
        its junction at *exits* (:meth:`_movement_exits`).

        roadgen's traces, as a match by position, give a light every link
        leaving the lane it stands at; at a junction whose lights stand on its
        connecting roads, one per movement, those are the links of every
        movement from that lane, the others' lights' too.  Only the links into
        the SUMO edge where the light's movement leaves the junction are kept
        (:func:`.signal_states.movement_links`).  A light standing before its
        junction governs the whole lane, and keeps every link, as does one
        whose movement matches none of them.
        """
        if len(links) < 2 or not exits or self._net is None:
            return links
        return movement_links(self._link_outs(links), exits, _MOVEMENT_EXIT_M)

    def _movement_exits(self, light: Any) -> list[tuple[float, float]]:
        """Where *light*'s movements leave their junction, in SUMO's
        coordinates: from each of its stop waypoints on a junction's connecting
        road, the first waypoint past the junction.  None when a waypoint is
        not in a junction (the light governs the whole lane) or its way
        through the junction forks or does not end."""
        exits: list[tuple[float, float]] = []
        try:
            waypoints = list(light.get_affected_lane_waypoints())
        except Exception as exc:  # noqa: BLE001 - keep the whole lane
            logger.debug("CARLA light's lanes: %s", exc)
            return []
        try:
            for waypoint in waypoints:
                if not waypoint.is_junction:
                    return []
                here = waypoint
                for _ in range(int(_MOVEMENT_LENGTH_M / _MOVEMENT_STEP_M)):
                    ahead = here.next(_MOVEMENT_STEP_M)
                    if len(ahead) != 1:
                        return []
                    here = ahead[0]
                    if not here.is_junction:
                        break
                else:
                    return []
                where = here.transform.location
                exits.append(carla_xy_to_sumo(where.x, where.y, self._offset))
        except Exception as exc:  # noqa: BLE001 - keep the whole lane
            logger.debug("CARLA light's movement: %s", exc)
            return []
        return exits

    def _signals_to_sumo(self) -> None:
        tc = self._traci
        by_tls: dict[str, dict[int, str]] = {}
        for (tls, index), lights in self._signals.items():
            if len(lights) > 1:
                # The lights whose movement the link is, in the most
                # restrictive state they show.
                lights = lights[: self._signal_leads.get((tls, index), len(lights))]
            names = [traffic_light_state_name(light.get_state()) for light in lights]
            if len(names) > 1 and (tls, index) not in self._disagreeing:
                self._say_disagreeing((tls, index), lights, names)
            by_tls.setdefault(tls, {})[index] = restrictive_state(names)
        now = float(tc.simulation.getTime()) if self._own_programs else 0.0
        for tls, carla in by_tls.items():
            own = ""
            program = self._own_programs.get(tls)
            if program is not None:
                own = program_state(*program, now)
            state = link_states(
                tc.trafficlight.getRedYellowGreenState(tls),
                carla,
                self._permissive_links.get(tls, set()),
                self._bicycle_rides.get(tls, []),
                self._crossing_links.get(tls, []),
                own,
            )
            tc.trafficlight.setRedYellowGreenState(tls, state)

    def _say_disagreeing(
        self, link: tuple[str, int], lights: tuple[Any, ...], names: list[str]
    ) -> None:
        """Warn, once per *link*, when the *lights* switching it -- none of
        whose movements is known -- show different states (*names*): the link
        takes the most restrictive, so one light's movement may be held at
        its green.  Lights that always agree -- two heads of one signal
        controller -- say nothing."""
        shown = {name for name in names if name != "Unknown"}
        if len(shown) < 2:
            return
        self._disagreeing.add(link)
        ids = []
        for light in lights:
            try:
                ids.append(str(light.get_opendrive_id()))
            except Exception:  # noqa: BLE001 - a light without one
                ids.append(f"actor {getattr(light, 'id', '?')}")
        logger.warning(
            "SUMO signal link %s/%d is switched by CARLA lights %s, which show "
            "%s: it takes the most restrictive state; check the map's signals "
            "of that movement",
            link[0],
            link[1],
            ", ".join(ids),
            "/".join(names),
        )

    def _match_own_programs(
        self,
    ) -> dict[str, tuple[list[tuple[str, float]], int, float]]:
        """SUMO's own program of each junction where CARLA's lights switch
        some links but leave others no ride or crossing follows, as
        :func:`.signal_states.program_state` steps through it.

        Read before anything sets a light's state: once
        :meth:`_signals_to_sumo` has, SUMO runs a fixed program there, which
        would hold those links in the state they had for the whole run.  A
        junction whose program cannot be read keeps that state, said once.
        """
        tc = self._traci
        switched: dict[str, set[int]] = {}
        for tls, index in self._signals:
            switched.setdefault(tls, set()).add(index)
        out: dict[str, tuple[list[tuple[str, float]], int, float]] = {}
        running: list[str] = []
        for tls, indices in sorted(switched.items()):
            try:
                width = len(tc.trafficlight.getRedYellowGreenState(tls))
            except Exception as exc:  # noqa: BLE001
                logger.debug("SUMO: reading %s's state: %s", tls, exc)
                continue
            left = unfollowed_links(
                width,
                indices,
                self._bicycle_rides.get(tls, []),
                self._crossing_links.get(tls, []),
            )
            if not left:
                continue
            shown = ", ".join(str(index) for index in left)
            try:
                program = tc.trafficlight.getProgram(tls)
                logics = list(tc.trafficlight.getAllProgramLogics(tls))
                logic = next(
                    (lg for lg in logics if lg.programID == program), logics[0]
                )
                phases = [
                    (str(phase.state), float(phase.duration)) for phase in logic.phases
                ]
                phase = int(tc.trafficlight.getPhase(tls))
                ends_at = float(tc.trafficlight.getNextSwitch(tls))
                if not 0 <= phase < len(phases):
                    raise ValueError(f"phase {phase} of {len(phases)}")
            except Exception as exc:  # noqa: BLE001 - the links keep their state
                logger.warning(
                    "SUMO: link(s) %s of junction %s, which no CARLA light "
                    "switches, keep the state they have now: its own program "
                    "cannot be read (%s)",
                    shown,
                    tls,
                    exc,
                )
                continue
            out[tls] = (phases, phase, ends_at)
            running.append(f"{tls} ({shown})")
        if running:
            logger.info(
                "SUMO: the links no CARLA light switches run on SUMO's own "
                "program at %s",
                "; ".join(running),
            )
        return out

    def _match_permissive(self) -> dict[str, set[int]]:
        """The links CARLA's lights switch that some phase of SUMO's own
        program shows as a permissive green (``g``), by tls id.

        Read off SUMO's programs before anything sets a light's state: once
        :meth:`_signals_to_sumo` has, the state SUMO reports is the one it set.
        A link that is ``G`` in one phase and ``g`` in another (a protected,
        then permissive turn) counts as permissive: a CARLA Green does not say
        which of the two phases it is, and ``g`` only has the turn yield.
        """
        indices: dict[str, set[int]] = {}
        for tls, index in self._signals:
            indices.setdefault(tls, set()).add(index)
        out: dict[str, set[int]] = {}
        for tls, switched in indices.items():
            permissive = permissive_links(self._program_states(tls), switched)
            if permissive:
                out[tls] = permissive
        return out

    def _match_crossings(self) -> dict[str, list[tuple[int, list[int]]]]:
        """Each signalled pedestrian crossing, and the vehicle links it waits for.

        netconvert appends a crossing's link to its junction's program after
        the vehicle links (``pedestrian_crossings``), so the vehicle links keep
        the indices CARLA's lights are matched to and only the crossings' are
        left without a CARLA light: each takes its state from the vehicle links
        into or out of a road it crosses.
        """
        if self._network is None:
            return {}
        crossings = crossing_edges(self._network.net_file)
        if not crossings:
            return {}
        tc = self._traci
        out: dict[str, list[tuple[int, list[int]]]] = {}
        for tls in tc.trafficlight.getIDList():
            links = crossing_links(self._controlled_links(tls), crossings)
            if links:
                out[tls] = links
        if out:
            logger.info(
                "SUMO: %d signalled pedestrian crossing(s) follow CARLA's lights",
                sum(len(links) for links in out.values()),
            )
        return out

    def _match_bicycle_rides(self) -> dict[str, list[tuple[int, str, list[int]]]]:
        """Each signal link of a bicycle ride no CARLA light switches, and the
        vehicle links its state follows.

        With ``cycle_on_sidewalks``, roadgen puts a signalised junction's
        bicycle rides in its program: a bicycle comes off a sidewalk onto the
        road in a green of its own, ahead of the traffic, gets off the road
        with the traffic it leaves, and rides across a road while that road
        is held.  CARLA's lights switch the traffic, so each ride follows the
        vehicle links of the same movement instead:

        * onto the road, from a sidewalk: the vehicle links into the same edge
          from the approach whose lanes end nearest the sidewalk's;
        * off the road, onto a sidewalk: the vehicle links from the same lane;
        * across the road, sidewalk to sidewalk: clear of every vehicle link
          SUMO's own program never lets go together with it.

        Read off SUMO's programs before anything sets a light's state.
        """
        tc = self._traci
        out: dict[str, list[tuple[int, str, list[int]]]] = {}
        switched = set(self._signals)
        for tls in tc.trafficlight.getIDList():
            lanes = first_lanes(self._controlled_links(tls))
            kinds = {
                index: (self._lane_kind(i), self._lane_kind(o))
                for index, (i, o) in lanes.items()
            }
            vehicles = vehicle_links(kinds)
            rides: list[tuple[int, str, list[int]]] = []
            phases: Optional[list[str]] = None
            for index, kind in kinds.items():
                if (tls, index) in switched or "bicycle" not in kind:
                    continue
                in_lane, out_lane = lanes[index]
                if kind == ("bicycle", "road"):
                    rides.append(
                        (
                            index,
                            "with",
                            self._approach(in_lane, out_lane, lanes, vehicles),
                        )
                    )
                elif kind == ("road", "bicycle"):
                    same = [i for i in vehicles if lanes[i][0] == in_lane]
                    rides.append((index, "with", same))
                elif kind == ("bicycle", "bicycle"):
                    if phases is None:
                        phases = self._program_states(tls)
                    together = green_together(phases, index)
                    foes = [i for i in vehicles if i not in together]
                    rides.append((index, "clear", foes))
            rides = [ride for ride in rides if ride[2]]
            if rides:
                out[tls] = rides
        if out:
            logger.info(
                "SUMO: %d signalled bicycle ride(s) follow CARLA's lights",
                sum(len(rides) for rides in out.values()),
            )
        return out

    def _controlled_links(self, tls: str) -> list[list[tuple[str, str, str]]]:
        """*tls*'s controlled links as TraCI lists them, by link index: each
        index's (incoming lane, outgoing lane, via lane) connections."""
        return [
            [(in_lane, out_lane, via) for in_lane, out_lane, via in controlled]
            for controlled in self._traci.trafficlight.getControlledLinks(tls)
        ]

    def _lane_kind(self, lane_id: str) -> str:
        """``road`` for a lane a car may use, ``bicycle`` for one only a
        bicycle (and pedestrians) may, ``other`` for the rest -- a footway, a
        crossing, a walking area."""
        try:
            lane = self._net.getLane(lane_id)
        except Exception:  # noqa: BLE001 - a lane sumolib lacks
            return "other"
        if lane.getEdge().getFunction() not in ("", "internal"):
            return "other"
        if lane.allows("passenger"):
            return "road"
        return "bicycle" if lane.allows("bicycle") else "other"

    def _approach(
        self,
        in_lane: str,
        out_lane: str,
        lanes: dict[int, tuple[str, str]],
        vehicles: list[int],
    ) -> list[int]:
        """The vehicle links into *out_lane*'s edge from the approach whose
        lane ends nearest *in_lane*'s: the traffic a bicycle coming off that
        sidewalk joins."""
        to_edge = lane_edge(out_lane)
        into = [i for i in vehicles if lane_edge(lanes[i][1]) == to_edge]
        if not into:
            return []

        def end(lane_id: str) -> tuple[float, float]:
            point = self._net.getLane(lane_id).getShape()[-1]
            return float(point[0]), float(point[1])

        start = end(in_lane)
        nearest = min(into, key=lambda i: math.dist(start, end(lanes[i][0])))
        from_edge = lane_edge(lanes[nearest][0])
        return [i for i in into if lane_edge(lanes[i][0]) == from_edge]

    def _program_states(self, tls: str) -> list[str]:
        """The state of every phase of SUMO's own programs of *tls*."""
        return [
            phase.state
            for logic in self._traci.trafficlight.getAllProgramLogics(tls)
            for phase in logic.phases
        ]

    def _signals_to_carla(self) -> None:
        import typesafe_carla.carla as carla  # noqa: PLC0415

        tc = self._traci
        states: dict[str, str] = {}
        # Each light once, with the states of all its links, in the links'
        # order (not the order the lights were matched in) ...
        links: dict[int, tuple[Any, str]] = {}
        for (tls, index), lights in sorted(self._signals.items(), key=lambda i: i[0]):
            if tls not in states:
                states[tls] = tc.trafficlight.getRedYellowGreenState(tls)
            for light in lights:
                shown = links.get(id(light))
                seen = shown[1] if shown is not None else ""
                links[id(light)] = (light, seen + states[tls][index])
        # ... showing what they say together (carla_light_state: the last
        # regular one, a light switched several times having been set once
        # per link) ...
        wanted: dict[int, tuple[Any, Any]] = {}
        for key, (light, shown_states) in links.items():
            name = carla_light_state(shown_states)
            if name is not None:
                wanted[key] = (light, getattr(carla.TrafficLightState, name))
        # ... and only when it shows another: set_state() is an RPC, and the
        # state a light shows is read off the client's snapshot. A light a
        # scenario switched is still set back to SUMO's state -- by design,
        # but not silently (#3451).
        overridden: list[Any] = []
        for key, (light, state) in wanted.items():
            showing = int(light.get_state())
            if showing != int(state):
                if self._switched_elsewhere(key, showing):
                    overridden.append(light)
                light.set_state(state)
            self._light_states[key] = int(state)
        if overridden:
            self._warn_overridden(overridden)

    def _switched_elsewhere(self, key: int, shown: int) -> bool:
        """Whether the light *key* (its id()), showing *shown*, was switched by
        something else than this backend -- a scenario's action or signal
        controller -- and is first set back to SUMO's state now: it was held
        (frozen) when SUMO took it over, or it shows another state than it was
        last set to.  Asked only of a light about to be set: a held light SUMO
        showed the same state anyway is named when SUMO first changes it, one
        SUMO never changes never."""
        if key in self._overridden_lights:
            return False
        last = self._light_states.get(key)
        switched = key in self._held_lights or (last is not None and shown != last)
        if switched:
            self._overridden_lights.add(key)
        return switched

    def _warn_overridden(self, lights: list[Any]) -> None:
        """Say that *lights*, switched by the scenario, were set back to SUMO's
        states: once per light, as each is first set back."""
        names = sorted((_light_name(light) for light in lights), key=_name_order)
        shown = ", ".join(names[:10])
        if len(names) > 10:
            shown += f", ... ({len(names) - 10} more)"
        logger.warning(
            "traffic_light_authority=sumo: %d traffic light(s) switched by the "
            "scenario (a TrafficSignalAction or signal controller) were set back "
            "to SUMO's state, as they are every tick: %s.  A scenario that sets "
            "or judges traffic lights needs traffic_light_authority=carla (the "
            "default); only lights with no SUMO link keep the scenario's state",
            len(names),
            shown,
        )

    def _warm_up(self, world: Any) -> None:
        """Run SUMO alone for a while, holding the run's own vehicles still."""
        if self._context is None:
            return
        # The nearest whole number of ticks, as a policy's run-up counts its
        # own: truncated, 0.3 s of 0.05 s ticks (5.999...) ran 5.
        steps = int(
            round(self._config.warmup_s / max(self._context.fixed_delta_seconds, 1e-3))
        )
        if steps <= 0:
            return
        tc = self._traci
        # Only SUMO's own drivers are held: a published vehicle is pinned to its
        # CARLA pose by moveToXY already, and a speed forced on it here would
        # outlive the warm-up -- SUMO would report it standing still forever.
        for sumo_id in self._driven:
            tc.vehicle.setSpeed(sumo_id, 0.0)
        for _ in range(steps):
            self._push_external()
            self._push_walkers(world)
            # The queues SUMO builds while it warms up are the ones CARLA's lights
            # would have built.
            if self._config.traffic_light_authority == "carla":
                self._signals_to_sumo()
            self._step_sumo(world)
            if self._meso is not None:
                # Not the scenario's vehicles: they are held still for now.
                self._step_mesoscopic(world, entities=False)
        for sumo_id in self._driven:
            tc.vehicle.setSpeed(sumo_id, -1)  # back to SUMO's own speed
        self._sync_ambient(world)
        self._sync_persons(world)
        self._flush_commands()
        logger.info(
            "SUMO warmed up for %.0f s: %d ambient vehicle(s) on the road",
            self._config.warmup_s,
            len(self._ambient),
        )


def _light_name(light: Any) -> str:
    """A CARLA traffic light as a warning names it: by its OpenDRIVE signal id,
    else its actor id."""
    try:
        return f"OpenDRIVE signal {light.get_opendrive_id()}"
    except Exception:  # noqa: BLE001 - only a name for the log
        return f"actor {getattr(light, 'id', '?')}"


def _name_order(name: str) -> tuple[str, int, str]:
    """A :func:`_light_name` sort key: by kind, then by number (signal 9
    before signal 10), a non-numeric id last."""
    kind, _, ident = name.rpartition(" ")
    return (kind, int(ident) if ident.isdigit() else 1 << 62, ident)


def _carla_road_height(world: Any, x: float, y: float) -> Optional[float]:
    """The height of CARLA's driving lane nearest ``(x, y)``, m, or ``None``
    where CARLA has none (or the map cannot be asked).

    For a place the SUMO network gives no height for: asked at z = 0, the
    nearest lane is the one CARLA projects to, which on a stacked road may be
    either level -- still nearer than z = 0 on any road that is not at it.
    """
    import typesafe_carla.carla as carla  # noqa: PLC0415

    try:
        found = run_carla_map(world).get_waypoint(
            carla.Location(x, y, 0.0),
            project_to_road=True,
            lane_type=int(carla.LaneType.Driving),
        )
    except RuntimeError:
        return None
    if found is None:
        return None
    return float(found.transform.location.z)
