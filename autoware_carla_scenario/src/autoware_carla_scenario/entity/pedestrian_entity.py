"""Pedestrian entity for CARLA scenarios."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Sequence

import typesafe_carla.carla as carla

from ..carla_release import walker_max_speed_mps, walker_speed_scale
from ..entity_role import _refuse_ego_role_name
from ..pedestrian.posture import STANDING, get_posture
from ..perception_fault import move_perception_fault
from ..traffic.base import TrafficBackend, WalkedEntity
from ._deferred import Deferrable

if TYPE_CHECKING:
    from ..coordinate import CarlaWorldPose, GroundProjectionConfig, Lanelet2Pose
    from ..trajectory.model import ResolvedTrajectory
    from ._spawn import SpawnTransform

logger = logging.getLogger(__name__)

__all__ = [
    "ANY_ADULT",
    "ANY_CHILD",
    "ANY_WALKER",
    "PedestrianEntity",
    "PedestrianEntityConfig",
    "resolve_walker_type",
    "walker_blueprints",
]

#: :class:`PedestrianEntityConfig`'s ``walker_type`` naming no blueprint but
#: a walker of the server the run is on, chosen when it spawns
#: (:func:`resolve_walker_type`): any walker, ...
ANY_WALKER: str = "auto"
#: ... a child -- a ``walker.pedestrian.*`` blueprint whose ``age``
#: attribute is ``child`` (0049-0052 on CARLA 1.0) -- ...
ANY_CHILD: str = "auto:child"
#: ... or an adult (``age`` ``adult``).
ANY_ADULT: str = "auto:adult"

#: Metres the spawn point is raised before the walker is placed, tried in turn
#: until CARLA accepts one.  A pose taken off the map sits exactly on the
#: surface, and a walker spawned flush with it is rejected as colliding with
#: the ground; one at the roadside starts inside the kerb unless it is lifted
#: clear of it, by more than the ground needs.
_SPAWN_LIFTS_M = (0.3, 0.8, 1.3)

#: How fast a walker walks for the ``WalkerControl`` speed it is given depends
#: on the server (carla_release): CARLA 0.10 moves it at about 1/20.5 of that
#: speed, whatever the step length -- measured on 0.10.0: 2 -> 0.098 m/s, 20 ->
#: 0.98 m/s, 40 -> 1.95 m/s -- and no faster than 2 m/s; CARLA 1.0 at the speed
#: given (2 -> 2.0, 20 -> 20.0). Read each time (walker_speed_scale(),
#: walker_max_speed_mps()), off the client the process selected.

#: Metres between the poses of a walk :meth:`PedestrianEntity.route_to` lays out.
WALK_POINT_STEP_M: float = 1.5

#: How far ahead (m) along its path a walker is steered at (:func:`steer_walker`).
WALKER_LOOKAHEAD_M: float = 1.5

#: How near (m) the end of its walk a walker has arrived, as a
#: :class:`~autoware_carla_scenario.actions.RoutingAction` following a
#: trajectory takes it.  One on CARLA's walker controller has also arrived
#: once it is held at its last target (:func:`._walker_ai.at_walk_end`,
#: within :data:`._walker_ai.REACHED_M` of it).
WALK_ARRIVAL_M: float = 1.0

#: A pedestrian's walking speed along a route, in m/s, unless it is told one.
DEFAULT_WALKING_SPEED_MPS: float = 1.4


def walker_speed_command(speed_ms: float) -> float:
    """The ``WalkerControl`` speed that moves a walker at *speed_ms* on the server."""
    most = walker_max_speed_mps()
    if speed_ms > most:
        logger.warning(
            "CARLA walks a pedestrian at %.1f m/s at most; %.1f m/s asked for",
            most,
            speed_ms,
        )
    return speed_ms * walker_speed_scale()


def walker_held_speed(speed_mps: float) -> float:
    """*speed_mps*, held at the fastest the server walks a walker
    (:func:`~..carla_release.walker_max_speed_mps`: 2 m/s on CARLA 0.10,
    10 m/s on 1.0), and never negative: the speed a walker sent at it walks."""
    return min(max(speed_mps, 0.0), walker_max_speed_mps())


def walker_control_speed(speed_mps: float) -> float:
    """The ``WalkerControl`` speed for *speed_mps*, capped at what CARLA walks.

    Capped rather than left to warn: a walk re-sends it every tick.
    """
    return walker_speed_command(walker_held_speed(speed_mps))


def steer_walker(
    actor: "carla.Actor",
    location: "carla.Location",
    path: "ResolvedTrajectory",
    here: float,
    speed_mps: float,
) -> None:
    """One tick of walking *actor*, at *location*, along *path*: towards the
    point :data:`WALKER_LOOKAHEAD_M` past *here* (m along it), at *speed_mps*.

    What a :class:`~autoware_carla_scenario.actions.RoutingAction` in
    ``follow`` mode and a routed pedestrian (:meth:`PedestrianEntity.walk_on`)
    both send.
    """
    target = path.at_distance(here + WALKER_LOOKAHEAD_M)
    dx, dy = target.x - location.x, target.y - location.y
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        speed_mps, dx, dy, norm = 0.0, 1.0, 0.0, 1.0
    actor.apply_control(
        carla.WalkerControl(
            direction=carla.Vector3D(x=dx / norm, y=dy / norm, z=0.0),
            speed=walker_control_speed(speed_mps),
        )
    )


def _walk_by_ai(
    walker: "carla.Actor",
    path: "ResolvedTrajectory",
    here: float,
    speed: float,
    location: "carla.Location",
    cross_factor: Optional[float],
    turn_back: Optional[tuple[Optional[float], Optional[float], float]] = None,
) -> bool:
    """One tick of *walker* on CARLA's walker controller
    (:mod:`._walker_ai`); ``False`` on a map without a navigation mesh,
    while it is stepped over a road stretch, or while it is stepped toward a
    walk it stands off (:data:`._walker_ai._START_WAIT_TICKS`)."""
    from ._walker_ai import drive  # noqa: PLC0415

    try:
        return drive(walker, path, here, speed, location, cross_factor, turn_back)
    except AttributeError:
        return False  # a walker with no world to ask (a test double)


def _gives_way(
    walker: "carla.Actor",
    path: "ResolvedTrajectory",
    here: float,
    location: "carla.Location",
) -> bool:
    """Whether *walker*, stepped, stands this tick for a walker in its way
    (:func:`._walker_ai.give_way`)."""
    from ._walker_ai import give_way  # noqa: PLC0415

    try:
        return give_way(walker, path, here, location)
    except (AttributeError, RuntimeError):
        return False  # a walker with no world to ask (a test double)


def _killed_by_crowd(walker: "carla.Actor") -> bool:
    """Whether CARLA's crowd has taken *walker* for run over
    (:func:`._walker_ai.killed_by_crowd`)."""
    from ._walker_ai import killed_by_crowd  # noqa: PLC0415

    try:
        return killed_by_crowd(int(walker.id))
    except (AttributeError, RuntimeError):
        return False


def _held_at_walk_end(walker: "carla.Actor") -> bool:
    """Whether *walker*, on CARLA's walker controller, is held at its walk's
    last target: arrived (:func:`._walker_ai.at_walk_end`)."""
    from ._walker_ai import at_walk_end  # noqa: PLC0415

    try:
        return at_walk_end(int(walker.id))
    except (AttributeError, RuntimeError):
        return False


def _release_walker_ai(walker: "carla.Actor") -> None:
    """Stop and destroy *walker*'s controller, if it has one: one it walked
    on lets it take steps again (:func:`._walker_ai.own_steps`) -- starting
    set its physics and its collisions off, and stopping sets neither on."""
    from ._walker_ai import own_steps, release  # noqa: PLC0415

    try:
        stopped = release(int(walker.id))
    except (AttributeError, RuntimeError):
        return
    if stopped:
        own_steps(walker)


def _walker_age(blueprint: "carla.ActorBlueprint") -> str:
    """*blueprint*'s ``age`` attribute, lower case; empty when it has none."""
    if not blueprint.has_attribute("age"):
        return ""
    return blueprint.get_attribute("age").as_str().lower()


def walker_blueprints(world: "carla.World", age: str = "") -> list[str]:
    """The ids of *world*'s ``walker.pedestrian.*`` blueprints, sorted: of
    the ``age`` *age* (``child``, ``adult``), or every one for an empty
    *age*."""
    found: list[str] = []
    for blueprint in world.get_blueprint_library().filter("walker.pedestrian.*"):
        if age == "" or _walker_age(blueprint) == age:
            found.append(str(blueprint.id))
    return sorted(found)


def resolve_walker_type(world: "carla.World", walker_type: str) -> str:
    """The walker blueprint a pedestrian of *walker_type* is spawned as on
    *world*: *walker_type* itself when it names one; for :data:`ANY_WALKER`,
    :data:`ANY_CHILD` or :data:`ANY_ADULT` the first, by id, of the server's
    walkers of that age (:func:`walker_blueprints`) -- the same one every
    run on the same server, so a run is repeated as it was.

    Raises:
        ValueError: The server has no walker of the age asked for.
    """
    if walker_type == ANY_WALKER:
        age = ""
    elif walker_type == ANY_CHILD:
        age = "child"
    elif walker_type == ANY_ADULT:
        age = "adult"
    else:
        return walker_type
    found = walker_blueprints(world, age)
    if len(found) == 0:
        wanted = "walker.pedestrian.* blueprint"
        if age != "":
            wanted = f"walker.pedestrian.* blueprint with age {age!r}"
        raise ValueError(
            f"pedestrian walker_type {walker_type!r}: this CARLA server has no "
            f"{wanted}"
        )
    return found[0]


def find_walker_blueprint(
    blueprint_library: "carla.BlueprintLibrary", walker_type: str
) -> "carla.ActorBlueprint":
    """The blueprint *walker_type* names in *blueprint_library*.

    What :meth:`PedestrianEntity.spawn` spawns from, and what a hidden
    pedestrian looks up when it is declared
    (:meth:`~._deferred.Deferrable.defer`), so that one whose blueprint the
    server lacks is refused at setup, as a visible one is, not when its
    Spawn card fires (#4297).

    Raises:
        ValueError: If the library has no blueprint of that id.
    """
    try:
        return blueprint_library.find(walker_type)
    except (IndexError, RuntimeError) as exc:
        raise ValueError(
            f"pedestrian blueprint {walker_type!r} is not available in this "
            f"CARLA build"
        ) from exc


@dataclass
class PedestrianEntityConfig:
    """Configuration for spawning a pedestrian.

    Attributes:
        role_name: The role the pedestrian answers to, as CARLA's
            ``role_name`` string.  An :class:`EntityRole` is accepted and
            stored as its string (:meth:`__post_init__`).
        spawn_location: Where to place it, as a transform.
        walker_type: CARLA blueprint id; must be a ``walker.*``.  Or
            :data:`ANY_WALKER`, :data:`ANY_CHILD` or :data:`ANY_ADULT`: a
            walker of the server, of that age, chosen when it is spawned
            (:func:`resolve_walker_type`).
        posture: ``standing`` (default), its walking animation; or a posture
            of the bundled table
            (:func:`~autoware_carla_scenario.pedestrian.posture.posture_names`:
            ``lying_supine``, ``sitting``, ...), which a
            :class:`~autoware_carla_scenario.actions.hold_posture.HoldPostureAction`
            holds it in from when the scenario registers it
            (:meth:`~autoware_carla_scenario.BaseScenario.register_pedestrian`)
            to the end of the run.

    Raises:
        ValueError: For a role name the ego answers to, a *walker_type*
            that is none of those (:func:`_check_walker_type`), or a
            *posture* the table does not have.
    """

    role_name: str
    spawn_location: "SpawnTransform"
    walker_type: str = "walker.pedestrian.0015"
    posture: str = STANDING

    def __post_init__(self) -> None:
        # Stored as a string: CARLA's role_name is one, every reader converts
        # it to one anyway, and the static check (docs/typecheck.md) needs an
        # attribute of one type.
        self.role_name = str(self.role_name)
        # A pedestrian is never the ego: one named ``Ego``, ``ego`` or
        # ``hero`` would be read as it (#2046).
        _refuse_ego_role_name(self.role_name, "a pedestrian")
        _check_walker_type(self.walker_type)
        if self.posture != STANDING:
            get_posture(self.posture)


def _check_walker_type(walker_type: str) -> None:
    """Refuse a *walker_type* that is neither a ``walker.*`` blueprint id nor
    :data:`ANY_WALKER`, :data:`ANY_CHILD` or :data:`ANY_ADULT`.

    :meth:`PedestrianEntity.spawn` spawns whatever blueprint the name finds:
    a ``vehicle.*`` one (``scenario.walker_type=vehicle.tesla.model3``) put a
    car in the world as the pedestrian, which its walk then sent a
    ``WalkerControl`` -- a control a vehicle does not take.  The scenario
    document's validator refuses one for a pedestrian alike.

    Raises:
        ValueError: naming the walker type.
    """
    if walker_type in (ANY_WALKER, ANY_CHILD, ANY_ADULT):
        return
    if not str(walker_type).startswith("walker."):
        raise ValueError(
            f"pedestrian walker_type must be a walker.* blueprint, or "
            f"{ANY_WALKER!r}, {ANY_CHILD!r} or {ANY_ADULT!r}; got {walker_type!r}"
        )


class PedestrianEntity(WalkedEntity, Deferrable):
    """Manages the lifecycle of a pedestrian actor in CARLA.

    Deliberately **not** a :class:`~autoware_carla_scenario.traffic.driven.BackendDriven`
    entity: inheriting the vehicles' manoeuvres would offer ``change_lane`` on
    something that has no lane.  A pedestrian moves because an action tells
    it to, and stands still otherwise:

    * a :class:`~autoware_carla_scenario.actions.WalkStraightAction` walks it
      straight (:meth:`walk_straight`).  That walk goes to the run's traffic
      backend first
      (:meth:`~autoware_carla_scenario.traffic.base.TrafficBackend.walk_straight`):
      one that walks the scenario's pedestrians -- SUMO, with
      ``scenario_pedestrians=sumo`` -- takes it, and the walker follows that
      backend's pedestrian.  Otherwise the entity walks its walker itself;
    * a :class:`~autoware_carla_scenario.actions.RoutingAction` in ``driver``
      mode walks it along a route: a walk laid out on the walkable lanelets
      (:meth:`route_to`) or given whole (:meth:`walk_along`, a recorded walk),
      walked a tick at a time (:meth:`walk_on`);
    * a ``RoutingAction`` in ``follow`` or ``position`` mode moves it along
      the action's trajectory.

    A straight walk it walks itself is commanded with :class:`carla.WalkerControl`
    rather than through a ``controller.ai.walker``.  The AI controller exists
    to send a walker *to a destination*, which is a different scenario
    primitive: a routed walk (a ``RoutingAction`` in driver mode) uses it, to
    walk the walker along its route through CARLA's navigation
    (:mod:`~autoware_carla_scenario.entity._walker_ai`).  Using it to walk
    straight would mean inventing a destination far enough away to look like
    "straight", and the walker would then route around obstacles the scenario
    put there on purpose.
    """

    # Declared for the static check (docs/typecheck.md); to Python it is a
    # bare annotation.
    _config: PedestrianEntityConfig
    _walker: Optional["carla.Actor"]
    _traffic_backend: Optional[TrafficBackend]
    _walk: Optional["ResolvedTrajectory"]
    _walk_distance: float
    _walk_speed: float
    _walk_cross: Optional[float]
    _walk_turn_back: Optional[tuple[Optional[float], Optional[float], float]]

    def __init__(self, config: PedestrianEntityConfig) -> None:
        self._config = config
        self._walker: Optional["carla.Actor"] = None
        self._traffic_backend: Optional[TrafficBackend] = None
        self._walk = None
        self._walk_distance = 0.0
        self._walk_speed = DEFAULT_WALKING_SPEED_MPS
        self._walk_cross = None
        self._walk_turn_back = None

    def set_traffic_backend(self, backend: TrafficBackend) -> None:
        """Hand this pedestrian's walks to *backend*, the run's traffic backend
        (:meth:`~autoware_carla_scenario.scenario_base.BaseScenario.register_pedestrian`
        calls it)."""
        self._traffic_backend = backend

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def role_name(self) -> str:
        """Return the role name that identifies this entity."""
        return self._config.role_name

    @property
    def walker_type(self) -> str:
        """Return the CARLA blueprint id for this pedestrian (the one chosen,
        once spawned, for an ``auto`` one)."""
        return self._config.walker_type

    @property
    def posture(self) -> str:
        """The posture it holds: ``standing``, its animation, or one of the
        bundled table's (:attr:`PedestrianEntityConfig.posture`)."""
        return self._config.posture

    @property
    def actor(self) -> Optional["carla.Actor"]:
        """Return the underlying CARLA actor, or ``None`` if not spawned."""
        return self._walker

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _choose_blueprint(self, world: "carla.World") -> str:
        """The blueprint it will spawn as (:func:`resolve_walker_type`),
        refused now, as :meth:`spawn` would refuse it, if *world* has no
        blueprint of that id (#4297).

        Raises:
            ValueError: If the blueprint is not available, or the server has
                no walker of the ``auto`` kind asked for.
        """
        walker_type = resolve_walker_type(world, self._config.walker_type)
        find_walker_blueprint(world.get_blueprint_library(), walker_type)
        self._config.walker_type = walker_type
        return walker_type

    def enter_traffic(self, world: "carla.World") -> None:
        """Hand this pedestrian, declared but not spawned until now, to the
        run's traffic backend: adopted now that it has its walker
        (:meth:`~autoware_carla_scenario.traffic.base.TrafficBackend.adopt_pedestrian`),
        and told it is there
        (:meth:`~autoware_carla_scenario.traffic.base.TrafficBackend.entered`)."""
        backend = self._traffic_backend
        if backend is not None:
            backend.adopt_pedestrian(self)
            backend.entered(self, world)

    def spawn(self, world: "carla.World") -> "carla.Actor":
        """Spawn the pedestrian in the CARLA world.

        A walker this entity still holds is destroyed first, so a spawn called
        again does not leave it in the world.

        Raises:
            ValueError: If the blueprint is not available, or the server has
                no walker of the ``auto`` kind asked for.
            RuntimeError: If CARLA refused the spawn point.
        """
        # The handle is about to be replaced: the walker it holds would be
        # left behind, and destroy() would remove only the new one -- as the
        # vehicles' spawn() does (#2761, #2927).
        if self._walker is not None:
            self.destroy()
        # Chosen once, and kept: a walker brought back later is the same one.
        self._config.walker_type = resolve_walker_type(world, self._config.walker_type)
        blueprint = find_walker_blueprint(
            world.get_blueprint_library(), self._config.walker_type
        )

        # Not guarded on the attribute existing.  Every entity-based condition
        # -- existence, speed, distance, TTC, waypoint -- finds its actor by
        # `role_name`, so a walker spawned without one is live in the world and
        # invisible to the scenario: each of those conditions would read it as
        # absent and never evaluate.  A blueprint that cannot carry the name is
        # therefore unusable here, and saying so beats spawning a pedestrian
        # nothing can assert about.
        if not blueprint.has_attribute("role_name"):
            raise ValueError(
                f"pedestrian blueprint {self._config.walker_type!r} has no "
                f"role_name attribute, so no condition could find it; pick a "
                f"walker blueprint that has one"
            )
        blueprint.set_attribute("role_name", self._config.role_name)
        # A walker that another actor can push is a walker the scenario no
        # longer controls; every pedestrian here is scripted.
        if blueprint.has_attribute("is_invincible"):
            blueprint.set_attribute("is_invincible", "false")

        walker: Optional["carla.Actor"] = None
        for lift in _SPAWN_LIFTS_M:
            transform = self._lifted_transform(lift)
            walker = world.try_spawn_actor(blueprint, transform)
            if walker is not None:
                break
        if walker is None:
            raise RuntimeError(
                f"could not spawn pedestrian {self._config.role_name!r} at "
                f"{transform.location}"
            )
        self._walker = walker
        self._pending = False
        logger.info(
            "Spawned pedestrian '%s' (%s) at %s",
            self._config.role_name,
            self._config.walker_type,
            transform.location,
        )
        return walker

    def destroy(self) -> None:
        """Destroy the pedestrian actor and release resources (its walker
        controller, first)."""
        walker = self._walker
        if walker is not None:
            _release_walker_ai(walker)
            # Forgotten before the RPC: a destroy that raises (the server
            # gone) must not leave a dead handle for the next spawn() (#3119).
            self._walker = None
            walker.destroy()

    # ------------------------------------------------------------------
    # Motion
    # ------------------------------------------------------------------

    def walk_straight(self, speed_ms: float, yaw_deg: Optional[float] = None) -> None:
        """Walk forward at *speed_ms*, holding the current heading -- or along
        *yaw_deg*, when given.

        The run's traffic backend walks it when it walks the scenario's
        pedestrians (:meth:`~autoware_carla_scenario.traffic.base.TrafficBackend.walk_straight`);
        otherwise the walker is walked here.

        A speed above the fastest the server walks a walker
        (:func:`walker_held_speed`: 2 m/s on CARLA 0.10) is held at it, and
        said in a warning: the walker could not walk it.

        Args:
            speed_ms: Walking speed in metres per second.  Zero stops the
                walker where it stands.
            yaw_deg: The way to walk, as a CARLA yaw (degrees); ``None`` walks
                the way the walker faces.
        """
        if self._walker is None:
            logger.warning(
                "PedestrianEntity '%s': not spawned, cannot walk",
                self._config.role_name,
            )
            return
        held = walker_held_speed(speed_ms)
        if held < speed_ms:
            logger.warning(
                "PedestrianEntity '%s': CARLA walks a pedestrian at %.2f m/s at "
                "most; %.2f m/s asked for is held at %.2f m/s",
                self._config.role_name,
                held,
                speed_ms,
                held,
            )
        backend = self._traffic_backend
        if backend is not None:
            walked: WalkedEntity = self
            if backend.walk_straight(walked, held, yaw_deg=yaw_deg):
                return
        if yaw_deg is None:
            direction = self._walker.get_transform().get_forward_vector()
        else:
            yaw = math.radians(yaw_deg)
            direction = carla.Vector3D(x=math.cos(yaw), y=math.sin(yaw), z=0.0)
        self._walker.apply_control(
            carla.WalkerControl(direction=direction, speed=walker_speed_command(held))
        )

    def route_to(
        self,
        world: "carla.World",
        goal: "Lanelet2Pose",
        *,
        initial_pose: "Optional[CarlaWorldPose]" = None,
        ground_projection: "Optional[GroundProjectionConfig]" = None,
        waypoints: "Sequence[Lanelet2Pose]" = (),
        walking_speed: float = DEFAULT_WALKING_SPEED_MPS,
        cross_factor: Optional[float] = None,
    ) -> None:
        """Lay out a walk from where the walker is through *waypoints* to *goal*,
        which :meth:`walk_on` then walks a tick at a time; see
        ``docs/architecture.md``.  *ground_projection* is not used.
        *cross_factor* is the probability that CARLA's walker controller may
        take it across a road away from a crossing (``None``: CARLA's).

        Each leg is the shortest walk on the walkable lanelets
        (:class:`~autoware_carla_scenario.coordinate.walk_graph.WalkGraph`),
        which crosses a road at a crosswalk that only overlaps the walkways and
        walks a walkway either way, whatever its ``one_way`` tag.  A leg with no
        such walk -- a map with nothing joining them, or a waypoint off them --
        is straight, and says so in a warning.
        """
        from ..coordinate.map_manager import MapManager  # noqa: PLC0415
        from ..coordinate.poses import CarlaWorldPose  # noqa: PLC0415
        from ..coordinate.transform import to_carla_world  # noqa: PLC0415
        from ..coordinate.walk_graph import walk_graph  # noqa: PLC0415
        from ..trajectory.model import ResolvedTrajectory  # noqa: PLC0415

        self._walk = None
        # CARLA's walker controller keeps the targets of the walk it was
        # given (_walker_ai.drive builds them once a controller): released,
        # so the new walk gets a controller of its own.
        self._release_controller()
        actor = self._walker
        if actor is None:
            logger.warning(
                "PedestrianEntity '%s': not spawned, no walk to plan",
                self._config.role_name,
            )
            return
        walking: "carla.Actor" = actor
        start = initial_pose
        if start is None:
            start = CarlaWorldPose.from_carla_transform(walking.get_transform())
        here: CarlaWorldPose = start
        graph = walk_graph(MapManager.get_instance().lanelet_map)
        current = _on_walkable_lanelet(here)
        stops: list[Lanelet2Pose] = list(waypoints)
        stops.append(goal)
        poses: list[Lanelet2Pose] = []
        for stop in stops:
            walk: Optional[list[Lanelet2Pose]] = None
            if current is not None:
                walk_from: Lanelet2Pose = current
                walk = graph.walk(walk_from, stop, WALK_POINT_STEP_M)
            if walk is None:
                # The end pose alone: the walk goes straight there.
                logger.warning(
                    "PedestrianEntity '%s': no walk to lanelet %d on the walkable "
                    "lanelets, walks straight there",
                    self._config.role_name,
                    stop.lanelet_id,
                )
                poses.append(stop)
            else:
                found: list[Lanelet2Pose] = walk
                poses.extend(found)
            current = stop
        xs, ys, zs = [here.x], [here.y], [here.z]
        yaws: list[Optional[float]] = [None]
        for pose in poses:
            point = to_carla_world(pose)
            xs.append(point.x)
            ys.append(point.y)
            zs.append(point.z)
            yaws.append(None)
        self._walk = ResolvedTrajectory(xs, ys, zs, yaws)
        self._walk_distance = 0.0
        self._walk_speed = walking_speed
        self._walk_cross = cross_factor

    def walk_along(
        self,
        path: "ResolvedTrajectory",
        walking_speed: float,
        cross_factor: Optional[float] = None,
    ) -> None:
        """Walk *path* as it is, from its start, which :meth:`walk_on` then
        walks a tick at a time: the walk :meth:`route_to` would lay out, given
        whole (a recorded walk).  *cross_factor* as :meth:`route_to`'s."""
        # A new walk: the controller of the one before, if any, is released,
        # as in route_to.
        self._release_controller()
        self._walk = path
        self._walk_distance = 0.0
        self._walk_speed = walking_speed
        self._walk_cross = cross_factor

    def stop_walk(self) -> None:
        """Stop the walk :meth:`route_to` or :meth:`walk_along` laid out before
        it has arrived: the walk is forgotten, CARLA's walker controller
        stopped and destroyed, and the walker stands where it is -- what
        :meth:`walk_on` does on arrival.  For an action whose run ends early
        (overridden, or its ``until`` condition met).

        Safe to call with no walk, again, and once the walker is destroyed.
        """
        walked = self._walk is not None
        self._walk = None
        actor = self._walker
        if actor is None:
            return
        walker: "carla.Actor" = actor
        _release_walker_ai(walker)
        if not walked:
            return
        try:
            walker.apply_control(carla.WalkerControl(speed=0.0))
        except RuntimeError:
            pass  # the actor is gone from the world

    def _release_controller(self) -> None:
        """Stop and destroy the walker's controller, if it has one."""
        actor = self._walker
        if actor is not None:
            walker: "carla.Actor" = actor
            _release_walker_ai(walker)

    def set_turn_back(
        self,
        distance_m: Optional[float],
        ttc_s: Optional[float],
        within_m: float,
    ) -> None:
        """How the walks it is given wait at a kerb and turn back where they
        are stepped over a road stretch: a vehicle at most *distance_m* along
        the road or *ttc_s* from it is a threat, and one within *within_m* of
        the kerb turns it back (the thresholds and the test of
        :class:`~..actions.walk_straight.WalkStraightAction`); no threshold:
        neither, but the light at the kerb is still waited for."""
        if distance_m is None and ttc_s is None:
            self._walk_turn_back = None
        else:
            self._walk_turn_back = (distance_m, ttc_s, within_m)

    @property
    def walking(self) -> bool:
        """Whether a walk :meth:`route_to` laid out, or :meth:`walk_along`
        gave, is still being walked."""
        return self._walk is not None

    @property
    def walk_path(self) -> "Optional[ResolvedTrajectory]":
        """The walk :meth:`route_to` laid out, or :meth:`walk_along` gave,
        while it is being walked."""
        return self._walk

    def walk_on(self, speed_mps: Optional[float] = None) -> None:
        """Walk one tick along the walk :meth:`route_to` laid out, standing
        still once it has arrived: at *speed_mps*, or the walking speed
        :meth:`route_to` was given (``None``)."""
        walk = self._walk
        actor = self._walker
        if walk is None or actor is None:
            return
        path: "ResolvedTrajectory" = walk
        walker: "carla.Actor" = actor
        if _killed_by_crowd(walker):
            revived = self._revive(walker)
            if revived is None:
                return
            walker = revived
        location = walker.get_transform().location
        here = path.project(location.x, location.y, near=self._walk_distance)
        self._walk_distance = here
        if here >= path.length - WALK_ARRIVAL_M:
            self._walk = None
            _release_walker_ai(walker)
            walker.apply_control(carla.WalkerControl(speed=0.0))
            return
        speed = self._walk_speed
        if speed_mps is not None:
            speed = speed_mps
        if _walk_by_ai(
            walker, path, here, speed, location, self._walk_cross, self._walk_turn_back
        ):
            if _held_at_walk_end(walker):
                # Held at its last target, as near as its controller takes it
                # (short of WALK_ARRIVAL_M, or where a target on the road was
                # moved to): arrived.
                self._walk = None
                _release_walker_ai(walker)
                walker.apply_control(carla.WalkerControl(speed=0.0))
        else:
            # Stepped along the route (over a road stretch, toward a walk it
            # stands off, or on a map with no navigation mesh), giving way to
            # a walker in its way.
            if _gives_way(walker, path, here, location):
                speed = 0.0
            steer_walker(walker, location, path, here, speed)

    def _revive(self, walker: "carla.Actor") -> "Optional[carla.Actor]":
        """Put a new walker where *walker* stands, CARLA's crowd having taken
        it for run over with no contact (it would remove it in ten seconds):
        the same blueprint and role, so the scenario finds it as before; its
        walk goes on from there.  ``None`` if CARLA refuses the spot."""
        world = walker.get_world()
        transform = walker.get_transform()
        blueprint = world.get_blueprint_library().find(self._config.walker_type)
        blueprint.set_attribute("role_name", self._config.role_name)
        if blueprint.has_attribute("is_invincible"):
            blueprint.set_attribute("is_invincible", "false")
        old_id = int(walker.id)
        _release_walker_ai(walker)
        self._walker = None  # Forgotten even if the destroy raises (#3119).
        walker.destroy()
        revived: "Optional[carla.Actor]" = None
        for lift in (0.0,) + _SPAWN_LIFTS_M:
            spot = carla.Transform(
                carla.Location(
                    x=transform.location.x,
                    y=transform.location.y,
                    z=transform.location.z + lift,
                ),
                transform.rotation,
            )
            revived = world.try_spawn_actor(blueprint, spot)
            if revived is not None:
                break
        if revived is None:
            logger.warning(
                "pedestrian '%s': CARLA's crowd took walker %d for run over by a "
                "vehicle that did not touch it, and no new walker could be put "
                "where it stood",
                self._config.role_name,
                old_id,
            )
            self._walk = None
            return None
        self._walker = revived
        # A fault is kept by actor id: the new walker takes it over (#2737).
        move_perception_fault(old_id, int(revived.id))
        logger.warning(
            "pedestrian '%s': CARLA's crowd took walker %d for run over by a "
            "vehicle that did not touch it (it would remove it); walker %d "
            "goes on in its place",
            self._config.role_name,
            old_id,
            int(revived.id),
        )
        return revived

    def release_from_traffic(self, world: "carla.World") -> None:
        """Take this pedestrian back from the traffic backend that walks it,
        for an action that moves the walker itself
        (:meth:`~autoware_carla_scenario.traffic.base.TrafficBackend.release_pedestrian`)."""
        backend = self._traffic_backend
        # One declared but not spawned yet (pending) was never handed over.
        if backend is not None and not self.pending:
            walked: WalkedEntity = self
            backend.release_pedestrian(walked, world)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _lifted_transform(self, lift: float) -> "carla.Transform":
        """Return the spawn transform (the one :meth:`spawn_deferred` is
        spawning it at, while it does) raised *lift* metres."""
        late = self._late_at
        transform = self._config.spawn_location.value if late is None else late
        return carla.Transform(
            carla.Location(
                x=transform.location.x,
                y=transform.location.y,
                z=transform.location.z + lift,
            ),
            transform.rotation,
        )


def _on_walkable_lanelet(pose: "CarlaWorldPose") -> "Optional[Lanelet2Pose]":
    """*pose* on the nearest lanelet a pedestrian walks, or ``None`` far from any."""
    from ..route.geometry import MapFeatures  # noqa: PLC0415
    import lanelet2.core  # noqa: PLC0415
    import lanelet2.geometry  # noqa: PLC0415

    from ..coordinate.map_manager import MapManager  # noqa: PLC0415
    from ..coordinate.transform import (  # noqa: PLC0415
        _carla_to_lanelet2_frame,
        project_onto_lanelet,
    )

    mm = MapManager.get_instance()
    x, y, _heading = _carla_to_lanelet2_frame(pose)
    nearest = lanelet2.geometry.findNearest(
        mm.lanelet_map.laneletLayer, lanelet2.core.BasicPoint2d(x, y), 16
    )
    for _distance, lanelet in nearest:
        if MapFeatures.is_walkable(lanelet):
            on: Optional[Lanelet2Pose] = project_onto_lanelet(pose, int(lanelet.id))
            return on
    none: Optional[Lanelet2Pose] = None
    return none
