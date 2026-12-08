"""Egos whose driving stack reaches the scenario over the :class:`AutowareBridge`.

The bridge is the splatsim-consistent handshake of
:mod:`autoware_carla_scenario.autoware_bridge`: the scenario library hosts the
``AutowareBridge`` gRPC server and the stack's interface node dials it as a
client, pulls the mission (initial pose, goal, waypoints) and reports a single
readiness flag.  Nothing in that contract is particular to Autoware -- it is how
any stack that plans from a mission and needs time to come up is told where to
go and waited for -- so it lives here, in :class:`BridgeHandshake`, which any
ego can hold.  :class:`BridgedEgoEntity` is the ego that is nothing but that
handshake -- the stack drives -- and
:class:`~autoware_carla_scenario.entity.autoware_entity.AutowareEgoEntity` is the
Autoware stack on top of it; an ego the framework drives itself, such as
:class:`~autoware_carla_scenario.entity.carla_driver_entity.CarlaDriverEntity`,
holds one alongside its own loop.  It is held rather than inherited because the
static check takes single inheritance only (docs/typecheck.md).

What the handshake does around the bridge:

* resolves the mission (:meth:`BridgeHandshake.route_to`,
  :meth:`BridgeHandshake.set_mission`) into the stack's ``map`` frame and moves
  it to the stack's ``base_link``;
* hands it over and polls readiness each tick (:attr:`BridgeHandshake.ready`),
  which the ego holding it reports as not yet initialized, so the runner holds
  the scenario clock until the stack is driving;
* once the stack is driving, watches that it keeps asking for the mission
  (``liveness_timeout_s``), so a stack that died mid-run ends the run rather
  than leaving the ego on the last control it was given;
* hands a mission set once the stack has one -- a re-route part-way through the
  run -- over as one (:meth:`~autoware_carla_scenario.autoware_bridge.base.AutowareBridge.reroute`),
  keeping the initial pose the stack localized at;
* given a :class:`~autoware_carla_scenario.autoware_stack.AutowareLauncher`,
  starts a fresh stack for its scenario once the mission is being served and
  removes it when the scenario ends.

Tick ownership: the scenario framework remains the tick master; the interface
node runs as a non-ticking, asynchronous I/O bridge.
"""

from __future__ import annotations

import logging
import math
import time
from typing import TYPE_CHECKING, Optional, Sequence

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

    from ..autoware_bridge.base import AutowareBridge
    from ..autoware_stack.launcher import AutowareLauncher
    from ..coordinate import GroundProjectionConfig, Lanelet2Pose

from ..autoware_bridge.base import (
    AutowareBridgeConfig,
    BridgePose,
    LocalizationReport,
    Vector3,
)
from ..constants import EGO_ROLE_NAME
from ..coordinate.poses import CarlaWorldPose
from ..coordinate.map_manager import MapManager
from ..coordinate.transform import map_xy_to_carla, to_map_frame
from ..ego_base_link import clear_ego_base_link, set_ego_base_link
from ..ego_localization import (
    LocalizationEstimate,
    clear_ego_localization,
    publish_ego_localization,
)
from ..utils.turn_indicator import show_autoware_command
from .externally_driven import ExternallyDrivenEgo

logger = logging.getLogger(__name__)

__all__ = ["BridgeHandshake", "BridgedEgoEntity"]

#: How far, horizontally, the ego may be from where the scenario expected it
#: before that disagreement is worth a warning.  Snapping a spawn onto the road
#: surface moves it by centimetres; a spawn_point that does not match moves it
#: by metres.
_INITIAL_POSE_TOLERANCE_M: float = 1.0

#: How far, horizontally, an ego the framework spawned may be from the
#: scenario's pose before localization takes the actor's own position instead,
#: and says so.  A spawn retry shifts the ego across its lane by
#: ``spawn_retry_t_step`` metres at a time (0.1 m by default); anything below
#: this is float noise or the actor settling.
_INITIAL_POSE_SHIFT_EPSILON_M: float = 0.01


class BridgeHandshake:
    """The mission and readiness handshake with a stack, over the bridge.

    Held by the ego entity whose stack it talks to, which spawns the actor and
    hands it over in :meth:`start`.  Nothing here ends a run itself: a stack that
    fails is reported by :meth:`poll` for the ego to end it.

    Args:
        config: Bridge connection settings.  ``None`` uses
            :class:`~autoware_carla_scenario.autoware_bridge.base.AutowareBridgeConfig`
            defaults.
        bridge: The bridge to the interface node.
        stack_name: The stack, as messages name it ("the Autoware stack").
        initial_pose: Map-frame pose the stack initializes localization at.
            ``None`` takes it from the ego when the scenario starts.
        goal_pose: Map-frame goal pose the stack plans the route to.  Required
            before :meth:`start`.
        launcher: Starts the stack when the scenario starts and stops it when
            it ends.  ``None`` leaves the stack to whoever started it.
        episode_name: The scenario's name, for the launcher's logs.

    Raises:
        ValueError: When *launcher* runs the ``scenario_bridge`` node with a
            ``route_watch_period_s`` and ``mission_poll_timeout_s`` (its
            ``bridge_parameters``, or the node's defaults) that the config's
            ``liveness_timeout_s`` is not comfortably above, so it would end
            a healthy run
            (:func:`~autoware_carla_scenario.autoware_stack.bridge_node.liveness_timeout_problem`).
    """

    _config: AutowareBridgeConfig
    _bridge: AutowareBridge
    _stack_name: str
    _launcher: Optional[AutowareLauncher]
    _episode_name: str
    _stack_running: bool
    _boot_started: Optional[float]
    _initial_pose: Optional[BridgePose]
    _goal_pose: Optional[BridgePose]
    _waypoint_poses: list[BridgePose]
    _configured: bool
    _ready: bool
    _failed: bool
    _ready_ticks: int
    _ready_at: float
    _liveness_armed: bool
    _mission_taken_logged: bool
    _base_link_offset_m: float

    def __init__(
        self,
        config: Optional["AutowareBridgeConfig"],
        bridge: "AutowareBridge",
        stack_name: str,
        initial_pose: Optional["BridgePose"] = None,
        goal_pose: Optional["BridgePose"] = None,
        launcher: Optional["AutowareLauncher"] = None,
        episode_name: str = "",
    ) -> None:
        self._config = config or AutowareBridgeConfig()
        self._bridge = bridge
        self._stack_name = stack_name
        self._launcher = launcher
        self._episode_name = episode_name
        self._stack_running: bool = False
        self._boot_started: Optional[float] = None
        self._initial_pose = initial_pose
        self._goal_pose = goal_pose
        self._waypoint_poses = []
        self._configured: bool = False
        self._ready: bool = False
        self._failed: bool = False
        self._ready_ticks: int = 0
        #: time.monotonic() when the stack turned ready.
        self._ready_at: float = 0.0
        #: Whether the stack asked for the mission after it turned ready, which
        #: is what says it keeps asking and its silence can be watched.
        self._liveness_armed: bool = False
        #: Whether the booting stack's first ask for the mission was logged.
        self._mission_taken_logged: bool = False
        self._base_link_offset_m: float = 0.0
        if TYPE_CHECKING:
            # The node's parameters are a `Mapping[str, Any]`, which Codon
            # cannot express (typecheck/library.py: UNCALLED).
            pass
        elif launcher is not None:
            from ..autoware_stack.bridge_node import (  # noqa: PLC0415 - wanted only with a launcher
                launcher_bridge_parameters,
                liveness_timeout_problem,
            )

            problem = liveness_timeout_problem(
                self._config.liveness_timeout_s, launcher_bridge_parameters(launcher)
            )
            if problem is not None:
                raise ValueError(problem)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def config(self) -> "AutowareBridgeConfig":
        """Return the bridge connection settings."""
        return self._config

    @property
    def bridge(self) -> "AutowareBridge":
        """Return the bridge used to communicate with the interface node."""
        return self._bridge

    @property
    def base_link_offset_m(self) -> float:
        """Metres along the ego from its actor's origin to the stack's
        ``base_link``, as :meth:`start` took it (0.0 before it has)."""
        return self._base_link_offset_m

    @property
    def launcher(self) -> Optional["AutowareLauncher"]:
        """The launcher that starts the stack for this scenario, if any."""
        return self._launcher

    @property
    def ready(self) -> bool:
        """``True`` once the stack is ready (initialized, routed, engaged, driving)."""
        return self._ready

    # ------------------------------------------------------------------
    # Mission
    # ------------------------------------------------------------------

    def set_mission(
        self,
        initial_pose: Optional["BridgePose"],
        goal_pose: "BridgePose",
        waypoints: Sequence["BridgePose"] = (),
    ) -> None:
        """Set the mission before :meth:`start` hands it over, or re-route after.

        ``ScenarioRunner`` calls ``BaseScenario.create_ego()`` *before*
        ``setup()``, so a scenario whose goal comes from the live map -- snapped
        onto the road surface, say -- cannot pass it to the constructor.  It
        builds the entity first and calls this from ``setup()``.

        The goal is what a scenario knows then.  The initial pose is not: the
        ego actor appears after ``setup()``, so ``None`` here means "wherever
        the ego turns out to be", read off the actor when the scenario starts.
        Passing one anyway states where the ego is *expected* to be, and a
        disagreement is reported rather than silently localized away; an ego
        the framework spawned is localized where it actually stands, at the
        given pose's height (:meth:`_resolve_initial_pose`).

        The built-in scenarios reach this through
        :class:`~autoware_carla_scenario.actions.routing.RoutingAction`, which
        ``_setup_ego_spawn()`` registers as an init action from the snapped
        spawn and the scenario's ``goal_pose``; calling this directly is for a
        scenario that derives its mission some other way.

        Once :meth:`start` has handed a mission over, this is a re-route: the
        goal and waypoints go to the stack at once
        (:meth:`~autoware_carla_scenario.autoware_bridge.base.AutowareBridge.reroute`),
        moved to ``base_link`` as the first ones were, and *initial_pose* is not
        used -- localization is already running.  A re-route is this run's
        only: the mission set before :meth:`start` is kept, and a retried
        scenario hands the stack that again, not the goal it was re-routed to
        (#2275).

        Args:
            initial_pose: Map-frame pose the stack initializes localization at,
                or ``None`` to take it from the ego actor.  Ignored on a
                re-route.
            goal_pose: Map-frame goal pose the stack plans the route to.
            waypoints: Map-frame poses the route must pass through, in order.

        Raises:
            NotImplementedError: On a re-route, from a bridge that cannot
                re-route.
        """
        if self._configured:
            self._reroute(goal_pose, list(waypoints))
            return
        self._initial_pose = initial_pose
        self._goal_pose = goal_pose
        self._waypoint_poses = list(waypoints)

    def route_to(
        self,
        world: "carla.World",
        goal: "Lanelet2Pose",
        initial_pose: Optional["CarlaWorldPose"] = None,
        ground_projection: Optional["GroundProjectionConfig"] = None,
        waypoints: Sequence["Lanelet2Pose"] = (),
    ) -> None:
        """Send the stack to *goal*: snap it, put it in the map frame, hand it over.

        The whole of "how a destination is delivered to this stack" lives here
        rather than in the action that asks for it.  The goal arrives as a
        Lanelet2 pose -- what a scenario author writes -- and the stack needs a
        6-DoF pose in its own ``map`` frame, resolved against the road surface
        the vehicle will actually drive on, so both steps happen here where the
        stack's requirements are known.

        Before the run starts this is the mission :meth:`start` hands over;
        after it, it is a re-route, handed to the stack at once (see
        :meth:`set_mission`), and the initial pose is left alone because
        localization is already running.

        Args:
            world: The CARLA world, used to snap the goal onto the road.
            goal: Lanelet2 pose to route to.
            initial_pose: CARLA world pose to initialize localization at.
                ``None`` leaves it to :meth:`_resolve_initial_pose`, which
                reads the actor.
            ground_projection: Settings used to snap the goal to the road
                surface.  Defaults to :class:`GroundProjectionConfig`.
            waypoints: Lanelet2 poses the route must pass through, in order.
                Snapped exactly as the goal is, and for the same reason: they are
                what the scenario author wrote, and the stack needs map-frame
                poses on the road it will actually drive.
        """
        from ..coordinate import (  # noqa: PLC0415
            GroundProjectionConfig,
            snap_to_carla_road,
        )

        # The goal is snapped as the Lanelet2 pose it was written as, not as its
        # OpenDRIVE projection: the Lanelet2 map is the one Autoware plans on, so
        # the goal's position and heading follow it (see snap_to_carla_road),
        # and the goal needs no OpenDRIVE metadata. The OpenDRIVE snap used to
        # take its position and yaw from the CARLA lane centre instead (#2221):
        # on a left-hand-traffic map converted from Lanelet2, whose reference
        # line runs the other way, such a goal faced back down its lane, and
        # Autoware's mission planner answered "Goal is not valid!" (~180
        # degrees against its 45 degree threshold) -- every route request came
        # back "The planned route is empty" and the scenario never became ready.
        projection = ground_projection or GroundProjectionConfig()

        def _snap(pose: "Lanelet2Pose", what: str) -> "CarlaWorldPose":
            snapped = snap_to_carla_road(pose, world, ground_projection=projection)
            logger.info(
                "%s lanelet %d s=%.1f -> CARLA (%.1f, %.1f, %.1f) yaw=%.1f",
                what,
                pose.lanelet_id,
                pose.s,
                snapped.x,
                snapped.y,
                snapped.z,
                snapped.yaw,
            )
            return snapped

        snapped_waypoints = [_snap(pose, "Routing via") for pose in waypoints]
        snapped_goal = _snap(goal, "Routing to")
        # An if statement, not a conditional expression: Codon narrows no
        # Optional, and unwraps one assigned to an annotated local.
        initial: Optional["BridgePose"] = None
        if initial_pose is not None:
            known: CarlaWorldPose = initial_pose
            initial = to_map_frame(known)
        self.set_mission(
            initial,
            to_map_frame(snapped_goal),
            [to_map_frame(pose) for pose in snapped_waypoints],
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(
        self, actor: "carla.Actor", owner: str, spawned_by_framework: bool = True
    ) -> None:
        """Hand the stack the mission for the ego *actor*; readiness is polled.

        Where the ego actually is is checked against where the scenario said it
        would be, and a scenario that hands over no initial pose gets the
        actor's.  A retried scenario starts again from nothing: no readiness the
        attempt before reached carries over.

        Args:
            actor: The ego, already spawned where the run starts.
            owner: The entity's class name, for its messages.
            spawned_by_framework: Whether the framework spawned *actor* (the
                default) rather than attaching to one something else spawned
                (:attr:`~autoware_carla_scenario.entity.ego.EgoVehicle.attaches_to_existing_actor`).
                An ego the framework spawned is localized at its own position
                and heading, which a spawn retry may have moved off the
                scenario's pose (:meth:`_resolve_initial_pose`).

        Raises:
            ValueError: If the goal pose is missing.
        """
        # The role name the actor really has: ``ego`` for CARLA's native
        # Autoware interface, ``Ego`` otherwise.
        attributes = actor.attributes
        role_name = str(EGO_ROLE_NAME)
        if "role_name" in attributes:
            role_name = str(attributes["role_name"])
        logger.info(
            "The %s stack is to attach to the ego: id=%d role_name=%s",
            self._stack_name,
            actor.id,
            role_name,
        )
        self._configured = False
        self._ready = False
        self._failed = False
        self._ready_ticks = 0
        self._ready_at = 0.0
        self._liveness_armed = False
        self._mission_taken_logged = False
        self._stack_running = False
        self._boot_started = None
        if self._goal_pose is None:
            raise ValueError(
                f"{owner} has no goal: the {self._stack_name} stack "
                "needs one to plan a route. A scenario that calls "
                "BaseScenario._setup_ego_spawn() gets it from its goal_pose "
                "(ego.goal_lanelet_id in the config); one that does not must call "
                "set_mission() from its setup(), where poses snapped onto the "
                "live map exist, or pass it to the constructor."
            )
        # The scenario's poses are where the *actor* is or is to be -- its origin,
        # the vehicle's centre -- while the stack localizes and plans for
        # ``base_link``, the rear axle.  Handed over unmoved, localization starts
        # half a wheelbase ahead of where the sensors say the car is, and NDT,
        # with little but a flat road to align against while standing still,
        # settles metres off: the ego then steers for the lane it thinks it has
        # left.  The goal moves with it, so the actor still stops at the goal.
        offset = self._base_link_offset(actor)
        self._base_link_offset_m = offset
        initial_pose = self._resolve_initial_pose(
            actor, spawned_by_framework
        ).moved_forward(offset)
        goal_pose = self._goal_pose.moved_forward(offset)
        waypoint_poses = [pose.moved_forward(offset) for pose in self._waypoint_poses]
        logger.info(
            "The %s stack's base_link is %.3f m along the ego from its origin; "
            "initial pose (%.2f, %.2f), goal (%.2f, %.2f) in the map frame",
            self._stack_name,
            offset,
            initial_pose.position.x,
            initial_pose.position.y,
            goal_pose.position.x,
            goal_pose.position.y,
        )
        # The transport is brought up here rather than at construction: a batch
        # of scenarios is built before the first one runs, and two bridges
        # cannot hold the same address at once.
        self._bridge.start()
        # Waypoints only when there are some, so a bridge implementing the
        # two-argument configure() it was written against keeps working for
        # every mission that names none.
        # Codon calls configure(), which bridges override, through a dispatch
        # thunk, which fills in no default and does not wrap a list in the
        # Optional it takes (docs/typecheck.md): the check passes an Optional.
        if waypoint_poses:
            waypoints: Optional[list["BridgePose"]] = waypoint_poses
            self._bridge.configure(initial_pose, goal_pose, waypoints)
        elif TYPE_CHECKING:
            no_waypoints: Optional[list["BridgePose"]] = None
            self._bridge.configure(initial_pose, goal_pose, no_waypoints)
        else:
            self._bridge.configure(initial_pose, goal_pose)
        self._configured = True
        if self._launcher is not None:
            self._start_stack()

    def _reroute(self, goal: "BridgePose", waypoints: list["BridgePose"]) -> None:
        """Hand the stack a new *goal* and *waypoints*, moved to ``base_link``
        by the offset :meth:`start` took.

        Neither is stored: the mission :meth:`start` hands over stays the one
        set before it, so a retried scenario starts from that again.
        """
        offset = self._base_link_offset_m
        goal_pose = goal.moved_forward(offset)
        # An Optional, as configure()'s is, for Codon's dispatch thunk (see start()).
        moved: Optional[list["BridgePose"]] = [
            pose.moved_forward(offset) for pose in waypoints
        ]
        logger.info(
            "Re-routing the %s stack to (%.2f, %.2f) in the map frame through "
            "%d waypoint(s)",
            self._stack_name,
            goal_pose.position.x,
            goal_pose.position.y,
            len(waypoints),
        )
        self._bridge.reroute(goal_pose, moved)

    def _start_stack(self) -> None:
        """Start this scenario's stack, now that the mission is being served.

        After the ego exists, so the interface node finds the actor it is to
        attach to, and after :meth:`configure`, so the first ``GetMission`` the
        stack sends is answered with the mission.
        """
        assert self._launcher is not None  # noqa: S101 - checked by the caller
        address = self._bridge.client_address or self._config.address
        episode = self._launcher.start(
            name=self._episode_name or "scenario", bridge_address=address
        )
        self._stack_running = True
        self._boot_started = time.monotonic()
        logger.info(
            "Started %s stack #%d for %s; it is to dial the bridge at %s",
            self._stack_name,
            episode.index,
            episode.name,
            address,
        )

    def _base_link_offset(self, actor: "carla.Actor") -> float:
        """Metres along the ego from the actor's origin to the stack's ``base_link``."""
        from ..driver.observation import rear_axle_offset  # noqa: PLC0415

        return rear_axle_offset(actor, self._config.base_link_offset_m)

    def _resolve_initial_pose(
        self, actor: "carla.Actor", spawned_by_framework: bool = True
    ) -> "BridgePose":
        """Return the pose to initialize localization at, checked against the ego.

        The scenario's height wins when it has a pose: it is a spawn snapped
        onto the road surface, the height ``base_link`` is at, while the actor's
        transform is the actor's own origin -- a metre and a half above the road
        on some vehicles.  Both are the vehicle's centre along its length; the
        caller moves the result back to the rear axle.  The comparison is
        horizontal for the same reason: the heights are measured from different
        places and would disagree on every run.

        Where the ego stands horizontally depends on who spawned it.  An ego the
        framework spawned (*spawned_by_framework*) stands where the spawn put
        it, which a spawn retry moves across its lane by up to
        ``spawn_retry_t_step * spawn_retry_max_count`` metres
        (:func:`~autoware_carla_scenario.entity._spawn.spawn_vehicle_actor`):
        once that is more than :data:`_INITIAL_POSE_SHIFT_EPSILON_M`, the stack
        is given the actor's position and heading at the scenario's height, and
        the shift is logged -- localization started off the real actor is a
        localization error nobody can place.  An ego something else spawned
        (an interface node's ``spawn_point``) keeps the scenario's pose, which
        is the one its goal and conditions were written against, and a
        disagreement of more than :data:`_INITIAL_POSE_TOLERANCE_M` is warned
        about.
        """
        actual = to_map_frame(
            CarlaWorldPose.from_carla_transform(actor.get_transform())
        )
        # An annotated local unwraps the Optional for Codon, which narrows none.
        if self._initial_pose is None:
            logger.info(
                "No initial pose was set; localizing at the ego's own pose "
                "(%.2f, %.2f). The %s stack fits the height to the map.",
                actual.position.x,
                actual.position.y,
                self._stack_name,
            )
            return actual
        expected: BridgePose = self._initial_pose
        # math.hypot of the differences, which is math.dist's own computation:
        # Codon's math has no dist().
        offset = math.hypot(
            expected.position.x - actual.position.x,
            expected.position.y - actual.position.y,
        )
        if spawned_by_framework:
            if offset <= _INITIAL_POSE_SHIFT_EPSILON_M:
                return expected
            if offset > _INITIAL_POSE_TOLERANCE_M:
                logger.warning(
                    "The ego is %.2f m from where the scenario expected it "
                    "(%.2f, %.2f) -- it was spawned at (%.2f, %.2f). The %s "
                    "stack is localized at the ego's own position and heading, "
                    "at the scenario's height; the scenario's goal and "
                    "conditions were written against the pose it expected.",
                    offset,
                    expected.position.x,
                    expected.position.y,
                    actual.position.x,
                    actual.position.y,
                    self._stack_name,
                )
            else:
                logger.info(
                    "The ego was spawned %.2f m from where the scenario "
                    "expected it (%.2f, %.2f), at (%.2f, %.2f) -- a spawn retry "
                    "moved it; the %s stack is localized at the ego's own "
                    "position and heading, at the scenario's height.",
                    offset,
                    expected.position.x,
                    expected.position.y,
                    actual.position.x,
                    actual.position.y,
                    self._stack_name,
                )
            return BridgePose(
                Vector3(actual.position.x, actual.position.y, expected.position.z),
                actual.rotation,
            )
        if offset > _INITIAL_POSE_TOLERANCE_M:
            logger.warning(
                "The ego is %.2f m from where the scenario expected it "
                "(%.2f, %.2f) -- it is at (%.2f, %.2f). The interface node's "
                "spawn_point and the scenario's spawn disagree; localization is "
                "initialized at the scenario's pose, which is the one its goal "
                "and conditions were written against.",
                offset,
                expected.position.x,
                expected.position.y,
                actual.position.x,
                actual.position.y,
            )
        return expected

    def poll(self) -> Optional[str]:
        """Poll the stack's readiness, once a tick until it is ready.

        The stack only makes progress while simulation time advances, so
        readiness is awaited here rather than blocking in :meth:`start`.  A
        launched stack that has not reached the bridge yet -- its interface
        node has not reported its readiness, which the ``scenario_bridge``
        node first does, not ready, once localization is INITIALIZED (or,
        when it does not initialize localization, once the mission planner is
        up) -- is waited for in wall-clock time, under ``boot_timeout_s``,
        with each tick paced to about real time.  So is the time between the
        node taking the mission and localizing, which on an NDT stack is the
        pointcloud map loading: ``ready_timeout_ticks`` counts only routing
        and engaging.  Once ready this watches the
        launched stack and that the stack keeps asking for the mission
        (:meth:`_check_liveness`).

        Returns:
            Why the run is to end -- the stack exited, did not reach the bridge
            in time, was not ready within ``ready_timeout_ticks``, or stopped
            asking for the mission once ready -- the first time that happens;
            otherwise ``None``.
        """
        if self._failed or not self._configured:
            return None
        if self._stack_running:
            assert self._launcher is not None  # noqa: S101 - set when it started
            code = self._launcher.poll()
            if code is not None:
                self._stack_running = False
                return self._fail(
                    f"The {self._stack_name} stack exited with code {code}"
                )
        if self._ready:
            return self._check_liveness()
        if self._stack_running and not self._bridge.client_connected:
            assert self._boot_started is not None  # noqa: S101 - set when it started
            booting_s = time.monotonic() - self._boot_started
            has_mission = self._bridge.seconds_since_mission_poll() is not None
            if booting_s > self._config.boot_timeout_s:
                if has_mission:
                    return self._fail(
                        f"The {self._stack_name} stack took the mission but did "
                        "not report in (localized, ready to be routed) within "
                        f"{self._config.boot_timeout_s:.0f} s of being started"
                    )
                return self._fail(
                    f"The {self._stack_name} stack did not reach the bridge within "
                    f"{self._config.boot_timeout_s:.0f} s of being started"
                )
            if has_mission and not self._mission_taken_logged:
                self._mission_taken_logged = True
                logger.info(
                    "The %s stack took the mission after %.1f s; waiting, still "
                    "at about real time, for it to localize",
                    self._stack_name,
                    booting_s,
                )
            if self._config.boot_tick_period_s > 0:
                time.sleep(self._config.boot_tick_period_s)
            return None
        if self._bridge.is_ready():
            self._ready = True
            self._ready_at = time.monotonic()
            logger.info("The %s stack is ready; scenario may proceed", self._stack_name)
            return None
        self._ready_ticks += 1
        if self._ready_ticks >= self._config.ready_timeout_ticks:
            return self._fail(
                f"The {self._stack_name} stack not ready after {self._ready_ticks} ticks"
            )
        return None

    def _check_liveness(self) -> Optional[str]:
        """Why the run is to end, once a ready stack has stopped asking for the mission.

        The ``scenario_bridge`` node keeps asking every
        ``route_watch_period_s`` while the AD API is up.  Silence for longer
        than ``liveness_timeout_s`` means the node, or the AD API behind it,
        is gone -- while CARLA keeps applying the last control the stack gave
        the ego.  Only watched once the stack has asked after it turned ready:
        a node that stops asking then (``route_watch_period_s`` of 0 or less)
        is not dead, and a bridge that cannot tell
        (:meth:`~autoware_carla_scenario.autoware_bridge.base.AutowareBridge.seconds_since_mission_poll`
        is ``None``) is not watched at all.
        """
        timeout = self._config.liveness_timeout_s
        if timeout <= 0.0:
            return None
        age = self._bridge.seconds_since_mission_poll()
        if age is None:
            return None
        # An annotated local: Codon unwraps the Optional there.
        silent_s: float = age
        if not self._liveness_armed:
            if time.monotonic() - silent_s <= self._ready_at:
                return None
            self._liveness_armed = True
            logger.info(
                "The %s stack keeps asking for the mission once ready; the run "
                "ends if it stops for %.1f s",
                self._stack_name,
                timeout,
            )
        if silent_s <= timeout:
            return None
        return self._fail(
            f"The {self._stack_name} stack stopped answering the bridge: it has "
            f"not asked for the mission in {silent_s:.1f} s "
            f"(liveness_timeout_s={timeout:.1f}), so its scenario_bridge node "
            "or the AD API behind it is gone"
        )

    def _fail(self, reason: str) -> str:
        """Stop polling, and say why."""
        self._failed = True
        return reason

    def close(self, owner: str) -> None:
        """Stop this scenario's stack, then close the bridge.  Never raises.

        Args:
            owner: The entity's class name, for its messages.
        """
        if self._launcher is not None:
            try:
                self._launcher.stop()
            except Exception:  # noqa: BLE001 - teardown must not raise
                logger.warning(
                    "%s: stopping the %s stack failed",
                    owner,
                    self._stack_name,
                    exc_info=True,
                )
            self._stack_running = False
        # A mission set from here on is the next run's, not a re-route of this one.
        self._configured = False
        try:
            self._bridge.close()
        except Exception:  # noqa: BLE001 - teardown must not raise
            logger.warning("%s: bridge.close() failed", owner, exc_info=True)


class BridgedEgoEntity(ExternallyDrivenEgo):
    """Ego vehicle driven by a stack that takes its mission over the bridge.

    The :class:`ScenarioRunner` reads :attr:`EgoVehicle.use_autopilot` (``False``
    here) and skips ``set_autopilot(True)`` for this actor, leaving it under the
    stack's control.

    Two things about a run are different because the stack drives:

    * The actor is the scenario's, like any other entity's: this entity spawns
      it and destroys it.  The stack drives it in between.
    * The scenario cannot be judged until the stack is driving.  The runner
      holds the scenario clock and its conditions until :attr:`is_initialized`,
      so a condition that is already true near the initial pose -- standing
      still, say -- cannot record a result while the stack is still localizing.

    Pose feedback to the scenario is read directly from the CARLA actor, not the
    bridge: because :meth:`spawn` leaves this entity's
    :attr:`~EgoVehicle.actor` set to the ego, every existing condition
    (``EntityLanePositionCondition``, ``WaypointCondition``,
    ``CollisionCondition`` ...) works against it exactly as for a TrafficManager
    or driver ego, via ``actor.get_transform()``.

    Everything about the handshake is the :class:`BridgeHandshake` it holds;
    subclasses name the stack (:attr:`~ExternallyDrivenEgo.stack_name`).

    Args:
        config: Bridge connection settings.  ``None`` uses
            :class:`~autoware_carla_scenario.autoware_bridge.base.AutowareBridgeConfig`
            defaults.
        bridge: The bridge to the interface node.
        initial_pose: Map-frame pose the stack initializes localization at.
            ``None`` takes it from the ego when the scenario starts.
        goal_pose: Map-frame goal pose the stack plans the route to.  Required
            before :meth:`on_scenario_start`.
        launcher: Starts the stack when the scenario starts and stops it when
            it ends.  ``None`` leaves the stack to whoever started it.
        episode_name: The scenario's name, for the launcher's logs.
    """

    stack_name: str = "bridged"

    #: The stack plans a route from the initial pose to a goal and only then
    #: engages: without one it never reports ready.
    requires_goal: bool = True

    _handshake: BridgeHandshake

    #: The turn-indicator command last applied this attempt; ``None`` before
    #: the first.
    _turn_command: Optional[int]

    #: The stack's localization report published last; ``None`` before the
    #: first.
    _localization_report: Optional[LocalizationReport]

    def __init__(
        self,
        config: Optional["AutowareBridgeConfig"] = None,
        *,
        bridge: "AutowareBridge",
        initial_pose: Optional["BridgePose"] = None,
        goal_pose: Optional["BridgePose"] = None,
        launcher: Optional["AutowareLauncher"] = None,
        episode_name: str = "",
    ) -> None:
        super().__init__()
        self._handshake = BridgeHandshake(
            config,
            bridge,
            self.stack_name,
            initial_pose,
            goal_pose,
            launcher,
            episode_name,
        )
        self._turn_command = None
        self._localization_report = None

    # ------------------------------------------------------------------
    # Mission
    # ------------------------------------------------------------------

    def set_mission(
        self,
        initial_pose: Optional["BridgePose"],
        goal_pose: "BridgePose",
        waypoints: Sequence["BridgePose"] = (),
    ) -> None:
        """Set the mission before :meth:`on_scenario_start` hands it over.

        See :meth:`BridgeHandshake.set_mission`.
        """
        self._handshake.set_mission(initial_pose, goal_pose, waypoints)

    def route_to(
        self,
        world: "carla.World",
        goal: "Lanelet2Pose",
        *,
        initial_pose: Optional["CarlaWorldPose"] = None,
        ground_projection: Optional["GroundProjectionConfig"] = None,
        waypoints: Sequence["Lanelet2Pose"] = (),
    ) -> None:
        """Send the stack to *goal*.  See :meth:`BridgeHandshake.route_to`."""
        self._handshake.route_to(
            world, goal, initial_pose, ground_projection, waypoints
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def handshake(self) -> BridgeHandshake:
        """The handshake with the stack."""
        return self._handshake

    @property
    def config(self) -> "AutowareBridgeConfig":
        """Return the bridge connection settings."""
        return self._handshake.config

    @property
    def bridge(self) -> "AutowareBridge":
        """Return the bridge used to communicate with the interface node."""
        return self._handshake.bridge

    @property
    def launcher(self) -> Optional["AutowareLauncher"]:
        """The launcher that starts the stack for this scenario, if any."""
        return self._handshake.launcher

    @property
    def is_initialized(self) -> bool:
        """``True`` once the stack is ready (initialized, routed, engaged, driving)."""
        return self._handshake.ready

    # ------------------------------------------------------------------
    # Lifecycle hooks (driven by ScenarioRunner)
    # ------------------------------------------------------------------

    def on_scenario_start(self, world: "carla.World") -> None:
        """Hand the stack the mission; readiness is awaited in ticks.

        Raises:
            RuntimeError: If the ego actor has not been spawned yet.
            ValueError: If the goal pose is missing.
        """
        if self.actor is None:
            raise RuntimeError(
                f"{type(self).__name__}.on_scenario_start called before spawn()"
            )
        actor: "carla.Actor" = self.actor
        self._reset_termination()
        self._localization_report = None
        # A new attempt applies the stack's command afresh, even one the last
        # attempt applied: the interface node reports it again for that.
        self._turn_command = None
        self._handshake.start(
            actor, type(self).__name__, not self.attaches_to_existing_actor
        )
        # The stack localizes and plans for its base_link there: the run's
        # records put the ego's base_link there too.
        set_ego_base_link(self._handshake.base_link_offset_m)

    def on_tick(self, world: "carla.World", elapsed: float) -> None:
        """Poll the stack's readiness and turn indicators, publish its
        localization estimate; end the run if it fails."""
        reason = self._handshake.poll()
        if reason is not None:
            known: str = reason
            self._terminate(known)
        self._show_turn_indicators()
        self._publish_localization()

    def _publish_localization(self) -> None:
        """Publish the stack's newest localization estimate, in CARLA's
        world frame, for the run's metric frames to record
        (:mod:`~autoware_carla_scenario.ego_localization`).

        The stack reports its ``base_link`` in Autoware's ``map`` frame; this
        undoes :func:`~autoware_carla_scenario.coordinate.transform.to_map_frame`:
        the projector offset and the y flip, the map's height offset, and the
        heading's sign (radians to CARLA's degrees).
        """
        report = self._handshake.bridge.latest_localization()
        if report is None:
            self._localization_report = None
            publish_ego_localization(None)
            return
        if report is self._localization_report:
            return  # the estimate published last tick still stands
        self._localization_report = report
        pose = report.pose
        mm = MapManager.get_instance()
        x, y = map_xy_to_carla(pose.position.x, pose.position.y, mm.mgrs_offset)
        publish_ego_localization(
            LocalizationEstimate(
                report.stamp_s,
                x,
                y,
                pose.position.z - mm.z_offset,
                -math.degrees(pose.yaw()),
                self._handshake.base_link_offset_m,
            )
        )

    def _show_turn_indicators(self) -> None:
        """Light the ego's indicators when the stack's command changes.

        The interface node drives the ego but need not light its indicators,
        which scenarios read off the actor (``TurnIndicatorCondition``).  It
        reports Autoware's command on each change and again every second, so
        that a scenario started over learns the command in force; applied only
        when it differs from the last one applied this attempt, it leaves the
        indicators a scenario set (``TurnIndicatorAction``) until the stack
        asks for others.
        """
        # The actor first: a command taken with no ego to show it on is lost
        # until the stack reports it again.
        if self.actor is None:
            return
        actor: "carla.Actor" = self.actor
        command = self._handshake.bridge.take_turn_indicators()
        if command is None or command == self._turn_command:
            return
        value: int = command
        self._turn_command = value
        try:
            changed = show_autoware_command(actor, value)
        except ValueError:
            logger.warning(
                "%s reported turn-indicator command %d, which is none of "
                "TurnIndicatorsCommand's values; ignored",
                self.stack_name,
                value,
            )
            return
        if changed:
            logger.info("%s turn indicators: command %d", self.stack_name, value)

    def on_scenario_end(self, world: "carla.World") -> None:
        """Stop this scenario's stack, then close the bridge.  Never raises."""
        clear_ego_base_link()
        clear_ego_localization()
        self._handshake.close(type(self).__name__)
