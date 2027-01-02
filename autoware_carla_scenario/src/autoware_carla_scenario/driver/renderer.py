"""Build the CARLA ground-truth payload a driver policy reads.

The alpasim contract carries no traffic lights and no other road users.  Both ride
inside ``egodriver.DriveRequest.renderer_data``, an upstream-sanctioned ``bytes``
extension point, as a serialized ``carla_driver.v0.CarlaRendererData``.  A policy
that ignores those bytes stays fully compatible; one that wants CARLA ground
truth parses them.

Sending this matters more than it looks.  A policy such as
`stl_driver <https://github.com/hakuturu583/stl_driver>`_ reads the payload
defensively -- a missing one yields "no light applies" and "no other road users"
rather than an error -- so an empty ``renderer_data`` does not fail loudly.  It
silently disables every rule that depends on the world outside the ego.

The logic here is ported from ``carla_driver_interface``'s reference runtime
(``runtime/carla_world.py`` at ``af1dcd3``, Apache-2.0) so that a policy tuned
against that runtime sees the same numbers here.  The two subtleties worth
keeping are documented at
:meth:`~autoware_carla_scenario.driver.stop_lines.StopLines.governing_light` and
:meth:`~autoware_carla_scenario.driver.stop_lines.StopLines.stop_line_points`
(:mod:`~autoware_carla_scenario.driver.stop_lines`); both were derived from measurements on ``Town10HD_Opt`` upstream, and
re-deriving them by intuition produces a policy that brakes too late and stops
too early.
"""

from __future__ import annotations

import logging
import math
from typing import (
    TYPE_CHECKING,
    Dict,
    FrozenSet,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Set,
    Tuple,
    cast,
)

import numpy as np
import numpy.typing as npt
from carla_driver_interface.protocol import carla_driver_pb2, common_pb2

from ..coordinate.map_manager import run_carla_map
from ..kinematics.vector import Vector3
from ..kinematics.walker_motion import WalkerVelocities, is_walker
from ..perception_fault import PerceivedCategory, perception_fault, renderer_type_id
from ..utils.clearance import BODY_PATTERNS, HIDDEN_BELOW_M
from ..coordinate.traffic_light_arrows import green_arrows
from ..utils.traffic_light import traffic_light_state_name
from ..route.sight import static_background
from .actor_visibility import ActorFootprint, visible_actors
from .base import DriverClientConfig, PolicyStep
from .geometry import Pose
from .observation import to_local_pose, to_local_vector
from .stop_lines import StopLines

if TYPE_CHECKING:
    import typesafe_carla.carla as carla


logger = logging.getLogger(__name__)

__all__ = ["RendererDataBuilder"]

#: CARLA reports posted speed limits in km/h.
_KMH_TO_MPS: float = 1.0 / 3.6

#: Microseconds in a second: :meth:`RendererDataBuilder.build`'s timestamp is
#: in microseconds, :class:`WalkerVelocities` measures in seconds.
_US_PER_S: float = 1e6

#: How far (m) past ``actor_horizon_m`` the planar pre-check of
#: :meth:`RendererDataBuilder._actor_states` still keeps an actor: rounding
#: only, as the bound it checks is exact (#2336).
_HORIZON_MARGIN_M: float = 1.0

#: How much further than the live T4Scene's reach (its ``max_distance_m``)
#: :meth:`RendererDataBuilder.unseen_actor_ids` looks, m: the scene measures
#: in the plane from the ego's origin to the road user's, this from the ego's
#: rig pose to the box's centre, in 3D -- a few metres apart at most.
_SCENE_REACH_MARGIN_M: float = 10.0


class _Candidate(NamedTuple):
    """An actor within the horizon, before the sensors' view is checked."""

    actor: "carla.Actor"
    pose: Pose
    """Its box centre in the local frame."""
    size: Tuple[float, float, float]
    """Its box's full size."""
    walker_velocity: Optional[Vector3]
    """Measured, if it is a walker."""


#: Proto states by :func:`traffic_light_state_name`.
_LIGHT_STATES: Dict[str, "carla_driver_pb2.TrafficLightState"] = {
    "Red": carla_driver_pb2.TRAFFIC_LIGHT_STATE_RED,
    "Yellow": carla_driver_pb2.TRAFFIC_LIGHT_STATE_YELLOW,
    "Green": carla_driver_pb2.TRAFFIC_LIGHT_STATE_GREEN,
    "Off": carla_driver_pb2.TRAFFIC_LIGHT_STATE_OFF,
}

#: Proto arrows by the runtime's names for them.
_LIGHT_ARROWS: Dict[str, "carla_driver_pb2.TrafficLightArrow"] = {
    "left": carla_driver_pb2.TRAFFIC_LIGHT_ARROW_LEFT,
    "right": carla_driver_pb2.TRAFFIC_LIGHT_ARROW_RIGHT,
    "straight": carla_driver_pb2.TRAFFIC_LIGHT_ARROW_STRAIGHT,
}

#: Weather fields, read defensively in case a CARLA build lacks one.
_WEATHER_FIELDS = (
    "cloudiness",
    "precipitation",
    "precipitation_deposits",
    "wind_intensity",
    "sun_azimuth_angle",
    "sun_altitude_angle",
    "fog_density",
    "wetness",
)


class RendererDataBuilder:
    """Collects CARLA ground truth for one ego, once per policy step.

    Traffic-light geometry is cached: lights and junctions do not move, and the
    lane-graph walks behind them are not cheap enough to repeat at policy rate.

    Walkers' velocities are measured from one build to the next
    (:class:`~autoware_carla_scenario.kinematics.walker_motion.WalkerVelocities`),
    so the builder keeps where each walker stood; :meth:`reset` forgets it.  A
    builder serves one driver session.

    Args:
        world: The CARLA world.
        ego_actor: The ego vehicle actor.
        config: Driver settings; supplies the sight distance, the actor horizon
            and the lane-walk step.
        map_id: The map file set written for the policy
            (:func:`~autoware_carla_scenario.driver.hdmap_export.export_map`); with
            one, every light in the world is sent with where to stop for it.
            ``""`` sends neither.
    """

    def __init__(
        self,
        world: "carla.World",
        ego_actor: "carla.Actor",
        config: DriverClientConfig,
        map_id: str = "",
    ) -> None:
        self._world = world
        self._ego = ego_actor
        self._config = config
        # The run's map: get_map() builds a whole new one on every call.
        self._map = run_carla_map(world)
        self._map_id = map_id
        self._lights: Optional[
            List[Tuple["carla.TrafficLight", str, List[carla_driver_pb2.StopPoint]]]
        ] = None
        # The lane index and the stop points, cached there.
        self._stop_lines = StopLines(world, ego_actor, self._map, config)
        # Where each walker stood at the last build: CARLA reports 0 for one
        # walking on its controller, so its velocity is measured (#1252).
        self._walkers = WalkerVelocities()
        self._walker_ids: set[int] = set()
        # Whether unseen_actor_ids has warned that CARLA failed it.
        self._warned_unseen = False
        # The road users already warned of for a pose that is not finite -- a
        # yaw (#4584) or a location (#4586) -- which are left out: logged once
        # each.
        self._warned_pose: set[int] = set()
        # What hides road users besides one another: the map's static
        # background, where it has one.
        self._background = (
            static_background()
            if config.actor_sensors and config.actor_occlusion
            else None
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def route_roads(self) -> Optional[Set[str]]:
        """The OpenDRIVE roads of the ego's route outside its junctions, or
        ``None`` for none: which way the light that governs the ego is looked
        for through a junction, and past it (:attr:`StopLines.route_roads
        <autoware_carla_scenario.driver.stop_lines.StopLines.route_roads>`)."""
        return self._stop_lines.route_roads

    @route_roads.setter
    def route_roads(self, roads: Optional[Set[str]]) -> None:
        self._stop_lines.route_roads = roads

    def reset(self) -> None:
        """Forget where every walker stood (the session ended), so no
        velocity is measured across runs."""
        self._walkers.clear()
        self._walker_ids.clear()
        self._warned_pose.clear()

    def build(
        self,
        timestamp_us: int,
        ego_pose: Pose,
        lidar: Sequence[carla_driver_pb2.LidarSweep] = (),
        t4_scene: bytes = b"",
        velocity_limit_mps: Optional[float] = None,
        lateral_offset_m: float = 0.0,
        decisions: Optional[PolicyStep] = None,
    ) -> bytes:
        """Return the serialized payload for this instant.

        Args:
            timestamp_us: Simulation time of the snapshot.
            ego_pose: The ego's rig pose in the local frame, used to resolve
                distances along the ego's heading.
            lidar: This step's LiDAR sweeps, already in the rig frame.
            t4_scene: The rollout so far as a serialized T4Scene
                (``driver.t4_scene``), or empty.
            velocity_limit_mps: The highest speed the scenario lets the ego
                drive (``velocity_limit_mps``), or ``None`` for none.
            decisions: Planning and control due on this tick, when scheduled separately.
            lateral_offset_m: How far the scenario asks the ego to drive off
                its route, positive to the left (``lateral_offset_m``).

        Returns:
            The serialized ``CarlaRendererData``.  If collecting the ground truth
            failed -- a hiccup that must not abort a scenario -- only the snapshot
            time, the sweeps, the T4Scene and the scenario's requests, or ``b""``
            when there is none of those to send (no sweeps, no T4Scene, no
            velocity limit and a zero lateral offset).
        """
        try:
            data = self._build(timestamp_us, ego_pose)
        except (RuntimeError, AttributeError, TypeError, ValueError):
            # Best-effort by design: the payload is an optional extension, and a
            # CARLA hiccup here must not take the scenario down with it -- nor
            # cost the policy its sweep, which is sensor data, not ground truth,
            # or the scenario's requests (#3378).
            logger.warning("Failed to collect CARLA ground truth", exc_info=True)
            # Anything to send?  Keep in step with the requests added below.
            if (
                decisions is None
                and not lidar
                and not t4_scene
                and velocity_limit_mps is None
                and lateral_offset_m == 0.0
            ):
                return b""
            data = carla_driver_pb2.CarlaRendererData(
                snapshot_timestamp_us=timestamp_us
            )
        if decisions is not None:
            data.decisions.plan = decisions.plan
            data.decisions.control = decisions.control
        data.lidar.extend(lidar)
        if t4_scene:
            data.t4_scene = t4_scene
        # The scenario's requests, which are not ground truth: sent even when
        # collecting that failed.
        if velocity_limit_mps is not None:
            data.velocity_limit_mps = float(velocity_limit_mps)
        data.lateral_offset_m = float(lateral_offset_m)
        return data.SerializeToString()

    def _build(
        self, timestamp_us: int, ego_pose: Pose
    ) -> carla_driver_pb2.CarlaRendererData:
        """Assemble the payload."""
        light = self._governing_traffic_light(ego_pose)
        return carla_driver_pb2.CarlaRendererData(
            snapshot_timestamp_us=timestamp_us,
            frame_id=self._frame_id(),
            map_name=str(self._map.name),
            weather=self._weather(),
            ego_traffic_light=self._light_state(light),
            ego_traffic_light_green_arrows=self._light_arrows(light),
            ego_traffic_light_distance_m=self._light_distance(light, ego_pose),
            speed_limit_mps=self._speed_limit_mps(),
            actors=(
                self._actor_states(timestamp_us, ego_pose)
                if self._config.send_actor_ground_truth
                else []
            ),
            map_id=self._map_id,
            traffic_lights=self._traffic_lights() if self._map_id else [],
        )

    # ------------------------------------------------------------------
    # Traffic lights
    # ------------------------------------------------------------------

    def _governing_traffic_light(
        self, ego_pose: Pose
    ) -> Optional["carla.TrafficLight"]:
        """The light the ego must obey, found by looking down its own lane.

        The walk is :meth:`StopLines.governing_light
        <autoware_carla_scenario.driver.stop_lines.StopLines.governing_light>`'s,
        which says why: CARLA's trigger volumes tell a policy of a red light only
        when it arrives at it, and inside a junction nothing governs us.

        Falls back to ``is_at_traffic_light()`` when the sight distance is zero,
        and, outside a junction, whenever the walk finds nothing -- but after a
        walk, only to a light that stops the lanes walked
        (:meth:`StopLines.stops_walked_lanes
        <autoware_carla_scenario.driver.stop_lines.StopLines.stops_walked_lanes>`).
        A trigger volume can lie on a lane the light does not stop: a far-side
        head's, on the lane leaving the junction it governs for the oncoming
        approach, would otherwise hold the ego there for good.
        """
        decided, light = self._stop_lines.governing_light(ego_pose)
        if decided:
            return light
        try:
            if not self._ego.is_at_traffic_light():
                return None
            light = self._ego.get_traffic_light()
        except (RuntimeError, AttributeError):
            logger.debug("is_at_traffic_light() unavailable", exc_info=True)
            return None
        if light is None or not self._stop_lines.stops_walked_lanes(light):
            return None
        return light

    def _traffic_lights(self) -> List[carla_driver_pb2.TrafficLight]:
        """Every light in the world with its state now -- the map's dynamic layer.

        Where to stop for each is cached: lights do not move.  The stop points
        are on the lanes the driver's own walk stops for the light
        (:meth:`StopLines.light_stops
        <autoware_carla_scenario.driver.stop_lines.StopLines.light_stops>`): those
        its OpenDRIVE signal names, or CARLA's stop waypoints where it names none
        or no road network is loaded.  A far-side head's stop waypoint lies past
        the junction, on another approach, so a policy reading the raw ones would
        put the light on the wrong approach (#4382).  Each point is the waypoint
        as it is, named by OpenDRIVE road, lane section and lane, which is how
        the policy finds it in its map file.
        """
        if self._lights is None:
            lights: List[
                Tuple["carla.TrafficLight", str, List[carla_driver_pb2.StopPoint]]
            ] = []
            for actor in self._world.get_actors().filter("traffic.traffic_light*"):
                light = cast("carla.TrafficLight", actor)
                lights.append(
                    (
                        light,
                        str(light.get_opendrive_id()),
                        [
                            carla_driver_pb2.StopPoint(
                                road_id=int(waypoint.road_id),
                                section_id=int(waypoint.section_id),
                                lane_id=int(waypoint.lane_id),
                                position_local=_vec3(
                                    to_local_pose(waypoint.transform).position
                                ),
                            )
                            for waypoint in self._stop_lines.light_stops(light)
                        ],
                    )
                )
            self._lights = lights
        return [
            carla_driver_pb2.TrafficLight(
                opendrive_id=opendrive_id,
                state=self._light_state(light),
                stop_points=stops,
                green_arrows=self._light_arrows(light),
            )
            for light, opendrive_id, stops in self._lights
        ]

    def _light_state(
        self, light: Optional["carla.TrafficLight"]
    ) -> "carla_driver_pb2.TrafficLightState":
        """Map a CARLA light state onto the proto enum."""
        if light is None:
            return carla_driver_pb2.TRAFFIC_LIGHT_STATE_NONE
        return _LIGHT_STATES.get(
            traffic_light_state_name(light.get_state()),
            carla_driver_pb2.TRAFFIC_LIGHT_STATE_UNKNOWN,
        )

    def _light_arrows(
        self, light: Optional["carla.TrafficLight"]
    ) -> List["carla_driver_pb2.TrafficLightArrow"]:
        """The arrows lit green on *light*
        (:mod:`~autoware_carla_scenario.coordinate.traffic_light_arrows`)."""
        if light is None:
            return []
        return [_LIGHT_ARROWS[arrow] for arrow in green_arrows(light)]

    def _light_distance(
        self, light: Optional["carla.TrafficLight"], ego_pose: Pose
    ) -> float:
        """Distance the ego still has to travel before *light*'s stop line.

        Along the ego's heading, negative once the line is behind
        (:meth:`StopLines.light_distance
        <autoware_carla_scenario.driver.stop_lines.StopLines.light_distance>`).
        """
        return self._stop_lines.light_distance(light, ego_pose)

    # ------------------------------------------------------------------
    # Ego and world state
    # ------------------------------------------------------------------

    def _frame_id(self) -> int:
        """The CARLA snapshot frame counter, for correlating with recordings."""
        try:
            return int(self._world.get_snapshot().frame)
        except (RuntimeError, AttributeError):
            return 0

    def _speed_limit_mps(self) -> float:
        """The posted speed limit for the ego lane, in m/s.  0 when unknown."""
        try:
            return float(self._ego.get_speed_limit() or 0.0) * _KMH_TO_MPS
        except (RuntimeError, AttributeError):
            return 0.0

    def _weather(self) -> carla_driver_pb2.CarlaWeather:
        """The current weather, reading each field defensively."""
        weather = self._world.get_weather()
        return carla_driver_pb2.CarlaWeather(
            **{
                name: float(getattr(weather, name, 0.0) or 0.0)
                for name in _WEATHER_FIELDS
            }
        )

    def _actor_states(
        self, timestamp_us: int, ego_pose: Pose
    ) -> List[carla_driver_pb2.CarlaActorState]:
        """Every other road user and prop within the horizon, in the local frame.

        Vehicles (``vehicle.*``), pedestrians (``walker.*``) and the props a
        scenario places (``static.prop.*``, :data:`BODY_PATTERNS`), each told
        apart by its ``type_id``.  Not the ego, not a walker's AI controller,
        a sensor or the spectator; and not an actor parked under the map
        (hidden): one whose CARLA ``z`` is below ``HIDDEN_BELOW_M``
        (:mod:`~autoware_carla_scenario.utils.clearance`'s, the threshold the
        other consumers of the world share) is skipped explicitly, whatever
        the horizon (#1248).

        Poses carry yaw only.  A policy reads this quaternion to orient the
        actor's bounding box in the ground plane, which roll and pitch do not
        affect for a road user on a road.  One whose yaw (#4584) or location --
        its x, y or z (#4586) -- is not finite has no pose and is left out,
        with a warning once per road user; the rest of the ground truth is
        sent as usual.

        The position is the centre of the bounding box, as the field's name
        says and a policy reads it (stl_driver's ``forecast_actors`` takes it
        for the box centre), not the actor's origin: a CARLA vehicle's origin
        is often well behind its box centre, and at ground level under it
        (#854).  The box's offset is rotated by the actor's yaw only, like
        the pose itself.

        A vehicle's and a prop's velocity is the one CARLA reports, a prop's
        zero unless its physics has it moving.  A walker's is measured
        (:class:`~autoware_carla_scenario.kinematics.walker_motion.WalkerVelocities`,
        as the trajectory log, the T4 dataset, the metrics and the conditions
        measure it): CARLA reports 0 for a walker walking on its controller,
        which places it rather than driving it (#1252).  It is measured from
        where the walker stood at the previous build to where it stands now,
        over the simulated time between them (*timestamp_us*), so it is the
        walker's average velocity over the policy step.  At the first build,
        and once a walker has been teleported -- brought in from under the
        map, put where its walk starts -- there is nothing to measure from and
        it is the one CARLA reports.  Hidden walkers are read too, though not
        reported, so the one brought in is no walk.  Every velocity is
        resolved in the local frame.
        """
        states: List[carla_driver_pb2.CarlaActorState] = []
        candidates = self._candidates(ego_pose, timestamp_us / _US_PER_S)
        for actor, pose, size, walker_velocity in self._seen(candidates):
            # What a PerceptionFaultInjectionAction has the policy told of it.
            fault = perception_fault(int(actor.id))
            if fault is not None and not fault.visible:
                continue

            velocity = (
                walker_velocity if walker_velocity is not None else actor.get_velocity()
            )
            type_id = str(actor.type_id)
            if fault is not None:
                size = fault.size(*size)
                if fault.category is not PerceivedCategory.ACTUAL:
                    type_id = renderer_type_id(fault.category)
            states.append(
                carla_driver_pb2.CarlaActorState(
                    track_id=str(actor.id),
                    type_id=type_id,
                    pose_local_to_aabb=pose.to_proto(),
                    aabb=common_pb2.AABB(
                        size_x=size[0],
                        size_y=size[1],
                        size_z=size[2],
                    ),
                    dynamic_state=common_pb2.DynamicState(
                        # Resolved in the local frame, not the actor's own: a
                        # policy rotates these into its rig frame and would
                        # double-count an actor-frame velocity.
                        linear_velocity=_vec3(
                            to_local_vector(velocity.x, velocity.y, velocity.z)
                        ),
                    ),
                )
            )
        return states

    def unseen_actor_ids(
        self, ego_pose: Pose, reach_m: Optional[float] = None
    ) -> FrozenSet[int]:
        """The ids of the road users ``driver.actor_sensors`` (and
        ``driver.actor_occlusion``) see none of now; empty without sensors.

        The live T4Scene leaves them out of the tick's row (#3534), so a
        policy is told of a road user in neither ``renderer_data.actors`` nor
        the scene, or in both.  Within ``actor_horizon_m`` they are exactly
        the ones :meth:`build` leaves out.  The scene reaches further than
        that when *reach_m* -- its ``max_distance_m``; ``None`` for no limit
        -- is larger: a road user out there is judged by the same sensors,
        with every road user out to that reach able to hide it.  The reach is
        widened by :data:`_SCENE_REACH_MARGIN_M`, as the scene measures it
        from another point of the ego to another of the road user; one ruled
        unseen beyond the scene's reach is not in the scene anyway.

        A road user whose yaw or location is not finite is left out here as
        :meth:`build` leaves it out: it is no candidate, so neither seen nor
        unseen (the T4Scene leaves its row out too, its rotation or position
        not being finite).

        Walkers' velocities are not measured: :meth:`build` measures them,
        between its own calls.  If CARLA fails to answer, every road user
        counts as seen -- the scene leaves none out -- and that is logged
        once.
        """
        if not self._config.actor_sensors:
            return frozenset()
        horizon = self._config.actor_horizon_m
        scene_reach = math.inf if reach_m is None else reach_m + _SCENE_REACH_MARGIN_M
        try:
            # _seen reads the ego's transform from CARLA too.
            candidates = self._candidates(
                ego_pose, None, horizon=max(horizon, scene_reach)
            )
            # Those within the horizon exactly as build() judges them: among
            # themselves; the ones beyond among every candidate.
            within = [
                candidate
                for candidate in candidates
                # As _candidates bounds them.
                if float(np.linalg.norm(candidate.pose.position - ego_pose.position))
                <= horizon
            ]
            seen = {int(candidate.actor.id) for candidate in self._seen(within)}
            if len(within) < len(candidates):
                inner = {int(candidate.actor.id) for candidate in within}
                seen |= {
                    int(candidate.actor.id)
                    for candidate in self._seen(candidates)
                    if int(candidate.actor.id) not in inner
                }
        except RuntimeError:
            if not self._warned_unseen:
                self._warned_unseen = True
                logger.warning(
                    "Failed to work out what driver.actor_sensors see: the live "
                    "T4Scene leaves no road user out on such a tick, so the policy "
                    "may be told of road users the sensors miss (logged once)",
                    exc_info=True,
                )
            return frozenset()
        return frozenset(
            int(candidate.actor.id)
            for candidate in candidates
            if int(candidate.actor.id) not in seen
        )

    def _candidates(
        self,
        ego_pose: Pose,
        elapsed: Optional[float],
        horizon: Optional[float] = None,
    ) -> List[_Candidate]:
        """Every other road user and prop within *horizon* (by default
        ``actor_horizon_m``), before the sensors (:meth:`_seen`); walkers'
        velocities measured at *elapsed* seconds, or not at all with
        ``None``."""
        candidates: List[_Candidate] = []
        if horizon is None:
            horizon = self._config.actor_horizon_m
        ego_position = ego_pose.position
        # One fetch from the server; CARLA's filter matches type_ids locally.
        world_actors = self._world.get_actors()
        actors = [
            actor for pattern in BODY_PATTERNS for actor in world_actors.filter(pattern)
        ]
        walker_ids: set[int] = set()
        for actor in actors:
            if actor.id == self._ego.id:
                continue
            transform = actor.get_transform()
            walker_velocity = None
            if elapsed is not None and is_walker(actor):
                # Measured before any skip -- hidden, beyond the horizon -- so
                # that where it stood is always the last build's: a walker
                # brought in from under the map is then a teleport, no walk.
                walker_ids.add(int(actor.id))
                walker_velocity = self._walkers.walker(
                    actor, elapsed, transform.location
                )
            # No pose has a location that is not finite: that road user alone
            # is left out, with a warning, before the height and distance
            # checks below -- NaN passes both, and an infinity would be
            # dropped by them without a word (#4586).
            location = transform.location
            x, y, z = float(location.x), float(location.y), float(location.z)
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                self._warn_pose(int(actor.id), f"location ({x}, {y}, {z})")
                continue
            # Parked under the map until brought in: not on the road (#1248).
            # Compared in CARLA's world frame, as every other consumer does.
            if z < HIDDEN_BELOW_M:
                continue
            box = actor.bounding_box
            centre = box.location
            # A planar pre-check before any pose is built (#2336), never
            # stricter than the horizon below: the box centre is the actor's
            # local origin (CARLA x, -y, z) plus the box offset rotated by yaw
            # alone, which keeps the offset's length |box.location|, so its 3D
            # distance from the ego is at least the planar distance of the
            # origin minus that length.  The margin is for rounding.  The
            # location is finite by now, so the reach is a number.
            reach = math.hypot(
                x - float(ego_position[0]),
                -y - float(ego_position[1]),
            ) - math.sqrt(
                float(centre.x) ** 2 + float(centre.y) ** 2 + float(centre.z) ** 2
            )
            if reach > horizon + _HORIZON_MARGIN_M:
                continue
            # No pose has a heading that is not finite (the quaternion is
            # refused): that road user alone is left out, not the whole
            # ground truth with it (#4584).  The pose keeps the yaw only, so
            # a pitch or a roll that is not finite does not matter.
            yaw = float(transform.rotation.yaw)
            if not math.isfinite(yaw):
                self._warn_pose(int(actor.id), f"yaw ({yaw})")
                continue
            # The offset is in the actor's own CARLA frame (y right): its y
            # flips into the right-handed local frame, like the pose's.
            pose = to_local_pose(transform) @ Pose.from_xyz_yaw(
                float(centre.x), -float(centre.y), float(centre.z), 0.0
            )
            if float(np.linalg.norm(pose.position - ego_position)) > horizon:
                continue
            extent = box.extent
            size = (2.0 * float(extent.x), 2.0 * float(extent.y), 2.0 * float(extent.z))
            candidates.append(_Candidate(actor, pose, size, walker_velocity))
        if elapsed is not None:
            # Walkers gone from the world: nothing more to measure.
            for gone in self._walker_ids - walker_ids:
                self._walkers.forget(gone)
            self._walker_ids = walker_ids
        return candidates

    def _warn_pose(self, actor_id: int, what: str) -> None:
        """Log, once per road user, that *actor_id* is left out for *what* of
        its pose -- its yaw or its location, with the value read -- which is
        not finite (#4584, #4586)."""
        if actor_id in self._warned_pose:
            return
        self._warned_pose.add(actor_id)
        logger.warning(
            "Leaving actor %d out of the driver's ground truth: its %s is not "
            "finite (logged once per actor)",
            actor_id,
            what,
        )

    def _seen(self, candidates: List[_Candidate]) -> List[_Candidate]:
        """The *candidates* one of ``driver.actor_sensors`` sees; every one
        when there are none (:mod:`~.actor_visibility`).

        A candidate hides another (``driver.actor_occlusion``) by its true
        footprint, whatever a perception fault has the policy told of it: the
        fault is what the policy perceives, not what stands in the way.
        """
        sensors = self._config.actor_sensors
        if not sensors or not candidates:
            return candidates
        ego = to_local_pose(self._ego.get_transform())
        views = [sensor.view(ego) for sensor in sensors]
        footprints = [
            ActorFootprint(
                x=float(candidate.pose.position[0]),
                y=float(candidate.pose.position[1]),
                yaw=candidate.pose.yaw,
                length=candidate.size[0],
                width=candidate.size[1],
                z=float(candidate.pose.position[2]),
            )
            for candidate in candidates
        ]
        seen = visible_actors(
            views,
            footprints,
            occlusion=self._config.actor_occlusion,
            background=self._background,
        )
        return [candidate for candidate, flag in zip(candidates, seen) if flag]


def _vec3(values: npt.NDArray[np.float64]) -> common_pb2.Vec3:
    """Return *values* as a protobuf ``Vec3``."""
    return common_pb2.Vec3(x=values[0], y=values[1], z=values[2])
