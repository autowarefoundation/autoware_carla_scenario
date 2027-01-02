"""Which traffic light governs the ego, and where it stops for it.

The stop-line half of :class:`~autoware_carla_scenario.driver.renderer.RendererDataBuilder`:
the lane-graph walk that finds the light the driving policy must obey, the
index of which light governs which lane, and the distance along the ego's
heading to the point a vehicle stops at for a light.  The renderer keeps what
needs its protobuf messages (the light's state as the proto enum, the payload)
and the ``is_at_traffic_light()`` fallback, and delegates the rest here.

Ported from ``carla_driver_interface``'s reference runtime
(``runtime/carla_world.py`` at ``af1dcd3``, Apache-2.0) so that a policy tuned
against that runtime sees the same numbers here.  The two subtleties worth
keeping are documented at :meth:`StopLines.governing_light` and
:meth:`StopLines.stop_line_points`; both were derived from measurements on
``Town10HD_Opt`` upstream, and re-deriving them by intuition produces a
policy that brakes too late and stops too early.
"""

from __future__ import annotations

import logging
import math
from typing import (
    TYPE_CHECKING,
    Dict,
    Iterator,
    List,
    Optional,
    Set,
    Tuple,
    cast,
)

import numpy as np
import numpy.typing as npt

from ..kinematics.angle import normalize_angle_rad
from .base import DriverClientConfig
from .geometry import Pose
from .observation import _leads_onto, _on_the_route_through_a_junction, to_local_pose

if TYPE_CHECKING:
    import typesafe_carla.carla as carla


logger = logging.getLogger(__name__)

__all__ = ["NO_STOP_LINE_M", "StopLines", "junction_mouth", "stop_waypoints"]

#: How far past a stop waypoint to look for the junction it governs, in metres.
_STOP_LINE_SEARCH_M: float = 8.0

#: Step size for that walk, in metres.
_STOP_LINE_STEP_M: float = 0.5

#: Most steps one lane walk takes, so that a road which never reaches a
#: junction still ends it (with steps of at least a metre, 10 km or more).
_MAX_LANE_WALK_STEPS: int = 10_000

#: How far along the ego's heading a light's stop line may lie from the mouth
#: the ego's lane walk reached, in metres, for the light to govern the ego
#: when none of its stop waypoints lies on a walked lane
#: (:meth:`StopLines.lights_at_mouth`).
_MOUTH_MATCH_M: float = 4.0

#: How far across the ego's heading it may lie, in metres: two lanes, since a
#: light can carry a stop waypoint on one lane of its approach only, and the
#: ego may be in the next one but one (a turning lane).
_MOUTH_LATERAL_M: float = 7.0

#: How far a light's stop waypoint may point away from the ego's lane at that
#: mouth, in degrees, for the light to govern it: an approach's own lanes
#: point the same way, the junction's other approaches do not.
_MOUTH_MATCH_DEG: float = 45.0

#: Distance reported when no stop line applies to the ego.  The proto documents
#: the field as negative in that case.
NO_STOP_LINE_M: float = -1.0


def stop_waypoints(light: "carla.TrafficLight") -> List["carla.Waypoint"]:
    """Return a light's stop waypoints, tolerating CARLA API differences."""
    try:
        return list(light.get_stop_waypoints())
    except (RuntimeError, AttributeError):
        logger.debug("get_stop_waypoints() unavailable", exc_info=True)
        return []


def _lane_key(waypoint: "carla.Waypoint") -> Tuple[int, Optional[int], int]:
    """``(road_id, section_id, lane_id)`` of *waypoint*: the lane it is on.

    ``section_id`` is ``None`` where it is not an integer.
    """
    section = getattr(waypoint, "section_id", None)
    return (
        int(waypoint.road_id),
        section if isinstance(section, int) else None,
        int(waypoint.lane_id),
    )


def _join(lanes: List[Tuple[int, int]], stretch: List[Tuple[int, int]]) -> None:
    """Add *stretch*'s lanes to *lanes*, the lane where one stretch ends and
    the next begins once."""
    for lane in stretch:
        if not lanes or lane != lanes[-1]:
            lanes.append(lane)


def _mouth_frame(mouth: "carla.Waypoint") -> Tuple[Pose, float]:
    """The frame a light's stop points are matched to *mouth* in
    (:meth:`StopLines.lights_at_mouth`): the local frame into *mouth*'s, and
    its heading, rad."""
    return (
        to_local_pose(mouth.transform).inverse(),
        math.radians(mouth.transform.rotation.yaw),
    )


def junction_mouth(stop: "carla.Waypoint") -> "carla.Waypoint":
    """The first waypoint of the junction *stop* governs.

    Falls back to the stop waypoint itself when the walk finds no junction --
    a stop line on open road is unusual but not ours to second-guess.
    """
    waypoint, travelled = stop, 0.0
    while travelled < _STOP_LINE_SEARCH_M:
        options = waypoint.next(_STOP_LINE_STEP_M)
        if not options:
            return stop
        waypoint = options[0]
        travelled += _STOP_LINE_STEP_M
        if waypoint.is_junction:
            return waypoint
    return stop


class StopLines:
    """The stop lines of one ego's world, and the light that governs the ego.

    Traffic-light geometry is cached: lights and junctions do not move, and the
    lane-graph walks behind them are not cheap enough to repeat at policy rate.

    Args:
        world: The CARLA world.
        ego_actor: The ego vehicle actor.
        carla_map: The run's CARLA map, which the lane graph is walked on.
        config: Driver settings; supplies the sight distance and the lane-walk
            step, read at each call.
    """

    _world: "carla.World"
    _ego: "carla.Actor"
    _map: "carla.Map"
    _config: DriverClientConfig
    _stop_lines: Optional[Dict[Tuple[int, int], List["carla.TrafficLight"]]]
    _stop_line_points: Dict[int, List[npt.NDArray[np.float64]]]
    _stop_line_lanes: Dict[int, List[Tuple[int, int]]]
    _stop_line_yaws: Dict[int, List[float]]
    _light_stops: Dict[int, List["carla.Waypoint"]]
    _lanes: List[Tuple[int, int]]
    _mouth: Optional["carla.Waypoint"]
    _through: Set[Tuple[int, int]]
    route_roads: Optional[Set[str]]
    """The OpenDRIVE roads the ego's route runs on outside its junctions
    (:func:`~autoware_carla_scenario.coordinate.route_road_ids`), which say
    which way the walk goes through a junction and whether it goes on past
    one (:meth:`governing_light`); ``None``, or empty, for no route."""

    def __init__(
        self,
        world: "carla.World",
        ego_actor: "carla.Actor",
        carla_map: "carla.Map",
        config: DriverClientConfig,
    ) -> None:
        self._world = world
        self._ego = ego_actor
        self._map = carla_map
        self._config = config
        self._stop_lines = None
        self._stop_line_points = {}
        self._stop_line_lanes = {}
        self._stop_line_yaws = {}
        self._light_stops = {}
        self._lanes = []
        self._mouth = None
        self._through = set()
        self.route_roads = None

    def governing_light(
        self, ego_pose: Pose
    ) -> Tuple[bool, Optional["carla.TrafficLight"]]:
        """The light the ego must obey, found by looking down its own lane.

        CARLA's ``is_at_traffic_light()`` answers a different question --
        whether the ego is *inside the light's trigger volume* -- and those
        volumes are about a metre thick along the road.  A policy asking CARLA
        therefore learns of a red light at the moment it arrives at it, when
        stopping from any ordinary speed is already impossible, and the overrun
        that follows says nothing about the policy.

        So the lane graph is walked forward instead, and any light whose stop
        line lies on one of those lanes governs us.  That is the question a
        driver answers by looking.

        A light's stop waypoint need not lie on a lane the walk visits: a
        converted map can put it on a parallel road that meets the junction at
        the same mouth (#3510).  When no light is found by lane, a light whose
        stop line meets the junction where the walk did, pointing the way the
        ego's lane does, governs us (:meth:`lights_at_mouth`).

        A junction where no light stops the ego is no place to stop looking
        when the ego's route runs through it (:attr:`route_roads`): the walk
        goes on through it, along the route, up to the sight distance, and the
        light of the next junction, and its stop line, are found from as far
        back as any other -- as CARLA has it, a light governs the lanes its
        OpenDRIVE signal stands on, whatever junctions lie before them.  A map
        converted from Lanelet2 can have a junction of a metre's length a few
        metres before a signalised stop line; stopping at it, the walk would
        find the light only once past it, too late to stop for a red.
        Without a route the walk stops at the first junction, as it always
        has: which way the ego takes through it is not known.

        Inside a junction nothing governs us: having crossed the line, the
        thing to do is clear the box.  Reading a light there is an active
        hazard, since a trigger volume reaches past its own line and a junction
        has four of them -- a vehicle in the middle can stand in the volume of
        a light governing traffic that crosses its path, and be told to stop
        where stopping is worst.  A junction a walk went through, as above, is
        the exception: no light stopped the ego at it, there is no line behind
        to have crossed, and the walk goes on from the ego's lane through it
        -- a light found ahead governs, else none, never the trigger volume.

        Returns:
            ``(decided, light)``: ``decided`` is true when the walk answers --
            *light* is the light it found, or ``None`` inside a junction.  It
            is false when the sight distance is zero, or when the walk outside
            a junction found nothing; the caller then asks
            ``is_at_traffic_light()``.

        The lanes walked are kept for :meth:`light_distance`, which measures to
        the stop line on the ego's own lane.
        """
        self._lanes = []
        if self._config.traffic_light_sight_distance_m > 0.0:
            waypoint = self.ego_waypoint()
            inside = waypoint is not None and waypoint.is_junction
            if inside and not self._walked_through(waypoint):
                return True, None
            lanes: List[Tuple[int, int]] = []
            sight = self._config.traffic_light_sight_distance_m
            for stretch, mouth in self._walk(sight):
                _join(lanes, stretch)
                self._lanes = list(lanes)
                light = self.nearest_light_ahead(lanes, ego_pose)
                if light is None and mouth is not None:
                    light = self.nearest_of(self.lights_at_mouth(mouth), ego_pose)
                if light is not None:
                    return True, light
            if inside:
                return True, None
        return False, None

    def ego_waypoint(self) -> Optional["carla.Waypoint"]:
        """Where the ego sits on the lane graph, or ``None`` if nowhere."""
        return self._map.get_waypoint(self._ego.get_location(), project_to_road=True)

    def _walked_through(self, waypoint: "carla.Waypoint") -> bool:
        """Whether the ego, at *waypoint* inside a junction, is on a lane of it
        that an earlier walk went through (:meth:`governing_light`): placed on
        the junction's lane onto the route, as the road ahead sent to the
        policy places it."""
        if not self.route_roads or not self._through:
            return False
        on_route = _on_the_route_through_a_junction(
            waypoint,
            self._ego,
            self.route_roads,
            self._config.traffic_light_sight_distance_m,
        )
        return (on_route.road_id, on_route.lane_id) in self._through

    def lanes_ahead(self, distance_m: float) -> List[Tuple[int, int]]:
        """``(road_id, lane_id)`` of the lanes up to the next junction.

        Walked rather than guessed, because a stop line sits on the lane it
        governs and the ego is often still on an earlier segment of road when
        it needs to know.  The walk stops at the junction it reaches -- the
        lane at the mouth may still carry the line, but nothing past it is ours
        to obey yet -- and reports nothing once the ego is already inside one.
        With :attr:`route_roads`, it goes on through each junction onto the
        route, up to *distance_m*: :meth:`governing_light` stops it at the
        first of them where a light stops the ego, this walk at none.

        A road that never reaches a junction ends the walk too, even with an
        unlimited *distance_m*: on a closed loop, where the walk comes back to a
        stretch of lane it has walked (the same road, lane section and lane, the
        same step of ``s``), and after :data:`_MAX_LANE_WALK_STEPS` steps
        whatever the road.
        """
        lanes: List[Tuple[int, int]] = []
        for stretch, _ in self._walk(distance_m, from_a_junction=False):
            _join(lanes, stretch)
        return lanes

    def _walk(
        self, distance_m: float, from_a_junction: bool = True
    ) -> Iterator[Tuple[List[Tuple[int, int]], Optional["carla.Waypoint"]]]:
        """:meth:`lanes_ahead`'s walk, a stretch at a time: the lanes walked
        up to each junction it meets, with the waypoint where it met it, and
        up to where it ends, with ``None``.  :attr:`_mouth` is the last
        junction it met, or ``None``.  It goes on past a junction, when asked
        for the next stretch,
        only into one that leads onto :attr:`route_roads`; the junction's lanes
        it walks are kept (:meth:`_walked_through`).  With *from_a_junction*,
        it starts from the ego inside a junction as well, on its lane onto the
        route."""
        self._mouth = None
        waypoint = self.ego_waypoint()
        if waypoint is None or (waypoint.is_junction and not from_a_junction):
            return
        roads = self.route_roads
        in_junction = bool(waypoint.is_junction)
        if in_junction and roads:
            waypoint = _on_the_route_through_a_junction(
                waypoint, self._ego, roads, distance_m
            )

        step = max(1.0, self._config.route_resolution_m)
        stretch = [(waypoint.road_id, waypoint.lane_id)]
        # Each step moves s along a lane by *step*, so a lap comes back to a
        # stretch of s already walked; the step just taken may share one.
        last = (
            waypoint.road_id,
            waypoint.section_id,
            waypoint.lane_id,
            int(waypoint.s // step),
        )
        walked = {last}
        travelled = 0.0
        steps = 0
        while travelled < distance_m and steps < _MAX_LANE_WALK_STEPS:
            options = waypoint.next(step)
            if not options:
                break
            waypoint = options[0]
            if roads and len(options) > 1:
                for way in options:
                    if _leads_onto(way, roads, step, distance_m - travelled):
                        waypoint = way
                        break
            travelled += step
            steps += 1
            here = (
                waypoint.road_id,
                waypoint.section_id,
                waypoint.lane_id,
                int(waypoint.s // step),
            )
            if here != last and here in walked:
                break
            walked.add(here)
            last = here
            lane = (waypoint.road_id, waypoint.lane_id)
            if not stretch or lane != stretch[-1]:
                stretch.append(lane)
            if waypoint.is_junction and not in_junction:
                # Where the walk met the junction, for `lights_at_mouth`.
                self._mouth = waypoint
                yield stretch, waypoint
                if not roads or not _leads_onto(
                    waypoint, roads, step, distance_m - travelled
                ):
                    return
                stretch = []
            in_junction = bool(waypoint.is_junction)
            if in_junction:
                self._through.add(lane)
        yield stretch, None

    def nearest_light_ahead(
        self, lanes: List[Tuple[int, int]], ego_pose: Pose
    ) -> Optional["carla.TrafficLight"]:
        """The nearest light on *lanes* whose stop line is still ahead of the ego.

        :meth:`lights_on_lanes` keys its index only by ``(road_id, lane_id)``,
        so a light whose stop line sits behind the ego on the current lane --
        or beyond the sight distance -- lands in the same bucket as one
        genuinely ahead, and a bucket holds its lights in CARLA's arbitrary
        actor order.  Ranking the candidates by longitudinal distance and
        dropping any already passed or out of sight is what turns "a light on
        our lane" back into "the light we are about to reach".
        """
        return self.nearest_of(self.lights_on_lanes(lanes), ego_pose, lanes)

    def nearest_of(
        self,
        lights: List["carla.TrafficLight"],
        ego_pose: Pose,
        lanes: Optional[List[Tuple[int, int]]] = None,
    ) -> Optional["carla.TrafficLight"]:
        """The nearest of *lights* whose stop line is ahead and within sight;
        see :meth:`nearest_light_ahead`."""
        sight = self._config.traffic_light_sight_distance_m
        nearest: Optional["carla.TrafficLight"] = None
        nearest_distance = float("inf")
        for light in lights:
            distance = self.light_distance(light, ego_pose, lanes)
            if distance < 0.0 or distance > sight:
                continue
            if distance < nearest_distance:
                nearest, nearest_distance = light, distance
        return nearest

    def lights_on_lanes(
        self, lanes: List[Tuple[int, int]]
    ) -> List["carla.TrafficLight"]:
        """Lights whose stop lines lie on *lanes*.

        The index is keyed by ``(road_id, lane_id)`` alone, so a lane's bucket
        can hold a light behind the ego or beyond the horizon, in CARLA's
        arbitrary actor order.  :meth:`nearest_light_ahead` is what filters and
        ranks these candidates by their stop-line position relative to the ego.
        """
        if not lanes:
            return []
        index = self.stop_lines_by_lane()
        found: List["carla.TrafficLight"] = []
        for lane in lanes:
            found.extend(index.get(lane, []))
        return found

    def lights_at_mouth(self, mouth: "carla.Waypoint") -> List["carla.TrafficLight"]:
        """Lights whose stop line meets the junction at *mouth*, for the lane
        the ego arrives on.

        A stop line is matched by where it is, not by the lane it is on: one
        of the light's stop lines (walked to its junction's mouth, as
        :meth:`stop_line_points` gives them) lies within
        :data:`_MOUTH_MATCH_M` of *mouth* along the ego's heading and
        :data:`_MOUTH_LATERAL_M` across it -- the same approach, on this lane
        or one beside it -- and its stop waypoint points within
        :data:`_MOUTH_MATCH_DEG` of the way *mouth* does.  The heading is what
        keeps out the junction's other approaches, whose mouths can be as
        close at a small junction.
        """
        lights = {
            int(light.id): light
            for bucket in self.stop_lines_by_lane().values()
            for light in bucket
        }
        # The mouth's frame, the same for every light: worked out once.
        frame = _mouth_frame(mouth)
        return [
            light for light in lights.values() if self._at_mouth(light, mouth, frame)
        ]

    def _at_mouth(
        self,
        light: "carla.TrafficLight",
        mouth: "carla.Waypoint",
        frame: Optional[Tuple[Pose, float]] = None,
    ) -> List[npt.NDArray[np.float64]]:
        """Those of *light*'s stop points that meet the junction at *mouth*
        (:meth:`lights_at_mouth`'s match).  *frame* is :func:`_mouth_frame`
        of *mouth*, when it is worked out already."""
        points = self.stop_line_points(light)
        if not points:
            return []
        at_mouth, yaw = _mouth_frame(mouth) if frame is None else frame
        # Along and across the mouth's heading, in its own frame.
        offsets = at_mouth.transform_points(np.stack(points))[:, :2]
        matched: List[npt.NDArray[np.float64]] = []
        for point, (along, across), stop_yaw in zip(
            points, offsets.tolist(), self._stop_line_yaws.get(int(light.id), [])
        ):
            turn = math.degrees(abs(normalize_angle_rad(stop_yaw - yaw)))
            near = abs(along) <= _MOUTH_MATCH_M and abs(across) <= _MOUTH_LATERAL_M
            if near and turn <= _MOUTH_MATCH_DEG:
                matched.append(point)
        return matched

    def light_stops(self, light: "carla.TrafficLight") -> List["carla.Waypoint"]:
        """Where *light* stops the traffic: one waypoint on each lane it stops.

        The lanes its OpenDRIVE signal names, as CARLA builds the trigger
        boxes the traffic stops at and as the scenario's lights are matched to
        their Lanelet2 elements (:func:`~..utils.light_lanes.signal_stop_lanes`):
        the action that turns a light red and the ego that stops for it must
        mean the same light.  The simulator's stop waypoints need not lie on
        those lanes -- mini-carla puts a far-side head's on the lane nearest
        the head, past the junction the light governs -- so a light is looked
        up by its stop waypoints only where its signal names no lane, or no
        OpenDRIVE road network is loaded.

        Each lane is named once, the first of its waypoints kept: a
        ``<signal>`` and its ``<signalReference>`` elements often name the same
        approach lane (most signals of CARLA's Town maps do), as the
        simulator's stop waypoints do not.

        The signal's waypoints are cached by the light's actor id: lights do
        not move.  The stop waypoints are asked for at each call, as before;
        the two callers cache what they make of them.
        """
        key = int(light.id)
        cached = self._light_stops.get(key)
        if cached is None:
            cached = []
            seen: Set[Tuple[int, Optional[int], int]] = set()
            signals = self._signal_lanes()
            lanes: Tuple[Tuple[str, int, float], ...] = ()
            if signals:
                try:
                    lanes = signals.get(str(light.get_opendrive_id()), ())
                except (RuntimeError, AttributeError):
                    logger.debug("get_opendrive_id() unavailable", exc_info=True)
            for road_id, lane_id, s in lanes:
                try:
                    waypoint = self._map.get_waypoint_xodr(int(road_id), lane_id, s)
                except (RuntimeError, AttributeError, ValueError):
                    logger.debug("get_waypoint_xodr() unavailable", exc_info=True)
                    waypoint = None
                if waypoint is not None:
                    lane = _lane_key(waypoint)
                    if lane not in seen:
                        seen.add(lane)
                        cached.append(waypoint)
            self._light_stops[key] = cached
        return cached if cached else stop_waypoints(light)

    def _signal_lanes(self) -> Dict[str, Tuple[Tuple[str, int, float], ...]]:
        """The lanes each OpenDRIVE signal of the run's road network stops;
        empty when no network is loaded."""
        from ..coordinate.map_manager import MapManager  # noqa: PLC0415
        from ..utils.light_lanes import signal_stop_lanes_of  # noqa: PLC0415

        try:
            network = MapManager.get_instance().road_network
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
            return {}
        return signal_stop_lanes_of(network)

    def stop_lines_by_lane(
        self,
    ) -> Dict[Tuple[int, int], List["carla.TrafficLight"]]:
        """Which light governs which lane, built once -- lights do not move."""
        if self._stop_lines is None:
            index: Dict[Tuple[int, int], List["carla.TrafficLight"]] = {}
            for actor in self._world.get_actors().filter("traffic.traffic_light*"):
                light = cast("carla.TrafficLight", actor)
                for waypoint in self.light_stops(light):
                    key = (waypoint.road_id, waypoint.lane_id)
                    index.setdefault(key, []).append(light)
            self._stop_lines = index
        return self._stop_lines

    def light_distance(
        self,
        light: Optional["carla.TrafficLight"],
        ego_pose: Pose,
        lanes: Optional[List[Tuple[int, int]]] = None,
    ) -> float:
        """Distance the ego still has to travel before the stop line.

        Measured **along the ego's heading**, not as a straight line, and
        negative once the line is behind.  The difference matters: a Euclidean
        distance starts growing again the moment the ego crosses the line, so a
        policy reading it cannot tell "1 m to go" from "1 m past", and a policy
        that correctly stops just inside the trigger volume is told forever
        that there is a line ahead which it has in fact already crossed.

        Measured to the stop lines on the ego's own lane: those whose
        ``(road_id, lane_id)`` is among *lanes* -- by default the lanes the
        last :meth:`governing_light` walked.  A light governs every lane of
        its approach, and at a skewed junction a neighbouring lane's mouth can
        be metres nearer than the ego's.  When none of the light's stop lines
        lies on those lanes, the ones that meet the junction the walk reached
        are taken (a light found there, #3510); when none does either, the
        light has no stop line for the ego and the answer is
        :data:`NO_STOP_LINE_M`, not the nearest of another approach's lines
        (:meth:`stops_walked_lanes`).  Only when no walk ran (a zero sight distance, the ego inside a junction or
        off the road), or the light's stop points name no lane (its own
        position, for want of stop waypoints), are all of them taken.
        """
        if light is None:
            return NO_STOP_LINE_M
        points = self._points_for_walk(light, lanes)
        if not points:
            return NO_STOP_LINE_M

        # +x in the rig frame is straight ahead.
        longitudinal = ego_pose.inverse().transform_points(np.stack(points))[:, 0]
        ahead = longitudinal[longitudinal >= 0.0]
        if len(ahead):
            return float(ahead.min())
        # All behind: report the nearest of those, so the value stays continuous
        # as the ego crosses the line.
        return float(longitudinal.max())

    def stops_walked_lanes(self, light: "carla.TrafficLight") -> bool:
        """Whether *light* stops the ego on the lanes the last walk visited.

        True when one of its stop lines lies on those lanes or meets the
        junction the walk reached (:meth:`lights_at_mouth`), and whenever
        there is nothing to judge by: no walk ran, or the light's stop points
        name no lane.  The renderer asks this of the light CARLA's trigger
        volume gives it after a walk that found none.  A far-side head can
        have its trigger volume on the lane *leaving* its junction, past which
        the ego drives on green -- its OpenDRIVE signal stops the oncoming
        approach, not the ego -- and a walk from there finds no line of it
        ahead: obeying it holds the ego at a line it has already crossed, for
        good.
        """
        return bool(self._points_for_walk(light, None))

    def _points_for_walk(
        self,
        light: "carla.TrafficLight",
        lanes: Optional[List[Tuple[int, int]]],
    ) -> List[npt.NDArray[np.float64]]:
        """The stop points of *light* the ego is measured to: see
        :meth:`light_distance`.  Empty when none stops the ego."""
        points = self.stop_line_points(light)
        if not points:
            return []
        on_lanes = lanes if lanes is not None else self._lanes
        stop_lanes = self._stop_line_lanes.get(int(light.id), [])
        if not on_lanes or not stop_lanes:
            return points
        own = [point for point, lane in zip(points, stop_lanes) if lane in on_lanes]
        if own:
            return own
        if self._mouth is not None:
            return self._at_mouth(light, self._mouth)
        return []

    def stop_line_points(
        self, light: "carla.TrafficLight"
    ) -> List[npt.NDArray[np.float64]]:
        """Where a vehicle should stop for *light*, in the local frame.

        Not the stop waypoints themselves, which sit further back than the line
        a driver aims at -- upstream measured them a median of 5.5 m upstream
        of the junction they govern on ``Town10HD_Opt``.  A policy told to stop
        there hesitates most of a car-and-a-half short of the mouth.  So each
        stop waypoint is walked forward to the mouth of its junction and that
        is the point reported.

        Cached by the light's actor id: lights and junctions do not move, and
        this walks the lane graph half a metre at a time.  The
        ``(road_id, lane_id)`` of each point's stop waypoint is cached beside
        it, for :meth:`light_distance`.
        """
        key = int(light.id)
        cached = self._stop_line_points.get(key)
        if cached is None:
            waypoints = self.light_stops(light)
            cached = [
                to_local_pose(junction_mouth(waypoint).transform).position
                for waypoint in waypoints
            ]
            lanes = [(waypoint.road_id, waypoint.lane_id) for waypoint in waypoints]
            yaws = [
                math.radians(waypoint.transform.rotation.yaw) for waypoint in waypoints
            ]
            if not cached:
                # No stop waypoints: the light's own position is the best
                # available answer, on no lane in particular.
                cached = [to_local_pose(light.get_transform()).position]
            self._stop_line_points[key] = cached
            self._stop_line_lanes[key] = lanes
            self._stop_line_yaws[key] = yaws
        return cached
