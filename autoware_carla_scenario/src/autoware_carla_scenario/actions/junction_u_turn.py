"""Turn a vehicle round in the junction ahead: the Turn at Junction card's ``u_turn``.

:class:`JunctionUTurnAction` is what ``TurnAction(direction=U_TURN)`` makes
(#3608): a :class:`~.u_turn.UTurnAction` -- a trajectory run along a path
laid when it fires, the vehicle placed along it at a speed with its turn
indicator on -- whose path (:func:`junction_u_turn_plan`) goes on along the
vehicle's lane to the end of its approach lane (where the U-turn starts), then
turns round in the junction:

* through a **U-turn lanelet the map has** there: a run of junction lanelets
  from the approach lane whose heading turns round along it (summed and
  net: a loop does not), whichever road it leads onto
  (:meth:`~autoware_carla_scenario.route.geometry.MapFeatures.u_turn_paths`),
  one onto a lane running back beside the approach lane -- the road's own
  other way -- before any other;
* else along a **turn of bounded curvature** laid there
  (:func:`~.u_turn.u_turn_path`, Dubins' LSL or RSR path) from the end of the
  approach lane to the lane running the other way abreast of it -- which must
  run back beside the approach lane
  (:meth:`~autoware_carla_scenario.route.geometry.MapFeatures.back_beside_problem`)
  -- keeping to the road's lanelets (the junction's among them) and crossing
  no barrier;

and then along the lane it turned round onto for a distance.  Where neither
is possible the run is refused, saying why.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Union

from ..conditions.base import BaseCondition
from ..control_domain import ControlDomain
from ..entity_role import EntityRole
from ..route.geometry import (
    _U_TURN_PROBES_M,
    U_TURN_ACROSS_MAX_M,
    U_TURN_FAR_M,
    U_TURN_MIN_DEG,
)
from ..trajectory.model import MapPose, Trajectory, TrajectoryVertex
from ..traffic import TurnDirection
from .base import TickTiming
from .turn import (
    DEFAULT_U_TURN_DISTANCE_AFTER_M,
    DEFAULT_U_TURN_SPEED_MS,
    TurnAction,
    check_turn_distances,
)
from .u_turn import (
    LANE_STEP_M,
    MAX_LANE_HEADING_DEG,
    MIN_RADIUS_M,
    OFF_ROAD_TOLERANCE_M,
    OppositeLane,
    UTurnAction,
    UTurnPath,
    _ground_at,
    _is_ego,
    _width_of,
    barrier_on,
    drivable_lanelets,
    off_road,
    require_road,
    u_turn_path,
)

if TYPE_CHECKING:
    import typesafe_carla.carla as carla
    from lanelet2.core import ConstLanelet

    from ..route.geometry import MapFeatures

logger = logging.getLogger(__name__)

__all__ = [
    "JunctionUTurnAction",
    "JunctionUTurnPlan",
    "junction_u_turn_plan",
]


@dataclass(frozen=True)
class JunctionUTurnPlan:
    """Where a vehicle turns round in the junction ahead, and along what.

    Attributes:
        approach_id: The approach lane's lanelet: the last before the
            junction, at whose end the U-turn starts.
        lanes: The lanelets from the vehicle's to the approach lane, in
            order.
        mapped: Whether the turn is the map's U-turn lanelets (else a laid
            turn).
        junction_ids: Those lanelets, in order (none for a laid turn).
        exit_id: The lanelet the turn ends on: for the map's lanelets, the
            road lanelet they lead onto, whichever road that is (one running
            back beside the approach lane, the road's own other way, when
            one of them does); for a laid turn, the lane running the other
            way abreast of the approach lane's end.
        exit_s: How far along it (m) the turn ends.
        side: Which side of the approach lane the exit is on (``left`` in
            right-hand traffic).
        points: ``(x, y, yaw)`` of the turn in the map frame, from the end
            of the approach lane to its end on the exit lanelet.
        turn: The laid turn (``None`` for the map's lanelets).
    """

    approach_id: int
    lanes: tuple[int, ...]
    mapped: bool
    junction_ids: tuple[int, ...]
    exit_id: int
    exit_s: float
    side: str
    points: list[tuple[float, float, float]]
    turn: Optional[UTurnPath]


def _approach(
    features: "MapFeatures",
    lanelet: "ConstLanelet",
    s: float,
    search_distance: float,
    where: str,
) -> list["ConstLanelet"]:
    """The lanelets from *lanelet* (the vehicle on it *s* metres along) on to
    the approach lane of the next junction, straight on at forks.

    Raises:
        ValueError: *lanelet* is in a junction, or no junction comes within
            *search_distance* metres (or before the lane ends).
    """
    if features.is_junction(lanelet):
        raise ValueError(
            f"u_turn: {where} is in a junction already; a junction U-turn "
            "starts from the lane leading into one"
        )
    lanes = [lanelet]
    ahead = features.length(lanelet) - s
    while not any(features.is_junction(ll) for ll in features.following(lanes[-1])):
        onward = features.straightest_following(lanes[-1])
        if onward is None:
            raise ValueError(
                f"u_turn: the lane ahead of {where} ends (lanelet "
                f"{int(lanes[-1].id)}) before any junction"
            )
        if ahead > search_distance or any(int(onward.id) == int(p.id) for p in lanes):
            raise ValueError(
                f"u_turn: no junction within search_distance={search_distance:g} m "
                f"ahead of {where}"
            )
        nxt: "ConstLanelet" = onward
        lanes.append(nxt)
        ahead += features.length(nxt)
    if ahead > search_distance:
        raise ValueError(
            f"u_turn: no junction within search_distance={search_distance:g} m "
            f"ahead of {where}"
        )
    return lanes


def _with_headings(
    points: list[tuple[float, float]],
) -> list[tuple[float, float, float]]:
    """*points*, duplicates dropped, each with the heading of the segment
    from it (the last, of the one into it)."""
    kept: list[tuple[float, float]] = []
    for point in points:
        if (
            not kept
            or math.hypot(point[0] - kept[-1][0], point[1] - kept[-1][1]) > 1e-6
        ):
            kept.append(point)
    out: list[tuple[float, float, float]] = []
    for i, (x, y) in enumerate(kept):
        if i + 1 < len(kept):
            nx, ny = kept[i + 1]
            yaw = math.atan2(ny - y, nx - x)
        elif i > 0:
            px, py = kept[i - 1]
            yaw = math.atan2(y - py, x - px)
        else:
            yaw = 0.0
        out.append((x, y, yaw))
    return out


def _side_of(x: float, y: float, heading: float, px: float, py: float) -> str:
    """Which side of a pose at ``(x, y)`` facing *heading* ``(px, py)`` is."""
    cross = math.cos(heading) * (py - y) - math.sin(heading) * (px - x)
    return "left" if cross > 0.0 else "right"


def _mapped(
    features: "MapFeatures",
    approach: "ConstLanelet",
) -> Optional[tuple[list["ConstLanelet"], "ConstLanelet"]]:
    """The map's U-turn from the end of *approach*, or ``None``.

    Of the paths that turn round there
    (:meth:`~..route.geometry.MapFeatures.u_turn_paths`, shortest first), one
    onto the road's own other way before a side road forking back as
    sharply: onto a lane running back beside the approach lane
    (:meth:`~..route.geometry.MapFeatures.across_back_beside`), on the side
    its opposite traffic keeps to when the map tells it
    (:meth:`~..route.geometry.MapFeatures.traffic_side`), the nearest across,
    then the shortest; only when none is, the shortest of them all."""
    found = features.u_turn_paths(approach)
    if not found:
        return None
    offside = features.traffic_side()
    beside: list[tuple[float, int]] = []
    for index, (_path, leaving) in enumerate(found):
        across = features.across_back_beside(approach, leaving)
        if across is None:
            continue
        if offside is not None and ("left" if across > 0.0 else "right") != offside:
            continue
        beside.append((abs(across), index))
    return found[min(beside)[1] if beside else 0]


def _laid(
    features: "MapFeatures",
    approach: "ConstLanelet",
    width: float,
    radius: Optional[float],
) -> tuple[UTurnPath, OppositeLane]:
    """The turn of bounded curvature from the end of *approach* to the lane
    running the other way abreast of it.

    Raises:
        ValueError: Saying why there is none: no lane the other way next
            to the road (a one-way road, or one beyond a median), one that
            is no road, no room for the vehicle (or
            at *radius*), or a turn that leaves the road or crosses a
            barrier.
    """
    from ..trajectory.relative_lane import (  # noqa: PLC0415
        _arc,
        _centreline,
        _end_heading,
        _heading_at,
        _point_at,
    )

    points = _centreline(approach)
    length = features.length(approach)
    x, y = points[-1]
    heading = _end_heading(approach)
    where = f"the end of the approach lane (lanelet {int(approach.id)})"
    px, py = _point_at(points, max(0.0, length - _U_TURN_PROBES_M[0]))
    found = features.opposite_abreast(approach, px, py)
    if found is None:
        beyond = features.lane_back_beside(approach)
        if beyond is not None:
            far, across = beyond
            raise ValueError(
                f"u_turn: {where} has no lane running the other way next to "
                f"it: the nearest, lanelet {int(far.id)}, is {across:.1f} m "
                "across, beyond a median: a turn is laid only onto the lane "
                "next to the road, and no U-turn lanelet of the map crosses "
                "the median here"
            )
        further = features.lane_back_beside(approach, U_TURN_FAR_M)
        if further is not None:
            far, across = further
            raise ValueError(
                f"u_turn: {where} has no lane running back beside it within "
                f"{U_TURN_ACROSS_MAX_M:g} m: the nearest running the other way, "
                f"lanelet {int(far.id)}, is {across:.1f} m across, further than "
                "a U-turn is recognised"
            )
        other_way = features.nearest_other_way(approach)
        if other_way is not None:
            odd, why = other_way
            raise ValueError(
                f"u_turn: {where} has no lane running back beside it: the "
                f"nearest running the other way, lanelet {int(odd.id)}, {why}"
            )
        raise ValueError(
            f"u_turn: {where} has no lane running the other way within "
            f"{U_TURN_FAR_M:g} m of it (a one-way road): nothing to turn round "
            "into"
        )
    other, side = found
    require_road(features, other, f"the opposite lane, lanelet {int(other.id)}")
    problem = features.back_beside_problem(approach, other)
    if problem:
        # A sanity check on the lane to lay the turn onto: it refuses, which
        # is safe, and says which part failed.
        raise ValueError(
            f"u_turn: lanelet {int(other.id)}, the lane beside {where}, "
            f"{problem}: no turn is laid onto it"
        )
    other_points = _centreline(other)
    s, _t = _arc(other, x, y)
    ex, ey = _point_at(other_points, s)
    eyaw = _heading_at(other_points, s)
    sign = 1.0 if side == "left" else -1.0
    lateral = (ex - x) * -sign * math.sin(heading) + (ey - y) * sign * math.cos(heading)
    needs = max(width, 2.0 * MIN_RADIUS_M)
    if lateral < needs:
        raise ValueError(
            f"u_turn: no room to turn round at {where}: the opposite lane's "
            f"centreline is {lateral:.3f} m across, the vehicle needs >= "
            f"{needs:.3f} m; a three-point turn is not supported"
        )
    turn = u_turn_path((x, y, heading), (ex, ey, eyaw), side, radius, across=lateral)
    reach = max(math.hypot(qx - x, qy - y) for qx, qy, _yaw in turn.points)
    worst, (qx, qy) = off_road(
        turn.points, drivable_lanelets(features, approach, x, y, reach + 1.0)
    )
    if worst > OFF_ROAD_TOLERANCE_M:
        raise ValueError(
            f"u_turn: the turn from {where} would leave the road ({worst:.3f} m "
            f"off every lanelet at ({qx:.2f}, {qy:.2f})): the junction has no "
            "room to turn round in"
        )
    crossed = barrier_on(features, turn.points, _ground_at(approach, x, y))
    if crossed is not None:
        raise ValueError(
            f"u_turn: the turn from {where} would cross a barrier at "
            f"({crossed[0]:.2f}, {crossed[1]:.2f}) (a kerb, a road border, a "
            "fence, a guard rail or a wall)"
        )
    opposite = OppositeLane(
        lanelet_id=int(other.id),
        side=side,
        s=s,
        x=ex,
        y=ey,
        yaw=eyaw,
        gap=0.0,
        across=lateral,
        lateral=lateral,
    )
    return turn, opposite


def junction_u_turn_plan(
    features: "MapFeatures",
    lanelet: "ConstLanelet",
    x: float,
    y: float,
    *,
    width: float,
    radius: Optional[float] = None,
    search_distance: float = 200.0,
) -> JunctionUTurnPlan:
    """How a vehicle at ``(x, y)`` on *lanelet* turns round in the junction
    ahead.

    Along its lane, straight on at forks, to the approach lane of the next
    junction within *search_distance* metres; from its end through the
    map's U-turn lanelets there (the shortest), else along a turn of
    *radius* (the largest that fits, ``None``) laid to the lane running the
    other way abreast of it, for a vehicle *width* metres wide.

    Raises:
        ValueError: Saying why it cannot turn round there: *lanelet* is no
            road or is in a junction, no junction ahead, and -- with no
            U-turn lanelet there -- why no turn can be laid (no lane the
            other way, no room for the vehicle or *radius*, a turn off the
            road or across a barrier).
    """
    from ..trajectory.relative_lane import _arc, _centreline  # noqa: PLC0415

    where = f"lanelet {int(lanelet.id)} at ({x:.2f}, {y:.2f})"
    require_road(features, lanelet, where)
    s, _t = _arc(lanelet, x, y)
    lanes = _approach(features, lanelet, s, search_distance, where)
    approach = lanes[-1]
    lane_ids = tuple(int(ll.id) for ll in lanes)
    mapped = _mapped(features, approach)
    if mapped is not None:
        path, leaving = mapped
        joined: list[tuple[float, float]] = []
        for each in path:
            joined.extend(_centreline(each))
        joined.append(_centreline(leaving)[0])
        points = _with_headings(joined)
        from ..trajectory.relative_lane import (  # noqa: PLC0415
            _end_heading,
            _start_heading,
        )

        # Facing the way the lane it turns onto goes, not its last chord.
        lx, ly, _yaw = points[-1]
        points[-1] = (lx, ly, _start_heading(leaving))
        ax, ay = _centreline(approach)[-1]

        side = _side_of(ax, ay, _end_heading(approach), points[-1][0], points[-1][1])
        return JunctionUTurnPlan(
            approach_id=int(approach.id),
            lanes=lane_ids,
            mapped=True,
            junction_ids=tuple(int(ll.id) for ll in path),
            exit_id=int(leaving.id),
            exit_s=0.0,
            side=side,
            points=points,
            turn=None,
        )
    try:
        turn, opposite = _laid(features, approach, width, radius)
    except ValueError as error:
        turning = features.turning_back_paths(approach)
        named = ""
        if turning:
            path, degrees = turning[0]
            ids = ", ".join(str(int(ll.id)) for ll in path)
            if degrees >= U_TURN_MIN_DEG:
                # Turned that far without turning round: a loop.
                named = (
                    f": its lanelet {ids} turns by {degrees:.0f} degrees, a "
                    "loop that does not end facing back"
                )
            else:
                named = (
                    f": its lanelet {ids} turns back by {degrees:.0f} degrees, "
                    f"short of the {U_TURN_MIN_DEG:g} a U-turn turns"
                )
        raise ValueError(
            f"{error} (the junction ahead has no U-turn lanelet from lanelet "
            f"{int(approach.id)} either{named})"
        ) from error
    return JunctionUTurnPlan(
        approach_id=int(approach.id),
        lanes=lane_ids,
        mapped=False,
        junction_ids=(),
        exit_id=opposite.lanelet_id,
        exit_s=opposite.s,
        side=opposite.side,
        points=list(turn.points),
        turn=turn,
    )


def _resampled(
    points: list[tuple[float, float]], start: float, step: float
) -> list[tuple[float, float, float]]:
    """Points of the polyline *points* every *step* metres from arc length
    *start* on (not at it), and its end, each with the heading there."""
    from ..trajectory.relative_lane import _heading_at, _point_at  # noqa: PLC0415

    total = math.fsum(
        math.hypot(bx - ax, by - ay) for (ax, ay), (bx, by) in zip(points, points[1:])
    )
    out: list[tuple[float, float, float]] = []
    at = start + step
    while at < total - 1e-6:
        px, py = _point_at(points, at)
        out.append((px, py, _heading_at(points, at)))
        at += step
    if total - start > 1e-6:
        ex, ey = points[-1]
        out.append((ex, ey, _heading_at(points, total)))
    return out


class JunctionUTurnAction(TurnAction, UTurnAction):
    """Turn a vehicle round in the junction ahead, at *speed* m/s.

    What ``TurnAction(direction=TurnDirection.U_TURN)`` makes (the Turn at
    Junction card's ``direction: u_turn``), and made so; a
    :class:`~.u_turn.UTurnAction` in all but its path.

    **Path.**  Laid when the run starts, from where the vehicle then stands
    (:func:`junction_u_turn_plan`): along its lane's centreline to the end of
    the approach lane of the next junction within *search_distance* metres
    (straight on at forks; the U-turn starts there), then through the map's
    U-turn lanelets from it -- a run of junction lanelets whose heading
    turns by at least ``U_TURN_MIN_DEG`` along it, summed and net (a loop
    does not), whichever road it leads onto; one onto the road's own other
    way, running back beside the approach lane, before a side road forking
    back -- or, where the map has none, along a turn
    of *radius* (two arcs and a straight leg, at most ``1 / radius``
    curvature; the largest that fits by default, half the distance across to
    the opposite lane's centreline) from the approach lane's end to that
    lane abreast of it, facing the way it goes; then on along the lane it
    turned round onto for *distance_after* metres.

    **Refused** when the run starts (a ``ValueError`` saying why): a vehicle
    on a lanelet that is no road, in a junction already, or not running
    along its lane; no junction within *search_distance*; and, where the map
    has no U-turn lanelet there, a road with no lane the other way (one-way),
    no room for the vehicle (the opposite lane's centreline less than its
    width across, or ``2 * MIN_RADIUS_M``), a *radius* the junction has no
    room for (turning round at ``r`` takes ``2 r`` across: a three-point turn
    is not supported), or a turn that would leave the road's lanelets or
    cross a barrier; an exit lane that ends before *distance_after*.

    **Motion, end, who.**  As a :class:`~.u_turn.UTurnAction`'s: placed along
    the path at *speed*, the indicator towards the turn on, stopped at the
    end; another vehicle than the ego (the ego is refused when the action is
    made, and named through a selector, when it runs).

    Args:
        entity_name: ``role_name`` of the vehicle.
        direction: :attr:`TurnDirection.U_TURN` (the only one taken).
        condition, timing, label, once, overrides: As :class:`TurnAction`'s.
        search_distance: How far ahead (m) to look for the junction.
        waypoint_step, post_junction_distance: Checked as
            :class:`TurnAction`'s; not read.
        speed: How fast (m/s), > 0.
        radius: The laid turn's radius (m), at least
            :data:`~.u_turn.MIN_RADIUS_M`; ``None`` the largest that fits.
        distance_after: How far (m) to go on after the turn, >= 0.

    Raises:
        ValueError: A *direction* that is not ``U_TURN``, *entity_name*
            naming the ego, or any argument :class:`TurnAction` or
            :class:`~.u_turn.UTurnAction` refuses.
    """

    _junction_plan: Optional[JunctionUTurnPlan]

    def __init__(
        self,
        entity_name: Union[EntityRole, str],
        direction: TurnDirection = TurnDirection.U_TURN,
        condition: Optional[BaseCondition] = None,
        timing: TickTiming = TickTiming.PRE_TICK,
        *,
        label: str = "turn",
        once: bool = True,
        overrides: bool = False,
        search_distance: float = 200.0,
        waypoint_step: float = 2.0,
        post_junction_distance: float = 20.0,
        speed: float = DEFAULT_U_TURN_SPEED_MS,
        radius: Optional[float] = None,
        distance_after: float = DEFAULT_U_TURN_DISTANCE_AFTER_M,
    ) -> None:
        from ..enum_settings import enum_setting  # noqa: PLC0415

        chosen = enum_setting("direction", TurnDirection, direction)
        if chosen is not TurnDirection.U_TURN:
            raise ValueError(
                f"JunctionUTurnAction: direction must be U_TURN, not {chosen.name}"
            )
        check_turn_distances(search_distance, waypoint_step, post_junction_distance)
        if _is_ego(entity_name):
            raise ValueError(
                f"TurnAction: '{entity_name}' is the ego; a U-turn at a junction "
                "is for another vehicle"
            )
        UTurnAction.__init__(
            self,
            entity_name,
            speed,
            condition,
            timing,
            label=label,
            once=once,
            overrides=overrides,
            radius=radius,
            distance_after=distance_after,
        )
        self._direction = TurnDirection.U_TURN
        self._search_distance = float(search_distance)
        self._waypoint_step = float(waypoint_step)
        self._post_junction_distance = float(post_junction_distance)
        self._junction_plan = None

    @property
    def junction_plan(self) -> Optional[JunctionUTurnPlan]:
        """Where the run under way (or the last) turns round; ``None``
        before one starts."""
        return self._junction_plan

    # TurnAction comes first in the bases, so what both define is
    # UTurnAction's here.

    def _control_claims(self) -> list[tuple[str, ControlDomain]]:
        """As a :class:`~.u_turn.UTurnAction`'s: its movement and its
        indicators."""
        return UTurnAction._control_claims(self)

    def execute(self, world: "carla.World") -> None:
        """As a :class:`~.u_turn.UTurnAction`'s: one tick along the path, a
        run starting laying it afresh."""
        UTurnAction.execute(self, world)

    def _run_trajectory(self, actor: "carla.Actor") -> Trajectory:
        """The trajectory this run turns *actor* round along, from where it is.

        Raises:
            ValueError: Why it cannot turn round in the junction ahead (see
                the class).
        """
        from ..coordinate.map_manager import MapManager  # noqa: PLC0415
        from ..coordinate.poses import CarlaWorldPose  # noqa: PLC0415
        from ..coordinate.transform import carla_xy_to_map  # noqa: PLC0415
        from ..trajectory.relative_lane import (  # noqa: PLC0415
            _arc,
            _centreline,
            _heading_at,
            _point_at,
            advance_along_lane,
            reference_lane_pose_of,
        )

        manager = MapManager.get_instance()
        here = CarlaWorldPose.from_carla_transform(actor.get_transform())
        x, y = carla_xy_to_map(here.x, here.y, manager.mgrs_offset)
        heading = -math.radians(here.yaw)
        lane = reference_lane_pose_of(here)
        layer = manager.lanelet_map.laneletLayer
        lanelet = layer[lane.lanelet_id]
        off_lane = abs(math.degrees(lane.heading))
        if off_lane > MAX_LANE_HEADING_DEG:
            raise ValueError(
                f"{self.label}: '{self._entity_name}' is not running along its "
                f"lane, lanelet {lane.lanelet_id} ({off_lane:.0f} degrees off, "
                f"more than {MAX_LANE_HEADING_DEG:g}): nothing to turn round from"
            )
        try:
            plan = junction_u_turn_plan(
                manager.features,
                lanelet,
                x,
                y,
                width=_width_of(actor),
                radius=self._radius,
                search_distance=self._search_distance,
            )
        except ValueError as error:
            raise ValueError(f"{self.label}: '{self._entity_name}': {error}") from error
        self._junction_plan = plan
        self._path = plan.turn
        ex, ey, eyaw = plan.points[-1]
        sx, sy, _syaw = plan.points[0]
        self._opposite = OppositeLane(
            lanelet_id=plan.exit_id,
            side=plan.side,
            s=plan.exit_s,
            x=ex,
            y=ey,
            yaw=eyaw,
            gap=0.0,
            across=math.hypot(ex - sx, ey - sy),
            lateral=math.hypot(ex - sx, ey - sy),
        )
        # Along the lane to the end of the approach lane.
        along: list[tuple[float, float]] = []
        for index, lanelet_id in enumerate(plan.lanes):
            points = _centreline(layer[lanelet_id])
            if index == 0:
                s, _t = _arc(layer[lanelet_id], x, y)
                along.append(_point_at(points, s))
                total = 0.0
                for (ax, ay), (bx, by) in zip(points, points[1:]):
                    total += math.hypot(bx - ax, by - ay)
                    if total > s + 1e-6:
                        along.append((bx, by))
            else:
                along.extend(points)
        vertices = [TrajectoryVertex(MapPose(x, y, heading))]
        lane_points = [(px, py) for px, py, _yaw in _with_headings(along)]
        for px, py, yaw in _resampled(lane_points, 0.0, LANE_STEP_M):
            vertices.append(TrajectoryVertex(MapPose(px, py, yaw)))
        # The turn (its first point is the approach lane's end).
        for px, py, yaw in plan.points[1:]:
            vertices.append(TrajectoryVertex(MapPose(px, py, yaw)))
        # On along the lane it turned round onto.
        from .u_turn import _stations  # noqa: PLC0415

        for station in _stations(self._distance_after):
            try:
                lanelet_id, s = advance_along_lane(
                    manager.lanelet_map,
                    manager.routing_graph,
                    plan.exit_id,
                    plan.exit_s,
                    station,
                )
            except ValueError as error:
                raise ValueError(
                    f"{self.label}: the lane '{self._entity_name}' turns round "
                    f"onto (lanelet {plan.exit_id}) ends less than {station:g} m "
                    f"after the turn, short of distance_after_m="
                    f"{self._distance_after:g}: shorten distance_after_m ({error})"
                ) from error
            points = _centreline(layer[lanelet_id])
            px, py = _point_at(points, s)
            vertices.append(TrajectoryVertex(MapPose(px, py, _heading_at(points, s))))
        logger.info(
            "%s: '%s' turns round at the end of lanelet %d %s onto lanelet %d",
            self.label,
            str(self._entity_name),
            plan.approach_id,
            (
                f"through the map's U-turn lanelets {list(plan.junction_ids)}"
                if plan.mapped
                else f"along a laid turn of radius {plan.turn.radius:.2f} m"
                if plan.turn is not None
                else "along a laid turn"
            ),
            plan.exit_id,
        )
        return Trajectory(self.label, vertices)
