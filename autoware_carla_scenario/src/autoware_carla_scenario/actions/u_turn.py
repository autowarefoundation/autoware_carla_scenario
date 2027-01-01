"""Turn a vehicle round mid-block: across the centre line into the opposite lane.

:class:`UTurnAction` is a :class:`~._trajectory_run.TrajectoryRun` along a
path laid when it fires, from where the vehicle stands: a turn of bounded
curvature (:func:`u_turn_path`) from its lane to the centreline of the
opposite-direction lane abreast of it, facing the other way, and then along
that lane for a distance.  The vehicle is placed along it (``POSITION``
mode) at the given speed, with its turn indicator on towards the turn.  In a
scenario document it is the U-Turn card (``type: u_turn``).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Union

from ..action_state import ActionState
from ..conditions.base import BaseCondition
from ..control_domain import ControlDomain, movement_of
from ..coordinate.poses import CarlaWorldPose
from ..entity.registry import find_pedestrian_entity, find_vehicle_entity
from ..entity_role import EntityRole, canonical_role_name, resolve_selected
from ..number_settings import is_finite
from ..trajectory.model import (
    MapPose,
    RelativeLanePose,
    ResolvedTrajectory,
    Trajectory,
    TrajectoryFollowingMode,
    TrajectoryVertex,
)
from ..utils.turn_indicator import (
    TurnIndicatorState,
    is_vehicle,
    set_turn_indicators,
    turn_indicators_of,
    with_turn_indicators,
)
from ..value_text import shown
from ._trajectory_run import TrajectoryRun, _entity_actor
from .base import TickTiming

if TYPE_CHECKING:
    import typesafe_carla.carla as carla
    from lanelet2.core import ConstLanelet

    from ..route.geometry import MapFeatures

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_DISTANCE_AFTER_M",
    "MAX_OPPOSITE_GAP_M",
    "OppositeLane",
    "UTurnAction",
    "UTurnPath",
    "opposite_lane",
    "u_turn_path",
]

#: How far (m) the vehicle goes on along the opposite lane after the turn,
#: unless told otherwise.
DEFAULT_DISTANCE_AFTER_M = 10.0

#: The widest unmapped gap (m) between the vehicle's road and the opposite
#: lane that is still taken as the two sharing a bound -- a seam in the map,
#: not a median.
MAX_OPPOSITE_GAP_M = 0.5

#: How far apart (m), at most, the vertices along the turn's arcs are.
ARC_STEP_M = 0.25

#: How far apart (m) the vertices along the opposite lane are after the turn.
LANE_STEP_M = 1.0

#: The least turn (rad) from the vehicle's heading to the opposite lane's:
#: one that turns less already faces about the way that lane goes.
_LEAST_TURN_RAD = math.pi / 2.0

_TAU = 2.0 * math.pi
_EPS = 1e-9


@dataclass(frozen=True)
class UTurnPath:
    """A U-turn's path in the map frame.

    Attributes:
        points: ``(x, y, yaw)`` along it (m, m, rad counter-clockwise from
            East), from the start pose to the end pose, no two more than
            :data:`ARC_STEP_M` apart along an arc.
        radius: The radius (m) of its arcs: its curvature is at most
            ``1 / radius`` everywhere.
        lateral: How far (m) the end lies across from the start, towards
            the turn: the distance between the two centrelines, for a
            vehicle on its own.
        arcs: How far (rad) the first and the second arc turn.
        straight: The length (m) of the straight leg between them.
    """

    points: list[tuple[float, float, float]]
    radius: float
    lateral: float
    arcs: tuple[float, float]
    straight: float

    @property
    def length(self) -> float:
        """The path's length (m), along its arcs and its straight leg."""
        return self.radius * (self.arcs[0] + self.arcs[1]) + self.straight


def _wrap(angle: float) -> float:
    """*angle* in ``[0, 2 pi)``, a hair under a full turn read as none."""
    wrapped = angle % _TAU
    return 0.0 if wrapped > _TAU - 1e-9 else wrapped


def _csc(
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    sign: float,
    radius: float,
) -> Optional[tuple[float, float, float, float]]:
    """The arc, straight, arc path (Dubins' LSL, or RSR for *sign* -1) of
    *radius* from *start* to *end*: ``(arc1, straight, arc2, heading)``, the
    arcs in radians and the straight leg's heading, or ``None`` where it
    would loop (turn more than the heading change from *start* to *end*)."""
    x0, y0, h0 = start
    x1, y1, h1 = end
    c0x, c0y = x0 - sign * radius * math.sin(h0), y0 + sign * radius * math.cos(h0)
    c1x, c1y = x1 - sign * radius * math.sin(h1), y1 + sign * radius * math.cos(h1)
    turn = _wrap(sign * (h1 - h0))
    dx, dy = c1x - c0x, c1y - c0y
    straight = math.hypot(dx, dy)
    if straight < 1e-9:
        return turn, 0.0, 0.0, h1
    heading = math.atan2(dy, dx)
    first = _wrap(sign * (heading - h0))
    second = _wrap(sign * (h1 - heading))
    if first + second > turn + 1e-6:
        return None
    return first, straight, second, heading


def _largest_radius(
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    sign: float,
) -> Optional[float]:
    """The largest radius (m) a loop-free :func:`_csc` path from *start* to
    *end* takes, to a millimetre; ``None`` if not even a tight one does."""
    low = 1e-3
    if _csc(start, end, sign, low) is None:
        return None
    high = math.hypot(end[0] - start[0], end[1] - start[1])
    if _csc(start, end, sign, high) is not None:
        return high
    for _step in range(60):
        middle = (low + high) / 2.0
        if _csc(start, end, sign, middle) is None:
            high = middle
        else:
            low = middle
    return low


def _arc_points(
    x: float, y: float, heading: float, sign: float, radius: float, angle: float
) -> list[tuple[float, float, float]]:
    """Points along an arc of *radius* turning *angle* towards *sign* from
    ``(x, y)`` facing *heading*, not including the start."""
    if angle <= 0.0:
        return []
    cx, cy = (
        x - sign * radius * math.sin(heading),
        y + sign * radius * math.cos(heading),
    )
    count = max(1, math.ceil(radius * angle / ARC_STEP_M - 1e-9))
    points: list[tuple[float, float, float]] = []
    for k in range(1, count + 1):
        yaw = heading + sign * angle * k / count
        points.append(
            (
                cx + sign * radius * math.sin(yaw),
                cy - sign * radius * math.cos(yaw),
                yaw,
            )
        )
    return points


def u_turn_path(
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    side: str = "left",
    radius: Optional[float] = None,
) -> UTurnPath:
    """The path a vehicle turns round along, from *start* to *end*.

    Both are map-frame poses ``(x, y, yaw)`` (m, m, rad), *end* across from
    *start* towards *side* (``left`` in right-hand traffic, ``right`` in
    left-hand traffic), facing about the other way.  The path is an arc, a
    straight leg and an arc, both arcs of *radius* and turning towards
    *side* (Dubins' LSL or RSR path): with the largest radius that fits
    (*radius* ``None``, the default) and the two poses facing exactly apart,
    a half circle whose diameter is the lateral distance between them.  Its
    curvature is never more than ``1 / radius``, and its heading turns
    smoothly from *start*'s to *end*'s, never back.

    Raises:
        ValueError: On a *side* neither ``left`` nor ``right``, a *radius*
            not finite and positive, an *end* not across from *start*
            towards *side*, or a *radius* too wide for the lateral
            distance: a turn round of radius ``r`` needs ``2 r`` across, so
            the message gives the largest radius that fits.
    """
    if side not in ("left", "right"):
        raise ValueError(f"u_turn: side must be 'left' or 'right', not {side!r}")
    sign = 1.0 if side == "left" else -1.0
    x0, y0, h0 = start
    nx, ny = -sign * math.sin(h0), sign * math.cos(h0)
    lateral = (end[0] - x0) * nx + (end[1] - y0) * ny
    if lateral <= 1e-3:
        raise ValueError(
            f"u_turn: the end ({end[0]:.2f}, {end[1]:.2f}) is not to the "
            f"{side} of the start ({x0:.2f}, {y0:.2f}): nothing to turn "
            "across to"
        )
    largest = _largest_radius(start, end, sign)
    if largest is None:
        raise ValueError(
            f"u_turn: no turn to the {side} reaches the end "
            f"({end[0]:.2f}, {end[1]:.2f}) from the start "
            f"({x0:.2f}, {y0:.2f}) without looping round"
        )
    if radius is None:
        used = largest
    else:
        if isinstance(radius, bool) or not is_finite(radius) or radius <= 0.0:
            raise ValueError(
                f"u_turn: radius must be finite and positive, not {shown(radius)}"
            )
        used = float(radius)
        if _csc(start, end, sign, used) is None:
            raise ValueError(
                f"u_turn: a turn of radius_m={used:g} does not fit: the "
                f"opposite lane's centreline is {lateral:.2f} m across, and "
                f"turning round at a radius takes twice it; the largest that "
                f"fits here is {largest:.2f} m (a three-point turn is not "
                "supported)"
            )
    found = _csc(start, end, sign, used)
    assert found is not None  # noqa: S101 -- used fits, checked above
    first, straight, second, heading = found
    points: list[tuple[float, float, float]] = [(x0, y0, h0)]
    points += _arc_points(x0, y0, h0, sign, used, first)
    ax, ay, _yaw = points[-1]
    if straight > 1e-9:
        points.append(
            (
                ax + straight * math.cos(heading),
                ay + straight * math.sin(heading),
                h0 + sign * first,
            )
        )
    bx, by, byaw = points[-1]
    points += _arc_points(bx, by, byaw, sign, used, second)
    # The last point is the end itself, not the sum of the legs' rounding.
    points[-1] = (end[0], end[1], points[-1][2])
    return UTurnPath(
        points=points,
        radius=used,
        lateral=lateral,
        arcs=(first, second),
        straight=straight,
    )


@dataclass(frozen=True)
class OppositeLane:
    """Where a U-turn from a point ends: the opposite lane abreast of it.

    Attributes:
        lanelet_id: The opposite-direction lanelet abreast of the point.
        side: Which side of the vehicle's lane it is on: ``left`` in
            right-hand traffic, ``right`` in left-hand traffic.
        s: How far along it (m) the point abreast is.
        x, y, yaw: That point of its centreline, in the map frame, and the
            way the lane goes there (rad).
        gap: The unmapped gap (m) between the two roads there (0 where they
            share a bound).
    """

    lanelet_id: int
    side: str
    s: float
    x: float
    y: float
    yaw: float
    gap: float


def opposite_lane(
    features: "MapFeatures", lanelet: "ConstLanelet", x: float, y: float
) -> OppositeLane:
    """The opposite-direction lane abreast of ``(x, y)``, a point on *lanelet*.

    The lane running the other way next to the outermost same-direction
    lane on either side
    (:meth:`~autoware_carla_scenario.route.geometry.MapFeatures.opposite_abreast`:
    one sharing that lane's bound, else one just beyond it), so a map of
    left-hand traffic has it on the right as one of right-hand traffic has it
    on the left; and the point of its centreline abreast of ``(x, y)``.

    Raises:
        ValueError: Saying why there is none to turn into: *lanelet* is in a
            junction (this is a mid-block turn), the road is one-way (no lane
            runs the other way beside it), or the two directions are parted
            -- by a barrier (a kerb, a fence, a road border) or by a median
            wider than :data:`MAX_OPPOSITE_GAP_M` with no lanelet across it.
    """
    from ..trajectory.relative_lane import (  # noqa: PLC0415
        _arc,
        _centreline,
        _heading_at,
        _point_at,
    )

    where = f"lanelet {int(lanelet.id)} at ({x:.2f}, {y:.2f})"
    if features.is_junction(lanelet):
        raise ValueError(
            f"u_turn: {where} is in a junction; the U-turn card turns round "
            "mid-block, on a road between junctions"
        )
    found = features.opposite_abreast(lanelet, x, y)
    if found is None:
        raise ValueError(
            f"u_turn: {where} has no lane running the other way beside its "
            "road (a one-way road): nothing to turn round into"
        )
    other, side = found
    gap = features.gap_to_opposite(lanelet, found, x, y, shared_barrier=True)
    if gap is None:
        raise ValueError(
            f"u_turn: a barrier (a kerb, a fence or a road border) parts "
            f"{where} from the opposite lane, lanelet {int(other.id)}: no "
            "way across"
        )
    if gap > MAX_OPPOSITE_GAP_M:
        raise ValueError(
            f"u_turn: {where} is parted from the opposite lane, lanelet "
            f"{int(other.id)}, by a median {gap:.2f} m wide that no lanelet "
            "crosses: no way across"
        )
    points = _centreline(other)
    s, _t = _arc(other, x, y)
    ex, ey = _point_at(points, s)
    return OppositeLane(
        lanelet_id=int(other.id),
        side=side,
        s=s,
        x=ex,
        y=ey,
        yaw=_heading_at(points, s),
        gap=gap,
    )


def _positive(name: str, value: float) -> float:
    """*value* as a float, refused unless a finite number above zero."""
    # NaN passes `<= 0.0`; True would read as 1 m or 1 m/s (#2532).
    if isinstance(value, bool) or not is_finite(value) or value <= 0.0:
        raise ValueError(
            f"UTurnAction: {name} must be finite and positive, not {shown(value)}"
        )
    return float(value)


def _stations(distance: float) -> list[float]:
    """How far on (m) each vertex after the turn is: every
    :data:`LANE_STEP_M` from it, and *distance* itself last (none at 0)."""
    count = int(math.floor(distance / LANE_STEP_M + 1e-9))
    stations = [LANE_STEP_M * k for k in range(1, count + 1)]
    if distance - (stations[-1] if stations else 0.0) > 1e-6:
        stations.append(distance)
    return stations


def _is_ego(name: Union[EntityRole, str]) -> bool:
    """Whether *name* names the ego (a selector as the entity it picked)."""
    return canonical_role_name(resolve_selected(str(name))) == "Ego"


class UTurnAction(TrajectoryRun):
    """Turn a vehicle round mid-block, into the opposite lane, at *speed* m/s.

    **Path.**  Laid when the run starts, from where the vehicle then stands:

    * the **opposite lane** is the lane running the other way next to the
      vehicle's road, abreast of it (:func:`opposite_lane`): on the left in
      right-hand traffic, on the right in left-hand traffic, as the map has
      it -- across the vehicle's own lane and any same-direction lane between
      it and the centre line;
    * the **turn** (:func:`u_turn_path`) runs from the vehicle's pose to the
      point of that lane's centreline abreast of it, facing the way that lane
      goes: two arcs of *radius* towards the opposite lane with a straight
      leg between (none, a half circle, at the largest radius, the default,
      which is half the distance between the two centrelines).  Its
      curvature is at most ``1 / radius``, and it starts exactly where the
      vehicle stands, facing the way it faces;
    * **after the turn** it goes on along the opposite lane's centreline for
      *distance_after* metres (0: none), a vertex every
      :data:`LANE_STEP_M`, through the lanelets that follow.

    **Refused** when the run starts (a ``ValueError`` saying why): a vehicle
    in a junction (a junction's ``u_turn`` path is not this card), a road
    with no lane the other way (one-way), two directions parted by a barrier
    or by a median wider than :data:`MAX_OPPOSITE_GAP_M` no lanelet crosses,
    a vehicle already facing about the opposite lane's way, a *radius* too
    wide for the road (turning round at ``r`` takes ``2 r`` across: a
    three-point turn is not supported), and an opposite lane that ends
    before *distance_after*.

    **Motion.**  The vehicle is placed along the path every tick at *speed*
    (:class:`~._trajectory_run.TrajectoryRun`'s ``POSITION`` mode, as a
    ``position`` routing is), kinematically: however tight the radius, it
    is not driven on its own steering.  Its turn indicator towards the turn
    (the left one in right-hand traffic) is on while the run lasts; at the
    end it shows what it showed before.

    **End.**  The run ends once the path is covered: the vehicle stands at
    its end on the brake, its velocity zeroed, as a Reverse or a Position
    route's does.  An *until* condition, or another action taking the
    vehicle over, ends it sooner, and the vehicle is stopped and handed back
    to its traffic backend, as a trajectory run's is.

    **Who.**  A vehicle other than the ego: the ego is refused when the
    action is made (and, named through a selector, when it runs), and a
    pedestrian at run time, with one warning, the run ending at once.

    Args:
        entity_name: ``role_name`` of the vehicle.
        speed: How fast (m/s), > 0.
        condition: Trigger condition (see :class:`BaseCondition`).
        timing: Tick phase (pre-tick by default).
        label: Human-readable identifier.
        once: If ``True`` (default) the action fires at most once.
        overrides: Take over a control domain of the vehicle another action
            holds (:attr:`~BaseAction.overrides`).
        until: Ends the run sooner than covering the path.
        radius: The turn's radius (m), > 0; ``None`` (default) the largest
            that fits.
        distance_after: How far (m) to go on along the opposite lane after
            the turn, >= 0.

    Raises:
        ValueError: A *speed* or a *radius* that is not a finite number
            above zero (or is a boolean), a *distance_after* that is not a
            finite number of at least zero, or an *entity_name* that names
            the ego.
    """

    _turn_speed: float
    _radius: Optional[float]
    _distance_after: float
    _path: Optional[UTurnPath]
    _opposite: Optional[OppositeLane]
    _lit: bool
    # What the indicators showed before the run lit them: put back as it ends.
    _indicators_before: TurnIndicatorState

    def __init__(
        self,
        entity_name: Union[EntityRole, str],
        speed: float,
        condition: Optional[BaseCondition] = None,
        timing: TickTiming = TickTiming.PRE_TICK,
        *,
        label: str = "u_turn",
        once: bool = True,
        overrides: bool = False,
        until: Optional[BaseCondition] = None,
        radius: Optional[float] = None,
        distance_after: float = DEFAULT_DISTANCE_AFTER_M,
    ) -> None:
        turn_speed = _positive("speed", speed)
        given_radius = None if radius is None else _positive("radius", radius)
        if (
            isinstance(distance_after, bool)
            or not is_finite(distance_after)
            or distance_after < 0.0
        ):
            raise ValueError(
                "UTurnAction: distance_after must be finite and not negative, "
                f"not {shown(distance_after)}"
            )
        if _is_ego(entity_name):
            raise ValueError(
                f"UTurnAction: '{entity_name}' is the ego; a U-turn is for "
                "another vehicle"
            )
        # A placeholder until the run starts: the path is laid from where the
        # vehicle then stands (_resolve).
        placeholder = Trajectory(
            label,
            [
                TrajectoryVertex(RelativeLanePose(ds=0.0)),
                TrajectoryVertex(RelativeLanePose(ds=1.0)),
            ],
        )
        super().__init__(
            entity_name,
            placeholder,
            None,
            TrajectoryFollowingMode.POSITION,
            condition=condition,
            timing=timing,
            label=label,
            once=once,
            overrides=overrides,
            until=until,
            speed=turn_speed,
        )
        self._turn_speed = turn_speed
        self._radius = given_radius
        self._distance_after = float(distance_after)
        self._path = None
        self._opposite = None
        self._lit = False
        self._indicators_before = TurnIndicatorState.OFF

    @property
    def speed(self) -> float:
        """How fast the vehicle turns round (m/s)."""
        return self._turn_speed

    @property
    def radius(self) -> Optional[float]:
        """The turn's radius (m) as given; ``None``: the largest that fits."""
        return self._radius

    @property
    def distance_after(self) -> float:
        """How far (m) it goes on along the opposite lane after the turn."""
        return self._distance_after

    @property
    def path(self) -> Optional[UTurnPath]:
        """The turn of the run under way (or the last), in the map frame;
        ``None`` before one starts."""
        return self._path

    @property
    def opposite(self) -> Optional[OppositeLane]:
        """The opposite lane of the run under way (or the last)."""
        return self._opposite

    # ------------------------------------------------------------------
    # TrajectoryRun interface
    # ------------------------------------------------------------------

    def _control_claims(self) -> list[tuple[str, ControlDomain]]:
        """The vehicle's movement, and its lighting: the turn indicators."""
        name = str(self._entity_name)
        return [*movement_of(name), (name, ControlDomain.LIGHTING)]

    def _control_bits(self, domain: ControlDomain) -> int:
        """Of the lighting, both blinker bits, as a Turn Indicator card holds
        them; all of the rest."""
        if domain is ControlDomain.LIGHTING:
            return with_turn_indicators(0, TurnIndicatorState.HAZARD)
        return super()._control_bits(domain)

    def execute(self, world: "carla.World") -> None:
        """Move the vehicle one tick; a run starting lays its path afresh,
        from where the vehicle now stands."""
        if self.state is ActionState.STANDBY:
            self._resolved = None
        super().execute(world)

    def _drive_target(self, world: "carla.World") -> None:
        """Turn the vehicle the role names; a pedestrian and the ego are
        refused."""
        name = self._entity_name
        unfit = ""
        if _is_ego(name):
            unfit = "is the ego; a U-turn is for another vehicle"
        elif (
            find_vehicle_entity(name) is None
            and find_pedestrian_entity(name) is not None
        ):
            unfit = "is a pedestrian, not a vehicle; it cannot make a U-turn"
        if unfit:
            if self._report_unfit():
                logger.warning(
                    "%s: '%s' %s, and the run ends", self.label, str(name), unfit
                )
            self._finished = True
            return
        super()._drive_target(world)

    def _resolve(
        self, world: "carla.World", actor: Optional["carla.Actor"] = None
    ) -> Optional[ResolvedTrajectory]:
        """The turn from where the vehicle stands, and the lane after it."""
        if actor is not None:
            self._trajectory = self._run_trajectory(actor)
        return super()._resolve(world, actor)

    def _run_trajectory(self, actor: "carla.Actor") -> Trajectory:
        """The trajectory this run turns *actor* round along, from where it is.

        Raises:
            ValueError: Why it cannot turn round here (see the class).
        """
        from ..coordinate.map_manager import MapManager  # noqa: PLC0415
        from ..coordinate.transform import carla_xy_to_map  # noqa: PLC0415
        from ..trajectory.relative_lane import (  # noqa: PLC0415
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
        lanelet = manager.lanelet_map.laneletLayer[lane.lanelet_id]
        opposite = opposite_lane(manager.features, lanelet, x, y)
        sign = 1.0 if opposite.side == "left" else -1.0
        if _wrap(sign * (opposite.yaw - heading)) < _LEAST_TURN_RAD:
            raise ValueError(
                f"{self.label}: '{self._entity_name}' already faces about the "
                f"way the opposite lane, lanelet {opposite.lanelet_id}, goes: "
                "nothing to turn round"
            )
        turn = u_turn_path(
            (x, y, heading),
            (opposite.x, opposite.y, opposite.yaw),
            opposite.side,
            self._radius,
        )
        self._path = turn
        self._opposite = opposite
        vertices = [
            TrajectoryVertex(MapPose(px, py, yaw)) for px, py, yaw in turn.points
        ]
        for station in _stations(self._distance_after):
            try:
                lanelet_id, s = advance_along_lane(
                    manager.lanelet_map,
                    manager.routing_graph,
                    opposite.lanelet_id,
                    opposite.s,
                    station,
                )
            except ValueError as error:
                raise ValueError(
                    f"{self.label}: the opposite lane '{self._entity_name}' "
                    f"turns into (lanelet {opposite.lanelet_id}) ends less "
                    f"than {station:g} m after the turn, short of "
                    f"distance_after_m={self._distance_after:g}: shorten "
                    f"distance_after_m ({error})"
                ) from error
            points = _centreline(manager.lanelet_map.laneletLayer[lanelet_id])
            px, py = _point_at(points, s)
            vertices.append(TrajectoryVertex(MapPose(px, py, _heading_at(points, s))))
        return Trajectory(self.label, vertices)

    def _advance(self, world: "carla.World", actor: "carla.Actor") -> None:
        """Place the vehicle one tick along the path, its indicator on
        towards the turn; at the end, the indicators as they were."""
        if self._finished:
            return
        super()._advance(world, actor)
        self._indicate(actor, not self._finished)

    def _stopped(self, world: "carla.World") -> None:
        """Ended before the path is covered: the indicators as they were,
        and the vehicle stopped and handed back
        (:meth:`TrajectoryRun._stopped`)."""
        if self._lit:
            actor = _entity_actor(str(self._entity_name))
            if actor is not None:
                lit: "carla.Actor" = actor
                try:
                    self._indicate(lit, False)
                except RuntimeError:
                    pass  # the actor is gone from the world
            self._lit = False
        super()._stopped(world)

    def _indicate(self, actor: "carla.Actor", on: bool) -> None:
        """Show the indicator towards the turn on *actor*, or put back what
        it showed before the run lit it."""
        if not is_vehicle(actor):
            return
        if on:
            if not self._lit:
                self._indicators_before = turn_indicators_of(actor)
                towards = (
                    TurnIndicatorState.RIGHT
                    if self._opposite is not None and self._opposite.side == "right"
                    else TurnIndicatorState.LEFT
                )
                set_turn_indicators(actor, towards)
                self._lit = True
            return
        if self._lit:
            set_turn_indicators(actor, self._indicators_before)
            self._lit = False
