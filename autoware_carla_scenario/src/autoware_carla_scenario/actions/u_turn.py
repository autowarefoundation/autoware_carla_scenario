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
from ..kinematics.angle import normalize_angle_rad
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
    "DEFAULT_VEHICLE_WIDTH_M",
    "MAX_LANE_HEADING_DEG",
    "MAX_OPPOSITE_GAP_M",
    "MIN_RADIUS_M",
    "OFF_ROAD_STEP_M",
    "OFF_ROAD_TOLERANCE_M",
    "OppositeLane",
    "UTurnAction",
    "UTurnPath",
    "barrier_on",
    "drivable_lanelets",
    "no_room",
    "off_road",
    "opposite_lane",
    "require_road",
    "u_turn_path",
]

#: How far (m) the vehicle goes on along the opposite lane after the turn,
#: unless told otherwise.
DEFAULT_DISTANCE_AFTER_M = 10.0

#: The widest unmapped gap (m) between the vehicle's road and the opposite
#: lane that is still taken as the two sharing a bound -- a seam in the map,
#: not a median.
MAX_OPPOSITE_GAP_M = 0.5

#: The tightest radius (m) a U-turn is laid at: a radius that fits no wider
#: turn round is no room to turn round in.  Kinematic still -- a real car
#: turns no tighter than about 5 m.
MIN_RADIUS_M = 1.0

#: How wide (m) a vehicle whose actor has no bounding box is taken to be:
#: the opposite lane's centreline must be at least this far across.
DEFAULT_VEHICLE_WIDTH_M = 2.0

#: How far (relative) a given radius may exceed the largest that fits and
#: still be taken as it (the largest): float noise, not a wider turn.
_RADIUS_TOLERANCE = 1e-6

#: How far (deg) a vehicle's heading may be off its own lane's for it to be
#: running along it, and so to turn round from it.
MAX_LANE_HEADING_DEG = 45.0

#: How far (m) a vertex of the turn may lie off every lanelet of the road
#: (:func:`drivable_lanelets`) before the turn is taken to leave it.
OFF_ROAD_TOLERANCE_M = 0.3

#: How far apart (m), at most, :func:`off_road` looks along the path.
OFF_ROAD_STEP_M = 0.1

#: How far apart (m), at most, the vertices along the turn's arcs and its
#: straight leg are.
ARC_STEP_M = 0.25

#: How far apart (m) the vertices along the opposite lane are after the turn.
LANE_STEP_M = 1.0

#: The least heading difference (deg) from the vehicle to the opposite lane:
#: one less already faces about the way that lane goes.
_LEAST_TURN_DEG = 90.0

_TAU = 2.0 * math.pi


@dataclass(frozen=True)
class UTurnPath:
    """A U-turn's path in the map frame.

    Attributes:
        points: ``(x, y, yaw)`` along it (m, m, rad counter-clockwise from
            East), from the start pose to the end pose, no two more than
            :data:`ARC_STEP_M` apart, along the arcs and the straight leg
            alike (the last, snapped onto the end, a hair more or less).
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


def no_room(across: float, needs: float) -> ValueError:
    """The error for a road too narrow to turn round on: the opposite
    lane's centreline *across* metres away, *needs* metres wanted."""
    return ValueError(
        f"u_turn: no room to turn round here (the opposite lane's centreline "
        f"is {across:.3f} m from the vehicle, needs >= {needs:.3f} m); a "
        "three-point "
        "turn is not supported"
    )


def u_turn_path(
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    side: str = "left",
    radius: Optional[float] = None,
    *,
    across: Optional[float] = None,
) -> UTurnPath:
    """The path a vehicle turns round along, from *start* to *end*.

    Both are map-frame poses ``(x, y, yaw)`` (m, m, rad), *end* across from
    *start* towards *side* (``left`` in right-hand traffic, ``right`` in
    left-hand traffic), facing about the other way.  The path is an arc, a
    straight leg and an arc, both arcs of *radius* and turning towards
    *side* (Dubins' LSL or RSR path): with the largest radius that fits
    (*radius* ``None``, the default) and the two poses facing exactly apart,
    a half circle whose diameter is the lateral distance between them.  Its
    curvature is never more than ``1 / radius`` -- up to the last vertex,
    snapped onto *end* itself rather than where the legs' rounding puts
    it -- and its heading turns
    smoothly from *start*'s to *end*'s, never back.  A given *radius* at
    most :data:`_RADIUS_TOLERANCE` (relative) over the largest that fits is
    taken as that.  *across* is the distance between the two lanes'
    centrelines the messages give (default: how far *end* lies across from
    *start*).

    Raises:
        ValueError: On a *side* neither ``left`` nor ``right``, a *radius*
            not finite or under :data:`MIN_RADIUS_M`, an *end* not across
            from *start* towards *side*, a largest radius that fits under
            :data:`MIN_RADIUS_M` (no room to turn round), or a *radius* too
            wide for the lateral distance: a turn round of radius ``r``
            needs ``2 r`` across, so the message gives the largest radius
            that fits.
    """
    if side not in ("left", "right"):
        raise ValueError(f"u_turn: side must be 'left' or 'right', not {side!r}")
    if radius is not None and (
        isinstance(radius, bool) or not is_finite(radius) or radius < MIN_RADIUS_M
    ):
        raise ValueError(
            f"u_turn: radius must be finite and at least {MIN_RADIUS_M:g} m, "
            f"not {shown(radius)}"
        )
    sign = 1.0 if side == "left" else -1.0
    x0, y0, h0 = start
    nx, ny = -sign * math.sin(h0), sign * math.cos(h0)
    lateral = (end[0] - x0) * nx + (end[1] - y0) * ny
    shown_across = lateral if across is None else across
    if lateral <= 0.0:
        raise ValueError(
            f"u_turn: the end ({end[0]:.3f}, {end[1]:.3f}) is not to the "
            f"{side} of the start ({x0:.3f}, {y0:.3f}): nothing to turn "
            "across to"
        )
    largest = _largest_radius(start, end, sign)
    if largest is None or largest < MIN_RADIUS_M:
        raise no_room(shown_across, 2.0 * MIN_RADIUS_M)
    if radius is None:
        used = largest
    else:
        used = float(radius)
        if used > largest * (1.0 + _RADIUS_TOLERANCE):
            raise ValueError(
                f"u_turn: a turn of radius_m={used:.3f} does not fit: the "
                f"opposite lane's centreline is {shown_across:.3f} m from the "
                "vehicle, "
                "and turning round at a radius takes twice it; the largest "
                f"that fits here is {largest:.3f} m (a three-point turn is "
                "not supported)"
            )
        used = min(used, largest)
    found = _csc(start, end, sign, used)
    if found is None:
        # Under the largest, yet looping: the poses are far from facing apart.
        raise no_room(shown_across, 2.0 * used)
    first, straight, second, heading = found
    points: list[tuple[float, float, float]] = [(x0, y0, h0)]
    points += _arc_points(x0, y0, h0, sign, used, first)
    ax, ay, _yaw = points[-1]
    if straight > 1e-9:
        # A vertex every ARC_STEP_M along the leg too, so what the road is
        # checked against is the whole path, not the leg's ends.
        steps = max(1, math.ceil(straight / ARC_STEP_M - 1e-9))
        points += [
            (
                ax + straight * k / steps * math.cos(heading),
                ay + straight * k / steps * math.sin(heading),
                h0 + sign * first,
            )
            for k in range(1, steps + 1)
        ]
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
        across: How far apart (m) the two lanes' centrelines are there:
            from the point abreast on the vehicle's lanelet to the point
            above.
        lateral: How far (m) the point asked about -- where the vehicle
            is -- lies from the opposite lane's centreline: what the turn
            crosses, twice its radius at most.
    """

    lanelet_id: int
    side: str
    s: float
    x: float
    y: float
    yaw: float
    gap: float
    across: float
    lateral: float


def _ground_at(lanelet: "ConstLanelet", x: float, y: float) -> Optional[float]:
    """The height (m, the map frame) of *lanelet*'s centreline abreast of
    ``(x, y)``, or ``None`` for a centreline without one."""
    from ..coordinate.stacked import height_at  # noqa: PLC0415
    from ..trajectory.relative_lane import _arc  # noqa: PLC0415

    points = [(float(p.x), float(p.y), float(p.z)) for p in lanelet.centerline]
    if len(points) < 2:
        return None
    s, _t = _arc(lanelet, x, y)
    return height_at(points, s)


def require_road(features: "MapFeatures", lanelet: "ConstLanelet", where: str) -> None:
    """Refuse *lanelet* (named *where*) unless it is a road lane: not a
    crosswalk, a walkway, a bicycle lane, a shoulder or a parking space
    (:meth:`~autoware_carla_scenario.route.geometry.MapFeatures.is_road`).

    Raises:
        ValueError: Naming its subtype.
    """
    if features.is_road(lanelet):
        return
    subtype = (
        str(lanelet.attributes["subtype"]) if "subtype" in lanelet.attributes else "?"
    )
    raise ValueError(
        f"u_turn: {where} is no road (a {subtype}); a U-turn starts on a road lane"
    )


def drivable_lanelets(
    features: "MapFeatures",
    lanelet: "ConstLanelet",
    x: float,
    y: float,
    reach: float,
) -> list["ConstLanelet"]:
    """The lanelets a U-turn from ``(x, y)`` on *lanelet* may cross.

    Every lane of the road abreast of the point, both ways
    (:meth:`~autoware_carla_scenario.route.geometry.MapFeatures.lanes_across`:
    the vehicle's own, the same-direction lanes, the opposite lane and the
    lanes beyond it, however long), and every lanelet the routing graph joins to them,
    either way, that starts or ends within *reach* metres of the point along
    it: the lanes before and after, and the ones forking from or merging
    into those (the ends of lanelets that join are one place, so each costs
    nothing to pass).  Searched nearest first, so a long way round never
    hides a short one.
    """
    import heapq  # noqa: PLC0415

    from ..trajectory.relative_lane import _arc  # noqa: PLC0415

    seeds: dict[int, "ConstLanelet"] = {int(lanelet.id): lanelet}
    for each, _same in features.lanes_across(lanelet, x, y):
        seeds.setdefault(int(each.id), each)
    by_id = dict(seeds)
    # A node is one end of a lanelet: (cost, lanelet id, end) -- end 0 is
    # where it starts, 1 where it ends.
    best: dict[tuple[int, int], float] = {}
    heap: list[tuple[float, int, int]] = []
    for lanelet_id, each in seeds.items():
        s, _t = _arc(each, x, y)
        heap.append((s, lanelet_id, 0))
        heap.append((max(0.0, features.length(each) - s), lanelet_id, 1))
    heapq.heapify(heap)
    while heap:
        cost, lanelet_id, end = heapq.heappop(heap)
        if cost > reach or (lanelet_id, end) in best:
            continue
        best[(lanelet_id, end)] = cost
        current = by_id[lanelet_id]
        # Along the lanelet to its other end.
        heapq.heappush(heap, (cost + features.length(current), lanelet_id, 1 - end))
        # The lanelets whose ends are this one: after it at its end (and the
        # others before those), before it at its start (and the others
        # after those).
        if end == 1:
            joined = [(each, 0) for each in features.following(current)]
            joined += [
                (other, 1)
                for each in features.following(current)
                for other in features.previous(each)
            ]
        else:
            joined = [(each, 1) for each in features.previous(current)]
            joined += [
                (other, 0)
                for each in features.previous(current)
                for other in features.following(each)
            ]
        for each, its_end in joined:
            by_id.setdefault(int(each.id), each)
            if (int(each.id), its_end) not in best:
                heapq.heappush(heap, (cost, int(each.id), its_end))
    found = set(seeds) | {key[0] for key in best}
    return [by_id[lanelet_id] for lanelet_id in sorted(found)]


def off_road(
    points: list[tuple[float, float, float]], lanelets: list["ConstLanelet"]
) -> tuple[float, tuple[float, float]]:
    """How far (m) the point of the polyline *points* farthest off every one
    of *lanelets* lies off them, and where it is -- ``(0, first point)``
    when it is all on them.  Each segment is looked at every
    :data:`OFF_ROAD_STEP_M` along it, not only at its ends."""
    import lanelet2.core  # noqa: PLC0415
    import lanelet2.geometry  # noqa: PLC0415

    samples: list[tuple[float, float]] = [(points[0][0], points[0][1])]
    for (ax, ay, _a), (bx, by, _b) in zip(points, points[1:]):
        span = math.hypot(bx - ax, by - ay)
        steps = max(1, math.ceil(span / OFF_ROAD_STEP_M - 1e-9))
        samples += [
            (ax + (bx - ax) * k / steps, ay + (by - ay) * k / steps)
            for k in range(1, steps + 1)
        ]
    worst, at = 0.0, samples[0]
    for px, py in samples:
        point = lanelet2.core.BasicPoint2d(px, py)
        nearest = min(
            float(lanelet2.geometry.distance(each, point)) for each in lanelets
        )
        if nearest > worst:
            worst, at = nearest, (px, py)
    return worst, at


def barrier_on(
    features: "MapFeatures",
    points: list[tuple[float, float, float]],
    z: Optional[float],
) -> Optional[tuple[float, float]]:
    """Where a barrier (a kerb, a road border, a fence, a guard rail, a
    wall) crosses the polyline *points*, or ``None``.  With *z* (m, the map
    frame), one more than
    :data:`~autoware_carla_scenario.route.geometry.BARRIER_HEIGHT_M` above
    or below it -- on another road, at a grade separation -- does not
    count."""
    for (ax, ay, _a), (bx, by, _b) in zip(points, points[1:]):
        found = features.barrier_across((ax, ay), (bx, by), z=z)
        if found is not None:
            return found
    return None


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
            -- the gap between the two lanelets' facing bounds, abreast of
            the point -- wider than :data:`MAX_OPPOSITE_GAP_M` -- or
            overlaps it: a two-way aisle or driveway mapped as two
            lanelets over one another, one each way, with no room between
            them to turn round in (the opposite lane's centreline, abreast,
            inside *lanelet*).  *lanelet* that is no road (a crosswalk, a
            walkway) is refused too.  All of this is asked abreast of the
            point; whether the turn keeps to the road ahead of it is
            :func:`off_road`'s.
    """
    import lanelet2.core  # noqa: PLC0415
    import lanelet2.geometry  # noqa: PLC0415

    from ..trajectory.relative_lane import (  # noqa: PLC0415
        _arc,
        _centreline,
        _heading_at,
        _point_at,
    )

    where = f"lanelet {int(lanelet.id)} at ({x:.2f}, {y:.2f})"
    require_road(features, lanelet, where)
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
            f"{int(other.id)}, by a median: a gap of {gap:.2f} m between their "
            f"bounds, more than {MAX_OPPOSITE_GAP_M:g} m: no way across"
        )
    points = _centreline(other)
    s, t = _arc(other, x, y)
    ex, ey = _point_at(points, s)
    # Overlapping: the opposite lane's centreline, abreast, runs over the
    # vehicle's own lanelet.  Not overlaps2d: two lanelets of a two-way
    # road whose bounds cross by a sliver anywhere along them overlap by it.
    if lanelet2.geometry.inside(lanelet, lanelet2.core.BasicPoint2d(ex, ey)):
        raise ValueError(
            f"u_turn: no room to turn round here: the opposite lane, lanelet "
            f"{int(other.id)}, overlaps {where} (one road mapped a lanelet "
            "each way); a three-point turn is not supported"
        )
    own_s, _own_t = _arc(lanelet, x, y)
    ox, oy = _point_at(_centreline(lanelet), own_s)
    return OppositeLane(
        lanelet_id=int(other.id),
        side=side,
        s=s,
        x=ex,
        y=ey,
        yaw=_heading_at(points, s),
        gap=gap,
        across=math.hypot(ex - ox, ey - oy),
        lateral=abs(t),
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


def _width_of(actor: "carla.Actor") -> float:
    """How wide (m) *actor* is, by its bounding box; a box that reads no
    width, :data:`DEFAULT_VEHICLE_WIDTH_M`."""
    try:
        width = 2.0 * float(actor.bounding_box.extent.y)
    except (AttributeError, TypeError, ValueError):
        return DEFAULT_VEHICLE_WIDTH_M
    if not math.isfinite(width) or width <= 0.0:
        return DEFAULT_VEHICLE_WIDTH_M
    return width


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
      which is half the distance from the vehicle to the opposite lane's
      centreline).  Its curvature is at most ``1 / radius``, and it starts
      exactly where the vehicle stands, facing the way it faces;
    * **after the turn** it goes on along the opposite lane's centreline for
      *distance_after* metres (0: none), a vertex every
      :data:`LANE_STEP_M`, through the lanelets that follow.

    **Refused** when the run starts (a ``ValueError`` saying why): a vehicle
    on a lanelet that is no road (a crosswalk, a walkway), in a junction (a
    junction's ``u_turn`` path is not this card), not running along its lane
    (more than :data:`MAX_LANE_HEADING_DEG` off it) or already facing about
    the opposite lane's way; a road with no lane the other way (one-way);
    abreast of the vehicle, two directions parted by a barrier, or by a
    median -- a gap between their facing bounds wider than
    :data:`MAX_OPPOSITE_GAP_M` -- or an opposite lanelet overlapping the
    vehicle's own (a two-way aisle mapped a lanelet each way); no room to
    turn round -- the opposite lane's centreline less than the vehicle's
    width (its bounding box's, else :data:`DEFAULT_VEHICLE_WIDTH_M`) or
    ``2 * MIN_RADIUS_M`` from the vehicle, or a largest radius that fits
    under :data:`MIN_RADIUS_M`; a *radius* too wide for the road (turning
    round at ``r`` takes ``2 r`` across: a three-point turn is not
    supported); a turn that would leave the road -- a point of it, every
    :data:`OFF_ROAD_STEP_M` along its arcs and its straight leg, more than
    :data:`OFF_ROAD_TOLERANCE_M` off every lanelet
    :func:`drivable_lanelets` gives, where the road ends, narrows or parts
    within it -- or cross a barrier (:func:`barrier_on`, one within
    :data:`~autoware_carla_scenario.route.geometry.BARRIER_HEIGHT_M` of the
    road's height); and an opposite lane that ends before *distance_after*.
    The checks before the path's are made abreast of the vehicle alone; the
    path's cover the rest of the turn.  (The part after the turn follows
    the opposite lane's centreline, so it is on the road.)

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
        radius: The turn's radius (m), at least :data:`MIN_RADIUS_M`;
            ``None`` (default) the largest that fits.
        distance_after: How far (m) to go on along the opposite lane after
            the turn, >= 0.

    Raises:
        ValueError: A *speed* that is not a finite number above zero (or
            is a boolean), a *radius* that is not one of at least
            :data:`MIN_RADIUS_M`, a *distance_after* that is not a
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
        if given_radius is not None and given_radius < MIN_RADIUS_M:
            raise ValueError(
                f"UTurnAction: radius must be at least {MIN_RADIUS_M:g} m, "
                f"not {shown(radius)}"
            )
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
        require_road(
            manager.features,
            lanelet,
            f"lanelet {lane.lanelet_id} at ({x:.2f}, {y:.2f})",
        )
        off_lane = abs(math.degrees(lane.heading))
        if off_lane > MAX_LANE_HEADING_DEG:
            raise ValueError(
                f"{self.label}: '{self._entity_name}' is not running along its "
                f"lane, lanelet {lane.lanelet_id} ({off_lane:.0f} degrees off, "
                f"more than {MAX_LANE_HEADING_DEG:g}): nothing to turn round from"
            )
        opposite = opposite_lane(manager.features, lanelet, x, y)
        facing = abs(math.degrees(normalize_angle_rad(opposite.yaw - heading)))
        if facing < _LEAST_TURN_DEG:
            raise ValueError(
                f"{self.label}: '{self._entity_name}' already faces about the "
                f"way the opposite lane, lanelet {opposite.lanelet_id}, goes "
                f"({facing:.0f} degrees off it): nothing to turn round"
            )
        needs = max(_width_of(actor), 2.0 * MIN_RADIUS_M)
        if opposite.lateral < needs:
            raise no_room(opposite.lateral, needs)
        turn = u_turn_path(
            (x, y, heading),
            (opposite.x, opposite.y, opposite.yaw),
            opposite.side,
            self._radius,
            across=opposite.lateral,
        )
        reach = max(math.hypot(px - x, py - y) for px, py, _yaw in turn.points)
        worst, (px, py) = off_road(
            turn.points,
            drivable_lanelets(manager.features, lanelet, x, y, reach + 1.0),
        )
        if worst > OFF_ROAD_TOLERANCE_M:
            ahead = (px - x) * math.cos(heading) + (py - y) * math.sin(heading)
            raise ValueError(
                f"{self.label}: the turn would leave the road ({worst:.3f} m "
                f"off at {ahead:.3f} m ahead of '{self._entity_name}'): the "
                "road ends, narrows or parts within the turn; turn round "
                "elsewhere"
            )
        crossed = barrier_on(manager.features, turn.points, _ground_at(lanelet, x, y))
        if crossed is not None:
            ahead = (crossed[0] - x) * math.cos(heading) + (crossed[1] - y) * math.sin(
                heading
            )
            raise ValueError(
                f"{self.label}: the turn would cross a barrier at "
                f"({crossed[0]:.2f}, {crossed[1]:.2f}), {ahead:.3f} m ahead of "
                f"'{self._entity_name}' (a kerb, a road border, a fence, a "
                "guard rail or a wall); turn round elsewhere"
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
