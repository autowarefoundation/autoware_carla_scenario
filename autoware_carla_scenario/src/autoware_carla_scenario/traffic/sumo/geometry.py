"""Poses between SUMO's network frame and CARLA's world frame.

The network comes from the OpenDRIVE the world runs (:mod:`.network`), built
without offset normalisation, so SUMO's x/y are OpenDRIVE's shifted by the
net's ``netOffset`` -- zero for the networks this backend builds, but read
from the net all the same.  CARLA mirrors OpenDRIVE's y axis.  Two more
conventions differ:

* SUMO places a vehicle at the centre of its *front bumper*.  CARLA places
  an actor at its blueprint's origin, which is not the centre of its
  bounding box: the box sits at ``bounding_box.location`` in the actor's own
  frame (a car's about a metre forward of its origin, between the axles).
  :func:`sumo_to_carla` and :func:`carla_to_sumo` relate the front bumper to
  the *box centre* -- half the vehicle's length behind it, along its heading
  -- and :func:`box_centre_to_origin` and :func:`origin_to_box_centre` the
  box centre to the origin a CARLA transform holds, by that offset (#887).
* SUMO's angle is degrees clockwise from north (+y); CARLA's yaw is degrees
  clockwise from +x, in its left-handed frame.

Pure functions of numbers, so they are tested without either simulator.
The backends' small helpers that import neither simulator live here too,
so that the library check compiles them (#2306): a driver's
speed in what it can see (:func:`_sight_cap`), a velocity in SUMO's frame
(:func:`_sumo_velocity`), the lane index of a lane change
(:func:`_lane_step`), the files beside a network
(:func:`_safe_weights_prefix`) and the world's OpenDRIVE
(:func:`world_opendrive`), :mod:`.backend`'s, and how the mesoscopic model
cuts a road (:func:`segment_count`), the height along a lane
(:func:`_height_at`), a place along a lane (:func:`cumulative_lengths`,
:func:`shape_pose`) and the angle between two headings
(:func:`_angle_between`), :mod:`.mesosim`'s.  Both re-export them.  So
do the backend's choice of the vehicles nearest the ego
(:func:`nearest_cut`, :func:`nearest_by_distance`) and the angle a person on
a pedestrian crossing faces back along it (:func:`crossing_back_angle`),
#2386.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from ...coordinate.map_manager import run_carla_map
from ...kinematics.angle import normalize_angle_deg
from ...kinematics.angle import normalize_angle_deg as _wrap  # [-180, 180) (#2398)
from ...visibility import driver_quantile, sight_speed_at
from ..base import LaneChangeDirection, TrafficBackendUnavailable, TrafficContext

__all__ = [
    "Pose2D",
    "box_centre_to_origin",
    "carla_to_sumo",
    "carla_xy_to_sumo",
    "crossing_back_angle",
    "cumulative_lengths",
    "nearest_by_distance",
    "nearest_cut",
    "origin_to_box_centre",
    "segment_count",
    "shape_pose",
    "sumo_to_carla",
    "sumo_xy_to_carla",
    "world_opendrive",
]


@dataclass(frozen=True)
class Pose2D:
    """A position and heading in one simulator's frame (degrees)."""

    x: float
    y: float
    z: float
    heading_deg: float


def sumo_to_carla(
    pose: Pose2D, length_m: float, net_offset: tuple[float, float] = (0.0, 0.0)
) -> Pose2D:
    """The CARLA pose (box centre, yaw) of a SUMO vehicle (front bumper, angle).

    The centre of the vehicle's bounding box, not the origin a CARLA
    transform holds: :func:`box_centre_to_origin` turns one into the other.
    """
    yaw = pose.heading_deg - 90.0
    # Back from the front bumper to the middle of the vehicle, in SUMO's frame.
    math_heading = math.radians(90.0 - pose.heading_deg)
    cx = pose.x - math.cos(math_heading) * length_m / 2.0
    cy = pose.y - math.sin(math_heading) * length_m / 2.0
    return Pose2D(cx - net_offset[0], -(cy - net_offset[1]), pose.z, _wrap(yaw))


def carla_to_sumo(
    pose: Pose2D, length_m: float, net_offset: tuple[float, float] = (0.0, 0.0)
) -> Pose2D:
    """The SUMO pose (front bumper, angle) of a CARLA vehicle (box centre, yaw).

    The centre of the vehicle's bounding box, not its transform's location:
    :func:`origin_to_box_centre` turns one into the other.
    """
    angle = pose.heading_deg + 90.0
    sx, sy = pose.x + net_offset[0], -pose.y + net_offset[1]
    math_heading = math.radians(90.0 - angle)
    return Pose2D(
        sx + math.cos(math_heading) * length_m / 2.0,
        sy + math.sin(math_heading) * length_m / 2.0,
        pose.z,
        angle % 360.0,
    )


def origin_to_box_centre(pose: Pose2D, offset: tuple[float, float]) -> Pose2D:
    """The centre of a CARLA actor's bounding box, the actor's origin at
    *pose*: moved by *offset* -- ``bounding_box.location``'s x and y, forward
    and to the right in the actor's own frame -- turned by its yaw (CARLA's
    frame is left-handed: +y is right of +x, yaw clockwise)."""
    forward, right = offset
    if forward == 0.0 and right == 0.0:
        return pose
    yaw = math.radians(pose.heading_deg)
    cos_h, sin_h = math.cos(yaw), math.sin(yaw)
    return Pose2D(
        pose.x + forward * cos_h - right * sin_h,
        pose.y + forward * sin_h + right * cos_h,
        pose.z,
        pose.heading_deg,
    )


def box_centre_to_origin(pose: Pose2D, offset: tuple[float, float]) -> Pose2D:
    """The origin -- what a CARLA transform holds -- of an actor whose
    bounding box is centred at *pose*: :func:`origin_to_box_centre` undone."""
    forward, right = offset
    return origin_to_box_centre(pose, (-forward, -right))


def carla_xy_to_sumo(
    x: float, y: float, net_offset: tuple[float, float] = (0.0, 0.0)
) -> tuple[float, float]:
    """The SUMO point of CARLA's ``(x, y)``: y mirrored, the net offset added."""
    return x + net_offset[0], -y + net_offset[1]


def sumo_xy_to_carla(
    x: float, y: float, net_offset: tuple[float, float] = (0.0, 0.0)
) -> tuple[float, float]:
    """The CARLA point of SUMO's ``(x, y)`` (:func:`carla_xy_to_sumo` undone)."""
    return x - net_offset[0], -(y - net_offset[1])


def _sight_cap(
    sumo_id: str, seen: float, held: tuple[float, float, float], seed: int
) -> float:
    """The maximum speed (m/s) *sumo_id*'s driver keeps in *seen* metres,
    from *held*: its own maximum speed, deceleration and tau -- the weather
    rules' ``sight_speed`` at the driver's own quantile, scaled to the
    vehicle's braking and reaction.

    The quantile is of the run's *seed* and the vehicle, as the Traffic
    Manager's drivers' are: SUMO's ids (``bg0``, ``ambient.3``) are the same
    in every run, so of the id alone the n-th vehicle kept the same speed in
    fog whatever the seed (#2924)."""
    own, decel, tau = held
    limit = sight_speed_at(seen, driver_quantile(f"{seed}:sight:{sumo_id}"), decel, tau)
    # Never to a standstill: a car in thick fog still creeps on.  Nor above
    # its own: a background vehicle capped below the creep keeps its cap
    # (#967).
    return min(own, max(limit, 1.0))


def _safe_weights_prefix(net_file: Path) -> Path:
    """The prefix of the safe-weight files beside *net_file*, as roadgen names
    them: ``network.safe`` (``network.safe.src.xml`` ...) beside
    ``network.net.xml`` (:func:`.network.build_network`)."""
    name = net_file.name
    if name.endswith(".net.xml"):
        return net_file.with_name(name[: -len(".net.xml")] + ".safe")
    return net_file.with_suffix(".safe")


def _sumo_velocity(speed: float, angle_deg: float) -> tuple[float, float]:
    """A velocity in SUMO's frame from a speed and SUMO's angle (degrees
    clockwise from north)."""
    heading = math.radians(angle_deg)
    return speed * math.sin(heading), speed * math.cos(heading)


def _lane_step(direction: LaneChangeDirection, lefthand: bool = False) -> int:
    """The step in lane index one lane to *direction*.

    SUMO counts lanes from the kerb: the right one in a right-hand-traffic
    network, the left one in a *lefthand* one (``lefthand="true"``, what
    roadgen builds of an OpenDRIVE with ``rule="LHT"``), where a lane to the
    left has the lower index (#2637).
    """
    toward_higher = direction is LaneChangeDirection.LEFT
    if lefthand:
        toward_higher = not toward_higher
    return 1 if toward_higher else -1


def world_opendrive(context: TrafficContext, who: str) -> str:
    """The OpenDRIVE of *context*'s world: its file, else the world's map.

    Raises:
        TrafficBackendUnavailable: The run has neither (*who* needs it).
    """
    if context.xodr_path is not None and Path(context.xodr_path).is_file():
        return Path(context.xodr_path).read_text()
    if context.world is None:
        raise TrafficBackendUnavailable(
            f"{who} needs the world's OpenDRIVE, and the run has neither a world "
            "nor an OpenDRIVE file"
        )
    # The run's map where one is held: get_map() builds a whole new one.
    return str(run_carla_map(context.world).to_opendrive())


def segment_count(length: float, segment_length: float) -> int:
    """How many segments SUMO's mesoscopic model cuts a road of *length* into.

    As ``MELoop::numSegmentsFor``: the road's length over the segment length,
    rounded half up, and at least one.  A length that is no finite number --
    the ``inf`` :meth:`SumoMesoscopicTraffic.position` takes for a road it has
    no :class:`MesoLink` of -- is one segment, not the ``OverflowError`` (or,
    for NaN, ``ValueError``) of flooring it (#2283).
    """
    if segment_length <= 0.0 or not math.isfinite(length):
        return 1
    return max(int(math.floor(length / segment_length + 0.5)), 1)


def _height_at(
    shape: Sequence[tuple[float, float]], heights: Sequence[float], offset: float
) -> float:
    """The height *offset* metres along *shape* (measured across the ground,
    as sumolib measures a shape offset), interpolated between the heights of
    the points either side."""
    if not heights:
        return 0.0
    walked = 0.0
    for i in range(1, len(shape)):
        (x0, y0), (x1, y1) = shape[i - 1], shape[i]
        length = math.hypot(x1 - x0, y1 - y0)
        if walked + length >= offset:
            if length <= 0.0:
                return heights[i]
            t = min(max((offset - walked) / length, 0.0), 1.0)
            return heights[i - 1] + (heights[i] - heights[i - 1]) * t
        walked += length
    return heights[-1]


def cumulative_lengths(shape: Sequence[tuple[float, float]]) -> list[float]:
    """How far along *shape* each of its points is, across the ground, m:
    summed as sumolib sums a shape's length (``geomhelper.polyLength``), so
    :func:`shape_pose` finds the segment sumolib's walk along it would."""
    out = [0.0]
    walked = 0.0
    for i in range(1, len(shape)):
        (x0, y0), (x1, y1) = shape[i - 1], shape[i]
        dx = x0 - x1
        dy = y0 - y1
        walked += math.sqrt(dx * dx + dy * dy)
        out.append(walked)
    return out


def _first_past(cumulative: Sequence[float], offset: float, reach: bool) -> int:
    """The first point after the first of *cumulative* past *offset* (or, with
    *reach*, at it as well); ``len(cumulative)`` when there is none.  A binary
    search: the lengths only grow."""
    lo = 1
    hi = len(cumulative)
    while lo < hi:
        mid = (lo + hi) // 2
        walked = cumulative[mid]
        if walked > offset or (reach and walked == offset):
            hi = mid
        else:
            lo = mid + 1
    return lo


def _isclose(a: float, b: float) -> bool:
    """sumolib's ``geomhelper.isclose``, at its default tolerance."""
    return abs(a - b) <= 1e-09 * max(abs(a), abs(b))


def shape_pose(
    shape: Sequence[tuple[float, float]],
    cumulative: Sequence[float],
    heights: Sequence[float],
    offset: float,
) -> tuple[float, float, float, float]:
    """Where *offset* metres along *shape* is -- ``(x, y, height, angle)``,
    the angle SUMO's (degrees clockwise from north) along the shape there --
    with the shape's lengths *cumulative* (:func:`cumulative_lengths`) and its
    points' *heights*.

    The offset is kept on the shape, short of its end.  The answer is
    sumolib's ``positionAtShapeOffset`` and ``rotationAtShapeOffset`` with
    :func:`_height_at`'s height, found by a binary search on *cumulative*
    rather than a walk along the shape from its start each time: the
    mesoscopic model asks where every vehicle out of CARLA is at every
    decision.
    """
    offset = min(max(offset, 0.0), max(cumulative[-1] - 0.01, 0.0))
    i = _first_past(cumulative, offset, False)
    if i >= len(shape):
        # No segment holds it (a shape of no length): its end, facing as
        # sumolib's missing rotation (``None``, read as 0) does.
        x, y = shape[-1]
        angle = 90.0
    else:
        (x0, y0), (x1, y1) = shape[i - 1], shape[i]
        along = offset - cumulative[i - 1]
        dx = x0 - x1
        dy = y0 - y1
        length = math.sqrt(dx * dx + dy * dy)
        if _isclose(along, 0.0):
            x, y = x0, y0
        elif _isclose(length, along):
            x, y = x1, y1
        else:
            x = x0 + (x1 - x0) * (along / length)
            y = y0 + (y1 - y0) * (along / length)
        angle = (90.0 - math.degrees(math.atan2(y1 - y0, x1 - x0))) % 360.0
    return x, y, _height_on(shape, cumulative, heights, offset), angle


def _height_on(
    shape: Sequence[tuple[float, float]],
    cumulative: Sequence[float],
    heights: Sequence[float],
    offset: float,
) -> float:
    """:func:`_height_at`, with the shape's lengths *cumulative* to search."""
    if not heights:
        return 0.0
    i = _first_past(cumulative, offset, True)
    if i >= len(shape):
        return heights[-1]
    (x0, y0), (x1, y1) = shape[i - 1], shape[i]
    length = math.hypot(x1 - x0, y1 - y0)
    if length <= 0.0:
        return heights[i]
    t = min(max((offset - cumulative[i - 1]) / length, 0.0), 1.0)
    return heights[i - 1] + (heights[i] - heights[i - 1]) * t


def _angle_between(a: float, b: float) -> float:
    """How far apart two headings are, degrees, 0 to 180."""
    return abs(normalize_angle_deg(a - b))


def nearest_cut(
    ids: list[str], has_ego: bool, radius: Optional[float], limit: Optional[int]
) -> Optional[list[str]]:
    """Those of *ids* within *radius* of the ego, at most *limit* of them,
    when that needs no distance measured (an ego is had when *has_ego*);
    ``None`` when it does (:func:`nearest_by_distance`).

    ``None`` is no radius or no limit; a limit of ``0`` (or below) keeps
    none, and so does a radius of ``0`` (or below), as nothing is that
    close -- the config refuses both, but a limit is a limit.
    """
    if limit is not None and limit <= 0:
        return []
    if radius is not None and radius <= 0.0:
        return []
    if not has_ego:
        # Nothing to measure from: the first ones SUMO lists, up to the
        # limit (the radius cannot be measured yet).
        return ids if limit is None else ids[:limit]
    if not ids or (radius is None and limit is None):
        return ids
    return None


def nearest_by_distance(
    ids: list[str],
    distance: dict[str, float],
    radius: Optional[float],
    limit: Optional[int],
) -> list[str]:
    """Those of *ids* within *radius* by their *distance* from the ego, at
    most *limit* of them, nearest first (``None``: no radius, no limit)."""
    ids = sorted(ids, key=lambda i: distance[i])
    if radius is not None:
        ids = [i for i in ids if distance[i] <= radius]
    if limit is not None:
        ids = ids[:limit]
    return ids


def crossing_back_angle(dx: float, dy: float) -> Optional[float]:
    """SUMO's angle (degrees clockwise from north, in [0, 360)) backwards
    along a pedestrian crossing running *dx*, *dy*; ``None`` when it runs
    nowhere (both zero)."""
    if dx == 0.0 and dy == 0.0:
        return None
    return (90.0 - math.degrees(math.atan2(-dy, -dx))) % 360.0
