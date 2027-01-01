"""Scenario measures: what a run sets up, read off the world under fixed keys.

A scenario stages road users -- a vehicle ahead in the next lane, a pedestrian
running out -- and its parameters say how: how far ahead, how fast.  A
**measure** reads such a quantity off the world while the run drives, under a
key the framework fixes (:data:`VEHICLE_AHEAD_GAP_M`, ...), so every scenario
speaks the same vocabulary of what it sets up, whoever wrote it.

Every :class:`~autoware_carla_scenario.BaseScenario` has the built-in measures
(:data:`BUILT_IN_MEASURES`), which read the world generically.  A scenario
that knows better -- which actor *is* its cut-in vehicle -- replaces one with
:meth:`~autoware_carla_scenario.BaseScenario.register_measure`, or adds one of
its own.

Two things are keyed by measures, and neither knows the ODD:

* a scenario's ``controls`` (its config): which of its parameters sets which
  measure, and what it can stage;
* an ODD's mapping of its taxonomy onto them
  (:func:`~autoware_carla_scenario.odd.scenario_measure`, ``measure:`` in a
  binding file), which is how coverage is measured and how a sweep draws the
  scenario's parameters from the ODD.

How the ego drives what a run sets up -- a collision, leaving the road -- is
not a measure but a **metric** (:mod:`autoware_carla_scenario.metrics`): an
outcome, which no ODD maps onto and a condition watches instead.

The vehicle ahead, along the ego's lane
---------------------------------------
:data:`VEHICLE_AHEAD_GAP_M` is the free road between the ego and the vehicle
ahead, measured along the ego's lane on the Lanelet2 map:

* the **ego's lane** is the lanelet the ego is on (the one under it whose
  centreline runs closest to its heading; where lanes are stacked -- an
  elevated road over a street -- the one at the ego's height), the
  lanelets following it -- every branch, up to :data:`AHEAD_RANGE_M` ahead,
  for the measure does not know the route -- and back from it, one way only,
  through the lanelet that leads into each: of those before it, one that is
  no left or right turn, then the straightest, then the lowest id (#3400);
  its arc length ``s`` runs along their centrelines, continued from one to
  the next;
* a vehicle **counts** when it is on one of those lanelets or on a lanelet
  beside one (its left or right neighbour in the routing graph, a lane change
  allowed or not), and its origin is further along the lane than the ego's;
* the **gap** is ``s`` of its rear bumper less ``s`` of the ego's front bumper,
  each bumper the middle of the actor's bounding box's end along its own
  heading (:class:`Bumpers`), projected onto the ego's lane: onto the lanelet
  the vehicle is on, or the one it is beside, and those around it.  A vehicle
  on the ego's lane that overlaps it reads a negative gap; one in a lane
  beside that overlaps it is alongside, not ahead, and does not count (it
  would hide the vehicle that is ahead).

The lane is found once and kept while its lanelet is still the ego's (no
lanelet overlapping it where the lane branches or merges runs closer to the
ego's heading), and a vehicle is placed on it by the lane's own lanelets,
not by searching the map, so a reading costs a few milliseconds with ten
vehicles around.  :func:`prepare_vehicle_ahead` builds the routing graph
the lane is read from before a run.

So the gap does not depend on how the lanelets beside each other are cut or
how long they are, and on a curve it is the distance along the road.  Where
there is no lane to measure along -- no Lanelet2 map loaded, or the ego on no
lanelet that runs its way -- the measure falls back to the **geometric**
definition: a vehicle ahead of the ego's origin within three
:data:`LANE_HALF_WIDTH_M` of its centre line (5.25 m: its lane or a lane
beside it), but not one alongside in the next lane, the gap bumper to bumper
along the ego's heading.  Which definition read the gap is recorded
(:func:`vehicle_ahead_definitions`).

:data:`VEHICLE_AHEAD_RELATIVE_SPEED_KPH` is read in the same frame: the
lead's velocity along the lane's tangent at its rear bumper, less the ego's
along the tangent at its front bumper.

The stop line ahead
------------------
:data:`STOP_LINE_DISTANCE_M` is read along the same lane: ``s`` of the
nearest stop line ahead a vehicle stops at -- a traffic light's, a stop
sign's or a road marking's, as the map's stop-line index has them and a
``stop_line_offset`` binding finds them
(:class:`~autoware_carla_scenario.route.stop_index.StopLineIndex`), lying
across any lanelet of the lane, a junction's own lines past its entry left
out -- less ``s`` of the ego's front bumper, up to :data:`AHEAD_RANGE_M`.  A
stop line is placed on the lanelet it lies across, where its middle
projects (the index's station).  Nothing is read without a
lane to read along.  This is version 2 of the measure
(:data:`STOP_LINE_DISTANCE_VERSION`); version 1 also read a detection
area's line, any traffic sign's, and a line inside a junction, on the
lanelet whose element named it.

These are version 2 of the vehicle-ahead measures (:attr:`Measure.version`);
version 1 was centre to centre along the ego's heading, a vehicle counted
within three half-lanes of the ego's centre line.  Coverage keeps the two
apart (docs/odd.md, "Measure versions").

A pedestrian's speed is measured from where it stood the frame it was last
read to where it stands now, over the simulated time between
(:class:`~autoware_carla_scenario.kinematics.walker_motion.WalkerVelocities`):
CARLA's walker controller moves its walker by placing it, so its
``get_velocity()`` reads 0.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Optional

import lanelet2.core
import lanelet2.geometry

from .constants import BUMPER_PROBE_ROLE_NAME, EGO_ROLE_NAME
from .coordinate.map_manager import MapManager
from .coordinate.stacked import STACKED_HEIGHT_TOLERANCE_M
from .coordinate.transform import (
    _project_with_height,
    carla_xy_to_map,
    lanelets_beside,
    map_xy_to_carla,
)
from .entity_role import find_actor_in_world
from .kinematics.walker_motion import WalkerVelocities, simulated_seconds
from .metrics import _in_frame, is_metric
from .trajectory.relative_lane import _lane_behind
from .utils.clearance import actor_vertical_span, on_another_level

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

    from .scenario_base import BaseScenario

__all__ = [
    "AHEAD_RANGE_M",
    "ALONG_LANE",
    "BUILT_IN_MEASURES",
    "Bumpers",
    "CROSSING_PEDESTRIAN_GAP_M",
    "CROSSING_PEDESTRIAN_SPEED_MS",
    "EGO_LANE_HEADING_DEG",
    "GEOMETRIC",
    "LANE_HALF_WIDTH_M",
    "Measure",
    "ON_LANELET_M",
    "PEDESTRIAN_LATERAL_M",
    "PEDESTRIAN_MOVING_MS",
    "PROBE_ROLE",
    "STOP_LINE_DISTANCE_M",
    "STOP_LINE_DISTANCE_VERSION",
    "VEHICLE_AHEAD_GAP_M",
    "VEHICLE_AHEAD_RELATIVE_SPEED_KPH",
    "VEHICLE_AHEAD_VERSION",
    "bumpers_of",
    "bumpers_of_box",
    "check_measure_key",
    "in_ego_frame",
    "measure_version",
    "measured_scenario",
    "prepare_vehicle_ahead",
    "read_measure",
    "set_measured_scenario",
    "stop_line_distance_between",
    "stop_line_lane",
    "vehicle_ahead_definition",
    "vehicle_ahead_definitions",
    "vehicle_ahead_gap_between",
]

logger = logging.getLogger(__name__)

#: Metres of free road, along the ego's lane, to the nearest vehicle ahead in
#: its lane or a lane beside it: its rear bumper less the ego's front bumper.
VEHICLE_AHEAD_GAP_M = "vehicle_ahead_gap_m"
#: That vehicle's speed along the ego's lane less the ego's, in km/h.
VEHICLE_AHEAD_RELATIVE_SPEED_KPH = "vehicle_ahead_relative_speed_kph"
#: Metres ahead of the ego the nearest moving pedestrian ahead was when it
#: was first seen moving there (held while it crosses, not re-measured;
#: recorded for every moving pedestrian ahead, so one walking behind a nearer
#: one keeps the gap it set off at).
CROSSING_PEDESTRIAN_GAP_M = "crossing_pedestrian_gap_m"
#: That pedestrian's speed, in m/s.
CROSSING_PEDESTRIAN_SPEED_MS = "crossing_pedestrian_speed_ms"
#: Metres along the ego's lane from its front bumper to the nearest stop line
#: ahead.
STOP_LINE_DISTANCE_M = "stop_line_distance_m"

#: The version of the vehicle-ahead measures' definition (the module
#: docstring): 2, bumper to bumper along the ego's lane on the map.
VEHICLE_AHEAD_VERSION = 2
#: The version of :data:`STOP_LINE_DISTANCE_M`'s definition: 2, the stop
#: lines a vehicle stops at, as the map's stop-line index reads them.
STOP_LINE_DISTANCE_VERSION = 2
#: The vehicle ahead was read along the ego's lane on the Lanelet2 map.
ALONG_LANE = "along_lane"
#: The vehicle ahead was read along the ego's heading: no lane to read along.
GEOMETRIC = "geometric"

#: How far ahead a road user counts as ahead of the ego, in metres.
AHEAD_RANGE_M = 100.0
#: Half a lane's width, in metres.  Without a lane to measure along (the
#: geometric definition), a vehicle within three times this of the ego's
#: centre line is in its lane or a lane beside it.
LANE_HALF_WIDTH_M = 1.75
#: How far outside a lanelet's bounds a vehicle's origin may be and still be
#: on it, in metres: what the boundary's float error needs, no more.
ON_LANELET_M = 0.2
#: The largest angle, in degrees, between the ego's heading and the
#: centreline of a lanelet under it for that lanelet to be the ego's.
EGO_LANE_HEADING_DEG = 60.0
#: How far to either side of the ego's centre line a pedestrian ahead counts.
PEDESTRIAN_LATERAL_M = 10.0
#: The speed above which a pedestrian is moving rather than standing, in m/s.
PEDESTRIAN_MOVING_MS = 0.5

_KMH_PER_MS = 3.6
#: Lanelets nearest a point that are asked first whether they hold it
#: (twice as many again while every one asked does: a big junction).
_CANDIDATES = 16
#: Segments of a polyline per block whose bounding box is checked first.
_BLOCK = 16
#: How far above or below the ego a vehicle is on no road of the ego's, in
#: metres.
_OFF_THE_ROAD_M = 100.0
#: The role name of the vehicle placement.vehicle_bumpers() spawns, high
#: above the map, to measure a blueprint; never a vehicle ahead.  The same
#: name as :data:`~autoware_carla_scenario.constants.BUMPER_PROBE_ROLE_NAME`,
#: kept here for the code that imports it from this module.
PROBE_ROLE = BUMPER_PROBE_ROLE_NAME
#: How far the ego, found on no lanelet, moves (m) or turns (degrees) before
#: the map is searched for its lanelet again.
_NOWHERE_M = 2.0
_NOWHERE_DEG = 5.0
#: How far apart along a lanelet's bound it is asked whether it runs inside
#: the ego's lanelet, in metres.
_RIVAL_STEP_M = 1.0
#: Metres of lane looked along beyond a lanelet, either way, to project a
#: point near its end onto: more than a vehicle's length.
_REACH_MARGIN_M = 15.0


@dataclass(frozen=True)
class Measure:
    """A quantity a run sets up, read off the world.

    Attributes:
        key: Its key, e.g. :data:`VEHICLE_AHEAD_GAP_M`.
        read: Reads it from the world; ``None`` when there is nothing to read.
        unit: The unit it is read in.
        text: A description.
        version: The version of its definition: raised whenever what it
            reads changes meaning, so coverage measured with one is not
            merged with coverage measured with another (docs/odd.md,
            "Measure versions").
    """

    key: str
    read: Callable[[carla.World], Optional[float]]
    unit: str = ""
    text: str = ""
    version: int = 1


@dataclass(frozen=True)
class Bumpers:
    """Where a vehicle's bumpers are: metres from its origin along its heading.

    Read off its bounding box (:func:`bumpers_of`), or, before it is spawned,
    off its blueprint (:func:`~autoware_carla_scenario.placement.vehicle_bumpers`).
    Zero for both reads centre to centre.

    Attributes:
        front: From its origin forward to its front bumper.
        rear: From its origin back to its rear bumper (a distance, positive).
    """

    front: float = 0.0
    rear: float = 0.0


def bumpers_of_box(box: "carla.BoundingBox") -> Bumpers:
    """The bumpers of a vehicle whose bounding box is *box* (in its frame)."""
    centre = float(box.location.x)
    half = float(box.extent.x)
    return Bumpers(front=centre + half, rear=half - centre)


def bumpers_of(actor: "carla.Actor") -> Bumpers:
    """*actor*'s bumpers, from its bounding box; zero when it has none."""
    try:
        box = actor.bounding_box
    except AttributeError:
        return Bumpers()
    return bumpers_of_box(box)


# ---------------------------------------------------------------------------
# The ego's frame (pedestrians, and the geometric fallback)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Around:
    """A pedestrian, seen from the ego: metres ahead and to the side, speed."""

    actor_id: int
    ahead: float
    lateral: float
    #: Its own speed, in m/s.
    speed: float


@dataclass(frozen=True)
class _Lead:
    """The vehicle ahead: the gap to it, and how fast it pulls away."""

    gap: float
    #: Its velocity along the frame less the ego's, in m/s.
    closing: float


class _Cache:
    """What was read for which world at which frame: (id(world), frame), and
    the pedestrians around the ego and the vehicle ahead then.

    The world is held too: a world freed and another made may get the same
    ``id()``, and its first frames would be read off the old one's cache."""

    world: Optional["carla.World"] = None
    at: Optional[tuple[int, int]] = None
    around: Optional[list[_Around]] = None
    lead_at: Optional[tuple[int, int]] = None
    lead: Optional[_Lead] = None


_CACHE = _Cache()
#: Pedestrian actor id -> how far ahead of the ego it was when it set off.
_SET_OFF: dict[int, float] = {}
#: Definition -> how many frames the vehicle ahead was read with it.
_DEFINITIONS: dict[str, int] = {}
#: What the run has been warned of already (warned once a run).
_WARNED: dict[str, int] = {}
#: The pedestrians' velocities, measured from where they stood (a run's).
_WALKERS = WalkerVelocities()


def _frame_of(world: "carla.World") -> Optional[int]:
    try:
        return int(world.get_snapshot().frame)
    except Exception:
        return None


def _frame_key(world: "carla.World") -> Optional[tuple[int, int]]:
    held = _CACHE.world
    if held is None or held is not world:
        _CACHE.world = world
        _CACHE.at, _CACHE.around = None, None
        _CACHE.lead_at, _CACHE.lead = None, None
    frame = _frame_of(world)
    if frame is None:
        return None
    return (id(world), int(frame))


def _around(world: "carla.World") -> Optional[list[_Around]]:
    """Every pedestrian, in the ego's frame; once per frame."""
    at = _frame_key(world)
    if at is not None and _CACHE.at is not None and at == _CACHE.at:
        return _CACHE.around
    found: Optional[list[_Around]]
    try:
        # The ego by id, and only the walkers: not every actor on the map.
        ego = find_actor_in_world(world, EGO_ROLE_NAME)
        found = (
            None
            if ego is None
            else _pedestrians_around(
                ego,
                list(world.get_actors().filter("walker.*")),
                simulated_seconds(world),
            )
        )
    except Exception:
        found = None
    _CACHE.at, _CACHE.around = at, found
    return found


def in_ego_frame(
    ego: "carla.Transform", location: "carla.Location"
) -> tuple[float, float]:
    """*location* seen from an ego at *ego*: ``(ahead, lateral)`` in metres.

    ``ahead`` is along the ego's heading, ``lateral`` across it (positive to
    the ego's right, CARLA's left-handed frame), both from the ego's origin.
    The pedestrian measures read in it, and the vehicle-ahead measures where
    there is no lane to read along.
    """
    return _in_frame(ego, location.x, location.y)


def _pedestrians_around(
    ego: "carla.Actor", actors: "list[carla.Actor]", elapsed: Optional[float] = None
) -> list[_Around]:
    """*actors*' walkers in *ego*'s frame, each with its speed measured from
    where it stood when last read (*elapsed* the simulated time now; without
    one, what CARLA reports).  A walker on another level of road -- on a
    footbridge over the ego, or in an underpass beneath it -- is not around
    it (#1587); its speed is still measured, so it reads true once the
    walker comes down to the ego's level.  One on the same road climbing or
    falling away is around
    (:func:`~autoware_carla_scenario.utils.clearance.on_another_level`)."""
    transform = ego.get_transform()
    ego_span = actor_vertical_span(ego, transform)
    found: list[_Around] = []
    for actor in actors:
        if actor.id == ego.id or not actor.type_id.startswith("walker."):
            continue
        placed = actor.get_transform()
        location = placed.location
        velocity = _WALKERS.walker(actor, elapsed, location)
        ahead, lateral = in_ego_frame(transform, location)
        if on_another_level(
            ego_span, actor_vertical_span(actor, placed), math.hypot(ahead, lateral)
        ):
            continue
        found.append(
            _Around(
                actor_id=actor.id,
                ahead=ahead,
                lateral=lateral,
                speed=math.hypot(velocity.x, velocity.y),
            )
        )
    return found


# ---------------------------------------------------------------------------
# A vehicle, as the vehicle-ahead measures see it
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Vehicle:
    """Where a vehicle is (CARLA world, yaw in radians), its bumpers, its
    velocity.  Its height ``z`` tells the lanelet it is on from one stacked
    over or under it (#1595)."""

    x: float
    y: float
    z: float
    yaw: float
    front: float
    rear: float
    vx: float = 0.0
    vy: float = 0.0

    def bumper(self, ahead: float) -> tuple[float, float]:
        """The point *ahead* metres along its heading from its origin."""
        return (
            self.x + ahead * math.cos(self.yaw),
            self.y + ahead * math.sin(self.yaw),
        )


def _placed(transform: "carla.Transform", bumpers: Bumpers) -> _Vehicle:
    return _Vehicle(
        x=float(transform.location.x),
        y=float(transform.location.y),
        z=float(transform.location.z),
        yaw=math.radians(float(transform.rotation.yaw)),
        front=bumpers.front,
        rear=bumpers.rear,
    )


def _moving(actor: "carla.Actor") -> _Vehicle:
    transform = actor.get_transform()
    bumpers = bumpers_of(actor)
    velocity = actor.get_velocity()
    return _Vehicle(
        x=float(transform.location.x),
        y=float(transform.location.y),
        z=float(transform.location.z),
        yaw=math.radians(float(transform.rotation.yaw)),
        front=bumpers.front,
        rear=bumpers.rear,
        vx=float(velocity.x),
        vy=float(velocity.y),
    )


# ---------------------------------------------------------------------------
# The ego's lane on the Lanelet2 map
# ---------------------------------------------------------------------------


def _box_d2(box: tuple[float, float, float, float], x: float, y: float) -> float:
    """The squared distance from ``(x, y)`` to the box
    ``(min_x, min_y, max_x, max_y)``; 0 inside it."""
    dx = 0.0
    if x < box[0]:
        dx = box[0] - x
    elif x > box[2]:
        dx = x - box[2]
    dy = 0.0
    if y < box[1]:
        dy = box[1] - y
    elif y > box[3]:
        dy = y - box[3]
    return dx * dx + dy * dy


def _blocks(
    xs: list[float], ys: list[float], segments: int
) -> list[tuple[float, float, float, float]]:
    """The bounding box of each run of :data:`_BLOCK` segments of a polyline
    through ``xs, ys``; segment ``i`` runs from point ``i`` to point
    ``(i + 1) % len(xs)`` (so a closed polygon's last edge comes back)."""
    boxes: list[tuple[float, float, float, float]] = []
    n = len(xs)
    for first in range(0, segments, _BLOCK):
        last = min(first + _BLOCK, segments)
        min_x, min_y = xs[first], ys[first]
        max_x, max_y = min_x, min_y
        for i in range(first + 1, last + 1):
            x, y = xs[i % n], ys[i % n]
            min_x, max_x = min(min_x, x), max(max_x, x)
            min_y, max_y = min(min_y, y), max(max_y, y)
        boxes.append((min_x, min_y, max_x, max_y))
    return boxes


def _union(
    boxes: list[tuple[float, float, float, float]],
) -> list[tuple[float, float, float, float]]:
    """The bounding box of each run of :data:`_BLOCK` of *boxes*."""
    groups: list[tuple[float, float, float, float]] = []
    for first in range(0, len(boxes), _BLOCK):
        min_x, min_y, max_x, max_y = boxes[first]
        for k in range(first + 1, min(first + _BLOCK, len(boxes))):
            box = boxes[k]
            min_x, min_y = min(min_x, box[0]), min(min_y, box[1])
            max_x, max_y = max(max_x, box[2]), max(max_y, box[3])
        groups.append((min_x, min_y, max_x, max_y))
    return groups


class _Line:
    """A lanelet's centreline in CARLA world coordinates, with its arc length.

    Its segments are bounded in blocks of :data:`_BLOCK`, and the blocks in
    groups of as many, so a projection reads only the groups and blocks that
    can hold the nearest foot: a lanelet of a real map runs to thousands of
    points."""

    xs: list[float]
    ys: list[float]
    s: list[float]
    boxes: list[tuple[float, float, float, float]]
    groups: list[tuple[float, float, float, float]]

    def __init__(self, xs: list[float], ys: list[float]) -> None:
        self.xs = xs
        self.ys = ys
        s = [0.0]
        for i in range(1, len(xs)):
            s.append(s[-1] + math.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1]))
        self.s = s
        self.boxes = _blocks(xs, ys, max(len(xs) - 1, 0))
        self.groups = _union(self.boxes)

    @property
    def length(self) -> float:
        return self.s[-1]

    def project(self, x: float, y: float) -> tuple[float, float, float]:
        """The foot of ``(x, y)`` on the line, clamped to it: its arc length,
        the squared distance to it, and the line's heading there (radians,
        CARLA's yaw).  Of feet equally near, the first along the line."""
        best_s = 0.0
        best_d2 = math.inf
        best_yaw = 0.0
        best_i = -1
        segments = len(self.xs) - 1
        blocks = len(self.boxes)
        groups = sorted([(_box_d2(g, x, y), n) for n, g in enumerate(self.groups)])
        for group_bound, n in groups:
            if group_bound > best_d2:
                break
            first_block = n * _BLOCK
            order = sorted(
                [
                    (_box_d2(self.boxes[k], x, y), k)
                    for k in range(first_block, min(first_block + _BLOCK, blocks))
                ]
            )
            for bound, k in order:
                if bound > best_d2:
                    break
                first = k * _BLOCK
                for i in range(first, min(first + _BLOCK, segments)):
                    ax, ay = self.xs[i], self.ys[i]
                    dx, dy = self.xs[i + 1] - ax, self.ys[i + 1] - ay
                    seg2 = dx * dx + dy * dy
                    if seg2 <= 0.0:
                        continue
                    t = min(max(((x - ax) * dx + (y - ay) * dy) / seg2, 0.0), 1.0)
                    fx, fy = ax + t * dx, ay + t * dy
                    d2 = (x - fx) * (x - fx) + (y - fy) * (y - fy)
                    if d2 < best_d2 or (d2 == best_d2 and i < best_i):
                        best_d2 = d2
                        best_i = i
                        best_s = self.s[i] + t * math.sqrt(seg2)
                        best_yaw = math.atan2(dy, dx)
        if best_d2 == math.inf and self.xs:  # a single point
            best_d2 = (x - self.xs[0]) ** 2 + (y - self.ys[0]) ** 2
        return best_s, best_d2, best_yaw


class _Area:
    """A lanelet's outline (its left bound, then its right bound back) in
    CARLA world coordinates: what holds a point, as Lanelet2's distance to
    the lanelet reads it, without searching the whole map."""

    xs: list[float]
    ys: list[float]
    box: tuple[float, float, float, float]
    boxes: list[tuple[float, float, float, float]]
    groups: list[tuple[float, float, float, float]]

    def __init__(self, xs: list[float], ys: list[float]) -> None:
        self.xs = xs
        self.ys = ys
        self.box = (min(xs), min(ys), max(xs), max(ys))
        self.boxes = _blocks(xs, ys, len(xs))
        self.groups = _union(self.boxes)

    def holds(self, x: float, y: float) -> bool:
        """Whether ``(x, y)`` is inside the outline or within
        :data:`ON_LANELET_M` of it."""
        margin = ON_LANELET_M
        box = self.box
        if (
            x < box[0] - margin
            or x > box[2] + margin
            or y < box[1] - margin
            or y > box[3] + margin
        ):
            return False
        return self._inside(x, y) or self._near_edge(x, y, margin)

    def deep_inside(self, x: float, y: float) -> bool:
        """Whether ``(x, y)`` is inside the outline by more than
        :data:`ON_LANELET_M`: not on a boundary the lanelet shares."""
        box = self.box
        if x < box[0] or x > box[2] or y < box[1] or y > box[3]:
            return False
        return self._inside(x, y) and not self._near_edge(x, y, ON_LANELET_M)

    def _inside(self, x: float, y: float) -> bool:
        n = len(self.xs)
        blocks = len(self.boxes)
        inside = False
        for g, group in enumerate(self.groups):
            # A ray from (x, y) towards +x crosses only edges that span y and
            # reach past x.
            if y < group[1] or y > group[3] or x > group[2]:
                continue
            for k in range(g * _BLOCK, min((g + 1) * _BLOCK, blocks)):
                block = self.boxes[k]
                if y < block[1] or y > block[3] or x > block[2]:
                    continue
                first = k * _BLOCK
                for i in range(first, min(first + _BLOCK, n)):
                    j = i + 1 if i + 1 < n else 0
                    yi, yj = self.ys[i], self.ys[j]
                    if (yi > y) != (yj > y):
                        cross = self.xs[i] + (y - yi) * (self.xs[j] - self.xs[i]) / (
                            yj - yi
                        )
                        if x < cross:
                            inside = not inside
        return inside

    def _near_edge(self, x: float, y: float, margin: float) -> bool:
        n = len(self.xs)
        blocks = len(self.boxes)
        margin2 = margin * margin
        for g, group in enumerate(self.groups):
            if _box_d2(group, x, y) > margin2:
                continue
            for k in range(g * _BLOCK, min((g + 1) * _BLOCK, blocks)):
                if _box_d2(self.boxes[k], x, y) > margin2:
                    continue
                first = k * _BLOCK
                for i in range(first, min(first + _BLOCK, n)):
                    j = i + 1 if i + 1 < n else 0
                    ax, ay = self.xs[i], self.ys[i]
                    dx, dy = self.xs[j] - ax, self.ys[j] - ay
                    seg2 = dx * dx + dy * dy
                    t = 0.0
                    if seg2 > 0.0:
                        t = min(max(((x - ax) * dx + (y - ay) * dy) / seg2, 0.0), 1.0)
                    fx, fy = ax + t * dx, ay + t * dy
                    if (x - fx) * (x - fx) + (y - fy) * (y - fy) <= margin2:
                        return True
        return False


class _Lines:
    """Centrelines and outlines by lanelet id, for the map they were read off.

    The map itself is held, not its ``id()``: a map freed and another loaded
    may get the same ``id()``, and would be read with the old one's lines."""

    lanelet_map: Optional[lanelet2.core.LaneletMap] = None
    #: Raised each time another map is read: what a lane frame was built on.
    generation: int = 0
    by_id: dict[int, _Line] = {}
    areas: dict[int, _Area] = {}
    #: Every lanelet's bounding box (id, min x, min y, max x, max y), in
    #: CARLA world coordinates; read once a map.
    boxes: list[tuple[int, float, float, float, float]] = []


_LINES = _Lines()


def _forget_other_maps(lanelet_map: lanelet2.core.LaneletMap) -> None:
    """Drop what was read off a map other than *lanelet_map*."""
    held = _LINES.lanelet_map
    if held is None or held is not lanelet_map:
        _LINES.lanelet_map = lanelet_map
        _LINES.by_id = {}
        _LINES.areas = {}
        _LINES.boxes = []
        _LINES.generation += 1


def _line(lanelet_id: int) -> _Line:
    """The centreline of *lanelet_id* in CARLA world coordinates."""
    mm = MapManager.get_instance()
    lanelet_map = mm.lanelet_map
    _forget_other_maps(lanelet_map)
    if lanelet_id in _LINES.by_id:
        return _LINES.by_id[lanelet_id]
    offset = mm.mgrs_offset
    xs: list[float] = []
    ys: list[float] = []
    for point in lanelet_map.laneletLayer[lanelet_id].centerline:
        x, y = map_xy_to_carla(float(point.x), float(point.y), offset)
        xs.append(x)
        ys.append(y)
    line = _Line(xs, ys)
    _LINES.by_id[lanelet_id] = line
    return line


def _area(lanelet_id: int) -> _Area:
    """The outline of *lanelet_id* in CARLA world coordinates."""
    mm = MapManager.get_instance()
    lanelet_map = mm.lanelet_map
    _forget_other_maps(lanelet_map)
    if lanelet_id in _LINES.areas:
        return _LINES.areas[lanelet_id]
    offset = mm.mgrs_offset
    lanelet = lanelet_map.laneletLayer[lanelet_id]
    xs: list[float] = []
    ys: list[float] = []
    for point in lanelet.leftBound:
        x, y = map_xy_to_carla(float(point.x), float(point.y), offset)
        xs.append(x)
        ys.append(y)
    right_xs: list[float] = []
    right_ys: list[float] = []
    for point in lanelet.rightBound:
        x, y = map_xy_to_carla(float(point.x), float(point.y), offset)
        right_xs.append(x)
        right_ys.append(y)
    for i in range(len(right_xs) - 1, -1, -1):
        xs.append(right_xs[i])
        ys.append(right_ys[i])
    area = _Area(xs, ys)
    _LINES.areas[lanelet_id] = area
    return area


def _lanelets_at(x: float, y: float) -> list[int]:
    """The lanelets of the whole map whose bounds hold the CARLA world point
    ``(x, y)``: asked of the nearest :data:`_CANDIDATES`, then of twice as
    many while every one asked holds it (a junction where many overlap)."""
    mm = MapManager.get_instance()
    map_x, map_y = carla_xy_to_map(x, y, mm.mgrs_offset)
    point = lanelet2.core.BasicPoint2d(map_x, map_y)
    asked = _CANDIDATES
    while True:
        nearest = lanelet2.geometry.findNearest(
            mm.lanelet_map.laneletLayer, point, asked
        )
        found: list[int] = []
        for distance, lanelet in nearest:
            if float(distance) <= ON_LANELET_M:
                found.append(int(lanelet.id))
        if len(nearest) < asked or len(found) < asked:
            return found
        asked *= 2


def _angle_between(a: float, b: float) -> float:
    """The angle between two headings, in radians, in [0, pi]."""
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))


def _runs_closer(angle: float, d2: float, best_angle: float, best_d2: float) -> bool:
    """Whether a lanelet at *angle* to the ego's heading, its centreline *d2*
    (squared) away, is the ego's rather than one at *best_angle*,
    *best_d2*: the closer heading, and of equal ones the nearer line."""
    return angle < best_angle - 1e-9 or (
        abs(angle - best_angle) <= 1e-9 and d2 < best_d2
    )


def _at_the_egos_level(
    ego: _Vehicle, running: list[tuple[int, float, float]]
) -> list[tuple[int, float, float]]:
    """Of *running* (``(lanelet, angle, d2)``), those at the ego's level: no
    more than ``STACKED_HEIGHT_TOLERANCE_M`` farther from its height than the
    nearest, their centreline's height at its foot read as
    :func:`~autoware_carla_scenario.coordinate.transform.on_lanelet` reads it.
    Lanelets overlapping on one level -- a junction's -- all stay; of lanes
    stacked over one another -- an elevated road and the street beneath it --
    only the ego's does (#1595).  All stay where the map's height offset is
    not known."""
    mm = MapManager.get_instance()
    try:
        z_offset = mm.z_offset
    except RuntimeError:
        return running
    layer = mm.lanelet_map.laneletLayer
    x, y = carla_xy_to_map(ego.x, ego.y, mm.mgrs_offset)
    z = ego.z + z_offset
    heights: list[float] = []
    for lanelet_id, _angle, _d2 in running:
        heights.append(_project_with_height(layer[lanelet_id], x, y, z)[0])
    nearest = min(heights)
    level: list[tuple[int, float, float]] = []
    for i in range(len(running)):
        if heights[i] <= nearest + STACKED_HEIGHT_TOLERANCE_M:
            level.append(running[i])
    return level


def _ego_lanelet(ego: _Vehicle) -> Optional[int]:
    """The lanelet the ego is on: of those under it at its level (where lanes
    are stacked, :func:`_at_the_egos_level`), the one whose centreline runs
    closest to its heading (within :data:`EGO_LANE_HEADING_DEG`)."""
    limit = math.radians(EGO_LANE_HEADING_DEG)
    running: list[tuple[int, float, float]] = []
    for lanelet_id in _lanelets_at(ego.x, ego.y):
        _s, d2, yaw = _line(lanelet_id).project(ego.x, ego.y)
        angle = _angle_between(yaw, ego.yaw)
        if _runs_closer(angle, d2, limit, math.inf):
            running.append((lanelet_id, angle, d2))
    if len(running) > 1:
        # Only where several run its way: heights are read off Lanelet2's
        # centreline, slow for a long lanelet.
        running = _at_the_egos_level(ego, running)
    best: Optional[int] = None
    best_angle = limit
    best_d2 = math.inf
    for lanelet_id, angle, d2 in running:
        if _runs_closer(angle, d2, best_angle, best_d2):
            best, best_angle, best_d2 = lanelet_id, angle, d2
    return best


def _runs_inside(
    area: _Area, line: _Line, xs: list[float], ys: list[float], limit: float
) -> bool:
    """Whether the polyline ``xs, ys`` runs through the inside of *area*
    within *limit* (radians) of *line*'s heading there: asked every
    :data:`_RIVAL_STEP_M` along it (half a step in, then a step apart), for
    an overlap runs metres -- within a long segment too, which a sparse map
    draws a straight with."""
    travelled = 0.0
    next_at = _RIVAL_STEP_M / 2
    for i in range(len(xs) - 1):
        dx = xs[i + 1] - xs[i]
        dy = ys[i + 1] - ys[i]
        length = math.hypot(dx, dy)
        if length == 0.0:
            continue
        yaw = math.atan2(dy, dx)
        while next_at <= travelled + length:
            t = (next_at - travelled) / length
            next_at += _RIVAL_STEP_M
            mx = xs[i] + t * dx
            my = ys[i] + t * dy
            if not area.deep_inside(mx, my):
                continue
            _s, _d2, along = line.project(mx, my)
            if _angle_between(yaw, along) < limit:
                return True
        travelled += length
    return False


def _lanelet_boxes() -> list[tuple[int, float, float, float, float]]:
    """Every lanelet of the map with its bounding box in CARLA world
    coordinates: read off its bounds once a map (Lanelet2's own
    ``LaneletLayer.search`` scans the layer on every call)."""
    mm = MapManager.get_instance()
    lanelet_map = mm.lanelet_map
    _forget_other_maps(lanelet_map)
    if _LINES.boxes:
        return _LINES.boxes
    offset = mm.mgrs_offset
    boxes: list[tuple[int, float, float, float, float]] = []
    for lanelet in lanelet_map.laneletLayer:
        min_x, min_y = math.inf, math.inf
        max_x, max_y = -math.inf, -math.inf
        for bound in (lanelet.leftBound, lanelet.rightBound):
            for point in bound:
                x, y = map_xy_to_carla(float(point.x), float(point.y), offset)
                min_x, max_x = min(min_x, x), max(max_x, x)
                min_y, max_y = min(min_y, y), max(max_y, y)
        boxes.append((int(lanelet.id), min_x, min_y, max_x, max_y))
    _LINES.boxes = boxes
    return boxes


def _overlapping(lanelet_id: int) -> list[int]:
    """The lanelets other than *lanelet_id* that overlap it -- a bound of
    theirs runs through its inside, not along its boundary -- within
    :data:`EGO_LANE_HEADING_DEG` of its centreline there: what could hold the
    ego with it, and run its way.  Found among the lanelets whose bounding
    box meets a block of its outline (:func:`_lanelet_boxes`)."""
    mm = MapManager.get_instance()
    layer = mm.lanelet_map.laneletLayer
    offset = mm.mgrs_offset
    area = _area(lanelet_id)
    line = _line(lanelet_id)
    grow = 2 * ON_LANELET_M
    limit = math.radians(EGO_LANE_HEADING_DEG)
    candidates: list[int] = []
    whole = area.box
    for found_id, min_x, min_y, max_x, max_y in _lanelet_boxes():
        if (
            found_id == lanelet_id
            or max_x < whole[0] - grow
            or min_x > whole[2] + grow
            or max_y < whole[1] - grow
            or min_y > whole[3] + grow
        ):
            continue
        # Block by block: a long lanelet's whole box, on a bend, meets
        # lanelets nowhere near it.
        for box in area.boxes:
            if not (
                max_x < box[0] - grow
                or min_x > box[2] + grow
                or max_y < box[1] - grow
                or min_y > box[3] + grow
            ):
                candidates.append(found_id)
                break
    rivals: list[int] = []
    own = layer[lanelet_id]
    shared = {int(own.leftBound.id), int(own.rightBound.id)}
    for candidate in candidates:
        # Its bounds, not its centreline (which Lanelet2 computes slowly for
        # a long lanelet): a lanelet that overlaps the ego's, not merely
        # shares a boundary with it, runs a bound through its inside.
        found = layer[candidate]
        for bound in (found.leftBound, found.rightBound):
            if int(bound.id) in shared:
                continue  # the lane beside's boundary is the ego lanelet's
            xs: list[float] = []
            ys: list[float] = []
            for point in bound:
                x, y = map_xy_to_carla(float(point.x), float(point.y), offset)
                xs.append(x)
                ys.append(y)
            if _runs_inside(area, line, xs, ys, limit):
                rivals.append(candidate)
                break
    return rivals


class _LaneFrame:
    """The ego's lane: its lanelet, those following and the one before it,
    each with the ``s`` it starts at; and the lanelets beside them."""

    ego_lanelet: int
    #: Lanelet of the lane -> ``s`` at its start (the ego's lanelet's is 0).
    start: dict[int, float]
    #: Lanelet of the lane -> the one before it along the lane.
    parent: dict[int, int]
    #: Lanelet of the lane -> those after it (several where the lane branches).
    children: dict[int, list[int]]
    #: Lanelet beside the lane -> the lanelet of the lane it is beside.
    beside: dict[int, int]
    #: The lanelets the ego's could be told apart from only by heading: every
    #: lanelet overlapping it that runs within :data:`EGO_LANE_HEADING_DEG`
    #: of it somewhere -- the other branch where the lane forks, however the
    #: map cuts the branches, a lanelet merging into it -- and its siblings
    #: in the routing graph.
    rivals: list[int]

    def still_the_egos(self, ego: _Vehicle) -> bool:
        """Whether the ego's lanelet is still the one it is on: the ego is
        still on it, running its way, and no rival under the ego runs closer
        to its heading -- the rule :func:`_ego_lanelet` chooses by, asked of
        the lanelets that overlap the ego's where a lane branches or merges,
        so a moment's heading drift there does not hold the wrong branch.  A
        rival stacked over or under the ego's lanelet, not at the ego's level
        (:func:`_at_the_egos_level`), never displaces it (#1595)."""
        if not _area(self.ego_lanelet).holds(ego.x, ego.y):
            return False
        _s, d2, yaw = _line(self.ego_lanelet).project(ego.x, ego.y)
        angle = _angle_between(yaw, ego.yaw)
        if angle >= math.radians(EGO_LANE_HEADING_DEG):
            return False
        for rival in self.rivals:
            if not _area(rival).holds(ego.x, ego.y):
                continue
            _rs, rival_d2, rival_yaw = _line(rival).project(ego.x, ego.y)
            rival_angle = _angle_between(rival_yaw, ego.yaw)
            if not _runs_closer(rival_angle, rival_d2, angle, d2):
                continue
            # Asked only of a rival that would win: heights are read off
            # Lanelet2's centreline, slow for a long lanelet.
            level = _at_the_egos_level(
                ego,
                [(self.ego_lanelet, angle, d2), (rival, rival_angle, rival_d2)],
            )
            for lanelet_id, _angle, _d2 in level:
                if lanelet_id == rival:
                    return False
        return True

    def __init__(self, ego_lanelet: int, reach: float) -> None:
        """The lane from *ego_lanelet* on, until *reach* metres past its start.

        Every lanelet following one is on the lane -- each branch where the
        lane branches, for the measure does not know the route -- and the
        lane runs back one way only, where lanes merge, through the lanelet
        that leads into each (:func:`_lane_behind`: one that is no left or
        right turn, then the straightest), not the routing graph's first
        predecessor, which at a junction's exit is as often a turn (#3400)."""
        mm = MapManager.get_instance()
        graph = mm.routing_graph
        layer = mm.lanelet_map.laneletLayer
        self.ego_lanelet = ego_lanelet
        self.start = {ego_lanelet: 0.0}
        self.parent = {}
        self.children = {ego_lanelet: []}
        queue = [ego_lanelet]
        index = 0
        while index < len(queue):
            current = queue[index]
            index += 1
            end = self.start[current] + _line(current).length
            if end >= reach:
                continue
            for following in graph.following(layer[current]):
                next_id = int(following.id)
                if next_id in self.start:
                    continue
                self.start[next_id] = end
                self.parent[next_id] = current
                self.children[current].append(next_id)
                self.children[next_id] = []
                queue.append(next_id)
        # Back along the lane, so a point just behind the ego's lanelet has an
        # s too: one way back, along the lanelet that leads in (one that is no
        # left or right turn first, then the straightest).
        back = ego_lanelet
        behind = 0.0
        while behind < _REACH_MARGIN_M:
            behind_lanelet = _lane_behind(
                graph.previous(layer[back]), layer[back], graph
            )
            if behind_lanelet is None:
                break
            previous_id = int(behind_lanelet.id)
            if previous_id in self.start:
                break
            length = _line(previous_id).length
            self.start[previous_id] = self.start[back] - length
            self.parent[back] = previous_id
            self.children[previous_id] = [back]
            behind += length
            back = previous_id
        self.beside = {}
        for lanelet_id in list(self.start):
            for other in lanelets_beside(lanelet_id):
                if other not in self.start and other not in self.beside:
                    self.beside[other] = lanelet_id
        self.rivals = _overlapping(ego_lanelet)
        ego = layer[ego_lanelet]
        for previous_lanelet in graph.previous(ego):
            for sibling in graph.following(previous_lanelet):
                sibling_id = int(sibling.id)
                if sibling_id != ego_lanelet and sibling_id not in self.rivals:
                    self.rivals.append(sibling_id)
        for following_lanelet in graph.following(ego):
            for sibling in graph.previous(following_lanelet):
                sibling_id = int(sibling.id)
                if sibling_id != ego_lanelet and sibling_id not in self.rivals:
                    self.rivals.append(sibling_id)

    def reference(self, x: float, y: float) -> tuple[Optional[int], bool]:
        """The lanelet of the lane a vehicle at ``(x, y)`` is measured along,
        and whether the vehicle is beside the lane rather than on it: the
        lanelet of the lane it is on (the nearest centreline, where two
        hold it), or else the one beside the lanelet it is on; ``None`` when
        it is on neither.  Only the frame's own lanelets are asked."""
        on_lane: Optional[int] = None
        on_lane_d2 = math.inf
        for lanelet_id in self.start:
            if _area(lanelet_id).holds(x, y):
                _s, d2, _yaw = _line(lanelet_id).project(x, y)
                if d2 < on_lane_d2:
                    on_lane, on_lane_d2 = lanelet_id, d2
        found: Optional[int] = on_lane
        if found is not None:
            return found, False
        beside_d2 = math.inf
        for other in self.beside:
            if _area(other).holds(x, y):
                _s, d2, _yaw = _line(other).project(x, y)
                if d2 < beside_d2:
                    found, beside_d2 = self.beside[other], d2
        return found, found is not None

    def _around(self, lanelet_id: int) -> list[int]:
        """*lanelet_id* and the lanelets of the lane within
        :data:`_REACH_MARGIN_M` before and after it."""
        found = [lanelet_id]
        first = self.start[lanelet_id]
        last = first + _line(lanelet_id).length
        current = lanelet_id
        while current in self.parent:
            current = self.parent[current]
            found.append(current)
            if self.start[current] < first - _REACH_MARGIN_M:
                break
        queue = list(self.children[lanelet_id])
        index = 0
        while index < len(queue):
            current = queue[index]
            index += 1
            found.append(current)
            if self.start[current] < last + _REACH_MARGIN_M:
                queue.extend(self.children[current])
        return found

    def project(self, reference: int, x: float, y: float) -> tuple[float, float]:
        """``(s, heading)`` of the point ``(x, y)`` on the lane near
        *reference*: the foot on the nearest centreline of *reference* and
        the lanelets around it, and the lane's heading there."""
        best_s = 0.0
        best_yaw = 0.0
        best_d2 = math.inf
        for lanelet_id in self._around(reference):
            s, d2, yaw = _line(lanelet_id).project(x, y)
            if d2 < best_d2:
                best_s, best_yaw, best_d2 = self.start[lanelet_id] + s, yaw, d2
        return best_s, best_yaw


class _FrameMemo:
    """The last lane frame built, the ego's front bumper and height it was
    built for and the map (:attr:`_Lines.generation`): kept while the ego
    stays on its lanelet, at that level."""

    frame: Optional[_LaneFrame] = None
    front: float = 0.0
    #: The ego's height when the frame was built: one that has since climbed
    #: or dropped more than ``STACKED_HEIGHT_TOLERANCE_M`` -- placed on the
    #: deck over or under where it was -- is looked for again (#1595).
    z: float = 0.0
    generation: int = -1
    #: Where the ego was found on no lanelet running its way (x, y, yaw, z),
    #: so the map is not searched again until it has moved or turned.
    nowhere: Optional[tuple[float, float, float, float]] = None
    #: While :func:`_fresh_reads` holds: every read finds the ego's lanelet
    #: afresh, as if nothing had been read before, and keeps nothing.
    fresh: bool = False


_FRAME_MEMO = _FrameMemo()
#: Each other vehicle's own lane frame, by actor id, for :func:`gap_ahead_m`.
_FRAMES_OF: dict[int, _FrameMemo] = {}
#: How many lane frames were built: what a test reads to see one kept.
_FRAMES_BUILT: dict[str, int] = {"count": 0}


def _lane_frame(
    ego: _Vehicle, memo: Optional[_FrameMemo] = None
) -> Optional[_LaneFrame]:
    """The ego's lane; ``None`` with no Lanelet2 map, or the ego on no lanelet
    that runs its way.

    The frame reaches :data:`AHEAD_RANGE_M` past the end of the ego's lanelet,
    so it holds wherever on it the ego is: it is kept while that lanelet is
    still the ego's (:meth:`_LaneFrame.still_the_egos`) and the front bumper
    the same, and the whole map is searched for the ego's lanelet only when
    it is not.  Found on no lanelet, the ego is not searched for again until
    it has moved :data:`_NOWHERE_M` or turned :data:`_NOWHERE_DEG`."""
    mm = MapManager.get_instance()
    try:
        lanelet_map = mm.lanelet_map
    except RuntimeError:
        return None
    _forget_other_maps(lanelet_map)
    # Another vehicle's frame is kept apart (gap_ahead_m): reading it must
    # not cost the ego its own.  The fresh reads are the run's, for both.
    fresh = _FRAME_MEMO.fresh
    m = _FRAME_MEMO if memo is None else memo
    kept = m.frame
    if (
        not fresh
        and kept is not None
        and m.generation == _LINES.generation
        and m.front == ego.front
        and abs(ego.z - m.z) <= STACKED_HEIGHT_TOLERANCE_M
        and kept.still_the_egos(ego)
    ):
        return kept
    nowhere = m.nowhere
    if (
        not fresh
        and kept is None
        and nowhere is not None
        and m.generation == _LINES.generation
        and math.hypot(ego.x - nowhere[0], ego.y - nowhere[1]) < _NOWHERE_M
        and _angle_between(ego.yaw, nowhere[2]) < math.radians(_NOWHERE_DEG)
        and abs(ego.z - nowhere[3]) <= STACKED_HEIGHT_TOLERANCE_M
    ):
        return None
    frame: Optional[_LaneFrame] = None
    ego_lanelet = _ego_lanelet(ego)
    if ego_lanelet is not None:
        found: int = ego_lanelet
        reach = _line(found).length + ego.front + AHEAD_RANGE_M + _REACH_MARGIN_M
        frame = _LaneFrame(found, reach)
        _FRAMES_BUILT["count"] += 1
    if fresh:
        return frame
    m.frame, m.front = frame, ego.front
    m.z = ego.z
    m.generation = _LINES.generation
    m.nowhere = (ego.x, ego.y, ego.yaw, ego.z) if frame is None else None
    return frame


def _forget_lane_frame() -> None:
    """Forget the lane frame kept and the stop lines found on it: the next
    read finds the ego's lanelet afresh."""
    _FRAME_MEMO.frame, _FRAME_MEMO.front = None, 0.0
    _FRAME_MEMO.z, _FRAME_MEMO.generation = 0.0, -1
    _FRAME_MEMO.nowhere = None
    _STOP_LINES.frame, _STOP_LINES.at = None, []
    _FRAMES_OF.clear()


@contextmanager
def _fresh_reads() -> Iterator[None]:
    """Read every measure inside as a run reads it on its first tick: the
    ego's lanelet found afresh for each read, not the one a read before kept
    (#4001).

    The lane frame is kept while the ego stays on its lanelet, so a run
    driving where lanelets overlap keeps its lane; but a placement solver
    reads many trial poses, and with the frame kept each read would depend
    on the trial before it -- the pose it accepts could read otherwise at
    the start of the run.  What the run has kept is left as it was, so a
    placement during a run does not disturb the run's reads.  Also a
    decorator: ``@_fresh_reads()``."""
    was = _FRAME_MEMO.fresh
    stop_lines = (_STOP_LINES.frame, _STOP_LINES.at)
    _FRAME_MEMO.fresh = True
    try:
        yield
    finally:
        _FRAME_MEMO.fresh = was
        _STOP_LINES.frame, _STOP_LINES.at = stop_lines


@contextmanager
def _isolated_reads() -> Iterator[None]:
    """Read every measure inside from an empty memo, as a run reads on its
    first tick, letting the reads inside keep their frame for each other;
    what was kept before is put back on the way out (#4001).

    For a solver whose trials all read the same ego pose -- the vehicle
    ahead's moves only the other vehicle -- so the first read is fresh and
    the rest read the frame it found, which :func:`_fresh_reads` would
    build again for each.  Also a decorator: ``@_isolated_reads()``."""
    global _FRAME_MEMO, _STOP_LINES
    kept = (_FRAME_MEMO, _STOP_LINES)
    _FRAME_MEMO, _STOP_LINES = _FrameMemo(), _StopLines()
    try:
        yield
    finally:
        _FRAME_MEMO, _STOP_LINES = kept


# ---------------------------------------------------------------------------
# The vehicle ahead
# ---------------------------------------------------------------------------


class _EgoOnLane:
    """The ego on its lane: ``s`` of its origin and of its front bumper, and
    the lane's heading at its front bumper."""

    origin: float
    front: float
    yaw: float

    def __init__(self, frame: _LaneFrame, ego: _Vehicle) -> None:
        self.origin, _yaw = frame.project(frame.ego_lanelet, ego.x, ego.y)
        front_x, front_y = ego.bumper(ego.front)
        self.front, self.yaw = frame.project(frame.ego_lanelet, front_x, front_y)


def _ahead_along_lane(
    frame: _LaneFrame, ego: _Vehicle, on_lane: _EgoOnLane, other: _Vehicle
) -> Optional[_Lead]:
    found, beside = frame.reference(other.x, other.y)
    if found is None:
        return None
    reference: int = found
    origin, _yaw = frame.project(reference, other.x, other.y)
    if origin <= on_lane.origin:
        return None
    rear_x, rear_y = other.bumper(-other.rear)
    rear, yaw = frame.project(reference, rear_x, rear_y)
    gap = rear - on_lane.front
    if gap > AHEAD_RANGE_M:
        return None
    if beside and gap < 0.0:
        # Alongside the ego in the next lane, not ahead of it: it would hide
        # the vehicle that is.
        return None
    along = other.vx * math.cos(yaw) + other.vy * math.sin(yaw)
    ego_along = ego.vx * math.cos(on_lane.yaw) + ego.vy * math.sin(on_lane.yaw)
    return _Lead(gap=gap, closing=along - ego_along)


def _ahead_geometrically(ego: _Vehicle, other: _Vehicle) -> Optional[_Lead]:
    forward_x, forward_y = math.cos(ego.yaw), math.sin(ego.yaw)
    dx, dy = other.x - ego.x, other.y - ego.y
    ahead = dx * forward_x + dy * forward_y
    lateral = -dx * forward_y + dy * forward_x
    if ahead <= 0.0 or abs(lateral) > 3 * LANE_HALF_WIDTH_M:
        return None
    rear_x, rear_y = other.bumper(-other.rear)
    rear = (rear_x - ego.x) * forward_x + (rear_y - ego.y) * forward_y
    gap = rear - ego.front
    if gap > AHEAD_RANGE_M:
        return None
    if gap < 0.0 and abs(lateral) > LANE_HALF_WIDTH_M:
        return None  # alongside, in the next lane
    closing = (other.vx - ego.vx) * forward_x + (other.vy - ego.vy) * forward_y
    return _Lead(gap=gap, closing=closing)


def _nearest_ahead(
    ego: _Vehicle, others: list[_Vehicle]
) -> tuple[Optional[_Lead], str]:
    """The nearest of *others* ahead of *ego*, and the definition it was read
    with."""
    frame = _lane_frame(ego)
    nearest: Optional[_Lead] = None
    if frame is None:
        for other in others:
            lead = _ahead_geometrically(ego, other)
            if lead is not None and (nearest is None or lead.gap < nearest.gap):
                nearest = lead
        return nearest, GEOMETRIC
    on_lane = _EgoOnLane(frame, ego)
    for other in others:
        lead = _ahead_along_lane(frame, ego, on_lane, other)
        if lead is not None and (nearest is None or lead.gap < nearest.gap):
            nearest = lead
    return nearest, ALONG_LANE


def vehicle_ahead_definition(ego: "carla.Transform") -> str:
    """The definition the vehicle-ahead measures read with for an ego at
    *ego*: :data:`ALONG_LANE`, or :data:`GEOMETRIC` without a lane to read
    along (no Lanelet2 map, or the ego on no lanelet that runs its way)."""
    if _lane_frame(_placed(ego, Bumpers())) is None:
        return GEOMETRIC
    return ALONG_LANE


def _off_the_ego_s_level(
    ego_z: float,
    ego_span: tuple[float, float],
    z: float,
    span: tuple[float, float],
    planar: float,
) -> bool:
    """Whether a vehicle whose origin is at height *z* and whose vertical
    span (bottom, top) is *span*, *planar* metres from the ego in the plane,
    is on no road of the ego's (origin at *ego_z*, span *ego_span*): far
    above or below it (:data:`_OFF_THE_ROAD_M`; vehicle_bumpers()'s probe,
    for one), or on another level of road -- on a bridge over the ego, or in
    an underpass beneath it (#1587) -- though one up or down a slope ahead is
    not (:func:`~autoware_carla_scenario.utils.clearance.on_another_level`).
    The live measure and :func:`vehicle_ahead_gap_between` both ask it."""
    if abs(z - ego_z) > _OFF_THE_ROAD_M:
        return True
    return on_another_level(ego_span, span, planar)


def vehicle_ahead_gap_between(
    ego: "carla.Transform",
    ego_bumpers: Bumpers,
    other: "carla.Transform",
    other_bumpers: Bumpers,
) -> Optional[float]:
    """What :data:`VEHICLE_AHEAD_GAP_M` reads for a vehicle at *other*, seen
    from an ego at *ego*, alone on the road: bumper to bumper along the ego's
    lane (the module docstring), or along its heading without one.

    ``None`` when the measure would not count it as ahead (not on the ego's
    lane or a lane beside it, behind the ego, further than
    :data:`AHEAD_RANGE_M`, or on another level of road: on a bridge over the
    ego or in an underpass beneath it, #1604).  The built-in measure reads the
    nearest such vehicle with this same code, so a vehicle placed where this
    reads *v*, alone ahead of the ego, is measured at *v*
    (:func:`~autoware_carla_scenario.placement.place_at_vehicle_ahead_gap`).
    With transforms and no boxes, each vehicle's vertical span is the point
    at its origin's height.
    """
    placed_ego = _placed(ego, ego_bumpers)
    placed_other = _placed(other, other_bumpers)
    planar = math.hypot(placed_other.x - placed_ego.x, placed_other.y - placed_ego.y)
    if _off_the_ego_s_level(
        placed_ego.z,
        (placed_ego.z, placed_ego.z),
        placed_other.z,
        (placed_other.z, placed_other.z),
        planar,
    ):
        return None
    lead, _definition = _nearest_ahead(placed_ego, [placed_other])
    if lead is None:
        return None
    return lead.gap


def gap_ahead_m(
    of: "carla.Actor", other: "carla.Actor", *, same_lane: bool = True
) -> Optional[float]:
    """How far *other* is ahead of *of*, bumper to bumper: the vehicle-ahead
    measure's reading (:data:`VEHICLE_AHEAD_GAP_M`, the module docstring)
    taken from *of* rather than the ego -- along *of*'s lane, else along its
    heading.

    ``None`` when that measure would not count *other* as ahead of *of*:
    behind it, beside it, farther than :data:`AHEAD_RANGE_M`, off its lane
    and the lanes beside it, or on another level of road.  With
    *same_lane*, one in a lane beside *of*'s lane is not ahead either
    (along its heading: more than :data:`LANE_HALF_WIDTH_M` across it).
    Each vehicle's lane frame is kept as the ego's is, while it stays on its
    lanelet."""
    ahead = _moving(of)
    them = _moving(other)
    placed, there = of.get_transform(), other.get_transform()
    planar = math.hypot(them.x - ahead.x, them.y - ahead.y)
    if planar > AHEAD_RANGE_M + 2 * _REACH_MARGIN_M:
        return None
    if _off_the_ego_s_level(
        ahead.z,
        actor_vertical_span(of, placed),
        them.z,
        actor_vertical_span(other, there),
        planar,
    ):
        return None
    memo = _FRAMES_OF.setdefault(int(of.id), _FrameMemo())
    frame = _lane_frame(ahead, memo)
    if frame is None:
        lead = _ahead_geometrically(ahead, them)
        if lead is None:
            return None
        if same_lane:
            forward_x, forward_y = math.cos(ahead.yaw), math.sin(ahead.yaw)
            dx, dy = them.x - ahead.x, them.y - ahead.y
            if abs(-dx * forward_y + dy * forward_x) > LANE_HALF_WIDTH_M:
                return None
        return lead.gap
    if same_lane:
        _found, beside = frame.reference(them.x, them.y)
        if beside:
            return None
    lead = _ahead_along_lane(frame, ahead, _EgoOnLane(frame, ahead), them)
    return None if lead is None else lead.gap


def _vehicle_ahead(world: "carla.World") -> Optional[_Lead]:
    """The vehicle ahead of the ego; once per frame."""
    at = _frame_key(world)
    if at is not None and _CACHE.lead_at is not None and at == _CACHE.lead_at:
        return _CACHE.lead
    lead: Optional[_Lead] = None
    try:
        # The ego by id, and only the vehicles: not every actor on the map.
        ego_actor = find_actor_in_world(world, EGO_ROLE_NAME)
        if ego_actor is not None:
            actors = list(world.get_actors().filter("vehicle.*"))
            ego = _moving(ego_actor)
            ego_placed = ego_actor.get_transform()
            ego_z = float(ego_placed.location.z)
            ego_span = actor_vertical_span(ego_actor, ego_placed)
            reach = AHEAD_RANGE_M + 2 * _REACH_MARGIN_M
            others: list[_Vehicle] = []
            for actor in actors:
                if actor.id == ego_actor.id or not actor.type_id.startswith("vehicle."):
                    continue
                placed = actor.get_transform()
                location = placed.location
                # Along the lane is never shorter than the straight line; and
                # a vehicle far above or below is on no road of the ego's
                # (vehicle_bumpers()'s probe, for one), nor is one on another
                # level of road: on a bridge over the ego, or in an underpass
                # beneath it (#1587), though one up or down a slope ahead is.
                planar = math.hypot(location.x - ego.x, location.y - ego.y)
                if planar > reach:
                    continue
                if _off_the_ego_s_level(
                    ego_z,
                    ego_span,
                    float(location.z),
                    actor_vertical_span(actor, placed),
                    planar,
                ):
                    continue
                attributes = actor.attributes
                if "role_name" in attributes and attributes["role_name"] == PROBE_ROLE:
                    continue
                others.append(_moving(actor))
            lead, definition = _nearest_ahead(ego, others)
            _record_definition(definition)
    except Exception:
        if "read" not in _WARNED:
            _WARNED["read"] = 1
            logger.warning(
                "%s: the vehicle ahead could not be read; it reads nothing "
                "while this lasts (warned once a run)",
                VEHICLE_AHEAD_GAP_M,
                exc_info=True,
            )
        lead = None
    _CACHE.lead_at, _CACHE.lead = at, lead
    return lead


def _record_definition(definition: str) -> None:
    if definition == GEOMETRIC and definition not in _DEFINITIONS:
        logger.warning(
            "%s: no lane to measure along (no Lanelet2 map, or the ego on no "
            "lanelet that runs its way); the vehicle ahead is read along the "
            "ego's heading instead",
            VEHICLE_AHEAD_GAP_M,
        )
    _DEFINITIONS[definition] = _DEFINITIONS.get(definition, 0) + 1


def vehicle_ahead_definitions() -> dict[str, int]:
    """How many frames of the run the vehicle ahead was read with each
    definition (:data:`ALONG_LANE`, :data:`GEOMETRIC`)."""
    return dict(_DEFINITIONS)


def _moving_pedestrians(world: "carla.World") -> Optional[list[_Around]]:
    """The pedestrians ahead of the ego, within reach of its path, that are
    moving: the ones the crossing-pedestrian measures choose from."""
    around = _around(world)
    if around is None:
        return None
    return [
        a
        for a in around
        if 0.0 < a.ahead <= AHEAD_RANGE_M
        and abs(a.lateral) <= PEDESTRIAN_LATERAL_M
        and a.speed > PEDESTRIAN_MOVING_MS
    ]


def _crossing_pedestrian(world: "carla.World") -> Optional[_Around]:
    candidates = _moving_pedestrians(world)
    if candidates is None:
        return None
    return min(candidates, key=lambda a: a.ahead, default=None)


# ---------------------------------------------------------------------------
# The stop line ahead
# ---------------------------------------------------------------------------


class _StopLines:
    """``(s, lanelet)`` of every stop line on the last lane frame asked
    about, sorted by ``s``."""

    frame: Optional[_LaneFrame]
    at: list[tuple[float, int]]

    def __init__(self) -> None:
        self.frame = None
        self.at = []


_STOP_LINES = _StopLines()


def _stop_lines_on(frame: _LaneFrame) -> list[tuple[float, int]]:
    """``(s, lanelet)`` of the stop lines a vehicle stops at lying across
    *frame*'s lanelets, as the map's stop-line index has them
    (:attr:`~.route.geometry.MapFeatures.stop_lines`), each at the index's
    station for it; worked out once per frame."""
    if _STOP_LINES.frame is frame:
        return _STOP_LINES.at
    index = MapManager.get_instance().features.stop_lines
    found = [
        (frame.start[lanelet_id] + record.s, lanelet_id)
        for lanelet_id in frame.start
        for record in index.on(lanelet_id)
    ]
    found.sort()
    _STOP_LINES.frame, _STOP_LINES.at = frame, found
    return found


def _stop_line_and_lane(ego: _Vehicle) -> Optional[tuple[float, list[int]]]:
    """The gap to the stop line ahead, and the lanelets of the lane from the
    ego's to the one the stop line is on (that branch, where the lane forks)."""
    frame = _lane_frame(ego)
    if frame is None:
        return None
    on_lane = _EgoOnLane(frame, ego)
    for s, lanelet_id in _stop_lines_on(frame):
        gap = s - on_lane.front
        if gap < 0.0:
            continue
        if gap > AHEAD_RANGE_M:
            return None
        lane = [lanelet_id]
        while lane[-1] != frame.ego_lanelet and lane[-1] in frame.parent:
            lane.append(frame.parent[lane[-1]])
        return gap, lane[::-1]
    return None


def _stop_line_ahead(ego: _Vehicle) -> Optional[float]:
    found = _stop_line_and_lane(ego)
    return None if found is None else found[0]


def stop_line_lane(ego: "carla.Transform", ego_bumpers: Bumpers) -> list[int]:
    """The lanelets from the one an ego at *ego* is on to the one the stop
    line :data:`STOP_LINE_DISTANCE_M` reads is on, in driving order: the
    branch it is on where the lane forks.  Empty when it reads nothing."""
    found = _stop_line_and_lane(_placed(ego, ego_bumpers))
    return [] if found is None else found[1]


def _stop_line_and_lane_between(
    ego: "carla.Transform", ego_bumpers: Bumpers
) -> tuple[Optional[float], list[int]]:
    """:func:`stop_line_distance_between` and :func:`stop_line_lane` for an
    ego at *ego* with *ego_bumpers*, in one read."""
    found = _stop_line_and_lane(_placed(ego, ego_bumpers))
    if found is None:
        return None, []
    return found


def stop_line_distance_between(
    ego: "carla.Transform", ego_bumpers: Bumpers
) -> Optional[float]:
    """What :data:`STOP_LINE_DISTANCE_M` reads for an ego at *ego* with
    *ego_bumpers*: along its lane, from its front bumper to the nearest stop
    line ahead (the module docstring).

    ``None`` with no lane to read along, or no stop line within
    :data:`AHEAD_RANGE_M`.  The built-in measure reads the ego with this same
    code, so an ego placed where this reads *v* is measured at *v*
    (:func:`~autoware_carla_scenario.placement.place_at_stop_line_distance`;
    within 5 cm where *v* falls in the small step this takes at a vertex of
    the lane, #2931).
    """
    return _stop_line_ahead(_placed(ego, ego_bumpers))


# ---------------------------------------------------------------------------
# The built-in measures
# ---------------------------------------------------------------------------


def _vehicle_ahead_gap_m(world: "carla.World") -> Optional[float]:
    ahead = _vehicle_ahead(world)
    if ahead is None:
        return None
    return ahead.gap


def _vehicle_ahead_relative_speed_kph(world: "carla.World") -> Optional[float]:
    ahead = _vehicle_ahead(world)
    if ahead is None:
        return None
    return ahead.closing * _KMH_PER_MS


def _crossing_pedestrian_gap_m(world: "carla.World") -> Optional[float]:
    candidates = _moving_pedestrians(world)
    if candidates is None:
        return None
    # The gap each set off at, held while it crosses: that is what a scenario
    # stages, not every gap the ego then closes through.  Every moving one is
    # recorded, not only the nearest: one walking behind a nearer one would
    # otherwise be first recorded when that one leaves, at the gap the ego
    # has closed it to by then (#2749).  An entry is kept when its pedestrian
    # stops or leaves, so one pausing mid-crossing keeps its set-off gap.
    for candidate in candidates:
        _SET_OFF.setdefault(candidate.actor_id, candidate.ahead)
    pedestrian = min(candidates, key=lambda a: a.ahead, default=None)
    if pedestrian is None:
        return None
    return _SET_OFF[pedestrian.actor_id]


def _crossing_pedestrian_speed_ms(world: "carla.World") -> Optional[float]:
    pedestrian = _crossing_pedestrian(world)
    if pedestrian is None:
        return None
    return pedestrian.speed


def _stop_line_distance_m(world: "carla.World") -> Optional[float]:
    ego_actor = find_actor_in_world(world, EGO_ROLE_NAME)
    if ego_actor is None:
        return None
    return _stop_line_ahead(_moving(ego_actor))


#: The measures every scenario has, by key.
BUILT_IN_MEASURES: dict[str, Measure] = {
    m.key: m
    for m in (
        Measure(
            VEHICLE_AHEAD_GAP_M,
            _vehicle_ahead_gap_m,
            "m",
            "Bumper to bumper, along the ego's lane on the Lanelet2 map, to "
            "the nearest vehicle ahead on its lane or a lane beside it (a "
            "vehicle about to cut in is measured from before it changes "
            "lanes); along the ego's heading where there is no lane",
            VEHICLE_AHEAD_VERSION,
        ),
        Measure(
            VEHICLE_AHEAD_RELATIVE_SPEED_KPH,
            _vehicle_ahead_relative_speed_kph,
            "km/h",
            "That vehicle's speed along the ego's lane less the ego's; "
            "negative when the ego closes in",
            VEHICLE_AHEAD_VERSION,
        ),
        Measure(
            CROSSING_PEDESTRIAN_GAP_M,
            _crossing_pedestrian_gap_m,
            "m",
            "How far ahead the nearest pedestrian ahead that is moving was "
            "when it set off, held while it crosses: one standing at the kerb "
            "is not measured until it sets off",
        ),
        Measure(
            CROSSING_PEDESTRIAN_SPEED_MS,
            _crossing_pedestrian_speed_ms,
            "m/s",
            "That pedestrian's speed",
        ),
        Measure(
            STOP_LINE_DISTANCE_M,
            _stop_line_distance_m,
            "m",
            "Along the ego's lane on the Lanelet2 map, from its front bumper "
            "to the nearest stop line ahead a vehicle stops at (a traffic "
            "light's, a stop sign's or a road marking's)",
            STOP_LINE_DISTANCE_VERSION,
        ),
    )
}


def measure_version(key: str) -> int:
    """The version of measure *key*'s definition: a built-in measure's
    :attr:`Measure.version`, and 1 for any other key.

    A scenario that replaces a built-in measure measures the same thing
    better, so the key's version is the built-in's whoever reads it.
    """
    if key in BUILT_IN_MEASURES:
        return BUILT_IN_MEASURES[key].version
    return 1


def check_measure_key(key: str, where: str) -> None:
    """Refuse *key* as a measure's: empty, or a metric's.

    A metric (:mod:`autoware_carla_scenario.metrics`) reads how the ego drove,
    an outcome, which nothing maps onto or sets as a measure.  *where* names
    the caller in the message, e.g. ``"register_measure"``.

    Raises:
        ValueError: If *key* is empty or a metric's.
    """
    if not key:
        raise ValueError(f"{where}(): key must not be empty")
    if is_metric(key):
        raise ValueError(
            f"{where}({key}): {key} is a metric, how the ego drove, not a "
            "condition it drives in: an ODD cannot map onto it, nor a scenario "
            "measure it. Watch it with MetricCondition instead (docs/metrics.md)"
        )


# ---------------------------------------------------------------------------
# The running scenario
# ---------------------------------------------------------------------------

#: The running scenario, if one is: empty, or the one scenario the runner set.
_MEASURED: list["BaseScenario"] = []


def prepare_vehicle_ahead() -> None:
    """Build what the vehicle-ahead measures read before a run starts: the
    Lanelet2 routing graph, which takes tens of seconds on a large map and
    would otherwise be built on the first tick that reads them, and the
    lanelets' bounding boxes.  Nothing without a Lanelet2 map."""
    mm = MapManager.get_instance()
    try:
        mm.lanelet_map
    except RuntimeError:
        return
    mm.routing_graph
    _lanelet_boxes()


def set_measured_scenario(scenario: Optional["BaseScenario"]) -> None:
    """Make *scenario*'s measures the ones :func:`read_measure` reads.

    The runner sets the scenario it runs, and clears it when the run ends.
    """
    _MEASURED.clear()
    if scenario is not None:
        _MEASURED.append(scenario)
    _CACHE.world = None
    _CACHE.at, _CACHE.around = None, None
    _CACHE.lead_at, _CACHE.lead = None, None
    # A run's first read finds the ego's lanelet afresh, as a placement read
    # it (_fresh_reads), not by a frame the run before -- or anything read
    # before this one -- kept (#4001).
    _forget_lane_frame()
    _SET_OFF.clear()
    _DEFINITIONS.clear()
    _WARNED.clear()
    _WALKERS.clear()


def measured_scenario() -> Optional["BaseScenario"]:
    """The scenario whose measures are read, if one is running."""
    if len(_MEASURED) == 0:
        return None
    return _MEASURED[0]


def read_measure(key: str, world: "carla.World") -> Optional[float]:
    """The running scenario's measure *key*, or the built-in one outside a run.

    ``None`` when there is nothing to read, the key is not measured, or the
    measure raised.
    """
    if len(_MEASURED) > 0:
        return _MEASURED[0].measure(key, world)
    if key not in BUILT_IN_MEASURES:
        return None
    measure = BUILT_IN_MEASURES[key]
    try:
        return measure.read(world)
    except Exception:
        return None
