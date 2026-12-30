"""Metrics: how the ego drove, read off the world per frame.

A **metric** reads a quantity off the world while a run drives, under a key the
framework fixes, as a measure (:mod:`autoware_carla_scenario.measures`) does.
The two read different things, and are kept apart for it:

* a **measure** reads what a scenario *sets up* -- the gap to a vehicle ahead,
  a pedestrian's speed.  It is a condition the ego drives in, so an ODD can map
  its taxonomy onto it (``measure:`` in a binding file), and a sweep can draw a
  scenario's parameters from it;
* a **metric** reads what the ego *does* with it -- whether it collides, leaves
  the road, drives against the traffic, how close it comes to other road users
  and to the edge of the lanes.  It is an outcome, so it has no place in an ODD:
  the ego's own driving would decide whether a run is inside the domain it is
  tested in, and an ODD that excluded, say, ``offroad`` would report a run that
  left the road as outside the ODD rather than as failed.  An ODD refuses to map
  onto a metric (:func:`~autoware_carla_scenario.odd.scenario_measure`).
  A run watches one instead, with
  :class:`~autoware_carla_scenario.conditions.MetricCondition`.

The built-in metrics (:data:`BUILT_IN_METRICS`) are the per-timestep metrics of
NVIDIA's AlpaSim (``src/eval/src/eval/scorers``,
https://github.com/NVlabs/alpasim), kept under AlpaSim's own names so results
read the same in both, and computed here from CARLA's actors and map instead of
AlpaSim's trajdata map and logged boxes.  A metric reads one frame; AlpaSim
folds the frames of a run into one value with :attr:`Metric.aggregation`
(``max`` for an event: it happened at some point).

An event (a collision, being off the road) reads ``1.0`` when it holds and
``0.0`` when it does not, as AlpaSim's booleans do.  Every metric of the ego
reads ``None`` when there is no ego, and the map-based ones when the world has
no map; :data:`IMPORTANCE_SAMPLING_WEIGHT`, which reads the weight the replay
publishes (:func:`set_importance_sampling_weight`), reads it whatever the frame
holds, an ego or none.

Five are not AlpaSim's.  The run's importance-sampling weight so far
(:data:`IMPORTANCE_SAMPLING_WEIGHT`, NADE's), and four that read the run so
far rather than a frame: how the ego weaves from side to side
(:data:`LATERAL_REVERSALS`, :data:`LATERAL_WOBBLE_M`,
:data:`STEERING_REVERSALS`) and how often its turn indicators changed
(:data:`TURN_INDICATOR_CHANGES`), from the ego's motion the replay of a run's
frames hands this module every frame (:func:`track_ego_motion`).

Five more, not AlpaSim's either, read the ego's impact, Euro NCAP's scores
of an AEB test, from the first frame its box meets another road user's: its
speed then (:data:`IMPACT_SPEED_KMH`), its speed relative to the road user along its own
axis (:data:`RELATIVE_IMPACT_SPEED_KMH`), how much speed it shed before
(:data:`SPEED_REDUCTION_KMH`), and where and on which face of the ego the road
user hit (:data:`IMPACT_LOCATION_PCT`, :data:`IMPACT_FACE`;
:mod:`autoware_carla_scenario.impact` measures them).  Like the weaving, they
read the run so far, from the frames the replay hands this module.

Five more read the ego's stack's localization estimate against where the
ego really was at the estimate's stamp (:data:`LOCALIZATION_METRICS`): how
far off it is (:data:`LOCALIZATION_ERROR_M`), across and along the ego's
heading, in heading, and how old it is.  Like the weight, the replay of a
run's frames publishes them, from the estimates the run recorded
(:mod:`autoware_carla_scenario.ego_localization`).

Five more are AlpaSim's own and read how the ego kept to the route it was
expected to drive (:data:`ROUTE_METRICS`): how far along it the ego got
(:data:`PROGRESS`, :data:`PROGRESS_REL`), how far from it the ego strayed
(:data:`DIST_TO_GT_TRAJECTORY`, :data:`DIST_TO_GT_LOCATION`) and how long it
is (:data:`GT_DIST_TRAVELED_M`).  AlpaSim reads the route off the ego's logged
drive; here the scenario gives it, as a
:class:`~autoware_carla_scenario.reference_route.ReferenceRoute` handed to the
condition that judges the metric.  Like the localization metrics, the replay
of a run's frames publishes them.

Fourteen read the criticality of the frame with TU Munich's CommonRoad tools:
eleven CriMe measures (:data:`CRIME_TTC_S`, :data:`CRIME_HW_M`,
:data:`CRIME_BTN`, :data:`CRIME_TTR_S`, ...), the area the ego can still reach by CommonRoad-Reach
(:data:`REACH_DRIVABLE_AREA_M2`, :data:`REACH_DRIVABLE_AREA_SUM_M2`) and, by
that reachable set, the worst-case time it has left to react
(:data:`CRIME_WTTR_S`).  Those packages run in worker processes
of their own (:mod:`autoware_carla_scenario.commonroad`), on the frames a run
recorded, once it is over (:mod:`autoware_carla_scenario.metric_batch`):
:func:`read_metric` reads nothing of them off a live world.

AlpaSim's metrics that need more than the world and a route -- the driver's
planned trajectories (``min_ade``), the driver's plan (``plan_deviation``, ``open_loop_collision``),
its safety monitor (``safety_monitor_triggered``) or a camera image
(``img_is_black``) -- are not metrics here; ``docs/metrics.md`` says why.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Optional

from .constants import EGO_ROLE_NAME
from .entity_role import find_actor_in_world
from .failure import FailureCategory
from .impact import (
    MPS_TO_KMH,
    ImpactMeasurement,
    contact_window_s,
    first_contact,
    measure_impact,
    moving_velocity,
)
from .utils.clearance import HIDDEN_BELOW_M, actor_vertical_span, level_gap
from .utils.polygon import (
    Box,
    Point,
    box_centre,
    box_distance,
    boxes_meet,
    ground_box,
    segment_meets_box,
)

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

__all__ = [
    "BUILT_IN_METRICS",
    "COLLISION_ANY",
    "COLLISION_AT_FAULT",
    "COLLISION_FRONT",
    "COLLISION_LATERAL",
    "COLLISION_REAR",
    "COMMONROAD_METRICS",
    "CRIME_A_LAT_REQ_MPS2",
    "CRIME_A_LONG_REQ_MPS2",
    "CRIME_BTN",
    "CRIME_DCE_M",
    "CRIME_HW_M",
    "CRIME_STN",
    "CRIME_THW_S",
    "CRIME_TTB_S",
    "CRIME_TTCE_S",
    "CRIME_TTC_S",
    "CRIME_TTR_S",
    "CRIME_WTTR_S",
    "DIST_TO_GT_LOCATION",
    "DIST_TO_GT_TRAJECTORY",
    "GT_DIST_TRAVELED_M",
    "IMPACT_FACE",
    "IMPACT_FACE_FRONT",
    "IMPACT_FACE_LEFT",
    "IMPACT_FACE_REAR",
    "IMPACT_FACE_RIGHT",
    "IMPACT_LOCATION_PCT",
    "IMPACT_SPEED_KMH",
    "IMPORTANCE_SAMPLING_WEIGHT",
    "LATERAL_REVERSALS",
    "LOCALIZATION_AGE_S",
    "LOCALIZATION_ERROR_M",
    "LOCALIZATION_LATERAL_ERROR_M",
    "LOCALIZATION_LONGITUDINAL_ERROR_M",
    "LOCALIZATION_METRICS",
    "LOCALIZATION_YAW_ERROR_DEG",
    "LATERAL_WOBBLE_M",
    "MIN_DISTANCE_TO_LANE_BOUNDARY_M",
    "MIN_DISTANCE_TO_OBSTACLE_M",
    "Metric",
    "OFFROAD",
    "OFFROAD_OR_COLLISION",
    "OFFROAD_OR_COLLISION_AT_FAULT",
    "PROGRESS",
    "PROGRESS_REL",
    "REACH_DRIVABLE_AREA_M2",
    "REACH_DRIVABLE_AREA_SUM_M2",
    "RELATIVE_IMPACT_SPEED_KMH",
    "ROUTE_METRICS",
    "TIMED_ROUTE_METRICS",
    "SPEED_REDUCTION_KMH",
    "STEERING_REVERSALS",
    "TURN_INDICATOR_CHANGES",
    "WRONG_LANE",
    "is_metric",
    "read_metric",
    "ego_progress",
    "reset_ego_motion",
    "reset_ego_progress",
    "set_importance_sampling_weight",
    "track_ego_motion",
    "track_ego_progress",
]

logger = logging.getLogger(__name__)

#: The ids of the road users already warned about as unplaceable, so that each
#: is warned about once (later at debug level); cleared when it reaches
#: :data:`_WARNED_UNPLACEABLE_MAX`, to stay bounded.
_warned_unplaceable: set[int] = set()
_WARNED_UNPLACEABLE_MAX = 1024


def _log_unplaceable(actor_id: int) -> None:
    """Log that the road user *actor_id* is left out of the metrics' scene as
    unplaceable: a warning the first time, debug after."""
    if actor_id in _warned_unplaceable:
        logger.debug("road user %s left out: its x or y is not finite", actor_id)
        return
    if len(_warned_unplaceable) >= _WARNED_UNPLACEABLE_MAX:
        _warned_unplaceable.clear()
    _warned_unplaceable.add(actor_id)
    logger.warning(
        "road user %s left out of the metrics' scene: its x or y is not "
        "finite (warned once per actor)",
        actor_id,
    )


#: The ego's box overlaps another road user's, whichever side it is on.
COLLISION_ANY = "collision_any"
#: ... and the other overlaps the ego's front edge.
COLLISION_FRONT = "collision_front"
#: ... the ego's rear edge, and not its front.
COLLISION_REAR = "collision_rear"
#: ... neither edge: a side swipe.
COLLISION_LATERAL = "collision_lateral"
#: A front or a lateral collision: one the ego is taken to have caused.
COLLISION_AT_FAULT = "collision_at_fault"
#: A corner of the ego's box is on no driving lane.
OFFROAD = "offroad"
#: Off the road, or in a collision.
OFFROAD_OR_COLLISION = "offroad_or_collision"
#: Off the road, or in a collision at fault.
OFFROAD_OR_COLLISION_AT_FAULT = "offroad_or_collision_at_fault"
#: The ego heads against the driving lane it is on.
WRONG_LANE = "wrong_lane"
#: Metres between the ego's box and the nearest other road user's.
MIN_DISTANCE_TO_OBSTACLE_M = "min_distance_to_obstacle_m"
#: Metres between the ego's box and the edge of the driving lanes around it.
MIN_DISTANCE_TO_LANE_BOUNDARY_M = "min_distance_to_lane_boundary_m"
#: The run's importance-sampling weight so far (NADE's), not AlpaSim's: the
#: likelihood ratio a batch of runs is weighted by.
IMPORTANCE_SAMPLING_WEIGHT = "importance_sampling_weight"
#: How many times so far the ego's drift across its lane turned back, by
#: :data:`_LATERAL_REVERSAL_GAP_M` or more: its weaving, not AlpaSim's.
LATERAL_REVERSALS = "lateral_reversals"
#: Metres: how far the ego strays across its lane about its course over the
#: last :data:`_WOBBLE_WINDOW_S` seconds (RMS), not AlpaSim's.
LATERAL_WOBBLE_M = "lateral_wobble_m"
#: How many times so far the steering applied to the ego turned back, by
#: :data:`_STEERING_REVERSAL_GAP` or more, not AlpaSim's.
STEERING_REVERSALS = "steering_reversals"
#: How many times so far the ego's turn indicators changed (off, left, right,
#: hazard), not AlpaSim's.
TURN_INDICATOR_CHANGES = "turn_indicator_changes"
#: km/h: the ego's speed at its first impact with another road user (Euro
#: NCAP's Vimpact); ``0`` until it hits one, not AlpaSim's.
IMPACT_SPEED_KMH = "impact_speed_kmh"
#: km/h: the ego's velocity along its own axis less the road user's along it
#: at that impact (Euro NCAP's Vrel_impact); ``0`` until it hits one.
RELATIVE_IMPACT_SPEED_KMH = "relative_impact_speed_kmh"
#: km/h: the ego's highest speed up to its first impact less its speed at the
#: impact (Euro NCAP's Vreduction); nothing until it hits a road user.
SPEED_REDUCTION_KMH = "speed_reduction_kmh"
#: %: where on the ego the road user hit it (Euro NCAP's impact location):
#: across its width from its right edge on the front or the rear, along its
#: length from its rear on a side; nothing until it hits one.
IMPACT_LOCATION_PCT = "impact_location_pct"
#: The face of the ego hit, as a code: :data:`IMPACT_FACE_FRONT`,
#: :data:`IMPACT_FACE_REAR`, :data:`IMPACT_FACE_LEFT` or
#: :data:`IMPACT_FACE_RIGHT`; nothing until it hits a road user.
IMPACT_FACE = "impact_face"
#: m: how far the ego's stack's localization estimate puts its ``base_link``
#: from where it was at the estimate's stamp, horizontally; nothing without
#: an estimate (docs/metrics.md, "Localization").
LOCALIZATION_ERROR_M = "localization_error_m"
#: m: the part of :data:`LOCALIZATION_ERROR_M` across the ego's heading.
LOCALIZATION_LATERAL_ERROR_M = "localization_lateral_error_m"
#: m: the part of :data:`LOCALIZATION_ERROR_M` along the ego's heading.
LOCALIZATION_LONGITUDINAL_ERROR_M = "localization_longitudinal_error_m"
#: deg: how far the estimated heading is from the ego's at the stamp.
LOCALIZATION_YAW_ERROR_DEG = "localization_yaw_error_deg"
#: s: how old the newest estimate is in the frame: the frame's simulated time
#: less the estimate's stamp.  A stack whose localization stalls reads it
#: growing.
LOCALIZATION_AGE_S = "localization_age_s"
#: The localization metrics, read from the estimates a run recorded once it
#: is over (:mod:`autoware_carla_scenario.metric_batch`).
LOCALIZATION_METRICS: tuple[str, str, str, str, str] = (
    LOCALIZATION_ERROR_M,
    LOCALIZATION_LATERAL_ERROR_M,
    LOCALIZATION_LONGITUDINAL_ERROR_M,
    LOCALIZATION_YAW_ERROR_DEG,
    LOCALIZATION_AGE_S,
)
#: AlpaSim's ``progress``: how far along the route the point of it nearest
#: the ego is, as a fraction of the route's length (docs/metrics.md, "Route").
PROGRESS = "progress"
#: AlpaSim's ``progress_rel``: the same along the route so far, sampled at
#: the run's frames up to this one; needs a timed route.
PROGRESS_REL = "progress_rel"
#: m: AlpaSim's ``dist_to_gt_trajectory``: from the ego to the nearest point
#: of the route, whenever the route is there.
DIST_TO_GT_TRAJECTORY = "dist_to_gt_trajectory"
#: m: AlpaSim's ``dist_to_gt_location``: from the ego to where the route has
#: it at the frame's time; needs a timed route.
DIST_TO_GT_LOCATION = "dist_to_gt_location"
#: m: AlpaSim's ``gt_dist_traveled_m``: the route's length, every frame.
GT_DIST_TRAVELED_M = "gt_dist_traveled_m"
#: The route metrics, read from the ego's recorded track against the route a
#: condition gives once the run is over (:mod:`autoware_carla_scenario.metric_batch`).
ROUTE_METRICS: tuple[str, str, str, str, str] = (
    PROGRESS,
    PROGRESS_REL,
    DIST_TO_GT_TRAJECTORY,
    DIST_TO_GT_LOCATION,
    GT_DIST_TRAVELED_M,
)
#: Those of :data:`ROUTE_METRICS` that need the route to say when the ego is
#: expected where (:attr:`ReferenceRoute.times_s
#: <autoware_carla_scenario.reference_route.ReferenceRoute.times_s>`).
TIMED_ROUTE_METRICS: tuple[str, str] = (PROGRESS_REL, DIST_TO_GT_LOCATION)
#: What :data:`IMPACT_FACE` reads for a hit on the ego's front.
IMPACT_FACE_FRONT = 1.0
#: ... on its rear.
IMPACT_FACE_REAR = 2.0
#: ... on its left side.
IMPACT_FACE_LEFT = 3.0
#: ... on its right side.
IMPACT_FACE_RIGHT = 4.0
#: Seconds until the ego hits a road user ahead in its lane, both holding
#: their acceleration until they stop (CriMe's TTC); ``inf`` when they never
#: meet.
CRIME_TTC_S = "crime_ttc_s"
#: Seconds until the ego reaches where the road user ahead is now (CriMe's
#: THW, time headway).
CRIME_THW_S = "crime_thw_s"
#: Metres from the ego's front to the rear of the road user ahead, along the
#: lane (CriMe's HW, headway).
CRIME_HW_M = "crime_hw_m"
#: Seconds left before the ego must brake at full to avoid a collision
#: (CriMe's TTB, time-to-brake); ``inf`` when it hits no one, ``0`` when
#: braking at full no longer avoids it even now.
CRIME_TTB_S = "crime_ttb_s"
#: Seconds until the ego and a road user come closest, both going on as they
#: go (CriMe's TTCE, time-to-closest-encounter).
CRIME_TTCE_S = "crime_ttce_s"
#: Metres between the ego and a road user when they come closest (CriMe's DCE,
#: distance of closest encounter); ``0`` when they would collide.
CRIME_DCE_M = "crime_dce_m"
#: The longitudinal acceleration the ego needs not to hit the road user ahead,
#: m/s^2, negative to brake (CriMe's ALongReq): the least deceleration that
#: avoids it, counting a contact within the prediction horizon (``horizon_s``,
#: 3 s by default) after the ego has stopped; ``-inf`` when braking alone
#: cannot avoid a contact within it.
CRIME_A_LONG_REQ_MPS2 = "crime_a_long_req_mps2"
#: The lateral acceleration the ego needs to steer clear of a road user, m/s^2
#: (CriMe's ALatReq).
CRIME_A_LAT_REQ_MPS2 = "crime_a_lat_req_mps2"
#: The deceleration the ego needs not to hit the road user ahead over the most
#: it can brake (CriMe's BTN, brake threat number): above ``1`` braking alone
#: no longer avoids it; ``inf`` when no braking avoids a contact within the
#: prediction horizon (``horizon_s``, 3 s by default).
CRIME_BTN = "crime_btn"
#: The lateral acceleration the ego needs to steer clear of a road user over the
#: most it can steer (CriMe's STN, steer threat number): above ``1`` steering
#: alone no longer avoids it.
CRIME_STN = "crime_stn"
#: Seconds the ego can go on as it goes before no evasive manoeuvre -- braking,
#: kick-down, steering left or right -- avoids the collision any more (CriMe's
#: TTR, time-to-react, by simulating each); ``inf`` when it hits no one, ``0``
#: when none does even now.  Seconds a frame: evaluated every 0.5 s by default
#: (:attr:`~autoware_carla_scenario.commonroad.CommonRoadSettings.metric_periods_s`).
CRIME_TTR_S = "crime_ttr_s"
#: Seconds the ego can go on as it goes before no way it can go is free of
#: collisions to the end of the horizon (CriMe's WTTR, worst-case
#: time-to-react, by CommonRoad-Reach's reachable set); ``inf`` when it hits no
#: one, ``0`` when no way is left even now.
CRIME_WTTR_S = "crime_wttr_s"
#: Square metres of road the ego can still reach without a collision at the
#: end of the horizon (CommonRoad-Reach's drivable area); ``0`` when every
#: way it can go meets a road user: a collision it can no longer avoid.
REACH_DRIVABLE_AREA_M2 = "reach_drivable_area_m2"
#: The drivable area summed over the horizon's steps (CriMe's DA), m^2.
REACH_DRIVABLE_AREA_SUM_M2 = "reach_drivable_area_sum_m2"

#: The metrics the CommonRoad worker reads (:mod:`autoware_carla_scenario.commonroad`).
COMMONROAD_METRICS: tuple[str, ...] = (
    CRIME_TTC_S,
    CRIME_THW_S,
    CRIME_HW_M,
    CRIME_TTB_S,
    CRIME_TTCE_S,
    CRIME_DCE_M,
    CRIME_A_LONG_REQ_MPS2,
    CRIME_A_LAT_REQ_MPS2,
    CRIME_BTN,
    CRIME_STN,
    CRIME_TTR_S,
    CRIME_WTTR_S,
    REACH_DRIVABLE_AREA_M2,
    REACH_DRIVABLE_AREA_SUM_M2,
)

#: How far the ego must turn from its lane's heading to be against it, in
#: degrees: AlpaSim's 2/3 pi.
_WRONG_LANE_HEADING_DEG = 120.0
#: How far a lane's centre line may turn from the ego's axis, either way
#: along it, for the distance to the lane boundary to be measured across it,
#: in degrees: a lane further round crosses the ego's path, and the ego's
#: length is measured across it as if it were its width (#2804).
_LANE_BOUNDARY_AXIS_DEG = 45.0
#: How much closer to the ego's axis a junction lane under its centre must
#: run than the lane CARLA finds there for the distance to the lane boundary
#: to be measured against it instead, in degrees: where connecting lanes fan
#: out of one lane, they run within a few degrees of each other, and the lane
#: found -- with the lanes beside it -- serves as well.
_JUNCTION_HEADING_MARGIN_DEG = 15.0
#: How far beyond a driving lane's edge a point still counts as on the lane,
#: in metres, when CARLA's point query finds no lane under it (#1997): that
#: query misses a band about 0.2 m wide inside a lane, next to the boundary
#: with the lane beside it, and the lane projected to is measured instead
#: (:func:`_driving_lane_at`).  A tenth of a metre takes up the rounding of
#: the lane's width; a point further out is off the road.
_LANE_EDGE_TOLERANCE_M = 0.1
#: How far before or beyond a lane's waypoint, along the lane, a point still
#: counts as across from it, in metres: CARLA's projection lands up to about
#: 0.3 m from the foot of the perpendicular, and the waypoint of the lane
#: beside it at the same ``s`` is not quite across from it on a bend.  A point
#: further along is measured against the lane followed to it.
_LANE_ALONG_TOLERANCE_M = 0.3
#: How far above or below the lane projected to a point may be and still be
#: on it, in metres: less than a level of road over another (a bridge, an
#: underpass), whose lane is not the one under the point.
_LANE_LEVEL_M = 2.5
#: The spacing of the points the map's junction lanes are sampled at to find
#: every lane under a point in a junction (:func:`_junction_lanes_near`), in
#: metres.
_JUNCTION_SAMPLE_M = 1.0
#: The side of the square cells the junction lanes' samples are filed in, in
#: metres: more than a lane's half width and a sample's reach, so a point's
#: cell and the eight around it hold every sample it can be on.
_JUNCTION_CELL_M = 8.0
#: How far across a junction lane its centre line may be from the ego's
#: centre for the ego to count as on it, in metres, at most its half width
#: and :data:`_LANE_EDGE_TOLERANCE_M`: a lane the ego's centre is on the edge
#: of is more likely one beside the ego's than the one it follows, and taking
#: it would hide the ego driving the wrong way along its own.
_JUNCTION_LATERAL_M = 1.0
#: How far from the ego's centre a lane beside its own still counts towards
#: the drivable area, in metres: AlpaSim's lane search radius.
_LANE_SEARCH_RADIUS_M = 6.0
#: How many lanes beside its own the drivable area is walked to, at most.
_MAX_SIDE_LANES = 8
#: How far the ego's drift across its lane must turn back to count as a
#: reversal, in metres: less is the noise of holding a lane.
_LATERAL_REVERSAL_GAP_M = 0.1
#: How far the steering must turn back to count as a reversal, in CARLA's
#: normalised steer (``1`` the vehicle's full lock): about 3.5 degrees at the
#: wheels of a car that locks at 70.  A driver policy's controller holding a
#: lane or a bend moves its steer by a few hundredths, closed loop; sawing
#: through a turn, by a tenth or more.
_STEERING_REVERSAL_GAP = 0.05
#: The seconds :data:`LATERAL_WOBBLE_M` looks back over: a weave of 0.25 Hz
#: or faster turns back within it, where a lane change is mostly the course.
_WOBBLE_WINDOW_S = 4.0

#: What the ego's box meets in a frame, as bits: a road user at its front
#: edge, at its rear edge, at its side only, and the edge of the road.
_FRONT = 1
_REAR = 2
_LATERAL = 4
_OFFROAD = 8
_ANY_COLLISION = _FRONT | _REAR | _LATERAL
_AT_FAULT = _FRONT | _LATERAL

#: A point on a lane's centre line: ``(x, y, z, yaw, half_width)``, the yaw
#: in degrees along the lane's direction of travel, the half width in metres.
_LaneSample = tuple[float, float, float, float, float]


@dataclass(frozen=True)
class Metric:
    """How the ego drove, read off the world.

    Attributes:
        key: Its key, AlpaSim's metric name, e.g. :data:`COLLISION_ANY`.
        read: Reads it from the world; ``None`` when there is nothing to read.
        title: A short name, as the scenario editor lists it.
        unit: The unit it is read in; ``""`` for an event (``1`` or ``0``).
        text: A description.
        aggregation: How AlpaSim folds a run's frames into one value:
            ``"max"`` (an event that happened at some point), ``"min"`` (the
            closest the ego came), ``"mean"`` or ``"last"``.
        boolean: A yes/no event: it reads ``1`` or ``0`` (and is judged so),
            and the run's trajectory log writes it as ``true`` or ``false``.
    """

    key: str
    read: Callable[[carla.World], Optional[float]]
    title: str = ""
    unit: str = ""
    text: str = ""
    aggregation: str = "max"
    boolean: bool = False


# ---------------------------------------------------------------------------
# Boxes on the ground
# ---------------------------------------------------------------------------


def _radius(box: Box, centre: Point) -> float:
    return math.hypot(box[0][0] - centre[0], box[0][1] - centre[1])


# ---------------------------------------------------------------------------
# The frame: the ego and the road users around it, read once
# ---------------------------------------------------------------------------


class _Frame:
    """What one frame of one world reads, each part once: the ego's box and
    the others', what its box meets, and the lane under its centre.

    The boxes are on the ground, and each other road user has how far it is
    above or below the ego's level of road (:attr:`others_gap`): where roads
    cross at different heights, a road user on the bridge over the ego is in
    no collision with it, and is as far from it as the height between them at
    least.  The lanes are asked for at the ego's height (:attr:`ego_z`), so
    that they are the ones it drives on (#1580).

    Every box also has the circle around it (its centre and the distance to
    its corners): two boxes whose circles are apart are apart, which spares
    the exact tests for the road users nowhere near the ego.
    """

    has_ego: bool
    ego_yaw: float
    #: The height of the ego's origin, which the map is asked at.
    ego_z: float
    ego_box: Box
    ego_centre: Point
    ego_radius: float
    others: list[Box]
    others_centre: list[Point]
    others_radius: list[float]
    #: Metres between the ego's box and each other's in height, ``0.0`` for
    #: one on the ego's level of road (``utils.clearance.level_gap``).
    others_gap: list[float]
    #: The ego and the other road users themselves, for what a box does not
    #: say (their velocities: :func:`_impact`); none without an ego.
    ego: Optional["carla.Actor"]
    others_actor: list["carla.Actor"]
    #: What the ego's box meets: _FRONT, _REAR and _LATERAL once the road
    #: users have been read (collisions_read), _OFFROAD once the road has
    #: (offroad_read).
    hits: int
    collisions_read: bool
    offroad_read: bool
    centre_read: bool
    centre_waypoint: Optional["carla.Waypoint"]

    def __init__(
        self,
        ego_yaw: float,
        ego_z: float,
        ego_box: Box,
        others: list[Box],
        others_gap: list[float],
        ego: Optional["carla.Actor"],
        others_actor: list["carla.Actor"],
    ) -> None:
        self.has_ego = bool(ego_box)
        self.ego = ego
        self.others_actor = others_actor
        self.ego_yaw = ego_yaw
        self.ego_z = ego_z
        self.ego_box = ego_box
        self.ego_centre = box_centre(ego_box) if ego_box else (0.0, 0.0)
        self.ego_radius = _radius(ego_box, self.ego_centre) if ego_box else 0.0
        self.others = others
        self.others_centre = [box_centre(box) for box in others]
        self.others_radius = [
            _radius(box, centre) for box, centre in zip(others, self.others_centre)
        ]
        self.others_gap = others_gap
        self.hits = 0
        self.collisions_read = False
        self.offroad_read = False
        self.centre_read = False
        self.centre_waypoint = None

    def clearance(self, i: int) -> float:
        """How far apart the ego's circle and the *i*-th road user's are, with
        the height between them (:attr:`others_gap`); at most the distance
        between their boxes, and ``0.0`` when they overlap.  ``0.0`` too when
        it cannot be read (a box turned NaN degrees, an ego whose position or
        heading is not finite): read as touching, so such a frame fails
        loudly rather than passing as clear, whatever order the road users
        come in."""
        centre = self.others_centre[i]
        apart = math.hypot(
            centre[0] - self.ego_centre[0], centre[1] - self.ego_centre[1]
        )
        planar = max(apart - self.ego_radius - self.others_radius[i], 0.0)
        found = math.hypot(planar, self.others_gap[i])
        return 0.0 if math.isnan(found) else found

    def distance(self, i: int) -> float:
        """Metres between the ego's box and the *i*-th road user's: on the
        ground, and across the height between them when it is on another
        level of road; ``0.0`` when they meet, or when it cannot be read
        (as :meth:`clearance`)."""
        found = math.hypot(
            box_distance(self.ego_box, self.others[i]), self.others_gap[i]
        )
        return 0.0 if math.isnan(found) else found


_NO_EGO = _Frame(0.0, 0.0, [], [], [], None, [])


class _Cache:
    """The world read last, its last frame's number and what was read then,
    and its map.

    The world is held, not its ``id()``: a world freed and another made may
    get the same ``id()``, and would be read off the old one's frame and map.
    """

    world: Optional["carla.World"]
    at: Optional[int]
    frame: Optional[_Frame]
    carla_map: Optional["carla.Map"]
    driving: int
    #: The map's driving lanes in junctions, sampled every
    #: :data:`_JUNCTION_SAMPLE_M` and filed by :data:`_JUNCTION_CELL_M` cell
    #: (:func:`_junction_lanes_near`), once junctions_read.
    junctions: dict[tuple[int, int], list[_LaneSample]]
    #: The waypoints of those samples, in the same cells and order.
    junction_waypoints: dict[tuple[int, int], list["carla.Waypoint"]]
    junctions_read: bool

    def __init__(self) -> None:
        self.world = None
        self.at = None
        self.frame = None
        self.carla_map = None
        self.driving = 0
        self.junctions = {}
        self.junction_waypoints = {}
        self.junctions_read = False


_CACHE = _Cache()


def _hold(world: Optional["carla.World"]) -> None:
    """Make *world* the one the cache holds, dropping another's (``None``
    holds none)."""
    held = _CACHE.world
    if held is None or held is not world:
        _CACHE.world = world
        _CACHE.at, _CACHE.frame, _CACHE.carla_map = None, None, None
        _CACHE.junctions = {}
        _CACHE.junction_waypoints = {}
        _CACHE.junctions_read = False


def _frame(world: "carla.World") -> _Frame:
    _hold(world)
    at: Optional[int] = None
    try:
        at = int(world.get_snapshot().frame)
    except Exception:
        pass
    cached = _CACHE.frame
    if at is not None and at == _CACHE.at and cached is not None:
        return cached
    found = _read_frame(world)
    _CACHE.at, _CACHE.frame = at, found
    return found


def _read_frame(world: "carla.World") -> _Frame:
    try:
        actors = list(world.get_actors())
        # By id once found: a scan by role name reads every actor's
        # attributes, which CARLA builds anew for each read.
        ego = find_actor_in_world(world, EGO_ROLE_NAME)
    except Exception:
        ego = None
    if ego is None:
        return _NO_EGO
    transform = ego.get_transform()
    ego_span = actor_vertical_span(ego, transform)
    others: list[Box] = []
    others_gap: list[float] = []
    others_actor: list["carla.Actor"] = []
    for actor in actors:
        kind = actor.type_id
        if actor.id == ego.id or not (
            kind.startswith("vehicle.") or kind.startswith("walker.")
        ):
            continue
        placed = actor.get_transform()
        # A road user parked under the map (hidden) is out of the scene.
        if placed.location.z < HIDDEN_BELOW_M:
            continue
        # One whose x or y is NaN or infinite is nowhere (#3653): kept, its
        # box would meet the ego's and scramble the nearest.
        location = placed.location
        if not (math.isfinite(float(location.x)) and math.isfinite(float(location.y))):
            _log_unplaceable(int(actor.id))
            continue
        others.append(ground_box(actor, placed))
        others_actor.append(actor)
        # One on another level of road -- on a bridge over the ego, in an
        # underpass beneath it -- may overlap the ego's box on the ground, but
        # is as far from it as the height between them.
        others_gap.append(level_gap(ego_span, actor_vertical_span(actor, placed)))
    return _Frame(
        transform.rotation.yaw,
        float(transform.location.z),
        ground_box(ego, transform),
        others,
        others_gap,
        ego,
        others_actor,
    )


def _map(world: "carla.World") -> "carla.Map":
    """The map of the world :func:`_frame` holds, fetched once: CARLA builds
    it anew on every call."""
    cached = _CACHE.carla_map
    if cached is not None:
        return cached
    import typesafe_carla.carla as carla  # noqa: PLC0415

    from .coordinate.map_manager import run_carla_map  # noqa: PLC0415

    found = run_carla_map(world)
    _CACHE.carla_map = found
    # typesafe_carla's lane type is an int (an IntEnum on the API side).
    _CACHE.driving = int(carla.LaneType.Driving)
    return found


def _use_map(world: "carla.World", carla_map: "carla.Map") -> None:
    """Read *world*'s map-based metrics on *carla_map* rather than the run's
    (:func:`_map`): the replay of recorded frames reads them on the map it is
    given (:func:`~autoware_carla_scenario.metric_batch.evaluate_metrics`),
    whichever map :class:`MapManager` holds."""
    import typesafe_carla.carla as carla  # noqa: PLC0415

    # Afresh: nothing read on another map (its junctions) is kept.
    _CACHE.world = None
    _hold(world)
    _CACHE.carla_map = carla_map
    _CACHE.driving = int(carla.LaneType.Driving)


def _in_frame(transform: "carla.Transform", x: float, y: float) -> tuple[float, float]:
    """The point ``(x, y)`` seen from *transform*: ``(ahead, lateral)`` in
    metres, ``ahead`` along its heading and ``lateral`` across it (positive to
    its right, CARLA's left-handed frame), both from its origin.

    :func:`~autoware_carla_scenario.measures.in_ego_frame` reads in it too.
    """
    yaw = math.radians(transform.rotation.yaw)
    forward_x, forward_y = math.cos(yaw), math.sin(yaw)
    dx = x - transform.location.x
    dy = y - transform.location.y
    return dx * forward_x + dy * forward_y, -dx * forward_y + dy * forward_x


def _along(waypoint: "carla.Waypoint", point: Point) -> float:
    """How far *point* is ahead of *waypoint* along its lane, in metres."""
    return _in_frame(waypoint.transform, point[0], point[1])[0]


def _on_lane(waypoint: "carla.Waypoint", point: Point, z: float, driving: int) -> bool:
    """Whether *point*, at the height *z*, is on *waypoint*'s lane where the
    waypoint is: a driving lane, across from it (within
    :data:`_LANE_ALONG_TOLERANCE_M` along the lane), within its half width and
    :data:`_LANE_EDGE_TOLERANCE_M` across it, and on its level of road."""
    if int(waypoint.lane_type) != driving:
        return False
    if abs(float(waypoint.transform.location.z) - z) > _LANE_LEVEL_M:
        return False
    if abs(_along(waypoint, point)) > _LANE_ALONG_TOLERANCE_M:
        return False
    half = float(waypoint.lane_width) / 2.0
    return abs(_lateral(waypoint, point)) <= half + _LANE_EDGE_TOLERANCE_M


def _on_lane_or_beside(
    waypoint: "carla.Waypoint", point: Point, z: float, driving: int
) -> "Optional[carla.Waypoint]":
    """*waypoint* when *point* is on its lane (:func:`_on_lane`), else the
    lane to its left or its right when the point is on that, else ``None``."""
    if _on_lane(waypoint, point, z, driving):
        return waypoint
    left = waypoint.get_left_lane()
    if left is not None and _on_lane(left, point, z, driving):
        return left
    right = waypoint.get_right_lane()
    if right is not None and _on_lane(right, point, z, driving):
        return right
    return None


def _driving_lane_at(
    carla_map: "carla.Map", point: Point, z: float, driving: int
) -> "Optional[carla.Waypoint]":
    """The driving lane under *point*, at the height *z*, ``None`` when it is
    on none.

    CARLA's point query (``get_waypoint(project_to_road=False)``) is asked
    first.  It finds no lane in a band about 0.2 m wide inside a lane, next to
    its boundary with the lane beside it (#1997), so when it finds none the
    point is projected to the nearest driving lane, and is on the road when it
    is within that lane's half width, or the half width of a driving lane
    beside it, plus :data:`_LANE_EDGE_TOLERANCE_M`.  The projection lands a
    few tenths of a metre before or beyond the point along the lane, and past
    a lane's end when the point is beyond it, so the lane is followed (onto
    the lanes before or after it) to where it is across from the point before
    it is measured.  A point beyond the outer lane's edge -- on a shoulder, a
    sidewalk, off the road -- is further out than that, and stays off.
    """
    import typesafe_carla.carla as carla  # noqa: PLC0415

    location = carla.Location(x=point[0], y=point[1], z=z)
    found = carla_map.get_waypoint(location, project_to_road=False, lane_type=driving)
    if found is not None:
        return found
    near = carla_map.get_waypoint(location, project_to_road=True, lane_type=driving)
    if near is None:
        return None
    on = _on_lane_or_beside(near, point, z, driving)
    if on is not None:
        return on
    ahead = _along(near, point)
    if abs(ahead) <= _LANE_ALONG_TOLERANCE_M:
        return None
    moved = near.next(ahead) if ahead > 0.0 else near.previous(-ahead)
    for waypoint in moved:
        on = _on_lane_or_beside(waypoint, point, z, driving)
        if on is not None:
            return on
    return None


def _driving_waypoint(
    world: "carla.World", point: Point, z: float
) -> "Optional[carla.Waypoint]":
    """The driving lane under *point*, at the height *z* (the ego's: where
    roads cross at different heights, the lane is the one it is on), ``None``
    when it is on none (:func:`_driving_lane_at`)."""
    carla_map = _map(world)
    return _driving_lane_at(carla_map, point, z, _CACHE.driving)


def _collision_bits(frame: _Frame) -> int:
    """AlpaSim's ``CollisionScorer``: each road user the ego's box meets meets
    its front edge, else its rear edge, else its side.  One on another level
    of road (a bridge, an underpass) meets none."""
    if not frame.collisions_read:
        box = frame.ego_box
        for i, other in enumerate(frame.others):
            # Its height above or below the ego's level is in the clearance.
            if frame.clearance(i) > 0.0:
                continue
            if segment_meets_box(box[0], box[1], other):
                frame.hits |= _FRONT
            elif segment_meets_box(box[2], box[3], other):
                frame.hits |= _REAR
            elif boxes_meet(box, other):
                frame.hits |= _LATERAL
        frame.collisions_read = True
    return frame.hits


def _offroad_bits(world: "carla.World", frame: _Frame) -> int:
    """AlpaSim's ``offroad``: the ego's box is not on the driving lanes.

    AlpaSim asks whether the union of the lanes around the ego covers its box;
    CARLA answers per point, so this asks it of the box's corners.  Raises
    without a map.
    """
    if not frame.offroad_read:
        for corner in frame.ego_box:
            if _driving_waypoint(world, corner, frame.ego_z) is None:
                frame.hits |= _OFFROAD
                break
        frame.offroad_read = True
    return frame.hits


def _centre_waypoint(world: "carla.World", frame: _Frame) -> "Optional[carla.Waypoint]":
    """The driving lane under the ego's centre."""
    if not frame.centre_read:
        frame.centre_waypoint = _driving_waypoint(world, frame.ego_centre, frame.ego_z)
        frame.centre_read = True
    return frame.centre_waypoint


# ---------------------------------------------------------------------------
# The metrics
# ---------------------------------------------------------------------------


def _event(world: "carla.World", mask: int) -> Optional[float]:
    """``1.0`` when the ego's box meets any of *mask*, else ``0.0``."""
    frame = _frame(world)
    if not frame.has_ego:
        return None
    if mask & _ANY_COLLISION:
        _collision_bits(frame)
    if mask & _OFFROAD:
        _offroad_bits(world, frame)
    return 1.0 if frame.hits & mask else 0.0


def _collision_any(world: "carla.World") -> Optional[float]:
    return _event(world, _ANY_COLLISION)


def _collision_front(world: "carla.World") -> Optional[float]:
    return _event(world, _FRONT)


def _collision_rear(world: "carla.World") -> Optional[float]:
    return _event(world, _REAR)


def _collision_lateral(world: "carla.World") -> Optional[float]:
    return _event(world, _LATERAL)


def _collision_at_fault(world: "carla.World") -> Optional[float]:
    return _event(world, _AT_FAULT)


#: The importance-sampling weight of the frame read, which the replay of a
#: run's frames publishes every frame (:func:`set_importance_sampling_weight`),
#: and the localization and route metrics' values, which it publishes under
#: their keys;
#: None outside one.  Published rather than read off the scenario, which this
#: module, imported by everything that reads a metric, cannot import.
_RUN: dict[str, Optional[float]] = {"weight": None}


def set_importance_sampling_weight(weight: Optional[float]) -> None:
    """Publish the weight of the frame read (the run's
    :attr:`BaseScenario.importance_sampling_weight` when it was recorded), or
    None when the replay ends."""
    _RUN["weight"] = weight


def _importance_sampling_weight(world: "carla.World") -> Optional[float]:
    """The weight of the frame read, or None outside a replay."""
    return _RUN["weight"]


# The localization and route metrics read the frame's values the replay
# publishes into _RUN under their keys (metric_batch), as the weight is; None
# outside one.


def _published(key: str) -> Optional[float]:
    """The value the replay published under *key*, or None."""
    return _RUN.get(key)


def _localization_error_m(world: "carla.World") -> Optional[float]:
    return _published(LOCALIZATION_ERROR_M)


def _localization_lateral_error_m(world: "carla.World") -> Optional[float]:
    return _published(LOCALIZATION_LATERAL_ERROR_M)


def _localization_longitudinal_error_m(world: "carla.World") -> Optional[float]:
    return _published(LOCALIZATION_LONGITUDINAL_ERROR_M)


def _localization_yaw_error_deg(world: "carla.World") -> Optional[float]:
    return _published(LOCALIZATION_YAW_ERROR_DEG)


def _localization_age_s(world: "carla.World") -> Optional[float]:
    return _published(LOCALIZATION_AGE_S)


def _progress(world: "carla.World") -> Optional[float]:
    return _published(PROGRESS)


def _progress_rel(world: "carla.World") -> Optional[float]:
    return _published(PROGRESS_REL)


def _dist_to_gt_trajectory(world: "carla.World") -> Optional[float]:
    return _published(DIST_TO_GT_TRAJECTORY)


def _dist_to_gt_location(world: "carla.World") -> Optional[float]:
    return _published(DIST_TO_GT_LOCATION)


def _gt_dist_traveled_m(world: "carla.World") -> Optional[float]:
    return _published(GT_DIST_TRAVELED_M)


class _Reversals:
    """Counts how often a signal turns back by at least *gap*: the steering
    reversal count of driver-workload studies (Markkula and Engstrom, 2006),
    which a drift one way, however long, does not add to."""

    gap: float
    count: int
    #: +1 while the signal rises, -1 while it falls, 0 until it has moved
    #: *gap* either way.
    heading: int
    #: The furthest it has gone the way it heads; until it heads anywhere,
    #: the lowest and the highest it has been.
    extreme: float
    low: float
    high: float

    def __init__(self, gap: float) -> None:
        self.gap = gap
        self.count = 0
        self.heading = 0
        self.extreme = 0.0
        self.low = math.inf
        self.high = -math.inf

    def add(self, value: float) -> None:
        if not math.isfinite(value):
            return  # A broken reading turns nothing back.
        if self.heading == 0:
            self.low = min(self.low, value)
            self.high = max(self.high, value)
            if value - self.low >= self.gap:
                self.heading, self.extreme = 1, value
            elif self.high - value >= self.gap:
                self.heading, self.extreme = -1, value
        elif (value - self.extreme) * self.heading >= 0.0:
            self.extreme = value
        elif abs(self.extreme - value) >= self.gap:
            self.count += 1
            self.heading, self.extreme = -self.heading, value


class _Before:
    """A frame looked for the ego's impact in, which had none: the ego's box,
    heading and velocity, the box and velocity of each road user on its
    level of road by actor id, and the ego's highest speed up to it.

    The frame an impact is first seen in comes after it: the physics has
    already exchanged the impact's momentum, and the ego has lost most of its
    speed.  The impact is measured from this one, the last before the boxes
    met (:func:`_impact_in`).

    The velocities are the recorded ones checked against each road user's
    motion since the frame kept before, at :attr:`time_s`
    (:func:`~autoware_carla_scenario.impact.moving_velocity`): an actor
    placed each tick -- a vehicle on a trajectory in ``position`` mode --
    reports 0 while it drives on.
    """

    ego_box: Box
    ego_yaw: float
    ego_velocity: tuple[float, float]
    max_speed_mps: float
    others: dict[int, tuple[Box, tuple[float, float]]]
    #: The frame's simulated time (s), ``None`` when not known.
    time_s: Optional[float]

    def __init__(
        self,
        ego_box: Box,
        ego_yaw: float,
        ego_velocity: tuple[float, float],
        max_speed_mps: float,
        others: dict[int, tuple[Box, tuple[float, float]]],
        time_s: Optional[float] = None,
    ) -> None:
        self.ego_box = ego_box
        self.ego_yaw = ego_yaw
        self.ego_velocity = ego_velocity
        self.max_speed_mps = max_speed_mps
        self.others = others
        self.time_s = time_s


class _Motion:
    """The ego's motion through the run so far (:func:`track_ego_motion`).

    ``lateral`` is how far the ego has moved across its lanes since the run
    began, in metres to the right: its velocity across the lane under it,
    summed over time.  The lane's heading is taken anew every frame, so a bend
    is not a drift; moving from lane to lane is, without the jump of a lane
    centre measured from.
    """

    ego_id: int
    at: Optional[float]
    lateral: float
    #: ``(elapsed, lateral)`` of the frames of the last
    #: :data:`_WOBBLE_WINDOW_S` seconds, oldest first.
    window: deque[tuple[float, float]]
    lateral_reversals: _Reversals
    steering_reversals: _Reversals
    #: The indicators the ego showed last (``TurnIndicatorState.value``), -1
    #: before the first frame, and how many times they changed since.
    indicator: int
    indicator_changes: int
    #: The ego's highest speed on the ground so far (m/s), until its first
    #: impact; that impact (:func:`_impact`), and the time of the last frame
    #: looked for it in.
    max_speed_mps: float
    impact: Optional[ImpactMeasurement]
    impact_looked_at: Optional[float]
    #: The ego's highest speed before the impact (m/s), once it happened.
    impact_max_speed_mps: float
    #: The last frame looked for the impact in, which had none: what the
    #: impact is measured from (:func:`_impact_in`).
    before: Optional[_Before]

    def __init__(self) -> None:
        self.ego_id = -1
        self.at = None
        self.lateral = 0.0
        self.window = deque()
        self.lateral_reversals = _Reversals(_LATERAL_REVERSAL_GAP_M)
        self.steering_reversals = _Reversals(_STEERING_REVERSAL_GAP)
        self.indicator = -1
        self.indicator_changes = 0
        self.max_speed_mps = 0.0
        self.impact = None
        self.impact_looked_at = None
        self.impact_max_speed_mps = 0.0
        self.before = None

    def wobble(self) -> Optional[float]:
        """The RMS of :attr:`lateral` over the window about the straight line
        that fits it best; None before it holds three frames."""
        n = len(self.window)
        if n < 3:
            return None
        mean_t = sum(t for t, _ in self.window) / n
        mean_y = sum(y for _, y in self.window) / n
        stt = sum((t - mean_t) ** 2 for t, _ in self.window)
        sty = sum((t - mean_t) * (y - mean_y) for t, y in self.window)
        slope = sty / stt if stt > 0.0 else 0.0
        residual = sum((y - mean_y - slope * (t - mean_t)) ** 2 for t, y in self.window)
        return math.sqrt(residual / n)


_MOTION: list[_Motion] = [_Motion()]


def reset_ego_motion() -> None:
    """Forget the ego's motion: the replay of a run's frames
    (:func:`~autoware_carla_scenario.metric_batch.evaluate_metrics`) starts
    from none."""
    _MOTION[0] = _Motion()


def _tracked_ego(world: "carla.World") -> "Optional[carla.Actor]":
    """The ego in *world*, which :func:`track_ego_motion` and
    :func:`track_ego_progress` follow, or ``None`` when there is none or the
    lookup raises (a world going away)."""
    try:
        return find_actor_in_world(world, EGO_ROLE_NAME)
    except Exception:
        return None


def track_ego_motion(world: "carla.World", elapsed: float) -> None:
    """Add the frame of *world* at *elapsed* simulated seconds to the ego's
    motion, which :data:`LATERAL_REVERSALS`, :data:`LATERAL_WOBBLE_M`,
    :data:`STEERING_REVERSALS` and :data:`TURN_INDICATOR_CHANGES` read.

    The replay of a run's frames calls it every frame, in order (the live run
    tracks only the ego's progress, :func:`track_ego_progress`); a frame at
    the time of the last one adds nothing.  Off the driving lanes, and in a junction, the ego has no lane
    to drift across, and its drift holds until it is back on one; it holds
    too for a frame whose velocity is not finite.  Another ego starts the motion
    anew.
    """
    ego = _tracked_ego(world)
    if ego is None:
        return
    motion = _MOTION[0]
    if motion.ego_id != ego.id:
        motion = _Motion()
        motion.ego_id = ego.id
        _MOTION[0] = motion
    last = motion.at
    if not math.isfinite(elapsed) or (last is not None and elapsed <= last):
        return
    motion.at = elapsed
    try:
        motion.steering_reversals.add(float(ego.get_control().steer))
    except Exception:
        pass
    _track_indicator(motion, ego)
    try:
        velocity = ego.get_velocity()
    except Exception:
        return
    if motion.impact is None:
        motion.max_speed_mps = max(
            motion.max_speed_mps, math.hypot(velocity.x, velocity.y)
        )
    if last is not None:
        # The ego's centre alone, not the frame :func:`_frame` reads: that
        # reads every actor, and this runs every tick whether or not anything
        # reads a metric.
        _hold(world)
        try:
            transform = ego.get_transform()
            waypoint = _driving_waypoint(
                world,
                box_centre(ground_box(ego, transform)),
                float(transform.location.z),
            )
        except Exception:
            waypoint = None
        # A junction's lanes overlap, and the one read may be another's, at
        # any angle to the ego's: its drift holds through the junction.
        if waypoint is not None and not waypoint.is_junction:
            yaw = math.radians(waypoint.transform.rotation.yaw)
            # A lane the other way (overtaking on it) is crossed the ego's way.
            if math.cos(yaw - math.radians(transform.rotation.yaw)) < 0.0:
                yaw += math.pi
            across = -velocity.x * math.sin(yaw) + velocity.y * math.cos(yaw)
            drift = across * (elapsed - last)
            # A velocity that is not finite holds the drift for the frame, as
            # off the lanes, rather than leave it NaN for the rest of the run.
            if math.isfinite(drift):
                motion.lateral += drift
    motion.lateral_reversals.add(motion.lateral)
    start = elapsed - _WOBBLE_WINDOW_S
    while motion.window and motion.window[0][0] < start:
        motion.window.popleft()
    motion.window.append((elapsed, motion.lateral))


#: The ego has moved once it has driven this far (m): a creep counts, a
#: roll on the spot does not.
_MOVED_M = 1.0
#: It stands still while it goes slower than this (m/s).
_STILL_MPS = 0.3


class _Progress:
    """How far the ego has got through the live run so far
    (:func:`track_ego_progress`), apart from its motion: the replay of the
    run's frames rebuilds that, and leaves this as the run left it."""

    ego_id: int
    at: Optional[float]
    #: How far the ego has driven (m); whether that is :data:`_MOVED_M`, and
    #: since when it has stood still (:data:`_STILL_MPS`), ``None`` while it
    #: moves.
    travelled_m: float
    moved: bool
    still_since: Optional[float]

    def __init__(self) -> None:
        self.ego_id = -1
        self.at = None
        self.travelled_m = 0.0
        self.moved = False
        self.still_since = None


_PROGRESS: list[_Progress] = [_Progress()]


def reset_ego_progress() -> None:
    """Forget the ego's progress: the runner calls it as a run begins and
    ends."""
    _PROGRESS[0] = _Progress()


def track_ego_progress(world: "carla.World", elapsed: float) -> None:
    """Add the frame of *world* at *elapsed* simulated seconds to the ego's
    progress, which :func:`ego_progress` reads.

    The runner calls it every tick; a frame at the time of the last one adds
    nothing, and another ego starts the progress anew.
    """
    ego = _tracked_ego(world)
    if ego is None:
        return
    progress = _PROGRESS[0]
    if progress.ego_id != ego.id:
        progress = _Progress()
        progress.ego_id = ego.id
        _PROGRESS[0] = progress
    last = progress.at
    if last is not None and elapsed <= last:
        return
    progress.at = elapsed
    try:
        velocity = ego.get_velocity()
    except Exception:
        return
    _track_progress(
        progress,
        math.hypot(velocity.x, velocity.y),
        elapsed,
        0.0 if last is None else elapsed - last,
    )


def _track_progress(
    progress: _Progress, speed: float, elapsed: float, dt: float
) -> None:
    """Note how far the ego, going at *speed* (m/s) for the *dt* s up to
    *elapsed*, has driven, and since when it has stood still."""
    step = speed * dt
    if math.isfinite(step):  # A broken speed adds nothing, rather than NaN.
        progress.travelled_m += step
    if progress.travelled_m >= _MOVED_M:
        progress.moved = True
    if speed >= _STILL_MPS:
        progress.still_since = None
    elif progress.still_since is None:
        progress.still_since = elapsed


def ego_progress() -> Optional[tuple[bool, float]]:
    """Whether the ego has moved this run, and how long it had stood still
    at its last frame, in seconds; ``None`` before its first frame
    (:func:`track_ego_progress`).

    What tells a timeout apart (:func:`~autoware_carla_scenario.failure.progress_detail`).
    The replay of the run's frames once it is over leaves it as it is.
    """
    progress = _PROGRESS[0]
    at = progress.at
    if at is None:
        return None
    since = progress.still_since
    return progress.moved, 0.0 if since is None else at - since


def _track_indicator(motion: _Motion, ego: "carla.Actor") -> None:
    """Count a change of the indicators *ego* shows since the last frame."""
    # Imported here: it reads CARLA's light bits, and this module does not
    # import CARLA at import time.
    from .utils.turn_indicator import is_vehicle, turn_indicators_of  # noqa: PLC0415

    try:
        if not is_vehicle(ego):
            return
        shown = int(turn_indicators_of(ego).value)
    except Exception:
        return
    if motion.indicator >= 0 and shown != motion.indicator:
        motion.indicator_changes += 1
    motion.indicator = shown


def _tracked(world: "carla.World") -> Optional[_Motion]:
    """The ego's motion, None without an ego or before its first frame."""
    motion = _MOTION[0]
    if motion.at is None:
        return None
    try:
        ego = find_actor_in_world(world, EGO_ROLE_NAME)
    except Exception:
        return None
    return motion if ego is not None and ego.id == motion.ego_id else None


def _lateral_reversals(world: "carla.World") -> Optional[float]:
    motion = _tracked(world)
    return None if motion is None else float(motion.lateral_reversals.count)


def _lateral_wobble_m(world: "carla.World") -> Optional[float]:
    motion = _tracked(world)
    return None if motion is None else motion.wobble()


def _steering_reversals(world: "carla.World") -> Optional[float]:
    motion = _tracked(world)
    return None if motion is None else float(motion.steering_reversals.count)


def _turn_indicator_changes(world: "carla.World") -> Optional[float]:
    motion = _tracked(world)
    if motion is None or motion.indicator < 0:
        return None
    return float(motion.indicator_changes)


# ---------------------------------------------------------------------------
# The impact: Euro NCAP's scores, from the first frame the ego hits someone
# ---------------------------------------------------------------------------

#: :data:`IMPACT_FACE`'s code of each face (:data:`~autoware_carla_scenario.impact.IMPACT_FACES`).
_FACE_CODES: dict[str, float] = {
    "front": IMPACT_FACE_FRONT,
    "rear": IMPACT_FACE_REAR,
    "left": IMPACT_FACE_LEFT,
    "right": IMPACT_FACE_RIGHT,
}


def _velocity(actor: "carla.Actor") -> tuple[float, float]:
    velocity = actor.get_velocity()
    return (float(velocity.x), float(velocity.y))


def _before(
    frame: _Frame,
    max_speed_mps: float,
    time_s: Optional[float] = None,
    previous: Optional[_Before] = None,
) -> Optional[_Before]:
    """*frame*, at *time_s*, as :class:`_Before` keeps it, its velocities
    checked against the motion since *previous*, the frame kept before it
    (:func:`~autoware_carla_scenario.impact.moving_velocity`); ``None``
    without an ego."""
    on_frame = frame.ego
    if on_frame is None or not frame.has_ego:
        return None
    ego: "carla.Actor" = on_frame
    span = -1.0
    earlier: Optional[_Before] = None
    if previous is not None and time_s is not None:
        kept: _Before = previous
        now: float = time_s
        if kept.time_s is not None:
            then: float = kept.time_s
            span = now - then
            earlier = kept
    others: dict[int, tuple[Box, tuple[float, float]]] = {}
    for i, other in enumerate(frame.others):
        if i >= len(frame.others_actor) or frame.others_gap[i] > 0.0:
            continue
        actor = frame.others_actor[i]
        key = int(actor.id)
        velocity = _velocity(actor)
        if earlier is not None:
            pre: _Before = earlier
            if key in pre.others:
                velocity = moving_velocity(
                    velocity, box_centre(pre.others[key][0]), box_centre(other), span
                )
        others[key] = (other, velocity)
    ego_velocity = _velocity(ego)
    if earlier is not None:
        pre_ego: _Before = earlier
        ego_velocity = moving_velocity(
            ego_velocity, box_centre(pre_ego.ego_box), box_centre(frame.ego_box), span
        )
    return _Before(
        frame.ego_box, frame.ego_yaw, ego_velocity, max_speed_mps, others, time_s
    )


class _Found:
    """An impact :func:`_impact_in` measured: the measurement and the ego's
    highest speed before it (m/s)."""

    impact: ImpactMeasurement
    max_speed_mps: float

    def __init__(self, impact: ImpactMeasurement, max_speed_mps: float) -> None:
        self.impact = impact
        self.max_speed_mps = max_speed_mps


def _measure(
    swept: Optional[tuple[Box, Box]],
    seen: tuple[Box, Box],
    ego_yaw: float,
    velocities: tuple[tuple[float, float], tuple[float, float]],
    span_s: Optional[float] = None,
) -> ImpactMeasurement:
    """The impact swept from the boxes of the frame before, *swept*, to
    their first touch, or failing that (no frame before, or their motion
    does not bring them together by the frame seen, *span_s* seconds on,
    :func:`~autoware_carla_scenario.impact.contact_window_s`) in the boxes
    as *seen*, either at *velocities* (the ego's, the other's)."""
    if swept is not None:
        boxes: tuple[Box, Box] = swept
        found = first_contact(
            boxes[0],
            ego_yaw,
            velocities[0],
            boxes[1],
            velocities[1],
            latest_s=contact_window_s(span_s),
        )
        if found is not None:
            return found
    return measure_impact(seen[0], ego_yaw, velocities[0], seen[1], velocities[1])


def _measure_from(
    frame: _Frame,
    ego: "carla.Actor",
    i: int,
    before: Optional[_Before],
    max_speed_mps: float,
    time_s: Optional[float] = None,
) -> _Found:
    """The ego's impact with the *i*-th road user of *frame*, at *time_s*,
    whose box meets the ego's.

    Measured from *before*, the frame before, when the road user was in it:
    its speeds, and the boxes moved on from it to the instant they first
    touch (:func:`~autoware_carla_scenario.impact.first_contact`), no later
    than *frame* (a tick on when either time is not known).  When their
    motion does not bring them together by then, the speeds are still that
    frame's and the location *frame*'s; with no frame before (an impact in
    the first frame, a road user just spawned) all are *frame*'s.
    """
    actor = frame.others_actor[i]
    seen = (frame.ego_box, frame.others[i])
    ego_yaw = frame.ego_yaw
    velocities = (_velocity(ego), _velocity(actor))
    swept: Optional[tuple[Box, Box]] = None
    span_s: Optional[float] = None
    if before is not None:
        pre: _Before = before
        if time_s is not None and pre.time_s is not None:
            now: float = time_s
            then: float = pre.time_s
            span_s = now - then
        key = int(actor.id)
        if key in pre.others:
            pre_box, pre_velocity = pre.others[key]
            velocities = (pre.ego_velocity, pre_velocity)
            max_speed_mps = pre.max_speed_mps
            ego_yaw = pre.ego_yaw
            swept = (pre.ego_box, pre_box)
    impact = _measure(swept, seen, ego_yaw, velocities, span_s)
    return _Found(impact, max_speed_mps)


def _impact_in(
    frame: _Frame,
    before: Optional[_Before],
    max_speed_mps: float,
    time_s: Optional[float] = None,
) -> Optional[_Found]:
    """The ego's impact in *frame*, at *time_s*: with the road user whose
    box meets its own (on its level of road, as :data:`COLLISION_ANY` reads
    it), the one on its front before one on its rear before one on a side,
    and the nearest of those; ``None`` when it meets none.  It is measured from *before*, the
    frame before (:func:`_measure_from`); *max_speed_mps* is the ego's
    highest speed so far, for an impact with no frame before."""
    on_frame = frame.ego
    if on_frame is None or not frame.has_ego:
        return None
    ego: "carla.Actor" = on_frame
    best: Optional[_Found] = None
    best_face = math.inf
    best_apart = math.inf
    for i, other in enumerate(frame.others):
        if frame.clearance(i) > 0.0 or not boxes_meet(frame.ego_box, other):
            continue
        if i >= len(frame.others_actor):
            continue
        found = _measure_from(frame, ego, i, before, max_speed_mps, time_s)
        centre = frame.others_centre[i]
        # The front, then the rear, then either side alike: the left and the
        # right rank the same, and the nearer of them is taken.
        face = min(_FACE_CODES[found.impact.face], IMPACT_FACE_LEFT)
        apart = math.hypot(
            centre[0] - frame.ego_centre[0], centre[1] - frame.ego_centre[1]
        )
        if face < best_face or (face == best_face and apart < best_apart):
            best = found
            best_face = face
            best_apart = apart
    return best


def _impact(world: "carla.World") -> Optional[_Motion]:
    """The ego's motion with its first impact looked for up to this frame;
    ``None`` outside the replay of a run's frames (:func:`_tracked`).

    The replay reads every metric every frame, in order, so the first frame
    an impact metric reads the ego's box meeting another road user's is the
    frame of its first impact.  That frame is after the impact, so the
    impact is measured from the frame before it, kept as each frame without
    one is looked at (:func:`_impact_in`), and held to the end of the run.
    """
    tracked = _tracked(world)
    if tracked is None:
        return None
    motion: _Motion = tracked
    if motion.impact is None and motion.impact_looked_at != motion.at:
        motion.impact_looked_at = motion.at
        frame = _frame(world)
        found = _impact_in(frame, motion.before, motion.max_speed_mps, motion.at)
        if found is None:
            motion.before = _before(
                frame, motion.max_speed_mps, motion.at, motion.before
            )
        else:
            impact: _Found = found
            motion.impact = impact.impact
            motion.impact_max_speed_mps = impact.max_speed_mps
            motion.before = None
    return motion


def _first_impact(world: "carla.World") -> tuple[bool, Optional[ImpactMeasurement]]:
    """Whether the replay tracks the ego (:func:`_impact`), and its first
    impact so far, ``None`` before one."""
    motion = _impact(world)
    if motion is None:
        return (False, None)
    return (True, motion.impact)


def _impact_speed_kmh(world: "carla.World") -> Optional[float]:
    tracked, impact = _first_impact(world)
    if not tracked:
        return None
    if impact is None:
        return 0.0
    found: ImpactMeasurement = impact
    return found.ego_speed_mps * MPS_TO_KMH


def _relative_impact_speed_kmh(world: "carla.World") -> Optional[float]:
    tracked, impact = _first_impact(world)
    if not tracked:
        return None
    if impact is None:
        return 0.0
    found: ImpactMeasurement = impact
    return found.relative_speed_mps * MPS_TO_KMH


def _speed_reduction_kmh(world: "carla.World") -> Optional[float]:
    impact = _first_impact(world)[1]
    if impact is None:
        return None
    found: ImpactMeasurement = impact
    # The motion _first_impact read the impact from (_tracked): the ego's
    # highest speed before the impact.
    highest = _MOTION[0].impact_max_speed_mps
    return max(highest - found.ego_speed_mps, 0.0) * MPS_TO_KMH


def _impact_location_pct(world: "carla.World") -> Optional[float]:
    impact = _first_impact(world)[1]
    if impact is None:
        return None
    found: ImpactMeasurement = impact
    return found.location_pct


def _impact_face(world: "carla.World") -> Optional[float]:
    impact = _first_impact(world)[1]
    if impact is None:
        return None
    found: ImpactMeasurement = impact
    return _FACE_CODES[found.face]


# ---------------------------------------------------------------------------
# CommonRoad: CriMe's and CommonRoad-Reach's, read in a worker of their own
# ---------------------------------------------------------------------------


def _commonroad(key: str) -> Optional[float]:
    """Nothing: a CommonRoad metric is computed from a run's recorded frames
    once it is over (:mod:`autoware_carla_scenario.metric_batch`), not read
    off a live world."""
    return None


def _crime_ttc_s(world: "carla.World") -> Optional[float]:
    return _commonroad(CRIME_TTC_S)


def _crime_thw_s(world: "carla.World") -> Optional[float]:
    return _commonroad(CRIME_THW_S)


def _crime_hw_m(world: "carla.World") -> Optional[float]:
    return _commonroad(CRIME_HW_M)


def _crime_ttb_s(world: "carla.World") -> Optional[float]:
    return _commonroad(CRIME_TTB_S)


def _crime_ttce_s(world: "carla.World") -> Optional[float]:
    return _commonroad(CRIME_TTCE_S)


def _crime_dce_m(world: "carla.World") -> Optional[float]:
    return _commonroad(CRIME_DCE_M)


def _crime_a_long_req_mps2(world: "carla.World") -> Optional[float]:
    return _commonroad(CRIME_A_LONG_REQ_MPS2)


def _crime_a_lat_req_mps2(world: "carla.World") -> Optional[float]:
    return _commonroad(CRIME_A_LAT_REQ_MPS2)


def _crime_btn(world: "carla.World") -> Optional[float]:
    return _commonroad(CRIME_BTN)


def _crime_stn(world: "carla.World") -> Optional[float]:
    return _commonroad(CRIME_STN)


def _crime_ttr_s(world: "carla.World") -> Optional[float]:
    return _commonroad(CRIME_TTR_S)


def _crime_wttr_s(world: "carla.World") -> Optional[float]:
    return _commonroad(CRIME_WTTR_S)


def _reach_drivable_area_m2(world: "carla.World") -> Optional[float]:
    return _commonroad(REACH_DRIVABLE_AREA_M2)


def _reach_drivable_area_sum_m2(world: "carla.World") -> Optional[float]:
    return _commonroad(REACH_DRIVABLE_AREA_SUM_M2)


def _offroad(world: "carla.World") -> Optional[float]:
    return _event(world, _OFFROAD)


def _offroad_or_collision(world: "carla.World") -> Optional[float]:
    return _event(world, _OFFROAD | _ANY_COLLISION)


def _offroad_or_collision_at_fault(world: "carla.World") -> Optional[float]:
    return _event(world, _OFFROAD | _AT_FAULT)


def _min_distance_to_obstacle_m(world: "carla.World") -> Optional[float]:
    """AlpaSim's ``MinDistanceToObstacleScorer``: box to box, ``None`` when
    the ego is alone; across the height between them too for a road user on
    another level of road (:meth:`_Frame.distance`)."""
    frame = _frame(world)
    if not frame.has_ego or not frame.others:
        return None
    # Nearest circle first: once a circle is further than the best box yet,
    # so are the boxes of it and of every road user after it.
    order = sorted(range(len(frame.others)), key=frame.clearance)
    best = math.inf
    for i in order:
        if frame.clearance(i) >= best:
            break
        best = min(best, frame.distance(i))
    return best


def _cell(point: Point) -> tuple[int, int]:
    """The :data:`_JUNCTION_CELL_M` cell *point* is in."""
    return (
        int(math.floor(point[0] / _JUNCTION_CELL_M)),
        int(math.floor(point[1] / _JUNCTION_CELL_M)),
    )


def _junction_lanes_near(
    world: "carla.World", point: Point
) -> tuple[list[_LaneSample], list["carla.Waypoint"]]:
    """The samples of the map's junction lanes in *point*'s cell and the eight
    around it, and their waypoints, in the same order.

    Every driving lane in a junction is sampled every
    :data:`_JUNCTION_SAMPLE_M` (``Map.generate_waypoints``), once per map:
    ``Junction.get_waypoints`` and the map's topology leave out some of a
    junction's connecting lanes.
    """
    if not _CACHE.junctions_read:
        cells: dict[tuple[int, int], list[_LaneSample]] = {}
        cell_waypoints: dict[tuple[int, int], list["carla.Waypoint"]] = {}
        driving = _CACHE.driving
        for waypoint in _map(world).generate_waypoints(_JUNCTION_SAMPLE_M):
            if not waypoint.is_junction or int(waypoint.lane_type) != driving:
                continue
            transform = waypoint.transform
            x, y = float(transform.location.x), float(transform.location.y)
            sample: _LaneSample = (
                x,
                y,
                float(transform.location.z),
                float(transform.rotation.yaw),
                float(waypoint.lane_width) / 2.0,
            )
            cells.setdefault(_cell((x, y)), []).append(sample)
            cell_waypoints.setdefault(_cell((x, y)), []).append(waypoint)
        _CACHE.junctions = cells
        _CACHE.junction_waypoints = cell_waypoints
        _CACHE.junctions_read = True
    column, row = _cell(point)
    near: list[_LaneSample] = []
    near_waypoints: list["carla.Waypoint"] = []
    for i in range(column - 1, column + 2):
        for j in range(row - 1, row + 2):
            found = _CACHE.junctions.get((i, j))
            if found is not None:
                near.extend(found)
                near_waypoints.extend(_CACHE.junction_waypoints[(i, j)])
    return near, near_waypoints


def _axis_gap_deg(yaw: float, lane_yaw: float) -> float:
    """How far *lane_yaw*'s line turns from *yaw*'s, either way along it, in
    degrees: from ``0`` (along it, or against it) to ``90`` (across it)."""
    from .kinematics.angle import normalize_angle_deg  # noqa: PLC0415

    gap = abs(normalize_angle_deg(yaw - lane_yaw))
    return min(gap, 180.0 - gap)


def _junction_lane_along(
    world: "carla.World",
    point: Point,
    z: float,
    yaw: float,
    across_at_most: float,
    either_way: bool,
) -> "Optional[carla.Waypoint]":
    """The waypoint of the sample of a driving lane in a junction under
    *point* (at the height *z*) that runs closest to *yaw* -- to its line,
    either way along it, when *either_way* (:func:`_axis_gap_deg`) -- or
    ``None`` when none is under it.

    A junction's connecting lanes overlap each other and the ends of the roads
    around it, and the lane CARLA finds under a point may be another
    approach's, at any angle to the ego's (#1997): each sample of a junction
    lane (:func:`_junction_lanes_near`) the point is across from, within half
    a sample's spacing along it and, across it, within its half width and
    :data:`_LANE_EDGE_TOLERANCE_M` and within *across_at_most*, is a lane
    under the point.
    """
    from .kinematics.angle import normalize_angle_deg  # noqa: PLC0415

    reach = _JUNCTION_SAMPLE_M / 2.0 + _LANE_EDGE_TOLERANCE_M
    best: "Optional[carla.Waypoint]" = None
    best_gap = math.inf
    samples, waypoints = _junction_lanes_near(world, point)
    for k in range(len(samples)):
        x, y, sample_z, sample_yaw, half = samples[k]
        if abs(sample_z - z) > _LANE_LEVEL_M:
            continue
        across = min(half + _LANE_EDGE_TOLERANCE_M, across_at_most)
        dx, dy = point[0] - x, point[1] - y
        if dx * dx + dy * dy > (across + reach) * (across + reach):
            continue
        rad = math.radians(sample_yaw)
        if abs(dx * math.cos(rad) + dy * math.sin(rad)) > reach:
            continue
        if abs(-dx * math.sin(rad) + dy * math.cos(rad)) > across:
            continue
        if either_way:
            gap = _axis_gap_deg(yaw, sample_yaw)
        else:
            gap = abs(normalize_angle_deg(yaw - sample_yaw))
        if gap < best_gap:
            best = waypoints[k]
            best_gap = gap
    return best


def _heads_along_junction_lane(
    world: "carla.World", point: Point, z: float, yaw: float
) -> bool:
    """Whether a driving lane in a junction under *point* (at the height *z*),
    its centre line within :data:`_JUNCTION_LATERAL_M` of *point*
    (:func:`_junction_lane_along`), runs within
    :data:`_WRONG_LANE_HEADING_DEG` of *yaw*.
    """
    from .kinematics.angle import normalize_angle_deg  # noqa: PLC0415

    lane = _junction_lane_along(world, point, z, yaw, _JUNCTION_LATERAL_M, False)
    if lane is None:
        return False
    gap = abs(normalize_angle_deg(yaw - float(lane.transform.rotation.yaw)))
    return gap <= _WRONG_LANE_HEADING_DEG


def _wrong_lane(world: "carla.World") -> Optional[float]:
    """AlpaSim's ``wrong_lane``: the ego heads more than 120 degrees away from
    the driving lane under its centre.

    Where junction lanes are under its centre -- in a junction, whose
    connecting lanes overlap, and on the end of a road they reach over -- it
    is against the lane only when it heads more than 120 degrees away from
    the lane found and from every junction lane under its centre
    (:func:`_heads_along_junction_lane`): the lane CARLA finds there may be
    another approach's, and the ego on any of them is on its way.

    ``None`` when its centre is on no driving lane: off the road, there is no
    lane to be the wrong way along.
    """
    # Imported here: the kinematics package imports CARLA, and this module
    # does not at import time (the scenario editor reads it without CARLA).
    from .kinematics.angle import normalize_angle_deg  # noqa: PLC0415

    frame = _frame(world)
    if not frame.has_ego:
        return None
    waypoint = _centre_waypoint(world, frame)
    if waypoint is None:
        return None
    gap = abs(normalize_angle_deg(frame.ego_yaw - waypoint.transform.rotation.yaw))
    if gap <= _WRONG_LANE_HEADING_DEG:
        return 0.0
    if _heads_along_junction_lane(world, frame.ego_centre, frame.ego_z, frame.ego_yaw):
        return 0.0
    return 1.0


def _lateral(waypoint: "carla.Waypoint", point: Point) -> float:
    """How far *point* is to the right of *waypoint*'s centre line, in metres."""
    return _in_frame(waypoint.transform, point[0], point[1])[1]


def _side_width(waypoint: "carla.Waypoint", right: bool, start: float) -> float:
    """How far the driving lanes reach beyond *waypoint*'s, to one side.

    Lanes beside it are walked while they are driving lanes whose near edge is
    within :data:`_LANE_SEARCH_RADIUS_M` of the ego's centre, *start* metres
    from it; their widths are summed.  A lane of the opposite direction counts,
    as it does in AlpaSim, whose lane union takes every lane around the ego.
    """
    reach = 0.0
    lane = waypoint
    for _ in range(_MAX_SIDE_LANES):
        beside = lane.get_right_lane() if right else lane.get_left_lane()
        if beside is None or int(beside.lane_type) != _CACHE.driving:
            break
        if start + reach > _LANE_SEARCH_RADIUS_M:
            break
        reach += float(beside.lane_width)
        # Across the centre line, CARLA's "right" of a lane of the opposite
        # direction is the ego's left: keep walking away from the ego.
        if beside.lane_id * lane.lane_id < 0:
            right = not right
        lane = beside
    return reach


def _min_distance_to_lane_boundary_m(world: "carla.World") -> Optional[float]:
    """AlpaSim's ``min_distance_to_lane_boundary_m``: how far the ego's box is
    from the edge of the driving lanes around it; ``0.0`` off the road.

    The lanes are taken as parallel strips beside the lane under the ego's
    centre, as wide as CARLA says they are there, which holds on a road and
    is an approximation where a lane widens or bends.

    In a junction, whose connecting lanes overlap, the lane CARLA finds under
    the ego's centre may be another approach's, crossing the ego's path, and
    the ego's length would be measured across it (#2804); so may it on the end
    of a road the junction's lanes reach over.  Where the lane found is a
    junction's, or turns more than :data:`_LANE_BOUNDARY_AXIS_DEG` from the
    ego's axis, the ego is measured against the junction lane under its
    centre whose line runs closest to its axis (:func:`_junction_lane_along`),
    and the lanes beside it, when that runs within
    :data:`_LANE_BOUNDARY_AXIS_DEG` of it and the lane found does not -- or
    does, but the junction lane runs :data:`_JUNCTION_HEADING_MARGIN_DEG`
    closer.  ``None`` when the lane found turns more than
    :data:`_LANE_BOUNDARY_AXIS_DEG` from the ego's axis and no junction lane
    under its centre runs within it either, unless the lane found is a road's
    and no junction lane is under the centre at all: as for the weaving, there
    is no lane the ego follows.
    """
    frame = _frame(world)
    if not frame.has_ego:
        return None
    if _offroad_bits(world, frame) & _OFFROAD:
        return 0.0
    waypoint = _centre_waypoint(world, frame)
    if waypoint is None:
        return 0.0
    found_gap = _axis_gap_deg(frame.ego_yaw, waypoint.transform.rotation.yaw)
    if waypoint.is_junction or found_gap > _LANE_BOUNDARY_AXIS_DEG:
        lane = _junction_lane_along(
            world, frame.ego_centre, frame.ego_z, frame.ego_yaw, math.inf, True
        )
        if lane is not None:
            lane_gap = _axis_gap_deg(frame.ego_yaw, lane.transform.rotation.yaw)
            if lane_gap <= _LANE_BOUNDARY_AXIS_DEG and (
                found_gap > _LANE_BOUNDARY_AXIS_DEG
                or lane_gap + _JUNCTION_HEADING_MARGIN_DEG < found_gap
            ):
                waypoint = lane
            elif found_gap > _LANE_BOUNDARY_AXIS_DEG:
                return None
        elif found_gap > _LANE_BOUNDARY_AXIS_DEG and waypoint.is_junction:
            return None
    half = float(waypoint.lane_width) / 2.0
    laterals = [_lateral(waypoint, corner) for corner in frame.ego_box]
    centre_lateral = _lateral(waypoint, frame.ego_centre)
    right_edge = half + _side_width(waypoint, True, half - centre_lateral)
    left_edge = half + _side_width(waypoint, False, half + centre_lateral)
    gap = min(right_edge - max(laterals), left_edge + min(laterals))
    return max(gap, 0.0)


#: The built-in metrics, by key: AlpaSim's, as CARLA reads them, and
#: CriMe's and CommonRoad-Reach's (:data:`COMMONROAD_METRICS`).
BUILT_IN_METRICS: dict[str, Metric] = {
    m.key: m
    for m in [
        Metric(
            COLLISION_ANY,
            _collision_any,
            title="Collision (any)",
            boolean=True,
            text="1 while the ego's bounding box overlaps another vehicle's or "
            "a pedestrian's, else 0 (AlpaSim collision_any)",
        ),
        Metric(
            COLLISION_FRONT,
            _collision_front,
            title="Collision (front)",
            boolean=True,
            text="1 while another road user's box overlaps the ego's front edge "
            "(AlpaSim collision_front)",
        ),
        Metric(
            COLLISION_REAR,
            _collision_rear,
            title="Collision (rear)",
            boolean=True,
            text="1 while another road user's box overlaps the ego's rear edge "
            "and not its front (AlpaSim collision_rear)",
        ),
        Metric(
            COLLISION_LATERAL,
            _collision_lateral,
            title="Collision (lateral)",
            boolean=True,
            text="1 while another road user's box overlaps the ego's and "
            "neither its front nor its rear edge (AlpaSim collision_lateral)",
        ),
        Metric(
            COLLISION_AT_FAULT,
            _collision_at_fault,
            title="Collision at fault",
            boolean=True,
            text="1 during a front or a lateral collision (AlpaSim collision_at_fault)",
        ),
        Metric(
            OFFROAD,
            _offroad,
            title="Off the road",
            boolean=True,
            text="1 while a corner of the ego's box is on no driving lane "
            "(AlpaSim offroad)",
        ),
        Metric(
            OFFROAD_OR_COLLISION,
            _offroad_or_collision,
            title="Off the road or collision",
            boolean=True,
            text="1 while off the road or in any collision "
            "(AlpaSim offroad_or_collision)",
        ),
        Metric(
            OFFROAD_OR_COLLISION_AT_FAULT,
            _offroad_or_collision_at_fault,
            title="Off the road or collision at fault",
            boolean=True,
            text="1 while off the road or in a collision at fault "
            "(AlpaSim offroad_or_collision_at_fault)",
        ),
        Metric(
            WRONG_LANE,
            _wrong_lane,
            title="Against the lane",
            boolean=True,
            text="1 while the ego heads more than 120 degrees away from the "
            "driving lane under it, else 0; unread off the road "
            "(AlpaSim wrong_lane)",
        ),
        Metric(
            MIN_DISTANCE_TO_OBSTACLE_M,
            _min_distance_to_obstacle_m,
            title="Distance to obstacle",
            unit="m",
            text="Box to box, to the nearest other vehicle or pedestrian; 0 "
            "when touching (AlpaSim min_distance_to_obstacle_m)",
            aggregation="min",
        ),
        Metric(
            MIN_DISTANCE_TO_LANE_BOUNDARY_M,
            _min_distance_to_lane_boundary_m,
            title="Distance to lane edge",
            unit="m",
            text="From the ego's box to the edge of the driving lanes around "
            "it; 0 off the road (AlpaSim min_distance_to_lane_boundary_m)",
            aggregation="min",
        ),
        Metric(
            IMPORTANCE_SAMPLING_WEIGHT,
            _importance_sampling_weight,
            title="Importance-sampling weight",
            unit="ratio",
            text="The run's likelihood ratio so far, the product of NADE's "
            "p/q and (1-p)/(1-q) (1 without NADE); a batch of runs weighted "
            "by its last value estimates the naturalistic rate",
            aggregation="last",
        ),
        Metric(
            LATERAL_REVERSALS,
            _lateral_reversals,
            title="Weaving (reversals)",
            unit="count",
            text="How many times so far the ego's drift across its lane turned "
            "back by 0.1 m or more; a lane change is a drift, not a reversal",
            aggregation="last",
        ),
        Metric(
            LATERAL_WOBBLE_M,
            _lateral_wobble_m,
            title="Weaving (amplitude)",
            unit="m",
            text="How far the ego strayed across its lane about its course "
            "over the last 4 s, RMS",
            aggregation="max",
        ),
        Metric(
            STEERING_REVERSALS,
            _steering_reversals,
            title="Steering reversals",
            unit="count",
            text="How many times so far the steering applied to the ego "
            "turned back by 0.05 of full lock or more",
            aggregation="last",
        ),
        Metric(
            TURN_INDICATOR_CHANGES,
            _turn_indicator_changes,
            title="Turn indicator changes",
            unit="count",
            text="How many times so far the ego's turn indicators changed: "
            "off, left, right or hazard",
            aggregation="last",
        ),
        Metric(
            IMPACT_SPEED_KMH,
            _impact_speed_kmh,
            title="Impact speed",
            unit="km/h",
            text="The ego's speed at its first impact with another road user "
            "(Euro NCAP Vimpact); 0 until it hits one",
            aggregation="last",
        ),
        Metric(
            RELATIVE_IMPACT_SPEED_KMH,
            _relative_impact_speed_kmh,
            title="Relative impact speed",
            unit="km/h",
            text="The ego's velocity along its own axis less the road user's "
            "along it at its first impact (Euro NCAP Vrel_impact); 0 until "
            "it hits one",
            aggregation="last",
        ),
        Metric(
            SPEED_REDUCTION_KMH,
            _speed_reduction_kmh,
            title="Speed reduction",
            unit="km/h",
            text="The ego's highest speed up to its first impact less its "
            "speed at the impact (Euro NCAP Vreduction); unread until it "
            "hits a road user",
            aggregation="last",
        ),
        Metric(
            IMPACT_LOCATION_PCT,
            _impact_location_pct,
            title="Impact location",
            unit="%",
            text="Where the road user hit the ego at its first impact: across "
            "its width from its right edge (0) to its left (100) on the "
            "front or the rear, along its length from its rear (0) to its "
            "front (100) on a side (Euro NCAP impact location); unread "
            "until it hits one",
            aggregation="last",
        ),
        Metric(
            IMPACT_FACE,
            _impact_face,
            title="Impact face",
            text="The face of the ego hit at its first impact: 1 front, 2 "
            "rear, 3 left, 4 right; unread until it hits a road user",
            aggregation="last",
        ),
        Metric(
            LOCALIZATION_ERROR_M,
            _localization_error_m,
            title="Localization error",
            unit="m",
            text="How far the ego's stack's localization estimate puts its "
            "base_link from where it was at the estimate's stamp, "
            "horizontally; unread without an estimate",
            aggregation="max",
        ),
        Metric(
            LOCALIZATION_LATERAL_ERROR_M,
            _localization_lateral_error_m,
            title="Localization error (lateral)",
            unit="m",
            text="The localization error across the ego's heading; unread "
            "without an estimate",
            aggregation="max",
        ),
        Metric(
            LOCALIZATION_LONGITUDINAL_ERROR_M,
            _localization_longitudinal_error_m,
            title="Localization error (longitudinal)",
            unit="m",
            text="The localization error along the ego's heading; unread "
            "without an estimate",
            aggregation="max",
        ),
        Metric(
            LOCALIZATION_YAW_ERROR_DEG,
            _localization_yaw_error_deg,
            title="Localization error (heading)",
            unit="deg",
            text="How far the estimated heading is from the ego's at the "
            "estimate's stamp; unread without an estimate",
            aggregation="max",
        ),
        Metric(
            LOCALIZATION_AGE_S,
            _localization_age_s,
            title="Localization age",
            unit="s",
            text="How old the newest localization estimate is: the frame's "
            "simulated time less its stamp; unread before the first",
            aggregation="max",
        ),
        Metric(
            PROGRESS,
            _progress,
            title="Route progress",
            unit="ratio",
            text="How far along the route the point of it nearest the ego "
            "is, as a fraction of its length; needs a route",
            aggregation="last",
        ),
        Metric(
            PROGRESS_REL,
            _progress_rel,
            title="Route progress (so far)",
            unit="ratio",
            text="How far along the route so far the point of it nearest the "
            "ego is, as a fraction of its length; needs a timed route",
            aggregation="min",
        ),
        Metric(
            DIST_TO_GT_TRAJECTORY,
            _dist_to_gt_trajectory,
            title="Distance to the route",
            unit="m",
            text="From the ego to the nearest point of the route; needs a " "route",
            aggregation="max",
        ),
        Metric(
            DIST_TO_GT_LOCATION,
            _dist_to_gt_location,
            title="Distance to the route's location",
            unit="m",
            text="From the ego to where the route has it at the frame's "
            "time; needs a timed route",
            aggregation="max",
        ),
        Metric(
            GT_DIST_TRAVELED_M,
            _gt_dist_traveled_m,
            title="Route length",
            unit="m",
            text="The route's length; needs a route",
            aggregation="last",
        ),
        Metric(
            CRIME_TTC_S,
            _crime_ttc_s,
            title="Time to collision (CriMe)",
            unit="s",
            text="Seconds until the ego hits a road user ahead in its lane, "
            "both holding their acceleration until they stop; inf when they "
            "never meet (CriMe TTC)",
            aggregation="min",
        ),
        Metric(
            CRIME_THW_S,
            _crime_thw_s,
            title="Time headway (CriMe)",
            unit="s",
            text="Seconds until the ego reaches where the road user ahead is "
            "now (CriMe THW)",
            aggregation="min",
        ),
        Metric(
            CRIME_HW_M,
            _crime_hw_m,
            title="Headway (CriMe)",
            unit="m",
            text="From the ego's front to the rear of the road user ahead, "
            "along the lane (CriMe HW)",
            aggregation="min",
        ),
        Metric(
            CRIME_TTB_S,
            _crime_ttb_s,
            title="Time to brake (CriMe)",
            unit="s",
            text="Seconds left before the ego must brake at full to avoid a "
            "collision; inf when it hits no one, 0 when braking at full no "
            "longer avoids it even now (CriMe TTB)",
            aggregation="min",
        ),
        Metric(
            CRIME_TTCE_S,
            _crime_ttce_s,
            title="Time to closest encounter (CriMe)",
            unit="s",
            text="Seconds until the ego and a road user come closest, both "
            "going on as they go (CriMe TTCE)",
            aggregation="min",
        ),
        Metric(
            CRIME_DCE_M,
            _crime_dce_m,
            title="Distance of closest encounter (CriMe)",
            unit="m",
            text="Metres between the ego and a road user when they come "
            "closest; 0 when they would collide (CriMe DCE)",
            aggregation="min",
        ),
        Metric(
            CRIME_A_LONG_REQ_MPS2,
            _crime_a_long_req_mps2,
            title="Required deceleration (CriMe)",
            unit="m/s^2",
            text="The longitudinal acceleration the ego needs not to hit the "
            "road user ahead, negative to brake; -inf when braking alone "
            "cannot avoid a contact within the prediction horizon "
            "(horizon_s, 3 s by default) (CriMe ALongReq)",
            aggregation="min",
        ),
        Metric(
            CRIME_A_LAT_REQ_MPS2,
            _crime_a_lat_req_mps2,
            title="Required lateral acceleration (CriMe)",
            unit="m/s^2",
            text="The lateral acceleration the ego needs to steer clear of a "
            "road user (CriMe ALatReq)",
            aggregation="max",
        ),
        Metric(
            CRIME_BTN,
            _crime_btn,
            title="Brake threat number (CriMe)",
            unit="ratio",
            text="The deceleration the ego needs not to hit the road user "
            "ahead over the most it can brake; above 1 braking alone no "
            "longer avoids it, inf when no braking avoids a contact within "
            "the prediction horizon (horizon_s, 3 s by default) (CriMe BTN)",
            aggregation="max",
        ),
        Metric(
            CRIME_STN,
            _crime_stn,
            title="Steer threat number (CriMe)",
            unit="ratio",
            text="The lateral acceleration the ego needs to steer clear of a "
            "road user over the most it can steer; above 1 steering alone no "
            "longer avoids it (CriMe STN)",
            aggregation="max",
        ),
        Metric(
            CRIME_TTR_S,
            _crime_ttr_s,
            title="Time to react (CriMe)",
            unit="s",
            text="Seconds the ego can go on as it goes before no evasive "
            "manoeuvre (braking, kick-down, steering) avoids the collision; 0 "
            "when none does even now (CriMe TTR)",
            aggregation="min",
        ),
        Metric(
            CRIME_WTTR_S,
            _crime_wttr_s,
            title="Worst-case time to react (CriMe)",
            unit="s",
            text="Seconds the ego can go on as it goes before no way it can go "
            "is free of collisions to the end of the horizon; 0 when none is "
            "left (CriMe WTTR, by CommonRoad-Reach)",
            aggregation="min",
        ),
        Metric(
            REACH_DRIVABLE_AREA_M2,
            _reach_drivable_area_m2,
            title="Drivable area (CommonRoad-Reach)",
            unit="m^2",
            text="Road the ego can still reach without a collision at the end "
            "of the horizon; 0 when a collision can no longer be avoided "
            "(CommonRoad-Reach)",
            aggregation="min",
        ),
        Metric(
            REACH_DRIVABLE_AREA_SUM_M2,
            _reach_drivable_area_sum_m2,
            title="Drivable area over the horizon (CommonRoad-Reach)",
            unit="m^2",
            text="The ego's drivable area summed over the horizon's steps "
            "(CriMe DA, by CommonRoad-Reach)",
            aggregation="min",
        ),
    ]
}

#: What a run a metric fails is a failure of
#: (:mod:`autoware_carla_scenario.failure`), when a
#: :class:`~autoware_carla_scenario.conditions.MetricCondition` on it is
#: registered without saying.  A metric not here reads more than one thing
#: (off the road *or* a collision) or no failure (a weight), and says nothing.
_FAILURE_CATEGORIES: dict[str, FailureCategory] = {
    COLLISION_ANY: FailureCategory.COLLISION,
    COLLISION_FRONT: FailureCategory.COLLISION,
    COLLISION_REAR: FailureCategory.COLLISION,
    COLLISION_LATERAL: FailureCategory.COLLISION,
    COLLISION_AT_FAULT: FailureCategory.COLLISION,
    OFFROAD: FailureCategory.LANE_KEEPING,
    MIN_DISTANCE_TO_LANE_BOUNDARY_M: FailureCategory.LANE_KEEPING,
    WRONG_LANE: FailureCategory.TRAFFIC_RULE,
    MIN_DISTANCE_TO_OBSTACLE_M: FailureCategory.SAFETY_MARGIN,
    LATERAL_REVERSALS: FailureCategory.STABILITY,
    LATERAL_WOBBLE_M: FailureCategory.STABILITY,
    STEERING_REVERSALS: FailureCategory.STABILITY,
    TURN_INDICATOR_CHANGES: FailureCategory.STABILITY,
    IMPACT_SPEED_KMH: FailureCategory.COLLISION,
    RELATIVE_IMPACT_SPEED_KMH: FailureCategory.COLLISION,
    SPEED_REDUCTION_KMH: FailureCategory.COLLISION,
    CRIME_TTC_S: FailureCategory.SAFETY_MARGIN,
    CRIME_THW_S: FailureCategory.SAFETY_MARGIN,
    CRIME_HW_M: FailureCategory.SAFETY_MARGIN,
    CRIME_TTB_S: FailureCategory.SAFETY_MARGIN,
    CRIME_TTCE_S: FailureCategory.SAFETY_MARGIN,
    CRIME_DCE_M: FailureCategory.SAFETY_MARGIN,
    CRIME_A_LONG_REQ_MPS2: FailureCategory.SAFETY_MARGIN,
    CRIME_A_LAT_REQ_MPS2: FailureCategory.SAFETY_MARGIN,
    CRIME_BTN: FailureCategory.SAFETY_MARGIN,
    CRIME_STN: FailureCategory.SAFETY_MARGIN,
    CRIME_TTR_S: FailureCategory.SAFETY_MARGIN,
    CRIME_WTTR_S: FailureCategory.SAFETY_MARGIN,
    REACH_DRIVABLE_AREA_M2: FailureCategory.SAFETY_MARGIN,
    REACH_DRIVABLE_AREA_SUM_M2: FailureCategory.SAFETY_MARGIN,
}


def is_metric(key: str) -> bool:
    """Whether *key* is a built-in metric's."""
    return key in BUILT_IN_METRICS


def read_metric(key: str, world: "carla.World") -> Optional[float]:
    """The built-in metric *key* in *world*.

    ``None`` when there is nothing to read, the key is not a metric's, or the
    metric raised.  A CommonRoad metric reads nothing here: it is computed
    from a run's recorded frames once the run is over
    (:mod:`autoware_carla_scenario.metric_batch`).
    """
    if key not in BUILT_IN_METRICS:
        return None
    metric = BUILT_IN_METRICS[key]
    try:
        return metric.read(world)
    except Exception:
        return None
