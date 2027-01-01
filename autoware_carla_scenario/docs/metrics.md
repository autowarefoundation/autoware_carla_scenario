# Metrics

A run reads two kinds of quantity off the world, under keys the framework
fixes:

| | Reads | Example | An ODD maps onto it | Watched by |
|---|---|---|---|---|
| **Measure** ([Scenario measures](odd.md#scenario-measures)) | A condition the ego drives in: what the scenario sets up, while it drives | `vehicle_ahead_gap_m` | Yes (`measure:` in a binding file) | Coverage; a sweep draws a scenario's parameters from it |
| **Metric** (this page) | How the ego drove: an outcome, computed once the run is over | `collision_at_fault` | No | `MetricCondition` |

An ODD describes the conditions a system is built to operate in, whatever it
then does there. A metric reads what it did, so it has no place in one: were
an ODD to map onto `offroad`, the ego's own driving would decide whether a
run is inside the domain it is tested in, and an ODD excluding `offroad`
would report a run that left the road as *outside the ODD* rather than as
*failed*. `scenario_measure("offroad")`, `measure: offroad` in a binding file
and `register_measure("offroad", ...)` are all refused.

## The built-in metrics

They are the per-timestep driving-quality metrics of NVIDIA's
[AlpaSim](https://github.com/NVlabs/alpasim) (`src/eval/src/eval/scorers`),
under AlpaSim's own names so results read the same in both, computed from
CARLA's actors and map (`autoware_carla_scenario.metrics`,
`BUILT_IN_METRICS`). An event reads `1` while it holds and `0` while it does
not; the collisions, `offroad` and `wrong_lane` (`Metric.boolean`) are yes/no events, which
the trajectory log writes as `true` and `false` (and the Rerun recording
draws as states); every metric of the ego reads nothing without an ego, and those of the road nothing
without a map (`importance_sampling_weight`, the run's weight, reads it with an ego or without). A metric reads one frame; AlpaSim folds a run's frames into one
value with the aggregation in the last column (`Metric.aggregation`).

| Key | Unit | Reads | AlpaSim folds with |
|---|---|---|---|
| `collision_any` | | The ego's bounding box overlaps another vehicle's or a pedestrian's | max |
| `collision_front` | | ... and the other overlaps the ego's front edge | max |
| `collision_rear` | | ... its rear edge, and not its front | max |
| `collision_lateral` | | ... neither edge: a side swipe | max |
| `collision_at_fault` | | A front or a lateral collision | max |
| `offroad` | | A corner of the ego's box is on no driving lane | max |
| `offroad_or_collision` | | Off the road, or any collision | max |
| `offroad_or_collision_at_fault` | | Off the road, or a collision at fault | max |
| `wrong_lane` | | The ego heads more than 120 degrees away from the driving lane under its centre (and, where junction lanes are under it, from every one of them); nothing off the road | max |
| `min_distance_to_obstacle_m` | m | Box to box, to the nearest other vehicle or pedestrian; `0` touching, nothing when the ego is alone | min |
| `min_distance_to_lane_boundary_m` | m | From the ego's box to the edge of the driving lanes around it (lanes beside its own count while their near edge is within 6 m of its centre; in a junction, the lane under it running closest to its axis and the lanes beside that, [below](#how-the-lanes-are-read-in-a-junction)); `0` off the road; nothing where neither the lane found nor a junction lane under its centre runs within 45 degrees of its axis | min |
| `importance_sampling_weight` | ratio | Not AlpaSim's: the run's importance-sampling weight so far, the product of NADE's `p/q` and `(1-p)/(1-q)` (`AdversarialTrafficAction`); `1` without NADE. Weight a batch of runs by its last value to estimate the naturalistic rate of what they count | last |
| `lateral_reversals` | count | Not AlpaSim's: how many times so far the ego's drift across its lane turned back by 0.1 m or more ([Weaving](#weaving)) | last |
| `lateral_wobble_m` | m | Not AlpaSim's: how far the ego strayed across its lane about its course over the last 4 s, RMS ([Weaving](#weaving)) | max |
| `steering_reversals` | count | Not AlpaSim's: how many times so far the steering applied to the ego turned back by 0.05 of full lock or more ([Weaving](#weaving)) | last |
| `turn_indicator_changes` | count | Not AlpaSim's: how many times so far the ego's turn indicators changed, between off, left, right and hazard ([Weaving](#weaving)) | last |
| `impact_speed_kmh` | km/h | Not AlpaSim's: the ego's speed at its first impact with another road user, Euro NCAP's Vimpact; `0` until it hits one ([Impact](#impact)) | last |
| `relative_impact_speed_kmh` | km/h | Not AlpaSim's: the ego's velocity along its own axis less the road user's along it at that impact, Euro NCAP's Vrel_impact; `0` until it hits one ([Impact](#impact)) | last |
| `speed_reduction_kmh` | km/h | Not AlpaSim's: the ego's highest speed up to its first impact less its speed at it, Euro NCAP's Vreduction; nothing until it hits one ([Impact](#impact)) | last |
| `impact_location_pct` | % | Not AlpaSim's: where the road user hit the ego, Euro NCAP's impact location; nothing until it hits one ([Impact](#impact)) | last |
| `impact_face` | | Not AlpaSim's: the face of the ego hit, `1` front, `2` rear, `3` left, `4` right; nothing until it hits one ([Impact](#impact)) | last |
| `localization_error_m` | m | Not AlpaSim's: how far the ego's stack's localization estimate puts its `base_link` from where it really was at the estimate's stamp, horizontally; nothing without an estimate ([Localization](#localization)) | max |
| `localization_lateral_error_m` | m | Not AlpaSim's: that error across the ego's heading ([Localization](#localization)) | max |
| `localization_longitudinal_error_m` | m | Not AlpaSim's: that error along the ego's heading ([Localization](#localization)) | max |
| `localization_yaw_error_deg` | deg | Not AlpaSim's: how far the estimated heading is from the ego's at the stamp ([Localization](#localization)) | max |
| `localization_age_s` | s | Not AlpaSim's: how old the newest estimate is: the frame's simulated time less its stamp ([Localization](#localization)) | max |
| `progress` | ratio | How far along the route the point of it nearest the ego is, as a fraction of the route's length; needs a route ([Route](#route)) | last |
| `progress_rel` | ratio | The same along the route so far: the route sampled at the run's frames up to this one; needs a timed route ([Route](#route)) | min |
| `dist_to_gt_trajectory` | m | From the ego to the nearest point of the route, whenever the route is there; needs a route ([Route](#route)) | max |
| `dist_to_gt_location` | m | From the ego to where the route has it at the frame's time; needs a timed route ([Route](#route)) | max |
| `gt_dist_traveled_m` | m | The route's length, every frame; needs a route ([Route](#route)) | last |

Where AlpaSim's geometry is not CARLA's, the reading follows CARLA: AlpaSim
asks whether the union of the lane polygons around the ego covers its box,
CARLA whether a point is on a driving lane, so `offroad` asks it of the box's
corners; the lane boundary takes the lanes beside the ego's as parallel strips
as wide as CARLA says they are there, an approximation where a lane widens or
bends.

CARLA's point query (`get_waypoint(point, project_to_road=False,
lane_type=Driving)`) misses a band about 0.2 m wide inside a driving lane,
next to its boundary with the lane beside it (#1997). Where it finds no lane,
the point is projected to the nearest driving lane instead, and is on the road
when it lies within that lane's half width, or the half width of the driving
lane to its left or right, plus 0.1 m, across from the lane's waypoint (within
0.3 m along it; the lane is followed onto the lanes before or after it when
the point is further along) and within 2.5 m of its height. So a lane change
reads on the road throughout, and `min_distance_to_lane_boundary_m` and
`wrong_lane` read the lane in the band too. A point beyond the outer lane's
edge -- on a shoulder, a sidewalk, off the map -- is further out than that,
and stays off. The tolerances cut both ways: a point up to 0.1 m outside the
outer lane's edge, or up to about 0.3 m past the end of a lane that does not
continue (a dead end), reads on the road. What remains is the lanes' own gaps:
a corner further over the end of a road where its lane does not continue, or
between a road's lane and a junction's connecting lane that is narrower there.

In a junction, the connecting lanes overlap each other and the ends of the
roads around it, and the lane CARLA finds under the ego may be another
approach's, at any angle to its own. So where it heads more than 120 degrees
away from that lane, `wrong_lane` also looks at every driving lane in a
junction whose centre line passes within 1 m of the ego's centre (and within
the lane's half width plus 0.1 m), and reads `1` only when it heads more than
120 degrees away from all of them. This runs wherever the ego is, so it also
covers the end of a road that a junction's lanes reach over; on a road away
from any junction lane, the lane found is the only one asked. The junction
lanes are sampled every metre, once per world: in a run, once; in a replay
(`evaluate_metrics`), once per call.

The price is a blind spot: the ego driving the wrong way along a junction's
connecting lane reads `0` wherever another junction lane heading the ego's way
passes within that metre of its centre -- where an opposing connector
overlaps its own. Replaying the ego backwards along every connecting lane of
the fixture map (430 lanes, every 0.5 m), 13.3% of the frames read `0`;
driven the right way along their centre lines, 2 frames of one lane read `1`.

### How the lanes are read in a junction

Like `wrong_lane`, `min_distance_to_lane_boundary_m` reads the lane CARLA
finds under the ego's centre, which in a junction may be a connector crossing
the ego's path: measured across it, the ego's 4.8 m length counts as width,
and the ego on the centre line of its own lane reads `0`, the off-road value
(#2804). So where the lane CARLA finds under the ego's centre is a junction's,
or its centre line turns more than 45 degrees from the ego's axis (either way
along it), the ego is measured against the junction lane under its centre
(within the lane's half width plus 0.1 m of its centre line) whose line runs
closest to its axis, and the lanes beside it -- when that runs within 45
degrees of the ego's axis and the lane found does not, or runs 15 degrees
closer to it than the lane found. Where the lane found turns more than 45
degrees from the ego's axis and no junction lane under its centre runs within
45 degrees of it either, it reads nothing, as the [weaving](#weaving) does: the
ego follows no lane there. The one exception is a road's lane found with no
junction lane under the ego's centre at all, which is measured as before.

Only the lanes CARLA links beside the junction lane count: a junction's
connecting lanes are mostly roads of one lane each, so the connector running
next to the ego's -- one fanning out of the same lane, say -- is not counted,
and the ego over the edge of its own lane into it reads `0`, where measuring
across the wider lane found could read more.

Driving the ego along the centre lines of every junction lane of the fixture
map (every metre, 15,223 frames on the road), 3 frames read `0` (62 before)
and 220 under 0.2 m (279 before), 172 of them on lanes under 2.4 m wide, as
narrow as the 2 m wide ego allows; along the roads' centre lines nothing
changed. Off a lane's centre line or turned from it, at a junction's mouth,
the ego can read nothing where it read `0` before: where the lane found turns
more than 45 degrees from its axis and no junction lane under it runs within
45 degrees.

A road user whose box reads no extent (a box of no area: a point or a
segment) holds only the points on it: it meets the ego when it is on or
inside the ego's box, and is measured to as a point, not as covering
everything around it.

Boxes are those of vehicles (`vehicle.*`) and pedestrians (`walker.*`); props
are not road users. `collision_*` reads the boxes, not CARLA's collision
sensor (`CollisionCondition`): it sees a collision as AlpaSim does, and tells
the front from the rear.

A road user whose `x` or `y` is NaN or infinite cannot be placed, so it is
left out of the scene (with a warning the first time for each actor), as the
CommonRoad metrics leave it out: it is in no collision and is no obstacle.
One placed but whose box cannot be read (turned NaN degrees, say), or any
road user seen from an ego whose own position or heading is not finite, reads
as touching the ego: a collision, and `min_distance_to_obstacle_m` of `0`.
A reading that is broken where the road user is known to be fails the run
loudly rather than passing it as clear.

The boxes are compared on the ground, as AlpaSim's are, on the ego's level of
road. A road user whose box is more than 1 m above or below the ego's (each
box from its centre's height, the actor's origin plus the box's offset, less
and plus its half height) is on a bridge over the ego or in an underpass
beneath it: it is in no collision with the ego, and
`min_distance_to_obstacle_m` measures to it across the height between the
boxes too -- a car on a bridge 8 m over the ego, their boxes 1.6 m tall, is
6.4 m from it, not `0`. The CommonRoad metrics leave it out. The metre lets a
road user just up or down a slope from the ego, whose box is level here,
still meet it. The lanes -- `offroad`, `wrong_lane`,
`min_distance_to_lane_boundary_m` and the [weaving](#weaving) drift -- are
asked for at the height of the ego, as `OffRoadFractionCondition` asks at the
entity's, so that where roads cross at different heights the lane is the one
the ego drives on, not the road under or over it.

### Weaving

Three metrics read how the ego weaves from side to side, and a fourth how
often its turn indicators changed. Unlike the others they read the run so far,
not one frame: the replay of the run's recorded frames
([How metrics are computed](#how-metrics-are-computed)) hands the ego's motion
to `autoware_carla_scenario.metrics` every frame, in order
(`track_ego_motion`), and they read what it has gathered. The live run does
none of this work: it tracks only how far the ego has got (`ego_progress()`,
which tells a run out of time apart), which the replay leaves as it is.

The ego's drift is how far it has moved across its lanes since the run began:
its velocity across the lane under its centre, summed over time. The lane's
heading is taken anew every frame, so following a bend is not a drift, and
moving to the next lane is a drift of a lane's width with no jump at the lane
line. Off the driving lanes the drift holds until the ego is back on one, and
in a frame whose velocity is not finite it holds for that frame: one broken
reading does not stop the weaving metrics for the rest of the run.

- `lateral_reversals` counts the times the drift turned back by 0.1 m or
  more: it went right, then came back left by 0.1 m or more. This is the
  reversal count of driver-workload studies (Markkula and Engström, 2006). A
  lane change is one drift, however long, and adds nothing; a weave adds two a
  cycle. Under 0.1 m it is the noise of holding a lane.
- `lateral_wobble_m` is how far the drift strayed about its course over the
  last 4 s: the RMS about the straight line that fits it best there. A weave of
  0.25 Hz or faster turns back within the window and reads nearly in full
(about 92% at 0.5 Hz); a lane
  change, slower, is mostly the course, and adds about a tenth of the lane's
  width while it lasts. It reads nothing before the third frame.
- In a junction, whose lanes overlap, the drift holds, as it does off the
  driving lanes; a lane the other way is crossed the ego's way.
- `steering_reversals` counts the times the steering applied to the ego
  (`get_control().steer`, `1` the vehicle's full lock) turned back by 0.05
  or more, about 3.5 degrees at the wheels of a car that locks at 70. It sees
  the controller's weaving before the vehicle shows it. Closed loop, a driver
  policy's controller moves its steer by a few hundredths while it holds a
  lane or a bend, which the gap leaves out; sawing through a turn is a tenth
  or more.

`turn_indicator_changes` counts the changes of the indicators the ego shows
(its CARLA light state: off, left, right, hazard), from the first frame on: a
turn signalled and cancelled is two. It is counted apart from the steering, so
an indicator that flickers through a turn and a steering that saws there each
read on their own count. A vehicle's light state holds while an indicator is
commanded, so its blinking is not a change.

The counts are of the run so far, so a longer run reads more: compare runs of
one scenario, or fail on a count, not on a rate:

```python
self.register_fail_condition(
    MetricCondition(LATERAL_REVERSALS, ComparisonRule.GREATER_THAN, 6, label="weaving")
)
self.register_fail_condition(
    MetricCondition(LATERAL_WOBBLE_M, ComparisonRule.GREATER_THAN, 0.5, label="weaving")
)
```

### Impact

Five metrics score the ego's first impact with another road user the way
Euro NCAP's AEB protocols score a test, and tell a scenario author whether a
run hit where it was meant to. The impact is the first frame the ego's box
meets another vehicle's or pedestrian's on its level of road, as
`collision_any` reads it; when several meet it then, the one on its front
before one on its rear before one on a side, the nearest of those. That
frame comes after the impact: CARLA's physics has already exchanged its
momentum, and a car run into at 20 km/h reads 7.5 km/h there, the target
pushed on at 9 km/h. Euro NCAP's measurements are those of the instant the
two first touch, so the impact is measured from the frame *before* it: that
frame's speeds, and its boxes moved on along their velocities to the
instant they first touch, no later than the impact frame
(`autoware_carla_scenario.impact`, `first_contact`, `contact_window_s`).
What it measures holds from the impact to the end of the run. Like the
weaving, they read the run so far, which only the replay of the recorded frames gathers:
`read_metric` reads nothing of them off a live world.

- `impact_speed_kmh` -- *Vimpact*: the ego's speed on the ground at the
  impact. `0` until it hits someone, and to the end of a run in which it
  never does.
- `relative_impact_speed_kmh` -- *Vrel_impact*: the ego's velocity along its
  own axis (ISO 8855 `x`) less the road user's velocity along that axis.
  Positive as the ego closes on a road user ahead: into a car going its way
  at 20 km/h at 50 km/h is 30 km/h, into one coming the other way at 20 km/h
  70 km/h, and a pedestrian crossing adds nothing. Negative when a road user
  runs into the ego's rear faster than the ego goes. `0` until an impact.
- `speed_reduction_kmh` -- *Vreduction*: the ego's highest speed from the
  start of the run up to the frame before the impact, less its speed at the
  impact. Euro NCAP
  subtracts the impact speed from the test speed, which the ego reaches
  before the AEB brakes; the highest speed before the impact is that, for an
  ego spawned at its test speed and for one that accelerated up to it from
  a standstill alike (its first second, or its configured initial speed,
  would read `0` for the latter). Nothing until the impact: an ego that
  avoided the target reduced its speed in full, and a run judged on
  `speed_reduction_kmh < 20` is not NG on it.
- `impact_location_pct` -- the impact location. On the front or the rear,
  across the ego's width: `0` at its right edge (the nearside, driving on the
  right: Euro NCAP's 0 % for the passenger side), `50` its centre line,
  `100` its left edge. On a side, along its length: `0` at its rear, `100`
  at its front. Nothing until an impact.
- `impact_face` -- the face of the ego hit, as a code
  (`IMPACT_FACE_FRONT` and so on in `autoware_carla_scenario.metrics`): `1`
  front, `2` rear, `3` left, `4` right; the front is the lowest, so
  `greater_than 1` reads "anywhere but the front". A road user that meets the front edge
  hits the front, though it meets a side too (a corner), as `collision_front`
  reads it; one over neither the front nor the rear edge hits the side it is
  on. Nothing until an impact.

The point of contact is where the boxes meet when they first touch: the
middle of the stretch of the face hit that lies inside the other road user's
box, the boxes pushed 5 cm into each other along their relative motion past
first touch (a bumper's crush, `CONTACT_DEPTH_M`), so that a car square
ahead but turned a fraction of a degree reads the whole overlap, not the one
corner that touches first. The push stops where the other box would have
passed wholly through the face it came in by (or, first touched by a corner
of the ego, where it would be on none of its faces): a box shallower than
5 cm is read as it passes through, and one of no extent (a point or a
segment) at first touch. Such a box is read at the middle of the stretch of
the face it swept from first touch on, so that a thin box square on a face
reads the middle of it while it is turned less than the crush across it.
Where the impact can only be measured in the frame it is seen in (no frame
before it, or one whose motion does not bring the boxes together), a road
user wholly inside the ego's box hits the face nearest it, at the point of
that face nearest it. For a pedestrian it is where it stands across the
bumper when hit, not where the impact has thrown it by the next frame; for a
car hit with half its width, the middle of the overlap (25 % or 75 %). It is
the middle of the overlap, not Euro NCAP's reference point of a car target
(its rear centre in a rear-end test): the two agree for full overlap and for
a pedestrian, and a car square ahead at Euro NCAP's 0 % (its rear centre on
the ego's right edge) reads 22.5 % here, 1.8 m wide on a 2 m ego.

When the motion of the frame before does not bring the boxes together by
the impact frame (a road user that turned or sped up into the ego: the
straight line it was on may only meet the ego seconds later, somewhere
else), the speeds are still that
frame's and the location the impact frame's; an impact in the first frame
recorded, or with a road user not in the frame before (just spawned), is
measured in the impact frame as it is.

The velocities are what CARLA reports, checked against how far each road
user moved from the frame before that one (`moving_velocity` in
`autoware_carla_scenario.impact`). CARLA reports `0` for an actor it does
not move by its physics: a walker on its controller (the trajectory log and
the recorded frames measure a walker's velocity from its poses already), and
a walker or a vehicle put where its trajectory says each tick
(`set_transform`, the routing card's `position` mode) -- a Euro NCAP target
walking away at 5 km/h would otherwise read standing, and an impact at
69 km/h read 69 km/h relative instead of 64 km/h. Where the reported velocity is off the
poses' (their difference over the time between the frames) by more than
0.5 m/s *and* by more than half the poses' speed, the poses' is taken;
otherwise the reported one is kept. Not always the poses': an actor its
physics drives reports its velocity at the frame, which the poses only
average over the frame before -- behind by half a frame's change of speed,
0.25 m/s braking at 1 g at 20 Hz -- and no such lag comes near the margin,
while a misreading of a moving actor is off by its whole speed. Poses more
than a second apart, or a move faster than 100 m/s (a teleport, not a
drive), say nothing, and the reported velocity stands.

A run judged on its impact, as a [logical scenario](logical_scenarios.md)
document says it:

```yaml
assertions:
  fail:
    # The relative impact speed must not exceed 10 km/h.
    - type: metric
      params:
        metric: relative_impact_speed_kmh
        rule: greater_than
        value: 10.0
    # If it hits, it must hit the front (code 1, the lowest) ...
    - type: metric
      params: {metric: impact_face, rule: greater_than, value: 1}
    # ... within the middle half of the bumper (the target's 50 % line).
    - type: metric
      params: {metric: impact_location_pct, rule: less_than, value: 25.0}
    - type: metric
      params: {metric: impact_location_pct, rule: greater_than, value: 75.0}
```

or in Python:

```python
from autoware_carla_scenario import ComparisonRule, MetricCondition
from autoware_carla_scenario.metrics import RELATIVE_IMPACT_SPEED_KMH

self.register_fail_condition(
    MetricCondition(
        RELATIVE_IMPACT_SPEED_KMH, ComparisonRule.GREATER_THAN, 10.0, label="impact"
    )
)
```

A run failed on `impact_speed_kmh`, `relative_impact_speed_kmh` or
`speed_reduction_kmh` is a `collision` failure; one on where the ego was hit
says no category (register the condition with its `category`).

The metrics read the first impact with *any* road user. The
`CollisionCondition` (the `collision` card) measures the collision it latches
-- with the entity or the class of object it names, or with anything --
the same way, from CARLA's collision sensor: each tick it keeps the ego's
box, heading and velocity and those of the actors near it it may collide
with, and measures the collision the sensor reports from the last tick
before the event's frame (the sensor's listener, on CARLA's own thread, only
queues the event), the velocities checked against each actor's motion since
the tick kept before it, as the metrics check them. Its details in the run's result carry it: `ego_speed_mps`, `ego_speed_kmh`, `other_speed_mps`,
`other_speed_kmh`, `relative_speed_mps`, `relative_speed_kmh`,
`relative_speed_magnitude_mps`, `relative_speed_magnitude_kmh` (the
magnitude of the ego's velocity less the other's, below), `impact_face` (`front`, `rear`, `left`, `right`), `impact_location_pct`,
`impact_lateral_pct` and `impact_longitudinal_pct` (the contact point
across the width and along the length, both ways). The sensor reports the
vehicles' meshes, not their boxes, so the boxes may already meet in the tick
before (they are then swept back to first touch, as far as a tick) or not
meet along their motion by the tick the contact is reported in: the
contact is then measured in the tick kept before the reported one, as it
is, the point of the ego's outline nearest the other box when they are
apart. The
sensor is attached, and a tick kept, just before the runner releases the
vehicles' brakes, so a contact in the three ticks before the first check
(the two brake-release ticks at 20 Hz and the first loop tick) is heard. That
tick has every vehicle held still, before any initial speed: a contact on
the brake-release ticks is measured from it (at no speed, as the vehicles
had), one on the first loop tick from the actors as they are, and the tick
is let go once the first loop tick is kept, so no later contact is measured
from it. A contact that begins on a brake-release tick and goes on into
the first loop tick is reported with the speeds of its first contact, the
held ones, at rest, unless `min_relative_speed_kmh` ignores that at-rest
contact: the loop-tick event is then measured from the actors as they are.
The actors near the ego are listed again every second, and on the tick
an actor appears in the world's snapshot that was not in it at the last
listing, so an actor spawned during the run is kept from the first tick
it is in. An event with no other tick kept before it (an actor spawned the
tick before) is measured from the actors as they are too. A
collision with map geometry has the speeds (the other's `0`) and no face or
location. Its `min_relative_speed_kmh` ignores an impact whose relative
velocity's magnitude (`relative_speed_magnitude_kmh`) is below that, without
consuming the latch, so a document can fail only on an impact faster than a
threshold. That magnitude is never smaller than the longitudinal
`relative_speed_kmh`, so a side impact is judged by its full speed: a car
standing still and hit on its side at 50 km/h counts at 50 km/h, though its
`relative_speed_kmh` is `0`:

```yaml
assertions:
  fail:
    - type: collision
      params: {target: target, min_relative_speed_kmh: 10.0}
```

A collision that cannot be measured (no ego on the event, an actor no
longer readable) counts whatever the threshold.

### Localization

Five metrics read how well the stack driving the ego knows where it is: its
localization estimate against the CARLA ground truth. An Autoware ego
(`AutowareEgoEntity`, and any `BridgedEgoEntity`) gets the estimate over the
bridge: the `scenario_bridge` node forwards `/localization/kinematic_state`
with `ReportLocalization` ([Autoware](autoware.md)), the entity converts the
newest one from Autoware's `map` frame into CARLA's every tick
(`autoware_carla_scenario.ego_localization`), and the run's frames record it
with CARLA's own simulated time, the clock Autoware's stamps are on. An ego
whose stack reports no estimate -- any other ego, or a node whose
`localization_topic` is empty -- reads nothing in these metrics.

Each estimate is compared with where the ego really was **at the estimate's
stamp**, not in the frame that holds it: the ego's recorded positions are
interpolated at the stamp (the heading the short way round), so a stack
whose estimate arrives a tick late is not charged the 0.5 m the ego drove
meanwhile at 36 km/h. How late it is reads apart, as `localization_age_s`. A
stamp more than 25 ms outside the frames recorded has no ground truth, and
the errors read nothing there. An estimate whose position or heading is NaN
or infinite -- a localization that diverged -- is broken, not missing: all
four errors read `inf` for it (written as `null` in the run's results and its
trajectory log), so a condition such as `localization_error_m > 1.0` is NG
there and fails the run loudly rather than passing it as clear.

The comparison is at `base_link`, where the stack localizes, and horizontal:
the ground truth is the ego actor's origin moved along its heading by the
`base_link` offset the bridge hands the stack (`autoware.base_link_offset_m`,
by default the rear axle), so a heading error is not also counted as a
position error. Heights are not compared: the actor's origin is not at the
height of the road, where Autoware puts `base_link`.

- `localization_error_m` is the distance between the two, and
  `localization_lateral_error_m` and `localization_longitudinal_error_m` its
  parts across and along the ego's true heading, unsigned.
- `localization_yaw_error_deg` is the heading error, unsigned, in degrees.
- `localization_age_s` is how old the newest estimate is in the frame. It
  grows by a tick a tick when the stack's localization stops publishing,
  while the errors keep reading that last estimate against the ego at its
  stamp.

Like the weight, they are read off the recorded frames when the run is over:
`read_metric` reads nothing of them off a live world. They have no failure
category of their own: a condition on them says `other` unless it is given
one.

```python
from autoware_carla_scenario import ComparisonRule, MetricCondition
from autoware_carla_scenario.metrics import (
    LOCALIZATION_AGE_S,
    LOCALIZATION_LATERAL_ERROR_M,
)

self.register_fail_condition(
    MetricCondition(
        LOCALIZATION_LATERAL_ERROR_M,
        ComparisonRule.GREATER_THAN,
        0.3,
        max_ng_seconds=0.5,
        label="localization off by more than 0.3 m across the lane",
    )
)
self.register_fail_condition(
    MetricCondition(
        LOCALIZATION_AGE_S,
        ComparisonRule.GREATER_THAN,
        0.5,
        label="localization stalled",
    )
)
```

### Route

Five metrics read how the ego kept to the route it was expected to drive:
AlpaSim's ground-truth metrics (`GroundTruthScorer`,
`src/eval/src/eval/scorers/ground_truth.py`), under its names. AlpaSim reads
the route off the ego's logged drive; a CARLA scenario has none, so it gives
the route itself, as a `ReferenceRoute` handed to the condition that judges a
route metric (`autoware_carla_scenario.reference_route`):

- `points`: the route's points in order, CARLA world `(x, y)` in metres, at
  least two and the route longer than zero;
- `times_s` (optional): when the ego is expected at each point, in the run's
  simulated seconds (the clock of its frames, `0` as the scenario starts),
  strictly increasing. `progress_rel` and `dist_to_gt_location` need it; a
  condition on either refuses a route without it. Before the first time and
  after the last, the route holds the ego at its first or last point.

A condition on a route metric refuses to be built without a route, and a
condition on any other metric with one. The conditions of one scenario judge
the ego against one route: `register_fail_condition` refuses a route metric
whose route is not equal to the one registered before it
(`BaseScenario.reference_route()` returns it).

A route can be given in Autoware's `map` frame instead, as a `MapRoute`, which
the runner places on the run's map once the run is over, while the map is
still loaded -- a route that cannot be placed (a lanelet the map does not
have, or one that does not start within 8 m of where the lanelet before it
ends) fails the run with `MetricEvaluationError` (a run that had passed so far; one that had
already failed stays failed, its metric conditions not judged -- [How metrics
are computed](#how-metrics-are-computed)):

- `MapRoute(points=...)`: `map`-frame `(x, y)` points (the frame `MapPose` is
  in), at least two and not all one point. Not timed.
- `MapRoute(lanelet_ids=..., speed_kmh=..., start_s=..., lateral_offset_m=...)`:
  along the centrelines of a route of lanelets, in the order they are driven,
  each starting within 8 m of where the one before it ends (a lane beside
  more than 8 m long that starts back where the previous one started does
  not; such a route is
  refused as one that cannot be placed),
  `lateral_offset_m` to their left; timed when `speed_kmh` is above `0`, the
  ego expected at the first lanelet's start `start_s` seconds into the run and
  driving on at that speed.

A `MapRoute` that is no route -- one point, points all at one place, a point,
speed, start or offset that is not a number (`True` is not 1) -- is refused
when it is built, at setup, not once the run is over.

The scenario editor's Metric card takes its route in the same two ways
(`Route`: None, Vertices or Lanelets, then `Route vertices`, or `Route
lanelets` with `Route speed`, `Route start` and `Route lateral offset`), and
its validator refuses what the runtime would: a route metric without a route,
route vertices that are all one point, a route on another metric, `progress_rel` or `dist_to_gt_location` without a
timed route (lanelets with a speed), and route metrics on two cards whose
routes differ.

The ego is measured at the centre of its box on the ground -- AlpaSim's
centroid of the ego's polygon -- in every frame with an ego, on the ground
plane (heights are not compared). Each reading is AlpaSim's:

- `progress` is how far along the whole route the point of it nearest the
  ego is, as a fraction of the route's length, `[0, 1]`. It is a fresh
  projection every frame, not held at its best: an ego that backs up reads
  it falling, and one on a route that doubles back on itself can read it
  jump to the nearer leg.
- `progress_rel` is the same on the route *so far*: the route sampled at the
  times of the frames with an ego up to this one. `1` is where the route has
  the ego now or ahead of it; it reads nothing while the route so far has no
  length (the route's ego has not moved yet).
- `dist_to_gt_trajectory` is the distance from the ego to the nearest point
  of the whole route (to a segment, not only its points), whenever the route
  is there: it reads how far the ego left the path, not whether it was late.
- `dist_to_gt_location` is the distance from the ego to where the route has
  it at the frame's time: it counts lagging or leading too.
- `gt_dist_traveled_m` is the route's length, the same in every frame.

Like AlpaSim, which measures from its third step, the ego's first two frames
are not measured but given: `0` for the distances, `1` for `progress_rel`, and
`progress` rising evenly from `0` to its third frame's. A condition with
`max_ng_seconds=0` therefore cannot fail in those first two frames (0.1 s at
20 Hz).

Like the localization metrics, they are read off the recorded frames when the
run is over: `read_metric` reads nothing of them off a live world. They have
no failure category of their own: a condition on them says `other` unless it
is given one.

```python
from autoware_carla_scenario import (
    ComparisonRule,
    MapRoute,
    MetricCondition,
    ReferenceRoute,
)
from autoware_carla_scenario.metrics import (
    DIST_TO_GT_LOCATION,
    DIST_TO_GT_TRAJECTORY,
    PROGRESS,
)

route = ReferenceRoute(
    [(0.0, 0.0), (50.0, 0.0), (80.0, 30.0)],
    times_s=[0.0, 5.0, 9.0],
)
# Or along lanelet 242 and on through the junction along 460, which starts
# where it ends, at 30 km/h, placed on the map after the run:
# route = MapRoute(lanelet_ids=(242, 460), speed_kmh=30.0)
self.register_fail_condition(
    MetricCondition(
        DIST_TO_GT_TRAJECTORY,
        ComparisonRule.GREATER_THAN,
        1.5,
        max_ng_seconds=0.5,
        reference=route,
        label="left the route by more than 1.5 m",
    )
)
self.register_fail_condition(
    MetricCondition(
        DIST_TO_GT_LOCATION,
        ComparisonRule.GREATER_THAN,
        10.0,
        reference=route,
        label="more than 10 m off the route's schedule",
    )
)
```

A route metric that should hold *at the end* -- the ego reached 90 % of the
route -- is no fail condition on a frame: `progress` folds with `last`, and
a condition fails a run on any NG frame. Read it from the run's trajectory log
(its `metric` records) instead.

### CommonRoad metrics

Fourteen more read how critical the frame is, with TU Munich's
[CommonRoad](https://commonroad.in.tum.de/) tools:
[CriMe](https://github.com/CommonRoad/CommonRoad-CriMe)'s criticality
measures and [CommonRoad-Reach](https://pypi.org/project/commonroad-reach/)'s
reachable set (`COMMONROAD_METRICS`). Each is read on the ego against the road
users around it, every one going on as it goes -- its velocity and
acceleration held, a braking one stopping -- over a 3 s horizon; the CriMe
measures against other road users are the most critical over them, as CriMe
folds them. CommonRoad's scenario is planar, so the road users on another
level of road than the ego's -- more than 1 m above or below its box, and
higher or lower than a 10 % grade climbs over the distance between them, so a
lead on the same road up a slope stays in -- are left out of it, as they are
of the collisions. A road user whose `x` or `y` is NaN or
infinite cannot be placed, so it is left out as well (with a warning the first
time for each actor) and the frame is read against the others. Its height is
not sent: one whose `z` is NaN reads as on the ego's level and is sent, one
whose `z` is infinite is hidden or on another level. A road user placed within
`radius_m` whose heading, velocity, acceleration, yaw rate or box is NaN or
infinite, or an ego whose sent readings are not finite, fails the frame's
measures instead: leaving it out would understate how critical the frame is.
So does a road user, or an ego, whose position, velocity, acceleration or box
is finite but beyond any physical reading (past 1e8 m, 1e4 m/s, 1e6 m/s^2 or a
box 1e4 m long or wide;
the worker refuses it rather than let CommonRoad-Reach abort on it,
`commonroad_metrics/README.md`).
An acceleration or a yaw rate that cannot be read at all is zero, and a box of
`-inf` is clamped to 0.1 m as any degenerate box is, so neither fails the
frame; the box's height (`extent.z`) is not sent.

| Key | Unit | Reads | Folds with |
|---|---|---|---|
| `crime_ttc_s` | s | Until the ego hits a road user ahead in its lane, both holding their acceleration until they stop (CriMe TTC); `inf` when they never meet, however far off | min |
| `crime_thw_s` | s | Until the ego reaches where the road user ahead is now (CriMe THW) | min |
| `crime_hw_m` | m | From the ego's front to the rear of the road user ahead, along the lane (CriMe HW) | min |
| `crime_ttb_s` | s | Left before the ego must brake at full to avoid a collision (CriMe TTB); `inf` when it hits no one within the horizon, `0` when braking at full no longer avoids it even now. Predicted in a straight line, like WTTR (see the straight-line predictions below) | min |
| `crime_ttce_s` | s | Until the ego and a road user come closest (CriMe TTCE) | min |
| `crime_dce_m` | m | Between the ego and a road user when they come closest; `0` when they would collide (CriMe DCE) | min |
| `crime_a_long_req_mps2` | m/s^2 | The longitudinal acceleration the ego needs not to hit the road user ahead, negative to brake: the least deceleration that avoids it, counting a contact within the prediction horizon (`horizon_s`, 3 s) after the ego has stopped (CriMe ALongReq); `-inf` when braking alone cannot avoid a contact within it | min |
| `crime_a_lat_req_mps2` | m/s^2 | The lateral acceleration the ego needs to steer clear of the road user ahead in its lane by TTC, on the nearer side, from the road user's offset from the ego and their lateral velocities and its lateral acceleration, across the lane (CriMe ALatReq, Jansson 2005, Sec. 5.3.8, with CriMe's ego-to-ego distance corrected); a magnitude, never negative: `0` when the ego's path already ends clear of it (one drifting out of the way). A car stopped 30 m ahead of an ego at 10 m/s reads 0.55 centred, 0.18 1.2 m to either side | max |
| `crime_btn` | ratio | The deceleration the ego needs not to hit the road user ahead over the most it can brake (11.5 m/s^2); above `1` braking alone no longer avoids it, `inf` when no braking avoids a contact within the prediction horizon (`horizon_s`, 3 s) (CriMe BTN) | max |
| `crime_stn` | ratio | The lateral acceleration the ego needs to steer clear of a road user over the most it can steer (8 m/s^2); above `1` steering alone no longer avoids it (CriMe STN) | max |
| `crime_ttr_s` | s | How long the ego can go on as it goes before no evasive manoeuvre -- braking, kick-down, steering left or right, each simulated -- avoids the collision (CriMe TTR); at or under WTTR; `inf` when it hits no one within the horizon, `0` when none does even now. Predicted in a straight line, like WTTR (see the straight-line predictions below). Evaluated every 0.5 s by default | min |
| `crime_wttr_s` | s | How long the ego can go on as it goes before no way it can go is free of collisions to the end of the horizon, by CommonRoad-Reach's reachable set (CriMe WTTR); `inf` when it hits no one, `0` when no way is left even now. Every road user is predicted in a straight line along its velocity, so on a bend it can read `inf` with a lead closing fast (see the straight-line predictions below) | min |
| `reach_drivable_area_m2` | m^2 | The road the ego can still reach without a collision at the end of the horizon (CommonRoad-Reach); `0` when every way it can go meets a road user: a collision it can no longer avoid | min |
| `reach_drivable_area_sum_m2` | m^2 | The same, summed over the horizon's steps (CriMe's DA) | min |

A measure of the road user ahead in the ego's lane -- TTC, THW, HW,
ALongReq, BTN, and ALatReq and STN, which take TTC -- reads nothing when no
other road user is within `radius_m` of the ego. With road users within it
but none ahead in the ego's lane (beside it, behind it, in another lane),
CriMe reads that none is: TTC, THW and HW `inf`, ALongReq, ALatReq, BTN and
STN `0`. The same frame with no one ahead thus reads nothing alone on the
road and `inf` or `0` with a car in the next lane. TTCE and DCE read the
closest road user within `radius_m`, in the ego's lane or not. TTB, TTR, WTTR
and the drivable area read the ego's own way on: TTB and TTR `inf` when its
predicted path hits no road user within the horizon, its last step
included, as for WTTR (CriMe's TTC\*, without
the road's boundary, which CriMe counts as an obstacle: the straight
prediction leaves the lane on any bend), whoever is around. Every measure
reads nothing while the ego is on no lanelet. A run failed on a CommonRoad metric is a `safety_margin`
failure. They are watched like any other metric:

```python
from autoware_carla_scenario import ComparisonRule, MetricCondition
from autoware_carla_scenario.metrics import CRIME_TTC_S, REACH_DRIVABLE_AREA_M2

self.register_fail_condition(
    MetricCondition(CRIME_TTC_S, ComparisonRule.LESS_THAN, 1.5, label="TTC under 1.5 s")
)
self.register_fail_condition(
    MetricCondition(
        REACH_DRIVABLE_AREA_M2,
        ComparisonRule.LESS_THAN_OR_EQUAL,
        0.0,
        label="no way out",
    )
)
```

CommonRoad's packages cannot share the framework's environment: commonroad-io
pins protobuf 3.20, where the framework's gRPC code needs 4 or later, and
CommonRoad-Reach builds for CPython 3.10 and 3.11 only. They run in worker
processes of their own, the `commonroad_metrics` project at the root of the
repository (`commonroad_metrics/README.md`), spoken to in JSON lines, on the
frames a run recorded every 0.1 s of simulated time
([How metrics are computed](#how-metrics-are-computed)), the frames shared
among several workers at once (four, or fewer on a machine with fewer cores).
The workers read the world's map as CommonRoad: roadgen (>= 0.42.0, the `map`
extra) converts the world's OpenDRIVE once per machine, cached under
`~/.cache/autoware_carla_scenario/commonroad`, and stay up for the next run on
the map -- the same OpenDRIVE, not just the same name: a map overwritten under
its name (`load_map_by_overwriting_xodr`) gets workers of its own (#2774).
roadgen validates the map before it writes it and has no option to
skip that: a map it refuses fails the run with "roadgen could not convert ...
to CommonRoad". The converter chains connecting roads inside a junction and
lists each under the road before the junction, as CARLA's parser needs (it
refuses a connecting road as a junction's incoming road), and roadgen refuses
such a connection, whose lanes are as far as 66 m apart: before roadgen reads
a map, each is given the connecting road before it as its incoming road (a
lane link whose lane continues no lane of that road is dropped), and
a link between two connecting roads that only one of them makes is left to
the connection. With that, roadgen accepts the nishishinjuku fixture map
(`data/nishishinjuku_carla.xodr`, converted with autoware_lanelet2_to_opendrive
v2.63.3, which closed the centimetre gaps where its roads met; #2065). A worker evaluates each frame moved to the ego and turned so the lane
under it runs along +x: CriMe projects speeds onto a lane with the cosine of
the lane's own heading, which is the speed along the lane only there. CriMe
0.4 stores a lane's headings in [0, 2pi) and interpolates between them as
plain numbers, so on a bend, where the headings either side of the ego
straddle 0, it read a heading as much as 2pi off -- TTC `inf` and ALongReq
`0` with a lead closing fast; the worker interpolates them unwrapped, for
every CriMe measure that reads a lane's heading. When the ego drives
against the lane under it (overtaking through the oncoming lane, or the wrong
way), CriMe's "ahead" along that lane is behind the ego, and a car coming at it
head-on read TTC `inf` and ALongReq `0`; the worker reverses the frame's
lanelets then, so the lane runs the ego's way and the frame reads as it would
in a lane running the ego's way. CriMe
0.4 also drops the sign of the other road user's velocity and acceleration
along the lane, reading a braking lead as speeding up and a car coming the
other way in the ego's lane as going its way; the worker reads TTC and
ALongReq -- and so BTN, and ALatReq and STN, which take TTC -- with their
sign, the ego's velocity too. A road user braking to a stop then stops and
stays there, as the worker predicts every road user, rather than reversing as
CriMe's constant acceleration would carry it on: TTC is when the ego reaches
it, each holding its acceleration until it stops, so a car creeping to a halt
ahead of a stopped ego is no conflict. ALongReq is the least constant
deceleration that keeps the ego off the road user ahead in that model. It is
CriMe's (the deceleration that matches the other's speed as the ego reaches
it) where the gap closes on a road user going the ego's way that does not stop
first; it departs from CriMe for an opening gap, which needs `0` (CriMe reads
the relative velocity squared over twice the gap) or, for a lead braking to a
stop, the deceleration that stops the ego behind where it stops; and for a car
coming the other way, the ego must stop far enough back that the car, going
on as it goes until it stops, does not reach it within the horizon after the
ego has stopped: with the ego at 10 m/s and a car 40 m ahead coming at 10 m/s,
ALongReq is -15 m/s^2 (stopped 3.3 m on after 0.67 s, the car 3 s further
off). A contact counts while the ego is moving and within the prediction
horizon (`horizon_s`) after it has stopped: a pedestrian crossing the lane a
little towards the ego, or a car rolling back, that would reach a standing ego
only after the horizon needs no more than the ego stopping short of it. When
no braking avoids a contact within the horizon -- a car coming at the ego
that does not stop in time -- ALongReq is `-inf` and BTN `inf`. TTC has no
horizon, as CriMe's: it is when they would meet, however far off. A road user
behind the ego gives no ALongReq. CriMe reads a road user whose box overlaps
the ego's -- a negative bumper-to-bumper headway, a collision -- as one behind
(HW, THW and TTC `inf`, ALongReq and BTN `0`); the worker reads one
overlapping it with its centre ahead of the ego's, or level with it, as
touching: HW and THW `0` and, while the ego closes on it, TTC `0`, ALongReq
`-inf`, BTN `inf`, and ALatReq and STN `inf`, so a condition such as
`crime_ttc_s < 1` holds on the frames of a collision. One whose centre is
behind the ego's, or one beside the ego whose box does not touch it (CriMe
counts a road user sharing any lanelet with the ego as in its lane, a car
straddling a lane line or the ego changing lanes), still reads HW `inf`. The lanelets the worker keeps are those within
`radius_m` of the ego anywhere along their centre line, and always those it
is on, so a long straight lanelet stays in from its middle. The reachable set (the drivable
area, WTTR) is that of the ego's own box: CommonRoad-Reach's discs and the
radius it inflates the other road users by are derived from the ego's length
and width, not its default vehicle's; a reversing ego reaches backwards. On a
frame of ten road users the eight CriMe measures from TTC to ALatReq take
about 95 ms together, BTN and STN 170 ms more, the drivable area about 155 ms
(over 2 s instead of 3, 45 ms), and WTTR about 110 ms on a frame with a
collision ahead, next to nothing on one without. TTR simulates the ego's
manoeuvres: about 2 s a frame with a collision ahead.

The worker predicts every road user -- the ego's own trajectory too, though
not its reachable set -- in a straight line along its velocity, each holding
its acceleration until it stops; no prediction follows its lane. TTC, HW, THW
and ALongReq (and BTN, ALatReq and STN) measure along the lane and follow a
bend, but what is read from where the predictions meet does not: TTB, TTR,
WTTR, the drivable area, TTCE and DCE. THW advances the ego along the lane by
how far its prediction takes it, so it follows a bend as HW and TTC do. On a bend
the two straight paths part sideways before the road users would touch: with
the ego at 15 m/s 30 m behind a lead at 5 m/s round a 300 m bend, TTC is
2.5 s but TTB, TTR and WTTR read `inf` and DCE 0.7 m, where on a straight
road TTB and TTR are 1.9 s, WTTR 2.2 s and DCE `0`. A TTB, TTR or WTTR of
`inf` on a curved road is not evidence that nothing closes in; there, pair a
`crime_ttb_s` (or `crime_ttr_s`, `crime_wttr_s`) condition with a
`crime_ttc_s` one, which reads along the lane:

```python
from autoware_carla_scenario import ComparisonRule, MetricCondition
from autoware_carla_scenario.metrics import CRIME_TTB_S, CRIME_TTC_S

self.register_fail_condition(
    MetricCondition(CRIME_TTB_S, ComparisonRule.LESS_THAN, 0.5, label="TTB under 0.5 s")
)
self.register_fail_condition(
    MetricCondition(CRIME_TTC_S, ComparisonRule.LESS_THAN, 1.5, label="TTC under 1.5 s")
)
```

On a gentle bend, before the straight paths part for good, TTB and TTR can
read somewhat less critical than the same gap on a straight road: with the
ego at 15 m/s 25 m behind a lead at 5 m/s round a 300 m bend they read 1.5 s,
against 1.3 s on a straight road. A lead close enough that the straight paths still meet -- one stopped
or crawling 15 m ahead -- reads as on a straight road. The ego's straight path
leaving the lane is no collision for any of them: TTB and TTR search it, and
the ego's braking and kick-down, for road users only, where CriMe's TTC\*
also counts the road's boundary (and read `0` round every bend with nobody
ahead, #3131). So TTB and TTR no longer count the ego leaving the road at
all: an ego heading 5 to 30 degrees toward the edge of a straight road with
nobody ahead read TTB `0` (or near it) before and reads `inf` now. Watch a
departure with `offroad` and `min_distance_to_lane_boundary_m` instead.
Steering left or right, the rest of TTR, still counts the
boundary: steering off the road is no evasion, and round a bend a straight
steering path meets it sooner than a driver steering round the bend would,
which can only lower TTR, never below TTB.

A slow metric is evaluated less often than every `period_s` (0.1 s): at its
own period, `metric_periods_s`, by default 0.5 s for `crime_ttr_s`
(`DEFAULT_METRIC_PERIODS_S`). A frame is asked only the metrics due on it, and
a metric condition counts each NG sample until the next (the last until the
run's end), so `max_ng_seconds` is still simulated time. Set the periods of any CommonRoad metric; the
dictionary given replaces the one set, so start from it to keep the others':

```python
from autoware_carla_scenario.commonroad import (
    commonroad_settings,
    configure_commonroad_metrics,
)

configure_commonroad_metrics(
    metric_periods_s={**commonroad_settings().metric_periods_s, "crime_wttr_s": 0.3},
)
```

A CommonRoad metric is computed only when a metric condition reads it, so a
heavy one costs nothing until a scenario judges on it. The heavy ones
(`HEAVY_METRICS`, `crime_ttr_s` today) can also be turned off for a run that
should not wait on them, a quick iteration on a scenario that judges on TTR:
a metric condition on one is then not judged -- the run neither fails nor
passes on it, a warning says so, and so does its status in the result
(`not judged: heavy metrics off`, `"judged": false`). They are on by default; turn them off
with `metrics.heavy=false`, `$AUTOWARE_CARLA_SCENARIO_HEAVY_METRICS=0`, or
`configure_commonroad_metrics(heavy_metrics=False)`:

```bash
uv run scenario scenario=intersection_passing/straight metrics.heavy=false
AUTOWARE_CARLA_SCENARIO_HEAVY_METRICS=0 uv run scenario scenario=intersection_passing/straight
```

The `scenario` command (a single run, a batch, a sweep, and the SLURM tasks
alike) decides in this order:

1. `metrics.heavy` when a config sets it to `true` or `false` (the first
   case's of a batch that does): it overrides the environment variable.
   Besides `true` and `false`, it takes their spellings as
   [the run's switches](usage.md#the-switches) do (`"false"`, `"off"`,
   `"no"`, `0` are false); anything else (`ture`, `2`) is refused, naming
   `metrics.heavy`, in any case of a batch before the first one runs;
2. otherwise `$AUTOWARE_CARLA_SCENARIO_HEAVY_METRICS`: off when it is `0`,
   `false`, `off` or `no`;
3. otherwise on.

A `metrics` block that is absent or `null` sets nothing; one that is not a
mapping (`metrics: false`, `0`, `''`, a list) is refused, naming `metrics`
and the value, rather than read as unset.

The shipped `config.yaml` leaves `metrics.heavy` `null`, so the environment
variable decides unless the command line or a scenario's config says
otherwise. The command leaves your variable as it is and writes what it
decided (`1` or `0`) to `$AUTOWARE_CARLA_SCENARIO_HEAVY_METRICS_DECIDED`
(`HEAVY_METRICS_DECIDED_ENV`), which `CommonRoadSettings` reads before
`$AUTOWARE_CARLA_SCENARIO_HEAVY_METRICS`: it carries the decision to the runs'
own processes and to the SLURM jobs (`launcher.env_passthrough`'s `AUTOWARE_*`
passes it; a SLURM task runs with it rather than decide again from its own
cases, which are only some of the batch's). Set by the command, not by you:
the command never reads it to decide, and overwrites it each time it decides.
A batch decides once, for all its cases; the cases of a Hydra `--multirun`
(`scenario=a,b`) each decide for themselves, from the variable as you set it,
not as an earlier case's `metrics.heavy` decided.

The workers are started with, in order, the command in
`$AUTOWARE_CARLA_SCENARIO_COMMONROAD_WORKER`, `commonroad-metrics-worker` on
the `PATH`, or, in a checkout, `uv run --project commonroad_metrics
commonroad-metrics-worker` (which builds its environment the first time).
Whichever it is, it starts without the variables that point uv at the
framework's own environment (`VIRTUAL_ENV`, `UV_PROJECT_ENVIRONMENT`, ...),
which `uv run --project` would sync to the worker's lock, and without
`UV_PYTHON`: `commonroad_metrics` is on Python 3.10 and 3.11 only, and picks its
interpreter by its own `requires-python`, so a `UV_PYTHON=3.12` set for the
framework does not have uv refuse it. The rest of your uv settings (indexes,
cache, offline mode, `UV_PYTHON_PREFERENCE`, `UV_PYTHON_DOWNLOADS`, ...) reach
it. To run it on a given Python, build its environment yourself
(`uv sync --python 3.11` in `commonroad_metrics`). A run
judged on a CommonRoad metric whose workers cannot be started fails with
`CommonRoadWorkerError` rather than pass on a metric that read nothing. So
does a run whose workers do not know a metric it judges on (a
`commonroad-metrics-worker` on the `PATH` older than the framework: its
`init` answer lists the metrics it knows), and a run on which a metric fails
in every frame evaluated: a fail condition on it would otherwise pass without
having judged anything. A metric that fails only in some frames reads nothing
in those, with a warning, as one with no one to measure from does. "Every
frame" counts each frame a worker was asked: one in which the ego is on no
lanelet reads nothing without failing, which the worker's answer does not
tell apart from a frame with no one to measure from, so a metric that fails
in every frame on the map but reads nothing off it is not caught. A worker
that fails during a run (exits, answers out of protocol -- an answer that
leaves a metric out, or calls it unknown, or gives a value that is not a
number or null, included -- or does not answer in
time) fails that run the same way, and takes the pool down with it: the next
run starts fresh workers rather than reuse a dead one, as does a run that
finds a pooled worker has exited. When one of the workers cannot be started,
those that did are stopped. A run that had already failed -- a collision, a
timeout -- stays failed rather than fail with `CommonRoadWorkerError`, its
metric conditions not judged ([How metrics are computed](#how-metrics-are-computed)).

The metrics are evaluated once the run is over, outside the run's
simulated-time limits, so a worker is given wall-clock time instead: one that
has not answered a frame (all the metrics due on it) within
`request_timeout_s`, 120 s by default, is killed and the run fails with
`CommonRoadWorkerError` (as above, unless it had already failed), rather than hold up the batch after it forever. The
timeout covers sending the frame too (a worker that stops reading blocks a
frame larger than the pipe's buffer), and a worker that closes its output
without answering is given what is left of it to exit (at least 0.1 s and at
most 5 s; 5 s when the timeout is `None`), then killed (#2774). That
is many times what the slowest metric takes on a frame (TTR, about 2 s). A
worker has `start_timeout_s`, 1800 s by default, to start and read the map:
the first `uv run` builds its environment meanwhile. Either can be `None` to
wait as long as it takes.

A worker does not outlive the process that started it. It runs in a session
of its own, under a small guard leading its process group that kills the
group -- the `uv run` and the worker under it -- once that process is gone,
however it died: a sweep's case killed with `SIGKILL` past its hard timeout,
or by the OOM killer, takes its workers with it, a worker stuck in an
evaluation included (#3861). A run that exits, fails, or is interrupted
(Ctrl-C, `SIGTERM`) closes its workers as ever; closing a worker kills
whatever is left in its process group once it has exited, a process its
command left running included (#4018).

`configure_commonroad_metrics()` (in
`autoware_carla_scenario.commonroad`) changes the period (`period_s`, and
`metric_periods_s` for each metric), the number of workers (`workers`, at
least 1), the time step (`dt`), the horizon (`horizon_s`), the radius
(`radius_m`), CommonRoad-Reach's settings, the command and the timeouts
(`request_timeout_s`, `start_timeout_s`). The periods, `dt`, `horizon_s`,
`radius_m` and the timeouts (unless `None`) must be positive, finite
numbers -- a bool or a string is refused --, `horizon_s / dt` (the steps of
the horizon) must be finite too and, rounded, at most 10 000 (a horizon
of more steps would leave a worker on its first frame), `heavy_metrics` is a bool (a
NumPy one too; `None` is the default) -- not the string `"false"`, which
would leave the heavy metrics on --, `cache_dir` is `None` or a
path (a `str` is taken as one), `metric_periods_s` is `None` (the default
periods) or a mapping, `reach_settings` is `None` (no overrides) or a mapping
of sections to mappings (`{"reachable_set": {"size_grid": 0.3}}`) whose
section and key names are strings and whose values JSON can carry (finite numbers; not NumPy's `float32`), and `command` is `None` (find the worker) or a
non-empty tuple or list of non-empty strings (not a `str`): a bad value
raises `ValueError`, naming the field, when the settings are built, not later
in a run. A section or key CommonRoad-Reach's configuration does not have
(`planning.size_grid` for `reachable_set.size_grid`), or one the worker sets
itself for every reachable set (`planning.dt`, `planning.step_start`,
`planning.steps_computation`, ...; `commonroad_metrics/README.md`), is
refused by the worker as it starts, before the first frame. A timeout far past what `poll()` waits at once
(about 25 days) is waited in pieces.

AlpaSim's other metrics need more than the world and a route, or are not
ported yet, and are not metrics here:

| AlpaSim metric | Needs |
|---|---|
| `lateral_dist_to_gt_trajectory`, `left_corridor_laterally`, `progress_rel_to_total` | The rest of the ground-truth scorer; the route metrics are its other five ([Route](#route)) |
| `min_ade@*`, `plan_deviation`, `open_loop_collision` | The driver's planned trajectories |
| `safety_monitor_triggered` | The driver's safety monitor |
| `img_is_black` | A camera image |
| `dist_traveled_m`, `duration_frac_20s`, `avg_dist_between_incidents` | The run, not a frame |

## Judging a run on a metric

`MetricCondition(metric, rule, value, tolerance, *, max_ng_seconds, label)` is
a fail condition judged once the run is over. A frame is **NG** when the
metric satisfies the comparison; the rule defaults to `GREATER_THAN_OR_EQUAL`
and the value to `1`, so an event metric on its own reads "it happens". The
run fails when its NG frames add up to more than `max_ng_seconds` of
simulated time -- with the default `0`, at its first NG frame -- at the time
they do. "More than" means by over `1e-9` s, the tolerance the other time
conditions use: the clock is a running sum of ticks, so a metric NG for
exactly `max_ng_seconds` can add up to a hair over it, and that holds. Each NG frame counts until the next frame evaluated, and the last until the
run's end, its last recorded frame: a metric evaluated every tick reads its
last sample then, so that one counts nothing, while one sampled at a coarser
period (`crime_ttr_s`, the CommonRoad metrics) counts its last sample for the
time left to the end. A frame the metric reads nothing in is not NG.

```python
from autoware_carla_scenario import ComparisonRule, MetricCondition
from autoware_carla_scenario.metrics import (
    COLLISION_AT_FAULT,
    CRIME_TTC_S,
    MIN_DISTANCE_TO_OBSTACLE_M,
    OFFROAD,
)


class MyScenario(BaseScenario):
    def setup(self) -> None:
        ...
        self.register_fail_condition(
            MetricCondition(COLLISION_AT_FAULT, label="collision at fault")
        )
        # Off the road for more than a second, in all.
        self.register_fail_condition(
            MetricCondition(OFFROAD, max_ng_seconds=1.0, label="off the road")
        )
        self.register_fail_condition(
            MetricCondition(
                MIN_DISTANCE_TO_OBSTACLE_M,
                ComparisonRule.LESS_THAN,
                0.5,
                label="closer than half a metre",
            )
        )
        self.register_fail_condition(
            MetricCondition(
                CRIME_TTC_S,
                ComparisonRule.LESS_THAN,
                1.5,
                max_ng_seconds=0.3,
                label="TTC under 1.5 s",
            )
        )
```

Judged after the run, a metric condition neither ends a run early nor
composes: `PersistentCondition`, `NotCondition`, `AndCondition`,
`OrCondition` and `StickyCondition` refuse one (`max_ng_seconds` is how long
it must hold), and so does `register_pass_condition`. A run that passed or
failed later than the metric did fails on the metric: the earliest wins, its
failure records the condition, when and what it found. On the tick a pass
or fail condition ended the run -- a timeout among them, the runner's
default timeout being a fail condition -- the run's own outcome stands, as
it does for the live conditions, which check pass before fail: a metric NG
on the tick a pass condition held (the ego reached its goal as its box first
touched another car) leaves the run passed, and one on the tick a live fail
condition held leaves that its failure, the metric among the other
conditions that held (`also_triggered`, in the order they were registered).
When no condition ended the run -- the scenario's `is_done()` did, or the
ego asked to stop -- every live fail condition was checked on its last tick
and none held, so a metric NG on that tick fails the run, as a live fail
condition holding then would have (#3440): an `is_done()` run does not
pass, and a terminated one reports the metric's failure (its condition,
category and message), not the driver's, so the ego's termination reason
is not kept in the failure. With the default `max_ng_seconds=0` its message
says when it went NG
(`collision_any greater than or equal 1.000 NG at 3.00s (worst 1.000)`);
with NG time allowed, how much there was
(`... for 0.40s in total (more than 0.30s; first at 2.10s, worst ...)`).
Every metric
condition's status in the result says what it found: `ng_seconds`, when it
first went NG (`first_ng_at`) and its most critical value (`worst`: the
lowest under a `<` or `<=` rule, the highest over a `>` or `>=` one, the
closest to the threshold under `=`; `null`
when it is not finite, a CriMe BTN of infinity say: the result files are
strict JSON, which has no `NaN` or `Infinity`, and any value of a result that
is not finite is written as `null`). A metric condition the run was not
judged on -- its metric is heavy and the heavy metrics are off, the run
recorded no frame, judging the metrics of a run that had already failed
raised (below), or the run was invalid (an invalid condition ended it,
[Why a run was invalid](usage.md#why-a-run-was-invalid)) -- neither fails nor passes it, and its
status says so: the message `not judged: heavy metrics off` (or
`not judged: no frame recorded`, `not judged: ` and the error,
`not judged: CommonRoadWorkerError: ...`, or
`not judged: the run was invalid`), and `"judged": false` and the `reason` in
its details. In the
[Scenario Editor](scenario_editor.md) it is the **Metric** card, under World,
with its **Max NG seconds**.

A run a metric condition fails is a failure of what the metric reads
([Why a run failed](usage.md#output-files)): a collision
metric `collision`, `offroad` and `min_distance_to_lane_boundary_m`
`lane_keeping`, `wrong_lane` `traffic_rule`, `min_distance_to_obstacle_m` and
the CommonRoad metrics `safety_margin`, and the weaving metrics and
`turn_indicator_changes` `stability`. `offroad_or_collision` and its at-fault
twin read two things and say neither, nor do the importance-sampling weight,
the localization metrics and the route metrics: register a condition on them
with its `category`.

### How metrics are computed

A run with a metric condition records its road users every tick -- each
vehicle's and walker's place, velocity, acceleration and box, the ego's
steering and light state, the importance-sampling weight
(`autoware_carla_scenario.metric_batch.FrameRecorder`) -- and nothing more:
the simulation never waits on a metric. When the run is over, while its CARLA
map is still loaded, the frames are replayed: AlpaSim's metrics and the run's
own every tick, in order, by the code that reads them off a live world, on a
stand-in world answering with the recorded actors and the run's map; the
CommonRoad metrics on the frames at least `period_s` apart (0.1 s by default; `crime_ttr_s` every
0.5 s -- see `metric_periods_s`), by the workers at once. A metric that raises
in a frame reads nothing there, the first exception logged with a warning;
one that raises in every frame evaluated (a map whose `get_waypoint` raises,
say; a frame without an ego, in which it reads nothing without raising, is not
one evaluated) fails the run with `MetricEvaluationError`
(`autoware_carla_scenario.metric_batch`), as a CommonRoad metric failing in
every frame does with `CommonRoadWorkerError` (below): a fail condition on it
would otherwise pass without having judged anything. That is the run's error
only when it had passed so far, as a pass nothing judged cannot be trusted
(a queue retries it, `server.cooldown_max_retries`). A run that had already
failed -- a fail condition such as a collision, a timeout, an ego that gave
up -- stays failed, as a metric can only fail a run: the error is logged
with its traceback, each metric condition is `not judged: ` and the error,
and the failure is written, not retried, nor turned into an error a gate
refuses its set for (#3585). Then each metric condition judges its metric's
series; a run that recorded no frame judges none of them (each is
`not judged: no frame recorded`). The metrics, and each metric condition's NG
frames, go into the run's trajectory log (`metric` and `condition` records)
and so into its Rerun recording
([Metrics in the recording](usage.md#metrics-in-the-recording)).

To read an AlpaSim metric off a live world yourself -- in a probe, a test --
`read_metric(key, world)` returns its value in the frame, or `None`; a
CommonRoad metric reads nothing there, nor do the ones that read the run so
far ([Weaving](#weaving), and `importance_sampling_weight`), which only the
replay of the recorded frames gathers. `evaluate_metrics(frames, carla_map,
keys)` computes any of them over recorded frames, on `carla_map`, whichever
map the run's `MapManager` holds.

### Recording metrics without judging them

A run computes a metric only when a metric condition reads it. To have every
run write some metrics into its trajectory log whatever its conditions --
for a sweep's runs to be reviewed afterwards, or as the per-timestep
screening cues of AlpaSim's `metrics.parquet` that a reviewer of the run
(NVIDIA's Halos Safety Reasoner, say) starts from -- name them in
`metrics.record`:

```bash
uv run scenario scenario=intersection_passing/straight \
  'metrics.record=[collision_any,collision_at_fault,offroad]'
```

The run records its frames as it does for a metric condition and, once it is
over, computes the metrics named and writes them as `metric` records, beside
those of its metric conditions ([How metrics are computed](#how-metrics-are-computed)).
They neither fail nor pass the run, and recording them is best effort, as the
trajectory log is: a metric that cannot be computed -- a heavy one with the
heavy metrics off, a route metric without a reference route the run's map can
place, one that raised in every frame, a CommonRoad metric the CommonRoad
worker does not know -- is left out with a warning, and the run's verdict
stands. The others are recorded all the same; only a CommonRoad worker that
fails (exits, answers out of protocol or out of time) leaves out every
CommonRoad metric it was to compute at that period. A metric a metric
condition also reads is computed once. An invalid run, whose metric conditions
are not judged, records none either.

`metrics.record` is a list of the keys of `BUILT_IN_METRICS`, each recorded
once; anything else (`metrics.record=offroad`, a key that is no metric's) is
refused, naming `metrics.record`, before the run, batch or sweep starts. A
scenario built in Python sets the same with `scenario._recorded_metrics`.

The ego's collisions are in every run's log anyway, heard by its collision
sensor: `collision` records with `ego: true`
([Trajectory Log](trajectory_log.md)), each contact with a vehicle or a
walker when it begins and when it ends.

### Off the road as a fail condition

`offroad` is a measurement, and a strict one: it reads `1` as soon as any one
corner of the ego's box is on no driving lane. A corner over a gap between a
road's lane and a junction's connecting lane, or a small offset between the OpenDRIVE lanes and
where the vehicle drives, counts though the vehicle is in its lane, so
`MetricCondition(OFFROAD, ...)` fails such runs (unless its `max_ng_seconds`
lets them through). To judge a run by how much of
the box is off instead, use `OffRoadFractionCondition(fraction, entity_name,
*, label)`, a condition rather than a metric:

```python
from autoware_carla_scenario import OffRoadFractionCondition

self.register_fail_condition(OffRoadFractionCondition(0.3, label="offroad"))
```

Every tick it samples a 5 x 3 grid of points over the entity's bounding box
(the ego's unless `entity_name` names another): 5 evenly spaced along its
length and 3 across its width, the box's edges and corners included. A point
is off when no driving lane is under it, as the metrics ask it: when
`get_waypoint(point, project_to_road=False,
lane_type=carla.LaneType.Driving)` finds no lane there, and the point is not
within the half width (plus 0.1 m) of the lane it projects to or one beside it
either (above). It is asked at the height of the entity, so that where roads cross at different heights the lane is the one
it is on. It fails once at least `fraction` (in `(0, 1]`) of the 15 points are
off. The fraction is of points, not of area: one corner off is 1/15, the
front edge 3/15, one long side 5/15. `fraction=1/15` fails on any one point,
the way the metric does on a corner; `0.3` fails at 5 points, so it tolerates
a corner or the front edge over a lane gap and fails once a whole long side
of the box is off.
In the [Scenario Editor](scenario_editor.md) it is the **Off the road** card,
under Entity.

A scenario or a Python ODD may import any name of
`autoware_carla_scenario.metrics` -- the keys, `Metric`, `BUILT_IN_METRICS`,
`is_metric()` and `read_metric()` -- and is checked against them like any
other ([Static Check](typecheck.md)). A `Metric` is frozen: assigning to one of
its fields fails the check, as it fails the run. A scenario may build its own
(`Metric("my_metric", read)`); the check calls its `read` with a world and
refuses one that returns anything but a `float` or an `Optional[float]`.
