# Routes, Trajectories and Recorded-Scene Replay

`RoutingAction` sends a vehicle or a pedestrian through **waypoints** to a
goal. Each waypoint may carry *when*: an **arrival time** or a **departure
condition**. Who moves the entity is its `mode`:

| `mode` | Who drives | Between waypoints | Timing |
|---|---|---|---|
| `RoutingMode.DRIVER` (default) | The entity's own driver: the TrafficManager or SUMO for a vehicle, the pedestrian route walker, Autoware for an Autoware ego | Lanelet2 routes (walkable lanelets for a pedestrian) | Met by speed commands to the driver ([below](#driver-mode-and-timing)); an Autoware ego takes the route only |
| `RoutingMode.FOLLOW` | The action's own controller (OpenSCENARIO's trajectory following, `FOLLOW`) | Straight legs | Kept by the controller on the trajectory's clock |
| `RoutingMode.POSITION` | Nobody: the entity is placed every tick (`POSITION`) | Straight legs | Exact (a kinematic replay) |

It is what lets a recorded drive be **written down as a scenario**: a recording
is transcribed into one trajectory per road user, and each one is replayed
around the ego (`follow` or `position`), or handed to the road user's own driver
to keep its timing (`driver`).

!!! warning "Breaking change (19.0.0): `FollowTrajectoryAction` is gone"
    `FollowTrajectoryAction` and the editor's *Follow Trajectory* card
    (`follow_trajectory`) were removed; `RoutingAction` and the *Set Goal*
    card (`routing`) do everything they did. In Python write
    `RoutingAction(entity, trajectory=..., time_reference=..., mode=RoutingMode.FOLLOW)`
    (or `POSITION`) for `FollowTrajectoryAction(entity, trajectory,
    time_reference, TrajectoryFollowingMode.FOLLOW)`. In a document change
    `type: follow_trajectory` to `type: routing` and `following_mode` to
    `mode` (`follow` / `position` as before, or `driver`), and state
    `time_domain` (the card's default is now `none`). A document that still
    has a `follow_trajectory` card is refused with a message saying so; there
    is no automatic conversion.
Transcribing a dataset into routes is left to tools outside the framework (see
[Replaying a recorded scene](#replaying-a-recorded-scene)). To replay a
recording's road users as they were, with no entity for each, the framework
reads T4Scenes and T4 datasets itself
([`ReplayTrafficAction`](#replaying-a-recordings-road-users-replaytrafficaction)).

## The action

A goal and Lanelet2 waypoints are what an ego is given
(`RoutingAction("ego", Lanelet2Pose(42, 10.0), waypoints=[Lanelet2Pose(17, 0.0)])`);
a `trajectory` writes the waypoints out, the last one the goal:

```python
from autoware_carla_scenario import (
    Lanelet2Pose,
    MapPose,
    ReferenceContext,
    RoutingAction,
    RoutingMode,
    Trajectory,
    TrajectoryTimeCondition as At,
    TrajectoryTiming,
    TrajectoryVertex,
)

path = Trajectory(
    "npc1_path",
    [
        TrajectoryVertex(Lanelet2Pose(lanelet_id=120, s=0.0), At(0.0)),
        TrajectoryVertex(Lanelet2Pose(lanelet_id=120, s=30.0), At(4.0)),
        TrajectoryVertex(MapPose(x=81234.5, y=50123.0), At(7.0)),
    ],
)
self.register_pre_tick(
    RoutingAction(
        "npc1",
        trajectory=path,
        time_reference=TrajectoryTiming(ReferenceContext.RELATIVE),
        mode=RoutingMode.POSITION,
        label="npc1_follows_path",
    )
)
```

A trajectory has the same four parts as OpenSCENARIO's trajectory following:

| OpenSCENARIO | Here | Notes |
|---|---|---|
| `Trajectory` (`name`, `closed`, `shape`) | `Trajectory(name, vertices, closed=False)` | Only the `Polyline` shape. A recording is a sequence of samples; a clothoid or NURBS fitted to one would add an approximation between the data and the vehicle. |
| `Vertex` (`time`, `Position`) | `TrajectoryVertex(position, advance=None)` | A vertex's time is its departure condition, `advance=TrajectoryTimeCondition(time)` (read back as `vertex.time`); any other condition can take its place -- see [Waypoint conditions](#waypoint-conditions). Either every vertex has a time or none has, a vertex with another condition counting as having one. |
| `TimeReference` | `time_reference=None` or `TrajectoryTiming(domain, scale, offset)` | `None` is `<None/>`: the vertex times are ignored and the entity keeps the speed it had when the action started. With a timing, a vertex at time `τ` is reached at `τ * scale + offset` seconds after the scenario (`ABSOLUTE`) or the action (`RELATIVE`) started. |
| `TrajectoryFollowingMode` | `mode=RoutingMode.POSITION` or `FOLLOW` (or `DRIVER`) | See below. |
| `initialDistanceOffset` | `initial_distance_offset` | Start that many metres along. With a timing, the clock starts at the time the trajectory reaches that point, when the first vertex is due (`τ * scale + offset` for its time `τ`): the entity waits at the point until then, and the rest of the trajectory is brought forward by the time the part skipped takes, in either domain, gated or not. |

A vertex's position may be written in any frame the framework addresses:

- `Lanelet2Pose`, `OpenDrivePose` and `CarlaWorldPose` -- as everywhere else;
- `MapPose(x, y, yaw=None, z=None)` -- an absolute pose in **Autoware's `map`
  frame** (the Lanelet2 file's projected frame), which is the frame a recording
  states its poses in. A missing `yaw` is taken from the direction of the path;
  a missing `z` puts the entity on the road surface under it;
- `RelativeLanePose(ds=0.0, offset=0.0, d_lane=0, yaw=None, entity_ref=None)`
  -- a pose **relative to an entity, in lane coordinates** (OpenSCENARIO's
  `RelativeLanePosition`); see [below](#lane-relative-vertices).

Positions are converted to CARLA world coordinates when the action first runs,
through the loaded map. Vertices of different kinds may be mixed in one
trajectory.

A vertex with no `yaw` of its own is a **corner**: the entity turns there
from the direction of the segment arriving to that of the segment leaving,
across a window around the vertex that reaches 1 m along each segment, or
half of that segment if it is shorter, and the vertex itself faces half way
round: half the turn before it, half after. Everywhere else along a segment it faces that segment's own
direction -- the direction it is moving -- with a yaw rate of `0`. So a
sparse path (a few hand-written points) is driven along each straight leg
and turns only at the corners, and a dense one (a recording) turns smoothly
all the way along, at its own rate. Given `yaw`s interpolate from one to the
next across the segment between them; where one end of a segment gives a
`yaw` and the other does not, the heading turns from the given one to the
segment's direction (or back) up to the other end's corner window.

A segment that does not move -- the same point written twice in a row, as a
recording resampled onto a faster tick writes every sample, or a closed
trajectory that repeats its first vertex at the end -- is looked past: the
corner is between the nearest segments that move before and after it, with
the same window. Along the path (by distance) the pause takes no room: every
copy of the point faces half way round, and the turn is half before the point
and half after. On a timed trajectory the entity pauses there, and on the
clock the turn is spread over the window's time and the pause's together, so a
duplicated recording turns at its own rate rather than in bursts. A copy with a
`yaw` of its own beside one without is not looked past: by distance the
heading still jumps at the zero-length segment between them, as before.

A pause of half a second or longer is a **stop**, not part of a corner, and
neither are the first and last vertices of an open trajectory, nor a point
with a `yaw` of its own: they face along the path, a vertex at a stop keeping
the heading it arrived with, and over the stop the entity turns on the spot to
the heading it leaves with: at one steady rate over the stop's whole time,
whether it is written as one pause or as many samples on the same point (a
recording standing still). In `FOLLOW` mode, on a path whose every vertex has
a time, a vehicle holds its brakes through a stop until the stop's time of
departure: it starts braking within `ARRIVAL_TOLERANCE_M` (1 m) of the point,
once full braking would bring it to rest there, and is held wherever that
braking leaves it (a fast arrival can come to rest past the point). A shorter
pause it drives through.

Every number of a `MapPose`, a `RelativeLanePose` or a route pose must be
finite: `nan` and `inf` are refused when the pose is built, a `yaw` or `z`
given as `None` excepted. Whatever the frame, a vertex that resolves to a
non-finite position, heading or time is refused when the trajectory is
resolved, rather than making the whole path `nan`.

### Lane-relative vertices

A `RelativeLanePose` writes the shape of a manoeuvre -- pull out, overtake, cut
in ahead of the ego -- once, to be played from wherever it begins:

```python
from autoware_carla_scenario import EGO_ROLE_NAME, RelativeLanePose

overtake = Trajectory(
    "overtake",
    [
        TrajectoryVertex(RelativeLanePose(), At(0.0)),  # where npc1 is
        TrajectoryVertex(RelativeLanePose(ds=20.0, d_lane=1), At(2.0)),
        TrajectoryVertex(RelativeLanePose(ds=60.0, d_lane=1), At(5.0)),
        # 10 m ahead of the ego, in its lane: a cut-in.
        TrajectoryVertex(RelativeLanePose(ds=10.0, entity_ref=EGO_ROLE_NAME), At(7.0)),
    ],
)
self.register_pre_tick(
    RoutingAction(
        "npc1",
        trajectory=overtake,
        time_reference=TrajectoryTiming(),
        mode=RoutingMode.FOLLOW,
        label="npc1_overtakes",
    )
)
```

| Field | OpenSCENARIO | Meaning |
|---|---|---|
| `entity_ref` | `entityRef` | `role_name` of the reference entity, a `str` or an `EntityRole` (stored as its string). `None` (default) is the entity the action moves. |
| `ds` | `ds` | Metres along the reference entity's lane, from where it is; negative goes back. |
| `d_lane` | `dLane` | Lanes across: `+1` one lane to the left, `-1` one to the right, `0` the reference's own lane. |
| `offset` | `offset` | Metres from the **target lane's centreline**, positive to the left -- the sign of `Lanelet2Pose.t`. The reference entity's own lateral position does not carry over. |
| `yaw` | `Orientation` (relative) | Radians from the target lane's direction, positive to the left (anticlockwise) -- the sense of `Lanelet2Pose.heading`. `None` faces along the path, as for `MapPose`. |

A `RelativeLanePose` is also a place a condition can name:
`PlaceClearCondition(RelativeLanePose(ds=20.0, entity_ref=EGO_ROLE_NAME), 5.0, 2.0, label=...)`
holds while the spot 20 m ahead of the ego is clear (a 5 m by 2 m
rectangle facing along the lane it is on, as a `yaw` of `None` there means),
and
`EntityPositionDistanceCondition` measures to such a spot. There it needs an
`entity_ref` (no action moves an entity), and it follows that entity: it is
placed afresh on every tick, and while the entity is not in the scene (not
spawned yet, gone, or spawned hidden and parked under the map) the place is
nowhere and the condition does not hold. A route pose without an `anchor`,
counted from the ego, follows the ego the same way.
A `SpawnAction` placed against an entity places it once, against where that
entity stands when the action fires, facing along the lane it is placed on
where it states no `yaw`. An entity another `SpawnAction` brought in, or a
`position`-mode trajectory put, on that same frame (the same tick phase, as
two spawn cards fired together) is not where the world shows it until the
next tick, so it is read where it was last put.
An entity that is not in the scene then (parked under the map included, and
not brought in on that frame) leaves the place unresolved, said in a warning:
the road user is brought in where it was declared (a repeating spawn's later
fire leaves one it brought in where it stands in the scene), and a prop is not
added.

How a vertex is placed, on the Lanelet2 map and its routing graph:

1. **The reference's lane.** The lanelet the reference entity is on, and the
   exact distance along its centreline. Where lanelets overlap (a junction),
   meet (a seam) or are stacked (an overpass and the road beneath it), the
   entity's elevation picks the level -- the lanelets whose surface where it
   stands is within 1 m of the nearest one -- then, of those, the one whose
   direction is nearest the entity's heading wins, then the one nearest its
   elevation, then the lowest id. `to_lanelet2` chooses by the same rule,
   and weighs the same lanelets: every one as near where more than eight
   overlap (a large junction), and, when none of those is at the entity's
   height, the nearest one at it up to 2 m farther in plan -- an entity on a
   deck just past its lanelet's edge is on the deck, not on the road beneath.
2. **`ds` along the lane.** Past a lanelet's end the distance carries on into
   the lanelet that follows it in the routing graph; a negative `ds` past its
   start into the one before it. Where several follow (a fork), the one that
   **turns least** is taken, then the lowest id -- the "straight on" a route
   most often takes, and deterministic. Where several precede (a merge, or a
   junction's exit), the **lane that leads in** is taken: one that is not a
   left or right turn of the junction before, then the one that turns least,
   then the lowest id -- every lanelet of a junction ends aligned with the
   road it leads onto, so at its exit the turns end as straight as the
   straight lanelet (#3400). A `ds` that runs off a lanelet nothing follows
   is an error naming that lanelet.
3. **`d_lane` across.** At the point `ds` reached, one step per lane through
   the routing graph's left or right neighbour -- lane-changeable or not (a
   solid line still has a lane beyond it), but only lanes of the same
   direction of travel. The point keeps abreast: where the two lanes are
   split into lanelets at different points, the neighbour can end before the
   point or start after it, so the step goes on along the neighbour's lane, to
   the lanelet that follows or precedes it, while that is nearer the point
   (not into or out of a junction); its distance along that lanelet is where
   the point projects onto it, so the outside of a bend is not shortchanged
   either. A missing neighbour is an error naming the lanelet and the side: a
   lane the routing graph does not relate to the lanelet at all (bounds of its
   own rather than a shared line) is no neighbour to step to, and the vertex
   raises that error.
4. **`offset` and `yaw`** are applied on that lanelet, which gives a
   `Lanelet2Pose`, converted to CARLA coordinates like any other.

**When.** A trajectory with relative vertices is placed **when the action
starts** -- the first tick of a run, against where each reference entity is at
that tick -- and is then fixed: the vertices do not move with the reference
entity afterwards, so the rest of the action (timing, the modes) works
on it exactly as on absolute vertices. A repeating action (`once=False`) places
it again at the start of every run. A reference entity that is not in the world
yet puts the start off until it is -- for as long as it takes: the action
neither ends nor fails meanwhile, and warns once per run; a lane the map does
not have raises a
`ValueError` naming the trajectory and the vertex. These lane checks can only
be made then: they depend on where the reference entity is.

### Modes

- **`DRIVER`** hands the route to the entity's own driver -- see
  [Driver mode and timing](#driver-mode-and-timing).
- **`POSITION`** places the entity on the trajectory every tick, with the
  velocity the trajectory implies (so speed conditions and the recorder see the
  recorded speed). It is a kinematic replay: it reproduces a recording exactly,
  whatever the vehicle could actually do.
- **`FOLLOW`** drives the vehicle there with the pure-pursuit and speed
  controller of the [external driver interface](driver_interface.md)
  (`TrajectoryFollower`, on the vehicle's own powertrain model), by default with
  its `time_indexed` longitudinal controller, which keeps the vehicle where the
  trajectory's clock has it. The motion is
  the vehicle's own, so it can lag or cut a corner. A pedestrian is walked
  towards the path.

### Driver mode and timing

In `driver` mode the route starts where the entity is -- the nearest point of
its path within 6 m, a hidden one having been brought in by a `SpawnAction` --
and passes every waypoint after it, each
placed on the lanelet under it (a walkable one for a pedestrian). A vehicle
the traffic backend drives is handed it as a path
(`BackendDriven.route_to`), a pedestrian walks it (`PedestrianEntity.route_to`),
an Autoware ego is given it as a mission.

An entity with no actor yet is waited for, with one warning a run, when it
cannot be routed without one: a pedestrian, whose walk is laid out from where
its actor stands; a vehicle declared hidden (`spawn.hidden`) that no
`SpawnAction` has brought in yet; or any entity whose route has to be placed
in the world first (a trajectory in world coordinates, an initial distance
offset). The route begins on the first tick it has one. Until then the action
stays `runningState`, so a routing card sharing a trigger with the spawn card,
or triggered on one that completed with CARLA refusing the place, is not over
before its entity is there. An `until` still ends it, and a `DespawnAction`
taking the entity out ends it as an override does (#3317), with no route
given. A vehicle a backend drives with no actor (a mesoscopic SUMO vehicle far
off) is handed its route at once, as before.

**Timing.** When waypoints carry times (with a time reference) or departure
conditions, the action keeps running until the entity reaches the goal and,
every tick, sets the driver's speed to meet them (`TrafficManager`
`set_desired_speed`, SUMO `setSpeed`, the walker's step speed):

- the next waypoint with a time: the distance left to it **along the planned
  path** over the time left, clamped to `[0, limit]` (the lane's speed limit;
  for a walker, `carla_release.walker_max_speed_mps()`: 10 m/s on CARLA 1.0,
  2 m/s on 0.10) and smoothed. The time left is the time actually left, to
  the last tick, so an entity on time keeps its speed up to the waypoint
  (reached within `ARRIVAL_TOLERANCE_M`, 1 m, of it); one that is behind is sent
  faster as the time runs out, and once the waypoint is due or past it goes
  at the limit to catch up -- a late pedestrian on CARLA 1.0 runs. The driver still stops for lights and yields; the speed is a target;
- the next waypoint with a departure condition: a rising `route_progress`
  condition (what a logical scenario times its road users by) is
  **predicted** -- its entity's progress rate says when it will hold -- and
  the entity is paced to arrive then. Any other condition, or a measured
  entity that is not moving forward, is approached at cruise speed (`speed`,
  else the limit) braking to stop 2 m short of the waypoint, where it **holds**
  until the condition does;
- with nothing due ahead: `speed` if given, else the limit.

!!! warning "A hold can deadlock"
    An NPC holding before a waypoint until the ego has progressed, while it
    stands in the ego's way, waits for ever: the ego cannot pass it. Prediction
    slows the NPC down long before it would hold, so a `route_progress`
    condition on a moving ego seldom holds it; a condition that cannot be
    predicted does. Place waypoints that wait for the ego out of its path.

**An externally driven ego** -- Autoware, a `CarlaDriverEntity` policy, a
ROS 2 or a HILS ego -- takes no speed: it is given the route only, and the
action warns once that its waypoints' times and conditions cannot be met. A
ROS 2 or HILS ego is not even given the goal (its `route_to` does nothing):
its stack drives where it drives. Its run still ends as below (**When it
ends**): one with `stop_at_goal`, or a route written out, is watched until
the ego is within 1 m of the end of the path planned through its waypoints
-- which a ROS 2 or HILS ego reaches only if its stack happens to drive there
-- or its actor is gone. Nothing is held: it is sent no speed and no
`finish_at`, as the stack stops where it stops. A route that cannot be
planned on the map cannot be watched, and its run ends at once, with a
warning. The watched run holds the ego's movement, so a later routing action
on it, a re-route, needs `overrides=True`.

**Arrivals.** In every mode, each waypoint with a time or a condition is
logged when reached -- when it was due (its time; the moment its condition
first held) against when the entity arrived -- as a `waypoint_arrival`
record of the [trajectory log](trajectory_log.md), so a run can be scored on
its timing. A waypoint before the point the run starts from
(`initial_distance_offset`, or where a `driver` run finds its entity) is
passed already, not reached, and no arrival is logged for it -- on a
closed path not on a later lap either, as a run logs each waypoint once at
most. In `follow` and `position` modes one at the offset itself is the
run's first: a time there is due when the run starts on a relative `time_reference` (the trajectory's clock starts at the
offset), and a condition there is logged against the moment it first
holds -- the run's first tick if it holds already.

**Keeping to the recorded lanes.** A vehicle's written-out waypoints are not
routed one by one onto the nearest lane: the whole track between them is
sampled every 2 m and matched to the lanes it runs along -- road lanelets
within 4 m running within 60 degrees of its heading, joined on the routing
graph by following on, a lane change or a short path, the closest sequence
chosen (`traffic.route_match`) -- and the route goes through where it leaves
each one. A track that cannot be matched falls back to its waypoints one by
one, leaving out those no lane route reaches, with a warning; a waypoint
left out takes its time or condition with it (it is neither waited at nor
paced to, and no arrival is logged for it). The
TrafficManager is given the route with its own lane changes off (given back
by `end_route` when a run that watches the route ends), and a route
ending in a junction is carried on along the lane after it until it is clear
of the junction, so it is never handed an empty path.

**When it ends.** A route given as a goal (and Lanelet2 waypoints) with
nothing to time ends as soon as the vehicle has it (as an ego's initial goal
always has), unless `stop_at_goal` asks for the vehicle to stop there: then
it runs until the vehicle arrives, its last metres driven by the backend
itself where it can (`finish_at`); a route written out as waypoints, timed or not, runs until the
vehicle is within 1 m of its end along the planned path (a timed one, or one
given a `speed`, is then sent the cruise speed -- the speed limit where it
arrives, or `speed` if that is lower -- as its desired speed, which a
TrafficManager keeps as a fixed target through later speed zones rather than
going back to its own); a pedestrian's ends when it arrives.

A vehicle stopped at its goal by `stop_at_goal` stands there, braked, until
it is asked to drive again. On the TrafficManager, once the route is over (it
arrived, or the action was stopped), a speed above 0 (a `SetSpeedAction`) or
a lane change drops the stop and puts the vehicle back on autopilot from
where it stands; a turn does so at any time, as it gives the vehicle a new
route. A lane change or turn after the stop leaves it the 0 km/h it stopped
with, so it stands until given a speed (warned of), and a lane change asked
for while it is still being driven to its goal is not made (warned of). SUMO no longer drives a vehicle it stopped at its goal in CARLA: a
speed, lane change or turn asked of it is not carried out, with a warning.

**Off the lane centre.** `lane_offset_m` (driver mode only; metres left of the
lane centre, negative right, as a `t`) has the entity's driver keep that
offset while it drives the route, as a scenario_simulator_v2 NPC spawned with
a lane offset keeps it: a bicycle riding near the road's edge. It is handed
to the backend (`TrafficBackend.set_lane_offset`) just before the route, and
kept after the route ends until another is given or the vehicle is gone. The
TrafficManager keeps it (`vehicle_lane_offset`, which counts positive to the
right, so it is sent negated), and a stretched lane change ramps to it and
ends on it rather than on the centre; a backend that cannot keep one (SUMO)
warns once and drives on the centre. An externally driven ego keeps its own
place in the lane and a pedestrian walks its own way: both are warned of and
left as they are. In follow or position mode the trajectory itself says where
in the lane the entity goes, and `lane_offset_m` is refused.

### Who drives in follow and position modes, and when it ends

For the length of the run the action is the entity's only driver. A vehicle is
taken back from the [traffic backend](traffic_backends.md) first
(`TrafficBackend.release`); an ego driven by an external stack (Autoware, a
driver policy) is refused, because two authorities on one vehicle is not a
scenario anyone wrote: it moves nothing, with one warning, and its run ends as
an arrived one does (at once, or when its `until` holds).
An entity with no actor yet (a mesoscopic one its backend keeps out of the
world) is waited for, with one warning a run, and the run begins on the first
tick it has one.

The action stays `runningState` until the entity reaches the end of the
trajectory: the last vertex's time with a timing, the end of the path without
one (never, for a closed trajectory), within `ARRIVAL_TOLERANCE_M` (1 m) of it
in `FOLLOW` mode. A timed path that ends at rest -- a brake check's, 2 s of
braking that stops a few metres on -- lasts its time in `FOLLOW` mode too: a
vehicle that reaches its end early stands there on the brake until the last
vertex's time. Then a vehicle is braked to a stop and a walker stood still
where the trajectory ended. In `POSITION` mode the vehicle stands at the end,
its velocity zeroed. In `FOLLOW` mode it is braked on its own brakes (full
brake, no throttle, steered along the path's last heading: pure pursuit of the
line its last metre runs on, extended, rather than the follower's last steer,
which a plan that ends at the end of the path makes a correction spike), on
every tick until it is at rest (below
0.1 m/s), and the run ends once it is: braked from the speed it arrived at, it
stops a little past the end, `v²/2a` on (about 4.5 m from 8 m/s at the 7 m/s²
of the unit tests' MKZ), rather than stopping dead in one tick. On full brake,
unless the run has an `end_deceleration` (m/s²): then it is braked no harder
than that, on the brake the vehicle's powertrain model gives for it, scaled
tick by tick by how hard the last one actually slowed it, and stops `v²/2a`
on at that `a`, at rest once below `a × tick` (the full brake it is then
left on takes no more off in its last tick). A declarative
scenario gives every road user's run the bound its document sets for that
kind of road user, the max of its `<kind>_decel_max_mps2` parameter (the
same bound the STL driver is told other road users brake within); a kind
with no such bound is braked on full brake. A vehicle that
does not come to rest (pushed, or its speed noisy) ends its run all the same,
left on the brake, with a warning: on full brake after
`max(2 s, v0 / 3 m/s² + 1 s)` of braking from the speed `v0` it arrived at;
within a bound `a`, after `v0 / min(a, full) + 2 ticks`, the time to stop at
the least its brake gives (`full` the least its full brake gives, by the
powertrain model), a tick on the model's brake before the correction and the
tick that reads it at rest. While it brakes there the run still
holds the vehicle's movement domain, but yields it: an action that fires to
command the vehicle takes it over without `overrides` (no
`ControlConflictError`), and the run ends as an arrived one does -- through
`endTransition`, then `completeState`, or `standbyState` again with
`once=False` -- the vehicle left on the brake for the newcomer and not handed
back to traffic. A
`FollowSpeedAction` finds no run under way to retime then.
Pass `until=` to end it on a condition of your own.
One that ends the run before the entity reaches the end is OpenSCENARIO's stop
transition, as an override is: a vehicle is braked where it is and handed back
to its traffic backend (`resume_traffic`) on that tick, a walker stood still.
A `POSITION` vehicle is handed back at a standstill (its velocity zeroed); a
`FOLLOW` one at the speed it has, with the brake applied: what it does from
there is for the backend and the action taking over to say (a TrafficManager
drives it at its own target speed, or the one it is given), and a backend that
does not drive it leaves it on the brake. One that holds only after the end --
while a `FOLLOW` vehicle is still braking there included -- leaves the entity
held there.
`stop_at_end=False` (an extension) leaves a vehicle moving as it arrived instead
-- in `POSITION` mode with the last segment's velocity -- for an action that
hands it straight back to traffic, as the adversarial actions do
(`resume_traffic`).

A vehicle driven in `FOLLOW` mode is steered by pure pursuit from its rear
axle (`rear_axle_offset`), with its own wheelbase (from its wheels'
positions, when no `control_config` is given), at least 2.5 m ahead
(`FOLLOW_MIN_LOOKAHEAD_M`; a policy's plans are pursued 4 m ahead), along
the rear axle's own track: where the axle runs, on its times, trailing the
origin as a trailer does its hitch while the origin keeps to the path. So
the origin keeps to it: steered from the origin with a 2.8 m wheelbase, a
car cut a junction's corners by half a metre, and with its rear axle on the
origin's path the origin ran 0.1-0.17 m outside an 8 m corner.

A vehicle driven in `FOLLOW` mode brakes for a walker in its way, as the
TrafficManager would. `stop_for_walkers=False` (an extension; the card's *Stop
for walkers*) drives it on along its path whatever is in its way: a test's
driving robot, which a synchronisation check runs into its target on purpose
(Euro NCAP's `vut_reacts=0`), at its speed, whatever drives the traffic.

`RoutingAction` routes an entity that is in the scene; it does not bring one
in or take it out (`appear_on_start` and `hidden_outside_trajectory` are gone
from it as of 1.0).  A road user that enters a recording late is spawned
hidden and brought in by a `SpawnAction` (the `spawn` card): put on its place,
physics on, facing its heading, moving at `speed`; its routing card is
triggered on the spawn card completing.  Triggered
by a `RouteProgressCondition` it enters when the ego has come as far as it had
when the road user was first seen; a `PlaceClearCondition` on the same place
in its trigger waits for the place to be clear, and `shift_max` lets it take
the nearest clear place further on along its lane once the trigger gives up
waiting.  The run writes a `spawn` record to the
[trajectory log](trajectory_log.md) on the tick it is brought in (a prop the
action adds has none).  One that leaves early is removed by a `DespawnAction`.

Where the routing card then starts depends on its mode.  Only in `driver`
mode does it start **where the entity stands**: at the nearest point of its
path within 6 m, so a spawn moved along its lane by `shift_max` starts its
route there.  `position` and `follow` follow the trajectory's **clock**
instead, whatever the spawn did.  With `time_domain: absolute` the clock is
the scenario's: `position` places the entity at its pose for the current
time, and `follow` drives it to keep that time, so a spawn delayed by its
clearance condition is put (or driven) down its track to where the
recording has it by then -- the trajectory's start is not where it enters --
and `position` does not keep the clear place `shift_max` found either.  With
`time_domain: relative` the clock starts when the action does: triggered on
the spawn card completing, with a `time_offset` that moves its own first
vertex's time to `0`, it starts at the beginning of its trajectory however
late the spawn was, and runs that much behind the recording from there.

`TrajectoryRun` itself -- the engine of `position` and `follow`, which
`StalledObjectAction` (see [Adversities](adversity.md)) runs with it -- still
keeps an entity out of the world outside its trajectory's times
(`hidden_outside_trajectory`, `position` mode with a time reference).  The
action runs before the world ticks (its default phase) and what it places is
observed after, so such an entity is first observable **one tick after** its
first vertex is due, and last when its last vertex is due: from `t0 + dt` to
`t_end`, `t0` and `t_end` those vertices' scenario times and `dt` the tick.

Vertices may also be placed against a logical scenario's *route*
(`RouteLanePose`, `RouteOppositePose`, `RouteCrossingPose`,
`RouteCrosswalkPose`, `RouteRoadsidePose`; `path_source: route` in a
document) -- see [Logical Scenarios from Routes](logical_scenarios.md).
Between two route poses on lanes that following lanelets join, the resolved
path follows those lanes (a point every 2 m along their centrelines, the
offset moving evenly), not the straight line: `resolve_trajectory` inserts
the points, facing along the path, when the trajectory is open and no vertex
departs on a time or a condition. The `ResolvedTrajectory` records where the
written vertices went among them (`vertex_points`), so `vertex_distance` and
`at_vertex` still take a vertex's index as written -- a route's waypoints,
its goal and its pace marks are the vertices written, not the inserted
points (`point_distance` takes an index among every point).

### Speed profiles: accelerating and braking along the path

A route that no waypoint time or condition paces -- `time_reference=None`
(`time_domain: none`), no `advance_conditions` but times -- goes at one
speed in `follow` and `position` mode: `speed` (`speed_ms`), or the speed
the entity has when the run starts. Two things change that speed
deterministically, at a rate you set, which is what a test protocol such as
Euro NCAP's asks of its targets (a lead car braking at -4 m/s² to a
standstill, a crossing car pulling away at 2 m/s²):

- **`acceleration`** (m/s², > 0; `acceleration_mps2` on the card) on the
  `RoutingAction` ramps the pace from **`initial_speed`** (m/s;
  `initial_speed_ms`; default: the speed the entity has when the run starts,
  so a car spawned at a speed keeps it as its start) to `speed`, up or down,
  instead of stepping to it. `initial_speed` needs `acceleration`; both are
  refused in `driver` mode (the driver keeps its own acceleration), with a
  time reference or with waypoint conditions (their pace is not a speed).
  Unset, the run goes exactly as before.
- **`FollowSpeedAction(entity, target_speed_ms, rate_mps2)`** -- the
  **Change Path Speed** card, `type: follow_speed` -- retimes the run under
  way from the moment it fires: from the speed the run's profile has then
  (not the speed measured on the vehicle, so the profile is the same on
  every run) to `target_speed_ms` at `rate_mps2`, then held. `0` stops the
  entity **on its path** and holds it there; the routing run goes on, still
  the entity's driver, until its own `until` (or the scenario's end) --
  nothing is handed back to the TrafficManager. Trigger it on anything:
  `elapsed_time`, `time_headway`, `route_progress`, an `action_state` held
  for a while. It takes no control domain itself (the routing run keeps the
  entity's), so it never conflicts with the run it retimes. On an entity no
  such run drives -- none, one in `driver` mode, one paced by times or
  conditions, one not begun yet -- it warns, saying which, and changes
  nothing; the validator warns about such a card too.

The profile (`actions._speed_profile.SpeedRamp`) is exact on the scenario
clock: from its start `t0` at `v0` the speed changes by `rate` every second
to `v1`, reached after `T = |v1 - v0| / rate`, so the distance `τ` seconds
in is `v0 τ ± ½ rate τ²` during the ramp and `(v0 + v1) / 2 · T + v1 (τ - T)`
after it. How each mode follows it:

| Mode | How | Accuracy |
|---|---|---|
| `position` | Placed every tick at the profile's distance (integrated exactly over each tick), with the profile's velocity. | Exact, to the float32 of CARLA's velocity. A retime on a tick the routing action already stepped re-takes that step, so the result does not depend on which ticks first. |
| `follow`, a vehicle | The controller (`TrajectoryFollower`, `time_indexed`) is handed a plan stamped with the profile -- every metre and every 0.1 s of the ramp -- measured from where the vehicle was as the profile began, so the plan's speed, its acceleration (fed forward) and how far the vehicle lags the profile (the position term) all reach the pedals. Once a stopping profile is at rest and the vehicle has slowed below 0.3 m/s (or come within 0.3 m of where the profile stands), it is held on the brake. | The vehicle's own powertrain and brakes, physics on (no teleport, no `set_target_velocity`). On the simulated MKZ of the unit tests (its powertrain model, 20 Hz): braking at -4 m/s² from 20/50/80 km/h reaches the rate within 0.1 s, holds a mean 3.9-4.0 m/s², and stops 0.1-0.2 s after the profile, within 0.2 m of where it stands (the last few tenths of a m/s taken off on the brake hold); pulling away at 2 m/s² keeps within 0.1 m/s of the profile while the powertrain can give it (up to about 6.5 m/s on the MKZ), within 0.7 m/s overall, and makes up what it lagged with a small overshoot (0.2 m/s) that settles in a few seconds. In CARLA expect the same shape, give or take a vehicle's brake and engine model: check a protocol's tolerances on a run's trajectory log. |
| `follow`, a walker | Walked at the profile's speed every tick (`WalkerControl.speed`). | CARLA's walker controller takes the speed as given, up to what it can walk. |

```python
from autoware_carla_scenario import (
    ElapsedTimeCondition, FollowSpeedAction, RoutingAction, RoutingMode,
)

# A crossing car pulls away from a standstill at 2 m/s² to 20 km/h, then
# keeps it (CCCscp); a lead car is braked at 4 m/s² to a standstill 5 s in
# (CCRb), and stays stopped on its path.
self.register_pre_tick(RoutingAction(
    "crossing", trajectory=crossing_path, mode=RoutingMode.FOLLOW,
    speed=20.0 / 3.6, initial_speed=0.0, acceleration=2.0, label="cross"))
self.register_pre_tick(RoutingAction(
    "lead", trajectory=lane_path, mode=RoutingMode.FOLLOW, speed=50.0 / 3.6,
    label="lead_drive"))
self.register_pre_tick(FollowSpeedAction(
    "lead", target_speed_ms=0.0, rate_mps2=4.0,
    condition=ElapsedTimeCondition(5.0, label="t5"), label="lead_brakes"))
```

In a document the numbers are plain fields, so a sweep (or a parameter) can
vary them: a robustness layer's ±2 m/s² on the rate is a different
`rate_mps2`. A CCRb-style logical scenario is written out in
[Logical Scenarios from Routes](logical_scenarios.md#braking-and-accelerating-targets).

### Arriving together: timing a road user to reach its point when another reaches its own

A crossing car that must be at the conflict point exactly when the ego is, a
pedestrian who must step out in front of the ego at a set place however fast
the ego comes: what such a test fixes is *where* two road users are at one
moment, not when the scenario started. **`ArriveTogetherAction`** -- the
**Arrive Together** card, `type: arrive_together` -- times an entity that a
`RoutingAction` in `follow` or `position` mode drives along a path (no time
reference, no waypoint conditions) so it reaches its point when its
**partner** (the ego by default) reaches the partner's, predicted from the
partner's actual progress. It retimes the run as `FollowSpeedAction` does --
only how fast the entity goes along its path, never where (no routing, no
lateral change) -- claims no control domain (no conflict with the run,
nothing handed back to traffic), and is re-planned on every tick.

**Each tick, until the steady state.** The partner's time of arrival is the
distance it has left to its point over its speed: the distance it has
covered towards its point over the last 0.5 s, over that time (its position
carries none of the noise a velocity read once a tick does; the mean of its
velocity readings over the window while the window is shorter than 0.2 s, or
where the two differ by more than 20 %, a jump in the measured distance).
That distance is
measured along the scenario route (route s) for the ego in a scenario with a
route search; along its path for a partner a path run drives; otherwise in a
straight line (negative once the point is behind it). A partner below
0.1 m/s has no time of arrival: the entity's pace is left as it is until the
partner moves. The entity's distance is along its own path (to where its
point projects onto it), its speed the run's pace. The pace is then planned
to cover that distance in that time within `max_acceleration_mps2`,
`max_deceleration_mps2` and `max_speed_ms` (`actions._arrival_plan`):

- with a final speed, **one ramp to it at the gentlest constant rate that
  arrives on time, then the final speed held** (a ramp of `t` s from `v0` to
  `vf` covers `vf T + (v0 - vf) t / 2` in `T`, so
  `t = 2 (D - vf T) / (v0 - vf)`);
- where that ramp would not end in time (the entity has time to spare),
  **the speed held, then the ramp to `vf` at the full rate started at the
  latest moment**: held `w` s, then `ta = |vf - v0| / a` s at the limit
  `a`, it covers `vf T + (v0 - vf)(w + ta / 2)`, so
  `w = (D - vf T) / (v0 - vf) - ta / 2` in closed form, and the ramp starts
  exactly `w` s from now -- between two ticks if that is when it falls --
  not on the tick before or after;
- where neither fits (the rate limit is too low), ramps at the limits about
  a cruise speed `vc` -- to it, hold it, to `vf` on arrival (`vc` by
  bisection: the distance covered grows with `vc` wherever both ramps fit);
  the cruise turns into the previous profile, so the two agree;
- without a final speed, a ramp at the limit to the speed that arrives on
  time, then held: the least change of speed.

Only the first ramp of each plan is applied before the next tick re-plans it,
which closes the loop on the partner: a partner that speeds up or slows down
is followed. **The plan in force is kept** while it still predicts the
entity's arrival within half a tick of the partner's, ends at the final
speed and is still the run's pace: re-planned on every reading, a plan
answers the noise in the partner's speed with a brake and a ramp the limits
cannot undo in time (an entity a little ahead is slowed gently, one a little
behind cannot go beyond its limit) -- and arrives late every time. For the
same reason, with a steady state by time the last ramp at the full rate may
end up to two ticks into the steady state (the point after it is still
reached on time): an entity a hair ahead of a launch at its limit waits a
moment instead of braking. A plan of `start: hold` not launched yet is made
again every tick all the same: that only moves the launch (the speed stays
as it is until then), so the entity pulls away at the moment the latest
reading gives.

**`start`.** `ArrivalStart.GENTLE` (default) prefers the gentlest ramp now,
as above. `ArrivalStart.HOLD` (card: Start `hold`) prefers the second
profile: with a final speed the entity **keeps its speed -- stands, from
rest -- and changes to the final speed at the full rate
(`max_acceleration_mps2` up, `max_deceleration_mps2` down) at the latest
moment that arrives on time**. That is how a Euro NCAP crossing target
launches: give `max_acceleration_mps2` its run-up acceleration and it keeps
that acceleration wherever it stands, its run-up taking up the rest. (A
target stood exactly its run-up and steady phase before its point launches
the same way with either.)

**Final speed and steady state.** `final_speed_ms`, or the partner's speed
plus `final_speed_delta_ms`, or times `final_speed_factor` (read every tick
until the steady state, then kept), clamped to `[0, max_speed_ms]`. With
`steady_state_time_s` the steady state begins once the partner's time of
arrival is that short; with `steady_state_distance_m`, once the entity is
that near its point. The plan before it aims at where and when the steady
state begins. From then on the entity holds its final speed to its point
**whatever the partner does**: Euro NCAP's "assuming no system reaction" --
the ego braking after that point (its AEB working) does not slow the target.
A steady state needs a final speed.

The speed held is the final speed **trimmed by at most 1 %** so the entity
arrives exactly when the partner is predicted to as the steady state begins:
the plan before it is kept inside its half-tick dead band (and its last ramp
may overrun), so the steady state begins a fraction of a tick early or late
-- up to 0.025 s at 20 Hz, a quarter of a metre at 40 km/h -- an error the
final speed held exactly would carry to the point. The change to the trimmed
speed is spread over 0.5 s (half the time left at most; at the limit rate
for a final speed not reached yet). 1 % over a 4 s steady state absorbs
0.04 s; at 40 km/h it is 0.4 km/h, inside Euro NCAP's speed tolerance.

**Least speed.** `min_speed_ms` (default none) is the least pace the plan
asks for: **an entity that would be due late still speeds up** (to
`max_speed_ms`), **but one that would be early holds `min_speed_ms` and
arrives early** rather than slow down -- to a standstill, if need be -- to
wait for its partner. That is for a road user the test gives a speed: a car
approaching in the adjacent lane at its speed, which the ego has to yield to
when it comes early, should not stop behind an ego that stopped to yield and
then surge after it as it moves off (a mutual wait). **Early, it still
arrives at its final speed.** With a final speed, an entity at or above
`min_speed_ms` counts as early when it would be early even going as slowly
as it may: down to `min_speed_ms` at the full rate
(`max_deceleration_mps2`), held, then up to the final speed at the full rate
(`max_acceleration_mps2`) as late as still reaches it at its point -- or
where its steady state begins. That is then its plan: the last ramp is
placed against the distance left, not the partner's time of arrival, so the
entity is never braked partway up it, and it arrives early at its final
speed (where the distance is too short to slow all the way to
`min_speed_ms`, it slows less far). **Its steady state still begins**: by
`steady_state_distance_m` as usual, and by `steady_state_time_s` as soon as
it is no further from its point than the final speed covers in that time --
not only once the partner's time of arrival is that short. An early entity
holds the final speed itself in its steady state, untrimmed: it has no
arrival time to trim it to. It is said once
(`... holds min_speed_ms ... m/s`), not warned about as a plan that cannot
reach its point. It is at most `max_speed_ms` and, when both are given,
`final_speed_ms`; a final speed relative to the partner's is raised to it,
and the steady state's trim does not go below it. It bounds only what the
plan asks for: an entity slower than it -- spawned at rest, or slowed by
another card -- is never slowed further, and is brought up to it as the plan
ramps (with `start: gentle` from rest, at the gentlest rate to its final
speed that arrives on time; with `start: hold`, it stands and launches at
the full rate at the latest moment). Spawned (or set going by its *Set Goal*
card) at `min_speed_ms` or above, it is never below it. While the partner
stands the pace is left as it is, as without it.

**Lead time.** `lead_time_s` (seconds, default 0) has the entity arrive
that long **before** its partner reaches its point (negative: **after** it).
It is a time, not a distance: every tick the entity's own time of arrival is
the partner's -- its distance left over its measured speed -- less the lead,
so a partner that slows down is still led (or followed) by the same number
of seconds. The steady state then begins once the entity's own time of
arrival is `steady_state_time_s`. A standing partner still has no time of
arrival, so the pace is left as it is until it moves. When the lead is
longer than the partner's time left (a partner that sped up, or a card
triggered late), the entity is already due: it goes as fast as its limits
allow (towards its final speed, when it has one), late, warned about once.
With a negative lead the partner's time of arrival turns negative once it is
past its point, and the entity arrives `-lead_time_s` after it.

**End.** Over when the entity reaches its point: within `tolerance_m` of it
along its path, or past it. The routing run goes on at the pace it was left
at (the final speed, say), until its own end. It is also over, with a
warning, when the partner reaches its point (within `partner_tolerance_m`, or
past it) before the steady state and before the entity arrives -- they did
not arrive together; with a negative `lead_time_s`, once the entity is due
too, `-lead_time_s` later -- and when the run cannot be retimed (a timed
run). A point the limits cannot meet (too far for the time, too near even
waiting at a standstill, a ramp that does not fit) is flown at the limits,
best effort, and warned about once the plan has been short for a second.
So is a final speed the full-rate ramp to it does not reach by the point,
even where the entity still arrives on time: from rest with 9 m to go in
3 s, `final_speed_ms` 10 and `max_acceleration_mps2` 2, it ramps at the
limit and arrives on time at 6 m/s, as near the final speed as its limits
allow, and the warning (`cannot reach its final speed ...`) names the final
speed and the one it arrives at. The speed is judged by the distance left,
`sqrt(v^2 +- 2 a d)`: the ramp runs at the limit right to the point, on
through a steady state too, whenever the entity gets there -- so a final
speed reached within the steady state, or by an entity a little early or
late, is not warned about. A steady state begun still ramping to its final
speed is checked as it begins, so one that begins at once is warned about
too. Not warned about either: a ramp that ends within a tick of the time
(with `steady_state_time_s`, plus the two ticks it may overrun into the
steady state), so the last tick, with a sliver of the change left; a miss of
0.1 m/s or less; and, with a steady state, one within its 1 % trim. That
check runs on a ramp that does not fit in the time, once it has been short for
a second or as a steady state begins; every other final speed missed is
warned about as the run ends (`did not reach its final speed ...`, naming the
final speed and the one it arrives at, #4513). That speed is the one the run
is paced at as it passes its point, from the pace the action last gave it --
back from where the entity is once it has passed the point, on to the point
from within `tolerance_m` of it or from where it is when its partner gets
there first -- so it is exact whatever the plan: a ramp that fits but leaves
the entity within the 0.5 m arrival slack of its point (on a final speed of 0,
passing it still moving at up to about `sqrt(2 a 0.5)`), a plan held up by
`min_speed_ms` that arrives early and above its final speed (said as early
too, and the warning says it was held, in a steady state as well), a run
shorter than a second. The one exception is a run left on a ramp to a
standstill that ends short of the point: the entity stops there, and the
warning says how far short (`it stops about N m short of it`) instead. In
`follow` mode it is the speed of the paced profile, not the vehicle's
measured speed, so only approximately the speed the vehicle passes its point
at. The warning says why: a ramp to the final speed not over yet, or, where
the ramp the run was left on aims elsewhere (a plan braking because the
entity is early, say, or one cut short as the partner arrives first), the
speed the run was left ramping to or holding as the action ended, or held at
before a `HOLD` launch not begun yet. "Held at `min_speed_ms`, it arrives
early" is said only of an entity that arrives, not of one found due with its
partner there first. The
same misses are let pass: what the ramp at the limit gains in a tick, 0.1
m/s, and with a steady state its 1 % trim. A run something else retimes is
not judged. An entity no
path run drives yet is waited for (said once); one whose run ends before it
arrives ends the action, said.

**The points.** `meet=MeetingPoint.POSITIONS` (default): `position` (the
entity's) and `partner_position`, any position a trajectory vertex takes,
placed once as the action fires -- a route pose (map independent), a
Lanelet2 pose, a CARLA world pose. A point off the entity's path counts
where it projects onto the path (more than 3 m off is warned about).

`meet=MeetingPoint.PATHS_CROSS`: the action finds them, on its first tick
with the entity's run under way and the partner in the scene. The point `C`
is where the partner's path -- the ego's: the scenario route's reference line
from where the ego is; another entity's: the path its own path run drives
it along; else the straight line ahead of it -- **first crosses the entity's
path**, ahead of both (paths that never cross meet where they come closest,
anywhere along either -- a partner's path ending 1 m short of the entity's
meets it at the entity's point nearest that end -- with the gap warned about;
where they run side by side, at the first such point along the partner's
path). On a vertex of either path, `C`'s heading there is the segment
arriving at it.
That is the conflict point of a turn across a junction, which no route pose
names on every map: the ego's path through the junction is a curve. Three
offsets place the points about `C`:

| Field | Meaning |
|---|---|
| `partner_reference_ahead_m` | The partner's point is this far before `C` along its path: its reference point (its front bumper -- half its length ahead of its origin) reaches `C` as it arrives. |
| `across_partner_m` | The entity's point lies this far to the partner's **left** of `C`, measured square to the partner's heading at `C` (negative: right) -- Euro NCAP's impact location `(p / 100 - 0.5) * vut_width`. The entity's path moves the point `u sin θ` across the partner per `u` metres along it, θ the angle from the partner's heading to the entity's (positive towards the partner's left), so the point is `u = across_partner_m / sin θ` along the entity's path from `C`; `|sin θ|` is taken as at least 0.2 (about 11.5°): a shallower crossing is warned about. |
| `actor_reference_ahead_m` | Then this far back along the entity's path: the entity's own reference point (a bicycle's front wheel) is the one that arrives. |

These straight offsets are exact for straight paths crossing square. On a
curved partner path -- the VUT turning across a junction -- they are not:
the VUT's front is half a length ahead of its origin along the heading it
has *there*, not along the route at `C`, and an oblique crossing puts the
partner `u cos θ` off. Worked out on a turning test track the impact
lands 6-30 % of the VUT's width off.

`meet=MeetingPoint.REFERENCE_POINTS` (card: Points *Where reference points
meet*) meets by **points on the two bodies** instead, as Euro NCAP defines
an impact: a point on the VUT's front (a fraction of its width) meeting a
point of the target (a car's front corner, a pedestrian's hip, a bicycle's
front wheel), with the VUT's heading at that moment.

| Field | Meaning |
|---|---|
| `partner_reference` | `(x, y)` (card: `{x, y}`) in the partner's body frame: x forward from its origin, y to its **left**, metres. Default `(0, 0)`, its origin. |
| `actor_reference` | Likewise in the entity's body frame. |

On the first tick with the entity's run under way and the partner in the
scene (the partner's path is found as for `PATHS_CROSS`), the action solves
`partner_ref(s_p) == actor_ref(s_a)`: each body posed on its path at path
distance `s`, heading the path's tangent there (smooth along a polyline:
each vertex's tangent the bisector of its segments, blended between them),
its reference point placed in that frame. A vehicle that is driven rather
than placed on its path (any run but a `POSITION` one: its traffic backend,
a policy, `FOLLOW` mode) heads from its rear axle, `r` behind its origin
(`rear_axle_offset`), to its origin, the axle trailing the origin along the
path as a trailer does its hitch (a tractrix): short of a curve's tangent by
its slip angle, about `atan(r * curvature)`, and still turning in out of the
curve. It is posed so: on a junction's 8 m corner a turning car's front is
half a metre off a tangent-headed one's, 20 % of its width. The two reference curves are
sampled every 0.5 m and crossed as polylines, the first crossing along the
partner's path (ahead of both) refined by Newton's method on the exact
poses; reference points that never meet are met where they come closest,
warned about. The two points are then the bodies' origins at `s_p*` and
`s_a*`, and the action times them as for any points: the partner reaching
`s_p*` as the entity reaches `s_a*` puts the two reference points together.
No map-fitted constant is needed: the junction path's curve is the route's.
For straight paths crossing square (or obliquely, with no offset across the
partner) the points equal `PATHS_CROSS`'s with `partner_reference_ahead_m =
x_p`, `across_partner_m = y_p`, `actor_reference_ahead_m = x_a`.

`max_acceleration_mps2` (default 3), `max_deceleration_mps2` (6) and
`max_speed_ms` (30) are this framework's own: a plan needs limits, which
the points and speeds alone do not give. Give a pedestrian a `max_speed_ms`
it can walk or run.

In OpenSCENARIO terms this is the `SynchronizeAction`; its attributes map so:

| OpenSCENARIO XML | Here |
|---|---|
| `masterEntityRef` | `partner` |
| `TargetPositionMaster` | `partner_position` |
| `TargetPosition` | `position` |
| `targetToleranceMaster` | `partner_tolerance_m` (along the partner's path, not a circle) |
| `targetTolerance` | `tolerance_m` (along the entity's path, not a circle) |
| `FinalSpeed/AbsoluteSpeed@value` | `final_speed_ms` |
| `FinalSpeed/RelativeSpeedToMaster` (`delta` / `factor`) | `final_speed_delta_ms` / `final_speed_factor` |
| `TargetTimeSteadyState@time` | `steady_state_time_s` |
| `TargetDistanceSteadyState@distance` | `steady_state_distance_m` |
| -- | `min_speed_ms` (this framework's, like the limits) |

```python
from autoware_carla_scenario import (
    ArriveTogetherAction, MeetingPoint, RoutingAction, RoutingMode,
)

# A crossing car on a straight path through the junction, standing until
# timed: it arrives at the ego's path when the ego does, its front 2.4 m
# past its origin meeting a point 0.45 m left of the ego's centre line, the
# last 3.5 s at 20 km/h whatever the ego does then.
self.register_pre_tick(RoutingAction(
    "crossing", trajectory=crossing_path, mode=RoutingMode.FOLLOW,
    speed=0.0, label="cross"))
self.register_pre_tick(ArriveTogetherAction(
    "crossing", meet=MeetingPoint.PATHS_CROSS,
    final_speed_ms=20.0 / 3.6, steady_state_time_s=3.5,
    max_acceleration_mps2=2.0, partner_reference_ahead_m=2.4,
    across_partner_m=0.45, actor_reference_ahead_m=2.4, label="cross_sync"))
```

```python
# A pedestrian crossing the road a turning VUT enters, its hip (0.1 m ahead
# of its origin) meeting the VUT's front at 25 % of its width from its right.
self.register_pre_tick(ArriveTogetherAction(
    "walker", meet=MeetingPoint.REFERENCE_POINTS,
    partner_reference=(4.6 / 2, (25 / 100 - 0.5) * 1.9),
    actor_reference=(0.1, 0.0),
    final_speed_ms=5.0 / 3.6, steady_state_distance_m=4.0,
    start=ArrivalStart.HOLD, max_acceleration_mps2=0.96,
    max_speed_ms=2.5, label="walker_sync"))
```

Logical scenarios (a Euro NCAP CCCscp-style crossing car, a CPNA-style
pedestrian, a CPTA-style pedestrian on a turning VUT's exit road) are
written out in
[Logical Scenarios from Routes](logical_scenarios.md#arriving-together-timing-a-road-user-to-reach-its-point-when-another-reaches-its-own).

### Backing up: `ReverseAction`

A vehicle backing out in front of or behind the ego -- out of a parking
space, a driveway, or back along its lane -- is a **Reverse** card
(`type: reverse`; `ReverseAction(entity_name, distance, speed, ...)`). It
backs the vehicle up `distance_m` metres at `speed_ms` m/s (both above zero)
from where it stands when the card fires, and the card ends once the
distance is covered. The vehicle keeps facing the way it faced: it travels
backwards and does not turn round.

```yaml
- id: car_backs_out
  type: reverse
  actor: car
  params: {distance_m: 8.0, speed_ms: 1.5}
  trigger:
    type: entity_distance
    params: {source: car, target: ego, rule: less_than, distance: 25.0}
```

The path is, by `path_source`,

- `lane` (the default): back along the lane the vehicle is on, through the
  lanelets before it (the lane that leads in, as a lane-relative vertex with
  a negative `ds` goes), a vertex every metre so it keeps to a bend, at the
  vehicle's own offset from the centreline and its own heading to the lane:
  a vehicle standing angled to its lane stays as angled all the way back. A
  vehicle facing against its lane (a one-way road or parking aisle, stood
  the wrong way round) backs the way the lane goes, still against the way it
  faces. `distance_m` is measured along the path the vehicle takes -- at its
  offset, so round a bend it is not the centreline's distance. A lane that
  ends behind the vehicle short of it is an error when the card fires,
  saying how far back the lane ends and how much of `distance_m` is left;
- `vertices`: from where the vehicle stands through the map-frame points
  `vertices` lists (`x, y[, yaw]`, straight legs between them), in order --
  out of a parking space onto the road. The points are to lie behind the
  vehicle: a first point ahead of it (the first leg within 90 degrees of the
  way it faces) turns it round, and the run warns so. A point with a `yaw` is where the
  vehicle faces that way (the lane's, at the last point), and it turns
  towards it along the way; a point without one faces away from the way the
  path goes there. The path is cut at `distance_m`; one shorter ends the run
  at its end, with a warning.

```yaml
# Back out of a bay beside the road, ending in the lane facing along it.
- id: car_leaves_bay
  type: reverse
  actor: car
  params:
    distance_m: 9.0
    speed_ms: 1.2
    path_source: vertices
    vertices:
    - [81240.0, 50120.0]
    - [81244.0, 50114.0, 1.57]
```

It is a trajectory run in `position` mode, as a `position` route is: the
vehicle is placed along the path every tick at the speed, its velocity
pointing backwards, with its controls in reverse gear (`reverse=True`, no
throttle, no brake) and its reverse lights (CARLA's
`VehicleLightState.Reverse`, the other lights as they are) on. The
controller behind `follow` mode drives forward gear only, so the vehicle is
not driven backwards on its own pedals. At the end it stands there with its
velocity zeroed, on the brake, out of reverse, its reverse lights back as
they were before the card (off, unless something else had them on). An
`until` condition (Python) or another card overriding it ends the run
sooner, and the vehicle is stopped and handed back to its traffic backend, as
a route's is. A repeating card (`once: false`) starts each run from where
the vehicle then stands. It is for a vehicle: a pedestrian is refused (a
document error, and at run time one warning), and so is an ego its own
stack drives. With `path_source: lane`, vertices written in the card are
ignored, and the validator warns so.

Its run is paced by its speed, as an untimed `position` route's is, so the
cards that retime such a route retime it too: a **Change Path Speed** card
(`type: follow_speed`) ramps its pace to another speed, or to 0, which stops
the vehicle where it is on its path and holds it there (the card then runs
until its `until`, or the end of the scenario, since the distance is never
covered); an **Arrive Together** card (`type: arrive_together`) times it to
reach its point when its partner reaches its own. See
[Speed profiles](#speed-profiles-accelerating-and-braking-along-the-path).

### Turning round mid-block: `UTurnAction`

A vehicle that turns round in front of the ego on a straight road, across
the centre line into the lane running the other way, is a **U-Turn** card
(`type: u_turn`; `UTurnAction(entity_name, speed, ...)`). It turns the
vehicle round at `speed_ms` m/s (above zero) from where it stands when the
card fires, and then drives it on along the opposite lane for
`distance_after_m` metres (default 10; 0 stops it as the turn ends), where
the card ends.

```yaml
- id: car_turns_round
  type: u_turn
  actor: car
  params: {speed_ms: 3.0, distance_after_m: 15.0}
  trigger:
    type: entity_distance
    params: {source: car, target: ego, rule: less_than, distance: 30.0}
```

The path is laid when the card fires:

- the **opposite lane** is the lane running the other way next to the
  vehicle's road, abreast of it -- the one sharing the outermost
  same-direction lane's bound, else one just beyond it (what a route
  search calls the opposite lane). So it is on the left in right-hand
  traffic and on the right in left-hand traffic, as the map has it, and the
  turn goes that way. A vehicle in an outer lane of a multi-lane road turns
  across the same-direction lanes between it and the centre line too;
- the **turn** runs from the vehicle's pose -- exactly where it stands,
  facing the way it faces, so it does not jump -- to the point of the
  opposite lane's centreline abreast of it, facing the way that lane goes:
  two arcs of one radius towards the opposite lane, with a straight leg
  across between them (Dubins' LSL path, RSR in left-hand traffic). Its
  curvature is never more than `1 / radius` (up to its last vertex,
  snapped onto the end point). With `radius_m` left out the radius is the
  largest that fits: on a straight road, a half circle whose diameter is
  the distance from the vehicle to the opposite lane's centreline (1.75 m
  from the middle of one 3.5 m lane to the other's). That default is
  kinematic: a real car turns no tighter than about 5 m, so it could not make a 1.75 m turn round -- it would need a
  three-point turn, which this card does not make. A smaller `radius_m`
  adds the straight leg; a larger one does not fit, since turning round at
  a radius takes twice it across, and is an error when the card fires,
  giving the largest radius that fits there (a given radius within 1e-6 of
  it, relative, is taken as it). No radius, given or the default, is under
  1 m (`MIN_RADIUS_M`): a `radius_m` under it is a document error, and a
  road where the largest that fits is under it has no room to turn round;
- **after the turn** the vehicle goes on along the opposite lane's
  centreline, through the lanelets that follow, for `distance_after_m`.

When the card fires it is an error, saying why, for a vehicle

- on a lanelet that is no road (a crosswalk, a walkway, a bicycle lane, a
  shoulder or a parking space);
- in a junction: this card turns round mid-block (a **Turn at Junction**
  card with `direction: u_turn` turns round in one, below);
- not running along its lane: its heading more than 45 degrees
  (`MAX_LANE_HEADING_DEG`) off its lane's -- one across the road, or the
  wrong way round on it;
- on a one-way road: no lane runs the other way beside it;
- whose road's two directions are parted by a barrier (a `curbstone`,
  `road_border`, `fence`, `guard_rail` or `wall` linestring, as the bound
  they share or across the gap between them) or by a median: a gap
  between the two lanes' facing bounds wider than 0.5 m
  (`MAX_OPPOSITE_GAP_M`);
- whose opposite lanelet overlaps its own -- a two-way car-park aisle or
  driveway mapped as two lanelets over one another, one each way, as the
  fixture map has them: the opposite lane's centreline, abreast of the
  vehicle, lies inside the vehicle's own lanelet -- or whose road leaves no
  room to turn round: the opposite lane's centreline less than the
  vehicle's width (its bounding box's, else 2 m,
  `DEFAULT_VEHICLE_WIDTH_M`) or twice `MIN_RADIUS_M` from the vehicle;
- whose turn would leave the road: the road ends, narrows, or its median
  opens, within the turn. The lane, gap and barrier checks above are made
  abreast of the vehicle only; the path is checked for the rest. The turn
  -- its arcs and its straight leg, looked at every 0.1 m
  (`OFF_ROAD_STEP_M`) -- is to keep within 0.3 m (`OFF_ROAD_TOLERANCE_M`)
  of a lanelet of the road: the lanes across it abreast of the vehicle,
  both ways, and the lanelets joined to them (before and after them, and
  the ones forking from or merging with those) as far as the turn
  reaches. The message says how far off, and how far ahead;
- whose turn would cross a barrier (the same linestring types) anywhere
  along it, unless the barrier is more than 2 m (`BARRIER_HEIGHT_M`) above
  or below the road there: one on a road over or under it;
- already facing about the way the opposite lane goes (within 90 degrees);
- whose `radius_m` does not fit, or whose opposite lane ends before
  `distance_after_m`.

It is a trajectory run in `position` mode, as a `position` route is: the
vehicle is placed along the path every tick at the speed, kinematically --
however tight the turn, it is not steered on its own wheels. Its turn
indicator towards the turn (the left one in right-hand traffic) is on while
the card runs, and at the end shows what it showed before; the card holds
the vehicle's blinker bits as a **Turn Indicator** card does, so such a
card firing on the same vehicle while it turns conflicts with it unless it
overrides -- and one that overrides ends the whole turn: the vehicle is
stopped where it is, and handed back to its traffic backend, as any
override stops the card. At the end the vehicle stands there with its
velocity zeroed, on the brake, as a **Reverse** card's does. An `until` condition (Python) or
another card overriding it ends the run sooner, and the vehicle is stopped
and handed back to its traffic backend, as a route's is. It is for another
vehicle: the ego and a pedestrian are document errors (at run time the ego
is refused when the action is made, a pedestrian with one warning). Its run
is paced by its speed, so a **Change Path Speed** or an **Arrive Together**
card retimes it, as it retimes a Reverse card's.

### Turning round in a junction: Turn at Junction `u_turn`

A vehicle that turns round in the junction in front of the ego -- its
heading turning by 165 degrees or more, whichever road that leads it onto --
is a **Turn at Junction** card with
`direction: u_turn` (`TurnAction(entity_name, TurnDirection.U_TURN, ...)`,
which makes a `JunctionUTurnAction`; #3608). No traffic backend is asked, as
it is for `left`, `right` and `straight`: the card lays the path itself when
it fires and places the vehicle along it at `speed_ms` m/s (default 3),
then on along the lane it turned round onto for `distance_after_m` metres
(default 10), where it stops and the card ends. The whole path runs at
`speed_ms` from when the card fires, the stretch along the approach lane
included: a card that fires far from the junction crawls there at U-turn
speed, so trigger it near the junction (as below, or with a route-progress
condition).

```yaml
- id: car_turns_round
  type: turn
  actor: car
  params: {direction: u_turn, speed_ms: 4.0, distance_after_m: 15.0}
  trigger:
    type: entity_distance
    params: {source: car, target: ego, rule: less_than, distance: 40.0}
```

The path (`junction_u_turn_plan`) is, from where the vehicle stands:

- along its lane's centreline, straight on at forks, to the **end of the
  approach lane** of the next junction within `search_distance` metres
  (default 200): the U-turn starts there;
- then **through the map's U-turn lanelets** there, where it has them: a
  run of junction lanelets from the approach lane that turns round
  (`MapFeatures.u_turn_paths`). A path turns round when its heading turns
  by at least 165 degrees (`U_TURN_MIN_DEG`) from the end of the approach
  lane, along the chords of its junction lanelets, to the start of the lane
  it leads onto (`path_heading_change`), and by at least 150 degrees net --
  straight from the one heading to the other, in [-180, 180]
  (`path_net_heading_change`; 165 less `U_TURN_NET_TOLERANCE_DEG`, 15): it
  ends within 30 degrees of antiparallel, so a summed turn of up to 210
  degrees (a U-turn curling back in) counts, and a loop does not -- a
  270-degree cloverleaf ramp ends 90 degrees round, a whole turn, or a
  centreline backtracking along itself, where it began. A loop is classed
  by its `turn_direction` tags, as any path that does not turn round.
  Nothing else counts: not its tags, not which road it leads onto, not what
  lies beside it. So a U-turn lanelet round a median of any width, onto a
  staggered lane, from a shifted approach or at a narrowing median is a
  U-turn; so is a hairpin onto a frontage road, and a side road forking
  back by 165 degrees or more (the vehicle does turn round, and the ego is
  kept off it). A road forking back less sharply is a left or right turn.
  Of several paths that turn round, the plan takes one onto the road's own
  other way: onto a lane running back beside the approach lane (as a laid
  turn's must, below) on the side its opposite traffic keeps to, the
  nearest across, then the shortest -- so a U-turn lanelet onto the other
  way wins over a shorter side road forking back on the kerb side; only
  when none runs back beside it, the shortest of them all. A route search
  asks for a junction with one with
  `paths: [{approach: ..., turn: u_turn}]`
  ([Logical scenarios](logical_scenarios.md));
- **else along a laid turn**: from the approach lane's end, facing the way
  it goes, to the lane running the other way abreast of it (what a route
  search calls the opposite lane; on the left in right-hand traffic),
  facing the way that lane goes -- two arcs of `radius_m` and a straight
  leg, the U-Turn card's path (`u_turn_path`), into the junction ahead. With
  `radius_m` left out the radius is the largest that fits, half the
  distance across to the opposite lane's centreline (kinematic: tighter
  than a real car turns); `radius_m` is capped at that: one wider than half
  the distance across is refused (no three-point turn). The opposite lane
  is the one next to the road (`MapFeatures.opposite_abreast`), and it has
  to run back beside the approach lane (`MapFeatures.back_beside_problem`):
  at every point 1, 4, 7 and 10 m back from the approach lane's end -- along
  it and the lanes straight before it, so a short approach lanelet counts
  its road -- the lane (with those straight before and after it) lies
  abreast, not staggered past it, within 15 degrees of antiparallel
  (`U_TURN_EXIT_FACING_DEG`), at least 1 m across (else the lanes overlap)
  and at most 30 m (`U_TURN_ACROSS_MAX_M`), on one side. This check only
  refuses. A turn is not laid across a median wider than a few metres,
  which the map needs a U-turn lanelet for. The turn has to keep
  within 0.3 m of a lanelet of the road -- the lanes across the approach
  lane's end, both ways, and the lanelets joined to them as far as the turn
  reaches, the junction's among them -- and cross no barrier;
- then on along the lane it turned round onto for `distance_after_m`.

When the card fires it is an error, saying why, for a vehicle on a lanelet
that is no road, in a junction already, or not running along its lane
(more than 45 degrees off it); with no junction within `search_distance`
(or the lane ending first); and -- where the map has no U-turn lanelet from
that approach lane, which the message says too, naming a junction lanelet
that turns back by 135 degrees or more but short of a U-turn, or one that
loops round -- with no lane running the other way next to the approach
lane: the message names the lane beyond the median when one runs back
within 30 m, says no lane runs back within 30 m (naming the nearest) when
one does further off, up to 60 m (`U_TURN_FAR_M`), names the nearest lane
running the other way (more than 90 degrees off, measured as the checks
above measure it) and the check it fails otherwise, and calls it a one-way
road only when no lane runs the other way within 60 m; with a lane next to
it that fails a check above, saying which (staggered or tapering away,
not antiparallel -- "a road forking back" when it is 135 degrees or more
off, turning back, but short of antiparallel -- overlapping, too far
across), no room for the vehicle (the opposite lane's centreline less than
its width, or 2 m, across), a `radius_m` that does not fit, or a turn that
would leave the road or cross a barrier; or an exit lane that ends before
`distance_after_m`.

The rest is the U-Turn card's: a trajectory run in `position` mode, the
indicator towards the turn on while it runs, stopped on the brake at the
end, retimed by a **Change Path Speed** or an **Arrive Together** card. It is
for another vehicle: the ego is a document error (and refused when the
action is made), and a route search never gives the ego a way through a
junction that turns round (as above, whatever the median, stagger, taper
or approach length) onto the lane the route goes on along -- onto any lane
after it, for a route that ends in the junction -- whatever its lanelets'
`turn_direction` tags (a U-turn lanelet tagged `left` matches no
`turn: left`). `speed_ms`, `radius_m` and `distance_after_m` are read by a
U-turn only: a `left`, `right` or `straight` card ignores them, and only
their types are checked there, not their bounds.

### When a road user leaves: `DespawnAction`

A route's end is where the road user's recording ends, but its driver does not
know that: a vehicle the TrafficManager drives carries on wherever its traffic
takes it. `DespawnAction(entity_name, condition)` (card **Despawn**, `despawn`)
takes a vehicle or a pedestrian -- never the ego -- out of the world when its
condition holds: the traffic backend lets go of it (and stops protecting it),
the collision log stops listening to it, its actor is destroyed and the entity
is unregistered. A run holding a [control domain](architecture.md) of it -- a
lane change under way, a speed ramp -- is stopped, as an override stops it, and
gives its domains back (#3317). An action still naming it afterwards logs that
once and does nothing (a routing run on it ends); a condition reads it as
absent. The run
writes a `despawn` record to the [trajectory log](trajectory_log.md).

```yaml
- id: npc1_leaves
  type: despawn
  actor: npc1
  trigger:
    type: action_state
    params: {action: npc1_drive, state: completeState}
```

A `driver` route written out as waypoints runs until the entity reaches its
last one, timed or not, so its completion is the moment it arrives.

A road user the ego has left behind for good can leave too: one standing at
least 30 m behind the ego along the road reads, in a trigger,

```yaml
type: any
children:
- {type: action_state, params: {action: npc1_drive, state: completeState}}
- type: all
  children:
  - {type: action_state, params: {action: npc1_drive, state: runningState}}
  - {type: standstill, params: {entity: npc1, duration: 5.0}}
  - type: entity_distance
    params: {source: ego, target: npc1, measure: lane, signed: true,
             rule: less_than_or_equal, distance: -30.0}
```

`signed` in the lane frame measures how far the target is ahead of the
subject along the road, the way the subject faces, negative behind it
(`coordinate.lane_distance.lane_offset`), so it reads the same whether the ego
is moving or stopped. With `edge_to_edge` there, each box's reach along the
way the subject faces comes off (a half length, or a half width for one
square across), as `relative_clearance`'s `free_space` takes it, zero while
the two overlap and keeping its side.

`distance_type: LATERAL` in the lane frame measures across the subject's lane
(`coordinate.lane_distance.lane_lateral`), on the Lanelet2 map. The subject's
lane is one line of lanelets it drives on without changing lanes: ahead of it
straight on (the lanelet tagged `turn_direction: straight`, else the one that
turns least), behind it the one it runs back along (not a left or right turn
in from another road, then the one meeting it most nearly head on -- between
near-parallel lanes merging, an arbitrary one), 200 m each way from the
subject. It is cut, each way, where it has turned more than 135 degrees,
either way, from the way the subject faces -- the turning accumulated along
the lane from the subject, so a subject already on a turn does not see round
the U-turn it leads into -- or where it comes back within 10 m of itself (a
U-turn, round a block). The target is projected onto that line's
centreline, and measured when its lanelet is on the lane there or in a lane
beside it (the routing graph's neighbours of the lanelet it is abreast of,
or the one before or after, which lanes side by side cut at different
places) and does not run the other way. The distance is the difference of
their offsets from the lane's centreline, `signed` to the lane's left
positive, the way it runs. It follows the lane round a bend, where the
entity frame's lateral, across the subject's heading, counts how far ahead
the target is. With `edge_to_edge` each box's reach across the lane (a half
width) comes off, zero while the two overlap across it.

It is measured only where the lane is unambiguous. Where lanelets overlap --
a junction, where turns merge into its exit, a fork's start, where the
branches share it, a merge -- nothing says which of them the subject or the
target is on. Each may be on any lanelet holding it that it runs along --
facing within 20 degrees of the way the lanelet runs there (any segment of
its centreline within 1 m along it, or next to the segment it is beside: a
turn is drawn in few segments; a crosswalk or a walkway runs either way) --
however far it is from the centreline: a car 1 m or 2 m off its own lanelet's
centreline may still be on it, and between two lanes side by side it may be
on either. The subject's lane built from each of its lanelets, with each of the
target's, must read the target, all within 0.3 m of each other. Where either
runs along no lanelet holding it, it is in no lane. Otherwise, or then, the
target is not measured, as along the road for two no chain of roads joins,
and the condition does not hold. That is, unless the subject has a route
([along the subject's route](#along-the-subjects-route)), it is not measured:

- in the lane the other way;
- behind the subject, on the crossing road and the roads that turn in from
  it -- and, ahead, on a road the lane does not go on along: a car that has
  turned off ahead of the subject, onto the crossing road or the other
  branch of a fork;
- where the subject or the target is where lanelets overlap and they do not
  all agree: inside a junction where its turns overlap; at a junction's exit,
  where the turns merging into it overlap (a car behind, or at the start of
  another turn into it, even in the subject's own lane); at a fork's start,
  where the branches overlap (even a car further along the subject's own
  branch); at a merge -- and so nowhere on a lanelet that others overlap
  all along, running its way (551, overlapped by the other left turns 467
  and 392 throughout);
- in lanes side by side inside a junction, or a lane merging in, where the
  map gives them no neighbour relation;
- for a pedestrian walking over a crosswalk, either way, which is a lanelet
  of its own -- unless it faces within 20 degrees of a road lanelet that
  holds it, as near a crosswalk's kink or turned towards the traffic, where
  it reads as a road user in that lane would;
- where the subject or the target faces along no lane holding it: a
  pedestrian crossing the road, a car turned across its lane;
- past either end of the lane, past where it has turned 135 degrees from the
  way the subject faces, or more than 200 m along it from the subject.

"npc1 beside the ego, within half a lane" is

```yaml
- type: entity_distance
  params: {source: ego, target: npc1, measure: lane, distance_type: LATERAL,
           rule: less_than, distance: 1.75}
```

With `in_its_lane` the target is measured only in the subject's lane
itself, ahead or behind, and not in a lane beside it: what
scenario_simulator_v2 reads across the lane by its default routing, which
changes no lanes, and what the ssv2 import gives such a condition.

#### Along the subject's route

A subject that has been **assigned a route** -- a road user a trajectory run
moves along a path (`routing` in `follow` or `position` mode, a lane change),
or a `driver` routing paced along the path its driver drives -- is measured
from along that route instead (`coordinate.assigned_route`), wherever the
target is abreast of it: OpenSCENARIO's helping route with
`routingAlgorithm: assignedRoute`, the route already assigned to the entity
the distance is measured from (ASAM OpenSCENARIO XML, 6.4 "Distances"). The
lanes alone cannot say which way through a junction the subject is going, and
a target on a lane crossing the subject's -- the ego crept into its turn
across an oncoming road user -- is on no chain of lanes from it at all, so
without the route the lane frame reads nothing there. Along the route both
are projected onto it: a distance along it (`entity_distance`, a `ttc`, a
`time_headway`) is the difference of their arc lengths, and across it
(`distance_type: LATERAL`) the difference of their offsets from it, the
route's left positive, with `edge_to_edge` each box's reach along or across
the route off, as above; a `ttc` closes, and a `time_headway` is covered, at
the rate each one's foot runs along the route (faster inside a bend, as a
road's `s` is read). So a target in the oncoming lane beside the subject's
route is measured too. It is the route's from the start of the run that
assigned it until another run assigns one or that action is closed or reset,
and only for the actor it was given to. A target past either end of the
route (by more than 0.5 m), or more than 200 m along it from the subject, is
measured by the lane chain, as is anything from a subject with no route (a
route handed to a driver unpaced is its driver's own) and `in_its_lane`,
which asks about the subject's lane itself.

An oncoming road user's fail rule, its route through the junction:

```yaml
- type: persistent
  params: {duration: 0.5}
  children:
  - type: all
    children:
    - type: entity_distance
      params: {source: npc1, target: ego, measure: lane, distance_type: LATERAL,
               edge_to_edge: true, rule: less_than_or_equal, distance: 1.5}
    - type: ttc
      params: {source: npc1, target: ego, measure: lane, rule: less_than,
               seconds: 3.0}
```

Without `edge_to_edge` the lateral distance is between the two centres: a
car level with another in the next lane is a lane's width from it.

In the entity frame `signed` keeps the side of a
`LONGITUDINAL` or `LATERAL` component: ahead of the subject (or to its left)
positive, behind it (or to its right) negative; with `edge_to_edge`, the gap
between the boxes keeps that side and is zero while they overlap along the
axis, so `greater_than 0` reads "wholly ahead of the subject's front". It
needs no road, so it also measures a pedestrian crossing a junction, which no
chain of roads reaches:

```yaml
- type: entity_distance   # npc1 wholly ahead of the ego's front
  params: {source: ego, target: npc1, distance_type: LONGITUDINAL,
           edge_to_edge: true, signed: true, rule: greater_than, distance: 0.0}
```

`measure: route` measures along the scenario's route (the difference of the
two route s, where each projects onto its reference line) or across it (of
their offsets from that line, left positive), the boxes' reach along or
across the route coming off with `edge_to_edge`. It follows the route through
a turn, where the ego's own axes still point down the road it is leaving: a
pedestrian crossing the road the route turns left into is ahead of the ego on
its route and in its way there, while in the entity frame it is off to the
ego's left. So "npc1 came into the ego's way ahead of it" is

```yaml
- type: all
  children:
  - type: entity_distance   # within the ego's width across the route
    params: {source: ego, target: npc1, measure: route, distance_type: LATERAL,
             edge_to_edge: true, rule: less_than_or_equal, distance: 0.0}
  - type: entity_distance   # wholly ahead of its front along the route
    params: {source: ego, target: npc1, measure: route,
             distance_type: LONGITUDINAL, edge_to_edge: true, signed: true,
             rule: greater_than, distance: 0.0}
```

It needs the scenario's route, as `route_progress` does: in a document with
no route search the validator refuses it at its `measure`, in a trigger, a
waypoint condition, an assertion, a selector's `where` or a composition's
child, as it refuses a `route_progress` or a `route_pose` there. A headway and
a time to collision refuse it.

A pedestrian routed in `driver` mode is walked by CARLA's own walker
controller (`controller.ai.walker`) where the map has a pedestrian navigation
mesh: it keeps to the pavements, crosses at crossings (waiting at the kerb, as
CARLA's walkers do), and walks round what stands in its way. It is sent along
its route a target every 10 m (reached 2 m short of it along the walk, or
2 m from it), its top speed the walk's pace. Its controller starts once it
stands within 3 m of its walk; one that still stands farther off after 5
ticks (an initial pose or a recorded track away from where it stands) is
said once and stepped toward its walk until it does. A walker held by its
route's timing is kept on its controller at a top speed of 0 while it stands (taken
off it, it would be put back on the navigation mesh's nearest point -- a jump
-- when it walked on), and its target is sent again every 2 s (CARLA sends a
walker standing 4 s somewhere random). Held at its last target -- within 2 m
of it, as near as the controller takes it, or at the walkway point a target
on the road was moved to -- the walk has arrived, though that is short of the
1 m a stepped walk arrives within, and the route finishes. A walker that a
threat turns back after it steps off a kerb (the route's turn-back
thresholds) is stepped back behind the kerb (or waits where it stands if its
steps back get it no nearer for 1.5 s), waits there and steps off again, all
off the controller, which would walk it straight back onto the road; 60 s
after it first turned back it crosses and turns back no more. Off the road
past the road stretch it stepped onto (across a road narrower than
`turn_back_within_m`) it turns back no more either, unless another stretch
starts within `turn_back_within_m` ahead (and at most 30 m): on a median, it
may turn back to the median, as to a kerb of its own (60 s again), stepping
back no further than where it came onto it -- as a `WalkStraightAction`
pedestrian does. A walker taken off its controller (arrived, its walk stopped
or overridden) has its physics and collisions, which the controller turned
off, turned on again.
Whether it may cross a road away from a crossing is its own: the
RoutingAction's `cross_factor` (the card's *Crosses away from crossings*), the
probability its route may use the road anywhere -- 1 for a recorded walk that
crossed there, 0 keeps it to crossings, empty is CARLA's default (0). CARLA
keeps one such factor for the world and reads it only as a walker's controller
starts (`Navigation::AddWalker`), so it is set to the walker's own just then
and put back straight after. A map without a navigation mesh is said once, and its walkers are
stepped along their routes as before. The navigation mesh comes with the map's
import (roadgen's `<Name>Package.py` builds it with CARLA's RecastBuilder).
The controller is stopped and destroyed however the walk ends: on arrival, when
another action overrides the route (a `WalkStraightAction`, or a second route,
which starts a controller of its own with its own targets), when the route's
`until` condition ends it first (the walker stands where it is), and at the
end of the run (`PedestrianEntity.stop_walk`).
A vehicle driven by the framework's own controller (`follow` mode, a final
approach), which the TrafficManager does not drive, brakes for a walker in its
way within its stopping distance (`utils.clearance`), but not for one on another
level of road, such as a footbridge overhead. A walker that falls over all the same is taken out of the
world once it has lain there 5 s (`collision_events.FALLEN_DESPAWN_S`, the
monitor's `despawn_fallen_after_s`; never the ego), with a `despawn` record
of reason `fallen`. That is any walker, an entity's or not: one no entity
stands for (a SUMO pedestrian's mirror, whose person leaves SUMO with it, or a
walker with no `role_name`, recorded under its blueprint id) is destroyed by
its actor, its AI controller first.

A pedestrian's written-out waypoints a few metres apart (no more than 10 m
from one to the next: a recorded walk) are walked as written, from where it
starts; farther apart they are routed between on the walkable lanelets.

## Waypoint conditions

**Each vertex is departed on one condition**, its `advance`: when it holds,
the entity leaves the vertex for the next one. A vertex with none is passed
through on arrival.

- **Time is one kind of condition.** `TrajectoryTimeCondition(time)` departs the
  vertex when the trajectory's clock reaches `time` -- the scenario clock mapped
  through the action's `TrajectoryTiming` (domain, `scale`, `offset`) and its
  `initial_distance_offset`. That is what a vertex time has always meant, and
  `vertex.time` reads it back. Without a time reference times are ignored, as
  OpenSCENARIO's `<None/>` says, and such a vertex is passed through.
- **Any other condition** -- one the framework has now, one it gains later, or
  your own: an elapsed time, the distance to another entity, a speed, a
  traffic signal, an `ActionStateCondition` on another action, and
  `AndCondition` / `OrCondition` / `StickyCondition` / `PersistentCondition`
  compositions of them. The action asks it only what every condition answers,
  `check(world, elapsed)`, and as for a trigger anything but `None` counts as
  satisfied. `elapsed` is the **scenario's elapsed time**, so
  `ElapsedTimeCondition(30.0, label=...)` reads "not before the scenario is
  30 s old". (A `TrajectoryTimeCondition` *inside* a composition has no
  trajectory clock to read and compares the scenario's elapsed time; the
  editor refuses it there.) A `MetricCondition` is the exception: it is
  judged once the run is over and reads nothing while the entity waits, so
  `TrajectoryVertex` refuses one with a `ValueError`, as an action's trigger
  and every composition do.

A vertex cannot carry two: a time and another condition are combined, if
that is what is meant, by giving the vertex an `AndCondition` of an
`ElapsedTimeCondition` and the other.

**Between two vertices.** After vertex *i* is departed at scenario time `T`:

- if vertex *i + 1* has a time whose scenario time is not before `T`, the
  entity arrives there exactly then, moving linearly in between. When *i* was
  departed on its own time this is exactly the timed interpolation a
  recording is replayed with (a zero-duration segment is a jump), so **a
  trajectory of times alone moves as it always did**;
- otherwise -- no time on *i + 1*, or one already past because the entity
  waited -- it goes at the **action's speed**: `speed=` (m/s) when given, else
  the speed the entity had when the run started. At (near) zero that segment
  is never finished, and the action warns when the run starts.

So after a late departure, a next vertex whose time is at or just after the
departure is reached at once -- a jump in `POSITION`; in `FOLLOW` the vehicle
cannot keep up and drives as fast as its controller lets it. That is the rule
"arrive at its time if that is not before the departure" doing what it says.

**Waiting.** In `POSITION` mode a condition is checked from the tick the
entity **reaches** its vertex -- not before -- then on every tick while it
waits there, standing
still with zero velocity. Once it holds the vertex is departed for the rest of
that run; it is not asked again. If it already holds on arrival the entity
does not stop. A condition that never holds keeps the entity there until
`until=` ends the run. On the **last vertex** of an open path a condition
means "end the run when it holds" (a time: when the clock reaches it, as
ever); arriving at a last vertex with none ends the run. On the **first
vertex** it is the departure from the start (a time: wait at the start until
then). Vertices before the point a run starts from (`initial_distance_offset`)
are not checked. A repeating action (`once=False`) re-arms every condition at
the start of each run, and a **closed** path -- which cannot carry times --
checks its conditions again on every lap, in `POSITION` and `FOLLOW` alike.
The conditions are reset (`BaseCondition.reset`) where the action's `until`
is: before each scenario run -- a retry, a second `run_all()` -- and as each
run of a repeating action after its first begins, so a latch or a hold timed
in an earlier run is not this one's; they are closed with the action. Within
a run, whatever state a condition object keeps is its own: a
`StickyCondition` latched on one lap of a closed path stays latched on the
next.

```python
from autoware_carla_scenario import (
    EGO_ROLE_NAME,
    ComparisonRule,
    ElapsedTimeCondition,
    EntityDistanceCondition,
    MapPose,
    RoutingAction,
    RoutingMode,
    Trajectory,
    TrajectoryTimeCondition as At,
    TrajectoryTiming,
    TrajectoryVertex,
)

crossing = Trajectory(
    "walker_crossing",
    [
        TrajectoryVertex(MapPose(81200.0, 50100.0), At(0.0)),
        # At the kerb: wait until the ego is within 25 m, then step out.
        TrajectoryVertex(
            MapPose(81205.0, 50100.0),
            EntityDistanceCondition(
                "walker1", EGO_ROLE_NAME, 25.0, ComparisonRule.LESS_THAN,
                label="ego_close",
            ),
        ),
        # Across by 11 s -- or, if the ego came late, at 1.4 m/s.
        TrajectoryVertex(MapPose(81205.0, 50110.0), At(11.0)),
    ],
)
self.register_pre_tick(
    RoutingAction(
        "walker1",
        trajectory=crossing,
        time_reference=TrajectoryTiming(),
        mode=RoutingMode.FOLLOW,
        speed=1.4,
        label="cross",
    )
)

# A trajectory built elsewhere (a recording, a lanelet route): `gated` replaces
# what the vertices named depart on, a time included.
held = recorded.gated({12: ElapsedTimeCondition(20.0, label="not_before_20s")})
```

**By mode.**

- `DRIVER`: see [Driver mode and timing](#driver-mode-and-timing) -- the
  entity is paced to arrive when the condition holds, or held 2 m short of
  the waypoint until it does.

- `POSITION` places the entity where that timeline has it every tick; waiting,
  it stands on the vertex itself.
- `FOLLOW` (vehicle): a vertex whose condition has not held yet is a **stop
  line** -- the controller's plan ends on it, slowed to come to rest there at
  2 m/s². A car cannot stop within a tick, so here the condition is checked
  **before** arrival, from as far off as stopping there takes (braking
  distance, a second's travel and the arrival band); one that holds then is
  passed, letting the vehicle through at speed and costing the schedule
  nothing -- even if it would no longer hold by the time the vehicle gets
  there, and a `PersistentCondition` starts counting from that distance. The
  last vertex of an open path is the exception: it is checked only on
  arrival, since departing it ends the run.
  Otherwise it is looked at every tick; within `ARRIVAL_TOLERANCE_M` (1 m)
  along the path the vehicle has reached the vertex and waits on the brake.
  The plan after it is stamped from the timeline above.
- `FOLLOW` (walker): looked at early in the same way, walked onto the vertex,
  slowing as it gets close; within 0.3 m it has reached it and stands.
- On a **closed** path `FOLLOW` finds where the entity is by projecting it
  near where it was, and that search wraps from the end of the path to its
  start, so the entity is found on its next lap once it crosses the first
  vertex and the conditions are checked again on every lap, as in
  `POSITION`.

`RoutingAction.held_vertex` names the
vertex (0-based) the entity waits at for a condition other than a time, or
`None`.

!!! warning "Breaking change"
    `TrajectoryVertex` no longer takes `time=` (or a time as its second
    argument), and the editor's vertex rows no longer have a time column:
    write `TrajectoryVertex(position, TrajectoryTimeCondition(time))`, and in a
    document a `trajectory_time` waypoint condition on the vertex. The old
    forms raise an error that says so.

## In the Scenario Editor

**Set Goal** (category *Vehicle / Motion*) is a card like any other, for the
ego, a vehicle or a pedestrian. **Driven by** is its mode (Driver, Follow,
Position). Its route comes from one of five sources:

- **Goal lanelet, via lanelets** (the default) -- a goal lanelet and `s`
  along it, and the lanelets to pass on the way: what an ego is sent to. It
  takes no waypoint conditions and no time reference, and it is driven in
  Driver mode only, from where the entity stands (*Start this far along* 0):
  the goal is a destination for the entity's driver, not a way to follow,
  place it on, or start along. `RoutingAction` refuses a goal with
  `mode=FOLLOW`/`POSITION` or a positive `initial_distance_offset` too.
- **Vertices (map frame)** -- written in the card, one vertex per line:
  `x, y[, yaw]` (metres, radians; `81234.5, 50123.0` leaves the yaw to the
  path). The line above the text says how many vertices and how long. Their
  times are waypoint conditions (below). This is what a recording
  transcribes to, so a replayed road user's card can be edited like any other.
- **Along lanelets** -- the lanelets picked on the map, followed along their
  centrelines at a lateral offset and timed at a constant speed. Each one
  must start within 8 m of where the one before it ends (a crosswalk in two
  pieces or round a corner, a connector of a metre left out, or a step to the
  side onto a lane beside, joins). Across such a gap the path runs straight
  on from one's end to the next one's start, timed at the same speed (a gap
  under 1 m, half the 2 m between the path's vertices, is no vertex of its
  own: the step after it takes it in). The speed is the centreline's: at a
  lateral offset the path is longer or shorter round a bend or across a gap,
  so it runs that much faster or slower there. A lane beside more than 8 m
  long that starts back where the previous one started is a jump, refused
  when the card is built
  (`lanelet 243 does not start where lanelet 242 ends (30.2 m away, more than
  8 m)`), as a lanelet the map does not have is.
- **Along the scenario's route** -- route vertices, see
  [Logical Scenarios from Routes](logical_scenarios.md).
- **Relative to an entity's lane** -- [lane-relative vertices](#lane-relative-vertices),
  one per line: `ds[, offset][, d_lane][, yaw]` (metres, metres, lanes,
  radians; only `ds` is required, `d_lane` is a whole number),
  measured from the entity chosen in **Relative to** -- or, left empty, from
  the card's own actor. The document stores them as rows
  `[ds, offset, d_lane, yaw]` and the reference as an entity id, which
  the compiler turns into that entity's role name. Deleting the reference
  entity clears the field, so the card is then measured from its own actor.

**Waypoint conditions** -- what each vertex departs on, its time included --
are under the card's fields in the inspector: *+ waypoint condition* takes a
vertex number -- counted **from 1**: the Nth vertex of the list (map-frame or
relative), blank and comment lines not counted -- and a condition type, and
adds an ordinary condition tree there, drawn and edited exactly as a trigger
is (click it for its fields, add children to an *All* / *Any*). A vertex's
time is the type **Trajectory time** (`trajectory_time`, one field: `time`
on the trajectory's clock), read "depart vertex N at". A second condition
added to the same vertex is combined with the first in an *All* (a Trajectory
time cannot be combined: it is only ever a vertex's whole condition). The
vertex number of each can be changed in place, and the bin removes it; a
recording's long list of times folds away. The card on the canvas says how
many it has, and **Speed where no time paces** sets the action's `speed`;
**Acceleration** and **Start speed** its [speed profile](#speed-profiles-accelerating-and-braking-along-the-path)
(`acceleration`, `initial_speed`), which a **Change Path Speed** card
(`follow_speed`) on the same entity can retime later. In
the document they are a list on the action, each a vertex and a condition
node:

```yaml
actions:
- id: a_walker
  type: routing
  actor: walker1
  params:
    path_source: vertices
    mode: follow
    vertices: [[81200.0, 50100.0, null], [81205.0, 50100.0, null],
               [81205.0, 50110.0, null]]
    time_domain: relative
    speed_ms: 1.4
  advance_conditions:
  - vertex: 1
    condition: {type: trajectory_time, params: {time: 0.0}}
  - vertex: 2          # the second vertex
    condition:
      type: entity_distance
      params: {source: walker1, target: ego, rule: less_than, distance: 25.0}
  - vertex: 3
    condition: {type: trajectory_time, params: {time: 11.0}}
```

The compiler builds each condition with the same builders as a trigger, and
the validator checks them as it checks a trigger, plus where they sit and the
timing rules: a vertex the card has, one condition per vertex, every vertex
departing on something once any has a time, times that do not decrease (a
blank `time` read as the 0 s it compiles to), a
time reference only with times, a Trajectory time only as a vertex's whole
condition, no condition waiting for its own action to leave the running state
(the action runs for as long as the entity waits), and only for vertices
written in the card -- a lanelet path's vertices are generated every 2 m,
nothing anyone could count, so it takes none (its speed times it). A
condition that names an entity or action you delete goes with it, as a
trigger does. The own-action rule is deliberately conservative: any
reference to the card's own action but "is running" is refused, even under a
*Not* where it could not deadlock. A row with a time cell, as documents had before, is refused
with a message that gives the `trajectory_time` condition to write instead.

The other fields are the action's: the time reference (from the action start,
from the scenario start, or none -- the default), its scale and offset, the mode,
and how far along to start. The validator checks what the fields only mean
together: a time reference needs vertex times (or a speed, for lanelets). For
relative vertices it checks the numbers, the timing and that the reference
entity exists; whether the lanes they name exist is only known when the action
starts.

An entity's **Spawn out of the world** option (non-ego entities) spawns it under
the map with its physics off, for a card that brings it in at its first vertex:
a road user a recording picks up late, placed where it first appears, could
otherwise collide at spawn with whatever stood there when the run began.

## Replaying a recorded scene

A transcribed recording becomes an ordinary scenario document -- the one the
editor edits and the declarative runtime runs -- with nothing beyond the parts
above:

- the ego spawns where the recording's ego started and is sent where it went;
- every road user is an entity spawned on the lanelet it was first seen on,
  with one Set Goal card: map-frame vertices, each departed at its
  recorded time (a `trajectory_time` waypoint condition) on the scenario
  clock (`time_domain: absolute`, `time_offset` moving the recording's first
  frame to `t = 0`), in Position mode: placed, every tick, where the
  recording has it at that time;
- a road user first seen after the start spawns **out of the world**
  (`spawn.hidden`), is brought in at its first vertex by a `SpawnAction`, and
  is taken out by a `DespawnAction` where its recording ends.  Its routing
  card is triggered on the spawn card completing; on the absolute clock it is
  placed where the recording has it at the moment it is brought in, which is
  down its track from the first vertex if the spawn was held back by its
  clearance condition (and not on the clear place `shift_max` found).  To
  have it start at its first vertex instead, use `time_domain: relative`
  with a `time_offset` moving its own first vertex's time to `0`: its clock
  then starts when the spawn completes, at the cost of running that much
  behind the recording.

Open it in the editor to add the conditions the test is about -- a road
user can wait for the ego by replacing one of its vertex times with another
waypoint condition.

!!! note
    Transcribers written for the earlier format (a time column in the vertex
    rows) have to write `trajectory_time` waypoint conditions instead; a
    document with a time column is refused with a message saying so.

T4 scenes are transcribed this way by `scenario-import-t4` of the separate
`scene_to_scenario_transpiler` package, which depends on the framework, never
the other way round.

!!! warning
    Map-frame vertices are Autoware's `map` frame, so a document replaying a
    recording has to run on **the map the scene was recorded on**, loaded with
    the same projector.

## Replaying a recording's road users: `ReplayTrafficAction`

Where a transcribed scene makes every road user an entity to edit,
`ReplayTrafficAction` replays them as background: an **environment action**
(the editor's *Replay Traffic* card, `type: replay_traffic`, on the
Environment track) that reads a recording and, every tick, places each of its
road users but the ego where the recording has it then -- a kinematic replay,
as Position mode is, with no entity behind it.

```python
from autoware_carla_scenario import ElapsedTimeCondition, ReplayTrafficAction

# The recorded traffic, from 2 s into the recording, for the scenario's start.
self.register_init(ReplayTrafficAction("recordings/Run.t4scene.pb", start_time_s=2.0))
# A T4 dataset, its pedestrians too, from 5 s into the run.
self.register_pre_tick(
    ReplayTrafficAction(
        "recordings/Shinjuku.t4",
        include_pedestrians=True,
        condition=ElapsedTimeCondition(5.0, label="after_5s"),
    )
)
```

| Recording | `path` | What is read |
|---|---|---|
| T4Scene | a file (`.t4scene.pb`, as `scenario-t4scene` writes, [T4 Scene](t4_scene.md)) | The boxes and cylinders of its reference objects (`annotations`): each with a track id and a road user's label; its polygons are not |
| T4 dataset | a directory: the dataset (its highest version), a version, or its `annotation/` | `sample`, `sample_annotation`, `instance` and `category`: no sensor data is needed. A category is read by its words, so `car` and `vehicle.car`, `pedestrian` and `pedestrian.adult` are known; `animal` or `movable_object.*` is not a road user |

A recording with a road user's position, heading or size that is not finite
(NaN or infinite, and not masked in a T4Scene) is refused when the action is
built, naming the file and the row or object (#4157).

- **Time.** The recording's clock starts when the action fires, at
  `start_time_s` into it, and runs at the simulation's pace. Between two of a
  road user's samples it is interpolated (its centre linearly, its heading the
  short way round) unless they are more than `max_gap_s` (default 1 s) apart:
  then it was not seen, and it waits out of sight, under the map. It is held at
  its first and last samples, and at the samples on either side of such a
  gap, for half the recording's frame interval, so a road user seen once
  between two gaps still shows (#3190); at its first (and after a gap) it is
  already given its speed towards the next sample, so a road user recorded on
  the move does not stand still for a tick. Both are checked when the action is
  built, against the recording (#3764): a `start_time_s` past its end, which
  would replay nothing, is refused, and so is a `max_gap_s` of 0 or below its
  frame interval (the median of its frames' intervals, give or take the
  rounding of their timestamps), which would make most intervals gaps and
  road users stand still and jump from sample to sample. Not being refused
  does not mean no interval is a gap: on a recording whose frames jitter,
  those longer than the median still are, so leave a margin -- about 1.5
  times the frame interval.
- **Coming and going.** A road user is brought in when the recording first has
  it, as `replay<N>` (recorded in the run's log as a spawn by the action), and
  taken out of the world after its last sample. *N* counts from 1 in every run,
  across all the replays of the run, so a case names its road users (and their
  WOSAC object ids) the same whatever ran before it in a batch. When the
  recording ends (or `end_time_s` into it is reached), or `until` fires, every one left is taken out, and the
  action completes: an *Action state* condition on it reaching *Complete*
  waits for the end of the recording.
- **Place.** Positions are Autoware's `map` frame, so the run has to be on
  **the map the scene was recorded on**, loaded with the same projector: a
  box's centre is put in CARLA's frame with the map's offsets, and the actor's
  origin where that puts its own box's centre.
- **Who plays them.** Cars, trucks, buses, motorcycles and bicycles (a
  recording's vehicle of no subtype is a car, a trailer a truck);
  pedestrians with `include_pedestrians`. `blueprints` (Python) names the
  blueprint of a kind (`{"truck": "vehicle.carlamotors.carlacola"}`), else a
  car is a vehicle entity's default and the other kinds the server's first of
  their `base_type`. A vehicle keeps its physics and is given the velocity
  between the samples it is placed between, so what reads its speed sees the
  recording's; a pedestrian is walked at it.

### By the ego's place

By the clock, an ego slower or faster than the recorded one meets another scene
than it did. `follow="ego"` (the card's *Goes with*) plays the recording by place
instead: what is shown is what the recorded ego had around it where the ego now
is, as Autoware's perception reproducer does. The road users still do not react
to the ego.

```python
self.register_init(
    ReplayTrafficAction(
        "recordings/Run.t4scene.pb",
        follow="ego",
        signal_controller="recorded_signals",  # the recorded lights, if any
    )
)
```

- **The ego's place** is its nearest point on the recorded ego's path, from where
  it last was on, while it heads within 45 degrees of it. It needs a T4Scene with
  the ego's poses, its `length` and its `base_link_to_front`; any other recording
  is refused.
- **Within 1.5 m** of the recorded place the recording plays at the clock's pace.
  So an ego driving as recorded sees it as by the clock, and what the recorded ego
  waited through, such as a red light, takes as long again.
- **Behind**, the recording waits for the ego, and its road users slow down and
  stand with it: they are given the speed they are moved at. It never runs back.
- **Ahead**, it skips to the ego's place. An ego that runs the light the recorded
  one waited at skips the wait: road users jump, and may land in its way. They are
  given at most twice their recorded speed.
- **Standing.** An ego that waits for a road user which itself waits for the ego
  would wait for ever. Once it has stood for `standstill_s` (default 5 s) the
  recording runs on by the clock until it moves.
- **Lights.** `signal_controller` names the controller playing the recorded
  lights, which then keeps step with the replay. Let each phase state every light:
  one that is skipped sets none.

How long the replay takes is up to the ego, so end the run on an *Action state*
condition on the replay, with a timeout, not after the recorded time.
