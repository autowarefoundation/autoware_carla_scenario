# Importing scenario_simulator_v2 scenarios

`autoware_carla_scenario.ssv2` converts a
[scenario_simulator_v2](https://github.com/tier4/scenario_simulator_v2) (ssv2)
scenario into scenario documents, the format the
[Scenario Editor](scenario_editor.md) edits and `scenario-document export`
packages. It reads TIER IV's YAML and OpenSCENARIO XML (`.xosc`), including a
`ParameterValueDistribution` over a scenario.

The converter aims for a document that runs the scenario as intended, not
one that reproduces ssv2's simulator tick for tick. Where the two frameworks
do something differently, the conversion says so (see
[What the conversion says](#what-the-conversion-says)).

## From the command line

```bash
uv run scenario-document import-ssv2 scenario.yaml -o document.yaml \
    --map-group nishishinjuku \
    --lanelet2 data/nishishinjuku.osm --xodr data/nishishinjuku_carla.xodr
```

* The map: the conversion reads the Lanelet2 map that the scenario's lane ids
  are on. It reads it for world positions, neighbouring lanes and speed limits.
  `--map-group` names a built-in map group. Without one, the files given are
  written into the document's map block. Without any of them, the scenario's
  `RoadNetwork/LogicFile` is used when its directory can be found.
* A map given by its files alone is written as `map.directory`, the folder its
  Lanelet2 map is in. Its `map.name` is `--map-name`. Without one, a folder
  inside a CARLA content pack (`<pack>/Content/HDMaps/<World>/autoware`) is
  named by the pack's `carla-pack.json`: the map of its `maps` that is
  `<World>` (a `<World>` it does not list is named by nothing), or, for a
  folder elsewhere in the pack, the pack's only map. That is the name `map.pack` loads it by.
  Otherwise `map.name` is the folder's name, with a warning. Set it to the
  CARLA world the map is loaded as. The editor's Map section says the same of a
  `map.name` that is its directory's folder name.
* `$(find-pkg-share NAME)` and `$(ros2 pkg prefix --share NAME)`: give each
  package as `--package NAME=DIR` (its share directory). Others are looked up
  on `AMENT_PREFIX_PATH`. `--catalog FILE` adds a catalog file.
* An entity from a catalog entry that is not found is left at its kind: that of
  its catalog's other entries, where a catalog of that name was read (from any
  of the `CatalogLocations` or a `--catalog` file). Where none was, or the
  catalog holds no entities or entities of more than one kind, a warning
  says its kind is a
  guess by the catalog's and the entry's names (`pedestrian` or `walker`: a
  pedestrian; `misc` or `obstacle`: a prop; else a vehicle).
* Variations (`ScenarioModifiers`, a deterministic distribution) become the
  document's parameters and sweep where it can carry them. `--expand` writes
  one document per case into the directory `-o` names, in ssv2's order.
* `--export DIR` also exports each document as a scenario package into
  `DIR/<id>`.
* `--ego-driver autoware|autopilot`, `--id`, `--title`, `--timeout`,
  `--vehicle-type`, `--pedestrian-type`: what the scenario does not say.

The command exits 1 when the framework's validator refuses a document it wrote.
With `--strict`, it also exits 1 when anything was left out.

## In the Scenario Editor

Load the map the scenario is on. Then choose **Drafts → Import ssv2 scenario…**,
or drop the scenario with its catalogs (and, if you like, the map's `.osm` and
`.xodr`) on the editor. The converter runs in the preview's Python worker. Each
document opens as a draft, and a dialog lists what the conversion said of each.

Several scenarios dropped together, or a folder of them (**Drafts → Import ssv2
folder…**), are converted in one go, each with the catalogs among them; a
distribution is converted with the scenario it names. A scenario that cannot
be converted is listed with the reason, and the others still are. The worker
keeps the map it read for the next import on the same map, so only the first
import on a map waits for it to load.

## What it converts

| ssv2 | document |
| --- | --- |
| `ScenarioObject` (inline or from a catalog, with parameter assignments) | entity: the ego when its controller is Autoware's (or `isEgo`), else a vehicle, motorcycle, bicycle, pedestrian or prop; `BoundingBox`, `Axles` and `Performance` as its size and its driver's bounds (a vehicle's `Dimensions` length, width and height as its `size`, so `vehicle_type: auto` picks a model of its height as well as its footprint; a height it cannot read is left out, warned of) |
| `TeleportAction` (lane, world, relative positions) | the entity's spawn |
| `SpeedAction` (absolute, relative; step or rate) | `set_speed` / `set_relative_speed` / `walk_straight` |
| `LaneChangeAction` | `lane_change`: a side, crossing from halfway along the distance it gives; to the lane it is on, `keep` |
| `AcquirePositionAction`, `AssignRouteAction`, `FollowTrajectoryAction` | `routing` (an Autoware ego's goal) |
| `AddEntityAction`, `DeleteEntityAction` | `spawn`, `despawn`; a `RelativeObjectPosition` or `RelativeLanePosition` as its `relative_to` |
| traffic signal state and controller actions | `traffic_signal`, `traffic_signal_controller` |
| `exitSuccess` / `exitFailure`, the storyboard's stop trigger | pass and fail assertions |
| conditions (time, reach, distance, relative distance, speed, relative speed, acceleration, standstill, collision, headway, TTC, storyboard element state, signals, parameters), with `delay` and `conditionEdge` | the framework's conditions; an edge as a change it has seen; a delayed `SimulationTimeCondition` greater than a time later by the delay (an expression threshold `${t0 * 2}` delayed 1 s is `${(t0 * 2) + 1}`), any other delayed condition `persistent` for the delay |
| numeric parameters and `${...}` expressions | document parameters and expressions |
| `TeleportAction` during the run | `teleport` (a vehicle, pedestrian or prop; not the ego); a `RelativeObjectPosition` or `RelativeLanePosition` as its `relative_to` |
| `ManeuverGroup` `CatalogReference` | its maneuvers, with the parameters it assigns, declared by the entry or not |
| `RelativeHeadingCondition(entity[, lane, s])` | `relative_heading`, in radians |
| a traffic light's way id, where a signal id is expected | the regulatory elements that refer to it |
| the ego's `AssignControllerAction` with a `maxSpeed` property | `set_speed` on the ego: the velocity limit its driver keeps under, as ssv2 hands Autoware one |
| `<entity>.currentTurnIndicatorsState` (`ENABLE_LEFT`, `ENABLE_RIGHT`, `DISABLE`) | `turn_indicator` |
| `RelativeDistanceCondition` | `entity_distance`: in the `lane` coordinate system along the road (`measure: lane`) -- longitudinal, with no `routingAlgorithm` (or `undefined`), signed as ssv2 reads it (`signed`: negative behind the triggering entity) and only to an entity in its lane (`in_its_lane`: ssv2 routes it without lane changes, so one in the lane beside has no distance); with another `routingAlgorithm`, unsigned in any lane, warned -- or with `relativeDistanceType: lateral` across the triggering entity's lane (`distance_type: LATERAL`: the target projected onto it, the difference of their offsets from its centreline; with no `routingAlgorithm` signed to the lane's left and only to an entity in its lane (`in_its_lane`), as for the longitudinal one; with another `routingAlgorithm`, unsigned in its lane or a lane beside, warned), between the boxes with `freespace` (`edge_to_edge`: each box's reach along the way the triggering entity faces, or across the lane, comes off, as for a `RelativeClearanceCondition`, clamped at 0 where the boxes overlap) |
| `TimeToCollisionCondition` to an `EntityRef` | `ttc`: in the `lane` coordinate system along the road (`measure: lane`), between the boxes with `freespace` (`edge_to_edge`: along the road each box's reach along the way the triggering entity faces comes off, as for a `RelativeDistanceCondition`, over the closing speed along the road) |
| `RelativeClearanceCondition` without a `RelativeLaneRange` | `relative_clearance`: its `EntityRef`s, or without them every entity but the triggering ones, props too (with none, it holds), kept clear `distanceForward` ahead and `distanceBackward` behind along the road (`INF`: all the way), between the boxes with `freeSpace` |
| `/control/control_evaluator/metrics/left_uncrossable_boundary_distance`, `.../right_uncrossable_boundary_distance` | `area_distance` from the ego to the linestrings of `type=road_border` (`ground: LINESTRING`), `side: left` or `right`, `levels: plan`, by the same rule and value; every other control_evaluator metric is left out |
| a pedestrian's `WalkStraightAction` custom command | nothing: the document walks every pedestrian straight ahead (`walk_straight`) |

Where the frameworks differ, the document does what ssv2 does:

* A `SpeedAction` that a later one takes over from stays running in ssv2 until
  its actor reaches *its* target. A condition on its completion therefore waits
  for that speed, not for the framework's override, which would complete it.
* ssv2's vehicles keep to their lane. The document turns off the
  TrafficManager's own lane changes (`traffic_parameters`, `lane_changes: false`).
* ssv2's traffic signals show nothing until the scenario sets them. The
  document sets CARLA's signals green and freezes them before anything else.
* The preview's driver needs bounds on what other road users may do. The
  document gives them as parameters: for vehicles, the hardest
  `Performance.maxDeceleration` for braking, and the editor starter's
  published lateral bound. For pedestrians, the limits ssv2 holds a walker
  to, its controller's `maxDeceleration`, `maxAcceleration` and `maxSpeed`
  properties (ssv2's defaults 10 m/s², 10 m/s² and 50 m/s where one gives
  none; `INF` bounds nothing): the hardest `maxDeceleration` for braking
  (`pedestrian_decel_max_mps2`), the hardest `maxAcceleration`
  (`pedestrian_accel_max_mps2`, only where a controller gives one), and for
  the lateral bound the fastest the scenario walks one (1.4 m/s where it
  walks none faster), held to the largest `maxSpeed`
  (`pedestrian_lateral_speed_max_mps`). A controller from a catalog is read
  with its entry's parameters and the reference's assignments. A negative
  limit is warned of and bounds nothing, as `INF` does: that walker counts
  with ssv2's default. A controller an `AssignControllerAction` assigns, in
  the `Init` or during the run, is not read.
* A scenario id the framework reserves (`lane_change`, `cut_in`, …) gets a
  `_ssv2` suffix.
* A `SpeedCondition` whose threshold is a speed the scenario commands (`speed
  > 10` with a target of 10 m/s) is moved out by 3 % (at least 0.5 km/h).
  ssv2's driver settles on its target; the framework's overshoots a little.
* An `AccelerationCondition` with no direction is the longitudinal one, signed.
* A vehicle with no route of the scenario's is routed the way ssv2 drives one:
  straight on at each junction (the lanelet tagged `turn_direction: straight`,
  else the first after its own), to where its lanes end or 2 km on. The
  TrafficManager would pick a way at random. A vehicle that changes lanes is
  given no such route, which would pull it back from the lane change.
* A vehicle, motorcycle or bicycle spawned off its lane's centre (a
  `LanePosition` or `RelativeLanePosition` `offset`, by the `TeleportAction` of
  the Init or an `AddEntityAction`) keeps that offset as ssv2 drives it: each
  of its `driver` mode `routing` actions (its own route or the one straight on)
  gets `lane_offset_m`, the spawn's `t`, and one given no route is given an
  init-phase `lane_offset` action instead. A bicycle spawned with `offset: 2.5`
  rides 2.5 m left of the lane centre, rather than on the centre where the
  TrafficManager would drive it. The offset is the spawn's: the route goal's
  own `offset` is not honoured separately. It is kept after the route ends, as
  ssv2 keeps it. A lane change ends at its `targetLaneOffset`
  (`target_lane_offset_m`; 0, the new lane's centre, for one that kept an
  offset and gives none), and a `TeleportAction` during the run at the place's
  offset (`lane_offset_m`; 0 for one that kept an offset). A road user keeps
  an offset from its spawn, and from any action that gives it one: a lane
  change's `targetLaneOffset` or a teleport off the centre, which the
  TrafficManager keeps until it is given another. An ego no Autoware drives
  keeps one only along a route; an ego Autoware drives and pedestrians are given none.
* A `ReachPositionCondition` at a `LanePosition` off the centreline (`offset`)
  is a `distance` to that point (its `t`), the straight-line distance ssv2
  measures: not whether the entity is on that lanelet near it, which an entity
  riding along the lane's edge may be matched beside (a shoulder).
* A vehicle added during the run (`AddEntityAction`) is driven at its lane's
  speed limit once it is in, as ssv2 drives one no `SpeedAction` gives a speed.
* Every vehicle but the ego keeps 5 m to the vehicle ahead (`vehicle_parameters`
  `min_gap_m`; one added during the run, once it is in): ssv2's
  `front_entity_margin`, the margin its vehicles keep behind one they follow on
  top of their stop distance. The TrafficManager's own gap is shorter: on
  Kashiwanoha's `all-in-one` vehicle-1 closed to 8.4 m centre to centre behind
  the ego and stopped and started (spread 2.1 m); with the margin it follows at
  10.5 m, spread 0.9 m, as in ssv2 (10.5 m, 0.8 m). ssv2's speed term, its stop
  distance at the speed it drives, is not carried over: the TrafficManager adds
  its own.
* An absolute lane change target is read relative to the vehicle's lane, so a
  sweep that moves the scenario keeps its meaning: the side of the lanelet the
  target is beside, straight on from where the vehicle is when the change
  fires (the place its trigger has it reach, else where it spawns), and how
  far on that lanelet begins, as `start_after_m`. A target the vehicle is on
  then is `keep`: no lane change, and one under way is taken over and dropped,
  as ssv2 turns a vehicle back. A target beside a lane another lane change of
  the same vehicle takes it to is a change back from there.
* ssv2 crosses the lane line halfway along a lane change's distance, and turns
  back from one taken over before then. A TrafficManager crossing, once
  started, is not taken back, so the lane change starts there
  (`start_after_m`, half the distance) and the TrafficManager crosses as it
  does; one taken over before then is dropped.
* Every vehicle but the ego follows the vehicle ahead of it as ssv2's do
  (`FollowFrontEntityAction`): an entity selector `ahead_of_<id>` picks the
  nearest vehicle or object (a prop: a cone, a barricade; ssv2's front entity
  is any on its way) ahead in its lane within ssv2's look-ahead (within 20 m, or
  within 5 s at its speed and 50 m), and a `speed_cap` keeps it no faster than
  that one plus 2 m/s (ssv2's `speed_step`). The cap caps whatever speed the
  `SpeedAction`s command, so those convert as before: an immediate one
  completes at once, and one at a rate does not arrive while the vehicle is
  held behind a slower one -- in ssv2 neither. On Kashiwanoha's `all-in-one`
  vehicle-1 then follows the ego at 10.6 m (spread 1.1 m; ssv2 10.6 m, 0.9 m),
  1.49 m/s of speed change a second (ssv2 0.81) and no stop, where with the
  margin alone it changed speed by 1.82 m/s a second and stopped twice. It
  comes up behind the ego later than in ssv2 (13 s, ssv2 5 s): it starts
  slower.
* A `ParameterCondition` on a parameter that nothing in the scenario sets, and
  no variation changes, is compared once, when the document is made.
* `<entity>.currentMinimumRiskManeuverState.state` of an entity Autoware does
  not drive is `NORMAL`.
* Autoware's `left_uncrossable_boundary_distance` and
  `right_uncrossable_boundary_distance` are measured by the document itself,
  as control_evaluator measures them: from the left (front left to rear left
  corner) or right long side of the ego's body to the road borders
  (boundary_departure_checker's default uncrossable type, `road_border`) on
  that side, in plan. A border segment touching a side is `0` from it; one
  touching neither counts for the nearer side only. The body is the ego's
  bounding box, where Autoware takes the footprint from its vehicle_info.
  Where no border is in reach Autoware reads its search distance (its largest
  footprint offset plus 5 m); the document measures to the nearest border on
  that side however far, and with none there the condition does not hold. A
  rule that holds at a large distance (`greaterThan`, `greaterOrEqual`) may
  then differ, and the conversion warns.
* An ego Autoware drives brakes as Autoware does: the document gives
  `ego_decel_max_mps2` (max 2.5 m/s², Autoware's `limit.min_acc`) and
  `ego_pace_decel_mps2` (1.0 m/s², its `normal.min_acc`), which the preview's
  driver takes as `limits.max_decel_mps2` and `limits.pace_decel_mps2`. The
  driver's own (4.0 and 1.5) braked 1.5 m/s² for a stopped car ahead where
  Autoware brakes under 1.
* Acceleration likewise: a document may give `ego_accel_max_mps2` (its max is
  the driver's `limits.max_accel_mps2`) and `ego_pace_accel_mps2` (its value is
  `limits.pace_accel_mps2`, how hard the ego pulls away to its pace). The
  conversion leaves them out; the driver's own are 2.0 and 1.5.
* An event whose every action is a shell command that does nothing (`:`,
  `true`, `echo ...`) is a check: a scenario waits for it by the state of its
  event, maneuver or act. It has no action in the document; a
  `completeState` (or `endTransition`) condition on it, or on what holds it,
  is `sticky` of the event's trigger after its act started -- done once that
  holds, and staying done, as ssv2's instant command completes. Any other
  state of such a check is not converted.
* A traffic signal phase of `duration: INF`, which ssv2 holds until an action
  moves the controller on, lasts 10^7 s: the framework holds a phase by its
  being long enough.
* A `DistanceCondition` to a position in the `lane` coordinate system is
  measured along or across the position's lane (`distance`, `distance_type`).
  Along it, it is signed, as ssv2 reads the position's lane position relative
  to the entity's: positive while the position is ahead, negative once the
  entity is past it (`signed`). A `greaterThan 0` is "not there yet", which
  measured unsigned held after the entity had passed the place. With
  `freespace` (in any coordinate system) it is measured from the entity's
  bounding box (`edge_to_edge`): the straight line to the nearest point of the
  box (0 with the place inside it, where ssv2 measures nothing), across the
  lane what is left beyond the box's reach, and along it, as ssv2 measures it,
  from the front to a place ahead of the entity's origin and from the rear to
  one behind, negative once the front is past it. In the entity's own frame a
  free-space longitudinal or lateral distance is measured as the straight line
  from its box (warned of). A position off its lane's centre (`offset`) is
  measured to that point (`t`).
* A lateral `RelativeDistanceCondition` in the `lane` coordinate system is
  read as the longitudinal one is: by ssv2's default routing (no
  `routingAlgorithm`), which changes no lanes, it is the signed offset, the
  lane's left positive (`signed`), and only to an entity in the triggering
  entity's lane (`in_its_lane`): one in a lane beside has no route to it, so
  no distance, and the condition does not hold. With another
  `routingAlgorithm`, which may change lanes, it is measured unsigned in the
  lane or a lane beside, and the conversion warns.
* A `RelativeClearanceCondition` is measured along the roads, in every lane of
  them, as ssv2 does without a `RelativeLaneRange`; one with a range is left
  out. Its `oppositeLanes`, which ssv2 reads and does not use, is not
  carried over. An entity no chain of roads reaches is clear, as in ssv2.
* A distance condition to a prop (a `MiscObject`) measures to the prop.
* An event's start trigger is evaluated in ssv2 only while its act runs, so a
  `conditionEdge: sticky` there latches on what happens after the act
  started. The document latches it there too: a standstill at the start of
  the run does not satisfy a check, in an act that starts later, that the
  ego stood still.
* Who drives an Autoware ego, ssv2 drives with Autoware's vehicle model: the
  scenario's `Axles` are often ssv2's defaults. `--vehicle-info` (the
  `vehicle_info` option) takes Autoware's `vehicle_info.param.yaml`: its
  `wheel_base`, `wheel_tread` and `max_steer_angle` are the ego's
  `specified_vehicle` wheelbase, track and turning radius, which the preview's
  driver turns no tighter than. The box stays the scenario's, which ssv2 sizes
  from the same file.
* A `SpeedAction` at a `rate` is driven at the rate's size: ssv2 takes the
  absolute value as the vehicle's acceleration and deceleration limit, and a
  deceleration is often written negative.
* An initial speed given with a change over time (a `linear` `rate`, for
  example) starts from rest: ssv2 runs it from the entity's speed as the run
  begins, so the vehicle pulls away at the rate. Spawned at the target, it
  was at speed at once.
* ssv2 places an entity by its reference point (a vehicle's rear axle), its
  box offset from it by the `BoundingBox` `Center`; the framework places an
  entity by its box centre. A teleport, in the init phase or during the run,
  and an added entity are placed with the box centre where ssv2 has it: the
  `Center`'s `x` along the entity's heading and `y` across it. Placed at
  ssv2's place, a vehicle whose `Center` is 1.4 m ahead sat 1.4 m behind.
* ssv2 resolves a relative position when the action runs. In the init phase
  that is where the reference entity spawns, and the spawn is placed from
  there. A teleport during the run and an added entity are placed against
  where the reference is as the action fires, with the card's `relative_to`
  ([Placed against another entity](logical_scenarios.md#placed-against-another-entity-relative_to)):
  a `RelativeObjectPosition` as `dx`, `dy` in its frame, a
  `RelativeLanePosition` as `d_lane`, `ds`, `offset` along its lane, a
  relative `Orientation` as `dyaw`. `dx` and `ds` are measured between the
  reference points, with the reference's origin taken as its box centre.
  Past a fork, the run goes on along the lane that turns least (then the
  lowest id), as any relative lane place does, where the importer's own
  placement from the spawn goes straight on: the two can differ there.
  An added entity is declared where its place is from the reference's spawn,
  which the run uses while the reference is not in the scene. A
  `RelativeWorldPosition`, an absolute `Orientation` and a `dsLane` have no
  `relative_to` form: the first two are placed from where the reference
  spawns, as in the init phase, and a `dsLane` is left out (an
  error). So a `RelativeWorldPosition` during the run still lands where the
  reference started, not where it is as the action fires.

Where the document measures less than ssv2 does:

* A lateral `RelativeDistanceCondition` in the `lane` coordinate system: ssv2
  follows its route to the target as far as it goes; here the triggering
  entity's lane is followed straight on only, within 200 m each way (and,
  with another `routingAlgorithm`, a lane beside it) ([trajectory.md](trajectory.md)), so a target in the oncoming lane, in
  a lane reached only round the block, or on a road the lane turns off onto,
  is not measured and the condition does not hold; nor is one where lanelets
  overlap (a junction, where its turns merge into its exit, a fork's start)
  and which the two are on is not known, nor one facing along no lane where
  it is (a pedestrian crossing the road). With `freespace` the distance
  between the boxes is clamped at 0 where they overlap across the lane.

Beyond what ssv2 runs, the importer accepts a `RelativeLanePosition`:
scenario_simulator_v2 does not implement it (its interpreter throws
`UNSUPPORTED_ELEMENT_SPECIFIED` for it, and its `OpenSCENARIOSupport.md` lists
it as unimplemented), so there is no ssv2 behaviour to match. It is resolved
as OpenSCENARIO 1.x and the framework's `relative_lane_pose`
(`trajectory.relative_lane`, `docs/trajectory.md`) resolve one: `ds` on along
the reference entity's lane first, then `dLane` lanes across from the point
that comes to, abreast of it, and `offset` from that lane's centre. Past a
lanelet's end `ds` goes on along the lanelet tagged `turn_direction:
straight`, else the first that follows (back past a lanelet's start, the one
before it tagged `straight`, else the first), consistent with the route
straight on the importer gives a vehicle with no route of its own: a
`RelativeLanePosition {entityRef: ego, ds: 80}` from 50 m before a fork is
30 m along the branch straight on, not along the first branch listed. A
position `ds` cannot reach (the lane ends on the map) or with no lane
`dLane` across there (a junction lanelet has no lane beside it) is not
converted, and the conversion says why. The lane change target read straight on and a
pedestrian's default walk take the same lanelet at a fork, and a world
position is put on the lanelet the framework puts it on (the one whose
direction is nearest its heading, then the lowest id).

## What the conversion says

Each document comes with diagnostics. Each one names a place in the scenario:

* **error**: a part left out, because the framework has no equivalent
  (`LaneOffsetAction`, `UserDefinedValueCondition`, a stochastic
  distribution, …);
* **warning**: something carried over differently (for example, a speed change
  over a time is commanded at once);
* **info**: a choice the conversion made.

## How close the runs are

`test/data/ssv2/parity` holds scenarios written for ssv2 on the Nishishinjuku
map, with no Autoware, so every entity is an ssv2 NPC. `reference/` holds what
ssv2 22.0.0 did with each one. `test_ssv2_parity.py` (marked `slow`) converts
each scenario, runs it on the mini-carla with the ego on the TrafficManager
(`ego.entity=autopilot`), and compares the two runs. It checks the verdict,
and the ego's position up to the first junction. It compares box centres:
ssv2 records an entity's pose at its reference point, and the box centre is
the `BoundingBox` `Center` from it.

The verdicts agree in 9 of the 10 cases. Before the first junction, the ego
is within about 1 m of its position in ssv2 while it drives; where it stops
behind a vehicle, the TrafficManager's following distance leaves it up to
about 5 m short of ssv2's. Each run's driver accounts for the
remaining differences, not the conversion:

* CARLA's TrafficManager slows to about 15 km/h at the yield signs in a
  junction, which come from the map's `right_of_way` elements in the OpenDRIVE.
  ssv2's driver does not slow there, so the runs part after the first junction.
* The TrafficManager accelerates at about 2 m/s², while ssv2 uses the entity's
  `Performance.maxAcceleration`.
* The TrafficManager refuses a lane change into a lane the ego occupies. ssv2
  carries it out, and in `cut_in_sweep_0` the NPC hits the ego.

### Kashiwanoha

The same comparison by hand on Kashiwanoha, with ssv2's own example
scenarios and an OpenDRIVE made from the Lanelet2 map with roadgen. The ego
is an ssv2 NPC where the scenario has Autoware drive it.

| scenario | ssv2 | framework |
| --- | --- | --- |
| `RoutingAction.FollowTrajectoryAction-straight` | passes | passes |
| `all-in-one` | passes | passes |
| `cut_in`, 4 cases | pass (35.6 s) | pass (35.6 s) |

In `cut_in` the NPC's lane is a dead end on this map. Both drive it to the
lane's end and stop it there (ssv2 80 m on at 10.9 s, the framework 84 m on
at 14.0 s, slowing onto the end sooner). When the ego comes up, the lane
change fires on a vehicle standing at its lane's end: ssv2 finds no way into
the next lane and its lane change ends at once, and the framework's, whose
lane ends before the 10 m after which it would start, is no lane change and
ends too (#4531). The end condition, the ego at its goal and the lane change
complete, is met at the same time in both.

`all-in-one` is ssv2's own self-test; its counters, priorities, custom
commands and Autoware's maneuver state are left out (with errors), and the
rest converts. Every entity takes the way it takes in ssv2, and `vehicle-2`
and the ego keep within a few metres of their ssv2 positions. `vehicle-1`
starts a lane change into a lane that ends, and a second one, 8 m on, takes
it back to its lane. ssv2 crosses into the lane that ends for about a second
and turns back; the framework's lane change, waiting to cross halfway along
its 20 m, is dropped by the second (`keep`), and the vehicle stays in its
lane. From there it drives the lanes it drives in ssv2.
