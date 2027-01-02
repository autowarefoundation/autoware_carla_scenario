# Logical Scenarios from Routes

A *concrete* scenario names lanelets: the ego spawns on lanelet 242, an NPC
follows vertices in one map's coordinates. It runs on that map only.

A *logical* scenario describes the ego's drive as a **route pattern** -- "30 to
60 m of road with an oncoming lane, a signalised left turn with traffic coming
from the opposite approach, then up to 40 m out of it" -- and places every
other road user **relative to that route**. Any map with such a road can run
it: the route search finds every matching route of the map, and each match is
one concrete scenario.

This is the shape a recorded drive (a T4 scene) is transpiled into by
`scene_to_scenario_transpiler`: the ego's drive becomes the route pattern,
each NPC becomes a hidden entity that **appears** when the ego has progressed
to the point it was first seen, and then drives in `FOLLOW` mode along
waypoints that **advance on the ego's progress**.

```mermaid
flowchart LR
    doc["document.yaml<br/>route: segments..."] --> search["route search<br/>(on the run's map)"]
    search -->|match 0..N| exp["scenario-expand<br/>one case per match"]
    exp --> run["DeclarativeScenario<br/>ego on the match,<br/>route poses + route_progress"]
```

## The document

Everything is in the [Scenario IR](scenario_editor.md) (`ScenarioDocument`).
A full example, using every feature this page describes:

```yaml
version: 1
id: logical_left_turn
title: Left turn with an oncoming car and a pedestrian
timeout_seconds: 60

# --- The ego's drive, as a pattern of road ------------------------------------
route:
  segments:                       # in driving order
    - kind: lane
      length: {min: 30, max: 60}  # m along the route; either bound optional
      lanes_left: {max: 0}        # same-direction lanes to the left (count range)
      lanes_right: {}             # {} = any
      opposite_lane: "yes"        # any | yes | no (bare YAML yes/no accepted)
      shape: straight             # any | straight | curved_left | curved_right
      stop_line: any              # ends at one: the junction's way in, or within the ego's clearance short of its end (a stop sign's or a road marking's)
      traffic_light_stop_line: any
    - kind: junction
      turn: left                  # any | left | right | straight (never u_turn: the ego does not turn round)
      traffic_light: "yes"
      crossing_from_left: any
      crossing_from_right: any
      crossing_from_opposite: "yes"
      approach_from_opposite: any # any | yes | no: a way in from there at all
      form: any                   # any | crossroad | t_junction | y_junction
      crosswalk_entry: any
      crosswalk_exit: "yes"
    - kind: lane
      length: {max: 40}
  ego_spawn_s: 5.0                # ego spawns 5 m along the route
  ego_goal: true                  # ego's goal = route end ...
  ego_goal_margin: 2.0            # ... less 2 m
  match_index: 0                  # which match an unexpanded run takes
  max_matches: 64                 # 1..1000
  seed: null                      # null: sorted order; int: shuffled with it

entities:
  - {id: ego, kind: ego, driven_by: autoware}   # no spawn/goal needed: the route gives them
  - id: oncoming
    kind: vehicle
    vehicle_type: vehicle.tesla.model3
    spawn: {hidden: true}         # not spawned until a Spawn card; no lanelet needed
  - id: walker
    kind: pedestrian
    spawn: {hidden: true}

actions:
  # The oncoming car: brought in when the ego is 40 m short of the junction,
  # at 8 m/s, where its route starts (a Spawn card; a hidden entity with no
  # lanelet of its own needs a place: a route pose here, shift_max to take a
  # clear one further on); then its Set Goal card, triggered on the Spawn card
  # completing, drives it FOLLOW mode from 30 m before the junction on the
  # opposite approach and waits at the junction entry until the ego is 5 m
  # from it.
  - id: oncoming_enters
    type: spawn
    actor: oncoming
    trigger:
      type: route_progress
      params: {value: -40.0, anchor: "junction:0:entry"}     # entity: ego (default)
    params:
      speed_ms: 8.0               # its speed as it enters
      route_pose: "crossing junction=0 approach=opposite turn=straight distance=-30"
  - id: oncoming_drive
    type: routing
    actor: oncoming
    trigger:
      type: action_state
      params: {action: oncoming_enters, state: completeState}
    params:
      path_source: route
      mode: follow
      time_domain: none
      speed_ms: 8.0               # its pace
      route_vertices:
        - {kind: crossing, junction: 0, approach: opposite, turn: straight, distance: -30.0}
        - {kind: crossing, junction: 0, approach: opposite, turn: straight, distance: 0.0}
        - {kind: crossing, junction: 0, approach: opposite, turn: straight, distance: 25.0}
    advance_conditions:
      - vertex: 2                 # counted from 1
        condition:
          type: route_progress
          params: {value: -5.0, anchor: "junction:0:entry", rule: greater_than_or_equal}

  # A pedestrian: brought in when the ego enters the junction, and walks
  # across the exit crosswalk from its right end.
  - id: walker_enters
    type: spawn
    actor: walker
    trigger:
      type: route_progress
      params: {value: 0.0, anchor: "junction:0:entry"}
    params:
      speed_ms: 1.3
      route_pose: "crosswalk junction=0 leg=exit side=right along=-1.5"
  - id: walker_cross
    type: routing
    actor: walker
    trigger:
      type: action_state
      params: {action: walker_enters, state: completeState}
    params:
      path_source: route
      mode: follow
      time_domain: none
      speed_ms: 1.3
      route_vertices: |          # the editor's text form is accepted too
        crosswalk junction=0 leg=exit side=right along=-1.5
        crosswalk junction=0 leg=exit side=right along=6

  # The other route vertex kinds, for reference (an entity "lead" not shown):
  #   - {kind: lane, ds: 15.0, d_lane: -1, offset: 0.0, yaw: null, anchor: null}
  #   - {kind: opposite, ds: 10.0, lane: 1, offset: 0.0, yaw: null, anchor: "segment:0:start"}
  #   - {kind: roadside, ds: 20.0, side: left, kerb_distance: 1.0, yaw: null, anchor: start}

assertions:
  pass:
    - type: route_progress
      params: {value: -2.0, anchor: end}
  fail:
    - type: timeout
      params: {timeout_seconds: 60}
```

### `route` -- the route search

| Key | Type | Default | Meaning |
|-----|------|---------|---------|
| `segments` | list | -- (required, >= 1) | The pattern, in driving order. Each item is a lane or a junction segment, told apart by `kind`. |
| `ego_spawn_s` | float >= 0 | `0.0` | The ego spawns this far along the route (route s). Must lie on the route. |
| `ego_spawn_d_lane` | int | `0` | The ego spawns this many same-direction lanes across from the route at `ego_spawn_s` (`+1` one towards `ego_spawn_side`, `-1` one away), as a `lane` route vertex's `d_lane` counts them: an ego that must **change lanes** to follow the route to its goal ([An ego that changes lanes](#an-ego-that-changes-lanes)). |
| `ego_spawn_side` | `left` / `right` / `kerb` / `opposite` | `left` | The side a positive `ego_spawn_d_lane` goes towards, read at the spawn as a `lane` route vertex's `side` ([Sides named by the traffic](#sides-named-by-the-traffic)): `kerb` spawns towards the kerb on a left- and on a right-hand map alike. |
| `ego_goal` | bool | `true` | The ego's goal is the route's end (less `ego_goal_margin`). With `true` the ego must not name a goal of its own (validation error); set `false` to keep the ego's own goal. `true` or `false`, or one of their spellings as [the run's switches](usage.md#the-switches) take (`"false"`, `"off"`, `"no"`, `0` are false); anything else (`ture`, `2`) is refused, naming `ego_goal`. |
| `ego_goal_margin` | float >= 0 | `0.0` | How far before the route's end the goal is; further back where the place the ego stops for a traffic light (its stop line, or where a light with none is stopped for) would be less than half the ego's length plus 1 m past it (`ego_length_m`; 3.35 m for the nominal 4.7 m car), along the route or any way on past its end, so the goal stays short of where the ego stops for a red light ([Stop lines](#stop-lines)). A searched route already ends that far short of one. The goal must be ahead of the spawn. |
| `match_index` | int >= 0 | `0` | Which match a run that was **not** expanded takes, counted over the matches the expansion makes cases of (those the ego can be placed on, none through an excluded lanelet): match `N` is the expansion's route case `N`. Must be below `max_matches` (validation error). |
| `max_matches` | int 1..1000 | `64` | How many matches the search returns at most, counting only those a case is made of: a match the ego cannot be placed on, or one through an excluded lanelet, is skipped before the cap, and the search goes on to the next (#4227). |
| `ego_stops` | list | `[]` | Places along the route where the ego stops on its way to its goal, and for how long ([An ego that stops on the way](#an-ego-that-stops-on-the-way-bus-stops)). |
| `timeout` | mapping or null | `null` | How long each case may run, worked out from its match: `scenario.timeout_seconds` written into every case in place of the document's `timeout_seconds` ([A timeout from the route](#a-timeout-from-the-route)). |
| `seed` | int or null | `null` | `null` keeps matches sorted (by lanelet ids, then start); an int shuffles the full list with `random.Random(seed)` before the skips and `max_matches` cut it -- a deterministic sample spread over the map. |
| `ego_width_m` | float > 0 or null | `null` | The width (m) of the ego the route has to hold: a specified ego's -- which the vehicle the ego is driven as (`ego.vehicle_type`) need not match -- or that vehicle's bounding box on the server the cases run on, which whoever expands reads there and sets (`+sweep.route.ego_width_m=...`). A match on which a lane the ego drives in between its spawn and its goal, outside junctions, is narrower than this -- measured at each point of the lane's centreline, to its left bound plus to its right -- cannot place the ego, and is skipped by an expansion and by a run that was not expanded alike, so both count the same list (`match_index`). A run logs how its `ego.vehicle_type`'s width on its server compares, and warns of a vehicle wider than this, which may leave a lane the search kept; it refuses none. `null` checks no width (#4295, #4306). |
| `road_user_width_m` | number > 0, expression or null | `null` | The width (m) of the widest road user driven along the ego's own lanes, ahead of it or behind -- the most its `size.width` range lets it be, or its width. A match on which a lane between the ego's spawn and its goal, outside junctions, is narrower than this cannot place it, and is skipped as one too narrow for the ego is (#4339). `null` checks no width. |
| `ego_length_m` | float > 0 or null | `null` | The length (m) of the ego the route has to stop, set as `ego_width_m` is (a specified ego's, or the box of the vehicle the ego is driven as; `+sweep.route.ego_length_m=...`). The route's end and the goal are kept half of it plus 1 m short of where the ego stops for a traffic light: the route's checks (`route_progress`, a distance to the goal) measure the ego's origin, at its box's centre, and stopping for a red light the driver stops its front at the line and may settle up to 1 m short of that (`liveness_stop_gap_m`), so the origin rests no further short of the line than that. `null` takes the driver's nominal 4.7 m car: 3.35 m; a vehicle.fuso.mitsubishi (8.184 m) 5.09 m ([Stop lines](#stop-lines)). |
| `kerb_pass` | mapping or null | `null` | A road user that passes the ego on its kerb side (or its opposite side), and the room a match must have for it: `{width_m, clearance_m, ego_offset_m, from_anchor, from_ds, to_anchor, to_ds, side}` ([A road user passing on the kerb side](#a-road-user-passing-on-the-kerb-side)). Needs `ego_width_m`. `null` checks no room. |
| `ego_minimum_turning_radius_m` | float > 0 or null | `null` | How tight the ego turns (m): the circle its outer front wheel's centre draws at full lock, as a specified ego's `minimum_turning_radius_m` gives it (`+sweep.route.ego_minimum_turning_radius_m=...`). A match whose route bends tighter, anywhere between the ego's spawn and its goal (the route's end without one), junctions included, than the ego's rear axle's centre can follow at full lock -- the circle the STL driver bounds its paths to (`limits.max_curvature_per_m`), worked out as a preview gives it the driver -- cannot place the ego, and is skipped by an expansion and by a run that was not expanded alike, as one too narrow for it is ([A route the ego can turn on](#a-route-the-ego-can-turn-on)). `null` checks no bend. |
| `ego_wheelbase_m`, `ego_wheel_tread_m` | float > 0 or null | `null` | The ego's wheelbase and front track (m, centre to centre), as a specified ego's `wheelbase_m` and `wheel_tread_m`: with them the rear axle's circle is `sqrt(R^2 - L^2) - T / 2` of `ego_minimum_turning_radius_m` `R`; without them `R` itself, the larger circle, so a route is held no looser than the ego turns. Both or neither, only with `ego_minimum_turning_radius_m`, which must be longer than the wheelbase and leave the rear axle a circle (validation error). |
| `kerb_offset` | bool | `false` | Give each case of a match the kerb's largest distance from the route's centreline (m), over the route's first segment from the ego's spawn to the segment's end, outside junctions, as `scenario.route.kerb_offset_m`: the kerb a `roadside` pose finds, measured at each point of the map's centrelines there. `sweep.relations` can read it, as [below](#sweep): how far across the ego has to move to pass a vehicle stopped at the kerb, say. A match with no kerb to measure there is skipped. The key is left out of the case's draws' seed and of the scenario hash. |
| `speed_limit` | bool | `false` | Give each case of a match the lowest posted speed limit (km/h) of the road the ego starts on, as `scenario.route.speed_limit_kmh`, so `sweep.relations` can bound the ego's initial speed case by case: `ve_ms * 3.6 <= scenario.route.speed_limit_kmh`. This takes the place of a first segment's `speed_limit: {min: ...}`, which drops every slower road, such as the quiet streets where the unsignalised crossroads are. The stretch runs from the ego's spawn along the route's first segment. It stops at the first junction lanelet past the spawn, or else at the segment's end. It takes every route lanelet it overlaps, including the one the ego spawns on (a junction lanelet too), plus the lanelet the ego spawns on when `ego_spawn_d_lane` puts it beside the route. Why only this stretch: an ego that starts faster than the limit where it starts has to brake hard at once, and fails its deceleration requirement whatever it does. A lower limit further on (a junction's turn, the street after it) it reaches with room to slow down. A limit is read as a segment's `speed_limit` range reads it: Lanelet2's `speed_limit` tag, a number with or without `km/h`. A lanelet with no tag sets no bound. A match with no tagged lanelet on the stretch is skipped. A relation can read no unbounded value, and a run there falls back to the simulator's own limit, which the search cannot see. The key is left out of the case's draws' seed and of the scenario hash. |
| `anchors` | list or null | `null` | The anchors placed on the map's geometry (`junction:K:centre`, `junction:K:stop`, `segment:K:crosswalk`, `cross:...`) that the scenario reads on its route: written by the document, from its ego stops, kerb pass, route vertices and route poses and its `route_progress` / `route_arrival_time` conditions -- a card with `enabled: false` aside, with its trigger and waypoint conditions, and so is every action of an entity with `enabled: false` (the cards the compiler leaves out; the assertions are always read). An `enabled` expression (`${on}`) still counts, in every case: the anchors are those of the document as written, so the expansion's list and a run's are one. An anchor written as an expression (`junction:${k}:stop`) is not read, and no match is skipped on it. A match on which one of them does not resolve is skipped, as one the ego cannot be placed on is, by an expansion and by a run that searches the map itself alike: no case is made that cannot run. |

The distances must be finite numbers (`nan`, `inf`, a boolean and a blank are
refused; an absent key is the default, as `null` is in a `sweep.route`), and the counts
(`match_index`, `max_matches`, `seed`) whole numbers: `2` or `2.0`, not `2.5`
or a boolean. A range's `min` and `max` are numbers too: `null` leaves a bound
open, and a boolean or a blank is refused, naming the bound. This holds for a hand-written `sweep.route` and a Hydra override
(`sweep.route.ego_spawn_s=...`) as for the editor's document.

A specification may give the ego's real vehicle, which the vehicle the run drives (`ego.vehicle_type`) need not match. The ego entity keeps it as `specified_vehicle` (#4311): `length_m` and `width_m`, and optionally `category`, `height_m`, `wheelbase_m`, `wheel_tread_m` (the front track) and `minimum_turning_radius_m` (the outer front wheel's circle at full lock). Each number is finite and above 0. Only the ego may have one. Nothing at run time reads it. It is there so that whoever runs the document can pick the nearest vehicle, hold `route.ego_width_m` to its width and `route.ego_minimum_turning_radius_m` (with `ego_wheelbase_m`, `ego_wheel_tread_m`) to how tight it turns, give the driver its turning limit, and say how far the run's vehicle is from it.

```yaml
entities:
- id: ego
  kind: ego
  specified_vehicle: {category: bus, length_m: 7.2, width_m: 2.4, height_m: 3.0,
                      wheelbase_m: 4.7, wheel_tread_m: 1.7, minimum_turning_radius_m: 8.0}
```

**Lane segment** (`kind: lane`) -- a stretch of road between junctions (no
junction lanelet: a lanelet with a `turn_direction` tag is one unless it runs
abreast of an untagged lane, as a turn pocket does, or leads only into such
approach lanes, as the flare into a pocket does,
[Turn pockets](odd.md#turn-pockets)):

| Key | Values | Meaning |
|-----|--------|---------|
| `length` | `{min, max}` metres | Its length along the route. No `max`: grown to at most **300 m**, so a `min` above 300 m needs a `max` (refused otherwise). |
| `lanes_left`, `lanes_right` | `{min, max}` counts | How many same-direction lanes lie on that side, on **every** lanelet of the segment, counted outwards abreast of its middle: routing-graph neighbours (lane-changeable or not), and lanes the graph does not relate that lie just beyond the outer bound ([Lanes beside](#lanes-beside)). `{min: 1}` reads "at least one". |
| `lanes_kerb`, `lanes_offside` | `{min, max}` counts | The same, the side named by the traffic: towards the kerb, and towards opposite traffic ([Sides named by the traffic](#sides-named-by-the-traffic)). A segment gives `lanes_left` / `lanes_right` or these, not both. |
| `opposite_lane` | `any` / `yes` / `no` | Whether an opposite-direction lane runs beside the road, on every lanelet of the segment (`yes`) or on none (`no`). |
| `opposite_lane_gap` | `{min, max}` metres | How wide the unmapped area between the road and its opposite lane is, on **every** lanelet of the segment, abreast of its middle ([Opposite lanes](#opposite-lanes)): 0 where they share a bound, a median's width where the map leaves one between them. A gap a barrier lies across (a road border, kerb, fence, guard rail or wall: a kerbed median island) is no way into the opposite lane and holds no range either. A lanelet with no opposite lane holds no range, so the key asks for one; `opposite_lane: "no"` with it is refused. `{max: 2.5}` reads "an opposite lane a driver crossing at most 2.5 m of unmapped ground can pull into". |
| `shape` | `any` / `straight` / `curved_left` / `curved_right` | By the **net heading change** from the segment's start point to its end point: within +-15 deg is `straight`, above +15 deg (anticlockwise) `curved_left`, below -15 deg `curved_right`. An S-bend with no net change reads straight. The turn is added up along the segment, so a loop ramp turning 270 deg left is `curved_left` (#3216). |
| `stop_line` | `any` / `yes` / `no` | Whether the segment ends at a stop line no traffic light governs: a stop sign's or a road marking's ([Stop lines](#stop-lines)): the line of the way into the junction it leads into, wherever it lies along the lane, or another lying no more than half the ego's length plus 1 m short of where the segment ends, and not past it. A detection area's line is not one. |
| `traffic_light_stop_line` | `any` / `yes` / `no` | Whether the segment ends at a traffic light's stop line, read the same way. |
| `private` | `any` / `yes` / `no` | Whether its lanelets are tagged `location=private` -- a car park, a filling station, a private drive: every lanelet of the segment (`yes`) or none (`no`). A route leaving a car park for the road is `private: yes` lane, `private: yes` junction, `private: no` lane. |
| `crosswalk` | `any` / `yes` / `no` | Whether a crosswalk crosses the segment between its start and its end **away from the junctions it meets** -- a mid-block crosswalk ([Crosswalks](#crosswalks)): not within 10 m of a junction, where it crosses the junction's leg (`crosswalk_entry` / `crosswalk_exit`). `crosswalk segment=K` places on it and `segment:K:crosswalk` measures from it. |
| `speed_limit` | `{min, max}` (km/h) | The speed limit (Lanelet2's `speed_limit`) of every lanelet of the segment that has one; a lanelet without one holds any range. An ego that starts at a speed (`initial_speed_kmh`) must not start on a slower road, or it has to brake to the limit at once. A first segment with `speed_limit: {min: <that speed>}` avoids that, but drops every slower road. To keep them, set the search's own `speed_limit: true` instead and bound the speed per case by a relation (`ve_ms * 3.6 <= scenario.route.speed_limit_kmh`). |

**Junction segment** (`kind: junction`) -- the ego's way through a junction:
one to four consecutive junction lanelets (carrying `turn_direction`, no
turn pocket):

| Key | Values | Meaning |
|-----|--------|---------|
| `turn` | `any` / `left` / `right` / `straight` / `kerb` / `offside` | The lanelets' `turn_direction`: `straight` when all are straight, else the one non-straight tag (lanelets turning both ways match only `any`). `kerb` is the turn towards the kerb, `offside` the one across opposite traffic ([Sides named by the traffic](#sides-named-by-the-traffic)). Not `u_turn`: the ego does not turn round (refused, saying so), and a way through that turns round (by 165 degrees or more, whichever road it leads onto) is another vehicle's path (`paths: [{turn: u_turn}]`), whatever its tags (#3608). |
| `traffic_light` | `any` / `yes` / `no` | Whether a traffic light governs the way in: the light whose stop line the lane entering it ends at (as `traffic_light_stop_line` reads it), or a traffic light with no stop line at all regulating one of its lanelets -- the way's first lanelet read with its twins, the other junction lanelets leaving the same lane that turn the same way ([Stop lines](#stop-lines)): a way taking a twin of the lanelet holding the light is signalised too. A lane segment's `traffic_light_stop_line` and the junction's `traffic_light` after it therefore never disagree. |
| `traffic_light_arrow` | `any` / `yes` / `no` | Whether such a traffic light has an **arrow bulb for the ego's turn**: a light bulb of its `light_bulbs` (an Autoware map's) whose `arrow` is `left`, `right` or `up` (straight on) for the way the ego turns, or names it among values joined by `_` (`up_left`). A turn at a signal with an arrow for it and one without are different scenarios: the arrow holds the traffic the ego would otherwise yield to. `yes` and `no` both require a signalised junction; only `any` matches an unsignalised one; with `traffic_light: "no"` they match nothing. |
| `crossing_from_left` / `_right` / `_opposite` | `any` / `yes` / `no` | Whether a lanelet of the same junction, entering it **from that approach, conflicts** with the ego's way (see *Junctions* below). |
| `approach_from_left` / `_right` / `_opposite` | `any` / `yes` / `no` | Whether a path through the same junction **enters it from that approach** at all, conflicting with the ego's way or not (see *Junctions* below). Unlike `crossing_from_X: "no"`, `approach_from_X: "no"` does not match a junction whose approach X has a way in that stays clear of the ego's. |
| `crossing_from_kerb` / `_offside`, `approach_from_kerb` / `_offside` | `any` / `yes` / `no` | The same, the approach named by the traffic ([Sides named by the traffic](#sides-named-by-the-traffic)). A segment gives `crossing_from_left` / `_right` or `crossing_from_kerb` / `_offside`, not both (and so for `approach_from_*`). |
| `form` | `any` / `crossroad` / `t_junction` / `y_junction` | The junction's shape by its **arms**, the ego's own and those only leaving it included (see *Junction forms* below). |
| `crosswalk_entry` / `crosswalk_exit` | `any` / `yes` / `no` | Whether a crosswalk crosses the ego's path on the way in / out (see *Crosswalks* below). |
| `private` | `any` / `yes` / `no` | Whether the ego's way through the junction is tagged `location=private`, on every one of its lanelets (`yes`) or none (`no`), as for a lane segment. |
| `length` | `{min, max}` (m) | The length of the ego's way through the junction (its junction lanelets' centrelines); open by default. |
| `sight_left` / `_right` / `_opposite` | `{min, max}` (m) | The **sight distance** on that side: how far down the roads entering the junction from it a driver waiting at the junction sees an approaching car, past the buildings, walls, hedges and trees of the map's **point cloud map** (see *Sight distances* below). A blind corner is a short one: `sight_left: {max: 20}`. Asked for -- a `min` above 0 or a `max` below 100 --, the side must have a way in, and the map must be a content pack's Autoware map with a point cloud map (refused otherwise); open by default. A range holding every sight distance (`{min: 0}`, `{max: 100}`) asks for nothing, so an expression can turn it off; one no sight distance can be in -- a `min` above 100 or a negative `max` (a bare number is both) -- is refused (see *Sight distances* below). |
| `sight_kerb` / `sight_offside` | `{min, max}` (m) | The same, named by the traffic rather than the direction ([Sides named by the traffic](#sides-named-by-the-traffic)), so one document asks for the same corner on either. A segment gives `sight_left` / `sight_right` or these, not both. |
| `paths` | list of `{approach, turn, before, after, path, crosses, private, width_m}` (default none) | Other paths through the junction it must have: a member entering from `approach` (`same`, `left`, `right`, `opposite`, or `kerb` / `offside`) whose path turns `turn` (`left`, `right`, `straight`, `kerb` / `offside`, or `u_turn`). It need not conflict with the ego's way. `u_turn` is a path the map has that **turns round**: its heading turns by at least 165 degrees (`U_TURN_MIN_DEG`) from the end of the lane leading into it, along its junction lanelets, to the start of the lane it leads onto (`MapFeatures.u_turn_exit`, `path_heading_change`). Nothing else counts -- not its `turn_direction` tags, not which road it leads onto, not what lies beside it -- so the other way of the approach road across a median of any width, a frontage road, or a side road forking back that sharply are all U-turns, and a road forking back less sharply is a `left` or `right` path. A junction with no U-turn lanelet has no such path, though a Turn at Junction card with `direction: u_turn` still turns a vehicle round there along a turn it lays (see [A junction U-turn](trajectory.md#turning-round-in-a-junction-turn-at-junction-u_turn)). The ego's own way is never one: a junction segment's `turn` refuses `u_turn`, and a way through that turns round matches no junction segment (#3608). `before` / `after` (ranges, m, open by default) bound the road the path runs on before the junction and after it (see *Junctions* below). What a `crossing` pose with that approach and turn needs. With `path` (from 1) the junction has at least that many such paths, and `before` / `after` bound the `path`-th from the left: what a crossing pose naming that `path` needs. `crosses` (`any` / `yes` / `no`) asks whether that path's centreline crosses the ego's way: what a crossing pose with `origin=cross` or a `cross:` anchor on it needs (see *Junctions* below). `private` (`any` / `yes` / `no`) asks whether that path's first junction lanelet is tagged `location=private`: a car leaving a car park across the ego's way is `private: yes` there; what a crossing pose with `private=yes` needs. `width_m` (m, or an expression; default none) is the width of the widest road user driven along that path (the one a crossing pose takes): a lane of the path outside the junction narrower than it, or a lanelet of the path that neighbours one of the ego's way (they share a bound, either way) with their centrelines nearer than half of it and `ego_width_m`, skips the match: that road user does not fit, or cannot pass the ego side by side (#4339). |

Unknown keys are refused (`extra="forbid"`), so a typo is an error, not a
silently ignored constraint. A junction segment does not take lane keys and
vice versa.

A lane segment's `shape` and a junction segment's `turn` left null are `any`,
as when absent. Any value not in the table is refused, showing it -- `false`,
`0` or `''` too, which used to read as `any` and so let a mistyped constraint
match every segment (`segments[0].shape must be one of [...], got False`). A
path's `approach` and `turn` and a segment's `kind` have no default: null is
refused the same way.

### An ego that changes lanes

A match is a chain of lanelets with no lane change, and the ego's goal is on
it. To ask for a drive in which the ego must change lanes -- into the right
lane before a right turn, say -- spawn it beside the route:

```yaml
route:
  segments:
    - {kind: lane, length: {min: 60}, lanes_left: {min: 1}}   # a lane to the left
    - {kind: junction, turn: right}
    - {kind: lane, length: {max: 40}}
  ego_spawn_s: 5.0
  ego_spawn_d_lane: 1        # one lane to the left of the route
```

With `ego_spawn_side: kerb` (and `lanes_kerb` for `lanes_left`,
`turn: offside` for `turn: right`), the same document spawns the ego one lane
towards the kerb before a turn across opposite traffic, on a left- and on a
right-hand map alike ([Sides named by the traffic](#sides-named-by-the-traffic)).

* The spawn is `ego_spawn_s` along the route, then `ego_spawn_d_lane` lanes
  across, by the rule a `lane` route vertex's `d_lane` follows (routing-graph
  neighbours or the lane found beside by position, at the point abreast).
* The goal stays on the route, so the ego changes lanes to reach it. A match
  on which the spawn has no such lane, or from which the routing graph has no
  route to the goal (lane changes included -- a solid line refuses one), is a
  match the ego cannot be placed on: an expansion and an unexpanded run alike
  skip it, and it does not count against `max_matches` -- the search goes on
  until it has that many matches the ego can be placed on, or the map has no
  more, so `max_matches: 2` still finds the one road of a big map that
  suits (#4227). So is one whose lane route -- from the spawn through the route's
  lanelets after the one abreast of it, as a run hands them -- leaves the
  route and the lanes beside it: where the map allows no lane change onto
  the route before its next lanelet (a line tagged `lane_change=no`, as
  Autoware maps mark many dashed lines), that route goes on along the ego's
  own lane and round the block back, with no lane change in it.
* Route s, anchors and `route_progress` are measured on the route as ever:
  the ego is projected onto it abreast, so it starts at about `ego_spawn_s`.
  To require that the ego has changed lanes, also ask that it came close to
  a place on the route's own lane, held once it has (`sticky`): a `distance`
  to `lane anchor=end ds=-6` at most `1.5` m.
* A `carla_driver` ego is shown the road ahead along its lane route to the
  goal, routed onto the lane beside it just ahead of the spawn where that
  lane leads on to the route (the shortest path could change lanes anywhere
  the lanes run side by side). It starts on the route's own lane, so the ego sees itself a lane off
  it and changes lanes as a driver does: the STL driver lights the indicator
  and moves across once it has been lit for 3 s
  (`Signalling.lane_change_lead_s`). Where the route changes lanes further
  on, the road ahead moves across onto the next lane over the middle of the
  lanelets side by side.
* Ask for the lane in the segment (`lanes_left: {min: 1}` for `+1`), so the
  search finds only roads that have it.

### A timeout from the route

A document's `timeout_seconds` is one number for every case, while the route
search matches routes of many lengths: a long junction crossed at a turn's
speed takes a minute where a short one takes seconds. A timeout long enough
for the longest match lets a case that stands still run that long too. With
`timeout`, each case gets its own:

```yaml
route:
  segments: [...]
  timeout:
    lane_speed_mps: 5.0      # a lane segment driven at 5 m/s at least
    junction_speed_mps: 1.5  # a junction crossed at 1.5 m/s at least
    margin_s: 30.0           # starting off, stopping at the goal, a red light
```

The expansion writes `scenario.timeout_seconds` into each case: `margin_s`,
plus the match from the ego's spawn (`ego_spawn_s`) to its goal (the route's
end less `ego_goal_margin`; the route's end with `ego_goal: false`) driven at
`lane_speed_mps` along its `lane` segments and at `junction_speed_mps`
through its `junction` segments, plus every ego stop's `dwell_s`, rounded up
to a tenth of a second. `lane_speed_mps` and `junction_speed_mps` are
required and positive, `margin_s` is not negative (`0` by default). A match
whose timeout is not finite (a huge `margin_s` or stop `dwell_s`, a tiny
speed) is refused,
naming `sweep.route.timeout`. A run
that sets `scenario.timeout_seconds` itself is refused, as it is for the
other keys a route match sets; a run that was not expanded keeps the
document's `timeout_seconds`. A `timeout` failure condition the document
lists keeps its own `timeout_seconds`.

### An ego that stops on the way: bus stops

A route bus stops at a bus stop, stands while its passengers board, and pulls
out again. `ego_stops` lists such places along the route, in the order the
ego comes to them (#3528):

```yaml
route:
  segments:
    - {kind: lane, length: {min: 80, max: 150}}
    - {kind: junction}
    - {kind: lane, length: {max: 40}}
  ego_stops:
    - {anchor: "junction:0:entry", ds: -40, offset: 1.0, dwell_s: 15}
```

| Key | Type | Default | Meaning |
|-----|------|---------|---------|
| `anchor` | anchor or null | `null` (the route's start) | The named point `ds` counts from ([Anchors](#anchors)). |
| `ds` | float | `0.0` | Metres along the route from the anchor. It must put the stop ahead of the ego's spawn: with the default `ego_spawn_s` of 0, a stop left at the defaults (`anchor: null`, `ds: 0`) is at the spawn and is refused. |
| `offset` | float | `0.0` | Metres off the lane's centreline, positive towards `side`. |
| `side` | `left` / `right` / `kerb` / `opposite` | `left` | The side a positive `offset` is towards, as a `lane` route vertex's `side`: `side: kerb` with `offset: 1.0` is 1 m towards the kerb on a left- and a right-hand-traffic map alike. |
| `dwell_s` | float > 0 | `10.0` | Seconds the ego stands there before it is sent on. |

The validator checks each stop's anchor as it does a route vertex's: the
segment or junction index it names must exist in the pattern, and a `cross:`
anchor on a path the search does not ask to cross (`crosses: "yes"`) is
warned about.

* The ego is first routed to the first stop, as it is to its goal: the
  route's lanelets up to the stop are its waypoints. Its goal (`ego_goal`, or
  its own) becomes the last leg's.
* Once it has stood still for `dwell_s` within 5 m of a stop along the route,
  it is re-routed to the next stop, or its goal -- a Routing action on the
  ego with the id `ego_stop_<i>_depart` (`i` the stop's index in `ego_stops`,
  from 0). It is not a card of the document, but a trigger or an assertion
  can name it as it names one, with an `action_state` condition: a road user
  that overtakes the bus as it pulls out, say, spawns once the ego has been
  sent on (`completeState`):

  ```yaml
  actions:
    - id: overtaker_enters
      type: spawn
      actor: overtaker
      trigger:
        type: action_state
        params: {action: ego_stop_0_depart, state: completeState}
      params: {route_pose: "lane ds=-30"}
  ```

  Only the departures are actions; the validator knows one per stop, and
  refuses one a document without that stop names, and a document action whose
  own id is one of them. Where the ego is not stopped (no goal, below), the
  departures never start: a condition naming one sees `standbyState`.
* The stops must lie in order along the route, ahead of the ego's spawn
  (`ego_spawn_s`, or the spawn an expansion wrote) and before its goal; a
  stop at the spawn or behind it, like one out of order, is refused, naming
  each stop's anchor and `ds` with its route s, and the spawn's and the
  goal's route s (#3544). With the default `ego_spawn_s` of 0, the ego
  spawns at the route's start, so a stop left at `anchor: null`, `ds: 0` is
  at the spawn and refused: give it a `ds` that puts it ahead. With no goal
  (`ego_goal: false` and none of its own) there is nothing to route on to:
  the ego is not stopped, with a warning.
* The ego stops because it is routed there, so its driver must stop at its
  goal: an Autoware ego does (pulling over towards the kerb when the stop is
  off the centreline, as its goal planner does); a driver policy that drives
  through its goal does not stop there.
* A driver shown the road ahead rather than a goal (`carla_driver`) is
  shown it ending at the stop while it is routed there, and the road on past
  it once it is sent on: the STL driver stops at a route's end
  (`stop_at_route_end`, `stl_driver/docs/RULES.md`). A stop off the
  centreline (`offset`) is where that road ends: over the last 20 m before
  the stop it eases off the lane's centreline to the offset, as a half
  cosine, so the ego pulls over and stands there, parallel to the lane
  (#3564). The run's recorded route (the trajectory log's) is still the
  lanes' centre line.
* Few Lanelet2 maps mark bus stops, so the stop is placed against the route,
  like every other route pose, and the scenario runs on any map. Ask for a
  lane segment long enough to hold it, with the kerb on the side `offset`
  points to (`lanes_kerb: {max: 0}` with `side: kerb`).

### A route the ego can turn on

A route may bend tighter than the ego can turn: a junction connector drawn
with a kink, or a tight corner a large vehicle cannot take. The driver then
finds no plan it can drive there, and the ego stands until the timeout. The
route search's `ego_minimum_turning_radius_m` skips such a match:

```yaml
route:
  segments: [...]
  ego_width_m: 2.5
  ego_minimum_turning_radius_m: 6.0   # the outer front wheel's circle at full lock
  ego_wheelbase_m: 4.0                # with the track: the rear axle's circle
  ego_wheel_tread_m: 2.0
```

- The ego is held to the circle its rear axle's centre draws at full lock,
  the path the STL driver bounds (`limits.max_curvature_per_m`):
  `sqrt(R^2 - L^2) - T / 2`, here `sqrt(36 - 16) - 1 = 3.47 m`. Without
  `ego_wheelbase_m` and `ego_wheel_tread_m`, `R` itself (here 6 m): the
  larger circle, which keeps no route the ego cannot follow and may skip one
  it could. A preview gives the driver its bound the same way, from the
  ego's `specified_vehicle`: write these from the same numbers.
- The route's bend is read on its reference line (the centrelines of its
  lanelets end to end), junctions included, from the ego's spawn to its
  goal, every 0.25 m: at route s `s`, the radius of the circle through the
  line at `s - 2`, `s` and `s + 2` m. Over that 4 m window -- the stencil the
  driver's route table reads its curvature over, about a wheelbase -- a kink
  of a few tens of degrees within a metre reads as the tight bend a vehicle
  has to make to follow it, while a map's vertex noise does not. A match is
  skipped only where the route bends on a smaller radius than the ego's;
  one on exactly that radius is kept.
- A skipped match is logged with where it bends and how tight ("the route
  bends on a 2.92 m radius at route s 41.0 m (lanelet 12), tighter than the
  ego turns (3.472 m, ...)"), and, as with `ego_width_m`, the expansion and
  a run that was not expanded skip the same matches, so `match_index`
  counts the same list.

### A road user passing on the kerb side

A cyclist overtaking the ego from behind on its kerb side -- past a bus at
its stop, or alongside a car turning towards the kerb at a junction (the
left hook in left-hand traffic) -- must keep a clearance from it, box to box:
1.0 m, say, as the NPA's guidance for 道路交通法 18条3項 asks
(https://www.npa.go.jp/bureau/traffic/bicycle/202603.pdf). `kerb_pass`
holds the route search to matches where the map has room for that, and a
`lane` or `crossing` route vertex with `offset=kerb_pass` rides the road user
in that room:

```yaml
route:
  segments:
    - {kind: lane, length: {min: 60, max: 150}, lanes_kerb: {max: 0}}
    - {kind: junction, turn: kerb, paths: [{approach: same, turn: straight}]}
    - {kind: lane, length: {max: 40}}
  ego_width_m: 2.4
  kerb_pass: {width_m: 0.866, clearance_m: 1.0, to_anchor: "junction:0:entry"}
actions:
  - id: bike_passes
    type: routing
    actor: bike
    params:
      path_source: route
      route_vertices: |
        crossing junction=0 approach=same turn=straight distance=-40 offset=kerb_pass side=kerb
        crossing junction=0 approach=same turn=straight distance=20 offset=kerb_pass side=kerb
```

| Key | Type | Default | Meaning |
|-----|------|---------|---------|
| `width_m` | number > 0 or expression | -- (required) | The road user's width (m): the most its `size.width` range lets it be. |
| `clearance_m` | number >= 0 or expression | -- (required) | The gap (m) it keeps from the ego, box to box. |
| `ego_offset_m` | number >= 0 or expression | `0` | How far (m) the ego is from its lane's centreline towards `side` while it is passed: a bus pulled in at its stop (an ego stop's `offset` with `side: kerb`), passed on the kerb side. It holds over the whole stretch (bound it with `from_ds` / `to_ds`). |
| `from_anchor` | anchor or null | `null` (the ego's spawn) | Where along the route the pass may start ([Anchors](#anchors)); held to the spawn when before it. |
| `to_anchor` | anchor or null | `null` (the ego's goal) | Where it ends; held to the goal (the route's end without one) when past it. |
| `side` | `kerb` / `opposite` (`offside`) | `kerb` | The side of the ego it passes on, named by the traffic ([Sides named by the traffic](#sides-named-by-the-traffic)): `opposite` for a cyclist overtaking a bus that pulls out of its stop. The room is measured on it, and a pose's `offset=kerb_pass` must name it (`side=opposite`). One side per route search. |
| `from_ds`, `to_ds` | number or expression | `0` | Metres along the route from `from_anchor` (`to_anchor`) the stretch starts (ends) at, negative back from it, as an ego stop's `ds` counts from its anchor: a stretch around a point no anchor names. Each needs its anchor (a `ds` from the spawn or the goal is refused). |

* **The room.** At a point of a lane's centreline, the drivable room on its
  kerb side runs from the centreline out to the lane's kerb-side bound (the
  side `kerb` names there: [Sides named by the
  traffic](#sides-named-by-the-traffic)), at its point nearest, then on along
  that line across each lanelet of subtype `road_shoulder` or `bicycle_lane`
  just past the edge reached -- on the same level (within 1 m of its
  height), running along the road (within 30 deg either way) -- to where the
  line leaves it. A bound of a barrier's type (`road_border`, `curbstone`,
  `fence`, `guard_rail`, `wall`) ends it. Another road lane does not count,
  nor does a walkway or a parking lanelet. Neither a shoulder nor a bicycle
  lane is a road a vehicle route uses; Autoware plans on both, and a cyclist
  may ride either (in Japan the road shoulder on the left, 道路交通法 17条の2).
* **The room on the opposite side** (`side: opposite`) runs from the
  centreline out to the lane's bound on that side, then on across each
  road lanelet just past the edge reached that runs the ego's own way
  (within 30 deg; not a junction's): a same-direction lane beside the
  ego's, which one overtaking the ego on that side rides (overtaking on the
  right, 道路交通法 28条). A lane of oncoming traffic does not count -- one
  passing there rides against the traffic, across the centre line -- nor
  does a shoulder or a bicycle lane on that side, which a cyclist keeping
  to the left does not ride. So an ego in the offside-most lane of its
  road leaves only its own lane's half width; one with a lane of its own
  direction beside it, that lane too. Barriers end it as on the kerb side.

A bus pulled in at its stop (`ego_stops: [{anchor: start, ds: 60, offset:
1.0, side: kerb}]`) is passed there, not along the whole lane: hold the
pulled-in ego to the stretch around the stop,

```yaml
  kerb_pass: {width_m: 0.6, clearance_m: 0.0, ego_offset_m: 1.0,
              from_anchor: start, from_ds: 50, to_anchor: start, to_ds: 65}
```

and a bus pulling out of it, overtaken on its offside, with
`kerb_pass: {width_m: 0.6, clearance_m: 0.0, side: opposite, ...}` and the
cyclist's vertices `lane ... offset=kerb_pass side=opposite`.

* **The check.** With the ego `ego_offset_m` from its lane's centreline
  towards `side` (on it by default), the pair need `ego_offset_m +
  ego_width_m / 2 + clearance_m + width_m` of room on that side. A match
  on which, at a point of the centreline of one of the ego's lanes (the
  map's own points) between `from_anchor` and `to_anchor`, outside junctions,
  the room is less, is skipped -- by an expansion and by a run that was not
  expanded alike, so both count the same list (`match_index`) -- as is one
  whose stretch is empty (`to_anchor` before `from_anchor`, or the spawn past
  it). The ego's lanes past the stretch are not measured: a hook's bicycle
  rides on straight at the junction, while the ego turns off. Inside a
  junction there are no bounds to hold it to.
* **The pose.** `offset=kerb_pass` (with `side=kerb`, or `side=opposite`
  as the route's `kerb_pass.side`, and `d_lane` 0) rides
  in the middle of the free room: from the ego's side plus the clearance
  (`inner = ego_offset_m + ego_width_m / 2 + clearance_m` from the
  centreline) out to the room's edge, `(inner + room) / 2` from the lane's
  centreline towards that side, measured at the pose's own point on its own
  lane (a `crossing` vertex's path lane). At the least room that is
  `inner + width_m / 2`; it is never nearer the ego
  than that -- also in a junction, where the room is not bounded, and past
  the stretch, where it was not checked. A document whose route has no
  `kerb_pass`, no `ego_width_m`, or a `kerb_pass` on the other side, is
  refused by the validator; a run that
  places such a pose anyway raises, naming it.
* **With a gap.** A `lane` vertex may carry `gap=` (and `ref=`) as well
  ([Gaps between boxes](#gaps-between-boxes-gap-and-ref)): the gap settles
  where along the route it is (`lane anchor=junction:0:entry ds=-30 gap=-3
  offset=kerb_pass side=kerb`: its front 3 m behind the ego's rear), and
  `offset=kerb_pass` where across, at that point.

The numbers are the specification's: `ego_width_m` the specified vehicle's
width, `clearance_m` the requirement's, `width_m` the road user's size range,
`ego_offset_m` the ego stop's offset;
no margin is added to any of them.

### Route vertices (`path_source: route`)

A *Set Goal* card with `path_source: route` lists its vertices in
`route_vertices`: a list of mappings, each with a `kind`, or the editor's text
form, one vertex per line, `kind key=value ...` (commas allowed between pairs;
blank lines and `#` comments skipped and not counted). Unstated keys take
their defaults. At least two vertices.

| `kind` | Keys (default) | Python class |
|--------|----------------|--------------|
| `lane` | `ds` (0), `offset` (0, or `kerb_pass`), `d_lane` (0), `side` (`left`), `yaw` (null), `anchor` (null), `gap` (null), `ref` (null), `lateral_speed` (null), `lateral_acceleration` (null) | `RouteLanePose` |
| `opposite` | `ds` (0), `lane` (1), `offset` (0), `side` (`left`), `yaw` (null), `anchor` (null), `gap` (null), `ref` (null) | `RouteOppositePose` |
| `crossing` | `junction` (0), `approach` (`left`), `distance` (0), `turn` (null), `offset` (0, or `kerb_pass`), `yaw` (null), `d_lane` (0), `side` (`left`), `path` (null), `origin` (`entry`), `private` (`any`) | `RouteCrossingPose` |
| `crosswalk` | `junction` (0), `leg` (`entry`), `side` (`right`), `along` (0), `yaw` (null) | `RouteCrosswalkPose` |
| `roadside` | `ds` (0), `side` (`left`), `kerb_distance` (0.5), `yaw` (null), `anchor` (null), `kerb_to` (`centre`), `gap` (null), `ref` (null) | `RouteRoadsidePose` |

All are resolved **when the action starts** (and again at every new run of
it), against the scenario's route match; an unanchored `ds` counts from the
ego's position projected onto the route at that moment. `yaw` (radians,
anticlockwise positive) is relative to the direction named in each row; `null`
faces along the trajectory. `junction` counts the route's **junction segments**
from 0. A `lane`, `opposite` or `crossing` vertex's `side` (`left`, `right`,
`kerb` or `opposite`) is the side a positive `offset` and `d_lane` go
towards, read on the lane the vertex is placed from
([Sides named by the traffic](#sides-named-by-the-traffic)); the default
`left` keeps the meanings below. A `lane` or `crossing` vertex's `offset=kerb_pass` (with
`side=kerb`, or `side=opposite` as the route's `kerb_pass.side`) rides in the
middle of the room the route's `kerb_pass` leaves on that side ([A road user passing on the kerb
side](#a-road-user-passing-on-the-kerb-side)).

* **`lane`** -- route s `base + ds`, then `d_lane` same-direction lanes across
  (`+1` left, `-1` right, through routing-graph neighbours, lane-changeable or
  not; the lane change is made abreast, not at equal s), `offset` metres from
  that lane's centreline (positive left). Before the route's start the lane is
  followed back (the predecessor that leads in -- no left or right turn first,
  then the straightest). Past its end it is followed on only while one lanelet
  follows: a pose past the end beyond a lanelet that several follow (a
  junction's entry, where the straightest start can be a turn's) is refused,
  saying how far past the end it is, as are `opposite` and `roadside` poses
  there (#4318). Make the route long enough to hold the pose.
* **`opposite`** -- the lane running the other way abreast of route s
  `base + ds`, on whichever side the opposite road is (left- and right-hand
  traffic alike); `lane` counts from the centre line outwards (1 = next to
  it). The pose is on that lane's lanelet abreast of the route point, at the
  point's projection onto it -- also where the two directions are split into
  lanelets at different places. Faces that lane's own direction.
* **`crossing`** -- a lanelet of junction `junction` entering from `approach`
  (`same`, `left`, `right` or `opposite`, seen from the ego; `same` is the
  ego's own approach: its lane turning another way, or a lane beside it;
  `kerb` / `offside` the left or the right by the traffic, as `turn` may be),
  whose path through the junction turns `turn` if given, `d_lane` lanes
  across from that path's own lane (positive to its left: another lane of
  the road it is on); of several, one whose path conflicts with
  the ego's way wins, then the lowest id -- or, given `path` (from 1), that
  one of them counted from the left as they enter the junction (by where
  their first junction lanelets start, across the way they come in): two
  lanes turning the same way, say. `distance` is metres along that path
  from where it enters the junction (its first junction lanelet's start):
  negative is back on its approach road (the predecessors that lead in),
  positive through the junction and beyond. `private` (`yes` / `no`) keeps only
  members whose first junction lanelet is (not) tagged `location=private`: a car
  coming out of a car park. `origin` moves where it counts from,
  along the same path: `entry` (default) that junction entry; **`cross`**
  where the path's centreline crosses the route's reference line (the ego's
  way through the junction -- the conflict point of the two centrelines);
  **`centre`** the path's point nearest the junction's centre (see
  [Anchors](#anchors)). A target stood "x m from where its path crosses the
  VUT's" or "x m from the junction centre" needs no distance fitted to one
  map's junction.
* **`crosswalk`** -- the crosswalk across the `leg` (`entry`/`exit`) of
  junction `junction` (of several, the one nearest the junction). `side` picks
  its end on the ego's left or right, or by the traffic: `kerb` or `opposite`
  ([Sides named by the traffic](#sides-named-by-the-traffic), read on the
  leg's road lanelet at the junction's end of it); `along` is metres from that end towards
  the other (negative: behind the end, on the pavement). Faces across.
* **`roadside`** -- abreast of route s `base + ds`, beyond the road's edge on
  `side` (`left`, `right`, or `kerb` / `opposite`: [Sides named by the
  traffic](#sides-named-by-the-traffic)) -- past every same-direction lane and, when the opposite road is on
  that side, past it too, taking each lane's lanelet abreast of the route
  point ([Lanes beside](#lanes-beside)) -- `kerb_distance` metres out
  (negative: onto the road). The kerb is the outer lane's outer bound --
  the one on that side of a lane running the route's way, the other of an
  opposite lane -- and it is outside every road lanelet: while the point just
  past it is still on one running along the road there (within 30 deg of
  the route's heading either way: one the walks did not reach, such as a
  junction lanelet overlapping the road), the kerb moves out to where the
  line from the route point leaves that lanelet. One running across it -- the
  crossing road abreast of a junction's mouth -- stops it there, on that
  road, rather than carrying the kerb along it. Only a lanelet on the level
  of the last one stepped from (the route's lanelet first: within **1 m** of
  its height, as [Lanes beside](#lanes-beside) asks) moves it; a deck over
  the kerb, or a road under it, does not. Faces along the route.
  `kerb_to` says what `kerb_distance` reaches: the centre of the thing put
  there (`centre`, the default) or its side facing the road (`near_side`).
  A spawn puts a `near_side` place out by its actor's own half extent across
  the route, so a `vehicle_type: auto` wider than the size written (the
  server's vehicle nearest it) still leaves the road that far clear (#4288).
  Where nothing is put there (a condition's position), it is the point
  `kerb_distance` beyond the edge, as with `centre`.

**Between two vertices the path follows the lanes.** Where a vertex and the
next are both placed on lanes (`lane`, `opposite`, `crossing`) and the next
is reached from the first through following lanelets -- no lane change --
the path between them runs along those lanelets' centrelines, a point every
2 m, the lateral offset (`offset`) moving evenly from the first vertex's to
the next's: round a curved approach road, through a turn across a junction
on the turn's own lanelet. A stretch the lanes do not join (a lane change, a
`crosswalk` or `roadside` vertex, a way along the lanes more than twice the
straight line plus 20 m) is a straight line -- unless it is a
[lane shift](#a-lane-shift-lateral_speed-and-lateral_acceleration) -- as
is every stretch of a closed path or of one whose vertices wait on a time or
a condition (they count the vertices as written). So a target needs no vertex added at its junction
entry to stay on its lane: two vertices, its start and its end, will do.

A pose the map cannot give -- no opposite lane there, no crosswalk on that
leg, no lanelet from that approach, a `ds` running off the map -- raises when
the action starts, naming the vertex and what is missing. The validator checks
what it can without the map: the rows' shape, at least two vertices, and that
every `anchor` and `junction` index exists in the pattern.

### A lane shift: `lateral_speed` and `lateral_acceleration`

A straight stretch across lanes moves sideways at the run's speed times the
distance across over the stretch's length: with the length written, a slow
road user takes many seconds to change lanes and a fast one moves across
faster than a road user does, and the distance across (the lanes' spacing)
is the map's, known only when the action starts. A `lane` vertex after the
first may instead bound how fast its road user moves across:

```yaml
route_vertices: |
  lane anchor=start ds=30 gap=6 d_lane=1 side=opposite
  lane anchor=start ds=36 lateral_speed=1.8 lateral_acceleration=1.6
  lane anchor=end ds=-1
```

With `lateral_speed` (m/s, > 0) and/or `lateral_acceleration` (m/s², > 0)
the stretch arriving at the vertex is a **lane shift**, drawn when the action
starts:

* **Across.** Both places are measured in the route's frame: route s and
  the offset to the left of the route's reference line (as
  [route progress](#route_progress-condition) and the route-frame
  separation measure an entity). The move starts at the vertex before (route s `s0`, offset
  `o0`) and crosses `W = |o1 - o0|`, `o1` the vertex's own offset --
  its lane, `d_lane`, `offset`, `side` -- where the move ends. Where the
  end moves while it is settled (the lanes widen further on) the largest `W`
  met is kept, so the move is never timed for less than it crosses.
* **The profile** is the quickest move within the bounds: sideways
  acceleration at `lateral_acceleration`, a coast at `lateral_speed`,
  deceleration to a stop across, `T = W / lateral_speed + lateral_speed /
  lateral_acceleration` (a triangle, `T = 2 sqrt(W / lateral_acceleration)`,
  when `W` is less than `lateral_speed² / lateral_acceleration`). With
  `lateral_speed` alone it is a constant sideways speed, `T = W /
  lateral_speed`; with `lateral_acceleration` alone the triangle.
* **Along.** At the run's speed `v` the move takes `v T` metres of route:
  it ends at route s `s0 + v T`, and the vertex is placed at route s
  `max(written, s0 + v T)` -- its `ds` (or `gap`) is where it is at the
  least. Where it is written further on (a slow run), the move is still the
  quickest and the path then keeps to the vertex's lane up to it. Later
  vertices keep their places; a vertex moved on past the next one is
  refused, naming it.
* **The path** is drawn point by point in the route's frame -- at least 16
  points to a move, at most 2 m apart, then every 2 m along the vertex's
  lane -- so the move follows a curved road and, at `v` along the route,
  its sideways speed and acceleration keep within the bounds. The points
  face along the path.
* **The speed** `v` is the run's: the card's `speed_ms`; with an
  `acceleration_mps2` ramp the larger of its start speed (`initial_speed_ms`,
  else the entity's own) and `speed_ms`; with no speed given, the entity's own
  speed when the run starts. A speed changed later (a Follow Speed card)
  does not redraw it. A run at rest cannot move across: it is refused.

A lane shift is drawn for the one speed a `follow` or `position` run goes
at, so the validator refuses it on the first vertex, in `driver` mode (the
driver changes lanes its own way), with a time reference or waypoint
conditions, and on a place (a Spawn card's `route_pose`, a condition's),
which has no stretch arriving at it. The bounds are those of the offset from
the route's reference line over time at `v` along that line: a vehicle going
at `v` along the path itself moves across a little slower, and on a curve of
radius `R` its progress along the reference line differs by `R / (R - o)`
(a few per cent on a road's curves). In Python:
`RouteLanePose(ds=36.0, anchor="start", lateral_speed=1.8,
lateral_acceleration=1.6)`.

### Gaps between boxes: `gap` and `ref`

`ds` places an actor's **origin** (its transform; for a car, the centre of its
box, give or take the blueprint's `bounding_box.location`): `lane ds=13.9`
with no anchor is 13.9 m from the ego's origin to the other's, centre to
centre, and how much road is left between them depends on how long the two
are: a 10.55 m bus at `ds=10.35` ahead of a 4.9 m car leaves
10.35 - 5.275 - 2.45 = 2.6 m between them, a 4.5 m car at the same `ds`
5.65 m.
A distance in a scenario's specification between the ego and another road user
is usually the **gap** between their boxes: from the ego's front to the
other's rear when it is ahead, from the ego's rear to the other's front when
it is behind. A `lane`, `opposite` or `roadside` vertex says that with
`gap`:

* with `gap`, `base + ds` is not where the vertex is but where the
  **reference's origin** is -- the reference is `ref` (an entity's id), the
  ego when it is left out; with no `anchor`, `base` is where the reference
  is on the route now (its origin projected onto the route), so `ds` is
  usually 0;
* the vertex is put so that the gap between the reference's box and the box
  of what is put there, along the route, is `gap` metres: **ahead** for
  `gap >= 0` (the reference's front to the other's rear), **behind** for
  `gap < 0` (the reference's rear to the other's front);
* a box reaches from its actor's origin by its half extent along its
  heading plus where its centre is off the origin (`bounding_box.extent`
  and `bounding_box.location`): the placed thing's at its vertex's heading
  (`yaw` relative to the route, half round on an `opposite` lane), the
  reference's along the route. So a pedestrian's box counts as a car's
  does, and a walker standing across the road (`yaw=1.5708`) reaches along
  the route by its half width.

The boxes are the actors' own, read **when the vertex is placed** -- the
blueprint actually spawned, a `vehicle_type: auto` included, not the `size`
written or a range's max. What is placed there:

| Where the vertex is | Whose box is placed |
|---------------------|---------------------|
| a Spawn card's `route_pose` | the entity it brings in: its actor's box, or, for one declared hidden and not spawned yet, the box of the blueprint it will spawn as, read before the clock started |
| a Set Goal card's `route_vertices` | the entity that follows them, read when the path is placed (the action starting) |
| a `place_clear` condition's `route_pose` | its rectangle (`length` x `width`, centred on the place): the gap is to the rectangle's near end, so the same pose as the Spawn card's checks the same place for a box of that size |
| any other condition's `route_pose` (`distance`, `place_sight`) | a point: the place is `gap` metres from the reference's front (behind: its rear) |

A Spawn card that brings in a **prop** (its box is known only once it is
put), a construction zone's `route_pose` and an `arrive_together` card's
positions take no gap (the validator refuses it), nor do `crossing` and
`crosswalk` vertices, which are placed along their own path or across the
route rather than at a route s (the parser refuses them, saying so). `ref`
must name an entity of the scenario other than the one placed, and takes a
`gap`. Without an anchor, a reference not in the scene (spawned hidden and
not brought in yet) has no place to count from: the vertex is not placed, as
one written against an entity not in the scene is not (said); a reference
brought in on the same tick counts from where it was put. With an anchor only
its box is read, which a declared entity has from the start.

Nothing before the run places a vertex: the validator and the route search
read only its shape, its anchor and its `ref`, so no size is needed before
spawn. A `ds` without `gap` is what it always was.

```yaml
actions:
  # A car 10 m ahead of the ego (the ego's front to its rear), as the ego
  # spawns at route s 20 (route.ego_spawn_s: 20): anchored, so the place
  # does not move with the ego; the ego's origin is at start + 20.
  - id: lead_enters
    type: spawn
    actor: lead
    trigger: {type: route_progress, params: {value: 0.0, anchor: start}}
    params: {speed_ms: 0.0, route_pose: "lane anchor=start ds=20 gap=10"}
  # The same without an anchor: 10 m ahead of wherever the ego is.
  #   route_pose: "lane gap=10"
  # A bus 15 m behind the ego (its front to the ego's rear), a lane to the left.
  - id: bus_enters
    type: spawn
    actor: bus
    trigger: {type: route_progress, params: {value: 0.0, anchor: start}}
    params: {speed_ms: 8.0, route_pose: "lane anchor=start ds=20 gap=-15 d_lane=1"}
  # A truck 8 m ahead of the lead (the lead's front to its rear), counted
  # from where the lead is (no anchor): the lead's own place was settled for
  # its box, so a chain is written one link at a time. (With an anchor, ds
  # would be where the lead's origin is, which the document does not know.)
  - id: truck_enters
    type: spawn
    actor: truck
    trigger:
      type: action_state
      params: {action: lead_enters, state: completeState}
    params: {speed_ms: 0.0, route_pose: "lane gap=8 ref=lead"}
  # A pedestrian standing on the kerb 3 m ahead of the ego's front, facing
  # across the road (its box along the route is then its half width).
  - id: walker_enters
    type: spawn
    actor: walker
    trigger: {type: route_progress, params: {value: 0.0, anchor: start}}
    params:
      route_pose: "roadside anchor=start ds=20 gap=3 side=kerb kerb_distance=0.5 yaw=1.5708"
  # A cut-in: spawned 5 m behind the ego's rear in the lane to its right,
  # then driven along that lane and into the ego's. Its first vertex is the
  # Spawn card's pose, settled for the same box: the path starts where it
  # was put (with an anchor; one without moves with the ego, as any
  # unanchored vertex does).
  - id: cutter_enters
    type: spawn
    actor: cutter
    trigger: {type: route_progress, params: {value: 0.0, anchor: start}}
    params:
      speed_ms: 12.0
      route_pose: "lane anchor=start ds=20 gap=-5 d_lane=-1"
  - id: cutter_drive
    type: routing
    actor: cutter
    trigger:
      type: action_state
      params: {action: cutter_enters, state: completeState}
    params:
      path_source: route
      mode: follow
      time_domain: none
      speed_ms: 12.0
      route_vertices: |
        lane anchor=start ds=20 gap=-5 d_lane=-1
        lane anchor=start ds=60 d_lane=-1
        lane anchor=start ds=80
        lane anchor=end ds=-1
```

The Python poses take the same two fields: `RouteLanePose(anchor="start",
ds=20.0, gap=10.0)`, `RouteLanePose(gap=8.0, ref="npc1")` (`ref` a role
there, as a compiled document's is). A pose with a `gap` is settled by
`trajectory.gap.settle_gap` for two boxes (`trajectory.gap.Box`);
`route.positions.resolve_route_pose` refuses one not settled.

### Anchors

An anchor names a point of the route by its role, so a distance means the same
thing on every map:

| Anchor | Route s |
|--------|---------|
| `start` | `0` |
| `end` | the route's length |
| `segment:K:start`, `segment:K:end` | where segment `K` (from 0, all segments) starts / ends |
| `junction:K:entry`, `junction:K:exit` | where junction segment `K` (from 0, junction segments only) starts / ends |
| `junction:K:centre` | the route s nearest junction `K`'s **centre**: the area-weighted centroid of the junction's lanelets (the route's way through it and every other path's junction lanelets, each by its outline) -- the geometric centre of the area its lanes cover, which for a crossroads symmetric about its roads' crossing is that crossing; looked for on junction `K`'s own stretch, as `cross:K:...` is |
| `segment:K:crosswalk` | where the route crosses the first crosswalk across lane segment `K` away from its junctions (a lane segment's `crosswalk`, [Crosswalks](#crosswalks)); refused when there is none, and by the validator when segment `K` is a junction segment |
| `junction:K:stop` | where the route crosses the **stop line it stops at going into** junction `K`: the line (a traffic light's, a stop sign's or a road marking's) a lane segment ending there reads for `stop_line` / `traffic_light_stop_line` as the line of the way in: one across the lane leading in whose element that lane or the junction's first lanelet (or a twin of it, [Stop lines](#stop-lines)) holds, or one on a junction lanelet (or such a twin) ahead of the first point where the way through meets another approach, however far in (of several, the one nearest the junction). A map that tags a turn lane before the junction proper with `turn_direction` starts junction `K` at that lane, and its line lies tens of metres past `junction:K:entry`: measure a stop at the line from here. Refused when the route meets no such line |
| `cross:K:<approach>[:<turn>[:<path>]]` | where the route's reference line **crosses the centreline of the path** through junction `K` that a `crossing` vertex with that `approach` (`same`, `left`, `right`, `opposite`, `kerb`, `offside`), `turn` (`left`, `right`, `straight`, `kerb`, `offside`, `u_turn`, or `any`/left out) and `path` (counted within a turn, so only after a turn: `cross:0:left:any:1` is refused) would pick -- the first such point along junction `K`'s own stretch of the route (from the start of the lanelet it is entered from to the end of the one it is left onto), so a route passing the same junction twice finds it on that pass |

`junction:K:centre`, `junction:K:stop`, `segment:K:crosswalk` and `cross:` are placed on the map's geometry, once a run: the validator
checks their junction index (and that `segment:K:crosswalk`'s segment `K` is
a lane segment, as for a `crosswalk segment=K` vertex); a path that does not
cross the route (or a junction with no such path) is refused when the anchor
is first used; a match on which one the scenario reads does not resolve is
skipped by the search (`anchors`, above). `junction:K:stop` is read as the
search reads a lane segment's `stop_line` / `traffic_light_stop_line`: at the
end of the route's lanelets before the junction, summed from the map, with
the ego's clearance (`ego_length_m`) -- not at a case's `junction:K:entry`,
whose segment ends are rounded. Ask
for the path with `crosses: "yes"` in the junction segment's `paths`
(`{approach: right, turn: straight, crosses: "yes"}`) and the search leaves
such matches out; the validator warns where a `cross:` anchor or an
`origin=cross` vertex names a path the search does not ask that of.
Which to use:

* **Something measured along the ego's route from where another road's path
  crosses it** -- parked obstruction cars whose leading car's front is 24 m
  before the target's path (CCCscp nearside), a stop line abreast of a
  crossing pedestrian's line: `cross:K:<approach>:<turn>`, with the
  approach and turn of the target's path (`lane anchor=cross:0:right:straight
  ds=-24`).
* **The junction itself** -- a test origin "at the centre of the
  intersection" (Euro NCAP turn-across-path and straight-crossing tests),
  a trigger as the ego reaches it: `junction:K:centre`.
* **A target's own place on its path**, measured from either: a `crossing`
  vertex with `origin=cross` (from where its path crosses the ego's) or
  `origin=centre` (from its point nearest the junction centre).
* Where the lanes meet the box -- the stop line, the box's mouth --
  `junction:K:entry` / `exit` as before.

### Blind corners: an obstruction the scenario places

A Lanelet2 map has no buildings, walls or hedges. A content pack built for
Autoware carries its map's point cloud map, and a route search on it can pick
a junction by what its own buildings hide: a junction segment's
`sight_left` / `sight_right` / `sight_opposite`, or `sight_kerb` /
`sight_offside` by the traffic (see *Sight distances* below), and one
document can ask for that where a case runs on such a map and place an
obstruction in the other cases. On any other map, a CARLA map's own buildings differ from map to
map. A scenario that needs the ego's view blocked -- a car or a
pedestrian coming out from behind a corner -- places the obstruction itself,
against the route, so it stands at the corner on any map: an entity spawned
hidden and brought in, standing still, by a Spawn card whose `route_pose` is a
`roadside` vertex counted back from the junction entry, on the side the other
road user comes from.

```yaml
version: 1
id: blind_corner_crossing
title: A car crossing from behind a blind corner on the left
timeout_seconds: 60

route:
  segments:
    - {kind: lane, length: {min: 40, max: 80}}
    - {kind: junction, turn: straight, crossing_from_left: "yes"}
    - {kind: lane, length: {max: 30}}

entities:
  - {id: ego, kind: ego, driven_by: autoware}
  - id: corner
    kind: vehicle
    vehicle_type: auto            # the vehicle of the running CARLA nearest ...
    size: {length: 10.0, width: 2.5}   # ... a box that hides the corner
    spawn: {hidden: true}
  - id: crossing_car
    kind: vehicle
    spawn: {hidden: true}

actions:
  # The obstruction: at the start, on the left kerb just before the junction
  # entry, along the road (yaw 0), standing still.
  - id: corner_placed
    type: spawn
    actor: corner
    trigger:
      type: route_progress
      params: {value: 0.0, anchor: start}
    params:
      speed_ms: 0.0
      route_pose: "roadside anchor=junction:0:entry ds=-6 side=left kerb_distance=1.5 yaw=0"
  # The car it hides: brought in 25 m up the road from the left as the ego
  # comes within 30 m of the junction, and driven across.
  - id: crossing_car_enters
    type: spawn
    actor: crossing_car
    trigger:
      type: route_progress
      params: {value: -30.0, anchor: "junction:0:entry"}
    params:
      speed_ms: 6.0
      route_pose: "crossing junction=0 approach=left turn=straight distance=-25"
  - id: crossing_car_drive
    type: routing
    actor: crossing_car
    trigger:
      type: action_state
      params: {action: crossing_car_enters, state: completeState}
    params:
      path_source: route
      mode: follow
      time_domain: none
      speed_ms: 6.0
      route_vertices:
        - {kind: crossing, junction: 0, approach: left, turn: straight, distance: -25.0}
        - {kind: crossing, junction: 0, approach: left, turn: straight, distance: 30.0}

assertions:
  pass:
    - type: route_progress
      params: {value: -2.0, anchor: end}
  fail:
    - type: timeout
      params: {timeout_seconds: 60}
```

How much it hides is a matter of where it stands and how long it is: from
10 m short of the junction entry a 10 m box standing 6 m back on the left
kerb is across the ego's line of sight to a road user 15 m up the road from
the left; from much further back the line misses it, as it
would past a corner building. Several boxes (`roadside` vertices at other
`ds`) make a longer wall; a prop (a Spawn card with no `actor`, its
`blueprint` a `static.prop.*`) stands where a road user would not.

### `route_progress` condition

```yaml
type: route_progress
params:
  entity: null                 # null: the ego
  rule: greater_than_or_equal  # less_than | less_than_or_equal | greater_than | greater_than_or_equal | equal_to
  value: -15.0                 # metres past the anchor; negative is before it (kept on the route: see below)
  anchor: "junction:0:entry"   # default start
```

Holds when the entity's **route s** -- its position projected onto the route's
reference line (the route lanelets' centrelines end to end) -- compares with
`anchor_s + value` by `rule`. Projection makes it robust to lane changes onto
parallel lanes: a vehicle on the lane beside the route is at the route s it is
abreast of. Successive checks look within 40 m of the last answer, so a route
that passes the same place twice is followed pass by pass; when the entity is
more than 12 m from the route within that window (it was teleported -- an
appearing entity --, or the condition was not checked for a while) the whole
route is searched instead and the nearer answer kept. The result is clamped
to `[0, length]`, so a target off the route is one the rule meets on every
tick or on none. Before the start (`start` with a negative `value`),
`greater_than_or_equal` holds from the first tick the entity is on the map,
even for an entity behind the start. Past the end (`end` with a positive
`value`), it never holds, and a waypoint waiting on it never departs. A
target exactly on a bound never holds with a strict rule pointing off the
route either: `less_than` with `start` and `value: 0`, `greater_than` with
`end` and `value: 0`. The other rules there can hold, the default
`greater_than_or_equal` from `start`, and `less_than_or_equal` to `end`, among
them. The validator **warns** about either kind of target where the
pattern pins its anchor to a bound -- `start`, `end`, `segment:0:start`, the
last segment's `end`, a junction that is the first or last segment -- and
says nothing of other anchors, whose distance from a bound is the map's. An
entity 50 m or more below the route where it projects
(spawned hidden and parked under the map by a hand-written scenario) or not
in the world (a declarative hidden one before its Spawn card) has **no**
progress: the condition does not hold, and `progress` is `None`. Usable anywhere a condition is: a trigger, an
assertion, inside `all`/`any`/`not`, and as a **waypoint condition**
(`advance_conditions`) -- a vertex departs when the ego has progressed to the
recorded point.

### `route_arrival_time` condition

```yaml
type: route_arrival_time
params:
  entity: null                 # null: the ego
  rule: less_than_or_equal     # the default: "will be there within seconds"
  seconds: 6.0                 # time to the point, s (>= 0)
  anchor: "cross:0:opposite:straight"  # the point, as route_progress names it
  value: -2.4                  # metres past the anchor; negative is before it
```

Holds when the entity's **time to a route point at its present speed** --
the distance still to go along the route (the point's route s less the
entity's, measured as [`route_progress`](#route_progress-condition) measures
it) over its speed -- compares with `seconds` by `rule`. At or past the point
the time is `0`; standing short of it (speed exactly `0`) it is infinite, so
`less_than`/`less_than_or_equal` never hold for a stopped entity and
`greater_than`/`greater_than_or_equal` always do: an event timed on the ego
waits while the ego waits. The speed is the entity's speed (a walker's
measured from its moves), not a component along the route.

Use it where an event is timed by **when** the entity will get somewhere, not
where it is: a road user that must appear far enough away to drive at its own
speed and still reach a crossing a set time before the ego. A slow ego in a
large junction is near in metres but far in time, and a distance trigger then
brings the road user in too early, to wait on the road for the ego. The
speed is the present one, so an ego still braking towards the point reads
nearer in time than it will be: combine it in an `all` with a `route_progress`
that holds once the ego is where its speed has settled. An entity hidden
below the route or not in the world has no time, as it has no progress.

**Against a road user crossing the route.** With `partner` (an entity) and
`partner_speed_ms`, the point is where the partner stands abreast of on the
route (projected onto it like the entity; `value` is metres past that, and no
`anchor` is given), and the time compared is the entity's time to it **less
the partner's time to the route**: its distance from the route's reference
line over `partner_speed_ms`.

```yaml
type: route_arrival_time
params:
  seconds: 1.5                 # Tgap: the ego due at the crossing 1.5 s after the walker
  partner: walker              # stands at the kerb, abreast of its crossing
  partner_speed_ms: 1.4        # its walking speed
  value: -2.4                  # the ego's front, 2.4 m ahead of its origin
```

Start the crossing on it, at the partner's own speed, and the partner reaches
the ego's path `seconds` before the ego does without being paced on the way,
so it never stops in the road for an ego that slows to let it go.

**An ego that speeds up.** The present speed says an ego that is slow now
(turning through a junction, pulling away from a stop) is far off in time; if
it then speeds up it is at the point sooner, and a road user started on the
present-speed time is too late -- the ego is past before it reaches the
route. Give `acceleration_mps2` and `max_speed_ms` (both or neither, each
positive) and the entity's time is its **earliest arrival** were it to speed
up from its present speed at `acceleration_mps2` to `max_speed_ms` and keep
that: with `d` to go at speed `v`, `t = (-v + sqrt(v² + 2 a d)) / a` while it
is still short of the top speed at the point, else
`(vmax - v) / a + (d - (vmax² - v²) / (2 a)) / vmax`. It is never later than
the present-speed time.

- An entity already at `max_speed_ms` or faster keeps its own speed: the time
  is `d / v`, as without them (it is not slowed to the bound).
- A standing entity gets its earliest time from rest, `sqrt(2 d / a)` short of
  the top speed: finite, not infinite. So an ego that waits **no longer keeps
  the event waiting** -- the event fires once the ego is near enough that it
  could be at the point within `seconds` were it to set off now. A fallback
  for an ego that stops short of the crossing (an `any` with "the ego near
  and all but standing") is then seldom the one that fires, but still does
  no harm.

Against a partner, `less_than_or_equal` with `seconds` = Tgap then reads "the
ego cannot be due at the partner's crossing sooner than Tgap after the
partner": the partner reaches the route at least Tgap ahead however the ego
speeds up within the bound.

```yaml
type: route_arrival_time
params:
  seconds: 1.5                 # Tgap
  partner: walker
  partner_speed_ms: 1.4
  value: -2.4
  acceleration_mps2: 1.0       # the ego speeding up at up to 1 m/s² ...
  max_speed_ms: 11.111         # ... to 40 km/h
```

Either may be an expression (`"${accel}"`), as every number of a card may.

### Traffic lights: the `traffic_signal` card on a route junction

A **Set Traffic Signal** card with `target: route` sets the lights of a path
through a junction of the route, not lights named by their Lanelet2 ids: the
paths through junction `route_junction` (from 0) that enter it from
`route_approach` (`same` -- the ego's own approach --, `left`, `right`,
`opposite`, `kerb`, `offside`) and turn `route_turn` (`any`, `left`, `right`,
`straight`, `kerb`, `offside`, `u_turn`; [Sides named by the
traffic](#sides-named-by-the-traffic)). Their
lights are the traffic light regulatory elements on each such path's first
junction lanelet and on the lanelet entering it (for `same`, on the ego's own
way through the junction and the lanelet it enters on too, when it turns
so), found on the map the run is on when the card fires. A junction the route
search does not have is a validation error; a path with no light there is
said and changes nothing. `freeze` (default on) keeps CARLA's own cycle off
those lights.

`green_arrows` lights arrow lamps green beside the state: `left`, `right`,
`straight`, several joined by `+` (`left+straight`), `none` (the default) for
none. A red with a green arrow for the right turn lets the right turn go and
holds the rest. CARLA's light has one lamp, so the runtime keeps the arrows
(`coordinate.traffic_light_arrows`): it tells them to the driver
(`ego_traffic_light_green_arrows`, [Driver interface](driver_interface.md)),
writes them to the trajectory log (`light_arrows`) and to a T4Scene (an arrow
lamp beside the round one). They go out when the light shows another state,
and a card or a phase that sets the light without them puts them out.

```yaml
- id: ego_light_red        # no trigger: on the first tick
  type: traffic_signal
  params: {state: Red, target: route, route_junction: 0, route_approach: same,
           route_turn: any, freeze: true}
- id: ego_right_arrow      # red, with a green arrow for the right turn
  type: traffic_signal
  params: {state: Red, green_arrows: right, target: route, route_junction: 0,
           route_approach: same, route_turn: right}
```

On a light one of the scenario's signal controllers drives, a card's state
lasts only until that controller's **next phase change**: a phase sets every
light it names. A controller that starts with the run shows its phase 0 from
the initialization phase (its cycle still starts on the first tick), so an
init-phase or untriggered card there shows over phase 0 until phase 0 ends --
or over the phase an init-phase *Set Junction Phase* card jumped it to, until
that phase ends.
The validator warns about one whose target is `all`, or `ids` naming a
controlled light; a `route` card's lights are found only when it fires, so it is
not judged.

### Night: the `environment` card

CARLA has no clock: a night run is a **Set Weather** card (`environment`,
init phase) with the sun below the horizon -- `sun_altitude_angle: -30` in
Euro NCAP's night tests. CARLA lights the level's street lights as the sun
sets; `street_lights` (and `building_lights`) switch them, `unchanged` by
default, `on` or `off` for the rest of the run (CARLA's day/night cycle is
turned off, and a group left `unchanged` then follows the sun as the cycle
would; a soft world reset after the run loads the map instead). The vehicles
the TrafficManager drives, but the ego, switch their headlights on themselves
([The vehicles' lights](traffic_backends.md#the-vehicles-lights)). A night test
"without street lights":

```yaml
- id: night
  type: environment
  phase: init
  params: {sun_altitude_angle: -30.0, street_lights: "off"}
```

### Bringing an entity in: the `spawn` card

An entity spawned `hidden` is brought into the scene by a **Spawn** card
(`SpawnAction`, the counterpart of `despawn`; `appear_on_start` until 1.0):
set on its place (`lanelet_id`, `s`, `t`, `heading`; or `route_pose`, one
route vertex as `route_vertices` takes them, placed on the scenario's route
-- what keeps a logical scenario map-independent; none: where it was declared
to spawn, its snapped spawn pose, through the same clearance check and
`shift_max` as a place of its own), physics on, facing its heading, moving at
`speed_ms`.  An entity spawned on lanelet 0 or less has no such place: a
Spawn card with no place on it is a validation error, and the run refuses it
with a warning rather than bringing the entity in somewhere else.  In a
scenario with a `route` search, a hidden entity's lanelet above 0 names a
lanelet of one map only: a Spawn card with no place on it draws a warning,
and the run brings the entity in at that lanelet (snapped) where the map it
runs on has it, and refuses it with a warning where it does not.  A Spawn
card with no place on an entity that is not hidden puts it at its declared
spawn too (it used to be lifted 500 m from where it stood).  A repeating one
(`once: false`) does so on its first fire only: its later fires leave the
entity it brought in where it stands, and bring it back to its declared spawn
only once it is hidden again (#3491).
Its *Set Goal* card is triggered on the Spawn card completing (`action_state`
`completeState`) and routes it from where it stands.  To wait until its place
is clear, put a `place_clear` condition on the same place (`route_pose` too)
in the Spawn card's
trigger -- with a give-up, e.g.
`all(<progress>, any(place_clear, persistent(sticky(<progress>), 20)))`; with
`shift_max` it then takes the nearest clear place that far on along its lane
if its own is still taken (a route pose shifts when it is on a lane --
`lane`, `opposite`, `crossing` -- and counted from an anchor).  The place
is checked, claimed and given its room to stop for the vehicle's box where
it will stand -- its blueprint's box, read at setup, off its origin as the
box is (a car's about 1.3 m ahead of it), as for a vehicle in the scene --
not for a box centred on the origin (#4367); a walker's is centred on its
origin.  An entity a Spawn card brings in that is not
spawned hidden draws a warning (it would stand at its spawn until then).
To bring one in when the ego comes near its place, whatever its progress,
trigger the Spawn card on a `distance` condition (*Distance to a place*)
from the ego to the same `route_pose`, e.g. `distance < 60`; a `despawn`
card on `entity_distance` from the ego takes it out again once the ego is
far enough away.

### Placed against another entity: `relative_to`

A **Spawn** or **Teleport** card can take its place from where another entity
is when the card fires, not from a lanelet (#4525). `relative_to` names that
entity and the place in one of two forms, OpenSCENARIO's:

- **In its frame** (`RelativeObjectPosition`): `dx` metres ahead of its origin
  along its heading (negative: behind), `dy` to its left (negative: right).
- **Along its lane** (`RelativeLanePosition`): `ds` metres on along the lane it
  is on (negative: back), `d_lane` lanes across (`+1` left, `-1` right, through
  the routing graph's neighbours of the same direction), `offset` metres left
  of that lane's centre. This is a relative trajectory vertex's arithmetic
  ([Lane-relative vertices](trajectory.md#lane-relative-vertices)): at a fork,
  the lane that turns least.

`dyaw` (rad, counter-clockwise) turns the entity from the reference's heading
in the first form, from its lane in the second. Without it, the entity faces
the reference's heading or along its lane. A key left out is 0; a record with
only `entity` is the entity's own place. A record gives the keys of one form,
not both.

```yaml
# 20 s in, the obstacle is put 30 m ahead of the ego in its lane, wherever
# the ego has got to by then.
- id: block
  type: teleport
  actor: obstacle
  trigger: {type: elapsed_time, params: {duration_seconds: 20}}
  params: {relative_to: {entity: ego, ds: 30, d_lane: 0}}
# A car enters 15 m behind the lead, half a metre to its left.
- id: enter
  type: spawn
  actor: late
  trigger: {type: elapsed_time, params: {duration_seconds: 5}}
  params: {relative_to: {entity: lead, dx: -15, dy: 0.5}, speed_ms: 10.0}
```

`relative_to` takes the place of the card's lanelet, `s`, `t` and `heading`,
and a Spawn card's `route_pose`. Leave the lanelet, `s`, `t` and `heading` at 0:
the validator refuses a card that gives any of them as well, a record that
names an entity the document does not have, or one that names the card's own
entity. A selector may be named; if it picks the card's own entity as the card
fires, the place is not resolved (below). A place in the entity's frame is put
on the road surface under it.

The reference is read the way a spawn placed against an entity reads it: where
it stands as the card fires, or where a Spawn or Teleport card (or a
`position`-mode path) put it earlier on that very tick, which the world shows
only from the next one. If
it is not in the scene then (not spawned yet, despawned, or hidden under the
map), or the lane place is off the map (no lane that many lanes across, or the
lane ends before `ds`), the place cannot be resolved, and a warning says why. A
Teleport card then moves nothing. A Spawn card then brings its entity in where
it was declared to spawn, as for any place of its own that cannot be resolved,
and a prop is not added.

### A work zone on the route: the `construction_zone` card

A **Construction Zone** card (`construction_zone`, or
`urban_construction_zone`) takes a `route_pose` in place of its lanelet: one
`lane` route vertex, as a Spawn card's `route_pose` takes it (`ds`, `d_lane`,
`anchor`; no `offset` or `yaw`: the zone's `side` and `work_zone_offset` say
where across the lane it stands). When the zone appears, the pose is placed on
the scenario's route, and `start_s` and `end_s` count from where it lands,
along that lane: `start_s: 0, end_s: 40` is a 40 m zone starting at the pose
(the warning signs stand before it). `lanelet_id` is then ignored, and may be
0, so a work zone placed relative to the route -- one a logical scenario
generated from a requirement asks for -- needs no lanelet of one map:

```yaml
- id: work_zone
  type: construction_zone
  params:
    lanelet_id: 0
    route_pose: "lane anchor=junction:0:entry ds=-80"
    start_s: 0
    end_s: 40
    side: kerb
```

`side: kerb` closes the lane from its kerb side on either traffic direction
([Sides named by the traffic](#sides-named-by-the-traffic)). A pose with no `anchor` counts from the ego as the zone appears. A pose
the run cannot place (no route, a lane that is not there) is said with a
warning and the zone is not placed; the run goes on. The validator refuses a
`route_pose` that is not one `lane` vertex, or has an `offset` or a `yaw`,
checks its anchor against the route search as `route_vertices` are, and
refuses a card with neither a lanelet nor a route pose (lanelet 0). Without `route_pose`
the card is placed on its lanelet as before.

`close_road: true` closes the whole road at the zone, not only the lane:
where the work starts and where it ends, a barricade of barriers stands across
every lane of the road there, both directions, read off the map -- so the ego
cannot go round the zone through the lane beside or the opposite one, and has
to stop before it ([Closing the whole road](adversity.md#closing-the-whole-road)):

```yaml
- id: road_works
  type: construction_zone
  params:
    lanelet_id: 0
    route_pose: "lane anchor=start ds=80"
    start_s: 0
    end_s: 100
    close_road: true
```

### Braking and accelerating targets

A road user a *Set Goal* card drives in `follow` (or `position`) mode along
route vertices, with no time reference and no waypoint conditions, goes at
`speed_ms`. Its pace changes at a rate you set in two ways (see
[Speed profiles](trajectory.md#speed-profiles-accelerating-and-braking-along-the-path)):
`acceleration_mps2` on the card ramps it from `initial_speed_ms` (empty: the
speed it has as the card starts -- the Spawn card's `speed_ms`) to
`speed_ms`; a **Change Path Speed** card (`type: follow_speed`) retimes it
later, on any trigger, to `target_speed_ms` at `rate_mps2` -- `0` stops it
on its path, where it stays, still the routing card's (nothing is handed
back to traffic). This is a Euro NCAP CCRb-style test: the lead enters at
the test speed one second ahead of the ego, in its lane, and brakes at
-4 m/s² to a standstill:

```yaml
version: 1
id: ccrb_like
title: Lead car brakes ahead of the ego
timeout_seconds: 40

route:
  segments:
    - kind: lane
      length: {min: 250}
      shape: straight
  ego_spawn_s: 5.0

entities:
  - {id: ego, kind: ego, driven_by: autoware}
  - id: lead
    kind: vehicle
    vehicle_type: vehicle.tesla.model3
    spawn: {hidden: true}

actions:
  # The lead enters at 50 km/h (13.9 m/s), 1.0 s x 13.9 m/s ahead of the ego
  # in its lane, once the ego has come 60 m along the route.
  - id: lead_enters
    type: spawn
    actor: lead
    trigger:
      type: route_progress
      params: {value: 60.0}
    params:
      speed_ms: 13.9
      route_pose: "lane ds=13.9"     # no anchor: from the ego, centre to centre
      # (box to box, the ego's front to the lead's rear: "lane gap=13.9")
  # Driven along the ego's lane at 13.9 m/s by the controller.
  - id: lead_drive
    type: routing
    actor: lead
    trigger:
      type: action_state
      params: {action: lead_enters, state: completeState}
    params:
      path_source: route
      mode: follow
      time_domain: none
      speed_ms: 13.9
      route_vertices:
        - {kind: lane, ds: 0.0}          # the ego's place as the card starts
        - {kind: lane, ds: 200.0}
  # 2 s on, it brakes at exactly 4 m/s² to a standstill on its path, and stays.
  - id: lead_brakes
    type: follow_speed
    actor: lead
    trigger:
      type: persistent
      params: {duration: 2.0}
      children:
        - type: action_state
          params: {action: lead_drive, state: runningState}
    params:
      target_speed_ms: 0.0
      rate_mps2: 4.0

assertions:
  pass:
    - type: elapsed_time
      params: {duration_seconds: 20.0}
  fail:
    - type: collision
      params: {}
    - type: timeout
      params: {timeout_seconds: 40}
```

The lead's route vertices are unanchored, so they count from where the ego
is when the routing card starts; the lead, spawned 13.9 m ahead, starts on
the path where it stands. The spawn pose is the lead's origin: add half of
each vehicle's length for a bumper-to-bumper headway. A crossing target
that pulls away from a standstill (CCCscp) is the same card with a ramp
from 0, and a cyclist one that reaches its speed over a set distance has
`acceleration_mps2 = v² / (2 d)`:

```yaml
  - id: crossing_drive
    type: routing
    actor: crossing                   # a vehicle or motorcycle spawned standing
    params:
      path_source: route
      mode: follow
      time_domain: none
      speed_ms: 5.56                  # 20 km/h, its test speed
      initial_speed_ms: 0.0           # from a standstill...
      acceleration_mps2: 2.0          # ...at exactly 2 m/s²
      route_vertices:
        - {kind: crossing, junction: 0, approach: right, turn: straight, distance: -25.0}
        - {kind: crossing, junction: 0, approach: right, turn: straight, distance: 40.0}
```

The numbers are plain fields, so a sweep varies them as any other: a
target speed's ±, a rate's ±2 m/s². The validator refuses a profile in
Driver mode, beside a time reference or with waypoint conditions, a start
speed without an acceleration, a rate that is not positive and a speed that
is negative, and warns about a Change Path Speed card on an entity no such
card drives.

### A vehicle's lights: the `vehicle_lights` card

A vehicle's own lights -- the ego's too -- are a **Vehicle Lights** card
(`vehicle_lights`): `low_beam`, `high_beam`, `position` and `fog`, each
`unchanged` (the default), `on` or `off`. They share CARLA's light state with
the turn indicators, and neither puts the other out: a `turn_indicator`
card, or an Autoware ego's own indicator commands, keep the beams lit.

```yaml
- id: target_dipped_beams
  type: vehicle_lights
  actor: target
  phase: init
  params: {low_beam: "on", position: "on"}
```

### Arriving together: timing a road user to reach its point when another reaches its own

A test that has a target meet the ego at a set place -- a car crossing the
ego's path at a junction, a pedestrian stepping out in front of it -- cannot
start the target at a set time: the ego's approach differs from run to run
(Autoware accelerates as it does). An **Arrive Together** card
(`type: arrive_together`, see
[Arriving together](trajectory.md#arriving-together-timing-a-road-user-to-reach-its-point-when-another-reaches-its-own))
on the target times the path its *Set Goal* card (Follow or Position mode,
`time_domain: none`, no waypoint conditions) drives it along, so it reaches
its point (`position`) when its partner (`partner`, empty: the ego) reaches
the partner's (`partner_position`) -- re-planned every tick from the ego's
progress along the route. It changes only the target's speed along its path,
within `max_acceleration_mps2`, `max_deceleration_mps2` and `max_speed_ms`
-- and, with `min_speed_ms`, never below that pace: a target that would be
early holds it and arrives early (a road user the test gives a speed, that
the ego has to yield to) instead of slowing down to wait for the ego.
With a final speed (`final_speed_ms`, or relative to the partner's:
`final_speed_delta_ms`, `final_speed_factor`) and a steady state
(`steady_state_time_s` or `steady_state_distance_m`), the target arrives at
that speed and holds it for that last stretch whatever the ego does -- so
the ego braking (its AEB) after that moment does not slow the target, as
Euro NCAP's "assuming no system reaction" asks. The card is over when the
target reaches its point (`tolerance_m`); its *Set Goal* card drives it on
at that speed. With `start: hold` the target keeps its speed -- stands, from
rest -- and changes to its final speed at `max_acceleration_mps2` at the
latest moment that still arrives on time: a Euro NCAP target launched at
its run-up acceleration, wherever it was stood. The plan is kept while it
still arrives within half a tick of the ego, so the noise in the ego's
measured speed does not brake a launched target back; the speed held through
the steady state is then trimmed (by at most 1 %, gently) to take up what
is left of that half tick, so the target arrives with the ego to well under
a millisecond. `lead_time_s` (seconds, default 0; negative: after) has the
target arrive that long before the ego, in time rather than distance (see
[trajectory.md](trajectory.md)) -- a cyclist at the conflict point 1 s before
the turning ego, however fast the ego approaches.

The points are route poses (`lane anchor=junction:0:entry ds=...`, `crossing
...`) as a Spawn card's `route_pose` takes them -- or a lanelet and s, which
are one map's. A conflict point the ego reaches on a **curve** (a turn across
a junction) is no route pose on every map; `meet: paths_cross` finds it
instead: the point where the ego's route first crosses the target's path, as
the card starts, with `partner_reference_ahead_m` (the ego's front: it
arrives with that point there), `across_partner_m` (the target's point that
far to the ego's left, square to its heading: an impact location
`(p / 100 - 0.5) * vehicle width`) and `actor_reference_ahead_m` (the
target's front). Those offsets are straight lines along and square to the
route at the crossing: right for straight roads crossing square, off on a
turn. **`meet: reference_points`** meets by points on the two bodies
instead -- `partner_reference: {x, y}` on the ego, `actor_reference: {x, y}`
on the target, each in its own body frame (x forward from its origin, y to
its left, metres; numbers or `${expr}`) -- finding where on their paths the
ego's point lies on the target's, each heading its path's tangent there --
a car that is driven (by its traffic backend, a policy, `follow` mode)
from its rear axle, which trails its origin along the path, to its origin:
short of a curve's tangent, as its rear axle runs inside. A
turning test then needs no map-fitted conflict point.

A Euro NCAP CCCscp-style test: the target car waits on the crossing road,
then is timed to reach the conflict point with the ego, the last 3.5 s at its
test speed:

```yaml
version: 1
id: cccscp_like
title: Crossing car timed to meet the ego at the junction
timeout_seconds: 60

route:
  segments:
    - kind: lane
      length: {min: 150}
      shape: straight
    - kind: junction
      turn: straight
      crossing_from_right: "yes"
    - kind: lane
      length: {min: 30}
  ego_spawn_s: 5.0

entities:
  - {id: ego, kind: ego, driven_by: autoware}
  - id: target
    kind: vehicle
    vehicle_type: vehicle.tesla.model3
    spawn: {hidden: true}

actions:
  # Brought in standing, 60 m back on the road crossing from the ego's right.
  - id: target_enters
    type: spawn
    actor: target
    trigger:
      type: route_progress
      params: {value: 0.0}
    params:
      speed_ms: 0.0
      route_pose: "crossing junction=0 approach=right turn=straight distance=-60"
  # Its path straight through the junction; its pace is the next card's.
  - id: target_drive
    type: routing
    actor: target
    trigger:
      type: action_state
      params: {action: target_enters, state: completeState}
    params:
      path_source: route
      mode: follow
      time_domain: none
      speed_ms: 0.0
      route_vertices:
        - {kind: crossing, junction: 0, approach: right, turn: straight, distance: -60.0}
        - {kind: crossing, junction: 0, approach: right, turn: straight, distance: 60.0}
  # Timed from when the ego is 150 m short of the junction: the target
  # reaches the conflict point when the ego does, at 30 km/h held for the
  # last 3.5 s.
  - id: target_meets_ego
    type: arrive_together
    actor: target
    trigger:
      type: route_progress
      params: {value: -150.0, anchor: "junction:0:entry"}
    params:
      # The conflict point on the ego's route: the crossing lane's centre,
      # here about 5 m into the junction (map-fitted: `meet: paths_cross`
      # finds it on any map).
      partner_position: "lane anchor=junction:0:entry ds=5.0"
      position: "crossing junction=0 approach=right turn=straight distance=5.0"
      final_speed_ms: 8.33        # 30 km/h, the test speed
      steady_state_time_s: 3.5
      start: hold                 # stand, then launch at 2 m/s² just in time
      max_acceleration_mps2: 2.0
      max_deceleration_mps2: 4.0
      max_speed_ms: 15.0

assertions:
  pass:
    - type: route_progress
      params: {value: 20.0, anchor: "junction:0:exit"}
  fail:
    - type: collision
      params: {}
    - type: timeout
      params: {timeout_seconds: 60}
```

The same card with the conflict point found where the paths cross, and
the impact on the ego's front at 75 % of its width from its right
(`(75 / 100 - 0.5) * 1.85 m` to the left of its centre line):

```yaml
    params:
      meet: paths_cross
      partner_reference_ahead_m: 2.4     # the ego's front bumper
      across_partner_m: 0.46             # impact location
      actor_reference_ahead_m: 2.4       # the target's front
      final_speed_ms: 8.33
      steady_state_time_s: 3.5
      max_acceleration_mps2: 2.0
```

A CPTA-style test: the ego turns left at the junction, and a pedestrian
crossing the road it turns into is timed so that its hip meets the ego's
front at the impact location, with the ego's heading at that moment -- no
conflict point, no heading fitted to one map:

```yaml
version: 1
id: cpta_like
title: Pedestrian crossing the road a turning ego enters
timeout_seconds: 60

route:
  segments:
    - kind: lane
      length: {min: 80}
    - kind: junction
      turn: left
    - kind: lane
      length: {min: 30}
  ego_spawn_s: 5.0

entities:
  - {id: ego, kind: ego, driven_by: autoware}
  - id: walker
    kind: pedestrian
    spawn: {hidden: true}

actions:
  - id: walker_enters
    type: spawn
    actor: walker
    trigger:
      type: route_progress
      params: {value: 0.0}
    params:
      speed_ms: 0.0
      route_pose: "roadside anchor=junction:0:exit ds=5 side=right kerb_distance=1.0"
  - id: walker_cross
    type: routing
    actor: walker
    trigger:
      type: action_state
      params: {action: walker_enters, state: completeState}
    params:
      path_source: route
      mode: position
      time_domain: none
      speed_ms: 0.0
      route_vertices:
        - {kind: roadside, anchor: "junction:0:exit", ds: 5.0, side: right, kerb_distance: 1.0}
        - {kind: roadside, anchor: "junction:0:exit", ds: 5.0, side: left, kerb_distance: 1.0}
  - id: walker_meets_ego
    type: arrive_together
    actor: walker
    trigger:
      type: route_progress
      params: {value: 10.0}
    params:
      meet: reference_points
      # The point on the ego's front (4.553 x 2.096 m) at 25 % of its width
      # from its right ...
      partner_reference: {x: 2.2765, y: -0.524}
      # ... meets the pedestrian's hip, 0.1 m ahead of its origin.
      actor_reference: {x: 0.1, y: 0.0}
      final_speed_ms: 1.39          # 5 km/h
      steady_state_distance_m: 3.0
      start: hold                   # stand, then 1 m of run-up
      max_acceleration_mps2: 0.96   # 1.39^2 / (2 x 1 m)
      max_speed_ms: 2.5

assertions:
  pass:
    - type: route_progress
      params: {value: 20.0, anchor: "junction:0:exit"}
  fail:
    - type: collision
      params: {}
    - type: timeout
      params: {timeout_seconds: 60}
```

In a document with parameters (the impact location and the VUT's box as
document parameters, swept over the grid) the reference point is written
with expressions:

```yaml
      partner_reference:
        x: "${vut_length_m / 2}"
        y: "${(impact_location_pct / 100 - 0.5) * vut_width_m}"
```

A CPNA-style pedestrian walks out from the nearside kerb to meet the ego's
front at its centre line, at 5 km/h over its last 3 m:

```yaml
version: 1
id: cpna_like
title: Pedestrian timed to step in front of the ego
timeout_seconds: 60

route:
  segments:
    - kind: lane
      length: {min: 200}
      shape: straight
  ego_spawn_s: 5.0

entities:
  - {id: ego, kind: ego, driven_by: autoware}
  - id: walker
    kind: pedestrian
    spawn: {hidden: true}

actions:
  - id: walker_enters
    type: spawn
    actor: walker
    trigger:
      type: route_progress
      params: {value: 0.0}
    params:
      speed_ms: 0.0
      route_pose: "roadside anchor=start ds=150 side=right kerb_distance=3.0"
  - id: walker_cross
    type: routing
    actor: walker
    trigger:
      type: action_state
      params: {action: walker_enters, state: completeState}
    params:
      path_source: route
      mode: follow
      time_domain: none
      speed_ms: 0.0
      route_vertices:
        - {kind: roadside, anchor: start, ds: 150.0, side: right, kerb_distance: 3.0}
        - {kind: roadside, anchor: start, ds: 150.0, side: left, kerb_distance: 3.0}
  - id: walker_meets_ego
    type: arrive_together
    actor: walker
    trigger:
      type: route_progress
      params: {value: 30.0}
    params:
      meet: paths_cross             # where its path crosses the ego's route
      partner_reference_ahead_m: 2.4
      final_speed_ms: 1.39          # 5 km/h
      steady_state_distance_m: 3.0
      max_acceleration_mps2: 1.0
      max_deceleration_mps2: 2.0
      max_speed_ms: 2.5             # what a pedestrian can run

assertions:
  pass:
    - type: route_progress
      params: {value: -2.0, anchor: end}
  fail:
    - type: collision
      params: {}
    - type: timeout
      params: {timeout_seconds: 60}
```

The validator refuses an Arrive Together card with a point missing (unless
the points are found where the paths cross), with two final speeds or two
steady states, a steady state without a final speed, a final speed above the
max speed, the actor as its own partner, and route poses the route search
cannot give; it warns about a card on an entity no speed-paced *Set Goal*
card drives, about points or offsets the card does not read, and about
paths crossing an ego with no route search (its path is then taken as
straight ahead of it).

### Entities in a logical scenario

* The **ego** needs no spawn lanelet and, with `ego_goal: true`, no goal: the
  route gives both. An Autoware ego is valid without its own goal then.
* A **hidden** entity needs no spawn lanelet either: it is declared but not
  spawned -- in the scenario, with no place and no actor in CARLA -- until
  its Spawn card spawns it, which then needs a place of its own (a
  `route_pose`).  Nothing of it waits anywhere, so any number of hidden
  entities, declared at one spawn or none, are set up whatever the
  simulator does with an actor out of sight; its box is read at setup, for
  the place it is spawned on to be cleared for it.
* A visible entity on a fixed lanelet draws a warning: that lanelet exists on
  one map only.
* A route search and a lanelet constraint search cannot both drive the
  expansion (validation error).
* A vehicle other than the ego with `vehicle_type: auto` and a `size`
  (`{length, width}`, m -- a recorded box, say) is the vehicle of the running
  CARLA whose bounding box is nearest that size, chosen when it is spawned:
  each candidate (a car, van, truck or bus; no emergency vehicle) is spawned
  once out of sight to read its box, so the choice follows the server's
  version and assets rather than a table written for one (`entity.fit`).
  A box is read once a process for a server of the same version and content
  packs (each pack's `carla-pack.json`) and the same blueprints, not once a
  world: a queue loads the map again before each case, and a multirun starts
  a server per case, but no pack is mounted while the scenarios run.
  With none fitting, or a size that is not finite and positive, it is the
  kind's default.  A `height` (`{length, width, height}`) is fitted as well,
  so a 5.3 x 2.0 x 2.3 m van is a van rather than a car of its footprint;
  a vehicle whose height was not read is fitted by its length and width
  alone, and a height that is not finite and positive is as none.  Each of `length`, `width` and an optional `height` may
  instead be a range, `{min, max}` (either bound open, either an expression):
  then only a vehicle whose box lies in every range is chosen -- the one
  nearest the ranges' middles (or their one bound) -- and a server with none
  refuses the case, `no blueprint fits <entity> on this server` (#4339).  The
  route search reads the most the width may be from `route.road_user_width_m`
  and a path's `width_m`, which whoever writes the document sets to it. `auto` without a size is a validation error, and so is a
  size on an entity that names its blueprint: nothing would read it. A
  motorcycle or a bicycle with `vehicle_type: auto` and a `size` is chosen
  the same way among the server's motorcycles or bicycles (their
  `base_type`); without a size it is whichever one the server has.
* A **pedestrian** names its walker blueprint, or is chosen by its age on the
  running CARLA: `vehicle_type: auto:child` is the first `walker.pedestrian.*`
  blueprint, by id, whose `age` attribute is `child` (0049 on CARLA 1.0, of
  0049-0052), `auto:adult` the first adult's, `auto` the first of any age --
  the same walker every run on one server. These take no size, and no other
  kind takes `auto:child` or `auto:adult`.

  ```yaml
  - {id: child, kind: pedestrian, vehicle_type: "auto:child", spawn: {hidden: true}}
  ```
* `color` paints a vehicle, the ego, a motorcycle or a bicycle: `"R,G,B"`
  (three whole numbers 0-255, `"50,50,50"`) or a name -- `black`, `dark_grey`, `grey`,
  `silver`, `white`, `red`, `dark_red`, `blue`, `dark_blue`, `green`,
  `dark_green`, `yellow`, `orange` (`NAMED_COLORS`; any case, `gray` for
  `grey`). It is set as the blueprint's `color` attribute when the vehicle
  spawns, directly, whatever colours the blueprint recommends; a blueprint
  with no such attribute spawns in its own colour, which the run warns of
  once per blueprint. Unset, the blueprint's own. Euro NCAP's obstruction
  vehicles are "of a dark colour" (Appendix B): `color: dark_grey`. A
  malformed colour, or one on a pedestrian (a walker has none), is a
  validation error. The ego's lands on the run's ego config
  (`EgoConfig.color`) unless the run already set one.
* A `motorcycle` (`kind: motorcycle`) is an NPC vehicle on a motorcycle's
  blueprint (`MotorcycleEntity`) and may do whatever a `vehicle` may. Its
  `vehicle_type` is `auto` by default: whichever motorcycle the running CARLA
  has. With a `size` it is chosen as a vehicle's `auto` is, but among the
  server's motorcycles (`base_type` `motorcycle`): the one nearest the size,
  or with ranges only one whose box lies in every range, nearest their
  middles -- none is a refusal naming the entity. On mini-carla's
  motorcycles (`yamaha.yzf` 2.19 x 0.866 m, `harley-davidson.low_rider`
  2.35 x 0.766, `kawasaki.ninja` 2.044 x 0.796, `vespa.zx125` 1.818 x 0.866)
  a range of length 1.65-2.615 m and width 0.615-0.96 m holds all four. A
  blueprint it names must be a motorcycle's, which the run checks when it
  spawns it.
* A `bicycle` (`kind: bicycle`) is the same on a bicycle's blueprint
  (`BicycleEntity`, `base_type` `bicycle`): whichever bicycle the running
  CARLA has by default -- with a `size`, the one of its bicycles nearest it,
  as a motorcycle's (of mini-carla's `diamondback.century` 1.656 x 0.582 m,
  `gazelle.omafiets` 1.844 x 0.66 and `bh.crossbike` 1.51 x 0.866, a width
  range of 0.43-0.6 m holds only the Diamondback) -- every action a `vehicle` may (a route follow along
  route poses, Spawn/Despawn, Set Speed, ...), and a `collision` condition's
  `target_type: BICYCLE` is a collision with one.

  ```yaml
  - {id: cyclist, kind: bicycle, spawn: {hidden: true}}
  ```
* A `prop` (`kind: prop`) is a static obstacle -- a box, a barrier, a cone
  -- that a condition names by its id as it names a road user: a
  `collision`'s `target`, an `entity_distance`'s `source` or `target`, and
  any other condition that takes an entity. Its `vehicle_type` is one
  `static.prop.*` blueprint (`static.prop.constructioncone` by default; no
  wildcards). It is put in the scene as a Spawn card's prop is
  (`SpawnAction`): under the entity's role (`npc<N>`, set as the actor's
  `role_name`), on the road surface, the server checked at setup for its
  blueprint, and recorded in the trajectory log as a `prop` record named by
  the role. Not hidden, it stands at its spawn from the start; hidden, its
  Spawn card puts it at the card's place (none: where it was declared to
  spawn), and a Despawn card on it takes it away. Nothing drives it, so
  those are the only cards it takes (any other is a validation error), and
  it has no size, no colour and no initial speed (each a validation error).

  ```yaml
  - {id: box, kind: prop, vehicle_type: static.prop.creasedbox01, spawn: {hidden: true}}
  ```

### Entities chosen while it runs: `selectors`

A field of a card or a condition that names an entity (`relative_to`,
`target`, `entity`, ...) may name a **selector** instead: an entity picked
again every tick of the run, from the entities a condition leaves. A logical
scenario then says "the vehicle ahead of the NPC" without fixing which one it
is -- which a sweep that moves the scenario could not keep.

```yaml
selectors:
  - id: ahead_of_npc
    kinds: [ego, vehicle]            # who it chooses from (default: these)
    where:                           # a condition tree; $candidate is each one
      type: any
      children:
        - {type: entity_distance, params: {source: npc, target: $candidate, rule: less_than, distance: 20}}
        - type: all
          children:
            - {type: time_headway, params: {entity: npc, target: $candidate, rule: less_than, seconds: 5}}
            - {type: entity_distance, params: {source: npc, target: $candidate, rule: less_than, distance: 50}}
    pick: {type: nearest_ahead, of: npc}

actions:
  - id: npc_follows
    type: set_relative_speed
    actor: npc
    params: {relative_to: ahead_of_npc, delta_kmh: 7.2, continuous: true, max_kmh: 36, otherwise_kmh: 36}
```

Here the NPC closes on whichever vehicle is ahead of it in its lane, within
20 m or 5 s (and 50 m), at 2 m/s more than that one, never faster than
36 km/h, and drives at 36 km/h with none: scenario_simulator_v2's following,
written out.

* **Candidates**: every entity of `kinds` the case spawns, other than the
  pick's `of`. Each tick, before any card acts, `where` is checked for each
  of them -- whether or not it is in the scene, so a condition counting time
  counts every tick -- and the ones in the scene it holds for are kept.
* **`pick`**: `nearest_ahead` (the default) takes the one nearest ahead of
  `of`, bumper to bumper along its lane: the vehicle-ahead measure
  (`vehicle_ahead_gap_m`) read from `of` rather than the ego. `same_lane:
  false` counts one in a lane beside it too. `nearest` takes the one nearest
  `of`, centre to centre; `first` the first in the document's order.
  `within_m` leaves out one farther than that from `of`, so it is
  `nearest_ahead`'s and `nearest`'s: `first`, measured from nothing, refuses
  it. A tie goes to the earlier.
* **None picked** (none left, or `of` not in the scene): the field names an
  entity not in the scene that tick, and the card or the condition does what
  it does then. `set_relative_speed`'s `otherwise_kmh` is the target
  meanwhile; without it nothing is commanded. A walker picked, in the scene,
  is waited for until its speed is measured (its first read gives none, nor
  does its first after ticks it was not picked: its move over them is not
  its speed), `otherwise_kmh` or not; a `speed_cap` sends nothing
  meanwhile, leaving in force what it sent last.
* A selector's id is not an entity's, nor another selector's; `pick.of`
  names an entity. `$candidate` stands only in a selector's `where`, and an
  action's `actor` is always an entity. An initialization-phase card cannot
  read a selector: nothing has been picked before the first tick.
* The run's log says what each picked, and for how many ticks; each change
  is in the debug log.

## Parameters and the grid

A test protocol is a matrix of cases, not one scenario: Euro NCAP's CCRs runs
the VUT at every speed from 10 to 80 km/h against a stationary target at every
impact location across its width, some cells Standard, some Extended, some
not tested. One document carries the whole matrix:

* `parameters` declare the numbers the scenario is written in;
* any number of the document may be an **expression** over them, `${...}`;
* `sweep` lays out the grid -- which values each parameter takes, which
  combinations are dropped, which are tagged what -- with the sweeper's own
  sections ([A grid of cases](usage.md#a-grid-of-cases)).

```yaml
version: 1
id: ccrs_grid
title: Car-to-Car Rear stationary (CCRs)
timeout_seconds: "${(target_distance_m + 40) / (vut_speed_kmh / 3.6) + 10}"

parameters:
  - {name: vut_speed_kmh, default: 50, unit: km/h, description: VUT test speed, min: 10, max: 80}
  - {name: impact_location_pct, default: 0, unit: "%", description: "-50 right edge .. 50 left edge", min: -50, max: 50}
  - {name: vut_width_m, default: 1.8, unit: m, description: VUT width}
  - {name: target_distance_m, default: 100, unit: m, description: "how far ahead of the VUT the target stands"}

sweep:
  constraints:                    # parameter -> its one distribution
    vut_speed_kmh: [{type: values, values: [10, 20, 30, 40, 50, 60, 70, 80]}]
    impact_location_pct: [{type: values, values: [-50, -25, 0, 25, 50]}]
  relations:                      # a combination they do not hold for is not tested
    - "vut_speed_kmh >= 20 or impact_location_pct == 0"
  tags:                           # each case carries the tags that hold for it
    standard: "impact_location_pct >= -25 and impact_location_pct <= 25"
    extended: "impact_location_pct < -25 or impact_location_pct > 25"

route:
  segments:
    - {kind: lane, length: {min: 160}, shape: straight, lanes_left: {max: 0}}
  ego_spawn_s: 0.0
  ego_goal: true

entities:
  - {id: ego, kind: ego, driven_by: autoware, initial_speed_kmh: "${vut_speed_kmh}"}
  - id: target
    kind: vehicle
    spawn: {hidden: true}

actions:
  # The target stands in the ego's lane, target_distance_m ahead, offset
  # across it by the impact location: on the first tick.
  - id: target_placed
    type: spawn
    actor: target
    trigger:
      type: route_progress
      params: {value: 0.0, anchor: start}
    params:
      speed_ms: 0.0
      route_pose: "lane ds=${target_distance_m} offset=${impact_location_pct / 100 * vut_width_m}"

assertions:
  pass:
    - type: route_progress
      params: {value: "${-target_distance_m / 2}", anchor: end}
  fail:
    - type: collision
      params: {}
    - type: timeout
      params: {timeout_seconds: "${(target_distance_m + 40) / (vut_speed_kmh / 3.6) + 10}"}
```

This expands to 36 cases (8 speeds by 5 locations, 10 km/h at 0 % only), each
on every route match of the map: `scenario-expand scenario=ccrs_grid
++sweep.case_tags_filter=[standard]` lists the 22 Standard ones. Each case
says how many there are on the map, `scenario.route.case_count=36` times the
matches -- the 4 N/A cells the relation drops are not counted -- for the
gate's case coverage, which reaches 100% when every one of them has run. The
filtered run writes the same count: it runs 22 of the logical scenario's 36
cases per match, and its coverage is 22/36 ([Case
coverage](gate.md#case-coverage)).

### `parameters`

| Key | Type | Default | Meaning |
|-----|------|---------|---------|
| `name` | text | -- (required) | A lower_snake identifier (`^[a-z][a-z0-9_]*$`), not an expression function's name; unique. Expressions read it; a run sets it with `scenario.params.<name>=<value>`. |
| `default` | number | `0.0` | Its value when nothing sets another. |
| `unit` | text | `""` | Shown beside it; nothing reads it (`km/h`, `%`). |
| `description` | text | `""` | For the person editing the scenario. |
| `min`, `max` | number or null | `null` | Its range: a default, a `values` entry or a distribution's bound outside it is a validation error. |

### Expressions

A value that is **entirely** `${expr}` is the expression's number (a whole
number is an int, so an integer field takes it); a `${expr}` **inside** a
longer text is replaced by the number, formatted (12 significant digits, no
`.0` on a whole number): `"lane ds=${target_distance_m} offset=${o * w}"`.
They may be written in

* any parameter of an action or a condition card -- triggers, waypoint
  conditions (`advance_conditions`), assertions, nested `all` / `any` / `not`
  trees -- including a route vertex list (rows or the text form) and a spawn
  card's `route_pose`;
* an entity's `initial_speed_kmh`, a fixed spawn's `s` (`spawn.s.value`:
  where along its lanelet it starts), and the document's `timeout_seconds`;
* an entity's or an action's `enabled`, which is true where the expression
  is not 0 ([Actions and entities only some cases have](#actions-and-entities-only-some-cases-have));
* an entity's `size.length` and `size.width`, and the `by` of a
  `vehicle_type` a parameter chooses ([A road user's model in each case](#a-road-users-model-in-each-case));
* the route search's `ego_spawn_s`, `ego_goal_margin` and every length
  bound: a segment's `length.min` / `length.max` and a junction path's
  `before` / `after` bounds ([Route search expressions](#route-search-expressions)).

The document stores an expression as written, and the editor shows it so; it
is replaced by its number when the scenario is compiled for a run
(`compile_document(document, params=...)`,
`autoware_carla_scenario.authoring.parameters.resolve_document`).

An expression holds numbers, parameter names, `+ - * / ** %`, a unary `-`,
parentheses, `abs`, `min`, `max`, `sqrt`, `round` (`round(x)` or
`round(x, digits)`; a half rounds to the even neighbour, as Python's does:
`${round(2.5)}` is 2, `${round(3.5)}` is 4), `floor`, `ceil`, the
trigonometry `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2(y, x)`,
`hypot(x, y)` -- angles in radians, as the document's headings are --
`radians` and `degrees` to convert a protocol's degrees
(`${sin(radians(crossing_angle_deg)) * gap_m}`), the constant `pi`, the
comparisons `< <= > >= == !=` (chained too), `and` / `or` / `not` and
`a if c else b`. It is parsed with Python's `ast` and walked, never run:
attribute access (`a.b`), subscripts, strings and any other call are refused.
An expression of more than 200 operators and brackets is refused as nested
too deep, told before it is parsed: parsing and walking it recurse, which
overflows the stack under Pyodide instead of raising (#3570). The sweep's
relations and derived terms have the same limit.
A `${...}` that is a dotted key or a resolver (`${map.no_3d_model_lanelet_ids}`,
`${oc.env:HOME}`) is a Hydra interpolation and left alone. A text that is a
valid expression is never a key, so a decimal subtracted without spaces is
an expression: `${gap_m-1.5}` and `${gap_m-0.5e3}` are numbers, while
`${waypoints.0.x}` (a list index) and `${a-b.c}` are keys -- the latter is
not `a` minus an attribute of `b`, which an expression may not read.

### `sweep`

The sweeper's sections over the parameters' names
([A grid of cases](usage.md#a-grid-of-cases),
[Relations between parameters](usage.md#relations-between-parameters-z3)):

| Key | Meaning |
|-----|---------|
| `constraints` | parameter -> `[{type: values, values: [...]}]` (each value a case; several such parameters, their product), `[{type: uniform, low, high}]` or `[{type: normal, mean, std, low?, high?}]` (drawn `samples` times per case; a normal on a parameter with a `min` needs a `low`, with a `max` a `high`, inside the range). |
| `derived` | parameter -> an expression (the relations' grammar: `+ - * /`, `abs`, `min`, `max`) over the enumerated parameters, earlier derived ones and the defaults, worked out per combination: Euro NCAP CCRm's target speed tied to the VUT's, `{gvt_speed_kmh: "vut_speed_kmh / 2"}`. Not over a drawn one. |
| `relations` | conditions every case meets; a combination they do not hold for is dropped (an N/A cell). |
| `tags` | tag -> condition; a case carries every tag that holds for it, `scenario.case_tags=[standard]`. |
| `samples`, `seed` | as `sweep.samples` / `sweep.seed`. A `seed` is refused without a drawn (`uniform` / `normal`) parameter, the only values it seeds (#3125). |

An export renders it into the config's `sweep`, each parameter spelled as its
key, `scenario.params.<name>`, with the parameters' defaults as
`sweep.defaults` (what a key a case does not set holds), and declares
`scenario.params.<name>: null` for each parameter and `scenario.case_tags:
[]`. Like the route search, it is copied at export time: re-export after
changing it. Each expanded case runs with its values as
`scenario.params.<name>=<value>` overrides; the run
(`DeclarativeScenario`, `scenario.params`) compiles the document at them, a
parameter no override sets taking its default. The ego's initial speed and
spawn `s`, which the runner reads from `ego.initial_speed_kmh` and
`ego.spawn_s` before the scenario is built, read the run's parameters too: an
export writes them
`${scenario_document:'<id>',ego.initial_speed_kmh,${scenario.params}}` (and
`...,ego.spawn.s.value,...`).

`sweep.case_tags_filter` (a run's option, not the document's) keeps the cases
carrying at least one of the tags it lists, before `sweep.case_index` counts
them. With a route search, every combination runs on every match:
`scenario.route.case_count` is then the number of cases on the map, the
combinations `relations` keep times the matches, which the gate's case
coverage counts against. It is counted before `sweep.case_tags_filter`: a
filtered run still counts the whole logical scenario, and covers the share of
it the filter kept. A drawn parameter (`uniform`, `normal`) makes samples of a
case, not cases: each combination on each match is counted once, however
many `samples` run, and the gate keys a run by its combination alone
([Case coverage](gate.md#case-coverage)).

### Route search expressions

A protocol run at 10 to 130 km/h needs a straight of some 40 m at the low end
and over 200 m at the high one: a fixed `length.min` either drops every fast
case or lets slow cases start where no test track would. So a route search's
distances, lengths and sight distances (the bounds of `length`, `sight_*` and
a path's `before` / `after`) may be expressions too, as may the road users'
widths (`road_user_width_m`, a path's `width_m`) and `kerb_pass`'s
`width_m`, `clearance_m`, `ego_offset_m`, `from_ds` and `to_ds`:

```text
route:
  segments:
    - kind: lane
      length: {min: "${vut_speed_kmh / 3.6 * 6 + target_distance_m}", max: 300}
  ego_spawn_s: "${min(5, vut_speed_kmh / 10)}"
```

* **A run** compiles the document at its parameters, so a run that was not
  expanded searches its map with the route its values make.
* **The expansion** (`scenario-expand`, the `lanelet_constraint` sweeper)
  evaluates the export's `sweep.route` for each combination of the grid --
  each name read as `scenario.params.<name>`: the combination's value, else the
  run's override, the config's or `sweep.defaults`' -- and searches the map
  once per distinct route the combinations give (a speed tied route searched
  once per speed, whatever the impact locations). A combination a relation
  of the parameters alone drops (one reading no drawn parameter, no
  parameter the config interpolates and no value a match measures) is not
  searched, as the validator judges only those the relations keep: a route
  with no value there (`240 / (vut_speed_kmh - 10)` with
  `vut_speed_kmh > 10`) expands (#4482). Every combination is still searched
  with `odd_sample`, whose draws go on from case to case, and when the
  combinations kept give no case at all, to report why. A document with no `sweep`
  (or `sweep: {}`) still has its defaults exported as `sweep.defaults`, so its
  route is searched once, at them (#4459). Each combination then runs
  on each of *its* matches: cases are combinations times their own matches,
  and a combination whose route the map does not have runs nowhere (the log
  says how many searches there were). `scenario.route.case_count` is the
  number of all those cases on the map that `relations` keep.
* **The export** keeps the expressions in `sweep.route` as written, escaped
  (`\${...}`) so that Hydra does not take them for interpolations; they
  name the document's parameters, not config keys.

A route expression may not read a parameter a distribution draws (`uniform`,
`normal`): the draws are made after the route is searched (refused when the
sweep is expanded). The validator evaluates the route at the defaults and at
each grid point like every other expression; a value its field refuses -- a
negative length, a `min` above the `max` -- is an error at the field naming the
point (`route.ego_spawn_s: At vut_speed_kmh=10: Input should be greater than
or equal to 0.`).

### Actions and entities only some cases have

A protocol's cases do not all have the same road users. Euro NCAP's CCCscp
(crossing, straight path) runs its Standard Range with three parked cars
obstructing the VUT's view of the crossing and its Extended Range without
them: the same document, a swept parameter, and an `enabled` switch on the
entities that only some cases have.

```yaml
parameters:
  - {name: obstructed, default: 1, min: 0, max: 1, description: "1 Standard Range, 0 Extended Range"}
sweep:
  constraints:
    obstructed: [{type: values, values: [0, 1]}]
  tags:
    standard: "obstructed == 1"
    extended: "obstructed == 0"

entities:
  - {id: ego, kind: ego, driven_by: autoware, initial_speed_kmh: "${vut_speed_kmh}"}
  - {id: gvt, kind: vehicle, spawn: {hidden: true}}
  - id: obstruction_1
    kind: vehicle
    color: dark_grey               # Appendix B: "of a dark colour"
    enabled: "${obstructed == 1}"  # spawned in the Standard Range only
    spawn: {hidden: true}
  # obstruction_2, obstruction_3 alike

actions:
  - id: obstruction_1_parked
    type: spawn
    actor: obstruction_1           # dropped with its entity: no switch of its own
    trigger: {type: route_progress, params: {value: 0.0, anchor: start}}
    params: {speed_ms: 0.0, route_pose: "lane ds=30 offset=3.5"}
```

* `enabled` (default `true`) is a bool or an expression over the
  parameters, true where its value is not 0. It is resolved for each case
  when the document is compiled (`compile_document(document, params=...)`).
* A disabled **action** is not built at all: its trigger is never
  evaluated and it has no state. An `action_state` condition naming it sees
  an action that **never started**: it stays in `standbyState` for the whole
  run, so a condition waiting on `completeState` never holds and one on
  `standbyState` always does.
* A disabled **entity** (any kind but the ego, which every run has: a
  validation error) is not spawned, and its actions are not built, whatever
  their own switch says. It keeps its role (`npc<N>`), so the other
  entities' roles are the same in every case; a condition naming it --
  a collision's `target`, an `entity_distance` -- watches a role no actor
  has, and sees no such actor. An environment action (weather, traffic, a
  construction zone, ...) is no entity's own: an `actor` written on one is
  ignored -- the validator warns of it, the editor clears it -- and does not
  take the action out with that entity.
* A disabled action of an entity whose kind each case chooses is not held
  to that entity's kind in the case -- it is never built -- so a card only
  the cases of one kind have may be written for it
  ([A road user's kind in each case](#a-road-users-kind-in-each-case)). An
  entity of one kind is held to it whether or not its card is enabled.
* The validator warns of each condition (or card field) that names an action
  or an entity that can be disabled -- `enabled: false`, or an expression --
  from outside what is dropped with it: a reference in the entity's own
  actions, or in an action switched by the same `enabled`, is not warned of.
  A route vertex's `ref=` (the entity its `gap=` is measured from) is such a
  reference, in a Spawn card's route pose, a Set Goal card's route vertices
  or a condition's place alike: where the entity is left out, the gap has no
  box to be measured from and nothing is placed there (#4411).
  A disabled entity's or action's card is still validated as any card is,
  but for the kind of its actor.
* The editor offers *Enabled* on every action card and on every entity card
  but the ego's, with *Enabled when* for an expression once the document has
  parameters; a card the parameters' defaults leave out is drawn greyed, its
  expression beside its title.

### A road user's model in each case

One logical scenario often runs with road users of several categories -- an
adult and a child crossing, a car and a bus oncoming -- that are the same
scenario in every other respect. Rather than one document per category, a
swept parameter chooses the model in each case:

```yaml
parameters:
  - {name: walker_category, default: 0, min: 0, max: 1, description: "0 adult, 1 child"}
  - {name: vehicle_category, default: 0, min: 0, max: 1, description: "0 car, 1 bus"}
sweep:
  constraints:
    walker_category: [{type: values, values: [0, 1]}]
    vehicle_category: [{type: values, values: [0, 1]}]

entities:
  - id: walker
    kind: pedestrian
    vehicle_type:
      by: "${walker_category}"          # the index of the choice, in every case
      choices: ["auto:adult", "auto:child"]
  - id: oncoming
    kind: vehicle
    vehicle_type: auto                   # the vehicle nearest the size
    size:
      length: "${10.5 if vehicle_category == 1 else 4.5}"
      width: "${2.5 if vehicle_category == 1 else 1.8}"
```

* `vehicle_type` is a blueprint (or `auto`, `auto:child`, `auto:adult`), or
  `{by, choices}`: `by` is an expression whose value is a whole number from 0
  to the number of choices less one, and the choice at that index is the
  entity's `vehicle_type` in the case. It is resolved when the document is
  compiled, as every expression is, so a run sees a plain `vehicle_type`.
* `size.length` and `size.width` may be expressions, as a number field may:
  an expression never chooses a text, so a `vehicle_type: auto` vehicle's
  category is its size.
* Each case is validated as the concrete scenario it is
  ([What the validator checks](#what-the-validator-checks)): the choice it
  makes must suit the entity's kind (a pedestrian's a `walker.*` blueprint
  or an age), and its size must be above 0. A `by` whose value is no index
  of the choices at the defaults, at a point of the grid or at a draw point
  of a drawn parameter is an error at `vehicle_type.by`, naming the point.
* The ego's model is not chosen this way (a validation error): it is the
  run's `ego.vehicle_type`, which the export reads off the document, and a
  sweep sets it as any config key.
* The editor shows a choice on the entity's card as written, and leaves it
  as it is; it is edited in the document's YAML.
* A model choice stays within the entity's kind; to vary the kind too -- a
  pedestrian in one case, a box in another -- choose the kind
  ([A road user's kind in each case](#a-road-users-kind-in-each-case)).

### A pedestrian's posture in each case

A pedestrian lies, sits or crouches for the whole run with a `posture`
([Postures](pedestrian_motion.md#postures)), which a parameter may choose for
each case as a model choice chooses a `vehicle_type`:

```yaml
parameters:
  - {name: walker_posture, default: 0, min: 0, max: 1, description: "0 standing, 1 lying"}
sweep:
  constraints:
    walker_posture: [{type: values, values: [0, 1]}]

entities:
  - id: walker
    kind: pedestrian
    vehicle_type: "auto:child"
    posture: {by: "${walker_posture}", choices: [standing, lying_supine]}
```

* `posture` is `standing` (the default, the walker's own animation), a
  posture of the bundled table (`lying_supine`, `lying_prone`, `lying_side`,
  `sitting`, `crouching`), or `{by, choices}`, resolved as a model choice is.
* Each case is validated as the concrete scenario it is: a posture the table
  does not have, or one other than `standing` on any kind but a pedestrian,
  is an error at `posture`, and a `by` that is no index of the choices an
  error at `posture.by`.
* The ego's posture is never chosen (an error at `posture`): only a
  pedestrian holds one.
* An entity whose kind is chosen for each case
  ([A road user's kind in each case](#a-road-users-kind-in-each-case)) may
  carry a posture other than `standing` only if every case makes it a
  pedestrian: `posture` is the entity's, not one of the kind choices', so a
  case choosing another kind is an error at `posture`.
* A pedestrian holding a posture takes its movement and animation: a walk or
  motion card on it that does not override ends the run in error, which the
  validator cannot tell ([Postures](pedestrian_motion.md#postures)).
* The editor shows no posture on the entity's card, and leaves it as it is;
  it is edited in the document's YAML.

### A road user's kind in each case

A model choice stays within one kind. A test such as "the ego stops before
whatever stands in its lane" asks the same question of a pedestrian, a car,
a bicycle and a box -- four kinds, one of them a static obstacle. Rather
than one document per kind, or one entity per kind each `enabled` in its
cases with every card and condition repeated, a swept parameter chooses the
entity's kind, and its model with it:

```yaml
parameters:
  - {name: obstacle_kind, default: 0, min: 0, max: 3, description: "0 adult, 1 car, 2 bicycle, 3 box"}
sweep:
  constraints:
    obstacle_kind: [{type: values, values: [0, 1, 2, 3]}]

entities:
  - {id: ego, kind: ego, driven_by: autoware, initial_speed_kmh: 30}
  - id: obstacle
    kind:
      by: "${obstacle_kind}"            # the index of the choice, in every case
      choices:
        - {kind: pedestrian, vehicle_type: "auto:adult"}
        - {kind: vehicle, vehicle_type: auto, size: {length: 4.5, width: 1.8}, color: dark_grey}
        - {kind: bicycle}                # the kind's default model
        - {kind: prop, vehicle_type: static.prop.creasedbox01}
    spawn: {hidden: true}

actions:
  - id: obstacle_enters
    type: spawn                          # a card every choice's kind takes
    actor: obstacle
    trigger: {type: route_progress, params: {value: 0.0, anchor: start}}
    params: {route_pose: "lane ds=40"}
  - id: obstacle_walks
    type: walk_straight                  # only the pedestrian's cases have it
    actor: obstacle
    enabled: "${obstacle_kind == 0}"
    trigger: {type: action_state, params: {action: obstacle_enters, state: completeState}}
    params: {speed_ms: 1.0}

assertions:
  fail:
    - {type: collision, params: {target: obstacle}}   # whichever it is
```

* `kind` is a kind, or `{by, choices}`, as a model choice is: `by` is an
  expression whose value is a whole number from 0 to the number of choices
  less one, and the choice at that index is the entity's in the case. A
  choice is `{kind, vehicle_type, size, color}`: `kind` is any kind but
  `ego` (whose kind is never chosen), and the others are the entity's model
  in the cases that choose it, as an entity of that kind writes them --
  left out, the kind's default blueprint, no size, the blueprint's own
  colour. A choice's `size` may be an expression. The choice is resolved
  when the document is compiled, as every expression is, so a run sees a
  plain `kind` and `vehicle_type`.
* The entity's model is its choices': a `vehicle_type`, `size` or `color`
  written on the entity itself is a validation error. Everything else on
  the entity -- its spawn, its initial speed, `enabled` -- is the same in
  every case, and is checked in each as that case's kind's.
* The entity keeps one id and one role (`npc<N>`) in every case, so a
  condition naming it -- a collision's `target`, an `entity_distance` --
  is written once and watches whatever the case spawned.
* Each case is validated as the concrete scenario it is
  ([What the validator checks](#what-the-validator-checks)): its choice must
  suit its kind (a prop's one `static.prop.*` blueprint, a pedestrian's a
  `walker.*` one or an age, ...), and every card the case builds on the
  entity must be one its kind takes. An error a choice makes is reported at
  the choice (`entities[1].kind.choices[3].vehicle_type: At
  obstacle_kind=3: A prop is one CARLA prop blueprint ...`), one a card
  makes at the card, naming the case. A card only some kinds take is
  switched by `enabled` to those cases: a card a case disables is not held
  to the kind the actor has in that case. A `by` whose value is no index of the choices is an error at
  `kind.by`, naming the point.
* The editor shows a chosen kind on the entity's card as written, and its
  model in the choices; it is edited in the document's YAML.

### What the validator checks

As written: each parameter's name (pattern, uniqueness, not a function or
constant name, not a Python keyword such as `lambda` or `in`, which no
expression could read), range (`min <= max`, the default inside it); the
sweep's constraints (a declared parameter, a well-formed distribution, every
value and every bound inside the parameter's range, and a `normal` on a
parameter with a `min` or `max` truncated to it: a finite `low` for a `min`,
a finite `high` for a `max`, since an untruncated normal draws past them),
derived keys, relations and tags (they
parse, and name declared parameters); every expression's syntax and names (an
undeclared one is an error at the field, listing the declared ones). A
parameter no expression reads is a warning. A parameter a derived key reads
counts as read, and so does an unswept one a relation or a tag reads (read at
its default, it decides which cases expand or carry the tag); a swept one --
a key of the constraints or of the derived keys, whose value each case sets --
that only a relation or a tag reads is still warned of, since the value a case
gives it changes nothing in the scenario (a constrained one makes the grid
repeat the same scenario).

Then the document is evaluated at the defaults and at **every combination of
the grid** the relations keep (up to 5000): an expression with no value there
(a division by zero, the square root of a negative number) is an error at its
field, naming the combination (`At vut_speed_kmh=40, impact_location_pct=-50:
'10 / (vut_speed_kmh - 40)' divides by zero ...`), and the concrete scenario
each of the first 200 combinations makes is validated as any document is (a
negative speed, an `all` with one child), an error the defaults' scenario does
not have named with its combination. Each derived key's value at every
combination the relations keep, as the case writes it (rounded to 1e-9), must
be inside its parameter's range: one outside is an error at
`sweep.derived.<key>`, naming the first such combination. A relation that
drops every combination is an error.

A parameter a `uniform` or `normal` draws takes no grid value, so it is
evaluated, and its concrete scenario validated, at **draw points**, the other
parameters at their defaults (where the relations hold): the ends of the
range it is drawn from (`low` and `high`; on a side a `normal` leaves
unbounded, the parameter's `min` or `max`, or else three standard deviations
past the `mean`, or past the other bound where it lies beyond the mean) and a
point between them that is no whole number (the midpoint, unless that is one
or the relations drop it: then the next such point the relations keep). An
error there names the draw (`entities[1].vehicle_type.by: At
walker_category=0.2 (drawn): ... no index of the choices`), once per field: a
model choice's `by` reading a drawn parameter rounds it
(`${round(walker_category)}`).

## Matching semantics

A **match** is a sequence of lanelets, each following the one before in the
routing graph (vehicle participant, German traffic rules -- the same graph the
constraint sweeper builds; no lane changes, no lanelet twice), cut into the
pattern's segments in order. A lanelet the graph leaves out -- one its
traffic rules refuse, `participant:vehicle=no` -- is never part of a match,
not even a lone one:

* lane segments cover non-junction lanelets, junction segments junction
  lanelets (`turn_direction` tagged, and no approach lane: a turn pocket
  before the junction, and the flare into it, are a lane segment's), so a lane segment always ends where the
  next junction begins;
* segments meet at lanelet boundaries, except that a **first** lane segment may
  start part-way into its first lanelet and a **last** lane segment may end
  part-way into its last -- which is how their length is kept within range.

The part of the road a match covers is fixed, so one road is found once:

* a **first lane segment** is grown *backwards* from where it ends to its
  maximum length and cut there; if the road runs out first (a junction, or
  nothing precedes), it starts where the road does;
* a **last lane segment** is grown forwards to its maximum, and ends earlier
  only at a junction or where the road ends;
* a **lone lane segment** (the whole pattern) starts where its road starts;
* every **interior lane segment** covers whole lanelets; its length is their
  sum and must lie in its range;
* a **first junction segment** starts where the junction does (its first
  lanelet has no junction predecessor); a **last** one ends where it does.

At a fork every branch is tried, and where two adjacent lane segments may meet
at more than one lanelet boundary, each split is its own match. Matches are
deduplicated by (lanelet ids, start, end, lanelets per segment) and sorted by
the same; `RouteMatch.index` is the position in the returned list.

**Route s** runs along the route lanelets' centrelines, `0` at the match's
start (`start_s` metres into its first lanelet) to its length (`end_s` metres
into its last).

### Stop lines

Route search, the ego's goal, the `has_stop_line` and
`has_traffic_light_stop_line` constraints, the `stop_line_offset` binding,
the `stop_line_distance_m` measure, the `temporary_stop_at_stop_lines`
condition (`get_stop_line_poses`) read the map's stop lines from one model
of them (`MapFeatures.stop_lines`, `route/stop_index.py`, #3776); the STL
driver policy reads them off the map set's Lanelet2 map with a port of it,
which a test checks against it ([driver_interface.md](driver_interface.md)):

* **Which lines.** The lines of a regulatory element a lanelet refers to,
  every line of it: a traffic light's; a stop sign's (a `traffic_sign` whose
  sign type -- its `sign_type`, else the `subtype` of the sign it refers to
  -- is `stop_sign`, `stop` or `de206`; any other sign is none); a road
  marking's (`refers` a `stop_line`); a detection area's, which a vehicle
  stops at only for an obstacle in the area, so none of these reads it, and
  neither does the driver policy. A `stop_line` line string nothing
  refers to is none.
* **Where.** On the lanelet the line lies across, where its middle projects:
  a line lying before the start of the lanelet whose element names it is on
  the lane leading in, one past its end on the lane after.
* **At a junction's entry.** A line on a junction lanelet is the stop line
  of the lane leading into the junction when it lies before the way through
  the junction first meets another approach's way (where their centrelines
  cross; anywhere along a way that meets none; always within 2 m of the
  junction's start). The way is read over its junction lanelets, so a line
  at the entry of a second, short one counts too. A line further in is the
  junction's own, and none of these reads it.
* **Ending at a line.** A lane segment ends at a stop line by the map's
  association, not by a distance. Where it ends at the end of a lanelet
  leading into a junction, the line of that way in counts wherever along the
  lane it lies: a junction's entry line (read at the junction's entry, the
  segment's end), or a line across the segment's last lanelet whose element
  that lanelet or the junction's first lanelet holds (the lane's own stop
  line, or the junction's drawn before its start). The junction's first
  lanelet is read with its **twins**: the other junction lanelets leaving
  the same lane that turn the same way (`turn_direction`). A map may draw
  one movement as several near-identical lanelets and tie the light (or
  sign) to one of them only; a vehicle taking any of them stops at that
  line, so a twin's entry line, and a line across the lane whose element a
  twin holds, count too. A junction lanelet turning another way is no twin:
  its light may be another's (an arrow for one turn only). Any other line counts
  lying no more than half the ego's length plus 1 m (`ego_length_m`, below)
  short of the segment's end, and not past it: where the ego stopping at it
  comes to rest.
* **Clear of a red light.** A route found by the search ends no nearer than
  half the ego's length plus 1 m (`ego_length_m`; 3.35 m for the nominal
  4.7 m car) before where a vehicle stops for a traffic light ahead, along it
  or any way on: the route's checks measure the ego's origin, at its box's
  centre; the driver stops its front at the line (`stl_driver`'s stop is the
  line less the rear axle to the front bumper, `ego_front_m`) and may settle
  up to 1 m short of that (`liveness_stop_gap_m`), so the origin comes to rest
  no further short of the line than that. The place it stops at is the
  light's stop line (a junction's entry line at the junction's entry), or, for a light with no stop line, where the lanelet it
  regulates is entered (the end of a lane's lanelet; the entry of the
  junction a junction lanelet is in). A lane segment that would end nearer
  is ended that far short (still at the line, for `traffic_light_stop_line`:
  its lines are read where it ended before),
  so the ego stopping for a red light still reaches the route's `end`; one
  left shorter than its `length.min` is no match. The ego's goal is kept
  clear the same way.

### Junctions

The ego's **entry heading** is its way's heading where it enters (the start of
its first junction lanelet). The junction's **members** are the junction
lanelets reachable from the ego's through the routing graph's `conflicting`
relation (transitively), starting within **60 m** of the centroid of the
ego's way. Each is walked back through junction predecessors (the one that
leads in -- no left or right turn first, then the straightest -- at most 4)
to the first junction lanelet of its **path**, and on through junction
successors (the straightest one, at most 4) to its last: a member is
that path, named by its first lanelet, with the turn of the whole path
(`straight`, or its one non-straight `turn_direction`) -- so a turn drawn as
a lanelet tagged `straight` and then a turning one is one turning path, not
also a straight one; paths are deduplicated by (first lanelet, turn). A
member's **approach** is the angle from the ego's entry heading to its first
lanelet's heading where it enters:

| Angle | Approach |
|-------|----------|
| within +-45 deg | `same`: the ego's own (another way out of its lane, or another lane of its road) |
| -45 to -135 deg (clockwise: it drives towards the ego's right) | `left` |
| +45 to +135 deg | `right` |
| beyond +-135 deg | `opposite` |

`crossing_from_X: yes` needs a member from approach X with a lanelet that
**directly conflicts** with one of the ego's junction lanelets (`X` is never
`same`); `approach_from_X: yes` any member from approach X, conflicting or
not, and `approach_from_X: no` none (#3508). A `paths` entry `{approach: A, turn: T}` needs a member from approach
A whose path turns T, conflicting or not; with `path: K`, at least K of them,
and its `before` / `after` then bound the K-th from the left. Its `before` and `after` bound the
**reach** of the one a crossing pose takes (conflicting first, then the
lowest id): `before` is the road before its first junction lanelet, walked
back through the predecessor that leads in (one that is no left or right
turn, then the straightest: #3400) to the junction before it (or a dead
end); `after` the road after its junction lanelets, walked on through the
straightest successor to the next junction (or a dead end); each walked
no further than **500 m**. A crossing pose at `distance` -D (before the
junction) or T + D (past its junction lanelets, T long) lies D m into that
road. Its `crosses: yes` (`no`) needs that same path's centreline -- the
lanelet before the junction (the one that leads in), its junction lanelets,
the one after (each the straightest), as a crossing pose walks it -- to
cross (not to cross) the ego's way: the centrelines of the ego's junction
lanelets and of the lanelets it enters from and leaves onto. A path from
the ego's own entry lanelet (`same`, another turn) forks off the ego's way:
the lane they share and the stretch they run on together from there are no
crossing, so such a path crosses only where it later meets the ego's way
again (#3179). "From the
opposite, straight" is not always a path that crosses a left turn: on a
junction whose oncoming lanes split, the conflicting oncoming path may be another one, and the straight one stays
clear of the ego's turn. `origin=cross` and a `cross:K:...` anchor on a path
that does not cross the route are refused when the case runs; `crosses: yes`
keeps such matches out of the search (the validator warns where a document
uses them without it). A `crossing` *pose* takes any member
from that approach, of that turn if it names one (conflicting ones first,
then the lowest id), or the `path`-th of them from the left; a match with
fewer such members leaves a pose naming a later one unresolved.

### Sight distances

`sight_left`, `sight_right` and `sight_opposite` are measured against the
map's **static background**: the point cloud map of a content pack built for
Autoware. Such a pack carries its map's Autoware map directory -- the Lanelet2
map, `map_projector_info.yaml`, `pointcloud_map.pcd` -- and lists it in its
`Content/Config/roadgen_asset.json` (the map's `autoware` format, as roadgen's
`carla_pack_assets` writes it); a `map.pack` run reads its Lanelet2 map from
there ([content_packs.md](content_packs.md)). A `map.directory` or a
`map.source` naming that directory inside a pack reads it too: a
`map.source` checkout fetches the pack's `carla-pack.json`,
`roadgen_asset.json` and point cloud only when a search asks for a sight
distance ([maps.md](maps.md)), as a run with `driver.actor_occlusion` does.
Any other map -- a directory not in a pack, a pack without that file -- has
none, and a search asking for a sight distance on it is refused. The model of
what hides a car is mini-carla's
([mini_carla.md](mini_carla.md#static-background)), read once per process when
a search first asks for a sight distance (`route/sight.py`):

* The driver's eye is **1.2 m** above the ground, on the lane the ego enters
  on, **2 m** before the junction entry (the start of its first junction
  lanelet).
* Each member of that approach (see *Junctions* above) is walked back from
  where it enters the junction, along the lane leading in (the straightest
  predecessors), **1 m** at a time, up to **100 m**. An approaching car there
  is seen when the straight line from the eye to one of three points of it --
  **1.3 m** above the ground at its middle and **1.5 m** ahead and behind --
  crosses no occupied voxel (the metre next to either end is not tested).
* A lane's sight distance is how far back along it a car is seen without a
  break: the last step it is seen at before the first it is not (0 m when it
  is not seen even where the lane enters the junction; 100 m when seen all
  the way, or the lane's length when it is shorter, so a lane hidden only at
  100 m measures 99 m);
  the side's is the shortest of its lanes'. A side with no member has none:
  a sight range on it matches nothing.

The measure is the map's own: it differs from map to map. Run the search with
`max_matches` high to see where a map's blind corners are.

`sight_kerb` and `sight_offside` name a side by the traffic and are measured
as `sight_left` and `sight_right`; which is which is the map's **traffic
side** ([Sides named by the traffic](#sides-named-by-the-traffic)). A
segment gives `sight_left` / `sight_right` or `sight_kerb` /
`sight_offside`, not both.

A sight range is **asked for** only when it rules a sight distance out: a
`min` above 0, or a `max` below 100 m, the most a sight distance can be. A
bound holding every sight distance -- `min: 0`, `max: 100` or more -- is
read as left open, so a range of only such bounds is not read (nor shown by
the editor's summary): the side need not have a way in (ask for that with
`approach_from_<side>`) and the map need not have a point cloud map. One no
sight distance can be in -- a `min` above 100 m, or a `max` below 0, a bare
number being both -- is refused, in every case of the grid: the search would
measure every junction and match none. A `min` of exactly 100 m is taken: a
lane seen all the way measures 100 m. A sight range's bounds may be
expressions over the document's parameters, as a length's may (see
*Parameters and the grid*), so one document can pick the junction by its
sight distance in some cases and leave it to the map in others -- the
map's own buildings hiding the corner where a case asks for it, an
obstruction the scenario places (*Blind corners* above, its Spawn cards
`enabled` by the same parameter) in the rest:

```yaml
parameters:
  # 0: the view is clear; 1: the map's buildings hide the corner;
  # 2: a placed wall does (any map).
  - {name: view_blocked, default: 1}
  # The sight distance a driver needs: 40 km/h for 2.0 s.
  - {name: sight_m, default: 22.2}
route:
  segments:
    - {kind: lane, length: {min: 40}}
    - kind: junction
      turn: straight
      crossing_from_left: "yes"
      sight_kerb:
        min: "${sight_m if view_blocked == 0 else 0}"
        max: "${sight_m if view_blocked == 1 else 100}"
    - {kind: lane, length: {max: 30}}
```

Only the cases with `view_blocked` 0 or 1 read the point cloud map; a sweep's
case 2 runs on any map.

The sight distances measured are kept on disk, so a junction is measured once,
not again by the next search, a sweep's other workers or the next run: one
file per Lanelet2 map, point cloud map and measure (both files' contents, the
constants above and mini-carla's version name it, so a changed one starts
another), under `.derived/sight` in the map cache root
([maps.md](maps.md)). `AUTOWARE_CARLA_SCENARIO_SIGHT_CACHE` names another
directory, or `0` keeps none.

### Blind spots during the run

A sight distance is the map's: it picks a junction before the run, against
what never moves. What a parked truck, a bus passing by or a queue of cars
hides changes tick by tick, and is asked during the run by two conditions
(category *Relative*), as a trigger or an assertion:

* **`entity_sight`** (*Entity in sight*): whether `observer` sees the entity
  `target`.
* **`place_sight`** (*Place in sight*): whether `observer` would see something
  standing at a place (`route_pose`, or `lanelet_id`, `s` and `t`), a box of
  `length` x `width` x `height` (a pedestrian's by default: 0.6 x 0.6 x
  1.7 m). For what is not in the scene yet.

With `state: HIDDEN` (the default) the condition holds while the target is in
a blind spot; with `state: VISIBLE`, while some of it is seen. What hides is
in two layers:

* **`DYNAMIC`**: the **bounding box** of every other vehicle, pedestrian and prop
  (`static.prop.*`) in the scene, moving or not, where it stands on that tick,
  in three dimensions: an adult's head is seen over a low car, a child behind
  it is not. The observer and the target hide nothing, and neither does an
  entity still parked under the map.
  A parked car is an actor too, so it is in this layer.
* **`STATIC`**: the map's **static background**, its point cloud map (as for a
  sight distance, above). A CARLA map's own building meshes are never read.

`layer` says which hides, so a scenario of the map's blind spots and one of the
traffic's can be written apart:

| `layer` | What hides | On a map without a point cloud map |
|---|---|---|
| `ALL` (default) | Both, each sight line cut by either | Road users and props only (said once in the log) |
| `DYNAMIC` | Road users and props only, as if there were no buildings | The same |
| `STATIC` | The static background only, as if the road were empty | The run fails, saying so: nothing could ever hide |

To ask that the traffic hides what the map alone does not, put a `DYNAMIC`
`HIDDEN` card and a `STATIC` `VISIBLE` one under an `all`.

The observer looks all round, at any distance, from `eye_height` (1.2 m) above
the bottom of its box, at its middle. It sees the target when the straight line
to any of 18 points of the target's box is not cut: its centre, corners and
side middles seen from above, at half its height and at its top. So a target
half hidden is seen, and two vehicles can hide together what neither hides
alone. Put an `entity_distance` or `distance` condition beside it for a range.
While an entity it names is not in the scene, neither state holds. Its details
in the run's result (`hidden_by`) name what cut a line of sight.

This Spawn card brings a pedestrian in only while the place it steps out from
is hidden from the ego, by a truck passing by, say:

```yaml
- id: pedestrian_enters
  type: spawn
  actor: pedestrian
  trigger:
    type: all
    children:
      - type: distance
        params: {entity: ego, route_pose: "roadside anchor=junction:0:entry ds=-10 side=left", distance: 40.0}
      - type: place_sight
        params: {observer: ego, route_pose: "roadside anchor=junction:0:entry ds=-10 side=left"}
  params:
    route_pose: "roadside anchor=junction:0:entry ds=-10 side=left"
```

Once it is in the scene, `entity_sight` with `state: VISIBLE` holds from when it
comes into the ego's view. These conditions say what is hidden, not what the
ego's driver is told: that is `driver.actor_sensors` and
`driver.actor_occlusion`
([driver_interface.md](driver_interface.md#reporting-only-what-the-sensors-see)).

A scenario that is about a road user the ego could not see can check that it
really was hidden, and say otherwise with an **invalid** condition
(`assertions.invalid`, [Usage](usage.md#why-a-run-was-invalid)). This run is
invalid if the pedestrian was in the ego's sight, the traffic alone
considered, before it stepped out. The check holds only until the crossing
starts, and only while the pedestrian is in the scene:

```yaml
assertions:
  pass: [...]
  fail: [{type: collision, params: {}}]
  invalid:
    - id: seen_before_dart
      type: all
      children:
        - type: entity_sight
          params: {observer: ego, target: pedestrian, state: VISIBLE, layer: DYNAMIC}
        # Until the crossing has started once: sticky keeps it started, and
        # the NOT holds while that has not fired.
        - type: not
          params: {holds_when_pending: true}
          children:
            - type: sticky
              children:
                - type: action_state
                  params: {action: pedestrian_crosses, state: runningState}
```

An invalid run is neither a pass nor a failure: a batch and a gate leave it out
of what they count.

### Junction forms

A junction's **arms** are the roads meeting it. Each path through it -- the
ego's, and each member's -- enters from one, pointing opposite its heading
where it starts, and leaves onto another, pointing along its heading where it
ends. These directions, in order of angle, are grouped: one within **30 deg**
of an arm's (the mean of the directions in it so far) is in that arm, else it
starts a new one. So a one-way road that only leaves the junction is an arm,
though no approach has a way in from it. `form` is then:

| Arms | Form |
|------|------|
| four | `crossroad` |
| three, exactly one pair of them **in line** (less than 30 deg from straight through each other) | `t_junction`: the bar, and the stem off it |
| three, no pair in line, or two pairs (a fork whose two branches both run on within 30 deg of straight from the stem) | `y_junction` |
| any other count | none: only `form: any` matches |

`form` does not say which arm the ego comes from: add the approaches. For
example a right turn from the stem of a T (right-hand traffic) is
`turn: right`, `form: t_junction`, `approach_from_opposite: "no"`, and going
straight along its bar with the stem on the ego's left `turn: straight`,
`form: t_junction`, `approach_from_left: "yes"`.

### Crosswalks

A crosswalk is a lanelet of subtype `crosswalk`. Along the ego's local path --
the last 10 m of the lanelet it enters on, its junction lanelets, the first
10 m of the lanelet it leaves on -- with `u = 0` at the junction entry and `J`
the length of its way through, a crosswalk whose centreline crosses the path
at `u` is on the **entry** leg for `-10 m <= u <= J/2` and on the **exit** leg
for `J/2 < u <= J + 10 m`. For a junction at the end of the route, the lanelet
it leaves on is the straightest successor (and for one at the start, the
predecessor that leads in -- no left or right turn first, then the
straightest -- is the one it enters on).

A crosswalk across a **lane segment** (its `crosswalk`) is one the route's
reference line crosses between the segment's start and end, more than 10 m
from a junction the segment starts or ends at (nearer, it is that junction's
entry or exit leg's). A `crosswalk` vertex with `segment=K` (every segment
counted, as `segment:K:...`) stands on the first such crosswalk of lane
segment `K`, `junction` and `leg` not read, its `kerb` / `opposite` side read
on the route's lanelet where it crosses; `segment:K:crosswalk` is the route s
there.

### Lanes beside

The same-direction lane beside a lane, on one side, is its routing-graph
neighbour (`left`/`adjacentLeft`, `right`/`adjacentRight`). Where the graph
has none -- a map whose lanes each have their own bound linestrings, a small
gap between them -- it is the lane found just beyond the outer bound, probed
as the opposite lane is (below: 1 m past the bound's point nearest the point
abreast, within **4 m** of the probe): the nearest non-junction road lanelet
there whose centreline lies at least 1 m out on that side (not the lane's
own lanelet ahead or behind) nor on another level -- its centreline's height
at the probe more than **1 m** (`STACKED_HEIGHT_TOLERANCE_M`) off the lane's
height abreast of the point, as an elevated road over a street, or the street
under it, is -- if it heads within **30 deg** of the lane and
no road border, kerb (`curbstone`), fence, guard rail or wall parts them (one
as the bound of either facing the other, or crossing the gap between those
bounds). One running the other way there is the opposite road, not a lane
beside. A junction lanelet has only its graph neighbours. The walk outwards
takes the graph neighbour first and this only where there is none, so a road
whose lanes share their bounds counts as it always did. `lanes_left`/
`lanes_right`, the opposite lane, `opposite` poses' `lane`, `roadside`
poses and `lane` and `crossing` poses' `d_lane` all walk out this way, so
`lanes_right: {min: 1}` promises that `d_lane: -1` resolves abreast of the
point the count was taken at (the lanelet's middle) whether or not the graph
relates the lane beside.

### Opposite lanes

The opposite lane abreast of a point is a road lanelet whose heading differs
by at least **150 deg**, beside the outermost same-direction lane on either
side there ([Lanes beside](#lanes-beside)): one sharing that lane's outer bound (one whose own
left or right bound it is), else one within **4 m** beyond it (probed 1 m past
the bound's nearest point) -- either way on that lane's level, within **1 m**
of its height there -- so a road over or under it running the other way is
not its opposite lane, and a one-way deck over a two-way street has none.
The six lanelets nearest the probe on that level are weighed (as they are for
[Lanes beside](#lanes-beside)): lanelets on other levels take no place among
them, so a stack of them nearer the probe does not hide it. Both lanes are followed
along (forwards and backwards through the routing graph, not across a
junction) to the lanelet whose centreline is nearest the point, so it is the
lanelet actually abreast. Both sides are looked at, so a left-hand-traffic map
(opposite road on the right) answers the same way as a right-hand one. For
the search's `opposite_lane`, a lanelet "has" an opposite lane when one is
abreast of its middle.

The gap to it (`opposite_lane_gap`) is measured there too: from the outer
bound of the outermost same-direction lane on the opposite road's side --
the bound's point nearest the point abreast on that lane's centreline -- to
the opposite lanelet. It is 0 where the two share that bound (or the
opposite lanelet reaches over it) and the width of what lies between them
otherwise: a median, or ground the map does not map. A gap is open only
where no barrier lies across it -- a linestring typed `road_border`,
`curbstone`, `fence`, `guard_rail` or `wall` that is either bound facing it
or crosses the line between the two bounds, as a kerbed median island's
border does. A gap a barrier crosses holds no `opposite_lane_gap` range: the
ego's driver (stl_driver) carries the road only across a gap no barrier
crosses, so a segment asking to pull into the opposite lane does not match a
road whose opposite lane lies beyond a kerb. An opposite lane is
found across a gap of up to **5 m** (the 1 m probe and the 4 m it is looked
for within), so a road whose two directions a median parts reads
`opposite_lane: "yes"`; a segment that needs the ego to
pull into the opposite lane -- to pass a parked car -- bounds the gap by
what the driver crosses.

### Sides named by the traffic

A placement's `side` names a side of the lane: `left` or `right` of its
direction of travel, which ties the document to one traffic direction -- a
car parked at the kerb is `side: left` in left-hand traffic and must be
edited to `side: right` to run on a right-hand-traffic map (the CARLA towns).
Two more values name the side by the traffic instead, and the map resolves
them to `left` or `right` where the thing is placed:

* **`kerb`** -- the side of the lane away from its opposite traffic: the
  left in left-hand traffic, the right in right-hand traffic;
* **`opposite`** -- the side towards it: the right in left-hand traffic, the
  left in right-hand traffic.

The side is read lane by lane: `opposite` is the side the opposite road is
on abreast of the point ([Opposite lanes](#opposite-lanes)), `kerb` the
other. On a lane with no opposite road beside it (a one-way road) or on a
junction lanelet, the map's traffic side says. It is read off the bounds
the opposite lanes of the map's two-way roads share, as roadgen reads a
Lanelet2 map's handedness and writes it as its OpenDRIVE roads' `rule`: a
bound that is the left bound of both lanes says right-hand traffic, one that
is the right bound of both says left-hand traffic, and the side more bounds
say is the map's. Where no two lanes share a bound, or as many say each
side, it is the side most of the map's two-way road lanelets (outside
junctions) have their opposite lane on -- asked in id order, until one side
leads by **20** or every lanelet has answered. A map with no two-way road
cannot tell, and refuses the placement. `left` and `right` keep their meaning.

They are taken by a `roadside` route vertex's `side` (`kerb` is beyond the
kerb past the lanes beside the route; `opposite` past the opposite road), a
`crosswalk` vertex's `side` (read on the leg's road lanelet), a
`construction_zone` / `urban_construction_zone` card's `side` (read where
the zone starts, as it is placed), and the sweep's `adjacent` binding's
`side` (read at the pick's middle). Each also takes `offside` for
`opposite` (see the table below); a card's select offers `opposite`, and
shows an `offside` the document holds as it:

```yaml
route_vertices: |
  roadside anchor=start ds=40 side=kerb kerb_distance=1.0
```

places a pedestrian 1 m beyond the kerb on a left- and on a right-hand map
alike.

`side` also signs a lateral offset: a `lane`, `opposite` or `crossing`
route vertex's and an ego stop's positive `offset` (and a vertex's `d_lane`,
and the route's `ego_spawn_d_lane` with its `ego_spawn_side`) go towards it,
read on the lane the pose is placed from, so

```yaml
route_vertices: |
  lane anchor=junction:0:entry ds=-20 offset=1.2 side=kerb
```

is 1.2 m towards the kerb on either map. The default `left` keeps `offset`
and `d_lane` counting to the left.

A **route search** names the same two sides with `offside` for `opposite`
(which is a junction approach there). Its keys and values read by the
map's traffic side, for the whole map once per search -- not at the
junction, whose mouth a turn pocket or a median often leaves without an
opposite lane abreast:

| Name | Right-hand traffic | Left-hand traffic | Taken by |
|------|--------------------|-------------------|----------|
| `kerb` | `right` | `left` | `lanes_kerb`, `crossing_from_kerb`, `approach_from_kerb`, `sight_kerb`; a junction segment's `turn: kerb` (the turn towards the kerb); a path's, a `crossing` vertex's, a `cross:` anchor's and a `traffic_signal` card's approach and turn; `KERB`, a `turn_indicator` card's and condition's `state` (the indicator towards the kerb) |
| `offside` | `left` | `right` | `lanes_offside`, `crossing_from_offside`, `approach_from_offside`, `sight_offside`; `turn: offside` (the turn across opposite traffic); the same approaches and turns; `OFFSIDE`, a `turn_indicator` `state` (the indicator towards opposite traffic); and a placement's `side` above, as another name for `opposite` (read as it) |

```yaml
segments:
  - {kind: lane, length: {min: 40}, lanes_kerb: {max: 0}}
  - {kind: junction, turn: offside, crossing_from_kerb: "yes",
     paths: [{approach: kerb, turn: straight, crosses: "yes"}]}
```

is a turn across opposite traffic from the kerb lane, with traffic from the
kerb side crossing it: a right turn on a left-hand map, a left turn on a
right-hand one. A segment names each left / right pair (`lanes_*`,
`crossing_from_*`, `approach_from_*`, `sight_*`) by direction or by the
traffic, not both: which of `lanes_left` and `lanes_kerb` is which side
depends on the map, so the two together are refused. A map that does not
tell its traffic side refuses a search, a vertex or a card naming either.

A turn indicator is named the same way: a `turn_indicator` condition or card
with `state: KERB` (or `OFFSIDE`) expects or lights the indicator towards the
kerb (towards opposite traffic), read by the loaded map's traffic side each
time the condition is checked or the card runs, so a document that turns
towards the kerb checks the ego's indicator on either map:

```yaml
success:
  - type: turn_indicator
    params: {entity: ego, state: KERB}   # LEFT on a left-hand map, RIGHT on a right-hand one
```

On a map that does not tell its traffic side the condition or the card
raises, naming the state.

## Caps and performance

| Cap | Value |
|-----|-------|
| Lane segment without `length.max` | grown to 300 m (a larger `length.min` needs a `max`) |
| Lanelets per lane segment | 50 |
| Lanelets per junction segment | 4 |
| DFS steps per search | 200 000 (then the matches found so far are returned and a warning is logged) |
| `max_matches` | default 64, at most 1000 |

The search is a depth-first walk from every lanelet that may start the first
segment, in id order. Unshuffled (`seed: null`) it stops once it has
`max_matches` matches, since later starting lanelets sort later; the
matches the ego cannot be placed on are not counted, so it walks on past them
(each is laid on the map and tried once, in the order the list is made). Measured on
the nishishinjuku fixture map (884 road lanelets): a lane / junction / lane
pattern with the default `max_matches: 64` takes about 0.2 s; one that has to
walk the whole map -- `max_matches: 200`, or a five-segment pattern with no
match -- takes about 3.5-4 s. Properties are cached per lanelet. On Odaiba
a lane / junction / lane pattern whose ego spawns a lane over
(`ego_spawn_d_lane: 1`) walks the whole map and tries all its 21-36 matches
in about 0.2 s, as a search for 64 matches did before the skipped ones were
left uncounted.

## Running it

**Expansion.** `scenario-expand` (and the `lanelet_constraint` Hydra sweeper)
read the exported config's `sweep.route` -- the document's route search as it
was when the package was exported, not the document's as it is at run time --
and emit, per match:

```text
ego.spawn_lanelet_id=101 ego.spawn_s=45.0
ego.goal_lanelet_id=301 ego.goal_s=38.0                 # with ego_goal
scenario.route.index=0
scenario.route.lanelet_ids=[101,102,602,301]
scenario.route.start_s=40.0 scenario.route.end_s=40.0
scenario.route.segment_kinds=[lane,junction,lane]
scenario.route.segment_ends=[60.0,78.5,118.5]           # route s where each segment ends
scenario.route.segment_lanelet_counts=[2,1,1]
scenario.route.junction_turns=[left]
scenario.route.case_count=4                             # cases on this map, for the gate
```

A match the ego cannot be placed on (spawn past the end, goal not ahead of the
spawn) is skipped and logged. So is a match that holds a value `sweep.exclude`
names: on the spawn or goal lanelet, or on any lanelet of
`scenario.route.lanelet_ids` (a list key is excluded when any one of its
elements is named). Neither is counted in `scenario.route.case_count`. The
export writes the map's exclusion list for those three keys, so a logical
scenario does not spawn on, drive through or end on a lanelet CARLA does not
draw:

```yaml
sweep:
  route: {...}
  exclude:
    ego.spawn_lanelet_id: ${map.no_3d_model_lanelet_ids}
    ego.goal_lanelet_id: ${map.no_3d_model_lanelet_ids}
    scenario.route.lanelet_ids: ${map.no_3d_model_lanelet_ids}
```

The export also writes the same list as `scenario.route_exclude`, for a run
that is not expanded (below), which cannot read `sweep.exclude`:

```yaml
scenario:
  route_exclude: ${map.no_3d_model_lanelet_ids}
```

A document's own exclusion list on a built-in map group is written in place
of the reference here too. A package exported before this key existed has no
`scenario.route_exclude`: its unexpanded runs exclude nothing until it is
re-exported.

A route search places the ego itself and derives nothing from a pick, so
`sweep.bindings` beside `sweep.route` is refused, as `sweep.constraints` is.
The exported Hydra config declares every `scenario.route.*` key, empty, so
struct mode accepts them.
So after changing the route search of an exported package's document,
re-export the package: until then an expansion still enumerates the old
pattern's matches, while an unexpanded run (below) searches with the new one.

**A run.** `DeclarativeScenario` takes the match it was given; with none (an
unexpanded run: a plain `scenario scenario=<id>`, the editor's preview) it
searches the loaded map, drops the matches an expansion skips -- those the
ego cannot be placed on, and those whose spawn lanelet, goal lanelet or any
route lanelet `scenario.route_exclude` names (#3835) -- and takes
`match_index` of the matches left, so that it runs the route of the
expansion's route case `match_index` (with a grid, the case of the first
combination). The run knows only the map's list (`scenario.route_exclude`):
`sweep.exclude` entries written by hand, `sweep.relations`, a case-tag filter
and `sweep.distinct` can drop cases after the route is expanded, and then
`match_index` N need not be the expansion's case N. It refuses to run when
every match is dropped, or fewer are left than `match_index` asks for, saying
how many the search found. It spawns
the ego `ego_spawn_s` along the match and sends it to the end (the config's
`ego.spawn_lanelet_id`, the document's `0` for an ego the route places, is
then not checked against the map's lanelets before the run, as an expanded
case's spawn on its match is). Either way the match
becomes the scenario's route (`autoware_carla_scenario.route.set_scenario_route`),
and the ego is sent along it:

* the route's lanelets between the ego's spawn and goal lanelets become its
  waypoints (unless waypoints were configured), which the ego's
  `RoutingAction` hands it with the goal: an **Autoware** ego plans the
  matched route rather than the shortest one, and an ego the
  **TrafficManager** drives is handed the whole route as one path, a point
  every 5 m along the lanelets' centrelines (`BackendDriven.route_to`, which
  the TrafficManager follows through `set_path`), so it chooses no junction
  of its own;
* with no goal (`ego_goal: false`) nothing is handed over, and an ego the
  TrafficManager drives gets a `TurnAction` per junction segment ahead of its
  spawn instead, in the junction's actual `turn_direction`, triggered when it
  is 100 m short of the junction (or past the previous one, or at its spawn).
  A turn is taken at the *next* junction, so a junction the ego spawns past
  or in (`ego_spawn_s`, or the route s of an expanded case's spawn pose, at
  or past the junction's entry) gets none: the TrafficManager is already on
  its way through the one it spawns in, and the next junction's turn is
  armed once it is out of it.

## Passing as a whole: the gate

Each match runs as a concrete scenario and passes or fails on its own. A
`gate:` block in the document says when the logical scenario passes over all
its runs -- a minimum number of runs, success rate, case and cover coverage,
and how consistently the ego drives the pattern. Each run records what the
gate needs (`{stem}_gate.json`) and `scenario-gate` judges it afterwards: see
[Gates for Logical Scenarios](gate.md).

## Python API

```python
from autoware_carla_scenario import (
    RouteLanePose, RouteOppositePose, RouteCrossingPose, RouteCrosswalkPose,
    RouteRoadsidePose, RouteProgressCondition, RoutingAction, RoutingMode,
)
from autoware_carla_scenario.route import (
    parse_route_search, RouteMatch, set_scenario_route, scenario_route,
)
from autoware_carla_scenario.route.search import find_route_matches
from autoware_carla_scenario.route.frame import RouteFrame, ego_placement
from autoware_carla_scenario.route.positions import resolve_route_pose

spec = parse_route_search({"segments": [...]})
matches = find_route_matches(spec, lanelet_map, routing_graph)
set_scenario_route(matches[0])          # laid on the loaded map when first used
```

Every name imported from the top-level package is annotated, so a
hand-written scenario using them is checked by the [static check](typecheck.md).

## Limits

* One route per scenario, the ego's. Route poses are always measured on it.
  The route is process-wide; the runner clears it before every scenario's
  setup, and a scenario with a route search sets it there.
* Lane properties hold on *every* lanelet of a segment; a road whose lane count
  changes mid-way needs two lane segments (whose boundary is then a lanelet
  boundary).
* `shape` is the net heading change; it does not see an S-bend.
* Junction membership relies on the map's lanelets overlapping (`conflicting`);
  a junction whose crossing lanelets never overlap the ego's has no members.
* A crosswalk is recognised only as a lanelet of subtype `crosswalk` crossing
  the ego's local path.
* Without a time reference a `FOLLOW` entity drives every segment at
  `speed_ms`, ramped to it at `acceleration_mps2` and retimed by Change Path
  Speed cards ([above](#braking-and-accelerating-targets)); recorded speed
  changes between vertices are expressed by waypoint conditions only.
* A Spawn card does not take the entity out again: a `despawn` card does
  (triggered on its Set Goal card completing, say).
