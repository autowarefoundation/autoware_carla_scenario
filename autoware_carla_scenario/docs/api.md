# API Reference

This page lists the public surface of `autoware_carla_scenario`. All
symbols exported via the top-level package (`autoware_carla_scenario`)
are stable; symbols only reachable through deeper subpackages should be
considered internal unless explicitly noted.

## Top-level package

```python
from autoware_carla_scenario import (
    BaseScenario, EgoConfig, ScenarioQueue, ScenarioRunner,
    CarlaServerManager, CarlaScenarioFixture,
    # Conditions, actions, kinematics, coordinate poses ...
)
```

The full list of re-exports is defined in `autoware_carla_scenario.__all__`
and includes the conditions, actions, kinematics, coordinate, entity,
and sensor types described below.

## Scenario orchestration

| Symbol | Module | Purpose |
|--------|--------|---------|
| `BaseScenario` | `scenario_base` | Abstract base for user scenarios. Subclasses implement `setup()` and `is_done()`. |
| `EgoConfig` | `entity.ego` (re-exported by `scenario_base`) | `VehicleEntityConfig` subclass that fixes `role_name` to `EGO_ROLE_NAME` and carries both ends of the run: the spawn and the ego's `goal_pose`. `None` means "not named yet" — a scenario may derive the goal in `setup()`, and one that ends setup with none is refused. |
| `ScenarioRunner` | `scenario_runner` | Executes a single `BaseScenario` against a CARLA world (sync mode tick loop, recording, cleanup). |
| `ScenarioQueue` | `scenario_queue` | Context manager that owns a `CarlaServerManager` and runs registered scenarios sequentially with cooldown / retry. |
| `CarlaServerManager` | `server` | Starts, reuses, and stops the CARLA UE5 process. Reads `CARLA_EXECUTABLE`, else launches the CARLA `scenario-setup` installed. A server it launched is stopped when the launching process dies, even by SIGKILL; one it reused never is. |
| `CarlaScenarioFixture` | `pytest_fixtures` | Helper that registers a scenario into a queue at import time and exposes a session-scoped pytest fixture for its `ScenarioResult`. |
| `EGO_ROLE_NAME` | `constants` | Reserved CARLA `role_name` used for the ego actor. |
| `EntityRole` | `entity_role` | Validated `role_name` wrapper for CARLA actors. Factories: `EntityRole.ego()`, `EntityRole.npc(n)`. |

`CameraRecorder` (the video renderer) was removed in 15.0.0 with the video
itself: a run's trajectory log is what a run is seen from
([Seeing a run](usage.md#seeing-a-run)).

## Coverage (`autoware_carla_scenario.coverage`)

See [Coverage](coverage.md).

| Symbol | Purpose |
|--------|---------|
| `BaseScenario.register_cover(name, expression, *, unit, range, every, buckets, values, ignore, event, text, target, cover_by, min_stay)` | Declare a cover item, after `cover()` in OpenSCENARIO DSL. |
| `BaseScenario.register_cross(name, items, *, text, target, cover_by, min_stay)` | Cross coverage of cover items sampled on the same event. |
| `SamplingEvent` | When an item is sampled: `START`, `END` (default) or `TICK`. Re-exported from the top-level package. |
| `CoverItem`, `CrossItem` | The item definitions `register_cover()` / `register_cross()` build. |
| `autoware_carla_scenario.metrics`: `BUILT_IN_METRICS`, `Metric`, `read_metric(key, world)`, `COLLISION_ANY`, `COLLISION_AT_FAULT`, `OFFROAD`, `WRONG_LANE`, `MIN_DISTANCE_TO_OBSTACLE_M`, `CRIME_TTC_S`, `REACH_DRIVABLE_AREA_M2`, ... | How the ego drove: AlpaSim's metrics, and CriMe's and CommonRoad-Reach's. An outcome, which no ODD maps onto. See [Metrics](metrics.md). |
| `autoware_carla_scenario.commonroad`: `configure_commonroad_metrics(**changes)`, `CommonRoadSettings`, `CommonRoadWorkerError`, `commonroad_map(opendrive)` | The workers the CommonRoad metrics are computed by, and the world's map as CommonRoad. See [Metrics](metrics.md#commonroad-metrics). |
| `autoware_carla_scenario.metric_batch`: `FrameRecorder`, `evaluate_metrics(frames, carla_map, keys)`, `ReplayWorld` | The frames a run records for its metric conditions, and the metrics computed over them once it is over. See [Metrics](metrics.md#how-metrics-are-computed). |
| `BaseScenario.register_measure(key, read, *, unit, text)`, `.measure(key, world)`, `.measures` | A scenario's measures: what it sets up, under fixed keys (`autoware_carla_scenario.measures`: `VEHICLE_AHEAD_GAP_M`, `VEHICLE_AHEAD_RELATIVE_SPEED_KPH`, `CROSSING_PEDESTRIAN_GAP_M`, `CROSSING_PEDESTRIAN_SPEED_MS`). Replace a built-in one or add one of its own. See [Scenario measures](odd.md#scenario-measures). |
| `CoverageCollector` | Samples items on their events during a run; written as `{Scenario}_coverage.json`. |
| `merge_coverage(documents)`, `CoverageReport` | Merge coverage files and grade them. |
| `coverage.cod.export_cod(doc, out_dir, stem)` | Write a run's ODD samples as an ASAM OpenODD COD table, manifest and taxonomy (`scenario-coverage --export-cod`). |

## ODD (`autoware_carla_scenario.odd`)

See [ODD](odd.md).

| Symbol | Purpose |
|--------|---------|
| `OddAttribute(name, probe, *, unit, range, every, buckets, values, text, target, cover_by, min_stay)` | A measured taxonomy concept. Conditions: `is_in`, `equals`, `between`, `at_least`, `at_most`, `greater_than`, `less_than`, `is_unknown`. |
| `OddModule(name, *, include_and, include_or, exclude_and, exclude_or, labels, active, text, situation, target, cover_by, min_stay, metadata)` | A named rule; with `situation=True`, also covered as a situation. `OddDefinition.situations()` lists those. |
| `OddDefinition(name, attributes, modules, *, roots, text)` | The ODD: judges values with OpenODD's semantics (roots, labels, inactive modules, missing values), and marks buckets outside it. |
| `all_of`, `any_of`, `module_holds` | Group conditions; refer to another module or label. |
| `default_odd()` | The built-in ODD: openodd's bundled `default` (the scenery, conditions and traffic the framework measures, no modules), measured in CARLA. |
| `register_odd(name, builder)`, `resolve_odd(spec)` | Name an ODD; turn a name, `.yaml` path or `module:function` into one. Packages register through the `autoware_carla_scenario.odds` entry point group (a function calling `register_odd`). |
| `load_odd_file(path)`, `load_odd_binding(path)`, `load_openodd(*sources, bindings, name, text, situations)` | Read ASAM OpenODD 1.0 YAML (`IMPORT`, `TAXONOMY`, `MODULES`, `ODD`), with a binding file naming the probes. |
| `GitSource(url, rev, path)`, `GitSourceError` | An OpenODD file in a git repository at a revision, for `load_openodd()` or a binding file's `openodd` list. |
| `ego_speed_kph`, `speed_limit_kph`, `lanelet_location`, `lanelet_subtype`, `lanelet_speed_limit_kph`, `road_type`, `drivable_area_type`, `in_junction`, `junction_type`, `lane_count`, `rainfall_rate_mm_h`, `fog_visibility_range_m`, `wind_speed_kmh`, `cloud_cover`, `road_surface_condition`, `visibility`, `time_of_day`, `illumination`, `rain`, `fog`, `tire_friction`, `road_wetness`, `wind`, `cloudiness`, `traffic_density`, `nearby_vehicle_count`, `pedestrian_nearby` | Built-in probes. A binding file can also name the generated traffic probes `vehicle_<field>_mean`/`_std`, `pedestrian_<field>_mean`/`_std` and `bicycle_<field>_mean`/`_std` (`odd.traffic_probes`); `odd.backend.BUILT_IN_PROBES` maps every name to its probe and unit. See [Built-in probes](odd.md#built-in-probes). |
| `lanelet_in_junction(lanelet, routing_graph=None)`, `lanelet_road_type(lanelet)`, `lanelet_speed_limit(lanelet)` | What the Lanelet2 probes read off one lanelet: its junction, road type (`subtype`) and speed limit (km/h). The junction is `lanelet_junction.is_junction_lanelet(lanelet, routing_graph)` (a `turn_direction` tag on a lanelet that is no approach lane -- a turn pocket beside an untagged lane, or a flare leading only into approach lanes -- in *routing_graph*, by default the loaded map's: [Turn pockets](odd.md#turn-pockets); `is_approach_lanelet` asks the other half), which the sweeper's `is_junction` asks too. |
| `scenario_measure(key)`, `ScenarioMeasure` | The probe mapping an attribute onto the running scenario's measure *key* (`measure:` in a binding file). See [Scenario measures](odd.md#scenario-measures). |
| `typecheck.typecheck_odd(builder)` | Type-check a Python ODD with ty. |
| `plan_route_coverage(odd, scenario_or_route, *, lanelet_map, routing_graph, name)` | Check a planned route against the ODD on the Lanelet2 map: the verdict per lanelet (inside, outside, undecided) and the expected metres per bucket. Takes a scenario, a `PlannedRoute(start, goal, via, name)` or lanelet ids (whole numbers: a bool or `460.9` is a `TypeError`). Raises `RouteError` when the route cannot be planned. See [Checking a planned route](odd.md#checking-a-planned-route). |
| `combine_route_coverage(odd, routes)` | The expected coverage of several routes, and the buckets no route reaches. |
| `plan_route(route, lanelet_map, routing_graph)` | The lanelets of a `PlannedRoute`, with the metres driven on each. |
| `UNDECIDED`, `Undecided` | What a probe's `on_lanelet` returns for a value only the run can tell, and its class (for an annotation). |
| `OddSampler(odd, knobs, *, controls, seed, strategy, coverage, max_tries, weights)` | Draws concrete cases inside the ODD: `.sample(count)` gives `OddSample(index, overrides, buckets, values, situation)`. `strategy="coverage"` draws the least covered buckets and the uncovered situations first; `weights={module: share}` (`strategy="weighted"`) puts that share of the cases in each module. See [Sampling scenarios from the ODD](odd.md#sampling-scenarios-from-the-odd). |
| `OddCase`, `ParameterSpace` | A case drawn from the ODD and the space it was drawn in (`tuple[OddSample, ParameterSpace]`): what a run records. |
| `OddKnob(key, values, scale, offset, integer, range, limits, quantity)`, `knobs_from_mapping(raw)`, `DEFAULT_KNOBS` | A control: the config key that sets a measure (or, as a sweep knob, an attribute), and what it can stage. Scenarios declare theirs under `controls` in their config, by measure key. |

## Conditions (`autoware_carla_scenario.conditions`)

All conditions inherit from `BaseCondition` and return a
`ScenarioResult` from `check(world, elapsed)` once triggered (or
`None` when not yet triggered). At the end of a run the runner calls
`close()` on every pass and fail condition, every condition a cover item is
sampled on (`register_cover(..., event=condition)`) and every action's trigger: a
condition that holds something in the simulator -- `CollisionCondition`'s
listening sensor -- stops and destroys it there, through its own handle.
`close()` does nothing by default, and composite conditions close their
children. What a run left in a condition (a latched result, a collision
seen) stays readable after `close()`; before every run the runner calls
`reset()` on the conditions and actions the scenario's `__init__`
registered, which are the same objects on a retry or a second `run_all()`,
so each starts the run as it was built. A condition or action that keeps
state between ticks clears it in `reset()` (calling `super().reset()`),
and composite conditions reset their children. Once the ego has spawned
and just before the vehicles' brakes come off -- three ticks at 20 Hz
before the first check: the brake-release ticks (two) and the tick loop's
first -- the runner calls `prepare(world)` on every pass and fail
condition: `CollisionCondition` attaches its sensor there, so nothing from
the moment the vehicles can move goes unheard. `prepare()` does nothing by
default, composite conditions prepare their children, and `reset()` and
`close()` undo it for the next run to prepare again. A condition that is
only an action's trigger or a cover item's event is not prepared: a
`CollisionCondition` there attaches its sensor on its first check.

| Symbol | Description |
|--------|-------------|
| `BaseCondition` | Abstract base class. Subclasses override `check()` (`_check()` is the hook of `CompositionCondition` only). |
| `ScenarioResult` | Pass / fail outcome with message, elapsed time, and per-condition statuses. |
| `ConditionStatus` | Per-condition leaf record used for reporting. |
| `AlwaysTrueCondition` | Default trigger for actions. |
| `AndCondition`, `OrCondition`, `NotCondition` | Logical combinators. `AndCondition` and `OrCondition` check every child on every tick, so a stateful child (`PersistentCondition`, `StickyCondition`) stays current wherever it sits; an AND of `StickyCondition`s therefore says each state was visited, in any order. An AND fires only once every child has fired: a pending child holds back a failing one, so an AND holding a timeout or a collision fails the run only once its other children have fired, at that tick (every composite's result carries the tick it fires on, its child's message kept). `NotCondition(condition, holds_when_pending=True)` is the logical NOT -- it holds while the child has not fired -- where the default flips a fired child's verdict; with `OrCondition` over `EntityLanePositionCondition`s it says "on none of these lanelets" ([cut-in](scenarios/cut_in.md#staying-on-the-lanes-ahead)). |
| `StickyCondition`, `PersistentCondition` | Latch / persist a child condition's truth value. |
| `TimeoutCondition`, `ElapsedTimeCondition` | Time-based triggers. |
| `ActionStateCondition(action_id, state, actions, *, label)` | Holds while the action `action_id` (looked up in `actions`, a mapping of id to action, on every check, so it may name an action built later) is in `state`, an `ActionState` or its OpenSCENARIO name (`"completeState"`, ...) -- OpenSCENARIO's `StoryboardElementStateCondition` for an action. The two transition states hold for one tick each. |
| `LaneChangeSettledCondition(entity_name, *, label)` | Holds once the vehicle `entity_name` reports the lane change it was sent on settled (centred on its new lane, for a TrafficManager-driven vehicle); the end of a `LaneChangeAction`'s run. A change that never happens never settles. |
| `MetricCondition(metric, rule, value, tolerance, *, max_ng_seconds, label, reference)` | A fail condition judged once the run is over: the run fails when a built-in metric -- how the ego drove -- met the rule for more than `max_ng_seconds` in all. Composes with no other condition. A route metric reads the ego against `reference`, a `ReferenceRoute` (CARLA world points) or a `MapRoute` (`map`-frame points or lanelets). See [Metrics](metrics.md#judging-a-run-on-a-metric) and [Route](metrics.md#route). |
| `EntityDistanceCondition`, `TimeToCollisionCondition` | Relative conditions between two entities: separation, and time to collision along the line joining them. An entity parked under the map (spawned hidden, not yet brought in) is absent as either entity, so these -- and `TimeHeadwayCondition`, `RelativeSpeedCondition` and the reference of an entity-frame `SpeedCondition` -- do not hold for it whichever way round the two are named; for "the ego is near where a hidden entity will appear", use `EntityPositionDistanceCondition` on that place. The velocity-reading ones (`TimeToCollisionCondition`, `TimeHeadwayCondition`, `RelativeSpeedCondition`, `SpeedCondition`, `AccelerationCondition`) measure a walker they did not read for more than one and a half ticks (absent, hidden, or a guard not holding) afresh when it is read again, not across the gap (#4359). |
| `CollisionCondition(min_impulse=0.0, target=None, target_type=CollisionTargetType.ANY, *, label, min_relative_speed_kmh=0.0)` | Fails once the ego collides, through a `sensor.other.collision` sensor attached to it in `prepare()`, which the runner calls just before it releases the vehicles' brakes (a contact on the brake-release ticks or the first loop tick is heard; one checked outside the runner, never prepared, attaches it on its first check), with an impulse of at least `min_impulse` N·s (non-negative and finite). By default any collision counts, map geometry (a wall, a kerb: no actor) included; `target` (an entity's `role_name`) or `target_type` narrows it to that entity or that class of object, and a targeted one ignores a collision with something that is not an actor. Give `target` or a `target_type` other than `ANY`, not both. The collision it latches is measured -- the ego's speed, the other's, their relative speed along the ego's axis and the magnitude of their relative velocity, the face of the ego hit and where on it, Euro NCAP's impact measurements -- into its details; `min_relative_speed_kmh` ignores an impact whose relative velocity's magnitude is below that (non-negative and finite): never smaller than the longitudinal relative speed, so a side impact is judged by its full speed (a car standing still hit on its side at 50 km/h counts). See [Metrics](metrics.md#impact). |
| `CollisionTargetType` | The class of object a `CollisionCondition` must hit (OpenSCENARIO's `ByObjectType`), matched by blueprint id prefix: `ANY` (no restriction, the default), `VEHICLE` (`vehicle.`), `PEDESTRIAN` (`walker.`), `STATIC` (`static.`: street furniture, barriers, props), and `BICYCLE`: a vehicle whose blueprint's `base_type` is `bicycle` (a bicycle is a `VEHICLE` too). |
| `EntityExistenceCondition` | Safety check. |
| `EntityFilter(names=(), kind=RoadUserKind.ANY, reference="Ego", min_distance_m=None, max_distance_m=None, min_ahead_m=None, max_ahead_m=None, min_left_m=None, max_left_m=None, lanelet_ids=(), include_reference=False)` | Which road users a condition looks at, when it is about *some* of them rather than one named entity. `names` are role-name patterns (`*` any run of characters, `?` any one; a plain string is one pattern, and an empty one is refused), so the TrafficManager's (`background*`) and SUMO's (`sumo:*`) background vehicles can be picked out as well as a scenario's own; a pattern matches a road user by its canonical role name or by the one it was spawned under, so the ego is taken by `Ego` and, spawned as `hero` or `ego`, by that name too; `kind` is vehicles, pedestrians or both (a `RoadUserKind`, or a member's name in any case; anything else is refused with a `ValueError` naming `EntityFilter: kind`); the distance between their origins (in 3D), and the offset ahead (negative: behind) and to the left (negative: to the right) in `reference`'s frame on the ground plane, bound it relative to that entity; `lanelet_ids` (whole numbers; a bare id is the one lanelet) require it on one of them. Every bound is optional. `select(world)` answers which match now, as `SelectedEntity(name, actor_id, distance, ahead, left)`. The reference itself, actors without a role name and actors parked under the map are never taken (the reference is, with `include_reference`); a filter with a relative bound takes nothing while its reference is not in the scene: not spawned, gone, or parked under the map, which counts as absent here as for every condition that reads a second entity; `try_select(world)` answers `None` then instead of an empty list, so a count can tell "no reference" from "nothing matched". Without a reference, a filter with no relative bound still takes its road users, with `nan` distance and offsets. |
| `EntityCountCondition(entities, rule=GREATER_THAN_OR_EQUAL, count=1, *, label)` | Holds while the number of road users `entities` (an `EntityFilter`) takes compares to `count` (a whole number, not negative: `2.0` reads as 2; a boolean, a fraction or NaN is refused): "a vehicle within 30 m ahead of the ego" (`EntityFilter(kind=RoadUserKind.VEHICLE, min_ahead_m=0, max_ahead_m=30)`), "no pedestrian on the crosswalk" (`EQUAL_TO` 0). With a relative bound it is pending while the filter's reference is not in the scene (not spawned, gone, parked under the map, or misspelled), whatever the rule: "no vehicle within 10 m of `ped`" does not hold while `ped` is hidden (a `NotCondition` with `holds_when_pending=True` around it, which reads pending as holding, still holds then). Its message names the ones it took. The `entity_count` card, whose filter fields every filtered condition shares. |
| `AdversityActiveCondition(entities=None, kinds=None, include_responses=False, *, label)` | Holds while a road user that `entities` (an `EntityFilter`; `None`: every one) takes is carrying out an adversity of one of `kinds` (`AdversityKind`s; `None` or empty: any). It counts a named NPC's own adversarial action and a background vehicle that NADE sampled. It holds from when the road user starts driving the adversity's path until it is handed back to traffic, so put it under a `StickyCondition` to mean "it happened". A NADE victim's response counts only with `include_responses`. Imported from the top level or `conditions.adversity_active`, because it pulls in the Lanelet2 layer. See [Adversarial Actions and NADE](adversity.md#whether-an-adversity-is-under-way). |
| `OffRoadFractionCondition(fraction, entity_name=None, *, label)` | Fails once at least `fraction` (in `(0, 1]`) of the sample points of a 5 x 3 grid over an entity's (default: the ego's) bounding box -- edges and corners included, not an area -- are on no driving lane. The pass/fail counterpart of the `offroad` metric, with a tolerance. See [Metrics](metrics.md#off-the-road-as-a-fail-condition). |
| `EntityAreaDistanceCondition(entity_name, area, value, rule=LESS_THAN, tolerance=1e-6, *, label, levels="measure", side=None)` | The distance from an entity's body (its bounding box, not its origin) to the nearest outline of an area of the map, `0` once the body touches or is over it, compared with `rule` and `value`. To an area of lines (`AreaGround.LINESTRING`: the road borders, say) nothing is inside: the distance is to the nearest segment, `0` only once the body touches or crosses one. `side` (`"left"` or `"right"` of the body as it heads; `None`, the default, for all of the area) measures from that long side of the body (front left to rear left corner, or front right to rear right) to the segments on that side, as Autoware control_evaluator's `left_uncrossable_boundary_distance` / `right_uncrossable_boundary_distance` do: each segment (an outline's edges too) is measured to both long sides, one touching a side is `0` from it, and one touching neither counts only for the nearer side (the right, if as near to both) -- so a segment through the front face alone is `0` from neither, and no outline is "over" the body. Meant for lines; with none of the area on that side nothing is measured and it does not hold. The body is the actor's bounding box, standing in for the footprint Autoware takes from its vehicle_info; Autoware measures in plan, as `levels="plan"` does. The `side` property and the details' `side` say which. Whether or not it fires, it keeps the closest the entity came: `closest_m` and `closest_at_s`, and its details (`closest_m`, `closest_at_s`, `closest` naming the nearest element -- `lanelet 587`, `raised 0.060 m on road 80` -- and `closest_lanelet`, `closest_polygon` or `closest_linestring` with its id) carry them into the run's result, so a run that never came within `value` still says how near it got. `reset()` forgets them. The area is resolved on the run's Lanelet2 map when the condition is built (`MapManager` initialised, as in `setup()`); an area no map could hold (picked lanelets for a ground of polygons) is refused there, while one this map cannot hold (a picked lanelet it lacks or of another ground, a ground it has none of) is said once as a warning, and the condition then never holds, its details carrying the `problem` -- the scenario editor's places panel outlines the area and says so before the run. Where roads are stacked it is level-aware (#2314), as `min_distance_to_obstacle_m` and `PlaceClearCondition` are: every outline point has its height in CARLA's frame (a lanelet's or polygon's `z` less `MapManager.z_offset`; an OpenCRG region's, the road's elevation plus the grid's value times its `<CRG>`'s `zScale`), the area's height is interpolated where the distance is read (the nearest point of the outline, or under the middle of the body when it is over the area), and the area there is on another level when it is clear of the body's box by more than a metre (`utils.clearance.level_gap`) and further up or down than a 10 % grade climbs between the middle of the body and that point (`on_another_level`). `levels` says how such an area counts: `"measure"` (the default) as `hypot(plan, height gap)` -- a crosswalk 6 m under the ego on a bridge is some 6 m away, not `0`, while on a map without stacked roads the distance is the plan's; `"ignore"` leaves it out (with all of the area on another level, nothing is measured and the condition does not hold); `"plan"` measures in plan, as before #2314. The `levels` property says which. The `area_distance` card (*Distance to an area*). |
| `MapArea(ground=AreaGround.CROSSWALK, lanelet_ids=(), attributes=(), relief_m=0.01)`, `AreaGround` | Ground on the Lanelet2 map chosen by what it is. `ground` (an `AreaGround`, or a member's name in any case; anything else is refused with a `ValueError` naming `MapArea: ground`) picks the elements: lanelets by subtype (`CROSSWALK`, `WALKWAY`, `ROAD_SHOULDER`, `ROAD`), the lanes through a junction (`JUNCTION`: the junction lanelets, tagged `turn_direction` and no turn pocket: [Turn pockets](odd.md#turn-pockets)), any lanelet (`LANELET`), polygons of the map's polygon layer by type (`INTERSECTION_AREA`, `DETECTION_AREA`, `NO_STOPPING_AREA`, `NO_PARKING_AREA`, `PARKING_LOT`, or any: `POLYGON`), linestrings of the map's linestring layer (`LINESTRING`, narrowed by attributes: `("type", "road_border")`; open lines, the last point not joined to the first, with no ground inside -- `AreaShape.closed` is `False` for them; no picked lanelets), or the parts of the roads' surface standing at least `relief_m` (1 cm) above their design (`SURFACE_RAISED`: a speed hump, a frost heave), below it (`SURFACE_GROOVED`: ruts, a pothole) or either (`SURFACE_RELIEF`). The surface grounds are read from the ASAM OpenCRG grids the OpenDRIVE map's roads refer to (`<surface><CRG purpose="elevation">` in `attached` or `attached0` mode, ASCII `LRFI`/`LDFI`, as roadgen's `export_opendrive(crg=True)` writes them) by `maps.opencrg.relief_regions`, each only between its `sStart` and `sEnd` (the road's length where `sEnd` is not given) and on the road -- a region across the window's edge is clipped at it -- and its values times its `zScale` (`zOffset` is not read), and placed in CARLA's world through each road's reference line: never through the Lanelet2 map. A grid that cannot be read is said and passed over, as is a `<CRG>` whose `sStart`, `sEnd`, `sOffset`, `tOffset`, `zScale` or road `length`, or whose grid's extent (`REFERENCE_LINE_START_U`, `_INCREMENT`, `LONG_SECTION_V_RIGHT`, `_INCREMENT`, the `U:` channel's start and increment), is not a finite number (text, `nan`, `inf`, `1e400`), or whose regions would not be finite (a `zScale` so large the heights overflow) (#4096); a grid value that is not a finite number is no data (OpenCRG writes NaN there) and counts as the design. A region is outlined along each cross section from its first cell to its last. They take no picked lanelets and no attributes. `lanelet_ids` (whole numbers; a bare id is the one lanelet) narrows a ground of lanelets to those picked (each must be of the ground: a road picked for a crosswalk is an error, as is one the map lacks); `attributes` are `(key, value)` tags every element must have (`("turn_direction", "left")`; an empty value asks only for the key). `describe()` says it in words. `conditions.map_area.area_shapes(lanelet_map, area)` reads its outlines off any Lanelet2 map, with the height of each point (`AreaShape.heights`, the map's own `z`): the run's, and the scenario editor's preview; an OpenCRG region's `ReliefRegion.relief` is the grid's value, times `zScale`, at each point of its outline. |
| `PlaceClearCondition(position, length, width, margin=0.3, *, label)` | Passes while no vehicle's or walker's bounding box comes within `margin` of a `length` x `width` rectangle at `position` (a `Lanelet2Pose`, facing along the lane turned by its `heading`; or any position a trajectory vertex takes -- a route pose is placed on the scenario's route when the place is first looked at). A place written against an entity -- a `RelativeLanePose` against its `entity_ref`, a route pose without an `anchor` against the ego -- moves with it and is placed afresh every tick, facing along the lane it is placed on where it has no `yaw`; while that entity is absent or parked under the map the condition does not hold. Any other place without a `yaw` faces the way a `SpawnAction` there does: along the lane it is on, else along the route (a `RouteRoadsidePose`) or across the crosswalk (a `RouteCrosswalkPose`), not East. `EntityPositionDistanceCondition` places such a position the same way. Actors parked under the map do not count; one put there on this tick does, and neither does one on another level of road (a bridge over the place, or an underpass beneath it). While the world cannot be read (a simulator time-out) the place is not taken as clear: the condition does not hold, said once as a warning. The `place_clear` card; typically guards where an entity appears. |
| `RelativeClearanceCondition(entity_name, targets, forward=None, backward=None, free_space=False, *, label)` | Passes while none of `targets` (role names; a string of them separated by spaces or commas) is within `forward` m ahead of the entity or `backward` m behind it, along the road (`lane_offset`: the shortest chain of roads that joins the two, signed the way the entity faces, in any lane of them); `None` is all the way. `free_space` measures between the bounding boxes: each box's extent along the way the entity faces comes off (a half length, or a half width for one square across). The entity itself among `targets` is passed over; with nothing else, the condition always holds. A target no chain of roads reaches, and one not in the scene (not spawned yet, parked under the map), is clear; while the entity itself is not in the scene the condition does not hold. OpenSCENARIO's `RelativeClearanceCondition` over all lanes. The `relative_clearance` card (*Clear ahead and behind*). |
| `EntitySightCondition(observer, target, state=HIDDEN, eye_height=1.2, layer=ALL, *, label)`, `SightState`, `SightLayer` | Holds while the entity `target` is in a blind spot of `observer` (`SightState.HIDDEN`), or while some of it is seen (`VISIBLE`). What hides is the bounding box of every other vehicle, pedestrian and prop, moving or not, in three dimensions as it stands now, and the map's static background where it has one; `layer` keeps one of the two: `SightLayer.DYNAMIC` (the boxes) or `STATIC` (the background; a `ValueError` when checked on a map without one). `hidden_by` in its details names what cut a line of sight. While either entity is absent or parked under the map neither state holds. The `entity_sight` card. See [Blind spots during the run](logical_scenarios.md#blind-spots-during-the-run). |
| `PlaceSightCondition(observer, position, state=HIDDEN, length=0.6, width=0.6, height=1.7, eye_height=1.2, layer=ALL, *, label)` | The same for a place: whether a box of that size (a pedestrian's by default) standing at `position` -- any position a `PlaceClearCondition` takes, placed the same way -- would be hidden from `observer`, or seen. For what is not in the scene yet: the trigger of a spawn. The `place_sight` card. |
| `TrafficSignalCondition` | Traffic-light state check: fires while every matching light shows the expected state, and is pending otherwise. `expected_state` is a `carla.TrafficLightState`, a member's name in any case (`"Green"`) or its int value; anything else, and a `lanelet2_regulatory_element_id` that is not a whole number, is refused with a `ValueError` naming the parameter. |
| `TrafficSignalControllerCondition(controller, phase, *, label)` | Fires while a junction's controller (declared under `map.traffic_signal_controllers`) is showing the named phase; a phase the cycle passes straight through within one tick (a 0 s clearance) counts as shown on that tick, and so does a 0 s phase a `TrafficSignalControllerAction` jumps to, on the tick the jump lands. Read off the controller, not the lights. The counterpart of `TrafficSignalControllerAction`. |
| `RouteArrivalTimeCondition` | An entity's (default: the ego's) time to a point of the scenario's route at its present speed (distance to go over speed; infinite standing), compared with a rule; or, against a road user crossing the route, that time less the road user's own time to the route. See [Logical Scenarios from Routes](logical_scenarios.md#route_arrival_time-condition). |
| `RouteProgressCondition` | An entity's (default: the ego's) distance along the scenario's route, from an anchor (`junction:0:entry`, ...), compared with a rule; robust to lane changes. See [Logical Scenarios from Routes](logical_scenarios.md). |
| `EcuValueCondition(message, field, value, rule=EQUAL_TO, device=None, tolerance=1e-6, *, label)` | A variable of a virtual ECU of the HILS ego (its state included: `state`, `state.On`), or a field of a message an ECU under test sends, compared with a number, a boolean or text (`EQUAL_TO` only). See [HILS](hils.md#virtual-ecus). |
| `ComparisonRule`, `ScalarComparisonRule`, `compare` | Numeric comparison primitives. `compare(actual, rule, value, tolerance)` is the underlying helper. |
| `find_actor_by_role_name`, `find_actor_in_list` | Helpers for locating CARLA actors by role. `find_actor_in_list` is reachable via `autoware_carla_scenario.conditions`. |

### Composition conditions (`autoware_carla_scenario.conditions.composition`)

These build on `CompositionCondition`, which guards each on its entity
(the condition does not hold while the entity is absent or parked under the
map) and, for `StandstillCondition` and `TemporaryStopCondition`, composes a
child condition tree internally:

- `EntityLanePositionCondition`
- `EntityLaneOfCondition` -- the entity is on the lane of a position, beside it, or on its road
- `EntityDistanceCondition`, `RelativeDistanceType`, `DistanceCoordinateSystem`
- `EntityPositionDistanceCondition` -- the distance from an entity to a place on the map; with `vertical=True` the height is measured from the bottom of the entity's bounding box, where it stands (a walker's origin is mid-body), or from its origin when it has no box; with `distance_type` `LONGITUDINAL` or `LATERAL`, along or across the place's lane, a place without a `yaw` facing the way a `SpawnAction` there does (a `RouteCrossingPose` along the lane it is on, #4403)
- `EntityAreaDistanceCondition` -- the distance from an entity's body to an area of the map, and the closest it came
- `TimeToCollisionCondition`, `TimeHeadwayCondition`
- `RelativeSpeedCondition`
- `SpeedCondition`, `SpeedDirection`, `SpeedCoordinateSystem`
- `AccelerationCondition`, `AccelerationDirection` -- a walker's acceleration is differentiated from its measured velocity (`WalkerVelocities`), since CARLA reports 0 for a walker on its controller
- `StandstillCondition`
- `TurnIndicatorCondition`, `TurnIndicatorState`, `RequestedIndicator` -- the turn indicators a vehicle shows (OFF / LEFT / RIGHT / HAZARD), read off its CARLA light state; the condition and `TurnIndicatorAction` also take a `RequestedIndicator`, whose KERB / OFFSIDE `utils.turn_indicator.on_map` reads by the loaded map's traffic side ([Sides named by the traffic](logical_scenarios.md#sides-named-by-the-traffic))
- `TemporaryStopCondition`
- `WaypointCondition`, `WaypointCheckType`

## Actions (`autoware_carla_scenario.actions`)

| Symbol | Description |
|--------|-------------|
| `BaseAction` | Abstract base. Owns a trigger `BaseCondition`, a `TickTiming`, and an `execute(world)` side effect. |
| `TickTiming` | Enum: `PRE_TICK` / `POST_TICK`. |
| `TurnAction`, `TurnDirection` | Have a vehicle (any, not only the ego) take the left, right or straight path through the next junction, through the run's traffic backend (`BackendDriven.turn_at_junction`; the TrafficManager backend sets the path through the junction as the vehicle's path, from its first point 1.5 m or more from the other ways through: the TrafficManager takes each point as its nearest waypoint, and one where the branches still overlap could send the vehicle straight on). The TrafficManager backend classes the ways out of the vehicle's lane approximately as SUMO's netconvert labels its links in right-hand traffic (approximately: SUMO measures the angles at the edges next to the junction, this backend from just before it to some 20 m past it): one way is straight on -- of those turning under 45 deg and less than 5 deg more than the straightest, the leftmost (a symmetric Y-fork's left leg); every other way more than 5 deg from the straight one's heading change (one within it goes its way, as another lane through the junction beside it does) is a left or right turn by its side (the fork's right leg, an off-ramp bearing 25 deg, a pocket splitting off 12 deg, an acute 140 deg left), except one turning more than about 160 deg, a turnaround. A turn takes the way nearest 90 deg. Where the junction has no way in that direction -- a lane that goes straight and right only, a T-junction's stem sent straight on -- it sets no path and warns `no <direction> turn route found` (#3866); the TrafficManager then takes the junction by its own choice of way, as it would without the action. It does not pass that junction for a later one; the SUMO backend looks up to 8 edges ahead for a junction with the turn, and warns `no <direction> turn` where there is none. A vehicle that is not there, or whose actor was destroyed (a traffic backend removed it), is not turned: one warning, and the action ends. |
| `TurnIndicatorAction` | Light a vehicle's turn indicators (`TurnIndicatorState`: `OFF` / `LEFT` / `RIGHT` / `HAZARD`, or a `RequestedIndicator`), its other lights as they are; they stay so until set again. |
| `VehicleLightsAction` | Switch a vehicle's (the ego's too) `low_beam`, `high_beam`, `position` and `fog` lights (front and rear: CARLA has one fog bit), each `unchanged` (the default), `on` or `off`; its other lights -- the turn indicators, the brake and siren lights -- as they are, and they keep the beams as they are. They stay so until set again: a vehicle the TrafficManager drives is no longer lit by it ([The vehicles' lights](traffic_backends.md#the-vehicles-lights)). |
| `PerceptionFaultInjectionAction`, `PerceivedCategory` | (`PerceivedCategory` lives in `autoware_carla_scenario.perception_fault`, and the top-level package, not `actions`.) Report one road user to the ego's driver policy as another category, with another box size, or not at all (`visible=False`), from the tick it fires on; whatever is left at its default (`PerceivedCategory.ACTUAL`, a size of 0) stays as it is, and every other road user is reported as it is. Only what the policy is told changes: the world, the trajectory log, the T4 dataset, the metrics and the conditions keep CARLA's ground truth. Not implemented yet for an ego that perceives the road users itself (Autoware, ROS 2, HILS): it raises `NotImplementedError` as it fires. See [Perception faults](driver_interface.md#perception-faults). |
| `EmergencyAction` | Put an `EmergencyVehicleEntity` on a call (`active=True`, the default: siren lights on, driven as an emergency vehicle by the traffic backend) or off duty (`active=False`); it stays so until set again. A vehicle that is not an emergency vehicle is left as it is, with a warning; so is one whose actor was destroyed (a traffic backend removed it): one warning that it is gone. |
| `CommunicationLossAction` | Stop data between the HILS bridge and an ECU under test (`ego.entity=hils`) while the action runs (until `until` fires or `duration` passes, else to the scenario's end): `messages` by name (a CAN frame, a LiDAR's `scan`) or everything of a `device` (or of every device), `to_ecu` / `from_ecu` / `both`; no effect on any other ego. See [HILS](hils.md#communication-loss). |
| `EcuSendAction(message, fields, device=None)` | Set the inputs of a virtual ECU of the HILS ego (`message` is the ECU; it keeps them until they are set again), or send an ECU under test one message of a `device`. `fields` is a mapping or `"name=value, ..."`. A name there is none of ends the run; no effect on any other ego. See [HILS](hils.md#virtual-ecus). |
| `LaneChangeAction`, `LaneChangeDirection`, `LaneChoice` | Ask a vehicle's traffic backend for a lane change (TrafficManager `force_lane_change`, SUMO `changeLane`); a driver policy's ego (`CarlaDriverEntity`) is asked for a lateral offset of one lane width instead ([driver_interface.md](driver_interface.md#carla-ground-truth)), and any other ego driven by its own stack refuses. `start_after_m` and `lane_change_length_m` ask for where and over how much driving it crosses, and `lanelets_ahead` for crossing beside the lanelet that many on (straight on at each fork), `start_after_m` counted from its start; `LaneChoice.KEEP` (`direction: keep` in a document) changes no lane: it takes the lateral domain, so, overriding, it drops a lane change under way that is still waiting for its `start_after_m` (a crossing the TrafficManager has started is not taken back); a vehicle whose lane ends (straight on, with a Lanelet2 map loaded) before it has driven its `start_after_m` never gets there, and that is no lane change either (a warning), as scenario_simulator_v2's lane change from a lane's end; with `lane_change_length_m` it also slows for what is ahead between it and the lane it goes to. A vehicle that is not there, or whose actor was destroyed (a traffic backend removed it), is sent nothing: one warning, and a run on the default `until` ends -- the next tick, for one destroyed during the lane change -- rather than hold its lane; so does one that refuses the lane change (`change_lane` answers `False`, warned of: an ego driven by its own stack, the `none` backend, a vehicle SUMO simulates mesoscopically, no lane that way to cross into at once), and, on the tick it is found, one whose lane change the backend took up and then dropped (`lane_change_dropped`, warned of: no lane that way when a `start_after_m` one is to start, a SUMO vehicle that jumped in a jam teleport). On the TrafficManager, a lane beside that runs the other way is no lane to change into (a warning, no lane offset); on SUMO, a lane the vehicle's edge lacks is no lane to change into (the same warning, no `changeLane`) when none of the lanes its lane leads to along the rest of its route, junctions' internal lanes included, has a lane beside it that way, and a stretched crossing needs the lane on the edge it is on. |
| `TrafficSignalAction`, `TrafficLightTarget` | Set traffic-light states: of the lights of the given Lanelet2 traffic-light regulatory element ids, of every light (`TrafficLightTarget.ALL`), or of a path through a junction of the scenario's route (`TrafficLightTarget.ROUTE`). `state` is a `carla.TrafficLightState`, a member's name in any case (`"Red"`) or its int value; anything else is refused with a `ValueError` naming `state` when the action is built. |
| `TrafficSignalAction(..., route_junction=0, route_approach="same", route_turn="any")` | With `lanelet2_traffic_light_ids=TrafficLightTarget.ROUTE`: sets the lights of the paths through junction `route_junction` of the scenario's route that enter it from `route_approach` and turn `route_turn`, found on the map the run is on (`route.positions.junction_traffic_lights`). An action, in `autoware_carla_scenario.actions`. |
| `TrafficSignalAction(..., green_arrows=["right"])` | Lights those arrow lamps green beside `state` (`left`, `right`, `straight`, as a list or joined by `+`): a red with a green arrow for a turn. The runtime keeps them (`coordinate.traffic_light_arrows.green_arrows`); they go out when the light shows another state, or is set without them. |
| `RoutingAction`, `RoutingMode` | Send the ego, a vehicle or a pedestrian to a goal through waypoints (a goal with Lanelet2 waypoints, or a `trajectory`); `mode` is `DRIVER` (its own driver, Lanelet2 legs, paced by speed to the waypoints' times), `FOLLOW` or `POSITION` (straight legs, as OpenSCENARIO follows a trajectory); `speed` paces the segments no time does, and in `FOLLOW`/`POSITION` mode on a route no time or waypoint condition paces, `acceleration` (m/s²) ramps to it from `initial_speed` (default: the entity's own speed) exactly on the scenario clock; `held_vertex` names the vertex a waypoint condition is holding it at; it routes an entity in the scene (bring a hidden one in with `SpawnAction`); `DRIVER` mode starts where it stands, while `FOLLOW` and `POSITION` follow the trajectory's clock (absolute: its pose for the current time, so a delayed spawn joins its track part way; relative: counted from when the action begins, so with its first vertex at `0` it starts at the trajectory's start). A vehicle whose actor was destroyed (a traffic backend removed it) before its run begins is given no route and not moved; one destroyed while a `DRIVER` run watches or paces it (the TrafficManager's destroyed handle reads at the origin rather than raising: `is_alive` says it is gone) is no longer paced. Either way it warns once that the vehicle is gone, and without an `until` given the run ends -- an `until` given is still waited for. See [Trajectories and Recorded-Scene Replay](trajectory.md). |
| `ReverseAction` | Back a vehicle up `distance` metres at `speed` m/s (both > 0), in reverse gear, from where it stands when it fires: along the lane it is on (the default; through the lanelets before it, keeping its lateral offset and its heading to the lane), or, with `path` (map-frame `MapPose` points), through those points in order -- out of a parking space onto the road; a point's `yaw` is where it faces there, one without faces away from the way it goes. It keeps facing the way it faced. A trajectory run in `POSITION` mode, as a `position` route is: placed along the path, its velocity backwards, its controls `reverse=True` with no throttle or brake, and its reverse lights (`VehicleLightState.Reverse`, its other lights kept) on; the `follow` controller drives forward gear only, so it is not driven on its own pedals. It ends once the distance along the path is covered (a written-out path shorter than it ends at its end, with a warning), on the brake there, out of reverse, lights off; an `until` or an override ends it sooner and hands the vehicle back to traffic. A pedestrian is refused (one warning; the run ends). In a scenario document that is the Reverse card (`type: reverse`). See [Backing up](trajectory.md#backing-up-reverseaction). |
| `FollowSpeedAction` | Retime the path a `RoutingAction` in `follow` or `position` mode drives an entity along (a route with no waypoint times or conditions), from when it fires: the pace ramps from the speed the run's profile has then to `target_speed_ms` at exactly `rate_mps2` m/s², and holds it; `0` stops the entity on its path and holds it there. It takes no control domain: the routing run keeps the entity (no conflict, no hand-back to traffic). On an entity no such run drives it warns and does nothing. In a scenario document that is the Change Path Speed card (`type: follow_speed`). See [Speed profiles](trajectory.md#speed-profiles-accelerating-and-braking-along-the-path). |
| `ArriveTogetherAction`, `MeetingPoint`, `ArrivalStart` | Time an entity a `RoutingAction` in `follow` or `position` mode drives along a path so it reaches its point when its partner (the ego by default) reaches its own: every tick the run is retimed (as `FollowSpeedAction` does) from the partner's predicted time of arrival, within acceleration, deceleration and speed limits (and, with `min_speed_ms`, never below a least speed: early, it arrives early) (or, with `start=ArrivalStart.HOLD`, keeping its speed and launching at the full rate at the latest moment); optionally arriving at a final speed (absolute or relative to the partner) held for a last steady state the partner no longer affects. The points are given (`position`, `partner_position`) or found where the two paths cross (`meet=MeetingPoint.PATHS_CROSS`). It takes no control domain. In a scenario document that is the Arrive Together card (`type: arrive_together`). See [Arriving together](trajectory.md#arriving-together-timing-a-road-user-to-reach-its-point-when-another-reaches-its-own). |
| `SetSpeedAction` | Command a vehicle (any, not only the ego) to a target speed, through what drives it (`BackendDriven.set_desired_speed`): at once, or stepped towards it at no more than `rate_kmh_s` km/h per second (`rate_kmh_s * tick_seconds` each tick, walked on its own clock from the vehicle's speed when the action starts, so a controller that settles a little short of its target does not stall it; the command never leads the vehicle's actual speed by more than a step and 5 km/h or 10 % of that speed, so a vehicle held up by traffic takes longer rather than being chased (released, it may briefly close that band faster than the rate); relative to a vehicle ahead in its path (going its way, overlapping its width across the heading half way between the two, which holds round a bend) it heads no faster than that vehicle's speed plus what it can shed at the rate, less the deceleration that vehicle is braking at, before its own driver takes over to follow it (`TrafficBackend.following_reach_m`: the TrafficManager's look-ahead, which otherwise brakes as hard as it takes), `v_ref + sqrt(2 * a * (gap - reach))`, so one sent to come up behind slows to its speed at the rate; it completes once the vehicle is within 0.5 km/h or 3 % of the target, whichever is wider, `ARRIVAL_TOLERANCE_KMH` and `ARRIVAL_TOLERANCE_FRACTION`; without an `until` given, a vehicle that is not there (despawned), or whose actor was destroyed (a traffic backend removed it; it warns that the vehicle is gone), when it fires is not waited for: its run holds its control for the trigger's tick alone and ends -- an `until` given is still waited for). The target is a target: the vehicle gets there under its own acceleration limits. Or relative to another entity's speed (OpenSCENARIO's `RelativeTargetSpeed`): `relative_to="ego"` with `delta_kmh` and/or `factor` targets the ego's speed times `factor` plus `delta_kmh`, read once when the action starts (a rate-limited change completes on reaching it; on the tick loop an immediate one stays running, and tried again every tick, until the reference has a speed and the target has been commanded, keeping the vehicle's longitudinal control meanwhile, so another speed action on it that does not override conflicts -- but not for a vehicle that is not there (despawned), whose run ends as an absolute one's does; registered with `register_init` it gets one try in the initialization phase, as before) or, with `continuous=True`, every tick for the rest of the run. In a scenario document that is the Set Relative Speed card (`type: set_relative_speed`). A walker reference's speed is measured from where it moved (CARLA reports a walker on its controller standing), and only from the tick before: on its first read after ticks it was not read (absent, hidden under the map, or not the selector's pick) it is not known yet, so nothing is commanded that tick (#4600). |
| `SpeedCapAction` | Keep a vehicle no faster than another entity's speed times `factor` plus `delta_kmh`, from when it fires until the scenario ends. It commands no speed of its own and takes no control domain: it caps the target the speed actions commanded last (`entity.commanded_speed`, which `SetSpeedAction` and the routing's pacing record), sending the lower of that target and the cap every tick it binds and the target again once it no longer does, after every other pre-tick action. So a later speed action still sets the target it caps, and a rate-limited one does not arrive while the cap holds the vehicle below its target. With no reference in the scene, or no target commanded yet (the driver's own speed), nothing is capped; nor is an ego its own stack drives (Autoware, the STL driver: an `ExternallyDrivenEgo`), which takes no speed from the traffic backend (one info line). `relative_to` may name an entity selector. A walker reference's speed is measured from where it moved, and is not known on its first read after ticks it was not read (absent, hidden under the map, or not the selector's pick): nothing is sent that tick, and the cap already in place is kept (#4600). In a scenario document that is the Speed Cap card (`type: speed_cap`). |
| `EnvironmentAction` | Change the weather and the sun (OpenSCENARIO's `EnvironmentAction`): every field is optional and leaves what it is not given as it is; the run's conditions (`rainfall_rate_mm_h`, `visibility_m`, ...) are recorded for the ODD, and the vehicles' grip follows the water on the road. Runs where it is registered: in `init` to set the weather once, on the tick loop to change it during a run. See [ODD](odd.md). |
| `TrafficParametersAction` | Override the run's traffic parameters (`vehicles`, `pedestrians`, `bicycles`), or one vehicle's (`entity_name`), from the tick it fires on. See [Traffic backends](traffic_backends.md#changing-the-parameters-during-a-run). |
| `TrafficSourceAction`, `TrafficSinkAction` | Add background vehicles on the vehicle lanelets sweep constraints match (some at once, then at a rate, up to a cap), and remove the background vehicles on the lanelets others match. See [Traffic backends](traffic_backends.md#background-traffic). |
| `ReplayTrafficAction` | Replay every road user of a recorded scene but its ego -- a T4Scene (`.t4scene.pb`) or a T4 dataset directory -- placing each where the recording has it, every tick, from when it fires (`start_time_s` into the recording, at most its duration) until the recording ends or `until` fires; vehicles only unless `include_pedestrians`. An environment action: in a scenario document the Replay Traffic card (`type: replay_traffic`). See [Replaying a recording's road users](trajectory.md#replaying-a-recordings-road-users-replaytrafficaction). |
| `TrafficSignalControllerAction` | Jump a junction's controller (declared under `map.traffic_signal_controllers`) to one of its phases, which sets every signal that phase names at once (a signal it leaves out keeps its colour; a 0 s phase it jumps to sets its signals too, though the cycle leaves it within the tick, so a signal the next phase leaves out keeps the jumped colour). See [Architecture](architecture.md#traffic-signals-one-light-or-a-junctions-cycle). |
| `SpawnAction`, `DespawnAction` | Bring a hidden vehicle or pedestrian, or a prop, into the scene mid-run, and remove one (never the ego, under any of its names). See `SpawnAction` under adversarial actions below. |
| `WalkStraightAction` | Walk a pedestrian forward along its heading (`scenario_simulator_v2`'s command of that name), at `speed_ms` (zero stops it); it may turn back when a vehicle comes too close. See [Pedestrian motions](pedestrian_motion.md). |
| `PlayMotionAction` | Play a SOMA motion (`.npz`: a wave, a beckon) on a pedestrian's skeleton, frame by frame in simulated time. See [Pedestrian motions](pedestrian_motion.md). |
| `SmartPedestrianControllerAction`, `TimedPrompt`, `WalkWaypoint` | Move a pedestrian as a motion generator (ARDY) has it move, conditioned by text (`TimedPrompt`s: each prompt from its time on), waypoints (`WalkWaypoint`s) or keyframes. See [Pedestrian motions](pedestrian_motion.md#smartpedestriancontrolleraction-ardy). |

### Adversarial actions (`autoware_carla_scenario.actions.adversarial`)

TeraSim's adversities, on a named NPC (exported from the top-level
package, not from `actions`, which would pull in the Lanelet2 map layer).
Each takes the entity and a required `location` (`AdversityLocation`: `ANY`,
`INTERSECTION`, `HIGHWAY`, `ROUNDABOUT`); its default trigger is an
`AdversityFeasibleCondition` of its kind there. When it fires, the command is
planned on the map and driven (`following_mode`: `FOLLOW` by default, or
`POSITION`), and the vehicle is handed back to its traffic backend at the
end. A `condition` given instead fires the action, and the adversity's
trigger is asked on that tick: when it does not hold, nothing is done.
`thresholds` overrides TeraSim's numbers.

| Symbol | Description |
|--------|-------------|
| `AdversarialBrakeAction` | Brake hard in front of a follower that keeps coming (`BRAKE_CHECK`). |
| `IgnoreLeaderAction` | Drive on as if the close, slower leader were not there (`IGNORE_LEADER`). |
| `AdversarialCutInAction` | Change lane in front of a vehicle too close behind in the next lane (`CUT_IN`). |
| `AdversarialMergeAction` | Beside a merging lane with traffic on it (`MapFeatures.merges`: a lane that ends into the lane beside it -- on its left where traffic keeps right, on its right where it keeps left -- there or within 100 m), cut a merging vehicle off: one lane over, speed up as if it were not there, when that beats giving way by more than 1.5 m/s², for 2 s; two lanes over, change into the lane between in 1 s when nobody there is within 2 s of headway (`MERGE`). |
| `LaneChangeAbortAction` | Start into the next lane in front of a vehicle too close behind there, drifting half a lane toward it, and swerve back, within 1 s (`LANE_CHANGE_ABORT`). |
| `HeadOnAction` | Drive on at a leader coming the other way: `IgnoreLeaderAction`'s command, where the lanelets the vehicle and its leader are on run more than 120 degrees apart, each where the vehicle on it is (`HEAD_ON`). |
| `RunTrafficRuleAction` | Run the red or yellow light the vehicle is stopping for (`TRAFFIC_RULE`). |
| `JaywalkAction` | Walk a pedestrian straight across the nearest road, off any crosswalk (`JAYWALKING`); `seed` seeds its speed. |
| `PedestrianRunRedLightAction` | Walk a pedestrian waiting at a crosswalk (at most 0.2 m/s, within 3 m) across it, end to end, when the crosswalk's Lanelet2 traffic light is red (`RUNNING_RED_LIGHT`). |
| `StopCrossingAction` | Stand a pedestrian on a crosswalk still for N(2 s, 0.5 s), then walk it a crosswalk's length on along its heading (`STOP_CROSSING`); `seed` seeds the wait. |
| `SpawnAction`, `clear_props` | Put something into the scene mid-run (`autoware_carla_scenario.actions.spawn`, the counterpart of `DespawnAction`): a vehicle or pedestrian declared but not spawned (`pending`, as a declarative `spawn.hidden` one is), spawned at `position` cleared for its box read at setup, or one spawned hidden, brought in at `position` (any trajectory-vertex frame; `None`: where it was declared -- `declare_spawn(pose, lane=None)` says where, which a declarative scenario does for every entity, through the same clearance check and `shift_max` along `lane`; declared as `None`, no spawn of its own, the action refuses with a warning; not declared, right above where it waits under the map (`HIDDEN_DEPTH_M`, 500 m up) while it is parked there (below the hidden threshold, `HIDDEN_BELOW_M`, and not brought in on this frame) -- one in the scene already (never hidden, or brought in by an earlier fire of a repeating spawn) is left where it stands, and so, with a spawn declared too, is the entity a repeating spawn brought in, on its later fires until it is parked again (#3491), said once a run per action (a warning; at debug level when this action brought it in itself, a repeating spawn's later fires), and `apply` answers `False`; one with no heading faces along its lane; one placed against an entity reads it where another `SpawnAction` or a `position`-mode trajectory last put it on the same frame, else where it stands; one against an entity that is not in the scene, parked under the map included, is not resolved: where it was declared, or no prop) moving at `speed`, or with `name` a prop (`blueprint`, one `static.prop.*` id with no wildcards, which the server must have, or the scenario is refused at setup (`required_blueprints()`, [Construction zones](adversity.md#construction-zones)); `on_ground`; PropAction until 1.0); `shift_max` takes the nearest clear place that far on along its lane when its own is taken. `DespawnAction(name=...)` removes a prop; the runner clears every prop between runs (`clear_props`). |
| `StalledObjectAction`, `collision_objects` | TeraSim's scheduled static adversities (`autoware_carla_scenario.actions.stalled_object`): a vehicle the scenario spawned (out of the world, `spawn.hidden`, best) stands still at a pose -- a `Lanelet2Pose`, or an xy+yaw `MapPose` / `CarlaWorldPose` -- from `start_time` to `end_time` (scenario seconds; `None`: never removed), and is out of the world before and after. A trajectory run (the engine of `RoutingAction`'s `position` mode) of a held pose with `hidden_outside_trajectory`. `collision_objects` is two of them, for a collision's aftermath. |
| `ConstructionZoneAction`, `ConstructionSettings`, `URBAN_CONSTRUCTION` | TeraSim's construction zone (`autoware_carla_scenario.actions.construction_zone`; `URBAN_CONSTRUCTION` in `autoware_carla_scenario.adversity.construction`): warning signs, an entry taper of cones, a buffer, the work zone, an exit taper and termination signs along a lane from `start_s` to `end_s`, as CARLA props from `start_time` to `end_time` (with `route_pose`, a `RouteLanePose`, the lane and `s` 0 are where the pose lands on the scenario's route); background traffic in it is taken off the road and the lane closed to the backend (SUMO); with `close_road=True`, barricades across every lane of the road, both ways, where the work starts and ends close the whole road. `layout="urban"` (preset: `URBAN_CONSTRUCTION`) lays out TeraSim's urban variant on an intersection approach instead: a short warning zone, cones along the curb and a merge taper that shuts the lane before the intersection. See [Adversarial Actions and NADE](adversity.md#construction-zones). |
| `AdversarialTrafficAction`, `NadeAdversity`, `NadeSettings` | TeraSim's NADE (`AdversarialTrafficAction` in `autoware_carla_scenario.actions.adversarial_traffic`, `NadeAdversity` and `NadeSettings` in `autoware_carla_scenario.adversity.nade`; all three exported from the top-level package) as an environment action that runs for the whole run. Each tick, the NPC or pedestrian near the ego whose adversity (the first of `adversities` whose trigger fires) would challenge the ego carries it out, with the importance-sampling probability `q = clip(p x magnitude, 0, max_is_probability)`, or a fixed one. One adversity at a time, then a cooldown. An adversity a victim (any one of them) cannot brake out of is unavoidable: its `p` is cut by 3e-4 and its magnitude multiplied by 40 (`adversity.avoidance`). With `challenge_npcs`, an NPC victim avoids it (emergency brake) or accepts it, with its own IS weight. `weight` keeps the run's likelihood ratio. It drives the registered entities and, with `drive_background` (default), the traffic backend's background vehicles (`TrafficBackend.background_actors`: TrafficManager background traffic, SUMO's ambient vehicles), each taken over while it carries out an adversity or responds to one and handed back after (#417). |
| `AdversityFeasibleCondition`, `AdversityKind`, `AdversityLocation` | Holds when the entity may carry out a `kind` adversity at `location` (`autoware_carla_scenario.conditions.adversity_feasible`). |

## Trajectories (`autoware_carla_scenario.trajectory`)

See [Trajectories and Recorded-Scene Replay](trajectory.md).

| Symbol | Description |
|--------|-------------|
| `Trajectory`, `TrajectoryVertex` | A named polyline and its vertices: a position and the condition the entity departs it on (`advance`) -- a time, `TrajectoryTimeCondition(time)` (read back as `vertex.time`), or any other condition ([waypoint conditions](trajectory.md#waypoint-conditions); `Trajectory.is_gated`, `Trajectory.gated({index: condition})`). |
| `TrajectoryTimeCondition` | A vertex's time: depart when the trajectory's clock reaches it. Lives in `autoware_carla_scenario.conditions` (and the top-level package). |
| `MapPose` | An absolute pose in Autoware's `map` frame, as a recording states it. |
| `RelativeLanePose` | A pose relative to an entity in lane coordinates (`ds`, `offset`, `d_lane`, `yaw`, `entity_ref`; OpenSCENARIO `RelativeLanePosition`), placed when the action starts. |
| `RouteLanePose`, `RouteOppositePose`, `RouteCrossingPose`, `RouteCrosswalkPose`, `RouteRoadsidePose` | Poses placed against the scenario's route (a [logical scenario](logical_scenarios.md)) when the action starts: along the route and across lanes, on the opposite road, on a lanelet entering a route junction from the left / right / opposite, on a junction's crosswalk, at the roadside. |
| `TrajectoryTiming`, `ReferenceContext` | How vertex times map onto the scenario clock (`τ * scale + offset`, from the scenario or the action start). |
| `TrajectoryFollowingMode` | `POSITION` (kinematic replay) or `FOLLOW` (a controller tracks it): the adversarial actions' mode. |

Recorded scenes (T4) are transcribed into documents outside the framework, by
the separate `scene_to_scenario_transpiler` package (`scenario-import-t4`).

## Sensors (`autoware_carla_scenario.sensor`)

| Symbol | Description |
|--------|-------------|
| `CameraSensorBase`, `CameraSensorConfig` | Provider-agnostic camera sensor interface. The config refuses what a driver camera refuses: an image size that is not a positive whole number (kept as an int), an fps that is not positive and finite, a `fov` outside (0, 180) degrees, a mount that is not finite. |
| `CarlaCameraSensor`, `CarlaCameraSensorConfig` | CARLA RGB camera implementation, used by the driver rig; its config is checked as `CameraSensorConfig`'s. |
| `CarlaLidarSensor`, `CarlaLidarSensorConfig` | CARLA ray-cast LiDAR, used by the driver rig. The config refuses fewer than half a point per laser per tick (`points_per_second` below `10 × channels`, which CARLA sweeps empty) and a field of view outside `-90 <= lower_fov_deg < upper_fov_deg <= 90` ([LiDAR](driver_interface.md#lidar)). |

## External driver (`autoware_carla_scenario.driver`)

Connects the ego to a driving policy served over alpasim's
`egodriver.EgodriverService`. See [External Driver Interface](driver_interface.md).

| Symbol | Description |
|--------|-------------|
| `BaseEgoDriverClient` | Transport-agnostic client interface: session lifecycle, observation submission, `drive`. |
| `EgoDriverGrpcClient` | gRPC implementation against the vendored alpasim protos. |
| `DriverClientConfig`, `DriverCameraConfig` | Connection settings, policy cadence, and the camera rig streamed to the policy. |
| `ControlConfig`, `TrajectoryFollower`, `VehicleCommand` | Pure pursuit plus a port of Autoware's `autoware_pid_longitudinal_controller` (or the `time_indexed` tracker), turning a plan into `carla.VehicleControl`. |
| `Pose`, `Trajectory` | Rigid-transform primitives with protobuf conversions (right-handed frame). |
| `EgoObservation`, `DriveOutcome` | The state sent to the policy and the plan it returns. |
| `RendererDataBuilder` | Collects CARLA ground truth (governing traffic light, other vehicles, pedestrians and props, speed limit) into the `renderer_data` extension payload (`driver.renderer`). |
| `driver.stop_lines.StopLines` | Which traffic light governs the ego (the lane graph walked ahead to the next junction) and the distance along its heading to where it stops for it (the stop waypoint walked to its junction's mouth); `RendererDataBuilder` reports both. |

## Traffic backends (`autoware_carla_scenario.traffic`)

Owns the vehicles a scenario did not author, and answers the manoeuvre intents
asked of the ones it did. See [Traffic Backends](traffic_backends.md).

| Symbol | Description |
|--------|-------------|
| `TrafficBackend` | The interface: `prepare` / `adopt` / `entered` / `start` / `tick` / `close`, plus the manoeuvre intents (`entered`: an entity adopted while declared but not spawned has its actor now). |
| `TrafficContext` | The run a backend joins: client, world, map name, OpenDRIVE, step, seed, output directory. |
| `TrafficManagerBackend` | CARLA's TrafficManager — the default backend. |
| `NullTrafficBackend` | No traffic model at all (`traffic=none`). |
| `TrafficConfig`, `TrafficManagerBackendConfig` | Which backend drives a run, and the TrafficManager's own options. |
| `TrafficParameters` | How a run's vehicles, pedestrians and bicycles behave: what each case of a batch, or each `ScenarioQueue.add(..., traffic=...)`, brings to the queue's one backend. |
| `register_backend`, `build_backend`, `available_backends` | The registry a third-party backend joins through the `autoware_carla_scenario.traffic_backends` entry point. |
| `TrafficBackendError`, `TrafficBackendUnavailable` | A backend that cannot do what the run needs; the second names a simulator that is not installed. |

## OpenDRIVE road network (`autoware_carla_scenario.maps.road_network`)

`MapManager.road_network` is an `OpenDriveNetwork`, the one way the framework
reads an OpenDRIVE map. The document is parsed with lxml and each road's
reference line sampled from its XML with numpy (`maps/opendrive_reader.py`).

| Symbol | Description |
|--------|-------------|
| `OpenDriveNetwork(root, roads)` | `root`: the `<OpenDRIVE>` element (junctions, controllers). `roads`: every `OpenDriveRoad` by its id, built on first use. The constructor takes a mapping or a zero-argument builder. `ends_meet(road_id, end, other_id, other_end)` says whether two roads' ends lie within `LINK_CONTACT_TOLERANCE_M` (1 m) of each other, and `linked_end(road_id, link)` gives the end of the road a `RoadLink` of `road_id` names that joins it: its `contact_point`, else the end that lies at `road_id`'s linked end, else a predecessor's end or a successor's start (#4595). |
| `OpenDriveRoad(xml, reference_line, lane_sections=None)` | One `<road>`. `xml` is its element and `length` its reference line's length (where `s` runs to). `links` lists its `RoadLink`s, predecessors first. `lane_sections` default to its XML. `project(x, y) -> (s, t, heading)` and `position(s, t) -> (x, y, z, heading)` convert to and from its frame, and `lane_at(s, t)` gives the lane there. `lane_offset_at`, `lane_section_at`, `lane_edges` and `side_width` give what `lane_at` reads. |
| `ReferenceLine(xy, z)` | A road's sampled reference line (`open_road_network` samples each `<planView>` every 0.1 m or less, at least twice, with its `<elevationProfile>`): `xy` `(N, 2)` and `z` `(N,)` with `N >= 2` (a `ValueError` otherwise). `s` and `headings` are cached; it also has `length`, `heading_at`, `project`, `position` and `curvature_at`. |
| `OpenDriveLaneSection(s, left_lanes, right_lanes)`, `OpenDriveLane(lane_id, xml)` | A lane section, each side's lanes innermost first, and a lane, with `width_at(ds)`. |
| `RoadLink` | `(direction, element_type, element_id, contact_point)`, an attribute the XML leaves out being `None`. |
| `open_road_network(xodr_path)` | The file at `xodr_path` as an `OpenDriveNetwork`, its roads' reference lines sampled on first use of `roads`. Every number they are sampled from is read when the file is opened, and a `ValueError` (`OpenDRIVE road '<id>': ...`) refuses the map there if a `<geometry>` (its `s`, `x`, `y`, `hdg`, `length` or its shape's curvature or coefficients) or an `<elevation>` holds one that is not finite (`inf`, `nan`), or a road's geometries start, run or span beyond `opendrive_reader.ROAD_LENGTH_LIMIT_M` (1e6 m) (#4093). |

Migrating from the pyxodr `RoadNetwork` that `MapManager.road_network` returned
before #3876:

- `road_ids_to_object[road_id]` is now `roads[road_id]`.
- `get_roads()` has no replacement to call: `roads` builds them on first use.
- `plot()` has no replacement; draw each `road.reference_line.xy` instead.
- A road's `road_xml` is now `xml`, its `reference_line` array is
  `reference_line.xy`, and its `z_coordinates` are `reference_line.z`.
- A lane section's `lane_section_xml` is gone: `s`, `left_lanes` and
  `right_lanes` are read off the section. A lane's `lane_xml` is now `xml`.

## Coordinate transforms (`autoware_carla_scenario.coordinate`)

| Symbol | Description |
|--------|-------------|
| `Lanelet2Pose`, `OpenDrivePose`, `CarlaWorldPose`, `AnyPose` | Frame-tagged pose dataclasses. A `Lanelet2Pose`'s `s` runs from 0 to its lanelet's length: one outside that range (by more than 1e-6 m of float error) is clamped onto the lanelet's nearer end with a warning naming the lanelet, `s` and the length (once per lanelet and `s` a run); a NaN `s` raises `ValueError`. |
| `CoordinateFrame`, `FrameMismatchError`, `frame_of` | Coordinate-frame tagging and validation. |
| `MapManager` | Singleton owning the loaded `LaneletMap`, OpenDRIVE road network (`maps.road_network.OpenDriveNetwork`, below), MGRS offset, and z offset. |
| `to_carla_world`, `to_carla_location`, `to_lanelet2`, `to_opendrive` | Pose conversion entry points (overload by input frame). |
| `project_onto_road` | Project a `CarlaWorldPose` onto a specified OpenDRIVE road. |
| `project_onto_lanelet` | Project a `CarlaWorldPose` onto a specified lanelet's centerline: a `Lanelet2Pose` whose `s` and `t` are read in that lanelet's own frame (the Lanelet2 counterpart of `project_onto_road`). |
| `to_map_frame` | Convert any pose to a 6-DoF `BridgePose` in Autoware's `map` frame (the Lanelet2 file read with its `map_projector_info.yaml` projector), as Autoware's initial pose or goal. |
| `route_road_ids(lanelet_ids)` | The OpenDRIVE roads a route of lanelets runs on, each once, in order (a junction's lanelets left out). |
| `road_traffic_rule` | An OpenDRIVE road's traffic rule, `"RHT"` or `"LHT"` (its `rule` attribute, `"RHT"` where unset). |
| `snap_to_carla_road` | Ray-cast a pose onto the rendered CARLA ground surface. |
| `GroundProjectionConfig` | Ray-cast tuning for `snap_to_carla_road`; refuses (`ValueError`) a negative or non-finite distance, or a ray of no length. |
| `lanelets_ahead` | A lanelet and the lanelets that follow it in the routing graph (no lane changes, every branch), up to a distance: the lanes a vehicle keeps to without changing lanes. |
| `lanes_ahead_before_junction` | `lanelets_ahead` cut at the first junction lanelet (one with a `turn_direction` tag that is no approach lane: a turn pocket and its flare are kept, [Turn pockets](odd.md#turn-pockets)): the lane a vehicle is on until the next intersection. |
| `lane_beside` | The lanelet a lane change to the `"left"` or `"right"` ends on: the routing graph's `left` / `right`, else its `adjacentLeft` / `adjacentRight`; `None` where there is none. |
| `lanelets_beside` | The lanelets beside a lanelet on either side, a lane change allowed across the line or not: its routing graph `left`, `right`, `adjacentLeft` and `adjacentRight`, those it has. |
| `lane_change_target_lanelets` | `lane_beside` and the lanes ahead of it before the junction (and, given `s`, where the lane beside starts after that position, its lanelets before it beside the position), less any the lanelet's own lane reaches too: where a lane change from a lanelet ends, read in the Lanelet2 frame (`entity_lane_of` beside a lanelet). Empty with no lane beside. |
| `get_stop_line_poses`, `get_stop_line_poses_with_following` | Resolve stop-line `Lanelet2Pose`s for a lanelet (optionally including following lanelets, up to `depth` steps on: `0` or more, `0` searching the lanelet alone, as `get_stop_line_poses` does; a negative `depth` raises `ValueError`, and the search ends early at a dead end): the lines a vehicle stops at lying across them, as the loaded map's stop-line index places them (`route.stop_index`). |
| `find_nearest_traffic_light(world, location, max_distance=150.0)` | Find the nearest CARLA traffic-light actor to a pose or location, and its distance. |
| `lanelet2_traffic_light_id_to_opendrive_controller_id(lanelet2_tl_id)` | ID translation between Lanelet2 traffic-light regulatory elements and OpenDRIVE controllers, on the loaded maps. |
| `get_signal_ids_for_controller(controller_id)` | Map an OpenDRIVE controller id to its signal ids, on the loaded map. |
| `get_stop_line_linestrings(lanelet_id)` | Collect the Lanelet2 stop-line `LineString3d` objects a lanelet's own regulatory elements name, whatever their kind and wherever they lie, on the loaded map. |
| `get_stop_line_linestrings_with_following(lanelet_id, depth=1)` | The lines `get_stop_line_poses_with_following` places, as `(lanelet_id, linestring)` pairs, each with the lanelet it lies across; a negative `depth` raises `ValueError`. |
| `find_traffic_lights_for_lanelet2_id(world, lanelet2_tl_id)` | The CARLA traffic-light actors a Lanelet2 traffic-light regulatory element names: through its OpenDRIVE controller, or by its lanes where no controller is named after it. |

## Entities (`autoware_carla_scenario.entity`)

| Symbol | Description |
|--------|-------------|
| `VehicleEntity`, `VehicleEntityConfig` | Generic vehicle actor with retry-aware spawn. `defer(world)` declares it without spawning it (`pending`: no place, no actor; returns the blueprint it will spawn as; a `ValueError` if the server lacks it, the one `spawn` raises, so a hidden entity of a blueprint the server does not have is refused at setup as a visible one is, not when its Spawn card fires) and `spawn_deferred(world, transform)` spawns it there later, after the warm-up too (`None`, still pending, when CARLA refuses the place); `PedestrianEntity` has both too. A declarative entity declared hidden (`spawn.hidden`) is one, its box read at setup (`entity.fit.blueprint_sizes`) for its Spawn card to clear its place for. |
| `BicycleEntity`, `BicycleEntityConfig` | NPC bicycle: a `VehicleEntity` whose blueprint must be a bicycle's (`base_type` `bicycle`); with no `vehicle_type` (`ANY_BICYCLE`), the first bicycle of the server. Driven by the TrafficManager as any vehicle, and by SUMO as a `bicycle`. |
| `MotorcycleEntity`, `MotorcycleEntityConfig` | NPC motorcycle: a `VehicleEntity` whose blueprint must be a motorcycle's (`base_type` `motorcycle`); with no `vehicle_type`, the first motorcycle of the server. Driven by the TrafficManager as any vehicle, and by SUMO as a `motorcycle` (docs/traffic_backends.md). |
| `EmergencyVehicleEntity`, `EmergencyVehicleEntityConfig` | NPC emergency vehicle (police car, ambulance, fire engine): a `VehicleEntity` whose blueprint must be an emergency vehicle's (`special_type` `emergency`, or, where the blueprint has none -- CARLA 0.10 -- an id naming a fire truck, an ambulance or a police car); with no `vehicle_type`, the first one of the server. `set_emergency(True)` puts it on a call -- its siren lights (`VehicleLightState.Special1`) on, and driven as one by the traffic backend (`TrafficBackend.set_emergency`): through red lights and stop signs under the TrafficManager, and with a SUMO rescue lane under SUMO (docs/traffic_backends.md). `EmergencyVehicleEntityConfig(emergency=True)` spawns it on a call; `emergency` must be a `bool` (`ValueError`). |
| `EgoVehicle` | Subclass with the fixed `EGO_ROLE_NAME`, plus the `on_scenario_start` / `on_tick` / `on_scenario_end` lifecycle hooks `ScenarioRunner` calls. |
| `ExternallyDrivenEgo` | Base of every ego driven by a stack of its own rather than the TrafficManager: opts out of autopilot, refuses TrafficManager manoeuvres, and carries the termination request. `CarlaDriverEntity` turns a speed and a lane change into requests to its policy instead (`velocity_limit_mps`, `lateral_offset_m`). |
| `BridgeHandshake` | The mission and readiness handshake with a stack over the `AutowareBridge`, optionally launching it per scenario; held by an ego (`entity.bridged_ego`). |
| `BridgedEgoEntity` | The ego that is nothing but a `BridgeHandshake`: the stack drives. |
| `AutowareEgoEntity` | The `BridgedEgoEntity` driven by Autoware through `autoware_carla_interface`. See [Autoware](autoware.md). |
| `CarlaDriverEntity` | Drives the ego from an external policy's plan over the `egodriver` gRPC contract; given a `bridge`, starts the policy once a stack serving its world is ready. See [External Driver Interface](driver_interface.md). |
| `Ros2EgoEntity` (`entity.ros2_entity`) | The ego driven by ROS 2 nodes over DDS (`ego.entity=ros2`): every tick it publishes the ego's state and applies the command of the highest-priority source among the fresh ones -- a planned trajectory it tracks itself, or a steering/acceleration pair or an Autoware control command it hands to CARLA's Ackermann controller. See [ROS 2 over DDS](ros2.md). |
| `HilsEgoEntity` (`entity.hils_entity`) | The ego driven by ECUs under test through the resident HILS bridge (`ego.entity=hils`): tells the bridge the scenario starts and waits for its `ready`, applies the ECUs' latest command every tick (braking, or holding the last one, when it is stale), and tells the bridge the scenario ends. See [HILS](hils.md). |
| `PedestrianEntity`, `PedestrianEntityConfig` | A pedestrian (a `walker.*` blueprint, spawned at a `SpawnTransform`; or `walker_type` `auto`, `auto:child`, `auto:adult` -- `entity.pedestrian_entity.ANY_WALKER`, `ANY_CHILD`, `ANY_ADULT` -- the first walker by id of the server of that blueprint `age`, chosen when it spawns: `resolve_walker_type`), registered with `BaseScenario.register_pedestrian`. Not driven by the traffic backend: it moves when an action tells it to -- a `WalkStraightAction` walks it straight (handed to a backend that walks the scenario's pedestrians, such as SUMO, if there is one), a `RoutingAction` in `driver` mode along a route on the walkable lanelets (`route_to`) or a recorded walk (`walk_along`), walked a tick at a time (`walk_on`), in `follow` or `position` mode along its trajectory -- and stands still otherwise (see [Architecture](architecture.md), "Who drives the traffic"). |
| `SpawnLocation` | Where a vehicle spawns: the type alias `Union[SpawnTransform, SpawnPointIndex]`, one of the two. |
| `SpawnTransform` | Spawn at an explicit `carla.Transform`; a NaN or infinite location or rotation is refused (`ValueError`). |
| `SpawnPointIndex` | Spawn at the N-th map spawn point: a whole number from 0 to the map's spawn-point count - 1 (`3.0` is read as 3). A negative index, a boolean or a fraction is refused when it is built, an index past the last spawn point when the vehicle spawns. |

## Kinematics (`autoware_carla_scenario.kinematics`)

Frame-aware velocity / acceleration types with affine-space arithmetic
(absolute - absolute = relative; absolute + relative = absolute).

| Symbol | Description |
|--------|-------------|
| `Vector3` | Immutable 3-vector (x, y, z); it carries no frame: the velocity and acceleration types hold one beside it. |
| `CoordinateFrame`, `FrameMismatchError`, `frame_of` | Re-exported from `coordinate.frames`. |
| `AbsoluteVelocity`, `RelativeVelocity`, `FrenetVelocity` | Velocity types. |
| `AbsoluteAcceleration`, `RelativeAcceleration`, `FrenetAcceleration` | Acceleration types. |

## Lanelet constraint sweeper (`autoware_carla_scenario.sweeper`)

Powers the Hydra `lanelet_constraint` sweeper plugin. Can also be used
directly from Python:

| Symbol | Description |
|--------|-------------|
| `LaneletConstraintSweeper` | The Hydra `Sweeper` implementation (also re-exposed via `hydra_plugins.autoware_scenario_sweeper`). |
| `Constraint` (ABC) | Base class of the constraints above, with an abstract `evaluate(lanelet)`. A constraint of your own may derive from it or only define `evaluate()`: the matching takes either. |
| `EqualsConstraint`, `InSetConstraint`, `OnRouteConstraint`, `LaneletLengthConstraint`, `HasStopLineConstraint`, `HasTrafficLightStopLineConstraint`, `HasAdjacentConstraint`, `IsJunctionConstraint`, `TurnDirectionConstraint`, `PreviousOfConstraint`, `FollowingOfConstraint` | Atomic constraints. `HasStopLineConstraint` matches the lanelets a stop line a vehicle stops at (a traffic light's, a stop sign's, a road marking's) lies across, `HasTrafficLightStopLineConstraint` those a traffic light's lies across, as the map's stop-line index places them ([logical_scenarios.md](logical_scenarios.md#stop-lines)): read when the constraint is bound to the map, as `find_matching_lanelets` does. `IsJunctionConstraint` matches the junction lanelets, and `TurnDirectionConstraint` those whose `turn_direction` tag is the given `value` (`left`, `right`, `straight`): a turn pocket, tagged beside an untagged lane, is none ([Turn pockets](odd.md#turn-pockets)). Both are read when bound to the map too. |
| `AndConstraint`, `OrConstraint`, `NotConstraint` | Combinators. Their YAML `type:` keys are `and`, `or` (each with a `constraints` list) and `not` (with one `constraint`). |
| `parse_constraint`, `find_matching_lanelets` | YAML-to-`Constraint` parsing and lanelet matching (vehicle lanelets only: never a crosswalk, walkway, stairs, road shoulder, bicycle lane or parking lot). The corresponding YAML `type:` keys for the atomics above are `equals`, `in_set`, `on_route`, `lanelet_length`, `has_stop_line`, `has_traffic_light_stop_line`, `has_adjacent`, `is_junction`, `turn_direction`, `previous_of`, `following_of`. |
| `Binding` (Protocol), `parse_binding` | Per-match parameter derivation: a binding's `resolve()` derives one override of each matched lanelet; `parse_binding` reads one from YAML by its `type:`. |
| `StopLineOffsetBinding` | `type: stop_line_offset`: the `s` `offset` metres (default 15) before the nearest stop line ahead a vehicle stops at -- a traffic light's, a stop sign's or a road marking's, as the map's stop-line index places it ([Stop lines](logical_scenarios.md#stop-lines)) -- (e.g. `ego.spawn_s`), walked back onto a predecessor lanelet (one that is not a left or right turn, then the straightest) where the line is nearer than that, and forward onto the lanelet after the pick that holds the spawn where the line is more than that past the pick's end; with `through_junction: false` never onto a junction lanelet (the pick is dropped instead). |
| `StopLineApproachBinding` | `type: stop_line_approach`: the ID of the lanelet a `stop_line_offset` spawn with the same `offset` is on (the pick, the predecessor it walks back to, or the lanelet after the pick it walks forward to). |
| `RouteThroughBinding` | `type: route_through`: the pick and the `depth` lanelets after it (lowest ID at a fork), or only the last one's ID with `last_only: true`; `through_junction: true` walks on out of a junction. |
| `AdjacentBinding` | `type: adjacent`: the ID of the lanelet beside the pick, on its `side` (`left` or `right`; or `kerb` / `opposite`, the side away from / towards the pick's opposite traffic, read off the map -- see [Sides named by the traffic](logical_scenarios.md#sides-named-by-the-traffic)), that a vehicle may change into. |
| `MatchedBinding` | `type: matched`: the ID of the picked lanelet itself, for a second slot that follows the pick. |
| `load_lanelet2_map` | Lightweight Lanelet2 loader used outside of CARLA. |

A scenario whose `sweep` holds a `route` search instead of `constraints` is
expanded over the routes of the map that match it (`expand_route`, one case per
match); see [Logical Scenarios from Routes](logical_scenarios.md).

## Logical scenarios (`autoware_carla_scenario.route`)

See [Logical Scenarios from Routes](logical_scenarios.md).

| Symbol | Description |
|--------|-------------|
| `parse_route_search` -> `RouteSearchSpec` | Read a route search (`LaneSegmentSpec` / `JunctionSegmentSpec` segments, `Range` bounds, ego placement, `max_matches`, `seed`). No map needed. |
| `RouteMatch`, `RouteSegmentMatch` | A concrete route: lanelet ids, start / end s, each segment's route-s span and lanelets; `anchor_s(anchor)`, `to_config()` / `from_config()` (the `scenario.route.*` keys). |
| `parse_anchor` | `start`, `end`, `segment:K:start|end`, `junction:K:entry|exit`. |
| `route.search.find_route_matches` | Every route of a Lanelet2 map matching a search, sorted (or shuffled by `seed`); with `accept`, only the matches it accepts count against `max_matches`. |
| `sweeper.expand.find_placed_route_matches` | The matches a case is made of: up to `max_matches` the ego can be placed on, none through an excluded lanelet, skipped ones not counted (#4227). |
| `route.frame.RouteFrame`, `ego_placement` | A match on its map: `locate(s)`, `point(s)`, `project(x, y)`; where the ego spawns and its goal is. |
| `route.positions.resolve_route_pose` | Place a route pose against a frame and the ego's route s. |
| `trajectory.gap.Box`, `settle_gap`, `settle_gap_in_run` | A route pose written by its `gap` to another's box: turned into a `ds` for two bounding boxes, or for the actors' own in a run ([Gaps between boxes](logical_scenarios.md#gaps-between-boxes-gap-and-ref)). |
| `route.frame.kerb_pass_fits`, `route.positions.kerb_room` | Whether a match has the room `route.kerb_pass` asks for on the ego's kerb side; the drivable room on a lane's kerb side at a point (the lane, and a road shoulder or bicycle lane beside it). |
| `set_scenario_route`, `scenario_route`, `scenario_route_frame`, `clear_scenario_route` | The route the running scenario is about. |
| `route.geometry.MapFeatures` | The per-lanelet questions a search asks (lanes beside, opposite lane, junction members and approaches, crosswalks), cached. |

The plugin is registered with Hydra under
`hydra/sweeper=lanelet_constraint`; see
`src/hydra_plugins/autoware_scenario_sweeper/`.

## Run results (`autoware_carla_scenario.run_results`)

How a session's run outputs are named and matched, shared by `scenario-difftest`
and the sweeper. None of it imports CARLA.

| Symbol | Description |
|--------|-------------|
| `run_results.case_paths` | `CaseFiles`, the stems of a directory's cases (`stem_order`, `own_file`, `last_result_path`), a job index (`job_index`, `is_index`) and a batch's stamp (`batch_stamp`). |
| `run_results.cases` | Which files are a session's cases: the stem each case's files share (a SLURM batch's manifest, or the `stem` each `batch_results.json` entry records), `batch_case_files`, `batch_entries`, `session_overrides`. |
| `run_results.comparison` | A case's outcome, scenario and key by overrides (`outcome_of`, `scenario_of`, `override_key`, `POSITIONAL_OVERRIDES`, `HYDRA_PREFIXES`). |
| `hydra_override.quote_value` | A string as a Hydra override value the composed config holds unchanged, a `${` escaped so OmegaConf does not interpolate it (`quote_value_always` quotes it whatever it is). |
| `hydra_override.quote_output_dir` | A directory as a `hydra.run.dir=` or `hydra.sweep.dir=` value; one holding `${` is refused (`OutputDirRefused`, `refuse_interpolation`): Hydra re-reads its output directory as an interpolation whatever the quoting. |

## Scenario authoring (`autoware_carla_scenario.authoring`)

The declarative authoring layer behind the [Scenario Editor](scenario_editor.md)
and `scenario-document`.
None of it imports CARLA or lanelet2, so a document can be loaded, validated,
compiled and exported anywhere.

| Symbol | Description |
|--------|-------------|
| `ScenarioDocument` | The Scenario IR: entities, actions, assertions, an optional `route` search (a [logical scenario](logical_scenarios.md)), and a `ui` block that is presentation only. |
| `RouteSearch`, `LaneSegment`, `JunctionSegment`, `LengthRange`, `CountRange` | The route search as the IR states it; `RouteSearch.to_sweep_dict()` is what the route search reads. Imported from `authoring.models`. |
| `Entity`, `SpawnSpec`, `SValue`, `BindingRef`, `GoalSpec`, `EgoDriver` | Actors, how they spawn (fixed lanelet, or a constraint search with an optionally derived offset), and — for the ego alone — which stack drives it and where it is sent. |
| `LaneletChoice`, `LaneletSlot`, `ScenarioDocument.lanelet_slots` | Fixed or searched, and one view over every place a document names a lanelet — a spawn, a goal, an action's or a condition's `lanelet` parameter — so the picker, the validator and the Hydra config read one answer. `LaneletChoice` and `LaneletSlot` are imported from `authoring.models`. |
| `ActionNode`, `ConditionNode`, `ConstraintNode` | Recursive IR nodes; a node's meaning comes from its registry spec, not from a `type` switch. A node a document is read without an `id` for gets `derived_object_id` of its place in it, the same on every read ([Node ids](scenario_editor.md#node-ids)); one built in code without one, or given by an assignment to a field of the document, gets a random `new_object_id`. Imported from `authoring.models`. |
| `ActionSpec`, `ConditionSpec`, `ConstraintSpec`, `BindingSpec`, `FieldSpec`, `ConditionVisual` | Metadata describing how a primitive is presented, edited and built. |
| `register_action_spec`, `register_condition_spec`, `register_constraint_spec`, `register_binding_spec` | Add a primitive; the GUI, validation and the compiler pick it up with no template change. |
| `validate_document` -> `ValidationReport` | Metadata-driven validation; errors block export, warnings do not. A scenario id whose exported package would be the framework's own, or that names a built-in scenario, is an error; one whose package another id already has is only a warning here, so the scenario still runs, and `export_package` refuses it ([The scenario id names the package](scenario_editor.md#the-scenario-id-names-the-package)). |
| `compile_document` -> `CompiledScenario` | Resolve entity ids to CARLA roles and type-check parameters, without importing CARLA. |
| `authoring.builders` | Factories that turn a compiled plan into the framework's own `BaseAction` / `BaseCondition`. Imports CARLA lazily. |
| `build_scenario_config`, `dump_scenario_config` | Render a document as the framework's Hydra scenario config, including a `sweep` section the existing sweeper understands. |
| `export_package` -> `ExportResult` | Write a reproducible Scenario Package and the wheelhouse built from it; raises `PackageExportError` (leaving nothing behind) when locking, verification or the wheelhouse fails. |
| `build_wheelhouse` -> `Wheelhouse` | Resolve a locked package's whole dependency graph into wheels that `pip install --no-index --find-links` can install with no uv, git or network; raises `WheelhouseError`. |
| `DraftStore`, `Draft`, `load_document`, `save_document` | YAML persistence for drafts and exported documents. |
| `authoring.document_migrations.migrate_document`, `DocumentFormatError` | Bring a document written in an older format (`version`, `DOCUMENT_FORMAT_VERSION`) to the current one; `ScenarioDocument` reads every document through it and refuses a newer format ([Document formats](scenario_editor.md#document-formats)). `authoring.models.read_document` validates a document as `ScenarioDocument.model_validate` does, but raises the `DocumentFormatError` of a newer format itself, where pydantic would wrap it into a `ValidationError`; `load_document` reads through it. |
| `authoring.package_upgrade.upgrade_package`, `PackageUpgradeError` | Upgrade an exported Scenario Package to the installed framework: migrate its document, export it again, and replace only the files the export generates ([Upgrading an exported package](scenario_editor.md#upgrading-an-exported-package)). |
| `authoring.run_comparison.compare_runs`, `RunComparison` | Compare two runs of a scenario (before and after an upgrade): the verdict, the conditions and when they held, the actors' paths and when they appeared and were gone, and the props, within tolerance ([Checking that the upgrade kept the scenario](scenario_editor.md#checking-that-the-upgrade-kept-the-scenario)). |
| `new_document`, `blank_document` | Starter documents. |
| `authoring.editor_schema.editor_schema` | The schema the web Scenario Editor generates its forms from: the document's JSON Schema and every registered action, condition, constraint and binding with all of its `FieldSpec` metadata (`scenario-document schema`). |

## Declarative runtime (`autoware_carla_scenario.declarative`)

| Symbol | Description |
|--------|-------------|
| `DeclarativeScenario` | A `BaseScenario` whose content comes from a `ScenarioDocument`. A document passed as `document=` is copied, so the run's overrides never change the caller's object. Registers the same pre/post-tick actions and pass/fail conditions a hand-written scenario would. Imports CARLA. |
| `DeclarativeScenarioConfig` | Hydra config group: `document_path`, `timeout_seconds`, `spawn_overrides` (the addressable per-entity spawn keys a sweep drives, `<entity>.lanelet_id` and `<entity>.s`; any other field is refused before the run, naming its key), `param_overrides`, and `route` (a logical scenario's route match, as `scenario-expand` writes it). |

## Utilities (`autoware_carla_scenario.utils`)

Pure helpers, imported by module path: nothing is re-exported from
`autoware_carla_scenario.utils` itself. Each takes the map it reads as its first
argument; the forms above, in `autoware_carla_scenario.coordinate`, read the
loaded maps from `MapManager` instead.

| Symbol | Description |
|--------|-------------|
| `utils.traffic_light`: `lanelet2_traffic_light_id_to_opendrive_controller_id(road_network, lanelet2_tl_id)`, `get_signal_ids_for_controller(road_network, controller_id)` | The traffic-light ID translations, on a given OpenDRIVE road network. |
| `utils.stop_line`: `get_stop_line_linestrings(lanelet_map, lanelet_id)` | A lanelet's stop lines, on a given Lanelet2 map. |

## CLI entry points

Defined in `pyproject.toml`'s `[project.scripts]`, in that order:

| Command | Module | Description |
|---------|--------|-------------|
| `scenario` | `autoware_carla_scenario.examples.run:main` | Run scenarios in CARLA (Hydra). See [Usage](usage.md#scenario-scenario-runner). |
| `scenario-expand` | `autoware_carla_scenario.examples.expand:main` | Print the concrete scenarios of a scenario as JSON, without running anything. See [Logical Scenarios](logical_scenarios.md). |
| `scenario-check` | `autoware_carla_scenario.typecheck.cli:main` | Type-check scenarios with ty without running them (the static check the runner makes before a run). See [Static Check](typecheck.md). |
| `scenario-coverage` | `autoware_carla_scenario.coverage.report:main` | Merge the coverage files of scenario runs into an ODD/scenario coverage report. See [Coverage](coverage.md). |
| `scenario-gate` | `autoware_carla_scenario.gate.evaluate:main` | Judge logical scenarios' gates (runs, success rate, coverage, trajectory consistency) from their runs' gate records. See [Gates](gate.md#judging-scenario-gate). |
| `scenario-difftest` | `autoware_carla_scenario.difftest.cli:main` | Run the same cases with two versions of a scenario package on mini-carla and compare their runs case by case. See [Difftests](difftest.md). |
| `scenario-slurm` | `autoware_carla_scenario.slurm.cli:main` | Follow, collect, resubmit or cancel a batch run with `launcher=slurm`. See [SLURM](slurm.md#following-collecting-resubmitting). |
| `scenario-flyte` | `autoware_carla_scenario.flyte.cli:main` | List, run, collect or resubmit the tasks of a batch prepared with `launcher=flyte`. See [Flyte](flyte.md#scenario-flyte). |
| `scenario-odd` | `autoware_carla_scenario.odd.cli:main` | Check an ODD (Python with ty, or OpenODD YAML) and show its buckets. See [ODD](odd.md#checking-an-odd). |
| `scenario-new` | `autoware_carla_scenario.scaffold.generator:main` | Generate a standalone scenario package. See [Tutorial](tutorial.md). |
| `scenario-setup` | `autoware_carla_scenario.carla_install:main` | Download a CARLA server (CARLA 1.0 by default) for the runner to launch. See [Installation](installation.md). |
| `detect-no-3d-model` | `autoware_carla_scenario.tools.detect_no_3d_model_lanelets:main` | Detect lanelets without a matching 3D ground model in CARLA. See [Usage](usage.md#detect-no-3d-model-3d-model-detection). |
| `scenario-document` | `autoware_carla_scenario.authoring.document_cli:main` | Validate, compile, migrate or export a Scenario IR document (the web Scenario Editor's YAML), upgrade an exported package, compare two runs, or write the editor's schema. See [Usage](usage.md#scenario-document-scenario-documents). |
| `scenario-agent` | `autoware_carla_scenario.agent.cli:main` | Install the scenario-writing skills into Claude Code or Codex, in the Git repository holding the working directory, and start the agent; needs the `agent` extra. See [Writing Scenarios with a Coding Agent](coding_agents.md). |
| `scenario-editor-mcp` | `autoware_carla_scenario.agent.editor_bridge:main` | The MCP server (stdio) that connects a coding agent to the web Scenario Editor open in a browser, relaying its tool calls to the page over a WebSocket on 127.0.0.1; `scenario-agent --editor` starts it; needs the `agent` extra. See [Writing Scenarios with a Coding Agent](coding_agents.md#with-the-web-scenario-editor). |
| `scenario-hils` | `autoware_carla_scenario.hils.cli:main` | Stream a run's ego to devices under test (CAN, GNSS, LiDAR, cameras); hilspy comes with the package (the `hils` extra adds nothing). See [HILS Bridge](hils.md). |
| `scenario-t4scene` | `autoware_carla_scenario.t4_scene.__main__:main` | Write runs' trajectory logs as T4Scenes (tier4/T4Scene). See [T4 Scene](t4_scene.md). |
| `scenario-wosac` | `autoware_carla_scenario.wosac.__main__:main` | Write runs' trajectory logs as Waymo Open Sim Agents Challenge rollouts, and pack them by scenario as a submission. See [WOSAC Rollouts](wosac.md). |
| `scenario-video` | `autoware_carla_scenario.trajectory_video:main` | Draw runs' trajectory logs as bird's-eye MP4 videos; needs `ffmpeg`. See [Usage](usage.md#as-a-video). |

The `scenario` command also exposes Python-level helpers for downstream
packages, in `autoware_carla_scenario.examples.run` unless noted:

| Symbol | Description |
|--------|-------------|
| `register_scenario(name, scenario_cls, config_cls)` | Register a built-in-style scenario class under a Hydra `scenario.name`. Lives in `autoware_carla_scenario.registry` (and the top-level package), not `examples.run`. |
| `register_scenario_builder(name, builder)` | Register a custom builder when the constructor signature differs. Lives in `autoware_carla_scenario.registry` (and the top-level package), not `examples.run`. |
| `register_scenario_document(name, loader)` / `get_scenario_document(name)` | Register (after its builder) how to load the Scenario IR document a declarative scenario runs, and load it; a run checks its map against the document's before anything starts. Live in `autoware_carla_scenario.registry` (and the top-level package), not `examples.run`. |
| `get_scenario_registry()` | Return a copy of the registry. |
| `build_ego_and_spawn(cfg)` | Build `(EgoConfig, Lanelet2Pose, GroundProjectionConfig)` from a resolved Hydra config. |
| `build_scenario(cfg, *, build_scenario_fn=None)` | Look up the registered builder and instantiate the scenario. |
| `run_scenario(cfg, ...)` / `run_scenario_with_queue(...)` / `run_batch(...)` / `main()` | Programmatic execution paths used by Hydra and the glob batch dispatcher. |
