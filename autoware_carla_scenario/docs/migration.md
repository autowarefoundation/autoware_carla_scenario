# Migrating

## A lane-frame condition from a road user measures along its route

`entity_distance`, `ttc` and `time_headway` with `measure: lane`, measured
from an entity a trajectory run moves along a path (`routing` in `follow` or
`position` mode, a lane change) or a paced `driver` routing, now measure
along that path: OpenSCENARIO's `assignedRoute` helping route
([trajectory.md](trajectory.md#along-the-subjects-route)). Inside a
junction, and to a target on a lane crossing the subject's or in the
oncoming lane beside it, the lane chain read nothing (or the distance round
the junction's connecting roads); the route says which way the subject goes,
so these are now measured.

- **Check** a fail rule from such a road user that relied on never firing
  there: an oncoming road user's lateral gate and TTC now measure the ego
  beside its path. A lateral distance without `edge_to_edge` is between the
  centres (a lane's width for one in the next lane).

## An ssv2 entity whose every add is left out is left out

An entity that an ssv2 storyboard brings in during the run with an
`AddEntityAction`, and that its init does not place, stayed in the document
on no lanelet when every such add was left out -- its trigger too large or
over the document's budget, waiting on a condition the document cannot
write, or the add itself not translated. The document then failed
validation (`A fixed spawn needs a positive lanelet ID.`), with the entity's
own actions, a teleport or delete of it, and what was placed against it
still written. The entity is now left out with an error (`left out: the
storyboard adds it during the run, but the document writes no action that
adds it`), and so is each action, `exitSuccess`, `exitFailure` and stop
trigger that names it, and what waits on that (`left out: npc_tp names
entity 'late', which the document leaves out`): ssv2 never has it in the
scene either (#4702). The importer's own behaviour for it -- its default
speed, its following -- goes with it unsaid. A document whose every add is
written converts as before.

What to do:

- **Write the add** the error says is left out: shorten its trigger, or
  wait on what the document can write.

## An ssv2 trigger too large to write is left out

A condition an ssv2 trigger repeats -- on both its edges, or waited on twice
in one condition group -- is written out in the document wherever it is, so
a chain of checks or flags that waits on each link so can double its trigger
or more a link, well within the depth the import carries. Writing such a
document ran out of memory (a `MemoryError`, or a `PanicException` from
pydantic), or took minutes and gigabytes: converting and writing a document
takes some 0.17 ms and 5.7 KB a condition. An action, an `exitSuccess` or
`exitFailure`, or the storyboard's stop trigger whose trigger would be
written out as more than 200 000 conditions is now left out with an error
instead (`left out: a trigger written out as 4882811 conditions, more than
200000`), in a second (#4702). So is one that would bring the document's
triggers, together, past 500 000 conditions: nine triggers of 196 000 each
ran out of memory all the same. The storyboard's stop trigger and its
`exitSuccess` and `exitFailure` are counted first, then its actions in the
storyboard's order, so a document too large keeps its ends and leaves out
its later actions (`left out: a trigger of npc written out as 195311
conditions, which would bring the document's triggers to 585936, more than
500000`); one that still fits after them is written. What is left out stays
out, and what waits on it, link by link, is left out with it (`the state of
action 'cc', which the document has no action for`), though the room that
frees might now fit it: the translation settles, and says what it left out.
An end is counted before the action it waits on, so an `exitSuccess` that
takes the room of that action leaves it out, and is then left out itself,
waiting on an action the document does not write. Whatever the translation
settles on, the document names only actions it writes: anything else that
names one it does not is left out too (`left out: npc_k1 waits on action
'npc_k2', which the document does not write`). No storyboard of the tests
comes near either: the largest writes 9 conditions. A chain of checks, each
on the next's rising edge, comes to 196 603 at 14 links.

An action left out once a long chain of flags is learned -- too large, or
one the document has none of -- now says so. Its storyboard used to settle
on what the eighth pass learned, and say instead that the chain's first flag
was not set (`a parameter condition on $f0, which is not set as a flag`).

What to do:

- **Shorten the chain** an action's trigger is left out for: wait on each
  link once, on one edge, or on a time.
- **Wait on fewer of them**: a document that is too large leaves out its
  later actions; have fewer events wait on the longest chain.

## A junction loop is no `u_turn`; a U-turn prefers the road's own other way

A path through a junction is a `u_turn` now only when its heading turns by
at least 165 degrees both summed along it and net, straight from the end of
the lane into it to the start of the lane it leads onto: the net change must
be at least 150 degrees (165 less `U_TURN_NET_TOLERANCE_DEG`, 15), so the
path ends within 30 degrees of antiparallel (#4691;
[Turning round in a junction](trajectory.md#turning-round-in-a-junction-turn-at-junction-u_turn)).

- **A loop is classed by its tags again.** A 270-degree cloverleaf ramp, a
  whole-turn loop, or a centreline backtracking along itself summed 165
  degrees or more and was a `u_turn`; it is now `left`, `right` or
  `straight` by its `turn_direction` tags, as before #3608, and an ego route
  may take it. Nothing changes on the fixture map: its one path that turns
  round, the car-park loop onto 3002020, turns 176 degrees and is still a
  `u_turn`.
- **The ego's way is refused only for the exit the route takes.** A way
  through a junction that turns round onto one successor, but not onto the
  one the route goes on along, is no longer refused; a route ending in the
  junction is still refused if the way turns round onto any of them.
- **A Turn at Junction `u_turn` takes the road's own other way first.** Of
  several paths that turn round, it takes one onto a lane running back
  beside the approach lane, on the side its opposite traffic keeps to,
  before a shorter side road forking back; the shortest only when none does.
- **Refusals read differently.** A laid turn's refusal names the lane as
  "lanelet N, the lane beside the end of the approach lane (lanelet M)",
  adds "a road forking back" only for a lane 135 degrees or more off the
  approach lane, and names a loop as one; code matching the old messages
  needs updating.

## An entity distance can be measured across the lane

`entity_distance` with `measure: lane` and `distance_type: LATERAL`
(`EntityDistanceCondition(coordinate_system=LANE, distance_type=LATERAL)`)
used to be refused, by the validator and when the condition was built. It is
now measured: how far the target is across the subject's lane, the
difference of their offsets from its centreline, signed to the lane's left
with `signed` and between the boxes with `edge_to_edge`, where the lane is
unambiguous -- not where lanelets overlap and disagree, as in a junction, at
its exit or at a fork's start, nor for an entity facing along no lane where
it is, as a pedestrian crossing the road ([trajectory.md](trajectory.md)). An ssv2 lateral `RelativeDistanceCondition`
in the `lane` coordinate system, which the import left out as unsupported,
now imports as a condition that runs (#4524), as the longitudinal one does:
with no `routingAlgorithm` signed and `in_its_lane` (only a target in the
subject's lane itself, as ssv2 routes it without lane changes), with
another unsigned in the lane or a lane beside, warned. `in_its_lane` across
the lane measures only a target in the subject's lane, not one beside it.

- **Nothing to change** in a document that validated before: the
  combination was never accepted. Re-import an ssv2 scenario to gain the
  condition it lost.

## A path through a junction that turns round is a `u_turn`

A junction path's `turn` and a crossing pose's, a `cross:` anchor's and a
Set Traffic Signal card's `route_turn` take `u_turn`, and the Turn at
Junction card's `direction` too (#3608): another vehicle turns round in the
junction, through a U-turn lanelet the map has, else along a turn laid from
the end of its approach lane
([Turning round in a junction](trajectory.md#turning-round-in-a-junction-turn-at-junction-u_turn)).

- **A path that turns round is no longer `left` or `right`.** A path
  through a junction whose heading turns by at least 165 degrees
  (`U_TURN_MIN_DEG`), from the end of the lane leading into it to the start
  of the lane it leads onto, is classed `u_turn`, whatever its
  `turn_direction` tag says and whichever road it leads onto (a U-turn
  lanelet across any median, a hairpin onto a frontage road, a side road
  forking back that sharply): `paths: [{turn: left}]`, a crossing pose's
  `turn: left` and `route_turn: left` no longer pick it (name `u_turn`),
  and the ego's way through a junction is never one, with any `turn`. A
  path turning less is unchanged. On the fixture map one path turns round:
  the car-park loop from lanelet 3002092 through 3002001 and 3002006 onto
  3002020 (176 degrees). It is a `u_turn` now, not `right`: the one ego route
  through it no longer matches `turn: right` or `turn: any`, and crossing
  paths entering there are `u_turn` rather than `right`.
- **The ego does not turn round**: `turn: u_turn` on a junction segment, and
  a Turn at Junction card with `direction: u_turn` on the ego, are refused
  with a message saying so.
- **The Turn at Junction card has three more fields**, `speed_ms` (default
  3), `radius_m` (default empty) and `distance_after_m` (default 10), which
  only a U-turn reads (a left, right or straight card ignores them, and
  does not check their bounds); `TurnAction` takes `speed`, `radius` and
  `distance_after`. A card written before is unchanged.
- **`TurnDirection` has a `U_TURN` member**, which no traffic backend's
  `turn_at_junction` takes (a `ValueError` saying so, from
  `traffic.base.refuse_u_turn`): code that maps every member
  to something of its own has one more to map.

## An ssv2 import waits on what a storyboard's flags and checks wait on now

The ssv2 importer translates the storyboard in passes, each reading what
the pass before learned of elements the storyboard comes to later. Four
kinds of storyboard import differently (#4527):

- A `ParameterCondition` on a flag set by a `ParameterSetAction` reads the
  setting event's trigger as the storyboard has it. Where that trigger waits
  on an element further on (`R` waits on `$flag`, set by `S` on action `x`
  or at 1 s, `x` later), the condition used to read it as the first pass
  made it, without that element (`sticky(time>1)`).
- The same for a check (an event that runs no command): a condition on it
  used to read its trigger from the first pass, without what comes later.
- A chain of events each waiting on the next, longer than eight links, is
  made whole: the import used to stop after eight passes, a link each, and
  leave the first events out (`the event cannot start in the document`).
- A condition on a SpeedAction whose id an earlier pass gave to another
  action (two actions of the same name, the first waiting on one further
  on) waits on that action: it used to wait for the actor to reach the
  other action's target speed.

A flag or check that waits on itself (a check on `$flag` whose setter waits
on that check) still reads as it did, as does everything else.

A chain of checks or flags, each waiting on the one before, nests each
trigger in the next, two levels deeper a link. Past the depth the
conversion can copy (121 conditions at Python's default recursion limit,
which 58 links of checks reach; nine before #4702) the import used to stop with a
`RecursionError`: for a chain of ten backward links, and now for forward
ones too, since the import makes them whole. Such a condition group is now
left out with an error instead (`condition group left out: the state of
event 'c60', a check whose trigger nests more than 121 conditions deep`), and
so are the events that can then no longer start.

What to do:

- **Re-import** an ssv2 scenario of these shapes to get the new triggers;
  one imported before keeps the old ones.
- **Shorten a chain** that is cut: wait on an earlier link, or on a time,
  rather than on the whole chain.

## A construction zone card's side takes offside

A `construction_zone` or `urban_construction_zone` card's `side`, and the
sweep's `adjacent` binding's, now take `offside` as another name for
`opposite`, as every other placement's `side` does (#3783). Document
validation used to refuse `side: offside` on these, in the framework and in
the Scenario Editor, though `ConstructionSettings` read it as `opposite`. The
card's select still offers `opposite`, and shows an `offside` the document
holds as it; the editor schema lists it in the option's `aliases`.

- **Nothing to migrate**: the new word is additive. Every value accepted
  before (`left`, `right`, `kerb`, `opposite`) means what it did, and a
  refused one is refused with the same message.

## An ssv2 import reads a walker's limits, a catalog's kind and a whole delay

Three kinds of ssv2 scenario import differently (#4528):

- A pedestrian's bounds are the limits ssv2 holds the walker to, its
  controller's `maxDeceleration`, `maxAcceleration` and `maxSpeed`
  properties (a catalog controller's with its entry's parameters and the
  reference's assignments). `pedestrian_decel_max_mps2` used to be ssv2's
  default, 10 m/s², whatever the controller said; it is now the hardest
  `maxDeceleration` (10 m/s² for a walker that gives none, or gives `INF` or
  a negative one). A `pedestrian_accel_max_mps2` is added where a controller
  gives `maxAcceleration`, and `pedestrian_lateral_speed_max_mps` is held to
  the largest `maxSpeed`. A scenario whose walkers' controllers give none of
  these imports as before. A `ScenarioModifier` or distribution that varies
  one of these properties now makes one document per case, as a variation
  read where the document writes no expression does.
- An entity from a catalog entry that is not found used to be taken for a
  pedestrian, prop or vehicle by words in the catalog's and the entry's
  names, with a note. Where a catalog of that name was read, it now has the
  kind of that catalog's other entries; otherwise it is still guessed by the
  names, now with a warning.
- A delay on a `SimulationTimeCondition` whose threshold is a parameter or
  an expression is added to it as written: it used to be rounded to six
  significant digits (`delay: 0.1234567` on `$t0` was `${t0 + 0.123457}`,
  now `${t0 + 0.1234567}`).
- An ego whose controller names Autoware or sets `isEgo` through a
  parameter (inline, or a catalog entry's, with the reference's
  assignments) is now driven by Autoware (`driven_by`): the parameter used
  to be compared as written, so such an ego was not.

What to do:

- **Re-import** an ssv2 scenario whose walkers' controllers give those
  properties, whose catalog entries were not found, or whose time
  conditions are delayed by such a delay, to get the new bounds, kinds and
  times; one imported before keeps the old ones.
- **Give the catalog** (`--package`, `--catalog`) where an import warns
  `taken for a ... by its catalog entry's name`, to have the kind read from
  it. The warning, a note before, is printed with `-q`; `--strict` does not
  count it.

## A time to collision along the road can be measured between the boxes

`ttc` with `measure: lane` and `edge_to_edge: true`
(`TimeToCollisionCondition(coordinate_system=LANE, edge_to_edge=True)`) used to
be refused, by the validator and when the condition was built. It is now
measured: the distance along the road less each box's reach along the way the
subject faces, zero while the two overlap, as an `entity_distance` measures it
there, over the closing speed along the road, which is unchanged. Overlapping
boxes that are closing read 0 s. An ssv2 free-space
`TimeToCollisionCondition` in the `lane` coordinate system, which imported as
a card that did not validate, now imports as one that runs (#4665).

- **Nothing to change** in a document that validated before: the combination
  was never accepted.

## An ssv2 import places relative lane positions as the framework does

scenario_simulator_v2 does not implement `RelativeLanePosition`; the importer
accepts it as an extension. It used to walk one itself: `dLane` lanes across
from the reference entity's lanelet first, then `ds` along that lane, taking
the first lanelet that follows (or precedes) past a lanelet's end. It now
resolves one as OpenSCENARIO 1.x and the framework's `relative_lane_pose` do,
with the framework's lanelet helpers
(`trajectory.relative_lane.advance_along_lane` and `shift_lanes`): `ds` along
the reference entity's lane first, then `dLane` lanes across, abreast of the
point that comes to. Past a lanelet's end it takes the lanelet tagged
`turn_direction: straight`, else the first, consistent with the route straight
on the importer already gave a vehicle with no route (#4526). A pedestrian's
default walk takes that lanelet at a fork too, and a world position is put on
the lanelet the framework puts it on.

- **Re-import** an ssv2 scenario with a `RelativeLanePosition` whose `ds`
  runs past a fork or a merge, or with a `dLane`, to get the new place; one
  imported before keeps the old. The scenarios in the test data and the
  parity suite convert as before. On the Nishishinjuku map, from the start,
  middle and end of every road lanelet with `ds` of ±20, ±60 and ±120 m:
  - with no `dLane`, 674 of the 13,812 positions placed both ways move
    (median 19 m, up to 178 m: the other branch of a fork or a merge), and
    139 are placed one way only;
  - with `dLane` ±1, where the lane change is now made at the end of `ds`
    rather than at its start, 5,187 of the 7,016 positions placed both ways
    move by more than 1 cm, and 1,172 by more than 1 m (median 5.2 m; 472
    by more than 20 m);
  - of the `dLane` ±1 positions placed one way only, 4,348 that the import
    refused before are now placed, and 2,415 placed before are now refused
    as unsupported, mostly where `ds` ends on a junction lanelet, which has
    no lane beside it. A position whose straight branch dead-ends on the map
    can newly be refused too: from lanelet 3002136 the way straight on runs
    into 3002037, where the lane ends.

## An ssv2 import's Axles turn the ego as the front axle steers

Without a `vehicle_info`, the ssv2 import used to give the ego's
`specified_vehicle.minimum_turning_radius_m` from its `Axles` as
`wheelbase / sin(maxSteering)`, the front axle's centre's circle, which a
preview reads as the outer front wheel's, so the preview's driver turned
tighter than the axles steer (and at a large `maxSteering` raised
`NoEgoTurning`). It is now the outer front wheel's centre's,
`hypot(wheelbase, wheelbase / tan(maxSteering) + trackWidth / 2)` with the
front axle's `trackWidth`, as a `vehicle_info` gives it, so a preview turns
with a curvature of `tan(maxSteering) / wheelbase` (#4671). A front axle
without a usable (positive) `trackWidth` now keeps the ego's box and
wheelbase, with a warning, and gives no track and no radius; it used to drop
the ego's specification whole.

- **Re-import** an ssv2 scenario to get the new radius; one imported before
  keeps the old, tighter-driven number.

## An ssv2 import's vehicle_info turns the ego as Autoware's vehicle model

`--vehicle-info` (the ssv2 import's `vehicle_info` option) used to give the
ego's `specified_vehicle.minimum_turning_radius_m` as
`wheel_base / sin(max_steer_angle)`, the front axle's centre's circle, which a
preview reads as the outer front wheel's. It is now the outer front wheel's
centre's, with the rear axle's centre on a circle of
`wheel_base / tan(max_steer_angle)`, as Autoware's bicycle model steers, so a
preview's driver turns as tight as Autoware's vehicle model and no tighter
(#4644). `import-t4scene` takes the same file (`--vehicle-info`).

- **Re-import** an ssv2 scenario imported with a `vehicle_info` to get the
  new radius; one imported before keeps the old, tighter-driven number.

## An entity distance along the road can be measured between the boxes

`entity_distance` with `measure: lane` and `edge_to_edge: true`
(`EntityDistanceCondition(coordinate_system=LANE, edge_to_edge=True)`) used to
be refused, by the validator and when the condition was built. It is now
measured: the distance along the road less each box's reach along the way the
subject faces, zero while the two overlap, keeping its side with `signed`, as
`relative_clearance`'s `free_space` measures it. An ssv2 free-space
`RelativeDistanceCondition` in the `lane` coordinate system, which imported as
a card that did not validate, now imports as one that runs (#4661).

- **Nothing to change** in a document that validated before: the combination
  was never accepted.

## To 37.0.0: a crash report is sent as an outline

With `SCENARIO_CRASH_REPORT_DSN` set, a crash report used to be sent whole,
with whatever looked like a secret filtered out of its text. That filter could
not find every secret, and is gone: the server now gets only the exceptions'
types, where each frame is, versions and the keys of the overrides
([What is sent](crash_reports.md#what-is-sent)). Without a DSN nothing was
sent, and nothing is.

- **On the server**: the log, the exception's message, local variables, the
  config, `repro.sh` and the other files are no longer there. Read them in the
  report on the machine that ran the case, whose directory's name ends with
  the first eight characters of the event's id.
- **`SCENARIO_CRASH_REPORT_SEND_ITEMS`** now only says whether the installed
  packages are sent (`none`: they are not). Any other item named in it is
  warned about, and not sent.
- **On disk**: `event.json` and `config.yaml` used to be filtered too, and now
  hold every value as it was, as `log.txt`, `context.json` and `repro.sh`
  already did. The credentials of URLs are still redacted. Read a report
  before you hand it to someone.

## To 34.0.0: the driver policy gets the map by default

`driver.map_dir` unset (`null`, the default) used to write no map, so a
driver policy (`ego.entity=carla_driver`) got no `map_id` and no traffic
lights in `CarlaRendererData` unless the run named a directory. It now writes
the world's map to the user's cache,
`$XDG_CACHE_HOME/autoware_carla_scenario/driver_maps` (or
`~/.cache/autoware_carla_scenario/driver_maps`), and sends the lights; a
policy the run serves (`driver.policy`) is given that directory as its
`map_dir` unless it names its own ([The map, as files](driver_interface.md#the-map-as-files)).
A policy that reads the lights now sees them, so it may stop at red lights
it used to drive through. roadgen, which writes the map, is now a dependency
of the package (on Linux x86_64 and aarch64, as the CARLA client); the `map`
extra still resolves and adds nothing.

- **Keeping the old behaviour**: set `driver.map_dir: false` (or
  `driver.map_dir=false` on the command line): no map, no lights.
- **A directory of your own**: `driver.map_dir: /shared/maps` works as
  before. `driver.lanelet2_path` and `driver.t4_scene` no longer need it set;
  they refuse only `false`.
- **A map that cannot be converted** now fails the run that uses the
  default, with the error and `driver.map_dir=false` named. Where roadgen is
  not installed (Pyodide, the editor's preview), the default writes no map,
  as before, and says so once.

## To 32.0.0: the viewer and the server-rendered editor are removed

The result viewer (`viewer`, `autoware_carla_scenario.ui`) and the
server-rendered Scenario Editor (`scenario-editor`,
`autoware_carla_scenario.editor`) are gone, with the FastAPI, Starlette,
Uvicorn and python-multipart dependencies they needed. Nothing in the
framework started either, and the variables only they read (`VIEWER_*`,
and `SCENARIO_EDITOR_HOST`, `_PORT`, `_EXPORT_DIR`, `_MAP_ROOTS` and
`_MAP_VIEWER`) do nothing now.

- **Authoring scenarios**: the [Scenario Editor](scenario_editor.md) is now a
  static web app, served with the documentation at `/editor/`; nothing has
  to be installed or started to use it. It opens and saves the same Scenario
  IR YAML as before, so drafts and the `document.yaml` of an exported package
  open in it unchanged.
- **Checking and exporting a document**: the framework stays the authority on
  what a document means. `scenario-document validate DOC.yaml` runs the
  validator (exit status 1 on an error), `scenario-document export DOC.yaml
  -o DIR` writes the Scenario Package and its wheelhouse as the old editor's
  *Export* did (`-o NAME.zip` writes the wheelhouse as the archive the old
  editor handed back), and `scenario-document compile DOC.yaml` prints the
  Hydra config the document runs as
  ([Usage](usage.md#scenario-document-scenario-documents)).
- **Looking at results**: read a run's `*_result.json` and watch its Rerun
  recording ([Seeing a run](usage.md#seeing-a-run)); judge a set of runs with
  `scenario-gate` and merge their coverage with `scenario-coverage`. A SLURM
  batch is followed, collected, resubmitted and cancelled with
  `scenario-slurm` ([SLURM](slurm.md)), a Flyte batch with `scenario-flyte`.
  `scenario-expand` resolves a sweep without CARLA, as the viewer's run panel
  did.
- **Code importing the viewer's helpers**: what the difftest and the sweeper
  still need moved to `autoware_carla_scenario.run_results` (`case_paths`,
  `cases`, `comparison`: a session's case files, a batch's stamp, a case's
  outcome and key) and `autoware_carla_scenario.hydra_override`
  (`quote_value`, which was `ui.slurm_options._quote`). The rest -- the
  scanner, the runner, the sweep resolver, the result models, the drive
  metrics, the SLURM panel's helpers, `slurm.queue.availability` and
  `partitions`, `authoring.registry.is_checked`, `web_guard`, `web_origin` and
  `serve_cli.add_bind_arguments` -- is removed with them.

## A sweep's ODD samples go with the same cases whatever order its keys are in

`sweep.odd_sample` gave its drawn cases the sweep's other cases -- a grid's
combinations, lanelet cases, route matches -- in turn, in the order the sweep
wrote them, so the same sweep with two grid keys swapped gave some
combinations another ODD sample (#4623). The samples now go with the cases in
a canonical order: each case's overrides sorted by key, then value (a number
by its value), and the cases sorted by them ([Sampling scenarios from the
ODD](odd.md#sampling-scenarios-from-the-odd)). So a case gets the same sample
whatever order the sweep's keys are in. The samples drawn for a seed are as
before, and so is the order the cases run in (a `sweep.case_index` still
picks the same case), but a sweep whose cases are not written in that order
-- a grid whose first key is not the first in sorted order, or whose values
are not ascending -- pairs them otherwise. That is most sweeps that combine a grid with lanelet
cases or route matches: their `ego.*` overrides sort before `scenario.*`, so
the canonical order groups them by lanelet or spawn rather than by grid
combination.

- **`count` short of the cases**: the cases that run are the first in the
  canonical order, in the order the sweep writes them.
- **Where the map decides some of the ODD's attributes**: a drawn case that
  fits several cases equally well takes the first of them in the canonical
  order.
- Re-run a sweep whose pairs you compare with earlier results. Don't
  `--resume-from` a batch started before the upgrade into a new directory: it
  goes by case index alone, so it would mix the two pairings
  (`--resume-into` compares each case's overrides and refuses).

## The STL driver holds a low velocity limit from above

`stl_driver`'s `makes_progress` no longer pays for distance past what the
target speed allows: holding it over the horizon, or, above it, slowing down
to it as `speed_limit`'s reference does (`stl_driver/docs/RULES.md`,
`makes_progress`; #3631). Under a low velocity limit -- a `set_speed` card's
`velocity_limit_mps` -- the ego used to settle about 1 m/s over it, from
either side: at 2 m/s, about 3 m/s from 12 m/s and 3.1
from rest (in the core's closed loop). It now settles within the 0.5 m/s
tolerance from either side.

- **A run with a `set_speed` card** drives nearer the speed set, and, at a
  low one, reaches a given point later; a criterion timed on the old, faster ego
  may need its time loosened.
- **Cruising with no velocity limit** is unchanged: the distance asked for
  there leaves the surplus saturated well within what the target allows.
  No setting changed.

## The road ahead along the ego's lane ends at the horizon, one point more

The route sent to the policy runs from level with the rig out to and
including `driver.route_horizon_m`, a point every
`driver.route_resolution_m`, however it is made, wherever the road goes
that far (#3092; [the driver interface](driver_interface.md)). Along a route
line, and past its end, it mostly already did (but see below); the plain walk along the ego's lane, used without a
`route_to` the map can draw, stopped a step short: at the defaults (80 m,
2 m) it sent 40 points, the last at 78 m, and now sends 41, the last at
80 m, as the other paths do.

- **Policies**: one that reads the route by count (a fixed-size input) gets
  one more point along the ego's lane; one that reads it as a polyline sees
  one step more road. The STL driver reads it as a polyline.
- **Horizons that are not a whole number of steps**: the road walked on past
  a route line's end could end up to a step past the horizon (at 81 m, 2 m
  steps: 82 m); it now ends at the last whole step within it (80 m), as the
  lane walk does.
- **An ego within a step before a route line's end**: the end was sent as a
  point of its own, off the step grid, and the horizon walked from it (at
  80 m, 2 m steps: 42 points, the last at 81 m); the points now keep the
  grid from the rig, 41 to 80 m.

## `driver.actor_horizon_m` defaults to 300 m

The road users a policy is told of (`renderer_data.actors`) are now those
within 300 m of the ego by default, not 150 m
([Reporting only what the sensors see](driver_interface.md#reporting-only-what-the-sensors-see)),
and a policy the run serves itself (`driver.policy`) is lent the range
(`lend_actor_range`). The STL driver no longer takes road beyond it for
empty: it holds a pass while the way round needs to see farther
(`stl_driver/docs/RULES.md`, passing; #3721). On a 50 km/h road that is
about 228 m from just behind a parked car, and about 268 m from where the
ego stops to wait for the pass: 150 m never covered either.

- **A run on the defaults** reports road users out to 300 m. Only the actor
  filter reads the horizon: the payload can hold more of them, and a policy
  sees traffic, and oncoming cars in particular, sooner. The scenario hash
  leaves `driver` out, so hashes are unchanged.
- **To keep the old reach**, set `driver.actor_horizon_m: 150.0`. The STL
  driver then holds most passes on roads faster than about 27 km/h, where
  it used to set out blind to a car beyond 150 m.
- **With `driver.actor_sensors`**, the range lent is the longest range of a
  sensor whose view takes in straight ahead, capped by `actor_horizon_m`,
  and 0 when none does (the STL driver then never passes). The horizon
  still caps what the sensors report.
- **A policy served in a process of its own** is lent nothing, as before:
  the egodriver contract carries no range.

## `crime_a_lat_req_mps2` and `crime_stn` read the road user's lateral offset and motion

`crime_a_lat_req_mps2` (CriMe's ALatReq), and `crime_stn` derived from it,
depended on TTC and the two road users' widths alone: CriMe 0.4 measures the
lateral distance from the ego to itself, and the worker's turned frame
zeroed the lateral velocity and acceleration (#3404). The worker now
computes the formula CriMe cites (Jansson 2005, Sec. 5.3.8) with the other
road user's offset from the ego and the lateral velocity and acceleration
across the lane ([CommonRoad metrics](metrics.md#commonroad-metrics)), so
the values change wherever the road user ahead is off the ego's line or
moving across the lane.

- **Off-centre**: a car stopped 30 m ahead of an ego at 10 m/s (TTC 2.55 s)
  reads 0.55 m/s^2 centred, as before, but 0.18 m/s^2 1.2 m to either side
  (it was 0.55): the ego steers clear on the near side.
- **Moving across the lane**: drifting right at 0.3 m/s, the same car reads
  0.32 m/s^2; one that leaves the ego's path by TTC (drifting right at
  2 m/s) reads `0`.
- **Conditions and sweeps**: a threshold on either metric, or a `max` read
  over a run, may now hold on other frames; re-check results you compare
  with earlier releases.

## A turn pocket before an intersection is outside the junction

Autoware tags a turn pocket or turn-only lane before an intersection with
`turn_direction`, for the blinker, as it tags the lanelets inside it. A
tagged lanelet that runs abreast of an untagged lane, or the flare a pocket
forks off its lane through (leading only into approach lanes, off the lane),
is now an approach lane, not a junction lanelet
([Turn pockets](odd.md#turn-pockets), #3083): 14 of the 387 tagged lanelets
of the nishishinjuku map, 11 pockets and 3 flares.

- **The ODD and coverage**: there `in_junction` reads false, `junction_type`
  nothing, and `lane_count` counts the pocket with the lanes beside it. An
  ego in a pocket or a flare is no longer covered as `intersection`.
- **Sweeps**: `is_junction`, `turn_direction` and `through_junction: false`
  no longer match, or keep off, a pocket, so a sweep may draw other cases.
- **Route search**: a junction segment starts at the intersection, not at the
  pocket or its flare, which are the lane segment's before it. Matches, their
  indices and the `junction:K:*` anchors can change.
- **The STL driver** reads the same junctions: its stop lines and the
  junctions it lights the indicator before.
- **`intersection_passing`**: `turn_direction` is checked against the
  route's first run of junction lanelets, so a route through a pocket
  (`584, 554, 3001220, 579`) is checked against the junction after it
  (`straight`), not the pocket's `left`.
- **Unchanged**: the OpenDRIVE side. CARLA's `waypoint.is_junction`, which a
  run without a Lanelet2 map reads, and `coordinate.route_road_ids` still
  take the pockets as in the junction, as the `.xodr` was converted with the
  tag alone.
- **The API**: `is_junction_lanelet(lanelet, routing_graph=None)` and
  `lanelet_in_junction(lanelet, routing_graph=None)` now also accept the
  routing graph to judge by: a call without one reads the loaded map's
  (`MapManager`), or falls back to the tag alone when none is loaded, as
  do `MapFeatures.is_junction` and `turn` read on the class and
  `IsJunctionConstraint` and `TurnDirectionConstraint` evaluated unbound;
  read on features, `is_junction` and `turn` judge by their graph. `is_approach_lanelet` is new.

## A sweep's distributions draw new values; the order of its keys no longer counts

A case's draws were seeded with its overrides in the order the config wrote
their keys -- the grid's keys, `sweep.bindings`, `sweep.derived` -- so the
same sweep with two keys swapped drew other values for every case (#3356).
The overrides are now sorted before they are hashed
([Usage](usage.md#drawing-scalar-parameters-from-distributions)), so a sweep
draws the same values whatever order its keys are in. A run still repeats
from its seed, but the values every sweep's distributions draw for a seed
(`sweep.seed`, else the run's `seed`) differ from those of earlier releases,
and the relations' joint draws with them. Re-run a sweep whose drawn values
you compare with earlier results. The base cases and their order are as
before, but a `sweep.case_tags_filter` whose tags read a drawn value may keep
other cases.

## `traffic=sumo` declares its demand options

`conf/traffic/sumo.yaml` now declares the demand options
`ambient.period_s`, `ambient.end_s`, `ambient.fringe_factor`,
`ambient.use_safe_weights`, `pedestrians.period_s`, `pedestrians.end_s`,
`bicycles.period_s` and `bicycles.end_s` with their defaults (#3372), so each is
set without a leading `+` ([Traffic backends](traffic_backends.md)). Hydra
refuses a `+` on a key the group declares (`Could not append to config`): drop
the `+` from command lines, scripts, sweep configs and stored batch overrides,
or write `++`, which sets the key either way.

A run that set one of them to a value of its own hashes as it did. A run that
set one to its default with a `+` now hashes as the run without it, so
rollouts recorded that way group with the plain runs.

## Scenario documents read dates, `=` and `<<` as text

A scenario document reads an unquoted date or date and time, such as
`2026-01-01`, `2026-12-31 10:00:00` or `2026-12-31T10:00:00Z`, as the string
as written, as YAML 1.2 does (#4587,
[Save Draft vs Export Wheelhouse](scenario_editor.md#save-draft-vs-export-wheelhouse)).
YAML 1.1 read it as a date, which a text field such as `title` refused. So is
an unquoted `=`, and a `<<` that is a value or an item rather than a merge
key; YAML 1.1 refused both. A `<<` key still merges, and `!!timestamp` still
makes a date.

No field holds a date, but two things now load differently. A date in a
free-form `params` value used to load as a date and is now the text. An
impossible date such as `2026-13-45`, which used to be refused as a YAML
error, now loads as the text too; only `!!timestamp 2026-13-45` is still
refused. Nothing needs quoting: what the framework writes reads as before.

## T4Scenes can hold sensor data

Off by default, so nothing changes unless it is asked for: a run's LiDAR sweeps
and camera images in its scene (`t4scene.lidar`, `t4scene.cameras`;
[Sensor data](t4_scene.md#sensor-data)), and the images on a driver policy's
scenes (`driver.t4_scene_cameras`). A run with `t4.enabled` now also writes
`{ScenarioName}.t4.frames.json` beside its dataset; a dataset recorded before
has none, and its sensor data cannot go into a scene.

## `scenario_hash` leaves a map source's credentials out

A run's `scenario_hash` no longer digests the userinfo of `map.source`'s
URL: the user name and token of an `http`, `https`, `git+http(s)`, `ftp` or
`ftps` source (`https://oauth2:PAT@host/o/r`,
`https://gitlab-ci-token:JOB@host/o/r`, `https://PAT@host/o/r`) and the
password of any other (`ssh://git:pw@host/o/r` digests as
`ssh://git@host/o/r`; an ssh user name is still digested) (#4050,
[WOSAC Rollouts](wosac.md#are-they-rollouts)). A run whose `map.source`
carries such userinfo has another hash than the same run under an earlier
release, so `scenario-wosac pack` refuses rollouts recorded before and after
the change as different scenarios: record them again with one release. A
source without userinfo, and every run without `map.source`, keeps its
hash. Runs that differ only in the token, the user it belongs to, or
whether CI or a workstation made them, are now rollouts of one scenario.

## Use the T4Scene SDK for Scenes and decisions

ACS now depends on the [T4Scene v1.1.0 SDK](https://github.com/tier4/T4Scene/releases/tag/v1.1.0).
Replace imports from `autoware_carla_scenario.t4_scene._proto` with
`t4scene.protobuf`. The SDK supplies the descriptors under `t4_scene/protobuf/`,
the same names used by ACS since the vendored v1.1.0 contract. Earlier
bindings with names such as `t4_scene.proto` can cause duplicate symbol
errors when loaded in the same process. Existing Scene and map files remain readable.

Use `t4scene.PlanningOutput` and `t4scene.ControlOutput` for individual policy decisions.
The SDK validates the whole plan, including any supplied motion fields, before ACS
tracks candidate zero. A plan with only poses and timing remains valid.

ACS now installs [`carla-driver-interface>=2.14.1,<3`](https://pypi.org/project/carla-driver-interface/2.14.1/)
from PyPI. Update the external policy environment to the same version range
when using `CarlaVehicleService.drive_carla`. Remove any Git override for
`carla-driver-interface` from your project and refresh its lockfile.
Existing Scene and map filenames are unchanged.

## Earlier split of the vendored T4Scene schemas

The previous vendored contract at tier4/T4Scene commit `217d8c6` split `t4_scene.proto` into `t4_scene.proto`,
`common.proto` and `objects.proto` ([The contract](t4_scene.md#the-contract)).
The wire format of the scenes a run writes is unchanged -- same package, same
field numbers -- and `SceneMetadata.object_annotation_source` is now
`SIMULATOR`. Code using the vendored bindings
(`autoware_carla_scenario.t4_scene._proto`) changes:

- `NumericArray`, `Vector3`, `Matrix3x3`, `Pose2D`, `RigidTransform3D`,
  `OptionalString` and `StringColumn` moved to `common_pb2`: `t4_scene_pb2`
  no longer has them.
- `Annotations`, `BoxAnnotations`, `CylinderAnnotations`,
  `PolygonAnnotations` and `AnnotationSequence` are now `Objects`,
  `BoxObjects`, `CylinderObjects`, `PolygonObjects` and `ObjectSequence`,
  defined in `objects_pb2` (and still reachable from `t4_scene_pb2`).

## `sweep.seed` without a distribution is refused

`sweep.seed` seeds only the values drawn from the distributions in
`sweep.constraints` (`type: uniform` / `type: normal`), but a sweep without
one took it and ignored it: a grid of `type: values` enumerates its values,
and an ODD sample's draws follow `sweep.odd_sample.seed` (else the run's
`seed`), so `sweep: {odd_sample: {count: 2}, seed: 7}` drew the same cases as
no seed at all (#3125). Such a sweep, or a scenario document's, is now
refused, as an unread `sweep.samples` is (#2607,
[Usage](usage.md#drawing-scalar-parameters-from-distributions)). Drop
`sweep.seed`, or, to draw other ODD cases, move it to
`sweep.odd_sample.seed`.

## The default rain rules have more points

The default weather rules' rain parts are written at more points (#2826,
[Weather rules](odd.md#weather-rules)), so each of the default ODD's
rainfall buckets renders its own level of CARLA rain and road water:

| Quantity | Its part's `at` |
|---|---|
| `carla_precipitation` | `rainfall_rate: [0, 0.0999, 0.1, 1.3, 2.5, 5, 7.6, 25]` (was 5 points) |
| `carla_wetness` | `carla_precipitation: [0, 0.99, 1, 30, 60, 100]` (was 4) |
| `carla_precipitation_deposits` | `carla_precipitation: [0, 29.99, 30, 60, 100]` (was 4) |

A rule file (`environment.rules`) that overrides one of these parts'
`uniform` without its own `at` must give one value per new point -- or one
number for all of them, or its own `at` -- else it is refused as it is read
(`RulesError: quantities.carla_precipitation.parts.rain.uniform.low:
expected 8 values (one per point), got 5`).

A case drawn from the default ODD at a given seed now draws other CARLA
precipitation, wetness and standing water: no rain is dry (precipitation 0),
and light rain no longer reaches moderate. Re-run a seed whose weather a
result was compared against to get its new reference.

## Seeded random streams are independent

Every consumer of a run's seed now draws from a stream of it of its own
(`autoware_carla_scenario.seed.derived_seed`, #2798,
[One Seed for the Whole Run](usage.md#one-seed-for-the-whole-run)), where
several seeded `random.Random` with the seed itself or `seed + 1` / `seed + 2`:
within a run, where background traffic spawns and how it drives were drawn
from the same stream, and run `s`'s streams were run `s + 1`'s and
`s + 2`'s. The streams are now independent, within a run and across runs.

A run still repeats from its seed, but for the same seed these draw
differently from earlier versions:

- the TrafficManager's (and the `hybrid` backend's) vehicles' traffic
  parameters (speed factor, gaps, ...);
- the SUMO backend's routes and spawn choices and its road users' parameter
  draws, and the `hybrid` backend's routes (SUMO's own `--seed` is unchanged);
- background traffic (`background_traffic`, with or without its `seed`) and
  every `TrafficSourceAction`, whose stream is keyed by its label too: the
  config's rate source now takes `background_traffic.seed` itself, not one
  past it;
- a `SmartPedestrianControllerAction` and an `AdversarialTrafficAction`
  built with `seed=None`, whose streams are keyed by their label, so two of
  one kind with different labels no longer draw alike. Given a `seed`, they
  draw as before.

Two actions of one kind left at their default label (`traffic_source`,
`smart_pedestrian`, `adversarial_traffic`) and the same seed (or both the
run's) still draw identically: give each its own `label` to draw apart.

There is nothing to change in a config or a scenario; re-run a seed whose
traffic a result was compared against to get its new reference.

## Scenario documents read integers and floats as YAML 1.2

A scenario document reads integers as YAML 1.2 does (#2771,
[Save Draft vs Export Wheelhouse](scenario_editor.md#save-draft-vs-export-wheelhouse)):
an unquoted all-digit value with a leading zero, such as `09` or `0123`, is
now a decimal integer, where YAML 1.1 read it as text (`09`) or octal
(`0123` is 83), so a text parameter loses the leading zero; quote such values
(`'09'`).

Floats are YAML 1.2's too: an exponent without a dot or a sign, such as `1e1`,
`2e-3` or `5E2`, is now a number (10.0, 0.002, 500.0), where YAML 1.1 read it
as text, and a sweep's `values` refused it as not a number. A text value
spelled that way, such as an id `1e3`, must now be quoted (`'1e3'`). The editor
quotes such text from this release on, but drafts saved before it may hold it
unquoted; quote it.

A mapping that gives a key twice -- a second `trigger:` or `fail:`, which
YAML 1.1 readers let replace the first without a word -- is now refused with
a `DuplicateKeyError` (a `yaml.YAMLError`) naming both places' lines and
columns. That holds inside a `<<` merge source as well, while a key that
overrides a merged one is still allowed. The editor's draft list skips a
draft with a repeated key and logs a warning naming it; fix the file by hand
to see it again.

## T4Scenes follow tier4/T4Scene's contract

The T4Scenes a run writes (`.t4scene.pb`) and sends a policy
(`driver.t4_scene`) now follow tier4/T4Scene's contract at its `v0.0.0`
release, which replaces tier4/e2e-devkit's contract 0.1.0 (#2680,
[T4Scene export](t4_scene.md)). The two are not wire-compatible:

- The Protobuf package is `t4scene.protobuf`, where it was
  `t4.devkit.experimental.v1`, and the fields of `EgoSequence`, `T4Scene` and
  `MapReference` are renumbered: a scene written by 29.x is misread (or
  refused) by the new readers, and a scene written now is misread by 29.x's
  readers and the devkit's.
- The legacy planar fields are gone. `T4Scene.global_origin` no longer
  exists (`export.scene.global_origin` raises `AttributeError`); a scene is
  registered with `global_origin_3d` only, while a `MapReference` keeps both
  `global_origin` and `global_origin_3d`. The ego's `poses`, `velocities`,
  `accelerations`, `longitudinal_speeds` and `angular_velocities`, which were
  never written, are gone too: a reader derives the planar ego from
  `poses_3d`, `velocities_3d` and `angular_velocities_3d`.
- A live scene's goal is `goal_poses_3d`, a `[T, 4, 4]` goal-to-scene
  transform per row, where it was `goal_poses`' `[T, 4]` x, y, cos and sin of
  the yaw. It carries the goal's elevation: a `scenario` goal's lanelet's,
  a `road_ahead` goal the ego's.
- `CylinderAnnotations`' `diameters` and `heights` became one `[N, 3]`
  `dimensions` (width, length, height). The writer puts every road user in a
  box, so this concerns only code that builds or reads cylinders with the
  vendored bindings.

A `MapResource` (`.t4scene.map.pb`, a map set's `t4_map.pb`) keeps its fields
and numbers; the contract only adds the `LANELET2_BIN` encoding, which the
writer does not use.

To migrate, read scenes with T4Scene's `t4scene` package
(`from t4scene.protobuf import MapResourceStore, from_proto, t4_scene_pb2`,
[Reading it with T4Scene](t4_scene.md#reading-it-with-t4scene)), not
tier4/e2e-devkit's `t4_scene_proto` (formerly
`t4_e2e_devkit.serialization.protobuf`), and re-export
the scenes written by 29.x from their trajectory logs with
`scenario-t4scene`, which writes them in the new contract. A policy reading
`driver.t4_scene` needs carla-driver-interface 2.6.0 or later, whose
`T4SceneDriver` decodes scenes with the `t4scene` package, installed beside
it: the handshake compares only carla-driver-interface's major, so a 2.4 or
2.5 policy is accepted and decodes the scenes with the devkit's field
numbers.

## A route pose's `d_lane` steps to lanes the routing graph does not relate

A `lane` or `crossing` pose's `d_lane` now walks out as a route search counts
lanes beside: each step takes the routing-graph neighbour, else the lane
found just beyond the outer bound ([Logical scenarios](logical_scenarios.md#lanes-beside)).
A `lanes_left`/`lanes_right` range now promises again that `d_lane` reaches
the lane it counted. Roads whose lanes share their bounds are unchanged; on
other maps a `d_lane` that raised "has no lane to its left/right" may now
resolve, onto the lane beside by position. On the nishishinjuku fixture,
`d_lane: -1` on 98 reaches 99, and every lone lane segment matched with
`lanes_left: {min: 1}` or `lanes_right: {min: 1}` resolves `d_lane` `+1` or
`-1` at its middle. A `RelativeLanePose`'s `d_lane` (a trajectory vertex
relative to an entity, not to the route) still steps through the routing
graph only.

## `scenario_hash` leaves `map.no_3d_model_lanelet_ids` out

A run's `scenario_hash` no longer digests `map.no_3d_model_lanelet_ids`:
only a sweep's constraints read it (`${map.no_3d_model_lanelet_ids}`), and a
concrete case's picks are already resolved into its config, so nothing
simulated changes with it (#2676, [WOSAC Rollouts](wosac.md#are-they-rollouts)).
Every run's hash changes once, since the `scenario` command's config always
holds the list (`[]` by default, a list of ids under `map=nishishinjuku`): a
run has another hash than the same run under an earlier release, so
`scenario-wosac pack` refuses
rollouts recorded before and after the change as different scenarios:
record them again with one release. Runs that differ only in that list,
say one recorded before and one after `detect-no-3d-model` added an id, are
now rollouts of one scenario.

## Route searches count lanes the routing graph does not relate

A route search's lanes beside, opposite lane and roadside poses now also
step to a same-direction lane that lies just beyond a lane's outer bound
where the routing graph relates no neighbour, as on maps whose lanes have
bound linestrings of their own (#2641, [Logical scenarios](logical_scenarios.md#lanes-beside)).
Roads whose lanes share their bounds are unchanged. On other maps a sweep
finds other matches: `lanes_left`/`lanes_right` count more lanes, so a
`{max: 0}` matches fewer roads and a `{min: 1}` more; `opposite_lane: "yes"`
matches lanes that read as having none (the opposite road lies beyond the
lane the graph did not reach), and `"no"` fewer; a match's
`scenario.route.index` can move with them. On the nishishinjuku fixture,
`opposite_lane: "yes"` finds 162 lone lane segments where it found 140, and
`lanes_left: {max: 0}, lanes_right: {max: 0}` 16 where it found 35. Of
the `RouteOppositePose`s of its 158 `[lane {min 40, max 60}]` matches that
raised (93 of 474), 22 now resolve, and none that resolved moves. A
`RouteRoadsidePose` lands past every lane and outside every road lanelet,
where 117 of the 948 roadside poses of those matches (`ds` 0, 10 and 20,
both sides) landed on a lane; its kerb is the outer lane's outer bound, no
longer the farther of its two bounds, which on a widening lane was the inner
one. A lanelet the routing graph leaves out (refused by its traffic rules)
is no longer a lone lane segment's match. A `lane` pose's `d_lane` still
stepped through routing-graph neighbours only (until the change above).

## `scenario_hash` leaves the traffic backend's cache, executable and recording out

A run's `scenario_hash` no longer digests `traffic.options.cache_dir`,
`traffic.options.binary` or `traffic.options.fcd_output`: where the SUMO
networks are cached on a machine, which SUMO executable runs and whether its
floating car data is recorded say nothing of what is simulated (#2620,
[WOSAC Rollouts](wosac.md#are-they-rollouts)). A run whose config sets any
of them (the `sumo` and `hybrid` traffic configs do) has another hash than
the same run under an earlier release, so `scenario-wosac pack` refuses
rollouts recorded before and after the change as different scenarios:
record them again with one release. Runs that differ only in these settings
are now rollouts of one scenario. An `odd` that is a file's path is digested
as written, as before: give every rollout one spelling of it.

## `scenario` exits 2 for more of what it refuses before a run

`scenario` now exits 2, which its `--help` and the exit-code table give for a
refusal before anything ran, where it exited 1 (#2612):

- a `scenario=` glob that matches no config, or is not a valid pattern (it now
  names the closest configs too, as `scenario-check` and `scenario-expand`
  do);
- `--no-wait` without `launcher=slurm` (in a glob's batch, before its sweeps
  are expanded);
- carla_canvas's client not installed, or a `canvas.config` file that is not
  there, which was a crash with a crash report (and a case the lanelet
  sweeper retried).

A script or CI step that reads exit 1 as "refused" for these reads 2 now.
Also refused, and new: a single run whose scenario's config sets
`launcher.type` (it ran here, ignoring it; exit 1: put `launcher=slurm` on the
command line or name the scenario with a glob; `launcher=local` runs it
here, as a crash report's `repro.sh` of such a batch's case needs), and a later job of Hydra's
own sweeper that names another `canvas.config` than the one the process
already applied, or none (exit 2; it ran with the first one's renderer: run
them as separate runs). A batch whose cases name two `canvas.config` files
prints an `Error:` line and exits 1 rather than crashing.

## NADE and route sweeps draw new values; unread sweep settings are refused

NADE's three random streams are now seeded past every seed a component
seeded with the run's seed itself takes (a `TrafficSourceAction`, the SUMO
backend), and an `AdversityFeasibleCondition`'s stream past them
([Adversity](adversity.md), `adversity.nade.stream_seed` and
`trigger_stream_seed`), so NADE no longer samples what those components draw
(#2607). A run still repeats from its seed, but NADE's draws and its triggers'
draws for every seed differ from those of earlier releases. So do the values
a route sweep's distributions draw: a route case's seed no longer holds its
`scenario.route.index` and `scenario.route.case_count`, so that it keeps its
values when another match appears or is excluded
([Usage](usage.md), "Drawing scalar parameters from distributions").

A sweep that expands now refuses a setting nothing in it reads, which it
used to ignore: `sweep.samples` above 1 without a distribution,
`sweep.bindings` without a lanelet constraint, and `sweep.exclude` without a
lanelet constraint or a route search. Drop the setting. `ConstructionSettings`
refuses a `merge_signs` that is not a whole number (`2.5`, `True`).

## `rerun_metrics` is gone

The module wrote a run's metrics into its Rerun recording for a converter that
did not draw `metric` records, but every converter the `rerun` extra installs
draws them itself, so it wrote nothing (#2485). Code importing it changes as
follows:

- `merge_metrics(...)`: drop the call; `rerun.convert_outputs()` (or the
  converter a run hands its log to) already puts the metrics in the recording,
  as `/metrics/<key>` ([Metrics in the recording](usage.md#metrics-in-the-recording)).
- `METRICS_SUFFIX`: import it from `autoware_carla_scenario.run_outputs`.
- `metric_records(trajectory)`: read the log's lines whose `type` is
  `metric` ([Trajectory Log](trajectory_log.md)).
- `METRICS_ENTITY` and `converter_draws_metrics()`: no replacement.

## `launcher.time` is text, never a number

`launcher.time` written as a number is now refused, as the config is read
([SLURM](slurm.md)). YAML reads an unquoted `12:00:00` as the base-60 number
43200 (and `120:00` as 7200), which `sbatch --time` took as minutes: a job
meant for 12 hours asked for 30 days. Such a number cannot be told from one
meant as minutes, so `time: 90` (and `time: 1.5`) is refused with it (#2483).
Quote the value in a config:

```yaml
time: "12:00:00"   # was: time: 12:00:00
time: "90"         # was: time: 90 (minutes)
```

On the command line `launcher.time=12:00:00` is text already; minutes are
quoted for Hydra: `launcher.time="'90'"`, not `launcher.time=90`. The viewer's
run panel quotes the field itself. Batches already submitted resubmit as
before: their manifest holds the time as text.

The same release caps `launcher.signal_grace_seconds` at 65535, what
`sbatch --signal` takes, and runs `launcher.setup` in the directory the batch
was submitted from and with `set +u` in every job, not only with
`launcher.remote_cwd`.

## Scenario hashes change once

`scenario_hash` ([WOSAC Rollouts](wosac.md#are-they-rollouts)) now digests a number by
its value -- a whole float as the integer it equals, so `15` and `15.0` are
one -- and leaves the `map` section's paths (`xodr_path`, `lanelet2_path`,
`directory`, any `*_path` or `*_dir`) out, as it leaves out endpoints
(#2481). Runs of one scenario no longer differ by a CLI override's spelling
(`scenario.timeout_seconds=15` against the YAML's `15.0`) or by where the map
sits on each machine. Nearly every scenario's hash changes once, as its config
has whole floats (`spawn_s: 25.0`): the trajectory logs and `.wosac.json`
files written before keep the old hash, so `scenario-wosac pack` refuses to
pack a rollout exported from an earlier log with one from a new log as one
scenario. Re-run, or export and pack the old runs and the new runs apart.
Two runs that differed only in a map path or a number's spelling, refused as
different scenarios before, are now packed together.

Scenario globs (`scenario='reach_goal/*'`, the viewer's Run list) no longer
select hidden files or dangling symlinks (#2481): an editor's
`.#default.yaml` lock link or a macOS `._default.yaml` used to be selected,
and the batch failed to compose it. A scenario config whose own name, or a
directory on its path below `scenario/`, starts with `.` is no longer found
by a glob; rename it.

## `debug_markers.plan_markers` is gone

The helper was exported but nothing in the framework called it: the
driver-backed entities draw their plan with `ego_plan.ego_plan_markers()`,
which also leaves out a point that is not a finite number (#2477). Code
importing `plan_markers` builds the same markers from the two helpers that
remain:

```python
from autoware_carla_scenario.debug_markers import (
    DebugMarkers,
    plan_polyline,
    world_point,
)

markers = DebugMarkers()
markers.add_polyline(plan_polyline([world_point(pose) for pose in plan.poses]))
```

## `visibility.at_quantile` is gone

The helper was exported but nothing read it: the weather rules' quantities
take their quantiles from their own distributions
([Weather rules](odd.md#weather-rules)). Code importing `at_quantile` writes
its own; it was `low + q * (high - low)`, with `q` the quantile clamped to
`[0, 1]` (#2251).

The same release refuses, as the config is read, what used to fail later
(#2251): a blank weather-rules path (`environment.rules`, its `default` or a
`vehicles` entry) is refused naming the key, rather than read as the
directory the run started in; and `PerceptionFaultInjectionAction` refuses
the ego under any of its role names (`ego` or `hero`, in any case), not only
`Ego`.

## The driver's steering angles default to null

`DriverControlSpec.max_steer_angle_deg` and `yaw_rate_trim_limit_deg` now
default to `None` instead of `56.0` and `25.0`, and the spec has their radian
twins, `max_steer_angle_rad` and `yaw_rate_trim_limit_rad`, also `None`
([Driver interface](driver_interface.md)). Null is the controller's default,
so a run steers as before; but the degrees used to win silently over a
`driver.control.max_steer_angle_rad` override, and one angle set both ways is
now refused. Code reading the spec's `max_steer_angle_deg` for a number reads
the effective angle from the controller's config instead:
`ControlConfig.from_mapping(dataclasses.asdict(spec)).max_steer_angle_rad`. A
config group of your own that sets `max_steer_angle_deg` keeps working, unless
it also sets `max_steer_angle_rad`.

The same release refuses as the config is read what used to fail later or
pass silently (#2241): a null `driver.control` (or `ros2.control`) setting is
now its default rather than an error; `driver.policy` and `driver.map_dir`
must be a non-empty string or null; `driver.map_formats` must be a list of
known format names, with `t4` only beside `driver.t4_scene`; and a HILS
device's `url` must be non-blank text, its `codec` neither empty nor a bare
`NAME:` ([HILS](hils.md)).

## A T4 dataset's LiDAR intensity is on the 0-255 scale

A run's T4 dataset (`t4.enabled`) wrote its sweeps' intensity on CARLA's
`[0, 1]` scale, which T4's readers take for a nearly black cloud. It is now
on T4's 0-255 scale, as Autoware's point clouds and the T4Scenes' sweeps are
([T4 Dataset](t4_dataset.md)): CARLA's value times 255. Code reading an
earlier dataset's `.pcd.bin` files that scaled the intensity itself drops
that; datasets written before stay on `[0, 1]` (#2237).

## An adversity trigger's draws have a stream of their own

`AdversityFeasibleCondition`, the default trigger of every adversarial action,
now seeds its draws (a jaywalker's speed, a stopped crosser's wait) from its
seed and a key of its entity, kind and label
([Adversity](adversity.md), `adversity.nade.trigger_stream_seed`), instead of
`random.Random(seed)`. Two actions following the run's seed no longer draw the
same numbers, nor NADE's (#2226). A run still repeats from its seed, but the
draws for any given seed, whether the run's or an explicit `seed=`, differ
from those of earlier releases: a scenario that pinned a jaywalker's path or a
crosser's wait to a seed needs its expectation updated. Renaming an action's
label or entity also changes its draws.

## `debug_markers.DRIVEN_PATH_COLOR` is gone

The colour was exported for a viewer to draw the driven path in, but nothing
read it: the Rerun converter colours the path itself. Code importing
`DRIVEN_PATH_COLOR` defines its own colour instead; it was `(255, 128, 0)`.

## To 23.0.0: metrics are judged once the run is over

`MetricCondition` is now a fail condition judged after the run, on metrics
computed from the frames the run recorded ([Metrics](metrics.md#judging-a-run-on-a-metric)),
instead of a condition checked every tick. A run fails when the metric met the
rule for more than `max_ng_seconds` (new, default `0`: at the first frame that
does) in all.

### What to change

- `PersistentCondition(MetricCondition(m, ...), seconds)` becomes
  `MetricCondition(m, ..., max_ng_seconds=seconds)`. Note the meaning moves
  from "held for `seconds` in a row" to "held for `seconds` in all".
- A `MetricCondition` wrapped in `NotCondition`, `AndCondition`,
  `OrCondition` or `StickyCondition`, or registered with
  `register_pass_condition`, is refused: register it on its own with
  `register_fail_condition`.
- A metric condition no longer ends a run early: a run that collides runs on
  to its other conditions or its timeout, and is failed on the metric
  afterwards, at the time the metric went NG. Give a scenario that should stop
  at a collision a `CollisionCondition` as well.

## SUMO's outputs are the run's own

The SUMO backend (`traffic=sumo`) writes its log, its generated demand and,
with `fcd_output`, `fcd.xml` and `clock.csv` to `<output>/{stem}.sumo/`,
named by the run's file stem like its `{stem}_result.json`, instead of
`<output>/sumo/`, which every run of a batch overwrote
([Traffic Backends](traffic_backends.md)). A tool reading
`<output>/sumo/fcd.xml` reads `<output>/{stem}.sumo/fcd.xml`: the stem is the
result file's name without `_result.json`. A backend prepared without a run
(`TrafficContext` with no `file_stem`) still writes to `<output>/sumo/`.

## The Speed card's Longitudinal and Lateral follow the entity

The editor's **Speed** card (`type_id: speed`) now measures its Longitudinal
and Lateral components along its own entity's heading, as the Acceleration
card always has: longitudinal is the speed along the way the entity faces
(negative while reversing), lateral the speed to its left. They used to be
the world's x and y, so "longitudinal speed above 5" held only while the
entity drove east ([#1089](https://github.com/autowarefoundation/autoware_carla_scenario/issues/1089)).

A saved document needs no edit, but one that picks Longitudinal or Lateral on
a Speed card now means the entity's own frame. One written to test a world
direction meant it only by accident; to keep it, write that condition in
Python, where `SpeedCondition` still defaults to
`SpeedCoordinateSystem.WORLD`. Magnitude is unchanged.

## The viewer and the editor bind 127.0.0.1 by default

`viewer` and `scenario-editor` now take command-line options (`--help`,
`--host`, `--port`, and the directories they serve). Both were removed in
32.0.0 ([above](#to-3200-the-viewer-and-the-server-rendered-editor-are-removed)). They used to
ignore every argument and bind `0.0.0.0`; both now bind `127.0.0.1`, because
neither has authentication and the viewer's API starts scenario runs and SLURM
submissions.

To serve other machines as before, say so: `uv run viewer --host 0.0.0.0`, or
`VIEWER_HOST=0.0.0.0` / `SCENARIO_EDITOR_HOST=0.0.0.0` in the environment,
which still works (a flag wins over it). Either prints a warning on stderr.

## To 15.0.0: no video, the trajectory log instead

15.0.0 removes the video a run used to render (`{Scenario}.mp4`). After each
run, the runner replayed the CARLA recording on the same server with an RGB
camera and encoded the frames with ffmpeg. That took about as long as the run,
and the next case waited for it. It also needed ffmpeg on every machine that
ran scenarios. A run is now seen through its trajectory log, which every run
already writes, from a Rerun recording made out of it.

### What is gone

| Removed | Instead |
|---|---|
| `{Scenario}.mp4` after each run | `{Scenario}.rrd`, a Rerun recording of `{Scenario}.trajectory.jsonl` made as the run ends (`rerun.enabled=true`, the `rerun` extra), opened in the Rerun viewer ([Seeing a run](usage.md#seeing-a-run)) |
| `video.width`, `video.height` (and `video.enabled`, which never shipped in a release) | Nothing to set. A run that sets one warns that it is ignored |
| `CameraRecorder`, `autoware_carla_scenario.camera_recorder`, `check_video_size`, `DEFAULT_IMAGE_WIDTH`/`HEIGHT` | — |
| `ScenarioRunner(video_width=, video_height=)`, `ScenarioQueue(video_width=, video_height=)`, `run_scenario_with_queue(video_size=)` | Drop the arguments |
| `ScenarioRunner._render_video_from_recording`, `DebugMarkerLog`, `DrivenPathDrawer`, `draw_debug_markers` | The trajectory log's `markers` records (the ego's plan) and its ticks (the path it drove) |
| `SpectatorCameraConfig`, `BaseScenario._spectator_camera_config` (where the video's camera went) | — : `BaseScenario.follow_with_spectator()` still moves CARLA's spectator, and takes the same arguments |
| The viewer's video player and its `/video/...` route | The scenario page shows the run in an embedded Rerun web viewer (`/recording/...rrd`): the recording `rerun.enabled=true` made as the run ended, else one the viewer makes on demand |
| The `ffmpeg-python` dependency, and ffmpeg itself | — |
| `with-ffmpeg` of the `pack-scenario-image` action | — |

The CARLA recording (`{Scenario}.log`) is still written: CARLA's replayer
(`client.replay_file()`) plays it back on a server running the same map. The
ego's debug markers are still collected (`EgoVehicle.debug_markers()`), and
are written into the trajectory log.

### What to change

- **Command lines and configs** that set `video.*`: drop it. It is accepted, so
  an old script still runs, and warned about.
- **Code** that passes `video_width`/`video_height`/`video_size`, or imports
  `CameraRecorder` or the drawing helpers: remove that. These are gone, and
  passing them is a `TypeError` or an `ImportError`.
- **Seeing runs**: install the converter and the viewer
  (`pip install 'autoware-carla-scenario[rerun,viewer]'`) and run with
  `rerun.enabled=true`: each run's log is converted into `X.rrd` beside it as
  the run ends, the result (`rerun_recording`) names it, and the viewer's
  scenario page shows it. Open it with `rerun X.rrd`. Runs made without it convert
  afterwards with `python -m autoware_carla_scenario.rerun outputs/...` (a
  session, a sweep, or one `X.trajectory.jsonl`). The log carries the map it
  was recorded on (paths and SHA-256 of the Lanelet2 and OpenDRIVE files), the
  warm-up, the ego's plan, every condition's state and the verdict
  ([Trajectory Log](trajectory_log.md)).
- **Container images** built with `with-ffmpeg: true`: drop the input.
