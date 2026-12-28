# Gates for Logical Scenarios

A concrete scenario -- one match of a [logical scenario](logical_scenarios.md)'s
route search, one run -- passes or fails on its own pass and fail conditions.
That says how the ego did *there*. Whether the logical scenario as a whole is
done is another question: were there enough runs, did enough of them pass,
did they cover the scenario's space, and did the ego drive the pattern the
same way each time? A logical scenario's **gate** answers it with a pass or a
fail, apart from every run's own verdict.

The gate is written in the logical scenario's document, but judged **after
the runs, from what they recorded**: each run of a logical scenario with a gate
writes `{stem}_gate.json` beside its result, and `scenario-gate` judges the
gate from those records. Nothing is run again, so a gate can be re-judged at
any time -- with thresholds edited since, too -- and two sets of runs (a
baseline and a candidate) can be compared for regressions.

```mermaid
flowchart LR
    doc["document.yaml<br/>route + gate"] --> exp["scenario-expand<br/>one case per match"]
    exp --> run1["run: case 0"] & run2["run: case 1"] & runN["run: case N"]
    run1 & run2 & runN --> rec["{stem}_gate.json<br/>{stem}_coverage.json"]
    rec --> gate["scenario-gate<br/>PASSED / FAILED"]
```

## The gate in the document

```yaml
route:
  segments:
    - {kind: lane, length: {min: 30, max: 60}}
    - {kind: junction, turn: left, traffic_light: "yes"}
    - {kind: lane, length: {max: 40}}

gate:
  min_runs: 10                  # at least this many runs
  min_success_rate: 0.95        # passed runs / runs
  min_case_coverage: 0.8        # route matches run at least once / matches
  min_scenario_coverage: 0.7    # grade of the merged scenario cover items
  min_odd_coverage: 0.5         # grade of the merged ODD cover items
  coverage_items:               # grades of single cover items
    - {item: speed_at_junction, min: 1.0}
  max_lateral_spread_m: 0.4     # trajectory consistency: lateral offset
  max_speed_spread_mps: 1.5     # trajectory consistency: speed
  consistency_stations: 20      # stations per segment of the pattern
  consistency_min_runs: 2       # runs a station needs to be measured
```

| Key | Type | Default | Judged |
|-----|------|---------|--------|
| `min_runs` | int >= 1 | `1` | Always: how many runs there were. A gate with no run behind it passes nothing. |
| `min_success_rate` | 0..1 or null | `null` | The share of runs that passed. A case run more than once counts every time. |
| `min_case_coverage` | 0..1 or null | `null` | The share of the logical scenario's cases -- the route search's matches, on each map the runs were on -- that ran at least once. |
| `min_scenario_coverage` | 0..1 or null | `null` | The grade of the **scenario** coverage group of the runs' coverage files merged (`register_cover`, [Coverage](coverage.md)). |
| `min_odd_coverage` | 0..1 or null | `null` | The grade of the **ODD** coverage group. |
| `coverage_items` | list of `{item, min}` | `[]` | The grade of each named cover item (or cross), as `scenario-coverage` names it. |
| `max_lateral_spread_m` | > 0 or null | `null` | Trajectory consistency: the largest standard deviation across runs of the ego's lateral offset from the route, over the stations. |
| `max_speed_spread_mps` | > 0 or null | `null` | The same, of the ego's speed. |
| `consistency_stations` | int 1..200 | `20` | How many stations each segment is measured at. |
| `consistency_min_runs` | int >= 2 | `2` | How many runs must have passed a station for it to count. |

A threshold left out (`null`, an empty `coverage_items`) is not judged. Unknown
keys are refused, as everywhere in the document. A gate needs a route search:
its cases are the search's matches and its trajectories are measured along
the route, so the validator refuses a gate on a document without one. It
warns about a gate that judges nothing but `min_runs`, and about a trajectory
spread whose `consistency_min_runs` is more than `min_runs`.

### Trajectory consistency

Each run records the ego's drive in the route's frame, a row per tick: the
route s (metres along the route, as a [`route_progress`](logical_scenarios.md#route_progress-condition)
condition measures it), the **signed lateral offset** from the route's
reference line (left of the way the route runs is positive) and the speed.

The routes of different matches have different lengths -- a lane segment is a
range of lengths -- so runs are compared at **stations of the pattern**, not at
metres: each segment gets `consistency_stations` stations, each in the middle
of an equal share of it, at the same fraction of the segment on every match.
A run passes a station the first time its route s goes from below the station
to it or beyond; its offset and speed there are interpolated between the two
rows. A station behind the ego's spawn, or past where it stopped, is not
passed.

At every station `consistency_min_runs` runs or more passed, the spread is the
population standard deviation of their offsets and of their speeds; the
largest of each is judged against `max_lateral_spread_m` and
`max_speed_spread_mps`, and the report says where it was (`segment 1 at
45%`). When no station was passed by enough runs, the spread is not measured,
and the criterion fails.

### Case coverage

`scenario-expand` (and the sweeper) write how many cases the route search
expanded to on the map (`scenario.route.case_count`) into every case, and each
run records it with its case: the map, the route's lanelets and where its
segments split (`segment_lanelets`, how many of the lanelets each segment
holds). The route search keeps two matches over the same lanelets that split
differently apart (two lane segments over three lanelets, split after the
first or after the second), so the gate does too: they are two cases. The case
coverage is the number of distinct cases that ran over the sum of the counts,
over every map the runs were on. A record written before the split was
recorded (no `segment_lanelets`) is told apart by its map and lanelets alone,
and is the same case as a record of those lanelets with a split. A document
with [parameters and a grid](logical_scenarios.md#parameters-and-the-grid)
runs every combination of its grid on every match, and
`scenario.route.case_count` counts them (combinations times their
matches); each run records the parameters it was given (`parameters`,
`name=value` pairs sorted by name), and one route run at two combinations is
two cases.

A case is its grid cell, not the values drawn for it. A parameter a
distribution (`uniform`, `normal`) or the ODD draws is a sample of the cell,
not a cell of its own: the expansion names the parameters it drew for each
case (`++scenario.route.drawn_params=[gap]`), and the run records them apart
(`drawn_parameters`), outside the case's key. So the `samples` runs of one
combination on one match are one case, and a sweep killed before it reached
half the combinations covers half the cases, however many samples it ran.
Only the expansion knows which parameters it drew, so the record keeps the
split: a record written before it (no `drawn_parameters`) holds every
parameter in `parameters` and, judged alone, keys by them all, as it did
(judged with newer records, see below), and a run that was not expanded
(told nothing) records every parameter as part of its case (which pairs a
baseline's run with a candidate's, see below). A sweep that
draws nothing writes no `drawn_params`, and its records key as they did.

`scenario.route.case_count` counts the cases the logical scenario has: the
combinations [`sweep.relations`](logical_scenarios.md#sweep) drop (the N/A
cells) are no cases of it, and are not counted, so a run of every case
reaches 100%. It counts each combination on each match once, however many
samples run there. A route case the ODD draws no case on still counts, as it
must run for the coverage to be full; one is dropped only when the relations
judged the cases drawn on it and kept none. `sweep.case_tags_filter` does not
shrink it: a filter picks the part of the logical scenario a run runs (the
Standard cells of a protocol), and the coverage of that run is the share of
the whole it covered, as `sweep.case_index` running one case is. A filtered
run therefore never reaches 100%: a gate judging the Standard cells alone
sets `min_case_coverage` to the share they make of the whole (22 of 36 for
the [CCRs example](logical_scenarios.md#parameters-and-the-grid), about
0.61), not 1.0.

With both `sweep.odd_sample` and `sweep.relations`, the relations judge the
cases drawn from the ODD, so whether a route case counts can depend on what
was drawn on it: a route case every draw on which a relation refused is not
counted, though another draw might have kept it. The count then follows the
draws (the seed, `odd_sample.count`), and runs of two expansions may state
different counts (the report warns, and takes the largest).

The gate pairs records written before drawn parameters were told apart with
those written after. When any record of the runs judged together (a
scenario's runs, or a comparison's baseline and candidate both) names
drawn parameters, a record with no `drawn_parameters` keys by its
`parameters` without those names: an old baseline's sample of a cell is the
case a new candidate's sample of it is. So a comparison (`scenario-gate
BASELINE CANDIDATE`) still sees a case that newly fails, and counts each
cell of an old baseline once in its case coverage (the candidate's is
judged as it would be alone); old and new runs mixed count a cell once.

A run that was not expanded counts the matches it searched itself: those the
ego can be placed on and none of whose spawn, goal or route lanelets
`scenario.route_exclude` names -- the matches an expansion makes its route
cases of. It knows no grid, so it counts matches, not combinations on them,
and records so (`matches_counted`): the case coverage judges its case by its
route alone, in the unit of its count. A Hydra `--multirun` over a grid's
parameters on one of three matches covers 1 of 3 cases, not 3 of 3, however
many combinations it ran; its runs are still told apart by their parameters
when a baseline is compared with a candidate. On a map where expanded runs
count combinations times matches, the records of runs that were not expanded
are not counted among the cases run (their routes are in another unit), and
the report warns that it left them out. A record written before
`matches_counted` was recorded is judged as it was. A record with no count (a
run told nothing) makes the criterion fail: the share cannot be known,
whatever the other records on its map state. Records on one map that state different counts (an edited route or
map, or the runs of two expansions mixed) are judged against the largest, the
smallest share the counts allow, and the report warns:

```text
- warning: the runs on Town state 2 different case counts (4, 6); the case coverage takes the largest, 6
```

A route sweep that also draws from the ODD (`sweep.odd_sample`) does not take
its matches in turn when the map decides some of the ODD's attributes, as
the default ODD's junction, lane count and speed limit: each drawn case goes
on a match in the buckets it drew ([The road a case is
on](odd.md#the-road-a-case-is-on)), so a match may run more than once or not
at all. Its case coverage is then below 100% even with `count` equal to the
number of matches -- with the default ODD on the nishishinjuku map, roughly
half of the matches run. A `min_case_coverage` meant to see every match run
needs a route sweep without `odd_sample`, or a `count` large enough for the
draws to reach them.

## What a run records

A run of a logical scenario with a gate writes `{stem}_gate.json` beside
`{stem}_result.json` (best effort, as the coverage file). The coverage file
and the record are written before the result, so a run whose result is on
disk has its record there too, unless writing the record failed (which is
logged):

```json
{
  "schema": "autoware_carla_scenario.gate_record/1",
  "scenario": "logical_left_turn",
  "title": "Left turn with an oncoming car and a pedestrian",
  "digest": "5d0c...",
  "gate": {"min_runs": 10, "min_success_rate": 0.95, "coverage_items": [], "...": "..."},
  "case": {
    "map": "Nishishinjuku",
    "index": 3,
    "lanelet_ids": [101, 102, 602, 301],
    "case_count": 12,
    "segment_kinds": ["lane", "junction", "lane"],
    "segment_ends": [60.0, 78.5, 118.5],
    "segment_lanelets": [2, 1, 1],
    "parameters": "",
    "drawn_parameters": "",
    "matches_counted": false
  },
  "outcome": {"passed": true, "message": "...", "elapsed_seconds": 21.4, "failure_category": null, "invalid": false},
  "files": {
    "result": "logical_left_turn-3_result.json",
    "coverage": "logical_left_turn-3_coverage.json",
    "trajectory": "logical_left_turn-3.trajectory.jsonl"
  },
  "ego": {
    "columns": ["t", "s", "lateral_m", "speed_mps"],
    "rows": [[0.0, 5.0, 0.02, 0.0], [0.05, 5.0, 0.02, 0.1], "..."]
  }
}
```

- `digest` is the SHA-256 of the document the run ran, its `ui` layout left
  out, taken before a case's overrides are folded in: every case of one
  version of the document has the same digest. A node the document gives no
  id is digested with the one its place gives it
  ([Node ids](scenario_editor.md#node-ids)), so one file has one digest in
  every run.
- `gate` is the gate the document stated when the run ran. A record without
  one is refused, as is one whose gate is not a valid gate (a field a gate
  does not have, a value of the wrong type or out of range, or one cover
  item named twice in `coverage_items`, as the validator refuses it), or whose
  `case`, `outcome`, `files` or `ego` is not a JSON object, whose lists
  are not JSON arrays, whose `outcome.passed` is not a JSON boolean
  (missing, or `"false"`, `0`, `[0]`: a truthy value is never read as a
  pass), whose `matches_counted` is not a JSON boolean, whose
  `segment_ends` are not JSON numbers (a string, a boolean),
  are not finite (`NaN`, `Infinity`), or are negative or decreasing (each
  is the route s a segment ends at, the first starting at 0), whose ego
  rows hold a value that is no finite JSON number or a route s, lateral
  offset or speed beyond 1e7, or whose text cannot be written back as UTF-8 (a lone
  surrogate): `scenario-gate` reports it as unreadable (exit code 2)
  and judges the other records. A malformed gate is refused with
  `--document` too, though the document's gate replaces it: the record is
  corrupt all the same.
- `files` names the run's other outputs the runner wrote beside the record
  (one it did not write is left out, except the result, written just after
  the record and named even if that write then fails); the coverage
  criteria merge the
  `coverage` files of the runs judged. A record that names no coverage file
  is warned about; a coverage file a record names that is missing, or
  cannot be read, is an error (exit code 2).
- `outcome.invalid` is `true` for a run an invalid condition ended
  (`assertions.invalid`, [Usage](usage.md#why-a-run-was-invalid)): it did
  not test the scenario, so `scenario-gate` leaves it out of every
  criterion -- `min_runs`, `min_success_rate`, the case coverage, the
  coverage files merged and the trajectory consistency -- and in a
  comparison it is neither a pass nor a failure of its case. The verdict
  says how many were left out (`invalid_runs` in the JSON, "N invalid run(s)
  left out" in the report). A record written before there were invalid
  conditions has no `invalid` and counts as before; one whose `invalid` is
  not a JSON boolean is refused, as a malformed `passed` is. A gate whose
  runs were all invalid judged none: its `min_runs` fails, and every other
  criterion it sets fails with no value (`-` in the report, `null` in the
  JSON), the case coverage as "no valid run".
- The record is compact JSON: a row a tick adds up over a long run.

## Judging: `scenario-gate`

`scenario-gate` takes **one set of runs, or two**: a set is a directory
searched for `*_gate.json` (or one gate record). One set is judged; two are a
**baseline** and a **candidate**, compared for regressions (below). More than
two are refused.

```bash
# Every *_gate.json under outputs/, one verdict per scenario id
scenario-gate outputs/

# Re-judge against the document's gate (edited since the runs), its runs only
scenario-gate outputs/ --document my_package/document.yaml

# Only one scenario; the verdicts as JSON; the report to a file
scenario-gate outputs/ --scenario logical_left_turn --json gate.json --markdown gate.md

# Regression: the candidate's runs against the baseline's
scenario-gate runs/v1.4/ runs/v1.5/
```

`--document`'s id selects the runs its gate is judged on, so `--scenario`
with another id is refused (exit code `2`) rather than judging one
scenario's runs against another's gate; `--scenario` with the document's own
id is allowed.
A document whose gate names a cover item twice in `coverage_items` is
refused too (exit code `2`), as the validator refuses it: the two criteria
would share one name, and a comparison would report only one of them.

### Cases that raised: no record, so the set is refused

A run that raises (a spawn that fails on every attempt, a lost CARLA
connection) writes no result and so no gate record. The batch still lists the
case -- `ERROR` in its summary, `"error": true` in `batch_results.json` -- but
judged over the records alone, `min_success_rate` would be the share of the
runs that **survived** that passed: 7 cases that raised and 3 that passed
judge as 3 of 3.

So before judging, `scenario-gate` looks for the batches in each set of runs
(every directory under it that holds a `batch_results.json` or a SLURM
batch's `slurm/manifest.json`), the `--multirun` jobs given up or killed
(every `case_errored.json` under it) and the lanelet sweeps' plans (every
`sweep_plan.json` under it), and **refuses the set**, with exit code `2`
and one line per batch or sweep on stderr, when one lists cases that left no
record:

```text
scenario-gate: outputs/2026-11-06/12-00-00: 7 of 10 case(s) raised or have no outcome, and left no gate record (left_turn-3, left_turn-4, left_turn-5, left_turn-6, left_turn-7, and 2 more); the gate would be judged over the runs that survived. Run them again, or pass --allow-unrecorded to judge the records there are
```

- A **local batch** is read from its `batch_results.json`: each entry with
  `"error": true` raised on every attempt, and each with `"pending": true`
  was never finished -- the batch writes the file before its first case
  runs, every case pending, and rewrites it as each case ends, listing the
  cases it has not run yet as pending, so a batch that died mid-run (a
  segfault, the OOM killer, `SIGKILL`, a node reboot), in its first case
  too, still lists the case it was running and the ones after it. Both
  count. A batch refused before any case runs (its pre-run checks: a backend
  the host has no room for, an Autoware workspace that cannot run, CARLA not
  coming up) writes no summary: it ran nothing. Each entry names its case's
  file stem (`stem`), and an errored case with a gate record at its stem is
  not counted -- its last attempt raised only once the run had ended
  (resetting the world), and that record is judged, as a SLURM batch's is. A
  pending case counts whatever is at its stem, and so does every errored
  case of a summary written before batches recorded their stems: the
  refusal errs on the side of the runs that survived.

  A batch resumed with `--resume-from` alone runs its remaining cases in a
  new directory, and the directory of the batch it resumes keeps them
  pending, so the two are refused as a set -- and with `--allow-unrecorded`
  the case that was running when the batch was killed would be judged twice
  if it had written its gate record. To gate a resumed batch as a whole,
  resume it into the same directory with `--resume-into DIR`: its summary is
  rewritten from the entries of the cases it keeps and the cases it runs,
  and before those run, the outputs they left there (result, gate record,
  coverage file, ...) are removed by the stems the summary records for them,
  so each case is judged once, on its new run
  ([Resume from a Specific Scenario](usage.md#resume-from-a-specific-scenario)).
- A **SLURM batch** is read from its tasks' outcomes (`slurm/results/`),
  collected or not: a case that errored, has no outcome (its task was killed,
  or is still running) or one with no verdict counts, unless a gate record is
  at its stem -- its run wrote one before the task failed, and that record is
  judged. So does a case whose outcome is stale (`collect` reports it as
  `ERROR, stale result`): an earlier submission's, which the submission
  that was to run the case again stopped before reaching
  ([Running through SLURM](slurm.md)). The gate record at its stem is that
  earlier run's, and does not exempt it (#2418). A batch whose submission
  records cannot be read to tell is one that cannot be read.
- A **`--multirun` sweep** has no summary, so each job given up -- the
  lanelet sweeper's, once it raised, timed out, crashed or was refused on every attempt
  (`server.cooldown_max_retries`), and Hydra's basic sweeper's, once its run
  raised -- leaves `case_errored.json` in its job directory, with its
  overrides, last exit code, attempts and why. Each counts, unless the job's
  directory holds a gate record written since its attempt started (its run
  wrote one before the job failed). A gate record older than that is an
  earlier run's in the same directory (a `--multirun` run again into its
  sweep directory, whose rerun takes the next stem), and the marker counts:
  the marker of a job given up keeps when its attempt started (`since`).
  A job that ran and failed leaves no marker (its record is judged), nor does
  one a retry passed, nor a lanelet sweeper's job whose run wrote its result
  and then crashed or timed out while it wound down (its verdict stands).

  The marker is also written **before each attempt**, saying the job did not
  finish (`"unfinished": true`, reason `did not finish ...`), and removed
  once the job ends with a verdict (passed or failed) or replaced by the
  marker of a job given up. So a job whose sweep died with it -- CARLA
  segfaulting it, the OOM killer, `SIGKILL`, Ctrl-C -- leaves the marker
  too, and counts. A job run again in the same directory replaces its old
  marker as it starts.

  In a directory several jobs of a lanelet sweep share (one
  `hydra.sweep.subdir` for all), the sweeper keeps the marker of the first
  job of the sweep given up there without a gate record of its own (#4079).
  Each later job there replaces it as it starts with its own unfinished
  marker, which carries the earlier job's marker as its `"given_up"`
  member. Once that later job has ended -- with a verdict, passed or
  failed, given up or refused -- or the sweep was interrupted (Ctrl-C,
  `SIGTERM`) while it ran, the sweeper writes the first job's marker again,
  its `since` later than every file then in the directory: no gate record
  or result there hides it, and the directory counts. A later job given up
  or refused there leaves no marker of its own; the sweep's exit status
  still reports it. A job given up after it wrote its gate record is judged
  by that record, as in a directory of its own: its marker is not kept, and
  a later job there removes it as before. Hydra's basic sweeper, which runs
  its cases one after another in the sweep's process, does the same for the
  cases of that process sharing a directory (#4082); it has no
  `--resume-from`.

  A `--resume-from` rerun keeps such a marker when it is that of a job the
  rerun skips and the gate counts it: the marker of a job given up, or the
  unfinished one of a job the sweep died in -- or, when that one carries a
  `"given_up"` member, the earlier job the member names. In a directory
  only skipped jobs share, the rerun runs no job, and writes the member's
  marker back before its first job. The job is told by the overrides of its
  case, which lead the marker's overrides; the run's own command-line
  overrides, which follow them, may differ between the runs, but the
  rerun must expand the same cases. One whose command line changes a case's
  own overrides (a seed or a value the sweep's grid reads) no longer
  recognises the skipped job's marker, which then goes: telling
  the jobs apart by less would keep the old marker of a job the rerun runs
  again and refuse it once it passes. A marker that is, or cannot be told
  from, that of a job the rerun runs again is replaced as that job starts,
  and the job decides afresh. A rerun without `--resume-from` decides every
  job afresh.

  A sweep killed outright (`SIGKILL`, the OOM killer) while such a later job
  runs leaves that job's unfinished marker. The gate reads it as any
  unfinished marker: it counts, unless that job had already written its gate
  record or result, and then the first job's failure is not reported until
  a `--resume-from` rerun into the same sweep directory, expanding the same
  cases, restores it. Give each job a directory of its own (the default,
  `${hydra.job.num}`) to tell its jobs apart.

  An unfinished marker beside a run's result (`*_result.json`) written no
  earlier than the marker, and no gate record, does not count. A run writes
  its gate record before its result, so this job ran a scenario without a
  gate, which writes a result and no record, and was killed after writing
  it -- in the world reset or while its Rerun recordings were converted --
  before the marker was removed. A result older than the marker is an
  earlier run's in the same directory, and the marker counts. A marker of a
  job given up still counts beside a result, which may be an earlier
  attempt's, and so does a marker that cannot be read. Anything at the
  marker's name that is not a regular file -- a FIFO, a symbolic link, a
  directory -- is never opened (a FIFO would block the gate until something
  wrote to it, #3591): it is a marker that cannot be read, and counts. A
  symbolic link is not followed even to a marker the sweep wrote, so a job's
  marker cannot be made to read as one beside a newer result; a sweep writes
  its marker over whatever is at the name, a link too, rather than through
  it. So a copy of a sweep made of symbolic links (`cp -rs`) counts each of
  its markers as one that cannot be read: copy the files themselves.

  ```text
  scenario-gate: multirun/2026-11-06/12-00-00: 7 job(s) of the sweep raised, timed out, crashed or did not finish, and left no gate record (3 (timed out after 900s), 4 (crashed (SIGSEGV)), 5 (exit code 1), 6 (exit code 1), 7 (did not finish (its process died, or the sweep was stopped)), and 2 more); the gate would be judged over the runs that survived. Run them again, or pass --allow-unrecorded to judge the records there are
  ```

- A **lanelet sweep** (`hydra/sweeper=lanelet_constraint`) writes its plan,
  `sweep_plan.json`, into its sweep directory before it launches the first
  job: the directory and the overrides of every job it is about to run. A
  planned job whose directory holds no gate record, no marker and no result
  never ran -- the sweep was killed before it got there -- and counts. (A job
  with a result and no record ran a scenario without a gate.) Every job has
  an entry of its own, so the line's "of M planned" counts the jobs. In a
  directory several jobs share (one `hydra.sweep.subdir` for all), which
  holds the runs of every job that started there, each job's entry says
  whether it started (`"started"`, written `false` and set `true` by the
  sweeper as the job's first attempt starts), and one that never did counts,
  named by the directory and its place in the plan (`shared (planned job
  3)`): a sweep stopped or killed in a job there still reports the jobs after
  it (#4082). A sweep that
  is refused before it runs writes no plan; a sweep planned again into the
  same directory (`hydra.sweep.dir=` naming it again) replaces the plan there.
  A `--resume-from` rerun keeps the entries of the jobs it skips, whose
  outputs are still there -- in a shared directory, the first entries there,
  one per job it skips; every other earlier entry goes, so a new sweep
  into the directory, or a rerun that now expands to fewer jobs, is not
  refused for the earlier sweep's jobs it no longer has. A job the sweep runs
  replaces the earlier run's outputs too: before the job's first attempt the sweeper removes the run outputs
  (result, gate record, coverage file, ...) the earlier sweep left in its job
  directory, so each job is judged on its new run alone, not counted twice
  ([Lanelet Constraint Sweeping](usage.md#lanelet-constraint-sweeping)). An
  earlier sweep's numbered job directory the sweep has no job in (a rerun
  that now expands to fewer jobs) loses its runs' outputs, its marker, the
  services' logs, Hydra's job log and `.hydra/` configs, and goes when
  nothing else is left in it, so its records are not judged as runs of this
  sweep (#3427). A
  job the rerun planned but never reached (it was killed first) still holds
  the earlier sweep's outputs: each plan entry records when it was planned,
  and a record or result older than that does not count, so the job counts as
  never run.
  Only in a directory that no other job of the sweep maps to: in one several
  jobs share (one `hydra.sweep.subdir` for all) nothing is removed, so the
  runs of the jobs the rerun skips stay -- and so does the earlier run of a
  job it runs again, which is then judged beside the new one. Give each job a
  directory of its own (the default, `${hydra.job.num}`) to gate a rerun. A
  plan lists only the jobs its own run launches, so a sweep resumed into a
  new directory plans only the jobs from the resume point; the directory of
  the run it resumes keeps its plan and the marker of the job it was killed
  in, and is refused on its own. To gate a resumed sweep as a whole, resume
  it into the same `hydra.sweep.dir`.

  ```text
  scenario-gate: multirun/2026-11-06/12-00-00: 12 of 20 planned job(s) of the sweep never ran, and left no gate record (8, 9, 10, 11, 12, and 7 more); the gate would be judged over the runs that survived. Run them again, or pass --allow-unrecorded to judge the records there are
  ```

  **Hydra's basic sweeper** (a `--multirun` without
  `hydra/sweeper=lanelet_constraint`) creates each job's directory only as it
  reaches the job and writes no plan, so a basic sweep killed mid-run leaves
  the marker of the job it was running and **no trace of the jobs after
  it**: `scenario-gate` judges the jobs that ran as the whole sweep. Use the
  lanelet sweeper, or a batch, for runs a gate is to judge.

- A summary, manifest or sweep plan that cannot be read (a summary that is
  not a JSON array of objects included) refuses the set too, and
  `--allow-unrecorded` does not change that: what it left without a record
  cannot be told. Its line says so:

  ```text
  scenario-gate: outputs/2026-11-06/12-00-00/batch_results.json: the batch summary cannot be read (...); the cases it left without a record cannot be told, so the runs are not judged (--allow-unrecorded does not apply). Repair the file, or run the batch or sweep again
  ```

- A gate record named on its own (not a directory) is judged as it is.

The refusal does not tell the cases apart by logical scenario (a case that
raised may have raised before it knew its route, and wrote nothing to say
which it was), so one errored case of any scenario in the batch refuses the
set, with `--scenario` too. Run the cases again (`scenario-slurm resubmit`
for a SLURM batch), or pass `--allow-unrecorded` to judge the records there
are, the lines printed as warnings.

The runs are not given a failed record in their place: a run that raised
before its route was chosen has no case to record, a made-up one would skew
the case coverage and the cases a regression compares, and an attempt the
batch retried would leave a failure beside the retry that passed. The
batch's own list of what did not run is the one that is complete -- it holds
too the SLURM tasks killed before Python could write anything.

Records are grouped by the scenario id. Without `--document`, the gate a group
is judged against is the one its latest record (by file time) states; when
its records state different gates, or ran different versions of the document,
the report warns. The report lists each criterion with what the runs measured
and what the gate asks:

```markdown
## Left turn (`logical_left_turn`): FAILED

11 of 12 run(s) passed.

| Criterion | Measured | Required | Result |
|---|---|---|---|
| min_runs | 12 (12 run(s)) | >= 10 | pass |
| min_success_rate | 0.9167 (11 of 12 passed) | >= 0.95 | **FAIL** |
| min_case_coverage | 1 (12 of 12 case(s) on 1 map(s)) | >= 0.8 | pass |
| max_lateral_spread_m | 0.2213 (segment 1 at 45%, 60 station(s)) | <= 0.4 | pass |
```

Values are printed to four significant digits, except a failing one that
would then read as its threshold: it and the threshold are printed to the
fewest digits that tell them apart (`0.40004 ... <= 0.4 ... **FAIL**`, not
`0.4 ... <= 0.4`). A record that could not be read is listed under **Records
that could not be read**, after the title, and is not judged.

### Regression: a baseline against a candidate

Given two sets -- the runs of one version of the driver (the baseline) and of
the next (the candidate) -- each logical scenario either ran is judged on
both, **against one gate**: `--document`'s, else the one the candidate's
latest record states. What moved is then the runs, not the thresholds; a
baseline whose runs stated another gate is re-judged, with a warning (gates
are compared normalized, so a record that leaves out a default states the
same gate as one that spells it out).

Each criterion is compared:

| Change | Meaning |
|--------|---------|
| `regressed` | It passed on the baseline and fails on the candidate |
| `improved` | It failed and passes now |
| `worse` / `better` | Its verdict held and its value moved the wrong / right way (`>=` criteria: up is better; `<=`: down) |
| `same` | Neither moved |
| `new` / `dropped` | Only the candidate / only the baseline judged it |

and so is each case (the map, the route's lanelets and where its segments
split, as in the case coverage) both ran: a case every baseline run of passed
and a candidate run of failed is **newly failing**, one a baseline run of
failed and every candidate run of passed is **fixed**. Two cases over the same
lanelets are labelled with their split, a `|` where one segment ends and the
next begins (`Nishishinjuku [101|102,602]` and `Nishishinjuku [101,102|602]`).
When either side has a record without a split (a baseline recorded before it
was), the cases of those lanelets are compared by map and lanelets alone: each
side's runs of every split of them are summed into one case, labelled without
a split.

The candidate **regressed** when a criterion regressed, a case is newly
failing, or it did not run the scenario at all. The report always says so,
but by default only the **candidate's gate** decides the exit code: a case
that broke while the success rate still clears the gate is reported, and the
comparison passes. `--fail-on-regression` makes any regression fail it too,
for a release that must not lose a case it had. A scenario the candidate did
not run fails either way; one only the candidate ran is judged on its own.

```bash
# Strict: exit 1 on any regression, even inside the gate
scenario-gate runs/v1.4/ runs/v1.5/ --fail-on-regression
```

```markdown
## Left turn (`logical_left_turn`): PASSED, REGRESSED

- Baseline: 12 of 12 run(s) passed; gate passed
- Candidate: 11 of 12 run(s) passed; gate passed

| Criterion | Required | Baseline | Candidate | Change |
|---|---|---|---|---|
| min_runs | >= 10 | 12 | 12 | same |
| min_success_rate | >= 0.9 | 1 | 0.9167 | worse |
| max_lateral_spread_m | <= 0.4 | 0.1804 | 0.2213 | worse |

Newly failing cases:

- Nishishinjuku [101,102,602,301]: baseline 1/1 passed, candidate 0/1
```

| Exit code | Meaning |
|-----------|---------|
| `0` | Every gate judged passed (two sets: on the candidate; with `--fail-on-regression`, and nothing regressed) |
| `1` | A gate failed, or (two sets, `--fail-on-regression`) something regressed |
| `2` | Nothing to judge, a batch among the runs lists cases that raised, were never finished or have no outcome, or a `--multirun` job among them was given up, did not finish or (planned) never ran, and left no record (unless `--allow-unrecorded`; above), a batch summary, SLURM manifest or sweep plan could not be read (even with `--allow-unrecorded`), a record could not be read (not JSON, or malformed), a coverage file a record names is missing or could not be read, more than two sets, `--fail-on-regression` with one set, `--json` and `--markdown` name the same file, `--document` has no gate or its gate names a cover item twice in `coverage_items`, `--scenario` is not `--document`'s id, or the `--markdown` or `--json` file could not be written (each such path is named on stderr; the verdict printed to stdout is unchanged) |
| `130` | Stopped by Ctrl-C: `scenario-gate: interrupted` on stderr, not a traceback |

The JSON (`--json`) of one set holds a verdict per scenario (`verdicts`):
`passed`, `runs`, `passed_runs`, the `gate` judged, each criterion (`name`,
`passed`, `value`, `threshold`, `comparison`, `detail`), the `warnings`, the
`errors` (coverage files that are missing or could not be read; the run then exits `2` even
if `passed`) and the records' paths. Of two sets, it holds the `baseline` and `candidate`
paths and a comparison per scenario (`comparisons`): `passed` (the candidate's gate), `regressed`,
both verdicts, each criterion's `change` and `delta` (candidate less
baseline), the `newly_failing` and `fixed` cases, and the `warnings`: the
baseline verdict's (each prefixed `baseline: `), then the candidate verdict's
(`candidate: `), then the comparison's own. With nothing to judge (no
record, every record unreadable, or no record of the scenario asked for with
`--scenario`/`--document`) both outputs are still written, the `verdicts` or
`comparisons` empty, and the run exits `2`. A run refused before judging (a
bad `--document`, an unrecorded batch without `--allow-unrecorded`, an
unreadable batch summary, manifest or sweep plan, `--json` and `--markdown`
naming the same file) writes neither.

Either way it also holds, after those:

- `unreadable_records`: each record that could not be read (`path`,
  `reason`), not judged -- the verdicts are over the rest, and the run exits
  `2` even if they passed;
- `unwritable_outputs`: each output that could not be written (`path`,
  `reason`): the `--markdown` file (the JSON is written after it; a JSON that
  cannot be written does not exist to say so);
- `exit_code`: what `scenario-gate` exits with (above).

## In the Scenario Editor

The Scenario Editor edits the gate as YAML: the `gate` field of the scenario
inspector's *Logical scenario* fields, with the parameters, the sweep and the
route search ([Scenario Editor](scenario_editor.md#the-inspector)).

## Python API

```python
from pathlib import Path

from autoware_carla_scenario.authoring.models import GateSpec
from autoware_carla_scenario.gate import read_gate_record
from autoware_carla_scenario.gate.evaluate import (
    compare_all,
    find_gate_records,
    judge_all,
    load_gate_records,
)

records, errors = load_gate_records(find_gate_records([Path("outputs")]))
for verdict in judge_all(records, GateSpec(min_success_rate=0.9)):
    print(verdict.scenario, verdict.passed)
    print(verdict.to_markdown())

# Regression: a baseline's runs against a candidate's, under one gate
baseline, _ = load_gate_records(find_gate_records([Path("runs/v1.4")]))
for comparison in compare_all(baseline, records):
    print(comparison.scenario, comparison.regressed, comparison.newly_failing)
```

A hand-written scenario can leave a gate record too: the runner writes
whatever its `gate_record(result, file_stem)` method returns (a
`GateRecord`, or `None` for none); `DeclarativeScenario` is the one that does.
