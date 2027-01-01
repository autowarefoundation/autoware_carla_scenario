# Usage Guide

This guide explains how to use the `autoware-carla-scenario` package to run autonomous driving scenario tests in CARLA simulator.

## CLI Commands Overview

The package provides these CLI commands:

| Command | Framework | Purpose |
|---------|-----------|---------|
| [`scenario`](#scenario-scenario-runner) | Hydra | Run autonomous driving scenario tests in CARLA |
| [`scenario-expand`](logical_scenarios.md) | Hydra compose | Print the concrete scenarios of a scenario as JSON, without running anything |
| `scenario-new` | argparse | Scaffold a standalone scenario package |
| [`scenario-setup`](installation.md) | argparse | Download a CARLA server (CARLA 1.0 by default) for the runner to launch |
| [`scenario-check`](typecheck.md) | Hydra compose | Type-check scenarios with ty without running them (the static check the runner makes before a run) |
| [`scenario-slurm`](slurm.md#following-collecting-resubmitting) | argparse | Follow, collect, resubmit or cancel a batch run as SLURM array jobs (`launcher=slurm`) |
| [`scenario-flyte`](flyte.md#scenario-flyte) | argparse | List, run, collect or resubmit the tasks of a batch prepared for a Flyte workflow (`launcher=flyte`) |
| [`scenario-gate`](gate.md#judging-scenario-gate) | argparse | Judge logical scenarios' gates (runs, success rate, coverage, trajectory consistency) from their runs' gate records, or compare a baseline's runs with a candidate's for regressions |
| [`scenario-difftest`](difftest.md) | argparse | Run the same cases with two versions of a scenario package on mini-carla and compare their runs case by case (verdicts, trajectories, timing, collisions, metrics) |
| [`scenario-odd`](odd.md#checking-an-odd) | argparse | Check an ODD and show its buckets; `scenario-odd route` checks scenarios' planned routes against it on the Lanelet2 map |
| [`scenario-coverage`](coverage.md) | argparse | Merge the coverage files of scenario runs into an ODD/scenario coverage report |
| [`detect-no-3d-model`](#detect-no-3d-model-3d-model-detection) | argparse | Detect lanelets without a matching 3D ground model in CARLA |
| [`scenario-document`](#scenario-document-scenario-documents) | argparse | Validate, compile or export a Scenario IR document (the [Scenario Editor](scenario_editor.md)'s YAML), write a [recorded T4Scene](t4_scene.md#a-recorded-scene-as-a-scenario) as one or its runs [back](t4_scene.md#a-run-back-beside-its-recording) for judging, or write the editor's schema |
| [`scenario-agent`](coding_agents.md) | argparse | Install the scenario-writing skills into Claude Code or Codex and start the agent; needs the `agent` extra |
| [`scenario-editor-mcp`](coding_agents.md#with-the-web-scenario-editor) | argparse | The MCP server (stdio) that connects a coding agent to the web Scenario Editor; `scenario-agent --editor` starts it; needs the `agent` extra |
| [`scenario-hils`](hils.md) | argparse | Stream a run's ego to devices under test (CAN, GNSS, LiDAR, cameras); hilspy comes with the package (the `hils` extra adds nothing) |
| [`scenario-t4scene`](t4_scene.md) | argparse | Write runs' trajectory logs as T4Scenes (tier4/T4Scene) |
| [`scenario-wosac`](wosac.md) | argparse | Write runs' trajectory logs as WOSAC rollouts, and pack them as a submission |
| [`scenario-video`](#as-a-video) | argparse | Draw runs' trajectory logs as bird's-eye MP4 videos; needs `ffmpeg` |

---

## `scenario` - Scenario Runner

Runs autonomous driving scenario tests in CARLA. Uses [Hydra](https://hydra.cc/) for configuration management. Uses a CARLA server already listening on `server.host`/`server.port`, or, when `server.host` is a local host, launches one: `CARLA_EXECUTABLE`, else the one `scenario-setup` installed.

### How It Works

1. Parses the `scenario=...` argument (supports glob patterns for batch
   execution; one `scenario=` only, see below)
2. Composes a Hydra config from map, server, ego, entity, and scenario configs
3. Type-checks the scenario with ty and refuses it if it does not pass
   ([Static Check](typecheck.md); `typecheck=off` skips it)
4. Connects to the CARLA server and loads the specified map (OpenDRIVE or built-in)
5. Enables synchronous mode (fixed 20 Hz tick rate)
6. Spawns the ego vehicle at the configured Lanelet2 position (converted to CARLA coordinates) and starts the native CARLA recorder
7. Runs a warm-up phase (5 ticks with the vehicles held still, for physics stabilization)
8. Runs the init actions, starts the ego (`on_scenario_start`) and waits until it is ready
9. Releases the vehicles' brakes, enables autopilot and applies initial speeds
10. Executes the main tick loop, checking pass/fail conditions each tick
11. Writes the results as JSON, and the run's trajectory log as it goes
12. Resets the CARLA world (a map reload, or a soft reset with
    `server.world_reset=soft`) right before each scenario after the first, so every
    scenario starts on a clean world. After the last one, a server the run
    launched itself is stopped; one that was already running is reset once
    more and handed back asynchronous, as the first scenario found it (its
    world settings put back, the scenarios' actors destroyed; each scenario
    already shut its TrafficManager down), so that other clients -- a viewer, a
    bridge, a manual tool -- do not find it frozen at the last tick. That
    clean-up is best effort: a failure is logged, and the run's results stand

### Basic Usage

```bash
# Run a single scenario
uv run scenario scenario=intersection_passing/straight

# Run a left-turn variant
uv run scenario scenario=intersection_passing/left_turn

# Run traffic light compliance scenario
uv run scenario scenario=traffic_light_compliance/traffic_light_compliance

# Run a lane change scenario
uv run scenario scenario=lane_change/left

# Run a temporary stop scenario
uv run scenario scenario=temporary_stop/temporary_stop
```

`uv run scenario --help` prints Hydra's help -- the config groups and the
composed config -- followed by the runner's own flags, which it reads before
Hydra sees the command line: `--resume-from N` and `--resume-into DIR`
([Resume from a Specific Scenario](#resume-from-a-specific-scenario)) and
`--no-wait` ([SLURM](slurm.md)). `--hydra-help` is Hydra's own help. With
`--help`, `--cfg` or another flag that asks Hydra for no job, nothing runs,
so these flags are not refused where a run would refuse them.

### Batch Execution with Glob Patterns

When the `scenario=` value contains glob metacharacters (`*`, `?`, `[`), all matching scenario configs are executed sequentially in a single CARLA session:

```bash
# Run all intersection-passing variants
uv run scenario scenario='intersection_passing/*'

# Run all scenarios matching a partial pattern
uv run scenario scenario='intersection_passing/left_*'

# Run all lane-change scenarios
uv run scenario scenario='lane_change/*'

# Run everything
uv run scenario scenario='*/*'

# Run every lane-change scenario, however deep below lane_change/
uv run scenario scenario='lane_change/**'
```

`scenario=` names the scenarios once: given more than once with different
values (`scenario=cut_in/left scenario=lane_change/left`), it is refused with
`Error: scenario= is given more than once (...)` and exit 2, rather than
running one of them (#3144). Select them with one glob that matches them all
(`scenario='**/left'`; brace lists such as `'{a,b}'` are not read), or with
Hydra's own list, `--multirun scenario=cut_in/left,lane_change/left` (not
with `launcher=slurm` or `flyte`, whose batch reads the list as one name),
which runs each scenario once as configured, while a glob batch with
`--multirun` runs every case of each scenario's sweep. `scenario-check` and
`scenario-expand` refuse a repeated `scenario=` alike.

The pattern is matched as `scenario/{pattern}.yaml` under each config
directory: `*` stays within one path component, and a `**` component crosses
them. A trailing `**` means everything below it and is read as `**/*`, so
`lane_change/**` and `**` select every config below `lane_change/` and
`scenario/`. A `**` inside a component (`lane_change/**left`) is refused with
an error naming the pattern, and so is a pattern that could reach outside
`scenario/`: one starting with `/` (`/lane_change/*`) or with a `..` component
(`../*`). One ending in `/` (`lane_change/**/`) names a directory, not
configs, and is refused as well: write `lane_change/**`. A pattern that matches no config is refused too, naming the closest
ones and listing every config, as `scenario-check` and `scenario-expand`
refuse it; both exit 2 before anything runs. Only files are selected, and nothing hidden: a dangling symlink, or a
path with a component below `scenario/` that starts with `.` (an editor's
`.#default.yaml` lock link, a macOS `._default.yaml`, a `.git/` directory), is
no scenario, even when the pattern names it (#2481). The pattern means the
same on every supported Python version.

**Batch constraints:**

- All scenarios in a batch **must share the same map** (CARLA loads one map per session):
  the same `map.name`, `map.source`, `map.directory`, `map.lanelet2_path`,
  `map.xodr_path`, `map.projector_type` and `map.overwrite_xodr`, as
  configured. A batch whose cases differ in any of them is refused, naming the
  key and the cases (`map.no_3d_model_lanelet_ids` may differ: only a sweep's
  constraints read it)
- All scenarios in a batch **share one traffic backend**, built from the
  first case's config: the same `traffic.backend`, `traffic_manager.port` and
  `traffic.options` (the backend's own, its TrafficManager port among them),
  as configured. A batch whose cases differ in any of them is refused before
  anything runs, naming the key and the cases
  (`Error: batch scenarios must share one traffic backend, but
  traffic_manager.port differs: 8000 in A; 8100 in B. ...`). How the road
  users behave -- `traffic.vehicles`, `traffic.pedestrians` and
  `traffic.bicycles` -- is each case's own: the backend is handed a case's
  before it runs, and its coverage records what it drove with, so an ODD
  sweep drawing `traffic.vehicles.speed_factor` runs every case with its own
  draw (#3568). The same holds under `launcher=slurm` and `launcher=flyte`
- All scenarios in a batch **share one CARLA server, its backends and one
  ODD**, set up from the first case's config: the same `server` settings
  (`server.backend`, `cooldown_seconds`, `cooldown_max_retries`,
  `world_reset`, `reload_every`, `max_tick_rate_hz`, `fog_density_scale`,
  `quality_level`, `ray_tracing`, `mini_carla_maps_dir`, `packs_dir`, ...,
  and `server.host` and `server.port`, the server the batch dials; a SLURM or
  Flyte task moves every case of it to its own port alike) (#3572), the same `backends` settings (#3575), and the same
  `odd`, the ODD every case is measured against (#3573; names that define the
  same ODD, such as `odd=default` and `odd=null`, are one). A batch whose
  cases differ in any of them is refused before anything runs, naming the key
  and the cases (`Error: batch scenarios must share one CARLA server, but
  server.max_tick_rate_hz differs: None in A; 20 in B. ...`): set it on the
  command line, or run the cases as separate batches. Each case's `odd_case`
  and the ODD its sweep draws from (`sweep.odd_sample.odd`) are its own. The
  same holds under `launcher=slurm` and `launcher=flyte`
- A scenario the glob picked that does not fit the map -- its
  `scenario.required_map` names another `map.name` (the `adversity` cases,
  written for Town10HD_Opt), or a lanelet id it names (`ego.spawn_lanelet_id`,
  `ego.goal_lanelet_id`, `ego.waypoint_lanelet_ids`, an adversity's
  `scenario.npc_lanelet_id`) is no lanelet of the Lanelet2 map it resolved --
  is skipped with a warning naming it and why
  (`WARNING ...: Skipping adversity/cut_in (picked by scenario=*/*): it does
  not fit the map: ...`, then one line listing every scenario skipped), and
  the rest run: a glob over every scenario cannot fit every map, so
  `scenario='*/*'` on the default map runs every scenario but `adversity/*`,
  and `scenario='*/*' map=town10hd_opt` the ones written for Town10HD_Opt
  (#2253). With `--multirun` the lanelets a scenario's sweep picks
  (`sweep.constraints` keys, the lanelet keys `sweep.bindings` derives from
  each pick, such as a `route_through` goal, and a `sweep.route`'s spawn and
  goal) are not checked here: the sweep picks them on the map. A skipped scenario is not a
  case of the batch: `batch_results.json` does not list it. When every
  scenario the glob picked is skipped, the batch exits 1 with
  `Error: no scenario that scenario=<glob> matches fits map '<map.name>': ...`.
  A scenario named alone (no glob characters: `scenario=adversity/cut_in`) is
  refused for it rather than skipped, as is a case of a sweep (`--multirun`,
  `hydra/sweeper=lanelet_constraint`, `map=a,b`); a SLURM batch and
  `scenario-expand` skip a glob's scenarios as a local
  batch does
- A config value a case would refuse -- an unknown `server.world_reset`, a
  `scenario.timeout_seconds` that is not positive, a `server.port` out of
  range, a NaN, negative or too long (above about 9.2e17 s, more 0.1 s
  steps than the wait can count) `server.cooldown_seconds`, a
  `server.max_tick_rate_hz` or `server.fog_density_scale` that is not a
  finite number above 0, a `server.cooldown_max_retries` or
  `server.reload_every` that is not a whole number, a seed or count that is
  not one ([One Seed for the Whole Run](#one-seed-for-the-whole-run)), an
  `environment.*` value that is not a number, a `t4scene.step_s` that is not a multiple of the tick, ... -- is
  refused for every case before any scenario is built or the map is resolved,
  locally as under `launcher=slurm`: the batch prints
  `Error: <case>: <key> ...`, naming the case refused, and exits 1, a
  configuration error as a single run's is (`HYDRA_FULL_ERROR=1` shows the
  traceback). With `--multirun` each scenario's config is checked before its
  sweep reads the map, as the lanelet sweeper checks it, and reported as
  `Error: <scenario>: <key> ...`
- A command line that does not compose -- an override naming a key the
  config does not have (`ego.spawn_lanelt_id=10`) -- is reported as
  `scenario-check` and `scenario-expand` report it: one
  `Error: <scenario>: could not override ...` message with the closest key,
  and exit 2, before anything runs (`HYDRA_FULL_ERROR=1` shows the traceback)
- `--help`, `--hydra-help`, `--info` and `--cfg job` (or `hydra`, `all`) run
  no batch: Hydra answers them for the first scenario the glob matches, and
  a `Note:` on stderr names it
- Results are written to `outputs/YYYY-MM-DD/HH-MM-SS/batch_results.json`
  (a batch started in the same second as another gets `HH-MM-SS-1`,
  then `HH-MM-SS-2`, ...: every batch has a directory of its own), or to the
  directory `hydra.run.dir=` names (`hydra.sweep.dir=` with `--multirun`),
  as for a single run. That directory is created if it does not exist; one
  that exists must be empty, since a batch's directory is its own: one that
  is not, or one given with `--resume-into`, is refused with
  `Error: ...` and exit 2 before anything runs (resume a batch in its
  directory with `--resume-into` alone). The other mode's key
  (`hydra.sweep.dir=` without `--multirun`) is ignored with a warning, as
  Hydra ignores it. The file
  is first written once the batch's pre-run checks have passed, just before
  its first case runs, with every case listed as `"passed": null,
  "pending": true` (as a SLURM batch's cases without an outcome are), and
  rewritten as each case ends, the cases not run yet still pending. So a
  batch that dies at any point from there on -- in its first case too --
  still lists every case, and
  [`scenario-gate`](gate.md#cases-that-raised-no-record-so-the-set-is-refused)
  refuses to judge it from the cases that finished alone. A batch refused before any case runs
  (a backend or an Autoware workspace that cannot run, CARLA not coming up)
  writes no summary. The summary written when the batch ends lists no
  pending case. Each entry names the file stem of its case's outputs
  (`"stem": "CutInScenario-1"`): a batch gives each case its stem before it
  runs, the scenario's class and then `-1`, `-2`, ... in the batch's order,
  so a case that raised before writing anything keeps its stem rather than
  hand it to the next case. A batch resumed into its own directory
  (`--resume-into`, [Resume from a Specific Scenario](#resume-from-a-specific-scenario))
  replaces the outputs of the cases it runs again by these stems
- `batch_results.json` is strict JSON, as each run's `_result.json` is: a
  number that is not finite (a TTC of infinity in a condition's details) is
  `null`, never `NaN` or `Infinity`, and so is a SLURM or Flyte task's
  record of a case (`slurm/results/<i>.json`). Text is written as it reads,
  but for what no UTF-8 file can hold (an error naming a file whose name is
  not UTF-8): it is its JSON escape (`"\udce9"`), never the end of the
  summary, though a strict parser outside Python may refuse such an escape. A
  resumed batch
  (`--resume-into`) rewrites such values of an older summary as `null`;
  `scenario-slurm collect` reports such values of a record an older worker
  wrote as `null` in `batch_results.json`, and leaves the record itself as it
  is
- A summary table is printed at the end with per-scenario pass/fail status;
  text the terminal's encoding cannot show (such a file name's lone
  surrogate) is printed as a backslash escape (`\udce9`) rather than ending
  the table; a stdout that writes surrogates back as bytes (the C locale,
  Python's UTF-8 mode) prints the file name's bytes as they are
- A case that cannot run at all -- its run raises on every attempt
  (`server.cooldown_max_retries`), e.g. a spawn point with no ground under it --
  does not end the batch: it is reported as `[ERROR]` with the error, its
  `batch_results.json` entry is `"passed": false` with `"error": true`, and the
  batch goes on with the next case. Ctrl+C still stops the batch
- A retry (`server.cooldown_max_retries`) runs on a reset world
  (`server.world_reset`): the world is reset right before every attempt that
  follows a run -- the next case's, or a retry's -- so the weather or frozen
  traffic lights the failed attempt set do not carry into it
- A reset that fails -- the map load timing out, say -- raises (#2243), and
  is the failure of the attempt it comes before: that
  attempt is retried, or the case is reported as `[ERROR]`, and the batch
  goes on. The case that ran before the reset keeps its verdict, and is not
  run again (#1941). Between cases the world is reset first, and
  `server.cooldown_seconds` is waited after it -- in a SLURM task too, whose
  queue runs one case at a time (#2584). No cooldown comes before the first
  case on a freshly started server
- A CARLA server the batch started that dies mid-batch is restarted before the
  next attempt (a retry, or the next case), with the map loaded again, so the
  cases after the crash run rather than spend their attempts on a server that
  is gone. The run the server died in is torn down in seconds, not a minute a
  call: once a tick times out, the runner pings the server, and when it is
  gone waits at most 2 s on each call the teardown still makes, until the
  run ends (#3459). A
  restart that fails is that attempt's failure. A server the batch
  reused (already running when it started) is never restarted
- A scenario with a `sweep:` section runs once, as configured; add `--multirun`
  to run every case of it (see [Running every sweep case in a batch](#running-every-sweep-case-in-a-batch))

#### Running every sweep case in a batch

With `--multirun`, a batch expands each scenario's `sweep:` -- lanelet
constraints, a route search, the [ODD sampler](odd.md#sampling-scenarios-from-the-odd) --
into its cases, the same ones `scenario-expand` prints, and runs them all in
the one queue, against one CARLA session (and, with `autoware.launcher`, a
fresh Autoware per case):

```bash
# Every lanelet case of both cut-in scenarios
uv run scenario --multirun 'scenario=cut_in/*' map=town10hd_opt

# 10 cases per scenario drawn from the ODD
uv run scenario --multirun 'scenario=cut_in/*' map=town10hd_opt \
  +sweep.odd_sample.count=10 +sweep.odd_sample.strategy=coverage
```

Scenarios that draw from one ODD go on from each other's draws rather than
each draw the same cases: with `strategy: coverage` a later scenario aims at
what the earlier ones left uncovered (see
[Sampling scenarios from the ODD](odd.md#sampling-scenarios-from-the-odd)).
A draw whose cases `sweep.relations` or `sweep.case_tags_filter` drop never
runs, so it is not counted (#4183).

A scenario with more than one case is listed as `name#k` in the summary, and
`batch_results.json` gives each case its `overrides`. `hydra/sweeper=...` may
be given but is not needed: the batch is the sweeper.

Two sweep keys are the lanelet sweeper's alone (#3386). A batch refuses
`sweep.resume_from` rather than ignore it and run the cases it would skip:
`Error: <scenario>: sweep.resume_from is 3, which a --multirun batch does not
read; a batch resumes with --resume-from N, which counts cases across the
whole batch`, exit 1, before anything runs or, with `launcher=slurm` or
`launcher=flyte`, is submitted
([Resume from a Specific Scenario](#resume-from-a-specific-scenario)). Unset
-- `null`, or `0` -- is taken; a bool or `0.0` is refused, as the sweeper
refuses it. A batch runs its cases in one queue, with no hard per-case
timeout, so it does not apply `sweep.job_timeout_seconds` either; a scenario
setting it (as [one for Autoware](autoware.md) may) still runs, with one
`Warning: <scenario>: sweep.job_timeout_seconds is 900, which a --multirun
batch does not apply ...` (none for `null` or `0`).

A scenario whose sweep expands to no case (its constraints, route or ODD
sample match nothing on the map) is refused as the lanelet sweeper refuses
it: the batch prints `Error: <scenario>: the sweep expands to no case ...` for
each such scenario of the glob and exits 1 before anything runs, even when the
other scenarios have cases. A scenario without a `sweep:` is one case, never
refused. An exported scenario on a map of its own composed on another map
(`map=<id>_map` left out) is refused the same way, before its sweep reads any
map:
`Error: <scenario>: scenario '<id>' runs on the map its document names, but ...`
([Running an authored scenario](scenario_editor.md#running-an-authored-scenario)).
`launcher=slurm` expands the batch the same way, so it submits nothing.

On a SLURM cluster, `launcher=slurm` runs a batch's cases as array jobs, several
at once, each on a CARLA of its own, with the same outputs (off unless
selected; see [Running a Batch on SLURM](slurm.md)). It runs the scenarios
`scenario=` names (a glob, or one scenario): `launcher=slurm` without
`scenario=` is refused, `Error: launcher=slurm runs a batch: ...` and exit 2,
rather than running the default scenario here. One scenario runs under SLURM
only with `launcher=slurm` on the command line: a single run whose scenario's
config sets `launcher.type` is refused, exit 1, where it used to run here
([Configuration](slurm.md#configuration)):

```bash
uv run scenario --multirun 'scenario=cut_in/*' +sweep.odd_sample.count=24 \
  launcher=slurm launcher.array_parallelism=2
```

#### Several cases at once

`launcher=local launcher.jobs=N` runs N of a batch's cases at a time on this
machine, with nothing to install or submit:

```bash
uv run scenario --multirun 'scenario=cut_in/*' +sweep.odd_sample.count=24 \
  launcher=local launcher.jobs=4
```

The cases are spread evenly over N processes. Each runs its share one after
another in a queue of its own, on a CARLA server, a driver policy and an
Autoware stack (those the run starts) of its own, on ports no other one uses.
The outputs, `batch_results.json`, the summary and the exit status are those of
the same batch run in one process, so `scenario-gate` and `scenario-video` read
it alike. A job's `ROS_DOMAIN_ID` is also its own: the run's, or the next one no
other job on the machine holds.

| Key | Default | |
|---|---|---|
| `jobs` | `1` | cases that run at once, each job on a CARLA of its own; `1`: one after another in this process |
| `start_stagger_seconds` | `0` | no job starts sooner than this after another did |
| `port_base`, `port_slots`, `port_lock_dir` | `20000`, `1000`, `null` | each job's ports, as [SLURM's](slurm.md#ports): they replace `server.port` and `traffic_manager.port` |

- **How many.** A job needs what a whole run needs: on
  [mini-carla](mini_carla.md) about a core, on CARLA UE5 its GPU memory too. More
  jobs than the machine holds make each slower, and a job takes a few seconds to
  start (a CARLA UE5 about 50 s), so it pays off for more than a few short cases.
- **One scenario** is run as a batch too with `launcher.jobs` above 1:
  `scenario=<name> --multirun launcher=local launcher.jobs=4` runs every case of
  its sweep. A single run whose scenario's config sets `launcher.jobs` is refused.
- **Logs.** The run says how each case ended as it does; a job's own output is in
  `slurm/logs/local-0_<job>.log` in the batch's directory, and the end of it is
  shown when the job fails. A containerised backend's log is the job's own too,
  `backend_<name>-local-0_<job>.log` in the batch's directory. A case whose job died before running it is an
  `ERROR`.
- **Stopping it** (Ctrl-C, `SIGTERM`) stops every job and its CARLA. They also
  stop when the run is killed.
- **`--resume-into`** runs one case after another: it is refused with
  `launcher.jobs` above 1.

#### Resetting the world between cases

Between two cases of a batch (and between two cases of a SLURM task) the world
is reset, so that nothing of one case is in the next. `server.world_reset`
says how:

| `server.world_reset` | What happens | Cost per case (CARLA UE5, Town10HD_Opt) |
|----------------------|--------------|-----------------------------------------|
| `reload` (default)   | The map is loaded again: a new episode | ~5 s |
| `soft`               | The map stays loaded; the world is put back as it was right after the load | well under a second |

```bash
uv run scenario --multirun 'scenario=cut_in/*' map=town10hd_opt server.world_reset=soft
# Soft resets, with a full reload on every 10th reset anyway
uv run scenario --multirun 'scenario=cut_in/*' map=town10hd_opt \
  server.world_reset=soft server.reload_every=10
```

`soft` is opt-in: it is not yet shown that every case gives the same result
after a soft reset as after a reload (#282). Compare a sweep run both ways
before relying on it, and keep `reload` for results that have to be
order-independent until that is shown for your scenarios.

**What a soft reset does.** Right after the map is loaded (at the start, and
after every reload) the runner reads a *baseline* off the world: its actors,
the episode settings, the weather, every traffic light's green, yellow and red
times and whether it is frozen, and the spectator's transform. A soft reset
then, in this order:

1. stops the CARLA recorder (the run stops its own already; this catches one
   a failed run left going);
2. destroys every actor the baseline does not list -- sensors and controllers
   first, then walkers, vehicles and anything else (props, an ego an external
   stack spawned) -- and ticks the world. Traffic lights, traffic signs and the
   spectator are the map's and are never destroyed;
3. gives every traffic light its baseline timing back, resets all of them to
   the start of their cycle (`World.reset_all_traffic_lights()`) and freezes or
   unfreezes each as it was;
4. puts the weather and the spectator back, and ticks the world;
5. checks that no actor outside the baseline is left and that none of the
   map's is gone;
6. applies the baseline episode settings (asynchronous, as a loaded world is;
   the next run makes it synchronous again).

What the run itself cleans up is cleaned up as before, whatever the reset: the
ego, the conditions' sensors, the props, the T4 and Rerun sensors, the
recorder, and the traffic backend (closed after every run, which is what resets
the TrafficManager).

**When it loads the map instead.** The map is loaded, as with `reload`, when

- there is no baseline (the map was not loaded by this runner yet, or reading
  the baseline failed);
- the server runs another episode than the one the baseline was read in:
  another client loaded a world -- another map, or the same one -- on the
  server;
- any step above raises, an actor survives its destroy, or an actor of the map
  is gone;
- the world has a traffic light the baseline does not list (the server listed
  it only after the baseline was read): its timing and frozen state are not
  known, so whatever a case did to it could not be put back;
- a case switched the street or building lights (`EnvironmentAction`'s
  `street_lights` / `building_lights`, `environment.street_lights` /
  `environment.building_lights`): that turns CARLA's day/night cycle off, and
  neither the cycle nor each light can be read back or reliably put back as
  the freshly loaded world had them;
- `server.reload_every` is N > 0 and N - 1 soft resets have been done since
  the last load (every N-th reset is a reload; `1` is the same as `reload`).

A reload reads a new baseline, so the resets after it are soft again.

**What a soft reset cannot guarantee.** These differ from a reload, and a
scenario whose result depends on them can give a different result after a soft
reset:

- **The episode goes on.** The frame number and the episode's elapsed time keep
  counting, and actor ids keep growing (a fresh episode starts both again).
  The runner measures a case on its own clock from its first tick, so its
  conditions and timeouts do not see this, but anything that reads raw frame
  numbers, `elapsed_seconds` or actor ids does.
- **Traffic light phase.** The lights are reset to the start of their cycle,
  which is where a load leaves them too, but how far into it they are on the
  case's first tick may differ by the ticks the reset itself takes.
- **Vehicle and physics state.** The previous case's vehicles are destroyed and
  new ones spawned, but state the server keeps outside an actor (physics
  scene, pooled resources) is not reset. In the trials behind #282 an ego's
  gear differed on every tick from a fresh-world run of the same case.
- **What has no getter in the CARLA API.** Map layers unloaded with
  `World.unload_map_layer()`, environment objects toggled with
  `enable_environment_objects()`, lights switched through the `LightManager`
  by a scenario's own code, the pedestrians' cross factor and seed, and debug
  drawings still within their `life_time`. The framework changes none of
  these but the pedestrians' cross factor, which it puts back itself after
  starting each walker, and the lights, after which it loads the map (see
  above); a scenario that changes the others itself needs `reload`.
- **The TrafficManager.** It lives outside the episode, so a reload does not
  reset it either: the traffic backend's `close()` after each run is what does.

`server.world_reset` applies to the cases one batch runs in one queue
(`--multirun` with a glob or a `sweep:`, and the cases of one SLURM task). A
Hydra sweeper such as `hydra/sweeper=lanelet_constraint` runs each case as a
job of its own, which loads the map when it starts, so there is nothing to
reset between its cases.

### Selecting a Published HD Map

A map group can name a git repository instead of local files, and the map is
fetched into `~/autoware_data/maps` on first use -- the same directory
Autoware's own setup downloads maps into, so a machine that has run it clones
nothing for an unpinned source (`@main`). A source pinned to a commit, as
`map=town10hd_opt` is, never uses that unpacked copy, which records no revision:
it is cloned once under `~/autoware_data/maps/.repos/`
([maps.md](maps.md#pinning-and-why-it-matters)):

```bash
# Town10HD_Opt, as published for CARLA 0.10, pinned to a commit. The built-in
# scenario configs name Nishishinjuku lanelets, so place the ego on Town10's.
uv run scenario scenario=lane_change/left map=town10hd_opt \
  ego.spawn_lanelet_id=324 ego.spawn_s=10.0 ego.goal_lanelet_id=5650

# Any repository, any revision (quoted for Hydra as well: see maps.md)
uv run scenario map=town10hd_opt \
  "map.source='git+https://huggingface.co/datasets/OWNER/NAME@REF#maps/T'"

# A map directory on this machine, read in place
uv run scenario map=town10hd_opt map.directory=/path/to/autoware_maps/Town10HD_Opt
```

See [HD Maps from a Git Repository](maps.md).

### Lanelet Constraint Sweeping

The package ships a Hydra `Sweeper` plugin
(`hydra/sweeper=lanelet_constraint`) that expands a single scenario
config into one job per lanelet that matches a set of constraints,
optionally deriving per-job parameters via "bindings" (picks that end as
the same case once their bindings are applied give one job). Each scenario
YAML may declare its own `sweep:` section (see
`traffic_light_compliance.yaml` for an example).

Only this sweeper (or a glob batch with `--multirun`, see
[Running every sweep case in a batch](#running-every-sweep-case-in-a-batch))
expands a scenario's `sweep:`. A `--multirun` without `hydra/sweeper=` runs
Hydra's basic sweeper, which runs one job per combination of the command
line's own comma-separated values and ignores the scenario's `sweep:`.
When the command line sweeps nothing of its own (one job, the scenario as
configured) and the scenario has a `sweep:`, it warns, pointing to
`hydra/sweeper=lanelet_constraint` or a glob; a command line that sweeps a
value itself (`seed=1,2`, `'seed=range(0,32)'`, the rollouts of
[WOSAC](wosac.md)) runs those jobs of the scenario as configured, unwarned.
The lanelet sweeper does the reverse: it expands the scenario's `sweep:` and
not the command line's own sweeps. A Hydra sweep override given with
`hydra/sweeper=lanelet_constraint` (`seed=1,2`, `'seed=range(0,8)'`) would be
given to every case as it is, and no case would compose with it, so it is
refused before any map is loaded or case runs, with one line, `Error: the
lanelet_constraint sweeper does not expand Hydra sweep overrides (seed=1,2):
...`, and exit 2, as `scenario-expand` (below)
refuses it. To run a sweep's cases for several values of a key, enumerate them
in the scenario's sweep ([A grid of cases](#a-grid-of-cases): `sweep.constraints:
{<key>: [{type: values, values: [...]}]}`), or run each value with its own
command (`seed=1`, `seed=2`). `expand_sweep` and `expand_config`
(`autoware_carla_scenario.sweeper`) refuse one among their overrides the same
way, with a `ValueError` naming it.

`sweep.constraints` sweeps **one** parameter: it holds a single target key
(such as `ego.spawn_lanelet_id`) with its list of constraints, and every other
parameter a case needs is derived from the matched lanelet by
`sweep.bindings`. Only lanelets a vehicle drives on are matched: a crosswalk,
walkway, stairs, road shoulder, bicycle lane or parking lot never is, whatever
the constraints say, so a constraint that holds on a missing attribute (`not
has_adjacent`, `lanelet_length`, `not is_junction`) does not spawn the ego on
the kerb (#2730). The inner constraints of `previous_of` and `following_of`
still see every lanelet. A `sweep.constraints` with a second key of lanelet constraints
is refused with an error when the sweep is expanded, rather than searched
together with the first. Its other keys may name scalar parameters drawn from a
distribution instead ([Drawing scalar parameters from distributions](#drawing-scalar-parameters-from-distributions)).
So is a section of the wrong shape: `sweep.constraints` that is not a mapping
of its key to a list of constraints, `sweep.bindings` that is not a mapping of
keys to bindings (`{type: ...}`), and `sweep.exclude` that is not a mapping of
keys to lists. A constraint or binding with an unknown `type`, a key it does
not take (`has_adjacent` takes `value`, not `side`), a missing key it needs
or a value it refuses (a `route_through` `depth` that is not a whole number of
at least 1) is refused the same way, naming its type and the key. Each is the
one line `Error: <scenario>: ...` that the sweeper, `scenario-expand` and a
batch print for an invalid sweep.

A `sweep:` takes these keys and no others: `constraints`, `bindings`,
`exclude`, `route`, `odd_sample`, `samples`, `seed`, `relations`,
`distinct`, `derived`, `defaults`, `tags`, `case_tags_filter`, `case_index`,
`job_timeout_seconds` and `resume_from`. Any other key is refused the same
way when the sweep is expanded, naming it and the closest of these
(`sweep has unknown key constraint (did you mean constraints?); a sweep
takes ...`), rather than read as a missing section: a misspelled
`constraint:` ran the scenario once, as if it were concrete, a `relation:`
ran every case and a `sample: 5` one case instead of five (#3342).

A `stop_line_offset` binding places a spawn `offset` metres before the pick's
stop line. When that does not fit on the pick, it walks back through
predecessor lanelets, and moves **its own spawn's** lanelet with it: the
lanelet key beside the `s` it writes (`ego.spawn_s` moves
`ego.spawn_lanelet_id`, `ego.goal_s` moves `ego.goal_lanelet_id`,
`scenario.spawn_overrides.<entity>.s` moves
`scenario.spawn_overrides.<entity>.lanelet_id`). So an NPC placed 300 m before
the stop line walks back on its own while the ego stays on the pick. Where
the stop line is on a lanelet after the pick, more than `offset` metres in,
the spawn walks forward the same way: onto the lanelet that holds it, along
the lanes the binding followed to the line, rather than stopping at the
pick's end (#2730). When the swept key's own spawn walks forward, every
binding reads the lanelet it moved to as "the pick" (`matched` gives that
lanelet, `route_through` starts there). A walk of any other key has no
lanelet to move and is refused. A
`stop_line_approach` binding with the same offset names the same lanelet, and
two bindings that set one key to different values on a pick (a
`stop_line_approach` with another offset than its spawn's `stop_line_offset`,
say) are refused with an error rather than one silently winning:

```yaml
sweep:
  constraints:
    ego.spawn_lanelet_id:
      - type: has_traffic_light_stop_line
  bindings:
    ego.spawn_s: {type: stop_line_offset, offset: 2}
    scenario.spawn_overrides.npc1.s: {type: stop_line_offset, offset: 300}
    scenario.spawn_overrides.npc1.lanelet_id: {type: stop_line_approach, offset: 300}
```

The `offset` of `stop_line_offset` and `stop_line_approach` is a finite number
of metres, at least 0; a string (`"15"`), `.nan`, a bool or a negative offset
is refused with an error naming the binding. Since a walk of the swept key's
own spawn (`ego.spawn_s` when the sweep picks `ego.spawn_lanelet_id`)
replaces the pick, several picks that walk back to the same predecessor, or
forward to the same lanelet, can end as the same case. Each distinct case runs once, as the first of those
picks gives it, and the log names the picks that were merged.

A walk-back that runs out of predecessors before it has covered the offset
fails, and the sweep drops the pick with a warning naming how much road there
is behind the line: no spawn on that road is `offset` metres before it, so
every case a sweep expands to starts the full offset before its line (#2392),
whichever way the spawn walks (#2730).
At each step the walk-back takes the lane that leads in: a predecessor that is
not a left or right turn of the junction before, then the straightest (#3398), so a
pick is dropped when that lane runs out, even if another lane before it is
long enough. The shipped `intersection_passing` and `temporary_stop` sweeps
also require a lanelet before the pick (any lanelet, as `lanelet_length` of
0 m or more matches), which leaves out every pick with nothing before it
(#2350), including one whose line is far enough in for the offset to fit on
the pick.

```yaml
- type: following_of
  constraints:
    - type: lanelet_length
      value: 0.0
```

The walk-back steps onto a junction lanelet too, so a spawn
50 m before a turn's stop line can start before the junction behind it, where
the approach is shorter than that. A `lanelet_length` on the lanelet before
the pick cannot rule this out where the approach is split into several short
lanelets. `through_junction: false` keeps the walk-back off junction lanelets
(those tagged `turn_direction`, but not a turn pocket or the flare into one:
[Turn pockets](odd.md#turn-pockets)), along the straightest predecessor that is
not one: a pick whose road before the line is clear of
junctions for less than `offset` is dropped, so every case starts on the
approach to its own junction; so is a pick whose walk forward would land on
a junction lanelet. `stop_line_approach` takes it too, to land on the same
lanelet:

```yaml
sweep:
  bindings:
    ego.spawn_s:
      type: stop_line_offset
      offset: 50.0
      through_junction: false
```

A constraint sees the pick, not where a walk back or forward puts the spawn. Use
`sweep.exclude` to drop a case by the values it ends up with once its bindings
are applied. Each key lists the values a case may not hold there; numbers
compare by value, so `10` names `10.0` and a quoted `"10"` (a bool is not `1`
or `0`). A key no lanelet case can set would drop no case, so the expansion
refuses it before it matches the map, naming `sweep.exclude`, the key and
the keys the cases can set (#4126): a misspelling, or a key only the grid,
the config, an argument, the distributions or the ODD draws set
(`scenario.params.v`), none of which it reads. The keys a case can set are
the ones the sweep declares, whatever the map: the constraints' target key,
each `sweep.bindings` key, and the lanelet key beside a binding key that is
a spawn's `s` (`<prefix>.s` -> `<prefix>.lanelet_id`, `spawn_s` ->
`spawn_lanelet_id`, `goal_s` -> `goal_lanelet_id`), which a walk back or
forward moves -- declared even where no pick walks. A declared key is kept
when none of its values matches, as an empty
`${map.no_3d_model_lanelet_ids}` leaves it. For example,
this keeps a spawn walked back from a junction off the lanelets CARLA does not
draw:

```yaml
sweep:
  exclude:
    ego.spawn_lanelet_id: ${map.no_3d_model_lanelet_ids}
```

Picks that walk back to the same spawn can still differ in a binding -- the
turn lanes of a widening approach each lead out on a lane of their own, so
each is a case of its own, started at the same place. `sweep.distinct` keeps
one case for the values of its keys, the first pick's (in the order the
constraints match), and drops the others; a key a case does not set reads
the same for every case. A key no lanelet case sets (a misspelling, or a key
only the config, an argument, the distributions or the ODD draws set, none
of which it reads)
would read the same for every case and keep only the first, so the expansion
refuses it, naming `sweep.distinct`, the key and the keys the cases do set
(#3871). With `sweep.relations`, it keeps the first case the
relations hold for, so a start whose first pick a relation drops runs as its
next pick that passes (with `sweep.odd_sample` too, it keeps the first pick
before the ODD cases are drawn, and the relations then judge that one):

```yaml
sweep:
  distinct: [ego.spawn_lanelet_id, ego.spawn_s]
```

It needs a lanelet constraint, and is a list of keys.

A key whose value is a list -- the lanelets a `route_through` binding writes to
`scenario.expected_route_lanelet_ids`, say -- drops a case when any one of its
elements is listed, or when the whole list is (`[[6, 7]]` names the list
`[6,7]`). So `scenario.expected_route_lanelet_ids:
${map.no_3d_model_lanelet_ids}` drops a route through a lanelet CARLA does not
draw. A route search (`sweep.route`, [Logical Scenarios from Routes](logical_scenarios.md))
honours `sweep.exclude` too, on the spawn and goal it places and on
`scenario.route.lanelet_ids`, before it counts its cases. It refuses a key
no match sets, whatever the search finds: one other than
`ego.spawn_lanelet_id`, `ego.spawn_s`, `ego.goal_lanelet_id` and
`ego.goal_s` (a search without `ego_goal` sets no goal, but an export
excludes from it all the same) and the keys a match writes under
`scenario.route` (`lanelet_ids`, `index`, `start_s`, ...; not `case_count`)
(#4126). A declarative run
that was not expanded keeps its route off the lanelets
`scenario.route_exclude` lists, on the same keys, which an export sets to the
same `${map.no_3d_model_lanelet_ids}`.

A `route_through` binding gives the pick and the `depth` lanelets after it.
Where the graph forks, it follows the lowest id. With `through_junction: true`
it keeps going while the route's last lanelet is still in a junction, so a turn
whose junction is several lanelets long ends on the lane it comes out on:

```yaml
sweep:
  bindings:
    scenario.expected_route_lanelet_ids:
      type: route_through
      depth: 1
      through_junction: true
```

```bash
# Run a Hydra multirun over every lanelet whose `ego.spawn_lanelet_id`
# satisfies the scenario's `sweep.constraints`.
uv run scenario --multirun scenario=traffic_light_compliance/traffic_light_compliance \
  hydra/sweeper=lanelet_constraint

# Resume a sweep from job number N (1-indexed, at least 1).
uv run scenario --multirun scenario=traffic_light_compliance/traffic_light_compliance \
  hydra/sweeper=lanelet_constraint --resume-from 10
```

The resume point comes from `--resume-from N` on the command line or from
`sweep.resume_from` in the config (the lanelet sweeper's alone: a
`--multirun` batch of a glob, `launcher=slurm` or `launcher=flyte` refuses
it, and reads
`--resume-from N` only). The command line wins: with
`sweep.resume_from: 5` in the config, `--resume-from 10` resumes at job 10.
(`--resume-from` reaches the sweeper as the `SWEEP_RESUME_FROM` environment
variable, which you may also set yourself; it wins over the config the same
way, so unset a `SWEEP_RESUME_FROM` left over in your shell.) `--resume-from` takes a whole number of at least 1: `0`, a negative
value or one that is not an integer is a usage error, `Error: --resume-from
...` and exit 2, before anything runs. `sweep.resume_from` is a whole number
too; `0` or `null` (or leaving it out) means it is not set, and every job runs
unless `--resume-from` says otherwise. A `sweep.resume_from` that is a bool, a
float (`2.7`, or even `3.0`), a string or negative, and a `SWEEP_RESUME_FROM`
that is not a whole number, is refused with one line, `Error:
sweep.resume_from must be a whole number of at least 1 ...` (or `Error:
SWEEP_RESUME_FROM ...`), exit 2, before the map is loaded -- even when
`--resume-from` overrides it -- rather than truncated, read as 1 or as "run
every job", or raised as a traceback.

Sweeps write results under `multirun/YYYY-MM-DD/HH-MM-SS/<job-index>/`,
not `outputs/`. A sweep started in
the same second as another gets `HH-MM-SS-1`, then `HH-MM-SS-2`, ...: every
sweep has a directory of its own, unless `hydra.sweep.dir=` names one.

A failed, crashed or timed-out case does not stop the sweep: every case runs,
the sweeper logs `Sweep complete: P/N succeeded, F failed (T timed out).`, and
the process then exits 1 when any case failed (see [Exit Codes](#exit-codes)).
A case an invalid condition ended
([Why a run was invalid](#why-a-run-was-invalid)) did not test its scenario:
it is not retried (the lanelet sweeper logs `Scenario INVALID`), and is
left out of what the sweep counts, as a batch leaves it out (`P/N succeeded, F failed (T timed
out), I invalid.`). A sweep whose cases were all invalid tested nothing, and
exits 1 (`Sweep failed: all N case(s) were invalid: none tested its
scenario.`).

The sweeper runs each case in a forked process of its own. With
`server.cooldown_max_retries` it runs a case again only when it could not run:
its run raised (CARLA went away, a spawn failed), timed out
(`sweep.job_timeout_seconds`) or crashed. A case whose scenario ran to a
FAILED verdict is final and is not retried, as in a batch. So is a case
whose run wrote its result and then died while it wound down (converting its
Rerun recordings, stopping Autoware, the backends or the server): when a
case exits 1, times out or crashes, the sweeper first reads the result its
attempt wrote (none older than the attempt counts), and if there is one,
that verdict stands -- PASS, FAIL or INVALID (an invalid one counted apart,
not as a failure), logged as a late crash, not retried and its outputs kept.
The sweeper owns
these retries: the case's own queue does not retry it as well, so a case runs
at most `1 + server.cooldown_max_retries` times, as in a batch.
A retry runs in the case's job directory, and before it starts the sweeper
removes what the failed attempt wrote there (its result, coverage file,
trajectory log, recordings ...), as a batch and a SLURM worker do: the retry
takes the same file stem, so `scenario-gate` and the coverage merge read the
retry's outputs alone. The logs of the services a run starts there
(`backend_<name>.log`, `autoware-*.log`; a backend's and each Autoware
stack's are appended to by each attempt) are kept, so a case given up still
has the logs that explain it; an output that
cannot be removed is logged and the retry runs anyway, under the next free
stem.

A case run again into a job directory an earlier sweep wrote in
(`hydra.sweep.dir=` naming it again, a `--resume-from` rerun) replaces that
run: before its first attempt the sweeper removes the run outputs the earlier
sweep left there -- every file and directory named after a run's stem, its
result, gate record, coverage file, trajectory log, recordings, T4 dataset
... -- so the case takes the same stem again and `scenario-gate`, the
coverage merge and the sweep's verdict read the new run alone,
not both. Hydra's job log and `.hydra/` directory, the case's
`case_errored.json` (replaced as the case starts), the logs of the services
a run starts there (`backend_<name>.log`, `autoware-*.log`) and any other
file that is not a run's output are kept. A sweep into a new directory has
nothing to remove. Only a job directory that no other case of the sweep maps
to is cleaned: one several cases share (a `hydra.sweep.subdir=` that does not
tell the jobs apart) holds the runs of the cases a `--resume-from` skips,
and is left as it is -- so an earlier run of a case run again there stays
beside the new one, and `scenario-gate` and the coverage merge read both.
(A retry still removes every output its failed attempt left there, but for
the services' logs.)

A sweep run again into the same directory that now expands to fewer cases
(or a new sweep into it) has no case in the earlier sweep's job directories
past its last: after writing its plan, the sweeper removes from each
numbered job directory (`<sweep>/<n>`) that is no case of this sweep -- the
cases a `--resume-from` skips are cases of it -- the earlier runs' outputs,
the case's `case_errored.json`, the services' logs, Hydra's job log and
`.hydra/` configs, and then the directory, so that `scenario-gate`, the
coverage merge read this sweep's cases alone (#3427). Any
other file stays, and with it the directory, which then reads as a case
without a result. Nothing is removed unless every case of the sweep,
skipped or run, writes in the job directory named by its own number
(`<sweep>/<n>`, the default `hydra.sweep.subdir`), nor when the directory of
a case cannot be told. The earlier jobs are removed as soon as the plan is
written, before any case runs. Two sweeps sharing one `hydra.sweep.dir` at
the same time are not supported: each removes the other's jobs beyond its
own.

A case given up -- it raised, timed out or crashed on every attempt, or was
refused -- leaves `case_errored.json` in its job directory (its overrides,
last exit code, attempts and why): it wrote no result, so no gate record, and
[`scenario-gate`](gate.md#cases-that-raised-no-record-so-the-set-is-refused)
refuses the sweep's runs for it. A case of Hydra's basic sweeper (a
`--multirun` without `hydra/sweeper=lanelet_constraint`) whose run raised
leaves one too. The marker is also written before each attempt, saying the
case did not finish, and removed once it ends with a verdict: a case whose
sweep was killed with it (a segfault, the OOM killer, `SIGKILL`, Ctrl-C)
leaves it as well. A case whose scenario ran and failed leaves none, nor does
one a retry passed; one run again in the same directory replaces the marker
an earlier run left as it starts. In a job directory several cases of a
lanelet sweep share (one `hydra.sweep.subdir` for all), the marker of the
first case given up there without a gate record of its own is written again
once each later case in it has ended, however, or the sweep was interrupted
while it ran, dated after every file there: the gate counts it whatever the
other cases' records say. A case given up after it wrote its gate record is
judged by that record, as in a directory of its own. A later case given up
or refused there leaves no marker of its own. A `--resume-from` rerun keeps
the marker a case it skips left there -- given up, or unfinished when the
sweep died in that case -- told by the case's own overrides; that of a case
it runs again is replaced as the case starts. The rerun must expand the
same cases: one whose command line changes a case's own overrides (a seed
the sweep's grid reads) does not recognise the skipped case's marker, which
then goes, as before ([Cases that
raised](gate.md#cases-that-raised-no-record-so-the-set-is-refused), #4079).
Hydra's basic sweeper keeps the first given-up case's marker in a directory
its cases share in the same way (#4082).

Before it launches the first case, the lanelet sweeper writes the sweep's
plan, `sweep_plan.json`, into the sweep directory (`hydra.sweep.dir`): each
case's job directory and overrides. `scenario-gate` counts a planned case
that left no gate record, no marker and no result as one that never ran, so
a sweep killed in case 8 of 20 is not judged from cases 1-7 alone. Each case
has an entry of its own; in a job directory several cases share, whose
files cannot tell how many of them started, each entry also says whether
its case started (`"started"`), so the cases after the one a sweep was
stopped or killed in still count as never run (#4082). A sweep
run again into the same directory replaces the plan there; with
`--resume-from` it keeps the entries of the cases it skips and, like a sweep
without it, drops every other earlier case (#3146). Each entry records when
it was planned, and a marker, record or result older than that is an earlier
sweep's: a case the rerun never reached counts as never run (#2922). The
time is the plan file's, on the file system's clock; a clock stepping back,
or a file system whose clients set the times (NFS with skew, Lustre), can
only make a case that ran count as never run, which refuses the set.
Hydra's basic
sweeper creates each job directory only as it reaches the case and writes
no plan: a basic sweep killed mid-run leaves no trace of the cases it never
reached
([Gate](gate.md#cases-that-raised-no-record-so-the-set-is-refused)).

A case that timed out or crashed had no chance to stop the CARLA server it
launched; that server's watchdog stops it within about a second, giving it
10 s before `SIGKILL`. So before the next attempt -- a retry or the next case
-- the sweeper waits until the CARLA processes the case launched have exited
(at most 15 s, then it kills them), on top of `server.cooldown_seconds`: the
next case must neither reuse the dying server nor start one while it still
holds the port, even if the case was killed while its server was still
loading. A case that ended normally stopped its server itself, so nothing is
waited for; nor is a server the case did not launch (one you started
yourself, which it reused), which no case stops.

A sweep whose config sets a value its runs would refuse (a `t4scene.step_s`
that is not a multiple of the tick, a negative `server.cooldown_max_retries`,
an unknown `server.world_reset` or `traffic.backend`, a
`scenario.timeout_seconds` that is not positive, an unknown `ego.entity` or
`typecheck`, an `ego.spawn_lanelet_id`, `ego.goal_lanelet_id` or
`ego.waypoint_lanelet_ids` item that is not a whole number, a
`sweep.job_timeout_seconds` that is not a whole number of seconds, a
`sweep.resume_from` that is not a whole number, ...) exits
2 before the map is fetched or any case runs, naming the key, rather than have every case refuse
it in turn. So does one asking for an extra (`rerun`, `t4`) that is not
installed. A value only a case's own overrides set (its ODD draw, a
binding) is refused by that case, which ends the sweep with 2 as a refused
case does; outside a lanelet sweep the same value is a configuration error,
exit 1.

A sweep with no case to run exits 1 before anything runs, as a batch with no
case left does: its constraints, route or ODD sample match nothing on the map
(`the sweep expands to no case`), or `--resume-from` is past its last case.
A `--multirun` batch and `scenario-expand` refuse such a sweep
with the same message, naming the scenario. They refuse an invalid sweep (a
`sweep.case_index` that is not a whole number >= 0 or is past its cases, a constraint that does not parse, a
Lanelet2 map that is missing, unreadable or cannot be resolved, ...) the same
way, `Error: <scenario>: <why>`; a batch or `scenario-expand` of a glob
reports every scenario refused, not just the first, and runs or lists nothing.
The sweeper (`hydra/sweeper=lanelet_constraint`, a single scenario's
`--multirun`) refuses an invalid sweep the same way, before any case runs:
one line on stderr, `Error: <scenario>: <why>`, exit 1, no traceback. These
are a config with no `sweep` section, `sweep.constraints` naming more than
one key, what the expansion refuses (a `sweep.case_index` that is not a whole number >= 0 or is past its cases, a
constraint or binding that does not parse, a `sweep.odd_sample` setting or
`weights` file it refuses, ...), and a Lanelet2 map it cannot load, whose
`<why>` is `LaneletConstraintSweeper: <why>`, naming the map: a
`map.directory` that does not exist, a `map.source` that cannot be fetched, a
map cache whose root is not a directory (`AUTOWARE_DATA_DIR` naming a file),
or a `map.lanelet2_path` that is missing or that Lanelet2 cannot read. With
`HYDRA_FULL_ERROR=1` each is raised instead, traceback and all. Invalid
`controls` are refused in `scenario-expand`'s format, before the map is
loaded (so before a `map.source` is cloned): one line on stderr per problem,
`<scenario>: <path>: <why>` (see [Checking controls](odd.md#checking-controls)),
exit 1; unlike `scenario-expand`, the sweeper raises them instead with
`HYDRA_FULL_ERROR=1`. Every other error
the sweeper meets keeps Hydra's traceback.

Ctrl-C or `SIGTERM` stops the sweep and the case it is running. The case is
sent `SIGTERM`, so it stops its CARLA server and Autoware stack as on Ctrl-C,
and `SIGKILL` if it is still running 30 s later (a second Ctrl-C does not
wait). The sweep then exits 130 (Ctrl-C) or 143 (`SIGTERM`) and names the case
to resume from.

To get the concrete scenarios without running them (for example, to fan them
out over a cluster), use `scenario-expand`. It takes `scenario=` and Hydra
overrides as `scenario` does and prints JSON with one list of Hydra overrides
per concrete scenario. These are the same cases, in the same order, that the
sweeper runs. Of `scenario`'s flags, `--multirun` (`-m`) is taken and ignored,
as the listing is a `--multirun` batch's cases either way; any other
(`--resume-from`, `--cfg`, ...) is refused with
`Error: scenario-expand does not take <flag>` and exit 2. A Hydra sweep
override (`seed=1,2`, `'seed=range(0,8)'`) is refused too, with
`Error: scenario-expand does not expand Hydra sweep overrides (...)` and exit 2:
it is no case of the scenario's sweep (Hydra's basic sweeper runs the scenario
as configured once per value), so list each value's cases with its own
command (`seed=0`, `seed=1`, ...):

```bash
uv run scenario-expand scenario=traffic_light_compliance/traffic_light_compliance
# {"scenario": "...", "cases": [["ego.spawn_lanelet_id=5", "ego.spawn_s=18.62..."], ...]}
```

A scenario without a `sweep:` section is already concrete, so it expands to a
single empty case: `++sweep.case_index=0` keeps it, and a higher index is past
it and refused, as for a logical scenario. Only the Lanelet2 map is needed,
not a CARLA server. A
sweep that expands to no case is refused rather than listed as `"cases": []`:
`Error: <scenario>: the sweep expands to no case ...` on stderr, nothing on
stdout, exit 1. So is an invalid sweep -- a `sweep.case_index` that is not a whole number >= 0 or is past its cases,
a constraint or binding that does not parse, constraints for more than one
key, a Lanelet2 map that is missing, unreadable or cannot be resolved (a
`map.directory` that does not exist, a `map.source` that cannot be fetched or
whose map cache root is not a directory), ...: `Error: <scenario>: <why>` (`HYDRA_FULL_ERROR=1` shows its traceback
instead). As for `scenario` and `scenario-check`, a `scenario=` given more
than once with different values is refused: `Error: scenario= is given more
than once (...)` and exit 2 (#3144). Name the scenarios with one glob instead
(`scenario='cut_in/*'`, `scenario='**/left'`).

As with `scenario`, `scenario=` may be a glob. Each scenario it matches is
expanded with the same overrides and printed as its own JSON object, one per
line (JSON Lines), in the order a batch runs them (sorted by name). Each object
is the one that scenario prints on its own, `"scenario"` naming it:

```bash
uv run scenario-expand 'scenario=intersection_passing/*'
# {"scenario": "intersection_passing/left_turn", "cases": [...]}
# {"scenario": "intersection_passing/right_turn", "cases": [...]}
# ...
```

Every matched scenario is expanded before anything is printed. If one of them
fails (its `controls:` are invalid, its sweep is invalid or expands to no
case, or an override does not compose), each
failure goes to stderr headed by that scenario's name, nothing goes to stdout,
and the exit status is non-zero.

A *logical* scenario -- a document with a route search, whose `sweep:` holds
`route:` instead of `constraints:` -- expands to one case per route of the map
that matches its pattern, each with the ego's spawn and goal and the match
itself (`scenario.route.*`); see
[Logical Scenarios from Routes](logical_scenarios.md).

#### Drawing scalar parameters from distributions

A scalar parameter of the scenario -- a distance, a speed, a time -- can be
drawn for each case rather than fixed or listed by hand. In
`sweep.constraints`, map its key to the one distribution its value is drawn
from, beside the lanelet key, and say in `sweep.samples` how many times each
case runs:

```yaml
sweep:
  constraints:
    ego.spawn_lanelet_id:
      - type: previous_of
        constraints:
          - type: has_traffic_light_stop_line
    scenario.stop_line_distance_m:
      - type: uniform
        low: 0.5
        high: 3.0
    ego.initial_speed_kmh:
      - type: normal
        mean: 40.0
        std: 5.0
        low: 30.0      # optional: truncated to [low, high]
        high: 50.0
  samples: 6           # each lanelet case runs 6 times; 1 when not given
  seed: 7              # optional: the run's seed when not given
```

| `type` | Fields | Draws |
|---|---|---|
| `uniform` | `low`, `high` (`low < high`) | every value in `[low, high]` equally likely |
| `normal` | `mean`, `std` (`> 0`), optional `low`, `high` | a normal, truncated to `[low, high]` when bounds are given: drawn from its shape inside them, never clipped. A document's parameter with a `min` or `max` needs the bound on that side, so its draws stay inside the range ([What the validator checks](logical_scenarios.md#what-the-validator-checks)) |
| `values` | `values` (a list of distinct finite numbers, at least one, each of 9 decimals or fewer, as its override writes it, and no two that round alike to 1e-9) | nothing: every value is a case of its own -- see [A grid of cases](#a-grid-of-cases) |

Each case of the sweep -- a lanelet the constraints match, a route match, a
case drawn from the ODD, or the one case of a sweep with only distributions,
which needs no map -- runs `sweep.samples` times, each with a value of its own
for every distribution, written as an override (`scenario.stop_line_distance_m=1.734`),
rounded to 9 decimals, which no scenario parameter resolves finer. A value
rounding would move out of its distribution's `[low, high]` (a bound of more
than 9 decimals, #3658), or out of a relation the drawn values meet (#3245),
is written unrounded instead (`2.0000000004056457`), which reads back exactly.
Each value is drawn from a seed of its own, made of `sweep.seed` (else the
run's `seed`, else the default seed), the scenario's name (`scenario.name`), the
case's overrides (but a route case's `scenario.route.index` and
`scenario.route.case_count`, which say where it stands among the matches), the
sample's number and the key. So:

- the same config and seed draw the same values: two planners run on the same
  cases. The case's overrides are taken in sorted order, so a config whose
  grid keys, `sweep.bindings` or `sweep.derived` are written in another order
  draws the same values too. Before #3356 they were taken in the order the
  keys were written, so reordering them moved every case's values; the values
  every case draws changed with the fix;
- a case keeps its values when the sweep gains or loses other cases (a map
  update, a constraint changed): the values of lanelet 56's second sample do not
  depend on the lanelets beside it, nor a route match's on the other matches.
  Before #2607 a route case's seed held its index and the count of matches,
  so its values moved when another match appeared or was excluded; the values
  every route case draws changed with the fix;
- adding a distribution does not move the values the others draw;
- the seed uses `scenario.name`, the registered class name. For example,
  `cut_in/left` and `cut_in/right` both use `cut_in`. With the same seed,
  case overrides, sample index and distribution for `ego.initial_speed_kmh`,
  both variants draw the same speed. This lets you compare the two directions
  at matched speeds. To sample them separately, set a different `sweep.seed`
  for each variant and record both seeds for replay;
- `sweep.seed` draws another set of values without moving the run's other
  randomness (the traffic, the pedestrians), which follows the run's `seed`. It seeds
  only these draws: the ODD sample's follow `sweep.odd_sample.seed`, so a
  `sweep.seed` in a sweep with no distribution is refused (#3125).

To see the pairing without running CARLA, replace each side's lanelet sweep
with the same speed distribution. This removes differences in lanelet
overrides so you can compare the speed draws sample by sample.

```bash
scenario-expand scenario=cut_in/left '~sweep' \
  '+sweep={constraints: {ego.initial_speed_kmh: [{type: uniform, low: 20, high: 40}]}, samples: 2, seed: 41}'
scenario-expand scenario=cut_in/right '~sweep' \
  '+sweep={constraints: {ego.initial_speed_kmh: [{type: uniform, low: 20, high: 40}]}, samples: 2, seed: 41}'
```

For separate draws, keep `seed: 41` for the left and use `seed: 42` for the
right inside `+sweep`. Repeating either command replays its two speeds.

`sweep.case_index` counts the drawn cases.

A distribution with a field it does not take, a field missing or not a finite
number, `low` not below `high`, a `std` not above 0, a truncation too far into
the tail to draw from, or a list holding anything beside the one distribution
is refused, naming the key, as a bad constraint is; so is a `sweep.samples`
that is not a whole number of at least 1 and a `sweep.seed` that is not a whole
number from 0 to 2^31 - 1. A key drawn from a distribution may
not be set by a binding, a route match, the ODD sample or an override of the
run: the run would follow that value while the sweep said it was drawn. That
holds for an override of a key under it, and of one over it that sets it
as Hydra applies it -- a mapping that holds it
(`scenario={stop_line_distance_m: 2}`), a null or a delete -- but not for
a mapping without it, which Hydra merges around it, nor a config group's
selection (`scenario=cut_in/left`). Keys are compared by dotted segments
(`scenario.stop_line_distance_m_max` is another key).
The same holds for the keys a lanelet sweep or a route sweep sets in each
case (#4107): an override of the run may not set the constraints' target key
(`ego.spawn_lanelet_id`), a `sweep.bindings` key (`ego.spawn_s`,
`scenario.expected_route_lanelet_ids`, ...) or a key a binding's walk-back
moves, nor, in a route sweep, a key a match sets (`ego.spawn_*`, `ego.goal_*`,
`scenario.route.*`). The overrides come after each case, so the run would
follow the override in every case while the listing, `sweep_plan.json` and
the gate record the case's own value; the refusal names the key and what sets
it (`sweep.constraints sets ego.spawn_lanelet_id for each lanelet case (its
target key); an override may not set it too`). Pick one case with
`sweep.case_index`, or drop it with `sweep.exclude`, instead. An override of
any other key (`server.host=x`, `seed=7`) is taken as before.
A setting nothing in the sweep would read is refused rather than ignored
(#2607): `sweep.samples` above 1 without a distribution, `sweep.seed`
without one (#3125, a grid's values are enumerated and an ODD sample's draws
follow `sweep.odd_sample.seed`; refused in a sweep that expands nothing too),
`sweep.bindings`
without a lanelet constraint (whose pick they derive from), and
`sweep.exclude` without a lanelet constraint or a route search (whose cases it
drops), and `sweep.derived`, `sweep.tags` and `sweep.case_tags_filter` in a
sweep with no constraints, route search or `odd_sample` (no cases to set a
key on, tag or filter: the scenario would run once as if concrete, #2813).

#### Relations between parameters (Z3)

A distribution draws one parameter on its own, so it cannot say "the ego is
faster than the car it follows". `sweep.relations` can: a list of
expressions over the config's keys, which every case meets. They are solved
with the SMT solver [Z3](https://github.com/Z3Prover/z3)
(`autoware_carla_scenario.sweeper.relations`):

```yaml
sweep:
  constraints:
    ego.spawn_lanelet_id: [...]          # the map's part, as before
    ego.initial_speed_kmh:
      - {type: uniform, low: 20.0, high: 60.0}
    scenario.lead_speed_kmh:
      - {type: uniform, low: 10.0, high: 50.0}
    scenario.gap_m:
      - {type: normal, mean: 30.0, std: 10.0, low: 5.0}
  bindings:
    scenario.npc_lanelet_id: {type: adjacent, side: left}
  relations:
    - ego.initial_speed_kmh > scenario.lead_speed_kmh + 5
    - scenario.gap_m >= (ego.initial_speed_kmh - scenario.lead_speed_kmh) / 3.6 * 2
    - scenario.npc_lanelet_id not in [19, 27]
    - scenario.weather != "rain" or ego.initial_speed_kmh < 40
  samples: 10
```

The relations apply **after** the sweep is expanded. The map's part --
which lanelets, what lies beside them, where the stop line is -- stays the
constraints' and bindings'; each case they expand to (a lanelet, a route
match, an ODD sample) then holds its values, and the relations are solved
over them. A key a relation names is

- a parameter drawn from a distribution: a real number the relations solve
  for; or
- a value of the case: what the case sets (a binding, a route match, the ODD
  sample, an override of the run), else the scenario config's own value
  (`scenario.lead_speed_kmh: 30` in the scenario's YAML). It is a constant of
  that case: a number (an int such as a lanelet ID, or a float), a string (an
  enum's name too) or a bool. A key the case and the config hold nothing for
  (null, a list, a mapping, a missing key) is refused, naming the relation.

A key the config interpolates from another
(`scenario.lead_speed_kmh: ${scenario.ego_speed_kmh}`) reads as the case's
run resolves it: from the case's value of the key it is interpolated from,
when the case sets that one. This holds for `relations`, `tags`, `derived`
and a route search's expressions alike. The interpolation is followed
through other keys and into a resolver's arguments
(`${oc.select:scenario.ego_speed_kmh,0}` reads `scenario.ego_speed_kmh`).
A key the case sets itself (a grid key, a derived or drawn one, a binding, a
route match's, the ODD sample's, an override of the run) reads the case's
value, whatever the config interpolates it from. A key read from the config
that is interpolated from a key set only after it is read cannot be read so,
and is refused, naming both keys:

- for `relations`, `derived` and a route search, a key a distribution draws;
- for a `derived` term, its own or a later `derived` key, or a key the
  lanelet cases, the route's matches or the ODD sample set.

`tags` are read last, so they read every key of the case. A key whose
interpolation names its key by another (`${scenario.${scenario.which}}`) is
refused when a case reads it: which key it reads is not known before the run. A key
interpolated from inside a config group that a case selects (`traffic=sumo`
in a case's overrides) reads the composed config's group: the sweep does not
compose the case's groups.

An expression is made of keys (`a.b.c`), numbers, strings, `True`, `False`,
`+ - * /`, `abs()`, `min()`, `max()`, the comparisons `< <= > >= == !=`
(chained too: `0 < a.x < b.y`), `in [...]` and `not in [...]` (a list of
literals), and `and`, `or`, `not`; a bool key is a condition of its own. `<
<= > >=` and arithmetic take numbers; `==`, `!=` and `in` take values of one
type. It is parsed, never run as Python. A relation that divides by zero
fails, as in Python, and `and` and `or` stop at the operand that decides:
`speed == 0 or gap / speed > 2` holds at speed 0, `gap / speed > 2` and
`not (gap / speed > 2)` do not.

`key[i]` (a whole number `i` from 0) is the `i`-th element of a list the case
holds, a value of that case: `scenario.route.segment_ends[0]` is where the
route match's first segment ends, so
`scenario.gap_m + 10 <= scenario.route.segment_ends[0]` keeps a drawn gap
within the road the case's route found, case by case, instead of a route
condition that every draw must fit. A case whose list is shorter, or holds no
number, string or bool there, is refused naming the relation. An element the
config interpolates (`ends: [${scenario.road_m}, 500]`), or one of a list it
interpolates, reads as a key the config interpolates does (above): the case's
resolved value, and refused when interpolated from a key a distribution draws.

The case's timeout, `scenario.timeout_seconds`, is a value of the case too:
the route search's `timeout` for the match where it sets one, else the
document's own `timeout_seconds` (the export writes it in `sweep.defaults`
when a relation reads it). A road user too slow to clear within the run --
the ego waits for it, rightly, and the run times out -- is kept out by a
relation over it: `40 / scenario.params.vr_ms <= scenario.timeout_seconds`.

For each case:

1. Z3 checks that the relations can hold with the case's values and within
   the distributions' bounds. When they cannot, the case is dropped; the log
   says how many were, and for the first which relations conflict (Z3's
   unsat core). A sweep with no case left is an error. Relations over the
   case's values alone are therefore a filter of cases
   (`scenario.npc_lanelet_id not in [19, 27]`), each decided as Python
   evaluates it, as `sweep.tags` are (`v / 3.6 >= 10` holds at
   `v = 36`). So is the part over the case's values alone of a relation
   that names drawn parameters too: `v / 3.6 >= 10 and gap < 3` keeps
   `v = 36`. Relations naming only drawn
   parameters are checked before the map loads, so `scenario-expand` refuses
   them at once.
2. Each related parameter's range is narrowed to the values the relations
   leave it (Z3 minimising and maximising it). This removes no solution, so
   it only makes the next step faster.
3. Values are drawn from the distributions, truncated to those ranges, until
   a draw meets every relation: the values follow the distributions
   **conditioned on the relations** (uniform `x`, `y` on `[0, 1]` with `x >
   y` draws `x` with mean 2/3). Each case still runs `sweep.samples` times.
4. If 1000 draws meet none (an equality, which a continuous draw meets with
   probability 0, or a very narrow region), the related parameters are drawn
   one after another, in key order, each within what the relations leave it
   given those drawn before it; a parameter none of whose draws fits takes
   one of up to 8 of the values the relations allow, picked with the draw's
   random state (`x in [5, 25]` draws 5 or 25). Every case still meets the
   relations, but the values are no longer exactly the conditioned
   distribution, and a warning says so. Every draw tries the 1000 draws
   first, and this step starts from the draw's random state as it was before
   them, so what a case draws depends on its own seed alone: a case keeps its
   values whichever cases come before it in the sweep.

The related parameters are drawn together from a seed of their own, made like
a distribution's; a parameter in no relation draws exactly what it drew
without relations, so adding a relation moves only the values it relates.
Relations are linear in practice: a product of two drawn parameters (or a
division by one) is non-linear, which Z3 may not decide (an error). Step 2
leaves such a relation out, so it narrows no range; the linear relations still
narrow every parameter, those it names too (`gap <= 5` beside `gap >= v / 3.6 *
ttc` draws `gap` within 0 to 5). In step 4, the relation also narrows a
parameter drawn after the others of the product, being linear once they are
drawn. Steps 1, 3 and 4 still hold every draw to the relation. A product with a value of the
case (`gap >= v / 3.6 * ttc` with `ttc` a grid value) is linear. A relation
that does not parse, holds something else than the shapes above, gives an
operand the wrong type (`ego.initial_speed_kmh == "fast"`; a string where the
case's value is a number), or a `sweep.relations` with nothing to expand (no
constraints, route or ODD sample) is refused, naming the item
(`sweep.relations[1]`).

A map quantity the case does not hold as a value (a lanelet's length, its
speed limit) cannot be named: the constraints only select lanelets by it.

#### A grid of cases

A test protocol is often a matrix rather than a distribution: Euro NCAP runs
CCRs at every VUT speed from 10 to 80 km/h and every impact location. A key
whose distribution is `type: values` is **enumerated**: each value is a case,
and several such keys make the product of their values (the first key varying
slowest). Beside it, `sweep.derived`, `sweep.defaults`, `sweep.tags` and
`sweep.case_tags_filter` lay out the rest of the grid
(`autoware_carla_scenario.sweeper.grid`):

```yaml
sweep:
  constraints:
    scenario.vut_speed_kmh:
      - {type: values, values: [10, 20, 30, 40, 50, 60, 70, 80]}
    scenario.impact_location_pct:
      - {type: values, values: [-50, -25, 0, 25, 50]}
  derived:                         # set per combination, in this order
    scenario.target_speed_kmh: "scenario.vut_speed_kmh / 2"
  defaults:                        # a key no case or config sets holds this
    scenario.margin_m: 2.0
  relations:                       # a combination they do not hold for is dropped
    - scenario.vut_speed_kmh >= 20 or scenario.impact_location_pct == 0
  tags:                            # each case carries the tags that hold for it
    standard: "scenario.impact_location_pct >= -25 and scenario.impact_location_pct <= 25"
    extended: "scenario.impact_location_pct < -25 or scenario.impact_location_pct > 25"
  case_tags_filter: []             # e.g. [standard]: keep the cases tagged so
```

- The enumerated cases multiply the sweep's others: every lanelet case, every
  route match, each with every combination. A `sweep.route` whose distances
  and lengths are expressions over `scenario.params.<name>` (an exported
  document's, [Route search expressions](logical_scenarios.md#route-search-expressions))
  is searched per combination, once per distinct route, each combination
  running on its own matches. Drawn distributions (`uniform`, `normal`) are
  then drawn `sweep.samples` times for each, as above; `sweep.samples` above
  1 still needs one.
- `derived` sets a key per combination from an expression in the relations'
  grammar (numbers and `+ - * /`, `abs`, `min`, `max`) over the enumerated
  keys, earlier derived keys, `defaults` and the config's own values (a key
  the config interpolates from an enumerated or earlier derived key reads the
  combination's value), each read as the case holds it -- an element `key[i]`
  of a list the case holds too, as relations read it. It may not read a drawn
  key (they are drawn after the grid is laid out), or one the config
  interpolates from it, nor be a constraint's key too. To tie one parameter to another -- a target speed to
  the VUT's -- derive it: a relation `a == b` would be met by a drawn value
  with probability 0.
- `defaults` stand in for a key that neither the case nor the config holds
  (a document parameter's `scenario.params.<name>: null`, or a run's override
  setting it to null: `key=null`, `~key`): `derived`, `tags`, `relations` and
  a route search's expressions read them. A run does not.
- `relations` filter the combinations as they filter any case, a derived key
  and a default being the case's constants.
- `tags` name conditions; every case carries the tags that hold for it as
  `scenario.case_tags=[standard]` (a config with `sweep.tags` declares
  `scenario.case_tags: []`, as an exported document does), which the run
  logs. `case_tags_filter` keeps the cases carrying at least one of the tags it
  lists, before `sweep.case_index` counts them:
  `scenario-expand scenario=ccrs ++sweep.case_tags_filter=[standard]`.
- An override of the run may not set a key the grid sets (refused, naming
  it); filter the grid instead.
- Nor may the cases: a grid key a `sweep.bindings` entry, a route match or
  the ODD sample (a control's `key`) also sets is refused, and so is a
  `derived` term that reads one (the lanelet target, a binding's key, a
  route's `ego.spawn_*`, `ego.goal_*` or `scenario.route.*`, a key an ODD
  control draws) or an element of a list they set
  (`scenario.route.segment_ends[0]`), or a key the config interpolates from
  any of these: the grid is laid out before those cases, so the term would
  read the config's value, not the case's. `sweep.relations` and
  `sweep.tags` read the case's own values.

Refused before anything is expanded, naming the key: an empty or non-number
`values` list or a repeated value (two values that round alike to 1e-9 too,
which their overrides would write as one), a value of more than 9 decimals
(`2e-10`, which its override would write as `0`, a value the list does not
hold, #3658), a `derived` that does not parse, is a
condition, reads a drawn or later derived key, a tag named other than
`[a-z0-9_]+` or with a name Hydra reads as something other than a string
(`null`, `true`, `false`, `inf`, `nan`, a number such as `1`, `1e3` or
`1_000`), a tag condition that does not parse, a `case_tags_filter` naming a
tag `sweep.tags` does not define, and a `defaults` value that is no number,
string or bool. A derived key or tag that reads a key nothing holds, or a
derived division by zero, is refused when the case is expanded, and so is a
derived term that reads a string or a bool (a bool is not read as
1 or 0; refused as `sweep.relations` refuse it), a
tag condition comparing values of different types (a string or a bool with a
number, which would never hold, or always: refused as `sweep.relations`
refuse it) and a filter
that keeps no case.

### Resume from a Specific Scenario

When running large batches, you can skip already-completed scenarios.
`--resume-from N` starts at the *N*th scenario (1-indexed, as for a sweep);
in a `--multirun` batch it counts the expanded cases. *N* is a whole number of
at least 1: `--resume-from 0`, `--resume-from -3` or `--resume-from abc` is a
usage error, `Error: --resume-from ...` and exit 2, rather than a run of every
scenario:

```bash
# Resume from the 3rd scenario
uv run scenario scenario='intersection_passing/*' --resume-from 3
```

`--resume-from` is read by a batch (a scenario glob, with or without
`--multirun`, or `launcher=slurm`) and by the lanelet sweeper (`--multirun
hydra/sweeper=lanelet_constraint` on the command line,
[Lanelet Constraint Sweeping](#lanelet-constraint-sweeping)). Anywhere else
-- a single run, or Hydra's own sweeper (`--multirun` without
`hydra/sweeper=lanelet_constraint`) -- nothing would read it, and every case
would run; it is refused there, `Error: --resume-from resumes a batch ...`
and exit 2, before anything runs, as `--resume-into` is on a single run.
A batch reads the flag alone, not the lanelet sweeper's `sweep.resume_from`:
set in a `--multirun` batch's config, that is refused, pointing to
`--resume-from N`
([Running every sweep case in a batch](#running-every-sweep-case-in-a-batch)).

The resumed batch runs in a directory of its own, and the directory of the
batch it resumes still lists the cases it never finished as pending, so
[`scenario-gate`](gate.md#cases-that-raised-no-record-so-the-set-is-refused)
refuses the two as a set (exit 2), and with `--allow-unrecorded` would judge
a case killed after writing its gate record twice. To gate the batch as a
whole, resume it **into its own directory** with `--resume-into DIR`:

```bash
# Resume the batch in outputs/2026-11-07/12-00-00 at its first case without
# a result, in that directory
uv run scenario scenario='intersection_passing/*' \
  --resume-into outputs/2026-11-07/12-00-00

# Or from its 3rd case, running a finished case again
uv run scenario scenario='intersection_passing/*' \
  --resume-into outputs/2026-11-07/12-00-00 --resume-from 3
```

- Without `--resume-from`, it resumes at the first case the directory's
  `batch_results.json` has no result for (its first `"pending": true`
  entry); a batch with a result for every case is refused, since there is
  nothing left to run -- pass `--resume-from N` to run cases again.
- The cases before the resume point keep their entries and outputs. The
  summary is rewritten (in one rename, as every summary is) from their
  entries and the cases run now, the cases still to run pending, so the
  directory reads as one batch at every point, and once the resumed batch
  ends it lists no pending case. Its table and exit code are the whole
  batch's.
- Once the batch's pre-run checks have passed and the summary lists the
  cases to run as pending, the outputs those cases left in the directory --
  the result, gate record, coverage file, trajectory log, recordings, T4
  dataset, ... under each one's `stem` -- are removed, so each case is
  judged on its new run alone: the case that was running when the batch was
  killed is counted once, not once for its killed run and once more for the
  new one. Only the stems the summary records for the cases run again are
  touched.
- `DIR` must hold the summary of a local batch of the **same cases**: the
  same scenarios, `--multirun` or not, and the same sweep cases, in the same
  order, each with its stem. Anything else is refused with
  `Error: --resume-into DIR: ...` and exit 2, before anything is built or
  removed: a directory that does not exist or holds no `batch_results.json`,
  a summary that cannot be read or lists other cases, a SLURM batch's
  directory, a `--resume-from` past a case it has no result for, and a
  summary written before batches recorded their cases' stems (resume such a
  batch into a new directory, without `--resume-into`: which of its outputs
  belong to the cases run again cannot be told, so nothing is removed). A
  case whose stem is not its scenario class's is refused the same way, but
  only once the scenarios are built and statically checked and the map is
  resolved (which may fetch it), since the check needs each case's class;
  that is still before anything is removed or run. The summary does
  not record the command line's overrides: give the ones the batch ran with.
- If the summary cannot be rewritten before the outputs are removed (a full
  disk, an I/O error), nothing is removed or run: the batch stops with
  `Error: --resume-into DIR: the batch summary cannot be rewritten ...` and
  exit 2, and the directory is as it was.
- Nothing tells a batch that is still running from one that was killed:
  resume only a batch whose process has ended (stopped with Ctrl-C, killed,
  or stopped with `kill`), since a running one would go on writing the
  same directory.
- The batch's own logs in the directory are not replaced: each case's
  Autoware stack writes to `autoware-<stem>.log`, named by the case's stem
  (#2248), and a case run again appends to its log, so the resumed run
  follows the killed one in the same file, and a Docker stack's
  dependency and build logs (`autoware-deps-<host>_<pid>.log`,
  `autoware-build-<host>_<pid>.log`) are the resumed run's own.
- `--resume-into` is for a local batch: with `launcher=slurm`, or on a
  single run or a Hydra sweep (which resumes into its own directory with
  `hydra.sweep.dir=`, [Lanelet Constraint Sweeping](#lanelet-constraint-sweeping)),
  it is refused with exit 2.

### Overriding Configuration Parameters

Any nested Hydra parameter can be overridden from the command line:

```bash
# Select a different map
uv run scenario scenario=intersection_passing/straight map=nishishinjuku

# Connect to a remote CARLA server
uv run scenario scenario=intersection_passing/straight server.host=192.168.1.100 server.port=3000

# Change ego vehicle type and speed
uv run scenario scenario=intersection_passing/straight \
  ego.vehicle_type=vehicle.tesla.model3 \
  ego.initial_speed_kmh=30.0

# Override scenario-specific parameters
uv run scenario scenario=intersection_passing/straight scenario.timeout_seconds=30.0

# Change Traffic Manager port
uv run scenario scenario=intersection_passing/straight traffic_manager.port=8200
```

`server.port` and `traffic_manager.port` (and `traffic.options.port`) must be
TCP ports, integers within 1-65535; any other value (`0`, `70000`, `true`)
is refused before anything starts. `server.port` has no default to fall back
on, so `server.port=null` is refused too; `traffic_manager.port=null` (and
`traffic.options.port=null`) is the TrafficManager's default port, `8100`.

`server.port=auto` gives the run ports of its own, for runs side by side on
one machine. A run on a fixed port starts a server there only when none
answers, and otherwise runs on the one that does: two runs at once on the
defaults share one simulator and one TrafficManager port, and both fail.
With `auto` the run takes a slot of consecutive ports from 20000 that no
other run of yours holds and none of whose ports is in use, as a [SLURM
task](slurm.md#ports) does, and holds it until it ends. Its server (and
CARLA's streaming and secondary ports), its TrafficManager
(`traffic_manager.port` and the traffic backend's) and the bridges it hosts
(`autoware.address`, `driver.bridge.address`) move there, and a server of its
own starts on the slot. A batch's cases share one slot. The run's log names
the ports (`server.port=auto: this run's ports are ...`). A document's
preview on mini-carla (`autoware_carla_scenario.authoring.preview --backend
mini_carla`) runs so; one in-process, as the editor's Run, listens on no
port.

A key that a block does not take is refused before anything starts, naming
it, the closest key it takes and the keys it does take
(`Error: server.cooldown_second is no server setting, got 0 (did you mean
server.cooldown_seconds?): the settings are ...`). This applies to `server`,
`map`, `ego`, `entity`, `background_traffic` (and its `source` and `sink`),
`rerun`, `t4`, `t4scene`, `metrics`, `canvas`, `traffic_manager` and
`backends.ardy` (`backends.ardy.imag is no backends.ardy setting, got 'x'
(did you mean backends.ardy.image?): ...`, [Backends](backends.md)), as it
already did to `environment`, `sweep`, `driver`, `ros2`, `hils`, `traffic`,
`autoware` and `launcher` (#3579, #3882). Hydra already refuses a plain
override of a key the config does not declare (`ego.spawn_lanelt_id=10`),
but it accepts one added with `++`, and any key that a scenario's YAML or a
scenario package merges in. Such a key used to be ignored and its default used: a misspelled
`rerun.enable: true` wrote no recording, and
`background_traffic.source.vehicles_per_minut: 0` kept the default rate. The
key is refused whether or not its block is enabled, on every path (a single
run; a batch, local, SLURM or Flyte, before it is submitted; a lanelet
sweep) and before any scenario is built. `examples.run.CONFIG_BLOCK_KEYS`
lists the keys each block takes, and `ArdyBackend.setting_keys` those of
`backends.ardy`.

A misspelled top-level block is refused the same way
(`Error: backround_traffic is no top-level block (did you mean
background_traffic?): the blocks are ...`, #4108), from a scenario's YAML or
`++metric.heavy=true` alike: the run would have used the real block's
defaults. Only a key at least 0.8 alike to a block's name (difflib's ratio,
`examples.run.CONFIG_ROOT_KEY_CUTOFF`) is refused; a top-level key of a
scenario package's own that is further from every block (an interpolation
anchor, say) is taken. `examples.run.CONFIG_ROOT_KEYS` lists the blocks.

### One Seed for the Whole Run

`seed` (top level, `0` by default) is the one number every random draw of a run
follows, so the same seed runs the same scenario again:

```bash
uv run scenario scenario=intersection_passing/straight seed=42
```

A seed -- `seed`, `sweep.odd_sample.seed`, and each component's own below
(`background_traffic.seed`, `driver.random_seed`,
`driver.lidars[].noise_seed`) -- is a whole number from 0 to 2147483647
(`2**31 - 1`, `autoware_carla_scenario.seed.MAX_SEED`): `42` or `42.0`, not
`1.9`, a boolean, a string that is no integer, `-1` or `2147483648`, as a
route search's counts are ([Logical Scenarios](logical_scenarios.md)). The
upper bound is what the simulators take: CARLA's pedestrian seed is a 32-bit
unsigned integer and SUMO's `--seed` a 32-bit signed one, so a larger seed
used to fail every case once CARLA had started (#1560).
`sweep.odd_sample.count` is a whole number from 1 to 100000
(`autoware_carla_scenario.odd.sampler.MAX_SAMPLE_COUNT`): openodd's sampler
reserves room for every case up front, so a count near `2**32` aborted the
process and a larger one panicked past `except Exception`, and each case is a
run of its own (#2975). `sweep.odd_sample.flaky`'s `perturbations`,
`draws` and `directions` are capped likewise, at 4096, 1000000 and 100000
(`autoware_carla_scenario.odd.sampler.FLAKY_LIMITS`): openodd allocates
(`perturbations` + 1)² doubles per case it assesses, so 100000 aborted the
process asking for 80 GB (#4541, [ODD](odd.md)). Any other value is
refused before anything starts, naming the key, on every path: a single run,
a batch (local or SLURM), a lanelet sweep and `scenario-expand` (which reads
only `seed` and `sweep.odd_sample`). The driver's and its LiDARs' seeds are
refused when their config is built, with an `ego.entity=carla_driver` run's
other checks; being typed fields, they take no string at all, not even
`"7"`.

The other whole-number settings a run reads follow the same rule:
`background_traffic.source.initial_vehicles` and `.max_vehicles` (not
negative; `max_vehicles` may be null), `server.cooldown_max_retries` and
`server.reload_every` (not negative). `2.0` is 2, but `2.5` or `true` is
refused, naming the key, rather than run as 2 or 1. A null
`server.cooldown_max_retries` is no retry, as absent is, and a null
`server.cooldown_seconds` the default 2 s cooldown (`0` is none).

It is the seed of:

| What draws | Its own seed, which wins when set |
| --- | --- |
| The cases a sweep draws from the ODD (`sweep.odd_sample`), and the grip and visibility drawn for each | `sweep.odd_sample.seed` |
| The scenario: `BaseScenario.random_seed` | -- |
| The traffic backend: CARLA's TrafficManager (`set_random_device_seed`, each vehicle's parameter draws), SUMO (`--seed`, `netconvert --seed`, its own draws) | -- (the scenario's) |
| CARLA's pedestrian navigation (`World.set_pedestrians_seed`) | -- (the scenario's) |
| Background traffic | `background_traffic.seed` |
| `AdversarialTrafficAction`, `AdversityFeasibleCondition`, `TrafficSourceAction`, and the adversarial actions that draw (`JaywalkAction`, `StopCrossingAction`) | their `seed` argument (`Seed` in the editor) |
| The smart pedestrian's motion generator (`SmartPedestrianControllerAction`) | its `seed` argument |
| The driver policy's session (`DriveSessionRequest.random_seed`) | `driver.random_seed` |
| A LiDAR's weather noise (the run's seed mixed with the LiDAR's `logical_id`, so that each LiDAR draws its own) | `driver.lidars[].noise_seed` |

Every one of those seeds is `null` (`None` in Python) by default, and a null seed
is the run's. In Python the run's seed lives in `autoware_carla_scenario.seed`:
the runner sets it from the scenario's `random_seed` before `setup()` (and
`scenario` sets it from the config before it builds the scenario), and a
component built with `seed=None` takes it when it is built. A scenario that
draws for itself seeds its own generator from `self.random_seed`.

Each consumer of a seed draws from a stream of it of its own, not from
`random.Random(seed)` (#2798): `autoware_carla_scenario.seed.derived_seed(seed,
stream, label=None)` gives `2**62 + stream * 2**31 + seed`, one stream id per
consumer (the TrafficManager's and the hybrid backend's vehicles' parameters,
SUMO's routes and its parameter draws, the hybrid backend's routes), and, for
an action, `2**62 + 2**61 + (stream * 2**31 + seed) * 2**26 + key`, `key` a
26-bit FNV-1a hash of its label, not `hash()`, which Python salts per process.
Both are one-to-one over seeds and streams and past every seed and every NADE
stream, so:

- within a run, the streams are independent: where a background vehicle
  spawns (a `TrafficSourceAction`) says nothing of how it drives (the traffic
  backend's parameter draws), where both used to draw from `Random(seed)`;
- across runs, run `s`'s streams are none of run `s + 1`'s, so a batch over
  consecutive seeds -- the rollouts of a scenario -- draws independent runs,
  where the background traffic's rate source (`seed + 1`), SUMO's parameter
  draws (`seed + 1`) and the hybrid backend's routes (`seed + 2`) used to be
  the next runs' initial vehicles and TrafficManager draws;
- two actions of one kind draw apart when their labels differ: a
  `TrafficSourceAction` always draws
  from a stream keyed by its label, whether its seed is given or the run's,
  so `background_traffic`'s initial and rate sources take the same seed and
  place apart (the rate source used to take one past it); a
  `SmartPedestrianControllerAction` and an `AdversarialTrafficAction` built
  with `seed=None` key their stream by their label, as
  `AdversityFeasibleCondition` does. One given a `seed` keeps it: the
  pedestrian's generator is given that seed, and NADE draws its own streams
  of it ([Adversity](adversity.md)). Two left at their default label
  (`traffic_source`, `smart_pedestrian`, `adversarial_traffic`) still draw
  the same: give each its own `label`.

The same seed (and label) still draws the same, in every process. What a
given seed draws for the traffic backend's parameters and routes, the
background traffic, a traffic source and, with `seed=None`, a smart
pedestrian and NADE differs from earlier versions ([Migrating](migration.md)).

The seed is also what tells a scenario's rollouts apart: runs of one
scenario and different seeds are its rollouts, which `scenario-wosac` packs
for the Waymo Open Sim Agents Challenge. The run writes its seed, and the
digest of the scenario it ran without it, into its trajectory log
([WOSAC Rollouts](wosac.md#are-they-rollouts)).

A route search's `seed` (`sweep.route.seed`) is not one of them: unset, the
matches are not shuffled at all. A config with no `seed` key (a scenario
package's own `config.yaml` written before it existed) leaves the scenario the
`random_seed` it was built with.

### Hydra Configuration System

Configuration files are located in `src/autoware_carla_scenario/examples/conf/`:

```
conf/
├── config.yaml              # Root config (defines defaults and top-level overrides)
├── server/
│   └── localhost.yaml       # Server connection settings
├── ego/
│   └── default.yaml         # Ego vehicle settings
├── entity/
│   └── default.yaml         # Entity spawn and ground projection settings
├── driver/                  # External driver policy (ego.entity: carla_driver)
├── ros2/                    # Ego driven by ROS 2 nodes (ego.entity: ros2)
├── hils/                    # Ego driven by ECUs under test (ego.entity: hils)
├── traffic_manager/
│   └── default.yaml         # CARLA Traffic Manager settings
├── traffic/                 # Traffic backend: traffic_manager, sumo, hybrid, none
├── launcher/                # Who runs a batch's cases: local, slurm
├── hydra/help/
│   └── scenario.yaml        # `scenario --help` (hydra/sweeper=lanelet_constraint
│                            # is the sweeper plugin's own, not a file here)
├── map/
│   ├── nishishinjuku.yaml   # Map file paths and excluded lanelet IDs
│   └── town10hd_opt.yaml
└── scenario/
    ├── adversity/           # brake_check, cut_in, ignore_leader, jaywalking, nade, traffic_rule
    ├── cut_in/              # left, right
    ├── intersection_passing/
    │   ├── straight.yaml
    │   ├── left_turn.yaml
    │   ├── right_turn.yaml
    │   ├── right_turn_sweep.yaml
    │   └── straight_3npc.yaml
    ├── lane_change/
    │   ├── left.yaml
    │   └── right.yaml
    ├── lane_change_fail/
    │   ├── left.yaml
    │   └── right.yaml
    ├── pedestrian_dart_out/
    │   └── pedestrian_dart_out.yaml
    ├── temporary_stop/
    │   └── temporary_stop.yaml
    └── traffic_light_compliance/
        └── traffic_light_compliance.yaml
```

#### Root Configuration (`config.yaml`)

Defines the default config group composition:

| Default Group | Default Value | Description |
|---------------|---------------|-------------|
| `server` | `localhost` | CARLA server connection |
| `ego` | `default` | Ego vehicle configuration |
| `entity` | `default` | Entity spawn and ground projection |
| `driver` | `default` | Driver policy, used when `ego.entity: carla_driver` ([Driver Interface](driver_interface.md)) |
| `ros2` | `default` | Ego driven by ROS 2 nodes, used when `ego.entity: ros2` ([ROS 2](ros2.md)) |
| `hils` | `default` | Ego driven by ECUs under test, used when `ego.entity: hils` ([HILS](hils.md)) |
| `traffic_manager` | `default` | CARLA Traffic Manager |
| `traffic` | `traffic_manager` | Traffic backend: `traffic_manager`, `sumo`, `hybrid` or `none` ([Traffic Backends](traffic_backends.md)) |
| `scenario` | `intersection_passing/left_turn` | Scenario to run |
| `map` | `nishishinjuku` | Map to load |
| `launcher` | `null` | Who runs a batch's cases: unset runs them here, one after another; `launcher=slurm` runs them as a SLURM array job ([SLURM](slurm.md)) |

#### Server Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `server.host` | str | `localhost` | CARLA server hostname; a non-blank string. CARLA is launched only for a local host ([installation.md](installation.md#carla-simulator)); at any other the server must already be listening |
| `server.port` | int | `2000` | CARLA server port |
| `server.backend` | str | `carla` | The simulator a run starts when none answers at `server.host`:`server.port`: `carla` (CARLA UE5) or `mini_carla`, the rendering-free simulator installed with the framework, which runs the map's OpenDRIVE: a CARLA town's (downloaded), a content pack's (the pack is mounted on it), the map directory's or `map.xodr_path` (`server=mini_carla` selects it too; [mini_carla.md](mini_carla.md)) |
| `server.mini_carla_maps_dir` | str | `null` | With `backend: mini_carla` or `in_process`, a directory of more `<Name>.xodr` maps the simulator offers by name, besides the run's map, `GridTown`, CARLA's towns and mounted packs' maps (`in_process` is given only the one the run loads); refused when it is not an existing directory on the machine that runs mini-carla ([mini_carla.md](mini_carla.md#maps)) |
| `server.cooldown_seconds` | float | `2.0` | Wait time (seconds) between consecutive scenario runs; a finite number, `0` or more and below about 9.2e17 (`0`: none; `null`: the default) |
| `server.cooldown_max_retries` | int | `0` | Maximum retries of a run that raised (not of one that ran and failed); a whole number, `0` or more (`2.0` is 2; `1.9` or `true` is refused) |
| `server.max_tick_rate_hz` | float | `null` | Upper bound (Hz) on how fast the run ticks the world, or `null` for as fast as the server allows; a finite number of at least `1e-9`, one tick every 1e9 s, as a slower rate's interval overflows `time.sleep()` (`20` is real time at the 0.05 s step, which `ego.entity=ros2` wants: [ROS 2](ros2.md#timing)) |
| `server.fog_density_scale` | float | `null` | `carla.Weather.FogDensityScale` for a server the run starts and for the LiDARs' fog, or `null` to keep the server's own `0.001`; a finite number above `0` ([Driver Interface](driver_interface.md)) |
| `server.ray_tracing` | bool | `null` | Whether a CARLA the run starts renders with ray tracing: `false` writes `r.RayTracing=0` (`true`: `1`) into CARLA's user `Engine.ini` before the launch, where it stays for later launches; `null` leaves the file alone (CARLA 1.0: on). Not applied to a server that is already running ([Use Case 4](#use-case-4-run-carla-on-a-gpu-with-8-gb-of-memory)) |
| `server.quality_level` | str | `null` | CARLA's rendering quality for a server the run starts, `-quality-level=`: `Low` or `Epic`; `null` keeps CARLA's own, `Epic`. `Low` leaves ray tracing on (`server.ray_tracing`) |
| `server.world_reset` | str | `reload` | How the world is reset between a batch's cases: `reload` or `soft` (see [Resetting the world between cases](#resetting-the-world-between-cases)) |
| `server.reload_every` | int | `0` | With `world_reset: soft`, load the map on every N-th reset anyway; `0` (or `null`): only when a soft reset cannot be done; a whole number, `0` or more |
| `server.packs_dir` | str | `null` | Where a map's content pack (`map.pack`) is installed for the server to mount; `null`: `$AUTOWARE_CARLA_SCENARIO_PACKS_DIR`, else `~/.autoware_carla_scenario/packs`; a relative path is made absolute from the run's working directory, and a blank one is refused. A server on another machine must read it at the same path ([content_packs.md](content_packs.md)) |

#### Ego Vehicle Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `ego.vehicle_type` | str | `vehicle.mini.cooper` | CARLA blueprint ID for ego vehicle: a `vehicle.*` one; `null` is the default, and anything else (blank, not text, a `walker.*` id) is refused before the run |
| `ego.initial_speed_kmh` | float | `0.0` | Initial speed of ego vehicle (km/h); finite, `0` or more |
| `ego.spawn_lanelet_id` | int | `242` | Lanelet ID for spawn position; a whole number (`242` or `242.0`, not `242.7`, which is refused rather than truncated) |
| `ego.spawn_s` | float | `25.0` | Longitudinal offset along lanelet centerline (meters) |
| `ego.spawn_t` | float | `0.0` | Lateral offset from the lanelet centerline, positive to its left (meters) |
| `ego.spawn_heading` | float | `0.0` | Yaw relative to the lanelet's direction of travel, positive anticlockwise (radians) |
| `ego.goal_lanelet_id` | int \| null | `null` | Lanelet the ego is routed to; required for `ego.entity: autoware`, which plans its route to it (a scenario may name it in `setup()` instead). The other entities read no goal |
| `ego.goal_s` | float | `0.0` | Longitudinal offset along the goal lanelet (`ego.goal_lanelet_id`) centerline (meters) |
| `ego.waypoint_lanelet_ids` | list[int] | `[]` | Lanelets the route must pass through, in order, on the way to the goal; empty leaves the way there to the planner (for Autoware, the shortest one) |
| `ego.entity` | str | `autopilot` | Which entity drives the ego: `autopilot` (CARLA's TrafficManager), `autoware` ([Autoware](autoware.md)), `carla_driver` ([Driver Interface](driver_interface.md)), `ros2` ([ROS 2](ros2.md)) or `hils` ([HILS](hils.md)) |
| `ego.native_autoware_interface` | bool | `false` | `ego.entity: autoware` only: spawn the ego for CARLA 1.0's native Autoware interface (`ros2_autoware_control=true`, role name `ego`), so the server applies Autoware's control itself ([Autoware](autoware.md#carlas-native-autoware-interface)) |

The speed must be finite and not negative, and the poses (`ego.spawn_s`,
`ego.spawn_t`, `ego.spawn_heading`, `ego.goal_s`) finite: a negative or NaN
speed would leave the ego still with no error, an infinite one break its
physics, and a NaN pose fail far from the key behind it. A run or batch
refuses such a value before anything starts, naming the key (`Error:
ego.initial_speed_kmh must be finite and at least 0, got -20`). A pose
left null (`ego.spawn_s=null`) is 0, as one that is absent is. A boolean is
no number (`ego.initial_speed_kmh=true` is refused, not read as 1 km/h), an
integer too big for a float (`10**400`) is refused as not finite, and a quoted
number (`ego.spawn_t='1.5'`) is read as the number it spells. The run checks
these settings, a declarative scenario's spawn `s`, a camera lens's numbers
and an example scenario's numbers with the same check (#2398).

The same check refuses a lanelet id that is not a whole number --
`ego.spawn_lanelet_id`, `ego.goal_lanelet_id` or an item of
`ego.waypoint_lanelet_ids` (a list) set to `abc`, `true` or `242.7`, which
used to be truncated onto another lanelet -- a null `ego.spawn_lanelet_id`
(unless a `build_scenario_fn` brings its own spawn, or the scenario's sweep
sets it in each case it expands), an `ego.entity` that names no
entity (`autopilot`, `autoware`, `carla_driver`, `ros2`, `hils`), and a
`typecheck` that is not `auto`, `required` or `off`. The settings of the
entity `ego.entity` selects are refused up front too, as building it would
refuse them (#2791): `driver.*` (and `driver.bridge.*`) for `carla_driver`,
`ros2.*` for `ros2`, `hils.*` for `hils` and the `autoware.*` bridge
settings for `autoware`, with or without an `autoware.launcher`; so is an
entity whose group the config leaves out (`ego.entity=carla_driver ~driver`).
The lanelet sweeper cannot see a scenario package's own `build_scenario_fn`:
under it, a null spawn in the base config needs a sweep that sets
`ego.spawn_lanelet_id` (`sweep.constraints` or `sweep.route`).

#### Entity Configuration

Controls ground projection (ray casting) and spawn retry behavior. A
vehicle placed at an explicit transform (every road placement, the ego's
included) that cannot spawn there is retried around it, shifted across its
heading by `spawn_retry_t_step` and up and down by `spawn_retry_z_step`, a
step further on each of up to `spawn_retry_max_count` attempts (within an
attempt, level shifts first, then upward, then downward ones; an attempt's
downward shifts still come before the next attempt's upward ones); a map spawn
point (`SpawnPointIndex`) is tried once, and a declarative NPC declared
hidden (`spawn.hidden`) is never retried: its Spawn card clears its place. An Autoware or driver ego
moved by a retry is localized where it actually stands; a shift of more than
0.01 m is logged (a warning above 1 m):

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `entity.ground_projection_ray_distance_upper` | float | `5.0` | Ray search range above estimated z (meters) |
| `entity.ground_projection_ray_distance_lower` | float | `10.0` | Ray search range below estimated z (meters) |
| `entity.spawn_retry_max_count` | int | `10` | Maximum retry attempts for spawn; a whole number, `0` or more (`3.0` is 3; `2.5` or `true` is refused before the run) |
| `entity.spawn_retry_t_step` | float | `0.1` | Lateral offset shift per retry, tried to both sides (meters); finite, `0` or more (`0`: no lateral shift) |
| `entity.spawn_retry_z_step` | float | `0.5` | Vertical shift per retry, tried up and down (meters); finite, `0` or more (`0`: no vertical shift) |

The two ray distances must be finite and non-negative, and their sum (the
ray's length) positive; a null one is its default. Each is read as the
ego's numbers are: a boolean is refused (`true` is no 1 m ray, #2791) and a
quoted number is read as the number it spells. A ray that cannot hit anything would leave every pose
at its estimate (and a negative range means nothing), so a run or batch refuses such a value before anything starts,
naming the key (`Error: entity.ground_projection_ray_distance_lower must be
non-negative and finite, got -1.0`).

#### Traffic Manager Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `traffic_manager.port` | int | `8100` | CARLA Traffic Manager RPC port |

#### Seeing a run

A run renders no video itself (since 15.0.0; [`scenario-video`](#as-a-video)
draws one from its log afterwards). What it leaves to look at is its
trajectory log, `{ScenarioName}.trajectory.jsonl`: every vehicle and pedestrian
tick by tick, the traffic lights, the map it ran on, the ego's plan (its debug
markers), each condition's state and the verdict ([Trajectory Log](trajectory_log.md)).
To see it, make it a [Rerun](https://rerun.io) recording, `{ScenarioName}.rrd`
beside the log, and open that in the Rerun viewer. The conversion is the
`autoware-carla-scenario-rerun` package, installed with the `rerun` extra:

```bash
# The converter (rerun), and the Rerun viewer its recordings are made for (viewer):
pip install 'autoware-carla-scenario[rerun,viewer]'
# A recording of every run, made as each run ends:
uv run scenario scenario=cut_in/left rerun.enabled=true
uv run scenario 'scenario=cut_in/*' --multirun rerun.enabled=true
rerun outputs/2026-10-18/08-48-12/CutInScenario-3.rrd     # the Rerun viewer
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `rerun.enabled` | bool | `false` | Convert each run's trajectory log into `{ScenarioName}.rrd` as soon as the run ends |
| `rerun.strict` | bool | `false` | Fail the conversion of a log with a record type or a field the converter does not know, rather than skip it with a warning ([Rerun strict](#rerun-strict)) |
| `rerun.draw_radius_m` | float | `null` | Write only what comes this near the ego's trajectory, in metres: the map, the traffic lights and other actors (`autoware-carla-scenario-rerun` 0.3 or newer). `null` writes all of it |
| `rerun.traffic_light_labels` | bool | `false` | Show the traffic lights' labels (each light's id and state, and its stop lines' names) in the 3D view when a recording opens. They start hidden, as near a junction they cover the vehicles; their eyes in the viewer's blueprint panel turn them on either way (`python -m autoware_carla_scenario.rerun --traffic-light-labels` when converting a finished run's logs again). A batch converts with one setting: the labels are shown when any case that records sets it |
| `rerun.lidar` | bool | `false` | Put the LiDAR sweeps the ego's driver policy gets into the recording too; needs a driver ego (`ego.entity=carla_driver`, or a scenario's own `CarlaDriverEntity`) with LiDARs (`driver.lidars`) and `driver.send_renderer_data`, else refused ([Sensors](#sensors-in-the-recording)) |
| `rerun.lidar_max_points` | int | `65536` | At most this many points of a sweep (an even subsample); `0` keeps them all, and a missing or null one is the default, `65536` |
| `rerun.cameras` | bool | `false` | Put the camera frames the ego's driver policy gets into the recording too; needs a driver ego (`ego.entity=carla_driver`, or a scenario's own `CarlaDriverEntity`) with cameras (`driver.cameras`), else refused ([Sensors](#sensors-in-the-recording)) |

With `rerun.enabled=true`:

- A run asking for recordings without the extra installed is refused before
  anything starts (exit code 2), saying how to install it.
- Each log is converted on a background thread as soon as its run ends, while
  the next case runs (the converter releases the GIL; a log takes milliseconds).
  A run that raised is converted too: its log is what shows what happened.
  So is a log whose recording stopped early (a write that failed, a full
  disk: logged as `Trajectory recording stopped`): the records written up to
  then, without a `result` record, and a warning naming the file. A write
  cut off mid-line (a full disk) leaves a last line that is not JSON, which
  the converter refuses: that conversion fails, as any other does (below).
- A number that was NaN or infinity is written as `null`
  ([trajectory_log.md](trajectory_log.md#what-a-reader-has-to-handle), "A number can be
  null"). The converter reads it as unknown and still draws what is
  known: an actor's state (`actors`) and a control input (`control`) are
  drawn as NaN; an actor's box with an unknown `extent` or `center` as that
  of an actor the log does not describe; a traffic light's head (`boxes`) or
  stop waypoint (`stops`), or a `markers` polyline's point, is left out; a
  `collision`'s `impulse` and a `walker_fallen`'s `drop` and `tilt` read
  `unknown` in the event's text. The conversion warns how many there were
  (`autoware-carla-scenario-rerun` 0.6.1 or newer, which the `rerun` extra
  installs; 0.6.0 failed on most of these, `actors` and `control` aside).
- At the end the run waits for the last conversions and prints how they went:
  `Rerun recordings: N/M written`, and a line per failure naming its case. A
  retried case counts once, by the conversion of its last attempt. A
  failed conversion does not change any verdict or the exit code.
- Each case's `{ScenarioName}_result.json` names its recording
  (`rerun_recording`), and so does its entry in a batch's
  `batch_results.json`, with `rerun_error` when the conversion failed. So
  does an errored case's entry (`Errored after N attempt(s)`), by the log of
  its last attempt, which the runner converted though the run raised; a
  SLURM task's case record and `scenario-slurm collect`'s summary count it
  as a local batch's does.
- A Hydra sweep (`--multirun` without a glob) runs each case in a process of
  its own, and each converts its own log. So does each task of a batch run on
  SLURM (`launcher=slurm`, [Running a Batch on SLURM](slurm.md)): it converts
  its own cases, and `scenario-slurm collect` reports their recordings as a
  local batch does.

#### Rerun strict

`rerun.strict=true` fails the conversion of a log holding a record type or a
field the converter does not know. A run writes the record types the
[trajectory log's schema](trajectory_log.md) lists as it has something for
them, and some in every log (`world`, `map`, `sensors`, `run`, `warmup`,
`tick`), so a
converter that does not know one of those would fail every log. A run asking for strict recordings checks the installed converter
up front: when its `RECORD_TYPES` leave out a record type the schema has, the
run is refused before anything starts (exit code 2, as a missing converter
is), naming `rerun.strict` and the types:

```text
rerun.strict is set, but autoware-carla-scenario-rerun 0.6.1 does not know run, sensors, which the framework writes, so every strict conversion would fail: set rerun.strict=false, or upgrade autoware-carla-scenario-rerun to a version that knows them
```

The check is of record types only: a converter lists the record types it
knows, not the fields. So a converter that knows every record type but not a
field added to one later (`collision.start_frame`) passes the check, and a strict conversion of a log holding that field still
fails, as any other failed conversion does (above). `autoware-carla-scenario-rerun`
0.6, the version the `rerun` extra installs, knows neither the `run` and
`sensors` records nor `collision.start_frame`: with it, `rerun.strict=true` is refused, and
`rerun.strict=false` (the default) converts every log, skipping what the
converter does not know with a warning. `python -m autoware_carla_scenario.rerun
--strict` does not check up front: each log that holds what the converter
does not know is reported as a failed conversion.

#### A T4 dataset of a run

With `t4.enabled=true` each run is also written as a T4 dataset,
`{ScenarioName}.t4/`, which t4-devkit reads: the sweeps and frames of the
driver policy's sensors (`driver.lidars`, `driver.cameras`) at each policy
step, and the box of every vehicle and pedestrian from CARLA's ground truth
(the `t4` extra; [T4 Dataset](t4_dataset.md)).

#### A T4Scene of a run

With `t4scene.enabled=true` each run's trajectory log is also written as a
T4Scene, `{ScenarioName}.t4scene.pb` with its map, `{ScenarioName}.t4scene.map.pb`,
the scene exchange format of tier4/T4Scene ([T4 Scene](t4_scene.md));
`scenario-t4scene <output dir>` does the same after a run.

#### The switches

`rerun.enabled`, `rerun.strict`, `rerun.lidar`, `rerun.cameras`,
`t4.enabled`, `t4scene.enabled`, `background_traffic.enabled` and
`ego.native_autoware_interface` ([Autoware](autoware.md)) are each
`true` or `false`, or one of their spellings as text, in any case and with
blanks around it (`"false"`, `"no"`, `"off"`, `"0"`, and `"true"`, `"yes"`,
`"on"`, `"1"`), or the integer `0` or `1`, as the SLURM launcher's flags are
([Running a Batch on SLURM](slurm.md)). So `"false"`, what
`${oc.env:RERUN,false}` or a quoted `rerun.enabled='false'` gives, is false,
and so is a missing or null one, its default. Anything else (`ture`, `2`,
`0.5`, `''`) is refused before anything starts, in one line naming the key:

```text
rerun.enabled must be true or false, got 'ture'
```

Their blocks, `rerun`, `t4`, `t4scene`, `background_traffic` and `ego`, are
each a mapping, or missing or null (every switch in it off, every setting
its default). One that is not a mapping (`rerun: true`, `rerun: false`, `0`,
`''`) is refused the same way, as `metrics` is, rather than read as unset:

```text
rerun must be a mapping, got True
```

A sweep's `sweep.odd_sample.tire_friction` and `sweep.odd_sample.visibility`
([Tire friction follows the weather](odd.md#tire-friction-follows-the-weather))
and a route search's `ego_goal` ([Logical Scenarios](logical_scenarios.md))
are read the same way, except that a missing or null one is true.
`autoware.launcher.rosdep` ([Autoware](autoware.md)) is read the same way,
and so is `metrics.heavy` ([Metrics](metrics.md)), except that a null one
leaves the decision to `$AUTOWARE_CARLA_SCENARIO_HEAVY_METRICS`; a batch is
refused for a bad one in any of its cases before the first case runs.

### Metrics in the recording

A run judged on a `MetricCondition` writes the metrics it computed once it was
over into its trajectory log, as `metric` records
([Metrics](metrics.md#how-metrics-are-computed),
[Trajectory Log](trajectory_log.md)), and the converter
(`autoware-carla-scenario-rerun` 0.6, which the `rerun` extra pins) draws
them itself when it converts the log, on the recording's `frame` and
`sim_time` timelines:

- each numeric metric as a scalar, `/metrics/<key>` (`/metrics/crime_ttc_s`),
  plotted in the **Metrics** time series view;
- each yes/no metric as a state, `/metric_states/<key>`, plotted in the
  **Metric states** view;
- each metric condition in the **Conditions** view, satisfied over the frames
  its metric was NG.

Nothing is merged into the recording afterwards: the metrics are in the log,
so converting it again draws them again.

### Sensors in the recording

The trajectory log holds no sensor data. With `rerun.enabled=true` and:

- `rerun.lidar=true`, the sweeps each driver LiDAR sends the ego's policy
  (`driver.lidars`) are recorded as `world/lidar/<logical id>`: points in the
  recording's world frame, coloured by height above the ego, drawn where the
  ego's pose -- its pitch and roll included -- put them on the tick they were
  taken;
- `rerun.cameras=true`, the frames each driver camera sends it
  (`driver.cameras`) are recorded as `world/ego/pose/cameras/<logical id>`:
  the camera's mount on the ego and a pinhole of its field of view, so the 3D
  view draws its frustum with the frame in it, and the JPEG frames the policy
  got (a 2D view of the entity shows them). A camera with an F-theta `lens`
  gets its mount and frames but no pinhole: Rerun's camera model is a pinhole
  alone, and one of its `fov` would draw the frustum and the frame wrong.
  The converter's `world/ego/pose` has the ego's location and yaw alone, so
  `world/ego/pose/cameras` carries its pitch and roll, on every tick: the
  frustums tilt with the ego's box on a grade or under braking.

Only a `CarlaDriverEntity` ego (`ego.entity=carla_driver`, or a scenario's
own) sends its policy sensors, so only it records any: a case asking for what
its ego cannot record is refused before anything runs, naming the keys
(#3580):

- `rerun.lidar` or `rerun.cameras` with `ego.entity=autoware`, `ros2` or
  `hils`, whose ego sends no sensors;
- `rerun.lidar` with `ego.entity=carla_driver` and no `driver.lidars`, or
  with `driver.send_renderer_data=false`: the driver's LiDARs are attached only
  to fill the policy's `renderer_data` (`driver.lidars needs
  driver.send_renderer_data`);
- `rerun.cameras` with `ego.entity=carla_driver` and `driver.cameras: []`.

An `ego.entity=autopilot` case (the default) is checked once its scenario is
built, still before anything runs, against the ego the scenario would spawn
(`BaseScenario.create_ego()`): its own `ego_entity`, checked against that
entity's config, else its `ego_type` -- `CarlaDriverEntity` itself checked
against the default driver config, a subclass of it accepted, any other
refused. A scenario overriding `create_ego()` is accepted. Only a case
setting `rerun.enabled` is checked, as only its switches are read. In a batch
each case is checked against its own switches (as each case's own
`t4.enabled` is checked against its `driver` settings): one converter
records, for every case, the sensors any case asks for, but a case that asks
for sensors it cannot record is refused, named, even when another case
records them -- set the switches on the cases that record them.

They are written during the run into `{ScenarioName}.sensors.rrd`; once the log
is converted they are merged into `{ScenarioName}.rrd` (`rerun rrd merge`) and
that file is removed. It needs the Rerun SDK of the converter's version:

```bash
pip install 'autoware-carla-scenario[rerun-lidar]'
uv run scenario scenario=cut_in/left ego.entity=carla_driver \
    'driver.lidars=[{logical_id:top}]' rerun.enabled=true \
    rerun.lidar=true rerun.cameras=true
```

Points are most of a recording: about 0.8 MB a sweep at the default 65,536;
a camera frame is its JPEG (`driver.image_quality`). A merge that fails, or
takes longer than 10 minutes, keeps `{ScenarioName}.sensors.rrd` beside the
recording (logged with the `rerun` command and what it wrote on stderr; not a
failed conversion); converting the run again (below) merges it. The two cannot be
opened together instead: the Rerun viewer registers a file by its recording id, and
the second replaces the first.

A run made without it (or by a version before it) can be converted afterwards,
the same way:

```bash
# Every run of a session (a sweep's directory works the same), or one log:
python -m autoware_carla_scenario.rerun outputs/2026-10-18/08-48-12
python -m autoware_carla_scenario.rerun outputs/2026-10-18/08-48-12/CutInScenario-3.trajectory.jsonl
```

or from Python, `autoware_carla_scenario.rerun.convert_outputs(output_dir)`. It also
converts a run again (with `--strict`, or a newer converter), and keeps the
sensors the run recorded:

- a `{ScenarioName}.sensors.rrd` left beside the log (a merge that failed) is
  merged into the new recording and removed, as during a run;
- the sensors in a `{ScenarioName}.rrd` it replaces (`world/lidar/**`,
  `world/ego/pose/cameras/**`) are carried over into the new one. That needs
  the Rerun SDK's CLI (`rerun-lidar` extra); without it, or if it fails, the
  old recording is left as it was and reported as `[SKIPPED]` (exit status 1).
  `--overwrite` (`overwrite=True`) replaces it anyway, without its sensors.

A log that fails to convert leaves the recording it would have replaced as it
was. The converter reads nothing but the log and the map files the log names,
so it runs anywhere, without CARLA. The CARLA recording (`{ScenarioName}.log`) is
still written: CARLA's own replayer (`client.replay_file()`) plays it back on a
server running the same map.

The command takes several paths and converts each on its own: a path that does
not exist, or cannot be converted (a directory it cannot read or write to), is
reported as `[FAILED] <path>: ...` and the others are still converted. It exits
0 when every recording was written, 1 when any conversion failed or was
skipped, and 2 when the converter is not installed or when no path holds a
trajectory log (`no trajectory log found`, as for `scenario-t4scene` and
`scenario-wosac`; earlier versions printed `Rerun recordings: 0/0 written` and
exited 0). A path holding no log is fine as long as another one holds one. `--jobs N` converts N logs
at a time (all cores by default), with no more threads than a path has logs;
an N below 1 or above 1024 (`rerun.MAX_JOBS`) is refused, with exit status 2,
before any path is converted -- `--jobs 0` included, which earlier versions
passed on to the converter, and `--jobs 100000`, which started that many
threads even for a directory without logs. `convert_outputs(..., jobs=N)`
starts no more threads than there are logs either, and refuses an N below 1
with a `ValueError`.

`video.*` settings (`video.enabled`, `video.width`, `video.height`) are
accepted for old command lines and configs, and do nothing: a run that sets
one warns that it is ignored and says the above.

##### As a video

`scenario-video` draws trajectory logs as MP4 videos (H.264), to watch without
a viewer or to attach to a report:

```bash
uv run scenario-video outputs/2026-10-18/08-48-12/                    # every log under it
uv run scenario-video outputs/.../CutInScenario.trajectory.jsonl -o videos/ --width-m 60
```

`{ScenarioName}.mp4` is written beside its log, or into `-o`: the road from
above, north up and centred on the ego, with the ego's route and plan, the other
traffic, the traffic lights at their stop lines, and at the end the verdict:
`PASSED`, `FAILED`, or `INVALID` in grey for a run an invalid condition ended
(it did not test its scenario). It plays in the scenario's own time. `--width-m` is how much road is in view (100),
`--size` (`1280x720`) and `--fps` (20) the video's format, `--jobs` how many
logs are drawn at a time (half the processors).

It reads nothing but the log and the Lanelet2 map the log names, so it needs no
CARLA and no GPU, but it does need the `ffmpeg` command. The map's nodes need
`local_x`/`local_y`; without them, or without a Lanelet2 map, the traffic is
drawn alone, with a warning if there was a map. A killed run's log is drawn as
far as it goes. The ego's plan is drawn until its next one, or until an empty
`markers` line (it tracks no trajectory any more;
[trajectory_log.md](trajectory_log.md)). It exits 0 when every video was
written, 1 when a log could not be drawn (the others still are), and 2 when no
path holds a log.

#### Map Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `map.name` | str | **required** | CARLA map name (e.g., `NishishinjukuMap`). Unset, null or blank, it is taken from the map `map.directory`, `map.pack` or `map.source` names; with none of them set, the run, batch or sweep is refused before anything starts, naming `map.name` (#4163) |
| `map.source` | str \| null | `null` | Git repository holding the HD map (see [maps.md](maps.md)) |
| `map.directory` | str \| null | `null` | Local map directory, read in place. Wins over `map.source` |
| `map.xodr_path` | str \| null | `null` | Path to custom OpenDRIVE file. If `null`, loads built-in CARLA map by name |
| `map.lanelet2_path` | str \| null | `null` | Path to Lanelet2 .osm file (required for lanelet-based spawn) |
| `map.projector_type` | str \| null | `null` | Projection the Lanelet2 map is read with (`mgrs`, `utm`, `local_xy`, `local_cartesian` or `transverse_mercator`). If `null`, taken from the map's `map_projector_info.yaml` |
| `map.overwrite_xodr` | bool | `false` | Install `map.xodr_path` into the CARLA asset named by `<MAP_NAME>_PATH` before loading the map, replacing CARLA's own road network (`map=nishishinjuku` turns it on). The installed file stays overwritten after the run; its original is kept as `<file>.orig` ([maps.md](maps.md#opendrive-comes-from-carla)) |
| `map.generate_xodr` | bool | `false` | Convert the Lanelet2 map to OpenDRIVE with roadgen when neither `map.xodr_path` nor the map gives one, for a map that is no CARLA town's; run it with `server=mini_carla` ([maps.md](maps.md#a-map-with-only-a-lanelet2-file)) |
| `map.no_3d_model_lanelet_ids` | list[int] | `[]` | Lanelet IDs to exclude from sweeps (no ground geometry) |
| `map.pack` | str \| null | `null` | CARLA content pack the map is mounted from: `OWNER/REPO/PACK[@VERSION]`, or `OWNER/REPO` to take the newest pack providing `map.name`, with `hf:` before either for a pack repository on Hugging Face. Its Lanelet2 map and OpenDRIVE are read, and it is installed and mounted on the server before the map loads ([content_packs.md](content_packs.md)). `map.directory` wins over it; it wins over `map.source` |
| `map.pack_sha256` | str \| null | `null` | Pins `map.pack` to one artifact by its SHA-256 |

Map paths can use environment variables with Hydra's OmegaConf resolver:

```yaml
xodr_path: ${oc.env:NISHISHINJUKU_XODR_PATH,path/to/default.xodr}
```

### Supported Scenarios

In the parameter tables below, **Default** is the value a key takes when the
scenario's YAML omits it (the dataclass default in `examples/configs.py`), and
**Shipped** is the value the shipped config (`examples/conf/scenario/...`) sets
(`null` where it sets one), or "per config" where the shipped configs differ
(see the table of configs above it). Every shipped config lists every key of its
config class, so a `scenario.<key>=` override reaches any of them without `+`.

A run or batch refuses a value out of its key's bounds before anything starts,
naming the key (`Error: scenario.walk_speed_ms must be finite and positive, not
0.0`): the config class checks it when it is built (#1815, #1816). Every
`timeout_seconds`, and the thresholds, distances and durations a check
compares against -- `min_speed_kmh`, `speed_check_delay_seconds`,
`turn_indicator_grace_seconds`, `light_switch_delay_seconds`,
`moving_speed_kmh`, `departure_speed_kmh`, `timeout_after_green_seconds`,
`standstill_seconds`, `s_margin`, `stop_duration`, `restart_speed_kmh`,
`trigger_distance_m`, `walk_speed_ms`, `cut_in_after_seconds` and
`hold_seconds` -- must be finite and positive: at 0 or below the check would
never fire, or always hold, and the run pass or fail on nothing. So must
`stop_line_distance_m`: the `stop_line_distance_m` measure stops reading at
the line, so an ego placed on it may start with no stop line ahead. Speeds and
margins that may be 0 -- `npc_initial_speed_kmh`, `npc_speed_kmh`,
`ego_speed_kmh`, `speed_threshold`, `standstill_speed_mps`,
`stop_line_tolerance_m`,
`turn_back_within_m`, `turn_back_ttc_s` and `turn_back_distance_m` -- must be
finite and not negative, `pass_beyond_m` must be at least 3 (the pass radius:
nearer the crossing the run would pass before the ego reaches the
pedestrian), `npc_ahead_m` must be finite, and `stop_zone_min_m` must not be past `stop_zone_max_m`. A
`null` still turns an optional check off.

Each of these numbers must be a number: an int (Hydra reads
`scenario.timeout_seconds=10` as one) or a float. A boolean, which would pass
as 1 or 0, a quoted string (`'10'`) or a `null` where no check is optional is
refused, naming the key (`Error: scenario.timeout_seconds must be a number,
got None`, #1818); `max_steering_reversals` and `max_turn_indicator_changes`
must be whole numbers, and so must the lanelet ids `npc_lanelet_id` and each
of `expected_route_lanelet_ids` (`true` would name lanelet 1). The switches
-- `pass_on_last_lanelet`, `opposite_turn_indicator_fails`,
`fail_on_leaving_lane`, `fail_on_any_collision`, `red_light` and
`nade_challenge_npcs` -- must be `true` or `false`: a quoted `'false'` is
text, which would read as true (#2672). The scenario's word settings are checked too: `cut_in`'s `side`
must be `left` or `right`, and `intersection_passing`'s `turn_direction`
`left`, `right`, `straight` or `null` (no movement named). The check builds the scenario's config class with the keys it
defines; a key it does not define is left to the build, which refuses it.

#### Intersection Passing

Tests ego vehicle traversal through an intersection. Verifies that the ego passes through the expected OpenDRIVE road sequence.

| Config | `turn_direction` | `timeout_seconds` | `min_speed_kmh` | Description |
|--------|------------------|-------------------|-----------------|-------------|
| `intersection_passing/straight` | `straight` | `25.0` | `3.0` | Drive straight through intersection |
| `intersection_passing/left_turn` | `left` | `20.0` | `null` | Left turn at intersection |
| `intersection_passing/right_turn` | `right` | `20.0` | `null` | Right turn at intersection |
| `intersection_passing/right_turn_sweep` | `right` | `60.0` | `null` | Right turn from a standstill; its sweep takes right turns behind a traffic-light stop line |
| `intersection_passing/straight_3npc` | `null` | `25.0` | `null` | Straight with 3 NPC vehicles, no movement named |

**Scenario-specific parameters:**

| Parameter | Type | Default | Shipped | Description |
|-----------|------|---------|---------|-------------|
| `scenario.expected_route_lanelet_ids` | list[int] | `[460, 265]` | per config | Lanelet IDs whose OpenDRIVE roads the ego must have been on, each road read halfway along its lanelet, any lane of it counting. A junction's lanelets are left out (their roads overlap), so a shipped route -- the junction lanelet, then the one out of it -- checks the exit lanelet's road alone. An empty list or `null` names no lanelet and is refused, as is a value that is no list (a mapping, a string or a number), naming the key |
| `scenario.pass_on_last_lanelet` | bool | `false` | `false` | Pass only once the ego is on the route's last lanelet itself (its lane, and so its direction), not anywhere on that lanelet's road; `false` lets a turn onto the oncoming lane of the right road pass |
| `scenario.timeout_seconds` | float | `5.0` | per config (above) | Maximum scenario duration |
| `scenario.min_speed_kmh` | float \| null | null | per config (above) | Minimum ego speed (fail if below; positive). `null` disables check |
| `scenario.speed_check_delay_seconds` | float | `0.3` | `0.3` | Grace period before speed check starts |
| `scenario.turn_direction` | str \| null | null | per config (above) | The movement through the junction, `"left"`, `"right"` or `"straight"`, which the indicator checks judge; it steers nothing (the ego follows `expected_route_lanelet_ids`). It must be the movement of the route's first junction -- its first run of consecutive junction lanelets (tagged `turn_direction` on the map, a turn pocket before the junction left out: [Turn pockets](odd.md#turn-pockets)): `straight` when every lanelet of the run is, else the run's one non-straight tag -- and one that is not is refused, naming the lanelets and their tags; a run that turns both ways (`mixed`) is refused whatever is set. `null` names none and is not checked |
| `scenario.turn_indicator_before_m` | float \| null | null | null | From this many metres before the junction (the stop line at the start of the route's first junction lanelet -- its first lanelet tagged `turn_direction`; the route's first lanelet when none is) until it is on that lanelet, the ego must show the indicator of `turn_direction` (`left` or `right`); it fails once it has not for `turn_indicator_grace_seconds`. Must be finite and positive. `null` disables the check |
| `scenario.turn_indicator_grace_seconds` | float | `0.5` | `0.5` | How long the indicator may be wrong before the run fails |
| `scenario.max_steering_reversals` | int \| null | null | null | Fail once the steering has turned back this many times since the start (the `steering_reversals` metric, [metrics.md](metrics.md#weaving)). `null` disables the check |
| `scenario.max_turn_indicator_changes` | int \| null | null | null | Fail once the turn indicators have changed this many times since the start, counted apart from the steering (the `turn_indicator_changes` metric). `null` disables the check |
| `scenario.opposite_turn_indicator_fails` | bool | `false` | `false` | Fail once the ego, not yet on the road of the route's last lanelet (any of its lanes), has shown the other side's indicator for `turn_indicator_grace_seconds`: a left turn signalled right. Out of the junction, the other side's indicator is the next turn's. Needs a `turn_direction` of `left` or `right` |
| `scenario.npc_vehicles` | list \| null | `[]` | 3 vehicles (`straight_3npc`), else `[]` | NPC vehicle configurations (see below); `null` is the default, no NPCs. A value that is no list (a mapping, a string or a number) is refused, naming the key |

**NPC vehicle configuration:**

```yaml
npc_vehicles:
  - spawn_lanelet_id: 100
    spawn_s: 5.0
    vehicle_type: vehicle.mini.cooper
    initial_speed_kmh: 10.0
```

Each entry is a mapping. Its `spawn_lanelet_id` is required and a whole
number (`100` or `100.0`; not `abc`, `1.5` or `true`), its `spawn_s` must be
finite, its `initial_speed_kmh` finite and not negative, and its
`vehicle_type` a `vehicle.*` blueprint id (`null`: the default); a run or batch
refuses another value, or an entry that is no mapping (`[7]`), before
anything starts (`Error: scenario.npc_vehicles[0].initial_speed_kmh must be
finite and at least 0, got nan`).

**Behavior:**
- Sets all traffic lights to GREEN
- Routes the ego along `expected_route_lanelet_ids`: its lanelets after the spawn's are the route's waypoints and the last one the goal (unless `ego.goal_lanelet_id` or `ego.waypoint_lanelet_ids` is set), so the ego comes out of the junction on the route's exit road -- an Autoware ego plans the route, a TrafficManager ego is handed it as its path and picks the connector inside the junction itself (#4617)
- Refuses a `turn_direction` that is not the movement of the route's first run of junction lanelets (`straight` when all of them are, else their one non-straight tag), and a run that turns both ways
- Pass condition: the ego has been on every OpenDRIVE road of the route's lanelets that are not in a junction, any lane of each (a StickyCondition per road, under an AndCondition when there are several)
- Fail conditions: timeout; speed below `min_speed_kmh` (after `speed_check_delay_seconds`); with `turn_indicator_before_m` and a `turn_direction` of `left` or `right`, the indicator of the turn not shown near the junction for `turn_indicator_grace_seconds`, or not shown at all before entering it; the `steering_reversals` metric reaching `max_steering_reversals`, and the `turn_indicator_changes` metric reaching `max_turn_indicator_changes`; with `opposite_turn_indicator_fails`, the other side's indicator shown for `turn_indicator_grace_seconds` before the ego is on the road the route ends on

#### Lane Change

Tests ego vehicle lane change maneuvers. Can test both successful lane changes and expected failures.

| Config | Direction | Expected Result | `timeout_seconds` |
|--------|-----------|-----------------|-------------------|
| `lane_change/left` | left | success | `10.0` |
| `lane_change/right` | right | success | `10.0` |
| `lane_change_fail/left` | left | fail (no lane a change is allowed into) | `10.0` |
| `lane_change_fail/right` | right | fail (no lane a change is allowed into) | `10.0` |

A refused change's lanelet has no lane on that side a change is allowed into
(the routing graph's `left` / `right`, which `has_adjacent` asks about), but
it may have one behind a line a change may not cross: the shipped lanelets
do (6's `adjacentLeft` is 5, and 5's `adjacentRight` is 6), and the ego
crossing into it fails the run
([Lane change](scenarios/lane_change.md)).

**Scenario-specific parameters:**

| Parameter | Type | Default | Shipped | Description |
|-----------|------|---------|---------|-------------|
| `scenario.direction` | str | `"left"` | per config (above) | Lane change direction: `"left"` or `"right"` |
| `scenario.expect` | str | `"success"` | per config (above) | Expected outcome: `"success"` or `"fail"` |
| `scenario.timeout_seconds` | float | `10.0` | per config (above) | Maximum scenario duration |

**Behavior:**
- Sets all traffic lights to GREEN
- Immediately registers a LaneChangeAction
- Derives the target lane from the current spawn position and direction
- Pass condition: `expect=success` passes once the ego's centre is on the target lane, in the Lanelet2 frame: the lanelet beside the spawn lanelet on the requested side (the routing graph's `left` / `right`, failing that its `adjacentLeft` / `adjacentRight`), or one of the lanelets ahead of it before the next junction; `expect=fail` passes when the timeout is reached without the ego getting there and with the ego still in its own lane (the spawn lanelet or one that continues it, through junctions), and fails once the ego has been off its own lane for 0.2 s (#2253)
- Checks via an EntityLanePositionCondition per target lanelet, any of them, latched (not by OpenDRIVE road and lane IDs)

#### Traffic Light Compliance

Tests that the ego vehicle correctly stops at a red light and proceeds after green.

| Config |
|--------|
| `traffic_light_compliance/traffic_light_compliance` |

**Scenario-specific parameters:**

| Parameter | Type | Default | Shipped | Description |
|-----------|------|---------|---------|-------------|
| `scenario.light_switch_delay_seconds` | float | `3.0` | `5.0` | Delay before switching red to green |
| `scenario.timeout_seconds` | float | `5.0` | `8.0` | Maximum scenario duration; ignored when `timeout_after_green_seconds` is set. Must be above `light_switch_delay_seconds` plus 0.5 s (`GREEN_DEPARTURE_CHECK_SECONDS`), when the run can first pass |
| `scenario.timeout_after_green_seconds` | float \| null | null | null | The timeout counted from the green instead: `light_switch_delay_seconds` plus this, in place of `timeout_seconds`, overrides included. Must be above 0.5 s (`GREEN_DEPARTURE_CHECK_SECONDS`). `null` uses `timeout_seconds` |
| `scenario.stop_line_distance_m` | float \| null | null | null | Moves the ego along its lane so that its front bumper starts this many metres before the stop line ahead, keeping `ego.spawn_t` and `ego.spawn_heading`; above 0, as the measure stops reading at the line, but small distances up to it are found. `null` leaves the spawn pose as it is |
| `scenario.stop_zone_min_m` | float | `0.0` | `0.0` | Near end of the stop zone: metres before the stop line, as the `stop_line_distance_m` measure reads it |
| `scenario.stop_zone_max_m` | float | `5.0` | `5.0` | Far end of the stop zone; standing still farther back until the green fails the run |
| `scenario.stop_line_tolerance_m` | float | `0.0` | `0.0` | How far the front bumper may pass the stop line on red before the run fails for running the red; that far past counts as at the line for the stop zone |
| `scenario.standstill_seconds` | float | `0.5` | `0.5` | How long the ego has to stand still in the stop zone, before the green, for it to count as stopped there (latched once it has) |
| `scenario.standstill_speed_mps` | float | `0.1` | `0.1` | Speed (m/s) at or below which the ego stands still |
| `scenario.departure_speed_kmh` | float \| null | null | `10.0` | Speed (km/h) the ego must reach after green to pass; `null` uses `moving_speed_kmh` |
| `scenario.moving_speed_kmh` | float | `1.0` | `1.0` | The departure speed when `departure_speed_kmh` is `null`; no longer judges the red phase |
| `scenario.merging_time_seconds` | float | `0.5` | `0.5` | Deprecated and unused; kept so configs that set it still load |

**Behavior:**
- Sets all traffic lights to RED initially
- Registers a TrafficSignalAction to switch to GREEN after `light_switch_delay_seconds`
- Fails as soon as the ego's front bumper crosses the stop line while the light is red
- At the green, fails unless the ego has stood still with its front bumper in the stop zone (`stop_zone_min_m`-`stop_zone_max_m` before the stop line), saying whether it stopped short of the zone, stopped in it too late, or had not stopped
- Pass conditions: ego stood still in the stop zone before the green AND reaches `departure_speed_kmh` during green

#### Temporary Stop

Tests that the ego vehicle stops at a stop line for a minimum duration, then restarts. The stop lines are read off the map: the spawn lanelet's own, or else those of the first step of its successors, up to three steps on, that has any. Run unexpanded, the ego spawns on lanelet 285 of the Nishi-Shinjuku map; the config's `sweep:` expands one case per stop line that no traffic light governs (see [Temporary Stop](scenarios/temporary_stop.md)).

| Config |
|--------|
| `temporary_stop/temporary_stop` |

**Scenario-specific parameters:**

| Parameter | Type | Default | Shipped | Description |
|-----------|------|---------|---------|-------------|
| `scenario.s_margin` | float | `5.0` | `5.0` | Arc-length margin around stop position (meters), for the ego's front bumper; past the end of the stop's lanelet or OpenDRIVE road it spills onto the lanelets or roads before and after it, a junction's connecting roads included |
| `scenario.speed_threshold` | float | `0.1` | `0.1` | Max speed considered as "stopped" (m/s) |
| `scenario.stop_duration` | float | `1.0` | `0.3` | Minimum consecutive seconds to remain stopped |
| `scenario.restart_speed_kmh` | float | `3.0` | `3.0` | Speed threshold for restart detection (km/h) |
| `scenario.timeout_seconds` | float | `30.0` | `12.0` | Maximum scenario duration |

**Behavior:**
- Sets all traffic lights to GREEN
- Reads the stop lines off the map (none is configured): the spawn lanelet's own, or else those of the first step of its successors, up to three steps on, that has any; setup fails if there is none
- Registers a latched TemporaryStopCondition over those stop lines
- Pass condition: the ego's front bumper stays within `s_margin` of a stop line (`reference_point="front_bumper"`: a vehicle stops with its front short of the line, its origin half a car behind) at speed below `speed_threshold` for at least `stop_duration` seconds, then accelerates above `restart_speed_kmh`

#### Cut-in

Tests that the ego copes with a vehicle that changes into its lane just ahead
of it. NPC1 starts in the lane beside the ego's, on the `side` it cuts in
from, and changes lanes towards the ego after `cut_in_after_seconds`. Run
unexpanded, the ego spawns on lanelet 20 (`left`) or 19 (`right`) of the
Nishi-Shinjuku map; the config's `sweep:` expands one case per lane with a lane
on that side (see [Cut-in](scenarios/cut_in.md), which also covers the lanes
ahead and placing NPC1 by the measured gap).

| Config | `side` | `npc_lanelet_id` | Description |
|--------|--------|------------------|-------------|
| `cut_in/left` | `left` | `19` | NPC1 cuts in from the ego's left |
| `cut_in/right` | `right` | `20` | NPC1 cuts in from the ego's right |

**Scenario-specific parameters:**

| Parameter | Type | Default | Shipped | Description |
|-----------|------|---------|---------|-------------|
| `scenario.side` | str | `"left"` | per config (above) | The side of the ego NPC1 comes from: `"left"` or `"right"` |
| `scenario.npc_lanelet_id` | int | `0` | per config (above) | The lanelet beside the ego's spawn lanelet NPC1 starts on; a sweep binds it to the lane beside the pick |
| `scenario.npc_ahead_m` | float | `10.0` | `10.0` | How far ahead of the ego NPC1 starts, along its lanelet (m) |
| `scenario.npc_gap_m` | float \| null | null | null | The starting gap as `vehicle_ahead_gap_m` measures it (bumper to bumper, m); replaces `npc_ahead_m` when set |
| `scenario.npc_vehicle_type` | str | `"vehicle.mini.cooper"` | `"vehicle.mini.cooper"` | NPC1's blueprint: a `vehicle.*` one; `null` is the default, and anything else is refused before the run |
| `scenario.npc_initial_speed_kmh` | float | `30.0` | `30.0` | NPC1's starting speed (km/h) |
| `scenario.cut_in_after_seconds` | float | `2.0` | `2.0` | NPC1 changes into the ego's lane this long after the start |
| `scenario.hold_seconds` | float | `3.0` | `3.0` | The run passes once NPC1 has been on the ego's lane this long without a collision |
| `scenario.timeout_seconds` | float | `20.0` | `20.0` | Maximum scenario duration |
| `scenario.fail_on_leaving_lane` | bool | `true` | `true` | Fail when the ego leaves the lanes ahead of it |
| `scenario.lanes_ahead_m` | float | `1000.0` | `1000.0` | How far the lanes ahead reach from the start of the spawn lanelet (m) |
| `scenario.leaving_lane_seconds` | float | `0.2` | `0.2` | How long the ego has to be off those lanes before the run fails |
| `scenario.fail_on_any_collision` | bool | `true` | `true` | Fail on any collision of the ego; `false` fails only on a collision with NPC1 |

**Behavior:**
- Unless `ego.goal_lanelet_id` is set, sends the ego down its lane (the goal an ego that plans its own route needs; a TrafficManager ego follows the route there): to the middle of the last lanelet ahead of the spawn lanelet before the next junction (on Nishi-Shinjuku, 22 from 20 and 21 from 19)
- Sets all traffic lights to GREEN
- Registers a lane change of NPC1 towards the ego after `cut_in_after_seconds`
- Pass condition: NPC1 has been on the ego's lane for `hold_seconds`, with no collision
- Fail conditions: the ego collides (with anything, or only with NPC1 when `fail_on_any_collision` is `false`), leaves the lanes ahead of it, or the timeout is reached

#### Pedestrian Dart-out

Tests that the ego stops for, or avoids, a pedestrian who runs into the road
from the kerb. Run unexpanded, the ego spawns on lanelet 19 of the
Nishi-Shinjuku map; the config's `sweep:` expands one case per lane with no
lane on its kerb side (see [Pedestrian Dart-out](scenarios/pedestrian_dart_out.md),
which also covers the pedestrian who turns back).

| Config |
|--------|
| `pedestrian_dart_out/pedestrian_dart_out` |

**Scenario-specific parameters:**

| Parameter | Type | Default | Shipped | Description |
|-----------|------|---------|---------|-------------|
| `scenario.pedestrian_ahead_m` | float | `35.0` | `35.0` | How far ahead of the ego's spawn, along its lanelet, the pedestrian waits at the kerb (m) |
| `scenario.pedestrian_offset_m` | float | `3.0` | `3.0` | The pedestrian's distance from the lane's centreline, on its kerb side (m; the sign is ignored; not 0) |
| `scenario.trigger_distance_m` | float | `20.0` | `20.0` | The pedestrian steps out once the ego is this close to it (m) |
| `scenario.walk_speed_ms` | float | `2.0` | `2.0` | Walking speed into the road (m/s) |
| `scenario.turn_back_ttc_s` | float \| null | null | null | Turn back to the kerb when a vehicle's time to collision with the pedestrian is at most this (s); `null`: not by TTC |
| `scenario.turn_back_distance_m` | float \| null | null | null | Turn back when a vehicle is at most this far from the pedestrian along the road (m); `null`: not by distance |
| `scenario.turn_back_within_m` | float | `1.0` | `1.0` | How far onto the road, from the kerb, the pedestrian may be and still turn back (m) |
| `scenario.walker_type` | str | `"walker.pedestrian.0015"` | `"walker.pedestrian.0015"` | The pedestrian's blueprint: a `walker.*` one, or `auto`, `auto:child`, `auto:adult`; `null` is the default, and anything else is refused before the run |
| `scenario.pass_beyond_m` | float | `10.0` | `10.0` | How far past the pedestrian's crossing line, on the ego's own lanelet, the pass point lies (m): at least 3 |
| `scenario.timeout_seconds` | float | `25.0` | `25.0` | Maximum scenario duration |

**Behavior:**
- Sets all traffic lights to GREEN
- Registers the pedestrian's walk across the lane, triggered when the ego comes within `trigger_distance_m`
- Pass condition: the ego comes within 3 m of the point `pass_beyond_m` past the crossing
- Fail conditions: the ego hits the pedestrian, or the timeout is reached

#### Adversity

Stages one adversarial action of an NPC or a pedestrian against the ego, picked
by `scenario.kind`. Each case and its full parameter table are in
[Adversities](scenarios/adversity.md); the actions themselves are in
[Adversarial Actions and NADE](adversity.md).

Unlike the other examples these are concrete cases on Town10HD_Opt: run them
with `map=town10hd_opt` (`uv run scenario scenario=adversity/brake_check
map=town10hd_opt`). On the default map their lanelet ids name other lanelets
or none, so each names its map, `scenario.required_map: Town10HD_Opt`, and is
refused before anything starts on any other `map.name` (#2253) -- or, picked
by a glob (`scenario='*/*'`), skipped with a warning while the rest of the
batch runs ([Batch Execution with Glob
Patterns](#batch-execution-with-glob-patterns)).

| Config | `kind` | The adversity |
|--------|--------|---------------|
| `adversity/brake_check` | `brake_check` | NPC1, ahead of the ego, brakes hard to a stop |
| `adversity/ignore_leader` | `ignore_leader` | NPC1, behind a slow ego, speeds up as if the ego were not there |
| `adversity/cut_in` | `cut_in` | NPC1 changes in front of the ego from the lane beside |
| `adversity/traffic_rule` | `traffic_rule` | NPC1 drives on through its red light |
| `adversity/jaywalking` | `jaywalking` | A pedestrian walks straight across the road, off any crosswalk |
| `adversity/nade` | `nade` | Background vehicles stage the adversities, sampled by NADE |

### Scenario Evaluation

Each scenario registers **pass conditions** and **fail conditions**. The tick loop evaluates them every frame:

- **First pass condition satisfied** → scenario passes
- **First fail condition triggered** → scenario fails
- Common fail conditions: `TimeoutCondition` (exceeded time limit), `EntityExistenceCondition` (ego destroyed)

### ODD and Coverage

Every run is measured against an ODD, named by the `odd` key (`default` unless
overridden). Its attributes are sampled on every tick and written, with the
scenario's own cover items, to `{ScenarioName}_coverage.json`.
`scenario-coverage outputs/` merges those files into a report. See
[ODD](odd.md) and [Coverage](coverage.md).

```bash
uv run scenario scenario=intersection_passing/left_turn odd=path/to/urban.yaml
uv run scenario-coverage outputs/ --markdown coverage.md
```

The ODD `odd` names is read before anything is built, on every path (a single
run, a batch -- local, SLURM or Flyte, before it is submitted -- and a lanelet
sweep): a file that cannot be read or parsed, or a name that is no ODD's
(`odd=/no/such.yaml`), is refused in one line headed `odd:` (#2791).

Before running, `scenario-odd route` plans each scenario's ego route on the
Lanelet2 map (no CARLA server) and reports which parts of it are outside the
ODD, which are undecided until run time, the metres it is expected to cover
in each bucket, and the buckets no route reaches
([Checking a planned route](odd.md#checking-a-planned-route)):

```bash
uv run scenario-odd route path/to/urban.yaml 'intersection_passing/*' lane_change/left
```

### Output Files

Each scenario run generates output in `outputs/YYYY-MM-DD/HH-MM-SS/` (a run
started in the same second as another run or a batch gets `HH-MM-SS-1`, then
`HH-MM-SS-2`, ...: every run has a directory of its own, unless
`hydra.run.dir=` names one):

| File | Description |
|------|-------------|
| `{ScenarioName}.log` | CARLA native recording (replay format). Absent when the server refuses the recorder or cannot open the path (a remote or containerised server that does not share the output directory): the run warns "CARLA recorder unavailable" and goes on, its trajectory log's `warmup` record with `start_frame` null |
| `{ScenarioName}_result.json` | Machine-readable result with condition statuses |
| `{ScenarioName}_coverage.json` | ODD and scenario coverage hits of the run (merge with `scenario-coverage`, see [Coverage](coverage.md)) |
| `{ScenarioName}_gate.json` | A logical scenario's gate record: its case, outcome and the ego's drive in the route's frame, which `scenario-gate` judges the scenario's gate from (a document with a gate only, see [Gates](gate.md)) |
| `{ScenarioName}_odd.tar.gz` | The run's ODD as the files it was read from (an ODD read from OpenODD YAML; openodd's transmission archive, named by its revision; see [Versions of an ODD](odd.md#versions-of-an-odd)) |
| `{ScenarioName}_requirements.lock` | What the run ran with: every installed distribution pinned, in the requirements format (`pip install -r`), headed by the framework, the scenario's package, Python and the platform. A distribution from git is pinned to its commit; an editable one (a checkout) names its directory, commit and whether it had uncommitted changes (`dirty`: `null` in `_environment.json`, "uncommitted changes unknown" in the lock, when `git status` failed or timed out) |
| `{ScenarioName}_environment.json` | The same, structured; `_result.json` carries its summary (`environment`: the framework, the scenario's package -- the distribution providing the scenario class's module, or, for one installed editable, the checkout holding its file; of a namespace package shared by several distributions, or installed editable beside one that provides it, the first listed whose installed files hold the module's file; else the first listed whose files cannot rule it out (no readable RECORD, such as an egg-info install); else, only when every listed one's RECORD was read and lists that file nowhere, the editable or local one whose checkout holds it; else the first listed --, key dependencies, and the lock's id -- the SHA-256 of what it pins -- so runs on one environment can be found by it) |
| `{ScenarioName}.trajectory.jsonl` | The run, tick by tick, and the map, plan, conditions and verdict ([Trajectory Log](trajectory_log.md)); make it a Rerun recording to see the run ([Seeing a run](#seeing-a-run)), or a T4Scene (tier4/T4Scene) with `scenario-t4scene` ([T4 Scene](t4_scene.md)), or a Waymo Open Sim Agents Challenge rollout with `scenario-wosac` ([WOSAC Rollouts](wosac.md)) |
| `{ScenarioName}.rrd` | The Rerun recording of the trajectory log, with `rerun.enabled=true` ([Seeing a run](#seeing-a-run)) |
| `{ScenarioName}.mp4` | The bird's-eye video of the trajectory log, when `scenario-video` drew one ([As a video](#as-a-video)) |
| `{ScenarioName}.sensors.rrd` | The driver's sensors recorded during the run (`rerun.lidar`, `rerun.cameras`); merged into `{ScenarioName}.rrd` and removed, so only left behind by a run or merge that did not finish ([Sensors in the recording](#sensors-in-the-recording)) |
| `{ScenarioName}.metrics.rrd` | No longer written: the converter draws the metrics itself ([Metrics in the recording](#metrics-in-the-recording)). Older versions wrote the run's metrics here before merging them into `{ScenarioName}.rrd`, so one is only left behind by such a version's run killed during that merge; it still counts as the run's output |
| `{ScenarioName}.t4scene.pb`, `{ScenarioName}.t4scene.map.pb` | The trajectory log as a T4Scene and the map it names, with `t4scene.enabled=true` ([T4 Scene](t4_scene.md)) |
| `{ScenarioName}.t4/` | The run as a T4 dataset (a directory, its version `0` inside), with `t4.enabled=true` ([T4 Dataset](t4_dataset.md)) |
| `{ScenarioName}.t4.frames.json` | The CARLA frame each of the T4 dataset's sweeps and images was taken on, which a T4Scene's sensor data is placed by ([T4 Scene](t4_scene.md#sensor-data)) |
| `{ScenarioName}.sumo/` | The SUMO backend's log, generated demand and, with `fcd_output`, its floating car data (`fcd.xml`) and clock (`clock.csv`), with `traffic=sumo` ([Traffic Backends](traffic_backends.md)) |
| `batch_results.json` | Batch summary (glob/batch mode only) |

**Result JSON format:**

`{ScenarioName}_result.json` holds the result (`passed`, `verdict`,
`message`, `elapsed_seconds`, `condition_statuses`), then `rerun_recording`
(the `.rrd` made of the run, with `rerun.enabled=true`), `failure` (on a
failed run, below) and `invalid` (on an invalid run, below) when they apply, then `environment` (the summary of
`_environment.json`) and `traffic` (what drove the traffic: the backend's
name, its settings and seed, and with SUMO how many vehicles it simulated at
each level when the run ended). Either of the last two is left out when it
could not be read; `traffic` also when it holds a value JSON cannot (a
plugin backend's path object), with a warning, and a number in it that is
not finite is `null`. The scenario's name is not in it: the file is named after
it, and `batch_results.json` adds it to each of its entries.

On a pass, `message` is the message of the pass condition that fired -- here
an `AndCondition` of two `StickyCondition`s, which joins its children's
messages with ` AND ` -- or `Scenario completed successfully` when
`is_done()` ended the run. When a fail condition ends the run, it is that
condition's message. `elapsed_seconds` (and a failure's `at`) is the tick the
run ended on, though the message may name an earlier time: a collision at
3 s under an `AndCondition` that fires at 10 s ends the run at 10 s, its
message still saying 3 s.

`condition_statuses` has one entry per registered condition (none when the
ego gave up before the tick loop began, as no condition was checked), pass
conditions first, then fail and invalid conditions, each labelled `pass[i](label)`,
`fail[i](label)` or `invalid[i](label)`: whether it was
satisfied -- had fired, so `true` for a fail condition that triggered --
when the run ended, its message (`not triggered` for a fail
condition that was not, `not yet satisfied` for a pass condition), its class,
its role, and its `details` (an `AndCondition`'s are its children's statuses,
cut short here, whose `satisfied` says the same of each child on its last
check, with an empty `message` when it had not fired). A run of `intersection_passing/straight`:

```json
{
  "passed": true,
  "verdict": "passed",
  "message": "Entity 'Ego' is on road '5' (any lane) (s=12.40, t=-1.75) at 1.10s AND Entity 'Ego' is on road '12' (any lane) (s=3.05, t=-1.80) at 3.42s",
  "elapsed_seconds": 3.42,
  "condition_statuses": [
    {
      "label": "pass[0](ego_on_road_5_sticky AND ego_on_road_12_sticky)",
      "satisfied": true,
      "message": "Entity 'Ego' is on road '5' (any lane) (s=12.40, t=-1.75) at 1.10s AND Entity 'Ego' is on road '12' (any lane) (s=3.05, t=-1.80) at 3.42s",
      "condition_type": "AndCondition",
      "role": "pass",
      "details": {"operator": "AND", "children": ["..."]}
    },
    {
      "label": "fail[0](speed_check_delay AND ego_min_speed)",
      "satisfied": false,
      "message": "not triggered",
      "condition_type": "AndCondition",
      "role": "fail",
      "details": {"operator": "AND", "children": ["..."]}
    },
    {
      "label": "fail[1](scenario_timeout)",
      "satisfied": false,
      "message": "not triggered",
      "condition_type": "TimeoutCondition",
      "role": "fail",
      "details": {"timeout_seconds": 15.0}
    },
    {
      "label": "fail[2](ego_existence)",
      "satisfied": false,
      "message": "not triggered",
      "condition_type": "EntityExistenceCondition",
      "role": "fail",
      "details": {"entity_name": "Ego"}
    }
  ],
  "environment": {
    "id": "731d9cc2a8447ef6f9230be81346e8e8297d9e85eb4570bdb68ce91964472fdf",
    "python": "3.12.3",
    "platform": "Linux-6.8.0-60-generic-x86_64-with-glibc2.39",
    "framework": {
      "name": "autoware-carla-scenario",
      "version": "23.1.24",
      "source": {"kind": "index"}
    },
    "scenario": {
      "name": "autoware-carla-scenario",
      "version": "23.1.24",
      "source": {"kind": "index"}
    },
    "packages": {
      "openodd-py": "0.18.0",
      "typesafe-carla": "0.8.1",
      "simple-lanelet2": "1.2.3",
      "hydra-core": "1.3.7",
      "numpy": "2.5.3"
    }
  },
  "traffic": {
    "backend": "traffic_manager",
    "port": 8100,
    "random_seed": 0,
    "follow_visibility": false,
    "visibility_m": null
  }
}
```

`environment.scenario` names the distribution the scenario's class comes
from, as `framework` does: the framework itself for a built-in scenario like
this one, a scenario package's own otherwise, `null` when no installed
distribution is found for it. A `source` other than `index` says where the
distribution came from (`vcs` with its URL and commit, `editable` with its
directory and commit, ...).

**Why a run failed:**

A failed run's result has a `failure`: the fail condition that ended it, and a
*category* that names what went wrong the same way in every scenario, where
the condition's label is the scenario author's. A batch, a sweep or two
versions of a driver can then be compared by what went wrong
(`batch_results.json` carries it for every case, and the summary prints it).

```json
"failure": {
  "condition": "fail[1](scenario_timeout)",
  "category": "progress",
  "at": 25.0,
  "message": "Timeout after 25.00s (limit: 25.0s)",
  "detail": "stalled",
  "also_triggered": []
}
```

| Category | What went wrong |
|---|---|
| `collision` | The ego hit something |
| `traffic_rule` | It broke a traffic rule: ran a red light, drove against the traffic |
| `signalling` | It did not signal what it did (no turn indicator) |
| `lane_keeping` | It left its lane or the road |
| `stability` | It did not drive steadily: sawed at the steering, weaved, flicked its indicators |
| `safety_margin` | It came too close: time to collision, headway, distance |
| `progress` | It did not get where the scenario asked in time |
| `driver` | The driver ended the run itself |
| `infrastructure` | The run could not go on: the ego vanished, or the run raised |
| `other` | None of these, or a condition that does not say |

A scenario gives a fail condition its category when it registers it:

```python
from autoware_carla_scenario.failure import FailureCategory

self.register_fail_condition(
    PersistentCondition(AndCondition([...]), 0.5, label="no_left_indicator"),
    category=FailureCategory.SIGNALLING,
)
```

Without one, the condition says (`BaseCondition.failure_category()`): a
collision condition is `collision`, a timeout `progress`, a time-to-collision
or headway condition `safety_margin`, the ego's existence `infrastructure`,
and a `MetricCondition` what its metric reads (the
collision metrics `collision`, `offroad` `lane_keeping`, `wrong_lane`
`traffic_rule`, the weaving ones `stability`, the CommonRoad ones
`safety_margin`); it is judged once the run is over, and fails it at the time
its metric's NG time ran out ([Metrics](metrics.md#judging-a-run-on-a-metric)). A sticky or persistent
condition says what it wraps. A combination of conditions (AND, OR, NOT) says
nothing, and the run's failure is `other`: give it a category.

> **A persistent condition never fires around a failure-only condition.**
> `PersistentCondition` counts only the ticks its child *passes*, and resets on
> a failure. `CollisionCondition`, `OffRoadFractionCondition`,
> `EntityExistenceCondition` and `TimeoutCondition` never pass: they report a
> failure (`passed=False`) or nothing (their classes set
> `REPORTS_ONLY_FAILURE`). So `PersistentCondition(OffRoadFractionCondition(...), 0.5)`
> -- "off the road for 0.5 s" -- never fires, and never fails the run.
> Building one logs a warning, and the scenario editor's validator warns on
> the Persistent card. What to write instead depends on the condition:
>
> - `CollisionCondition` and `TimeoutCondition` keep their failure once they
>   have fired (a collision is cached, a timeout stays past its limit), so
>   there is nothing to wait out: register them on their own.
>   `PersistentCondition(NotCondition(condition), d)` would only fail the run `d`
>   later, not say that anything held for `d`.
> - `OffRoadFractionCondition` and `EntityExistenceCondition` check again on
>   every tick, so a plain `NotCondition(condition)` turns their failure into a
>   pass the persistent condition counts, and it fires once the failure has
>   held for the duration (a NOT says no category: give it one).
> - To say a state has *not* held for a while, wrap the condition for that
>   state in `NotCondition(..., holds_when_pending=True)`, as the
>   [cut-in example](scenarios/cut_in.md#staying-on-the-lanes-ahead) does.
>
> Only a direct child is recognised: a failure-only condition under a sticky,
> AND or OR condition inside the persistent one draws no warning.

`verdict` is `passed`, `failed` or `invalid`. `passed` is `false` for an
invalid run, so a reader that knows only `passed` never counts it as a pass.

#### Why a run was invalid

A run can end without testing what its scenario is about: a road user meant
to dart out unseen from behind a parked car was in the ego's sight before it
darted. A scenario says so with an *invalid* condition: `assertions.invalid`
in a [document](scenario_editor.md) (the same form as `pass` and `fail`), or
`register_invalid_condition()` in Python. It is checked every tick and fires
on any result, as a fail condition does. When one holds the run stops, its
verdict is `invalid`, and its result has an `invalid` record instead of a
`failure`:

```json
"invalid": {
  "condition": "invalid[0](all:seen_before_dart)",
  "at": 6.35,
  "message": "Entity 'pedestrian' is visible to 'ego' ... AND ...",
  "also_triggered": []
}
```

- **On the same tick as a pass or fail condition**, the invalid condition
  decides. That tick shows the scenario was not set up, so a pass or a
  failure on it is not about the scenario. The fail conditions that held too
  are named in `also_triggered`, and stay `satisfied` in
  `condition_statuses`, so a collision is never hidden.
- **What an invalid run skips:** its metric conditions are not judged --
  each status reads `not judged: the run was invalid`, with `"judged": false`
  and the `reason` in its details
  ([Judging a run on a metric](metrics.md#judging-a-run-on-a-metric)) -- and
  its coverage file records no outcome, so no failure rate counts it.
- **Not allowed:** a `MetricCondition`, judged once the run is over, is
  refused as an invalid condition, as it is as a pass condition.
- **A batch:** tags the case `INVALID` and prints `N/M scenarios passed, K
  invalid`. Its entry in `batch_results.json` has `"verdict": "invalid"` (a
  case that raised has `"error": true`, as before).
- **A sweep** (`--multirun`, the lanelet sweeper's or Hydra's own): leaves
  an invalid case out of what it counts, as a batch does. The case is not
  retried, and the sweep passes when every case that was not invalid passed;
  one of invalid cases alone fails ([Exit Codes](#exit-codes)).
- **`scenario-gate`:** leaves invalid runs out of every criterion
  ([Gates](gate.md#what-a-run-records)).

`detail` tells a `progress` failure apart by how the ego ended the run:
`never_moved` (it never drove 1 m), `stalled` (it had stood
still for 3 s or more: waiting for something that never cleared) or `moving`
(it was driving, but not where the scenario's pass condition asked). The other
fail conditions that held when the run ended are in `also_triggered`. The
driver ending the run is `driver`, and a case that raised on every attempt is
`infrastructure`.

### Exit Codes

| Code | Meaning |
|------|---------|
| 0 | All scenarios passed: every case of a batch or a sweep that was not invalid passed, and at least one did ([Why a run was invalid](#why-a-run-was-invalid)); a batch or a sweep whose cases were all invalid exits 1. A single run that is invalid exits 1 |
| 1 | One or more scenarios failed or errored, or configuration/runtime error (a batch refusing a config value a case would refuse prints `Error: <case>: <key> ...` before anything is built; so does a batch whose cases name two `canvas.config` files, and a single run whose scenario's config sets `launcher.type`, which only a glob batch reads) |
| 2 | Refused before anything ran: the scenario does not type-check, an extra it asks for (`rerun`, `t4`, the Rerun SDK `rerun.lidar` and `rerun.cameras` record with) is not installed, carla_canvas is not installed or the `canvas.config` file is not there (or it is another file than the one the process already applied: a later job of Hydra's own sweeper), a `scenario=` glob that matches no config or is not a valid pattern, `scenario=` given more than once with different values, a `--no-wait` without `launcher=slurm`, a `--resume-from` that is not a whole number of at least 1 or that nothing would read (a single run, Hydra's own sweeper), a `--resume-into` directory the batch cannot resume into, `launcher=slurm` without `scenario=`, a batch's command line that does not compose (an override of a key the config does not have: `Error: <scenario>: could not override ...`), a batch's `hydra.run.dir=` (`hydra.sweep.dir=`) that is not empty or is given with `--resume-into`, or (in a lanelet sweep) a Hydra sweep override on its command line (`seed=1,2`) or a config value its runs would refuse, such as a `t4scene.step_s` that is not a multiple of the tick or a `sweep.resume_from` that is not a whole number |
| 130, 143 | Stopped by Ctrl-C (130) or `SIGTERM` (143), after the run stopped what it started (its CARLA server, its Autoware stack); a sweep first stops the case it is running. Ctrl-C prints `scenario: interrupted` rather than a traceback, and the process still dies by `SIGINT`, as Python's own does, so a parent sees the signal (a shell's 130) |

The same codes hold however the cases run: a single run, a glob batch, a
`--multirun` (each case of the scenario's sweep in one batch,
`hydra/sweeper=lanelet_constraint`, or Hydra's own sweeper over
comma-separated values) and `launcher=slurm`, which waits for the array and
collects it. A sweep runs every case before it exits, so 1 means at least
one case failed, or every case was invalid; the summary names how many. A
sweep, either sweeper, counts cases as a batch does: one an invalid
condition ended (its result says `"verdict": "invalid"`) is left out, so a
sweep of invalid and passed cases exits 0, and one of invalid cases alone
exits 1 with `Sweep failed: all N case(s) were invalid: none tested its
scenario.` A refusal ends a sweep at once
with 2, since every case after it would be refused too. A run with no case
to run (nothing expanded, or `--resume-from` past the last case) exits 1:
exit 0 always means something ran and passed. In a lanelet sweep, a case
whose result JSON is unreadable or has no boolean `passed` (a missing key,
`"false"`, `1`) has no verdict and counts as failed. The exceptions:

- Under Hydra's own sweeper (`scenario --multirun key=a,b`, no
  `hydra/sweeper=`), a case that raises an exception does not end the sweep
  either: its traceback is logged, it counts as errored, and the sweep goes
  on. Once every case has run, `Sweep failed: N of M case(s) failed:` (with
  `(K invalid)` before the colon when K cases were invalid) names
  each failed case, an errored one with `(errored: <exception>)`, and the
  process exits 1. A case is named by its overrides as given, the text its
  `.hydra/overrides.yaml` records (a `\${` escape kept, so it reruns the
  case as it ran), as are its `case_errored.json` and a crash report's
  `repro.sh`. A single run that raises exits 1 with the traceback, as
  before.
- `launcher=slurm` with `--no-wait` exits 0 once the batch and its collect
  job are submitted (non-zero when the collect job could not be submitted;
  [SLURM](slurm.md)); its verdict is what `scenario-slurm wait` or
  `scenario-slurm collect` exit with.
  Interrupted while it waits, it cancels the batch's jobs (every submission's
  array and collect job, as `scenario-slurm cancel` does) and exits with the verdict
  of what it collects (`launcher.cancel_on_interrupt`, the default), or exits 130
  and leaves the array running.

---

## Driving the Ego with an External Policy

By default CARLA's TrafficManager drives the ego. To hand it to an external driving
policy over the `egodriver` gRPC contract instead, start the policy server and select
the `carla_driver` entity:

```bash
# 1. Start the policy (in its own environment)
uv run carla-driver-interface serve --policy route_follower --port 50051

# 2. Run any scenario against it
uv run scenario ego.entity=carla_driver driver.address=localhost:50051
```

`ego.entity` accepts:

| Value | Behaviour |
| --- | --- |
| `autopilot` (default; also when `ego.entity` is null) | CARLA's TrafficManager drives the ego |
| `autoware` | Autoware drives the ego, over the `AutowareBridge`; with `autoware.launcher` the framework starts a fresh Autoware per scenario ([Autoware as the Ego](autoware.md)) |
| `carla_driver` | An external policy drives the ego |
| `ros2` | ROS 2 nodes drive the ego over DDS, with no bridge node ([ROS 2 over DDS](ros2.md)) |
| `hils` | ECUs under test drive the ego, through the resident HILS bridge `scenario-hils` (`hils.host`, `hils.port`; [HILS Bridge](hils.md)), or [virtual ECUs](hils.md#virtual-ecus) the run serves itself (`hils.config`) |

Any other value (`false`, `''`, `Autoware`) is refused before anything
starts, showing it: `Unknown ego.entity: False. Expected one of: ...`.

Common overrides:

```bash
# Query the policy every simulation tick instead of every other one
uv run scenario ego.entity=carla_driver driver.policy_timestep_s=0.05

# Pin the rig origin offset when the derived value looks wrong (CARLA 0.9.x)
uv run scenario ego.entity=carla_driver driver.rear_axle_offset_m=-1.4

# Send a smaller, cheaper camera frame
uv run scenario ego.entity=carla_driver \
    driver.cameras.0.image_width=480 driver.cameras.0.image_height=302
```

See [External Driver Interface](driver_interface.md) for the full reference.

### Rendering sensors with carla_canvas

[carla_canvas](https://github.com/autowarefoundation/carla_canvas) renders cameras and
LiDARs behind the CARLA API instead of the CARLA server: a configuration file
names a renderer service (3D Gaussian splatting, a LiDAR world model such as
[LidarVerse](https://github.com/hakuturu583/lidarverse), ...) and the sensor
types it renders, and typesafe_carla's sensor plugin hands those sensors'
measurements over from the service. `canvas.config` points a run at such a
file; nothing else about the run changes -- the scenario, the driver and the
measurements they read are the same:

```bash
pip install 'carla-canvas[client]>=0.2'
uv run scenario scenario=cut_in/left ego.entity=carla_driver \
    canvas.config=path/to/lidarverse.yaml
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `canvas.config` | str | `null` | A carla_canvas configuration: its sensors are rendered by its renderer; `null` leaves every sensor to CARLA, and anything but a path (`''`, `false`) is refused before the run |

The run sets `CARLA_CANVAS_CONFIG` and `TYPESAFE_CARLA_SENSOR_PLUGIN` before
any sensor listens, which is when typesafe_carla loads the plugin, once for
the process: the cases of a batch name one file (a batch naming two is
refused, `Error: the cases name 2 canvas.config files ...`, exit 1), and a
later job of Hydra's own sweeper in the same process (`--multirun
canvas.config=a.yaml,null`) that names another file, or none, is refused
(exit 2): run those as separate runs. A missing file or carla_canvas client
is refused before the run, exit 2. The renderer is the configuration's: started by the plugin when
nothing answers at `renderer.endpoint` and the file gives a
`renderer.command`, or run by hand (`carla-canvas serve --config ...`).
carla_canvas is not an extra of this package: it needs protobuf 7, and the
vendored alpasim modules are regenerated on protobuf 4. Under SLURM the file is
the nodes' path.

---

## `scenario-hils` - Streaming the Ego to ECUs (HILS)

A resident process on the HILS PC that follows a run's ego in CARLA, sends ECUs
under test their sensors' and buses' traffic (CAN, GNSS, LiDAR packets, camera
frames) through hilspy, initializes and finalizes them around each scenario,
and hands their commands back to a run with `ego.entity=hils`; configured by
one YAML file:

```bash
uvx --from 'autoware-carla-scenario[hils]' scenario-hils --example > hils.yaml
uvx --from 'autoware-carla-scenario[hils]' scenario-hils hils.yaml
```

See [HILS Bridge](hils.md).

---

## `detect-no-3d-model` - 3D Model Detection

Detects lanelets that do not have a matching 3D ground model in CARLA. Useful for identifying areas where vehicle ground-projection ray casting will fail. Requires a running CARLA server; it loads the map itself (step 2).

### How It Works

1. Reads the map configuration YAML and resolves its map files the way `uv run scenario` does (see [Input YAML Requirements](#input-yaml-requirements))
2. Connects to the CARLA server and loads the map -- mounting its content pack on the server first when `map.pack` is set, as a run does, then installing the OpenDRIVE first when `map.overwrite_xodr` is set, by name otherwise -- and, for a map that carries no OpenDRIVE, reads it back out of the loaded world into the map cache, as a run does
3. For each lanelet's center point, casts one downward ray from `--ray-upper` above its estimated z, `--ray-upper` + `--ray-lower` long, to detect ground geometry
4. Reports lanelets where the ray does not hit any 3D surface
5. Writes the detected IDs to the YAML configuration's `no_3d_model_lanelet_ids` field

The IDs go into `no_3d_model_lanelet_ids` in the YAML's `map:` section when it has one, and at the top level otherwise (the same place the map settings are read from). An existing value is replaced whatever its style (a block list, a flow list such as `[1, 2]`, an empty value, `null`); a missing key is added after the section's last entry. The file is edited as text, so comments, `${...}` interpolations and line endings are kept, and it is replaced atomically (a symlinked YAML is written through to its target). The edited text is parsed again first: if anything other than that one value would change -- or the section cannot be edited as text, e.g. `map: {name: X}` -- the tool exits with an error, prints the detected IDs, and leaves the file as it was.

Ctrl-C prints `detect-no-3d-model: interrupted` and exits 130.

### Usage

Run it from the repository root: the example map configs live under
`autoware_carla_scenario/src/autoware_carla_scenario/examples/conf/map/`, and `nishishinjuku.yaml` names its files relative to the root
(`data/nishishinjuku.osm`).

```bash
CONF=autoware_carla_scenario/src/autoware_carla_scenario/examples/conf/map

# Basic detection using map config YAML
uv run detect-no-3d-model $CONF/nishishinjuku.yaml

# A map named only by map.source (its OpenDRIVE is read back from CARLA)
uv run detect-no-3d-model $CONF/town10hd_opt.yaml

# Connect to a remote CARLA server
uv run detect-no-3d-model $CONF/nishishinjuku.yaml --host 192.168.1.100 --port 3000

# Match a run that overrides entity.ground_projection_ray_distance_* (hilly terrain)
uv run detect-no-3d-model $CONF/nishishinjuku.yaml --ray-upper 10.0 --ray-lower 20.0

# Longer timeout for slow connections
uv run detect-no-3d-model $CONF/nishishinjuku.yaml --timeout 30.0

# Debug logging
uv run detect-no-3d-model $CONF/nishishinjuku.yaml -v
```

### Command-Line Options

| Option | Short | Required | Default | Description |
|--------|-------|----------|---------|-------------|
| `yaml_path` | - | Yes | - | Path to map configuration YAML (map settings at the top level or under `map:`; see below) |
| `--host` | - | No | `localhost` | CARLA server hostname |
| `--port` | - | No | `2000` | CARLA server port, 1-65535 |
| `--ray-upper` | - | No | `5.0` | Ray search range above z estimate (meters); the runner's `entity.ground_projection_ray_distance_upper` |
| `--ray-lower` | - | No | `10.0` | Ray search range below z estimate (meters); the runner's `entity.ground_projection_ray_distance_lower` |
| `--timeout` | - | No | `10.0` | CARLA client timeout (seconds); positive and finite |
| `--verbose` | `-v` | No | false | Enable DEBUG logging |

The ray defaults are the runner's shipped `entity.*` values, so the tool flags
only lanelets a run's own ground projection would miss. If your runs override
`entity.ground_projection_ray_distance_upper`/`_lower`, pass the same values
here, or the tool may flag lanelets those runs project onto (or miss ones they
cannot).

`--ray-upper` and `--ray-lower` must be finite and non-negative, with a
positive sum, as the runner's keys must be: a ray of no length hits nothing, so
every lanelet would be flagged and written to the YAML. The tool refuses such
values, a `--timeout` that is not positive and finite, and a `--port` outside
1-65535, with a usage error
(exit 2) before it connects to CARLA or reads the YAML.

### Input YAML Requirements

The map settings are resolved exactly as the scenario runner resolves the `map` config group: `lanelet2_path` and `xodr_path` (`~` and `${oc.env:...}` work; a relative path is taken from the working directory), `directory`, `source`, `pack`, `pack_sha256`, `projector_type` and `overwrite_xodr` (see [Map Configuration](#map-configuration)). A map given by files needs at minimum:

```yaml
name: NishishinjukuMap          # CARLA map name
xodr_path: path/to/map.xodr     # Path to OpenDRIVE file
lanelet2_path: path/to/map.osm  # Path to Lanelet2 file
```

A map given by `source` or `directory` needs only that key (`name` defaults to the map directory's name); when it ships no OpenDRIVE, the tool reads the road network back out of the loaded CARLA world and caches it, as a run does. With `overwrite_xodr: true` the OpenDRIVE is installed into the CARLA asset named by the `<MAP_NAME>_PATH` environment variable before the map is loaded; otherwise the installed file is loaded as it is. The installed file **stays overwritten** after an `overwrite_xodr` run (the tool's or a scenario run's), so a later run of the same CARLA map without `overwrite_xodr` loads that road network, not CARLA's own; the installation's original is kept beside it as `<file>.orig` before the first overwrite, and an OpenDRIVE derived from the installation is copied from that original (see [OpenDRIVE comes from CARLA](maps.md#opendrive-comes-from-carla)).

A map from a content pack (`pack`) is fetched when the config is read, and the pack is installed and mounted on the server before the map is loaded, exactly as `uv run scenario` deploys it: into `$AUTOWARE_CARLA_SCENARIO_PACKS_DIR`, else `~/.autoware_carla_scenario/packs` (the tool reads no `server.packs_dir`), a directory a server on another machine must see at the same path. A server that already has the map from that pack is used as it is, and nothing is unmounted afterwards ([content_packs.md](content_packs.md)). A pack that cannot be mounted is reported as a single `detect-no-3d-model: error: cannot load CARLA map ...` line with exit status 1.

These keys may also sit under a `map:` section (as in the example `nishishinjuku.yaml`, a `# @package _global_` config); `no_3d_model_lanelet_ids` is then written there too.

A config that cannot be read, is not valid YAML, or does not name a usable map -- a `pack` that cannot be fetched or does not carry the map (no GitHub token, say) included -- is reported as a single `detect-no-3d-model: error: ...` line with exit status 1, before CARLA is contacted.

### Integration with Scenario Runner

The detected lanelet IDs are stored in the map config's `no_3d_model_lanelet_ids` field. The scenario runner's sweep feature uses this list to exclude problematic lanelets from automatic spawn point selection.

---

## `scenario-document` - Scenario Documents

The [Scenario Editor](scenario_editor.md) is a static web app: it saves a
scenario as the Scenario IR's YAML and checks it only as far as its schema
says. `scenario-document` is what the framework does with such a document:

```bash
# Run the framework's validator: exit status 1 when the document cannot be
# read or has an error, 0 otherwise (warnings are printed, not failed on)
uv run scenario-document validate my_scenario.yaml

# Print the Hydra scenario config the document runs as (and its own map
# group, when it names a map of its own)
uv run scenario-document compile my_scenario.yaml

# Rewrite a document an older release wrote in the current format: to
# standard output, -o a file, or -i the document itself
uv run scenario-document migrate -i my_scenario.yaml

# Export it as a reproducible Scenario Package and the wheelhouse built from
# its lockfile: both side by side in a directory. The package carries a
# GitHub workflow that opens upgrade pull requests (--no-upgrade-workflow:
# without it) ...
uv run scenario-document export my_scenario.yaml -o exports/
# ... with links in its README that open it in the published editor
# (upgrade takes --repository too; default: the checkout's origin) ...
uv run scenario-document export my_scenario.yaml -o exports/ \
  --repository https://github.com/OWNER/NAME
# ... or the wheelhouse alone, zipped under its own directory
uv run scenario-document export my_scenario.yaml -o my_scenario.zip

# Upgrade an exported package to this release: migrate its document, export
# it again, and replace only the files the export generates (-n: list what
# would change). To upgrade to a given release, run that one:
#   uvx --from autoware-carla-scenario==X.Y.Z scenario-document upgrade PKG
uv run scenario-document upgrade exports/my_scenario_scenario -n

# Write the release's lock template, which the Scenario Editor upgrades a
# package's lock with (scenario_editor.md, "Upgrading an exported package")
uv run scenario-document lock-template -o lock-template.json

# Compare two runs of a scenario (its preview before and after an upgrade):
# exit status 1 when they differ as scenarios, 2 when one cannot be read
# or a tolerance (--position-tolerance, --time-tolerance) is not a number >= 0
uv run scenario-document compare-runs before/run after/run

# Write the schema the web editor generates its forms from
uv run scenario-document schema -o editor_schema.json
```

`export` locks the package, checks the lock with `uv sync --locked` and runs
the package's own tests before it builds the wheelhouse
([Exporting](scenario_editor.md)); `--no-verify` and `--no-tests` skip those
checks, `--dev-mode` allows a local-path dependency on the framework (not
portable; the manifest says so), `--force` replaces what an earlier export
left at the output (but refuses a Git work tree: update an exported package
with `upgrade` instead), and `-v` prints the tools' log. A symlink at the package,
the wheelhouse or the archive, dangling or not, counts as taken: without
`--force` the export refuses it before locking anything, and with it the link
itself is replaced, never what it points at. It needs `uv` and the
network, as locking does.

`schema` writes `web_editor/app/src/generated/editor_schema.json` in this
repository: the document's JSON Schema, every registered action, condition,
constraint and binding with its fields, the entity kinds and the starter
templates. Re-run it after changing the registry; a test fails while the
committed file is stale:

```bash
uv run scenario-document schema -o web_editor/app/src/generated/editor_schema.json
```

---

## Environment Variables

| Variable | Used By | Description |
|----------|---------|-------------|
| `CARLA_EXECUTABLE` | scenario runner | Path to CARLA's launcher (`CarlaUnreal.sh`); defaults to the one `scenario-setup` installed |
| `AUTOWARE_CARLA_SCENARIO_HOME` | `scenario-setup`, scenario runner | Moves `~/.autoware_carla_scenario` (CARLA lives in `bin/carla`) |
| `NISHISHINJUKU_XODR_PATH` | map config | Override default OpenDRIVE file path for nishishinjuku |
| `NISHISHINJUKU_LANELET2_PATH` | map config | Override default Lanelet2 file path for nishishinjuku |
| `SCENARIO_EXPORT_FRAMEWORK_VERSION` | package export | Pin exported packages to a published framework release. Not needed from a git checkout (pinned by commit), from an export's wheelhouse (`pip install --no-index --find-links <wheelhouse>`: pinned to the commit its framework wheel was built from, which the wheelhouse records in the wheel's `scenario_export_source.json`; refused for a development export's wheelhouse) or from a release installed from a package index (`pip install`, `uvx --from autoware-carla-scenario==X.Y.Z`: pinned to it); needed for a framework installed from a wheel file without that record. An installer records no source for any other wheel taken from `--find-links`, so a framework wheel you build yourself from an unreleased commit and install that way is pinned to the release of its version: install it as a file (`pip install ./<wheel>`) instead |
| `SCENARIO_EXPORT_FRAMEWORK_REPOSITORY` | package export | Repository URL recorded for a commit pin |

---

## Common Use Cases

### Use Case 1: Run a Single Scenario

```bash
# Start CARLA server first, then:
uv run scenario scenario=intersection_passing/straight
```

### Use Case 2: Run All Scenarios for a Map

```bash
uv run scenario scenario='*/*' map=nishishinjuku
```

### Use Case 3: Test on a Remote CARLA Server

```bash
uv run scenario scenario=intersection_passing/left_turn \
  server.host=192.168.1.100 server.port=2000
```

The server must already be listening at `server.host:server.port`: the runner
launches CARLA only for a local host (`localhost`, a loopback address, or this
machine's own name or address; [installation.md](installation.md#carla-simulator)).
When nothing answers at a remote host the run stops at once with `No CARLA
server reachable at 192.168.1.100:2000; the runner only launches CARLA for a
local host`, without launching CARLA here. A remote server is never
restarted: if it goes away mid-batch, the runs it drops fail (or are retried,
`server.cooldown_max_retries`) against the same address.

### Use Case 4: Run CARLA on a GPU with 8 GB of Memory

CARLA 1.0 renders with ray tracing (`r.RayTracing=True` in its
`DefaultEngine.ini`), and takes about 4.3 GB of GPU memory idle. A scenario
loads its map again when it starts (`server.world_reset: reload`), which takes
about 3.5 GB more for a few seconds: on an 8 GB GPU CARLA dies there with
`VulkanMemory.cpp ... Out Of Memory`, and the run times out waiting for it.
`-quality-level=Low` alone does not help, as it leaves ray tracing on, and a
packaged CARLA ignores `-ini:Engine:` on its command line. Turn ray tracing off
in the run's config:

```bash
uv run scenario scenario=intersection_passing/left_turn \
  server.ray_tracing=false server.quality_level=Low
```

or in your own `server` config:

```yaml
server:
  ray_tracing: false
  quality_level: Low
```

Before it launches CARLA the run writes

```ini
[SystemSettings]
r.RayTracing=0
```

into CARLA's user `Engine.ini`,
`~/.config/Epic/CarlaUnreal/Saved/Config/Linux/Engine.ini`, keeping the rest of
the file. CARLA then takes about 2.5 GB idle and about 6.6 GB at most with an
Autoware stack running. The file is CARLA's own user settings, so the setting
stays for every later launch of CARLA, by a run or by hand, until
`server.ray_tracing` writes it again (`true` turns ray tracing back on).
A CARLA that is already running when the run starts is reused as it was
launched (a warning says so): stop it, or write the file and restart it
yourself. Sensors and looks that depend on ray tracing have not been checked
with it off.

### Use Case 5: Detect Missing 3D Models Before Running Scenarios

```bash
# 1. Detect lanelets without ground geometry (from the repository root)
uv run detect-no-3d-model autoware_carla_scenario/src/autoware_carla_scenario/examples/conf/map/nishishinjuku.yaml

# 2. The detected IDs are written to no_3d_model_lanelet_ids in the YAML
# 3. Now run scenarios — sweep will skip these lanelets
uv run scenario scenario='intersection_passing/*' map=nishishinjuku
```

### Use Case 6: Resume a Failed Batch

```bash
# Original batch run (5 scenarios, stopped at the 4th, e.g. by Ctrl+C), in
# outputs/2026-11-07/12-00-00
uv run scenario scenario='intersection_passing/*'

# Resume it in its own directory, at its first case without a result (the
# 4th), so that scenario-gate judges the five cases as one batch
uv run scenario scenario='intersection_passing/*' \
  --resume-into outputs/2026-11-07/12-00-00
scenario-gate outputs/2026-11-07/12-00-00

# Or resume from the 4th scenario in a new directory
uv run scenario scenario='intersection_passing/*' --resume-from 4
```

Resumed in a new directory, the batch cannot be gated as a whole: the
original directory still lists the 4th and 5th cases as pending, and
`scenario-gate` refuses it (exit 2); `--allow-unrecorded` would judge the
4th case twice if it was killed after writing its gate record. Resume into
the original directory (`--resume-into`) to gate it, with the same scenarios
and overrides: the summary is rewritten from the cases it keeps and the ones
it runs, and the outputs the cases it runs again left there are replaced
([Resume from a Specific Scenario](#resume-from-a-specific-scenario)).

---

## Troubleshooting

### "Connection refused" or timeout when connecting to CARLA

**Cause**: CARLA server is not running, or host/port is incorrect.

**Solution**:
- Verify the CARLA server is started and accessible
- Check `server.host` and `server.port` overrides match the server
- Increase `--timeout` for `detect-no-3d-model`

### "batch scenarios must share the same map"

**Cause**: Glob pattern matched scenarios configured for different maps --
another `map.name`, or the same name with another `map.source`,
`map.directory`, `map.lanelet2_path`, `map.xodr_path`, `map.projector_type` or
`map.overwrite_xodr`. The message names the key that differs and the cases
setting each value.

**Solution**:
- Use `map=<name>` override to force all scenarios to use the same map, or set
  the differing key on the command line (e.g. `map.lanelet2_path=...`)
- Or narrow the glob pattern to match scenarios for one map only

### "batch scenarios must share one CARLA server" (or "the same backends settings", or "be measured against one ODD")

**Cause**: The batch's cases set a `server` key (`server.host` and
`server.port` included), a `backends` key or `odd` differently -- a scenario's config,
or a `ros2=` or `server=` group one case composes, sets it. The batch starts
one server and its backends, and measures every case against one ODD, from
its first case's config, so a later case's would be ignored (#3572, #3573,
#3575). The message names the key that differs and the cases setting each
value.

**Solution**:
- Set the key on the command line, for every case (e.g.
  `server.max_tick_rate_hz=20`, `odd=my_package.odds:urban_odd`)
- Or run the cases that need other settings as a batch of their own

### Ego vehicle falls through the ground

**Cause**: The spawn lanelet has no corresponding 3D ground geometry in CARLA.

**Solution**:
- Run `detect-no-3d-model` to identify problematic lanelets
- Add them to `no_3d_model_lanelet_ids` in the map config
- Increase `entity.ground_projection_ray_distance_lower` for deeper ray casting
  (and pass the same `--ray-lower` to `detect-no-3d-model`)
- Increase `entity.spawn_retry_max_count` for more spawn attempts

### Scenario times out unexpectedly

**Cause**: `scenario.timeout_seconds` is too short, or the ego vehicle is stuck.

**Solution**:
- Increase `scenario.timeout_seconds`
- Check `ego.initial_speed_kmh` — a value of `0.0` requires autopilot to start moving
- Enable verbose logging and check condition statuses in the result JSON

### "Unknown scenario name" error

**Cause**: The `scenario.name` field in the YAML does not match any registered scenario class.

**Solution**:
- Supported scenario names: `adversity`, `cut_in`, `intersection_passing`, `lane_change`, `pedestrian_dart_out`, `temporary_stop`, `traffic_light_compliance`
- Check the `name` field in your scenario YAML config

---

## Next Steps

- [API Reference](api.md) — Detailed API documentation for programmatic usage
- [Development Guide](development.md) — Contributing and development setup
