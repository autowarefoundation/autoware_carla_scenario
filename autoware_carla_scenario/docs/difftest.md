# Difftests of Scenario Packages

`scenario-difftest` runs the same cases with two versions of a scenario
package on [mini-carla](mini_carla.md) and compares their runs case by case.
It answers "what does this change to the package change in its runs?" in
seconds, without a GPU or a CARLA installation, before a change is run in
CARLA.

mini-carla is deterministic: a case run twice logs the same ticks, to the
millimetre. So when the two sides differ, the packages do.

```bash
# The working tree against the branch it will merge into
scenario-difftest .@origin/main . 'scenario=[n]cap_ccrs' map=euro_ncap_track \
  '++sweep.case_tags_filter=[standard]' ++sweep.route.max_matches=1

# Two seeds of a built-in-style scenario, the report as Markdown and JSON too
scenario-difftest ../pkg@v1.4 ../pkg@v1.5 scenario=reach_goal/default \
  map=nishishinjuku ego.vehicle_type=vehicle.lincoln.mkz 'seed=1,2' \
  --markdown difftest.md --json difftest.json
```

```text
2 case(s): 0 alike, 2 differ (0 only in base, 0 only in candidate); passed: base 2/2, candidate 2/2
! reach_goal/default [pass -> pass]  (reach_goal/default|seed=1)
    timing: pass[0](ego_on_lanelet_460_sticky AND ego_on_lanelet_265_sticky) first held at 11.90s -> 11.45s
    elapsed: took 11.90s -> 11.45s
    trajectory: Ego: apart from t=0.05s, up to 4.544 m and 1.755 m/s
    trajectory: Ego: 239 -> 230 ticks (9 only in base, 0 only in candidate)
...
```

## The sides

`BASE` and `CANDIDATE` are each one of:

| Given | Is |
|---|---|
| `DIR` with a `pyproject.toml` | a scenario package's working tree, as it is |
| `DIR@REV` | the package in `DIR` at git revision `REV` (a branch, a tag, a commit) of the repository holding it; `DIR` may be a subdirectory of it. Read with `git archive`: the repository is not touched (no checkout, no worktree). A symbolic link in it to an absolute path or out of the export directory (which stands for the repository's root), and a hard link (`git archive` writes none), are skipped and named in `{workdir}/{side}.log`. No link out of the export directory is left in it, so neither unpacking nor installing it writes through one; a package that needs such a link fails to install. A link to a part of the repository that is not exported stays, dangling. One that leaves only through other links may be refused instead, with exit 2, on a Python whose `data` filter refuses it. So is a link that cannot be resolved (a name too long), where Python has `os.path.ALLOW_MISSING` (#3939) |
| any other `DIR` | runs already made (a batch's, a `--multirun`'s or a single run's directory), compared as they are |

A package side is installed **without its dependencies** into a directory of
its own (`uv pip install --no-deps --target`, else pip) that its run puts
first on `PYTHONPATH`. It shadows any other copy of the package (one installed
editable in the environment too, or the working tree of a package run from
its own root: the run keeps `--cwd` off `sys.path`), and everything else --
the framework above all -- is what the environment `scenario-difftest` runs in
has. So the two sides differ only by the package. A dependency a side has that
the environment lacks fails its run: install it in the environment.

## The run

Each package side runs the `scenario` command with `--multirun`, the overrides
given after the sides -- the same for both -- and `server.backend=mini_carla`
([Selecting it](mini_carla.md#selecting-it)). The overrides name the cases: a
`scenario=` (a glob runs as a batch) and whatever sweeps or fixes them
(`'seed=range(0,8)'`, `++sweep....`, `map=...`). A side's runs are written to
`{workdir}/{side}/runs`, its install and run logged to `{workdir}/{side}.log`;
`--workdir` defaults to a new temporary directory, kept for a look at the runs.
The runs
start in `--cwd` (the current directory by default), where relative paths in
the configs resolve; a `--cwd` that is not a directory is refused, with exit
2, before anything is installed. So is a side under `{workdir}/{side}` of a
package side (an earlier difftest's runs, kept with the same `--workdir`),
which that side's run would replace before the runs are read, and a
`--workdir` (or, without one, a temporary directory) whose path holds a `${`:
Hydra reads it as an interpolation in the runs' output directory, whatever
the quoting.

The sides run one after the other, each on its own mini-carla. What mini-carla
does not do ([What it does not do](mini_carla.md#what-it-does-not-do)) a
difftest cannot either: a scenario that needs sensors runs in CARLA.

## Pairing the cases

The cases of the two sides pair up by what they ran: the scenario and
the case's own overrides -- a batch case's (its route match, its parameters),
a multirun job's beyond those every job shares -- not by position: a route
case's place among the matches (`scenario.route.index`) and their number
(`scenario.route.case_count`) are left out, as the ODD sampler's `odd_case`
is, and the match itself (`lanelet_ids`, `start_s`, ...) names it. A case
keeps its pair when a sweep's order or size changes, and a case one side
ran and the other did not is a difference of its own (`missing`). Cases of one
side that ran the same (a sweep that names no case by its overrides) are
paired in order (`#1`, `#2`, ...).

What every job of a multirun shares is left out of its keys, scenario by
scenario, only while no case of the same scenario on the other side names
that override's key among its own overrides -- a multirun job's beyond those
every job shares, or a batch entry's, an override every entry shares
included. A side that narrowed a sweep to one value (`seed=0` where the other
ran `seed=0,1`) keeps that value in the keys of that scenario's cases, so they
pair with the other side's cases of that value, and the other values' cases
are `missing`; a value the other side never ran (`seed=5`) pairs with none of
its cases. Another scenario's overrides put nothing back: a scenario the
other side ran without the override keeps its pair. `seed=0`, `+seed=0` and
`++seed=0` are the same override. An override no case of the scenario names
on either side stays out of both sides' keys, whatever its values: two sides
that ran `seed=0` and `seed=1` pair case by case, and are compared on what
their runs did (#3749). A single run's own overrides count as a sweep of one
value each: it pairs with the other side's case of its value, and a value the
other side never ran pairs with none of its cases (#4478).

## What is compared

| Kind | Difference |
|---|---|
| `missing` | the case ran on one side only |
| `outcome` | its verdict: `pass`, `fail`, `invalid` (an invalid condition held, so the run did not test its scenario: its result or batch entry says `"verdict": "invalid"` or has an `invalid`, [Why a run was invalid](usage.md#why-a-run-was-invalid); a result of a version before invalid conditions is a `pass` or a `fail`), `error` (raised; in a multirun, a job given up: its `case_errored.json`, unless it says the job did not finish and the job's result is no older; before `invalid`) or `none` (no result) |
| `condition` | a condition's verdict (`_result.json`'s `condition_statuses`) |
| `timing` | when a condition first held (the [trajectory log](trajectory_log.md)'s `condition` lines), by more than `--time-tolerance-s`, or on one side only |
| `elapsed` | the scenario time the run took, by more than `--time-tolerance-s` |
| `actor` | an actor only one side's log has, or another blueprint for it |
| `trajectory` | an actor's position (by more than `--position-tolerance-m`) or speed (`--speed-tolerance-mps`) on a tick both logs have: the first tick past the tolerance, and the largest gaps; and the ticks only one log has |
| `collision` | the collisions a pair of actors began, and when |
| `metric` | a metric's value (the log's `metric` lines) on a tick, by more than `--metric-tolerance` |
| `log` | a trajectory log on one side only, or one that cannot be read; or two logs on different ticks (below) |

Actors are named by their role (`ego`, `npc1`), else their blueprint; ticks
pair by their step on the log's clock: `round(t / dt)`, `dt` the `world`
record's `fixed_delta_seconds` (a run's `server.fixed_delta_seconds`), 0.05 s
(20 Hz) when the record has none, as the recorder leaves the default out.
Times are reported on that clock too (`apart from t=...`, `N -> M ticks`).
Two logs of a case on different ticks pair no tick with its own: that is a
`log` difference (`ticks of 0.05s (20 Hz) -> 0.01s (100 Hz)`), and their
trajectories, timing, collisions and metrics are not compared. It fails the
exit code as any other difference does (1, not 2: the logs were read, and the
runs differ), and is reported but passes with `--fail-on outcome`, as a log
that cannot be read is (#4136). The log rounds to 3 decimals, so the
default tolerances -- 0.5 mm, 0.5 mm/s, half the logs' tick (0.025 s at
20 Hz; for `elapsed` on two different ticks, half the coarser), 1e-6 --
report every change of a position, or of a speed, in the log: half the log's resolution,
not the resolution itself, as a 1 mm step can come out a hair under 1 mm in
floating point (100.124 - 100.123 is 0.000999999999990564, #3357). Speed is
compared as a magnitude, so a change in one velocity component moves it by
less (or not at all); yaw is not compared. Loosen the tolerances to see only
the larger changes; `inf` ignores that kind of change. A tolerance must be a
number >= 0 and `--timeout` one > 0: anything else (NaN, a negative number)
is refused with exit 2 (#3222).
The JSON report writes an `inf` tolerance as `null`, and so the time
tolerance when it was not given and the cases' logs have different ticks
(each case was compared with half its own).

## Exit codes and reports

| Code | When |
|---|---|
| 0 | every case ran alike |
| 1 | a case differs; with `--fail-on outcome`, only a `missing`, `outcome` or `condition` difference counts (trajectories, timing and metrics are reported, and do not fail) |
| 2 | an option is invalid (a NaN or negative tolerance, a `--timeout` not > 0, a `--workdir` that cannot be made or whose path holds a `${`, a `--cwd` that is not a directory, a side under a package side's `{workdir}/{side}`, `--json` and `--markdown` naming the same file, which writes neither), a side cannot be prepared or run, holds no runs, no `scenario=` was given for a package side, or a report cannot be written |
| 130 | Ctrl-C |

The first line counts the cases and, for each side, how many passed of those
it ran: `passed: base 2/3, candidate 1/3`. Only a batch's pending cases (an
interrupted batch's, or a SLURM or `launcher.jobs` batch's not finished yet)
are left out of those run; a job or a run that left no result (it crashed, or
was killed) ran, and is counted. An `invalid` case ran but
neither passed nor failed, so it is in the count of those run, and the side's
`invalid` cases follow it when there is one (`base 1/3 (1 invalid)`). A side
none of whose cases passed or failed -- each raised, left no result, or was
invalid -- tested nothing, and the command warns of it on stderr (`no case
of base reached a verdict`), even when the two sides compare alike.

The cases that differ are printed (`--show-same` lists the others too).
`--markdown` writes a summary and a table of the differing cases, for a pull
request's comment or a CI job's summary; `--json` writes every case with its
differences (`kind`, `subject`, `base`, `candidate`, `detail`), the counts, the
tolerances and the exit code.

## In CI

```yaml
- run: >
    uv run scenario-difftest .@origin/${{ github.base_ref }} . 'scenario=[n]cap_*'
    map=euro_ncap_track --markdown difftest.md --fail-on outcome
- run: cat difftest.md >> "$GITHUB_STEP_SUMMARY"
  if: always()
```

Fetch the base branch first (`actions/checkout` with `fetch-depth: 0`, or
`git fetch origin <base>`), so that `@origin/<base>` resolves.
