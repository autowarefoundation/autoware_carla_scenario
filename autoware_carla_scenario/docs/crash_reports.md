# Crash Reports

When a run raises or the process crashes, `scenario` writes a **crash
report**: everything it takes to see what went wrong and to run the same case
again. It is built on the [Sentry SDK](https://github.com/getsentry/sentry-python)
(`sentry-sdk`, MIT-licensed), which captures the error as a Sentry event. The
SDK is used as a library only: reports are written to files, and nothing leaves
the machine unless you set `SCENARIO_CRASH_REPORT_DSN` (see
[Sending reports](#sending-reports)).

## Where reports go

Each report is a directory under `crash_reports/` in the run's output
directory:

```text
outputs/2026-11-22/10-15-00/crash_reports/20261122T011500Z-RuntimeError-1a2b3c4d/
├── event.json      # the Sentry event: exception, every frame and its local variables,
│                   # breadcrumbs (the recent log records), installed packages
├── traceback.txt   # the traceback, chained exceptions included
├── log.txt         # the last log records of the process (5000 by default)
├── context.json    # command line, overrides, output directory, versions, environment,
│                   # the environment pin, the map's commit
├── config.yaml     # the case's composed config (none outside a case)
└── repro.sh        # the command that runs the same case again
```

| Run | Reports go to |
|---|---|
| A single run, or a `--multirun` case | `crash_reports/` in that run's or case's directory |
| A batch (a scenario glob) | `crash_reports/` in the batch's directory |
| A SLURM task (`launcher=slurm`) | `crash_reports/` in the batch's directory, from every task |
| A Flyte task (`launcher=flyte`, `scenario-flyte run-task`) | `crash_reports/` in the batch's directory, from every task, as a SLURM task |
| Anything before that (composing the config, ...) | `$SCENARIO_CRASH_REPORT_DIR`, else `outputs/crash_reports/` |

`repro.sh` changes to the directory the run started in (the script is
UTF-8, and a path the locale could not decode keeps its original bytes), exports the
environment variables that affect a run (`CARLA*`, `SCENARIO*`, `ROS_*`, ...;
anything whose name looks like a secret is left out), and runs `scenario` with
the case's own overrides, as its `.hydra/overrides.yaml` records them (an
escaped `\${` stays escaped). Run again, the case writes to an output directory of
its own. A SLURM case's runs locally, without the batch's `launcher=` and
`launcher.*` overrides, and with `launcher=local` when the case's config
selects SLURM (a launcher its scenario's config sets, which a single run
refuses); a report of a SLURM task that failed outside any case
runs the task's worker again, and one of a Flyte task, from the batch's
working directory, `python -m autoware_carla_scenario.flyte.cli run-task
<absolute batch directory> <task> --submission <k>`. A report written outside any case (a batch's,
before its cases are known) runs the command line again, without its
`hydra.run.dir=` and `hydra.sweep.dir=`: the batch's directory is no longer
empty, and a batch refuses one that is not, so the rerun writes to a new one.
Extra arguments are passed through:

```bash
sh outputs/.../crash_reports/20261122T011500Z-RuntimeError-1a2b3c4d/repro.sh
```

The environment `repro.sh` exports is the one `scenario` started with, read
before the framework sets any variable of its own. It never exports the
variables the framework sets for a run's processes
(`AUTOWARE_CARLA_SCENARIO_SWEEPER_OWNS_RETRIES`,
`AUTOWARE_CARLA_SCENARIO_HEAVY_METRICS_DECIDED`), nor `SLURM_*`; in a SLURM
task it also leaves out `AUTOWARE_CARLA_SCENARIO_TYPECHECK` (the worker turns
the static check off, the submitting process having run it) and
`CUDA_VISIBLE_DEVICES` (the GPUs SLURM gave the task). `context.json` keeps
them all.

### The map's commit

When the map was read from `map.source`, `context.json` names the commit it
resolved to (`"map": {"source": ..., "commit": ..., "pinned": ...}`). A
branch or a tag moves, so a case's `repro.sh` reads the map at that commit: it
runs with `map.source='<source>@<commit>'` in place of the case's own
`map.source=`, and says so in a comment. Leave that override out to read the
ref's current tip instead. A report written outside any case names the commit
in a comment only. A source that names a commit already is run as it is.

### The environment pin

A run that raised writes no `{ScenarioName}_requirements.lock` nor
`_environment.json` (they are written with a verdict; see
[Usage](usage.md)), so `context.json` names the
environment in brief under `environment_pin`: the lock's id, and the
framework's and the scenario's package with their version, how they were
installed, and the commit and uncommitted changes (`dirty`; `null` when git
could not tell) of a checkout.
It is `null` when the environment cannot be read; the report is written all
the same.

### Credentials

A URL may carry credentials, a map source's most often
(`map.source=https://oauth2:TOKEN@host/o/r`). Everything a report writes
shows them redacted, as the rest of the framework does
(`https://oauth2:***@host/o/r`; see [Maps](maps.md)): `context.json`,
`config.yaml`, `log.txt`, `traceback.txt`, every string of `event.json` (the
local variables, the command line, the breadcrumbs) and `repro.sh` too. Only
the userinfo of a URL is redacted, not a token in its query. A password
holding a raw `/`, `?`, `#` or `://` (`https://u:p/q@host/o/r`) is redacted
up to its `@`, unless it starts with a digit, which reads as a port. So a
`host:` followed by anything but a digit, and an `@` later in the URL, is
redacted too (`https://host:x/a@b` reads `https://host:***@b`); a template
(`${oc.env:VAR,host}`, `host:${PORT}`) is not. A token given
as the user name (`https://TOKEN@host/o/r`) is redacted even with letters
glued before the scheme, as a `repr()` glues the `t` of a tab
(`'clone\thttps://***@host/o/r'`). The userinfo of a URL glued to the one
before it (`https://h,https://TOKEN@g/o/r`) is redacted too. A `repro.sh`
that holds a redacted URL does not run as it is: a comment at its top says so.
Put the credentials back (`***`) before running it, or pass the source again
as an extra argument, which comes after the script's own and wins:

```bash
sh .../repro.sh "map.source='https://oauth2:$TOKEN@host/o/r@<commit>'"
```

!!! warning "A report on disk holds what the run did"
    Apart from the credentials of URLs, and the environment variables whose
    name looks like a secret (left out), nothing in the files is filtered: a
    password in an override, a local variable, a log line or the config is
    there as it was. Read a report before you hand it to someone. What is
    [sent](#sending-reports) holds none of these.

## What is reported

- A run that raised: a single run, or a `--multirun` case that Hydra's basic
  sweeper goes on from.
- Every failed attempt the scenario queue retries
  (`server.cooldown_max_retries`). A batch goes on from a case that raised and
  keeps only one line of it in its result; the report keeps the rest.
- A SLURM task that raised, every failed attempt of its cases, and anything
  else its worker raises. The task's status names the report of a task that
  failed (`crash_report`; see [Running a Batch on SLURM](slurm.md)).
- The same of a Flyte task (`scenario-flyte run-task`), which runs the SLURM
  launcher's worker (see [Running a Batch on Flyte](flyte.md)).
- Anything else `scenario` raises before it exits.

An exception is reported once: the queue's "failed after N attempts" error,
raised from the last attempt's, does not produce a second report.

A refusal of the configuration (a bad value, a scenario the
[static check](typecheck.md) refuses, a missing extra) is for you to fix, not a
crash, so it is not reported.

## Native crashes

A `SIGSEGV` in the CARLA client or an abort ends the process before Python can
write anything. So once the run's output directory is known, `scenario`
prepares a report there in advance, `crash_reports/native-<time>-<host>-<pid>/`
(the host because the tasks of a SLURM batch share its directory), with
`context.json`, `config.yaml` and `repro.sh`. If the process dies of a fatal
signal, Python's `faulthandler` writes the stack of every thread to that
directory's `faulthandler.log`.

When the run ends normally, the directory is removed, and `crash_reports/`
with it when preparing the report made it and nothing else is in it: a
directory that was there before, such as one `SCENARIO_CRASH_REPORT_DIR`
names or another task of a batch made, is never removed. If one is left with an
empty `faulthandler.log`, the process was killed without a chance to write
anything (`SIGKILL`, the OOM killer). Hydra's own log of the run, in the run's
output directory, has the log records that came before.

If the report cannot be prepared (a full disk, too many open files), a warning
is logged, what was made of it is removed the same way, and the run goes on
without one: `faulthandler` still writes the stack to stderr. If its files
cannot be rewritten when a case of a batch starts or ends, a warning is logged
and the case goes on: an error the case raises is still the one raised.

## Sending reports

Reports are sent only when `SCENARIO_CRASH_REPORT_DSN` is set to a project's
DSN. An outline of each report ([below](#what-is-sent)) is then also sent there. The
Sentry SDK's own `SENTRY_DSN` and `SENTRY_SPOTLIGHT` are ignored, so a shell
that sets them for another project sends nothing from `scenario`. `SENTRY_ENVIRONMENT` and `SENTRY_RELEASE` apply
as usual. The release defaults to `autoware-carla-scenario@<version>`.

Any server that speaks Sentry's protocol accepts the reports. The recommended
one is [GlitchTip](https://glitchtip.com/), an open-source (MIT) error tracker
you host yourself, which takes events from the Sentry SDK unchanged:

1. Run GlitchTip (its [installation guide](https://glitchtip.com/documentation/install/)
   covers Docker Compose and Helm).
2. Create an organization and a project in it, and copy the project's DSN.
3. Export it where `scenario` runs:

    ```bash
    export SCENARIO_CRASH_REPORT_DSN="https://<key>@glitchtip.example.org/<project-id>"
    ```

The client side is open source either way. Only the server you send to
changes: sentry.io is a hosted service, and Sentry's own self-hosted server is
under the Functional Source License, which is not an open-source license.

### What is sent

A report is not filtered to be sent, since no filter finds every secret in a
log or a message. An event of its own is built from this fixed list, and
nothing else is sent:

- of each exception, chained ones included: its type, and of each frame of its
  stack the file, function, module and line number;
- the key of each override, without its value (`db.password` of
  `db.password=...`), as Hydra's parser reads it; `[unparsed]` for one it
  cannot parse;
- the versions of the framework, Python and the operating system, and the
  [environment pin](#the-environment-pin): the lock's id, and each package's
  name, version, kind of install, commit and `dirty`;
- the installed packages and their versions, unless
  `SCENARIO_CRASH_REPORT_SEND_ITEMS=none`;
- the event's id, time, level, platform, release and environment
  (`SENTRY_RELEASE`, `SENTRY_ENVIRONMENT`), and the SDK's name and version.

So the server never gets the log, local variables, `config.yaml`, the
traceback's text, an exception's message, the command line, an override's
value, `repro.sh` or any other file. To see those, find the report on the
machine that ran the case: its directory's name ends with the first eight
characters of the event's id.

Last, what is about to be sent is searched for tokens and keys of a known
format (GitHub, GitLab, AWS, Slack, a private key, a JWT, a password in a URL,
...) with the detectors of
[detect-secrets](https://github.com/Yelp/detect-secrets). A report one is
found in, or that cannot be searched, is not sent at all: a warning names the
kind of secret and the field, never the secret, and the report stays on disk.
The search runs on the machine and asks no service about what it finds. A
secret of no known format is not found, such as one written as the *name* of
an override, a file or a function.

## Settings

| Variable | Effect |
|---|---|
| `SCENARIO_CRASH_REPORT=0` | Turns crash reports off (`false`, `no` and `off` also work) |
| `SCENARIO_CRASH_REPORT_DIR` | Where reports go before a run's directory is known; native-crash reports are also prepared there from the start |
| `SCENARIO_CRASH_REPORT_DSN` | Also send an [outline](#what-is-sent) of each report to this project (a Sentry DSN, such as GlitchTip's); nothing is sent without it |
| `SCENARIO_CRASH_REPORT_ITEMS` | What a report holds ([items](#choosing-what-a-report-holds)); default `all` |
| `SCENARIO_CRASH_REPORT_SEND_ITEMS` | `none`: do not send the installed packages with a DSN; the other items are never sent, and a warning says so of one named here. Default: `packages`, when reports hold them |
| `SCENARIO_CRASH_REPORT_MAX_FILE_SIZE` | The largest `log.txt`, `traceback.txt` and `config.yaml` of a report (`1MiB`, `512KB`, `1048576`; `0` for no limit, a size under a byte is refused); default `1MiB` |
| `SCENARIO_CRASH_REPORT_MAX_REPORTS` | How many reports one process writes at most (`0` for no limit); default `20` |
| `SCENARIO_CRASH_REPORT_LOG_LINES` | How many log records `log.txt` keeps; default `5000` |

A value that cannot be read is reported as a warning, and its default is
used. A crash report never stops a run. A size or count larger than
`sys.maxsize` (9223372036854775807 on a 64-bit Python, whatever the unit)
cannot be read either: it is refused with a warning and its default kept.
A warning shows at most the first 40 characters of the value.

## Choosing what a report holds

Every report holds the exception with its stack, `traceback.txt` and
`context.json` (the command line, overrides, versions). Beyond those,
`SCENARIO_CRASH_REPORT_ITEMS` chooses among these items:

| Item | What it adds |
|---|---|
| `locals` | the local variables of every frame, in `event.json` |
| `log` | `log.txt`, and the log records as the event's breadcrumbs |
| `config` | `config.yaml`, the run's composed config |
| `environment` | the environment variables that affect a run, in `context.json` and as `export` lines in `repro.sh` |
| `packages` | the installed packages and their versions, in `event.json` |
| `repro` | `repro.sh` |

The value is a comma-separated list of items, `all`, `none`, or `all` with
some items removed by a leading `-` (a list that starts with a removal, such
as `-locals`, starts from `all`):

```bash
export SCENARIO_CRASH_REPORT_ITEMS=all,-locals  # everything but local variables
```

These choose what is written. Of them only `packages` is ever
[sent](#what-is-sent).

## Size limits

The defaults keep a report useful while bounding what a failing batch can
write:

- **`MAX_FILE_SIZE` (1 MiB):** applies to `log.txt`, `traceback.txt` and
  `config.yaml`. A longer file is cut to the limit, with a line saying how many
  bytes were dropped (the room that line takes included); under a limit too
  small to hold that line, the file is cut without it. `log.txt` and `traceback.txt` keep their end, where the error is;
  `config.yaml` keeps its start. At the default length, `log.txt` fits in this
  limit, and a config is a few kilobytes. `context.json` and `repro.sh` are
  small and never cut: cut, they would be neither JSON nor a script. The
  Sentry SDK bounds `event.json` itself: it shortens long values and caps how
  much of each frame it keeps.
- **`MAX_REPORTS` (20):** applies to each process. A batch whose every case
  fails on every attempt would otherwise write a report per attempt. After the
  limit, one warning says so, and nothing more is written or sent. The limit
  counts every report the process writes, so in a batch the first failures use
  it up. Native-crash reports are not counted.
- **`LOG_LINES` (5000):** applies to `log.txt`, which keeps the records at
  `INFO` and above. 5000 records is a few minutes of a run's log, including
  the start of the case.
