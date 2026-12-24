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
(`map.source=https://oauth2:TOKEN@host/o/r`). Everything a report writes or
sends shows them redacted, as the rest of the framework does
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
DSN. Each report is then also sent there, with its files as attachments. The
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

!!! warning
    The event includes local variables and the run's config. Only set a DSN
    for a project you trust with them.

## Settings

| Variable | Effect |
|---|---|
| `SCENARIO_CRASH_REPORT=0` | Turns crash reports off (`false`, `no` and `off` also work) |
| `SCENARIO_CRASH_REPORT_DIR` | Where reports go before a run's directory is known; native-crash reports are also prepared there from the start |
| `SCENARIO_CRASH_REPORT_DSN` | Also send each report to this project (a Sentry DSN, such as GlitchTip's); nothing is sent without it |
| `SCENARIO_CRASH_REPORT_ITEMS` | What a report holds ([items](#choosing-what-a-report-holds)); default `all` |
| `SCENARIO_CRASH_REPORT_SEND_ITEMS` | What of a report is sent with a DSN; default: what it holds |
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
| `locals` | the local variables of every frame, in `event.json`; one whose name looks like a secret shows as `[Filtered]` (see below), as does such a key of a dict nested in a local, and such a field of a breadcrumb's data |
| `log` | `log.txt`, and the log records as the event's breadcrumbs |
| `config` | `config.yaml`, the run's composed config |
| `environment` | the environment variables that affect a run, in `context.json` and as `export` lines in `repro.sh` |
| `packages` | the installed packages and their versions, in `event.json` |
| `repro` | `repro.sh` |

The value is a comma-separated list of items, `all`, `none`, or `all` with
some items removed by a leading `-` (a list that starts with a removal, such
as `-locals`, starts from `all`):

```bash
export SCENARIO_CRASH_REPORT_ITEMS=all,-locals          # everything but local variables
export SCENARIO_CRASH_REPORT_SEND_ITEMS=log,config,repro  # write all, send less
```

A name looks like a secret when, lowercased, it contains `token`,
`password`, `passwd`, `secret` or `credential` anywhere (`github_token`,
`db_password`, `client_secret`), or is exactly one of a fixed list that
includes `api_key`, `apikey`, `access_key`, `private_key`, `auth`,
`authorization`, `session`, `sessionid`, `cookie` and `csrf`. Containing is
the safe choice: `tokens`, `token_count`, `max_tokens`, `secretary` and
`password_file` are filtered too. `auth` counts only as the whole name, so
`author` is kept. `key` and `sid` are not filtered at all, as in the Sentry
SDK's own list: a local or a field named `key`, `lane_key` or `sid` is sent
as it is (a scenario control's `key` names a config key, and its diagnostics
would be lost), so name a secret `api_key`, `access_key` or `*_token`. Each
name of the fixed list counts written with `-` as with `_`: `api-key`, `X-Api-Key` and
`--api-key` are filtered as `api_key` is.

The rule applies to:

- the keys of dicts nested in a local, or in a list of them, a few levels
  deep;
- the text the Sentry SDK writes in place of a value it does not walk (a
  dict nested deeper than five levels, a dataclass, a pydantic model, an
  `argparse.Namespace`): in that `repr()`, the value of `'password': ...` or
  `"password": ...`, of `token=...`, and of a pair `('password', ...)` (an
  `OrderedDict`'s `repr()` before Python 3.12, a list of headers such as
  `[('Authorization', 'Bearer ...')]`) becomes `[Filtered]`, the rest of
  the text kept -- a `bytes` or prefixed string value (`b'...'`, `rb"..."`)
  whole. A quoted name may hold any characters but a line break, as a dict
  key may (a `\` escapes the character after it, and a quote right after a
  `\` opens no name), and is checked as one is: `'db password'`,
  `'aws:secret'` and `'2fa_token'` are filtered (#4073);
- every string value of a local (and of the request, the extra data, the
  user, the contexts and the breadcrumbs' and spans' data), or in a list of
  them, scrubbed as the log below is: its `repr()` pairs, and on each line a
  secret-named `name=value` to the next ` name=` or the line's end, and a
  secret-named `name: value` to the line's end. Since #4073, also a secret
  `name = value`, with blanks before a `=` that is no `==` (to the next
  ` name=` or the line's end), a `name:"value"`, with a quote right after
  the colon, and a `name: ` of up to three words before the colon of which
  one plain word (letters and digits, not an identifier with `_`) holds
  `token`, `password`, `passwd`, `secret` or `credential` (`Secret Key: ...`,
  `AWS Secret Access Key: ...`; not `test_tokenizer - AssertionError: ...`).
  These, and the `repr()` names and pairs of #4073 above, are filtered
  last, on the scrubbed text: only on their line, never into a URL, and
  never so that anything the rest of the scrub filters is sent (a secret
  value over several lines is followed only from a name read before #4073).
  An unquoted override such as
  `db.password=correct horse battery` becomes `db.password=[Filtered]`, not
  `[Filtered] horse battery`, and `password: hunter2` becomes
  `password: [Filtered]`. The SDK sends every local as its `repr()`
  (`'...'`, `b'...'`, `bytearray(b'...')`, cut short with `...` when long):
  that is read back to the text it holds (never run; only an exact `repr()`
  of up to 100,000 characters, anything else scrubbed as it is), so its escaped line
  breaks are lines and its quotes are no override's, scrubbed, and written as
  its `repr()` again. The filter errs on the side of filtering: in
  `WHERE password='abc' AND id=3` the ` AND` goes too, and a `repr()` pair
  loses the `,` or `)` after its value;
- the event's contexts (the run's overrides, such as `db.password=...`) and
  its `sys.argv`, each argument whole as `context.json` below: an unquoted
  `db.password=correct horse battery`, which Hydra takes, is no longer sent
  as `[Filtered] horse battery` (#2937);
- the sent `context.json` and `repro.sh`: an argument or override whose key,
  or a dotted part of it, looks like a secret (`db.password=...`,
  `+api_token=...`, `--token=...`) has its value sent as `[Filtered]`, and
  the sent `repro.sh`, written again from that, says to put the values back;
  in an argument whose value is a whole command line (`shlex.join`, a
  list's `repr()`, JSON or YAML), a secret-named value that a quote opens
  before its name is filtered to that quote's closing quote: the rest of the
  quoted text is dropped, which can include other arguments inside the same
  quotes (`CMD="--token=abc --map 'Town 01'" y=2` is sent as
  `CMD="--token=[Filtered]" y=2`), while the `context.json` and `repro.sh`
  written to disk keep them (#4031); a `\` inside `shlex.join`'s quotes
  (`'--password=c\'"'"'SECRET'`) is part of the value, as the shell reads
  it, so such a value is filtered to its closing quote too (#4035); and a
  secret-named `name: ` inside an argument has its value filtered too: to
  the closing quote of the argument when a quote comes just before the name
  (to the line's end when none closes it there), or else, as a `name=`
  value, to the next ` name=` on the line or its end:
  `+x='++api_token: a''b'` is sent as `+x='++api_token: [Filtered]'`
  (#4037);
- in a dict- or list-valued override, a key that looks like a secret
  (any key Hydra takes, checked a part at a time: `{password:...}`,
  `{db.auth:...}`, `{aws/secret_key:...}`) has its value filtered to the end
  of the argument in `context.json`, `repro.sh` and the event's `sys.argv`,
  and to the end of the line in the log and the event's other strings:
  `+db={user:root,password:hunter2,port:5432}` is sent as
  `+db={user:root,password:[Filtered]` (#3102). A value quoted over several
  lines, such as a PEM key, runs on to its closing quote, as below;
- the breadcrumbs' messages, the message of a captured log record, the
  event's exception messages, and the sent `log.txt` and `traceback.txt`
  (an exception's message can quote an override; a traceback line naming an
  exception class like a secret, `TokenError: ...`, is cut there too): a
  `name=value` (whose value runs to the next ` name=` on
  the line, or its end; quoted, as `shlex.join` or a list's `repr()` writes
  an override with a space, to the closing quote -- a secret that itself
  holds ` word=` is cut there), a `repr()` pair
  as above, or a `name: value` (whose value runs to the end of the line)
  named like a secret, such as a logged `db.password=...` of a sweep case.
  A secret name followed by `==` is one too, whose value starts with `=`:
  `db.password==abc` is sent as `db.password=[Filtered]` (#4013); `x==1`,
  named like no secret, is a comparison and is kept. Such a comparison does
  not end a secret value, quoted or not, which may hold one: after the
  scrub, the value is filtered on over it to the next ` name=` or the
  line's end (never into a URL), so `x=1 db.password=a b==c next=2` is sent as
  `x=1 db.password=[Filtered] next=2`, and a comparison logged after a
  secret value (`token=abc assert a==b`) is filtered with it (#4028). A
  secret-named ` token==` still ends it, filtered itself. A secret value
  whose name a `'` comes before and that the scrub ended at a YAML doubled `''` (a YAML
  list of overrides writes `a'b` as `'a''b'`) is filtered on, after the
  scrub, to the `'` that closes it on its line when a `,`, a closing bracket
  or the line's end follows that `'`, so
  `[scenario, '++api_token=a''bSECRET', x=1]` is sent as
  `[scenario, '++api_token=[Filtered]', x=1]` (#4035); a `"` and a doubled
  `""` likewise, so `[scenario, "++api_token=a""bSECRET", x=1]` is sent as
  `[scenario, "++api_token=[Filtered]", x=1]` (#4037).
  A quoted secret `name=` that starts inside an unquoted secret's value,
  which the scrub ends at a ` name=` inside those quotes, is filtered on,
  after the scrub, to its closing quote (read as below) or its line's end
  (never into a URL), so `token=abc 'db.password=foo bar=baz' x=1` is sent
  as `token=[Filtered]' x=1`; and a captured log record's message is
  filtered as far as the log's own scrub filters it, so
  `password=a auth: d x=1` is sent as `password=[Filtered]` there too
  (#4033).
  The closing quote of a quoted value (#4012):

    - is not one escaped with a `\` (`\'` in a list's `repr()`, `\"` in
      JSON), nor a shell's `'"'"'`: those are the value's -- the
      shell's also when a string escapes its quotes, `'"\'"\'` in a
      `repr()`, `'\"'\"'` in JSON (#4014), and when strings nest: JSON
      in JSON, JSON in a `repr()`, a `repr()` in JSON (each kind of quote
      escaped alike throughout the `'"'"'`);
    - of a value whose own quote is escaped, a string in a string
      (`\'db.password=...\'`), is the quote escaped as its own is; when
      its line has none, the first quote there that no `\` escapes;
    - is looked for on the value's line, as a `repr()` or JSON string holds
      no line break: a value with none there ends with its line -- a
      shell-quoted secret that ends in a `\` too -- and goes on to a later
      line only as below.

    What the reading before #4012 (to the first quote) filters is filtered
    too. A secret value that opens a quote and leaves it open at the end of its
    line (`'db.password=-----BEGIN ...`, `private_key: '-----BEGIN ...`, a
    dict-valued override's `{private_key:'-----BEGIN ...`; or a quote left
    open anywhere in the rest of a line a secret value is filtered to the end
    of, such as a later secret's) goes on to a later line only
    when all of these hold: every line between is a key or base64 line
    (blanks around it, then only `A-Z a-z 0-9 + / _ -`, and `=` only as
    padding at its end) or a PEM armour line
    (`-----BEGIN ` or `-----END `, then upper-case letters, digits and spaces,
    then `-----`); the line it closes on starts with
    such a line followed by the same quote and then the line's end, a `,`, a
    closing bracket, a blank or a quote; and the lines between and it are 200
    or fewer. Then those lines are left out, and the closing line up to its
    quote; the rest of that line (another key or override) is kept, and
    filtered as any line, and the lines after it kept. A `shlex.join`-quoted
    argument's `'"'"'` counts as one `'`. Otherwise the value ends
    with its line, as before, and no line is left out: a log line or a
    traceback frame, with words or other punctuation in it, never goes with
    it (#3105). Each line then takes a second pass too (#3088), described
    under [Two line passes](#two-line-passes) below;

- `config.yaml`, whose values under a key named like a secret become
  `[Filtered]` however deep the key is nested (a config that holds none is
  written as composed), then filtered as text by the second line pass
  (#3088, [Two line passes](#two-line-passes)).

It filters the event once, before it is written, so `event.json` and the
sent event are filtered alike, and `config.yaml` is the same file written
and sent. The `log.txt`, `traceback.txt`, `context.json` and `repro.sh` written to disk, including those
of a native-crash report (which is never sent), keep the arguments as given,
so they can run the case again.

`SCENARIO_CRASH_REPORT_SEND_ITEMS` takes the same form and chooses what is
sent. Only what a report holds can be sent. The files on disk are written
whole either way, so you can keep everything locally and send a narrower
report. For example, leaving out `environment` from the sent items drops it
from the sent `context.json` and sends a `repro.sh` written without the
`export` lines.

### Two line passes

Each line of a text is filtered by two passes (#3088). A report sends no
more of any text than with the first pass alone -- after the URL redaction
and size limit that follow too, except that the sent `log.txt` and
`traceback.txt` are scrubbed by both passes before their cut (#3945), so
they can keep more of their start, filtered by both passes, than the first
pass alone would:

| Pass | Filters | Decides |
| --- | --- | --- |
| First | what the line scrub above filters, unchanged | which lines a value goes on over, and where its closing line is read from |
| Second | a secret `name=` glued to what the first starts none after (below); the first secret `name: ` of a line, even inside a value | nothing: a value only it leaves open filters more lines |

- The second pass starts a `name=` after a quote, `...`, an escaped `\n`, a
  non-ASCII letter or an escaped byte (`x'auth=`, `'x'...password=`,
  `a=1\napi_key=`, `épassword=`, `b'\xe9auth=`); its value runs to the next
  ` name=` or the line's end. An ASCII letter still starts none: `xauth=`
  and `élane_key=` are kept.
- What either pass filters on a line is filtered.
- The second pass filters nothing of a URL, from its scheme through the
  end of its authority (`https://user:password@host/`), as the first pass
  leaves the text: a value that would reach one ends before it, and one
  that would start inside one is kept. The credentials of a URL are
  redacted after the scrub, and would be sent, the URL cut. A line break
  or tab does not end the authority there, as a `repr()` written after
  makes it `\n` or `\t`; and every `://` starts a URL, one inside another's
  authority too.
- `config.yaml` takes the first pass on its values, as before: it is
  written anew only when that pass changed one, and sent as written
  otherwise; its URLs' credentials are then redacted and it is cut to its
  size limit. The second pass then filters that text, line by line,
  without reading or writing it anew (written anew, YAML may escape a
  string or break its lines elsewhere, which moves where a URL's authority
  ends), and leaves a value that is `[Filtered]` already as it is. So it
  sends what it sent before #3088, with spans of it `[Filtered]`, cut
  again should that make it longer than its limit.

A text scrubbed more than once takes the second pass only on its last
scrub, so that the last scrub reads what it read before:

| Text | Scrubbed |
| --- | --- |
| a `repr()` left unclosed, as an argument's filter cuts one | read back as if closed, then as one that cannot be read back: as it is, then with its escapes read |
| a `repr()` that cannot be read back | as it is, then with its escapes read |
| an event's `sys.argv` | as extra data, then as an argument, then as the log |
| an event's log record message | as extra data, then as the log |
| the request's headers, cookies and data | as the request, then as each part |
| the run's overrides and `repro.sh` command in the contexts | as arguments (unchanged since before #3088), then once with both passes |

## Size limits

The defaults keep a report useful while bounding what a failing batch can
write:

- **`MAX_FILE_SIZE` (1 MiB):** applies to `log.txt`, `traceback.txt` and
  `config.yaml`. A longer file is cut to the limit, with a line saying how many
  bytes were dropped (the room that line takes included); under a limit too
  small to hold that line, the file is cut without it. `log.txt` and `traceback.txt` keep their end, where the error is;
  `config.yaml` keeps its start. The sent `log.txt` and `traceback.txt` are
  scrubbed whole and cut after (#3945), so a cut in the middle of a secret
  value or of a quoted key never leaves part of it whose name was cut off;
  the files written are cut as they are. Scrubbing the whole file costs time
  roughly in proportion to its size (about a second per MB), more than
  before only when a DSN is set and the file is over the limit. At the default length, `log.txt` fits in this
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
