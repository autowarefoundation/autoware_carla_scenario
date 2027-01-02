# Scenario Editor

The Scenario Editor is a **static web application** for writing scenarios
declaratively, and for watching a rough version run in the browser. It is
published with this documentation, at [`editor/`](#open-the-editor), and it needs no
server: drafts stay in your browser, a scenario leaves it as YAML, and the
framework's own command-line tools validate and package it.

It edits the **Scenario IR**: a `ScenarioDocument`
(`autoware_carla_scenario.authoring.models`) stored as YAML, which the
framework compiles into its existing runtime primitives:

```
ScenarioDocument -> compile_document -> BaseAction / BaseCondition -> BaseScenario
```

The editor never edits Python, and it has no runtime of its own: every action,
condition, spawn constraint and binding it offers comes from the framework's
registry (`authoring/registry.py`).

## Open the editor

<a class="md-button md-button--primary" href="../editor/" target="_blank" rel="noopener">Open the editor in its own window</a>

It is laid out for a wide window, so prefer that to the small one below. Its
address without a version, for a bookmark or a link, is
<https://autowarefoundation.github.io/autoware_carla_scenario/editor/>: it
forwards to the newest release's editor, and
[opens a scenario package](#open-a-package-by-its-url) given its URL.

<iframe src="../editor/" title="Scenario Editor" loading="lazy"
  style="width: 100%; height: 760px; border: 1px solid var(--md-default-fg-color--lightest); border-radius: 6px;"></iframe>

Every version of this site
carries the editor of that version, at `<site>/<version>/editor/`, with
the preview's bundle at `<site>/<version>/editor/wheels/`. The first 32.0
releases were published without the bundle: their Run button says so.
The bundle holds the framework's own wheels; the preview installs the rest
from where they are published, so it needs `files.pythonhosted.org` (PyPI)
and `cdn.jsdelivr.net` (Pyodide and Rerun's viewer) to be reachable.

To run it from a checkout instead:

```bash
cd web_editor/app
npm ci
npm run dev          # http://localhost:5173
```

The preview needs its Python bundle (below) at `public/wheels/`:
`uv run web_editor/pyodide/bundle.py --wheels DIR -o web_editor/app/public/wheels`
writes it (`web_editor/DESIGN.md` lists the wheels it takes).

`web_editor/DESIGN.md` describes how it is put together.

## Drafts

Opening the editor shows the sample scenario of its release. A reload goes on
with the draft that tab had open; in a new visit, your drafts are in the draft
menu. The sample becomes a draft of yours once you change it.

A **draft** is one document being edited. Drafts live in the browser's local
storage; nothing is uploaded unless you [commit it to
GitHub](#edit-a-scenario-packages-github-repository). The draft menu (the title in the top
bar) lists them and makes new ones:

- **New from the cut-in starter**: the worked example, an NPC cutting into the
  ego's lane (the same document `scenario-document schema` embeds as its
  `starter` template). The ego starts 20 m into lanelet 183 at 10 km/h; NPC1
  starts at the beginning of lanelet 184, the lane to its right, at 30 km/h.
  Both speeds are held by a Set Speed card, so NPC1 overtakes the ego. Once
  NPC1 is more than 8 m ahead (an along-the-road Distance, signed, below
  -8 m), it changes lanes to the left, and the scenario passes when NPC1 is
  on lanelet 183. Both spawns are fixed, so every run is the same; it passes
  on `server=mini_carla` in about 6 simulated seconds. A collision fails it;
  so does the scenario's own **timeout** (30 s), which the Scenario form's
  timeout field and `scenario.timeout_seconds=...` change. The starter has no
  Timeout card of its own, as such a card would end the run first:
  `scenario-document validate` warns about a top-level Timeout FAIL card
  shorter than the scenario's timeout. An ego driven by Autoware keeps its own speed: drop the
  ego's Set Speed card and move the trigger to suit it.
- **New blank**: an ego, a 10 s PASS and a collision FAIL.
- **Import YAML**: open a document file. Dropping a `.yaml` anywhere on the
  window does the same.
- **Open from GitHub**: a scenario of a package's repository (below).
- **Duplicate** and **Delete**.

**Download YAML** (Ctrl+S) saves the document as the framework writes it
(`persistence.dump_document_yaml`): the model's key order, YAML 1.2 values,
floats spelled as PyYAML spells them, and words such as `off` quoted. Keys the
editor has no form for are kept as they are. **Share** copies a link that
carries the whole document, compressed, in the URL; opening it makes a new
draft. Undo and redo (Ctrl+Z, Ctrl+Shift+Z) cover every edit.

## Edit a scenario package's GitHub repository

**Open from GitHub** (top bar) edits the scenarios of a scenario package's
repository. Give the repository as `owner/name`, `owner/name@branch` or its
GitHub URL, or the URL of a folder or a file in it; the field starts at
`autowarefoundation/autoware_eval_scenarios`, then at the last repository you
listed. **List scenarios** shows every `document.yaml` in it, and its other
YAML files below; click one to open it as a draft. Python scenarios have no
document, so the editor cannot open them. A map the site does not ship is
taken from the repository when the document's `lanelet2_path` and `xodr_path`
name files in it (Git LFS files cannot be read), and one that the document's
`map.source` names in a Hugging Face repository is taken from there (with
CARLA's OpenDRIVE for Town10HD_Opt, which the site ships).

The draft remembers its file, and the button becomes **Commit to GitHub**:

- **Commit** writes the document to the branch you name, by default a new one,
  in one commit with the package's files generated from it (see
  [After a commit](#after-a-commit)). The document is written over the file as
  GitHub has it: what you did not change keeps the file's own text (its
  comments, how its long lines are folded, a `15.0`), so the commit's diff
  is your edit. A document that has changed on GitHub since you opened it is
  not overwritten.
- **Open a pull request** then opens one from that branch into the one the
  document was opened from, and **Compare on GitHub** opens GitHub's page for
  it, to open one there.
- **Copy YAML and edit on GitHub** needs no token: it opens the file in
  GitHub's own editor, where you paste the YAML. GitHub offers a fork to
  someone who may not write to the repository.

A public repository is read without signing in. A private one, and every
commit, needs a
[fine-grained personal access token](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens)
with *Contents* access to the repository (read, or read and write to commit),
and *Pull requests: Read and write* to open a pull request. The token is sent to `api.github.com` only, and is kept for the browser tab.

### Open a package by its URL

Give the editor's address a package's GitHub URL as `package`, and it opens
that package's scenario:

```text
https://autowarefoundation.github.io/autoware_carla_scenario/editor/?package=https://github.com/autowarefoundation/autoware_eval_scenarios/tree/HEAD/stop_sign_scenario
```

The URL is the repository's, a folder's (`/tree/<branch>/<folder>`) or a
document's (`/blob/<branch>/<file>`), and `HEAD` stands for the default
branch. A repository whose root is a package opens that package's scenario.
Where there are several to choose from, or the repository cannot be read (a
private one needs a token), the GitHub dialog opens instead.

The README of an exported package has a table of its scenarios with these
links once the package knows where it is on GitHub: export it with
`--repository`, or run `scenario-document upgrade` in the Git checkout it is
committed in, which reads the checkout's `origin`. The table lists the
packages in folders below it as well, so the README of a package at a
repository's root lists them all. The manifest records the address
(`repository`); `upgrade --repository` changes it.

### After a commit

The other files of an exported package -- its Hydra config, README, manifest,
... -- are generated from its document, so a commit of the document carries
them too: the editor exports the package again in the browser, as
`scenario-document upgrade` does, on the release the package was exported
with (that release's preview bundle and lock template on the site), so that
the commit changes what the edit changes, and the package stays on its release.
The package's `.python-version` and uv are kept. As in any export from the
editor, the manifest and the README say that the package was locked without uv
and has no wheelhouse: its CI runs `uv sync --locked` and its tests.

When that cannot be done, nothing is committed, and the dialog says why and
offers the other ways: **Commit, and upgrade the package** to the editor's
release (the pull request says so), or **Commit the document only**, after
which `uv run scenario-document upgrade .` in the package brings the other
files in step. A package that depends on the framework from a git commit or a
local path, or whose release the site has no lock template for, is one of
those.

## The map

The map is the scenario's Lanelet2 `.osm`, drawn in **CARLA coordinates** (x
east, y south), as the framework places entities: a node's `local_x` /
`local_y`, less the MGRS offset of the OpenDRIVE `geoReference`, with y
negated. The `.xodr` supplies that offset and the road network the preview
drives on.

- The sample map, **Nishishinjuku** (`data/`), ships with the site and is
  used for any document whose `map.group` is `nishishinjuku`.
- **Change…** (Scenario inspector) loads your own `.osm` and `.xodr` (or a URL
  to each). Choose the map's `map_projector_info.yaml` with them, if it has one;
  from a URL it is read from beside the `.osm`. The files are kept in the browser's IndexedDB, so the draft finds
  them again; dropping them on the window works too. A map loaded without its
  `.xodr` is drawn, but the preview cannot run on it: add the `.xodr` later in
  the same ways, or with the preview's **Add its .xodr…**. When the document
  names the sample map, the preview offers to go back to it, and the draft is
  back on it the next time it is opened.
- Lanelet ids belong to one map. When the document names the sample map and
  another is drawn, the inspector says so, as the same ids can be other roads
  there; **Validate** warns of an ego goal with no route from its spawn.

The map the editor draws is only for picking places. What a run uses is the
document's `map` block (`group`, `name`, `lanelet2_path`, `xodr_path`), edited
in the Scenario inspector.

On a built-in `group` (`nishishinjuku`, `town10hd_opt`, or one an installed
scenario package ships) a run loads the group's files: the `map` group is
composed after the scenario, so a `lanelet2_path` or `xodr_path` the group
sets differently would not be used. The framework's validator
(`scenario-document validate`) refuses such a path, and so do compiling and
exporting the document (#4335); the page's own checks do not. To ship your own files, set
`map.directory` (or `map.source`) to the map they belong to, which gives the
export a map group of its own; otherwise pick the group whose files they are,
or clear the paths. The group's own files (the starter's
`data/nishishinjuku.osm` and `data/nishishinjuku_carla.xodr`) and empty paths
are fine, as is a path the group leaves unset, or any path on a group that
cannot be found here.

Pins mark what the document names, in each entity's colour: a dot with a
heading arrow for a spawn, a flag for a goal, a dashed outline for a lanelet a
condition or an action watches. Hover a lanelet to read its id; scroll to zoom,
drag to pan.

## The arrangement

The left pane is the scenario as a **swimlane arrangement**: one track per
entity, an **Environment** track for actions no entity performs (signals,
traffic, weather, props), and the **PASS**, **FAIL** and **INVALID** rows
below.

- An action is a card in a **step** column. A step is presentation only
  (`ui.column_hint`): an action fires when its **trigger** holds, wherever it
  is drawn, and a card with no trigger fires on the first tick ("fires
  immediately"). Drag a card to another step of its track; a card waiting on
  another action (an *Action state* trigger) is kept to its right.
- Under each card are the leaves of its trigger, read as
  `subject → target | metric | rule value` (`NPC1 → Ego | Distance | < 20 m`).
- A track's **+ action** menu offers only what its entity's kind may perform
  (`ActionSpec.actor_kinds`); the Environment track offers the environment's
  actions and the props' *Spawn* / *Despawn*.
- The run **passes** as soon as any PASS condition holds (put them under an
  *All* to require every one) and **fails** as soon as any FAIL condition
  does. It is **invalid** as soon as any INVALID condition
  holds: a precondition of the scenario did not, so the run did not test it
  (`assertions.invalid`, [Usage](usage.md#why-a-run-was-invalid)). A batch and a
  gate leave an invalid run out of what they count, and the preview shows
  it as INVALID.

## The inspector

The right pane edits what is selected. Every form is generated from the
schema `scenario-document schema` writes
(`web_editor/app/src/generated/editor_schema.json`): one control per field
kind (number with its unit and bounds, choice, entity, action, lanelet,
lanelet list, record, list of records; trajectories as YAML), so a primitive
added to the registry gets its form without a change to the editor.

- **Scenario**: id, title, description, timeout, the map, the entities. The
  timeout always ends the run, FAIL conditions or not, so a document needs no
  Timeout card.
- **Entity**: id (renaming updates every reference), kind, blueprint, initial
  speed, size, colour, the spawn (a fixed lanelet with `s`, `t` and heading,
  in radians from the lane's direction, counter-clockwise; or a constraint
  search, whose constraints are edited as YAML) and, for the ego, the goal and
  who drives it.
- **Action**: type (grouped by category), actor, phase, *Fire only once*,
  *Override a running action*, its parameters and its **trigger**: a tree of
  conditions composed with *All*, *Any* and *Not* (and *Sticky*, *Held for*);
  each node can be wrapped, unwrapped, retyped or removed.
- **PASS / FAIL / INVALID condition**: the same condition editor.
- **Parameters, sweep and raw YAML** (Scenario inspector → *Logical
  scenario*): `parameters`, `sweep`, `route`, `gate` and the map's signal
  controllers as YAML, and the whole document as YAML
  ([Logical Scenarios](logical_scenarios.md)).

A lanelet field has **Pick on map**: click the lanelet on the map instead of
typing its id (a list field toggles each lanelet you click, until *Done*).

**Validate** checks what the browser can: the document's shape against the
model's JSON schema, each parameter against its field (required, bounds,
choices), the references between parts (entities, actions, signal
controllers), which entity kinds may perform an action, and lanelet ids the map
does not have. Each problem links to the part to fix.

## The preview

**▶ Preview** (or `P`) opens the preview; **▶ Run** (or `R`) runs the draft in
the browser. The run is the **framework itself**, not a model of it: a Web
Worker runs `autoware_carla_scenario` in [Pyodide](https://pyodide.org)
(CPython compiled to WebAssembly) on mini-carla in-process
(`server.backend=in_process`), with the STL driver as the ego
(`autoware_carla_scenario.authoring.preview`). When it ends, the pane shows
the verdict (PASS / FAIL and why), every condition's final status (each
linked to its card), and the run's [Rerun](https://rerun.io) recording in
Rerun's web viewer, playing from the run's start in a loop (the viewer
itself would open a recording at its end, and stop there; pause it to stay
at a time): scrub it, follow the actors, read the plans
and signals; its time bar's speed (`1.00x`) slows the playback down. With the
preview open the page scrolls: the timeline keeps its full height, the
preview is a screen tall below it (opening the preview scrolls to it), and
the inspector and the verdict stay in view on the right. The traffic lights' labels (each light's id and state, and its stop
lines' names) start hidden in the 3D view, where at a junction they cover
the scene: **Light labels** shows them, or hides them again, keeping the
viewer at its time (the run's log converted again,
`autoware_carla_scenario_rerun.convert(..., traffic_light_labels=...)`; in
the desktop viewer, their eyes in the blueprint panel do the same; a run's
own recordings show them with
[`rerun.traffic_light_labels=true`](usage.md#seeing-a-run)).
**Download .rrd** saves the recording for the desktop viewer
(`rerun file.rrd`). Editing the document marks the shown run *edited since
this run*; run it again to see the change.

The first run downloads the bundle (Pyodide, the framework and every wheel
its run installs, about 46 MB, from this site, PyPI and Pyodide's CDN) and
takes a minute; later runs in the same tab reuse it. What a run derives from
the map -- its Lanelet2 height -- is kept in the browser's IndexedDB, so the
first run after the page is opened again does not work it out again. The
browser keeps up to 64 MiB of it, what was used least recently dropped
first; a private window keeps it for the tab only.

The preview's backend is fixed, and it is **not CARLA**: mini-carla, a
kinematic simulator that speaks CARLA's client API. So:

- The ego is always driven by the STL driver, along the lanelet route from its
  spawn to its goal, whatever `driven_by` says (Autoware does not run in a
  browser).
- What mini-carla does not model, the preview does not either: no sensors,
  no rendering, no physics beyond its kinematic model, no weather. An action
  that needs a service a browser cannot reach (the smart pedestrian's motion
  service, for one) cannot run in the preview.
- The run uses the maps loaded in the editor and the document as stored; a
  sweep is not expanded.

A draft edited from a template stays as it was when the template changes.
One without the ego's `specified_vehicle`, or without the bounds of a
vehicle, bicycle or motorcycle it places (`parameters`), gets the starter's
values when it is previewed, as the driver has no default for them.
They go into the document, as one undo step, and a message says so. A
pedestrian's bounds, and the size of an ego of another model than the
starter's, are left to you.

The preview is a check of the story of a scenario; the CARLA run is the
result.

## Edit with a coding agent

**Edit with coding agent** (top bar) connects a coding agent in a terminal on your
computer, Claude Code or Codex, to the scenario open in the editor:

1. Pick the agent. The dialog shows a command to paste into a terminal
   (`uvx --from 'autoware-carla-scenario[agent]==<version>' scenario-agent
   <agent> --editor 'ws://127.0.0.1:<port>/#<token>'`).
2. The page connects as soon as the agent starts. The top bar shows the
   connection and the tool the agent is running.

The agent then reads and writes the document, validates it, runs the preview
and asks about the map. Each of its changes shows at once, is one undo step,
and is announced in a toast that names what changed. Until you clear them,
the timeline marks the entities, actions and conditions it changed
(**✎ changed**). **✎ Changes** in the top bar lists what changed (click one
to select it) and shows the document's YAML diff, before and after.

How it works, and what the agent can do:
[Writing Scenarios with a Coding Agent](coding_agents.md#with-the-web-scenario-editor).

<a id="save-draft-vs-export-wheelhouse"></a>

## Validate and export

The framework is the authority on what a document means. Download the YAML and
use `scenario-document`:

```bash
# The validator every run and every export runs: exit 1 on an error.
uv run scenario-document validate my_cut_in.yaml

# A reproducible scenario package and the wheelhouse built from its lockfile.
uv run scenario-document export my_cut_in.yaml -o out/

# The Hydra scenario config the document runs as.
uv run scenario-document compile my_cut_in.yaml
```

`export` writes `<package>/` and `<package>_wheelhouse/` side by side (or only
the wheelhouse, zipped, with `-o archive.zip`). The wheelhouse holds every
wheel the run needs, the framework and the CARLA client included, so the
scenario installs offline. A framework wheel it builds from a commit records
that commit (`scenario_export_source.json` in its `.dist-info`), so an
`export` or `upgrade` run from a venv installed from the wheelhouse pins the
same commit rather than the release of the wheel's version
(`SCENARIO_EXPORT_FRAMEWORK_VERSION` in [Usage](usage.md)).

An output that is taken is refused. `--force` replaces it -- the whole
`<package>/` directory, nothing under it kept -- which is for writing over
an earlier plain export. It refuses a directory that is a Git work tree
(holds `.git`), whose history, CI workflows and your own files it would
delete. To change an exported package after editing its document, update it
in place instead, from the package's directory:

```bash
uv run scenario-document upgrade . -n   # list what would change
uv run scenario-document upgrade .
```

`upgrade` ([Upgrading an exported package](#upgrading-an-exported-package))
writes only the files the export generated and keeps everything else; the
refusal names it when the output is an exported package. It does not rebuild
the wheelhouse: export to another directory for a new one.

### Document formats

A document records the format it is written in (`version`). When a release
changes the shape of a document incompatibly, the format version goes up and
the release brings documents in the older formats to the new one as it reads
them -- the framework (`authoring/document_migrations.py`) and the editor
(`src/model/migrations.ts`) alike, with the same migrations, checked against
the same documents. So a document an earlier release wrote opens and runs
in a later one, and is saved in the current format. To rewrite one on disk,
in a scenario package for example:

```bash
uv run scenario-document migrate -i src/my_cut_in_scenario/document.yaml
```

A document already in the current format is left as it is. One in a format
newer than the release reading it is refused, by the editor too (a draft a
newer version of this site saved, for one): open it in that version
(`<site>/<version>/editor/`), or upgrade the framework.

### Node ids

Every action, condition and constraint has an `id`. The editor writes one
for each node it makes, but a document written by hand or by a coding agent
may leave it out (`- {type: collision, params: {}}`). A node without one is
given an id **derived from its place** in the document -- `a_` (an action),
`p_` (a condition) or `c_` (a constraint) and the first 8 hex digits of the
SHA-256 of its path, such as `assertions.fail_conditions[0]` -- never one
another node of the document has (a clash hashes the path again, with a
counter). So one file reads the same every time, in every process: the same
ids, the same condition labels (`<type>:<id>`, what `compare-runs` matches
conditions by) and the same digest (what a [gate](gate.md) record names the
document by).

A derived id follows the node's place: insert a condition before it and it
gets another. Write ids into the document to keep them through such edits:
`scenario-document migrate $DOC -o $DOC` writes the ones the document is read
with, as `migrate` does whenever it writes the document (to its output, or
in place for a document in an older format). A document already in the
current format is left as written by `migrate -i` and by `upgrade`, so
neither writes its derived ids in; `upgrade` writes them only into a
document a migration changed.

### Upgrading an exported package

The editor does it in the browser: *Drafts* → *Upgrade a package…*, then
choose the package's folder. It shows which release exported the package and
which this editor is, and *Upgrade* then

1. runs the scenario's preview on the release the package was exported with
   (that release's editor bundle on this site, `<site>/<old>/editor/wheels/`),
2. upgrades the package -- `scenario-document upgrade`, in Pyodide --,
3. runs the upgraded scenario's preview on this release, and
4. compares the two runs (`compare-runs`, below),

and lists what the upgrade changes and whether the scenario still does what
it did. Nothing is written until you say so: in Chromium-based browsers the
changes are written into the folder; elsewhere they download as a zip to
extract over it. The preview runs on the map the document names when the
site ships it, or on the map loaded in the editor if it is that one; without
one, the upgrade still runs, uncompared. Dropping a package's
`scenario/manifest.yaml` on the page opens the same dialog. A document
imported in an older format is converted to the current one, and the editor
says so.

uv does not run in a browser, so the upgraded package is locked from the
release's **lock template** (`<site>/<version>/editor/lock-template.json`,
`scenario-document lock-template`): the `uv.lock` of a package exported with
that release, which differs from any other package's only in the package's
own name. The release workflow publishes it once the release is on PyPI. The
lock is the one `uv lock` writes; run `uv sync --locked` and the package's
tests after the upgrade, and `scenario-document export` for a new wheelhouse.
A development build of the editor (`<site>/dev/editor/`) has no lock
template: there, and on the command line, the dialog's script does the same
with the CLI:

An exported package is generated from its document, so it is upgraded by
exporting the document again with the newer release -- `scenario-document
upgrade` does that in place:

```bash
# Upgrade to the installed release (-n lists what would change first)
uv run scenario-document upgrade path/to/my_cut_in_scenario -n
uv run scenario-document upgrade path/to/my_cut_in_scenario
# ... or to a given one
uvx --from autoware-carla-scenario==X.Y.Z scenario-document upgrade path/to/my_cut_in_scenario
```

It migrates the document to the current format, exports it into a scratch
directory with the same checks as any export (lock, `uv sync --locked`, the
package's own tests), then writes each file that export generated into the
package and removes the ones the old export generated and the new one does
not. The manifest lists every generated file (`generated`, manifest format
4); for a package exported before that, only the files its manifest's
`files` map names are removed. Everything else -- `.git`, a CI workflow,
files of your own -- is left alone, but a generated file you edited is
overwritten: commit first, and read the diff. The document is yours, not
generated: one already in the current format is kept as written, comments
and layout (flow style, key order) included, and every other file is
generated from what it says. Only a document a migration changed is written
again, as the export writes one, which drops its comments. A package with
nothing to change is left byte for byte as it was. The files are replaced
all or nothing: each new one is written beside its target first, and only
then renamed over it; if a write fails (a read-only package, a full disk, a
directory where a generated file goes), the files already replaced are put
back and the command exits 1 with `Error: <path>: <reason>`. The wheelhouse
is not rebuilt: `scenario-document export` builds a new one.

#### Upgrading on a schedule, in a pull request

An exported package carries a GitHub workflow,
`.github/workflows/upgrade-scenario-package.yml`, that keeps it on the
newest release. Commit it with the package. Once a week it runs the
framework's `upgrade-scenario-package` action, which does all of the above
in the package's repository:

1. the preview before the upgrade;
2. the upgrade itself;
3. the preview after it;
4. the comparison.

The action opens a pull request with the result, and labels it
`scenario-behavior-changed` when the scenario's behaviour changed.

How the workflow behaves:

- **Pinning.** It runs the action of the release the package was exported
  with, and each upgrade pins it to the new release.
- **Maps.** The previews run on the files the document's map section names
  (`map.xodr_path`, `map.lanelet2_path`) when those files are in the
  repository. Without them, the upgrade is not compared.
- **Generated file.** The workflow is generated: an upgrade writes it again.

Before it can open pull requests, allow GitHub Actions to create them
(*Settings → Actions → General*). A pull request opened with the workflow's
own token starts no workflows: to run the package's CI on it, store a GitHub
App's or a personal access token as the `SCENARIO_UPGRADE_TOKEN` secret.

The workflow is only written for a package pinned to a release, not for a
git or path dependency. To leave it out, export with `--no-upgrade-workflow`;
the manifest records the choice and an upgrade keeps it. `scenario-document
upgrade --upgrade-workflow` adds the workflow, and `--no-upgrade-workflow`
removes it.

The action's README (`.github/actions/upgrade-scenario-package/README.md`)
gives its inputs, to use it in a workflow of your own.

#### Checking that the upgrade kept the scenario

An upgrade must not change what the scenario does. Run its preview -- the
framework on mini-carla with the STL driver as the ego, deterministic --
on the old release and on the new one, and compare the two runs:

```bash
PKG=path/to/my_cut_in_scenario
DOC=$PKG/src/my_cut_in_scenario/document.yaml
MAPS="--xodr map.xodr --osm map.osm"
# Before: the release the package was exported with (the STL driver is
# released with the framework, under its version)
uvx --from 'autoware-carla-scenario[mini-carla,rerun]==34.12.0' --with stl-driver==34.12.0 \
  python -m autoware_carla_scenario.authoring.preview $DOC -o before $MAPS
uv run scenario-document upgrade $PKG
uv run python -m autoware_carla_scenario.authoring.preview $DOC -o after $MAPS
uv run scenario-document compare-runs before/run after/run
```

A condition the document gives no id is labelled by the id its place gives
it ([Node ids](#node-ids)), the same on every read of the file -- `upgrade`
keeps a current-format document as written, and writes the ids it was read
with into one it migrates -- so its label is the same before and after. A
release older than the one that derives these ids drew them at random on
each read instead: a "before" run on one has its own labels for those
conditions, and `compare-runs` reports each in one run only. Write the ids into the document before such a
comparison, with `uv run scenario-document migrate $DOC -o $DOC` on a
release that derives them. `migrate` writes the document in that release's
format (`version`), so the old release can still read it only when the
document was already in that format; otherwise, write the ids in by hand.

`compare-runs` matches actors by role, props by name (unnamed ones of a
blueprint by where they stand) and conditions by label (ids and frames are
each run's own) and exits 1 when the runs differ as scenarios:
the verdict changed (passed, failed, or invalid: an invalid condition held,
so the run did not test its scenario), a condition held in one run and not the other, a
condition first held, or the run ended, more than `--time-tolerance` seconds
apart, an actor drifted more than `--position-tolerance` metres at the
same simulated time (both 0.5 by default), an actor or a prop is in one run
only, appeared or was gone more than `--time-tolerance` seconds apart, or was
gone (destroyed or despawned before the run ended) in one run only, or a
prop stood more than `--position-tolerance` metres apart (where it appeared
or where it was last) or has another blueprint. A tolerance is a number >= 0
(`inf` ignores that kind of change); NaN or a negative one is a usage error,
exit status 2. What changed without changing
the scenario -- a condition's message, drift within tolerance, an actor or a
prop appearing or gone a little earlier or later -- is printed
as a note. `--json` prints the comparison as JSON. The two runs need not be
previews: any two runs' output directories, each holding one
`*_result.json` and one `*.trajectory.jsonl`, compare.

### The scenario id names the package

The package is named after the document's **id** (lower-case letters, digits
and `_`, starting with a letter), with `_scenario` added: `my_cut_in` exports
the module `my_cut_in_scenario` (distribution `my-cut-in-scenario`), and the
id itself stays the scenario's name (`scenario=my_cut_in`). The validator
refuses an id whose package would be the framework's own
(`autoware_carla`) and an id that names a built-in scenario (`cut_in`,
`lane_change`, ...), which the installed package would replace.

## Running an authored scenario

An exported scenario plugs in through the entry point every scenario package
uses (see [Architecture](architecture.md)); installed from its wheelhouse, the
`scenario` command is on the venv's `PATH`:

```bash
.venv/bin/scenario scenario=my_cut_in map=nishishinjuku

# For a document whose entity is spawned by a constraint search, sweep
# every lanelet its constraints match (the starter's spawns are fixed):
.venv/bin/scenario --multirun scenario=my_cut_in map=nishishinjuku \
    hydra/sweeper=lanelet_constraint
```

`map=nishishinjuku` is the starter's **Hydra map group**. A document whose map
is named by a `source` or a `directory` is on no built-in group, so its package
ships one of its own, `conf/map/<id>_map.yaml`, and is run with
`map=<id>_map`; the run refuses another map group, naming the one to use
(`scenario-document compile` prints it).
