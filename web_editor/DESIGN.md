# Web Scenario Editor — design

The Scenario Editor is a **static web application** served from GitHub Pages
(next to the documentation, at `<site>/editor/`). There is no server: drafts
live in the browser (and can be committed to GitHub from it,
`app/src/github/`), the scenario is exported as the Scenario IR YAML
(`ScenarioDocument`, `autoware_carla_scenario.authoring.models`), and a
**preview** runs the scenario in the browser: the framework itself, on
Pyodide.

It replaces the server-rendered editor (`scenario-editor`, removed) and the
Scenario Result Viewer (`viewer`, removed; it was the UI that launched runs).

## Preview: the framework itself, on Pyodide

The preview's code must be the code that runs a scenario for real. It
replaced `acs-preview` (#3570), a Rust crate built to WebAssembly that
re-implemented the framework (a ScenarioDocument interpreter, a port of the
STL driver's rules). The preview runs the framework itself:

- **A Web Worker runs Pyodide** and, in it, `autoware_carla_scenario` as
  published, with its own dependencies built for Pyodide:
  `typesafe-carla` (the LibCarla client and its C ABI compiled to wasm, and
  mini-carla in the same module, served in-process), `stl-driver` (the
  Rust core through PyO3), `simple-lanelet2`, `openodd-py` and
  `autoware-carla-scenario-rerun`.
- **The simulator is in-process:** `server.backend=in_process` finds an
  implementation of `InProcessSimulator` (`serve_map(name, xodr_path)`,
  `close()`) in the entry point group
  `autoware_carla_scenario.in_process_simulator`; typesafe_carla registers
  `mini_carla`. The client connects to it as to any server.
- **Results are a Rerun recording.** The run writes its `.rrd` as
  `rerun.enabled=true` does natively, with the same converter, and the
  editor shows it in Rerun's web viewer (`@rerun-io/web-viewer`, the same
  minor version as the recording, which an `.rrd` requires).
- **The site holds a lock, and only the wheels nobody else serves.** The
  docs build puts the bundle's lock under `<site>/editor/wheels/`, with the
  wheels only it has: the framework's and `stl_driver`'s. Every other wheel
  is named by the URL it is published at -- PyPI's for the wheels
  `pins.json` pins (our own Pyodide wheels among them, published to PyPI
  with each package's release), Pyodide's CDN for Pyodide's core and
  packages -- and installed from there, checked against the lock's SHA-256.
  Both serve immutable files, so a published editor keeps installing the
  same wheels. Rerun's viewer loads its wasm from the CDN that publishes its
  npm package, in the version the app is built with. This was
  self-contained at first; with every version of the docs holding a copy
  (137 MiB a version), the site grew past what GitHub Pages serves (#3675).
  The price: the preview needs `files.pythonhosted.org` and
  `cdn.jsdelivr.net` to be reachable. `bundle.py` without `--remote` still
  writes a self-contained bundle (the `preview` job runs one under Node).
- **The same, not bit for bit.** Emscripten's libm rounds differently from
  glibc's, so a run in the browser and a native run agree to a tolerance,
  not to the bit. CI runs a set of scenarios both ways (Pyodide and native
  mini-carla) and compares them within that tolerance.

### How a run goes

1. `app/src/preview/worker.ts` (a module Web Worker) fetches
   `<base>/wheels/bundle.json`, imports `pyodide.mjs` from its `index_url`
   (Pyodide's CDN; the bundle itself when it names none) and starts Pyodide
   with `indexURL` there and `lockFileURL` the bundle's `pyodide-lock.json`:
   `loadPackage(bundle.json's roots)` installs the closure from the URLs the
   lock names, a relative one from the bundle (no micropip). It writes
   `app/src/preview/python/boot.py` into the in-memory file system and
   calls its `setup()`; this is done once per tab. It then mounts
   Emscripten's IDBFS on the framework's derived-data directory
   (`boot.derived_dir()`, `~/autoware_data/maps/.derived`) and reads it in
   (`app/src/preview/derivedCache.ts`): what the framework derived from a
   map run before (`maps.cache.DERIVED_SUBDIR`), keyed by the map's
   content, so a page loaded again does not work it out again. After each
   run `boot.prune_derived()` keeps it within 64 MiB, the least recently
   used files dropped first, and the worker writes it back to IndexedDB
   while the result is shown; the next run waits for that. Where IndexedDB
   cannot be used it stays in memory.
2. Each run writes the document (YAML) and the map loaded in the editor
   (`.xodr`, and the `.osm`, inflated) into `/preview/`, and calls
   `boot.run()`, which calls
   `autoware_carla_scenario.authoring.preview.run_preview(...,
   backend="in_process")`. That registers the document as an exported
   package registers it, writes its Hydra config, and runs it with
   `examples.run` as `scenario` does, with these overrides:
   `ego.entity=carla_driver`, `driver.policy=stl_driver.policy:EgoPolicy`,
   `driver.transport=direct` (the policy called in-process, no gRPC
   server), no cameras, `rerun.enabled=true`, `typecheck=off`.
3. The worker returns the run's `<scenario>_result.json` and its `.rrd`;
   the Preview pane shows the verdict and the final condition statuses
   (linked to the document's nodes by the node id in each status label,
   `fail[0](collision:<node id>)`), and the recording in
   `@rerun-io/web-viewer`.

The same `boot.py` runs under Node (`pyodide/run.mjs`), which is how CI
runs a document in Pyodide.

What Pyodide changes, and how the framework copes:

- **No threads.** `RerunConverter` converts each log as it is submitted
  where no thread starts (`rerun.py`'s `_InlineExecutor` on emscripten).
- **No gRPC.** grpcio has no Pyodide build; carla-driver-interface 2.9.0
  does not require it there, and the direct transport calls no gRPC. But
  its `service`, `inprocess` and `contract` modules, and the framework's
  `driver/egodriver_client.py`, still import `grpc`. TEMPORARY: the worker
  stands `python/grpc_stub.py` in for it (the base classes, `StatusCode`,
  `RpcError`, the generated stubs' helpers; anything that would open a
  channel raises). Remove it once those modules import without grpcio.
- **No solver, no tests.** The bundle leaves out what a preview never
  imports (`bundle.py`'s `EXCLUDED`, and with each what only it needs):
  `z3-solver` (the sweeper's) and `pytest` and its closure (#3683); the
  `preview` job compares the run with a native one, so a package left out
  that a run needs fails there. The framework reads OpenDRIVE with lxml and
  numpy alone (`maps/opendrive_reader.py`), so no plotting library is in
  the closure (#3876).
- **orjson** is Pyodide's own 3.11 (the framework's `orjson` requirement
  has an emscripten marker).
- A run takes about 30 s for the starter scenario after a 7-9 s load, in a
  wasm heap of about 460 MB (under Node 22; in Chromium the whole preview,
  load included, took 46 s).
- A city-sized map (6,800 lanelets, a 95 MB `.xodr`) takes the heap to
  2.4 GB. Past 2 GiB Pyodide hands a long string returned to JavaScript back
  as garbage, so `boot.call` leaves every answer in a file, which
  `app/src/preview/boot.ts` reads.

### The bundle (`pyodide/bundle.py`)

`uv run web_editor/pyodide/bundle.py --wheels DIR ... -o OUT` writes one
directory, served as `<site>/editor/wheels/`. Self-contained, it holds:

```
OUT/
  pyodide.mjs pyodide.asm.mjs pyodide.asm.wasm python_stdlib.zip package.json
                       Pyodide's core, from its release (pinned, SHA-256 checked)
  *.whl                the run's whole closure
  pyodide-lock.json    Pyodide's lock format, listing only those wheels
  bundle.json          the roots the worker installs; where each wheel came from
```

Sources, first match wins: the local wheels (`--wheels`: the framework's
`uv build` wheel, `stl_driver`'s Pyodide wheel from
`stl_driver/pyodide/build.sh`, and any Pyodide wheel PyPI lacks for the
version the framework asks for); Pyodide's own packages (numpy, scipy, pydantic, lxml, shapely, ...);
PyPI, pinned by `pyodide/pins.json` (`--update` resolves again): a pinned
project is the file its pin names, checked against the pin's SHA-256. A
pure-Python project published only as an sdist is built with `uv build`.
`--require SPEC` holds a package to a version (CI holds the native run's);
it does not override a pin, so a pinned version it rules out stops the run
until `--update` pins the version it allows.
The starter's closure is about 33 packages, 46 MiB; the Rerun web viewer
adds about 51 MB of wasm (16 MB gzipped).

With `--remote` (what the docs and release workflows build) the directory
holds only `pyodide-lock.json`, `bundle.json` and the wheels nothing else
serves (the local ones, and a wheel built from an sdist), about 3.5 MiB: the
lock names Pyodide's packages by their URL on Pyodide's CDN
(`PYODIDE_CDN`, the same release) and the pinned PyPI wheels by their URL on
PyPI, and `bundle.json`'s `index_url` names the CDN for Pyodide's core. The
bundle still downloads every file and checks its SHA-256; Pyodide checks it
again as it installs it. `npm run build:site` leaves out the viewer's wasm,
which a built site loads from the CDN (`app/src/preview/rerunViewer.ts`).

### Checked against a native run

`.github/workflows/web-editor.yml`'s `preview` job builds the bundle, runs
the starter document in Pyodide under Node and natively on mini-carla
(`python -m autoware_carla_scenario.authoring.preview`), and compares the
two with `pyodide/compare.py`: the result and the trajectory log must
agree, after renaming the simulator's ids and frames (each server numbers
from its own start), dropping what names the machine (paths, episode,
wall-clock timings), comparing a tick's actors as a multiset, and floats
within a relative 1e-12 (libm's last bits, times counted from another
start) -- in the trajectory log, which rounds them to 1e-3, within one step
of that rounding: libm's last bits, carried by the policy's optimizer into a
plan a little apart where two of its candidates nearly tie, land a value on
either side of a rounding boundary (#4327, the starter run after #4316: the throttle
0.0374 natively, 0.0378 in Pyodide).

### Upgrading a package in the browser (`app/src/upgrade/`)

The Upgrade dialog runs `scenario-document upgrade` and `compare-runs` in
Pyodide on a package folder the user chooses (the File System Access API
where the browser has it, so the changes can be written back; a directory
`<input>` and a zip of the changes elsewhere). The worker gains two
requests: `upgrade` (the package's files into its file system,
`boot.upgrade`, the changed files back) and `compare` (a run's files beside
the worker's last run, `boot.compare`). The run before the upgrade is the
old release's: a second worker on that release's bundle, which every
released site keeps (`<site>/<old>/editor/wheels/`), runs the document with
this release's `boot.py` (`run_preview`'s signature has not changed since
the bundles began) and without the derived-map cache, whose data is this
release's. Only its result and trajectory log come back.

uv cannot run in Pyodide, so the upgraded package is locked from the
release's lock template (`authoring/package_lock.py`): two packages exported
with one release lock identically but for their own `[[package]]` entry, so
a template exported once and renamed is the lock `uv lock` would write (a
slow test checks it against uv). The release workflow's
`editor-lock-template` job writes it to `<site>/<version>/editor/
lock-template.json` after the release reaches PyPI
(`.github/scripts/publish-lock-template.sh`; a `mike` redeploy of the
version drops it: run the script again). An export from a template is
otherwise an export (`export_package(lock_template=...)`) without `uv sync
--locked`, the package's tests and the wheelhouse, which the manifest and
README say.

### Importing scenario_simulator_v2 scenarios (`app/src/ssv2/`)

The ssv2 importer is the framework's converter
(`autoware_carla_scenario.ssv2`), run in the preview's worker on the open
draft's map. Reading a city's Lanelet2 map and building its routing graph is
most of an import's time, so:

- **One call per drop or folder.** `ssv2/files.ts`'s `ssv2Batch` splits the
  dropped OpenSCENARIO files (or those of a folder, *Drafts → Import ssv2
  folder…*) into jobs: each scenario with the catalogs, a distribution with
  the scenario its `ScenarioFile` names, by the last part of its path as the
  converter takes it (`$(find-pkg-share pkg)/scenario/a.xosc` is `a.xosc`),
  and that scenario is not converted on its own. A distribution whose path
  names no dropped file is given the scenarios whose whole file name its
  text holds, else every other file, and those scenarios are still
  converted on their own too. Of a folder's files of one name (in different
  subfolders) the shallowest is used, then the first by its path's code
  points (`firstOfEachName`), and the report says which were left out. The worker writes every file once
  (`preview/ssv2Import.ts`) and calls `boot.import_ssv2` once; it answers one
  result per job, in order, each the job's documents or its error, so one
  scenario that fails does not stop the others (`ssv2/editor.py`'s
  `import_scenarios`). A map that cannot be read fails every job with its
  error, read once per call, not once per scenario.
- **The worker keeps the last map.** `boot.py` holds an `EditorMaps`
  (`ssv2/editor.py`): the `LoadedMap` of the last import -- the Lanelet2
  map, its routing graph and the traffic rules -- keyed by the editor's key
  for the map (`sourceKey`) and the SHA-256 of the `.osm`, the `.xodr` and
  the `map_projector_info.yaml`. The next import on it converts without
  reading it again; a map stored again under the same name, or a file
  changed, is read anew. Only the last map is held (a city's is hundreds of
  MB of a heap that cannot pass 4 GiB), and it is let go before another is
  read. It is read with `cached=False`, not into the process's shared maps
  (`coordinate/map_cache.py`), which key a map by its files' identity: the
  worker writes the files anew for each import, so a map held there would
  never be asked for again.
- **A kept map changes nothing.** A conversion only reads the map, its graph
  and its rules (no attribute written, nothing kept on the map); its
  catalogs, parameters and diagnostics are made anew for each scenario. So a
  scenario converts to the same documents and diagnostics, byte for byte,
  on a kept map as on one read for it alone:
  `test_ssv2_editor_import.py` converts a set of scenarios both ways, the
  kept map's in two orders, and compares them.

Natively the converter's map read (0.2 s for Nishishinjuku, and 0.2 s more
for its routing graph) is already once per process; in Pyodide it is several
times slower, and once per import before the map was kept.

## The editor's address, and links to it

Each version's editor is at `<site>/<version>/editor/`; it finds the other
versions' files (an upgrade's old release) relative to that. `<site>/editor/`
is a page `.github/scripts/publish-docs.sh` keeps on `gh-pages`, which
forwards to `latest/editor/` with the query and the hash, so links to it do
not name a release. `?package=<GitHub URL>` opens a package
(`openPackageLink` in `app/src/github/session.ts`); the READMEs of exported
packages link to it (`authoring/scenario_table.py`). In
`/tree/<ref>/<folder>` only GitHub knows where the ref ends, so `listRepo`
tries the shortest first. The parameter is removed from the address once
read: a reload reopens the draft. Without it, or a shared document, a new
visit opens the release's starter (`boot` in `app/src/state/app.ts`): the open
draft's id is in sessionStorage, so only a reload of the tab finds it.

A document whose map is named by `map.source` in a Hugging Face repository
is drawn from there (`app/src/map/remote.ts`), which lets any site read its
files; GitHub's archives do not. CARLA's Town10HD_Opt
has no OpenDRIVE file there, as its roads are CARLA's: the site ships that
one (`app/maps/README.md`). The `map_projector_info.yaml` beside an `.osm`
goes with it into the preview: without it the framework reads the map as MGRS,
which puts a `Local` one some 100 km from CARLA's roads. Without an OpenDRIVE file, a map is drawn but the
preview cannot run on it.

## Layout of this directory

```
web_editor/
  DESIGN.md            this file
  app/                 TypeScript SPA (Vite), no framework server
    src/generated/editor_schema.json   generated by `scenario-document schema`
    src/preview/       the preview: worker.ts (Pyodide), client.ts, controller.ts
    src/github/        a package's repository: client.ts (GitHub's REST API), session.ts,
                       package.ts (a commit's generated files, on the package's release)
    src/upgrade/       a package's upgrade in the browser: folder.ts, upgrade.ts
      python/          boot.py and grpc_stub.py, which the worker runs
    public/maps/       (build time) the sample map copied from /data
    public/wheels/     (local only, git-ignored) a bundle for `npm run dev`
    dist/              (build time) the site; copied to docs/editor/ for Pages
  pyodide/             the preview's bundle: bundle.py, pins.json, run.mjs
                       (a run under Node), compare.py (against a native run)
```

The framework itself stays the authority on what a document means:
`scenario-document validate <doc.yaml>` runs the real validator and
`scenario-document export <doc.yaml>` builds the wheelhouse the old editor's
*Export* built. The browser validates only what the schema says.

## Coordinates

Everything the map view draws is in **CARLA world
coordinates** (left-handed, x≈East, y≈South, yaw in degrees, clockwise seen
from above). The Lanelet2 `.osm` is read in the browser:

```
mgrs_offset = MGRS(forward(geo origin of the .xodr geoReference))   # UTM mod 100 km
carla_x =  (local_x - mgrs_offset.x)
carla_y = -(local_y - mgrs_offset.y)
```

For a `+proj=tmerc +lat_0=0 +lon_0=<CM> +k=0.9996 +x_0=X0 +y_0=Y0` geoReference
(what the converter writes) the offset is
`((-X0) mod 100000, (-Y0) mod 100000)`; in general the geo origin is the
tmerc false origin (`coordinate/projection.py::_tmerc_frame_origin`) and the
offset is its UTM coordinates modulo 100 km. When a node has no
`local_x`/`local_y`, use UTM(lat, lon) modulo 100 km. Without an `.xodr` the
offset is (0, 0), as it is for a map whose `map_projector_info.yaml` says
`projector_type: Local` (CARLA's towns): its local tags are in the OpenDRIVE's
own frame.

Test vectors (nishishinjuku, from the framework):
`mgrs_offset = (81655.730002272, 50137.430248167366)`;
lanelet 183 s=0 → see `web_editor/app/test/coord_vectors.json`.
