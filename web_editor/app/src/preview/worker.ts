// The preview's worker: Pyodide, the framework and its dependencies from the
// site's bundle (<site>/editor/wheels/, web_editor/pyodide/bundle.py), whose
// lock may name a wheel by the URL PyPI or Pyodide's CDN publishes it at,
// and a run of the document on the in-process mini-carla with the STL driver
// as the ego (autoware_carla_scenario.authoring.preview). Off the main thread:
// a run takes seconds to minutes, and loading Python more. What the run
// derives from the map is kept in IndexedDB (derivedCache.ts).

/// <reference lib="webworker" />

import { inflate } from "../map/bytes";
import { PROJECTOR_FILE } from "../map/coords";
import { type BootModule, callBoot } from "./boot";
import { type BundleManifest, pyodideLocation } from "./bundle";
import { DERIVED_BUDGET_BYTES, DerivedCache, type IdbFS } from "./derivedCache";
import bootPy from "./python/boot.py?raw";
import grpcStubPy from "./python/grpc_stub.py?raw";
import type { PreviewResult } from "./types";

export type WorkerRequest =
  | {
      type: "run";
      id: number;
      /** The bundle's URL (`<site>/editor/wheels/`), ending in a slash. */
      wheels: string;
      /** The document as the Scenario IR's YAML. */
      document: string;
      /** The map, as the editor read it (the .osm possibly gzipped). */
      osm: ArrayBuffer;
      xodr: string;
      /** The map's map_projector_info.yaml, if it has one. */
      projector: string | null;
      /** Keep what the run derives from the map in IndexedDB (default:
       *  true). Off for another release's bundle, whose data may differ. */
      cache?: boolean;
      /** Hand back the run's result and trajectory log too, to compare it. */
      returnRun?: boolean;
    }
  | {
      /** Upgrade an exported package to this bundle's framework, in the
       *  worker's file system (boot.upgrade). */
      type: "upgrade";
      id: number;
      wheels: string;
      /** The package's files, by path relative to it. */
      files: Record<string, Uint8Array>;
      /** The release's lock template (lock-template.json). */
      template: string;
    }
  | {
      /** Compare *before* (a run's files) with this worker's last run. */
      type: "compare";
      id: number;
      before: Record<string, string>;
    }
  | {
      /** Convert a scenario_simulator_v2 scenario into documents
       *  (boot.import_ssv2), on the map given. */
      type: "import_ssv2";
      id: number;
      wheels: string;
      /** The scenario's file name and text. */
      name: string;
      scenario: string;
      /** The files it may name besides itself (catalogs, a distribution's
       *  scenario), by file name. */
      others: Record<string, string>;
      osm: ArrayBuffer;
      xodr: string;
      projector: string | null;
      /** The documents' map block: its group and name, or file names. */
      map: Record<string, string>;
    }
  | {
      /** Convert the last run's log again, its lights' labels shown or not. */
      type: "relabel";
      id: number;
      /** The run's trajectory log, in the worker's file system. */
      trajectory: string;
      lightLabels: boolean;
    };

export type WorkerResponse =
  | { type: "progress"; id: number; message: string }
  | {
      type: "ok";
      id: number;
      result: PreviewResult;
      recording: Uint8Array | null;
      log: string;
      /** The run's result and trajectory log, by file name (`returnRun`). */
      run?: Record<string, string>;
    }
  | {
      type: "upgraded";
      id: number;
      /** boot.upgrade's JSON. */
      summary: string;
      /** The added and updated files' new content, by path. */
      files: Record<string, Uint8Array>;
    }
  | { type: "compared"; id: number; comparison: string }
  | {
      type: "imported";
      id: number;
      /** boot.import_ssv2's JSON: the documents and what was said of each. */
      conversions: string;
    }
  | { type: "recording"; id: number; recording: Uint8Array }
  | { type: "error"; id: number; message: string };

/** The part of Pyodide's API the worker uses (`pyodide.mjs` is loaded at run
 *  time from the bundle, so its types are not imported). */
interface PyodideFS extends IdbFS {
  mkdirTree(path: string): void;
  writeFile(path: string, data: string | Uint8Array): void;
  readFile(path: string): Uint8Array;
  readFile(path: string, options: { encoding: "utf8" }): string;
  unlink(path: string): void;
}
interface PyProxyModule extends BootModule {
  setup(): string;
  derived_dir(): string;
}
interface Pyodide {
  FS: PyodideFS;
  loadPackage(names: string[], options?: { messageCallback?: (m: string) => void }): Promise<void>;
  pyimport(name: string): unknown;
  runPython(code: string): unknown;
}
type LoadPyodide = (options: {
  indexURL: string;
  lockFileURL: string;
  packageBaseUrl: string;
  stdout?: (s: string) => void;
  stderr?: (s: string) => void;
}) => Promise<Pyodide>;

const LOG_LINES = 400;
let log: string[] = [];
function record(line: string) {
  log.push(line);
  if (log.length > 2 * LOG_LINES) log = log.slice(-LOG_LINES);
}

let ready: Promise<{ py: Pyodide; boot: PyProxyModule; cache: DerivedCache | null }> | null = null;

/** Python, loaded once from the bundle at *base*. */
async function ensure(base: string, progress: (m: string) => void, cache: boolean) {
  ready ??= start(base, progress, cache);
  try {
    return await ready;
  } catch (e) {
    ready = null; // try again on the next request
    throw e;
  }
}

async function start(base: string, progress: (m: string) => void, keepCache = true) {
  progress("Loading Python (Pyodide)…");
  const manifestRes = await fetch(`${base}bundle.json`);
  if (!manifestRes.ok)
    throw new Error(
      `The preview's Python bundle is not on this site (${base}bundle.json: HTTP ${manifestRes.status}). ` +
        "Build it with web_editor/pyodide/bundle.py (web_editor/DESIGN.md).",
    );
  const manifest = (await manifestRes.json()) as BundleManifest;
  const where = pyodideLocation(base, manifest);
  const { loadPyodide } = (await import(/* @vite-ignore */ `${where.indexURL}pyodide.mjs`)) as {
    loadPyodide: LoadPyodide;
  };
  const py = await loadPyodide({ ...where, stdout: record, stderr: record });
  progress("Installing the framework and its dependencies…");
  await py.loadPackage(manifest.roots, {
    messageCallback: (m) => {
      record(m);
      if (m.startsWith("Loading ")) progress(m);
    },
  });
  py.FS.mkdirTree("/preview/maps");
  py.FS.writeFile("/preview/boot.py", bootPy);
  py.FS.writeFile("/preview/grpc_stub.py", grpcStubPy);
  py.runPython("import sys; sys.path.insert(0, '/preview')");
  const boot = py.pyimport("boot") as PyProxyModule;
  record(`setup: ${boot.setup()}`);
  if (!keepCache) return { py, boot, cache: null };
  progress("Reading the map's cached data…");
  const cache = await DerivedCache.open(py.FS, boot.derived_dir(), record);
  return { py, boot, cache };
}

async function relabel(req: Extract<WorkerRequest, { type: "relabel" }>) {
  if (!ready) throw new Error("no run to convert again");
  const { py, boot } = await ready;
  return py.FS.readFile(callBoot(py, boot, "relabel", req.trajectory, req.lightLabels)).slice();
}

const PROJECTOR_PATH = `/preview/maps/${PROJECTOR_FILE}`;

async function run(req: Extract<WorkerRequest, { type: "run" }>, progress: (m: string) => void) {
  const { py, boot, cache } = await ensure(req.wheels, progress, req.cache ?? true);
  // The last run's save is written before this run changes the directory.
  await cache?.settled();
  log = [];
  py.FS.writeFile("/preview/document.yaml", req.document);
  py.FS.writeFile("/preview/maps/map.xodr", req.xodr);
  py.FS.writeFile("/preview/maps/map.osm", await inflate(req.osm));
  // Beside the .osm, where the framework looks for it; the last run's removed.
  if (req.projector !== null) py.FS.writeFile(PROJECTOR_PATH, req.projector);
  else py.runPython(`import pathlib; pathlib.Path("${PROJECTOR_PATH}").unlink(missing_ok=True)`);
  progress("Running the scenario…");
  const result = JSON.parse(
    callBoot(
      py,
      boot,
      "run",
      "/preview/document.yaml",
      "/preview/maps/map.xodr",
      "/preview/maps/map.osm",
    ),
  ) as PreviewResult;
  const recording = result.recording ? py.FS.readFile(result.recording).slice() : null;
  // Saved while the result is shown; the next run waits for it.
  void cache?.save(() => callBoot(py, boot, "prune_derived", DERIVED_BUDGET_BYTES));
  const files: Record<string, string> = {};
  if (req.returnRun) {
    for (const path of [result.trajectory, resultFile(result)]) {
      if (path) files[path.split("/").pop() as string] = py.FS.readFile(path, { encoding: "utf8" });
    }
  }
  return {
    result,
    recording,
    log: log.slice(-LOG_LINES).join("\n"),
    ...(req.returnRun ? { run: files } : {}),
  };
}

/** The run's `<scenario>_result.json`, if it wrote one. */
function resultFile(result: PreviewResult): string | null {
  const name = result.files.find((f) => f.endsWith("_result.json"));
  return name ? `${result.run_dir}/${name}` : null;
}

/** Remove the directory *path* and everything in it, if it is there. */
function clearDir(py: Pyodide, path: string): void {
  py.runPython(`import shutil; shutil.rmtree(${JSON.stringify(path)}, ignore_errors=True)`);
}

const UPGRADE_DIR = "/upgrade/package";

async function upgrade(
  req: Extract<WorkerRequest, { type: "upgrade" }>,
  progress: (m: string) => void,
) {
  const { py, boot } = await ensure(req.wheels, progress, true);
  clearDir(py, UPGRADE_DIR);
  for (const [path, data] of Object.entries(req.files)) {
    const full = `${UPGRADE_DIR}/${path}`;
    py.FS.mkdirTree(full.slice(0, full.lastIndexOf("/")));
    py.FS.writeFile(full, data);
  }
  progress("Upgrading the package…");
  log = [];
  const summary = callBoot(py, boot, "upgrade", UPGRADE_DIR, req.template);
  const changed = JSON.parse(summary) as { added: string[]; updated: string[] };
  const files: Record<string, Uint8Array> = {};
  for (const path of [...changed.added, ...changed.updated]) {
    files[path] = py.FS.readFile(`${UPGRADE_DIR}/${path}`).slice();
  }
  return { summary, files };
}

async function compare(req: Extract<WorkerRequest, { type: "compare" }>) {
  if (!ready) throw new Error("no run to compare with");
  const { py, boot } = await ready;
  const dir = "/compare/before";
  clearDir(py, dir);
  py.FS.mkdirTree(dir);
  for (const [name, text] of Object.entries(req.before)) {
    if (name.includes("/")) throw new Error(`not a file name: ${name}`);
    py.FS.writeFile(`${dir}/${name}`, text);
  }
  return callBoot(py, boot, "compare", dir, "/preview/run");
}

const IMPORT_DIR = "/import";

async function importSsv2(
  req: Extract<WorkerRequest, { type: "import_ssv2" }>,
  progress: (m: string) => void,
) {
  const { py } = await ensure(req.wheels, progress, true);
  const boot = (await ready)?.boot as PyProxyModule;
  clearDir(py, IMPORT_DIR);
  py.FS.mkdirTree(`${IMPORT_DIR}/others`);
  py.FS.mkdirTree(`${IMPORT_DIR}/maps`);
  for (const name of [req.name, ...Object.keys(req.others)]) {
    if (name.includes("/")) throw new Error(`not a file name: ${name}`);
  }
  for (const [name, text] of Object.entries(req.others)) {
    py.FS.writeFile(`${IMPORT_DIR}/others/${name}`, text);
  }
  py.FS.writeFile(`${IMPORT_DIR}/${req.name}`, req.scenario);
  py.FS.writeFile(`${IMPORT_DIR}/maps/map.osm`, await inflate(req.osm));
  py.FS.writeFile(`${IMPORT_DIR}/maps/map.xodr`, req.xodr);
  if (req.projector !== null)
    py.FS.writeFile(`${IMPORT_DIR}/maps/${PROJECTOR_FILE}`, req.projector);
  progress("Converting the scenario…");
  log = [];
  return callBoot(
    py,
    boot,
    "import_ssv2",
    `${IMPORT_DIR}/${req.name}`,
    `${IMPORT_DIR}/maps/map.osm`,
    `${IMPORT_DIR}/maps/map.xodr`,
    JSON.stringify(req.map),
    `${IMPORT_DIR}/others`,
  );
}

function message(e: unknown): string {
  if (e instanceof Error) return e.message;
  return typeof e === "string" ? e : JSON.stringify(e);
}

self.onmessage = async (ev: MessageEvent<WorkerRequest>) => {
  const req = ev.data;
  const post = (m: WorkerResponse, transfer: Transferable[] = []) =>
    (self as unknown as Worker).postMessage(m, transfer);
  try {
    const progress = (m: string) => post({ type: "progress", id: req.id, message: m });
    if (req.type === "upgrade") {
      const out = await upgrade(req, progress);
      post(
        { type: "upgraded", id: req.id, ...out },
        Object.values(out.files).map((f) => f.buffer as ArrayBuffer),
      );
      return;
    }
    if (req.type === "compare") {
      post({ type: "compared", id: req.id, comparison: await compare(req) });
      return;
    }
    if (req.type === "import_ssv2") {
      post({ type: "imported", id: req.id, conversions: await importSsv2(req, progress) });
      return;
    }
    if (req.type === "relabel") {
      const recording = await relabel(req);
      post({ type: "recording", id: req.id, recording }, [recording.buffer as ArrayBuffer]);
      return;
    }
    const out = await run(req, progress);
    post(
      { type: "ok", id: req.id, ...out },
      out.recording ? [out.recording.buffer as ArrayBuffer] : [],
    );
  } catch (e) {
    post({ type: "error", id: req.id, message: `${message(e)}\n${log.slice(-40).join("\n")}` });
  }
};
