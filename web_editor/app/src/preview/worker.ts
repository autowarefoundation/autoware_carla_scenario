// The preview's worker: Pyodide, the framework and its dependencies from the
// site's bundle (<site>/editor/wheels/, web_editor/pyodide/bundle.py), whose
// lock may name a wheel by the URL PyPI or Pyodide's CDN publishes it at,
// and a run of the document on the in-process mini-carla with the STL driver
// as the ego (autoware_carla_scenario.authoring.preview). Off the main thread:
// a run takes seconds to minutes, and loading Python more. What the run
// derives from the map is kept in IndexedDB (derivedCache.ts).

/// <reference lib="webworker" />

import { inflate } from "../map/bytes";
import { type BundleManifest, pyodideLocation } from "./bundle";
import { DERIVED_BUDGET_BYTES, DerivedCache, type IdbFS } from "./derivedCache";
import bootPy from "./python/boot.py?raw";
import grpcStubPy from "./python/grpc_stub.py?raw";
import matplotlibStubPy from "./python/matplotlib_stub.py?raw";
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
    }
  | { type: "recording"; id: number; recording: Uint8Array }
  | { type: "error"; id: number; message: string };

/** The part of Pyodide's API the worker uses (`pyodide.mjs` is loaded at run
 *  time from the bundle, so its types are not imported). */
interface PyodideFS extends IdbFS {
  mkdirTree(path: string): void;
  writeFile(path: string, data: string | Uint8Array): void;
  readFile(path: string): Uint8Array;
  unlink(path: string): void;
}
interface PyProxyModule {
  setup(): string;
  run(document: string, xodr: string, osm: string): string;
  relabel(trajectory: string, lightLabels: boolean): string;
  derived_dir(): string;
  prune_derived(budgetBytes: number): string;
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

async function start(base: string, progress: (m: string) => void) {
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
  py.FS.writeFile("/preview/matplotlib_stub.py", matplotlibStubPy);
  py.runPython("import sys; sys.path.insert(0, '/preview')");
  const boot = py.pyimport("boot") as PyProxyModule;
  record(`setup: ${boot.setup()}`);
  progress("Reading the map's cached data…");
  const cache = await DerivedCache.open(py.FS, boot.derived_dir(), record);
  return { py, boot, cache };
}

async function relabel(req: Extract<WorkerRequest, { type: "relabel" }>) {
  if (!ready) throw new Error("no run to convert again");
  const { py, boot } = await ready;
  return py.FS.readFile(boot.relabel(req.trajectory, req.lightLabels)).slice();
}

async function run(req: Extract<WorkerRequest, { type: "run" }>, progress: (m: string) => void) {
  ready ??= start(req.wheels, progress);
  let env: Awaited<typeof ready>;
  try {
    env = await ready;
  } catch (e) {
    ready = null; // try again on the next run
    throw e;
  }
  const { py, boot, cache } = env;
  // The last run's save is written before this run changes the directory.
  await cache?.settled();
  log = [];
  py.FS.writeFile("/preview/document.yaml", req.document);
  py.FS.writeFile("/preview/maps/map.xodr", req.xodr);
  py.FS.writeFile("/preview/maps/map.osm", await inflate(req.osm));
  progress("Running the scenario…");
  const result = JSON.parse(
    boot.run("/preview/document.yaml", "/preview/maps/map.xodr", "/preview/maps/map.osm"),
  ) as PreviewResult;
  const recording = result.recording ? py.FS.readFile(result.recording).slice() : null;
  // Saved while the result is shown; the next run waits for it.
  void cache?.save(() => boot.prune_derived(DERIVED_BUDGET_BYTES));
  return { result, recording, log: log.slice(-LOG_LINES).join("\n") };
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
    if (req.type === "relabel") {
      const recording = await relabel(req);
      post({ type: "recording", id: req.id, recording }, [recording.buffer as ArrayBuffer]);
      return;
    }
    const out = await run(req, (m) => post({ type: "progress", id: req.id, message: m }));
    post(
      { type: "ok", id: req.id, ...out },
      out.recording ? [out.recording.buffer as ArrayBuffer] : [],
    );
  } catch (e) {
    post({ type: "error", id: req.id, message: `${message(e)}\n${log.slice(-40).join("\n")}` });
  }
};
