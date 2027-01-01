// The main thread's handle on the preview worker.

import type { Ssv2Job } from "../ssv2/files";
import { outcomeOf, type PreviewOutcome } from "./types";
import type { WorkerRequest, WorkerResponse } from "./worker";

/** Where the site serves the preview's bundle: `wheels/` beside index.html. */
export function wheelsUrl(base: string = document.baseURI): string {
  return new URL("wheels/", base).href;
}

/** A map's files, as the preview runs on them. */
export interface PreviewMap {
  osm: ArrayBuffer;
  xodr: string;
  /** Its map_projector_info.yaml, or null when it has none. */
  projector: string | null;
}

/** A request without its id, which the client assigns. */
type Request = WorkerRequest extends infer R ? (R extends unknown ? Omit<R, "id"> : never) : never;

/** What boot.upgrade reports, and the changed files' new content. */
export interface UpgradeOutcome {
  documentFormat: [number, number];
  framework: [string | null, string | null];
  added: string[];
  updated: string[];
  removed: string[];
  warnings: string[];
  files: Record<string, Uint8Array>;
}

/** compare_runs' RunComparison, as JSON. */
export interface RunComparison {
  before: string;
  after: string;
  compatible: boolean;
  breaking: string[];
  notes: string[];
  max_drift_m: Record<string, number>;
}

/** What the conversion of a scenario_simulator_v2 scenario said. */
export interface Ssv2Diagnostic {
  severity: "info" | "warning" | "error";
  /** Where in the scenario (or `document/...`, the validator's). */
  path: string;
  message: string;
}

/** One document a scenario_simulator_v2 scenario converted to. */
export interface Ssv2Conversion {
  /** The document, as the Scenario IR's YAML. */
  document: string;
  diagnostics: Ssv2Diagnostic[];
}

/** What one scenario of an import converted to, or why it did not. */
export interface Ssv2Result {
  /** The scenario's file name. */
  scenario: string;
  conversions?: Ssv2Conversion[];
  error?: string;
}

export class PreviewClient {
  private worker: Worker;
  private nextId = 1;

  constructor(private readonly wheels: string = wheelsUrl()) {
    this.worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
  }

  /** Send *request*; resolve with the worker's answer to it. */
  private ask(
    request: Request,
    transfer: Transferable[] = [],
    progress: (message: string) => void = () => {},
  ): Promise<WorkerResponse> {
    const id = this.nextId++;
    const w = this.worker;
    return new Promise((resolve, reject) => {
      const done = () => {
        w.removeEventListener("message", onMessage);
        w.removeEventListener("error", onError);
      };
      const onMessage = (ev: MessageEvent<WorkerResponse>) => {
        const m = ev.data;
        if (m.id !== id) return;
        if (m.type === "progress") {
          progress(m.message);
          return;
        }
        done();
        if (m.type === "error") reject(new Error(m.message));
        else resolve(m);
      };
      const onError = (ev: ErrorEvent) => {
        done();
        reject(new Error(ev.message || "the preview worker failed"));
      };
      w.addEventListener("message", onMessage);
      w.addEventListener("error", onError);
      w.postMessage({ ...request, id } as WorkerRequest, transfer);
    });
  }

  /** Run *document* (its YAML) on the map; *progress* hears what it is doing. */
  async run(
    document: string,
    map: PreviewMap,
    progress: (message: string) => void = () => {},
    options: { cache?: boolean; returnRun?: boolean } = {},
  ): Promise<PreviewOutcome & { run?: Record<string, string> }> {
    // A copy of the .osm: the editor keeps its own.
    const osm = map.osm.slice(0);
    const m = await this.ask(
      {
        type: "run",
        wheels: this.wheels,
        document,
        osm,
        xodr: map.xodr,
        projector: map.projector,
        ...options,
      },
      [osm],
      progress,
    );
    if (m.type !== "ok") throw new Error(`unexpected answer ${m.type}`);
    return { ...outcomeOf(m.result, m.recording, m.log), ...(m.run ? { run: m.run } : {}) };
  }

  /** The last run's recording again, from its *trajectory* log, with the
   *  traffic lights' labels shown in the 3D view or hidden. */
  async relabel(trajectory: string, lightLabels: boolean): Promise<Uint8Array> {
    const m = await this.ask({ type: "relabel", trajectory, lightLabels });
    if (m.type !== "recording") throw new Error(`unexpected answer ${m.type}`);
    return m.recording;
  }

  /** Upgrade the exported package *files* (by path) to this bundle's
   *  framework, locking it from *template*. */
  async upgrade(
    files: Record<string, Uint8Array>,
    template: string,
    progress: (message: string) => void = () => {},
  ): Promise<UpgradeOutcome> {
    const m = await this.ask(
      { type: "upgrade", wheels: this.wheels, files, template },
      [],
      progress,
    );
    if (m.type !== "upgraded") throw new Error(`unexpected answer ${m.type}`);
    const s = JSON.parse(m.summary);
    return {
      documentFormat: s.document_format,
      framework: s.framework,
      added: s.added,
      updated: s.updated,
      removed: s.removed,
      warnings: s.warnings,
      files: m.files,
    };
  }

  /** Compare *before* (a run's result and trajectory log, by file name)
   *  with this worker's last run. */
  async compare(before: Record<string, string>): Promise<RunComparison> {
    const m = await this.ask({ type: "compare", before });
    if (m.type !== "compared") throw new Error(`unexpected answer ${m.type}`);
    return JSON.parse(m.comparison) as RunComparison;
  }

  /** Convert the scenario_simulator_v2 scenarios *jobs* name, among *files*
   *  (by file name), into documents on *map*, in one call: the map is read
   *  once, and kept by *mapKey* (the editor's key for it) and its content
   *  for the next import. *mapBlock* is the map's block in the documents.
   *  One result per job, in order; a scenario that failed is its own. */
  async importSsv2(
    files: Record<string, string>,
    jobs: Ssv2Job[],
    map: PreviewMap,
    mapBlock: Record<string, string>,
    mapKey: string,
    progress: (message: string) => void = () => {},
  ): Promise<Ssv2Result[]> {
    const osm = map.osm.slice(0);
    const m = await this.ask(
      {
        type: "import_ssv2",
        wheels: this.wheels,
        files,
        jobs,
        osm,
        xodr: map.xodr,
        projector: map.projector,
        map: mapBlock,
        mapKey,
      },
      [osm],
      progress,
    );
    if (m.type !== "imported") throw new Error(`unexpected answer ${m.type}`);
    return JSON.parse(m.conversions) as Ssv2Result[];
  }

  dispose(): void {
    this.worker.terminate();
  }
}
