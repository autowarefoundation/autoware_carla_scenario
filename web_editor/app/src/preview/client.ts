// The main thread's handle on the preview worker.

import { outcomeOf, type PreviewOutcome } from "./types";
import type { WorkerRequest, WorkerResponse } from "./worker";

/** Where the site serves the preview's bundle: `wheels/` beside index.html. */
export function wheelsUrl(base: string = document.baseURI): string {
  return new URL("wheels/", base).href;
}

export class PreviewClient {
  private worker: Worker;
  private nextId = 1;

  constructor(private readonly wheels: string = wheelsUrl()) {
    this.worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
  }

  /** Run *document* (its YAML) on the map; *progress* hears what it is doing. */
  run(
    document: string,
    map: { osm: ArrayBuffer; xodr: string },
    progress: (message: string) => void = () => {},
  ): Promise<PreviewOutcome> {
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
        if (m.type === "ok") resolve(outcomeOf(m.result, m.recording, m.log));
        else reject(new Error(m.message));
      };
      const onError = (ev: ErrorEvent) => {
        done();
        reject(new Error(ev.message || "the preview worker failed"));
      };
      w.addEventListener("message", onMessage);
      w.addEventListener("error", onError);
      // A copy of the .osm: the editor keeps its own.
      const osm = map.osm.slice(0);
      w.postMessage(
        {
          type: "run",
          id,
          wheels: this.wheels,
          document,
          osm,
          xodr: map.xodr,
        } satisfies WorkerRequest,
        [osm],
      );
    });
  }

  dispose(): void {
    this.worker.terminate();
  }
}
