// The main thread's handle on the preview worker.

import type { ScenarioDocument } from "../model/doc";
import { type Frame, normaliseFrame, type PreviewLanelet } from "./types";
import type { WorkerRequest, WorkerResponse } from "./worker";

type Pending = { resolve: (v: string | null) => void; reject: (e: Error) => void };

// Distributive Omit, so each request keeps its own fields.
type Request = WorkerRequest extends infer R
  ? R extends WorkerRequest
    ? Omit<R, "id">
    : never
  : never;

export class PreviewClient {
  private worker: Worker;
  private nextId = 1;
  private pending = new Map<number, Pending>();

  constructor() {
    this.worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
    this.worker.onmessage = (ev: MessageEvent<WorkerResponse>) => {
      const p = this.pending.get(ev.data.id);
      if (!p) return;
      this.pending.delete(ev.data.id);
      if (ev.data.type === "ok") p.resolve(ev.data.result);
      else p.reject(new Error(ev.data.message));
    };
    this.worker.onerror = (ev) => {
      for (const p of this.pending.values())
        p.reject(new Error(ev.message || "preview worker failed"));
      this.pending.clear();
    };
  }

  private call(req: Request): Promise<string | null> {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ ...req, id });
    });
  }

  async init(xodr: string, lanelets: Record<string, PreviewLanelet>): Promise<void> {
    await this.call({ type: "init", xodr, lanelets });
  }

  async load(document: ScenarioDocument, dt: number, seed = 0): Promise<Frame> {
    return normaliseFrame((await this.call({ type: "load", document, dt, seed }))!);
  }

  async step(n: number): Promise<Frame> {
    return normaliseFrame((await this.call({ type: "step", n }))!);
  }

  async seek(tick: number): Promise<Frame> {
    return normaliseFrame((await this.call({ type: "seek", tick }))!);
  }

  async geometry(): Promise<string> {
    return (await this.call({ type: "geometry" })) ?? "{}";
  }

  dispose(): void {
    this.worker.terminate();
  }
}
