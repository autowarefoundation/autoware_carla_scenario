// Runs the preview engine off the main thread, so a slow tick or a large
// map never stalls the editor.

/// <reference lib="webworker" />

import type { PreviewEngine, PreviewLanelet } from "./types";
import { loadPreviewModule } from "./wasm";

export type WorkerRequest =
  | { type: "init"; id: number; xodr: string; lanelets: Record<string, PreviewLanelet> }
  | { type: "load"; id: number; document: unknown; dt: number; seed: number }
  | { type: "step"; id: number; n: number }
  | { type: "seek"; id: number; tick: number }
  | { type: "geometry"; id: number };

export type WorkerResponse =
  | { type: "ok"; id: number; result: string | null }
  | { type: "error"; id: number; message: string };

let engine: PreviewEngine | null = null;
let lanelets: Record<string, PreviewLanelet> = {};

function message(e: unknown): string {
  if (e instanceof Error) return e.message;
  return typeof e === "string" ? e : JSON.stringify(e);
}

async function handle(req: WorkerRequest): Promise<string | null> {
  if (req.type === "init") {
    const mod = await loadPreviewModule();
    engine?.free?.();
    engine = new mod.Preview(req.xodr);
    lanelets = req.lanelets;
    return null;
  }
  if (!engine) throw new Error("The preview has no map yet");
  switch (req.type) {
    case "geometry":
      return engine.map_geometry();
    case "load":
      engine.load(JSON.stringify({ document: req.document, lanelets, dt: req.dt, seed: req.seed }));
      return engine.step(0);
    case "step":
      return engine.step(req.n);
    case "seek":
      engine.reset();
      return engine.step(req.tick);
  }
}

self.onmessage = async (ev: MessageEvent<WorkerRequest>) => {
  const req = ev.data;
  try {
    const result = await handle(req);
    (self as unknown as Worker).postMessage({
      type: "ok",
      id: req.id,
      result,
    } satisfies WorkerResponse);
  } catch (e) {
    (self as unknown as Worker).postMessage({
      type: "error",
      id: req.id,
      message: message(e),
    } satisfies WorkerResponse);
  }
};
