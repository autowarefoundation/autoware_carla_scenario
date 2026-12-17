// Drives the preview: keeps the engine's map and document current, and
// advances the simulation in real time × speed while playing.

import type { LoadedMap } from "../map/maps";
import { sourceKey } from "../map/maps";
import type { ScenarioDocument } from "../model/doc";
import { app, previewStore } from "../state/app";
import { PreviewClient } from "./client";
import { DEFAULT_DT, type Frame, previewLanelets } from "./types";

const MAX_TICKS_PER_FRAME = 40;

class Controller {
  private client: PreviewClient | null = null;
  private mapKey: string | null = null;
  private loadedDoc: ScenarioDocument | null = null;
  private raf = 0;
  private lastTs = 0;
  private acc = 0;
  private busy = false;
  private reloadTimer: ReturnType<typeof setTimeout> | undefined;
  private generation = 0;
  readonly dt = DEFAULT_DT;

  private setFrame(frame: Frame) {
    previewStore.set({ frame });
    if (frame.verdict) this.pause();
  }

  private fail(e: unknown) {
    this.pause();
    previewStore.set({ status: "error", message: e instanceof Error ? e.message : String(e) });
  }

  /** Open: make sure the engine has the map, then load the document. */
  async open(): Promise<void> {
    const { map, doc } = app.get();
    if (!map || !doc) {
      previewStore.set({ status: "error", message: "Load a map first: the preview runs on it." });
      return;
    }
    if (!map.xodr) {
      previewStore.set({
        status: "error",
        message: "The preview needs the map's OpenDRIVE (.xodr) too: load it with the .osm.",
      });
      return;
    }
    const gen = ++this.generation;
    try {
      if (this.mapKey !== sourceKey(map.source) || !this.client) {
        previewStore.set({
          status: "loading",
          message: "Starting the preview engine…",
          frame: null,
        });
        this.client ??= new PreviewClient();
        await this.client.init(map.xodr, previewLanelets(map.lanelets));
        this.mapKey = sourceKey(map.source);
        this.loadedDoc = null;
      }
      if (gen !== this.generation) return;
      await this.load(doc);
    } catch (e) {
      if (gen === this.generation) this.fail(e);
    }
  }

  private async load(doc: ScenarioDocument): Promise<void> {
    if (!this.client) return;
    const wasPlaying = previewStore.get().playing;
    this.pause();
    previewStore.set({ status: "loading", message: "Loading the scenario…" });
    try {
      const frame = await this.client.load(doc, this.dt);
      this.loadedDoc = doc;
      previewStore.set({ status: "ready", message: null, stale: false });
      this.setFrame(frame);
      if (wasPlaying) this.play();
    } catch (e) {
      this.loadedDoc = doc;
      this.fail(e);
    }
  }

  /** The document changed: reload after a pause in the editing. */
  documentChanged(doc: ScenarioDocument): void {
    if (!this.client || doc === this.loadedDoc) return;
    previewStore.set({ stale: true });
    clearTimeout(this.reloadTimer);
    this.reloadTimer = setTimeout(() => {
      const { map } = app.get();
      if (map && this.mapKey !== sourceKey(map.source)) void this.open();
      else void this.load(app.get().doc ?? doc);
    }, 600);
  }

  mapChanged(map: LoadedMap | null): void {
    if (!this.client || !map || this.mapKey === sourceKey(map.source)) return;
    void this.open();
  }

  play(): void {
    const { status, frame } = previewStore.get();
    if (status !== "ready" || this.raf) return;
    if (frame?.verdict) {
      void this.restart(true);
      return;
    }
    previewStore.set({ playing: true });
    this.lastTs = performance.now();
    this.acc = 0;
    const loop = (ts: number) => {
      this.raf = requestAnimationFrame(loop);
      const elapsed = Math.min(0.25, (ts - this.lastTs) / 1000);
      this.lastTs = ts;
      this.acc += elapsed * previewStore.get().speed;
      if (this.busy || !this.client) return;
      const n = Math.min(MAX_TICKS_PER_FRAME, Math.floor(this.acc / this.dt));
      if (n <= 0) return;
      this.acc -= n * this.dt;
      this.busy = true;
      this.client
        .step(n)
        .then((f) => this.setFrame(f))
        .catch((e) => this.fail(e))
        .finally(() => {
          this.busy = false;
        });
    };
    this.raf = requestAnimationFrame(loop);
  }

  pause(): void {
    if (this.raf) cancelAnimationFrame(this.raf);
    this.raf = 0;
    if (previewStore.get().playing) previewStore.set({ playing: false });
  }

  toggle(): void {
    if (previewStore.get().playing) this.pause();
    else this.play();
  }

  async stepOnce(): Promise<void> {
    if (!this.client || previewStore.get().status !== "ready") return;
    this.pause();
    try {
      this.setFrame(await this.client.step(1));
    } catch (e) {
      this.fail(e);
    }
  }

  async restart(thenPlay = false): Promise<void> {
    await this.seek(0);
    if (thenPlay) this.play();
  }

  /** Jump to time t: reset and fast-forward. */
  async seek(t: number): Promise<void> {
    if (!this.client || previewStore.get().status !== "ready") return;
    const wasPlaying = previewStore.get().playing;
    this.pause();
    try {
      this.busy = true;
      this.setFrame(await this.client.seek(Math.max(0, Math.round(t / this.dt))));
    } catch (e) {
      this.fail(e);
    } finally {
      this.busy = false;
    }
    if (wasPlaying && !previewStore.get().frame?.verdict) this.play();
  }

  close(): void {
    this.pause();
    clearTimeout(this.reloadTimer);
    previewStore.set({ frame: null, status: "idle", message: null, stale: false });
  }
}

export const preview = new Controller();
