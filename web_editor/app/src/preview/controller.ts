// Drives the preview: runs the document on the map in the worker when asked,
// and marks the outcome stale once the document or the map changes.

import type { LoadedMap } from "../map/maps";
import { sourceKey } from "../map/maps";
import type { ScenarioDocument } from "../model/doc";
import { dumpDocumentYaml } from "../model/yaml";
import { app, previewStore } from "../state/app";
import { PreviewClient } from "./client";

class Controller {
  private client: PreviewClient | null = null;
  private ranDoc: ScenarioDocument | null = null;
  private ranMap: string | null = null;
  private generation = 0;

  /** Open: run the document unless the outcome shown is of it already. */
  async open(): Promise<void> {
    const { doc, map } = app.get();
    if (
      previewStore.get().outcome &&
      doc === this.ranDoc &&
      map &&
      sourceKey(map.source) === this.ranMap
    )
      return;
    await this.run();
  }

  /** Run the current document on the current map. */
  async run(): Promise<void> {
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
    previewStore.set({ status: "running", message: "Starting the preview…", stale: false });
    try {
      this.client ??= new PreviewClient();
      const outcome = await this.client.run(
        dumpDocumentYaml(doc),
        { osm: map.osm, xodr: map.xodr },
        (message) => {
          if (gen === this.generation) previewStore.set({ message });
        },
      );
      if (gen !== this.generation) return;
      this.ranDoc = doc;
      this.ranMap = sourceKey(map.source);
      previewStore.set({ status: "ready", message: null, outcome, stale: false });
    } catch (e) {
      if (gen !== this.generation) return;
      previewStore.set({ status: "error", message: e instanceof Error ? e.message : String(e) });
    }
  }

  /** The document changed: the outcome shown is of an older one. */
  documentChanged(doc: ScenarioDocument): void {
    if (this.ranDoc && doc !== this.ranDoc) previewStore.set({ stale: true });
  }

  mapChanged(map: LoadedMap | null): void {
    if (this.ranMap && map && sourceKey(map.source) !== this.ranMap)
      previewStore.set({ stale: true });
  }

  close(): void {
    // A run in progress goes on in the worker; its outcome is dropped.
    this.generation++;
    if (previewStore.get().status === "running")
      previewStore.set({ status: "idle", message: null });
  }
}

export const preview = new Controller();
