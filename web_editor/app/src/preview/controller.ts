// Drives the preview: runs the document on the map in the worker when asked,
// and marks the outcome stale once the document or the map changes.

import type { LoadedMap } from "../map/maps";
import { sourceKey } from "../map/maps";
import type { ScenarioDocument } from "../model/doc";
import { dumpDocumentYaml } from "../model/yaml";
import { app, edit, onDraftClosed, previewStore, toast } from "../state/app";
import { PreviewClient } from "./client";
import { completeForPreview } from "./complete";
import type { PreviewOutcome } from "./types";
import { shownTime } from "./viewerTime";

class Controller {
  private client_: PreviewClient | null = null;
  private ranDoc: ScenarioDocument | null = null;
  private ranMap: string | null = null;
  private generation = 0;
  /** The run asked for could not start without a map, or without its
   *  OpenDRIVE: it starts once the map has it. */
  private waitingForMap = false;

  /** The worker's client, started if it is not yet: the scenario_simulator_v2
   *  import (ssv2/import.ts) converts in the same Python. */
  client(): PreviewClient {
    this.client_ ??= new PreviewClient();
    return this.client_;
  }

  /** Open: run the document unless the outcome shown is of it already. */
  async open(): Promise<void> {
    // A run already going (one a coding agent asked for) is the one to show.
    if (previewStore.get().status === "running") return;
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
    const { map } = app.get();
    let { doc } = app.get();
    this.waitingForMap = !map?.xodr;
    if (!map || !doc) {
      previewStore.set({ status: "error", message: "Load a map first: the preview runs on it." });
      return;
    }
    if (!map.xodr) {
      previewStore.set({
        status: "error",
        message: `The preview needs the map's OpenDRIVE (.xodr) too: ${map.name} was loaded without it.`,
      });
      return;
    }
    // In the document, not only in the run, so an export has them too; one
    // undo step.
    const added = completeForPreview(structuredClone(doc));
    if (added.length) {
      edit((d) => void completeForPreview(d));
      doc = app.get().doc ?? doc;
      toast(
        `Added to the scenario, as the preview needs it: ${added.join("; ")} (the starter's values)`,
        "info",
        9000,
      );
    }
    const gen = ++this.generation;
    previewStore.set({ status: "running", message: "Starting the preview…", stale: false });
    try {
      const outcome = await this.client().run(
        dumpDocumentYaml(doc),
        { osm: map.osm, xodr: map.xodr, projector: map.projector },
        (message) => {
          if (gen === this.generation) previewStore.set({ message });
        },
      );
      if (gen !== this.generation) return;
      // The framework writes the recording with the lights' labels hidden.
      if (previewStore.get().lightLabels) await this.withLabels(outcome, true);
      if (gen !== this.generation) return;
      this.ranDoc = doc;
      this.ranMap = sourceKey(map.source);
      previewStore.set({ status: "ready", message: null, outcome, stale: false });
    } catch (e) {
      if (gen !== this.generation) return;
      previewStore.set({ status: "error", message: e instanceof Error ? e.message : String(e) });
    }
  }

  /** Show the traffic lights' labels in the recording's 3D view, or hide
   *  them: the run's log converted again, the viewer kept at its time. */
  async setLightLabels(on: boolean): Promise<void> {
    previewStore.set({ lightLabels: on });
    const { outcome, status } = previewStore.get();
    if (!outcome || status === "running") return;
    const gen = this.generation;
    try {
      const next = { ...outcome, viewTime: shownTime() };
      await this.withLabels(next, on);
      if (gen === this.generation && previewStore.get().outcome === outcome)
        previewStore.set({ outcome: next });
    } catch (e) {
      previewStore.set({
        message: `The recording could not be converted again: ${e instanceof Error ? e.message : String(e)}`,
      });
    }
  }

  /** Replace *outcome*'s recording with its log converted again, the lights'
   *  labels shown (*on*) or hidden. */
  private async withLabels(outcome: PreviewOutcome, on: boolean): Promise<void> {
    if (!outcome.trajectory || !this.client_) return;
    outcome.recording = await this.client_.relabel(outcome.trajectory, on);
  }

  /** The document changed: the outcome shown is of an older one. */
  documentChanged(doc: ScenarioDocument): void {
    if (this.ranDoc && doc !== this.ranDoc) previewStore.set({ stale: true });
  }

  mapChanged(map: LoadedMap | null): void {
    if (this.waitingForMap && map?.xodr) {
      void this.run();
      return;
    }
    if (this.ranMap && map && sourceKey(map.source) !== this.ranMap)
      previewStore.set({ stale: true });
  }

  /** Another draft was opened: the run in progress, and the outcome shown,
   *  are of the previous one. Its run goes on in the worker (stopping it
   *  would lose the warm Python runtime); its outcome is dropped. */
  forget(): void {
    this.generation++;
    this.waitingForMap = false;
    this.ranDoc = null;
    this.ranMap = null;
    previewStore.set({ status: "idle", message: null, outcome: null, stale: false });
  }

  close(): void {
    this.waitingForMap = false;
    // A run in progress goes on in the worker; its outcome is dropped.
    this.generation++;
    if (previewStore.get().status === "running")
      previewStore.set({ status: "idle", message: null });
  }
}

export const preview = new Controller();
onDraftClosed(() => preview.forget());
