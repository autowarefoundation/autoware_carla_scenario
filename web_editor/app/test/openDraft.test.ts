// Opening another draft forgets what belonged to the previous one (#3966):
// the agent's change marks and the preview's run.

import { afterAll, beforeEach, describe, expect, it, vi } from "vitest";
import { changeStore, recordEdit } from "../src/agent/changes";
import type { LoadedMap } from "../src/map/maps";
import { template } from "../src/model/doc";
import { dumpDocumentYaml } from "../src/model/yaml";
import type { PreviewOutcome } from "../src/preview/types";
import { app, createDraft, openDraft, previewStore, replaceDocument } from "../src/state/app";

// No map is fetched: a draft's built-in map never finishes loading.
vi.mock("../src/map/maps", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../src/map/maps")>()),
  loadMap: () => new Promise(() => {}),
  lacksXodr: async (key: string) => key === "bare",
}));

// The preview's worker: each run waits until the test finishes it.
const runs: ((o: PreviewOutcome) => void)[] = [];
vi.mock("../src/preview/client", () => ({
  PreviewClient: class {
    run(): Promise<PreviewOutcome> {
      return new Promise((resolve) => runs.push(resolve));
    }
    relabel(): Promise<Uint8Array> {
      return Promise.resolve(new Uint8Array());
    }
  },
}));

const { preview } = await import("../src/preview/controller");

const store = new Map<string, string>();
vi.stubGlobal("localStorage", {
  getItem: (k: string) => store.get(k) ?? null,
  setItem: (k: string, v: string) => void store.set(k, v),
  removeItem: (k: string) => void store.delete(k),
});
afterAll(() => vi.unstubAllGlobals());

const map = {
  name: "test",
  source: { kind: "builtin", key: "test" },
  osm: "<osm/>",
  xodr: "<OpenDRIVE/>",
} as unknown as LoadedMap;

function draft(title: string): string {
  const doc = template("starter");
  doc.title = title;
  createDraft(doc, null);
  const id = app.get().draft?.id;
  if (!id) throw new Error("no draft");
  return id;
}

const outcome = { passed: true } as unknown as PreviewOutcome;

beforeEach(() => {
  store.clear();
  runs.length = 0;
  changeStore.set({ edit: null, open: false });
  previewStore.set({ outcome: null, status: "idle", message: null, stale: false });
});

describe("opening another draft", () => {
  it("clears the agent's change marks of the previous draft", () => {
    draft("A");
    const before = app.get().doc;
    if (!before) throw new Error("no document");
    const next = structuredClone(before);
    next.entities[0].title = "renamed by the agent";
    replaceDocument(next);
    recordEdit("agent", before, app.get().doc ?? next, dumpDocumentYaml);
    changeStore.set({ open: true });
    // The agent's own edit keeps its marks.
    expect(changeStore.get().edit?.ids.size).toBeGreaterThan(0);

    draft("B");
    expect(app.get().doc?.title).toBe("B");
    expect(changeStore.get()).toEqual({ edit: null, open: false });
  });

  it("drops the previous draft's preview run still in flight", async () => {
    draft("A");
    app.set({ map, previewOpen: true });
    const running = preview.run();
    await vi.waitFor(() => expect(runs).toHaveLength(1));
    expect(previewStore.get().status).toBe("running");

    const b = draft("B");
    expect(previewStore.get().status).toBe("idle");
    runs[0](outcome); // A's run ends after B was opened
    await running;
    expect(previewStore.get()).toMatchObject({ status: "idle", outcome: null, stale: false });

    // B's preview runs B, not "already shown".
    expect(openDraft(b)).toBe(true);
    app.set({ map });
    const again = preview.open();
    await vi.waitFor(() => expect(runs).toHaveLength(2));
    runs[1](outcome);
    await again;
    expect(previewStore.get()).toMatchObject({ status: "ready", outcome, stale: false });
  });
});

describe("a map loaded without its OpenDRIVE", () => {
  const open = (key: string, patch: Record<string, unknown> = {}) => {
    app.set({ map: null });
    const doc = template("starter");
    Object.assign(doc.map as object, patch);
    createDraft(doc, { kind: "user", key });
  };
  const source = () => app.get().draft?.mapSource;

  it("gives way to the site's map the document names when the draft is opened", async () => {
    open("bare");
    await vi.waitFor(() => expect(source()).toEqual({ kind: "builtin", key: "nishishinjuku" }));
  });

  it("stays when it has one, or when the map is the document's own", async () => {
    open("whole");
    await new Promise((r) => setTimeout(r, 0));
    expect(source()).toEqual({ kind: "user", key: "whole" });
    open("bare", { directory: "/maps/a" });
    await new Promise((r) => setTimeout(r, 0));
    expect(source()).toEqual({ kind: "user", key: "bare" });
  });

  it("runs the preview once the map has one", async () => {
    draft("A");
    const bare = { ...map, xodr: null };
    app.set({ map: bare });
    await preview.open();
    expect(previewStore.get().status).toBe("error");
    expect(previewStore.get().message).toContain(".xodr");

    preview.mapChanged(bare);
    expect(runs).toHaveLength(0);
    app.set({ map });
    preview.mapChanged(map);
    await vi.waitFor(() => expect(runs).toHaveLength(1));
    runs[0](outcome);
    await vi.waitFor(() => expect(previewStore.get().status).toBe("ready"));
  });

  it("does not run once the preview was closed", async () => {
    draft("A");
    app.set({ map: { ...map, xodr: null } });
    await preview.open();
    preview.close();
    app.set({ map });
    preview.mapChanged(map);
    expect(runs).toHaveLength(0);
  });
});
