// What opening the editor shows: this release's starter, or after a reload
// the draft the tab had open.

import { afterAll, beforeEach, expect, it, vi } from "vitest";
import { template } from "../src/model/doc";
import { listDrafts, loadDraft } from "../src/state/drafts";

vi.mock("../src/map/maps", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../src/map/maps")>()),
  loadMap: () => new Promise(() => {}),
}));

function storage() {
  const store = new Map<string, string>();
  return {
    getItem: (k: string) => store.get(k) ?? null,
    setItem: (k: string, v: string) => void store.set(k, v),
    removeItem: (k: string) => void store.delete(k),
  };
}

beforeEach(() => vi.stubGlobal("localStorage", storage()));
afterAll(() => vi.unstubAllGlobals());

/** Load the page: a new visit, or a reload of the tab. */
async function visit(reload = false) {
  if (!reload) vi.stubGlobal("sessionStorage", storage());
  vi.stubGlobal("location", { hash: "", pathname: "/", search: "" });
  vi.resetModules();
  const state = await import("../src/state/app");
  await state.boot();
  return state;
}

it("opens the starter again on a new visit, and keeps the edited draft", async () => {
  const first = await visit();
  first.edit((d) => {
    d.title = "mine";
  });
  first.saveNow();
  const mine = first.app.get().draft!.id;

  const reloaded = await visit(true);
  expect(reloaded.app.get().draft?.id).toBe(mine);
  expect(reloaded.app.get().doc?.title).toBe("mine");

  const again = await visit();
  expect(again.app.get().doc?.title).toBe(template("starter").title);
  expect(loadDraft(mine)?.document.title).toBe("mine");
  expect(again.app.get().toast?.text).toContain("Your drafts");
});

it("replaces an untouched starter instead of keeping it", async () => {
  const first = await visit();
  const old = first.app.get().draft!.id;
  const reloaded = await visit(true);
  expect(reloaded.app.get().draft!.id).not.toBe(old);
  expect(reloaded.app.get().toast).toBeNull();
  reloaded.newFromTemplate("starter");
  expect(listDrafts()).toHaveLength(1);
});

it("keeps a starter whose map the user chose", async () => {
  const first = await visit();
  first.setDraftMap({ kind: "url", osm: "https://maps.example/a.osm" });
  const id = first.app.get().draft!.id;
  expect((await visit(true)).app.get().draft?.id).toBe(id);
});
