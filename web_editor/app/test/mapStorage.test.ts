import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { loadMap, saveUserMap } from "../src/map/maps";

/** An IndexedDB that keeps what is put, or aborts the write with *refusal*. */
function fakeIndexedDb(refusal: Error | null, stored: Record<string, unknown>[]) {
  return {
    open() {
      const open: Record<string, unknown> = {};
      open.result = {
        transaction() {
          const t: Record<string, unknown> = { error: refusal };
          t.objectStore = () => ({
            put(value: Record<string, unknown>) {
              const req = { result: value.key, error: null };
              queueMicrotask(() => {
                if (refusal) return (t.onabort as () => void)();
                stored.push(value);
                (t.oncomplete as () => void)();
              });
              return req;
            },
          });
          return t;
        },
      };
      queueMicrotask(() => (open.onsuccess as () => void)());
      return open;
    },
  };
}

describe("saveUserMap", () => {
  let stored: Record<string, unknown>[];
  beforeEach(() => {
    stored = [];
  });
  afterEach(() => vi.unstubAllGlobals());

  it("stores the files as Blobs, which no record size limit counts", async () => {
    vi.stubGlobal("indexedDB", fakeIndexedDb(null, stored));
    const osm = new Blob(["<osm/>"]);
    const key = await saveUserMap("my map.osm", osm, osm);
    expect(key).toMatch(/^my_map\.osm-/);
    expect(await (stored[0].osm as Blob).text()).toBe("<osm/>");
    expect(await (stored[0].xodr as Blob).text()).toBe("<osm/>");
    await saveUserMap("my map.osm", osm, null);
    expect(stored[1].xodr).toBeNull();
    expect(stored[1].projector).toBeNull();
    await saveUserMap("my map.osm", osm, null, "k", "projector_type: Local\n");
    expect(stored[2]).toMatchObject({ key: "k", projector: "projector_type: Local\n" });
  });

  it("rejects when the browser refuses the write, instead of never settling", async () => {
    vi.stubGlobal("indexedDB", fakeIndexedDb(new Error("the value is too large"), stored));
    await expect(saveUserMap("m.osm", new Blob(), null)).rejects.toThrow("too large");
  });
});

describe("a map from a URL", () => {
  const OSM = "https://huggingface.co/datasets/o/maps/resolve/r/TownA/lanelet2_map.osm";
  const INFO = OSM.replace("lanelet2_map.osm", "map_projector_info.yaml");
  afterEach(() => vi.unstubAllGlobals());

  /** Load OSM's map from a site whose descriptor answers *info*. */
  async function load(info: () => Response, osm = OSM) {
    vi.stubGlobal("document", { baseURI: "https://site.example/editor/" });
    vi.stubGlobal(
      "Worker",
      class extends EventTarget {
        postMessage({ id, offset }: { id: number; offset: unknown }) {
          queueMicrotask(() =>
            this.dispatchEvent(new MessageEvent("message", { data: { id, map: { offset } } })),
          );
        }
      },
    );
    vi.stubGlobal("fetch", async (url: string) =>
      url.endsWith("/map_projector_info.yaml") ? info() : new Response("<osm/>"),
    );
    return loadMap({ kind: "url", osm });
  }

  it("comes with the descriptor beside it", async () => {
    const fetched = await load(() => new Response("projector_type: Local\n"));
    expect(fetched.projector).toBe("projector_type: Local\n");
    expect((await load(() => new Response("", { status: 404 }))).projector).toBeNull();
  });

  it("fails where the descriptor may be there but could not be read", async () => {
    await expect(load(() => new Response("", { status: 503 }))).rejects.toThrow(INFO);
    const refused = () => {
      throw new TypeError("Failed to fetch");
    };
    await expect(load(refused)).rejects.toThrow("Failed to fetch");
    // Elsewhere, a 404 without CORS headers fails the same way.
    expect((await load(refused, "https://maps.example/a.osm")).projector).toBeNull();
  });
});
