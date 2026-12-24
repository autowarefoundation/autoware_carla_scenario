import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { saveUserMap } from "../src/map/maps";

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
    const osm = new TextEncoder().encode("<osm/>").buffer as ArrayBuffer;
    const key = await saveUserMap("my map.osm", osm, osm);
    expect(key).toMatch(/^my_map\.osm-/);
    expect(await (stored[0].osm as Blob).text()).toBe("<osm/>");
    expect(await (stored[0].xodr as Blob).text()).toBe("<osm/>");
    await saveUserMap("my map.osm", osm, null);
    expect(stored[1].xodr).toBeNull();
  });

  it("rejects when the browser refuses the write, instead of never settling", async () => {
    vi.stubGlobal("indexedDB", fakeIndexedDb(new Error("the value is too large"), stored));
    await expect(saveUserMap("m.osm", new ArrayBuffer(1), null)).rejects.toThrow("too large");
  });
});
