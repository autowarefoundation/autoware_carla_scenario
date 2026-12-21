import { afterEach, describe, expect, it, vi } from "vitest";
import { DerivedCache, type IdbFS } from "../src/preview/derivedCache";

/** An Emscripten FS stand-in that records what is done to it. */
function fakeFS(options: { idbfs?: boolean; syncError?: (populate: boolean) => unknown } = {}) {
  const calls: string[] = [];
  const fs: IdbFS = {
    filesystems: options.idbfs === false ? {} : { IDBFS: "IDBFS" },
    mkdirTree: (path) => calls.push(`mkdirTree ${path}`),
    mount: (type, _opts, at) => calls.push(`mount ${String(type)} ${at}`),
    unmount: (at) => calls.push(`unmount ${at}`),
    syncfs: (populate, callback) => {
      calls.push(`syncfs ${populate}`);
      // Asynchronous, as IndexedDB is.
      setTimeout(() => callback(options.syncError?.(populate) ?? null), 0);
    },
  };
  return { fs, calls };
}

describe("DerivedCache", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("mounts IndexedDB on the directory and reads it in", async () => {
    vi.stubGlobal("indexedDB", {});
    const { fs, calls } = fakeFS();
    const cache = await DerivedCache.open(fs, "/home/x/.derived", () => {});
    expect(cache).not.toBeNull();
    expect(calls).toEqual([
      "mkdirTree /home/x/.derived",
      "mount IDBFS /home/x/.derived",
      "syncfs true",
    ]);
  });

  it("prunes, then writes the directory to IndexedDB", async () => {
    vi.stubGlobal("indexedDB", {});
    const { fs, calls } = fakeFS();
    const cache = await DerivedCache.open(fs, "/d", () => {});
    calls.length = 0;
    await cache?.save(() => {
      calls.push("prune");
      return "{}";
    });
    expect(calls).toEqual(["prune", "syncfs false"]);
  });

  it("writes one save after the other", async () => {
    vi.stubGlobal("indexedDB", {});
    const { fs, calls } = fakeFS();
    const cache = await DerivedCache.open(fs, "/d", () => {});
    calls.length = 0;
    const first = cache?.save(() => {
      calls.push("prune 1");
      return "{}";
    });
    const second = cache?.save(() => {
      calls.push("prune 2");
      return "{}";
    });
    await Promise.all([first, second, cache?.settled()]);
    expect(calls).toEqual(["prune 1", "syncfs false", "prune 2", "syncfs false"]);
  });

  it("logs a failed save and does not reject", async () => {
    vi.stubGlobal("indexedDB", {});
    const { fs } = fakeFS({ syncError: (populate) => (populate ? null : "QuotaExceededError") });
    const lines: string[] = [];
    const cache = await DerivedCache.open(fs, "/d", (line) => lines.push(line));
    await expect(cache?.save(() => "{}")).resolves.toBeUndefined();
    expect(lines.at(-1)).toBe("derived cache: not saved (QuotaExceededError)");
  });

  it("stays in memory without IndexedDB", async () => {
    const { fs, calls } = fakeFS();
    const lines: string[] = [];
    expect(await DerivedCache.open(fs, "/d", (line) => lines.push(line))).toBeNull();
    expect(calls).toEqual([]);
    expect(lines).toEqual(["derived cache: no IndexedDB, kept in memory"]);
  });

  it("stays in memory when Pyodide has no IDBFS", async () => {
    vi.stubGlobal("indexedDB", {});
    const { fs, calls } = fakeFS({ idbfs: false });
    expect(await DerivedCache.open(fs, "/d", () => {})).toBeNull();
    expect(calls).toEqual([]);
  });

  it("unmounts and stays in memory when IndexedDB cannot be read", async () => {
    vi.stubGlobal("indexedDB", {});
    const { fs, calls } = fakeFS({ syncError: () => "InvalidStateError" });
    const lines: string[] = [];
    expect(await DerivedCache.open(fs, "/d", (line) => lines.push(line))).toBeNull();
    expect(calls).toEqual(["mkdirTree /d", "mount IDBFS /d", "syncfs true", "unmount /d"]);
    expect(lines).toEqual([
      "derived cache: IndexedDB not used (InvalidStateError), kept in memory",
    ]);
  });
});
