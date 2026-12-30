import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it, vi } from "vitest";
import type { RunComparison, UpgradeOutcome } from "../src/preview/client";
import {
  crc32,
  type DirectoryHandle,
  fromFileList,
  skipped,
  writeToFolder,
  zip,
} from "../src/upgrade/folder";
import {
  documentMap,
  type PreviewWorker,
  releaseBefore,
  type UpgradeEnvironment,
  UpgradeError,
  upgradeInBrowser,
} from "../src/upgrade/upgrade";

const encode = (s: string) => new TextEncoder().encode(s);
const manifestText = readFileSync(
  new URL("./fixtures/package_manifest.yaml", import.meta.url),
  "utf8",
);
const DOC = "src/my_cut_in_scenario/document.yaml";
const docText = "format_version: 1\nid: my_cut_in\nmap:\n  group: nishishinjuku\n";

function folder(files: Record<string, string> = {}) {
  return {
    name: "my_cut_in_scenario",
    handle: null,
    files: Object.fromEntries(
      Object.entries({
        "scenario/manifest.yaml": manifestText,
        [DOC]: docText,
        ...files,
      }).map(([p, t]) => [p, encode(t)]),
    ),
  };
}

const outcome: UpgradeOutcome = {
  documentFormat: [1, 2],
  framework: ["34.12.0", "34.20.0"],
  added: [],
  updated: [DOC, "uv.lock"],
  removed: [],
  warnings: [],
  files: { [DOC]: encode("format_version: 2\nid: my_cut_in\n"), "uv.lock": encode("lock") },
};

const comparison: RunComparison = {
  before: "/compare/before",
  after: "/preview/run",
  compatible: true,
  breaking: [],
  notes: [],
  max_drift_m: { ego: 0.01 },
};

function environment(overrides: Partial<UpgradeEnvironment> = {}) {
  const workers: { wheels: string; worker: PreviewWorker }[] = [];
  const env: UpgradeEnvironment = {
    worker: (wheels) => {
      const worker: PreviewWorker = {
        run: vi.fn(async () => ({
          passed: true,
          message: "",
          elapsed: 1,
          recording: null,
          trajectory: null,
          log: "",
          run: { "my_cut_in_result.json": "{}" },
        })) as unknown as PreviewWorker["run"],
        upgrade: vi.fn(async () => outcome),
        compare: vi.fn(async () => comparison),
        dispose: vi.fn(),
      };
      workers.push({ wheels, worker });
      return worker;
    },
    wheels: "https://site/34.20.0/editor/wheels/",
    site: "https://site/",
    template: async () => '{"format_version": 1}',
    map: async () => ({ osm: new ArrayBuffer(1), xodr: "<OpenDRIVE/>", projector: null }),
    ...overrides,
  };
  return { env, workers };
}

describe("the package's folder", () => {
  it("skips what runs, builds and environments write", () => {
    expect(skipped("src/pkg/document.yaml")).toBe(false);
    expect(skipped(".git/config")).toBe(true);
    expect(skipped("my_cut_in_wheelhouse/a.whl")).toBe(true);
    expect(skipped("src/pkg.egg-info/PKG-INFO")).toBe(true);
    expect(skipped("outputs/2026/run.json")).toBe(true);
    expect(skipped(".gitignore")).toBe(false);
  });

  it("drops the folder's name from a directory input's paths", async () => {
    const file = (path: string) => ({
      webkitRelativePath: path,
      arrayBuffer: async () => encode(path).buffer as ArrayBuffer,
    });
    const read = await fromFileList([
      file("my_cut_in_scenario/pyproject.toml"),
      file("my_cut_in_scenario/.venv/bin/python"),
      file("my_cut_in_scenario/scenario/manifest.yaml"),
    ]);
    expect(read.name).toBe("my_cut_in_scenario");
    expect(Object.keys(read.files).sort()).toEqual(["pyproject.toml", "scenario/manifest.yaml"]);
  });

  it("zips what unzip reads back", () => {
    expect(crc32(encode("123456789"))).toBe(0xcbf43926);
    const dir = mkdtempSync(join(tmpdir(), "zip-"));
    writeFileSync(join(dir, "a.zip"), zip({ "a/b.txt": encode("hello"), "c.txt": encode("") }));
    let python: string | null = null;
    try {
      python = execFileSync(
        "python3",
        [
          "-c",
          "import sys, zipfile; z = zipfile.ZipFile(sys.argv[1]); assert z.testzip() is None; " +
            "print(sorted((n, z.read(n).decode()) for n in z.namelist()))",
          join(dir, "a.zip"),
        ],
        { encoding: "utf8" },
      );
    } catch (e) {
      if ((e as NodeJS.ErrnoException).code !== "ENOENT") throw e;
    }
    if (python !== null) expect(python.trim()).toBe("[('a/b.txt', 'hello'), ('c.txt', '')]");
  });
});

/** An in-memory directory, as the File System Access API hands one out. */
function memoryDirectory(name: string, tree: Map<string, unknown> = new Map()): DirectoryHandle {
  const notFound = () => new DOMException("not found", "NotFoundError");
  return {
    kind: "directory",
    name,
    values: async function* () {},
    async getDirectoryHandle(n, options) {
      if (!tree.has(n)) {
        if (!options?.create) throw notFound();
        tree.set(n, new Map());
      }
      return memoryDirectory(n, tree.get(n) as Map<string, unknown>);
    },
    async getFileHandle(n, options) {
      if (!tree.has(n) && !options?.create) throw notFound();
      return {
        kind: "file",
        name: n,
        getFile: async () => new File([tree.get(n) as BlobPart], n),
        createWritable: async () => ({
          write: async (data: Uint8Array) => void tree.set(n, new TextDecoder().decode(data)),
          close: async () => {},
        }),
      };
    },
    async removeEntry(n) {
      if (!tree.delete(n)) throw notFound();
    },
    requestPermission: async () => "granted",
  };
}

describe("writing the upgrade back", () => {
  it("writes the changed files and removes the removed ones", async () => {
    const root = new Map<string, unknown>([
      ["old.txt", "x"],
      ["src", new Map([["keep.py", "mine"]])],
    ]);
    await writeToFolder(
      memoryDirectory("pkg", root),
      { "src/pkg/document.yaml": encode("doc"), "uv.lock": encode("lock") },
      ["old.txt", "gone/never.txt"],
    );
    expect(root.get("uv.lock")).toBe("lock");
    expect(root.has("old.txt")).toBe(false);
    const src = root.get("src") as Map<string, unknown>;
    expect(src.get("keep.py")).toBe("mine");
    expect((src.get("pkg") as Map<string, unknown>).get("document.yaml")).toBe("doc");
  });
});

describe("the upgrade in the browser", () => {
  it("runs before on the package's release, upgrades, runs after and compares", async () => {
    const { env, workers } = environment();
    const out = await upgradeInBrowser(folder(), env);
    expect(workers.map((w) => w.wheels)).toEqual([
      "https://site/34.12.0/editor/wheels/",
      "https://site/34.20.0/editor/wheels/",
    ]);
    const [before, after] = workers.map((w) => w.worker);
    expect(before.run).toHaveBeenCalledWith(docText, expect.anything(), expect.any(Function), {
      cache: false,
      returnRun: true,
    });
    expect(before.dispose).toHaveBeenCalled();
    expect(after.upgrade).toHaveBeenCalled();
    // The upgraded document runs after.
    expect(vi.mocked(after.run).mock.calls[0][0]).toBe("format_version: 2\nid: my_cut_in\n");
    expect(after.compare).toHaveBeenCalledWith({ "my_cut_in_result.json": "{}" });
    expect(out.comparison).toBe(comparison);
    expect(out.uncompared).toBeNull();
    expect(after.dispose).toHaveBeenCalled();
  });

  it("upgrades without comparing when the release before cannot run", async () => {
    const { env, workers } = environment();
    const failing = env.worker;
    env.worker = (wheels) => {
      const w = failing(wheels);
      if (wheels.includes("34.12.0"))
        w.run = vi.fn(async () => Promise.reject(new Error("boom\nlog")));
      return w;
    };
    const out = await upgradeInBrowser(folder(), env);
    expect(out.comparison).toBeNull();
    expect(out.uncompared).toBe("The preview on 34.12.0 failed: boom");
    expect(workers[1].worker.upgrade).toHaveBeenCalled();
    expect(workers[1].worker.run).not.toHaveBeenCalled();
  });

  it("does not compare without the scenario's map", async () => {
    const { env, workers } = environment({ map: async () => null });
    const out = await upgradeInBrowser(folder(), env);
    expect(workers).toHaveLength(1);
    expect(out.uncompared).toMatch(/no map/);
  });

  it("needs this release's lock template", async () => {
    const { env } = environment({ template: async () => null });
    await expect(upgradeInBrowser(folder(), env)).rejects.toThrow(UpgradeError);
  });

  it("needs the package's manifest and document", async () => {
    const { env } = environment();
    const f = folder();
    delete f.files[DOC];
    await expect(upgradeInBrowser(f, env)).rejects.toThrow(/document/);
    delete f.files["scenario/manifest.yaml"];
    await expect(upgradeInBrowser(f, env)).rejects.toThrow(/manifest/);
  });

  it("reads the document's map and the release to run before", () => {
    expect(documentMap(docText)).toEqual({ group: "nishishinjuku" });
    expect(documentMap("document:\n  map:\n    group: x\n")).toEqual({ group: "x" });
    const m = {
      scenarioId: "a",
      title: "a",
      distribution: null,
      frameworkVersion: "34.12.0",
      frameworkSource: "version",
      documentPath: null,
      documentFormat: null,
    };
    expect(releaseBefore(m)).toBe("34.12.0");
    expect(releaseBefore({ ...m, frameworkSource: "git" })).toBeNull();
    expect(releaseBefore({ ...m, frameworkVersion: "34.12.0.dev3+gabc" })).toBeNull();
  });
});
