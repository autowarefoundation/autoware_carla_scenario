import { describe, expect, it } from "vitest";
import { IMPORT_DIR, type ImportFS, writeSsv2Import } from "../src/preview/ssv2Import";

function fakeFS() {
  const written: Record<string, string | Uint8Array> = {};
  const dirs: string[] = [];
  const fs: ImportFS = {
    mkdirTree: (path) => dirs.push(path),
    writeFile: (path, data) => {
      written[path] = data;
    },
  };
  return { fs, written, dirs };
}

const request = {
  files: { "a.yaml": "A", "b.xosc": "B", "vehicles.yaml": "V" },
  jobs: [
    { scenario: "a.yaml", others: ["vehicles.yaml"] },
    { scenario: "b.xosc", others: ["vehicles.yaml"] },
  ],
  osm: new Uint8Array([1, 2, 3]),
  xodr: "<OpenDRIVE/>",
  projector: null as string | null,
  map: { group: "nishishinjuku" },
  mapKey: "builtin:nishishinjuku",
};

describe("writeSsv2Import", () => {
  it("writes the batch and the map once, for one call converting every scenario", () => {
    const { fs, written } = fakeFS();
    const args = writeSsv2Import(fs, request);
    expect(args).toEqual([
      `${IMPORT_DIR}/files`,
      JSON.stringify(request.jobs),
      `${IMPORT_DIR}/maps/map.osm`,
      `${IMPORT_DIR}/maps/map.xodr`,
      '{"group":"nishishinjuku"}',
      "builtin:nishishinjuku",
    ]);
    expect(Object.keys(written).sort()).toEqual([
      `${IMPORT_DIR}/files/a.yaml`,
      `${IMPORT_DIR}/files/b.xosc`,
      `${IMPORT_DIR}/files/vehicles.yaml`,
      `${IMPORT_DIR}/maps/map.osm`,
      `${IMPORT_DIR}/maps/map.xodr`,
    ]);
    expect(written[`${IMPORT_DIR}/maps/map.osm`]).toBe(request.osm);
  });

  it("writes the map's projector file beside the .osm", () => {
    const { fs, written } = fakeFS();
    writeSsv2Import(fs, { ...request, projector: "projector_type: Local\n" });
    expect(written[`${IMPORT_DIR}/maps/map_projector_info.yaml`]).toBe("projector_type: Local\n");
  });

  it("writes nothing for a path or a job naming a file not in the batch", () => {
    for (const bad of [
      { ...request, files: { ...request.files, "../x.yaml": "X" } },
      { ...request, jobs: [{ scenario: "missing.yaml", others: [] }] },
      { ...request, jobs: [{ scenario: "a.yaml", others: ["missing.yaml"] }] },
    ]) {
      const { fs, written, dirs } = fakeFS();
      expect(() => writeSsv2Import(fs, bad)).toThrow();
      expect(written).toEqual({});
      expect(dirs).toEqual([]);
    }
  });
});
