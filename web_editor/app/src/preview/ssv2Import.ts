// The worker's side of an ssv2 import: the batch's files and the map written
// into Pyodide's file system, and the arguments of boot.import_ssv2, which
// converts every scenario in one call on the map it keeps between imports
// (autoware_carla_scenario.ssv2.editor). Apart from worker.ts, so the tests
// run it on a fake file system.

import { PROJECTOR_FILE } from "../map/coords";
import type { Ssv2Job } from "../ssv2/files";

export const IMPORT_DIR = "/import";

/** What the import writes with of Pyodide's FS. */
export interface ImportFS {
  mkdirTree(path: string): void;
  writeFile(path: string, data: string | Uint8Array): void;
}

export interface Ssv2ImportFiles {
  /** The batch's OpenSCENARIO files, by file name. */
  files: Record<string, string>;
  jobs: Ssv2Job[];
  /** The .osm, inflated. */
  osm: Uint8Array;
  xodr: string;
  projector: string | null;
  /** The documents' map block. */
  map: Record<string, string>;
  /** The editor's key for the map (`sourceKey`). */
  mapKey: string;
}

/** Write *req*'s files under IMPORT_DIR (removed before by the caller);
 *  boot.import_ssv2's arguments. Throws, writing nothing, on a name that is
 *  not a file name or a job naming a file not in the batch. */
export function writeSsv2Import(fs: ImportFS, req: Ssv2ImportFiles): string[] {
  for (const name of Object.keys(req.files)) {
    if (!name || name.includes("/") || name.includes("\\") || name === "." || name === "..")
      throw new Error(`not a file name: ${name}`);
  }
  for (const job of req.jobs) {
    for (const name of [job.scenario, ...job.others]) {
      if (!Object.hasOwn(req.files, name)) throw new Error(`${name} is not among the files`);
    }
  }
  const files = `${IMPORT_DIR}/files`;
  const maps = `${IMPORT_DIR}/maps`;
  fs.mkdirTree(files);
  fs.mkdirTree(maps);
  for (const [name, text] of Object.entries(req.files)) fs.writeFile(`${files}/${name}`, text);
  fs.writeFile(`${maps}/map.osm`, req.osm);
  fs.writeFile(`${maps}/map.xodr`, req.xodr);
  if (req.projector !== null) fs.writeFile(`${maps}/${PROJECTOR_FILE}`, req.projector);
  return [
    files,
    JSON.stringify(req.jobs),
    `${maps}/map.osm`,
    `${maps}/map.xodr`,
    JSON.stringify(req.map),
    req.mapKey,
  ];
}
