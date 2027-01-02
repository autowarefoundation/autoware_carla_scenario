// Where a draft's map comes from: the sample map shipped with the site, files
// the user picked (kept in IndexedDB so the draft still has them tomorrow),
// or a URL.

import { bytesToText } from "./bytes";
import { mapOffset, PROJECTOR_FILE, xodrGeoReference } from "./coords";
import type { LaneletMap } from "./osm";
import type { MapWorkerRequest } from "./worker";

export type MapSource =
  | { kind: "builtin"; key: string }
  | { kind: "user"; key: string }
  | { kind: "url"; osm: string; xodr?: string };

export interface BuiltinMap {
  key: string;
  title: string;
  osm: string;
  xodr: string;
  /** The document's map.group / file names this map stands for. */
  group: string;
  files: string[];
}

export const BUILTIN_MAPS: BuiltinMap[] = [
  {
    key: "nishishinjuku",
    title: "Nishishinjuku (sample)",
    osm: "maps/nishishinjuku.osm.gz",
    xodr: "maps/nishishinjuku_carla.xodr.gz",
    group: "nishishinjuku",
    files: ["nishishinjuku.osm", "nishishinjuku_carla.xodr"],
  },
];

/** The OpenDRIVE of CARLA's towns, by the name of the folder their Lanelet2 map
 *  is published in: that folder has none, as the roads are CARLA's. */
const TOWN_XODR: Record<string, string> = {
  Town10HD_Opt: "maps/Town10HD_Opt.xodr.gz",
};

/** The OpenDRIVE of the map whose Lanelet2 file is at *osm*, when the site
 *  ships it. */
export function townXodr(osm: string): string | null {
  const folder = osm.split("/").at(-2);
  return (folder && Object.hasOwn(TOWN_XODR, folder) && TOWN_XODR[folder]) || null;
}

export interface LoadedMap {
  source: MapSource;
  name: string;
  lanelets: LaneletMap;
  /** The .osm file's bytes as read (gzipped for the sample map): the preview
   *  writes them for the framework, which reads the map itself. */
  osm: ArrayBuffer;
  xodr: string | null;
  /** The text of the map_projector_info.yaml beside the .osm, if it has one:
   *  the framework reads the map with the projection it names. */
  projector: string | null;
  geoReference: string | null;
}

/** The file name of a path, without its `.gz`: a loaded map's name. */
export function basename(p: unknown): string {
  return typeof p === "string" ? (p.split(/[\\/]/).pop() ?? "").replace(/\.gz$/, "") : "";
}

/** The map a document names, when it is one the site ships. */
export function builtinFor(docMap: Record<string, any> | undefined): BuiltinMap | null {
  if (!docMap) return BUILTIN_MAPS[0];
  const base = (p: unknown) => (typeof p === "string" ? (p.split(/[\\/]/).pop() ?? "") : "");
  for (const m of BUILTIN_MAPS) {
    if (docMap.group === m.group) return m;
    if (m.files.includes(base(docMap.lanelet2_path)) || m.files.includes(base(docMap.xodr_path)))
      return m;
  }
  return null;
}

/** The site's map a run of the document uses, if it is one: a map named by
 *  its source or directory is the document's own, whatever its group. */
export function namedBuiltin(docMap: Record<string, any> | undefined): BuiltinMap | null {
  return docMap?.source || docMap?.directory ? null : builtinFor(docMap);
}

/** The site's map whose lanelet ids the document's are, when *map*, the one
 *  drawn, is another: the same ids are then other roads there. Null when the
 *  drawn map is the named one, or a copy of it by its file name, and when the
 *  document names no map of the site's. */
export function otherThanNamed(
  docMap: Record<string, any> | undefined,
  map: Pick<LoadedMap, "source" | "name">,
): BuiltinMap | null {
  const named = docMap ? namedBuiltin(docMap) : null;
  if (!named || (map.source.kind === "builtin" && map.source.key === named.key)) return null;
  return named.files.includes(map.name) || map.name === named.title ? null : named;
}

export function sourceKey(s: MapSource): string {
  return s.kind === "url" ? `url:${s.osm}|${s.xodr ?? ""}` : `${s.kind}:${s.key}`;
}

// --- IndexedDB: the user's own map files ------------------------------------

/** The files are stored as Blobs: Chromium refuses a record over 127 MiB, a
 *  Blob's bytes not counted, and a city's .osm and .xodr are more. Maps stored
 *  before that are ArrayBuffers. */
interface StoredMap {
  key: string;
  name: string;
  osm: Blob | ArrayBuffer;
  xodr: Blob | ArrayBuffer | null;
  /** Not on maps stored before the editor read it. */
  projector?: string | null;
  savedAt: string;
}

const DB_NAME = "acs-scenario-editor";
const STORE = "maps";

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      req.result.createObjectStore(STORE, { keyPath: "key" });
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function tx<T>(
  mode: IDBTransactionMode,
  fn: (s: IDBObjectStore) => IDBRequest<T>,
): Promise<T> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const t = db.transaction(STORE, mode);
    const req = fn(t.objectStore(STORE));
    t.oncomplete = () => resolve(req.result);
    // Also when the write itself is refused (too large, no space left), which
    // no request reports.
    t.onabort = () => reject(t.error ?? req.error ?? new Error("the browser's storage failed"));
  });
}

export async function saveUserMap(
  name: string,
  osm: Blob,
  xodr: Blob | null,
  key = `${name.replace(/[^\w.-]+/g, "_")}-${Date.now().toString(36)}`,
  projector: string | null = null,
): Promise<string> {
  await tx("readwrite", (s) =>
    s.put({
      key,
      name,
      osm,
      xodr,
      projector,
      savedAt: new Date().toISOString(),
    } satisfies StoredMap),
  );
  return key;
}

async function storedBytes(file: Blob | ArrayBuffer): Promise<ArrayBuffer> {
  return file instanceof Blob ? file.arrayBuffer() : file;
}

/** Whether the map stored under *key* is still in this browser. */
export async function hasUserMap(key: string): Promise<boolean> {
  return (await tx("readonly", (s) => s.count(key))) > 0;
}

/** A stored map, as the Map dialog lists it. */
export interface UserMap {
  key: string;
  name: string;
  savedAt: string;
  /** The preview runs only on a map with its OpenDRIVE. */
  hasXodr: boolean;
}

export async function listUserMaps(): Promise<UserMap[]> {
  try {
    const all = await tx<StoredMap[]>("readonly", (s) => s.getAll() as IDBRequest<StoredMap[]>);
    return all.map(({ key, name, savedAt, xodr }) => ({
      key,
      name,
      savedAt,
      hasXodr: xodr !== null,
    }));
  } catch {
    return [];
  }
}

/** Whether the map stored under *key* was stored without its OpenDRIVE;
 *  false when it is not stored here. */
export async function lacksXodr(key: string): Promise<boolean> {
  const stored = await tx<StoredMap | undefined>(
    "readonly",
    (s) => s.get(key) as IDBRequest<StoredMap | undefined>,
  );
  return stored !== undefined && !stored.xodr;
}

export async function deleteUserMap(key: string): Promise<void> {
  await tx("readwrite", (s) => s.delete(key));
}

// --- Loading -----------------------------------------------------------------

let worker: Worker | null = null;
let nextId = 1;

function parseInWorker(osm: ArrayBuffer, offset: { x: number; y: number }): Promise<LaneletMap> {
  worker ??= new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
  const w = worker;
  const id = nextId++;
  return new Promise((resolve, reject) => {
    const onMessage = (ev: MessageEvent<{ id: number; map?: LaneletMap; error?: string }>) => {
      if (ev.data.id !== id) return;
      w.removeEventListener("message", onMessage);
      if (ev.data.map) resolve(ev.data.map);
      else reject(new Error(ev.data.error ?? "could not read the map"));
    };
    w.addEventListener("message", onMessage);
    w.postMessage({ id, osm, offset } satisfies MapWorkerRequest, [osm]);
  });
}

async function fetchBytes(url: string): Promise<ArrayBuffer> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  return await res.arrayBuffer();
}

/** The descriptor beside the .osm at *osm*, or null when there is none. */
async function fetchProjector(osm: string): Promise<string | null> {
  const url = new URL(PROJECTOR_FILE, new URL(osm, document.baseURI)).href;
  let res: Response;
  try {
    res = await fetch(url);
  } catch (e) {
    // Hugging Face answers any site, a missing file included. Another host
    // may leave the headers that allow it off a 404, which fails the same.
    if (url.startsWith("https://huggingface.co/")) throw e;
    return null;
  }
  if (res.status === 404) return null;
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  return await res.text();
}

export async function loadMap(
  source: MapSource,
  progress: (text: string) => void = () => {},
): Promise<LoadedMap> {
  let osm: ArrayBuffer;
  let xodr: ArrayBuffer | null = null;
  let projector: string | null = null;
  let name: string;
  if (source.kind === "builtin") {
    const m = BUILTIN_MAPS.find((b) => b.key === source.key);
    if (!m) throw new Error(`no built-in map '${source.key}'`);
    name = m.title;
    progress(`Downloading ${m.title}…`);
    [osm, xodr] = await Promise.all([fetchBytes(m.osm), fetchBytes(m.xodr)]);
  } else if (source.kind === "user") {
    const stored = await tx<StoredMap | undefined>(
      "readonly",
      (s) => s.get(source.key) as IDBRequest<StoredMap | undefined>,
    );
    if (!stored)
      throw new Error(
        "This draft's map files are no longer stored in this browser; load them again.",
      );
    name = stored.name;
    projector = stored.projector ?? null;
    [osm, xodr] = await Promise.all([
      storedBytes(stored.osm),
      stored.xodr && storedBytes(stored.xodr),
    ]);
  } else {
    name = source.osm.split("/").pop() ?? source.osm;
    progress(`Downloading ${name}…`);
    const xodrUrl = source.xodr ?? townXodr(source.osm);
    [osm, xodr, projector] = await Promise.all([
      fetchBytes(source.osm),
      xodrUrl ? fetchBytes(xodrUrl) : null,
      fetchProjector(source.osm),
    ]);
  }
  progress("Reading the OpenDRIVE header…");
  const xodrText = xodr ? await bytesToText(xodr) : null;
  const geoReference = xodrText ? xodrGeoReference(xodrText) : null;
  progress("Building lanelets…");
  // A copy goes to the worker, which takes the buffer it is given.
  const lanelets = await parseInWorker(osm.slice(0), mapOffset(geoReference, projector));
  return { source, name, lanelets, osm, xodr: xodrText, projector, geoReference };
}
