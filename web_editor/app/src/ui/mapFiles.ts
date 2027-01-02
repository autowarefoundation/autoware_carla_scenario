// The map files the user picks or drops, as the open draft's map.

import { PROJECTOR_FILE } from "../map/coords";
import { saveUserMap } from "../map/maps";
import { app, setDraftMap, toast } from "../state/app";

export function pickFiles(accept: string, multiple: boolean): Promise<File[]> {
  return new Promise((resolve) => {
    const input = document.createElement("input");
    input.type = "file";
    input.accept = accept;
    input.multiple = multiple;
    input.onchange = () => resolve([...(input.files ?? [])]);
    input.click();
  });
}

/** Resolve once the map being loaded is loaded (or failed to). */
export async function waitForMap(): Promise<void> {
  while (app.get().mapStatus) await new Promise((r) => setTimeout(r, 100));
}

/** Use the map among *files*: its .osm, with the .xodr and the
 *  map_projector_info.yaml when they are there. False without an .osm. */
export async function applyMapFiles(files: File[]): Promise<boolean> {
  const osm = files.find((f) => /\.osm(\.gz)?$/i.test(f.name));
  if (!osm) return false;
  const xodr = files.find((f) => /\.xodr(\.gz)?$/i.test(f.name)) ?? null;
  const projector = files.find((f) => f.name === PROJECTOR_FILE);
  let key: string;
  try {
    key = await saveUserMap(
      osm.name.replace(/\.gz$/, ""),
      osm,
      xodr,
      undefined,
      projector ? await projector.text() : null,
    );
  } catch (e) {
    toast(`${osm.name} could not be stored: ${e instanceof Error ? e.message : e}`, "error");
    return true;
  }
  setDraftMap({ kind: "user", key });
  toast(
    `Using ${osm.name}${xodr ? ` + ${xodr.name}` : " (no .xodr: CARLA coordinates without its offset, and no preview until you add it)"}`,
  );
  return true;
}

/** Add the .xodr among *files* to the open draft's map, whose .osm was loaded
 *  without it: the two are stored as one map. False without an .xodr, or
 *  without a map to add it to. */
export async function addXodr(files: File[]): Promise<boolean> {
  const xodr = files.find((f) => /\.xodr(\.gz)?$/i.test(f.name));
  if (!xodr) return false;
  await waitForMap();
  // After a failed load, the map still there is the previous draft's.
  const { draft, map, mapError } = app.get();
  if (!draft || !map || mapError) return false;
  const projector = files.find((f) => f.name === PROJECTOR_FILE);
  let key: string;
  try {
    key = await saveUserMap(
      map.name,
      new Blob([map.osm]),
      xodr,
      undefined,
      projector ? await projector.text() : map.projector,
    );
  } catch (e) {
    toast(`${xodr.name} could not be stored: ${e instanceof Error ? e.message : e}`, "error");
    return true;
  }
  // Storing a city's map takes a moment: the draft open now may be another.
  if (app.get().draft?.id !== draft.id) return true;
  setDraftMap({ kind: "user", key });
  toast(`Using ${map.name} + ${xodr.name}`);
  return true;
}
