// Import a scenario_simulator_v2 scenario: the framework's converter
// (autoware_carla_scenario.ssv2) runs in the preview's worker, on the open
// draft's map, and each document it writes opens as a draft. What it said
// of the scenario is kept for the report dialog (ui/Ssv2Report.tsx).

import { BUILTIN_MAPS, builtinFor, type LoadedMap } from "../map/maps";
import { normaliseDocument } from "../model/doc";
import { loadYaml } from "../model/yaml";
import type { Ssv2Diagnostic } from "../preview/client";
import { preview } from "../preview/controller";
import { app, createDraft, toast } from "../state/app";
import { createStore } from "../state/createStore";
import { ssv2Files, type TextFile } from "./files";

/** What one import said, by document. */
export interface Ssv2Report {
  scenario: string;
  documents: { id: string; title: string; diagnostics: Ssv2Diagnostic[] }[];
}

export interface Ssv2State {
  /** Converting: what the worker is doing. */
  status: string | null;
  report: Ssv2Report | null;
}

export const ssv2Store = createStore<Ssv2State>({ status: null, report: null });

/** The documents' map block for *map*: a site's map by its group, the
 *  user's own by its file names, as the editor names them. */
export function mapBlock(map: LoadedMap): Record<string, string> {
  if (map.source.kind === "builtin") {
    const key = map.source.key;
    const builtin = BUILTIN_MAPS.find((m) => m.key === key);
    if (builtin) return { group: builtin.group };
  }
  const named = builtinFor({ lanelet2_path: map.name });
  if (named) return { group: named.group };
  return { lanelet2_path: map.name };
}

/** Convert the scenario_simulator_v2 scenario among *files*; whether there
 *  was one. */
export async function importSsv2(files: TextFile[]): Promise<boolean> {
  let found: ReturnType<typeof ssv2Files>;
  try {
    found = ssv2Files(files);
  } catch (e) {
    toast(e instanceof Error ? e.message : String(e), "error");
    return true;
  }
  if (!found) return false;
  const { map } = app.get();
  if (!map?.xodr) {
    toast(
      `${found.scenario.name} is a scenario_simulator_v2 scenario: load the map its lanelet ids are on ` +
        "(the .osm and its .xodr) first, then drop it again",
      "error",
      9000,
    );
    return true;
  }
  ssv2Store.set({ status: "Starting the converter…" });
  try {
    const others = Object.fromEntries(found.others.map((f) => [f.name, f.text]));
    const conversions = await preview
      .client()
      .importSsv2(
        found.scenario.name,
        found.scenario.text,
        others,
        { osm: map.osm, xodr: map.xodr, projector: map.projector },
        mapBlock(map),
        (status) => ssv2Store.set({ status }),
      );
    const documents: Ssv2Report["documents"] = [];
    for (const c of conversions) {
      const doc = normaliseDocument(loadYaml(c.document));
      createDraft(doc, map.source);
      documents.push({ id: doc.id, title: doc.title || doc.id, diagnostics: c.diagnostics });
    }
    app.set({ draftsOpen: false });
    ssv2Store.set({ status: null, report: { scenario: found.scenario.name, documents } });
  } catch (e) {
    ssv2Store.set({ status: null });
    toast(`${found.scenario.name}: ${e instanceof Error ? e.message : String(e)}`, "error", 12000);
  }
  return true;
}
