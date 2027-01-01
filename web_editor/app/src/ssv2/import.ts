// Import scenario_simulator_v2 scenarios: the framework's converter
// (autoware_carla_scenario.ssv2) runs in the preview's worker, on the open
// draft's map, every scenario of a drop or a folder in one call, and each
// document it writes opens as a draft. The worker keeps the map it read for
// the next import on it. What it said of each scenario is kept for the
// report dialog (ui/Ssv2Report.tsx).

import { BUILTIN_MAPS, builtinFor, type LoadedMap, sourceKey } from "../map/maps";
import { normaliseDocument } from "../model/doc";
import { loadYaml } from "../model/yaml";
import type { Ssv2Diagnostic, Ssv2Result } from "../preview/client";
import { preview } from "../preview/controller";
import { app, createDraft, toast } from "../state/app";
import { createStore } from "../state/createStore";
import { ssv2Batch, type TextFile } from "./files";

/** What an import said of each scenario: its error, or, by document, what
 *  the conversion said. */
export interface Ssv2Report {
  scenarios: Ssv2ScenarioReport[];
  /** What the import left out before converting (a folder's files of one
   *  name). */
  notes: string[];
}

export interface Ssv2ScenarioReport {
  scenario: string;
  /** Why it was not converted; null when it was. */
  error: string | null;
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

/** The report of *results*, each document opened with *open* (which
 *  returns its id and title) in the order converted. Pure, so the tests run
 *  it without a worker. */
export function ssv2Report(
  results: Ssv2Result[],
  open: (document: string) => { id: string; title: string },
  notes: string[] = [],
): Ssv2Report {
  return {
    notes,
    scenarios: results.map((r) => ({
      scenario: r.scenario,
      error: r.error ?? null,
      documents: (r.conversions ?? []).map((c) => ({
        ...open(c.document),
        diagnostics: c.diagnostics,
      })),
    })),
  };
}

/** Convert the scenario_simulator_v2 scenarios among *files* -- a drop or a
 *  folder -- in one call on the open draft's map; whether there were any.
 *  *notes* (what was left out before) go into the report. */
export async function importSsv2(files: TextFile[], notes: string[] = []): Promise<boolean> {
  // What was left out before, with a message the import stops on.
  const noted = (text: string) => (notes.length ? `${text}. ${notes.join("; ")}` : text);
  let found: ReturnType<typeof ssv2Batch>;
  try {
    found = ssv2Batch(files);
  } catch (e) {
    toast(
      noted(e instanceof Error ? e.message : String(e)),
      "error",
      notes.length ? 12000 : undefined,
    );
    return true;
  }
  if (!found) return false;
  const one = found.jobs.length === 1;
  const what = one ? found.jobs[0].scenario : `${found.jobs.length} scenarios`;
  const { map } = app.get();
  if (!map?.xodr) {
    toast(
      noted(
        `${what}: scenario_simulator_v2 ${one ? "scenario" : "scenarios"}: load the map ` +
          `${one ? "its" : "their"} lanelet ids are on (the .osm and its .xodr) first, ` +
          `then drop ${one ? "it" : "them"} again`,
      ),
      "error",
      notes.length ? 12000 : 9000,
    );
    return true;
  }
  ssv2Store.set({ status: "Starting the converter…" });
  try {
    const results = await preview
      .client()
      .importSsv2(
        Object.fromEntries(found.files.map((f) => [f.name, f.text])),
        found.jobs,
        { osm: map.osm, xodr: map.xodr, projector: map.projector },
        mapBlock(map),
        sourceKey(map.source),
        (status) => ssv2Store.set({ status }),
      );
    const report = ssv2Report(
      results,
      (text) => {
        const doc = normaliseDocument(loadYaml(text));
        createDraft(doc, map.source);
        return { id: doc.id, title: doc.title || doc.id };
      },
      notes,
    );
    if (report.scenarios.some((s) => s.documents.length)) app.set({ draftsOpen: false });
    ssv2Store.set({ status: null, report });
  } catch (e) {
    ssv2Store.set({ status: null });
    toast(noted(`${what}: ${e instanceof Error ? e.message : String(e)}`), "error", 12000);
  }
  return true;
}
