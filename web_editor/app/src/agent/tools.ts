// The tools a coding agent calls through the editor bridge (#3635,
// autoware_carla_scenario.agent.editor_bridge, which lists them): each runs
// here, on the editor's document, map and preview.

import type { Lanelet, LaneletMap, Point } from "../map/osm";
import { laneletsAt } from "../map/osm";
import type { Issue } from "../model/validate";
import { dumpDocumentYaml, loadDocumentYaml } from "../model/yaml";
import { preview } from "../preview/controller";
import type { PreviewOutcome } from "../preview/types";
import { app, previewStore, replaceDocument, runValidation } from "../state/app";
import { recordEdit, summarise } from "./changes";

/** Who is editing, for the editor's notices (set by the bridge). */
let agentLabel = () => "The agent";
export function setAgentLabel(label: () => string): void {
  agentLabel = label;
}

export type ToolArgs = Record<string, unknown>;
export type Tool = (args: ToolArgs) => Promise<unknown>;

function issuesOf(issues: Issue[]) {
  return issues.map((i) => ({ level: i.level, path: i.path, message: i.message }));
}

function requireMap(): LaneletMap {
  const map = app.get().map;
  if (!map) throw new Error("No map is loaded in the editor.");
  return map.lanelets;
}

function numberArg(args: ToolArgs, key: string, fallback?: number): number {
  const v = args[key] ?? fallback;
  if (typeof v !== "number" || !Number.isFinite(v)) throw new Error(`'${key}' must be a number`);
  return v;
}

const round = (x: number) => Math.round(x * 1000) / 1000;
const point = (p: Point | undefined) => (p ? [round(p[0]), round(p[1])] : null);

/** Lanelets each lanelet is a successor of. */
function predecessors(map: LaneletMap): Map<number, number[]> {
  const out = new Map<number, number[]>();
  for (const l of Object.values(map.lanelets))
    for (const s of l.successors) out.set(s, [...(out.get(s) ?? []), l.id]);
  return out;
}

export function describeLanelet(l: Lanelet, preds: number[]) {
  return {
    id: l.id,
    length_m: round(l.length),
    speed_limit_mps: l.speed_limit_mps,
    subtype: l.subtype,
    turn_direction: l.turn_direction,
    successors: l.successors,
    predecessors: preds,
    left_lanelet: l.left_lanelet,
    right_lanelet: l.right_lanelet,
    start: point(l.centerline[0]),
    end: point(l.centerline[l.centerline.length - 1]),
  };
}

/** The nearest point of *line* to (x, y): its distance, and how far along
 *  the line it is (s, m). */
export function nearestOnLine(line: Point[], x: number, y: number): { d: number; s: number } {
  let best = { d: Number.POSITIVE_INFINITY, s: 0 };
  let along = 0;
  for (let i = 1; i < line.length; i++) {
    const [ax, ay] = line[i - 1];
    const [bx, by] = line[i];
    const dx = bx - ax;
    const dy = by - ay;
    const len2 = dx * dx + dy * dy;
    const t = len2 > 0 ? Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / len2)) : 0;
    const px = ax + t * dx;
    const py = ay + t * dy;
    const d = Math.hypot(x - px, y - py);
    const len = Math.sqrt(len2);
    if (d < best.d) best = { d, s: along + t * len };
    along += len;
  }
  return best;
}

export function findLanelets(map: LaneletMap, x: number, y: number, radius: number) {
  const inside = new Set(laneletsAt(map, x, y).map((l) => l.id));
  const hits: { id: number; distance_m: number; s_m: number; length_m: number }[] = [];
  for (const l of Object.values(map.lanelets)) {
    const [x0, y0, x1, y1] = l.bbox;
    if (x < x0 - radius || x > x1 + radius || y < y0 - radius || y > y1 + radius) continue;
    const near = nearestOnLine(l.centerline, x, y);
    const distance = inside.has(l.id) ? 0 : near.d;
    if (distance <= radius)
      hits.push({
        id: l.id,
        distance_m: round(distance),
        s_m: round(near.s),
        length_m: round(l.length),
      });
  }
  return hits.sort((a, b) => a.distance_m - b.distance_m).slice(0, 50);
}

/** Scroll the preview pane (the Rerun viewer) into view, once it is drawn. */
function showPreview(): void {
  if (typeof document === "undefined") return;
  setTimeout(
    () =>
      document
        .querySelector(".preview-pane")
        ?.scrollIntoView({ block: "start", behavior: "smooth" }),
    100,
  );
}

/** How much of a failed run's log the agent gets. */
const RUN_LOG_LINES = 40;

/** What `run_preview` answers for *outcome*. */
export function previewAnswer(outcome: PreviewOutcome) {
  return {
    passed: outcome.passed,
    message: outcome.message,
    simulated_seconds: outcome.elapsed,
    conditions: outcome.statuses.map((c) => ({
      label: c.label,
      role: c.role,
      satisfied: c.satisfied,
      message: c.message,
    })),
    // The run could not run: only its log says why.
    ...(outcome.passed === null
      ? { log: outcome.log.split("\n").slice(-RUN_LOG_LINES).join("\n") }
      : {}),
  };
}

export const TOOLS: Record<string, Tool> = {
  async get_scenario() {
    const { doc, map, selection } = app.get();
    if (!doc) throw new Error("No scenario is open in the editor.");
    return {
      yaml: dumpDocumentYaml(doc),
      issues: issuesOf(runValidation()),
      map: map
        ? {
            name: map.name,
            lanelets: Object.keys(map.lanelets.lanelets).length,
            // Without it the preview cannot run, and positions lack its offset.
            opendrive: map.xodr !== null,
          }
        : null,
      selection,
    };
  },

  async set_scenario(args) {
    if (typeof args.yaml !== "string") throw new Error("'yaml' must be the document, a string");
    const before = app.get().doc;
    if (!before) throw new Error("No scenario is open in the editor.");
    let next: ReturnType<typeof loadDocumentYaml>;
    try {
      next = loadDocumentYaml(args.yaml);
    } catch (e) {
      throw new Error(`The document does not parse: ${e instanceof Error ? e.message : e}`);
    }
    replaceDocument(next);
    const after = app.get().doc ?? next;
    const edit = recordEdit(agentLabel(), before, after, dumpDocumentYaml);
    return { changed: summarise(edit.changes), issues: issuesOf(runValidation()) };
  },

  async validate() {
    if (!app.get().doc) throw new Error("No scenario is open in the editor.");
    return { issues: issuesOf(runValidation()) };
  },

  async run_preview() {
    if (!app.get().doc) throw new Error("No scenario is open in the editor.");
    if (!app.get().previewOpen) app.set({ previewOpen: true });
    const running = preview.run();
    showPreview();
    await running;
    // The replay: bring the Rerun viewer into view once the run is in it.
    showPreview();
    const { status, outcome, message } = previewStore.get();
    if (status !== "ready" || !outcome) throw new Error(message ?? "The preview did not run.");
    return previewAnswer(outcome);
  },

  async describe_lanelets(args) {
    const map = requireMap();
    const ids = args.ids;
    if (!Array.isArray(ids)) throw new Error("'ids' must be a list of lanelet ids");
    const preds = predecessors(map);
    return ids.map((id) => {
      const l = map.lanelets[Number(id)];
      return l ? describeLanelet(l, preds.get(l.id) ?? []) : { id, error: "no such lanelet" };
    });
  },

  async find_lanelets(args) {
    const map = requireMap();
    return findLanelets(
      map,
      numberArg(args, "x"),
      numberArg(args, "y"),
      numberArg(args, "radius_m", 0),
    );
  },
};
