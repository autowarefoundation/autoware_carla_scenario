// The ScenarioDocument as the editor holds it: plain JSON, shaped as the
// framework's `ScenarioDocument.to_yaml_dict()` (authoring/models.py). Only
// the parts the editor reads are typed; everything else -- including keys
// this version of the editor does not know -- is carried through untouched.

import { migrateDocument, unwrapDocument } from "./migrations";
import {
  actionSpec,
  conditionSpec,
  defaultParams,
  type EntityKindValue,
  type Size,
  schema,
} from "./schema";

export type Json = null | boolean | number | string | Json[] | { [key: string]: Json };

export interface ConditionNode {
  id: string;
  type: string;
  params: Record<string, any>;
  children: ConditionNode[];
  searches?: Record<string, any>;
  [key: string]: any;
}

export interface ActionNode {
  id: string;
  type: string;
  title?: string;
  actor?: string | null;
  params: Record<string, any>;
  trigger?: ConditionNode | null;
  phase?: string;
  once?: boolean;
  overrides?: boolean;
  enabled?: boolean | string;
  searches?: Record<string, any>;
  advance_conditions?: { vertex: number; condition: ConditionNode }[];
  [key: string]: any;
}

export interface SValue {
  mode: "fixed" | "derived";
  /** A number, or an expression over the document's parameters (`${spawn_s}`). */
  value: number | string;
  binding?: { type: string; params: Record<string, any> } | null;
}

export interface SpawnSpec {
  mode: "fixed" | "constraint_search" | "derived";
  constraints?: any[];
  binding?: { type: string; params: Record<string, any> } | null;
  lanelet_id: number;
  s: SValue | number;
  t: number;
  /** Radians from the lane's direction, positive anticlockwise. */
  heading: number;
  hidden?: boolean;
  [key: string]: any;
}

export interface Entity {
  id: string;
  /** A kind, or one chosen for each case: `{by, choices: [{kind, vehicle_type?, size?, color?}]}`. */
  kind: EntityKindValue;
  title?: string;
  vehicle_type?: string | { by: string; choices: string[] };
  size?: Size | null;
  initial_speed_kmh?: number | string;
  spawn: SpawnSpec;
  driven_by?: string;
  goal?: { mode?: string; lanelet_id: number; s: number; [key: string]: any } | null;
  color?: string | null;
  /** A pedestrian's: `standing`, a bundled posture (`lying_supine`, ...), or one chosen for each case. */
  posture?: string | { by: string; choices: string[] };
  enabled?: boolean | string;
  [key: string]: any;
}

/** A selector: of `kinds`' entities, those its `where` holds for
 *  (`$candidate` standing for each), one picked each tick by `pick`. */
export interface EntitySelector {
  id: string;
  title?: string;
  kinds?: string[];
  where?: ConditionNode | null;
  pick?: { type?: string; of?: string | null; within_m?: number | null; same_lane?: boolean };
}

/** The ids an entity field may name: the entities', then the selectors'. */
export function entityFieldIds(doc: ScenarioDocument): Set<string> {
  return new Set([...doc.entities.map((e) => e.id), ...(doc.selectors ?? []).map((s) => s.id)]);
}

export interface ScenarioDocument {
  version?: number;
  id: string;
  title?: string;
  description?: string;
  timeout_seconds?: number | string;
  map?: Record<string, any>;
  entities: Entity[];
  actions: ActionNode[];
  /** `invalid` is optional: a document with none leaves it out. */
  assertions: {
    pass: ConditionNode[];
    fail: ConditionNode[];
    invalid?: ConditionNode[];
    [key: string]: any;
  };
  /** Entities picked while the scenario runs, which an entity field may
   *  name as it names an entity (the framework's `EntitySelector`). Edited
   *  in the YAML; the inspector lists them beside the entities. */
  selectors?: EntitySelector[];
  parameters?: any[];
  sweep?: any;
  route?: any;
  gate?: any;
  ui?: { actor_order?: string[]; nodes?: Record<string, { column_hint?: number }> };
  [key: string]: any;
}

/** The three lists of assertions, by the verdict they decide: `invalid`
 * makes the run one that did not test its scenario (a precondition of it did
 * not hold), which a batch and a gate leave out of what they count. */
export const VERDICTS = ["pass", "fail", "invalid"] as const;
export type Verdict = (typeof VERDICTS)[number];

/** The document's conditions of *side* (none for an `invalid` it leaves out). */
export function assertionList(doc: ScenarioDocument, side: Verdict): ConditionNode[] {
  return doc.assertions[side] ?? [];
}

/** The action ids of the ego's departures from its stops (`route.ego_stops`):
 * `ego_stop_<i>_depart`, which a condition may name as it names one of the
 * document's actions, and no action of the document may have
 * (docs/logical_scenarios.md). */
export function egoStopDepartureIds(doc: ScenarioDocument): string[] {
  const stops: unknown = doc.route?.ego_stops;
  return Array.isArray(stops) ? stops.map((_, i) => `ego_stop_${i}_depart`) : [];
}

export function newId(prefix: string): string {
  const bytes = new Uint8Array(4);
  crypto.getRandomValues(bytes);
  return `${prefix}_${[...bytes].map((b) => b.toString(16).padStart(2, "0")).join("")}`;
}

/** Fill the containers a hand-written document may leave out, so the rest
 * of the editor can read them unconditionally. Keeps every other key. */
export function normaliseDocument(input: unknown): ScenarioDocument {
  if (!input || typeof input !== "object" || Array.isArray(input)) {
    throw new Error("A scenario document is a YAML mapping");
  }
  const doc = unwrapDocument(input as Record<string, unknown>);
  // An older format brought to the current one; a newer one refused.
  const out = migrateDocument(doc) as ScenarioDocument;
  if (!Array.isArray(out.entities)) out.entities = [];
  if (!Array.isArray(out.actions)) out.actions = [];
  if (!out.assertions || typeof out.assertions !== "object") {
    out.assertions = { pass: [], fail: [] };
  }
  if (!Array.isArray(out.assertions.pass)) out.assertions.pass = [];
  if (!Array.isArray(out.assertions.fail)) out.assertions.fail = [];
  if (out.assertions.invalid !== undefined && !Array.isArray(out.assertions.invalid)) {
    out.assertions.invalid = [];
  }
  return out;
}

export function template(name: "starter" | "blank"): ScenarioDocument {
  const t = schema.templates[name];
  if (t) return normaliseDocument(structuredClone(t));
  return normaliseDocument({
    version: 1,
    id: "new_scenario",
    title: "New scenario",
    entities: [],
    actions: [],
    assertions: { pass: [], fail: [] },
  });
}

/** Every condition node of a tree, depth first. */
export function walkConditions(
  node: ConditionNode | null | undefined,
  out: ConditionNode[] = [],
): ConditionNode[] {
  if (!node) return out;
  out.push(node);
  for (const c of node.children ?? []) walkConditions(c, out);
  return out;
}

/** Every condition tree root of the document, with where it lives. */
export function conditionRoots(
  doc: ScenarioDocument,
): { root: ConditionNode; owner: string; where: string }[] {
  const out: { root: ConditionNode; owner: string; where: string }[] = [];
  for (const a of doc.actions) {
    if (a.trigger) out.push({ root: a.trigger, owner: a.id, where: "trigger" });
    for (const v of a.advance_conditions ?? []) {
      if (v?.condition) out.push({ root: v.condition, owner: a.id, where: `vertex ${v.vertex}` });
    }
  }
  for (const side of VERDICTS) {
    for (const c of assertionList(doc, side)) out.push({ root: c, owner: side, where: side });
  }
  return out;
}

export function findCondition(
  doc: ScenarioDocument,
  id: string,
): { node: ConditionNode; parent: ConditionNode | null; rootOwner: string } | null {
  for (const { root, owner } of conditionRoots(doc)) {
    const stack: [ConditionNode, ConditionNode | null][] = [[root, null]];
    while (stack.length) {
      const [node, parent] = stack.pop()!;
      if (node.id === id) return { node, parent, rootOwner: owner };
      for (const c of node.children ?? []) stack.push([c, node]);
    }
  }
  return null;
}

export function newCondition(type: string): ConditionNode {
  const spec = conditionSpec(type);
  return {
    id: newId("p"),
    type,
    params: spec ? defaultParams(spec.fields) : {},
    children: [],
    searches: {},
  };
}

export function newAction(type: string, actor: string | null): ActionNode {
  const spec = actionSpec(type);
  const action: ActionNode = {
    id: newId("a"),
    type,
    title: spec?.title ?? type,
    actor: spec?.scope === "environment" ? null : actor,
    params: spec ? defaultParams(spec.fields) : {},
    trigger: null,
    phase: spec?.default_phase ?? "pre_tick",
    once: true,
    overrides: false,
    searches: {},
    advance_conditions: [],
  };
  return action;
}

export function newEntity(doc: ScenarioDocument, kind: string): Entity {
  const base = kind === "ego" ? "ego" : kind === "pedestrian" ? "ped" : "npc";
  let n = 1;
  const ids = new Set(doc.entities.map((e) => e.id));
  let id = kind === "ego" && !ids.has("ego") ? "ego" : `${base}${n}`;
  while (ids.has(id)) id = `${base}${++n}`;
  const models = schema.entity_kinds.default_models;
  const firstSpawn = doc.entities[0]?.spawn?.lanelet_id ?? 0;
  const entity: Entity = {
    id,
    kind,
    title: id.toUpperCase().startsWith("NPC")
      ? id.toUpperCase()
      : id[0].toUpperCase() + id.slice(1),
    vehicle_type: models[kind] ?? models.vehicle,
    size: null,
    initial_speed_kmh: 0.0,
    spawn: {
      mode: "fixed",
      constraints: [],
      binding: null,
      lanelet_id: firstSpawn,
      s: { mode: "fixed", value: 0.0, binding: null },
      t: 0.0,
      heading: 0.0,
      hidden: false,
    },
    driven_by: "autopilot",
    goal:
      kind === "ego"
        ? { mode: "fixed", constraints: [], binding: null, lanelet_id: firstSpawn, s: 0.0 }
        : null,
  };
  return entity;
}

/** The track an action is drawn on: its actor, or the Environment track. */
export function trackOf(doc: ScenarioDocument, action: ActionNode): string {
  const spec = actionSpec(action.type);
  if (spec?.scope === "environment") return "@environment";
  if (action.actor && doc.entities.some((e) => e.id === action.actor)) return action.actor;
  return "@environment";
}

export function actorOrder(doc: ScenarioDocument): string[] {
  const listed = (doc.ui?.actor_order ?? []).filter((id) => doc.entities.some((e) => e.id === id));
  const rest = doc.entities.map((e) => e.id).filter((id) => !listed.includes(id));
  return [...listed, ...rest];
}

export function columnOf(doc: ScenarioDocument, actionId: string): number {
  const hint = doc.ui?.nodes?.[actionId]?.column_hint;
  return typeof hint === "number" && Number.isFinite(hint)
    ? Math.max(0, Math.min(999, Math.floor(hint)))
    : 0;
}

export function setColumn(doc: ScenarioDocument, actionId: string, column: number): void {
  doc.ui ??= { actor_order: [], nodes: {} };
  doc.ui.nodes ??= {};
  doc.ui.nodes[actionId] = {
    ...(doc.ui.nodes[actionId] ?? {}),
    column_hint: Math.max(0, Math.min(999, column)),
  };
}

/** Action ids an action's trigger waits on (action_state conditions). */
export function dependenciesOf(action: ActionNode): string[] {
  return walkConditions(action.trigger)
    .filter((c) => c.type === "action_state" && typeof c.params?.action === "string")
    .map((c) => c.params.action as string);
}

/** Keep `ui` in step with the document: actor_order lists every entity,
 * nodes only existing actions (ScenarioDocument.sync_layout). */
export function syncLayout(doc: ScenarioDocument): void {
  doc.ui ??= { actor_order: [], nodes: {} };
  doc.ui.actor_order = actorOrder(doc);
  const nodes = doc.ui.nodes ?? {};
  const ids = new Set(doc.actions.map((a) => a.id));
  for (const key of Object.keys(nodes)) if (!ids.has(key)) delete nodes[key];
  for (const a of doc.actions) nodes[a.id] ??= { column_hint: 0 };
  doc.ui.nodes = nodes;
}

export function entityById(
  doc: ScenarioDocument,
  id: string | null | undefined,
): Entity | undefined {
  return id ? doc.entities.find((e) => e.id === id) : undefined;
}

/**
 * The spawn's s as a number (a derived s uses its stored value).  An s that is
 * one of the document's parameters (`${spawn_s}`) is that parameter's default;
 * any other expression, which only the framework evaluates, reads as 0.
 */
export function spawnS(
  spawn: SpawnSpec,
  parameters?: readonly { name: string; default: unknown }[],
): number {
  const s = spawn.s;
  if (typeof s === "number") return s;
  const value = s?.value;
  if (typeof value === "number") return value;
  const name =
    typeof value === "string" ? /^\$\{\s*([a-z_][a-z0-9_]*)\s*\}$/.exec(value)?.[1] : undefined;
  const fallback = parameters?.find((p) => p.name === name)?.default;
  return typeof fallback === "number" ? fallback : 0;
}

export const ENTITY_COLORS = [
  "#e8590c",
  "#1c7ed6",
  "#2f9e44",
  "#ae3ec9",
  "#f08c00",
  "#0ca678",
  "#d6336c",
  "#5c7cfa",
  "#74b816",
  "#868e96",
];

/** A stable colour per entity: the ego first, the rest in document order. */
export function entityColor(doc: ScenarioDocument, id: string): string {
  const order = actorOrder(doc);
  const i = order.indexOf(id);
  return i < 0 ? "#868e96" : ENTITY_COLORS[i % ENTITY_COLORS.length];
}

/** Every params mapping in the document with the fields that describe it. */
function* paramHolders(
  doc: ScenarioDocument,
): Generator<{ fields: import("./schema").FieldSpec[]; params: Record<string, any> }> {
  const recurse = function* (
    fields: import("./schema").FieldSpec[],
    params: Record<string, any>,
  ): Generator<{ fields: import("./schema").FieldSpec[]; params: Record<string, any> }> {
    yield { fields, params };
    for (const f of fields) {
      const v = params?.[f.name];
      if (f.kind === "record" && v && typeof v === "object") yield* recurse(f.item_fields, v);
      if (f.kind === "record_list" && Array.isArray(v))
        for (const row of v) if (row && typeof row === "object") yield* recurse(f.item_fields, row);
    }
  };
  for (const a of doc.actions) {
    const spec = actionSpec(a.type);
    if (spec && a.params) yield* recurse(spec.fields, a.params);
  }
  for (const { root } of conditionRoots(doc)) {
    for (const c of walkConditions(root)) {
      const spec = conditionSpec(c.type);
      if (spec && c.params) yield* recurse(spec.fields, c.params);
    }
  }
}

/** Rename an entity and every reference to it. */
export function renameEntity(doc: ScenarioDocument, from: string, to: string): void {
  for (const e of doc.entities) if (e.id === from) e.id = to;
  for (const a of doc.actions) if (a.actor === from) a.actor = to;
  if (doc.ui?.actor_order)
    doc.ui.actor_order = doc.ui.actor_order.map((x) => (x === from ? to : x));
  for (const { fields, params } of paramHolders(doc))
    for (const f of fields) {
      if (f.kind === "entity" && params[f.name] === from) params[f.name] = to;
      else if (f.kind === "entity_list" && Array.isArray(params[f.name]))
        params[f.name] = params[f.name].map((x: unknown) => (x === from ? to : x));
    }
}

/** Remove an action and the action_state references to it. */
export function removeAction(doc: ScenarioDocument, id: string): void {
  doc.actions = doc.actions.filter((a) => a.id !== id);
  for (const { fields, params } of paramHolders(doc))
    for (const f of fields) if (f.kind === "action" && params[f.name] === id) params[f.name] = null;
}

/** Remove an entity and the actions it performs. */
export function removeEntity(doc: ScenarioDocument, id: string): void {
  for (const a of doc.actions.filter((x) => x.actor === id)) removeAction(doc, a.id);
  doc.entities = doc.entities.filter((e) => e.id !== id);
  // A set of entities loses it; a single entity field is left for the
  // validator to point at, as before.
  for (const { fields, params } of paramHolders(doc))
    for (const f of fields)
      if (f.kind === "entity_list" && Array.isArray(params[f.name]))
        params[f.name] = params[f.name].filter((x: unknown) => x !== id);
}

/** Replace the condition with `id` wherever it is (null removes it). */
export function replaceCondition(
  doc: ScenarioDocument,
  id: string,
  next: ConditionNode | null,
): boolean {
  const inTree = (node: ConditionNode): ConditionNode | null | undefined => {
    if (node.id === id) return next;
    const kids = node.children ?? [];
    for (let i = 0; i < kids.length; i++) {
      const r = inTree(kids[i]);
      if (r !== undefined) {
        if (r === null) kids.splice(i, 1);
        else kids[i] = r;
        return node;
      }
    }
    return undefined;
  };
  for (const a of doc.actions) {
    if (a.trigger) {
      const r = inTree(a.trigger);
      if (r !== undefined) {
        a.trigger = r;
        return true;
      }
    }
  }
  for (const side of VERDICTS) {
    const list = assertionList(doc, side);
    for (let i = 0; i < list.length; i++) {
      const r = inTree(list[i]);
      if (r !== undefined) {
        if (r === null) list.splice(i, 1);
        else list[i] = r;
        // A document left with no invalid condition says nothing of them.
        if (side === "invalid" && list.length === 0) delete doc.assertions.invalid;
        return true;
      }
    }
  }
  return false;
}
