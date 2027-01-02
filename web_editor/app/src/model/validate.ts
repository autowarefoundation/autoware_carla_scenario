// What the browser can check of a document: its shape against the model's
// JSON schema, each primitive's params against its FieldSpecs, and the
// references between its parts. The framework's validator
// (`scenario-document validate`) is the authority; this catches the
// mistakes a form can make while you type.

import type { LaneletMap } from "../map/osm";
import {
  type ActionNode,
  assertionList,
  type ConditionNode,
  conditionRoots,
  egoStopDepartureIds,
  entityFieldIds,
  type ScenarioDocument,
  VERDICTS,
  walkConditions,
} from "./doc";
import {
  actionSpec,
  actsAs,
  bindingSpec,
  conditionSpec,
  constraintSpec,
  type FieldSpec,
  type JsonSchema,
  kindText,
  optionOf,
  schema,
} from "./schema";

export interface Issue {
  level: "error" | "warning";
  /** Where: a dotted path into the document. */
  path: string;
  message: string;
  /** The object to select to fix it: an entity, action or condition id. */
  target?: string;
}

const defs = schema.document_schema?.$defs ?? {};

function resolve(s: JsonSchema): JsonSchema {
  let cur = s;
  for (let i = 0; cur.$ref && i < 20; i++) {
    cur = defs[cur.$ref.split("/").pop() ?? ""] ?? {};
  }
  return cur;
}

function typeOk(type: string, v: unknown): boolean {
  switch (type) {
    case "null":
      return v === null;
    case "boolean":
      return typeof v === "boolean";
    case "integer":
      return typeof v === "number" && Number.isInteger(v);
    case "number":
      return typeof v === "number";
    case "string":
      return typeof v === "string";
    case "array":
      return Array.isArray(v);
    case "object":
      return typeof v === "object" && v !== null && !Array.isArray(v);
    default:
      return true;
  }
}

/** A small JSON Schema (draft 2020-12 subset pydantic emits) checker. */
export function checkSchema(s: JsonSchema, v: unknown, path: string, out: Issue[]): void {
  const r = resolve(s);
  const alts = r.anyOf ?? r.oneOf;
  if (alts) {
    for (const alt of alts) {
      const trial: Issue[] = [];
      checkSchema(alt, v, path, trial);
      if (trial.length === 0) return;
    }
    // Report the alternative of the value's own type, if there is one.
    const sameType = alts.find((a) => {
      const t = resolve(a).type;
      return typeof t === "string" && typeOk(t, v);
    });
    if (sameType) {
      checkSchema(sameType, v, path, out);
    } else {
      const names = alts
        .map((a) => resolve(a).type ?? (resolve(a).enum ? "one of the choices" : "?"))
        .join(" or ");
      out.push({ level: "error", path, message: `should be ${names}` });
    }
    return;
  }
  for (const sub of r.allOf ?? []) checkSchema(sub, v, path, out);
  if (r.const !== undefined && v !== r.const) {
    out.push({ level: "error", path, message: `should be ${JSON.stringify(r.const)}` });
    return;
  }
  if (r.enum && !r.enum.includes(v)) {
    out.push({
      level: "error",
      path,
      message: `should be one of ${r.enum.map((e) => JSON.stringify(e)).join(", ")}`,
    });
    return;
  }
  const types = Array.isArray(r.type) ? r.type : r.type ? [r.type] : [];
  if (types.length && !types.some((t) => typeOk(t, v))) {
    // A NaN/inf float stays a number; an int where a float goes is fine.
    out.push({ level: "error", path, message: `should be ${types.join(" or ")}` });
    return;
  }
  if (typeof v === "number") {
    if (r.minimum !== undefined && v < r.minimum)
      out.push({ level: "error", path, message: `should be at least ${r.minimum}` });
    if (r.maximum !== undefined && v > r.maximum)
      out.push({ level: "error", path, message: `should be at most ${r.maximum}` });
    if (r.exclusiveMinimum !== undefined && v <= r.exclusiveMinimum)
      out.push({ level: "error", path, message: `should be above ${r.exclusiveMinimum}` });
  }
  if (typeof v === "string") {
    if (r.minLength !== undefined && v.length < r.minLength)
      out.push({ level: "error", path, message: "should not be empty" });
    if (r.pattern && !new RegExp(r.pattern, "u").test(v))
      out.push({ level: "error", path, message: `should match ${r.pattern}` });
  }
  if (Array.isArray(v)) {
    if (r.minItems !== undefined && v.length < r.minItems)
      out.push({ level: "error", path, message: `needs at least ${r.minItems} item(s)` });
    if (r.items) v.forEach((item, i) => checkSchema(r.items!, item, `${path}[${i}]`, out));
  } else if (v && typeof v === "object") {
    const obj = v as Record<string, unknown>;
    for (const key of r.required ?? []) {
      if (!(key in obj)) out.push({ level: "error", path, message: `${key} is required` });
    }
    for (const [key, value] of Object.entries(obj)) {
      const child = r.properties?.[key];
      if (child) checkSchema(child, value, path ? `${path}.${key}` : key, out);
      else if (r.additionalProperties === false)
        out.push({ level: "error", path, message: `unknown key '${key}'` });
      else if (r.additionalProperties && typeof r.additionalProperties === "object")
        checkSchema(r.additionalProperties, value, `${path}.${key}`, out);
    }
  }
}

function isBlank(v: unknown): boolean {
  return v === null || v === undefined || (typeof v === "string" && v.trim() === "");
}

const isRef = (v: unknown): boolean => typeof v === "string" && /^\$\{[^}]+\}$/.test(v.trim());

export interface FieldContext {
  entityIds: Set<string>;
  /** The document's entities alone: what a set of them may hold. */
  plainEntityIds: Set<string>;
  actionIds: Set<string>;
  controllers: Set<string>;
  map: LaneletMap | null;
}

/** Check one primitive's params against its fields. */
export function checkFields(
  fields: FieldSpec[],
  params: Record<string, any>,
  path: string,
  ctx: FieldContext,
  out: Issue[],
  target?: string,
): void {
  const err = (field: FieldSpec, message: string, level: Issue["level"] = "error") =>
    out.push({
      level,
      path: `${path}.${field.name}`,
      message: `${field.label}: ${message}`,
      target,
    });
  for (const f of fields) {
    const v = params?.[f.name];
    if (isBlank(v)) {
      if (f.required && (f.default === null || f.default === undefined || f.default === ""))
        err(f, "is required");
      continue;
    }
    if (f.kind === "entity_list" && Array.isArray(v) && !v.length) {
      // An empty set is what an unset one holds (the compiler's check too).
      if (f.required) err(f, "is required");
      continue;
    }
    if (isRef(v) || (typeof v === "string" && v.includes("${"))) continue; // an expression
    switch (f.kind) {
      case "number":
      case "int":
      case "lanelet": {
        const n = typeof v === "number" ? v : Number(v);
        if (typeof v === "boolean" || !Number.isFinite(n)) {
          err(f, "should be a number");
          break;
        }
        if ((f.kind === "int" || f.kind === "lanelet") && !Number.isInteger(n))
          err(f, "should be a whole number");
        if (f.minimum !== null && n < f.minimum) err(f, `should be at least ${f.minimum}`);
        if (f.exclusive_minimum !== null && n <= f.exclusive_minimum)
          err(f, `should be above ${f.exclusive_minimum}`);
        if (f.maximum !== null && n > f.maximum) err(f, `should be at most ${f.maximum}`);
        if (f.kind === "lanelet" && ctx.map && n !== 0 && !ctx.map.lanelets[n])
          err(f, `lanelet ${n} is not on the map`, "warning");
        break;
      }
      case "bool":
        if (
          typeof v !== "boolean" &&
          !["true", "false", "yes", "no", "on", "off", "1", "0"].includes(String(v).toLowerCase())
        )
          err(f, "should be true or false");
        break;
      case "select":
        if (f.options.length && !optionOf(f, String(v)))
          err(f, `'${v}' is not one of ${f.options.map((o) => o.value).join(", ")}`);
        break;
      case "entity":
        if (!ctx.entityIds.has(String(v))) err(f, `no entity '${v}'`);
        break;
      case "entity_list":
        if (!Array.isArray(v)) err(f, "should be a list of entities");
        else {
          // A selector picks one entity a tick and is not one of a set.
          const missing = v.filter((x) => !ctx.plainEntityIds.has(String(x)));
          if (missing.length) err(f, `no entity ${missing.map((x) => `'${x}'`).join(", ")}`);
        }
        break;
      case "action":
        if (!ctx.actionIds.has(String(v))) err(f, `no action '${v}'`);
        break;
      case "signal_controller":
        if (!ctx.controllers.has(String(v)))
          err(f, `no traffic signal controller '${v}'`, "warning");
        break;
      case "lanelet_list":
      case "int_list":
        if (!Array.isArray(v)) err(f, "should be a list of whole numbers");
        else if (v.some((x) => !Number.isInteger(Number(x))))
          err(f, "should hold whole numbers only");
        else if (f.kind === "lanelet_list" && ctx.map) {
          const missing = v.filter((x) => !ctx.map!.lanelets[Number(x)]);
          if (missing.length) err(f, `not on the map: ${missing.join(", ")}`, "warning");
        }
        break;
      case "record":
        if (typeof v === "object" && !Array.isArray(v))
          checkFields(f.item_fields, v, `${path}.${f.name}`, ctx, out, target);
        else err(f, "should be a mapping");
        break;
      case "record_list":
        if (!Array.isArray(v)) err(f, "should be a list");
        else
          v.forEach((row, i) => {
            checkFields(f.item_fields, row ?? {}, `${path}.${f.name}[${i}]`, ctx, out, target);
          });
        break;
      default:
        break;
    }
  }
  const known = new Set(fields.map((f) => f.name));
  for (const key of Object.keys(params ?? {})) {
    if (!known.has(key))
      out.push({
        level: "warning",
        path: `${path}.${key}`,
        message: `'${key}' is no parameter of this type; the framework drops it`,
        target,
      });
  }
}

function checkCondition(node: ConditionNode, path: string, ctx: FieldContext, out: Issue[]): void {
  const spec = conditionSpec(node.type);
  if (!spec) {
    out.push({
      level: "error",
      path,
      message: `unknown condition type '${node.type}'`,
      target: node.id,
    });
    return;
  }
  checkFields(spec.fields, node.params ?? {}, `${path}.params`, ctx, out, node.id);
  const n = node.children?.length ?? 0;
  if (n < spec.min_children)
    out.push({
      level: "error",
      path,
      message: `${spec.title} needs at least ${spec.min_children} condition(s), has ${n}`,
      target: node.id,
    });
  if (spec.max_children !== null && n > spec.max_children)
    out.push({
      level: "error",
      path,
      message: `${spec.title} takes at most ${spec.max_children} condition(s), has ${n}`,
      target: node.id,
    });
  (node.children ?? []).forEach((c, i) => {
    checkCondition(c, `${path}.children[${i}]`, ctx, out);
  });
}

function checkConstraints(
  nodes: any[],
  path: string,
  ctx: FieldContext,
  out: Issue[],
  target: string,
) {
  (nodes ?? []).forEach((c, i) => {
    const spec = constraintSpec(c?.type);
    const p = `${path}[${i}]`;
    if (!spec) {
      out.push({ level: "error", path: p, message: `unknown constraint '${c?.type}'`, target });
      return;
    }
    checkFields(spec.fields, c.params ?? {}, `${p}.params`, ctx, out, target);
    checkConstraints(c.constraints ?? [], `${p}.constraints`, ctx, out, target);
  });
}

function checkBinding(b: any, path: string, ctx: FieldContext, out: Issue[], target: string) {
  if (!b) return;
  const spec = bindingSpec(b.type);
  if (!spec) out.push({ level: "error", path, message: `unknown binding '${b.type}'`, target });
  else checkFields(spec.fields, b.params ?? {}, `${path}.params`, ctx, out, target);
}

function checkAction(
  a: ActionNode,
  i: number,
  doc: ScenarioDocument,
  ctx: FieldContext,
  out: Issue[],
) {
  const path = `actions[${i}]`;
  const spec = actionSpec(a.type);
  if (!spec) {
    out.push({ level: "error", path, message: `unknown action type '${a.type}'`, target: a.id });
    return;
  }
  checkFields(spec.fields, a.params ?? {}, `${path}.params`, ctx, out, a.id);
  if (spec.scope === "actor") {
    if (!a.actor) {
      if (!spec.actor_optional)
        out.push({ level: "error", path, message: `${spec.title} needs an actor`, target: a.id });
    } else {
      const entity = doc.entities.find((e) => e.id === a.actor);
      if (!entity)
        out.push({ level: "error", path, message: `no entity '${a.actor}'`, target: a.id });
      else if (!actsAs(spec.actor_kinds, entity.kind))
        out.push({
          level: "error",
          path,
          message: `${spec.title} cannot be performed by a ${kindText(entity.kind)} (only ${spec.actor_kinds.join(", ")})`,
          target: a.id,
        });
    }
  } else if (a.actor) {
    out.push({
      level: "warning",
      path,
      message: `${spec.title} acts on the environment; its actor is ignored`,
      target: a.id,
    });
  }
  if (a.trigger) checkCondition(a.trigger, `${path}.trigger`, ctx, out);
  else
    out.push({
      level: "warning",
      path,
      message: `'${a.title || spec.title}' has no trigger: it fires on the first tick`,
      target: a.id,
    });
  (a.advance_conditions ?? []).forEach((v, j) => {
    if (v?.condition)
      checkCondition(v.condition, `${path}.advance_conditions[${j}].condition`, ctx, out);
  });
}

/** Whether lanelet *to* can be driven to from *from*: along successors, and
 *  across to a neighbour. Lane markings are not read, so a route only a solid
 *  line forbids counts. */
function reachable(map: LaneletMap, from: number, to: number): boolean {
  const seen = new Set([from]);
  for (const id of seen) {
    if (id === to) return true;
    const l = map.lanelets[id];
    if (!l) continue;
    for (const next of [...l.successors, l.left_lanelet, l.right_lanelet])
      if (next !== null) seen.add(next);
  }
  return false;
}

export function validateDocument(doc: ScenarioDocument, map: LaneletMap | null): Issue[] {
  const out: Issue[] = [];
  if (schema.document_schema) checkSchema(schema.document_schema, doc, "", out);
  // A selector stands where an entity may (doc.ts entityFieldIds).
  const entityIds = entityFieldIds(doc);
  const departures = egoStopDepartureIds(doc);
  const actionIds = new Set([...doc.actions.map((a) => a.id), ...departures]);
  const controllers = new Set<string>(
    (doc.map?.traffic_signal_controllers ?? []).map((c: { name: string }) => c.name),
  );
  const plainEntityIds = new Set(doc.entities.map((e) => e.id));
  const ctx: FieldContext = { entityIds, plainEntityIds, actionIds, controllers, map };

  // A map named by its source or directory may leave its group empty; one
  // named by neither needs a group (the validator's _check_map_named).
  const m = doc.map;
  if (m && typeof m.group === "string" && !m.group.trim() && !m.source && !m.directory)
    out.push({
      level: "error",
      path: "map.group",
      message:
        "The map is not named: give its group (a built-in map such as 'nishishinjuku'), or the directory or source of its files.",
    });

  const seen = new Map<string, string>();
  const noteId = (id: string, where: string) => {
    const before = seen.get(id);
    if (before)
      out.push({
        level: "error",
        path: where,
        message: `id '${id}' is also used by ${before}`,
        target: id,
      });
    else seen.set(id, where);
  };
  doc.entities.forEach((e, i) => noteId(e.id, `entities[${i}]`));
  departures.forEach((id, i) => noteId(id, `the departure from route.ego_stops[${i}]`));
  doc.actions.forEach((a, i) => noteId(a.id, `actions[${i}]`));
  for (const { root } of conditionRoots(doc))
    for (const c of walkConditions(root)) noteId(c.id, `condition ${c.id}`);

  const egos = doc.entities.filter((e) => e.kind === "ego");
  if (egos.length !== 1)
    out.push({
      level: "error",
      path: "entities",
      message: `a scenario has exactly one ego (has ${egos.length})`,
    });
  doc.entities.forEach((e, i) => {
    const p = `entities[${i}]`;
    const lanelet = e.spawn?.lanelet_id;
    if (
      map &&
      typeof lanelet === "number" &&
      e.spawn?.mode !== "constraint_search" &&
      !map.lanelets[lanelet]
    )
      out.push({
        level: "warning",
        path: `${p}.spawn.lanelet_id`,
        message: `${e.id}: spawn lanelet ${lanelet} is not on the map`,
        target: e.id,
      });
    checkConstraints(e.spawn?.constraints ?? [], `${p}.spawn.constraints`, ctx, out, e.id);
    checkBinding(e.spawn?.binding, `${p}.spawn.binding`, ctx, out, e.id);
    const s = e.spawn?.s;
    if (s && typeof s === "object") checkBinding(s.binding, `${p}.spawn.s.binding`, ctx, out, e.id);
    if (e.kind === "ego" && e.driven_by === "autoware" && !e.goal)
      out.push({
        level: "error",
        path: p,
        message: "an ego driven by Autoware needs a goal",
        target: e.id,
      });
    if (e.goal && map && e.goal.mode !== "constraint_search" && !map.lanelets[e.goal.lanelet_id])
      out.push({
        level: "warning",
        path: `${p}.goal`,
        message: `${e.id}: goal lanelet ${e.goal.lanelet_id} is not on the map`,
        target: e.id,
      });
    else if (
      e.goal &&
      map &&
      typeof lanelet === "number" &&
      e.spawn?.mode !== "constraint_search" &&
      e.goal.mode !== "constraint_search" &&
      map.lanelets[lanelet] &&
      !reachable(map, lanelet, e.goal.lanelet_id)
    )
      out.push({
        level: "warning",
        path: `${p}.goal`,
        message: `${e.id}: no route from spawn lanelet ${lanelet} to goal lanelet ${e.goal.lanelet_id} on the map drawn`,
        target: e.id,
      });
  });
  doc.actions.forEach((a, i) => checkAction(a, i, doc, ctx, out));
  for (const side of VERDICTS) {
    assertionList(doc, side).forEach((c, i) =>
      checkCondition(c, `assertions.${side}[${i}]`, ctx, out),
    );
  }
  if (doc.assertions.pass.length === 0 && doc.assertions.fail.length === 0)
    out.push({
      level: "warning",
      path: "assertions",
      message: "no PASS or FAIL condition: the run ends at its timeout",
    });
  return out;
}
