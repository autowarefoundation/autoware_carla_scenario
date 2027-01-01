// The editor's metadata: `src/generated/editor_schema.json`, written by
// `scenario-document schema` from the framework's registry and models. The
// forms, the action menus and the browser-side checks are all driven by it,
// so adding a primitive on the Python side needs no change here.

import raw from "../generated/editor_schema.json";

export type FieldKind =
  | "text"
  | "int"
  | "number"
  | "bool"
  | "select"
  | "entity"
  | "entity_list"
  | "lanelet"
  | "lanelet_list"
  | "action"
  | "signal_controller"
  | "signal_phase"
  | "int_list"
  | "int_list_or_ref"
  | "trajectory"
  | "relative_lane_trajectory"
  | "route_trajectory"
  | "record_list"
  | "record"
  | (string & {});

export interface SelectOption {
  value: string;
  label: string;
  /** Other words a document may write for it, read as `value` (`offside`
   * for a placement's `opposite`); the select offers `value` only. */
  aliases?: string[];
}

export interface FieldSpec {
  name: string;
  label: string;
  kind: FieldKind;
  default: unknown;
  options: SelectOption[];
  unit: string;
  help: string;
  required: boolean;
  place: "spawn" | "goal" | "watched";
  item_fields: FieldSpec[];
  minimum: number | null;
  exclusive_minimum: number | null;
  maximum: number | null;
}

export interface ActionSpec {
  type_id: string;
  title: string;
  category: string;
  fields: FieldSpec[];
  scope: "actor" | "environment";
  actor_kinds: string[];
  visual_kind: "instant" | "continuous";
  actor_optional: boolean;
  default_phase: "init" | "pre_tick" | "post_tick";
  vertex_conditions: boolean;
  description: string;
}

export interface ConditionVisual {
  metric: string;
  subject: string | null;
  target: string | null;
  target_prefix: string;
  rule: string | null;
  value: string | null;
  value_label: string;
  unit: string;
  details: string[];
}

export interface ConditionSpec {
  type_id: string;
  title: string;
  category: string;
  fields: FieldSpec[];
  visual: ConditionVisual;
  kind: "leaf" | "composite" | "wrapper";
  min_children: number;
  max_children: number | null;
  description: string;
}

export interface ConstraintSpec {
  type_id: string;
  title: string;
  category: string;
  fields: FieldSpec[];
  kind: "leaf" | "composite" | "wrapper";
  description: string;
}

export interface BindingSpec {
  type_id: string;
  title: string;
  fields: FieldSpec[];
  description: string;
  produces: "s" | "lanelet";
}

export interface EditorSchema {
  format_version: number;
  document_schema: JsonSchema;
  actions: ActionSpec[];
  conditions: ConditionSpec[];
  constraints: ConstraintSpec[];
  bindings: BindingSpec[];
  entity_kinds: EntityKinds;
  templates: Record<string, Record<string, unknown>>;
}

/** The entity kinds and what each may be given
 * (authoring.editor_schema._entity_kinds, from authoring.entity_kinds). */
export interface EntityKinds {
  /** In the order the editor offers them. */
  kinds: string[];
  default_models: Record<string, string>;
  acts_as: Record<string, string>;
  auto_model: string;
  pedestrian_auto_models: string[];
  named_colors: Record<string, number[]>;
  color_kinds: string[];
  /** The blueprint family each kind spawns from: "vehicle.", "walker.", "static.prop.". */
  blueprint_families: Record<string, string>;
  prop_kinds: string[];
  sized_kinds: string[];
}

export interface JsonSchema {
  $ref?: string;
  $defs?: Record<string, JsonSchema>;
  type?: string | string[];
  properties?: Record<string, JsonSchema>;
  required?: string[];
  additionalProperties?: boolean | JsonSchema;
  items?: JsonSchema;
  anyOf?: JsonSchema[];
  oneOf?: JsonSchema[];
  allOf?: JsonSchema[];
  enum?: unknown[];
  const?: unknown;
  minimum?: number;
  maximum?: number;
  exclusiveMinimum?: number;
  exclusiveMaximum?: number;
  minLength?: number;
  maxLength?: number;
  minItems?: number;
  maxItems?: number;
  pattern?: string;
  default?: unknown;
  title?: string;
  description?: string;
  discriminator?: { propertyName: string; mapping?: Record<string, string> };
}

function normaliseField(f: Partial<FieldSpec> & { name: string }): FieldSpec {
  return {
    label: f.name,
    kind: "text",
    default: null,
    options: [],
    unit: "",
    help: "",
    required: true,
    place: "watched",
    minimum: null,
    exclusive_minimum: null,
    maximum: null,
    ...f,
    item_fields: (f.item_fields ?? []).map(normaliseField),
  } as FieldSpec;
}

function withFields<T extends { fields?: unknown }>(spec: T): T & { fields: FieldSpec[] } {
  const fields = ((spec.fields as FieldSpec[] | undefined) ?? []).map(normaliseField);
  return { ...spec, fields };
}

/** A visual without its `target` key (a schema whose generator dropped it):
 * the field the condition is measured against -- one named `target`, an
 * entity field besides the subject, or the first lanelet field. */
function withVisualTarget(spec: ConditionSpec): ConditionSpec {
  const v = spec.visual as ConditionVisual | undefined;
  if (!v || Object.hasOwn(v, "target")) return spec;
  const named = spec.fields.find((f) => f.name === "target");
  const entity = spec.fields.find((f) => f.kind === "entity" && f.name !== v.subject);
  const lanelet = spec.fields.find((f) => f.kind === "lanelet" || f.kind === "lanelet_list");
  const target = (named ?? entity ?? (v.target_prefix ? lanelet : undefined))?.name ?? null;
  return { ...spec, visual: { ...v, target } };
}

export const schema: EditorSchema = (() => {
  const s = raw as unknown as EditorSchema;
  return {
    ...s,
    actions: (s.actions ?? []).map(withFields),
    conditions: (s.conditions ?? []).map(withFields).map(withVisualTarget),
    constraints: (s.constraints ?? []).map(withFields),
    bindings: (s.bindings ?? []).map(withFields),
    templates: s.templates ?? {},
  };
})();

const actionIndex = new Map(schema.actions.map((a) => [a.type_id, a]));
const conditionIndex = new Map(schema.conditions.map((c) => [c.type_id, c]));
const constraintIndex = new Map(schema.constraints.map((c) => [c.type_id, c]));
const bindingIndex = new Map(schema.bindings.map((b) => [b.type_id, b]));

export const actionSpec = (type: string): ActionSpec | undefined => actionIndex.get(type);
export const conditionSpec = (type: string): ConditionSpec | undefined => conditionIndex.get(type);
export const constraintSpec = (type: string): ConstraintSpec | undefined =>
  constraintIndex.get(type);
export const bindingSpec = (type: string): BindingSpec | undefined => bindingIndex.get(type);

/** The entity kinds, in the order the editor offers them. */
/** The option of select field `f` that `value` names: its own value, or one
 * of its aliases. */
export function optionOf(f: FieldSpec, value: string): SelectOption | undefined {
  return f.options.find((o) => o.value === value || (o.aliases ?? []).includes(value));
}

export const ENTITY_KINDS: readonly string[] = schema.entity_kinds.kinds;

/** The kind an entity acts as when matched against an action's actor_kinds
 * (authoring.entity_kinds.actor_kind). */
export function actorKind(kind: string): string {
  return schema.entity_kinds.acts_as[kind] ?? kind;
}

/** An entity's length and width in metres, each a number or an expression
 * (models.EntitySize). */
export interface Size {
  length: number | string;
  width: number | string;
}

/** One choice of a kind chosen for each case (models.KindOption): its kind
 * and the model it is spawned as. */
export interface KindOption {
  kind: string;
  vehicle_type?: string;
  size?: Size;
  color?: string;
}

/** A kind chosen for each case by a parameter (models.KindChoice). */
export interface KindChoice {
  by: string;
  choices: KindOption[];
}

/** An entity's kind as a document holds it: a kind, or one chosen for each case. */
export type EntityKindValue = string | KindChoice;

/** The kinds an entity is in its cases: its kind, or each its choice offers. */
export function caseKinds(kind: EntityKindValue): string[] {
  return typeof kind === "string" ? [kind] : kind.choices.map((c) => c.kind);
}

/** Whether an entity of *kind* may perform an action for *actorKinds* in
 * some case (each case is held to its own kind by the framework's validator). */
export function actsAs(actorKinds: readonly string[], kind: EntityKindValue): boolean {
  return caseKinds(kind).some((k) => actorKinds.includes(actorKind(k)));
}

/** An entity's kind as text: a chosen one as its choices, "a | b". */
export function kindText(kind: EntityKindValue): string {
  return caseKinds(kind).join(" | ");
}

export function groupBy<T>(items: T[], key: (item: T) => string): [string, T[]][] {
  const out = new Map<string, T[]>();
  for (const item of items) {
    const k = key(item);
    const list = out.get(k);
    if (list) list.push(item);
    else out.set(k, [item]);
  }
  return [...out.entries()];
}

/** The default params of a primitive: each field's default, where it has one. */
export function defaultParams(fields: FieldSpec[]): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const f of fields) {
    if (f.default !== null && f.default !== undefined) out[f.name] = structuredClone(f.default);
  }
  return out;
}
