// One-line readings of conditions and actions, as the old canvas drew them:
// `subject -> target | metric | rule value`.

import { type ActionNode, type ConditionNode, entityById, type ScenarioDocument } from "./doc";
import { actionSpec, conditionSpec } from "./schema";

const RULES: Record<string, string> = {
  less_than: "<",
  less_than_or_equal: "≤",
  greater_than: ">",
  greater_than_or_equal: "≥",
  equal_to: "=",
  not_equal_to: "≠",
};

function entityName(doc: ScenarioDocument, id: unknown): string {
  if (typeof id !== "string" || !id) return "?";
  return entityById(doc, id)?.title || id;
}

function show(v: unknown): string {
  if (v === null || v === undefined || v === "") return "?";
  if (Array.isArray(v)) return v.join(", ");
  if (typeof v === "number") return String(Math.round(v * 1000) / 1000);
  return String(v);
}

export function describeCondition(doc: ScenarioDocument, node: ConditionNode): string {
  const spec = conditionSpec(node.type);
  if (!spec) return `${node.type} (unknown)`;
  const p = node.params ?? {};
  if (spec.kind === "composite") {
    return `${spec.visual.metric} of ${node.children?.length ?? 0}`;
  }
  if (spec.kind === "wrapper") {
    const child = node.children?.[0];
    const v = spec.visual.value ? p[spec.visual.value] : null;
    const head =
      v !== null && v !== undefined
        ? `${spec.visual.metric} ${show(v)}${spec.visual.unit ? ` ${spec.visual.unit}` : ""}`
        : spec.visual.metric;
    return `${head}: ${child ? describeCondition(doc, child) : "?"}`;
  }
  const v = spec.visual;
  const parts: string[] = [];
  const fieldKind = (name: string) => spec.fields.find((f) => f.name === name)?.kind;
  let head = "";
  if (v.subject) {
    const s = p[v.subject];
    head =
      fieldKind(v.subject) === "entity"
        ? entityName(doc, s)
        : v.subject === "action"
          ? actionTitle(doc, s)
          : show(s);
  }
  if (v.target) {
    const t = p[v.target];
    if (fieldKind(v.target) === "entity_list") {
      const names = (Array.isArray(t) ? t : []).map((x: unknown) => entityName(doc, x));
      const target = names.length ? names.join(", ") : "—";
      head = head ? `${head} → ${target}` : target;
    } else if (fieldKind(v.target) === "entity") {
      // An unset entity target is "any": worth saying only after a subject.
      if (t) head = head ? `${head} → ${entityName(doc, t)}` : entityName(doc, t);
      else if (head) head = `${head} → any`;
    } else {
      const target = `${v.target_prefix ? `${v.target_prefix} ` : ""}${show(t)}`;
      head = head ? `${head} → ${target}` : target;
    }
  }
  if (head) parts.push(head);
  parts.push(v.metric);
  let tail = "";
  if (v.rule && p[v.rule]) tail += `${RULES[String(p[v.rule])] ?? p[v.rule]} `;
  if (v.value) {
    const field = spec.fields.find((f) => f.name === v.value);
    const val = p[v.value] ?? field?.default;
    const label = field?.options.find((o) => o.value === val)?.label;
    tail += `${label ?? show(val)}${v.unit ? ` ${v.unit}` : ""}`;
  }
  if (v.value_label) tail = tail ? `${tail} ${v.value_label}` : v.value_label;
  if (tail.trim()) parts.push(tail.trim());
  return parts.join(" | ");
}

export function actionTitle(doc: ScenarioDocument, id: unknown): string {
  const a = doc.actions.find((x) => x.id === id);
  if (!a) return typeof id === "string" ? `${id} (missing)` : "?";
  return a.title || actionSpec(a.type)?.title || a.type;
}

export function describeAction(action: ActionNode): string {
  const spec = actionSpec(action.type);
  return action.title || spec?.title || action.type;
}
