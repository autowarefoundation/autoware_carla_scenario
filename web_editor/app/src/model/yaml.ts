// Reading and writing the document YAML, as the framework's
// `authoring.persistence` does: YAML 1.2 booleans and integers, a repeated
// key refused, block style with list items at their parent key's
// indentation, PyYAML's float spelling (`30.0`, `1.0e-06`) wherever the model
// or the primitive's FieldSpec says the value is a float, and strings that
// YAML 1.1 would read as something else (`yes`, `Off`) single-quoted.
// Unknown keys are carried through as they are.

import {
  Document,
  isMap,
  isScalar,
  isSeq,
  type Node,
  parse,
  type Scalar,
  type YAMLMap,
  type YAMLSeq,
} from "yaml";
import { normaliseDocument, type ScenarioDocument } from "./doc";
import { formatOf, unwrapDocument } from "./migrations";
import {
  actionSpec,
  bindingSpec,
  conditionSpec,
  constraintSpec,
  type FieldSpec,
  type JsonSchema,
  schema,
} from "./schema";

export function loadYaml(text: string): unknown {
  return parse(text, { version: "1.2", uniqueKeys: true, merge: true, maxAliasCount: 1000 });
}

export function loadDocumentYaml(text: string): ScenarioDocument {
  return normaliseDocument(loadYaml(text));
}

/** A file's document, and the format it was written in. Refuses YAML that is
 *  something else (a repository holds more than documents). */
export function parseDocument(text: string): { doc: ScenarioDocument; format: number | null } {
  const data = loadYaml(text);
  if (!Array.isArray(unwrapDocument((data ?? {}) as Record<string, unknown>).entities))
    throw new Error("This file is not a scenario document: it has no entities.");
  return { doc: normaliseDocument(data), format: formatOf(data) };
}

/** Python's repr() of a float, as PyYAML writes it. */
export function pyFloat(x: number): string {
  if (Number.isNaN(x)) return ".nan";
  if (x === Infinity) return ".inf";
  if (x === -Infinity) return "-.inf";
  if (x === 0) return Object.is(x, -0) ? "-0.0" : "0.0";
  const [mant, expText] = x.toExponential().split("e");
  const exp = Number(expText);
  const negative = mant.startsWith("-");
  const digits = mant.replace("-", "").replace(".", "");
  let text: string;
  if (exp >= -5 && exp < 16) {
    // repr() switches to scientific below 1e-4 (exp < -4) and from 1e16.
    if (exp < -4) {
      text = sci(digits, exp);
    } else if (exp >= 0) {
      const intPart = digits.slice(0, exp + 1).padEnd(exp + 1, "0");
      const frac = digits.slice(exp + 1);
      text = `${intPart}.${frac || "0"}`;
    } else {
      text = `0.${"0".repeat(-exp - 1)}${digits}`;
    }
  } else {
    text = sci(digits, exp);
  }
  return negative ? `-${text}` : text;
}

function sci(digits: string, exp: number): string {
  const sign = exp < 0 ? "-" : "+";
  const e = String(Math.abs(exp)).padStart(2, "0");
  // PyYAML adds ".0" to a mantissa without a dot ("1e-06" -> "1.0e-06").
  const mant = digits.length > 1 ? `${digits[0]}.${digits.slice(1)}` : `${digits}.0`;
  return `${mant}e${sign}${e}`;
}

// --- The model's view of a value: is it a float? ----------------------------

type Cursor =
  | { mode: "schema"; schema: JsonSchema | null; def?: string }
  | { mode: "fields"; fields: FieldSpec[] }
  | { mode: "field"; field: FieldSpec | null };

const defs = schema.document_schema?.$defs ?? {};

function deref(s: JsonSchema | null | undefined): { schema: JsonSchema | null; def?: string } {
  let def: string | undefined;
  let cur = s ?? null;
  for (let i = 0; cur?.$ref && i < 20; i++) {
    def = cur.$ref.split("/").pop();
    cur = def ? (defs[def] ?? null) : null;
  }
  return { schema: cur, def };
}

/** The non-null alternatives of a schema (anyOf/oneOf flattened). */
function branches(s: JsonSchema | null): { schema: JsonSchema; def?: string }[] {
  const { schema: r, def } = deref(s);
  if (!r) return [];
  const alts = r.anyOf ?? r.oneOf;
  if (alts) return alts.flatMap((a) => branches(a));
  if (r.allOf?.length === 1) return branches(r.allOf[0]);
  return [{ schema: r, def }];
}

/** The value a branch's property must have (its `const`, or its one `enum`
 *  value): how a discriminated union's branches tell themselves apart. */
function fixedValue(s: JsonSchema | undefined): unknown {
  const { schema: r } = deref(s);
  if (!r) return undefined;
  if (r.const !== undefined) return r.const;
  return Array.isArray(r.enum) && r.enum.length === 1 ? r.enum[0] : undefined;
}

/** *s*'s branches, the ones *value* is an instance of first: a junction
 *  segment is a `JunctionSegment`, not the `LaneSegment` listed before it. */
function branchesFor(
  s: JsonSchema | null,
  value: Record<string, unknown> | null,
): { schema: JsonSchema; def?: string }[] {
  const all = branches(s);
  if (!value || all.length < 2) return all;
  const fits = (b: { schema: JsonSchema }) =>
    Object.entries(b.schema.properties ?? {}).every(([key, prop]) => {
      const fixed = fixedValue(prop as JsonSchema);
      return fixed === undefined || !(key in value) || value[key] === fixed;
    });
  return [...all.filter(fits), ...all.filter((b) => !fits(b))];
}

function typesOf(s: JsonSchema): string[] {
  return Array.isArray(s.type) ? s.type : s.type ? [s.type] : [];
}

function isFloatCursor(c: Cursor): boolean {
  if (c.mode === "field") {
    return c.field?.kind === "number";
  }
  if (c.mode !== "schema") return false;
  const types = branches(c.schema).flatMap((b) => typesOf(b.schema));
  return types.includes("number") && !types.includes("integer");
}

function childCursor(
  c: Cursor,
  key: string | number,
  parent: Record<string, unknown> | null,
): Cursor {
  if (c.mode === "fields") {
    const field = c.fields.find((f) => f.name === key) ?? null;
    return { mode: "field", field };
  }
  if (c.mode === "field") {
    const f = c.field;
    if (!f) return { mode: "field", field: null };
    if (f.kind === "record") return fieldsOf(f.item_fields, key);
    if (f.kind === "record_list") {
      return typeof key === "number"
        ? { mode: "fields", fields: f.item_fields }
        : { mode: "field", field: null };
    }
    return { mode: "field", field: null };
  }
  for (const b of branchesFor(c.schema, parent)) {
    const s = b.schema;
    if (typeof key === "string" && key === "params" && b.def && parent) {
      const fields = primitiveFields(b.def, parent.type);
      if (fields) return { mode: "fields", fields };
    }
    if (typeof key === "string" && s.properties?.[key]) {
      return { mode: "schema", schema: s.properties[key] };
    }
    if (typeof key === "number" && s.items) return { mode: "schema", schema: s.items };
    if (
      typeof key === "string" &&
      s.additionalProperties &&
      typeof s.additionalProperties === "object"
    ) {
      return { mode: "schema", schema: s.additionalProperties };
    }
  }
  return { mode: "schema", schema: null };
}

function fieldsOf(fields: FieldSpec[], key: string | number): Cursor {
  return { mode: "field", field: fields.find((f) => f.name === key) ?? null };
}

function primitiveFields(def: string, type: unknown): FieldSpec[] | null {
  if (typeof type !== "string") return null;
  if (def === "ActionNode") return actionSpec(type)?.fields ?? null;
  if (def === "ConditionNode") return conditionSpec(type)?.fields ?? null;
  if (def === "ConstraintNode") return constraintSpec(type)?.fields ?? null;
  if (def === "BindingRef") return bindingSpec(type)?.fields ?? null;
  return null;
}

/** The key order of the mapping at `c`, *value*: its model's field order,
 *  which is the order of its schema's properties (`editor_schema.py` keeps
 *  it), as the framework writes a document; null to keep the order it has.
 *  A primitive's `params` keep theirs: the framework writes them as they were
 *  read. */
function keyOrder(c: Cursor, value: Record<string, unknown> | null): string[] | null {
  if (c.mode !== "schema") return null;
  for (const b of branchesFor(c.schema, value)) {
    const props = b.schema.properties;
    if (props && Object.keys(props).length) return Object.keys(props);
  }
  return null;
}

// YAML 1.1 reads these plain scalars as booleans, nulls or numbers; the
// framework's writer quotes them so every YAML reader agrees they are text.
const YAML11_SPECIAL =
  /^(?:y|Y|yes|Yes|YES|n|N|no|No|NO|true|True|TRUE|false|False|FALSE|on|On|ON|off|Off|OFF|null|Null|NULL|~|[-+]?(?:0b[01_]+|0[0-7_]+|0x[0-9a-fA-F_]+|[1-9][0-9_]*(?::[0-5]?[0-9])+|[0-9][0-9_]*(?:\.[0-9_]*)?(?:[eE][-+]?[0-9]+)?|\.[0-9_]+(?:[eE][-+]?[0-9]+)?|\.(?:inf|Inf|INF)|[0-9][0-9_]*(?::[0-5]?[0-9])+\.[0-9_]*)|\.(?:nan|NaN|NAN))$/;

const FLOAT_MARK = "__acs_float_";

/** The document as YAML, shaped as `persistence.dump_document_yaml`. */
export function dumpDocumentYaml(doc: ScenarioDocument): string {
  const yamlDoc = new Document(doc, { version: "1.2" });
  const floats: string[] = [];
  const visit = (node: Node | null, cursor: Cursor, value: unknown) => {
    if (!node) return;
    if (isMap(node)) {
      const parent = (value && typeof value === "object" ? value : null) as Record<
        string,
        unknown
      > | null;
      const order = keyOrder(cursor, parent);
      if (order) {
        const rank = (key: unknown) => {
          const i = order.indexOf(String(isScalar(key) ? key.value : key));
          return i < 0 ? order.length : i;
        };
        const ranked = (node as YAMLMap).items.map((p, i) => [p, i] as const);
        ranked.sort((a, b) => rank(a[0].key) - rank(b[0].key) || a[1] - b[1]);
        (node as YAMLMap).items = ranked.map(([p]) => p);
      }
      for (const pair of (node as YAMLMap).items) {
        const key = isScalar(pair.key) ? String((pair.key as Scalar).value) : String(pair.key);
        visit(pair.value as Node, childCursor(cursor, key, parent), parent?.[key]);
      }
    } else if (isSeq(node)) {
      const arr = Array.isArray(value) ? value : [];
      (node as YAMLSeq).items.forEach((item, i) => {
        visit(item as Node, childCursor(cursor, i, null), arr[i]);
      });
    } else if (isScalar(node)) {
      const v = node.value;
      if (typeof v === "number" && Number.isFinite(v)) {
        if (!Number.isInteger(v) || isFloatCursor(cursor)) {
          floats.push(pyFloat(v));
          node.value = `${FLOAT_MARK}${floats.length - 1}__`;
        }
      } else if (typeof v === "string" && YAML11_SPECIAL.test(v)) {
        node.type = "QUOTE_SINGLE";
      }
    }
  };
  visit(yamlDoc.contents as Node, { mode: "schema", schema: schema.document_schema }, doc);
  const text = yamlDoc.toString({
    indentSeq: false,
    lineWidth: 100,
    minContentWidth: 20,
    singleQuote: true,
    nullStr: "null",
    flowCollectionPadding: false,
  });
  return text.replace(
    new RegExp(`${FLOAT_MARK}(\\d+)__`, "g"),
    (_, i: string) => floats[Number(i)],
  );
}
