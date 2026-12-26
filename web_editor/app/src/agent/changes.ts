// What a coding agent's edit changed (#3635): the parts of the document it
// added, removed or changed, which the timeline highlights, and the YAML's
// line diff, which the Changes dialog shows.

import { describeAction, describeCondition } from "../model/describe";
import { assertionList, type ScenarioDocument, VERDICTS } from "../model/doc";
import { createStore } from "../state/createStore";

export interface Change {
  kind: "scenario" | "entity" | "action" | "condition";
  /** The node's id ("" for the scenario's own fields). */
  id: string;
  label: string;
  what: "added" | "removed" | "changed";
  /** The fields that differ, as dotted paths (for a change). */
  fields: string[];
}

export interface AgentEdit {
  agent: string;
  before: ScenarioDocument;
  after: ScenarioDocument;
  beforeYaml: string;
  afterYaml: string;
  changes: Change[];
  /** Every id the timeline marks. */
  ids: Set<string>;
}

export const changeStore = createStore<{ edit: AgentEdit | null; open: boolean }>({
  edit: null,
  open: false,
});

const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);

/** The paths under which *a* and *b* differ, down to *depth* levels. */
export function changedPaths(a: unknown, b: unknown, prefix = "", depth = 3): string[] {
  if (same(a, b)) return [];
  const isObj = (v: unknown): v is Record<string, unknown> =>
    !!v && typeof v === "object" && !Array.isArray(v);
  if (depth === 0 || !isObj(a) || !isObj(b)) return [prefix || "(value)"];
  const keys = [...new Set([...Object.keys(a), ...Object.keys(b)])];
  return keys.flatMap((k) => changedPaths(a[k], b[k], prefix ? `${prefix}.${k}` : k, depth - 1));
}

function byId<T extends { id: string }>(xs: T[]): Map<string, T> {
  return new Map(xs.map((x) => [x.id, x]));
}

function diffNodes<T extends { id: string }>(
  kind: Change["kind"],
  before: T[],
  after: T[],
  label: (n: T) => string,
  skip: string[] = [],
): Change[] {
  const a = byId(before);
  const b = byId(after);
  const out: Change[] = [];
  for (const [id, n] of b) {
    const old = a.get(id);
    if (!old) out.push({ kind, id, label: label(n), what: "added", fields: [] });
    else {
      const fields = changedPaths(old, n).filter((f) => !skip.includes(f.split(".")[0]));
      if (fields.length) out.push({ kind, id, label: label(n), what: "changed", fields });
    }
  }
  for (const [id, n] of a)
    if (!b.has(id)) out.push({ kind, id, label: label(n), what: "removed", fields: [] });
  return out;
}

const NODE_KEYS = ["entities", "actions", "assertions", "ui"];

export function diffDocuments(before: ScenarioDocument, after: ScenarioDocument): Change[] {
  const own = (d: ScenarioDocument) =>
    Object.fromEntries(Object.entries(d).filter(([k]) => !NODE_KEYS.includes(k)));
  const scenarioFields = changedPaths(own(before), own(after));
  const conditions = (d: ScenarioDocument) => VERDICTS.flatMap((side) => assertionList(d, side));
  return [
    ...(scenarioFields.length
      ? [
          {
            kind: "scenario" as const,
            id: "",
            label: "Scenario",
            what: "changed" as const,
            fields: scenarioFields,
          },
        ]
      : []),
    ...diffNodes("entity", before.entities, after.entities, (e) => e.title || e.id),
    ...diffNodes("action", before.actions, after.actions, describeAction),
    ...diffNodes("condition", conditions(before), conditions(after), (c) =>
      describeCondition(after, c),
    ),
  ];
}

export interface DiffLine {
  op: " " | "+" | "-";
  text: string;
}

/** The lines of *a* and *b*, kept, removed or added (a longest common
 *  subsequence; documents are a few hundred lines). */
export function lineDiff(a: string[], b: string[]): DiffLine[] {
  const n = a.length;
  const m = b.length;
  const lcs = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
  for (let i = n - 1; i >= 0; i--)
    for (let j = m - 1; j >= 0; j--)
      lcs[i][j] = a[i] === b[j] ? lcs[i + 1][j + 1] + 1 : Math.max(lcs[i + 1][j], lcs[i][j + 1]);
  const out: DiffLine[] = [];
  let i = 0;
  let j = 0;
  while (i < n && j < m) {
    if (a[i] === b[j]) {
      out.push({ op: " ", text: a[i] });
      i++;
      j++;
    } else if (lcs[i + 1][j] >= lcs[i][j + 1]) out.push({ op: "-", text: a[i++] });
    else out.push({ op: "+", text: b[j++] });
  }
  while (i < n) out.push({ op: "-", text: a[i++] });
  while (j < m) out.push({ op: "+", text: b[j++] });
  return out;
}

/** The diff's changed lines with *context* lines around them; `null` marks
 *  the kept lines left out. */
export function hunks(lines: DiffLine[], context = 3): (DiffLine | null)[] {
  const keep = lines.map(() => false);
  lines.forEach((l, i) => {
    if (l.op === " ") return;
    for (let k = Math.max(0, i - context); k <= Math.min(lines.length - 1, i + context); k++)
      keep[k] = true;
  });
  const out: (DiffLine | null)[] = [];
  lines.forEach((l, i) => {
    if (keep[i]) out.push(l);
    else if (out.length === 0 || out[out.length - 1] !== null) out.push(null);
  });
  return out;
}

/** A line that names what changed, for a toast and the agent's reply. */
export function summarise(changes: Change[]): string {
  if (!changes.length) return "nothing changed";
  const one = (c: Change) =>
    c.what === "changed"
      ? `${c.label} (${c.fields.slice(0, 3).join(", ")})`
      : `${c.label} ${c.what}`;
  const shown = changes.slice(0, 3).map(one).join("; ");
  return changes.length > 3 ? `${shown}; and ${changes.length - 3} more` : shown;
}

export function recordEdit(
  agent: string,
  before: ScenarioDocument,
  after: ScenarioDocument,
  yaml: (d: ScenarioDocument) => string,
): AgentEdit {
  const changes = diffDocuments(before, after);
  const edit: AgentEdit = {
    agent,
    before,
    after,
    beforeYaml: yaml(before),
    afterYaml: yaml(after),
    changes,
    ids: new Set(changes.filter((c) => c.id && c.what !== "removed").map((c) => c.id)),
  };
  changeStore.set({ edit });
  return edit;
}
