// A document's YAML as edited, written over the file it was read from: what
// the edit did not change keeps the file's own text -- its wrapping, its
// floats (`15.0`), its comments -- and what it changed is the editor's
// (`dumpDocumentYaml`). So a commit of an edit to a repository's document
// shows the edit, not the two YAML writers' differences.
//
// The file and the editor's YAML are parsed, and walked together: a mapping's
// keys and a list of the same length are matched, each value the edit left as
// it was is kept, and the smallest part that changed is replaced by the
// editor's text for it, line by line (or a one-line scalar in its line). The
// result must read as the editor's YAML does; when it does not (a file
// indented another way, say), the editor's YAML is the result.

import { isMap, isScalar, isSeq, type Pair, parseDocument } from "yaml";
import type { ScenarioDocument } from "./doc";
import { dumpDocumentYaml, loadYaml } from "./yaml";

const OPTIONS = { version: "1.2", uniqueKeys: true, merge: true } as const;

interface Edit {
  start: number;
  end: number;
  text: string;
}

function equal(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  if (typeof a !== typeof b || a === null || b === null || typeof a !== "object") return false;
  if (Array.isArray(a) !== Array.isArray(b)) return false;
  if (Array.isArray(a)) {
    const bs = b as unknown[];
    return a.length === bs.length && a.every((v, i) => equal(v, bs[i]));
  }
  const ao = a as Record<string, unknown>;
  const bo = b as Record<string, unknown>;
  const keys = Object.keys(ao);
  return (
    keys.length === Object.keys(bo).length && keys.every((k) => k in bo && equal(ao[k], bo[k]))
  );
}

const js = (node: unknown): unknown =>
  node && typeof node === "object" && "toJSON" in node
    ? (node as { toJSON(): unknown }).toJSON()
    : node;

/** A text's lines, by offset. */
class Lines {
  constructor(readonly text: string) {}
  /** The offset where the line holding *offset* starts. */
  start(offset: number): number {
    const at = this.text.lastIndexOf("\n", offset - 1);
    return at + 1;
  }
  /** The offset after the line holding *offset* (and its newline). */
  end(offset: number): number {
    const at = this.text.indexOf("\n", Math.max(offset - 1, 0));
    return at < 0 ? this.text.length : at + 1;
  }
}

const block = (node: unknown) => (isMap(node) || isSeq(node)) && !(node as { flow?: boolean }).flow;

const keyOf = (pair: Pair) => (isScalar(pair.key) ? String(pair.key.value) : String(pair.key));

/** Where a node starts, and where its value ends. */
function span(node: unknown): [number, number] | null {
  const range = (node as { range?: [number, number, number] } | null)?.range;
  return range ? [range[0], range[1]] : null;
}

/** The lines of each item of a block collection: from its first line to the
 *  next item's (the last one's to its end). */
function itemLines(lines: Lines, starts: number[], end: number): [number, number][] {
  return starts.map((s, i) => [
    lines.start(s),
    i + 1 < starts.length ? lines.start(starts[i + 1]) : lines.end(end),
  ]);
}

function pairStart(pair: Pair): number {
  return span(pair.key)?.[0] ?? span(pair.value)?.[0] ?? 0;
}

function pairEnd(pair: Pair): number {
  return span(pair.value)?.[1] ?? span(pair.key)?.[1] ?? 0;
}

function walk(
  o: unknown,
  c: unknown,
  ol: Lines,
  cl: Lines,
  edits: Edit[],
  replaceLines: [number, number] | null,
  canonLines: [number, number] | null,
): void {
  if (equal(js(o), js(c))) return;
  if (isMap(o) && isMap(c) && block(o) && block(c) && o.items.length && c.items.length) {
    const oItems = o.items as Pair[];
    const cItems = c.items as Pair[];
    const oSpans = itemLines(ol, oItems.map(pairStart), pairEnd(oItems[oItems.length - 1]));
    const cSpans = itemLines(cl, cItems.map(pairStart), pairEnd(cItems[cItems.length - 1]));
    const cIndex = new Map(cItems.map((p, i) => [keyOf(p), i]));
    const oIndex = new Map(oItems.map((p, i) => [keyOf(p), i]));
    // Removed keys, and changed ones.
    oItems.forEach((p, i) => {
      const j = cIndex.get(keyOf(p));
      if (j === undefined) edits.push({ start: oSpans[i][0], end: oSpans[i][1], text: "" });
      else walkPair(p, cItems[j], ol, cl, edits, oSpans[i], cSpans[j]);
    });
    // Added keys: after the key before them that the file has.
    cItems.forEach((p, j) => {
      if (oIndex.has(keyOf(p))) return;
      let at = oSpans[0][0];
      for (let k = j - 1; k >= 0; k--) {
        const i = oIndex.get(keyOf(cItems[k]));
        if (i !== undefined) {
          at = oSpans[i][1];
          break;
        }
      }
      edits.push({ start: at, end: at, text: cl.text.slice(cSpans[j][0], cSpans[j][1]) });
    });
    return;
  }
  if (isSeq(o) && isSeq(c) && block(o) && block(c) && o.items.length && c.items.length) {
    const lines = (node: typeof o, text: Lines) =>
      itemLines(
        text,
        node.items.map((item) => span(item)?.[0] ?? 0),
        span(node)?.[1] ?? 0,
      );
    const oSpans = lines(o, ol);
    const cSpans = lines(c, cl);
    const n = o.items.length;
    const m = c.items.length;
    const same = (i: number, j: number) => equal(js(o.items[i]), js(c.items[j]));
    // The items before and after the ones the edit added, removed or changed.
    let head = 0;
    while (head < n && head < m && same(head, head)) head++;
    let tail = 0;
    while (tail < n - head && tail < m - head && same(n - 1 - tail, m - 1 - tail)) tail++;
    if (n - head - tail === m - head - tail) {
      for (let i = head; i < n - tail; i++)
        walk(o.items[i], c.items[i], ol, cl, edits, oSpans[i], cSpans[i]);
      return;
    }
    const from = head < n ? oSpans[head][0] : oSpans[n - 1][1];
    const to = n - tail > head ? oSpans[n - tail - 1][1] : from;
    const text = m - tail > head ? cl.text.slice(cSpans[head][0], cSpans[m - tail - 1][1]) : "";
    edits.push({ start: from, end: to, text });
    return;
  }
  // Replaced: a one-line scalar in its line, anything else by its lines.
  const os = span(o);
  const cs = span(c);
  if (
    isScalar(o) &&
    isScalar(c) &&
    os &&
    cs &&
    !ol.text.slice(os[0], os[1]).includes("\n") &&
    !cl.text.slice(cs[0], cs[1]).includes("\n")
  ) {
    edits.push({ start: os[0], end: os[1], text: cl.text.slice(cs[0], cs[1]) });
    return;
  }
  if (!replaceLines || !canonLines) throw new Error("no lines to replace");
  edits.push({
    start: replaceLines[0],
    end: replaceLines[1],
    text: cl.text.slice(canonLines[0], canonLines[1]),
  });
}

function walkPair(
  o: Pair,
  c: Pair,
  ol: Lines,
  cl: Lines,
  edits: Edit[],
  oSpan: [number, number],
  cSpan: [number, number],
): void {
  // A value replaced whole is replaced by its pair's lines: the key with it.
  walk(o.value, c.value, ol, cl, edits, oSpan, cSpan);
}

/** *doc* as YAML, written over *original* (the file it was read from): the
 *  file's text where the edit left it as it was. */
export function patchDocumentYaml(original: string, doc: ScenarioDocument): string {
  const canonical = dumpDocumentYaml(doc);
  let o: ReturnType<typeof parseDocument>;
  try {
    o = parseDocument(original, OPTIONS);
    if (o.errors.length) return canonical;
  } catch {
    return canonical;
  }
  const c = parseDocument(canonical, OPTIONS);
  const ol = new Lines(original);
  const cl = new Lines(canonical);
  const edits: Edit[] = [];
  try {
    walk(o.contents, c.contents, ol, cl, edits, null, null);
  } catch {
    return canonical;
  }
  edits.sort((a, b) => b.start - a.start || b.end - a.end);
  let text = original;
  for (const e of edits) text = text.slice(0, e.start) + e.text + text.slice(e.end);
  try {
    if (equal(loadYaml(text), loadYaml(canonical))) return text;
  } catch {
    /* the editor's YAML, below */
  }
  return canonical;
}
