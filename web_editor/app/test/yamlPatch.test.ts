// A document's YAML written over the file it was read from: the file's own
// text where the edit did not change it.

import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { dumpDocumentYaml, loadDocumentYaml, loadYaml } from "../src/model/yaml";
import { patchDocumentYaml } from "../src/model/yamlPatch";

const here = dirname(fileURLToPath(import.meta.url));
const starter = readFileSync(join(here, "fixtures", "starter.yaml"), "utf8");

// The starter as PyYAML (or a person) writes what the editor writes
// otherwise: text folded another way, a whole float of a sweep spelt `15.0`
// where the editor writes `15`, and a comment.
const file = starter
  .replace(
    "description: NPC1 overtakes the ego and cuts into its lane 8 m ahead of it.",
    "description: NPC1 overtakes the ego and cuts into\n  its lane 8 m ahead of it.",
  )
  .replace("timeout_seconds: 30.0\n", "# How long a run may take.\ntimeout_seconds: 30.0\n")
  .concat("extra_values:\n- 0.0\n- 15.0\n");

/** The lines of *a* not in *b*, and of *b* not in *a*, as a diff counts them. */
function changed(a: string, b: string): string[] {
  const al = a.split("\n");
  const bl = b.split("\n");
  // The common head and tail; what is left between them changed.
  let h = 0;
  while (h < al.length && h < bl.length && al[h] === bl[h]) h++;
  let t = 0;
  while (t < al.length - h && t < bl.length - h && al[al.length - 1 - t] === bl[bl.length - 1 - t])
    t++;
  return [
    ...al.slice(h, al.length - t).map((l) => `-${l}`),
    ...bl.slice(h, bl.length - t).map((l) => `+${l}`),
  ];
}

describe("a document written over its file", () => {
  it("is the file itself when nothing changed", () => {
    const doc = loadDocumentYaml(file);
    expect(dumpDocumentYaml(doc)).not.toBe(file);
    expect(patchDocumentYaml(file, doc)).toBe(file);
  });

  it("changes a scalar in its line alone", () => {
    const doc = loadDocumentYaml(file);
    doc.title = "Edited";
    expect(changed(file, patchDocumentYaml(file, doc))).toEqual([
      `-title: ${loadDocumentYaml(file).title}`,
      "+title: Edited",
    ]);
  });

  it("writes an entity added between others, and keeps theirs", () => {
    const doc = loadDocumentYaml(file);
    const copy = structuredClone(doc.entities[1]);
    copy.id = "npc_new";
    doc.entities.splice(1, 0, copy);
    const out = patchDocumentYaml(file, doc);
    const diff = changed(file, out);
    expect(diff.every((l) => l.startsWith("+"))).toBe(true);
    expect(diff[0]).toBe("+- id: npc_new");
    expect(loadYaml(out)).toEqual(loadYaml(dumpDocumentYaml(doc)));
  });

  it("drops a removed key's lines, comment and folding elsewhere kept", () => {
    const doc = loadDocumentYaml(file) as unknown as Record<string, unknown>;
    delete doc.extra_values;
    const out = patchDocumentYaml(file, doc as never);
    expect(out).toBe(file.replace("extra_values:\n- 0.0\n- 15.0\n", ""));
  });

  it("is the editor's YAML when the file is laid out otherwise", () => {
    // Lists indented under their key: the editor's lines would not fit in.
    const indented = file.replace(/^entities:\n- /m, "entities:\n  - ");
    const doc = loadDocumentYaml(file);
    doc.entities[0].title = "Edited";
    const out = patchDocumentYaml(indented, doc);
    expect(loadYaml(out)).toEqual(loadYaml(dumpDocumentYaml(doc)));
  });

  it("is the editor's YAML when the file does not parse", () => {
    const doc = loadDocumentYaml(file);
    expect(patchDocumentYaml("a: [", doc)).toBe(dumpDocumentYaml(doc));
  });
});
