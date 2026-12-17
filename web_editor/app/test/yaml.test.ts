import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { template } from "../src/model/doc";
import { dumpDocumentYaml, loadDocumentYaml, loadYaml, pyFloat } from "../src/model/yaml";

const here = dirname(fileURLToPath(import.meta.url));
const starterYaml = readFileSync(join(here, "fixtures", "starter.yaml"), "utf8");

describe("pyFloat", () => {
  it("spells floats as Python's repr and PyYAML do", () => {
    expect(pyFloat(30)).toBe("30.0");
    expect(pyFloat(0)).toBe("0.0");
    expect(pyFloat(1e-6)).toBe("1.0e-06");
    expect(pyFloat(0.0001)).toBe("0.0001");
    expect(pyFloat(1.5e-5)).toBe("1.5e-05");
    expect(pyFloat(-2.25)).toBe("-2.25");
    expect(pyFloat(1e16)).toBe("1.0e+16");
    expect(pyFloat(123456.789)).toBe("123456.789");
    expect(pyFloat(0.1 + 0.2)).toBe("0.30000000000000004");
  });
});

describe("document YAML", () => {
  it("re-dumps the framework's starter document byte for byte", () => {
    const doc = loadDocumentYaml(starterYaml);
    expect(dumpDocumentYaml(doc)).toBe(starterYaml);
  });

  it("is stable: load -> dump -> load -> dump", () => {
    for (const name of ["starter", "blank"] as const) {
      const once = dumpDocumentYaml(template(name));
      const twice = dumpDocumentYaml(loadDocumentYaml(once));
      expect(twice).toBe(once);
      expect(loadYaml(once)).toEqual(loadYaml(twice));
    }
  });

  it("keeps unknown keys", () => {
    const doc = loadDocumentYaml(`${starterYaml}x_custom:\n  keep: [1, 2.5]\n`);
    const text = dumpDocumentYaml(doc);
    expect(text).toContain("x_custom:");
    expect((loadYaml(text) as any).x_custom).toEqual({ keep: [1, 2.5] });
  });

  it("reads YAML 1.2: yes/off stay text, and are quoted on the way out", () => {
    const doc = loadDocumentYaml("id: a\nentities: []\nactions: []\nnote: off\n");
    expect(doc.note).toBe("off");
    expect(dumpDocumentYaml(doc)).toContain("note: 'off'");
  });

  it("refuses a repeated key", () => {
    expect(() => loadYaml("a: 1\na: 2\n")).toThrow();
  });

  it("writes whole numbers in float fields as floats", () => {
    const doc = loadDocumentYaml(starterYaml);
    doc.timeout_seconds = 45;
    doc.actions.find((a) => a.type === "lane_change")!.params.start_after_m = 3;
    const text = dumpDocumentYaml(doc);
    expect(text).toContain("timeout_seconds: 45.0");
    expect(text).toContain("start_after_m: 3.0");
    expect(text).toContain("lanelet_id: 183\n");
  });
});

describe("key order", () => {
  it("writes a template (whose keys the schema sorts) in the model's order", () => {
    const text = dumpDocumentYaml(template("starter"));
    expect(text.startsWith("version: 1\nid: ")).toBe(true);
    const keys = text
      .split("\n")
      .filter((l) => /^\w/.test(l))
      .map((l) => l.split(":")[0]);
    expect(keys.slice(0, 6)).toEqual([
      "version",
      "id",
      "title",
      "description",
      "timeout_seconds",
      "map",
    ]);
    expect(keys[keys.length - 1]).toBe("ui");
    expect(text).toMatch(/- id: ego\n {2}kind: ego\n {2}title: Ego/);
  });
});
