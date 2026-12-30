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
  it("follows the models' fields, the ones the schema lists, newer ones too", () => {
    const doc = template("starter");
    const ego = doc.entities[0] as unknown as Record<string, unknown>;
    // Set last, written where the model has it: after `size`.
    ego.specified_vehicle = { category: "passenger_car", length_m: 4.9 };
    expect(dumpDocumentYaml(doc)).toMatch(
      /\n {2}size: null\n {2}specified_vehicle:\n {4}category: passenger_car\n/,
    );
  });

  it("orders a union's value by its own branch: a junction is no lane", () => {
    const doc = template("starter") as unknown as Record<string, unknown>;
    doc.route = {
      segments: [
        { private: "any", turn: "left", kind: "junction" },
        { private: "any", shape: "any", kind: "lane" },
      ],
    };
    const text = dumpDocumentYaml(doc as never);
    const route = text.slice(text.indexOf("\nroute:"));
    expect(route).toMatch(/- kind: junction\n {4}turn: left\n {4}private: any\n/);
    expect(route).toMatch(/- kind: lane\n {4}shape: any\n {4}private: any\n/);
  });

  it("keeps a primitive's params in the order they were read, as the framework does", () => {
    const doc = template("starter");
    const node = doc.actions.find((a) => Object.keys(a.params ?? {}).length > 1);
    if (!node) throw new Error("no action with params");
    const reversed = Object.fromEntries(Object.entries(node.params).reverse());
    node.params = reversed;
    const back = loadDocumentYaml(dumpDocumentYaml(doc));
    const again = back.actions.find((a) => a.id === node.id);
    expect(Object.keys(again?.params ?? {})).toEqual(Object.keys(reversed));
  });
});
