import { readdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { normaliseDocument } from "../src/model/doc";
import {
  DocumentFormatError,
  documentFormat,
  MIGRATIONS,
  type Migration,
  migrateDocument,
} from "../src/model/migrations";
import { schema } from "../src/model/schema";
import { loadYaml } from "../src/model/yaml";

// The cases the framework's migrations are checked against too
// (test_document_migrations.py): documents earlier releases wrote, and what
// each becomes in the current format.
const here = dirname(fileURLToPath(import.meta.url));
const casesDir = join(
  here,
  "..",
  "..",
  "..",
  "autoware_carla_scenario",
  "test",
  "data",
  "document_migrations",
);
const cases = readdirSync(casesDir)
  .filter((name) => name.endsWith(".before.yaml"))
  .map((name) => name.slice(0, -".before.yaml".length))
  .sort();
const read = (name: string) =>
  loadYaml(readFileSync(join(casesDir, name), "utf8")) as Record<string, unknown>;

describe("the editor's document migrations", () => {
  it("has one for every older format", () => {
    expect(Object.keys(MIGRATIONS).map(Number)).toEqual(
      Array.from({ length: schema.format_version - 1 }, (_, i) => i + 1),
    );
  });

  it("has the shared cases", () => {
    expect(cases.length).toBeGreaterThan(0);
  });

  it.each(cases)("migrates case %s to its result", (name) => {
    const after = read(`${name}.after.yaml`);
    expect(after.version).toBe(schema.format_version);
    expect(migrateDocument(read(`${name}.before.yaml`))).toEqual(after);
  });
});

const rename: Migration = (data) => {
  data.name = data.title;
  delete data.title;
  return data;
};
const tag: Migration = (data) => {
  data.tags = [...(data.tags ?? []), "migrated"];
  return data;
};
const chain = { 1: rename, 2: tag };

describe("migrateDocument", () => {
  it("runs the migrations in turn from the document's format", () => {
    expect(migrateDocument({ version: 1, title: "t" }, 3, chain)).toEqual({
      version: 3,
      name: "t",
      tags: ["migrated"],
    });
    expect(migrateDocument({ version: 2, name: "t" }, 3, chain)).toEqual({
      version: 3,
      name: "t",
      tags: ["migrated"],
    });
  });

  it("reads a document with no version as format 1", () => {
    expect(documentFormat({})).toBe(1);
    expect(migrateDocument({ title: "t" }, 2, chain)).toEqual({ version: 2, name: "t" });
  });

  it("leaves the document given as it was", () => {
    const data = { version: 1, title: "t", tags: ["a"] };
    migrateDocument(data, 3, chain);
    expect(data).toEqual({ version: 1, title: "t", tags: ["a"] });
  });

  it("refuses a newer format", () => {
    expect(() => migrateDocument({ version: 3 }, 2, chain)).toThrow(
      /format 3, written by a newer editor/,
    );
  });

  it("refuses a missing migration", () => {
    expect(() => migrateDocument({ version: 1, title: "t" }, 3, { 1: rename })).toThrow(
      /no migration from document format 2 to 3/,
    );
  });

  it.each([0, -1, true, "1", 1.5, null])("refuses version %j", (version) => {
    expect(() => documentFormat({ version })).toThrow(DocumentFormatError);
  });
});

describe("normaliseDocument", () => {
  it("refuses a document in a newer format", () => {
    expect(() => normaliseDocument({ version: schema.format_version + 1, id: "a" })).toThrow(
      DocumentFormatError,
    );
  });

  it("records the format of a document that has none", () => {
    expect(normaliseDocument({ id: "a" }).version).toBe(schema.format_version);
  });
});
