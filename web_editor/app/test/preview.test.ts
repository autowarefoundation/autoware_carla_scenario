import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { mgrsOffset, xodrGeoReference } from "../src/map/coords";
import { parseLaneletMap } from "../src/map/osm";
import { loadDocumentYaml } from "../src/model/yaml";
import { buildPreviewInput, normaliseFrame } from "../src/preview/types";
import { MockPreview } from "./support/mockPreview";

const here = dirname(fileURLToPath(import.meta.url));
const data = join(here, "..", "..", "..", "data");
const xodr = readFileSync(join(data, "nishishinjuku_carla.xodr"), "utf8");
const map = parseLaneletMap(
  readFileSync(join(data, "nishishinjuku.osm"), "utf8"),
  mgrsOffset(xodrGeoReference(xodr)),
);
const starter = loadDocumentYaml(readFileSync(join(here, "fixtures", "starter.yaml"), "utf8"));

describe("PreviewInput", () => {
  const input = buildPreviewInput(starter, map);

  it("carries the document verbatim and every lanelet by string id", () => {
    expect(input.document).toBe(starter);
    expect(Object.keys(input.lanelets).length).toBe(Object.keys(map.lanelets).length);
    const l = input.lanelets["183"];
    expect(l.centerline.length).toBeGreaterThan(1);
    expect(l.left.length).toBeGreaterThan(1);
    expect(l.right.length).toBeGreaterThan(1);
    expect(Array.isArray(l.successors)).toBe(true);
    expect(["road", "crosswalk"]).toContain(l.subtype);
    expect(Object.keys(l).sort()).toEqual(
      [
        "centerline",
        "left",
        "left_lanelet",
        "right",
        "right_lanelet",
        "speed_limit_mps",
        "subtype",
        "successors",
        "turn_direction",
      ].sort(),
    );
    expect(input.dt).toBe(0.05);
  });

  it("round-trips through JSON as the engine reads it", () => {
    const json = JSON.stringify(input);
    expect(JSON.parse(json).document.entities[0].id).toBe("ego");
    expect(json.length).toBeLessThan(30e6);
  });

  it("drives an engine with the Preview interface", () => {
    const engine = new MockPreview(xodr);
    engine.load(JSON.stringify(input));
    const f0 = normaliseFrame(engine.step(0));
    expect(f0.t).toBe(0);
    const f1 = normaliseFrame(engine.step(20));
    expect(f1.tick).toBe(20);
    expect(f1.t).toBeCloseTo(1.0);
    expect(f1.actors.map((a) => a.id)).toEqual(["ego", "npc1"]);
    engine.reset();
    expect(normaliseFrame(engine.step(0)).tick).toBe(0);
  });
});
