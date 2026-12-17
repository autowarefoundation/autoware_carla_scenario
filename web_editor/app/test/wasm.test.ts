// The real preview engine (src/wasm, built by ../preview/build.sh) on the
// PreviewInput this app builds. Skipped when the wasm has not been built;
// CI builds it first.

import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { mgrsOffset, xodrGeoReference } from "../src/map/coords";
import { parseLaneletMap, poseAt } from "../src/map/osm";
import { loadDocumentYaml } from "../src/model/yaml";
import { buildPreviewInput, normaliseFrame, type PreviewEngine } from "../src/preview/types";

const here = dirname(fileURLToPath(import.meta.url));
const wasmDir = join(here, "..", "src", "wasm");
const built =
  existsSync(join(wasmDir, "acs_preview.js")) && existsSync(join(wasmDir, "acs_preview_bg.wasm"));

describe.skipIf(!built)("the WebAssembly preview", () => {
  it("runs the starter scenario from the app's PreviewInput", async () => {
    const mod = await import(/* @vite-ignore */ join(wasmDir, "acs_preview.js"));
    await mod.default({ module_or_path: readFileSync(join(wasmDir, "acs_preview_bg.wasm")) });
    const data = join(here, "..", "..", "..", "data");
    const xodr = readFileSync(join(data, "nishishinjuku_carla.xodr"), "utf8");
    const map = parseLaneletMap(
      readFileSync(join(data, "nishishinjuku.osm"), "utf8"),
      mgrsOffset(xodrGeoReference(xodr)),
    );
    const doc = loadDocumentYaml(readFileSync(join(here, "fixtures", "starter.yaml"), "utf8"));
    const engine: PreviewEngine = new mod.Preview(xodr);
    const geometry = JSON.parse(engine.map_geometry());
    expect(typeof geometry).toBe("object");
    engine.load(JSON.stringify(buildPreviewInput(doc, map)));
    const first = normaliseFrame(engine.step(0));
    const ego = first.actors.find((a) => a.id === "ego");
    expect(ego).toBeDefined();
    // The ego starts where the editor draws its spawn pin (lanelet 183, s 20).
    const start = poseAt(map.lanelets[183], 20)!;
    expect(Math.hypot(ego!.x - start.x, ego!.y - start.y)).toBeLessThan(1.0);
    const later = normaliseFrame(engine.step(40));
    expect(later.t).toBeCloseTo(2.0, 5);
    expect(Object.keys(later.actions)).toContain(
      doc.actions.find((a) => a.type === "lane_change")!.id,
    );
    expect(later.conditions[doc.assertions.fail[0].id]).toBeTypeOf("boolean");
    engine.reset();
    expect(normaliseFrame(engine.step(0)).tick).toBe(0);
    engine.free?.();
  });
});
