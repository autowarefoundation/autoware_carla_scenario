import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { parseLaneletMap } from "../src/map/osm";
import {
  conditionRoots,
  newAction,
  newCondition,
  newEntity,
  normaliseDocument,
  removeEntity,
  renameEntity,
  replaceCondition,
  template,
} from "../src/model/doc";
import { actionSpec, actorKind, ENTITY_KINDS, optionOf } from "../src/model/schema";
import { validateDocument } from "../src/model/validate";
import { loadDocumentYaml } from "../src/model/yaml";

const here = dirname(fileURLToPath(import.meta.url));
const vectors = JSON.parse(readFileSync(join(here, "coord_vectors.json"), "utf8"));
const map = parseLaneletMap(
  readFileSync(join(here, "..", "..", "..", "data", "nishishinjuku.osm"), "utf8"),
  {
    x: vectors.mgrs_offset[0],
    y: vectors.mgrs_offset[1],
  },
);
const starter = loadDocumentYaml(readFileSync(join(here, "fixtures", "starter.yaml"), "utf8"));
/** The starter's cut-in: NPC1's lane change, with its trigger. */
const cutInOf = (doc: typeof starter) => doc.actions.find((a) => a.type === "lane_change")!;

describe("browser validation", () => {
  it("finds no error in the framework's starter and blank documents", () => {
    for (const doc of [starter, template("starter"), template("blank")]) {
      const errors = validateDocument(doc, map).filter((i) => i.level === "error");
      expect(errors).toEqual([]);
    }
  });

  it("warns of a goal no route leads to from the spawn", () => {
    const goalIssues = validateDocument(starter, map).filter((i) => i.path === "entities[0].goal");
    expect(goalIssues).toEqual([]);
    // The same ids on a map where the road does not go on.
    const dead = structuredClone(map);
    for (const l of Object.values(dead.lanelets)) l.successors = [];
    expect(
      validateDocument(starter, dead).filter((i) => i.message.includes("no route from spawn")),
    ).toMatchObject([{ level: "warning", path: "entities[0].goal", target: "ego" }]);
  });

  it("names unknown keys, missing references, bad choices and bounds", () => {
    const doc = structuredClone(starter);
    (doc as any).typo_key = 1;
    const cutIn = cutInOf(doc);
    cutIn.actor = "nobody";
    cutIn.params.direction = "sideways";
    cutIn.trigger!.params.target = "ghost";
    const messages = validateDocument(doc, map).map((i) => i.message);
    expect(messages.some((m) => m.includes("typo_key"))).toBe(true);
    expect(messages.some((m) => m.includes("no entity 'nobody'"))).toBe(true);
    expect(messages.some((m) => m.includes("sideways"))).toBe(true);
    expect(messages.some((m) => m.includes("no entity 'ghost'"))).toBe(true);
  });

  it("reads a select option's alias as the option: offside for opposite", () => {
    const sideIssues = (side: string) => {
      const doc = structuredClone(starter);
      const zone = newAction("construction_zone", null);
      zone.params.side = side;
      doc.actions.push(zone);
      return validateDocument(doc, map)
        .filter((i) => i.message.includes(`'${side}'`))
        .map((i) => i.message);
    };
    expect(sideIssues("offside")).toEqual([]);
    expect(sideIssues("opposite")).toEqual([]);
    expect(sideIssues("verge")).toEqual([
      expect.stringContaining("'verge' is not one of right, left, kerb, opposite"),
    ]);
    const side = actionSpec("construction_zone")!.fields.find((f) => f.name === "side")!;
    expect(optionOf(side, "offside")?.value).toBe("opposite");
    expect(optionOf(side, "kerb")?.value).toBe("kerb");
    expect(optionOf(side, "verge")).toBeUndefined();
  });

  it("knows an ego stop's departure as an action, and refuses its id on a card", () => {
    const doc = structuredClone(starter);
    const cutIn = cutInOf(doc);
    cutIn.trigger = {
      id: "c_departed",
      type: "action_state",
      params: { action: "ego_stop_0_depart", state: "completeState" },
    } as any;
    const unknown = (d: typeof doc) =>
      validateDocument(d, map).some((i) => i.message.includes("no action 'ego_stop_0_depart'"));
    expect(unknown(doc)).toBe(true);
    doc.route = {
      segments: [{ kind: "lane" }],
      ego_stops: [{ ds: 20, dwell_s: 15 }],
    };
    expect(unknown(doc)).toBe(false);
    doc.actions.push({ ...newAction("lane_change", cutIn.actor ?? null), id: "ego_stop_0_depart" });
    expect(
      validateDocument(doc, map).some(
        (i) =>
          i.level === "error" &&
          i.message.includes("'ego_stop_0_depart' is also used by the departure"),
      ),
    ).toBe(true);
  });

  it("refuses an action its actor's kind cannot perform", () => {
    const doc = structuredClone(starter);
    doc.entities.push({ ...structuredClone(doc.entities[1]), id: "ped1", kind: "pedestrian" });
    doc.actions.push(newAction("lane_change", "ped1"));
    expect(
      validateDocument(doc, map).some((i) =>
        i.message.includes("cannot be performed by a pedestrian"),
      ),
    ).toBe(true);
  });

  it("holds a kind chosen for each case to the kinds its choices offer", () => {
    const doc = structuredClone(starter);
    const obstacle = {
      ...structuredClone(doc.entities[1]),
      id: "obstacle",
      kind: {
        by: "${obstacle_kind}",
        choices: [
          { kind: "pedestrian" },
          { kind: "prop", vehicle_type: "static.prop.creasedbox01" },
        ],
      },
    };
    delete obstacle.vehicle_type;
    doc.entities.push(obstacle);
    doc.actions.push(newAction("spawn", "obstacle"));
    const walk = newAction("walk_straight", "obstacle");
    doc.actions.push(walk);
    const refused = (d: typeof doc) =>
      validateDocument(d, map).filter((i) => i.message.includes("cannot be performed"));
    expect(refused(doc)).toEqual([]);
    doc.actions.push(newAction("lane_change", "obstacle"));
    expect(refused(doc).map((i) => i.message)).toEqual([
      expect.stringContaining("by a pedestrian | prop"),
    ]);
  });

  it("holds a disabled action to the kind of an actor whose kind is not chosen", () => {
    const doc = structuredClone(starter);
    doc.entities.push({ ...structuredClone(doc.entities[1]), id: "ped1", kind: "pedestrian" });
    const laneChange = newAction("lane_change", "ped1");
    laneChange.enabled = false;
    doc.actions.push(laneChange);
    expect(validateDocument(doc, map).some((i) => i.message.includes("cannot be performed"))).toBe(
      true,
    );
  });

  it("reads the entity kinds from the schema", () => {
    expect(ENTITY_KINDS).toEqual(["ego", "vehicle", "motorcycle", "bicycle", "pedestrian", "prop"]);
    expect(actorKind("bicycle")).toBe("vehicle");
    expect(actorKind("prop")).toBe("prop");
    const doc = structuredClone(starter);
    expect(newEntity(doc, "prop").vehicle_type).toBe("static.prop.constructioncone");
    expect(newEntity(doc, "pedestrian").vehicle_type).toBe("walker.pedestrian.0015");
  });

  it("warns about lanelets the map does not have", () => {
    const doc = structuredClone(starter);
    doc.entities[0].spawn.lanelet_id = 99999999;
    expect(
      validateDocument(doc, map).some(
        (i) => i.level === "warning" && i.message.includes("99999999"),
      ),
    ).toBe(true);
  });

  it("renames an entity everywhere and removes it with its actions", () => {
    const doc = structuredClone(starter);
    renameEntity(doc, "npc1", "cutter");
    expect(cutInOf(doc).actor).toBe("cutter");
    expect(cutInOf(doc).trigger!.params.source).toBe("cutter");
    expect(doc.assertions.pass[0].children[0].params.entity).toBe("cutter");
    expect(validateDocument(doc, map).filter((i) => i.level === "error")).toEqual([]);
    removeEntity(doc, "cutter");
    // The ego's own speed hold is all that is left.
    expect(doc.actions.map((a) => a.actor)).toEqual(["ego"]);
  });

  it("checks, renames and removes the entities of a set of them", () => {
    const doc = normaliseDocument(structuredClone(starter));
    const clear = newCondition("relative_clearance");
    expect(clear.params.targets).toEqual([]);
    clear.params.entity = "ego";
    doc.assertions.invalid = [clear];
    const at = (d: typeof doc) =>
      validateDocument(d, map).filter((i) => i.path.startsWith("assertions.invalid[0]"));
    // Left empty, it says so before the run.
    expect(at(doc).some((i) => i.level === "error")).toBe(true);
    clear.params.targets = ["npc1", "ghost"];
    expect(
      at(doc)
        .map((i) => i.message)
        .join(" "),
    ).toContain("ghost");
    // A selector picks one entity a tick, and is none of a set.
    doc.selectors = [{ id: "nearest", pick: { type: "nearest_ahead" } } as any];
    clear.params.targets = ["npc1", "nearest"];
    expect(
      at(doc)
        .map((i) => i.message)
        .join(" "),
    ).toContain("nearest");
    doc.selectors = [];
    clear.params.targets = ["npc1", "ghost"];
    renameEntity(doc, "npc1", "cutter");
    expect(clear.params.targets).toEqual(["cutter", "ghost"]);
    removeEntity(doc, "cutter");
    expect(clear.params.targets).toEqual(["ghost"]);
  });

  it("checks the invalid conditions, and drops the list once it is empty", () => {
    const doc = normaliseDocument(structuredClone(starter));
    // A document with none says nothing of them.
    expect(doc.assertions.invalid).toBeUndefined();
    const sight = newCondition("entity_sight");
    sight.params.observer = "ego";
    sight.params.target = "ghost";
    doc.assertions.invalid = [sight];
    expect(conditionRoots(doc).some((r) => r.owner === "invalid" && r.root === sight)).toBe(true);
    const issues = validateDocument(doc, map);
    expect(
      issues.some((i) => i.path.startsWith("assertions.invalid[0]") && i.message.includes("ghost")),
    ).toBe(true);
    replaceCondition(doc, sight.id, null);
    expect("invalid" in doc.assertions).toBe(false);
  });
});

describe("a map named by nothing", () => {
  const withMap = (m: Record<string, unknown>) => {
    const doc = structuredClone(starter);
    doc.map = { ...doc.map, ...m };
    return validateDocument(doc, map).filter((i) => i.path === "map.group");
  };
  it("is refused with no group, source or directory", () => {
    expect(withMap({ group: " ", source: null, directory: null })).toHaveLength(1);
  });
  it("is fine named by its directory or source", () => {
    expect(withMap({ group: "", directory: "/maps/here" })).toEqual([]);
    expect(withMap({ group: "", source: "https://example.com/map.git" })).toEqual([]);
  });
  it("is fine named by its group", () => {
    expect(withMap({ group: "nishishinjuku" })).toEqual([]);
  });
});
