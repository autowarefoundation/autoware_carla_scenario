import { renderToString } from "preact-render-to-string";
import { beforeEach, describe, expect, it } from "vitest";
import { describeCondition } from "../src/model/describe";
import { newAction, newCondition, template } from "../src/model/doc";
import { conditionSpec, schema } from "../src/model/schema";
import { app } from "../src/state/app";
import { ConditionEditor } from "../src/ui/ConditionTree";
import { Fields } from "../src/ui/fields";
import { Inspector, mapNameHelp } from "../src/ui/Inspector";
import { Timeline } from "../src/ui/Timeline";

describe("schema-driven forms", () => {
  const doc = template("starter");
  beforeEach(() => {
    app.set({ doc: structuredClone(doc), selection: { kind: "scenario" } });
  });

  it("has primitives to render", () => {
    expect(schema.actions.length).toBeGreaterThan(10);
    expect(schema.conditions.length).toBeGreaterThan(10);
  });

  for (const spec of schema.actions) {
    it(`renders the inspector of action ${spec.type_id}`, () => {
      const d = structuredClone(doc);
      const actor =
        spec.scope === "environment"
          ? null
          : (d.entities.find((e) => spec.actor_kinds.includes(e.kind === "ego" ? "ego" : "vehicle"))
              ?.id ?? null);
      const action = newAction(spec.type_id, actor);
      d.actions.push(action);
      app.set({ doc: d, selection: { kind: "action", id: action.id } });
      const html = renderToString(<Inspector />);
      expect(html).toContain(spec.title);
      for (const f of spec.fields)
        expect(html).toContain(
          f.label.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/"/g, "&quot;"),
        );
      expect(renderToString(<Timeline />)).toContain(action.title);
    });
  }

  for (const spec of schema.conditions) {
    it(`renders the editor of condition ${spec.type_id}`, () => {
      const node = newCondition(spec.type_id);
      if (spec.kind !== "leaf")
        node.children = [newCondition("elapsed_time"), newCondition("collision")].slice(
          0,
          spec.max_children ?? 2,
        );
      const html = renderToString(<ConditionEditor node={node} doc={doc} onChange={() => {}} />);
      expect(html).toContain(`data-cond="${node.id}"`);
      const d = structuredClone(doc);
      d.assertions.pass.push(node);
      app.set({ doc: d, selection: { kind: "condition", id: node.id } });
      expect(renderToString(<Inspector />)).toContain("PASS condition");
    });
  }

  for (const spec of [...schema.constraints, ...schema.bindings]) {
    it(`renders the fields of ${spec.type_id}`, () => {
      const html = renderToString(
        <Fields fields={spec.fields} params={{}} onChange={() => {}} env={{ doc, params: {} }} />,
      );
      expect(typeof html).toBe("string");
    });
  }

  it("says a map.name that is its directory's folder name is not the CARLA world", () => {
    expect(mapNameHelp({ name: "autoware", directory: "/maps/SampleTwin/autoware/" })).toContain(
      "CARLA world",
    );
    expect(mapNameHelp({ name: "autoware", directory: "C:\\maps\\autoware" })).toBeDefined();
    expect(mapNameHelp({ name: "SampleTwin", directory: "/maps/autoware" })).toBeUndefined();
    expect(mapNameHelp({ name: "autoware" })).toBeUndefined();
    const d = structuredClone(doc);
    d.map = { ...(d.map ?? {}), name: "autoware", directory: "/maps/autoware" };
    app.set({ doc: d, selection: { kind: "scenario" } });
    expect(renderToString(<Inspector />)).toContain("should be the CARLA world");
  });

  it("renders the scenario, entity and advanced inspectors", () => {
    expect(renderToString(<Inspector />)).toContain("Scenario");
    app.set({ selection: { kind: "entity", id: "ego" } });
    expect(renderToString(<Inspector />)).toContain("Goal");
    app.set({ selection: { kind: "advanced" } });
    expect(renderToString(<Inspector />)).toContain("parameters");
  });

  it("offers an area's side as left, right or none, and says it when set", () => {
    const spec = conditionSpec("area_distance");
    const side = spec?.fields.find((f) => f.name === "side");
    expect(side?.options.map((o) => o.value)).toEqual(["left", "right"]);
    const html = renderToString(
      <Fields
        fields={side ? [side] : []}
        params={{}}
        onChange={() => {}}
        env={{ doc, params: {} }}
      />,
    );
    expect(html).toContain("— none —");
    const node = newCondition("area_distance");
    node.params = { ...node.params, ground: "LINESTRING", attributes: "type=road_border" };
    const plain = describeCondition(doc, node);
    expect(plain).not.toContain("Side");
    node.params.side = "left";
    const sided = describeCondition(doc, node);
    expect(sided).toContain("Side: Left of the subject");
    expect(sided).toContain("Attributes: type=road_border");
  });
});
