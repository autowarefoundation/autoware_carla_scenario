import { describe, expect, it } from "vitest";
import { isOpenScenario, ssv2Files } from "../src/ssv2/files";
import { mapBlock } from "../src/ssv2/import";

const scenario = {
  name: "cut_in.yaml",
  text: "ScenarioModifiers:\n  ScenarioModifier: []\nOpenSCENARIO:\n  FileHeader: {}\n  Storyboard:\n    Init: {}\n",
};
const catalog = {
  name: "vehicles.yaml",
  text: "OpenSCENARIO:\n  FileHeader: {}\n  Catalog:\n    name: vehicles\n",
};
const xosc = { name: "lane_change.xosc", text: "<OpenSCENARIO><Storyboard/></OpenSCENARIO>" };
const document = { name: "draft.yaml", text: "version: 1\nid: x\nentities: []\n" };

describe("ssv2Files", () => {
  it("tells an OpenSCENARIO file from a scenario document", () => {
    expect(isOpenScenario(scenario)).toBe(true);
    expect(isOpenScenario(xosc)).toBe(true);
    expect(isOpenScenario(document)).toBe(false);
  });

  it("converts the scenario, with the catalogs dropped beside it", () => {
    const found = ssv2Files([catalog, scenario, document]);
    expect(found?.scenario.name).toBe("cut_in.yaml");
    expect(found?.others.map((f) => f.name)).toEqual(["vehicles.yaml"]);
  });

  it("converts a distribution through the scenario it names", () => {
    const distribution = {
      name: "lane_change.distribution.xosc",
      text: "<OpenSCENARIO><ParameterValueDistribution/></OpenSCENARIO>",
    };
    const found = ssv2Files([xosc, distribution]);
    expect(found?.scenario.name).toBe(distribution.name);
    expect(found?.others.map((f) => f.name)).toEqual([xosc.name]);
  });

  it("finds nothing among scenario documents", () => {
    expect(ssv2Files([document])).toBeNull();
  });

  it("refuses two scenarios at once, and catalogs alone", () => {
    expect(() => ssv2Files([scenario, xosc])).toThrow(/one scenario_simulator_v2 scenario/);
    expect(() => ssv2Files([catalog])).toThrow(/no scenario/);
  });
});

describe("mapBlock", () => {
  it("names a site's map by its group, the user's own by its file", () => {
    const base = {
      lanelets: {} as never,
      osm: new ArrayBuffer(0),
      xodr: "",
      projector: null,
      geoReference: null,
    };
    expect(
      mapBlock({
        ...base,
        source: { kind: "builtin", key: "nishishinjuku" },
        name: "nishishinjuku.osm",
      }),
    ).toEqual({
      group: "nishishinjuku",
    });
    expect(mapBlock({ ...base, source: { kind: "user", key: "k" }, name: "town.osm" })).toEqual({
      lanelet2_path: "town.osm",
    });
  });
});
