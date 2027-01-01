import { describe, expect, it } from "vitest";
import { distributionTarget, isOpenScenario, ssv2Batch } from "../src/ssv2/files";
import { mapBlock, ssv2Report } from "../src/ssv2/import";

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

const distribution = {
  name: "lane_change.distribution.xosc",
  text: '<OpenSCENARIO><ParameterValueDistribution><ScenarioFile filepath="lane_change.xosc"/></ParameterValueDistribution></OpenSCENARIO>',
};

describe("ssv2Batch", () => {
  it("tells an OpenSCENARIO file from a scenario document", () => {
    expect(isOpenScenario(scenario)).toBe(true);
    expect(isOpenScenario(xosc)).toBe(true);
    expect(isOpenScenario(document)).toBe(false);
  });

  it("converts the scenario, with the catalogs dropped beside it", () => {
    const found = ssv2Batch([catalog, scenario, document]);
    expect(found?.jobs).toEqual([{ scenario: "cut_in.yaml", others: ["vehicles.yaml"] }]);
    expect(found?.files.map((f) => f.name)).toEqual(["vehicles.yaml", "cut_in.yaml"]);
  });

  it("converts a distribution through the scenario it names", () => {
    const found = ssv2Batch([xosc, distribution]);
    expect(found?.jobs).toEqual([{ scenario: distribution.name, others: [xosc.name] }]);
  });

  it("converts every scenario of a folder in one batch, each with the catalogs", () => {
    const other = { name: "stop.xosc", text: "<OpenSCENARIO><Storyboard/></OpenSCENARIO>" };
    const found = ssv2Batch([scenario, catalog, xosc, distribution, other]);
    expect(found?.jobs).toEqual([
      { scenario: "cut_in.yaml", others: ["vehicles.yaml"] },
      { scenario: distribution.name, others: [xosc.name, "vehicles.yaml"] },
      { scenario: "stop.xosc", others: ["vehicles.yaml"] },
    ]);
    expect(found?.files).toHaveLength(5);
  });

  it("finds nothing among scenario documents", () => {
    expect(ssv2Batch([document])).toBeNull();
  });

  it("refuses catalogs alone, two files of one name and a path", () => {
    expect(() => ssv2Batch([catalog])).toThrow(/no scenario/);
    expect(() => ssv2Batch([scenario, { ...scenario }])).toThrow(/two files are named cut_in.yaml/);
    expect(() => ssv2Batch([{ ...xosc, name: "a/b.xosc" }])).toThrow(/not a file name/);
  });
});

describe("distributionTarget", () => {
  it("reads the scenario a distribution names, in XML and in YAML", () => {
    expect(distributionTarget(distribution.text)).toBe("lane_change.xosc");
    expect(
      distributionTarget(
        "OpenSCENARIO:\n  ParameterValueDistribution:\n    ScenarioFile:\n      filepath: ../scenarios/cut_in.yaml\n",
      ),
    ).toBe("cut_in.yaml");
    expect(
      distributionTarget("ParameterValueDistribution: {ScenarioFile: {filepath: a.yaml}}"),
    ).toBe("a.yaml");
    expect(distributionTarget("<OpenSCENARIO><Storyboard/></OpenSCENARIO>")).toBeNull();
  });
});

describe("ssv2Report", () => {
  it("reports each scenario: its documents, opened in order, or its error", () => {
    const opened: string[] = [];
    const said = { severity: "warning" as const, path: "Storyboard", message: "m" };
    const report = ssv2Report(
      [
        {
          scenario: "a.yaml",
          conversions: [
            { document: "id: a_0", diagnostics: [said] },
            { document: "id: a_1", diagnostics: [] },
          ],
        },
        { scenario: "b.xosc", error: "Traceback ...\nSsv2Error: no Storyboard" },
        { scenario: "c.yaml", conversions: [{ document: "id: c", diagnostics: [] }] },
      ],
      (text) => {
        opened.push(text);
        const id = text.slice(4);
        return { id, title: id.toUpperCase() };
      },
    );
    expect(opened).toEqual(["id: a_0", "id: a_1", "id: c"]);
    expect(report.scenarios.map((s) => [s.scenario, s.error, s.documents.length])).toEqual([
      ["a.yaml", null, 2],
      ["b.xosc", "Traceback ...\nSsv2Error: no Storyboard", 0],
      ["c.yaml", null, 1],
    ]);
    expect(report.scenarios[0].documents[0]).toEqual({
      id: "a_0",
      title: "A_0",
      diagnostics: [said],
    });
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
