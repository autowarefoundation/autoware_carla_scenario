import { describe, expect, it } from "vitest";
import {
  distributionTarget,
  firstOfEachName,
  isOpenScenario,
  mentions,
  ssv2Batch,
} from "../src/ssv2/files";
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

describe("distributionTarget, in the forms scenario_test_runner writes", () => {
  it("takes the last part of a $(find-pkg-share ...) path, in XML and YAML", () => {
    expect(
      distributionTarget(
        '<ParameterValueDistribution><ScenarioFile filepath="$(find-pkg-share scenario_test_runner)/scenario/lane_change.xosc"/>',
      ),
    ).toBe("lane_change.xosc");
    expect(
      distributionTarget(
        "ParameterValueDistribution:\n  ScenarioFile:\n    filepath: $(find-pkg-share scenario_test_runner)/scenario/cut_in.yaml\n",
      ),
    ).toBe("cut_in.yaml");
    expect(
      distributionTarget(
        "ScenarioFile:\n  filepath: '$(find-pkg-share pkg)/scenario/cut_in.yaml'  # the base\n",
      ),
    ).toBe("cut_in.yaml");
    expect(
      distributionTarget("ScenarioFile:\n  filepath: $(find-pkg-share pkg)/a.yaml  # the base\n"),
    ).toBe("a.yaml");
  });

  it("keeps a quoted path's spaces, and a comma in a file name", () => {
    expect(distributionTarget('<ScenarioFile filepath="my scenarios/cut in.xosc"/>')).toBe(
      "cut in.xosc",
    );
    expect(distributionTarget('ScenarioFile:\n  filepath: "my dir/cut in.yaml"\n')).toBe(
      "cut in.yaml",
    );
    expect(distributionTarget('<ScenarioFile filepath="a,b.xosc"/>')).toBe("a,b.xosc");
    expect(distributionTarget("ScenarioFile:\n  filepath: dir/a,b.yaml\n")).toBe("a,b.yaml");
  });
});

describe("ssv2Batch pairs a distribution with its scenario", () => {
  const base = { name: "lane_change.xosc", text: "<OpenSCENARIO><Storyboard/></OpenSCENARIO>" };
  const distributionOf = (filepath: string) => ({
    name: "lane_change.distribution.xosc",
    text: `<OpenSCENARIO><ParameterValueDistribution><ScenarioFile filepath="${filepath}"/></ParameterValueDistribution></OpenSCENARIO>`,
  });

  it("through a $(find-pkg-share ...) path", () => {
    const d = distributionOf("$(find-pkg-share scenario_test_runner)/scenario/lane_change.xosc");
    expect(ssv2Batch([base, d, catalog])?.jobs).toEqual([
      { scenario: d.name, others: ["lane_change.xosc", "vehicles.yaml"] },
    ]);
  });

  it("given a file name its text holds, when the path names no dropped file", () => {
    const d = {
      name: "d.xosc",
      text: "<OpenSCENARIO><ParameterValueDistribution><!-- varies lane_change.xosc --><ScenarioFile/></ParameterValueDistribution></OpenSCENARIO>",
    };
    // Which is still converted on its own.
    expect(ssv2Batch([base, d])?.jobs).toEqual([
      { scenario: base.name, others: [] },
      { scenario: "d.xosc", others: [base.name] },
    ]);
  });

  it("with every other file, when it names none of them", () => {
    const d = distributionOf("elsewhere.xosc");
    expect(ssv2Batch([base, d, catalog])?.jobs).toEqual([
      { scenario: "lane_change.xosc", others: ["vehicles.yaml"] },
      { scenario: d.name, others: ["lane_change.xosc", "vehicles.yaml"] },
    ]);
  });
});

describe("firstOfEachName", () => {
  it("keeps the shallowest of each name, then the first by code point", () => {
    const files = [
      { name: "a.yaml", path: "x/deep/a.yaml" },
      { name: "b.yaml", path: "x/b.yaml" },
      { name: "a.yaml", path: "x/a.yaml" },
      { name: "b.yaml", path: "X/b.yaml" },
      { name: "c.yaml", path: "y/c.yaml" },
    ];
    const { kept, skipped } = firstOfEachName(files);
    // "X" (U+0058) sorts before "x" (U+0078), which localeCompare would not.
    expect(kept.map((f) => f.path)).toEqual(["X/b.yaml", "x/a.yaml", "y/c.yaml"]);
    expect(skipped.map((f) => f.path)).toEqual(["x/b.yaml", "x/deep/a.yaml"]);
    // Whatever order the files came in.
    expect(firstOfEachName([...files].reverse())).toEqual({ kept, skipped });
  });
});

describe("mentions", () => {
  it("finds a whole file name only", () => {
    expect(mentions('filepath="dir/a.yaml"', "a.yaml")).toBe(true);
    expect(mentions("a.yaml", "a.yaml")).toBe(true);
    expect(mentions("# like a.yaml\n", "a.yaml")).toBe(true);
    expect(mentions("filepath: data.yaml", "a.yaml")).toBe(false);
    expect(mentions("filepath: a.yaml.bak", "a.yaml")).toBe(false);
    expect(mentions("filepath: a+yaml", "a.yaml")).toBe(false);
  });
});

describe("ssv2Batch converts every scenario a distribution does not name", () => {
  const Y = (name: string) => ({
    name,
    text: "OpenSCENARIO:\n  FileHeader: {}\n  Storyboard:\n    Init: {}\n",
  });
  const DY = (scenarioFile: string) => ({
    name: "d.yaml",
    text: `OpenSCENARIO:\n  ParameterValueDistribution:\n    ${scenarioFile}\n`,
  });

  it("when its target is not dropped, even if its text names another", () => {
    const found = ssv2Batch([
      Y("a.yaml"),
      Y("b.yaml"),
      DY("ScenarioFile:\n filepath: missing.yaml  # like b.yaml"),
    ]);
    expect(found?.jobs).toEqual([
      { scenario: "a.yaml", others: [] },
      { scenario: "b.yaml", others: [] },
      { scenario: "d.yaml", others: ["b.yaml"] },
    ]);
  });

  it("when it has no ScenarioFile, and a name is part of another", () => {
    const found = ssv2Batch([Y("a.yaml"), Y("data.yaml"), DY("Deterministic: {} # data.yaml")]);
    expect(found?.jobs).toEqual([
      { scenario: "a.yaml", others: [] },
      { scenario: "data.yaml", others: [] },
      { scenario: "d.yaml", others: ["data.yaml"] },
    ]);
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
      ["y/a.yaml was left out"],
    );
    expect(report.notes).toEqual(["y/a.yaml was left out"]);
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
