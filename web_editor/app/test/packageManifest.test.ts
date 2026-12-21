import { readFileSync } from "node:fs";
import { beforeEach, describe, expect, it } from "vitest";
import {
  compareReleases,
  FRAMEWORK_VERSION,
  readManifest,
  upgradeScript,
  upgradeStatus,
} from "../src/model/packageManifest";
import { schema } from "../src/model/schema";
import { loadYaml } from "../src/model/yaml";
import { app, importYaml } from "../src/state/app";

const fixture = readFileSync(new URL("./fixtures/package_manifest.yaml", import.meta.url), "utf8");
const manifest = () => {
  const read = readManifest(loadYaml(fixture));
  if (!read) throw new Error("the fixture is no manifest");
  return read;
};

describe("package manifests", () => {
  it("reads what the upgrade needs", () => {
    expect(manifest()).toEqual({
      scenarioId: "my_cut_in",
      title: "Cut in",
      distribution: "my-cut-in-scenario",
      frameworkVersion: "34.12.0",
      frameworkSource: "version",
      documentPath: "src/my_cut_in_scenario/document.yaml",
      documentFormat: 1,
    });
  });

  it("is not a document", () => {
    expect(readManifest(schema.templates.starter)).toBeNull();
    expect(readManifest({ format_version: 4 })).toBeNull();
    expect(readManifest(null)).toBeNull();
  });

  it("falls back to the editor version a git or path export records", () => {
    const data = loadYaml(fixture) as Record<string, any>;
    data.autoware_carla_scenario = { source: "git", commit: "abc" };
    data.generated_by.editor_version = "34.11.0";
    expect(readManifest(data)?.frameworkVersion).toBe("34.11.0");
    delete data.generated_by;
    expect(readManifest(data)?.frameworkVersion).toBeNull();
  });

  it("orders releases by their numbers", () => {
    expect(compareReleases("34.9.0", "34.12.0")).toBeLessThan(0);
    expect(compareReleases("34.12.0", "34.12.0")).toBe(0);
    expect(compareReleases("35.0.0", "34.12.1")).toBeGreaterThan(0);
    expect(compareReleases("34.12.0.dev3+gabc", "34.12.0")).toBe(0);
  });

  it("knows whether the package is behind this editor", () => {
    expect(upgradeStatus(manifest(), "34.13.0")).toBe("older");
    expect(upgradeStatus(manifest(), "34.12.0")).toBe("current");
    expect(upgradeStatus(manifest(), "34.11.0")).toBe("newer");
    expect(upgradeStatus({ ...manifest(), frameworkVersion: null }, "34.13.0")).toBe("unknown");
  });

  it("is built with the framework's version", () => {
    const pyproject = readFileSync(
      new URL("../../../autoware_carla_scenario/pyproject.toml", import.meta.url),
      "utf8",
    );
    expect(FRAMEWORK_VERSION).toBe(/^version\s*=\s*"([^"]+)"/m.exec(pyproject)?.[1]);
  });
});

describe("the upgrade script", () => {
  it("previews before the upgrade, upgrades, previews after and compares", () => {
    const { script, checked } = upgradeScript(manifest(), "34.13.0");
    expect(checked).toBe(true);
    const at = (needle: string) => {
      const i = script.indexOf(needle);
      expect(i, needle).toBeGreaterThanOrEqual(0);
      return i;
    };
    const before = at(
      "autoware-carla-scenario[mini-carla,rerun]==34.12.0' --with 'stl-driver==34.12.0'",
    );
    const upgrade = at(
      "uvx --from 'autoware-carla-scenario==34.13.0' scenario-document upgrade my_cut_in_scenario\n",
    );
    const after = at(
      "autoware-carla-scenario[mini-carla,rerun]==34.13.0' --with 'stl-driver==34.13.0'",
    );
    const compare = at("scenario-document compare-runs before/run after/run");
    expect(before).toBeLessThan(upgrade);
    expect(upgrade).toBeLessThan(after);
    expect(after).toBeLessThan(compare);
    expect(script).toContain("my_cut_in_scenario/src/my_cut_in_scenario/document.yaml -o before");
    expect(script).toContain("upgrade my_cut_in_scenario -n");
  });

  it("only upgrades a package whose release cannot run its preview", () => {
    const old = { ...manifest(), frameworkVersion: "34.9.0" };
    const { script, checked } = upgradeScript(old, "34.13.0");
    expect(checked).toBe(false);
    expect(script).toContain("scenario-document upgrade my_cut_in_scenario");
    expect(script).not.toContain("compare-runs");
  });
});

describe("importing", () => {
  beforeEach(() => app.set({ upgradePackage: null, toast: null }));

  it("a manifest explains its package's upgrade instead of opening a draft", () => {
    const drafts = app.get().drafts.length;
    importYaml(fixture, "manifest.yaml");
    expect(app.get().upgradePackage?.scenarioId).toBe("my_cut_in");
    expect(app.get().drafts.length).toBe(drafts);
  });
});
