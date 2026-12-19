// An exported Scenario Package's manifest (`scenario/manifest.yaml`,
// authoring/package_export.py), read to tell its author how to bring the
// package to this editor's release: `scenario-document upgrade` re-exports it,
// and `compare-runs` checks that the upgrade kept the scenario
// (docs/scenario_editor.md, "Upgrading an exported package").

/** The framework release this editor was built from. */
declare const __FRAMEWORK_VERSION__: string;

export const FRAMEWORK_VERSION: string =
  typeof __FRAMEWORK_VERSION__ === "string" ? __FRAMEWORK_VERSION__ : "0.0.0";

/** The first release whose STL driver is on PyPI, so the first a package's
 *  preview can run on from its release alone (`--with stl-driver==X`). */
export const FIRST_COMPARABLE_RELEASE = "34.12.0";

export interface PackageManifest {
  scenarioId: string;
  title: string;
  /** The distribution (`my-cut-in-scenario`). */
  distribution: string | null;
  /** The framework release the package was exported with, when it says. */
  frameworkVersion: string | null;
  /** How the package depends on the framework: "version", "git" or "path". */
  frameworkSource: string | null;
  /** The document, relative to the package. */
  documentPath: string | null;
  documentFormat: number | null;
}

function record(value: unknown): Record<string, unknown> | null {
  return value && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

function text(value: unknown): string | null {
  return typeof value === "string" && value ? value : null;
}

/** *data*, as a package manifest; null when it is not one (a manifest has a
 *  `format_version` and a `scenario` section with an `id`). */
export function readManifest(data: unknown): PackageManifest | null {
  const root = record(data);
  if (!root || typeof root.format_version !== "number") return null;
  const scenario = record(root.scenario);
  const id = text(scenario?.id);
  if (!scenario || !id) return null;
  const pin = record(root.autoware_carla_scenario);
  const generatedBy = record(root.generated_by);
  const files = record(root.files);
  const format = scenario.document_version;
  return {
    scenarioId: id,
    title: text(scenario.title) ?? id,
    distribution: text(scenario.package),
    frameworkVersion: text(pin?.version) ?? text(generatedBy?.editor_version),
    frameworkSource: text(pin?.source),
    documentPath: text(files?.document),
    documentFormat: typeof format === "number" ? format : null,
  };
}

/** Compare two releases (`34.12.0`, `34.12.0.dev3+g...`) by their numbers:
 *  negative when *a* is older. A pre-release suffix is ignored. */
export function compareReleases(a: string, b: string): number {
  const parts = (v: string) =>
    (/^\d+(?:\.\d+)*/.exec(v)?.[0] ?? "0").split(".").map((n) => Number.parseInt(n, 10));
  const x = parts(a);
  const y = parts(b);
  for (let i = 0; i < Math.max(x.length, y.length); i++) {
    const d = (x[i] ?? 0) - (y[i] ?? 0);
    if (d) return d;
  }
  return 0;
}

export type UpgradeStatus = "older" | "current" | "newer" | "unknown";

export function upgradeStatus(
  manifest: PackageManifest,
  editor: string = FRAMEWORK_VERSION,
): UpgradeStatus {
  if (!manifest.frameworkVersion) return "unknown";
  const order = compareReleases(manifest.frameworkVersion, editor);
  return order < 0 ? "older" : order > 0 ? "newer" : "current";
}

/** The package's directory as the commands name it. */
function packageDir(manifest: PackageManifest): string {
  return `${manifest.scenarioId}_scenario`;
}

/** The shell script that upgrades the package to *editor* and, where its
 *  release can run its preview, checks that the upgrade kept the scenario:
 *  the preview before (on the package's release), the upgrade, the preview
 *  after (on *editor*), and the comparison. */
export function upgradeScript(
  manifest: PackageManifest,
  editor: string = FRAMEWORK_VERSION,
): { script: string; checked: boolean } {
  const pkg = packageDir(manifest);
  const doc = `${pkg}/${manifest.documentPath ?? `src/${pkg}/document.yaml`}`;
  const tool = `uvx --from 'autoware-carla-scenario==${editor}' scenario-document`;
  const upgrade = [
    "# List what the upgrade changes, then upgrade (commit the package first)",
    `${tool} upgrade ${pkg} -n`,
    `${tool} upgrade ${pkg}`,
  ];
  const old = manifest.frameworkVersion;
  if (!old || compareReleases(old, FIRST_COMPARABLE_RELEASE) < 0) {
    return { script: upgrade.join("\n"), checked: false };
  }
  const preview = (version: string, out: string) =>
    `uvx --from 'autoware-carla-scenario[mini-carla,rerun]==${version}' ` +
    `--with 'stl-driver==${version}' \\\n  python -m autoware_carla_scenario.authoring.preview ` +
    `${doc} -o ${out} --xodr MAP.xodr --osm MAP.osm`;
  const script = [
    "# The scenario's preview on the release it was exported with",
    preview(old, "before"),
    ...upgrade,
    "# The same preview on this release, and the two runs compared",
    preview(editor, "after"),
    `${tool} compare-runs before/run after/run`,
  ];
  return { script: script.join("\n"), checked: true };
}
