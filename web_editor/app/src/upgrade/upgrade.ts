// The one-click upgrade of an exported Scenario Package, in the browser
// (docs/scenario_editor.md, "Upgrading an exported package"): the CLI's
// `scenario-document upgrade` and `compare-runs`, run in Pyodide.
//
//   1. the scenario's preview on the release the package was exported with,
//      from that release's bundle on the site (`<site>/<old>/editor/wheels/`);
//   2. the upgrade, in this editor's bundle: the package exported again from
//      its document, locked from this release's lock template
//      (`lock-template.json`, authoring/package_lock.py) since uv does not
//      run in a browser;
//   3. the preview of the upgraded document, on this release;
//   4. the two runs compared.

import { type PackageManifest, readManifest } from "../model/packageManifest";
import { loadYaml } from "../model/yaml";
import type { RunComparison, UpgradeOutcome } from "../preview/client";
import type { PreviewOutcome } from "../preview/types";
import type { PackageFolder } from "./folder";

export const MANIFEST_PATH = "scenario/manifest.yaml";

/** What the upgrade needs of a preview worker (PreviewClient). */
export interface PreviewWorker {
  run(
    document: string,
    map: { osm: ArrayBuffer; xodr: string },
    progress?: (message: string) => void,
    options?: { cache?: boolean; returnRun?: boolean },
  ): Promise<PreviewOutcome & { run?: Record<string, string> }>;
  upgrade(
    files: Record<string, Uint8Array>,
    template: string,
    progress?: (message: string) => void,
  ): Promise<UpgradeOutcome>;
  compare(before: Record<string, string>): Promise<RunComparison>;
  dispose(): void;
}

export interface UpgradeEnvironment {
  /** A worker on the bundle at *wheels* (a URL ending in a slash). */
  worker(wheels: string): PreviewWorker;
  /** This editor's bundle. */
  wheels: string;
  /** The site's root, where each release's editor is (`<site>/<version>/editor/`). */
  site: string;
  /** This release's lock template, or null when the site has none. */
  template(): Promise<string | null>;
  /** The map the document names (its `map` section), or null when the
   *  editor has no map for it. */
  map(
    docMap: Record<string, unknown> | undefined,
  ): Promise<{ osm: ArrayBuffer; xodr: string } | null>;
}

export interface BrowserUpgrade {
  manifest: PackageManifest;
  outcome: UpgradeOutcome;
  /** The runs before and after, compared; null when they were not. */
  comparison: RunComparison | null;
  /** Why the runs were not compared, when they were not. */
  uncompared: string | null;
}

export class UpgradeError extends Error {}

const decoder = new TextDecoder();

/** The package's manifest, from its folder. */
export function manifestOf(folder: PackageFolder): PackageManifest {
  const bytes = folder.files[MANIFEST_PATH];
  if (!bytes)
    throw new UpgradeError(
      `${folder.name} has no ${MANIFEST_PATH}: choose the folder of a package the editor exported.`,
    );
  const manifest = readManifest(loadYaml(decoder.decode(bytes)));
  if (!manifest)
    throw new UpgradeError(`${folder.name}/${MANIFEST_PATH} is not a package manifest.`);
  return manifest;
}

/** The document's path in the package. */
function documentPath(manifest: PackageManifest): string {
  return manifest.documentPath ?? `src/${manifest.scenarioId}_scenario/document.yaml`;
}

/** The document's `map` section (a document may be wrapped in `document:`). */
export function documentMap(text: string): Record<string, unknown> | undefined {
  const record = (v: unknown) =>
    v && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : undefined;
  const data = record(loadYaml(text));
  return record(data?.map) ?? record(record(data?.document)?.map);
}

/** The release whose bundle runs the package's preview before the upgrade:
 *  the version it pins, when it pins a release. */
export function releaseBefore(manifest: PackageManifest): string | null {
  const v = manifest.frameworkVersion;
  if (!v || manifest.frameworkSource !== "version") return null;
  return /^\d+(\.\d+)*$/.test(v) ? v : null;
}

/** Upgrade the package in *folder* to this editor's release, and compare
 *  its preview before and after. Writes nothing: the caller writes the
 *  outcome's files back. */
export async function upgradeInBrowser(
  folder: PackageFolder,
  env: UpgradeEnvironment,
  progress: (message: string) => void = () => {},
): Promise<BrowserUpgrade> {
  const manifest = manifestOf(folder);
  const template = await env.template();
  if (!template)
    throw new UpgradeError(
      "This site has no lock template for its release (a development build of the editor), " +
        "so it cannot lock the upgraded package: run the commands below instead.",
    );
  const docPath = documentPath(manifest);
  const docBytes = folder.files[docPath];
  if (!docBytes)
    throw new UpgradeError(`${folder.name} has no ${docPath}, the package's document.`);
  const docBefore = decoder.decode(docBytes);
  const map = await env.map(documentMap(docBefore));
  let uncompared: string | null = map
    ? null
    : "The editor has no map for the scenario: load it in the Map dialog to compare the runs.";

  // 1. Before, on the package's own release.
  let before: Record<string, string> | null = null;
  const old = releaseBefore(manifest);
  if (!uncompared && !old)
    uncompared =
      manifest.frameworkSource && manifest.frameworkSource !== "version"
        ? `The package depends on the framework from a ${manifest.frameworkSource === "path" ? "local path" : "git commit"}, not a release, so there is no preview to compare with.`
        : "The package does not record the release it was exported with.";
  if (map && old) {
    const worker = env.worker(new URL(`${old}/editor/wheels/`, env.site).href);
    try {
      const outcome = await worker.run(docBefore, map, (m) => progress(`Before (${old}): ${m}`), {
        cache: false,
        returnRun: true,
      });
      if (outcome.run && Object.keys(outcome.run).length) before = outcome.run;
      else uncompared = `The preview on ${old} wrote no run to compare.`;
    } catch (e) {
      uncompared = `The preview on ${old} failed: ${e instanceof Error ? e.message.split("\n")[0] : String(e)}`;
    } finally {
      worker.dispose();
    }
  }

  // 2-4. The upgrade, the preview after it, and the comparison.
  const worker = env.worker(env.wheels);
  try {
    const outcome = await worker.upgrade(folder.files, template, progress);
    let comparison: RunComparison | null = null;
    if (map && before) {
      const updated = outcome.files[docPath];
      const docAfter = updated ? decoder.decode(updated) : docBefore;
      await worker.run(docAfter, map, (m) => progress(`After: ${m}`));
      progress("Comparing the runs…");
      comparison = await worker.compare(before);
    }
    return { manifest, outcome, comparison, uncompared };
  } finally {
    worker.dispose();
  }
}
