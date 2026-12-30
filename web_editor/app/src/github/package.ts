// A commit of a scenario package's document, with the files generated from
// it: the package exported again in the browser, as `scenario-document
// upgrade` does (src/upgrade/), from the document as edited. By default on
// the release the package was exported with, so that the commit changes what
// the edit changes and nothing else; or on this editor's, which upgrades the
// package too.

import { FRAMEWORK_VERSION, type PackageManifest, readManifest } from "../model/packageManifest";
import { loadYaml } from "../model/yaml";
import type { UpgradeOutcome } from "../preview/client";
import { skipped } from "../upgrade/folder";
import { MANIFEST_PATH, releaseBefore } from "../upgrade/upgrade";
import type { FileChange, GitHubSource, RepoFile } from "./client";

/** Which release regenerates the package's files: the package's own, this
 *  editor's (an upgrade as well), or none (the document alone). */
export type CommitMode = "package" | "upgrade" | "document";

/** Files the regeneration does not read: none it writes is this large. */
const LARGEST_READ = 5 * 1024 * 1024;

export class RegenerateError extends Error {}

/** What the commit needs of the editor (the site, the preview's worker). */
export interface RegenerateEnvironment {
  /** The bundle of *release* (`<site>/<release>/editor/wheels/`) and its
   *  lock template, or null when the site has no template for it. */
  release(release: string): Promise<{ wheels: string; template: string } | null>;
  /** Export the package in *files* again, on the bundle at *wheels*. */
  upgrade(
    wheels: string,
    files: Record<string, Uint8Array>,
    template: string,
    progress: (message: string) => void,
  ): Promise<UpgradeOutcome>;
  /** A file of the repository. */
  read(file: RepoFile): Promise<Uint8Array>;
}

export interface PackageCommit {
  /** The package's folder in the repository ("" for its root). */
  root: string;
  manifest: PackageManifest;
  /** The release that wrote the files. */
  release: string;
  /** The release the package was exported with, when it says. */
  before: string | null;
  changes: FileChange[];
  warnings: string[];
}

/** The folder of the exported package *documentPath* is the document of: the
 *  nearest one above it with a `scenario/manifest.yaml`; null for a document
 *  in no package. */
export function packageRoot(files: RepoFile[], documentPath: string): string | null {
  const paths = new Set(files.map((f) => f.path));
  const dirs = documentPath.split("/").slice(0, -1);
  for (let n = dirs.length; n >= 0; n--) {
    const prefix = dirs
      .slice(0, n)
      .map((d) => `${d}/`)
      .join("");
    if (paths.has(`${prefix}${MANIFEST_PATH}`)) return prefix.replace(/\/$/, "");
  }
  return null;
}

const decoder = new TextDecoder();

async function inBatches<T, R>(items: T[], size: number, fn: (item: T) => Promise<R>) {
  const out: R[] = [];
  for (let i = 0; i < items.length; i += size)
    out.push(...(await Promise.all(items.slice(i, i + size).map(fn))));
  return out;
}

/** The changes a commit of *text* as the source's document makes: the
 *  document, and the package's files generated from it on the release *mode*
 *  names; null when the document is in no exported package. */
export async function packageCommit(
  source: GitHubSource,
  text: string,
  files: RepoFile[],
  mode: Exclude<CommitMode, "document">,
  env: RegenerateEnvironment,
  progress: (message: string) => void = () => {},
): Promise<PackageCommit | null> {
  const root = packageRoot(files, source.path);
  if (root === null) return null;
  const at = root ? `${root}/` : "";
  const manifestFile = files.find((f) => f.path === `${at}${MANIFEST_PATH}`);
  const manifestData: unknown = manifestFile
    ? loadYaml(decoder.decode(await env.read(manifestFile)))
    : null;
  const manifest = manifestData ? readManifest(manifestData) : null;
  if (!manifest) throw new RegenerateError(`${at}${MANIFEST_PATH} is not a package manifest.`);
  const docPath = source.path.slice(at.length);
  if (manifest.documentPath && manifest.documentPath !== docPath)
    throw new RegenerateError(
      `${source.path} is not the document of the package in ${root || "the repository's root"}, ` +
        `which is ${at}${manifest.documentPath}.`,
    );
  const before = releaseBefore(manifest);
  let release: string;
  if (mode === "upgrade") release = FRAMEWORK_VERSION;
  else if (before) release = before;
  else
    throw new RegenerateError(
      manifest.frameworkSource && manifest.frameworkSource !== "version"
        ? `The package depends on the framework from a ${manifest.frameworkSource === "path" ? "local path" : "git commit"}, not a release, so the editor cannot export it again on its release.`
        : "The package does not record the release it was exported with.",
    );
  const bundle = await env.release(release);
  if (!bundle)
    throw new RegenerateError(
      `The site has no lock template for ${release}, so the editor cannot export the package on it.`,
    );

  const template =
    mode === "package" ? keepRuntime(bundle.template, manifestData) : bundle.template;

  progress(`Reading the package's files…`);
  const wanted = files.filter(
    (f) =>
      f.path.startsWith(at) &&
      !skipped(f.path.slice(at.length)) &&
      (f.size === undefined || f.size <= LARGEST_READ),
  );
  const read: Record<string, Uint8Array> = {};
  await inBatches(wanted, 8, async (f) => {
    read[f.path.slice(at.length)] = await env.read(f);
  });
  read[docPath] = new TextEncoder().encode(text);

  let outcome: UpgradeOutcome;
  try {
    outcome = await env.upgrade(bundle.wheels, read, template, progress);
  } catch (e) {
    const why = e instanceof Error ? e.message.split("\n")[0] : String(e);
    throw new RegenerateError(`The package could not be exported again on ${release}: ${why}`);
  }
  // The document as written, unless a migration (an upgrade's) changed it.
  const changes: FileChange[] = [
    { path: source.path, content: outcome.files[docPath] ?? read[docPath] },
  ];
  for (const p of [...outcome.added, ...outcome.updated])
    if (p !== docPath && outcome.files[p])
      changes.push({ path: `${at}${p}`, content: outcome.files[p] });
  for (const p of outcome.removed) changes.push({ path: `${at}${p}`, content: null });
  return { root, manifest, release, before, changes, warnings: outcome.warnings };
}

/** *template* recording the interpreter and the uv the package records
 *  (its manifest's `runtime`), not those of the machine that made the
 *  template: the lock does not depend on them, and an edit of the document
 *  should not change the package's `.python-version` or its uv. */
export function keepRuntime(template: string, manifest: unknown): string {
  const runtime = (manifest as { runtime?: Record<string, unknown> } | null)?.runtime;
  if (!runtime || typeof runtime !== "object") return template;
  const parsed = JSON.parse(template) as Record<string, unknown>;
  for (const key of ["python", "uv"])
    if (typeof runtime[key] === "string" && typeof parsed[key] === "string")
      parsed[key] = runtime[key];
  return JSON.stringify(parsed);
}

/** The pull request's text for a commit of *what* (null: the document alone). */
export function pullRequestBody(path: string, what: PackageCommit | null): string {
  if (!what)
    return (
      `Edits \`${path}\` in the Scenario Editor.\n\n` +
      "Only the document is committed: run `uv run scenario-document upgrade .` in the " +
      "package to bring its generated files in step with it.\n"
    );
  const files = what.changes
    .map((c) => `- \`${c.path}\`${c.content === null ? " (removed)" : ""}`)
    .join("\n");
  const upgrade =
    what.before && what.before !== what.release
      ? `\n\nThis also **upgrades the package** from autoware-carla-scenario ${what.before} to ${what.release}.`
      : "";
  const warnings = what.warnings.length
    ? `\n\nThe export said:\n\n${what.warnings.map((w) => `- ${w}`).join("\n")}`
    : "";
  return (
    `Edits \`${path}\` in the Scenario Editor, with the package's files generated from it ` +
    `(exported again on autoware-carla-scenario ${what.release}, in the browser).${upgrade}\n\n` +
    `${files}${warnings}\n`
  );
}
