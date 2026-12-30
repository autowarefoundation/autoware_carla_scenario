// Opening a repository's scenarios as drafts, and committing them back.

import { PROJECTOR_FILE } from "../map/coords";
import { basename, hasUserMap, type MapSource, saveUserMap } from "../map/maps";
import { remoteMap } from "../map/remote";
import type { ScenarioDocument } from "../model/doc";
import { FRAMEWORK_VERSION } from "../model/packageManifest";
import { parseDocument } from "../model/yaml";
import { patchDocumentYaml } from "../model/yamlPatch";
import { PreviewClient, wheelsUrl } from "../preview/client";
import {
  app,
  createDraft,
  exportYaml,
  mapSourceFor,
  openDraft,
  reportImported,
  toast,
  updateDraftMeta,
} from "../state/app";
import { createStore } from "../state/createStore";
import { listDrafts } from "../state/drafts";
import {
  blobSha,
  commitFiles,
  DEFAULT_REPO,
  isLfsPointer,
  linkedDocument,
  listRepo,
  openPullRequest,
  parseRepo,
  type RepoFile,
  type RepoListing,
  readBlob,
} from "./client";
import {
  type CommitMode,
  type PackageCommit,
  packageCommit,
  pullRequestBody,
  type RegenerateEnvironment,
  RegenerateError,
} from "./package";

const REPO_KEY = "acs-editor.github.repo";
const TOKEN_KEY = "acs-editor.github.token";

function read(storage: () => Storage, key: string): string | null {
  try {
    return storage().getItem(key);
  } catch {
    return null;
  }
}

function write(storage: () => Storage, key: string, value: string | null): void {
  try {
    if (value) storage().setItem(key, value);
    else storage().removeItem(key);
  } catch {
    /* private mode */
  }
}

export interface GitHubState {
  dialogOpen: boolean;
  /** The repository field's text. */
  repo: string;
  /** Kept for this tab only: other pages share this site's local storage. */
  token: string;
  listing: RepoListing | null;
  busy: string | null;
  error: string | null;
  /** Why the package's files could not be generated again: the commit then
   *  offers the other ways. */
  regenerateError: string | null;
  /** The last commit of the open draft: what it held, and its pull request. */
  committed: { draftId: string; what: PackageCommit | null; pullRequest: string | null } | null;
}

export const githubStore = createStore<GitHubState>({
  dialogOpen: false,
  repo: read(() => localStorage, REPO_KEY) ?? DEFAULT_REPO,
  token: read(() => sessionStorage, TOKEN_KEY) ?? "",
  listing: null,
  busy: null,
  error: null,
  regenerateError: null,
  committed: null,
});

export function setToken(token: string): void {
  const value = token.trim();
  write(() => sessionStorage, TOKEN_KEY, value);
  githubStore.set({ token: value });
}

/** Run *fn* with the dialog showing *busy*, then why it failed. */
async function working(busy: string, fn: () => Promise<void>): Promise<void> {
  if (githubStore.get().busy) return;
  githubStore.set({ busy, error: null });
  try {
    await fn();
  } catch (e) {
    githubStore.set({ error: e instanceof Error ? e.message : String(e) });
  } finally {
    githubStore.set({ busy: null });
  }
}

/** List the scenarios of the repository the field names. */
export async function loadRepo(): Promise<void> {
  const { repo: text, token } = githubStore.get();
  const target = parseRepo(text);
  if (!target) {
    githubStore.set({
      listing: null,
      error:
        "Give the repository as owner/name, owner/name@branch, or its GitHub URL (or that of " +
        "a folder or a file in it).",
    });
    return;
  }
  githubStore.set({ listing: null });
  await working(`Reading ${target.repo}…`, async () => {
    githubStore.set({ listing: await listRepo(target, token) });
    write(() => localStorage, REPO_KEY, text.trim());
  });
}

/** The repository's file a document's map path names: relative to the
 *  repository or to a directory above the document, or the only file of
 *  that name; gzipped or not. */
export function findMapFile(
  files: RepoFile[],
  documentPath: string,
  mapPath: unknown,
): RepoFile | null {
  if (typeof mapPath !== "string" || !mapPath) return null;
  const wanted = mapPath.replace(/\\/g, "/").replace(/^(?:\.\/)+/, "");
  const byPath = new Map(files.map((f) => [f.path, f]));
  const dirs = documentPath.split("/").slice(0, -1);
  for (let n = dirs.length; n >= 0; n--) {
    const path = [...dirs.slice(0, n), wanted].join("/");
    const found = byPath.get(path) ?? byPath.get(`${path}.gz`);
    if (found) return found;
  }
  const named = files.filter((f) => basename(f.path) === basename(wanted));
  return named.length === 1 ? named[0] : null;
}

/** The document's map: the site's; the repository's, kept in this browser as a
 *  map the user loads is; or the one its `map.source` names. */
async function mapFor(
  doc: ScenarioDocument,
  path: string,
  listing: RepoListing,
  token: string,
): Promise<MapSource | null> {
  const builtin = mapSourceFor(doc);
  if (builtin) return builtin;
  const osm = findMapFile(listing.files, path, doc.map?.lanelet2_path);
  if (!osm) return remoteMap(doc.map?.source);
  const xodr = findMapFile(listing.files, path, doc.map?.xodr_path);
  // Beside the .osm, as the framework reads it.
  const beside = osm.path.slice(0, osm.path.lastIndexOf("/") + 1) + PROJECTOR_FILE;
  const projector = listing.files.find((f) => f.path === beside);
  const key = `github-${osm.sha}-${xodr?.sha ?? "none"}${projector ? `-${projector.sha}` : ""}`;
  if (await hasUserMap(key)) return { kind: "user", key };
  const name = basename(osm.path);
  githubStore.set({ busy: `Downloading ${name}…` });
  const [osmBytes, xodrBytes, projectorBytes] = await Promise.all([
    readBlob(listing.repo, osm.sha, token),
    xodr ? readBlob(listing.repo, xodr.sha, token) : null,
    projector ? readBlob(listing.repo, projector.sha, token) : null,
  ]);
  if (isLfsPointer(osmBytes) || (xodrBytes && isLfsPointer(xodrBytes)))
    throw new Error("its files are in Git LFS, which the editor cannot read");
  await saveUserMap(
    name,
    new Blob([osmBytes]),
    xodrBytes && new Blob([xodrBytes]),
    key,
    projectorBytes && new TextDecoder().decode(projectorBytes),
  );
  return { kind: "user", key };
}

/** Open *file* of the listed repository: as a new draft, or the draft
 *  already made of this very file, with its edits. */
export async function openFromRepo(file: RepoFile): Promise<void> {
  const { listing, token } = githubStore.get();
  if (!listing) return;
  const { repo, ref } = listing;
  const existing = listDrafts().find(
    ({ github: g }) =>
      g && g.repo === repo && g.ref === ref && g.path === file.path && g.sha === file.sha,
  );
  if (existing && openDraft(existing.id)) {
    githubStore.set({ dialogOpen: false, error: null });
    toast(`Reopened your draft of ${file.path}. Delete the draft to start from GitHub's again.`);
    return;
  }
  await working(`Reading ${file.path}…`, async () => {
    const text = new TextDecoder().decode(await readBlob(repo, file.sha, token));
    const { doc, format } = parseDocument(text);
    let map: MapSource | null = null;
    let mapProblem: string | null = null;
    try {
      map = await mapFor(doc, file.path, listing, token);
    } catch (e) {
      mapProblem = e instanceof Error ? e.message : String(e);
    }
    createDraft(doc, map, { repo, ref, base: ref, path: file.path, sha: file.sha });
    githubStore.set({ dialogOpen: false });
    if (mapProblem)
      toast(`Opened ${file.path}, but not its map: ${mapProblem}. Load the map yourself.`, "error");
    else reportImported(file.path, format);
  });
}

/** The scenario package the page's URL asks for:
 *  `?package=https://github.com/owner/name/tree/main/my_scenario`. */
export function packageLink(search: string): string | null {
  return new URLSearchParams(search).get("package")?.trim() || null;
}

/** Open the scenario of the package at *link* (a GitHub URL); whether one was
 *  opened. The dialog shows the progress and stays open when the user has to
 *  act: to choose among several scenarios, or to give a token. */
export async function openPackageLink(link: string): Promise<boolean> {
  githubStore.set({ repo: link, dialogOpen: true });
  await loadRepo();
  const { listing } = githubStore.get();
  const file = listing && linkedDocument(listing);
  if (!file) return false;
  await openFromRepo(file);
  return !githubStore.get().error;
}

/** The site's root: this editor is at <site>/<version>/editor/. */
const site = () => new URL("../../", document.baseURI).href;

async function fetchText(url: string): Promise<string | null> {
  try {
    const r = await fetch(url);
    return r.ok ? await r.text() : null;
  } catch {
    return null;
  }
}

/** The editor as the commit of a package uses it: the site's releases, and a
 *  preview worker on one of them. */
export function regenerateEnvironment(token: string, repo: string): RegenerateEnvironment {
  return {
    async release(release) {
      const own = release === FRAMEWORK_VERSION;
      const wheels = own ? wheelsUrl() : new URL(`${release}/editor/wheels/`, site()).href;
      const template = await fetchText(
        own
          ? new URL("lock-template.json", document.baseURI).href
          : new URL(`${release}/editor/lock-template.json`, site()).href,
      );
      return template ? { wheels, template } : null;
    },
    async upgrade(wheels, files, template, progress) {
      const worker = new PreviewClient(wheels);
      try {
        return await worker.upgrade(files, template, progress);
      } finally {
        worker.dispose();
      }
    },
    read: async (file: RepoFile) => new Uint8Array(await readBlob(repo, file.sha, token)),
  };
}

let environment: (token: string, repo: string) => RegenerateEnvironment = regenerateEnvironment;
/** For tests: the editor the commit uses. */
export function setRegenerateEnvironment(
  make: (token: string, repo: string) => RegenerateEnvironment,
): void {
  environment = make;
}

/** Commit the open draft to *branch* of the repository it came from: with the
 *  package's files generated from it on the package's release (*mode*
 *  "package"), or on this editor's, which upgrades the package too
 *  ("upgrade"), or the document alone ("document"). When the files cannot be
 *  generated, nothing is committed and `regenerateError` says why. */
export async function commitDraft(
  branch: string,
  message: string,
  mode: CommitMode = "package",
): Promise<void> {
  const { draft, doc } = app.get();
  const source = draft?.github;
  if (!draft || !doc || !exportYaml() || !source) return;
  githubStore.set({ regenerateError: null });
  await working(`Committing to ${branch}…`, async () => {
    const { token } = githubStore.get();
    // Written over the file as GitHub has it: the commit shows the edit, not
    // how the editor's YAML differs from the file's.
    const original = new TextDecoder().decode(await readBlob(source.repo, source.sha, token));
    const out = { text: patchDocumentYaml(original, doc) };
    if ((await blobSha(out.text)) === source.sha)
      throw new Error(`Nothing to commit: ${source.path} is as it is on GitHub.`);
    const progress = (m: string) => githubStore.set({ busy: m });
    let what: PackageCommit | null = null;
    if (mode !== "document") {
      progress(`Reading ${source.repo}@${source.ref}…`);
      const listing = await listRepo({ repo: source.repo, ref: source.ref }, token);
      try {
        if (listing.truncated)
          throw new RegenerateError(
            "GitHub listed only a part of this large repository, so the package's files cannot all be read.",
          );
        what = await packageCommit(
          source,
          out.text,
          listing.files,
          mode,
          environment(token, source.repo),
          progress,
        );
      } catch (e) {
        if (!(e instanceof RegenerateError)) throw e;
        githubStore.set({ regenerateError: e.message });
        return;
      }
    }
    const changes = what?.changes ?? [
      { path: source.path, content: new TextEncoder().encode(out.text) },
    ];
    progress(`Committing to ${branch}…`);
    const after = await commitFiles(source, changes, branch, message, token);
    updateDraftMeta(draft.id, { github: after });
    githubStore.set({ committed: { draftId: draft.id, what, pullRequest: null } });
    toast(
      what && changes.length > 1
        ? `Committed ${source.path} and ${changes.length - 1} generated file${changes.length === 2 ? "" : "s"} to ${branch}`
        : `Committed ${source.path} to ${branch}`,
    );
  });
}

/** Open the pull request of the open draft's last commit. */
export async function pullRequestDraft(title: string): Promise<void> {
  const source = app.get().draft?.github;
  const { committed, token } = githubStore.get();
  if (!source) return;
  const what = committed && committed.draftId === app.get().draft?.id ? committed.what : null;
  await working("Opening the pull request…", async () => {
    const url = await openPullRequest(source, title, pullRequestBody(source.path, what), token);
    githubStore.set({
      committed: { draftId: app.get().draft?.id ?? "", what, pullRequest: url },
    });
    window.open(url, "_blank", "noopener");
  });
}
