// Opening a repository's scenarios as drafts, and committing them back.

import { builtinFor, hasUserMap, type MapSource, saveUserMap } from "../map/maps";
import type { ScenarioDocument } from "../model/doc";
import { parseDocument } from "../model/yaml";
import {
  app,
  createDraft,
  exportYaml,
  openDraft,
  reportImported,
  setDraftGitHub,
  toast,
} from "../state/app";
import { createStore } from "../state/createStore";
import { listDrafts } from "../state/drafts";
import {
  blobSha,
  commitFile,
  DEFAULT_REPO,
  type GitHubSource,
  isLfsPointer,
  listRepo,
  parseRepo,
  type RepoFile,
  type RepoListing,
  readBlob,
} from "./client";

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
}

export const githubStore = createStore<GitHubState>({
  dialogOpen: false,
  repo: read(() => localStorage, REPO_KEY) ?? DEFAULT_REPO,
  token: read(() => sessionStorage, TOKEN_KEY) ?? "",
  listing: null,
  busy: null,
  error: null,
});

export function setToken(token: string): void {
  const value = token.trim();
  write(() => sessionStorage, TOKEN_KEY, value);
  githubStore.set({ token: value });
}

/** Run *fn* with the dialog showing *busy*, then why it failed. */
async function working<T>(busy: string, fn: () => Promise<T>): Promise<T | null> {
  if (githubStore.get().busy) return null;
  githubStore.set({ busy, error: null });
  try {
    return await fn();
  } catch (e) {
    githubStore.set({ error: e instanceof Error ? e.message : String(e) });
    return null;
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
      error: "Give the repository as owner/name, owner/name@branch, or its GitHub URL.",
    });
    return;
  }
  githubStore.set({ listing: null });
  await working(`Reading ${target.repo}…`, async () => {
    githubStore.set({ listing: await listRepo(target, token || null) });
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
  const name = wanted.split("/").pop();
  const named = files.filter((f) => f.path.split("/").pop()?.replace(/\.gz$/, "") === name);
  return named.length === 1 ? named[0] : null;
}

/** The document's map: the site's, or the repository's, kept in this browser
 *  as a map the user loads is. */
async function mapFor(
  doc: ScenarioDocument,
  path: string,
  listing: RepoListing,
  token: string | null,
): Promise<MapSource | null> {
  const builtin = builtinFor(doc.map);
  if (builtin) return { kind: "builtin", key: builtin.key };
  const osm = findMapFile(listing.files, path, doc.map?.lanelet2_path);
  if (!osm) return null;
  const xodr = findMapFile(listing.files, path, doc.map?.xodr_path);
  const key = `github-${osm.sha}-${xodr?.sha ?? "none"}`;
  if (await hasUserMap(key)) return { kind: "user", key };
  const name = (osm.path.split("/").pop() ?? osm.path).replace(/\.gz$/, "");
  githubStore.set({ busy: `Downloading ${name}…` });
  const [osmBytes, xodrBytes] = await Promise.all([
    readBlob(listing.repo, osm.sha, token),
    xodr ? readBlob(listing.repo, xodr.sha, token) : null,
  ]);
  if (isLfsPointer(osmBytes) || (xodrBytes && isLfsPointer(xodrBytes)))
    throw new Error("its files are in Git LFS, which the editor cannot read");
  await saveUserMap(name, osmBytes, xodrBytes, key);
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
    const text = new TextDecoder().decode(await readBlob(repo, file.sha, token || null));
    const { doc, format } = parseDocument(text);
    let map: MapSource | null = null;
    let mapProblem: string | null = null;
    try {
      map = await mapFor(doc, file.path, listing, token || null);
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

/** Commit the open draft to *branch* of the repository it came from. */
export async function commitDraft(branch: string, message: string): Promise<GitHubSource | null> {
  const { draft } = app.get();
  const out = exportYaml();
  const source = draft?.github;
  if (!draft || !out || !source) return null;
  return working(`Committing to ${branch}…`, async () => {
    if ((await blobSha(out.text)) === source.sha)
      throw new Error(`Nothing to commit: ${source.path} is as it is on GitHub.`);
    const { token } = githubStore.get();
    const after = await commitFile(source, out.text, branch, message, token);
    setDraftGitHub(draft.id, after);
    toast(`Committed ${source.path} to ${branch}`);
    return after;
  });
}
