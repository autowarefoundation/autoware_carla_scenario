// A scenario package's repository on GitHub, through GitHub's REST API (which
// a page on any site may call): what it holds, a file of it, and a commit of
// an edited file. Reading a public repository needs no token; a private one,
// and every commit, needs the user's.

import { toBase64 } from "../map/bytes";

/** The repository the editor offers first. */
export const DEFAULT_REPO = "autowarefoundation/autoware_eval_scenario";

const API = "https://api.github.com";

export interface RepoRef {
  /** `owner/name`. */
  repo: string;
  /** A branch, tag or commit; null for the default branch. */
  ref: string | null;
}

/** Where a draft came from, and where its commit goes. */
export interface GitHubSource {
  repo: string;
  /** The branch (or tag, or commit) the file was read from or last committed to. */
  ref: string;
  /** What `ref` was when the file was opened: a pull request's base. */
  base: string;
  path: string;
  /** The file's blob there: a commit is refused when it has changed since. */
  sha: string;
}

export interface RepoFile {
  path: string;
  sha: string;
}

export interface RepoListing {
  repo: string;
  ref: string;
  /** The packages' scenario documents (`document.yaml`). */
  documents: RepoFile[];
  /** The other YAML files, any of which may be a document. */
  otherYaml: RepoFile[];
  /** Every file, to find a document's map. */
  files: RepoFile[];
  /** GitHub listed only a part of a very large repository. */
  truncated: boolean;
}

export class GitHubError extends Error {
  readonly status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

/** *text* as a repository: `owner/name`, `owner/name@ref`, or its URL
 *  (`https://github.com/owner/name/tree/ref`, `git@github.com:owner/name.git`);
 *  null when it is none. */
export function parseRepo(text: string): RepoRef | null {
  const rest = text
    .trim()
    .replace(/^git@github\.com:/i, "")
    .replace(/^(?:https?:\/\/)?(?:www\.)?github\.com\//i, "")
    .replace(/[?#].*$/, "")
    .replace(/\/+$/, "");
  const m =
    /^([A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)\/([\w.-]+?)(?:\.git)?(?:\/tree\/(.+)|@(.+))?$/.exec(
      rest,
    );
  if (!m || /^\.+$/.test(m[2])) return null;
  let ref = m[4] ?? null;
  if (m[3]) {
    try {
      ref = decodeURIComponent(m[3]);
    } catch {
      return null;
    }
  }
  return { repo: `${m[1]}/${m[2]}`, ref };
}

const encodePath = (path: string) => path.split("/").map(encodeURIComponent).join("/");

/** *token* is "" for none. */
async function request(
  path: string,
  token: string,
  options: { method?: string; body?: unknown; accept?: string } = {},
): Promise<Response> {
  const headers: Record<string, string> = {
    Accept: `application/vnd.github${options.accept ? `.${options.accept}` : "+json"}`,
  };
  if (token) headers.Authorization = `Bearer ${token}`;
  if (options.body !== undefined) headers["Content-Type"] = "application/json";
  let res: Response;
  try {
    res = await fetch(`${API}${path}`, {
      method: options.method ?? "GET",
      headers,
      body: options.body === undefined ? undefined : JSON.stringify(options.body),
      // A branch's head moves: never the browser's cached answer.
      cache: "no-store",
    });
  } catch {
    throw new GitHubError("GitHub could not be reached.", 0);
  }
  if (res.ok) return res;
  const detail = await res
    .json()
    .then((b) => (typeof b?.message === "string" ? b.message : ""))
    .catch(() => "");
  if (res.status === 401) throw new GitHubError("GitHub refused the access token.", 401);
  if (
    (res.status === 403 || res.status === 429) &&
    (res.headers.get("x-ratelimit-remaining") === "0" || /rate limit/i.test(detail))
  )
    throw new GitHubError(
      token
        ? "GitHub's request limit is reached: try again later."
        : "GitHub's request limit without a token is reached: add an access token, or try again later.",
      res.status,
    );
  throw new GitHubError(`GitHub: ${detail || `HTTP ${res.status}`}`, res.status);
}

const json = async (res: Promise<Response>): Promise<any> => (await res).json();

/** The documents and the other YAML among a repository's files. */
export function classify(files: RepoFile[]): Pick<RepoListing, "documents" | "otherYaml"> {
  const documents: RepoFile[] = [];
  const otherYaml: RepoFile[] = [];
  for (const f of files) {
    if (/(^|\/)document\.ya?ml$/i.test(f.path)) documents.push(f);
    else if (/\.ya?ml$/i.test(f.path) && !/(^|\/)\./.test(f.path)) otherYaml.push(f);
  }
  return { documents, otherYaml };
}

/** What *target* holds. */
export async function listRepo(target: RepoRef, token: string): Promise<RepoListing> {
  let info: any;
  try {
    info = await json(request(`/repos/${target.repo}`, token));
  } catch (e) {
    // GitHub answers 404 for a private repository too.
    if (e instanceof GitHubError && e.status === 404)
      throw new GitHubError(
        token
          ? `${target.repo} was not found, or the token has no access to it.`
          : `${target.repo} was not found. If it is private, add an access token.`,
        404,
      );
    throw e;
  }
  const repo: string = info.full_name;
  const ref = target.ref ?? (info.default_branch as string);
  const tree = await json(
    request(`/repos/${repo}/git/trees/${await headOf(repo, ref, token)}?recursive=1`, token),
  );
  const files = (tree.tree as { path: string; type: string; sha: string }[])
    .filter((e) => e.type === "blob")
    .map(({ path, sha }) => ({ path, sha }));
  return { repo, ref, files, ...classify(files), truncated: tree.truncated === true };
}

/** The commit *ref* names: its id alone, not its files. */
async function headOf(repo: string, ref: string, token: string): Promise<string> {
  try {
    const commit = `/repos/${repo}/commits/${encodePath(ref)}`;
    return await (await request(commit, token, { accept: "sha" })).text();
  } catch (e) {
    if (e instanceof GitHubError && (e.status === 404 || e.status === 422))
      throw new GitHubError(`${repo} has no branch, tag or commit "${ref}".`, e.status);
    throw e;
  }
}

/** A file's bytes. */
export async function readBlob(repo: string, sha: string, token: string): Promise<ArrayBuffer> {
  return (
    await request(`/repos/${repo}/git/blobs/${sha}`, token, { accept: "raw+json" })
  ).arrayBuffer();
}

/** Whether *bytes* are a Git LFS pointer, not the file it stands for. */
export function isLfsPointer(bytes: ArrayBuffer): boolean {
  const head = new TextDecoder().decode(bytes.slice(0, 40));
  return head.startsWith("version https://git-lfs.github.com/");
}

/** The id Git gives a file holding *text*. */
export async function blobSha(text: string): Promise<string> {
  const body = new TextEncoder().encode(text);
  const head = new TextEncoder().encode(`blob ${body.length}\0`);
  const all = new Uint8Array(head.length + body.length);
  all.set(head);
  all.set(body, head.length);
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-1", all));
  return [...digest].map((b) => b.toString(16).padStart(2, "0")).join("");
}

/** Commit *text* as the source's file on *branch*, which is made from
 *  the source's ref when the repository does not have it. Returns the
 *  source as it is after the commit. */
export async function commitFile(
  source: GitHubSource,
  text: string,
  branch: string,
  message: string,
  token: string,
): Promise<GitHubSource> {
  const { repo, path } = source;
  const exists = await request(`/repos/${repo}/git/ref/heads/${encodePath(branch)}`, token)
    .then(() => true)
    .catch((e) => {
      if (e instanceof GitHubError && e.status === 404) return false;
      throw e;
    });
  try {
    if (!exists)
      await request(`/repos/${repo}/git/refs`, token, {
        method: "POST",
        body: { ref: `refs/heads/${branch}`, sha: await headOf(repo, source.ref, token) },
      });
    const done = await json(
      request(`/repos/${repo}/contents/${encodePath(path)}`, token, {
        method: "PUT",
        body: {
          message,
          content: toBase64(new TextEncoder().encode(text)),
          sha: source.sha,
          branch,
        },
      }),
    );
    return { ...source, ref: branch, sha: done.content.sha };
  } catch (e) {
    if (!(e instanceof GitHubError)) throw e;
    // GitHub answers 409 when the file is not the one that was opened.
    if (e.status === 409)
      throw new GitHubError(
        `${path} has changed on GitHub since you opened it. Nothing was overwritten: open it ` +
          "again and redo the edit, or use another branch.",
        409,
      );
    if (e.status === 403 || e.status === 404)
      throw new GitHubError(
        `The token may not write to ${repo}: it needs "Contents: Read and write" there. ` +
          'Without it, use "Edit on GitHub".',
        e.status,
      );
    throw e;
  }
}

/** GitHub's own editor on the source's file. It offers a fork to someone who
 *  may not write to the repository. */
export function editUrl(s: GitHubSource): string {
  return `https://github.com/${s.repo}/edit/${encodePath(s.ref)}/${encodePath(s.path)}`;
}

/** The page that opens a pull request from the branch last committed to. */
export function pullRequestUrl(s: GitHubSource): string {
  return `https://github.com/${s.repo}/compare/${encodePath(s.base)}...${encodePath(s.ref)}?expand=1`;
}
