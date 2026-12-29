// A scenario package's repository on GitHub: named, listed, edited, committed.

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { blobSha, classify, commitFile, DEFAULT_REPO, parseRepo } from "../src/github/client";
import {
  commitDraft,
  findMapFile,
  githubStore,
  loadRepo,
  openFromRepo,
  openPackageLink,
  packageLink,
} from "../src/github/session";
import { template } from "../src/model/doc";
import { dumpDocumentYaml, parseDocument } from "../src/model/yaml";
import { app, edit, saveNow } from "../src/state/app";
import { listDrafts } from "../src/state/drafts";

vi.mock("../src/map/maps", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../src/map/maps")>()),
  loadMap: () => new Promise(() => {}),
}));

const DOC = "src/my_cut_in_scenario/document.yaml";
const text = dumpDocumentYaml(template("starter"));

interface Call {
  method: string;
  path: string;
  auth: string | undefined;
  body: any;
}
let calls: Call[] = [];
let answers: Record<string, (call: Call) => Response>;

const reply = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });

beforeEach(async () => {
  const store = new Map<string, string>();
  vi.stubGlobal("localStorage", {
    getItem: (k: string) => store.get(k) ?? null,
    setItem: (k: string, v: string) => void store.set(k, v),
    removeItem: (k: string) => void store.delete(k),
  });
  const sha = await blobSha(text);
  calls = [];
  answers = {
    [`GET /repos/${DEFAULT_REPO}`]: () =>
      reply({ full_name: DEFAULT_REPO, default_branch: "main" }),
    [`GET /repos/${DEFAULT_REPO}/commits/main`]: () => new Response("c0"),
    [`GET /repos/${DEFAULT_REPO}/git/trees/c0?recursive=1`]: () =>
      reply({ tree: [{ path: DOC, type: "blob", sha }], truncated: false }),
    [`GET /repos/${DEFAULT_REPO}/git/blobs/${sha}`]: () => new Response(text),
    [`POST /repos/${DEFAULT_REPO}/git/refs`]: () => reply({}, 201),
    [`PUT /repos/${DEFAULT_REPO}/contents/${DOC}`]: () => reply({ content: { sha: "b1" } }),
  };
  vi.stubGlobal("fetch", async (url: string, init: RequestInit) => {
    const call: Call = {
      method: init.method ?? "GET",
      path: url.replace("https://api.github.com", ""),
      auth: (init.headers as Record<string, string>).Authorization,
      body: init.body ? JSON.parse(init.body as string) : undefined,
    };
    calls.push(call);
    return answers[`${call.method} ${call.path}`]?.(call) ?? reply({ message: "Not Found" }, 404);
  });
  app.set({ draft: null, doc: null, drafts: [] });
  githubStore.set({ repo: DEFAULT_REPO, token: "", listing: null, busy: null, error: null });
});
afterEach(() => vi.unstubAllGlobals());

describe("parseRepo", () => {
  it.each([
    ["owner/name", "owner/name", null],
    [" owner/na.me@feat/x ", "owner/na.me", "feat/x"],
    ["https://github.com/owner/name", "owner/name", null],
    ["https://github.com/owner/name.git", "owner/name", null],
    ["https://github.com/owner/name/tree/feat/x/", "owner/name", "feat/x"],
    ["https://github.com/owner/name/tree/main/a%20b", "owner/name", "main/a b"],
    [
      "https://github.com/owner/name/blob/main/src/x/document.yaml",
      "owner/name",
      "main/src/x/document.yaml",
    ],
    ["git@github.com:owner/name.git", "owner/name", null],
  ])("reads %s", (input, repo, ref) => {
    expect(parseRepo(input)).toEqual({ repo, ref });
  });
  it.each(["", "name", "https://example.com/owner/name", "owner/..", "a/b/c"])(
    "refuses %j",
    (input) => {
      expect(parseRepo(input)).toBeNull();
    },
  );
});

it("offers autoware_eval_scenarios first", () => {
  expect(DEFAULT_REPO).toBe("autowarefoundation/autoware_eval_scenarios");
});

it("tells documents from the other YAML files", () => {
  const files = [DOC, "conf/a.yaml", ".github/workflows/ci.yml", "README.md"].map((path) => ({
    path,
    sha: path,
  }));
  const { documents, otherYaml } = classify(files);
  expect(documents.map((f) => f.path)).toEqual([DOC]);
  expect(otherYaml.map((f) => f.path)).toEqual(["conf/a.yaml"]);
});

it("gives a file Git's own id", async () => {
  expect(await blobSha("hello\n")).toBe("ce013625030ba8dba906f756967f9e9ca394464a");
});

it("refuses YAML that is not a document", () => {
  expect(() => parseDocument("a: 1\n")).toThrow("not a scenario document");
  expect(parseDocument(text).doc.id).toBe("my_cut_in");
});

it("finds a document's map in the repository", () => {
  const files = ["pkg/maps/m.osm", "maps/m.xodr.gz", "x/twice.osm", "y/twice.osm"].map((path) => ({
    path,
    sha: path,
  }));
  const find = (p: unknown) => findMapFile(files, `pkg/${DOC}`, p)?.path;
  expect(find("maps/m.osm")).toBe("pkg/maps/m.osm");
  expect(find("./maps/m.xodr")).toBe("maps/m.xodr.gz");
  expect(find("/home/me/m.osm")).toBe("pkg/maps/m.osm");
  expect(find("twice.osm")).toBeUndefined();
  expect(find(null)).toBeUndefined();
});

describe("a repository's scenario", () => {
  async function open() {
    await loadRepo();
    const file = githubStore.get().listing?.documents[0];
    if (!file) throw new Error(githubStore.get().error ?? "nothing listed");
    await openFromRepo(file);
  }

  it("opens as a draft that remembers its file, once", async () => {
    await open();
    expect(app.get().doc?.id).toBe("my_cut_in");
    expect(app.get().draft?.github).toMatchObject({ ref: "main", base: "main", path: DOC });
    expect(calls.every((c) => c.auth === undefined)).toBe(true);

    edit((d) => {
      d.title = "Edited";
    });
    saveNow();
    await open();
    expect(app.get().doc?.title).toBe("Edited");
    expect(listDrafts()).toHaveLength(1);
  });

  it("is committed to a new branch, and then to that branch", async () => {
    await open();
    githubStore.set({ token: "t" });
    await commitDraft("edit/x", "m");
    expect(githubStore.get().error).toContain("Nothing to commit");

    edit((d) => {
      d.title = "変更";
    });
    const opened = app.get().draft?.github?.sha;
    calls = [];
    await commitDraft("edit/x", "m");
    expect(githubStore.get().error).toBeNull();
    expect(calls.every((c) => c.auth === "Bearer t")).toBe(true);
    expect(calls.find((c) => c.method === "POST")?.body).toEqual({
      ref: "refs/heads/edit/x",
      sha: "c0",
    });
    const put = calls.find((c) => c.method === "PUT")?.body;
    expect(put).toMatchObject({ branch: "edit/x", message: "m", sha: opened });
    expect(Buffer.from(put.content, "base64").toString()).toContain("title: 変更");
    expect(app.get().draft?.github).toMatchObject({ ref: "edit/x", base: "main", sha: "b1" });

    answers[`GET /repos/${DEFAULT_REPO}/git/ref/heads/edit/x`] = () => reply({});
    calls = [];
    await commitDraft("edit/x", "again");
    expect(calls.map((c) => c.method)).toEqual(["GET", "PUT"]);
    expect(calls[1].body.sha).toBe("b1");
  });

  it("is not overwritten when it changed on GitHub", async () => {
    answers[`PUT /repos/${DEFAULT_REPO}/contents/${DOC}`] = () => reply({ message: "x" }, 409);
    const source = { repo: DEFAULT_REPO, ref: "main", base: "main", path: DOC, sha: "old" };
    await expect(commitFile(source, "a", "b", "m", "t")).rejects.toThrow("has changed on GitHub");
  });

  it("asks for a token when the repository is not found", async () => {
    githubStore.set({ repo: "a/private" });
    await loadRepo();
    expect(githubStore.get().error).toContain("If it is private, add an access token");
  });
});

describe("a package's link", () => {
  const url = `https://github.com/${DEFAULT_REPO}`;
  const SUB = `pkgs/two/${DOC}`;
  const listed = () => githubStore.get().listing?.documents.map((f) => f.path);

  /** The repository holds *paths*, on main and, for a branch with a slash, feat/x. */
  async function holding(...paths: string[]) {
    const sha = await blobSha(text);
    const tree = paths.map((path) => ({ path, type: "blob", sha }));
    answers[`GET /repos/${DEFAULT_REPO}/git/trees/c0?recursive=1`] = () =>
      reply({ tree, truncated: false });
    answers[`GET /repos/${DEFAULT_REPO}/commits/feat%2Fx`] = () => new Response("c0");
    answers[`GET /repos/${DEFAULT_REPO}/commits/feat/x`] = () => new Response("c0");
  }

  it("is read from the page's URL", () => {
    expect(packageLink(`?package=${encodeURIComponent(`${url}/tree/main/a%20b`)}`)).toBe(
      `${url}/tree/main/a%20b`,
    );
    expect(packageLink(`?package=${url}`)).toBe(url);
    expect(packageLink("?package=")).toBeNull();
    expect(packageLink("")).toBeNull();
  });

  it.each([
    ["/tree/HEAD/pkgs/two", SUB, "main"],
    ["/tree/main/pkgs/two/", SUB, "main"],
    ["/tree/feat/x/pkgs/two", SUB, "feat/x"],
    [`/blob/main/${SUB}`, SUB, "main"],
    // The repository's root is a package itself: its own document.
    ["", DOC, "main"],
  ])("opens %j", async (rest, path, ref) => {
    await holding(DOC, "scenario/manifest.yaml", SUB, "pkgs/two/scenario/manifest.yaml");
    expect(await openPackageLink(url + rest)).toBe(true);
    // A commit goes to the branch, not to HEAD.
    expect(app.get().draft?.github).toMatchObject({ path, ref, base: ref });
    expect(githubStore.get().dialogOpen).toBe(false);
  });

  it("lists the scenarios when it names several packages", async () => {
    await holding(`pkgs/one/${DOC}`, SUB, "README.md");
    expect(await openPackageLink(`${url}/tree/main/pkgs`)).toBe(false);
    expect(githubStore.get()).toMatchObject({ dialogOpen: true, error: null });
    expect(listed()).toEqual([`pkgs/one/${DOC}`, SUB]);
    expect(app.get().draft).toBeNull();
  });

  it("says what is missing", async () => {
    expect(await openPackageLink(`${url}/tree/main/nowhere`)).toBe(false);
    expect(githubStore.get().error).toContain('@main has no "nowhere"');
    expect(await openPackageLink(`${url}/tree/gone`)).toBe(false);
    expect(githubStore.get().error).toContain('no branch, tag or commit "gone"');
    expect(await openPackageLink("https://example.com/a/b")).toBe(false);
    expect(githubStore.get().error).toContain("GitHub URL");
    expect(githubStore.get().dialogOpen).toBe(true);
  });
});
