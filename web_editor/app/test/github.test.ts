// A scenario package's repository on GitHub: named, listed, edited, committed.

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  blobSha,
  classify,
  commitFiles,
  DEFAULT_REPO,
  openPullRequest,
  parseRepo,
} from "../src/github/client";
import { packageRoot, pullRequestBody } from "../src/github/package";
import {
  commitDraft,
  findMapFile,
  githubStore,
  loadRepo,
  openFromRepo,
  openPackageLink,
  packageLink,
  setRegenerateEnvironment,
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
    [`GET /repos/${DEFAULT_REPO}/contents/${DOC}?ref=c0`]: () => reply({ sha }),
    [`GET /repos/${DEFAULT_REPO}/git/commits/c0`]: () => reply({ tree: { sha: "t0" } }),
    [`POST /repos/${DEFAULT_REPO}/git/blobs`]: () => reply({ sha: "b1" }, 201),
    [`POST /repos/${DEFAULT_REPO}/git/trees`]: () => reply({ sha: "t1" }, 201),
    [`POST /repos/${DEFAULT_REPO}/git/commits`]: () => reply({ sha: "c1" }, 201),
    [`POST /repos/${DEFAULT_REPO}/git/refs`]: () => reply({}, 201),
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
    calls = [];
    await commitDraft("edit/x", "m");
    expect(githubStore.get().error).toBeNull();
    expect(calls.every((c) => c.auth === "Bearer t")).toBe(true);
    const posted = (path: string) =>
      calls.filter((c) => c.method === "POST" && c.path.endsWith(path)).map((c) => c.body);
    // In no package: the document alone, in one commit on a branch made at it.
    const [blob] = posted("/git/blobs");
    expect(Buffer.from(blob.content, "base64").toString()).toContain("title: 変更");
    expect(posted("/git/trees")).toEqual([
      { base_tree: "t0", tree: [{ path: DOC, mode: "100644", type: "blob", sha: "b1" }] },
    ]);
    expect(posted("/git/commits")).toEqual([{ message: "m", tree: "t1", parents: ["c0"] }]);
    expect(posted("/git/refs")).toEqual([{ ref: "refs/heads/edit/x", sha: "c1" }]);
    expect(app.get().draft?.github).toMatchObject({ ref: "edit/x", base: "main", sha: "b1" });

    // Again: onto that branch, which moves forward only.
    answers[`GET /repos/${DEFAULT_REPO}/git/ref/heads/edit/x`] = () =>
      reply({ object: { sha: "c1" } });
    answers[`GET /repos/${DEFAULT_REPO}/commits/edit/x`] = () => new Response("c1");
    answers[`GET /repos/${DEFAULT_REPO}/git/trees/c1?recursive=1`] = () =>
      reply({ tree: [{ path: DOC, type: "blob", sha: "b1" }], truncated: false });
    answers[`GET /repos/${DEFAULT_REPO}/contents/${DOC}?ref=c1`] = () => reply({ sha: "b1" });
    answers[`GET /repos/${DEFAULT_REPO}/git/commits/c1`] = () => reply({ tree: { sha: "t1" } });
    answers[`PATCH /repos/${DEFAULT_REPO}/git/refs/heads/edit/x`] = () => reply({});
    const committed = Buffer.from(blob.content, "base64").toString();
    answers[`GET /repos/${DEFAULT_REPO}/git/blobs/b1`] = () => new Response(committed);
    edit((d) => {
      d.title = "again";
    });
    calls = [];
    await commitDraft("edit/x", "again");
    expect(githubStore.get().error).toBeNull();
    expect(posted("/git/commits")).toEqual([{ message: "again", tree: "t1", parents: ["c1"] }]);
    expect(calls.find((c) => c.method === "PATCH")?.body).toEqual({ sha: "c1", force: false });
  });

  it("is committed over the file's own text", async () => {
    // A comment and a float spelt as the editor would not: kept.
    const file = text.replace(/^timeout_seconds: .*$/m, "# Keep me.\n$&").concat("extra: [1.0]\n");
    const sha = await blobSha(file);
    answers[`GET /repos/${DEFAULT_REPO}/git/trees/c0?recursive=1`] = () =>
      reply({ tree: [{ path: DOC, type: "blob", sha }], truncated: false });
    answers[`GET /repos/${DEFAULT_REPO}/git/blobs/${sha}`] = () => new Response(file);
    answers[`GET /repos/${DEFAULT_REPO}/contents/${DOC}?ref=c0`] = () => reply({ sha });
    await open();
    githubStore.set({ token: "t" });
    edit((d) => {
      d.title = "Edited";
    });
    await commitDraft("edit/y", "m");
    expect(githubStore.get().error).toBeNull();
    const blob = calls.find((c) => c.method === "POST" && c.path.endsWith("/git/blobs"))?.body;
    const title = parseDocument(file).doc.title;
    expect(Buffer.from(blob.content, "base64").toString()).toBe(
      file.replace(`title: ${title}`, "title: Edited"),
    );
  });

  it("is not overwritten when it changed on GitHub", async () => {
    const source = { repo: DEFAULT_REPO, ref: "main", base: "main", path: DOC, sha: "old" };
    const change = [{ path: DOC, content: new Uint8Array([97]) }];
    await expect(commitFiles(source, change, "b", "m", "t")).rejects.toThrow(
      "has changed on GitHub",
    );
    expect(calls.some((c) => c.method === "POST")).toBe(false);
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

describe("a package's commit", () => {
  const PKG = "stop_sign_scenario";
  const PDOC = `${PKG}/src/stop_sign_scenario/document.yaml`;
  const manifest = (source: string) =>
    [
      "format_version: 4",
      "scenario: {id: stop_sign, title: Stop sign, package: stop-sign-scenario}",
      `autoware_carla_scenario: {source: ${source}, version: 37.4.0}`,
      "files: {document: src/stop_sign_scenario/document.yaml}",
      "runtime: {python: 3.14.11, uv: 0.14.0}",
      "",
    ].join("\n");
  let manifestText = manifest("version");
  let upgrades: { wheels: string; files: Record<string, Uint8Array>; template: string }[];

  beforeEach(async () => {
    manifestText = manifest("version");
    const sha = await blobSha(text);
    const tree = [
      { path: PDOC, type: "blob", sha },
      { path: `${PKG}/scenario/manifest.yaml`, type: "blob", sha: "m0" },
      { path: `${PKG}/README.md`, type: "blob", sha: "r0" },
      { path: `${PKG}/maps/big.osm`, type: "blob", sha: "big", size: 50_000_000 },
      { path: `${PKG}/.venv/lib/x.py`, type: "blob", sha: "venv" },
      { path: "other_scenario/README.md", type: "blob", sha: "o0" },
    ];
    answers[`GET /repos/${DEFAULT_REPO}/git/trees/c0?recursive=1`] = () =>
      reply({ tree, truncated: false });
    answers[`GET /repos/${DEFAULT_REPO}/git/blobs/m0`] = () => new Response(manifestText);
    answers[`GET /repos/${DEFAULT_REPO}/git/blobs/r0`] = () => new Response("# readme\n");
    answers[`GET /repos/${DEFAULT_REPO}/contents/${PDOC}?ref=c0`] = () => reply({ sha });
    let n = 0;
    answers[`POST /repos/${DEFAULT_REPO}/git/blobs`] = () => reply({ sha: `b${++n}` }, 201);
    upgrades = [];
    setRegenerateEnvironment((token, repo) => ({
      release: async (release) =>
        release === "0.0.1"
          ? null
          : {
              wheels: `site/${release}/editor/wheels/`,
              template: JSON.stringify({ python: "3.12.3", uv: "0.14.0", lock: "x" }),
            },
      async upgrade(wheels, files, template) {
        upgrades.push({ wheels, files, template });
        return {
          documentFormat: [1, 1],
          framework: ["37.4.0", "37.4.0"],
          added: [],
          updated: ["src/stop_sign_scenario/conf/scenario/stop_sign.yaml", "README.md"],
          removed: ["old.yaml"],
          warnings: ["locked from the template"],
          files: {
            "src/stop_sign_scenario/conf/scenario/stop_sign.yaml": new TextEncoder().encode("c"),
            "README.md": new TextEncoder().encode("r"),
          },
        };
      },
      read: async (file) =>
        new Uint8Array(
          await (
            await fetch(`https://api.github.com/repos/${repo}/git/blobs/${file.sha}`, {
              headers: { Authorization: `Bearer ${token}` },
            })
          ).arrayBuffer(),
        ),
    }));
    await loadRepo();
    const file = githubStore.get().listing?.documents.find((f) => f.path === PDOC);
    if (!file) throw new Error("not listed");
    await openFromRepo(file);
    githubStore.set({ token: "t" });
    edit((d) => {
      d.title = "Edited";
    });
  });

  it("finds the package a document is in", () => {
    const files = [`${PKG}/scenario/manifest.yaml`, PDOC].map((path) => ({ path, sha: path }));
    expect(packageRoot(files, PDOC)).toBe(PKG);
    expect(
      packageRoot([...files, { path: "scenario/manifest.yaml", sha: "x" }], "a/doc.yaml"),
    ).toBe("");
    expect(packageRoot(files, "other/document.yaml")).toBeNull();
  });

  it("commits the files generated from the document, on the package's release", async () => {
    await commitDraft("edit/x", "m");
    expect(githubStore.get().error).toBeNull();
    expect(githubStore.get().regenerateError).toBeNull();
    expect(upgrades).toHaveLength(1);
    expect(upgrades[0].wheels).toBe("site/37.4.0/editor/wheels/");
    // The package's interpreter, not the template's.
    expect(JSON.parse(upgrades[0].template)).toEqual({
      python: "3.14.11",
      uv: "0.14.0",
      lock: "x",
    });
    // The package's own files, the document as edited, nothing skipped or too large.
    expect(Object.keys(upgrades[0].files).sort()).toEqual([
      "README.md",
      "scenario/manifest.yaml",
      "src/stop_sign_scenario/document.yaml",
    ]);
    expect(
      new TextDecoder().decode(upgrades[0].files["src/stop_sign_scenario/document.yaml"]),
    ).toContain("title: Edited");
    const tree = calls.find((c) => c.method === "POST" && c.path.endsWith("/git/trees"))?.body;
    expect(tree.tree.map((e: { path: string; sha: string | null }) => [e.path, e.sha])).toEqual([
      [PDOC, "b1"],
      [`${PKG}/src/stop_sign_scenario/conf/scenario/stop_sign.yaml`, expect.any(String)],
      [`${PKG}/README.md`, expect.any(String)],
      [`${PKG}/old.yaml`, null],
    ]);
    const what = githubStore.get().committed?.what;
    expect(what?.release).toBe("37.4.0");
    const body = pullRequestBody(PDOC, what ?? null);
    expect(body).toContain("exported again on autoware-carla-scenario 37.4.0");
    expect(body).toContain(`\`${PKG}/old.yaml\` (removed)`);
    expect(body).not.toContain("upgrades the package");
  });

  it("commits nothing when the package's files cannot be generated", async () => {
    manifestText = manifest("git");
    await commitDraft("edit/x", "m");
    expect(githubStore.get().regenerateError).toContain("from a git commit, not a release");
    expect(calls.some((c) => c.method === "POST")).toBe(false);

    // The document alone, when the user says so.
    await commitDraft("edit/x", "m", "document");
    expect(githubStore.get().regenerateError).toBeNull();
    const tree = calls.find((c) => c.method === "POST" && c.path.endsWith("/git/trees"))?.body;
    expect(tree.tree.map((e: { path: string }) => e.path)).toEqual([PDOC]);
    expect(pullRequestBody(PDOC, null)).toContain("scenario-document upgrade");
  });

  it("opens its pull request, or finds the one open", async () => {
    const source = { repo: DEFAULT_REPO, ref: "edit/x", base: "main", path: PDOC, sha: "b1" };
    answers[`POST /repos/${DEFAULT_REPO}/pulls`] = () => reply({ html_url: "https://pr/1" }, 201);
    expect(await openPullRequest(source, "T", "B", "t")).toBe("https://pr/1");
    expect(calls.at(-1)?.body).toEqual({ title: "T", body: "B", head: "edit/x", base: "main" });

    answers[`POST /repos/${DEFAULT_REPO}/pulls`] = () => reply({ message: "exists" }, 422);
    answers[
      `GET /repos/${DEFAULT_REPO}/pulls?state=open&head=${encodeURIComponent("autowarefoundation:edit/x")}`
    ] = () => reply([{ html_url: "https://pr/0" }]);
    expect(await openPullRequest(source, "T", "B", "t")).toBe("https://pr/0");

    answers[`POST /repos/${DEFAULT_REPO}/pulls`] = () => reply({ message: "no" }, 403);
    await expect(openPullRequest(source, "T", "B", "t")).rejects.toThrow("Pull requests");
  });
});
