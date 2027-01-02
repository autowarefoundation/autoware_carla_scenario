import { useEffect, useRef, useState } from "preact/hooks";
import { agentStore, restorePairing } from "../agent/bridge";
import { changeStore } from "../agent/changes";
import { githubStore } from "../github/session";
import { PROJECTOR_FILE } from "../map/coords";
import { BUILTIN_MAPS, deleteUserMap, listUserMaps, saveUserMap } from "../map/maps";
import { preview } from "../preview/controller";
import { firstOfEachName, isOpenScenario } from "../ssv2/files";
import { importSsv2 } from "../ssv2/import";
import {
  app,
  duplicateDraft,
  exportYaml,
  importYaml,
  newFromTemplate,
  openDraft,
  redo,
  removeDraft,
  runValidation,
  select,
  setDraftMap,
  setTheme,
  shareUrl,
  toast,
  undo,
} from "../state/app";
import { useSelector } from "../state/createStore";
import { AgentButton, AgentDialog, ChangesButton, ChangesDialog } from "./Agent";
import { Dialog } from "./Dialog";
import { GitHubButton, GitHubDialog } from "./GitHub";
import { Inspector } from "./Inspector";
import { MapPanel } from "./MapPanel";
import { PreviewStage, PreviewStatus } from "./Preview";
import { Ssv2ReportDialog, Ssv2Status } from "./Ssv2Report";
import { Timeline } from "./Timeline";
import { chooseUpgradeFolder, UpgradeDialog } from "./Upgrade";

function download(name: string, text: string) {
  const url = URL.createObjectURL(new Blob([text], { type: "application/yaml" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function pickFiles(accept: string, multiple: boolean): Promise<File[]> {
  return new Promise((resolve) => {
    const input = document.createElement("input");
    input.type = "file";
    input.accept = accept;
    input.multiple = multiple;
    input.onchange = () => resolve([...(input.files ?? [])]);
    input.click();
  });
}

/** The files of a folder the user chooses, in its subfolders too. */
function pickFolder(): Promise<File[]> {
  return new Promise((resolve) => {
    const input = document.createElement("input");
    input.type = "file";
    input.webkitdirectory = true;
    input.onchange = () => resolve([...(input.files ?? [])]);
    input.oncancel = () => resolve([]);
    input.click();
  });
}

/** Convert the scenario_simulator_v2 scenarios among a folder's *files*, with
 *  its catalogs, on the open draft's map; its other files are left alone. */
async function importSsv2Folder(files: File[]) {
  if (!files.length) return;
  const texts = await Promise.all(
    files
      .filter((f) => /\.(ya?ml|xosc)$/i.test(f.name) && f.name !== PROJECTOR_FILE)
      .map(async (f) => ({
        name: f.name,
        path: f.webkitRelativePath || f.name,
        text: await f.text(),
      })),
  );
  // The converter knows a file by its name: of two in different subfolders
  // one is used, and the report says which were left out.
  const { kept, skipped } = firstOfEachName(texts.filter(isOpenScenario));
  const notes = skipped.map(
    (f) => `${f.path} was left out: another file in the folder is named ${f.name}`,
  );
  if (!(await importSsv2(kept, notes)))
    toast("The folder holds no scenario_simulator_v2 scenario", "error");
}

async function importFiles(files: File[]) {
  // A map dropped with a scenario_simulator_v2 scenario is the one it converts on.
  const [mapped, texts] = await Promise.all([
    applyMapFiles(files),
    Promise.all(
      files
        .filter((f) => /\.(ya?ml|xosc)$/i.test(f.name) && f.name !== PROJECTOR_FILE)
        .map(async (f) => ({ name: f.name, text: await f.text() })),
    ),
  ]);
  const ssv2: typeof texts = [];
  for (const f of texts) {
    if (isOpenScenario(f)) ssv2.push(f);
    else importYaml(f.text, f.name);
  }
  if (ssv2.length) {
    if (mapped) await waitForMap();
    await importSsv2(ssv2);
  }
  if (mapped) return;
  if (files.length && !texts.length)
    toast("Drop a map's .osm together with its other files", "error");
}

/** Resolve once the map being loaded is loaded (or failed to). */
async function waitForMap(): Promise<void> {
  while (app.get().mapStatus) await new Promise((r) => setTimeout(r, 100));
}

/** Use the map among *files*: its .osm, with the .xodr and the
 *  map_projector_info.yaml when they are there. False without an .osm. */
async function applyMapFiles(files: File[]): Promise<boolean> {
  const osm = files.find((f) => /\.osm(\.gz)?$/i.test(f.name));
  if (!osm) return false;
  const xodr = files.find((f) => /\.xodr(\.gz)?$/i.test(f.name)) ?? null;
  const projector = files.find((f) => f.name === PROJECTOR_FILE);
  let key: string;
  try {
    key = await saveUserMap(
      osm.name.replace(/\.gz$/, ""),
      osm,
      xodr,
      undefined,
      projector ? await projector.text() : null,
    );
  } catch (e) {
    toast(`${osm.name} could not be stored: ${e instanceof Error ? e.message : e}`, "error");
    return true;
  }
  setDraftMap({ kind: "user", key });
  toast(
    `Using ${osm.name}${xodr ? ` + ${xodr.name}` : " (no .xodr: CARLA coordinates without its offset, and no preview)"}`,
  );
  return true;
}

function Header() {
  const draft = useSelector(app, (s) => s.draft);
  const doc = useSelector(app, (s) => s.doc);
  const past = useSelector(app, (s) => s.past.length);
  const future = useSelector(app, (s) => s.future.length);
  const issues = useSelector(app, (s) => s.issues);
  const previewOpen = useSelector(app, (s) => s.previewOpen);
  const theme = useSelector(app, (s) => s.theme);
  const errors = issues?.filter((i) => i.level === "error").length ?? 0;
  const warnings = issues?.filter((i) => i.level === "warning").length ?? 0;
  return (
    <header class="topbar">
      <div class="brand" title="autoware_carla_scenario Scenario Editor">
        <img class="logo logo-light" src="./icon-light.svg" alt="" />
        <img class="logo logo-dark" src="./icon-dark.svg" alt="" />
        Scenario Editor
      </div>
      <button
        type="button"
        class="draft-name"
        onClick={() => app.set({ draftsOpen: true })}
        title="Drafts"
      >
        {doc?.title || doc?.id || draft?.name || "—"} <span class="muted">▾</span>
      </button>
      <div class="group">
        <button type="button" class="icon" disabled={!past} onClick={undo} title="Undo (Ctrl+Z)">
          ↶
        </button>
        <button
          type="button"
          class="icon"
          disabled={!future}
          onClick={redo}
          title="Redo (Ctrl+Shift+Z)"
        >
          ↷
        </button>
      </div>
      <span class="spacer" />
      <button
        type="button"
        class={errors ? "bad" : issues ? "good" : ""}
        onClick={() => {
          const found = runValidation();
          if (found.length === 0)
            toast("No problems found in the browser. The authority: scenario-document validate");
        }}
        title="Check the document in the browser"
      >
        Validate
        {issues
          ? ` · ${errors} error${errors === 1 ? "" : "s"}, ${warnings} warning${warnings === 1 ? "" : "s"}`
          : ""}
      </button>
      <button
        type="button"
        onClick={() => {
          const out = exportYaml();
          if (out) download(out.name, out.text);
        }}
        title="Download the document as YAML (Ctrl+S)"
      >
        Download YAML
      </button>
      <button
        type="button"
        onClick={async () => {
          const url = await shareUrl();
          if (!url) return;
          try {
            await navigator.clipboard.writeText(url);
            toast("Link copied: it carries the whole document");
          } catch {
            prompt("Copy this link", url);
          }
        }}
        title="A link that opens this document"
      >
        Share
      </button>
      <GitHubButton />
      <ChangesButton />
      <AgentButton />
      <button
        type="button"
        class={previewOpen ? "primary" : "accent"}
        onClick={() => app.set({ previewOpen: !previewOpen })}
        title="Run the scenario in the browser (P)"
      >
        {previewOpen ? "Close preview" : "▶ Preview"}
      </button>
      <button
        type="button"
        class="icon"
        title="Light / dark"
        onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
      >
        {theme === "dark" ? "☀" : "☾"}
      </button>
    </header>
  );
}

function DraftsDialog() {
  const drafts = useSelector(app, (s) => s.drafts);
  const current = useSelector(app, (s) => s.draft?.id);
  return (
    <Dialog title="Drafts" onClose={() => app.set({ draftsOpen: false })}>
      <p class="muted small">
        Drafts are kept in this browser only. Download the YAML to keep or share a scenario.
      </p>
      <div class="inline wrap">
        <button type="button" class="primary" onClick={() => newFromTemplate("starter")}>
          New from the cut-in starter
        </button>
        <button type="button" onClick={() => newFromTemplate("blank")}>
          New blank
        </button>
        <button
          type="button"
          onClick={async () => {
            const files = await pickFiles(".yaml,.yml", true);
            await importFiles(files);
          }}
        >
          Import YAML…
        </button>
        <button
          type="button"
          onClick={async () => {
            const files = await pickFiles(".yaml,.yml,.xosc", true);
            await importFiles(files);
          }}
          title="Convert a scenario_simulator_v2 scenario (TIER IV YAML or .xosc, with its catalogs) on the open draft's map"
        >
          Import ssv2 scenario…
        </button>
        <button
          type="button"
          onClick={async () => importSsv2Folder(await pickFolder())}
          title="Convert every scenario_simulator_v2 scenario in a folder (with its catalogs) on the open draft's map, reading the map once"
        >
          Import ssv2 folder…
        </button>
        <button
          type="button"
          onClick={() => {
            app.set({ draftsOpen: false });
            githubStore.set({ dialogOpen: true, error: null });
          }}
          title="Edit the scenarios of a scenario package's GitHub repository"
        >
          Open from GitHub…
        </button>
        <button
          type="button"
          onClick={chooseUpgradeFolder}
          title="Choose an exported package's folder to bring it to this release"
        >
          Upgrade a package…
        </button>
      </div>
      <ul class="draft-list">
        {drafts.map((d) => (
          <li key={d.id} class={d.id === current ? "current" : ""}>
            <button type="button" class="link grow" onClick={() => openDraft(d.id)}>
              <b>{d.name}</b>
              <span class="muted small">
                {" "}
                · {new Date(d.updatedAt).toLocaleString()}
                {d.github ? ` · ${d.github.repo}@${d.github.ref}` : ""}
              </span>
            </button>
            <button type="button" onClick={() => duplicateDraft(d.id)}>
              Duplicate
            </button>
            <button
              type="button"
              class="danger"
              onClick={() => {
                if (confirm(`Delete the draft "${d.name}"?`)) removeDraft(d.id);
              }}
            >
              Delete
            </button>
          </li>
        ))}
      </ul>
    </Dialog>
  );
}

function MapDialog() {
  const [users, setUsers] = useState<{ key: string; name: string; savedAt: string }[]>([]);
  const [osmUrl, setOsmUrl] = useState("");
  const [xodrUrl, setXodrUrl] = useState("");
  const refresh = () => listUserMaps().then(setUsers);
  useEffect(() => {
    refresh();
  }, []);
  const close = () => app.set({ mapDialogOpen: false });
  return (
    <Dialog title="Map" onClose={close}>
      <p class="muted small">
        The map is the Lanelet2 <code>.osm</code>, drawn in CARLA coordinates; its OpenDRIVE{" "}
        <code>.xodr</code> gives the geo offset and runs the preview. Load its{" "}
        <code>map_projector_info.yaml</code> with them if it has one. The document's{" "}
        <code>map</code> paths are what a run uses; set them in the Scenario inspector.
      </p>
      <h4>Shipped with the site</h4>
      {BUILTIN_MAPS.map((m) => (
        <button
          type="button"
          key={m.key}
          onClick={() => {
            setDraftMap({ kind: "builtin", key: m.key });
            close();
          }}
        >
          {m.title}
        </button>
      ))}
      <h4>Your files</h4>
      <button
        type="button"
        class="primary"
        onClick={async () => {
          const files = await pickFiles(".osm,.xodr,.gz,.yaml", true);
          if (!(await applyMapFiles(files))) {
            toast("Choose a .osm (and its .xodr)", "error");
            return;
          }
          close();
        }}
      >
        Load .osm + .xodr…
      </button>
      <ul class="draft-list">
        {users.map((u) => (
          <li key={u.key}>
            <button
              type="button"
              class="link grow"
              onClick={() => {
                setDraftMap({ kind: "user", key: u.key });
                close();
              }}
            >
              {u.name} <span class="muted small">· {new Date(u.savedAt).toLocaleString()}</span>
            </button>
            <button type="button" class="danger" onClick={() => deleteUserMap(u.key).then(refresh)}>
              Forget
            </button>
          </li>
        ))}
      </ul>
      <h4>From a URL</h4>
      <div class="fields">
        <label class="row wide">
          <span class="row-label">.osm URL</span>
          <input
            type="url"
            value={osmUrl}
            onInput={(e) => setOsmUrl((e.target as HTMLInputElement).value)}
          />
        </label>
        <label class="row wide">
          <span class="row-label">.xodr URL</span>
          <input
            type="url"
            value={xodrUrl}
            onInput={(e) => setXodrUrl((e.target as HTMLInputElement).value)}
          />
        </label>
      </div>
      <button
        type="button"
        disabled={!osmUrl}
        onClick={() => {
          setDraftMap({ kind: "url", osm: osmUrl, xodr: xodrUrl || undefined });
          close();
        }}
      >
        Load from URL
      </button>
    </Dialog>
  );
}

function IssuesPanel() {
  const issues = useSelector(app, (s) => s.issues);
  const doc = useSelector(app, (s) => s.doc);
  if (!issues || !doc) return null;
  const pick = (target?: string) => {
    if (!target) return;
    if (doc.entities.some((e) => e.id === target)) select({ kind: "entity", id: target });
    else if (doc.actions.some((a) => a.id === target)) select({ kind: "action", id: target });
    else select({ kind: "condition", id: target });
  };
  return (
    <div class="issues">
      <header class="section-head">
        <h4>
          {issues.length
            ? `${issues.length} problem${issues.length > 1 ? "s" : ""}`
            : "No problems the browser can see"}
        </h4>
        <span class="spacer" />
        <button type="button" class="icon" onClick={() => app.set({ issues: null })} title="Close">
          ×
        </button>
      </header>
      <ul>
        {issues.map((i, n) => (
          <li key={n} class={i.level}>
            <button type="button" class="link" onClick={() => pick(i.target)}>
              <span class={`badge ${i.level === "error" ? "bad" : "warn"}`}>{i.level}</span>{" "}
              {i.message}
              <span class="muted small"> {i.path}</span>
            </button>
          </li>
        ))}
      </ul>
      <p class="muted small">
        The framework's validator is the authority: download the YAML and run{" "}
        <code>uv run scenario-document validate draft.yaml</code>; build the package with{" "}
        <code>uv run scenario-document export draft.yaml</code>.
      </p>
    </div>
  );
}

function Toast() {
  const t = useSelector(app, (s) => s.toast);
  return t ? <div class={`toast ${t.level}`}>{t.text}</div> : null;
}

export function App() {
  const doc = useSelector(app, (s) => s.doc);
  const map = useSelector(app, (s) => s.map);
  const previewOpen = useSelector(app, (s) => s.previewOpen);
  const draftsOpen = useSelector(app, (s) => s.draftsOpen);
  const mapDialogOpen = useSelector(app, (s) => s.mapDialogOpen);
  const theme = useSelector(app, (s) => s.theme);
  const githubOpen = useSelector(githubStore, (s) => s.dialogOpen);
  const agentDialogOpen = useSelector(agentStore, (s) => s.dialogOpen);
  const changesOpen = useSelector(changeStore, (s) => s.open);
  // Undone back to before the agent's edit: nothing of it to mark any more.
  useEffect(() => {
    const edit = changeStore.get().edit;
    if (edit && doc === edit.before) changeStore.set({ edit: null, open: false });
  }, [doc]);
  const [dragging, setDragging] = useState(false);
  // A pairing this tab made before a reload: the agent may still be there.
  useEffect(restorePairing, []);
  // The preview opens below the timeline: bring it into view.
  useEffect(() => {
    if (previewOpen) document.querySelector(".preview-pane")?.scrollIntoView({ block: "start" });
  }, [previewOpen]);
  const depth = useRef(0);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  // The preview runs when it opens, and says when its run is of an older
  // document or another map.
  useEffect(() => {
    if (previewOpen) void preview.open();
    else preview.close();
  }, [previewOpen]);
  useEffect(() => {
    if (previewOpen && doc) preview.documentChanged(doc);
  }, [doc]);
  useEffect(() => {
    if (previewOpen) preview.mapChanged(map);
  }, [map]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const typing = (e.target as HTMLElement)?.closest?.(
        "input, textarea, select, [contenteditable]",
      );
      const mod = e.ctrlKey || e.metaKey;
      if (mod && e.key.toLowerCase() === "z" && !typing) {
        e.preventDefault();
        if (e.shiftKey) redo();
        else undo();
      } else if (mod && e.key.toLowerCase() === "y" && !typing) {
        e.preventDefault();
        redo();
      } else if (mod && e.key.toLowerCase() === "s") {
        e.preventDefault();
        const out = exportYaml();
        if (out) download(out.name, out.text);
      } else if (!typing && !mod && e.key === "p") {
        app.set({ previewOpen: !app.get().previewOpen });
      } else if (!typing && !mod && e.key === "r" && app.get().previewOpen) {
        void preview.run();
      } else if (e.key === "Escape") {
        if (app.get().picking) app.set({ picking: null });
        else {
          app.set({ draftsOpen: false, mapDialogOpen: false });
          agentStore.set({ dialogOpen: false });
          githubStore.set({ dialogOpen: false });
          changeStore.set({ open: false });
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  return (
    <div
      class={`app${previewOpen ? " previewing" : ""}`}
      onDragEnter={(e) => {
        if (!e.dataTransfer?.types.includes("Files")) return;
        depth.current++;
        setDragging(true);
      }}
      onDragOver={(e) => {
        if (e.dataTransfer?.types.includes("Files")) e.preventDefault();
      }}
      onDragLeave={() => {
        depth.current = Math.max(0, depth.current - 1);
        if (!depth.current) setDragging(false);
      }}
      onDrop={(e) => {
        if (!e.dataTransfer?.files.length) return;
        e.preventDefault();
        depth.current = 0;
        setDragging(false);
        void importFiles([...e.dataTransfer.files]);
      }}
    >
      <Header />
      <main class="workspace">
        <div class="left">
          <div class="pane timeline-pane">
            <Timeline />
          </div>
          {previewOpen ? (
            <div class="pane preview-pane">
              <PreviewStage />
            </div>
          ) : null}
        </div>
        <div class="right">
          <div class="pane inspector-pane">
            <IssuesPanel />
            <Inspector />
          </div>
          <div class="pane map-pane">{previewOpen ? <PreviewStatus /> : <MapPanel />}</div>
        </div>
      </main>
      {draftsOpen ? <DraftsDialog /> : null}
      {mapDialogOpen ? <MapDialog /> : null}
      <UpgradeDialog />
      {githubOpen ? <GitHubDialog /> : null}
      {agentDialogOpen ? <AgentDialog /> : null}
      {changesOpen ? <ChangesDialog /> : null}
      {dragging ? (
        <div class="dropzone">
          Drop a scenario .yaml, a scenario_simulator_v2 scenario (.yaml / .xosc), or a map's .osm +
          .xodr
        </div>
      ) : null}
      <Ssv2Status />
      <Ssv2ReportDialog />
      <Toast />
    </div>
  );
}
