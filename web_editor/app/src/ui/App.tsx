import { useEffect, useRef, useState } from "preact/hooks";
import { agentStore, restorePairing } from "../agent/bridge";
import { changeStore } from "../agent/changes";
import { BUILTIN_MAPS, deleteUserMap, listUserMaps, saveUserMap } from "../map/maps";
import {
  FIRST_COMPARABLE_RELEASE,
  FRAMEWORK_VERSION,
  upgradeScript,
  upgradeStatus,
} from "../model/packageManifest";
import { preview } from "../preview/controller";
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
import { Inspector } from "./Inspector";
import { MapPanel } from "./MapPanel";
import { PreviewStage, PreviewStatus } from "./Preview";
import { Timeline } from "./Timeline";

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

async function importFiles(files: File[]) {
  const yaml = files.filter((f) => /\.ya?ml$/i.test(f.name));
  const osm = files.find((f) => /\.osm(\.gz)?$/i.test(f.name));
  const xodr = files.find((f) => /\.xodr(\.gz)?$/i.test(f.name));
  for (const f of yaml) importYaml(await f.text(), f.name);
  if (osm) await applyMapFiles(osm, xodr ?? null);
  else if (xodr && !yaml.length) toast("Drop the .osm together with the .xodr", "error");
}

async function applyMapFiles(osm: File, xodr: File | null) {
  const key = await saveUserMap(
    osm.name.replace(/\.gz$/, ""),
    await osm.arrayBuffer(),
    xodr ? await xodr.arrayBuffer() : null,
  );
  setDraftMap({ kind: "user", key });
  toast(
    `Using ${osm.name}${xodr ? ` + ${xodr.name}` : " (no .xodr: CARLA coordinates without its offset, and no preview)"}`,
  );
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
        <span class="logo">◆</span> Scenario Editor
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

function Dialog(props: {
  title: string;
  onClose: () => void;
  children: preact.ComponentChildren;
  wide?: boolean;
}) {
  return (
    <div class="backdrop" onClick={props.onClose}>
      <div
        class={`dialog${props.wide ? " wide" : ""}`}
        onClick={(e) => e.stopPropagation()}
        role="dialog"
      >
        <header class="section-head">
          <h2>{props.title}</h2>
          <span class="spacer" />
          <button type="button" class="icon" onClick={props.onClose} title="Close">
            ×
          </button>
        </header>
        {props.children}
      </div>
    </div>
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
          title="An exported package's scenario/manifest.yaml: how to bring the package to this release"
          onClick={async () => {
            const files = await pickFiles(".yaml,.yml", false);
            await importFiles(files);
          }}
        >
          Upgrade a package…
        </button>
      </div>
      <ul class="draft-list">
        {drafts.map((d) => (
          <li key={d.id} class={d.id === current ? "current" : ""}>
            <button type="button" class="link grow" onClick={() => openDraft(d.id)}>
              <b>{d.name}</b>
              <span class="muted small"> · {new Date(d.updatedAt).toLocaleString()}</span>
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

function UpgradeDialog() {
  const manifest = useSelector(app, (s) => s.upgradePackage);
  const [copied, setCopied] = useState(false);
  if (!manifest) return null;
  const close = () => app.set({ upgradePackage: null });
  const status = upgradeStatus(manifest);
  const { script, checked } = upgradeScript(manifest);
  const exported = manifest.frameworkVersion ?? "an unrecorded release";
  return (
    <Dialog title={`Upgrade ${manifest.title}`} onClose={close} wide>
      <p>
        The package <code>{manifest.distribution ?? manifest.scenarioId}</code> was exported with
        autoware-carla-scenario <b>{exported}</b>
        {manifest.frameworkSource && manifest.frameworkSource !== "version"
          ? ` (from ${manifest.frameworkSource === "path" ? "a local path" : "a git commit"})`
          : ""}
        ; this editor is <b>{FRAMEWORK_VERSION}</b>.
      </p>
      {status === "current" ? (
        <p class="muted">It is already on this release: there is nothing to upgrade.</p>
      ) : status === "newer" ? (
        <p class="muted">
          It was exported with a newer release than this editor's: open it in that release's editor
          (<code>&lt;site&gt;/&lt;version&gt;/editor/</code>).
        </p>
      ) : (
        <>
          <p class="muted small">
            A package is generated from its document, so it is upgraded by exporting the document
            again with the newer release: <code>scenario-document upgrade</code> replaces only the
            files the export generates, and leaves your own (and <code>.git</code>) alone.
            {checked
              ? " The preview before and after the upgrade (mini-carla with the STL driver) is " +
                "compared, and compare-runs exits 1 when the upgrade changed what the scenario " +
                "does. Replace MAP.xodr and MAP.osm with the scenario's map."
              : ` Its release is older than ${FIRST_COMPARABLE_RELEASE}, the first whose ` +
                "preview can run from its release alone, so the upgrade is checked by the " +
                "package's own tests (the upgrade runs them)."}
          </p>
          <pre class="script">{script}</pre>
          <div class="inline">
            <button
              type="button"
              class="primary"
              onClick={async () => {
                await navigator.clipboard.writeText(script);
                setCopied(true);
              }}
            >
              {copied ? "Copied" : "Copy"}
            </button>
          </div>
        </>
      )}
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
        <code>.xodr</code> gives the geo offset and runs the preview. The document's{" "}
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
          const files = await pickFiles(".osm,.xodr,.gz", true);
          const osm = files.find((f) => /\.osm(\.gz)?$/i.test(f.name));
          if (!osm) {
            toast("Choose a .osm (and its .xodr)", "error");
            return;
          }
          await applyMapFiles(osm, files.find((f) => /\.xodr(\.gz)?$/i.test(f.name)) ?? null);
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
      {agentDialogOpen ? <AgentDialog Dialog={Dialog} /> : null}
      {changesOpen ? <ChangesDialog Dialog={Dialog} /> : null}
      {dragging ? <div class="dropzone">Drop a scenario .yaml, or a map's .osm + .xodr</div> : null}
      <Toast />
    </div>
  );
}
