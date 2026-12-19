// The Upgrade dialog: bring an exported Scenario Package to this editor's
// release, in the browser with one click (src/upgrade/), or with the commands
// it shows (docs/scenario_editor.md, "Upgrading an exported package").

import { useEffect, useState } from "preact/hooks";
import { builtinFor, loadMap } from "../map/maps";
import {
  FIRST_COMPARABLE_RELEASE,
  FRAMEWORK_VERSION,
  upgradeScript,
  upgradeStatus,
} from "../model/packageManifest";
import { PreviewClient, wheelsUrl } from "../preview/client";
import { app, toast } from "../state/app";
import { useSelector } from "../state/createStore";
import { type PackageFolder, pickPackageFolder, writeToFolder, zip } from "../upgrade/folder";
import {
  type BrowserUpgrade,
  manifestOf,
  type UpgradeEnvironment,
  upgradeInBrowser,
} from "../upgrade/upgrade";

type DialogComponent = (p: {
  title: string;
  onClose: () => void;
  children: preact.ComponentChildren;
  wide?: boolean;
}) => preact.JSX.Element;

/** This release's lock template, fetched once. */
let templateRequest: Promise<string | null> | null = null;
function lockTemplate(): Promise<string | null> {
  templateRequest ??= fetch(new URL("lock-template.json", document.baseURI).href)
    .then((r) => (r.ok ? r.text() : null))
    .catch(() => null);
  return templateRequest;
}

const basename = (p: unknown) =>
  typeof p === "string" ? (p.split(/[\\/]/).pop() ?? "").replace(/\.gz$/, "") : "";

const environment: UpgradeEnvironment = {
  worker: (wheels) => new PreviewClient(wheels),
  get wheels() {
    return wheelsUrl();
  },
  get site() {
    // The editor is at <site>/<version>/editor/.
    return new URL("../../", document.baseURI).href;
  },
  template: lockTemplate,
  async map(docMap) {
    const builtin = docMap ? builtinFor(docMap) : null;
    if (builtin) {
      const m = await loadMap({ kind: "builtin", key: builtin.key });
      return m.xodr ? { osm: m.osm, xodr: m.xodr } : null;
    }
    // The map loaded in the editor, if it is the one the document names.
    const loaded = app.get().map;
    if (loaded?.xodr && loaded.name === basename(docMap?.lanelet2_path))
      return { osm: loaded.osm, xodr: loaded.xodr };
    return null;
  },
};

/** Pick a package's folder and open the Upgrade dialog on it. */
export async function chooseUpgradeFolder(): Promise<void> {
  try {
    const folder = await pickPackageFolder();
    if (!folder) return;
    app.set({ upgradePackage: manifestOf(folder), upgradeFolder: folder, draftsOpen: false });
  } catch (e) {
    toast(e instanceof Error ? e.message : String(e), "error");
  }
}

function download(name: string, bytes: Uint8Array) {
  const url = URL.createObjectURL(new Blob([bytes as BlobPart], { type: "application/zip" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

type Step =
  | { kind: "idle" }
  | { kind: "running"; message: string }
  | { kind: "done"; upgrade: BrowserUpgrade; written: boolean }
  | { kind: "error"; message: string };

export function UpgradeDialog(props: { Dialog: DialogComponent }) {
  const { Dialog } = props;
  const manifest = useSelector(app, (s) => s.upgradePackage);
  const folder = useSelector(app, (s) => s.upgradeFolder);
  const [copied, setCopied] = useState(false);
  const [step, setStep] = useState<Step>({ kind: "idle" });
  const [hasTemplate, setHasTemplate] = useState<boolean | null>(null);
  useEffect(() => {
    if (manifest) void lockTemplate().then((t) => setHasTemplate(t !== null));
    setStep({ kind: "idle" });
  }, [manifest]);
  if (!manifest) return null;
  const running = step.kind === "running";
  const close = () => {
    if (running && !confirm("Stop watching the upgrade? It goes on until the page closes.")) return;
    app.set({ upgradePackage: null, upgradeFolder: null });
  };
  const status = upgradeStatus(manifest);
  const { script, checked } = upgradeScript(manifest);
  const exported = manifest.frameworkVersion ?? "an unrecorded release";

  const start = async (chosen: PackageFolder | null) => {
    let target = chosen;
    if (!target) {
      target = await pickPackageFolder().catch((e) => {
        setStep({ kind: "error", message: e instanceof Error ? e.message : String(e) });
        return null;
      });
      if (!target) return;
      try {
        app.set({ upgradePackage: manifestOf(target), upgradeFolder: target });
      } catch (e) {
        setStep({ kind: "error", message: e instanceof Error ? e.message : String(e) });
        return;
      }
    }
    setStep({ kind: "running", message: "Starting…" });
    try {
      const upgrade = await upgradeInBrowser(target, environment, (message) =>
        setStep({ kind: "running", message }),
      );
      setStep({ kind: "done", upgrade, written: false });
    } catch (e) {
      setStep({ kind: "error", message: e instanceof Error ? e.message : String(e) });
    }
  };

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
            again with the newer release: only the files the export generates change, and your own
            (and <code>.git</code>) are left alone. The scenario's preview on the package's release
            and on this one is compared, to tell whether the upgrade changed what it does.
          </p>
          <h4>In this browser</h4>
          {hasTemplate === false ? (
            <p class="muted small">
              This site has no lock template for its release (a development build of the editor), so
              the upgrade cannot run here: use the commands below.
            </p>
          ) : (
            <div class="inline wrap">
              <button
                type="button"
                class="primary"
                disabled={running || hasTemplate === null}
                onClick={() => start(folder)}
              >
                {folder ? `Upgrade ${folder.name}` : "Choose the package folder and upgrade…"}
              </button>
              {folder ? (
                <button type="button" disabled={running} onClick={() => start(null)}>
                  Another folder…
                </button>
              ) : null}
            </div>
          )}
          {step.kind === "running" ? <p class="muted small">{step.message}</p> : null}
          {step.kind === "error" ? <p class="error small">{step.message}</p> : null}
          {step.kind === "done" && folder ? (
            <UpgradeResult
              upgrade={step.upgrade}
              folder={folder}
              written={step.written}
              onWritten={() => setStep({ ...step, written: true })}
            />
          ) : null}
          <details>
            <summary>Or on the command line</summary>
            <p class="muted small">
              {checked
                ? "compare-runs exits 1 when the upgrade changed what the scenario does. " +
                  "Replace MAP.xodr and MAP.osm with the scenario's map."
                : `Its release is older than ${FIRST_COMPARABLE_RELEASE}, the first whose ` +
                  "preview can run from its release alone on the command line, so there the " +
                  "upgrade is checked by the package's own tests (the upgrade runs them)."}
            </p>
            <pre class="script">{script}</pre>
            <div class="inline">
              <button
                type="button"
                onClick={async () => {
                  await navigator.clipboard.writeText(script);
                  setCopied(true);
                }}
              >
                {copied ? "Copied" : "Copy"}
              </button>
            </div>
          </details>
        </>
      )}
    </Dialog>
  );
}

function FileList(props: { label: string; paths: string[] }) {
  if (!props.paths.length) return null;
  return (
    <p class="small">
      {props.label}:{" "}
      {props.paths.map((p, i) => (
        <span key={p}>
          {i ? ", " : ""}
          <code>{p}</code>
        </span>
      ))}
    </p>
  );
}

function UpgradeResult(props: {
  upgrade: BrowserUpgrade;
  folder: PackageFolder;
  written: boolean;
  onWritten: () => void;
}) {
  const { upgrade, folder, written } = props;
  const { outcome, comparison, uncompared } = upgrade;
  const changed = outcome.added.length + outcome.updated.length + outcome.removed.length;
  const write = async () => {
    try {
      if (folder.handle) {
        await writeToFolder(folder.handle, outcome.files, outcome.removed);
        toast(`Upgraded ${folder.name}: commit the changes.`);
      } else {
        download(`${folder.name}-upgrade.zip`, zip(outcome.files));
        toast("Extract the zip over the package's folder.");
      }
      props.onWritten();
    } catch (e) {
      toast(e instanceof Error ? e.message : String(e), "error");
    }
  };
  return (
    <div class="upgrade-result">
      <h4>
        {changed
          ? `The upgrade changes ${changed} file${changed === 1 ? "" : "s"}`
          : "Nothing to change: the package already is what this release exports"}
      </h4>
      <FileList label="Added" paths={outcome.added} />
      <FileList label="Updated" paths={outcome.updated} />
      <FileList label="Removed" paths={outcome.removed} />
      {outcome.documentFormat[0] !== outcome.documentFormat[1] ? (
        <p class="small">
          The document is converted from format {outcome.documentFormat[0]} to{" "}
          {outcome.documentFormat[1]}.
        </p>
      ) : null}
      {outcome.warnings.map((w) => (
        <p class="muted small" key={w}>
          {w}
        </p>
      ))}
      <h4>The scenario before and after</h4>
      {comparison ? (
        comparison.compatible ? (
          <p class="ok small">
            Compatible: the runs agree (largest drift{" "}
            {Math.max(0, ...Object.values(comparison.max_drift_m)).toFixed(3)} m).
          </p>
        ) : (
          <div class="error small">
            <p>The upgrade changed what the scenario does:</p>
            <ul>
              {comparison.breaking.map((b) => (
                <li key={b}>{b}</li>
              ))}
            </ul>
          </div>
        )
      ) : (
        <p class="muted small">Not compared. {uncompared}</p>
      )}
      {comparison?.notes.map((n) => (
        <p class="muted small" key={n}>
          {n}
        </p>
      ))}
      {changed ? (
        <div class="inline">
          <button type="button" class="primary" disabled={written} onClick={write}>
            {written
              ? "Done"
              : folder.handle
                ? `Write the changes to ${folder.name}`
                : "Download the changed files (.zip)"}
          </button>
        </div>
      ) : null}
      {changed && !folder.handle && outcome.removed.length ? (
        <p class="muted small">
          Delete the removed files from the folder after extracting the zip.
        </p>
      ) : null}
    </div>
  );
}
