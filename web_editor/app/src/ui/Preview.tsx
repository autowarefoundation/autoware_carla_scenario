// The preview: the framework's run of the document, in the browser (Pyodide,
// the in-process mini-carla, the STL driver as the ego), shown as its Rerun
// recording, its verdict and how each verdict condition ended.

import { useEffect, useRef, useState } from "preact/hooks";
import { namedBuiltin } from "../map/maps";
import { describeCondition } from "../model/describe";
import { findCondition, type ScenarioDocument } from "../model/doc";
import { preview } from "../preview/controller";
import { rerunViewerBaseUrl } from "../preview/rerunViewer";
import { type ConditionStatus, conditionId, type PreviewOutcome } from "../preview/types";
import { loopPlayback, playFromStart, seekWhenLoaded, setShownViewer } from "../preview/viewerTime";
import { app, previewStore, select, setDraftMap, toast } from "../state/app";
import { useSelector } from "../state/createStore";
import { addXodr, pickFiles } from "./mapFiles";

/** Rerun's web viewer (`@rerun-io/web-viewer`, the minor version the
 *  recording is written with), loaded the first time a recording is shown. */
function RerunView(props: { recording: Uint8Array; viewTime?: number | null }) {
  const parent = useRef<HTMLDivElement>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    const el = parent.current;
    if (!el) return;
    let cancelled = false;
    let stop = () => {};
    void (async () => {
      try {
        const { WebViewer } = await import("@rerun-io/web-viewer");
        if (cancelled) return;
        const viewer = new WebViewer();
        let unloop = () => {};
        stop = () => {
          unloop();
          setShownViewer(null);
          viewer.stop();
        };
        // `base_url` is an option start() reads but its types do not list.
        const options: Parameters<typeof viewer.start>[2] & { base_url?: string } = {
          base_url: rerunViewerBaseUrl(),
          hide_welcome_screen: true,
          width: "100%",
          height: "100%",
          theme: app.get().theme === "dark" ? "dark" : "light",
        };
        await viewer.start(null, el, options);
        if (cancelled) return;
        viewer.open_channel("preview").send_rrd(props.recording);
        setShownViewer(viewer);
        // The same run converted again opens where it was; a new run plays
        // from its start.
        if (typeof props.viewTime === "number") seekWhenLoaded(viewer, props.viewTime);
        else playFromStart(viewer);
        unloop = loopPlayback(viewer);
      } catch (e) {
        if (!cancelled) setError(e instanceof Error ? e.message : String(e));
      }
    })();
    return () => {
      cancelled = true;
      stop();
      el.replaceChildren();
    };
  }, [props.recording]);
  return (
    <div class="rerun-view" ref={parent}>
      {error ? <div class="preview-message error">Rerun's viewer failed: {error}</div> : null}
    </div>
  );
}

function download(name: string, bytes: Uint8Array) {
  const url = URL.createObjectURL(
    new Blob([bytes as BlobPart], { type: "application/octet-stream" }),
  );
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function Verdict(props: { outcome: PreviewOutcome }) {
  const { passed, verdict, message, elapsed } = props.outcome;
  const kind =
    passed === null ? "error" : verdict === "invalid" ? "invalid" : passed ? "pass" : "fail";
  return (
    <div class={`verdict-banner ${kind}`}>
      {passed === null
        ? "NO VERDICT"
        : verdict === "invalid"
          ? "INVALID"
          : passed
            ? "PASS"
            : "FAIL"}
      {elapsed !== null ? ` at ${elapsed.toFixed(2)} s` : ""}
      <span class="small"> · {message}</span>
    </div>
  );
}

/** What went wrong, of a Python traceback: its last exception. The whole of it
 *  is in the run's log. */
export function shortError(message: string | null): string {
  const text = message ?? "";
  if (!text.startsWith("Traceback (most recent call last)")) return text;
  const last = [...text.matchAll(/^[A-Za-z_][\w.]*(?:: |$)/gm)].at(-1);
  return last ? text.slice(last.index + last[0].length).trim() || last[0].trim() : text;
}

/** What to do about a map loaded without its OpenDRIVE: go back to the
 *  site's map when the document names it, or add the file. The preview runs
 *  once the map has one (Controller.mapChanged). */
function MissingXodr(props: { doc: ScenarioDocument }) {
  const builtin = namedBuiltin(props.doc.map);
  return (
    <div class="inline wrap">
      {builtin ? (
        <button
          type="button"
          class="primary"
          onClick={() => setDraftMap({ kind: "builtin", key: builtin.key })}
          title="The map the scenario names, shipped with the site"
        >
          Use {builtin.title}
        </button>
      ) : null}
      <button
        type="button"
        onClick={async () => {
          if (!(await addXodr(await pickFiles(".xodr,.gz,.yaml", true))))
            toast("Choose the map's .xodr", "error");
        }}
      >
        Add its .xodr…
      </button>
    </div>
  );
}

export function PreviewStage() {
  const doc = useSelector(app, (s) => s.doc);
  const noXodr = useSelector(app, (s) => s.map !== null && !s.map.xodr);
  const p = useSelector(previewStore, (s) => s);
  if (!doc) return null;
  const running = p.status === "running";
  return (
    <div class="preview-stage">
      <div class="preview-controls">
        <button
          type="button"
          class="primary"
          disabled={running}
          onClick={() => void preview.run()}
          title="Run the scenario in the browser (R)"
        >
          {running ? "Running…" : p.outcome ? "↻ Run again" : "▶ Run"}
        </button>
        {p.outcome?.recording ? (
          <button
            type="button"
            onClick={() => download(`${doc.id}.rrd`, p.outcome!.recording!)}
            title="The run's Rerun recording (open it with `rerun <file>`)"
          >
            Download .rrd
          </button>
        ) : null}
        {p.outcome?.recording ? (
          <label
            class="toggle small"
            title="The traffic lights' ids and states, and their stop lines, written in the 3D view"
          >
            <input
              type="checkbox"
              checked={p.lightLabels}
              onChange={(e) => void preview.setLightLabels(e.currentTarget.checked)}
            />{" "}
            Light labels
          </label>
        ) : null}
        {p.stale && !running ? (
          <span class="badge warn" title="Run it again to see the edited scenario">
            edited since this run
          </span>
        ) : null}
      </div>
      <div class="preview-canvas">
        {p.outcome?.recording ? (
          <RerunView recording={p.outcome.recording} viewTime={p.outcome.viewTime} />
        ) : null}
        {p.outcome ? <Verdict outcome={p.outcome} /> : null}
        {running || p.status === "error" ? (
          <div class={`preview-message ${running ? "loading" : "error"}`}>
            {running ? p.message : shortError(p.message)}
            {!running && noXodr ? <MissingXodr doc={doc} /> : null}
          </div>
        ) : null}
      </div>
    </div>
  );
}

function statusText(doc: ScenarioDocument, s: ConditionStatus): string {
  const id = conditionId(s.label);
  const found = id ? findCondition(doc, id) : null;
  return found ? describeCondition(doc, found.node) : s.label;
}

export function PreviewStatus() {
  const doc = useSelector(app, (s) => s.doc);
  const p = useSelector(previewStore, (s) => s);
  if (!doc) return null;
  const outcome = p.outcome;
  return (
    <div class="preview-status">
      <p class="muted small">
        Browser preview: the framework itself (autoware_carla_scenario on Pyodide), on mini-carla
        running in the page, with the STL driver as the ego. The same run as{" "}
        <code>scenario server=mini_carla</code> with that driver, to a tolerance: check it in CARLA
        too.
      </p>
      <h4>Verdict conditions, at the end of the run</h4>
      {outcome ? (
        <ul class="status-list">
          {outcome.statuses.map((s) => {
            const id = conditionId(s.label);
            return (
              <li key={s.label} title={s.message}>
                <span class={`side ${s.role}`}>{s.role.toUpperCase()}</span>
                {id && findCondition(doc, id) ? (
                  <button
                    type="button"
                    class="link"
                    onClick={() => select({ kind: "condition", id })}
                  >
                    {statusText(doc, s)}
                  </button>
                ) : (
                  <span>{statusText(doc, s)}</span>
                )}
                <span class={`truth ${s.satisfied ? "true" : "false"}`} />
              </li>
            );
          })}
        </ul>
      ) : (
        <p class="muted small">Not run yet.</p>
      )}
      {p.status === "error" || (outcome && outcome.passed === null) ? (
        <details class="note warn">
          <summary>The run's log</summary>
          <pre class="run-log">{p.status === "error" ? p.message : outcome?.log}</pre>
        </details>
      ) : null}
    </div>
  );
}
