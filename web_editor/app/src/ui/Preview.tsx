// The preview: the simulation drawn on the map, its controls, and what it
// says about the scenario (verdict, rule robustness, conditions, actions,
// what it does not simulate).

import { MapCanvas, type OverlayContext } from "../map/MapCanvas";
import { poseAt } from "../map/osm";
import { actionTitle, describeCondition } from "../model/describe";
import { entityColor, findCondition, type ScenarioDocument, spawnS } from "../model/doc";
import { actionSpec, conditionSpec } from "../model/schema";
import { preview } from "../preview/controller";
import type { Frame } from "../preview/types";
import { app, previewStore, select } from "../state/app";
import { useSelector } from "../state/createStore";

const SPEEDS = [0.25, 0.5, 1, 2, 4, 8];
const LIGHT: Record<string, string> = {
  Red: "#e03131",
  Yellow: "#f59f00",
  Green: "#2f9e44",
  Off: "#868e96",
};

function drawFrame(o: OverlayContext, frame: Frame, doc: ScenarioDocument) {
  const { ctx, toScreen, view } = o;
  const k = view.scale;
  // The ego's plan.
  if (frame.ego_plan.length > 1) {
    ctx.save();
    ctx.strokeStyle = entityColor(doc, frame.actors.find((a) => a.kind === "ego")?.id ?? "ego");
    ctx.globalAlpha = 0.75;
    ctx.lineWidth = Math.max(2, 0.6 * k);
    ctx.setLineDash([6, 5]);
    ctx.beginPath();
    frame.ego_plan.forEach(([x, y], i) => {
      const [sx, sy] = toScreen(x, y);
      if (i) ctx.lineTo(sx, sy);
      else ctx.moveTo(sx, sy);
    });
    ctx.stroke();
    ctx.restore();
  }
  for (const l of frame.lights) {
    const [sx, sy] = toScreen(l.x, l.y);
    ctx.beginPath();
    ctx.arc(sx, sy, Math.max(4, Math.min(9, 0.9 * k)), 0, Math.PI * 2);
    ctx.fillStyle = LIGHT[l.state] ?? "#868e96";
    ctx.fill();
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = "#1118";
    ctx.stroke();
  }
  for (const a of frame.actors) {
    if (!a.spawned) continue;
    const [sx, sy] = toScreen(a.x, a.y);
    const color = doc.entities.some((e) => e.id === a.id) ? entityColor(doc, a.id) : "#868e96";
    const len = Math.max(a.length * k, 6);
    const wid = Math.max(a.width * k, 4);
    ctx.save();
    ctx.translate(sx, sy);
    ctx.rotate((a.yaw * Math.PI) / 180);
    ctx.fillStyle = color;
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 1.5;
    if (a.kind === "pedestrian") {
      ctx.beginPath();
      ctx.arc(0, 0, Math.max(4, 0.4 * k), 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    } else {
      ctx.beginPath();
      ctx.roundRect(-len / 2, -wid / 2, len, wid, Math.min(3, wid / 3));
      ctx.fill();
      ctx.stroke();
      // Windscreen: which way is forward.
      ctx.fillStyle = "rgba(255,255,255,0.7)";
      ctx.fillRect(
        len / 2 - Math.max(2, len * 0.22),
        -wid / 2 + 1.5,
        Math.max(1.5, len * 0.08),
        wid - 3,
      );
    }
    ctx.restore();
    ctx.font = "bold 11px system-ui, sans-serif";
    ctx.lineWidth = 3;
    ctx.strokeStyle = o.palette.bg;
    const label = `${doc.entities.find((e) => e.id === a.id)?.title || a.id} ${(a.speed * 3.6).toFixed(0)} km/h`;
    ctx.strokeText(label, sx + 10, sy - 10);
    ctx.fillStyle = o.palette.text;
    ctx.fillText(label, sx + 10, sy - 10);
  }
}

export function PreviewStage() {
  const doc = useSelector(app, (s) => s.doc);
  const map = useSelector(app, (s) => s.map);
  const p = useSelector(previewStore, (s) => s);
  if (!doc) return null;
  const frame = p.frame;
  const timeout = typeof doc.timeout_seconds === "number" ? doc.timeout_seconds : 30;
  const ego = frame?.actors.find((a) => a.kind === "ego");
  const verdict = frame?.verdict;
  // Start close to the ego's spawn: the road users are a few metres long.
  const egoEntity = doc.entities.find((e) => e.kind === "ego");
  const egoLanelet = egoEntity ? map?.lanelets.lanelets[egoEntity.spawn?.lanelet_id] : undefined;
  const start = egoLanelet && egoEntity ? poseAt(egoLanelet, spawnS(egoEntity.spawn)) : null;
  const fit: [number, number, number, number] | null = start
    ? [start.x - 45, start.y - 45, start.x + 45, start.y + 45]
    : null;
  return (
    <div class="preview-stage">
      <div class="preview-controls">
        <button
          type="button"
          class="primary"
          disabled={p.status !== "ready"}
          onClick={() => preview.toggle()}
          title="Play / pause (Space)"
        >
          {p.playing ? "❚❚ Pause" : verdict ? "↻ Replay" : "▶ Play"}
        </button>
        <button
          type="button"
          disabled={p.status !== "ready"}
          onClick={() => preview.stepOnce()}
          title="One tick"
        >
          Step
        </button>
        <button
          type="button"
          disabled={p.status !== "ready"}
          onClick={() => preview.restart()}
          title="Back to t = 0"
        >
          Restart
        </button>
        <label class="inline small">
          Speed
          <select
            value={String(p.speed)}
            onChange={(e) =>
              previewStore.set({ speed: Number((e.target as HTMLSelectElement).value) })
            }
          >
            {SPEEDS.map((s) => (
              <option value={String(s)} key={s}>
                {s}×
              </option>
            ))}
          </select>
        </label>
        <input
          class="scrubber"
          type="range"
          min={0}
          max={timeout}
          step={0.05}
          value={frame?.t ?? 0}
          disabled={p.status !== "ready"}
          onChange={(e) => preview.seek(Number((e.target as HTMLInputElement).value))}
        />
        <span class="time">
          {(frame?.t ?? 0).toFixed(2)} / {timeout.toFixed(0)} s
        </span>
        <label class="inline small" title="Keep the ego in view">
          <input
            type="checkbox"
            checked={p.follow}
            onChange={(e) => previewStore.set({ follow: (e.target as HTMLInputElement).checked })}
          />
          Follow ego
        </label>
      </div>
      <div class="preview-canvas">
        <MapCanvas
          map={map?.lanelets ?? null}
          initialFit={fit}
          redraw={frame}
          follow={p.follow && ego ? { x: ego.x, y: ego.y } : null}
          overlay={frame ? (o) => drawFrame(o, frame, doc) : undefined}
        />
        {verdict ? (
          <div class={`verdict-banner ${verdict.result}`}>
            {verdict.result === "pass" ? "PASS" : "FAIL"} at {verdict.t.toFixed(2)} s
            <span class="small">
              {" "}
              · {verdict.reason === "timeout" ? "timeout" : reasonText(doc, verdict.reason)}
            </span>
          </div>
        ) : null}
        {p.status === "loading" || p.status === "error" ? (
          <div class={`preview-message ${p.status}`}>{p.message}</div>
        ) : null}
        {p.stale && p.status === "ready" ? (
          <div class="preview-stale small">Reloading the edited scenario…</div>
        ) : null}
      </div>
    </div>
  );
}

function reasonText(doc: ScenarioDocument, id: string): string {
  const found = findCondition(doc, id);
  return found ? describeCondition(doc, found.node) : id;
}

export function PreviewStatus() {
  const doc = useSelector(app, (s) => s.doc);
  const frame = useSelector(previewStore, (s) => s.frame);
  if (!doc) return null;
  const stl = Object.entries(frame?.stl ?? {});
  const unsupported = frame?.unsupported ?? [];
  const warnings = frame?.warnings ?? [];
  return (
    <div class="preview-status">
      <p class="muted small">
        Browser preview: mini-carla's kinematic world with the STL driver as the ego, in
        WebAssembly. A sketch of the scenario, not the CARLA run: check it with{" "}
        <code>scenario-document validate</code> and run it in CARLA.
      </p>
      <h4>STL rules (ego plan)</h4>
      {stl.length ? (
        <div class="bars">
          {stl.map(([name, rho]) => {
            const w = Math.min(50, Math.abs(rho) * 25);
            return (
              <div class="bar-row" key={name} title={`robustness ${rho.toFixed(3)}`}>
                <span class="bar-label">{name}</span>
                <span class="bar-track">
                  <span class="bar-axis" />
                  <span
                    class={`bar ${rho >= 0 ? "ok" : "bad"}`}
                    style={{ left: rho >= 0 ? "50%" : `${50 - w}%`, width: `${w}%` }}
                  />
                </span>
                <span class="bar-value">{rho.toFixed(2)}</span>
              </div>
            );
          })}
        </div>
      ) : (
        <p class="muted small">No plan yet.</p>
      )}
      <h4>Actions</h4>
      <ul class="status-list">
        {doc.actions.map((a) => {
          const state = frame?.actions[a.id] ?? "—";
          return (
            <li key={a.id}>
              <button
                type="button"
                class="link"
                onClick={() => select({ kind: "action", id: a.id })}
              >
                {actionTitle(doc, a.id)}
              </button>
              <span class={`state-badge state-${state}`}>{state}</span>
            </li>
          );
        })}
      </ul>
      <h4>Verdict conditions</h4>
      <ul class="status-list">
        {(["pass", "fail"] as const).flatMap((side) =>
          doc.assertions[side].map((c) => {
            const v = frame?.conditions[c.id];
            return (
              <li key={c.id}>
                <span class={`side ${side}`}>{side.toUpperCase()}</span>
                <button
                  type="button"
                  class="link"
                  onClick={() => select({ kind: "condition", id: c.id })}
                >
                  {describeCondition(doc, c)}
                </button>
                {v !== undefined ? <span class={`truth ${v ? "true" : "false"}`} /> : null}
              </li>
            );
          }),
        )}
      </ul>
      {unsupported.length ? (
        <div class="note warn">
          <b>Not simulated in the browser</b>:{" "}
          {unsupported.map((u) => actionSpec(u)?.title ?? conditionSpec(u)?.title ?? u).join(", ")}.
          Their actions are skipped and their conditions never hold here; the CARLA run does
          simulate them.
        </div>
      ) : null}
      {warnings.length ? (
        <div class="note">
          {warnings.map((w) => (
            <div key={w}>{w}</div>
          ))}
        </div>
      ) : null}
    </div>
  );
}
