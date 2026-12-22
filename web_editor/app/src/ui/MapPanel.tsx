// The edit view's map: the places the document names, as pins and marked
// lanelets in each entity's colour, and the lanelet picker.

import { type LaneletMark, MapCanvas, type Pin } from "../map/MapCanvas";
import { type LaneletMap, poseAt } from "../map/osm";
import {
  conditionRoots,
  entityColor,
  type ScenarioDocument,
  spawnS,
  walkConditions,
} from "../model/doc";
import { actionSpec, conditionSpec, type FieldSpec } from "../model/schema";
import { app, toast } from "../state/app";
import { useSelector } from "../state/createStore";

const WATCHED = "#868e96";

function laneletValues(fields: FieldSpec[], params: Record<string, any>): number[] {
  const out: number[] = [];
  for (const f of fields) {
    const v = params?.[f.name];
    if (f.kind === "lanelet" && typeof v === "number" && v > 0) out.push(v);
    if (f.kind === "lanelet_list" && Array.isArray(v))
      out.push(...v.map(Number).filter((x) => x > 0));
  }
  return out;
}

export function documentPlaces(
  doc: ScenarioDocument,
  map: LaneletMap | null,
  selectedId: string | null,
): { pins: Pin[]; marks: LaneletMark[] } {
  const pins: Pin[] = [];
  const marks: LaneletMark[] = [];
  for (const e of doc.entities) {
    const color = entityColor(doc, e.id);
    const spawnLanelet = map?.lanelets[e.spawn?.lanelet_id];
    marks.push({ id: e.spawn?.lanelet_id, color, style: "fill" });
    if (spawnLanelet) {
      const p = poseAt(spawnLanelet, spawnS(e.spawn, doc.parameters), e.spawn.t ?? 0);
      if (p)
        pins.push({
          x: p.x,
          y: p.y,
          // heading is radians, positive anticlockwise; CARLA's yaw is
          // degrees with y south, so anticlockwise is a negative yaw.
          yaw: p.yaw - ((e.spawn.heading ?? 0) * 180) / Math.PI,
          color,
          label: e.title || e.id,
          shape: "spawn",
        });
    }
    if (e.goal) {
      const goal = map?.lanelets[e.goal.lanelet_id];
      marks.push({ id: e.goal.lanelet_id, color, style: "outline" });
      const p = goal ? poseAt(goal, e.goal.s ?? 0) : null;
      if (p) pins.push({ x: p.x, y: p.y, color, label: `${e.title || e.id} goal`, shape: "goal" });
    }
  }
  for (const a of doc.actions) {
    const spec = actionSpec(a.type);
    if (!spec) continue;
    const color = a.actor ? entityColor(doc, a.actor) : WATCHED;
    for (const id of laneletValues(spec.fields, a.params ?? {}))
      marks.push({ id, color: a.id === selectedId ? "#e8590c" : color, style: "outline" });
  }
  for (const { root } of conditionRoots(doc)) {
    for (const c of walkConditions(root)) {
      const spec = conditionSpec(c.type);
      if (!spec) continue;
      const subject = spec.visual.subject ? c.params?.[spec.visual.subject] : null;
      const color =
        typeof subject === "string" && doc.entities.some((e) => e.id === subject)
          ? entityColor(doc, subject)
          : WATCHED;
      for (const id of laneletValues(spec.fields, c.params ?? {}))
        marks.push({ id, color, style: "outline" });
    }
  }
  return { pins, marks };
}

export function MapPanel() {
  const doc = useSelector(app, (s) => s.doc);
  const map = useSelector(app, (s) => s.map);
  const status = useSelector(app, (s) => s.mapStatus);
  const error = useSelector(app, (s) => s.mapError);
  const picking = useSelector(app, (s) => s.picking);
  const selection = useSelector(app, (s) => s.selection);
  const focus = useSelector(app, (s) => s.focus);
  if (!doc) return null;
  const selectedId =
    selection.kind === "action" || selection.kind === "entity" ? selection.id : null;
  const { pins, marks } = documentPlaces(doc, map?.lanelets ?? null, selectedId);
  if (picking)
    for (const id of picking.current) marks.push({ id, color: "var(--accent)", style: "fill" });
  // Fill marks need a real colour for canvas.
  const accent =
    getComputedStyle(document.documentElement).getPropertyValue("--accent").trim() || "#5b4dd6";
  for (const m of marks) if (m.color.startsWith("var(")) m.color = accent;
  const ego = doc.entities.find((e) => e.kind === "ego");
  const egoLanelet = ego && map?.lanelets.lanelets[ego.spawn?.lanelet_id];
  const fit: [number, number, number, number] | null = egoLanelet
    ? [
        egoLanelet.bbox[0] - 120,
        egoLanelet.bbox[1] - 120,
        egoLanelet.bbox[2] + 120,
        egoLanelet.bbox[3] + 120,
      ]
    : null;
  return (
    <div class="map-panel">
      {picking ? (
        <div class="pick-banner">
          Click a lanelet for <b>{picking.label}</b>
          {picking.multiple ? " (click again to remove; Done when finished)" : ""}
          <button type="button" onClick={() => app.set({ picking: null })}>
            {picking.multiple ? "Done" : "Cancel"}
          </button>
        </div>
      ) : null}
      <MapCanvas
        map={map?.lanelets ?? null}
        pins={pins}
        marks={marks}
        picking={!!picking}
        initialFit={fit}
        focus={focus}
        redraw={doc}
        onPick={(l) => {
          const p = app.get().picking;
          if (!p) return;
          p.onPick(l.id);
          if (!p.multiple) {
            app.set({ picking: null });
            toast(`Picked lanelet ${l.id}`);
          }
        }}
      />
      {status ? <div class="map-status">{status}</div> : null}
      {error ? (
        <div class="map-status error">
          {error}{" "}
          <button type="button" onClick={() => app.set({ mapDialogOpen: true })}>
            Load a map…
          </button>
        </div>
      ) : null}
      <div class="map-legend small">
        {doc.entities.map((e) => (
          <span key={e.id} class="legend-item">
            <span class="dot" style={{ background: entityColor(doc, e.id) }} />
            {e.title || e.id}
          </span>
        ))}
        <span class="legend-item muted">● spawn ⚑ goal ┄ watched</span>
      </div>
    </div>
  );
}
