// A pan/zoom canvas of the lanelet map in CARLA coordinates (x east, y
// south: screen axes, no flip). The edit view draws pins on it; the preview
// draws the simulation through `overlay`.

import { useEffect, useRef, useState } from "preact/hooks";
import type { Lanelet, LaneletMap, Point } from "./osm";
import { laneletsAt } from "./osm";

export interface View {
  cx: number;
  cy: number;
  /** Pixels per metre. */
  scale: number;
}

export interface Pin {
  x: number;
  y: number;
  yaw?: number;
  color: string;
  label: string;
  shape: "spawn" | "goal";
  title?: string;
}

export interface LaneletMark {
  id: number;
  color: string;
  style: "fill" | "outline";
}

export interface Palette {
  bg: string;
  road: string;
  roadEdge: string;
  crosswalk: string;
  centerline: string;
  stopLine: string;
  text: string;
  hover: string;
}

function readPalette(el: Element): Palette {
  const s = getComputedStyle(el);
  const v = (name: string, fallback: string) => s.getPropertyValue(name).trim() || fallback;
  return {
    bg: v("--map-bg", "#eef0f3"),
    road: v("--map-road", "#ffffff"),
    roadEdge: v("--map-edge", "#b8bec7"),
    crosswalk: v("--map-crosswalk", "#dfe3ea"),
    centerline: v("--map-center", "#d5dae1"),
    stopLine: v("--map-stop", "#c92a2a"),
    text: v("--text", "#222"),
    hover: v("--accent", "#5b4dd6"),
  };
}

const pathCache = new WeakMap<
  Lanelet,
  { poly: Path2D; left: Path2D; right: Path2D; center: Path2D }
>();

function polyline(points: Point[]): Path2D {
  const p = new Path2D();
  points.forEach(([x, y], i) => (i ? p.lineTo(x, y) : p.moveTo(x, y)));
  return p;
}

function pathsOf(l: Lanelet) {
  let c = pathCache.get(l);
  if (!c) {
    const poly = new Path2D();
    const ring = [...l.left, ...l.right.slice().reverse()];
    ring.forEach(([x, y], i) => (i ? poly.lineTo(x, y) : poly.moveTo(x, y)));
    poly.closePath();
    c = { poly, left: polyline(l.left), right: polyline(l.right), center: polyline(l.centerline) };
    pathCache.set(l, c);
  }
  return c;
}

export function fitView(
  bbox: [number, number, number, number],
  width: number,
  height: number,
  margin = 40,
): View {
  const [x0, y0, x1, y1] = bbox;
  const w = Math.max(1, x1 - x0);
  const h = Math.max(1, y1 - y0);
  const scale = Math.min((width - margin * 2) / w, (height - margin * 2) / h);
  return { cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, scale: Math.max(0.05, Math.min(60, scale)) };
}

export interface OverlayContext {
  ctx: CanvasRenderingContext2D;
  view: View;
  width: number;
  height: number;
  palette: Palette;
  /** World -> CSS pixel. */
  toScreen: (x: number, y: number) => [number, number];
}

export function MapCanvas(props: {
  map: LaneletMap | null;
  pins?: Pin[];
  marks?: LaneletMark[];
  /** Click picks a lanelet. */
  onPick?: (lanelet: Lanelet) => void;
  picking?: boolean;
  overlay?: (o: OverlayContext) => void;
  /** Changes to this redraw the canvas. */
  redraw?: unknown;
  /** Centre here when it changes (by identity). */
  focus?: { x: number; y: number; scale?: number } | null;
  /** Keep this point in view (follow mode). */
  follow?: { x: number; y: number } | null;
  initialFit?: [number, number, number, number] | null;
  className?: string;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const viewRef = useRef<View | null>(null);
  const [hover, setHover] = useState<{ x: number; y: number; ids: number[] } | null>(null);
  const hoverRef = useRef<number[]>([]);
  const [, setTick] = useState(0);
  const propsRef = useRef(props);
  propsRef.current = props;
  const frameReq = useRef(0);

  const draw = () => {
    cancelAnimationFrame(frameReq.current);
    frameReq.current = requestAnimationFrame(paint);
  };

  const paint = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const { map, pins, marks, overlay, follow } = propsRef.current;
    const dpr = window.devicePixelRatio || 1;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (width === 0 || height === 0) return;
    if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
    }
    if (!viewRef.current && map) {
      viewRef.current = fitView(propsRef.current.initialFit ?? map.bbox, width, height);
    }
    const view = viewRef.current ?? { cx: 0, cy: 0, scale: 1 };
    if (follow) {
      // Recentre when the followed point nears the edge.
      const sx = (follow.x - view.cx) * view.scale;
      const sy = (follow.y - view.cy) * view.scale;
      if (Math.abs(sx) > width * 0.3 || Math.abs(sy) > height * 0.3) {
        view.cx = follow.x;
        view.cy = follow.y;
      }
    }
    const palette = readPalette(canvas);
    const ctx = canvas.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = palette.bg;
    ctx.fillRect(0, 0, width, height);
    const toScreen = (x: number, y: number): [number, number] => [
      (x - view.cx) * view.scale + width / 2,
      (y - view.cy) * view.scale + height / 2,
    ];
    if (map) {
      const k = view.scale;
      ctx.setTransform(
        dpr * k,
        0,
        0,
        dpr * k,
        dpr * (width / 2 - view.cx * k),
        dpr * (height / 2 - view.cy * k),
      );
      const minX = view.cx - width / 2 / k;
      const maxX = view.cx + width / 2 / k;
      const minY = view.cy - height / 2 / k;
      const maxY = view.cy + height / 2 / k;
      const visible = Object.values(map.lanelets).filter(
        (l) => l.bbox[2] >= minX && l.bbox[0] <= maxX && l.bbox[3] >= minY && l.bbox[1] <= maxY,
      );
      for (const l of visible) {
        ctx.fillStyle = l.subtype === "crosswalk" ? palette.crosswalk : palette.road;
        if (l.subtype === "crosswalk" || l.subtype === "walkway") continue;
        ctx.fill(pathsOf(l).poly);
      }
      for (const l of visible) {
        if (l.subtype !== "crosswalk" && l.subtype !== "walkway") continue;
        ctx.fillStyle = palette.crosswalk;
        ctx.globalAlpha = 0.8;
        ctx.fill(pathsOf(l).poly);
        ctx.globalAlpha = 1;
      }
      ctx.lineWidth = 1 / k;
      ctx.strokeStyle = palette.roadEdge;
      for (const l of visible) {
        const p = pathsOf(l);
        ctx.stroke(p.left);
        ctx.stroke(p.right);
      }
      if (k > 2) {
        ctx.strokeStyle = palette.centerline;
        ctx.setLineDash([3 / k, 4 / k]);
        for (const l of visible) if (l.subtype !== "crosswalk") ctx.stroke(pathsOf(l).center);
        ctx.setLineDash([]);
      }
      ctx.strokeStyle = palette.stopLine;
      ctx.lineWidth = 2 / k;
      for (const s of map.stopLines) ctx.stroke(polyline(s.points));
      for (const m of marks ?? []) {
        const l = map.lanelets[m.id];
        if (!l) continue;
        const p = pathsOf(l);
        if (m.style === "fill") {
          ctx.globalAlpha = 0.28;
          ctx.fillStyle = m.color;
          ctx.fill(p.poly);
          ctx.globalAlpha = 1;
        }
        ctx.strokeStyle = m.color;
        ctx.lineWidth = (m.style === "fill" ? 2 : 2.5) / k;
        if (m.style === "outline") ctx.setLineDash([6 / k, 4 / k]);
        ctx.stroke(p.poly);
        ctx.setLineDash([]);
      }
      for (const id of hoverRef.current.slice(0, 1)) {
        const l = map.lanelets[id];
        if (!l) continue;
        ctx.globalAlpha = 0.25;
        ctx.fillStyle = palette.hover;
        ctx.fill(pathsOf(l).poly);
        ctx.globalAlpha = 1;
        ctx.strokeStyle = palette.hover;
        ctx.lineWidth = 2 / k;
        ctx.stroke(pathsOf(l).poly);
      }
      // Lanelet ids when zoomed in far enough to read them, skipping any
      // that would overlap one already written.
      if (k > 5) {
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.font = "11px system-ui, sans-serif";
        ctx.fillStyle = palette.text;
        ctx.globalAlpha = 0.55;
        ctx.textAlign = "center";
        const taken: [number, number, number][] = [];
        const sorted = visible.slice().sort((a, b) => b.length - a.length);
        for (const l of sorted) {
          if (l.subtype === "crosswalk" || l.subtype === "walkway") continue;
          const c = l.centerline[Math.floor(l.centerline.length / 2)];
          if (!c) continue;
          const [sx, sy] = toScreen(c[0], c[1]);
          const text = String(l.id);
          const half = ctx.measureText(text).width / 2 + 3;
          if (taken.some(([tx, ty, th]) => Math.abs(tx - sx) < th + half && Math.abs(ty - sy) < 13))
            continue;
          taken.push([sx, sy, half]);
          ctx.fillText(text, sx, sy + 4);
        }
        ctx.globalAlpha = 1;
      }
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    overlay?.({ ctx, view, width, height, palette, toScreen });
    for (const pin of pins ?? []) drawPin(ctx, pin, toScreen, palette);
  };

  // Redraw on any prop change.
  useEffect(draw);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ro = new ResizeObserver(() => draw());
    ro.observe(canvas);
    return () => ro.disconnect();
  }, []);

  // A new map: fit it.
  useEffect(() => {
    viewRef.current = null;
    draw();
  }, [props.map]);

  useEffect(() => {
    const f = props.focus;
    if (!f || !viewRef.current) return;
    viewRef.current = { cx: f.x, cy: f.y, scale: f.scale ?? Math.max(viewRef.current.scale, 3) };
    draw();
  }, [props.focus]);

  const worldAt = (ev: { clientX: number; clientY: number }): [number, number] | null => {
    const canvas = canvasRef.current;
    const view = viewRef.current;
    if (!canvas || !view) return null;
    const r = canvas.getBoundingClientRect();
    return [
      (ev.clientX - r.left - r.width / 2) / view.scale + view.cx,
      (ev.clientY - r.top - r.height / 2) / view.scale + view.cy,
    ];
  };

  const drag = useRef<{ x: number; y: number; cx: number; cy: number; moved: boolean } | null>(
    null,
  );

  return (
    <div class={`map-canvas ${props.className ?? ""}${props.picking ? " picking" : ""}`}>
      <canvas
        ref={canvasRef}
        onPointerDown={(e) => {
          const v = viewRef.current;
          if (!v) return;
          (e.target as Element).setPointerCapture(e.pointerId);
          drag.current = { x: e.clientX, y: e.clientY, cx: v.cx, cy: v.cy, moved: false };
        }}
        onPointerMove={(e) => {
          const d = drag.current;
          const v = viewRef.current;
          if (d && v) {
            const dx = e.clientX - d.x;
            const dy = e.clientY - d.y;
            if (Math.abs(dx) + Math.abs(dy) > 3) d.moved = true;
            if (d.moved) {
              v.cx = d.cx - dx / v.scale;
              v.cy = d.cy - dy / v.scale;
              draw();
            }
            return;
          }
          const w = worldAt(e);
          const map = propsRef.current.map;
          if (!w || !map) return;
          const ids = laneletsAt(map, w[0], w[1]).map((l) => l.id);
          if (ids.join() !== hoverRef.current.join()) {
            hoverRef.current = ids;
            draw();
          }
          const r = canvasRef.current!.getBoundingClientRect();
          setHover(ids.length ? { x: e.clientX - r.left, y: e.clientY - r.top, ids } : null);
        }}
        onPointerUp={(e) => {
          const d = drag.current;
          drag.current = null;
          if (d?.moved) return;
          const w = worldAt(e);
          const map = propsRef.current.map;
          if (!w || !map || !propsRef.current.onPick) return;
          const hit = laneletsAt(map, w[0], w[1])[0];
          if (hit) propsRef.current.onPick(hit);
        }}
        onPointerLeave={() => {
          hoverRef.current = [];
          setHover(null);
          draw();
        }}
        onWheel={(e) => {
          e.preventDefault();
          const v = viewRef.current;
          const w = worldAt(e);
          if (!v || !w) return;
          const factor = Math.exp(-e.deltaY * (e.deltaMode === 1 ? 0.05 : 0.0015));
          const scale = Math.max(0.05, Math.min(80, v.scale * factor));
          // Keep the point under the cursor still.
          v.cx = w[0] - (w[0] - v.cx) * (v.scale / scale);
          v.cy = w[1] - (w[1] - v.cy) * (v.scale / scale);
          v.scale = scale;
          draw();
          setTick((n) => n + 1);
        }}
      />
      {hover ? (
        <div class="map-tip" style={{ left: `${hover.x + 14}px`, top: `${hover.y + 10}px` }}>
          lanelet {hover.ids[0]}
          {hover.ids.length > 1 ? (
            <span class="muted"> (+{hover.ids.slice(1).join(", ")})</span>
          ) : null}
          {props.picking ? <span class="muted"> · click to pick</span> : null}
        </div>
      ) : null}
      <div class="map-zoom">
        <button
          type="button"
          title="Zoom in"
          onClick={() => {
            if (viewRef.current) viewRef.current.scale *= 1.5;
            draw();
          }}
        >
          +
        </button>
        <button
          type="button"
          title="Zoom out"
          onClick={() => {
            if (viewRef.current) viewRef.current.scale /= 1.5;
            draw();
          }}
        >
          −
        </button>
        <button
          type="button"
          title="Fit the map"
          onClick={() => {
            const c = canvasRef.current;
            const m = propsRef.current.map;
            if (c && m) viewRef.current = fitView(m.bbox, c.clientWidth, c.clientHeight);
            draw();
          }}
        >
          ⤢
        </button>
      </div>
    </div>
  );
}

function drawPin(
  ctx: CanvasRenderingContext2D,
  pin: Pin,
  toScreen: (x: number, y: number) => [number, number],
  palette: Palette,
) {
  const [x, y] = toScreen(pin.x, pin.y);
  ctx.save();
  ctx.lineWidth = 2;
  ctx.strokeStyle = "#fff";
  ctx.fillStyle = pin.color;
  if (pin.shape === "spawn") {
    if (pin.yaw !== undefined) {
      // Heading arrow.
      const a = (pin.yaw * Math.PI) / 180;
      ctx.beginPath();
      ctx.moveTo(x + Math.cos(a) * 20, y + Math.sin(a) * 20);
      ctx.lineTo(x + Math.cos(a + 2.6) * 9, y + Math.sin(a + 2.6) * 9);
      ctx.lineTo(x + Math.cos(a - 2.6) * 9, y + Math.sin(a - 2.6) * 9);
      ctx.closePath();
      ctx.fill();
    }
    ctx.beginPath();
    ctx.arc(x, y, 9, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  } else {
    // A flag on a pole.
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x, y - 24);
    ctx.strokeStyle = pin.color;
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x, y - 24);
    ctx.lineTo(x + 16, y - 19);
    ctx.lineTo(x, y - 14);
    ctx.closePath();
    ctx.fill();
    ctx.beginPath();
    ctx.arc(x, y, 3, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.font = "bold 11px system-ui, sans-serif";
  ctx.textAlign = "left";
  ctx.lineWidth = 3;
  ctx.strokeStyle = palette.bg;
  const lx = x + (pin.shape === "spawn" ? 12 : 18);
  const ly = y + (pin.shape === "spawn" ? 4 : -16);
  ctx.strokeText(pin.label, lx, ly);
  ctx.fillStyle = palette.text;
  ctx.fillText(pin.label, lx, ly);
  ctx.restore();
}
