// A Lanelet2 .osm reader: lanelets in CARLA coordinates, the shape
// PreviewInput.lanelets takes (web_editor/DESIGN.md). Pure: no DOM, so it
// runs in a Web Worker and under vitest.

import { mgrsLocal, type Offset, toCarla } from "./coords";

export type Point = [number, number];

export interface Lanelet {
  id: number;
  centerline: Point[];
  left: Point[];
  right: Point[];
  successors: number[];
  left_lanelet: number | null;
  right_lanelet: number | null;
  speed_limit_mps: number | null;
  subtype: string;
  turn_direction: "left" | "right" | "straight" | null;
  /** Centerline length, m. */
  length: number;
  /** [minX, minY, maxX, maxY] */
  bbox: [number, number, number, number];
  /** Regulatory elements the lanelet refers to. */
  regulatory: number[];
}

export interface StopLine {
  id: number;
  points: Point[];
}

export interface TrafficLightGroup {
  /** Regulatory element id. */
  id: number;
  stopLines: Point[][];
  lights: Point[][];
}

export interface LaneletMap {
  lanelets: Record<number, Lanelet>;
  stopLines: StopLine[];
  trafficLights: TrafficLightGroup[];
  bbox: [number, number, number, number];
  offset: Offset;
}

interface RawNode {
  x: number;
  y: number;
}

interface RawWay {
  nodes: number[];
  tags: Record<string, string>;
}

interface RawRelation {
  members: { type: string; role: string; ref: number }[];
  tags: Record<string, string>;
}

const ENTITY: Record<string, string> = {
  amp: "&",
  lt: "<",
  gt: ">",
  quot: '"',
  apos: "'",
};

function unescapeXml(text: string): string {
  if (!text.includes("&")) return text;
  return text.replace(/&(#x?[0-9a-fA-F]+|\w+);/g, (whole, body: string) => {
    if (body.startsWith("#x")) return String.fromCodePoint(Number.parseInt(body.slice(2), 16));
    if (body.startsWith("#")) return String.fromCodePoint(Number.parseInt(body.slice(1), 10));
    return ENTITY[body] ?? whole;
  });
}

function attrs(text: string): Record<string, string> {
  const out: Record<string, string> = {};
  const re = /([\w:.-]+)\s*=\s*(?:"([^"]*)"|'([^']*)')/g;
  let m: RegExpExecArray | null = re.exec(text);
  while (m) {
    out[m[1]] = unescapeXml(m[2] ?? m[3] ?? "");
    m = re.exec(text);
  }
  return out;
}

/** Read the primitives of an .osm text. Nodes are placed with their
 * local_x/local_y tags, or UTM(lat, lon) mod 100 km without them. */
export function readOsm(text: string): {
  nodes: Map<number, RawNode>;
  ways: Map<number, RawWay>;
  relations: Map<number, RawRelation>;
} {
  const nodes = new Map<number, RawNode>();
  const ways = new Map<number, RawWay>();
  const relations = new Map<number, RawRelation>();
  const re = /<(\/?)(node|way|relation|nd|member|tag)\b([^>]*?)(\/?)>/g;
  let current: "node" | "way" | "relation" | null = null;
  let id = 0;
  let nodeAttrs: Record<string, string> = {};
  let tags: Record<string, string> = {};
  let wayNodes: number[] = [];
  let members: RawRelation["members"] = [];

  const finish = () => {
    if (current === "node") {
      const lx = tags.local_x;
      const ly = tags.local_y;
      if (lx !== undefined && ly !== undefined) {
        nodes.set(id, { x: Number(lx), y: Number(ly) });
      } else {
        const [x, y] = mgrsLocal(Number(nodeAttrs.lat), Number(nodeAttrs.lon));
        nodes.set(id, { x, y });
      }
    } else if (current === "way") {
      ways.set(id, { nodes: wayNodes, tags });
    } else if (current === "relation") {
      relations.set(id, { members, tags });
    }
    current = null;
  };

  let m: RegExpExecArray | null = re.exec(text);
  while (m) {
    const [, closing, name, body, selfClosing] = m;
    if (closing) {
      if (name === current) finish();
    } else if (name === "node" || name === "way" || name === "relation") {
      if (current) finish();
      const a = attrs(body);
      current = name;
      id = Number(a.id);
      nodeAttrs = a;
      tags = {};
      wayNodes = [];
      members = [];
      if (selfClosing) finish();
    } else if (name === "tag" && current) {
      const a = attrs(body);
      if (a.k !== undefined) tags[a.k] = a.v ?? "";
    } else if (name === "nd" && current === "way") {
      wayNodes.push(Number(attrs(body).ref));
    } else if (name === "member" && current === "relation") {
      const a = attrs(body);
      members.push({ type: a.type, role: a.role, ref: Number(a.ref) });
    }
    m = re.exec(text);
  }
  if (current) finish();
  return { nodes, ways, relations };
}

function dist(a: Point, b: Point): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1]);
}

export function polylineLength(points: Point[]): number {
  let total = 0;
  for (let i = 1; i < points.length; i++) total += dist(points[i - 1], points[i]);
  return total;
}

/** The point at `fraction` (0..1) of the polyline's length. */
function atFraction(points: Point[], cumulative: number[], fraction: number): Point {
  const total = cumulative[cumulative.length - 1];
  const target = fraction * total;
  let i = 1;
  while (i < cumulative.length - 1 && cumulative[i] < target) i++;
  const span = cumulative[i] - cumulative[i - 1];
  const r = span > 0 ? (target - cumulative[i - 1]) / span : 0;
  const a = points[i - 1];
  const b = points[i] ?? a;
  return [a[0] + (b[0] - a[0]) * r, a[1] + (b[1] - a[1]) * r];
}

function cumulativeOf(points: Point[]): number[] {
  const out = [0];
  for (let i = 1; i < points.length; i++) out.push(out[i - 1] + dist(points[i - 1], points[i]));
  return out;
}

/** The centerline: both bounds resampled at the same fractions of their
 * lengths (about one sample per metre), averaged. Its first point is the
 * midpoint of the bounds' first points, as Lanelet2's. */
export function centerlineOf(left: Point[], right: Point[]): Point[] {
  if (left.length === 0 || right.length === 0) return [];
  const cl = cumulativeOf(left);
  const cr = cumulativeOf(right);
  const len = Math.max(cl[cl.length - 1], cr[cr.length - 1]);
  const count = Math.max(2, Math.min(2000, Math.ceil(len) + 1));
  const out: Point[] = [];
  for (let i = 0; i < count; i++) {
    const f = i / (count - 1);
    const a = atFraction(left, cl, f);
    const b = atFraction(right, cr, f);
    out.push([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]);
  }
  return out;
}

function bboxOf(points: Point[]): [number, number, number, number] {
  let x0 = Infinity;
  let y0 = Infinity;
  let x1 = -Infinity;
  let y1 = -Infinity;
  for (const [x, y] of points) {
    if (x < x0) x0 = x;
    if (y < y0) y0 = y;
    if (x > x1) x1 = x;
    if (y > y1) y1 = y;
  }
  return [x0, y0, x1, y1];
}

function speedLimit(value: string | undefined): number | null {
  if (value === undefined) return null;
  const n = Number.parseFloat(value);
  if (!Number.isFinite(n)) return null;
  // Lanelet2's speed_limit is km/h unless it says otherwise.
  if (/mph/i.test(value)) return n * 0.44704;
  if (/m\/s|mps/i.test(value)) return n;
  return n / 3.6;
}

/** Build the lanelet map of an .osm text, in CARLA coordinates. */
export function parseLaneletMap(text: string, offset: Offset): LaneletMap {
  const { nodes, ways, relations } = readOsm(text);
  const place = (nodeId: number): Point | null => {
    const node = nodes.get(nodeId);
    return node ? toCarla(offset, node.x, node.y) : null;
  };
  const wayPoints = (wayNodes: number[]): Point[] =>
    wayNodes.map(place).filter((p): p is Point => p !== null);

  interface Building {
    id: number;
    leftWay: number;
    rightWay: number;
    leftNodes: number[];
    rightNodes: number[];
    tags: Record<string, string>;
    regulatory: number[];
  }
  const building: Building[] = [];
  for (const [id, rel] of relations) {
    if (rel.tags.type !== "lanelet") continue;
    const leftRef = rel.members.find((m) => m.role === "left" && m.type === "way")?.ref;
    const rightRef = rel.members.find((m) => m.role === "right" && m.type === "way")?.ref;
    if (leftRef === undefined || rightRef === undefined) continue;
    const lw = ways.get(leftRef);
    const rw = ways.get(rightRef);
    if (!lw || !rw || lw.nodes.length < 2 || rw.nodes.length < 2) continue;
    const leftNodes = lw.nodes.slice();
    let rightNodes = rw.nodes.slice();
    // Bounds pointing in opposite directions: Lanelet2 reads the right one
    // reversed, so do the same.
    const lp = wayPoints([leftNodes[0], leftNodes[leftNodes.length - 1]]);
    const rp = wayPoints([rightNodes[0], rightNodes[rightNodes.length - 1]]);
    if (lp.length === 2 && rp.length === 2) {
      const same = dist(lp[0], rp[0]) + dist(lp[1], rp[1]);
      const crossed = dist(lp[0], rp[1]) + dist(lp[1], rp[0]);
      if (crossed < same) rightNodes = rightNodes.slice().reverse();
    }
    const regulatory = rel.members
      .filter((m) => m.role === "regulatory_element" && m.type === "relation")
      .map((m) => m.ref);
    building.push({
      id,
      leftWay: leftRef,
      rightWay: rightRef,
      leftNodes,
      rightNodes,
      tags: rel.tags,
      regulatory,
    });
  }

  // Successors: the next lanelet starts where this one ends (both bounds).
  const startKey = new Map<string, number[]>();
  const nodeKey = (nodeId: number): string => {
    const node = nodes.get(nodeId);
    return node ? `${node.x.toFixed(2)},${node.y.toFixed(2)}` : `#${nodeId}`;
  };
  for (const b of building) {
    const key = `${nodeKey(b.leftNodes[0])}|${nodeKey(b.rightNodes[0])}`;
    const list = startKey.get(key);
    if (list) list.push(b.id);
    else startKey.set(key, [b.id]);
  }
  // Neighbours: a lanelet's left bound is the right bound of its left
  // neighbour, in the same direction.
  const byRightWay = new Map<number, Building[]>();
  const byLeftWay = new Map<number, Building[]>();
  for (const b of building) {
    byRightWay.set(b.rightWay, [...(byRightWay.get(b.rightWay) ?? []), b]);
    byLeftWay.set(b.leftWay, [...(byLeftWay.get(b.leftWay) ?? []), b]);
  }

  const lanelets: Record<number, Lanelet> = {};
  const all: Point[] = [];
  for (const b of building) {
    const left = wayPoints(b.leftNodes);
    const right = wayPoints(b.rightNodes);
    const centerline = centerlineOf(left, right);
    const endKey = `${nodeKey(b.leftNodes[b.leftNodes.length - 1])}|${nodeKey(
      b.rightNodes[b.rightNodes.length - 1],
    )}`;
    const successors = (startKey.get(endKey) ?? []).filter((id) => id !== b.id);
    const leftNeighbour = (byRightWay.get(b.leftWay) ?? []).find(
      (o) => o.id !== b.id && o.rightNodes[0] === b.leftNodes[0],
    );
    const rightNeighbour = (byLeftWay.get(b.rightWay) ?? []).find(
      (o) => o.id !== b.id && o.leftNodes[0] === b.rightNodes[0],
    );
    const turn = b.tags.turn_direction;
    const box = bboxOf([...left, ...right]);
    all.push([box[0], box[1]], [box[2], box[3]]);
    lanelets[b.id] = {
      id: b.id,
      centerline,
      left,
      right,
      successors,
      left_lanelet: leftNeighbour?.id ?? null,
      right_lanelet: rightNeighbour?.id ?? null,
      speed_limit_mps: speedLimit(b.tags.speed_limit),
      subtype: b.tags.subtype ?? "road",
      turn_direction: turn === "left" || turn === "right" || turn === "straight" ? turn : null,
      length: polylineLength(centerline),
      bbox: box,
      regulatory: b.regulatory,
    };
  }

  const stopLines: StopLine[] = [];
  for (const [id, way] of ways) {
    if (way.tags.type === "stop_line") stopLines.push({ id, points: wayPoints(way.nodes) });
  }
  const trafficLights: TrafficLightGroup[] = [];
  for (const [id, rel] of relations) {
    if (rel.tags.type !== "regulatory_element" || rel.tags.subtype !== "traffic_light") continue;
    const group: TrafficLightGroup = { id, stopLines: [], lights: [] };
    for (const m of rel.members) {
      const way = m.type === "way" ? ways.get(m.ref) : undefined;
      if (!way) continue;
      if (m.role === "ref_line") group.stopLines.push(wayPoints(way.nodes));
      else if (m.role === "refers") group.lights.push(wayPoints(way.nodes));
    }
    trafficLights.push(group);
  }

  return {
    lanelets,
    stopLines,
    trafficLights,
    bbox: all.length ? bboxOf(all) : [-100, -100, 100, 100],
    offset,
  };
}

/** The pose at arc length `s` along a lanelet's centerline, laterally offset
 * by `t` (positive to the left, as the framework's). yaw is CARLA degrees. */
export function poseAt(
  lanelet: Lanelet,
  s: number,
  t = 0,
): { x: number; y: number; yaw: number } | null {
  const pts = lanelet.centerline;
  if (pts.length < 2) return null;
  const cum = cumulativeOf(pts);
  const total = cum[cum.length - 1];
  const target = Math.max(0, Math.min(total, s));
  let i = 1;
  while (i < cum.length - 1 && cum[i] < target) i++;
  const a = pts[i - 1];
  const b = pts[i];
  const span = cum[i] - cum[i - 1];
  const r = span > 0 ? (target - cum[i - 1]) / span : 0;
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const len = Math.hypot(dx, dy) || 1;
  // CARLA is left-handed (y south): "left" of the direction (dx, dy) is
  // (dy, -dx).
  const lx = dy / len;
  const ly = -dx / len;
  return {
    x: a[0] + dx * r + lx * t,
    y: a[1] + dy * r + ly * t,
    yaw: (Math.atan2(dy, dx) * 180) / Math.PI,
  };
}

/** The lanelet under a point (CARLA coordinates), smallest first. */
export function laneletsAt(map: LaneletMap, x: number, y: number): Lanelet[] {
  const hits: Lanelet[] = [];
  for (const l of Object.values(map.lanelets)) {
    const [x0, y0, x1, y1] = l.bbox;
    if (x < x0 || x > x1 || y < y0 || y > y1) continue;
    const poly = [...l.left, ...l.right.slice().reverse()];
    if (pointInPolygon(poly, x, y)) hits.push(l);
  }
  hits.sort((a, b) => area(a) - area(b));
  return hits;
}

function area(l: Lanelet): number {
  return (l.bbox[2] - l.bbox[0]) * (l.bbox[3] - l.bbox[1]);
}

export function pointInPolygon(poly: Point[], x: number, y: number): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i];
    const [xj, yj] = poly[j];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}
