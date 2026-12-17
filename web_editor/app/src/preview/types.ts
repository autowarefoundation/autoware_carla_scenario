// The WASM preview's contract (web_editor/DESIGN.md, "WASM API").

import type { LaneletMap } from "../map/osm";
import type { ScenarioDocument } from "../model/doc";

/** `acs_preview.Preview`, as wasm-bindgen exports it. */
export interface PreviewEngine {
  map_geometry(): string;
  load(inputJson: string): void;
  step(n: number): string;
  reset(): void;
  free?(): void;
}

export interface PreviewLanelet {
  centerline: [number, number][];
  left: [number, number][];
  right: [number, number][];
  successors: number[];
  left_lanelet: number | null;
  right_lanelet: number | null;
  speed_limit_mps: number | null;
  subtype: string;
  turn_direction: "left" | "right" | "straight" | null;
}

export interface PreviewInput {
  document: ScenarioDocument;
  lanelets: Record<string, PreviewLanelet>;
  dt?: number;
  seed?: number;
}

export interface FrameActor {
  id: string;
  kind: string;
  x: number;
  y: number;
  z: number;
  yaw: number;
  speed: number;
  length: number;
  width: number;
  spawned: boolean;
}

export interface FrameLight {
  id: number;
  x: number;
  y: number;
  state: "Red" | "Yellow" | "Green" | "Off" | string;
}

export type ActionState = "waiting" | "running" | "done" | "skipped";

export interface Verdict {
  result: "pass" | "fail";
  reason: string;
  t: number;
}

export interface Frame {
  t: number;
  tick: number;
  actors: FrameActor[];
  lights: FrameLight[];
  actions: Record<string, ActionState>;
  conditions: Record<string, boolean>;
  verdict: Verdict | null;
  ego_plan: [number, number][];
  stl: Record<string, number>;
  unsupported: string[];
  warnings: string[];
}

export const DEFAULT_DT = 0.05;

/** The lanelets as PreviewInput takes them: every lanelet of the map. */
export function previewLanelets(map: LaneletMap): Record<string, PreviewLanelet> {
  const out: Record<string, PreviewLanelet> = {};
  for (const l of Object.values(map.lanelets)) {
    out[String(l.id)] = {
      centerline: l.centerline,
      left: l.left,
      right: l.right,
      successors: l.successors,
      left_lanelet: l.left_lanelet,
      right_lanelet: l.right_lanelet,
      speed_limit_mps: l.speed_limit_mps,
      subtype: l.subtype,
      turn_direction: l.turn_direction,
    };
  }
  return out;
}

export function buildPreviewInput(
  document: ScenarioDocument,
  map: LaneletMap,
  options: { dt?: number; seed?: number } = {},
): PreviewInput {
  return {
    document,
    lanelets: previewLanelets(map),
    dt: options.dt ?? DEFAULT_DT,
    seed: options.seed ?? 0,
  };
}

export function emptyFrame(): Frame {
  return {
    t: 0,
    tick: 0,
    actors: [],
    lights: [],
    actions: {},
    conditions: {},
    verdict: null,
    ego_plan: [],
    stl: {},
    unsupported: [],
    warnings: [],
  };
}

/** A frame from the engine, with every key present. */
export function normaliseFrame(json: string): Frame {
  const f = JSON.parse(json) as Partial<Frame>;
  return { ...emptyFrame(), ...f } as Frame;
}
