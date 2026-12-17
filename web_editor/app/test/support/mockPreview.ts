// A stand-in for the wasm `Preview` with the same interface, for tests: the
// ego and every vehicle follow their spawn lanelet's centreline at their
// initial speed; elapsed_time / timeout conditions are evaluated.

import type { ConditionNode } from "../../src/model/doc";
import type { Frame, PreviewEngine, PreviewInput } from "../../src/preview/types";

export class MockPreview implements PreviewEngine {
  private input: PreviewInput | null = null;
  private tick = 0;

  constructor(xodr: string) {
    if (!xodr.includes("<OpenDRIVE")) throw new Error("not an OpenDRIVE map");
  }

  map_geometry(): string {
    return JSON.stringify({ roads: [] });
  }

  load(inputJson: string): void {
    const input = JSON.parse(inputJson) as PreviewInput;
    for (const e of input.document.entities) {
      if (!input.lanelets[String(e.spawn.lanelet_id)])
        throw new Error(`${e.id}: no lanelet ${e.spawn.lanelet_id}`);
    }
    this.input = input;
    this.tick = 0;
  }

  reset(): void {
    this.tick = 0;
  }

  step(n: number): string {
    if (!this.input) throw new Error("load() first");
    const dt = this.input.dt ?? 0.05;
    let frame = this.frame(dt);
    for (let i = 0; i < n && !frame.verdict; i++) {
      this.tick++;
      frame = this.frame(dt);
    }
    return JSON.stringify(frame);
  }

  private frame(dt: number): Frame {
    const input = this.input!;
    const t = this.tick * dt;
    const conditions: Record<string, boolean> = {};
    const evaluate = (c: ConditionNode): boolean => {
      const kids = (c.children ?? []).map(evaluate);
      let v = false;
      if (c.type === "all") v = kids.every(Boolean);
      else if (c.type === "any") v = kids.some(Boolean);
      else if (c.type === "not") v = !kids[0];
      else if (c.type === "elapsed_time") v = t >= Number(c.params.duration_seconds ?? 0);
      else if (c.type === "timeout") v = t >= Number(c.params.timeout_seconds ?? Infinity);
      conditions[c.id] = v;
      return v;
    };
    const pass = input.document.assertions.pass.map(evaluate);
    const fail = input.document.assertions.fail.map(evaluate);
    const timeout = Number(input.document.timeout_seconds ?? 30);
    let verdict: Frame["verdict"] = null;
    if (fail.some(Boolean))
      verdict = {
        result: "fail",
        reason: input.document.assertions.fail[fail.indexOf(true)].id,
        t,
      };
    else if (pass.length && pass.every(Boolean)) verdict = { result: "pass", reason: "pass", t };
    else if (t >= timeout) verdict = { result: "fail", reason: "timeout", t };
    const actors = input.document.entities.map((e) => {
      const l = input.lanelets[String(e.spawn.lanelet_id)];
      const speed = Number(e.initial_speed_kmh ?? 0) / 3.6;
      const idx = Math.min(l.centerline.length - 1, Math.floor(speed * t));
      const [x, y] = l.centerline[idx];
      const [nx, ny] = l.centerline[Math.min(l.centerline.length - 1, idx + 1)];
      return {
        id: e.id,
        kind: e.kind,
        x,
        y,
        z: 0,
        yaw: (Math.atan2(ny - y, nx - x) * 180) / Math.PI,
        speed,
        length: 4.5,
        width: 1.9,
        spawned: true,
      };
    });
    const actions = Object.fromEntries(
      input.document.actions.map((a) => [a.id, "waiting" as const]),
    );
    return {
      t,
      tick: this.tick,
      actors,
      lights: [],
      actions,
      conditions,
      verdict,
      ego_plan: [],
      stl: { speed_limit: 0.5 },
      unsupported: [],
      warnings: [],
    };
  }
}
