import { describe, expect, it } from "vitest";
import { answer, bridgeUrl, launchCommand, localCommand, newPairing } from "../src/agent/bridge";
import { describeLanelet, findLanelets, nearestOnLine } from "../src/agent/tools";
import type { Lanelet, LaneletMap } from "../src/map/osm";

const bytes = (fill: number) => (a: Uint8Array) => a.fill(fill);

describe("pairing with the agent's bridge", () => {
  it("makes a token the bridge accepts and a port in its range", () => {
    const p = newPairing("claude", bytes(0xab) as never);
    expect(p.token).toMatch(/^[A-Za-z0-9_-]{16,128}$/);
    expect(p.port).toBeGreaterThanOrEqual(20000);
    expect(p.port).toBeLessThan(60000);
    expect(bridgeUrl(p)).toBe(`ws://127.0.0.1:${p.port}/#${p.token}`);
  });

  it("differs every time", () => {
    expect(newPairing("codex").token).not.toBe(newPairing("codex").token);
  });

  it("gives the command that starts the agent with the site's framework", () => {
    const p = { agent: "codex" as const, port: 41234, token: "abcdefghijklmnopqrstuvwx" };
    expect(launchCommand(p, "33.1.0")).toBe(
      "uvx --from 'autoware-carla-scenario[agent]==33.1.0' scenario-agent codex --editor 'ws://127.0.0.1:41234/#abcdefghijklmnopqrstuvwx'",
    );
    expect(launchCommand(p, null)).toContain("--from 'autoware-carla-scenario[agent]' ");
    expect(localCommand(p)).toBe(
      "uv run scenario-agent codex --editor 'ws://127.0.0.1:41234/#abcdefghijklmnopqrstuvwx'",
    );
  });
});

describe("a call from the bridge", () => {
  it("returns the tool's result, or its error, under the call's id", async () => {
    const tools = {
      ok: async (args: Record<string, unknown>) => ({ echo: args.x }),
      bad: async () => {
        throw new Error("no map");
      },
    };
    expect(await answer({ id: 1, tool: "ok", args: { x: 2 } }, tools)).toEqual({
      id: 1,
      result: { echo: 2 },
    });
    expect(await answer({ id: 2, tool: "bad", args: {} }, tools)).toEqual({
      id: 2,
      error: "no map",
    });
    expect(await answer({ id: 3, tool: "nope" }, tools)).toEqual({
      id: 3,
      error: "unknown tool nope",
    });
  });
});

function lanelet(id: number, y: number, successors: number[] = []): Lanelet {
  return {
    id,
    centerline: [
      [0, y],
      [10, y],
    ],
    left: [
      [0, y + 1.5],
      [10, y + 1.5],
    ],
    right: [
      [0, y - 1.5],
      [10, y - 1.5],
    ],
    successors,
    left_lanelet: null,
    right_lanelet: null,
    speed_limit_mps: 8.3,
    subtype: "road",
    turn_direction: null,
    length: 10,
    bbox: [0, y - 1.5, 10, y + 1.5],
    regulatory: [],
  };
}

const map: LaneletMap = {
  lanelets: { 1: lanelet(1, 0, [2]), 2: lanelet(2, 3.5), 3: lanelet(3, 20) },
  stopLines: [],
  trafficLights: [],
  bbox: [0, -1.5, 10, 21.5],
  offset: { x: 0, y: 0 } as never,
};

describe("the map tools", () => {
  it("measure along a centerline", () => {
    expect(nearestOnLine(map.lanelets[1].centerline, 4, 2)).toEqual({ d: 2, s: 4 });
  });

  it("find the lanelets at a point, then nearby ones, nearest first", () => {
    expect(findLanelets(map, 4, 0.5, 0).map((h) => h.id)).toEqual([1]);
    const near = findLanelets(map, 4, 0.5, 5);
    expect(near.map((h) => h.id)).toEqual([1, 2]);
    expect(near[0]).toEqual({ id: 1, distance_m: 0, s_m: 4, length_m: 10 });
    expect(near[1].distance_m).toBe(3);
  });

  it("describe a lanelet with its neighbours and ends", () => {
    expect(describeLanelet(map.lanelets[1], [])).toMatchObject({
      id: 1,
      length_m: 10,
      successors: [2],
      predecessors: [],
      start: [0, 0],
      end: [10, 0],
    });
  });
});
