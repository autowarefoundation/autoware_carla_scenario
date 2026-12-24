import { afterEach, describe, expect, it, vi } from "vitest";
import {
  agentStore,
  answer,
  bridgeUrl,
  connect,
  disconnect,
  launchCommand,
  localCommand,
  newPairing,
} from "../src/agent/bridge";
import { changedPaths, diffDocuments, hunks, lineDiff, summarise } from "../src/agent/changes";
import {
  describeLanelet,
  findLanelets,
  nearestOnLine,
  previewAnswer,
  TOOLS,
} from "../src/agent/tools";
import type { LoadedMap } from "../src/map/maps";
import type { Lanelet, LaneletMap } from "../src/map/osm";
import { template } from "../src/model/doc";
import { app } from "../src/state/app";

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

describe("the scenario an agent reads", () => {
  afterEach(() => app.set({ doc: null, map: null }));

  it.each([
    [null, false],
    ["<OpenDRIVE/>", true],
  ])("says whether the map has its OpenDRIVE (%s)", async (xodr, opendrive) => {
    const loaded = { name: "city.osm", lanelets: map, xodr } as unknown as LoadedMap;
    app.set({ doc: template("starter"), map: loaded });
    expect(await TOOLS.get_scenario({})).toMatchObject({
      map: { name: "city.osm", lanelets: 3, opendrive },
    });
  });
});

describe("what an agent's edit changed", () => {
  const before = template("starter");
  const after = structuredClone(before);
  after.description = "NPC1 cuts in 5 m ahead.";
  const cutIn = after.actions.find((a) => a.type === "lane_change") ?? after.actions[0];
  cutIn.params = { ...cutIn.params, extra: 1 };
  after.entities = after.entities.filter((e) => e.id !== after.entities[1].id);

  it("names the scenario's fields, the changed action and the removed entity", () => {
    const changes = diffDocuments(before, after);
    expect(changes.find((c) => c.kind === "scenario")?.fields).toEqual(["description"]);
    expect(changes.find((c) => c.id === cutIn.id)).toMatchObject({
      what: "changed",
      fields: ["params.extra"],
    });
    expect(changes.find((c) => c.kind === "entity")?.what).toBe("removed");
    expect(summarise(changes)).toContain("Scenario (description)");
  });

  it("finds no change in the same document", () => {
    expect(diffDocuments(before, structuredClone(before))).toEqual([]);
    expect(summarise([])).toBe("nothing changed");
  });

  it("diffs lines, and keeps only the context around a change", () => {
    const d = lineDiff(
      ["a", "b", "c", "d", "e", "f", "g", "h", "i"],
      ["a", "b", "c", "d", "X", "f", "g", "h", "i"],
    );
    expect(d.filter((l) => l.op !== " ")).toEqual([
      { op: "-", text: "e" },
      { op: "+", text: "X" },
    ]);
    const h = hunks(d, 1);
    expect(h[0]).toBeNull();
    expect(h.filter((l) => l !== null).map((l) => `${l?.op}${l?.text}`)).toEqual([
      " d",
      "-e",
      "+X",
      " f",
    ]);
    expect(h[h.length - 1]).toBeNull();
  });

  it("goes down only to the depth asked", () => {
    expect(
      changedPaths({ a: { b: { c: { d: 1 } } } }, { a: { b: { c: { d: 2 } } } }, "", 2),
    ).toEqual(["a.b"]);
  });
});

describe("the link to the bridge", () => {
  class FakeSocket {
    static OPEN = 1;
    static made: FakeSocket[] = [];
    readyState = 0;
    onopen: (() => void) | null = null;
    onmessage: ((e: { data: string }) => void) | null = null;
    onclose: ((e: { code: number; reason: string }) => void) | null = null;
    constructor(readonly url: string) {
      FakeSocket.made.push(this);
    }
    send(): void {}
    close(): void {}
    /** The bridge closes the connection. */
    closedBy(code: number, reason = ""): void {
      this.readyState = 3;
      this.onclose?.({ code, reason });
    }
  }

  const stored = new Map<string, string>();

  function setUp(): void {
    vi.useFakeTimers();
    FakeSocket.made = [];
    stored.clear();
    vi.stubGlobal("WebSocket", FakeSocket);
    vi.stubGlobal("sessionStorage", {
      getItem: (k: string) => stored.get(k) ?? null,
      setItem: (k: string, v: string) => stored.set(k, v),
      removeItem: (k: string) => stored.delete(k),
    });
  }

  afterEach(() => {
    disconnect();
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  const pairing = { agent: "claude" as const, port: 41234, token: "abcdefghijklmnopqrstuvwx" };

  it("tries again when the bridge goes away", () => {
    setUp();
    connect(pairing);
    expect(FakeSocket.made).toHaveLength(1);
    FakeSocket.made[0].closedBy(1006);
    expect(agentStore.get().status).toBe("waiting");
    vi.advanceTimersByTime(2000);
    expect(FakeSocket.made).toHaveLength(2);
  });

  it("lets another tab keep the link once that tab has taken it over (4409)", () => {
    setUp();
    connect(pairing);
    expect(stored.size).toBe(1);
    FakeSocket.made[0].closedBy(4409, "replaced by another page");
    expect(app.get().toast).toMatchObject({ level: "info" });
    expect(app.get().toast?.text).toContain("another tab");
    vi.advanceTimersByTime(10000);
    // No reconnection, which would replace the other tab in turn.
    expect(FakeSocket.made).toHaveLength(1);
    expect(agentStore.get()).toMatchObject({ pairing: null, status: "off", busy: null });
    // Forgotten, so a reload does not take the link back either.
    expect(stored.size).toBe(0);
  });
});

describe("previewAnswer", () => {
  const outcome = {
    passed: null,
    message: "the run ended with status 1 and no result",
    elapsed: null,
    conditions: {},
    statuses: [],
    recording: null,
    trajectory: null,
    log: `${"line\n".repeat(100)}Could not find 'map/mine'`,
  };

  it("gives the end of the log of a run that could not run", () => {
    const log = previewAnswer(outcome).log ?? "";
    expect(log).toContain("Could not find 'map/mine'");
    expect(log.split("\n")).toHaveLength(40);
  });

  it("gives no log of a run with a verdict", () => {
    expect(previewAnswer({ ...outcome, passed: false })).not.toHaveProperty("log");
  });
});
