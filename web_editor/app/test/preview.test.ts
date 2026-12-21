import { describe, expect, it } from "vitest";
import viewerPackage from "../node_modules/@rerun-io/web-viewer/package.json" with { type: "json" };
import { pyodideLocation } from "../src/preview/bundle";
import { wheelsUrl } from "../src/preview/client";
import { rerunViewerBaseUrl, rerunViewerCdn } from "../src/preview/rerunViewer";
import { conditionId, outcomeOf, type PreviewResult } from "../src/preview/types";
import {
  loopPlayback,
  playFromStart,
  seekWhenLoaded,
  setShownViewer,
  shownTime,
} from "../src/preview/viewerTime";

// The shape of a run's PreviewResult (autoware_carla_scenario.authoring.preview),
// trimmed from the starter scenario's run in Pyodide.
const run: PreviewResult = {
  run_dir: "/preview/run/run",
  recording: "/preview/run/run/DeclarativeScenario.rrd",
  trajectory: "/preview/run/run/DeclarativeScenario.trajectory.jsonl",
  exit_status: 1,
  files: ["DeclarativeScenario.rrd", "DeclarativeScenario_result.json"],
  result: {
    passed: false,
    message: "Ego vehicle collided with 'vehicle.mini.cooper' at 15.65s",
    elapsed_seconds: 15.650000000000096,
    condition_statuses: [
      {
        label: "pass[0](sticky:p_e7301403)",
        satisfied: false,
        message: "not yet satisfied",
        role: "pass",
      },
      {
        label: "fail[0](collision:p_25f71907)",
        satisfied: true,
        message: "Ego vehicle collided with 'vehicle.mini.cooper' at 15.65s",
        role: "fail",
      },
      { label: "fail[2](document_timeout)", satisfied: false, message: "", role: "fail" },
    ],
  },
};

describe("a preview run's outcome", () => {
  it("reads the node id out of a status label", () => {
    expect(conditionId("pass[0](sticky:p_e7301403)")).toBe("p_e7301403");
    expect(conditionId("fail[2](document_timeout)")).toBeNull();
    expect(conditionId("ego_existence")).toBeNull();
  });

  it("carries the verdict, the conditions by node and the recording", () => {
    const rrd = new Uint8Array([1, 2, 3]);
    const o = outcomeOf(run, rrd, "log");
    expect(o.passed).toBe(false);
    expect(o.elapsed).toBeCloseTo(15.65);
    expect(o.message).toContain("collided");
    expect(o.conditions).toEqual({ p_e7301403: false, p_25f71907: true });
    expect(o.statuses).toHaveLength(3);
    expect(o.recording).toBe(rrd);
    expect(o.log).toBe("log");
  });

  it("has no verdict when the run wrote no result", () => {
    const o = outcomeOf({ ...run, result: null, recording: null }, null);
    expect(o.passed).toBeNull();
    expect(o.message).toContain("status 1");
    expect(o.conditions).toEqual({});
  });
});

describe("the bundle's URL", () => {
  it("is wheels/ beside the page, under a versioned sub-path too", () => {
    expect(wheelsUrl("https://example.org/acs/dev/editor/index.html")).toBe(
      "https://example.org/acs/dev/editor/wheels/",
    );
    expect(wheelsUrl("https://example.org/acs/dev/editor/")).toBe(
      "https://example.org/acs/dev/editor/wheels/",
    );
  });
});

describe("a recording converted again", () => {
  it("knows the run's log, to convert it with the lights' labels shown", () => {
    const o = outcomeOf(run, new Uint8Array([1]));
    expect(o.trajectory).toBe("/preview/run/run/DeclarativeScenario.trajectory.jsonl");
    expect(o.viewTime).toBeUndefined();
  });

  it("opens at the time the viewer was at, paused", async () => {
    const calls: string[] = [];
    let id: string | null = null;
    const viewer = {
      get_active_recording_id: () => id,
      get_current_time: () => 0,
      set_current_time: (_r: string, timeline: string, t: number) =>
        calls.push(`time ${timeline} ${t}`),
      set_playing: (_r: string, v: boolean) => calls.push(`playing ${v}`),
      get_time_range: () => ({ min: 0, max: 9 }),
      get_playing: () => false,
    };
    seekWhenLoaded(viewer, 7.5, 2000);
    expect(calls).toEqual([]); // no recording yet
    id = "rec";
    await new Promise((r) => setTimeout(r, 250));
    expect(calls).toEqual(["time sim_time 7.5", "playing false"]);
  });

  it("plays a new run from its start, once its time range is known", async () => {
    const calls: string[] = [];
    let range: { min: number; max: number } | null = null;
    const viewer = {
      get_active_recording_id: () => "rec",
      get_current_time: () => 5.65,
      set_current_time: (_r: string, timeline: string, t: number) =>
        calls.push(`time ${timeline} ${t}`),
      set_playing: (_r: string, v: boolean) => calls.push(`playing ${v}`),
      get_time_range: () => range,
      get_playing: () => false,
    };
    playFromStart(viewer, 2000);
    expect(calls).toEqual([]); // the timeline has not arrived yet
    range = { min: 0, max: 5.65 };
    await new Promise((r) => setTimeout(r, 250));
    expect(calls).toEqual(["time sim_time 0", "playing true"]);
  });

  it("plays again from the start when the playback reaches the end, not when paused", async () => {
    const calls: string[] = [];
    let playing = false;
    let time = 3;
    const viewer = {
      get_active_recording_id: () => "rec",
      get_current_time: () => time,
      set_current_time: (_r: string, _t: string, t: number) => {
        time = t;
        calls.push(`time ${t}`);
      },
      set_playing: (_r: string, v: boolean) => {
        playing = v;
        calls.push(`playing ${v}`);
      },
      get_playing: () => playing,
      get_time_range: () => ({ min: 0, max: 5.65 }),
    };
    const tick = () => new Promise((r) => setTimeout(r, 40));
    const stop = loopPlayback(viewer, 10);
    time = 5.65; // scrubbed to the end, paused
    await tick();
    expect(calls).toEqual([]);
    time = 2;
    playing = true; // playing mid-way
    await tick();
    expect(calls).toEqual([]);
    time = 5.65; // the playback reached the end: the viewer sits there, playing
    await tick();
    expect(calls.slice(0, 2)).toEqual(["time 0", "playing true"]);
    stop();
  });

  it("is at no time without a viewer", () => {
    setShownViewer(null);
    expect(shownTime()).toBeNull();
  });
});

describe("pyodideLocation", () => {
  const base = "https://example.org/acs/34.6.0/editor/wheels/";
  it("loads everything from a self-contained bundle", () => {
    expect(pyodideLocation(base, { pyodide: "314.0.8", roots: [] })).toEqual({
      indexURL: base,
      lockFileURL: `${base}pyodide-lock.json`,
      packageBaseUrl: base,
    });
  });
  it("loads Pyodide's core from the CDN a remote bundle names", () => {
    const cdn = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
    expect(pyodideLocation(base, { pyodide: "314.0.8", roots: [], index_url: cdn })).toEqual({
      indexURL: cdn,
      lockFileURL: `${base}pyodide-lock.json`,
      packageBaseUrl: base,
    });
  });
});

describe("rerunViewerBaseUrl", () => {
  it("loads the viewer's wasm from the CDN, in the app's version, in a built site", () => {
    expect(rerunViewerBaseUrl(true)).toBe(rerunViewerCdn(viewerPackage.version));
    expect(rerunViewerCdn("0.38.1")).toBe(
      "https://cdn.jsdelivr.net/npm/@rerun-io/web-viewer@0.38.1/",
    );
  });
  it("serves node_modules' copy under npm run dev", () => {
    expect(rerunViewerBaseUrl(false)).toBeUndefined();
  });
});
