import { describe, expect, it } from "vitest";
import { wheelsUrl } from "../src/preview/client";
import { conditionId, outcomeOf, type PreviewResult } from "../src/preview/types";
import {
  playFromStart,
  seekWhenLoaded,
  setShownViewer,
  shownTime,
} from "../src/preview/viewerTime";
import { clampShare, DEFAULT_SHARE, MAX_SHARE, MIN_SHARE, shareAt } from "../src/state/layout";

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
    };
    playFromStart(viewer, 2000);
    expect(calls).toEqual([]); // the timeline has not arrived yet
    range = { min: 0, max: 5.65 };
    await new Promise((r) => setTimeout(r, 250));
    expect(calls).toEqual(["time sim_time 0", "playing true"]);
  });

  it("is at no time without a viewer", () => {
    setShownViewer(null);
    expect(shownTime()).toBeNull();
  });
});

describe("the splitter between the timeline and the preview", () => {
  it("keeps either pane from vanishing", () => {
    expect(clampShare(0)).toBe(MIN_SHARE);
    expect(clampShare(1)).toBe(MAX_SHARE);
    expect(clampShare(Number.NaN)).toBe(DEFAULT_SHARE);
    expect(clampShare(0.7)).toBe(0.7);
  });

  it("gives the timeline the column down to the pointer", () => {
    expect(shareAt(500, 100, 800)).toBe(0.5);
    expect(shareAt(880, 100, 800)).toBe(MAX_SHARE);
    expect(shareAt(10, 100, 0)).toBe(DEFAULT_SHARE);
  });

  it("starts with the timeline larger than before (38%)", () => {
    expect(DEFAULT_SHARE).toBeGreaterThan(0.38);
  });
});
