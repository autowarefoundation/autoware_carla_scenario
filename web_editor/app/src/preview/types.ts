// What a preview run hands back: the framework's own result
// (autoware_carla_scenario.authoring.preview.PreviewResult, written by the
// worker's Python) and the run's Rerun recording.

/** One verdict condition as the run's result reports it. */
export interface ConditionStatus {
  /** `pass[0](sticky:p_e7301403)`: the role, the index, the type and the node id. */
  label: string;
  satisfied: boolean;
  message: string;
  role: "pass" | "fail" | "invalid" | string;
  condition_type?: string;
}

/** `<scenario>_result.json`, as far as the editor reads it. */
export interface RunResultFile {
  passed: boolean;
  /** `passed`, `failed` or `invalid`; left out by a version before invalid runs. */
  verdict?: string;
  message: string;
  elapsed_seconds?: number;
  condition_statuses?: ConditionStatus[];
}

/** `PreviewResult.to_json()`: where the run's outputs are, and what it decided. */
export interface PreviewResult {
  run_dir: string;
  recording: string | null;
  trajectory: string | null;
  result: RunResultFile | null;
  exit_status: number;
  files: string[];
}

/** A finished run, as the editor shows it. */
export interface PreviewOutcome {
  /** `null` when the run ended without a verdict (it could not run). */
  passed: boolean | null;
  /** `passed`, `failed` or `invalid` (an invalid condition ended the run: it
   *  did not test the scenario); `null` with no verdict. */
  verdict?: string | null;
  message: string;
  /** Scenario time at the verdict, s. */
  elapsed: number | null;
  /** Whether each of the document's condition nodes held at the end, by node id. */
  conditions: Record<string, boolean>;
  statuses: ConditionStatus[];
  /** The run's `.rrd`, for Rerun's web viewer. */
  recording: Uint8Array | null;
  /** The run's trajectory log in the worker, to convert it again. */
  trajectory: string | null;
  /** Where to put the viewer's time when it shows `recording` (a
   *  recording converted again keeps the time it was at). */
  viewTime?: number | null;
  /** The end of the run's log, for when it went wrong. */
  log: string;
}

/** The document node a status label names (`...(sticky:p_e7301403)`), if any. */
export function conditionId(label: string): string | null {
  const m = /\(([^():]+):([^():]+)\)$/.exec(label);
  return m ? m[2] : null;
}

export function outcomeOf(
  result: PreviewResult,
  recording: Uint8Array | null,
  log = "",
): PreviewOutcome {
  const file = result.result;
  const statuses = file?.condition_statuses ?? [];
  const conditions: Record<string, boolean> = {};
  for (const s of statuses) {
    const id = conditionId(s.label);
    if (id) conditions[id] = s.satisfied;
  }
  return {
    passed: file ? file.passed : null,
    verdict: file ? (file.verdict ?? (file.passed ? "passed" : "failed")) : null,
    message: file?.message ?? `the run ended with status ${result.exit_status} and no result`,
    elapsed: typeof file?.elapsed_seconds === "number" ? file.elapsed_seconds : null,
    conditions,
    statuses,
    recording,
    trajectory: result.trajectory,
    log,
  };
}
