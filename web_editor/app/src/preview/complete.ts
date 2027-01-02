// What the preview's driver needs and a document may lack: how tight the ego
// turns, and what other road users may do. The framework has no default for
// either and refuses the run (authoring/preview.py, NoEgoTurning and
// NoRoadUserBounds), so a draft saved before the starter gave them, or one
// that began blank, could not be previewed. The values are the starter's own.

import { type ScenarioDocument, template } from "../model/doc";

/** The kinds the published vehicle bounds are used for, as the framework's
 *  importers use them (ssv2/convert.py, authoring/t4scene_import.py). A
 *  pedestrian's depend on how fast the scenario walks one: none is assumed. */
const VEHICLE_KINDS = ["vehicle", "bicycle", "motorcycle"] as const;
/** The settings one of which bounds a kind's sideways motion. */
const LATERAL = ["lateral_speed_max_mps", "lateral_accel_max_mps2"];
const DECEL = "decel_max_mps2";

/** The kinds an entity may be: one, or those of a choice. */
function kindsOf(kind: unknown): unknown[] {
  const choices = (kind as { choices?: unknown } | null)?.choices;
  return Array.isArray(choices) ? choices.map((c) => c?.kind) : [kind];
}

/** Add to *doc* what it lacks of these; what was added, in words. Nothing the
 *  document gives is changed, and an ego of another model than the starter's
 *  is left to its author: the starter's size is not its. */
export function completeForPreview(doc: ScenarioDocument): string[] {
  const starter = template("starter");
  const added: string[] = [];

  const ego = doc.entities.find((e) => e.kind === "ego");
  const from = starter.entities.find((e) => e.kind === "ego");
  if (
    ego &&
    !ego.specified_vehicle &&
    from?.specified_vehicle &&
    (ego.vehicle_type ?? from.vehicle_type) === from.vehicle_type
  ) {
    ego.specified_vehicle = structuredClone(from.specified_vehicle);
    added.push("the ego's size and turning radius");
  }

  const placed = new Set(
    doc.entities.filter((e) => e.enabled !== false).flatMap((e) => kindsOf(e.kind)),
  );
  if (doc.actions.some((a) => a.type === "replay_traffic" && a.enabled !== false))
    placed.add("vehicle");
  for (const kind of VEHICLE_KINDS) {
    if (!placed.has(kind)) continue;
    const given = new Map((doc.parameters ?? []).map((p) => [p?.name, p]));
    const has = (setting: string) => given.get(`${kind}_${setting}`)?.max != null;
    const missing = [...(LATERAL.some(has) ? [] : LATERAL), ...(has(DECEL) ? [] : [DECEL])]
      // One given without its max is the author's to finish.
      .filter((setting) => !given.has(`${kind}_${setting}`));
    for (const setting of missing) {
      const bound = starter.parameters?.find((p) => p.name === `vehicle_${setting}`);
      if (!bound) continue;
      doc.parameters = [
        ...(doc.parameters ?? []),
        { ...structuredClone(bound), name: `${kind}_${setting}` },
      ];
    }
    if (missing.length) added.push(`how hard a ${kind} may swerve and brake`);
  }
  return added;
}
