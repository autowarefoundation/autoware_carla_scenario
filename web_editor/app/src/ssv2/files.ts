// Which dropped files are scenario_simulator_v2's: its scenarios, in TIER IV's
// YAML or OpenSCENARIO XML, and the catalogs they may name. Pure, so the tests
// run it without a worker.

/** A file as the editor read it. */
export interface TextFile {
  name: string;
  text: string;
}

/** The scenario to convert among *files*, and the others it may name. */
export interface Ssv2Files {
  scenario: TextFile;
  others: TextFile[];
}

/** Whether *file* is an OpenSCENARIO file: XML (`.xosc`), or TIER IV's YAML,
 *  whose top level is the `OpenSCENARIO` element. A scenario document has
 *  no such key. */
export function isOpenScenario(file: TextFile): boolean {
  if (/\.xosc$/i.test(file.name)) return true;
  if (!/\.ya?ml$/i.test(file.name)) return false;
  return /^OpenSCENARIO\s*:/m.test(file.text);
}

/** Whether OpenSCENARIO *file* is a scenario (a storyboard, or a
 *  distribution of one) rather than a catalog. */
function isScenario(file: TextFile): boolean {
  return (
    /\bStoryboard\b|\bParameterValueDistribution\b/.test(file.text) &&
    !/\bCatalog\s*[:>]|<Catalog\b/.test(file.text)
  );
}

/** Split the OpenSCENARIO files among *files* into the scenario to convert
 *  and the files it may name: null when there is none, an error when there
 *  is more than one scenario that no distribution names. */
export function ssv2Files(files: TextFile[]): Ssv2Files | null {
  const open = files.filter(isOpenScenario);
  if (!open.length) return null;
  const scenarios = open.filter(isScenario);
  // A distribution names the scenario it varies: that one is converted
  // through it.
  const distribution = scenarios.find((f) => /\bParameterValueDistribution\b/.test(f.text));
  const scenario = distribution ?? (scenarios.length === 1 ? scenarios[0] : null);
  if (!scenario) {
    throw new Error(
      scenarios.length
        ? `drop one scenario_simulator_v2 scenario at a time (with its catalogs), not ${scenarios.length}`
        : "these OpenSCENARIO files hold no scenario (a Storyboard): drop the scenario with its catalogs",
    );
  }
  for (const f of open) {
    if (f.name.includes("/") || f.name.includes("\\"))
      throw new Error(`not a file name: ${f.name}`);
  }
  return { scenario, others: open.filter((f) => f !== scenario) };
}
