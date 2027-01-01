// Which dropped files are scenario_simulator_v2's: its scenarios, in TIER IV's
// YAML or OpenSCENARIO XML, and the catalogs they may name. Pure, so the tests
// run it without a worker.

/** A file as the editor read it. */
export interface TextFile {
  name: string;
  text: string;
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

/** One scenario to convert, and the files among the batch's it may name
 *  besides itself: its catalogs, and a distribution's scenario. */
export interface Ssv2Job {
  scenario: string;
  others: string[];
}

/** The scenarios to convert among dropped files, in one call. */
export interface Ssv2Batch {
  /** The OpenSCENARIO files, each by its file name. */
  files: TextFile[];
  jobs: Ssv2Job[];
}

/** The file name of the scenario a distribution's `ScenarioFile` names, in
 *  XML (`filepath="..."`) or TIER IV's YAML (`filepath: ...`); null when
 *  it names none. */
export function distributionTarget(text: string): string | null {
  const found = /ScenarioFile\b[\s\S]*?\bfilepath\b\s*[=:]\s*["']?([^"'\s>},]+)/.exec(text);
  if (!found) return null;
  return found[1].split(/[\\/]/).pop() || null;
}

/** The scenario_simulator_v2 scenarios among *files* -- a drop or a folder
 *  -- each with the files it may name: null when there are none, an error
 *  when there are catalogs alone, or two files of one name.
 *
 *  A distribution is converted with the scenario it names, which is then not
 *  converted on its own; every other scenario is converted with the
 *  catalogs. */
export function ssv2Batch(files: TextFile[]): Ssv2Batch | null {
  const open = files.filter(isOpenScenario);
  if (!open.length) return null;
  const seen = new Set<string>();
  for (const f of open) {
    if (f.name.includes("/") || f.name.includes("\\"))
      throw new Error(`not a file name: ${f.name}`);
    if (seen.has(f.name)) throw new Error(`two files are named ${f.name}: drop one of them`);
    seen.add(f.name);
  }
  const scenarios = open.filter(isScenario);
  if (!scenarios.length) {
    throw new Error(
      "these OpenSCENARIO files hold no scenario (a Storyboard): drop the scenario with its catalogs",
    );
  }
  const catalogs = open.filter((f) => !scenarios.includes(f)).map((f) => f.name);
  const distributions = scenarios.filter(isDistribution);
  const names = (d: TextFile, s: TextFile) => {
    const target = distributionTarget(d.text);
    return target ? target === s.name : d.text.includes(s.name);
  };
  const jobs: Ssv2Job[] = [];
  for (const s of scenarios) {
    if (isDistribution(s)) {
      const varied = scenarios.filter((o) => !isDistribution(o) && names(s, o));
      jobs.push({ scenario: s.name, others: [...catalogs, ...varied.map((o) => o.name)].sort() });
    } else if (!distributions.some((d) => names(d, s))) {
      jobs.push({ scenario: s.name, others: [...catalogs].sort() });
    }
  }
  return { files: open, jobs };
}

function isDistribution(file: TextFile): boolean {
  return /\bParameterValueDistribution\b/.test(file.text);
}
