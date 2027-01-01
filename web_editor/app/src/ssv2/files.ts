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
 *  XML (`filepath="..."`) or TIER IV's YAML (`filepath: ...`, quoted or
 *  not); null when it names none. The last part of its path, as the
 *  converter takes it (`ssv2.tree.read_text`), so
 *  `$(find-pkg-share pkg)/scenario/a.xosc` is `a.xosc`. */
export function distributionTarget(text: string): string | null {
  const found =
    /ScenarioFile\b[\s\S]*?\bfilepath\b\s*[=:][ \t]*(?:"([^"]*)"|'([^']*)'|([^\r\n]*))/.exec(text);
  if (!found) return null;
  let value = found[1] ?? found[2];
  if (value === undefined) {
    // Unquoted YAML: the rest of the line, less a comment; in a flow
    // mapping (`{filepath: a.yaml}`) up to the entry's end.
    value = found[3].replace(/\s+#.*$/, "");
    if (value.includes("}")) value = value.split(/[,}]/)[0];
    value = value.trim();
  }
  return value.split("/").pop() || null;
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
  const plain = scenarios.filter((f) => !isDistribution(f));
  const jobs: Ssv2Job[] = [];
  // Only the scenario a distribution's ScenarioFile names, found, is
  // converted through it alone; any other is converted on its own too.
  const paired = new Set<TextFile>();
  for (const d of scenarios.filter(isDistribution)) {
    const target = distributionTarget(d.text);
    const named = target ? plain.filter((f) => f.name === target) : [];
    for (const f of named) paired.add(f);
    // Else the scenarios its text names, else every other file, for the
    // converter to find its scenario among.
    const mentioned = named.length ? named : plain.filter((f) => mentions(d.text, f.name));
    const others = mentioned.length
      ? [...catalogs, ...mentioned.map((f) => f.name)]
      : open.filter((f) => f !== d).map((f) => f.name);
    jobs.push({ scenario: d.name, others: others.sort() });
  }
  for (const f of plain) {
    if (!paired.has(f)) jobs.push({ scenario: f.name, others: [...catalogs].sort() });
  }
  // In the order the files came.
  const order = new Map(open.map((f, i) => [f.name, i]));
  jobs.sort((a, b) => (order.get(a.scenario) ?? 0) - (order.get(b.scenario) ?? 0));
  return { files: open, jobs };
}

/** Whether *text* names the file *name* whole: bounded by the start or end
 *  of the text, whitespace, a quote or a `/` (so `a.yaml` is not named by
 *  `data.yaml`). */
export function mentions(text: string, name: string): boolean {
  const escaped = name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  return new RegExp(`(?:^|[\\s/"'])${escaped}(?=$|[\\s"'])`).test(text);
}

/** Of *files* (a folder's, in its subfolders too, each with its path in
 *  the folder), the one of each file name the import uses -- the shallowest,
 *  then the first by its path's code points -- in that order; and the
 *  others, which it leaves out (the converter knows a file by its name). */
export function firstOfEachName<T extends { name: string; path: string }>(
  files: T[],
): { kept: T[]; skipped: T[] } {
  const depth = (f: T) => f.path.split("/").length;
  const sorted = [...files].sort(
    (a, b) => depth(a) - depth(b) || (a.path < b.path ? -1 : a.path > b.path ? 1 : 0),
  );
  const seen = new Set<string>();
  const kept: T[] = [];
  const skipped: T[] = [];
  for (const f of sorted) {
    if (seen.has(f.name)) skipped.push(f);
    else {
      seen.add(f.name);
      kept.push(f);
    }
  }
  return { kept, skipped };
}

function isDistribution(file: TextFile): boolean {
  return /\bParameterValueDistribution\b/.test(file.text);
}
