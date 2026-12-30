// Runs one preview under Node, as the editor's worker runs it in the browser:
// Pyodide and every wheel from the bundle bundle.py assembled, the worker's
// own Python (web_editor/app/src/preview/python/), the framework's preview
// run on the in-process simulator.
//
//   node web_editor/pyodide/run.mjs BUNDLE_DIR DOC.yaml XODR OSM OUT_DIR
//
// A map_projector_info.yaml beside OSM goes with it, as in the editor.
//
// OUT_DIR receives the run directory as the run left it (the trajectory log,
// the .rrd, the result) and result.json, the run's PreviewResult. Exit status
// 0 when the run ran (passed or failed), 1 when it could not.
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
// Node strips its types (22.18 or later).
import { callBoot } from "../app/src/preview/boot.ts";

const here = dirname(fileURLToPath(import.meta.url));
const pythonDir = join(here, "..", "app", "src", "preview", "python");
const [bundleArg, docPath, xodrPath, osmPath, outArg] = process.argv.slice(2);
if (!outArg) {
  console.error("usage: node run.mjs BUNDLE_DIR DOC.yaml XODR OSM OUT_DIR");
  process.exit(2);
}
const bundle = resolve(bundleArg);
const out = resolve(outArg);

const t0 = performance.now();
const { loadPyodide } = await import(pathToFileURL(join(bundle, "pyodide.mjs")).href);
const py = await loadPyodide({
  indexURL: `${bundle}/`,
  stdout: (s) => console.log(s),
  stderr: (s) => console.error(s),
});
const { roots } = JSON.parse(readFileSync(join(bundle, "bundle.json"), "utf8"));
await py.loadPackage(roots, { messageCallback: () => {} });
const tLoaded = performance.now();

py.FS.mkdirTree("/preview/maps");
for (const name of ["boot.py", "grpc_stub.py"]) {
  py.FS.writeFile(`/preview/${name}`, readFileSync(join(pythonDir, name)));
}
py.FS.writeFile("/preview/document.yaml", readFileSync(docPath));
py.FS.writeFile("/preview/maps/map.xodr", readFileSync(xodrPath));
py.FS.writeFile("/preview/maps/map.osm", readFileSync(osmPath));
const projector = join(dirname(osmPath), "map_projector_info.yaml");
if (existsSync(projector)) {
  py.FS.writeFile("/preview/maps/map_projector_info.yaml", readFileSync(projector));
}

let status = 0;
try {
  const boot = py.pyimport("sys");
  boot.path.insert(0, "/preview");
  const mod = py.pyimport("boot");
  console.error(`setup: ${mod.setup()}`);
  const result = JSON.parse(
    callBoot(
      py,
      mod,
      "run",
      "/preview/document.yaml",
      "/preview/maps/map.xodr",
      "/preview/maps/map.osm",
    ),
  );
  mkdirSync(out, { recursive: true });
  for (const rel of result.files) {
    const dest = join(out, rel);
    mkdirSync(dirname(dest), { recursive: true });
    writeFileSync(dest, py.FS.readFile(join(result.run_dir, rel)));
  }
  writeFileSync(join(out, "result.json"), `${JSON.stringify(result, null, 1)}\n`);
  // A scenario that fails is a result; a run that left none is an error.
  if (result.result === null) {
    console.error(`the run left no result (exit status ${result.exit_status})`);
    status = 1;
  }
} catch (e) {
  console.error(String(e?.message ?? e));
  status = 1;
}
const tEnd = performance.now();
console.error(
  JSON.stringify({
    load_ms: Math.round(tLoaded - t0),
    run_ms: Math.round(tEnd - tLoaded),
    wasm_heap_mb: Math.round(py._module.HEAPU8.length / 2 ** 20),
  }),
);
process.exit(status);
