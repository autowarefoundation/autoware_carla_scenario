// Load stl_driver's Pyodide wheel under Node and step the core on the golden
// inputs (smoke.py).
//
//   node smoke.mjs [WHEEL]      # default: the newest wheel in ./dist
//
// Needs only the `pyodide` npm package (npm ci): the wheel is unpacked into
// site-packages by hand rather than by micropip, so nothing is downloaded.
// PYODIDE_MODULE names another copy of pyodide.mjs to load instead.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const fixture = path.join(here, "..", "core", "tests", "fixtures", "policy.json");

let wheel = process.argv[2];
if (!wheel) {
  const dist = path.join(here, "dist");
  const found = fs.existsSync(dist)
    ? fs.readdirSync(dist).filter((f) => /^stl_driver-.*-pyemscripten_.*_wasm32\.whl$/.test(f))
    : [];
  if (!found.length) {
    console.error(`no stl_driver Pyodide wheel in ${dist}: run build.sh first`);
    process.exit(2);
  }
  found.sort((a, b) => fs.statSync(path.join(dist, b)).mtimeMs - fs.statSync(path.join(dist, a)).mtimeMs);
  wheel = path.join(dist, found[0]);
}

const { loadPyodide } = await import(process.env.PYODIDE_MODULE || "pyodide");
const t0 = performance.now();
const py = await loadPyodide();
const tBoot = performance.now();

py.FS.mkdirTree("/fixtures");
py.FS.writeFile("/fixtures/policy.json", fs.readFileSync(fixture));
py.FS.writeFile("/tmp/stl_driver.whl", fs.readFileSync(wheel));
py.runPython(`
import sysconfig, zipfile
zipfile.ZipFile("/tmp/stl_driver.whl").extractall(sysconfig.get_path("purelib"))
`);

let result;
try {
  const lines = [];
  py.setStdout({ batched: (line) => lines.push(line) });
  await py.runPythonAsync(fs.readFileSync(path.join(here, "smoke.py"), "utf8"));
  result = JSON.parse(lines[lines.length - 1]);
} catch (error) {
  console.error(String(error.message || error));
  process.exit(1);
}
console.log(JSON.stringify({
  wheel: path.basename(wheel),
  wheel_kb: Math.round(fs.statSync(wheel).size / 1024),
  boot_ms: Math.round(tBoot - t0),
  ...result,
}));
