// Usage: node run.mjs <script.py> [wheel ...]  (env PKGS="numpy lxml" loads Pyodide packages)
import { loadPyodide } from "pyodide";
import fs from "node:fs";
import path from "node:path";
const t0 = performance.now();
const [script, ...wheels] = process.argv.slice(2);
const py = await loadPyodide({ indexURL: "/home/user/pyodide-spike/dist/pyodide/", env: { ...process.env, HOME: "/home/pyodide" } });
const tBoot = performance.now();
py.FS.mkdirTree("/data");
py.FS.mount(py.FS.filesystems.NODEFS, { root: "/home/user/autoware_carla_scenario/data" }, "/data");
for (const m of (process.env.MOUNTS || "").split(",").filter(Boolean)) {
  const [host, guest] = m.split(":");
  py.FS.mkdirTree(guest);
  py.FS.mount(py.FS.filesystems.NODEFS, { root: host }, guest);
}
py.FS.mkdirTree("/wheels");
const pkgs = (process.env.PKGS || "").split(/\s+/).filter(Boolean);
await py.loadPackage(["micropip", ...pkgs], { messageCallback: () => {} });
for (const w of wheels) py.FS.writeFile("/wheels/" + path.basename(w), fs.readFileSync(w));
if (wheels.length) {
  py.globals.set("WHEELS", wheels.map((w) => "emfs:/wheels/" + path.basename(w)));
  try { await py.runPythonAsync(`import micropip\nawait micropip.install(list(WHEELS), deps=False)`); } catch (e) { console.error(String(e.message || e).slice(-4000)); process.exit(1); }
}
const pip = (process.env.PIP || "").split(/\s+/).filter(Boolean);
if (pip.length) {
  py.globals.set("PIP", pip);
  try { await py.runPythonAsync(`import micropip\nawait micropip.install(list(PIP))`); } catch (e) { console.error(String(e.message || e).slice(-4000)); process.exit(1); }
}
const tInstall = performance.now();
try { await py.runPythonAsync(fs.readFileSync(script, "utf8")); } catch (e) { console.error(String(e.message || e).slice(-4000)); process.exit(1); }
const tEnd = performance.now();
const mem = process.memoryUsage();
console.log(JSON.stringify({ boot_ms: Math.round(tBoot - t0), install_ms: Math.round(tInstall - tBoot), script_ms: Math.round(tEnd - tInstall),
  rss_mb: Math.round(mem.rss / 2**20), wasm_heap_mb: Math.round(py._module.HEAPU8.length / 2**20) }));
