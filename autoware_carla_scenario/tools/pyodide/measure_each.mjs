import { loadPyodide } from "pyodide";
import fs from "node:fs";
const D = "/home/user/pyodide-spike";
const sets = JSON.parse(fs.readFileSync(D + "/out/pkgsets.json"));
const lock = JSON.parse(fs.readFileSync(D + "/dist/pyodide/pyodide-lock.json")).packages;
const byName = Object.fromEntries(Object.values(lock).map((p) => [p.name.toLowerCase().replace(/[-_.]+/g, "-"), p]));
const py = await loadPyodide({ indexURL: D + "/dist/pyodide/" });
const rows = [];
let prev = process.memoryUsage();
for (const n of sets.dist) {
  const p = byName[n]; if (!p) continue;
  const t = performance.now();
  await py.loadPackage(p.name, { messageCallback: () => {} });
  const m = process.memoryUsage();
  rows.push([p.name, Math.round(performance.now() - t), Math.round((m.rss - prev.rss) / 2**20), Math.round((m.heapUsed - prev.heapUsed) / 2**20), +(fs.statSync(D + "/dist/pyodide/" + p.file_name).size / 1e6).toFixed(1)]);
  prev = m;
}
rows.sort((a, b) => b[1] - a[1]);
console.log("name ms rssΔMB jsheapΔMB wheelMB");
for (const r of rows.slice(0, 15)) console.log(r.join(" "));
