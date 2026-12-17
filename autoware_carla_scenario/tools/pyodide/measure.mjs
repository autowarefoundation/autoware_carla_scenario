// Offline cold start: Pyodide + every acs dependency from local files, then import acs.
import { loadPyodide } from "pyodide";
import fs from "node:fs";
const D = "/home/user/pyodide-spike";
const sets = JSON.parse(fs.readFileSync(D + "/out/pkgsets.json"));
const lock = JSON.parse(fs.readFileSync(D + "/dist/pyodide/pyodide-lock.json")).packages;
let local = [...fs.readdirSync(D + "/wheels").filter((f) => f.endsWith(".whl")).map((f) => D + "/wheels/" + f),
  ...fs.readdirSync(D + "/extra").filter((f) => f.endsWith(".whl")).map((f) => D + "/extra/" + f),
  ...fs.readdirSync(D + "/pypi").filter((f) => f.endsWith(".whl") && (process.env.Z3 || !f.startsWith("z3"))).map((f) => D + "/pypi/" + f)];
const byName = Object.fromEntries(Object.values(lock).map((p) => [p.name.toLowerCase().replace(/[-_.]+/g, "-"), p]));
const norm = (n) => n.toLowerCase().replace(/[-_.]+/g, "-");
const needed = process.env.MINIMAL ? new Set(JSON.parse(fs.readFileSync(D + "/out/needed.json")).map(norm)) : null;
if (process.env.PYC) {
  const pyc = fs.readdirSync(D + "/pyc");
  local = local.map((f) => { const stem = f.split("/").pop().split("-").slice(0, 2).join("-"); const hit = pyc.find((g) => g.startsWith(stem + "-")); return hit ? D + "/pyc/" + hit : f; });
}
local = local.filter((f) => !needed || needed.has(norm(f.split("/").pop().split("-")[0])));
const distPkgs = sets.dist.map((n) => byName[n]).filter(Boolean).filter((p) => !needed || needed.has(norm(p.name)));
const coreFiles = ["pyodide.asm.wasm", "pyodide.asm.mjs", "python_stdlib.zip", "pyodide-lock.json", "pyodide.mjs"];
const size = (p) => fs.statSync(p).size;
const coreBytes = coreFiles.reduce((a, f) => a + size(D + "/dist/pyodide/" + f), 0);
const distBytes = distPkgs.reduce((a, p) => a + size(D + "/dist/pyodide/" + p.file_name), 0);
const localBytes = local.reduce((a, f) => a + size(f), 0);
const t0 = performance.now();
const py = await loadPyodide({ indexURL: D + "/dist/pyodide/", env: { HOME: "/home/pyodide" } });
const t1 = performance.now();
await py.loadPackage([...distPkgs.map((p) => p.name), ...local], { messageCallback: () => {}, checkIntegrity: false });
const t2 = performance.now();
py.FS.mkdirTree("/stubs/typesafe_carla");
for (const f of fs.readdirSync(D + "/stubs/typesafe_carla").filter((f) => f.endsWith(".py")))
  py.FS.writeFile("/stubs/typesafe_carla/" + f, fs.readFileSync(D + "/stubs/typesafe_carla/" + f));
py.runPython(`import sys, types; sys.path.insert(0, "/stubs")
grpc = types.ModuleType("grpc"); sys.modules["grpc"] = grpc  # spike: no grpcio in Pyodide
class _A:
    def __getattr__(self, n): return _A()
    def __call__(self, *a, **k): return _A()
    def __mro_entries__(self, b): return (object,)
grpc.__getattr__ = lambda n: _A()
import autoware_carla_scenario
import builtins, traceback
_orig = builtins.__import__
FIRST = {}
WATCH = {"scipy", "matplotlib", "shapely", "PIL", "lxml", "numpy", "openodd", "lanelet2", "pydantic", "sentry_sdk", "hydra", "jinja2", "yaml", "orjson", "google", "pyxodr", "carla_driver_interface", "mypy", "cv2"}
def _imp(name, globals=None, locals=None, fromlist=(), level=0):
    top = name.split(".")[0]
    if level == 0 and top in WATCH and top not in FIRST and top not in sys.modules:
        fr = [f for f in traceback.extract_stack()[:-1] if "site-packages/" in f.filename]
        FIRST[top] = " <- ".join(f"{f.filename.split('site-packages/')[-1]}:{f.lineno}" for f in fr[-1:])
    return _orig(name, globals, locals, fromlist, level)
builtins.__import__ = _imp`);
const t3 = performance.now();
if (process.env.BREAKDOWN) console.log(py.runPython(`import time, json
out = {}
for m in ["numpy", "scipy", "scipy.interpolate", "PIL.Image", "matplotlib", "matplotlib.pyplot", "shapely", "lxml.etree", "pyxodr.road_objects.network", "lanelet2", "openodd", "pydantic", "sentry_sdk", "hydra", "omegaconf", "google.protobuf", "autoware_carla_scenario.coordinate.map_manager", "autoware_carla_scenario.scenario_runner", "autoware_carla_scenario.examples.run"]:
    t = time.perf_counter(); __import__(m); out[m] = round((time.perf_counter() - t) * 1000)
json.dumps(out)`));
py.runPython(`import autoware_carla_scenario.examples.run`);
const t4 = performance.now();
const nmods = py.runPython("import sys; len(sys.modules)");
if (process.env.NEEDED) fs.writeFileSync(D + "/out/needed.json", py.runPython(`import importlib.metadata as md, json
pd = md.packages_distributions()
json.dumps(sorted({d for m in list(sys.modules) for d in pd.get(m.split(".")[0], [])}))`));
if (process.env.WHO) console.log(py.runPython("import json; json.dumps(FIRST, indent=1)"));
const z3 = py.runPython("'z3' in sys.modules");
const m = process.memoryUsage();
console.log(JSON.stringify({
  download_MB: { core: +(coreBytes / 1e6).toFixed(1), pyodide_packages: +(distBytes / 1e6).toFixed(1), other_wheels: +(localBytes / 1e6).toFixed(1), total: +((coreBytes + distBytes + localBytes) / 1e6).toFixed(1), n_packages: distPkgs.length + local.length },
  ms: { boot: Math.round(t1 - t0), load_packages: Math.round(t2 - t1), import_acs: Math.round(t3 - t2), import_examples_run: Math.round(t4 - t3), total: Math.round(t4 - t0) },
  sys_modules: nmods, z3_imported: z3,
  memory_MB: { rss: Math.round(m.rss / 2**20), wasm_linear_memory: Math.round(py._module.HEAPU8.length / 2**20), js_heap: Math.round(m.heapUsed / 2**20), external: Math.round(m.external / 2**20) } }));
