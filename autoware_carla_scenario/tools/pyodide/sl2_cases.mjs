// Runs every simple_lanelet2 diff-harness case in a fresh Pyodide, writing its stdout to OUT/<case>.out
import { loadPyodide } from "pyodide";
import fs from "node:fs";
const [wheel, out] = process.argv.slice(2);
const root = "/home/user/simple_lanelet2/tests";
fs.mkdirSync(out, { recursive: true });
for (const c of fs.readdirSync(root + "/cases").filter((f) => f.endsWith(".py")).sort()) {
  let stdout = "";
  const py = await loadPyodide({ indexURL: "/home/user/pyodide-spike/dist/pyodide/",
    env: { HOME: "/home/pyodide", PYTHONHASHSEED: "0", LC_ALL: "C", TZ: "UTC", LANELET2_DATA: "/t/data" },
    stdout: (s) => { stdout += s + "\n"; }, stderr: () => {} });
  py.FS.mkdirTree("/t"); py.FS.mount(py.FS.filesystems.NODEFS, { root }, "/t");
  await py.loadPackage(["micropip", "numpy"], { messageCallback: () => {} });
  py.FS.writeFile("/tmp/w.whl".replace("w.whl", wheel.split("/").pop()), fs.readFileSync(wheel));
  await py.runPythonAsync(`import micropip; await micropip.install("emfs:/tmp/${wheel.split("/").pop()}", deps=False)`);
  let rc = 0;
  try {
    py.runPython(`import sys, runpy, os; sys.path.insert(0, "/t/lib"); os.makedirs("/work", exist_ok=True); os.chdir("/work"); sys.argv=["${c}"]; runpy.run_path("/t/cases/${c}", run_name="__main__")`);
  } catch (e) { rc = 1; stdout += "EXC " + String(e.message).split("\n").slice(-3).join(" ") + "\n"; }
  fs.writeFileSync(`${out}/${c}.out`, stdout);
  console.log(c, rc, stdout.split("\n").length);
}
