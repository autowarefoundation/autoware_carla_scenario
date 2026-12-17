# Installs acs and what Pyodide can of its dependencies; records what it cannot.
import micropip
import importlib.metadata as md
import json
import os

LOCAL = [
    "/wheels/" + f for f in sorted(os.listdir("/wheels")) if f.endswith(".whl")
] + ["/extra/" + f for f in sorted(os.listdir("/extra")) if f.endswith(".whl")]
await micropip.install(["emfs:" + w for w in LOCAL], deps=False)
reqs = [r for r in md.requires("autoware-carla-scenario") if "extra ==" not in r]
SUBST = {
    "opencv-python-headless": "opencv-python"
}  # Pyodide ships the GUI-less build under this name
failed = {}
for r in reqs:
    name = r.split(";")[0]
    import re

    base = re.split(r"[<>=!~\[ ]", name, maxsplit=1)[0]
    if ";" in r:
        from packaging.markers import Marker

        if not Marker(r.split(";", 1)[1]).evaluate():
            failed[base] = "marker excludes emscripten"
            continue
    target = SUBST.get(base, name)
    try:
        await micropip.install(target)
    except Exception as e:
        # retry without the version floor, to tell 'no wheel' from 'too old'
        try:
            await micropip.install(SUBST.get(base, base))
            failed[base] = (
                "installed w/o version constraint: " + str(e).splitlines()[0][:150]
            )
        except Exception as e2:
            failed[base] = str(e2).splitlines()[0][:200]
# carla-driver-interface is pure Python; only its grpcio requirement has no Pyodide wheel.
await micropip.install("carla-driver-interface>=2.7.0,<3", deps=False)
print(json.dumps(failed, indent=1))
# Import acs modules; stub each missing third-party module and record who imported it.
import sys
import time
import os
import traceback
import importlib
import importlib.abc
import importlib.machinery
import types

sys.path.insert(0, "/stubs")
STUBBED = {}


class _Any(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__") and name not in ("__version__",):
            raise AttributeError(name)
        sub = _Any(f"{self.__name__}.{name}")
        sub.__path__ = []
        setattr(self, name, sub)
        return sub

    def __call__(self, *a, **k):
        return _Any(self.__name__ + "()")

    def __mro_entries__(self, bases):
        return (object,)


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in STUBBED:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)

    def create_module(self, spec):
        m = _Any(spec.name)
        m.__path__ = []
        return m

    def exec_module(self, module):
        pass


sys.meta_path.append(_Finder())

t = time.perf_counter()
mods = os.environ.get(
    "MODS", "autoware_carla_scenario autoware_carla_scenario.examples.run"
).split()
for mod in mods:
    for _ in range(30):
        t1 = time.perf_counter()
        try:
            importlib.import_module(mod)
            print(f"IMPORT OK {mod} {time.perf_counter()-t1:.2f}s")
            break
        except ModuleNotFoundError as e:
            top = (e.name or "").split(".")[0]
            if not top or top == "autoware_carla_scenario" or top in STUBBED:
                print(f"IMPORT FAIL {mod}: {e}")
                traceback.print_exc(limit=-4)
                break
            tb = [
                f
                for f in traceback.extract_tb(e.__traceback__)
                if "autoware_carla_scenario" in f.filename
            ]
            STUBBED[top] = (
                f"{tb[-1].filename.split('site-packages/')[-1]}:{tb[-1].lineno}"
                if tb
                else "?"
            )
            for k in [
                k for k in sys.modules if k.startswith("autoware_carla_scenario.")
            ]:
                del sys.modules[k]
        except BaseException as e:
            print(f"IMPORT FAIL {mod}: {type(e).__name__}: {e}")
            traceback.print_exc(limit=-6)
            break
print("STUBBED", STUBBED)
print(f"total import {time.perf_counter()-t:.2f}s; modules loaded {len(sys.modules)}")
exts = sorted(
    {
        m.split(".")[0]
        for m, mod in list(sys.modules.items())
        if getattr(mod, "__file__", None) and mod.__file__.endswith(".so")
    }
)
print("NATIVE_EXT_TOPLEVEL", exts)
acs_files = sorted(
    {
        mod.__file__.split("site-packages/")[-1]
        for m, mod in list(sys.modules.items())
        if m.startswith("autoware_carla_scenario") and getattr(mod, "__file__", None)
    }
)
open("/out/acs_modules_loaded.txt", "w").write("\n".join(acs_files))
print("ACS modules loaded", len(acs_files))
import os
import sys
import shutil
import traceback
import time

os.makedirs("/work/data", exist_ok=True)
for f in os.listdir("/data"):
    shutil.copy("/data/" + f, "/work/data/" + f)
os.chdir("/work")
os.environ["TYPESAFE_CARLA_CARLA_REF"] = (
    "ue58-dev"  # blocker 1: skip the execve client switch
)
from autoware_carla_scenario.examples import run

sys.argv = [
    "scenario",
    *os.environ.get(
        "ACS_ARGS", "scenario=intersection_passing/straight server=mini_carla"
    ).split(),
]
sys.orig_argv = ["python", "-m", "autoware_carla_scenario.examples.run", *sys.argv[1:]]
t = time.perf_counter()
try:
    run.main()
except BaseException as e:
    print("MAIN RAISED", type(e).__name__, str(e)[:500])
    traceback.print_exc(limit=-12)
print("main took %.1fs" % (time.perf_counter() - t))
