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
import importlib.metadata as md
import json

inst = {d.metadata["Name"]: d.version for d in md.distributions()}
open("/out/installed.json", "w").write(json.dumps(inst, indent=0, sort_keys=True))
print("installed distributions:", len(inst))
