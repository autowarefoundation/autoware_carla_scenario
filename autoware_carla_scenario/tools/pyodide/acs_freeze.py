import importlib.metadata as md
import json

inst = {d.metadata["Name"]: d.version for d in md.distributions()}
open("/out/installed.json", "w").write(json.dumps(inst, indent=0, sort_keys=True))
print("installed distributions:", len(inst))
