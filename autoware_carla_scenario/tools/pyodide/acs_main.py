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
