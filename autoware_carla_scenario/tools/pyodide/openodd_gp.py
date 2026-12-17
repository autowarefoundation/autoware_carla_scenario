import sys
import os

sys.path.insert(0, "/openodd/tests") if os.path.isdir(
    "/openodd/tests"
) else sys.path.insert(0, "/home/user/openodd_py/tests")
from test_case_plot import _campaign
from openodd import CasePlot

g = CasePlot(_campaign()).prediction(x="gap", y="rain")
c = g["cells"][0][0]
print({k: c[k] for k in sorted(c) if not isinstance(c[k], (list, dict))})
