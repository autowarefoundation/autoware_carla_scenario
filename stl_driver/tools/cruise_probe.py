"""Cruise-speed probe: an empty 150 m straight under an 8 m/s limit (#3569).

Run from stl_driver/: uv run python tools/cruise_probe.py [steps]
"""

import sys

import numpy as np

sys.path.insert(0, ".")
from stl_driver.policy import warmed_up_policy
from tests.fake_world import FakeWorld, straight_then_curve_route

p = warmed_up_policy()
w = FakeWorld(route=straight_then_curve_route(straight_m=150.0), speed_limit_mps=8.0)
r = w.run(p, int(sys.argv[1]) if len(sys.argv) > 1 else 150)
s = r.speeds
print("speeds every 10:", np.round(s[::10], 2))
print("max", s.max().round(3), "mean last 50", s[-50:].mean().round(3))
