"""Run inside Pyodide by smoke.mjs: step stl_driver's core on the golden inputs.

The wheel is unpacked into site-packages already, and the fixture written to
``/fixtures/policy.json``. Every sequence of the fixture is stepped on a fresh
``_core.Driver`` and its debug scalars compared with the fixture's, at the
tolerance ``tests/test_binding.py`` uses; and the pure-Python side (the config,
the rules DSL, ``rules.py``) is checked to build the core's built-in rules.
Prints one JSON line of results.
"""

import json
import time

from stl_driver import _core
from stl_driver.config import STLDriverConfig, config_to_json
from stl_driver.rules import build_rules
from stl_driver.stl import RuleSet

config = STLDriverConfig()
ours = json.loads(RuleSet(build_rules(config)).to_json())
assert ours == json.loads(_core.build_rules(config_to_json(config))), "rules.py"

fixture = json.load(open("/fixtures/policy.json"))
times = []
steps = 0
for sequence in fixture["sequences"]:
    driver = _core.Driver()
    for k, step in enumerate(sequence["steps"]):
        start = time.perf_counter()
        output = json.loads(driver.step(json.dumps(step["input"])))
        times.append(time.perf_counter() - start)
        for name, expected in step["scalars"].items():
            got, want = float(output["debug_scalars"][name]), float(expected)
            assert abs(got - want) <= 1e-4 + 1e-5 * abs(want), (
                sequence["name"],
                k,
                name,
                got,
                want,
            )
        assert output["turn_indicator"] == step["turn_indicator"], (sequence["name"], k)
        steps += 1

# A longer run on one input, for a step time that is not the first one's.
driver = _core.Driver()
first = json.dumps(fixture["sequences"][0]["steps"][0]["input"])
driver.step(first)
loop = []
for _ in range(50):
    start = time.perf_counter()
    driver.step(first)
    loop.append(time.perf_counter() - start)
loop.sort()

print(
    json.dumps(
        {
            "steps_checked": steps,
            "rules_checked": len(ours),
            "median_step_ms": round(1000 * loop[len(loop) // 2], 2),
            "p95_step_ms": round(1000 * loop[int(0.95 * len(loop))], 2),
            "first_step_ms": round(1000 * times[0], 2),
        }
    )
)
