"""Writes tests/fixtures/stl_golden.json and tests/fixtures/stl_source_hash.json:
the Python STL driver's rules evaluated on fixed signal traces, for the Rust
port to match (tests/keeping_in_step.rs), and the SHA-256 of the sources they
came from.

Run it in the STL driver's environment, from the repository root:

    cd stl_driver && uv sync && uv run python ../web_editor/preview/tests/gen_stl_golden.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from stl_driver.config import STLDriverConfig
from stl_driver.rules import build_rules
from stl_driver.ruleset import RuleSet
from stl_driver.signals import N_COLUMNS, Col

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
SOURCES = ["stl_driver/src/stl_driver/rules.py", "stl_driver/src/stl_driver/config.py"]
N_TRACES = 32


def traces(n_steps: int) -> list[np.ndarray]:
    """Signals around every rule's threshold: random walks per column, some
    held comfortable and some pushed through zero."""
    rng = np.random.default_rng(20261217)
    scale = {
        Col.SPEED: (0.0, 15.0),
        Col.ACCEL: (-6.0, 4.0),
        Col.JERK: (-8.0, 8.0),
        Col.LATERAL_OFFSET: (-2.5, 2.5),
        Col.LATERAL_ACCEL: (-4.0, 4.0),
        Col.CLEARANCE: (-2.0, 30.0),
        Col.HEADWAY_SLACK: (-10.0, 40.0),
        Col.STOP_SLACK: (-10.0, 40.0),
        Col.LIGHT_GATE: (-20.0, 20.0),
        Col.ROUTE_SLACK: (-10.0, 60.0),
        Col.PROGRESS_SLACK: (-20.0, 20.0),
        Col.SPEED_HEADROOM: (-5.0, 8.0),
        Col.OBSTRUCTION: (-2.0, 30.0),
        Col.ROUTE_END_SLACK: (-10.0, 50.0),
    }
    out = []
    for k in range(N_TRACES):
        signal = np.zeros((n_steps, N_COLUMNS))
        for col, (lo, hi) in scale.items():
            start = rng.uniform(lo, hi)
            walk = np.cumsum(rng.normal(0.0, (hi - lo) * 0.03, n_steps))
            signal[:, int(col)] = np.clip(start + walk, lo, hi)
        # The light gate is a gate: +-magnitude, switching at most once.
        gate = 20.0 if k % 3 else -20.0
        switch = rng.integers(0, n_steps) if k % 5 == 0 else n_steps
        signal[:, int(Col.LIGHT_GATE)] = gate
        signal[switch:, int(Col.LIGHT_GATE)] = -gate
        if k % 7 == 0:
            signal[:, int(Col.SPEED)] = np.linspace(rng.uniform(0, 12), 0.0, n_steps)
        # Three decimals: the same numbers in JSON, Python and Rust.
        out.append(np.round(signal, 3))
    return out


def main() -> None:
    config = STLDriverConfig()
    ruleset = RuleSet(build_rules(config))
    n_steps = config.horizon.n_steps
    window = config.horizon.rows_within(config.optimizer.fallback_window_s)
    cases = []
    for signal in traces(n_steps):
        tensor = torch.tensor(signal, dtype=torch.float64)
        per_rule = {
            name: float(value) for name, value in ruleset.per_rule(tensor).items()
        }
        cases.append(
            {
                "signal": signal.tolist(),
                "per_rule": per_rule,
                "hard_window_robustness": float(
                    ruleset.hard_window_robustness(tensor, window)
                ),
            }
        )
    golden = {
        "columns": {c.name: int(c) for c in Col},
        "rules": [
            {"name": r.name, "weight": r.weight, "margin": r.margin, "hard": r.hard}
            for r in ruleset.rules
        ],
        "hard_window_steps": window,
        "cases": cases,
    }
    FIXTURES.mkdir(exist_ok=True)
    (FIXTURES / "stl_golden.json").write_text(
        json.dumps(golden, separators=(",", ":")) + "\n"
    )
    hashes = {
        src: hashlib.sha256((ROOT / src).read_bytes()).hexdigest() for src in SOURCES
    }
    (FIXTURES / "stl_source_hash.json").write_text(json.dumps(hashes, indent=2) + "\n")
    print(f"{len(cases)} traces, {len(ruleset.rules)} rules")


if __name__ == "__main__":
    main()
