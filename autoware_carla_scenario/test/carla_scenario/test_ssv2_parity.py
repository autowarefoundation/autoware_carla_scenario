"""The imported scenarios against scenario_simulator_v2's own runs of them.

``test/data/ssv2/parity/scenarios`` are scenarios written for scenario_simulator_v2
on the Nishishinjuku map, none with Autoware: every entity, the ego too, is
ssv2's own NPC.  ``reference/`` holds what scenario_simulator_v2 22.0.0
(``scenario_test_runner``, ``launch_autoware:=false``, 20 Hz) did with each:
its verdict and every entity's pose and speed each 0.25 s, in the map frame
(``/simulation/entity/status``).  Each is converted here and run on the
in-process mini-carla with the ego on the TrafficManager, as ssv2's NPC is on
its own driver (``ego.entity=autopilot``), and the two runs compared
(``docs/ssv2.md``, "How close the runs are").

What the comparison holds the run to is what the conversion decides: the
verdict, and where each entity is until the first junction.  Past it the
TrafficManager yields at the junction's yield signs, which ssv2's driver does
not, and the two runs part (``KNOWN``).

Each run starts a mini-carla server on ports of its own (``server.port=auto``),
so the cases can run at once: ``uv run pytest -m slow
test/carla_scenario/test_ssv2_parity.py``.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from bisect import bisect_left
from pathlib import Path
from typing import Any

import pytest

from autoware_carla_scenario.authoring.persistence import dump_document_yaml
from autoware_carla_scenario.carla_release import CARLA_REF_ENV, MINI_CARLA_CLIENT_REF
from autoware_carla_scenario.ssv2 import MapFiles, convert

_TEST = Path(__file__).resolve().parents[1]
_DATA = _TEST.parents[1] / "data"
PARITY = _TEST / "data" / "ssv2" / "parity"

NISHISHINJUKU = MapFiles(
    group="nishishinjuku",
    name="NishishinjukuMap",
    lanelet2=str(_DATA / "nishishinjuku.osm"),
    xodr=str(_DATA / "nishishinjuku_carla.xodr"),
)

#: Case -> (scenario, how far the ego may be from ssv2's until the first
#: junction, m).  The ego's driver is the TrafficManager on both sides of the
#: comparison's ego-follows-lane cases; a few metres is its start and its stop.
CASES: dict[str, tuple[str, float]] = {
    "cut_in": ("cut_in", 2.0),
    "speed_chain": ("speed_chain", 2.0),
    "default_speed": ("default_speed", 6.0),
    "stop_behind": ("stop_behind", 6.0),
    "parameters": ("parameters", 3.0),
    "pedestrian_walk": ("pedestrian_walk", 1.0),
    "cut_in_sweep_0": ("cut_in_sweep", 2.0),
    "cut_in_sweep_1": ("cut_in_sweep", 2.0),
    "cut_in_sweep_2": ("cut_in_sweep", 2.0),
    "cut_in_sweep_3": ("cut_in_sweep", 2.0),
}

#: Where the runs differ for what drives the vehicles, not for the conversion.
KNOWN = {
    "cut_in_sweep_0": (
        "ssv2 carries out a lane change into the ego's lane however close the "
        "ego is, and the NPC hits it; the TrafficManager refuses the change"
    ),
}


def _junction_lanelets() -> set[int]:
    from autoware_carla_scenario.sweeper.map_loader import load_lanelet2_map

    loaded = load_lanelet2_map(str(_DATA / "nishishinjuku.osm"))
    lanelet_map = loaded[0] if isinstance(loaded, tuple) else loaded
    return {
        int(ll.id)
        for ll in lanelet_map.laneletLayer
        if "turn_direction" in ll.attributes
    }


def _acs_traces(path: Path) -> tuple[dict[str, list[tuple[float, float, float]]], str]:
    """Each actor's (t, x, y) in the map frame, by role, and the verdict."""
    records = [
        json.loads(line) for line in path.read_text().splitlines() if line.strip()
    ]
    offset_x, offset_y = next(r for r in records if r["type"] == "map")["mgrs_offset"]
    roles = {r["id"]: r["role"] for r in records if r["type"] == "actor"}
    traces: dict[str, list[tuple[float, float, float]]] = {}
    for r in records:
        if r["type"] != "tick":
            continue
        for actor in r["actors"]:
            traces.setdefault(roles.get(actor[0], str(actor[0])), []).append(
                (round(r["t"], 3), actor[1] + offset_x, -actor[2] + offset_y)
            )
    result = next(r for r in records if r["type"] == "result")
    return traces, "passed" if result["passed"] else "failed"


def _box_centre(scenario: str, name: str) -> tuple[float, float]:
    """Where *name*'s box centre is from its reference point, in its own
    frame: ssv2 records an entity's pose at its reference point (a vehicle's
    rear axle), the framework an actor's at its box centre."""
    import yaml

    tree = yaml.safe_load((PARITY / "scenarios" / f"{scenario}.yaml").read_text())
    for entry in tree["OpenSCENARIO"]["Entities"]["ScenarioObject"]:
        if entry["name"] == name:
            for body in entry.values():
                if isinstance(body, dict) and "BoundingBox" in body:
                    centre = body["BoundingBox"].get("Center") or {}
                    return float(centre.get("x", 0)), float(centre.get("y", 0))
    return 0.0, 0.0


def _at(
    trace: list[tuple[float, float, float]], t: float
) -> tuple[float, float, float] | None:
    times = [p[0] for p in trace]
    i = min(bisect_left(times, t - 1e-6), len(trace) - 1)
    return trace[i] if abs(trace[i][0] - t) < 0.06 else None


@pytest.fixture(scope="module")
def documents() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for scenario in sorted({s for s, _ in CASES.values()}):
        path = PARITY / "scenarios" / f"{scenario}.yaml"
        expand = True if scenario == "cut_in_sweep" else None
        for c in convert(path, map_files=NISHISHINJUKU, expand=expand):
            out[c.document.id.removesuffix("_ssv2")] = c.document
    return out


@pytest.mark.slow
@pytest.mark.parametrize("case", sorted(CASES))
def test_the_imported_scenario_runs_as_ssv2_ran_it(
    case: str, documents: dict[str, Any], tmp_path: Path
) -> None:
    reference = json.loads((PARITY / "reference" / f"{case}.json").read_text())
    scenario, ego_tolerance_m = CASES[case]
    document = tmp_path / f"{case}.yaml"
    document.write_text(dump_document_yaml(documents[case]))
    # Its own process: the mini-carla speaks the LibCarla the client is
    # selected for before typesafe_carla is first imported.
    env = {**os.environ, CARLA_REF_ENV: MINI_CARLA_CLIENT_REF}
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "autoware_carla_scenario.authoring.preview",
            str(document),
            "-o",
            str(tmp_path / "run"),
            "--backend",
            "mini_carla",
            "ego.entity=autopilot",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert "Result JSON" in done.stdout + done.stderr, done.stderr[-3000:]
    log = next(tmp_path.rglob("*.trajectory.jsonl"))
    traces, verdict = _acs_traces(log)

    if case in KNOWN:
        assert (
            verdict != reference["verdict"]
        ), f"{case} now agrees with ssv2: drop it from KNOWN"
        pytest.xfail(KNOWN[case])
    assert verdict == reference["verdict"], reference["message"]

    junctions = _junction_lanelets()
    ego = reference["entities"]["ego"]
    first_junction = min(
        (
            row[0]
            for rows in reference["entities"].values()
            for row in rows
            if row[5] in junctions
        ),
        default=math.inf,
    )
    cx, cy = _box_centre(scenario, "ego")
    errors = [
        math.hypot(
            row[1] + cx * math.cos(row[3]) - cy * math.sin(row[3]) - here[1],
            row[2] + cx * math.sin(row[3]) + cy * math.cos(row[3]) - here[2],
        )
        for row in ego
        if row[0] < first_junction
        for here in [_at(traces["Ego"], row[0])]
        if here is not None
    ]
    assert errors, "no sample of the ego's to compare"
    assert max(errors) <= ego_tolerance_m, (case, max(errors))
