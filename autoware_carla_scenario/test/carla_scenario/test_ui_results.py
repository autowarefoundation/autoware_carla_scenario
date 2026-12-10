"""The viewer's results on the ODD and its comparison of sessions."""

from __future__ import annotations

import os

import copy
import gzip
import json
import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from autoware_carla_scenario.ui import app as app_module
from autoware_carla_scenario.ui import results, scanner

#: Four cases of a real cut_in sweep's coverage documents (16-09-52 on
#: blackwell2: #1 passed, #8, #9 and #17 failed).
_DOCS = json.loads(
    gzip.decompress(
        (
            Path(__file__).parent / "data" / "ui_results" / "cut_in_coverage.json.gz"
        ).read_bytes()
    )
)

# The fixture's files were written before #2800, with the vehicle-ahead
# attributes bare beside their `@v2` items; the viewer reads them named for
# the version (coverage.collector.with_measure_versions).
GAP = "dynamic.vehicle_ahead_gap@v2"
SPEED = "dynamic.vehicle_ahead_relative_speed@v2"


def _tick(t: float, ego: tuple[float, float, float], npc: tuple[float, float]) -> str:
    """A tick: the ego at (x, 0) driving at speed (m/s) along x, the NPC at
    (x, y), still."""
    ex, ey, speed = ego
    return json.dumps(
        {
            "type": "tick",
            "frame": int(t * 20),
            "t": t,
            "actors": [
                [1, ex, ey, 0.0, 0.0, 0.0, 0.0, speed, 0.0, 0.0],
                [2, npc[0], npc[1], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            "control": {"1": [0.0, 0.0, 0.0, 1]},
        }
    )


def _trajectory(path: Path, *, stop_short_of: float) -> None:
    """The ego drives at 10 m/s, brakes from t=1 and stops at
    *stop_short_of* m (bumper to bumper) behind an NPC standing at x=50."""
    lines = [
        json.dumps({"type": "world", "schema_version": 2}),
        json.dumps(
            {"type": "actor", "id": 1, "role": "Ego", "extent": [2.0, 1.0, 0.7]}
        ),
        json.dumps(
            {"type": "actor", "id": 2, "role": "npc1", "extent": [2.0, 1.0, 0.7]}
        ),
    ]
    stop_at = 50.0 - 4.0 - stop_short_of  # both half-lengths
    # 10 m/s until t=1 (at x=10), then a constant deceleration to stop there.
    decel = 10.0**2 / (2 * (stop_at - 10.0))
    for step in range(201):  # 10 s: it stops by about 7.6 s
        t = step * 0.05
        tau = max(0.0, t - 1.0)
        speed = max(0.0, 10.0 - decel * tau)
        tau = min(tau, 10.0 / decel)
        x = min(t, 1.0) * 10.0 + 10.0 * tau - decel * tau * tau / 2
        lines.append(_tick(round(t, 2), (x, 0.0, speed), (50.0, 0.0)))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_the_metrics_read_off_a_trajectory_log(tmp_path: Path) -> None:
    log = tmp_path / "Case.trajectory.jsonl"
    _trajectory(log, stop_short_of=3.0)
    metrics = results.case_metrics(log)
    assert metrics["min_gap_m"] == pytest.approx(3.0, abs=0.05)
    assert metrics["max_speed_kmh"] == pytest.approx(36.0)
    assert metrics["final_speed_kmh"] == 0.0
    assert 6.0 < metrics["stop_time_s"] < 8.0
    assert metrics["max_decel_ms2"] > 1.0
    assert metrics["distance_m"] == pytest.approx(43.0, abs=0.1)


def test_a_truncated_last_line_keeps_the_metrics_of_every_good_tick(
    tmp_path: Path,
) -> None:
    """A killed run loses at most the tick being written (#1378): a log cut
    off mid-line reads as the log without that line, and is kept."""
    plain = tmp_path / "Plain.trajectory.jsonl"
    _trajectory(plain, stop_short_of=3.0)
    cut = tmp_path / "Cut.trajectory.jsonl"
    cut.write_text(
        plain.read_text(encoding="utf-8")
        + '{"type": "tick", "frame": 201, "t": 10.05, "actors": [[1, 25.0',
        encoding="utf-8",
    )
    metrics = results.case_metrics(cut)
    assert metrics
    assert metrics == results.case_metrics(plain)
    assert str(cut) in results._metrics_cache


def test_metrics_follow_a_log_that_grows_within_one_time_stamp(
    tmp_path: Path,
) -> None:
    """On a file system whose times are coarse, an append can leave the
    log's time as it was: its size tells the cache it changed (#3224)."""
    full = tmp_path / "Full.trajectory.jsonl"
    _trajectory(full, stop_short_of=3.0)
    lines = full.read_text(encoding="utf-8").splitlines(keepends=True)
    log = tmp_path / "Growing.trajectory.jsonl"
    log.write_text("".join(lines[: len(lines) // 2]), encoding="utf-8")
    before = log.stat()
    early = results.case_metrics(log)
    log.write_text("".join(lines), encoding="utf-8")
    os.utime(log, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert early != results.case_metrics(log) == results.case_metrics(full)


def test_a_bad_line_in_the_middle_is_skipped(tmp_path: Path) -> None:
    """A line that is not JSON, and a tick that cannot be used (an actor's
    state too short, a time missing), are skipped; the ticks around them
    count."""
    plain = tmp_path / "Plain.trajectory.jsonl"
    _trajectory(plain, stop_short_of=3.0)
    lines = plain.read_text(encoding="utf-8").splitlines()
    short = json.loads(lines[50])
    short["actors"][1] = [2, 0.0]
    untimed = json.loads(lines[60])
    del untimed["t"]
    lines[40:40] = ['{"type": "tick", garbage', json.dumps(short), json.dumps(untimed)]
    bad = tmp_path / "Bad.trajectory.jsonl"
    bad.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert results.case_metrics(bad) == results.case_metrics(plain)


def test_a_line_nested_too_deep_is_skipped(tmp_path: Path) -> None:
    """A tick too deep for ``json.loads()`` is skipped like any line that
    is not JSON, rather than failing every page that reads the metrics
    (#2966)."""
    plain = tmp_path / "Plain.trajectory.jsonl"
    _trajectory(plain, stop_short_of=3.0)
    lines = plain.read_text(encoding="utf-8").splitlines()
    lines[40:40] = ['{"type": "tick", "x": ' + "[" * 200_000 + "]" * 200_000 + "}"]
    deep = tmp_path / "Deep.trajectory.jsonl"
    deep.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert results.case_metrics(deep) == results.case_metrics(plain)


def test_an_unreadable_log_has_no_metrics(tmp_path: Path) -> None:
    """Only a log that cannot be read at all gives no metrics, and that is
    not kept."""
    missing = tmp_path / "Missing.trajectory.jsonl"
    assert results.case_metrics(missing) == {}
    directory = tmp_path / "Dir.trajectory.jsonl"
    directory.mkdir()
    assert results.case_metrics(directory) == {}
    assert str(directory) not in results._metrics_cache


def test_a_road_user_parked_under_the_map_is_no_gap(tmp_path: Path) -> None:
    """A hidden road user is parked 500 m under the map, here right under the
    ego's path (#844): it is not 0 m away."""
    log = tmp_path / "Case.trajectory.jsonl"
    lines = [
        json.dumps({"type": "world", "schema_version": 2}),
        json.dumps(
            {"type": "actor", "id": 1, "role": "Ego", "extent": [2.0, 1.0, 0.7]}
        ),
        json.dumps(
            {"type": "actor", "id": 2, "role": "npc1", "extent": [2.0, 1.0, 0.7]}
        ),
    ]
    for step in range(41):
        tick = json.loads(
            _tick(round(step * 0.05, 2), (step * 0.5, 0.0, 10.0), (10.0, 0.0))
        )
        tick["actors"][1][3] = -500.0
        lines.append(json.dumps(tick))
    log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    metrics = results.case_metrics(log)
    assert metrics["distance_m"] == pytest.approx(20.0)
    assert "min_gap_m" not in metrics


def _boxed_log(
    path: Path,
    *,
    ego_center: list[float] | None,
    ego_yaw: float,
    walker: tuple[float, float],
) -> Path:
    """A one-tick log: an ego 4.8 m by 2 m at the origin, turned by
    *ego_yaw*, its box *ego_center* off its origin (no ``center`` when
    ``None``, as older logs), and a walker 0.6 m across at *walker*."""
    ego: dict[str, object] = {
        "type": "actor",
        "id": 1,
        "role": "Ego",
        "extent": [2.4, 1.0, 0.75],
    }
    if ego_center is not None:
        ego["center"] = ego_center
    lines = [
        json.dumps({"type": "world", "schema_version": 2}),
        json.dumps(ego),
        json.dumps(
            {
                "type": "actor",
                "id": 2,
                "role": "walker",
                "extent": [0.3, 0.3, 0.9],
                "center": [0.0, 0.0, 0.9],
            }
        ),
        json.dumps(
            {
                "type": "tick",
                "frame": 0,
                "t": 0.0,
                "actors": [
                    [1, 0.0, 0.0, 0.0, 0.0, 0.0, ego_yaw, 0.0, 0.0, 0.0],
                    [2, *walker, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                ],
                "control": {"1": [0.0, 0.0, 0.0, 1]},
            }
        ),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_a_box_is_centred_at_its_logged_center(tmp_path: Path) -> None:
    """The ego's box sits 1.3 m ahead of its origin (#883): its front is at
    3.7 m, touching a walker standing at 3.0 m, not 0.3 m short of it."""
    log = _boxed_log(
        tmp_path / "Case.trajectory.jsonl",
        ego_center=[1.3, 0.0, 0.75],
        ego_yaw=0.0,
        walker=(3.0, 0.0),
    )
    assert results.case_metrics(log)["min_gap_m"] == pytest.approx(0.0)


def test_a_box_s_center_turns_with_its_actor(tmp_path: Path) -> None:
    """Turned by 90 degrees, the box's offset (1.3, 0.5) puts its centre at
    (-0.5, 1.3), as ``utils.polygon.ground_box`` places it: its side is at
    x=0.5, 0.5 m from a walker at (1.3, 1.3)."""
    log = _boxed_log(
        tmp_path / "Case.trajectory.jsonl",
        ego_center=[1.3, 0.5, 0.75],
        ego_yaw=90.0,
        walker=(1.3, 1.3),
    )
    assert results.case_metrics(log)["min_gap_m"] == pytest.approx(0.5)


def test_a_log_without_center_centres_boxes_at_the_origin(tmp_path: Path) -> None:
    """An older log records no ``center``: the box is centred at the actor's
    origin."""
    log = _boxed_log(
        tmp_path / "Case.trajectory.jsonl",
        ego_center=None,
        ego_yaw=0.0,
        walker=(3.0, 0.0),
    )
    assert results.case_metrics(log)["min_gap_m"] == pytest.approx(0.3)


def _levels_log(path: Path, *, other_z: float, with_z: bool = True) -> Path:
    """A one-tick log: an ego 4.8 m by 2 m by 1.5 m standing at the origin,
    and a car of the same size right above or below it, its origin at
    *other_z* (both boxes 0.75 m above their origins).  No z in ``extent``
    and ``center`` when not *with_z*, as older logs."""
    extent = [2.4, 1.0, 0.75] if with_z else [2.4, 1.0]
    center = [0.0, 0.0, 0.75] if with_z else [0.0, 0.0]
    lines = [
        json.dumps({"type": "world", "schema_version": 2}),
        json.dumps(
            {
                "type": "actor",
                "id": 1,
                "role": "Ego",
                "extent": extent,
                "center": center,
            }
        ),
        json.dumps(
            {
                "type": "actor",
                "id": 2,
                "role": "npc1",
                "extent": extent,
                "center": center,
            }
        ),
        json.dumps(
            {
                "type": "tick",
                "frame": 0,
                "t": 0.0,
                "actors": [
                    [1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [2, 0.0, 0.0, other_z, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                ],
                "control": {"1": [0.0, 0.0, 0.0, 1]},
            }
        ),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_a_road_user_overhead_is_as_far_as_the_clearance(tmp_path: Path) -> None:
    """A car on a bridge 6 m over the ego overlaps it on the ground (#1598):
    the gap is the 4.5 m between the ego's roof and its wheels, not 0."""
    log = _levels_log(tmp_path / "Case.trajectory.jsonl", other_z=6.0)
    assert results.case_metrics(log)["min_gap_m"] == pytest.approx(4.5)


def test_a_road_user_beneath_is_as_far_as_the_clearance(tmp_path: Path) -> None:
    """In an underpass 7 m under the ego: 5.5 m between its roof and the
    ego's wheels."""
    log = _levels_log(tmp_path / "Case.trajectory.jsonl", other_z=-7.0)
    assert results.case_metrics(log)["min_gap_m"] == pytest.approx(5.5)


def test_a_road_user_on_the_same_level_is_measured_on_the_ground(
    tmp_path: Path,
) -> None:
    """Half a metre higher, on a slope or a kerb, is the ego's level of road
    (``utils.clearance._SAME_LEVEL_MARGIN_M``): the boxes meet."""
    log = _levels_log(tmp_path / "Case.trajectory.jsonl", other_z=0.5)
    assert results.case_metrics(log)["min_gap_m"] == pytest.approx(0.0)
    beside = _boxed_log(
        tmp_path / "Beside.trajectory.jsonl",
        ego_center=[0.0, 0.0, 0.75],
        ego_yaw=0.0,
        walker=(3.0, 0.0),
    )
    assert results.case_metrics(beside)["min_gap_m"] == pytest.approx(0.3)


def test_a_log_without_z_measures_gaps_on_the_ground(tmp_path: Path) -> None:
    """An older log records no z in ``extent`` or ``center``: its gaps are
    planar, as before, and it still reads."""
    log = _levels_log(tmp_path / "Case.trajectory.jsonl", other_z=6.0, with_z=False)
    metrics = results.case_metrics(log)
    assert metrics["min_gap_m"] == pytest.approx(0.0)
    assert metrics["max_speed_kmh"] == pytest.approx(0.0)


def test_records_other_than_ticks_and_actors_are_skipped(tmp_path: Path) -> None:
    """A record that merely names "tick" or "actor" (a label, a role) is not
    read as a tick: a spawn or despawn line, or a collision's role list."""
    plain = tmp_path / "Plain.trajectory.jsonl"
    _trajectory(plain, stop_short_of=3.0)
    lines = plain.read_text(encoding="utf-8").splitlines()
    others = [
        {
            "type": "spawn",
            "frame": 5,
            "t": 0.1,
            "label": "actor",
            "entity": "tick",
            "id": 2,
        },
        {
            "type": "despawn",
            "frame": 9,
            "t": 0.3,
            "label": "actor",
            "entity": "tick",
            "id": 2,
            "reason": "action",
        },
        {
            "type": "collision",
            "frame": 9,
            "t": 0.3,
            "actors": ["tick", "actor"],
            "ids": [2, 3],
            "impulse": 1.0,
            "ego": False,
            "phase": "start",
            "duration": None,
        },
    ]
    mixed = tmp_path / "Mixed.trajectory.jsonl"
    mixed.write_text(
        "\n".join(lines[:5] + [json.dumps(o) for o in others] + lines[5:]) + "\n",
        encoding="utf-8",
    )
    assert results.case_metrics(mixed) == results.case_metrics(plain)


def test_boxes_that_overlap_are_no_distance_apart() -> None:
    a = results._box(0.0, 0.0, 0.0, (2.0, 1.0))
    assert results._box_distance(a, results._box(3.0, 0.5, 30.0, (2.0, 1.0))) == 0.0
    # Side by side, 1 m apart, one turned the other way round.
    b = results._box(0.0, 3.0, 180.0, (2.0, 1.0))
    assert results._box_distance(a, b) == pytest.approx(1.0)
    c = results._box(10.0, 0.0, 90.0, (2.0, 1.0))
    assert math.isclose(results._box_distance(a, c), 7.0)


def test_a_log_without_an_ego_has_no_metrics(tmp_path: Path) -> None:
    log = tmp_path / "Case.trajectory.jsonl"
    log.write_text(json.dumps({"type": "world", "schema_version": 2}) + "\n")
    assert results.case_metrics(log) == {}


# ── Sessions on disk ───────────────────────────────────────────────────────


def _session(
    base: Path,
    time: str,
    outcomes: list[bool | None],
    order: list[int] | None = None,
) -> str:
    """A batch of the fixture's cases (in *order*), each passing or failing
    as *outcomes* says (``None``: errored, no files)."""
    directory = base / "outputs" / "2026-10-18" / time
    directory.mkdir(parents=True)
    entries = []
    stem = 0
    for position, case in enumerate(order or range(len(outcomes))):
        doc = copy.deepcopy(_DOCS[case])
        passed = outcomes[case]
        overrides = ["ego.spawn_lanelet_id=324", *doc["case"]["overrides"]]
        # The sampler's encoded case names the position: not part of the key.
        overrides.append(f"++odd_case=position{position}")
        result = {
            "passed": bool(passed),
            "message": f"case {case} {'passed' if passed else 'failed'}",
            "elapsed_seconds": 5.0 + case,
            "condition_statuses": [],
        }
        if passed is None:
            entries.append(
                {
                    "scenario": f"cut_in#{position + 1}",
                    "overrides": overrides,
                    "error": True,
                }
                | result
            )
            continue
        name = "CutIn" if stem == 0 else f"CutIn-{stem}"
        stem += 1
        doc["outcome"]["passed"] = passed
        (directory / f"{name}_coverage.json").write_text(json.dumps(doc))
        (directory / f"{name}_result.json").write_text(json.dumps(result))
        _trajectory(directory / f"{name}.trajectory.jsonl", stop_short_of=1.0 + case)
        entries.append(
            {"scenario": f"cut_in#{position + 1}", "overrides": overrides} | result
        )
    (directory / "batch_results.json").write_text(json.dumps(entries))
    return f"batch/2026-10-18/{time}"


def test_a_session_s_cases_come_with_their_case_and_metrics(tmp_path: Path) -> None:
    _session(tmp_path, "10-00-00", [True, False, False, False])
    found = results.load_results(tmp_path, "batch", "2026-10-18", "10-00-00")
    assert [r.outcome for r in found] == ["pass", "fail", "fail", "fail"]
    assert found[1].buckets[SPEED] == "[5, 15)"
    assert found[1].metrics["elapsed_s"] == 6.0
    assert found[1].metrics["min_gap_m"] == pytest.approx(2.0, abs=0.05)
    # The most distinct buckets first: three of the speed, two of the gap.
    assert results.default_axes(found) == (SPEED, GAP)
    assert "odd_case" not in found[0].key


def test_the_cases_in_a_cell_are_those_that_spent_time_in_it(tmp_path: Path) -> None:
    _session(tmp_path, "10-00-00", [True, False, False, False])
    found = results.load_results(tmp_path, "batch", "2026-10-18", "10-00-00")
    near = results.cases_in_cell(found, [(GAP, "[0, 10)")])
    # The two cases drawn there, and none of those that never came that near.
    assert {r.index for r in near} >= {2, 3}
    assert results.cases_in_cell(found, []) == found
    assert results.cases_in_cell(found, [(GAP, "no such bucket")]) == []


def _cell_item(attribute: str, seconds: dict[str, float]) -> dict[str, Any]:
    """An ``odd.`` coverage item of a categorical *attribute*: its seconds
    per bucket (what each condition alone reads)."""
    return {
        "name": f"odd.{attribute}",
        "attribute": attribute,
        "group": "odd",
        "event": "tick",
        "kind": "categorical",
        "buckets": list(seconds),
        "outside_odd": [],
        "target": 1,
        "cover_by": "hits",
        "min_stay": None,
        "amount": "hits",
        "samples": 10,
        "ignored": 0,
        "hits": {k: 1 for k in seconds},
        "seconds": seconds,
        "meters": {k: 0.0 for k in seconds},
        "entries": {k: 1 for k in seconds},
        "out_of_range": {},
    }


def _cell_doc(
    rows: list[tuple[str, str, float]], passed: bool | None
) -> dict[str, Any]:
    """A coverage document of attributes ``a`` and ``b``: its joint cells
    (``(a, b, seconds)``, 20 ticks a second) and the items they add up to."""
    a: dict[str, float] = {}
    b: dict[str, float] = {}
    for x, y, seconds in rows:
        a[x] = a.get(x, 0.0) + seconds
        b[y] = b.get(y, 0.0) + seconds
    total = sum(r[2] for r in rows)
    return {
        "schema": "openodd.coverage/1",
        "generator": {},
        "scenario": "S",
        "items": [_cell_item("a", a), _cell_item("b", b)],
        "crosses": [],
        "odd": {
            "name": "o",
            "text": "",
            "roots": [],
            "modules": [],
            "unmeasured": [],
            "ticks": {"inside": round(total * 20), "assumed": 0, "outside": 0},
            "seconds": {"inside": total, "assumed": 0, "outside": 0},
            "module_ticks": {},
            "out_intervals": [],
            "cells": {
                "attributes": ["a", "b"],
                "rows": [[[x, y], round(s * 20), s, 0.0] for x, y, s in rows],
            },
        },
        "case": None,
        "outcome": None if passed is None else {"passed": passed},
    }


def _cell_case(index: int, coverage: dict[str, Any]) -> results.CaseResult:
    outcome = coverage.get("outcome")
    return results.CaseResult(
        index=index,
        label=f"pkg/s#{index + 1}",
        passed=outcome["passed"] if outcome else None,
        errored=False,
        elapsed_seconds=1.0,
        message="",
        overrides=[],
        files=None,
        coverage=coverage,
    )


def _matrix_runs(
    documents: list[dict[str, Any]], conditions: list[tuple[str, str]], **query: Any
) -> int:
    """How many runs openodd's matrix counts in the cell of *conditions*."""
    import openodd

    total = openodd.CoverageView(documents).matrix(conditions=conditions, **query)[
        "total"
    ]
    return int(total["runs"]) + int(total["runs_unknown"])


def test_the_cases_in_a_cell_were_in_every_bucket_at_once() -> None:
    """#2010: run 1 was in ``a=x`` and in ``b=q``, but never in both at once;
    only run 2 is in the cell ``(x, q)``, as openodd's matrix counts it."""
    import openodd

    one = _cell_doc([("x", "p", 0.5), ("y", "q", 0.5)], passed=True)
    two = _cell_doc([("x", "q", 1.0)], passed=False)
    found = [_cell_case(0, one), _cell_case(1, two)]
    matrix = openodd.CoverageView([one, two]).matrix(x="a", y="b")
    xq = matrix["cells"][matrix["y"]["labels"].index("q")][
        matrix["x"]["labels"].index("x")
    ]
    assert (xq["runs"], xq["failed"], xq["state"]) == (1, 1, "fail")
    # Each condition alone holds both runs: the marginal answer differs.
    assert one["items"][0]["seconds"]["x"] > 0 and one["items"][1]["seconds"]["q"] > 0
    assert results.cases_in_cell(found, [("a", "x"), ("b", "q")]) == [found[1]]
    assert results.cases_in_cell(found, [("a", "x"), ("b", "p")]) == [found[0]]
    assert results.cases_in_cell(found, [("a", "y"), ("b", "p")]) == []
    # One condition: every run that was in its bucket.
    assert results.cases_in_cell(found, [("a", "x")]) == found


def test_the_cases_in_every_cell_are_those_openodd_s_matrix_counts() -> None:
    """Every cell, drilled into or not, holds as many cases as openodd's
    matrix counts there -- with or without an outcome, with a threshold of
    seconds too."""
    labels_a, labels_b = ["x", "y", "z"], ["p", "q"]
    documents = [
        _cell_doc([("x", "p", 0.5), ("y", "q", 0.5)], passed=True),
        _cell_doc([("x", "q", 1.0)], passed=False),
        _cell_doc([("z", "p", 0.2), ("x", "q", 0.05), ("x", "q", 0.3)], passed=True),
        _cell_doc([("y", "p", 2.0), ("z", "q", 0.1)], passed=None),
        _cell_doc([("y", "q", 0.4), ("x", "p", 0.4)], passed=False),
    ]
    found = [_cell_case(i, d) for i, d in enumerate(documents)]
    for min_seconds in (None, 0.3):
        query = {} if min_seconds is None else {"min_seconds": min_seconds}
        cells = [[("a", x)] for x in labels_a] + [[("b", y)] for y in labels_b]
        cells += [[("a", x), ("b", y)] for x in labels_a for y in labels_b]
        cells += [[("b", y), ("a", x)] for x in labels_a for y in labels_b]
        for conditions in cells:
            assert len(
                results.cases_in_cell(found, conditions, min_seconds=min_seconds or 0.0)
            ) == _matrix_runs(documents, conditions, **query), conditions


def test_a_condition_on_an_attribute_no_run_recorded_is_dropped_as_openodd_does() -> (
    None
):
    one = _cell_doc([("x", "p", 0.5)], passed=True)
    found = [_cell_case(0, one)]
    conditions = [("a", "x"), ("c", "k")]
    assert len(results.cases_in_cell(found, conditions)) == _matrix_runs(
        [one], conditions
    )
    assert results.cases_in_cell(found, conditions) == found


def test_malformed_cells_rows_are_skipped_not_raised() -> None:
    """#1964: a row's numbers may be text, ``null`` or too long for a float;
    a row that is no list is skipped."""
    doc = _cell_doc([("x", "q", 1.0)], passed=True)
    doc["odd"]["cells"]["rows"] = [
        "junk",
        [["x", "q"], "many", 1.0, 0.0],
        [["x", "q"], None, None, None],
        [["x", "q"], 10**400, 10**400, 0.0],
    ]
    cells = results._odd_cells(doc)
    assert cells is not None
    # The too-long ticks still count the row; its seconds count as 0.
    assert results._in_cells(cells, [("a", "x"), ("b", "q")], 0.0)
    assert not results._in_cells(cells, [("a", "x")], 0.5)
    # openodd's view refuses the document for its too-long numbers (#2012),
    # so the case is in no cell, as the matrix leaves it out.
    assert results.cases_in_cell([_cell_case(0, doc)], [("a", "x")]) == []
    doc["odd"]["cells"]["rows"] = doc["odd"]["cells"]["rows"][:3]
    assert not results._in_cells(cells, [("a", "x"), ("b", "q")], 0.0)
    found = [_cell_case(0, doc)]
    assert results.cases_in_cell(found, [("a", "x"), ("b", "q")]) == []


def test_a_coverage_file_without_cells_is_in_no_cell_as_openodd_leaves_it_out() -> None:
    """A run without ``odd.cells`` is not counted by the matrix, so it is
    listed in no cell -- even when its items had seconds in every bucket --
    but still in the whole matrix (no conditions)."""
    legacy = _cell_doc([("x", "q", 1.0)], passed=True)
    del legacy["odd"]["cells"]
    joint = _cell_doc([("x", "q", 1.0)], passed=False)
    documents = [legacy, joint]
    found = [_cell_case(0, legacy), _cell_case(1, joint)]
    for conditions in ([("a", "x"), ("b", "q")], [("a", "x")], [("b", "q")]):
        assert results.cases_in_cell(found, conditions) == [found[1]]
        assert _matrix_runs(documents, conditions) == 1
    assert results.cases_in_cell(found, []) == found


def test_cells_whose_attributes_are_not_all_names_are_in_no_cell() -> None:
    """openodd's view leaves out a document whose ``cells.attributes`` holds
    a non-string; so is the case, and its attributes do not keep a
    condition."""
    import openodd

    odd = _cell_doc([("x", "q", 1.0)], passed=True)
    odd["odd"]["cells"]["attributes"] = ["a", 3]
    assert openodd.CoverageView([odd]).runs == 0
    good = _cell_doc([("x", "p", 1.0)], passed=False)
    documents = [odd, good]
    found = [_cell_case(0, odd), _cell_case(1, good)]
    for conditions in ([("a", "x")], [("a", "x"), ("b", "q")]):
        assert len(results.cases_in_cell(found, conditions)) == _matrix_runs(
            documents, conditions
        )
    assert results.cases_in_cell(found, [("a", "x")]) == [found[1]]
    assert results.cases_in_cell(found, [("a", "x"), ("b", "q")]) == []


def test_sessions_are_compared_case_by_case_not_by_position(tmp_path: Path) -> None:
    a = _session(tmp_path, "10-00-00", [True, False, False, False])
    # Run again in another order: case 0 now fails, case 1 passes, case 3
    # errored.
    b = _session(tmp_path, "11-00-00", [False, True, False, None], order=[3, 2, 1, 0])
    loaded = [(ref, results.load_results(tmp_path, *ref.split("/"))) for ref in (a, b)]
    comparison = results.compare(loaded, x=GAP, y=SPEED)
    changes = {c.first.message.split()[1]: c.change() for c in comparison.cases}
    assert changes == {"0": "regression", "1": "fixed", "2": "same", "3": "same"}
    assert comparison.count("regression") == 1
    # Regressions come first.
    assert comparison.cases[0].change() == "regression"
    assert comparison.totals == [(1, 4), (1, 4)]
    regression = comparison.cases[0]
    assert regression.delta("elapsed_s") == 0.0
    # The cell of cases 2 and 3: drawn near, closing in.
    cell = comparison.cells[("[0, 10)", "[-15, -5)")]
    assert cell.tallies == [(0, 2), (0, 2)]
    assert comparison.cells[("[20, 30)", "[-5, 5)")].delta == -1.0


def test_a_case_only_one_session_ran_is_new_or_gone(tmp_path: Path) -> None:
    a = _session(tmp_path, "10-00-00", [True, True, False, False], order=[0, 1])
    b = _session(tmp_path, "11-00-00", [True, True, False, False], order=[1, 2])
    loaded = [(ref, results.load_results(tmp_path, *ref.split("/"))) for ref in (a, b)]
    changes = sorted(c.change() for c in results.compare(loaded).cases)
    assert changes == ["gone", "new", "same"]


def test_a_change_is_between_the_first_and_last_sessions_that_ran_it(
    tmp_path: Path,
) -> None:
    a = _session(tmp_path, "10-00-00", [False, True, True, True], order=[0])
    b = _session(tmp_path, "11-00-00", [True, True, True, True], order=[0])
    c = _session(tmp_path, "12-00-00", [True, True, True, True], order=[1])
    loaded = [
        (ref, results.load_results(tmp_path, *ref.split("/"))) for ref in (a, b, c)
    ]
    by_case = {
        m.first.message.split()[1]: m.change() for m in results.compare(loaded).cases
    }
    # Case 0 is not run by the latest session, and was fixed all the same.
    assert by_case == {"0": "fixed", "1": "new"}


def _drawn(index: int, odd_case: str, passed: bool) -> results.CaseResult:
    """A case drawn at the same ODD values as every other, named by its
    position alone (``++odd_case``)."""
    return results.CaseResult(
        index=index,
        label=f"pkg/cut_in#{index + 1}",
        passed=passed,
        errored=False,
        elapsed_seconds=5.0,
        message="",
        overrides=[f"++odd_case={odd_case}"],
        files=None,
        coverage={
            "case": {"buckets": {GAP: "[0, 10)"}, "values": {GAP: 5.0, SPEED: -1.0}}
        },
    )


def test_cases_differing_only_in_odd_case_are_all_compared() -> None:
    """#1825: two cases whose values are identical and that differ only in
    their position share a key, and both are compared, not the last alone."""
    first = [_drawn(0, "a", False), _drawn(1, "b", True)]
    second = [_drawn(0, "c", True), _drawn(1, "d", True)]
    assert first[0].key == first[1].key == second[0].key
    comparison = results.compare(
        [("batch/2026-10-18/10-00-00", first), ("batch/2026-10-18/11-00-00", second)],
        x=GAP,
    )
    assert len(comparison.cases) == 1
    case = comparison.cases[0]
    assert [[r.index for r in runs] for runs in case.runs] == [[0, 1], [0, 1]]
    assert [case.tally(i) for i in range(2)] == [(1, 2), (2, 2)]
    # Passed and failed in the baseline: flaky, not dropped as a pass.
    assert case.change() == "flaky"
    assert comparison.totals == [(1, 2), (2, 2)]
    assert comparison.cells[("[0, 10)", "")].tallies == comparison.totals


# ── The pages ──────────────────────────────────────────────────────────────


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(app_module, "BASE_PATH", tmp_path)
    monkeypatch.setenv("VIEWER_CACHE_DIR", str(tmp_path / "cache"))
    scanner.clear_cache()
    return TestClient(app_module.app, base_url="http://127.0.0.1")


def test_the_odd_page_is_openodd_s_matrix_with_the_cases(
    client: TestClient, tmp_path: Path
) -> None:
    ref = _session(tmp_path, "10-00-00", [True, False, False, False])
    page = client.get(f"/session/{ref}/odd")
    assert page.status_code == 200, page.text
    text = page.text
    # openodd's component: drillable cells, linked back to this page.
    assert 'class="oo-cov"' in text and "data-oo-drill" in text
    assert f'data-oo-link="/session/{ref}/odd?{{conditions}}"' in text
    assert f'data-oo-current="{GAP}"' in text
    assert "All cases" in text
    assert text.count('data-outcome="fail"') == 3
    assert f'href="/session/{ref}/1#recording"' in text


def test_a_drilled_cell_lists_its_cases(client: TestClient, tmp_path: Path) -> None:
    ref = _session(tmp_path, "10-00-00", [True, False, False, False])
    page = client.get(
        f"/session/{ref}/odd",
        params=[("at", f"{GAP}=[20, 30)"), ("at", f"{SPEED}=[5, 15)")],
    )
    assert page.status_code == 200
    assert "Cases in" in page.text
    # The runs that spent time in the cell: case 1, drawn there, among them.
    rows = page.text.split('id="cell-cases"', 1)[1]
    assert 1 <= rows.count("data-outcome=") < 4
    assert 'data-outcome="fail"' in rows


def test_a_session_without_coverage_says_so(client: TestClient, tmp_path: Path) -> None:
    ref = _session(tmp_path, "10-00-00", [True, False, False, False])
    for path in (tmp_path / "outputs").rglob("*_coverage.json"):
        path.unlink()
    page = client.get(f"/session/{ref}/odd")
    assert page.status_code == 200
    assert "left a coverage file" in page.text


#: Numbers openodd's views cannot read, which Python's ``json`` does: an
#: integer too long for a float, and ``NaN`` (#2012).
_UNREADABLE = ["1" + "0" * 400, "NaN"]


def _spoil(directory: Path, name: str, number: str) -> None:
    """Write *number* as the ticks of the first ``odd.cells`` row of the
    coverage file *name* in *directory*."""
    path = directory / name
    doc = json.loads(path.read_text())
    doc["odd"]["cells"]["rows"][0][1] = "__SPOILED__"
    path.write_text(json.dumps(doc).replace('"__SPOILED__"', number))


def _drilled(text: str) -> str:
    return text.split('id="cell-cases"', 1)[1]


@pytest.mark.parametrize("number", _UNREADABLE)
def test_a_coverage_file_openodd_cannot_read_is_left_out_and_named(
    client: TestClient, tmp_path: Path, number: str
) -> None:
    """#2012: the ODD page renders without the file, says which it left out,
    and lists the cases of a cell as the matrix of the other files counts
    them."""
    ref = _session(tmp_path, "10-00-00", [True, False, False, False])
    directory = tmp_path / "outputs" / "2026-10-18" / "10-00-00"
    _spoil(directory, "CutIn-1_coverage.json", number)
    page = client.get(f"/session/{ref}/odd")
    assert page.status_code == 200, page.text
    notice = page.text.split('id="skipped-coverage"', 1)[1].split("</div>", 1)[0]
    assert "CutIn-1_coverage.json" in notice
    assert "CutIn_coverage.json" not in notice
    # The matrix and the plot are the other files'; every case is still listed.
    assert 'class="oo-cov"' in page.text
    assert _drilled(page.text).count("data-outcome=") == 4
    from autoware_carla_scenario.coverage.collector import with_measure_versions

    kept = [
        with_measure_versions(
            json.loads((directory / f"{name}_coverage.json").read_text())
        )
        for name in ("CutIn", "CutIn-2", "CutIn-3")
    ]
    found = results.load_results(tmp_path, "batch", "2026-10-18", "10-00-00")
    assert results.skipped_coverage(found) == ["CutIn-1_coverage.json"]
    assert results.coverage_documents(found) == kept
    import openodd

    matrix = openodd.CoverageView(kept).matrix(x=GAP, y=SPEED)
    listed = 0
    for x in matrix["x"]["labels"]:
        for y in matrix["y"]["labels"]:
            conditions = [(GAP, x), (SPEED, y)]
            drilled = client.get(
                f"/session/{ref}/odd",
                params=[("at", f"{a}={b}") for a, b in conditions],
            )
            assert drilled.status_code == 200
            rows = _drilled(drilled.text)
            # The skipped case (index 1) is in no cell.
            assert f'href="/session/{ref}/1#recording"' not in rows
            assert rows.count("data-outcome=") == _matrix_runs(kept, conditions)
            listed += rows.count("data-outcome=")
    assert listed > 0


@pytest.mark.parametrize("number", _UNREADABLE)
def test_compare_leaves_out_a_coverage_file_openodd_cannot_read(
    client: TestClient, tmp_path: Path, number: str
) -> None:
    a = _session(tmp_path, "10-00-00", [True, False, False, False])
    b = _session(tmp_path, "11-00-00", [False, True, False, False])
    _spoil(
        tmp_path / "outputs" / "2026-10-18" / "11-00-00",
        "CutIn-2_coverage.json",
        number,
    )
    page = client.get("/compare", params=[("s", a), ("s", b)])
    assert page.status_code == 200, page.text
    notice = page.text.split('id="skipped-coverage"', 1)[1].split("</div>", 1)[0]
    assert b in notice and "CutIn-2_coverage.json" in notice
    assert a not in notice
    # Both sessions' matrices are drawn.
    assert page.text.count('class="oo-cov"') == 2


def test_a_document_openodd_rejects_is_in_no_cell() -> None:
    """A number too long for a float anywhere in the document (here in its
    items, not its cells) makes openodd refuse it: it is in no cell, and not
    among the documents the views are fed."""
    good = _cell_doc([("x", "p", 1.0)], passed=True)
    bad = _cell_doc([("x", "p", 1.0)], passed=False)
    bad["items"][0]["extra"] = 10**400
    found = [_cell_case(0, good), _cell_case(1, bad)]
    assert results.coverage_documents(found) == [good]
    assert results.skipped_coverage(found) == ["pkg/s#2"]
    assert results.cases_in_cell(found, [("a", "x")]) == [found[0]]
    # With no cell drilled into, every case is still listed.
    assert results.cases_in_cell(found, []) == found


def test_the_odd_route_refuses_a_name_outside_the_base(client: TestClient) -> None:
    assert client.get("/session/batch/..%2F..%2Fetc/x/odd").status_code == 404
    assert client.get("/session/nope/2026-10-18/x/odd").status_code == 404


def test_the_compare_page(client: TestClient, tmp_path: Path) -> None:
    a = _session(tmp_path, "10-00-00", [True, False, False, False])
    b = _session(tmp_path, "11-00-00", [False, True, False, None], order=[3, 2, 1, 0])
    # Picked newest first: still compared oldest first.
    page = client.get("/compare", params=[("s", b), ("s", a)])
    assert page.status_code == 200, page.text
    text = page.text
    assert "1 regression(s)" in text and "1 fixed" in text
    summary = text.split('id="compare-summary"', 1)[1]
    assert summary.index(f"{a} (baseline)") < summary.index(b)
    assert 'data-change="regression"' in text
    assert 'id="cell-grid"' in text
    assert f'href="/session/{a}/0#recording"' in text
    # A side-by-side view of the regressed case's runs: #0 in a, #3 in b.
    assert f"/compare/runs?run={a}/0&amp;run={b}/3" in text
    # Each session's run of each case: four in each.
    rows = text.split('id="case-table"', 1)[1]
    assert rows.count('data-runs="1"') == 8
    # Both sessions are offered, and picked.
    assert text.count('name="s"') == 2
    assert text.count("checked") >= 2


def test_the_compare_page_takes_minus_9_as_the_baseline_of_minus_10(
    client: TestClient, tmp_path: Path
) -> None:
    """#1845: sessions started in the same second are compared by their
    number: ``-9`` is the baseline of ``-10``, so a case that passes in
    ``-9`` and fails in ``-10`` is a regression, not a fix."""
    nine = _session(tmp_path, "10-00-00-9", [True, True, True, True])
    ten = _session(tmp_path, "10-00-00-10", [False, True, True, True])
    page = client.get("/compare", params=[("s", ten), ("s", nine)])
    assert page.status_code == 200, page.text
    text = page.text
    assert "1 regression(s)" in text and "0 fixed" in text
    summary = text.split('id="compare-summary"', 1)[1]
    assert summary.index(f"{nine} (baseline)") < summary.index(ten)


def test_the_compare_page_shows_every_run_of_a_repeated_case(
    client: TestClient, tmp_path: Path
) -> None:
    """#1825: a session that ran a case twice (#0 and #1, the same ODD
    values) lists and links both runs, and counts both in its cell."""
    a = _session(tmp_path, "10-00-00", [False, True, False, False], order=[0, 1])
    b = _session(tmp_path, "11-00-00", [True, True, False, False], order=[0, 0, 1])
    page = client.get("/compare", params=[("s", a), ("s", b)])
    assert page.status_code == 200, page.text
    rows = page.text.split('id="case-table"', 1)[1]
    assert 'data-runs="2" data-passed="2"' in rows
    assert "2/2 passed" in rows
    assert f'href="/session/{b}/0#recording"' in rows
    assert f'href="/session/{b}/1#recording"' in rows
    # Side by side: the baseline's run, and the latest session's last.
    assert f"/compare/runs?run={a}/0&amp;run={b}/1" in rows
    assert "3/3 passed" in page.text.split('id="compare-summary"', 1)[1]


def test_the_compare_page_with_fewer_than_two_sessions_offers_them(
    client: TestClient, tmp_path: Path
) -> None:
    _session(tmp_path, "10-00-00", [True, False, False, False])
    page = client.get("/compare")
    assert page.status_code == 200
    assert 'name="s"' in page.text
    assert 'id="case-table"' not in page.text


def _job(directory: Path, scenario: str | None, stem: str, passed: bool) -> None:
    """A multirun job or single run of *scenario* (its ``scenario=``
    override), whose result file is named after the class (*stem*)."""
    (directory / ".hydra").mkdir(parents=True)
    overrides = [f"scenario={scenario}"] if scenario else []
    (directory / ".hydra" / "overrides.yaml").write_text(
        "".join(f"- {o}\n" for o in [*overrides, "ego.spawn_s=10"])
    )
    (directory / f"{stem}_result.json").write_text(
        json.dumps({"passed": passed, "message": "", "elapsed_seconds": 5.0})
    )


def _multirun(base: Path, time: str, scenario: str, stem: str) -> str:
    for index in range(2):
        _job(base / "multirun" / "2026-11-01" / time / str(index), scenario, stem, True)
    return f"multirun/2026-11-01/{time}"


def _offered(page_text: str) -> set[str]:
    return set(re.findall(r'name="s" value="([^"]+)"', page_text))


def test_a_multirun_session_is_offered_its_family(
    client: TestClient, tmp_path: Path
) -> None:
    a = _multirun(tmp_path, "10-00-00", "lane_change/left", "LaneChangeScenario")
    b = _multirun(tmp_path, "11-00-00", "lane_change/left", "LaneChangeScenario")
    # The same class, another scenario: not of the family.
    _multirun(tmp_path, "12-00-00", "lane_change/right", "LaneChangeScenario")
    single = tmp_path / "outputs" / "2026-11-01" / "13-00-00"
    _job(single, "lane_change/left", "LaneChangeScenario", False)
    page = client.get("/compare", params=[("s", a)])
    assert page.status_code == 200, page.text
    assert _offered(page.text) == {a, b, "single/2026-11-01/13-00-00"}


def test_a_single_session_is_offered_its_family(
    client: TestClient, tmp_path: Path
) -> None:
    for time in ("10-00-00", "11-00-00"):
        _job(
            tmp_path / "outputs" / "2026-11-01" / time,
            "cut_in/fast",
            "CutInScenario",
            True,
        )
    page = client.get("/compare", params=[("s", "single/2026-11-01/10-00-00")])
    assert _offered(page.text) == {
        "single/2026-11-01/10-00-00",
        "single/2026-11-01/11-00-00",
    }


def test_session_scenarios_names_them_as_load_results_does_from_overrides_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = tmp_path / "multirun" / "2026-11-01" / "10-00-00"
    _job(session / "0", "lane_change/left", "LaneChangeScenario", True)
    _job(session / "1", None, "CutInScenario", True)
    expected = {
        r.scenario
        for r in results.load_results(
            tmp_path, "multirun", "2026-11-01", "10-00-00", metrics=False
        )
    }
    assert expected == {"lane_change/left", "CutInScenario"}

    def no_read(path: Path) -> None:
        raise AssertionError(f"read {path}")

    # Cheap enough to run for every session /compare lists: no result,
    # coverage or trajectory file is read.
    monkeypatch.setattr(results, "_read_json", no_read)
    assert (
        results.session_scenarios(tmp_path, "multirun", "2026-11-01", "10-00-00")
        == expected
    )
    assert results.session_scenarios(tmp_path, "multirun", "..", "10-00-00") == set()


def test_the_picked_sessions_are_always_offered(
    client: TestClient, tmp_path: Path
) -> None:
    a = _session(tmp_path, "10-00-00", [True, False, False, False])
    m = _multirun(tmp_path, "10-00-00", "lane_change/left", "LaneChangeScenario")
    page = client.get("/compare", params=[("s", a), ("s", m)])
    assert page.status_code == 200, page.text
    assert {a, m} <= _offered(page.text)


def test_runs_side_by_side(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "autoware_carla_scenario_rerun", None)
    a = _session(tmp_path, "10-00-00", [True, False, False, False])
    b = _session(tmp_path, "11-00-00", [False, True, False, None], order=[3, 2, 1, 0])
    for path in (tmp_path / "outputs").rglob("*.trajectory.jsonl"):
        path.with_name(path.name.replace(".trajectory.jsonl", ".rrd")).write_bytes(
            b"RRF2"
        )
    page = client.get("/compare/runs", params=[("run", f"{a}/0"), ("run", f"{b}/3")])
    assert page.status_code == 200
    assert page.text.count('class="rerun-pane') == 2
    assert f'data-make-url="/api/recording/{a}/0"' in page.text
    assert f'data-make-url="/api/recording/{b}/3"' in page.text
    assert "case 0 passed" in page.text and "case 0 failed" in page.text


def _update_button(page: str) -> str:
    """The navbar's Update button tag in *page*."""
    start = page.index('id="update-btn"')
    return page[start : page.index(">", start)]


def test_update_swaps_the_session_table_in_on_the_index_page_only(
    client: TestClient, tmp_path: Path
) -> None:
    """``/api/refresh`` returns the session table, so only the index page
    swaps it in; every other page reloads itself (#2007)."""
    ref = _session(tmp_path, "10-00-00", [True, False, False, False])
    index = _update_button(client.get("/").text)
    assert 'hx-post="/api/refresh"' in index
    assert 'hx-target="#main-content"' in index
    assert "location.reload()" not in index
    for url in (
        f"/session/{ref}",
        f"/session/{ref}/1",
        f"/session/{ref}/odd",
        f"/compare?s={ref}",
    ):
        page = client.get(url)
        assert page.status_code == 200, url
        button = _update_button(page.text)
        assert "hx-post" not in button and "hx-target" not in button, url
        assert 'onclick="refreshAndReload()"' in button, url
    # A run that ends refreshes the page the same way, never by clicking a
    # button that would swap the session table into another page.
    text = client.get(f"/session/{ref}").text
    assert "htmx.trigger('#update-btn', 'click')" not in text
    assert "connectProgressStream(refreshCurrentPage)" in text
    assert "executeRunWithProgress(body, refreshCurrentPage)" in text
    helper = text.split("function refreshCurrentPage()", 1)[1].split("\n    }\n", 1)[0]
    assert "hasAttribute('hx-post')" in helper and "refreshAndReload()" in helper
    # Off the index page the cache is still cleared before the reload.
    reload = text.split("function refreshAndReload(url)", 1)[1].split("\n    }\n", 1)[0]
    post = reload.index("fetch('/api/refresh', {method: 'POST'})")
    assert post < reload.index(".finally(() => {")
    assert post < reload.index("else location.reload();")


#: Runs base.html's refreshAndReload against a stubbed fetch and location.
_RELOAD_HARNESS = """
const calls = [];
globalThis.fetch = async (url, init) => { calls.push(['fetch', url, init.method]); return {}; };
globalThis.location = {reload: () => calls.push(['reload']),
  assign: (url) => calls.push(['assign', url])};
__SCRIPT__
(async () => {
  refreshAndReload();
  await new Promise(r => setImmediate(r));
  refreshAndReload('/');
  await new Promise(r => setImmediate(r));
  console.log(JSON.stringify(calls));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_a_re_run_refreshes_the_cache_and_goes_to_the_session_list(
    client: TestClient, tmp_path: Path
) -> None:
    """A Re-run writes a new session: the page it was started from would
    still show the old result after a reload, and the cached session list
    would not list the new run (#2440)."""
    ref = _session(tmp_path, "10-00-00", [True])
    page = client.get(f"/session/{ref}/0").text
    rerun = page.split("function rerunScenario()", 1)[1].split("\n  }\n", 1)[0]
    assert "() => refreshAndReload('/')" in rerun
    assert "location.reload()" not in rerun
    start = page.index("    function refreshAndReload(url)")
    end = page.index("\n    }\n", start) + 7
    harness = tmp_path / "reload.js"
    harness.write_text(
        _RELOAD_HARNESS.replace("__SCRIPT__", page[start:end]), encoding="utf-8"
    )
    done = subprocess.run(
        ["node", str(harness)], capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == [
        ["fetch", "/api/refresh", "POST"],
        ["reload"],
        ["fetch", "/api/refresh", "POST"],
        ["assign", "/"],
    ]


#: Runs base.html's updateProgress on one progress event, its elements stubbed.
_UPDATE_HARNESS = """
const els = {};
globalThis.document = {getElementById: (id) =>
  (els[id] = els[id] || {textContent: '', className: '', style: {}})};
const STATUS = {RUNNING: 'running', PASSED: 'passed', FAILED: 'failed',
  DONE: 'done', IDLE: 'idle'};
__SCRIPT__
updateProgress(__EVENT__);
console.log(JSON.stringify({text: els['progress-text'].textContent,
  count: els['progress-count'].textContent,
  red: els['progress-fill'].className.includes('bg-red-500'),
  green: els['progress-fill'].className.includes('bg-green-600')}));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
@pytest.mark.parametrize(
    ("event", "expected"),
    [
        pytest.param(
            {"current": 3, "total": 3, "status": "done", "message": "", "failed": 0},
            {"text": "Completed!", "count": "3/3", "red": False, "green": True},
            id="none-failed",
        ),
        pytest.param(
            {
                "current": 3,
                "total": 3,
                "status": "done",
                "message": "2 of 3 failed",
                "failed": 2,
            },
            {"text": "2 of 3 failed", "count": "3/3", "red": True, "green": False},
            id="some-failed",
        ),
        pytest.param(
            {"current": 3, "total": 3, "status": "done", "failed": 1},
            {"text": "1 of 3 failed", "count": "3/3", "red": True, "green": False},
            id="a-count-without-a-message",
        ),
        pytest.param(
            {"current": 0, "total": 2, "status": "done", "message": "The run failed"},
            {"text": "The run failed", "count": "0/2", "red": True, "green": False},
            id="failed-as-a-whole",
        ),
    ],
)
def test_a_done_with_failed_jobs_is_shown_as_failed(
    client: TestClient, tmp_path: Path, event: dict[str, Any], expected: dict[str, Any]
) -> None:
    """ "Completed!" was green even when every job failed (#2440)."""
    page = client.get("/").text
    start = page.index("    function updateProgress(data)")
    end = page.index("\n    }\n", start) + 7
    harness = tmp_path / "update.js"
    harness.write_text(
        _UPDATE_HARNESS.replace("__SCRIPT__", page[start:end]).replace(
            "__EVENT__", json.dumps(event)
        ),
        encoding="utf-8",
    )
    done = subprocess.run(
        ["node", str(harness)], capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == expected


#: Runs the progress-stream script of base.html against stubbed browser APIs:
#: the stream drops, then ``/api/run/status`` answers each of ``__STATUSES__``
#: in turn. With ``__REPLACE__``, a newer stream is opened before the polling runs.
_PROGRESS_HARNESS = """
const timers = [];
globalThis.setTimeout = (f) => { timers.push(f); };
const bar = {hidden: false, classList: {
  add() { bar.hidden = true; }, remove() { bar.hidden = false; }}};
globalThis.document = {getElementById: () => bar};
const sources = [];
globalThis.EventSource = class { constructor() { sources.push(this); } close() {} };
const statuses = __STATUSES__;
let fetches = 0;
globalThis.fetch = async () => {
  fetches++;
  const data = statuses.shift();
  if (data === 'down') throw new Error('unreachable');
  return {ok: true, json: async () => data};
};
const TERMINAL_STATUSES = ['done', 'idle'];
const seen = [];
function updateProgress(p) { seen.push(p.current); }
function cancelRunErrorTimer() {}
__SCRIPT__
(async () => {
  let completed = 0;
  connectProgressStream(() => completed++);
  sources[0].onerror();
  if (__REPLACE__) connectProgressStream(() => {});
  for (let i = 0; i < 20 && timers.length; i++) {
    timers.shift()();
    await new Promise(r => setImmediate(r));
  }
  console.log(JSON.stringify({completed, fetches, seen, hidden: bar.hidden}));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
@pytest.mark.parametrize(
    ("statuses", "replace", "expected"),
    [
        pytest.param(
            [{"running": True, "progress": {"current": 3}}, "down", {"running": False}],
            False,
            {"completed": 1, "fetches": 3, "seen": [3], "hidden": True},
            id="polls-until-the-run-ends",
        ),
        pytest.param(
            [{"running": False}],
            True,
            {"completed": 0, "fetches": 0, "seen": [], "hidden": False},
            id="a-newer-stream-stops-it",
        ),
    ],
)
def test_a_dropped_progress_stream_falls_back_to_polling(
    client: TestClient,
    tmp_path: Path,
    statuses: list[Any],
    replace: bool,
    expected: dict[str, Any],
) -> None:
    """A dropped stream still refreshes the page once the run ends (#2206).

    It used to hide the bar and stop there, so a proxy's idle timeout during a
    long run left the page as it was when the run ended.
    """
    page = client.get("/").text
    start = page.index("    let activeEvtSource = null;")
    end = page.index("\n    }\n", page.index("function pollRunUntilOver(")) + 7
    script = (
        _PROGRESS_HARNESS.replace("__STATUSES__", json.dumps(statuses))
        .replace("__REPLACE__", json.dumps(replace))
        .replace("__SCRIPT__", page[start:end])
    )
    harness = tmp_path / "progress.js"
    harness.write_text(script, encoding="utf-8")
    done = subprocess.run(
        ["node", str(harness)], capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == expected


#: Runs base.html's updateCmdPreview against a stubbed fetch whose answers are
#: released by hand, in any order.
_PREVIEW_HARNESS = """
const preview = {textContent: 'initial'};
globalThis.document = {getElementById: (id) => (id === 'cmd-preview' ? preview : null)};
function collectRunOptions() { return {}; }
const pending = [];
globalThis.fetch = () => new Promise((resolve) => pending.push(resolve));
function answer(status, body) {
  return {ok: status < 400, status,
    json: async () => (typeof body === 'string' ? JSON.parse(body) : body)};
}
const settle = () => new Promise((r) => setImmediate(r));
__SCRIPT__
(async () => {
  const seen = {};
  updateCmdPreview();
  updateCmdPreview();
  pending[1](answer(200, {command: 'newer'}));
  await settle();
  pending[0](answer(200, {command: 'older'}));
  await settle();
  seen.outOfOrder = preview.textContent;
  updateCmdPreview();
  pending[2](answer(400, {command: '# no such scenario'}));
  await settle();
  seen.refused = preview.textContent;
  updateCmdPreview();
  pending[3](answer(502, '<html>Bad Gateway</html>'));
  await settle();
  seen.notJson = preview.textContent;
  console.log(JSON.stringify(seen));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_command_preview_shows_the_latest_answer(
    client: TestClient, tmp_path: Path
) -> None:
    """Out-of-order answers leave the newest command; a 400's reason is shown
    as the command's comment, and a non-JSON answer is no unhandled rejection
    (#2215)."""
    page = client.get("/").text
    start = page.index("    let cmdPreviewRequest = 0;")
    end = page.index("\n    }\n", page.index("function updateCmdPreview(")) + 7
    script = _PREVIEW_HARNESS.replace("__SCRIPT__", page[start:end])
    harness = tmp_path / "preview.js"
    harness.write_text(script, encoding="utf-8")
    done = subprocess.run(
        ["node", "--unhandled-rejections=strict", str(harness)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == {
        "outOfOrder": "newer",
        "refused": "# no such scenario",
        "notJson": "Command preview unavailable (HTTP 502)",
    }


def test_the_session_page_links_its_odd_and_comparison(
    client: TestClient, tmp_path: Path
) -> None:
    ref = _session(tmp_path, "10-00-00", [True, False, False, False])
    page = client.get(f"/session/{ref}")
    assert f'href="/session/{ref}/odd"' in page.text
    assert f'href="/compare?s={ref}"' in page.text
    # And the case pages are still the case pages.
    assert client.get(f"/session/{ref}/1").status_code == 200


# ── A job without a result yet is pending, not an error (#2543) ─────────────


def _sweep_session(base: Path, time: str, verdicts: list[bool | None | str]) -> str:
    """A multirun session of one job per verdict, ``ego.speed`` 10, 20, ...:
    ``None`` writes no result (a job still running), ``"bad"`` one that
    cannot be read."""
    for i, verdict in enumerate(verdicts):
        job = base / "multirun" / "2026-01-01" / time / str(i)
        (job / ".hydra").mkdir(parents=True)
        (job / ".hydra" / "overrides.yaml").write_text(
            f"- scenario=s/x\n- ego.speed={10 * (i + 1)}\n"
        )
        (job / "X.trajectory.jsonl").write_text("")
        if verdict == "bad":
            (job / "X_result.json").write_text("{not json")
        elif verdict is not None:
            (job / "X_result.json").write_text(
                json.dumps({"passed": verdict, "message": "", "elapsed_seconds": 1.0})
            )
    return f"multirun/2026-01-01/{time}"


@pytest.mark.parametrize("missing", [None, "bad"])
def test_a_job_without_a_result_is_pending_in_a_comparison(
    tmp_path: Path, missing: str | None
) -> None:
    a = _sweep_session(tmp_path, "10-00-00", [True, True])
    b = _sweep_session(tmp_path, "11-00-00", [True, missing])
    loaded = [
        (ref, results.load_results(tmp_path, *ref.split("/"), metrics=False))
        for ref in (a, b)
    ]
    second = loaded[1][1][1]
    assert second.pending and not second.errored and second.passed is None
    # As the session page counts it.
    items = scanner.load_session(tmp_path, "multirun", "2026-01-01", "11-00-00")
    assert [it.pending for it in items] == [False, True]
    assert results.pending_count(loaded[1][1]) == 1
    comparison = results.compare(loaded)
    # Left out: no regression, and not in the pass rate.
    assert comparison.count("regression") == 0
    assert comparison.totals == [(2, 2), (1, 1)]


def test_a_single_run_without_a_readable_result_is_pending(tmp_path: Path) -> None:
    run = tmp_path / "outputs" / "2026-01-01" / "12-00-00"
    run.mkdir(parents=True)
    (run / "X_result.json").write_text("[]")
    [case] = results.load_results(tmp_path, "single", "2026-01-01", "12-00-00")
    assert case.pending and not case.errored
    [item] = scanner.load_session(tmp_path, "single", "2026-01-01", "12-00-00")
    assert item.pending


def test_the_compare_page_says_a_job_has_no_result_yet(
    client: TestClient, tmp_path: Path
) -> None:
    a = _sweep_session(tmp_path, "10-00-00", [True, True])
    b = _sweep_session(tmp_path, "11-00-00", [True, None])
    page = client.get("/compare", params=[("s", a), ("s", b)])
    assert page.status_code == 200
    assert "1/1 passed" in page.text
    assert "1 pending (no result yet)" in page.text
    assert "pending (not collected)" not in page.text


@pytest.mark.parametrize("missing", ["single", "multirun"])
def test_a_comparison_leaves_out_a_session_that_does_not_exist(
    client: TestClient, tmp_path: Path, missing: str
) -> None:
    """#2602: a ref naming no directory is no session: two of them do not
    make a "0/0 passed" comparison, and one does not join a real session's."""
    gone = [f"{missing}/2026-10-18/01-00-00", f"{missing}/2026-10-18/02-00-00"]
    page = client.get(f"/compare?s={gone[0]}&s={gone[1]}")
    assert page.status_code == 200
    assert 'id="regressions"' not in page.text and "0/0 passed" not in page.text
    ref = _session(tmp_path, "10-00-00", [True, False, False, False])
    page = client.get(f"/compare?s={ref}&s={gone[0]}")
    assert page.status_code == 200
    assert 'id="regressions"' not in page.text and "0/0 passed" not in page.text
