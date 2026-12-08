"""The viewer's batch panel on a ``launcher=flyte`` batch (#3150).

A Flyte batch has a SLURM batch's manifest and submission records, but no
job: its submission record has ``submitted_at`` and never a ``job_id``
(``flyte.prepare.add_submission``). ``ui.slurm_launch.batch_status`` must
not read it as a submission whose sbatch is in flight, nor, 600 s later, as
a stale record whose cases are all missing: its cases are where its tasks'
records say, and the panel offers none of the SLURM-only actions.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from autoware_carla_scenario.flyte.prepare import add_submission
from autoware_carla_scenario.flyte.settings import FlyteSettings
from autoware_carla_scenario.slurm.manifest import (
    SBATCH_IN_FLIGHT_SECONDS,
    BatchLayout,
    write_json,
)
from autoware_carla_scenario.ui import slurm_launch
from autoware_carla_scenario.ui.slurm_case_state import flyte_case_state

from .test_ui_slurm import _manifest_batch
from .test_ui_slurm import client as client  # noqa: F401 - a fixture


def _no_squeue(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Flyte batch has no job: squeue is never asked about it."""

    def squeue_states(job: str) -> Any:
        raise AssertionError(f"squeue asked about {job!r} of a Flyte batch")

    monkeypatch.setattr(slurm_launch, "squeue_states", squeue_states)


def _prepared(root: Path, count: int = 2) -> tuple[BatchLayout, int]:
    """A Flyte batch of *count* cases, one per task, as prepare_batch writes
    it (its manifest, then add_submission)."""
    layout = BatchLayout(root)
    settings = FlyteSettings()
    root.mkdir(parents=True, exist_ok=True)
    write_json(
        layout.manifest,
        {
            "version": 1,
            "scheduler": "flyte",
            "batch_dir": str(root),
            "scenario_names": ["cut_in/left"],
            "launcher": settings.to_dict(),
            "cases": [
                {
                    "index": i,
                    "label": f"cut_in/left#{i + 1}",
                    "scenario": "cut_in/left",
                    "overrides": [],
                    "case_overrides": [],
                    "stem": f"CutInScenario_{i}",
                }
                for i in range(count)
            ],
        },
    )
    index = add_submission(layout, settings, list(range(count)))
    return layout, index


def _age(layout: BatchLayout, index: int, seconds: float) -> None:
    """Make submission *index* recorded *seconds* ago."""
    record = json.loads(layout.submission(index).read_text())
    record["submitted_at"] = time.time() - seconds
    write_json(layout.submission(index), record)


@pytest.mark.parametrize("age", [0.0, SBATCH_IN_FLIGHT_SECONDS + 60.0])
def test_a_flyte_batch_s_cases_are_where_its_task_records_say(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, age: float
) -> None:
    """Neither "sbatch in flight" when just prepared, nor a stale record's
    "missing" cases 11 minutes later while task 0 still runs in its pod."""
    _no_squeue(monkeypatch)
    layout, index = _prepared(tmp_path / "batch")
    assert json.loads(layout.submission(index).read_text()).get("job_id") is None
    write_json(
        layout.task(index, 0),
        {
            "submission": 0,
            "task": 0,
            "state": "running",
            "cases": [0],
            "done": [],
            "current": 0,
        },
    )
    _age(layout, index, age)
    status = slurm_launch.batch_status(layout.batch_dir)
    assert status is not None
    assert status["scheduler"] == "flyte"
    sub = status["submissions"][0]
    assert sub["scheduler"] == "flyte"
    assert not sub["in_flight"] and not sub["sbatch_timed_out"]
    assert "sbatch" not in (sub["note"] or "") and "stale" not in (sub["note"] or "")
    assert "Flyte" in sub["note"]
    assert not sub["squeue_unavailable"]
    assert [t["state"] for t in sub["tasks"]] == ["running", "not started"]
    # Running: task 0 runs and task 1 is still to start.
    assert sub["active"] and status["active"]
    cases = status["cases"]
    assert [c["state"] for c in cases] == ["running", "pending"]
    assert cases[0]["message"] == "task 0 of Flyte submission 0: running"
    assert cases[1]["message"] == "task 1 of Flyte submission 0: not started"
    for case in cases:
        assert "job" not in case["message"] and "sbatch" not in case["message"]


def test_an_ended_flyte_batch_s_unrecorded_case_is_missing_with_its_task_s_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_squeue(monkeypatch)
    layout, index = _prepared(tmp_path / "batch")
    _age(layout, index, SBATCH_IN_FLIGHT_SECONDS + 60.0)
    write_json(layout.task(index, 0), {"state": "done", "done": [0]})
    write_json(
        layout.task(index, 1),
        {"state": "failed", "error": "CARLA did not start", "done": []},
    )
    status = slurm_launch.batch_status(layout.batch_dir)
    assert status is not None
    # Task 0 is done, but case 0 left no result.
    assert [c["state"] for c in status["cases"]] == ["missing", "missing"]
    assert status["cases"][0]["message"] == (
        "no result: task 0 of Flyte submission 0 done"
    )
    assert status["cases"][1]["message"] == (
        "no result: task 1 of Flyte submission 0 failed: CARLA did not start"
    )
    assert not status["active"]


def test_a_flyte_batch_s_recorded_cases_and_its_page(
    client: TestClient,  # noqa: F811 - the fixture
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The viewer's batch of four as a Flyte workflow left it: #0-#2
    recorded, #3's task 1 running it. Its API names the scheduler, and the
    page hides resubmit and cancel for it."""
    _no_squeue(monkeypatch)
    batch = _manifest_batch(tmp_path)
    root = batch / "slurm"
    manifest = json.loads((root / "manifest.json").read_text())
    manifest["scheduler"] = "flyte"
    manifest["launcher"] = {"type": "flyte"}
    (root / "manifest.json").write_text(json.dumps(manifest))
    (root / "submissions" / "0.json").write_text(
        json.dumps(
            {
                "index": 0,
                "scheduler": "flyte",
                "submitted_at": time.time() - SBATCH_IN_FLIGHT_SECONDS - 60,
                "cases": [0, 1, 2, 3],
                "chunks": [[0, 1], [2, 3]],
            }
        )
    )
    (root / "tasks" / "0-0.json").write_text(
        json.dumps({"state": "done", "done": [0, 1]})
    )
    (root / "tasks" / "0-1.json").write_text(
        json.dumps({"state": "running", "done": [2], "current": 3})
    )
    response = client.get("/api/slurm/2026-10-19/12-00-00/status")
    assert response.status_code == 200
    status = response.json()
    assert status["scheduler"] == "flyte"
    assert [c["state"] for c in status["cases"]] == [
        "passed",
        "failed",
        "errored",
        "running",
    ]
    assert status["active"]
    page = client.get("/session/batch/2026-10-19/12-00-00").text
    # Hidden as the page is rendered, not only once /status answers.
    assert '<span id="slurm-title">Flyte</span>' in page
    assert _action_classes(page) == {
        "resubmit": "slurm-btn slurm-only hidden",
        "collect": "slurm-btn",
        "cancel": "slurm-btn slurm-only hidden",
    }
    assert "st.scheduler === 'flyte'" in page
    assert "classList.toggle('hidden', flyte)" in page
    # A SLURM batch's page keeps them.
    _manifest_batch(tmp_path, "13-00-00")
    page = client.get("/session/batch/2026-10-19/13-00-00").text
    assert '<span id="slurm-title">SLURM</span>' in page
    assert _action_classes(page) == {
        "resubmit": "slurm-btn slurm-only",
        "collect": "slurm-btn",
        "cancel": "slurm-btn slurm-only",
    }


def _action_classes(page: str) -> dict[str, str]:
    """The SLURM panel's buttons, each action's classes but for its look."""
    import re

    found: dict[str, str] = {}
    for match in re.finditer(r'data-slurm-action="(\w+)"[^>]*class="([^"]*)"', page):
        found[match.group(1)] = " ".join(
            c for c in match.group(2).split() if c.startswith("slurm") or c == "hidden"
        )
    return found


def test_a_submission_record_naming_flyte_is_followed_as_flyte(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The submission record's ``scheduler`` is a signal of its own, as
    ``flyte.prepare.is_flyte_batch`` reads it."""
    _no_squeue(monkeypatch)
    layout, index = _prepared(tmp_path / "batch", count=1)
    manifest = json.loads(layout.manifest.read_text())
    del manifest["scheduler"]
    write_json(layout.manifest, manifest)
    _age(layout, index, SBATCH_IN_FLIGHT_SECONDS + 60.0)
    status = slurm_launch.batch_status(layout.batch_dir)
    assert status is not None
    assert status["scheduler"] == "flyte"
    assert status["cases"][0]["state"] == "pending"
    assert status["active"]


def test_a_slurm_batch_names_slurm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(slurm_launch, "squeue_states", lambda job: {})
    status = slurm_launch.batch_status(_manifest_batch(tmp_path))
    assert status is not None
    assert status["scheduler"] == "slurm"
    assert status["submissions"][0]["scheduler"] == "slurm"
    assert [c["state"] for c in status["cases"]] == [
        "passed",
        "failed",
        "errored",
        "missing",
    ]


def test_an_earlier_flyte_submission_s_unstarted_task_keeps_no_batch_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A task of an earlier submission that never started is one the
    workflow will not run (scenario-flyte resubmit's rule)."""
    _no_squeue(monkeypatch)
    layout, first = _prepared(tmp_path / "batch")
    write_json(layout.task(first, 0), {"state": "done", "done": [0]})
    second = add_submission(layout, FlyteSettings(), [1])
    write_json(layout.task(second, 0), {"state": "failed", "done": []})
    status = slurm_launch.batch_status(layout.batch_dir)
    assert status is not None
    assert [s["active"] for s in status["submissions"]] == [False, False]
    assert not status["active"]
    assert status["cases"][1]["message"] == (
        "no result: task 0 of Flyte submission 1 failed"
    )


@pytest.mark.parametrize(
    "chunks",
    [5, True, None, "ab", {"a": [0]}, [3], [[0], "x"], [[0], None]],
    ids=repr,
)
def test_a_flyte_record_with_malformed_chunks_breaks_nothing(
    client: TestClient,  # noqa: F811 - the fixture
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    chunks: Any,
) -> None:
    """#2767: one bad record does not break the panel -- no error, so no
    "status unavailable" for ever -- nor makes up tasks that never start,
    which would keep the batch "running" for ever."""
    _no_squeue(monkeypatch)
    batch = _manifest_batch(tmp_path)
    root = batch / "slurm"
    manifest = json.loads((root / "manifest.json").read_text())
    manifest["scheduler"] = "flyte"
    (root / "manifest.json").write_text(json.dumps(manifest))
    (root / "submissions" / "0.json").write_text(
        json.dumps(
            {
                "index": 0,
                "scheduler": "flyte",
                "submitted_at": time.time(),
                "cases": [0, 1, 2, 3],
                "chunks": chunks,
            }
        )
    )
    (root / "tasks" / "0-1.json").unlink()
    response = client.get("/api/slurm/2026-10-19/12-00-00/status")
    assert response.status_code == 200
    status = response.json()
    sub = status["submissions"][0]
    # Only the tasks task_chunks() gives, as for a SLURM batch: one per item
    # of a list (an item that is no list runs no case), none else. None has
    # started, so the batch is still to run when it has one.
    tasks = len(chunks) if isinstance(chunks, list) else 0
    assert [t["task"] for t in sub["tasks"]] == list(range(tasks))
    assert status["active"] is (tasks > 0)


def test_a_case_of_an_earlier_submission_never_started_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``scenario-flyte resubmit --cases 0`` while case 1's task never
    started: the workflow runs the new submission only, so case 1 is
    missing, as collect counts it, not pending for ever while the batch
    reads ended."""
    _no_squeue(monkeypatch)
    layout, first = _prepared(tmp_path / "batch")
    second = add_submission(layout, FlyteSettings(), [0])
    write_json(layout.task(second, 0), {"state": "running", "current": 0})
    status = slurm_launch.batch_status(layout.batch_dir)
    assert status is not None
    assert [c["state"] for c in status["cases"]] == ["running", "missing"]
    assert status["cases"][1]["message"] == (
        f"no result: task 1 of Flyte submission {first} never started, and a "
        "later submission is the one the workflow runs"
    )
    write_json(layout.task(second, 0), {"state": "done", "done": [0]})
    status = slurm_launch.batch_status(layout.batch_dir)
    assert status is not None
    assert not status["active"]
    assert [c["state"] for c in status["cases"]] == ["missing", "missing"]


def test_case_states_take_the_submissions_batch_status_listed(
    tmp_path: Path,
) -> None:
    """A resubmit recorded between batch_status's listing and the cases'
    does not make submission 0 an earlier one for the cases alone: they
    take the submissions batch_status listed."""
    layout, first = _prepared(tmp_path / "batch")
    manifest = layout.read_manifest()
    add_submission(layout, FlyteSettings(), [0])  # recorded since
    states = slurm_launch._case_states(
        layout, manifest, {first: {}}, frozenset({first}), [first]
    )
    assert [c.state for c in states] == ["pending", "pending"]


def test_the_batch_s_scheduler_is_its_first_record_s_as_the_clis_read_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """flyte.prepare.is_flyte_batch reads the first submission's record: a
    later record naming flyte makes that submission a Flyte one, not the
    batch."""
    _no_squeue(monkeypatch)
    layout, first = _prepared(tmp_path / "batch", count=1)
    manifest = json.loads(layout.manifest.read_text())
    del manifest["scheduler"]
    write_json(layout.manifest, manifest)
    record = json.loads(layout.submission(first).read_text())
    del record["scheduler"]
    record["submitted_at"] = time.time()
    write_json(layout.submission(first), record)
    add_submission(layout, FlyteSettings(), [0])
    status = slurm_launch.batch_status(layout.batch_dir)
    assert status is not None
    assert status["scheduler"] == "slurm"
    assert [s["scheduler"] for s in status["submissions"]] == ["slurm", "flyte"]


@pytest.mark.parametrize(
    ("started", "ended", "at_case", "state", "want"),
    [
        (
            False,
            False,
            False,
            "",
            ("pending", "task 2 of Flyte submission 1: not started"),
        ),
        (
            True,
            False,
            True,
            "running",
            ("running", "task 2 of Flyte submission 1: running"),
        ),
        (
            True,
            False,
            False,
            "running",
            ("pending", "task 2 of Flyte submission 1: running"),
        ),
        (
            True,
            True,
            False,
            "cancelled",
            ("missing", "no result: task 2 of Flyte submission 1 cancelled"),
        ),
    ],
)
def test_flyte_case_state(
    started: bool, ended: bool, at_case: bool, state: str, want: tuple[str, str]
) -> None:
    assert flyte_case_state(1, 2, started, ended, at_case, state, None) == want
    # Of an earlier submission, a task never started is missing; the rest
    # read the same.
    earlier = flyte_case_state(1, 2, started, ended, at_case, state, None, False)
    if started:
        assert earlier == want
    else:
        assert earlier[0] == "missing" and "never started" in earlier[1]
