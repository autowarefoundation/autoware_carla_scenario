"""A file on disk the viewer does not expect is no 500 (#2767).

* A lone surrogate in a result (``"\\udce9"``, as ``json.dumps`` writes a
  string of a name that is not UTF-8) or a file name that is not UTF-8 is
  shown with U+FFFD; the file is still found by its name.
* A SLURM manifest whose case index or stem makes a file name longer than
  NAME_MAX is read as no manifest, or the stem as no stem, and a path the
  system cannot look at is no case's file (``own_file``).
* A batch case label numbered past int()'s digit limit does not break
  ``/compare``.
* A task status whose ``done``, or a submission whose ``cases``, is not a
  list counts none in the SLURM status; ``chunks`` that are not a list are
  no tasks, a chunk that is not a list a task that runs no case, and a
  chunk's item that is not an index no case.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from autoware_carla_scenario.slurm.manifest import MANIFEST_VERSIONS
from autoware_carla_scenario.ui import app as app_module
from autoware_carla_scenario.ui import case_paths, cases, scanner

DATE = "2026-11-07"
TIME = "12-00-00"
OTHER = "13-00-00"


@pytest.fixture
def base(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.setattr(app_module, "BASE_PATH", tmp_path)
    monkeypatch.setenv("VIEWER_CACHE_DIR", str(tmp_path / "cache"))
    scanner.clear_cache()
    yield tmp_path
    scanner.clear_cache()


@pytest.fixture
def client() -> TestClient:
    # Raises what the app raises: a 500 fails the test with its cause.
    return TestClient(app_module.app, base_url="http://127.0.0.1")


# ── A lone surrogate ────────────────────────────────────────────────────────


def test_a_lone_surrogate_in_a_result_is_shown_replaced(
    base: Path, client: TestClient
) -> None:
    run = base / "outputs" / DATE / TIME
    run.mkdir(parents=True)
    (run / "X_result.json").write_text(
        '{"passed": true, "scenario": "a\\udce9", "message": "m"}'
    )
    page = client.get("/")
    assert page.status_code == 200
    assert "a�" in page.text
    assert client.get(f"/session/single/{DATE}/{TIME}").status_code == 200
    assert client.get(f"/session/single/{DATE}/{TIME}/0").status_code == 200


def test_read_json_replaces_lone_surrogates_in_keys_and_values(
    tmp_path: Path,
) -> None:
    path = tmp_path / "doc.json"
    path.write_text('{"k\\udce9": ["v\\uDCE9", {"n": "\\ud83d\\ude00"}], "x": 1}')
    assert cases._read_json(path) == {
        "k�": ["v�", {"n": "\U0001f600"}],
        "x": 1,
    }


def _bytes_file(directory: Path, name: bytes, text: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with open(os.fsencode(directory) + b"/" + name, "w", encoding="utf-8") as f:
        f.write(text)


def test_a_file_name_not_utf8_is_shown_replaced_and_still_found(
    base: Path, client: TestClient
) -> None:
    result = json.dumps({"passed": True, "elapsed_seconds": 1.0})
    _bytes_file(base / "outputs" / DATE / TIME, b"Caf\xe9_result.json", result)
    _bytes_file(base / "multirun" / DATE / TIME / "0", b"Caf\xe9_result.json", result)
    page = client.get("/")
    assert page.status_code == 200
    assert "Caf�" in page.text
    for url in (
        f"/session/single/{DATE}/{TIME}",
        f"/session/single/{DATE}/{TIME}/0",
        f"/session/multirun/{DATE}/{TIME}",
        f"/session/multirun/{DATE}/{TIME}/0",
        f"/session/multirun/{DATE}/{TIME}/odd",
        f"/compare?s=multirun/{DATE}/{TIME}&s=single/{DATE}/{TIME}",
    ):
        assert client.get(url).status_code == 200, url
    # The stem a path is built with is the name as read: the result is found.
    files = cases.case_files(base, "single", DATE, TIME, 0)
    assert files is not None
    assert files.result.is_file()
    assert case_paths.display_text(files.stem) == "Caf�"


# ── A SLURM manifest naming files longer than NAME_MAX ──────────────────────


def _slurm_batch(base: Path, case_list: list[Any], time: str = TIME) -> Path:
    batch = base / "outputs" / DATE / time
    for name in ("results", "submissions", "tasks"):
        (batch / "slurm" / name).mkdir(parents=True)
    (batch / "slurm" / "manifest.json").write_text(
        json.dumps({"version": max(MANIFEST_VERSIONS), "cases": case_list})
    )
    return batch


def test_a_case_index_too_large_is_no_manifest(base: Path, client: TestClient) -> None:
    _slurm_batch(base, [{"index": 10**300, "label": "a/b"}])
    assert client.get("/").status_code == 200
    assert client.get(f"/session/batch/{DATE}/{TIME}").status_code == 404
    assert client.get(f"/session/batch/{DATE}/{TIME}/0").status_code == 404
    assert client.get(f"/session/batch/{DATE}/{TIME}/odd").status_code == 404


def test_the_largest_case_index_is_read(base: Path) -> None:
    batch = _slurm_batch(base, [{"index": case_paths.MAX_INDEX, "label": "a/b"}])
    assert cases._manifest_cases(batch) is not None
    (batch / "slurm" / "manifest.json").write_text(
        json.dumps({"cases": [{"index": case_paths.MAX_INDEX + 1, "label": "a/b"}]})
    )
    assert cases._manifest_cases(batch) is None


def test_a_stem_too_long_for_its_files_is_not_used(
    base: Path, client: TestClient
) -> None:
    batch = _slurm_batch(base, [{"index": 0, "label": "a/b", "stem": "S" * 250}])
    assert cases._manifest_stems(batch, 1) is None
    for url in (
        "/",
        f"/session/batch/{DATE}/{TIME}",
        f"/session/batch/{DATE}/{TIME}/0",
        f"/session/batch/{DATE}/{TIME}/odd",
        f"/compare/runs?run=batch/{DATE}/{TIME}/0",
    ):
        assert client.get(url).status_code == 200, url
    response = client.post(f"/api/recording/batch/{DATE}/{TIME}/0")
    assert response.status_code == 404


def test_a_path_too_long_to_look_at_is_no_own_file(tmp_path: Path) -> None:
    assert case_paths.own_file(tmp_path / ("x" * 300)) is False


# ── A case label numbered past int()'s limit ────────────────────────────────


def test_a_case_label_with_too_many_digits_does_not_break_compare(
    base: Path, client: TestClient
) -> None:
    for time in (TIME, OTHER):
        batch = base / "outputs" / DATE / time
        batch.mkdir(parents=True)
        (batch / "batch_results.json").write_text(
            json.dumps(
                [
                    {"scenario": "a/b#" + "1" * 5000, "passed": True},
                    {"scenario": "a/b#2", "passed": True},
                ]
            )
        )
    url = f"/compare?s=batch/{DATE}/{TIME}&s=batch/{DATE}/{OTHER}"
    assert client.get(url).status_code == 200


# ── A task status or submission of another shape ────────────────────────────


def test_done_and_cases_that_are_not_lists_count_none(
    base: Path, client: TestClient
) -> None:
    batch = _slurm_batch(base, [{"index": 0, "label": "a/b"}])
    (batch / "slurm" / "submissions" / "0.json").write_text(
        json.dumps({"index": 0, "cases": 5, "chunks": [[0]], "job_id": None})
    )
    (batch / "slurm" / "tasks" / "0-0.json").write_text(
        json.dumps({"state": "running", "done": 5})
    )
    response = client.get(f"/api/slurm/{DATE}/{TIME}/status")
    assert response.status_code == 200
    (submission,) = response.json()["submissions"]
    assert submission["cases"] == 0
    assert submission["tasks"][0]["done"] == 0
    assert client.get(f"/session/batch/{DATE}/{TIME}").status_code == 200


@pytest.mark.parametrize(
    ("chunks", "tasks"),
    [
        (5, []),
        ({"0": [0]}, []),
        ([5, [0]], [[], [0]]),
        ([["a", None, 0]], [["a", None, 0]]),
    ],
    ids=["number", "object", "chunk-not-a-list", "item-not-an-index"],
)
def test_chunks_that_are_not_lists_are_no_tasks(
    base: Path, client: TestClient, chunks: Any, tasks: list[Any]
) -> None:
    batch = _slurm_batch(base, [{"index": 0, "label": "a/b"}])
    (batch / "slurm" / "submissions" / "0.json").write_text(
        json.dumps({"index": 0, "cases": [0], "chunks": chunks, "job_id": None})
    )
    response = client.get(f"/api/slurm/{DATE}/{TIME}/status")
    assert response.status_code == 200
    (submission,) = response.json()["submissions"]
    assert [task["cases"] for task in submission["tasks"]] == tasks
    assert client.get(f"/session/batch/{DATE}/{TIME}").status_code == 200
