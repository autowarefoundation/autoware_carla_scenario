"""The Scenario Editor's preview run (``authoring/preview.py``, #3570).

The browser runs it on Pyodide (``server.backend=in_process``); here it runs
on mini-carla, as CI's comparison of the two does.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from autoware_carla_scenario import registry
from autoware_carla_scenario.authoring import preview
from autoware_carla_scenario.authoring.persistence import dump_document_yaml
from autoware_carla_scenario.authoring.starter import new_document
from autoware_carla_scenario.carla_release import MINI_CARLA_CLIENT_REF
from autoware_carla_scenario.examples.run import client_environment

REPO = Path(__file__).resolve().parents[3]


def test_the_run_drives_the_ego_with_the_stl_driver_and_records_it(
    tmp_path: Path,
) -> None:
    doc = new_document()
    overrides = preview.preview_overrides(
        doc,
        tmp_path,
        backend="in_process",
        xodr_path="/maps/a.xodr",
        lanelet2_path="/maps/a.osm",
        extra=["seed=3"],
    )
    assert overrides[0] == f"scenario={doc.id}"
    assert "server.backend=in_process" in overrides
    assert "ego.entity=carla_driver" in overrides
    assert f"driver.policy={preview.PREVIEW_POLICY}" in overrides
    assert "driver.transport=direct" in overrides
    assert "driver.cameras=[]" in overrides
    assert "rerun.enabled=true" in overrides
    assert f"hydra.run.dir={tmp_path}" in overrides
    assert overrides[-3:] == [
        "map.xodr_path=/maps/a.xodr",
        "map.lanelet2_path=/maps/a.osm",
        "seed=3",
    ]


def test_the_policy_is_the_stl_drivers() -> None:
    module, _, name = preview.PREVIEW_POLICY.partition(":")
    pytest.importorskip(module)
    assert hasattr(sys.modules[module], name)


def test_the_document_is_registered_as_an_exported_package_registers_it(
    tmp_path: Path,
) -> None:
    doc = new_document()
    try:
        preview._register(doc, tmp_path / "conf")
        assert (tmp_path / "conf" / "scenario" / f"{doc.id}.yaml").is_file()
        assert registry.get_scenario_builder(doc.id) is not None
        assert registry.get_scenario_document(doc.id) == doc
    finally:
        registry.unregister_scenario(doc.id)
        registry.unregister_conf_dir(tmp_path / "conf")


def test_the_outputs_are_read_from_the_run_directory(tmp_path: Path) -> None:
    (tmp_path / "S.rrd").write_bytes(b"RRD")
    (tmp_path / "S.trajectory.jsonl").write_text("{}\n")
    (tmp_path / "S_result.json").write_text(
        json.dumps({"passed": True, "message": "ok", "condition_statuses": []})
    )
    result = preview._outputs(tmp_path, 0)
    assert result.recording == str(tmp_path / "S.rrd")
    assert result.trajectory == str(tmp_path / "S.trajectory.jsonl")
    assert result.result == {"passed": True, "message": "ok", "condition_statuses": []}
    assert result.files == ["S.rrd", "S.trajectory.jsonl", "S_result.json"]
    assert json.loads(result.to_json())["exit_status"] == 0


def test_a_run_that_wrote_nothing_has_no_result(tmp_path: Path) -> None:
    result = preview._outputs(tmp_path, 1)
    assert (result.recording, result.trajectory, result.result) == (None, None, None)


@pytest.mark.slow
def test_the_starter_runs_on_mini_carla_and_leaves_a_recording(
    tmp_path: Path,
) -> None:
    pytest.importorskip("stl_driver")
    pytest.importorskip("autoware_carla_scenario_rerun")
    doc_path = tmp_path / "doc.yaml"
    doc_path.write_text(dump_document_yaml(new_document()), encoding="utf-8")
    # mini-carla speaks LibCarla ue58-dev's RPC: the client is chosen before
    # typesafe_carla is imported, so the run is a process of its own, without
    # the TYPESAFE_CARLA_LIB this process's import set.
    env = client_environment(MINI_CARLA_CLIENT_REF)
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "autoware_carla_scenario.authoring.preview",
            str(doc_path),
            "-o",
            str(tmp_path / "run"),
            "--xodr",
            str(REPO / "data" / "nishishinjuku_carla.xodr"),
            "--osm",
            str(REPO / "data" / "nishishinjuku.osm"),
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        timeout=600,
        check=False,
    )
    result = json.loads(done.stdout.strip().splitlines()[-1])
    assert result["result"] is not None, done.stderr[-4000:]
    assert result["recording"] and Path(result["recording"]).stat().st_size > 0
    assert result["result"]["condition_statuses"]
