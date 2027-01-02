"""Runs of imported T4Scenes as executed Scenes (authoring/t4scene_runs.py)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
from t4scene import T4Scene
from t4scene.protobuf import MapResourceStore, t4_scene_pb2

from autoware_carla_scenario.authoring.document_cli import main
from autoware_carla_scenario.authoring.t4scene_import import SceneCase, import_t4_scene
from autoware_carla_scenario.authoring.t4scene_runs import T4SceneRunError, export_runs

from .test_t4_scene import _map_record, _state, _tick, _write_log
from .test_t4scene_import import FRONT, LENGTH, ORIGIN, ROWS, STEP_NS, T0, _write

START = 5
EPISODE = (f"episode_start_ns:{T0 + START * STEP_NS}",)
#: The run's vehicle, shorter than the recorded one and off its box's middle.
EGO = {
    "type": "actor",
    "id": 1,
    "type_id": "vehicle.mini.cooper",
    "role": "ego",
    "extent": [2.0, 0.9, 0.7],
    "center": [0.1, 0.0, 0.7],
}


def _actor(actor_id: int, role: str) -> dict[str, Any]:
    return {**EGO, "id": actor_id, "role": role, "center": [0.0, 0.0, 0.0]}


def _run(
    directory: Path,
    *,
    rows: int = 11,
    ego_ahead: float = 0.0,
    car_ahead: float = 0.0,
    tracks: bool = True,
    verdict: str = "passed",
) -> Path:
    """A run from row START on: an ego at 8 m/s, not the recorded 10, the
    recorded car and walker, a car of its own, and a replayed one kept out of
    sight."""
    ahead = FRONT - LENGTH / 2
    track = (lambda name: {"track": name}) if tracks else (lambda name: {})
    records: list[dict[str, Any]] = [
        EGO,
        {"type": "rear_axle", "id": 1, "offset": -1.2},
        _actor(10, "replay1"),
        _actor(11, "replay2"),
        _actor(12, "npc1"),
    ]
    for actor_id, role, name in ((10, "replay1", "car"), (11, "replay2", "walker")):
        records.append(
            {
                "type": "spawn",
                "frame": 100,
                "t": 0.0,
                "label": "recorded_traffic",
                "entity": role,
                "id": actor_id,
                **track(name),
            }
        )
    for tick in range(2 * rows - 1):
        row = START + tick / 2
        # CARLA's y and yaw are the map's, flipped; the box's middle is 0.1 m
        # ahead of the actor's origin.
        middle = 20.0 + START + 0.8 * (row - START) + ahead * math.cos(0.02) + ego_ahead
        hidden = _state(11, 90.0, 5.0 - 0.2 * row)
        if row >= START + 8:
            hidden[3] = -500.0
        records.append(
            _tick(
                100 + tick,
                _state(
                    1,
                    middle - 0.1 * math.cos(0.02),
                    -(0.5 + (ahead - 0.1) * math.sin(0.02)),
                    math.degrees(-0.02),
                    vx=8.0,
                ),
                _state(10, 60.0 + 0.5 * row + car_ahead, 0.0, vx=5.0),
                hidden,
                _state(12, 150.0, 0.0),
            )
        )
    directory.mkdir(parents=True)
    _write_log(
        directory / "Run.trajectory.jsonl",
        *records,
        map_record=_map_record((0.0, 0.0), 0.0),
    )
    (directory / "Run_result.json").write_text(json.dumps({"verdict": verdict}))
    return directory


def _setup(
    tmp_path: Path,
    tags: tuple[str, ...] = EPISODE,
    rows: Optional[Any] = None,
    mode: Optional[str] = None,
) -> tuple[Path, Path]:
    """The recorded dataset's index, and the scenario imported from it."""
    path = _write(tmp_path / "data", tags=tags)
    import_t4_scene(SceneCase(path, rows, mode), tmp_path / "scenario")
    return tmp_path / "data" / "index.json", tmp_path / "scenario"


def _read(dataset: Path) -> tuple[T4Scene, dict[str, Any]]:
    """The one Scene of *dataset*, with its map, and its index."""
    index = json.loads((dataset / "index.json").read_text())
    (sample,) = index["samples"]
    payload = (dataset / sample["path"]).read_bytes()
    assert hashlib.sha256(payload).hexdigest() == sample["sha256"]
    store = MapResourceStore()
    for name in index["maps"].values():
        store.register(
            t4_scene_pb2.MapResource.FromString((dataset / name).read_bytes())
        )
    message = t4_scene_pb2.T4Scene.FromString(payload)
    return T4Scene.from_proto(message, map_resources=store), index


def _users(scene: T4Scene, row: int) -> dict[Optional[str], np.ndarray]:
    """Where each road user is on *row*, in the map."""
    assert scene.annotations is not None
    boxes, offsets = scene.annotations.values.boxes, scene.annotations.box_offsets
    assert boxes is not None and offsets is not None and boxes.track_ids is not None
    return {
        boxes.track_ids[i]: (ORIGIN @ [*np.asarray(boxes.positions[i]), 1.0])[:3]
        for i in range(offsets[row], offsets[row + 1])
    }


def test_a_run_by_the_ego_s_place_may_have_the_others_elsewhere(
    tmp_path: Path,
) -> None:
    """Farther than a run by the clock may: they waited for its ego."""
    index, scenario = _setup(tmp_path, mode="reproducer")
    run = _run(tmp_path / "run", car_ahead=-3.0)
    export_runs(index, [(scenario, run)], tmp_path / "executed")
    scene, _ = _read(tmp_path / "executed")
    car = _users(scene, START + 4)["car"]
    assert car[0] == pytest.approx(60.0 + 0.5 * (START + 4) - 3.0)


def test_a_run_longer_than_the_recording_says_what_is_left_out(
    tmp_path: Path,
) -> None:
    index, scenario = _setup(tmp_path, mode="reproducer")
    run = _run(tmp_path / "run", rows=ROWS - START + 7)
    report = export_runs(index, [(scenario, run)], tmp_path / "executed")
    assert report[str(scenario)]["rows"] == ROWS
    assert report[str(scenario)]["rows_left_out"] == 7


def test_a_run_is_the_recorded_scene_with_its_own_drive(tmp_path: Path) -> None:
    index, scenario = _setup(tmp_path)
    report = export_runs(
        index, [(scenario, _run(tmp_path / "run"))], tmp_path / "executed"
    )
    assert report[str(scenario)] == {
        "scene_id": "drive/0-1",
        "rows": START + 11,
        "recorded_rows": ROWS,
        "start_row": START,
        "simulator_result": "passed",
    }
    scene, written = _read(tmp_path / "executed")
    recorded = T4Scene.from_proto(
        t4_scene_pb2.T4Scene.FromString(
            (tmp_path / "data/scenes/scene.pb").read_bytes()
        )
    )
    # What an evaluator checks a run belongs to its recording by.
    assert scene.scene_metadata.scene_id == "drive/0-1"
    assert scene.scene_metadata.recording_id == "drive"
    assert scene.scene_metadata.tags == (*EPISODE, "simulator_result:passed")
    np.testing.assert_array_equal(scene.timestamps_ns, recorded.timestamps_ns[:16])
    np.testing.assert_array_equal(scene.global_origin_3d, recorded.global_origin_3d)
    assert scene.ego is not None and recorded.ego is not None
    assert scene.ego.shape == recorded.ego.shape
    sample = written["samples"][0]
    assert sample["end_time_ns"] == T0 + 15 * STEP_NS + 1
    assert list(written["maps"]) == [sample["map_id"]]

    # The recorded ego up to the row it starts on, then the run's: slower.
    poses = ORIGIN @ np.asarray(scene.ego.poses_3d)
    np.testing.assert_allclose(poses[: START + 1, 0, 3], 20.0 + np.arange(START + 1))
    # Its base_link is as far behind the run's middle as the recorded one's.
    np.testing.assert_allclose(
        poses[START + 1 :, 0, 3], 25.0 + 0.8 * np.arange(1, 11), atol=1e-3
    )
    np.testing.assert_allclose(poses[:, 1, 3], 0.5, atol=1e-3)
    assert scene.ego.velocities_3d is not None
    velocity = ORIGIN[:3, :3] @ np.asarray(scene.ego.velocities_3d[-1])
    np.testing.assert_allclose(velocity, [8.0, 0.0, 0.0], atol=1e-6)


def test_the_road_users_are_the_recorded_ones_where_the_run_had_them(
    tmp_path: Path,
) -> None:
    index, scenario = _setup(tmp_path)
    run = _run(tmp_path / "run", car_ahead=0.2)
    export_runs(index, [(scenario, run)], tmp_path / "executed")
    scene, _ = _read(tmp_path / "executed")
    assert set(_users(scene, START)) == {"car", "walker"}
    later = _users(scene, START + 4)
    assert set(later) == {"car", "walker", "actor-12"}
    assert later["car"][0] == pytest.approx(60.0 + 0.5 * 9 + 0.2)
    assert later["walker"][1] == pytest.approx(-5.0 + 0.2 * 9)
    # Put out of sight by the replay: not there.
    assert set(_users(scene, START + 9)) == {"car", "actor-12"}
    assert scene.annotations is not None
    boxes = scene.annotations.values.boxes
    assert boxes is not None and boxes.track_ids is not None
    sizes = {
        track: tuple(np.asarray(boxes.dimensions)[i])
        for i, track in enumerate(boxes.track_ids)
    }
    assert sizes["car"] == (4.0, 1.8, 1.5)  # the recorded size, not the blueprint's


@pytest.mark.parametrize(
    ("verdict", "tag"),
    [("passed", "passed"), ("failed", "failure"), ("invalid", "error")],
)
def test_the_run_s_verdict_is_a_tag(tmp_path: Path, verdict: str, tag: str) -> None:
    index, scenario = _setup(tmp_path)
    run = _run(tmp_path / "run", rows=3, verdict=verdict)
    export_runs(index, [(scenario, run)], tmp_path / "executed")
    scene, _ = _read(tmp_path / "executed")
    assert f"simulator_result:{tag}" in scene.scene_metadata.tags
    assert len(scene.timestamps_ns) == START + 3  # it ended early


def test_a_run_past_the_recording_s_end_is_cut_there(tmp_path: Path) -> None:
    index, scenario = _setup(tmp_path)
    run = _run(tmp_path / "run", rows=ROWS)
    export_runs(index, [(scenario, run)], tmp_path / "executed")
    assert len(_read(tmp_path / "executed")[0].timestamps_ns) == ROWS


@pytest.mark.parametrize(
    ("run", "message"),
    [
        ({"ego_ahead": 1.0}, "starts 1.00 m from the recorded one on row 5"),
        ({"car_ahead": 2.0}, "2.0 m from the recorded ones"),
        ({"tracks": False}, "does not say which recorded road user"),
        ({"rows": 1}, "no two rows"),
    ],
)
def test_a_run_of_something_else_is_refused(
    tmp_path: Path, run: dict[str, Any], message: str
) -> None:
    index, scenario = _setup(tmp_path)
    with pytest.raises(T4SceneRunError, match=message):
        export_runs(
            index, [(scenario, _run(tmp_path / "run", **run))], tmp_path / "executed"
        )
    assert not (tmp_path / "executed/index.json").exists()


def test_a_run_that_missed_the_episode_s_start_is_refused(tmp_path: Path) -> None:
    """Its first rows would be the recorded driver's, judged as the run's."""
    early = (f"episode_start_ns:{T0 + 2 * STEP_NS}",)
    index, scenario = _setup(tmp_path, early, rows=(START, 10))
    with pytest.raises(T4SceneRunError, match="started on row 5 and its episode on"):
        export_runs(index, [(scenario, _run(tmp_path / "run"))], tmp_path / "executed")


def test_the_command_writes_what_it_can(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    index, scenario = _setup(tmp_path)
    run = _run(tmp_path / "run")
    again = tmp_path / "again"
    again.mkdir()
    (again / "source.json").write_bytes((scenario / "source.json").read_bytes())
    out = tmp_path / "executed"
    args = ["export-t4scene-runs", "--recorded", str(index), "-o", str(out)]
    args += ["--run", str(scenario), str(run), "--run", str(again), str(run)]
    assert main(args) == 1
    said = capsys.readouterr()
    assert "Wrote 1 of 2 runs" in said.out
    assert "another run of Scene 'drive/0-1'" in said.err
    assert len(json.loads((out / "index.json").read_text())["samples"]) == 1
    # Never over another dataset.
    assert main(args) == 1
    assert "not an empty directory" in capsys.readouterr().err
