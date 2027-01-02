"""A T4Scene as a scenario (authoring/t4scene_import.py)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
from t4scene import T4Scene
from t4scene.data.map import MapData
from t4scene.protobuf import MapResourceStore

from autoware_carla_scenario.authoring.document_cli import main
from autoware_carla_scenario.authoring.models import ScenarioDocument
from autoware_carla_scenario.authoring.persistence import load_document
from autoware_carla_scenario.authoring.preview import preview_policy_settings
from autoware_carla_scenario.authoring.t4scene_import import (
    SceneCase,
    T4SceneImportError,
    _shown,
    import_t4_scene,
    scene_cases,
)
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.maps import resolve_map_paths

RED, YELLOW, GREEN = 1, 2, 3
CIRCLE, LEFT, RIGHT, UP = 1, 2, 3, 4
OFF, ON = 1, 2

ROWS = 21
STEP_NS = 100_000_000
T0 = 5_000_000_000
#: The scene's frame, off the map's: a quarter turn, and moved.
ORIGIN = np.array(
    [[0.0, -1.0, 0.0, 30.0], [1.0, 0.0, 0.0, 1.5], [0, 0, 1, 0], [0, 0, 0, 1]]
)
LENGTH, FRONT = 4.8, 3.8


def _map() -> Any:
    """Two 100 m lanes end to end along +x, lanelets 100 and 200, with the
    traffic lights 900 (of 100) and 901 (of 200)."""
    import autoware_lanelet2_extension_python.regulatory_elements  # noqa: F401
    import lanelet2
    from lanelet2.core import AttributeMap, Lanelet, LineString3d, Point3d

    ids = iter(range(1, 90))

    def line(x0: float, x1: float, y: float, kind: str) -> Any:
        return LineString3d(
            next(ids),
            [Point3d(next(ids), x0, y, 0.0), Point3d(next(ids), x1, y, 0.0)],
            AttributeMap({"type": kind, "subtype": "solid"}),
        )

    lanelet_map = lanelet2.core.LaneletMap()
    for i, lanelet_id in enumerate((100, 200)):
        x0, x1 = 100.0 * i, 100.0 * (i + 1)
        lanelet = Lanelet(
            lanelet_id,
            line(x0, x1, 1.75, "line_thin"),
            line(x0, x1, -1.75, "line_thin"),
            AttributeMap(
                {
                    "type": "lanelet",
                    "subtype": "road",
                    "location": "urban",
                    "one_way": "yes",
                    "speed_limit": "50",
                    "participant:vehicle": "yes",
                }
            ),
        )
        lanelet.addRegulatoryElement(
            lanelet2.core.TrafficLight(
                900 + i,
                AttributeMap(
                    {"type": "regulatory_element", "subtype": "traffic_light"}
                ),
                [line(x1, x1 + 0.01, 3.0, "traffic_light")],
                line(x1 - 1, x1 - 0.99, 0.0, "stop_line"),
            )
        )
        lanelet_map.add(lanelet)
    return lanelet_map


def _pose(x: float, y: float, yaw: float = 0.0) -> np.ndarray:
    """A pose of the map frame, in the scene's."""
    c, s = math.cos(yaw), math.sin(yaw)
    pose = np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, 0], [0, 0, 0, 1.0]])
    return np.linalg.inv(ORIGIN) @ pose


def _walk_and_drive() -> Any:
    """A car holding 5 m/s ahead in the lane, and a pedestrian crossing at 2 m/s."""
    from t4scene.data.objects import BoxObjects, Objects, ObjectSequence

    from autoware_carla_scenario.t4_scene.codes import PEDESTRIAN, VEHICLE

    poses = [
        pose
        for i in range(ROWS)
        for pose in (_pose(60.0 + 0.5 * i, 0.0), _pose(90.0, -5.0 + 0.2 * i))
    ]
    return ObjectSequence(
        values=Objects(
            boxes=BoxObjects(
                positions=np.array([p[:3, 3] for p in poses]),
                headings=np.array([math.atan2(p[1, 0], p[0, 0]) for p in poses]),
                labels=np.array([VEHICLE, PEDESTRIAN] * ROWS, dtype=np.int64),
                track_ids=["car", "walker"] * ROWS,
                dimensions=np.array([[4.0, 1.8, 1.5], [0.6, 0.6, 1.7]] * ROWS),
            )
        ),
        available=np.ones(ROWS, dtype=bool),
        box_offsets=2 * np.arange(ROWS + 1, dtype=np.int64),
    )


def _write(
    directory: Path,
    *,
    scene_id: str = "drive/0-1",
    tags: tuple[str, ...] = (),
    lights: Optional[list[Optional[dict[int, int]]]] = None,
    ego_y: float = 0.5,
    with_ego: bool = True,
    width: Optional[float] = 1.9,
) -> Path:
    """A dataset of one scene, the ego at 10 m/s from x = 20 and a car ahead."""
    from t4scene.data.ego import EgoSequence, EgoShape
    from t4scene.data.scene import SceneMetadata
    from t4scene.data.traffic_light import TrafficLights, TrafficLightSequence

    times = T0 + STEP_NS * np.arange(ROWS, dtype=np.int64)
    ego = EgoSequence(
        poses_3d=np.stack([_pose(20.0 + i, ego_y, 0.02) for i in range(ROWS)]),
        velocities_3d=np.tile([6.0, 8.0, 0.0], (ROWS, 1)),
        shape=EgoShape(
            length=LENGTH, width=width, wheel_base=2.8, base_link_to_front=FRONT
        ),
        available=np.ones(ROWS, dtype=bool),
    )
    sequence = None
    if lights is not None:
        groups = [row or {} for row in lights]
        flat = [(g, c) for row in groups for g, c in row.items()]
        sequence = TrafficLightSequence(
            values=TrafficLights(
                group_ids=np.array([g for g, _ in flat], dtype=np.int64),
                element_offsets=np.arange(len(flat) + 1, dtype=np.int64),
                element_colors=np.array([c for _, c in flat], dtype=np.int64),
                element_shapes=np.full(len(flat), CIRCLE, dtype=np.int64),
                element_statuses=np.full(len(flat), ON, dtype=np.int64),
            ),
            group_offsets=np.cumsum([0] + [len(g) for g in groups], dtype=np.int64),
            available=np.array([row is not None for row in lights]),
        )
    town = MapData(_map(), scope="full", has_elevation=True)
    scene = T4Scene(
        scene_metadata=SceneMetadata(
            scene_id=scene_id, recording_id="drive", tags=tags
        ),
        timestamps_ns=times,
        current_index=0,
        ego=ego if with_ego else None,
        annotations=_walk_and_drive(),
        map=town,
        traffic_lights=sequence,
        global_origin_3d=ORIGIN,
    )
    store = MapResourceStore()
    store.export_map(town)
    message = scene.to_proto(map_resources=store)
    digest = message.map.sha256
    path = directory / "scenes" / "scene.pb"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(message.SerializeToString())
    (directory / "maps").mkdir(exist_ok=True)
    (directory / "maps" / "town.pb").write_bytes(
        store.resource(digest).SerializeToString()
    )
    (directory / "index.json").write_text(
        json.dumps(
            {
                "maps": {digest: "maps/town.pb"},
                "samples": [{"scene_id": scene_id, "path": "scenes/scene.pb"}],
            }
        )
    )
    return path


def _import(path: Path, out: Path, **kwargs: Any) -> ScenarioDocument:
    rows = kwargs.pop("rows", None)
    return load_document(import_t4_scene(SceneCase(path, rows), out, **kwargs).document)


def _phases(document: ScenarioDocument) -> list[tuple[float, dict[int, str]]]:
    (controller,) = document.map.traffic_signal_controllers
    return [
        (
            p.duration_seconds,
            {int(s.lanelet2_regulatory_element_id or 0): s.state for s in p.states},
        )
        for p in controller.phases
    ]


def test_the_ego_starts_where_the_recorded_one_s_middle_was(tmp_path: Path) -> None:
    document = _import(_write(tmp_path), tmp_path / "out")
    assert document.id == "drive_0_1"
    ego = document.ego
    assert ego is not None and ego.goal is not None
    # base_link is the rear axle: the middle is FRONT - LENGTH / 2 ahead of it.
    ahead = FRONT - LENGTH / 2
    assert ego.spawn.lanelet_id == 100
    assert ego.spawn.s.value == pytest.approx(20.0 + ahead * math.cos(0.02), abs=1e-3)
    assert ego.spawn.t == pytest.approx(0.5 + ahead * math.sin(0.02), abs=1e-3)
    assert ego.spawn.heading == pytest.approx(0.02, abs=1e-4)
    assert ego.initial_speed_kmh == pytest.approx(36.0)
    assert (ego.goal.lanelet_id, ego.goal.s) == (100, pytest.approx(41.4, abs=1e-2))
    vehicle = ego.specified_vehicle
    assert vehicle is not None
    assert (vehicle.length_m, vehicle.width_m, vehicle.wheelbase_m) == (4.8, 1.9, 2.8)


def test_the_document_is_valid_and_runs_on_the_scene_s_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("roadgen")
    from autoware_carla_scenario.authoring.hydra_config import build_map_group_config
    from autoware_carla_scenario.maps.cache import CACHE_ROOT_ENV

    monkeypatch.setenv(CACHE_ROOT_ENV, str(tmp_path / "maps"))
    document = _import(
        _write(tmp_path / "data"), tmp_path / "out", minimum_turning_radius_m=5.0
    )
    assert validate_document(document).issues == ()
    config = build_map_group_config(document)
    assert config is not None
    resolved = resolve_map_paths(config["map"])
    assert str(resolved.lanelet2_path) == str(tmp_path / "out/map/lanelet2_map.osm")
    assert Path(str(resolved.xodr_path)).is_file()


def test_the_others_are_replayed_from_the_episode_s_start(tmp_path: Path) -> None:
    tags = (
        f"episode_start_ns:{T0 + 5 * STEP_NS - 1}",
        f"episode_end_ns:{T0 + 15 * STEP_NS}",
    )
    out = tmp_path / "out"
    document = _import(_write(tmp_path, tags=tags), out)
    (replay,) = document.actions
    assert replay.type == "replay_traffic"
    assert replay.params["start_time_s"] == 0.5
    assert replay.params["include_pedestrians"] is True
    assert (
        Path(replay.params["path"]).read_bytes()
        == (tmp_path / "scenes/scene.pb").read_bytes()
    )
    # Rows 5 to 14: the episode's end is not in it.
    (over,) = document.assertions.pass_conditions
    assert over.params["duration_seconds"] == 0.9
    source = json.loads((out / "source.json").read_text())
    assert (source["start_row"], source["num_rows"]) == (5, 10)
    assert source["recording_id"] == "drive"
    ego = document.ego
    assert ego is not None
    assert ego.spawn.s.value == pytest.approx(26.4, abs=1e-2)


def test_what_the_others_may_do_is_given_for_each_recorded_kind(tmp_path: Path) -> None:
    document = _import(_write(tmp_path), tmp_path / "out", minimum_turning_radius_m=5.0)
    users = preview_policy_settings(document)["config"]["road_users"]
    assert users["vehicle_decel_max_mps2"] == 9.81
    assert users["pedestrian_lateral_speed_max_mps"] == pytest.approx(2.0)
    assert "bicycle_decel_max_mps2" not in users


def test_the_lights_change_when_the_recorded_ones_did(tmp_path: Path) -> None:
    """A row that saw nothing, or not this light, changes nothing."""
    lights: list[Optional[dict[int, int]]] = [{900: GREEN}] * ROWS
    lights[4] = None
    lights[5] = {}
    lights[8:12] = [{900: YELLOW}] * 4
    lights[12:] = [{900: RED, 77: GREEN}] * (ROWS - 12)
    imported = import_t4_scene(
        SceneCase(_write(tmp_path, lights=lights)), tmp_path / "out"
    )
    phases = _phases(load_document(imported.document))
    assert [states for _, states in phases] == [
        {901: "off", 900: "green"},
        {900: "yellow"},
        {900: "red"},
    ]
    assert [d for d, _ in phases[:2]] == [0.8, 0.4]
    assert phases[-1][0] >= 3600.0  # it does not start over
    assert any("not on the map" in note and "77" in note for note in imported.notes)


def test_a_light_first_seen_later_shows_that_from_the_start(tmp_path: Path) -> None:
    lights: list[Optional[dict[int, int]]] = [{900: RED}] * ROWS
    lights[3:] = [{900: RED, 901: GREEN}] * (ROWS - 3)
    document = _import(_write(tmp_path, lights=lights), tmp_path / "out")
    assert [states for _, states in _phases(document)] == [{900: "red", 901: "green"}]


def test_a_scene_with_no_lights_leaves_them_alone(tmp_path: Path) -> None:
    document = _import(_write(tmp_path), tmp_path / "out")
    assert document.map.traffic_signal_controllers == []


@pytest.mark.parametrize(
    ("lamps", "ways", "shown"),
    [
        ([(GREEN, CIRCLE, ON)], {"straight"}, "green"),
        ([(RED, CIRCLE, ON), (GREEN, RIGHT, ON)], {"right"}, "green"),
        ([(RED, CIRCLE, ON), (GREEN, RIGHT, ON)], {"straight"}, "red"),
        ([(GREEN, LEFT, ON)], {"straight"}, "red"),
        ([(GREEN, UP, ON)], {"straight", "left"}, "green"),
        ([(GREEN, CIRCLE, OFF)], {"straight"}, "off"),
        ([(0, CIRCLE, 0)], {"straight"}, None),
        ([], {"straight"}, None),
    ],
)
def test_the_one_colour_a_light_shows(
    lamps: list[tuple[int, int, int]], ways: set[str], shown: Optional[str]
) -> None:
    assert _shown(lamps, frozenset(ways)) == shown


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"with_ego": False}, "no ego poses"),
        ({"width": None}, "lacks its length, its width"),
        ({"ego_y": 40.0}, "on no lane"),
        ({"tags": ("episode_start_ns:x",)}, "not an integer"),
        ({"tags": ("episode_start_ns:1", "episode_start_ns:2")}, "several"),
        ({"tags": (f"episode_start_ns:{T0 - STEP_NS}",)}, "no row at its episode"),
        (
            {"tags": (f"episode_end_ns:{T0 + (ROWS + 1) * STEP_NS}",)},
            "ends before its episode",
        ),
    ],
)
def test_a_scene_a_scenario_cannot_be_made_of_is_refused(
    tmp_path: Path, kwargs: dict[str, Any], message: str
) -> None:
    path = _write(tmp_path, **kwargs)
    with pytest.raises(T4SceneImportError, match=message):
        import_t4_scene(SceneCase(path), tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_scene_s_map_is_looked_for_and_checked(tmp_path: Path) -> None:
    path = _write(tmp_path / "data")
    alone = tmp_path / "alone.t4scene.pb"
    alone.write_bytes(path.read_bytes())
    with pytest.raises(T4SceneImportError, match="--map"):
        import_t4_scene(SceneCase(alone), tmp_path / "out")
    town = tmp_path / "data/maps/town.pb"
    import_t4_scene(SceneCase(alone), tmp_path / "given", map_path=town)
    # As ``scenario-t4scene`` writes them.
    (tmp_path / "alone.t4scene.map.pb").write_bytes(town.read_bytes())
    import_t4_scene(SceneCase(alone), tmp_path / "beside")


def _range_list(directory: Path, spans: list[dict[str, Any]], **more: Any) -> Path:
    index = directory / "index.json"
    path = directory / "lists" / "cases.json"
    path.parent.mkdir(exist_ok=True)
    spec = {
        "format": "t4_range_list.v1",
        "dataset_index": "../index.json",
        "sha256": hashlib.sha256(index.read_bytes()).hexdigest(),
        "spans": spans,
        **more,
    }
    path.write_text(json.dumps(spec))
    return path


def test_a_list_s_span_is_the_rows_driven(tmp_path: Path) -> None:
    _write(tmp_path)
    path = _range_list(
        tmp_path, [{"scene_id": "drive/0-1", "start_row": 4}], num_rows=11
    )
    (case,) = scene_cases(path)
    assert case.rows == (4, 11)
    document = _import(case.path, tmp_path / "out", rows=case.rows)
    (over,) = document.assertions.pass_conditions
    assert over.params["duration_seconds"] == 1.0  # 11 rows are 10 steps
    assert document.actions[0].params["start_time_s"] == 0.4


def test_every_case_of_a_list_gets_a_scenario(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One of an unknown mode is refused, and the others written."""
    _write(tmp_path)
    path = _range_list(
        tmp_path,
        [
            {"scene_id": "drive/0-1", "start_row": 0, "num_rows": 5},
            {
                "scene_id": "drive/0-1",
                "start_row": 5,
                "num_rows": 5,
                "perception_mode": "reactive",
            },
            {
                "scene_id": "drive/0-1",
                "start_row": 10,
                "num_rows": 99,
            },
            {
                "scene_id": "drive/0-1",
                "start_row": 10,
                "num_rows": 5,
                "perception_mode": "replayer",
            },
        ],
    )
    out = tmp_path / "out"
    assert main(["import-t4scene", str(path), "-o", str(out)]) == 1
    assert sorted(p.name for p in out.iterdir()) == [
        "drive_0_1_rows_0_5",
        "drive_0_1_rows_10_5",
    ]
    written = load_document(out / "drive_0_1_rows_10_5" / "document.yaml")
    assert written.id == "drive_0_1_rows_10_5"
    errors = capsys.readouterr().err
    assert "'reactive'" in errors and "rows 10 to 108" in errors


def test_a_reproducer_case_goes_by_the_ego_s_place(tmp_path: Path) -> None:
    """Its lights too: each phase states them all, as one skipped sets none."""
    lights: list[Optional[dict[int, int]]] = [
        {900: RED, 901: RED} if i < 8 else {900: GREEN, 901: RED} for i in range(ROWS)
    ]
    scene = _write(tmp_path, lights=lights)
    case = SceneCase(scene, (4, 11), "reproducer")
    document = load_document(import_t4_scene(case, tmp_path / "out").document)
    assert not validate_document(document).errors
    params = document.actions[0].params
    assert params["follow"] == "ego"
    assert (params["start_time_s"], params["end_time_s"]) == (0.4, 1.4)
    assert params["signal_controller"] == "recorded_signals"
    assert [states for _, states in _phases(document)] == [
        {900: "red", 901: "red"},
        {900: "green", 901: "red"},
    ]
    (over,) = document.assertions.pass_conditions
    assert over.type == "action_state"
    assert over.params == {"action": "recorded_traffic", "state": "completeState"}
    assert document.timeout_seconds == 3.0
    source = json.loads((tmp_path / "out" / "source.json").read_text())
    assert source["perception_mode"] == "reproducer"
    # What the action would refuse, the validator does.
    params["end_time_s"] = 0.4
    params["path"] = str(tmp_path)
    messages = [i.message for i in validate_document(document).errors]
    assert any("is not after start_time_s (0.4)" in m for m in messages)
    assert any("needs a T4Scene file" in m for m in messages)
    # The controller has to be one the document declares.
    params["signal_controller"] = "other"
    assert any(
        "No signal controller named 'other'" in i.message
        for i in validate_document(document).errors
    )


def test_a_list_of_another_index_or_kind_is_refused(tmp_path: Path) -> None:
    _write(tmp_path)
    spans = [{"scene_id": "drive/0-1", "start_row": 0, "num_rows": 5}]
    with pytest.raises(T4SceneImportError, match="not the dataset index"):
        scene_cases(_range_list(tmp_path, spans, sha256="0" * 64))
    with pytest.raises(T4SceneImportError, match="t4_anchor_list.v1"):
        scene_cases(_range_list(tmp_path, spans, format="t4_anchor_list.v1"))
    with pytest.raises(T4SceneImportError, match="a bad span"):
        scene_cases(_range_list(tmp_path, [{"scene_id": "other", "start_row": 0}]))


def test_a_dataset_s_scene_is_picked_by_its_id(tmp_path: Path) -> None:
    path = _write(tmp_path)
    index = tmp_path / "index.json"
    assert scene_cases(index) == scene_cases(index, "drive/0-1")
    assert scene_cases(index)[0].path.samefile(path)
    with pytest.raises(T4SceneImportError, match="has no 'x'"):
        scene_cases(index, "x")
    spec = json.loads(index.read_text())
    spec["samples"][0]["path"] = "../scene.pb"
    index.write_text(json.dumps(spec))
    with pytest.raises(T4SceneImportError, match="outside its dataset"):
        scene_cases(index)


def test_the_command_writes_one_scene(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(tmp_path)
    out = tmp_path / "out"
    args = ["import-t4scene", str(tmp_path / "index.json"), "-o", str(out)]
    assert main([*args, "--id", "mine", "--minimum-turning-radius", "5"]) == 0
    assert load_document(out / "document.yaml").id == "mine"
    assert f"Wrote {out / 'document.yaml'}" in capsys.readouterr().out


def _specified(document: ScenarioDocument) -> Any:
    assert document.ego is not None
    return document.ego.specified_vehicle


def _vehicle_info(tmp_path: Path, wheel_base: float = 2.8) -> Path:
    """An Autoware vehicle_info.param.yaml, as a ROS 2 parameter file."""
    path = tmp_path / "vehicle_info.param.yaml"
    path.write_text(
        "/**:\n  ros__parameters:\n"
        f"    wheel_base: {wheel_base}\n    wheel_tread: 1.6\n"
        "    max_steer_angle: 0.7\n"
    )
    return path


def test_without_a_radius_or_a_vehicle_info_the_import_says_how_to_give_one(
    tmp_path: Path,
) -> None:
    imported = import_t4_scene(SceneCase(_write(tmp_path)), tmp_path / "out")
    vehicle = _specified(load_document(imported.document))
    assert vehicle is not None and vehicle.minimum_turning_radius_m is None
    assert any(
        "--vehicle-info" in note and "--minimum-turning-radius" in note
        for note in imported.notes
    )


def test_the_ego_turns_as_the_vehicle_info_given(tmp_path: Path) -> None:
    imported = import_t4_scene(
        SceneCase(_write(tmp_path)),
        tmp_path / "out",
        vehicle_info=_vehicle_info(tmp_path),
    )
    document = load_document(imported.document)
    assert document.ego is not None
    vehicle = document.ego.specified_vehicle
    assert vehicle is not None
    # The outer front wheel's centre, the rear axle's on a circle of L / tan.
    radius = round(math.hypot(2.8, 2.8 / math.tan(0.7) + 0.8), 3)
    assert vehicle.minimum_turning_radius_m == radius
    assert (vehicle.wheelbase_m, vehicle.wheel_tread_m) == (2.8, 1.6)
    assert any(
        "vehicle_info" in note and str(radius) in note for note in imported.notes
    )
    assert not any("differs" in note for note in imported.notes)
    # A preview takes it with no --minimum-turning-radius, and turns as
    # tight as the bicycle model does: tan(max_steer_angle) / wheel_base.
    limits = preview_policy_settings(document)["config"]["limits"]
    assert limits["max_curvature_per_m"] == pytest.approx(math.tan(0.7) / 2.8, rel=1e-3)


def test_the_recorded_wheelbase_stays_and_another_is_noted(tmp_path: Path) -> None:
    imported = import_t4_scene(
        SceneCase(_write(tmp_path)),
        tmp_path / "out",
        vehicle_info=_vehicle_info(tmp_path, wheel_base=3.2),
    )
    document = load_document(imported.document)
    vehicle = _specified(document)
    assert vehicle is not None
    # One vehicle: the recorded wheelbase, steered as the vehicle_info says.
    assert vehicle.wheelbase_m == 2.8
    assert vehicle.minimum_turning_radius_m == round(
        math.hypot(2.8, 2.8 / math.tan(0.7) + 0.8), 3
    )
    assert any(
        "wheelbase, 3.2 m, differs from the scene's, 2.8 m" in note
        for note in imported.notes
    )
    limits = preview_policy_settings(document)["config"]["limits"]
    assert limits["max_curvature_per_m"] == pytest.approx(math.tan(0.7) / 2.8, rel=1e-3)


def test_a_radius_given_comes_before_the_vehicle_info_s(tmp_path: Path) -> None:
    imported = import_t4_scene(
        SceneCase(_write(tmp_path)),
        tmp_path / "out",
        minimum_turning_radius_m=5.0,
        vehicle_info=_vehicle_info(tmp_path),
    )
    vehicle = _specified(load_document(imported.document))
    assert vehicle is not None
    assert vehicle.minimum_turning_radius_m == 5.0
    assert vehicle.wheel_tread_m == 1.6
    assert any(
        "--minimum-turning-radius" in note and "over the vehicle_info's" in note
        for note in imported.notes
    )


def test_the_command_takes_a_vehicle_info(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(tmp_path)
    out = tmp_path / "out"
    args = ["import-t4scene", str(tmp_path / "index.json"), "-o", str(out)]
    assert main([*args, "--vehicle-info", str(_vehicle_info(tmp_path))]) == 0
    vehicle = _specified(load_document(out / "document.yaml"))
    assert vehicle is not None and vehicle.minimum_turning_radius_m is not None
    assert "from the vehicle_info's" in capsys.readouterr().err
    bad = tmp_path / "bad.param.yaml"
    bad.write_text("wheel_base: 2.8\n")
    assert main([*args, "--vehicle-info", str(bad)]) == 1
    assert "max_steer_angle" in capsys.readouterr().err
    assert main([*args, "--vehicle-info", str(tmp_path / "none.yaml")]) == 1
    malformed = tmp_path / "malformed.param.yaml"
    malformed.write_text("wheel_base: [2.8\n")
    assert main([*args, "--vehicle-info", str(malformed)]) == 1
    assert f"Error: {malformed}: not a vehicle_info" in capsys.readouterr().err


@pytest.mark.parametrize(
    "line", ["wheel_base: .inf", "wheel_base: .nan", "wheel_base: true"]
)
def test_a_vehicle_info_s_numbers_are_finite_numbers(tmp_path: Path, line: str) -> None:
    info = tmp_path / "vehicle_info.param.yaml"
    info.write_text(f"{line}\nwheel_tread: 1.6\nmax_steer_angle: 0.7\n")
    with pytest.raises(ValueError, match="wheel_base"):
        import_t4_scene(
            SceneCase(_write(tmp_path)), tmp_path / "out", vehicle_info=info
        )


def test_a_document_says_nothing_of_an_opendrive_not_generated(tmp_path: Path) -> None:
    document = _import(_write(tmp_path), tmp_path / "out")
    assert document.to_yaml_dict()["map"]["generate_xodr"] is True
    document.map.generate_xodr = False
    assert "generate_xodr" not in document.to_yaml_dict()["map"]
