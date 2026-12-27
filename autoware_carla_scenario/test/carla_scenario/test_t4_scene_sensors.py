"""A T4Scene's sensor data: the run's T4 dataset's sweeps and images on the
rows of the scene its log converts to (docs/t4_scene.md, "Sensor data")."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
from t4scene.protobuf import t4_scene_pb2 as pb

from autoware_carla_scenario import t4
from autoware_carla_scenario.driver.base import DriverCameraConfig
from autoware_carla_scenario.t4_scene import T4SceneExporter, trajectory_log_to_t4_scene
from autoware_carla_scenario.t4_scene import sensors as sensors_module
from autoware_carla_scenario.t4_scene.__main__ import main
from autoware_carla_scenario.t4_scene.sensors import (
    SensorDataTooLargeError,
    camera_message,
    driver_camera_model,
    fill_sensors,
    frame_index_path,
    read_run_sensors,
)

pytest.importorskip("autoware_carla_scenario_t4")

from .test_t4_dataset import (  # noqa: E402
    _driver,
    _jpeg_of,
    _record,
    _start,
    _World,
)
from .test_t4_scene import _numeric, _state, _tick, _write_log  # noqa: E402

_NAME = "CutInScenario"
#: The fake ego's rear axle: half its box's half-length behind its origin.
_REAR_AXLE = -1.2


def _log(directory: Path, rear_axle: float = _REAR_AXLE) -> Path:
    """The log of the fake run beside its dataset: its clock starts on frame
    100, and its ego (which has nothing around it) is on every tick."""
    return _write_log(
        directory / f"{_NAME}.trajectory.jsonl",
        {
            "type": "actor",
            "id": 1,
            "type_id": "vehicle.lincoln.mkz",
            "role": "ego",
            "extent": [2.4, 1.0, 0.75],
        },
        {"type": "rear_axle", "id": 1, "offset": rear_axle},
        *[
            _tick(frame, _state(1, 0.5 * (frame - 100), 0.0))
            for frame in range(100, 111)
        ],
    )


@pytest.fixture
def run_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A run whose own sensors sweep and render on frames 101, 103, ..., 109:
    the ticks between a 0.1 s scene's rows."""
    dataset, _ = _record(tmp_path, monkeypatch)
    return _log(dataset.parent)


def _lidar_times(scene: pb.T4Scene) -> list[Optional[int]]:
    """Each row's sweep's time in ms, ``None`` on a row without one."""
    return [
        row.value.timestamp_ns // 1_000_000 if row.HasField("value") else None
        for row in scene.lidar.rows
    ]


def _camera_times(scene: pb.T4Scene) -> list[Optional[int]]:
    return [
        row.value.cameras[0].timestamp_ns // 1_000_000
        if row.HasField("value")
        else None
        for row in scene.cameras.rows
    ]


def test_a_scene_has_no_sensor_data_unless_asked(run_log: Path) -> None:
    scene = trajectory_log_to_t4_scene(run_log).scene
    assert not scene.HasField("lidar")
    assert not scene.HasField("cameras")


def test_a_row_has_the_newest_data_taken_since_the_row_before(run_log: Path) -> None:
    """Rows on 100, 102, ..., 110, data on 101, 103, ..., 109: it goes on the
    next row -- never on one before it was taken -- at its own time."""
    scene = trajectory_log_to_t4_scene(run_log, lidar=True, cameras=True).scene
    assert _lidar_times(scene) == [None, 50, 150, 250, 350, 450]
    assert _camera_times(scene) == [None, 50, 150, 250, 350, 450]


def test_a_row_on_the_datas_tick_has_it(run_log: Path) -> None:
    scene = trajectory_log_to_t4_scene(run_log, step_s=0.05, lidar=True).scene
    assert _lidar_times(scene)[:5] == [None, 50, None, 150, None]
    assert not scene.HasField("cameras")


def test_sensor_data_is_on_the_scenes_session_clock(run_log: Path) -> None:
    """A log with a driver policy's decisions gives the scene the policy's
    session clock, which its sensor data is on too."""
    decision = {
        "type": "driver_scene",
        "frame": 100,
        "timestamp_ns": 2_000_000_000,
        "scene_id": "session",
        "lanelet_ids": [],
    }
    with run_log.open("a") as stream:
        stream.write(json.dumps(decision) + "\n")
    scene = trajectory_log_to_t4_scene(run_log, lidar=True, cameras=True).scene
    assert _numeric(scene.timestamps_ns)[0] == 2_000_000_000
    assert _lidar_times(scene) == [None, 2050, 2150, 2250, 2350, 2450]
    assert _camera_times(scene) == [None, 2050, 2150, 2250, 2350, 2450]


def test_a_coarse_row_takes_the_newest_of_several(run_log: Path) -> None:
    scene = trajectory_log_to_t4_scene(run_log, step_s=0.25, lidar=True).scene
    # Rows on 100, 105 and 110.
    assert _lidar_times(scene) == [None, 250, 450]


def test_sensor_step_counts_from_the_current_row(run_log: Path) -> None:
    scene = trajectory_log_to_t4_scene(
        run_log, current_index=3, lidar=True, cameras=True, sensor_step_s=0.2
    ).scene
    assert _lidar_times(scene) == [None, 50, None, 250, None, 450]
    assert _camera_times(scene) == [None, 50, None, 250, None, 450]


def test_a_sensor_row_has_the_newest_data_since_the_sensor_row_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A policy stepping at 0.2 s senses on 101, 105 and 109; sensor rows 0.2 s
    apart from row 0 (100, 104, 108) take what came since the one before, not
    only in the last 0.1 s, which nothing is in (#4263)."""
    driver = _driver(policy_timestep_s=0.2)
    world = _World()
    recording = _start(tmp_path, monkeypatch, world, driver)
    for frame in range(101, 111):
        world.frame = frame
        if frame % 4 == 1:  # the 0.2 s policy's sensor ticks
            world.sense()
        recording.record(world)  # type: ignore[arg-type]
    dataset = recording.close()
    assert dataset is not None
    log = _log(dataset.parent)
    every_row = trajectory_log_to_t4_scene(log, lidar=True, cameras=True).scene
    assert _lidar_times(every_row) == [None, 50, None, 250, None, 450]
    scene = trajectory_log_to_t4_scene(
        log, lidar=True, cameras=True, sensor_step_s=0.2
    ).scene
    assert _lidar_times(scene) == [None, None, 50, None, 250, None]
    assert _camera_times(scene) == [None, None, 50, None, 250, None]


@pytest.mark.parametrize(
    ("current_index", "expected"),
    [
        (0, [None, None, 50, None, 150, None, 250, None, 350, None, 450]),
        (1, [None, 50, None, 150, None, 250, None, 350, None, 450, None]),
    ],
)
def test_sensor_rows_have_data_whatever_their_phase(
    run_log: Path, current_index: int, expected: list[Optional[int]]
) -> None:
    """Rows on every tick, data on the odd ones: sensor rows on the even ticks
    have it as surely as those on the odd ones (#4263)."""
    scene = trajectory_log_to_t4_scene(
        run_log,
        step_s=0.05,
        current_index=current_index,
        lidar=True,
        cameras=True,
        sensor_step_s=0.1,
    ).scene
    assert _lidar_times(scene) == expected
    assert _camera_times(scene) == expected


def test_a_sensor_row_takes_the_newest_since_the_sensor_row_before(
    run_log: Path,
) -> None:
    """Sensor rows on 100, 104 and 108, data on 101, 103, ..., 109: each takes
    the newest of the two since the one before (103 and 107), none dropped
    for falling outside the last step."""
    scene = trajectory_log_to_t4_scene(
        run_log, step_s=0.05, lidar=True, cameras=True, sensor_step_s=0.2
    ).scene
    expected = [None, None, None, None, 150, None, None, None, 350, None, None]
    assert _lidar_times(scene) == expected
    assert _camera_times(scene) == expected


def test_a_sweep_is_the_datasets_verbatim(run_log: Path) -> None:
    scene = trajectory_log_to_t4_scene(run_log, lidar=True).scene
    points = _numeric(scene.lidar.rows[1].value.lidar_pc)
    assert points.dtype == np.float32
    dataset = run_log.parent / f"{_NAME}.t4"
    file = sorted((dataset / "0" / "data" / "LIDAR_CONCAT").iterdir())[0]
    np.testing.assert_array_equal(points, np.fromfile(file, "<f4").reshape(-1, 5))
    # The first point: 10 m ahead and 3.5 m right of a LiDAR 2.2 m up, seen
    # from the rear axle, its intensity on the 0-255 scale.
    np.testing.assert_allclose(points[0, :4], [11.2, -3.5, 0.7, 229.5], atol=1e-4)


def test_an_image_is_rgb_with_its_cameras_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autoware_carla_scenario.driver.observation import encode_frame_jpeg

    bgr = np.zeros((48, 64, 3), dtype=np.uint8)
    bgr[:] = (200, 100, 10)
    jpeg = encode_frame_jpeg(bgr, quality=95)
    assert jpeg is not None
    driver = _driver()
    log = _fed_run(tmp_path, monkeypatch, [("cam_front", jpeg, 0)])
    scene = trajectory_log_to_t4_scene(log, cameras=True).scene
    (camera,) = scene.cameras.rows[1].value.cameras
    assert camera.name == "CAM_FRONT"
    image = _numeric(camera.image)
    assert (image.shape, image.dtype) == ((48, 64, 3), np.uint8)
    np.testing.assert_allclose(image[24, 32].astype(int), (10, 100, 200), atol=3)
    # What a live scene says of the same camera.
    model = camera_message(driver_camera_model(driver.cameras[0], _REAR_AXLE))
    for name in ("camera2ego_rotation", "camera2ego_translation", "intrinsics"):
        ours, live = getattr(camera, name), getattr(model, name)
        for part in ours.DESCRIPTOR.fields_by_name:
            assert getattr(ours, part) == pytest.approx(getattr(live, part), abs=1e-6)
    assert camera.distortion == model.distortion


def _fed_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    images: list[tuple[str, bytes, int]],
    driver: Any = None,
) -> Path:
    """The log of a run a driver policy's ego fed: on frames 101, 103, ... a
    sweep, and each of *images* ``(logical id, JPEG, age in ticks)``."""
    world = _World()
    t4.offer_driver_sensors(_REAR_AXLE)
    try:
        recording = _start(tmp_path, monkeypatch, world, driver)
    finally:
        t4.withdraw_driver_sensors()
    for frame in range(101, 111):
        world.frame = frame
        if frame % 2 == 1:
            recording.feed_lidar(frame, np.ones((2, 4), dtype=np.float32))
            for logical_id, jpeg, age in images:
                recording.feed_camera_jpeg(
                    frame, logical_id, jpeg, taken_on=frame - age
                )
        recording.record(world)  # type: ignore[arg-type]
    dataset = recording.close()
    assert dataset is not None
    return _log(dataset.parent)


def test_an_image_off_its_samples_tick_keeps_its_own_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The dataset stamps it with the sweep's sample; the scene does not."""
    log = _fed_run(tmp_path, monkeypatch, [("cam_front", _jpeg_of(90), 1)])
    scene = trajectory_log_to_t4_scene(log, lidar=True, cameras=True).scene
    assert _lidar_times(scene) == [None, 50, 150, 250, 350, 450]
    # Rendered on 100, 102, ..., 108: the first is not after the start.
    assert _camera_times(scene)[1:] == [100, 200, 300, 400, None]


def test_every_camera_is_on_a_row_in_one_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One without an image there has its calibration, and no image or time."""
    driver = _driver(
        cameras=[
            DriverCameraConfig(logical_id=name, image_width=64, image_height=48)
            for name in ("cam_front", "cam_rear")
        ]
    )
    log = _fed_run(tmp_path, monkeypatch, [("cam_rear", _jpeg_of(90), 0)], driver)
    scene = trajectory_log_to_t4_scene(log, cameras=True).scene
    front, rear = scene.cameras.rows[1].value.cameras
    assert (front.name, rear.name) == ("CAM_FRONT", "CAM_REAR")
    assert not front.HasField("image") and not front.HasField("timestamp_ns")
    assert front.HasField("intrinsics") and front.HasField("camera2ego_rotation")
    assert rear.HasField("image")


def test_too_much_sensor_data_is_refused_before_it_is_read(run_log: Path) -> None:
    dataset = run_log.parent / f"{_NAME}.t4"
    scene = trajectory_log_to_t4_scene(run_log).scene
    before = scene.SerializeToString(deterministic=True)
    with pytest.raises(SensorDataTooLargeError, match="sensor_step_s"):
        fill_sensors(
            scene,
            read_run_sensors(dataset),
            list(range(100, 111, 2)),
            2,
            max_bytes=4 * 64 * 48 * 3,
        )
    assert scene.SerializeToString(deterministic=True) == before


def test_another_base_link_than_the_sensors_is_refused(run_log: Path) -> None:
    with pytest.raises(ValueError, match="base_link"):
        trajectory_log_to_t4_scene(run_log, lidar=True, rear_axle_offset_m=-0.5)


def test_the_logs_rounded_base_link_is_the_datasets(run_log: Path) -> None:
    """The log keeps millimetres and the dataset the whole number: a vehicle
    whose rear axle is on no whole millimetre has its sensor data too."""
    index = frame_index_path(run_log.parent / f"{_NAME}.t4")
    loaded = json.loads(index.read_text())
    loaded["rear_axle_offset_m"] = -1.2004453707353758
    index.write_text(json.dumps(loaded))
    scene = trajectory_log_to_t4_scene(run_log, lidar=True).scene
    assert scene.HasField("lidar")


def test_a_run_without_a_dataset_or_its_index_is_refused(
    run_log: Path, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="t4.enabled"):
        read_run_sensors(tmp_path / "Other.t4")
    dataset = run_log.parent / f"{_NAME}.t4"
    index = frame_index_path(dataset)
    assert index.name == f"{_NAME}.t4.frames.json"
    loaded = json.loads(index.read_text())
    loaded["frames"] = loaded["frames"][1:]
    index.write_text(json.dumps(loaded))
    with pytest.raises(ValueError, match="not the dataset"):
        read_run_sensors(dataset)
    index.unlink()
    with pytest.raises(ValueError, match="frames.json"):
        read_run_sensors(dataset)


def test_the_exporter_writes_the_sensor_data(run_log: Path) -> None:
    path = T4SceneExporter(lidar=True, cameras=True, sensor_step_s=0.2).export(run_log)
    assert path is not None
    scene = pb.T4Scene.FromString(path.read_bytes())
    assert _lidar_times(scene) == [None, None, 150, None, 350, None]


def test_the_exporter_leaves_out_sensor_data_it_cannot_write(
    run_log: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise SensorDataTooLargeError("too much")

    monkeypatch.setattr(sensors_module, "fill_sensors", refuse)
    with caplog.at_level("WARNING"):
        path = T4SceneExporter(lidar=True).export(run_log)
    assert path is not None
    assert "without its sensor data: too much" in caplog.text
    scene = pb.T4Scene.FromString(path.read_bytes())
    assert len(scene.frame_indices.data) and not scene.HasField("lidar")


def test_cli_writes_the_sensor_data(
    run_log: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([str(run_log), "--lidar", "--cameras", "--sensor-step", "0.2"]) == 0
    scene = pb.T4Scene.FromString((run_log.parent / f"{_NAME}.t4scene.pb").read_bytes())
    assert _camera_times(scene) == [None, None, 150, None, 350, None]
    with pytest.raises(SystemExit) as exit_info:
        main([str(run_log), "--lidar", "--sensor-step", "0.15"])
    assert exit_info.value.code == 2
    assert "--sensor-step" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (["t4scene.lidar=true"], "t4.enabled"),
        (["t4scene.cameras=true"], "t4.enabled"),
        (["t4scene.lidar=true", "t4.enabled=true"], "driver.lidars"),
        (["t4scene.sensor_step_s=0.15"], "t4scene.sensor_step_s"),
        (["t4scene.lidar=ture"], "t4scene.lidar"),
    ],
)
def test_sensor_data_a_run_cannot_give_is_refused_before_it_runs(
    overrides: list[str], message: str
) -> None:
    from autoware_carla_scenario.examples import run

    from .test_video_removed import _shipped

    cfg = _shipped(["t4scene.enabled=true", *overrides])
    with pytest.raises(run.RunConfigError, match=message):
        run.check_run_config(cfg)


def test_a_run_with_a_dataset_builds_an_exporter_with_its_sensors() -> None:
    from autoware_carla_scenario.examples import run

    from .test_video_removed import _shipped

    exporter = run.build_t4scene_exporter(
        _shipped(["t4scene.enabled=true", "t4scene.cameras=true", "t4.enabled=true"])
    )
    assert exporter is not None
    assert (exporter.lidar, exporter.cameras) == (False, True)
