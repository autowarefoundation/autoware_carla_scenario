"""T4 datasets of runs (``t4.enabled``): the settings, the recorder on a fake
world, and the dataset it writes, read back with t4-devkit -- TIER IV's own
reader, at its latest release (v0.8.0) -- and passed through its sanity
checker."""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional

import numpy as np
import pytest
from omegaconf import OmegaConf

from autoware_carla_scenario import t4
from autoware_carla_scenario.driver.base import (
    DriverCameraConfig,
    DriverClientConfig,
    DriverLidarConfig,
)
from autoware_carla_scenario.driver.observation import rear_axle_offset
from autoware_carla_scenario.sensor import carla_lidar
from autoware_carla_scenario.t4 import (
    LIDAR_CHANNEL,
    T4Recorder,
    T4Recording,
    T4Settings,
    T4UnavailableError,
    camera_channel,
    category_of,
    dataset_path,
)

writer_module = pytest.importorskip("autoware_carla_scenario_t4")


@pytest.fixture(autouse=True)
def _no_driver_sensors_offered(monkeypatch: pytest.MonkeyPatch) -> None:
    """The offer of a driver entity's sensors is process-global: no test starts
    with one left by an earlier test in the same worker, nor with a recording
    one left active (the trajectory log reads its rear-axle override)."""
    monkeypatch.setattr(t4, "_driver_rear_axle", None)
    monkeypatch.setattr(t4, "_active", None)


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


def _driver(**overrides: Any) -> DriverClientConfig:
    """A driver policy's config: a roof LiDAR and a small front camera."""
    values: dict[str, Any] = {
        "lidars": (DriverLidarConfig(logical_id="lidar_top", position_z=2.2),),
        "cameras": (
            DriverCameraConfig(
                logical_id="cam_front",
                image_width=64,
                image_height=48,
                fov=90.0,
                position_x=1.0,
                position_z=1.6,
            ),
        ),
        "policy_timestep_s": 0.1,
        **overrides,
    }
    return DriverClientConfig(**values)


def test_settings_take_the_driver_policys_sensors_and_step() -> None:
    settings = T4Settings.from_driver(
        _driver(policy_timestep_s=0.2, image_quality=70),
        {"enabled": True, "max_distance_m": None, "workers": 2},
    )
    assert [c.position_z for c in settings.lidars] == [2.2]
    assert [logical_id for logical_id, _ in settings.cameras] == ["cam_front"]
    assert settings.interval_ticks == 4
    assert settings.jpeg_quality == 70
    assert settings.max_distance_m is None
    assert settings.workers == 2
    assert camera_channel("cam_front") == "CAM_FRONT"


@pytest.mark.parametrize(
    ("driver", "config", "match"),
    [
        ({"lidars": (), "cameras": ()}, {}, "needs a sensor"),
        ({}, {"max_distance_m": -1.0}, "positive"),
        ({}, {"workers": 0}, "positive"),
    ],
)
def test_settings_refuse_what_cannot_be_recorded(
    driver: dict, config: dict, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        T4Settings.from_driver(_driver(**driver), config)


@pytest.mark.parametrize("workers", [True, False, 2.9, 2.0, "2", 0, -1])
def test_settings_refuse_workers_that_are_not_a_positive_integer(
    workers: object,
) -> None:
    # As max_distance_m beside it refuses a bool: int() would read true as one
    # thread and 2.9 as two (#1423).
    with pytest.raises(
        ValueError, match=r"^t4\.workers must be a positive integer, not "
    ):
        T4Settings.from_driver(_driver(), {"workers": workers})


def test_settings_take_workers_as_given_and_default_them() -> None:
    assert T4Settings.from_driver(_driver(), {"workers": 1}).workers == 1
    assert T4Settings.from_driver(_driver(), {"workers": None}).workers == 4
    assert T4Settings.from_driver(_driver(), {}).workers == 4


@pytest.mark.parametrize(
    "distance",
    [0.0, -1.0, math.nan, math.inf, -math.inf, True, False, "30", "far", [30]],
)
def test_settings_refuse_a_max_distance_that_is_not_positive_and_finite(
    distance: float,
) -> None:
    # As t4scene.max_distance_m: NaN would annotate no road user, infinity is
    # what null says and a bool is not a distance.
    with pytest.raises(
        ValueError,
        match=r"t4.max_distance_m must be positive and finite \(null for no limit\)",
    ):
        T4Settings.from_driver(_driver(), {"max_distance_m": distance})


@pytest.mark.parametrize(
    ("distance", "shown"),
    [("", "''"), ("100", "'100'"), (True, "True"), (0.0, "0.0"), (-1, "-1")],
)
def test_a_refused_max_distance_is_shown_as_written(
    distance: object, shown: str
) -> None:
    # With repr: '' would read "..., not " and '100' "... not 100" (#2208);
    # an int as given, as t4scene.max_distance_m shows it (one check, #2237).
    with pytest.raises(ValueError) as refused:
        T4Settings.from_driver(_driver(), {"max_distance_m": distance})
    assert str(refused.value) == (
        "t4.max_distance_m must be positive and finite (null for no limit), "
        f"not {shown}"
    )


def test_settings_take_a_positive_max_distance() -> None:
    settings = T4Settings.from_driver(_driver(), {"max_distance_m": 30})
    assert settings.max_distance_m == 30.0


def test_a_camera_lens_comes_from_the_driver_config() -> None:
    from ._ftheta_lens import COSMOS3_FRONT_WIDE

    config = DriverClientConfig.from_mapping(
        {
            "cameras": [
                {
                    "logical_id": "camera_front_wide_120fov",
                    "image_width": 832,
                    "image_height": 480,
                    "lens": COSMOS3_FRONT_WIDE,
                },
                {"logical_id": "cam_pinhole"},
            ]
        }
    )
    settings = T4Settings.from_driver(config, {})
    ((logical_id, lens),) = settings.lenses
    assert logical_id == "camera_front_wide_120fov"
    assert lens.max_angle == pytest.approx(1.226783919)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"model": "kannala_brandt"}, "lens.model"),
        ({"principal_point": [1.0]}, "principal_point"),
        ({"angle_to_pixeldist_poly": []}, "both"),
        ({"max_angle": 0.0}, "max_angle"),
        ({"reference_poly": "fw"}, "reference_poly"),
    ],
)
def test_a_lens_out_of_its_domain_is_refused(change: dict, message: str) -> None:
    from autoware_carla_scenario.driver.base import DriverCameraLens

    from ._ftheta_lens import COSMOS3_FRONT_WIDE

    with pytest.raises(ValueError, match=message):
        DriverCameraLens.from_mapping({**COSMOS3_FRONT_WIDE, **change})


def _opencv_project(intrinsic: Any, distortion: Any, rays: np.ndarray) -> np.ndarray:
    """OpenCV's projection (cv2.projectPoints) of optical-frame rays, written out."""
    k1, k2, p1, p2, k3, k4, k5, k6 = distortion
    x, y = rays[:, 0] / rays[:, 2], rays[:, 1] / rays[:, 2]
    r2 = x * x + y * y
    f = (1 + k1 * r2 + k2 * r2**2 + k3 * r2**3) / (
        1 + k4 * r2 + k5 * r2**2 + k6 * r2**3
    )
    xd, yd = x * f, y * f
    (fx, s, cx), (_, fy, cy), _ = intrinsic
    return np.stack([fx * xd + s * yd + cx, fy * yd + cy], 1)


def test_an_ftheta_lens_is_written_as_opencvs_rational_model() -> None:
    """T4's cameras are OpenCV's: the fitted model lands a ray where the lens
    does, to a fraction of a pixel."""
    from autoware_carla_scenario.driver.base import DriverCameraLens

    from ._ftheta_lens import COSMOS3_FRONT_WIDE

    lens = DriverCameraLens.from_mapping(COSMOS3_FRONT_WIDE)
    intrinsic, distortion, mean_px, max_px = t4.opencv_of_ftheta(lens, 832, 480)
    assert len(distortion) == 8 and distortion[2:4] == [0.0, 0.0]
    (fx, skew, cx), (_, fy, cy), _ = intrinsic
    assert (cx, cy) == pytest.approx(tuple(COSMOS3_FRONT_WIDE["principal_point"]))
    assert fy == pytest.approx(411.286296) and fx == pytest.approx(
        411.286296 * 1.00234926
    )
    assert skew == 0.0
    assert mean_px < 0.2 and max_px < 3.0

    # Rays the lens sees, projected by the lens and by the fitted model.
    rng = np.random.default_rng(0)
    theta = rng.uniform(0.0, np.radians(60.0), 2000)
    phi = rng.uniform(-np.pi, np.pi, 2000)
    rays = np.stack(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], 1
    )
    radius = np.polynomial.polynomial.polyval(theta, lens.angle_to_pixeldist_poly)
    c = lens.linear_cde[0]
    lens_px = np.stack([c * radius * np.cos(phi) + cx, radius * np.sin(phi) + cy], 1)
    error = np.hypot(*(_opencv_project(intrinsic, distortion, rays) - lens_px).T)
    assert np.median(error) < 0.2 and error.max() < 3.0


def test_a_skewed_lens_has_no_opencv_model() -> None:
    from autoware_carla_scenario.driver.base import DriverCameraLens

    from ._ftheta_lens import COSMOS3_FRONT_WIDE

    lens = DriverCameraLens.from_mapping(
        {**COSMOS3_FRONT_WIDE, "linear_cde": [1.0, 0.0, 0.1]}
    )
    with pytest.raises(ValueError, match="no OpenCV model"):
        t4.opencv_of_ftheta(lens, 832, 480)


def _skewed_lens_camera(logical_id: str = "cam_front") -> DriverCameraConfig:
    """A camera whose F-theta lens is skewed in its rows: no OpenCV model."""
    from autoware_carla_scenario.driver.base import DriverCameraLens

    from ._ftheta_lens import COSMOS3_FRONT_WIDE

    lens = DriverCameraLens.from_mapping(
        {**COSMOS3_FRONT_WIDE, "linear_cde": [1.0, 0.0, 0.01]}
    )
    return DriverCameraConfig(
        logical_id=logical_id, image_width=832, image_height=480, lens=lens
    )


@pytest.mark.parametrize(
    ("type_id", "base_type", "wheels", "category"),
    [
        ("walker.pedestrian.0001", "", 0, "pedestrian"),
        ("vehicle.tesla.model3", "car", 4, "car"),
        ("vehicle.mercedes.sprinter", "Van", 4, "car"),
        ("vehicle.carlamotors.firetruck", "truck", 4, "truck"),
        ("vehicle.mitsubishi.fusorosa", "bus", 4, "bus"),
        ("vehicle.diamondback.century", "bicycle", 2, "bicycle"),
        ("vehicle.yamaha.yzf", "", 2, "motorcycle"),
        ("vehicle.unknown", "", 4, "car"),
    ],
)
def test_blueprints_map_to_t4_categories(
    type_id: str, base_type: str, wheels: int, category: str
) -> None:
    assert category_of(type_id, base_type, wheels) == category


def test_a_run_refuses_t4_without_the_writer(monkeypatch: pytest.MonkeyPatch) -> None:
    from autoware_carla_scenario.examples import run  # noqa: PLC0415

    def missing(name: str) -> Any:
        raise ImportError(name)

    monkeypatch.setattr(t4.importlib, "import_module", missing)
    assert run.build_t4_recorder(OmegaConf.create({"t4": {"enabled": False}})) is None
    enabled = OmegaConf.create({"t4": {"enabled": True}, "driver": {}})
    with pytest.raises(T4UnavailableError, match=r"autoware-carla-scenario\[t4\]"):
        run.build_t4_recorder(enabled)


def test_a_run_builds_the_recorder_from_its_driver_config() -> None:
    from autoware_carla_scenario.examples import run  # noqa: PLC0415

    cfg = OmegaConf.create(
        {
            "t4": {"enabled": True, "max_distance_m": 80.0},
            "driver": {
                "policy_timestep_s": 0.05,
                "lidars": [{"logical_id": "lidar_top", "position_z": 1.9}],
            },
        }
    )
    recorder = run.build_t4_recorder(cfg)
    assert recorder is not None
    assert recorder.settings.interval_ticks == 1
    assert recorder.settings.max_distance_m == 80.0
    assert [c.position_z for c in recorder.settings.lidars] == [1.9]
    with pytest.raises(ValueError, match="'driver' config group"):
        run.build_t4_recorder(OmegaConf.create({"t4": {"enabled": True}}))


# ---------------------------------------------------------------------------
# A fake world
# ---------------------------------------------------------------------------


def _xyz(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> SimpleNamespace:
    return SimpleNamespace(x=x, y=y, z=z)


def _transform(x: float, y: float, z: float, yaw: float = 0.0) -> SimpleNamespace:
    return SimpleNamespace(
        location=_xyz(x, y, z), rotation=SimpleNamespace(roll=0.0, pitch=0.0, yaw=yaw)
    )


class _Actor:
    def __init__(
        self,
        actor_id: int,
        type_id: str,
        extent: tuple[float, float, float],
        attributes: Optional[dict[str, str]] = None,
    ) -> None:
        self.id = actor_id
        self.type_id = type_id
        self.attributes = attributes or {}
        self.bounding_box = SimpleNamespace(
            location=_xyz(0.0, 0.0, extent[2]), extent=_xyz(*extent)
        )

    def get_physics_control(self) -> Any:
        raise RuntimeError("no physics in a fake")

    def get_control(self) -> SimpleNamespace:
        return SimpleNamespace(throttle=0.5, brake=0.0, steer=0.1, reverse=False)


class _ActorSnapshot:
    def __init__(self, actor_id: int, transform: Any, velocity: Any) -> None:
        self.id = actor_id
        self._transform = transform
        self._velocity = velocity

    def get_transform(self) -> Any:
        return self._transform

    def get_velocity(self) -> Any:
        return self._velocity

    def get_angular_velocity(self) -> Any:
        return _xyz()

    def get_acceleration(self) -> Any:
        return _xyz()


class _Snapshot(list):
    def __init__(self, frame: int, actors: list[_ActorSnapshot]) -> None:
        super().__init__(actors)
        self.frame = frame
        # 20 Hz, the framework's fixed step.
        self.timestamp = SimpleNamespace(elapsed_seconds=0.05 * frame)

    def find(self, actor_id: int) -> Optional[_ActorSnapshot]:
        return next((a for a in self if a.id == actor_id), None)


class _Sensor:
    def __init__(self, blueprint: str) -> None:
        self.blueprint = blueprint
        self.listener: Any = None
        self.destroyed = False

    def listen(self, callback: Any) -> None:
        self.listener = callback

    def stop(self) -> None:
        pass

    def destroy(self) -> None:
        self.destroyed = True


class _Blueprint:
    def __init__(self, name: str) -> None:
        self.name = name
        self.attributes: dict[str, str] = {}

    def set_attribute(self, name: str, value: str) -> None:
        self.attributes[name] = value

    def has_attribute(self, name: str) -> bool:
        return True


class _World:
    """The ego driving east at 10 m/s, a car keeping 10 m ahead in the next
    lane to its right, and a pedestrian far away."""

    def __init__(self) -> None:
        self.frame = 100
        self.ego = _Actor(
            1, "vehicle.lincoln.mkz", (2.4, 1.0, 0.75), {"role_name": "ego"}
        )
        self.actors = {
            1: self.ego,
            2: _Actor(2, "vehicle.tesla.model3", (2.0, 0.9, 0.7), {"base_type": "car"}),
            3: _Actor(3, "walker.pedestrian.0001", (0.3, 0.3, 0.9)),
            9: _Actor(9, "traffic.traffic_light", (0.5, 0.5, 2.0)),
        }
        self.sensors: list[_Sensor] = []

    def ego_x(self, frame: int) -> float:
        return 0.5 * (frame - 100)

    def get_snapshot(self) -> _Snapshot:
        x = self.ego_x(self.frame)
        return _Snapshot(
            self.frame,
            [
                _ActorSnapshot(1, _transform(x, 0.0, 0.0), _xyz(10.0)),
                _ActorSnapshot(2, _transform(x + 10.0, 3.5, 0.0), _xyz(10.0)),
                _ActorSnapshot(3, _transform(500.0, 0.0, 0.0), _xyz()),
                _ActorSnapshot(9, _transform(0.0, 0.0, 0.0), _xyz()),
            ],
        )

    def get_actors(self, ids: list[int]) -> list[_Actor]:
        return [self.actors[i] for i in ids if i in self.actors]

    def get_blueprint_library(self) -> SimpleNamespace:
        return SimpleNamespace(find=_Blueprint)

    def spawn_actor(
        self, blueprint: _Blueprint, transform: Any, attach_to: Any
    ) -> _Sensor:
        sensor = _Sensor(blueprint.name)
        self.sensors.append(sensor)
        return sensor

    def get_weather(self) -> SimpleNamespace:
        return SimpleNamespace(precipitation=0.0, fog_density=0.0, fog_distance=0.0)

    def sense(self) -> None:
        """What the sensors deliver on this frame."""
        for sensor in self.sensors:
            if sensor.blueprint == "sensor.lidar.ray_cast":
                # In the LiDAR's (left-handed) frame, 2.2 m up on the ego: two
                # points on the car ahead, one on nothing.
                points = np.array(
                    [
                        [10.0, 3.5, -1.5, 0.9],
                        [10.5, 3.3, -1.2, 0.8],
                        [30.0, 0.0, 0.0, 0.1],
                    ],
                    dtype=np.float32,
                )
                sensor.listener(
                    SimpleNamespace(frame=self.frame, raw_data=points.tobytes())
                )
            else:
                pixels = np.full((48, 64, 4), 200, dtype=np.uint8)
                sensor.listener(
                    SimpleNamespace(
                        frame=self.frame, width=64, height=48, raw_data=pixels.tobytes()
                    )
                )


OFFSETS = (1000.0, 2000.0, 30.0)


def _start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    world: "_World",
    driver: Optional[DriverClientConfig] = None,
    section: Optional[dict[str, Any]] = None,
    prepare: Optional[Callable[[Path], None]] = None,
) -> T4Recording:
    monkeypatch.setattr(t4, "_map_offset", lambda: OFFSETS)
    monkeypatch.setattr(carla_lidar, "_SWEEP_TIMEOUT", 0.05)
    lanelet2 = tmp_path / "map" / "lanelet2_map.osm"
    lanelet2.parent.mkdir()
    lanelet2.write_text("<osm/>")
    if prepare is not None:
        prepare(lanelet2.parent)
    recording = T4Recorder(
        T4Settings.from_driver(driver or _driver(), section or {})
    ).start(
        tmp_path / "out",
        "CutInScenario",
        world,  # type: ignore[arg-type]
        world.ego,  # type: ignore[arg-type]
        100,
        "CutInScenario",
        "nishishinjuku",
        lanelet2,
    )
    assert recording is not None
    return recording


def _record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    driver: Optional[DriverClientConfig] = None,
    section: Optional[dict[str, Any]] = None,
    world: Optional[_World] = None,
) -> tuple[Path, _World]:
    """Ten ticks of the fake world at 10 Hz (a sweep every other tick), with
    the recorder's own sensors on the ego."""
    world = world or _World()
    driver = driver or _driver()
    recording = _start(tmp_path, monkeypatch, world, driver, section)
    assert not recording.fed_by_driver
    assert len(world.sensors) == len(driver.lidars) + len(driver.cameras)
    for frame in range(101, 111):
        world.frame = frame
        if frame % 2 == 1:  # the sensors' ticks, from the one after they were spawned
            world.sense()
        recording.record(world)  # type: ignore[arg-type]
    assert recording.active
    assert recording.close() == dataset_path(tmp_path / "out", "CutInScenario")
    assert all(sensor.destroyed for sensor in world.sensors)
    return dataset_path(tmp_path / "out", "CutInScenario"), world


def _table(root: Path, name: str) -> list[dict[str, Any]]:
    return json.loads((root / "0" / "annotation" / f"{name}.json").read_text())


def test_a_key_frame_is_written_for_every_sweep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = _record(tmp_path, monkeypatch)
    samples = _table(root, "sample")
    assert len(samples) == 5
    stamps = [s["timestamp"] for s in samples]
    assert [b - a for a, b in zip(stamps, stamps[1:])] == [100_000] * 4
    channels = sorted(
        {sd["filename"].split("/")[1] for sd in _table(root, "sample_data")}
    )
    assert channels == ["CAM_FRONT", LIDAR_CHANNEL]
    assert (root / "0" / "map" / "lanelet2_map.osm").read_text() == "<osm/>"


@pytest.mark.parametrize("linked_out", [False, True])
def test_only_the_projector_the_run_reads_is_copied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, linked_out: bool
) -> None:
    """A descriptor linked from outside the map directory is ignored by the
    run (maps.resolver.projector_info_path), so the dataset does not ship it
    as the map's projection either (#1974)."""
    outside = tmp_path / "outside.yaml"
    outside.write_text("projector_type: MGRS\n")

    def prepare(directory: Path) -> None:
        info = directory / "map_projector_info.yaml"
        if linked_out:
            info.symlink_to(outside)
        else:
            info.write_text("projector_type: MGRS\n")

    recording = _start(tmp_path, monkeypatch, _World(), prepare=prepare)
    copied = (
        dataset_path(tmp_path / "out", "CutInScenario")
        / "0"
        / "map"
        / "map_projector_info.yaml"
    )
    # Before close(): a dataset with no key frame is not left on disk.
    assert copied.exists() is not linked_out
    recording.close()


def test_the_ego_pose_is_its_rear_axle_in_the_map_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, world = _record(tmp_path, monkeypatch)
    first = _table(root, "ego_pose")[0]
    rear = rear_axle_offset(world.ego)  # type: ignore[arg-type]
    np.testing.assert_allclose(
        first["translation"],
        [world.ego_x(101) + rear + OFFSETS[0], OFFSETS[1], OFFSETS[2]],
        atol=1e-9,
    )
    np.testing.assert_allclose(first["rotation"], [1.0, 0.0, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(first["twist"], [10.0, 0, 0, 0, 0, 0], atol=1e-9)


def test_the_boxes_are_the_road_users_near_the_ego(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, world = _record(tmp_path, monkeypatch)
    annotations = _table(root, "sample_annotation")
    # The car in every frame; the pedestrian 500 m away and the light never.
    assert len(annotations) == 5
    (instance,) = _table(root, "instance")
    assert instance["nbr_annotations"] == 5
    (category,) = _table(root, "category")
    assert category["name"] == "car"
    first = annotations[0]
    np.testing.assert_allclose(
        first["translation"],
        [world.ego_x(101) + 10.0 + OFFSETS[0], -3.5 + OFFSETS[1], 0.7 + OFFSETS[2]],
        atol=1e-9,
    )
    assert first["size"] == [1.8, 4.0, 1.4]  # width, length, height
    assert first["num_lidar_pts"] == 2


class _HidingWorld(_World):
    """The fake world with two more cars parked out of it, 500 m below the
    ground (a hidden spawn, a trajectory entity before its start): one is
    revealed 20 m ahead of the ego from frame 104 to 108 and hidden again
    after, the other stays hidden."""

    def __init__(self) -> None:
        super().__init__()
        self.actors[4] = _Actor(4, "vehicle.audi.tt", (2.0, 0.9, 0.7))
        self.actors[5] = _Actor(
            5, "vehicle.carlamotors.firetruck", (4.5, 1.3, 1.9), {"base_type": "truck"}
        )

    def revealed(self, frame: int) -> bool:
        return 104 <= frame <= 108

    def get_snapshot(self) -> _Snapshot:
        snapshot = super().get_snapshot()
        x = self.ego_x(self.frame)
        z = 0.0 if self.revealed(self.frame) else -500.0
        snapshot.append(_ActorSnapshot(4, _transform(x + 20.0, 0.0, z), _xyz(10.0)))
        snapshot.append(_ActorSnapshot(5, _transform(x + 20.0, 5.0, -500.0), _xyz()))
        return snapshot


def _boxes_by_instance(root: Path) -> dict[str, list[dict[str, Any]]]:
    boxes: dict[str, list[dict[str, Any]]] = {}
    for annotation in _table(root, "sample_annotation"):
        boxes.setdefault(annotation["instance_token"], []).append(annotation)
    return boxes


@pytest.mark.parametrize("section", [{"max_distance_m": None}, {}])
def test_a_hidden_actor_gets_no_box_until_it_is_revealed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, section: dict[str, Any]
) -> None:
    """An actor parked out of the world is not on the scene: no box, even with
    no distance limit (#908); revealed, it is annotated from the key frame it
    appears on, as one instance, until it is hidden again."""
    root, world = _record(tmp_path, monkeypatch, section=section, world=_HidingWorld())
    annotations = _table(root, "sample_annotation")
    # Every box is on the ground (the map's elevation offset, give or take a box).
    assert all(abs(a["translation"][2] - OFFSETS[2]) < 5.0 for a in annotations)
    instances = {i["token"]: i for i in _table(root, "instance")}
    # The car in every frame, the revealed car on two, the pedestrian 500 m
    # away only without a limit; the car that stays hidden never.
    unlimited = section.get("max_distance_m", 100.0) is None
    assert len(instances) == (3 if unlimited else 2)
    assert len(annotations) == (12 if unlimited else 7)
    # Registered but never boxed, the hidden truck leaves no category either.
    assert {c["name"] for c in _table(root, "category")} == (
        {"car", "pedestrian"} if unlimited else {"car"}
    )
    sample_frame = {
        s["token"]: 101 + 2 * n
        for n, s in enumerate(
            sorted(_table(root, "sample"), key=lambda s: s["timestamp"])
        )
    }
    (revealed,) = [
        boxes for boxes in _boxes_by_instance(root).values() if len(boxes) == 2
    ]
    assert sorted(sample_frame[a["sample_token"]] for a in revealed) == [105, 107]
    first, last = sorted(revealed, key=lambda a: sample_frame[a["sample_token"]])
    np.testing.assert_allclose(
        first["translation"][:2],
        [world.ego_x(105) + 20.0 + OFFSETS[0], OFFSETS[1]],
        atol=1e-9,
    )
    instance = instances[first["instance_token"]]
    assert instance["nbr_annotations"] == 2
    assert (instance["first_annotation_token"], instance["last_annotation_token"]) == (
        first["token"],
        last["token"],
    )
    assert (first["prev"], first["next"]) == ("", last["token"])
    assert (last["prev"], last["next"]) == (first["token"], "")


class _WalkingWorld(_World):
    """The fake world with the pedestrian walking east at 1.4 m/s beside the
    ego, reporting 0 as one on CARLA's walker controller does, and the car
    ahead reporting 7 m/s while it keeps up with the ego at 10.  With
    *hidden*, the pedestrian is under the map on those frames."""

    def __init__(self, hidden: tuple[int, ...] = ()) -> None:
        super().__init__()
        self.hidden = hidden

    def walker_x(self, frame: int) -> float:
        return 10.0 + 1.4 * 0.05 * (frame - 100)

    def get_snapshot(self) -> _Snapshot:
        snapshot = super().get_snapshot()
        z = -500.0 if self.frame in self.hidden else 0.0
        snapshot[1] = _ActorSnapshot(2, snapshot[1].get_transform(), _xyz(7.0))
        snapshot[2] = _ActorSnapshot(
            3, _transform(self.walker_x(self.frame), 3.0, z), _xyz()
        )
        return snapshot


def _velocities_by_category(root: Path) -> dict[str, list[list[float]]]:
    """Each category's box velocities, key frame by key frame."""
    samples = {s["token"]: s["timestamp"] for s in _table(root, "sample")}
    categories = {c["token"]: c["name"] for c in _table(root, "category")}
    instances = {
        i["token"]: categories[i["category_token"]] for i in _table(root, "instance")
    }
    found: dict[str, list[tuple[int, list[float]]]] = {}
    for a in _table(root, "sample_annotation"):
        found.setdefault(instances[a["instance_token"]], []).append(
            (samples[a["sample_token"]], a["velocity"])
        )
    return {name: [v for _, v in sorted(rows)] for name, rows in found.items()}


def test_a_walker_on_its_controller_is_annotated_walking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CARLA's walker controller places its walker, which reports 0 while it
    walks: its velocity is measured from where it stood on the key frame
    before (#924).  A vehicle's is the one CARLA reports."""
    root, _ = _record(tmp_path, monkeypatch, world=_WalkingWorld())
    velocities = _velocities_by_category(root)
    walker = velocities["pedestrian"]
    assert len(walker) == 5
    np.testing.assert_allclose(walker[0], [0.0, 0.0, 0.0], atol=1e-9)
    for velocity in walker[1:]:
        np.testing.assert_allclose(velocity, [1.4, 0.0, 0.0], atol=1e-6)
    for velocity in velocities["car"]:
        np.testing.assert_allclose(velocity, [7.0, 0.0, 0.0], atol=1e-9)


def test_a_walker_brought_in_from_under_the_map_is_no_spike(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A walker hidden under the map and brought in again has not walked
    there: the key frame it reappears on reads what CARLA reports, the next
    its walk."""
    world = _WalkingWorld(hidden=(105, 106))
    root, _ = _record(tmp_path, monkeypatch, world=world)
    walker = _velocities_by_category(root)["pedestrian"]
    # Key frames 101, 103, (105 hidden: no box), 107, 109.
    assert len(walker) == 4
    np.testing.assert_allclose(walker[1], [1.4, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(walker[2], [0.0, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(walker[3], [1.4, 0.0, 0.0], atol=1e-6)


def test_t4_devkit_loads_the_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t4_devkit = pytest.importorskip("t4_devkit")
    from t4_devkit.dataclass import LidarPointCloud  # noqa: PLC0415

    root, world = _record(tmp_path, monkeypatch)
    rear = rear_axle_offset(world.ego)  # type: ignore[arg-type]
    dataset = t4_devkit.T4Devkit(str(root))
    assert dataset.version == "0"
    assert len(dataset.sample) == 5

    sample = dataset.sample[0]
    path, boxes, intrinsic = dataset.get_sample_data(sample.data[LIDAR_CHANNEL])
    assert intrinsic is None
    (box,) = boxes
    assert box.semantic_label.name == "car"
    assert box.num_points == 2
    # In the ego's frame (LIDAR_CONCAT's): 10 m ahead of the actor, so
    # 10 - rear ahead of the rear axle, 3.5 m to the right, 0.7 m up.
    np.testing.assert_allclose(box.position, [10.0 - rear, -3.5, 0.7], atol=1e-6)
    points = LidarPointCloud.from_file(path).points
    assert points.shape == (4, 3)
    np.testing.assert_allclose(points[:3, 0], [10.0 - rear, -3.5, 0.7], atol=1e-5)

    path, boxes, intrinsic = dataset.get_sample_data(sample.data["CAM_FRONT"])
    np.testing.assert_allclose(
        intrinsic, [[32.0, 0.0, 31.5], [0.0, 32.0, 23.5], [0.0, 0.0, 1.0]]
    )
    assert Path(path).read_bytes()[:2] == b"\xff\xd8"
    # The car is ahead and to the right: in the optical frame, +z and +x.
    (box,) = boxes
    assert box.position[2] > 0.0 and box.position[0] > 0.0


def test_the_hyperion_rig_is_written_and_read_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``driver=hyperion`` on an ego no driver policy drives: every camera of
    the rig has its channel, frames and mount in the dataset."""
    t4_devkit = pytest.importorskip("t4_devkit")

    from .test_video_removed import _shipped

    cfg = _shipped(["driver=hyperion"])
    driver = DriverClientConfig.from_mapping(cfg.driver)
    root, world = _record(tmp_path, monkeypatch, driver)
    rear = rear_axle_offset(world.ego)  # type: ignore[arg-type]
    dataset = t4_devkit.T4Devkit(str(root))
    channels = {camera.logical_id.upper(): camera for camera in driver.cameras}
    assert len(channels) == 7
    for sample in dataset.sample:
        assert set(sample.data) == {LIDAR_CHANNEL, *channels}
    for channel, camera in channels.items():
        data = dataset.get("sample_data", dataset.sample[0].data[channel])
        mount = dataset.get("calibrated_sensor", data.calibrated_sensor_token)
        focal = 960.0 / np.tan(np.radians(camera.fov / 2.0))
        np.testing.assert_allclose(
            mount.camera_intrinsic,
            [[focal, 0.0, 959.5], [0.0, focal, 539.5], [0.0, 0.0, 1.0]],
        )
        np.testing.assert_allclose(
            mount.translation,
            [camera.position_x - rear, -camera.position_y, camera.position_z],
            atol=1e-6,
        )
        # The optical axis in base_link: CARLA's yaw is right positive.
        yaw = np.radians(-camera.yaw)
        np.testing.assert_allclose(
            mount.rotation.rotation_matrix[:, 2],
            [np.cos(yaw), np.sin(yaw), 0.0],
            atol=1e-6,
        )


def test_a_lens_camera_is_calibrated_with_its_opencv_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autoware_carla_scenario.driver.base import DriverCameraLens

    from ._ftheta_lens import COSMOS3_FRONT_WIDE

    lens = DriverCameraLens.from_mapping(COSMOS3_FRONT_WIDE)
    camera = DriverCameraConfig(
        logical_id="cam_front", image_width=832, image_height=480, lens=lens
    )
    root, _ = _record(tmp_path, monkeypatch, _driver(cameras=(camera,)))
    intrinsic, distortion, _, _ = t4.opencv_of_ftheta(lens, 832, 480)
    sensors = {s["token"]: s["channel"] for s in _table(root, "sensor")}
    (calibrated,) = [
        c
        for c in _table(root, "calibrated_sensor")
        if sensors[c["sensor_token"]] == "CAM_FRONT"
    ]
    np.testing.assert_allclose(calibrated["camera_intrinsic"], intrinsic)
    np.testing.assert_allclose(calibrated["camera_distortion"], distortion)


def test_the_dataset_passes_t4_devkits_sanity_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("t4_devkit")
    from t4_devkit.sanity import sanity_check  # noqa: PLC0415

    root, _ = _record(tmp_path, monkeypatch)
    result = sanity_check(str(root))
    assert result.is_passed()
    reports = result.reports
    assert reports
    errors = [r for r in reports if r.severity.is_error() and r.status.name == "FAILED"]
    assert errors == []
    warnings = {r.id for r in reports if r.status.name == "FAILED"}
    # A simulated run has no ROS bag and no point cloud map.
    assert warnings <= {"STR005", "STR009"}


def test_a_recording_that_cannot_start_is_none(tmp_path: Path) -> None:
    out = tmp_path / "out"
    (dataset_path(out, "Run") / "0" / "annotation").mkdir(parents=True)
    world = _World()
    recorder = T4Recorder(T4Settings.from_driver(_driver(), {}))
    recording = recorder.start(out, "Run", world, world.ego, 100)  # type: ignore[arg-type]
    assert recording is None
    assert world.sensors == []


def test_a_lens_the_writer_cannot_express_leaves_nothing_on_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Settings built past their check (the issue's repro once was): the
    recording is refused before the writer makes its directory (#1686)."""
    monkeypatch.setattr(T4Settings, "_check_lenses", lambda self: None)
    settings = T4Settings.from_driver(_driver(cameras=(_skewed_lens_camera(),)), {})
    out = tmp_path / "out"
    world = _World()
    recording = T4Recorder(settings).start(out, "Run", world, world.ego, 100)  # type: ignore[arg-type]
    assert recording is None
    assert not dataset_path(out, "Run").exists()
    assert world.sensors == []


def _camera(logical_id: str, yaw: float = 0.0) -> DriverCameraConfig:
    return DriverCameraConfig(
        logical_id=logical_id,
        image_width=64,
        image_height=48,
        fov=90.0,
        position_x=1.0,
        position_z=1.6,
        yaw=yaw,
    )


@pytest.mark.parametrize(
    ("ids", "lidars", "match"),
    [
        # Unique to the driver config, one channel to the writer (#4105).
        (
            ("front", "FRONT"),
            False,
            r"^t4: camera 'FRONT' .* channel 'FRONT' .* taken by camera 'front'",
        ),
        (
            ("cam_Front", "CAM_FRONT"),
            True,
            r"camera 'CAM_FRONT' .* taken by camera 'cam_Front'",
        ),
        # str.upper() makes one channel of two ids that differ in more than
        # case: "ß" is "SS".
        (("straße", "STRASSE"), False, r"camera 'STRASSE' .* 'STRASSE'"),
        # The LiDARs' cloud is a channel of its own.
        (
            ("lidar_concat",),
            True,
            r"^t4: camera 'lidar_concat' .* 'LIDAR_CONCAT' .* the LiDARs' sweeps",
        ),
        # Channels the writer refuses: invalid sensor channel.
        (("cam/front",), False, r"^t4: camera 'cam/front' .* 'CAM/FRONT' .*refuses"),
        (("cam\\front",), False, r"camera 'cam\\front' .*refuses"),
        ((".front",), False, r"camera '\.front' .*refuses"),
        (("..",), False, r"camera '\.\.' .*refuses"),
    ],
)
def test_settings_refuse_cameras_the_writer_cannot_declare(
    ids: tuple[str, ...], lidars: bool, match: str
) -> None:
    """Before, every run of the batch logged the writer's refusal and wrote
    no dataset (``T4Recorder.start`` returns None) (#4105)."""
    cameras = tuple(_camera(i, 90.0 * k) for k, i in enumerate(ids))
    driver = _driver(cameras=cameras, **({} if lidars else {"lidars": ()}))
    with pytest.raises(ValueError, match=match):
        T4Settings.from_driver(driver, {"enabled": True})


@pytest.mark.parametrize(
    ("ids", "lidars"),
    [
        (("cam_front",), True),
        (("camera_front_wide_120fov", "camera_rear_tele_30fov"), True),
        # Ids that differ beyond their case, and ones the writer takes.
        (("front", "front_2", "front-2", "front.2", "front 2", "a."), True),
        (("cam_front", "lidar_top", "LIDAR_TOP_2"), True),
        # No LiDAR, so no LIDAR_CONCAT: a camera may take that channel.
        (("lidar_concat",), False),
    ],
)
def test_cameras_the_writer_declares_start_a_recording(
    tmp_path: Path, ids: tuple[str, ...], lidars: bool
) -> None:
    """The check refuses nothing the writer takes: each of these starts."""
    cameras = tuple(_camera(i) for i in ids)
    driver = _driver(cameras=cameras, **({} if lidars else {"lidars": ()}))
    settings = T4Settings.from_driver(driver, {"enabled": True})
    world = _World()
    recording = T4Recorder(settings).start(
        tmp_path / "out", "Run", world, world.ego, 100
    )  # type: ignore[arg-type]
    assert recording is not None
    recording.close()


@pytest.mark.parametrize(
    "channel",
    [
        "",
        ".",
        "..",
        "...",
        ".A",
        ". ",
        " .",
        "A.",
        "A..B",
        "/",
        "A/B",
        "A/",
        "/A",
        "\\",
        "A\\B",
        "A\0B",
        "A B",
        "A-B",
        "A:B",
        "A*B",
        "\u00c4",
        "A\tB",
        "LIDAR_TOP",
        "CAM_FRONT",
    ]
    + [f"A{chr(c)}B" for c in range(32, 127)],
)
def test_the_channel_rule_is_the_writers(tmp_path: Path, channel: str) -> None:
    """``_channel_refused`` refuses exactly the channels the installed writer
    refuses to declare."""
    from autoware_carla_scenario.t4_settings import _channel_refused

    writer = writer_module.T4Writer(tmp_path / "ds", scene_name="s")
    try:
        writer.add_sensor(channel, "lidar", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
    except ValueError:
        refused = True
    else:
        refused = False
    assert _channel_refused(channel) == refused


def test_a_recording_that_fails_after_its_writer_leaves_nothing_on_disk(
    tmp_path: Path,
) -> None:
    class _NoSensorWorld(_World):
        def spawn_actor(self, blueprint: Any, transform: Any, attach_to: Any) -> Any:
            if blueprint.name.startswith("sensor.camera"):
                raise RuntimeError("no camera in this world")
            return super().spawn_actor(blueprint, transform, attach_to)

    out = tmp_path / "out"
    world = _NoSensorWorld()
    recorder = T4Recorder(T4Settings.from_driver(_driver(), {}))
    recording = recorder.start(out, "Run", world, world.ego, 100)  # type: ignore[arg-type]
    assert recording is None
    assert not dataset_path(out, "Run").exists()
    assert world.sensors and all(sensor.destroyed for sensor in world.sensors)


def test_a_recording_that_cannot_start_keeps_a_directory_it_did_not_make(
    tmp_path: Path,
) -> None:
    out = tmp_path / "out"
    kept = dataset_path(out, "Run") / "0" / "annotation" / "kept.json"
    kept.parent.mkdir(parents=True)
    kept.write_text("{}")
    world = _World()
    recorder = T4Recorder(T4Settings.from_driver(_driver(), {}))
    assert recorder.start(out, "Run", world, world.ego, 100) is None  # type: ignore[arg-type]
    assert kept.read_text() == "{}"


@pytest.mark.parametrize("existed", [False, True])
def test_a_dataset_that_cannot_be_finished_leaves_no_directory_it_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, existed: bool
) -> None:
    """A run with no key frame cannot be finished: the tree the writer began
    (the map copied in) is no dataset, and goes -- unless the directory was
    there before the recording started (#2617)."""
    root = dataset_path(tmp_path / "out", "CutInScenario")
    if existed:
        root.mkdir(parents=True)
    recording = _start(tmp_path, monkeypatch, _World())
    assert (root / "0").is_dir()
    assert recording.close() is None
    assert root.is_dir() is existed


def test_a_camera_that_cannot_be_stopped_is_still_destroyed() -> None:
    """(#2617; as npc_collisions._release does.)"""

    class _Unstoppable(_Sensor):
        def stop(self) -> None:
            raise RuntimeError("stopping failed")

    sensor = _Unstoppable("sensor.camera.rgb")
    config = T4Settings.from_driver(_driver(), {}).cameras[0][1]
    camera = t4._FrameCamera(config, 1)  # noqa: SLF001
    camera._sensor = sensor  # noqa: SLF001
    with pytest.raises(RuntimeError, match="stopping failed"):
        camera.destroy()
    assert sensor.destroyed
    camera.destroy()  # once only


def test_a_driver_policys_ego_feeds_the_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a driver policy's ego, the dataset puts no sensor on it: it takes
    the sweeps (rig frame) and the JPEG frames the policy is sent."""
    world = _World()
    t4.offer_driver_sensors(-1.25)
    try:
        recording = _start(tmp_path, monkeypatch, world)
    finally:
        t4.withdraw_driver_sensors()
    assert recording.fed_by_driver
    assert t4.active_recording() is recording
    assert world.sensors == []
    jpeg = _jpeg()
    for frame in range(101, 111):
        world.frame = frame
        if frame % 2 == 1:  # the policy's steps
            recording.feed_lidar(
                frame, np.array([[11.25, -3.5, 0.7, 0.9]], dtype=np.float32)
            )
            recording.feed_camera_jpeg(frame, "cam_front", jpeg)
        recording.record(world)  # type: ignore[arg-type]
    root = recording.close()
    assert root is not None
    assert t4.active_recording() is None

    assert len(_table(root, "sample")) == 5
    first = _table(root, "ego_pose")[0]
    np.testing.assert_allclose(
        first["translation"][0], world.ego_x(101) - 1.25 + OFFSETS[0], atol=1e-9
    )
    (camera,) = [s for s in _table(root, "sample_data") if s["fileformat"] == "jpg"][:1]
    assert (root / "0" / camera["filename"]).read_bytes() == jpeg
    assert (camera["width"], camera["height"]) == (64, 48)
    assert [a["num_lidar_pts"] for a in _table(root, "sample_annotation")] == [1] * 5


def _fed_camera_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    sweep_age: Optional[int],
    camera_age: int,
) -> Path:
    """A driver policy's ego feeding, on its steps (odd frames), a camera frame
    rendered *camera_age* ticks before, and a sweep taken *sweep_age* ticks
    before (none when ``None``)."""
    world = _World()
    jpeg = _jpeg()
    t4.offer_driver_sensors(-1.25)
    try:
        recording = _start(tmp_path, monkeypatch, world)
    finally:
        t4.withdraw_driver_sensors()
    for frame in range(100, 111):
        world.frame = frame
        if frame % 2 == 1:
            if sweep_age is not None:
                recording.feed_lidar(
                    frame,
                    np.array([[11.25, -3.5, 0.7, 0.9]], dtype=np.float32),
                    taken_on=frame - sweep_age,
                )
            recording.feed_camera_jpeg(
                frame, "cam_front", jpeg, taken_on=frame - camera_age
            )
        recording.record(world)  # type: ignore[arg-type]
    root = recording.close()
    assert root is not None
    return root


def _jpg_timestamps(root: Path) -> list[int]:
    return sorted(
        s["timestamp"] for s in _table(root, "sample_data") if s["fileformat"] == "jpg"
    )


@pytest.mark.parametrize("sweep_age", [1, None])
def test_a_fed_camera_frame_from_the_tick_before_is_on_that_ticks_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sweep_age: Optional[int]
) -> None:
    """A camera frame rendered a tick before the policy step is written on that
    tick's sample, with the sweep taken then, or alone without a LiDAR (#951)."""
    root = _fed_camera_run(tmp_path, monkeypatch, sweep_age=sweep_age, camera_age=1)
    samples = sorted(s["timestamp"] for s in _table(root, "sample"))
    assert len(samples) == 5
    # On frames 100, 102, ...: the frames the camera rendered on.
    assert [t - samples[0] for t in samples] == [0, 100_000, 200_000, 300_000, 400_000]
    assert _jpg_timestamps(root) == samples


@pytest.mark.parametrize(("sweep_age", "camera_age"), [(0, 1), (1, 0)])
def test_a_fed_camera_frame_off_the_sweeps_tick_goes_on_the_steps_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sweep_age: int, camera_age: int
) -> None:
    """A camera frame rendered on another tick than the key frame's sweep -- a
    20 fps camera beside a LiDAR sweeping on the tick before the policy step,
    or a 10 fps one on the other phase -- is still written, on the step's key
    frame: dropping it would lose every frame of such a camera (#951)."""
    root = _fed_camera_run(
        tmp_path, monkeypatch, sweep_age=sweep_age, camera_age=camera_age
    )
    samples = sorted(s["timestamp"] for s in _table(root, "sample"))
    assert len(samples) == 5
    assert _jpg_timestamps(root) == samples


def test_the_camera_a_policy_is_told_of_is_the_one_the_dataset_calibrates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ``rig_to_camera`` a driver policy is declared and the dataset's
    calibration of the same mount are one pose: both off the rear axle, with
    the mount relative to the actor origin, where CARLA attaches the camera."""
    from carla_driver_interface.geometry import Pose

    from autoware_carla_scenario.driver.egodriver_client import EgoDriverGrpcClient

    camera = DriverCameraConfig(
        logical_id="cam_front",
        image_width=64,
        image_height=48,
        fov=90.0,
        position_x=1.5,
        position_y=0.3,
        position_z=1.6,
        roll=2.0,
        pitch=-5.0,
        yaw=15.0,
    )
    driver = _driver(cameras=(camera,))
    world = _World()
    t4.offer_driver_sensors(-1.25)
    try:
        recording = _start(tmp_path, monkeypatch, world, driver)
    finally:
        t4.withdraw_driver_sensors()
    jpeg = _jpeg()
    for frame in range(101, 105):
        world.frame = frame
        if frame % 2 == 1:  # the policy's steps
            recording.feed_lidar(
                frame, np.array([[11.25, -3.5, 0.7, 0.9]], dtype=np.float32)
            )
            recording.feed_camera_jpeg(frame, "cam_front", jpeg)
        recording.record(world)  # type: ignore[arg-type]
    root = recording.close()
    assert root is not None
    sensors = {s["token"]: s["channel"] for s in _table(root, "sensor")}
    (calibrated,) = [
        c
        for c in _table(root, "calibrated_sensor")
        if sensors[c["sensor_token"]] == "CAM_FRONT"
    ]

    (spec,) = EgoDriverGrpcClient(driver)._camera_specs(-1.25)  # noqa: SLF001
    advertised = Pose.from_proto(spec.rig_to_camera)
    np.testing.assert_allclose(
        calibrated["translation"], advertised.position, atol=1e-6
    )
    w, x, y, z = calibrated["rotation"]
    quat = np.array([x, y, z, w])
    # q and -q are one rotation.
    sign = 1.0 if float(np.dot(quat, advertised.quat_xyzw)) >= 0.0 else -1.0
    np.testing.assert_allclose(sign * quat, advertised.quat_xyzw, atol=1e-6)


def test_a_recording_after_a_driver_fed_one_is_not_fed_by_a_driver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The driver entity withdraws its offer when its scenario ends, so the next
    recording in the process puts sensors on the ego itself."""
    (tmp_path / "fed").mkdir()
    (tmp_path / "plain").mkdir()
    fed_world = _World()
    t4.offer_driver_sensors(-1.25)
    try:
        fed = _start(tmp_path / "fed", monkeypatch, fed_world)
    finally:
        t4.withdraw_driver_sensors()
    assert fed.fed_by_driver
    fed.close()
    world = _World()
    recording = _start(tmp_path / "plain", monkeypatch, world)
    assert not recording.fed_by_driver
    assert len(world.sensors) == 2


def _fed_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, age: int
) -> tuple[Path, _World]:
    """A driver policy's ego feeding, on its steps (odd frames), a sweep taken
    *age* ticks before, and a camera frame."""
    world = _World()
    jpeg = _jpeg()
    t4.offer_driver_sensors(-1.25)
    try:
        recording = _start(tmp_path, monkeypatch, world)
    finally:
        t4.withdraw_driver_sensors()
    for frame in range(100, 111):
        world.frame = frame
        if frame % 2 == 1:
            recording.feed_lidar(
                frame,
                np.array([[11.25, -3.5, 0.7, 0.9]], dtype=np.float32),
                taken_on=frame - age,
            )
            recording.feed_camera_jpeg(frame, "cam_front", jpeg)
        recording.record(world)  # type: ignore[arg-type]
    root = recording.close()
    assert root is not None
    return root, world


def test_a_fed_sweep_from_the_tick_before_is_on_that_ticks_pose_and_boxes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The policy can be handed a sweep taken a tick before its step: the sample
    is that tick's, as with the recorder's own LiDARs (#950)."""
    root, world = _fed_run(tmp_path, monkeypatch, age=1)
    samples = sorted(_table(root, "sample"), key=lambda s: s["timestamp"])
    assert len(samples) == 5
    steps = [s["timestamp"] - samples[0]["timestamp"] for s in samples]
    assert steps == [0, 100_000, 200_000, 300_000, 400_000]
    poses = sorted(_table(root, "ego_pose"), key=lambda p: p["timestamp"])
    for pose, frame in zip(poses, range(100, 110, 2)):
        np.testing.assert_allclose(
            pose["translation"][0], world.ego_x(frame) - 1.25 + OFFSETS[0], atol=1e-9
        )
    lidar = [s for s in _table(root, "sample_data") if s["fileformat"] != "jpg"]
    assert len(lidar) == 5
    cars = sorted(
        (a for a in _table(root, "sample_annotation") if a["num_lidar_pts"]),
        key=lambda a: a["translation"][0],
    )
    assert len(cars) == 5
    for car, frame in zip(cars, range(100, 110, 2)):
        # The car keeps 10 m ahead of the ego's origin: on the sweep's frame.
        np.testing.assert_allclose(
            car["translation"][0], world.ego_x(frame) + 10.0 + OFFSETS[0], atol=1e-6
        )


def test_a_fed_sweep_of_the_step_itself_is_on_the_steps_pose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, world = _fed_run(tmp_path, monkeypatch, age=0)
    poses = sorted(_table(root, "ego_pose"), key=lambda p: p["timestamp"])
    assert len(poses) == 5
    for pose, frame in zip(poses, range(101, 111, 2)):
        np.testing.assert_allclose(
            pose["translation"][0], world.ego_x(frame) - 1.25 + OFFSETS[0], atol=1e-9
        )


def test_a_fed_sweep_from_before_the_recording_is_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A sweep from before the recording started, or not after the key frame
    written last, is dropped with a debug log saying so, not that its snapshot
    is missing (#2362); the step's frame is written without it."""
    with caplog.at_level("DEBUG", logger=t4.logger.name):
        root, world = _fed_run(tmp_path, monkeypatch, age=50)
    assert (
        "a sweep taken on frame 51, fed on frame 101, is not after frame 99"
        in caplog.text
    )
    assert "no snapshot" not in caplog.text
    poses = sorted(_table(root, "ego_pose"), key=lambda p: p["timestamp"])
    assert len(poses) == 5
    np.testing.assert_allclose(
        poses[0]["translation"][0], world.ego_x(101) - 1.25 + OFFSETS[0], atol=1e-9
    )
    assert all(s["fileformat"] == "jpg" for s in _table(root, "sample_data"))


def test_a_fed_sweep_taken_on_the_start_frame_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The runner starts the recording on the clock's first frame and records
    from the tick after it: a sweep taken on the start frame, fed on the next
    tick, is the first key frame's, on the start frame's pose (#2452)."""
    world = _World()
    jpeg = _jpeg()
    t4.offer_driver_sensors(-1.25)
    try:
        recording = _start(tmp_path, monkeypatch, world)
    finally:
        t4.withdraw_driver_sensors()
    with caplog.at_level("DEBUG", logger=t4.logger.name):
        # No record() on frame 100, as in the runner.
        for frame in range(101, 106):
            world.frame = frame
            if frame % 2 == 1:
                recording.feed_lidar(
                    frame,
                    np.array([[11.25, -3.5, 0.7, 0.9]], dtype=np.float32),
                    taken_on=frame - 1,
                )
                recording.feed_camera_jpeg(frame, "cam_front", jpeg)
            recording.record(world)  # type: ignore[arg-type]
    root = recording.close()
    assert root is not None
    assert "no snapshot" not in caplog.text
    poses = sorted(_table(root, "ego_pose"), key=lambda p: p["timestamp"])
    assert len(poses) == 3
    np.testing.assert_allclose(
        poses[0]["translation"][0], world.ego_x(100) - 1.25 + OFFSETS[0], atol=1e-9
    )
    lidar = [s for s in _table(root, "sample_data") if s["fileformat"] != "jpg"]
    assert len(lidar) == 3


class _SteeringActor(_Actor):
    """An ego whose control changes every tick: its throttle is the frame's
    hundredth part past frame 100."""

    def __init__(self, world: "_World") -> None:
        super().__init__(
            1, "vehicle.lincoln.mkz", (2.4, 1.0, 0.75), {"role_name": "ego"}
        )
        self._world = world

    def get_control(self) -> SimpleNamespace:
        throttle = 0.01 * (self._world.frame - 100)
        return SimpleNamespace(throttle=throttle, brake=0.0, steer=0.0, reverse=False)


def test_vehicle_state_is_the_key_frames_control(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A key frame from a tick before it is written has the pedals of its own
    tick, as its speed and pose are, not the ego's control when it is written
    (#2452)."""
    world = _World()
    world.ego = _SteeringActor(world)
    world.actors[1] = world.ego
    t4.offer_driver_sensors(-1.25)
    try:
        recording = _start(tmp_path, monkeypatch, world)
    finally:
        t4.withdraw_driver_sensors()
    for frame in range(101, 108):
        world.frame = frame
        if frame % 2 == 1:
            recording.feed_lidar(
                frame,
                np.array([[11.25, -3.5, 0.7, 0.9]], dtype=np.float32),
                taken_on=frame - 1,
            )
        recording.record(world)  # type: ignore[arg-type]
    root = recording.close()
    assert root is not None
    states = sorted(_table(root, "vehicle_state"), key=lambda v: v["timestamp"])
    # Key frames 100, 102, 104 and 106, written on frames 101, 103, 105, 107.
    assert [state["accel_pedal"] for state in states] == pytest.approx(
        [0.0, 2.0, 4.0, 6.0]
    )


def test_a_sweep_fed_again_after_its_key_frame_is_not_new(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A driver entity feeds the LiDAR's latest sweep on every tick: fed again
    after its key frame is written, the sweep is dropped as not new, not as
    missing its snapshot (#2362), and nothing more is written."""
    world = _World()
    t4.offer_driver_sensors(-1.25)
    try:
        recording = _start(tmp_path, monkeypatch, world)
    finally:
        t4.withdraw_driver_sensors()
    sweep = np.array([[11.25, -3.5, 0.7, 0.9]], dtype=np.float32)
    with caplog.at_level("DEBUG", logger=t4.logger.name):
        for frame in range(100, 106):
            world.frame = frame
            if frame % 2 == 1:
                recording.feed_lidar(frame, sweep, taken_on=101)
            recording.record(world)  # type: ignore[arg-type]
    root = recording.close()
    assert root is not None
    assert "no snapshot" not in caplog.text
    for frame in (103, 105):
        assert (
            f"a sweep taken on frame 101, fed on frame {frame}, is not after "
            "frame 101" in caplog.text
        )
    assert len(_table(root, "sample")) == 1
    assert len(_table(root, "sample_data")) == 1


def test_a_new_fed_sweep_whose_snapshot_is_gone_is_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A sweep after the key frame written last whose frame's snapshot the
    recording no longer holds is dropped as missing it; the step's frame is
    written without it."""
    world = _World()
    jpeg = _jpeg()
    t4.offer_driver_sensors(-1.25)
    try:
        recording = _start(tmp_path, monkeypatch, world)
    finally:
        t4.withdraw_driver_sensors()
    with caplog.at_level("DEBUG", logger=t4.logger.name):
        for frame in range(100, 108):
            world.frame = frame
            if frame == 107:
                recording.feed_lidar(
                    frame,
                    np.array([[11.25, -3.5, 0.7, 0.9]], dtype=np.float32),
                    taken_on=101,
                )
                recording.feed_camera_jpeg(frame, "cam_front", jpeg)
            recording.record(world)  # type: ignore[arg-type]
    root = recording.close()
    assert root is not None
    assert "no snapshot of frame 101 for a sweep fed on frame 107" in caplog.text
    assert "is not after" not in caplog.text
    assert len(_table(root, "sample")) == 1
    assert all(s["fileformat"] == "jpg" for s in _table(root, "sample_data"))


def _jpeg() -> bytes:
    import cv2  # noqa: PLC0415

    ok, encoded = cv2.imencode(".jpg", np.zeros((48, 64, 3), dtype=np.uint8))
    assert ok
    return encoded.tobytes()


def _sweeps(root: Path) -> list[np.ndarray]:
    """Every sweep of the dataset, oldest first: T4's ``float32`` ``(x, y, z,
    intensity, ring)`` per point."""
    lidar = sorted(
        (s for s in _table(root, "sample_data") if s["fileformat"] != "jpg"),
        key=lambda s: s["timestamp"],
    )
    return [
        np.fromfile(root / "0" / s["filename"], dtype=np.float32).reshape(-1, 5)
        for s in lidar
    ]


def test_the_recorders_own_sweeps_are_on_t4s_intensity_scale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CARLA's intensity (0-1) is written on T4's 0-255 scale, as the T4Scenes
    write it (#2237): 0.9 is 229.5, not a nearly black 0.9."""
    root, _ = _record(tmp_path, monkeypatch)
    sweeps = _sweeps(root)
    assert len(sweeps) == 5
    for sweep in sweeps:
        np.testing.assert_allclose(
            sorted(sweep[:, 3]),
            sorted(
                np.array([0.9, 0.8, 0.1], np.float32) * np.float32(t4.INTENSITY_SCALE)
            ),
            rtol=1e-6,
        )


def test_a_fed_sweep_is_on_t4s_intensity_scale_and_left_as_fed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The sweep a driver policy is sent is scaled once, into the dataset: the
    policy's own array keeps CARLA's 0-1."""
    world = _World()
    t4.offer_driver_sensors(-1.25)
    try:
        recording = _start(tmp_path, monkeypatch, world)
    finally:
        t4.withdraw_driver_sensors()
    fed: list[np.ndarray] = []
    for frame in range(101, 105):
        world.frame = frame
        if frame % 2 == 1:
            points = np.array([[11.25, -3.5, 0.7, 0.5]], dtype=np.float32)
            fed.append(points)
            recording.feed_lidar(frame, points)
        recording.record(world)  # type: ignore[arg-type]
    root = recording.close()
    assert root is not None
    assert [float(sweep[0, 3]) for sweep in _sweeps(root)] == [127.5, 127.5]
    assert all(float(points[0, 3]) == 0.5 for points in fed)


def test_t4_lidar_points_scale_a_copy() -> None:
    points = np.array([[1.0, 2.0, 3.0, 0.5]], dtype=np.float32)
    out = t4.t4_lidar_points(points)
    assert out.dtype == np.float32 and out.shape == (1, 4)
    assert out.tolist() == [[1.0, 2.0, 3.0, 127.5]]
    assert points[0, 3] == 0.5


def test_a_camera_slower_than_the_policy_writes_no_empty_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A camera every 4 ticks and a policy every 2: every other step hands the
    policy the frame written already, which is dropped -- and with nothing
    else fed, that step is no sample (no pose-and-boxes-only key frame), and
    the next frame is still written (#2237)."""
    world = _World()
    jpeg = _jpeg()
    t4.offer_driver_sensors(-1.25)
    try:
        recording = _start(tmp_path, monkeypatch, world, _driver(lidars=()))
    finally:
        t4.withdraw_driver_sensors()
    rendered = -1
    with caplog.at_level("DEBUG", logger=t4.logger.name):
        for frame in range(100, 113):
            world.frame = frame
            if frame % 4 == 1:  # the camera's ticks: 101, 105, 109
                rendered = frame
            if frame % 2 == 1 and rendered >= 0:  # the policy's steps
                recording.feed_camera_jpeg(frame, "cam_front", jpeg, taken_on=rendered)
            recording.record(world)  # type: ignore[arg-type]
    root = recording.close()
    assert root is not None
    samples = sorted(s["timestamp"] for s in _table(root, "sample"))
    assert [t - samples[0] for t in samples] == [0, 200_000, 400_000]
    assert _jpg_timestamps(root) == samples
    assert "nothing fed on frame 103 can be written" in caplog.text


def _jpeg_of(value: int) -> bytes:
    """A JPEG frame of its own: grey at *value*, so each rendered frame's
    bytes tell it from the others."""
    import cv2  # noqa: PLC0415

    ok, encoded = cv2.imencode(".jpg", np.full((48, 64, 3), value, dtype=np.uint8))
    assert ok
    return encoded.tobytes()


def _written_jpegs(root: Path) -> dict[str, list[bytes]]:
    """Each camera channel's written frames, oldest first."""
    sensors = {s["token"]: s["channel"] for s in _table(root, "sensor")}
    channels = {
        c["token"]: sensors[c["sensor_token"]]
        for c in _table(root, "calibrated_sensor")
    }
    written: dict[str, list[tuple[int, bytes]]] = {}
    for row in _table(root, "sample_data"):
        if row["fileformat"] == "jpg":
            written.setdefault(channels[row["calibrated_sensor_token"]], []).append(
                (row["timestamp"], (root / "0" / row["filename"]).read_bytes())
            )
    return {
        channel: [jpeg for _, jpeg in sorted(frames)]
        for channel, frames in written.items()
    }


def test_a_camera_slower_than_the_policy_beside_an_older_sweep_is_written_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sweep a tick older than the step puts the key frame before the frame
    of a camera rendering every 4 ticks on the step itself; on the next step
    the policy is handed that frame again, which is after the key frame
    written last but is not written a second time (#2352)."""
    world = _World()
    t4.offer_driver_sensors(-1.25)
    try:
        recording = _start(tmp_path, monkeypatch, world)
    finally:
        t4.withdraw_driver_sensors()
    rendered = -1
    for frame in range(100, 113):
        world.frame = frame
        if frame % 4 == 3:  # the camera's ticks: 103, 107, 111
            rendered = frame
        if frame % 2 == 1:  # the policy's steps
            recording.feed_lidar(
                frame,
                np.array([[11.25, -3.5, 0.7, 0.9]], dtype=np.float32),
                taken_on=frame - 1,
            )
            if rendered >= 0:
                recording.feed_camera_jpeg(
                    frame, "cam_front", _jpeg_of(rendered), taken_on=rendered
                )
        recording.record(world)  # type: ignore[arg-type]
    root = recording.close()
    assert root is not None
    samples = sorted(s["timestamp"] for s in _table(root, "sample"))
    # A sample per sweep: frames 100, 102, ..., 110.
    assert [t - samples[0] for t in samples] == [i * 100_000 for i in range(6)]
    assert _written_jpegs(root) == {
        "CAM_FRONT": [_jpeg_of(103), _jpeg_of(107), _jpeg_of(111)]
    }


def test_two_cameras_at_other_rates_write_each_frame_once_a_step_apart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a LiDAR: a camera at the policy's rate, rendering a tick before
    each step, and one every 4 ticks on the step itself.  The slow camera's
    frame handed to the policy again on the next step is not written again,
    nor does it pull that step's key frame back onto its own tick -- the
    samples stay a policy step apart, not 50 and 150 ms (#2352)."""
    rear = DriverCameraConfig(
        logical_id="cam_rear", image_width=64, image_height=48, fov=90.0, yaw=180.0
    )
    world = _World()
    t4.offer_driver_sensors(-1.25)
    try:
        recording = _start(
            tmp_path,
            monkeypatch,
            world,
            _driver(lidars=(), cameras=(_driver().cameras[0], rear)),
        )
    finally:
        t4.withdraw_driver_sensors()
    rear_rendered = -1
    for frame in range(100, 113):
        world.frame = frame
        if frame % 4 == 1:  # the rear camera's ticks: 101, 105, 109
            rear_rendered = frame
        if frame % 2 == 1:  # the policy's steps
            recording.feed_camera_jpeg(
                frame, "cam_front", _jpeg_of(frame - 1), taken_on=frame - 1
            )
            recording.feed_camera_jpeg(
                frame, "cam_rear", _jpeg_of(rear_rendered), taken_on=rear_rendered
            )
        recording.record(world)  # type: ignore[arg-type]
    root = recording.close()
    assert root is not None
    samples = sorted(s["timestamp"] for s in _table(root, "sample"))
    # On the front camera's frames: 100, 102, ..., 110.
    assert [t - samples[0] for t in samples] == [i * 100_000 for i in range(6)]
    assert _written_jpegs(root) == {
        "CAM_FRONT": [_jpeg_of(f) for f in range(100, 111, 2)],
        "CAM_REAR": [_jpeg_of(101), _jpeg_of(105), _jpeg_of(109)],
    }


def test_a_fed_dataset_with_two_cameras_passes_t4_devkits_sanity_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run of
    :func:`test_two_cameras_at_other_rates_write_each_frame_once_a_step_apart`
    reads back with t4-devkit and passes its sanity checker."""
    t4_devkit = pytest.importorskip("t4_devkit")
    from t4_devkit.sanity import sanity_check  # noqa: PLC0415

    test_two_cameras_at_other_rates_write_each_frame_once_a_step_apart(
        tmp_path, monkeypatch
    )
    root = dataset_path(tmp_path / "out", "CutInScenario")
    dataset = t4_devkit.T4Devkit(str(root))
    assert len(dataset.sample) == 6
    result = sanity_check(str(root))
    assert result.is_passed()
    failed = {r.id for r in result.reports if r.status.name == "FAILED"}
    assert failed <= {"STR005", "STR009"}


def test_the_dataset_and_the_trajectory_log_agree_on_the_rear_axle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With ``driver.rear_axle_offset_m`` set and no ego saying where its
    base_link is, the trajectory log's ``rear_axle`` (so the T4Scenes') is the
    dataset's, not one derived from the box (#2237)."""
    from autoware_carla_scenario import ego_base_link
    from autoware_carla_scenario.trajectory_recorder import _rear_axle

    monkeypatch.setattr(ego_base_link, "_OFFSET_M", None)
    world = _World()
    derived = rear_axle_offset(world.ego)  # type: ignore[arg-type]
    assert derived != -1.7
    assert _rear_axle(world.ego) == derived
    recording = _start(tmp_path, monkeypatch, world, _driver(rear_axle_offset_m=-1.7))
    try:
        assert t4.active_recording() is recording
        assert _rear_axle(world.ego) == -1.7
        assert t4.ego_rear_axle(world.ego) == -1.7
        for frame in range(101, 103):
            world.frame = frame
            if frame % 2 == 1:
                world.sense()
            recording.record(world)  # type: ignore[arg-type]
    finally:
        root = recording.close()
    assert root is not None
    np.testing.assert_allclose(
        _table(root, "ego_pose")[0]["translation"][0],
        world.ego_x(101) - 1.7 + OFFSETS[0],
        atol=1e-9,
    )
    # The run over, the log derives it again.
    assert _rear_axle(world.ego) == derived


def test_the_rear_axle_rule_puts_the_driver_offer_and_the_egos_base_link_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autoware_carla_scenario import ego_base_link

    world = _World()
    monkeypatch.setattr(ego_base_link, "_OFFSET_M", -0.9)
    assert t4.ego_rear_axle(world.ego, -1.7) == -0.9
    t4.offer_driver_sensors(-1.25)
    try:
        assert t4.ego_rear_axle(world.ego, -1.7) == -1.25
    finally:
        t4.withdraw_driver_sensors()
    monkeypatch.setattr(ego_base_link, "_OFFSET_M", None)
    assert t4.ego_rear_axle(world.ego, -1.7) == -1.7


def test_a_t4_camera_skips_an_attribute_the_server_lacks_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """T4's own cameras set the blueprint attributes as a driver camera does
    (sensor.carla_camera.override_blueprint_attribute): one this server's
    camera lacks is warned about and skipped, not silently dropped (#2170)."""
    from autoware_carla_scenario.sensor.carla_camera import (  # noqa: PLC0415
        CarlaCameraSensorConfig,
    )

    class _Lacking(_Blueprint):
        def has_attribute(self, name: str) -> bool:
            return name != "bloom_intensity"

    blueprints: list[_Lacking] = []

    def find(name: str) -> _Lacking:
        blueprints.append(_Lacking(name))
        return blueprints[-1]

    world = _World()
    world.get_blueprint_library = lambda: SimpleNamespace(find=find)  # type: ignore[method-assign]
    config = CarlaCameraSensorConfig(bloom_intensity=0.675, iso=100.0)
    with caplog.at_level("WARNING"):
        t4._FrameCamera(config, 1).attach(world, world.ego)
    [blueprint] = blueprints
    assert "bloom_intensity" not in blueprint.attributes
    assert blueprint.attributes["iso"] == "100.0"
    assert "has no attribute 'bloom_intensity'" in caplog.text


def _frame_camera_attributes(config: Any, interval_ticks: int) -> list[tuple[str, str]]:
    calls: list[tuple[str, str]] = []

    class _Recorded(_Blueprint):
        def set_attribute(self, name: str, value: str) -> None:
            calls.append((name, value))

    blueprint = _Recorded("sensor.camera.rgb")
    world = _World()
    world.get_blueprint_library = lambda: SimpleNamespace(find=lambda name: blueprint)  # type: ignore[method-assign]
    t4._FrameCamera(config, interval_ticks).attach(world, world.ego)
    return calls


def test_a_t4_camera_is_set_up_as_it_was_before_sharing_the_setup() -> None:
    """_FrameCamera.attach shares CarlaCameraSensor's blueprint setup (#2228):
    the attributes it sets, and their order, are what it set itself before."""
    from autoware_carla_scenario.sensor.carla_camera import (  # noqa: PLC0415
        CarlaCameraSensorConfig,
    )

    config = CarlaCameraSensorConfig(
        image_width=960, image_height=604, fov=120.0, gamma=2.2, exposure_mode="manual"
    )
    every_tick = [
        ("image_size_x", "960"),
        ("image_size_y", "604"),
        ("fov", "120.0"),
        ("gamma", "2.2"),
        ("exposure_mode", "manual"),
    ]
    # A frame every tick: the blueprint's own sensor_tick, which is not set.
    assert _frame_camera_attributes(config, 1) == every_tick
    # Every other tick: just under 0.1 s, set before the overrides.
    assert _frame_camera_attributes(config, 2) == [
        *every_tick[:3],
        ("sensor_tick", "0.099999"),
        *every_tick[3:],
    ]


@pytest.mark.parametrize(
    ("width", "height", "fov"),
    [(960, 604, 120.0), (1920, 1080, 90.0), (832, 480, 70.3), (1, 1, 0.5)],
)
def test_a_t4_camera_intrinsic_is_its_pinhole(
    width: int, height: int, fov: float
) -> None:
    """The T4 intrinsics are CameraSensorConfig.intrinsic_matrix, no longer
    rebuilt by hand (#2228), with the principal point at OpenCV's image centre
    (#3396)."""
    camera = DriverCameraConfig(
        logical_id="cam", image_width=width, image_height=height, fov=fov
    ).to_sensor_config()
    recording = object.__new__(t4.T4Recording)
    recording._settings = SimpleNamespace(cameras=[("cam", camera)], lenses=())  # type: ignore[assignment]
    [(intrinsic, distortion)] = recording._camera_models()
    fx = width / (2.0 * math.tan(math.radians(fov / 2.0)))
    assert intrinsic == [
        [fx, 0.0, (width - 1) / 2.0],
        [0.0, fx, (height - 1) / 2.0],
        [0.0, 0.0, 1.0],
    ]
    assert all(type(value) is float for row in intrinsic for value in row)
    assert distortion == [0.0, 0.0, 0.0, 0.0, 0.0]


@pytest.mark.parametrize(
    ("width", "height", "fov"),
    [(960, 604, 120.0), (1920, 1080, 90.0), (832, 480, 70.3), (1, 1, 0.5)],
)
def test_a_pinholes_field_of_view_spans_the_image_in_opencv_pixels(
    width: int, height: int, fov: float
) -> None:
    """OpenCV puts the centre of the top-left pixel at (0, 0) (#3396): the
    horizontal field of view's edge rays land on the image's edges, -0.5 and
    W - 0.5, and, the pixels being square, the vertical one's on -0.5 and
    H - 0.5."""
    camera = DriverCameraConfig(
        logical_id="cam", image_width=width, image_height=height, fov=fov
    ).to_sensor_config()
    k = camera.intrinsic_matrix
    half_h = math.tan(math.radians(fov / 2.0))
    half_v = half_h * height / width
    rays = np.array(
        [
            [-half_h, 0.0, 1.0],
            [half_h, 0.0, 1.0],
            [0.0, -half_v, 1.0],
            [0.0, half_v, 1.0],
        ]
    )
    pixels = (k @ rays.T).T
    pixels = pixels[:, :2] / pixels[:, 2:]
    assert pixels[:2, 0] == pytest.approx([-0.5, width - 0.5])
    assert pixels[2:, 1] == pytest.approx([-0.5, height - 0.5])
    assert (camera.cx, camera.cy) == ((width - 1) / 2.0, (height - 1) / 2.0)


class _FailingWorld(_World):
    """From frame 105 on, an actor the world cannot look up (a server gone),
    or road user 2 with *position* or *velocity* in place of its own."""

    def __init__(
        self,
        *,
        lookup_fails: bool = False,
        position: Optional[tuple[float, float, float]] = None,
        velocity: Optional[tuple[float, float, float]] = None,
    ) -> None:
        super().__init__()
        self.lookup_fails = lookup_fails
        self.position = position
        self.velocity = velocity

    def get_snapshot(self) -> _Snapshot:
        snapshot = super().get_snapshot()
        if self.frame < 105:
            return snapshot
        if self.lookup_fails:
            snapshot.append(_ActorSnapshot(42, _transform(5.0, 0.0, 0.0), _xyz()))
        car = snapshot.find(2)
        assert car is not None
        if self.position is not None:
            car._transform = _transform(*self.position)
        if self.velocity is not None:
            car._velocity = _xyz(*self.velocity)
        return snapshot

    def get_actors(self, ids: list[int]) -> list[_Actor]:
        if 42 in ids:
            raise RuntimeError("the server is gone")
        return super().get_actors(ids)


def _samples_without_sensor_data(root: Path) -> list[int]:
    with_data = {d["sample_token"] for d in _table(root, "sample_data")}
    return [
        s["timestamp"] for s in _table(root, "sample") if s["token"] not in with_data
    ]


def _record_until_it_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, world: _World
) -> Path:
    """The recorder's own sensors on the ego, ten ticks; the recording stops
    on the key frame of frame 105."""
    recording = _start(tmp_path, monkeypatch, world)
    for frame in range(101, 111):
        world.frame = frame
        if frame % 2 == 1:
            world.sense()
        recording.record(world)  # type: ignore[arg-type]
        assert recording.active == (frame < 105)
    root = recording.close()
    assert root is not None
    return root


@pytest.mark.parametrize(
    "failure",
    [
        {"lookup_fails": True},
        {"position": (float("nan"), 3.5, 0.0)},
        # Within t4.max_distance_m: refused by the writer, not beforehand.
        {"velocity": (float("nan"), 0.0, 0.0)},
    ],
    ids=["actor-lookup", "nan-position", "nan-velocity-in-range"],
)
def test_a_key_frame_that_fails_leaves_no_sample_without_sensor_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: dict[str, Any]
) -> None:
    """A key frame failing on what it reads from the world, or on a box the
    writer refuses, stops the dataset without committing a sample that has
    an ego pose but no sensor data (#2802): the frames before it are the
    dataset."""
    root = _record_until_it_stops(tmp_path, monkeypatch, _FailingWorld(**failure))
    assert _samples_without_sensor_data(root) == []
    # The key frames of 101 and 103; that of 105 only when its sensor data
    # went in before the writer refused the box.
    assert len(_table(root, "sample")) == (3 if "velocity" in failure else 2)


def test_a_box_that_is_not_finite_is_refused_before_the_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With every road user annotated, a velocity that is not finite is
    refused before the frame is begun: no sample, whatever the writer's
    distance."""
    world = _FailingWorld(velocity=(float("inf"), 0.0, 0.0))
    recording = _start(tmp_path, monkeypatch, world, section={"max_distance_m": None})
    for frame in range(101, 111):
        world.frame = frame
        if frame % 2 == 1:
            world.sense()
        recording.record(world)  # type: ignore[arg-type]
    assert not recording.active
    root = recording.close()
    assert root is not None
    assert _samples_without_sensor_data(root) == []
    assert len(_table(root, "sample")) == 2


def test_a_fed_frame_that_is_not_a_jpeg_leaves_no_sample_without_sensor_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A driver policy's camera frame the writer would refuse, its only sensor
    data, is refused before the frame is begun (#2802)."""
    world = _World()
    jpeg = _jpeg()
    t4.offer_driver_sensors(-1.25)
    try:
        recording = _start(tmp_path, monkeypatch, world, _driver(lidars=()))
    finally:
        t4.withdraw_driver_sensors()
    for frame in range(101, 111):
        world.frame = frame
        if frame % 2 == 1:
            recording.feed_camera_jpeg(
                frame, "cam_front", jpeg if frame < 105 else b"not a jpeg"
            )
        recording.record(world)  # type: ignore[arg-type]
    assert not recording.active
    root = recording.close()
    assert root is not None
    assert _samples_without_sensor_data(root) == []
    assert len(_table(root, "sample")) == 2


# ---------------------------------------------------------------------------
# Cameras alone, on the ego: every key tick's image is written (#3461)
# ---------------------------------------------------------------------------


def _camera_image(frame: int) -> SimpleNamespace:
    pixels = np.full((48, 64, 4), 200, dtype=np.uint8)
    return SimpleNamespace(frame=frame, width=64, height=48, raw_data=pixels.tobytes())


def _camera_only_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    deliveries: dict[int, list[tuple[int, int]]],
    *,
    ticks: range,
    driver: Optional[DriverClientConfig] = None,
) -> tuple[list[int], dict[str, list[int]]]:
    """Cameras alone on the ego: on each tick of *ticks* (and, under the key
    ``-1``, after the last one, before the recording closes) the images
    *deliveries* lists arrive, ``(camera index, frame rendered on)``, before
    the tick is recorded.  Returns the samples' frames in the order they are
    linked, and the frames of each channel's images."""
    monkeypatch.setattr(t4, "_FRAME_TIMEOUT_S", 0.01)
    world = _World()
    recording = _start(
        tmp_path,
        monkeypatch,
        world,
        driver or _driver(lidars=(), policy_timestep_s=0.05),
    )
    assert not recording.fed_by_driver

    def deliver(key: int) -> None:
        for index, rendered in deliveries.get(key, []):
            world.sensors[index].listener(_camera_image(rendered))

    for frame in ticks:
        world.frame = frame
        deliver(frame)
        recording.record(world)  # type: ignore[arg-type]
    deliver(-1)
    assert recording.active
    epoch_us = recording._epoch_us  # noqa: SLF001
    root = recording.close()
    assert root is not None

    def frame_of(timestamp: int) -> int:
        return 100 + round((timestamp - epoch_us) / 50_000)

    samples = {s["token"]: s for s in _table(root, "sample")}
    first = [s for s in samples.values() if not s["prev"]]
    assert len(first) == 1
    linked: list[int] = []
    sample: Optional[dict[str, Any]] = first[0]
    while sample is not None:
        linked.append(frame_of(sample["timestamp"]))
        sample = samples.get(sample["next"]) if sample["next"] else None
    assert len(linked) == len(samples)
    channels: dict[str, list[int]] = {}
    for data in _table(root, "sample_data"):
        channel = data["filename"].split("/")[1]
        channels.setdefault(channel, []).append(frame_of(data["timestamp"]))
    return linked, {k: sorted(v) for k, v in channels.items()}


def test_cameras_alone_on_time_write_every_tick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frames, channels = _camera_only_run(
        tmp_path,
        monkeypatch,
        {f: [(0, f)] for f in range(101, 111)},
        ticks=range(101, 111),
    )
    assert frames == list(range(101, 111))
    assert channels == {"CAM_FRONT": list(range(101, 111))}


def test_cameras_alone_write_an_image_that_arrives_with_the_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Frame 104's image arrives only with 105's: both are written, oldest
    first, not 105's alone (#3461)."""
    deliveries = {f: [(0, f)] for f in range(101, 111) if f != 104}
    deliveries[105] = [(0, 104), (0, 105)]
    frames, channels = _camera_only_run(
        tmp_path, monkeypatch, deliveries, ticks=range(101, 111)
    )
    assert frames == list(range(101, 111))
    assert channels == {"CAM_FRONT": list(range(101, 111))}


def test_cameras_alone_write_the_last_key_ticks_late_image_on_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every 0.1 s, each image a tick late, the run ending on key tick 109:
    109's image, arriving after the last tick, is written as the recording
    closes (#3461)."""
    deliveries = {f + 1: [(0, f)] for f in range(101, 109, 2)}
    deliveries[-1] = [(0, 109)]
    frames, channels = _camera_only_run(
        tmp_path,
        monkeypatch,
        deliveries,
        ticks=range(101, 110),
        driver=_driver(lidars=()),
    )
    assert frames == [101, 103, 105, 107, 109]
    assert channels == {"CAM_FRONT": [101, 103, 105, 107, 109]}


def test_cameras_alone_wait_for_a_lagging_cameras_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two cameras, the rear one's images a tick late: each sample waits for
    both images of its tick, and none is written twice."""
    rear = DriverCameraConfig(
        logical_id="cam_rear", image_width=64, image_height=48, fov=90.0, yaw=180.0
    )
    deliveries = {f: [(0, f), (1, f - 1)] for f in range(101, 111)}
    deliveries[101] = [(0, 101)]
    deliveries[-1] = [(1, 110)]
    frames, channels = _camera_only_run(
        tmp_path,
        monkeypatch,
        deliveries,
        ticks=range(101, 111),
        driver=_driver(
            lidars=(), cameras=(_driver().cameras[0], rear), policy_timestep_s=0.05
        ),
    )
    assert frames == list(range(101, 111))
    assert channels == {
        "CAM_FRONT": list(range(101, 111)),
        "CAM_REAR": list(range(101, 111)),
    }


def test_cameras_alone_write_without_an_image_a_camera_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rear image that never comes holds its tick's sample back until the
    next key tick is due, which then is written without it: no sample is
    lost, and none is written twice."""
    rear = DriverCameraConfig(
        logical_id="cam_rear", image_width=64, image_height=48, fov=90.0, yaw=180.0
    )
    deliveries = {f: [(0, f), (1, f)] for f in range(101, 111)}
    deliveries[104] = [(0, 104)]
    frames, channels = _camera_only_run(
        tmp_path,
        monkeypatch,
        deliveries,
        ticks=range(101, 111),
        driver=_driver(
            lidars=(), cameras=(_driver().cameras[0], rear), policy_timestep_s=0.05
        ),
    )
    assert frames == list(range(101, 111))
    assert channels == {
        "CAM_FRONT": list(range(101, 111)),
        "CAM_REAR": [f for f in range(101, 111) if f != 104],
    }


def test_cameras_alone_wait_for_the_due_image_from_carlas_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The image due on a tick, arriving on another thread after the tick, is
    waited for and written on that tick, as a LiDAR's due sweep is."""
    world = _World()
    recording = _start(
        tmp_path, monkeypatch, world, _driver(lidars=(), policy_timestep_s=0.05)
    )
    listener = world.sensors[0].listener
    for frame in range(101, 104):
        world.frame = frame
        timer = threading.Timer(0.05, listener, args=(_camera_image(frame),))
        timer.start()
        try:
            recording.record(world)  # type: ignore[arg-type]
        finally:
            timer.join()
        assert recording.frames == frame - 100
    assert recording.close() is not None


def test_closing_waits_for_no_image_of_a_camera_that_missed_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rear camera that never delivers missed its due image on a tick: the
    front image pending at close is written without the rear one, and close
    does not wait out the timeout for it again."""
    rear = DriverCameraConfig(
        logical_id="cam_rear", image_width=64, image_height=48, fov=90.0, yaw=180.0
    )
    monkeypatch.setattr(t4, "_FRAME_TIMEOUT_S", 0.5)
    world = _World()
    recording = _start(
        tmp_path,
        monkeypatch,
        world,
        _driver(
            lidars=(), cameras=(_driver().cameras[0], rear), policy_timestep_s=0.05
        ),
    )
    front = world.sensors[0].listener
    for frame in (101, 102):
        world.frame = frame
        front(_camera_image(frame))
        recording.record(world)  # type: ignore[arg-type]
    # Frame 102 is pending at close: its rear image may still come.
    started = time.monotonic()
    root = recording.close()
    assert time.monotonic() - started < 0.4
    assert root is not None
    channels = sorted(
        sd["filename"].split("/")[1] for sd in _table(root, "sample_data")
    )
    assert channels == ["CAM_FRONT"] * 2


def test_an_interrupted_close_still_destroys_the_sensors_and_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """close() writing the pending camera frames can wait; interrupted there,
    it still destroys the sensors and finishes the dataset."""
    world = _World()
    recording = _start(
        tmp_path, monkeypatch, world, _driver(lidars=(), policy_timestep_s=0.05)
    )
    world.frame = 101
    world.sensors[0].listener(_camera_image(101))
    recording.record(world)  # type: ignore[arg-type]

    def interrupted(*_: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(recording, "_record_cameras", interrupted)
    with pytest.raises(KeyboardInterrupt):
        recording.close()
    assert all(sensor.destroyed for sensor in world.sensors)
    assert len(_table(dataset_path(tmp_path / "out", "CutInScenario"), "sample")) == 1
