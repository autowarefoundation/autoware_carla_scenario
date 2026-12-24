"""Tests for the ROS 2 ego's settings and the shipped ``ros2`` config group.

Like ``test_driver_config.py``, these need neither CARLA nor a DDS
implementation: a typo in ``conf/ros2/*.yaml`` fails here, not at the start of a
simulation run.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

from autoware_carla_scenario.driver.control import ControlConfig
from autoware_carla_scenario.examples.run import _to_dict
from autoware_carla_scenario.ros2 import (
    CommandSourceConfig,
    Ros2CameraConfig,
    Ros2EgoConfig,
)

_CONF = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "autoware_carla_scenario"
    / "examples"
    / "conf"
)


def _composed(overrides: list[str]):
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(_CONF.resolve()), version_base=None):
        return compose(config_name="config", overrides=overrides)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_defaults_take_a_trajectory_from_the_planner() -> None:
    config = Ros2EgoConfig()
    (source,) = config.sources
    assert source.kind == "trajectory"
    assert source.topic == "/planning/scenario_planning/trajectory"
    assert config.on_stale == "hold"


def test_steer_accel_needs_both_topics() -> None:
    with pytest.raises(ValueError, match="steering_topic and acceleration_topic"):
        CommandSourceConfig(name="vp", kind="steer_accel", steering_topic="/s")


@pytest.mark.parametrize("kind", ["trajectory", "control"])
def test_a_single_topic_kind_needs_its_topic(kind: str) -> None:
    with pytest.raises(ValueError, match="needs a topic"):
        CommandSourceConfig(name="x", kind=kind)


def test_unknown_kind_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown kind"):
        CommandSourceConfig(name="x", kind="joystick", topic="/joy")


def test_stale_s_must_be_positive() -> None:
    with pytest.raises(ValueError, match="stale_s"):
        CommandSourceConfig(name="x", kind="control", topic="/c", stale_s=0.0)


@pytest.mark.parametrize("stale_s", [1e303, 10**303])
def test_stale_s_too_large_for_microseconds_is_rejected(stale_s: float) -> None:
    # Finite, but stale_s * 1e6 overflows to infinity: stale_us would raise
    # OverflowError on the arbiter's first tick instead of at config load.
    # A whole number that large is refused the same way.
    with pytest.raises(ValueError, match="stale_s must be positive and finite"):
        CommandSourceConfig.from_mapping(
            {"name": "x", "kind": "control", "topic": "/c", "stale_s": stale_s}
        )


def test_large_stale_s_that_fits_in_microseconds_is_kept() -> None:
    source = CommandSourceConfig(name="x", kind="control", topic="/c", stale_s=1e300)
    assert 10**305 < source.stale_us < 10**307


def test_source_names_must_be_unique() -> None:
    source = CommandSourceConfig(name="x", kind="control", topic="/c")
    with pytest.raises(ValueError, match="unique"):
        Ros2EgoConfig(sources=(source, source))


def test_unknown_on_stale_is_rejected() -> None:
    with pytest.raises(ValueError, match="on_stale"):
        Ros2EgoConfig(on_stale="coast")


def test_a_source_lists_the_topics_it_reads() -> None:
    pair = CommandSourceConfig(
        name="vp", kind="steer_accel", steering_topic="/s", acceleration_topic="/a"
    )
    assert pair.topics == ("/s", "/a")
    assert CommandSourceConfig(name="c", kind="control", topic="/c").topics == ("/c",)
    # Tuples, not the lists the check reads them as (docs/typecheck.md).
    assert type(pair.topics) is tuple
    assert type(Ros2EgoConfig().sources) is tuple


def test_from_mapping_rejects_an_unknown_key() -> None:
    with pytest.raises(ValueError, match="stale_sec"):
        Ros2EgoConfig.from_mapping(
            {
                "sources": [
                    {"name": "c", "kind": "control", "topic": "/c", "stale_sec": 1}
                ]
            }
        )
    with pytest.raises(ValueError, match="domain"):
        Ros2EgoConfig.from_mapping({"domain": 1})


def test_from_mapping_builds_the_sources_and_ignores_the_control_section() -> None:
    config = Ros2EgoConfig.from_mapping(
        {
            "domain_id": 3,
            "control": {"wheelbase_m": 2.85},
            "sources": [
                {"name": "c", "kind": "control", "topic": "/c", "priority": 5},
            ],
        }
    )
    assert config.domain_id == 3
    (source,) = config.sources
    assert (source.name, source.priority) == ("c", 5)


def test_a_camera_needs_a_topic() -> None:
    with pytest.raises(ValueError, match="needs a topic"):
        Ros2CameraConfig(logical_id="main_cam")


def test_camera_topics_must_be_unique() -> None:
    camera = Ros2CameraConfig(topic="/carla/hero/main_cam/image")
    with pytest.raises(ValueError, match="camera topics must be unique"):
        Ros2EgoConfig(cameras=(camera, camera))


@pytest.mark.parametrize(
    ("cameras", "frame_ids"),
    [
        # Both default to logical_id "camera", the frame id they publish.
        ([{"topic": "/a"}, {"topic": "/b"}], ["camera", "camera"]),
        # Distinct logical ids, one explicit frame id.
        (
            [
                {"topic": "/a", "logical_id": "a", "frame_id": "cam"},
                {"topic": "/b", "logical_id": "b", "frame_id": "cam"},
            ],
            ["cam", "cam"],
        ),
        # One's logical id is the other's frame id.
        (
            [
                {"topic": "/a", "logical_id": "front"},
                {"topic": "/b", "logical_id": "b", "frame_id": "front"},
            ],
            ["front", "front"],
        ),
    ],
)
def test_camera_frame_ids_must_be_unique(cameras, frame_ids) -> None:
    """#2829: two cameras' images would carry one ``header.frame_id`` from two
    mounts."""
    with pytest.raises(
        ValueError,
        match=rf"^camera frame ids must be unique, got {re.escape(repr(frame_ids))}$",
    ):
        Ros2EgoConfig.from_mapping({"cameras": cameras})


def test_cameras_with_one_logical_id_and_distinct_frame_ids_are_accepted() -> None:
    config = Ros2EgoConfig.from_mapping(
        {
            "cameras": [
                {"topic": "/a", "frame_id": "cam_front"},
                {"topic": "/b", "frame_id": "cam_rear"},
            ]
        }
    )
    assert [c.header_frame_id for c in config.cameras] == ["cam_front", "cam_rear"]


def test_cameras_with_distinct_logical_ids_are_accepted() -> None:
    config = Ros2EgoConfig.from_mapping(
        {
            "cameras": [
                {"topic": "/a", "logical_id": "front"},
                {"topic": "/b", "logical_id": "rear"},
            ]
        }
    )
    assert [c.header_frame_id for c in config.cameras] == ["front", "rear"]


@pytest.mark.parametrize(
    ("first", "second"), [("/cam/image", "cam/image"), ("cam/image", "/cam/image")]
)
def test_a_relative_and_an_absolute_camera_topic_are_the_same_topic(
    first: str, second: str
) -> None:
    """#2561: both are the DDS topic ``rt/cam/image``, which the two cameras'
    frames would interleave on."""
    cameras = (
        Ros2CameraConfig(topic=first, logical_id="a"),
        Ros2CameraConfig(topic=second, logical_id="b"),
    )
    with pytest.raises(
        ValueError,
        match=rf"^camera topics must be unique, .*: {first!r} and {second!r} "
        "are the same topic$",
    ):
        Ros2EgoConfig(cameras=cameras)


def test_camera_topics_that_differ_once_absolute_are_accepted() -> None:
    config = Ros2EgoConfig(
        cameras=(
            Ros2CameraConfig(topic="/cam/image", logical_id="a"),
            Ros2CameraConfig(topic="cam/image_b", logical_id="b"),
        )
    )
    assert [camera.topic for camera in config.cameras] == ["/cam/image", "cam/image_b"]


def test_from_mapping_builds_the_cameras() -> None:
    config = Ros2EgoConfig.from_mapping(
        {
            "cameras": [
                {
                    "logical_id": "main_cam",
                    "topic": "/carla/hero/main_cam/image",
                    "frame_id": "main_cam",
                    "image_width": 1280,
                    "image_height": 720,
                    "fov": 60.0,
                    "fps": 10.0,
                }
            ]
        }
    )
    (camera,) = config.cameras
    assert camera.topic == "/carla/hero/main_cam/image"
    assert camera.frame_id == "main_cam"
    sensor = camera.to_sensor_config()
    assert (sensor.image_width, sensor.image_height, sensor.fov, sensor.fps) == (
        1280,
        720,
        60.0,
        10.0,
    )


def test_from_mapping_rejects_an_unknown_camera_key() -> None:
    with pytest.raises(ValueError, match="encoding"):
        Ros2EgoConfig.from_mapping(
            {"cameras": [{"topic": "/carla/hero/main_cam/image", "encoding": "rgb8"}]}
        )


_CAMERA_TOPIC = "/carla/hero/main_cam/image"


@pytest.mark.parametrize("fov", [0.0, -30.0, 180.0, 270.0])
def test_a_camera_refuses_a_fov_outside_0_to_180(fov: float) -> None:
    # CARLA's pinhole only spans (0, 180) degrees; outside it the camera would
    # only fail as it attaches, after the ego spawned (#1399).
    with pytest.raises(ValueError, match=r"fov must be in \(0, 180\) degrees"):
        Ros2CameraConfig(topic=_CAMERA_TOPIC, fov=fov)


def test_a_camera_refuses_a_nan_fov() -> None:
    # A driver camera's message, which the checks share (#2766).
    with pytest.raises(ValueError, match=r"fov must be in \(0, 180\) degrees, got nan"):
        Ros2CameraConfig(topic=_CAMERA_TOPIC, fov=math.nan)


@pytest.mark.parametrize("fov", [0.001, 90.0, 179.9])
def test_a_camera_accepts_a_fov_inside_0_to_180(fov: float) -> None:
    assert Ros2CameraConfig(topic=_CAMERA_TOPIC, fov=fov).fov == fov


@pytest.mark.parametrize("key", ["image_width", "image_height"])
@pytest.mark.parametrize("value", [0, -1])
def test_a_camera_refuses_a_bad_image_size(key: str, value: Any) -> None:
    with pytest.raises(
        ValueError, match="image size and fps must be positive and finite"
    ):
        Ros2CameraConfig(topic=_CAMERA_TOPIC, **{key: value})


@pytest.mark.parametrize("key", ["image_width", "image_height"])
@pytest.mark.parametrize("value", [960, 960.0, 9.6e2, np.int64(960)])
def test_a_camera_keeps_a_whole_number_size_as_an_int(key: str, value: Any) -> None:
    """CARLA's image_size_x reads "960.0" as 960 (atoi), so 960.0 worked; it
    still does, and CARLA is handed "960", as a driver camera's protobuf
    resolution is handed 960 (#1472)."""
    for camera in (
        Ros2CameraConfig(topic=_CAMERA_TOPIC, **{key: value}),
        Ros2EgoConfig.from_mapping(
            {"cameras": [{"topic": _CAMERA_TOPIC, key: value}]}
        ).cameras[0],
    ):
        assert type(getattr(camera, key)) is int
        assert str(getattr(camera.to_sensor_config(), key)) == "960"


@pytest.mark.parametrize("key", ["image_width", "image_height"])
@pytest.mark.parametrize("value", [960.5, True, "960", None])
def test_a_camera_refuses_a_size_that_is_no_whole_number(key: str, value: Any) -> None:
    """Not truncated to 960 or 1 (#1472)."""
    match = rf"^camera 'camera': {key} must be a whole number"
    with pytest.raises(ValueError, match=match):
        Ros2CameraConfig(topic=_CAMERA_TOPIC, **{key: value})
    if value is None:
        # From a mapping, null is the default (#2217).
        return
    with pytest.raises(ValueError, match=match):
        Ros2EgoConfig.from_mapping({"cameras": [{"topic": _CAMERA_TOPIC, key: value}]})


def test_a_camera_hands_carla_an_int_size() -> None:
    sensor = Ros2CameraConfig(
        topic=_CAMERA_TOPIC, image_width=1280, image_height=720
    ).to_sensor_config()
    assert str(sensor.image_width) == "1280"
    assert str(sensor.image_height) == "720"


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("fov", 0.0, r"fov must be in \(0, 180\) degrees"),
        ("fov", -30.0, r"fov must be in \(0, 180\) degrees"),
        ("fov", 180.0, r"fov must be in \(0, 180\) degrees"),
        ("fov", 270.0, r"fov must be in \(0, 180\) degrees"),
        ("fov", math.nan, r"fov must be in \(0, 180\) degrees, got nan"),
        ("image_width", math.nan, "image_width must be finite"),
        ("image_height", math.nan, "image_height must be finite"),
        ("image_width", math.inf, "image_width must be finite"),
        ("image_height", 0, "image size and fps must be positive and finite"),
    ],
)
def test_from_mapping_refuses_a_camera_out_of_bounds(
    key: str, value: Any, match: str
) -> None:
    # The mapping is not coerced, so a YAML `.nan` reaches an int field as a
    # float; it is refused as the config is read.
    with pytest.raises(ValueError, match=match):
        Ros2EgoConfig.from_mapping({"cameras": [{"topic": _CAMERA_TOPIC, key: value}]})


# ---------------------------------------------------------------------------
# The shipped config group
# ---------------------------------------------------------------------------


def test_shipped_default_builds_the_config() -> None:
    cfg = _composed([])
    mapping = _to_dict(cfg.ros2)
    assert Ros2EgoConfig.from_mapping(mapping) == Ros2EgoConfig()
    assert ControlConfig.from_mapping(mapping["control"]) == ControlConfig()
    # Selecting the group selects nothing: the ego is still the autopilot's.
    assert cfg.ego.entity == "autopilot"


def test_visionpilot_safety_island_preset_replaces_the_bench_bridge() -> None:
    cfg = _composed(["ros2=visionpilot_safety_island"])
    assert cfg.ego.entity == "ros2"
    assert cfg.ego.vehicle_type == "vehicle.lincoln.mkz"
    assert cfg.server.max_tick_rate_hz == pytest.approx(20.0)

    mapping = _to_dict(cfg.ros2)
    config = Ros2EgoConfig.from_mapping(mapping)
    assert config.domain_id == 1
    sources = {source.name: source for source in config.sources}
    assert set(sources) == {"visionpilot", "safety_island"}
    assert sources["visionpilot"].topics == (
        "/vehicle/steering_cmd",
        "/vehicle/throttle_cmd",
    )
    assert sources["safety_island"].topic == "/control/trajectory_follower/control_cmd"
    assert sources["safety_island"].priority > sources["visionpilot"].priority
    # The state topics are the default's: what the bridge published.
    assert config.speed_topic == "/vehicle/speed"
    assert config.kinematic_state_topic == "/localization/kinematic_state"


def test_the_documented_ros2_run_composes() -> None:
    # docs/ros2.md's command line, and the one the "not paced" warning advises
    # (#1438): server.max_tick_rate_hz must be a key of the shipped server.
    cfg = _composed(["ego.entity=ros2", "server.max_tick_rate_hz=20"])
    assert cfg.ego.entity == "ros2"
    assert cfg.server.max_tick_rate_hz == 20


def test_run_builds_the_ros2_entity() -> None:
    from autoware_carla_scenario.entity.ros2_entity import Ros2EgoEntity
    from autoware_carla_scenario.examples.run import build_ego_entity

    entity = build_ego_entity(_composed(["ros2=visionpilot_safety_island"]))
    assert isinstance(entity, Ros2EgoEntity)
    assert entity.config.domain_id == 1
    assert entity.use_autopilot is False
    # Nothing has joined the domain yet: that waits for the scenario to start.
    assert entity.transport is None


@pytest.mark.parametrize(
    ("backend", "mini_carla"),
    [("carla", False), ("mini_carla", True), ("in_process", True)],
)
def test_run_hands_the_ros2_entity_the_server_backend(
    backend: str, mini_carla: bool
) -> None:
    # Its Ackermann steering follows the backend until the server is
    # identified (#4120).
    from autoware_carla_scenario.entity.ros2_entity import Ros2EgoEntity
    from autoware_carla_scenario.examples.run import build_ego_entity

    entity = build_ego_entity(
        _composed(["ros2=visionpilot_safety_island", f"server.backend={backend}"])
    )
    assert isinstance(entity, Ros2EgoEntity)
    assert entity._configured_mini_carla is mini_carla


def test_run_warns_when_the_run_is_not_paced(caplog: pytest.LogCaptureFixture) -> None:
    from autoware_carla_scenario.examples.run import build_ego_entity

    build_ego_entity(_composed(["ego.entity=ros2"]))
    assert "max_tick_rate_hz" in caplog.text

    caplog.clear()
    build_ego_entity(_composed(["ros2=visionpilot_safety_island"]))
    assert "max_tick_rate_hz" not in caplog.text

    caplog.clear()
    build_ego_entity(_composed(["ego.entity=ros2", "server.max_tick_rate_hz=20"]))
    assert "max_tick_rate_hz" not in caplog.text


@pytest.mark.parametrize("rate", ["0", "-20", "nan"])
def test_run_warns_when_the_rate_paces_nothing(
    rate: str, caplog: pytest.LogCaptureFixture
) -> None:
    # A run refuses such a rate first (check_run_config); built without that
    # check, the runner reads it as uncapped, so the warning says so (#1439).
    from autoware_carla_scenario.examples.run import build_ego_entity

    build_ego_entity(_composed(["ego.entity=ros2", f"server.max_tick_rate_hz={rate}"]))
    assert "max_tick_rate_hz" in caplog.text


def test_run_refuses_ros2_without_its_group() -> None:
    from omegaconf import OmegaConf

    from autoware_carla_scenario.examples.run import build_ego_entity

    with pytest.raises(ValueError, match="'ros2' config group"):
        build_ego_entity(OmegaConf.create({"ego": {"entity": "ros2"}}))


def test_pair_window_s_defaults_to_measured_and_takes_null_or_seconds() -> None:
    base = {
        "name": "vp",
        "kind": "steer_accel",
        "steering_topic": "/s",
        "acceleration_topic": "/a",
    }
    assert CommandSourceConfig.from_mapping(base).pair_window_s is None
    assert (
        CommandSourceConfig.from_mapping({**base, "pair_window_s": None}).pair_window_s
        is None
    )
    assert (
        CommandSourceConfig.from_mapping({**base, "pair_window_s": 0.03}).pair_window_s
        == 0.03
    )


@pytest.mark.parametrize("window", [0, 0.0, -0.0, -0.1])
def test_pair_window_s_must_be_positive(window: float) -> None:
    """A zero window never pairs two halves written apart: the source would
    never drive (#2664)."""
    with pytest.raises(
        ValueError,
        match=r"^command source 'vp': pair_window_s must be positive and finite",
    ):
        CommandSourceConfig.from_mapping(
            {
                "name": "vp",
                "kind": "steer_accel",
                "steering_topic": "/s",
                "acceleration_topic": "/a",
                "pair_window_s": window,
            }
        )


def _vp_source(**overrides: Any) -> dict[str, Any]:
    return {
        "name": "vp",
        "kind": "steer_accel",
        "steering_topic": "/s",
        "acceleration_topic": "/a",
        **overrides,
    }


@pytest.mark.parametrize("window", [1e300, 2e299, float("inf"), float("nan")])
def test_pair_window_s_too_large_for_nanoseconds_is_rejected(window: float) -> None:
    """#3005: finite, but window * 1e9 overflows to infinity, so opening the
    transport (``cyclone._source_drain``) raised a bare ``OverflowError`` once
    the ego had spawned."""
    with pytest.raises(
        ValueError,
        match=r"^command source 'vp': pair_window_s must be positive and finite",
    ):
        CommandSourceConfig.from_mapping(_vp_source(pair_window_s=window))


@pytest.mark.parametrize("window", [1e-9, 0.03, 1, 1e299])
def test_pair_window_s_that_fits_in_nanoseconds_is_kept(window: float) -> None:
    source = CommandSourceConfig.from_mapping(_vp_source(pair_window_s=window))
    assert source.pair_window_s == window
    assert math.isfinite(window * 1_000_000_000)


# ---------------------------------------------------------------------------
# Value types and the domain (#1468): refused as the config is built, naming
# the key, not once the ego has spawned and joined the domain
# ---------------------------------------------------------------------------


def _source(**overrides: Any) -> dict[str, Any]:
    return {"name": "planner", "kind": "trajectory", "topic": "/t", **overrides}


@pytest.mark.parametrize("domain_id", [0, 1, 101, 232])
def test_domain_id_takes_a_ros_domain_id(domain_id: int) -> None:
    assert Ros2EgoConfig(domain_id=domain_id).domain_id == domain_id


@pytest.mark.parametrize("domain_id", [7.0, np.int64(7)])
def test_domain_id_keeps_a_whole_number_as_an_int(domain_id: Any) -> None:
    """A whole number as a camera's size is (#1472), handed DDS as an int."""
    config = Ros2EgoConfig.from_mapping({"domain_id": domain_id})
    assert type(config.domain_id) is int
    assert config.domain_id == 7


@pytest.mark.parametrize(
    "domain_id", [-1, 233, 300, True, False, "7", 1.5, math.nan, -1.0, None]
)
def test_domain_id_refuses_what_is_no_ros_domain_id(domain_id: Any) -> None:
    with pytest.raises(ValueError, match=r"^domain_id must be a ROS domain id"):
        Ros2EgoConfig(domain_id=domain_id)
    if domain_id is None:
        # From a mapping, null is the default (#2217).
        assert Ros2EgoConfig.from_mapping({"domain_id": None}).domain_id == 0
        return
    with pytest.raises(ValueError, match=r"^domain_id must be a ROS domain id"):
        Ros2EgoConfig.from_mapping({"domain_id": domain_id})


def test_domain_id_shares_the_docker_launcher_s_bound() -> None:
    from autoware_carla_scenario.autoware_stack import docker
    from autoware_carla_scenario.constants import MAX_ROS_DOMAIN_ID

    assert MAX_ROS_DOMAIN_ID == 232
    assert docker.MAX_ROS_DOMAIN_ID is MAX_ROS_DOMAIN_ID


@pytest.mark.parametrize("priority", [-5, 0, 10])
def test_priority_takes_an_int(priority: int) -> None:
    assert CommandSourceConfig.from_mapping(_source(priority=priority)).priority == (
        priority
    )


@pytest.mark.parametrize("priority", [10.0, np.int64(10)])
def test_priority_keeps_a_whole_number_as_an_int(priority: Any) -> None:
    source = CommandSourceConfig.from_mapping(_source(priority=priority))
    assert type(source.priority) is int
    assert source.priority == 10


@pytest.mark.parametrize("priority", ["10", True, 10.5, math.nan])
def test_priority_refuses_what_is_no_whole_number(priority: Any) -> None:
    with pytest.raises(
        ValueError,
        match=r"^command source 'planner': priority must be (a whole number|finite)",
    ):
        CommandSourceConfig.from_mapping(_source(priority=priority))


@pytest.mark.parametrize(
    "key", ["stale_s", "steering_sign", "speed_horizon_s", "jerk_mps3", "pair_window_s"]
)
@pytest.mark.parametrize("value", ["0.3", True, [0.3]])
def test_a_source_refuses_a_number_that_is_no_number(key: str, value: Any) -> None:
    with pytest.raises(
        ValueError, match=rf"^command source 'planner': {key} must be a number"
    ):
        CommandSourceConfig.from_mapping(_source(**{key: value}))


def test_a_source_takes_an_int_for_a_float() -> None:
    source = CommandSourceConfig.from_mapping(
        _source(stale_s=1, steering_sign=-1, speed_horizon_s=2, jerk_mps3=5)
    )
    assert source.stale_us == 1_000_000
    assert source.steering_sign == -1


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("speed_horizon_s", 0.0, "speed_horizon_s must be positive, got 0.0"),
        ("speed_horizon_s", -2.0, "speed_horizon_s must be positive, got -2.0"),
        ("jerk_mps3", -1.0, "jerk_mps3 must not be negative, got -1.0"),
        (
            "jerk_mps3",
            1e39,
            "jerk_mps3 must be at most 3.4028234663852886e+38 (float32's range), "
            "got 1e+39",
        ),
        ("steering_sign", 0.0, "steering_sign must not be zero, got 0.0"),
        ("steering_sign", 0, "steering_sign must not be zero, got 0"),
    ],
)
def test_a_source_refuses_a_gain_out_of_bounds(
    key: str, value: Any, message: str
) -> None:
    """#1804: a negative horizon turned a request to accelerate into braking, a
    zero one pinned the target speed, and a zero sign pinned the steering."""
    with pytest.raises(ValueError) as raised:
        CommandSourceConfig.from_mapping(_source(**{key: value}))
    assert str(raised.value) == f"command source 'planner': {message}"
    assert "\n" not in str(raised.value)


@pytest.mark.parametrize("sign", [-1.0, -0.5, 2.0])
def test_a_source_takes_a_negative_or_scaled_steering_sign(sign: float) -> None:
    assert CommandSourceConfig.from_mapping(
        _source(steering_sign=sign)
    ).steering_sign == pytest.approx(sign)


def test_a_source_takes_float32_s_largest_jerk() -> None:
    """#2505: the jerk reaches CARLA as a float32; its largest value fits."""
    jerk = 3.4028234663852886e38
    assert CommandSourceConfig.from_mapping(_source(jerk_mps3=jerk)).jerk_mps3 == jerk


def test_a_source_takes_a_zero_jerk_carlas_default() -> None:
    """``carla.VehicleAckermannControl`` takes ``jerk=0.0`` by default."""
    assert CommandSourceConfig.from_mapping(_source(jerk_mps3=0)).jerk_mps3 == 0


@pytest.mark.parametrize(
    "key",
    [
        "fov",
        "fps",
        "position_x",
        "position_y",
        "position_z",
        "roll",
        "pitch",
        "yaw",
    ],
)
@pytest.mark.parametrize("value", ["1", True])
def test_a_camera_refuses_a_number_that_is_no_number(key: str, value: Any) -> None:
    with pytest.raises(ValueError, match=rf"^camera 'camera': {key} must be a number"):
        Ros2CameraConfig.from_mapping({"topic": "/c", key: value})


@pytest.mark.parametrize("value", ["0.5", True])
def test_rear_axle_offset_m_refuses_what_is_no_number(value: Any) -> None:
    with pytest.raises(ValueError, match=r"^rear_axle_offset_m must be a number"):
        Ros2EgoConfig.from_mapping({"rear_axle_offset_m": value})


@pytest.mark.parametrize(
    "key", ["stale_s", "pair_window_s", "steering_sign", "speed_horizon_s", "jerk_mps3"]
)
def test_a_source_refuses_an_int_too_big_for_a_float(key: str) -> None:
    """#3005: ``float(10**400)`` raises ``OverflowError``, which named no key."""
    with pytest.raises(
        ValueError, match=rf"^command source 'vp': {key} must be (positive and )?finite"
    ):
        CommandSourceConfig.from_mapping(_vp_source(**{key: 10**400}))


@pytest.mark.parametrize("value", [10**400, -(10**400)], ids=["huge", "-huge"])
def test_rear_axle_offset_m_refuses_an_int_too_big_for_a_float(value: int) -> None:
    """#3005: ``float(10**400)`` raises ``OverflowError``, which named no key."""
    with pytest.raises(ValueError, match=r"^rear_axle_offset_m must be finite"):
        Ros2EgoConfig.from_mapping({"rear_axle_offset_m": value})


@pytest.mark.parametrize("value", [0, -1.2, 1.5, 10**300])
def test_rear_axle_offset_m_takes_a_finite_number(value: float) -> None:
    config = Ros2EgoConfig.from_mapping({"rear_axle_offset_m": value})
    assert config.rear_axle_offset_m == value


def test_shipped_ros2_configs_build() -> None:
    for overrides in (["ego.entity=ros2"], ["ros2=visionpilot_safety_island"]):
        Ros2EgoConfig.from_mapping(_to_dict(_composed(overrides).ros2))


def test_the_run_check_refuses_a_bad_ros2_setting_up_front() -> None:
    from autoware_carla_scenario.examples import run

    run.check_run_config(_composed(["ros2=visionpilot_safety_island"]))

    cfg = _composed(["ego.entity=ros2", "ros2.domain_id=233"])
    with pytest.raises(run.RunConfigError, match=r"^ros2: domain_id must be"):
        run.check_run_config(cfg)

    cfg = _composed(["ros2=visionpilot_safety_island"])
    cfg.ros2.sources[1].priority = "10"
    with pytest.raises(
        run.RunConfigError,
        match=r"^ros2: command source 'safety_island': priority must be",
    ):
        run.check_run_config(cfg)

    cfg = _composed(["ego.entity=ros2", "+ros2.control.no_such_gain=1"])
    with pytest.raises(
        run.RunConfigError,
        match=r"^ros2\.control\.no_such_gain: Unknown ControlConfig key",
    ):
        run.check_run_config(cfg)

    # Another ego reads no ros2 settings.
    run.check_run_config(_composed(["ros2.domain_id=233"]))


# ---------------------------------------------------------------------------
# Topic names (#1870)
# ---------------------------------------------------------------------------

_BAD_TOPICS = [
    "/vehicle speed",
    "/vehicle/*",
    "/vehicle//speed",
    "/vehicle/speed/",
    "/",
    "/vehicle/2speed",
    "~/speed",
    "/{node}/speed",
    "/vehicle/spéed",
]


@pytest.mark.parametrize("name", _BAD_TOPICS)
@pytest.mark.parametrize(
    ("kind", "key"),
    [
        ("trajectory", "topic"),
        ("control", "topic"),
        ("steer_accel", "steering_topic"),
        ("steer_accel", "acceleration_topic"),
    ],
)
def test_a_source_refuses_a_bad_topic_name(kind: str, key: str, name: str) -> None:
    topics: dict[str, Any] = {"steering_topic": "/s", "acceleration_topic": "/a"}
    if kind != "steer_accel":
        topics = {"topic": "/t"}
    topics[key] = name
    with pytest.raises(
        ValueError,
        match=rf"^command source 'x': {key} must be a ROS 2 topic name, got ",
    ):
        CommandSourceConfig(name="x", kind=kind, **topics)


@pytest.mark.parametrize("name", _BAD_TOPICS)
@pytest.mark.parametrize(
    "key",
    [
        "kinematic_state_topic",
        "steering_status_topic",
        "speed_topic",
        "clock_topic",
        "turn_indicators_command_topic",
        "turn_indicators_report_topic",
    ],
)
def test_the_ego_refuses_a_bad_state_topic_name(key: str, name: str) -> None:
    with pytest.raises(ValueError, match=rf"^{key} must be a ROS 2 topic name, got "):
        Ros2EgoConfig.from_mapping({key: name})


@pytest.mark.parametrize("name", _BAD_TOPICS)
def test_a_camera_refuses_a_bad_topic_name(name: str) -> None:
    with pytest.raises(
        ValueError, match=r"^camera 'cam': topic must be a ROS 2 topic name, got "
    ):
        Ros2CameraConfig(logical_id="cam", topic=name)


def test_a_topic_name_error_says_what_is_wrong() -> None:
    with pytest.raises(ValueError, match=r"' ' is none of A-Z"):
        Ros2CameraConfig(topic="/a b")
    with pytest.raises(ValueError, match=r"starts with a digit"):
        Ros2CameraConfig(topic="/a/9b")
    with pytest.raises(ValueError, match=r"must be a ROS 2 topic name, got 7$"):
        Ros2EgoConfig.from_mapping({"speed_topic": 7})


@pytest.mark.parametrize(
    "name",
    [
        "/localization/kinematic_state",
        "/vehicle/status/turn_indicators_status",
        "/carla/hero/main_cam/image",
        "/clock",
        "/joy",
        "/a",
        "relative/name_2",
        "_private_looking/Topic9",
    ],
)
def test_a_good_topic_name_is_taken(name: str) -> None:
    assert Ros2CameraConfig(topic=name).topic == name
    # The other published topics off: a name already one of theirs would be
    # one topic with two message types (#2758).
    config = Ros2EgoConfig(
        speed_topic=name, kinematic_state_topic=None, turn_indicators_report_topic=None
    )
    assert config.speed_topic == name


def test_an_unset_state_topic_is_not_checked() -> None:
    config = Ros2EgoConfig.from_mapping(
        {
            "clock_topic": None,
            "speed_topic": None,
            "turn_indicators_command_topic": None,
        }
    )
    assert config.clock_topic is None
    assert config.speed_topic is None
    assert config.turn_indicators_command_topic is None


@pytest.mark.parametrize("value", [False, 0, ""])
def test_a_state_topic_turned_off_but_by_null_is_refused(value: Any) -> None:
    """#2217: only null leaves a topic unpublished; false, 0 or '' used to as
    well, silently."""
    with pytest.raises(ValueError, match=r"^speed_topic must be a ROS 2 topic") as e:
        Ros2EgoConfig.from_mapping({"speed_topic": value})
    assert repr(value) in str(e.value)


@pytest.mark.parametrize("key", ["frame_id", "child_frame_id"])
@pytest.mark.parametrize("value", [None, "", False, 0])
def test_an_odometry_frame_that_is_no_name_is_refused(key: str, value: Any) -> None:
    """#2217: a None frame failed at the first publish, once the ego had spawned."""
    with pytest.raises(ValueError, match=rf"^{key} must be a frame name, got "):
        Ros2EgoConfig(**{key: value})


def test_a_null_ros2_setting_is_its_default() -> None:
    """#2217: null is the default, as absent is, for the ego and its sources."""
    config = Ros2EgoConfig.from_mapping(
        {
            "domain_id": None,
            "on_stale": None,
            "frame_id": None,
            "child_frame_id": None,
            "rear_axle_offset_m": None,
            "sources": [
                {
                    "name": "vp",
                    "kind": "steer_accel",
                    "steering_topic": "/s",
                    "acceleration_topic": "/a",
                    "priority": None,
                    "stale_s": None,
                    "jerk_mps3": None,
                    "speed_horizon_s": None,
                    "steering_sign": None,
                    "pair_window_s": None,
                }
            ],
        }
    )
    defaults = Ros2EgoConfig()
    assert config.domain_id == defaults.domain_id
    assert config.on_stale == defaults.on_stale
    assert config.frame_id == defaults.frame_id
    assert config.child_frame_id == defaults.child_frame_id
    assert config.rear_axle_offset_m is None
    (source,) = config.sources
    reference = CommandSourceConfig(
        name="vp", kind="steer_accel", steering_topic="/s", acceleration_topic="/a"
    )
    assert source == reference


def test_steer_accel_needs_two_distinct_topics() -> None:
    with pytest.raises(
        ValueError, match=r"steering_topic and acceleration_topic must differ"
    ):
        CommandSourceConfig(
            name="vp", kind="steer_accel", steering_topic="/x", acceleration_topic="/x"
        )


def test_a_relative_and_an_absolute_steer_accel_topic_are_one_topic() -> None:
    with pytest.raises(ValueError, match=r"got 'x' and '/x', the same topic"):
        CommandSourceConfig(
            name="vp", kind="steer_accel", steering_topic="x", acceleration_topic="/x"
        )


def _steer_accel(steering: str, acceleration: str = "/a") -> CommandSourceConfig:
    return CommandSourceConfig(
        name="vp",
        kind="steer_accel",
        steering_topic=steering,
        acceleration_topic=acceleration,
    )


@pytest.mark.parametrize("steering", ["/vehicle/speed", "vehicle/speed"])
def test_a_command_topic_the_entity_publishes_is_refused(steering: str) -> None:
    """#2758: with steering_topic on speed_topic (both Float64) the entity read
    its own published speed back as a steering angle."""
    with pytest.raises(
        ValueError,
        match=(
            rf"command source 'vp': steering_topic '{steering}' is speed_topic "
            r"'/vehicle/speed', a topic the entity publishes"
        ),
    ):
        Ros2EgoConfig(sources=(_steer_accel(steering),))


def test_a_turn_indicators_command_on_a_published_topic_is_refused() -> None:
    with pytest.raises(ValueError, match="turn_indicators_command_topic"):
        Ros2EgoConfig(turn_indicators_command_topic="vehicle/status/steering_status")


def test_a_published_topic_left_null_frees_its_name() -> None:
    config = Ros2EgoConfig(speed_topic=None, sources=(_steer_accel("/vehicle/speed"),))
    assert config.sources[0].steering_topic == "/vehicle/speed"


@pytest.mark.parametrize(
    ("kwargs", "first", "second"),
    [
        (
            {"cameras": (Ros2CameraConfig(topic="vehicle/speed"),)},
            "speed_topic '/vehicle/speed'",
            "camera 'camera': topic 'vehicle/speed'",
        ),
        (
            {
                "sources": (
                    CommandSourceConfig(name="plan", kind="trajectory", topic="ctl"),
                    CommandSourceConfig(name="si", kind="control", topic="/ctl"),
                )
            },
            "command source 'plan': topic 'ctl'",
            "command source 'si': topic '/ctl'",
        ),
        (
            {"sources": (_steer_accel("/localization/kinematic_state"),)},
            "kinematic_state_topic '/localization/kinematic_state'",
            "command source 'vp': steering_topic '/localization/kinematic_state'",
        ),
        (
            {"clock_topic": "/vehicle/speed"},
            "speed_topic '/vehicle/speed'",
            "clock_topic '/vehicle/speed'",
        ),
    ],
)
def test_one_topic_with_two_message_types_is_refused(
    kwargs: Dict[str, Any], first: str, second: str
) -> None:
    with pytest.raises(ValueError) as raised:
        Ros2EgoConfig(**kwargs)
    message = str(raised.value)
    assert f"{first} and {second} are one topic with two message types" in message


def test_two_sources_may_read_one_topic_of_one_type() -> None:
    config = Ros2EgoConfig(
        sources=(
            CommandSourceConfig(name="a", kind="control", topic="ctl"),
            CommandSourceConfig(name="b", kind="control", topic="/ctl"),
            _steer_accel("/s", "/a"),
            CommandSourceConfig(
                name="vp2",
                kind="steer_accel",
                steering_topic="a",
                acceleration_topic="s",
            ),
        )
    )
    assert len(config.sources) == 4


@pytest.mark.parametrize("key", ["sources", "cameras"])
@pytest.mark.parametrize("value", [False, 0, "planner", {"name": "vp"}])
def test_a_source_or_camera_list_that_is_no_list_is_refused_naming_it(
    key: str, value: Any
) -> None:
    """#2217: ``sources: false`` failed iterating, naming no key."""
    with pytest.raises(ValueError, match=rf"^{key} must be a list of mappings, got "):
        Ros2EgoConfig.from_mapping({key: value})


@pytest.mark.parametrize("key", ["sources", "cameras"])
def test_a_source_or_camera_that_is_no_mapping_is_refused_naming_it(key: str) -> None:
    with pytest.raises(ValueError, match=rf"^{key}\[0\] must be a mapping, got 'x'"):
        Ros2EgoConfig.from_mapping({key: ["x"]})


@pytest.mark.parametrize("key", ["name", "kind"])
@pytest.mark.parametrize("absent", [True, False])
def test_a_source_without_its_name_or_kind_is_refused_naming_it(
    key: str, absent: bool
) -> None:
    """#2261: the constructor raised a TypeError, which the pre-run check
    does not catch, so the user saw a traceback."""
    source: dict[str, Any] = {"name": "planner", "kind": "trajectory", "topic": "/t"}
    if absent:
        del source[key]
    else:
        source[key] = None
    with pytest.raises(
        ValueError, match=rf"^command source: {key} is required, got None$"
    ):
        Ros2EgoConfig.from_mapping({"sources": [source]})


@pytest.mark.parametrize(
    "source",
    [
        {"name": "planner", "topic": "/t"},
        {"name": "planner", "kind": None, "topic": "/t"},
        {"kind": "trajectory", "topic": "/t"},
    ],
)
def test_the_pre_run_check_names_a_missing_name_or_kind(source: dict) -> None:
    from omegaconf import OmegaConf

    from autoware_carla_scenario.examples.run import _check_ros2_settings

    cfg = OmegaConf.create({"ego": {"entity": "ros2"}, "ros2": {"sources": [source]}})
    with pytest.raises(ValueError, match=r"^ros2: command source: \w+ is required"):
        _check_ros2_settings(cfg)


@pytest.mark.parametrize("name", [5, True, ["planner"]])
def test_a_source_name_that_is_no_string_is_refused(name: Any) -> None:
    with pytest.raises(ValueError, match=r"^command source: name must be a string"):
        CommandSourceConfig.from_mapping(
            {"name": name, "kind": "trajectory", "topic": "/t"}
        )


@pytest.mark.parametrize("frame_id", [False, 0, 5, ["base_link"]])
def test_a_camera_frame_id_that_is_no_string_is_refused(frame_id: Any) -> None:
    """#2261: false was read as unset, and 5 failed in the sensor thread."""
    with pytest.raises(
        ValueError, match=r"^camera 'camera': frame_id must be a string, got "
    ):
        Ros2CameraConfig.from_mapping({"topic": "/a", "frame_id": frame_id})


def test_a_camera_frame_id_null_or_empty_is_its_logical_id() -> None:
    for mapping in ({"frame_id": None}, {"frame_id": ""}, {}):
        camera = Ros2CameraConfig.from_mapping({"topic": "/a", **mapping})
        assert camera.header_frame_id == "camera"


@pytest.mark.parametrize("logical_id", ["", False, 7])
def test_a_camera_logical_id_must_be_a_non_empty_string(logical_id: Any) -> None:
    """#2261: "" published images with an empty frame_id."""
    with pytest.raises(
        ValueError, match=r"^camera: logical_id must be a non-empty string, got "
    ):
        Ros2CameraConfig.from_mapping({"topic": "/a", "logical_id": logical_id})
