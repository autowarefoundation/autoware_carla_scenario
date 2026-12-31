"""The HILS bridge (``scenario-hils``): signals, configuration, measurements, and
the bridge itself against a fake CARLA world, its devices on hilspy's
in-process ``mem://`` bus."""

from __future__ import annotations

import itertools
import json
import logging
import math
import os
import re
import struct
import threading
import time
import types
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pytest

from autoware_carla_scenario.hils import (
    SIGNALS,
    EgoState,
    HilsConfigError,
    ego_signals,
    load_config,
    parse_config,
)
from autoware_carla_scenario.hils.cli import example_config, main
from autoware_carla_scenario.hils.config import PHASES
from autoware_carla_scenario.hils.measurements import (
    LidarRevolution,
    camera_frame,
    lidar_scan_fields,
)

from ._fake_world import ActorsById, FakeActorList
from ._sticky_vehicle import StickyControlVehicle

hilspy = pytest.importorskip("hilspy")

_bus = itertools.count()


def _mem() -> str:
    """A fresh in-process bus, so tests running together never share one."""
    return f"mem://hils-test-{next(_bus)}"


# -- signals --------------------------------------------------------------------


def _state(**kwargs: Any) -> EgoState:
    defaults: dict[str, Any] = {
        "time": 1.0,
        "frame": 20,
        "location": (0.0, 0.0, 0.0),
        "rotation": (0.0, 0.0, 0.0),
    }
    return EgoState(**{**defaults, **kwargs})


def test_signals_cover_every_documented_name() -> None:
    assert set(ego_signals(_state())) == set(SIGNALS)


def test_driving_east_is_forward_and_a_course_of_90() -> None:
    s = ego_signals(_state(velocity=(10.0, 0.0, 0.0), acceleration=(1.0, 0.0, 0.0)))
    assert s["speed"] == pytest.approx(10.0)
    assert s["speed_kmh"] == pytest.approx(36.0)
    assert s["longitudinal_velocity"] == pytest.approx(10.0)
    assert s["lateral_velocity"] == pytest.approx(0.0)
    assert s["longitudinal_acceleration"] == pytest.approx(1.0)
    assert s["velocity_east"] == pytest.approx(10.0)
    assert s["velocity_north"] == pytest.approx(0.0)
    assert s["course"] == pytest.approx(90.0)
    assert s["heading"] == pytest.approx(90.0)


def test_the_vehicle_frame_follows_the_yaw_and_has_y_left() -> None:
    # Facing south (CARLA yaw 90: world +y), moving south and drifting east.
    s = ego_signals(_state(rotation=(0.0, 90.0, 0.0), velocity=(1.0, 5.0, 0.0)))
    assert s["heading"] == pytest.approx(180.0)
    assert s["longitudinal_velocity"] == pytest.approx(5.0)
    # East is the vehicle's left when it faces south.
    assert s["lateral_velocity"] == pytest.approx(1.0)
    assert s["velocity_north"] == pytest.approx(-5.0)


def test_turning_right_is_a_negative_yaw_rate() -> None:
    s = ego_signals(_state(angular_velocity=(0.0, 0.0, 10.0)))
    assert s["yaw_rate"] == pytest.approx(-10.0)
    assert s["yaw_rate_rad"] == pytest.approx(math.radians(-10.0))


def test_a_pitched_vehicle_resolves_its_velocity_along_its_own_axes() -> None:
    # Nose up 30 degrees, climbing along the nose: all forward, none vertical.
    cos30 = math.cos(math.radians(30.0))
    s = ego_signals(
        _state(rotation=(30.0, 0.0, 0.0), velocity=(10.0 * cos30, 0.0, 5.0))
    )
    assert s["pitch"] == pytest.approx(30.0)
    assert s["longitudinal_velocity"] == pytest.approx(10.0)
    assert s["vertical_velocity"] == pytest.approx(0.0, abs=1e-9)
    assert s["velocity_up"] == pytest.approx(5.0)


def test_a_rolled_vehicle_reads_world_up_as_lateral() -> None:
    # Rolled 90 degrees onto its side: world up is the body's left.
    s = ego_signals(_state(rotation=(0.0, 0.0, 90.0), velocity=(0.0, 0.0, 1.0)))
    assert s["roll"] == pytest.approx(90.0)
    assert s["lateral_velocity"] == pytest.approx(1.0)
    assert s["vertical_velocity"] == pytest.approx(0.0, abs=1e-9)


def test_roll_and_pitch_rates_are_right_handed() -> None:
    assert ego_signals(_state(angular_velocity=(5.0, 0.0, 0.0)))[
        "roll_rate"
    ] == pytest.approx(-5.0)
    assert ego_signals(_state(angular_velocity=(0.0, 5.0, 0.0)))[
        "pitch_rate"
    ] == pytest.approx(5.0)


def test_the_heading_wraps_into_0_to_360() -> None:
    s = ego_signals(_state(rotation=(0.0, 300.0, 0.0)))
    assert s["heading"] == pytest.approx(30.0)


@pytest.mark.parametrize("yaw", [0.0, 90.0, -90.0, 180.0, 37.5])
@pytest.mark.parametrize(
    "velocity",
    [
        (0.0, 0.0, 0.0),
        (0.0, -0.0, 0.0),
        (-0.0, 0.0, 0.0),
        (-0.0, -0.0, 0.0),
        (0.0, 0.0, 3.0),
    ],
)
def test_a_stopped_ego_has_a_course_of_0_whatever_its_heading_and_zeros(
    yaw: float, velocity: tuple[float, float, float]
) -> None:
    s = ego_signals(_state(rotation=(0.0, yaw, 0.0), velocity=velocity))
    assert math.copysign(1.0, s["course"]) == 1.0
    assert s["course"] == 0.0


@pytest.mark.parametrize(
    ("velocity", "course"),
    [
        ((0.0, -1e-9, 0.0), 0.0),
        ((1e-9, 0.0, 0.0), 90.0),
        ((0.0, 1e-9, 0.0), 180.0),
        ((-1e-9, 0.0, 0.0), 270.0),
        ((1e-300, -1e-300, 0.0), 45.0),
    ],
)
def test_a_tiny_velocity_still_gives_its_course(
    velocity: tuple[float, float, float], course: float
) -> None:
    s = ego_signals(_state(rotation=(0.0, 123.0, 0.0), velocity=velocity))
    assert s["course"] == pytest.approx(course)


def test_a_course_a_hair_west_of_north_stays_below_360() -> None:
    # atan2 gives a tiny negative angle, which % 360 rounds up to 360.0.
    s = ego_signals(_state(velocity=(-1e-17, -20.0, 0.0)))
    assert 0.0 <= s["course"] < 360.0
    assert s["course"] == 0.0


def test_a_heading_a_hair_west_of_north_stays_below_360() -> None:
    s = ego_signals(_state(rotation=(0.0, -90.0 - 1e-14, 0.0)))
    assert 0.0 <= s["heading"] < 360.0
    assert s["heading"] == 0.0


@pytest.mark.parametrize(
    ("velocity", "rotation"),
    [
        ((-1.0, -20.0, 0.0), (0.0, -91.0, 0.0)),
        ((3.0, 4.0, 0.0), (0.0, 300.0, 0.0)),
        ((-1e-9, -20.0, 0.0), (0.0, -90.0 - 1e-9, 0.0)),
    ],
)
def test_other_courses_and_headings_are_plain_modulo_360(
    velocity: tuple[float, float, float], rotation: tuple[float, float, float]
) -> None:
    s = ego_signals(_state(velocity=velocity, rotation=rotation))
    vx, vy, _ = velocity
    assert s["course"] == math.degrees(math.atan2(vx, -vy)) % 360.0
    assert s["heading"] == (rotation[1] + 90.0) % 360.0


def test_no_signal_of_a_vehicle_at_rest_is_a_negative_zero() -> None:
    # A text codec writes -0.0 as "-0.00".
    s = ego_signals(_state(rotation=(0.0, 45.0, 0.0)))
    negative = [name for name, value in s.items() if math.copysign(1.0, value) < 0]
    assert negative == []


def test_geolocation_and_controls() -> None:
    s = ego_signals(
        _state(geolocation=(35.5, 139.5, 40.0), throttle=0.3, reverse=True, gear=2)
    )
    assert s["latitude_rad"] == pytest.approx(math.radians(35.5))
    assert s["altitude"] == 40.0
    assert (s["throttle"], s["reverse"], s["gear"]) == (0.3, 1.0, 2.0)


# -- configuration --------------------------------------------------------------


def _device(**kwargs: Any) -> dict[str, Any]:
    return {"devices": {"d": {"url": "mem://x", **kwargs}}}


def _lidar(attributes: dict[str, Any]) -> dict[str, Any]:
    return _device(
        codec="lidar:vlp16",
        sensor={"blueprint": "sensor.lidar.ray_cast", "attributes": attributes},
    )


@pytest.mark.parametrize(
    "attributes",
    [
        {"sensor_tick": 0},
        {"sensor_tick": "0.0"},
        {"horizontal_fov": 360},
        {"horizontal_fov": 90.5, "sensor_tick": 0.0},
        {"rotation_frequency": 10, "horizontal_fov": 360},
        {"rotation_frequency": "20.0"},
        {"dropoff_general_rate": 0, "dropoff_zero_intensity": 1},
        {"dropoff_general_rate": 0.45, "dropoff_zero_intensity": "0.4"},
        {"dropoff_general_rate": "1", "dropoff_intensity_limit": 0.8},
        # Enough points for the channels, a revolution a tick at most, the
        # lasers between straight down and up (#2809).
        {"channels": 64, "points_per_second": 640},
        {"channels": "1", "points_per_second": 10, "upper_fov": 0},
        {"channels": 32.0, "range": "0.5"},
        {"channels": " +16 ", "points_per_second": "640000.00"},
        {"points_per_second": 2**31 - 1},
        {"rotation_frequency": 20},
        {"upper_fov": 90, "lower_fov": -90},
        {"lower_fov": 5},
        {"upper_fov": -25},
    ],
)
def test_a_lidar_sweeping_its_field_of_view_every_tick_is_read(
    attributes: dict[str, Any],
) -> None:
    sensor = parse_config(_lidar(attributes)).devices[0].sensor
    assert sensor is not None
    assert sensor.attributes == {k: str(v) for k, v in attributes.items()}


@pytest.mark.parametrize(
    "codec, blueprint",
    [
        ("RAW", "sensor.camera.rgb"),
        ("Raw", "sensor.camera.depth"),
        ("LIDAR:vlp16", "sensor.lidar.ray_cast"),
        ("Lidar:vlp16", "sensor.lidar.ray_cast"),
    ],
)
def test_a_sensor_s_codec_name_is_read_in_any_case(codec: str, blueprint: str) -> None:
    # hilspy opens RAW and LIDAR:MODEL as raw and lidar:MODEL (#3912).
    config = parse_config(_device(codec=codec, sensor={"blueprint": blueprint}))
    device = config.devices[0]
    assert device.sensor is not None
    if device.sensor.is_lidar:
        assert device.options["rpm"] == 600.0  # still the sensor's 10 Hz


@pytest.mark.parametrize(
    "blueprint",
    [
        "sensor.camera.rgb",
        "sensor.camera.depth",
        "sensor.camera.semantic_segmentation",
        "sensor.camera.instance_segmentation",
        "sensor.camera.normals",
    ],
)
def test_a_camera_whose_raw_data_is_bgra_is_accepted(blueprint: str) -> None:
    # Their raw data is a BGRA image, what a camera frame is made of (#4159).
    sensor = parse_config(_device(sensor={"blueprint": blueprint})).devices[0].sensor
    assert sensor is not None and sensor.blueprint == blueprint
    assert not sensor.is_lidar


@pytest.mark.parametrize(
    "codec, blueprint, refusal",
    [
        ("RAW", "sensor.lidar.ray_cast", "lidar:MODEL codec"),
        ("LIDAR:vlp16", "sensor.camera.rgb", "sent raw"),
    ],
)
def test_a_sensor_s_codec_of_the_other_kind_is_refused_in_any_case(
    codec: str, blueprint: str, refusal: str
) -> None:
    with pytest.raises(HilsConfigError, match=refusal):
        parse_config(_device(codec=codec, sensor={"blueprint": blueprint}))


def _messages(fields: dict[str, Any]) -> dict[str, Any]:
    return _device(codec="nmea", messages=[{"name": "GGA", "fields": fields}])


def test_the_example_configuration_parses() -> None:
    config = parse_config(__import__("yaml").safe_load(example_config()))
    assert [d.name for d in config.devices] == [
        "vehicle_can",
        "gnss",
        "lidar_top",
        "front_camera",
    ]
    assert config.clock == "simulation"
    assert config.role_name == "Ego"
    lidar = config.devices[2].sensor
    assert lidar is not None and lidar.is_lidar
    assert lidar.attributes["rotation_frequency"] == "10"


def test_fields_are_constants_signals_or_scaled_signals() -> None:
    config = parse_config(
        _messages(
            {
                "a": 4,
                "b": "D",
                "c": "$speed",
                "d": {"signal": "speed", "scale": 2.0, "offset": 1.0},
                "e": "$$speed",
            }
        )
    )
    values = config.devices[0].messages[0].values({"speed": 3.0})
    assert values == {"a": 4, "b": "D", "c": 3.0, "d": 7.0, "e": "$speed"}
    assert config.devices[0].messages[0].period is None


@pytest.mark.parametrize(
    ("document", "message"),
    [
        ({"devices": {}}, "no device"),
        ({"device": {}}, "unknown key"),
        (_messages({"a": "$nope"}), "unknown signal 'nope'"),
        (_messages({"a": {"scale": 2}}), "names a signal"),
        (
            _device(
                codec="raw",
                sensor={"blueprint": "sensor.camera.rgb"},
                messages=[{"name": "M"}],
            ),
            "has no messages or inputs",
        ),
        (
            _device(
                codec="raw",
                sensor={"blueprint": "sensor.lidar.ray_cast"},
            ),
            "lidar:MODEL codec",
        ),
        (
            _device(codec="sbf", sensor={"blueprint": "sensor.camera.rgb"}),
            "sent raw",
        ),
        (
            _device(sensor={"blueprint": "sensor.camera.rgb", "encoding": "gif"}),
            "'gif'",
        ),
        (_device(sensor={"blueprint": "sensor.other.gnss"}), "neither"),
        # Cameras whose raw data is not a BGRA image: every frame would fail,
        # and the ECU get none (#4159).
        (
            _device(sensor={"blueprint": "sensor.camera.optical_flow"}),
            r"d\.sensor\.blueprint: 'sensor\.camera\.optical_flow' is not a camera "
            r"whose raw data is a BGRA image; one of sensor\.camera\.rgb, ",
        ),
        (
            _device(sensor={"blueprint": "sensor.camera.dvs"}),
            r"d\.sensor\.blueprint: 'sensor\.camera\.dvs' is not a camera",
        ),
        (
            _device(sensor={"blueprint": "sensor.camera.rgb", "transform": {"w": 1}}),
            "unknown key",
        ),
        ({**_messages({"a": 1}), "clock": "fast"}, "'fast'"),
        # The CARLA port is an integer port number, never truncated or wrapped.
        ({**_messages({}), "carla": {"port": 2000.7}}, "carla.port: expected an"),
        ({**_messages({}), "carla": {"port": True}}, "carla.port: expected an"),
        ({**_messages({}), "carla": {"port": "2000"}}, "carla.port: expected an"),
        ({**_messages({}), "carla": {"port": math.inf}}, "carla.port: expected an"),
        ({**_messages({}), "carla": {"port": math.nan}}, "carla.port: expected an"),
        ({**_messages({}), "carla": {"port": -5}}, "carla.port: must be within"),
        ({**_messages({}), "carla": {"port": 0}}, "carla.port: must be within"),
        ({**_messages({}), "carla": {"port": 70000}}, "carla.port: must be within"),
        # Every duration is a finite number of the right sign.
        ({**_messages({}), "carla": {"timeout": -1.0}}, "carla.timeout: must be"),
        ({**_messages({}), "carla": {"timeout": 0}}, "carla.timeout: must be"),
        ({**_messages({}), "carla": {"timeout": math.nan}}, "carla.timeout: .*finite"),
        ({**_messages({}), "carla": {"timeout": math.inf}}, "carla.timeout: .*finite"),
        (
            {**_messages({}), "carla": {"timeout": 10**10}},
            r"carla.timeout: must be at most 1e9 seconds",
        ),
        (
            {**_messages({}), "carla": {"timeout": 1e9 + 1}},
            r"carla.timeout: must be at most 1e9 seconds",
        ),
        ({**_messages({}), "ego": {"wait": -3.0}}, "ego.wait: must not be negative"),
        ({**_messages({}), "ego": {"wait": math.inf}}, "ego.wait: .*finite"),
        ({**_messages({}), "ego": {"wait": math.nan}}, "ego.wait: .*finite"),
        (
            _device(codec="nmea", messages=[{"name": "GGA", "period": math.nan}]),
            r"messages\[0\].period: .*finite",
        ),
        (
            _device(codec="nmea", messages=[{"name": "GGA", "period": math.inf}]),
            r"messages\[0\].period: .*finite",
        ),
        (
            _device(codec="nmea", messages=[{"name": "GGA", "period": 0.0}]),
            r"messages\[0\].period: must be positive",
        ),
        (
            {**_messages({}), "lifecycle": {"startup": [{"sleep": math.nan}]}},
            r"startup\[0\].sleep: .*finite",
        ),
        (
            {**_messages({}), "lifecycle": {"startup": [{"sleep": -0.5}]}},
            r"startup\[0\].sleep: must not be negative",
        ),
        (
            {
                **_messages({}),
                "lifecycle": {
                    "startup": [{"wait": "d", "name": "M", "timeout": math.nan}]
                },
            },
            r"startup\[0\].timeout: .*finite",
        ),
        (
            {
                **_messages({}),
                "lifecycle": {"startup": [{"wait": "d", "name": "M", "timeout": 0}]},
            },
            r"startup\[0\].timeout: must be positive",
        ),
        # The other numbers are finite too.
        (_messages({"a": {"signal": "speed", "scale": math.nan}}), "scale: .*finite"),
        (_messages({"a": {"signal": "speed", "offset": math.inf}}), "offset: .*finite"),
        (
            _device(
                codec="raw",
                sensor={"blueprint": "sensor.camera.rgb", "transform": {"z": math.nan}},
            ),
            "transform.z: .*finite",
        ),
        (
            _device(
                codec="lidar:vlp16",
                sensor={
                    "blueprint": "sensor.lidar.ray_cast",
                    "intensity_scale": math.inf,
                },
            ),
            "intensity_scale: .*finite",
        ),
        # A LiDAR's revolutions: one sweep of the field of view, a world tick
        # a measurement (#1125).
        (_lidar({"sensor_tick": 0.1}), "attributes.sensor_tick: a LiDAR measures"),
        (_lidar({"sensor_tick": "0.05"}), "attributes.sensor_tick: a LiDAR"),
        (_lidar({"sensor_tick": "soon"}), "attributes.sensor_tick: .*finite"),
        (_lidar({"horizontal_fov": 400}), r"horizontal_fov: must be in \(0, 360\]"),
        (_lidar({"horizontal_fov": 0}), r"horizontal_fov: must be in \(0, 360\]"),
        (_lidar({"horizontal_fov": "nan"}), "horizontal_fov: .*finite"),
        # It turns a finite number of times a second, forward (#1478).
        (_lidar({"rotation_frequency": 0}), "rotation_frequency: must be positive"),
        (_lidar({"rotation_frequency": -10}), "rotation_frequency: must be positive"),
        (_lidar({"rotation_frequency": math.nan}), "rotation_frequency: .*finite"),
        (_lidar({"rotation_frequency": math.inf}), "rotation_frequency: .*finite"),
        (_lidar({"rotation_frequency": "abc"}), "rotation_frequency: .*finite"),
        # CARLA's drop-off proportions are from 0 to 1, unclamped (#1770).
        (
            _lidar({"dropoff_general_rate": 45}),
            r"dropoff_general_rate: must be in \[0, 1\]",
        ),
        (
            _lidar({"dropoff_general_rate": -0.1}),
            r"dropoff_general_rate: must be in \[",
        ),
        (_lidar({"dropoff_general_rate": "1.01"}), r"dropoff_general_rate: must be in"),
        (
            _lidar({"dropoff_zero_intensity": 1.5}),
            r"dropoff_zero_intensity: must be in",
        ),
        (_lidar({"dropoff_general_rate": "all"}), "dropoff_general_rate: .*finite"),
        # CARLA casts nothing (or asserts) with these, and the bridge sent
        # nothing without a word (#2809).
        (
            _lidar({"channels": 64, "points_per_second": 100}),
            r"points_per_second: 100 over 64 channels .* at least 640",
        ),
        # CARLA's 56000 points a second over 6000 channels is too few.
        (_lidar({"channels": 6000}), r"points_per_second: 56000 over 6000 channels"),
        # 32 channels by default.
        (_lidar({"points_per_second": 300}), r"at least 320 for 32 channels"),
        (_lidar({"channels": 0}), "channels: must be a positive whole number"),
        (_lidar({"channels": -4}), "channels: must be a positive whole number"),
        (_lidar({"channels": 16.5}), "channels: must be a positive whole number"),
        (_lidar({"channels": "many"}), "channels: must be a positive whole"),
        (_lidar({"points_per_second": 0}), "points_per_second: must be a positive"),
        (_lidar({"points_per_second": "1e5.5"}), "points_per_second: must be a"),
        # CARLA reads an int attribute up to its first non-digit (Atoi), and
        # YAML 1.1 reads 6.4e5 as text: CARLA would cast 6 points a second.
        (_lidar({"points_per_second": "6.4e5"}), r"points_per_second: .*'6\.4e5'"),
        (_lidar({"points_per_second": "1e5"}), r"points_per_second: .*'1e5'"),
        (_lidar({"channels": "3.2e1"}), r"channels: .*decimal digits"),
        (_lidar({"channels": "1_000"}), r"channels: .*'1_000'"),
        (_lidar({"channels": "0x20"}), r"channels: .*decimal digits"),
        (_lidar({"points_per_second": 2**31}), r"points_per_second: .*2147483647"),
        (_lidar({"points_per_second": 6.4e20}), "points_per_second: must be a"),
        (_lidar({"range": -5}), "range: must be positive"),
        (_lidar({"range": 0}), "range: must be positive"),
        (_lidar({"range": "inf"}), "range: .*finite"),
        (
            _lidar({"upper_fov": -30, "lower_fov": 15}),
            "lower_fov must be below upper_fov",
        ),
        (_lidar({"upper_fov": 5, "lower_fov": 5}), "lower_fov must be below"),
        (_lidar({"upper_fov": 95}), r"both in \[-90, 90\]"),
        (_lidar({"lower_fov": -91}), r"both in \[-90, 90\]"),
        # Against CARLA's other default: upper_fov 10, lower_fov -30.
        (_lidar({"lower_fov": 10}), "got lower_fov=10, upper_fov=10"),
        (_lidar({"upper_fov": -30}), "got lower_fov=-30, upper_fov=-30"),
        (_lidar({"upper_fov": "nan"}), "upper_fov: .*finite"),
        # More than a revolution a 0.05 s tick: each tick went out as one
        # revolution, some azimuths twice (#2809).
        (
            _lidar({"rotation_frequency": 30}),
            r"rotation_frequency: 30 .* must be at most 20",
        ),
        (_lidar({"rotation_frequency": "20.5"}), "rotation_frequency: .*at most 20"),
        # An attribute is text, a number or a bool, not "None" or "[1, 2]".
        (_lidar({"rotation_frequency": None}), "rotation_frequency: expected text"),
        (_lidar({"channels": [16, 32]}), "attributes.channels: expected text"),
        (
            _device(
                codec="raw",
                sensor={"blueprint": "sensor.camera.rgb", "attributes": {"fov": {}}},
            ),
            "attributes.fov: expected text",
        ),
    ],
)
def test_a_bad_configuration_is_refused(document: Any, message: str) -> None:
    with pytest.raises(HilsConfigError, match=message):
        parse_config(document)


# A raw channel's messages have no name (hilspy gives None), which the
# bridge's receiver skips: a wait on one always timed out, and its inputs
# never drove the ego (#3900). The codec is raw when omitted, and hilspy
# reads codec names in any case.
_RAW_CODECS: list[dict[str, Any]] = [{}, {"codec": "raw"}, {"codec": "RAW"}]


@pytest.mark.parametrize("codec", _RAW_CODECS)
@pytest.mark.parametrize("phase", PHASES)
def test_a_wait_on_a_raw_device_is_refused(codec: dict[str, Any], phase: str) -> None:
    document = {
        **_device(**codec),
        "lifecycle": {phase: [{"sleep": 0.1}, {"wait": "d", "name": "Ready"}]},
    }
    with pytest.raises(
        HilsConfigError,
        match=rf"^lifecycle\.{phase}\[1\]: device d's codec is raw: its messages "
        "have no name to wait for$",
    ):
        parse_config(document)


@pytest.mark.parametrize("codec", _RAW_CODECS)
def test_inputs_on_a_raw_device_are_refused(codec: dict[str, Any]) -> None:
    document = _device(
        **codec, inputs=[{"name": "Cmd", "command": {"throttle": "Accel"}}]
    )
    with pytest.raises(
        HilsConfigError,
        match=r"^devices\.d\.inputs: the device's codec is raw: its messages have "
        "no name to drive the ego by$",
    ):
        parse_config(document)


# hilspy's raw codec encodes no named message: a named send on one stopped
# the bridge at startup, and its periodic messages failed every scenario
# start (#4248).
@pytest.mark.parametrize("codec", _RAW_CODECS)
@pytest.mark.parametrize("phase", PHASES)
def test_a_named_send_to_a_raw_device_is_refused(
    codec: dict[str, Any], phase: str
) -> None:
    document = {
        **_device(**codec),
        "lifecycle": {
            phase: [
                {"send": "d", "data": "01"},
                {"send": "d", "name": "PowerOn", "fields": {"Ignition": 1}},
            ]
        },
    }
    with pytest.raises(
        HilsConfigError,
        match=rf"^lifecycle\.{phase}\[1\]: device d's codec is raw: its messages "
        "have no name to send; send data instead$",
    ):
        parse_config(document)


@pytest.mark.parametrize("codec", _RAW_CODECS)
def test_messages_on_a_raw_device_are_refused(codec: dict[str, Any]) -> None:
    document = _device(
        **codec, messages=[{"name": "Status", "period": 0.1, "fields": {"A": 1}}]
    )
    with pytest.raises(
        HilsConfigError,
        match=r"^devices\.d\.messages: the device's codec is raw: its messages "
        "have no name to send periodically$",
    ):
        parse_config(document)


@pytest.mark.parametrize("codec", _RAW_CODECS)
@pytest.mark.parametrize("phase", PHASES)
def test_a_data_send_to_a_raw_device_is_accepted(
    codec: dict[str, Any], phase: str
) -> None:
    document = {
        **_device(**codec),
        "lifecycle": {
            phase: [
                {"send": "d", "data": "4F 4E 0A"},
                {"send": "d", "id": 0x7DF, "data": [0x02, 0x11, 0x01]},
            ]
        },
    }
    steps = parse_config(document).steps(phase)
    assert [(s.name, s.frame_id, s.data) for s in steps] == [
        (None, None, b"ON\n"),
        (None, 0x7DF, b"\x02\x11\x01"),
    ]


def test_a_named_send_and_messages_on_a_named_codec_are_accepted() -> None:
    document = {
        **_device(codec="nmea", messages=[{"name": "GGA", "period": 0.1}]),
        "lifecycle": {"startup": [{"send": "d", "name": "RMC"}]},
    }
    config = parse_config(document)
    assert [m.name for m in config.devices[0].messages] == ["GGA"]
    assert config.steps("startup")[0].name == "RMC"


def test_check_reports_a_wait_on_a_raw_device(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "hils.yaml"
    path.write_text(
        "devices:\n"
        "  d: {url: 'mem://x', codec: raw}\n"
        "lifecycle:\n"
        "  startup:\n"
        "    - {wait: d, name: Ready}\n"
    )
    assert main([str(path), "--check"]) == 2
    assert (
        "lifecycle.startup[0]: device d's codec is raw: its messages have no name "
        "to wait for" in capsys.readouterr().err
    )


def test_a_raw_device_still_sends_raw_frames_and_has_no_inputs() -> None:
    # Only what needs a message name is refused: raw sends, sleeps and an
    # empty (or null) inputs list are as before, as are a wait and inputs on
    # a codec that names its messages.
    config = parse_config(
        {
            "devices": {
                "d": {"url": "mem://x", "inputs": []},
                "e": {"url": "mem://y", "codec": "RAW", "inputs": None},
                "f": {
                    "url": "mem://z",
                    "codec": "nmea",
                    "inputs": [{"name": "GGA", "command": {"throttle": 0.5}}],
                },
            },
            "lifecycle": {
                phase: [
                    {"send": "d", "id": 0x7DF, "data": "02 11 01"},
                    {"sleep": 0.1},
                    {"wait": "f", "name": "GGA"},
                ]
                for phase in PHASES
            },
        }
    )
    assert [d.inputs for d in config.devices[:2]] == [(), ()]
    assert all(
        [s.kind for s in steps] == ["send", "sleep", "wait"]
        for steps in config.lifecycle.values()
    )


def test_the_carla_timeout_takes_the_clients_longest() -> None:
    # 1e9 s is the longest a CARLA client takes (#3264).
    config = parse_config({**_messages({}), "carla": {"timeout": 1e9}})
    assert config.timeout == 1e9


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("carla: {port: .inf}", "carla.port: expected an"),
        ("carla: {port: .nan}", "carla.port: expected an"),
        ("carla: {port: 2000.7}", "carla.port: expected an"),
        ("carla: {port: 70000}", "carla.port: must be within"),
        ("carla: {timeout: .nan}", "carla.timeout: .*finite"),
        ("carla: {timeout: -.inf}", "carla.timeout: .*finite"),
        ("ego: {wait: .inf}", "ego.wait: .*finite"),
        ("lifecycle: {startup: [{sleep: .nan}]}", "sleep: .*finite"),
        (
            "lifecycle: {startup: [{wait: d, name: M, timeout: .inf}]}",
            "timeout: .*finite",
        ),
    ],
)
def test_a_bad_number_in_the_file_is_refused(
    tmp_path: Path, line: str, message: str
) -> None:
    path = tmp_path / "hils.yaml"
    path.write_text(f"{line}\ndevices: {{d: {{url: mem://x, codec: nmea}}}}\n")
    with pytest.raises(HilsConfigError, match=message):
        load_config(path)


def test_the_port_and_durations_in_range_are_read() -> None:
    config = parse_config(
        {
            **_messages({}),
            "carla": {"port": 65535, "timeout": 2},
            "ego": {"wait": 0},
            "lifecycle": {"startup": [{"sleep": 0}]},
        }
    )
    assert (config.port, config.timeout, config.ego_wait) == (65535, 2.0, 0.0)
    assert config.steps("startup")[0].seconds == 0.0


def test_the_command_refuses_a_bad_port_override(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "hils.yaml"
    path.write_text(example_config())
    for port, message in (
        ("0", "must be within 1-65535, got 0"),
        ("70000", "must be within 1-65535, got 70000"),
        ("2000.7", "expected an integer, got '2000.7'"),
    ):
        with pytest.raises(SystemExit) as exc:
            main([str(path), "--check", "--port", port])
        assert exc.value.code == 2
        assert f"argument --port: {message}" in capsys.readouterr().err


def test_relative_files_are_relative_to_the_configuration(tmp_path: Path) -> None:
    (tmp_path / "vehicle.dbc").write_text('VERSION ""\n')
    (tmp_path / "canvas.yaml").write_text("renderer: {}\n")
    path = tmp_path / "hils.yaml"
    path.write_text(
        "canvas: canvas.yaml\n"
        "devices:\n"
        "  can:\n"
        "    url: can://vcan0\n"
        "    codec: dbc:vehicle.dbc\n"
        "    messages: [{name: M, fields: {S: $speed}}]\n"
        "  lidar:\n"
        "    url: udp://127.0.0.1:2368\n"
        "    codec: lidar:vlp16\n"
        "    sensor: {blueprint: sensor.lidar.ray_cast}\n"
    )
    config = load_config(path)
    assert config.canvas == tmp_path / "canvas.yaml"
    assert config.devices[0].codec == f"dbc:{tmp_path / 'vehicle.dbc'}"
    # Not a file: a model name stays as it is.
    assert config.devices[1].codec == "lidar:vlp16"


def test_a_codec_file_name_that_cannot_be_looked_up_is_kept(tmp_path: Path) -> None:
    # Before Python 3.14, is_file() on too long a name raised an OSError out
    # of load_config (#3899); the name is kept as it is, as a model name is.
    name = "A" * 300 + ".dbc"
    path = tmp_path / "hils.yaml"
    path.write_text(
        "devices:\n"
        "  can:\n"
        "    url: can://vcan0\n"
        f"    codec: dbc:{name}\n"
        "    messages: [{name: M, fields: {S: $speed}}]\n"
    )
    config = load_config(path)
    assert config.devices[0].codec == f"dbc:{name}"


def test_a_home_relative_file_is_expanded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # hilspy expands no ``~``: the codec's file and a ``profiles`` option
    # reach it expanded, whether they exist or not.
    home = tmp_path / "home"
    home.mkdir()
    (home / "v.dbc").write_text('VERSION ""\n')
    monkeypatch.setenv("HOME", str(home))
    path = tmp_path / "config" / "hils.yaml"
    path.parent.mkdir()
    path.write_text(
        "devices:\n"
        "  can:\n"
        "    url: can://vcan0\n"
        "    codec: dbc:~/v.dbc\n"
        "    messages: [{name: M, fields: {S: $speed}}]\n"
        "  lidar:\n"
        "    url: udp://127.0.0.1:2368\n"
        "    codec: lidar:vlp16\n"
        "    options: {profiles: ~/p.yaml, rpm: 600}\n"
        "    sensor: {blueprint: sensor.lidar.ray_cast}\n"
    )
    config = load_config(path)
    assert config.devices[0].codec == f"dbc:{home / 'v.dbc'}"
    assert config.devices[1].options == {"profiles": str(home / "p.yaml"), "rpm": 600}
    assert config.devices[1].codec == "lidar:vlp16"


def test_an_absolute_codec_argument_is_passed_as_written(tmp_path: Path) -> None:
    # Only a ``~`` is expanded: an absolute argument is not normalized, as a
    # registered codec's argument need not be a path.
    path = tmp_path / "hils.yaml"
    path.write_text(
        "devices:\n"
        "  can:\n"
        "    url: can://vcan0\n"
        "    codec: custom://host//a/\n"
    )
    config = load_config(path)
    assert config.devices[0].codec == "custom://host//a/"


def test_a_relative_profiles_option_is_relative_to_the_configuration(
    tmp_path: Path,
) -> None:
    (tmp_path / "p.yaml").write_text("{}\n")
    path = tmp_path / "hils.yaml"
    path.write_text(
        "devices:\n"
        "  lidar:\n"
        "    url: udp://127.0.0.1:2368\n"
        "    codec: lidar:vlp16\n"
        "    options: {profiles: p.yaml}\n"
        "    sensor: {blueprint: sensor.lidar.ray_cast}\n"
    )
    config = load_config(path)
    assert config.devices[0].options == {
        "profiles": str(tmp_path / "p.yaml"),
        "rpm": 600.0,
    }


def _rpm_device(options: Any, frequency: Optional[float]) -> dict[str, Any]:
    sensor: dict[str, Any] = {"blueprint": "sensor.lidar.ray_cast"}
    if frequency is not None:
        sensor["attributes"] = {"rotation_frequency": frequency}
    device: dict[str, Any] = {"url": _mem(), "codec": "lidar:vlp16", "sensor": sensor}
    if options is not None:
        device["options"] = options
    return {"devices": {"lidar": device}}


@pytest.mark.parametrize(
    "options, frequency, rpm",
    [
        (None, None, 600.0),  # CARLA's 10 Hz
        (None, 20, 1200.0),
        ({"rpm": None}, 5, 300.0),
        ({"rpm": 1200}, 20, 1200),
    ],
)
def test_a_lidar_codec_turns_at_the_sensor_s_rotation_frequency(
    options: Any, frequency: Optional[float], rpm: float
) -> None:
    # The codec dates the rays and paces a revolution by its own rpm, 600
    # unless given: the sensor's rotation_frequency, the bridge's (#2872).
    config = parse_config(_rpm_device(options, frequency))
    assert config.devices[0].options["rpm"] == rpm


@pytest.mark.parametrize("rpm", [600, 1199.0, "1200", True])
def test_a_lidar_codec_rpm_other_than_the_sensor_s_is_refused(rpm: Any) -> None:
    with pytest.raises(HilsConfigError, match=r"devices\.lidar\.options\.rpm: .*20 Hz"):
        parse_config(_rpm_device({"rpm": rpm}, 20))


@pytest.mark.parametrize("frame_rate", [20, 20.0])
def test_a_scanning_lidar_codec_takes_the_frame_rate(frame_rate: float) -> None:
    # A Seyond or Cepton sensor scans frames: frame_rate stands for rpm,
    # and is the sensor's rotation_frequency too.
    document = _rpm_device({"frame_rate": frame_rate}, 20)
    document["devices"]["lidar"]["codec"] = "lidar:falcon_k1"
    options = parse_config(document).devices[0].options
    assert options == {"frame_rate": frame_rate}


@pytest.mark.parametrize(
    "options, match",
    [
        ({"frame_rate": 10}, r"options\.frame_rate: .*20 Hz.*20 frames a second"),
        ({"frame_rate": "20"}, r"options\.frame_rate: "),
        ({"frame_rate": 20, "rpm": 1200}, r"options: rpm and frame_rate"),
    ],
)
def test_a_lidar_frame_rate_other_than_the_sensor_s_is_refused(
    options: dict[str, Any], match: str
) -> None:
    with pytest.raises(HilsConfigError, match=match):
        parse_config(_rpm_device(options, 20))


def test_an_angle_table_is_relative_to_the_configuration(tmp_path: Path) -> None:
    (tmp_path / "table.bin").write_bytes(b"\0")
    path = tmp_path / "hils.yaml"
    path.write_text(
        "devices:\n"
        "  lidar:\n"
        "    url: udp://127.0.0.1:8010\n"
        "    codec: lidar:robin_e1x\n"
        "    options: {angle_table: table.bin, http: '127.0.0.1:8010'}\n"
        "    sensor: {blueprint: sensor.lidar.ray_cast}\n"
    )
    assert load_config(path).devices[0].options == {
        "angle_table": str(tmp_path / "table.bin"),
        "http": "127.0.0.1:8010",
        "rpm": 600.0,
    }


def _scan_packets(codec: str, options: dict[str, Any]) -> int:
    """How many packets the codec sends one 4-point revolution in."""
    url = _mem()
    receiver = hilspy.open(url, codec, frame="packet")
    sender = hilspy.open(url, codec, **options)
    try:
        sender.send(
            "scan",
            {
                "x": [10.0, 0.0, -10.0, 0.0],
                "y": [0.0, -10.0, 0.0, 10.0],
                "z": [0.0] * 4,
                "intensity": [100] * 4,
            },
        )
        return len(_drain(receiver))
    finally:
        sender.close()
        receiver.close()


def test_a_lidar_revolution_is_paced_at_the_sensor_s_rotation_frequency() -> None:
    # The codec the configuration opens sends a 20 Hz sensor's revolution
    # as a 1200 rpm sensor does, not as its default 600 rpm one (#2872).
    device = parse_config(_rpm_device(None, 20)).devices[0]
    sent = _scan_packets(device.codec, dict(device.options))
    assert sent == _scan_packets(device.codec, {"rpm": 1200})
    assert sent < _scan_packets(device.codec, {})


_NO_SUCH_USER = "~nosuchuser3908xyz"


def test_a_config_path_for_an_unknown_user_is_a_config_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # expanduser() raises RuntimeError for a user there is none of (#3908).
    with pytest.raises(HilsConfigError, match="cannot expand"):
        load_config(f"{_NO_SUCH_USER}/hils.yaml")
    assert main([f"{_NO_SUCH_USER}/hils.yaml", "--check"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("scenario-hils: configuration: cannot expand")
    assert err.count("\n") == 1


def test_a_canvas_for_an_unknown_user_is_a_config_error(tmp_path: Path) -> None:
    path = tmp_path / "hils.yaml"
    path.write_text(f"canvas: {_NO_SUCH_USER}/canvas.yaml\n")
    with pytest.raises(HilsConfigError, match="canvas: cannot expand"):
        load_config(path)


def test_a_codec_file_for_an_unknown_user_is_kept(tmp_path: Path) -> None:
    # A codec argument that names no file is kept as it is (#3899, #3908).
    path = tmp_path / "hils.yaml"
    path.write_text(
        "devices:\n"
        "  can:\n"
        "    url: can://vcan0\n"
        f"    codec: dbc:{_NO_SUCH_USER}/v.dbc\n"
        "    messages: [{name: M, fields: {S: $speed}}]\n"
    )
    assert load_config(path).devices[0].codec == f"dbc:{_NO_SUCH_USER}/v.dbc"


def test_a_missing_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(HilsConfigError, match="not a file"):
        load_config(tmp_path / "absent.yaml")


def test_a_file_that_is_not_utf8_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "hils.yaml"
    path.write_bytes(b"devices: {d: {url: mem://x, codec: nmea}}\n# \xff\xfe\n")
    with pytest.raises(HilsConfigError, match="not UTF-8") as info:
        load_config(path)
    assert str(path) in str(info.value)


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="root reads a file whatever its mode",
)
def test_an_unreadable_file_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "hils.yaml"
    path.write_text(example_config())
    path.chmod(0)
    try:
        with pytest.raises(HilsConfigError, match="cannot be read") as info:
            load_config(path)
    finally:
        path.chmod(0o600)
    assert str(path) in str(info.value)


def test_a_failing_read_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "hils.yaml"
    path.write_text(example_config())

    def refuse(self: Path, *args: Any, **kwargs: Any) -> str:
        raise PermissionError(13, "Permission denied", str(self))

    monkeypatch.setattr(Path, "read_text", refuse)
    with pytest.raises(HilsConfigError, match="cannot be read") as info:
        load_config(path)
    assert str(path) in str(info.value)


def _repeated(tmp_path: Path, text: str) -> str:
    path = tmp_path / "hils.yaml"
    path.write_text(text)
    with pytest.raises(HilsConfigError) as info:
        load_config(path)
    message = str(info.value)
    assert message.startswith(f"{path}:")
    return message


def test_a_repeated_top_level_key_is_refused(tmp_path: Path) -> None:
    # PyYAML kept the second `carla:` block and dropped the first (#3343).
    message = _repeated(
        tmp_path,
        "carla: {port: 2000}\n"
        "devices: {d: {url: mem://x, codec: nmea}}\n"
        "carla: {port: 3000}\n",
    )
    assert ":3:1: carla: the key 'carla' is given twice, at 1:1 and at 3:1" in message


def test_a_repeated_key_in_a_nested_block_is_refused(tmp_path: Path) -> None:
    message = _repeated(
        tmp_path,
        "carla:\n"
        "  host: sim-host\n"
        "  port: 2000\n"
        "  port: 3000\n"
        "devices: {d: {url: mem://x, codec: nmea}}\n",
    )
    assert ":4:3: carla.port: the key 'port' is given twice, at 3:3 and at 4:3" in (
        message
    )


def test_a_repeated_device_name_is_refused(tmp_path: Path) -> None:
    # A device block copied under the same name dropped the first device and
    # its streams, and the bridge started without it (#3343).
    message = _repeated(
        tmp_path,
        "devices:\n"
        "  gnss:\n"
        "    url: mem://first\n"
        "    codec: nmea\n"
        "  gnss:\n"
        "    url: mem://second\n"
        "    codec: nmea\n",
    )
    assert ":5:3: devices.gnss: the key 'gnss' is given twice, at 2:3 and at 5:3" in (
        message
    )


def test_a_key_repeated_in_another_spelling_is_refused(tmp_path: Path) -> None:
    # Keys are compared as YAML reads them: 1005 and 0x3ED are one key.
    message = _repeated(
        tmp_path,
        "devices:\n"
        "  d:\n"
        "    url: mem://x\n"
        "    codec: nmea\n"
        "    messages:\n"
        "      - {name: A, fields: {1005: 1, 0x3ED: 2}}\n",
    )
    assert (
        "devices.d.messages[0].fields.0x3ED: the key '0x3ED' (the same as '1005') "
        "is given twice, at 6:28 and at 6:37"
    ) in message


def test_a_key_repeated_in_one_flow_mapping_gives_both_columns(
    tmp_path: Path,
) -> None:
    message = _repeated(tmp_path, "carla: {port: 2000, port: 3000}\n")
    assert ":1:21: carla.port: the key 'port' is given twice, at 1:9 and at 1:21" in (
        message
    )


def test_a_key_repeated_through_an_alias_is_refused(tmp_path: Path) -> None:
    # An alias is its anchor's very node: comparing nodes missed it.
    message = _repeated(tmp_path, "carla: {&k port: 2000, *k: 3000}\n")
    assert ":1:24: carla.port: the key 'port' is given twice, at 1:9 and at 1:24" in (
        message
    )


def test_a_device_name_repeated_through_an_alias_is_refused(tmp_path: Path) -> None:
    message = _repeated(
        tmp_path,
        "devices:\n"
        "  &n gnss: {url: mem://first, codec: nmea}\n"
        "  *n : {url: mem://second, codec: nmea}\n",
    )
    assert ":3:3: devices.gnss: the key 'gnss' is given twice, at 2:3 and at 3:3" in (
        message
    )


@pytest.mark.parametrize(
    ("first", "second", "message"),
    [
        (1, "1", "devices.d.options.1: the keys 1 and '1' are both the text '1'"),
        ("1", 1, "devices.d.options.1: the keys '1' and 1 are both the text '1'"),
        (
            1.5,
            "1.5",
            "devices.d.options.1.5: the keys 1.5 and '1.5' are both the text '1.5'",
        ),
        (
            True,
            "True",
            "devices.d.options.True: the keys true and 'True' are both the text "
            "'True'",
        ),
        (
            None,
            "None",
            "devices.d.options.None: the keys null and 'None' are both the text "
            "'None'",
        ),
        (
            math.inf,
            "inf",
            "devices.d.options.inf: the keys .inf and 'inf' are both the text 'inf'",
        ),
    ],
)
def test_option_keys_of_one_text_are_refused(
    first: Any, second: Any, message: str
) -> None:
    # Turned into text, the two keys were one, and the second value replaced
    # the first without a word (#3347).
    with pytest.raises(HilsConfigError) as info:
        parse_config(_device(options={first: "first", second: "second"}))
    assert str(info.value) == f"{message}; give it once"


def test_attribute_keys_of_one_text_are_refused() -> None:
    # YAML gives a mapping keys of any type; _lidar() is typed for text keys.
    attributes: dict[Any, Any] = {7: "a", "7": "b"}
    with pytest.raises(HilsConfigError) as info:
        parse_config(_lidar(attributes))
    assert str(info.value) == (
        "devices.d.sensor.attributes.7: the keys 7 and '7' are both the text '7'; "
        "give it once"
    )


def test_huge_keys_of_one_text_keep_the_message_short() -> None:
    digits = "9" * 4000
    with pytest.raises(HilsConfigError) as info:
        parse_config(_device(options={int(digits): "first", digits: "second"}))
    message = str(info.value)
    assert message.startswith("devices.d.options: the keys ")
    assert message.count("too large to show") == 3
    assert len(message) < 1000


def _one_text(tmp_path: Path, device: str) -> str:
    # YAML reads 1 and "1" as two keys, so the repeated-key check lets them
    # through; the configuration refuses them once they become text.
    path = tmp_path / "hils.yaml"
    path.write_text("devices:\n  d:\n    url: mem://x\n" + device)
    with pytest.raises(HilsConfigError) as info:
        load_config(path)
    return str(info.value)


def test_option_keys_of_one_text_in_a_file_are_refused(tmp_path: Path) -> None:
    message = _one_text(tmp_path, '    options: {1: first, "1": second}\n')
    assert message == (
        "devices.d.options.1: the keys 1 and '1' are both the text '1'; give it once"
    )


def test_attribute_keys_of_one_text_in_a_file_are_refused(tmp_path: Path) -> None:
    message = _one_text(
        tmp_path,
        "    codec: lidar:vlp16\n"
        "    sensor:\n"
        "      blueprint: sensor.lidar.ray_cast\n"
        '      attributes: {7: a, "7": b}\n',
    )
    assert message == (
        "devices.d.sensor.attributes.7: the keys 7 and '7' are both the text '7'; "
        "give it once"
    )


def test_a_merged_option_key_of_one_text_is_refused(tmp_path: Path) -> None:
    # A mapping's own key overrides a merged one only when YAML reads them as
    # one key: 1 and '1' are two, which become one text.
    message = _one_text(tmp_path, "    options: {<<: {1: a}, '1': b}\n")
    assert message == (
        "devices.d.options.1: the keys 1 and '1' are both the text '1'; give it once"
    )


def test_distinct_option_and_attribute_keys_keep_their_text() -> None:
    config = parse_config(
        _device(
            codec="lidar:vlp16",
            options={1: "one", "2": "two", 3.5: "x"},
            sensor={
                "blueprint": "sensor.lidar.ray_cast",
                "attributes": {7: "a", "8": "b", "channels": 16},
            },
        )
    )
    device = config.devices[0]
    # The lidar codec adds its rpm option.
    assert {k: v for k, v in device.options.items() if k != "rpm"} == {
        "1": "one",
        "2": "two",
        "3.5": "x",
    }
    assert device.sensor is not None
    assert device.sensor.attributes == {"7": "a", "8": "b", "channels": "16"}


def test_a_repeated_null_key_is_refused(tmp_path: Path) -> None:
    message = _repeated(
        tmp_path,
        "devices: {d: {url: mem://x, codec: nmea}}\n~: 1\nnull: 2\n",
    )
    assert ":3:1: null: the key 'null' (the same as '~') is given twice" in message


def test_keys_merged_from_a_list_may_be_overridden(tmp_path: Path) -> None:
    # The first source in a `<<` list wins over the later ones, and the
    # mapping's own key over both: no key is repeated.
    path = tmp_path / "hils.yaml"
    path.write_text(
        "devices:\n"
        "  a: &a {url: mem://a, codec: nmea}\n"
        "  b: &b {url: mem://b, codec: nmea}\n"
        "  d:\n"
        "    <<: [*a, *b]\n"
        "  e:\n"
        "    <<: [*a, *b]\n"
        "    url: mem://e\n"
    )
    config = load_config(path)
    assert [(d.name, d.url) for d in config.devices] == [
        ("a", "mem://a"),
        ("b", "mem://b"),
        ("d", "mem://a"),
        ("e", "mem://e"),
    ]


def test_a_merge_list_source_with_a_repeated_key_is_refused(tmp_path: Path) -> None:
    message = _repeated(
        tmp_path,
        "devices:\n" "  d:\n" "    <<: [{url: mem://a}, {codec: nmea, codec: nmea}]\n",
    )
    assert "devices.d.<<[1].codec: the key 'codec' is given twice" in message


def test_a_key_a_merge_brings_in_may_be_overridden(tmp_path: Path) -> None:
    path = tmp_path / "hils.yaml"
    path.write_text(
        "devices:\n"
        "  base: &base {url: mem://x, codec: nmea}\n"
        "  d:\n"
        "    <<: *base\n"
        "    url: mem://y\n"
    )
    config = load_config(path)
    assert [d.name for d in config.devices] == ["base", "d"]
    assert config.devices[1].url == "mem://y"


def test_a_merge_source_with_a_repeated_key_is_refused(tmp_path: Path) -> None:
    message = _repeated(
        tmp_path,
        "devices:\n"
        "  base: &base {url: mem://x, url: mem://z, codec: nmea}\n"
        "  d:\n"
        "    <<: *base\n",
    )
    assert "devices.base.url: the key 'url' is given twice" in message


@pytest.mark.parametrize(
    "shipped",
    [
        Path(__file__).parents[2]
        / "src"
        / "autoware_carla_scenario"
        / "hils"
        / "example.yaml",
    ],
    ids=lambda path: path.name,
)
def test_the_shipped_configurations_load(shipped: Path) -> None:
    # The repeated-key check refuses none of the configurations shipped.
    config = load_config(shipped)
    assert config.devices


def test_the_command_reports_an_undecodable_file_on_one_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "hils.yaml"
    path.write_bytes(b"\xff\xfe\x00")
    assert main([str(path)]) == 2
    captured = capsys.readouterr()
    lines = captured.err.splitlines()
    assert len(lines) == 1, captured.err
    assert lines[0].startswith(f"scenario-hils: {path}: not UTF-8")
    assert "Traceback" not in captured.err


# -- measurements ---------------------------------------------------------------


def test_a_lidar_scan_has_y_left_and_byte_intensities() -> None:
    points = np.array([[1.0, 2.0, 3.0, 0.5], [4.0, -5.0, 6.0, 2.0]], np.float32)
    fields = lidar_scan_fields(points)
    np.testing.assert_array_equal(fields["x"], [1.0, 4.0])
    np.testing.assert_array_equal(fields["y"], [-2.0, 5.0])
    np.testing.assert_array_equal(fields["z"], [3.0, 6.0])
    np.testing.assert_array_equal(fields["intensity"], [128, 255])
    assert fields["intensity"].dtype == np.uint8


def _points(n: int) -> np.ndarray:
    return np.full((n, 4), float(n), np.float32)


def test_arcs_gather_into_revolutions() -> None:
    # 10 Hz at 20 Hz ticks: half a revolution a tick.
    revolution = LidarRevolution(10.0, 0.05)
    assert revolution.add(0.05, _points(1)) is None
    whole = revolution.add(0.10, _points(2))
    assert whole is not None and len(whole) == 3
    assert revolution.add(0.15, _points(4)) is None
    whole = revolution.add(0.20, _points(8))
    assert whole is not None and len(whole) == 12


def test_a_lidar_turning_once_a_measurement_yields_each() -> None:
    # One revolution a tick, every other measurement lost: two a measurement.
    revolution = LidarRevolution(20.0, 0.05)
    for i in range(1, 4):
        whole = revolution.add(0.1 * i, _points(i))
        assert whole is not None and len(whole) == i


def test_a_restarted_world_clock_starts_a_new_revolution() -> None:
    revolution = LidarRevolution(10.0, 0.05)
    assert revolution.add(5.0, _points(1)) is None
    assert revolution.add(0.05, _points(2)) is None  # a new episode
    whole = revolution.add(0.10, _points(4))
    assert whole is not None and len(whole) == 6


def test_camera_frames_in_every_encoding() -> None:
    bgra = np.zeros((2, 3, 4), np.uint8)
    bgra[..., 0], bgra[..., 1], bgra[..., 2], bgra[..., 3] = 10, 20, 30, 255
    raw = bgra.tobytes()
    assert np.asarray(camera_frame(raw, 3, 2, "bgra")).shape == (2, 3, 4)
    assert list(np.asarray(camera_frame(raw, 3, 2, "bgr"))[0, 0]) == [10, 20, 30]
    assert list(np.asarray(camera_frame(raw, 3, 2, "rgb"))[0, 0]) == [30, 20, 10]
    import io

    from PIL import Image

    for encoding in ("jpeg", "png"):
        data = camera_frame(raw, 3, 2, encoding)
        assert isinstance(data, bytes)
        with Image.open(io.BytesIO(data)) as image:
            assert image.format == encoding.upper()
            decoded = np.asarray(image.convert("RGB"))
        assert decoded.shape == (2, 3, 3)
        # The file shows the colours CARLA rendered (BGRA 10, 20, 30 is RGB
        # 30, 20, 10): PNG exactly, JPEG within its loss.
        np.testing.assert_allclose(
            decoded[0, 0].astype(int), [30, 20, 10], atol=0 if encoding == "png" else 3
        )
    with pytest.raises(ValueError, match="unknown camera encoding"):
        camera_frame(raw, 3, 2, "gif")
    # Not a BGRA image of that size (an optical flow's two float32 a pixel).
    with pytest.raises(ValueError, match="a 3x2 BGRA frame is 24 bytes, got 48"):
        camera_frame(bytes(48), 3, 2, "bgra")


# -- a camera on a v4l2:// device (#4196) -----------------------------------------
#
# hilspy's v4l2:// transport (0.19.5) reads format (RGB when left out, in any
# letter case; jpeg or png an encoded image), width and height (required for
# a raw format) off the URL, and refuses every frame of another format or
# size: the configuration refuses a camera that would send such frames.


def _v4l2_camera_document(
    url: str, encoding: Optional[str] = None, **attributes: Any
) -> Any:
    sensor: Dict[str, Any] = {"blueprint": "sensor.camera.rgb"}
    if encoding is not None:
        sensor["encoding"] = encoding
    if attributes:
        sensor["attributes"] = attributes
    return {"devices": {"cam": {"url": url, "sensor": sensor}}}


_HD: Dict[str, Any] = {"image_size_x": 1280, "image_size_y": 720}


@pytest.mark.parametrize(
    ("document", "message"),
    [
        # hilspy README's form: no format is RGB, the sensor sends BGRA.
        (
            _v4l2_camera_document(
                "v4l2:///dev/video10?width=1280&height=720&fps=20", **_HD
            ),
            r"devices\.cam\.url: no format \(hilspy's default, RGB\) does not "
            r"match the sensor's encoding 'bgra', which sends BGRA frames; "
            r"write format=BGRA \(accepted: BGRA, BGRx\)",
        ),
        # RGBA has BGRA's size but not its colours.
        (
            _v4l2_camera_document(
                "v4l2:///dev/video10?format=RGBA&width=800&height=600", "bgra"
            ),
            r"format=RGBA does not match the sensor's encoding 'bgra', which "
            r"sends BGRA frames; write format=BGRA \(accepted: BGRA, BGRx\)",
        ),
        (
            _v4l2_camera_document("v4l2:///dev/video10?format=BGRx", "bgr"),
            r"format=BGRx does not match the sensor's encoding 'bgr', which "
            r"sends BGR frames; write format=BGR \(accepted: BGR\)",
        ),
        (
            _v4l2_camera_document("v4l2:///dev/video10?format=BGRx&height=600"),
            r"devices\.cam\.url: format BGRx needs width and height",
        ),
        (
            _v4l2_camera_document("v4l2:///dev/video10?format=jpeg", "bgra"),
            r"devices\.cam\.url: format=jpeg does not match the sensor's "
            r"encoding 'bgra', which sends BGRA frames",
        ),
        (
            _v4l2_camera_document(
                "v4l2:///dev/video10?format=BGRA&width=1280&height=720", "rgb"
            ),
            r"format=BGRA does not match the sensor's encoding 'rgb', which "
            r"sends RGB frames",
        ),
        (
            _v4l2_camera_document("v4l2:///dev/video10?format=png", "jpeg"),
            r"format=png does not match the sensor's encoding 'jpeg'",
        ),
        (
            _v4l2_camera_document(
                "v4l2:///dev/video10?format=BGR&width=1280&height=720", "png"
            ),
            r"format=BGR does not match the sensor's encoding 'png'",
        ),
        # The size left at CARLA's 800x600.
        (
            _v4l2_camera_document(
                "v4l2:///dev/video10?format=BGRA&width=1280&height=720"
            ),
            r"devices\.cam\.url: width=1280&height=720 does not match the "
            r"sensor's image_size_x and image_size_y 800x600 \(CARLA's default "
            r"800x600 for what is left out\); write width=800&height=600",
        ),
        (
            _v4l2_camera_document(
                "v4l2:///dev/video10?format=BGRA&width=1280&height=720",
                image_size_x=1280,
            ),
            r"width=1280&height=720 does not match the sensor's image_size_x "
            r"and image_size_y 1280x600 \(CARLA's default",
        ),
        (
            _v4l2_camera_document(
                "v4l2:///dev/video10?format=BGR&width=640&height=720", "bgr", **_HD
            ),
            r"width=640&height=720 does not match the sensor's image_size_x and "
            r"image_size_y 1280x720; write width=1280&height=720",
        ),
        (
            _v4l2_camera_document(
                "v4l2:///dev/video10?format=BGRA&width=1280&height=x", **_HD
            ),
            r"width=1280&height=x does not match",
        ),
        # hilspy refuses a raw format without a size when it opens the device.
        (
            _v4l2_camera_document("v4l2:///dev/video10?format=BGRA&width=1280", **_HD),
            r"devices\.cam\.url: format BGRA needs width and height, the "
            r"sensor's image_size_x and image_size_y 1280x720; write "
            r"width=1280&height=720",
        ),
    ],
)
def test_a_v4l2_camera_must_send_what_its_url_takes(
    document: Any, message: str
) -> None:
    with pytest.raises(HilsConfigError, match=message):
        parse_config(document)


@pytest.mark.parametrize(
    ("url", "encoding", "attributes"),
    [
        ("v4l2:///dev/video10?format=BGRA&width=1280&height=720&fps=20", None, _HD),
        # hilspy reads the format in any letter case, and a later key over an
        # earlier one.
        ("v4l2:///dev/video10?format=bgra&width=1280&height=720", "bgra", _HD),
        ("v4l2:///dev/video10?format=RGB&format=BGR&width=1280&height=720", "bgr", _HD),
        ("V4L2:///dev/video10?width=1280&height=720", "rgb", _HD),
        ("v4l2:///dev/video10?format=RGB&width=+1280&height=0720", "rgb", _HD),
        # A format of the same bytes: hilspy reads a BGRx pixel as a BGRA one.
        ("v4l2:///dev/video10?format=BGRx&width=1280&height=720", "bgra", _HD),
        ("v4l2:///dev/video10?format=bgrx&width=800&height=600", None, {}),
        # CARLA's 800x600 when the size is left out.
        ("v4l2:///dev/video10?format=BGRA&width=800&height=600", None, {}),
        # An encoded image carries its own size, which hilspy scales.
        ("v4l2:///dev/video10?format=jpeg", "jpeg", _HD),
        ("v4l2:///dev/video10?format=JPG&width=640&height=480", "jpeg", _HD),
        ("v4l2:///dev/video10?format=png", "png", {}),
        # Not a v4l2:// device: the bytes go as they are.
        ("udp://127.0.0.1:5000", "jpeg", _HD),
        ("mem://cam?format=RGB", "bgra", {}),
    ],
)
def test_a_v4l2_camera_that_sends_what_its_url_takes(
    url: str, encoding: Optional[str], attributes: Dict[str, Any]
) -> None:
    (device,) = parse_config(_v4l2_camera_document(url, encoding, **attributes)).devices
    assert device.url == url


def test_the_examples_camera_matches_its_device(tmp_path: Path) -> None:
    import yaml

    config = parse_config(yaml.safe_load(example_config()), tmp_path)
    assert any(d.url.startswith("v4l2://") for d in config.devices)


def test_two_v4l2_devices_on_one_device_are_refused() -> None:
    # --setup refuses them (hils.host_devices): a run does too.
    url = "v4l2:///dev/video10?format=BGRA&width=800&height=600"
    camera = {"url": url, "sensor": {"blueprint": "sensor.camera.rgb"}}
    with pytest.raises(
        HilsConfigError,
        match=r"devices\.rear\.url: /dev/video10 is already 'front''s; give "
        r"each camera its own device",
    ):
        parse_config({"devices": {"front": camera, "rear": camera}})
    with pytest.raises(HilsConfigError, match="already 'front''s"):
        parse_config(
            {"devices": {"front": camera, "rear": {"url": "v4l2:///dev/video10"}}}
        )
    # Each on its own device, and other schemes sharing an address, are fine.
    config = parse_config(
        {
            "devices": {
                "front": camera,
                "rear": {**camera, "url": url.replace("video10", "video11")},
                "a": {"url": "mem://x"},
                "b": {"url": "mem://x"},
            }
        }
    )
    assert [d.name for d in config.devices] == ["front", "rear", "a", "b"]


def test_a_lidar_is_not_a_v4l2_camera() -> None:
    # A non-camera sensor's URL is not read as a camera's.
    config = parse_config(
        {
            "devices": {
                "lidar": {
                    "url": "udp://127.0.0.1:2368?format=RGB",
                    "codec": "lidar:vlp16",
                    "sensor": {"blueprint": "sensor.lidar.ray_cast"},
                }
            }
        }
    )
    assert config.devices[0].sensor is not None


# -- the bridge, against a fake CARLA ---------------------------------------------


class _Vector:
    def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> None:
        self.x, self.y, self.z = x, y, z


class _Rotation:
    def __init__(self, pitch: float = 0.0, yaw: float = 0.0, roll: float = 0.0) -> None:
        self.pitch, self.yaw, self.roll = pitch, yaw, roll


class _Transform:
    def __init__(self, location: Any, rotation: Any) -> None:
        self.location, self.rotation = location, rotation


class _Control:
    throttle, brake, steer, hand_brake, reverse, gear = 0.5, 0.0, 0.1, False, False, 1


class _Ego:
    type_id = "vehicle.test"

    def __init__(self, actor_id: int, role: str = "Ego") -> None:
        self.id = actor_id
        self.attributes = {"role_name": role}
        self.is_alive = True
        self.controls: List[Any] = []

    def get_control(self) -> _Control:
        return _Control()

    def apply_control(self, control: Any) -> None:
        self.controls.append(control)

    def apply_ackermann_control(self, control: Any) -> None:
        self.controls.append(control)


class _Blueprint:
    def __init__(self, blueprint_id: str) -> None:
        self.id = blueprint_id
        self.attributes: dict[str, str] = {"role_name": ""}

    def has_attribute(self, name: str) -> bool:
        return name in self.attributes

    def set_attribute(self, name: str, value: str) -> None:
        self.attributes[name] = value


class _Sensor:
    def __init__(self, blueprint: _Blueprint, parent: _Ego, transform: Any) -> None:
        self.attributes = dict(blueprint.attributes)
        self.blueprint = blueprint.id
        self.parent = parent
        self.transform = transform
        self.callback: Optional[Callable[[Any], None]] = None
        self.is_alive = True

    def listen(self, callback: Callable[[Any], None]) -> None:
        self.callback = callback

    def stop(self) -> None:
        self.callback = None

    def destroy(self) -> None:
        self.is_alive = False


class _ActorSnapshot:
    def __init__(self, x: float, speed: float) -> None:
        self._x, self._speed = x, speed

    def get_transform(self) -> _Transform:
        return _Transform(_Vector(self._x, 0.0, 0.0), _Rotation())

    def get_velocity(self) -> _Vector:
        return _Vector(self._speed)

    def get_acceleration(self) -> _Vector:
        return _Vector()

    def get_angular_velocity(self) -> _Vector:
        return _Vector()


class _Snapshot:
    def __init__(self, frame: int, elapsed: float, actors: dict[int, Any]) -> None:
        self.frame = frame
        self.delta_seconds = 0.05
        self.timestamp = types.SimpleNamespace(elapsed_seconds=elapsed)
        self._actors = actors

    def find(self, actor_id: int) -> Optional[Any]:
        return self._actors.get(actor_id)


class _Map:
    def transform_to_geolocation(self, location: Any) -> Any:
        return types.SimpleNamespace(
            latitude=35.0 + location.x * 1e-5, longitude=139.0, altitude=10.0
        )


class _World(ActorsById):
    """Ticks on demand: :meth:`tick` queues a snapshot the bridge then waits for."""

    def __init__(self) -> None:
        self.actors = FakeActorList()
        self.sensors: List[_Sensor] = []
        self.pending: List[_Snapshot] = []
        self.frame = 0
        self.speed = 10.0
        self._lock = threading.Lock()

    def get_actors(self) -> FakeActorList:
        return FakeActorList(a for a in self.actors if a.is_alive)

    def get_map(self) -> _Map:
        return _Map()

    def get_blueprint_library(self) -> Any:
        return types.SimpleNamespace(find=_Blueprint)

    def spawn_actor(
        self, blueprint: _Blueprint, transform: Any, attach_to: Any
    ) -> _Sensor:
        sensor = _Sensor(blueprint, attach_to, transform)
        self.sensors.append(sensor)
        return sensor

    def get_snapshot(self) -> _Snapshot:
        elapsed = self.frame * 0.05
        actors = {
            a.id: _ActorSnapshot(self.speed * elapsed, self.speed)
            for a in self.actors
            if a.is_alive
        }
        return _Snapshot(self.frame, elapsed, actors)

    def tick(self) -> None:
        with self._lock:
            self.frame += 1
            self.pending.append(self.get_snapshot())

    def wait_for_tick(self, timeout: float) -> _Snapshot:
        deadline = time.monotonic() + timeout
        while True:
            with self._lock:
                if self.pending:
                    return self.pending.pop(0)
            if time.monotonic() >= deadline:
                raise RuntimeError("time-out while waiting for the simulator")
            time.sleep(0.001)


def _carla(world: _World) -> types.SimpleNamespace:
    class Client:
        def __init__(self, host: str, port: int) -> None:
            self.address = (host, port)

        def set_timeout(self, timeout: float) -> None:
            pass

        def get_world(self) -> _World:
            return world

    return types.SimpleNamespace(
        Client=Client, Transform=_Transform, Location=_Vector, Rotation=_Rotation
    )


def _drain(channel: Any) -> List[Any]:
    return list(iter(lambda: channel.recv(0.05), None))


# -- true north (#4340) ---------------------------------------------------------

_XODR = Path(__file__).resolve().parents[3] / "data" / "nishishinjuku_carla.xodr"


def _ecef(latitude: float, longitude: float) -> Tuple[float, float, float]:
    a, f = 6378137.0, 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    lat, lon = math.radians(latitude), math.radians(longitude)
    n = a / math.sqrt(1.0 - e2 * math.sin(lat) ** 2)
    return (
        n * math.cos(lat) * math.cos(lon),
        n * math.cos(lat) * math.sin(lon),
        n * (1.0 - e2) * math.sin(lat),
    )


def _true_step(here: Any, there: Any) -> Tuple[float, float]:
    """``(north, east)`` metres from geolocation *here* to *there*, in the
    local tangent plane at *here*, by way of ECEF (independent of the
    bridge's own formula)."""
    p = _ecef(here.latitude, here.longitude)
    q = _ecef(there.latitude, there.longitude)
    d = (q[0] - p[0], q[1] - p[1], q[2] - p[2])
    lat, lon = math.radians(here.latitude), math.radians(here.longitude)
    east = -math.sin(lon) * d[0] + math.cos(lon) * d[1]
    north = (
        -math.sin(lat) * math.cos(lon) * d[0]
        - math.sin(lat) * math.sin(lon) * d[1]
        + math.cos(lat) * d[2]
    )
    return north, east


def _angle_between(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


class _GeoActorSnapshot:
    def __init__(self, carla: Any, location: Any, yaw: float, velocity: Any) -> None:
        self._transform = carla.Transform(location, carla.Rotation(yaw=yaw))
        self._velocity = velocity
        self._zero = type(velocity)(0.0, 0.0, 0.0)

    def get_transform(self) -> Any:
        return self._transform

    def get_velocity(self) -> Any:
        return self._velocity

    def get_acceleration(self) -> Any:
        return self._zero

    def get_angular_velocity(self) -> Any:
        return self._zero


def _bridge_signals(
    carla_module: Any,
    carla_map: Any,
    location: Any,
    yaw: float,
    velocity: Any,
) -> Dict[str, float]:
    """The signals the bridge gives for an ego at *location* on *carla_map*."""
    from autoware_carla_scenario.hils.bridge import HilsBridge

    bridge = HilsBridge(
        parse_config({"devices": {"d": {"url": _mem()}}}),
        carla_module=carla_module,
    )
    bridge._map = carla_map
    bridge._ego = _Ego(1)  # type: ignore[assignment]
    actor = _GeoActorSnapshot(carla_module, location, yaw, velocity)
    state = bridge._state(_Snapshot(3, 0.15, {1: actor}))  # type: ignore[arg-type]
    assert state is not None
    return ego_signals(state)


@pytest.fixture(scope="module")
def fixture_map() -> Tuple[Any, Any]:
    carla = pytest.importorskip("typesafe_carla.carla")
    return carla, carla.Map("nishishinjuku", _XODR.read_text())


@pytest.mark.parametrize("xy", [(0.0, 0.0), (500.0, -300.0), (-1200.0, 800.0)])
@pytest.mark.parametrize("yaw", [0.0, -90.0, 37.5, 180.0, 271.0])
def test_the_heading_is_the_true_bearing_of_the_ego_on_a_projected_map(
    fixture_map: Tuple[Any, Any], xy: Tuple[float, float], yaw: float
) -> None:
    """The fixture's geo-reference is a transverse Mercator about lon 141, at
    lon 139.69: grid north is about 0.76 degrees from true north, and the
    heading is the true bearing of the ego's forward axis, as its
    geolocation has it (#4340)."""
    carla, carla_map = fixture_map
    here = carla.Location(xy[0], xy[1], 0.0)
    forward = math.radians(yaw)
    there = carla.Location(xy[0] + math.cos(forward), xy[1] + math.sin(forward), 0.0)
    north, east = _true_step(
        carla_map.transform_to_geolocation(here),
        carla_map.transform_to_geolocation(there),
    )
    bearing = math.degrees(math.atan2(east, north)) % 360.0
    s = _bridge_signals(carla, carla_map, here, yaw, carla.Vector3D(0.0, 0.0, 0.0))
    assert _angle_between(s["heading"], bearing) < 0.01
    # Grid north is not true north here: the old heading is off.
    assert _angle_between((yaw + 90.0) % 360.0, bearing) > 0.5


def test_the_heading_east_on_the_fixture_map_is_about_89_24(
    fixture_map: Tuple[Any, Any],
) -> None:
    carla, carla_map = fixture_map
    s = _bridge_signals(
        carla, carla_map, carla.Location(0.0, 0.0, 0.0), 0.0, carla.Vector3D()
    )
    assert s["heading"] == pytest.approx(89.237, abs=0.01)


@pytest.mark.parametrize(
    "velocity", [(10.0, 0.0), (0.0, -10.0), (-3.0, 4.0), (7.0, 7.0), (-0.2, 25.0)]
)
def test_ned_velocities_and_course_follow_the_geolocation_track(
    fixture_map: Tuple[Any, Any], velocity: Tuple[float, float]
) -> None:
    carla, carla_map = fixture_map
    x, y, dt = 300.0, 200.0, 0.1
    vx, vy = velocity
    here = carla.Location(x, y, 0.0)
    north, east = _true_step(
        carla_map.transform_to_geolocation(here),
        carla_map.transform_to_geolocation(
            carla.Location(x + vx * dt, y + vy * dt, 0.0)
        ),
    )
    track_n, track_e = north / dt, east / dt
    s = _bridge_signals(carla, carla_map, here, 0.0, carla.Vector3D(vx, vy, 0.0))
    track = math.degrees(math.atan2(track_e, track_n)) % 360.0
    assert _angle_between(s["course"], track) < 0.01
    vn, ve = s["velocity_north"], s["velocity_east"]
    assert _angle_between(math.degrees(math.atan2(ve, vn)), track) < 0.01
    # The map's metres and the ellipsoid's differ by its scale (~2e-4).
    assert math.hypot(vn, ve) == pytest.approx(math.hypot(track_n, track_e), rel=1e-3)
    assert vn == pytest.approx(track_n, abs=0.01 * math.hypot(vx, vy) * 0.2)
    assert ve == pytest.approx(track_e, abs=0.01 * math.hypot(vx, vy) * 0.2)
    # The speed is the world's, unturned.
    assert s["speed"] == pytest.approx(math.hypot(vx, vy))


def test_a_map_whose_geolocation_ignores_y_keeps_grid_north(world: _World) -> None:
    """A map (here the fake) that gives no bearing for grid north keeps the
    signals as they were: world -y is north."""
    carla = _carla(world)
    location = _Vector(5.0, -3.0, 0.0)
    for yaw, velocity in [
        (0.0, (10.0, 0.0)),
        (-91.0, (-1.0, -20.0)),
        (37.5, (3.0, 4.0)),
    ]:
        s = _bridge_signals(carla, _Map(), location, yaw, _Vector(*velocity, 0.0))
        vx, vy = velocity
        assert s["heading"] == (yaw + 90.0) % 360.0
        assert s["velocity_north"] == -vy
        assert s["velocity_east"] == vx
        assert s["course"] == math.degrees(math.atan2(vx, -vy)) % 360.0


def test_a_map_without_a_geo_reference_has_grid_north_as_true_north(
    fixture_map: Tuple[Any, Any],
) -> None:
    """Without a geoReference CARLA geolocates about (0, 0), where grid north
    is true north to well within the signals' precision."""
    carla, _ = fixture_map
    text = re.sub(
        r"<geoReference>.*?</geoReference>", "", _XODR.read_text(), flags=re.S
    )
    plain = carla.Map("plain", text)
    s = _bridge_signals(
        carla,
        plain,
        carla.Location(20.0, -10.0, 0.0),
        0.0,
        carla.Vector3D(10.0, 0.0, 0.0),
    )
    assert s["heading"] == pytest.approx(90.0, abs=1e-6)
    assert s["velocity_east"] == pytest.approx(10.0, abs=1e-6)
    assert s["velocity_north"] == pytest.approx(0.0, abs=1e-6)


def test_ego_state_turns_grid_bearings_by_grid_north() -> None:
    s = ego_signals(
        _state(rotation=(0.0, 0.0, 0.0), velocity=(10.0, 0.0, 0.0), grid_north=-2.0)
    )
    assert s["heading"] == pytest.approx(88.0)
    assert s["course"] == pytest.approx(88.0)
    assert s["velocity_north"] == pytest.approx(10.0 * math.sin(math.radians(2.0)))
    assert s["velocity_east"] == pytest.approx(10.0 * math.cos(math.radians(2.0)))
    assert ego_signals(_state(rotation=(0.0, -90.0, 0.0), grid_north=3.0))[
        "heading"
    ] == pytest.approx(3.0)
    assert ego_signals(_state(rotation=(0.0, -90.0, 0.0), grid_north=-3.0))[
        "heading"
    ] == pytest.approx(357.0)


def test_grid_north_bearing_of_degenerate_and_wrapped_steps() -> None:
    from autoware_carla_scenario.hils.signals import grid_north_bearing

    assert grid_north_bearing((35.0, 139.0), (35.0, 139.0)) == 0.0
    assert grid_north_bearing((35.0, 139.0), (math.nan, 139.0)) == 0.0
    assert grid_north_bearing((35.0, 139.0), (35.00001, 139.0)) == 0.0
    # East across the antimeridian, the short way.
    assert grid_north_bearing((10.0, 179.999995), (10.0, -179.999995)) == (
        pytest.approx(90.0)
    )
    assert grid_north_bearing((10.0, -179.999995), (10.0, 179.999995)) == (
        pytest.approx(-90.0)
    )


@pytest.fixture
def world() -> _World:
    w = _World()
    w.actors.append(_Ego(1))
    return w


#: How long a sensor takes to attach in the tests that date LiDAR scans on
#: the simulated clock: at once, or longer than the clock takes to follow
#: the wall clock meanwhile (``_STEP_POLL_S``), as a slow machine may.
_ATTACH_DELAYS = (0.0, 0.03)


@pytest.fixture(params=_ATTACH_DELAYS, ids=["quick_attach", "slow_attach"])
def attach_delay(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> float:
    from autoware_carla_scenario.hils import bridge as module

    delay = float(request.param)
    if delay:
        attach = module._SensorDevice.attach

        def slow(self: Any, *args: Any, **kwargs: Any) -> None:
            time.sleep(delay)
            attach(self, *args, **kwargs)

        monkeypatch.setattr(module._SensorDevice, "attach", slow)
    return delay


def _clock_of(bridge: Any, elapsed: float) -> float:
    """The simulated clock's time of the world's *elapsed* seconds, once
    ticks tie the two: while a sensor attaches the clock follows the wall
    clock, so its time before the first tick is not the world's then."""
    dated = bridge._clock_time(elapsed)
    assert dated is not None
    return float(dated)


def _bridge(document: dict[str, Any], world: _World) -> Any:
    from autoware_carla_scenario.hils.bridge import HilsBridge

    bridge = HilsBridge(parse_config(document), carla_module=_carla(world))
    bridge.connect()
    bridge.open_devices()
    return bridge


def test_periodic_messages_follow_the_ego_on_simulated_time(world: _World) -> None:
    url = _mem()
    receiver = hilspy.open(url, "nmea")
    bridge = _bridge(
        {
            "devices": {
                "gps": {
                    "url": url,
                    "codec": "nmea",
                    "messages": [
                        {
                            "name": "GGA",
                            "period": 0.1,
                            "fields": {
                                "latitude": "$latitude",
                                "longitude": "$longitude",
                                "fix_type": "Rtk",
                            },
                        }
                    ],
                }
            }
        },
        world,
    )
    try:
        world.tick()
        assert bridge.step()
        assert bridge.ego is not None and bridge.ego.id == 1
        # The first update starts the message: sent at once.
        first = _drain(receiver)
        assert [m.name for m in first] == ["GGA"]
        assert first[0]["latitude"] == pytest.approx(35.0 + 0.5e-5)
        for _ in range(4):  # 0.2 s more of simulated time: two more sends
            world.tick()
            assert bridge.step()
        later = _drain(receiver)
        assert len(later) == 2
        assert later[-1]["latitude"] > first[0]["latitude"]
        # No tick in time: nothing is sent, the bridge carries on.
        assert not bridge.step(0.01)
    finally:
        bridge.close()
        receiver.close()


def _lidar_measurement(time: float, n: int, half: int) -> Any:
    """*n* points on the *half* (0 or 1) of a circle one arc sweeps."""
    angles = np.linspace(half * np.pi, (half + 1) * np.pi, n, endpoint=False)
    points = np.zeros((n, 4), np.float32)
    points[:, 0] = 10.0 * np.cos(angles)
    points[:, 1] = 10.0 * np.sin(angles)
    points[:, 3] = 0.5
    return types.SimpleNamespace(timestamp=time, raw_data=points.tobytes())


def test_lidar_revolutions_go_out_as_the_sensors_packets(world: _World) -> None:
    url = _mem()
    receiver = hilspy.open(url, "lidar:vlp16", frame="packet")
    bridge = _bridge(
        {
            "devices": {
                "lidar": {
                    "url": url,
                    "codec": "lidar:vlp16",
                    "sensor": {
                        "blueprint": "sensor.lidar.ray_cast",
                        "transform": {"z": 2.0},
                        "attributes": {"rotation_frequency": 10, "channels": 16},
                    },
                }
            }
        },
        world,
    )
    try:
        world.tick()
        bridge.step()
        [sensor] = world.sensors
        assert sensor.parent.id == 1
        assert sensor.attributes["role_name"] == "lidar"
        assert sensor.attributes["channels"] == "16"
        assert sensor.transform.location.z == 2.0
        assert sensor.callback is not None
        # Half a revolution a tick: the first arc alone sends nothing.
        sensor.callback(_lidar_measurement(0.05, 500, 0))
        world.tick()
        bridge.step()
        assert _drain(receiver) == []
        sensor.callback(_lidar_measurement(0.10, 500, 1))
        for _ in range(4):  # the revolution's packets, paced over 100 ms
            world.tick()
            bridge.step()
        packets = _drain(receiver)
        assert packets and all(p.name == "scan" for p in packets)
        assert sum(len(p["x"]) for p in packets) == 1000
    finally:
        bridge.close()
        receiver.close()


@pytest.mark.parametrize("model", ["robin_w", "hummingbird_d1", "vista_x90"])
def test_scanning_lidar_frames_go_out_as_the_sensors_packets(
    world: _World, model: str
) -> None:
    # A Seyond or Cepton sensor scans a field of view: each revolution the
    # bridge gathers is one frame, of the points in the model's field of view.
    url = _mem()
    receiver = hilspy.open(url, f"lidar:{model}")
    bridge = _bridge(
        {
            "devices": {
                "lidar": {
                    "url": url,
                    "codec": f"lidar:{model}",
                    "options": {"frame_rate": 10},
                    "sensor": {
                        "blueprint": "sensor.lidar.ray_cast",
                        "attributes": {"rotation_frequency": 10, "channels": 16},
                    },
                }
            }
        },
        world,
    )
    try:
        world.tick()
        bridge.step()
        [sensor] = world.sensors
        assert sensor.callback is not None
        for time, half in ((0.05, 0), (0.10, 1), (0.15, 0), (0.20, 1), (0.25, 0)):
            sensor.callback(_lidar_measurement(time, 500, half))
            for _ in range(3):
                world.tick()
                bridge.step()
        for _ in range(4):
            world.tick()
            bridge.step()
        scan = receiver.recv(timeout=2)
        assert scan is not None and scan.name == "scan"
        assert scan["rpm"] is None  # it scans frames, it does not rotate
        # The points ahead, in the field of view, come back where they were.
        x, y = np.asarray(scan["x"]), np.asarray(scan["y"])
        assert len(x) > 0
        assert np.all(x > 0)
        np.testing.assert_allclose(np.hypot(x, y), 10.0, atol=0.01)
    finally:
        bridge.close()
        receiver.close()


def test_wall_clock_lidar_revolutions_are_dated_by_their_measurement(
    world: _World,
) -> None:
    # Sent once the arc completing them arrived, over a revolution, they would
    # be dated by their send; hilspy dates the packets from the timestamp the
    # bridge gives instead: the arcs' arrival, centred on the revolution.
    url = _mem()
    receiver = hilspy.open(url, "lidar:vlp16", frame="packet")
    bridge = _bridge(
        {
            "clock": "wall",
            "devices": {
                "lidar": {
                    "url": url,
                    "codec": "lidar:vlp16",
                    "sensor": {
                        "blueprint": "sensor.lidar.ray_cast",
                        "transform": {"z": 2.0},
                        "attributes": {"rotation_frequency": 10, "channels": 16},
                    },
                }
            },
        },
        world,
    )
    try:
        world.tick()
        bridge.step()
        [sensor] = world.sensors
        assert sensor.callback is not None
        first = time.time()
        sensor.callback(_lidar_measurement(0.05, 500, 0))
        world.tick()
        bridge.step()
        time.sleep(0.05)
        second = time.time()
        sensor.callback(_lidar_measurement(0.10, 500, 1))
        world.tick()
        bridge.step()
        packets: List[Any] = []
        deadline = time.time() + 2.0
        while sum(len(p["x"]) for p in packets) < 1000 and time.time() < deadline:
            packets.extend(_drain(receiver))
        assert sum(len(p["x"]) for p in packets) == 1000
        dated = min(float(p["timestamp"]) for p in packets)
        assert dated == pytest.approx(0.5 * (first + second) - 0.05, abs=0.01)
    finally:
        bridge.close()
        receiver.close()


def test_wall_clock_lidar_survives_an_empty_revolution(
    world: _World, caplog: pytest.LogCaptureFixture
) -> None:
    # A revolution without a point (every ray dropped, only sky in view) has
    # no time of its own: dated NaN, it dated every later revolution NaN and
    # silenced the LiDAR for the rest of the scenario (#2742).
    url = _mem()
    receiver = hilspy.open(url, "lidar:vlp16", frame="packet")
    bridge = _bridge(
        {
            "clock": "wall",
            "devices": {
                "lidar": {
                    "url": url,
                    "codec": "lidar:vlp16",
                    "sensor": {
                        "blueprint": "sensor.lidar.ray_cast",
                        "attributes": {"rotation_frequency": 10, "channels": 16},
                    },
                }
            },
        },
        world,
    )
    try:
        world.tick()
        bridge.step()
        [sensor] = world.sensors
        assert sensor.callback is not None
        [device] = bridge._sensors
        for t in (0.05, 0.10, 0.15, 0.20):
            sensor.callback(
                types.SimpleNamespace(
                    timestamp=t, raw_data=np.zeros((0, 4), np.float32).tobytes()
                )
            )
            world.tick()
            bridge.step()
        assert device._last_start is None
        # Said once, not every measurement (#2809).
        empty = [r for r in caplog.records if "without points" in r.getMessage()]
        assert len(empty) == 1 and "lidar" in empty[0].getMessage()
        # Its arcs are done with (the last may still reach into the next).
        assert len(device._arcs) <= 1
        for k in range(4):
            sensor.callback(_lidar_measurement(0.25 + 0.1 * k, 500, 0))
            world.tick()
            bridge.step()
            time.sleep(0.05)
            sensor.callback(_lidar_measurement(0.30 + 0.1 * k, 500, 1))
            world.tick()
            bridge.step()
            time.sleep(0.05)
        packets: List[Any] = []
        deadline = time.time() + 3.0
        while sum(len(p["x"]) for p in packets) < 4000 and time.time() < deadline:
            packets.extend(_drain(receiver))
        assert sum(len(p["x"]) for p in packets) == 4000
        stamps = [float(p["timestamp"]) for p in packets]
        assert all(math.isfinite(t) for t in stamps)
        assert device._last_start is not None and math.isfinite(device._last_start)
    finally:
        bridge.close()
        receiver.close()


@pytest.mark.usefixtures("attach_delay")
def test_simulated_clock_lidar_revolutions_are_dated_by_their_measurement(
    world: _World,
) -> None:
    # A renderer (carla_canvas) can deliver a measurement ticks after the
    # world took it: the packets carry when the revolution was measured, on
    # the simulated clock, not when the bridge sends them.
    url = _mem()
    receiver = hilspy.open(url, "lidar:vlp16", frame="packet")
    bridge = _bridge(
        {
            "devices": {
                "lidar": {
                    "url": url,
                    "codec": "lidar:vlp16",
                    "sensor": {
                        "blueprint": "sensor.lidar.ray_cast",
                        "attributes": {"rotation_frequency": 10, "channels": 16},
                    },
                }
            }
        },
        world,
    )
    try:
        assert bridge.clock is not None
        world.tick()
        bridge.step()
        [sensor] = world.sensors
        assert sensor.callback is not None
        for _ in range(2):
            world.tick()
            bridge.step()
        # The revolution measured from 0.0 s to 0.10 s reaches the bridge
        # late, at 0.20 s.
        sensor.callback(_lidar_measurement(0.05, 500, 0))
        sensor.callback(_lidar_measurement(0.10, 500, 1))
        for _ in range(4):  # the packets, paced over the revolution
            world.tick()
            bridge.step()
        packets = _drain(receiver)
        assert sum(len(p["x"]) for p in packets) == 1000
        dated = min(float(p["timestamp"]) for p in packets)
        # Azimuth 0 dated at the world's 0.025 s on the clock (which started
        # at its 0.05 s): each half's rays centred on when it was measured.
        start = _clock_of(bridge, 0.05)  # the world's first tick, on the clock
        assert dated == pytest.approx(start - 0.025, abs=0.005)
        assert dated < float(bridge.clock.now) - 0.15
    finally:
        bridge.close()
        receiver.close()


def _carla_arc(
    tick: int,
    arc: float,
    fov: float,
    time: float,
    n: int,
    elevations: Tuple[float, ...] = (0.0,),
) -> Any:
    """CARLA's ray-cast LiDAR's measurement of tick *tick* (from 0, the tick
    it was spawned on): it turns its horizontal angle ``h`` from 0, *arc*
    degrees a tick, and fires at yaw ``h - fov / 2``, so its first arc starts
    at azimuth -fov/2 (180 degrees for a whole turn); *n* rays a tick at each
    of *elevations*, degrees.  Each tick's points are ``10 + tick`` m away,
    to tell them apart."""
    h = (tick * arc + np.arange(n) * (arc / n)) % fov
    yaw = np.repeat(np.radians(h - 0.5 * fov), len(elevations))
    pitch = np.tile(np.radians(np.asarray(elevations, np.float64)), n)
    points = np.zeros((len(yaw), 4), np.float32)
    points[:, 0] = (10.0 + tick) * np.cos(yaw) * np.cos(pitch)
    points[:, 1] = (10.0 + tick) * np.sin(yaw) * np.cos(pitch)
    points[:, 2] = (10.0 + tick) * np.sin(pitch)
    points[:, 3] = 0.5
    return types.SimpleNamespace(timestamp=time, raw_data=points.tobytes())


#: Elevations, degrees, that hit every one of an AT128's four groups of
#: channels, whose frames start at azimuths about 27.6, 29.3, 30.6 and 32.4.
_AT128_ELEVATIONS = tuple(float(e) for e in np.arange(-12.5, 13.0, 0.5))


@pytest.mark.parametrize(
    ("codec", "fov", "elevations", "sent"),
    [
        ("lidar:vlp16", 360.0, (0.0,), [1, 2, 3, 4, 5, 6]),
        ("lidar:vlp16", 180.0, (0.0,), [1, 2, 3, 4, 5, 6]),
        # An AT128's codec dates a revolution from azimuth 27.6 to 32.4 (by the
        # channel) and keeps some 120 degrees from there: of CARLA's
        # [-60, 60), the odd ticks' [27.6, 60).
        ("lidar:Pandar-AT128", 120.0, _AT128_ELEVATIONS, [1, 3]),
        ("lidar:Pandar-AT128", 200.0, _AT128_ELEVATIONS, None),
        ("lidar:Pandar-AT128", 360.0, _AT128_ELEVATIONS, None),
    ],
)
@pytest.mark.usefixtures("attach_delay")
def test_simulated_clock_lidar_rays_are_dated_when_carla_measured_them(
    world: _World,
    codec: str,
    fov: float,
    elevations: Tuple[float, ...],
    sent: Optional[List[int]],
) -> None:
    # hilspy's rotating codecs read a scan's timestamp as the time of its ray
    # at azimuth 0 and date each ray azimuth / 360 of a period after it.
    # Dated by its first ray, a revolution starting where CARLA's LiDAR does,
    # at azimuth -fov/2, had its two halves dated half a period off and
    # swapped: the rays of the later tick before those of the earlier (#3989).
    url = _mem()
    receiver = hilspy.open(url, codec, frame="packet")
    bridge = _bridge(
        {
            "devices": {
                "lidar": {
                    "url": url,
                    "codec": codec,
                    "sensor": {
                        "blueprint": "sensor.lidar.ray_cast",
                        "attributes": {
                            "rotation_frequency": 10,
                            "channels": 16,
                            "horizontal_fov": fov,
                        },
                    },
                }
            }
        },
        world,
    )
    dt, ticks = 0.05, 7
    arc = fov * 10.0 * dt  # half a revolution a tick
    try:
        assert bridge.clock is not None
        world.tick()
        bridge.step()
        [sensor] = world.sensors
        assert sensor.callback is not None
        for tick in range(ticks):
            sensor.callback(
                _carla_arc(tick, arc, fov, dt * (tick + 1), 500, elevations)
            )
            world.tick()
            bridge.step()
        for _ in range(4):
            world.tick()
            bridge.step()
        start = _clock_of(bridge, 0.05)  # the world's first tick, on the clock
        packets = _drain(receiver)
        decoded: List[float] = []
        measured_ticks: List[int] = []
        for p in packets:
            x, y = np.asarray(p["x"], np.float64), np.asarray(p["y"], np.float64)
            z = np.asarray(p["z"], np.float64)
            decoded.extend(float(p["timestamp"]) + np.asarray(p["time"], np.float64))
            distance = np.sqrt(x * x + y * y + z * z)
            measured_ticks.extend(np.rint(distance - 10.0).astype(int))
        when = np.asarray(decoded)
        tick_of = np.asarray(measured_ticks)
        got = sorted(set(tick_of.tolist()))
        assert len(got) >= 2
        for tick in got:
            # Each ray within half a tick of when CARLA measured it ...
            true = start + dt * tick  # the world's dt * (tick + 1)
            error = when[tick_of == tick] - true
            assert np.all(np.abs(error) <= 0.5 * dt + 2e-3), (tick, error)
        for earlier, later in zip(got, got[1:]):
            # ... and dated in the order the ticks measured them.
            assert when[tick_of == earlier].max() <= when[tick_of == later].min() + 1e-3
        # The rays before the sweep first reached the codec's zero make no
        # whole revolution; the rest go out, whole revolutions of them.
        if sent is not None:
            assert got == sent
    finally:
        bridge.close()
        receiver.close()


def _varint(data: bytes, at: int) -> Tuple[int, int]:
    value, shift = 0, 0
    while True:
        byte = data[at]
        at += 1
        value |= (byte & 0x7F) << shift
        shift += 7
        if byte < 0x80:
            return value, at


def _varint_bytes(value: int) -> bytes:
    out = bytearray()
    while value >= 0x80:
        out.append(value & 0x7F | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def _field(number: int, payload: bytes) -> bytes:
    # A length-delimited protobuf field.
    return _varint_bytes(number << 3 | 2) + _varint_bytes(len(payload)) + payload


def _renamed_profiles(
    directory: Path,
    model: str,
    name: str,
    field: Optional[Tuple[float, float]] = None,
) -> Path:
    """A ``profiles`` file (a ProfileSet) holding hilspy's own *model*
    profile, the one it embeds, renamed *name* and without its aliases;
    with *field*, its horizontal field instead: the azimuths, degrees, it
    starts and ends at (Profile fields 13 and 14, ``azimuth_start`` and
    ``azimuth_end``, which hilspy's AT128 sets to 30 and 150)."""
    library = Path(hilspy.__file__).parent
    for built in sorted(library.glob("_hilspy*")):
        data = built.read_bytes()
        # A profile: 1 name, 2 vendor, ...
        at = data.find(b"\n" + bytes([len(model)]) + model.encode() + b"\x12")
        if at < 0:
            continue
        for back in (2, 3):  # the profile's own key and length
            if data[at - back] != 0x0A:
                continue
            size, start = _varint(data, at - back + 1)
            if start != at:
                continue
            profile, fields, offset = data[at : at + size], [], 0
            while offset < len(profile):
                key, offset = _varint(profile, offset)
                begin = offset
                if key & 7 == 0:
                    _, offset = _varint(profile, offset)
                elif key & 7 == 2:
                    length, offset = _varint(profile, offset)
                    offset += length
                elif key & 7 in (1, 5):
                    offset += 8 if key & 7 == 1 else 4
                else:
                    pytest.skip(
                        f"hilspy's {model} profile has a field this cannot read"
                    )
                fields.append((key, profile[begin:offset]))
            renamed = _field(1, name.encode())
            replaced = (1, 4) if field is None else (1, 4, 13, 14)
            for key, value in fields:
                if key >> 3 not in replaced:  # its name, its aliases, ...
                    renamed += _varint_bytes(key) + value
            if field is not None:
                for number, azimuth in zip((13, 14), field):
                    # A double: wire type 1.
                    renamed += _varint_bytes(number << 3 | 1)
                    renamed += struct.pack("<d", azimuth)
            path = directory / f"{name}.binpb"
            path.write_bytes(_field(1, renamed))
            return path
    pytest.skip(f"hilspy embeds no {model} profile to rename")


@pytest.mark.parametrize(
    ("codec", "rpm", "zero"),
    [
        ("lidar:vlp16", 600, 0.0),
        ("lidar:VLP-16", 1200, 0.0),
        ("lidar:vlp16", 6, 0.0),  # a revolution in 10 s: probed whole
        ("lidar:at128", 6, "at128"),
        ("lidar:Pandar-XT32", 600, 0.0),
        ("lidar:pandar_qt128", 600, 0.0),
        ("lidar:hdl64e", 300, 0.0),
        ("lidar:at128", 600, "at128"),
        ("lidar:Pandar-AT128", 1200, "at128"),
        ("lidar:pandarat128", 300, "at128"),
        ("lidar:nova", 600, None),
        ("lidar:cepton_nova", 600, None),
        ("LIDAR: Cepton-Nova", 600, None),
        ("lidar:ceptonnova", 600, None),
        ("lidar:Falcon-K1", 600, None),
        ("lidar:robin_w", 600, None),
        ("lidar:vista_x90", 600, None),
        ("lidar:hummingbird_d1", 1200, None),
    ],
)
def test_a_lidar_codec_is_dated_from_the_codec_s_zero(
    codec: str, rpm: float, zero: Any
) -> None:
    # hilspy reads a model's name in any case, with or without - and _, and
    # by aliases: the bridge reads what the codec does instead (#3989).  A
    # frame scanner (Seyond, Cepton) is dated along its scan pattern: None.
    from autoware_carla_scenario.hils.bridge import _codec_zero

    got = _codec_zero(hilspy, codec, {"rpm": rpm})
    if zero == "at128":
        # Before the earliest of its channels' zeros, about 27.6 degrees.
        assert got is not None and 26.5 < got < 27.55
    else:
        assert got == zero


@pytest.mark.parametrize(
    ("codec", "rpm"),
    [
        *(
            (codec, rpm)
            for codec in (
                "lidar:VLS-128",
                "lidar:vlp16",
                "lidar:at128",
                "lidar:pandar_qt128",
            )
            for rpm in (6.0, 3.0)
        ),
        ("lidar:xt16", 1.2),
        ("lidar:pandar_128e3x", 6.0),
    ],
)
def test_a_slow_lidar_codec_is_dated_as_at_its_usual_rate(
    codec: str, rpm: float, caplog: pytest.LogCaptureFixture
) -> None:
    # A revolution in 10 to 50 s fires up to 125000 packets: the probe reads
    # them back as they come, not all at once past its receiver's queue,
    # which would drop the oldest and leave a whole circle looking like a
    # part of one (#3999).
    from autoware_carla_scenario.hils.bridge import _codec_zero

    with caplog.at_level(logging.WARNING):
        usual = _codec_zero(hilspy, codec, {"rpm": 600.0})
        got = _codec_zero(hilspy, codec, {"rpm": rpm})
    assert not [r for r in caplog.records if "could not probe" in r.getMessage()]
    if codec == "lidar:at128":
        assert usual is not None and got is not None and 26.5 < got < 27.55
        assert abs(got - usual) < 0.5
    else:
        assert usual == got == 0.0


class _LossyHilspy:
    """hilspy, but for a probe's receiver that loses the packets that
    *lose* picks out of their indices."""

    def __init__(self, lose: Callable[[int], bool]) -> None:
        self.Clock = hilspy.Clock
        self._lose = lose

    def open(self, url: str, codec: str, **options: Any) -> Any:
        channel = hilspy.open(url, codec, **options)
        if options.get("frame") != "packet":
            return channel
        received = itertools.count()
        lose = self._lose

        class Lossy:
            def recv(self, timeout: Optional[float] = None) -> Any:
                while True:
                    packet = channel.recv(timeout)
                    if packet is None or not lose(next(received)):
                        return packet

            def close(self) -> None:
                channel.close()

        return Lossy()


@pytest.mark.parametrize(
    "lost",
    [
        # The oldest, as a receiver's queue that overflows drops them.
        pytest.param(lambda i: i < 250, id="oldest"),
        # Some of a later read, as when an overflow drops a step's oldest.
        pytest.param(lambda i: 200 <= i < 450, id="middle"),
    ],
)
def test_a_lidar_codec_probe_that_lost_packets_keeps_the_sweep_s_dating(
    lost: Callable[[int], bool],
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A probe that did not read back all the codec keeps is not classified
    # (a VLS-128's whole circle short of its first packets reads as a part
    # of one): it failed, and is said so once (#3999).
    from autoware_carla_scenario.hils import bridge as module
    from autoware_carla_scenario.hils.bridge import _codec_zero

    monkeypatch.setattr(module, "_ZEROS", {})
    whole = _LossyHilspy(lambda i: False)
    assert _codec_zero(whole, "lidar:VLS-128") == 0.0  # type: ignore[arg-type]
    lossy = _LossyHilspy(lost)
    with caplog.at_level(logging.WARNING):
        assert _codec_zero(lossy, "lidar:VLS-128") is None  # type: ignore[arg-type]
        assert _codec_zero(lossy, "lidar:VLS-128") is None  # type: ignore[arg-type]
    said = [r for r in caplog.records if "could not probe" in r.getMessage()]
    assert len(said) == 1 and "VLS-128" in said[0].getMessage()


def test_a_lidar_codec_is_dated_by_what_it_does_not_its_name(
    tmp_path: Path,
) -> None:
    # A profiles file can name a model anything: hilspy's Nova renamed is
    # still a frame scanner, and its AT128 renamed still starts at 27.6.
    from autoware_carla_scenario.hils.bridge import _codec_zero

    nova = _renamed_profiles(tmp_path, "nova", "cepton_front")
    at128 = _renamed_profiles(tmp_path, "pandar_at128", "hesai_roof")
    assert _codec_zero(hilspy, "lidar:cepton_front", {"profiles": str(nova)}) is None
    got = _codec_zero(hilspy, "lidar:hesai_roof", {"profiles": str(at128)})
    assert got is not None and 26.5 < got < 27.55


@pytest.mark.parametrize(
    ("zero", "fov", "start_angle"),
    [
        # A field from azimuth -40 (VLP-16's, cut to -40..40): zero -41.81.
        (318.19, 360.0, 138.19),
        (318.19, 120.0, 18.19),
        (318.19, 100.0, 8.19),  # mod 360, then mod 100: 68.19 (#4026)
        (-41.81, 100.0, 8.19),  # any turn of it
        (318.19, 80.0, 0.0),  # mod 360, then mod 80: 38.19 (#4026)
        # The AT128's, about 27.6.
        (27.6, 360.0, 207.6),
        (27.6, 120.0, 87.6),
        (27.6, 100.0, 77.6),
        (27.6, 80.0, 67.6),
        (27.6, 50.0, 0.0),
        # Every whole-turn model's.
        (0.0, 360.0, 180.0),
        (0.0, 120.0, 60.0),
        (0.0, 100.0, 50.0),
        (0.0, 80.0, 40.0),
        # Straight behind, -180 or +180 alike.
        (180.0, 360.0, 0.0),
        (-180.0, 360.0, 0.0),
        (180.0, 100.0, 0.0),
        (179.9, 359.0, 0.0),
        (180.1, 359.0, 0.0),
        # The field's edges: the sweep jumps from its right one to its left.
        (310.0, 100.0, 0.0),
        (49.9, 100.0, 99.9),
        (50.0, 100.0, 0.0),
    ],
)
def test_a_lidar_revolution_starts_where_the_sweep_crosses_the_codec_s_zero(
    zero: float, fov: float, start_angle: float
) -> None:
    # CARLA fires at horizontal angle h toward azimuth h - fov / 2: the zero
    # as a signed azimuth plus half the field, not mod 360 then mod fov; a
    # zero the field never looks at is crossed where the sweep jumps back.
    from autoware_carla_scenario.hils.bridge import _start_angle

    assert _start_angle(zero, fov) == pytest.approx(start_angle, abs=1e-9)


@pytest.mark.parametrize(("fov", "start_angle"), [(100.0, 8.19), (80.0, 0.0)])
def test_simulated_clock_lidar_revolutions_start_at_a_negative_codec_zero(
    world: _World, tmp_path: Path, fov: float, start_angle: float
) -> None:
    # A partial field from azimuth -40 to 40 (a profiles file's VLP-16)
    # starts its scans at azimuth -41.81, which _codec_zero gives as 318.19.
    # Taken mod 360 and then mod a field of view that does not divide 360,
    # it cut each revolution inside the codec's field, sending scans of two
    # sweeps with the later one's rays left of the earlier one's (#4026).
    from autoware_carla_scenario.hils.bridge import _codec_zero

    profiles = _renamed_profiles(tmp_path, "vlp16", "front80", (-40.0, 40.0))
    options = {"profiles": str(profiles), "rpm": 600}
    zero = _codec_zero(hilspy, "lidar:front80", options)
    assert zero is not None and zero == pytest.approx(318.19, abs=0.05)
    url = _mem()
    bridge = _bridge(
        {
            "devices": {
                "lidar": {
                    "url": url,
                    "codec": "lidar:front80",
                    "options": options,
                    "sensor": {
                        "blueprint": "sensor.lidar.ray_cast",
                        "attributes": {
                            "rotation_frequency": 10,
                            "channels": 16,
                            "horizontal_fov": fov,
                        },
                    },
                }
            }
        },
        world,
    )
    dt, ticks = 0.05, 12
    arc = fov * 10.0 * dt
    try:
        assert bridge.clock is not None
        world.tick()
        bridge.step()
        [sensor] = world.sensors
        [device] = bridge._sensors
        assert device._revolution.start_angle == pytest.approx(start_angle, abs=0.05)
        device.channel = sends = _Sends(device.channel)
        assert sensor.callback is not None
        for tick in range(ticks):
            sensor.callback(_carla_arc(tick, arc, fov, dt * (tick + 1), 200))
            world.tick()
            bridge.step()
        assert len(sends.scans) >= 3
        for scan in sends.scans:
            x = np.asarray(scan["x"], np.float64)
            y = -np.asarray(scan["y"], np.float64)  # back to CARLA's y right
            azimuth = np.degrees(np.arctan2(y, x))
            measured = np.rint(np.hypot(x, y) - 10.0)
            # The codec's field: one sweep of it, measured left to right.
            seen = (azimuth >= -40.0) & (azimuth < 40.0)
            order = np.argsort(azimuth[seen], kind="stable")
            assert np.all(np.diff(measured[seen][order]) >= 0), (
                azimuth[seen][order],
                measured[seen][order],
            )
    finally:
        bridge.close()


def _hilspy_dates_at_start(
    codec: str, rpm: float, degrees: float, elevation: float = 0.0
) -> bool:
    """Whether hilspy dates one ray at CARLA's azimuth *degrees* at the
    revolution's start rather than its end."""
    from autoware_carla_scenario.hils.bridge import _probe_rays

    period = 60.0 / rpm
    _, dated = _probe_rays(
        hilspy,
        codec,
        {"rpm": rpm},
        period,
        (np.array([degrees]), np.array([elevation])),
    )
    assert len(dated) == 1
    return bool(dated[0] < 0.5 * period)


@pytest.mark.parametrize(
    ("codec", "rpm"),
    [
        *(("lidar:vlp16", rpm) for rpm in (300.0, 600.0, 720.0, 1080.0, 1200.0)),
        *(("lidar:xt16", rpm) for rpm in (450.0, 600.0, 1080.0)),
        ("lidar:HDL-32E", 600.0),
        ("lidar:vlp16_hires", 600.0),
    ],
)
def test_a_lidar_codec_s_seam_is_where_hilspy_starts_a_revolution(
    codec: str, rpm: float
) -> None:
    # A ray a hair inside the seam hilspy fires at the revolution's start
    # and ray_times dates 0; one a hair beyond, both at its end (#4024).
    from autoware_carla_scenario.hils.bridge import _codec_seam
    from autoware_carla_scenario.hils.measurements import ray_times

    period = 60.0 / rpm
    seam = _codec_seam(hilspy, codec, {"rpm": rpm})
    assert 0.0 < seam < 3.0
    for elevation in (-10.0, 0.0, 10.0):
        for degrees in (-seam + 1e-4, -seam - 1e-4, -1e-9, -2.0 * seam - 0.1):
            start = _hilspy_dates_at_start(codec, rpm, degrees, elevation)
            assert start == (degrees > -seam)
            t = math.radians(degrees)
            point = np.array(
                [[10.0 * math.cos(t), 10.0 * math.sin(t), 0.0]], np.float32
            )
            [ray] = ray_times(point, period, seam)
            if start:
                assert ray == 0.0
            else:
                assert 0.98 * period < ray < period
    # Bisected at elevation 0 to a trillionth of a degree: the seam is a ray
    # hilspy dates at the end, and one barely nearer it dates at the start.
    assert not _hilspy_dates_at_start(codec, rpm, -seam)
    assert _hilspy_dates_at_start(codec, rpm, -seam + 2e-12)


@pytest.mark.parametrize(
    "codec",
    [
        # Channels that fire forward at azimuths of their own: a ray straight
        # ahead dated at the end, a seam that differs by elevation, none in
        # reach.
        "lidar:VLS-128",
        "lidar:hdl64",
        "lidar:pandar_qt128",
        # A partial field, a frame scanner, a codec that does not exist.
        "lidar:at128",
        "lidar:nova",
        "lidar:no_such_model_4024",
    ],
)
def test_a_lidar_codec_without_one_seam_has_none(codec: str) -> None:
    from autoware_carla_scenario.hils.bridge import _codec_seam

    assert _codec_seam(hilspy, codec, {"rpm": 600.0}) == 0.0


@pytest.mark.parametrize(
    ("codec", "elevation"),
    [
        ("lidar:VLS-128", 0.0),
        ("lidar:vlp32c", -24.0),
        ("lidar:hdl64", -10.0),
        ("lidar:pandar_qt128", 10.0),
    ],
)
@pytest.mark.parametrize("y", [-1e-45, -1e-15])
def test_a_ray_a_hair_left_of_forward_without_a_seam_is_dated_last(
    codec: str, elevation: float, y: float
) -> None:
    # Channels that fire forward at azimuths of their own: no seam, and
    # hilspy dates such a ray near the end, as ray_times does -- not at the
    # start, a whole period off (#4024).
    from autoware_carla_scenario.hils.bridge import _codec_seam, _probe_rays
    from autoware_carla_scenario.hils.measurements import ray_times

    period = 0.1
    assert _codec_seam(hilspy, codec, {"rpm": 600.0}) == 0.0
    e = math.radians(elevation)
    _, dated = _probe_rays(
        hilspy,
        codec,
        {"rpm": 600.0},
        period,
        (np.array([math.degrees(y / (10.0 * math.cos(e)))]), np.array([elevation])),
    )
    point = np.array([[10.0 * math.cos(e), y, 10.0 * math.sin(e)]], np.float32)
    [ray] = ray_times(point, period, 0.0)
    assert len(dated) == 1 and dated[0] > 0.5 * period
    assert abs(ray - dated[0]) < 0.005


@pytest.mark.parametrize(
    ("codec", "rpm"),
    [
        ("lidar:pandar40p", 600.0),
        ("lidar:pandar40p", 1200.0),
        ("lidar:pandar64", 600.0),
        ("lidar:pandar64", 1200.0),
    ],
)
def test_a_lidar_codec_with_offset_channels_in_a_band_has_no_seam(
    codec: str, rpm: float
) -> None:
    # Its channels at -5.6 to +1.95 degrees fire forward at azimuths of their
    # own: hilspy dates a ray at -0.5 degrees, -5.5 up, at the end, while
    # those at +-10 degrees start a revolution at -1.142 (#4024).
    from autoware_carla_scenario.hils.bridge import _codec_seam, _probe_rays
    from autoware_carla_scenario.hils.measurements import ray_times

    period = 60.0 / rpm
    seam = _codec_seam(hilspy, codec, {"rpm": rpm})
    assert seam == 0.0
    _, dated = _probe_rays(
        hilspy,
        codec,
        {"rpm": rpm},
        period,
        (np.array([-0.5]), np.array([-5.5])),
    )
    a, e = math.radians(-0.5), math.radians(-5.5)
    point = np.array(
        [
            [
                10 * math.cos(a) * math.cos(e),
                10 * math.sin(a) * math.cos(e),
                10 * math.sin(e),
            ]
        ],
        np.float32,
    )
    [ray] = ray_times(point, period, seam)
    assert len(dated) == 1 and dated[0] > 0.5 * period
    assert abs(ray - dated[0]) < 0.005


@pytest.mark.parametrize(
    ("codec", "rpm", "step"),
    [("lidar:vlp16", 600.0, 0.05), ("lidar:HDL-32E", 600.0, 0.1)],
)
def test_a_lidar_codec_s_seam_holds_at_every_elevation(
    codec: str, rpm: float, step: float
) -> None:
    # Ray by ray over a dense grid of elevations: hilspy and ray_times date
    # a ray a hair either side of the seam alike.
    from autoware_carla_scenario.hils.bridge import _codec_seam
    from autoware_carla_scenario.hils.measurements import ray_times

    period = 60.0 / rpm
    seam = _codec_seam(hilspy, codec, {"rpm": rpm})
    assert seam > 0.0
    for elevation in np.arange(-31.0, 16.0, step):
        for degrees in (-seam + 1e-4, -seam - 1e-4):
            start = _hilspy_dates_at_start(codec, rpm, degrees, float(elevation))
            a, e = math.radians(degrees), math.radians(float(elevation))
            point = np.array(
                [
                    [
                        10 * math.cos(a) * math.cos(e),
                        10 * math.sin(a) * math.cos(e),
                        10 * math.sin(e),
                    ]
                ],
                np.float32,
            )
            [ray] = ray_times(point, period, seam)
            assert start == (ray < 0.5 * period), (elevation, degrees)


def _seamed_probe(
    boundary: Callable[[float], float],
    lost: Callable[[float, float], bool] = lambda degrees, elevation: False,
) -> Callable[..., Any]:
    """A ``_probe_rays`` for a codec that dates a ray at the end beyond
    ``-boundary(elevation)`` degrees, at the start nearer, and drops the
    rays *lost* picks."""

    def probe(
        hilspy: Any,
        codec: str,
        options: Any,
        period: float,
        fan: Tuple[np.ndarray, np.ndarray],
        duration: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        degrees, elevation = fan
        at_end = degrees <= -np.array([boundary(e) for e in elevation])
        dated = np.where(at_end, 0.99 * period, 0.001)
        # What came back by then.
        back = dated <= (math.inf if duration is None else duration)
        back &= ~np.array([lost(d, e) for d, e in zip(degrees, elevation)], bool)
        return degrees[back] % 360.0, dated[back]

    return probe


@pytest.mark.parametrize("at", [-35.0, -5.5, 0.05, 10.0, 35.0])
def test_a_lidar_codec_s_seam_must_hold_at_every_elevation(
    at: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A Pandar40P's channels in its dense band fire forward at azimuths of
    # their own: a seam that holds elsewhere does not there (#4024).
    from autoware_carla_scenario.hils import bridge as module

    assert at in module._SEAM_ELEVATIONS_DEG
    monkeypatch.setattr(module, "_codec_zero", lambda *args: 0.0)
    monkeypatch.setattr(module, "_SEAMS", {})
    monkeypatch.setattr(module, "_probe_rays", _seamed_probe(lambda e: 0.25))
    assert module._codec_seam(hilspy, "lidar:even") == pytest.approx(0.25, abs=1e-12)
    # Off by a little more than the check at one elevation, or less.
    for off, seam in ((2e-4, 0.0), (-2e-4, 0.0), (-0.3, 0.0), (5e-5, 0.25)):

        def boundary(e: float, off: float = off) -> float:
            return 0.25 + (off if e == at else 0.0)

        monkeypatch.setattr(module, "_SEAMS", {})
        monkeypatch.setattr(module, "_probe_rays", _seamed_probe(boundary))
        assert module._codec_seam(hilspy, "lidar:uneven") == pytest.approx(
            seam, abs=1e-12
        )
    # A ray of a fan that does not come back proves nothing of its channel.
    monkeypatch.setattr(module, "_SEAMS", {})
    monkeypatch.setattr(
        module,
        "_probe_rays",
        _seamed_probe(lambda e: 0.25, lambda d, e: e == at and d < -0.25),
    )
    assert module._codec_seam(hilspy, "lidar:lossy") == 0.0


@pytest.mark.parametrize(
    ("options", "probed"),
    [
        ({"rpm": 3.0}, False),
        ({"rpm": 60.0}, False),
        ({"rpm": 239.0}, False),
        ({"frame_rate": 2.0}, False),
        ({"rpm": 240.0}, True),
        ({"rpm": 300.0}, True),
        ({"rpm": 1200.0}, True),
        ({}, True),  # 600 rpm, a codec's default
        ({"frame_rate": 10.0}, True),
    ],
)
def test_a_slow_lidar_codec_s_seam_is_not_probed(
    options: Dict[str, float], probed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # hilspy holds on to each probe's revolution, the more the slower it
    # turns (GBs at 3 rpm): a codec slower than 240 rpm keeps no seam.
    from autoware_carla_scenario.hils import bridge as module

    probes: List[float] = []
    real = module._probe_rays

    def counting(*args: Any) -> Any:
        probes.append(args[3])
        return real(*args)

    monkeypatch.setattr(module, "_SEAMS", {})
    monkeypatch.setattr(module, "_ZEROS", {})
    monkeypatch.setattr(module, "_probe_rays", counting)
    seam = module._codec_seam(hilspy, "lidar:vlp16", options)
    assert bool(probes) == probed
    assert (seam > 0.0) == probed


def test_a_lidar_codec_s_seam_is_checked_at_every_channel_s_elevation() -> None:
    # A QT128's channels reach +-51.85 degrees; the fan steps finer than
    # any two channels a codec keeps apart.
    from autoware_carla_scenario.hils.bridge import _SEAM_ELEVATIONS_DEG

    assert min(_SEAM_ELEVATIONS_DEG) <= -52.0 and max(_SEAM_ELEVATIONS_DEG) >= 52.0
    assert max(np.diff(_SEAM_ELEVATIONS_DEG)) <= 0.05 + 1e-9


def test_a_lidar_codec_s_seam_that_cannot_be_probed_is_said_once(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autoware_carla_scenario.hils import bridge as module

    def fails(*args: Any) -> Any:
        raise ValueError("no rays came back")

    monkeypatch.setattr(module, "_codec_zero", lambda *args: 0.0)
    monkeypatch.setattr(module, "_SEAMS", {})
    monkeypatch.setattr(module, "_probe_rays", fails)
    with caplog.at_level(logging.WARNING):
        assert module._codec_seam(hilspy, "lidar:failing_4024") == 0.0
        assert module._codec_seam(hilspy, "lidar:failing_4024") == 0.0
    said = [r for r in caplog.records if "starts a revolution" in r.getMessage()]
    assert len(said) == 1 and "failing_4024" in said[0].getMessage()


def test_a_wall_clock_lidar_spins_by_its_codec_s_seam(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autoware_carla_scenario.hils import bridge as module

    seams: List[float] = []
    real = module.ray_times

    def spy(points: Any, period: float, seam: float = 0.0) -> Any:
        seams.append(seam)
        return real(points, period, seam)

    monkeypatch.setattr(module, "ray_times", spy)
    url = _mem()
    bridge = _bridge(
        {
            "clock": "wall",
            "devices": {
                "lidar": {
                    "url": url,
                    "codec": "lidar:vlp16",
                    "sensor": {
                        "blueprint": "sensor.lidar.ray_cast",
                        "attributes": {"rotation_frequency": 10, "channels": 16},
                    },
                }
            },
        },
        world,
    )
    try:
        world.tick()
        bridge.step()
        [device] = bridge._sensors
        assert device._seam == module._codec_seam(hilspy, "lidar:vlp16") > 0.0
        # A revolution of one arc, spun as the device's thread would.
        device._arcs = {0: (time.time(), (0.0,) * 6)}
        revolution = np.array([[10.0, -1e-6, 0.0, 0.5, 0.0]])
        [[x, y, _, _]], _ = device._spin(revolution)
        assert seams == [device._seam]
        assert (x, y) == pytest.approx((10.0, -1e-6))
    finally:
        bridge.close()


def test_a_lidar_codec_that_cannot_be_probed_keeps_the_sweep_s_dating(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Dated by when its sweep started, and said so once.
    from autoware_carla_scenario.hils import bridge as module
    from autoware_carla_scenario.hils.bridge import _codec_zero

    # Whatever probed it before in this process.
    monkeypatch.setattr(module, "_ZEROS", {})

    with caplog.at_level(logging.WARNING):
        assert _codec_zero(hilspy, "lidar:no_such_model_3989") is None
        assert _codec_zero(hilspy, "lidar:no_such_model_3989") is None
    said = [r for r in caplog.records if "could not probe" in r.getMessage()]
    assert len(said) == 1 and "no_such_model_3989" in said[0].getMessage()


@pytest.mark.parametrize("codec", ["lidar:nova", "lidar:Cepton-Nova", "renamed"])
@pytest.mark.usefixtures("attach_delay")
def test_simulated_clock_frame_scanner_frames_start_where_the_sweep_did(
    world: _World, codec: str, tmp_path: Path
) -> None:
    # A Seyond or Cepton frame is dated along its scan pattern from its
    # start: it starts where CARLA's sweep did, and is dated when it did.
    # Cut at azimuth 0 as a rotating sensor's, its halves swapped in time.
    # Whatever the model is called: a profiles file names it anything.
    options: Dict[str, Any] = {}
    if codec == "renamed":
        codec = "lidar:cepton_front"
        options["profiles"] = str(_renamed_profiles(tmp_path, "nova", "cepton_front"))
    url = _mem()
    receiver = hilspy.open(url, codec, frame="packet", **options)
    bridge = _bridge(
        {
            "devices": {
                "lidar": {
                    "url": url,
                    "codec": codec,
                    "options": options,
                    "sensor": {
                        "blueprint": "sensor.lidar.ray_cast",
                        "attributes": {
                            "rotation_frequency": 10,
                            "channels": 16,
                            "horizontal_fov": 60,
                        },
                    },
                }
            }
        },
        world,
    )
    dt, fov = 0.05, 60.0
    try:
        assert bridge.clock is not None
        world.tick()
        bridge.step()
        [sensor] = world.sensors
        assert sensor.callback is not None
        for tick in range(2):
            sensor.callback(
                _carla_arc(tick, fov * 10.0 * dt, fov, dt * (tick + 1), 200)
            )
            world.tick()
            bridge.step()
        for _ in range(4):
            world.tick()
            bridge.step()
        packets = _drain(receiver)
        ticks = set()
        for p in packets:
            x, y = np.asarray(p["x"], np.float64), np.asarray(p["y"], np.float64)
            ticks.update(np.rint(np.hypot(x, y) - 10.0).astype(int).tolist())
        start = _clock_of(bridge, 0.05)  # the world's first tick, on the clock
        assert ticks == {0, 1}  # the frame CARLA swept from its start
        dated = min(float(p["timestamp"]) for p in packets)
        # The world's 0.0 s, when the sweep started, on the clock.
        assert dated == pytest.approx(start - 0.05, abs=1e-6)
    finally:
        bridge.close()
        receiver.close()


class _Sends:
    """Keeps what the device sends, and sends it on."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.scans: List[dict[str, Any]] = []

    def send(self, *args: Any) -> None:
        if args and args[0] == "scan":
            self.scans.append(dict(args[1]))
        self.inner.send(*args)


@pytest.mark.parametrize(
    ("rotation_frequency", "miss"),
    [(13.0, 0.0), (15.0, 0.0), (10.0, 0.45), (7.0, 0.2)],
)
@pytest.mark.usefixtures("attach_delay")
def test_simulated_clock_lidar_revolutions_never_step_back(
    world: _World, rotation_frequency: float, miss: float
) -> None:
    # Dated by the mean of their rays' measuring times, revolutions jittered
    # by the ticks' and the hits' share of each: the next revolution's first
    # ray was dated before the last one's last, by milliseconds (#3989).
    url = _mem()
    bridge = _bridge(
        {
            "devices": {
                "lidar": {
                    "url": url,
                    "codec": "lidar:vlp16",
                    "sensor": {
                        "blueprint": "sensor.lidar.ray_cast",
                        "attributes": {
                            "rotation_frequency": rotation_frequency,
                            "channels": 16,
                        },
                    },
                }
            }
        },
        world,
    )
    dt, fov, ticks = 0.05, 360.0, 40
    arc = fov * rotation_frequency * dt
    period = 1.0 / rotation_frequency
    rng = np.random.default_rng(3989)
    try:
        assert bridge.clock is not None
        world.tick()
        bridge.step()
        [sensor] = world.sensors
        [device] = bridge._sensors
        device.channel = sends = _Sends(device.channel)
        assert sensor.callback is not None
        for tick in range(ticks):
            h = (tick * arc + np.arange(400) * (arc / 400)) % fov
            h = h[rng.random(len(h)) >= miss]
            yaw = np.radians(h - 0.5 * fov)
            points = np.zeros((len(h), 4), np.float32)
            points[:, 0] = (10.0 + 0.1 * tick) * np.cos(yaw)
            points[:, 1] = (10.0 + 0.1 * tick) * np.sin(yaw)
            sensor.callback(
                types.SimpleNamespace(
                    timestamp=dt * (tick + 1), raw_data=points.tobytes()
                )
            )
            world.tick()
            bridge.step()
        start = _clock_of(bridge, 0.05)  # the world's first tick, on the clock
        assert len(sends.scans) >= 10
        last = -math.inf
        for scan in sends.scans:
            x = np.asarray(scan["x"], np.float64)
            y = -np.asarray(scan["y"], np.float64)  # back to CARLA's y right
            # As the codec dates them: azimuth / 360 of a period after.
            when = (
                float(scan["timestamp"])
                + np.mod(np.degrees(np.arctan2(y, x)), 360.0) / 360.0 * period
            )
            measured = np.rint((np.hypot(x, y) - 10.0) / 0.1)
            assert when.min() >= last - 1e-6, (when.min(), last)
            last = float(when.max())
            error = when - (start + dt * measured)
            assert np.all(np.abs(error) <= 0.5 * dt + 1e-6), error
    finally:
        bridge.close()


@pytest.mark.usefixtures("attach_delay")
def test_simulated_clock_lidar_sends_nothing_of_an_empty_revolution(
    world: _World,
) -> None:
    # A revolution without a point is not sent, on the simulated clock as on
    # the wall clock: its empty scan went out as a revolution of empty
    # packets (#2855).  The next revolution with points is sent whole.
    url = _mem()
    receiver = hilspy.open(url, "lidar:vlp16", frame="packet")
    bridge = _bridge(
        {
            "devices": {
                "lidar": {
                    "url": url,
                    "codec": "lidar:vlp16",
                    "sensor": {
                        "blueprint": "sensor.lidar.ray_cast",
                        "attributes": {"rotation_frequency": 10, "channels": 16},
                    },
                }
            }
        },
        world,
    )
    try:
        assert bridge.clock is not None
        world.tick()
        bridge.step()
        [sensor] = world.sensors
        assert sensor.callback is not None
        empty = np.zeros((0, 4), np.float32).tobytes()
        for t in (0.05, 0.10, 0.15, 0.20):
            sensor.callback(types.SimpleNamespace(timestamp=t, raw_data=empty))
            world.tick()
            bridge.step()
        for _ in range(4):
            world.tick()
            bridge.step()
        assert _drain(receiver) == []
        sensor.callback(_lidar_measurement(0.25, 500, 0))
        sensor.callback(_lidar_measurement(0.30, 500, 1))
        for _ in range(4):
            world.tick()
            bridge.step()
        packets = _drain(receiver)
        assert packets
        assert all(len(p["x"]) for p in packets)
        assert sum(len(p["x"]) for p in packets) == 1000
        # Dated by its own measurements (azimuth 0 at the world's 0.225 s,
        # centred on them), not by the empty one's.
        dated = min(float(p["timestamp"]) for p in packets)
        start = _clock_of(bridge, 0.05)  # the world's first tick, on the clock
        assert dated == pytest.approx(start + 0.175, abs=1e-3)
    finally:
        bridge.close()
        receiver.close()


def test_a_sensor_that_fails_to_attach_fails_the_scenarios_start(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Its ECU would run the scenario without its data (a renderer that does
    # not answer, a sensor type it cannot draw): the run is told instead.
    from autoware_carla_scenario.hils.bridge import HilsStepError

    spawn = world.spawn_actor

    def spawn_broken(blueprint: _Blueprint, transform: Any, attach_to: Any) -> Any:
        sensor = spawn(blueprint, transform, attach_to)
        _failing_listen(sensor)
        return sensor

    monkeypatch.setattr(world, "spawn_actor", spawn_broken)
    bridge = _bridge(_lidar({"rotation_frequency": 10, "channels": 16}), world)
    [device] = bridge._sensors
    try:
        with pytest.raises(HilsStepError, match="failed to attach.*listen failed"):
            bridge._begin(world.actors[0], "")
        # The scenario still runs, and ends as any other.
        assert bridge.active and not device.attached
        [sensor] = world.sensors
        assert not sensor.is_alive
    finally:
        bridge.close()


def test_the_simulated_clock_follows_the_wall_clock_while_sensors_attach(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    # carla_canvas connects to its renderer and loads the world in the first
    # listen(), which can take seconds: the periodic messages keep flowing.
    spawn = world.spawn_actor

    def spawn_slow(blueprint: _Blueprint, transform: Any, attach_to: Any) -> Any:
        sensor = spawn(blueprint, transform, attach_to)
        listen = sensor.listen

        def slow_listen(callback: Callable[[Any], None]) -> None:
            time.sleep(0.3)
            listen(callback)

        sensor.listen = slow_listen  # type: ignore[method-assign]
        return sensor

    monkeypatch.setattr(world, "spawn_actor", spawn_slow)
    gps = _mem()
    receiver = hilspy.open(gps, "nmea")
    document = _lidar({"rotation_frequency": 10, "channels": 16})
    document["devices"]["gps"] = {
        "url": gps,
        "codec": "nmea",
        "messages": [{"name": "GGA", "period": 0.05, "fields": {"fix_type": "Rtk"}}],
    }
    bridge = _bridge(document, world)
    try:
        assert bridge.clock is not None
        before = float(bridge.clock.now)
        bridge._begin(world.actors[0], "")
        assert bridge._sensors[0].attached
        assert float(bridge.clock.now) - before >= 0.25
        # GGA every 0.05 s of it, sent while the sensor attached.
        assert len(_drain(receiver)) >= 5
        # The next tick does not add the world's time on top.
        assert bridge._last_time is None
    finally:
        bridge.close()
        receiver.close()


class _RealTimeWorld(_World):
    """A world a runner ticks in real time from a thread of its own, as CARLA
    does: each tick's simulated time is the wall time since the first one,
    and :meth:`wait_for_tick` gives the newest tick, not a queue of old ones."""

    _PERIOD_S = 0.05

    def __init__(self) -> None:
        super().__init__()
        self._start = time.monotonic()
        self._elapsed = 0.0
        self._done = threading.Event()
        self._ticker = threading.Thread(target=self._run, daemon=True)

    def get_snapshot(self) -> _Snapshot:
        snapshot = super().get_snapshot()
        snapshot.timestamp.elapsed_seconds = self._elapsed
        return snapshot

    def tick(self) -> None:
        with self._lock:
            self._elapsed = time.monotonic() - self._start
        super().tick()

    def wait_for_tick(self, timeout: float) -> _Snapshot:
        snapshot = super().wait_for_tick(timeout)
        with self._lock:
            if self.pending:
                snapshot = self.pending[-1]
                self.pending.clear()
        return snapshot

    def _run(self) -> None:
        while not self._done.wait(self._PERIOD_S):
            self.tick()

    def __enter__(self) -> "_RealTimeWorld":
        self._ticker.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._done.set()
        self._ticker.join()


@pytest.mark.parametrize(
    "lifecycle",
    [
        pytest.param({"scenario_start": [{"sleep": 0.5}]}, id="start-steps"),
        pytest.param(
            {"scenario_start": [{"sleep": 0.5}], "warmup": [{"sleep": 0.5}]},
            id="start-and-warmup-steps",
        ),
        pytest.param({"warmup": [{"sleep": 0.5}]}, id="warmup-steps"),
        pytest.param({"scenario_end": [{"sleep": 0.5}]}, id="end-steps"),
    ],
)
def test_the_simulated_clock_counts_lifecycle_steps_once(
    lifecycle: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scenario that starts or ends inside a tick (an ego appearing, or
    going) runs its steps there, while the clock follows the wall clock; the
    tick that started it must not tie the clock to its world time
    afterwards, or the next one adds the steps' time again."""
    from autoware_carla_scenario.hils import bridge as bridge_module

    monkeypatch.setattr(bridge_module, "_EGO_SCAN_INTERVAL_S", 0.0)
    ending = "scenario_end" in lifecycle
    world = _RealTimeWorld()
    if ending:
        world.actors.append(_Ego(7))
    document = {
        "runner": {"listen": None},
        "devices": {"dev": {"url": _mem(), "codec": "raw"}},
        "lifecycle": lifecycle,
    }
    bridge = bridge_module.HilsBridge(
        parse_config(document), carla_module=_carla(world)
    )
    bridge.startup()
    bridge.connect()
    try:
        with world:
            for _ in range(3):
                assert bridge.step(0.5)
            assert bridge.active == ending
            assert bridge.clock is not None and bridge._last_time is not None
            clock0, world0 = float(bridge.clock.now), bridge._last_time
            if ending:
                world.actors[0].is_alive = False
            else:
                world.actors.append(_Ego(7))
            for _ in range(10):
                assert bridge.step(0.5)
            assert bridge.active != ending
            assert bridge._last_time is not None
            advanced = float(bridge.clock.now) - clock0
            simulated = bridge._last_time - world0
        # The steps ran: the run is longer than its ticks.
        assert simulated > 0.9
        # Within a tick (the one after the steps ties the clock to the world's
        # time again), and some slack for a busy machine's scheduling; counted
        # twice, the steps' 0.5 s would show.
        assert abs(advanced - simulated) <= _RealTimeWorld._PERIOD_S + 0.05
    finally:
        bridge.close()


def test_a_warmup_leaves_its_newest_state_with_the_devices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The tick whose ego starts a scenario serves the warmup's ticks inside
    it (:meth:`_pump`): afterwards, it must not hand the devices its own,
    older state, which hilspy's threads would send until the next tick, its
    time going backwards (#4474)."""
    from autoware_carla_scenario.hils import bridge as bridge_module

    monkeypatch.setattr(bridge_module, "_EGO_SCAN_INTERVAL_S", 0.0)
    url = _mem()
    receiver = hilspy.open(url, "nmea")
    world = _RealTimeWorld()
    world.actors.append(_Ego(7))
    document = {
        "clock": "wall",
        "runner": {"listen": None},
        "devices": {
            "gps": {
                "url": url,
                "codec": "nmea",
                "messages": [
                    {
                        "name": "GGA",
                        "period": 0.05,
                        "fields": {
                            "latitude": "$latitude",
                            "longitude": "$longitude",
                            "fix_type": "Rtk",
                        },
                    }
                ],
            }
        },
        "lifecycle": {"warmup": [{"sleep": 0.5}]},
    }
    bridge = bridge_module.HilsBridge(
        parse_config(document), carla_module=_carla(world)
    )
    bridge.connect()
    bridge.open_devices()
    try:
        with world:
            assert bridge.step(1.0)
            assert bridge.active
            newest = bridge._signals["frame"]
            # The warmup served ten ticks or so after the one that started it.
            assert newest >= 5
            time.sleep(0.35)
            sent = _drain(receiver)
        assert sent
        # _World puts the ego at x = 0.5 m a frame: the newest tick's, not
        # the first tick's 0.5 m (a latitude of 35 + 0.5e-5).
        assert sent[-1]["latitude"] == pytest.approx(
            35.0 + 0.5 * newest * 1e-5, abs=1e-7
        )
    finally:
        bridge.close()
        receiver.close()


@pytest.mark.parametrize("first_arc", [0, 2**24 + 2])
def test_wall_clock_lidar_arc_ids_stay_exact_and_start_over_on_attach(
    world: _World, first_arc: int
) -> None:
    # Ids past 2**24 (some ten days of arcs) rounded in a float32 column: the
    # revolution was dropped, or its points took another arc's time (#2662).
    url = _mem()
    receiver = hilspy.open(url, "lidar:vlp16", frame="packet")
    bridge = _bridge(
        {
            "clock": "wall",
            "devices": {
                "lidar": {
                    "url": url,
                    "codec": "lidar:vlp16",
                    "sensor": {
                        "blueprint": "sensor.lidar.ray_cast",
                        "transform": {"z": 2.0},
                        "attributes": {"rotation_frequency": 10, "channels": 16},
                    },
                }
            },
        },
        world,
    )
    try:
        world.tick()
        bridge.step()
        [device] = bridge._sensors
        device._next_arc = first_arc
        [sensor] = world.sensors
        assert sensor.callback is not None
        packets: List[Any] = []
        for revolution in range(2):
            for half in range(2):
                sensor.callback(
                    _lidar_measurement(0.05 * (2 * revolution + half + 1), 500, half)
                )
                world.tick()
                bridge.step()
            deadline = time.time() + 2.0
            while (
                sum(len(p["x"]) for p in packets) < 1000 * (revolution + 1)
                and time.time() < deadline
            ):
                packets.extend(_drain(receiver))
        assert sum(len(p["x"]) for p in packets) == 2000
        assert device._failures._count == 0
        # The last arc of a revolution stays for the next; arcs before go.
        assert list(device._arcs) == [first_arc + 3]
        # A sensor attached again starts its arcs over.
        ego = bridge.ego
        bridge._finish()
        bridge._begin(ego, "")
        assert bridge.active and device.attached
        assert device._arcs == {} and device._next_arc == 0
    finally:
        bridge.close()
        receiver.close()


class _BrokenListen(Exception):
    pass


def _nan_frequency(sensor: _Sensor) -> None:
    # What CARLA reports, which the configuration did not see.
    sensor.attributes["rotation_frequency"] = "nan"


def _failing_listen(sensor: _Sensor) -> None:
    def listen(callback: Callable[[Any], None]) -> None:
        raise _BrokenListen("listen failed")

    sensor.listen = listen  # type: ignore[method-assign]


@pytest.mark.parametrize(
    ("breaks", "error"),
    [(_nan_frequency, ValueError), (_failing_listen, _BrokenListen)],
)
def test_a_sensor_that_fails_to_attach_is_destroyed(
    world: _World,
    monkeypatch: pytest.MonkeyPatch,
    breaks: Callable[[_Sensor], None],
    error: type[BaseException],
) -> None:
    # Spawned but never the device's, it would stay on the ego (#1478).
    from autoware_carla_scenario.hils.bridge import HilsBridge

    spawn = world.spawn_actor

    def spawn_broken(blueprint: _Blueprint, transform: Any, attach_to: Any) -> Any:
        sensor = spawn(blueprint, transform, attach_to)
        breaks(sensor)
        return sensor

    monkeypatch.setattr(world, "spawn_actor", spawn_broken)
    bridge = HilsBridge(
        parse_config(
            _lidar({"rotation_frequency": 10, "channels": 16}),
        ),
        carla_module=_carla(world),
    )
    bridge.connect()
    bridge.open_devices()
    [device] = bridge._sensors
    try:
        with pytest.raises(error):
            device.attach(_carla(world), world, world.actors[0], 0.05)
        assert not device.attached
        [sensor] = world.sensors
        assert not sensor.is_alive and sensor.callback is None
    finally:
        bridge.close()


@pytest.mark.parametrize(
    ("attributes", "dt", "message"),
    [
        # Accepted at the runner's 0.05 s tick, not at the world's (#2809).
        ({"rotation_frequency": 15}, 0.1, r"rotation_frequency: 15 .* at most 10"),
        # CARLA's default 10 Hz.
        ({"channels": 16}, 0.2, r"rotation_frequency: 10 .* at most 5"),
        (
            {"channels": 64, "points_per_second": 1000},
            0.01,
            r"points_per_second: 1000 over 64 channels .* at least 3200",
        ),
    ],
)
def test_a_lidar_unusable_at_the_world_tick_is_not_attached(
    world: _World, attributes: dict[str, Any], dt: float, message: str
) -> None:
    from autoware_carla_scenario.hils.bridge import HilsBridge

    bridge = HilsBridge(parse_config(_lidar(attributes)), carla_module=_carla(world))
    bridge.connect()
    bridge.open_devices()
    [device] = bridge._sensors
    try:
        with pytest.raises(
            HilsConfigError, match=r"devices\.d\.sensor\.attributes\." + message
        ):
            device.attach(_carla(world), world, world.actors[0], dt)
        assert not device.attached
        assert world.sensors == []
        # At the runner's tick it attaches.
        device.attach(_carla(world), world, world.actors[0], 0.05)
        assert device.attached
    finally:
        bridge.close()


def _fov_measurement(time: float, angles: np.ndarray, fov: float) -> Any:
    """Points measured at the horizontal *angles* (degrees, unbounded) of a
    LiDAR whose rays cover azimuths [-fov/2, fov/2), as CARLA lays them."""
    yaw = np.radians(np.fmod(angles, fov) - 0.5 * fov)
    points = np.zeros((len(angles), 4), np.float32)
    points[:, 0] = 10.0 * np.cos(yaw)
    points[:, 1] = 10.0 * np.sin(yaw)
    points[:, 3] = 0.5
    return types.SimpleNamespace(timestamp=time, raw_data=points.tobytes())


def test_a_lidar_revolution_sweeps_its_horizontal_fov(world: _World) -> None:
    # 180 degrees at 15 Hz, 20 Hz ticks: 135 degrees a tick, so the second
    # arc completes the revolution 45 degrees in (#1125).
    url = _mem()
    receiver = hilspy.open(url, "lidar:vlp16", frame="packet")
    bridge = _bridge(
        {
            "devices": {
                "lidar": {
                    "url": url,
                    "codec": "lidar:vlp16",
                    "sensor": {
                        "blueprint": "sensor.lidar.ray_cast",
                        "attributes": {
                            "rotation_frequency": 15,
                            "horizontal_fov": 180,
                            "channels": 16,
                        },
                    },
                }
            }
        },
        world,
    )
    try:
        world.tick()
        bridge.step()
        [sensor] = world.sensors
        assert sensor.callback is not None
        # A ray every 0.25 degrees: 540 an arc, 720 a revolution.
        sensor.callback(_fov_measurement(0.05, np.arange(540) * 0.25, 180.0))
        world.tick()
        bridge.step()
        assert _drain(receiver) == []
        sensor.callback(_fov_measurement(0.10, (540 + np.arange(540)) * 0.25, 180.0))
        for _ in range(4):
            world.tick()
            bridge.step()
        packets = _drain(receiver)
        assert packets and all(p.name == "scan" for p in packets)
        # The codec turns at the sensor's 15 Hz (#2872): a VLP-16 at 900 rpm
        # fires every 0.3 degrees, so the 720 rays 0.25 degrees apart land
        # in its 600 firings over 180 degrees (720 at 600 rpm's 0.2).
        assert sum(len(p["x"]) for p in packets) == 600
    finally:
        bridge.close()
        receiver.close()


def test_camera_frames_and_a_new_ego(world: _World) -> None:
    url = _mem()
    receiver = hilspy.open(url)
    bridge = _bridge(
        {
            "devices": {
                "camera": {
                    "url": url,
                    "sensor": {"blueprint": "sensor.camera.rgb", "encoding": "rgb"},
                }
            }
        },
        world,
    )
    try:
        world.tick()
        bridge.step()
        [sensor] = world.sensors
        image = np.zeros((2, 2, 4), np.uint8)
        image[..., 2] = 200  # red, in BGRA
        assert sensor.callback is not None
        sensor.callback(
            types.SimpleNamespace(
                timestamp=0.05, raw_data=image.tobytes(), width=2, height=2
            )
        )
        world.tick()
        bridge.step()
        [frame] = _drain(receiver)
        assert frame.data == bytes([200, 0, 0] * 4)

        # The runner's episode ends: the ego goes, and the sensor with it.
        world.actors[0].is_alive = False
        world.tick()
        bridge.step()
        assert bridge.ego is None
        assert not sensor.is_alive
        # The next episode's ego gets a sensor of its own.
        world.actors.append(_Ego(2))
        bridge._next_scan = 0.0
        world.tick()
        bridge.step()
        assert bridge.ego is not None and bridge.ego.id == 2
        assert [s.parent.id for s in world.sensors] == [1, 2]
    finally:
        bridge.close()
        receiver.close()
    assert not world.sensors[1].is_alive


def test_on_the_wall_clock_sensor_frames_go_out_from_a_thread(world: _World) -> None:
    url = _mem()
    receiver = hilspy.open(url)
    bridge = _bridge(
        {
            "clock": "wall",
            "devices": {
                "camera": {"url": url, "sensor": {"blueprint": "sensor.camera.rgb"}}
            },
        },
        world,
    )
    try:
        assert bridge.clock is None
        world.tick()
        bridge.step()
        [sensor] = world.sensors
        assert sensor.callback is not None
        image = np.arange(16, dtype=np.uint8).tobytes()
        sensor.callback(
            types.SimpleNamespace(timestamp=0.05, raw_data=image, width=2, height=2)
        )
        world.tick()
        bridge.step()
        frame = receiver.recv(2.0)
        assert frame is not None and frame.data == image
    finally:
        bridge.close()
        receiver.close()


def _camera(world: _World, clock: str = "simulation") -> tuple[Any, Any]:
    url = _mem()
    receiver = hilspy.open(url)
    bridge = _bridge(
        {
            "clock": clock,
            "devices": {
                "camera": {"url": url, "sensor": {"blueprint": "sensor.camera.rgb"}}
            },
        },
        world,
    )
    return bridge, receiver


def _frame(raw: bytes) -> Any:
    return types.SimpleNamespace(timestamp=0.05, raw_data=raw, width=2, height=2)


def test_a_frame_measured_as_the_scenario_ends_is_not_sent(world: _World) -> None:
    bridge, receiver = _camera(world)
    try:
        world.tick()
        bridge.step()
        [sensor] = world.sensors
        callback = sensor.callback
        assert callback is not None
        # The ego's last tick: CARLA hands its frame over after the bridge
        # flushed that tick.
        callback(_frame(bytes(16)))
        bridge._finish()
        world.tick()
        bridge.step()
        assert _drain(receiver) == []
    finally:
        bridge.close()
        receiver.close()


def test_ego_wait_warns_once_a_wait_without_an_ego(
    world: _World, caplog: pytest.LogCaptureFixture
) -> None:
    world.actors.clear()
    url = _mem()
    receiver = hilspy.open(url)
    bridge = _bridge(
        {
            "ego": {"wait": 60.0},
            "devices": {
                "camera": {"url": url, "sensor": {"blueprint": "sensor.camera.rgb"}}
            },
        },
        world,
    )

    def warnings() -> int:
        return sum("ego.wait" in r.getMessage() for r in caplog.records)

    def tick() -> None:
        world.tick()
        assert bridge.step()

    try:
        with caplog.at_level("WARNING", logger="autoware_carla_scenario.hils.bridge"):
            tick()
            assert warnings() == 0
            # The wait (wall clock, since the bridge reached CARLA) passes.
            bridge._without_ego_since -= 61.0
            tick()
            assert warnings() == 1
            # Once a wait; and also without a tick.
            tick()
            assert not bridge.step(timeout=0.0)
            assert warnings() == 1
            # An ego ends the wait; its scenario ending starts the next.
            world.actors.append(_Ego(1))
            bridge._next_scan = 0.0
            tick()
            assert bridge.active
            bridge._without_ego_since -= 61.0
            tick()
            assert warnings() == 1
            bridge._finish()
            world.actors.clear()
            tick()
            assert warnings() == 1
            bridge._without_ego_since -= 61.0
            tick()
            assert warnings() == 2
    finally:
        bridge.close()
        receiver.close()


def test_after_a_new_ego_only_its_sensor_frames_are_sent(world: _World) -> None:
    bridge, receiver = _camera(world)
    try:
        world.tick()
        bridge.step()
        [old] = world.sensors
        old_callback = old.callback
        assert old_callback is not None
        old_callback(_frame(b"OLD-EGO-FRAME-01"))
        # The run's ``end`` and the next run's ``start``, before the next tick.
        bridge._finish()
        world.actors.append(_Ego(2))
        bridge._begin(world.actors[1], "next")
        new = world.sensors[1]
        assert new.callback is not None
        new.callback(_frame(b"NEW-EGO-FRAME-01"))
        # A callback of the old sensor still in CARLA's hands comes late.
        old_callback(_frame(b"OLD-EGO-FRAME-02"))
        world.tick()
        bridge.step()
        assert [m.data for m in _drain(receiver)] == [b"NEW-EGO-FRAME-01"]
    finally:
        bridge.close()
        receiver.close()


def test_a_callback_in_flight_while_the_sensor_goes_is_not_sent(
    world: _World,
) -> None:
    bridge, receiver = _camera(world)
    entered, release = threading.Event(), threading.Event()

    class _InFlight:
        timestamp, width, height = 0.05, 2, 2

        @property
        def raw_data(self) -> bytes:
            # CARLA's thread is inside the callback when the sensor goes, and
            # queues the frame only after detach drained the queue.
            entered.set()
            assert release.wait(5.0)
            return bytes(16)

    try:
        world.tick()
        bridge.step()
        [sensor] = world.sensors
        callback = sensor.callback
        assert callback is not None
        in_flight = _start(lambda: callback(_InFlight()))
        assert entered.wait(5.0)
        bridge._finish()
        release.set()
        in_flight.join(5.0)
        assert not in_flight.is_alive()
        world.tick()
        bridge.step()
        assert _drain(receiver) == []
    finally:
        release.set()
        bridge.close()
        receiver.close()


@pytest.mark.parametrize("clock", ["simulation", "wall"])
def test_a_callback_while_the_sensor_stops_is_not_sent(
    world: _World, clock: str
) -> None:
    bridge, receiver = _camera(world, clock)
    try:
        world.tick()
        bridge.step()
        [sensor] = world.sensors
        callback = sensor.callback
        assert callback is not None
        stop = sensor.stop

        def stop_with_a_last_frame() -> None:
            callback(_frame(b"OLD-EGO-FRAME-01"))
            stop()

        sensor.stop = stop_with_a_last_frame  # type: ignore[method-assign]
        bridge._finish()
        world.tick()
        bridge.step()
        # The next scenario's frame is the first one sent (one thread sends
        # every frame of the device, in order, with the wall clock).
        world.actors.append(_Ego(2))
        bridge._begin(world.actors[1], "next")
        new = world.sensors[1]
        assert new.callback is not None
        new.callback(_frame(b"NEW-EGO-FRAME-01"))
        world.tick()
        bridge.step()
        frame = receiver.recv(2.0)
        assert frame is not None and frame.data == b"NEW-EGO-FRAME-01"
        assert _drain(receiver) == []
    finally:
        bridge.close()
        receiver.close()


def test_on_the_wall_clock_no_frame_is_sent_after_the_sensor_goes(
    world: _World,
) -> None:
    bridge, receiver = _camera(world, "wall")
    [device] = bridge._sensors
    entered, release, moved_on = (threading.Event() for _ in range(3))

    class _GatedChannel:
        """Holds the device's first send until released."""

        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self._first = True

        def send(self, *args: Any) -> None:
            if self._first:
                self._first = False
                entered.set()
                assert release.wait(5.0)
            self._inner.send(*args)

    device.channel = _GatedChannel(device.channel)
    next_generation = device._next_generation

    def signalled_next_generation() -> int:
        generation = next_generation()
        moved_on.set()
        return generation

    try:
        world.tick()
        bridge.step()
        [sensor] = world.sensors
        assert sensor.callback is not None
        sensor.callback(_frame(b"OLD-EGO-FRAME-01"))
        world.tick()
        bridge.step()
        # The device's thread is sending the first frame ...
        assert entered.wait(5.0)
        # ... while the second waits in the outbox as the scenario ends.
        sensor.callback(_frame(b"OLD-EGO-FRAME-02"))
        world.tick()
        bridge.step()
        device._next_generation = signalled_next_generation
        finishing = _start(bridge._finish)
        assert moved_on.wait(5.0)
        device._next_generation = next_generation
        # The send under way finishes before the scenario has ended.
        release.set()
        finishing.join(5.0)
        assert not finishing.is_alive()
        world.actors.append(_Ego(2))
        bridge._begin(world.actors[1], "next")
        new = world.sensors[1]
        assert new.callback is not None
        new.callback(_frame(b"NEW-EGO-FRAME-01"))
        world.tick()
        bridge.step()
        sent = [receiver.recv(2.0), receiver.recv(2.0)]
        assert [m.data for m in sent if m is not None] == [
            b"OLD-EGO-FRAME-01",
            b"NEW-EGO-FRAME-01",
        ]
        assert _drain(receiver) == []
    finally:
        release.set()
        bridge.close()
        receiver.close()


def test_a_send_that_hangs_does_not_keep_the_scenario_from_ending(
    world: _World, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from autoware_carla_scenario.hils import bridge as bridge_module

    monkeypatch.setattr(bridge_module, "_SEND_WAIT_S", 0.05)
    bridge, receiver = _camera(world, "wall")
    [device] = bridge._sensors
    entered, release = threading.Event(), threading.Event()

    class _HungChannel:
        def send(self, *args: Any) -> None:
            entered.set()
            assert release.wait(5.0)

    device.channel = _HungChannel()
    try:
        world.tick()
        bridge.step()
        [sensor] = world.sensors
        assert sensor.callback is not None
        sensor.callback(_frame(bytes(16)))
        world.tick()
        bridge.step()
        assert entered.wait(5.0)
        with caplog.at_level("WARNING"):
            bridge._finish()
        assert not bridge.active
        assert any("still under way" in r.getMessage() for r in caplog.records)
    finally:
        release.set()
        bridge.close()
        receiver.close()


def test_run_waits_for_carla_and_returns_once_stopped(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autoware_carla_scenario.hils import bridge as bridge_module

    monkeypatch.setattr(bridge_module, "_CONNECT_RETRY_S", 0.0)
    carla = _carla(world)
    refusals = [RuntimeError("Connection refused")]
    connect = carla.Client.get_world

    def get_world(client: Any) -> _World:
        if refusals:
            raise refusals.pop()
        return connect(client)

    monkeypatch.setattr(carla.Client, "get_world", get_world)
    url = _mem()
    receiver = hilspy.open(url, "nmea")
    fields = {"latitude": "$latitude", "longitude": "$longitude", "fix_type": "Rtk"}
    gga = {"name": "GGA", "period": 0.1, "fields": fields}
    config = parse_config(
        {"devices": {"d": {"url": url, "codec": "nmea", "messages": [gga]}}}
    )
    bridge = bridge_module.HilsBridge(config, carla_module=carla)
    ticks = 3

    def wait_for_tick(timeout: float) -> _Snapshot:
        nonlocal ticks
        if ticks == 0:
            bridge.stop()
            raise RuntimeError("time-out")
        ticks -= 1
        world.tick()
        return world.pending.pop(0)

    monkeypatch.setattr(world, "wait_for_tick", wait_for_tick)
    try:
        bridge.run()  # refused once, then three ticks: 0.1 s of simulated time
        assert not refusals
        assert bridge.ego is not None
        assert [m.name for m in _drain(receiver)] == ["GGA", "GGA"]
    finally:
        bridge.close()
        receiver.close()


def test_a_canvas_configuration_needs_carla_canvas(
    world: _World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from autoware_carla_scenario.canvas import CanvasUnavailableError

    canvas = tmp_path / "canvas.yaml"
    canvas.write_text("renderer: {}\n")
    monkeypatch.setitem(sys.modules, "carla_canvas", None)
    monkeypatch.setitem(sys.modules, "carla_canvas.plugin", None)
    with pytest.raises(CanvasUnavailableError, match="carla_canvas"):
        _bridge({"canvas": str(canvas), **_messages({"a": 1})}, world)


# -- the command ----------------------------------------------------------------


def test_sigterm_stops_the_bridge_from_a_thread_of_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#2323: the handler runs on the main thread, which may hold the stop
    Event's lock inside its wait() when the signal arrives: bridge.stop()
    (Event.set()) there would wait for itself.  It is handed to a thread."""
    import signal

    from autoware_carla_scenario.hils import bridge as bridge_module

    stopped = threading.Event()
    stopped_on: list[threading.Thread] = []
    closed: list[bool] = []

    class _Bridge:
        def __init__(self, _config: Any) -> None:
            pass

        def run(self) -> None:
            os.kill(os.getpid(), signal.SIGTERM)
            assert stopped.wait(5.0)

        def stop(self) -> None:
            stopped_on.append(threading.current_thread())
            stopped.set()

        def close(self) -> None:
            closed.append(True)

    monkeypatch.setattr(bridge_module, "HilsBridge", _Bridge)
    path = tmp_path / "hils.yaml"
    path.write_text(example_config())
    handler = signal.getsignal(signal.SIGTERM)
    try:
        assert main([str(path)]) == 0
    finally:
        signal.signal(signal.SIGTERM, handler)
    assert len(stopped_on) == 1
    assert stopped_on[0] is not threading.main_thread()
    assert closed == [True]


def test_the_command_checks_prints_and_refuses(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "hils.yaml"
    path.write_text(example_config())
    assert main([str(path), "--check", "--port", "3000"]) == 0
    out = capsys.readouterr().out
    assert "CARLA localhost:3000, ego 'Ego', simulation clock" in out
    assert "lidar_top: udp://192.168.1.201:2368 (lidar:pandar_xt32)" in out

    assert main(["--example"]) == 0
    assert capsys.readouterr().out == example_config()
    assert main(["--signals"]) == 0
    assert "speed_kmh" in capsys.readouterr().out

    assert main([]) == 2
    path.write_text("devices: {}\n")
    assert main([str(path)]) == 2
    assert "no device" in capsys.readouterr().err


# -- ECU to simulation, and the lifecycle ------------------------------------------

_DBC = """VERSION ""


NS_ :

BS_:

BU_: SIM ECU


BO_ 256 Wake: 1 SIM
 SG_ On : 0|1@1+ (1,0) [0|1] "" ECU

BO_ 257 VehicleSpeed: 2 SIM
 SG_ Speed : 0|16@1+ (0.01,0) [0|655.35] "km/h" ECU

BO_ 512 ControlCmd: 3 ECU
 SG_ Throttle : 0|8@1+ (0.5,0) [0|127.5] "%" SIM
 SG_ Steer : 8|16@1- (0.001,0) [-1|1] "" SIM

BO_ 768 EcuStatus: 1 ECU
 SG_ Ready : 0|1@1+ (1,0) [0|1] "" SIM

BO_ 769 EcuDrive: 1 ECU
 SG_ Engaged : 0|1@1+ (1,0) [0|1] "" SIM
"""


class _Ecu:
    """A device under test on a CAN bus: answers Wake(On=1) with EcuStatus(Ready=1)
    and, once :attr:`control` is set, sends it as ControlCmd."""

    def __init__(self, url: str, dbc: Path, answers: bool = True) -> None:
        self.channel = hilspy.open(url, f"dbc:{dbc}")
        self.received: List[Any] = []
        self.control: Optional[dict[str, float]] = None
        self._answers = answers
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop.is_set():
            message = self.channel.recv(0.02)
            if message is not None:
                self.received.append(message)
                if self._answers and message.name == "Wake" and message["On"] == 1:
                    self.channel.send("EcuStatus", {"Ready": 1})
            if self.control is not None:
                self.channel.send("ControlCmd", self.control)

    def names(self) -> List[Any]:
        return [(m.name, dict(m.fields)) if m.name else m.id for m in self.received]

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self.channel.close()


def _until(condition: Callable[[], bool], world: Optional[_World] = None) -> bool:
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if condition():
            return True
        if world is not None:
            world.tick()
        time.sleep(0.01)
    return condition()


def _settled(count: Callable[[], int]) -> int:
    """*count* once it stops changing for 0.1 s (bounded): what was sent before
    a cut or a stop has reached the ECU's thread, however loaded the host."""
    deadline = time.monotonic() + 5.0
    last = count()
    while time.monotonic() < deadline:
        time.sleep(0.1)
        now = count()
        if now == last:
            return now
        last = now
    return last


def _put_to_sleep(ecu: "_Ecu") -> bool:
    """Whether the ECU's last Wake is Wake(On=0), after a Wake(On=1).

    A VehicleSpeed sent just before the periodic messages stop can still land
    after it, so this does not ask for Wake(On=0) to be the very last message.
    """
    wakes = [n for n in ecu.names() if isinstance(n, tuple) and n[0] == "Wake"]
    return ("Wake", {"On": 1}) in wakes and wakes[-1] == ("Wake", {"On": 0})


def _hils_config(url: str, dbc: Path, **extra: Any) -> dict[str, Any]:
    return {
        "runner": {"listen": "127.0.0.1:0"},
        "devices": {
            "can": {
                "url": url,
                "codec": f"dbc:{dbc}",
                "messages": [
                    {
                        "name": "VehicleSpeed",
                        "period": 0.05,
                        "fields": {"Speed": "$speed_kmh"},
                    }
                ],
                "inputs": [
                    {
                        "name": "ControlCmd",
                        "command": {
                            "throttle": {"field": "Throttle", "scale": 0.01},
                            "steer": "Steer",
                        },
                    }
                ],
            }
        },
        "lifecycle": {
            "startup": [{"send": "can", "name": "Wake", "fields": {"On": 0}}],
            "scenario_start": [
                {"send": "can", "name": "Wake", "fields": {"On": 1}},
                {
                    "wait": "can",
                    "name": "EcuStatus",
                    "fields": {"Ready": 1},
                    "timeout": 2,
                },
            ],
            "scenario_end": [{"send": "can", "name": "Wake", "fields": {"On": 0}}],
            "shutdown": [{"send": "can", "id": 0x7FF, "data": "DE AD"}],
        },
        **extra,
    }


@pytest.fixture
def dbc(tmp_path: Path) -> Path:
    path = tmp_path / "vehicle.dbc"
    path.write_text(_DBC)
    return path


def test_inputs_and_lifecycle_parse(dbc: Path) -> None:
    config = parse_config(_hils_config("mem://x", dbc, commands={"mode": "control"}))
    assert config.runner_listen == "127.0.0.1:0"
    [can] = config.devices
    [control] = can.inputs
    assert control.values({"Throttle": 40.0, "Steer": -0.25}) == {
        "throttle": 0.4,
        "steer": -0.25,
    }
    assert control.values({"Throttle": "high"}) == {}
    kinds = [s.kind for s in config.steps("scenario_start")]
    assert kinds == ["send", "wait"]
    [raw] = config.steps("shutdown")
    assert (raw.data, raw.frame_id) == (b"\xde\xad", 0x7FF)
    assert (
        parse_config({**_messages({"a": 1}), "runner": {"listen": None}}).runner_listen
        == ""
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"commands": {"mode": "fly"}}, "'fly'"),
        (
            {
                "lifecycle": {
                    "startup": [
                        {"send": "can", "name": "Wake", "fields": {"On": "$speed"}}
                    ]
                }
            },
            "no ego at startup",
        ),
        (
            {"lifecycle": {"startup": [{"send": "nope", "name": "Wake"}]}},
            "no device 'nope'",
        ),
        ({"lifecycle": {"startup": [{"sleep": 1, "send": "can"}]}}, "a step is one of"),
        ({"lifecycle": {"startup": [{"send": "can"}]}}, "either a name"),
        ({"lifecycle": {"startup": [{"send": "can", "data": "zz"}]}}, "hexadecimal"),
        ({"lifecycle": {"startup": [{"wait": "can"}]}}, "names the message"),
        ({"lifecycle": {"boot": []}}, "unknown key"),
    ],
)
def test_bad_inputs_and_steps_are_refused(
    dbc: Path, change: dict[str, Any], message: str
) -> None:
    with pytest.raises(HilsConfigError, match=message):
        parse_config({**_hils_config("mem://x", dbc), **change})


@pytest.mark.parametrize("phase", ["startup", "scenario_start", "shutdown"])
@pytest.mark.parametrize("value", [False, 0, 0.0, "", {}, 1, "steps"])
def test_a_phase_that_is_not_a_list_is_refused(
    dbc: Path, phase: str, value: Any
) -> None:
    """A falsy phase is not read as no steps (#2126)."""
    document = _hils_config("mem://x", dbc)
    document["lifecycle"] = {phase: value}
    with pytest.raises(HilsConfigError) as error:
        parse_config(document)
    assert str(error.value) == f"lifecycle.{phase}: expected a list of steps"


@pytest.mark.parametrize("lifecycle", [None, {}, {"startup": None}, {"warmup": []}])
def test_a_missing_or_null_phase_has_no_steps(
    dbc: Path, lifecycle: Optional[dict[str, Any]]
) -> None:
    config = parse_config({**_hils_config("mem://x", dbc), "lifecycle": lifecycle})
    assert all(
        config.steps(phase) == ()
        for phase in ("startup", "scenario_start", "warmup", "scenario_end")
    )


@pytest.mark.parametrize("fields", [{"x": [1, 2]}, {"On": 1}, {}, False, 0, "x"])
def test_raw_data_with_fields_is_refused(dbc: Path, fields: Any) -> None:
    """Fields beside raw data are not dropped (#2126), not even empty ones:
    only a null `fields`, like a missing one, is no fields."""
    document = _hils_config("mem://x", dbc)
    document["lifecycle"] = {
        "shutdown": [{"send": "can", "data": "00", "fields": fields}]
    }
    with pytest.raises(HilsConfigError) as error:
        parse_config(document)
    assert str(error.value) == (
        "lifecycle.shutdown[0]: a send has either a name (and fields) or raw data"
    )


@pytest.mark.parametrize("frame_id", [-1, 0x100000000, 2**70])
def test_a_raw_send_s_id_must_be_a_frame_id(dbc: Path, frame_id: int) -> None:
    """hilspy.Message takes a u32: another id failed every scenario at run
    time instead of at load (#3206)."""
    document = _hils_config("mem://x", dbc)
    document["lifecycle"]["scenario_start"] = [
        {"send": "can", "id": frame_id, "data": "DE AD"}
    ]
    with pytest.raises(
        HilsConfigError,
        match=r"lifecycle\.scenario_start\[0\]\.id: expected a frame id from 0",
    ):
        parse_config(document)


def test_a_raw_send_takes_the_whole_u32_range(dbc: Path) -> None:
    document = _hils_config("mem://x", dbc)
    document["lifecycle"]["shutdown"] = [
        {"send": "can", "id": frame_id, "data": "DE AD"} for frame_id in (0, 0xFFFFFFFF)
    ]
    assert [s.frame_id for s in parse_config(document).steps("shutdown")] == [
        0,
        0xFFFFFFFF,
    ]


@pytest.mark.parametrize("extra", [{}, {"fields": None}])
def test_a_raw_send_and_a_named_send_still_parse(
    dbc: Path, extra: dict[str, Any]
) -> None:
    document = _hils_config("mem://x", dbc)
    document["lifecycle"]["shutdown"] = [
        {"send": "can", "id": 0x7FF, "data": "DE AD", **extra},
        {"send": "can", "name": "Wake", "fields": {"On": 0}},
    ]
    raw, named = parse_config(document).steps("shutdown")
    assert (raw.kind, raw.device, raw.name, raw.fields) == ("send", "can", None, {})
    assert (raw.data, raw.frame_id) == (b"\xde\xad", 0x7FF)
    assert (named.kind, named.device, named.name, named.data) == (
        "send",
        "can",
        "Wake",
        None,
    )
    assert list(named.fields) == ["On"]
    assert named.fields["On"].constant == 0


@pytest.mark.parametrize("key", ["messages", "inputs"])
@pytest.mark.parametrize("value", [False, 0, 0.0, "", {}, 1, "x"])
def test_device_messages_or_inputs_that_are_not_a_list_are_refused(
    dbc: Path, key: str, value: Any
) -> None:
    """A falsy `messages` or `inputs` is not read as none (#2134)."""
    document = _hils_config("mem://x", dbc)
    document["devices"]["can"][key] = value
    with pytest.raises(HilsConfigError) as error:
        parse_config(document)
    assert str(error.value) == f"devices.can.{key}: expected a list"


@pytest.mark.parametrize("key", ["messages", "inputs"])
@pytest.mark.parametrize("value", [None, []])
def test_device_messages_or_inputs_that_are_null_or_empty_are_none(
    dbc: Path, key: str, value: Any
) -> None:
    document = _hils_config("mem://x", dbc)
    document["devices"]["can"][key] = value
    [device] = parse_config(document).devices
    assert getattr(device, key) == ()
    del document["devices"]["can"][key]
    [device] = parse_config(document).devices
    assert getattr(device, key) == ()


@pytest.mark.parametrize("value", [False, 0, 1, 0.0])
def test_a_canvas_that_is_not_text_is_refused(dbc: Path, value: Any) -> None:
    """A falsy `canvas` is not read as none (#2134): it is not text."""
    with pytest.raises(HilsConfigError) as error:
        parse_config({**_hils_config("mem://x", dbc), "canvas": value})
    assert str(error.value).startswith("canvas: expected text, got ")


def test_an_empty_canvas_is_refused(dbc: Path) -> None:
    """`canvas: ""` names no file: it would resolve to the directory (#2134)."""
    with pytest.raises(HilsConfigError) as error:
        parse_config({**_hils_config("mem://x", dbc), "canvas": ""})
    assert str(error.value) == (
        'canvas: "" names no file; leave canvas out, or null, for none'
    )


def test_a_missing_or_null_canvas_is_none(dbc: Path, tmp_path: Path) -> None:
    assert parse_config(_hils_config("mem://x", dbc)).canvas is None
    document = {**_hils_config("mem://x", dbc), "canvas": None}
    assert parse_config(document).canvas is None
    document["canvas"] = "canvas.yaml"
    expected = (tmp_path / "canvas.yaml").resolve()
    assert parse_config(document, tmp_path).canvas == expected


@pytest.mark.parametrize(
    "step",
    [
        # An `id` is raw data's: beside a name it is not dropped (#2128).
        {"send": "can", "name": "Wake", "id": 5},
        {"send": "can", "name": "Wake", "id": 0},
        {"send": "can", "name": "Wake", "fields": {"On": 1}, "id": "x"},
        {"send": "can", "name": 1005, "id": 5},
        # Only a missing or null name is no name beside raw data (#2128).
        {"send": "can", "name": "", "data": "00"},
        {"send": "can", "name": 0, "data": "00"},
        {"send": "can", "name": False, "data": "00"},
        {"send": "can", "name": [], "data": "00"},
        {"send": "can", "name": "Wake", "data": "00"},
        {"send": "can", "name": 0, "id": 5, "data": "00"},
        # Without data, a falsy name still names no message.
        {"send": "can", "name": ""},
        {"send": "can", "name": 0},
        {"send": "can", "id": 5},
        # A null data is no data: alone, or with only an id, it sends nothing.
        {"send": "can", "data": None},
        {"send": "can", "data": None, "id": 5},
    ],
)
def test_a_send_mixing_named_and_raw_keys_is_refused(
    dbc: Path, step: dict[str, Any]
) -> None:
    document = _hils_config("mem://x", dbc)
    document["lifecycle"] = {"startup": [step]}
    with pytest.raises(HilsConfigError) as error:
        parse_config(document)
    assert str(error.value) == (
        "lifecycle.startup[0]: a send has either a name (and fields) or raw data"
    )


def test_null_name_and_id_are_absent_in_a_send(dbc: Path) -> None:
    """A null `name` beside raw data, or a null `id` or `data` beside a name,
    is no key at all (#2128); a whole-number name is a name."""
    document = _hils_config("mem://x", dbc)
    document["lifecycle"] = {
        "shutdown": [
            {"send": "can", "name": None, "data": [0x02, 0x10]},
            {"send": "can", "name": "Wake", "id": None, "fields": {"On": 0}},
            {"send": "can", "name": 1005, "fields": None},
            {"send": "can", "name": "Wake", "data": None, "fields": {"On": 1}},
        ]
    }
    raw, named, numbered, null_data = parse_config(document).steps("shutdown")
    assert (null_data.name, null_data.data, null_data.frame_id) == (
        "Wake",
        None,
        None,
    )
    assert null_data.fields["On"].constant == 1
    assert (raw.name, raw.data, raw.frame_id, raw.fields) == (
        None,
        b"\x02\x10",
        None,
        {},
    )
    assert (named.name, named.data, named.frame_id) == ("Wake", None, None)
    assert named.fields["On"].constant == 0
    assert (numbered.name, numbered.data, numbered.frame_id, numbered.fields) == (
        "1005",
        None,
        None,
        {},
    )


def test_the_example_lifecycle_sends_parse() -> None:
    config = parse_config(__import__("yaml").safe_load(example_config()))
    sends = [
        (phase, s.device, s.name, s.data, s.frame_id, dict(s.fields))
        for phase, steps in config.lifecycle.items()
        for s in steps
        if s.kind == "send"
    ]
    assert [(p, d, n, b, i) for p, d, n, b, i, _ in sends] == [
        ("startup", "vehicle_can", "PowerMode", None, None),
        ("scenario_start", "vehicle_can", "PowerMode", None, None),
        ("scenario_end", "vehicle_can", "PowerMode", None, None),
    ]
    assert [{k: f.constant for k, f in fields.items()} for *_, fields in sends] == [
        {"Ignition": 0},
        {"Ignition": 1},
        {"Ignition": 0},
    ]


def test_an_input_names_fields_of_the_command_mode(dbc: Path) -> None:
    document = _hils_config("mem://x", dbc, commands={"mode": "ackermann"})
    with pytest.raises(
        HilsConfigError, match="'throttle' is not a field of a ackermann"
    ):
        parse_config(document)


def test_the_resident_bridge_serves_a_run_end_to_end(world: _World, dbc: Path) -> None:
    """A run's HilsEgoEntity and the bridge, over TCP: the ECU is woken and
    waited for, drives the ego, and is put to sleep; startup and shutdown run
    once around it all."""
    from autoware_carla_scenario.entity.hils_entity import HilsEgoConfig, HilsEgoEntity
    from autoware_carla_scenario.hils.bridge import HilsBridge

    url = _mem()
    ecu = _Ecu(url, dbc)
    bridge = HilsBridge(
        parse_config(_hils_config(url, dbc)), carla_module=_carla(world)
    )
    thread = threading.Thread(target=bridge.run, daemon=True)
    thread.start()
    try:
        assert _until(lambda: bridge.link_address is not None)
        assert _until(lambda: ("Wake", {"On": 0}) in ecu.names())  # startup
        host, port = bridge.link_address  # type: ignore[misc]
        entity = HilsEgoEntity(
            HilsEgoConfig(host=host, port=port, ready_timeout_s=5.0), episode_name="t"
        )
        ego: _Ego = world.actors[0]
        entity._vehicle = ego  # type: ignore[assignment]

        entity.on_scenario_start(world)  # type: ignore[arg-type]
        assert not entity.termination_requested
        tick = lambda: entity.on_tick(world, 0.0)  # type: ignore[arg-type]  # noqa: E731
        assert _until(lambda: (tick(), entity.is_initialized)[1], world)
        assert bridge.active and bridge.ego is ego
        assert ("Wake", {"On": 1}) in ecu.names()
        # The ECU's inputs flow while the scenario runs.
        assert _until(
            lambda: any(m.name == "VehicleSpeed" for m in ecu.received), world
        )
        # No command yet: the ego is held on its brakes.
        tick()
        assert ego.controls[-1].brake == 1.0

        ecu.control = {"Throttle": 40.0, "Steer": -0.25}
        assert _until(lambda: (tick(), entity.command is not None)[1], world)
        tick()
        control = ego.controls[-1]
        assert control.throttle == pytest.approx(0.4)
        assert control.steer == pytest.approx(-0.25)
        assert control.brake == 0.0

        ecu.control = None
        entity.on_scenario_end(world)  # type: ignore[arg-type]
        assert not bridge.active
        assert _until(lambda: _put_to_sleep(ecu))
        speeds = _settled(
            lambda: sum(1 for m in ecu.received if m.name == "VehicleSpeed")
        )
        time.sleep(0.2)
        assert sum(1 for m in ecu.received if m.name == "VehicleSpeed") == speeds
    finally:
        bridge.stop()
        thread.join(timeout=5.0)
        bridge.close()
        assert _until(lambda: 0x7FF in ecu.names())  # shutdown
        ecu.close()


def test_an_ecu_that_does_not_answer_fails_the_run(world: _World, dbc: Path) -> None:
    from autoware_carla_scenario.entity.hils_entity import HilsEgoConfig, HilsEgoEntity
    from autoware_carla_scenario.hils.bridge import HilsBridge

    url = _mem()
    ecu = _Ecu(url, dbc, answers=False)
    document = _hils_config(url, dbc)
    document["lifecycle"]["scenario_start"][1]["timeout"] = 0.2
    bridge = HilsBridge(parse_config(document), carla_module=_carla(world))
    thread = threading.Thread(target=bridge.run, daemon=True)
    thread.start()
    try:
        assert _until(lambda: bridge.link_address is not None)
        host, port = bridge.link_address  # type: ignore[misc]
        entity = HilsEgoEntity(HilsEgoConfig(host=host, port=port))
        entity._vehicle = world.actors[0]  # type: ignore[assignment]
        entity.on_scenario_start(world)  # type: ignore[arg-type]
        # The world ticks meanwhile, as the runner's does: the entity closes
        # the link as the error comes, and a tick the bridge serves once the
        # run is gone finds the ego still in the world (issue #644).
        assert _until(
            lambda: (
                entity.on_tick(world, 0.0),  # type: ignore[func-returns-value, arg-type]
                entity.termination_requested,
            )[1],
            world,
        )
        assert "sent no EcuStatus with {'Ready': 1}" in str(entity.termination_reason)
        assert not entity.is_initialized
        # The run going away ends the scenario on the bridge too.
        entity.on_scenario_end(world)  # type: ignore[arg-type]
        assert _until(lambda: not bridge.active)
        assert _until(lambda: _put_to_sleep(ecu))
    finally:
        bridge.stop()
        thread.join(timeout=5.0)
        bridge.close()
        ecu.close()


def test_a_run_starting_while_carla_cannot_be_reached_gets_an_error(
    world: _World, dbc: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #3898: while the bridge retries CARLA, it still serves the run
    link -- a run that starts then fails at once (not on its ready timeout),
    and once CARLA is reached the next run is served as usual."""
    from autoware_carla_scenario.entity.hils_entity import HilsEgoConfig, HilsEgoEntity
    from autoware_carla_scenario.hils import bridge as bridge_module

    monkeypatch.setattr(bridge_module, "_CONNECT_RETRY_S", 0.2)
    carla = _carla(world)
    reachable = threading.Event()
    connect = carla.Client.get_world

    def get_world(client: Any) -> _World:
        if not reachable.is_set():
            raise RuntimeError("time-out of 10000ms while waiting for the simulator")
        return connect(client)

    monkeypatch.setattr(carla.Client, "get_world", get_world)
    url = _mem()
    ecu = _Ecu(url, dbc)
    bridge = bridge_module.HilsBridge(
        parse_config(_hils_config(url, dbc)), carla_module=carla
    )
    thread = threading.Thread(target=bridge.run, daemon=True)
    thread.start()
    try:
        assert _until(lambda: bridge.link_address is not None)
        host, port = bridge.link_address  # type: ignore[misc]
        ego: _Ego = world.actors[0]

        # A ready timeout far beyond _until's bound: the error is the bridge's.
        failed = HilsEgoEntity(
            HilsEgoConfig(host=host, port=port, ready_timeout_s=60.0),
            episode_name="t",
        )
        failed._vehicle = ego  # type: ignore[assignment]
        failed.on_scenario_start(world)  # type: ignore[arg-type]
        assert _until(
            lambda: (
                failed.on_tick(world, 0.0),  # type: ignore[func-returns-value, arg-type]
                failed.termination_requested,
            )[1]
        )
        # With the reason the last attempt to reach CARLA failed.
        assert (
            "CARLA at localhost:2000 cannot be reached (time-out of 10000ms"
            " while waiting for the simulator)"
        ) in str(failed.termination_reason)
        assert not failed.is_initialized and not bridge.active
        failed.on_scenario_end(world)  # type: ignore[arg-type]

        reachable.set()
        assert _until(lambda: bridge._world is not None)
        entity = HilsEgoEntity(
            HilsEgoConfig(host=host, port=port, ready_timeout_s=5.0), episode_name="t"
        )
        entity._vehicle = ego  # type: ignore[assignment]
        entity.on_scenario_start(world)  # type: ignore[arg-type]
        tick = lambda: entity.on_tick(world, 0.0)  # type: ignore[arg-type]  # noqa: E731
        assert _until(lambda: (tick(), entity.is_initialized)[1], world)
        assert not entity.termination_requested
        assert bridge.active and bridge.ego is ego
        entity.on_scenario_end(world)  # type: ignore[arg-type]
        assert not bridge.active
    finally:
        bridge.stop()
        thread.join(timeout=5.0)
        bridge.close()
        ecu.close()


def test_a_stop_while_waiting_for_carla_does_not_report_ready(
    world: _World, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A stop during the wait for CARLA returns without claiming the bridge
    is ready for scenarios."""
    from autoware_carla_scenario.hils.bridge import HilsBridge

    carla = _carla(world)
    bridge = HilsBridge(
        parse_config({"devices": {"d": {"url": _mem()}}}), carla_module=carla
    )

    def get_world(client: Any) -> _World:
        bridge.stop()
        raise RuntimeError("Connection refused")

    monkeypatch.setattr(carla.Client, "get_world", get_world)
    caplog.set_level(logging.INFO, logger="autoware_carla_scenario.hils.bridge")
    try:
        bridge.run()
    finally:
        bridge.close()
    assert any("no CARLA at" in r.getMessage() for r in caplog.records)
    assert not any("ready:" in r.getMessage() for r in caplog.records)


def test_link_requests_without_a_world_are_answered(world: _World) -> None:
    """Issue #3898: before CARLA is reached, a run's ``start`` is refused
    (no assertion), its ``end`` and a ``disconnect`` answered as usual."""
    from autoware_carla_scenario.hils.bridge import HilsBridge

    bridge = HilsBridge(
        parse_config({"devices": {"d": {"url": _mem()}}}), carla_module=_carla(world)
    )
    replies: List[Any] = []
    bridge._link = types.SimpleNamespace(  # type: ignore[assignment]
        send=lambda message, conn=None: replies.append(message),
        current=lambda conn: True,
    )
    try:
        bridge._handle(("start", {"ego_id": 1, "scenario": "s"}))
        bridge._handle(("disconnect", {"id": "c", "device": "nope"}))
        bridge._handle(("end", {}))
    finally:
        bridge._link = None
        bridge.close()
    assert [r["type"] for r in replies] == ["error", "error", "ended"]
    # No attempt to reach CARLA yet: no reason to give.
    assert replies[0]["message"] == "CARLA at localhost:2000 cannot be reached"
    assert not bridge.active


def _refused_periodic_config(url: str, dbc: Path, **extra: Any) -> dict[str, Any]:
    """A device whose second periodic message hilspy refuses: Wake has no
    GenMsgCycleTime, and no period is given (issue #3897)."""
    document = _hils_config(url, dbc, **extra)
    document["devices"]["can"]["messages"].append({"name": "Wake", "fields": {"On": 1}})
    return document


def test_a_refused_periodic_message_fails_the_run_and_the_bridge_serves_on(
    world: _World, dbc: Path
) -> None:
    """Issue #3897: the run gets an ``error`` naming the message, rather than
    timing out; the periodic messages already started stop, no scenario is
    left active, and the bridge serves the next run."""
    from autoware_carla_scenario.entity.hils_entity import HilsEgoConfig, HilsEgoEntity
    from autoware_carla_scenario.hils.bridge import HilsBridge

    url = _mem()
    ecu = _Ecu(url, dbc)
    bridge = HilsBridge(
        parse_config(_refused_periodic_config(url, dbc)), carla_module=_carla(world)
    )
    thread = threading.Thread(target=bridge.run, daemon=True)
    thread.start()
    try:
        assert _until(lambda: bridge.link_address is not None)
        host, port = bridge.link_address  # type: ignore[misc]
        for _ in range(2):  # the bridge serves the next run too
            entity = HilsEgoEntity(HilsEgoConfig(host=host, port=port))
            entity._vehicle = world.actors[0]  # type: ignore[assignment]
            entity.on_scenario_start(world)  # type: ignore[arg-type]
            assert _until(
                lambda: (
                    entity.on_tick(world, 0.0),  # type: ignore[func-returns-value, arg-type]
                    entity.termination_requested,
                )[1],
                world,
            )
            reason = str(entity.termination_reason)
            assert "can: Wake cannot be sent periodically" in reason
            assert "the scenario does not start" in reason
            assert not entity.is_initialized
            assert not bridge.active and bridge.ego is None
            entity.on_scenario_end(world)  # type: ignore[arg-type]
        assert thread.is_alive()
        # VehicleSpeed, started before Wake was refused, is no longer sent;
        # nor did a scenario_start step run.
        speeds = _settled(
            lambda: sum(1 for m in ecu.received if m.name == "VehicleSpeed")
        )
        time.sleep(0.2)
        assert sum(1 for m in ecu.received if m.name == "VehicleSpeed") == speeds
        assert ("Wake", {"On": 1}) not in ecu.names()
    finally:
        bridge.stop()
        thread.join(timeout=5.0)
        bridge.close()
        ecu.close()


def test_a_refused_periodic_message_stops_the_devices_started_before_it(
    world: _World, dbc: Path
) -> None:
    """Issue #3897: a message device listed before the refused one has its
    periodic messages started first; the refusal stops them too."""
    from autoware_carla_scenario.hils.bridge import HilsBridge, HilsStepError

    url, first_url = _mem(), _mem()
    ecu, first_ecu = _Ecu(url, dbc), _Ecu(first_url, dbc)
    document = _refused_periodic_config(url, dbc, runner={"listen": None})
    document["devices"] = {
        "first": {
            "url": first_url,
            "codec": f"dbc:{dbc}",
            "messages": [
                {
                    "name": "VehicleSpeed",
                    "period": 0.05,
                    "fields": {"Speed": "$speed_kmh"},
                }
            ],
        },
        **document["devices"],
    }
    bridge = HilsBridge(parse_config(document), carla_module=_carla(world))
    bridge.startup()
    bridge.connect()
    try:
        assert [d.spec.name for d in bridge._messages] == ["first", "can"]
        with pytest.raises(
            HilsStepError, match="can: Wake cannot be sent periodically"
        ):
            bridge._begin(world.actors[0], "")
        assert not bridge.active and bridge.ego is None
        assert all(not d._periodics for d in bridge._messages)
        speeds = _settled(
            lambda: sum(1 for m in first_ecu.received if m.name == "VehicleSpeed")
        )
        time.sleep(0.2)
        assert sum(1 for m in first_ecu.received if m.name == "VehicleSpeed") == speeds
    finally:
        bridge.close()
        ecu.close()
        first_ecu.close()


def test_a_refused_periodic_message_does_not_stop_a_bridge_without_a_run(
    world: _World,
    dbc: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Issue #3897, without a run link: the ego appearing does not start a
    scenario, and the error does not escape :meth:`HilsBridge.run`."""
    from autoware_carla_scenario.hils import bridge as bridge_module

    caplog.set_level(logging.ERROR)
    monkeypatch.setattr(bridge_module, "_EGO_SCAN_INTERVAL_S", 0.0)
    url = _mem()
    ecu = _Ecu(url, dbc)
    bridge = bridge_module.HilsBridge(
        parse_config(_refused_periodic_config(url, dbc, runner={"listen": None})),
        carla_module=_carla(world),
    )
    escaped: List[BaseException] = []

    def run() -> None:
        try:
            bridge.run()
        except BaseException as exc:  # noqa: BLE001 - what escapes is the bug
            escaped.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        assert _until(lambda: bridge._world is not None)
        assert _until(
            lambda: "can: Wake cannot be sent periodically" in caplog.text, world
        )
        for _ in range(20):
            world.tick()
            time.sleep(0.02)
        assert escaped == [] and thread.is_alive()
        assert not bridge.active and bridge.ego is None
        speeds = _settled(
            lambda: sum(1 for m in ecu.received if m.name == "VehicleSpeed")
        )
        time.sleep(0.2)
        assert sum(1 for m in ecu.received if m.name == "VehicleSpeed") == speeds
    finally:
        bridge.stop()
        thread.join(timeout=5.0)
        bridge.close()
        ecu.close()
    assert escaped == []


def test_a_failed_runs_ego_does_not_start_a_scenario_of_the_bridges(
    world: _World, dbc: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #644: ticks queued when a failed run's link goes away find its ego
    still in the world; the bridge must not start a scenario of its own for
    it.  An ego that appears afterwards still does, as without a run."""
    from autoware_carla_scenario.entity.hils_entity import HilsEgoConfig, HilsEgoEntity
    from autoware_carla_scenario.hils import bridge as bridge_module

    # Every tick scans for the ego: the queued ticks below all would.
    monkeypatch.setattr(bridge_module, "_EGO_SCAN_INTERVAL_S", 0.0)
    url = _mem()
    ecu = _Ecu(url, dbc, answers=False)
    document = _hils_config(url, dbc)
    document["lifecycle"]["scenario_start"][1]["timeout"] = 0.2
    bridge = bridge_module.HilsBridge(
        parse_config(document), carla_module=_carla(world)
    )
    # The bridge's loop is driven here, one call at a time.
    bridge.startup()
    bridge.connect()
    try:
        host, port = bridge.link_address  # type: ignore[misc]
        entity = HilsEgoEntity(HilsEgoConfig(host=host, port=port))
        entity._vehicle = world.actors[0]  # type: ignore[assignment]
        entity.on_scenario_start(world)  # type: ignore[arg-type]

        # The bridge serves the run's start, fails it and reports the error;
        # the entity closes the link as the error comes.
        def served(condition: Callable[[], bool]) -> Callable[[], bool]:
            def check() -> bool:
                bridge.handle_events()
                entity.on_tick(world, 0.0)  # type: ignore[arg-type]
                return condition()

            return check

        assert _until(served(lambda: entity.termination_requested))
        assert "sent no EcuStatus" in str(entity.termination_reason)
        # The run going away ends the scenario the failed start left running.
        assert _until(served(lambda: not bridge.active))

        # Ticks the runner queued meanwhile: the ego is still in the world.
        for _ in range(3):
            world.tick()
        for _ in range(3):
            assert bridge.step(0.5)
            assert not bridge.active
        assert bridge.ego is None
        wakes = _settled(lambda: ecu.names().count(("Wake", {"On": 1})))
        assert wakes == 1

        # Without a run, an ego that appears later starts a scenario.
        world.actors[0].is_alive = False
        world.actors.append(_Ego(2))
        world.tick()
        assert bridge.step(0.5)
        assert bridge.active and bridge.ego is world.actors[1]
    finally:
        bridge.close()
        ecu.close()


def test_an_ended_runs_ego_is_ignored_while_it_lives(
    world: _World, dbc: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #644, for a run that ends normally: its ego, still in the world
    once the link closes, does not start a scenario of the bridge's own.
    Once that actor is gone the bridge forgets it, so an actor CARLA gives
    the same id afterwards does."""
    from autoware_carla_scenario.entity.hils_entity import HilsEgoConfig, HilsEgoEntity
    from autoware_carla_scenario.hils import bridge as bridge_module

    monkeypatch.setattr(bridge_module, "_EGO_SCAN_INTERVAL_S", 0.0)
    url = _mem()
    ecu = _Ecu(url, dbc)
    bridge = bridge_module.HilsBridge(
        parse_config(_hils_config(url, dbc)), carla_module=_carla(world)
    )
    bridge.startup()
    bridge.connect()
    try:
        host, port = bridge.link_address  # type: ignore[misc]
        entity = HilsEgoEntity(HilsEgoConfig(host=host, port=port))
        entity._vehicle = world.actors[0]  # type: ignore[assignment]
        entity.on_scenario_start(world)  # type: ignore[arg-type]

        def ready() -> bool:
            bridge.handle_events()
            entity.on_tick(world, 0.0)  # type: ignore[arg-type]
            return entity.is_initialized

        assert _until(ready)
        # The run ends: it waits for the bridge's ``ended``, then closes.
        ending = threading.Thread(target=entity.on_scenario_end, args=(world,))
        ending.start()

        def served(condition: Callable[[], bool]) -> Callable[[], bool]:
            def check() -> bool:
                bridge.handle_events()
                return condition()

            return check

        assert _until(served(lambda: not ending.is_alive()))
        ending.join()
        assert _until(served(lambda: not bridge._session))
        assert not bridge.active

        # The ego stays in the world: ticks do not start a scenario for it.
        for _ in range(3):
            world.tick()
        for _ in range(3):
            assert bridge.step(0.5)
            assert not bridge.active
        assert _settled(lambda: ecu.names().count(("Wake", {"On": 1}))) == 1

        # The ego is destroyed; an actor with its id appears later.
        world.actors[0].is_alive = False
        world.tick()
        assert bridge.step(0.5)
        assert not bridge.active
        world.actors[0].is_alive = True
        world.tick()
        assert bridge.step(0.5)
        assert bridge.active and bridge.ego is world.actors[0]
    finally:
        bridge.close()
        ecu.close()


def test_without_a_run_the_ego_appearing_starts_the_scenario(
    world: _World, dbc: Path
) -> None:
    from autoware_carla_scenario.hils.bridge import HilsBridge

    url = _mem()
    ecu = _Ecu(url, dbc)
    document = _hils_config(url, dbc, runner={"listen": None})
    bridge = HilsBridge(parse_config(document), carla_module=_carla(world))
    bridge.startup()
    bridge.connect()
    try:
        assert bridge.link_address is None
        world.tick()
        assert bridge.step(0.5)
        assert bridge.active
        assert ("Wake", {"On": 1}) in ecu.names()
        world.actors[0].is_alive = False
        world.tick()
        bridge.step(0.5)
        assert not bridge.active
        assert _until(lambda: ecu.names()[-1] == ("Wake", {"On": 0}))
    finally:
        bridge.close()
        ecu.close()


def test_an_ego_spawned_beside_a_lingering_run_ego_starts_the_scenario(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ego a run that went away left in the world does not start a
    scenario, but an ego spawned while it still lives does: the actor the
    ego's role name was last found as (which find_actor_in_world remembers)
    is not the only one looked at."""
    from autoware_carla_scenario.hils import bridge as bridge_module

    monkeypatch.setattr(bridge_module, "_EGO_SCAN_INTERVAL_S", 0.0)
    document = {
        "runner": {"listen": None},
        "devices": {"can": {"url": _mem(), "codec": "raw"}},
    }
    bridge = bridge_module.HilsBridge(
        parse_config(document), carla_module=_carla(world)
    )
    bridge.startup()
    bridge.connect()
    try:
        # A run whose ego is actor 1 went away; actor 1 lives on.
        bridge._run_ego = 1
        for _ in range(3):
            world.tick()
            assert bridge.step(0.5)
            assert not bridge.active
        world.actors.append(_Ego(2))
        world.tick()
        assert bridge.step(0.5)
        assert bridge.active and bridge.ego is world.actors[1]
    finally:
        bridge.close()


def _counting_link_bridge(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> tuple[Any, List[str], List[str]]:
    """A bridge listening for runs, with every event it serves recorded and
    every scenario start and end counted."""
    from autoware_carla_scenario.hils import bridge as bridge_module

    monkeypatch.setattr(bridge_module, "_EGO_SCAN_INTERVAL_S", 0.0)
    document = {
        "runner": {"listen": "127.0.0.1:0"},
        "devices": {"dev": {"url": _mem(), "codec": "raw"}},
        "lifecycle": {
            "scenario_start": [{"sleep": 0.0}],
            "scenario_end": [{"sleep": 0.0}],
        },
    }
    bridge = bridge_module.HilsBridge(
        parse_config(document), carla_module=_carla(world)
    )
    events: List[str] = []
    lifecycle: List[str] = []
    begin, finish, handle = bridge._begin, bridge._finish, bridge._handle

    def counted_begin(*args: Any) -> None:
        lifecycle.append("start")
        begin(*args)

    def counted_finish() -> None:
        lifecycle.append("end")
        finish()

    def recorded_handle(event: Any) -> None:
        handle(event)
        events.append(event[0])

    monkeypatch.setattr(bridge, "_begin", counted_begin)
    monkeypatch.setattr(bridge, "_finish", counted_finish)
    monkeypatch.setattr(bridge, "_handle", recorded_handle)
    bridge.startup()
    bridge.connect()
    return bridge, events, lifecycle


def test_a_connection_that_sent_no_start_leaves_the_egos_scenario_running(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A connection that never sent ``start`` (a health check touching the
    run link) closing does not end a scenario the ego appearing started --
    nor, through the ego, start it again."""
    import socket

    bridge, events, lifecycle = _counting_link_bridge(world, monkeypatch)
    try:
        world.tick()
        assert bridge.step(0.5)
        assert bridge.active and lifecycle == ["start"]
        sock = socket.create_connection(bridge.link_address)  # type: ignore[arg-type]
        sock.recv(100)  # hello
        sock.close()

        def served() -> bool:
            bridge.handle_events()
            return "gone" in events

        assert _until(served)
        for _ in range(3):
            world.tick()
            assert bridge.step(0.5)
        assert bridge.active and bridge.ego is world.actors[0]
        assert lifecycle == ["start"]
    finally:
        bridge.close()


def test_a_run_that_started_its_scenario_and_went_away_ends_it(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run whose ``start`` began the scenario ends it by going away, even
    after it replaced a scenario the ego appearing started."""
    import socket

    from autoware_carla_scenario.hils.protocol import LineReader, encode

    bridge, events, lifecycle = _counting_link_bridge(world, monkeypatch)
    try:
        world.tick()
        assert bridge.step(0.5)
        assert bridge.active and lifecycle == ["start"]
        sock = socket.create_connection(bridge.link_address)  # type: ignore[arg-type]
        reader = LineReader(sock)
        answers: List[Any] = []

        def hello() -> bool:
            answers.extend(reader.read(timeout=0.05))
            return any(a.get("type") == "hello" for a in answers)

        assert _until(hello)
        sock.sendall(encode({"type": "start", "ego_id": 1, "scenario": "s"}))

        def ready() -> bool:
            bridge.handle_events()
            answers.extend(reader.read(timeout=0.01))
            return any(a.get("type") == "ready" for a in answers)

        assert _until(ready)
        assert bridge.active and lifecycle == ["start", "end", "start"]
        sock.close()

        def served() -> bool:
            bridge.handle_events()
            return "gone" in events

        assert _until(served)
        assert not bridge.active
        assert lifecycle == ["start", "end", "start", "end"]
    finally:
        bridge.close()


# -- a run connects before its ego appears (#4437) ----------------------------


class _SpawnedEgo(_Ego):
    """An ego the runner spawned, and destroys."""

    def destroy(self) -> None:
        self.is_alive = False


def _spawning_entity(
    world: _World,
    monkeypatch: pytest.MonkeyPatch,
    host: str,
    port: int,
    **config: Any,
) -> tuple[Any, List[_Ego]]:
    """A run's HilsEgoEntity whose :meth:`spawn` -- the runner's own call --
    puts a new ego in *world* (ids from 1), and the egos it spawned."""
    from autoware_carla_scenario.entity import ego as ego_module
    from autoware_carla_scenario.entity.hils_entity import HilsEgoConfig, HilsEgoEntity

    spawned: List[_Ego] = []

    def spawn_vehicle_actor(*args: Any, **kwargs: Any) -> _Ego:
        actor = _SpawnedEgo(len(spawned) + 1)
        spawned.append(actor)
        world.actors.append(actor)
        return actor

    monkeypatch.setattr(ego_module, "spawn_vehicle_actor", spawn_vehicle_actor)
    entity = HilsEgoEntity(HilsEgoConfig(host=host, port=port, **config), "t")
    return entity, spawned


#: What the runner's spawn() passes on; spawn_vehicle_actor is faked.
_EGO_CONFIG: Any = types.SimpleNamespace(
    vehicle_type="vehicle.test",
    spawn_location=None,
    od_pose=None,
    spawn_retry_max_count=0,
    spawn_retry_t_step=0.0,
    spawn_retry_z_step=0.0,
    ground_projection=None,
    color=None,
)


def _counted_lifecycle(bridge: Any, monkeypatch: pytest.MonkeyPatch) -> List[str]:
    lifecycle: List[str] = []
    begin, finish = bridge._begin, bridge._finish

    def counted_begin(*args: Any) -> None:
        lifecycle.append("start")
        begin(*args)

    def counted_finish() -> None:
        lifecycle.append("end")
        finish()

    monkeypatch.setattr(bridge, "_begin", counted_begin)
    monkeypatch.setattr(bridge, "_finish", counted_finish)
    return lifecycle


def _wakes(ecu: "_Ecu") -> List[int]:
    return [n[1]["On"] for n in ecu.names() if isinstance(n, tuple) and n[0] == "Wake"]


def _runner_warmup(world: _World) -> None:
    """The runner's STABILIZE_TICKS at 20 Hz, between the spawn and the start."""
    for _ in range(5):
        world.tick()
        time.sleep(0.05)


@pytest.mark.parametrize(
    "warmup, ready_timeout",
    [(None, 5.0), (3.0, 8.0)],
    ids=["no_warmup", "long_warmup"],
)
def test_a_run_s_ego_appearing_starts_no_scenario_of_the_bridge_s_own(
    dbc: Path,
    monkeypatch: pytest.MonkeyPatch,
    warmup: Optional[float],
    ready_timeout: float,
) -> None:
    """Issue #4437: in the runner's order -- spawn, the warm-up ticks, then
    on_scenario_start -- the bridge starts one scenario, the run's: the ECUs
    are woken once, and a long warmup is ready within the ready timeout."""
    from autoware_carla_scenario.hils.bridge import HilsBridge

    world = _World()
    url = _mem()
    ecu = _Ecu(url, dbc)
    document = _hils_config(url, dbc)
    if warmup is not None:
        document["lifecycle"]["warmup"] = [{"sleep": warmup}]
    bridge = HilsBridge(parse_config(document), carla_module=_carla(world))
    lifecycle = _counted_lifecycle(bridge, monkeypatch)
    thread = threading.Thread(target=bridge.run, daemon=True)
    thread.start()
    try:
        assert _until(lambda: bridge.link_address is not None)
        address = bridge.link_address
        assert address is not None
        host, port = address
        for _ in range(3):
            world.tick()
            time.sleep(0.05)
        # Past the ego scan's interval: the first tick showing the ego is
        # scanned.
        time.sleep(1.2)
        entity, spawned = _spawning_entity(
            world, monkeypatch, host, port, ready_timeout_s=ready_timeout
        )
        assert entity.spawn(world, _EGO_CONFIG) is spawned[0]  # type: ignore[arg-type]
        _runner_warmup(world)
        assert not bridge.active and lifecycle == []
        entity.on_scenario_start(world)  # type: ignore[arg-type]
        started = time.monotonic()
        deadline = started + ready_timeout + 2.0
        while (
            not entity.is_initialized
            and not entity.termination_requested
            and time.monotonic() < deadline
        ):
            world.tick()
            entity.on_tick(world, 0.0)  # type: ignore[arg-type]
            time.sleep(0.05)
        assert entity.termination_reason is None
        assert entity.is_initialized
        assert time.monotonic() - started < ready_timeout
        assert bridge.active and bridge.ego is spawned[0]
        assert lifecycle == ["start"]
        assert _wakes(ecu) == [0, 1]
        entity.on_scenario_end(world)  # type: ignore[arg-type]
        assert lifecycle == ["start", "end"]
    finally:
        bridge.stop()
        thread.join(timeout=5.0)
        bridge.close()
        ecu.close()


def test_a_tick_before_the_connect_is_served_starts_no_scenario(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #4437: a run connects, then spawns its ego and ticks while the
    bridge waits for that tick -- its ``connect`` still queued: the link
    being connected is enough to leave the ego to the run."""
    import socket

    world = _World()
    bridge, events, lifecycle = _counting_link_bridge(world, monkeypatch)
    sock: Optional[Any] = None
    try:
        address = bridge.link_address
        assert address is not None
        sock = socket.create_connection(address)
        sock.settimeout(5.0)
        assert b"hello" in sock.recv(100)
        world.actors.append(_Ego(1))
        world.tick()
        assert bridge.step(0.5)  # no handle_events() first
        assert not bridge.active and lifecycle == []
        # The link queues its connect just after the hello: served now.
        assert _until(lambda: (bridge.handle_events(), "connect" in events)[1])
        world.tick()
        assert bridge.step(0.5)
        assert not bridge.active and lifecycle == []
    finally:
        if sock is not None:
            sock.close()
        bridge.close()


def test_a_probe_connection_leaves_the_ego_appearing_rule_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A connection that never sends ``start`` (a health check) holds off
    the ego appearing only while it is connected: once it is gone, the ego
    it saw appear starts the bridge's scenario, as with no connection."""
    import socket

    world = _World()
    bridge, events, lifecycle = _counting_link_bridge(world, monkeypatch)
    probe: Optional[Any] = None
    try:
        address = bridge.link_address
        assert address is not None
        probe = socket.create_connection(address)
        probe.settimeout(5.0)
        assert b"hello" in probe.recv(100)
        assert _until(lambda: (bridge.handle_events(), "connect" in events)[1])
        world.actors.append(_Ego(1))
        world.tick()
        assert bridge.step(0.5)
        assert not bridge.active and lifecycle == []
        probe.close()
        probe = None
        assert _until(lambda: (bridge.handle_events(), "gone" in events)[1])
        for _ in range(5):
            world.tick()
            assert bridge.step(0.5)
            bridge.handle_events()
        assert bridge.active and bridge.ego is world.actors[0]
        assert lifecycle == ["start"]
    finally:
        if probe is not None:
            probe.close()
        bridge.close()


def test_a_run_that_fails_before_its_start_leaves_the_ecus_idle(
    dbc: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #4437: a run that connected and spawned its ego but failed
    before on_scenario_start (an init action raised) sends no ``end`` and
    keeps its link until the runner destroys the ego: the bridge starts
    nothing on it -- but the ego appearing with no run connected (any other
    ``ego.entity``) still starts a scenario."""
    from autoware_carla_scenario.hils import bridge as bridge_module

    monkeypatch.setattr(bridge_module, "_EGO_SCAN_INTERVAL_S", 0.0)
    world = _World()
    url = _mem()
    ecu = _Ecu(url, dbc)
    bridge = bridge_module.HilsBridge(
        parse_config(_hils_config(url, dbc)), carla_module=_carla(world)
    )
    lifecycle = _counted_lifecycle(bridge, monkeypatch)
    thread = threading.Thread(target=bridge.run, daemon=True)
    thread.start()
    try:
        assert _until(lambda: bridge.link_address is not None)
        assert _until(lambda: _wakes(ecu) == [0])  # startup
        address = bridge.link_address
        assert address is not None
        host, port = address
        entity, spawned = _spawning_entity(world, monkeypatch, host, port)
        entity.spawn(world, _EGO_CONFIG)  # type: ignore[arg-type]
        _runner_warmup(world)
        assert not bridge.active and lifecycle == []
        # The runner's cleanup after the failure: the link outlasts the ego.
        entity.on_scenario_end(world)  # type: ignore[arg-type]
        link = bridge._link
        assert link is not None
        for _ in range(10):
            world.tick()
            time.sleep(0.05)
        assert link.connected and not bridge.active
        entity.destroy()
        assert not spawned[0].is_alive and entity._sock is None
        assert _until(lambda: not link.connected)
        for _ in range(10):
            world.tick()
            time.sleep(0.05)
        assert not bridge.active and lifecycle == []
        assert _wakes(ecu) == [0]
        # The next ego with no run connected is the bridge's to start.
        world.actors.append(_Ego(7))
        assert _until(lambda: bridge.active, world)
        assert bridge.ego is world.actors[-1] and lifecycle == ["start"]
        assert _until(lambda: _wakes(ecu) == [0, 1])
    finally:
        bridge.stop()
        thread.join(timeout=5.0)
        bridge.close()
        ecu.close()


def test_a_spawn_that_fails_after_connecting_closes_the_link(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #4437: the link is opened before the ego is spawned; a spawn
    that fails closes it, and the bridge sees the run gone."""
    from autoware_carla_scenario.entity import ego as ego_module
    from autoware_carla_scenario.entity.hils_entity import HilsEgoConfig, HilsEgoEntity

    world: Any = _World()  # CARLA's World, to the entity
    bridge, events, lifecycle = _counting_link_bridge(world, monkeypatch)
    try:
        address = bridge.link_address
        assert address is not None
        host, port = address

        def refused(*args: Any, **kwargs: Any) -> Any:
            assert bridge._link is not None and bridge._link.connected
            raise RuntimeError("no room at the spawn point")

        monkeypatch.setattr(ego_module, "spawn_vehicle_actor", refused)
        entity = HilsEgoEntity(HilsEgoConfig(host=host, port=port), "t")
        with pytest.raises(RuntimeError, match="no room"):
            entity.spawn(world, _EGO_CONFIG)  # type: ignore[arg-type]
        assert entity._sock is None and entity.actor is None

        def gone() -> bool:
            bridge.handle_events()
            return "gone" in events

        assert _until(gone)
        assert events == ["connect", "gone"] and lifecycle == []
    finally:
        bridge.close()


def test_each_scenario_of_a_batch_connects_starts_and_ends_once(
    dbc: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #4437: scenario after scenario, one entity spawns, connects,
    starts and ends: a connection of its own each time, and one start and
    end of the ECUs each."""
    from autoware_carla_scenario.hils.bridge import HilsBridge

    world = _World()
    url = _mem()
    ecu = _Ecu(url, dbc)
    bridge = HilsBridge(
        parse_config(_hils_config(url, dbc)), carla_module=_carla(world)
    )
    lifecycle = _counted_lifecycle(bridge, monkeypatch)
    thread = threading.Thread(target=bridge.run, daemon=True)
    thread.start()
    try:
        assert _until(lambda: bridge.link_address is not None)
        assert _until(lambda: _wakes(ecu) == [0])
        address = bridge.link_address
        assert address is not None
        host, port = address
        entity, spawned = _spawning_entity(
            world, monkeypatch, host, port, ready_timeout_s=5.0
        )
        for scenario in range(2):
            actor = entity.spawn(world, _EGO_CONFIG)  # type: ignore[arg-type]
            assert actor is spawned[scenario]
            _runner_warmup(world)
            time.sleep(1.2)  # a long init phase: past the scan interval
            entity.on_scenario_start(world)  # type: ignore[arg-type]
            tick = lambda: entity.on_tick(world, 0.0)  # type: ignore[arg-type]  # noqa: E731
            assert _until(lambda: (tick(), entity.is_initialized)[1], world)
            assert entity.termination_reason is None
            assert bridge.ego is actor
            entity.on_scenario_end(world)  # type: ignore[arg-type]
            entity.destroy()  # the runner's cleanup
            assert not spawned[scenario].is_alive
        assert lifecycle == ["start", "end", "start", "end"]
        assert _until(lambda: _wakes(ecu) == [0, 1, 0, 1, 0])
        assert bridge._link is not None and bridge._link._conn_number == 2
    finally:
        bridge.stop()
        thread.join(timeout=5.0)
        bridge.close()
        ecu.close()


def test_the_ready_timeout_counts_from_the_start_not_the_spawn(
    dbc: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #4437: the link opens at the spawn, but ``hils.ready_timeout_s``
    counts from the ``start``: an init phase longer than it fails nothing."""
    from autoware_carla_scenario.hils.bridge import HilsBridge

    world = _World()
    url = _mem()
    ecu = _Ecu(url, dbc)
    bridge = HilsBridge(
        parse_config(_hils_config(url, dbc)), carla_module=_carla(world)
    )
    thread = threading.Thread(target=bridge.run, daemon=True)
    thread.start()
    try:
        assert _until(lambda: bridge.link_address is not None)
        address = bridge.link_address
        assert address is not None
        entity, spawned = _spawning_entity(
            world, monkeypatch, address[0], address[1], ready_timeout_s=1.0
        )
        entity.spawn(world, _EGO_CONFIG)  # type: ignore[arg-type]
        _runner_warmup(world)
        time.sleep(1.5)  # the init phase: longer than the ready timeout
        entity.on_scenario_start(world)  # type: ignore[arg-type]
        tick = lambda: entity.on_tick(world, 0.0)  # type: ignore[arg-type]  # noqa: E731
        assert _until(
            lambda: (tick(), entity.is_initialized or entity.termination_requested)[1],
            world,
        )
        assert entity.termination_reason is None and entity.is_initialized
        entity.on_scenario_end(world)  # type: ignore[arg-type]
    finally:
        bridge.stop()
        thread.join(timeout=5.0)
        bridge.close()
        ecu.close()


def test_a_bridge_that_does_not_greet_the_spawn_still_ends_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #4437: the greeting is awaited at the spawn, for
    ``hils.connect_timeout_s``; a bridge serving another run (or not
    reachable) does not stop the spawn, and the run ends with the reason at
    on_scenario_start, as before."""
    import socket

    world = _World()
    bridge, events, lifecycle = _counting_link_bridge(world, monkeypatch)
    try:
        address = bridge.link_address
        assert address is not None
        host, port = address
        other = socket.create_connection((host, port))
        other.settimeout(5.0)
        assert b"hello" in other.recv(100)
        entity, spawned = _spawning_entity(
            world, monkeypatch, host, port, connect_timeout_s=0.3
        )
        waited = time.monotonic()
        assert entity.spawn(world, _EGO_CONFIG) is spawned[0]  # type: ignore[arg-type]
        assert 0.25 <= time.monotonic() - waited < 3.0
        assert entity._sock is None and not entity.termination_requested
        entity.on_scenario_start(world)  # type: ignore[arg-type]
        assert entity.termination_requested
        assert "did not greet within 0.3 s (another run connected?)" in str(
            entity.termination_reason
        )
        entity.on_scenario_end(world)  # type: ignore[arg-type]
        other.close()

        # Nothing listens: the spawn goes on, the run ends at its start.
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            free = probe.getsockname()[1]
        unreachable, actors = _spawning_entity(
            world, monkeypatch, "127.0.0.1", free, connect_timeout_s=0.3
        )
        assert unreachable.spawn(world, _EGO_CONFIG) is actors[0]  # type: ignore[arg-type]
        unreachable.on_scenario_start(world)  # type: ignore[arg-type]
        assert "cannot be reached" in str(unreachable.termination_reason)
        assert lifecycle == []
    finally:
        bridge.close()


def _sensor_bridge(
    world: _World,
    dbc: Path,
    clock: str,
    ready_timeout: float = 5.0,
    end_wait: bool = False,
    warmup_timeout: Optional[float] = None,
) -> tuple[Any, Any, Any]:
    """A bridge with the CAN device's lifecycle and a camera, its ECU's end of
    the bus, and the camera's receiver.  With *end_wait*, the scenario_end
    steps wait for the ECU's EcuStatus(Ready=0) after putting it to sleep;
    with *warmup_timeout*, the warmup steps wait that long for its
    EcuDrive(Engaged=1)."""
    from autoware_carla_scenario.hils.bridge import HilsBridge

    can, camera = _mem(), _mem()
    document = _hils_config(can, dbc, runner={"listen": None}, clock=clock)
    document["lifecycle"]["scenario_start"][1]["timeout"] = ready_timeout
    if end_wait:
        document["lifecycle"]["scenario_end"].append(
            {"wait": "can", "name": "EcuStatus", "fields": {"Ready": 0}, "timeout": 5}
        )
    if warmup_timeout is not None:
        document["lifecycle"]["warmup"] = [
            {
                "wait": "can",
                "name": "EcuDrive",
                "fields": {"Engaged": 1},
                "timeout": warmup_timeout,
            }
        ]
    document["devices"]["camera"] = {
        "url": camera,
        "sensor": {"blueprint": "sensor.camera.rgb"},
    }
    ecu = hilspy.open(can, f"dbc:{dbc}")
    receiver = hilspy.open(camera)
    bridge = HilsBridge(parse_config(document), carla_module=_carla(world))
    bridge.connect()
    bridge.open_devices()
    return bridge, ecu, receiver


def _fire_while_the_ecu_wakes(
    world: _World, ecu: Any, device: Any, frames: int
) -> tuple[threading.Thread, List[int], List[BaseException]]:
    """The ECU's side of the scenario_start steps, on a thread: once woken
    (the bridge then waits for its EcuStatus), every listening sensor fires
    *frames* times, as CARLA's ticks would; then the ECU answers.  Returns the
    thread, the device's queue length after each firing, and what failed."""
    queued: List[int] = []
    failed: List[BaseException] = []

    def serve() -> None:
        try:
            deadline = time.monotonic() + 5.0
            while True:
                assert time.monotonic() < deadline, "the bridge sent no Wake(On=1)"
                message = ecu.recv(0.05)
                if (
                    message is not None
                    and message.name == "Wake"
                    and message["On"] == 1
                ):
                    break
            for i in range(frames):
                for sensor in list(world.sensors):
                    if sensor.callback is not None:
                        sensor.callback(_frame(b"STALE-FRAME-%04d" % i))
                queued.append(device._received.qsize())
            ecu.send("EcuStatus", {"Ready": 1})
        except BaseException as exc:  # noqa: BLE001 - reported by the test
            failed.append(exc)

    return _start(serve), queued, failed


@pytest.mark.parametrize("clock", ["simulation", "wall"])
def test_nothing_measured_while_the_scenario_start_steps_wait_is_sent(
    world: _World, dbc: Path, clock: str
) -> None:
    bridge, ecu, receiver = _sensor_bridge(world, dbc, clock)
    [device] = bridge._sensors
    try:
        ecu_side, _, failed = _fire_while_the_ecu_wakes(world, ecu, device, 50)
        bridge._begin(world.actors[0], "")
        ecu_side.join(5.0)
        assert not ecu_side.is_alive() and failed == []
        # The scenario is live: the sensor measures from now on.
        [sensor] = world.sensors
        assert sensor.callback is not None
        sensor.callback(_frame(b"LIVE-FRAME-00001"))
        world.tick()
        assert bridge.step()
        frame = receiver.recv(2.0)
        assert frame is not None and frame.data == b"LIVE-FRAME-00001"
        assert _drain(receiver) == []
    finally:
        bridge.close()
        ecu.close()
        receiver.close()


def test_the_scenario_start_steps_waiting_queue_no_measurement(
    world: _World, dbc: Path
) -> None:
    bridge, ecu, receiver = _sensor_bridge(world, dbc, "simulation")
    [device] = bridge._sensors
    try:
        ecu_side, queued, failed = _fire_while_the_ecu_wakes(world, ecu, device, 500)
        bridge._begin(world.actors[0], "")
        ecu_side.join(5.0)
        assert not ecu_side.is_alive() and failed == []
        assert len(queued) == 500
        assert max(queued) == 0
        assert device._received.qsize() == 0
        assert device.attached
    finally:
        bridge.close()
        ecu.close()
        receiver.close()


def test_the_scenario_end_steps_waiting_queue_no_measurement(
    world: _World, dbc: Path
) -> None:
    bridge, ecu, receiver = _sensor_bridge(world, dbc, "simulation", end_wait=True)
    [device] = bridge._sensors
    queued: List[int] = []
    failed: List[BaseException] = []

    def put_to_sleep() -> None:
        # The ECU's side of the scenario_end steps: once put to sleep (the
        # bridge then waits for its EcuStatus), every sensor still listening
        # fires, as CARLA's ticks would while the runner cleans up.
        try:
            deadline = time.monotonic() + 5.0
            while True:
                assert time.monotonic() < deadline, "the bridge sent no Wake(On=0)"
                message = ecu.recv(0.05)
                if (
                    message is not None
                    and message.name == "Wake"
                    and message["On"] == 0
                ):
                    break
            for i in range(200):
                for sensor in list(world.sensors):
                    if sensor.callback is not None:
                        sensor.callback(_frame(b"ENDED-FRAME-%04d" % i))
                queued.append(device._received.qsize())
            ecu.send("EcuStatus", {"Ready": 0})
        except BaseException as exc:  # noqa: BLE001 - reported by the test
            failed.append(exc)

    try:
        ecu_side, _, start_failed = _fire_while_the_ecu_wakes(world, ecu, device, 0)
        bridge._begin(world.actors[0], "")
        ecu_side.join(5.0)
        assert not ecu_side.is_alive() and start_failed == []
        assert device.attached
        end_side = _start(put_to_sleep)
        bridge._finish()
        end_side.join(5.0)
        assert not end_side.is_alive() and failed == []
        assert len(queued) == 200
        assert max(queued) == 0
        assert not device.attached
        world.tick()
        bridge.step()
        assert _drain(receiver) == []
    finally:
        bridge.close()
        ecu.close()
        receiver.close()


def test_the_warmup_steps_wait_with_the_sensors_streaming(
    world: _World, dbc: Path
) -> None:
    """The ECU gets ready to drive on what the sensors measure: the warmup
    steps run with them attached and the world followed, and _begin returns
    (the run's ``ready``) only once the ECU says so."""
    bridge, ecu, receiver = _sensor_bridge(world, dbc, "simulation", warmup_timeout=5.0)
    [device] = bridge._sensors
    seen: List[Any] = []
    failed: List[BaseException] = []

    def drive() -> None:
        try:
            assert _until(
                lambda: bool(world.sensors) and world.sensors[0].callback is not None
            )
            callback = world.sensors[0].callback
            assert callback is not None
            # A frame measured during the warm-up reaches the ECU ...
            callback(_frame(b"WARMUP-FRAME-001"))
            frame = None
            while frame is None:
                world.tick()
                frame = receiver.recv(0.05)
            seen.append(frame.data)
            # ... and only then does the ECU say it is ready to drive.
            ecu.send("EcuDrive", {"Engaged": 1})
        except BaseException as exc:  # noqa: BLE001 - reported by the test
            failed.append(exc)

    try:
        wake, _, wake_failed = _fire_while_the_ecu_wakes(world, ecu, device, 0)
        driver = _start(drive)
        bridge._begin(world.actors[0], "")
        for thread in (wake, driver):
            thread.join(5.0)
            assert not thread.is_alive()
        assert wake_failed == [] and failed == []
        assert seen == [b"WARMUP-FRAME-001"]
        assert bridge.active
    finally:
        bridge.close()
        ecu.close()
        receiver.close()


def test_a_warmup_step_that_times_out_fails_the_start(world: _World, dbc: Path) -> None:
    from autoware_carla_scenario.hils.bridge import HilsStepError

    bridge, ecu, receiver = _sensor_bridge(world, dbc, "simulation", warmup_timeout=0.1)
    try:
        ecu_side, _, failed = _fire_while_the_ecu_wakes(
            world, ecu, bridge._sensors[0], 0
        )
        with pytest.raises(HilsStepError, match="warmup: can sent no EcuDrive"):
            bridge._begin(world.actors[0], "")
        ecu_side.join(5.0)
        assert failed == []
        assert bridge._sensors[0].attached
    finally:
        bridge.close()
        ecu.close()
        receiver.close()


def test_a_scenario_that_ends_during_the_warmup_stops_waiting(
    world: _World, dbc: Path
) -> None:
    """The ego going away while the warmup steps wait ends the scenario, and
    the wait with it, rather than the bridge waiting out the step."""
    from autoware_carla_scenario.hils.bridge import HilsStepError

    bridge, ecu, receiver = _sensor_bridge(
        world, dbc, "simulation", warmup_timeout=30.0
    )
    [device] = bridge._sensors

    def ego_goes() -> None:
        assert _until(lambda: device.attached)
        world.actors[0].is_alive = False
        world.tick()

    try:
        wake, _, failed = _fire_while_the_ecu_wakes(world, ecu, device, 0)
        gone = _start(ego_goes)
        started = time.monotonic()
        with pytest.raises(HilsStepError, match="warmup: the scenario ended"):
            bridge._begin(world.actors[0], "")
        assert time.monotonic() - started < 5.0
        wake.join(5.0)
        gone.join(5.0)
        assert failed == []
        assert not bridge.active
    finally:
        bridge.close()
        ecu.close()
        receiver.close()


def test_a_failed_scenario_start_step_still_attaches_the_sensors(
    world: _World, dbc: Path
) -> None:
    from autoware_carla_scenario.hils.bridge import HilsStepError

    bridge, ecu, receiver = _sensor_bridge(world, dbc, "simulation", 0.05)
    [device] = bridge._sensors
    try:
        # The ECU never answers: the run fails, the scenario runs on.
        with pytest.raises(HilsStepError):
            bridge._begin(world.actors[0], "")
        assert bridge.active and device.attached
        [sensor] = world.sensors
        assert sensor.callback is not None
        sensor.callback(_frame(b"LIVE-FRAME-00001"))
        world.tick()
        assert bridge.step()
        assert [m.data for m in _drain(receiver)] == [b"LIVE-FRAME-00001"]
    finally:
        bridge.close()
        ecu.close()
        receiver.close()


def test_a_failing_startup_step_stops_the_bridge(world: _World, dbc: Path) -> None:
    from autoware_carla_scenario.hils.bridge import HilsBridge, HilsStepError

    document = _hils_config(_mem(), dbc)
    document["lifecycle"]["startup"] = [
        {"wait": "can", "name": "EcuStatus", "timeout": 0.05}
    ]
    bridge = HilsBridge(parse_config(document), carla_module=_carla(world))
    try:
        with pytest.raises(HilsStepError, match="startup: can sent no EcuStatus"):
            bridge.run()
    finally:
        bridge.close()


def test_a_stop_ends_a_long_startup_step_and_still_shuts_down(
    world: _World, dbc: Path
) -> None:
    """A SIGTERM during a startup step does not wait it out: run() returns at
    once, without reaching CARLA, and close() still sends the shutdown steps
    whole (#2277)."""
    from autoware_carla_scenario.hils.bridge import HilsBridge

    url = _mem()
    ecu = _Ecu(url, dbc)
    document = _hils_config(url, dbc)
    document["lifecycle"]["startup"] = [{"sleep": 30.0}]
    document["lifecycle"]["shutdown"] = [
        {"sleep": 0.05},
        {"send": "can", "id": 0x7FF, "data": "DE AD"},
    ]
    bridge = HilsBridge(parse_config(document), carla_module=_carla(world))
    threading.Timer(0.2, bridge.stop).start()
    start = time.monotonic()
    try:
        bridge.run()
        assert time.monotonic() - start < 2.0
        assert bridge._world is None
    finally:
        bridge.close()
    assert _until(lambda: 0x7FF in ecu.names())
    ecu.close()


@pytest.mark.parametrize("phase", ["scenario_start", "scenario_end"])
def test_a_stop_ends_a_waiting_scenario_step(
    world: _World, dbc: Path, phase: str
) -> None:
    """A wait in a scenario's steps ends once the bridge stops; in
    scenario_end the sends after it still go (#2277)."""
    from autoware_carla_scenario.hils.bridge import HilsStepError

    url = _mem()
    ecu = _Ecu(url, dbc, answers=False)
    document = _hils_config(url, dbc)
    wait = {"wait": "can", "name": "EcuStatus", "timeout": 30}
    if phase == "scenario_start":
        document["lifecycle"]["scenario_start"] = [wait]
    else:
        document["lifecycle"]["scenario_start"] = []
        document["lifecycle"]["scenario_end"] = [
            wait,
            {"send": "can", "name": "Wake", "fields": {"On": 0}},
        ]
    bridge = _bridge(document, world)
    try:
        if phase == "scenario_end":
            bridge._begin(world.actors[0], "t")
        threading.Timer(0.2, bridge.stop).start()
        start = time.monotonic()
        if phase == "scenario_start":
            with pytest.raises(
                HilsStepError, match="scenario_start: the bridge is stopping"
            ):
                bridge._begin(world.actors[0], "t")
        else:
            bridge._finish()
            assert _until(lambda: ("Wake", {"On": 0}) in ecu.names())
        assert time.monotonic() - start < 2.0
    finally:
        bridge.close()
        ecu.close()


def test_a_busy_runner_port_fails_before_the_ecus_hear_anything(
    dbc: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """runner.listen is taken before the startup steps: a port in use ends
    scenario-hils with one line and status 1, and neither the startup nor the
    shutdown steps reach the ECUs (#2277)."""
    import socket

    import yaml

    url = _mem()
    ecu = _Ecu(url, dbc)
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        document = _hils_config(url, dbc)
        document["runner"]["listen"] = f"127.0.0.1:{port}"
        path = tmp_path / "hils.yaml"
        path.write_text(yaml.safe_dump(document))
        try:
            assert main([str(path)]) == 1
        finally:
            time.sleep(0.2)
            ecu.close()
    err = capsys.readouterr().err
    assert err.startswith(f"scenario-hils: runner.listen 127.0.0.1:{port}: ")
    assert len(err.strip().splitlines()) == 1
    assert "Traceback" not in err
    assert ecu.received == []


def test_a_wait_counts_a_match_followed_by_other_messages(dbc: Path) -> None:
    """A wait is satisfied by any matching message since its phase began, not
    only the newest of its name: a one-message Ready=1 pulse followed by
    Ready=0 still counts (#2277)."""
    import queue

    from autoware_carla_scenario.hils.bridge import _HISTORY, _Receiver
    from autoware_carla_scenario.hils.config import DeviceSpec

    class Channel:
        def __init__(self) -> None:
            self.queue: "queue.Queue[Any]" = queue.Queue()

        def recv(self, timeout: float) -> Any:
            try:
                return self.queue.get(timeout=timeout)
            except queue.Empty:
                return None

    def status(ready: int) -> Any:
        return types.SimpleNamespace(name="EcuStatus", fields={"Ready": ready})

    spec = DeviceSpec(name="can", url="mem://x")
    for patterns in ((), [("EcuStatus", {"Ready": 1})]):
        channel = Channel()
        since = time.monotonic()
        receiver = _Receiver(
            spec,
            channel,  # type: ignore[arg-type]
            lambda s, m: None,
            patterns,
        )
        try:
            channel.queue.put(status(1))
            # Past the history kept of a name: only a pattern the receiver was
            # told of is followed through any number of messages.
            more = 3 if not patterns else _HISTORY + 10
            for _ in range(more):
                channel.queue.put(status(0))
            assert _until(lambda: channel.queue.empty())
            time.sleep(0.05)
            assert receiver.seen("EcuStatus", {"Ready": 1}, since)
            assert receiver.seen("EcuStatus", {"Ready": 0}, since)
            assert not receiver.seen("EcuStatus", {"Ready": 1}, time.monotonic())
            assert not receiver.seen("EcuDrive", {}, since)
            assert len(receiver._history["EcuStatus"]) <= _HISTORY
        finally:
            receiver.close()


def test_a_communication_loss_stops_its_data_while_it_runs(
    world: _World, dbc: Path
) -> None:
    """CommunicationLossAction through the run's entity: the bridge stops the
    data named, each way, for as long as the action runs."""
    from autoware_carla_scenario.actions import CommunicationLossAction
    from autoware_carla_scenario.entity.hils_entity import HilsEgoConfig, HilsEgoEntity
    from autoware_carla_scenario.entity.registry import (
        register_entity,
        unregister_entity,
    )
    from autoware_carla_scenario.hils.bridge import HilsBridge

    url = _mem()
    ecu = _Ecu(url, dbc)
    bridge = HilsBridge(
        parse_config(_hils_config(url, dbc)), carla_module=_carla(world)
    )
    thread = threading.Thread(target=bridge.run, daemon=True)
    thread.start()
    try:
        assert _until(lambda: bridge.link_address is not None)
        host, port = bridge.link_address  # type: ignore[misc]
        entity = HilsEgoEntity(
            HilsEgoConfig(host=host, port=port, ready_timeout_s=5.0, stale_s=0.2)
        )
        ego: _Ego = world.actors[0]
        entity._vehicle = ego  # type: ignore[assignment]
        register_entity("Ego", entity)
        entity.on_scenario_start(world)  # type: ignore[arg-type]
        tick = lambda: entity.on_tick(world, 0.0)  # type: ignore[arg-type]  # noqa: E731
        assert _until(lambda: (tick(), entity.is_initialized)[1], world)
        channel = bridge._channels["can"]

        def speeds() -> int:
            return sum(1 for m in ecu.received if m.name == "VehicleSpeed")

        # VehicleSpeed to the ECU stops; the ECU's commands still arrive.
        ecu.control = {"Throttle": 40.0, "Steer": 0.0}
        assert _until(lambda: (tick(), entity.command is not None)[1], world)
        speed_loss = CommunicationLossAction(
            "can", messages=["VehicleSpeed"], direction="to_ecu", label="speed_loss"
        )
        speed_loss.tick(world, 1.0)  # type: ignore[arg-type]
        assert speed_loss.cutting
        assert _until(lambda: channel.disconnected("send"), world)
        assert not channel.disconnected("recv")
        before = _settled(speeds)
        for _ in range(5):
            world.tick()
            time.sleep(0.02)
            tick()
        assert speeds() == before
        # Polled: stale after 0.2 s, the ego needs a command read that recently.
        assert _until(
            lambda: (tick(), ego.controls[-1].throttle == pytest.approx(0.4))[1],
            world,
        )

        # Everything from the ECU, for 0.5 s: its command goes stale and the
        # ego brakes, then the commands come back.
        command_loss = CommunicationLossAction(direction="from_ecu", duration=0.5)
        command_loss.tick(world, 2.0)  # type: ignore[arg-type]
        assert _until(lambda: channel.disconnected("recv"), world)
        # Polled, not slept: the entity times a command from the tick that
        # reads it off the link, so one the bridge forwarded before the cut
        # took effect is fresh on the first tick after it, however long ago
        # the cut started.
        assert _until(lambda: (tick(), ego.controls[-1].brake == 1.0)[1], world)
        command_loss.tick(world, 2.3)  # type: ignore[arg-type]
        assert command_loss.cutting
        command_loss.tick(world, 2.5)  # type: ignore[arg-type]
        assert not command_loss.cutting
        assert _until(lambda: not channel.disconnected("recv"), world)
        assert _until(
            lambda: (tick(), ego.controls[-1].throttle == pytest.approx(0.4))[1],
            world,
        )
        # The first one still runs, with no end: VehicleSpeed is still stopped.
        assert channel.disconnected("send") and speeds() == before

        # The scenario's end carries everything again.
        entity.on_scenario_end(world)  # type: ignore[arg-type]
        assert not bridge.active and not channel.disconnected()
        speed_loss.close()
        ecu.control = None
    finally:
        unregister_entity("Ego")
        bridge.stop()
        thread.join(timeout=5.0)
        bridge.close()
        ecu.close()


def test_the_bridge_stops_what_its_cuts_name_together(world: _World, dbc: Path) -> None:
    from autoware_carla_scenario.hils.bridge import HilsBridge

    url = _mem()
    ecu = _Ecu(url, dbc, answers=False)
    document = _hils_config(url, dbc, runner={"listen": None})
    document["lifecycle"] = {
        "scenario_end": [{"send": "can", "name": "Wake", "fields": {"On": 0}}]
    }
    bridge = HilsBridge(parse_config(document), carla_module=_carla(world))
    bridge.startup()
    bridge.connect()
    try:
        with pytest.raises(ValueError, match="no scenario runs"):
            bridge.disconnect("x")
        world.tick()
        assert bridge.step(0.5) and bridge.active
        with pytest.raises(ValueError, match="no device 'nope'; the devices are can"):
            bridge.disconnect("x", "nope")
        with pytest.raises(ValueError, match="direction must be one of"):
            bridge.disconnect("x", direction="send")
        channel = bridge._channels["can"]

        def arrives(expected: set[str]) -> bool:
            """Whether what of VehicleSpeed (periodic) and Wake (sent now)
            reaches the ECU is *expected*: polled, as on a loaded host the
            ECU's thread can take longer than the 0.1 s to pick it up."""
            ecu.received.clear()
            channel.send("Wake", {"On": 1})
            for _ in range(3):
                world.tick()
                bridge.step(0.5)
            time.sleep(0.1)
            return _until(lambda: {m.name for m in ecu.received} == expected)

        assert arrives({"VehicleSpeed", "Wake"})
        bridge.disconnect("a", "can", ["VehicleSpeed"], "to_ecu")
        bridge.disconnect("b", None, ["Wake"], "to_ecu")
        assert arrives(set())
        bridge.reconnect("a")
        assert arrives({"VehicleSpeed"})
        bridge.disconnect("c", "can")  # everything, both ways
        assert arrives(set()) and channel.disconnected("recv")
        bridge.reconnect("c")
        bridge.reconnect("unknown")
        assert arrives({"VehicleSpeed"}) and not channel.disconnected("recv")
        # A cut naming no message is refused, and leaves the others as they are.
        with pytest.raises(ValueError, match="messages names none"):
            bridge.disconnect("e", "can", [])
        assert set(bridge._cuts) == {"b"}
        # The scenario's end carries everything again, before its steps: the
        # ECU hears Wake(On=0) although everything was stopped.
        bridge.disconnect("d")
        ecu.received.clear()
        world.actors[0].is_alive = False
        world.tick()
        bridge.step(0.5)
        assert not bridge.active and not channel.disconnected()
        assert _until(lambda: ("Wake", {"On": 0}) in ecu.names())
    finally:
        bridge.close()
        ecu.close()


# -- the run's entity, against a scripted bridge -----------------------------------


class _ScriptedBridge:
    """Accepts *runs* runs in turn, greets each, and answers its ``start`` with
    *answers*."""

    def __init__(
        self, answers: List[dict[str, Any]], protocol: int = 1, runs: int = 1
    ) -> None:
        import socket

        from autoware_carla_scenario.hils.protocol import LineReader, encode

        self.server = socket.create_server(("127.0.0.1", 0))
        self.port = self.server.getsockname()[1]
        self.received: List[dict[str, Any]] = []
        self._answers = answers
        self._protocol = protocol
        self._encode = encode
        self._reader_type = LineReader
        self.conn: Optional[Any] = None
        self._runs = runs
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        for _ in range(self._runs):
            conn, _ = self.server.accept()
            self.conn = conn
            conn.sendall(self._encode({"type": "hello", "protocol": self._protocol}))
            reader = self._reader_type(conn)
            while not reader.closed:
                for message in reader.read(timeout=0.05):
                    self.received.append(message)
                    if message["type"] == "start":
                        for answer in self._answers:
                            conn.sendall(self._encode(answer))
                    elif message["type"] == "end":
                        conn.sendall(self._encode({"type": "ended"}))

    def send(self, message: dict[str, Any]) -> None:
        assert self.conn is not None
        self.conn.sendall(self._encode(message))


def _entity(port: int, **config: Any) -> Any:
    from autoware_carla_scenario.entity.hils_entity import HilsEgoConfig, HilsEgoEntity

    entity = HilsEgoEntity(HilsEgoConfig(host="127.0.0.1", port=port, **config))
    entity._vehicle = _Ego(1)  # type: ignore[assignment]
    entity.on_scenario_start(None)  # type: ignore[arg-type]
    return entity


def _ticked(entity: Any, condition: Callable[[], bool]) -> bool:
    return _until(lambda: (entity.on_tick(None, 0.0), condition())[1])


def test_an_unreachable_bridge_ends_the_run() -> None:
    import socket

    with socket.create_server(("127.0.0.1", 0)) as probe:
        port = probe.getsockname()[1]
    entity = _entity(port, connect_timeout_s=0.5)
    assert entity.termination_requested
    assert "cannot be reached" in entity.termination_reason


def test_another_protocol_ends_the_run() -> None:
    entity = _entity(_ScriptedBridge([], protocol=99).port)
    assert "speaks protocol 99" in entity.termination_reason


def test_a_bridge_error_or_silence_ends_the_run() -> None:
    entity = _entity(_ScriptedBridge([{"type": "error", "message": "boom"}]).port)
    assert _ticked(entity, lambda: entity.termination_requested)
    assert entity.termination_reason == "The HILS bridge: boom"
    silent = _entity(_ScriptedBridge([]).port, ready_timeout_s=0.05)
    assert _ticked(silent, lambda: silent.termination_requested)
    assert "did not initialize the ECUs within" in silent.termination_reason


def _embedded_entity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    lifecycle: Dict[str, Any],
    **config: Any,
) -> Tuple[Any, _World]:
    """An entity whose run serves a bridge of its own (``hils.config``) on a
    ``mem://`` device, started on a fake world."""
    import autoware_carla_scenario.hils.embedded as embedded
    from autoware_carla_scenario.entity.hils_entity import HilsEgoConfig, HilsEgoEntity

    path = tmp_path / "hils.yaml"
    document = {
        "devices": {"dev": {"url": _mem(), "codec": "raw"}},
        "lifecycle": lifecycle,
    }
    path.write_text(json.dumps(document))  # JSON is YAML.
    world = _World()
    ego = _Ego(7)
    world.actors.append(ego)
    module = _carla(world)
    link = embedded.EmbeddedLink
    monkeypatch.setattr(
        embedded, "EmbeddedLink", lambda c, record=None: link(c, record, module)
    )
    entity = HilsEgoEntity(HilsEgoConfig(config=str(path), **config), "t")
    entity._vehicle = ego  # type: ignore[assignment]
    entity.on_scenario_start(world)  # type: ignore[arg-type]
    return entity, world


@pytest.mark.parametrize(("ready_timeout_s", "ready"), [(6.0, False), (11.0, True)])
def test_the_embedded_ready_timeout_counts_the_scenario_start_steps(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    ready_timeout_s: float,
    ready: bool,
) -> None:
    """With ``hils.config`` the scenario_start steps run inside the run's
    ``start``: ready_timeout_s counts them, with the warmup's (#4582)."""
    entity, world = _embedded_entity(
        monkeypatch,
        tmp_path,
        {"scenario_start": [{"sleep": 5.0}], "warmup": [{"sleep": 5.0}]},
        ready_timeout_s=ready_timeout_s,
    )
    try:
        for _ in range(400):
            world.tick()
            entity.on_tick(world, 0.0)
            if entity.is_initialized or entity.termination_requested:
                break
        assert entity.is_initialized is ready
        if not ready:
            assert entity.termination_reason == (
                "The HILS bridge did not initialize the ECUs within 6 s"
            )
    finally:
        entity.on_scenario_end(world)
        entity._close()


@pytest.mark.parametrize(("end_timeout_s", "overran"), [(1.0, True), (30.0, False)])
def test_the_embedded_end_timeout_bounds_the_scenario_end_steps(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    end_timeout_s: float,
    overran: bool,
) -> None:
    """With ``hils.config`` the scenario_end steps run inside the run's
    ``end``: end_timeout_s stops them, in simulated time, and the run warns as
    it does when a resident bridge does not answer ``ended`` in time; a send
    after it still goes (#4582)."""
    entity, world = _embedded_entity(
        monkeypatch,
        tmp_path,
        {
            "scenario_end": [
                {"sleep": 10.0},
                {"send": "dev", "data": "01", "id": 5},
                {"sleep": 1.0},
            ]
        },
        end_timeout_s=end_timeout_s,
    )
    world.tick()
    entity.on_tick(world, 0.0)
    assert entity.is_initialized
    bridge = entity._embedded.bridge
    receiver = hilspy.open(bridge.config.devices[0].url, "raw")
    try:
        began = bridge.now
        with caplog.at_level(logging.INFO):
            entity.on_scenario_end(world)
        took = bridge.now - began
        assert [m.id for m in _drain(receiver)] == [5]
    finally:
        entity._close()
        receiver.close()
    warned = "The HILS bridge did not finalize the ECUs within 1 s" in caplog.text
    assert warned is overran
    assert ("The HILS bridge finalized the ECUs" in caplog.text) is not overran
    assert took == pytest.approx(end_timeout_s if overran else 11.0, abs=0.02)


@pytest.mark.parametrize("on_stale", ["brake", "hold"])
def test_a_stale_command_brakes_or_holds(on_stale: str) -> None:
    command = {"type": "command", "mode": "control", "throttle": 0.6, "gear": 3}
    bridge = _ScriptedBridge([{"type": "ready"}, command])
    # A long stale_s keeps the command fresh however slow the machine is; it
    # goes stale only when the test ages it (#1841).
    stale_s = 60.0
    entity = _entity(bridge.port, stale_s=stale_s, on_stale=on_stale)
    ego = entity.actor
    assert _ticked(entity, lambda: entity.command is not None)
    assert entity.is_initialized
    entity.on_tick(None, 0.0)
    assert ego.controls[-1].throttle == pytest.approx(0.6)
    assert ego.controls[-1].brake == 0.0
    assert ego.controls[-1].gear == 3
    assert not entity._stale
    # Age the command past stale_s without waiting for the wall clock.
    entity._command_at -= stale_s + 1.0
    entity.on_tick(None, 0.0)
    assert entity._stale
    if on_stale == "brake":
        assert ego.controls[-1].brake == 1.0
        assert ego.controls[-1].throttle == 0.0
    else:
        assert ego.controls[-1].throttle == pytest.approx(0.6)
        assert ego.controls[-1].brake == 0.0
    bridge.send(command)
    assert _ticked(
        entity,
        lambda: not entity._stale and ego.controls[-1].throttle == pytest.approx(0.6),
    )
    entity.on_scenario_end(None)
    assert [m["type"] for m in bridge.received] == ["start", "end"]
    assert bridge.received[0]["ego_id"] == 1


def test_a_retry_numbers_its_cuts_afresh_and_waits_for_a_command() -> None:
    # A retried scenario reuses the entity (#672): the bridge restored the
    # previous attempt's cuts, and its command does not drive this one.
    command = {"type": "command", "mode": "control", "throttle": 0.6, "gear": 3}
    bridge = _ScriptedBridge([{"type": "ready"}, command], runs=2)
    entity = _entity(bridge.port)
    assert _ticked(entity, lambda: entity.command is not None)
    assert entity.disconnect("can") == "1"
    entity.on_scenario_end(None)

    entity.on_scenario_start(None)  # type: ignore[arg-type]

    assert entity.command is None
    assert not entity.is_initialized
    assert entity.disconnect("can") == "1"
    entity.on_scenario_end(None)


def test_one_message_name_is_cut_as_one() -> None:
    # Not as its letters, which stop nothing (#4474).
    bridge = _ScriptedBridge([{"type": "ready"}])
    entity = _entity(bridge.port)
    assert _ticked(entity, lambda: entity.is_initialized)
    assert entity.disconnect("can", "VehicleSpeed") == "1"
    assert entity.disconnect("can", ["VehicleSpeed", "Wake"]) == "2"
    assert _until(lambda: sum(m["type"] == "disconnect" for m in bridge.received) == 2)
    cuts = [m for m in bridge.received if m["type"] == "disconnect"]
    assert [m["messages"] for m in cuts] == [["VehicleSpeed"], ["VehicleSpeed", "Wake"]]
    entity.on_scenario_end(None)


def test_an_ackermann_command_drives_carlas_controller() -> None:
    command = {"type": "command", "mode": "ackermann", "steer": 0.1, "speed": 5.0}
    entity = _entity(_ScriptedBridge([{"type": "ready"}, command]).port)
    assert _ticked(entity, lambda: entity.command is not None)
    entity.on_tick(None, 0.0)
    control = entity.actor.controls[-1]
    assert (control.steer, control.speed) == (pytest.approx(0.1), pytest.approx(5.0))


def _applied(entity: Any, vehicle: StickyControlVehicle, command: Any) -> None:
    """Apply *command* (``None``, or a ``(mode, fields)``), fresh, to *vehicle*."""
    entity._command = command
    entity._command_at = time.monotonic()
    entity._apply(vehicle)


@pytest.mark.parametrize(
    ("backend", "sign"), [("carla", 1), ("mini_carla", -1), ("in_process", -1)]
)
def test_an_ackermann_steer_is_converted_to_the_configured_servers_sense(
    backend: str, sign: int
) -> None:
    # The ECUs' steer is positive right, as UE CARLA's; mini-carla's
    # Ackermann steer is positive left (#4120).
    from unittest.mock import MagicMock

    from autoware_carla_scenario.entity.hils_entity import HilsEgoEntity

    entity = HilsEgoEntity(server_backend=backend)
    vehicle = MagicMock()
    _applied(entity, vehicle, ("ackermann", {"steer": 0.1, "speed": 5.0}))
    control = vehicle.apply_ackermann_control.call_args.args[0]
    assert (control.steer, control.speed) == (
        pytest.approx(sign * 0.1),
        pytest.approx(5.0),
    )


def test_an_ackermann_steer_follows_the_connected_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import MagicMock

    from autoware_carla_scenario import carla_release
    from autoware_carla_scenario.entity.hils_entity import HilsEgoEntity

    entity = HilsEgoEntity()
    monkeypatch.setattr(carla_release, "_server_version", None)
    carla_release.note_server_version(carla_release.MINI_CARLA_VERSION_TAG)
    vehicle = MagicMock()
    _applied(entity, vehicle, ("ackermann", {"steer": 0.1}))
    assert vehicle.apply_ackermann_control.call_args.args[0].steer == pytest.approx(
        -0.1
    )


def test_a_stale_brake_after_an_ackermann_command_reaches_carla() -> None:
    # CARLA's client drops a vehicle control equal to the last one it sent
    # through the handle, and an Ackermann control does not change what it
    # sent: the stale brake equals the brake before the first command (#3868).
    from autoware_carla_scenario.entity.hils_entity import HilsEgoConfig, HilsEgoEntity

    entity = HilsEgoEntity(HilsEgoConfig(stale_s=60.0, on_stale="brake"))
    vehicle = StickyControlVehicle()
    _applied(entity, vehicle, None)
    assert vehicle.braking()
    for _ in range(2):
        _applied(entity, vehicle, ("ackermann", {"speed": 5.0}))
        assert vehicle.ackermann_active
        entity._command_at -= 61.0
        entity._apply(vehicle)
        assert vehicle.braking()


def test_a_control_equal_to_the_one_before_an_ackermann_command_reaches_carla() -> None:
    from autoware_carla_scenario.entity.hils_entity import HilsEgoEntity

    entity = HilsEgoEntity()
    vehicle = StickyControlVehicle()
    control = ("control", {"throttle": 0.6, "gear": 3.0})
    _applied(entity, vehicle, control)
    sent = vehicle.server_control
    _applied(entity, vehicle, ("ackermann", {"speed": 5.0}))
    _applied(entity, vehicle, control)
    assert not vehicle.ackermann_active
    assert vehicle.server_control == sent


def test_a_negative_ackermann_speed_reaches_carla_signed() -> None:
    """CARLA's Ackermann controller reverses for a negative target speed: an
    ECU's reverse is not turned into a stop."""
    command = {"type": "command", "mode": "ackermann", "speed": -2.5}
    entity = _entity(_ScriptedBridge([{"type": "ready"}, command]).port)
    assert _ticked(entity, lambda: entity.command is not None)
    entity.on_tick(None, 0.0)
    assert entity.actor.controls[-1].speed == pytest.approx(-2.5)


def test_the_runner_builds_the_hils_entity() -> None:
    from omegaconf import OmegaConf

    from autoware_carla_scenario.entity.hils_entity import HilsEgoEntity
    from autoware_carla_scenario.examples.run import build_ego_entity

    cfg = OmegaConf.create(
        {"ego": {"entity": "hils"}, "hils": {"port": 7800}, "scenario": {"name": "s"}}
    )
    entity = build_ego_entity(cfg)
    assert isinstance(entity, HilsEgoEntity)
    assert entity.config.port == 7800
    assert not entity._configured_mini_carla
    cfg.server = {"backend": "mini_carla"}
    entity = build_ego_entity(cfg)
    assert isinstance(entity, HilsEgoEntity)
    assert entity._configured_mini_carla
    with pytest.raises(ValueError, match="unknown hils setting"):
        build_ego_entity(
            OmegaConf.create({"ego": {"entity": "hils"}, "hils": {"prot": 1}})
        )


def test_the_communication_loss_action_asks_the_bridge() -> None:
    from autoware_carla_scenario.actions import CommunicationLossAction
    from autoware_carla_scenario.conditions import ElapsedTimeCondition
    from autoware_carla_scenario.entity.registry import (
        register_entity,
        unregister_entity,
    )

    with pytest.raises(ValueError, match="direction must be one of"):
        CommunicationLossAction(direction="send")
    with pytest.raises(ValueError, match="duration must be positive"):
        CommunicationLossAction(duration=0.0)
    for boolean in (True, False):  # True would read as 1 s (#2273).
        with pytest.raises(ValueError, match=rf"duration .*got {boolean!r}"):
            CommunicationLossAction(duration=boolean)
    action = CommunicationLossAction(
        "can",
        messages="VehicleSpeed, scan,VehicleSpeed",
        direction="from_ecu",
        until=ElapsedTimeCondition(5.0, label="later"),
    )
    assert (action.device, action.messages, action.direction, action.duration) == (
        "can",
        ("VehicleSpeed", "scan"),
        "from_ecu",
        None,
    )
    assert CommunicationLossAction("", messages=" ").messages is None
    assert CommunicationLossAction(messages=["scan"]).messages == ("scan",)
    # Registered for initialization, it runs on the tick loop: the bridge is
    # reached only once the ego has started.
    assert action.needs_tick_loop

    # Another ego: nothing to stop, and nothing breaks.
    CommunicationLossAction().tick(None, 0.0)  # type: ignore[arg-type]

    bridge = _ScriptedBridge([{"type": "ready"}])
    entity = _entity(bridge.port)
    register_entity("Ego", entity)
    try:
        action.tick(None, 1.0)  # type: ignore[arg-type]
        assert action.cutting
        everything = CommunicationLossAction()
        everything.tick(None, 1.0)  # type: ignore[arg-type]
        assert _until(lambda: len(bridge.received) == 3)
        cut, every = bridge.received[1:]
        assert {k: v for k, v in cut.items() if k != "id"} == {
            "type": "disconnect",
            "device": "can",
            "messages": ["VehicleSpeed", "scan"],
            "direction": "from_ecu",
        }
        assert every["device"] is None and every["messages"] is None
        assert cut["id"] != every["id"]
        # Running until its end condition fires: then the data comes back.
        action.tick(None, 3.0)  # type: ignore[arg-type]
        assert action.cutting
        action.tick(None, 5.0)  # type: ignore[arg-type]
        assert not action.cutting
        assert _until(lambda: len(bridge.received) == 4)
        assert bridge.received[3] == {"type": "reconnect", "id": cut["id"]}
        # The bridge refusing a cut ends the run.
        bridge.send({"type": "error", "message": "disconnect: no device 'can'"})
        assert _ticked(entity, lambda: entity.termination_requested)
        assert "no device 'can'" in entity.termination_reason
        assert entity.disconnect("can") is None
        everything.close()
        assert not everything.cutting
    finally:
        unregister_entity("Ego")


def test_a_repeating_communication_loss_says_another_ego_once_a_run(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An ego not driven through the bridge is said once a run, not on every
    firing of one that ends and fires again (#3470); the next run says it
    again."""
    from autoware_carla_scenario.actions import CommunicationLossAction

    action = CommunicationLossAction(duration=0.1, once=False)
    with caplog.at_level("WARNING"):
        for tick in range(10):
            action.tick(None, tick * 0.1)  # type: ignore[arg-type]
    assert caplog.text.count("not driven through the HILS") == 1
    caplog.clear()
    action.reset()
    with caplog.at_level("WARNING"):
        for tick in range(3):
            action.tick(None, tick * 0.1)  # type: ignore[arg-type]
    assert caplog.text.count("not driven through the HILS") == 1


# -- non-finite command fields (#730) ----------------------------------------------

_NON_FINITE = [math.nan, math.inf, -math.inf]


def _command_fields() -> List[tuple[str, str]]:
    from autoware_carla_scenario.hils.protocol import COMMAND_FIELDS

    return [(mode, key) for mode, fields in COMMAND_FIELDS.items() for key in fields]


def _finite_control(control: Any) -> None:
    for name in (
        "throttle",
        "brake",
        "steer",
        "steer_speed",
        "speed",
        "acceleration",
        "jerk",
        "gear",
    ):
        value = getattr(control, name, None)
        if value is not None:
            assert math.isfinite(value), (name, value)


@pytest.mark.parametrize("value", _NON_FINITE, ids=["nan", "inf", "-inf"])
@pytest.mark.parametrize("mode,key", _command_fields())
def test_a_non_finite_command_field_is_dropped_by_the_run(
    mode: str, key: str, value: float, caplog: pytest.LogCaptureFixture
) -> None:
    # A bridge (or any sender) writing NaN/Infinity must not reach CARLA as a
    # NaN control nor crash the tick (#730): the field counts as absent.
    other = (
        "steer" if key != "steer" else ("throttle" if mode == "control" else "speed")
    )
    command = {"type": "command", "mode": mode, key: value, other: 0.25}
    bridge = _ScriptedBridge([{"type": "ready"}, command, command])
    entity = _entity(bridge.port)
    with caplog.at_level("WARNING"):
        assert _ticked(entity, lambda: entity.command is not None)
        entity.on_tick(None, 0.0)
        bridge.send(command)
        time.sleep(0.05)
        entity.on_tick(None, 0.0)
    assert not entity.termination_requested, entity.termination_reason
    assert entity.command == (mode, {other: 0.25})
    control = entity.actor.controls[-1]
    _finite_control(control)
    assert getattr(control, other) == pytest.approx(0.25)
    dropped = [r for r in caplog.records if "non-finite" in r.getMessage()]
    assert len(dropped) == 1
    entity.on_scenario_end(None)


def test_a_huge_integer_command_field_is_dropped_by_the_run() -> None:
    # JSON integers are unbounded: float() of one overflows.
    command = {"type": "command", "mode": "control", "gear": 10**400, "throttle": 0.5}
    entity = _entity(_ScriptedBridge([{"type": "ready"}, command]).port)
    assert _ticked(entity, lambda: entity.command is not None)
    entity.on_tick(None, 0.0)
    assert not entity.termination_requested
    assert entity.command == ("control", {"throttle": 0.5})


@pytest.mark.parametrize("value", _NON_FINITE, ids=["nan", "inf", "-inf"])
@pytest.mark.parametrize("mode,key", _command_fields())
def test_a_non_finite_ecu_field_is_dropped_by_the_bridge(
    mode: str, key: str, value: float, caplog: pytest.LogCaptureFixture
) -> None:
    from autoware_carla_scenario.hils.config import InputSource, InputSpec

    spec = InputSpec(
        name="Command",
        command={key: InputSource(field="Raw"), "_ok": InputSource(field="Ok")},
    )
    with caplog.at_level("WARNING"):
        for _ in range(3):
            assert spec.values({"Raw": value, "Ok": 1.0}) == {"_ok": 1.0}
    dropped = [r for r in caplog.records if "non-finite" in r.getMessage()]
    assert len(dropped) == 1
    assert key in dropped[0].getMessage()


def test_a_scale_that_overflows_is_dropped_by_the_bridge() -> None:
    from autoware_carla_scenario.hils.config import InputSource, InputSpec

    def values(source: InputSource, raw: Any) -> dict[str, float]:
        return InputSpec(name="C", command={"x": source}).values({"Raw": raw})

    assert values(InputSource(field="Raw", scale=1e308), 10.0) == {}
    assert values(InputSource(field="Raw", scale=2.0), 10**400) == {}
    assert values(InputSource(field="Raw", scale=2.0), 1.5) == {"x": 3.0}


def test_the_bridge_forwards_no_non_finite_command(world: _World, dbc: Path) -> None:
    from autoware_carla_scenario.hils.bridge import HilsBridge
    from autoware_carla_scenario.hils.protocol import COMMAND_FIELDS

    document = _hils_config(_mem(), dbc, commands={"mode": "control"})
    bridge = HilsBridge(parse_config(document), carla_module=_carla(world))
    sent: List[dict[str, Any]] = []
    bridge._forwarding = True
    bridge._link = types.SimpleNamespace(send=sent.append)  # type: ignore[assignment]
    [spec] = bridge.config.devices
    [input_spec] = spec.inputs
    message = types.SimpleNamespace(
        name=input_spec.name, fields={"Throttle": 40.0, "Steer": math.nan}
    )
    bridge._on_input(spec, message)
    message.fields = {"Throttle": math.inf, "Steer": -0.25}
    bridge._on_input(spec, message)
    assert bridge.command == {"throttle": 0.4, "steer": -0.25}
    assert [set(m) - {"type", "mode"} for m in sent] == [
        {"throttle"},
        {"throttle", "steer"},
    ]
    assert all(
        set(m) - {"type", "mode"} <= set(COMMAND_FIELDS["control"]) for m in sent
    )
    assert all(
        math.isfinite(v)
        for m in sent
        for k, v in m.items()
        if k not in ("type", "mode")
    )


@pytest.mark.parametrize("value", [".nan", ".inf", "-.inf"])
def test_a_non_finite_input_constant_or_scale_is_refused(dbc: Path, value: str) -> None:
    import yaml

    number = yaml.safe_load(value)
    for command in (
        {"throttle": number},
        {"throttle": {"field": "Throttle", "scale": number}},
        {"throttle": {"field": "Throttle", "offset": number}},
    ):
        document = _hils_config(_mem(), dbc, commands={"mode": "control"})
        document["devices"]["can"]["inputs"][0]["command"] = command
        with pytest.raises(HilsConfigError, match="finite"):
            parse_config(document)


@pytest.mark.parametrize("value", [1e39, -1e39, 1e300])
def test_a_command_field_beyond_a_32_bit_float_is_dropped(value: float) -> None:
    # Finite, but CARLA's 32-bit float controls would make it an infinity.
    from autoware_carla_scenario.hils.config import InputSource, InputSpec

    command = {"type": "command", "mode": "ackermann", "speed": value, "steer": 0.1}
    bridge = _ScriptedBridge([{"type": "ready"}, command])
    entity = _entity(bridge.port)
    assert _ticked(entity, lambda: entity.command is not None)
    entity.on_tick(None, 0.0)
    assert entity.command == ("ackermann", {"steer": 0.1})
    _finite_control(entity.actor.controls[-1])
    entity.on_scenario_end(None)

    spec = InputSpec(name="Command", command={"speed": InputSource(field="Raw")})
    assert spec.values({"Raw": value}) == {}
    assert spec.values({"Raw": 3.0e38}) == {"speed": 3.0e38}


@pytest.mark.parametrize("gear", [1e30, -1e30, 2.0**63, 2**40])
def test_a_huge_finite_gear_does_not_raise_in_on_tick(gear: float) -> None:
    # int() of a huge float is a huge int, which CARLA's VehicleControl
    # refuses (SystemError/OverflowError) in on_tick: it is clamped instead.
    command = {"type": "command", "mode": "control", "gear": gear, "throttle": 0.5}
    entity = _entity(_ScriptedBridge([{"type": "ready"}, command]).port)
    assert _ticked(entity, lambda: entity.command is not None)
    entity.on_tick(None, 0.0)
    assert not entity.termination_requested
    control = entity.actor.controls[-1]
    assert control.gear == (2**31 - 1 if gear > 0 else -(2**31))
    assert control.throttle == pytest.approx(0.5)
    entity.on_scenario_end(None)


def test_a_scale_too_large_for_a_float_is_refused(dbc: Path) -> None:
    document = _hils_config(_mem(), dbc, commands={"mode": "control"})
    document["devices"]["can"]["inputs"][0]["command"] = {
        "throttle": {"field": "Throttle", "scale": 10**400}
    }
    with pytest.raises(HilsConfigError, match="float"):
        parse_config(document)


@pytest.mark.parametrize(
    "value", [10**400, -(10**400), 10**5000], ids=["huge", "-huge", "too-long"]
)
def test_a_constant_too_large_for_a_float_is_refused(dbc: Path, value: int) -> None:
    # float() ran before the check, raising a bare OverflowError (#1618).
    document = _hils_config(_mem(), dbc, commands={"mode": "control"})
    document["devices"]["can"]["inputs"][0]["command"] = {"throttle": value}
    with pytest.raises(
        HilsConfigError,
        match=r"inputs\[0\]\.command\.throttle: expected a number a float can hold",
    ):
        parse_config(document)


@pytest.mark.parametrize(("value", "constant"), [(True, 1.0), (False, 0.0), (1, 1.0)])
def test_a_bool_or_integer_constant_is_a_float(
    dbc: Path, value: Any, constant: float
) -> None:
    document = _hils_config(_mem(), dbc, commands={"mode": "control"})
    document["devices"]["can"]["inputs"][0]["command"] = {"throttle": value}
    source = parse_config(document).devices[0].inputs[0].command["throttle"]
    assert source.constant == constant
    assert type(source.constant) is float


def test_an_integer_too_long_for_text_is_refused_naming_the_key() -> None:
    # str() of an integer of more than sys.get_int_max_str_digits() digits
    # raises a bare ValueError (#1618).
    huge = 10**5000
    with pytest.raises(HilsConfigError, match=r"attributes\.channels: .*10\*\*5000"):
        parse_config(_lidar({"channels": huge}))


# -- forwarding the ECUs' commands from several receiving threads ------------------


def _two_device_bridge(world: _World, dbc: Path) -> Any:
    """A bridge forwarding commands, and two devices' inputs: the steering on
    one, the pedals on another, each received on a thread of its own."""
    from autoware_carla_scenario.hils.bridge import HilsBridge
    from autoware_carla_scenario.hils.config import InputSource, InputSpec

    document = _hils_config(_mem(), dbc, commands={"mode": "control"})
    bridge = HilsBridge(parse_config(document), carla_module=_carla(world))
    bridge._forwarding = True
    steering = types.SimpleNamespace(
        inputs=[InputSpec("Steer", {"steer": InputSource(field="S")})]
    )
    pedals = types.SimpleNamespace(
        inputs=[InputSpec("Pedal", {"throttle": InputSource(field="T")})]
    )
    return bridge, steering, pedals


def _fields(message: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in message.items() if k not in ("type", "mode")}


class _BlockingLink:
    """A link whose first send blocks until :attr:`release` is set (and then
    raises, with *fail*): that sender is preempted on a slow link."""

    def __init__(self, fail: bool = False) -> None:
        self.sent: List[dict[str, Any]] = []
        self.entered = threading.Event()
        self.release = threading.Event()
        self._fail = fail
        self._calls = 0
        self._lock = threading.Lock()

    def send(self, message: Any) -> bool:
        with self._lock:
            self._calls += 1
            first = self._calls == 1
        if first:
            self.entered.set()
            assert self.release.wait(5.0)
            if self._fail:
                raise OSError("the link broke")
        self.sent.append(dict(message))
        return True


def _start(target: Callable[[], None]) -> threading.Thread:
    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return thread


def test_the_last_command_forwarded_is_the_newest_merged(
    world: _World, dbc: Path
) -> None:
    bridge, steering, pedals = _two_device_bridge(world, dbc)
    link = _BlockingLink()
    bridge._link = link
    a = _start(
        lambda: bridge._on_input(
            steering, types.SimpleNamespace(name="Steer", fields={"S": 0.2})
        )
    )
    assert link.entered.wait(5.0)
    # A is sending; B merges its fields meanwhile and forwards them.
    b = _start(
        lambda: bridge._on_input(
            pedals, types.SimpleNamespace(name="Pedal", fields={"T": 0.8})
        )
    )
    assert _until(lambda: bridge.command == {"steer": 0.2, "throttle": 0.8})
    link.release.set()
    a.join(5.0)
    b.join(5.0)
    assert not a.is_alive() and not b.is_alive()
    assert link.sent, "nothing forwarded"
    assert _fields(link.sent[-1]) == {"steer": 0.2, "throttle": 0.8}
    assert link.sent[-1]["type"] == "command"
    assert link.sent[-1]["mode"] == "control"


def test_a_failed_forward_does_not_block_the_next(world: _World, dbc: Path) -> None:
    bridge, steering, pedals = _two_device_bridge(world, dbc)
    link = _BlockingLink(fail=True)
    bridge._link = link
    errors: List[BaseException] = []

    def first() -> None:
        try:
            bridge._on_input(
                steering, types.SimpleNamespace(name="Steer", fields={"S": 0.2})
            )
        except OSError as exc:
            errors.append(exc)

    a = _start(first)
    assert link.entered.wait(5.0)
    b = _start(
        lambda: bridge._on_input(
            pedals, types.SimpleNamespace(name="Pedal", fields={"T": 0.8})
        )
    )
    assert _until(lambda: bridge.command == {"steer": 0.2, "throttle": 0.8})
    link.release.set()
    a.join(5.0)
    b.join(5.0)
    assert not a.is_alive() and not b.is_alive()
    assert len(errors) == 1
    # The failed send's fields still reach the run, with the newer ones.
    assert [_fields(m) for m in link.sent] == [{"steer": 0.2, "throttle": 0.8}]
    # Nothing is left holding a lock: merging, reading and ending go on.
    bridge._on_input(steering, types.SimpleNamespace(name="Steer", fields={"S": 0.1}))
    assert _fields(link.sent[-1]) == {"steer": 0.1, "throttle": 0.8}
    assert bridge.command == {"steer": 0.1, "throttle": 0.8}


def test_forwarding_to_a_closed_link_does_not_block(world: _World, dbc: Path) -> None:
    import queue as queue_module

    from autoware_carla_scenario.hils.link import RunnerLink

    bridge, steering, pedals = _two_device_bridge(world, dbc)
    link = RunnerLink("127.0.0.1:0", queue_module.Queue())
    link.start()
    link.close()
    bridge._link = link
    done = threading.Event()

    def both() -> None:
        bridge._on_input(
            steering, types.SimpleNamespace(name="Steer", fields={"S": 0.2})
        )
        bridge._on_input(pedals, types.SimpleNamespace(name="Pedal", fields={"T": 0.8}))
        done.set()

    _start(both).join(5.0)
    assert done.is_set()
    assert bridge.command == {"steer": 0.2, "throttle": 0.8}


def test_a_single_device_forwards_every_command_in_order(
    world: _World, dbc: Path
) -> None:
    bridge, steering, _ = _two_device_bridge(world, dbc)
    sent: List[dict[str, Any]] = []
    bridge._link = types.SimpleNamespace(send=sent.append)
    for steer in (0.1, 0.2, 0.3):
        bridge._on_input(
            steering, types.SimpleNamespace(name="Steer", fields={"S": steer})
        )
    assert [_fields(m) for m in sent] == [{"steer": s} for s in (0.1, 0.2, 0.3)]
    # A message with none of the inputs forwards nothing.
    bridge._on_input(steering, types.SimpleNamespace(name="Other", fields={"S": 1}))
    assert len(sent) == 3


def test_forwarding_starts_with_the_newest_command_once(
    world: _World, dbc: Path
) -> None:
    bridge, steering, _ = _two_device_bridge(world, dbc)
    sent: List[dict[str, Any]] = []
    bridge._link = types.SimpleNamespace(send=sent.append)
    bridge._forwarding = False
    bridge._on_input(steering, types.SimpleNamespace(name="Steer", fields={"S": 0.2}))
    assert sent == []
    bridge._forward(start=True)
    assert [_fields(m) for m in sent] == [{"steer": 0.2}]
    bridge._forward()
    assert len(sent) == 1


def test_no_command_follows_ended(world: _World, dbc: Path) -> None:
    bridge, steering, _ = _two_device_bridge(world, dbc)
    link = _BlockingLink()
    bridge._link = link
    bridge._active = True
    # No device is open for the configuration's scenario_end steps.
    bridge._run_steps = lambda phase, strict: None
    a = _start(
        lambda: bridge._on_input(
            steering, types.SimpleNamespace(name="Steer", fields={"S": 0.2})
        )
    )
    assert link.entered.wait(5.0)
    # The run ends while the command is being sent: ``ended`` waits for it.
    ending = _start(lambda: bridge._handle(("end", {})))
    ending.join(0.2)
    link.release.set()
    a.join(5.0)
    ending.join(5.0)
    assert not a.is_alive() and not ending.is_alive()
    assert [m["type"] for m in link.sent] == ["command", "ended"]
    # A command merged after the end is not forwarded.
    bridge._on_input(steering, types.SimpleNamespace(name="Steer", fields={"S": 0.3}))
    assert [m["type"] for m in link.sent] == ["command", "ended"]


def test_a_scenario_starts_without_the_command_merged_before_it(
    world: _World, dbc: Path
) -> None:
    # A command merged between scenarios (a last one as an ECU powers down)
    # must not reach the next run at ``ready``: it would read as fresh, and be
    # held for the run with on_stale=hold (#2662).
    from autoware_carla_scenario.hils.config import InputSource, InputSpec

    document = _hils_config(_mem(), dbc, lifecycle={})
    bridge = _bridge(document, world)
    steering = types.SimpleNamespace(
        inputs=[InputSpec("Steer", {"steer": InputSource(field="S")})]
    )
    sent: List[dict[str, Any]] = []
    bridge._link = types.SimpleNamespace(send=sent.append, close=lambda: None)
    run_steps = bridge._run_steps
    during_warmup: List[float] = []

    def steps(phase: str, strict: bool) -> None:
        run_steps(phase, strict)
        for steer in during_warmup if phase == "warmup" else []:
            bridge._on_input(
                steering, types.SimpleNamespace(name="Steer", fields={"S": steer})
            )

    bridge._run_steps = steps
    try:
        bridge._on_input(
            steering, types.SimpleNamespace(name="Steer", fields={"S": 0.7})
        )
        bridge._handle(("start", {"ego_id": 1, "scenario": "one"}))
        assert [m["type"] for m in sent] == ["ready"]
        bridge._handle(("end", {}))
        bridge._on_input(
            steering, types.SimpleNamespace(name="Steer", fields={"S": 0.5})
        )
        assert bridge.command == {"steer": 0.5}
        sent.clear()
        bridge._handle(("start", {"ego_id": 1, "scenario": "two"}))
        assert [m["type"] for m in sent] == ["ready"]
        assert bridge.command == {}
        # What the ECUs send during the start and warmup goes out at ready.
        bridge._handle(("end", {}))
        bridge._on_input(
            steering, types.SimpleNamespace(name="Steer", fields={"S": 0.5})
        )
        during_warmup.extend([0.1, 0.2])
        sent.clear()
        bridge._handle(("start", {"ego_id": 1, "scenario": "three"}))
        assert [m["type"] for m in sent] == ["ready", "command"]
        assert _fields(sent[-1]) == {"steer": 0.2}
        bridge._handle(("end", {}))
    finally:
        bridge.close()


# -- a peer sending what is not a message (#1367) ----------------------------------


def test_a_line_reader_refuses_what_is_not_a_message_and_reads_on() -> None:
    import socket

    from autoware_carla_scenario.hils.protocol import LineReader

    a, b = socket.socketpair()
    with a, b:
        reader = LineReader(b)
        for bad in (b"[" * 100000, b"{nope", b"\xff\xfe", b"[1]", b'{"x": 1}'):
            a.sendall(bad + b"\n")
            with pytest.raises(ValueError, match="not a message"):
                reader.read(timeout=1.0)
        # The bad line is dropped; the next one still reads.
        a.sendall(b'{"type": "hello"}\n')
        assert reader.read(timeout=1.0) == [{"type": "hello"}]
        assert not reader.closed


def test_a_line_reader_takes_a_wait_longer_than_a_select_does() -> None:
    # epoll refuses a timeout past ~2.1e6 s with an OverflowError (#4474).
    import socket

    from autoware_carla_scenario.hils.protocol import LineReader

    a, b = socket.socketpair()
    with a, b:
        reader = LineReader(b)
        a.sendall(b'{"type": "hello"}\n')
        assert reader.read(timeout=1e7) == [{"type": "hello"}]


def test_a_line_reader_returns_the_messages_before_a_bad_line_first() -> None:
    import socket

    from autoware_carla_scenario.hils.protocol import LineReader

    a, b = socket.socketpair()
    with a, b:
        reader = LineReader(b)
        a.sendall(b'{"type":"x"}\n{"type":"y"}\nnotjson\n{"type":"z"}\n')
        assert reader.read(timeout=1.0) == [{"type": "x"}, {"type": "y"}]
        with pytest.raises(ValueError, match="not a message: b'notjson'"):
            reader.read(timeout=1.0)
        assert reader.read(timeout=1.0) == [{"type": "z"}]
        assert not reader.closed
        # A bad line first raises at once, as before.
        a.sendall(b'[1]\n{"type":"w"}\n')
        with pytest.raises(ValueError, match="not a message"):
            reader.read(timeout=1.0)
        assert reader.read(timeout=1.0) == [{"type": "w"}]


def test_a_line_reader_raises_a_held_back_refusal_before_it_is_closed() -> None:
    """A bad line and the peer closing in one chunk: the messages before it
    first, then its refusal, and only then closed -- a caller reading until
    closed still hears why."""
    import socket

    from autoware_carla_scenario.hils.protocol import LineReader

    a, b = socket.socketpair()
    with b:
        reader = LineReader(b)
        a.sendall(b'{"type":"ended"}\nnotjson\n')
        a.close()
        messages: List[Any] = []
        while not messages:
            messages = reader.read(timeout=1.0)
        assert messages == [{"type": "ended"}]
        assert not reader.closed
        with pytest.raises(ValueError, match="not a message: b'notjson'"):
            reader.read(timeout=1.0)
        assert reader.read(timeout=1.0) == []
        assert reader.closed
        # However the stream came apart, a held-back refusal keeps the reader
        # open until it is raised.
        reader._refused = ValueError("not a message: held back")
        assert not reader.closed
        with pytest.raises(ValueError, match="held back"):
            reader.read(timeout=1.0)
        assert reader.closed


def test_a_line_reader_refuses_an_overlong_line_without_rescanning_it() -> None:
    import socket

    from autoware_carla_scenario.hils.protocol import MAX_LINE_BYTES, LineReader

    a, b = socket.socketpair()
    with a, b:
        reader = LineReader(b)
        stop = threading.Event()

        def stream() -> None:
            chunk = b"x" * 4096
            while not stop.is_set():
                try:
                    a.sendall(chunk)
                except OSError:
                    return

        sender = _start(stream)
        started = time.monotonic()
        with pytest.raises(ValueError, match="longer than"):
            while True:
                reader.read(timeout=0.2)
        # One linear pass over the line, not a rescan per chunk.
        assert time.monotonic() - started < 5.0
        assert reader.closed
        assert len(reader._buffer) <= MAX_LINE_BYTES
        stop.set()
        b.close()
        sender.join(5.0)


def test_a_line_reader_returns_while_a_peer_streams_a_line() -> None:
    import socket

    from autoware_carla_scenario.hils.protocol import LineReader

    a, b = socket.socketpair()
    with a, b:
        reader = LineReader(b)
        stop = threading.Event()

        def trickle() -> None:
            while not stop.is_set():
                a.sendall(b"x")
                time.sleep(0.01)

        sender = _start(trickle)
        started = time.monotonic()
        assert reader.read(timeout=0.2) == []
        assert time.monotonic() - started < 1.0
        stop.set()
        sender.join(5.0)


def _greeted(port: int) -> Any:
    import socket

    from autoware_carla_scenario.hils.protocol import LineReader

    sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
    messages = LineReader(sock).read(timeout=5.0)
    assert messages and messages[0]["type"] == "hello"
    return sock


@pytest.mark.parametrize("bad", ["nested", "overlong"])
def test_a_run_sending_garbage_does_not_stop_the_link(bad: str) -> None:
    import queue as queue_module

    from autoware_carla_scenario.hils.link import RunnerLink

    events: "queue_module.Queue[Any]" = queue_module.Queue()
    link = RunnerLink("127.0.0.1:0", events)
    link.start()
    port = link.address[1]
    try:
        first = _greeted(port)
        if bad == "nested":
            first.sendall(b"[" * 100000 + b"\n")
        else:
            # More than a line may hold, and no newline: the link refuses it
            # (and closes) rather than buffering it.
            try:
                for _ in range(400):
                    first.sendall(b"x" * 8192)
            except OSError:
                pass
        assert _until(lambda: not link.connected)
        first.close()
        # The next run is still greeted and heard.
        second = _greeted(port)
        with second:
            second.sendall(b'{"type": "end"}\n')
            seen: List[str] = []

            def heard() -> bool:
                while not events.empty():
                    seen.append(events.get_nowait()[0])
                return "end" in seen

            assert _until(heard)
    finally:
        started = time.monotonic()
        link.close()
        assert time.monotonic() - started < 2.0


def test_a_reply_to_a_run_that_has_gone_does_not_reach_the_next() -> None:
    # Run A sends start and gives up (its ready timeout) while the bridge is
    # still starting its scenario; run B connects at once.  A's ready (and
    # the commands after it) must not go to B, and a start whose run has
    # gone starts nothing (#2742).
    import queue as queue_module

    from autoware_carla_scenario.hils.link import RunnerLink
    from autoware_carla_scenario.hils.protocol import LineReader

    events: "queue_module.Queue[Any]" = queue_module.Queue()
    link = RunnerLink("127.0.0.1:0", events)
    link.start()
    port = link.address[1]
    try:
        a = _greeted(port)
        a.sendall(b'{"type": "start", "scenario": "A", "ego_id": 1}\n')
        assert _until(lambda: events.qsize() >= 2)
        a.close()
        assert _until(lambda: not link.connected)
        b = _greeted(port)
        with b:
            assert _until(lambda: events.qsize() >= 4)
            got = [events.get_nowait() for _ in range(4)]
            assert [e[0] for e in got] == ["connect", "start", "gone", "connect"]
            old, new = got[1][2], got[3][2]
            assert old != new and got[0][2] == got[2][2] == old
            assert not link.current(old) and link.current(new)
            # The bridge's answer to A's start, and a command for A's run.
            assert not link.send({"type": "ready"}, old)
            assert not link.send({"type": "command", "steer": 0.1}, old)
            assert link.send({"type": "ended"}, new)
            assert [m["type"] for m in LineReader(b).read(timeout=2.0)] == ["ended"]
    finally:
        link.close()


def test_the_bridge_skips_a_start_whose_run_has_gone(world: _World, dbc: Path) -> None:
    document = _hils_config(_mem(), dbc, lifecycle={})
    bridge = _bridge(document, world)
    sent: List[tuple[Any, ...]] = []
    current = {"conn": 2}
    bridge._link = types.SimpleNamespace(
        send=lambda message, conn=None: sent.append((message["type"], conn)),
        current=lambda conn: conn == current["conn"],
        close=lambda: None,
    )
    try:
        # A's start comes up after A has gone and B connected: nothing starts.
        bridge._handle(("start", {"ego_id": 1, "scenario": "A"}, 1))
        assert not bridge.active and sent == []
        # B's start is answered on B's connection, as are its commands.
        bridge._handle(("start", {"ego_id": 1, "scenario": "B"}, 2))
        assert bridge.active and sent == [("ready", 2)]
        bridge._command = {"steer": 0.2}
        bridge._command_version += 1
        bridge._forward()
        assert sent[-1] == ("command", 2)
        bridge._handle(("end", {}, 2))
        assert sent[-1] == ("ended", 2) and not bridge.active
    finally:
        bridge.close()


def test_a_run_gone_during_its_start_gets_nothing_sent_to_the_next(
    world: _World, dbc: Path
) -> None:
    # End to end: run A goes while the bridge is inside A's _begin (its
    # warmup steps), run B connects and starts.  B gets its own ready and
    # its own commands only; A's ready and A's command are dropped (#2742).
    import queue as queue_module

    from autoware_carla_scenario.hils.link import RunnerLink
    from autoware_carla_scenario.hils.protocol import LineReader

    document = _hils_config(_mem(), dbc, lifecycle={})
    bridge = _bridge(document, world)
    events: "queue_module.Queue[Any]" = queue_module.Queue()
    bridge._events = events
    link = RunnerLink("127.0.0.1:0", events)
    bridge._link = link
    entered, release = threading.Event(), threading.Event()
    starts: List[str] = []

    def steps(phase: str, strict: bool) -> None:
        if phase != "warmup":
            return
        starts.append("warmup")
        if len(starts) == 1:
            entered.set()
            assert release.wait(5.0)
            # An ECU command merged during A's warmup goes out with A's ready.
            with bridge._command_lock:
                bridge._command = {"steer": 0.7}
                bridge._command_version += 1

    bridge._run_steps = steps
    stop = threading.Event()

    def serve() -> None:
        while not stop.is_set():
            bridge.handle_events()
            time.sleep(0.01)

    link.start()
    server = _start(serve)
    port = link.address[1]
    try:
        a = _greeted(port)
        a.sendall(b'{"type": "start", "scenario": "A", "ego_id": 1}\n')
        assert entered.wait(5.0)
        a.close()  # A gives up (its ready timeout) while A's start is served
        assert _until(lambda: not link.connected)
        b = _greeted(port)
        with b:
            b.sendall(b'{"type": "start", "scenario": "B", "ego_id": 1}\n')
            time.sleep(0.2)
            release.set()
            reader = LineReader(b)
            got: List[Any] = []

            def has(n: int) -> bool:
                got.extend(reader.read(timeout=0.1))
                return len(got) >= n

            assert _until(lambda: has(1))
            assert [m["type"] for m in got] == ["ready"]
            assert _until(lambda: bridge.active and len(starts) == 2)
            with bridge._command_lock:
                bridge._command = {"steer": 0.2}
                bridge._command_version += 1
            bridge._forward()
            assert _until(lambda: has(2))
            assert [m["type"] for m in got] == ["ready", "command"]
            assert got[1]["steer"] == 0.2
    finally:
        stop.set()
        server.join(5.0)
        bridge.close()


def test_a_run_ends_on_a_broken_reply_from_the_bridge() -> None:
    bridge = _ScriptedBridge([])
    entity = _entity(bridge.port)
    assert not entity.termination_requested
    assert _until(lambda: bridge.conn is not None)
    assert bridge.conn is not None
    bridge.conn.sendall(b"[" * 100000 + b"\n")
    assert _ticked(entity, lambda: entity.termination_requested)
    assert "not a message" in entity.termination_reason


# -- a send that fails ends the link (#1792) ---------------------------------------


def _not_reading_peer(port: int) -> Any:
    """A run that is greeted, then reads nothing: its receive buffer fills."""
    import socket

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    sock.settimeout(5.0)
    sock.connect(("127.0.0.1", port))
    return sock


def test_a_failed_send_ends_the_link_rather_than_leave_a_partial_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import queue as queue_module

    from autoware_carla_scenario.hils import link as link_module
    from autoware_carla_scenario.hils.protocol import LineReader

    monkeypatch.setattr(link_module, "SEND_TIMEOUT_S", 1.0)
    events: "queue_module.Queue[Any]" = queue_module.Queue()
    link = link_module.RunnerLink("127.0.0.1:0", events)
    link.start()
    try:
        peer = _not_reading_peer(link.address[1])
        with peer:
            assert _until(lambda: link.connected)
            big = {"type": "command", "pad": "x" * 65536}
            deadline = time.monotonic() + 30.0
            took = 0.0
            while time.monotonic() < deadline:
                started = time.monotonic()
                if not link.send(big):
                    took = time.monotonic() - started
                    break
            else:
                pytest.fail("the send never failed")
            # The send waited its own timeout, not the reader's 0.2 s poll.
            assert took >= 0.9
            assert not link.connected
            # Nothing more goes on the connection after the partial line.
            assert not link.send({"type": "ready"})
            seen: List[str] = []

            def gone() -> bool:
                while not events.empty():
                    seen.append(events.get_nowait()[0])
                return "gone" in seen

            assert _until(gone)
            # The run reads what came (whole lines, then at most part of one)
            # and then the end of the link: never a corrupt line.
            reader = LineReader(peer)
            deadline = time.monotonic() + 10.0
            while not reader.closed and time.monotonic() < deadline:
                for message in reader.read(timeout=0.5):
                    assert message["type"] in ("hello", "command")
            assert reader.closed
            assert b"\n" not in reader._buffer
    finally:
        started = time.monotonic()
        link.close()
        assert time.monotonic() - started < 3.0


def test_sends_go_through_while_the_link_polls_for_the_run() -> None:
    import queue as queue_module

    from autoware_carla_scenario.hils.link import RunnerLink
    from autoware_carla_scenario.hils.protocol import LineReader

    events: "queue_module.Queue[Any]" = queue_module.Queue()
    link = RunnerLink("127.0.0.1:0", events)
    link.start()
    try:
        peer = _greeted(link.address[1])
        with peer:
            assert _until(lambda: link.connected)
            reader = LineReader(peer)
            got: List[dict[str, Any]] = []
            for i in range(20):
                assert link.send({"type": "command", "i": i})
                # The link's reader polls (0.2 s) meanwhile, and the run talks.
                peer.sendall(b'{"type": "end"}\n')
                time.sleep(0.02)
            deadline = time.monotonic() + 5.0
            while len(got) < 20 and time.monotonic() < deadline:
                got += reader.read(timeout=0.5)
            assert [m["i"] for m in got] == list(range(20))
            ends = 0

            def heard() -> bool:
                nonlocal ends
                while not events.empty():
                    ends += events.get_nowait()[0] == "end"
                return ends == 20

            assert _until(heard)
            assert link.connected
    finally:
        link.close()


def test_a_line_reader_polls_without_touching_the_sockets_timeout() -> None:
    import socket

    from autoware_carla_scenario.hils.protocol import LineReader

    a, b = socket.socketpair()
    with a, b:
        b.settimeout(7.0)
        reader = LineReader(b)
        started = time.monotonic()
        assert reader.read(timeout=0.2) == []
        assert 0.15 <= time.monotonic() - started < 2.0
        started = time.monotonic()
        assert reader.read(timeout=0.0) == []
        assert time.monotonic() - started < 0.5
        assert b.gettimeout() == 7.0

        def later() -> None:
            time.sleep(0.1)
            a.sendall(b'{"type": "ready"}\n')

        sender = _start(later)
        started = time.monotonic()
        assert reader.read(timeout=5.0) == [{"type": "ready"}]
        assert time.monotonic() - started < 2.0
        sender.join(5.0)
        assert b.gettimeout() == 7.0
        a.close()
        assert reader.read(timeout=1.0) == []
        assert reader.closed


def test_a_run_whose_send_fails_closes_its_link(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import socket

    from autoware_carla_scenario.entity import hils_entity
    from autoware_carla_scenario.hils.protocol import encode

    monkeypatch.setattr(hils_entity, "_SEND_TIMEOUT_S", 0.5)
    server = socket.create_server(("127.0.0.1", 0))
    accepted: List[Any] = []

    def greet_and_never_read() -> None:
        conn, _ = server.accept()
        conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        accepted.append(conn)
        conn.sendall(encode({"type": "hello", "protocol": 1}))

    serving = _start(greet_and_never_read)
    try:
        entity = _entity(server.getsockname()[1])
        assert not entity.termination_requested
        sock = entity._sock
        assert sock is not None and sock.gettimeout() == 0.5
        entity.on_tick(None, 0.0)  # type: ignore[arg-type]
        # Reading did not change the timeout the sends have.
        assert sock.gettimeout() == 0.5
        big = {"type": "reconnect", "id": "x" * 65536}
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline and entity._send(big):
            pass
        assert entity.termination_requested
        assert "link failed" in entity.termination_reason
        assert entity._sock is None and sock.fileno() == -1
        assert not entity._send({"type": "end"})
    finally:
        serving.join(5.0)
        for conn in accepted:
            conn.close()
        server.close()


def test_a_raw_send_without_an_id_describes_itself() -> None:
    """A raw frame with no id is "a raw frame" in the log, not "frame None"
    (#2277)."""
    from autoware_carla_scenario.hils.config import StepSpec

    assert StepSpec(kind="send", device="d", data=b"\x01").describe() == (
        "send a raw frame to d"
    )
    assert StepSpec(kind="send", device="d", data=b"\x01", frame_id=7).describe() == (
        "send frame 7 to d"
    )


# -- fresh commands and restored cuts (#2444) ---------------------------------------


def test_a_message_whose_fields_are_all_dropped_refreshes_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # A constant must not keep the command fresh while every field the ECU
    # sends is NaN: brake would stay at its previous value for as long.
    from autoware_carla_scenario.hils.config import InputSource, InputSpec

    spec = InputSpec(
        name="BrakeCmd",
        command={
            "brake": InputSource(field="Brake"),
            "hand_brake": InputSource(constant=0.0),
        },
    )
    with caplog.at_level("WARNING"):
        for _ in range(3):
            assert spec.values({"Brake": math.nan}) == {}
        # A message without the field refreshes nothing either.
        assert spec.values({}) == {}
    refused = [r for r in caplog.records if "refreshes nothing" in r.getMessage()]
    assert len(refused) == 1 and "BrakeCmd" in refused[0].getMessage()
    assert spec.values({"Brake": 0.3}) == {"brake": 0.3, "hand_brake": 0.0}
    # One field left gives the message's constants too.
    both = InputSpec(
        name="Cmd",
        command={
            "brake": InputSource(field="Brake"),
            "throttle": InputSource(field="Throttle"),
            "hand_brake": InputSource(constant=1.0),
        },
    )
    assert both.values({"Brake": math.nan, "Throttle": 0.5}) == {
        "throttle": 0.5,
        "hand_brake": 1.0,
    }
    # A message whose command is all constants says it by arriving.
    constants = InputSpec(
        name="Park", command={"hand_brake": InputSource(constant=1.0)}
    )
    assert constants.values({"Anything": math.nan}) == {"hand_brake": 1.0}


def test_the_bridge_forwards_nothing_for_a_message_of_dropped_fields(
    world: _World, dbc: Path
) -> None:
    from autoware_carla_scenario.hils.bridge import HilsBridge

    document = _hils_config(_mem(), dbc, commands={"mode": "control"})
    document["devices"]["can"]["inputs"][0]["command"] = {
        "throttle": {"field": "Throttle", "scale": 0.01},
        "hand_brake": 0,
    }
    bridge = HilsBridge(parse_config(document), carla_module=_carla(world))
    sent: List[dict[str, Any]] = []
    bridge._forwarding = True
    bridge._link = types.SimpleNamespace(send=sent.append)  # type: ignore[assignment]
    [spec] = bridge.config.devices
    message = types.SimpleNamespace(name="ControlCmd", fields={"Throttle": 40.0})
    bridge._on_input(spec, message)
    version = bridge._command_version
    message.fields = {"Throttle": math.nan}
    bridge._on_input(spec, message)
    assert bridge._command_version == version
    assert bridge.command == {"throttle": 0.4, "hand_brake": 0.0}
    assert len(sent) == 1


class _CutChannel:
    """A device's channel that records what it is told to stop, and fails to
    carry its data again while :attr:`fail` is set."""

    def __init__(self) -> None:
        self.calls: List[tuple[Any, ...]] = []
        self.fail = False

    def disconnect(self, direction: str, messages: Optional[List[str]] = None) -> None:
        self.calls.append(("disconnect", direction, messages))

    def reconnect(self, direction: str) -> None:
        self.calls.append(("reconnect", direction))
        if self.fail:
            raise RuntimeError(f"cannot carry {direction} again")


def test_every_cut_channel_reconnects_and_a_scenario_starts_with_none_cut(
    world: _World, dbc: Path, caplog: pytest.LogCaptureFixture
) -> None:
    document = _hils_config(_mem(), dbc, lifecycle={})
    bridge = _bridge(document, world)
    first, second = _CutChannel(), _CutChannel()
    channels, bridge._channels = bridge._channels, {"a": first, "b": second}
    sent: List[dict[str, Any]] = []
    bridge._link = types.SimpleNamespace(send=sent.append, close=lambda: None)
    try:
        bridge._handle(("start", {"ego_id": 1, "scenario": "one"}))
        assert sent[-1] == {"type": "ready"} and bridge.active
        bridge.disconnect("1")  # everything, both ways
        assert (
            {c[1] for c in first.calls}
            == {c[1] for c in second.calls}
            == {
                "send",
                "recv",
            }
        )
        first.fail = True
        first.calls.clear()
        second.calls.clear()
        with caplog.at_level("ERROR"):
            bridge._handle(("end", {}))
        # The scenario ended, and every side was tried: the second channel
        # carries its data again although the first failed before it.
        assert sent[-1] == {"type": "ended"} and not bridge.active
        assert sorted(first.calls) == [("reconnect", "recv"), ("reconnect", "send")]
        assert sorted(second.calls) == [("reconnect", "recv"), ("reconnect", "send")]
        assert any("restore the cut data" in r.getMessage() for r in caplog.records)
        assert bridge._still_cut() == ["a (recv)", "a (send)"]
        # The next scenario does not start with the first channel cut.
        first.calls.clear()
        second.calls.clear()
        bridge._handle(("start", {"ego_id": 1, "scenario": "two"}))
        assert sent[-1]["type"] == "error" and not bridge.active
        assert "a (recv), a (send)" in sent[-1]["message"]
        assert sorted(first.calls) == [("reconnect", "recv"), ("reconnect", "send")]
        assert second.calls == []
        # Once it carries its data again, a scenario starts.
        first.fail = False
        first.calls.clear()
        bridge._handle(("start", {"ego_id": 1, "scenario": "three"}))
        assert sent[-1] == {"type": "ready"} and bridge.active
        assert bridge._still_cut() == []
        assert sorted(first.calls) == [("reconnect", "recv"), ("reconnect", "send")]
        # Restored sides are not set again.
        first.calls.clear()
        bridge._reconnect_all()
        assert first.calls == []
        bridge._handle(("end", {}))
    finally:
        bridge._channels = channels
        bridge.close()


def test_a_cut_that_fails_on_one_channel_is_still_made_on_the_others(
    world: _World, dbc: Path
) -> None:
    document = _hils_config(_mem(), dbc, lifecycle={})
    bridge = _bridge(document, world)
    first, second = _CutChannel(), _CutChannel()
    channels, bridge._channels = bridge._channels, {"a": first, "b": second}
    bridge._link = types.SimpleNamespace(send=lambda message: None, close=lambda: None)
    try:
        bridge._handle(("start", {"ego_id": 1, "scenario": ""}))
        bridge.disconnect("1", direction="from_ecu")
        first.fail = True
        with pytest.raises(RuntimeError, match="cannot carry recv again"):
            bridge.reconnect("1")
        assert ("reconnect", "recv") in second.calls
        assert bridge._still_cut() == ["a (recv)"]
        first.fail = False
        bridge._reconnect_all()
        assert bridge._still_cut() == []
        bridge._handle(("end", {}))
    finally:
        bridge._channels = channels
        bridge.close()


def test_a_refused_cut_is_reported_though_its_undo_fails(
    world: _World, dbc: Path
) -> None:
    # A channel an earlier change left cut fails every later change: the run
    # still hears that its cut was refused, rather than nothing (#2444).
    class _Stuck(_CutChannel):
        def reconnect(self, direction: str) -> None:
            self.calls.append(("reconnect", direction))
            if self.fail:
                raise hilspy.Error(f"cannot carry {direction} again")

    document = _hils_config(_mem(), dbc, lifecycle={})
    bridge = _bridge(document, world)
    first, second = _Stuck(), _CutChannel()
    channels, bridge._channels = bridge._channels, {"a": first, "b": second}
    sent: List[dict[str, Any]] = []
    bridge._link = types.SimpleNamespace(send=sent.append, close=lambda: None)
    try:
        bridge._handle(("start", {"ego_id": 1, "scenario": ""}))
        bridge.disconnect("1", device="a", direction="from_ecu")
        first.fail = True
        with pytest.raises(hilspy.Error):
            bridge.reconnect("1")
        bridge._handle(("disconnect", {"id": "2", "device": "b"}))
        assert sent[-1]["type"] == "error"
        assert sent[-1]["message"].startswith("disconnect: ")
        assert bridge._still_cut() == ["a (recv)"]
        first.fail = False
        bridge._handle(("end", {}))
        assert bridge._still_cut() == []
    finally:
        bridge._channels = channels
        bridge.close()


def test_a_command_is_dated_by_the_read_that_takes_it() -> None:
    import select

    command = {"type": "command", "mode": "control", "throttle": 0.5}
    bridge = _ScriptedBridge([{"type": "ready"}])
    entity = _entity(bridge.port)
    assert _ticked(entity, lambda: entity.is_initialized)
    assert entity.command is None
    bridge.send(command)
    assert select.select([entity._sock], [], [], 5.0)[0]
    before = time.monotonic()
    entity.on_tick(None, 0.0)
    after = time.monotonic()
    assert entity.command == ("control", {"throttle": 0.5})
    assert before <= entity._command_at <= after
    # The read's own time dates every command it took.
    entity._handle([command], 12.5)
    assert entity._command_at == 12.5
    entity.on_scenario_end(None)
