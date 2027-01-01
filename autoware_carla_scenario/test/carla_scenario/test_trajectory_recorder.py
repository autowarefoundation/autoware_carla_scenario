"""Unit tests for TrajectoryRecorder (no CARLA server)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import jsonschema
import numpy as np
import pytest
import typesafe_carla.carla as carla
from t4scene import ControlOutput

from autoware_carla_scenario import trajectory_recorder
from autoware_carla_scenario.conditions.base import ConditionStatus, ScenarioResult
from autoware_carla_scenario.coordinate.map_manager import MapManager
from autoware_carla_scenario.debug_markers import DebugMarkers, DebugPolyline
from autoware_carla_scenario.driver.geometry import Pose, Trajectory
from autoware_carla_scenario.ego_plan import EgoPlan, PlanMarkers, ego_plan_markers
from autoware_carla_scenario.ego_route import EgoRoute
from autoware_carla_scenario.failure import InvalidRun
from autoware_carla_scenario.trajectory_recorder import (
    CANVAS_CONFIG_ENV,
    CANVAS_PLUGIN_ENV,
    DRAFT7_SCHEMA_PATH,
    SCHEMA_PATH,
    SCHEMA_VERSION,
    TrajectoryRecorder,
)


def _vec(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> SimpleNamespace:
    return SimpleNamespace(x=x, y=y, z=z)


def _rot(yaw: float = 0.0) -> SimpleNamespace:
    return SimpleNamespace(roll=0.0, pitch=0.0, yaw=yaw)


class _Actor:
    def __init__(self, actor_id: int, type_id: str, role: str = "") -> None:
        self.id = actor_id
        self.type_id = type_id
        self.attributes = {"role_name": role}
        self.bounding_box = SimpleNamespace(
            extent=_vec(2.45, 1.07, 0.77), location=_vec(0.0, 0.0, 0.7)
        )

    def get_control(self) -> SimpleNamespace:
        return SimpleNamespace(throttle=0.5, steer=0.0, brake=0.0, gear=1)


class _ActorSnapshot:
    def __init__(
        self, actor_id: int, x: float, vx: float, wz: float = 0.0, z: float = 0.0
    ) -> None:
        self.id = actor_id
        self._x, self._vx, self._wz, self._z = x, vx, wz, z

    def get_transform(self) -> SimpleNamespace:
        return SimpleNamespace(
            location=_vec(self._x, 1.0, self._z), rotation=_rot(90.0)
        )

    def get_velocity(self) -> SimpleNamespace:
        return _vec(self._vx)

    def get_angular_velocity(self) -> SimpleNamespace:
        return _vec(0.0, 0.0, self._wz)

    def get_acceleration(self) -> SimpleNamespace:
        # Its velocity reached from rest in one 20 Hz tick.
        return _vec(self._vx / 0.05)


class _Light:
    def __init__(self, light_id: int) -> None:
        self.id = light_id
        # A plain int, as typesafe_carla's TrafficLight.state gives.
        self.state = int(carla.TrafficLightState.Red)

    def get_location(self) -> SimpleNamespace:
        return _vec(10.0, 20.0, 0.0)

    def get_light_boxes(self) -> list:
        return [
            SimpleNamespace(
                location=_vec(10.0, 20.0, 5.0),
                extent=_vec(0.2, 0.3, 0.6),
                rotation=_rot(180.0),
            )
        ]

    def get_stop_waypoints(self) -> list:
        return [
            SimpleNamespace(
                transform=SimpleNamespace(
                    location=_vec(5.0, 18.0, 0.0), rotation=_rot(-90.0)
                )
            )
        ]

    def get_opendrive_id(self) -> str:
        return "42"


class _World:
    def __init__(self) -> None:
        self.id = 7
        self.actors = {
            1: _Actor(1, "vehicle.lincoln.mkz", "Ego"),
            2: _Actor(2, "sensor.camera.rgb"),
        }
        self.light = _Light(9)
        self.snapshot: list[_ActorSnapshot] = []
        self.frame = 100

    #: What get_vehicles_light_states() gives; None: a world that cannot say.
    vehicle_light_states: dict[int, int] | None = None

    def get_vehicles_light_states(self) -> dict[int, int]:
        if self.vehicle_light_states is None:
            raise RuntimeError("no vehicle light states in this world")
        return dict(self.vehicle_light_states)

    def get_map(self) -> SimpleNamespace:
        return SimpleNamespace(name="Carla/Maps/Town10HD_Opt")

    def get_actors(self, ids: list[int] | None = None):
        if ids is None:
            actors = MagicMock()
            actors.filter.return_value = [self.light]
            return actors
        return [self.actors[i] for i in ids if i in self.actors]

    def get_snapshot(self) -> "_Snapshot":
        return _Snapshot(self.snapshot, self.frame)


class _Snapshot:
    """Like carla.WorldSnapshot: iterable (repeatedly) over actor snapshots."""

    def __init__(self, actors: list[_ActorSnapshot], frame: int) -> None:
        self._actors = actors
        self.frame = frame
        # 20 Hz, the framework's fixed step.
        self.timestamp = SimpleNamespace(elapsed_seconds=0.05 * frame)

    def __iter__(self):
        return iter(self._actors)


@cache
def _validator() -> jsonschema.Draft202012Validator:
    return jsonschema.Draft202012Validator(json.loads(SCHEMA_PATH.read_text()))


@cache
def _draft7_validator() -> jsonschema.Draft7Validator:
    return jsonschema.Draft7Validator(json.loads(DRAFT7_SCHEMA_PATH.read_text()))


def _lines(path: Path) -> list[dict]:
    """The file's records, each checked against both published schemas."""
    records = [json.loads(line) for line in path.read_text().splitlines()]
    for record in records:
        _validator().validate(record)
        _draft7_validator().validate(record)
    return records


#: The counts the schema's description may spell out.
_COUNT_WORDS = {
    f"{tens}-{unit}" if unit else tens: 10 * t + u
    for t, tens in [(2, "twenty"), (3, "thirty")]
    for u, unit in enumerate(
        ["", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
    )
}


def test_the_schema_s_description_counts_its_records() -> None:
    # Code generators copy the description into the types (#2883).
    schema = _validator().schema
    match = re.search(r"one of ([a-z-]+) records", schema["description"])
    assert match, schema["description"]
    assert _COUNT_WORDS.get(match.group(1)) == len(schema["oneOf"]), match.group(0)
    assert len(schema["discriminator"]["mapping"]) == len(schema["oneOf"])


def test_the_schema_s_adversity_kinds_are_every_adversity_kind() -> None:
    # A run may log any kind NADE samples (#2886).
    from autoware_carla_scenario.adversity.triggers import AdversityKind

    defs = _validator().schema["$defs"]
    (record,) = [
        d
        for d in defs.values()
        if d.get("properties", {}).get("type", {}).get("const") == "adversity"
    ]
    assert set(record["properties"]["kind"]["enum"]) == {k.value for k in AdversityKind}


def test_the_schema_is_a_valid_2020_12_schema() -> None:
    jsonschema.Draft202012Validator.check_schema(_validator().schema)
    assert _validator().schema["x-schema-version"] == SCHEMA_VERSION


def _draft7_script() -> Any:
    script = (
        Path(__file__).resolve().parents[2] / "scripts" / "trajectory_schema_draft7.py"
    )
    spec = importlib.util.spec_from_file_location("trajectory_schema_draft7", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_draft_7_copy_is_generated_from_the_2020_12_schema() -> None:
    jsonschema.Draft7Validator.check_schema(_draft7_validator().schema)
    assert DRAFT7_SCHEMA_PATH.read_text() == _draft7_script().render(
        json.loads(SCHEMA_PATH.read_text())
    ), "run autoware_carla_scenario/scripts/trajectory_schema_draft7.py"


def test_the_draft_7_conversion_repoints_only_references() -> None:
    literal = "#/$defs/A"
    schema: dict[str, Any] = {
        "$defs": {"A": {"type": "string"}},
        "oneOf": [{"$ref": "#/$defs/A"}],
        "discriminator": {"propertyName": "type", "mapping": {"a": "#/$defs/A"}},
        "properties": {
            "c": {"const": literal},
            "e": {"enum": [literal], "default": literal, "examples": [literal]},
            "t": {"prefixItems": [{"$ref": "#/$defs/A"}], "items": {"type": "null"}},
        },
    }
    out = _draft7_script().to_draft7(schema)
    assert out["definitions"] == {"A": {"type": "string"}}
    assert out["oneOf"] == [{"$ref": "#/definitions/A"}]
    assert out["discriminator"]["mapping"] == {"a": "#/definitions/A"}
    assert out["properties"]["c"] == {"const": literal}
    assert out["properties"]["e"] == schema["properties"]["e"]
    assert out["properties"]["t"] == {
        "items": [{"$ref": "#/definitions/A"}],
        "additionalItems": {"type": "null"},
    }


def test_every_record_type_is_in_the_discriminator() -> None:
    schema = _validator().schema
    mapping = schema["discriminator"]["mapping"]
    assert [r["$ref"] for r in schema["oneOf"]] == list(mapping.values())
    for name, target in mapping.items():
        definition = schema["$defs"][target.rsplit("/", 1)[-1]]
        assert definition["properties"]["type"] == {"const": name}


def _resolve(schema: dict, pointer: str) -> object:
    """The node *pointer* (a local ``#/...`` JSON pointer) names in *schema*."""
    assert pointer.startswith("#/"), pointer
    node: object = schema
    for token in pointer[2:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if isinstance(node, list):
            node = node[int(token)]
        else:
            assert isinstance(node, dict) and token in node, pointer
            node = node[token]
    return node


def _pointers(node: object) -> list[str]:
    """Every ``$ref`` and ``discriminator.mapping`` value under *node*."""
    found: list[str] = []
    if isinstance(node, list):
        for item in node:
            found += _pointers(item)
    elif isinstance(node, dict):
        if isinstance(node.get("$ref"), str):
            found.append(node["$ref"])
        discriminator = node.get("discriminator")
        if isinstance(discriminator, dict):
            found += list(discriminator.get("mapping", {}).values())
        for value in node.values():
            found += _pointers(value)
    return found


@pytest.mark.parametrize(
    "path", [SCHEMA_PATH, DRAFT7_SCHEMA_PATH], ids=lambda p: p.name
)
def test_every_pointer_in_the_schema_resolves(path: Path) -> None:
    schema = json.loads(path.read_text())
    pointers = _pointers(schema)
    mapping = list(schema["discriminator"]["mapping"].values())
    assert mapping and set(mapping) <= set(pointers)
    for pointer in pointers:
        assert isinstance(_resolve(schema, pointer), dict), pointer


def test_an_episode_id_carla_hands_over_signed_is_written_unsigned(
    tmp_path: Path,
) -> None:
    # CARLA's episode id is a random uint64; its Python API gives one past
    # 2^63 as a negative int, which a reader of the log rejects as a u64.
    world = _World()
    world.id = -6682850984959527471
    recorder = TrajectoryRecorder(tmp_path / "s.trajectory.jsonl")
    recorder.start(world)
    recorder.close()
    assert _lines(recorder.path)[0]["episode"] == 2**64 - 6682850984959527471


def test_it_writes_the_world_actors_and_each_tick(tmp_path: Path) -> None:
    world = _World()
    recorder = TrajectoryRecorder(tmp_path / "out" / "s.trajectory.jsonl")
    recorder.start(world)
    world.snapshot = [_ActorSnapshot(1, 0.0, 0.0), _ActorSnapshot(2, 0.0, 0.0)]
    recorder.record(world, 0.0)
    world.frame += 1
    world.snapshot = [
        _ActorSnapshot(1, 0.5, 10.0, wz=-12.3456),
        _ActorSnapshot(2, 0.5, 10.0, wz=7.0),
    ]
    world.light.state = int(carla.TrafficLightState.Green)
    recorder.record(world, 0.05)
    recorder.close()

    records = _lines(recorder.path)
    assert [r["type"] for r in records] == [
        "world",
        "map",
        "sensors",
        "traffic_light",
        "actor",
        "rear_axle",
        "tick",
        "tick",
    ]
    assert records[0] == {
        "type": "world",
        "schema_version": 2,
        "map": "Carla/Maps/Town10HD_Opt",
        "episode": 7,
    }
    assert records[3]["opendrive_id"] == "42"
    assert records[3]["boxes"] == [[10.0, 20.0, 5.0, 0.2, 0.3, 0.6, 180.0]]
    assert records[3]["stops"] == [[5.0, 18.0, 0.0, -90.0]]
    # Only vehicles/walkers are recorded; the camera is looked up once and skipped.
    assert records[4]["id"] == 1 and records[4]["role"] == "Ego"
    # The ego's rear axle: half its box's half-length (-0.5 * extent.x, a
    # quarter of its length) behind, the vehicle having no wheels.
    assert records[5] == {"type": "rear_axle", "id": 1, "offset": -1.225}
    first, second = records[6], records[7]
    assert first["actors"] == [[1, 0.0, 1.0, 0.0, 0.0, 0.0, 90.0, 0.0, 0.0, 0.0]]
    assert first["control"] == {"1": [0.5, 0.0, 0.0, 1]}
    assert first["angular_velocity"] == {"1": [0.0, 0.0, 0.0]}
    assert first["acceleration"] == {"1": [0.0, 0.0, 0.0]}
    assert first["lights"] == {"9": "Red"}
    assert second["t"] == 0.05 and second["frame"] == 101
    assert second["actors"][0][7] == 10.0
    # The ego's angular velocity as CARLA gives it (deg/s), to the thousandth.
    assert second["angular_velocity"] == {"1": [0.0, 0.0, -12.346]}
    # The ego's acceleration as CARLA gives it (m/s^2, what the acceleration
    # condition reads), to the thousandth.
    assert second["acceleration"] == {"1": [200.0, 0.0, 0.0]}
    # Only the light states that changed since the last written tick.
    assert second["lights"] == {"9": "Green"}
    # orjson writes what the stdlib wrote before it, byte for byte.
    for line in recorder.path.read_text().splitlines():
        assert line == json.dumps(json.loads(line), separators=(",", ":"))


class _UnnamedLight(_Light):
    def get_opendrive_id(self) -> str:
        raise RuntimeError("no signal")


def test_the_rear_axle_is_the_one_a_driver_entity_offered(tmp_path: Path) -> None:
    from autoware_carla_scenario import t4

    world = _World()
    recorder = TrajectoryRecorder(tmp_path / "s.trajectory.jsonl")
    recorder.start(world)
    world.snapshot = [_ActorSnapshot(1, 0.0, 0.0)]
    t4.offer_driver_sensors(-1.4)
    try:
        recorder.record(world, 0.0)
    finally:
        t4.withdraw_driver_sensors()
    recorder.close()
    rear_axles = [r for r in _lines(recorder.path) if r["type"] == "rear_axle"]
    assert rear_axles == [{"type": "rear_axle", "id": 1, "offset": -1.4}]


def _record_three_steps(path: Path, world: "_World") -> TrajectoryRecorder:
    recorder = TrajectoryRecorder(path)
    recorder.start(world)
    for step in range(3):
        world.snapshot = [_ActorSnapshot(1, 0.5 * step, 10.0)]
        recorder.record(world, 0.05 * step)
        world.frame += 1
    recorder.close()
    return recorder


def test_a_rear_axle_that_is_not_finite_writes_no_rear_axle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rear axle that is not finite is unknown, and no record says otherwise
    -- an ``offset: null`` fails the schema and the T4Scene readers (#2887),
    which take the ego's origin without one."""
    from autoware_carla_scenario import ego_base_link, t4
    from autoware_carla_scenario.t4_scene.convert import trajectory_log_to_t4_scene

    monkeypatch.setattr(ego_base_link, "_OFFSET_M", float("nan"))
    monkeypatch.setattr(t4, "_driver_rear_axle", None)
    monkeypatch.setattr(t4, "_active", None)
    recorder = _record_three_steps(tmp_path / "s.trajectory.jsonl", _World())
    assert not [r for r in _lines(recorder.path) if r["type"] == "rear_axle"]
    trajectory_log_to_t4_scene(recorder.path, with_map=False)


def test_an_ego_box_of_a_nan_length_puts_the_rear_axle_at_the_origin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CARLA may report a box NaN long: the rear axle is then the ego's origin,
    as for an unreadable box (#2888)."""
    from autoware_carla_scenario import ego_base_link, t4
    from autoware_carla_scenario.t4_scene.convert import trajectory_log_to_t4_scene

    monkeypatch.setattr(ego_base_link, "_OFFSET_M", None)
    monkeypatch.setattr(t4, "_driver_rear_axle", None)
    monkeypatch.setattr(t4, "_active", None)
    world = _World()
    world.actors[1].bounding_box.extent = _vec(float("nan"), 1.07, 0.77)
    recorder = _record_three_steps(tmp_path / "s.trajectory.jsonl", world)
    assert [r for r in _lines(recorder.path) if r["type"] == "rear_axle"] == [
        {"type": "rear_axle", "id": 1, "offset": 0.0}
    ]
    trajectory_log_to_t4_scene(recorder.path, with_map=False)


def test_the_rear_axle_is_the_t4_datasets_driver_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Beside a T4 dataset of ``driver.rear_axle_offset_m``, and with no ego
    saying where its base_link is, the log takes that offset too, by the
    dataset's rule (``t4.ego_rear_axle``), not one from the box (#2237)."""
    from autoware_carla_scenario import ego_base_link, t4

    monkeypatch.setattr(ego_base_link, "_OFFSET_M", None)
    monkeypatch.setattr(t4, "_driver_rear_axle", None)
    monkeypatch.setattr(t4, "_active", SimpleNamespace(_rear_axle_override=-1.7))
    world = _World()
    recorder = TrajectoryRecorder(tmp_path / "s.trajectory.jsonl")
    recorder.start(world)
    world.snapshot = [_ActorSnapshot(1, 0.0, 0.0)]
    recorder.record(world, 0.0)
    recorder.close()
    rear_axles = [r for r in _lines(recorder.path) if r["type"] == "rear_axle"]
    assert rear_axles == [{"type": "rear_axle", "id": 1, "offset": -1.7}]


def test_records_without_an_ego_or_a_light_change_follow_the_schema(
    tmp_path: Path,
) -> None:
    world = _World()
    world.actors = {
        3: _Actor(3, "walker.pedestrian.0001"),
        4: _Actor(4, "vehicle.tesla.model3"),
    }
    world.light = _UnnamedLight(9)
    recorder = TrajectoryRecorder(tmp_path / "s.trajectory.jsonl")
    recorder.start(world)
    world.snapshot = [_ActorSnapshot(3, 0.0, 0.0), _ActorSnapshot(4, 0.0, 0.0)]
    recorder.record(world, 0.0)
    world.frame += 1
    recorder.record(world, 0.05)
    recorder.close()

    records = _lines(recorder.path)
    assert records[3]["opendrive_id"] == ""
    assert [r["type_id"] for r in records if r["type"] == "actor"] == [
        "walker.pedestrian.0001",
        "vehicle.tesla.model3",
    ]
    first, second = (r for r in records if r["type"] == "tick")
    assert first["control"] == {} and first["lights"] == {"9": "Red"}
    assert "angular_velocity" not in first  # an ego's only
    assert "acceleration" not in first
    assert "lights" not in second  # the light did not change


class _PropSnapshot(_ActorSnapshot):
    """A prop's snapshot: standing at (*x*, *y*, *z*) facing *yaw*."""

    def __init__(
        self, actor_id: int, x: float, y: float = 2.0, z: float = 0.05, yaw: float = 0.0
    ) -> None:
        super().__init__(actor_id, x, 0.0, z=z)
        self._y, self._yaw = y, yaw

    def get_transform(self) -> SimpleNamespace:
        return SimpleNamespace(
            location=_vec(self._x, self._y, self._z), rotation=_rot(self._yaw)
        )


def _prop(actor_id: int, type_id: str = "static.prop.constructioncone") -> _Actor:
    prop = _Actor(actor_id, type_id)
    prop.bounding_box = SimpleNamespace(
        extent=_vec(0.2, 0.2, 0.4), location=_vec(0.0, 0.0, 0.4)
    )
    return prop


def test_a_prop_is_written_once_with_its_pose_and_its_going(tmp_path: Path) -> None:
    from autoware_carla_scenario.actions import spawn

    world = _World()
    world.actors[5] = _prop(5)
    world.actors[6] = _prop(6, "static.prop.streetbarrier")
    recorder = TrajectoryRecorder(tmp_path / "s.trajectory.jsonl")
    recorder.start(world)
    # Prop 5 a SpawnAction added (by name); prop 6 no action did.
    spawn._STANDING["zone#1/0/0"] = world.actors[5]  # type: ignore[assignment]
    try:
        world.snapshot = [
            _ActorSnapshot(1, 0.0, 0.0),
            _PropSnapshot(5, 30.0, yaw=90.0),
            _PropSnapshot(6, 32.0),
        ]
        recorder.record(world, 0.0)
        # Standing still, or settling by less than a few centimetres and a
        # degree, writes nothing more.
        for x in (30.0, 30.04):
            world.frame += 1
            world.snapshot = [
                _ActorSnapshot(1, 0.5, 0.0),
                _PropSnapshot(5, x, yaw=90.5),
                _PropSnapshot(6, 32.0, yaw=-0.5),
            ]
            recorder.record(world, 0.05)
        # Knocked aside, then turned round past 180 deg, then taken away.
        world.frame += 1
        world.snapshot = [
            _ActorSnapshot(1, 1.0, 0.0),
            _PropSnapshot(5, 30.5, yaw=90.0),
            _PropSnapshot(6, 32.0, yaw=359.8),
        ]
        recorder.record(world, 0.15)
        world.frame += 1
        world.snapshot = [_ActorSnapshot(1, 1.5, 0.0), _PropSnapshot(6, 32.0)]
        recorder.record(world, 0.2)
    finally:
        spawn._STANDING.pop("zone#1/0/0", None)
    recorder.close()

    records = _lines(recorder.path)
    props = [r for r in records if r["type"] in ("prop", "prop_gone")]
    assert props == [
        {
            "type": "prop",
            "frame": 100,
            "t": 0.0,
            "id": 5,
            "type_id": "static.prop.constructioncone",
            "name": "zone#1/0/0",
            "extent": [0.2, 0.2, 0.4],
            "center": [0.0, 0.0, 0.4],
            "pose": [30.0, 2.0, 0.05, 0.0, 0.0, 90.0],
        },
        {
            "type": "prop",
            "frame": 100,
            "t": 0.0,
            "id": 6,
            "type_id": "static.prop.streetbarrier",
            "name": None,
            "extent": [0.2, 0.2, 0.4],
            "center": [0.0, 0.0, 0.4],
            "pose": [32.0, 2.0, 0.05, 0.0, 0.0, 0.0],
        },
        {
            **props[0],
            "frame": 103,
            "t": 0.15,
            "pose": [30.5, 2.0, 0.05, 0.0, 0.0, 90.0],
        },
        {"type": "prop_gone", "id": 5, "frame": 104, "t": 0.2},
    ]
    # Each before the tick it belongs to; no prop is in a tick's actors.
    assert records.index(props[0]) < records.index(
        next(r for r in records if r["type"] == "tick")
    )
    for tick in (r for r in records if r["type"] == "tick"):
        assert [row[0] for row in tick["actors"]] == [1]


def test_props_are_written_on_a_tick_without_vehicles(tmp_path: Path) -> None:
    # The tick itself is left out; the prop's record is not.
    world = _World()
    world.actors = {5: _prop(5)}
    recorder = TrajectoryRecorder(tmp_path / "s.trajectory.jsonl")
    recorder.start(world)
    world.snapshot = [_PropSnapshot(5, 1.0, z=float("nan"))]
    recorder.record(world, 0.0)
    world.frame += 1
    world.snapshot = [_PropSnapshot(5, 1.0)]
    recorder.record(world, 0.05)
    recorder.close()

    records = [r for r in _lines(recorder.path) if r["type"] == "prop"]
    # A value that is not finite is null; becoming finite is a move.
    assert [r["pose"][2] for r in records] == [None, 0.05]


_TICK = {
    "type": "tick",
    "frame": 101,
    "t": 0.05,
    "actors": [[1, 0.0, 1.0, 0.0, 0.0, 0.0, 90.0, 0.0, 0.0, 0.0]],
    "control": {"1": [0.5, 0.0, 0.0, 1]},
}


@pytest.mark.parametrize(
    "record",
    [
        {**_TICK, "type": "frame"},  # an unknown record type
        {**_TICK, "actors": [[1, 0.0, 1.0, 0.0, 0.0, 0.0, 90.0, 0.0, 0.0]]},  # short
        {**_TICK, "lights": {"9": "Blue"}},  # no such light state
        {**_TICK, "control": {"ego": [0.5, 0.0, 0.0, 1]}},  # a key that is no id
        {**_TICK, "accel": [0.0, 0.0, 0.0]},  # a field the format does not have
        {**_TICK, "angular_velocity": {"1": [0.0, 0.0]}},  # not a vector
        {**_TICK, "angular_velocity": {"ego": [0.0, 0.0, 1.0]}},  # a key that is no id
        {**_TICK, "frame": 2**53},  # an integer a double cannot hold exactly
        {**_TICK, "frame": -1},  # LibCarla's frame is unsigned
        {"type": "world", "map": "m", "episode": 2**64},  # past a uint64
        {
            "type": "prop",
            "frame": 1,
            "t": 0.0,
            "id": 5,
            "type_id": "vehicle.tesla.model3",
            "name": None,
            "extent": [0.2, 0.2, 0.4],
            "center": [0.0, 0.0, 0.4],
            "pose": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        },  # a vehicle is no prop
        {
            "type": "prop",
            "frame": 1,
            "t": 0.0,
            "id": 5,
            "type_id": "static.prop.constructioncone",
            "name": None,
            "extent": [0.2, 0.2, 0.4],
            "center": [0.0, 0.0, 0.4],
            "pose": [0.0, 0.0, 0.0],
        },  # a pose with no rotation
        {"type": "world", "map": "m", "episode": 1, "schema_version": 0},
        {
            "type": "condition",
            "frame": 1,
            "t": 0.0,
            "role": "maybe",
            "index": 0,
            "label": "x",
            "satisfied": True,
        },  # neither pass nor fail
        {
            "type": "markers",
            "frame": 1,
            "t": 0.0,
            "actor": 1,
            "polylines": [
                {
                    "points": [[0.0, 0.0]],
                    "color": [0, 255, 0],
                    "thickness": 0.1,
                    "point_size": 0.0,
                }
            ],
        },  # a point of two coordinates
        {
            "type": "markers",
            "frame": 1,
            "t": 0.0,
            "actor": 1,
            "polylines": [
                {
                    "points": [],
                    "color": [0, 256, 0],
                    "thickness": 0.1,
                    "point_size": 0.0,
                }
            ],
        },  # no such colour
    ],
)
def test_the_schema_rejects_lines_the_recorder_does_not_write(record: dict) -> None:
    assert not _validator().is_valid(record)


def test_a_tick_with_or_without_an_angular_velocity_follows_the_schema() -> None:
    # Without: a file written before ticks carried it.
    for tick in (_TICK, {**_TICK, "angular_velocity": {"1": [0.1, -0.2, 5.0]}}):
        _validator().validate(tick)
        _draft7_validator().validate(tick)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_a_tick_with_a_value_that_is_not_finite_follows_the_schema(
    tmp_path: Path, bad: float
) -> None:
    # orjson writes NaN and infinity as null; the schema, which readers in
    # any language validate against, allows null there (#2762).
    world = _World()
    recorder = TrajectoryRecorder(tmp_path / "s.trajectory.jsonl")
    recorder.start(world)
    world.snapshot = [_ActorSnapshot(1, bad, bad, wz=bad)]
    recorder.record(world, 0.0)
    recorder.close()

    (tick,) = [r for r in _lines(recorder.path) if r["type"] == "tick"]
    assert tick["actors"][0][1] is None
    assert tick["actors"][0][7] is None
    assert tick["angular_velocity"]["1"][2] is None


def test_the_schema_allows_null_in_every_number_of_a_state_a_vector_or_a_control() -> (
    None
):
    tick = {
        **_TICK,
        "actors": [[1, None, None, None, None, None, None, None, None, None]],
        "control": {"1": [None, None, None, 1]},
        "angular_velocity": {"1": [None, None, None]},
    }
    _validator().validate(tick)
    _draft7_validator().validate(tick)
    # Never an id or a gear: those are integers, never NaN.
    for bad in (
        {**_TICK, "actors": [[None, 0.0, 1.0, 0.0, 0.0, 0.0, 90.0, 0.0, 0.0, 0.0]]},
        {**_TICK, "control": {"1": [0.5, 0.0, 0.0, None]}},
    ):
        assert not _validator().is_valid(bad)
        assert not _draft7_validator().is_valid(bad)


class _NaNLight(_Light):
    """A light whose head box and stop line CARLA reports as NaN."""

    def get_light_boxes(self) -> list:
        nan = float("nan")
        return [
            SimpleNamespace(
                location=_vec(nan, 20.0, 5.0),
                extent=_vec(0.2, float("inf"), 0.6),
                rotation=_rot(nan),
            )
        ]

    def get_stop_waypoints(self) -> list:
        return [
            SimpleNamespace(
                transform=SimpleNamespace(
                    location=_vec(5.0, float("-inf"), 0.0), rotation=_rot(float("nan"))
                )
            )
        ]


def test_records_with_values_that_are_not_finite_follow_the_schema(
    tmp_path: Path,
) -> None:
    # A light's boxes and stops, a collision's impulse and a fallen walker's
    # drop and tilt are written from floats CARLA may report as NaN or
    # infinity: null in the file, which the schema allows (#2762).
    nan = float("nan")
    world = _World()
    world.light = _NaNLight(9)
    recorder = TrajectoryRecorder(tmp_path / "s.trajectory.jsonl")
    recorder.start(world)
    world.snapshot = [_ActorSnapshot(1, 0.0, 0.0)]
    recorder.record(world, 0.0)
    recorder.record_collision(
        SimpleNamespace(
            frame=100,
            t=0.0,
            actors=["a", "b"],
            ids=[3, 4],
            impulse=nan,
            ego=False,
            phase="start",
            duration=None,
        )
    )
    recorder.record_walker_fallen(
        SimpleNamespace(frame=100, t=0.0, id=5, role="w", drop=nan, tilt=nan)
    )
    recorder.close()

    records = {r["type"]: r for r in _lines(recorder.path)}
    light = records["traffic_light"]
    assert light["boxes"] == [[None, 20.0, 5.0, 0.2, None, 0.6, None]]
    assert light["stops"] == [[5.0, None, 0.0, None]]
    assert records["collision"]["impulse"] is None
    assert records["walker_fallen"]["drop"] is None
    assert records["walker_fallen"]["tilt"] is None


def test_the_schema_keeps_ids_integers_and_plan_points_numbers() -> None:
    # Integers are never NaN, and a plan point that is not finite is left out
    # of the plan (ego_plan): none of these is null.
    collision = {
        "type": "collision",
        "frame": 1,
        "t": 0.0,
        "actors": ["a", "b"],
        "ids": [3, 4],
        "impulse": None,
        "ego": False,
        "phase": "start",
        "duration": None,
    }
    fallen = {
        "type": "walker_fallen",
        "frame": 1,
        "t": 0.0,
        "id": 5,
        "role": "w",
        "drop": None,
        "tilt": None,
    }
    for good in (collision, fallen):
        _validator().validate(good)
        _draft7_validator().validate(good)
    plan = {
        "type": "plan",
        "frame": 1,
        "t": 0.0,
        "actor": 1,
        "step": 1,
        "planned_at_us": 0,
        "policy": "",
        "inference_seconds": None,
        "turn_indicator": 0,
        "debug_scalars": {"x": None},
        "points": [[0.0, 1.0, 2.0, 0.0, 90.0]],
    }
    _validator().validate(plan)
    for bad in (
        {**collision, "ids": [3, None]},
        {**collision, "impulse": -1.0},
        {**fallen, "id": None},
        {**plan, "points": [[0.0, None, 2.0, 0.0, 90.0]]},
    ):
        assert not _validator().is_valid(bad)
        assert not _draft7_validator().is_valid(bad)


def test_ticks_without_vehicles_are_not_written(tmp_path: Path) -> None:
    world = _World()
    recorder = TrajectoryRecorder(tmp_path / "s.trajectory.jsonl")
    recorder.start(world)
    world.snapshot = [_ActorSnapshot(2, 0.0, 0.0)]
    recorder.record(world, 0.0)
    recorder.close()

    assert [r["type"] for r in _lines(recorder.path)] == [
        "world",
        "map",
        "sensors",
        "traffic_light",
    ]


class _TimedOutWorld(_World):
    def get_snapshot(self) -> _Snapshot:
        raise RuntimeError("time-out")


def test_an_error_stops_recording_without_raising(tmp_path: Path) -> None:
    world = _TimedOutWorld()
    recorder = TrajectoryRecorder(tmp_path / "s.trajectory.jsonl")
    recorder.start(world)

    recorder.record(world, 0.0)  # must not raise

    assert not recorder.active
    recorder.record(world, 0.05)  # and stays off


class _NoLightsWorld(_World):
    def get_actors(self, ids: list[int] | None = None):
        if ids is None:
            raise RuntimeError("time-out")
        return super().get_actors(ids)


def test_a_log_that_could_not_start_leaves_no_file(tmp_path: Path) -> None:
    # The world and map records are written before the failure: the runner
    # keeps no log that never started, so none is left to be taken for one
    # (#2617).
    recorder = TrajectoryRecorder(tmp_path / "s.trajectory.jsonl")
    recorder.start(_NoLightsWorld())

    assert not recorder.active
    assert not recorder.path.exists()


def test_a_failing_start_removes_only_the_file_the_recorder_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A subclass writing elsewhere than its path (the live T4Scene's, built on
    # os.devnull) turns the removal off; the base recorder removes its own
    # file, and nothing else (#2762).  Path.unlink is spied: a removal that
    # is not of the recorder's file fails the test without removing anything.
    real_unlink = Path.unlink
    own = tmp_path / "s.trajectory.jsonl"
    unlinked: list[str] = []

    def spy(self: Path, missing_ok: bool = False) -> None:
        unlinked.append(str(self))
        if self == own:
            real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", spy)
    recorder = TrajectoryRecorder(own)
    recorder.start(_NoLightsWorld())
    assert unlinked == [str(own)]
    assert not own.exists()

    class _Elsewhere(TrajectoryRecorder):
        def _open(self):
            return open(tmp_path / "elsewhere.jsonl", "wb", buffering=0)

        def _discard_unstarted(self) -> None:
            pass

    unlinked.clear()
    _Elsewhere(Path(os.devnull)).start(_NoLightsWorld())
    assert unlinked == []


class _FailingFile:
    def write(self, data: bytes) -> int:
        raise OSError("No space left on device")

    def close(self) -> None:
        raise OSError("No space left on device")


def test_a_failing_write_and_close_do_not_raise(tmp_path: Path) -> None:
    world = _World()
    recorder = TrajectoryRecorder(tmp_path / "s.trajectory.jsonl")
    recorder.start(world)
    recorder._out = _FailingFile()  # type: ignore[assignment]
    world.snapshot = [_ActorSnapshot(1, 0.0, 0.0)]

    recorder.record(world, 0.0)  # the write fails, then so does the close

    assert not recorder.active
    recorder.close()  # and closing again is a no-op


def test_a_file_of_the_first_version_still_follows_the_schema() -> None:
    # What a recorder before version 2 wrote: no schema_version, no new records.
    for record in [
        {
            "type": "world",
            "map": "Carla/Maps/Town10HD_Opt",
            "episode": 1687550558397697221,
        },
        _TICK,
    ]:
        _validator().validate(record)
        _draft7_validator().validate(record)


# ---------------------------------------------------------------------------
# Version 2: the map, the warm-up, actors that go, markers, conditions, result
# ---------------------------------------------------------------------------


def test_the_map_record_names_and_hashes_the_files_the_run_read(tmp_path: Path) -> None:
    osm = tmp_path / "lanelet2_map.osm"
    osm.write_bytes(b"<osm/>")
    (tmp_path / "map_projector_info.yaml").write_text(
        "projector_type: MGRS\nvertical_datum: WGS84\nmgrs_grid: 54SUE\n"
    )
    xodr = tmp_path / "map.xodr"
    xodr.write_bytes(b"<OpenDRIVE/>")
    recorder = TrajectoryRecorder(
        tmp_path / "s.trajectory.jsonl",
        "git+https://oauth2:TOKEN@example.org/maps@abc#Town10HD_Opt",
        osm,
        xodr,
        None,
    )
    recorder.start(_World())
    recorder.close()

    [record] = [r for r in _lines(recorder.path) if r["type"] == "map"]
    assert record["name"] == "Town10HD_Opt"
    # The token in the source is not written into the log (#2059).
    assert (
        record["source"] == "git+https://oauth2:***@example.org/maps@abc#Town10HD_Opt"
    )
    assert "TOKEN" not in recorder.path.read_text()
    assert record["lanelet2"] == {
        "path": str(osm.resolve()),
        "sha256": hashlib.sha256(b"<osm/>").hexdigest(),
        "bytes": 6,
    }
    assert record["opendrive"]["sha256"] == hashlib.sha256(b"<OpenDRIVE/>").hexdigest()
    assert record["projector_info"] == {
        "projector_type": "MGRS",
        "vertical_datum": "WGS84",
        "mgrs_grid": "54SUE",
    }
    assert record["projector_type"] is None


def _sensors_record(tmp_path: Path) -> dict:
    recorder = TrajectoryRecorder(
        tmp_path / "s.trajectory.jsonl", None, None, None, None
    )
    recorder.start(_World())
    recorder.close()
    [record] = [r for r in _lines(recorder.path) if r["type"] == "sensors"]
    return record


def test_the_sensors_record_says_the_server_drew_the_frames(tmp_path: Path) -> None:
    """Nothing applied carla_canvas, so CARLA rendered them."""
    record = _sensors_record(tmp_path)
    assert record["renderer"] == "carla"
    assert record["config"] is None
    assert record["client"] is None
    assert record["plugin"] is None
    _draft7_validator().validate(record)


def test_the_sensors_record_names_and_hashes_the_canvas_configuration(
    tmp_path: Path, monkeypatch
) -> None:
    """What drew the frames is what `use_canvas` applied, not what was asked for."""
    config = tmp_path / "canvas.yaml"
    config.write_bytes(b"renderer:\n  endpoint: localhost:50061\n")
    monkeypatch.setenv(CANVAS_CONFIG_ENV, str(config))
    monkeypatch.setenv(CANVAS_PLUGIN_ENV, "/opt/libtypesafe_carla_canvas.so")

    record = _sensors_record(tmp_path)
    assert record["renderer"] == "carla_canvas"
    assert record["config"] == {
        "path": str(config.resolve()),
        "sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "bytes": config.stat().st_size,
    }
    assert record["plugin"] == "/opt/libtypesafe_carla_canvas.so"
    _draft7_validator().validate(record)


def test_two_canvas_configurations_at_one_path_are_told_apart(
    tmp_path: Path, monkeypatch
) -> None:
    """The point of the digest: a path says nothing about what the file held."""
    config = tmp_path / "canvas.yaml"
    monkeypatch.setenv(CANVAS_CONFIG_ENV, str(config))
    monkeypatch.setenv(CANVAS_PLUGIN_ENV, "/opt/libtypesafe_carla_canvas.so")

    config.write_bytes(b"renderer:\n  endpoint: a\n")
    first = _sensors_record(tmp_path)
    config.write_bytes(b"renderer:\n  endpoint: b\n")
    second = _sensors_record(tmp_path)

    assert first["config"]["path"] == second["config"]["path"]
    assert first["config"]["sha256"] != second["config"]["sha256"]


def test_the_sensors_record_names_the_client_that_drew_them(
    tmp_path: Path, monkeypatch
) -> None:
    config = tmp_path / "canvas.yaml"
    config.write_bytes(b"renderer: {}\n")
    monkeypatch.setenv(CANVAS_CONFIG_ENV, str(config))
    monkeypatch.setenv(CANVAS_PLUGIN_ENV, "/opt/libtypesafe_carla_canvas.so")
    monkeypatch.setattr(
        trajectory_recorder,
        "_canvas_client",
        lambda: {"name": "carla-canvas", "version": "0.2.3"},
    )

    record = _sensors_record(tmp_path)
    assert record["client"] == {"name": "carla-canvas", "version": "0.2.3"}
    _draft7_validator().validate(record)


def test_a_client_that_is_not_installed_leaves_the_version_null(
    tmp_path: Path, monkeypatch
) -> None:
    """carla_canvas is not a dependency of this package; the test host has none."""
    config = tmp_path / "canvas.yaml"
    config.write_bytes(b"renderer: {}\n")
    monkeypatch.setenv(CANVAS_CONFIG_ENV, str(config))
    monkeypatch.setenv(CANVAS_PLUGIN_ENV, "/opt/libtypesafe_carla_canvas.so")

    record = _sensors_record(tmp_path)
    assert record["client"] is None
    _draft7_validator().validate(record)


def test_a_canvas_configuration_that_cannot_be_read_does_not_cost_the_log(
    tmp_path: Path, monkeypatch
) -> None:
    """As with the map's files: the field is null and the run goes on."""
    monkeypatch.setenv(CANVAS_CONFIG_ENV, str(tmp_path / "gone.yaml"))
    monkeypatch.setenv(CANVAS_PLUGIN_ENV, "/opt/libtypesafe_carla_canvas.so")

    record = _sensors_record(tmp_path)
    assert record["renderer"] == "carla_canvas"
    assert record["config"] is None
    _draft7_validator().validate(record)


def test_a_configuration_without_a_plugin_is_not_carla_canvas_drawing(
    tmp_path: Path, monkeypatch
) -> None:
    """typesafe_carla hands the measurements over only when the plugin is set."""
    config = tmp_path / "canvas.yaml"
    config.write_bytes(b"renderer: {}\n")
    monkeypatch.setenv(CANVAS_CONFIG_ENV, str(config))
    monkeypatch.delenv(CANVAS_PLUGIN_ENV, raising=False)

    assert _sensors_record(tmp_path)["renderer"] == "carla"


def test_the_sensors_record_follows_the_map(tmp_path: Path) -> None:
    recorder = TrajectoryRecorder(
        tmp_path / "s.trajectory.jsonl", None, None, None, None
    )
    recorder.start(_World())
    recorder.close()
    types = [r["type"] for r in _lines(recorder.path)]
    assert types[:3] == ["world", "map", "sensors"]


def test_the_map_record_carries_the_loaded_lanelet2_maps_offsets(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(
        MapManager,
        "get_instance",
        classmethod(
            lambda cls: SimpleNamespace(
                mgrs_offset=(81655.0, 50137.5), z_offset=-1.25, carla_map=None
            )
        ),
    )
    recorder = TrajectoryRecorder(tmp_path / "s.trajectory.jsonl")
    recorder.start(_World())
    recorder.close()
    [record] = [r for r in _lines(recorder.path) if r["type"] == "map"]
    assert record["mgrs_offset"] == [81655.0, 50137.5]
    assert record["z_offset"] == -1.25
    assert record["lanelet2"] is None and record["source"] is None


def _run(tmp_path: Path) -> tuple[TrajectoryRecorder, _World]:
    world = _World()
    world.actors[3] = _Actor(3, "walker.pedestrian.0001")
    recorder = TrajectoryRecorder(tmp_path / "s.trajectory.jsonl")
    recorder.start(world)
    recorder.record_warmup(66, 34, 100)
    return recorder, world


def _plan(*xs: float) -> DebugMarkers:
    markers = DebugMarkers()
    markers.add_polyline(
        DebugPolyline([(x, 1.0, 0.3) for x in xs], (0, 255, 0), 0.1, 0.1)
    )
    return markers


def test_the_warmup_record_says_where_the_recording_and_the_file_start(
    tmp_path,
) -> None:
    recorder, world = _run(tmp_path)
    world.snapshot = [_ActorSnapshot(1, 0.0, 0.0)]
    recorder.record(world, 0.0)
    recorder.close()
    records = _lines(recorder.path)
    assert [r["type"] for r in records][:6] == [
        "world",
        "map",
        "sensors",
        "traffic_light",
        "warmup",
        "actor",
    ]
    assert records[4] == {
        "type": "warmup",
        "ticks": 66,
        "start_frame": 34,
        "end_frame": 100,
    }


def test_no_recording_means_no_start_frame(tmp_path) -> None:
    recorder = TrajectoryRecorder(tmp_path / "s.trajectory.jsonl")
    recorder.start(_World())
    recorder.record_warmup(0, -1, 100)
    recorder.close()
    [record] = [r for r in _lines(recorder.path) if r["type"] == "warmup"]
    assert record["start_frame"] is None


def test_the_run_record_says_the_seed_and_the_scenario_hash(tmp_path) -> None:
    recorder = TrajectoryRecorder(tmp_path / "s.trajectory.jsonl")
    recorder.start(_World())
    recorder.record_run(7, "ab" * 32)
    recorder.record_warmup(0, -1, 100)
    recorder.close()
    records = _lines(recorder.path)
    [record] = [r for r in records if r["type"] == "run"]
    assert record == {"type": "run", "seed": 7, "scenario_hash": "ab" * 32}
    kinds = [r["type"] for r in records]
    assert kinds.index("map") < kinds.index("run") < kinds.index("warmup")


def test_a_run_without_a_scenario_hash_records_null(tmp_path) -> None:
    recorder = TrajectoryRecorder(tmp_path / "s.trajectory.jsonl")
    recorder.start(_World())
    recorder.record_run(0, None)
    recorder.close()
    [record] = [r for r in _lines(recorder.path) if r["type"] == "run"]
    assert record["scenario_hash"] is None


def test_the_schema_refuses_a_run_record_without_a_hex_digest() -> None:
    assert not _validator().is_valid(
        {"type": "run", "seed": 0, "scenario_hash": "not a digest"}
    )
    assert not _validator().is_valid({"type": "run", "seed": -1, "scenario_hash": None})


def test_actors_that_come_later_and_go_are_written_when_they_do(tmp_path) -> None:
    recorder, world = _run(tmp_path)
    world.snapshot = [_ActorSnapshot(1, 0.0, 0.0)]
    recorder.record(world, 0.0)
    world.frame += 1  # a pedestrian spawned
    world.snapshot = [_ActorSnapshot(1, 0.5, 0.0), _ActorSnapshot(3, 5.0, 0.0)]
    recorder.record(world, 0.05)
    world.frame += 1  # and destroyed
    world.snapshot = [_ActorSnapshot(1, 1.0, 0.0)]
    recorder.record(world, 0.1)
    recorder.close()

    records = [r for r in _lines(recorder.path) if r["type"] != "traffic_light"]
    kinds = [(r["type"], r.get("id")) for r in records[4:]]
    assert kinds == [
        ("actor", 1),
        ("rear_axle", 1),
        ("tick", None),
        ("actor", 3),
        ("tick", None),
        ("actor_gone", 3),
        ("tick", None),
    ]
    gone = records[-2]
    assert gone == {"type": "actor_gone", "id": 3, "frame": 102, "t": 0.1}
    assert [row[0] for row in records[-1]["actors"]] == [1]


def test_markers_are_written_when_they_change(tmp_path) -> None:
    recorder, world = _run(tmp_path)
    plan = _plan(0.0, 5.0)
    world.snapshot = [_ActorSnapshot(1, 0.0, 0.0)]
    for tick, handed in enumerate(
        [plan, plan, _plan(1.0), DebugMarkers(), DebugMarkers()]
    ):
        world.frame = 100 + tick
        recorder.record(world, 0.05 * tick)
        recorder.record_markers(handed)
    recorder.close()

    markers = [r for r in _lines(recorder.path) if r["type"] == "markers"]
    # The same plan twice is written once, no markers at all once, as none.
    assert [(m["frame"], len(m["polylines"])) for m in markers] == [
        (100, 1),
        (102, 1),
        (103, 0),
    ]
    assert markers[0]["actor"] == 1
    assert markers[0]["polylines"] == [
        {
            "points": [[0.0, 1.0, 0.3], [5.0, 1.0, 0.3]],
            "color": [0, 255, 0],
            "thickness": 0.1,
            "point_size": 0.1,
        }
    ]


def test_a_route_is_written_when_it_changes(tmp_path) -> None:
    recorder, world = _run(tmp_path)
    first = EgoRoute((10, 11), ((0.0, 1.0, 0.0), (5.0, 1.00001, 0.25)))
    world.snapshot = [_ActorSnapshot(1, 0.0, 0.0)]
    handed = [
        None,
        first,
        EgoRoute((10, 11), first.points),  # the same route, made again
        EgoRoute((10, 12), ()),  # one the map could not draw
        None,
        None,
    ]
    for tick, route in enumerate(handed):
        world.frame = 100 + tick
        recorder.record(world, 0.05 * tick)
        recorder.record_route(route)
    recorder.close()

    routes = [r for r in _lines(recorder.path) if r["type"] == "route"]
    # Nothing before the first route, each route once, then none once.
    assert [(r["frame"], r["lanelet_ids"]) for r in routes] == [
        (101, [10, 11]),
        (103, [10, 12]),
        (104, []),
    ]
    assert routes[0]["actor"] == 1
    assert routes[0]["points"] == [[0.0, 1.0, 0.0], [5.0, 1.0, 0.25]]
    assert routes[1]["points"] == [] and routes[2]["points"] == []


def _ego_plan(step: int, *xs: float) -> PlanMarkers:
    markers = PlanMarkers(
        EgoPlan(
            step=step,
            planned_at_us=step * 100_000,
            points=[(0.1 * (i + 1), x, 1.0, 0.0, -90.0) for i, x in enumerate(xs)],
            policy_name="fake",
            inference_seconds=0.0123456,
            turn_indicator=2,
            debug_scalars={"speed": 3.14159, "nan": float("nan")},
        )
    )
    markers.add_polyline(
        DebugPolyline([(x, 1.0, 0.3) for x in xs], (0, 255, 0), 0.1, 0.1)
    )
    return markers


def test_a_plan_is_written_after_its_markers_once_per_plan(tmp_path) -> None:
    recorder, world = _run(tmp_path)
    first, second = _ego_plan(1, 0.0, 5.0), _ego_plan(2, 1.0)
    world.snapshot = [_ActorSnapshot(1, 0.0, 0.0)]
    for tick, handed in enumerate([first, first, second, _plan(2.0)]):
        world.frame = 100 + tick
        recorder.record(world, 0.05 * tick)
        recorder.record_markers(handed)
    recorder.close()

    records = [r for r in _lines(recorder.path) if r["type"] in ("markers", "plan")]
    # Each plan right after its markers; markers that carry no plan, alone.
    assert [(r["type"], r["frame"]) for r in records] == [
        ("markers", 100),
        ("plan", 100),
        ("markers", 102),
        ("plan", 102),
        ("markers", 103),
    ]
    assert records[1] == {
        "type": "plan",
        "frame": 100,
        "t": 0.0,
        "actor": 1,
        "step": 1,
        "planned_at_us": 100_000,
        "policy": "fake",
        "inference_seconds": 0.012,
        "turn_indicator": 2,
        "debug_scalars": {"speed": 3.142, "nan": None},
        "points": [[0.1, 0.0, 1.0, 0.0, -90.0], [0.2, 5.0, 1.0, 0.0, -90.0]],
    }


def test_a_plan_with_nothing_to_draw_is_still_written(tmp_path) -> None:
    recorder, world = _run(tmp_path)
    empty = PlanMarkers(
        EgoPlan(
            step=3,
            planned_at_us=0,
            points=[],
            policy_name="",
            inference_seconds=float("nan"),
            turn_indicator=1,
            debug_scalars={},
        )
    )
    world.snapshot = [_ActorSnapshot(1, 0.0, 0.0)]
    recorder.record(world, 0.0)
    recorder.record_markers(empty)
    recorder.close()

    records = [r for r in _lines(recorder.path) if r["type"] in ("markers", "plan")]
    # Its markers clear the drawing; the plan, its command and all, is kept.
    assert [r["type"] for r in records] == ["markers", "plan"]
    assert records[0]["polylines"] == []
    assert records[1]["points"] == [] and records[1]["turn_indicator"] == 1
    assert records[1]["inference_seconds"] is None  # NaN: what JSON cannot hold


def test_new_control_targets_are_recorded_without_republishing_a_plan(
    tmp_path: Path,
) -> None:
    world = _World()
    recorder = TrajectoryRecorder(tmp_path / "run.trajectory.jsonl")
    recorder.start(world)
    first = ControlOutput(0, 0.1, 2.0, acceleration_mps2=0.0)
    # The SDK accepts real scalars from in-process policies at runtime.
    second = ControlOutput(30_000_000, np.float32(0.2), np.float32(3.0))  # type: ignore[arg-type]
    recorder.record_control(first)
    recorder.record_control(first)
    recorder.record_control(second)
    recorder.close()

    records = _lines(recorder.path)
    assert not any(record["type"] == "plan" for record in records)
    targets = [record for record in records if record["type"] == "control"]
    assert [target["timestamp_ns"] for target in targets] == [0, 30_000_000]
    assert [target["velocity_mps"] for target in targets] == [2.0, 3.0]
    assert targets[0]["acceleration_mps2"] == 0.0
    assert "acceleration_mps2" not in targets[1]
    for target in targets:
        jsonschema.validate(target, json.loads(SCHEMA_PATH.read_text()))


def test_a_plan_leaves_out_a_point_that_is_not_finite() -> None:
    trajectory = Trajectory.empty()
    for i, x in enumerate([1.0, float("nan"), 3.0]):
        trajectory.append(i * 100_000, Pose.from_xyz_yaw(x, 2.0, 0.0, 0.0))
    markers = ego_plan_markers(trajectory, 0, 1)
    assert [p[1] for p in markers.plan.points] == [1.0, 3.0]
    assert [p[2] for p in markers.plan.points] == [-2.0, -2.0]  # y flipped back
    assert [x for x, _, _ in markers.polylines[0].points] == [1.0, 3.0]


@pytest.mark.parametrize(
    "change",
    [
        {"points": [[0.1, 0.0, 1.0, 0.0]]},  # a point without its yaw
        {"step": 0},  # plans count from 1
        {"turn_indicator": -1},
        {"debug_scalars": {"speed": "fast"}},
        {"planned_at_us": -1},
    ],
)
def test_the_schema_rejects_a_plan_the_recorder_does_not_write(change: dict) -> None:
    plan = {
        "type": "plan",
        "frame": 1,
        "t": 0.0,
        "actor": 1,
        "step": 1,
        "planned_at_us": 0,
        "policy": "",
        "inference_seconds": 0.0,
        "turn_indicator": 0,
        "debug_scalars": {},
        "points": [[0.1, 0.0, 1.0, 0.0, 0.0]],
    }
    assert _validator().is_valid(plan)
    assert not _validator().is_valid({**plan, **change})


def test_actions_are_written_when_first_seen_and_when_their_state_changes(
    tmp_path,
) -> None:
    recorder, world = _run(tmp_path)
    world.snapshot = [_ActorSnapshot(1, 0.0, 0.0)]
    states = [
        "standbyState",
        "standbyState",
        "startTransition",
        "runningState",
        "runningState",
        "endTransition",
        "completeState",
    ]
    for tick, state in enumerate(states):
        world.frame = 100 + tick
        recorder.record(world, 0.05 * tick)
        recorder.record_action("post_tick", 0, "cut_in", "LaneChangeAction", state)
        recorder.record_action(
            "pre_tick", 0, "lead_speed", "SetSpeedAction", "runningState"
        )
    recorder.close()

    actions = [r for r in _lines(recorder.path) if r["type"] == "action"]
    assert [(a["frame"], a["phase"], a["state"]) for a in actions] == [
        (100, "post_tick", "standbyState"),
        (100, "pre_tick", "runningState"),
        (102, "post_tick", "startTransition"),
        (103, "post_tick", "runningState"),
        (105, "post_tick", "endTransition"),
        (106, "post_tick", "completeState"),
    ]
    assert actions[2] == {
        "type": "action",
        "frame": 102,
        "t": 0.1,
        "phase": "post_tick",
        "index": 0,
        "label": "cut_in",
        "action_type": "LaneChangeAction",
        "state": "startTransition",
    }


def test_an_adversity_nade_sampled_is_written_on_its_tick(tmp_path) -> None:
    from autoware_carla_scenario.adversity_event import AdversityEvent

    recorder, world = _run(tmp_path)
    world.snapshot = [_ActorSnapshot(1, 0.0, 0.0)]
    world.frame = 140
    recorder.record(world, 2.0)
    event = AdversityEvent(
        "npc1", "brake_check", "any", 0.01, 0.2, 0.05, True, ["npc2"], "avoid"
    )
    recorder.record_adversity("nade", event)
    recorder.close()

    (written,) = [r for r in _lines(recorder.path) if r["type"] == "adversity"]
    assert written == {
        "type": "adversity",
        "frame": 140,
        "t": 2.0,
        "label": "nade",
        "agent": "npc1",
        "kind": "brake_check",
        "location": "any",
        "probability": 0.01,
        "is_probability": 0.2,
        "weight": 0.05,
        "avoidable": True,
        "victims": ["npc2"],
        "response": "avoid",
    }


def test_an_adversity_carries_the_runs_weight_beside_the_actions(tmp_path) -> None:
    """``weight`` is the sampling action's; ``run_weight`` the run's, the
    product over its actions (#2815): with two NADE actions of weights 0.5
    and 0.25, each record has its own factor and both the run's 0.125."""
    from autoware_carla_scenario.adversity_event import AdversityEvent

    recorder, world = _run(tmp_path)
    world.snapshot = [_ActorSnapshot(1, 0.0, 0.0)]
    world.frame = 140
    recorder.record(world, 2.0)
    for label, weight in (("a", 0.5), ("b", 0.25)):
        event = AdversityEvent(
            "npc1", "brake_check", "any", 0.01, 0.2, weight, True, [], ""
        )
        recorder.record_adversity(label, event, 0.125)
    recorder.close()

    written = [r for r in _lines(recorder.path) if r["type"] == "adversity"]
    assert [(r["label"], r["weight"], r["run_weight"]) for r in written] == [
        ("a", 0.5, 0.125),
        ("b", 0.25, 0.125),
    ]


def test_the_runs_weight_is_written_unrounded(tmp_path) -> None:
    from autoware_carla_scenario.adversity_event import AdversityEvent

    recorder, world = _run(tmp_path)
    world.snapshot = [_ActorSnapshot(1, 0.0, 0.0)]
    recorder.record(world, 2.0)
    event = AdversityEvent("npc1", "cut_in", "any", 1e-7, 0.2, 5e-7, True, [], "")
    recorder.record_adversity("nade", event, 2.5e-9)
    recorder.close()

    (written,) = [r for r in _lines(recorder.path) if r["type"] == "adversity"]
    assert written["run_weight"] == 2.5e-9


def test_a_spawn_and_a_despawn_are_written_on_their_tick(tmp_path) -> None:
    recorder, world = _run(tmp_path)
    world.snapshot = [_ActorSnapshot(1, 0.0, 0.0)]
    world.frame = 140
    recorder.record(world, 2.0)
    recorder.record_spawn("npc1_enters", "npc1", 7)
    recorder.record_spawn("npc2_enters", "npc2", -1)
    recorder.record_spawn("replay", "replay1", 9, "track-1")
    recorder.record_despawn("npc1_leaves", "npc1", 7)
    recorder.close()

    written = [r for r in _lines(recorder.path) if r["type"] in ("spawn", "despawn")]
    assert written == [
        {
            "type": "spawn",
            "frame": 140,
            "t": 2.0,
            "label": "npc1_enters",
            "entity": "npc1",
            "id": 7,
        },
        {
            "type": "spawn",
            "frame": 140,
            "t": 2.0,
            "label": "npc2_enters",
            "entity": "npc2",
            "id": None,
        },
        {
            "type": "spawn",
            "frame": 140,
            "t": 2.0,
            "label": "replay",
            "entity": "replay1",
            "id": 9,
            "track": "track-1",
        },
        {
            "type": "despawn",
            "frame": 140,
            "t": 2.0,
            "label": "npc1_leaves",
            "entity": "npc1",
            "id": 7,
            "reason": "action",
        },
    ]


def test_a_spawn_is_not_written_when_not_recording(tmp_path) -> None:
    recorder = TrajectoryRecorder(tmp_path / "s.trajectory.jsonl")
    recorder.record_spawn("npc1_enters", "npc1", 7)  # never started: nothing
    assert not recorder.path.exists()


def test_conditions_are_written_when_first_checked_and_when_they_change(
    tmp_path,
) -> None:
    recorder, world = _run(tmp_path)
    world.snapshot = [_ActorSnapshot(1, 0.0, 0.0)]
    for tick, (arrived, collided) in enumerate(
        [(False, False), (False, False), (True, False), (True, False)]
    ):
        world.frame = 100 + tick
        recorder.record(world, 0.05 * tick)
        recorder.record_condition("pass", 0, "arrived", arrived)
        recorder.record_condition("fail", 0, "collision", collided)
    recorder.close()

    conditions = [r for r in _lines(recorder.path) if r["type"] == "condition"]
    assert [(c["frame"], c["role"], c["satisfied"]) for c in conditions] == [
        (100, "pass", False),
        (100, "fail", False),
        (102, "pass", True),
    ]
    assert conditions[2] == {
        "type": "condition",
        "frame": 102,
        "t": 0.1,
        "role": "pass",
        "index": 0,
        "label": "arrived",
        "satisfied": True,
    }


def test_the_verdict_is_the_last_line(tmp_path) -> None:
    recorder, world = _run(tmp_path)
    world.snapshot = [_ActorSnapshot(1, 0.0, 0.0)]
    recorder.record(world, 0.0)
    recorder.record_result(
        ScenarioResult(
            passed=False,
            message="Timeout after 10.00s",
            elapsed_seconds=10.0000001,
            condition_statuses=[
                ConditionStatus(
                    label="fail[0](timeout)",
                    satisfied=True,
                    message="Timeout",
                    condition_type="TimeoutCondition",
                    role="fail",
                    details={"timeout_seconds": 10.0},
                )
            ],
        )
    )
    recorder.close()
    result = _lines(recorder.path)[-1]
    assert result == {
        "type": "result",
        "passed": False,
        "verdict": "failed",
        "message": "Timeout after 10.00s",
        "elapsed_seconds": 10.0,
        "conditions": [
            {
                "label": "fail[0](timeout)",
                "role": "fail",
                "condition_type": "TimeoutCondition",
                "satisfied": True,
                "message": "Timeout",
            }
        ],
    }


@pytest.mark.parametrize("verdict", ["passed", "failed", "invalid"])
def test_the_verdict_record_carries_the_run_s_verdict(tmp_path, verdict) -> None:
    # An invalid run is neither a pass nor a failure: the record says which
    # it was, so a reader need not infer it from the conditions (#4391).
    recorder, world = _run(tmp_path)
    world.snapshot = [_ActorSnapshot(1, 0.0, 0.0)]
    recorder.record(world, 0.0)
    invalid = verdict == "invalid"
    recorder.record_result(
        ScenarioResult(
            passed=verdict == "passed",
            message="m",
            elapsed_seconds=1.0,
            condition_statuses=[
                ConditionStatus(
                    label="invalid[0](seen)",
                    satisfied=invalid,
                    message="seen",
                    condition_type="C",
                    role="invalid",
                )
            ],
            invalid=InvalidRun("invalid[0](seen)", 1.0, "seen") if invalid else None,
        )
    )
    recorder.close()
    result = _lines(recorder.path)[-1]
    assert result["verdict"] == verdict
    assert result["passed"] is (verdict == "passed")
    _validator().validate(result)
    _draft7_validator().validate(result)


def test_the_new_records_never_fail_the_run(tmp_path) -> None:
    recorder, world = _run(tmp_path)
    recorder._out = _FailingFile()  # type: ignore[assignment]
    recorder.record_markers(_plan(0.0))  # must not raise
    assert not recorder.active
    recorder.record_condition("pass", 0, "x", True)
    recorder.record_result(MagicMock())
    recorder.record_warmup(1, 0, 1)
    recorder.record_run(1, None)
    recorder.record_spawn("s", "npc1", 1)
    recorder.record_despawn("d", "npc1", 1)
    recorder.record_metric(1, 0.05, {"offroad": 0.0})
    recorder.record_condition_at(1, 0.05, "fail", 0, "x", True)


def test_the_metrics_computed_after_the_run_are_records(tmp_path) -> None:
    recorder, world = _run(tmp_path)
    world.frame = 101
    recorder.record(world, 0.05)  # type: ignore[arg-type]
    recorder.record_metric(
        101,
        0.05,
        {
            "crime_ttc_s": 2.5501,
            "crime_hw_m": None,
            "ttc_inf": float("inf"),
            "offroad": True,
            "phase": "merging",
        },
    )
    recorder.record_condition_at(101, 0.05, "fail", 2, "TTC under 3 s", True)
    recorder.close()

    records = _lines(tmp_path / "s.trajectory.jsonl")
    assert {
        "type": "metric",
        "frame": 101,
        "t": 0.05,
        # A boolean stays one (not 1.0), a string as it is.
        "values": {
            "crime_ttc_s": 2.5501,
            "crime_hw_m": None,
            "ttc_inf": None,
            "offroad": True,
            "phase": "merging",
        },
    } in records
    assert {
        "type": "condition",
        "frame": 101,
        "t": 0.05,
        "role": "fail",
        "index": 2,
        "label": "TTC under 3 s",
        "satisfied": True,
    } in records


def test_a_map_file_that_cannot_be_read_leaves_its_field_null(tmp_path) -> None:
    # A Lanelet2 path that is gone by the time the run starts, an OpenDRIVE
    # that is a directory: the log goes on, without their digests.
    recorder = TrajectoryRecorder(
        tmp_path / "s.trajectory.jsonl",
        None,
        tmp_path / "gone" / "lanelet2_map.osm",
        tmp_path,
        None,
    )
    world = _World()
    recorder.start(world)
    assert recorder.active
    world.snapshot = [_ActorSnapshot(1, 0.0, 0.0)]
    recorder.record(world, 0.0)
    recorder.close()
    records = _lines(recorder.path)
    [record] = [r for r in records if r["type"] == "map"]
    assert record["lanelet2"] is None and record["opendrive"] is None
    assert records[-1]["type"] == "tick"


def test_a_projector_file_json_cannot_hold_is_left_out(tmp_path) -> None:
    osm = tmp_path / "lanelet2_map.osm"
    osm.write_bytes(b"<osm/>")
    # YAML reads a !!set as a Python set, which JSON has no type for.
    (tmp_path / "map_projector_info.yaml").write_text(
        "projector_type: MGRS\ngrids: !!set {54SUE, 54SVE}\n"
    )
    recorder = TrajectoryRecorder(tmp_path / "s.trajectory.jsonl", None, osm)
    recorder.start(_World())
    assert recorder.active
    recorder.close()
    [record] = [r for r in _lines(recorder.path) if r["type"] == "map"]
    assert record["projector_info"] is None
    assert record["lanelet2"]["bytes"] == 6


def test_a_projector_file_linked_from_outside_the_map_is_left_out(tmp_path) -> None:
    """The run ignores it (maps.resolver.projector_info_path), so the header
    does not record it as the map's projection either (#1974)."""
    directory = tmp_path / "map"
    directory.mkdir()
    osm = directory / "lanelet2_map.osm"
    osm.write_bytes(b"<osm/>")
    (tmp_path / "outside.yaml").write_text("projector_type: LocalCartesianUTM\n")
    (directory / "map_projector_info.yaml").symlink_to(tmp_path / "outside.yaml")
    recorder = TrajectoryRecorder(tmp_path / "s.trajectory.jsonl", None, osm)
    recorder.start(_World())
    recorder.close()
    [record] = [r for r in _lines(recorder.path) if r["type"] == "map"]
    assert record["projector_info"] is None and record["lanelet2"] is not None


def test_an_unparsable_projector_file_is_left_out(tmp_path) -> None:
    osm = tmp_path / "lanelet2_map.osm"
    osm.write_bytes(b"<osm/>")
    (tmp_path / "map_projector_info.yaml").write_text("projector_type: [MGRS\n")
    recorder = TrajectoryRecorder(tmp_path / "s.trajectory.jsonl", None, osm)
    recorder.start(_World())
    recorder.close()
    [record] = [r for r in _lines(recorder.path) if r["type"] == "map"]
    assert record["projector_info"] is None and record["lanelet2"] is not None


def test_turn_indicators_are_written_when_they_change(tmp_path: Path) -> None:
    recorder, world = _run(tmp_path)
    left = int(carla.VehicleLightState.LeftBlinker)
    right = int(carla.VehicleLightState.RightBlinker)
    lights = {1: 0}
    world.vehicle_light_states = lights
    world.snapshot = [_ActorSnapshot(1, 0.0, 0.0), _ActorSnapshot(3, 5.0, 0.0)]
    recorder.record(world, 0.0)
    world.frame += 1  # unchanged: nothing written
    recorder.record(world, 0.05)
    world.frame += 1
    lights[1] = left | int(carla.VehicleLightState.Position)  # other lights don't count
    recorder.record(world, 0.1)
    world.frame += 1
    lights[1] = left | right
    recorder.record(world, 0.15)
    recorder.close()

    records = [r for r in _lines(recorder.path) if r["type"] == "turn_indicators"]
    # The walker (3) has none; the vehicle's first state is written, then each change.
    assert records == [
        {"type": "turn_indicators", "frame": 100, "t": 0.0, "states": {"1": "off"}},
        {"type": "turn_indicators", "frame": 102, "t": 0.1, "states": {"1": "left"}},
        {"type": "turn_indicators", "frame": 103, "t": 0.15, "states": {"1": "hazard"}},
    ]
    kinds = [r["type"] for r in _lines(recorder.path)]
    # Each right after the tick it belongs to.
    assert kinds[kinds.index("turn_indicators") - 1] == "tick"


def test_a_world_without_light_states_leaves_the_turn_indicators_out(
    tmp_path: Path,
) -> None:
    recorder, world = _run(tmp_path)

    world.vehicle_light_states = None
    world.snapshot = [_ActorSnapshot(1, 0.0, 0.0)]
    recorder.record(world, 0.0)
    world.frame += 1
    recorder.record(world, 0.05)
    recorder.close()
    kinds = [r["type"] for r in _lines(recorder.path)]
    assert "turn_indicators" not in kinds and kinds.count("tick") == 2


def _velocities(path: Path, actor_id: int) -> list[list[float]]:
    """*actor_id*'s ``[vx, vy, vz]`` on each tick written."""
    return [
        row[7:10]
        for r in _lines(path)
        if r["type"] == "tick"
        for row in r["actors"]
        if row[0] == actor_id
    ]


def _walk(
    recorder: TrajectoryRecorder,
    world: _World,
    steps: list[tuple[float, float]],
    vehicle_x: float = 0.0,
) -> None:
    """Record a tick per step (20 Hz): the walker (3) at ``(x, z)``, reporting
    0 as one on CARLA's walker controller does, and the ego (1) reporting 7
    m/s while it moves 10."""
    for n, (x, z) in enumerate(steps):
        world.snapshot = [
            _ActorSnapshot(1, vehicle_x + 0.5 * n, 7.0),
            _ActorSnapshot(3, x, 0.0, z=z),
        ]
        recorder.record(world, 0.05 * (world.frame - 100))
        world.frame += 1


def test_a_walker_on_its_controller_is_recorded_walking(tmp_path: Path) -> None:
    """CARLA's walker controller places its walker, which reports 0 while it
    walks: its velocity is measured from where it stood the tick before
    (#924); a vehicle's is the one CARLA reports."""
    recorder, world = _run(tmp_path)
    _walk(recorder, world, [(0.0, 0.0), (0.07, 0.0), (0.14, 0.0)])
    recorder.close()
    walker = _velocities(recorder.path, 3)
    assert walker[0] == [0.0, 0.0, 0.0]  # nothing to measure from yet
    for vx, vy, vz in walker[1:]:
        assert vx == pytest.approx(1.4, abs=1e-3) and vy == vz == 0.0
    assert _velocities(recorder.path, 1) == [[7.0, 0.0, 0.0]] * 3


def test_a_walker_brought_in_from_under_the_map_is_no_spike(
    tmp_path: Path,
) -> None:
    """A walker parked under the map and brought in has not walked there: the
    tick it appears reads what CARLA reports, the next its walk."""
    recorder, world = _run(tmp_path)
    _walk(recorder, world, [(0.0, -500.0), (0.0, -500.0), (5.0, 0.0), (5.07, 0.0)])
    recorder.close()
    walker = _velocities(recorder.path, 3)
    assert walker[:3] == [[0.0, 0.0, 0.0]] * 3
    assert walker[3][0] == pytest.approx(1.4, abs=1e-3)


def test_a_rerun_measures_its_walkers_afresh(tmp_path: Path) -> None:
    """Started again, the recorder has forgotten where the walkers stood: a
    walker first read on the frame it was last read on in the run before is
    not given that run's velocity."""
    recorder, world = _run(tmp_path)
    _walk(recorder, world, [(0.0, 0.0), (0.07, 0.0)])
    recorder.close()
    world.frame = 101
    recorder.start(world)
    _walk(recorder, world, [(3.0, 0.0)])
    recorder.close()
    assert _velocities(recorder.path, 3) == [[0.0, 0.0, 0.0]]
