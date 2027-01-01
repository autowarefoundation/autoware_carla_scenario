"""ReplayTrafficAction: a recorded scene's road users, replayed as recorded."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import MagicMock

import numpy as np
import pytest

from autoware_carla_scenario.action_state import ActionState
from autoware_carla_scenario.actions.base import check_required_blueprints
from autoware_carla_scenario.actions.replay_traffic import (
    ReplayTrafficAction,
    forget_replay_roles,
)
from autoware_carla_scenario.conditions.elapsed_time import ElapsedTimeCondition
from autoware_carla_scenario.replay import (
    RecordedTrack,
    load_recording,
    load_t4_dataset,
)
from autoware_carla_scenario.replay.t4_dataset import kind_of_category
from autoware_carla_scenario.t4_scene import write_t4_scene

from .test_t4_scene import CAR, EGO, WALKER, _state, _tick, _write_log

#: The tick the fake runs are stepped at (s).
_TICK = 0.05


# -- a T4 dataset on disk ------------------------------------------------------


def _quaternion(yaw: float) -> list[float]:
    """``(w, x, y, z)`` of a turn of *yaw* (rad) about z."""
    return [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]


def write_t4_dataset(
    root: Path,
    boxes: dict[str, tuple[str, list[tuple[int, tuple[float, float, float], float]]]],
    frames: int = 5,
    step_us: int = 100_000,
    version: str = "0",
) -> Path:
    """A T4 dataset of *frames* samples *step_us* apart at *root*, holding
    ``{instance: (category, [(frame, centre, yaw)])}``; its annotation tables
    only.  Returns *root*."""
    tables = root / version / "annotation"
    tables.mkdir(parents=True)
    start_us = 1_700_000_000_000_000
    samples = [
        {"token": f"s{k}", "timestamp": start_us + k * step_us, "scene_token": "sc"}
        for k in range(frames)
    ]
    categories: dict[str, str] = {}
    instances = []
    annotations = []
    for instance, (category, rows) in boxes.items():
        token = categories.setdefault(category, f"c{len(categories)}")
        instances.append({"token": instance, "category_token": token})
        for frame, centre, yaw in rows:
            annotations.append(
                {
                    "token": f"{instance}-{frame}",
                    "sample_token": f"s{frame}",
                    "instance_token": instance,
                    "translation": list(centre),
                    "size": [1.8, 4.0, 1.5],
                    "rotation": _quaternion(yaw),
                }
            )
    category_rows = [{"token": t, "name": n} for n, t in categories.items()]
    tables_rows: dict[str, list[Any]] = {
        "sample": samples,
        "instance": instances,
        "category": category_rows,
        "sample_annotation": annotations,
    }
    for name, table in tables_rows.items():
        (tables / f"{name}.json").write_text(json.dumps(table))
    return root


def _straight(
    frames: range, x0: float, speed: float, y: float = 0.0
) -> list[tuple[int, tuple[float, float, float], float]]:
    """A road user driving along x at *speed* (m/s), a frame every 0.1 s."""
    return [(k, (x0 + speed * 0.1 * k, y, 0.75), 0.0) for k in frames]


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    return write_t4_dataset(
        tmp_path / "Run.t4",
        {
            "car": ("vehicle.car", _straight(range(5), 10.0, 10.0)),
            "walker": ("pedestrian.adult", _straight(range(5), 3.0, 1.0, y=2.0)),
            "cone": ("movable_object.traffic_cone", _straight(range(5), 1.0, 0.0)),
        },
    )


# -- reading ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("car", "car"),
        ("vehicle.car", "car"),
        ("vehicle.bicycle", "bicycle"),
        ("vehicle.motorcycle", "motorcycle"),
        ("vehicle.bus.rigid", "bus"),
        ("vehicle.bus (bendy & rigid)", "bus"),
        ("vehicle.emergency (ambulance & police)", "car"),
        ("static_object.bicycle_rack", None),
        ("bus", "bus"),
        ("truck", "truck"),
        ("vehicle.trailer", "truck"),
        ("pedestrian.adult", "pedestrian"),
        ("pedestrian", "pedestrian"),
        ("vehicle.emergency.police", "car"),
        ("animal", None),
        ("movable_object.barrier", None),
    ],
)
def test_a_category_is_read_by_its_words(name: str, kind: Optional[str]) -> None:
    assert kind_of_category(name) == kind


def test_a_t4_dataset_is_read_from_its_highest_version(tmp_path: Path) -> None:
    root = write_t4_dataset(
        tmp_path / "Run.t4", {"old": ("car", _straight(range(5), 0.0, 1.0))}
    )
    write_t4_dataset(
        root, {"new": ("truck", _straight(range(2), 0.0, 1.0))}, version="1"
    )
    (track,) = load_t4_dataset(root).tracks
    assert (track.track_id, track.kind) == ("new", "truck")
    # A version, or its annotation directory, is read as itself.
    assert load_t4_dataset(root / "0").tracks[0].track_id == "old"
    assert load_t4_dataset(root / "0" / "annotation").tracks[0].track_id == "old"


def test_a_t4_dataset_is_its_road_users_in_the_map_frame(dataset: Path) -> None:
    recording = load_recording(dataset)
    assert [t.track_id for t in recording.tracks] == ["car", "walker"]
    assert recording.duration_s == pytest.approx(0.4)
    assert recording.step_s == pytest.approx(0.1)
    car = recording.tracks[0]
    assert car.kind == "car"
    assert car.size == pytest.approx((4.0, 1.8, 1.5))  # length, width, height
    np.testing.assert_allclose(car.times_s, [0.0, 0.1, 0.2, 0.3, 0.4], atol=1e-9)
    np.testing.assert_allclose(car.centres[1], [11.0, 0.0, 0.75])
    assert recording.tracks[1].kind == "pedestrian"


def test_a_box_heading_is_its_rotation_about_z(tmp_path: Path) -> None:
    root = write_t4_dataset(
        tmp_path / "Run.t4", {"car": ("car", [(0, (0.0, 0.0, 0.0), 2.5)])}
    )
    (track,) = load_t4_dataset(root).tracks
    assert track.yaws[0] == pytest.approx(2.5)


def test_a_recording_path_under_the_home_directory_is_expanded(
    dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # "~/Run.t4" is the dataset in $HOME, not a directory named "~" (#3756).
    monkeypatch.setenv("HOME", str(dataset.parent))
    recording = load_recording("~/Run.t4")
    assert [t.track_id for t in recording.tracks] == ["car", "walker"]
    assert [t.track_id for t in load_recording(Path("~/Run.t4")).tracks] == [
        "car",
        "walker",
    ]
    action = ReplayTrafficAction("~/Run.t4", include_pedestrians=True)
    assert [t.track_id for t in action._tracks] == ["car", "walker"]


def test_a_path_with_no_recording_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no recording"):
        load_recording(tmp_path / "missing.t4scene.pb")
    with pytest.raises(ValueError, match="no T4 dataset"):
        load_recording(tmp_path)
    junk = tmp_path / "junk.t4scene.pb"
    junk.write_bytes(b"\xff\xff\xff")
    with pytest.raises(ValueError, match="not a T4Scene"):
        load_recording(junk)


def test_a_t4_scene_is_its_annotated_road_users(tmp_path: Path) -> None:
    """A T4Scene the framework writes reads back as the road users it was
    written from: the ego is not one of them, the car and the walker are."""
    log = _write_log(
        tmp_path / "Run.trajectory.jsonl",
        EGO,
        CAR,
        WALKER,
        *[
            _tick(
                100 + i,
                _state(1, 0.5 * i, 0.0),
                _state(2, 5.0 + i, 1.0),
                _state(3, 3.0, -2.0 + 0.1 * i),
            )
            for i in range(6)
        ],
    )
    scene, _ = write_t4_scene(log, tmp_path / "out", with_map=False)
    recording = load_recording(scene)
    kinds = {t.track_id: t.kind for t in recording.tracks}
    assert kinds == {"2": "car", "3": "pedestrian"}
    car = next(t for t in recording.tracks if t.track_id == "2")
    # CARLA's y flips in the map frame; the box keeps its size.
    assert car.size == pytest.approx((4.0, 1.8, 1.4))
    speed = np.diff(car.centres[:, 0]) / np.diff(car.times_s)
    np.testing.assert_allclose(speed, 20.0)  # a metre a tick of 50 ms


@pytest.mark.parametrize("column", ["available", "timestamps_ns"])
def test_a_t4_scene_with_a_short_annotation_column_is_refused(
    tmp_path: Path, column: str
) -> None:
    """A ValueError, as for a bad recording, not numpy's IndexError (#3191)."""
    from t4scene.protobuf import t4_scene_pb2

    from autoware_carla_scenario.t4_scene.convert import _array

    log = _write_log(
        tmp_path / "Run.trajectory.jsonl",
        EGO,
        CAR,
        *[
            _tick(100 + i, _state(1, 0.5 * i, 0.0), _state(2, 5.0 + i, 1.0))
            for i in range(4)
        ],
    )
    path, _ = write_t4_scene(log, tmp_path / "out", with_map=False)
    scene = t4_scene_pb2.T4Scene.FromString(path.read_bytes())
    if column == "available":
        scene.annotations.available.CopyFrom(_array(np.ones(1, bool), "?"))
    else:
        scene.annotations.timestamps_ns.CopyFrom(_array(np.zeros(1, np.int64), "i8"))
    bad = tmp_path / "bad.t4scene.pb"
    bad.write_bytes(scene.SerializeToString())
    with pytest.raises(
        ValueError,
        match=f"annotations.{column} must have [0-9]+ entries, not shape \\(1,\\)",
    ):
        load_recording(bad)


@pytest.mark.parametrize(
    "offsets",
    [
        [0, 5, 2, 3, 4],
        [-1, 1, 2, 3, 4],
        [0, 2, 1, 3, 4],
        # Each step up once subtracted, as np.diff does, wrapped past int64.
        [0, 2**63 - 1, -(2**63), -(2**62), 4],
    ],
    ids=["past the count", "negative", "decreasing", "wrapping past int64"],
)
def test_a_t4_scene_with_bad_offsets_is_refused(
    tmp_path: Path, offsets: list[int]
) -> None:
    """Not an IndexError, nor an object read on another row: a negative
    offset indexed from the end, a decreasing pair moved objects (#3282)."""
    from t4scene.protobuf import t4_scene_pb2

    from autoware_carla_scenario.t4_scene.convert import _array

    log = _write_log(
        tmp_path / "Run.trajectory.jsonl",
        EGO,
        CAR,
        *[
            _tick(100 + i, _state(1, 0.5 * i, 0.0), _state(2, 5.0 + i, 1.0))
            for i in range(8)
        ],
    )
    path, _ = write_t4_scene(log, tmp_path / "out", with_map=False)
    scene = t4_scene_pb2.T4Scene.FromString(path.read_bytes())
    written = np.frombuffer(scene.annotations.box_offsets.data, dtype="<i8")
    assert written.tolist() == [0, 1, 2, 3, 4]  # four rows, an object each
    scene.annotations.box_offsets.CopyFrom(_array(np.array(offsets, np.int64), "i8"))
    bad = tmp_path / "bad.t4scene.pb"
    bad.write_bytes(scene.SerializeToString())
    with pytest.raises(ValueError, match="offsets must start at 0 and not decrease"):
        load_recording(bad)


@pytest.mark.parametrize(
    ("table", "rows", "message"),
    [
        ("category", [{"token": "c0"}], r"category\.json: row 'c0': KeyError: 'name'"),
        (
            "instance",
            [{"category_token": "c0"}],
            r"instance\.json: row None: KeyError: 'token'",
        ),
        (
            "sample",
            [{"token": "s0", "timestamp": None}],
            r"sample\.json: row 's0': TypeError: ",
        ),
        ("sample", [{"timestamp": 0}], r"sample\.json: row None: KeyError: 'token'"),
        # json reads Infinity: int() of it overflows.
        (
            "sample",
            [{"token": "s0", "timestamp": math.inf}],
            r"sample\.json: row 's0': OverflowError",
        ),
        (
            "sample_annotation",
            [{"token": "a0", "sample_token": ["s0"], "instance_token": "i0"}],
            r"sample_annotation 'a0': .*unhashable",
        ),
        (
            "instance",
            [{"token": "i0", "category_token": ["c0"]}],
            r"sample_annotation 'a0': .*unhashable",
        ),
    ],
)
def test_a_t4_dataset_table_missing_a_field_is_refused_naming_it(
    tmp_path: Path, table: str, rows: list[dict[str, Any]], message: str
) -> None:
    """A ValueError naming the table, as for a sample_annotation, not a bare
    KeyError or TypeError (#3283)."""
    tables = {
        "sample": [{"token": "s0", "timestamp": 1_000_000}],
        "instance": [{"token": "i0", "category_token": "c0"}],
        "category": [{"token": "c0", "name": "car"}],
        "sample_annotation": [
            {
                "token": "a0",
                "sample_token": "s0",
                "instance_token": "i0",
                "translation": [0.0, 0.0, 0.0],
                "size": [1.8, 4.0, 1.5],
                "rotation": [1.0, 0.0, 0.0, 0.0],
            }
        ],
    }
    tables[table] = rows
    annotation = tmp_path / "Run.t4" / "annotation"
    annotation.mkdir(parents=True)
    for name, content in tables.items():
        (annotation / f"{name}.json").write_text(json.dumps(content))
    with pytest.raises(ValueError, match=message):
        load_recording(tmp_path / "Run.t4")


@pytest.mark.parametrize(
    ("field", "index", "value"),
    [
        ("translation", 0, math.nan),
        ("translation", 1, math.inf),
        ("rotation", 3, math.nan),
        ("size", 1, -math.inf),
    ],
)
def test_a_t4_dataset_with_a_non_finite_box_is_refused_naming_it(
    dataset: Path, field: str, index: int, value: float
) -> None:
    """Refused when the action is built, naming the table, row and field, not
    replayed as a NaN transform (#4157)."""
    path = dataset / "0" / "annotation" / "sample_annotation.json"
    rows = json.loads(path.read_text())
    (row,) = (r for r in rows if r["token"] == "car-2")
    row[field][index] = value
    path.write_text(json.dumps(rows))  # json writes NaN and Infinity
    with pytest.raises(
        ValueError,
        match=rf"sample_annotation\.json: row 'car-2': {field} .* is not finite",
    ):
        ReplayTrafficAction(dataset)


@pytest.mark.parametrize(
    ("column", "value"),
    [("headings", math.inf), ("headings", math.nan), ("positions", math.nan)],
)
def test_a_t4_scene_with_a_non_finite_box_is_refused_naming_it(
    tmp_path: Path, column: str, value: float
) -> None:
    """An unmasked inf heading or NaN position is refused when the action is
    built, naming the file, the object and its track, not replayed until a
    tick raises a math domain error (#4157)."""
    from t4scene.protobuf import t4_scene_pb2

    from autoware_carla_scenario.t4_scene.convert import _array

    log = _write_log(
        tmp_path / "Run.trajectory.jsonl",
        EGO,
        CAR,
        *[
            _tick(100 + i, _state(1, 0.5 * i, 0.0), _state(2, 5.0 + i, 1.0))
            for i in range(6)
        ],
    )
    path, _ = write_t4_scene(log, tmp_path / "out", with_map=False)
    scene = t4_scene_pb2.T4Scene.FromString(path.read_bytes())
    boxes = scene.annotations.values.boxes
    array = getattr(boxes, column)
    written = np.frombuffer(array.data, dtype="<f8").copy()
    written.reshape(-1, 3 if column == "positions" else 1)[-1, 0] = value
    shaped = written.reshape(-1, 3) if column == "positions" else written
    array.CopyFrom(_array(shaped, "f8"))
    bad = tmp_path / "bad.t4scene.pb"
    bad.write_bytes(scene.SerializeToString())
    last = len(shaped) - 1
    with pytest.raises(
        ValueError,
        match=(
            rf"bad\.t4scene\.pb: annotations\.values\.boxes\.{column}\[{last}\] "
            r"\(track '2'\) is not finite"
        ),
    ):
        ReplayTrafficAction(bad)


@pytest.mark.parametrize(
    ("field", "value"),
    [("centres", math.nan), ("yaws", math.inf), ("size", math.nan)],
)
def test_a_track_with_a_non_finite_pose_is_refused(field: str, value: float) -> None:
    """The check every reader's tracks pass through (#4157)."""
    fields: dict[str, Any] = {
        "track_id": "t",
        "kind": "car",
        "size": (4.0, 1.8, 1.5),
        "times_s": np.array([0.0, 0.1]),
        "centres": np.zeros((2, 3)),
        "yaws": np.zeros(2),
    }
    if field == "size":
        fields["size"] = (4.0, value, 1.5)
    else:
        fields[field].reshape(2, -1)[1, 0] = value  # a view of its second sample
    with pytest.raises(ValueError, match=rf"track 't': its {field} are not all finite"):
        RecordedTrack(**fields)


# -- where a track is ------------------------------------------------------------


def _track(times: list[float], xs: list[float], yaws: Optional[list[float]] = None):
    return RecordedTrack(
        track_id="t",
        kind="car",
        size=(4.0, 1.8, 1.5),
        times_s=np.array(times),
        centres=np.array([[x, 0.0, 0.0] for x in xs]),
        yaws=np.array(yaws if yaws is not None else [0.0] * len(times)),
    )


def test_a_track_is_interpolated_between_its_samples() -> None:
    track = _track([0.0, 1.0], [0.0, 10.0])
    pose = track.pose_at(0.25, max_gap_s=2.0, hold_s=0.05)
    assert pose is not None
    assert (pose.x, pose.vx) == pytest.approx((2.5, 10.0))


def test_a_heading_turns_the_short_way_round() -> None:
    track = _track([0.0, 1.0], [0.0, 0.0], [math.pi - 0.1, -math.pi + 0.1])
    pose = track.pose_at(0.5, max_gap_s=2.0, hold_s=0.0)
    assert pose is not None
    assert abs(abs(pose.yaw) - math.pi) < 1e-9
    assert pose.yaw_rate == pytest.approx(0.2)


def test_a_track_is_not_shown_across_a_gap_or_past_its_ends() -> None:
    track = _track([0.0, 0.1, 2.0, 2.1], [0.0, 1.0, 2.0, 3.0])
    assert track.pose_at(1.0, max_gap_s=1.0, hold_s=0.05) is None
    assert track.pose_at(2.05, max_gap_s=1.0, hold_s=0.05) is not None
    # Held for hold_s at either end, at the end sample.
    held = track.pose_at(-0.04, max_gap_s=1.0, hold_s=0.05)
    assert held is not None and held.x == 0.0
    assert track.pose_at(2.16, max_gap_s=1.0, hold_s=0.05) is None
    last = track.pose_at(2.14, max_gap_s=1.0, hold_s=0.05)
    assert last is not None and last.x == 3.0 and last.vx == 0.0
    assert track.pose_at(-0.06, max_gap_s=1.0, hold_s=0.05) is None


def test_a_sample_between_two_gaps_is_shown_for_about_its_frame() -> None:
    """Held on either side of a gap as at a track's ends, so a road user seen
    once between two gaps shows on the ticks around it, which never land on
    its sample's time exactly (#3190)."""
    track = _track([0.0, 2.0, 4.0], [0.0, 2.0, 4.0])
    for t in (1.76, 1.95, 2.0, 2.05, 2.24):
        pose = track.pose_at(t, max_gap_s=1.0, hold_s=0.25)
        assert pose is not None and pose.x == 2.0
        assert (pose.vx, pose.yaw_rate) == (0.0, 0.0)
    for t in (1.7, 2.3, 1.0, 3.0):
        assert track.pose_at(t, max_gap_s=1.0, hold_s=0.25) is None
    # After a gap, it moves on towards the next sample, as at its first.
    moving = _track([0.0, 2.0, 2.5], [0.0, 2.0, 7.0])
    pose = moving.pose_at(1.9, max_gap_s=1.0, hold_s=0.25)
    assert pose is not None and pose.x == 2.0 and pose.vx == pytest.approx(10.0)


def test_a_track_moves_on_from_its_first_sample() -> None:
    """At and before its first sample a track already has the velocity
    towards its second, so the tick it is placed on does not hold it still."""
    track = _track([1.0, 1.1, 1.2], [0.0, 1.0, 2.5], [0.0, 0.1, 0.1])
    for t in (0.96, 1.0):
        pose = track.pose_at(t, max_gap_s=1.0, hold_s=0.05)
        assert pose is not None and pose.x == 0.0
        assert (pose.vx, pose.yaw_rate) == pytest.approx((10.0, 1.0))


def test_a_first_sample_alone_or_before_a_gap_is_still() -> None:
    gap = _track([0.0, 2.0], [0.0, 2.0]).pose_at(0.0, max_gap_s=1.0, hold_s=0.05)
    assert gap is not None and (gap.vx, gap.yaw_rate) == (0.0, 0.0)
    alone = _track([0.0], [5.0]).pose_at(0.0, max_gap_s=1.0, hold_s=0.05)
    assert alone is not None and (alone.x, alone.vx) == (5.0, 0.0)


# -- the action, against a fake world ----------------------------------------------


class _Attribute:
    def __init__(self, value: str) -> None:
        self._value = value

    def as_str(self) -> str:
        return self._value


class _Blueprint:
    def __init__(self, blueprint_id: str, base_type: str) -> None:
        self.id = blueprint_id
        self.base_type = base_type
        self.role = ""

    def has_attribute(self, name: str) -> bool:
        return name in ("role_name", "base_type") and bool(
            name == "role_name" or self.base_type
        )

    def get_attribute(self, name: str) -> _Attribute:
        return _Attribute(self.base_type)

    def set_attribute(self, name: str, value: str) -> None:
        self.role = value


_SERVER = {
    "vehicle.mini.cooper": "car",
    "vehicle.carlamotors.carlacola": "truck",
    "vehicle.yamaha.yzf": "motorcycle",
    "walker.pedestrian.0015": "",
}


class _Library(list):
    def filter(self, pattern: str) -> "_Library":
        prefix = pattern.rstrip("*")
        return _Library(b for b in self if b.id.startswith(prefix))

    def find(self, name: str) -> _Blueprint:
        for blueprint in self:
            if blueprint.id == name:
                return blueprint
        raise IndexError(name)


class _Actor:
    def __init__(self, world: "_World", actor_id: int, blueprint: _Blueprint) -> None:
        self.world = world
        self.id = actor_id
        self.type_id = blueprint.id
        self.role = blueprint.role
        walker = blueprint.id.startswith("walker.")
        # A vehicle's box sits above its origin; a walker's origin is its middle.
        self.bounding_box = SimpleNamespace(
            location=SimpleNamespace(x=0.1, y=0.0, z=0.0 if walker else 0.75)
        )
        self.transform: Any = None
        self.physics = True
        self.velocity: Any = None
        self.control: Any = None

    def set_transform(self, transform: Any) -> None:
        self.transform = transform

    def get_location(self) -> Any:
        return self.transform.location

    def set_simulate_physics(self, on: bool) -> None:
        self.physics = on

    def set_target_velocity(self, velocity: Any) -> None:
        self.velocity = velocity

    def set_target_angular_velocity(self, velocity: Any) -> None:
        pass

    def apply_control(self, control: Any) -> None:
        self.control = control

    def destroy(self) -> bool:
        self.world.alive.pop(self.id, None)
        return True


class _World:
    def __init__(self) -> None:
        self.alive: dict[int, _Actor] = {}
        self._next = 0
        self.refuse = False

    def get_blueprint_library(self) -> _Library:
        return _Library(_Blueprint(name, base) for name, base in _SERVER.items())

    def try_spawn_actor(self, blueprint: _Blueprint, transform: Any) -> Any:
        if self.refuse:
            return None
        self._next += 1
        actor = _Actor(self, self._next, blueprint)
        actor.transform = transform
        self.alive[actor.id] = actor
        return actor

    def by_role(self) -> dict[str, _Actor]:
        return {a.role: a for a in self.alive.values()}


@pytest.fixture
def map_offsets(monkeypatch: pytest.MonkeyPatch) -> tuple[float, float, float]:
    offsets = (1000.0, 2000.0, 10.0)
    monkeypatch.setattr(
        ReplayTrafficAction, "_map_offsets", lambda self: offsets, raising=True
    )
    return offsets


def _run(action: ReplayTrafficAction, world: _World, ticks: int, start: float = 0.0):
    """Tick *action* *ticks* times from scenario time *start*."""
    for k in range(ticks):
        action.tick(world, start + k * _TICK)  # type: ignore[arg-type]


def test_the_vehicles_are_placed_where_the_recording_has_them(
    dataset: Path, map_offsets: tuple[float, float, float]
) -> None:
    world = _World()
    action = ReplayTrafficAction(dataset)
    _run(action, world, 3)  # 0, 0.05 and 0.1 s into the recording
    (car,) = world.alive.values()  # the walker stays out by default
    assert car.type_id == "vehicle.mini.cooper"
    assert car.role.startswith("replay")
    assert action.replayed == {"car": car.role}
    # 0.1 s in: map (11, 0, 0.75) -> CARLA (11 - 1000, -(0 - 2000), 0.75 - 10),
    # the origin 0.75 below the box centre and 0.1 behind it.
    location = car.transform.location
    assert (location.x, location.y, location.z) == pytest.approx(
        (11.0 - 1000.0 - 0.1, 2000.0, 0.75 - 10.0 - 0.75)
    )
    assert car.velocity.x == pytest.approx(10.0)
    spawns = action.take_spawns()
    assert spawns == [(car.role, car.id)] and action.take_spawns() == []


def test_a_road_user_moves_from_the_first_tick(
    dataset: Path, map_offsets: tuple[float, float, float]
) -> None:
    """Placed at the recording's first sample, a moving car is already given
    its speed: held still, it would fall a tick behind the recording."""
    world = _World()
    action = ReplayTrafficAction(dataset)
    _run(action, world, 1)
    (car,) = world.alive.values()
    assert car.transform.location.x == pytest.approx(10.0 - 1000.0 - 0.1)
    assert car.velocity.x == pytest.approx(10.0)


def test_the_replay_ends_with_the_recording(
    dataset: Path, map_offsets: tuple[float, float, float]
) -> None:
    world = _World()
    action = ReplayTrafficAction(dataset, include_pedestrians=True)
    _run(action, world, 2)
    assert {a.type_id for a in world.alive.values()} == {
        "vehicle.mini.cooper",
        "walker.pedestrian.0015",
    }
    # 0.4 s of recording, held 0.05 s past its last frame.
    _run(action, world, 10, start=2 * _TICK)
    assert action.finished
    assert world.alive == {}
    assert len(action.take_despawns()) == 2
    _run(action, world, 2, start=12 * _TICK)
    assert action.state is ActionState.COMPLETE


def test_until_ends_the_replay_early(
    dataset: Path, map_offsets: tuple[float, float, float]
) -> None:
    world = _World()
    action = ReplayTrafficAction(dataset, until=ElapsedTimeCondition(0.1, label="stop"))
    _run(action, world, 4)
    assert action.state in (ActionState.END_TRANSITION, ActionState.COMPLETE)
    # Taken out as the run ends, not left to the end of the scenario.
    assert world.alive == {}
    assert action.replayed == {}


def test_a_repeating_replay_plays_the_recording_again(
    dataset: Path, map_offsets: tuple[float, float, float]
) -> None:
    forget_replay_roles()
    world = _World()
    action = ReplayTrafficAction(dataset, once=False)
    _run(action, world, 10)  # the recording is 0.4 s; its end is a run's
    assert action.state is ActionState.END_TRANSITION
    assert world.alive == {}
    assert [role for role, _ in action.take_spawns()] == ["replay1"]
    # Back in standby, the next trigger starts the recording over, naming
    # its road user afresh.
    _run(action, world, 2, start=10 * _TICK)
    assert not action.finished
    assert len(world.alive) == 1
    assert [role for role, _ in action.take_spawns()] == ["replay2"]


def test_start_time_skips_into_the_recording(
    dataset: Path, map_offsets: tuple[float, float, float]
) -> None:
    world = _World()
    action = ReplayTrafficAction(dataset, start_time_s=0.3)
    _run(action, world, 1)
    (car,) = world.alive.values()
    assert car.transform.location.x == pytest.approx(13.0 - 1000.0 - 0.1)


def test_a_road_user_unseen_for_a_while_is_hidden_then_shown_again(
    tmp_path: Path, map_offsets: tuple[float, float, float]
) -> None:
    root = write_t4_dataset(
        tmp_path / "Run.t4",
        {
            "car": (
                "car",
                [
                    (0, (0.0, 0.0, 0.0), 0.0),
                    (1, (1.0, 0.0, 0.0), 0.0),
                    (9, (9.0, 0.0, 0.0), 0.0),
                ],
            )
        },
        frames=10,
    )
    world = _World()
    action = ReplayTrafficAction(root, max_gap_s=0.5)
    _run(action, world, 6)  # to 0.25 s: past its first two samples
    (car,) = world.alive.values()
    assert not car.physics and car.transform.location.z < -400.0
    _run(action, world, 13, start=6 * _TICK)  # to 0.9 s: seen again
    assert car.physics and car.transform.location.x == pytest.approx(9.0 - 1000.0 - 0.1)
    assert list(world.alive.values()) == [car]  # the same actor


def test_replay_checks_only_included_kinds_at_setup(dataset: Path) -> None:
    world = _World()
    missing = {"car": "vehicle.absent"}
    with pytest.raises(ValueError, match="blueprint.*car"):
        check_required_blueprints(
            [ReplayTrafficAction(dataset, blueprints=missing)], world
        )
    partial = ReplayTrafficAction(dataset, blueprints=missing, include_pedestrians=True)
    check_required_blueprints([partial], world)
    assert not world.alive


def test_replay_checks_server_defaults_at_setup(
    dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delitem(_SERVER, "vehicle.mini.cooper")
    with pytest.raises(ValueError, match="blueprint.*car"):
        check_required_blueprints([ReplayTrafficAction(dataset)], _World())


def test_blueprints_name_a_kind_s_vehicle(
    dataset: Path, map_offsets: tuple[float, float, float]
) -> None:
    world = _World()
    action = ReplayTrafficAction(
        dataset, blueprints={"car": "vehicle.carlamotors.carlacola"}
    )
    _run(action, world, 1)
    assert [a.type_id for a in world.alive.values()] == [
        "vehicle.carlamotors.carlacola"
    ]
    with pytest.raises(ValueError, match="unknown kind 'tank'"):
        ReplayTrafficAction(dataset, blueprints={"tank": "vehicle.x"})


def test_a_road_user_that_cannot_be_placed_is_tried_again(
    dataset: Path,
    map_offsets: tuple[float, float, float],
    caplog: pytest.LogCaptureFixture,
) -> None:
    world = _World()
    world.refuse = True
    action = ReplayTrafficAction(dataset)
    with caplog.at_level(logging.WARNING):
        _run(action, world, 3)
    assert world.alive == {}
    # Retried every tick, so not a warning each time.
    assert not [r for r in caplog.records if "could not bring" in r.message]
    world.refuse = False
    _run(action, world, 1, start=3 * _TICK)
    assert len(world.alive) == 1


def test_a_reset_replays_from_the_start(
    dataset: Path, map_offsets: tuple[float, float, float]
) -> None:
    world = _World()
    action = ReplayTrafficAction(dataset)
    _run(action, world, 12)
    assert action.finished
    action.reset()
    assert not action.finished
    _run(action, world, 1)
    assert len(world.alive) == 1


@pytest.mark.parametrize(
    "kwargs",
    [{"start_time_s": -1.0}, {"max_gap_s": math.nan}, {"start_time_s": True}],
)
def test_bad_times_are_refused(dataset: Path, kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="must be finite and not negative"):
        ReplayTrafficAction(dataset, **kwargs)


def test_a_start_past_the_recording_s_end_is_refused(dataset: Path) -> None:
    # The dataset is 0.4 s long: from 60 s in, nothing would be replayed and
    # the action would just log that the recording ended (#3764).
    with pytest.raises(ValueError, match=r"start_time_s 60\.0 is past the end"):
        ReplayTrafficAction(dataset, start_time_s=60.0)
    # Its last frame is held for half a frame (0.05 s), and no longer.
    with pytest.raises(ValueError, match="past the end"):
        ReplayTrafficAction(dataset, start_time_s=0.46)


def test_a_start_at_the_recording_s_last_frame_is_kept(
    dataset: Path, map_offsets: tuple[float, float, float]
) -> None:
    # 0.4 s is the duration as written, though the timestamps' seconds round
    # it to just below; within the hold of the last frame, it still shows.
    for start_time_s in (0.4, 0.44):
        world = _World()
        action = ReplayTrafficAction(dataset, start_time_s=start_time_s)
        _run(action, world, 1)
        assert len(world.alive) == 1


@pytest.mark.parametrize("max_gap_s", [0, 0.0])
def test_a_max_gap_of_zero_is_refused(dataset: Path, max_gap_s: float) -> None:
    # Every interval would be a gap: road users would stand still and jump
    # at each sample (#3764).
    with pytest.raises(ValueError, match="max_gap_s must be positive"):
        ReplayTrafficAction(dataset, max_gap_s=max_gap_s)


def test_a_max_gap_below_the_frame_interval_is_refused(dataset: Path) -> None:
    # The dataset's frames are 0.1 s apart.
    with pytest.raises(ValueError, match="below the frame interval .*0.1 s"):
        ReplayTrafficAction(dataset, max_gap_s=0.05)


def test_a_max_gap_of_the_nominal_step_takes_a_long_recording_s_rounding(
    tmp_path: Path,
) -> None:
    """60 s at 10 Hz on exact 100000 us stamps: read as seconds, the median
    interval is a hair above 0.1 s, and max_gap_s=0.1 is still taken -- at
    construction and between every two samples (#3764)."""
    root = write_t4_dataset(
        tmp_path / "Run.t4",
        {"car": ("car", _straight(range(600), 0.0, 10.0))},
        frames=600,
    )
    recording = load_recording(root)
    assert recording.step_s != 0.1  # the rounding this is about
    ReplayTrafficAction(root, max_gap_s=0.1)
    (track,) = recording.tracks
    middles = (track.times_s[:-1] + track.times_s[1:]) / 2.0
    for t in middles:
        pose = track.pose_at(float(t), max_gap_s=0.1, hold_s=recording.hold_s)
        assert pose is not None and pose.vx == pytest.approx(10.0)


def test_a_max_gap_of_the_nominal_step_takes_a_t4_scene_s_ns_grid(
    tmp_path: Path,
) -> None:
    log = _write_log(
        tmp_path / "log.jsonl",
        EGO,
        CAR,
        *[_tick(100 + i, _state(2, 5.0 + i, 1.0)) for i in range(400)],
    )
    scene, _ = write_t4_scene(log, tmp_path / "out", with_map=False)
    recording = load_recording(scene)
    # Its 10 Hz grid, read from nanosecond stamps.
    assert recording.step_s == pytest.approx(0.1)
    ReplayTrafficAction(scene, max_gap_s=0.1)
    with pytest.raises(ValueError, match="below the frame interval"):
        ReplayTrafficAction(scene, max_gap_s=0.09)


def test_the_default_max_gap_takes_a_1_hz_recording_that_jitters(
    tmp_path: Path,
) -> None:
    root = write_t4_dataset(
        tmp_path / "Run.t4",
        {"car": ("car", [(k, (float(k), 0.0, 0.75), 0.0) for k in range(20)])},
        frames=20,
        step_us=1_000_000,
    )
    # A few microseconds either way on every frame.
    table = root / "0" / "annotation" / "sample.json"
    rows = json.loads(table.read_text())
    for k, row in enumerate(rows):
        row["timestamp"] += (7, -5, 3, -2, 6)[k % 5]
    table.write_text(json.dumps(rows))
    recording = load_recording(root)
    assert recording.step_s > 1.0
    ReplayTrafficAction(root)  # max_gap_s=1.0
    with pytest.raises(ValueError, match=r"give at least 1, or about 1\.5 "):
        ReplayTrafficAction(root, max_gap_s=0.5)


def test_a_max_gap_of_the_frame_interval_interpolates(
    dataset: Path, map_offsets: tuple[float, float, float]
) -> None:
    step_s = load_recording(dataset).step_s
    world = _World()
    action = ReplayTrafficAction(dataset, max_gap_s=step_s)
    _run(action, world, 2)  # 0.05 s: half way between its first two samples
    (car,) = world.alive.values()
    assert car.transform.location.x == pytest.approx(10.5 - 1000.0 - 0.1)
    assert car.velocity.x == pytest.approx(10.0)


# -- role names across runs (#3331) ------------------------------------------


def _two_cars(root: Path) -> Path:
    return write_t4_dataset(
        root,
        {
            "car": ("vehicle.car", _straight(range(5), 10.0, 10.0)),
            "car2": ("vehicle.car", _straight(range(5), 30.0, 10.0)),
        },
    )


def _roles(action: ReplayTrafficAction, world: _World, ticks: int = 3) -> list[str]:
    _run(action, world, ticks)
    return [role for role, _ in action.take_spawns()]


def test_two_replays_of_one_run_never_share_a_name(
    tmp_path: Path, map_offsets: tuple[float, float, float]
) -> None:
    forget_replay_roles()
    world = _World()
    first = ReplayTrafficAction(_two_cars(tmp_path / "A.t4"))
    second = ReplayTrafficAction(_two_cars(tmp_path / "B.t4"))
    assert _roles(first, world) == ["replay1", "replay2"]
    assert _roles(second, world) == ["replay3", "replay4"]


def test_each_run_names_its_road_users_from_replay1(
    tmp_path: Path, map_offsets: tuple[float, float, float]
) -> None:
    """A case of a batch (or of an in-process multirun) names the road users
    it replays as it would alone, whatever ran before it in the process: the
    names are its WOSAC object ids, which a scenario's rollouts must share
    (#3331).  Through run_scenario, so the runner has to start the count
    again, not only a test."""
    from .test_scenario_runner import _make_runner, _mock_scenario

    class _Stop(Exception):
        pass

    dataset = _two_cars(tmp_path / "Run.t4")
    # An earlier run in the process replayed the same recording.
    _roles(ReplayTrafficAction(dataset), _World())

    runner = _make_runner(None)
    runner.output_dir = tmp_path
    runner._world = MagicMock()
    roles: list[str] = []

    def setup() -> None:
        roles.extend(_roles(ReplayTrafficAction(dataset), _World()))
        raise _Stop  # enough: the names are all this run is asked for

    scenario = _mock_scenario()
    scenario.setup.side_effect = setup
    with pytest.raises(_Stop):
        runner.run_scenario(scenario, reset_world=False)

    assert roles == ["replay1", "replay2"]


def test_a_refused_spawn_keeps_its_name(
    tmp_path: Path, map_offsets: tuple[float, float, float]
) -> None:
    """A spawn the server refuses, tried again on a later tick, brings its
    road user in under the name it was first tried with: a rollout in which
    one spawn failed names each road user as one in which none did (#3331,
    #3422)."""

    class _RefusesOnce(_World):
        def __init__(self) -> None:
            super().__init__()
            self.refused = False

        def try_spawn_actor(self, blueprint: _Blueprint, transform: Any) -> Any:
            if not self.refused:
                self.refused = True
                return None
            return super().try_spawn_actor(blueprint, transform)

    forget_replay_roles()
    clean = ReplayTrafficAction(_two_cars(tmp_path / "Clean.t4"))
    _run(clean, _World(), 3)
    forget_replay_roles()
    world = _RefusesOnce()
    action = ReplayTrafficAction(_two_cars(tmp_path / "Run.t4"))
    _run(action, world, 3)
    spawns = action.take_spawns()
    assert world.refused
    # What the log needs to say which recorded road user each is.
    assert {action.recorded_track(role) for role, _ in spawns} == set(action.replayed)
    assert action.recorded_track("npc1") is None
    # Each track keeps the name it has when no spawn is refused.
    assert (
        action.replayed
        == clean.replayed
        == {
            "car": "replay1",
            "car2": "replay2",
        }
    )
    assert sorted(role for role, _ in spawns) == ["replay1", "replay2"]
    # Each actor answers to the name it was recorded under.
    assert {role: world.alive[actor_id].role for role, actor_id in spawns} == {
        "replay1": "replay1",
        "replay2": "replay2",
    }
