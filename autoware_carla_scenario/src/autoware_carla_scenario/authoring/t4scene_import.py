"""``scenario-document import-t4scene``: a recorded T4Scene as a scenario.

A T4Scene (docs/t4_scene.md) is what a drive was: where the ego and everyone
else were, what the lights showed, on which map.  As a scenario it is that
drive with the ego's place taken by the stack under test:

* the ego starts where the recorded one was, as fast, and is sent where the
  recorded one was going;
* every other road user is replayed from the scene
  (:class:`~..actions.replay_traffic.ReplayTrafficAction`), whatever the ego
  does: on the recording's clock, or, for a case of the ``reproducer`` mode, by
  the ego's place along the recorded one's drive;
* each traffic light shows what the recording saw it show, as the phases of one
  signal controller;
* the map is the scene's own Lanelet2 map, and the OpenDRIVE a simulator drives
  on is generated from it (``map.generate_xodr``).

A scene may start before the part of it that is to be driven, and end after it:
its ``episode_start_ns:`` and ``episode_end_ns:`` tags say so, and bound the
scenario.  A closed-loop case of a dataset names them otherwise: a
``t4_range_list.v1`` list gives each case's scene, first row and number of rows.

What the run is *judged* on is not in a T4Scene.  The document passes when the
recorded time is over and fails on a collision; anything more is the author's to
add.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import shutil
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Union

import numpy as np
import numpy.typing as npt

from ..atomic_file import write_text_atomically

if TYPE_CHECKING:
    import lanelet2
    from t4scene import T4Scene
    from t4scene.data.map import MapData
    from t4scene.protobuf import MapResourceStore

    from ..replay import Recording
    from .models import (
        DocumentParameter,
        GoalSpec,
        ScenarioDocument,
        SignalControllerRef,
        SpawnSpec,
    )
    from .vehicle_info import VehicleInfo

logger = logging.getLogger(__name__)

__all__ = [
    "ImportedScene",
    "SceneCase",
    "T4SceneImportError",
    "import_t4_scene",
    "scene_cases",
]

#: The files written beside the document.
DOCUMENT_FILE = "document.yaml"
RECORDING_FILE = "recording.t4scene.pb"
SOURCE_FILE = "source.json"
MAP_DIRECTORY = "map"

#: The list of closed-loop cases read: a scene, its first row and its rows each.
RANGE_LIST_FORMAT = "t4_range_list.v1"

#: How a closed-loop case plays its recording: by the clock, as Autoware's
#: perception replayer does (the default), or by where the ego is on it.
REPRODUCER = "reproducer"
PERCEPTION_MODES = ("replayer", REPRODUCER)

#: The name of the signal controller that plays the recorded lights.
SIGNALS = "recorded_signals"

#: The vehicle the ego runs as unless another is asked for.
DEFAULT_VEHICLE_TYPE = "vehicle.lincoln.mkz"

#: How far the last phase outlasts the recording: a controller cycles, and the
#: recorded lights are not to start over (s).
_LAST_PHASE_S = 3600.0

#: How many times as long as recorded a run by the ego's place may take: the
#: devkit's closed loop allows as many.
_BY_PLACE_TIMEOUT = 3.0

#: How far a pose may head from a lane and still be on it (rad).
_LANE_HEADING_RAD = math.radians(60.0)
#: How much farther a lane of the recorded route may be than another and still
#: be taken: lanes overlap in a junction (m).
_ROUTE_PREFERENCE_M = 1.0
#: How far from a lane's centreline a pose may be and still be on it (m).
_LANE_DISTANCE_M = 5.0
#: The lanelets a vehicle may start on or be sent to.
_LANE_SUBTYPES = ("road", "road_shoulder", "bus_lane")

#: Over how long a recorded pedestrian's speed is taken (s): between two
#: frames it is mostly the perception's noise.
_WALK_WINDOW_S = 1.0


class T4SceneImportError(ValueError):
    """A scene that cannot be made a scenario, saying what it lacks."""


@dataclass(frozen=True)
class SceneCase:
    """A scene to import, and the rows of it to drive.

    Attributes:
        path: The T4Scene's file.
        rows: ``(first row, number of rows)``; ``None`` leaves them to the
            scene's episode tags.
        perception_mode: How a closed-loop list wants the other road users run
            (:data:`PERCEPTION_MODES`), where it says; ``replayer`` else.
    """

    path: Path
    rows: Optional[tuple[int, int]] = None
    perception_mode: Optional[str] = None


@dataclass(frozen=True)
class ImportedScene:
    """What :func:`import_t4_scene` wrote.

    Attributes:
        document: The scenario document's path.
        notes: What the document does not hold as the recording had it.
    """

    document: Path
    notes: tuple[str, ...]


@dataclass(frozen=True)
class _Window:
    """The rows of a scene a scenario drives, ``[first, last]``."""

    first: int
    last: int
    start_s: float
    duration_s: float


def import_t4_scene(
    case: SceneCase,
    output_dir: Path,
    *,
    map_path: Optional[Path] = None,
    document_id: Optional[str] = None,
    vehicle_type: str = DEFAULT_VEHICLE_TYPE,
    minimum_turning_radius_m: Optional[float] = None,
    vehicle_info: Union[str, Path, Mapping[str, Any], None] = None,
) -> ImportedScene:
    """Write *case* as a scenario into *output_dir*.

    Args:
        case: The scene, and the rows of it to drive (:func:`scene_cases`).
        output_dir: Gets the document, the recording, the map and a
            ``source.json`` naming the scene and the rows the scenario drives.
        map_path: The scene's map (a ``MapResource`` ``.pb``), where it is
            neither beside the scene nor in the dataset holding it.
        document_id: The scenario's id; the scene's, in snake case, without one.
        vehicle_type: The CARLA blueprint the ego runs as.
        minimum_turning_radius_m: How tight the ego turns, which no T4Scene says.
        vehicle_info: The recorded vehicle's Autoware description (a
            ``vehicle_info.param.yaml``, or its parameters): its
            ``wheel_base``, ``wheel_tread`` and ``max_steer_angle`` give the
            ego's turning radius where *minimum_turning_radius_m* does not,
            and its track (:func:`~.vehicle_info.read_vehicle_info`).

    Raises:
        T4SceneImportError: If the scene lacks what a scenario needs, its map is
            not found, or its perception mode is none of
            :data:`PERCEPTION_MODES`.
        ValueError: If *vehicle_info* lacks a usable ``wheel_base``,
            ``wheel_tread`` or ``max_steer_angle``.
        FileNotFoundError: If the scene, *map_path* or *vehicle_info* does not
            exist.
    """
    from t4scene import T4Scene  # noqa: PLC0415
    from t4scene.protobuf import t4_scene_pb2  # noqa: PLC0415

    # Registers Autoware's regulatory elements, which the map is made of.
    import autoware_lanelet2_extension_python.regulatory_elements  # noqa: F401, PLC0415

    from ..replay import load_recording  # noqa: PLC0415
    from .persistence import save_document  # noqa: PLC0415
    from .vehicle_info import read_vehicle_info  # noqa: PLC0415

    described = None if vehicle_info is None else read_vehicle_info(vehicle_info)
    scene_path = Path(case.path)
    mode = PERCEPTION_MODES[0] if case.perception_mode is None else case.perception_mode
    if mode not in PERCEPTION_MODES:
        raise T4SceneImportError(
            f"{scene_path}: an unknown perception_mode {mode!r} (one of "
            f"{', '.join(PERCEPTION_MODES)})"
        )
    by_place = mode == REPRODUCER
    if not scene_path.is_file():
        raise FileNotFoundError(f"no such file: {scene_path}")
    try:
        message = t4_scene_pb2.T4Scene.FromString(scene_path.read_bytes())
    except Exception as error:  # noqa: BLE001 -- protobuf's own, by backend
        raise T4SceneImportError(f"{scene_path}: not a T4Scene ({error})") from error
    store = _map_store(message, scene_path, map_path)
    try:
        scene = T4Scene.from_proto(message, map_resources=store)
    except ValueError as error:
        raise T4SceneImportError(f"{scene_path}: {error}") from error
    recording = load_recording(scene_path)

    notes: list[str] = []
    window = _window(scene, case.rows)
    document = _document(
        scene,
        recording,
        window,
        notes,
        document_id=document_id,
        vehicle_type=vehicle_type,
        minimum_turning_radius_m=minimum_turning_radius_m,
        described=described,
        by_place=by_place,
    )

    output = Path(output_dir).expanduser().resolve()
    directory = output / MAP_DIRECTORY
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "lanelet2_map.osm").write_bytes(_osm(scene))
    write_text_atomically(
        directory / "map_projector_info.yaml", "projector_type: Local\n"
    )
    copied = output / RECORDING_FILE
    if copied != scene_path.resolve():
        shutil.copyfile(scene_path, copied)
    document.map.directory = str(directory)
    for action in document.actions:
        if action.type == "replay_traffic":
            action.params["path"] = str(copied)
    metadata = scene.scene_metadata
    write_text_atomically(
        output / SOURCE_FILE,
        json.dumps(
            {
                "scene_id": metadata.scene_id,
                "recording_id": metadata.recording_id,
                "tags": list(metadata.tags or ()),
                "perception_mode": mode,
                "start_row": window.first,
                "num_rows": window.last - window.first + 1,
                "start_time_ns": int(scene.timestamps_ns[window.first]),
                "end_time_ns": int(scene.timestamps_ns[window.last]),
            },
            indent=2,
        )
        + "\n",
    )
    return ImportedScene(save_document(document, output / DOCUMENT_FILE), tuple(notes))


# ---------------------------------------------------------------------------
# Finding the files
# ---------------------------------------------------------------------------


def scene_cases(source: Path, scene_id: Optional[str] = None) -> list[SceneCase]:
    """The scenes *source* holds: itself when it is a T4Scene, every scene of a
    dataset's ``index.json``, or every span of a ``t4_range_list.v1`` list.

    *scene_id* keeps a dataset's or a list's cases of that scene.

    Raises:
        T4SceneImportError: If *source* is neither, or has no such scene.
        FileNotFoundError: If *source*, or a scene it names, does not exist.
    """
    source = Path(source)
    if not source.is_file():
        raise FileNotFoundError(f"no such file: {source}")
    if source.suffix != ".json":
        if scene_id is not None:
            raise T4SceneImportError(
                f"a scene id ({scene_id!r}) picks a scene of a dataset, and "
                f"{source} is one scene"
            )
        return [SceneCase(source)]
    spec = _json_object(source)
    if "dataset_index" in spec:
        cases = _range_list(source, spec)
    else:
        cases = {name: [SceneCase(p)] for name, p in _scenes(source, spec).items()}
    if scene_id is not None:
        if scene_id not in cases:
            shown = ", ".join(sorted(cases)[:10]) + (", ..." if len(cases) > 10 else "")
            raise T4SceneImportError(f"{source} has no {scene_id!r}; it has: {shown}")
        return cases[scene_id]
    return [case for held in cases.values() for case in held]


def _scenes(source: Path, index: Mapping[str, Any]) -> dict[str, Path]:
    """The files of the scenes of the dataset *index*, read from *source*."""
    samples = index.get("samples")
    scenes = {
        str(s["scene_id"]): _inside(source, str(s["path"]))
        for s in (samples if isinstance(samples, list) else [])
        if isinstance(s, dict) and "scene_id" in s and "path" in s
    }
    if not scenes:
        raise T4SceneImportError(f"{source} lists no scenes: not a dataset's index")
    return scenes


def _range_list(source: Path, spec: Mapping[str, Any]) -> dict[str, list[SceneCase]]:
    """The cases of each scene of a ``t4_range_list.v1`` list."""
    spans = spec.get("spans")
    if spec.get("format") != RANGE_LIST_FORMAT or not isinstance(spans, list):
        raise T4SceneImportError(
            f"{source} is a {spec.get('format')!r} list, not a {RANGE_LIST_FORMAT} one"
        )
    index = (source.parent / str(spec["dataset_index"])).resolve()
    if not index.is_file():
        raise FileNotFoundError(f"{source}: no such dataset index: {index}")
    if hashlib.sha256(index.read_bytes()).hexdigest() != spec.get("sha256"):
        raise T4SceneImportError(
            f"{source}: {index} is not the dataset index the list was written for"
        )
    scenes = _scenes(index, _json_object(index))
    cases: dict[str, list[SceneCase]] = {}
    for span in spans:
        try:
            name = str(span["scene_id"])
            rows = (
                int(span["start_row"]),
                int(span.get("num_rows", spec.get("num_rows"))),
            )
            case = SceneCase(scenes[name], rows, span.get("perception_mode"))
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise T4SceneImportError(f"{source}: a bad span: {span!r}") from error
        cases.setdefault(name, []).append(case)
    if not cases:
        raise T4SceneImportError(f"{source} selects nothing")
    return cases


def _inside(index: Path, name: str) -> Path:
    """The file *name* of the dataset *index* describes, and not one outside."""
    # A dataset may keep its files elsewhere than its index.
    root = (index.parent / str(_json_object(index).get("storage_root", "."))).resolve()
    path = (root / name).resolve()
    if root not in path.parents:
        raise T4SceneImportError(f"{index} names a file outside its dataset: {name}")
    if not path.is_file():
        raise T4SceneImportError(f"{index} names {name}, which is not there")
    return path


def _json_object(path: Path) -> dict[str, Any]:
    try:
        index = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise T4SceneImportError(f"{path}: cannot be read ({error})") from error
    return index if isinstance(index, dict) else {}


def _map_store(
    message: Any, scene_path: Path, map_path: Optional[Path]
) -> "MapResourceStore":
    """A store holding the map *message* refers to."""
    from t4scene.protobuf import MapResourceStore, t4_scene_pb2  # noqa: PLC0415

    digest = str(message.map.sha256)
    if not digest:
        raise T4SceneImportError(
            f"{scene_path} has no map, and a scenario is placed on one"
        )
    found = map_path if map_path is not None else _find_map(scene_path, digest)
    if found is None:
        raise T4SceneImportError(
            f"{scene_path}: its map {digest[:12]}... is neither beside it nor in a "
            "dataset holding it; give it with --map"
        )
    if not Path(found).is_file():
        raise FileNotFoundError(f"no such file: {found}")
    store = MapResourceStore()
    try:
        held = store.register(
            t4_scene_pb2.MapResource.FromString(Path(found).read_bytes())
        )
    except Exception as error:  # noqa: BLE001 -- protobuf's own, by backend
        raise T4SceneImportError(f"{found}: not a T4Scene map ({error})") from error
    if held != digest:
        raise T4SceneImportError(
            f"{found} is the map {held[:12]}..., not {scene_path.name}'s "
            f"({digest[:12]}...)"
        )
    return store


def _find_map(scene_path: Path, digest: str) -> Optional[Path]:
    """The map *digest* beside the scene, as ``scenario-t4scene`` writes it, or
    in the dataset whose ``index.json`` is in a directory above it."""
    from ..t4_scene import MAP_SUFFIX, SCENE_SUFFIX  # noqa: PLC0415

    if scene_path.name.endswith(SCENE_SUFFIX):
        stem = scene_path.name[: -len(SCENE_SUFFIX)]
        beside = scene_path.with_name(stem + MAP_SUFFIX)
        if beside.is_file():
            return beside
    for directory in scene_path.resolve().parents:
        index = directory / "index.json"
        if not index.is_file():
            continue
        maps = _json_object(index).get("maps")
        if isinstance(maps, dict) and digest in maps:
            return _inside(index, str(maps[digest]))
    return None


def _map_data(scene: "T4Scene") -> "MapData":
    """The scene's map, which :func:`_map_store` had it decoded with."""
    from t4scene.data.map import MapData  # noqa: PLC0415

    if not isinstance(scene.map, MapData):
        raise T4SceneImportError(
            f"{scene.scene_metadata.scene_id}: the scene's map was not read"
        )
    return scene.map


#: How far the scene's wheelbase may be from the vehicle_info's before the
#: import says the two describe different vehicles (m).
_WHEELBASE_TOLERANCE_M = 0.01


def _turning_radius(
    wheelbase: Optional[float],
    given: Optional[float],
    described: Optional["VehicleInfo"],
    notes: list[str],
) -> Optional[float]:
    """How tight the ego turns, which no T4Scene says, and a note of where the
    number came from: *given* (``--minimum-turning-radius``), else the
    vehicle description's (*described*, ``--vehicle-info``), else none.

    The description's steering angle is applied to the recorded
    *wheelbase*, where the scene gives one, and its track, so that the
    document describes one vehicle: the recorded one, steering as the
    description says.

    A fixed default per kind of vehicle, or the tightest turn the recording
    takes, would be a guess (the tightest turn taken is not the tightest
    possible), so neither stands in (#4644)."""
    from .vehicle_info import turning_radius_m  # noqa: PLC0415

    if given is not None:
        notes.append(
            f"the ego turns no tighter than {given} m, as --minimum-turning-radius "
            "says" + (" (over the vehicle_info's)" if described is not None else "")
        )
        return given
    if described is None:
        notes.append(
            "how tight the ego turns is not in a T4Scene, and the STL driver (a "
            "preview's) asks for it: give --vehicle-info (the vehicle's "
            "vehicle_info.param.yaml) or --minimum-turning-radius"
        )
        return None
    if wheelbase is None:
        wheelbase = described.wheelbase_m
    elif abs(wheelbase - described.wheelbase_m) > _WHEELBASE_TOLERANCE_M:
        notes.append(
            f"the vehicle_info's wheelbase, {described.wheelbase_m} m, differs "
            f"from the scene's, {wheelbase} m: its steering angle is applied to "
            "the scene's wheelbase"
        )
    radius = round(
        turning_radius_m(
            wheelbase, described.wheel_tread_m, described.max_steer_angle_rad
        ),
        3,
    )
    notes.append(
        f"the ego turns no tighter than {radius} m, from the vehicle_info's "
        "max_steer_angle and wheel_tread"
    )
    return radius


def _osm(scene: "T4Scene") -> bytes:
    """The scene's map as a Lanelet2 file in the scene's ``map`` frame."""
    from t4scene.protobuf import MapResourceStore  # noqa: PLC0415

    return bytes(MapResourceStore().export_map(_map_data(scene)).data)


# ---------------------------------------------------------------------------
# The document
# ---------------------------------------------------------------------------


def _document(
    scene: "T4Scene",
    recording: "Recording",
    window: _Window,
    notes: list[str],
    *,
    document_id: Optional[str],
    vehicle_type: str,
    minimum_turning_radius_m: Optional[float],
    described: Optional["VehicleInfo"],
    by_place: bool,
) -> "ScenarioDocument":
    from .models import (  # noqa: PLC0415
        ActionNode,
        Assertions,
        ConditionNode,
        Entity,
        MapRef,
        ScenarioDocument,
        SpecifiedVehicle,
    )

    metadata = scene.scene_metadata
    ego = scene.ego
    name = str(metadata.scene_id or "recorded scene")
    if ego is None or ego.poses_3d is None or ego.shape is None:
        raise T4SceneImportError(f"{name}: the scene has no ego poses or no ego shape")
    lanelet_map = _map_data(scene).lanelet_map
    route = _route_lanes(scene, window.first)
    poses = _map_poses(scene)

    shape = ego.shape
    length, width, front = shape.length, shape.width, shape.base_link_to_front
    if length is None or width is None or front is None:
        raise T4SceneImportError(
            f"{name}: the ego's shape lacks its length, its width or its "
            "base_link_to_front"
        )
    # The scene's poses are base_link's, on the rear axle; a vehicle is placed
    # by its middle.
    ahead = float(front) - float(length) / 2.0
    spawn = _spawn(lanelet_map, poses, window.first, ahead, route)
    if spawn is None:
        raise T4SceneImportError(f"{name}: the ego starts on no lane of the map")
    goal = _goal(scene, lanelet_map, poses, window, ahead, route)
    if goal is None:
        notes.append("the ego has no goal: it ends on no lane of the map")
    wheelbase = None if shape.wheel_base is None else float(shape.wheel_base)
    radius = _turning_radius(wheelbase, minimum_turning_radius_m, described, notes)

    ignored = sorted(
        t.partition(":")[2]
        for t in metadata.tags or ()
        if t.startswith("ignored_track_id:")
    )
    if ignored:
        notes.append(
            "the scene's judges ignore some road users, which are replayed and "
            f"collided with like any other: {', '.join(ignored)}"
        )

    controller = _signals(scene, lanelet_map, window, notes, whole=by_place)
    replay: dict[str, Any] = {
        "path": RECORDING_FILE,
        "start_time_s": round(window.start_s, 3),
        "include_pedestrians": True,
        # A road user unseen for a few frames is still there.
        "max_gap_s": max(1.0, round(1.5 * recording.step_s, 3)),
    }
    over = ConditionNode(
        id="recorded_time_over",
        type="elapsed_time",
        params={"duration_seconds": round(window.duration_s, 2)},
    )
    if by_place:
        # How long the recording takes is the ego's doing: the replay's own end
        # is what the run waits for.
        replay["end_time_s"] = round(window.start_s + window.duration_s, 3)
        replay["follow"] = "ego"
        if controller is not None:
            replay["signal_controller"] = SIGNALS
        over = ConditionNode(
            id="recording_over",
            type="action_state",
            params={"action": "recorded_traffic", "state": "completeState"},
        )
    document = ScenarioDocument(
        id=document_id or _snake_case(name),
        title=name,
        description=(
            f"Recorded scene {name}, {window.duration_s:.1f} s from "
            f"{window.start_s:.1f} s into it.  Its road users are replayed "
            + (
                "by where the ego is on the recorded drive"
                if by_place
                else "on its clock"
            )
            + ": they do not react to the ego."
        ),
        timeout_seconds=round(
            (_BY_PLACE_TIMEOUT if by_place else 2.0) * window.duration_s, 2
        ),
        map=MapRef(
            group="",
            name=_camel_case(name),
            generate_xodr=True,
            traffic_signal_controllers=[controller] if controller else [],
        ),
        entities=[
            Entity(
                id="ego",
                kind="ego",
                title="Ego",
                vehicle_type=vehicle_type,
                initial_speed_kmh=round(_speed(scene, poses, window.first) * 3.6, 2),
                spawn=spawn,
                goal=goal,
                specified_vehicle=SpecifiedVehicle(
                    length_m=float(length),
                    width_m=float(width),
                    wheelbase_m=(
                        wheelbase
                        if wheelbase is not None or described is None
                        else described.wheelbase_m
                    ),
                    wheel_tread_m=(
                        None if described is None else described.wheel_tread_m
                    ),
                    minimum_turning_radius_m=radius,
                ),
            )
        ],
        actions=[
            ActionNode(
                id="recorded_traffic",
                type="replay_traffic",
                title="Recorded road users",
                phase="init",
                params=replay,
            )
        ],
        parameters=_bounds(recording),
        assertions=Assertions(
            **{
                "pass": [over],
                "fail": [ConditionNode(id="ego_collision", type="collision")],
            }
        ),
    )
    document.sync_layout()
    return document


def _snake_case(name: str) -> str:
    """*name* as a scenario id: lower snake case, starting with a letter."""
    words = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return words if words[:1].isalpha() else f"scene_{words}".rstrip("_")


def _camel_case(name: str) -> str:
    """*name* as a map's: no CARLA town is called that."""
    words = (w for w in _snake_case(name).split("_") if w)
    return "".join(w[:1].upper() + w[1:] for w in words) + "Map"


def _window(scene: "T4Scene", rows: Optional[tuple[int, int]]) -> _Window:
    """*rows* (the first, and how many), else the episode the tags name, else
    the whole scene."""
    name = scene.scene_metadata.scene_id
    times = np.asarray(scene.timestamps_ns, dtype=np.int64)
    first, last = 0, len(times) - 1
    if rows is not None:
        first, last = rows[0], rows[0] + rows[1] - 1
    else:
        tags = list(scene.scene_metadata.tags or ())
        start, end = _tag_ns(tags, "episode_start_ns"), _tag_ns(tags, "episode_end_ns")
        step = int(times[1] - times[0]) if len(times) > 1 else 0
        if start is not None:
            first = int(np.searchsorted(times, start))
            if first == len(times) or int(times[first]) - start >= step:
                raise T4SceneImportError(f"{name}: no row at its episode's start")
        if end is not None:
            # The end is left out of the episode, as its start is in it.
            last = int(np.searchsorted(times, end)) - 1
            if end - int(times[-1]) > step:
                raise T4SceneImportError(f"{name}: it ends before its episode does")
    if not 0 <= first < last < len(times):
        raise T4SceneImportError(
            f"{name}: rows {first} to {last} are not two or more of its {len(times)}"
        )
    return _Window(
        first,
        last,
        float(times[first] - times[0]) * 1e-9,
        float(times[last] - times[first]) * 1e-9,
    )


def _tag_ns(tags: Iterable[str], key: str) -> Optional[int]:
    values = {t.partition(":")[2] for t in tags if t.startswith(f"{key}:")}
    if not values:
        return None
    if len(values) > 1:
        raise T4SceneImportError(f"the scene has several {key} tags: {sorted(values)}")
    (value,) = values
    try:
        return int(value)
    except ValueError:
        raise T4SceneImportError(
            f"the scene's {key} tag is not an integer: {value!r}"
        ) from None


# -- the ego -----------------------------------------------------------------


def _map_poses(scene: "T4Scene") -> npt.NDArray[np.float64]:
    """The ego's ``[T, 4, 4]`` poses in the ``map`` frame, NaN where unknown."""
    assert scene.ego is not None  # noqa: S101 -- _document checked it
    return _in_map(scene, scene.ego.poses_3d)


def _in_map(scene: "T4Scene", poses: Any) -> npt.NDArray[np.float64]:
    known = np.ma.filled(np.ma.asarray(poses, dtype=np.float64), np.nan)
    if scene.global_origin_3d is None:
        return np.asarray(known, dtype=np.float64)
    origin = np.asarray(scene.global_origin_3d, dtype=np.float64)
    return np.asarray(origin @ known, dtype=np.float64)


def _planar(pose: npt.NDArray[np.float64], ahead: float) -> tuple[float, float, float]:
    """``(x, y, yaw)`` of the point *ahead* of *pose* (m)."""
    yaw = math.atan2(float(pose[1, 0]), float(pose[0, 0]))
    return (
        float(pose[0, 3]) + ahead * math.cos(yaw),
        float(pose[1, 3]) + ahead * math.sin(yaw),
        yaw,
    )


def _speed(scene: "T4Scene", poses: npt.NDArray[np.float64], row: int) -> float:
    """How fast the recorded ego was at *row* (m/s)."""
    assert scene.ego is not None  # noqa: S101 -- _document checked it
    if scene.ego.velocities_3d is not None:
        velocity = np.ma.filled(
            np.ma.asarray(scene.ego.velocities_3d, dtype=np.float64)[row], np.nan
        )
        if bool(np.all(np.isfinite(velocity[:2]))):
            return float(np.hypot(velocity[0], velocity[1]))
    dt = float(scene.timestamps_ns[row + 1] - scene.timestamps_ns[row]) * 1e-9
    moved = float(np.hypot(*(poses[row + 1, :2, 3] - poses[row, :2, 3])))
    return moved / dt if math.isfinite(moved) else 0.0


def _route_lanes(scene: "T4Scene", row: int) -> tuple[int, ...]:
    """The lanelets of the route the ego followed at *row*, in order."""
    route = scene.routes[row] if scene.routes is not None else None
    if route is None:
        return ()
    return tuple(
        int(segment.preferred_lane_id)
        for segment in route.segments
        if segment.preferred_lane_id is not None
    )


def _lane_at(
    lanelet_map: "lanelet2.core.LaneletMap",
    at: tuple[float, float, float],
    route: Sequence[int],
) -> Optional[tuple[int, float, float, float]]:
    """``(lanelet id, s, t, heading off the lane)`` of the point *at*."""
    from ..coordinate.transform import _project_to_centerline  # noqa: PLC0415
    from ..kinematics.angle import normalize_angle_rad  # noqa: PLC0415

    x, y, yaw = at
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(yaw)):
        return None
    preferred = frozenset(route)
    best: Optional[tuple[float, tuple[int, float, float, float]]] = None
    for lanelet in lanelet_map.laneletLayer:
        attributes = lanelet.attributes
        subtype = attributes["subtype"] if "subtype" in attributes else ""
        if subtype not in _LANE_SUBTYPES:
            continue
        points = [(p.x, p.y, p.z) for p in lanelet.centerline]
        xy = np.asarray(points, dtype=np.float64)[:, :2]
        low, high = xy.min(axis=0) - _LANE_DISTANCE_M, xy.max(axis=0) + _LANE_DISTANCE_M
        if not (low[0] <= x <= high[0] and low[1] <= y <= high[1]):
            continue
        s, t, along = _project_to_centerline(points, x, y)
        heading = normalize_angle_rad(yaw - along)
        if abs(heading) > _LANE_HEADING_RAD:
            continue
        # The distance to the line's points, not t: past an end t is small.
        distance = _distance_to_line(xy, x, y)
        if distance > _LANE_DISTANCE_M:
            continue
        cost = distance + (0.0 if lanelet.id in preferred else _ROUTE_PREFERENCE_M)
        if best is None or cost < best[0]:
            best = (cost, (int(lanelet.id), s, t, heading))
    return None if best is None else best[1]


def _distance_to_line(line: npt.NDArray[np.float64], x: float, y: float) -> float:
    a, b = line[:-1], line[1:]
    d = b - a
    length2 = np.maximum(np.sum(d * d, axis=1), 1e-12)
    along = np.clip(np.sum((np.array([x, y]) - a) * d, axis=1) / length2, 0.0, 1.0)
    foot = a + along[:, None] * d
    return float(np.min(np.hypot(foot[:, 0] - x, foot[:, 1] - y)))


def _spawn(
    lanelet_map: "lanelet2.core.LaneletMap",
    poses: npt.NDArray[np.float64],
    row: int,
    ahead: float,
    route: Sequence[int],
) -> "Optional[SpawnSpec]":
    from .models import SpawnSpec, SValue  # noqa: PLC0415

    lane = _lane_at(lanelet_map, _planar(poses[row], ahead), route)
    if lane is None:
        return None
    lanelet_id, s, t, heading = lane
    return SpawnSpec(
        mode="fixed",
        lanelet_id=lanelet_id,
        s=SValue(value=round(s, 3)),
        t=round(t, 3),
        heading=round(heading, 4),
    )


def _goal(
    scene: "T4Scene",
    lanelet_map: "lanelet2.core.LaneletMap",
    poses: npt.NDArray[np.float64],
    window: _Window,
    ahead: float,
    route: Sequence[int],
) -> "Optional[GoalSpec]":
    """Where the recorded ego was going: its goal, else the end of its route,
    else where the recording leaves it."""
    import lanelet2  # noqa: PLC0415

    from .models import GoalSpec  # noqa: PLC0415

    if scene.goal_poses_3d is not None:
        goal = _in_map(scene, scene.goal_poses_3d)[window.first]
        lane = _lane_at(lanelet_map, _planar(goal, 0.0), route)
        if lane is not None:
            return GoalSpec(lanelet_id=lane[0], s=round(lane[1], 3))
    if route and route[-1] in lanelet_map.laneletLayer:
        line = lanelet2.geometry.to2D(lanelet_map.laneletLayer[route[-1]].centerline)
        length = float(lanelet2.geometry.length(line))
        return GoalSpec(lanelet_id=route[-1], s=math.floor(length * 1e3) / 1e3)
    lane = _lane_at(lanelet_map, _planar(poses[window.last], ahead), route)
    return None if lane is None else GoalSpec(lanelet_id=lane[0], s=round(lane[1], 3))


# -- the lights --------------------------------------------------------------


def _signals(
    scene: "T4Scene",
    lanelet_map: "lanelet2.core.LaneletMap",
    window: _Window,
    notes: list[str],
    *,
    whole: bool,
) -> "Optional[SignalControllerRef]":
    """The recorded lights, as a controller's phases: one from the start, which
    states every light, and one at each time some change, which states those.

    A light not seen for a while keeps what it last showed, and before it is
    first seen shows what it then does.  One the recording never saw is off:
    left alone, the simulator would cycle it.

    With *whole* every phase states every light: a replay that skips ahead
    passes phases, and a passed phase sets no light.
    """
    from .models import (  # noqa: PLC0415
        SignalControllerRef,
        SignalPhaseRef,
        SignalStateRef,
    )

    turns = _light_turns(lanelet_map)
    seen, unknown = _observed(scene, turns, window)
    if unknown:
        notes.append(
            f"{len(unknown)} recorded traffic light(s) are not on the map and are "
            f"left out: {sorted(unknown)[:5]}"
        )
    if not seen:
        return None

    # A light of CARLA's may stand for several elements, and the last stated
    # wins: the ones seen come after the ones that are not.
    states: list[tuple[float, dict[int, str]]] = [
        (0.0, {light: "off" for light in sorted(set(turns) - set(seen))})
    ]
    changes: dict[int, dict[int, str]] = {}
    for light, samples in sorted(seen.items()):
        shown = samples[0][1]
        states[0][1][light] = shown
        for row, state in samples:
            if state != shown:
                changes.setdefault(row, {})[light] = shown = state
    times = np.asarray(scene.timestamps_ns, dtype=np.int64)
    for row in sorted(changes):
        at = float(times[row] - times[window.first]) * 1e-9
        states.append(
            (at, {**states[-1][1], **changes[row]} if whole else changes[row])
        )
    ends = [at for at, _ in states[1:]] + [states[-1][0] + _LAST_PHASE_S]
    return SignalControllerRef(
        name=SIGNALS,
        phases=[
            SignalPhaseRef(
                name=f"at_{at:.2f}s",
                duration_seconds=round(end - at, 3),
                states=[
                    SignalStateRef(lanelet2_regulatory_element_id=light, state=state)
                    for light, state in shown_now.items()
                ],
            )
            for (at, shown_now), end in zip(states, ends)
        ],
    )


def _light_turns(
    lanelet_map: "lanelet2.core.LaneletMap",
) -> dict[int, frozenset[str]]:
    """Every vehicles' traffic light of the map, and the ways its lanes go."""
    from ..lanelet_junction import TURN_DIRECTION_TAG  # noqa: PLC0415

    turns: dict[int, set[str]] = {}
    for lanelet in lanelet_map.laneletLayer:
        attributes = lanelet.attributes
        if "subtype" not in attributes or attributes["subtype"] not in _LANE_SUBTYPES:
            continue
        turn = (
            str(attributes[TURN_DIRECTION_TAG])
            if TURN_DIRECTION_TAG in attributes
            else ""
        )
        for element in lanelet.regulatoryElements:
            kind = element.attributes
            if "subtype" in kind and kind["subtype"] == "traffic_light":
                turns.setdefault(int(element.id), set()).add(turn or "straight")
    return {light: frozenset(ways) for light, ways in turns.items()}


def _observed(
    scene: "T4Scene", turns: Mapping[int, frozenset[str]], window: _Window
) -> tuple[dict[int, list[tuple[int, str]]], set[int]]:
    """What each light of *turns* was seen to show, as ``(row, state)`` in
    order, and the ids seen that are no light of it."""
    sequence = scene.traffic_lights
    seen: dict[int, list[tuple[int, str]]] = {}
    unknown: set[int] = set()
    if sequence is None or sequence.values is None or sequence.group_offsets is None:
        return seen, unknown
    lights = sequence.values
    if lights.group_ids is None or lights.element_offsets is None:
        return seen, unknown
    groups = np.asarray(sequence.group_offsets, dtype=np.int64)
    available = (
        np.ma.filled(np.ma.asarray(sequence.available, dtype=bool), False)
        if sequence.available is not None
        else np.ones(len(groups) - 1, dtype=bool)
    )
    ids = np.asarray(lights.group_ids, dtype=np.int64)
    offsets = np.asarray(lights.element_offsets, dtype=np.int64)
    columns = [
        np.zeros(int(offsets[-1]), dtype=np.int64)
        if column is None
        else np.ma.filled(np.ma.asarray(column, dtype=np.int64), 0)
        for column in (
            lights.element_colors,
            lights.element_shapes,
            lights.element_statuses,
        )
    ]
    for row in range(window.first, window.last + 1):
        if not available[row]:
            continue
        for group in range(int(groups[row]), int(groups[row + 1])):
            light = int(ids[group])
            if light not in turns:
                unknown.add(light)
                continue
            lamps = slice(int(offsets[group]), int(offsets[group + 1]))
            state = _shown(
                [
                    tuple(int(v) for v in lamp)
                    for lamp in zip(*(c[lamps] for c in columns))
                ],
                turns[light],
            )
            if state is not None:
                seen.setdefault(light, []).append((row, state))
    return seen, unknown


def _shown(lamps: Sequence[tuple[int, ...]], ways: frozenset[str]) -> Optional[str]:
    """The one colour a CARLA light shows for *lamps* (``(colour, shape,
    status)``) to lanes going *ways*; ``None`` when they say none.

    A green arrow the lanes' way lets them go whatever the round lamp shows.
    """
    from t4scene.data.traffic_light import (  # noqa: PLC0415
        SignalShape,
        SignalState,
        SignalStatus,
    )

    arrows = {
        SignalShape.LEFT_ARROW.value: "left",
        SignalShape.RIGHT_ARROW.value: "right",
        SignalShape.UP_ARROW.value: "straight",
    }
    words = {
        SignalState.GREEN.value: "green",
        SignalState.YELLOW.value: "yellow",
        SignalState.RED.value: "red",
    }
    lit = [lamp for lamp in lamps if lamp[2] != SignalStatus.OFF.value]
    if lamps and not lit:
        return "off"
    for color, shape, _ in lit:
        if words.get(color) == "green" and arrows.get(shape) in ways:
            return "green"
    rounds = {
        words[color]
        for color, shape, _ in lit
        if color in words
        and shape in (SignalShape.CIRCLE.value, SignalShape.UNKNOWN.value)
    }
    # Several at once is no light's: the one that stops a vehicle.
    for word in ("red", "yellow", "green"):
        if word in rounds:
            return word
    # An arrow alone, and not these lanes' way: they may not go.
    return "red" if any(shape in arrows for _, shape, _ in lit) else None


# -- what the others may do --------------------------------------------------


def _bounds(recording: "Recording") -> "list[DocumentParameter]":
    """The bounds on the recorded kinds of road user a driver plans against
    (:mod:`.road_user_bounds`): the published ones the editor's starter uses,
    and for a pedestrian the fastest the recording has one walk."""
    from ..replay import PEDESTRIAN  # noqa: PLC0415
    from .models import DocumentParameter  # noqa: PLC0415
    from .road_user_bounds import road_user_kind  # noqa: PLC0415
    from .starter import _vehicle_bounds  # noqa: PLC0415

    kinds = Counter(road_user_kind(t.kind, {}) or "vehicle" for t in recording.tracks)
    parameters = _vehicle_bounds()
    published = {p.name.replace("vehicle_", "", 1): p for p in parameters}
    for kind in sorted(set(kinds) - {"vehicle"}):
        lateral = published["lateral_speed_max_mps"]
        if kind == PEDESTRIAN:
            fastest = max(
                [1.4]
                + [_walking_speed(t) for t in recording.tracks if t.kind == PEDESTRIAN]
            )
            lateral = lateral.model_copy(
                update={
                    "default": round(fastest, 2),
                    "max": round(fastest, 2),
                    "description": "The fastest a recorded pedestrian walks",
                }
            )
        for field, given in (
            ("lateral_speed_max_mps", lateral),
            ("decel_max_mps2", published["decel_max_mps2"]),
        ):
            values = given.model_dump()
            values["name"] = f"{kind}_{field}"
            parameters.append(DocumentParameter(**values))
    return parameters


def _walking_speed(track: Any) -> float:
    """The fastest *track* moves over :data:`_WALK_WINDOW_S` (m/s)."""
    times, xy = track.times_s, track.centres[:, :2]
    later = np.searchsorted(times, times + _WALK_WINDOW_S)
    here = np.flatnonzero(later < len(times))
    if len(here) == 0:
        return 0.0
    there = later[here]
    moved = np.hypot(*(xy[there] - xy[here]).T)
    return float(np.max(moved / (times[there] - times[here])))


# ---------------------------------------------------------------------------
# The command
# ---------------------------------------------------------------------------


def _positive(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not (math.isfinite(value) and value > 0.0):
        raise argparse.ArgumentTypeError(f"must be a positive number, got {text!r}")
    return value


def add_parser(commands: Any) -> None:
    """Add ``import-t4scene`` to ``scenario-document``'s *commands*."""
    parser = commands.add_parser(
        "import-t4scene",
        help="write a recorded T4Scene as a scenario: the stack under test in the "
        "recorded ego's place, everyone else replayed",
    )
    parser.add_argument(
        "scene",
        type=Path,
        help="the T4Scene (.pb), the index.json of a dataset of them, or a "
        "t4_range_list.v1 list of closed-loop cases",
    )
    parser.add_argument("--scene-id", help="only this scene of a dataset or a list")
    parser.add_argument(
        "--map",
        type=Path,
        help="the scene's map (.pb), when it is neither beside the scene nor in "
        "the dataset holding it",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        type=Path,
        help="the directory to write into; several cases get a directory each in it, "
        "named by their ids",
    )
    parser.add_argument(
        "--id", help="the scenario's id, for one case (default: the scene's)"
    )
    parser.add_argument(
        "--vehicle-type",
        default=DEFAULT_VEHICLE_TYPE,
        help="the CARLA blueprint the ego runs as (default: %(default)s)",
    )
    parser.add_argument(
        "--minimum-turning-radius",
        type=_positive,
        metavar="METRES",
        help="how tight the ego turns, which a T4Scene does not say and the STL "
        "driver asks for (default: --vehicle-info's)",
    )
    parser.add_argument(
        "--vehicle-info",
        type=Path,
        metavar="YAML",
        help="the recorded vehicle's Autoware vehicle_info.param.yaml: its "
        "wheel_base, wheel_tread and max_steer_angle give the ego's track and how "
        "tight it turns",
    )
    parser.set_defaults(handler=_run)


def _run(args: argparse.Namespace) -> int:
    try:
        cases = scene_cases(args.scene, args.scene_id)
        if len(cases) > 1 and args.id is not None:
            raise T4SceneImportError(
                f"--id names one scenario, and {args.scene} has {len(cases)} cases"
            )
        names = [args.id] if len(cases) == 1 else _case_names(cases)
        vehicle_info = None
        if args.vehicle_info is not None:
            from .vehicle_info import load_vehicle_info  # noqa: PLC0415

            vehicle_info = load_vehicle_info(args.vehicle_info)
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)  # noqa: T201
        return 1
    failed = 0
    for case, name in zip(cases, names):
        output = args.output if len(cases) == 1 else args.output / str(name)
        try:
            written = _import_one(case, output, name, args, vehicle_info)
        except (ValueError, OSError) as error:
            print(f"Error: {error}", file=sys.stderr)  # noqa: T201
            written = False
        failed += not written
    return 1 if failed else 0


def _case_names(cases: Sequence[SceneCase]) -> list[str]:
    """An id of its own for each of *cases*: its scene's, and its rows'."""
    from t4scene.protobuf import t4_scene_pb2  # noqa: PLC0415

    scenes: dict[Path, str] = {}
    names = []
    for case in cases:
        if case.path not in scenes:
            try:
                message = t4_scene_pb2.T4Scene.FromString(case.path.read_bytes())
            except Exception as error:  # noqa: BLE001 -- protobuf's own, by backend
                raise T4SceneImportError(
                    f"{case.path}: not a T4Scene ({error})"
                ) from error
            scenes[case.path] = _snake_case(message.scene_metadata.scene_id)
        rows = "" if case.rows is None else f"_rows_{case.rows[0]}_{case.rows[1]}"
        names.append(scenes[case.path] + rows)
    repeated = sorted(name for name, n in Counter(names).items() if n > 1)
    if repeated:
        raise T4SceneImportError(
            f"several cases would be written as {repeated[0]!r}; import them one "
            "at a time, each with its own --id"
        )
    return names


def _import_one(
    case: SceneCase,
    output: Path,
    name: Optional[str],
    args: argparse.Namespace,
    vehicle_info: Optional[Mapping[str, Any]],
) -> bool:
    """Import *case* and say how it went; whether its document is valid.
    *vehicle_info* is ``--vehicle-info``'s parameters, read once."""
    from .persistence import load_document  # noqa: PLC0415
    from .validator import validate_document  # noqa: PLC0415

    imported = import_t4_scene(
        case,
        output,
        map_path=args.map,
        document_id=name,
        vehicle_type=args.vehicle_type,
        minimum_turning_radius_m=args.minimum_turning_radius,
        vehicle_info=vehicle_info,
    )
    for note in imported.notes:
        print(f"note: {note}", file=sys.stderr)  # noqa: T201
    report = validate_document(load_document(imported.document))
    for issue in report.issues:
        print(  # noqa: T201
            f"{issue.severity}: {issue.path or '(document)'}: {issue.message}",
            file=sys.stderr,
        )
    print(f"Wrote {imported.document}")  # noqa: T201
    return report.ok
