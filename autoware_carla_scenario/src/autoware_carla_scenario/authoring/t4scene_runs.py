"""``scenario-document export-t4scene-runs``: runs of imported scenes, for judging.

:mod:`.t4scene_import` makes a scenario of a recorded T4Scene; this takes its
run back beside the recording, as an *executed* Scene a T4 devkit's closed-loop
evaluators compare with the recorded one.  Such a Scene is the recorded one with
another drive in it:

* its identity, map, coordinate frame and ego shape are the recorded Scene's;
* its rows are the recorded Scene's, from the first: those up to the one the
  scenario starts on are the recording's (the run was put in that state), the
  rest are the run's, and it ends where the run did;
* its replayed road users have their recorded track ids, sizes and labels, at
  the places the simulator had them.  Any other road user keeps its actor id, as
  ``actor-<id>``.

The run's own verdict is a tag, ``simulator_result:passed``, ``:failure`` or
``:error``.  The evaluators' is theirs to give.

A run that is not of the recording is refused, as is one that started after the
episode its judges look at: they would judge the recorded driver.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
import numpy.typing as npt

from ..atomic_file import write_text_atomically
from .t4scene_import import (
    REPRODUCER,
    SOURCE_FILE,
    _inside,
    _json_object,
    _scenes,
    _tag_ns,
)

if TYPE_CHECKING:
    from t4scene import T4Scene
    from t4scene.data.ego import EgoSequence, EgoShape
    from t4scene.data.objects import ObjectAttributes, ObjectSequence

__all__ = ["ExecutedScene", "T4SceneRunError", "executed_scene", "export_runs"]

#: The dataset written: a list of Scenes and the maps they are on.
DATASET_FORMAT = "t4_scene_dataset.v6"
#: The tag holding what the simulator said of its run.
SIMULATOR_RESULT = "simulator_result"
#: That of each verdict of a run's result file; any other is an ``error``.
_RESULTS = {"passed": "passed", "failed": "failure"}

#: How far a run's first ego place may be from the recorded one (m).
_START_TOLERANCE_M = 0.5
#: How far the replayed road users may be from the recorded ones, at the median
#: (m): farther, and the run is of other rows or another recording.
_REPLAY_TOLERANCE_M = 0.5
#: A road user the replay does not show is kept far below the road; one this
#: far below where it was recorded is not there (m).
_HIDDEN_M = 100.0

#: The kinds of object with a size, and where each one's rows are kept.
_OFFSETS = {"boxes": "box_offsets", "cylinders": "cylinder_offsets"}

_Floats = npt.NDArray[np.float64]


class T4SceneRunError(ValueError):
    """A run that cannot be put beside the recording, saying why."""


@dataclass(frozen=True)
class ExecutedScene:
    """A run on the rows of its recorded Scene.

    Attributes:
        scene: The run, without a map.
        rows: How many of the recorded Scene's rows it covers, from the first.
        recorded_rows: How many the recorded Scene has.
        start_row: The row the run started on.
        rows_left_out: How many rows the run went on for past the recorded
            Scene's last, which a Scene on its rows cannot hold.
    """

    scene: "T4Scene"
    rows: int
    recorded_rows: int
    start_row: int
    rows_left_out: int = 0


def executed_scene(
    recorded: "T4Scene",
    log: Path,
    start_row: int,
    verdict: Optional[str] = None,
    *,
    by_place: bool = False,
) -> ExecutedScene:
    """The run of trajectory *log*, which started on *start_row* of *recorded*.

    Args:
        recorded: The Scene the scenario was imported from.
        log: The run's ``{stem}.trajectory.jsonl``.
        start_row: The row the scenario starts on (its ``source.json``).
        verdict: The run's own verdict, for its ``simulator_result`` tag.
        by_place: The run replayed the recording by where its ego was (the
            ``reproducer`` mode), so its road users are not where they were
            recorded at the same time, and are not checked to be.

    Raises:
        T4SceneRunError: If the run is not of these rows of this Scene.
    """
    from t4scene import T4Scene  # noqa: PLC0415

    from ..t4_scene import trajectory_log_to_t4_scene  # noqa: PLC0415

    name = recorded.scene_metadata.scene_id
    times = np.asarray(recorded.timestamps_ns, dtype=np.int64)
    if not 0 <= start_row < len(times) - 1:
        raise T4SceneRunError(f"{name} has no row after row {start_row} to run on")
    _check_episode(recorded, times, start_row)
    run = T4Scene.from_proto(
        trajectory_log_to_t4_scene(
            log,
            step_s=float(times[1] - times[0]) * 1e-9,
            max_distance_m=None,
            with_map=False,
            with_route=False,
        ).scene
    )
    to_recorded = np.linalg.inv(_origin(recorded)) @ _origin(run)
    ego, count, left_out = _ego(recorded, run, to_recorded, times, start_row)
    last = start_row + count - 1
    metadata = recorded.scene_metadata
    tags = tuple(
        t for t in metadata.tags or () if not t.startswith(f"{SIMULATOR_RESULT}:")
    )
    if verdict is not None:
        tags += (f"{SIMULATOR_RESULT}:{verdict}",)
    return ExecutedScene(
        scene=T4Scene(
            scene_metadata=replace(
                metadata, tags=tags, object_annotation_source="simulator"
            ),
            timestamps_ns=times[: last + 1],
            current_index=min(int(recorded.current_index), last),
            ego=ego,
            annotations=_objects(
                recorded, run, to_recorded, log, start_row, count, by_place
            ),
            global_origin_3d=recorded.global_origin_3d,
        ),
        rows=last + 1,
        recorded_rows=len(times),
        start_row=start_row,
        rows_left_out=left_out,
    )


def _check_episode(
    recorded: "T4Scene", times: npt.NDArray[np.int64], start_row: int
) -> None:
    """Refuse a run that misses the start of the episode its judges look at."""
    start = _tag_ns(recorded.scene_metadata.tags or (), "episode_start_ns")
    if start is None:
        return
    first = int(np.searchsorted(times, start))
    if start_row > first:
        raise T4SceneRunError(
            f"{recorded.scene_metadata.scene_id}: the run started on row {start_row} "
            f"and its episode on row {first}: what is between would be the recorded "
            "driver's, judged as the run's"
        )


def _origin(scene: "T4Scene") -> _Floats:
    origin = scene.global_origin_3d
    return np.eye(4) if origin is None else np.asarray(origin, dtype=np.float64)


def _filled(values: Any) -> _Floats:
    """*values* as floats, NaN where unknown."""
    return np.asarray(
        np.ma.filled(np.ma.asarray(values, dtype=np.float64), np.nan), dtype=np.float64
    )


# -- the ego -----------------------------------------------------------------


def _middle(shape: "Optional[EgoShape]", whose: str) -> float:
    """How far ahead of ``base_link`` the middle of a vehicle is (m)."""
    if shape is None or shape.length is None or shape.base_link_to_front is None:
        raise T4SceneRunError(f"{whose} ego has no length or no base_link_to_front")
    return float(shape.base_link_to_front) - float(shape.length) / 2.0


def _ego(
    recorded: "T4Scene",
    run: "T4Scene",
    to_recorded: _Floats,
    times: npt.NDArray[np.int64],
    start_row: int,
) -> "tuple[EgoSequence, int, int]":
    """The ego on the recorded rows, how many of them from *start_row* on the
    run covers, and how many more rows it ran for.

    The run's vehicle may be another size than the recorded one, whose shape the
    Scene has to keep: their middles are put together, as at the spawn.
    """
    from t4scene.data.ego import EgoSequence  # noqa: PLC0415

    name = recorded.scene_metadata.scene_id
    was, ran = recorded.ego, run.ego
    if was is None or was.poses_3d is None:
        raise T4SceneRunError(f"{name}: the recorded Scene has no ego poses")
    if ran is None or ran.poses_3d is None or ran.velocities_3d is None:
        raise T4SceneRunError(f"{name}: the run has no ego")
    shift = np.eye(4)
    shift[0, 3] = _middle(ran.shape, "the run's") - _middle(was.shape, "the recorded")
    before = _filled(was.poses_3d)
    poses = to_recorded @ _filled(ran.poses_3d) @ shift
    seen = np.logical_and.reduce(np.isfinite(poses), axis=(1, 2))
    if ran.available is not None:
        seen &= np.ma.filled(np.ma.asarray(ran.available, dtype=bool), False)
    gone = np.flatnonzero(~seen)
    # A run that lost its ego ends there: every row needs a pose.
    ran_for = int(gone[0]) if len(gone) else len(seen)
    count = min(ran_for, len(times) - start_row)
    if count < 2:
        raise T4SceneRunError(f"{name}: the run has no two rows of its ego")
    off = float(np.hypot(*(poses[0, :2, 3] - before[start_row, :2, 3])))
    if not off <= _START_TOLERANCE_M:
        raise T4SceneRunError(
            f"{name}: the run's ego starts {off:.2f} m from the recorded one on row "
            f"{start_row}: not a run of these rows"
        )

    rotation = to_recorded[:3, :3]
    moved = slice(1, count)
    turning = (
        None
        if ran.angular_velocities_3d is None
        else _filled(ran.angular_velocities_3d) @ rotation.T
    )
    velocities = _filled(ran.velocities_3d) @ rotation.T
    if turning is not None:
        # That of the recorded base_link's place on the vehicle.
        arm = poses[:, :3, 0] * shift[0, 3]
        velocities = velocities + np.cross(np.nan_to_num(turning), arm)

    def joined(old: Any, new: Optional[_Floats]) -> Optional[Any]:
        if old is None or new is None:
            return None
        return _known(np.concatenate([_filled(old)[: start_row + 1], new[moved]]))

    rows = times[: start_row + count]
    return (
        EgoSequence(
            poses_3d=np.concatenate([before[: start_row + 1], poses[moved]]),
            velocities_3d=joined(was.velocities_3d, velocities),
            angular_velocities_3d=joined(was.angular_velocities_3d, turning),
            odometry_timestamps_ns=rows,
            shape=was.shape,
            available=np.concatenate(
                [
                    np.logical_and.reduce(
                        np.isfinite(before[: start_row + 1]), axis=(1, 2)
                    ),
                    np.ones(count - 1, dtype=bool),
                ]
            ),
        ),
        count,
        ran_for - count,
    )


def _known(values: _Floats) -> Any:
    """*values*, masked where NaN: what the contract writes an unknown as."""
    unknown = ~np.isfinite(values)
    if not unknown.any():
        return values
    return np.ma.masked_array(np.where(unknown, 0.0, values), mask=unknown)


# -- the others --------------------------------------------------------------


@dataclass
class _Row:
    """One road user on one row, in the recorded Scene's frame."""

    position: _Floats
    heading: float
    velocity: _Floats
    dimensions: _Floats
    label: int
    track_id: Optional[str]


def _recorded_rows(
    sequence: "ObjectSequence", group: str
) -> Optional[list[list[_Row]]]:
    """The recorded road users of *group*, by row; ``None`` without any."""
    objects = getattr(sequence.values, group)
    offsets = getattr(sequence, _OFFSETS[group])
    if objects is None or offsets is None:
        return None
    return _rows(objects, np.asarray(offsets, dtype=np.int64))


def _rows(
    objects: "ObjectAttributes", offsets: npt.NDArray[np.int64]
) -> list[list[_Row]]:
    count = int(offsets[-1])
    positions = _filled(objects.positions)
    unknown = np.full(count, np.nan)
    headings = unknown if objects.headings is None else _filled(objects.headings)
    velocities = (
        np.full((count, 2), np.nan)
        if objects.velocities is None
        else _filled(objects.velocities)
    )
    dimensions = getattr(objects, "dimensions", None)
    sizes = np.full((count, 3), np.nan) if dimensions is None else _filled(dimensions)
    labels = (
        np.zeros(count, dtype=np.int64)
        if objects.labels is None
        else np.ma.filled(np.ma.asarray(objects.labels, dtype=np.int64), 0)
    )
    ids = objects.track_ids
    return [
        [
            _Row(
                positions[i],
                float(headings[i]),
                velocities[i],
                sizes[i],
                int(labels[i]),
                None if ids is None else ids[i],
            )
            for i in range(int(offsets[row]), int(offsets[row + 1]))
        ]
        for row in range(len(offsets) - 1)
    ]


def _objects(
    recorded: "T4Scene",
    run: "T4Scene",
    to_recorded: _Floats,
    log: Path,
    start_row: int,
    count: int,
    by_place: bool,
) -> "ObjectSequence":
    """The road users on the recorded rows: the recording's up to *start_row*,
    the run's from there on."""
    from t4scene.data.objects import (  # noqa: PLC0415
        BoxObjects,
        CylinderObjects,
        Objects,
        ObjectSequence,
    )

    name = recorded.scene_metadata.scene_id
    if recorded.annotations is None or run.annotations is None:
        raise T4SceneRunError(f"{name}: the Scene or its run has no road users' tracks")
    groups = {
        group: rows
        for group in ("boxes", "cylinders")
        if (rows := _recorded_rows(recorded.annotations, group)) is not None
    }
    # Where each track was, by row, and the group it is in.
    tracks: dict[str, tuple[str, dict[int, _Row]]] = {}
    for group, rows in groups.items():
        for row, held in enumerate(rows):
            for user in held:
                if user.track_id is not None:
                    tracks.setdefault(user.track_id, (group, {}))[1][row] = user

    total = start_row + count
    written: dict[str, list[list[_Row]]] = {
        group: [*rows[: start_row + 1], *([] for _ in range(count - 1))]
        for group, rows in (groups or {"boxes": [[]] * (start_row + 1)}).items()
    }
    replayed = _replayed_tracks(log)
    ran = _recorded_rows(run.annotations, "boxes") or [[] for _ in range(count)]
    turn = math.atan2(to_recorded[1, 0], to_recorded[0, 0])
    misses = []
    for step in range(1, count):
        row = start_row + step
        for user in ran[step]:
            place = to_recorded[:3, :3] @ user.position + to_recorded[:3, 3]
            here = _Row(
                place,
                user.heading + turn,
                to_recorded[:2, :2] @ user.velocity,
                user.dimensions,
                user.label,
                f"actor-{user.track_id}",
            )
            group = next(iter(written))
            track_id = replayed.get(str(user.track_id))
            if track_id is not None:
                if track_id not in tracks:
                    raise T4SceneRunError(
                        f"{name}: the run replayed a track {track_id!r} the "
                        "recorded Scene does not have"
                    )
                group, seen = tracks[track_id]
                was = seen[min(seen, key=lambda at: abs(at - row))]
                if here.position[2] < was.position[2] - _HIDDEN_M:
                    continue
                if row in seen and not by_place:
                    misses.append(float(np.hypot(*(place - was.position)[:2])))
                here = replace(
                    here,
                    track_id=track_id,
                    label=was.label,
                    dimensions=was.dimensions,
                )
            written.setdefault(group, [[] for _ in range(total)])[row].append(here)
    if misses and not float(np.median(misses)) <= _REPLAY_TOLERANCE_M:
        raise T4SceneRunError(
            f"{name}: the run's replayed road users are {np.median(misses):.1f} m "
            "from the recorded ones at the median: not a run of these rows"
        )

    made: dict[str, Any] = {}
    offsets: dict[str, Any] = {}
    for group, kind in (("boxes", BoxObjects), ("cylinders", CylinderObjects)):
        if group not in written:
            continue
        rows = written[group]
        flat = [user for held in rows for user in held]
        made[group] = kind(
            positions=np.array([u.position for u in flat]).reshape(-1, 3),
            headings=_known(np.array([u.heading for u in flat], dtype=np.float64)),
            velocities=_known(np.array([u.velocity for u in flat]).reshape(-1, 2)),
            labels=np.array([u.label for u in flat], dtype=np.int64),
            track_ids=[u.track_id for u in flat],
            dimensions=_known(np.array([u.dimensions for u in flat]).reshape(-1, 3)),
        )
        offsets[_OFFSETS[group]] = np.cumsum(
            [0] + [len(held) for held in rows], dtype=np.int64
        )
    available = np.ones(total, dtype=bool)
    available[: start_row + 1] = np.ma.filled(
        np.ma.asarray(recorded.annotations.available, dtype=bool), False
    )[: start_row + 1]
    return ObjectSequence(
        values=Objects(**made),
        available=available,
        timestamps_ns=np.asarray(recorded.timestamps_ns, dtype=np.int64)[:total],
        **offsets,
    )


def _replayed_tracks(log: Path) -> dict[str, str]:
    """The recorded track each replayed actor of the run is, by actor id."""
    tracks: dict[str, str] = {}
    nameless = False
    with log.open(encoding="utf-8") as lines:
        for line in lines:
            if '"spawn"' not in line and '"actor"' not in line:
                continue
            record = json.loads(line)
            if record.get("type") == "spawn" and record.get("track") is not None:
                tracks[str(record["id"])] = str(record["track"])
            elif record.get("type") == "actor":
                nameless |= str(record.get("role")).startswith("replay")
    if nameless and not tracks:
        raise T4SceneRunError(
            f"{log}: the log does not say which recorded road user each replayed "
            "one is: run the scenario again with this version"
        )
    return tracks


# ---------------------------------------------------------------------------
# The dataset
# ---------------------------------------------------------------------------


def export_runs(
    recorded_index: Path, runs: Sequence[tuple[Path, Path]], output: Path
) -> dict[str, dict[str, Any]]:
    """Write *runs* as a dataset of executed Scenes into *output*.

    Args:
        recorded_index: The ``index.json`` of the recorded Scenes' dataset.
        runs: Each run's scenario directory (``import-t4scene``'s) and output
            directory (``hydra.run.dir``).
        output: The dataset's directory, which has to be new or empty.

    Returns:
        What became of each run, by its scenario directory: ``scene_id``,
        ``rows``, ``recorded_rows``, ``start_row`` and ``simulator_result`` of
        one written, ``refused`` with the reason of any other. Also written as
        ``report.json``.

    Raises:
        T4SceneRunError: If *output* holds anything, or no run was written.
        T4SceneImportError: If *recorded_index* is no dataset's index.
        FileNotFoundError: If *recorded_index* does not exist.
    """
    recorded_index = Path(recorded_index)
    if not recorded_index.is_file():
        raise FileNotFoundError(f"no such file: {recorded_index}")
    index = _json_object(recorded_index)
    scenes = _scenes(recorded_index, index)
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise T4SceneRunError(f"{output} is not an empty directory")
    (output / "scenes").mkdir(parents=True, exist_ok=True)

    report: dict[str, dict[str, Any]] = {}
    samples: list[dict[str, Any]] = []
    steps: set[int] = set()
    for scenario, run in runs:
        try:
            sample, step, notes = _export_run(
                scenario, run, scenes, output, len(samples), steps, samples
            )
        except (ValueError, OSError) as error:
            report[str(scenario)] = {"refused": str(error)}
            continue
        samples.append(sample)
        steps.add(step)
        report[str(scenario)] = notes
    _write_json(output / "report.json", report)
    if not samples:
        raise T4SceneRunError(
            "no run was written: "
            + "; ".join(str(notes["refused"]) for notes in report.values())
        )
    maps, companions = _copy_maps(
        recorded_index, index, {s["map_id"] for s in samples} - {None}, output
    )
    (step,) = steps
    profile = {"mode": "range", "grid": {"interval_ns": step}}
    _write_json(
        output / "metadata.json",
        {"profile": profile, "source": {"type": "autoware_carla_scenario"}},
    )
    written: dict[str, Any] = {
        "format": DATASET_FORMAT,
        "profile_sha256": hashlib.sha256(
            json.dumps(profile, sort_keys=True).encode()
        ).hexdigest(),
        "maps": maps,
        "samples": samples,
    }
    if companions:
        written["osm_companions"] = companions
    _write_json(output / "index.json", written)
    return report


def _export_run(
    scenario: Path,
    run: Path,
    scenes: Mapping[str, Path],
    output: Path,
    position: int,
    steps: set[int],
    samples: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], int, dict[str, Any]]:
    """Write one run, and return its index entry, time step and notes."""
    from t4scene import T4Scene  # noqa: PLC0415
    from t4scene.protobuf import t4_scene_pb2  # noqa: PLC0415

    source = _json_object(Path(scenario) / SOURCE_FILE)
    scene_id = str(source.get("scene_id"))
    if scene_id not in scenes:
        raise T4SceneRunError(f"{scenario}: the dataset has no Scene {scene_id!r}")
    if any(s["scene_id"] == scene_id for s in samples):
        raise T4SceneRunError(
            f"{scenario}: another run of Scene {scene_id!r} is in the dataset, which "
            "holds one of each; write this one into another"
        )
    message = t4_scene_pb2.T4Scene.FromString(scenes[scene_id].read_bytes())
    recorded = T4Scene.from_proto(message)
    log = _only(Path(run), "*.trajectory.jsonl")
    verdict = _RESULTS.get(
        str(_json_object(_only(Path(run), "*_result.json")).get("verdict")), "error"
    )
    try:
        executed = executed_scene(
            recorded,
            log,
            int(source["start_row"]),
            verdict,
            by_place=source.get("perception_mode") == REPRODUCER,
        )
    except KeyError as error:
        raise T4SceneRunError(f"{scenario}/{SOURCE_FILE} has no {error}") from error
    wire = executed.scene.to_proto()
    # The recorded Scene's map, by reference: its resource goes along unread.
    if message.HasField("map"):
        wire.map.CopyFrom(message.map)
    times = np.asarray(executed.scene.timestamps_ns, dtype=np.int64)
    step = int(times[1] - times[0])
    if steps and step not in steps:
        raise T4SceneRunError(
            f"{scenario}: its rows are {step} ns apart and the dataset's "
            f"{min(steps)} ns; write this one into another"
        )
    payload = wire.SerializeToString(deterministic=True)
    path = f"scenes/{position:06d}.pb"
    (output / path).write_bytes(payload)
    metadata = executed.scene.scene_metadata
    current = int(executed.scene.current_index)
    return (
        {
            "path": path,
            "rows": executed.rows,
            "current_index": current,
            "scene_id": metadata.scene_id,
            "recording_id": metadata.recording_id,
            "tags": list(metadata.tags),
            "vehicle_id": metadata.vehicle_id,
            "object_annotation_source": metadata.object_annotation_source,
            "anchor_time_ns": int(times[current]),
            "start_time_ns": int(times[0]),
            "end_time_ns": int(times[-1]) + 1,
            "map_id": str(message.map.sha256) if message.HasField("map") else None,
            "first_frame": 0,
            "sha256": hashlib.sha256(payload).hexdigest(),
        },
        step,
        {
            "scene_id": scene_id,
            "rows": executed.rows,
            "recorded_rows": executed.recorded_rows,
            "start_row": executed.start_row,
            SIMULATOR_RESULT: verdict,
            **(
                {"rows_left_out": executed.rows_left_out}
                if executed.rows_left_out
                else {}
            ),
        },
    )


def _only(run: Path, pattern: str) -> Path:
    found = sorted(run.rglob(pattern))
    if len(found) != 1:
        raise T4SceneRunError(
            f"{run} holds {len(found)} {pattern} files, not one run's"
        )
    return found[0]


def _copy_maps(
    recorded_index: Path, index: Mapping[str, Any], wanted: set[Any], output: Path
) -> tuple[dict[str, str], dict[str, str]]:
    """Copy the *wanted* maps and their Lanelet2 companions beside the Scenes."""
    listed = index.get("maps")
    listed = listed if isinstance(listed, dict) else {}
    twins = index.get("osm_companions")
    twins = twins if isinstance(twins, dict) else {}
    maps: dict[str, str] = {}
    companions: dict[str, str] = {}
    for digest in sorted(wanted):
        if digest not in listed:
            raise T4SceneRunError(f"{recorded_index} does not list the map {digest}")
        names = {digest: str(listed[digest])}
        if digest in twins:
            companions[digest] = str(twins[digest])
            names[companions[digest]] = f"maps/{companions[digest]}.pb"
        for held, name in names.items():
            target = output / "maps" / f"{held}.pb"
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(_inside(recorded_index, name).read_bytes())
        maps[digest] = f"maps/{digest}.pb"
    return maps, companions


def _write_json(path: Path, value: Any) -> None:
    write_text_atomically(path, json.dumps(value, indent=2) + "\n")


# ---------------------------------------------------------------------------
# The command
# ---------------------------------------------------------------------------


def add_parser(commands: Any) -> None:
    """Add ``export-t4scene-runs`` to ``scenario-document``'s *commands*."""
    parser = commands.add_parser(
        "export-t4scene-runs",
        help="write runs of imported T4Scenes as executed Scenes, which a T4 "
        "devkit's closed-loop evaluators judge against the recorded ones",
    )
    parser.add_argument(
        "--recorded",
        required=True,
        type=Path,
        metavar="INDEX",
        help="the index.json of the recorded Scenes' dataset",
    )
    parser.add_argument(
        "--run",
        required=True,
        action="append",
        nargs=2,
        type=Path,
        metavar=("SCENARIO", "RUN"),
        help="a directory import-t4scene wrote, and the output directory of its run; "
        "once per run",
    )
    parser.add_argument(
        "-o", "--output", required=True, type=Path, help="the dataset's new directory"
    )
    parser.set_defaults(handler=_run)


def _run(args: argparse.Namespace) -> int:
    try:
        report = export_runs(
            args.recorded, [(scenario, run) for scenario, run in args.run], args.output
        )
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)  # noqa: T201
        return 1
    refused = {s: n["refused"] for s, n in report.items() if "refused" in n}
    for scenario, reason in refused.items():
        print(f"Error: {scenario}: {reason}", file=sys.stderr)  # noqa: T201
    print(  # noqa: T201
        f"Wrote {len(report) - len(refused)} of {len(report)} runs to "
        f"{args.output / 'index.json'}"
    )
    return 1 if refused else 0
