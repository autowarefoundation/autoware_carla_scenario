"""What one run leaves under its file stem: the single list of them.

A run names everything it writes after one stem (``CutInScenario``, then
``CutInScenario-1`` ...): its result, trajectory log, coverage file and so on
are files, its T4 dataset (``{stem}.t4``) and SUMO's outputs
(``{stem}.sumo``) directories.  Three places need the
whole list, and all read it from here:

* ``scenario_runner._run_file_stem``, which takes the first stem none of them
  exists under, so a run never writes over an earlier one's outputs;
* :func:`remove_run_outputs`, which the SLURM worker calls before it runs a
  case under the stem its manifest gives it, and ``scenario_queue`` before it
  retries a failed attempt under the stem that attempt had, so a case run
  again leaves none of its last attempt's behind -- and the T4 writer, which
  refuses a directory already holding a dataset, records the new one;
* :func:`run_output_stems`, its inverse, which the Hydra sweeper calls to
  learn which stems its case runs took in a directory -- and, before a job's
  first attempt, which runs an earlier sweep left in its job directory, which
  it removes with :func:`remove_run_outputs` (#1956).

The modules that write each output keep their own name for its suffix
(``rerun.RECORDING_SUFFIX``, ``t4_settings.DATASET_SUFFIX``,
``traffic.sumo.backend.OUTPUT_SUFFIX`` ...);
``test_run_outputs.py`` keeps them equal to the ones here.  Those of a run's
environment and lock, of its T4Scene and map and of its WOSAC rollout are
defined here, and
``environment`` and ``t4_scene.convert`` re-export them under the names they
had (#1713); so is the metrics' scratch recording older versions wrote, and
the ODD archive, openodd's ``ODD_ARCHIVE_SUFFIX``, which
``run_results.case_paths`` reads from here (#1748).  The path rule of
a trajectory log and its recordings lives here too (:func:`trajectory_stem`,
:func:`recording_path`, :func:`sensors_recording_path`), shared with
``rerun`` and ``rerun_lidar``, which re-export it under the names they had.  So do the names of the scratch files
``rerun_lidar`` merges a run's sensors into its recording and takes them out
of one through (:func:`run_scratch_paths`, #2582): hidden and no run's output,
but a run killed during that merge leaves one, which
:func:`remove_run_outputs` removes with the run's outputs.  The scratch
directory of ``rerun.convert_outputs`` (``.rerun-convert-*``) is not: it is
made with ``mkdtemp`` for a whole directory's conversion, not one stem's.

Free of imports beyond ``pathlib``, ``shutil`` and the gate's record (whose
:data:`~autoware_carla_scenario.gate.record.GATE_RECORD_SUFFIX` it lists, and
which imports only the standard library and the package's ``atomic_file``):
the SLURM worker reads it.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from .gate.record import GATE_RECORD_SUFFIX

__all__ = [
    "COVERAGE_SUFFIX",
    "ECUS_SUFFIX",
    "ENVIRONMENT_SUFFIX",
    "EXTRACTING_SUFFIX",
    "LOCK_SUFFIX",
    "MERGING_SUFFIX",
    "METRICS_SUFFIX",
    "ODD_ARCHIVE_SUFFIX",
    "RECORDING_SUFFIX",
    "RESULT_SUFFIX",
    "RUN_DIR_SUFFIXES",
    "RUN_FILE_SUFFIXES",
    "RUN_SUFFIXES",
    "SENSORS_SUFFIX",
    "T4SCENE_PLANNING_SUFFIX",
    "T4SCENE_CONTROL_SUFFIX",
    "T4SCENE_MAP_SUFFIX",
    "T4SCENE_SUFFIX",
    "T4_FRAMES_SUFFIX",
    "TRAJECTORY_SUFFIX",
    "VIDEO_SUFFIX",
    "WOSAC_AGENTS_SUFFIX",
    "WOSAC_SUFFIX",
    "extracting_path",
    "merging_path",
    "recording_path",
    "run_output_paths",
    "run_scratch_paths",
    "wosac_agents_path",
    "run_outputs_exist",
    "remove_run_outputs",
    "result_json_line",
    "run_output_stems",
    "sensors_recording_path",
    "trajectory_stem",
]

#: A run's result: ``{stem}_result.json``.
RESULT_SUFFIX = "_result.json"
#: Its ODD coverage file: ``{stem}_coverage.json``.
COVERAGE_SUFFIX = "_coverage.json"
#: What its virtual ECUs did (``hils.config``, docs/hils.md), which hilspy's
#: studio opens: ``{stem}.ecus.jsonl``.
ECUS_SUFFIX = ".ecus.jsonl"
#: A run's trajectory log: ``{stem}.trajectory.jsonl``.
TRAJECTORY_SUFFIX = ".trajectory.jsonl"
#: The bird's-eye video drawn from it (``scenario-video``): ``{stem}.mp4``.
VIDEO_SUFFIX = ".mp4"
#: The Rerun recording made of it: ``{stem}.rrd``.
RECORDING_SUFFIX = ".rrd"
#: The sensors recorded during the run: ``{stem}.sensors.rrd``.
SENSORS_SUFFIX = ".sensors.rrd"
#: The scratch recording older versions wrote a run's metrics to before they
#: merged them into its recording, ``{stem}.metrics.rrd``: no longer written
#: (the converter draws the metrics itself), but one a killed run of such a
#: version left is still the run's own.
METRICS_SUFFIX = ".metrics.rrd"
#: The run's ODD as the files it was read from: ``{stem}_odd.tar.gz``
#: (openodd's ``ODD_ARCHIVE_SUFFIX``, which this module cannot import).
ODD_ARCHIVE_SUFFIX = "_odd.tar.gz"
#: The run's environment: ``{stem}_environment.json``.
ENVIRONMENT_SUFFIX = "_environment.json"
#: The lock of that environment: ``{stem}_requirements.lock``.
LOCK_SUFFIX = "_requirements.lock"
#: The T4Scene of the trajectory log: ``{stem}.t4scene.pb``.
T4SCENE_SUFFIX = ".t4scene.pb"
T4SCENE_PLANNING_SUFFIX = ".t4scene.planning.pb"
T4SCENE_CONTROL_SUFFIX = ".t4scene.control.pb"
#: The map of that T4Scene: ``{stem}.t4scene.map.pb``.
T4SCENE_MAP_SUFFIX = ".t4scene.map.pb"
#: The CARLA frames the data of its T4 dataset was taken on:
#: ``{stem}.t4.frames.json`` (t4_scene.sensors).
T4_FRAMES_SUFFIX = ".t4.frames.json"
#: The trajectory log as one WOSAC rollout (``scenario-wosac export``):
#: ``{stem}.wosac.pb``.
WOSAC_SUFFIX = ".wosac.pb"
#: The agents and time grid of that rollout: ``{stem}.wosac.json``.
WOSAC_AGENTS_SUFFIX = ".wosac.json"

#: What the Rerun SDK's CLI writes a recording merged into the run's recording
#: to before it replaces that recording: ``.{stem}.rrd.merging``
#: (:func:`merging_path`).
MERGING_SUFFIX = ".merging"
#: What it writes the sensors taken out of a recording to before they are put
#: in place: ``.{stem}.sensors.rrd.extracting`` (:func:`extracting_path`).
EXTRACTING_SUFFIX = ".extracting"

#: The files a run writes as ``{stem}{suffix}``.
RUN_FILE_SUFFIXES: tuple[str, ...] = (
    RESULT_SUFFIX,
    TRAJECTORY_SUFFIX,
    COVERAGE_SUFFIX,
    ECUS_SUFFIX,
    # A logical scenario's gate record (docs/gate.md).
    GATE_RECORD_SUFFIX,
    ODD_ARCHIVE_SUFFIX,
    ENVIRONMENT_SUFFIX,
    LOCK_SUFFIX,
    # CARLA's own recorder (its replay log).
    ".log",
    # The Rerun recording of the trajectory log (rerun.enabled).
    RECORDING_SUFFIX,
    # The sensors recorded during the run, merged into the recording and
    # removed when it is written; left behind by a run that did not finish.
    SENSORS_SUFFIX,
    # The metrics' scratch recording, merged into the recording and removed;
    # left behind by a run killed while it was merged (a SLURM timeout).
    METRICS_SUFFIX,
    # The T4Scene of the trajectory log and its map (t4scene.enabled).
    T4SCENE_SUFFIX,
    T4SCENE_MAP_SUFFIX,
    T4SCENE_PLANNING_SUFFIX,
    T4SCENE_CONTROL_SUFFIX,
    # The frames of the T4 dataset's sensor data (t4.enabled).
    T4_FRAMES_SUFFIX,
    # The WOSAC rollout of the trajectory log and its agents (scenario-wosac
    # export): a run again under the stem must not leave one to be packed.
    WOSAC_SUFFIX,
    WOSAC_AGENTS_SUFFIX,
    # The video of the trajectory log (scenario-video).
    VIDEO_SUFFIX,
)

#: The directories a run writes as ``{stem}{suffix}``.
RUN_DIR_SUFFIXES: tuple[str, ...] = (
    # Its T4 dataset (t4.enabled), its version ``0`` inside.
    ".t4",
    # The SUMO backend's log, generated demand, FCD and clock (traffic=sumo).
    ".sumo",
)

#: Every suffix of a run output, longest first, so that ``X.sensors.rrd``
#: and ``X.metrics.rrd`` read as stem ``X``, not ``X.sensors`` or ``X.metrics``.
RUN_SUFFIXES: tuple[str, ...] = tuple(
    sorted(
        RUN_FILE_SUFFIXES + RUN_DIR_SUFFIXES,
        key=lambda suffix: len(suffix),
        reverse=True,
    )
)


def trajectory_stem(trajectory: Path) -> str:
    """The run *trajectory* is the log of: its file stem (``X`` of
    ``X.trajectory.jsonl``)."""
    name = trajectory.name
    if name.endswith(TRAJECTORY_SUFFIX):
        return name[: -len(TRAJECTORY_SUFFIX)]
    return trajectory.stem


def recording_path(trajectory: Path) -> Path:
    """The recording made of *trajectory*: ``X.rrd`` beside
    ``X.trajectory.jsonl``, where the converter writes it by default."""
    path = Path(trajectory)
    return path.with_name(trajectory_stem(path) + RECORDING_SUFFIX)


def wosac_agents_path(rollouts: Path) -> Path:
    """What a WOSAC rollout's run says of itself: ``X.wosac.json`` beside
    the rollout ``X.wosac.pb``."""
    path = Path(rollouts)
    name = path.name
    if name.endswith(WOSAC_SUFFIX):
        name = name[: len(name) - len(WOSAC_SUFFIX)]
    return path.with_name(name + WOSAC_AGENTS_SUFFIX)


def sensors_recording_path(directory: Path, stem: str) -> Path:
    """``{directory}/{stem}.sensors.rrd``: the sensors a run named *stem*
    recorded."""
    return Path(directory) / f"{stem}{SENSORS_SUFFIX}"


def merging_path(recording: Path) -> Path:
    """The scratch file ``rerun_lidar.merge_into`` merges into *recording*
    (``X.rrd``) through: ``.X.rrd.merging`` beside it."""
    path = Path(recording)
    return path.with_name(f".{path.name}{MERGING_SUFFIX}")


def extracting_path(sensors: Path) -> Path:
    """The scratch file ``rerun_lidar.extract_sensors`` writes *sensors*
    (``X.sensors.rrd``) through: ``.X.sensors.rrd.extracting`` beside it."""
    path = Path(sensors)
    return path.with_name(f".{path.name}{EXTRACTING_SUFFIX}")


def run_scratch_paths(directory: Path, stem: str) -> list[Path]:
    """The scratch files a run named *stem* writes in *directory* while its
    sensors are merged into its recording or taken out of it
    (:func:`merging_path`, :func:`extracting_path`).  Each is replaced or
    removed when the Rerun SDK's CLI is done; one is left only by a process
    killed during that call (a SLURM timeout's SIGKILL).  Not a run's output:
    hidden, and ending in none of :data:`RUN_SUFFIXES`, so that
    :func:`run_output_stems` and the viewer read no run in one; but
    :func:`remove_run_outputs` removes them."""
    return [
        merging_path(directory / f"{stem}{RECORDING_SUFFIX}"),
        extracting_path(directory / f"{stem}{SENSORS_SUFFIX}"),
    ]


def run_output_paths(directory: Path, stem: str) -> list[Path]:
    """Every path a run named *stem* writes in *directory*: the files of
    :data:`RUN_FILE_SUFFIXES`, then the directories of
    :data:`RUN_DIR_SUFFIXES`."""
    paths: list[Path] = []
    for suffix in RUN_FILE_SUFFIXES:
        paths.append(directory / f"{stem}{suffix}")
    for suffix in RUN_DIR_SUFFIXES:
        paths.append(directory / f"{stem}{suffix}")
    return paths


def run_outputs_exist(directory: Path, stem: str) -> bool:
    """Whether a run named *stem* left anything in *directory*."""
    for path in run_output_paths(directory, stem):
        if path.exists():
            return True
    return False


def remove_run_outputs(directory: Path, stem: str) -> None:
    """Remove what a run named *stem* left in *directory*: every path of
    :func:`run_output_paths`, its T4 dataset directory included -- the T4
    writer refuses a directory already holding a dataset, so a case run again
    under *stem* would otherwise record none and keep the last attempt's --
    and the scratch files of a merge or extraction it was killed during
    (:func:`run_scratch_paths`).  A symlink is unlinked, never what it points
    to; the outputs of any other stem are left alone."""
    for path in run_output_paths(directory, stem) + run_scratch_paths(directory, stem):
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)


def result_json_line(output_dir: Path, file_stem: str) -> str:
    """The line naming the result a run named *file_stem* wrote in
    *output_dir*, or saying it wrote none (writing it failed)."""
    json_path = (output_dir / f"{file_stem}{RESULT_SUFFIX}").resolve()
    if json_path.is_file():
        return f"Result JSON: {json_path}"
    return f"Result JSON: not written ({json_path})"


def run_output_stems(directory: Path, job_log: str | None) -> set[str]:
    """The stems of the runs that left an output in *directory*: the inverse
    of :func:`run_output_paths`, what ``scenario_runner._run_file_stem``
    skips over.

    *job_log* is the file name of Hydra's job log (``<job name>.log``), which
    is not a run's CARLA recorder log though it ends as one does.
    """
    try:
        names = [path.name for path in directory.iterdir()]
    except OSError:
        return set[str]()
    stems: set[str] = set()
    for name in names:
        if job_log is not None and name == job_log:
            continue
        for suffix in RUN_SUFFIXES:
            if name.endswith(suffix) and len(name) > len(suffix):
                stems.add(name[: -len(suffix)])
                break
    return stems
