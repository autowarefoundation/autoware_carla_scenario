"""Rerun recordings of a run's trajectory logs (the ``rerun`` extra).

Each run writes ``{stem}.trajectory.jsonl``; the separate
``autoware-carla-scenario-rerun`` package converts it into ``{stem}.rrd``, a
recording for the Rerun viewer.  With ``rerun.enabled=true`` the runner hands
each log to a :class:`RerunConverter` as soon as the log is closed: the
conversion runs on a background thread (the converter releases the GIL) while
the next case runs, and the run waits for it at the end and reports every
failure with the case it belongs to.

:func:`convert_outputs` converts the logs of a finished run instead::

    from autoware_carla_scenario.rerun import convert_outputs
    convert_outputs("outputs/2026-10-18/15-58-45")

or, from a shell, ``python -m autoware_carla_scenario.rerun <output dir>``.
The metrics a run computed once it was over, which its log holds, the
converter draws in the recording itself.  It keeps the sensors a run
recorded (:mod:`.rerun_lidar`): a
``{stem}.sensors.rrd`` beside a log is merged into its new recording, and the
sensors in a recording it replaces are carried over into the new one.
Neither needs CARLA.  Both need the extra:
``pip install 'autoware-carla-scenario[rerun]'``.
"""

from __future__ import annotations

import errno
import json
import logging
import math
import os
import shutil
import sys
import tempfile
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Optional, Union

# How a conversion went, and the run's summary of them, are the checked
# rerun_report's (#2124); the names they had here stay importable from here.
from .rerun_report import RerunConversion as RerunConversion
from .rerun_report import _draw_radius_argument as _draw_radius_argument
from .rerun_report import latest as latest
from .rerun_report import report as report
from .rerun_report import strict_coverage_refusal

# The suffix of the log a recording is made from, and of the recording, and
# the run a log is of (``_label``): the path rule is the checked
# run_outputs's (#1678); the names they had here stay importable from here.
from .run_outputs import RECORDING_SUFFIX as RECORDING_SUFFIX
from .run_outputs import TRAJECTORY_SUFFIX as TRAJECTORY_SUFFIX
from .run_outputs import recording_path as _recording_path
from .run_outputs import trajectory_stem as _label

__all__ = [
    "INSTALL_HINT",
    "RECORDING_SUFFIX",
    "RerunConversion",
    "RerunConverter",
    "RerunStrictUnsupportedError",
    "RerunUnavailableError",
    "check_strict_coverage",
    "convert_outputs",
    "latest",
    "main",
    "recording_path",
    "report",
    "require_converter",
    "written_records",
]

logger = logging.getLogger(__name__)

#: How to install what this module needs.
INSTALL_HINT = "pip install 'autoware-carla-scenario[rerun]'"

#: The package that does the conversion.
_CONVERTER_MODULE = "autoware_carla_scenario_rerun"


#: The trajectory log's schema: its discriminator names every record type
#: the framework writes, and each record's properties the fields it writes.
_SCHEMA_PATH = Path(__file__).resolve().parent / "schemas" / "trajectory.schema.json"


class RerunUnavailableError(RuntimeError):
    """``rerun.enabled`` is set, but the converter is not installed."""


class RerunStrictUnsupportedError(RerunUnavailableError, ValueError):
    """``rerun.strict`` is set, but the converter does not know every record
    type the framework writes, so it would fail every log.

    A :class:`ValueError` (a config value the run refuses) and a
    :class:`RerunUnavailableError`, so a run refuses it before it starts as it
    refuses a missing converter: one line, exit code 2.
    """


def written_records() -> dict[str, frozenset[str]]:
    """Every record type the framework writes, with the fields it writes in
    it: the trajectory log schema's discriminator mapping
    (``schemas/trajectory.schema.json``), and each record's properties."""
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    definitions = schema["$defs"]
    records: dict[str, frozenset[str]] = {}
    for record_type, pointer in schema["discriminator"]["mapping"].items():
        definition = definitions[str(pointer).rsplit("/", 1)[-1]]
        records[str(record_type)] = frozenset(definition.get("properties", {}))
    return records


def check_strict_coverage(converter: Any) -> None:
    """Refuse a strict conversion by *converter* that would fail every log.

    The converter's ``RECORD_TYPES`` must name every record type the
    framework writes (:func:`written_records`).  Converters expose no list
    of the fields they know, so a field one does not know
    (``collision.start_frame``) still fails a strict conversion of a log
    holding it.  A converter without ``RECORD_TYPES`` is not checked.

    Raises:
        RerunStrictUnsupportedError: naming ``rerun.strict`` and what the
            converter does not know.
    """
    known_types = getattr(converter, "RECORD_TYPES", None)
    if known_types is None:
        return
    version = getattr(converter, "__version__", None)
    refusal = strict_coverage_refusal(
        {str(t) for t in known_types},
        list(written_records()),
        version if isinstance(version, str) else None,
    )
    if refusal is not None:
        raise RerunStrictUnsupportedError(refusal)


def require_converter() -> ModuleType:
    """Return the converter package, or raise :class:`RerunUnavailableError`
    saying how to install it.

    Called before a run starts, so a run asked for recordings it cannot make
    is refused before it spends any time on CARLA.
    """
    import importlib  # noqa: PLC0415

    try:
        return importlib.import_module(_CONVERTER_MODULE)
    except ImportError as exc:
        raise RerunUnavailableError(
            "rerun.enabled is set, but autoware-carla-scenario-rerun, which "
            f"makes the Rerun recordings, is not installed: {INSTALL_HINT} "
            "(or set rerun.enabled=false)"
        ) from exc


def recording_path(trajectory: Union[str, Path]) -> Path:
    """The recording made of *trajectory*: ``X.rrd`` beside
    ``X.trajectory.jsonl``, where the converter writes it by default
    (:func:`.run_outputs.recording_path`, which takes a ``Path``)."""
    return _recording_path(Path(trajectory))


@dataclass
class _Pending:
    label: str
    trajectory: Path
    recording: Path
    future: "Future[Any]"


class RerunConverter:
    """Converts trajectory logs into Rerun recordings, one at a time, on a
    background thread.

    :meth:`submit` returns at once; :meth:`wait` waits for every log submitted
    so far and returns how each went, in the order they were submitted.  A
    log that fails does not stop the others: its :class:`RerunConversion`
    carries the error, and :meth:`wait` logs it with the run's label.

    Use it as a context manager, or call :meth:`close`, so its thread ends.
    """

    _module: Any
    _strict: bool
    _executor: Optional[Executor]
    _pending: list[_Pending]
    _done: list[RerunConversion]
    _lidar_max_points: Optional[int]
    _cameras: bool
    _labels: dict[str, bool]
    _lidar_sdk: Any
    _lidar: Any

    def __init__(
        self,
        *,
        strict: bool = False,
        converter: Any = None,
        lidar_max_points: Optional[int] = None,
        lidar_sdk: Any = None,
        cameras: bool = False,
        draw_radius_m: Optional[float] = None,
        traffic_light_labels: bool = False,
    ) -> None:
        """Args:
        strict: Refuse a log with a record type or a field the converter
            does not know (it raises, and the conversion fails), rather
            than skip it with a warning.  A converter that does not know
            every record type the framework writes is refused here
            (:func:`check_strict_coverage`), as it would fail every log.
        converter: What converts a log (``convert(jsonl, out_rrd, *,
            strict)``); the ``autoware_carla_scenario_rerun`` package when
            ``None``.
        lidar_max_points: Also record each run's LiDAR sweeps
            (``rerun.lidar``, :mod:`.rerun_lidar`), at most this many points
            a sweep (an explicit 0: all of them); ``None`` records none.
            The runner reads an absent or null ``rerun.lidar_max_points``
            as its default, 65536.
        lidar_sdk: The Rerun SDK the sensors are written with; ``rerun``
            when ``None``.
        cameras: Also record each run's camera frames (``rerun.cameras``).
        draw_radius_m: Write only what comes this near the ego's trajectory, m
            (``rerun.draw_radius_m``); ``None`` writes all of it.
        traffic_light_labels: Show the traffic lights' labels (each light's
            id and state, and its stop lines' names) in the 3D view when a
            recording opens (``rerun.traffic_light_labels``); they start
            hidden otherwise, as the converter draws them by default.

        Raises:
            RerunUnavailableError: *converter* is ``None`` and the package
                is not installed.
            LidarRerunUnavailableError: LiDAR sweeps or camera frames are
                asked for and the Rerun SDK is not installed.
            RerunStrictUnsupportedError: *strict*, and the converter does
                not know every record type the framework writes.
        """
        self._module = converter if converter is not None else require_converter()
        self._strict = strict
        if strict:
            check_strict_coverage(self._module)
        self._draw_radius = _draw_radius_argument(draw_radius_m)
        self._labels = _labels_argument(traffic_light_labels)
        self._lidar_max_points = lidar_max_points
        self._cameras = bool(cameras)
        self._lidar_sdk = None
        if lidar_max_points is not None or self._cameras:
            from .rerun_lidar import require_sdk  # noqa: PLC0415

            self._lidar_sdk = lidar_sdk if lidar_sdk is not None else require_sdk()
        self._lidar = None
        # One worker: a log converts in milliseconds, and a single thread
        # keeps the conversions in the order the runs ended. Where no thread
        # can start (Pyodide, #3570), each log converts as it is submitted.
        self._executor = (
            _InlineExecutor()
            if sys.platform == "emscripten"
            else ThreadPoolExecutor(max_workers=1, thread_name_prefix="rerun-convert")
        )
        self._pending = []
        self._done = []

    @property
    def strict(self) -> bool:
        """Whether a log with what the converter does not know fails."""
        return self._strict

    @property
    def records_sensors(self) -> bool:
        """Whether each run's LiDAR sweeps (``rerun.lidar``) or camera frames
        (``rerun.cameras``) are recorded too."""
        return self._lidar_max_points is not None or self._cameras

    def start_sensors(self, trajectory: Path, label: str, start_frame: int) -> None:
        """Record the sensors of the run *trajectory* is the log of, from
        *start_frame* (the scenario clock's first), into ``{label}.sensors.rrd``
        beside it -- when :attr:`records_sensors`; otherwise nothing.

        The recording is the active one (:func:`.rerun_lidar.active_recorder`)
        until :meth:`stop_sensors`.  One that cannot start is logged, and the
        run goes on without it, as with the other recorders.
        """
        if not self.records_sensors:
            return
        self.stop_sensors()
        from .rerun_lidar import LidarRecorder, lidar_recording_path  # noqa: PLC0415

        path = lidar_recording_path(Path(trajectory).parent, label)
        try:
            self._lidar = LidarRecorder(
                path,
                label,
                start_frame,
                self._lidar_max_points or 0,
                sdk=self._lidar_sdk,
                lidar=self._lidar_max_points is not None,
                cameras=self._cameras,
            ).start()
        except Exception:  # noqa: BLE001 - a lost recording is not a lost run
            logger.exception("starting the sensor recording %s failed", path)

    def stop_sensors(self) -> None:
        """Close the run's sensor recording, if one is open."""
        recorder, self._lidar = self._lidar, None
        if recorder is not None:
            try:
                recorder.close()
            except Exception:  # noqa: BLE001 - a lost recording is not a lost run
                logger.exception(
                    "closing the sensor recording %s failed", recorder.path
                )

    def submit(self, trajectory: Path, label: str) -> Path:
        """Convert *trajectory* in the background; return the recording it
        is written to (:func:`recording_path`)."""
        if self._executor is None:
            raise RuntimeError("RerunConverter is closed")
        recording = recording_path(trajectory)
        lidar: Optional[Path] = None
        if self.records_sensors:
            from .rerun_lidar import lidar_recording_path  # noqa: PLC0415

            lidar = lidar_recording_path(Path(trajectory).parent, _label(trajectory))
        future = self._executor.submit(self._convert, trajectory, recording, lidar)
        self._pending.append(_Pending(label, trajectory, recording, future))
        logger.debug("[%s] Converting %s into %s", label, trajectory, recording)
        return recording

    def _convert(
        self, trajectory: Path, recording: Path, lidar: Optional[Path] = None
    ) -> Any:
        stats = self._module.convert(
            str(trajectory),
            str(recording),
            strict=self._strict,
            **self._draw_radius,
            **self._labels,
        )
        if lidar is not None and lidar.is_file():
            from .rerun_lidar import merge_into  # noqa: PLC0415

            try:
                merge_into(recording, lidar)
            except Exception:  # noqa: BLE001 - the sensors stay in their own file
                logger.exception(
                    "merging the sensors %s into %s failed", lidar, recording
                )
        return stats

    def wait(self) -> list[RerunConversion]:
        """Wait for every log submitted so far, and return how each one --
        those an earlier call returned too -- went, in submission order.

        Each failure is logged as an error naming its run.
        """
        pending, self._pending = self._pending, []
        for item in pending:
            try:
                stats = item.future.result()
            except Exception as exc:  # noqa: BLE001 - reported, not raised
                conversion = RerunConversion(
                    item.label,
                    item.trajectory,
                    item.recording,
                    error=f"{type(exc).__name__}: {exc}",
                )
                logger.error(
                    "[%s] Rerun recording of %s failed: %s",
                    item.label,
                    item.trajectory,
                    conversion.error,
                )
            else:
                conversion = RerunConversion(
                    item.label,
                    item.trajectory,
                    item.recording,
                    stats=dict(stats) if isinstance(stats, dict) else None,
                )
                logger.info(
                    "[%s] Rerun recording written to %s", item.label, item.recording
                )
            self._done.append(conversion)
        return list(self._done)

    def forget(self, recording: Path) -> None:
        """Drop the conversions into *recording* that :meth:`wait` returned,
        as if it had never been converted: it was removed (a retried run's
        outputs, which make way for the retry's), so :func:`report` and
        :func:`latest` must not count it.  Call :meth:`wait` first: a
        conversion still pending is not dropped."""
        gone = Path(recording).resolve()
        self._done = [c for c in self._done if Path(c.recording).resolve() != gone]

    def close(self) -> list[RerunConversion]:
        """:meth:`wait`, then end the background thread."""
        self.stop_sensors()
        conversions = self.wait()
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        return conversions

    def __enter__(self) -> "RerunConverter":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def _labels_argument(traffic_light_labels: bool) -> dict[str, bool]:
    """The converter's keyword for *traffic_light_labels*; none when they stay
    hidden, the converter's default (``autoware-carla-scenario-rerun`` 0.5),
    so that what does not ask for them goes on as it did."""
    argument: dict[str, bool] = {}
    if traffic_light_labels:
        argument["traffic_light_labels"] = True
    return argument


class _InlineExecutor(Executor):
    """An executor running each call as it is submitted, in the caller's
    thread: :class:`RerunConverter`'s where threads cannot start."""

    def submit(self, fn: Any, /, *args: Any, **kwargs: Any) -> "Future[Any]":
        future: Future[Any] = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except Exception as exc:  # noqa: BLE001 - delivered through the future
            future.set_exception(exc)
        return future


def _install(
    label: str,
    trajectory: Path,
    converted: Path,
    stats: Optional[dict[str, Any]],
    *,
    overwrite: bool,
) -> RerunConversion:
    """Move the recording *converted* (in a scratch directory) to where
    *trajectory*'s goes, keeping the run's sensors (:mod:`.rerun_lidar`).

    The sensors are ``{label}.sensors.rrd`` beside the log -- left by a run
    whose merge failed, or taken out of the recording replaced here when it
    holds them -- and are merged into the new recording, then removed, as a
    run does.  A merge that fails keeps them in that file.  Whether the
    recording replaced holds sensors is read with the Rerun SDK's CLI; without
    it (or when that fails) its bytes are scanned
    (:func:`.rerun_lidar.carries_sensors`), and a recording that seems to
    hold them is kept and the new one dropped, unless *overwrite*.
    """
    from . import rerun_lidar  # noqa: PLC0415

    recording = recording_path(trajectory)
    sensors = rerun_lidar.lidar_recording_path(trajectory.parent, label)
    lost: Optional[str] = None
    if not sensors.exists() and recording.is_file():
        try:
            rerun_lidar.extract_sensors(recording, sensors)
        except Exception as exc:  # noqa: BLE001 - reported, not raised
            if rerun_lidar.carries_sensors(recording):
                lost = f"{type(exc).__name__}: {exc}"
            else:
                # Nothing to keep: a recording of the trajectory alone, or
                # one too broken to read (what converting again is for).
                logger.debug("[%s] %s: %s", label, recording, exc)
        if lost is not None:
            reason = (
                f"{recording.name} holds sensor data that could not be kept "
                f"({lost}); it is left as it was "
                "(--overwrite / overwrite=True replaces it without them)"
            )
            if not overwrite:
                logger.warning("[%s] %s", label, reason)
                return RerunConversion(
                    label,
                    trajectory,
                    recording,
                    error=reason,
                    stats=stats,
                    skipped=True,
                )
            logger.warning(
                "[%s] Replacing %s, and the sensor data in it: %s",
                label,
                recording,
                lost,
            )
    os.replace(converted, recording)
    if sensors.is_file():
        try:
            rerun_lidar.merge_into(recording, sensors)
        except Exception:  # noqa: BLE001 - the sensors stay in their own file
            logger.exception(
                "merging the sensors %s into %s failed", sensors, recording
            )
    logger.info("[%s] Rerun recording written to %s", label, recording)
    return RerunConversion(label, trajectory, recording, stats=stats)


def _installed(
    label: str,
    trajectory: Path,
    converted: Path,
    stats: Optional[dict[str, Any]],
    *,
    overwrite: bool,
) -> RerunConversion:
    """:func:`_install`, a failure (moving the file, ...) reported as the
    log's rather than ending the conversion of the others."""
    try:
        return _install(label, trajectory, converted, stats, overwrite=overwrite)
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        return _failed(label, trajectory, f"{type(exc).__name__}: {exc}")


def _failed(label: str, trajectory: Path, error: str) -> RerunConversion:
    logger.error("[%s] Rerun recording of %s failed: %s", label, trajectory, error)
    return RerunConversion(label, trajectory, recording_path(trajectory), error=error)


#: The most logs ``--jobs`` converts at a time.  The converter starts exactly
#: as many threads as it is asked for, even for a directory without logs, so
#: a larger count (``--jobs 100000``) only burned memory, and one past the
#: converter's integer type ended the run with an OverflowError (#3735).
MAX_JOBS = 1024


def _workers(path: Path, jobs: int) -> int:
    """The threads to convert the logs under *path* with, *jobs* at a time:
    no more than there are logs (one at least, for a directory without any),
    so that a large *jobs* starts no thread with nothing to convert.  The
    logs are counted as the converter finds them (``*.trajectory.jsonl``,
    recursively); a directory that cannot be read is the converter's to
    report."""
    logs = 0
    for _root, _dirs, files in os.walk(path):
        logs += sum(1 for name in files if name.endswith(TRAJECTORY_SUFFIX))
        if logs >= jobs:
            return jobs
    return max(1, logs)


def convert_outputs(
    output_dir: Union[str, Path],
    *,
    strict: bool = False,
    jobs: Optional[int] = None,
    overwrite: bool = False,
    draw_radius_m: Optional[float] = None,
    traffic_light_labels: bool = False,
) -> list[RerunConversion]:
    """Convert every trajectory log under *output_dir* (recursively) into a
    recording beside it, *jobs* at a time (all cores when ``None``; never
    more threads than there are logs); or, when *output_dir* is a log itself,
    that log.

    For a run made with ``rerun.enabled=false``, or by a version without it,
    or to convert again (``strict``, a newer converter).  A log that fails
    does not stop the others; each failure is logged, and the recording it
    would have replaced is kept.

    The run's sensors (``rerun.lidar``, ``rerun.cameras``) are kept: a
    ``{stem}.sensors.rrd`` beside a log is merged into the new recording and
    removed, and the sensors in a recording that is replaced are carried over
    into the new one (with the Rerun SDK).  When they cannot be, the
    recording is left as it was and its conversion is ``skipped``, unless
    *overwrite*.  The traffic lights' labels start hidden in the recordings'
    3D view unless *traffic_light_labels* (:class:`RerunConverter`).

    Raises:
        RerunUnavailableError: The converter is not installed.
        ValueError: *jobs* is below 1.
        FileNotFoundError: *output_dir* does not exist.
        OSError: The scratch directory the recordings are made in cannot be
            created beside the logs (*output_dir* cannot be written, ...).
        autoware_carla_scenario_rerun.ConversionError: *output_dir*, or a
            directory under it, cannot be read (nothing is converted).
    """
    if jobs is not None and jobs < 1:
        raise ValueError(f"jobs must be at least 1, got {jobs}")
    module = require_converter()
    path = Path(output_dir)
    if not path.exists():
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(path))
    scratch = Path(
        tempfile.mkdtemp(
            prefix=".rerun-convert-", dir=path.parent if path.is_file() else path
        )
    )
    conversions: list[RerunConversion] = []
    try:
        if path.is_file():
            label = _label(path)
            converted = scratch / (label + RECORDING_SUFFIX)
            try:
                stats = module.convert(
                    str(path),
                    str(converted),
                    strict=strict,
                    **_draw_radius_argument(draw_radius_m),
                    **_labels_argument(traffic_light_labels),
                )
            except Exception as exc:  # noqa: BLE001 - reported, not raised
                conversions.append(_failed(label, path, f"{type(exc).__name__}: {exc}"))
            else:
                conversions.append(
                    _installed(
                        label,
                        path,
                        converted,
                        dict(stats) if isinstance(stats, dict) else None,
                        overwrite=overwrite,
                    )
                )
            return conversions
        entries = module.convert_dir(
            str(path),
            jobs=None if jobs is None else _workers(path, jobs),
            strict=strict,
            out_dir=str(scratch),
            **_draw_radius_argument(draw_radius_m),
            **_labels_argument(traffic_light_labels),
        )
        for entry in entries:
            trajectory = Path(entry["input"])
            label = _label(trajectory)
            if entry.get("ok"):
                conversions.append(
                    _installed(
                        label,
                        trajectory,
                        Path(entry["output"]),
                        dict(entry),
                        overwrite=overwrite,
                    )
                )
            else:
                conversions.append(
                    _failed(
                        label,
                        trajectory,
                        f"{entry.get('error_type', 'ConversionError')}: "
                        f"{entry.get('error')}",
                    )
                )
        return conversions
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def main(argv: Optional[list[str]] = None) -> int:
    """``python -m autoware_carla_scenario.rerun PATH...``: convert the
    trajectory logs of finished runs (each PATH an output directory or a
    log); exit 1 if any failed or was skipped, 2 without the converter or
    when the PATHs hold no trajectory log at all.

    Each PATH is converted on its own: one that does not exist or cannot be
    converted (an :class:`OSError`, such as a directory that cannot be
    written, or the converter's ``ConversionError``, such as a directory that
    cannot be read) is reported as a failed conversion labelled with the
    PATH, and the others are still converted and reported.  A PATH holding
    no log adds nothing; when none of them holds one, that is a usage error
    (``no trajectory log found``, exit 2), as for ``scenario-t4scene`` and
    ``scenario-wosac``: a mistyped output directory does not pass (#3767)."""
    import argparse  # noqa: PLC0415
    import sys  # noqa: PLC0415

    parser = argparse.ArgumentParser(
        prog="python -m autoware_carla_scenario.rerun",
        description="Convert the trajectory logs under each PATH (an output "
        "directory, or a *.trajectory.jsonl) into Rerun recordings (.rrd) "
        "beside them.",
    )
    parser.add_argument("path", nargs="+", type=Path)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="fail a log with a record type or field the converter does not know",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=None,
        help=f"logs at a time, 1 to {MAX_JOBS} (all cores by default)",
    )
    parser.add_argument(
        "--draw-radius-m",
        type=float,
        default=None,
        help="write only what comes this near the ego's trajectory (all by default)",
    )
    parser.add_argument(
        "--traffic-light-labels",
        action="store_true",
        help="show the traffic lights' labels (ids, states, stop lines' names) "
        "in the 3D view when a recording opens (hidden by default)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace a recording holding sensor data (LiDAR, cameras) even "
        "when that data cannot be carried over into the new one",
    )
    args = parser.parse_args(argv)
    if args.jobs is not None and args.jobs < 1:
        # The converter's pool refuses it with an OverflowError (-1) for the
        # first PATH, which is not a PATH that cannot be converted.
        parser.error(f"argument --jobs: must be at least 1, got {args.jobs}")
    if args.jobs is not None and args.jobs > MAX_JOBS:
        # The converter starts that many threads (#3735).
        parser.error(f"argument --jobs: must be at most {MAX_JOBS}, got {args.jobs}")
    if args.draw_radius_m is not None and not (
        math.isfinite(args.draw_radius_m) and args.draw_radius_m >= 0.0
    ):
        # The converter refuses it with a ValueError, which is not a PATH
        # that cannot be converted either, so it ended the run with a
        # traceback (#1928).
        parser.error(
            "argument --draw-radius-m: must be a finite distance (0 or more), "
            f"got {args.draw_radius_m}"
        )
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    conversions: list[RerunConversion] = []
    try:
        # What a PATH that cannot be converted raises: an OSError
        # (convert_outputs: it does not exist, or no scratch directory can be
        # made beside it) or the converter's ConversionError (convert_dir: it
        # cannot be read).  Anything else is a bug, and propagates.
        unconvertible = (OSError, require_converter().ConversionError)
        for path in args.path:
            try:
                conversions.extend(
                    convert_outputs(
                        path,
                        strict=args.strict,
                        jobs=args.jobs,
                        overwrite=args.overwrite,
                        draw_radius_m=args.draw_radius_m,
                        traffic_light_labels=args.traffic_light_labels,
                    )
                )
            except unconvertible as exc:  # reported with the PATH, not raised
                conversions.append(
                    _failed(str(path), path, f"{type(exc).__name__}: {exc}")
                )
    except RerunUnavailableError as exc:
        print(exc, file=sys.stderr)  # noqa: T201
        return 2
    if not conversions:
        # all([]) is True: "0/0 written" exited 0 (#3767).  Nothing was
        # converted, failed or skipped, so there is no report to print.
        parser.error("no trajectory log found")
    print(report(conversions))  # noqa: T201
    return 0 if all(c.ok for c in conversions) else 1


if __name__ == "__main__":
    raise SystemExit(main())
