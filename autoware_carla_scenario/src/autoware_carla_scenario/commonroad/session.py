"""The CommonRoad metrics of a run: its recorded frames, evaluated by workers
running at once.

When a run that reads a CommonRoad metric is over,
:func:`~autoware_carla_scenario.metric_batch.evaluate_metrics` hands
:func:`evaluate_commonroad` the frames every :attr:`CommonRoadSettings.period_s`
-- every :meth:`CommonRoadSettings.period_for` a metric, for the slow ones
(:attr:`CommonRoadSettings.metric_periods_s`).  The heaviest
(:data:`~autoware_carla_scenario.heavy_metrics.HEAVY_METRICS`) can be turned
off altogether (:attr:`CommonRoadSettings.heavy_metrics`).
It converts the world's map to CommonRoad (:mod:`.map`, once per machine),
starts :attr:`CommonRoadSettings.workers` workers on it (:mod:`.worker`, kept
for the next run on the map: the same OpenDRIVE, not just the same name,
#2774), and shares the frames out among them, each
worker evaluating its share in turn while the others do theirs.

A run that reads a CommonRoad metric needs the workers: when they cannot be
started, :func:`evaluate_commonroad` raises rather than let a fail condition
on a metric that reads nothing pass the run.  So it does when the workers do
not know a metric (a worker older than the framework, #1953), when one of
them does not answer a frame within :attr:`CommonRoadSettings.request_timeout_s`
(#1954), and when a metric fails in every frame it is evaluated on: a metric
that fails only now and then reads nothing in those frames, as one with no
one to measure from does.  The metrics a run only records (best effort,
``metrics.record``) are left out one at a time instead: the one the workers
do not know, or that fails in every frame, and not the others (#4427).
"""

from __future__ import annotations

import atexit
import json
import logging
import math
import operator
import os
import threading
from collections.abc import Mapping
from concurrent.futures import FIRST_EXCEPTION, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, cast

# Re-exported under the names they had: the heavy metrics' settings live in
# heavy_metrics (#1689).
from ..heavy_metrics import (  # noqa: F401
    DEFAULT_METRIC_PERIODS_S,
    HEAVY_METRICS,
    HEAVY_METRICS_DECIDED_ENV,
    HEAVY_METRICS_ENV,
    _check_period,
    _heavy_metrics_default,
    _heavy_metrics_from_user,
    _heavy_metrics_on,
    evaluates,
)
from ..metrics import COMMONROAD_METRICS
from .frame import read_frame
from .map import commonroad_map
from .worker import CommonRoadWorker, CommonRoadWorkerError, worker_command

# Re-exported: the checks of a worker's answers are
# .worker_start's (#2386).
from .worker_start import _UNKNOWN_MEASURE as _UNKNOWN_MEASURE
from .worker_start import answer_problem, unknown_measures_problem


if TYPE_CHECKING:
    import typesafe_carla.carla as carla

    from ..metric_batch import Frame

__all__ = [
    "CommonRoadSettings",
    "close_commonroad_workers",
    "commonroad_settings",
    "configure_commonroad_metrics",
    "evaluate_commonroad",
]

#: The most steps a horizon (``round(horizon_s / dt)``) may have.  A worker
#: predicts every road user, and computes the reachable set, at each step of
#: it on every frame, so a horizon far past this one would leave it working
#: (or out of memory) on the first frame rather than refusing (#3011); the
#: default is 30 steps, and 1000 s at the default 0.1 s step is still taken.
MAX_HORIZON_STEPS = 10_000

logger = logging.getLogger(__name__)


def _default_workers() -> int:
    return max(1, min(4, os.cpu_count() or 1))


def _check_timeout(name: str, timeout: Any) -> Optional[float]:
    """*timeout*, ``None`` or a period (:func:`_check_period`; not a
    bool), as a ``float``."""
    if timeout is None:
        return None
    if isinstance(timeout, bool) or (
        getattr(getattr(timeout, "dtype", None), "kind", None) == "b"
    ):
        raise ValueError(
            f"{name} must be positive and finite, or None, got {timeout!r}"
        )
    _check_period(name, timeout)
    return float(timeout)


def _check_cache_dir(cache_dir: Any) -> Optional[Path]:
    """*cache_dir*, ``None`` or a path (a ``str`` or ``os.PathLike``, not
    empty), as a :class:`~pathlib.Path`."""
    if cache_dir is None:
        return None
    if isinstance(cache_dir, (str, os.PathLike)):
        path = os.fspath(cache_dir)
        if isinstance(path, str) and path:  # Not bytes: Path() takes str only.
            return Path(path)
    raise ValueError(f"cache_dir must be a path or None, got {cache_dir!r}")


def _check_workers(workers: Any) -> int:
    """*workers* as an ``int``: an integer (a NumPy one too, not a bool) of at
    least 1."""
    # numpy's bool_ too: the numpy that runs on Python 3.10 still takes it
    # as an index, with a warning (#1900).
    is_bool = isinstance(workers, bool) or (
        getattr(getattr(workers, "dtype", None), "kind", None) == "b"
    )
    try:
        count = None if is_bool else operator.index(workers)
    except TypeError:
        count = None
    if count is None or count < 1:
        raise ValueError(f"workers must be an integer of at least 1, got {workers!r}")
    return count


def _check_heavy_metrics(heavy: Any) -> bool:
    """*heavy* as a ``bool``: a bool (a NumPy one too); ``None`` is the
    default (:func:`~..heavy_metrics._heavy_metrics_default`).  Not a string
    or a number: ``"false"`` is truthy, and would leave TTR on (#2266)."""
    if heavy is None:
        return _heavy_metrics_default()
    if isinstance(heavy, bool):
        return heavy
    if getattr(getattr(heavy, "dtype", None), "kind", None) == "b" and (
        getattr(heavy, "ndim", None) == 0
    ):
        return bool(heavy)
    raise ValueError(f"heavy_metrics must be a bool, got {heavy!r}")


def _check_command(command: Any) -> Optional[tuple[str, ...]]:
    """*command*, ``None`` (find the worker) or the command line starting a
    worker -- a tuple or list of strings, none of them empty, not empty
    itself -- as a ``tuple``.  Not a ``str``: one would be split into its
    characters."""
    if command is None:
        return None
    if (
        isinstance(command, (tuple, list))
        and command
        and all(isinstance(part, str) and part for part in command)
    ):
        return tuple(command)
    raise ValueError(
        "command must be a non-empty tuple or list of non-empty strings, "
        f"or None, got {command!r}"
    )


def _plain(value: Any) -> Any:
    """*value* with every OmegaConf container in it a plain one.

    A Hydra config's ``DictConfig`` is a mapping, but the ``ListConfig`` and
    ``DictConfig`` values it holds are no JSON values (#2316): they become a
    ``list`` and a ``dict`` (interpolations resolved), wherever they sit.  A
    mandatory value left out (``???``) raises, as reading it does, rather
    than reach the worker as the string ``"???"``.  Anything else is
    returned as it is.
    """
    from omegaconf import DictConfig, ListConfig, OmegaConf  # noqa: PLC0415

    if isinstance(value, (DictConfig, ListConfig)):
        return OmegaConf.to_container(value, resolve=True, throw_on_missing=True)
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_plain(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_plain(item) for item in value)
    return value


def _check_mapping(name: str, value: Any, default: dict[str, Any]) -> dict[str, Any]:
    """*value*, ``None`` (*default*) or a mapping, as a ``dict`` -- holding
    plain containers, not OmegaConf ones (:func:`_plain`)."""
    if value is None:
        return default
    if isinstance(value, Mapping):
        return dict(_plain(value))
    raise ValueError(f"{name} must be a mapping or None, got {value!r}")


def _check_reach_settings(reach_settings: Any) -> dict[str, dict[str, Any]]:
    """*reach_settings*, ``None`` (no overrides) or a mapping of
    CommonRoad-Reach configuration sections to mappings of their keys, as
    dicts.

    Section and key names are strings and every value is one JSON carries
    as it is (``allow_nan=False``: no NaN or infinity, no NumPy ``float32``),
    as the worker is sent them.  Whether Reach's configuration has the
    section and key is the worker's to say, as it starts (``init``).
    """
    checked = _check_mapping("reach_settings", reach_settings, {})
    for section, overrides in checked.items():
        if not isinstance(section, str):
            raise ValueError(
                f"reach_settings section names must be strings, got {section!r}"
            )
        checked[section] = _check_mapping(f"reach_settings[{section!r}]", overrides, {})
        for key, value in checked[section].items():
            if not isinstance(key, str):
                raise ValueError(
                    f"reach_settings[{section!r}] key names must be strings, got {key!r}"
                )
            try:
                json.dumps(value, allow_nan=False)
            except (TypeError, ValueError):
                raise ValueError(
                    f"reach_settings[{section!r}][{key!r}] must be a JSON value "
                    f"(no NaN or infinity), got {value!r}"
                ) from None
    return checked


@dataclass(frozen=True)
class CommonRoadSettings:
    """How the CommonRoad metrics are evaluated.

    Attributes:
        period_s: Simulated seconds between two frames evaluated.
        metric_periods_s: The same, for each metric evaluated at a period of
            its own (a slow one less often); the others, every
            :attr:`period_s`.  By default (or ``None``)
            :data:`DEFAULT_METRIC_PERIODS_S`.
        heavy_metrics: Whether the heavy metrics (:data:`HEAVY_METRICS`) are
            evaluated at all; off, a metric condition on one is not judged.
            On unless ``$AUTOWARE_CARLA_SCENARIO_HEAVY_METRICS`` is ``0``
            (or the ``scenario`` command decided otherwise,
            :data:`HEAVY_METRICS_DECIDED_ENV`), which ``None`` also is.  A
            bool (a NumPy one too); anything else is refused.
        workers: How many workers evaluate frames at once; at least 1.
        dt: The time step of the CommonRoad scenario a frame becomes (s);
            positive and finite.
        horizon_s: How far ahead the road users' trajectories run on, and the
            reachable set is computed (s); positive and finite, and
            ``horizon_s / dt`` (the horizon's steps) finite too, and its
            steps (rounded) at most :data:`MAX_HORIZON_STEPS`.
        radius_m: How far from the ego road users and lanelets are taken in;
            positive and finite.
        reach_settings: Overrides of CommonRoad-Reach's configuration, by
            section and key: a mapping of mappings
            (``{"reachable_set": {"size_grid": 0.3}}``), names strings and
            values JSON ones; ``None`` for none.  A section or key Reach does
            not have, or one the worker sets itself (``planning.dt``,
            ``planning.step_start``, ``planning.steps_computation``, ...), is
            refused by a worker as it starts.
        cache_dir: Where the converted maps are kept (a ``str`` is taken as
            a :class:`~pathlib.Path`); ``None`` for
            :func:`~.map.default_cache_dir`.
        command: The command starting a worker, a tuple (or list) of
            non-empty strings, not empty; ``None`` finds it
            (:func:`~.worker.worker_command`).
        request_timeout_s: How long a worker may take to answer a frame (all
            the metrics due on it), in wall-clock seconds; one that has not
            answered by then is killed and the run fails with
            :class:`~.worker.CommonRoadWorkerError`.  ``None`` waits as long
            as it takes.  The default leaves a frame many times the 2 s TTR
            takes on one with a collision ahead.
        start_timeout_s: The same, for a worker to start and read the map
            (the first ``uv run`` builds its environment meanwhile).
    """

    period_s: float = 0.1
    metric_periods_s: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_METRIC_PERIODS_S)
    )
    heavy_metrics: bool = field(default_factory=_heavy_metrics_default)
    workers: int = field(default_factory=_default_workers)
    dt: float = 0.1
    horizon_s: float = 3.0
    radius_m: float = 100.0
    reach_settings: dict[str, dict[str, Any]] = field(default_factory=dict)
    cache_dir: Optional[Path] = None
    command: Optional[tuple[str, ...]] = None
    request_timeout_s: Optional[float] = 120.0
    start_timeout_s: Optional[float] = 1800.0

    def __post_init__(self) -> None:
        _check_period("period_s", self.period_s)
        object.__setattr__(self, "period_s", float(self.period_s))
        object.__setattr__(
            self,
            "metric_periods_s",
            _check_mapping(
                "metric_periods_s",
                self.metric_periods_s,
                dict(DEFAULT_METRIC_PERIODS_S),
            ),
        )
        for key, period in self.metric_periods_s.items():
            if key not in COMMONROAD_METRICS:
                raise ValueError(
                    f"metric_periods_s: {key!r} is not a CommonRoad metric "
                    f"({', '.join(COMMONROAD_METRICS)})"
                )
            _check_period(f"metric_periods_s[{key!r}]", period)
        object.__setattr__(
            self,
            "metric_periods_s",
            {key: float(period) for key, period in self.metric_periods_s.items()},
        )
        object.__setattr__(
            self, "heavy_metrics", _check_heavy_metrics(self.heavy_metrics)
        )
        object.__setattr__(self, "workers", _check_workers(self.workers))
        _check_period("dt", self.dt)
        _check_period("horizon_s", self.horizon_s)
        _check_period("radius_m", self.radius_m)
        # Kept as Python floats: the worker is sent them as JSON, which has
        # no numpy scalar (a sweep's np.float32 would fail every worker start).
        object.__setattr__(self, "dt", float(self.dt))
        object.__setattr__(self, "horizon_s", float(self.horizon_s))
        object.__setattr__(self, "radius_m", float(self.radius_m))
        # The worker is sent round(horizon_s / dt) steps: a ratio too big for
        # a float would raise OverflowError when the workers start (#3005).
        if not math.isfinite(self.horizon_s / self.dt):
            raise ValueError(
                f"horizon_s / dt must be finite, got horizon_s={self.horizon_s!r} "
                f"and dt={self.dt!r}"
            )
        # ... and one that fits a float can still be a horizon no worker gets
        # through: it has no cap of its own (#3011).
        steps = round(self.horizon_s / self.dt)
        if steps > MAX_HORIZON_STEPS:
            raise ValueError(
                f"horizon_s / dt must be at most {MAX_HORIZON_STEPS} steps, got "
                f"{self.horizon_s / self.dt:g} (horizon_s={self.horizon_s!r} "
                f"and dt={self.dt!r})"
            )
        object.__setattr__(
            self, "reach_settings", _check_reach_settings(self.reach_settings)
        )
        object.__setattr__(self, "cache_dir", _check_cache_dir(self.cache_dir))
        object.__setattr__(self, "command", _check_command(self.command))
        object.__setattr__(
            self,
            "request_timeout_s",
            _check_timeout("request_timeout_s", self.request_timeout_s),
        )
        object.__setattr__(
            self,
            "start_timeout_s",
            _check_timeout("start_timeout_s", self.start_timeout_s),
        )

    def evaluates(self, key: str) -> bool:
        """Whether the metric *key* is evaluated: not when it is heavy and the
        heavy metrics are off (:func:`~autoware_carla_scenario.heavy_metrics.evaluates`)."""
        return evaluates(self.heavy_metrics, key)

    def period_for(self, key: str) -> float:
        """Simulated seconds between two frames the metric *key* is evaluated
        on."""
        return self.metric_periods_s.get(key, self.period_s)

    def worker_settings(self) -> dict[str, Any]:
        return {
            "dt": self.dt,
            "horizon_steps": max(1, round(self.horizon_s / self.dt)),
            "radius_m": self.radius_m,
            "reach_settings": self.reach_settings,
        }


class _Pool:
    settings: CommonRoadSettings
    workers: list[CommonRoadWorker]
    #: The CommonRoad scenario the workers read, so a new map is noticed:
    #: its path, named after a hash of the map's OpenDRIVE (:mod:`.map`), not
    #: the map's name, which an overwritten OpenDRIVE keeps (#2774).
    map_path: Optional[Path]
    #: The map object last converted, the cache directory and the scenario
    #: it was converted to: the same map object is not read and hashed again
    #: (a run asks once per period).  Held, so its id is not reused, until
    #: the workers are closed.
    converted: Optional[tuple[Any, Optional[Path], Path]]

    def __init__(self) -> None:
        self.settings = CommonRoadSettings()
        self.workers = []
        self.map_path = None
        self.converted = None


_POOL = _Pool()
#: Held while the pool's workers are started, swapped or closed.
_POOL_LOCK = threading.RLock()


def configure_commonroad_metrics(**changes: Any) -> CommonRoadSettings:
    """Change how the CommonRoad metrics are evaluated
    (:class:`CommonRoadSettings`' fields); the settings now.  A change to how
    the workers evaluate, or to how many there are, restarts them.

    A field given replaces the one set, ``metric_periods_s`` too: to change
    one metric's period and keep the others', start from those set
    (``metric_periods_s={**commonroad_settings().metric_periods_s,
    "crime_wttr_s": 0.3}``).
    """
    with _POOL_LOCK:
        settings = replace(_POOL.settings, **changes)
        old = _POOL.settings
        if (
            settings.worker_settings() != old.worker_settings()
            or settings.command != old.command
            or settings.workers != old.workers
        ):
            close_commonroad_workers()
        _POOL.settings = settings
        return settings


def commonroad_settings() -> CommonRoadSettings:
    """The settings the CommonRoad metrics are evaluated with."""
    return _POOL.settings


def _workers_for(carla_map: Any) -> list[CommonRoadWorker]:
    """The workers on *carla_map*, started (and the map converted) if need be:
    started afresh when one of those pooled has exited, or reads another map.

    The pool is known by the scenario the workers read, whose path is named
    after a hash of the map's OpenDRIVE: a map overwritten under the same
    name (``load_map_by_overwriting_xodr``) gets workers of its own (#2774).
    """
    with _POOL_LOCK:
        map_path = _converted(carla_map)
        workers = _POOL.workers
        if (
            workers
            and _POOL.map_path == map_path
            and all(worker.running() for worker in workers)
        ):
            return workers
        converted = _POOL.converted
        close_commonroad_workers()  # which forgets the map object
        started = _start_workers(map_path)
        _POOL.workers, _POOL.map_path = started, map_path
        _POOL.converted = converted
        _close_at_exit()
        return started


def _converted(carla_map: Any) -> Path:
    """The CommonRoad scenario of *carla_map* (:func:`.commonroad_map`):
    converted, or found in the cache, unless *carla_map* is the map object
    last asked for, with the same cache directory."""
    cache_dir = _POOL.settings.cache_dir
    last = _POOL.converted
    if (
        last is not None
        and last[0] is carla_map
        and last[1] == cache_dir
        and last[2].is_file()  # not removed from the cache meanwhile
    ):
        return last[2]
    name = str(carla_map.name)
    try:
        map_path = commonroad_map(carla_map.to_opendrive(), cache_dir)
    except ImportError as exc:
        raise CommonRoadWorkerError(str(exc)) from exc
    except Exception as exc:  # roadgen raises ValueError on a map it refuses
        raise CommonRoadWorkerError(
            f"roadgen could not convert {name} to CommonRoad: {exc}"
        ) from exc
    _POOL.converted = (carla_map, cache_dir, map_path)
    return map_path


#: The process that registered :func:`close_commonroad_workers` with
#: ``atexit``, if any.
_CLOSE_AT_EXIT_PID: Optional[int] = None


def _close_at_exit() -> None:
    """Have this process close its workers at exit, once.

    Per process, not at import: a sweep's case, forked
    (``sweeper/isolation.py``), runs none of the ``atexit`` handlers it
    inherited from the sweep, only those it registered itself (#1568).
    """
    global _CLOSE_AT_EXIT_PID
    if _CLOSE_AT_EXIT_PID != os.getpid():
        _CLOSE_AT_EXIT_PID = os.getpid()
        atexit.register(close_commonroad_workers)


def _start_workers(map_path: Path) -> list[CommonRoadWorker]:
    """:attr:`CommonRoadSettings.workers` workers on the CommonRoad scenario
    *map_path*: all of them or, when one cannot be started, none (those
    started are closed)."""
    settings = _POOL.settings
    command = (
        list(settings.command) if settings.command is not None else worker_command()
    )
    logger.info(
        "starting %d CommonRoad workers: %s", settings.workers, " ".join(command)
    )
    # Every worker whose process runs, its map given or not, so that an
    # interrupt closes it: in a session of its own, Ctrl-C does not reach it,
    # and the pool (closed at exit) does not hold it yet (#1780).
    spawned: list[CommonRoadWorker] = []
    spawned_lock = threading.Lock()
    interrupted = False

    def on_start(worker: CommonRoadWorker) -> None:
        with spawned_lock:
            if interrupted:
                # Started after the snapshot below: the worker closes itself.
                raise CommonRoadWorkerError("interrupted while starting")
            spawned.append(worker)

    # Started together: each spends its first seconds importing CommonRoad.
    starting = ThreadPoolExecutor(settings.workers)
    futures: list[Future[CommonRoadWorker]] = [
        starting.submit(
            CommonRoadWorker,
            command,
            map_path,
            settings.worker_settings(),
            on_start=on_start,
            timeout=settings.start_timeout_s,
        )
        for _ in range(settings.workers)
    ]
    try:
        wait(futures)
    except BaseException:
        # Not ``with``: its exit would wait for every worker to take the map.
        starting.shutdown(wait=False, cancel_futures=True)
        with spawned_lock:
            interrupted = True
            closing = list(spawned)
        # A worker still waiting for its init answer reads the end of its
        # output once closed, and raises in its own thread.
        _close_all(closing)
        raise
    starting.shutdown()
    started = [f.result() for f in futures if f.exception() is None]
    failed = [exc for f in futures if (exc := f.exception()) is not None]
    if failed:
        _close_all(started)
        raise failed[0]
    return started


def evaluate_commonroad(
    frames: list["Frame"],
    carla_map: Any,
    keys: list[str],
    *,
    best_effort: bool = False,
) -> dict[str, list[Optional[float]]]:
    """The CommonRoad metrics *keys* on each of *frames*, on the run's
    *carla_map*: for each key, a value per frame (``None`` where it reads
    nothing).

    With *best_effort* (the metrics a run records without judging them,
    ``metrics.record``), a key the workers do not know, or that failed in
    every frame evaluated, raises nothing: it is left out of the result with
    a warning, and the other keys are read all the same, by the same
    requests.  A worker that fails still raises.

    Raises:
        CommonRoadWorkerError: The workers cannot be started, do not know a
            key, or one failed (exited, answered out of protocol, or did not
            answer a frame within :attr:`CommonRoadSettings.request_timeout_s`);
            or a key failed in every frame evaluated.  With *best_effort*,
            only the workers' own failures.
    """
    from ..metric_batch import ReplayWorld  # noqa: PLC0415

    values: dict[str, list[Optional[float]]] = {
        key: [None] * len(frames) for key in keys
    }
    if not frames or not keys:
        return values
    workers = _workers_for(carla_map)
    settings = _POOL.settings
    if best_effort:
        # Not sent to the workers at all: the keys they know are read alone.
        for worker in workers:
            problem = unknown_measures_problem(
                str(worker.command), keys, worker.measures
            )
            if problem is not None:
                unknown = [key for key in keys if key not in worker.measures]
                logger.warning("The metrics %s left out: %s", unknown, problem)
                keys = [key for key in keys if key not in unknown]
                for key in unknown:
                    del values[key]
        if not keys:
            return values
    for worker in workers:
        _check_measures(worker, keys)
    world = ReplayWorld(carla_map)
    requests: list[Optional[tuple[dict[str, Any], list[dict[str, Any]]]]] = []
    for frame in frames:
        world.show(frame)
        # A ReplayWorld reads as the carla.World read_frame takes.
        read = read_frame(cast("carla.World", world), settings.radius_m)
        requests.append(None if read is None else (read.ego, read.others))
    reported: set[str] = set()
    # Set when the evaluation is given up: the shares stop at their next
    # frame rather than evaluate the rest of theirs (#1780).
    stop = threading.Event()

    def share(k: int) -> list[tuple[int, dict[str, Optional[float]], dict[str, str]]]:
        worker = workers[k]
        done = []
        for i in range(k, len(frames), len(workers)):
            if stop.is_set():
                break
            request = requests[i]
            if request is None:
                continue
            got, errors = worker.evaluate(
                keys, request[0], request[1], timeout=settings.request_timeout_s
            )
            _check_answer(worker, keys, got, errors)
            done.append((i, got, errors))
        return done

    # Not ``with``: on an interrupt its exit would wait for every share to
    # evaluate all of its frames before the workers are closed (#1780).
    pool = ThreadPoolExecutor(len(workers))
    futures = [pool.submit(share, k) for k in range(len(workers))]
    try:
        wait(futures, return_when=FIRST_EXCEPTION)
        for future in futures:
            if future.done():
                exc = future.exception()
                if exc is not None:
                    raise exc
        shares = [future.result() for future in futures]
    except BaseException:
        stop.set()
        pool.shutdown(wait=False, cancel_futures=True)
        # A worker that failed, answered out of protocol or was interrupted
        # mid-request is not reused: the next run starts the pool afresh.
        # Closing it also ends the requests of the shares still running:
        # they read the end of its output, and raise in their own threads.
        with _POOL_LOCK:
            if _POOL.workers is workers:
                close_commonroad_workers()
        # Bounded: a share is not waited for longer than a worker's closing.
        # Not those cancelled before they ran, which wait() never sees done.
        wait(
            [future for future in futures if not future.cancelled()],
            timeout=_SHARES_JOIN_S,
        )
        raise
    pool.shutdown()
    evaluated = 0
    failed: dict[str, int] = {}
    first_error: dict[str, str] = {}
    for done in shares:
        for i, got, errors in done:
            evaluated += 1
            for key in keys:
                values[key][i] = got.get(key)
            for key, error in errors.items():
                failed[key] = failed.get(key, 0) + 1
                first_error.setdefault(key, error)
                if key not in reported:
                    reported.add(key)
                    logger.warning("CommonRoad metric %s reads nothing: %s", key, error)
    # A metric that failed in every frame read nothing at all: a fail
    # condition on it would pass the run without having judged it.
    always = [key for key in keys if evaluated and failed.get(key, 0) == evaluated]
    if always and best_effort:
        logger.warning(
            "The metrics %s left out: they failed in every frame evaluated (%s): %s",
            always,
            evaluated,
            ", ".join(f"{key} (failed: {first_error[key]})" for key in always),
        )
        for key in always:
            del values[key]
        return values
    if always:
        raise CommonRoadWorkerError(
            "the CommonRoad metrics "
            + ", ".join(f"{key} (failed: {first_error[key]})" for key in always)
            + f" failed in every frame evaluated ({evaluated}), so read nothing"
        )
    return values


def _check_measures(worker: CommonRoadWorker, keys: list[str]) -> None:
    """Raise when *worker* does not know one of *keys* (its ``init`` answer
    says which it knows): an older worker than the framework, found on the
    ``PATH``, would read nothing in every frame."""
    problem = unknown_measures_problem(str(worker.command), keys, worker.measures)
    if problem is not None:
        raise CommonRoadWorkerError(problem)


def _check_answer(
    worker: CommonRoadWorker,
    keys: list[str],
    got: dict[str, Optional[float]],
    errors: dict[str, str],
) -> None:
    """Raise when *worker*'s answer to a frame asked *keys* leaves one out
    (neither a value nor an error) or calls it unknown: out of protocol."""
    problem = answer_problem(str(worker.command), keys, got, errors)
    if problem is not None:
        raise CommonRoadWorkerError(problem)


#: How long :func:`evaluate_commonroad`, given up, waits for its shares to
#: stop once their workers are closed, in seconds.
_SHARES_JOIN_S = 5.0


def close_commonroad_workers() -> None:
    """Stop the workers, if any run."""
    with _POOL_LOCK:
        workers = _POOL.workers
        _POOL.workers, _POOL.map_path = [], None
        # Not holding the map object for the rest of the process.
        _POOL.converted = None
    _close_all(workers)


def _close_all(workers: list[CommonRoadWorker]) -> None:
    """Close each of *workers*, all at once: one that cannot be closed neither
    stops the others' closing nor masks the error being raised, if any.

    At once, so that stuck workers take one close timeout, not one each.
    Each close is bounded, so the threads are joined without a bound.
    """

    def close(worker: CommonRoadWorker) -> None:
        try:
            worker.close()
        except Exception:  # noqa: BLE001
            logger.warning("could not close a CommonRoad worker", exc_info=True)

    if len(workers) == 1:
        close(workers[0])
        return
    threads = [
        threading.Thread(
            target=close, args=(worker,), name="commonroad-close", daemon=False
        )
        for worker in workers
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
