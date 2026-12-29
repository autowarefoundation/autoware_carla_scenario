"""Metrics computed once the run is over, from the frames it recorded.

A run with a :class:`~autoware_carla_scenario.conditions.MetricCondition`
records its road users every tick
(:class:`~autoware_carla_scenario.metric_frames.FrameRecorder`, re-exported
here): each vehicle's and walker's place, velocity, acceleration and box, the
ego's steering and light state, the run's importance-sampling weight, CARLA's
simulated time and the ego's stack's localization estimate.  When the run ends, while its
CARLA map is still loaded, :func:`evaluate_metrics` replays those frames:

* AlpaSim's metrics, and the run's own, by the very code that reads them off a
  live world (:func:`~autoware_carla_scenario.metrics.read_metric`), on a
  stand-in world (:class:`ReplayWorld`) that answers with the recorded actors
  and the run's map -- every tick, in order, so the weaving metrics see the
  run as it went -- a metric that raises in every frame failing the
  evaluation (:class:`MetricEvaluationError`); the localization metrics
  read each frame's estimate against the ego interpolated at the estimate's
  stamp, from every frame recorded; the route metrics read the ego's track
  against the route the conditions give
  (:class:`~autoware_carla_scenario.reference_route.ReferenceRoute`);
* CriMe's and CommonRoad-Reach's (:data:`~autoware_carla_scenario.metrics.COMMONROAD_METRICS`)
  by the CommonRoad workers, every
  :attr:`~autoware_carla_scenario.commonroad.CommonRoadSettings.period_s` of
  simulated time -- a slow metric less often, at its own period
  (:attr:`~autoware_carla_scenario.commonroad.CommonRoadSettings.metric_periods_s`)
  -- the frames shared among several workers that run at once
  (:func:`~autoware_carla_scenario.commonroad.session.evaluate_commonroad`).

The simulation never waits on a metric. The replayed metrics run over every
tick in order (the weaving metrics depend on it); only the CommonRoad frames,
being independent of one another, are evaluated in parallel.
"""

from __future__ import annotations

import fnmatch
import logging
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Collection, Optional, cast

from .metric_frames import (
    ActorFrame,
    Frame,
    FrameRecorder,
    MetricSeries,
    _not_nan,
    sampled,
)
from . import metrics as _metrics
from .ego_localization import localization_reading, truth_at
from .reference_route import ReferenceRoute, RouteReading, route_readings
from .metrics import (
    BUILT_IN_METRICS,
    COMMONROAD_METRICS,
    reset_ego_motion,
    set_importance_sampling_weight,
    track_ego_motion,
)

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

__all__ = [
    "ActorFrame",
    "Frame",
    "FrameRecorder",
    "MetricEvaluationError",
    "MetricSeries",
    "ReplayWorld",
    "evaluate_metrics",
]


class MetricEvaluationError(RuntimeError):
    """A metric raised in every frame it was evaluated in, so read nothing:
    a fail condition on it would otherwise pass the run without having
    judged anything."""


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Replaying a frame as a world
# ---------------------------------------------------------------------------


def _vector(x: float, y: float, z: float) -> SimpleNamespace:
    return SimpleNamespace(x=x, y=y, z=z)


class _ReplayActor:
    """A recorded road user, answering as a CARLA actor does."""

    def __init__(self, state: ActorFrame) -> None:
        self._state = state
        self.id = state.id
        self.type_id = state.type_id
        self.is_alive = True
        self.attributes = {"role_name": state.role, "base_type": state.base_type}
        self.bounding_box = SimpleNamespace(
            extent=_vector(*state.extent),
            location=_vector(*state.centre),
            rotation=SimpleNamespace(yaw=state.box_yaw, pitch=0.0, roll=0.0),
        )

    def get_transform(self) -> Any:
        s = self._state
        return SimpleNamespace(
            location=_vector(s.x, s.y, s.z),
            rotation=SimpleNamespace(roll=s.roll, pitch=s.pitch, yaw=s.yaw),
        )

    def get_location(self) -> Any:
        s = self._state
        return _vector(s.x, s.y, s.z)

    def get_velocity(self) -> Any:
        s = self._state
        return _vector(s.vx, s.vy, s.vz)

    def get_acceleration(self) -> Any:
        s = self._state
        return _vector(s.ax, s.ay, s.az)

    def get_angular_velocity(self) -> Any:
        s = self._state
        return _vector(s.wx, s.wy, s.wz)

    def get_control(self) -> Any:
        return SimpleNamespace(
            steer=0.0 if self._state.steer is None else self._state.steer
        )

    def get_light_state(self) -> int:
        return 0 if self._state.light_state is None else self._state.light_state


class _ActorList(list):  # type: ignore[type-arg]
    """A list with ``ActorList.filter()``: a wildcard on ``type_id``."""

    def filter(self, pattern: str) -> _ActorList:
        return _ActorList(a for a in self if fnmatch.fnmatchcase(a.type_id, pattern))


class ReplayWorld:
    """A recorded frame, answering as a CARLA world does: its actors, its
    frame number, and the run's map (``get_map``), which is still loaded.

    One world replays every frame of a run (:meth:`show`), so what reads it
    keeps what it holds of the world -- the map above all -- across frames.
    """

    def __init__(self, carla_map: Any) -> None:
        self._map = carla_map
        self._frame = Frame(0, 0.0, None, ())
        self._actors = _ActorList()
        self._by_id: dict[int, _ReplayActor] = {}

    @property
    def id(self) -> int:
        return id(self)

    def show(self, frame: Frame) -> None:
        """Answer with *frame* from now on."""
        self._frame = frame
        self._actors = _ActorList(_ReplayActor(a) for a in frame.actors)
        self._by_id = {a.id: a for a in self._actors}

    def get_actors(self) -> _ActorList:
        return self._actors

    def get_actor(self, actor_id: int) -> Optional[_ReplayActor]:
        return self._by_id.get(int(actor_id))

    def get_snapshot(self) -> Any:
        return SimpleNamespace(
            frame=self._frame.frame,
            timestamp=SimpleNamespace(elapsed_seconds=self._frame.t),
        )

    def get_map(self) -> Any:
        return self._map


# ---------------------------------------------------------------------------
# Evaluating
# ---------------------------------------------------------------------------


def _ego_track(frames: list[Frame]) -> list[tuple[float, float, float, float]]:
    """The ego's ``(time, x, y, yaw)`` in every frame whose CARLA simulated
    time is known, in recorded order: the ground truth a localization
    estimate is compared with at its stamp."""
    track: list[tuple[float, float, float, float]] = []
    for frame in frames:
        pose = frame.ego_pose()
        if frame.world_t is not None and pose is not None:
            track.append((frame.world_t, *pose))
    return track


def _publish_localization(
    frame: Frame, track: list[tuple[float, float, float, float]]
) -> None:
    """Publish, under their keys, how far *frame*'s localization estimate was
    off from the ego in *track* at its stamp; nothing for a frame without
    one."""
    run = _metrics._RUN  # noqa: SLF001
    estimate = frame.localization
    if estimate is None:
        for key in _metrics.LOCALIZATION_METRICS:
            run[key] = None
        return
    reading = localization_reading(
        estimate, truth_at(track, estimate.stamp_s), frame.world_t
    )
    run[_metrics.LOCALIZATION_ERROR_M] = reading.position_m
    run[_metrics.LOCALIZATION_LATERAL_ERROR_M] = reading.lateral_m
    run[_metrics.LOCALIZATION_LONGITUDINAL_ERROR_M] = reading.longitudinal_m
    run[_metrics.LOCALIZATION_YAW_ERROR_DEG] = reading.yaw_deg
    run[_metrics.LOCALIZATION_AGE_S] = reading.age_s


def _route_track(frames: list[Frame]) -> list[Optional[tuple[float, float, float]]]:
    """The run's time and the centre of the ego's box on the ground in each
    of *frames*, ``None`` in one without an ego: the track a route is
    compared with."""
    track: list[Optional[tuple[float, float, float]]] = []
    for frame in frames:
        centre = frame.ego_centre()
        track.append(None if centre is None else (frame.t, *centre))
    return track


def _publish_route(reading: RouteReading) -> None:
    """Publish, under their keys, how the ego kept to its route in a frame."""
    run = _metrics._RUN  # noqa: SLF001
    run[_metrics.PROGRESS] = reading.progress
    run[_metrics.PROGRESS_REL] = reading.progress_rel
    run[_metrics.DIST_TO_GT_TRAJECTORY] = reading.dist_to_gt_trajectory
    run[_metrics.DIST_TO_GT_LOCATION] = reading.dist_to_gt_location
    run[_metrics.GT_DIST_TRAVELED_M] = reading.gt_dist_traveled_m


def _replay(
    frames: list[Frame],
    world: ReplayWorld,
    carla_map: Any,
    keys: list[str],
    series: dict[str, MetricSeries],
    reference: Optional[ReferenceRoute] = None,
    best_effort: frozenset[str] = frozenset(),
) -> None:
    """Read the world metrics *keys* in every one of *frames*, in order, on
    *world* replaying them on *carla_map*, into *series*; the route metrics
    against *reference*.  One of *best_effort* that raised in every frame is
    dropped from *series* with a warning instead of raising.

    The ego's motion and the values it publishes (the weight, the
    localization errors, the route readings) are the replay's own, and what the
    module held before is put back after: the live run's state survives it.

    Raises:
        MetricEvaluationError: A key raised in every frame it was evaluated
            in.
    """
    failed: dict[str, int] = {}
    # The frames each key was evaluated in: not one without an ego in which
    # it read nothing without raising, as a metric of the ego does there.
    evaluated: dict[str, int] = {}
    first_error: dict[str, str] = {}
    held_motion = _metrics._MOTION[0]  # noqa: SLF001
    held_run = dict(_metrics._RUN)  # noqa: SLF001
    wants_localization = any(key in _metrics.LOCALIZATION_METRICS for key in keys)
    track = _ego_track(frames) if wants_localization else []
    route: list[RouteReading] = []
    if reference is not None and any(key in _metrics.ROUTE_METRICS for key in keys):
        route = route_readings(reference, _route_track(frames))
    # The replay answers as the carla.World the metrics read.
    as_world = cast("carla.World", world)
    try:
        reset_ego_motion()
        _metrics._use_map(as_world, carla_map)  # noqa: SLF001
        for index, frame in enumerate(frames):
            world.show(frame)
            set_importance_sampling_weight(frame.weight)
            if wants_localization:
                _publish_localization(frame, track)
            if route:
                _publish_route(route[index])
            track_ego_motion(as_world, frame.t)
            has_ego = frame.ego_pose() is not None
            for key in keys:
                value: Optional[float] = None
                try:
                    value = BUILT_IN_METRICS[key].read(as_world)
                except Exception as error:  # noqa: BLE001 - counted, logged once
                    evaluated[key] = evaluated.get(key, 0) + 1
                    failed[key] = failed.get(key, 0) + 1
                    if key not in first_error:
                        first_error[key] = f"{type(error).__name__}: {error}"
                        logger.warning(
                            "Metric %s reads nothing at %.3fs: it raised",
                            key,
                            frame.t,
                            exc_info=error,
                        )
                else:
                    if has_ego or value is not None:
                        evaluated[key] = evaluated.get(key, 0) + 1
                series[key].times.append(frame.t)
                series[key].values.append(_not_nan(value))
    finally:
        _metrics._MOTION[0] = held_motion  # noqa: SLF001
        _metrics._RUN.clear()  # noqa: SLF001
        _metrics._RUN.update(held_run)  # noqa: SLF001
        # Nor is the replay's world and map kept: a live world read next
        # reads its own (and the recorded frames are let go).
        _metrics._hold(None)  # noqa: SLF001
    # A metric that raised in every frame it was evaluated in read nothing at
    # all: a fail condition on it would pass the run without having judged
    # it.  A frame without an ego, in which it read nothing without raising,
    # is not one of them.
    always = [
        key
        for key in keys
        if evaluated.get(key, 0) and failed.get(key, 0) == evaluated[key]
    ]
    for key in [key for key in always if key in best_effort]:
        logger.warning(
            "Metric %s left out: it failed in every frame evaluated (%s)",
            key,
            first_error[key],
        )
        del series[key]
    always = [key for key in always if key not in best_effort]
    if always:
        raise MetricEvaluationError(
            "the metrics "
            + ", ".join(
                f"{key} (failed: {first_error[key]}) failed in every frame "
                f"evaluated ({evaluated[key]})"
                for key in always
            )
            + ", so read nothing"
        )


def evaluate_metrics(
    frames: list[Frame],
    carla_map: Any,
    keys: list[str],
    reference: Optional[ReferenceRoute] = None,
    best_effort: Collection[str] = (),
) -> dict[str, MetricSeries]:
    """The metrics *keys* over the recorded *frames*, on the run's
    *carla_map* (the map-based ones on it, whichever map
    :class:`~autoware_carla_scenario.coordinate.map_manager.MapManager`
    holds), the route metrics
    (:data:`~autoware_carla_scenario.metrics.ROUTE_METRICS`) against the route
    *reference*.

    A frame a metric raises in reads nothing (``None``), as one with nothing
    to read does; the first exception of each metric is logged.  Those of
    *best_effort* (the ones a run records without judging it,
    ``metrics.record``) raise none of the errors below: one that cannot be
    computed is left out of the result with a warning, and the others are
    kept -- only a CommonRoad worker failing leaves out every CommonRoad one
    of its period.  The ego's
    motion and the weight the replay reads are its own: what the module
    holds of the live run (its progress,
    :func:`~autoware_carla_scenario.metrics.ego_progress`) is left as it is.

    Raises:
        ValueError: A key is not a built-in metric's, a route metric is asked
            for without a *reference*, or one of
            :data:`~autoware_carla_scenario.metrics.TIMED_ROUTE_METRICS`
            with a reference that is not timed.
        MetricEvaluationError: A metric that is not a CommonRoad one raised in
            every frame evaluated.
        ~autoware_carla_scenario.commonroad.CommonRoadWorkerError: A
            CommonRoad metric is asked for and its workers cannot be started
            or do not know it, one of them fails (exits, answers out of
            protocol, or does not answer in time), or the metric fails in
            every frame evaluated
            (:func:`~autoware_carla_scenario.commonroad.session.evaluate_commonroad`).
    """
    unknown = [key for key in keys if key not in BUILT_IN_METRICS]
    if unknown:
        raise ValueError(f"not metrics: {unknown}")
    lenient = frozenset(best_effort)
    route_keys = [key for key in keys if key in _metrics.ROUTE_METRICS]
    if reference is None:
        unplaced = route_keys
        need = "a reference route"
    elif not reference.timed:
        unplaced = [key for key in route_keys if key in _metrics.TIMED_ROUTE_METRICS]
        need = "a timed reference route"
    else:
        unplaced, need = [], ""
    strict = [key for key in unplaced if key not in lenient]
    if strict:
        raise ValueError(f"the route metrics {strict} need {need}")
    if unplaced:
        logger.warning("The route metrics %s left out: they need %s", unplaced, need)
        keys = [key for key in keys if key not in unplaced]
    wanted = list(dict.fromkeys(keys))
    series = {key: MetricSeries(key) for key in wanted}
    world_keys = [key for key in wanted if key not in COMMONROAD_METRICS]
    commonroad_keys = [key for key in wanted if key in COMMONROAD_METRICS]
    world = ReplayWorld(carla_map)

    if world_keys:
        _replay(frames, world, carla_map, world_keys, series, reference, lenient)

    if commonroad_keys:
        from .commonroad.session import (  # noqa: PLC0415
            commonroad_settings,
            evaluate_commonroad,
        )

        # The metrics sampled alike are evaluated together: one request a
        # frame for all of them.
        # The best-effort ones apart: their workers failing fails nothing.
        settings = commonroad_settings()
        by_period: dict[tuple[float, bool], list[str]] = {}
        for key in commonroad_keys:
            group = (settings.period_for(key), key in lenient)
            by_period.setdefault(group, []).append(key)
        for (period, lax), keys_at in sorted(by_period.items()):
            picked = sampled(frames, period)
            try:
                if lax:
                    # The one metric the workers cannot read is left out
                    # by them, with a warning; the others are kept (#4427).
                    values = evaluate_commonroad(
                        picked, carla_map, keys_at, best_effort=True
                    )
                else:
                    values = evaluate_commonroad(picked, carla_map, keys_at)
            except Exception as error:
                if not lax:
                    raise
                logger.warning(
                    "The metrics %s left out: %s: %s",
                    keys_at,
                    type(error).__name__,
                    error,
                )
                for key in keys_at:
                    del series[key]
                continue
            for key in keys_at:
                if key not in values:
                    del series[key]
                    continue
                series[key].times = [frame.t for frame in picked]
                series[key].values = [_not_nan(v) for v in values[key]]
    return series
